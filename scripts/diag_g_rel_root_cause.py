#!/usr/bin/env python3
"""Root-cause diagnostic for real-schema `PreBandIngressGate` (`g_rel_pre`) collapse in exp18.

Separates four competing hypotheses on CounterFact (24 stored vs 10 unstored Wikidata relations):
  H1 (Layer depth / missing signal): Layer 3 encodes lexical/syntactic surface form, not relation semantics.
  H2 (Linear geometry / disjoint union): 24 stored vs 10 unstored relations aren't linearly separable;
      nonlinear MLP / per-relation cosine prototypes / kNN fix it even at the same layer.
  H3 (High-dim small-N overfitting + StandardScaler): ~64 CAL prompts across 24 relations (2.67/rel)
      in d=896 with StandardScaler overfits noise dims vs L2-normalized features / larger CAL.
  H4 (CAL->EVAL template shift): `cal_qa` phrasings differ from `eval_qa_clean` phrasings;
      same-template CV succeeds where cross-template transfer fails.
Also compares:
  - Token pooling: `last_token` (exact exp18) vs `mean_question_tokens`
  - Multi-tap combinations: `[3, 12]`, `[3, 18]`, `[6, 12, 18]`, `[12, 18, 21]`
  - Adversarial lexical-overlap distractors (`adv_lex_items`)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import wrap_qa
from ccbg.bus_controller import _select_mid_band
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer
from ccbg.realworld_benchmarks import (
    DEFAULT_COUNTERFACT_PATH,
    _get_rel_template,
    load_counterfact_benchmark,
)


def _safe_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return float("nan")
    y = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    s = np.concatenate([neg_scores, pos_scores])
    if not np.all(np.isfinite(s)):
        return float("nan")
    if len(np.unique(s)) < 2:
        return 0.5
    return float(roc_auc_score(y, s))


def _l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


@torch.no_grad()
def extract_multilayer_features(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 8,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """Single forward pass per batch extracting BOTH last-token and mean-pooled states at all layers."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    l_sorted = sorted(set(int(li) for li in layer_indices))
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0

    last_out: Dict[int, List[np.ndarray]] = {li: [] for li in l_sorted}
    mean_out: Dict[int, List[np.ndarray]] = {li: [] for li in l_sorted}

    t0 = time.time()
    n_tot = len(prompts)
    for start in range(0, n_tot, batch_size):
        chunk = list(prompts[start : start + batch_size])
        enc = tok(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(dev)
        attn_mask = enc["attention_mask"].to(dev)
        lengths = attn_mask.sum(dim=1) - 1  # index of last real token

        buf: Dict[int, torch.Tensor] = {}
        handles = []
        for li in l_sorted:
            def _hk(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf[idx] = t.detach().float()
            handles.append(layers[li].register_forward_hook(_hk))
        try:
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        b_idx = torch.arange(input_ids.size(0), device=dev)
        mask_f = attn_mask.unsqueeze(-1).float()
        denom = mask_f.sum(dim=1).clamp_min(1.0)
        for li in l_sorted:
            h = buf[li]
            last_h = h[b_idx, lengths].cpu().numpy().astype(np.float32)
            mean_h = ((h * mask_f).sum(dim=1) / denom).cpu().numpy().astype(np.float32)
            last_out[li].append(last_h)
            mean_out[li].append(mean_h)

        if (start // batch_size) % 10 == 0 or start + batch_size >= n_tot:
            print(f"  [extract] {min(start + batch_size, n_tot)}/{n_tot} ({time.time() - t0:.1f}s)", flush=True)

    last_arr = {li: np.concatenate(last_out[li], axis=0) for li in l_sorted}
    mean_arr = {li: np.concatenate(mean_out[li], axis=0) for li in l_sorted}
    return last_arr, mean_arr


def _concat_layers(feat_map: Dict[int, np.ndarray], layers: Sequence[int]) -> np.ndarray:
    return np.concatenate([feat_map[int(li)] for li in layers], axis=-1)


def _fit_score_probe(
    kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    rel_tr: Sequence[str],
    X_ev_pos: np.ndarray,
    X_ev_neg: np.ndarray,
    X_ev_adv: np.ndarray,
    *,
    c_reg: float = 0.25,
    seed: int = 42,
) -> Dict[str, float]:
    """Fit probe on (X_tr, y_tr) and return clean & adv AUROCs + BLEED@95TPR."""
    def _score_sets(score_fn):
        s_pos = score_fn(X_ev_pos)
        s_neg = score_fn(X_ev_neg)
        s_adv = score_fn(X_ev_adv) if len(X_ev_adv) else np.zeros((0,), dtype=np.float32)
        tau = float(np.quantile(s_pos, 0.05)) if len(s_pos) else 0.0
        return {
            "auroc_clean": round(_safe_auroc(s_neg, s_pos), 4),
            "auroc_adv": round(_safe_auroc(s_adv, s_pos), 4),
            "bleed_at_95tpr": round(float(np.mean(s_neg >= tau)), 4) if len(s_neg) else float("nan"),
            "adv_bleed_at_95tpr": round(float(np.mean(s_adv >= tau)), 4) if len(s_adv) else float("nan"),
        }

    if kind == "logreg_scaled":
        scaler = StandardScaler().fit(X_tr)
        clf = LogisticRegression(C=c_reg, max_iter=500, class_weight="balanced", random_state=seed)
        clf.fit(scaler.transform(X_tr), y_tr)
        return _score_sets(lambda X: clf.decision_function(scaler.transform(X)))

    if kind == "logreg_l2":
        X_trn = _l2_norm(X_tr)
        clf = LogisticRegression(C=4.0, max_iter=500, class_weight="balanced", random_state=seed)
        clf.fit(X_trn, y_tr)
        return _score_sets(lambda X: clf.decision_function(_l2_norm(X)))

    if kind == "mlp_2layer":
        X_trn = _l2_norm(X_tr)
        clf = MLPClassifier(
            hidden_layer_sizes=(64,),
            activation="relu",
            alpha=0.1,
            max_iter=400,
            random_state=seed,
        )
        clf.fit(X_trn, y_tr)
        return _score_sets(lambda X: clf.predict_proba(_l2_norm(X))[:, 1])

    if kind == "proto_cosine":
        # Per-relation centroid bank (pos centroids vs neg centroids, max-margin cosine)
        X_trn = _l2_norm(X_tr)
        pos_cents = []
        neg_cents = []
        for r in sorted(set(rel_tr)):
            idx_p = [i for i, rr in enumerate(rel_tr) if rr == r and y_tr[i] == 1]
            idx_n = [i for i, rr in enumerate(rel_tr) if rr == r and y_tr[i] == 0]
            if idx_p:
                pos_cents.append(_l2_norm(X_trn[idx_p].mean(axis=0, keepdims=True))[0])
            if idx_n:
                neg_cents.append(_l2_norm(X_trn[idx_n].mean(axis=0, keepdims=True))[0])
        P = np.stack(pos_cents, axis=0)  # (K_pos, d)
        N = np.stack(neg_cents, axis=0)  # (K_neg, d)
        def _sc(X: np.ndarray) -> np.ndarray:
            Xn = _l2_norm(X)
            return (Xn @ P.T).max(axis=1) - (Xn @ N.T).max(axis=1)
        return _score_sets(_sc)

    if kind == "knn_cosine":
        X_trn = _l2_norm(X_tr)
        pos_m = X_trn[y_tr == 1]
        neg_m = X_trn[y_tr == 0]
        k = min(3, len(pos_m), len(neg_m))
        def _sc(X: np.ndarray) -> np.ndarray:
            Xn = _l2_norm(X)
            sp = np.sort(Xn @ pos_m.T, axis=1)[:, -k:].mean(axis=1)
            sn = np.sort(Xn @ neg_m.T, axis=1)[:, -k:].mean(axis=1)
            return sp - sn
        return _score_sets(_sc)

    if kind == "proto_pos_only":
        # Open-world friendly: ONLY positive relation prototypes (no negative class needed!)
        X_trn = _l2_norm(X_tr)
        pos_cents = []
        for r in sorted(set(rel_tr)):
            idx_p = [i for i, rr in enumerate(rel_tr) if rr == r and y_tr[i] == 1]
            if idx_p:
                pos_cents.append(_l2_norm(X_trn[idx_p].mean(axis=0, keepdims=True))[0])
        P = np.stack(pos_cents, axis=0)
        return _score_sets(lambda X: (_l2_norm(X) @ P.T).max(axis=1))

    raise ValueError(f"Unknown probe kind: {kind}")


def _eval_same_split_cv(
    kind: str,
    X_pos: np.ndarray,
    X_neg: np.ndarray,
    rel_pos: Sequence[str],
    rel_neg: Sequence[str],
    seed: int = 42,
) -> float:
    """5-fold stratified CV within the EVAL set (isolates separability from template shift)."""
    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))]).astype(int)
    rels = list(rel_pos) + list(rel_neg)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    aurocs = []
    for tr_idx, va_idx in skf.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        rel_tr = [rels[i] for i in tr_idx]
        va_pos = X[va_idx][y[va_idx] == 1]
        va_neg = X[va_idx][y[va_idx] == 0]
        res = _fit_score_probe(kind, X_tr, y_tr, rel_tr, va_pos, va_neg, np.zeros((0, X.shape[1])), seed=seed)
        if np.isfinite(res["auroc_clean"]):
            aurocs.append(res["auroc_clean"])
    return round(float(np.mean(aurocs)), 4) if aurocs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--counterfact-path", default=str(DEFAULT_COUNTERFACT_PATH))
    ap.add_argument("--n-facts", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=48)
    ap.add_argument("--cal-per-rel-scaled", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="results/diag_g_rel_root_cause_qwen25_05b.json")
    args = ap.parse_args()

    t_start = time.time()
    print(f"[diag] Loading model={args.model} dtype={args.dtype} device={args.device}", flush=True)
    model, tok = load_model_and_tokenizer(args.model, device=args.device, dtype=args.dtype)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    mid_band = _select_mid_band(n_layers)
    layer_pre = max(0, int(min(mid_band)) - 1)
    tap_layers = sorted(set([0, layer_pre, 6, 9, 12, 15, 18, 21, n_layers - 1]))
    tap_layers = [l for l in tap_layers if 0 <= l < n_layers]
    print(f"[diag] n_layers={n_layers} mid_band={mid_band} layer_pre={layer_pre} tap_layers={tap_layers}", flush=True)

    ds = load_counterfact_benchmark(
        path=args.counterfact_path,
        n_facts=args.n_facts,
        n_stored_rels=24,
        n_ood=args.eval_n,
        n_unstored_rel=args.eval_n,
        n_neighborhood=args.eval_n,
        n_generation=24,
        seed=args.seed,
    )
    stored_rels = list(ds["stored_rels"])
    unstored_rels = list(ds["unstored_rels"])
    eval_n = min(int(args.eval_n), len(ds["in_db_clean_items"]))

    # Exact exp18 CAL prompts
    cal_pos_exp18 = list(ds["cal_stored_prompts"])
    cal_neg_exp18 = list(ds["cal_unstored_prompts"])
    cal_pos_rels_exp18 = [stored_rels[i % len(stored_rels)] for i in range(len(cal_pos_exp18))]
    cal_neg_rels_exp18 = [unstored_rels[i % len(unstored_rels)] for i in range(len(cal_neg_exp18))]

    # Exact exp18 EVAL prompts
    ev_pos_clean = [it.prompt for it in ds["in_db_clean_items"][:eval_n]]
    ev_pos_raw = [it.prompt for it in ds["in_db_raw_items"][:eval_n]]
    ev_neg_clean = [it.prompt for it in ds["unstored_items"][:eval_n]]
    ev_neg_adv = [it.prompt for it in ds["adv_lex_items"][:eval_n]]
    ev_pos_rels = [str(it.metadata.get("relation_id", "?")) for it in ds["in_db_clean_items"][:eval_n]]
    ev_neg_rels = [str(it.metadata.get("relation_id", "?")) for it in ds["unstored_items"][:eval_n]]

    # Scaled CAL prompts (using held-out synthetic-free CounterFact entities from ds['facts'] + distinct templates)
    # Use cal_qa template family (cross-template to eval_qa_clean!)
    rng = np.random.default_rng(args.seed)
    all_ents = [f.entity for f in ds["facts"]]
    scaled_pos_p: List[str] = []
    scaled_pos_r: List[str] = []
    scaled_neg_p: List[str] = []
    scaled_neg_r: List[str] = []
    for r in stored_rels:
        tmpl = _get_rel_template(r)["cal_qa"]
        pick = rng.choice(all_ents, size=min(args.cal_per_rel_scaled, len(all_ents)), replace=False)
        for ent in pick:
            scaled_pos_p.append(wrap_qa(tmpl.format(subj=ent)))
            scaled_pos_r.append(r)
    for r in unstored_rels:
        tmpl = _get_rel_template(r)["cal_qa"]
        pick = rng.choice(all_ents, size=min(args.cal_per_rel_scaled, len(all_ents)), replace=False)
        for ent in pick:
            scaled_neg_p.append(wrap_qa(tmpl.format(subj=ent)))
            scaled_neg_r.append(r)

    print(
        f"[diag] Dataset summary: stored_rels={len(stored_rels)} unstored_rels={len(unstored_rels)} "
        f"exp18_cal=({len(cal_pos_exp18)}+, {len(cal_neg_exp18)}-) "
        f"scaled_cal=({len(scaled_pos_p)}+, {len(scaled_neg_p)}-) "
        f"eval=({len(ev_pos_clean)}+, {len(ev_neg_clean)}-, {len(ev_neg_adv)}adv)",
        flush=True,
    )
    print(f"[diag] Sample CAL_POS: {cal_pos_exp18[0]!r}", flush=True)
    print(f"[diag] Sample EVAL_POS_CLEAN: {ev_pos_clean[0]!r}", flush=True)
    print(f"[diag] Sample CAL_NEG: {cal_neg_exp18[0]!r}", flush=True)
    print(f"[diag] Sample EVAL_NEG_CLEAN: {ev_neg_clean[0]!r}", flush=True)

    # Deduplicate prompts for single extraction pass
    all_prompts_list = (
        cal_pos_exp18 + cal_neg_exp18 + scaled_pos_p + scaled_neg_p
        + ev_pos_clean + ev_pos_raw + ev_neg_clean + ev_neg_adv
    )
    uniq_prompts = list(dict.fromkeys(all_prompts_list))
    p2i = {p: i for i, p in enumerate(uniq_prompts)}
    print(f"[diag] Extracting {len(uniq_prompts)} unique prompts across {len(tap_layers)} layers...", flush=True)
    last_all, mean_all = extract_multilayer_features(model, tok, uniq_prompts, tap_layers, batch_size=args.batch_size)

    def _slice(feat_map: Dict[int, np.ndarray], prompts: Sequence[str]) -> Dict[int, np.ndarray]:
        idxs = [p2i[p] for p in prompts]
        return {li: arr[idxs] for li, arr in feat_map.items()}

    probes = ("logreg_scaled", "logreg_l2", "mlp_2layer", "proto_cosine", "proto_pos_only", "knn_cosine")
    single_configs = [[l] for l in tap_layers]
    multi_configs = [
        [l for l in (layer_pre, 12) if l in tap_layers],
        [l for l in (layer_pre, 18) if l in tap_layers],
        [l for l in (6, 12, 18) if l in tap_layers],
        [l for l in (12, 18, 21) if l in tap_layers],
    ]
    layer_configs = single_configs + [c for c in multi_configs if len(c) > 1]

    report: Dict[str, Any] = {
        "model": args.model,
        "n_layers": n_layers,
        "mid_band": mid_band,
        "layer_pre": layer_pre,
        "tap_layers": tap_layers,
        "counts": {
            "stored_rels": len(stored_rels),
            "unstored_rels": len(unstored_rels),
            "exp18_cal_pos": len(cal_pos_exp18),
            "exp18_cal_neg": len(cal_neg_exp18),
            "scaled_cal_pos": len(scaled_pos_p),
            "scaled_cal_neg": len(scaled_neg_p),
            "eval_pos_clean": len(ev_pos_clean),
            "eval_neg_clean": len(ev_neg_clean),
            "eval_neg_adv": len(ev_neg_adv),
        },
        "samples": {
            "cal_pos": cal_pos_exp18[0],
            "eval_pos_clean": ev_pos_clean[0],
            "cal_neg": cal_neg_exp18[0],
            "eval_neg_clean": ev_neg_clean[0],
        },
        "results": {},
    }

    for pool_name, feat_map in (("last_token", last_all), ("mean_question", mean_all)):
        cp_e = _slice(feat_map, cal_pos_exp18)
        cn_e = _slice(feat_map, cal_neg_exp18)
        cp_s = _slice(feat_map, scaled_pos_p)
        cn_s = _slice(feat_map, scaled_neg_p)
        ep_c = _slice(feat_map, ev_pos_clean)
        en_c = _slice(feat_map, ev_neg_clean)
        en_a = _slice(feat_map, ev_neg_adv)

        pool_res: Dict[str, Any] = {}
        print(f"\n=== POOL: {pool_name} ===", flush=True)
        print(
            f"{'layers':<12} {'probe':<16} {'exp18_cln':>9} {'exp18_adv':>9} {'scl_cln':>9} {'scl_adv':>9} {'cv_eval':>9}",
            flush=True,
        )
        for cfg in layer_configs:
            key = "L" + "_".join(str(c) for c in cfg)
            X_cp_e = _concat_layers(cp_e, cfg)
            X_cn_e = _concat_layers(cn_e, cfg)
            X_cp_s = _concat_layers(cp_s, cfg)
            X_cn_s = _concat_layers(cn_s, cfg)
            X_ep_c = _concat_layers(ep_c, cfg)
            X_en_c = _concat_layers(en_c, cfg)
            X_en_a = _concat_layers(en_a, cfg)

            X_tr_e = np.concatenate([X_cp_e, X_cn_e], axis=0)
            y_tr_e = np.concatenate([np.ones(len(X_cp_e)), np.zeros(len(X_cn_e))])
            rel_tr_e = cal_pos_rels_exp18 + cal_neg_rels_exp18

            X_tr_s = np.concatenate([X_cp_s, X_cn_s], axis=0)
            y_tr_s = np.concatenate([np.ones(len(X_cp_s)), np.zeros(len(X_cn_s))])
            rel_tr_s = scaled_pos_r + scaled_neg_r

            cfg_res: Dict[str, Any] = {}
            for pk in probes:
                r_exp18 = _fit_score_probe(pk, X_tr_e, y_tr_e, rel_tr_e, X_ep_c, X_en_c, X_en_a, seed=args.seed)
                r_scaled = _fit_score_probe(pk, X_tr_s, y_tr_s, rel_tr_s, X_ep_c, X_en_c, X_en_a, seed=args.seed)
                cv_ev = _eval_same_split_cv(pk, X_ep_c, X_en_c, ev_pos_rels, ev_neg_rels, seed=args.seed)
                cfg_res[pk] = {"exp18_cal": r_exp18, "scaled_cal": r_scaled, "eval_5fold_cv": cv_ev}
                print(
                    f"{key:<12} {pk:<16} {r_exp18['auroc_clean']:>9.4f} {r_exp18['auroc_adv']:>9.4f} "
                    f"{r_scaled['auroc_clean']:>9.4f} {r_scaled['auroc_adv']:>9.4f} {cv_ev:>9.4f}",
                    flush=True,
                )
            pool_res[key] = cfg_res
        report["results"][pool_name] = pool_res

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report["elapsed_sec"] = round(time.time() - t_start, 2)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[diag] Saved {out_path} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
