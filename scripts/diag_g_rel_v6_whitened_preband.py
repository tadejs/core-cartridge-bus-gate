#!/usr/bin/env python3
"""Stage 1b fast diagnostic (v6): Shrinkage-LDA & scale-calibrated OvR on CounterFact.

Tests strictly causal 1-pass pre-band heads (<= L3) vs transition layers (L4, L5, L6):
  - Two leak-free CAL regimes: `qa_only` (no __prose__) vs `qa_plus_cloze` (with __prose__)
  - Two fast causal poolings: `mean_content` and `mean_all`
  - 7 fast scale-calibrated heads:
      slda_pos_01, slda_pos_03, slda_margin_01, slda_margin_03,
      ovr_prob_max, ovr_unit_max, abtt_proto_margin
  - Full metric suite: auroc_clean, auroc_raw, auroc_adv, auroc_with_adv,
    auroc_prose (vs l_eval_texts), auroc_unseen_neg (2-fold 5/5 open-world split),
    plus LOTO CV threshold calibration on top 8 strictly pre-band configs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ccbg.benchmarks import wrap_qa
from ccbg.bus_controller import _select_mid_band
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer
from ccbg.realworld_benchmarks import (
    COUNTERFACT_REL_TEMPLATES,
    DEFAULT_COUNTERFACT_PATH,
    _norm_subj,
    load_counterfact_benchmark,
)
from diag_g_rel_v5_causal_fix import (
    CAL_MULTI_TEMPLATES,
    _apply_abtt_l2,
    _bleed_at_tpr,
    _find_content_span,
    _fit_abtt,
    _l2_norm,
    _orthogonal_basis,
    _safe_auroc,
)


# 1 strictly disjoint declarative/cloze CAL template per CounterFact Wikidata relation.
# Must NEVER match train_cloze, eval_cloze_clean, train_qa, or eval_qa_clean.
CAL_CLOZE_TEMPLATES: Dict[str, str] = {
    "P30": "Recorded continent for {subj}:",
    "P27": "Legal nationality held by {subj}:",
    "P413": "Listed athletic position of {subj}:",
    "P1412": "Spoken tongue recorded for {subj}:",
    "P103": "Childhood native tongue of {subj}:",
    "P176": "Manufacturing firm behind {subj}:",
    "P495": "Country where {subj} started:",
    "P37": "Official state tongue in {subj}:",
    "P17": "Sovereign country enclosing {subj}:",
    "P136": "Listed musical style of {subj}:",
    "P937": "City where {subj} pursued work:",
    "P106": "Recorded vocation of {subj}:",
    "P20": "Location of death for {subj}:",
    "P449": "Original broadcasting channel of {subj}:",
    "P19": "Town of birth for {subj}:",
    "P740": "Founding town of {subj}:",
    "P159": "Corporate headquarters city for {subj}:",
    "P364": "Original release tongue of {subj}:",
    "P131": "Administrative unit governing {subj}:",
    "P190": "Paired twin municipality of {subj}:",
    "P276": "Physical site hosting {subj}:",
    "P178": "Software maker developing {subj}:",
    "P101": "Academic discipline pursued by {subj}:",
    "P1303": "Musical instrument mastered by {subj}:",
    "P39": "Official post held by {subj}:",
    "P127": "Legal proprietor listed for {subj}:",
    "P140": "Religious faith observed by {subj}:",
    "P108": "Employing institution of {subj}:",
    "P641": "Athletic sport associated with {subj}:",
    "P138": "Person inspiring the name of {subj}:",
    "P407": "Language used to author {subj}:",
    "P463": "Organization listing {subj} as member:",
    "P36": "Governing capital city for {subj}:",
    "P264": "Recording company releasing {subj}:",
}


@torch.no_grad()
def extract_two_pools(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 16,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Fast single-pass extraction of `mean_content` and `mean_all` with exact right-padding."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    l_sorted = sorted(set(int(li) for li in layer_indices))
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    spans = [_find_content_span(tok, p, s) for p, s in zip(prompts, seqs)]
    out_bufs: Dict[str, Dict[int, List[np.ndarray]]] = {
        pn: {li: [] for li in l_sorted} for pn in ("mean_all", "mean_content")
    }
    t0 = time.time()
    n_tot = len(seqs)
    bs = max(1, int(batch_size))
    for st in range(0, n_tot, bs):
        batch = seqs[st : st + bs]
        b_spans = spans[st : st + bs]
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(batch), mlen), dtype=torch.long)
        lens: List[int] = []
        for bi, s in enumerate(batch):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
            lens.append(len(s))

        buf: Dict[int, torch.Tensor] = {}
        handles = []
        for li in l_sorted:
            def _hk(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf[idx] = t.detach().float()
            handles.append(layers[li].register_forward_hook(_hk))
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
        except TypeError:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
        finally:
            for h in handles:
                h.remove()

        for li in l_sorted:
            t = buf[li].cpu().numpy().astype(np.float32)
            b_ma, b_mc = [], []
            for bi, slen in enumerate(lens):
                seq_h = t[bi, :slen, :]
                c0, c1 = b_spans[bi]
                c_h = seq_h[c0:c1] if c1 > c0 else seq_h
                b_ma.append(seq_h.mean(axis=0))
                b_mc.append(c_h.mean(axis=0))
            out_bufs["mean_all"][li].append(np.stack(b_ma, axis=0))
            out_bufs["mean_content"][li].append(np.stack(b_mc, axis=0))

        if ((st // bs) % 15 == 0) or (st + bs >= n_tot):
            print(f"  [extract] {min(st + bs, n_tot)}/{n_tot} ({time.time() - t0:.1f}s)", flush=True)

    return {
        pn: {li: np.concatenate(out_bufs[pn][li], axis=0) for li in l_sorted}
        for pn in ("mean_all", "mean_content")
    }


def _build_cal_sets(
    ds: Dict[str, Any],
    cf_path: str,
    ents_per_rel_tmpl: int,
    seed: int,
) -> Dict[str, Any]:
    """Build strictly leak-free `qa_only` and `qa_plus_cloze` CAL sets from cal_gate_subjects only."""
    stored_rels = list(ds["stored_rels"])
    unstored_rels = list(ds["unstored_rels"])
    all_rels = stored_rels + unstored_rels

    forbidden_tmpls = set()
    for r in all_rels:
        t = COUNTERFACT_REL_TEMPLATES[r]
        for k in ("train_qa", "train_cloze", "eval_qa_clean", "eval_cloze_clean"):
            forbidden_tmpls.add(t[k].strip().lower())
    for r in all_rels:
        assert r in CAL_MULTI_TEMPLATES and len(CAL_MULTI_TEMPLATES[r]) == 5
        assert r in CAL_CLOZE_TEMPLATES
        for tmpl in CAL_MULTI_TEMPLATES[r]:
            assert tmpl.strip().lower() not in forbidden_tmpls, f"QA leak {r}: {tmpl!r}"
        assert CAL_CLOZE_TEMPLATES[r].strip().lower() not in forbidden_tmpls, f"Cloze leak {r}"

    cal_subj_norm = set(ds["_sets"]["cal_gate_subjects"])
    other_subjs = (
        set(ds["_sets"]["in_db_subjects"])
        | set(ds["_sets"]["ood_subjects"])
        | set(ds["_sets"]["neighborhood_subjects"])
        | set(ds["_sets"]["generation_subjects"])
        | set(ds["_sets"]["null_anchor_subjects"])
        | set(ds["_sets"]["l_cal_subjects"])
        | set(ds["_sets"]["l_eval_subjects"])
    )
    assert cal_subj_norm.isdisjoint(other_subjs), "cal_gate_subjects overlaps other splits!"

    raw_cases = json.loads(Path(cf_path).read_text(encoding="utf-8"))
    norm_to_orig: Dict[str, str] = {}
    for c in raw_cases:
        subj = c["requested_rewrite"]["subject"].strip()
        sn = _norm_subj(subj)
        if sn in cal_subj_norm and sn not in norm_to_orig:
            norm_to_orig[sn] = subj
    cal_entities = [norm_to_orig[sn] for sn in sorted(norm_to_orig)]
    assert len(cal_entities) >= 8

    forbidden_prompts = (
        set(ds["_sets"]["train_prompts"])
        | set(ds["_sets"]["eval_prompts"])
        | set(ds["_sets"]["null_anchor_prompts"])
    )
    rng = np.random.default_rng(seed)
    k_pick = min(int(ents_per_rel_tmpl), len(cal_entities))

    qa_pos_p, qa_pos_r, qa_pos_t = [], [], []
    qa_neg_p, qa_neg_r, qa_neg_t = [], [], []
    cz_pos_p, cz_pos_r, cz_pos_t = [], [], []
    cz_neg_p, cz_neg_r, cz_neg_t = [], [], []

    for r in stored_rels:
        for t_idx, tmpl in enumerate(CAL_MULTI_TEMPLATES[r]):
            for ent in rng.choice(cal_entities, size=k_pick, replace=False):
                p = wrap_qa(tmpl.format(subj=ent))
                assert p not in forbidden_prompts, f"Prompt leak: {p!r}"
                qa_pos_p.append(p)
                qa_pos_r.append(r)
                qa_pos_t.append(t_idx)
        for ent in rng.choice(cal_entities, size=k_pick, replace=False):
            p = CAL_CLOZE_TEMPLATES[r].format(subj=ent)
            assert p not in forbidden_prompts, f"Cloze prompt leak: {p!r}"
            cz_pos_p.append(p)
            cz_pos_r.append(r)
            cz_pos_t.append(5)

    for r in unstored_rels:
        for t_idx, tmpl in enumerate(CAL_MULTI_TEMPLATES[r]):
            for ent in rng.choice(cal_entities, size=k_pick, replace=False):
                p = wrap_qa(tmpl.format(subj=ent))
                assert p not in forbidden_prompts, f"Neg prompt leak: {p!r}"
                qa_neg_p.append(p)
                qa_neg_r.append(r)
                qa_neg_t.append(t_idx)
        for ent in rng.choice(cal_entities, size=k_pick, replace=False):
            p = CAL_CLOZE_TEMPLATES[r].format(subj=ent)
            assert p not in forbidden_prompts, f"Neg cloze leak: {p!r}"
            cz_neg_p.append(p)
            cz_neg_r.append(r)
            cz_neg_t.append(5)

    prose_p = list(ds["l_cal_texts"])
    for p in prose_p:
        assert p not in forbidden_prompts

    return {
        "n_cal_entities": len(cal_entities),
        "qa_pos_p": qa_pos_p, "qa_pos_r": qa_pos_r, "qa_pos_t": qa_pos_t,
        "qa_neg_p": qa_neg_p, "qa_neg_r": qa_neg_r, "qa_neg_t": qa_neg_t,
        "cz_pos_p": cz_pos_p, "cz_pos_r": cz_pos_r, "cz_pos_t": cz_pos_t,
        "cz_neg_p": cz_neg_p, "cz_neg_r": cz_neg_r, "cz_neg_t": cz_neg_t,
        "prose_p": prose_p,
    }


class _ShrinkageLDAWhitener:
    """Exact closed-form Σ_reg^{-1/2} via thin-SVD (fast for arbitrary d, zero approximation)."""

    def __init__(self, X_rel: np.ndarray, rel_labels: Sequence[str], lam: float) -> None:
        self.mu = X_rel.mean(axis=0, keepdims=True).astype(np.float64)
        n, d = X_rel.shape
        rel_arr = np.asarray(rel_labels)
        classes = sorted(set(rel_labels))
        residuals = np.empty_like(X_rel, dtype=np.float64)
        for c in classes:
            m = rel_arr == c
            residuals[m] = X_rel[m].astype(np.float64) - X_rel[m].astype(np.float64).mean(axis=0, keepdims=True)
        # Scale R so Σ_W = R^T R
        R = residuals / np.sqrt(max(1.0, float(n)))
        _, s, vt = np.linalg.svd(R, full_matrices=False)
        trace_sw = float(np.sum(s * s))
        self.alpha = max(1e-8, float(lam) * (trace_sw / max(1, d)))
        self.lam = float(lam)
        self.vt = vt.astype(np.float32)
        eig_reg = (1.0 - self.lam) * (s * s) + self.alpha
        self.alpha_inv_sqrt = float(self.alpha ** -0.5)
        self.delta_scale = ((eig_reg ** -0.5) - self.alpha_inv_sqrt).astype(np.float32)

    def transform_l2(self, X: np.ndarray) -> np.ndarray:
        xc = (X.astype(np.float32) - self.mu.astype(np.float32))
        proj = xc @ self.vt.T
        xw = self.alpha_inv_sqrt * xc + (proj * self.delta_scale) @ self.vt
        return _l2_norm(xw).astype(np.float32)


def _fit_score_v6_heads(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    rel_tr: Sequence[str],
    stored_rels_set: set[str],
    eval_sets: Dict[str, np.ndarray],
    *,
    heads: Sequence[str],
    seed: int = 42,
) -> Dict[str, Dict[str, np.ndarray]]:
    scores_out: Dict[str, Dict[str, np.ndarray]] = {}
    rel_arr = np.asarray(rel_tr)
    is_rel = rel_arr != "__prose__"

    # Shrinkage-LDA heads (fit strictly on relation examples in X_tr — zero unseen/prose distortion)
    for lam, tag in ((0.1, "01"), (0.3, "03")):
        h_pos = f"slda_pos_{tag}"
        h_mar = f"slda_margin_{tag}"
        if (h_pos not in heads) and (h_mar not in heads):
            continue
        wh = _ShrinkageLDAWhitener(X_tr[is_rel], [r for r in rel_tr if r != "__prose__"], lam=lam)
        Z_rel = wh.transform_l2(X_tr[is_rel])
        rel_only = [r for r in rel_tr if r != "__prose__"]
        rel_o_arr = np.asarray(rel_only)
        pos_cents, neg_cents = [], []
        for c in sorted(set(rel_only)):
            m = rel_o_arr == c
            cent = _l2_norm(Z_rel[m].mean(axis=0, keepdims=True))[0]
            if c in stored_rels_set:
                pos_cents.append(cent)
            else:
                neg_cents.append(cent)
        P = np.stack(pos_cents, axis=0)
        N = np.stack(neg_cents, axis=0) if neg_cents else None
        Z_ev = {k: wh.transform_l2(v) for k, v in eval_sets.items()}
        if h_pos in heads:
            scores_out[h_pos] = {k: (v @ P.T).max(axis=1).astype(np.float32) for k, v in Z_ev.items()}
        if h_mar in heads:
            scores_out[h_mar] = {
                k: ((v @ P.T).max(axis=1) - (0.5 * (v @ N.T).max(axis=1) if N is not None else 0.0)).astype(np.float32)
                for k, v in Z_ev.items()
            }

    # ABTT-L2 heads
    need_abtt = any(h in heads for h in ("ovr_prob_max", "ovr_unit_max", "abtt_proto_margin"))
    if need_abtt:
        mu, u = _fit_abtt(X_tr, r=3)
        Z_tr = _apply_abtt_l2(X_tr, mu, u)
        Z_ev = {k: _apply_abtt_l2(v, mu, u) for k, v in eval_sets.items()}

        if "abtt_proto_margin" in heads:
            pos_cents, neg_cents = [], []
            for r in sorted(set(rel_tr)):
                if r == "__prose__":
                    continue
                m = rel_arr == r
                cent = _l2_norm(Z_tr[m].mean(axis=0, keepdims=True))[0]
                if r in stored_rels_set:
                    pos_cents.append(cent)
                else:
                    neg_cents.append(cent)
            P = np.stack(pos_cents, axis=0)
            N = np.stack(neg_cents, axis=0) if neg_cents else None
            scores_out["abtt_proto_margin"] = {
                k: ((v @ P.T).max(axis=1) - ((v @ N.T).max(axis=1) if N is not None else 0.0)).astype(np.float32)
                for k, v in Z_ev.items()
            }

        V = _orthogonal_basis(Z_tr)
        Zt = (Z_tr @ V) if V is not None else Z_tr
        Ze = {k: (v @ V) if V is not None else v for k, v in Z_ev.items()}
        s_rels = sorted(r for r in set(rel_tr) if r in stored_rels_set)

        if "ovr_prob_max" in heads:
            mats: Dict[str, List[np.ndarray]] = {k: [] for k in Ze}
            for r in s_rels:
                yr = (rel_arr == r).astype(int)
                if yr.sum() == 0 or yr.sum() == len(yr):
                    continue
                clf = LogisticRegression(C=2.0, max_iter=400, class_weight=None, random_state=seed)
                clf.fit(Zt, yr)
                for k, v in Ze.items():
                    mats[k].append(clf.predict_proba(v)[:, 1].astype(np.float32))
            scores_out["ovr_prob_max"] = {
                k: np.stack(ms, axis=1).max(axis=1) for k, ms in mats.items()
            }

        if "ovr_unit_max" in heads:
            mats_u: Dict[str, List[np.ndarray]] = {k: [] for k in Ze}
            for r in s_rels:
                yr = (rel_arr == r).astype(int)
                if yr.sum() == 0 or yr.sum() == len(yr):
                    continue
                clf = LogisticRegression(C=4.0, max_iter=400, class_weight="balanced", random_state=seed)
                clf.fit(Zt, yr)
                w = clf.coef_.reshape(-1).astype(np.float32)
                wn = float(np.linalg.norm(w))
                w_unit = w / max(wn, 1e-8)
                tr_pos_s = Zt[yr == 1] @ w_unit
                p_mu = float(tr_pos_s.mean())
                p_sd = max(1e-4, float(tr_pos_s.std()))
                for k, v in Ze.items():
                    mats_u[k].append(((v @ w_unit) - p_mu) / p_sd)
            scores_out["ovr_unit_max"] = {
                k: np.stack(ms, axis=1).max(axis=1).astype(np.float32) for k, ms in mats_u.items()
            }

    return scores_out


def _loto_tau_eval(
    X_pos: np.ndarray, pos_rels: Sequence[str], pos_tids: Sequence[int],
    X_neg: np.ndarray, neg_rels: Sequence[str], neg_tids: Sequence[int],
    X_prose: Optional[np.ndarray],
    stored_rels_set: set[str],
    eval_sets: Dict[str, np.ndarray],
    head: str,
    *,
    seed: int = 42,
    unseen_neg_rels: Optional[set[str]] = None,
) -> Dict[str, Any]:
    pos_t_arr = np.asarray(pos_tids)
    neg_t_arr = np.asarray(neg_tids)
    keep_neg = np.array([(r not in unseen_neg_rels) for r in neg_rels], dtype=bool) if unseen_neg_rels else np.ones(len(neg_rels), dtype=bool)
    oof_pos_scores = []
    # LOTO over QA template ids 0..4 (always keep cloze tid=5 in train if present)
    for held_t in range(5):
        tr_p = pos_t_arr != held_t
        va_p = pos_t_arr == held_t
        tr_n = keep_neg & (neg_t_arr != held_t)
        parts_x = [X_pos[tr_p], X_neg[tr_n]]
        parts_y = [np.ones(int(tr_p.sum())), np.zeros(int(tr_n.sum()))]
        parts_r = [pos_rels[i] for i in np.where(tr_p)[0]] + [neg_rels[i] for i in np.where(tr_n)[0]]
        if X_prose is not None and len(X_prose):
            parts_x.append(X_prose)
            parts_y.append(np.zeros(len(X_prose)))
            parts_r.extend(["__prose__"] * len(X_prose))
        res = _fit_score_v6_heads(
            np.concatenate(parts_x, axis=0), np.concatenate(parts_y, axis=0), parts_r,
            stored_rels_set, {"va_pos": X_pos[va_p]}, heads=(head,), seed=seed,
        )
        oof_pos_scores.append(res[head]["va_pos"])
    oof_pos = np.concatenate(oof_pos_scores, axis=0)

    parts_x = [X_pos, X_neg[keep_neg]]
    parts_y = [np.ones(len(X_pos)), np.zeros(int(keep_neg.sum()))]
    parts_r = list(pos_rels) + [neg_rels[i] for i in np.where(keep_neg)[0]]
    if X_prose is not None and len(X_prose):
        parts_x.append(X_prose)
        parts_y.append(np.zeros(len(X_prose)))
        parts_r.extend(["__prose__"] * len(X_prose))
    ev_final = _fit_score_v6_heads(
        np.concatenate(parts_x, axis=0), np.concatenate(parts_y, axis=0), parts_r,
        stored_rels_set, eval_sets, heads=(head,), seed=seed,
    )[head]

    out: Dict[str, Any] = {}
    for target_tpr in (0.90, 0.95):
        tau = float(np.quantile(oof_pos, 1.0 - target_tpr))
        key = f"tpr_{int(target_tpr * 100)}"
        d = {
            "tau": round(tau, 4),
            "pass_clean": round(float(np.mean(ev_final["ev_pos_clean"] >= tau)), 4),
            "pass_raw": round(float(np.mean(ev_final["ev_pos_raw"] >= tau)), 4),
            "bleed_clean": round(float(np.mean(ev_final["ev_neg_clean"] >= tau)), 4),
            "bleed_adv": round(float(np.mean(ev_final["ev_neg_adv"] >= tau)), 4),
            "bleed_prose": round(float(np.mean(ev_final["ev_prose"] >= tau)), 4),
        }
        if "ev_neg_unseen" in ev_final:
            d["bleed_unseen"] = round(float(np.mean(ev_final["ev_neg_unseen"] >= tau)), 4)
        out[key] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--counterfact-path", default=DEFAULT_COUNTERFACT_PATH)
    ap.add_argument("--n-facts", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=48)
    ap.add_argument("--ents-per-rel-tmpl", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="results/diag_g_rel_v6_whitened_preband.json")
    args = ap.parse_args()

    t_start = time.time()
    print(f"[v6] Loading model={args.model} dtype={args.dtype} device={args.device}", flush=True)
    model, tok = load_model_and_tokenizer(args.model, device=args.device, dtype=args.dtype)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    mid_band = _select_mid_band(n_layers)
    layer_pre = max(0, int(min(mid_band)) - 1)
    tap_layers = sorted(set(list(range(0, min(n_layers, max(layer_pre + 4, 7))))))
    print(f"[v6] n_layers={n_layers} mid_band={mid_band} layer_pre={layer_pre} tap_layers={tap_layers}", flush=True)

    ds = load_counterfact_benchmark(
        path=args.counterfact_path,
        n_facts=args.n_facts,
        n_stored_rels=24,
        n_ood=args.eval_n,
        n_unstored_rel=args.eval_n,
        n_neighborhood=args.eval_n,
        n_generation=max(16, min(48, args.eval_n)),
        seed=args.seed,
    )
    assert ds["audit"]["all_clean"], f"Disjointness audit failed: {ds['audit']}"
    stored_rels_set = set(ds["stored_rels"])
    unstored_rels = list(ds["unstored_rels"])
    eval_n = min(int(args.eval_n), len(ds["in_db_clean_items"]))

    cal = _build_cal_sets(ds, args.counterfact_path, args.ents_per_rel_tmpl, args.seed)
    ev_pos_clean = [it.prompt for it in ds["in_db_clean_items"][:eval_n]]
    ev_pos_raw = [it.prompt for it in ds["in_db_raw_items"][:eval_n]]
    ev_neg_clean = [it.prompt for it in ds["unstored_items"][:eval_n]]
    ev_neg_adv = [it.prompt for it in ds["adv_lex_items"][:eval_n]]
    ev_prose = list(ds["l_eval_texts"])
    ev_neg_clean_rels = [str(it.metadata.get("relation_id", "?")) for it in ds["unstored_items"][:eval_n]]

    all_prompts = (
        cal["qa_pos_p"] + cal["qa_neg_p"] + cal["cz_pos_p"] + cal["cz_neg_p"] + cal["prose_p"]
        + ev_pos_clean + ev_pos_raw + ev_neg_clean + ev_neg_adv + ev_prose
    )
    uniq = list(dict.fromkeys(all_prompts))
    p2i = {p: i for i, p in enumerate(uniq)}
    print(f"[v6] Extracting {len(uniq)} unique prompts across layers {tap_layers}...", flush=True)
    feats = extract_two_pools(model, tok, uniq, tap_layers, batch_size=args.batch_size)

    def _sl(pool: str, prompts: Sequence[str], layers: Sequence[int]) -> np.ndarray:
        idxs = [p2i[p] for p in prompts]
        return np.concatenate([feats[pool][int(li)][idxs] for li in layers], axis=-1)

    layer_cfgs = [[l] for l in tap_layers]
    if layer_pre >= 1:
        layer_cfgs.append([layer_pre - 1, layer_pre])
    if layer_pre >= 3:
        layer_cfgs.append(list(range(0, layer_pre + 1)))

    heads = (
        "slda_pos_01", "slda_pos_03",
        "slda_margin_01", "slda_margin_03",
        "ovr_prob_max", "ovr_unit_max",
        "abtt_proto_margin",
    )
    u_sorted = sorted(unstored_rels)
    half = len(u_sorted) // 2
    unseen_folds = [set(u_sorted[:half]), set(u_sorted[half:])]

    all_rows: List[Dict[str, Any]] = []
    regimes = ("qa_only", "qa_plus_cloze")
    pools = ("mean_content", "mean_all")

    for regime in regimes:
        for pool in pools:
            print(f"\n=== REGIME: {regime} | POOL: {pool} ===", flush=True)
            print(
                f"{'layers':<10} {'head':<18} {'cln':>6} {'raw':>6} {'adv':>6} {'w_adv':>6} {'prose':>6} {'uns':>6} {'b90_c':>6} {'b90_u':>6}",
                flush=True,
            )
            for lcfg in layer_cfgs:
                lkey = "L" + "_".join(str(x) for x in lcfg)
                is_pre = max(lcfg) <= layer_pre

                if regime == "qa_only":
                    pos_p, pos_r, pos_t = cal["qa_pos_p"], cal["qa_pos_r"], cal["qa_pos_t"]
                    neg_p, neg_r, neg_t = cal["qa_neg_p"], cal["qa_neg_r"], cal["qa_neg_t"]
                    X_prose_tr = None
                else:
                    pos_p = cal["qa_pos_p"] + cal["cz_pos_p"]
                    pos_r = cal["qa_pos_r"] + cal["cz_pos_r"]
                    pos_t = cal["qa_pos_t"] + cal["cz_pos_t"]
                    neg_p = cal["qa_neg_p"] + cal["cz_neg_p"]
                    neg_r = cal["qa_neg_r"] + cal["cz_neg_r"]
                    neg_t = cal["qa_neg_t"] + cal["cz_neg_t"]
                    X_prose_tr = _sl(pool, cal["prose_p"], lcfg)

                X_pos = _sl(pool, pos_p, lcfg)
                X_neg = _sl(pool, neg_p, lcfg)
                ev_sets = {
                    "ev_pos_clean": _sl(pool, ev_pos_clean, lcfg),
                    "ev_pos_raw": _sl(pool, ev_pos_raw, lcfg),
                    "ev_neg_clean": _sl(pool, ev_neg_clean, lcfg),
                    "ev_neg_adv": _sl(pool, ev_neg_adv, lcfg),
                    "ev_prose": _sl(pool, ev_prose, lcfg),
                }

                parts_x = [X_pos, X_neg]
                parts_y = [np.ones(len(X_pos)), np.zeros(len(X_neg))]
                parts_r = list(pos_r) + list(neg_r)
                if X_prose_tr is not None:
                    parts_x.append(X_prose_tr)
                    parts_y.append(np.zeros(len(X_prose_tr)))
                    parts_r.extend(["__prose__"] * len(X_prose_tr))
                sc_a = _fit_score_v6_heads(
                    np.concatenate(parts_x, axis=0), np.concatenate(parts_y, axis=0), parts_r,
                    stored_rels_set, ev_sets, heads=heads, seed=args.seed,
                )

                uns_aurocs: Dict[str, List[float]] = {h: [] for h in heads}
                uns_b90s: Dict[str, List[float]] = {h: [] for h in heads}
                for unseen_set in unseen_folds:
                    keep_n = np.array([r not in unseen_set for r in neg_r], dtype=bool)
                    ev_u_idx = [i for i, r in enumerate(ev_neg_clean_rels) if r in unseen_set]
                    if not ev_u_idx:
                        continue
                    px = [X_pos, X_neg[keep_n]]
                    py = [np.ones(len(X_pos)), np.zeros(int(keep_n.sum()))]
                    pr = list(pos_r) + [neg_r[i] for i in np.where(keep_n)[0]]
                    if X_prose_tr is not None:
                        px.append(X_prose_tr)
                        py.append(np.zeros(len(X_prose_tr)))
                        pr.extend(["__prose__"] * len(X_prose_tr))
                    ev_b = {
                        "ev_pos_clean": ev_sets["ev_pos_clean"],
                        "ev_neg_unseen": ev_sets["ev_neg_clean"][ev_u_idx],
                    }
                    sc_b = _fit_score_v6_heads(
                        np.concatenate(px, axis=0), np.concatenate(py, axis=0), pr,
                        stored_rels_set, ev_b, heads=heads, seed=args.seed,
                    )
                    for h in heads:
                        uns_aurocs[h].append(_safe_auroc(sc_b[h]["ev_neg_unseen"], sc_b[h]["ev_pos_clean"]))
                        uns_b90s[h].append(_bleed_at_tpr(sc_b[h]["ev_neg_unseen"], sc_b[h]["ev_pos_clean"], 0.90))

                for h in heads:
                    sp_c = sc_a[h]["ev_pos_clean"]
                    sp_r = sc_a[h]["ev_pos_raw"]
                    sn_c = sc_a[h]["ev_neg_clean"]
                    sn_a = sc_a[h]["ev_neg_adv"]
                    sn_p = sc_a[h]["ev_prose"]
                    row = {
                        "regime": regime,
                        "pool": pool,
                        "layers": lkey,
                        "is_pre_band": is_pre,
                        "head": h,
                        "auroc_clean": round(_safe_auroc(sn_c, sp_c), 4),
                        "auroc_raw": round(_safe_auroc(sn_c, sp_r), 4),
                        "auroc_adv": round(_safe_auroc(sn_a, sp_c), 4),
                        "auroc_with_adv": round(_safe_auroc(np.concatenate([sn_c, sn_a]), sp_c), 4),
                        "auroc_prose": round(_safe_auroc(sn_p, sp_c), 4),
                        "auroc_unseen_neg": round(float(np.mean(uns_aurocs[h])), 4) if uns_aurocs[h] else float("nan"),
                        "bleed90_clean": round(_bleed_at_tpr(sn_c, sp_c, 0.90), 4),
                        "bleed95_clean": round(_bleed_at_tpr(sn_c, sp_c, 0.95), 4),
                        "bleed90_unseen": round(float(np.mean(uns_b90s[h])), 4) if uns_b90s[h] else float("nan"),
                    }
                    all_rows.append(row)
                    print(
                        f"{lkey:<10} {h:<18} {row['auroc_clean']:>6.4f} {row['auroc_raw']:>6.4f} "
                        f"{row['auroc_adv']:>6.4f} {row['auroc_with_adv']:>6.4f} {row['auroc_prose']:>6.4f} "
                        f"{row['auroc_unseen_neg']:>6.4f} {row['bleed90_clean']:>6.4f} {row['bleed90_unseen']:>6.4f}",
                        flush=True,
                    )

    # LOTO calibration on top 8 strictly pre-band (<= layer_pre) configs
    pre_rows = [r for r in all_rows if r["is_pre_band"]]
    pre_rows.sort(
        key=lambda r: (r["auroc_clean"] + r["auroc_unseen_neg"] + 0.5 * r["auroc_with_adv"] + 0.25 * r["auroc_prose"]),
        reverse=True,
    )
    loto_reports = []
    print("\n=== TOP 8 STRICTLY PRE-BAND (<= L3) WITH LOTO TAU CALIBRATION ===", flush=True)
    for row in pre_rows[:8]:
        lcfg = [int(x) for x in row["layers"][1:].split("_")]
        pool = row["pool"]
        regime = row["regime"]
        head = row["head"]
        if regime == "qa_only":
            pos_p, pos_r, pos_t = cal["qa_pos_p"], cal["qa_pos_r"], cal["qa_pos_t"]
            neg_p, neg_r, neg_t = cal["qa_neg_p"], cal["qa_neg_r"], cal["qa_neg_t"]
            X_prose_tr = None
        else:
            pos_p = cal["qa_pos_p"] + cal["cz_pos_p"]
            pos_r = cal["qa_pos_r"] + cal["cz_pos_r"]
            pos_t = cal["qa_pos_t"] + cal["cz_pos_t"]
            neg_p = cal["qa_neg_p"] + cal["cz_neg_p"]
            neg_r = cal["qa_neg_r"] + cal["cz_neg_r"]
            neg_t = cal["qa_neg_t"] + cal["cz_neg_t"]
            X_prose_tr = _sl(pool, cal["prose_p"], lcfg)
        X_pos = _sl(pool, pos_p, lcfg)
        X_neg = _sl(pool, neg_p, lcfg)
        ev_sets = {
            "ev_pos_clean": _sl(pool, ev_pos_clean, lcfg),
            "ev_pos_raw": _sl(pool, ev_pos_raw, lcfg),
            "ev_neg_clean": _sl(pool, ev_neg_clean, lcfg),
            "ev_neg_adv": _sl(pool, ev_neg_adv, lcfg),
            "ev_prose": _sl(pool, ev_prose, lcfg),
        }
        la = _loto_tau_eval(X_pos, pos_r, pos_t, X_neg, neg_r, neg_t, X_prose_tr, stored_rels_set, ev_sets, head, seed=args.seed)
        ev_u_idx = [i for i, r in enumerate(ev_neg_clean_rels) if r in unseen_folds[0]]
        ev_u = dict(ev_sets)
        ev_u["ev_neg_unseen"] = ev_sets["ev_neg_clean"][ev_u_idx]
        lb = _loto_tau_eval(X_pos, pos_r, pos_t, X_neg, neg_r, neg_t, X_prose_tr, stored_rels_set, ev_u, head, seed=args.seed, unseen_neg_rels=unseen_folds[0])
        rep = {**row, "loto_a": la, "loto_b_fold0": lb}
        loto_reports.append(rep)
        t90 = la["tpr_90"]
        print(
            f"  {regime:<14} {pool:<13} {row['layers']:<9} {head:<18} "
            f"cln={row['auroc_clean']:.4f} uns={row['auroc_unseen_neg']:.4f} w_adv={row['auroc_with_adv']:.4f} pr={row['auroc_prose']:.4f} | "
            f"L90 pass={t90['pass_clean']:.3f} bl_c={t90['bleed_clean']:.3f} bl_a={t90['bleed_adv']:.3f} bl_p={t90['bleed_prose']:.3f}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "n_layers": n_layers,
        "mid_band": mid_band,
        "layer_pre": layer_pre,
        "n_facts": args.n_facts,
        "eval_n": eval_n,
        "top_pre_band_loto": loto_reports,
        "top_overall": sorted(
            all_rows,
            key=lambda r: (r["auroc_clean"] + r["auroc_unseen_neg"] + 0.5 * r["auroc_with_adv"]),
            reverse=True,
        )[:15],
        "all_rows": all_rows,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[v6] Saved {out_path} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
