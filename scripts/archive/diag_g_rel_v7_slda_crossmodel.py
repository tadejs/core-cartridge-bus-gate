#!/usr/bin/env python3
"""Stage 2 ultra-fast cross-model Shrinkage-LDA sweep (v7) on GCP CPU.

Runs sequentially over:
  1. Qwen/Qwen2.5-0.5B-Instruct (N=100)
  2. Qwen/Qwen2.5-0.5B-Instruct (N=500)
  3. Qwen/Qwen2.5-1.5B-Instruct (N=100)

Zero slow `ovr_*` fits: fits `_ShrinkageLDAWhitener` once per (regime, pool, layer_cfg, lam)
and reuses cosine matrices across beta in (0.0, 0.20, 0.30, 0.50).
Also evaluates exact legacy `exp18` baseline and LOTO cross-template tau calibration.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ccbg.bus_controller import _select_mid_band
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer
from ccbg.realworld_benchmarks import DEFAULT_COUNTERFACT_PATH, load_counterfact_benchmark
from ccbg.splice import _make_logreg
from diag_g_rel_v5_causal_fix import _bleed_at_tpr, _find_content_span, _l2_norm, _safe_auroc
from diag_g_rel_v6_whitened_preband import _ShrinkageLDAWhitener, _build_cal_sets


@torch.no_grad()
def extract_three_pools(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 16,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Single-pass extraction of `last_token`, `mean_all`, and `mean_content`."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    l_sorted = sorted(set(int(li) for li in layer_indices))
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    spans = [_find_content_span(tok, p, s) for p, s in zip(prompts, seqs)]
    out_bufs: Dict[str, Dict[int, List[np.ndarray]]] = {
        pn: {li: [] for li in l_sorted} for pn in ("last_token", "mean_all", "mean_content")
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
            b_lt, b_ma, b_mc = [], [], []
            for bi, slen in enumerate(lens):
                seq_h = t[bi, :slen, :]
                c0, c1 = b_spans[bi]
                c_h = seq_h[c0:c1] if c1 > c0 else seq_h
                b_lt.append(seq_h[slen - 1])
                b_ma.append(seq_h.mean(axis=0))
                b_mc.append(c_h.mean(axis=0))
            out_bufs["last_token"][li].append(np.stack(b_lt, axis=0))
            out_bufs["mean_all"][li].append(np.stack(b_ma, axis=0))
            out_bufs["mean_content"][li].append(np.stack(b_mc, axis=0))

        if ((st // bs) % 25 == 0) or (st + bs >= n_tot):
            print(f"    [extract] {min(st + bs, n_tot)}/{n_tot} ({time.time() - t0:.1f}s)", flush=True)

    return {
        pn: {li: np.concatenate(out_bufs[pn][li], axis=0) for li in l_sorted}
        for pn in ("last_token", "mean_all", "mean_content")
    }


def _slda_cos_matrices(
    X_tr: np.ndarray,
    rel_tr: Sequence[str],
    stored_rels_set: set[str],
    eval_sets: Dict[str, np.ndarray],
    lam: float,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Fit Shrinkage-LDA once and return (pos_max_cos, neg_max_cos) per eval set."""
    wh = _ShrinkageLDAWhitener(X_tr, rel_tr, lam=lam)
    Z_tr = wh.transform_l2(X_tr)
    rel_arr = np.asarray(rel_tr)
    pos_c, neg_c = [], []
    for r in sorted(set(rel_tr)):
        cent = _l2_norm(Z_tr[rel_arr == r].mean(axis=0, keepdims=True))[0]
        if r in stored_rels_set:
            pos_c.append(cent)
        else:
            neg_c.append(cent)
    P = np.stack(pos_c, axis=0)
    N = np.stack(neg_c, axis=0) if neg_c else None
    pos_m, neg_m = {}, {}
    for k, X in eval_sets.items():
        Z = wh.transform_l2(X)
        pos_m[k] = (Z @ P.T).max(axis=1).astype(np.float32)
        neg_m[k] = (Z @ N.T).max(axis=1).astype(np.float32) if N is not None else np.zeros(len(Z), dtype=np.float32)
    return pos_m, neg_m


def _eval_one_run(
    model: nn.Module,
    tok: Any,
    model_id: str,
    n_facts: int,
    cf_path: str,
    *,
    eval_n: int = 48,
    ents_per_rel_tmpl: int = 6,
    batch_size: int = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    t0 = time.time()
    n_layers = int(model.config.num_hidden_layers)
    mid_band = _select_mid_band(n_layers)
    l_pre = max(0, int(min(mid_band)) - 1)
    tap_layers = sorted(set(
        [l for l in (l_pre - 1, l_pre, l_pre + 2, l_pre + 3) if 0 <= l < n_layers]
    ))
    print(f"\n[v7] === {model_id} N={n_facts} (L={n_layers}, mid_band={mid_band}, l_pre={l_pre}, taps={tap_layers}) ===", flush=True)

    ds = load_counterfact_benchmark(
        path=cf_path,
        n_facts=n_facts,
        n_stored_rels=24,
        n_ood=eval_n,
        n_unstored_rel=eval_n,
        n_neighborhood=eval_n,
        n_generation=max(16, min(48, eval_n)),
        seed=seed,
    )
    assert ds["audit"]["all_clean"], f"Disjointness failed: {ds['audit']}"
    stored_rels_set = set(ds["stored_rels"])
    unstored_rels = list(ds["unstored_rels"])
    ev_n = min(eval_n, len(ds["in_db_clean_items"]))

    cal = _build_cal_sets(ds, cf_path, ents_per_rel_tmpl, seed)
    exp18_pos = list(ds["cal_stored_prompts"])
    exp18_neg = list(ds["cal_unstored_prompts"])
    exp18_indb = list(ds["cal_in_db_prompts"])

    ev_pos_clean = [it.prompt for it in ds["in_db_clean_items"][:ev_n]]
    ev_pos_raw = [it.prompt for it in ds["in_db_raw_items"][:ev_n]]
    ev_neg_clean = [it.prompt for it in ds["unstored_items"][:ev_n]]
    ev_neg_adv = [it.prompt for it in ds["adv_lex_items"][:ev_n]]
    ev_prose = list(ds["l_eval_texts"])
    ev_neg_clean_rels = [str(it.metadata.get("relation_id", "?")) for it in ds["unstored_items"][:ev_n]]

    all_p = (
        exp18_pos + exp18_neg + exp18_indb
        + cal["qa_pos_p"] + cal["qa_neg_p"] + cal["cz_pos_p"] + cal["cz_neg_p"]
        + ev_pos_clean + ev_pos_raw + ev_neg_clean + ev_neg_adv + ev_prose
    )
    uniq = list(dict.fromkeys(all_p))
    p2i = {p: i for i, p in enumerate(uniq)}
    print(f"  [v7] Extracting {len(uniq)} unique prompts...", flush=True)
    feats = extract_three_pools(model, tok, uniq, tap_layers, batch_size=batch_size)

    def _sl(pool: str, prompts: Sequence[str], layers: Sequence[int]) -> np.ndarray:
        idxs = [p2i[p] for p in prompts]
        return np.concatenate([feats[pool][int(li)][idxs] for li in layers], axis=-1)

    # Exact legacy exp18 baseline
    X_ep = _sl("last_token", exp18_pos, [l_pre])
    X_en = _sl("last_token", exp18_neg, [l_pre])
    X_ei = _sl("last_token", exp18_indb, [l_pre]) if exp18_indb else X_ep
    Xe = np.concatenate([X_ep, X_en], axis=0)
    ye = np.concatenate([np.ones(len(X_ep)), np.zeros(len(X_en))])
    sc = StandardScaler().fit(Xe)
    clf = _make_logreg(alpha=1.0 / 0.25, max_iter=500, class_weight="balanced")
    clf.fit(sc.transform(Xe), ye)
    tr_lg = clf.decision_function(sc.transform(Xe))
    pos_cal_lg = clf.decision_function(sc.transform(X_ei))
    neg_cal_lg = tr_lg[len(X_ep) :]
    pos_q = float(np.quantile(pos_cal_lg, 0.05))
    neg_p95 = float(np.quantile(neg_cal_lg, 0.95))
    tau_e = (neg_p95 + 0.25 * (pos_q - neg_p95)) if pos_q >= neg_p95 else pos_q
    e_pc = clf.decision_function(sc.transform(_sl("last_token", ev_pos_clean, [l_pre])))
    e_nc = clf.decision_function(sc.transform(_sl("last_token", ev_neg_clean, [l_pre])))
    e_na = clf.decision_function(sc.transform(_sl("last_token", ev_neg_adv, [l_pre])))
    baseline = {
        "layer_pre": l_pre,
        "auroc_clean": round(_safe_auroc(e_nc, e_pc), 4),
        "auroc_with_adv": round(_safe_auroc(np.concatenate([e_nc, e_na]), e_pc), 4),
        "pass_clean": round(float(np.mean(e_pc >= tau_e)), 4),
        "bleed_clean": round(float(np.mean(e_nc >= tau_e)), 4),
        "bleed_adv": round(float(np.mean(e_na >= tau_e)), 4),
    }
    print(f"  [v7] LEGACY BASELINE: {json.dumps(baseline)}", flush=True)

    # Layer configs (relative names for clean cross-model aggregation!)
    layer_specs: List[Tuple[str, List[int]]] = []
    if l_pre >= 1:
        layer_specs.append(("l_pre-1_pre", [l_pre - 1, l_pre]))
    layer_specs.append(("l_pre", [l_pre]))
    if l_pre + 2 < n_layers:
        layer_specs.append(("l_pre+2", [l_pre + 2]))
    if l_pre + 3 < n_layers:
        layer_specs.append(("l_pre+3", [l_pre + 3]))

    u_sorted = sorted(unstored_rels)
    half = len(u_sorted) // 2
    unseen_folds = [set(u_sorted[:half]), set(u_sorted[half:])]

    lams = (0.1, 0.3)
    betas = (0.0, 0.20, 0.30, 0.50)
    rows: List[Dict[str, Any]] = []

    for regime in ("qa_only", "qa_plus_cloze"):
        if regime == "qa_only":
            pos_p, pos_r, pos_t = cal["qa_pos_p"], cal["qa_pos_r"], cal["qa_pos_t"]
            neg_p, neg_r, neg_t = cal["qa_neg_p"], cal["qa_neg_r"], cal["qa_neg_t"]
        else:
            pos_p = cal["qa_pos_p"] + cal["cz_pos_p"]
            pos_r = cal["qa_pos_r"] + cal["cz_pos_r"]
            pos_t = cal["qa_pos_t"] + cal["cz_pos_t"]
            neg_p = cal["qa_neg_p"] + cal["cz_neg_p"]
            neg_r = cal["qa_neg_r"] + cal["cz_neg_r"]
            neg_t = cal["qa_neg_t"] + cal["cz_neg_t"]
        pos_t_arr = np.asarray(pos_t)
        neg_t_arr = np.asarray(neg_t)

        for pool in ("mean_content", "mean_all"):
            for lname, lcfg in layer_specs:
                X_pos = _sl(pool, pos_p, lcfg)
                X_neg = _sl(pool, neg_p, lcfg)
                X_tr_f = np.concatenate([X_pos, X_neg], axis=0)
                r_tr_f = list(pos_r) + list(neg_r)
                ev_sets = {
                    "ev_pos_clean": _sl(pool, ev_pos_clean, lcfg),
                    "ev_pos_raw": _sl(pool, ev_pos_raw, lcfg),
                    "ev_neg_clean": _sl(pool, ev_neg_clean, lcfg),
                    "ev_neg_adv": _sl(pool, ev_neg_adv, lcfg),
                    "ev_prose": _sl(pool, ev_prose, lcfg),
                }

                for lam in lams:
                    # Full CAL fit
                    pm_f, nm_f = _slda_cos_matrices(X_tr_f, r_tr_f, stored_rels_set, ev_sets, lam=lam)

                    # LOTO OOF positive cosines across QA templates 0..4 (keep cloze tid=5 in train)
                    oof_pm, oof_nm = [], []
                    for held_t in range(5):
                        tp = pos_t_arr != held_t
                        vp = pos_t_arr == held_t
                        tn = neg_t_arr != held_t
                        Xl = np.concatenate([X_pos[tp], X_neg[tn]], axis=0)
                        rl = [pos_r[i] for i in np.where(tp)[0]] + [neg_r[i] for i in np.where(tn)[0]]
                        p_l, n_l = _slda_cos_matrices(Xl, rl, stored_rels_set, {"va": X_pos[vp]}, lam=lam)
                        oof_pm.append(p_l["va"])
                        oof_nm.append(n_l["va"])
                    oof_pm_all = np.concatenate(oof_pm, axis=0)
                    oof_nm_all = np.concatenate(oof_nm, axis=0)

                    # Protocol B: 2-fold 5/5 open-world unseen unstored relations
                    fold_cos = []
                    for unseen_set in unseen_folds:
                        keep_n = np.array([r not in unseen_set for r in neg_r], dtype=bool)
                        ev_u_idx = [i for i, r in enumerate(ev_neg_clean_rels) if r in unseen_set]
                        if not ev_u_idx:
                            continue
                        Xb = np.concatenate([X_pos, X_neg[keep_n]], axis=0)
                        rb = list(pos_r) + [neg_r[i] for i in np.where(keep_n)[0]]
                        pb, nb = _slda_cos_matrices(
                            Xb, rb, stored_rels_set,
                            {"pc": ev_sets["ev_pos_clean"], "nu": ev_sets["ev_neg_clean"][ev_u_idx]},
                            lam=lam,
                        )
                        fold_cos.append((pb, nb))

                    for beta in betas:
                        sp_c = pm_f["ev_pos_clean"] - beta * nm_f["ev_pos_clean"]
                        sp_r = pm_f["ev_pos_raw"] - beta * nm_f["ev_pos_raw"]
                        sn_c = pm_f["ev_neg_clean"] - beta * nm_f["ev_neg_clean"]
                        sn_a = pm_f["ev_neg_adv"] - beta * nm_f["ev_neg_adv"]
                        sn_p = pm_f["ev_prose"] - beta * nm_f["ev_prose"]

                        uns_au = [
                            _safe_auroc(pb["nu"] - beta * nb["nu"], pb["pc"] - beta * nb["pc"])
                            for pb, nb in fold_cos
                        ]

                        oof_s = oof_pm_all - beta * oof_nm_all
                        tau90 = float(np.quantile(oof_s, 0.10))
                        tau95 = float(np.quantile(oof_s, 0.05))
                        rows.append({
                            "regime": regime,
                            "pool": pool,
                            "layer_rel": lname,
                            "layers": lcfg,
                            "lam": lam,
                            "beta": beta,
                            "auroc_clean": round(_safe_auroc(sn_c, sp_c), 4),
                            "auroc_raw": round(_safe_auroc(sn_c, sp_r), 4),
                            "auroc_adv": round(_safe_auroc(sn_a, sp_c), 4),
                            "auroc_with_adv": round(_safe_auroc(np.concatenate([sn_c, sn_a]), sp_c), 4),
                            "auroc_prose": round(_safe_auroc(sn_p, sp_c), 4),
                            "auroc_unseen_neg": round(float(np.mean(uns_au)), 4) if uns_au else float("nan"),
                            "loto90_pass_clean": round(float(np.mean(sp_c >= tau90)), 4),
                            "loto90_bleed_clean": round(float(np.mean(sn_c >= tau90)), 4),
                            "loto90_bleed_adv": round(float(np.mean(sn_a >= tau90)), 4),
                            "loto90_bleed_prose": round(float(np.mean(sn_p >= tau90)), 4),
                            "loto95_pass_clean": round(float(np.mean(sp_c >= tau95)), 4),
                            "loto95_bleed_clean": round(float(np.mean(sn_c >= tau95)), 4),
                        })

    print(f"  [v7] Finished {len(rows)} configs in {time.time() - t0:.1f}s", flush=True)
    return {
        "key": f"{model_id}|N={n_facts}",
        "model": model_id,
        "n_facts": n_facts,
        "n_layers": n_layers,
        "mid_band": mid_band,
        "layer_pre": l_pre,
        "baseline": baseline,
        "rows": rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def _passes_rule1(r: Dict[str, Any]) -> bool:
    return (
        r["auroc_clean"] >= 0.90
        and r["auroc_with_adv"] >= 0.85
        and r["auroc_unseen_neg"] >= 0.80
        and r["auroc_prose"] >= 0.85
        and r["loto90_pass_clean"] >= 0.85
        and r["loto90_bleed_clean"] <= 0.25
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counterfact-path", default=DEFAULT_COUNTERFACT_PATH)
    ap.add_argument("--eval-n", type=int, default=48)
    ap.add_argument("--ents-per-rel-tmpl", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="results/diag_g_rel_v7_slda_crossmodel.json")
    args = ap.parse_args()

    t_start = time.time()
    all_runs: List[Dict[str, Any]] = []

    # 1. Qwen2.5-0.5B-Instruct (N=100 & N=500) — load model ONCE!
    m05, t05 = load_model_and_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", device=args.device, dtype=args.dtype)
    m05.eval()
    for nf in (100, 500):
        all_runs.append(_eval_one_run(
            m05, t05, "Qwen/Qwen2.5-0.5B-Instruct", nf, args.counterfact_path,
            eval_n=args.eval_n, ents_per_rel_tmpl=args.ents_per_rel_tmpl,
            batch_size=args.batch_size, seed=args.seed,
        ))
    del m05, t05
    gc.collect()

    # 2. Qwen2.5-1.5B-Instruct (N=100)
    m15, t15 = load_model_and_tokenizer("Qwen/Qwen2.5-1.5B-Instruct", device=args.device, dtype=args.dtype)
    m15.eval()
    all_runs.append(_eval_one_run(
        m15, t15, "Qwen/Qwen2.5-1.5B-Instruct", 100, args.counterfact_path,
        eval_n=args.eval_n, ents_per_rel_tmpl=args.ents_per_rel_tmpl,
        batch_size=args.batch_size, seed=args.seed,
    ))
    del m15, t15
    gc.collect()

    # Cross-model Rule 1 aggregation by (regime, pool, layer_rel, lam, beta)
    by_cfg: Dict[Tuple[Any, ...], Dict[str, Dict[str, Any]]] = {}
    for run in all_runs:
        for r in run["rows"]:
            ck = (r["regime"], r["pool"], r["layer_rel"], r["lam"], r["beta"])
            by_cfg.setdefault(ck, {})[run["key"]] = r

    agg_summary = []
    for ck, rmap in by_cfg.items():
        if len(rmap) < len(all_runs):
            continue
        vals = list(rmap.values())
        all_pass = all(_passes_rule1(v) for v in vals)
        agg_summary.append({
            "regime": ck[0], "pool": ck[1], "layer_rel": ck[2], "lam": ck[3], "beta": ck[4],
            "passes_rule1_all": all_pass,
            "min_clean": min(v["auroc_clean"] for v in vals),
            "min_w_adv": min(v["auroc_with_adv"] for v in vals),
            "min_unseen": min(v["auroc_unseen_neg"] for v in vals),
            "min_prose": min(v["auroc_prose"] for v in vals),
            "min_pass90": min(v["loto90_pass_clean"] for v in vals),
            "max_bleed90": max(v["loto90_bleed_clean"] for v in vals),
            "per_run": {k: {
                "cln": v["auroc_clean"], "raw": v["auroc_raw"], "w_adv": v["auroc_with_adv"],
                "prose": v["auroc_prose"], "uns": v["auroc_unseen_neg"],
                "p90": v["loto90_pass_clean"], "b90": v["loto90_bleed_clean"],
                "b90_a": v["loto90_bleed_adv"], "b90_p": v["loto90_bleed_prose"],
            } for k, v in rmap.items()},
        })

    agg_summary.sort(
        key=lambda a: (
            int(a["passes_rule1_all"]),
            a["min_clean"] + a["min_unseen"] + 0.5 * a["min_w_adv"] + 0.25 * a["min_prose"] - 0.5 * a["max_bleed90"],
        ),
        reverse=True,
    )

    print("\n=== CROSS-MODEL TOP 10 STRICTLY PRE-BAND (<= l_pre) ===", flush=True)
    pre_agg = [a for a in agg_summary if a["layer_rel"] in ("l_pre", "l_pre-1_pre")]
    for a in pre_agg[:10]:
        print(
            f"  PASS={str(a['passes_rule1_all']):<5} {a['regime']:<13} {a['pool']:<12} {a['layer_rel']:<11} "
            f"lam={a['lam']} beta={a['beta']:.2f} | "
            f"min(cln={a['min_clean']:.3f} w_adv={a['min_w_adv']:.3f} uns={a['min_unseen']:.3f} "
            f"pr={a['min_prose']:.3f} p90={a['min_pass90']:.3f}) max(b90={a['max_bleed90']:.3f})",
            flush=True,
        )

    print("\n=== CROSS-MODEL TOP 10 DEEPER (l_pre+2 / l_pre+3) ===", flush=True)
    deep_agg = [a for a in agg_summary if a["layer_rel"] in ("l_pre+2", "l_pre+3")]
    for a in deep_agg[:10]:
        print(
            f"  PASS={str(a['passes_rule1_all']):<5} {a['regime']:<13} {a['pool']:<12} {a['layer_rel']:<11} "
            f"lam={a['lam']} beta={a['beta']:.2f} | "
            f"min(cln={a['min_clean']:.3f} w_adv={a['min_w_adv']:.3f} uns={a['min_unseen']:.3f} "
            f"pr={a['min_prose']:.3f} p90={a['min_pass90']:.3f}) max(b90={a['max_bleed90']:.3f})",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "runs": all_runs,
        "top_pre_band": pre_agg[:15],
        "top_deeper": deep_agg[:15],
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[v7] Saved {out_path} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
