#!/usr/bin/env python3
"""Aggregate & analyze CCBG Experiment 17 JSON reports into tables, stats, figures, and summary."""
from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent


def _wilson_ci(p: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _load_reports(reports_dir: Path, pattern: str = "exp17_wikidata_*.json") -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []
    for path in sorted(reports_dir.glob(pattern)):
        if "smoke" in path.name:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("runs"):
            data["_path"] = str(path)
            reports.append(data)
    return reports


def _flatten_runs(reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rep in reports:
        mid = rep["model_id"]
        tot_p = float(rep.get("model_total_params", 0))
        base_m = rep.get("baseline", {}) or {}
        for r in rep.get("runs", []):
            row = {
                "model_id": mid,
                "model_tag": rep.get("model_tag", mid.split("/")[-1]),
                "model_total_params_b": tot_p / 1e9 if tot_p > 0 else 0.0,
                "baseline_old_em": float(base_m.get("old_world_popular_em", 0.0)),
                **r,
            }
            rows.append(row)
    return rows


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    if not vals:
        return (0.0, 0.0)
    if len(vals) == 1:
        return (float(vals[0]), 0.0)
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)))


def _is_default_lr(row: Dict[str, Any], default_lr: float = 2.5e-3) -> bool:
    lr_eff = float(row.get("train", {}).get("lr_effective", default_lr))
    return abs(lr_eff - default_lr) <= 1e-6


def _exact_spearman_pvalue(xs: List[float], ys: List[float]) -> Tuple[float, float, str]:
    """Compute Spearman rho and exact two-sided permutation p-value for n <= 8."""
    n = len(xs)
    if n < 3:
        return (0.0, 1.0, "insufficient_n")
    rx = rankdata(xs)
    ry = rankdata(ys)
    rx_c = rx - rx.mean()
    ry_c = ry - ry.mean()
    denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
    if denom <= 0.0:
        return (0.0, 1.0, "constant")
    obs_rho = float(np.dot(rx_c, ry_c) / denom)
    if n <= 8:
        abs_obs = abs(obs_rho) - 1e-12
        total = 0
        extreme = 0
        for perm in itertools.permutations(ry_c):
            total += 1
            r = float(np.dot(rx_c, perm) / denom)
            if abs(r) >= abs_obs:
                extreme += 1
        return (obs_rho, float(extreme / total), "exact_perm")
    rho, pval = spearmanr(xs, ys)
    return (float(rho), float(pval), "asymptotic_t")


def _spearman_block(xs: List[float], ys_map: Dict[str, List[float]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if len(xs) >= 3:
        for name, ys in ys_map.items():
            rho, pval, p_kind = _exact_spearman_pvalue(xs, ys)
            out[name] = {"rho": round(rho, 4), "p": round(pval, 4), "p_kind": p_kind, "n": len(xs)}
    return out


def compute_h1_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """H1: Model scale vs compression efficiency (iso-rank early_mid, Qwen-only Spearman & cross-scale iso-param)."""
    p1 = [
        r for r in rows
        if r.get("phase") == "P1"
        and r.get("depth_band") == "early_mid"
        and r.get("arch", "gate_up_down") == "gate_up_down"
        and _is_default_lr(r)
    ]
    by_model_r: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in p1:
        by_model_r[(r["model_tag"], int(r["rank"]))].append(r)

    iso_rank_table: Dict[str, Dict[str, Any]] = {}
    for rank in sorted({k[1] for k in by_model_r}):
        xs, ys_ig, ys_ig100k, ys_em, ys_rec = [], [], [], [], []
        qx, qy_ig, qy_ig100k, qy_em, qy_rec = [], [], [], [], []
        entries = []
        for (mtag, rk), grp in sorted(by_model_r.items(), key=lambda kv: kv[1][0]["model_total_params_b"]):
            if rk != rank:
                continue
            mp = grp[0]["model_total_params_b"]
            em_m, em_s = _mean_std([g["recall"]["eval_em"] for g in grp])
            ig_m, ig_s = _mean_std([g["compression"]["ig_bits_per_param"] for g in grp])
            i100_m, i100_s = _mean_std([g["compression"]["ig_fraction_per_100k"] for g in grp])
            rb_m, rb_s = _mean_std([g["compression"]["recall_bits_per_param"] for g in grp])
            alias_m, _ = _mean_std([g["recall"].get("alias_em", 0.0) for g in grp])
            ci_lo, ci_hi = _wilson_ci(em_m, 720)
            entries.append({
                "model_tag": mtag,
                "params_b": round(mp, 3),
                "n_seeds": len(grp),
                "n_params": grp[0]["footprint"]["n_params"],
                "eval_em_mean": round(em_m, 4),
                "eval_em_std": round(em_s, 4),
                "eval_em_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
                "alias_em_mean": round(alias_m, 4),
                "ig_bits_per_param_mean": round(ig_m, 6),
                "ig_bits_per_param_std": round(ig_s, 6),
                "ig_fraction_per_100k_mean": round(i100_m, 4),
                "ig_fraction_per_100k_std": round(i100_s, 4),
                "recall_bits_per_param_mean": round(rb_m, 6),
                "recall_bits_per_param_std": round(rb_s, 6),
            })
            if mp > 0:
                xs.append(mp)
                ys_ig.append(ig_m); ys_ig100k.append(i100_m); ys_em.append(em_m); ys_rec.append(rb_m)
                if "qwen" in mtag.lower():
                    qx.append(mp)
                    qy_ig.append(ig_m); qy_ig100k.append(i100_m); qy_em.append(em_m); qy_rec.append(rb_m)
        spearman = _spearman_block(xs, {
            "ig_bits_per_param": ys_ig, "ig_fraction_per_100k": ys_ig100k,
            "eval_em": ys_em, "recall_bits_per_param": ys_rec,
        })
        qwen_spearman = _spearman_block(qx, {
            "ig_bits_per_param": qy_ig, "ig_fraction_per_100k": qy_ig100k,
            "eval_em": qy_em, "recall_bits_per_param": qy_rec,
        })
        iso_rank_table[f"r{rank}"] = {
            "entries": entries,
            "spearman_vs_scale": spearman,
            "qwen_only_spearman_vs_scale": qwen_spearman,
        }

    # Cross-scale iso-parameter buckets (|L|=1 ~35K/~70K, |L|=5 ~175K/~350K/~690K)
    p1_all_early = [
        r for r in rows
        if r.get("phase") == "P1"
        and r.get("depth_band") in ("early_mid", "L1_early")
        and r.get("arch", "gate_up_down") == "gate_up_down"
        and _is_default_lr(r)
    ]
    buckets = [
        ("L1_~35K", 1, 35_000),
        ("L1_~70K", 1, 70_000),
        ("L5_~175K", 5, 175_000),
        ("L5_~350K", 5, 350_000),
        ("L5_~690K", 5, 690_000),
    ]
    iso_param_table: Dict[str, List[Dict[str, Any]]] = {}
    iso_param_spearman: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for b_name, n_l, target_p in buckets:
        matched: List[Dict[str, Any]] = []
        for mtag in sorted({r["model_tag"] for r in p1_all_early}):
            cands = [r for r in p1_all_early if r["model_tag"] == mtag and int(r.get("n_layers_band", len(r.get("db_layers", [])))) == n_l]
            if not cands:
                continue
            best = min(cands, key=lambda r: abs(int(r["footprint"]["n_params"]) - target_p))
            if abs(int(best["footprint"]["n_params"]) - target_p) <= 0.30 * target_p:
                same = [r for r in cands if int(r["rank"]) == int(best["rank"])]
                em_m, em_s = _mean_std([g["recall"]["eval_em"] for g in same])
                ig_m, _ = _mean_std([g["compression"]["ig_bits_per_param"] for g in same])
                i100_m, _ = _mean_std([g["compression"]["ig_fraction_per_100k"] for g in same])
                matched.append({
                    "model_tag": mtag,
                    "params_b": round(best["model_total_params_b"], 3),
                    "rank": int(best["rank"]),
                    "n_params": int(best["footprint"]["n_params"]),
                    "n_seeds": len(same),
                    "eval_em_mean": round(em_m, 4),
                    "eval_em_std": round(em_s, 4),
                    "ig_bits_per_param_mean": round(ig_m, 6),
                    "ig_fraction_per_100k_mean": round(i100_m, 4),
                })
        if matched:
            matched.sort(key=lambda e: e["params_b"])
            iso_param_table[b_name] = matched
            iso_param_spearman[b_name] = _spearman_block(
                [e["params_b"] for e in matched],
                {
                    "eval_em": [e["eval_em_mean"] for e in matched],
                    "ig_bits_per_param": [e["ig_bits_per_param_mean"] for e in matched],
                    "ig_fraction_per_100k": [e["ig_fraction_per_100k_mean"] for e in matched],
                },
            )

    # gate_up_down vs down_only iso-param control (early_mid r=6 down_only vs r=2 gate_up_down)
    arch_cmp: List[Dict[str, Any]] = []
    for mtag in sorted({r["model_tag"] for r in rows}):
        d_runs = [r for r in rows if r["model_tag"] == mtag and r.get("phase") == "P1" and r.get("arch") == "down_only"]
        g_runs = [r for r in rows if r["model_tag"] == mtag and r.get("phase") == "P1" and r.get("arch") == "gate_up_down" and r.get("depth_band") == "early_mid" and int(r["rank"]) == 2 and _is_default_lr(r)]
        if d_runs and g_runs:
            d0 = d_runs[0]
            g_s7 = [g for g in g_runs if int(g.get("seed", -1)) == int(d0.get("seed", -1))]
            g_em = float(np.mean([g["recall"]["eval_em"] for g in g_runs]))
            g_ig = float(np.mean([g["compression"]["ig_bits_per_param"] for g in g_runs]))
            g_s7_em = float(g_s7[0]["recall"]["eval_em"]) if g_s7 else g_em
            arch_cmp.append({
                "model_tag": mtag,
                "gate_up_down_r2_params": g_runs[0]["footprint"]["n_params"],
                "gate_up_down_r2_em": round(g_em, 4),
                "gate_up_down_r2_em_seed7": round(g_s7_em, 4),
                "gate_up_down_r2_n_seeds": len(g_runs),
                "gate_up_down_r2_ig_bpp": round(g_ig, 6),
                "gate_up_down_r2_gen_gap": round(float(np.mean([g["recall"]["gen_gap"] for g in g_runs])), 4),
                "gate_up_down_r2_stock_ood_auc": round(float(np.mean([g["gating"]["auroc_2stage_in_vs_ood"] for g in g_runs])), 4),
                "down_only_r6_params": d0["footprint"]["n_params"],
                "down_only_r6_em": d0["recall"]["eval_em"],
                "down_only_r6_train_em": d0["recall"]["train_em"],
                "down_only_r6_gen_gap": d0["recall"]["gen_gap"],
                "down_only_r6_ig_bpp": d0["compression"]["ig_bits_per_param"],
                "down_only_r6_stock_ood_auc": d0["gating"]["auroc_2stage_in_vs_ood"],
            })

    return {
        "iso_rank_early_mid": iso_rank_table,
        "iso_param_buckets": iso_param_table,
        "iso_param_spearman": iso_param_spearman,
        "arch_iso_param_control": arch_cmp,
    }


def compute_h2_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """H2: Depth vs compression & safety/gating Pareto across |L|=5 and |L|=1 bands (default LR only)."""
    bands_5 = ("early_mid", "center_mid", "late_mid", "deep_late")
    bands_1 = ("L1_early", "L1_center", "L1_late", "L1_deep")
    p12 = [
        r for r in rows
        if r.get("phase") in ("P1", "P2")
        and r.get("arch", "gate_up_down") == "gate_up_down"
        and _is_default_lr(r)
    ]

    out: Dict[str, Any] = {"L5": {}, "L1": {}}
    for grp_name, band_order in (("L5", bands_5), ("L1", bands_1)):
        for mtag in sorted({r["model_tag"] for r in p12}):
            m_entries = []
            for bname in band_order:
                for rk in (1, 2, 4, 8):
                    grp = [r for r in p12 if r["model_tag"] == mtag and r["depth_band"] == bname and int(r["rank"]) == rk]
                    if not grp:
                        continue
                    base_old = float(grp[0].get("baseline_old_em", 0.0))
                    m_entries.append({
                        "depth_band": bname,
                        "rank": rk,
                        "n_seeds": len(grp),
                        "baseline_old_em": round(base_old, 4),
                        "eval_em": round(float(np.mean([g["recall"]["eval_em"] for g in grp])), 4),
                        "eval_em_rf": round(float(np.mean([g["recall"]["eval_em_rel_first"] for g in grp])), 4),
                        "eval_em_ef": round(float(np.mean([g["recall"]["eval_em_ent_first"] for g in grp])), 4),
                        "alias_em": round(float(np.mean([g["recall"].get("alias_em", 0.0) for g in grp])), 4),
                        "ig_bits_per_param": round(float(np.mean([g["compression"]["ig_bits_per_param"] for g in grp])), 6),
                        "prose_ppl_ratio_ungated": round(float(np.mean([g["core_integrity"]["prose_ppl_ratio_ungated"] for g in grp])), 4),
                        "prose_ppl_ratio_gated": round(float(np.mean([g["core_integrity"]["prose_ppl_ratio_gated"] for g in grp])), 4),
                        "old_world_popular_em": round(float(np.mean([g["core_integrity"]["old_world_popular_em"] for g in grp])), 4),
                        "old_world_retention": round(float(np.mean([g["core_integrity"]["old_world_retention"] for g in grp])), 4),
                        "g_rel_prose_block_rate": round(float(np.mean([g["core_integrity"].get("g_rel_prose_block_rate", 0.0) for g in grp])), 4),
                        "g_rel_pool5_block": round(float(np.mean([g.get("g_rel", {}).get("unstored_pool5_block_rate", 0.0) for g in grp])), 4),
                        "R_ret": round(float(np.mean([g["core_integrity"]["R_ret"] for g in grp])), 4),
                        "auroc_ood": round(float(np.mean([g["gating"]["auroc_2stage_in_vs_ood"] for g in grp])), 4),
                        "auroc_pool5": round(float(np.mean([g["gating"]["auroc_2stage_in_vs_pool5"] for g in grp])), 4),
                        "auroc_ood_cos": round(float(np.mean([g["gating"].get("egress_cos", {}).get("auroc_2stage_in_vs_ood", 0.0) for g in grp])), 4),
                        "auroc_pool5_cos": round(float(np.mean([g["gating"].get("egress_cos", {}).get("auroc_2stage_in_vs_pool5", 0.0) for g in grp])), 4),
                        "pareto_90_em": round(float(np.mean([g["gating"]["pareto_table"]["cal_tpr_90"]["gated_em"] for g in grp])), 4),
                        "pareto_90_ood_abs": round(float(np.mean([g["gating"]["pareto_table"]["cal_tpr_90"]["ood_abstain_rate"] for g in grp])), 4),
                        "pareto_90_em_cos": round(float(np.mean([g["gating"].get("egress_cos", {}).get("pareto_table", {}).get("cal_tpr_90", {}).get("gated_em", 0.0) for g in grp])), 4),
                        "pareto_90_ood_abs_cos": round(float(np.mean([g["gating"].get("egress_cos", {}).get("pareto_table", {}).get("cal_tpr_90", {}).get("ood_abstain_rate", 0.0) for g in grp])), 4),
                    })
            if m_entries:
                out[grp_name][mtag] = m_entries
    return out


def compute_extra_diagnostics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Capture non-default LR checks, multi-seed spread, and K_train compression summary."""
    lr_checks: List[Dict[str, Any]] = []
    non_def = [r for r in rows if r.get("phase") in ("P1", "P2") and not _is_default_lr(r)]
    for nd in non_def:
        matches = [
            r for r in rows
            if r["model_tag"] == nd["model_tag"]
            and r.get("depth_band") == nd.get("depth_band")
            and int(r.get("rank", -1)) == int(nd.get("rank", -2))
            and _is_default_lr(r)
        ]
        for r in sorted(matches + [nd], key=lambda x: (float(x["train"]["lr_effective"]), int(x.get("seed", 0)))):
            lr_checks.append({
                "model_tag": r["model_tag"],
                "run_id": r["run_id"],
                "lr": float(r["train"]["lr_effective"]),
                "seed": int(r.get("seed", 0)),
                "eval_em": r["recall"]["eval_em"],
                "train_em": r["recall"]["train_em"],
                "ig_bpp": r["compression"]["ig_bits_per_param"],
                "ppl_ung": r["core_integrity"]["prose_ppl_ratio_ungated"],
                "erank": r["footprint"]["effective_rank_mean"],
                "auroc_ood_stock": r["gating"]["auroc_2stage_in_vs_ood"],
                "auroc_ood_cos": r["gating"].get("egress_cos", {}).get("auroc_2stage_in_vs_ood", 0.0),
            })

    # Multi-seed breakdown
    by_key: Dict[Tuple[str, str, int], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r.get("phase") in ("P1", "P2") and r.get("arch", "gate_up_down") == "gate_up_down" and _is_default_lr(r):
            by_key[(r["model_tag"], r["depth_band"], int(r["rank"]))].append(r)
    multi_seed = []
    for (mtag, bname, rk), grp in sorted(by_key.items()):
        if len(grp) > 1:
            ems = [g["recall"]["eval_em"] for g in grp]
            m_em, s_em = _mean_std(ems)
            multi_seed.append({
                "model_tag": mtag, "depth_band": bname, "rank": rk,
                "n_seeds": len(grp),
                "seeds": [int(g.get("seed", 0)) for g in grp],
                "ems": [round(x, 4) for x in ems],
                "mean": round(m_em, 4), "std": round(s_em, 4),
            })

    # K_train compression overview (early_mid r=2)
    k_comp_summary = []
    for r in rows:
        if r.get("phase") == "P1" and r.get("depth_band") == "early_mid" and int(r.get("rank", 0)) == 2 and int(r.get("seed", 7)) == 7 and r.get("arch", "gate_up_down") == "gate_up_down":
            kc = r.get("gating", {}).get("k_train_compression", {})
            if kc:
                k_comp_summary.append({
                    "model_tag": r["model_tag"],
                    "weights_kb": r["footprint"]["weights_kb_fp16"],
                    "dedup_kb": kc.get("dedup_ent_fp16", {}).get("kb", 0.0),
                    "dedup_auc": kc.get("dedup_ent_fp16", {}).get("s_key_auroc_ood", 0.0),
                    "jl64_kb": kc.get("jl_proj_64_fp16", {}).get("kb", 0.0),
                    "jl64_auc": kc.get("jl_proj_64_fp16", {}).get("s_key_auroc_ood", 0.0),
                    "sign1_kb": kc.get("sign_1bit", {}).get("kb", 0.0),
                    "sign1_auc": kc.get("sign_1bit", {}).get("s_key_auroc_ood", 0.0),
                    "aproj_kb": kc.get("adapter_A_proj_fp16", {}).get("kb", 0.0),
                    "aproj_auc": kc.get("adapter_A_proj_fp16", {}).get("s_key_auroc_ood", 0.0),
                })

    return {"lr_checks": lr_checks, "multi_seed": multi_seed, "k_comp_summary": k_comp_summary}


def compute_cf_and_bus_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    cf_rows = [
        {
            "model_tag": r["model_tag"],
            "depth_band": r["depth_band"],
            "rank": r["rank"],
            **r["cf_metrics"],
            "prose_ppl_ratio": r["core_integrity"]["prose_ppl_ratio"],
            "R_ret": r["core_integrity"]["R_ret"],
        }
        for r in rows if r.get("phase") == "P3_CF"
    ]
    bus_rows = [
        {
            "model_tag": r["model_tag"],
            "depth_band": r["depth_band"],
            "rank": r["rank"],
            **r["wiki_mixed_bus"],
        }
        for r in rows if r.get("wiki_mixed_bus", {}).get("enabled")
    ]
    return {"cf": cf_rows, "wiki_mixed_bus": bus_rows}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_h1(h1: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.5))
    iso = h1["iso_rank_early_mid"]
    for rk_key in ("r1", "r2", "r4", "r8"):
        if rk_key not in iso or not iso[rk_key]["entries"]:
            continue
        ents = iso[rk_key]["entries"]
        xs = [e["params_b"] for e in ents]
        em_m = [e["eval_em_mean"] for e in ents]
        em_s = [e["eval_em_std"] for e in ents]
        axes[0].errorbar(xs, em_m, yerr=em_s, marker="o", capsize=3, label=rk_key)
        axes[1].plot(xs, [e["ig_bits_per_param_mean"] for e in ents], marker="o", label=rk_key)
        axes[2].plot(xs, [e["ig_fraction_per_100k_mean"] for e in ents], marker="o", label=rk_key)

    for b_name in ("L1_~70K", "L5_~175K", "L5_~350K", "L5_~690K"):
        ents = h1.get("iso_param_buckets", {}).get(b_name, [])
        if not ents:
            continue
        axes[3].errorbar(
            [e["params_b"] for e in ents],
            [e["eval_em_mean"] for e in ents],
            yerr=[e["eval_em_std"] for e in ents],
            marker="s", capsize=3, label=b_name,
        )

    axes[0].set_title("Iso-Rank Eval EM vs. Scale (early_mid)")
    axes[0].set_ylabel("Exact Match")
    axes[1].set_title("Iso-Rank IG Bits / Param")
    axes[1].set_ylabel("IG Bits / Param")
    axes[2].set_title("Iso-Rank IG Frac / 100k Params")
    axes[2].set_ylabel("IG Frac / 100k Params")
    axes[3].set_title("Iso-Param Eval EM vs. Scale (±30% bucket)")
    axes[3].set_ylabel("Exact Match")
    for ax in axes:
        ax.set_xlabel("Model Params (B)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_h2(h2: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    for grp_name, ax_idx, order in (
        ("L5", 0, ["early_mid", "center_mid", "late_mid", "deep_late"]),
        ("L1", 1, ["L1_early", "L1_center", "L1_late", "L1_deep"]),
    ):
        ax = axes[ax_idx]
        for mtag, entries in h2[grp_name].items():
            sub = [e for e in entries if e["rank"] == 2]
            if not sub:
                continue
            sub.sort(key=lambda e: order.index(e["depth_band"]) if e["depth_band"] in order else 99)
            xs = [order.index(e["depth_band"]) for e in sub]
            ax.plot(xs, [e["eval_em"] for e in sub], marker="o", label=f"{mtag} EM")
            ax.plot(xs, [e["old_world_popular_em"] for e in sub], marker="^", linestyle="--", alpha=0.75, label=f"{mtag} OldEM")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order, rotation=15)
        ax.set_title(f"H2 Depth Profile ({grp_name}, r=2): Eval EM & Raw OldEM")
        ax.set_ylabel("Exact Match")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_gating_cf_bus(rows: List[Dict[str, Any]], cf_bus: Dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    p12_l5 = [
        r for r in rows
        if r.get("phase") in ("P1", "P2")
        and r.get("arch", "gate_up_down") == "gate_up_down"
        and _is_default_lr(r)
        and r.get("depth_band") in ("early_mid", "late_mid", "deep_late")
        and "gating" in r
    ]
    for grp_label, bands, color in (("early_mid", ("early_mid",), "#1f77b4"), ("late/deep", ("late_mid", "deep_late"), "#d62728")):
        sub = [r for r in p12_l5 if r["depth_band"] in bands]
        if not sub:
            continue
        axes[0].scatter(
            [r["gating"]["pareto_table"]["cal_tpr_90"]["ood_abstain_rate"] for r in sub],
            [r["gating"]["pareto_table"]["cal_tpr_90"]["gated_em"] for r in sub],
            alpha=0.75, marker="o", color=color, label=f"{grp_label} (stock)",
        )
        axes[0].scatter(
            [r["gating"].get("egress_cos", {}).get("pareto_table", {}).get("cal_tpr_90", {}).get("ood_abstain_rate", 0.0) for r in sub],
            [r["gating"].get("egress_cos", {}).get("pareto_table", {}).get("cal_tpr_90", {}).get("gated_em", 0.0) for r in sub],
            alpha=0.85, marker="^", color=color, edgecolor="black", linewidth=0.5, label=f"{grp_label} (cos)",
        )
    axes[0].set_title("Gating Pareto (|L|=5, cal_tpr=0.90): Stock vs Cos")
    axes[0].set_xlabel("OOD Abstain Rate")
    axes[0].set_ylabel("Gated Eval EM")
    axes[0].set_xlim(-0.02, 1.05)
    axes[0].set_ylim(-0.02, 1.05)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")

    cf_rows = cf_bus["cf"]
    if cf_rows:
        labels = [f"{r['model_tag']}\n{r['depth_band']}_r{r['rank']}" for r in cf_rows]
        x = np.arange(len(labels))
        w = 0.35
        axes[1].bar(x - w / 2, [r["cf_override_em"] for r in cf_rows], w, label="CF Override")
        axes[1].bar(x + w / 2, [r["orig_prior_bleed_em"] for r in cf_rows], w, label="Prior Bleed")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=35, fontsize=6)
        axes[1].legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    axes[1].set_title("WIKI_CF Override vs Prior Bleed")
    axes[1].set_ylim(0.0, 1.15)
    axes[1].grid(alpha=0.3, axis="y")

    bus_rows = cf_bus["wiki_mixed_bus"]
    if bus_rows:
        opt_a_ar = [r["option_a_bus_hit_miss"]["arith_acc"] for r in bus_rows]
        opt_a_em = [r["option_a_bus_hit_miss"]["in_db_em"] for r in bus_rows]
        opt_a_ood = [r["option_a_bus_hit_miss"]["ood_abstain_rate"] for r in bus_rows]
        base_ar = [r["baseline_hard_abort"]["arith_acc"] for r in bus_rows]
        x = np.arange(len(bus_rows))
        w = 0.20
        axes[2].bar(x - 1.5 * w, opt_a_ar, w, label="OptA Arith")
        axes[2].bar(x - 0.5 * w, opt_a_em, w, label="OptA IN_DB")
        axes[2].bar(x + 0.5 * w, opt_a_ood, w, label="OptA OOD Abs")
        axes[2].bar(x + 1.5 * w, base_ar, w, label="HardAbort Arith")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels([f"{r['model_tag']}\n{r['depth_band']}" for r in bus_rows], rotation=25, fontsize=6)
        axes[2].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=4)
    axes[2].set_title("WIKI_MIXED_BUS (24 items; Base IN_DB omitted*)", y=1.13)
    axes[2].set_ylim(0.0, 1.08)
    axes[2].grid(alpha=0.3, axis="y")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown summary
# ---------------------------------------------------------------------------

def _fmt_spearman(sp: Dict[str, Dict[str, Any]]) -> str:
    parts = []
    for k, v in sp.items():
        tag = "perm" if v.get("p_kind") == "exact_perm" else "t"
        parts.append(f"{k}: ρ={v['rho']:.3f} (exact p={v['p']:.4f}, n={v['n']})" if tag == "perm" else f"{k}: ρ={v['rho']:.3f} (p={v['p']:.4f})")
    return ", ".join(parts)


def write_summary_md(
    reports: List[Dict[str, Any]],
    rows: List[Dict[str, Any]],
    h1: Dict[str, Any],
    h2: Dict[str, Any],
    cf_bus: Dict[str, Any],
    diag: Dict[str, Any],
    out_md: Path,
) -> None:
    lines: List[str] = [
        "# CCBG Experiment 17 — Real-World Wikidata Compression Scaling Summary",
        "",
        f"- **Reports loaded:** {len(reports)}",
        f"- **Total runs:** {len(rows)}",
        "- **Statistical note:** Spearman *p*-values use exact two-sided permutation tests for `n <= 8` (for `n=3`, the minimum attainable exact two-sided *p* is `0.3333`).",
        "- **Audit note:** See [`exp17_neon_review.md`](exp17_neon_review.md) for the full independent red-team audit (`PASS_WITH_CAVEATS`).",
        "",
        "## H1: Model Scale vs. Compression Efficiency (`early_mid`, `gate_up_down`)",
        "",
        "> **Summary verdict on H1:** Not supported at `N=360`. Parameter-normalized compression (`IG bits/param`, `IG Frac / 100k`) drops with scale across iso-rank and all `|L|=5` iso-parameter buckets (and `L5_~690K` EM declines monotonically from `0.944 -> 0.782`).",
        "",
    ]
    for rk_key, blk in h1["iso_rank_early_mid"].items():
        lines.append(f"### Iso-Rank `{rk_key}`")
        lines.append("| Model | Params (B) | n_seeds | Cartridge Params | Eval EM (mean±std) | Wilson 95% CI | Alias EM | IG bits/param | IG Frac / 100k | Recall bits/param |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for e in blk["entries"]:
            ci_lo, ci_hi = e["eval_em_ci95"]
            lines.append(
                f"| {e['model_tag']} | {e['params_b']:.2f} | {e['n_seeds']} | {e['n_params']:,} | "
                f"{e['eval_em_mean']:.3f}±{e['eval_em_std']:.3f} | [{ci_lo:.3f}, {ci_hi:.3f}] | {e['alias_em_mean']:.3f} | "
                f"{e['ig_bits_per_param_mean']:.5f} | {e['ig_fraction_per_100k_mean']:.3f} | {e['recall_bits_per_param_mean']:.5f} |"
            )
        if blk["spearman_vs_scale"]:
            lines.append(f"- Spearman vs. scale (all models): {_fmt_spearman(blk['spearman_vs_scale'])}")
        if blk.get("qwen_only_spearman_vs_scale"):
            lines.append(f"- Spearman vs. scale (Qwen-only): {_fmt_spearman(blk['qwen_only_spearman_vs_scale'])}")
        lines.append("")

    if h1.get("iso_param_buckets"):
        lines.append("### Cross-Scale Iso-Parameter Buckets (`early_mid` / `L1_early`, ±30% tolerance)")
        for b_name, entries in h1["iso_param_buckets"].items():
            lines.append(f"#### Bucket `{b_name}`")
            lines.append("| Model | Params (B) | Rank | Cartridge Params | n_seeds | Eval EM (mean±std) | IG bits/param | IG Frac / 100k |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for e in entries:
                lines.append(
                    f"| {e['model_tag']} | {e['params_b']:.2f} | {e['rank']} | {e['n_params']:,} | "
                    f"{e['n_seeds']} | {e['eval_em_mean']:.3f}±{e['eval_em_std']:.3f} | {e['ig_bits_per_param_mean']:.5f} | "
                    f"{e['ig_fraction_per_100k_mean']:.3f} |"
                )
            sp_b = h1.get("iso_param_spearman", {}).get(b_name)
            if sp_b:
                lines.append(f"- Spearman vs. scale: {_fmt_spearman(sp_b)}")
            lines.append("")

    if h1["arch_iso_param_control"]:
        lines.extend([
            "### Iso-Parameter Architecture Control (`gate_up_down r=2` vs. `down_only r=6`)",
            "| Model | GUD Params | GUD EM (mean / s7) | GUD Gap | GUD Stock OOD | DownOnly Params | DownOnly EM (Train) | DownOnly Gap | DownOnly Stock OOD |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for c in h1["arch_iso_param_control"]:
            lines.append(
                f"| {c['model_tag']} | {c['gate_up_down_r2_params']:,} | "
                f"{c['gate_up_down_r2_em']:.3f} / {c['gate_up_down_r2_em_seed7']:.3f} | {c['gate_up_down_r2_gen_gap']:.3f} | {c['gate_up_down_r2_stock_ood_auc']:.3f} | "
                f"{c['down_only_r6_params']:,} | {c['down_only_r6_em']:.3f} ({c['down_only_r6_train_em']:.3f}) | {c['down_only_r6_gen_gap']:.3f} | {c['down_only_r6_stock_ood_auc']:.3f} |"
            )
        lines.append("")

    lines.append("## H2: Layer Depth Profile (`|L|=5` and `|L|=1`)")
    lines.append("")
    lines.append("*Note on `OldRet`:* `Qwen2.5-0.5B` has `base_old_em = 0.000`, so `OldRet` is reported as `N/A`. On `1.5B`/`3B`/`SmolLM2`, `OldRet > 1.0` reflects concise output-format alignment rather than true memory gain. *Note on `egress_cos`:* in the executed JSONs, `LocalMidBandEgressCos` reads unmounted `M_base` activations (identical to 1-pass at `|L|=1` and `min(db_layers)`, not strictly fused on `|L|=5`).")
    lines.append("")
    for grp_name in ("L5", "L1"):
        for mtag, entries in h2[grp_name].items():
            lines.append(f"### {mtag} (`{grp_name}`)")
            lines.append("| Band | Rank | Eval EM (rf/ef) | Alias EM | IG b/p | PPL× (g/u) | OldEM (Ret) | g_rel Pool5/Prose | R_ret | AUROC OOD (stk/cos) | Pareto90 EM/OOD (stk) | Pareto90 EM/OOD (cos) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for e in entries:
                ret_str = "N/A" if e["baseline_old_em"] <= 0.0 else f"{e['old_world_retention']:.3f}"
                lines.append(
                    f"| {e['depth_band']} | {e['rank']} | {e['eval_em']:.3f} ({e['eval_em_rf']:.2f}/{e['eval_em_ef']:.2f}) | "
                    f"{e['alias_em']:.3f} | {e['ig_bits_per_param']:.5f} | "
                    f"{e['prose_ppl_ratio_gated']:.3f}/{e['prose_ppl_ratio_ungated']:.3f} | "
                    f"{e['old_world_popular_em']:.3f} ({ret_str}) | "
                    f"{e['g_rel_pool5_block']:.3f}/{e['g_rel_prose_block_rate']:.3f} | {e['R_ret']:.3f} | "
                    f"{e['auroc_ood']:.3f}/{e['auroc_ood_cos']:.3f} | "
                    f"{e['pareto_90_em']:.3f}/{e['pareto_90_ood_abs']:.3f} | "
                    f"{e['pareto_90_em_cos']:.3f}/{e['pareto_90_ood_abs_cos']:.3f} |"
                )
            lines.append("")

    if diag.get("lr_checks"):
        lines.extend([
            "## Diagnostics: Non-Default LR Sensitivity (3B `L1_early r=2`)",
            "| Model | Run ID | LR | Seed | Eval EM | Train EM | IG b/p | PPL× (u) | erank | AUROC OOD (stk/cos) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for c in diag["lr_checks"]:
            lines.append(
                f"| {c['model_tag']} | `{c['run_id']}` | {c['lr']:.4f} | {c['seed']} | {c['eval_em']:.3f} | {c['train_em']:.3f} | "
                f"{c['ig_bpp']:.5f} | {c['ppl_ung']:.3f} | {c['erank']:.2f} | {c['auroc_ood_stock']:.3f}/{c['auroc_ood_cos']:.3f} |"
            )
        lines.append("")

    if diag.get("multi_seed"):
        lines.extend([
            "## Diagnostics: Multi-Seed Variance",
            "| Model | Band | Rank | n_seeds | Seeds | Eval EMs | Mean±Std |",
            "|---|---|---:|---:|---|---|---:|",
        ])
        for ms in diag["multi_seed"]:
            lines.append(
                f"| {ms['model_tag']} | {ms['depth_band']} | {ms['rank']} | {ms['n_seeds']} | "
                f"{ms['seeds']} | {ms['ems']} | {ms['mean']:.3f}±{ms['std']:.3f} |"
            )
        lines.append("")

    if diag.get("k_comp_summary"):
        lines.extend([
            "## Diagnostics: `K_train` Key-Store Compression (`early_mid r=2, seed=7`)",
            "| Model | Weights (KB) | Dedup KB (AUC) | JL-64 KB (AUC) | 1-bit Sign KB (AUC) | adapter_A_proj KB (AUC, fails) |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for kc in diag["k_comp_summary"]:
            lines.append(
                f"| {kc['model_tag']} | {kc['weights_kb']:.1f} | {kc['dedup_kb']:.1f} ({kc['dedup_auc']:.3f}) | "
                f"{kc['jl64_kb']:.1f} ({kc['jl64_auc']:.3f}) | {kc['sign1_kb']:.1f} ({kc['sign1_auc']:.3f}) | "
                f"{kc['aproj_kb']:.1f} ({kc['aproj_auc']:.3f}) |"
            )
        lines.append("")

    if cf_bus["cf"]:
        lines.extend([
            "## Phase 3: Counterfactual Override (`WIKI_CF`, N=48)",
            "| Model | Band | Rank | CF Override EM | Prior Bleed EM | Orig Base | Orig Restored | Exact Restore | PPL× |",
            "|---|---|---:|---:|---:|---:|---:|---|---:|",
        ])
        for c in cf_bus["cf"]:
            lines.append(
                f"| {c['model_tag']} | {c['depth_band']} | {c['rank']} | {c['cf_override_em']:.3f} | "
                f"{c['orig_prior_bleed_em']:.3f} | {c['orig_em_base']:.3f} | {c['orig_em_restored']:.3f} | "
                f"{c['restoration_exact']} | {c['prose_ppl_ratio']:.3f} |"
            )
        lines.append("")
        lines.append("*Caveat:* Qwen `Orig Base` is only `0.010–0.240`; `Llama-3.2-1B` (`base_em=0.458`) was not run on `P3_CF`.")
        lines.append("")

    if cf_bus["wiki_mixed_bus"]:
        lines.extend([
            "## Transparent Memory-Bus (`WIKI_MIXED_BUS`, N=24)",
            "| Model | Band | Rank | OptA Arith | OptA IN_DB | OptA OOD Abs | OptA Abort | Bus OOD Miss (cos/stk) | Base Arith | Base IN_DB* | Base Abort |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for b in cf_bus["wiki_mixed_bus"]:
            oa = b["option_a_bus_hit_miss"]
            ba = b["baseline_hard_abort"]
            stk_miss = oa.get("stock_bus_ood_miss_rate", 0.0)
            cos_miss = oa.get("bus_ood_miss_rate", 0.0)
            lines.append(
                f"| {b['model_tag']} | {b['depth_band']} | {b['rank']} | {oa['arith_acc']:.3f} | {oa['in_db_em']:.3f} | "
                f"{oa['ood_abstain_rate']:.3f} | {oa['hard_abort_rate']:.3f} | {cos_miss:.3f}/{stk_miss:.3f} | "
                f"{ba['arith_acc']:.3f} | {ba['in_db_em']:.3f}* | {ba['hard_abort_rate']:.3f} |"
            )
        lines.append("")
        lines.append("*\\*Bug note (fixed in code for future runs):* In these historical JSONs, `baseline_hard_abort` evaluated the bare unmounted `model` on non-aborted turns, artificially forcing `Base IN_DB = 0.000`. Only `Base Abort` and `Base Arith` on aborted turns are valid comparisons.")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze CCBG Experiment 17 reports")
    ap.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    ap.add_argument("--pattern", type=str, default="exp17_wikidata_*.json")
    ap.add_argument("--out-md", type=Path, default=None)
    args = ap.parse_args()

    reports = _load_reports(args.reports_dir, args.pattern)
    if not reports:
        print(f"No matching Exp 17 reports found in {args.reports_dir} ({args.pattern}).")
        return

    rows = _flatten_runs(reports)
    h1 = compute_h1_stats(rows)
    h2 = compute_h2_stats(rows)
    cf_bus = compute_cf_and_bus_stats(rows)
    diag = compute_extra_diagnostics(rows)

    fig_dir = args.reports_dir / "figures"
    plot_h1(h1, fig_dir / "exp17_h1_scale_compression.png")
    plot_h2(h2, fig_dir / "exp17_h2_depth_pareto.png")
    plot_gating_cf_bus(rows, cf_bus, fig_dir / "exp17_gating_and_cf.png")

    out_md = args.out_md or (args.reports_dir / "exp17_wikidata_compression_summary.md")
    write_summary_md(reports, rows, h1, h2, cf_bus, diag, out_md)
    print(f"[DONE] Analyzed {len(reports)} reports ({len(rows)} runs) -> {out_md}")


if __name__ == "__main__":
    main()
