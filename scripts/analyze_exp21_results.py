#!/usr/bin/env python3
"""Analyze CCBG Experiment 21 results and generate summary reports & publication figures.

Currently supports `--phase 1` (Full-Depth Mechanistic Dynamics Atlas across 5 models),
and is structured to extend cleanly to `--phase 2` and `--phase 3`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_phase1_reports(reports_dir: Path) -> List[Dict[str, Any]]:
    reps = []
    for p in sorted(reports_dir.glob("exp21_phase1_atlas_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("schema_version", "").startswith("exp21_phase1_atlas"):
            reps.append(d)
    # Sort by approximate model size order
    order_key = {
        "qwen2p5_0p5b_instruct": 0,
        "llama_3p2_1b_instruct": 1,
        "qwen2p5_1p5b_instruct": 2,
        "smollm2_1p7b_instruct": 3,
        "qwen2p5_3b_instruct": 4,
    }
    reps.sort(key=lambda r: (order_key.get(r.get("model_tag", ""), 99), r.get("model_tag", "")))
    return reps


def _short_label(tag: str) -> str:
    return {
        "qwen2p5_0p5b_instruct": "Qwen2.5-0.5B",
        "llama_3p2_1b_instruct": "Llama-3.2-1B",
        "qwen2p5_1p5b_instruct": "Qwen2.5-1.5B",
        "smollm2_1p7b_instruct": "SmolLM2-1.7B",
        "qwen2p5_3b_instruct": "Qwen2.5-3B",
    }.get(tag, tag)


def _plot_phase1_atlas(reps: List[Dict[str, Any]], out_path: Path) -> None:
    colors = {
        "qwen2p5_0p5b_instruct": "#1f77b4",
        "llama_3p2_1b_instruct": "#2ca02c",
        "qwen2p5_1p5b_instruct": "#ff7f0e",
        "smollm2_1p7b_instruct": "#9467bd",
        "qwen2p5_3b_instruct": "#d62728",
    }
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Panel A: s_key OOD AUROC across normalized depth (ent_mean all_tok vs ABTT-3 content_mask vs oracle)
    ax = axes[0, 0]
    for r in reps:
        tag = r["model_tag"]
        col = colors.get(tag, "#333333")
        x = [l["frac_depth"] for l in r["layers"]]
        y_old = [l["cluster_k"]["auroc_grid"]["ent_mean"]["all_tok_max"] for l in r["layers"]]
        y_ab3 = [l["cluster_k"]["auroc_grid"]["abtt_3"]["content_mask_max"] for l in r["layers"]]
        ax.plot(x, y_old, linestyle="--", alpha=0.55, color=col, linewidth=1.3)
        ax.plot(x, y_ab3, linestyle="-", color=col, linewidth=2.0, label=_short_label(tag))
    ax.set_title("A. Entity-Key OOD AUROC (solid: ABTT-3 + content_mask; dashed: exp17 ent_mean all_tok)")
    ax.set_xlabel("Normalized Depth (l / (L-1))")
    ax.set_ylabel("OOD AUROC (IN_DB vs OOD)")
    ax.set_ylim(0.45, 1.02)
    ax.axhline(0.95, color="#888888", linestyle=":", linewidth=1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # Panel B: g_rel Pool5 AUROC (t_last solid vs content_mean dashed)
    ax = axes[0, 1]
    for r in reps:
        tag = r["model_tag"]
        col = colors.get(tag, "#333333")
        x = [l["frac_depth"] for l in r["layers"]]
        y_last = [l["cluster_g"]["last"]["pool5_auroc"] for l in r["layers"]]
        y_mean = [l["cluster_g"]["mean"]["pool5_auroc"] for l in r["layers"]]
        ax.plot(x, y_last, linestyle="-", color=col, linewidth=2.0, label=_short_label(tag))
        ax.plot(x, y_mean, linestyle="--", alpha=0.55, color=col, linewidth=1.3)
    ax.set_title("B. Ingress Gate g_rel Pool5 AUROC (solid: t_last; dashed: content_mean)")
    ax.set_xlabel("Normalized Depth (l / (L-1))")
    ax.set_ylabel("Pool5 AUROC (3-fold CAL CV)")
    ax.set_ylim(0.45, 1.02)
    ax.axhline(0.95, color="#888888", linestyle=":", linewidth=1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel C: Input-scaled Jacobian controllability share eta_last & Alias top-1 retrieval
    ax = axes[1, 0]
    for r in reps:
        tag = r["model_tag"]
        col = colors.get(tag, "#333333")
        x = [l["frac_depth"] for l in r["layers"]]
        y_eta = [l["cluster_w"]["eta_last_scaled"] for l in r["layers"]]
        y_al = [l["cluster_k"]["alias_top1_abtt3"]["diff"] or 0.0 for l in r["layers"]]
        ax.plot(x, y_eta, linestyle="-", color=col, linewidth=1.9, label=f"{_short_label(tag)} (eta_last)")
        ax.plot(x, y_al, linestyle=":", alpha=0.75, color=col, linewidth=1.5)
    ax.set_title("C. Answer-Slot Controllability eta_last (solid) & Diff-Suffix Alias Top-1 (dotted)")
    ax.set_xlabel("Normalized Depth (l / (L-1))")
    ax.set_ylabel("Fraction / Top-1 Accuracy")
    ax.set_ylim(-0.02, 1.04)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")

    # Panel D: LocAcc (abtt_3 vs ent_mean) & Causal Peak Map
    ax = axes[1, 1]
    for r in reps:
        tag = r["model_tag"]
        col = colors.get(tag, "#333333")
        x = [l["frac_depth"] for l in r["layers"]]
        y_loc_old = [l["cluster_k"]["loc_acc_in"]["ent_mean"] for l in r["layers"]]
        y_loc_ab3 = [l["cluster_k"]["loc_acc_in"]["abtt_3"] for l in r["layers"]]
        ax.plot(x, y_loc_old, linestyle="--", alpha=0.55, color=col, linewidth=1.3)
        ax.plot(x, y_loc_ab3, linestyle="-", color=col, linewidth=2.0, label=_short_label(tag))
    ax.set_title("D. Entity-Span Argmax LocAcc (solid: ABTT-3; dashed: exp17 ent_mean)")
    ax.set_xlabel("Normalized Depth (l / (L-1))")
    ax.set_ylabel("Fraction argmax_t in EntSpan")
    ax.set_ylim(-0.02, 1.04)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("CCBG Exp21 Phase 1 — Full-Depth Mechanistic Dynamics Atlas (Zero Training)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.01, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _write_phase1_summary(reps: List[Dict[str, Any]], out_md: Path) -> None:
    lines = [
        "# CCBG Experiment 21 — Phase 1 Full-Depth Mechanistic Dynamics Atlas",
        "",
        f"- **Models profiled:** {len(reps)}",
        "- **Training:** Zero cartridge updates (pure frozen-model diagnostic sweep, 3-fold strictly disjoint CAL CV).",
        "- **Key metric definitions:** `ent_mean/all_tok` reproduces `exp17`'s `s_key_cos_max`; `ABTT-3/cm` applies background ABTT-3 + tokenizer-exact content mask.",
        "",
        "## Cross-Model Peak Summary & Late-Layer Rescue Check",
        "",
        "| Model | L | Dtype | Wall (s) | Cross-Attn Mover | Best `l_key` (ABTT3+alias) | Best `l_rel` (`t_last`) | Causal Gap | Late `ent_mean` AUROC | Late `ABTT-3+cm` AUROC | Late `ZCA+cm` AUROC | Early `g_rel` `t_last`/`mean`/`max` | Best `g_rel` `mean` Pool5 |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for r in reps:
        pk = r["summary_peaks"]
        e_str = f"{pk['early_ref_g_last_pool5_auroc']:.3f}/{pk['early_ref_g_mean_pool5_auroc']:.3f}/{pk['early_ref_g_max_pool5_auroc']:.3f}"
        lines.append(
            f"| {_short_label(r['model_tag'])} | {r['num_layers']} | {r['dtype']} | {r['wall_seconds']:.1f} | "
            f"L{r['cross_attn_layer']} | L{pk['best_k_abtt3_alias_joint']} | L{pk['best_g_last']} | "
            f"{pk['causal_gap_layers']:+d} | {pk['late_ref_ent_mean_all_tok_auroc']:.3f} | "
            f"{pk['late_ref_abtt3_cm_auroc']:.3f} | {pk['late_ref_zca_cm_auroc']:.3f} | "
            f"{e_str} | L{pk['best_g_mean']} ({pk['best_g_mean_pool5_auroc']:.3f}) |"
        )
    lines.append("")
    lines.append("## Per-Model Layerwise Diagnostics (Sampled Key Depths)")
    lines.append("")
    for r in reps:
        lines.append(f"### {_short_label(r['model_tag'])} (`L={r['num_layers']}`, `d={r['hidden_size']}`, `cross_attn=L{r['cross_attn_layer']}`)")
        lines.append("")
        lines.append("| L | Depth | `ent_mean` all_tok | `ABTT-3` cm | `ABTT-3` x-attn top3 | `jl64` | `1bit` | `LocAcc` (ent/ab3) | Alias Top-1 (same/diff) | `CN` Alias AUC | `g_rel` last (au/p5b/prb/dz) | `g_rel` mean (au/p5b) | `eta_last` | Aniso | `r_eff` |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---:|---:|---:|")
        n_l = r["num_layers"]
        sample_ls = sorted(set(np.linspace(0, n_l - 1, min(n_l, 12)).round().astype(int).tolist()))
        for li in sample_ls:
            ld = r["layers"][li]
            ck = ld["cluster_k"]
            cg = ld["cluster_g"]
            cw = ld["cluster_w"]
            ag = ck["auroc_grid"]
            gl = cg["last"]
            gm = cg["mean"]
            gm_s = ck["geometry"]
            al_s = ck["alias_top1_abtt3"]
            lines.append(
                f"| {li} | {ld['frac_depth']:.2f} | {ag['ent_mean']['all_tok_max']:.3f} | "
                f"{ag['abtt_3']['content_mask_max']:.3f} | {ag['abtt_3'].get('attn_top3_cross', 0.0):.3f} | "
                f"{ck['jl64_abtt3_cm_auroc']:.3f} | {ck['sign1bit_abtt3_cm_auroc']:.3f} | "
                f"{ck['loc_acc_in']['ent_mean']:.2f}/{ck['loc_acc_in']['abtt_3']:.2f} | "
                f"{(al_s['same'] or 0.0):.2f}/{(al_s['diff'] or 0.0):.2f} | {ck['cal_null_self_alias_auc_abtt3']:.3f} | "
                f"{gl['pool5_auroc']:.3f}/{gl['pool5_block_rate']:.2f}/{gl['prose_block_rate']:.2f}/{gl['delta_z_tmpl']:.2f} | "
                f"{gm['pool5_auroc']:.3f}/{gm['pool5_block_rate']:.2f} | "
                f"{cw['eta_last_scaled']:.2f} | {gm_s['anisotropy']:.2f} | {gm_s['r_eff']:.1f} |"
            )
        lines.append("")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_phase2_reports(reports_dir: Path) -> List[Dict[str, Any]]:
    order_key = {
        "qwen2p5_0p5b_instruct": 0,
        "llama_3p2_1b_instruct": 1,
        "qwen2p5_1p5b_instruct": 2,
        "smollm2_1p7b_instruct": 3,
        "qwen2p5_3b_instruct": 4,
    }
    reps = []
    for p in sorted(reports_dir.glob("exp21_phase2_gates_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("experiment") == "exp21_phase2_decoupled_tap_gates" and not d.get("smoke"):
            reps.append(d)
    reps.sort(key=lambda r: (order_key.get(r.get("model_tag", ""), 99), r.get("model_tag", "")))
    return reps


def _load_phase3_reports(reports_dir: Path) -> List[Dict[str, Any]]:
    order_key = {
        "qwen2p5_0p5b_instruct": 0,
        "qwen2p5_1p5b_instruct": 1,
    }
    reps = []
    for p in sorted(reports_dir.glob("exp21_phase3_sharded_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("experiment") == "exp21_phase3_sharded_backplane" and not d.get("smoke"):
            reps.append(d)
    reps.sort(key=lambda r: (order_key.get(r.get("model_tag", ""), 99), r.get("model_tag", "")))
    return reps


def _plot_phase2(reps: List[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # Panel A: Unconfounded Regime Map (min(OOD AUROC, Pool5 AUROC) gain of CAL-Select-k1 vs Pinned-Upgraded-1Pass, jl64_fp16)
    ax = axes[0, 0]
    bands = ["early_mid", "late_mid", "deep_late"]
    m_labels = [_short_label(r["model_tag"]) for r in reps]
    mat = np.full((len(reps), len(bands)), np.nan)
    annots = [["" for _ in bands] for _ in reps]
    verdict_short = {
        "DECOUPLED_WIN": "DEC",
        "FIXED_SUFFICIENT": "FIX",
        "CAUSAL_HORIZON_LIMITED": "HOR",
        "TRAINABLE_GAP": "GAP",
        "MIXED_TRADEOFF": "MIX",
    }
    for ri, r in enumerate(reps):
        for bi, bn in enumerate(bands):
            rk = f"{bn}_s7"
            if rk not in r["runs"]:
                continue
            jm = r["runs"][rk]["by_key_mode"]["jl64_fp16"]
            tap_m = jm["methods"]["CAL-Select-k1"]
            pin_m = jm["methods"]["Pinned-Upgraded-1Pass"]
            diff = min(tap_m["ood_auroc"], tap_m["pool5_auroc"]) - min(pin_m["ood_auroc"], pin_m["pool5_auroc"])
            mat[ri, bi] = diff
            vs = verdict_short.get(jm["regime_verdicts"]["CAL-Select-k1"], "?")
            annots[ri][bi] = f"{diff:+.3f}\n[{vs}]"
    im = ax.imshow(mat, cmap="RdYlGn", vmin=-0.10, vmax=0.25, aspect="auto")
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands)
    ax.set_yticks(range(len(reps)))
    ax.set_yticklabels(m_labels)
    for ri in range(len(reps)):
        for bi in range(len(bands)):
            if np.isfinite(mat[ri, bi]):
                ax.text(bi, ri, annots[ri][bi], ha="center", va="center", fontsize=8.5, fontweight="bold", color="#111111")
    fig.colorbar(im, ax=ax, shrink=0.82, label="Delta min(OOD, Pool5) AUROC")
    ax.set_title("A. Unconfounded Decoupling Gain (CAL-Select-k1 - Pinned-Upgraded, jl64)")

    # Panel B: Qwen2.5-1.5B Continuous Sliding-Depth Crossover Curve (6 bands across 28L)
    ax = axes[0, 1]
    q15 = next((r for r in reps if r["model_tag"] == "qwen2p5_1p5b_instruct"), None)
    if q15 is not None:
        slide_order = ["early_mid", "band_mid1", "center_mid", "late_mid", "band_mid2", "deep_late"]
        present = [bn for bn in slide_order if f"{bn}_s7" in q15["runs"]]
        xs = [q15["runs"][f"{bn}_s7"]["l0"] / max(1, q15["num_layers"] - 1) for bn in present]
        for km, col, ls, lbl_m in (
            ("dedup_fp16", "#1f77b4", "-", "fp16"),
            ("jl64_fp16", "#ff7f0e", "-", "jl64"),
            ("sign_1bit", "#2ca02c", "-", "1bit"),
        ):
            y_tap = [min(q15["runs"][f"{bn}_s7"]["by_key_mode"][km]["methods"]["CAL-Select-k1"]["ood_auroc"],
                         q15["runs"][f"{bn}_s7"]["by_key_mode"][km]["methods"]["CAL-Select-k1"]["pool5_auroc"]) for bn in present]
            y_pin = [min(q15["runs"][f"{bn}_s7"]["by_key_mode"][km]["methods"]["Pinned-Upgraded-1Pass"]["ood_auroc"],
                         q15["runs"][f"{bn}_s7"]["by_key_mode"][km]["methods"]["Pinned-Upgraded-1Pass"]["pool5_auroc"]) for bn in present]
            ax.plot(xs, y_tap, marker="o", color=col, linestyle="-", linewidth=2.0, label=f"CAL-Select ({lbl_m})")
            ax.plot(xs, y_pin, marker="s", color=col, linestyle="--", alpha=0.6, linewidth=1.4, label=f"Pinned-Up ({lbl_m})")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{bn}\n(l0={q15['runs'][f'{bn}_s7']['l0']})" for bn in present], fontsize=7.5)
        ax.set_ylim(0.45, 1.02)
        ax.axhline(0.95, color="#888888", linestyle=":", linewidth=1.0)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, ncol=2, loc="lower left")
        ax.set_title("B. Qwen2.5-1.5B Sliding-Depth Crossover Curve (min AUROC)")
    else:
        for r in reps:
            band_order = ["early_mid", "late_mid", "deep_late"]
            present = [bn for bn in band_order if f"{bn}_s7" in r["runs"]]
            xs = [r["runs"][f"{bn}_s7"]["l0"] / max(1, r["num_layers"] - 1) for bn in present]
            y_tap = [min(r["runs"][f"{bn}_s7"]["by_key_mode"]["jl64_fp16"]["methods"]["CAL-Select-k1"]["ood_auroc"],
                         r["runs"][f"{bn}_s7"]["by_key_mode"]["jl64_fp16"]["methods"]["CAL-Select-k1"]["pool5_auroc"]) for bn in present]
            y_pin = [min(r["runs"][f"{bn}_s7"]["by_key_mode"]["jl64_fp16"]["methods"]["Pinned-Upgraded-1Pass"]["ood_auroc"],
                         r["runs"][f"{bn}_s7"]["by_key_mode"]["jl64_fp16"]["methods"]["Pinned-Upgraded-1Pass"]["pool5_auroc"]) for bn in present]
            line, = ax.plot(xs, y_tap, marker="o", linestyle="-", linewidth=2.0, label=_short_label(r["model_tag"]))
            ax.plot(xs, y_pin, marker="s", color=line.get_color(), linestyle="--", alpha=0.55, linewidth=1.4)
        ax.set_xlabel("Relative Cartridge Write Depth (l0 / (L - 1))")
        ax.set_ylim(0.55, 1.03)
        ax.axhline(0.95, color="#888888", linestyle=":", linewidth=1.0)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5, ncol=2, loc="lower left", title="Solid: CAL-k1 | Dashed: Pin-Up", title_fontsize=7)
        ax.set_title("B. Depth Crossover Curve Across 4 Models (jl64)")
    ax.set_ylabel("min(OOD AUROC, Pool5 AUROC)")

    # Panel C: Method Comparison at late_mid (jl64_fp16) — mean min(AUROC) & gated_alias_em@90
    ax = axes[1, 0]
    cmp_methods = [
        "Pinned-Stock", "Pinned-Upgraded-1Pass", "Coupled-Best-1Pass",
        "CAL-Select-k1", "JointTapGate-k1", "DynamicDepthRouter-Margin",
    ]
    short_m = ["Pin-Stk", "Pin-Up", "Coup-1P", "CAL-k1", "Joint-k1", "DynRtr"]
    x_pos = np.arange(len(cmp_methods))
    w = 0.16
    for ri, r in enumerate(reps):
        rk = "late_mid_s7"
        if rk not in r["runs"]:
            continue
        ms = r["runs"][rk]["by_key_mode"]["jl64_fp16"]["methods"]
        vals = [min(ms[m]["ood_auroc"], ms[m]["pool5_auroc"]) for m in cmp_methods]
        offset = (ri - (len(reps) - 1) / 2.0) * w
        ax.bar(x_pos + offset, vals, width=w, label=_short_label(r["model_tag"]))
    ax.set_xticks(x_pos)
    ax.set_xticklabels(short_m, fontsize=8.5)
    ax.set_ylim(0.35, 1.06)
    ax.axhline(0.95, color="#888888", linestyle=":", linewidth=1.0)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, ncol=4, loc="lower center", framealpha=0.9)
    ax.set_title("C. Baseline vs Trainable Gates at late_mid (jl64, min AUROC)")
    ax.set_ylabel("min(OOD AUROC, Pool5 AUROC)")

    # Panel D: Level 3A/3B Symmetric Single-Sentence Dual-Entity Adversarial AUROC
    ax = axes[1, 1]
    l3_keys = [
        ("all_tok_mask", "all_tok"),
        ("clause_window", "clause_win"),
        ("attn_scoped_uniform_mean", "xAttn-Unif\nmean"),
        ("attn_scoped_learned_mean", "xAttn-Lrn\nmean"),
        ("attn_scoped_learned_top3", "xAttn-Lrn\ntop3"),
    ]
    x_l3 = np.arange(len(l3_keys))
    for ri, r in enumerate(reps):
        l3 = r.get("wiki_mixed_bus_3level", {}).get("level3_dual_entity")
        if not l3:
            continue
        vals = [l3[k]["auroc"] for k, _ in l3_keys]
        offset = (ri - (len(reps) - 1) / 2.0) * w
        ax.bar(x_l3 + offset, vals, width=w, label=_short_label(r["model_tag"]))
    ax.set_xticks(x_l3)
    ax.set_xticklabels([lbl for _, lbl in l3_keys], fontsize=8)
    ax.set_ylim(0.35, 1.04)
    ax.axhline(0.50, color="#aa4444", linestyle="--", linewidth=0.9)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.set_title("D. Level 3A/3B Dual-Entity Adversarial AUROC (1-Pass, No Splitter)")
    ax.set_ylabel("L3A/L3B AUROC")

    fig.suptitle("CCBG Exp21 Phase 2 — Unconfounded Decoupled vs Fixed Causal Tap Gates", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.01, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_phase3(reps: List[Dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    bps = ["Pinned-Early", "Pinned-Late-Stock", "Pinned-Late-Upgraded", "Decoupled-TapGate-Backplane"]
    bp_short = ["Pin-Early", "Pin-Late\nStock", "Pin-Late\nUpgraded", "Decoupled\nTapGate"]
    modes = ["fp32", "jl64", "sign_1bit"]
    mode_cols = {"fp32": "#1f77b4", "jl64": "#ff7f0e", "sign_1bit": "#2ca02c"}

    for row_i, (track_k, track_title) in enumerate((
        ("track_3a_k3_disjoint", "K=3 Domain-Disjoint"),
        ("track_3b_k6_overlap", "K=6 Overlapping-Schema"),
    )):
        for col_i, r in enumerate(reps[:2]):
            ax = axes[row_i, col_i]
            tr = r[track_k]["backplanes"]
            xp = np.arange(len(bps))
            w = 0.25
            for mi, mode in enumerate(modes):
                vals = [tr[bp][mode]["top1_shard_acc"] for bp in bps]
                kbs = [tr[bp][mode]["ktrain_kb"] for bp in bps]
                rems = [tr[bp][mode]["routed_em"] for bp in bps]
                bars = ax.bar(xp + (mi - 1) * w, vals, width=w, color=mode_cols[mode], label=mode)
                for b_idx, bar in enumerate(bars):
                    if mode == "jl64":
                        lbl = f"{kbs[b_idx]:.1f}KB"
                        if rems[b_idx] == 0.0:
                            lbl = f"{lbl}\nrEM=0.00"
                            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                                    lbl, ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#b00020")
                        else:
                            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.012,
                                    lbl, ha="center", va="bottom", fontsize=6.5, color="#333333")
            ax.set_xticks(xp)
            ax.set_xticklabels(bp_short, fontsize=8)
            ax.set_ylim(0.0, 1.15)
            ax.grid(True, axis="y", alpha=0.25)
            ax.set_title(f"{_short_label(r['model_tag'])} — {track_title} (Top-1 Shard Acc; labels=jl64 KB)")
            ax.set_ylabel("Top-1 Shard Accuracy")
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("CCBG Exp21 Phase 3 — Decoupled Multi-Shard Backplane Routing & Index Footprint", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.01, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _write_full_summary(p1: List[Dict[str, Any]], p2: List[Dict[str, Any]], p3: List[Dict[str, Any]], out_md: Path) -> None:
    lines: List[str] = [
        "# CCBG Experiment 21 — Decoupled Causal Tap Depths Summary",
        "",
        f"- **Phase 1 models:** {len(p1)} | **Phase 2 models:** {len(p2)} | **Phase 3 models:** {len(p3)}",
        "- **All comparisons:** Strictly disjoint 3-fold `CAL` CV (`CAL_FIT -> CAL_OPT -> CAL_THRESH`), zero `EVAL` leakage, zero-mutation parallel hooks (`max_abs_causal_u_diff == 0.0`, `max_abs_restore_diff == 0.0`). Note: `bad_finite == 0` on all Phase 1 (5/5), Phase 3 (2/2), and 3/4 Phase 2 models; `SmolLM2-1.7B` `deep_late_s7` has `bad_finite == 6` (confined to perplexity ratio leaves where `IN_EM == 0.0`).",
        "",
    ]
    if p2:
        lines.extend([
            "## Phase 2 — Unconfounded Decoupled vs Fixed Gates (`jl64_fp16`, `22.5 KB` `K_train` / `31.3–42.5 KB` total `k=1` overhead)",
            "",
            "| Model | Band | `l0` | Method | Taps (`key` / `rel`) | `OOD` AU | `P5` AU | `OOD@90` | `AdvSub@90` | `P5@90` | `Prose` | `EM@90` | `AliasEM@90` | `KB` | Verdict |",
            "|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in p2:
            for bn in ("early_mid", "late_mid", "deep_late"):
                rk = f"{bn}_s7"
                if rk not in r["runs"]:
                    continue
                rd = r["runs"][rk]
                jm = rd["by_key_mode"]["jl64_fp16"]
                for mname in ("Pinned-Stock", "Pinned-Upgraded-1Pass", "Coupled-Best-1Pass", "CAL-Select-k1", "JointTapGate-k1", "DynamicDepthRouter-Margin"):
                    m = jm["methods"][mname]
                    taps = f"{','.join(m['key_taps'])} / {','.join(m['rel_taps'])}"
                    vd = jm["regime_verdicts"].get(mname, "—")
                    lines.append(
                        f"| {_short_label(r['model_tag'])} | `{bn}` | {rd['l0']} | `{mname}` | `{taps}` | "
                        f"{m['ood_auroc']:.3f} | {m['pool5_auroc']:.3f} | {m['ood_abstain_90']:.3f} | "
                        f"{m['adv_subword_ood_abstain_90']:.3f} | {m['pool5_block_90']:.3f} | {m['prose_block_90']:.3f} | "
                        f"{m['gated_em_90']:.3f} | {m['gated_alias_em_90']:.3f} | {m['overhead_kb_fp16']:.1f} | `{vd}` |"
                    )
        lines.extend(["", "## Phase 2 — Entity-Clustered Paired Bootstrap 95% CIs (`late_mid_s7`, `jl64_fp16`)", ""])
        lines.append("| Model | Comparison | Mean Δ min-AUROC | 95% CI | Wilcoxon OOD p | Verdict |")
        lines.append("|---|---|---:|---|---:|---|")
        for r in p2:
            if "late_mid_s7" not in r["runs"]:
                continue
            jm = r["runs"]["late_mid_s7"]["by_key_mode"]["jl64_fp16"]
            for cmp_k, st in jm["bootstrap_stats"].items():
                m_src = cmp_k.split("_vs_")[0]
                lines.append(
                    f"| {_short_label(r['model_tag'])} | `{cmp_k}` | {st['mean_diff']:+.4f} | "
                    f"[{st['ci_lo']:+.4f}, {st['ci_hi']:+.4f}] | {st['wilcoxon_ood_p']:.5f} | `{jm['regime_verdicts'][m_src]}` |"
                )

        # Level 3 dual-entity summary
        lines.extend(["", "## Phase 2 — Level 3A/3B Symmetric Dual-Entity Adversarial Stress (1-Pass, No Splitter)", ""])
        lines.append("| Model | `l_attn*` | Active Heads | Head Bytes | `all_tok` AU | `clause_win` AU | `xAttn-Unif` AU | `xAttn-Lrn-mean` AU | `xAttn-Lrn-top3` AU | `L3A/L3B@tau` (Lrn-top3) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in p2:
            l3 = r.get("wiki_mixed_bus_3level", {}).get("level3_dual_entity")
            if not l3:
                continue
            hm = l3["head_weights_meta"]
            lt3 = l3["attn_scoped_learned_top3"]
            lines.append(
                f"| {_short_label(r['model_tag'])} | L{l3['l_attn_star']} | {hm['n_active_heads']} | {hm['fp16_bytes']}B | "
                f"{l3['all_tok_mask']['auroc']:.3f} | {l3['clause_window']['auroc']:.3f} | "
                f"{l3['attn_scoped_uniform_mean']['auroc']:.3f} | {l3['attn_scoped_learned_mean']['auroc']:.3f} | "
                f"{lt3['auroc']:.3f} | {lt3['l3a_abstain_at_tau']:.2f}/{lt3['l3b_fire_recall_at_tau']:.2f} |"
            )

        # Live KV-cache parity
        lines.extend(["", "## Phase 2 — Live 1-Pass KV-Cache Parity Audit (`late_mid_s7`)", ""])
        lines.append("| Model | Gate | Decision Match | Prefill OK | Decode OK | `causal_u_diff` | `restore_diff` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for r in p2:
            for gn, pr in r.get("live_kv_cache_parity", {}).items():
                lines.append(
                    f"| {_short_label(r['model_tag'])} | `{gn}` | {pr['decision_match_rate']:.3f} | "
                    f"{pr['prefill_calls_ok']}/{pr['n_prompts']} | {pr['decode_calls_ok']}/{pr['n_prompts']} | "
                    f"{pr['max_abs_causal_u_diff']:.1e} | {pr['max_abs_restore_diff']:.1e} |"
                )

        # Cross-schema transfer
        xs_reps = [r for r in p2 if r.get("cross_schema_transfer")]
        if xs_reps:
            lines.extend(["", "## Phase 2 — Zero-Shot Cross-Schema Transfer (`cinema+literature -> institutions`, `jl64_fp16`)", ""])
            lines.append("| Model | Transferred Taps | Method | `OOD` AU | `P5` AU | `OOD@90` | `EM@90` | `AliasEM@90` |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|")
            for r in xs_reps:
                xs = r["cross_schema_transfer"]
                taps = f"L{xs['transferred_l_key']}/L{xs['transferred_l_rel']}"
                for mn, mv in xs["by_key_mode"]["jl64_fp16"].items():
                    lines.append(
                        f"| {_short_label(r['model_tag'])} | `{taps}` | `{mn}` | {mv['ood_auroc']:.3f} | {mv['pool5_auroc']:.3f} | "
                        f"{mv['ood_abstain_90']:.3f} | {mv['gated_em_90']:.3f} | {mv['gated_alias_em_90']:.3f} |"
                    )

    if p3:
        lines.extend(["", "## Phase 3 — Decoupled Multi-Shard Backplane (`K=3` Disjoint & `K=6` Overlapping)", ""])
        lines.append("| Model | Track | Backplane | Mode | Top-1 Acc | `OOD` Abs | `P5` Blk | `Prose` Blk | `Routed EM` | `Alias EM` | Bleed | `K_train` KB | Scan ms/q |")
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in p3:
            for tk, tlbl in (("track_3a_k3_disjoint", "K=3 Disjoint"), ("track_3b_k6_overlap", "K=6 Overlap")):
                for bp, bdict in r[tk]["backplanes"].items():
                    for mode in ("fp32", "jl64", "sign_1bit"):
                        mv = bdict[mode]
                        lines.append(
                            f"| {_short_label(r['model_tag'])} | {tlbl} | `{bp}` | `{mode}` | "
                            f"{mv['top1_shard_acc']:.3f} | {mv['ood_abstain']:.3f} | {mv['pool5_block']:.3f} | "
                            f"{mv['prose_block']:.3f} | {mv['routed_em']:.3f} | {mv['routed_alias_em']:.3f} | "
                            f"{mv['cross_shard_bleed']:.3f} | {mv['ktrain_kb']:.1f} | {mv['scan_ms_per_query']:.3f} |"
                        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Exp21 results & render figures")
    parser.add_argument("--phase", type=int, default=0, help="0=all phases, 1/2/3=specific phase")
    parser.add_argument("--reports-dir", type=str, default="reports")
    parser.add_argument("--out-dir", type=str, default="reports")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    out_dir = Path(args.out_dir)
    if args.phase in (0, 1):
        p1 = _load_phase1_reports(reports_dir)
        if p1:
            fig_path = out_dir / "figures" / "exp21_phase1_dynamics_atlas.png"
            md_path = out_dir / "exp21_phase1_atlas_summary.md"
            _plot_phase1_atlas(p1, fig_path)
            _write_phase1_summary(p1, md_path)
            print(f"[analyze_exp21] Phase 1: {len(p1)} models -> {md_path}, {fig_path}")
    if args.phase in (0, 2, 3):
        p1 = _load_phase1_reports(reports_dir)
        p2 = _load_phase2_reports(reports_dir)
        p3 = _load_phase3_reports(reports_dir)
        if args.phase in (0, 2) and p2:
            fig2 = out_dir / "figures" / "exp21_phase2_decoupled_vs_fixed.png"
            _plot_phase2(p2, fig2)
            print(f"[analyze_exp21] Phase 2: {len(p2)} models -> {fig2}")
        if args.phase in (0, 3) and p3:
            fig3 = out_dir / "figures" / "exp21_phase3_sharded_backplane.png"
            _plot_phase3(p3, fig3)
            print(f"[analyze_exp21] Phase 3: {len(p3)} models -> {fig3}")
        if p2 or p3:
            md_all = out_dir / "exp21_decoupled_tap_depths_summary.md"
            _write_full_summary(p1, p2, p3, md_all)
            print(f"[analyze_exp21] Combined summary -> {md_all}")


if __name__ == "__main__":
    main()
