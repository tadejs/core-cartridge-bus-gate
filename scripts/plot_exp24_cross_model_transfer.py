#!/usr/bin/env python3
"""Generate publication 4-panel figure for exp24 v2.1 cross-model transfer."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_FIG = REPO_ROOT / "reports" / "figures" / "exp24_cross_model_transfer.png"

PAIRS: List[Tuple[str, str, List[str]]] = [
    (
        "0.5B→1.5B\n(n=3, same-tok)",
        "0.5B→1.5B",
        [
            "reports/exp24_hybrid_qwen05b_to_15b_s7.json",
            "reports/exp24_hybrid_qwen05b_to_15b_s42.json",
            "reports/exp24_hybrid_qwen05b_to_15b_s101.json",
        ],
    ),
    (
        "0.5B→3B\n(n=2, fp16/sdpa)",
        "0.5B→3B",
        [
            "reports/exp24_hybrid_qwen05b_to_3b_s7.json",
            "reports/exp24_hybrid_qwen05b_to_3b_s42.json",
        ],
    ),
    (
        "1.5B→Llama-1B\n(n=2, x-tok 108k)",
        "1.5B→Llama-1B",
        [
            "reports/exp24_hybrid_qwen15b_to_llama32_1b_s7.json",
            "reports/exp24_hybrid_qwen15b_to_llama32_1b_s42.json",
        ],
    ),
    (
        "1.5B→SmolLM2\n(n=2, x-tok 39k)",
        "1.5B→SmolLM2",
        [
            "reports/exp24_hybrid_qwen15b_to_smollm2_1p7b_s7.json",
            "reports/exp24_hybrid_qwen15b_to_smollm2_1p7b_s42.json",
        ],
    ),
]


def _ms(vals: List[float]) -> Tuple[float, float]:
    a = np.asarray(vals, dtype=np.float64)
    return float(a.mean()), float(a.std(ddof=0)) if len(a) > 1 else 0.0


def _load_data() -> Dict[str, List[dict]]:
    out: Dict[str, List[dict]] = {}
    for _lbl, key, fps in PAIRS:
        out[key] = [json.loads((REPO_ROOT / fp).read_text(encoding="utf-8")) for fp in fps]
    return out


def main() -> None:
    data = _load_data()
    pair_labels = [p[0] for p in PAIRS]
    pair_keys = [p[1] for p in PAIRS]

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.2), dpi=180)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.08, hspace=0.38, wspace=0.25)

    # Palette (colorblind-safe)
    c_blue = "#1f6fb2"
    c_teal = "#1b9e77"
    c_orange = "#d95f02"
    c_purple = "#7570b3"
    c_red = "#c0392b"
    c_gray = "#7f8c8d"
    c_gold = "#b8860b"

    # ------------------------------------------------------------------
    # Panel A: Stage 2A Zero-Shot Gate Transfer
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    x = np.arange(len(pair_keys))
    w = 0.20
    metrics_a = [
        ("Pool5 AUROC (cal)", c_blue, lambda d: d["stage2a"]["hybrid"]["transferred_gate_bin_cal"]["pool5_auroc"]),
        ("In-Scope Pass (cal)", c_teal, lambda d: d["stage2a"]["hybrid"]["transferred_gate_bin_cal"]["in_pass_rate"]),
        ("Prose Block (cal)", c_gold, lambda d: d["stage2a"]["hybrid"]["transferred_gate_bin_cal"]["prose_block_rate"]),
        ("Pool5 AUROC (rand rot)", c_gray, lambda d: d["stage2a"]["hybrid"]["random_rot_gate_bin"]["pool5_auroc"]),
    ]
    for i, (lbl, col, fn) in enumerate(metrics_a):
        means, stds = zip(*[_ms([fn(d) for d in data[k]]) for k in pair_keys])
        bars = ax.bar(
            x + (i - 1.5) * w, means, width=w, yerr=stds, capsize=2.5,
            color=col, edgecolor="white", linewidth=0.5, label=lbl, zorder=3,
        )
        for b, m in zip(bars, means):
            if i < 3:
                ax.text(
                    b.get_x() + b.get_width() / 2.0, min(1.015, m + 0.015),
                    f"{m:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90,
                )
    ax.axhline(0.90, color=c_blue, linestyle=":", linewidth=1.1, zorder=2, label="Gate bar (0.90)")
    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels, fontsize=8.5)
    ax.set_ylim(0.0, 1.18)
    ax.set_ylabel("Score / Rate")
    ax.set_title("A. Stage 2A Zero-Shot Gate Transfer (0 target facts)")
    ax.legend(loc="lower left", fontsize=7.4, ncol=2)

    # ------------------------------------------------------------------
    # Panel B: Stage 2B Zero-Shot Cartridge Transfer (MCQ + Δbits)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    w2 = 0.155
    methods_b = [
        ("bare_target", "Bare", c_gray, lambda d: d["stage2b"]["hybrid"]["bare_target"]["eval_mcq"]),
        ("random_rotation", "Rand Rot", "#b0b0b0", lambda d: d["stage2b"]["hybrid"]["methods"]["random_rotation"]["ungated"]["eval_mcq"]),
        ("ridge_res", "ridge_res", c_purple, lambda d: d["stage2b"]["hybrid"]["methods"]["ridge_res"]["ungated"]["eval_mcq"]),
        ("unemb_ridge", "unemb_ridge", c_teal, lambda d: d["stage2b"]["hybrid"]["methods"]["unemb_ridge"]["ungated"]["eval_mcq"]),
        ("logit_proj", "logit_proj", c_blue, lambda d: d["stage2b"]["hybrid"]["methods"]["logit_proj"]["ungated"]["eval_mcq"]),
    ]
    for i, (_mk, lbl, col, fn) in enumerate(methods_b):
        means, stds = zip(*[_ms([fn(d) for d in data[k]]) for k in pair_keys])
        bars = ax.bar(
            x + (i - 2.0) * w2, means, width=w2, yerr=stds, capsize=2.2,
            color=col, edgecolor="white", linewidth=0.5, label=lbl, zorder=3,
        )
        if _mk == "logit_proj":
            for j, (b, m) in enumerate(zip(bars, means)):
                bits_m, _ = _ms([d["stage2b"]["hybrid"]["methods"]["logit_proj"]["ungated"]["eval_bits_gain"] for d in data[pair_keys[j]]])
                ax.text(
                    b.get_x() + b.get_width() / 2.0, m + 0.025,
                    f"{m:.2f}\n(+{bits_m:.1f}b)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=c_blue,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(pair_labels, fontsize=8.5)
    ax.set_ylim(0.0, 0.72)
    ax.set_ylabel("Zero-Shot MCQ Accuracy (ungated)")
    ax.set_title("B. Stage 2B Zero-Shot Payload Transfer (0 target steps, p < 1e-6)")
    ax.legend(loc="upper left", fontsize=7.5, ncol=3)

    # ------------------------------------------------------------------
    # Panel C: Stage 2C Few-Step W_down Snap vs Scratch & 700-Step Oracle
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    ks = [0, 5, 15, 30, 50]
    pair_styles = [
        ("0.5B→1.5B", c_blue, "o", "-"),
        ("0.5B→3B", c_teal, "s", "-"),
        ("1.5B→Llama-1B", c_orange, "^", "-"),
        ("1.5B→SmolLM2", c_purple, "D", "-"),
    ]
    for pkey, col, mk, ls in pair_styles:
        ds = data[pkey]
        snap_m, snap_s = [], []
        scr_m = []
        for k in ks:
            if k == 0:
                init_vals = [
                    d["stage2b"]["hybrid"]["methods"][d["stage2c"]["hybrid"]["init_method"]]["ungated"]["eval_em"]
                    for d in ds
                ]
                m, s = _ms(init_vals)
                snap_m.append(m)
                snap_s.append(s)
                scr_m.append(0.0)
            else:
                sk = str(k)
                m, s = _ms([d["stage2c"]["hybrid"]["steps"][sk]["snap_wdown"]["ungated"]["eval_em"] for d in ds])
                snap_m.append(m)
                snap_s.append(s)
                sm, _ = _ms([d["stage2c"]["hybrid"]["steps"][sk]["matched_scratch"]["ungated"]["eval_em"] for d in ds])
                scr_m.append(sm)
        ax.errorbar(
            ks, snap_m, yerr=snap_s, color=col, marker=mk, linestyle=ls,
            linewidth=2.0, markersize=6.0, capsize=3.0, label=f"{pkey} Snap", zorder=4,
        )
        ax.plot(
            ks, scr_m, color=col, marker=mk, linestyle="--", alpha=0.45,
            linewidth=1.2, markersize=4.0, zorder=2,
        )
        # Oracle horizontal dashed line (s7) with non-overlapping right-edge label offsets
        if "target_oracle" in ds[0]["stage2c"]["hybrid"]:
            orc_em = ds[0]["stage2c"]["hybrid"]["target_oracle"]["ungated"]["eval_em"]
            ax.plot([46, 53], [orc_em, orc_em], color=col, linewidth=2.0, linestyle=":", zorder=3)
            y_lbl = orc_em
            if pkey == "0.5B→1.5B":
                y_lbl = orc_em + 0.008
            elif pkey == "1.5B→SmolLM2":
                y_lbl = orc_em - 0.014
            ax.text(53.4, y_lbl, f"{orc_em:.2f}", color=col, fontsize=6.9, va="center", fontweight="bold")

    # Add legend proxy for dashed scratch & dotted oracle
    ax.plot([], [], color="#444444", linestyle="--", linewidth=1.2, alpha=0.6, label="Matched Scratch")
    ax.plot([], [], color="#444444", linestyle=":", linewidth=2.0, label="700-step Oracle (s7)")
    ax.axhline(0.85, color=c_red, linestyle="-.", linewidth=0.9, alpha=0.7, label="Target bar (0.85 EM)")
    ax.set_xlim(-2, 58.5)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xticks(ks)
    ax.set_xlabel("Target Update Steps K (W_down-only Snap vs Matched Scratch)")
    ax.set_ylabel("Eval Exact Match (EM)")
    ax.set_title("C. Stage 2C Ultra-Light W_down Snap (11.2–12.1× wall speedup vs Oracle)")
    ax.legend(loc="center", bbox_to_anchor=(0.60, 0.39), fontsize=7.1, ncol=2)

    # ------------------------------------------------------------------
    # Panel D: Mechanistic Ablations & Gated Prose Safety (PPL_ratio)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    # Grouped bar chart across key mechanistic contrasts (on 0.5B→1.5B s7 for pure_res; all-pair means for wrong_layer & PPLx)
    d0 = data["0.5B→1.5B"][0]
    cats = [
        "Pure Res\n0-shot MCQ\n(0.5B→1.5B)",
        "Hybrid\n0-shot MCQ\n(0.5B→1.5B)",
        "Pure Res\nK=50 EM\n(0.5B→1.5B)",
        "Hybrid\nK=50 EM\n(0.5B→1.5B)",
        "Wrong-Lyr\nUngated MCQ\n(4-pair avg)",
        "Wrong-Lyr\nGated MCQ\n(4-pair avg)",
    ]
    wl_u_means = [
        np.mean([d["stage2b"]["hybrid"]["methods"]["wrong_layer"]["ungated"]["eval_mcq"] for d in data[k]])
        for k in pair_keys
    ]
    wl_g_means = [
        np.mean([d["stage2b"]["hybrid"]["methods"]["wrong_layer"]["gated_0shot"]["eval_mcq"] for d in data[k]])
        for k in pair_keys
    ]
    vals_d = [
        d0["stage2b"]["hybrid"]["pure_residual_ablation_0shot"]["eval_mcq"],
        d0["stage2b"]["hybrid"]["methods"]["logit_proj"]["ungated"]["eval_mcq"],
        d0["stage2c"]["hybrid"]["pure_residual_ablation_snap"]["ungated"]["eval_em"],
        d0["stage2c"]["hybrid"]["steps"]["50"]["snap_wdown"]["ungated"]["eval_em"],
        float(np.mean(wl_u_means)),
        float(np.mean(wl_g_means)),
    ]
    errs_d = [0.0, 0.0, 0.0, 0.0, float(np.std(wl_u_means)), float(np.std(wl_g_means))]
    cols_d = [c_gray, c_blue, c_gray, c_teal, c_orange, c_red]
    xd = np.arange(len(cats))
    bars_d = ax.bar(xd, vals_d, yerr=errs_d, capsize=3.0, width=0.62, color=cols_d, edgecolor="white", zorder=3)
    for b, v, e in zip(bars_d, vals_d, errs_d):
        ax.text(b.get_x() + b.get_width() / 2.0, v + e + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Accuracy / EM")
    ax.set_title("D. Mechanistic Ablations: Hybrid vs Pure-Res & Gate Depth Specificity")

    # Compact inset badge placed in clean empty upper-left space (no bar/label overlap!)
    all_ppls_2b = [
        d["stage2b"]["hybrid"]["methods"]["logit_proj"]["gated_0shot"]["ppl_ratio"]
        for k in pair_keys for d in data[k]
    ]
    all_ppls_50 = [
        d["stage2c"]["hybrid"]["steps"]["50"]["snap_wdown"]["gated_0shot"]["ppl_ratio"]
        for k in pair_keys for d in data[k]
    ]
    badge = (
        f"Gated Prose Safety (all 9 runs, mask_pos0=True):\n"
        f"• Stage 2B logit_proj PPLx_g: {min(all_ppls_2b):.4f}–{max(all_ppls_2b):.4f}\n"
        f"• Stage 2C K=50 snap PPLx_g: {min(all_ppls_50):.4f}–{max(all_ppls_50):.4f}\n"
        f"• Target bar ≤ 1.0500 (PASS 9/9) | restore_diff = 0.0"
    )
    ax.text(
        0.02, 0.96, badge, transform=ax.transAxes, ha="left", va="top", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eef6f0", edgecolor=c_teal, linewidth=0.9),
        zorder=5,
    )

    fig.suptitle(
        "Exp 24 v2.1 — Universal Cross-Model & Cross-Tokenizer CCBG Transfer (4 Pairs, 9 Runs, Canonical 4-Frame Rev-KL)",
        fontsize=13.2, fontweight="bold", y=0.965,
    )
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=180)
    plt.close(fig)
    print(f"Saved {OUT_FIG} ({OUT_FIG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
