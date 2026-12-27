#!/usr/bin/env python3
"""Generate all publication-grade 300-DPI figures for the CCBG paper directly from paper_metrics_snapshot.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "paper_metrics_snapshot.json"
FIG_DIR = ROOT / "figures"

# Colorblind-safe Okabe-Ito + muted academic palette
C_NAVY = "#1B4F72"      # CCBG primary
C_BLUE = "#0072B2"      # Secondary blue
C_SKY = "#56B4E9"       # Light blue (L3 / Part 2)
C_TEAL = "#009E73"      # Verified / positive / Gate
C_AMBER = "#E69F00"     # Steel-man L2 / warning
C_VERM = "#D55E00"      # Failure / L1 / collapse
C_PURPLE = "#7D3C98"    # Bus / accent
C_GRAY = "#6E7781"      # Baseline / neutral


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 7.8,
        "axes.titlesize": 8.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 6.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.7,
        "grid.color": "#CFD8DC",
        "grid.linewidth": 0.5,
        "grid.alpha": 0.55,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
    })


def clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", zorder=0)
    ax.set_axisbelow(True)


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#F8F9FA",
    ec: str = "#333333",
    lw: float = 1.0,
    ls: str = "-",
    fontsize: float = 7.0,
    weight: str = "normal",
    text_color: str = "#111111",
    rounding: float = 0.014,
    zorder: int = 3,
) -> None:
    # pad=0 ensures exact bounding box (x, y, w, h) with zero outward expansion!
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if text:
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=weight,
            color=text_color,
            zorder=zorder + 1,
            linespacing=1.18,
        )


def draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#333333",
    lw: float = 1.1,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 5,
) -> None:
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=4.0,head_width=2.3",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(6.85, 3.05))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ---------------- TOP ROW: Standard Monolithic Transformer ----------------
    ax.text(
        0.008, 0.982,
        "(a) Monolithic Transformer (Entangled Parametric Trivia & Reasoning)",
        fontsize=7.9, fontweight="bold", color="#374151", va="top",
    )
    y_top, h_top = 0.775, 0.148
    draw_box(ax, 0.008, y_top, 0.090, h_top, "Query x", fc="#F3F4F6", ec=C_GRAY, fontsize=7.0, weight="bold")
    draw_box(ax, 0.122, y_top, 0.172, h_top, "Early Layers\n(Syntax & Norms)", fc="#F3F4F6", ec=C_GRAY, fontsize=6.75)
    draw_box(
        ax, 0.318, y_top, 0.242, h_top,
        "Mid Layers (Attn + MLP)\nTrivia & Routing Fused",
        fc="#FDECEC", ec=C_VERM, lw=1.0, fontsize=6.75, text_color="#7F1D1D",
    )
    draw_box(
        ax, 0.584, y_top, 0.186, h_top,
        "Late Layers\nStatic Trivia Readout",
        fc="#FDECEC", ec=C_VERM, lw=1.0, fontsize=6.75, text_color="#7F1D1D",
    )
    draw_box(
        ax, 0.794, y_top, 0.198, h_top,
        "Output Tokens\nUnrevocable /\nOOD Guess",
        fc="#FFF5F5", ec=C_VERM, lw=1.0, fontsize=6.1, weight="bold", text_color="#991B1B",
    )
    for x1, x2 in [(0.099, 0.120), (0.295, 0.316), (0.561, 0.582), (0.771, 0.792)]:
        draw_arrow(ax, (x1, y_top + h_top / 2), (x2, y_top + h_top / 2), color=C_GRAY, lw=1.05)

    # Subtle divider
    ax.plot([0.008, 0.992], [0.742, 0.742], color="#D1D5DB", lw=0.7, ls=":")

    # ---------------- BOTTOM ROW: CCBG Architecture ----------------
    ax.text(
        0.008, 0.722,
        "(b) Core\u2013Cartridge\u2013Bus\u2013Gate (CCBG): Reversible, Provenance-Gated Parametric Memory",
        fontsize=7.8, fontweight="bold", color=C_NAVY, va="top",
    )

    # Fast off-schema bypass line cleanly below title and above Core box
    ax.plot([0.172, 0.172, 0.768, 0.768], [0.482, 0.612, 0.612, 0.485], color=C_TEAL, lw=0.9, ls=":", zorder=4)
    draw_arrow(ax, (0.768, 0.505), (0.768, 0.484), color=C_TEAL, lw=0.95)
    ax.text(
        0.470, 0.620,
        "Off-schema bypass (g_rel \u2248 0): silences patch (\u03b3 = 0) & skips Stage 2 Egress (0 extra pass)",
        ha="center", va="bottom", fontsize=6.15, color="#065F46", fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none"), zorder=5,
    )

    # Main CCBG row geometry
    y_mid, h_mid = 0.282, 0.198

    # Query x
    draw_box(
        ax, 0.008, y_mid + 0.024, 0.080, h_mid - 0.048,
        "Query x",
        fc="#EFF6FF", ec=C_NAVY, lw=1.1, fontsize=6.7, weight="bold", text_color=C_NAVY,
    )

    # Stage 1 Ingress Gate
    draw_box(
        ax, 0.108, y_mid, 0.128, h_mid,
        "Ingress Gate\ng_rel(x)\n3.5\u201316 KB\n(entity-free)",
        fc="#E8F8F5", ec=C_TEAL, lw=1.15, fontsize=6.1, weight="bold", text_color="#065F46",
    )

    # Frozen Core outer container
    draw_box(
        ax, 0.252, 0.195, 0.430, 0.376,
        "",
        fc="#F4F8FB", ec=C_NAVY, lw=1.2, ls="--", rounding=0.018, zorder=2,
    )
    ax.text(
        0.467, 0.556,
        "Frozen Reasoning Core (0% Self-Attn Modified)",
        ha="center", va="top", fontsize=6.0, fontweight="bold", color=C_NAVY, zorder=5,
    )

    # Core internal blocks
    y_core, h_core = 0.320, 0.172
    draw_box(ax, 0.264, y_core, 0.072, h_core, "Early\nFrozen", fc="#FFFFFF", ec=C_NAVY, lw=0.85, fontsize=5.95)
    draw_box(
        ax, 0.352, y_core, 0.232, h_core,
        "Mid MLP (\u2113/L \u2248 0.17\u20130.35)\nW_down x + \u03b3\u00b7g_rel\u00b7B(Ax)\n(100% Self-Attn Frozen)",
        fc="#EBF5FB", ec=C_BLUE, lw=1.1, fontsize=5.55, weight="bold", text_color=C_NAVY,
    )
    draw_box(ax, 0.600, y_core, 0.070, h_core, "Late\nFrozen", fc="#FFFFFF", ec=C_NAVY, lw=0.85, fontsize=5.95)

    # Cartridge K badge inside Core below Mid MLP Band
    draw_box(
        ax, 0.352, 0.212, 0.232, 0.074,
        "Cartridge K (0.56\u20132.81 MB)",
        fc="#FEF9E7", ec=C_AMBER, lw=1.05, fontsize=5.75, weight="bold", text_color="#7D5A00", rounding=0.01,
    )
    draw_arrow(ax, (0.468, 0.288), (0.468, 0.318), color=C_AMBER, lw=1.1)

    # Stage 2 Egress Gate
    draw_box(
        ax, 0.698, y_mid, 0.140, h_mid,
        "Egress Gate\nq_DB \u00d7 c_DB\nBare (\u03b3=0) vs.\nMounted (\u03b3=1)",
        fc="#E8F8F5", ec=C_TEAL, lw=1.15, fontsize=5.85, weight="bold", text_color="#065F46",
    )

    # Two outputs on right
    draw_box(
        ax, 0.862, 0.402, 0.130, 0.105,
        "Verified Fact\n/ Pure Logic",
        fc="#E8F8F5", ec=C_TEAL, lw=1.05, fontsize=5.85, weight="bold", text_color="#065F46",
    )
    draw_box(
        ax, 0.862, 0.255, 0.130, 0.105,
        '"I don\'t know"\nScoped Abstain',
        fc="#FEF2F2", ec=C_VERM, lw=1.05, fontsize=5.65, weight="bold", text_color="#991B1B",
    )

    # Forward arrows along CCBG pipeline
    draw_arrow(ax, (0.089, y_mid + h_mid / 2), (0.107, y_mid + h_mid / 2), color=C_NAVY, lw=1.1)
    draw_arrow(ax, (0.237, y_mid + h_mid / 2), (0.262, y_core + h_core / 2), color=C_TEAL, lw=1.1)
    draw_arrow(ax, (0.337, y_core + h_core / 2), (0.351, y_core + h_core / 2), color=C_NAVY, lw=0.95)
    draw_arrow(ax, (0.585, y_core + h_core / 2), (0.599, y_core + h_core / 2), color=C_NAVY, lw=0.95)
    draw_arrow(ax, (0.671, y_core + h_core / 2), (0.697, y_mid + h_mid / 2), color=C_NAVY, lw=1.1)
    draw_arrow(ax, (0.839, 0.422), (0.860, 0.452), color=C_TEAL, lw=1.05)
    draw_arrow(ax, (0.839, 0.342), (0.860, 0.308), color=C_VERM, lw=1.05)

    # ---------------- EXPLICIT 2-PASS TOKEN BUS LOOP ----------------
    y_bus = 0.080
    ax.plot([0.768, 0.768], [0.281, y_bus], color=C_PURPLE, lw=1.3, zorder=4)
    ax.plot([0.768, 0.048], [y_bus, y_bus], color=C_PURPLE, lw=1.3, zorder=4)
    draw_arrow(ax, (0.048, y_bus), (0.048, y_mid + 0.022), color=C_PURPLE, lw=1.3)

    draw_box(
        ax, 0.068, 0.018, 0.680, 0.122,
        "2-Pass Token Bus: Inject verified Pass-1 atom v\u0302 into [x_rule; v\u0302]\n"
        "and set \u03b3 \u2190 0 on Pass 2 (pure Frozen Core deduction, zero patch interference)",
        fc="#F5EEF8", ec=C_PURPLE, lw=1.1, fontsize=5.55, weight="bold", text_color="#4A235A", rounding=0.014, zorder=5,
    )

    fig.savefig(FIG_DIR / "fig1_architecture.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig2_lora_vs_ccbg(data: dict) -> None:
    models = [
        ("qwen25_05b", "Qwen2.5-0.5B"),
        ("llama32_1b", "Llama-3.2-1B"),
        ("smollm2_1p7b", "SmolLM2-1.7B"),
    ]
    arms = [
        ("lora_sft_standard", "L1 Standard LoRA", C_VERM),
        ("lora_sft_plus_msp", "L3 LoRA + MSP (\u03c4=0.99)", C_SKY),
        ("lora_kb_hardened_sft", "L2 Refusal-SFT LoRA (Steel-Man)", C_AMBER),
        ("ccb_verified_exp07_v2", "CCBG (exp07_v2, Ours)", C_NAVY),
    ]

    ood = np.zeros((len(arms), len(models)))
    flip = np.zeros((len(arms), len(models)))
    ppl = np.zeros((len(arms), len(models)))

    for j, (mkey, _) in enumerate(models):
        e11 = data["exp11"][mkey]
        e07 = data["exp07_v2"][mkey]
        l2_flip = e11["partial_db_toggle_lora_l2"]["approx_bidir_flip"]
        ccbg_flip = e07["partial_db_toggle"]["bidirectional_epistemic_flip_rate"]
        for i, (akey, _, _) in enumerate(arms):
            if akey == "ccb_verified_exp07_v2":
                ood[i, j] = e07["six_pool_full_gate"]["OOD_SYNTH_abstain_rate"]
                ppl[i, j] = e07["transplant_B"]["ppl_ratio_A"]
                flip[i, j] = ccbg_flip
            else:
                res = e11["results"][akey]
                ood[i, j] = res["OOD_SYNTH_abstain_rate"]
                ppl[i, j] = res["L_ppl_ratio"]
                flip[i, j] = l2_flip if akey == "lora_kb_hardened_sft" else 0.0

    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.22))
    x = np.arange(len(models))
    w = 0.19
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    # Panel (a): OOD_SYNTH Abstention
    ax = axes[0]
    clean_ax(ax)
    for i, (_, label, col) in enumerate(arms):
        bars = ax.bar(x + offsets[i], ood[i], width=w, color=col, edgecolor="white", linewidth=0.5, label=label, zorder=3)
        for j, b in enumerate(bars):
            val = ood[i, j]
            if i in (0, 2):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.025, "0.00", ha="center", va="bottom",
                        fontsize=5.9, fontweight="bold", color=C_VERM if i == 0 else "#9A6700", rotation=90)
            elif i == 3:
                ax.text(b.get_x() + b.get_width() / 2, val + 0.02, "1.00", ha="center", va="bottom",
                        fontsize=6.1, fontweight="bold", color=C_NAVY)
    ax.set_title("(a) OOD_SYNTH Abstention (\u2191)")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in models], rotation=11)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Abstention Rate")

    # Panel (b): Dynamic Toggle Flip
    ax = axes[1]
    clean_ax(ax)
    for i, (_, label, col) in enumerate(arms):
        bars = ax.bar(x + offsets[i], flip[i], width=w, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        for j, b in enumerate(bars):
            val = flip[i, j]
            if i == 3:
                ax.text(b.get_x() + b.get_width() / 2, val + 0.02, f"{val:.2f}", ha="center", va="bottom",
                        fontsize=6.1, fontweight="bold", color=C_NAVY)
            elif i == 2:
                ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.2f}", ha="center", va="bottom",
                        fontsize=5.8, fontweight="bold", color="#9A6700", rotation=90)
    ax.set_title("(b) Dynamic Toggle Flip (\u2191)")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in models], rotation=11)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Bidirectional Flip Rate")

    # Panel (c): Prose Perplexity Ratio (log scale)
    ax = axes[2]
    clean_ax(ax)
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.85, zorder=2)
    for i, (_, label, col) in enumerate(arms):
        bars = ax.bar(x + offsets[i], ppl[i], width=w, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        for j, b in enumerate(bars):
            val = ppl[i, j]
            if val > 2.0 and i == 0:
                ax.text(b.get_x() + b.get_width(), val * 1.07, f"{val:.1f}\u00d7", ha="center", va="bottom",
                        fontsize=6.1, fontweight="bold", color=C_VERM)
            elif i == 3:
                ax.text(b.get_x() + b.get_width() / 2 + 0.03, val * 1.09, f"{val:.2f}\u00d7", ha="center", va="bottom",
                        fontsize=5.8, fontweight="bold", color=C_NAVY)
    ax.set_yscale("log")
    ax.set_ylim(0.75, 46.0)
    ax.set_yticks([1, 2, 5, 10, 25])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("(c) Prose Perplexity L_ppl\u00d7 (\u2193)")
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in models], rotation=11)
    ax.set_ylabel("Perplexity Ratio (1.0\u00d7 ideal)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=4, frameon=False, columnspacing=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG_DIR / "fig2_lora_vs_ccbg.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig3_scaling_and_hotswap(data: dict) -> None:
    ordered = [
        ("qwen25_05b", "0.5B\nQwen"),
        ("llama32_1b", "1B\nLlama"),
        ("qwen25_1p5b", "1.5B\nQwen"),
        ("smollm2_1p7b", "1.7B\nSmolLM"),
        ("qwen25_3b", "3B*\nQwen"),
        ("llama31_8b", "8B\nLlama"),
    ]
    eces = [data["exp07_v2"][k]["six_pool_full_gate"]["global_selective_ece"] for k, _ in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.85, 2.30), gridspec_kw={"width_ratios": [1.02, 1.18]})

    # Panel (a): Global Selective ECE across 6 models
    clean_ax(ax1)
    x = np.arange(len(ordered))
    colors = [C_AMBER if k == "qwen25_3b" else C_NAVY for k, _ in ordered]
    bars = ax1.bar(x, eces, width=0.52, color=colors, edgecolor="white", linewidth=0.6, zorder=3)
    for idx, (b, val) in enumerate(zip(bars, eces)):
        if ordered[idx][0] == "qwen25_3b":
            b.set_hatch("///")
        ax1.text(
            b.get_x() + b.get_width() / 2,
            val + 0.004,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color="#8A5A00" if ordered[idx][0] == "qwen25_3b" else C_NAVY,
        )
    idx_80 = [0, 1, 2, 3, 5]
    ax1.plot(idx_80, [eces[i] for i in idx_80], color=C_TEAL, marker="o", markersize=4.0, lw=1.2, ls="--", zorder=4, label="80-step schedule trend (2.9\u00d7 drop)")
    ax1.annotate(
        "*2-ep schedule",
        xy=(4, eces[4] + 0.015),
        xytext=(3.55, 0.138),
        ha="center",
        fontsize=6.1,
        fontweight="bold",
        color="#8A5A00",
        arrowprops=dict(arrowstyle="->", color="#8A5A00", lw=0.75),
    )
    ax1.set_title("(a) Global Selective ECE vs. Scale (\u2193)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in ordered])
    ax1.set_ylim(0, 0.168)
    ax1.set_ylabel("Global Selective ECE (6 Pools)")
    ax1.legend(loc="upper left", frameon=False, fontsize=6.4)

    # Panel (b): 4-Stage Dynamic Partial-DB Hot-Swap
    clean_ax(ax2)
    stages = ["bare_0", "db_part1", "db_part2", "bare_restored"]
    stage_labels = ["1. Bare\n(\u03b3 = 0)", "2. +DB\u2081\n(Cities 0\u20135)", "3. +DB\u2082\n(Cities 6\u201311)", "4. Restored\n(\u03b3 = 0)"]
    keys_80 = ["qwen25_05b", "llama32_1b", "qwen25_1p5b", "smollm2_1p7b", "llama31_8b"]

    p1_mat = np.array([[data["exp07_v2"][k]["partial_db_toggle"]["stages"][s]["part1_answer_rate"] for s in stages] for k in keys_80])
    p2_mat = np.array([[data["exp07_v2"][k]["partial_db_toggle"]["stages"][s]["part2_answer_rate"] for s in stages] for k in keys_80])

    sx = np.arange(len(stages))
    p1_mean, p1_min, p1_max = p1_mat.mean(axis=0), p1_mat.min(axis=0), p1_mat.max(axis=0)
    p2_mean, p2_min, p2_max = p2_mat.mean(axis=0), p2_mat.min(axis=0), p2_mat.max(axis=0)

    ax2.fill_between(sx, p1_min, p1_max, color=C_NAVY, alpha=0.15, zorder=2)
    ax2.fill_between(sx, p2_min, p2_max, color=C_TEAL, alpha=0.15, zorder=2)
    ax2.plot(sx, p1_mean, color=C_NAVY, marker="o", markersize=4.8, lw=1.7, label="Part-1 Queries (mean \u00b1 range)", zorder=4)
    ax2.plot(sx, p2_mean, color=C_TEAL, marker="s", markersize=4.6, lw=1.7, ls="-", label="Part-2 Queries (mean \u00b1 range)", zorder=4)

    ax2.text(1.0, p1_max[1] + 0.03, f"{p1_mean[1]*100:.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_NAVY)
    ax2.text(2.0, p2_max[2] + 0.03, f"{p2_mean[2]*100:.0f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=C_TEAL)
    ax2.annotate(
        "0.0% cross-talk\n(6/6 models)",
        xy=(1.02, 0.01),
        xytext=(1.15, 0.22),
        fontsize=6.1,
        fontweight="bold",
        color="#111111",
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.75),
    )
    ax2.annotate(
        "",
        xy=(1.98, 0.01),
        xytext=(1.76, 0.22),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.75),
    )
    ax2.annotate(
        "0.0% residual\nafter detach",
        xy=(3.0, 0.01),
        xytext=(2.38, 0.44),
        fontsize=6.1,
        fontweight="bold",
        color="#991B1B",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8),
    )

    ax2.set_title("(b) Reversible Partial-DB Hot-Swap")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(stage_labels)
    ax2.set_ylim(-0.05, 1.32)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("Unseen Query Answer Rate")
    ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.1, columnspacing=0.8)

    fig.tight_layout(w_pad=1.3)
    fig.savefig(FIG_DIR / "fig3_scaling_and_hotswap.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_fig4_mechanisms(data: dict) -> None:
    models = [
        ("qwen25_05b", "0.5B"),
        ("llama32_1b", "1B"),
        ("qwen25_1p5b", "1.5B"),
        ("smollm2_1p7b", "1.7B"),
        ("qwen25_3b", "3B"),
        ("llama31_8b", "8B"),
    ]
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.38))

    # Panel (a): exp12 1-pass deep/Q-V vs 2-pass Bus
    ax = axes[0]
    clean_ax(ax)
    best_1p = []
    bus_greedy = []
    for k, _ in models:
        arms = data["exp12"][k]["arms"]
        best_1p.append(max(arms[a]["one_pass_comp_bidir_flip"] for a in ("M0", "M1", "M2", "M3")))
        bus_greedy.append(arms["M0"]["cot_bus_2pass_bidir_flip"])

    w = 0.34
    ax.bar(x - w / 2, best_1p, width=w, color=C_VERM, edgecolor="white", lw=0.5, label="Best 1-Pass (M0\u2013M3)", zorder=3)
    ax.bar(x + w / 2, bus_greedy, width=w, color=C_NAVY, edgecolor="white", lw=0.5, label="2-Pass Bus (M0, 6-way+MCQ)", zorder=3)
    ax.axhline(0.85, color="#991B1B", ls="--", lw=0.9, zorder=4)
    ax.text(0.05, 0.875, "0.85 1-pass bar (0/6 pass)", fontsize=6.0, color="#991B1B", fontweight="bold")
    ax.set_title("(a) exp12: Multi-Hop Flip (\u2191)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models])
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Bidirectional Flip Rate")
    ax.legend(loc="upper left", frameon=False, fontsize=6.0)

    # Panel (b): exp13 1-pass Fast-CAC/CAC vs 2-pass Egress OOD_SYNTH
    ax = axes[1]
    clean_ax(ax)
    ood_1p = []
    ood_2p = []
    for k, _ in models:
        e13 = data["exp13"][k]
        ood_2p.append(e13["firewall_2pass"]["OOD_SYNTH"]["abstain_rate"])
        fast = e13.get("firewall_1pass_fast_no_lens")
        if fast is not None:
            ood_1p.append(fast["OOD_SYNTH"]["abstain_rate"])
        else:
            ood_1p.append(e13["firewall_1pass_cac"]["OOD_SYNTH"]["abstain_rate"])

    bars1 = ax.bar(x - w / 2, ood_1p, width=w, color=C_AMBER, edgecolor="white", lw=0.5, label="1-Pass Fast-CAC / CAC", zorder=3)
    ax.bar(x + w / 2, ood_2p, width=w, color=C_TEAL, edgecolor="white", lw=0.5, label="2-Pass Egress (Default)", zorder=3)
    bars1[3].set_color(C_VERM)
    ax.annotate(
        "SmolLM2 collapse\n0.979 \u2192 0.438",
        xy=(3 - w / 2, ood_1p[3]),
        xytext=(0.75, 0.16),
        fontsize=6.0,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec=C_VERM, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9),
        zorder=6,
    )
    ax.set_title("(b) exp13: OOD Abstention (\u2191)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models])
    ax.set_ylim(0, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("OOD_SYNTH Abstain Rate")
    ax.legend(loc="upper left", frameon=False, fontsize=6.0)

    # Panel (c): exp14 Unstored-Relation Bleed Rate
    ax = axes[2]
    clean_ax(ax)
    pos_rf = [data["exp14"][k]["comparison"]["C_pos_only"]["unstored_rel_first"]["bleed_rate"] for k, _ in models]
    pos_ef = [data["exp14"][k]["comparison"]["C_pos_only"]["unstored_ent_first"]["bleed_rate"] for k, _ in models]
    grel_rf = [data["exp14"][k]["comparison"]["C_pos_only_plus_g_rel_T3.0"]["unstored_rel_first"]["bleed_rate"] for k, _ in models]
    grel_ef = [data["exp14"][k]["comparison"]["C_pos_only_plus_g_rel_T3.0"]["unstored_ent_first"]["bleed_rate"] for k, _ in models]

    w4 = 0.20
    ax.bar(x - 1.5 * w4, pos_rf, width=w4, color=C_VERM, edgecolor="white", lw=0.4, label="No Gate (Rel-First)", zorder=3)
    ax.bar(x - 0.5 * w4, pos_ef, width=w4, color=C_AMBER, edgecolor="white", lw=0.4, label="No Gate (Ent-First)", zorder=3)
    ax.bar(x + 0.5 * w4, grel_rf, width=w4, color=C_NAVY, edgecolor="white", lw=0.4, label="+g_rel (Rel-First)", zorder=3)
    ax.bar(x + 1.5 * w4, grel_ef, width=w4, color=C_TEAL, edgecolor="white", lw=0.4, label="+g_rel (Ent-First: 0%)", zorder=3)

    ax.annotate(
        "+g_rel: 0.0\u20134.2%",
        xy=(3 + 0.5 * w4, grel_rf[3] + 0.01),
        xytext=(2.15, 0.51),
        fontsize=6.0,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.2", fc="#EFF6FF", ec=C_NAVY, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8),
        zorder=6,
    )
    ax.set_title("(c) exp14: Unstored Bleed (\u2193)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models])
    ax.set_ylim(0, 0.92)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_ylabel("Unstored-Relation Bleed")
    ax.legend(loc="upper right", frameon=False, fontsize=5.8)

    fig.tight_layout(w_pad=1.0)
    fig.savefig(FIG_DIR / "fig4_mechanisms.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_figA1_capacity_exp10(data: dict) -> None:
    runs = {r["run_id"]: r for r in data["exp10"]["v2_qwen25_05b"]["runs"]}
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.34))

    # Panel (a): Unseen open recall vs rank r (N=96, HC-256)
    ax = axes[0]
    clean_ax(ax)
    rank_ids = [
        ("r=1", "A1_N96_r1_L5_HC-256_ep24_s7"),
        ("r=2", "A1_N96_r2_L5_HC-256_ep24_s7"),
        ("r=4", "A1_N96_r4_L5_HC-256_ep24_s7"),
        ("r=8", "A1_N96_r8_L5_HC-256_ep24_s7"),
        ("r=16", "A1_N96_r16_L5_HC-256_ep24_s7"),
        ("r=32", "A1_N96_r32_L5_HC-256_ep24_s7"),
        ("r=64", "A1_N96_r64_L5_HC-256_ep24_s7"),
        ("dense", "A1_N96_dense_L5_HC-256_ep24_s7"),
    ]
    rx = np.arange(len(rank_ids))
    rec_all = [runs[rid]["recall"]["unseen_open"] for _, rid in rank_ids]
    rec_rf = [runs[rid]["recall"]["unseen_open_rel_first"] for _, rid in rank_ids]
    rec_ef = [runs[rid]["recall"]["unseen_open_ent_first"] for _, rid in rank_ids]

    ax.axhline(0.95, color=C_GRAY, ls="--", lw=0.8, zorder=2)
    ax.plot(rx, rec_rf, color=C_TEAL, ls=":", marker="^", markersize=3.6, lw=1.1, label="Rel-First")
    ax.plot(rx, rec_ef, color=C_AMBER, ls=":", marker="v", markersize=3.6, lw=1.1, label="Ent-First")
    ax.plot(rx, rec_all, color=C_NAVY, marker="o", markersize=4.6, lw=1.7, label="Combined Unseen", zorder=4)
    ax.scatter([1], [rec_all[1]], color=C_VERM, s=42, zorder=5)
    ax.annotate(
        "r* = 2 knee\n(0.964)",
        xy=(1, rec_all[1]),
        xytext=(2.2, 0.74),
        fontsize=6.2,
        fontweight="bold",
        color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85),
    )
    ax.set_title("(a) Recall vs. Rank (N=96)")
    ax.set_xticks(rx)
    ax.set_xticklabels([lbl for lbl, _ in rank_ids], rotation=28)
    ax.set_ylim(0.50, 1.05)
    ax.set_ylabel("Unseen Open Recall")
    ax.legend(loc="lower right", frameon=False, fontsize=6.0)

    # Panel (b): K_train storage (KB, log scale) vs s_key OOD AUROC
    ax = axes[1]
    clean_ax(ax, grid_axis="both")
    kt16 = runs["A1_N96_r16_L5_HC-256_ep24_s7"]["firewall"]["k_train_compression"]
    kt2 = runs["A1_N96_r2_L5_HC-256_ep24_s7"]["firewall"]["k_train_compression"]

    # Place labels at distinct data coordinates with crisp leader lines for zero overlap
    pts = [
        ("A_proj (r=16)", kt16["adapter_A_proj_fp16"]["kb"], kt16["adapter_A_proj_fp16"]["s_key_auroc_ood"], C_PURPLE, "^", (0.55, 0.87)),
        ("JL-64 (152\u00d7)", kt16["jl_proj_64_fp16"]["kb"], kt16["jl_proj_64_fp16"]["s_key_auroc_ood"], C_NAVY, "*", (3.2, 0.74)),
        ("1-bit sign (32\u00d7)", kt16["sign_1bit"]["kb"], kt16["sign_1bit"]["s_key_auroc_ood"], C_TEAL, "D", (68.0, 0.87)),
        ("dedup_ent", kt16["dedup_ent_fp16"]["kb"], kt16["dedup_ent_fp16"]["s_key_auroc_ood"], C_BLUE, "s", (360.0, 0.75)),
        ("raw_fp16", kt16["raw_fp16"]["kb"], kt16["raw_fp16"]["s_key_auroc_ood"], C_GRAY, "o", (850.0, 0.63)),
        ("A_proj (r=2)", kt2["adapter_A_proj_fp16"]["kb"], kt2["adapter_A_proj_fp16"]["s_key_auroc_ood"], C_VERM, "X", (2.8, 0.48)),
    ]
    for lbl, kb, auc, col, mk, txt_xy in pts:
        sz = 62 if mk == "*" else 36
        ax.scatter([kb], [auc], color=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidths=0.4)
        ax.annotate(
            lbl,
            xy=(kb, auc),
            xytext=txt_xy,
            fontsize=5.8,
            fontweight="bold",
            color=col,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, shrinkA=1, shrinkB=3),
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_xlim(0.38, 16000)
    ax.set_ylim(0.42, 1.07)
    ax.set_title("(b) K_train Footprint vs. AUROC")
    ax.set_xlabel("K_train Storage (KB, log scale)")
    ax.set_ylabel("s_key OOD AUROC")

    # Panel (c): Effective bits/param vs Tan et al. (2026) 2.0-3.4 benchmark band
    ax = axes[2]
    clean_ax(ax)
    bpp_items = [
        ("N=96\nr=16", runs["A1_N96_r16_L5_HC-256_ep24_s7"]["footprint"]["bits_per_weight_param"], C_NAVY),
        ("N=96\nr=2", runs["A1_N96_r2_L5_HC-256_ep24_s7"]["footprint"]["bits_per_weight_param"], C_BLUE),
        ("N=384\nr=2", runs["B2_N384_r2_L5_HC-256_ep24_s7"]["footprint"]["bits_per_weight_param"], C_TEAL),
        ("N=768\nr=1", runs["B2_N768_r1_L5_HC-256_ep24_s7"]["footprint"]["bits_per_weight_param"], C_AMBER),
    ]
    bx = np.arange(len(bpp_items))
    bvals = [v for _, v, _ in bpp_items]
    bcols = [c for _, _, c in bpp_items]
    bars = ax.bar(bx, bvals, width=0.50, color=bcols, edgecolor="white", lw=0.5, zorder=3)
    for b, val in zip(bars, bvals):
        ax.text(b.get_x() + b.get_width() / 2, val * 1.18, f"{val:.4f}" if val < 0.01 else f"{val:.3f}",
                ha="center", va="bottom", fontsize=5.9, fontweight="bold", color="#222222")

    ax.axhspan(2.0, 3.4, color=C_VERM, alpha=0.18, zorder=2)
    ax.axhline(2.0, color=C_VERM, ls="--", lw=0.8, zorder=3)
    ax.text(1.5, 4.3, "Tan et al. (2026) LoRA Ceiling\n(2.0\u20133.4 bits/param, unguarded)",
            ha="center", va="bottom", fontsize=5.8, fontweight="bold", color="#991B1B")
    ax.text(1.5, 0.34, "Fluency & KL headroom\n(ppl\u00d7 \u2248 1.00)",
            ha="center", va="center", fontsize=5.9, color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.18", fc="#F4F8FB", ec=C_NAVY, lw=0.5))

    ax.set_yscale("log")
    ax.set_ylim(8e-4, 16.0)
    ax.set_xticks(bx)
    ax.set_xticklabels([lbl for lbl, _, _ in bpp_items])
    ax.set_title("(c) Density vs. LoRA Ceiling")
    ax.set_ylabel("Recalled Bits / Param (log)")

    fig.tight_layout(w_pad=1.15)
    fig.savefig(FIG_DIR / "figA1_capacity_exp10.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def make_figA2_fault_atlas(data: dict) -> None:
    models = [
        ("qwen25_05b", "Qwen2.5-0.5B"),
        ("llama32_1b", "Llama-3.2-1B"),
        ("smollm2_1p7b", "SmolLM2-1.7B"),
        ("llama31_8b", "Llama-3.1-8B"),
    ]
    gain_iou = [data["exp06_v2"][k]["test_A3"]["spatial_mean_iou_gain"] for k, _ in models]
    drift_iou = [data["exp06_v2"][k]["test_A3"]["spatial_mean_iou_res_drift"] for k, _ in models]
    mod_acc = [data["exp06_v2"][k]["test_A3"]["spatial_module_acc"] for k, _ in models]
    ddi_top1 = [data["exp06_v2"][k]["test_A1_primary"]["ddi_fine9"]["ddi_top1"] for k, _ in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.55, 2.25))
    x = np.arange(len(models))
    w = 0.34

    # Panel (a): Gain-Drop IoU vs Residual-Stream Drift IoU
    clean_ax(ax1)
    b1 = ax1.bar(x - w / 2, gain_iou, width=w, color=C_NAVY, edgecolor="white", lw=0.5, label="Consumer Gain-Drop IoU", zorder=3)
    b2 = ax1.bar(x + w / 2, drift_iou, width=w, color=C_VERM, edgecolor="white", lw=0.5, label="Residual-Stream Drift IoU", zorder=3)
    for b, v in zip(b1, gain_iou):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_NAVY)
    for b, v in zip(b2, drift_iou):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0, color=C_VERM)
    ax1.set_title("(a) Blind Spatial Fault Localization IoU (\u2191)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in models], rotation=10)
    ax1.set_ylim(0, 1.32)
    ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.set_ylabel("Spatial Layer-Band IoU (24 Faults)")
    ax1.legend(loc="upper right", frameon=False, fontsize=6.2)

    # Panel (b): Module Classification Acc & Fine-9 ddi_top1
    clean_ax(ax2)
    b3 = ax2.bar(x - w / 2, mod_acc, width=w, color=C_TEAL, edgecolor="white", lw=0.5, label="Attn vs. MLP Module Acc", zorder=3)
    b4 = ax2.bar(x + w / 2, ddi_top1, width=w, color=C_GRAY, edgecolor="white", lw=0.5, label="Fine-9 Sparse-Book ddi_top1", zorder=3)
    for b, v in zip(b3, mod_acc):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#065F46")
    for b, v in zip(b4, ddi_top1):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, color="#444444")
    ax2.set_title("(b) Fault Module Acc vs. Fine-9 DDI")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in models], rotation=10)
    ax2.set_ylim(0, 1.32)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("Accuracy / Top-1 DDI")
    ax2.legend(loc="upper right", frameon=False, fontsize=6.2)

    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG_DIR / "figA2_fault_atlas.png", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    make_fig1_architecture()
    make_fig2_lora_vs_ccbg(data)
    make_fig3_scaling_and_hotswap(data)
    make_fig4_mechanisms(data)
    make_figA1_capacity_exp10(data)
    make_figA2_fault_atlas(data)
    print("Regenerated all 6 figures cleanly in", FIG_DIR)


if __name__ == "__main__":
    main()
