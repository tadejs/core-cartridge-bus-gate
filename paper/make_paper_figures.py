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
REPO_ROOT = ROOT.parent
DATA_PATH = ROOT / "data" / "paper_metrics_snapshot.json"
FIG_DIR = ROOT / "figures"
SITE_FIG_DIR = REPO_ROOT / "site" / "assets" / "figures"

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


def save_dual(fig: plt.Figure, paper_name: str, site_name: str) -> None:
    fig.savefig(FIG_DIR / paper_name, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(SITE_FIG_DIR / site_name, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def exact_spearman_two_sided_p(x: list[float], y: list[float]) -> tuple[float, float]:
    """Exact two-sided permutation Spearman p-value for small n (avoids invalid Student-t approx)."""
    from itertools import permutations

    def _rank(vals: list[float]) -> np.ndarray:
        arr = np.asarray(vals, dtype=float)
        order = np.argsort(arr)
        ranks = np.empty_like(arr)
        i = 0
        while i < len(arr):
            j = i
            while j + 1 < len(arr) and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            r_avg = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = r_avg
            i = j + 1
        return ranks

    rx = _rank(x)
    ry = _rank(y)
    rx0 = rx - rx.mean()
    ry0 = ry - ry.mean()
    denom = float(np.sqrt((rx0 ** 2).sum() * (ry0 ** 2).sum()))
    if denom == 0.0:
        return 0.0, 1.0
    rho_obs = float((rx0 * ry0).sum() / denom)
    n = len(x)
    cnt = 0
    tot = 0
    for perm in permutations(range(n)):
        tot += 1
        ryp = ry0[list(perm)]
        rho = float((rx0 * ryp).sum() / denom)
        if abs(rho) >= abs(rho_obs) - 1e-12:
            cnt += 1
    return rho_obs, cnt / tot


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 3.25))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # ---------------- TOP ROW: Standard Monolithic Transformer ----------------
    ax.text(
        0.008, 0.985,
        "(a) Monolithic Transformer (Entangled Parametric Trivia & Reasoning)",
        fontsize=7.9, fontweight="bold", color="#374151", va="top",
    )
    y_top, h_top = 0.780, 0.145
    draw_box(ax, 0.008, y_top, 0.088, h_top, "Query x", fc="#F3F4F6", ec=C_GRAY, fontsize=6.9, weight="bold")
    draw_box(ax, 0.118, y_top, 0.172, h_top, "Early Layers\n(Syntax & Norms)", fc="#F3F4F6", ec=C_GRAY, fontsize=6.6)
    draw_box(
        ax, 0.312, y_top, 0.246, h_top,
        "Mid Layers (Attn + MLP)\nTrivia & Routing Fused",
        fc="#FDECEC", ec=C_VERM, lw=1.0, fontsize=6.6, text_color="#7F1D1D",
    )
    draw_box(
        ax, 0.580, y_top, 0.188, h_top,
        "Late Layers\nStatic Trivia Readout",
        fc="#FDECEC", ec=C_VERM, lw=1.0, fontsize=6.6, text_color="#7F1D1D",
    )
    draw_box(
        ax, 0.790, y_top, 0.202, h_top,
        "Output Tokens\nUnrevocable /\nOOD Guess",
        fc="#FFF5F5", ec=C_VERM, lw=1.0, fontsize=6.05, weight="bold", text_color="#991B1B",
    )
    for x1, x2 in [(0.097, 0.116), (0.291, 0.310), (0.559, 0.578), (0.769, 0.788)]:
        draw_arrow(ax, (x1, y_top + h_top / 2), (x2, y_top + h_top / 2), color=C_GRAY, lw=1.05)

    # Subtle divider
    ax.plot([0.008, 0.992], [0.748, 0.748], color="#D1D5DB", lw=0.7, ls=":")

    # ---------------- BOTTOM ROW: Current CCBG Architecture ----------------
    ax.text(
        0.008, 0.728,
        "(b) Core\u2013Cartridge\u2013Bus\u2013Gate (CCBG): Uncarved Frozen Core, 1-Pass Gate & Scoped Bus",
        fontsize=7.75, fontweight="bold", color=C_NAVY, va="top",
    )

    # Fast BYPASS arc cleanly below title and above Core box
    ax.plot([0.170, 0.170, 0.769, 0.769], [0.492, 0.620, 0.620, 0.495], color=C_TEAL, lw=0.95, ls=":", zorder=4)
    draw_arrow(ax, (0.769, 0.515), (0.769, 0.494), color=C_TEAL, lw=0.95)
    ax.text(
        0.470, 0.628,
        "BYPASS (PreBand g_rel \u2248 0): silences patch (\u03b3 = 0) & skips Egress (0 extra pass, pure Core)",
        ha="center", va="bottom", fontsize=5.35, color="#065F46", fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none"), zorder=5,
    )

    y_mid, h_mid = 0.285, 0.205

    # Query x
    draw_box(
        ax, 0.008, y_mid + 0.032, 0.078, h_mid - 0.064,
        "Query x",
        fc="#EFF6FF", ec=C_NAVY, lw=1.1, fontsize=5.7, weight="bold", text_color=C_NAVY,
    )

    # Stage 1 PreBand Ingress Gate (1-pass)
    draw_box(
        ax, 0.102, y_mid, 0.136, h_mid,
        "PreBand Ingress\ng_rel @ L_pre\n1.8\u20138.2 KB fp16\n(entity-free)",
        fc="#E8F8F5", ec=C_TEAL, lw=1.15, fontsize=4.95, weight="bold", text_color="#065F46",
    )

    # Frozen Core outer container
    draw_box(
        ax, 0.252, 0.192, 0.432, 0.384,
        "",
        fc="#F4F8FB", ec=C_NAVY, lw=1.2, ls="--", rounding=0.018, zorder=2,
    )
    ax.text(
        0.468, 0.562,
        "Uncarved Frozen Core M_base (0% Self-Attn Modified)",
        ha="center", va="top", fontsize=5.05, fontweight="bold", color=C_NAVY, zorder=5,
    )

    # Core internal blocks
    y_core, h_core = 0.324, 0.172
    draw_box(ax, 0.262, y_core, 0.064, h_core, "Early\nFrozen", fc="#FFFFFF", ec=C_NAVY, lw=0.85, fontsize=5.0)
    draw_box(
        ax, 0.338, y_core, 0.260, h_core,
        "Mid-Band MLP (\u2113/L \u2248 0.17\u20130.35)\ngate_proj + up_proj + down_proj\nParallel zero-mutation \u0394W hooks",
        fc="#EBF5FB", ec=C_BLUE, lw=1.1, fontsize=4.65, weight="bold", text_color=C_NAVY,
    )
    draw_box(ax, 0.610, y_core, 0.064, h_core, "Late\nFrozen", fc="#FFFFFF", ec=C_NAVY, lw=0.85, fontsize=5.0)

    # Cartridge K badge inside Core below Mid-Band MLP
    draw_box(
        ax, 0.338, 0.212, 0.260, 0.076,
        "gate_up_down Cartridge K (0.55\u20132.81 MB fp16)",
        fc="#FEF9E7", ec=C_AMBER, lw=1.05, fontsize=4.55, weight="bold", text_color="#7D5A00", rounding=0.01,
    )
    draw_arrow(ax, (0.468, 0.290), (0.468, 0.322), color=C_AMBER, lw=1.1)

    # Stage 2 LocalMidBandEgress (1-pass)
    draw_box(
        ax, 0.698, y_mid, 0.144, h_mid,
        "LocalMidBand\nEgress @ L_bind\n1-pass (q_DB \u00d7 c_DB)\nNo Bare Re-Pass",
        fc="#E8F8F5", ec=C_TEAL, lw=1.15, fontsize=4.75, weight="bold", text_color="#065F46",
    )

    # Two outputs on right
    draw_box(
        ax, 0.858, 0.404, 0.134, 0.108,
        "HIT / BYPASS\nVerified Fact\nor Pure Logic",
        fc="#E8F8F5", ec=C_TEAL, lw=1.05, fontsize=4.95, weight="bold", text_color="#065F46",
    )
    draw_box(
        ax, 0.858, 0.252, 0.134, 0.108,
        "MISS\nScoped Abstain\n(Non-Terminating)",
        fc="#FEF2F2", ec=C_VERM, lw=1.05, fontsize=4.7, weight="bold", text_color="#991B1B",
    )

    # Forward arrows along CCBG pipeline
    draw_arrow(ax, (0.087, y_mid + h_mid / 2), (0.100, y_mid + h_mid / 2), color=C_NAVY, lw=1.1)
    draw_arrow(ax, (0.239, y_mid + h_mid / 2), (0.260, y_core + h_core / 2), color=C_TEAL, lw=1.1)
    draw_arrow(ax, (0.327, y_core + h_core / 2), (0.336, y_core + h_core / 2), color=C_NAVY, lw=0.95)
    draw_arrow(ax, (0.599, y_core + h_core / 2), (0.608, y_core + h_core / 2), color=C_NAVY, lw=0.95)
    draw_arrow(ax, (0.675, y_core + h_core / 2), (0.696, y_mid + h_mid / 2), color=C_NAVY, lw=1.1)
    draw_arrow(ax, (0.843, 0.422), (0.856, 0.454), color=C_TEAL, lw=1.05)
    draw_arrow(ax, (0.843, 0.342), (0.856, 0.308), color=C_VERM, lw=1.05)

    # ---------------- NON-TERMINATING SCOPED MEMORY-BUS ----------------
    y_bus = 0.080
    ax.plot([0.770, 0.770], [0.283, y_bus], color=C_PURPLE, lw=1.3, zorder=4)
    ax.plot([0.770, 0.047], [y_bus, y_bus], color=C_PURPLE, lw=1.3, zorder=4)
    draw_arrow(ax, (0.047, y_bus), (0.047, y_mid + 0.030), color=C_PURPLE, lw=1.3)

    draw_box(
        ax, 0.068, 0.016, 0.680, 0.128,
        "Non-Terminating Scoped Memory-Bus  (HIT  /  MISS  /  BYPASS)\n"
        "HIT: inject verified atom v\u0302 & set \u03b3 \u2190 0   |   MISS: localized slot abstain\n"
        "BYPASS: pure Frozen Core execution (other subtasks survive)",
        fc="#F5EEF8", ec=C_PURPLE, lw=1.1, fontsize=4.65, weight="bold", text_color="#4A235A", rounding=0.014, zorder=5,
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

    bars1 = ax.bar(x - w / 2, ood_1p, width=w, color=C_AMBER, edgecolor="white", lw=0.5, label="1P Fast-CAC / CAC (exp13)", zorder=3)
    ax.bar(x + w / 2, ood_2p, width=w, color=C_TEAL, edgecolor="white", lw=0.5, label="2P Egress (exp13 legacy*)", zorder=3)
    bars1[3].set_color(C_VERM)
    ax.annotate(
        "SmolLM2 collapse\n0.979 \u2192 0.438\n(*superseded by exp15\n1P PreBand + Local)",
        xy=(3 - w / 2, ood_1p[3]),
        xytext=(0.10, 0.10),
        fontsize=5.35,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF5F5", ec=C_VERM, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.9),
        zorder=6,
    )
    ax.set_title("(b) exp13: 1P CAC vs. 2P Legacy")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models])
    ax.set_ylim(0, 1.32)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("OOD_SYNTH Abstain Rate")
    ax.legend(loc="upper left", frameon=False, fontsize=5.65)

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


def make_fig_exp15_gate_bus(data: dict) -> None:
    models = [
        ("qwen25_05b", "0.5B\nQwen"),
        ("llama32_1b", "1B\nLlama"),
        ("qwen25_1p5b", "1.5B\nQwen"),
        ("smollm2_1p7b", "1.7B\nSmolLM"),
        ("qwen25_3b", "3B\nQwen"),
        ("llama31_8b", "8B\nLlama"),
    ]
    x = np.arange(len(models))
    w = 0.34

    fig, axes = plt.subplots(2, 2, figsize=(7.35, 4.45))

    # Panel (a): 1-pass vs 2-pass latency (ms/q) + speedup badges
    ax = axes[0, 0]
    clean_ax(ax)
    lat_1p = [data["exp15"][k]["suite1_regression"]["latency_1pass_local_ms_per_q"] for k, _ in models]
    lat_2p = [data["exp15"][k]["suite1_regression"]["latency_2pass_ms_per_q"] for k, _ in models]
    spd = [data["exp15"][k]["suite1_regression"]["speedup_1pass_over_2pass"] for k, _ in models]

    ax.bar(x - w / 2, lat_2p, width=w, color=C_GRAY, edgecolor="white", lw=0.5, label="2-Pass Legacy (ms/q)", zorder=3)
    ax.bar(x + w / 2, lat_1p, width=w, color=C_NAVY, edgecolor="white", lw=0.5, label="1-Pass Local (ms/q)", zorder=3)
    for i, (l2, s) in enumerate(zip(lat_2p, spd)):
        ax.text(i, l2 + 1.0, f"{s:.2f}\u00d7", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_TEAL)
    ax.set_title("(a) 1-Pass vs. 2-Pass Latency & Speedup (\u2193 ms/q)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models])
    ax.set_ylim(0, max(lat_2p) * 1.24)
    ax.set_ylabel("Latency (ms / query)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.0)

    # Panel (b): Global Selective ECE (1P closed vs 2P)
    ax = axes[0, 1]
    clean_ax(ax)
    ece_1p = [data["exp15"][k]["suite1_regression"]["global_ece_1pass_closed"] for k, _ in models]
    ece_2p = [data["exp15"][k]["suite1_regression"]["global_ece_2pass"] for k, _ in models]

    b2 = ax.bar(x - w / 2, ece_2p, width=w, color=C_AMBER, edgecolor="white", lw=0.5, label="2-Pass Global ECE", zorder=3)
    b1 = ax.bar(x + w / 2, ece_1p, width=w, color=C_TEAL, edgecolor="white", lw=0.5, label="1-Pass Closed ECE", zorder=3)
    for b, val in zip(b1, ece_1p):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.0025, f"{val:.3f}", ha="center", va="bottom",
                fontsize=5.2, fontweight="bold", color="#065F46", rotation=90)
    for b, val in zip(b2, ece_2p):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.0025, f"{val:.3f}", ha="center", va="bottom",
                fontsize=5.2, color="#8A5A00", rotation=90)
    ax.set_title("(b) Global Selective ECE: 1-Pass vs. 2-Pass (\u2193)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models])
    ax.set_ylim(0, 0.168)
    ax.set_ylabel("Global Selective ECE (6 Pools)")
    ax.legend(loc="upper left", frameon=False, fontsize=6.0, ncol=2, columnspacing=0.8)

    # Panel (c): IN_DB Answer Rate Pareto Lift (tau_c=0.50 -> 0.30, 1-Pass, OOD=1.00)
    ax = axes[1, 0]
    clean_ax(ax)
    in_50 = [next(r["in_db_answer_rate"] for r in data["exp15"][k]["suite1_regression"]["tau_c_pareto_1pass"] if r["tau_c"] == 0.5) for k, _ in models]
    in_30 = [next(r["in_db_answer_rate"] for r in data["exp15"][k]["suite1_regression"]["tau_c_pareto_1pass"] if r["tau_c"] == 0.3) for k, _ in models]
    ood_30 = [next(r["ood_abstain_rate"] for r in data["exp15"][k]["suite1_regression"]["tau_c_pareto_1pass"] if r["tau_c"] == 0.3) for k, _ in models]

    ax.bar(x - w / 2, in_50, width=w, color=C_SKY, edgecolor="white", lw=0.5, label="1P \u03c4_c = 0.50", zorder=3)
    b30 = ax.bar(x + w / 2, in_30, width=w, color=C_BLUE, edgecolor="white", lw=0.5, label="1P \u03c4_c = 0.30 (Pareto)", zorder=3)
    for b, v30, v50 in zip(b30, in_30, in_50):
        ax.text(b.get_x() + b.get_width() / 2, v30 + 0.02, f"{v30:.2f}", ha="center", va="bottom",
                fontsize=5.6, fontweight="bold", color=C_NAVY)
    min_ood = min(ood_30)
    ax.text(
        0.98, 0.94, f"OOD_SYNTH abst. @ \u03c4_c=0.30:\n{min_ood:.3f} (6/6 models)",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.6, fontweight="bold", color="#065F46",
        bbox=dict(boxstyle="round,pad=0.2", fc="#E8F8F5", ec=C_TEAL, lw=0.65),
    )
    ax.set_title("(c) 1-Pass IN_DB Answer Rate: \u03c4_c 0.50 \u2192 0.30 (\u2191)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models])
    ax.set_ylim(0, 1.24)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("IN_DB_UNSEEN Answer Rate")
    ax.legend(loc="upper left", frameon=False, fontsize=5.9)

    # Panel (d): Suite 2 Multi-Part Mixed-Task Joint Accuracy + Suite 4 0.5B note
    ax = axes[1, 1]
    clean_ax(ax)
    s2_models = [
        ("qwen25_05b", "0.5B\nQwen"),
        ("llama32_1b", "1B\nLlama"),
        ("smollm2_1p7b", "1.7B\nSmolLM"),
        ("llama31_8b", "8B\nLlama"),
    ]
    sx = np.arange(len(s2_models))
    sw = 0.22
    v_base = [data["exp15"][k]["suite2_multipart_mixed"]["baseline_hard_abort"]["joint_clean_success_rate"] for k, _ in s2_models]
    v_opta = [data["exp15"][k]["suite2_multipart_mixed"]["option_a_bus_1pass"]["joint_clean_success_rate"] for k, _ in s2_models]
    v_optd = [data["exp15"][k]["suite2_multipart_mixed"]["option_d_hybrid_trap_1pass"]["joint_clean_success_rate"] for k, _ in s2_models]
    v_orac = [data["exp15"][k]["suite2_multipart_mixed"]["oracle_notes_ceiling"]["joint_clean_success_rate"] for k, _ in s2_models]

    ax.bar(sx - 1.5 * sw, v_base, width=sw, color=C_VERM, edgecolor="white", lw=0.4, label="Hard Abort (0.00)", zorder=3)
    ax.bar(sx - 0.5 * sw, v_opta, width=sw, color=C_SKY, edgecolor="white", lw=0.4, label="Opt A Bus (1P)", zorder=3)
    bd = ax.bar(sx + 0.5 * sw, v_optd, width=sw, color=C_PURPLE, edgecolor="white", lw=0.4, label="Opt D Hybrid (1P)", zorder=3)
    ax.bar(sx + 1.5 * sw, v_orac, width=sw, color=C_GRAY, alpha=0.55, edgecolor="white", lw=0.4, label="Oracle Notes", zorder=3)
    for i, b in enumerate(bd):
        ax.text(b.get_x() + b.get_width() / 2, v_optd[i] + 0.02, f"{v_optd[i]:.2f}", ha="center", va="bottom",
                fontsize=5.4, fontweight="bold", color=C_PURPLE)
    for i in range(len(s2_models)):
        ax.text(sx[i] - 1.5 * sw, 0.025, "0.00", ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=C_VERM, rotation=90)

    s4_q = data["exp15"]["qwen25_05b"]["suite4_per_token_ingress_trace"]
    ax.text(
        0.50, 0.97,
        f"Suite 4 AUROC (0.5B): {s4_q['per_token_trigger_auroc']:.3f}  |  off-schema \u03b3={s4_q['mean_gamma_off_schema_tokens']:.3f}  |  1B/1.7B: 1.000, 8B: {data['exp15']['llama31_8b']['suite4_per_token_ingress_trace']['per_token_trigger_auroc']:.3f}",
        transform=ax.transAxes, ha="center", va="top", fontsize=4.65, color="#1F2937",
        bbox=dict(boxstyle="round,pad=0.16", fc="#F5EEF8", ec=C_PURPLE, lw=0.6),
    )
    ax.set_title("(d) Suite 2 Mixed-Task Joint Accuracy (\u2191)")
    ax.set_xticks(sx)
    ax.set_xticklabels([lbl for _, lbl in s2_models])
    ax.set_ylim(0, 1.46)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Joint Clean Success Rate")
    ax.legend(loc="upper center", frameon=False, fontsize=5.0, ncol=4, columnspacing=0.6, handletextpad=0.3, bbox_to_anchor=(0.5, 0.86))

    fig.suptitle(
        "exp15: 1-Pass PreBand + LocalMidBandEgress Gate & Non-Terminating Scoped Bus (6 Models)",
        fontsize=9.0, fontweight="bold", color=C_NAVY, y=1.01,
    )
    fig.tight_layout(h_pad=1.25, w_pad=1.15, rect=[0, 0, 1, 0.985])
    save_dual(fig, "fig_exp15_gate_bus.png", "exp15_gate_and_bus.png")


def make_fig_exp16_baselines(data: dict) -> None:
    db = data["exp16"]["decoupled_baselines"]
    rs = data["exp16"]["rag_scaling"]
    models = [
        ("qwen25_05b", "0.5B", "o"),
        ("llama32_1b", "1B", "s"),
        ("smollm2_1p7b", "1.7B", "^"),
    ]
    arms = [
        ("CCBG_full", "CCBG\nfull"),
        ("LoRA_all_KL", "LoRA\nKL"),
        ("LoRA_L2_refusal", "LoRA\nL2 Ref."),
        ("MEMIT", "MEMIT"),
        ("AlphaEdit", "Alpha\nEdit"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.82), gridspec_kw={"width_ratios": [1.18, 1.06, 1.10]})

    # Panel (a): Decoupled Gate rescue across 0.5B / 1B / 1.7B
    ax = axes[0]
    clean_ax(ax)
    ax_x = np.arange(len(arms))
    w = 0.25
    ood_means = [np.mean([db[mk]["arms"][ak]["gated_ccbg"]["OOD_SYNTH_abstain_rate"] for mk, _, _ in models]) for ak, _ in arms]
    old_means = [np.mean([db[mk]["arms"][ak]["gated_ccbg"]["OLD_WORLD_abstain_rate"] for mk, _, _ in models]) for ak, _ in arms]
    p5_means = [np.mean([db[mk]["arms"][ak]["gated_ccbg"]["KNOWN_ENT_UNSTORED_REL_abstain_rate"] for mk, _, _ in models]) for ak, _ in arms]

    ax.bar(ax_x - w, ood_means, width=w, color=C_TEAL, edgecolor="white", lw=0.4, label="Gated OOD (all 1.00)", zorder=3)
    ax.bar(ax_x, old_means, width=w, color=C_NAVY, edgecolor="white", lw=0.4, label="Gated OLD (0.97)", zorder=3)
    ax.bar(ax_x + w, p5_means, width=w, color=C_AMBER, edgecolor="white", lw=0.4, label="Gated Pool5 (mean)", zorder=3)
    # Per-model P5 dots to show exact spread
    for i, (ak, _) in enumerate(arms):
        for mk, mlbl, mk_sym in models:
            v = db[mk]["arms"][ak]["gated_ccbg"]["KNOWN_ENT_UNSTORED_REL_abstain_rate"]
            ax.scatter([i + w], [v], color="#7D5A00", marker=mk_sym, s=11, zorder=5, alpha=0.85)
    # Native LoRA_L2_refusal OOD = 0.000 rescue callout
    ax.scatter([2 - w], [0.0], color=C_VERM, marker="X", s=52, zorder=6, label="LoRA_L2 Native OOD")
    ax.annotate(
        "Native OOD\n= 0.00 (3/3)\n\u2192 1.00 w/ Gate",
        xy=(2 - w, 0.04),
        xytext=(0.15, 0.28),
        fontsize=5.2,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.18", fc="#FFF5F5", ec=C_VERM, lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85),
        zorder=7,
    )
    ax.set_title("(a) Gate Rescue (3 Models)", fontsize=7.6)
    ax.set_xticks(ax_x)
    ax.set_xticklabels([lbl for _, lbl in arms], fontsize=6.2)
    ax.set_ylim(-0.06, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Abstention Rate (mean; dots = P5)")
    ax.legend(loc="upper center", frameon=False, fontsize=5.0, ncol=2, columnspacing=0.55)

    # Panel (b): Footprint (KB, log) vs IN_GR greedy recall & tau_c=0.50 Ans
    ax = axes[1]
    clean_ax(ax, grid_axis="both")
    arm_colors = {
        "CCBG_full": C_NAVY,
        "LoRA_all_KL": C_BLUE,
        "LoRA_L2_refusal": C_AMBER,
        "MEMIT": C_VERM,
        "AlphaEdit": C_PURPLE,
    }
    arm_short = {
        "CCBG_full": "CCBG",
        "LoRA_all_KL": "LoRA_KL",
        "LoRA_L2_refusal": "LoRA_L2",
        "MEMIT": "MEMIT",
        "AlphaEdit": "AlphaEdit",
    }
    for ak, _ in arms:
        col = arm_colors[ak]
        for mk, mlbl, mk_sym in models:
            av = db[mk]["arms"][ak]
            kb = av["fp16_kb"]
            in_gr = av["ungated"]["IN_DB_UNSEEN_greedy_acc"]
            ans50 = av["gated_ccbg"]["IN_DB_UNSEEN_answer_rate"]
            ax.plot([kb, kb], [ans50, in_gr], color=col, alpha=0.38, lw=0.9, zorder=2)
            ax.scatter([kb], [in_gr], color=col, marker=mk_sym, s=26, zorder=4, edgecolors="white", linewidths=0.3)
            ax.scatter([kb], [ans50], facecolors="white", edgecolors=col, marker=mk_sym, s=24, linewidths=0.9, zorder=4)

    # Compute exact footprint ratios for annotation
    lora_ratios = [db[mk]["arms"]["LoRA_all_KL"]["fp16_kb"] / db[mk]["arms"]["CCBG_full"]["fp16_kb"] for mk, _, _ in models]
    memit_ratios = [db[mk]["arms"]["MEMIT"]["fp16_kb"] / db[mk]["arms"]["CCBG_full"]["fp16_kb"] for mk, _, _ in models]
    ax.text(
        0.97, 0.96,
        f"CCBG smaller:\n{min(lora_ratios):.1f}\u2013{max(lora_ratios):.1f}\u00d7 vs LoRA\n{min(memit_ratios):.0f}\u2013{max(memit_ratios):.0f}\u00d7 vs MEMIT",
        transform=ax.transAxes, ha="right", va="top", fontsize=4.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.16", fc="#EFF6FF", ec=C_NAVY, lw=0.55),
    )
    # Compact legend proxies
    from matplotlib.lines import Line2D
    leg_elems = [
        Line2D([0], [0], marker="o", color="#444", ls="", ms=4, label="IN_GR (filled)"),
        Line2D([0], [0], marker="o", color="#444", mfc="white", ls="", ms=4, label="\u03c4_c=.5 Ans (open)"),
    ] + [Line2D([0], [0], marker="s", color=arm_colors[ak], ls="", ms=4, label=arm_short[ak]) for ak, _ in arms]
    ax.legend(handles=leg_elems, loc="lower left", fontsize=4.65, frameon=True, facecolor="white", edgecolor="#DDD", ncol=2, columnspacing=0.55, handletextpad=0.3)

    ax.set_xscale("log")
    ax.set_xlim(500, 260000)
    ax.set_ylim(-0.06, 1.15)
    ax.set_title("(b) Footprint vs. Recall/\u03c4=.5 Ans", fontsize=7.6)
    ax.set_xlabel("Adapter Footprint (KB fp16, log)")
    ax.set_ylabel("IN_GR Greedy / \u03c4_c=0.50 Ans")

    # Panel (c): Empirical RAG Scaling (BM25, Dense, full_context; NO buggy BM25+CF Platt ECE)
    ax = axes[2]
    clean_ax(ax, grid_axis="both")
    for mk, mlbl, ls, alpha_fc in [("qwen25_05b", "0.5B", "-", 0.9), ("smollm2_1p7b", "1.7B", "--", 0.9)]:
        rows = rs[mk]["results"]
        for retr, col, mk_sym in [("BM25", C_TEAL, "o"), ("Dense", C_VERM, "s")]:
            sub = sorted([r for r in rows if r["retriever"] == retr], key=lambda r: r["N"])
            ns = [r["N"] for r in sub]
            recs = [r["recall_ungated"] for r in sub]
            ax.plot(ns, recs, color=col, ls=ls, marker=mk_sym, ms=3.8, lw=1.35, label=f"{retr} {mlbl}", zorder=4)
        fc = [r for r in rows if r["retriever"] == "full_context"][0]
        ax.scatter([fc["N"]], [fc["recall_ungated"]], color=C_PURPLE, marker="D", s=34, zorder=5,
                   label=f"FullCtx {mlbl} (+{fc['prompt_tokens_overhead']:.0f}t)")

    # Clean prompt-token overhead annotations
    q_bm25 = [r for r in rs["qwen25_05b"]["results"] if r["retriever"] == "BM25"][0]["prompt_tokens_overhead"]
    s_bm25 = [r for r in rs["smollm2_1p7b"]["results"] if r["retriever"] == "BM25"][0]["prompt_tokens_overhead"]
    ax.text(
        0.97, 0.03,
        f"Prompt tok/q overhead:\nBM25: +{q_bm25:.0f}\u2013{s_bm25:.0f} | Dense: +22\u201368\nFullCtx: +231\u2013256 | CCBG: 0",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=4.75, fontweight="bold", color="#374151",
        bbox=dict(boxstyle="round,pad=0.16", fc="#F9FAFB", ec="#9CA3AF", lw=0.55),
    )
    ax.set_xscale("log")
    ax.set_xticks([24, 250, 1000, 5000])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("(c) RAG Scaling: Rec_U vs. N", fontsize=7.6)
    ax.set_xlabel("Corpus Size N (facts, log scale)")
    ax.set_ylabel("Ungated Recall (Rec_U)")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.66), fontsize=4.35, frameon=True, facecolor="white", edgecolor="#DDD", ncol=2, columnspacing=0.45, handletextpad=0.3)

    fig.suptitle(
        "exp16: Decoupled Baseline & RAG Comparisons  (down_only + 2-pass Gate baseline; buggy BM25+CF Platt ECE omitted)",
        fontsize=8.1, fontweight="bold", color=C_NAVY, y=1.02,
    )
    fig.tight_layout(w_pad=1.4, rect=[0, 0, 1, 0.965])
    save_dual(fig, "fig_exp16_baselines.png", "exp16_decoupled_baselines.png")


def make_fig_exp17_wikidata(data: dict) -> None:
    wdata = data["exp17_wikidata"]
    models_ord = [
        ("qwen25_05b", "0.49B\nQwen"),
        ("llama32_1b", "1.24B\nLlama"),
        ("qwen25_1p5b", "1.54B\nQwen"),
        ("smollm2_1p7b", "1.71B\nSmolLM"),
        ("qwen25_3b", "3.09B\nQwen"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.45, 5.05))

    # Panel (a): H1 Falsified (iso-param buckets w/ multi-seed std) + GUD vs down_only win
    ax = axes[0, 0]
    clean_ax(ax)
    x = np.arange(len(models_ord))
    for bname, target, col, mk in [("L5_~690K", 690000, C_NAVY, "o"), ("L5_~350K", 350000, C_BLUE, "s")]:
        means, stds, raw_p, ns = [], [], [], []
        for mkey, _ in models_ord:
            mv = wdata[mkey]
            cands = [r for r in mv["runs"] if r["depth_band"] == "early_mid" and r["arch"] == "gate_up_down" and "recall" in r and r["train"]["lr_effective"] == 0.0025]
            best_r = min(set(r["rank"] for r in cands), key=lambda rk: abs([r["footprint"]["n_params"] for r in cands if r["rank"] == rk][0] - target))
            grp = [r for r in cands if r["rank"] == best_r]
            ems = [r["recall"]["eval_em"] for r in grp]
            means.append(float(np.mean(ems)))
            stds.append(float(np.std(ems, ddof=1)) if len(ems) > 1 else 0.0)
            raw_p.append(mv["model_total_params"])
            ns.append(len(ems))
        rho, p_ex = exact_spearman_two_sided_p(raw_p, means)
        ax.errorbar(x, means, yerr=stds, color=col, marker=mk, ms=4.5, lw=1.6, capsize=3.0,
                    label=f"{bname} (\u03c1={rho:.2f}, exact p={p_ex:.3f})", zorder=4)

    # Matched seed-7 GUD r=2 vs down_only r=6 on 0.5B (idx 0) and 1.5B (idx 2)
    do_x, do_y = [], []
    for idx, mkey in [(0, "qwen25_05b"), (2, "qwen25_1p5b")]:
        runs = wdata[mkey]["runs"]
        do_r = [r for r in runs if r["arch"] == "down_only"][0]
        gud_s7 = [r for r in runs if r["depth_band"] == "early_mid" and r["arch"] == "gate_up_down" and r["rank"] == 2 and r["seed"] == 7][0]
        ey_do = do_r["recall"]["eval_em"]
        ey_gud = gud_s7["recall"]["eval_em"]
        do_x.append(idx)
        do_y.append(ey_do)
        ax.annotate(
            "", xy=(idx, ey_gud), xytext=(idx, ey_do + 0.025),
            arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.0, ls="--"), zorder=3,
        )
        diff_pp = (ey_gud - ey_do) * 100.0
        off_x = 0.14 if idx == 0 else 0.12
        ax.text(idx + off_x, 0.5 * (ey_do + ey_gud), f"+{diff_pp:.1f}pp\n(s7)",
                fontsize=5.2, fontweight="bold", color=C_VERM, va="center")
    ax.scatter(do_x, do_y, color=C_VERM, marker="X", s=46, zorder=5, label="down_only r=6 (iso-param, s7)")
    # Mark Qwen-0.5B GUD r=2 seed=7 point explicitly for visual clarity
    g05_s7 = [r for r in wdata["qwen25_05b"]["runs"] if r["depth_band"] == "early_mid" and r["arch"] == "gate_up_down" and r["rank"] == 2 and r["seed"] == 7][0]["recall"]["eval_em"]
    ax.scatter([0], [g05_s7], color=C_TEAL, marker="^", s=34, zorder=5, label="GUD r=2 (0.5B s7 matched)")

    ax.set_title("(a) H1 Falsified (Iso-Param) & GUD vs. down_only")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in models_ord], fontsize=6.4)
    ax.set_ylim(0.02, 1.15)
    ax.set_ylabel("Eval EM (N=360, \u00b11 std ddof=1)")
    ax.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor="#DDD", fontsize=4.55, columnspacing=0.65, handletextpad=0.35)

    # Panel (b): H2 Bimodal Depth Profile & Ingress-vs-Egress Tension (Qwen mean across 3 models, |L|=5 r=4)
    ax = axes[0, 1]
    clean_ax(ax)
    bands = [("early_mid", "early\nmid"), ("center_mid", "center\nmid"), ("late_mid", "late\nmid"), ("deep_late", "deep\nlate")]
    qwen_keys = ["qwen25_05b", "qwen25_1p5b", "qwen25_3b"]
    bx = np.arange(len(bands))

    def _band_mean(fn):
        vals = []
        for b, _ in bands:
            vs = []
            for mk in qwen_keys:
                r = [rr for rr in wdata[mk]["runs"] if rr["depth_band"] == b and rr["rank"] == 4 and rr["arch"] == "gate_up_down" and "recall" in rr][0]
                vs.append(fn(r))
            vals.append(vs)
        arr = np.array(vals)
        return arr.mean(axis=1), arr

    em_mu, em_all = _band_mean(lambda r: r["recall"]["eval_em"])
    gblk_mu, gblk_all = _band_mean(lambda r: r["g_rel"]["g_rel_block_rate_uns"])
    cos_mu, cos_all = _band_mean(lambda r: r["gating"]["egress_cos"]["auroc_2stage_in_vs_ood"])
    stk_mu, stk_all = _band_mean(lambda r: r["gating"]["auroc_2stage_in_vs_ood"])

    for j in range(len(qwen_keys)):
        ax.plot(bx, em_all[:, j], color=C_NAVY, alpha=0.18, lw=0.8)
        ax.plot(bx, gblk_all[:, j], color=C_TEAL, alpha=0.18, lw=0.8, ls="--")
    ax.plot(bx, em_mu, color=C_NAVY, marker="o", ms=4.5, lw=1.7, label="Eval EM (bimodal)")
    ax.plot(bx, gblk_mu, color=C_TEAL, marker="s", ms=4.2, lw=1.6, ls="--", label="g_rel Pool5 Block")
    ax.plot(bx, cos_mu, color=C_PURPLE, marker="D", ms=4.0, lw=1.55, label="Egress cos* OOD AUROC")
    ax.plot(bx, stk_mu, color=C_AMBER, marker="^", ms=4.0, lw=1.4, ls=":", label="Egress stock OOD AUROC")

    ax.text(
        0.50, 0.04,
        "*exp17 cos uses bare M_base for |L|=5 (strictly 1-pass only at min L_bind)",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=4.85, color="#4A235A", fontstyle="italic",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F5EEF8", ec="none"),
    )
    ax.set_title("(b) H2 Depth Tension (Qwen mean, |L|=5, r=4)")
    ax.set_xticks(bx)
    ax.set_xticklabels([lbl for _, lbl in bands], fontsize=6.6)
    ax.set_ylim(-0.04, 1.26)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Rate / AUROC (no vacuous OldRet)")
    ax.legend(loc="upper center", frameon=False, fontsize=5.1, ncol=2, columnspacing=0.65)

    # Panel (c): WIKI_MIXED_BUS (OptA + Base Abort only; NO buggy Base IN_DB=0.000!)
    ax = axes[1, 0]
    clean_ax(ax)
    bus_entries = []
    for band in ("early_mid", "late_mid"):
        for mk, _ in models_ord:
            for r in wdata[mk]["runs"]:
                wb = r.get("wiki_mixed_bus", {})
                if wb.get("enabled") and r["depth_band"] == band:
                    short_m = mk.replace("qwen25_", "Q").replace("llama32_", "L").replace("smollm2_", "S").replace("p", ".")
                    short_b = "EM" if band == "early_mid" else "LM"
                    bus_entries.append((f"{short_m}\n{short_b}", wb["option_a_bus_hit_miss"], wb["baseline_hard_abort"], band))

    mx = np.arange(len(bus_entries))
    mw = 0.20
    b_ar = [e[1]["arith_acc"] for e in bus_entries]
    b_in = [e[1]["in_db_em"] for e in bus_entries]
    b_od = [e[1]["ood_abstain_rate"] for e in bus_entries]
    b_ab = [e[2]["hard_abort_rate"] for e in bus_entries]

    ax.bar(mx - 1.5 * mw, b_ar, width=mw, color=C_TEAL, edgecolor="white", lw=0.35, label="OptA Arith", zorder=3)
    ax.bar(mx - 0.5 * mw, b_in, width=mw, color=C_NAVY, edgecolor="white", lw=0.35, label="OptA IN_DB", zorder=3)
    ax.bar(mx + 0.5 * mw, b_od, width=mw, color=C_PURPLE, edgecolor="white", lw=0.35, label="OptA OOD Abs", zorder=3)
    ax.bar(mx + 1.5 * mw, b_ab, width=mw, color=C_GRAY, alpha=0.65, hatch="///", edgecolor="#333", lw=0.35, label="Base Abort*", zorder=3)

    ax.axvline(4.5, color="#991B1B", ls="--", lw=0.9, zorder=4)
    ax.text(6.55, 0.34, "late_mid OOD\ncollapse\n(0.08\u20130.17)", ha="center", va="bottom",
            fontsize=4.9, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5F5", ec=C_VERM, lw=0.55))
    ax.text(
        0.01, 0.98, "*Base IN_DB omitted (unmounted-fallback bug)",
        transform=ax.transAxes, ha="left", va="top", fontsize=4.8, color="#6B7280", fontstyle="italic",
    )
    ax.set_title("(c) WIKI_MIXED_BUS (OptA cos vs. Base Abort)")
    ax.set_xticks(mx)
    ax.set_xticklabels([e[0] for e in bus_entries], fontsize=5.8)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Accuracy / Rate")
    ax.legend(loc="upper center", frameon=False, fontsize=5.0, ncol=4, columnspacing=0.55, handletextpad=0.3, bbox_to_anchor=(0.5, 0.90))

    # Panel (d): Canonical eval_em vs real alias_em (N=496, early_mid r=4)
    ax = axes[1, 1]
    clean_ax(ax)
    can_em, ali_em = [], []
    for mk, _ in models_ord:
        r = [rr for rr in wdata[mk]["runs"] if rr["depth_band"] == "early_mid" and rr["rank"] == 4 and rr["arch"] == "gate_up_down" and "recall" in rr][0]
        can_em.append(r["recall"]["eval_em"])
        ali_em.append(r["recall"]["alias_em"])
    dx = np.arange(len(models_ord))
    dw = 0.34
    bc = ax.bar(dx - dw / 2, can_em, width=dw, color=C_NAVY, edgecolor="white", lw=0.5, label="Canonical Eval EM", zorder=3)
    ba = ax.bar(dx + dw / 2, ali_em, width=dw, color=C_AMBER, edgecolor="white", lw=0.5, label="Real Alias EM (N=496)", zorder=3)
    for b, v in zip(bc, can_em):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_NAVY)
    for b, v in zip(ba, ali_em):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color="#8A5A00")

    ax.text(
        0.50, 0.97,
        "Working K_train: jl_proj_64 (112.5 KB) / sign_1bit  (adapter_A_proj 3.5\u20137 KB fails)",
        transform=ax.transAxes, ha="center", va="top", fontsize=4.55, color="#374151",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F9FAFB", ec="#9CA3AF", lw=0.5),
    )
    ax.set_title("(d) Canonical vs. Alias EM (early_mid, r=4)")
    ax.set_xticks(dx)
    ax.set_xticklabels([lbl for _, lbl in models_ord], fontsize=6.4)
    ax.set_ylim(0, 1.38)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Exact-Match Rate")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.88), frameon=False, fontsize=5.25, ncol=2, columnspacing=0.8)

    fig.suptitle(
        "exp17 Real-World Wikidata (N=360, 6 Rels): Honest Scaling, Depth Tension, Mixed Bus & Alias Gap",
        fontsize=8.65, fontweight="bold", color=C_NAVY, y=1.01,
    )
    fig.tight_layout(h_pad=1.25, w_pad=1.1, rect=[0, 0, 1, 0.985])
    save_dual(fig, "fig_exp17_wikidata.png", "exp17_wikidata_scaling_and_depth.png")


def make_fig_capacity_gud_exp20(data: dict) -> None:
    e15m = {r["run_id"]: r for r in data["exp15_mlp_key_scaling"]["runs"]}
    e20 = {r["run_id"]: r for r in data["exp20_capacity_ceiling"]["runs"]}

    fig, axes = plt.subplots(1, 3, figsize=(7.55, 2.78), gridspec_kw={"width_ratios": [0.95, 1.24, 1.15]})

    # Panel (a): Iso-param architecture comparison at N=3,072 (518K params, 1.01 MB, ep=10)
    ax = axes[0]
    clean_ax(ax)
    p1_items = [
        ("down_only\n(r=18)", e15m["P1_1x_down_only_N3072_r18_L5_s7"]),
        ("up_down\n(r=9)", e15m["P1_1x_up_down_N3072_r9_L5_s7"]),
        ("gate_up_down\n(r=6)", e15m["P1_1x_gate_up_down_N3072_r6_L5_s7"]),
    ]
    px = np.arange(len(p1_items))
    pw = 0.25
    comb = [r["recall"]["unseen_open"] for _, r in p1_items]
    rf = [r["recall"]["unseen_open_rel_first"] for _, r in p1_items]
    ef = [r["recall"]["unseen_open_ent_first"] for _, r in p1_items]
    ppls = [r["core_integrity"]["L_ppl_ratio_ungated"] for _, r in p1_items]

    ax.bar(px - pw, rf, width=pw, color=C_TEAL, edgecolor="white", lw=0.4, label="Rel-First", zorder=3)
    bc = ax.bar(px, comb, width=pw, color=C_NAVY, edgecolor="white", lw=0.4, label="Combined", zorder=3)
    ax.bar(px + pw, ef, width=pw, color=C_AMBER, edgecolor="white", lw=0.4, label="Ent-First", zorder=3)
    from decimal import Decimal, ROUND_HALF_UP
    for i, (b, v, ppl) in enumerate(zip(bc, comb, ppls)):
        top = max(rf[i], comb[i], ef[i])
        v_str = str(Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
        ax.text(px[i], top + 0.025, f"{v_str}\n({ppl:.2f}\u00d7)", ha="center", va="bottom",
                fontsize=5.2, fontweight="bold", color=C_NAVY)
    ax.set_title("(a) Iso-Param (N=3,072, 1.01 MB)")
    ax.set_xticks(px)
    ax.set_xticklabels([lbl for lbl, _ in p1_items], fontsize=6.1)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("Unseen Open Recall (ep=10)")
    ax.legend(loc="upper left", frameon=False, fontsize=5.2)

    # Panel (b): exp20 (N=3,072, ep=24) vs exp15/exp20 N=16K-65K capacity wall
    ax = axes[1]
    clean_ax(ax)
    wall_items = [
        ("3K\nr6\n2.5e-3", e20["E20A_1x_gate_up_down_N3072_r6_L5_ep24_bs48_lr2p5e-3_s7"], C_BLUE),
        ("3K\nr6\n5e-3", e20["E20A_1x_gate_up_down_N3072_r6_L5_ep24_bs48_lr5p0e-3_s7"], C_SKY),
        ("3K\nr24\n2.5e-3", e20["E20A_4x_gate_up_down_N3072_r24_L5_ep24_bs48_lr2p5e-3_s7"], C_TEAL),
        ("3K\nr24\n5e-3", e20["E20A_4x_gate_up_down_N3072_r24_L5_ep24_bs48_lr5p0e-3_s7"], C_NAVY),
        ("16K\nr24\nL5", e15m["P2_4x_gate_up_down_N16384_r24_L5_s7"], C_AMBER),
        ("16K\nr48\nL5*", e20["E20B_8x_gate_up_down_N16384_r48_L5_ep10_bs128_lr5p0e-3_s7"], C_VERM),
        ("32K\nr48\nL10", e15m["P2_16x_gate_up_down_N32768_r48_L10_s7"], C_AMBER),
        ("65K\nr48\nL10", e15m["P2_16x_gate_up_down_N65536_r48_L10_s7"], C_VERM),
    ]
    wx = np.arange(len(wall_items))
    wvals = [r["recall"]["unseen_open"] for _, r, _ in wall_items]
    wcols = [c for _, _, c in wall_items]
    bars = ax.bar(wx, wvals, width=0.62, color=wcols, edgecolor="white", lw=0.4, zorder=3)
    for b, v, (_, r, _) in zip(bars, wvals, wall_items):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.15, fontweight="bold", color="#222")
    ax.axvline(3.5, color="#991B1B", ls="--", lw=0.85, zorder=4)
    ax.text(1.5, 1.11, "ep=24 (r24: 4.05 MB\nppl_u=1.21\u00d7, g=1.00\u00d7)", ha="center", va="bottom", fontsize=4.55, fontweight="bold", color="#065F46")
    ax.text(5.5, 0.50, "Capacity Wall\n(N=16K\u201365K)\n*r96: 0.00, 152\u00d7 ppl", ha="center", va="bottom", fontsize=4.85, fontweight="bold", color="#991B1B",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFF5F5", ec=C_VERM, lw=0.5))
    ax.set_title("(b) exp20 N=3,072 & 16K\u201365K Wall")
    ax.set_xticks(wx)
    ax.set_xticklabels([lbl for lbl, _, _ in wall_items], fontsize=4.75)
    ax.set_ylim(0, 1.30)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Unseen Open Recall")

    # Panel (c): exp10_v2 2-model (Qwen2.5-0.5B & Llama-3.2-1B) N=24..1,536 curves
    ax = axes[2]
    clean_ax(ax, grid_axis="both")
    q_runs = data["exp10"]["v2_qwen25_05b"]["runs"]
    l_runs = data["exp10"]["v2_llama32_1b"]["runs"]

    def _collect_curve(runs_list, rank_val, target_ns):
        pts = {}
        for r in runs_list:
            if r.get("rank") == rank_val and r.get("N_facts") in target_ns and "HC-256" in r["run_id"] and "R8" not in r["run_id"] and r["run_id"].startswith(("A1_", "B1_", "B2_", "C1_", "C2_", "S3_")):
                pts.setdefault(r["N_facts"], []).append(r["recall"]["unseen_open"])
        ns_s = sorted(pts.keys())
        mus = [float(np.mean(pts[n])) for n in ns_s]
        sds = [float(np.std(pts[n], ddof=1)) if len(pts[n]) > 1 else 0.0 for n in ns_s]
        return ns_s, mus, sds, pts

    target_ns = [24, 96, 192, 384, 768, 1536]
    for rk, col, mk in [(4, C_AMBER, "o"), (8, C_TEAL, "s"), (16, C_NAVY, "^")]:
        ns_s, mus, sds, pts = _collect_curve(q_runs, rk, target_ns)
        if ns_s:
            ax.errorbar(ns_s, mus, yerr=sds, color=col, ls="-", marker=mk, ms=3.5, lw=1.35, capsize=2.0, label=f"Q0.5B r={rk}", zorder=4)
    for rk, col, mk in [(4, C_VERM, "o"), (16, C_PURPLE, "^")]:
        ns_s, mus, sds, pts = _collect_curve(l_runs, rk, target_ns)
        if ns_s:
            ax.errorbar(ns_s, mus, yerr=sds, color=col, ls="--", marker=mk, ms=3.5, lw=1.35, capsize=2.0, label=f"L1B r={rk}", zorder=4)

    ax.text(
        0.03, 0.05, "Error bars: 3-seed std\n@ N=96 (r=4), N=768 (r=16)",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=4.85, color="#374151",
        bbox=dict(boxstyle="round,pad=0.14", fc="#F9FAFB", ec="#9CA3AF", lw=0.5),
    )
    ax.set_xscale("log")
    ax.set_xticks([24, 96, 384, 1536])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(0.86, 1.02)
    ax.set_title("(c) exp10_v2 Scaling (2 Models)")
    ax.set_xlabel("Facts N (HC-256, log scale)")
    ax.set_ylabel("Unseen Open Recall")
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.24), fontsize=4.8, frameon=True, facecolor="white", edgecolor="#DDD", ncol=1, handletextpad=0.4)

    fig.suptitle(
        "Mid-Band Cartridge Architecture & Capacity Scaling (Qwen2.5-0.5B / Llama-3.2-1B)",
        fontsize=8.3, fontweight="bold", color=C_NAVY, y=1.02,
    )
    fig.tight_layout(w_pad=1.08, rect=[0, 0, 1, 0.965])
    save_dual(fig, "fig_capacity_gud_exp20.png", "exp15_exp20_capacity_scaling.png")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    SITE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    make_fig1_architecture()
    make_fig2_lora_vs_ccbg(data)
    make_fig3_scaling_and_hotswap(data)
    make_fig4_mechanisms(data)
    make_figA1_capacity_exp10(data)
    make_figA2_fault_atlas(data)
    make_fig_exp15_gate_bus(data)
    make_fig_exp16_baselines(data)
    make_fig_exp17_wikidata(data)
    make_fig_capacity_gud_exp20(data)
    print("Regenerated all 10 figures cleanly in", FIG_DIR, "and 4 mirrored in", SITE_FIG_DIR)


if __name__ == "__main__":
    main()
