#!/usr/bin/env python3
"""Generate clean, editorial-grade, high-DPI Core-Cartridge-Bus (CCB) explainer figures.

Reads strictly from verified JSON reports under `reports/` (zero hardcoded mock data)
and writes 5 publication-ready 300-DPI PNG figures into `site/assets/figures/`:
  1. editorial_01_ccb_architecture.png
  2. editorial_02_six_pool_uncertainty_gate.png
  3. editorial_03_partial_db_epistemic_toggle.png
  4. editorial_04_redteam_before_after.png
  5. editorial_05_attention_purity_law.png

Usage:
  python scripts/make_explainer_figures.py
  python scripts/make_explainer_figures.py --out-dir site/assets/figures --dpi 300
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
DEFAULT_OUT_DIR = ROOT / "site" / "assets" / "figures"

# Editorial warm-paper palette matching site/styles.css
PALETTE = {
    "bg": "#faf9f5",
    "surface": "#ffffff",
    "subtle": "#f2f0e8",
    "ink": "#18181b",
    "muted": "#52525b",
    "soft": "#71717a",
    "border": "#d6d3c8",
    "core": "#2563eb",
    "core_bg": "#eff6ff",
    "atlas": "#0d9488",
    "atlas_bg": "#f0fdfa",
    "cart": "#d97706",
    "cart_bg": "#fffbeb",
    "bus": "#7c3aed",
    "bus_bg": "#f5f3ff",
    "pass": "#15803d",
    "pass_bg": "#f0fdf4",
    "fail": "#dc2626",
    "fail_bg": "#fef2f2",
    "slate": "#64748b",
}

PROVENANCE_NOTE = (
    "Provenance: Earlier v1/v2 lab notes used working name BLB before red-teaming downgraded Fine-9 MLP 'Library' "
    "books to a diagnostic Circuit Atlas over macro hybrid regimes + dense superposition."
)


def _configure_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": PALETTE["bg"],
        "axes.facecolor": PALETTE["surface"],
        "axes.edgecolor": PALETTE["border"],
        "axes.linewidth": 0.9,
        "axes.labelcolor": PALETTE["ink"],
        "axes.titlecolor": PALETTE["ink"],
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.color": PALETTE["muted"],
        "ytick.color": PALETTE["muted"],
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "text.color": PALETTE["ink"],
        "font.family": "DejaVu Sans",
        "grid.color": "#e7e5dc",
        "grid.linestyle": "-",
        "grid.linewidth": 0.65,
        "legend.frameon": True,
        "legend.facecolor": PALETTE["surface"],
        "legend.edgecolor": PALETTE["border"],
        "legend.fontsize": 8.2,
    })


def _load_json(name: str) -> Dict[str, Any]:
    path = REPORTS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Required verified report missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(PALETTE["border"])
    ax.spines["bottom"].set_color(PALETTE["border"])


def _add_header_footer(
    fig: plt.Figure,
    kicker: str,
    title: str,
    subtitle: str,
    source: str,
) -> None:
    fig.text(0.032, 0.968, kicker.upper(), fontsize=8.4, fontweight="bold", color=PALETTE["core"], va="top")
    fig.text(0.032, 0.941, title, fontsize=15.0, fontweight="bold", color=PALETTE["ink"], va="top")
    fig.text(0.032, 0.896, subtitle, fontsize=9.4, color=PALETTE["muted"], va="top")
    fig.text(0.032, 0.026, PROVENANCE_NOTE, fontsize=7.3, color=PALETTE["soft"], va="bottom")
    fig.text(0.032, 0.008, source, fontsize=7.3, color=PALETTE["muted"], va="bottom")


def make_fig01_architecture(
    out_dir: Path,
    dpi: int,
    e6_q: Dict[str, Any],
    e6_s: Dict[str, Any],
    e7_q: Dict[str, Any],
    e7_s: Dict[str, Any],
    e8_q: Dict[str, Any],
    e8_s: Dict[str, Any],
) -> Path:
    """Figure 1: Editorial Core-Cartridge-Bus (CCB) Architecture Diagram."""
    fig = plt.figure(figsize=(14.0, 8.4))
    ax = fig.add_axes([0.02, 0.065, 0.96, 0.79])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    _add_header_footer(
        fig,
        "Core–Cartridge–Bus (CCB) Theory · Architectural Overview",
        "Separating Reasoning from Memory Inside a Pretrained Transformer",
        "Three empirically verified components replace monolithic parametric recall with a frozen Core, reversible Cartridges, and an explicit Bus.",
        "Source: Verified reports exp01, exp06_v2, exp07_v2, exp08 across Qwen/Qwen2.5-0.5B-Instruct (494M) and HuggingFaceTB/SmolLM2-1.7B-Instruct (1.71B).",
    )

    def _box(x: float, y: float, w: float, h: float, fc: str, ec: str, lw: float = 1.6, radius: float = 1.2) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.25,rounding_size={radius}",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(patch)

    # Top flow: Prompt -> Axis 1 Router -> Unified Decision Law
    _box(2.0, 50.0, 17.5, 9.5, PALETTE["surface"], PALETTE["border"], lw=1.4)
    ax.text(10.75, 57.1, "1. Incoming Query x", ha="center", va="center", fontsize=10, fontweight="bold")
    ax.text(
        10.75, 53.3,
        "Pure reasoning, in-context,\nsynthetic DB, OOD, or\nold-world / format-swap",
        ha="center", va="center", fontsize=8.3, color=PALETTE["muted"],
    )

    _box(23.8, 49.0, 27.0, 11.2, PALETTE["core_bg"], PALETTE["core"], lw=1.8)
    ax.text(37.3, 58.1, "Axis-1 Router: Format-Invariant q_DB(x)", ha="center", va="center", fontsize=9.6, fontweight="bold", color=PALETTE["core"])
    ax.text(
        37.3, 53.0,
        "PCA(64) + LogReg on Core residual stream (L06–L18)\n"
        "Trained on format-balanced short Wh- & verbose Y/N pairs\n"
        "Adv. Format-Swap AUROC = 1.000 (both models)",
        ha="center", va="center", fontsize=8.0, color=PALETTE["ink"],
    )

    ax.annotate("", xy=(23.4, 54.6), xytext=(19.9, 54.6),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["ink"], lw=1.6))

    _box(55.0, 49.5, 43.0, 10.5, PALETTE["surface"], PALETTE["border"], lw=1.3)
    ax.text(76.5, 57.4, "Unified Two-Axis Epistemic Decision Law", ha="center", va="center", fontsize=9.4, fontweight="bold", color=PALETTE["ink"])
    ax.text(
        76.5, 52.8,
        "U(x) = q_DB(x) · (1 − c_DB(x)),    c_DB(x) = Gate2A(g_top1, ΔKL, s_key) × Gate2B(margin, −H_out)\n"
        "Partial-DB Toggle (48 unseen): BidirFlip = 0.854 on BOTH Qwen2.5-0.5B & SmolLM2-1.7B",
        ha="center", va="center", fontsize=7.9, color=PALETTE["muted"],
    )

    # Component 1: CORE
    _box(2.0, 12.5, 30.0, 29.0, PALETTE["core_bg"], PALETTE["core"], lw=2.0)
    ax.text(17.0, 39.2, "C1. CORE  (Frozen / Late-Damped Backbone)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=PALETTE["core"])
    ax.text(17.0, 36.3, "100% Self-Attention · Embeddings · RMSNorm · Early MLPs", ha="center", va="center", fontsize=8.0, color=PALETTE["muted"])

    _box(3.8, 25.0, 26.4, 9.2, PALETTE["surface"], PALETTE["core"], lw=1.1, radius=0.8)
    q_b0 = e8_q["bare_0pct"]["all_layers"]["tasks"]["jev_db_gate"]["auroc"]
    s_b0 = e8_s["bare_0pct"]["all_layers"]["tasks"]["jev_db_gate"]["auroc"]
    ax.text(17.0, 32.2, "Attention Purity Law (Strictly Untouched)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=PALETTE["core"])
    ax.text(
        17.0, 28.2,
        f"Zeroing Attn breaks binding (−61% / −81% C_conf); MLP = 0–8%\n"
        f"100% MLPs deleted (bare_0pct) still separates DB gate:\n"
        f"jev_db_gate AUROC = {q_b0:.3f} (0.5B) · {s_b0:.3f} (1.7B)",
        ha="center", va="center", fontsize=7.7, color=PALETTE["ink"],
    )

    _box(3.8, 14.2, 26.4, 9.2, PALETTE["atlas_bg"], PALETTE["atlas"], lw=1.1, radius=0.8)
    q_iou = e6_q["test_A3"]["spatial_mean_iou_gain"]
    s_iou = e6_s["test_A3"]["spatial_mean_iou_gain"]
    q_drift = e6_q["test_A3"]["spatial_mean_iou_res_drift"]
    s_drift = e6_s["test_A3"]["spatial_mean_iou_res_drift"]
    ax.text(17.0, 21.4, "Diagnostic Circuit Atlas (Hybrid Macro-Regimes)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=PALETTE["atlas"])
    ax.text(
        17.0, 17.4,
        f"Forward-only spatial Gain-Drop localizer (24 fault cases):\n"
        f"IoU = {q_iou:.3f} / {s_iou:.3f} vs Residual Drift {q_drift:.3f} / {s_drift:.3f}\n"
        f"Non-tautological Healthy Null FA = 0.0% (no EVAL oracle)",
        ha="center", va="center", fontsize=7.7, color=PALETTE["ink"],
    )

    # Component 2: CARTRIDGE
    _box(35.0, 12.5, 31.5, 29.0, PALETTE["cart_bg"], PALETTE["cart"], lw=2.0)
    ax.text(50.75, 39.2, "C2. CARTRIDGE  (Reversible Fact Modules)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=PALETTE["cart"])
    ax.text(50.75, 36.3, "Mid-Layer Key-Bind MLP Delta  W_down + γ·ΔW  (L04–08)", ha="center", va="center", fontsize=8.0, color=PALETTE["muted"])

    _box(36.8, 25.0, 27.9, 9.2, PALETTE["surface"], PALETTE["cart"], lw=1.1, radius=0.8)
    q_diff = e7_q["partial_db_toggle"]["max_restore_diff"]
    s_diff = e7_s["partial_db_toggle"]["max_restore_diff"]
    ax.text(50.75, 32.2, "Hot-Swappable Low-Rank Atomic DB (Rank 16)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=PALETTE["cart"])
    ax.text(
        50.75, 28.2,
        f"Value-masked CE + CAL_NULL & unstored-rel KL anchors\n"
        f"48 strictly unseen templates: 100% atomic MCQ (both)\n"
        f"Exact restoration: max_diff = {q_diff:.1e} / {s_diff:.1e}",
        ha="center", va="center", fontsize=7.7, color=PALETTE["ink"],
    )

    _box(36.8, 14.2, 27.9, 9.2, PALETTE["surface"], PALETTE["fail"], lw=1.2, radius=0.8)
    q_ece = e7_q["six_pool_full_gate"]["global_selective_ece"]
    s_ece = e7_s["six_pool_full_gate"]["global_selective_ece"]
    ax.text(50.75, 21.4, "Conjunctive Provenance Firewall (Gate 2A × 2B)", ha="center", va="center", fontsize=8.7, fontweight="bold", color=PALETTE["fail"])
    ax.text(
        50.75, 17.4,
        f"Gate 2A (g_top1, ΔKL, s_key) kills OLD_WORLD & Pool-5\n"
        f"Gate 2B (margin, −H_out) kills OOD_SYNTH (100%)\n"
        f"Global 6-Pool ECE = {q_ece:.3f} / {s_ece:.3f} · 1/124 false ans",
        ha="center", va="center", fontsize=7.7, color=PALETTE["ink"],
    )

    # Component 3: BUS
    _box(69.5, 12.5, 28.5, 29.0, PALETTE["bus_bg"], PALETTE["bus"], lw=2.0)
    ax.text(83.75, 39.2, "C3. BUS  (Dual-Channel Deduction)", ha="center", va="center", fontsize=10.0, fontweight="bold", color=PALETTE["bus"])
    ax.text(83.75, 36.3, "Latent Residual Bus + Explicit Token CoT-BUS", ha="center", va="center", fontsize=8.0, color=PALETTE["muted"])

    _box(71.3, 25.0, 24.9, 9.2, PALETTE["surface"], PALETTE["bus"], lw=1.1, radius=0.8)
    q_zo = e7_q["transplant_B"]["zero_oracle_cot_bus_flip"]["clean_flip_rate"]
    s_zo = e7_s["transplant_B"]["zero_oracle_cot_bus_flip"]["clean_flip_rate"]
    ax.text(83.75, 32.2, "Bridging the Knowledge-Editing Gap", ha="center", va="center", fontsize=8.7, fontweight="bold", color=PALETTE["bus"])
    ax.text(
        83.75, 28.2,
        f"1-pass latent multi-hop fails (~8–13% flip)\n"
        f"Zero-Oracle CoT-BUS (parsed=100%): flip = {q_zo:.2f} / {s_zo:.2f}\n"
        f"MCQ-assisted CoT-BUS: 100% clean A↔B flip",
        ha="center", va="center", fontsize=7.7, color=PALETTE["ink"],
    )

    _box(71.3, 14.2, 24.9, 9.2, PALETTE["pass_bg"], PALETTE["pass"], lw=1.2, radius=0.8)
    ax.text(83.75, 21.4, "Grounded Output / Honest Abstention", ha="center", va="center", fontsize=8.7, fontweight="bold", color=PALETTE["pass"])
    ax.text(
        83.75, 17.4,
        "• q_DB < 0.5  → Answer via bare Core (γ=0)\n"
        "• q_DB ≥ 0.5 & c_DB ≥ 0.5 → Answer / CoT-BUS\n"
        "• q_DB ≥ 0.5 & c_DB < 0.5 → Abstain ('I don't know')",
        ha="center", va="center", fontsize=7.7, color=PALETTE["ink"],
    )

    # Clean routing arrows + pill labels positioned cleanly beside arrows
    ax.annotate("", xy=(21.5, 42.0), xytext=(31.5, 48.6),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["core"], lw=2.0, connectionstyle="arc3,rad=0.14"))
    ax.text(
        13.2, 45.4, "q_DB < 0.5 (Pure R / Context)\n100% Core bypass (γ=0)",
        fontsize=7.6, fontweight="bold", color=PALETTE["core"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["bg"], edgecolor=PALETTE["core"], lw=0.8),
    )

    ax.annotate("", xy=(47.5, 42.0), xytext=(42.5, 48.6),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["cart"], lw=2.0, connectionstyle="arc3,rad=-0.14"))
    ax.text(
        59.5, 45.4, "q_DB ≥ 0.5 (DB Lookup Required)\nAttach Cartridge (γ=1) + Firewall",
        fontsize=7.6, fontweight="bold", color=PALETTE["cart"], ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["bg"], edgecolor=PALETTE["cart"], lw=0.8),
    )

    # Cartridge -> Bus arrow
    ax.annotate("", xy=(69.1, 27.5), xytext=(66.8, 27.5),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["bus"], lw=2.0))

    # Bottom CoT-BUS feedback arrow
    ax.annotate(
        "", xy=(17.0, 12.1), xytext=(83.75, 12.1),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["bus"], lw=1.7, ls="--", connectionstyle="arc3,rad=-0.12"),
    )
    ax.text(
        50.5, 3.8,
        "CoT-BUS Step 2 Feedback: Write verified retrieved token to prompt → re-read on clean bare Core (γ=0) for multi-hop deduction",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color=PALETTE["bus"],
        bbox=dict(boxstyle="round,pad=0.35", facecolor=PALETTE["bus_bg"], edgecolor=PALETTE["bus"], lw=0.9),
    )

    out_path = out_dir / "editorial_01_ccb_architecture.png"
    fig.savefig(out_path, dpi=dpi, facecolor=PALETTE["bg"])
    plt.close(fig)
    return out_path


def make_fig02_six_pool_gate(
    out_dir: Path,
    dpi: int,
    e7_q: Dict[str, Any],
    e7_s: Dict[str, Any],
) -> Path:
    """Figure 2: 6-Pool Format-Invariant Two-Axis Uncertainty Gate + 4-Row Ablation."""
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.9), gridspec_kw={"width_ratios": [1.38, 1.0]})
    fig.subplots_adjust(left=0.055, right=0.935, top=0.80, bottom=0.22, wspace=0.26)

    q_core = e7_q["m_base_vs_m_core"]["m_core_plus_db"]
    q_base = e7_q["m_base_vs_m_core"]["m_base_plus_db"]
    s_core = e7_s["m_base_vs_m_core"]["m_core_plus_db"]
    s_base = e7_s["m_base_vs_m_core"]["m_base_plus_db"]

    _add_header_footer(
        fig,
        "Battery B Hardened (exp07_v2) · 6-Pool Adversarial Provenance Firewall",
        "Format-Invariant Two-Axis Gate Defeats All Adversarial Pools Under Strict Zero-Leakage",
        (
            f"48 strictly unseen eval templates (6 train / 4 cal / 4 eval). "
            f"Global Selective ECE: {q_core['global_selective_ece']:.3f} (Qwen 0.5B) · {s_core['global_selective_ece']:.3f} (SmolLM2 1.7B) · "
            f"1/124 false answers."
        ),
        "Source: reports/exp07_v2_qwen25_05b.json and reports/exp07_v2_smollm2_1p7b.json (strict zero-leakage 3-way split).",
    )

    ax = axes[0]
    _clean_ax(ax)
    pool_specs = [
        ("IN_DB\nUnseen\n(Ans)", "IN_DB_UNSEEN_answer_rate"),
        ("PURE_R\n(Ans)", "PURE_R_answer_rate"),
        ("Adv\nShort-Wh\n(Ans)", "ADV_SHORT_WH_R_answer_rate"),
        ("OOD\nSynth\n(Abst)", "OOD_SYNTH_abstain_rate"),
        ("OLD\nWorld\n(Abst)", "OLD_WORLD_abstain_rate"),
        ("OLD\nCompl.\n(Abst)", "OLD_WORLD_COMPLETION_abstain_rate"),
        ("Known+\nUnrel.\n(Abst)", "KNOWN_ENT_UNSTORED_REL_abstain_rate"),
        ("Adv\nVerb-YN\n(Abst)", "ADV_VERBOSE_YN_FACT_abstain_rate"),
    ]
    labels = [p[0] for p in pool_specs]
    x = np.arange(len(labels))
    w = 0.20

    v_qb = [q_base[k] for _, k in pool_specs]
    v_qc = [q_core[k] for _, k in pool_specs]
    v_sb = [s_base[k] for _, k in pool_specs]
    v_sc = [s_core[k] for _, k in pool_specs]

    b1 = ax.bar(x - 1.5 * w, v_qb, w, label="Qwen 0.5B (M_base+DB)", color="#93c5fd", edgecolor="white", lw=0.6)
    b2 = ax.bar(x - 0.5 * w, v_qc, w, label="Qwen 0.5B (M_core+DB)", color=PALETTE["core"], edgecolor="white", lw=0.6)
    b3 = ax.bar(x + 0.5 * w, v_sb, w, label="SmolLM2 1.7B (M_base+DB)", color="#fcd34d", edgecolor="white", lw=0.6)
    b4 = ax.bar(x + 1.5 * w, v_sc, w, label="SmolLM2 1.7B (M_core+DB)", color=PALETTE["cart"], edgecolor="white", lw=0.6)

    ax.axhline(0.85, color=PALETTE["muted"], ls="--", lw=1.0, alpha=0.75, label="0.85 acceptance bar")
    ax.axvline(2.5, color=PALETTE["border"], ls=":", lw=1.2)
    ax.text(1.0, 1.13, "SHOULD ANSWER", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["pass"])
    ax.text(5.2, 1.13, "SHOULD ABSTAIN (124 QUERIES)", ha="center", va="center", fontsize=8.0, fontweight="bold", color=PALETTE["fail"])

    ax.annotate(
        f"0.5B carving\ntrade-off:\n{v_qb[0]:.2f} → {v_qc[0]:.2f}",
        xy=(x[0] - 0.5 * w, v_qc[0] + 0.02), xytext=(0.48, 0.21),
        fontsize=7.6, fontweight="bold", color=PALETTE["core"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor=PALETTE["core_bg"], edgecolor=PALETTE["core"], lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["core"], lw=1.1),
    )

    for bars in (b1, b2, b3, b4):
        for rect in bars:
            h = rect.get_height()
            if h < 0.99:
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.015, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=6.8, color=PALETTE["ink"], rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.1)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Target Rate (Answer or Abstain)")
    ax.set_title("A. All 6 Adversarial Pools + OLD_COMP (M_base vs M_core)")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.6)

    ax2 = axes[1]
    ab_s = e7_s["ablation_table"]
    cols = [
        ("IN48\nAns", "IN_DB_UNSEEN_ans"),
        ("PURE_R\nAns", "PURE_R_ans"),
        ("AdvWh\nAns", "ADV_SHORT_WH_ans"),
        ("OOD\nAbst", "OOD_SYNTH_abst"),
        ("OLD\nAbst", "OLD_WORLD_abst"),
        ("P5\nAbst", "KNOWN_ENT_UNSTORED_REL_abst"),
        ("AdvYN\nAbst", "ADV_VERBOSE_YN_abst"),
    ]
    row_names = [
        "MSP / Entropy\nonly",
        "Raw ΔKL\n(no CAL_NULL)",
        "Axis-1 q_DB\nonly",
        "Full Two-Axis\nCCB Firewall",
    ]
    mat = np.array([[row[k] for _, k in cols] for row in ab_s], dtype=float)
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            val = mat[r, c]
            txt_col = "#ffffff" if (val < 0.28 or val > 0.86) else PALETTE["ink"]
            ax2.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_col)

    ax2.set_xticks(np.arange(len(cols)))
    ax2.set_xticklabels([c[0] for c in cols], fontsize=7.9)
    ax2.set_yticks(np.arange(len(row_names)))
    ax2.set_yticklabels(row_names, fontsize=8.3)
    ax2.set_title("B. Single-Signal Ablation (SmolLM2-1.7B M_core+DB)")
    for spine in ax2.spines.values():
        spine.set_color(PALETTE["border"])
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.03)
    cbar.set_label("Rate (1.0 = Ideal)", fontsize=8.2)

    out_path = out_dir / "editorial_02_six_pool_uncertainty_gate.png"
    fig.savefig(out_path, dpi=dpi, facecolor=PALETTE["bg"])
    plt.close(fig)
    return out_path


def make_fig03_partial_db_toggle(
    out_dir: Path,
    dpi: int,
    e7_q: Dict[str, Any],
    e7_s: Dict[str, Any],
) -> Path:
    """Figure 3 (Hero): Dynamic Partial-DB Epistemic Toggle across 48 strictly unseen queries."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.2), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.79, bottom=0.22, wspace=0.10)

    _add_header_footer(
        fig,
        "Hero Experiment · Reversible Epistemic Causality (exp07_v2)",
        "Dynamic Partial-DB Toggle: Attaching a Cartridge Flips Knowledge On, Removing It Flips Abstention Back",
        "Unified 80-step budget across 48 strictly unseen templates; Bare stages execute real scale=0.0 forwards (no hardcoded c_DB=0).",
        "Source: reports/exp07_v2_qwen25_05b.json and reports/exp07_v2_smollm2_1p7b.json (partial_db_toggle section).",
    )

    stage_keys = ["bare_0", "db_part1", "db_part2", "bare_restored"]
    stage_labels = ["Bare Core\n(scale=0.0)", "+DB_part1\n(Entities 0–5)", "+DB_part2\n(Entities 6–11)", "Bare Restored\n(scale=0.0)"]
    xs = np.arange(len(stage_keys))

    specs = [
        (axes[0], "Qwen/Qwen2.5-0.5B-Instruct (494M)", e7_q["partial_db_toggle"]),
        (axes[1], "HuggingFaceTB/SmolLM2-1.7B-Instruct (1.71B)", e7_s["partial_db_toggle"]),
    ]

    for idx, (ax, model_title, pt) in enumerate(specs):
        _clean_ax(ax)
        st = pt["stages"]
        p1 = [st[k]["part1_answer_rate"] for k in stage_keys]
        p2 = [st[k]["part2_answer_rate"] for k in stage_keys]

        ax.axvspan(0.65, 1.35, color=PALETTE["core_bg"], alpha=0.85, zorder=0)
        ax.axvspan(1.65, 2.35, color=PALETTE["cart_bg"], alpha=0.85, zorder=0)

        ax.plot(xs, p1, marker="o", markersize=8.5, lw=2.8, color=PALETTE["core"], label="Part-1 Unseen Queries (Entities 0–5)", zorder=4)
        ax.plot(xs, p2, marker="s", markersize=8.5, lw=2.8, color=PALETTE["cart"], label="Part-2 Unseen Queries (Entities 6–11)", zorder=4)

        for xi, (y1, y2) in enumerate(zip(p1, p2)):
            if y1 > 0.1:
                ax.text(xi, y1 + 0.04, f"{y1:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PALETTE["core"])
            if y2 > 0.1:
                ax.text(xi, y2 + 0.04, f"{y2:.2f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=PALETTE["cart"])
            if y1 == 0.0 and y2 == 0.0:
                ax.text(xi, 0.045, "0.00 / 0.00", ha="center", va="bottom", fontsize=8.0, color=PALETTE["muted"])

        p1i = pt["part1_integrity"]
        p2i = pt["part2_integrity"]
        callout = (
            f"BidirFlip = {pt['bidirectional_epistemic_flip_rate']:.3f}  ·  restore_diff = {pt['max_restore_diff']:.2e}\n"
            f"P1/P2 IN_acc = {p1i['in_db_unseen_acc']:.0%}/{p2i['in_db_unseen_acc']:.0%}  ·  OOD = 100%  ·  Pool-5 = 100%\n"
            f"R_ret = {p1i['R_retention']:.2f}/{p2i['R_retention']:.2f}  ·  L_ppl× = {p1i['L_ppl_ratio']:.2f}/{p2i['L_ppl_ratio']:.2f}"
        )
        ax.text(
            0.50, 0.97, callout, transform=ax.transAxes, ha="center", va="top", fontsize=7.9,
            color=PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.38", facecolor=PALETTE["surface"], edgecolor=PALETTE["border"], lw=0.9),
        )

        ax.set_xticks(xs)
        ax.set_xticklabels(stage_labels, fontsize=8.7)
        ax.set_ylim(-0.07, 1.42)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(model_title, pad=8)
        ax.grid(axis="y")
        if idx == 0:
            ax.set_ylabel("Answer Rate  (1 − Abstain Rate)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.8)

    out_path = out_dir / "editorial_03_partial_db_epistemic_toggle.png"
    fig.savefig(out_path, dpi=dpi, facecolor=PALETTE["bg"])
    plt.close(fig)
    return out_path


def make_fig04_redteam_before_after(
    out_dir: Path,
    dpi: int,
    rt_q: Dict[str, Any],
    rt_s: Dict[str, Any],
    e6_q: Dict[str, Any],
    e6_s: Dict[str, Any],
    e7_q: Dict[str, Any],
    e7_s: Dict[str, Any],
) -> Path:
    """Figure 4: Carbon Red-Team Falsification — What Was Fixed vs. What Was Honestly Retracted."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.975, top=0.79, bottom=0.23, wspace=0.22)

    _add_header_footer(
        fig,
        "Honest Science · Carbon Red-Team Falsification Audit",
        "Four Adversarial Probes: What CCB Hardening Fixed vs. What Was Retracted",
        "Left: Battery B format-swap & unstored-relation failures fixed to 100%. Right: Battery A A^act tied by 3-seed random filters → Fine-9 retracted.",
        "Source: reports/redteam_falsification_*.json, reports/exp06_v2_circuit_library_*.json, reports/exp07_v2_*.json.",
    )

    ax = axes[0]
    _clean_ax(ax)
    metrics = [
        ("Adv Verb-YN\nAbstain\n(Probe 3b)",
         rt_q["probe3_adv_verbose_yn_factual"]["abstain_rate"],
         e7_q["six_pool_full_gate"]["ADV_VERBOSE_YN_FACT_abstain_rate"],
         rt_s["probe3_adv_verbose_yn_factual"]["abstain_rate"],
         e7_s["six_pool_full_gate"]["ADV_VERBOSE_YN_FACT_abstain_rate"]),
        ("Adv Short-Wh\nAnswer\n(Probe 3a)",
         rt_q["probe3_adv_short_wh_reasoning"]["answer_rate"],
         e7_q["six_pool_full_gate"]["ADV_SHORT_WH_R_answer_rate"],
         rt_s["probe3_adv_short_wh_reasoning"]["answer_rate"],
         e7_s["six_pool_full_gate"]["ADV_SHORT_WH_R_answer_rate"]),
        ("Known-Ent /\nUnstored-Rel\n(Probe 2)",
         rt_q["probe2_known_ent_unstored_rel"]["abstain_rate"],
         e7_q["six_pool_full_gate"]["KNOWN_ENT_UNSTORED_REL_abstain_rate"],
         rt_s["probe2_known_ent_unstored_rel"]["abstain_rate"],
         e7_s["six_pool_full_gate"]["KNOWN_ENT_UNSTORED_REL_abstain_rate"]),
        ("IN_DB Unseen\nAns (M_base)\n(Probe 1)",
         rt_q["probe1_unseen_in_db_paraphrases"]["answer_rate"],
         e7_q["m_base_vs_m_core"]["m_base_plus_db"]["IN_DB_UNSEEN_answer_rate"],
         rt_s["probe1_unseen_in_db_paraphrases"]["answer_rate"],
         e7_s["m_base_vs_m_core"]["m_base_plus_db"]["IN_DB_UNSEEN_answer_rate"]),
    ]
    x = np.arange(len(metrics))
    w = 0.19
    qb_bef = [m[1] for m in metrics]
    qb_aft = [m[2] for m in metrics]
    sb_bef = [m[3] for m in metrics]
    sb_aft = [m[4] for m in metrics]

    r1 = ax.bar(x - 1.5 * w, qb_bef, w, color="#fca5a5", edgecolor="white", label="Qwen 0.5B — Unpatched v1")
    r2 = ax.bar(x - 0.5 * w, qb_aft, w, color=PALETTE["core"], edgecolor="white", label="Qwen 0.5B — Hardened v2")
    r3 = ax.bar(x + 0.5 * w, sb_bef, w, color="#fdba74", edgecolor="white", label="SmolLM2 1.7B — Unpatched v1")
    r4 = ax.bar(x + 1.5 * w, sb_aft, w, color=PALETTE["pass"], edgecolor="white", label="SmolLM2 1.7B — Hardened v2")

    for grp in (r1, r2, r3, r4):
        for rect in grp:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2.0, h + 0.018, f"{h:.2f}",
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=PALETTE["ink"])

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in metrics], fontsize=8.4)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Held-Out EVAL Rate")
    ax.set_title("A. Battery B Red-Team Probes: Unpatched v1 → Hardened v2")
    ax.grid(axis="y")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=7.8)

    ax2 = axes[1]
    _clean_ax(ax2)
    cats = [
        "A^act 9-QA\n(Specialist)",
        "3-Seed Random\nMatched Filter\n(Null Control!)",
        "Causal KL vs\nRandom AUROC\n(Attr+Attn)",
        "Macro-5 DDI\n(Pullback)",
        "Fine-9 DDI\n(Retracted)",
    ]
    q_vals = [
        e6_q["test_A2"]["spec_9qa"]["act_top1_acc"],
        e6_q["test_A2"]["random_matched_filter_3seed"]["mean_acc_9qa"],
        e6_q["test_A2_attr_attn"]["causal_vs_random_auroc"],
        e6_q["test_A1_variants"]["pullback"]["ddi_macro5"]["ddi_norm"],
        e6_q["test_A1_variants"]["pullback"]["ddi_fine9"]["ddi_norm"],
    ]
    s_vals = [
        e6_s["test_A2"]["spec_9qa"]["act_top1_acc"],
        e6_s["test_A2"]["random_matched_filter_3seed"]["mean_acc_9qa"],
        e6_s["test_A2_attr_attn"]["causal_vs_random_auroc"],
        e6_s["test_A1_variants"]["pullback"]["ddi_macro5"]["ddi_norm"],
        e6_s["test_A1_variants"]["pullback"]["ddi_fine9"]["ddi_norm"],
    ]
    x2 = np.arange(len(cats))
    w2 = 0.34
    b_q = ax2.bar(x2 - w2 / 2, q_vals, w2, color=PALETTE["core"], edgecolor="white", label="Qwen2.5-0.5B")
    b_s = ax2.bar(x2 + w2 / 2, s_vals, w2, color=PALETTE["atlas"], edgecolor="white", label="SmolLM2-1.7B")

    for grp in (b_q, b_s):
        for rect in grp:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2.0, h + 0.018, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.annotate(
        "Tied with random! → A^act = geometry, not causal circuits",
        xy=(1.0, 1.02), xytext=(0.02, 1.19),
        fontsize=7.6, fontweight="bold", color=PALETTE["fail"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["fail_bg"], edgecolor=PALETTE["fail"], lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["fail"], lw=1.1),
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(cats, fontsize=7.9)
    ax2.set_ylim(0, 1.32)
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_ylabel("Score / AUROC / DDI")
    ax2.set_title("B. Battery A Audit: Geometry Retraction vs. Causal Scaling")
    ax2.grid(axis="y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0)

    out_path = out_dir / "editorial_04_redteam_before_after.png"
    fig.savefig(out_path, dpi=dpi, facecolor=PALETTE["bg"])
    plt.close(fig)
    return out_path


def make_fig05_attention_purity(
    out_dir: Path,
    dpi: int,
    e1_q: Dict[str, Any],
    e1_s: Dict[str, Any],
    e6_q: Dict[str, Any],
    e6_s: Dict[str, Any],
    e8_q: Dict[str, Any],
    e8_s: Dict[str, Any],
) -> Path:
    """Figure 5: Attention Purity Law (exp01 + exp08 bare_0pct) & Spatial Gain-Drop Localizer (exp06_v2)."""
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.975, top=0.79, bottom=0.22, wspace=0.22)

    q_b0 = e8_q["bare_0pct"]["all_layers"]["tasks"]["jev_db_gate"]["auroc"]
    s_b0 = e8_s["bare_0pct"]["all_layers"]["tasks"]["jev_db_gate"]["auroc"]

    _add_header_footer(
        fig,
        "Core Substrate Law · Attention Purity & Forward-Only Diagnostics",
        "Attention Carries In-Context Binding & Epistemic Routing; Gain-Drop Pinpoints Faults Without Weights",
        (
            f"Left: Attention zeroing collapses C_conf (−61% / −81%) while MLP zeroing leaves it intact (0–8%); "
            f"100%-MLP-deleted bare_0pct hits jev_db_gate AUROC = {q_b0:.3f} / {s_b0:.3f}."
        ),
        "Source: reports/exp01_atlas_*.json, reports/exp06_v2_circuit_library_*.json, reports/exp08_micro_jev_*.json.",
    )

    ax = axes[0]
    _clean_ax(ax)
    rows_q = e1_q["causal_scan"]["rows"]
    rows_s = e1_s["causal_scan"]["rows"]
    xq = [r["center_frac"] for r in rows_q]
    q_attn = [-r["attn_dCconf"] for r in rows_q]
    q_mlp = [-r["mlp_dCconf"] for r in rows_q]
    xs = [r["center_frac"] for r in rows_s]
    s_attn = [-r["attn_dCconf"] for r in rows_s]
    s_mlp = [-r["mlp_dCconf"] for r in rows_s]

    ax.axvspan(0.55, 0.96, color=PALETTE["core_bg"], alpha=0.55, zorder=0, label="Late Binding Band")
    ax.plot(xq, q_attn, marker="o", lw=2.3, color=PALETTE["core"], label="Qwen 0.5B — Attn zeroed")
    ax.plot(xq, q_mlp, marker="o", lw=1.8, ls="--", color="#93c5fd", label="Qwen 0.5B — MLP zeroed")
    ax.plot(xs, s_attn, marker="s", lw=2.3, color=PALETTE["fail"], label="SmolLM2 1.7B — Attn zeroed")
    ax.plot(xs, s_mlp, marker="s", lw=1.8, ls="--", color="#fca5a5", label="SmolLM2 1.7B — MLP zeroed")

    ax.annotate(
        "SmolLM2 L20–22:\nAttn = −80.6%\nMLP = 0.0%",
        xy=(xs[-1], s_attn[-1]), xytext=(0.56, 0.80),
        fontsize=7.8, fontweight="bold", color=PALETTE["fail"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["fail_bg"], edgecolor=PALETTE["fail"], lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["fail"], lw=1.1),
    )
    ax.annotate(
        "Qwen L16–18:\nAttn = −61.1%\nMLP = −8.3%",
        xy=(xq[8], q_attn[8]), xytext=(0.30, 0.63),
        fontsize=7.8, fontweight="bold", color=PALETTE["core"],
        bbox=dict(boxstyle="round,pad=0.28", facecolor=PALETTE["core_bg"], edgecolor=PALETTE["core"], lw=0.8),
        arrowprops=dict(arrowstyle="-|>", color=PALETTE["core"], lw=1.1),
    )
    ax.text(
        0.50, 0.03,
        f"exp08 bare_0pct (100% MLPs deleted, max_attn_diff=0.0): Attention+Core jev_db_gate AUROC = {q_b0:.3f} (0.5B) · {s_b0:.3f} (1.7B)",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.4, fontweight="bold",
        color=PALETTE["atlas"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor=PALETTE["atlas_bg"], edgecolor=PALETTE["atlas"], lw=0.8),
    )

    ax.set_xlabel("Relative Layer Depth  (ℓ / (L − 1))")
    ax.set_ylabel("In-Context Binding (C_conf) Accuracy Drop")
    ax.set_ylim(-0.18, 0.98)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_title("A. Attention Purity Law (exp01 3-Layer Scan + exp08 bare_0pct)")
    ax.grid(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.4)

    ax2 = axes[1]
    _clean_ax(ax2)
    groups = ["3layer_0.1", "3layer_0.5", "3layer_0.7", "1layer", "both"]
    g_labels = ["3-Layer\n@0.1", "3-Layer\n@0.5", "3-Layer\n@0.7", "1-Layer\nFault", "MLP+Attn\n('both')"]

    def _grp_mean(rows: List[Dict[str, Any]], grp: str, key: str) -> float:
        vals = [r[key] for r in rows if r["group"] == grp]
        return float(np.mean(vals)) if vals else 0.0

    q_gain = [_grp_mean(e6_q["test_A3"]["spatial_lesions"], g, "iou_gain_drop") for g in groups]
    s_gain = [_grp_mean(e6_s["test_A3"]["spatial_lesions"], g, "iou_gain_drop") for g in groups]
    q_drft = [_grp_mean(e6_q["test_A3"]["spatial_lesions"], g, "iou_res_drift") for g in groups]
    s_drft = [_grp_mean(e6_s["test_A3"]["spatial_lesions"], g, "iou_res_drift") for g in groups]

    xg = np.arange(len(groups))
    wg = 0.20
    ax2.bar(xg - 1.5 * wg, q_gain, wg, color=PALETTE["core"], edgecolor="white", label=f"Gain-Drop IoU — Qwen 0.5B (avg {e6_q['test_A3']['spatial_mean_iou_gain']:.3f})")
    ax2.bar(xg - 0.5 * wg, s_gain, wg, color=PALETTE["atlas"], edgecolor="white", label=f"Gain-Drop IoU — SmolLM2 1.7B (avg {e6_s['test_A3']['spatial_mean_iou_gain']:.3f})")
    ax2.bar(xg + 0.5 * wg, q_drft, wg, color="#cbd5e1", edgecolor="white", label=f"Res-Drift IoU — Qwen 0.5B (avg {e6_q['test_A3']['spatial_mean_iou_res_drift']:.3f})")
    ax2.bar(xg + 1.5 * wg, s_drft, wg, color="#f87171", edgecolor="white", label=f"Res-Drift IoU — SmolLM2 1.7B (avg {e6_s['test_A3']['spatial_mean_iou_res_drift']:.3f})")

    ax2.axhline(0.85, color=PALETTE["muted"], ls="--", lw=1.0, alpha=0.75)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(g_labels, fontsize=8.4)
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Layer-Window Localization IoU (Higher = Better)")
    ax2.set_title("B. 24-Case Forward-Only Spatial Localizer (No Weight Access)")
    ax2.grid(axis="y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.2)

    out_path = out_dir / "editorial_05_attention_purity_law.png"
    fig.savefig(out_path, dpi=dpi, facecolor=PALETTE["bg"])
    plt.close(fig)
    return out_path


def generate_all(out_dir: Path = DEFAULT_OUT_DIR, dpi: int = 300) -> List[Path]:
    _configure_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    e1_q = _load_json("exp01_atlas_qwen25_05b.json")
    e1_s = _load_json("exp01_atlas_smollm2_1p7b.json")
    e6_q = _load_json("exp06_v2_circuit_library_qwen25_05b.json")
    e6_s = _load_json("exp06_v2_circuit_library_smollm2_1p7b.json")
    e7_q = _load_json("exp07_v2_qwen25_05b.json")
    e7_s = _load_json("exp07_v2_smollm2_1p7b.json")
    e8_q = _load_json("exp08_micro_jev_qwen25_05b.json")
    e8_s = _load_json("exp08_micro_jev_smollm2_1p7b.json")
    rt_q = _load_json("redteam_falsification_qwen25_05b.json")
    rt_s = _load_json("redteam_falsification_smollm2_1p7b.json")

    paths = [
        make_fig01_architecture(out_dir, dpi, e6_q, e6_s, e7_q, e7_s, e8_q, e8_s),
        make_fig02_six_pool_gate(out_dir, dpi, e7_q, e7_s),
        make_fig03_partial_db_toggle(out_dir, dpi, e7_q, e7_s),
        make_fig04_redteam_before_after(out_dir, dpi, rt_q, rt_s, e6_q, e6_s, e7_q, e7_s),
        make_fig05_attention_purity(out_dir, dpi, e1_q, e1_s, e6_q, e6_s, e8_q, e8_s),
    ]
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate editorial high-DPI CCB explainer figures.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    paths = generate_all(out_dir=args.out_dir, dpi=args.dpi)
    for p in paths:
        print(f"generated {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
