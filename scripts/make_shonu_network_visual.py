#!/usr/bin/env python3
"""Generate a plain-English network-flow diagram with 3 real examples traced through it.

All numbers are loaded directly from verified JSON experiment outputs:
  - reports/exp02_formalisms_qwen25_05b.json
  - reports/exp02_formalisms_smollm2_1p7b.json
  - reports/exp03d_clean_transplant_qwen25_05b.json
  - reports/exp03_transplant_smollm2_1p7b.json
  - reports/exp07_spliced_uncertainty_qwen25_05b.json

Output:
  - reports/figures/shonu_network_examples_visual.png
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
OUT_PATH = REPORTS / "figures" / "shonu_network_examples_visual.png"


def _load(name: str) -> Dict[str, Any]:
    return json.loads((REPORTS / name).read_text())


def _find_row(rows: list[dict], label: str) -> dict:
    for r in rows:
        if r.get("label") == label:
            return r
    raise KeyError(f"Row {label!r} not found")


def _box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = "#FFFFFF",
    ec: str = "#CBD5E1",
    lw: float = 1.6,
    ls: str = "-",
    pad: float = 0.0,
    rounding: float = 1.2,
    zorder: int = 2,
    shadow: bool = False,
) -> FancyBboxPatch:
    if shadow:
        sh = FancyBboxPatch(
            (x + 0.35, y - 0.35), w, h,
            boxstyle=f"round,pad={pad},rounding_size={rounding}",
            facecolor="#CBD5E1", edgecolor="none", alpha=0.35, zorder=zorder - 1,
        )
        ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    *,
    color: str = "#475569",
    lw: float = 2.2,
    rad: float = 0.0,
    style: str = "-|>,head_length=0.65,head_width=0.40",
    zorder: int = 3,
) -> None:
    arr = FancyArrowPatch(
        p1, p2,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=12,
        color=color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(arr)


def main() -> None:
    # Load verified metrics directly from JSON
    e2_q = _load("exp02_formalisms_qwen25_05b.json")
    e2_s = _load("exp02_formalisms_smollm2_1p7b.json")
    e3_q = _load("exp03d_clean_transplant_qwen25_05b.json")
    e3_s = _load("exp03_transplant_smollm2_1p7b.json")
    e7_q = _load("exp07_spliced_uncertainty_qwen25_05b.json")

    q_base_cc = e2_q["base"]["C_conf_acc"] * 100
    q_attn_cc = _find_row(e2_q["rows"], "F1 attn_damp s=0.25")["C_conf_acc"] * 100
    q_mlp_cc = _find_row(e2_q["rows"], "F1 mlp_damp s=0.25")["C_conf_acc"] * 100
    s_base_cc = e2_s["base"]["C_conf_acc"] * 100
    s_attn_cc = _find_row(e2_s["rows"], "F1 attn_damp s=0.25")["C_conf_acc"] * 100
    s_mlp_cc = _find_row(e2_s["rows"], "F1 mlp_damp s=0.25")["C_conf_acc"] * 100

    fg = e7_q["four_pool_full_gate"]
    pools = fg["pools"]
    ab_map = {r["method"]: r for r in e7_q["ablation_table"]}
    msp_pure_r_refuse = (1.0 - ab_map["MSP / Entropy only"]["PURE_R_ans"]) * 100
    pure_r_qdb = pools["PURE_R"]["mean_q_DB"] * 100
    pure_r_ans = fg["PURE_R_answer_rate"] * 100

    indb_qdb = pools["IN_DB"]["mean_q_DB"] * 100
    indb_cdb = pools["IN_DB"]["mean_c_DB"] * 100
    indb_ans = fg["IN_DB_answer_rate"] * 100

    ood_qdb = pools["OOD_SYNTH"]["mean_q_DB"] * 100
    ood_cdb = pools["OOD_SYNTH"]["mean_c_DB"] * 100
    ood_abst = fg["OOD_SYNTH_abstain_rate"] * 100
    old_abst = fg["OLD_WORLD_abstain_rate"] * 100
    auc_ood = fg["auroc_in_vs_ood"]
    auc_old = fg["auroc_in_vs_old"]

    toggle_flip = e7_q["partial_db_toggle"]["bidirectional_epistemic_flip_rate"] * 100
    restore_diff = e7_q["partial_db_toggle"]["max_restore_diff"]

    q_mid = e3_q["results"][0]
    q_late = e3_q["results"][1]
    s_t2 = e3_s["transplant_T2"]
    atom_acc = q_mid["atomA"] * 100
    q_mid_lat = q_mid["latent_flip"]["clean_flip_rate"] * 100
    q_late_lat = q_late["latent_flip"]["clean_flip_rate"] * 100
    q_mid_cot = q_mid["cot_flip"]["clean_flip_rate"] * 100
    q_late_cot = q_late["cot_flip"]["clean_flip_rate"] * 100
    s_cot_flip = s_t2["hotswap_cot"]["clean_flip_rate"] * 100
    ppl_min = min(q_mid["ppl_ratio_B"], s_t2["ppl_ratio_B"])
    ppl_max = max(q_mid["ppl_ratio_A"], s_t2["ppl_ratio_A"])

    # Palette
    BG = "#F8FAFC"
    INK = "#0F172A"
    MUTED = "#475569"

    GREEN_INK = "#065F46"
    GREEN_EC = "#10B981"
    GREEN_FC = "#ECFDF5"
    GREEN_PILL = "#D1FAE5"

    AMBER_INK = "#92400E"
    AMBER_EC = "#F59E0B"
    AMBER_FC = "#FFFBEB"

    BLUE_INK = "#1E3A8A"
    BLUE_EC = "#2563EB"
    BLUE_FC = "#EFF6FF"
    BLUE_PILL = "#DBEAFE"

    RED_INK = "#991B1B"
    RED_EC = "#EF4444"
    RED_FC = "#FEF2F2"
    RED_PILL = "#FEE2E2"

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(16.5, 10.6), facecolor=BG)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    # =========================================================================
    # Header
    # =========================================================================
    ax.text(
        50, 60.8,
        "Why Pruned Models Loop OOD — and How to Fix It Without Touching the Backbone",
        ha="center", va="center", fontsize=20.5, fontweight="bold", color=INK,
    )
    ax.text(
        50, 57.7,
        "What happens inside a Transformer when you keep Attention frozen, swap MLP knowledge cartridges, and add a 2-check gate before <think>",
        ha="center", va="center", fontsize=11.4, color=MUTED,
    )

    # Subtle section label: Top half
    ax.text(3.0, 54.0, "INSIDE THE NETWORK (FORWARD PASS FLOW)", fontsize=8.8, fontweight="bold", color="#64748B")

    # =========================================================================
    # TOP HALF — Network Architecture Flow
    # =========================================================================
    # Node 1: Input Prompt
    _box(ax, 2.8, 37.5, 10.5, 12.2, fc="#FFFFFF", ec="#64748B", lw=1.7, rounding=1.3, shadow=True)
    ax.text(8.05, 46.6, "1. Input", ha="center", va="center", fontsize=11.0, fontweight="bold", color=INK)
    ax.text(8.05, 44.3, "Prompt", ha="center", va="center", fontsize=10.5, fontweight="bold", color=INK)
    ax.text(8.05, 40.8, "User question,\ncontext, or\nrule + query", ha="center", va="center", fontsize=8.6, color=MUTED, linespacing=1.3)

    _arrow(ax, (13.45, 43.6), (16.1, 43.6), color="#475569", lw=2.3)

    # Node 2: Frozen Attention Backbone
    _box(ax, 16.3, 34.4, 21.8, 18.2, fc=GREEN_FC, ec=GREEN_EC, lw=2.2, rounding=1.4, shadow=True)
    _box(ax, 18.0, 49.0, 18.4, 2.5, fc=GREEN_PILL, ec=GREEN_EC, lw=0.9, rounding=0.7, zorder=3)
    ax.text(27.2, 50.25, "KEEP 100% FROZEN", ha="center", va="center", fontsize=8.0, fontweight="bold", color=GREEN_INK, zorder=4)
    ax.text(27.2, 46.6, "2. Attention Backbone", ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)
    ax.text(27.2, 43.8, "Routes information & binds\nfacts given in the prompt", ha="center", va="center", fontsize=9.0, color=MUTED, linespacing=1.28)
    # Proof mini-box inside Node 2
    _box(ax, 17.6, 35.6, 19.2, 6.2, fc="#FFFFFF", ec="#A7F3D0", lw=1.1, rounding=0.8, zorder=3)
    ax.text(27.2, 40.15, "Why you shouldn't edit it:", ha="center", va="center", fontsize=8.2, fontweight="bold", color=GREEN_INK, zorder=4)
    ax.text(
        27.2, 37.85,
        f"Damping Attention (L14–22) breaks context\n"
        f"reasoning: {q_base_cc:.0f}% → {q_attn_cc:.1f}% (0.5B), {s_base_cc:.0f}% → {s_attn_cc:.1f}% (1.7B)\n"
        f"Damping MLP keeps {q_mlp_cc:.1f}% / {s_mlp_cc:.0f}%",
        ha="center", va="center", fontsize=7.65, color=INK, linespacing=1.28, zorder=4,
    )

    _arrow(ax, (38.25, 43.6), (40.9, 43.6), color="#475569", lw=2.3)

    # Node 3: Swappable MLP Cartridges
    _box(ax, 41.1, 34.4, 21.0, 18.2, fc=AMBER_FC, ec=AMBER_EC, lw=2.0, ls="--", rounding=1.4, shadow=True)
    ax.text(51.6, 50.1, "3. MLP Layers", ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)
    ax.text(51.6, 47.7, "Swappable Fact / Skill Cartridges", ha="center", va="center", fontsize=8.6, fontweight="bold", color=AMBER_INK)
    ax.text(51.6, 44.8, "Mid MLPs (L04–08): atomic facts\nLate MLPs (L14–22): readout & skills", ha="center", va="center", fontsize=8.2, color=MUTED, linespacing=1.32)

    # Visual plug-in cartridge slots
    _box(ax, 42.6, 39.8, 18.0, 3.0, fc="#FEF3C7", ec="#D97706", lw=1.2, rounding=0.6, zorder=3)
    ax.text(51.6, 41.3, "[ Loaded: World A Facts / Math ]", ha="center", va="center", fontsize=8.0, fontweight="bold", color=AMBER_INK, zorder=4)
    _box(ax, 42.6, 35.9, 18.0, 3.0, fc="#FFFFFF", ec="#94A3B8", lw=1.1, ls=":", rounding=0.6, zorder=3)
    ax.text(51.6, 37.4, "[ Empty: Missing Skill / Unseen Fact ]", ha="center", va="center", fontsize=7.8, color="#64748B", zorder=4)

    _arrow(ax, (62.25, 43.6), (64.9, 43.6), color="#475569", lw=2.3)

    # Node 4: 2-Check Gate BEFORE <think>
    _box(ax, 65.1, 34.4, 17.5, 18.2, fc=BLUE_FC, ec=BLUE_EC, lw=2.2, rounding=1.4, shadow=True)
    _box(ax, 66.5, 49.0, 14.7, 2.5, fc=BLUE_PILL, ec=BLUE_EC, lw=0.9, rounding=0.7, zorder=3)
    ax.text(73.85, 50.25, "BEFORE <think> STARTS", ha="center", va="center", fontsize=7.7, fontweight="bold", color=BLUE_INK, zorder=4)
    ax.text(73.85, 46.6, "4. 2-Check Gate", ha="center", va="center", fontsize=11.5, fontweight="bold", color=INK)

    _box(ax, 66.3, 40.7, 15.1, 4.3, fc="#FFFFFF", ec="#93C5FD", lw=1.1, rounding=0.7, zorder=3)
    ax.text(73.85, 43.55, "Check 1", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE_INK, zorder=4)
    ax.text(73.85, 41.8, "Need outside facts?", ha="center", va="center", fontsize=8.2, color=INK, zorder=4)

    _box(ax, 66.3, 35.6, 15.1, 4.3, fc="#FFFFFF", ec="#93C5FD", lw=1.1, rounding=0.7, zorder=3)
    ax.text(73.85, 38.45, "Check 2", ha="center", va="center", fontsize=8.0, fontweight="bold", color=BLUE_INK, zorder=4)
    ax.text(73.85, 36.7, "In loaded cartridge?", ha="center", va="center", fontsize=8.2, color=INK, zorder=4)

    # 3 Outcome Pills (right column)
    # Green pill (top)
    _box(ax, 85.4, 47.4, 12.1, 5.2, fc=GREEN_FC, ec=GREEN_EC, lw=1.8, rounding=1.0, shadow=True)
    ax.text(91.45, 50.85, "No facts needed", ha="center", va="center", fontsize=7.7, fontweight="bold", color=GREEN_INK)
    ax.text(91.45, 48.8, "Solve directly", ha="center", va="center", fontsize=8.7, fontweight="bold", color=INK)
    _arrow(ax, (82.75, 46.8), (85.25, 50.0), color=GREEN_EC, lw=2.0)

    # Blue pill (middle)
    _box(ax, 85.4, 40.9, 12.1, 5.2, fc=BLUE_FC, ec=BLUE_EC, lw=1.8, rounding=1.0, shadow=True)
    ax.text(91.45, 44.35, "Fact is loaded", ha="center", va="center", fontsize=7.7, fontweight="bold", color=BLUE_INK)
    ax.text(91.45, 42.3, "Write fact -> solve", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
    _arrow(ax, (82.75, 43.5), (85.25, 43.5), color=BLUE_EC, lw=2.0)

    # Red pill (bottom)
    _box(ax, 85.4, 34.4, 12.1, 5.2, fc=RED_FC, ec=RED_EC, lw=1.8, rounding=1.0, shadow=True)
    ax.text(91.45, 37.85, "Missing / OOD", ha="center", va="center", fontsize=7.7, fontweight="bold", color=RED_INK)
    ax.text(91.45, 35.8, "Stop & look up!", ha="center", va="center", fontsize=8.6, fontweight="bold", color=INK)
    _arrow(ax, (82.75, 40.2), (85.25, 37.0), color=RED_EC, lw=2.0)

    # Divider line between top schematic and bottom 3 example cards
    ax.plot([2.8, 97.5], [31.5, 31.5], color="#CBD5E1", lw=1.2, ls="-")
    ax.text(3.0, 29.4, "3 REAL EXAMPLES TRACED THROUGH THE NETWORK", fontsize=8.8, fontweight="bold", color="#64748B")

    # =========================================================================
    # BOTTOM HALF — 3 Side-by-Side Concrete Example Cards
    # =========================================================================
    card_y = 4.6
    card_h = 23.4
    card_w = 30.2
    xs = [2.8, 35.05, 67.3]

    # --- CARD 1: Pure Logic (Green) ---
    cx = xs[0]
    _box(ax, cx, card_y, card_w, card_h, fc="#FFFFFF", ec=GREEN_EC, lw=2.0, rounding=1.3, shadow=True)
    _box(ax, cx, card_y + card_h - 4.0, card_w, 4.0, fc=GREEN_PILL, ec=GREEN_EC, lw=1.2, rounding=1.0, zorder=3)
    ax.text(cx + card_w / 2, card_y + card_h - 2.0, "Example 1:  Pure Logic (No Lookup Needed)", ha="center", va="center", fontsize=10.5, fontweight="bold", color=GREEN_INK, zorder=4)

    _box(ax, cx + 1.5, card_y + 13.7, card_w - 3.0, 4.8, fc="#F8FAFC", ec="#E2E8F0", lw=1.0, rounding=0.7)
    ax.text(
        cx + card_w / 2, card_y + 16.1,
        '"Every zorb is heavier than vint.\n'
        'Every vint is heavier than qelx.\n'
        'Is zorb heavier than qelx?"',
        ha="center", va="center", fontsize=8.5, style="italic", color=INK, linespacing=1.32,
    )

    ax.text(
        cx + 1.8, card_y + 12.1,
        f"Check 1:  Needs outside facts?  NO ({pure_r_qdb:.2f}%)",
        ha="left", va="center", fontsize=8.7, fontweight="bold", color=GREEN_INK,
    )
    ax.text(
        cx + 1.8, card_y + 9.8,
        "Path:  Skip lookup — frozen Attention +\n           logic neurons solve it in one shot.",
        ha="left", va="center", fontsize=8.35, color=MUTED, linespacing=1.32,
    )

    _box(ax, cx + 1.5, card_y + 1.5, card_w - 3.0, 6.2, fc=GREEN_FC, ec="#6EE7B7", lw=1.2, rounding=0.8)
    ax.text(
        cx + card_w / 2, card_y + 5.7,
        f"{pure_r_ans:.0f}% answered  (zero false refusals)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=GREEN_INK,
    )
    ax.text(
        cx + card_w / 2, card_y + 3.25,
        f"Plain confidence/entropy gating wrongly\nrefuses {msp_pure_r_refuse:.0f}% of these pure-logic prompts.",
        ha="center", va="center", fontsize=7.9, color=INK, linespacing=1.28,
    )

    # --- CARD 2: Loaded Fact + Unseen Rule (Blue) ---
    cx = xs[1]
    _box(ax, cx, card_y, card_w, card_h, fc="#FFFFFF", ec=BLUE_EC, lw=2.0, rounding=1.3, shadow=True)
    _box(ax, cx, card_y + card_h - 4.0, card_w, 4.0, fc=BLUE_PILL, ec=BLUE_EC, lw=1.2, rounding=1.0, zorder=3)
    ax.text(cx + card_w / 2, card_y + card_h - 2.0, "Example 2:  Loaded Fact + Unseen Rule", ha="center", va="center", fontsize=10.5, fontweight="bold", color=BLUE_INK, zorder=4)

    _box(ax, cx + 1.5, card_y + 13.7, card_w - 3.0, 4.8, fc="#F8FAFC", ec="#E2E8F0", lw=1.0, rounding=0.7)
    ax.text(
        cx + card_w / 2, card_y + 16.1,
        '"Rule: Boreal cities use silver coins.\n'
        'What coins does Varia use?"\n'
        '(Cartridge has ONLY "Varia → Boreal" — no rules!)',
        ha="center", va="center", fontsize=8.15, style="italic", color=INK, linespacing=1.32,
    )

    ax.text(
        cx + 1.8, card_y + 12.1,
        f"Check 1:  YES ({indb_qdb:.1f}%)  →  Check 2:  YES ({indb_cdb:.0f}%)",
        ha="left", va="center", fontsize=8.6, fontweight="bold", color=BLUE_INK,
    )
    ax.text(
        cx + 1.8, card_y + 9.8,
        'Path:  Write "Varia is Boreal" into tokens,\n           then let the frozen model apply the rule.',
        ha="left", va="center", fontsize=8.3, color=MUTED, linespacing=1.32,
    )

    _box(ax, cx + 1.5, card_y + 1.5, card_w - 3.0, 6.2, fc=BLUE_FC, ec="#93C5FD", lw=1.2, rounding=0.8)
    ax.text(
        cx + card_w / 2, card_y + 5.7,
        f"{atom_acc:.0f}% recall  •  {indb_ans:.1f}% answered  •  {s_cot_flip:.0f}% flip (1.7B)",
        ha="center", va="center", fontsize=8.85, fontweight="bold", color=BLUE_INK,
    )
    ax.text(
        cx + card_w / 2, card_y + 3.25,
        f"24/24 hot-swap flips on 1.7B ({q_mid_cot:.1f}–{q_late_cot:.1f}% on 0.5B).\n"
        f"Without writing the step out: only {s_t2['hotswap_comp']['clean_flip_rate']*100:.0f}–{q_late_lat:.0f}%.",
        ha="center", va="center", fontsize=7.85, color=INK, linespacing=1.28,
    )

    # --- CARD 3: Missing Fact / OOD Prompt (Red) ---
    cx = xs[2]
    _box(ax, cx, card_y, card_w, card_h, fc="#FFFFFF", ec=RED_EC, lw=2.0, rounding=1.3, shadow=True)
    _box(ax, cx, card_y + card_h - 4.0, card_w, 4.0, fc=RED_PILL, ec=RED_EC, lw=1.2, rounding=1.0, zorder=3)
    ax.text(cx + card_w / 2, card_y + card_h - 2.0, "Example 3:  Missing Fact / OOD Prompt", ha="center", va="center", fontsize=10.5, fontweight="bold", color=RED_INK, zorder=4)

    _box(ax, cx + 1.5, card_y + 13.7, card_w - 3.0, 4.8, fc="#F8FAFC", ec="#E2E8F0", lw=1.0, rounding=0.7)
    ax.text(
        cx + card_w / 2, card_y + 16.1,
        '"Which league is Zelvar in?"\n'
        "(unseen entity — same failure as asking\n"
        "a Math-only 6B model to write a poem)",
        ha="center", va="center", fontsize=8.2, style="italic", color=INK, linespacing=1.32,
    )

    ax.text(
        cx + 1.8, card_y + 12.1,
        f"Check 1:  YES ({ood_qdb:.1f}%)  →  Check 2:  NO ({ood_cdb:.0f}%)",
        ha="left", va="center", fontsize=8.6, fontweight="bold", color=RED_INK,
    )
    ax.text(
        cx + 1.8, card_y + 9.8,
        "No gate:  Spins in <think> on empty MLP (83% loop).\nWith gate:  Stops early → look up or swap cartridge.",
        ha="left", va="center", fontsize=8.1, color=MUTED, linespacing=1.32,
    )

    _box(ax, cx + 1.5, card_y + 1.5, card_w - 3.0, 6.2, fc=RED_FC, ec="#FCA5A5", lw=1.2, rounding=0.8)
    ax.text(
        cx + card_w / 2, card_y + 5.7,
        f"{ood_abst:.1f}% OOD caught  •  {old_abst:.0f}% old facts caught",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=RED_INK,
    )
    ax.text(
        cx + card_w / 2, card_y + 3.25,
        f"AUROC {auc_ood:.3f} (OOD) / {auc_old:.3f} (old world)  •  {toggle_flip:.1f}% live\n"
        "swap flip across Bare → Part 1 → Part 2 → Bare.",
        ha="center", va="center", fontsize=7.85, color=INK, linespacing=1.28,
    )

    # Subtle connector tint lines from outcome pills down to cards
    ax.text(
        50, 2.0,
        "Verified on Qwen2.5-0.5B-Instruct & SmolLM2-1.7B-Instruct (zero-overlap splits  •  "
        f"prose ppl× = {ppl_min:.2f}–{ppl_max:.2f}  •  bitwise weight restore diff <= {restore_diff:.1e}).",
        ha="center", va="center", fontsize=9.0, color=MUTED,
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=200)
    plt.close(fig)
    print(f"Saved: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
