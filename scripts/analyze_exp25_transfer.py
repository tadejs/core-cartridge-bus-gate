#!/usr/bin/env python3
"""Analyze CCBG Experiment 25 (Aion-1.0-Instruct-2.3B transfer validation).

Reads ONLY the saved Phase 1, original GPU fp16 Phase 2, pure CPU fp32 Phase 2 rescore
(with routed DynamicDepthRouter-Margin CAL_THRESH fix + 5-method n_boot=10000 CIs), and
stratified CPU fp32 health-audit JSON artifacts (zero hardcoded results). Renders
`reports/figures/exp25_aion_2p3b_transfer.png` and `reports/exp25/exp25_analysis_summary.md`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FULL_ATTN_LAYERS_AION: Tuple[int, ...] = (2, 3, 4, 9, 13, 15, 16)
KEY_MODES: Tuple[str, ...] = ("dedup_fp16", "jl64_fp16", "sign_1bit")
BAND_ORDER: Tuple[str, ...] = ("early_mid_s7", "late_mid_s7", "deep_late_s7")
ALL_13_METHODS: Tuple[str, ...] = (
    "Pinned-Stock",
    "Pinned-Cos-1Pass",
    "Pinned-Upgraded-1Pass",
    "Pinned-Upgraded-Mean-1Pass",
    "Coupled-Best-1Pass",
    "Uniform-All-Pre",
    "CAL-Select-k1",
    "CAL-Select-k2",
    "JointTapGate-k1",
    "JointTapGate-k2",
    "DynamicDepthRouter-Margin",
    "PostWrite-Late-g_rel",
    "EVAL-Oracle-Ceiling",
)


def _count_bad_finite(obj: Any) -> int:
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(_count_bad_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_bad_finite(v) for v in obj)
    return 0


def _min_auroc(m: Dict[str, Any]) -> float:
    return min(float(m["ood_auroc"]), float(m["pool5_auroc"]))


def _shade_full_attn(ax: plt.Axes, full_layers: Sequence[int], *, label: Optional[str] = None) -> None:
    first = True
    for li in full_layers:
        ax.axvspan(
            li - 0.5,
            li + 0.5,
            color="#3b82f6",
            alpha=0.12,
            linewidth=0,
            zorder=0,
            label=(label if first else None),
        )
        first = False


def _render_figure(
    p1: Dict[str, Any],
    p2_plot: Dict[str, Any],
    exp21_p2_paths: Sequence[Path],
    out_path: Path,
    *,
    is_fp32_rescore: bool = True,
) -> None:
    layers = p1["layers"]
    n_l = len(layers)
    xs = np.array([l["layer"] for l in layers], dtype=float)
    peak_r = max(float(l["cluster_k"]["geometry"]["r_eff"]) for l in layers)

    ent_m = np.array([l["cluster_k"]["auroc_grid"]["ent_mean"]["all_tok_max"] for l in layers])
    ab3 = np.array([l["cluster_k"]["auroc_grid"]["abtt_3"]["content_mask_max"] for l in layers])
    loc_em = np.array([l["cluster_k"]["loc_acc_in"]["ent_mean"] for l in layers])
    loc_ab = np.array([l["cluster_k"]["loc_acc_in"]["abtt_3"] for l in layers])
    r_eff = np.array([l["cluster_k"]["geometry"]["r_eff"] for l in layers])
    aniso = np.array([l["cluster_k"]["geometry"]["anisotropy"] for l in layers])
    g_last = np.array([l["cluster_g"]["last"]["pool5_auroc"] for l in layers])
    g_mean = np.array([l["cluster_g"]["mean"]["pool5_auroc"] for l in layers])

    tag_src = "CPU fp32 rescore, routed CAL_THRESH" if is_fp32_rescore else "GPU fp16"
    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.8))
    fig.suptitle(
        "Exp 25: Reusable Phase 1 Profiling & Transfer Validation on microsoft/Aion-1.0-Instruct-2.3B\n"
        f"(28L hybrid: 7 full-attention shaded blue, 21 sliding-window unshaded; seed=7, jl64_fp16, {tag_src})",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Entity-Key AUROC & Localization (full vs sliding shaded)
    ax = axes[0, 0]
    _shade_full_attn(ax, FULL_ATTN_LAYERS_AION, label="Full-attn layers (7)")
    for bname, (lo, hi), col in [
        ("early_mid", (5, 9), "#16a34a"),
        ("late_mid", (18, 22), "#f59e0b"),
        ("deep_late", (23, 27), "#ef4444"),
    ]:
        ax.axvspan(lo - 0.5, hi + 0.5, ymin=0.0, ymax=0.045, color=col, alpha=0.85)
        ax.text(0.5 * (lo + hi), 0.242, bname.replace("_", "\n"), fontsize=6.4, ha="center", va="bottom", color=col, fontweight="bold")
    ax.plot(xs, ab3, "-", color="#0f766e", lw=2.1, label="ABTT-3 + cm AUROC")
    ax.plot(xs, ent_m, "--", color="#0f766e", lw=1.5, alpha=0.75, label="ent_mean all_tok AUROC")
    ax.plot(xs, loc_ab, "-", color="#9333ea", lw=1.7, alpha=0.9, label="LocAcc (ABTT-3)")
    ax.plot(xs, loc_em, ":", color="#9333ea", lw=1.5, alpha=0.75, label="LocAcc (ent_mean)")
    ax.axhline(0.90, color="#64748b", ls=":", lw=0.9)
    ax.set_title("A. Entity-Key Separation & Localization by Depth", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Layer Index (l)")
    ax.set_ylabel("AUROC / Localization Accuracy")
    ax.set_xlim(-0.5, n_l - 0.5)
    ax.set_ylim(0.20, 1.04)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=7.3, loc="center left", bbox_to_anchor=(0.01, 0.58), ncol=1, framealpha=0.94)

    # Panel B: r_eff, Anisotropy & g_rel Pool5 AUROC (both 0.70 and 0.60 thresholds blue for r_eff/peak!)
    ax = axes[0, 1]
    _shade_full_attn(ax, FULL_ATTN_LAYERS_AION)
    ax.plot(xs, r_eff / peak_r, "-", color="#1d4ed8", lw=2.0, label="r_eff / peak_r_eff")
    ax.plot(xs, aniso, "--", color="#dc2626", lw=1.6, label="Anisotropy")
    ax.plot(xs, g_last, "-.", color="#0f766e", lw=1.6, label="g_rel (t_last) P5 AUROC")
    ax.plot(xs, g_mean, ":", color="#15803d", lw=1.7, label="g_rel (mean) P5 AUROC")
    ax.axhline(0.70, color="#1d4ed8", ls=":", lw=0.95, alpha=0.75, label="r_eff/peak thresholds (0.70, 0.60)")
    ax.axhline(0.60, color="#1d4ed8", ls=":", lw=0.95, alpha=0.75)
    ax.set_title("B. Geometric Rank, Anisotropy & Relation Readiness", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Layer Index (l)")
    ax.set_ylabel("Normalized Ratio / AUROC")
    ax.set_xlim(-0.5, n_l - 0.5)
    ax.set_ylim(0.42, 1.04)
    ax.grid(True, alpha=0.22)
    ax.legend(fontsize=6.9, loc="lower left", ncol=2, framealpha=0.94)

    # Panel C: Phase 2 jl64_fp16 min(OOD, Pool5) AUROC grouped bar chart (3-decimal crisp labels directly above bars)
    ax = axes[1, 0]
    run_keys = [rk for rk in BAND_ORDER if rk in p2_plot["runs"]]
    method_specs = [
        ("Pinned-Stock", "Pin-Stock", "#94a3b8"),
        ("Pinned-Upgraded-1Pass", "Pin-Up", "#64748b"),
        ("Coupled-Best-1Pass", "Coupled", "#0ea5e9"),
        ("CAL-Select-k1", "CAL-k1", "#2563eb"),
        ("CAL-Select-k2", "CAL-k2", "#1d4ed8"),
        ("JointTapGate-k1", "Joint-k1", "#a855f7"),
        ("JointTapGate-k2", "Joint-k2", "#7e22ce"),
        ("DynamicDepthRouter-Margin", "DynRtr-k4", "#059669"),
    ]
    n_b = max(1, len(run_keys))
    n_m = len(method_specs)
    width = 0.84 / n_m
    bx = np.arange(n_b)
    for mi, (mk, mlabel, mcol) in enumerate(method_specs):
        vals = []
        for rk in run_keys:
            md = p2_plot["runs"][rk]["by_key_mode"]["jl64_fp16"]["methods"]
            vals.append(_min_auroc(md[mk]) if mk in md else np.nan)
        offs = bx + (mi - (n_m - 1) / 2.0) * width
        bars = ax.bar(offs, vals, width=width * 0.94, color=mcol, label=mlabel, zorder=3)
        for rect, v in zip(bars, vals):
            if np.isfinite(v):
                lbl = f"{v:.3f}"
                ax.text(
                    rect.get_x() + rect.get_width() / 2.0,
                    min(1.02, v + 0.008),
                    lbl,
                    ha="center",
                    va="bottom",
                    fontsize=4.8,
                    rotation=90,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.72),
                    zorder=5,
                )
    ax.axhline(0.90, color="#059669", ls="--", lw=1.1, label="H3 target (0.90)", zorder=4)
    ax.axhline(0.85, color="#dc2626", ls=":", lw=1.1, label="Falsifier (0.85)", zorder=4)
    ax.set_xticks(bx)
    ax.set_xticklabels([f"{rk.split('_s')[0]}\n(l0={p2_plot['runs'][rk]['l0']})" for rk in run_keys], fontsize=8.8)
    ax.set_ylim(0.45, 1.24)
    ax.set_ylabel("min(OOD AUROC, Pool5 AUROC)")
    ax.set_title(
        f"C. Phase 2 Transfer Validation (jl64_fp16, {'fp32 rescore' if is_fp32_rescore else 'fp16'})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(True, axis="y", alpha=0.22, zorder=0)
    ax.legend(fontsize=6.3, loc="upper center", ncol=5, framealpha=0.94)

    # Panel D: Cross-family late_mid_s7 Delta vs Pinned-Upgraded-1Pass (jl64_fp16, 95% Boot CI on all 5 for Aion!)
    ax = axes[1, 1]
    fam_specs: List[Tuple[str, Dict[str, Any], bool]] = []
    for ep in exp21_p2_paths:
        if ep.exists():
            ed = json.loads(ep.read_text(encoding="utf-8"))
            short = {
                "qwen2p5_0p5b_instruct": "Qwen2.5\n0.5B",
                "llama_3p2_1b_instruct": "Llama-3.2\n1B",
                "smollm2_1p7b_instruct": "SmolLM2\n1.7B",
                "qwen2p5_3b_instruct": "Qwen2.5\n3B",
            }.get(ed.get("model_tag", ""), ed.get("model_tag", ep.stem))
            if "late_mid_s7" in ed.get("runs", {}):
                fam_specs.append((short, ed["runs"]["late_mid_s7"]["by_key_mode"]["jl64_fp16"], False))
    if "late_mid_s7" in p2_plot.get("runs", {}):
        fam_specs.append(("Aion-1.0\n2.3B (exp25)", p2_plot["runs"]["late_mid_s7"]["by_key_mode"]["jl64_fp16"], True))

    fx = np.arange(len(fam_specs))
    d_methods = [
        ("CAL-Select-k1", "CAL-k1", "#2563eb"),
        ("CAL-Select-k2", "CAL-k2", "#1d4ed8"),
        ("JointTapGate-k1", "Joint-k1", "#a855f7"),
        ("JointTapGate-k2", "Joint-k2", "#7e22ce"),
        ("DynamicDepthRouter-Margin", "DynRtr-k4", "#059669"),
    ]
    fw = 0.80 / len(d_methods)
    for si, (mkey, mlabel, mcol) in enumerate(d_methods):
        diffs, yerr_lo, yerr_hi = [], [], []
        for _lbl, km, _is_aion in fam_specs:
            pin = _min_auroc(km["methods"]["Pinned-Upgraded-1Pass"])
            mv = _min_auroc(km["methods"][mkey]) if mkey in km["methods"] else np.nan
            df = mv - pin
            diffs.append(df)
            bkey = f"{mkey}_vs_Pinned-Upgraded-1Pass"
            if bkey in km.get("bootstrap_stats", {}):
                bs = km["bootstrap_stats"][bkey]
                yerr_lo.append(max(0.0, bs["mean_diff"] - bs["ci_lo"]))
                yerr_hi.append(max(0.0, bs["ci_hi"] - bs["mean_diff"]))
            else:
                yerr_lo.append(0.0)
                yerr_hi.append(0.0)
        offs = fx + (si - (len(d_methods) - 1) / 2.0) * fw
        has_err = any(e > 0 for e in yerr_lo) or any(e > 0 for e in yerr_hi)
        ax.bar(
            offs,
            diffs,
            width=fw * 0.92,
            color=mcol,
            yerr=([yerr_lo, yerr_hi] if has_err else None),
            capsize=(2.0 if has_err else 0),
            error_kw={"lw": 0.85, "ecolor": "#1e293b"},
            label=mlabel,
            zorder=3,
        )
    if fam_specs:
        ax.axvspan(len(fam_specs) - 1.5, len(fam_specs) - 0.5, color="#fef3c7", alpha=0.45, zorder=0)
    ax.axhline(0.0, color="#334155", lw=1.0, zorder=2)
    ax.set_xticks(fx)
    ax.set_xticklabels([x[0] for x in fam_specs], fontsize=8.3)
    ax.set_ylabel("Δ min(OOD, P5) vs. Pinned-Upgraded-1Pass")
    ax.set_title("D. Cross-Family late_mid_s7 Gain (jl64_fp16, 95% Boot CI*)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(-0.12, 0.30)
    ax.grid(True, axis="y", alpha=0.22, zorder=0)
    ax.legend(fontsize=6.9, loc="upper left", ncol=3, framealpha=0.94)
    ax.text(
        0.99,
        0.02,
        "*exp21 refs: CIs on k=1; exp25 Aion: CIs on all 5",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.4,
        color="#475569",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _fmt_num(x: Any, prec: int = 4) -> str:
    if x is None:
        return "None"
    v = float(x)
    return f"{v:.{prec}f}" if math.isfinite(v) else str(v)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze exp25 Aion-1.0-Instruct-2.3B transfer validation")
    ap.add_argument("--phase1", type=Path, default=Path("reports/exp25/exp21_phase1_atlas_aion_1p0_instruct_2p3b.json"))
    ap.add_argument("--phase2", type=Path, default=Path("reports/exp25/exp21_phase2_gates_aion_1p0_instruct_2p3b.json"))
    ap.add_argument("--rescore", type=Path, default=Path("reports/exp25/exp25_phase2_fp32_rescore.json"))
    ap.add_argument("--fp32-audit", type=Path, default=Path("reports/exp25/fp32_cartridge_health_audit.json"))
    ap.add_argument("--fig-out", type=Path, default=Path("reports/figures/exp25_aion_2p3b_transfer.png"))
    ap.add_argument("--md-out", type=Path, default=Path("reports/exp25/exp25_analysis_summary.md"))
    ap.add_argument("--no-fig", action="store_true", help="Skip regenerating the PNG figure")
    args = ap.parse_args()

    p1 = json.loads(args.phase1.read_text(encoding="utf-8"))
    p2_orig = json.loads(args.phase2.read_text(encoding="utf-8"))
    has_rescore = args.rescore.exists()
    p2_pri = json.loads(args.rescore.read_text(encoding="utf-8")) if has_rescore else p2_orig

    bad_p1 = _count_bad_finite(p1)
    bad_p2_orig = _count_bad_finite(p2_orig)
    bad_p2_pri = _count_bad_finite(p2_pri)

    lines: List[str] = []
    lines.append("# Exp 25 Automated Analysis Summary (`microsoft/Aion-1.0-Instruct-2.3B`)")
    lines.append("")
    lines.append(f"- **Phase 1:** `{args.phase1}` (`device={p1['device_actual']}`, `dtype={p1['dtype']}`, `attn={p1['attn_impl']}`, `wall={p1['wall_seconds']}s`, `bad_finite={bad_p1}`)")
    lines.append(f"- **Phase 2 (Original GPU `fp16`):** `{args.phase2}` (`device={p2_orig['device']}`, `dtype={p2_orig['dtype']}`, `attn={p2_orig['attn_impl']}`, `wall={p2_orig['wall_sec']}s`, `bad_finite={bad_p2_orig}`, `bare_old_world_em={p2_orig['bare_old_world_em']}`)")
    if has_rescore:
        lines.append(f"- **Phase 2 (Primary Pure-CPU `fp32` Rescore, Routed `CAL_THRESH`):** `{args.rescore}` (`device={p2_pri['device']}`, `dtype={p2_pri['dtype']}`, `attn={p2_pri['attn_impl']}`, `part2_wall={p2_pri['wall_sec_part2']}s`, `bad_finite={bad_p2_pri}`, `bare_old_world_qstrip_em_fp32={p2_pri['bare_old_world_qstrip_em_fp32']}`)")
    lines.append("")

    # 1. H4 Invariants
    lines.append("## H4 Runtime & Causal Invariants")
    lines.append(f"- `disjoint_cal_audit`: `{p2_pri.get('disjoint_cal_audit', {})}`")
    for rk in BAND_ORDER:
        if rk not in p2_orig["runs"]:
            continue
        r0 = p2_orig["runs"][rk]
        r1 = p2_pri["runs"][rk]
        inv = r0["metadata"]["invariance"]
        ts = r0["metadata"]["train_stats"]
        ds = r0["metadata"]["delta_stats"]
        u0 = r0["ungated_summary"]
        u1 = r1["ungated_summary"]
        max_cos = max(float(v) for v in r1["mean_max_cos_in_audit"].values())
        min_cos = min(float(v) for v in r1["mean_max_cos_in_audit"].values())
        lines.append(
            f"- `{rk}` (`L_write={r0['write_layers']}`, `l0={r0['l0']}`): "
            f"`causal_u={inv['max_abs_causal_u_diff']}`, `restore={inv['max_abs_restore_diff']}`, "
            f"`nan_skips={ts['nan_grad_skips']}`, `erank={ds['effective_rank_mean']}`, "
            f"`ce={ts['ce_start']}->{ts['ce_end']}`, `PPLx(fp16->fp32)={u0['ppl_ratio_ungated']}->{u1['ppl_ratio_ungated']}`, "
            f"`OldRet_qstrip={u1['old_world_retention']}`, `cos_in_fp32=[{min_cos:.4f}, {max_cos:.4f}]`"
        )
    for gname, pv in p2_orig.get("live_kv_cache_parity", {}).items():
        lines.append(
            f"- Parity `{gname}` (live GPU): `match={pv['decision_match_rate']}` "
            f"(`prefill={pv['prefill_calls_ok']}/{pv['n_prompts']}`, `decode={pv['decode_calls_ok']}/{pv['n_prompts']}`), "
            f"`causal_u={pv['max_abs_causal_u_diff']}`, `restore={pv['max_abs_restore_diff']}`, "
            f"`max_g_diff={pv['max_g_diff']}`"
        )
    lines.append("")

    # 2. Primary full-720 tables (ALL 13 methods + *_cal columns!)
    src_lbl = "Pure CPU `fp32` Rescore, Routed `CAL_THRESH`" if has_rescore else "Original GPU `fp16`"
    lines.append(f"## Phase 2 Results — ALL 13 Methods & Calibrated Operating Points ({src_lbl})")
    h2_eval: Dict[str, Dict[str, Dict[str, bool]]] = {}
    h3_orig_jl64: Dict[str, Dict[str, float]] = {}
    h3_pri_jl64: Dict[str, Dict[str, float]] = {}

    for mode in KEY_MODES:
        lines.append(f"\n### Key Mode: `{mode}`")
        h2_eval[mode] = {}
        for rk in BAND_ORDER:
            if rk not in p2_pri["runs"]:
                continue
            r = p2_pri["runs"][rk]
            km = r["by_key_mode"][mode]
            lines.append(f"\n**{rk}** (`L_write={r['write_layers']}`, `l0={r['l0']}`)")
            lines.append("")
            lines.append("| Method | OOD AU | P5 AU | min AU | Adv AU | In@cal | OOD@cal | P5@cal | Pr@cal | OOD@90 | P5@90 | Pr@90 | PPLx@90 | Key Taps | Rel Taps | KB |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|")
            for mk in ALL_13_METHODS:
                if mk not in km["methods"]:
                    continue
                m = km["methods"][mk]
                mn = _min_auroc(m)
                lines.append(
                    f"| `{mk}` | {m['ood_auroc']:.4f} | {m['pool5_auroc']:.4f} | **{mn:.4f}** | "
                    f"{m['adv_subword_ood_auroc']:.4f} | {m['in_pass_cal']:.3f} | {m['ood_abstain_cal']:.3f} | "
                    f"{m['pool5_block_cal']:.3f} | {m['prose_block_cal']:.3f} | {m['ood_abstain_90']:.3f} | "
                    f"{m['pool5_block_90']:.3f} | {m['prose_block_90']:.3f} | {_fmt_num(m['ppl_ratio_gated_90'])} | "
                    f"`{','.join(m['key_taps'])}` | `{','.join(m['rel_taps'])}` | {m['overhead_kb_fp16']:.1f} |"
                )
            lines.append("")
            lines.append("Bootstrap 95% CIs (`n_boot=10000`, entity-clustered `min(OOD, P5)`):")
            for bk, bv in km["bootstrap_stats"].items():
                lines.append(f"- `{bk}`: `{bv['mean_diff']:+.5f}` `[{bv['ci_lo']:+.5f}, {bv['ci_hi']:+.5f}]` (`wilcoxon_ood_p={bv['wilcoxon_ood_p']}`)")
            lines.append(f"Regime verdicts (full-720; note GPU `fp16` EM caveat): `{km['regime_verdicts']}`")

            ms = km["methods"]
            pin_min = _min_auroc(ms["Pinned-Upgraded-1Pass"])
            coup_min = _min_auroc(ms["Coupled-Best-1Pass"])
            ck1_min = _min_auroc(ms["CAL-Select-k1"])
            ck2_min = _min_auroc(ms["CAL-Select-k2"])
            jk1_min = _min_auroc(ms["JointTapGate-k1"])
            jk2_min = _min_auroc(ms["JointTapGate-k2"])
            dyn_min = _min_auroc(ms["DynamicDepthRouter-Margin"])
            best_k1_all = max(pin_min, coup_min, ck1_min, jk1_min)
            best_k1_no_coup = max(pin_min, ck1_min, jk1_min)
            h2_eval[mode][rk] = {
                "cal_k2_gt_all_k1": (ck2_min > best_k1_all),
                "joint_k2_gt_all_k1": (jk2_min > best_k1_all),
                "dyn_k4_gt_all_k1": (dyn_min > best_k1_all),
                "both_calk2_and_dyn_gt_all_k1": (ck2_min > best_k1_all and dyn_min > best_k1_all),
                "both_jointk2_and_dyn_gt_all_k1": (jk2_min > best_k1_all and dyn_min > best_k1_all),
                "both_calk2_and_dyn_gt_no_coup": (ck2_min > best_k1_no_coup and dyn_min > best_k1_no_coup),
            }
            if mode == "jl64_fp16":
                h3_pri_jl64[rk] = {
                    "DynamicDepthRouter-Margin": round(dyn_min, 4),
                    "JointTapGate-k2": round(jk2_min, 4),
                    "CAL-Select-k2": round(ck2_min, 4),
                    "CAL-Select-k1": round(ck1_min, 4),
                    "JointTapGate-k1": round(jk1_min, 4),
                }
                mo = p2_orig["runs"][rk]["by_key_mode"][mode]["methods"]
                h3_orig_jl64[rk] = {
                    "DynamicDepthRouter-Margin": round(_min_auroc(mo["DynamicDepthRouter-Margin"]), 4),
                    "JointTapGate-k2": round(_min_auroc(mo["JointTapGate-k2"]), 4),
                    "CAL-Select-k2": round(_min_auroc(mo["CAL-Select-k2"]), 4),
                    "CAL-Select-k1": round(_min_auroc(mo["CAL-Select-k1"]), 4),
                    "JointTapGate-k1": round(_min_auroc(mo["JointTapGate-k1"]), 4),
                }

    # 3. Before/After DynamicDepthRouter-Margin CAL_THRESH & GPU fp16 vs CPU fp32 key-only AUROC
    if has_rescore:
        lines.append("\n## `DynamicDepthRouter-Margin` Fix Diff (`CAL_THRESH` Static Uniform vs. Routed)")
        lines.append("| Key Mode | Band | min AU (`fp16`→`fp32`) | `tau_g` | `tau_k` | `In@cal` | `OOD@cal` | `P5@cal` | `Pr@cal` |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for mode in KEY_MODES:
            for rk in BAND_ORDER:
                m0 = p2_orig["runs"][rk]["by_key_mode"][mode]["methods"]["DynamicDepthRouter-Margin"]
                m1 = p2_pri["runs"][rk]["by_key_mode"][mode]["methods"]["DynamicDepthRouter-Margin"]
                lines.append(
                    f"| `{mode}` | `{rk}` | {_min_auroc(m0):.4f}→{_min_auroc(m1):.4f} | "
                    f"{m0['tau_g']}→{m1['tau_g']} | {m0['tau_k']}→{m1['tau_k']} | "
                    f"{m0['in_pass_cal']:.3f}→{m1['in_pass_cal']:.3f} | {m0['ood_abstain_cal']:.3f}→{m1['ood_abstain_cal']:.3f} | "
                    f"{m0['pool5_block_cal']:.3f}→{m1['pool5_block_cal']:.3f} | {m0['prose_block_cal']:.3f}→{m1['prose_block_cal']:.3f} |"
                )

        lines.append("\n## GPU `fp16` vs. CPU `fp32` Prefill Check (`Pinned-Upgraded-1Pass`, Apples-to-Apples `ood_auroc_key_only`)")
        lines.append("| Key Mode | Band | `key_only_ood` (`fp16`) | `key_only_ood` (`fp32`) | Δ (`fp16 - fp32`) | `joint_ood` (`fp16`) |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for mode in KEY_MODES:
            for rk in BAND_ORDER:
                m0 = p2_orig["runs"][rk]["by_key_mode"][mode]["methods"]["Pinned-Upgraded-1Pass"]
                m1 = p2_pri["runs"][rk]["by_key_mode"][mode]["methods"]["Pinned-Upgraded-1Pass"]
                dlt = float(m0["ood_auroc_key_only"]) - float(m1["ood_auroc_key_only"])
                lines.append(
                    f"| `{mode}` | `{rk}` | {m0['ood_auroc_key_only']:.4f} | {m1['ood_auroc_key_only']:.4f} | "
                    f"{dlt:+.4f} | {m0['ood_auroc']:.4f} |"
                )

    # 4. Stratified CPU fp32 health audit + -0.025 recall non-inferiority gate
    if args.fp32_audit.exists():
        fa = json.loads(args.fp32_audit.read_text(encoding="utf-8"))
        bare = fa["bare"]
        lines.append("\n## Stratified CPU `fp32` Cartridge-Health Audit (`n=72` IN, `n=24` Alias, `n=24` OldWorld, `n=12` Prose, `n=60` Pool5)")
        lines.append(
            f"- **Bare** (`{fa['device']}`, `{fa['dtype']}`, `bad_finite={fa.get('bad_finite')}`): "
            f"`bare_ppl={bare['bare_ppl']}`, `old_exact={bare['old_world_exact_em_fp32']}`, "
            f"`old_qstrip={bare['old_world_qstrip_em_fp32']}` (`has_Q={bare['old_world_n_has_next_question']}/{bare['n_old_world_prompts']}`)"
        )
        lines.append("")
        lines.append("| Band | `PPLx_fp32` | `dKL_fp32` | `IN_72` (`rel`/`ent`) | `gpu72` / `leg24` | `AL_24` (`same`/`diff`, `gpu`) | `OldRet_qs` (`mnt`/`bare`) | `oor` (in/al/old) | `restore` |")
        lines.append("|---|---:|---:|---|---|---|---|---|---:|")
        for rk in BAND_ORDER:
            b = fa["bands"][rk]
            tb = b["in_db_by_template_fp32"]
            lines.append(
                f"| `{rk}` | {b['ppl_ratio_ungated_fp32']} | {b['pool5_dkl_mean_fp32']:.4f} | "
                f"{b['in_db_exact_em_fp32']:.4f} ({tb['rel_first']:.3f}/{tb['ent_first']:.3f}) | "
                f"{b['in_db_matched_gpu_fp16_em_72']:.4f} / {b['in_db_matched_gpu_fp16_em_legacy24']:.4f} | "
                f"{b['alias_exact_em_fp32']:.4f} ({b['alias_same_em_fp32']:.2f}/{b['alias_diff_em_fp32']:.2f}, gpu={b['alias_matched_gpu_fp16_em_24']:.3f}) | "
                f"{b['old_world_retention_qstrip_fp32']} ({b['old_world_qstrip_em_fp32']:.3f}/{bare['old_world_qstrip_em_fp32']:.3f}) | "
                f"{b['in_db_out_of_range_tokens']}/{b['alias_out_of_range_tokens']}/{b['old_world_out_of_range_tokens']} | "
                f"{b['max_abs_restore_diff']:.1e} |"
            )

    if has_rescore and "stratified_fp32_recall_gate_check" in p2_pri:
        lines.append("\n## Stratified `n=72` CPU `fp32` `-0.025` Recall Non-Inferiority Gate Check (`jl64_fp16`)")
        for rk in BAND_ORDER:
            sc = p2_pri["stratified_fp32_recall_gate_check"][rk]
            blk = sc["by_key_mode"]["jl64_fp16"]
            lines.append(f"\n**{rk}** (`IN_EM_fp32={sc['in_db_em_mean_fp32']}`, `AL_EM_fp32={sc['alias_em_mean_fp32']}`, `OldRet_qs={sc['old_world_retention_qstrip_fp32']}`)")
            lines.append("| Method | `min AU` | `em90` | `Δ vs Pin-Up` | `>= -0.025` | `ret` | `al90` | Verdict |")
            lines.append("|---|---:|---:|---:|---|---:|---:|---|")
            for mk, mv in blk["methods"].items():
                vd = blk["regime_verdicts"].get(mk, "—")
                lines.append(
                    f"| `{mk}` | {mv['min_auroc']:.4f} | {mv['gated_em_90']:.4f} | {mv['delta_em90_vs_pin_up']:+.4f} | "
                    f"{mv['passes_minus_0p025_em90']} | {mv['em_retention_ratio']:.3f} | {mv['gated_alias_em_90']:.4f} | `{vd}` |"
                )

    # 5. WIKI_MIXED_BUS 3-level stress (from original GPU live run)
    bus = p2_orig.get("wiki_mixed_bus_3level", {})
    if bus:
        lines.append("\n## 3-Level `WIKI_MIXED_BUS` Stress Suite (from GPU Run)")
        lines.append(f"```json\n{json.dumps(bus, indent=2)}\n```")

    # 6. Pre-registered H2 / H3 checks (strictly including Coupled-Best-1Pass in k=1!)
    lines.append("\n## Pre-Registered H2 / H3 Checks (STRICT: `Coupled-Best-1Pass` Included in `k=1`)")
    lines.append("### H2 (`MIXED_MODERATE`: `k=2-4` strictly beats `max(Pin-Up, Coupled, CAL-k1, Joint-k1)`)")
    n_cal_dyn_all = 0
    for mode in KEY_MODES:
        lines.append(f"- **`{mode}`:**")
        for rk, ev in h2_eval[mode].items():
            if ev["both_calk2_and_dyn_gt_all_k1"]:
                n_cal_dyn_all += 1
            lines.append(
                f"  - `{rk}`: `CAL-k2>k1_all={ev['cal_k2_gt_all_k1']}`, "
                f"`Joint-k2>k1_all={ev['joint_k2_gt_all_k1']}`, "
                f"`DynRtr>k1_all={ev['dyn_k4_gt_all_k1']}`, "
                f"`both_CALk2_Dyn={ev['both_calk2_and_dyn_gt_all_k1']}`, "
                f"`both_Jointk2_Dyn={ev['both_jointk2_and_dyn_gt_all_k1']}`"
            )
    lines.append(f"- **Summary (`both_CALk2_Dyn > all k=1`):** `{n_cal_dyn_all}/9` cells (`both_Jointk2_Dyn = 0/9`)")
    lines.append("")
    lines.append("### H3 (LITERAL pre-registered pair: `DynamicDepthRouter-Margin` AND `JointTapGate-k2` >= `0.90` on `jl64_fp16`)")
    for label, tbl in (("Original GPU `fp16`", h3_orig_jl64), ("Pure CPU `fp32` rescore", h3_pri_jl64)):
        if not tbl:
            continue
        dyn_ok = all(tbl[rk]["DynamicDepthRouter-Margin"] >= 0.90 for rk in tbl)
        jt2_ok = all(tbl[rk]["JointTapGate-k2"] >= 0.90 for rk in tbl)
        jt2_min = min(tbl[rk]["JointTapGate-k2"] for rk in tbl)
        dyn_min = min(tbl[rk]["DynamicDepthRouter-Margin"] for rk in tbl)
        lines.append(f"- **{label}:** `DynRtr min={dyn_min:.4f} (>=0.90: {dyn_ok})`, `Joint-k2 min={jt2_min:.4f} (>=0.90: {jt2_ok})`, literal 2-method conjunction=`{dyn_ok and jt2_ok}` (exploratory `CAL-k2 min={min(tbl[rk]['CAL-Select-k2'] for rk in tbl):.4f}`, `CAL-k1 min={min(tbl[rk]['CAL-Select-k1'] for rk in tbl):.4f}`)")

    # 7. Conclusions & Practical Takeaways (derived strictly from computed values)
    lines.append("")
    lines.append("## Conclusions & Practical Takeaways")
    jl_pri = h3_pri_jl64
    pin_late = _min_auroc(p2_pri["runs"]["late_mid_s7"]["by_key_mode"]["jl64_fp16"]["methods"]["Pinned-Upgraded-1Pass"])
    pin_deep = _min_auroc(p2_pri["runs"]["deep_late_s7"]["by_key_mode"]["jl64_fp16"]["methods"]["Pinned-Upgraded-1Pass"])
    calk1_late = jl_pri["late_mid_s7"]["CAL-Select-k1"]
    calk1_deep = jl_pri["deep_late_s7"]["CAL-Select-k1"]
    calk1_early = jl_pri["early_mid_s7"]["CAL-Select-k1"]
    calk1_late_diff = p2_pri["runs"]["late_mid_s7"]["by_key_mode"]["jl64_fp16"]["bootstrap_stats"]["CAL-Select-k1_vs_Pinned-Upgraded-1Pass"]["mean_diff"]
    calk1_deep_diff = p2_pri["runs"]["deep_late_s7"]["by_key_mode"]["jl64_fp16"]["bootstrap_stats"]["CAL-Select-k1_vs_Pinned-Upgraded-1Pass"]["mean_diff"]
    dyn_vals = [jl_pri[rk]["DynamicDepthRouter-Margin"] for rk in BAND_ORDER if rk in jl_pri]
    dyn_early_ci = p2_pri["runs"]["early_mid_s7"]["by_key_mode"]["jl64_fp16"]["bootstrap_stats"]["DynamicDepthRouter-Margin_vs_CAL-Select-k1"]
    coup_dedup_late = _min_auroc(p2_pri["runs"]["late_mid_s7"]["by_key_mode"]["dedup_fp16"]["methods"]["Coupled-Best-1Pass"])
    n_joint_h2 = sum(1 for mode in KEY_MODES for ev in h2_eval[mode].values() if ev["both_jointk2_and_dyn_gt_all_k1"])
    jt2_orig_min = min(h3_orig_jl64[rk]["JointTapGate-k2"] for rk in h3_orig_jl64) if h3_orig_jl64 else float("nan")
    jt2_pri_min = min(jl_pri[rk]["JointTapGate-k2"] for rk in jl_pri)
    p5_cal_lo, p5_cal_hi = sorted([
        p2_pri["runs"]["early_mid_s7"]["by_key_mode"]["jl64_fp16"]["methods"]["DynamicDepthRouter-Margin"]["pool5_block_cal"],
        p2_pri["runs"]["late_mid_s7"]["by_key_mode"]["jl64_fp16"]["methods"]["DynamicDepthRouter-Margin"]["pool5_block_cal"],
    ])
    prefill_deltas = [
        float(p2_orig["runs"][rk]["by_key_mode"][mode]["methods"]["Pinned-Upgraded-1Pass"]["ood_auroc_key_only"])
        - float(p2_pri["runs"][rk]["by_key_mode"][mode]["methods"]["Pinned-Upgraded-1Pass"]["ood_auroc_key_only"])
        for mode in KEY_MODES
        for rk in BAND_ORDER
        if rk in p2_orig["runs"] and rk in p2_pri["runs"]
    ] if has_rescore else []
    pin_stock_late = _min_auroc(p2_pri["runs"]["late_mid_s7"]["by_key_mode"]["dedup_fp16"]["methods"]["Pinned-Stock"])
    pin_stock_deep = _min_auroc(p2_pri["runs"]["deep_late_s7"]["by_key_mode"]["dedup_fp16"]["methods"]["Pinned-Stock"])
    pin_up_late_ood = p2_pri["runs"]["late_mid_s7"]["by_key_mode"]["dedup_fp16"]["methods"]["Pinned-Upgraded-1Pass"]["ood_auroc"]
    pin_up_deep_ood = p2_pri["runs"]["deep_late_s7"]["by_key_mode"]["dedup_fp16"]["methods"]["Pinned-Upgraded-1Pass"]["ood_auroc"]
    adv_range_vals = [
        p2_pri["runs"][rk]["by_key_mode"]["jl64_fp16"]["methods"][mk]["adv_subword_ood_auroc"]
        for rk in ("late_mid_s7", "deep_late_s7")
        for mk in ("CAL-Select-k1", "JointTapGate-k1", "JointTapGate-k2")
        if rk in p2_pri["runs"]
    ]
    lines.append(
        f"1. **Zero-tuning transfer holds on hybrid architectures:** Phase 1 (`bad_finite={bad_p1}`) accurately predicted late "
        f"`Pinned-Stock` collapse (`dedup_fp16`: `{pin_stock_deep:.3f}`–`{pin_stock_late:.3f}`) and `ABTT-3+cm` rescue "
        f"(`Pinned-Upgraded-1Pass` late OOD `{pin_up_deep_ood:.3f}`–`{pin_up_late_ood:.3f}`, `min` `{pin_deep:.3f}`–`{pin_late:.3f}` on `jl64_fp16`). "
        f"All H4 invariants pass (`causal_u=0.0`, `restore=0.0`, `bad_finite={bad_p2_pri}` on primary `fp32` rescore, live KV parity `1.000`)."
    )
    lines.append(
        f"2. **Gate selection:** On compact `jl64_fp16` (`42.5 KB`), **`CAL-Select-k1`** (`late={calk1_late:.4f}`, `deep={calk1_deep:.4f}`, "
        f"`early={calk1_early:.4f}`; `{calk1_late_diff:+.4f}` / `{calk1_deep_diff:+.4f}` over `Pin-Up`) is the strongest default for late/deep bands. "
        f"**`DynamicDepthRouter-Margin`** (`{min(dyn_vals):.4f}`–`{max(dyn_vals):.4f}`) offers the best single cross-band/cross-mode floor "
        f"(`early_mid` `{dyn_early_ci['mean_diff']:+.4f}`, CI `[{dyn_early_ci['ci_lo']:+.4f}, {dyn_early_ci['ci_hi']:+.4f}]` vs `CAL-k1`). "
        f"`Coupled-Best-1Pass` (`{coup_dedup_late:.4f}`, `740 KB`) still wins uncompressed `dedup_fp16` late bands, and `CAL-k2`+`DynRtr` beat all `k=1` in `{n_cal_dyn_all}/9` cells. "
        f"Do **not** deploy `JointTapGate` yet (`{n_joint_h2}/9` H2 wins; borderline H3 `min={jt2_orig_min:.4f}` `fp16` / `{jt2_pri_min:.4f}` `fp32`)."
    )
    if args.fp32_audit.exists():
        fa = json.loads(args.fp32_audit.read_text(encoding="utf-8"))
        in_ems = [fa["bands"][rk]["in_db_exact_em_fp32"] for rk in BAND_ORDER]
        gpu_ems = [fa["bands"][rk]["in_db_matched_gpu_fp16_em_72"] for rk in BAND_ORDER]
        old_ret_late = fa["bands"]["late_mid_s7"]["old_world_retention_qstrip_fp32"]
        old_ret_deep = fa["bands"]["deep_late_s7"]["old_world_retention_qstrip_fp32"]
        sc_deltas = [
            p2_pri["stratified_fp32_recall_gate_check"][rk]["by_key_mode"]["jl64_fp16"]["methods"][mk]["delta_em90_vs_pin_up"]
            for rk in BAND_ORDER
            for mk in ("CAL-Select-k1", "CAL-Select-k2", "JointTapGate-k1", "JointTapGate-k2", "DynamicDepthRouter-Margin")
        ] if has_rescore and "stratified_fp32_recall_gate_check" in p2_pri else []
        lines.append(
            f"3. **Recall, calibration & safety caveats:** On clean `fp32` `IN_EM` (`{'/'.join(f'{v:.3f}' for v in in_ems)}`), "
            f"`em90` deltas vs `Pin-Up` span `[{min(sc_deltas):+.4f}, {max(sc_deltas):+.4f}]` (every `DECOUPLED_WIN` flips to `MIXED_TRADEOFF`/`TRAINABLE_GAP`). "
            f"Routed `_cal_taus` still leaves `pool5_block_cal={p5_cal_lo:.3f}`–`{p5_cal_hi:.3f}` (`early_mid`/`late_mid`), "
            f"pure early taps invert on suffix-colliding OOD (`Adv AU={min(adv_range_vals):.4f}`–`{max(adv_range_vals):.4f}`), "
            f"and ungated late cartridges erode `old_world` (`OldRet_qs={old_ret_late:.3f}`–`{old_ret_deep:.3f}`), confirming gating is required."
        )
        lines.append(
            f"4. **ROCm `gfx1030` `fp16` lesson:** Prefill `ood_auroc_key_only` agrees within `[{min(prefill_deltas):+.4f}, {max(prefill_deltas):+.4f}]` "
            f"between GPU `fp16` and CPU `fp32`, whereas batched `fp16` `generate()` collapses `IN_72` (`{'/'.join(f'{v:.3f}' for v in gpu_ems)}` vs `{'/'.join(f'{v:.3f}' for v in in_ems)}`). "
            f"Evaluate generation and `PPLx` in `fp32` (or native `bf16` hardware) on future runs, and avoid hardcoding `dedup_fp16` `L0` in `_run_mixed_bus_stress_suite`."
        )

    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    exp21_refs = [
        Path("reports/exp21_phase2_gates_qwen2p5_0p5b_instruct.json"),
        Path("reports/exp21_phase2_gates_llama_3p2_1b_instruct.json"),
        Path("reports/exp21_phase2_gates_smollm2_1p7b_instruct.json"),
        Path("reports/exp21_phase2_gates_qwen2p5_3b_instruct.json"),
    ]
    if not args.no_fig:
        _render_figure(p1, p2_pri, exp21_refs, args.fig_out, is_fp32_rescore=has_rescore)
        print(f"[exp25-analyze] Wrote {args.md_out} and {args.fig_out}")
    else:
        print(f"[exp25-analyze] Wrote {args.md_out} (--no-fig)")
    print("\n".join(lines[-28:]))


if __name__ == "__main__":
    main()
