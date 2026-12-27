#!/usr/bin/env python3
"""Experiment 06 v2 (Battery A Revised): Zero-Leakage Circuit Library & Model Atlas.

Addresses all Carbon Audit findings:
  - Bug 1 fix: L activations collected over interior prose tokens (excluding trailing `.`).
  - Bug 2 fix: `L_only` control row uses `books["L"].raw_mask` (not `spec_mask`).
  - Bug 3 fix: Zero `EVAL` baseline oracle in `diagnose_model_lesion`; non-tautological
    Healthy Null (unperturbed + benign 0.5% weight noise on disjoint EVAL).
  - Test A2: `Spec-10%` vs `Random-10% Mask Matched Filter` (3 seeds) on 9 QA books
    (all ending `\\nAnswer:`) AND 10 books + `Spearman(A^act, A^causal)`.
  - Test A3: Spatial severity sweep `scale in {0.1, 0.5, 0.7}`, 1-layer lesions,
    simultaneous `MLP+Attn` (`both`) lesions, Gain-Drop vs True Residual-Stream Drift.
  - Causal discovery ablation: `Pullback` vs `AttrPatch` vs `AttrPatch + AttnHead(C_conf)`,
    plus Backbone-Conditioned Relative Sufficiency `Suff_i(C_i; B, rho=0.25)`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import build_all_benchmarks
from rcore.env import (
    FIGURES_DIR,
    REPORTS_DIR,
    get_model_device,
    get_model_dims,
    get_transformer_layers,
    load_model_and_tokenizer,
)
from rcore.hooks import scale_sublayers
from rcore.library import (
    ALL_BOOK_NAMES,
    MACRO5_GROUPS,
    QA_BOOK_NAMES,
    CircuitLibrary,
    ForwardOnlyModelWrapper,
    ModelAtlas,
    _book_to_macro5,
    _compute_ddi_and_spec,
    _evaluate_suite_margins_and_accs,
    _knockout_channel_masks,
    _select_global_top_mask,
    attribute_prompt_circuits,
    build_circuit_library,
    build_diag_items,
    build_model_atlas,
    compute_backbone_sufficiency,
    compute_random_matched_filter_attribution,
    diagnose_model_lesion,
)
from rcore.operators import restore_mlp_down_weights, snapshot_mlp_down_weights


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def _trim_prose_prefix(text: str) -> str:
    """Truncate prose before final period so `L` prompt prefix has no trailing `.` cue."""
    s = text.rstrip()
    if s.endswith("."):
        s = s[:-1]
    words = s.split()
    if len(words) > 12:
        return " ".join(words[:-3])
    return s


def _apply_perturbed_book_lesion(
    model: Any,
    library: Any,
    book_names: Sequence[str],
    *,
    top_frac: float = 0.10,
    keep_frac: float = 0.80,
    damp_scale: float = 0.05,
    seed: int = 99,
) -> Dict[int, torch.Tensor]:
    """Apply perturbed sparse channel lesion; returns attn snapshot if any o_proj touched."""
    rng = np.random.default_rng(seed)
    all_layers = get_transformer_layers(model)
    n_heads = int(getattr(model.config, "num_attention_heads", 1))
    masks = [
        _select_global_top_mask(library.books[bname].spec_scores, top_frac)
        if top_frac != library.knockout_frac
        else library.books[bname].spec_mask
        for bname in book_names
    ]
    attn_snap: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for li in library.edit_layers:
            union_m = np.zeros(library.intermediate_size, dtype=bool)
            for m in masks:
                union_m |= m[li]
            idxs = np.flatnonzero(union_m)
            if len(idxs) > 0:
                n_pick = max(1, int(round(len(idxs) * keep_frac)))
                picked = rng.choice(idxs, size=n_pick, replace=False)
                w = all_layers[li].mlp.down_proj.weight
                w[:, torch.from_numpy(picked).to(w.device)] *= float(damp_scale)
        for bname in book_names:
            hm_map = library.books[bname].attn_head_mask
            if hm_map is None:
                continue
            for li, hm in hm_map.items():
                h_idxs = np.flatnonzero(hm)
                if len(h_idxs) == 0:
                    continue
                ow = all_layers[li].self_attn.o_proj.weight
                if li not in attn_snap:
                    attn_snap[li] = ow.detach().clone()
                head_dim = ow.shape[1] // max(1, n_heads)
                for h in h_idxs:
                    ow[:, h * head_dim : (h + 1) * head_dim] *= float(damp_scale)
    return attn_snap


def _restore_attn_snap(model: Any, attn_snap: Dict[int, torch.Tensor]) -> None:
    if not attn_snap:
        return
    all_layers = get_transformer_layers(model)
    with torch.no_grad():
        for li, orig in attn_snap.items():
            all_layers[li].self_attn.o_proj.weight.copy_(orig)


def _eval_test_a2(model: Any, tok: Any, lib: Any, eval_diag: Dict[str, List[Any]], *, trim_L: bool = True) -> Dict[str, Any]:
    eval_prompts: List[str] = []
    eval_true_book: List[str] = []
    for bname in ALL_BOOK_NAMES:
        items = eval_diag[bname]
        if bname == "L":
            ps = [_trim_prose_prefix(p) if trim_L else p for p in items]
        else:
            ps = [it.prompt for it in items]
        eval_prompts.extend(ps)
        eval_true_book.extend([bname] * len(ps))

    attr = attribute_prompt_circuits(model, tok, lib, eval_prompts)
    A_act = attr["A_act"]
    A_csl = attr["A_causal"]

    act_top1_10 = float(np.mean([p == y for p, y in zip(attr["pred_act"], eval_true_book)]))
    act_m5_10 = float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(attr["pred_act"], eval_true_book)]))
    csl_top1_10 = float(np.mean([p == y for p, y in zip(attr["pred_causal"], eval_true_book)]))
    csl_m5_10 = float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(attr["pred_causal"], eval_true_book)]))

    # 9 QA books only (ALL prompts end strictly in `\nAnswer:`)
    qa_idx = [i for i, y in enumerate(eval_true_book) if y != "L"]
    qa_cols = [i for i, b in enumerate(lib.book_names) if b != "L"]
    true_9 = [eval_true_book[i] for i in qa_idx]
    pred_act_9 = [lib.book_names[qa_cols[int(np.argmax(A_act[i, qa_cols]))]] for i in qa_idx]
    pred_csl_9 = [lib.book_names[qa_cols[int(np.argmax(A_csl[i, qa_cols]))]] for i in qa_idx]
    act_top1_9 = float(np.mean([p == y for p, y in zip(pred_act_9, true_9)]))
    act_m5_9 = float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(pred_act_9, true_9)]))
    csl_top1_9 = float(np.mean([p == y for p, y in zip(pred_csl_9, true_9)]))
    csl_m5_9 = float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(pred_csl_9, true_9)]))

    # Spearman correlation between A^act and A^causal per prompt
    sp_10 = [float(spearmanr(A_act[i], A_csl[i]).statistic) for i in range(len(eval_prompts))]
    sp_9 = [float(spearmanr(A_act[i, qa_cols], A_csl[i, qa_cols]).statistic) for i in qa_idx]
    sp_10 = [x for x in sp_10 if not np.isnan(x)]
    sp_9 = [x for x in sp_9 if not np.isnan(x)]

    # Target vs random causal KL AUROC
    target_kls = [float(A_csl[pi, ALL_BOOK_NAMES.index(yb)]) for pi, yb in enumerate(eval_true_book)]
    rand_kls = attr["A_causal_random"].tolist()
    csl_vs_rand_auroc = float(roc_auc_score([1] * len(target_kls) + [0] * len(rand_kls), target_kls + rand_kls))

    # Random-10% Mask Matched Filter (3 seeds)
    rand_mf = compute_random_matched_filter_attribution(
        model, tok, lib, eval_prompts, eval_true_book, seeds=(0, 1, 2),
    )

    return {
        "n_eval_prompts_10": len(eval_prompts),
        "n_eval_prompts_9qa": len(qa_idx),
        "trim_L": bool(trim_L),
        "spec_10": {
            "act_top1_acc": round(act_top1_10, 4),
            "act_macro5_acc": round(act_m5_10, 4),
            "causal_top1_acc": round(csl_top1_10, 4),
            "causal_macro5_acc": round(csl_m5_10, 4),
            "spearman_act_causal": round(float(np.mean(sp_10)) if sp_10 else 0.0, 4),
        },
        "spec_9qa": {
            "act_top1_acc": round(act_top1_9, 4),
            "act_macro5_acc": round(act_m5_9, 4),
            "causal_top1_acc": round(csl_top1_9, 4),
            "causal_macro5_acc": round(csl_m5_9, 4),
            "spearman_act_causal": round(float(np.mean(sp_9)) if sp_9 else 0.0, 4),
        },
        "random_matched_filter_3seed": rand_mf,
        "mean_target_causal_kl": round(float(np.mean(target_kls)), 4),
        "mean_random_causal_kl": round(float(np.mean(rand_kls)), 4),
        "causal_vs_random_auroc": round(csl_vs_rand_auroc, 4),
    }


def _summarize_variant(lib: Any, suff: Dict[str, Any] | None = None) -> Dict[str, Any]:
    idx_L = lib.row_names.index("L")
    idx_L_only = lib.row_names.index("L_only")
    l_diff = float(np.max(np.abs(lib.removal_margin[idx_L] - lib.removal_margin[idx_L_only])))
    out = {
        "ddi_macro5": lib.ddi_macro5,
        "ddi_fine9": lib.ddi_fine9,
        "mean_spec_fine9": round(lib.mean_spec_fine9, 4),
        "L_vs_L_only_max_diff": round(l_diff, 4),
        "mu_depth": {b: round(lib.books[b].mu_depth, 3) for b in ALL_BOOK_NAMES},
        "hydra_interactions": lib.hydra_interactions,
    }
    if suff is not None:
        out["sufficiency_rho025"] = suff
    return out


def plot_exp06_v2(out: Dict[str, Any], lib_main: Any, tag: str, fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))

    # Panel 1: Discovery Comparison (Pullback vs AttrPatch vs AttrPatch+AttnHead)
    ax = axes[0, 0]
    variants = ["pullback", "attr_patch", "attr_patch_attn_cconf"]
    v_labels = ["Pullback\n(Fixed L)", "AttrPatch\n(MLP)", "AttrPatch+\nAttnHead(C_conf)"]
    m5_t1 = [out["test_A1_variants"][v]["ddi_macro5"]["ddi_top1"] for v in variants]
    f9_t1 = [out["test_A1_variants"][v]["ddi_fine9"]["ddi_top1"] for v in variants]
    f9_sp = [out["test_A1_variants"][v]["mean_spec_fine9"] for v in variants]
    x = np.arange(len(variants))
    w = 0.25
    ax.bar(x - w, m5_t1, width=w, label="Macro-5 DDI Top-1", color="#4C78A8")
    ax.bar(x, f9_t1, width=w, label="Fine-9 DDI Top-1", color="#F58518")
    ax.bar(x + w, f9_sp, width=w, label="Fine-9 Spec", color="#54A24B")
    for xi, (a, b, c) in enumerate(zip(m5_t1, f9_t1, f9_sp)):
        ax.text(xi - w, a + 0.02, f"{a:.2f}", ha="center", fontsize=8)
        ax.text(xi, b + 0.02, f"{b:.2f}", ha="center", fontsize=8)
        ax.text(xi + w, c + 0.02, f"{c:.2f}", ha="center", fontsize=8)
    ax.axhline(0.70, color="gray", linestyle="--", linewidth=1, label="0.70 threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(v_labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score")
    ax.set_title("Test A1: Causal Discovery Ablation (CAL)", fontsize=10.5)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Test A2 Spec-10% vs Random-10% Matched Filter (9 QA Books vs 10 Books)
    ax = axes[0, 1]
    a2 = out["test_A2"]
    cats = ["Act 9-QA\nFine-9", "Rand-10%\n9-QA", "Act 9-QA\nMacro-5", "Causal 9-QA\nMacro-5", "Act 10-Bk\nFine-10", "Rand-10%\n10-Bk"]
    vals = [
        a2["spec_9qa"]["act_top1_acc"],
        a2["random_matched_filter_3seed"]["mean_acc_9qa"],
        a2["spec_9qa"]["act_macro5_acc"],
        a2["spec_9qa"]["causal_macro5_acc"],
        a2["spec_10"]["act_top1_acc"],
        a2["random_matched_filter_3seed"]["mean_acc_10"],
    ]
    colors = ["#4C78A8", "#BAB0AC", "#72B7B2", "#E45756", "#F58518", "#BAB0AC"]
    bars = ax.bar(cats, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Held-Out EVAL Accuracy")
    ax.set_title(
        f"Test A2: Blind Attribution (Spec-10% vs Random-10% Filter)\n"
        f"9-QA Spearman(A^act, A^causal)={a2['spec_9qa']['spearman_act_causal']:.3f}",
        fontsize=10.5,
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Spatial Severity Sweep & Module Types (Gain Drop vs True Residual Drift)
    ax = axes[1, 0]
    sp_rows = out["test_A3"]["spatial_lesions"]
    # Group by scenario type: 3-layer@0.1, 3-layer@0.5, 3-layer@0.7, 1-layer, both(MLP+Attn)
    groups = [
        ("3L @0.1", [r for r in sp_rows if r["group"] == "3layer_0.1"]),
        ("3L @0.5", [r for r in sp_rows if r["group"] == "3layer_0.5"]),
        ("3L @0.7", [r for r in sp_rows if r["group"] == "3layer_0.7"]),
        ("1-Layer", [r for r in sp_rows if r["group"] == "1layer"]),
        ("MLP+Attn", [r for r in sp_rows if r["group"] == "both"]),
    ]
    gx = np.arange(len(groups))
    g_iou = [float(np.mean([r["iou_gain_drop"] for r in rs])) for _, rs in groups]
    d_iou = [float(np.mean([r["iou_res_drift"] for r in rs])) for _, rs in groups]
    m_acc = [float(np.mean([r["module_hit"] for r in rs])) for _, rs in groups]
    ax.bar(gx - w, g_iou, width=w, label="Gain Drop IoU", color="#54A24B")
    ax.bar(gx, d_iou, width=w, label="True Residual Drift IoU", color="#E45756")
    ax.bar(gx + w, m_acc, width=w, label="Module-Type Acc", color="#4C78A8")
    for xi, (g, d, m) in enumerate(zip(g_iou, d_iou, m_acc)):
        ax.text(xi - w, g + 0.02, f"{g:.2f}", ha="center", fontsize=8)
        ax.text(xi, d + 0.02, f"{d:.2f}", ha="center", fontsize=8)
        ax.text(xi + w, m + 0.02, f"{m:.2f}", ha="center", fontsize=8)
    ax.axhline(0.85, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score / IoU")
    ax.set_title(
        f"Test A3: Spatial Localization vs True Residual Drift\n"
        f"Overall Gain IoU={out['test_A3']['spatial_mean_iou_gain']:.3f} vs Drift IoU={out['test_A3']['spatial_mean_iou_res_drift']:.3f}",
        fontsize=10.5,
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Sufficiency Suff_i(C_i; B, rho=0.25) Target vs Off-Target Recovery
    ax = axes[1, 1]
    suff = out["test_A1_variants"]["attr_patch_attn_cconf"]["sufficiency_rho025"]["per_book"]
    bks = list(suff.keys())
    t_rec = [suff[b]["target_recovery"] for b in bks]
    o_rec = [suff[b]["off_target_recovery"] for b in bks]
    bx = np.arange(len(bks))
    wb = 0.36
    ax.bar(bx - wb / 2, t_rec, width=wb, label="Target Recovery", color="#4C78A8")
    ax.bar(bx + wb / 2, o_rec, width=wb, label="Off-Target Recovery", color="#F58518")
    ax.set_xticks(bx)
    ax.set_xticklabels(bks, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Recovery Fraction vs B-Only")
    ax.set_title(
        f"Backbone-Conditioned Sufficiency (rho=0.25)\n"
        f"Mean Target={out['test_A1_variants']['attr_patch_attn_cconf']['sufficiency_rho025']['mean_target_recovery']:.3f} "
        f"vs Off-Target={out['test_A1_variants']['attr_patch_attn_cconf']['sufficiency_rho025']['mean_off_target_recovery']:.3f}",
        fontsize=10.5,
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Battery A v2 — Audited Circuit Library & Model Atlas ({tag})", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Experiment 06 v2 (Battery A Revised): Zero-Leakage Circuit Library & Model Atlas."
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", default="qwen25_05b")
    ap.add_argument("--knockout-frac", type=float, default=0.10)
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    ap.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda:0, mps, ...")
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--resume-artifacts", action="store_true", help="Load saved atlas/lib_pullback/lib_attr_attn from reports/artifacts/exp06_v2_<tag>/")
    args = ap.parse_args()

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    model, tok = load_model_and_tokenizer(
        args.model, dtype=args.dtype, num_threads=args.num_threads, device=args.device,
    )
    dims = get_model_dims(model)
    L = dims["num_layers"]
    edit_layers = list(range(max(1, int(round(0.17 * L))), L - 1))
    art_dir = REPORTS_DIR / "artifacts" / f"exp06_v2_{args.tag}"

    if args.resume_artifacts and (art_dir / "atlas.json").exists():
        atlas = ModelAtlas.load(art_dir)
        lib_pb = CircuitLibrary.load(art_dir / "lib_pullback")
        lib_ap_attn = CircuitLibrary.load(art_dir / "lib_attr_attn")
        print(
            f"=== EXP06 v2 ({args.tag}) [RESUMED] | device={get_model_device(model)} dtype={args.dtype} "
            f"| L={L} edit={edit_layers[0]}..{edit_layers[-1]} | CAL stats={atlas.healthy_cal_stats} ==="
        )
        print(f"  [Test A1 - Pullback]   Macro-5={lib_pb.ddi_macro5} | Fine-9={lib_pb.ddi_fine9}")
        print(f"  [Test A1 - Attr+Attn]  Macro-5={lib_ap_attn.ddi_macro5} | Fine-9={lib_ap_attn.ddi_fine9}")
    else:
        # Build Atlas strictly on CAL (captures baseline_h_in and CAL-only thresholds)
        atlas = build_model_atlas(model, tok, bench, split="cal")
        print(
            f"=== EXP06 v2 ({args.tag}) | device={get_model_device(model)} dtype={args.dtype} "
            f"| L={L} edit={edit_layers[0]}..{edit_layers[-1]} | CAL stats={atlas.healthy_cal_stats} ==="
        )

        # Test A1 Variants: Pullback vs AttrPatch (MLP-only) vs AttrPatch+AttnHead(C_conf)
        lib_pb = build_circuit_library(
            model, tok, bench, edit_layers=edit_layers, knockout_frac=args.knockout_frac,
            split="cal", scoring_mode="pullback", attn_head_cconf=False,
        )
        print(f"  [Test A1 - Pullback]   Macro-5={lib_pb.ddi_macro5} | Fine-9={lib_pb.ddi_fine9}")

        lib_ap_attn = build_circuit_library(
            model, tok, bench, edit_layers=edit_layers, knockout_frac=args.knockout_frac,
            split="cal", scoring_mode="attr_patch", attn_head_cconf=True,
        )
        print(f"  [Test A1 - Attr+Attn]  Macro-5={lib_ap_attn.ddi_macro5} | Fine-9={lib_ap_attn.ddi_fine9}")

        atlas.save(art_dir)
        lib_ap_attn.save(art_dir / "lib_attr_attn")
        lib_pb.save(art_dir / "lib_pullback")

    # Exact AttrPatch (MLP-only) differs from AttrPatch+AttnHead ONLY on row `C_conf`
    cal_diag = build_diag_items(bench, split="cal")
    rem_ap = lib_ap_attn.removal_margin.copy()
    cc_row = lib_ap_attn.row_names.index("C_conf")
    with _knockout_channel_masks(model, lib_ap_attn.books["C_conf"].spec_mask, attn_head_masks=None):
        ko_cc_m, _ = _evaluate_suite_margins_and_accs(model, tok, cal_diag, book_names=ALL_BOOK_NAMES)
    for ci, bcol in enumerate(ALL_BOOK_NAMES):
        rem_ap[cc_row, ci] = float(lib_ap_attn.baseline_margins[bcol] - ko_cc_m[bcol])
    ddi_m5_ap, spec_m5_ap, _ = _compute_ddi_and_spec(
        rem_ap, lib_ap_attn.row_names, ALL_BOOK_NAMES, lib_ap_attn.baseline_margins,
        lib_ap_attn.chance_margins, list(MACRO5_GROUPS.items()),
    )
    ddi_f9_ap, spec_f9_ap, mean_spec_f9_ap = _compute_ddi_and_spec(
        rem_ap, lib_ap_attn.row_names, ALL_BOOK_NAMES, lib_ap_attn.baseline_margins,
        lib_ap_attn.chance_margins, [(b, [b]) for b in QA_BOOK_NAMES],
    )
    print(f"  [Test A1 - AttrPatch]  Macro-5={ddi_m5_ap} | Fine-9={ddi_f9_ap}")

    suff_pb = compute_backbone_sufficiency(model, tok, lib_pb, cal_diag, keep_frac=0.25)
    suff_ap_attn = compute_backbone_sufficiency(model, tok, lib_ap_attn, cal_diag, keep_frac=0.25)

    # Test A2 on held-out EVAL (using Pullback fixed-L AND AttrPatch+AttnHead)
    eval_diag = build_diag_items(bench, split="eval")
    a2_pb = _eval_test_a2(model, tok, lib_pb, eval_diag, trim_L=True)
    a2_ap = _eval_test_a2(model, tok, lib_ap_attn, eval_diag, trim_L=True)
    print(f"  [Test A2 - Pullback]   9-QA Act={a2_pb['spec_9qa']['act_top1_acc']:.3f} vs Rand-10%={a2_pb['random_matched_filter_3seed']['mean_acc_9qa']:.3f} | Sp={a2_pb['spec_9qa']['spearman_act_causal']:.3f}")
    print(f"  [Test A2 - Attr+Attn]  9-QA Act={a2_ap['spec_9qa']['act_top1_acc']:.3f} vs Rand-10%={a2_ap['random_matched_filter_3seed']['mean_acc_9qa']:.3f} | Sp={a2_ap['spec_9qa']['spearman_act_causal']:.3f}")

    # Choose primary library for Test A3 based on Macro-5 DDI norm (AttrPatch+AttnHead vs Pullback)
    lib_primary = lib_ap_attn if lib_ap_attn.ddi_macro5["ddi_norm"] >= lib_pb.ddi_macro5["ddi_norm"] else lib_pb
    primary_name = "attr_patch_attn_cconf" if lib_primary is lib_ap_attn else "pullback"

    # ---- Test A3: Non-Tautological Blind Lesion Diagnosis (ZERO EVAL baseline leakage!) ----
    # 3.1 Healthy Null: (a) Unperturbed on EVAL, (b) Benign 0.5% weight noise on EVAL
    diag_null_clean = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib_primary, eval_diag)
    snap_mlp = snapshot_mlp_down_weights(model)
    all_layers = get_transformer_layers(model)
    g_gen = torch.Generator(device="cpu").manual_seed(777)
    try:
        with torch.no_grad():
            for li in range(L):
                w = all_layers[li].mlp.down_proj.weight
                std = float(w.float().std().item()) * 0.005
                noise = torch.randn(w.shape, generator=g_gen, dtype=torch.float32) * std
                w.add_(noise.to(device=w.device, dtype=w.dtype))
        diag_null_noise = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib_primary, eval_diag)
    finally:
        restore_mlp_down_weights(model, snap_mlp)

    healthy_fa = float(np.mean([1.0 if diag_null_clean["is_lesioned"] else 0.0, 1.0 if diag_null_noise["is_lesioned"] else 0.0]))
    print(f"  [Test A3] Healthy Null (no EVAL oracle!): clean={diag_null_clean['is_lesioned']} (drop={diag_null_clean['max_behav_drop']:.3f}), 0.5%noise={diag_null_noise['is_lesioned']} (drop={diag_null_noise['max_behav_drop']:.3f})")

    # 3.2 Five perturbed functional lesions (tested on BOTH primary and pullback if different)
    func_targets = ["F_capital", "R_arith", "R_bool", "C_conf", "L"]
    func_rows = []
    for idx_f, bname in enumerate(func_targets):
        restore_mlp_down_weights(model, snap_mlp)
        a_snap = _apply_perturbed_book_lesion(model, lib_primary, [bname], keep_frac=0.80, damp_scale=0.05, seed=100 + idx_f)
        try:
            d_res = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib_primary, eval_diag)
        finally:
            _restore_attn_snap(model, a_snap)
        true_m5 = _book_to_macro5(bname)
        func_rows.append({
            "true_book": bname,
            "true_macro5": true_m5,
            "is_lesioned": d_res["is_lesioned"],
            "pred_book_top1": d_res["pred_book_top1"],
            "pred_macro5_top1": d_res["pred_macro5_top1"],
            "fine_hit": bool(d_res["pred_book_top1"] == bname),
            "macro5_hit": bool(d_res["pred_macro5_top1"] == true_m5),
            "max_behav_drop": d_res["max_behav_drop"],
            "top_cos": d_res["cos_scores"].get(d_res["pred_book_top1"], 0.0),
        })
    restore_mlp_down_weights(model, snap_mlp)
    func_m5_acc = float(np.mean([r["macro5_hit"] for r in func_rows]))
    func_fine_acc = float(np.mean([r["fine_hit"] for r in func_rows]))
    print(f"  [Test A3] 5 Functional Lesions ({primary_name}): Macro-5 Top-1={func_m5_acc:.3f} | Fine-10 Top-1={func_fine_acc:.3f}")

    # 3.3 Harder Spatial Lesions: severity sweep {0.1, 0.5, 0.7} + 1-layer + simultaneous MLP+Attn
    mid_base = [min(L - 3, max(4, L // 2 - 1)), min(L - 2, max(5, L // 2)), min(L - 1, max(6, L // 2 + 1))]
    late_base = [L - 6, L - 5, L - 4]
    early_base = [2, 3, 4]
    spatial_specs: List[Tuple[str, str, str, List[int], float]] = []
    for sc in (0.1, 0.5, 0.7):
        grp = f"3layer_{sc}"
        for sname, _grp, mtype, win in [
            (f"early_mlp@{sc}", grp, "mlp", early_base),
            (f"early_attn@{sc}", grp, "attn", early_base),
            (f"mid_mlp@{sc}", grp, "mlp", mid_base),
            (f"mid_attn@{sc}", grp, "attn", mid_base),
            (f"late_mlp@{sc}", grp, "mlp", late_base),
            (f"late_attn@{sc}", grp, "attn", late_base),
        ]:
            spatial_specs.append((sname, grp, mtype, win, sc))
    # 1-layer lesions
    spatial_specs.extend([
        ("L03_mlp@0.1", "1layer", "mlp", [3], 0.1),
        ("L11_mlp@0.1", "1layer", "mlp", [min(11, L - 3)], 0.1),
        ("L19_attn@0.1", "1layer", "attn", [min(19, L - 2)], 0.1),
    ])
    # Simultaneous MLP+Attn ("both") lesions
    spatial_specs.extend([
        ("mid_both@0.1", "both", "both", mid_base, 0.1),
        ("late_both@0.1", "both", "both", late_base, 0.1),
        ("mid_both@0.5", "both", "both", mid_base, 0.5),
    ])

    spatial_rows = []
    for sp_name, grp, mod_type, win_layers, sc in spatial_specs:
        if mod_type == "mlp":
            kw = {"mlp_scales": {li: sc for li in win_layers}}
        elif mod_type == "attn":
            kw = {"attn_scales": {li: sc for li in win_layers}}
        else:
            kw = {"mlp_scales": {li: sc for li in win_layers}, "attn_scales": {li: sc for li in win_layers}}
        with scale_sublayers(model, **kw):
            d_res = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib_primary, eval_diag)
        iou_gain = _iou(d_res["pred_layers_gain_drop"], win_layers)
        iou_drift = _iou(d_res["pred_layers_res_drift"], win_layers)
        iou_raw = _iou(d_res["pred_layers_raw_diff"], win_layers)
        spatial_rows.append({
            "name": sp_name,
            "group": grp,
            "scale": sc,
            "true_module": mod_type,
            "true_layers": win_layers,
            "is_lesioned": d_res["is_lesioned"],
            "pred_module": d_res["pred_module"],
            "module_hit": bool(d_res["pred_module"] == mod_type),
            "pred_layers_gain_drop": d_res["pred_layers_gain_drop"],
            "pred_layers_res_drift": d_res["pred_layers_res_drift"],
            "pred_layers_raw_diff": d_res["pred_layers_raw_diff"],
            "iou_gain_drop": round(iou_gain, 4),
            "iou_res_drift": round(iou_drift, 4),
            "iou_raw_diff": round(iou_raw, 4),
            "max_gain_drop": d_res["max_gain_drop"],
        })

    sp_mod_acc = float(np.mean([r["module_hit"] for r in spatial_rows]))
    sp_iou_gain = float(np.mean([r["iou_gain_drop"] for r in spatial_rows]))
    sp_iou_drift = float(np.mean([r["iou_res_drift"] for r in spatial_rows]))
    sp_iou_raw = float(np.mean([r["iou_raw_diff"] for r in spatial_rows]))
    print(f"  [Test A3] {len(spatial_rows)} Spatial Lesions: Module Acc={sp_mod_acc:.3f} | Gain IoU={sp_iou_gain:.3f} vs ResDrift IoU={sp_iou_drift:.3f} (RawSublayer={sp_iou_raw:.3f})")

    # 3.4 Two compound two-book lesions (NNLS)
    compound_pairs = [("F_capital", "R_arith"), ("R_bool", "C_conf")]
    comp_rows = []
    for ci, (b1, b2) in enumerate(compound_pairs):
        restore_mlp_down_weights(model, snap_mlp)
        a_snap = _apply_perturbed_book_lesion(model, lib_primary, [b1, b2], keep_frac=0.85, damp_scale=0.05, seed=200 + ci)
        try:
            d_res = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib_primary, eval_diag)
        finally:
            _restore_attn_snap(model, a_snap)
        top2_set = set(d_res["nnls_top2"])
        true_set = {b1, b2}
        top2_m5 = {_book_to_macro5(x) for x in top2_set}
        true_m5 = {_book_to_macro5(b1), _book_to_macro5(b2)}
        comp_rows.append({
            "true_books": [b1, b2],
            "is_lesioned": d_res["is_lesioned"],
            "nnls_top2": d_res["nnls_top2"],
            "exact_pair_hit": bool(top2_set == true_set),
            "macro5_pair_hit": bool(top2_m5 == true_m5),
            "recall_2": len(top2_set & true_set) / 2.0,
            "nnls_top4_weights": dict(list(d_res["nnls_weights"].items())[:4]),
        })
    restore_mlp_down_weights(model, snap_mlp)

    out = {
        "model_id": args.model,
        "tag": args.tag,
        "dtype": args.dtype,
        "device": str(get_model_device(model)),
        "dims": dims,
        "edit_layers": edit_layers,
        "knockout_frac": args.knockout_frac,
        "atlas_cal_stats": atlas.healthy_cal_stats,
        "primary_library": primary_name,
        "test_A1_variants": {
            "pullback": _summarize_variant(lib_pb, suff_pb),
            "attr_patch": {
                "ddi_macro5": ddi_m5_ap,
                "ddi_fine9": ddi_f9_ap,
                "mean_spec_fine9": round(mean_spec_f9_ap, 4),
                "spec_per_book": {**spec_f9_ap, **{f"macro_{k}": v for k, v in spec_m5_ap.items()}},
                "L_vs_L_only_max_diff": _summarize_variant(lib_ap_attn)["L_vs_L_only_max_diff"],
                "mu_depth": {b: round(lib_ap_attn.books[b].mu_depth, 3) for b in ALL_BOOK_NAMES},
                "hydra_interactions": lib_ap_attn.hydra_interactions,
            },
            "attr_patch_attn_cconf": _summarize_variant(lib_ap_attn, suff_ap_attn),
        },
        "test_A2": a2_pb if primary_name == "pullback" else a2_ap,
        "test_A2_pullback": a2_pb,
        "test_A2_attr_attn": a2_ap,
        "test_A3": {
            "healthy_null": {
                "clean_eval": {
                    "is_lesioned": diag_null_clean["is_lesioned"],
                    "max_gain_drop": diag_null_clean["max_gain_drop"],
                    "max_behav_drop": diag_null_clean["max_behav_drop"],
                },
                "noise_0p5pct_eval": {
                    "is_lesioned": diag_null_noise["is_lesioned"],
                    "max_gain_drop": diag_null_noise["max_gain_drop"],
                    "max_behav_drop": diag_null_noise["max_behav_drop"],
                },
                "false_alarm_rate": round(healthy_fa, 4),
            },
            "functional_lesions": func_rows,
            "functional_macro5_top1": round(func_m5_acc, 4),
            "functional_fine10_top1": round(func_fine_acc, 4),
            "spatial_lesions": spatial_rows,
            "spatial_module_acc": round(sp_mod_acc, 4),
            "spatial_mean_iou_gain": round(sp_iou_gain, 4),
            "spatial_mean_iou_res_drift": round(sp_iou_drift, 4),
            "spatial_mean_iou_raw": round(sp_iou_raw, 4),
            "compound_lesions": comp_rows,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = REPORTS_DIR / f"exp06_v2_circuit_library_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    fig_path = FIGURES_DIR / f"exp06_v2_circuit_library_{args.tag}.png"
    plot_exp06_v2(out, lib_primary, args.tag, fig_path)
    print(f"=== EXP06 v2 COMPLETE ({args.tag}) in {out['elapsed_s']:.1f}s -> {out_path} | fig={fig_path} ===")


if __name__ == "__main__":
    main()
