#!/usr/bin/env python3
"""Experiment 06 (Battery A): Circuit Library & Model Atlas.

Tests:
  A1: 9 QA books + L Backbone removal-signature matrix Delta^(margin), Macro-5 & Fine-9
      DDI, chance-normalized Specificity, pairwise Hydra interactions, random & L_only ctrls.
  A2: Blind prompt attribution (ZERO keyword probes!) via A_i^act(x) and A_i^causal(x).
  A3: Forward-only blind lesion diagnosis (forbids .parameters()/weights!):
        - Healthy Null (target: 0.00 false alarm)
        - 5 perturbed functional book lesions (Macro-5 Top-1 >= 0.80)
        - 6 spatial lesions (early/mid/late x MLP/Attn): Module-Type & Window IoU
          comparing gain drop rho_mod^(l) vs raw residual diff baseline
        - 2 compound two-book lesions (NNLS decomposition)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import build_all_benchmarks
from rcore.env import FIGURES_DIR, REPORTS_DIR, get_model_dims, get_transformer_layers, load_model_and_tokenizer
from rcore.hooks import scale_sublayers
from rcore.library import (
    ALL_BOOK_NAMES,
    MACRO5_GROUPS,
    QA_BOOK_NAMES,
    ForwardOnlyModelWrapper,
    _book_to_macro5,
    _select_global_top_mask,
    attribute_prompt_circuits,
    build_diag_items,
    diagnose_model_lesion,
    discover_atlas_and_library,
)
from rcore.operators import restore_mlp_down_weights, snapshot_mlp_down_weights


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


def _apply_perturbed_book_lesion(
    model: Any,
    library: Any,
    book_names: Sequence[str],
    *,
    top_frac: float = 0.10,
    keep_frac: float = 0.80,
    damp_scale: float = 0.05,
    seed: int = 99,
) -> None:
    """Apply a perturbed/partial lesion on specialist channel(s) so diagnosis is non-trivial."""
    rng = np.random.default_rng(seed)
    all_layers = get_transformer_layers(model)
    masks = [
        _select_global_top_mask(library.books[bname].spec_scores, top_frac)
        if top_frac != library.knockout_frac
        else library.books[bname].spec_mask
        for bname in book_names
    ]
    with torch.no_grad():
        for li in library.edit_layers:
            union_m = np.zeros(library.intermediate_size, dtype=bool)
            for m in masks:
                union_m |= m[li]
            idxs = np.flatnonzero(union_m)
            if len(idxs) == 0:
                continue
            n_pick = max(1, int(round(len(idxs) * keep_frac)))
            picked = rng.choice(idxs, size=n_pick, replace=False)
            w = all_layers[li].mlp.down_proj.weight
            w[:, torch.from_numpy(picked).to(w.device)] *= float(damp_scale)


def plot_exp06(out: Dict[str, Any], lib: Any, tag: str, fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # Panel 1: Normalized Removal-Signature Matrix (positive-is-damage)
    ax = axes[0, 0]
    dyn = np.array([
        max(lib.baseline_margins[b] - lib.chance_margins.get(b, 0.0), 0.25) if b != "L" else 1.0
        for b in lib.book_names
    ])
    mat = lib.removal_margin / dyn[None, :]
    vmax = float(np.percentile(np.abs(mat), 97)) or 1.0
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.5 * vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(lib.book_names)))
    ax.set_xticklabels(lib.book_names, rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(lib.row_names)))
    ax.set_yticklabels(lib.row_names, fontsize=8)
    ax.set_title(
        f"Test A1: Removal Signature (norm margin drop)\n"
        f"Macro-5 DDI top1={out['test_A1']['ddi_macro5']['ddi_top1']:.2f} | "
        f"Fine-9 Spec={out['test_A1']['mean_spec_fine9']:.3f}",
        fontsize=10,
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 2: Layer Energy Profiles & Depth Center-of-Mass
    ax = axes[0, 1]
    layers_x = np.arange(lib.num_layers)
    for bname in ("F_capital", "F_general", "R_arith", "R_bool", "R_seq", "C_conf", "L"):
        bk = lib.books[bname]
        ax.plot(layers_x, bk.layer_weights, marker=".", label=f"{bname} (mu={bk.mu_depth:.1f})")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Normalized Energy Weight w_l")
    ax.set_title("Circuit Book Depth Profiles & COM (CAL)", fontsize=10)
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)

    # Panel 3: Blind Prompt Attribution (Test A2)
    ax = axes[1, 0]
    a2 = out["test_A2"]
    cats = ["Act\nFine-10", "Act\nMacro-5", "Causal KL\nFine-10", "Causal KL\nMacro-5"]
    vals = [a2["act_top1_acc"], a2["act_macro5_acc"], a2["causal_top1_acc"], a2["causal_macro5_acc"]]
    bars = ax.bar(cats, vals, color=["#4C78A8", "#72B7B2", "#F58518", "#E45756"])
    ax.axhline(0.10, color="gray", linestyle="--", linewidth=1, label="10-class chance (0.10)")
    ax.axhline(0.20, color="black", linestyle=":", linewidth=1, label="Macro-5 chance (0.20)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Held-Out EVAL Accuracy")
    ax.set_title(f"Test A2: Zero-Probe Blind Prompt Attribution\nCausal Target-vs-Random AUROC={a2['causal_vs_random_auroc']:.3f}", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Spatial Lesion Localization (Gain Drop vs Raw Diff)
    ax = axes[1, 1]
    sp_rows = out["test_A3"]["spatial_lesions"]
    labels = [r["name"] for r in sp_rows]
    iou_gain = [r["iou_gain_drop"] for r in sp_rows]
    iou_raw = [r["iou_raw_diff"] for r in sp_rows]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, iou_gain, width=w, label="Gain Drop rho_mod^(l)", color="#54A24B")
    ax.bar(x + w / 2, iou_raw, width=w, label="Raw Residual Diff", color="#B279A2")
    ax.axhline(0.85, color="black", linestyle="--", linewidth=1, label="Target IoU >= 0.85")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Layer Window IoU")
    ax.set_title(
        f"Test A3: Forward-Only Spatial Localization\n"
        f"Gain IoU={out['test_A3']['spatial_mean_iou_gain']:.3f} vs Raw={out['test_A3']['spatial_mean_iou_raw']:.3f}",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"Battery A — Circuit Library & Model Atlas ({tag})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", default="qwen25_05b")
    ap.add_argument("--knockout-frac", type=float, default=0.10)
    args = ap.parse_args()

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    dims = get_model_dims(model)
    L = dims["num_layers"]
    edit_layers = list(range(max(1, int(round(0.17 * L))), L - 1))

    # Build Atlas + CircuitLibrary strictly on CAL
    t_build = time.perf_counter()
    atlas, lib = discover_atlas_and_library(
        model, tok, bench, edit_layers=edit_layers, knockout_frac=args.knockout_frac, split="cal",
    )
    build_s = time.perf_counter() - t_build

    art_dir = REPORTS_DIR / "artifacts" / f"exp06_{args.tag}"
    atlas.save(art_dir)
    lib.save(art_dir)

    print(f"=== EXP06 BATTERY A ({args.tag}) | L={L} edit_layers={edit_layers[0]}..{edit_layers[-1]} | build={build_s:.1f}s ===")
    print("  [Test A1] Macro-5 DDI:", lib.ddi_macro5)
    print("  [Test A1] Fine-9  DDI:", lib.ddi_fine9)
    print("  [Test A1] Book COMs  :", {b: round(lib.books[b].mu_depth, 2) for b in ALL_BOOK_NAMES})
    print("  [Test A1] Hydra R_syll vs R_bool:", lib.hydra_interactions["R_syll_vs_R_bool"])
    print("  [Test A1] Hydra L04-08 vs L14-22:", lib.hydra_interactions["L04_08_vs_L14_22"])

    # ---- Test A2: Blind Prompt Attribution on held-out EVAL ----
    eval_diag = build_diag_items(bench, split="eval")
    eval_prompts: List[str] = []
    eval_true_book: List[str] = []
    for bname in ALL_BOOK_NAMES:
        items = eval_diag[bname]
        ps = items if bname == "L" else [it.prompt for it in items]
        eval_prompts.extend(ps)
        eval_true_book.extend([bname] * len(ps))

    attr = attribute_prompt_circuits(model, tok, lib, eval_prompts)
    act_top1 = np.mean([p == y for p, y in zip(attr["pred_act"], eval_true_book)])
    act_m5 = np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(attr["pred_act"], eval_true_book)])
    csl_top1 = np.mean([p == y for p, y in zip(attr["pred_causal"], eval_true_book)])
    csl_m5 = np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(attr["pred_causal"], eval_true_book)])

    target_kls = [float(attr["A_causal"][pi, ALL_BOOK_NAMES.index(yb)]) for pi, yb in enumerate(eval_true_book)]
    rand_kls = attr["A_causal_random"].tolist()
    csl_vs_rand_auroc = float(roc_auc_score([1] * len(target_kls) + [0] * len(rand_kls), target_kls + rand_kls))

    test_a2 = {
        "n_eval_prompts": len(eval_prompts),
        "act_top1_acc": round(float(act_top1), 4),
        "act_macro5_acc": round(float(act_m5), 4),
        "causal_top1_acc": round(float(csl_top1), 4),
        "causal_macro5_acc": round(float(csl_m5), 4),
        "mean_target_causal_kl": round(float(np.mean(target_kls)), 4),
        "mean_random_causal_kl": round(float(np.mean(rand_kls)), 4),
        "causal_vs_random_auroc": round(csl_vs_rand_auroc, 4),
    }
    print(f"  [Test A2] Blind Attribution: Act=(Fine={act_top1:.3f}, M5={act_m5:.3f}) | "
          f"Causal=(Fine={csl_top1:.3f}, M5={csl_m5:.3f}) | TargetKL={test_a2['mean_target_causal_kl']:.3f} vs Rand={test_a2['mean_random_causal_kl']:.3f} (AUROC={csl_vs_rand_auroc:.3f})")

    # ---- Test A3: Forward-Only Blind Lesion Diagnosis ----
    # Measure healthy EVAL baseline margins once (used as healthy reference for EVAL diag_items)
    from rcore.library import _evaluate_suite_margins_and_accs
    fw_healthy = ForwardOnlyModelWrapper(model)
    healthy_eval_margins, _ = _evaluate_suite_margins_and_accs(fw_healthy, tok, eval_diag, book_names=ALL_BOOK_NAMES)

    # 3.1 Healthy Null
    diag_null = diagnose_model_lesion(fw_healthy, tok, atlas, lib, eval_diag, baseline_margins=healthy_eval_margins)
    healthy_false_alarm = 1.0 if diag_null["is_lesioned"] else 0.0
    print(f"  [Test A3] Healthy Null: is_lesioned={diag_null['is_lesioned']} (FA={healthy_false_alarm:.2f})")

    # 3.2 Five perturbed functional book lesions (1 per Macro-5 group)
    snap_mlp = snapshot_mlp_down_weights(model)
    func_targets = ["F_capital", "R_arith", "R_bool", "C_conf", "L"]
    func_rows = []
    for idx_f, bname in enumerate(func_targets):
        restore_mlp_down_weights(model, snap_mlp)
        _apply_perturbed_book_lesion(model, lib, [bname], keep_frac=0.80, damp_scale=0.05, seed=100 + idx_f)
        d_res = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib, eval_diag, baseline_margins=healthy_eval_margins)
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
    print(f"  [Test A3] 5 Functional Lesions: Macro-5 Top-1={func_m5_acc:.3f} | Fine-10 Top-1={func_fine_acc:.3f}")

    # 3.3 Six spatial lesions (early/mid/late x MLP/Attn)
    spatial_specs = [
        ("early_mlp", "mlp", [2, 3, 4]),
        ("early_attn", "attn", [2, 3, 4]),
        ("mid_mlp", "mlp", [10, 11, 12]),
        ("mid_attn", "attn", [10, 11, 12]),
        ("late_mlp", "mlp", [18, 19, 20]),
        ("late_attn", "attn", [18, 19, 20]),
    ]
    spatial_rows = []
    for sp_name, mod_type, win_layers in spatial_specs:
        kw = {"mlp_scales": {li: 0.1 for li in win_layers}} if mod_type == "mlp" else {"attn_scales": {li: 0.1 for li in win_layers}}
        with scale_sublayers(model, **kw):
            d_res = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib, eval_diag, baseline_margins=healthy_eval_margins)
        iou_gain = _iou(d_res["pred_layers_gain_drop"], win_layers)
        iou_raw = _iou(d_res["pred_layers_raw_diff"], win_layers)
        spatial_rows.append({
            "name": sp_name,
            "true_module": mod_type,
            "true_layers": win_layers,
            "is_lesioned": d_res["is_lesioned"],
            "pred_module": d_res["pred_module"],
            "module_hit": bool(d_res["pred_module"] == mod_type),
            "pred_layers_gain_drop": d_res["pred_layers_gain_drop"],
            "pred_layers_raw_diff": d_res["pred_layers_raw_diff"],
            "iou_gain_drop": round(iou_gain, 4),
            "iou_raw_diff": round(iou_raw, 4),
            "exact_gain": bool(d_res["pred_layers_gain_drop"] == win_layers),
        })
    sp_mod_acc = float(np.mean([r["module_hit"] for r in spatial_rows]))
    sp_iou_gain = float(np.mean([r["iou_gain_drop"] for r in spatial_rows]))
    sp_iou_raw = float(np.mean([r["iou_raw_diff"] for r in spatial_rows]))
    print(f"  [Test A3] 6 Spatial Lesions: Module Acc={sp_mod_acc:.3f} | Gain IoU={sp_iou_gain:.3f} vs Raw Diff IoU={sp_iou_raw:.3f}")

    # 3.4 Two compound two-book lesions (NNLS decomposition)
    compound_pairs = [("F_capital", "R_arith"), ("R_bool", "C_conf")]
    comp_rows = []
    for ci, (b1, b2) in enumerate(compound_pairs):
        restore_mlp_down_weights(model, snap_mlp)
        _apply_perturbed_book_lesion(model, lib, [b1, b2], keep_frac=0.85, damp_scale=0.05, seed=200 + ci)
        d_res = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib, eval_diag, baseline_margins=healthy_eval_margins)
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
    print("  [Test A3] 2 Compound Lesions (NNLS):", comp_rows)

    out = {
        "model_id": args.model,
        "tag": args.tag,
        "dims": dims,
        "edit_layers": edit_layers,
        "knockout_frac": args.knockout_frac,
        "test_A1": {
            "book_names": lib.book_names,
            "row_names": lib.row_names,
            "mu_depth": {b: round(lib.books[b].mu_depth, 3) for b in ALL_BOOK_NAMES},
            "ddi_macro5": lib.ddi_macro5,
            "ddi_fine9": lib.ddi_fine9,
            "spec_per_book": {k: round(v, 4) for k, v in lib.spec_per_book.items()},
            "mean_spec_fine9": round(lib.mean_spec_fine9, 4),
            "hydra_interactions": lib.hydra_interactions,
            "removal_margin": np.round(lib.removal_margin, 4).tolist(),
            "removal_acc": np.round(lib.removal_acc, 4).tolist(),
            "jaccard_raw": np.round(lib.jaccard_raw, 4).tolist(),
            "jaccard_spec": np.round(lib.jaccard_spec, 4).tolist(),
        },
        "test_A2": test_a2,
        "test_A3": {
            "healthy_null": {"is_lesioned": diag_null["is_lesioned"], "false_alarm_rate": healthy_false_alarm, "max_gain_drop": diag_null["max_gain_drop"], "max_behav_drop": diag_null["max_behav_drop"]},
            "functional_lesions": func_rows,
            "functional_macro5_top1": round(func_m5_acc, 4),
            "functional_fine10_top1": round(func_fine_acc, 4),
            "spatial_lesions": spatial_rows,
            "spatial_module_acc": round(sp_mod_acc, 4),
            "spatial_mean_iou_gain": round(sp_iou_gain, 4),
            "spatial_mean_iou_raw": round(sp_iou_raw, 4),
            "compound_lesions": comp_rows,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = REPORTS_DIR / f"exp06_circuit_library_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    fig_path = FIGURES_DIR / f"exp06_circuit_library_{args.tag}.png"
    plot_exp06(out, lib, args.tag, fig_path)
    print(f"=== EXP06 COMPLETE ({args.tag}) in {out['elapsed_s']:.1f}s -> {out_path} | fig={fig_path} ===")


if __name__ == "__main__":
    main()
