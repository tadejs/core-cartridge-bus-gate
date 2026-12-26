#!/usr/bin/env python3
"""Experiment 08 (Battery C): Micro-Jev System-1 Extreme Sparsity & Dense-vs-MoE Phase Diagram.

Integrates Shonu's (`@shonuudle` / `Cale_Experimentation`) 0-decode-token Micro-Jev protocol
into BLB Theory across two pruning scopes:
  - `all_layers`   : prunes all L transformer MLP layers (only Attn + Embed + Norms remain)
  - `blb_backbone` : preserves early token-feature MLPs (l/L < 0.17, e.g. L00-03 on 24L)
                     inside Backbone B to test whether early MLPs substitute for Qwen4's PLE.

Sweeps:
  - `full_100pct` teacher ceiling (with p50 latency)
  - `bare_0pct` (0% MLP kept on scope)
  - Sparsity ladder: keep_ratio in [0.20, 0.125, 0.05, 0.02, 0.01, 0.005, 0.001]
  - Scoring laws: pullback, loudness, l2 (all_layers), L_only, random
  - 4x4 Off-Task Specificity Matrix (pullback specialists at kr in {0.02, 0.005})
  - System-1 AUROC vs System-2 prose perplexity (`ppl_ratio` on L_eval[:6]) phase diagram.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import build_all_benchmarks, evaluate_perplexity
from rcore.env import (
    FIGURES_DIR,
    REPORTS_DIR,
    get_model_device,
    get_model_dims,
    get_transformer_layers,
    load_model_and_tokenizer,
)
from rcore.hooks import compute_down_pullback_gram
from rcore.micro_jev import (
    apply_micro_jev_pruning,
    audit_micro_jev_overlap,
    build_micro_jev_tasks,
    evaluate_micro_jev_task,
    resolve_label_token_ids,
    score_micro_jev_channels,
)
from rcore.operators import restore_mlp_down_weights, score_channels, snapshot_mlp_down_weights


TASK_ORDER = ("jev_shell", "jev_router", "jev_db_gate", "jev_bug")
KEEP_RATIOS = (0.20, 0.125, 0.05, 0.02, 0.01, 0.005, 0.001)
SPEC_KEEP_RATIOS = (0.02, 0.005)


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _safe_ppl_ratio(model: Any, tok: Any, passages: Sequence[str], base_ppl: float) -> float:
    try:
        ppl = evaluate_perplexity(model, tok, passages)
        if not math.isfinite(ppl):
            return 1e6
        return round(min(ppl / max(base_ppl, 1e-6), 1e6), 2)
    except Exception:
        return 1e6


def plot_exp08_single(data: Dict[str, Any], out_path: Path) -> None:
    tag = data["tag"]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    fig.suptitle(
        f"Exp08 (Battery C): Micro-Jev System-1 Extreme Sparsity — {tag} ({data['dims']['num_layers']}L)",
        fontsize=13.5,
        fontweight="bold",
    )

    # Panel A: jev_shell & jev_router AUROC curves (all_layers vs blb_backbone)
    ax = axes[0, 0]
    for task_name, ls_base in [("jev_shell", "-"), ("jev_router", "--")]:
        t_full = data["full_100pct"][task_name]["auroc"]
        ax.axhline(t_full, color="#888888" if task_name == "jev_shell" else "#aaaaaa", ls=":", lw=1.0)
        for scope, col, mk in [
            ("all_layers", "#1f77b4" if task_name == "jev_shell" else "#2ca02c", "o"),
            ("blb_backbone", "#ff7f0e" if task_name == "jev_shell" else "#9467bd", "s"),
        ]:
            pts = [
                r for r in data["curves"]
                if r["scope"] == scope and r["task"] == task_name and r["law"] == "pullback"
            ]
            pts.sort(key=lambda x: x["mlp_deleted_pct"])
            xs = [p["mlp_deleted_pct"] for p in pts]
            ys = [p["auroc"] for p in pts]
            ax.plot(xs, ys, marker=mk, ls=ls_base, color=col, lw=2.0, label=f"{task_name} ({scope}, pull)")
        # random control on all_layers
        r_pts = [
            r for r in data["curves"]
            if r["scope"] == "all_layers" and r["task"] == task_name and r["law"] == "random"
        ]
        r_pts.sort(key=lambda x: x["mlp_deleted_pct"])
        if task_name == "jev_shell":
            ax.plot(
                [p["mlp_deleted_pct"] for p in r_pts],
                [p["auroc"] for p in r_pts],
                "x:", color="#7f7f7f", lw=1.4, label="jev_shell (all_layers, rand)",
            )
    ax.axhline(0.5, color="black", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("MLP Channels Deleted on Scope (%)")
    ax.set_ylabel("0-Decode AUROC")
    ax.set_title("A. Pullback AUROC: all_layers vs. blb_backbone (L04+)")
    ax.set_ylim(0.30, 1.04)
    ax.set_xlim(78, 100.5)
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.3)

    # Panel B: Raw vs Calibrated Accuracy & Brier showdown (jev_shell, all_layers)
    ax = axes[0, 1]
    for law, col, mk in [("pullback", "#1f77b4", "o"), ("loudness", "#d62728", "^")]:
        pts = [
            r for r in data["curves"]
            if r["scope"] == "all_layers" and r["task"] == "jev_shell" and r["law"] == law
        ]
        pts.sort(key=lambda x: x["mlp_deleted_pct"])
        xs = [p["mlp_deleted_pct"] for p in pts]
        ax.plot(xs, [p["cal_acc"] for p in pts], marker=mk, ls="-", color=col, lw=2.0, label=f"{law} cal_acc")
        ax.plot(xs, [p["raw_acc"] for p in pts], marker=mk, ls="--", color=col, lw=1.3, alpha=0.65, label=f"{law} raw_acc")
        ax.plot(xs, [p["cal_brier"] for p in pts], marker=mk, ls=":", color=col, lw=1.4, alpha=0.85, label=f"{law} cal_brier")
    ax.axhline(0.5, color="black", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("MLP Channels Deleted on all_layers (%)")
    ax.set_ylabel("Accuracy (solid/dash) / Brier (dot, ↓ better)")
    ax.set_title("B. jev_shell: Raw vs. Donor-Calibrated Acc & Brier")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlim(78, 100.5)
    ax.legend(fontsize=7.5, loc="best", ncol=2)
    ax.grid(alpha=0.3)

    # Panel C: System-1 AUROC vs System-2 log10(ppl_ratio) Phase Diagram
    ax = axes[1, 0]
    for scope, col, mk in [("all_layers", "#1f77b4", "o"), ("blb_backbone", "#ff7f0e", "s")]:
        pts = [
            r for r in data["curves"]
            if r["scope"] == scope and r["task"] == "jev_shell" and r["law"] == "pullback" and "ppl_ratio" in r
        ]
        pts.sort(key=lambda x: x["mlp_deleted_pct"])
        xs = [math.log10(max(1.0, p["ppl_ratio"])) for p in pts]
        ys = [p["auroc"] for p in pts]
        ax.plot(xs, ys, marker=mk, color=col, lw=2.0, label=f"pullback ({scope})")
        for p, x, y in zip(pts, xs, ys):
            if p["keep_ratio"] in (0.20, 0.05, 0.01, 0.005, 0.001):
                ax.annotate(f"{p['mlp_deleted_pct']:g}%", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.axhline(0.85, color="#2ca02c", ls="--", lw=1.0, alpha=0.7, label="AUROC 0.85 gate")
    ax.axvline(math.log10(2.5), color="#d62728", ls=":", lw=1.0, alpha=0.7, label="ppl× = 2.5 guardrail")
    ax.set_xlabel("System-2 Collapse: log10(L_ppl ratio)")
    ax.set_ylabel("System-1 Survival: jev_shell AUROC")
    ax.set_title("C. System-1 vs. System-2 Sparsity Phase Diagram")
    ax.set_ylim(0.35, 1.04)
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(alpha=0.3)

    # Panel D: 4x4 Off-Task Specificity Matrix (prefer kr=0.005 on all_layers, fallback to 0.02)
    ax = axes[1, 1]
    spec_key = "all_layers_kr0.005"
    if spec_key not in data["specificity_matrices"]:
        spec_key = next(iter(data["specificity_matrices"].keys()))
    sm = data["specificity_matrices"][spec_key]
    mat = np.array([[sm["auroc_matrix"][d][e] for e in TASK_ORDER] for d in TASK_ORDER], dtype=np.float64)
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.35, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(TASK_ORDER)))
    ax.set_xticklabels(TASK_ORDER, rotation=15, fontsize=8.5)
    ax.set_yticks(np.arange(len(TASK_ORDER)))
    ax.set_yticklabels(TASK_ORDER, fontsize=8.5)
    for i in range(len(TASK_ORDER)):
        for j in range(len(TASK_ORDER)):
            val = mat[i, j]
            ax.text(
                j, i, f"{val:.2f}",
                ha="center", va="center",
                color="white" if val > 0.72 else "black",
                fontsize=10, fontweight="bold",
            )
    ax.set_xlabel("Evaluated Task")
    ax.set_ylabel("Donor Mask (pullback)")
    ax.set_title(
        f"D. 4x4 Specificity AUROC ({spec_key})\n"
        f"diag={sm['mean_diag_auroc']:.3f} vs off={sm['mean_off_diag_auroc']:.3f}"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_cross_model(q_path: Path, s_path: Path, out_path: Path) -> None:
    dq = json.loads(q_path.read_text())
    ds = json.loads(s_path.read_text())
    models = [(dq, "Qwen2.5-0.5B", "#1f77b4"), (ds, "SmolLM2-1.7B", "#d62728")]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.8))
    fig.suptitle(
        "Exp08 Cross-Model Comparison: Micro-Jev System-1 Survival (Qwen2.5-0.5B vs SmolLM2-1.7B)",
        fontsize=13.5,
        fontweight="bold",
    )

    for idx, task_name in enumerate(TASK_ORDER):
        ax = axes[idx // 2, idx % 2]
        for d, label, col in models:
            # teacher line
            ax.axhline(d["full_100pct"][task_name]["auroc"], color=col, ls=":", lw=1.0, alpha=0.6)
            for scope, ls, mk in [("all_layers", "-", "o"), ("blb_backbone", "--", "s")]:
                pts = [
                    r for r in d["curves"]
                    if r["scope"] == scope and r["task"] == task_name and r["law"] == "pullback"
                ]
                pts.sort(key=lambda x: x["mlp_deleted_pct"])
                ax.plot(
                    [p["mlp_deleted_pct"] for p in pts],
                    [p["auroc"] for p in pts],
                    marker=mk, ls=ls, color=col, lw=1.9,
                    label=f"{label} ({scope})",
                )
        ax.axhline(0.5, color="black", ls="--", lw=0.8, alpha=0.45)
        ax.set_title(f"{task_name} — AUROC vs. MLP Deleted (%)")
        ax.set_xlabel("MLP Channels Deleted on Scope (%)")
        ax.set_ylabel("0-Decode AUROC")
        ax.set_ylim(0.30, 1.04)
        ax.set_xlim(78, 100.5)
        ax.grid(alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="", help="HF model ID")
    ap.add_argument("--tag", default="", help="Output tag (e.g. qwen25_05b, smollm2_1p7b)")
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    ap.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda:0, mps, ...")
    ap.add_argument("--num-threads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--audit-only", action="store_true", help="Run zero-overlap & leakage audit only")
    ap.add_argument("--make-cross-plot", action="store_true", help="Generate cross-model figure from existing JSONs")
    args = ap.parse_args()

    tasks = build_micro_jev_tasks()
    audit = audit_micro_jev_overlap(tasks)

    if args.audit_only:
        print(json.dumps(audit, indent=2))
        return

    if args.make_cross_plot and not args.model:
        qp = REPORTS_DIR / "exp08_micro_jev_qwen25_05b.json"
        sp = REPORTS_DIR / "exp08_micro_jev_smollm2_1p7b.json"
        assert qp.exists() and sp.exists(), f"Need both {qp} and {sp}"
        out_cross = FIGURES_DIR / "exp08_micro_jev_cross_model.png"
        plot_cross_model(qp, sp, out_cross)
        print(f"Saved cross-model figure: {out_cross}")
        return

    assert args.model and args.tag, "--model and --tag are required unless --audit-only"

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    l_eval_sub = bench["L_eval"][:6]

    print(f"=== EXP08 MICRO-JEV ({args.tag}) | model={args.model} | threads={args.num_threads} ===")
    print("Audit all_clean:", audit["all_clean"])

    model, tok = load_model_and_tokenizer(
        args.model, dtype=args.dtype, num_threads=args.num_threads, device=args.device,
    )
    print(f"Loaded on device={get_model_device(model)} dtype={args.dtype}")
    dims = get_model_dims(model)
    L = dims["num_layers"]
    all_layers = get_transformer_layers(model)

    # Snapshot MLP down_proj and Attention o_proj (for exact bitwise restore & Attention Purity assertion)
    snap_down = snapshot_mlp_down_weights(model)
    snap_attn = {li: all_layers[li].self_attn.o_proj.weight.detach().clone() for li in range(L)}

    # Verify single-token distinct label resolution on all tasks
    label_token_ids: Dict[str, List[int]] = {}
    for tname in TASK_ORDER:
        label_token_ids[tname] = resolve_label_token_ids(tok, tasks[tname].labels)
    print("Resolved label token IDs:", label_token_ids)

    # Full 100% teacher ceiling + p50 latency + base ppl
    print("\n--- Full 100% Teacher Ceiling ---")
    full_100pct: Dict[str, Dict[str, Any]] = {}
    for tname in TASK_ORDER:
        res = evaluate_micro_jev_task(
            model, tok, tasks[tname], batch_size=args.batch_size, measure_latency=True
        )
        full_100pct[tname] = res
        print(
            f"  [{tname:12s}] raw={res['raw_acc']:.3f} cal={res['cal_acc']:.3f} "
            f"auroc={res['auroc']:.3f} rawB={res['raw_brier']:.3f} calB={res['cal_brier']:.3f} "
            f"p50={res.get('p50_ms', 0.0):.1f}ms"
        )
    base_ppl = evaluate_perplexity(model, tok, l_eval_sub)
    print(f"  [L_eval[:6]  ] base_ppl={base_ppl:.2f}")

    # Precompute pullback Grams & baseline control profiles (L_only, random)
    print("\nPrecomputing pullback Grams, L_only, random, and donor channel profiles...")
    pb_grams = {li: compute_down_pullback_gram(model, li) for li in range(L)}
    prof_l_only = score_channels(
        model, tok, bench["L_cal"],
        law="pullback", token_slice="all",
        pullback_grams=pb_grams, max_seq_tokens_for_all=96,
    )
    rng = np.random.default_rng(123)
    prof_rand = {li: rng.random(dims["intermediate_size"]).astype(np.float32) for li in range(L)}

    donor_profiles: Dict[str, Dict[str, Dict[int, np.ndarray]]] = {t: {} for t in TASK_ORDER}
    for tname in TASK_ORDER:
        d_prompts = [it.prompt for it in tasks[tname].donor]
        donor_profiles[tname]["pullback"] = score_micro_jev_channels(
            model, tok, d_prompts, law="pullback", pullback_grams=pb_grams
        )
        donor_profiles[tname]["loudness"] = score_micro_jev_channels(
            model, tok, d_prompts, law="loudness"
        )
        donor_profiles[tname]["l2"] = score_micro_jev_channels(
            model, tok, d_prompts, law="l2"
        )
    print(f"Profiles ready in {time.perf_counter() - t0:.1f}s")

    # Define the 2 BLB pruning scopes
    early_cut = max(1, int(round(L * 0.17)))
    scopes: Dict[str, List[int]] = {
        "all_layers": list(range(L)),
        "blb_backbone": list(range(early_cut, L)),
    }
    print(f"Scopes: all_layers=0..{L-1} ({L}L), blb_backbone={early_cut}..{L-1} ({L-early_cut}L, preserves 0..{early_cut-1})")

    bare_0pct: Dict[str, Dict[str, Any]] = {}
    curves: List[Dict[str, Any]] = []

    for scope_name, scope_layers in scopes.items():
        print(f"\n=== Scope: {scope_name} (pruning {len(scope_layers)}/{L} layers) ===")
        # Bare 0% control
        restore_mlp_down_weights(model, snap_down)
        apply_micro_jev_pruning(model, None, keep_ratio=0.0, layers=scope_layers)
        bare_ppl_ratio = _safe_ppl_ratio(model, tok, l_eval_sub, base_ppl)
        bare_0pct[scope_name] = {"ppl_ratio": bare_ppl_ratio, "tasks": {}}
        for tname in TASK_ORDER:
            res = evaluate_micro_jev_task(model, tok, tasks[tname], batch_size=args.batch_size)
            bare_0pct[scope_name]["tasks"][tname] = res
            print(
                f"  [bare_0pct {tname:11s}] raw={res['raw_acc']:.3f} cal={res['cal_acc']:.3f} "
                f"auroc={res['auroc']:.3f} ppl×={bare_ppl_ratio:.1f}"
            )

        scope_laws = ("pullback", "loudness", "l2", "L_only", "random") if scope_name == "all_layers" else ("pullback", "loudness", "L_only", "random")

        # 1) Shared-mask laws (L_only, random): prune once per (kr, law) and eval all 4 tasks
        for law in scope_laws:
            if law not in ("L_only", "random"):
                continue
            prof = prof_l_only if law == "L_only" else prof_rand
            for kr in KEEP_RATIOS:
                restore_mlp_down_weights(model, snap_down)
                apply_micro_jev_pruning(model, prof, keep_ratio=kr, layers=scope_layers)
                pratio = _safe_ppl_ratio(model, tok, l_eval_sub, base_ppl)
                for tname in TASK_ORDER:
                    res = evaluate_micro_jev_task(model, tok, tasks[tname], batch_size=args.batch_size)
                    row = {
                        "scope": scope_name,
                        "task": tname,
                        "law": law,
                        "keep_ratio": kr,
                        "mlp_deleted_pct": round((1.0 - kr) * 100.0, 2),
                        **res,
                    }
                    if tname == "jev_shell":
                        row["ppl_ratio"] = pratio
                    curves.append(row)
                print(
                    f"  [{law:8s} kr={kr:<5g}] shell_auc={next(r['auroc'] for r in reversed(curves) if r['task']=='jev_shell'):.3f} "
                    f"rtr_auc={next(r['auroc'] for r in reversed(curves) if r['task']=='jev_router'):.3f} "
                    f"dbg_auc={next(r['auroc'] for r in reversed(curves) if r['task']=='jev_db_gate'):.3f} "
                    f"bug_auc={next(r['auroc'] for r in reversed(curves) if r['task']=='jev_bug'):.3f} ppl×={pratio:.1f}"
                )

        # 2) Task-specific donor laws (pullback, loudness, l2)
        for law in scope_laws:
            if law in ("L_only", "random"):
                continue
            for tname in TASK_ORDER:
                prof = donor_profiles[tname][law]
                for kr in KEEP_RATIOS:
                    restore_mlp_down_weights(model, snap_down)
                    apply_micro_jev_pruning(model, prof, keep_ratio=kr, layers=scope_layers)
                    res = evaluate_micro_jev_task(model, tok, tasks[tname], batch_size=args.batch_size)
                    row = {
                        "scope": scope_name,
                        "task": tname,
                        "law": law,
                        "keep_ratio": kr,
                        "mlp_deleted_pct": round((1.0 - kr) * 100.0, 2),
                        **res,
                    }
                    if tname == "jev_shell":
                        row["ppl_ratio"] = _safe_ppl_ratio(model, tok, l_eval_sub, base_ppl)
                    curves.append(row)
                # Print compact summary for the task at 0.20, 0.05, 0.01, 0.005, 0.001
                t_rows = [r for r in curves if r["scope"] == scope_name and r["law"] == law and r["task"] == tname]
                summary = " ".join(
                    f"{r['mlp_deleted_pct']:g}%:{r['auroc']:.3f}({r['cal_acc']:.2f})"
                    for r in t_rows
                    if r["keep_ratio"] in (0.20, 0.05, 0.01, 0.005, 0.001)
                )
                print(f"  [{law:8s} {tname:11s}] {summary}")

    # 4x4 Off-Task Specificity Matrix (pullback specialists at kr in {0.02, 0.005})
    print("\n=== 4x4 Off-Task Specificity Matrices (pullback) ===")
    specificity_matrices: Dict[str, Dict[str, Any]] = {}
    for scope_name, scope_layers in scopes.items():
        for kr in SPEC_KEEP_RATIOS:
            key = f"{scope_name}_kr{kr}"
            auroc_mat: Dict[str, Dict[str, float]] = {}
            cal_acc_mat: Dict[str, Dict[str, float]] = {}
            diag_vals: List[float] = []
            off_vals: List[float] = []
            for d_task in TASK_ORDER:
                restore_mlp_down_weights(model, snap_down)
                apply_micro_jev_pruning(model, donor_profiles[d_task]["pullback"], keep_ratio=kr, layers=scope_layers)
                auroc_mat[d_task] = {}
                cal_acc_mat[d_task] = {}
                for e_task in TASK_ORDER:
                    res = evaluate_micro_jev_task(model, tok, tasks[e_task], batch_size=args.batch_size)
                    auroc_mat[d_task][e_task] = res["auroc"]
                    cal_acc_mat[d_task][e_task] = res["cal_acc"]
                    if d_task == e_task:
                        diag_vals.append(res["auroc"])
                    else:
                        off_vals.append(res["auroc"])
            mean_diag = float(np.mean(diag_vals))
            mean_off = float(np.mean(off_vals))
            specificity_matrices[key] = {
                "scope": scope_name,
                "keep_ratio": kr,
                "mlp_deleted_pct": round((1.0 - kr) * 100.0, 2),
                "auroc_matrix": auroc_mat,
                "cal_acc_matrix": cal_acc_mat,
                "mean_diag_auroc": round(mean_diag, 4),
                "mean_off_diag_auroc": round(mean_off, 4),
                "diag_minus_off": round(mean_diag - mean_off, 4),
            }
            print(f"  [{key:22s}] diag={mean_diag:.3f} off={mean_off:.3f} gap={mean_diag - mean_off:+.3f}")

    # Restore weights and assert exact bitwise parity + Attention Purity
    restore_mlp_down_weights(model, snap_down)
    max_down_diff = max(
        float(torch.max(torch.abs(all_layers[li].mlp.down_proj.weight - snap_down[li])).item())
        for li in range(L)
    )
    max_attn_diff = max(
        float(torch.max(torch.abs(all_layers[li].self_attn.o_proj.weight - snap_attn[li])).item())
        for li in range(L)
    )
    assert max_down_diff == 0.0, f"down_proj restore parity failed: {max_down_diff}"
    assert max_attn_diff == 0.0, f"Attention Purity violated: {max_attn_diff}"
    print(f"\nParity verified: max_down_diff={max_down_diff}, max_attn_diff={max_attn_diff}")

    elapsed = time.perf_counter() - t0
    out = {
        "model_id": args.model,
        "tag": args.tag,
        "dtype": args.dtype,
        "device": str(get_model_device(model)),
        "dims": dims,
        "scopes": {k: {"layers": v, "n_pruned": len(v), "n_preserved": L - len(v)} for k, v in scopes.items()},
        "keep_ratios": list(KEEP_RATIOS),
        "label_token_ids": label_token_ids,
        "audit": audit,
        "base_ppl_L_eval6": round(base_ppl, 2),
        "full_100pct": full_100pct,
        "bare_0pct": bare_0pct,
        "curves": curves,
        "specificity_matrices": specificity_matrices,
        "parity": {"max_down_diff": max_down_diff, "max_attn_diff": max_attn_diff},
        "elapsed_s": round(elapsed, 2),
    }

    out_json = REPORTS_DIR / f"exp08_micro_jev_{args.tag}.json"
    out_json.write_text(json.dumps(out, indent=2))
    out_png = FIGURES_DIR / f"exp08_micro_jev_{args.tag}.png"
    plot_exp08_single(out, out_png)
    print(f"Saved: {out_json}, {out_png} ({elapsed:.1f}s)")

    # Auto-generate cross-model comparison if both JSONs are present
    qp = REPORTS_DIR / "exp08_micro_jev_qwen25_05b.json"
    sp = REPORTS_DIR / "exp08_micro_jev_smollm2_1p7b.json"
    if qp.exists() and sp.exists():
        out_cross = FIGURES_DIR / "exp08_micro_jev_cross_model.png"
        plot_cross_model(qp, sp, out_cross)
        print(f"Saved cross-model figure: {out_cross}")


if __name__ == "__main__":
    main()
