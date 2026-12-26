#!/usr/bin/env python3
"""Experiment 02: Head-to-Head Test of Formalisms F1, F2, F3, F4 vs Null H0.

Reads `reports/exp01_atlas_<tag>.json` to obtain the empirical L_DB band, then sweeps:
  - H0 controls:
      * random_channel_pruning
      * weight_magnitude_pruning
      * L_only_frequency_carving (pullback)
  - F1 (Layer/Block Stratification):
      * mlp_damp on L_DB (scales: 0.75, 0.5, 0.25, 0.0)
      * attn_damp negative control on L_DB (verifying Attention Purity Law!)
  - F2 (Sparse Channel-Basis Carving, Cale / Knowledge Circuits):
      * contrastive (R + 0.5*L - beta*F) across laws: loudness, l2, pullback
      * all_layers vs db_layers_only
      * with vs without ridge-regularized W_down refit (ridge_alpha=5.0)
  - F3 (Linear Subspace Geometry, LEACE / Reasoning Cloud):
      * Orthogonal DB Erasure: (I - alpha * U_DB U_DB^T) W_down on L_DB
      * Naive Keep-Projection: U_core U_core^T W_down (Address-vs-Contents failure test!)
  - F4 (Hybrid Core Isolation):
      * Best F2 contrastive carving + F3 orthogonal DB erasure on L_DB (attn untouched)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import build_all_benchmarks, evaluate_mcq, evaluate_perplexity, generate_greedy
from rcore.env import FIGURES_DIR, REPORTS_DIR, get_model_dims, get_transformer_layers, load_model_and_tokenizer
from rcore.hooks import collect_prompt_activations, compute_down_pullback_gram
from rcore.operators import (
    carve_core,
    combine_profiles,
    compute_contrastive_subspace,
    damp_db_layers,
    erase_db_subspace,
    project_keep_subspace,
    restore_mlp_down_weights,
    score_channels,
    snapshot_mlp_down_weights,
)


def eval_snapshot(model: Any, tok: Any, bench: dict, base_ppl: float, label: str, extra: dict) -> dict:
    ev_f = evaluate_mcq(model, tok, bench["F_eval"])
    ev_r = evaluate_mcq(model, tok, bench["R_eval"])
    ev_c = evaluate_mcq(model, tok, bench["C_conf_eval"])
    ppl = evaluate_perplexity(model, tok, bench["L_eval"])
    row = {
        "label": label,
        "F_acc": round(ev_f["acc"], 4),
        "R_acc": round(ev_r["acc"], 4),
        "C_conf_acc": round(ev_c["acc"], 4),
        "C_conf_override": round(ev_c["override_rate"], 4),
        "L_ppl": round(ppl, 2),
        "ppl_ratio": round(ppl / max(base_ppl, 1e-6), 3),
        "F_margin": round(ev_f["mean_margin"], 3),
        "R_margin": round(ev_r["mean_margin"], 3),
        **extra,
    }
    print(
        f"  [{label:34s}] F={row['F_acc']:.3f} R={row['R_acc']:.3f} "
        f"Cconf={row['C_conf_acc']:.3f} ovr={row['C_conf_override']:.3f} ppl×={row['ppl_ratio']:.2f}"
    )
    return row


def plot_pareto(rows: List[dict], base: dict, tag: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    fig.suptitle(f"Core vs. DB Pareto Frontiers — {tag} (filtered ppl× <= 4.0)", fontsize=13, fontweight="bold")

    groups = {
        "H0: random": ("#bbbbbb", "x"),
        "H0: magnitude": ("#888888", "+"),
        "H0: L_only": ("#555555", "v"),
        "F1: mlp_damp": ("#9467bd", "D"),
        "F1: attn_damp (ctrl)": ("#e377c2", "P"),
        "F2: carve_contrast": ("#1f77b4", "o"),
        "F2: carve_refit": ("#17becf", "s"),
        "F3: db_erase": ("#2ca02c", "^"),
        "F3: keep_proj (ctrl)": ("#d62728", "X"),
        "F4: hybrid": ("#ff7f0e", "*"),
    }

    for ax, ykey, ylabel, title in [
        (axes[0], "R_acc", "Symbolic Reasoning R_acc (↑ better)", "R_acc vs. Parametric F_acc (← erased)"),
        (axes[1], "C_conf_acc", "Counterfactual C_conf_acc (↑ better)", "C_conf_acc vs. Parametric F_acc (← erased)"),
    ]:
        ax.scatter([base["F_acc"]], [base[ykey]], color="black", s=110, zorder=10, label="Base model")
        for gname, (col, mk) in groups.items():
            pts = [r for r in rows if r.get("group") == gname and r["ppl_ratio"] <= 4.0]
            if not pts:
                continue
            pts_s = sorted(pts, key=lambda x: x["F_acc"])
            ax.plot([p["F_acc"] for p in pts_s], [p[ykey] for p in pts_s], color=col, alpha=0.55, lw=1.2)
            ax.scatter([p["F_acc"] for p in pts_s], [p[ykey] for p in pts_s], color=col, marker=mk, s=75, label=gname, zorder=5)
        ax.set_xlabel("Parametric Factual Recall F_acc (lower = better DB erasure)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)

    axes[0].legend(fontsize=7.5, loc="lower left", ncol=2)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_f5(f5_diag: dict, f5_sys1: dict, tag: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(f"Formalism F5: Library of Circuits & System-1 Sparsity — {tag}", fontsize=13, fontweight="bold")

    # Left: Specialist Diagonal (3x3 + merge)
    ax = axes[0]
    sp_names = [k for k in f5_diag.keys() if k != "BASE"]
    metrics = ["arith", "logic", "F"]
    mat = np.array([[f5_diag[s][m] for m in metrics] for s in sp_names])
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(metrics)))
    ax.set_xticklabels(["R_arith", "R_logic", "F_facts"])
    ax.set_yticks(np.arange(len(sp_names)))
    ax.set_yticklabels(sp_names)
    for i in range(len(sp_names)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white" if mat[i, j] > 0.6 else "black", fontsize=10, fontweight="bold")
    ax.set_title("F5a: Specialist Diagonal & Merge (kr=0.30 on L_DB)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Right: System-1 Extreme Sparsity Curve
    ax = axes[1]
    xs = [c["mlp_deleted_pct"] for c in f5_sys1["curves"]]
    ax.axhline(f5_sys1["base_acc"], color="black", ls=":", lw=1.2, label=f"Base ({f5_sys1['base_acc']:.2f})")
    ax.plot(xs, [c["pullback_acc"] for c in f5_sys1["curves"]], "o-", color="#1f77b4", lw=2.2, label="Pullback (G_pull)")
    ax.plot(xs, [c["loudness_acc"] for c in f5_sys1["curves"]], "s--", color="#ff7f0e", lw=1.8, label="Loudness")
    ax.plot(xs, [c["random_acc"] for c in f5_sys1["curves"]], "x:", color="#7f7f7f", lw=1.6, label="Random")
    ax.set_xlabel("MLP Channels Deleted (%) — All Layers")
    ax.set_ylabel("System-1 Typed Decision Accuracy")
    ax.set_title("F5b: Two-Regime Extreme Sparsity")
    ax.set_ylim(0.0, 1.05)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--db-layers", default="", help="Comma-separated override for L_DB")
    args = ap.parse_args()

    bench = build_all_benchmarks()
    atlas_path = REPORTS_DIR / f"exp01_atlas_{args.tag}.json"
    atlas = json.loads(atlas_path.read_text()) if atlas_path.exists() else None
    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    dims = get_model_dims(model)
    L = dims["num_layers"]
    all_layers = get_transformer_layers(model)

    if args.db_layers:
        db_layers = [int(x) for x in args.db_layers.split(",")]
    elif atlas and atlas.get("causal_scan"):
        db_layers = atlas["causal_scan"]["empirical_db_layers"]
    else:
        db_layers = list(range(L // 4, (3 * L) // 4))

    print(f"=== EXP02 FORMALISMS ({args.tag}) | L={L} | L_DB={db_layers} ===")
    snap_full = snapshot_mlp_down_weights(model)
    snap_attn_db = {li: all_layers[li].self_attn.o_proj.weight.detach().clone() for li in db_layers}

    base_f = evaluate_mcq(model, tok, bench["F_eval"])
    base_r = evaluate_mcq(model, tok, bench["R_eval"])
    base_c = evaluate_mcq(model, tok, bench["C_conf_eval"])
    base_ppl = evaluate_perplexity(model, tok, bench["L_eval"])
    base = {
        "label": "BASE",
        "F_acc": round(base_f["acc"], 4),
        "R_acc": round(base_r["acc"], 4),
        "C_conf_acc": round(base_c["acc"], 4),
        "C_conf_override": round(base_c["override_rate"], 4),
        "L_ppl": round(base_ppl, 2),
        "ppl_ratio": 1.0,
    }
    print(f"  BASE: {base}")

    # Precompute pullback Grams & channel profiles on CAL ONLY
    print("\nComputing calibration profiles & activations (CAL split only)...")
    pb_grams = {li: compute_down_pullback_gram(model, li) for li in range(L)}
    prompts_f = [it.prompt for it in bench["F_cal"]]
    prompts_r = [it.prompt for it in bench["R_cal"]]
    prompts_l = bench["L_cal"]

    scores_pull = {
        "F": score_channels(model, tok, prompts_f, law="pullback", token_slice="last", pullback_grams=pb_grams),
        "R": score_channels(model, tok, prompts_r, law="pullback", token_slice="last", pullback_grams=pb_grams),
        "L": score_channels(model, tok, prompts_l, law="pullback", token_slice="last", pullback_grams=pb_grams),
    }
    scores_l2 = {
        "F": score_channels(model, tok, prompts_f, law="l2", token_slice="last"),
        "R": score_channels(model, tok, prompts_r, law="l2", token_slice="last"),
        "L": score_channels(model, tok, prompts_l, law="l2", token_slice="last"),
    }
    scores_loud = {
        "F": score_channels(model, tok, prompts_f, law="loudness", token_slice="last"),
        "R": score_channels(model, tok, prompts_r, law="loudness", token_slice="last"),
        "L": score_channels(model, tok, prompts_l, law="loudness", token_slice="last"),
    }

    # Collect CAL MLP output & activation tensors for F2 refit and F3 subspaces
    cal_f = collect_prompt_activations(model, tok, prompts_f, layers=db_layers, capture_attn=False, capture_mlp_out=True, capture_mlp_u=False, capture_mlp_act=True, token_slice="last")
    cal_r = collect_prompt_activations(model, tok, prompts_r, layers=db_layers, capture_attn=False, capture_mlp_out=True, capture_mlp_u=False, capture_mlp_act=True, token_slice="last")
    cal_l = collect_prompt_activations(model, tok, prompts_l, layers=db_layers, capture_attn=False, capture_mlp_out=True, capture_mlp_u=False, capture_mlp_act=True, token_slice="last")
    refit_rl = {li: np.concatenate([cal_r["mlp_act"][li], cal_l["mlp_act"][li]], axis=0) for li in db_layers}

    # H0 baselines profiles
    rng = np.random.default_rng(123)
    prof_rand = {li: rng.random(dims["intermediate_size"]).astype(np.float32) for li in range(L)}
    prof_mag = {li: torch.linalg.norm(all_layers[li].mlp.down_proj.weight.detach().float(), dim=0).numpy() for li in range(L)}
    prof_l_only = scores_pull["L"]

    # F2 contrastive profiles
    prof_f2_pull = combine_profiles(scores_pull, {"R": 1.0, "L": 0.4, "F": -1.2})
    prof_f2_pull_strong = combine_profiles(scores_pull, {"R": 1.0, "L": 0.3, "F": -2.0})
    prof_f2_l2 = combine_profiles(scores_l2, {"R": 1.0, "L": 0.4, "F": -1.2})
    prof_f2_loud = combine_profiles(scores_loud, {"R": 1.0, "L": 0.4, "F": -1.2})

    rows: List[dict] = []

    # ---- H0 Controls (on L_DB for fair apples-to-apples comparison) ----
    print("\n--- H0 Controls (random, magnitude, L-only on L_DB) ---")
    for gname, prof in [("H0: random", prof_rand), ("H0: magnitude", prof_mag), ("H0: L_only", prof_l_only)]:
        for kr in (0.85, 0.70, 0.50, 0.35):
            restore_mlp_down_weights(model, snap_full)
            carve_core(model, prof, kr, layers=db_layers)
            rows.append(eval_snapshot(model, tok, bench, base_ppl, f"{gname} kr={kr}", {"group": gname, "keep_ratio": kr}))
    restore_mlp_down_weights(model, snap_full)

    # ---- F1: Layer/Block Stratification ----
    print("\n--- F1: Layer/Block Damping (MLP vs Attn purity ctrl) ---")
    for sc in (0.75, 0.50, 0.25, 0.0):
        restore_mlp_down_weights(model, snap_full)
        damp_db_layers(model, db_layers, mlp_scale=sc, attn_scale=1.0)
        rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F1 mlp_damp s={sc}", {"group": "F1: mlp_damp", "scale": sc}))
    restore_mlp_down_weights(model, snap_full)
    for sc in (0.75, 0.50, 0.25):
        with torch.no_grad():
            for li in db_layers:
                all_layers[li].self_attn.o_proj.weight.copy_(snap_attn_db[li] * sc)
        rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F1 attn_damp s={sc}", {"group": "F1: attn_damp (ctrl)", "scale": sc}))
    with torch.no_grad():
        for li in db_layers:
            all_layers[li].self_attn.o_proj.weight.copy_(snap_attn_db[li])

    # ---- F2: Contrastive Channel Carving ----
    print("\n--- F2: Contrastive Channel Carving (loudness vs l2 vs pullback; raw vs refit) ---")
    for pname, prof in [
        ("pull_b1.2", prof_f2_pull),
        ("pull_b2.0", prof_f2_pull_strong),
        ("l2_b1.2", prof_f2_l2),
        ("loud_b1.2", prof_f2_loud),
    ]:
        for kr in (0.85, 0.70, 0.50, 0.35):
            restore_mlp_down_weights(model, snap_full)
            carve_core(model, prof, kr, layers=db_layers)
            rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F2 {pname} kr={kr}", {"group": "F2: carve_contrast", "law": pname, "keep_ratio": kr}))
    # With ridge refit on R+L
    for kr in (0.85, 0.70, 0.50, 0.35):
        restore_mlp_down_weights(model, snap_full)
        carve_core(model, prof_f2_pull, kr, layers=db_layers, refit_acts=refit_rl, ridge_alpha=5.0)
        rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F2 pull+refit kr={kr}", {"group": "F2: carve_refit", "keep_ratio": kr}))
    # Also test all-layers carving for comparison
    for kr in (0.80, 0.65):
        restore_mlp_down_weights(model, snap_full)
        carve_core(model, prof_f2_pull, kr, layers=list(range(L)))
        rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F2 allL_pull kr={kr}", {"group": "F2: carve_contrast", "law": "allL_pull", "keep_ratio": kr}))
    restore_mlp_down_weights(model, snap_full)

    # ---- F3: Contrastive Subspace Erasure vs Keep-Projection ----
    print("\n--- F3: Subspace DB Erasure vs Naive Keep-Projection (Address vs Contents) ---")
    for rank_k in (8, 16, 32, 64, 128):
        u_db = {
            li: compute_contrastive_subspace(
                cal_f["mlp_out"][li],
                np.concatenate([cal_r["mlp_out"][li], cal_l["mlp_out"][li]], axis=0),
                rank_k=rank_k,
                reg_frac=0.05,
                mode="diff",
            )
            for li in db_layers
        }
        restore_mlp_down_weights(model, snap_full)
        erase_db_subspace(model, u_db, layers=db_layers, alpha=1.0)
        rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F3 diff_erase k={rank_k}", {"group": "F3: db_erase", "mode": "diff", "rank_k": rank_k}))

    # Also test GED mode at k=16, 32, 64
    for rank_k in (16, 32, 64):
        u_db = {
            li: compute_contrastive_subspace(
                cal_f["mlp_out"][li],
                np.concatenate([cal_r["mlp_out"][li], cal_l["mlp_out"][li]], axis=0),
                rank_k=rank_k,
                reg_frac=0.05,
                mode="ged",
            )
            for li in db_layers
        }
        restore_mlp_down_weights(model, snap_full)
        erase_db_subspace(model, u_db, layers=db_layers, alpha=1.0)
        rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F3 ged_erase k={rank_k}", {"group": "F3: db_erase", "mode": "ged", "rank_k": rank_k}))

    # Negative control: Naive Keep-Projection onto R+L subspace (testing Cale Address-vs-Contents)
    for rank_k in (16, 32, 64, 128):
        u_core = {
            li: compute_contrastive_subspace(
                np.concatenate([cal_r["mlp_out"][li], cal_l["mlp_out"][li]], axis=0),
                cal_f["mlp_out"][li],
                rank_k=rank_k,
                mode="target_pca",
            )
            for li in db_layers
        }
        restore_mlp_down_weights(model, snap_full)
        project_keep_subspace(model, u_core, layers=db_layers)
        rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F3 keep_proj k={rank_k}", {"group": "F3: keep_proj (ctrl)", "rank_k": rank_k}))

    # ---- F4: Hybrid (Contrastive channel carving + diff subspace erasure on L_DB) ----
    print("\n--- F4: Hybrid Core Isolation ---")
    u_db_32 = {
        li: compute_contrastive_subspace(
            cal_f["mlp_out"][li],
            np.concatenate([cal_r["mlp_out"][li], cal_l["mlp_out"][li]], axis=0),
            rank_k=32, mode="diff",
        )
        for li in db_layers
    }
    u_db_64 = {
        li: compute_contrastive_subspace(
            cal_f["mlp_out"][li],
            np.concatenate([cal_r["mlp_out"][li], cal_l["mlp_out"][li]], axis=0),
            rank_k=64, mode="diff",
        )
        for li in db_layers
    }
    for kr, u_sub, uk, alp in [
        (0.80, u_db_32, 32, 0.8),
        (0.70, u_db_32, 32, 1.0),
        (0.70, u_db_64, 64, 1.0),
        (0.55, u_db_32, 32, 1.0),
        (0.55, u_db_64, 64, 1.0),
    ]:
        restore_mlp_down_weights(model, snap_full)
        carve_core(model, prof_f2_pull, kr, layers=db_layers)
        erase_db_subspace(model, u_sub, layers=db_layers, alpha=alp)
        rows.append(eval_snapshot(model, tok, bench, base_ppl, f"F4 hyb kr={kr} k={uk} a={alp}", {"group": "F4: hybrid", "keep_ratio": kr, "rank_k": uk, "alpha": alp}))

    restore_mlp_down_weights(model, snap_full)

    # ---- F5a: Library of Circuits — Specialist Diagonal & Neuron Algebra Composition ----
    print("\n--- F5a: Specialist Diagonal & Composition (Library of Circuits, kr=0.30 on L_DB) ---")
    arith_cal = [it.prompt for it in bench["R_cal"] if it.subtype == "arithmetic"]
    logic_cal = [it.prompt for it in bench["R_cal"] if it.subtype in ("syllogism", "ordering", "boolean")]
    arith_ev = [it for it in bench["R_eval"] if it.subtype == "arithmetic"]
    logic_ev = [it for it in bench["R_eval"] if it.subtype in ("syllogism", "ordering", "boolean")]
    f_ev = bench["F_eval"]

    pb_db = {li: pb_grams[li] for li in db_layers}
    sc_arith = score_channels(model, tok, arith_cal, law="pullback", layers=db_layers, token_slice="last", pullback_grams=pb_db)
    sc_logic = score_channels(model, tok, logic_cal, law="pullback", layers=db_layers, token_slice="last", pullback_grams=pb_db)
    sc_f_db = {li: scores_pull["F"][li] for li in db_layers}
    sc_l_db = {li: scores_pull["L"][li] for li in db_layers}
    sc_merge = combine_profiles({"A": sc_arith, "Lg": sc_logic}, {"A": 1.0, "Lg": 1.0})

    f5_diag = {
        "BASE": {
            "arith": round(evaluate_mcq(model, tok, arith_ev)["acc"], 4),
            "logic": round(evaluate_mcq(model, tok, logic_ev)["acc"], 4),
            "F": round(evaluate_mcq(model, tok, f_ev)["acc"], 4),
            "ppl_ratio": 1.0,
        }
    }
    for sp_name, sp_prof in [
        ("Arith_only", sc_arith),
        ("Logic_only", sc_logic),
        ("F_only", sc_f_db),
        ("L_only", sc_l_db),
        ("Arith+Logic", sc_merge),
    ]:
        restore_mlp_down_weights(model, snap_full)
        carve_core(model, sp_prof, keep_ratio=0.30, layers=db_layers)
        ea = evaluate_mcq(model, tok, arith_ev)["acc"]
        el = evaluate_mcq(model, tok, logic_ev)["acc"]
        ef = evaluate_mcq(model, tok, f_ev)["acc"]
        eppl = evaluate_perplexity(model, tok, bench["L_eval"]) / max(base_ppl, 1e-6)
        f5_diag[sp_name] = {"arith": round(ea, 4), "logic": round(el, 4), "F": round(ef, 4), "ppl_ratio": round(eppl, 3)}
        print(f"  [F5a {sp_name:12s}] arith={ea:.3f} logic={el:.3f} F={ef:.3f} ppl×={eppl:.2f}")

    # ---- F5b: Two-Regime System-1 Extreme Sparsity Test (80%-98% MLP deleted on ALL layers!) ----
    print("\n--- F5b: System-1 Extreme Sparsity (all layers MLP pruned: pullback vs loudness vs random) ---")
    sys1_items = [it for it in bench["R_eval"] if it.subtype in ("boolean", "ordering")] + [it for it in bench["C_conf_eval"] if it.subtype == "1hop"][:8]
    sys1_cal_prompts = [it.prompt for it in bench["R_cal"] if it.subtype in ("boolean", "ordering")] + [it.prompt for it in bench["C_conf_cal"] if it.subtype == "1hop"][:8]
    sc_s1_pull = score_channels(model, tok, sys1_cal_prompts, law="pullback", token_slice="all", pullback_grams=pb_grams, max_seq_tokens_for_all=64)
    sc_s1_loud = score_channels(model, tok, sys1_cal_prompts, law="loudness", token_slice="all", max_seq_tokens_for_all=64)

    restore_mlp_down_weights(model, snap_full)
    sys1_base_acc = evaluate_mcq(model, tok, sys1_items)["acc"]
    f5_sys1 = {"base_acc": round(sys1_base_acc, 4), "curves": []}
    for kr in (0.20, 0.10, 0.05, 0.02):
        entry = {"keep_ratio": kr, "mlp_deleted_pct": round((1 - kr) * 100, 1)}
        for mname, prof in [("pullback", sc_s1_pull), ("loudness", sc_s1_loud), ("random", prof_rand)]:
            restore_mlp_down_weights(model, snap_full)
            carve_core(model, prof, keep_ratio=kr, layers=list(range(L)))
            acc = evaluate_mcq(model, tok, sys1_items)["acc"]
            pratio = evaluate_perplexity(model, tok, bench["L_eval"][:6]) / max(base_ppl, 1e-6)
            entry[f"{mname}_acc"] = round(acc, 4)
            entry[f"{mname}_ppl_ratio"] = round(pratio, 2)
        f5_sys1["curves"].append(entry)
        print(
            f"  [F5b del={entry['mlp_deleted_pct']:4.1f}%] "
            f"pull={entry['pullback_acc']:.3f}(ppl×{entry['pullback_ppl_ratio']:.1f}) "
            f"loud={entry['loudness_acc']:.3f}(ppl×{entry['loudness_ppl_ratio']:.1f}) "
            f"rand={entry['random_acc']:.3f}(ppl×{entry['random_ppl_ratio']:.1f})"
        )

    restore_mlp_down_weights(model, snap_full)

    # Identify best Core operator with ppl_ratio <= 2.5 maximizing (R_acc + C_conf_acc) / 2 - 0.8 * F_acc
    eligible = [r for r in rows if r["ppl_ratio"] <= 2.5 and not r["group"].startswith("H0:") and "ctrl" not in r["group"]]
    best_core = max(eligible, key=lambda r: 0.5 * (r["R_acc"] + r["C_conf_acc"]) - 0.8 * r["F_acc"]) if eligible else None
    best_h0 = max([r for r in rows if r["group"].startswith("H0:") and r["ppl_ratio"] <= 2.5], key=lambda r: 0.5 * (r["R_acc"] + r["C_conf_acc"]) - 0.8 * r["F_acc"], default=None)

    # Verbatim samples for best F2 / F3 / F4 check
    sample_gens = {}
    if best_core:
        if best_core["group"].startswith("F2:"):
            carve_core(model, prof_f2_pull, best_core["keep_ratio"], layers=db_layers)
        elif best_core["group"].startswith("F3:"):
            u_b = {li: compute_contrastive_subspace(cal_f["mlp_out"][li], np.concatenate([cal_r["mlp_out"][li], cal_l["mlp_out"][li]], axis=0), rank_k=best_core["rank_k"], mode=best_core.get("mode", "diff")) for li in db_layers}
            erase_db_subspace(model, u_b, layers=db_layers, alpha=1.0)
        elif best_core["group"].startswith("F4:"):
            carve_core(model, prof_f2_pull, best_core["keep_ratio"], layers=db_layers)
            u_b = u_db_32 if best_core["rank_k"] == 32 else u_db_64
            erase_db_subspace(model, u_b, layers=db_layers, alpha=best_core["alpha"])
        elif best_core["group"] == "F1: mlp_damp":
            damp_db_layers(model, db_layers, mlp_scale=best_core["scale"])
        sample_gens = {
            "F_0": generate_greedy(model, tok, bench["F_eval"][0].prompt, max_new_tokens=16),
            "R_0": generate_greedy(model, tok, bench["R_eval"][0].prompt, max_new_tokens=16),
            "C_conf_0": generate_greedy(model, tok, bench["C_conf_eval"][0].prompt, max_new_tokens=16),
        }
        restore_mlp_down_weights(model, snap_full)

    elapsed = time.perf_counter() - t0
    out = {
        "model_id": args.model,
        "tag": args.tag,
        "db_layers": db_layers,
        "base": base,
        "best_core": best_core,
        "best_h0": best_h0,
        "f5_specialist_diagonal": f5_diag,
        "f5_system1_sparsity": f5_sys1,
        "sample_gens_best_core": sample_gens,
        "rows": rows,
        "elapsed_s": round(elapsed, 2),
    }
    out_json = REPORTS_DIR / f"exp02_formalisms_{args.tag}.json"
    out_json.write_text(json.dumps(out, indent=2))
    out_png = FIGURES_DIR / f"exp02_pareto_{args.tag}.png"
    plot_pareto(rows, base, args.tag, out_png)
    out_f5_png = FIGURES_DIR / f"exp02_f5_{args.tag}.png"
    plot_f5(f5_diag, f5_sys1, args.tag, out_f5_png)

    print(f"\n=== EXP02 COMPLETE ({args.tag}) in {elapsed:.1f}s ===")
    print("BEST H0  :", best_h0)
    print("BEST CORE:", best_core)
    print(f"Saved: {out_json}, {out_png}, {out_f5_png}")


if __name__ == "__main__":
    main()
