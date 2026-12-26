#!/usr/bin/env python3
"""Experiment 03: Core Isolation, Transplant Tests A & B, Hot-Swap, & Text Operators.

Tests Part (2) of the hypothesis:
  - Transplant Test A: M_base vs M_core on C_conf (1-hop & 2-hop counterfactuals)
  - Transplant Test B: Parametric DB transplant onto a 100% FROZEN Core:
      * Method T1: build_kv_ridge_db (zero-SGD closed-form nullspace-protected write)
      * Method T2: build_mlp_db_cartridge (low-rank down_proj on L_DB, atomic facts ONLY)
    Evaluates:
      * Atomic recall on World A / World B
      * Zero-shot compositional reasoning (rules NEVER seen during DB fit!)
      * Hot-swap flip rate (DB_A <-> DB_B on the exact same frozen Core)
      * Preservation of R_acc, L_ppl, and suppression of old F_acc
      * Negative control: DB_A attached to a Core-ablated model (attn damped!)
  - Text Operators:
      * Epistemic sensor U_DB AUROC (F vs R, F vs C_conf) + abstain_or_answer transcripts
      * Mode steering (alpha sweep) on C_conf
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import (
    build_all_benchmarks,
    evaluate_hotswap,
    evaluate_mcq,
    evaluate_perplexity,
    generate_greedy,
)
from rcore.env import FIGURES_DIR, REPORTS_DIR, get_model_dims, load_model_and_tokenizer
from rcore.hooks import collect_prompt_activations, compute_down_pullback_gram, scale_sublayers
from rcore.operators import (
    abstain_or_answer,
    build_kv_ridge_db,
    build_mlp_db_cartridge,
    carve_core,
    combine_profiles,
    compute_contrastive_subspace,
    compute_mode_steering_vectors,
    damp_db_layers,
    epistemic_score,
    erase_db_subspace,
    fit_epistemic_sensor,
    restore_mlp_down_weights,
    score_channels,
    snapshot_mlp_down_weights,
    steer_generate,
    transplant_db,
)


def apply_best_core_config(model, tok, bench, db_layers, best_cfg):
    """Apply the selected Core isolation operator in-place on model."""
    if not best_cfg:
        return "none"
    grp = best_cfg["group"]
    pb_grams = {li: compute_down_pullback_gram(model, li) for li in db_layers}
    prompts_f = [it.prompt for it in bench["F_cal"]]
    prompts_r = [it.prompt for it in bench["R_cal"]]
    prompts_l = bench["L_cal"]

    if grp.startswith("F2:") or grp.startswith("F4:"):
        law_tag = best_cfg.get("law", "pullback")
        law = "l2" if law_tag.startswith("l2") else ("loudness" if law_tag.startswith("loud") else "pullback")
        sf = score_channels(model, tok, prompts_f, law=law, layers=db_layers, token_slice="last", pullback_grams=pb_grams if law == "pullback" else None)
        sr = score_channels(model, tok, prompts_r, law=law, layers=db_layers, token_slice="last", pullback_grams=pb_grams if law == "pullback" else None)
        sl = score_channels(model, tok, prompts_l, law=law, layers=db_layers, token_slice="last", pullback_grams=pb_grams if law == "pullback" else None)
        prof = combine_profiles({"F": sf, "R": sr, "L": sl}, {"R": 1.0, "L": 0.4, "F": -1.2})
        carve_core(model, prof, best_cfg["keep_ratio"], layers=db_layers)
    if grp.startswith("F3:") or grp.startswith("F4:"):
        cf = collect_prompt_activations(model, tok, prompts_f, layers=db_layers, capture_attn=False, capture_mlp_out=True, capture_mlp_u=False, capture_mlp_act=False, token_slice="last")["mlp_out"]
        cr = collect_prompt_activations(model, tok, prompts_r, layers=db_layers, capture_attn=False, capture_mlp_out=True, capture_mlp_u=False, capture_mlp_act=False, token_slice="last")["mlp_out"]
        cl = collect_prompt_activations(model, tok, prompts_l, layers=db_layers, capture_attn=False, capture_mlp_out=True, capture_mlp_u=False, capture_mlp_act=False, token_slice="last")["mlp_out"]
        u_db = {
            li: compute_contrastive_subspace(
                cf[li], np.concatenate([cr[li], cl[li]], axis=0),
                rank_k=best_cfg.get("rank_k", 32), mode=best_cfg.get("mode", "diff"),
            )
            for li in db_layers
        }
        erase_db_subspace(model, u_db, layers=db_layers, alpha=best_cfg.get("alpha", 1.0))
    if grp == "F1: mlp_damp":
        damp_db_layers(model, db_layers, mlp_scale=best_cfg["scale"], attn_scale=1.0)
    return best_cfg["label"]


def plot_transplant(res: dict, tag: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle(f"Transplant & Hot-Swap Summary — {tag}", fontsize=13, fontweight="bold")

    # Left: Transplant A (M_base vs M_core)
    ax = axes[0]
    cats = ["F_acc\n(old DB)", "R_acc\n(Core)", "C_conf\n(1+2 hop)", "Override\n(↓ better)"]
    bv = [res["base"]["F_acc"], res["base"]["R_acc"], res["base"]["C_conf_acc"], res["base"]["C_conf_override"]]
    cv = [res["core"]["F_acc"], res["core"]["R_acc"], res["core"]["C_conf_acc"], res["core"]["C_conf_override"]]
    x = np.arange(len(cats))
    ax.bar(x - 0.18, bv, width=0.35, label="M_base", color="#7f7f7f")
    ax.bar(x + 0.18, cv, width=0.35, label="M_core", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05)
    ax.set_title("Transplant A: In-Context World")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")

    # Right: Transplant B (Hot-swap World A <-> B)
    ax = axes[1]
    labels = ["T1 kv_ridge\nAtomic", "T1 kv_ridge\nComp (0-shot)", "T1 Hot-Swap\nFlip",
              "T2 mlp_db\nAtomic", "T2 mlp_db\nComp (0-shot)", "T2 Hot-Swap\nFlip", "T2 Neg Ctrl\n(Core ablated)"]
    t1 = res["transplant_T1"]
    t2 = res["transplant_T2"]
    vals = [
        0.5 * (t1["dbA_atomic"]["acc"] + t1["dbB_atomic"]["acc"]),
        0.5 * (t1["dbA_comp"]["acc"] + t1["dbB_comp"]["acc"]),
        t1["hotswap_comp"]["clean_flip_rate"],
        0.5 * (t2["dbA_atomic"]["acc"] + t2["dbB_atomic"]["acc"]),
        0.5 * (t2["dbA_comp"]["acc"] + t2["dbB_comp"]["acc"]),
        t2["hotswap_comp"]["clean_flip_rate"],
        t2["neg_ctrl_core_ablated_comp"]["acc"],
    ]
    cols = ["#aec7e8", "#1f77b4", "#17becf", "#98df8a", "#2ca02c", "#ff7f0e", "#d62728"]
    ax.bar(np.arange(len(labels)), vals, color=cols)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.25, color="black", ls=":", lw=1, label="Random (4-way ≈ 0.25)")
    ax.set_title("Transplant B: Frozen-Core DB Cartridges")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def eval_world_pair(model, tok, bench, cart_a, cart_b, core_base_ppl, label_prefix: str):
    wA = bench["W_synth"]["A"]
    wB = bench["W_synth"]["B"]
    out = {}
    with transplant_db(model, cart_a, scale=1.0):
        out["dbA_atomic"] = {k: v for k, v in evaluate_mcq(model, tok, wA["atomic_eval"]).items() if k != "items"}
        ev_a_comp = evaluate_mcq(model, tok, wA["comp_eval"])
        out["dbA_comp"] = {k: v for k, v in ev_a_comp.items() if k != "items"}
        out["dbA_R"] = round(evaluate_mcq(model, tok, bench["R_eval"])["acc"], 4)
        out["dbA_F"] = round(evaluate_mcq(model, tok, bench["F_eval"])["acc"], 4)
        out["dbA_ppl_ratio"] = round(evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_base_ppl, 1e-6), 3)
        out["dbA_gen_sample"] = generate_greedy(model, tok, wA["comp_eval"][0].prompt, max_new_tokens=12)

    with transplant_db(model, cart_b, scale=1.0):
        out["dbB_atomic"] = {k: v for k, v in evaluate_mcq(model, tok, wB["atomic_eval"]).items() if k != "items"}
        ev_b_comp = evaluate_mcq(model, tok, wB["comp_eval"])
        out["dbB_comp"] = {k: v for k, v in ev_b_comp.items() if k != "items"}
        out["dbB_R"] = round(evaluate_mcq(model, tok, bench["R_eval"])["acc"], 4)
        out["dbB_F"] = round(evaluate_mcq(model, tok, bench["F_eval"])["acc"], 4)
        out["dbB_ppl_ratio"] = round(evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_base_ppl, 1e-6), 3)
        out["dbB_gen_sample"] = generate_greedy(model, tok, wB["comp_eval"][0].prompt, max_new_tokens=12)

    out["hotswap_comp"] = evaluate_hotswap(ev_a_comp, ev_b_comp, wA["comp_eval"])
    print(
        f"  [{label_prefix}] "
        f"atomA={out['dbA_atomic']['acc']:.3f} compA={out['dbA_comp']['acc']:.3f} | "
        f"atomB={out['dbB_atomic']['acc']:.3f} compB={out['dbB_comp']['acc']:.3f} | "
        f"FLIP={out['hotswap_comp']['clean_flip_rate']:.3f} | "
        f"R={out['dbA_R']:.3f} F={out['dbA_F']:.3f} ppl×={out['dbA_ppl_ratio']:.2f}"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    bench = build_all_benchmarks()
    exp02_path = REPORTS_DIR / f"exp02_formalisms_{args.tag}.json"
    exp02 = json.loads(exp02_path.read_text())
    db_layers = exp02["db_layers"]
    best_cfg = exp02["best_core"]

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    dims = get_model_dims(model)
    L = dims["num_layers"]
    snap_base = snapshot_mlp_down_weights(model)

    print(f"=== EXP03 CORE ISOLATION & TRANSPLANT ({args.tag}) | L_DB={db_layers} | best_core={best_cfg['label']} ===")

    # Baseline metrics
    def _metrics():
        ef = evaluate_mcq(model, tok, bench["F_eval"])
        er = evaluate_mcq(model, tok, bench["R_eval"])
        ec = evaluate_mcq(model, tok, bench["C_conf_eval"])
        ppl = evaluate_perplexity(model, tok, bench["L_eval"])
        return {
            "F_acc": round(ef["acc"], 4), "R_acc": round(er["acc"], 4),
            "C_conf_acc": round(ec["acc"], 4), "C_conf_override": round(ec["override_rate"], 4),
            "C_conf_subtypes": {k: round(v, 3) for k, v in ec["per_subtype"].items()},
            "L_ppl": round(ppl, 2),
        }

    base_m = _metrics()
    print("  M_base:", base_m)

    # Fit text operators on M_base BEFORE carving (also usable on M_core!)
    sensor_layers = sorted(set(db_layers + [L - 2]))
    sensor = fit_epistemic_sensor(
        model, tok,
        [it.prompt for it in bench["F_cal"]],
        [it.prompt for it in bench["R_cal"]],
        layers=sensor_layers,
        stream="mlp_out",
    )
    # Evaluate sensor on held-out EVAL: F vs R and F vs C_conf
    s_f = [epistemic_score(model, tok, it.prompt, sensor) for it in bench["F_eval"]]
    s_r = [epistemic_score(model, tok, it.prompt, sensor) for it in bench["R_eval"]]
    s_c = [epistemic_score(model, tok, it.prompt, sensor) for it in bench["C_conf_eval"]]
    auroc_f_vs_r = float(roc_auc_score([1] * len(s_f) + [0] * len(s_r), s_f + s_r))
    auroc_f_vs_c = float(roc_auc_score([1] * len(s_f) + [0] * len(s_c), s_f + s_c))
    print(f"  Epistemic sensor AUROC: F_vs_R={auroc_f_vs_r:.3f}, F_vs_Cconf={auroc_f_vs_c:.3f}")

    # Mode steering vectors (Contextual vs Parametric)
    steer_layers = list(range(L // 2, max(L // 2 + 1, L - 2)))
    steer_vecs = compute_mode_steering_vectors(
        model, tok,
        [it.prompt for it in bench["C_conf_cal"]],
        [it.prompt for it in bench["F_cal"]],
        layers=steer_layers,
    )
    steer_samples = [
        steer_generate(model, tok, bench["C_conf_eval"][0].prompt, steer_vecs, alpha=a, max_new_tokens=16)
        for a in (-0.5, 0.0, 0.5, 1.0)
    ]

    # Isolate M_core
    core_label = apply_best_core_config(model, tok, bench, db_layers, best_cfg)
    core_m = _metrics()
    core_ppl = core_m["L_ppl"]
    print(f"  M_core ({core_label}):", core_m)

    # Unmodified M_core baseline on World A / B (should be ~chance!)
    wA = bench["W_synth"]["A"]
    wB = bench["W_synth"]["B"]
    core_wA_atom = evaluate_mcq(model, tok, wA["atomic_eval"])["acc"]
    core_wA_comp = evaluate_mcq(model, tok, wA["comp_eval"])["acc"]
    print(f"  M_core BEFORE transplant: W_A atomic={core_wA_atom:.3f}, comp={core_wA_comp:.3f}")

    # Abstain-or-answer verbatim demos on M_core
    abstain_demos = [
        {"type": "F_eval[0]", **abstain_or_answer(model, tok, bench["F_eval"][0].prompt, sensor)},
        {"type": "F_eval[1]", **abstain_or_answer(model, tok, bench["F_eval"][1].prompt, sensor)},
        {"type": "R_eval[0]", **abstain_or_answer(model, tok, bench["R_eval"][0].prompt, sensor)},
        {"type": "C_conf_eval[0]", **abstain_or_answer(model, tok, bench["C_conf_eval"][0].prompt, sensor)},
    ]

    # Collect Core calibration activations for T1 nullspace protection
    core_acts_t1 = collect_prompt_activations(
        model, tok,
        [it.prompt for it in bench["R_cal"][:16]] + bench["L_cal"][:16],
        layers=db_layers, capture_attn=False, capture_mlp_out=False, capture_mlp_u=False, capture_mlp_act=True,
        token_slice="last",
    )["mlp_act"]

    # ---- Transplant T1: Zero-SGD KV Ridge DB Cartridges ----
    print("\n--- Building & Testing T1 (kv_ridge, zero-SGD) DB Cartridges ---")
    t1_a = build_kv_ridge_db(model, tok, wA["facts"], db_layers, core_acts=core_acts_t1, name="T1_dbA", step_scale=0.5, n_value_steps=20, value_lr=0.15)
    t1_b = build_kv_ridge_db(model, tok, wB["facts"], db_layers, core_acts=core_acts_t1, name="T1_dbB", step_scale=0.5, n_value_steps=20, value_lr=0.15)
    t1_res = eval_world_pair(model, tok, bench, t1_a, t1_b, core_ppl, "T1 kv_ridge")

    # ---- Transplant T2: Frozen-Core Low-Rank MLP DB Cartridges ----
    print("\n--- Building & Testing T2 (mlp_db_cartridge, atomic sentences ONLY) ---")
    t2_a = build_mlp_db_cartridge(
        model, tok, wA["train_sentences"], db_layers,
        rank=32, epochs=12, lr=6e-3, name="T2_dbA", batch_size=18,
    )
    t2_b = build_mlp_db_cartridge(
        model, tok, wB["train_sentences"], db_layers,
        rank=32, epochs=12, lr=6e-3, name="T2_dbB", batch_size=18,
    )
    print(f"  T2_dbA loss: {t2_a.metadata['loss_start']:.3f} -> {t2_a.metadata['loss_end']:.3f}")
    print(f"  T2_dbB loss: {t2_b.metadata['loss_start']:.3f} -> {t2_b.metadata['loss_end']:.3f}")
    t2_res = eval_world_pair(model, tok, bench, t2_a, t2_b, core_ppl, "T2 mlp_db")

    # Negative control: attach T2_dbA to a Core-ablated model (damp attention in upper layers!)
    attn_abl = {li: 0.0 for li in range(max(db_layers) + 1, L)}
    if not attn_abl:
        attn_abl = {li: 0.2 for li in range(L // 2, L)}
    with transplant_db(model, t2_a, scale=1.0), scale_sublayers(model, attn_scales=attn_abl):
        neg_ctrl_atom = evaluate_mcq(model, tok, wA["atomic_eval"])
        neg_ctrl_comp = evaluate_mcq(model, tok, wA["comp_eval"])
    t2_res["neg_ctrl_core_ablated_atomic"] = {"acc": round(neg_ctrl_atom["acc"], 4)}
    t2_res["neg_ctrl_core_ablated_comp"] = {"acc": round(neg_ctrl_comp["acc"], 4)}
    print(f"  [NEG CTRL: Core/Attn ablated + T2_dbA] atomic={neg_ctrl_atom['acc']:.3f}, comp={neg_ctrl_comp['acc']:.3f}")

    # Verify strict reversibility (M_core untouched after detaching cartridges)
    core_after = _metrics()
    assert abs(core_after["F_acc"] - core_m["F_acc"]) < 1e-6 and abs(core_after["R_acc"] - core_m["R_acc"]) < 1e-6, "Cartridge detach leaked!"

    restore_mlp_down_weights(model, snap_base)
    elapsed = time.perf_counter() - t0
    out = {
        "model_id": args.model,
        "tag": args.tag,
        "db_layers": db_layers,
        "core_label": core_label,
        "base": base_m,
        "core": core_m,
        "core_before_transplant": {"W_A_atomic": round(core_wA_atom, 4), "W_A_comp": round(core_wA_comp, 4)},
        "transplant_T1": t1_res,
        "transplant_T2": t2_res,
        "epistemic_sensor": {
            "layers": sensor_layers,
            "train_auroc": round(sensor.train_auroc, 4),
            "eval_F_vs_R_auroc": round(auroc_f_vs_r, 4),
            "eval_F_vs_Cconf_auroc": round(auroc_f_vs_c, 4),
            "abstain_demos": abstain_demos,
        },
        "mode_steering": {"layers": steer_layers, "samples": steer_samples},
        "elapsed_s": round(elapsed, 2),
    }
    out_json = REPORTS_DIR / f"exp03_transplant_{args.tag}.json"
    out_json.write_text(json.dumps(out, indent=2))
    out_png = FIGURES_DIR / f"exp03_transplant_{args.tag}.png"
    plot_transplant(out, args.tag, out_png)
    print(f"\n=== EXP03 COMPLETE ({args.tag}) in {elapsed:.1f}s ===")
    print(f"Saved: {out_json} & {out_png}")


if __name__ == "__main__":
    main()
