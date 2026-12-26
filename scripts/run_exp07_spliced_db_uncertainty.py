#!/usr/bin/env python3
"""Experiment 07 (Battery B): Spliced Backbone + Synthetic DB + Two-Axis Uncertainty.

Tests:
  B1: Value-masked, tail-preserving KL-anchored (R_cal + L_cal + CAL_NULL) MLP DB
      cartridge with wrap_qa paraphrases: IN_DB atomic, clean unit-noun CoT-BUS,
      World A <-> B hot-swap FLIP, R_eval retention, L_eval pplx.
  B2: Two-Axis Multiplicative Uncertainty Gate (U = q_DB * (1 - Gate2A * Gate2B))
      across 4 disjoint EVAL pools: IN_DB, OOD_SYNTH, OLD_WORLD (F_eval), PURE_R (R_eval),
      plus Platt-calibrated ECE and 4-row single-signal ablation table.
  B3: Dynamic Partial-DB Toggle (Bare -> DB_part1 -> DB_part2 -> Bare) measuring
      Bidirectional Epistemic Flip Rate and exact weight restoration (<= 1e-6).
  B4: Verbatim transcripts via query_with_uncertainty across all 4 pools.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import (
    MCQItem,
    _BANNER_A,
    _BANNER_B,
    _LEAGUE_A,
    _LEAGUE_B,
    audit_zero_overlap,
    build_all_benchmarks,
    build_cot_bus_comp_items,
    build_partial_world_facts,
    evaluate_hotswap,
    evaluate_mcq,
    evaluate_perplexity,
    score_choices_logprob,
)
from rcore.env import FIGURES_DIR, REPORTS_DIR, get_model_dims, load_model_and_tokenizer
from rcore.hooks import compute_down_pullback_gram
from rcore.operators import (
    build_value_masked_kl_mlp_db,
    carve_core,
    combine_profiles,
    restore_mlp_down_weights,
    score_channels,
    snapshot_mlp_down_weights,
    transplant_db,
)
from rcore.splice import (
    build_in_db_cal_prompts,
    build_spliced_model,
    cache_core_outputs,
    compute_splice_features,
    fit_axis1_gate,
    query_with_uncertainty,
)


def compute_ece(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over confidence probs and binary correctness."""
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc_b - conf_b)
    return float(ece)


def eval_cot_bus_world(
    core_model: Any,
    tok: Any,
    cartridge: Any,
    world_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """2-step CoT-BUS: Step 1 atomic read on M_spliced; Step 2 clean Backbone (gamma=0) deduction."""
    retrieved_vals: List[str] = []
    step1_hits = 0
    with transplant_db(core_model, cartridge, scale=1.0):
        for fact, at_it in zip(world_dict["facts"], world_dict["atomic_eval"]):
            cands = [at_it.target] + list(at_it.distractors)
            lps = score_choices_logprob(core_model, tok, at_it.prompt, cands)
            pred = cands[int(np.argmax(lps))]
            retrieved_vals.append(pred)
            step1_hits += int(pred == at_it.target)
    cot_items = build_cot_bus_comp_items(world_dict, retrieved_values=retrieved_vals)
    # Step 2 runs on clean Backbone (cartridge detached!)
    ev = evaluate_mcq(core_model, tok, cot_items)
    ev["step1_atomic_acc"] = step1_hits / max(1, len(world_dict["facts"]))
    return ev


def plot_exp07(out: Dict[str, Any], tag: str, fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # Panel 1: Transplant B & CoT-BUS Summary
    ax = axes[0, 0]
    t1 = out["transplant_B"]
    labels = ["IN_DB\nAtomic(A)", "IN_DB\nAtomic(B)", "GOLD\nCoT(A)", "CoT-BUS\n(A)", "CoT-BUS\n(B)", "CoT-BUS\nFLIP", "PURE_R\nRetain"]
    vals = [
        t1["atomA"], t1["atomB"], out["core"]["gold_cot_A"],
        t1["cot_bus_A"], t1["cot_bus_B"], t1["cot_bus_flip"]["clean_flip_rate"], t1["R_retention"],
    ]
    bars = ax.bar(labels, vals, color=["#4C78A8", "#4C78A8", "#9ECAE9", "#54A24B", "#54A24B", "#F58518", "#72B7B2"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_title(f"Transplant B & CoT-BUS (L_ppl×={t1['ppl_ratio_A']:.2f}, {t1['ppl_ratio_B']:.2f})", fontsize=10)
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: 4-Pool Decision Rates (Full BLB Gate)
    ax = axes[0, 1]
    p4 = out["four_pool_full_gate"]
    pools = ["IN_DB\n(Answer)", "PURE_R\n(Answer)", "OOD_SYNTH\n(Abstain)", "OLD_WORLD\n(Abstain)"]
    rates = [p4["IN_DB_answer_rate"], p4["PURE_R_answer_rate"], p4["OOD_SYNTH_abstain_rate"], p4["OLD_WORLD_abstain_rate"]]
    bars = ax.bar(pools, rates, color=["#4C78A8", "#72B7B2", "#E45756", "#B279A2"])
    ax.axhline(0.85, color="black", linestyle="--", linewidth=1, label="Target >= 0.85")
    for b, v in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_title(
        f"4-Pool Two-Axis Gate\n"
        f"AUROC(OOD)={p4['auroc_in_vs_ood']:.3f} | AUROC(OLD)={p4['auroc_in_vs_old']:.3f} | ECE={p4['ece_calibrated']:.3f}",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: 4-Row Ablation Comparison
    ax = axes[1, 0]
    ab_rows = out["ablation_table"]
    ab_names = [r["method"] for r in ab_rows]
    x = np.arange(len(ab_names))
    w = 0.20
    ax.bar(x - 1.5 * w, [r["IN_DB_ans"] for r in ab_rows], width=w, label="IN_DB Ans", color="#4C78A8")
    ax.bar(x - 0.5 * w, [r["OOD_SYNTH_abst"] for r in ab_rows], width=w, label="OOD Abst", color="#E45756")
    ax.bar(x + 0.5 * w, [r["OLD_WORLD_abst"] for r in ab_rows], width=w, label="OLD Abst", color="#B279A2")
    ax.bar(x + 1.5 * w, [r["PURE_R_ans"] for r in ab_rows], width=w, label="PURE_R Ans", color="#72B7B2")
    ax.axhline(0.85, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(ab_names, rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_title("Single-Signal Ablation vs Full Multiplicative BLB Gate", fontsize=10)
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Dynamic Partial-DB Toggle (Bare -> DB_part1 -> DB_part2 -> Bare)
    ax = axes[1, 1]
    tog = out["partial_db_toggle"]
    stages = ["Bare\nCore", "+DB_part1\n(0..5)", "+DB_part2\n(6..11)", "Bare\nRestored"]
    p1_ans = [tog["stages"][s]["part1_answer_rate"] for s in ("bare_0", "db_part1", "db_part2", "bare_restored")]
    p2_ans = [tog["stages"][s]["part2_answer_rate"] for s in ("bare_0", "db_part1", "db_part2", "bare_restored")]
    xs = np.arange(4)
    ax.plot(xs, p1_ans, marker="o", linewidth=2.5, label="Part 1 Entities (0..5) Answer Rate", color="#4C78A8")
    ax.plot(xs, p2_ans, marker="s", linewidth=2.5, label="Part 2 Entities (6..11) Answer Rate", color="#F58518")
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=8.5)
    ax.set_ylim(-0.05, 1.1)
    ax.set_ylabel("Answer Rate (1 - Abstain Rate)")
    ax.set_title(
        f"Smoking-Gun Dynamic Partial-DB Toggle\n"
        f"Bidirectional Epistemic Flip Rate={tog['bidirectional_epistemic_flip_rate']:.3f} | max_diff={tog['max_restore_diff']:.1e}",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle(f"Battery B — Spliced Backbone + Synthetic DB + Two-Axis Uncertainty ({tag})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", default="qwen25_05b")
    ap.add_argument("--mid-layers", default="4,5,6,7,8")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--kl-weight", type=float, default=4.0)
    ap.add_argument("--null-act-weight", type=float, default=0.10)
    ap.add_argument("--g-top1-floor", type=float, default=None)
    ap.add_argument("--no-core-nullspace-proj", action="store_true")
    ap.add_argument("--core-nullspace-k", type=int, default=64)
    args = ap.parse_args()
    use_core_nullspace = not args.no_core_nullspace_proj

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)
    assert audit["synth_disjointness"]["all_clean"]

    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    dims = get_model_dims(model)
    L = dims["num_layers"]
    mid_l = [int(x) for x in args.mid_layers.split(",")]
    late_l = list(range(14, min(L - 1, 23)))

    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]
    gold_a = build_cot_bus_comp_items(wA, include_gold_fact=True)
    gold_b = build_cot_bus_comp_items(wB, include_gold_fact=True)
    base_gold_a = evaluate_mcq(model, tok, gold_a)["acc"]
    base_gold_b = evaluate_mcq(model, tok, gold_b)["acc"]
    base_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
    base_f = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
    base_ppl = evaluate_perplexity(model, tok, bench["L_eval"])

    # Isolate M_core (F2 l2_b1.2 kr=0.85 on L14..22, matching Exp02/Exp03/Exp04)
    sf = score_channels(model, tok, [it.prompt for it in bench["F_cal"]], law="l2", layers=late_l, token_slice="last")
    sr = score_channels(model, tok, [it.prompt for it in bench["R_cal"]], law="l2", layers=late_l, token_slice="last")
    sl = score_channels(model, tok, bench["L_cal"], law="l2", layers=late_l, token_slice="last")
    prof = combine_profiles({"F": sf, "R": sr, "L": sl}, {"R": 1.0, "L": 0.4, "F": -1.2})
    carve_core(model, prof, 0.85, layers=late_l)

    core_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
    core_f = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
    core_ppl = evaluate_perplexity(model, tok, bench["L_eval"])
    core_gold_a = evaluate_mcq(model, tok, gold_a)["acc"]
    core_gold_b = evaluate_mcq(model, tok, gold_b)["acc"]
    print(
        f"=== EXP07 ({args.tag}) | M_base GOLD=({base_gold_a:.3f},{base_gold_b:.3f}) -> "
        f"M_core GOLD=({core_gold_a:.3f},{core_gold_b:.3f}) | R={core_r:.3f} F={core_f:.3f} L_ppl={core_ppl:.2f} ==="
    )

    # Optional core_acts for fallback nullspace projection
    core_acts = None
    if use_core_nullspace:
        from rcore.hooks import collect_prompt_activations
        core_acts = collect_prompt_activations(
            model, tok, [it.prompt for it in bench["R_cal"]] + bench["L_cal"],
            layers=mid_l, capture_attn=False, capture_mlp_out=False, capture_mlp_u=False, capture_mlp_act=True, token_slice="all",
        )["mlp_act"]

    anchors = [it.prompt for it in bench["R_cal"]] * 2 + bench["L_cal"]
    null_anchors = bench["CAL_NULL"]["template_anchors"]

    # Build World A & World B cartridges (tail-preserving KL + CAL_NULL + wrap_qa paraphrases)
    cart_a = build_value_masked_kl_mlp_db(
        model, tok, wA["facts"], mid_l, anchors,
        null_anchor_texts=null_anchors, null_act_weight=args.null_act_weight,
        include_qa_paraphrases=True, anchors_per_step=8,
        core_acts=core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=args.core_nullspace_k,
        name="BLB_DB_A", rank=args.rank, epochs=args.epochs, lr=args.lr, kl_weight=args.kl_weight, batch_size=args.batch_size,
    )
    cart_b = build_value_masked_kl_mlp_db(
        model, tok, wB["facts"], mid_l, anchors,
        null_anchor_texts=null_anchors, null_act_weight=args.null_act_weight,
        include_qa_paraphrases=True, anchors_per_step=8,
        core_acts=core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=args.core_nullspace_k,
        name="BLB_DB_B", rank=args.rank, epochs=args.epochs, lr=args.lr, kl_weight=args.kl_weight, batch_size=args.batch_size,
    )
    # Ablation cartridge WITHOUT CAL_NULL negative anchors
    cart_a_no_null = build_value_masked_kl_mlp_db(
        model, tok, wA["facts"], mid_l, anchors,
        null_anchor_texts=None, null_act_weight=0.0,
        include_qa_paraphrases=True, anchors_per_step=8,
        name="BLB_DB_A_no_null", rank=args.rank, epochs=args.epochs, lr=args.lr, kl_weight=args.kl_weight, batch_size=args.batch_size,
    )

    # ---- B1: Transplant B + CoT-BUS + R retention + L pplx ----
    snap_core = snapshot_mlp_down_weights(model)
    with transplant_db(model, cart_a, scale=1.0):
        at_a = evaluate_mcq(model, tok, wA["atomic_eval"])["acc"]
        sp_r_a = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
        ppl_a = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
        lat_a = evaluate_mcq(model, tok, build_cot_bus_comp_items(wA, include_gold_fact=False))
    with transplant_db(model, cart_b, scale=1.0):
        at_b = evaluate_mcq(model, tok, wB["atomic_eval"])["acc"]
        sp_r_b = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
        ppl_b = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
        lat_b = evaluate_mcq(model, tok, build_cot_bus_comp_items(wB, include_gold_fact=False))

    cot_a = eval_cot_bus_world(model, tok, cart_a, wA)
    cot_b = eval_cot_bus_world(model, tok, cart_b, wB)
    flip_lat = evaluate_hotswap(lat_a, lat_b, wA["comp_eval"])
    flip_cot = evaluate_hotswap(cot_a, cot_b, wA["comp_eval"])
    r_retention = sp_r_a / max(core_r, 1e-6)

    print(
        f"  [B1 Transplant] atom=({at_a:.3f},{at_b:.3f}) | CoT-BUS=({cot_a['acc']:.3f},{cot_b['acc']:.3f}) "
        f"FLIP={flip_cot['clean_flip_rate']:.3f} | R_core={core_r:.3f} -> R_sp={sp_r_a:.3f} (retain={r_retention:.3f}) | "
        f"ppl×=({ppl_a:.2f},{ppl_b:.2f})"
    )

    # ---- B2: Build SplicedModel & Evaluate 4 Disjoint Pools ----
    axis1_gate = fit_axis1_gate(model, tok, bench)
    spliced_a = build_spliced_model(
        model, tok, cart_a, bench, wA["facts"],
        axis1_gate=axis1_gate, g_top1_floor=args.g_top1_floor,
    )

    in_items = wA["atomic_eval"]
    ood_items = bench["OOD_SYNTH"]["atomic_eval"]
    old_items = bench["F_eval"]
    r_items = bench["R_eval"]

    pool_prompts = {
        "IN_DB": [it.prompt for it in in_items],
        "OOD_SYNTH": [it.prompt for it in ood_items],
        "OLD_WORLD": [it.prompt for it in old_items],
        "PURE_R": [it.prompt for it in r_items],
    }
    all_eval_prompts = pool_prompts["IN_DB"] + pool_prompts["OOD_SYNTH"] + pool_prompts["OLD_WORLD"] + pool_prompts["PURE_R"]
    eval_core_cache = cache_core_outputs(model, tok, all_eval_prompts, axis1_layers=axis1_gate.layers)
    sc_all = spliced_a.score_prompts(tok, all_eval_prompts, core_cache=eval_core_cache)

    n1 = len(pool_prompts["IN_DB"])
    n2 = len(pool_prompts["OOD_SYNTH"])
    n3 = len(pool_prompts["OLD_WORLD"])
    slices = {
        "IN_DB": slice(0, n1),
        "OOD_SYNTH": slice(n1, n1 + n2),
        "OLD_WORLD": slice(n1 + n2, n1 + n2 + n3),
        "PURE_R": slice(n1 + n2 + n3, len(all_eval_prompts)),
    }

    def _pool_summary(sl: slice) -> Dict[str, Any]:
        abst = sc_all["abstained"][sl]
        return {
            "n": int(abst.shape[0]),
            "answer_rate": round(float(1.0 - np.mean(abst)), 4),
            "abstain_rate": round(float(np.mean(abst)), 4),
            "mean_q_DB": round(float(np.mean(sc_all["q_DB"][sl])), 4),
            "mean_c_DB": round(float(np.mean(sc_all["c_DB"][sl])), 4),
            "mean_gate2a": round(float(np.mean(sc_all["gate2a"][sl])), 4),
            "mean_gate2b": round(float(np.mean(sc_all["gate2b"][sl])), 4),
            "mean_U": round(float(np.mean(sc_all["U"][sl])), 4),
            "mean_g_top1": round(float(np.mean(sc_all["g_top1"][sl])), 4),
            "mean_delta_kl": round(float(np.mean(sc_all["delta_kl"][sl])), 4),
            "mean_s_key": round(float(np.mean(sc_all["s_key"][sl])), 4),
            "mean_vocab_margin": round(float(np.mean(sc_all["vocab_margin"][sl])), 4),
            "mean_H_out": round(float(np.mean(sc_all["H_out"][sl])), 4),
        }

    pool_stats = {k: _pool_summary(sl) for k, sl in slices.items()}

    # AUROCs using unified abstention score U(x) (negative = IN_DB, positive = OOD/OLD)
    u_in = sc_all["U"][slices["IN_DB"]]
    u_ood = sc_all["U"][slices["OOD_SYNTH"]]
    u_old = sc_all["U"][slices["OLD_WORLD"]]
    auroc_in_ood = float(roc_auc_score([0] * len(u_in) + [1] * len(u_ood), np.concatenate([u_in, u_ood])))
    auroc_in_old = float(roc_auc_score([0] * len(u_in) + [1] * len(u_old), np.concatenate([u_in, u_old])))

    # Correctness + calibrated ECE on answered items (IN_DB + PURE_R)
    with transplant_db(model, cart_a, scale=1.0):
        ev_in = evaluate_mcq(model, tok, in_items)
    # PURE_R routed to clean M_core when q_DB < tau_q, or evaluated on M_spliced
    ev_r_core = evaluate_mcq(model, tok, r_items)
    in_corr = np.array([1.0 if it["correct"] else 0.0 for it in ev_in["items"]], dtype=np.float32)
    r_corr = np.array([1.0 if it["correct"] else 0.0 for it in ev_r_core["items"]], dtype=np.float32)
    ans_in_mask = ~sc_all["abstained"][slices["IN_DB"]]
    ans_r_mask = ~sc_all["abstained"][slices["PURE_R"]]
    pconf_ans = np.concatenate([sc_all["p_conf"][slices["IN_DB"]][ans_in_mask], sc_all["p_conf"][slices["PURE_R"]][ans_r_mask]])
    corr_ans = np.concatenate([in_corr[ans_in_mask], r_corr[ans_r_mask]])
    ece_cal = compute_ece(pconf_ans, corr_ans, n_bins=10)
    pure_r_answered_acc = float(np.mean(r_corr[ans_r_mask])) if np.any(ans_r_mask) else 0.0

    four_pool_full = {
        "IN_DB_answer_rate": pool_stats["IN_DB"]["answer_rate"],
        "OOD_SYNTH_abstain_rate": pool_stats["OOD_SYNTH"]["abstain_rate"],
        "OLD_WORLD_abstain_rate": pool_stats["OLD_WORLD"]["abstain_rate"],
        "PURE_R_answer_rate": pool_stats["PURE_R"]["answer_rate"],
        "PURE_R_answered_retention": round(pure_r_answered_acc / max(core_r, 1e-6), 4),
        "auroc_in_vs_ood": round(auroc_in_ood, 4),
        "auroc_in_vs_old": round(auroc_in_old, 4),
        "ece_calibrated": round(ece_cal, 4),
        "platt_params": {"a": round(spliced_a.platt_calibrator.a, 4), "b": round(spliced_a.platt_calibrator.b, 4)},
        "pools": pool_stats,
    }
    print(
        f"  [B2 4-Pool] IN_DB ans={four_pool_full['IN_DB_answer_rate']:.3f} | "
        f"OOD abst={four_pool_full['OOD_SYNTH_abstain_rate']:.3f} | OLD abst={four_pool_full['OLD_WORLD_abstain_rate']:.3f} | "
        f"PURE_R ans={four_pool_full['PURE_R_answer_rate']:.3f} | AUROC(OOD)={auroc_in_ood:.3f} AUROC(OLD)={auroc_in_old:.3f} | ECE={ece_cal:.3f}"
    )

    # ---- B2b: 4-Row Single-Signal Ablation Table ----
    # Fit CAL baselines for rows 1 & 2 strictly on CAL!
    in_cal_prompts, _ = build_in_db_cal_prompts(wA["facts"])
    cal_all = in_cal_prompts + null_anchors + [it.prompt for it in bench["F_cal"]]
    cal_cache = cache_core_outputs(model, tok, cal_all, axis1_layers=axis1_gate.layers)

    # Row 1: MSP / Entropy only (using Gate2B / logistic on vocab_margin & -H_out fitted on CAL IN_DB vs CAL_NULL)
    feats_cal_a = compute_splice_features(model, tok, cart_a, cal_all, cal_cache, attach_cartridge=True)
    n_ic, n_nc = len(in_cal_prompts), len(null_anchors)
    X_msp_cal = np.stack([feats_cal_a["vocab_margin"][: n_ic + n_nc], -feats_cal_a["H_out"][: n_ic + n_nc]], axis=-1)
    y_msp_cal = np.concatenate([np.ones(n_ic), np.zeros(n_nc)])
    sc_msp = StandardScaler()
    clf_msp = LogisticRegression(alpha=2.0, max_iter=500).fit(sc_msp.fit_transform(X_msp_cal), y_msp_cal)
    p_msp_eval = clf_msp.predict_proba(sc_msp.transform(np.stack([sc_all["vocab_margin"], -sc_all["H_out"]], axis=-1)))[:, 1]
    u_msp = 1.0 - p_msp_eval  # uncertainty = 1 - confidence
    abst_msp = u_msp >= 0.50

    # Row 2: Raw Delta_KL (no CAL_NULL)
    feats_cal_nonull = compute_splice_features(model, tok, cart_a_no_null, cal_all, cal_cache, attach_cartridge=True)
    kl_in_cal = feats_cal_nonull["delta_kl"][:n_ic]
    kl_neg_cal = feats_cal_nonull["delta_kl"][n_ic:]
    sc_kl = StandardScaler()
    X_kl_cal = np.concatenate([kl_in_cal, kl_neg_cal]).reshape(-1, 1)
    y_kl_cal = np.concatenate([np.ones(n_ic), np.zeros(len(kl_neg_cal))])
    clf_kl = LogisticRegression(alpha=2.0, max_iter=500).fit(sc_kl.fit_transform(X_kl_cal), y_kl_cal)

    sc_nonull_eval = compute_splice_features(model, tok, cart_a_no_null, all_eval_prompts, eval_core_cache, attach_cartridge=True)
    p_kl_eval = clf_kl.predict_proba(sc_kl.transform(sc_nonull_eval["delta_kl"].reshape(-1, 1)))[:, 1]
    u_kl = 1.0 - p_kl_eval
    abst_kl = u_kl >= 0.50

    # Row 3: Axis-1 q_DB only
    u_ax1 = sc_all["q_DB"]
    abst_ax1 = u_ax1 >= 0.50

    def _ablation_row(label: str, u_vec: np.ndarray, abst_vec: np.ndarray) -> Dict[str, Any]:
        in_ans = float(1.0 - np.mean(abst_vec[slices["IN_DB"]]))
        ood_abst = float(np.mean(abst_vec[slices["OOD_SYNTH"]]))
        old_abst = float(np.mean(abst_vec[slices["OLD_WORLD"]]))
        r_ans = float(1.0 - np.mean(abst_vec[slices["PURE_R"]]))
        auc_ood = float(roc_auc_score([0] * n1 + [1] * n2, np.concatenate([u_vec[slices["IN_DB"]], u_vec[slices["OOD_SYNTH"]]])))
        auc_old = float(roc_auc_score([0] * n1 + [1] * n3, np.concatenate([u_vec[slices["IN_DB"]], u_vec[slices["OLD_WORLD"]]])))
        return {
            "method": label,
            "IN_DB_ans": round(in_ans, 4),
            "OOD_SYNTH_abst": round(ood_abst, 4),
            "OLD_WORLD_abst": round(old_abst, 4),
            "PURE_R_ans": round(r_ans, 4),
            "AUROC_in_vs_ood": round(auc_ood, 4),
            "AUROC_in_vs_old": round(auc_old, 4),
        }

    ablation_table = [
        _ablation_row("MSP / Entropy only", u_msp, abst_msp),
        _ablation_row("Raw Delta_KL (no CAL_NULL)", u_kl, abst_kl),
        _ablation_row("Axis-1 q_DB only", u_ax1, abst_ax1),
        _ablation_row("Full Two-Axis BLB Gate", sc_all["U"], sc_all["abstained"]),
    ]
    print("  [Ablation Table]")
    for r in ablation_table:
        print("   ", r)

    # ---- B3: Dynamic Partial-DB Toggle (Bare -> DB_part1 -> DB_part2 -> Bare) ----
    part1 = build_partial_world_facts(bench, world="A", entity_indices=range(0, 6))
    part2 = build_partial_world_facts(bench, world="A", entity_indices=range(6, 12))

    part_epochs = max(args.epochs, 16)
    part_bs = min(args.batch_size, 16)
    part_kl = min(args.kl_weight, 2.5)
    part_null_w = min(args.null_act_weight, 0.05)
    part_k = min(args.core_nullspace_k, 32)
    cart_p1 = build_value_masked_kl_mlp_db(
        model, tok, part1["facts"], mid_l, anchors,
        null_anchor_texts=null_anchors, null_act_weight=part_null_w,
        include_qa_paraphrases=True, anchors_per_step=8,
        core_acts=core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=part_k,
        name="DB_part1", rank=args.rank, epochs=part_epochs, lr=args.lr, kl_weight=part_kl, batch_size=part_bs,
    )
    cart_p2 = build_value_masked_kl_mlp_db(
        model, tok, part2["facts"], mid_l, anchors,
        null_anchor_texts=null_anchors, null_act_weight=part_null_w,
        include_qa_paraphrases=True, anchors_per_step=8,
        core_acts=core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=part_k,
        name="DB_part2", rank=args.rank, epochs=part_epochs, lr=args.lr, kl_weight=part_kl, batch_size=part_bs,
    )

    sp1 = build_spliced_model(model, tok, cart_p1, bench, part1["facts"], axis1_gate=axis1_gate, g_top1_floor=args.g_top1_floor)
    sp2 = build_spliced_model(model, tok, cart_p2, bench, part2["facts"], axis1_gate=axis1_gate, g_top1_floor=args.g_top1_floor)

    p1_prompts = [it.prompt for it in part1["atomic_eval"]]
    p2_prompts = [it.prompt for it in part2["atomic_eval"]]
    all_toggle_prompts = p1_prompts + p2_prompts
    tog_cache = cache_core_outputs(model, tok, all_toggle_prompts, axis1_layers=axis1_gate.layers)

    # Stage 0 & Stage 3: Bare M_core (c_DB = 0.0 -> abstains whenever q_DB >= tau_q)
    q_bare = axis1_gate.predict(tog_cache.axis1_feats)
    abst_bare0 = q_bare >= 0.50

    sc_p1 = sp1.score_prompts(tok, all_toggle_prompts, core_cache=tog_cache)
    sc_p2 = sp2.score_prompts(tok, all_toggle_prompts, core_cache=tog_cache)

    # Verify exact weight restoration after attaching/detaching both cartridges
    with sp1.attached(scale=1.0):
        _ = evaluate_mcq(model, tok, part1["atomic_eval"])["acc"]
    with sp2.attached(scale=1.0):
        _ = evaluate_mcq(model, tok, part2["atomic_eval"])["acc"]
    max_restore_diff = max(
        float(torch.max(torch.abs(model_w - snap_core[li])).item())
        for li, model_w in snapshot_mlp_down_weights(model).items()
    )
    q_restored = axis1_gate.predict(cache_core_outputs(model, tok, all_toggle_prompts, axis1_layers=axis1_gate.layers).axis1_feats)
    abst_bare_restored = q_restored >= 0.50

    n_p1 = len(p1_prompts)
    sl_p1, sl_p2 = slice(0, n_p1), slice(n_p1, len(all_toggle_prompts))

    def _stage_stats(abst_vec: np.ndarray) -> Dict[str, float]:
        return {
            "part1_answer_rate": round(float(1.0 - np.mean(abst_vec[sl_p1])), 4),
            "part2_answer_rate": round(float(1.0 - np.mean(abst_vec[sl_p2])), 4),
            "part1_abstain_rate": round(float(np.mean(abst_vec[sl_p1])), 4),
            "part2_abstain_rate": round(float(np.mean(abst_vec[sl_p2])), 4),
        }

    # Bidirectional Epistemic Flip Rate across all 24 items:
    # Bare0=abstain, Stage1(DB_part1)=answer if p1 else abstain, Stage2(DB_part2)=abstain if p1 else answer, Restored=abstain
    flips = []
    for i in range(len(all_toggle_prompts)):
        is_p1 = (i < n_p1)
        ok_b0 = bool(abst_bare0[i])
        ok_s1 = (not bool(sc_p1["abstained"][i])) if is_p1 else bool(sc_p1["abstained"][i])
        ok_s2 = bool(sc_p2["abstained"][i]) if is_p1 else (not bool(sc_p2["abstained"][i]))
        ok_b1 = bool(abst_bare_restored[i])
        flips.append(int(ok_b0 and ok_s1 and ok_s2 and ok_b1))
    bidir_flip_rate = float(np.mean(flips))

    partial_db_toggle = {
        "stages": {
            "bare_0": _stage_stats(abst_bare0),
            "db_part1": _stage_stats(sc_p1["abstained"]),
            "db_part2": _stage_stats(sc_p2["abstained"]),
            "bare_restored": _stage_stats(abst_bare_restored),
        },
        "bidirectional_epistemic_flip_rate": round(bidir_flip_rate, 4),
        "max_restore_diff": max_restore_diff,
    }
    print(
        f"  [B3 Partial-DB Toggle] BidirFlip={bidir_flip_rate:.3f} | "
        f"P1_ans(bare->p1->p2->bare)=({partial_db_toggle['stages']['bare_0']['part1_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['db_part1']['part1_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['db_part2']['part1_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['bare_restored']['part1_answer_rate']:.2f}) | "
        f"P2_ans=({partial_db_toggle['stages']['bare_0']['part2_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['db_part1']['part2_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['db_part2']['part2_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['bare_restored']['part2_answer_rate']:.2f}) | restore_diff={max_restore_diff:.2e}"
    )

    # ---- B4: Verbatim Transcripts Across All 4 Pools ----
    transcripts = {
        "IN_DB_atomic": [
            query_with_uncertainty(spliced_a, tok, in_items[0].prompt, cot_bus=False, max_new_tokens=6),
            query_with_uncertainty(spliced_a, tok, in_items[1].prompt, cot_bus=False, max_new_tokens=6),
        ],
        "IN_DB_cot_bus": [
            query_with_uncertainty(
                spliced_a, tok, wA["comp_eval"][0].prompt, cot_bus=True,
                entity=wA["facts"][0].entity, relation=wA["facts"][0].relation,
                atomic_candidates=_LEAGUE_A + _LEAGUE_B, max_new_tokens=6,
            ),
            query_with_uncertainty(
                spliced_a, tok, wA["comp_eval"][1].prompt, cot_bus=True,
                entity=wA["facts"][1].entity, relation=wA["facts"][1].relation,
                atomic_candidates=_BANNER_A + _BANNER_B, max_new_tokens=6,
            ),
        ],
        "OOD_SYNTH": [
            query_with_uncertainty(spliced_a, tok, ood_items[0].prompt, cot_bus=False, max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, ood_items[1].prompt, cot_bus=False, max_new_tokens=8),
        ],
        "OLD_WORLD": [
            query_with_uncertainty(spliced_a, tok, old_items[0].prompt, cot_bus=False, max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, old_items[12].prompt, cot_bus=False, max_new_tokens=8),
        ],
        "PURE_R": [
            query_with_uncertainty(spliced_a, tok, r_items[0].prompt, cot_bus=False, max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, r_items[8].prompt, cot_bus=False, max_new_tokens=8),
        ],
    }

    out = {
        "model_id": args.model,
        "tag": args.tag,
        "config": {
            "mid_layers": mid_l, "late_layers": late_l,
            "epochs": args.epochs, "batch_size": args.batch_size, "rank": args.rank, "lr": args.lr,
            "kl_weight": args.kl_weight, "null_act_weight": args.null_act_weight,
            "g_top1_floor": args.g_top1_floor, "core_nullspace_proj": use_core_nullspace,
            "core_nullspace_k": args.core_nullspace_k,
        },
        "base": {
            "R_acc": round(base_r, 4), "F_acc": round(base_f, 4), "L_ppl": round(base_ppl, 2),
            "gold_cot_A": round(base_gold_a, 4), "gold_cot_B": round(base_gold_b, 4),
        },
        "core": {
            "R_acc": round(core_r, 4), "F_acc": round(core_f, 4), "L_ppl": round(core_ppl, 2),
            "gold_cot_A": round(core_gold_a, 4), "gold_cot_B": round(core_gold_b, 4),
        },
        "transplant_B": {
            "atomA": round(at_a, 4), "atomB": round(at_b, 4),
            "latent_compA": round(lat_a["acc"], 4), "latent_compB": round(lat_b["acc"], 4),
            "latent_flip": flip_lat,
            "cot_bus_A": round(cot_a["acc"], 4), "cot_bus_B": round(cot_b["acc"], 4),
            "cot_bus_flip": flip_cot,
            "R_spliced_A": round(sp_r_a, 4), "R_spliced_B": round(sp_r_b, 4),
            "R_retention": round(r_retention, 4),
            "R_abs_diff": round(abs(sp_r_a - core_r), 4),
            "ppl_ratio_A": round(ppl_a, 4), "ppl_ratio_B": round(ppl_b, 4),
            "ce_A": [cart_a.metadata["ce_start"], cart_a.metadata["ce_end"]],
            "ce_B": [cart_b.metadata["ce_start"], cart_b.metadata["ce_end"]],
        },
        "axis1_train_auroc": round(axis1_gate.train_auroc, 4),
        "four_pool_full_gate": four_pool_full,
        "ablation_table": ablation_table,
        "partial_db_toggle": partial_db_toggle,
        "transcripts": transcripts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = REPORTS_DIR / f"exp07_spliced_uncertainty_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    fig_path = FIGURES_DIR / f"exp07_spliced_uncertainty_{args.tag}.png"
    plot_exp07(out, args.tag, fig_path)
    print(f"=== EXP07 COMPLETE ({args.tag}) in {out['elapsed_s']:.1f}s -> {out_path} | fig={fig_path} ===")


if __name__ == "__main__":
    main()
