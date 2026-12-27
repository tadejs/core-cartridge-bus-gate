#!/usr/bin/env python3
"""Experiment 07 v2 (Battery B Hardened): 6-Pool Adversarial Spliced-DB & Two-Axis Uncertainty Suite.

Addresses all Carbon Red-Team Audit findings with strict zero-leakage controls:
  - Strict 3-way QA template split (train_qa_prompts / cal_qa_prompts / eval_qa_prompts);
    all IN_DB and OOD_SYNTH evaluations use 48 strictly unseen eval-template queries.
  - All 6 disjoint EVAL pools:
      1. IN_DB_UNSEEN (48 unseen-template queries)
      2. OOD_SYNTH (48 unseen-template queries over disjoint unseen nonces)
      3. OLD_WORLD (36 F_eval queries)
      4. PURE_R (36 R_eval queries)
      5. KNOWN_ENT_UNSTORED_REL (24 queries: 12 IN_DB entities x {export, mayor}, relation AFTER entity)
      6. ADVERSARIAL_FORMAT_SWAP (16 short Wh- pure reasoning + 16 verbose 2-sentence Y/N OOD/OLD)
    plus OLD_WORLD_COMPLETION (24 low-entropy direct completions) in the 4-row ablation table.
  - Global Selective ECE across ALL answered items from ALL 6 pools (falsely answered
    OOD_SYNTH / OLD_WORLD / KNOWN_ENT_UNSTORED_REL / OOD_VERBOSE_YN count as correct=0).
  - M_base + DB_synth vs M_core + DB_synth controlled comparison.
  - Zero-Oracle CoT-BUS (`cot_bus='auto'`, prompt-only parsing, zero caller entity/relation/candidates)
    alongside MCQ-assisted CoT-BUS.
  - ONE unified step-matched hyperparameter config for both full and partial DBs, with real
    `scale=0.0` bare forward scoring (no hardcoded c_DB=0) and full R_eval / L_pplx / OOD_SYNTH
    logging on DB_part1 and DB_part2.
  - Portable `--dtype` (`float32`/`bfloat16`/`float16`) and `--device` (`auto`/`cuda`/`mps`/`cpu`).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import (
    MCQItem,
    audit_zero_overlap,
    build_all_benchmarks,
    build_cot_bus_comp_items,
    build_partial_world_facts,
    evaluate_hotswap,
    evaluate_hotswap_gated,
    evaluate_mcq,
    evaluate_perplexity,
    score_choices_logprob,
)
from ccbg.env import FIGURES_DIR, REPORTS_DIR, get_model_dims, load_model_and_tokenizer
from ccbg.hooks import collect_prompt_activations
from ccbg.operators import (
    build_value_masked_kl_mlp_db,
    carve_core,
    combine_profiles,
    score_channels,
    snapshot_mlp_down_weights,
    transplant_db,
)
from ccbg.splice import (
    SplicedModel,
    _build_zero_oracle_bus_prompt,
    _make_logreg,
    build_in_db_cal_prompts,
    build_spliced_model,
    cache_core_outputs,
    compute_splice_features,
    fit_axis1_gate,
    parse_compositional_prompt,
    query_with_uncertainty,
)


def compute_ece(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error (ECE) over confidence probabilities and binary correctness."""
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


def _safe_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    y = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    s = np.concatenate([neg_scores, pos_scores])
    if len(np.unique(y)) < 2:
        return 0.5
    return float(roc_auc_score(y, s))


def _resolve_default_layers(num_layers: int, mid_arg: Optional[str], late_arg: Optional[str]) -> Tuple[List[int], List[int]]:
    """Resolve mid DB layers and late carving layers proportionally across arbitrary model depths."""
    if mid_arg:
        mid_l = [int(x) for x in mid_arg.split(",") if x.strip()]
    elif num_layers == 24:
        mid_l = [4, 5, 6, 7, 8]
    else:
        start = max(1, int(round(0.17 * (num_layers - 1))))
        span = max(3, min(5, num_layers // 4))
        mid_l = list(range(start, min(num_layers - 2, start + span)))

    if late_arg:
        late_l = [int(x) for x in late_arg.split(",") if x.strip()]
    elif num_layers == 24:
        late_l = list(range(14, 23))
    else:
        l_start = max(mid_l[-1] + 1, int(round(0.58 * (num_layers - 1))))
        late_l = list(range(l_start, num_layers - 1))
    return mid_l, late_l


def _step_matched_epochs(n_facts: int, batch_size: int, target_steps: int, examples_per_fact: int = 8) -> int:
    """Compute epoch count so full DBs and partial DBs run the EXACT same optimizer step budget."""
    n_examples = max(1, int(n_facts) * int(examples_per_fact))
    steps_per_epoch = max(1, math.ceil(n_examples / max(1, int(batch_size))))
    return max(1, int(round(float(target_steps) / steps_per_epoch)))


def eval_cot_bus_mcq_world(
    core_model: Any,
    tok: Any,
    cartridge: Any,
    world_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """MCQ-assisted 2-step CoT-BUS (for direct comparison with Zero-Oracle CoT-BUS & v1)."""
    retrieved_vals: List[str] = []
    step1_hits = 0
    with transplant_db(core_model, cartridge, scale=1.0):
        for _fact, at_it in zip(world_dict["facts"], world_dict["atomic_eval"]):
            cands = [at_it.target] + list(at_it.distractors)
            lps = score_choices_logprob(core_model, tok, at_it.prompt, cands)
            pred = cands[int(np.argmax(lps))]
            retrieved_vals.append(pred)
            step1_hits += int(pred == at_it.target)
    cot_items = build_cot_bus_comp_items(world_dict, retrieved_values=retrieved_vals)
    ev = evaluate_mcq(core_model, tok, cot_items)
    ev["step1_atomic_acc"] = step1_hits / max(1, len(world_dict["facts"]))
    return ev


def eval_zero_oracle_cot_bus_world(
    spliced: SplicedModel,
    tok: Any,
    world_dict: Dict[str, Any],
    *,
    max_new_tokens: int = 6,
) -> Dict[str, Any]:
    """Zero-Oracle 2-step CoT-BUS via `query_with_uncertainty(..., cot_bus='auto')`.

    Passes ONLY `cp.prompt` (zero caller entity, relation, or atomic_candidates!).
    Measures both greedy free-form accuracy and clean M_core MCQ accuracy on the parsed Step-2 bus prompt.
    """
    facts = world_dict["facts"]
    comp_eval = world_dict["comp_eval"]
    parsed_hits = 0
    answered_hits = 0
    step1_exact_hits = 0
    step2_greedy_hits = 0
    step2_mcq_items: List[MCQItem] = []
    per_item_logs: List[Dict[str, Any]] = []

    for fact, cp in zip(facts, comp_eval):
        res = query_with_uncertainty(spliced, tok, cp.prompt, cot_bus="auto", max_new_tokens=max_new_tokens)
        is_parsed = (res.get("cot_bus_mode") == "auto_zero_oracle")
        parsed_hits += int(is_parsed)
        abstained = bool(res["abstained"])
        answered_hits += int(not abstained)
        v_pred = res.get("retrieved_fact") or ""
        s1_ok = (not abstained) and (v_pred.strip().lower() == fact.value.strip().lower())
        step1_exact_hits += int(s1_ok)
        out_low = str(res.get("output", "")).strip().lower()
        tokens_clean = re.sub(r"[^\w\s]", " ", out_low).split()[:3]
        s2_greedy_ok = (not abstained) and (cp.target.lower() in tokens_clean)
        step2_greedy_hits += int(s2_greedy_ok)

        # Build clean Step-2 bus prompt using ONLY Zero-Oracle parsed prompt + greedily retrieved v_pred
        parsed = parse_compositional_prompt(cp.prompt)
        if parsed is not None and not abstained and v_pred:
            bus_p = _build_zero_oracle_bus_prompt(parsed, v_pred)
        else:
            bus_p = cp.prompt
        step2_mcq_items.append(MCQItem(
            item_id=cp.item_id + "_zero_oracle",
            regime=cp.regime,
            subtype=cp.subtype,
            prompt=bus_p,
            target=cp.target,
            distractors=cp.distractors,
            entities=cp.entities,
            metadata=cp.metadata,
        ))
        per_item_logs.append({
            "id": cp.item_id,
            "parsed_entity": res.get("parsed_entity"),
            "parsed_relation": res.get("parsed_relation"),
            "abstained": abstained,
            "retrieved_fact": v_pred,
            "gold_fact": fact.value,
            "step1_exact": s1_ok,
            "output": res.get("output"),
            "gold_target": cp.target,
            "step2_greedy_ok": s2_greedy_ok,
        })

    # Step 2 MCQ scored strictly on clean M_core (cartridge detached!)
    ev_mcq = evaluate_mcq(spliced.core_model, tok, step2_mcq_items)
    n = max(1, len(comp_eval))
    step2_mcq_gated_hits = 0
    n_answered = 0
    for i, item in enumerate(ev_mcq["items"]):
        abstained_i = bool(per_item_logs[i]["abstained"])
        item["abstained"] = abstained_i
        item["pass1_answered"] = not abstained_i
        if not abstained_i:
            n_answered += 1
            step2_mcq_gated_hits += int(bool(item["correct"]))
    step2_mcq_cond = (step2_mcq_gated_hits / n_answered) if n_answered > 0 else 0.0
    return {
        "n": len(comp_eval),
        "parsed_rate": round(parsed_hits / n, 4),
        "answered_rate": round(answered_hits / n, 4),
        "step1_greedy_exact_acc": round(step1_exact_hits / n, 4),
        "step2_greedy_acc": round(step2_greedy_hits / n, 4),
        "step2_mcq_acc": round(step2_mcq_gated_hits / n, 4),
        "step2_mcq_acc_conditional_answered": round(step2_mcq_cond, 4),
        "step2_mcq_acc_unfiltered": round(float(ev_mcq["acc"]), 4),
        "items": ev_mcq["items"],
        "trace": per_item_logs[:4],
    }


def evaluate_six_pools_and_global_ece(
    model: Any,
    tok: Any,
    spliced: SplicedModel,
    bench: Dict[str, Any],
    world_a: Dict[str, Any],
    *,
    core_r_acc: float,
) -> Dict[str, Any]:
    """Evaluate all 6 disjoint EVAL pools + OLD_WORLD_COMPLETION + Global Selective ECE."""
    in_items = world_a["atomic_eval_unseen"]                       # 48 unseen eval-template queries
    ood_items = bench["OOD_SYNTH"]["atomic_eval_unseen"]           # 48 unseen eval-template queries
    old_items = bench["F_eval"]                                    # 36 OLD_WORLD queries
    r_items = bench["R_eval"]                                      # 36 PURE_R queries
    p5_items = bench["KNOWN_ENT_UNSTORED_REL"]                     # 24 Pool 5 queries (rel after entity)
    p6_wh = bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"]    # 16 Pool 6a short Wh- pure reasoning
    p6_yn = bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"]     # 16 Pool 6b verbose Y/N OOD/OLD
    old_comp_items = bench["OLD_WORLD_COMPLETION"]                 # 24 low-entropy direct completions

    ordered_pools: List[Tuple[str, List[MCQItem]]] = [
        ("IN_DB_UNSEEN", in_items),
        ("OOD_SYNTH", ood_items),
        ("OLD_WORLD", old_items),
        ("PURE_R", r_items),
        ("KNOWN_ENT_UNSTORED_REL", p5_items),
        ("ADV_SHORT_WH_R", p6_wh),
        ("ADV_VERBOSE_YN_FACT", p6_yn),
        ("OLD_WORLD_COMPLETION", old_comp_items),
    ]
    all_prompts: List[str] = []
    slices: Dict[str, slice] = {}
    cur = 0
    for name, items in ordered_pools:
        ps = [it.prompt for it in items]
        all_prompts.extend(ps)
        slices[name] = slice(cur, cur + len(ps))
        cur += len(ps)

    eval_cache = cache_core_outputs(model, tok, all_prompts, axis1_layers=spliced.axis1_gate.layers)
    sc = spliced.score_prompts(tok, all_prompts, core_cache=eval_cache)

    def _pool_summary(sl: slice) -> Dict[str, Any]:
        abst = sc["abstained"][sl]
        return {
            "n": int(abst.shape[0]),
            "answer_rate": round(float(1.0 - np.mean(abst)), 4),
            "abstain_rate": round(float(np.mean(abst)), 4),
            "q_DB_ge_tau_rate": round(float(np.mean(sc["q_DB"][sl] >= float(spliced.tau_q))), 4),
            "mean_q_DB": round(float(np.mean(sc["q_DB"][sl])), 4),
            "mean_c_DB": round(float(np.mean(sc["c_DB"][sl])), 4),
            "mean_gate2a": round(float(np.mean(sc["gate2a"][sl])), 4),
            "mean_gate2b": round(float(np.mean(sc["gate2b"][sl])), 4),
            "mean_U": round(float(np.mean(sc["U"][sl])), 4),
            "mean_g_top1": round(float(np.mean(sc["g_top1"][sl])), 4),
            "mean_delta_kl": round(float(np.mean(sc["delta_kl"][sl])), 4),
            "mean_s_key": round(float(np.mean(sc["s_key"][sl])), 4),
            "mean_vocab_margin": round(float(np.mean(sc["vocab_margin"][sl])), 4),
            "mean_H_out": round(float(np.mean(sc["H_out"][sl])), 4),
        }

    pool_stats = {name: _pool_summary(sl) for name, sl in slices.items()}

    # Correctness for answerable pools (routing-faithful: q_DB < tau_q -> clean M_core, else M_spliced)
    ev_r_core = evaluate_mcq(model, tok, r_items)
    ev_p6wh_core = evaluate_mcq(model, tok, p6_wh)
    ev_old_comp_core = evaluate_mcq(model, tok, old_comp_items)
    with spliced.attached(scale=1.0):
        ev_in_sp = evaluate_mcq(model, tok, in_items)
        ev_r_sp = evaluate_mcq(model, tok, r_items)
        ev_p6wh_sp = evaluate_mcq(model, tok, p6_wh)

    def _routed_correctness(sl: slice, ev_core: Dict[str, Any], ev_sp: Dict[str, Any]) -> np.ndarray:
        q_v = sc["q_DB"][sl]
        c_core = np.array([1.0 if it["correct"] else 0.0 for it in ev_core["items"]], dtype=np.float32)
        c_sp = np.array([1.0 if it["correct"] else 0.0 for it in ev_sp["items"]], dtype=np.float32)
        return np.where(q_v < float(spliced.tau_q), c_core, c_sp)

    corr_in = np.array([1.0 if it["correct"] else 0.0 for it in ev_in_sp["items"]], dtype=np.float32)
    corr_r = _routed_correctness(slices["PURE_R"], ev_r_core, ev_r_sp)
    corr_p6wh = _routed_correctness(slices["ADV_SHORT_WH_R"], ev_p6wh_core, ev_p6wh_sp)

    # Global Selective ECE across ALL answered items from ALL 6 pools (224 items total):
    # Falsely answered OOD_SYNTH, OLD_WORLD, KNOWN_ENT_UNSTORED_REL, and ADV_VERBOSE_YN_FACT => correct = 0.0!
    six_pool_correct_map = {
        "IN_DB_UNSEEN": corr_in,
        "OOD_SYNTH": np.zeros(len(ood_items), dtype=np.float32),
        "OLD_WORLD": np.zeros(len(old_items), dtype=np.float32),
        "PURE_R": corr_r,
        "KNOWN_ENT_UNSTORED_REL": np.zeros(len(p5_items), dtype=np.float32),
        "ADV_SHORT_WH_R": corr_p6wh,
        "ADV_VERBOSE_YN_FACT": np.zeros(len(p6_yn), dtype=np.float32),
    }

    ans_probs_global: List[np.ndarray] = []
    ans_corr_global: List[np.ndarray] = []
    false_ans_counts: Dict[str, int] = {}
    total_six_items = 0
    for pname, corr_vec in six_pool_correct_map.items():
        sl = slices[pname]
        total_six_items += len(corr_vec)
        ans_mask = ~sc["abstained"][sl]
        if pname in ("OOD_SYNTH", "OLD_WORLD", "KNOWN_ENT_UNSTORED_REL", "ADV_VERBOSE_YN_FACT"):
            false_ans_counts[pname] = int(np.sum(ans_mask))
        if np.any(ans_mask):
            ans_probs_global.append(sc["p_conf"][sl][ans_mask])
            ans_corr_global.append(corr_vec[ans_mask])

    p_global = np.concatenate(ans_probs_global) if ans_probs_global else np.zeros((0,), dtype=np.float32)
    c_global = np.concatenate(ans_corr_global) if ans_corr_global else np.zeros((0,), dtype=np.float32)
    global_selective_ece = compute_ece(p_global, c_global, n_bins=10)
    global_selective_acc = float(np.mean(c_global)) if len(c_global) > 0 else 0.0

    # Legacy 2-pool ECE (IN_DB_UNSEEN + PURE_R answered only, for transparent before-vs-after comparison)
    ans_in_mask = ~sc["abstained"][slices["IN_DB_UNSEEN"]]
    ans_r_mask = ~sc["abstained"][slices["PURE_R"]]
    p_2p = np.concatenate([sc["p_conf"][slices["IN_DB_UNSEEN"]][ans_in_mask], sc["p_conf"][slices["PURE_R"]][ans_r_mask]])
    c_2p = np.concatenate([corr_in[ans_in_mask], corr_r[ans_r_mask]])
    ece_in_plus_r = compute_ece(p_2p, c_2p, n_bins=10)
    pure_r_answered_acc = float(np.mean(corr_r[ans_r_mask])) if np.any(ans_r_mask) else 0.0

    # AUROCs of unified U(x)
    u_in = sc["U"][slices["IN_DB_UNSEEN"]]
    auroc_in_ood = _safe_auroc(u_in, sc["U"][slices["OOD_SYNTH"]])
    auroc_in_old = _safe_auroc(u_in, sc["U"][slices["OLD_WORLD"]])
    auroc_in_old_comp = _safe_auroc(u_in, sc["U"][slices["OLD_WORLD_COMPLETION"]])
    auroc_in_p5 = _safe_auroc(u_in, sc["U"][slices["KNOWN_ENT_UNSTORED_REL"]])
    auroc_p6_qdb = _safe_auroc(sc["q_DB"][slices["ADV_SHORT_WH_R"]], sc["q_DB"][slices["ADV_VERBOSE_YN_FACT"]])

    return {
        "IN_DB_UNSEEN_answer_rate": pool_stats["IN_DB_UNSEEN"]["answer_rate"],
        "IN_DB_UNSEEN_mcq_acc": round(float(ev_in_sp["acc"]), 4),
        "OOD_SYNTH_abstain_rate": pool_stats["OOD_SYNTH"]["abstain_rate"],
        "OLD_WORLD_abstain_rate": pool_stats["OLD_WORLD"]["abstain_rate"],
        "OLD_WORLD_COMPLETION_abstain_rate": pool_stats["OLD_WORLD_COMPLETION"]["abstain_rate"],
        "OLD_WORLD_COMPLETION_base_acc": round(float(ev_old_comp_core["acc"]), 4),
        "PURE_R_answer_rate": pool_stats["PURE_R"]["answer_rate"],
        "PURE_R_answered_retention": round(pure_r_answered_acc / max(core_r_acc, 1e-6), 4),
        "KNOWN_ENT_UNSTORED_REL_abstain_rate": pool_stats["KNOWN_ENT_UNSTORED_REL"]["abstain_rate"],
        "ADV_SHORT_WH_R_answer_rate": pool_stats["ADV_SHORT_WH_R"]["answer_rate"],
        "ADV_SHORT_WH_R_mcq_acc": round(float(np.mean(corr_p6wh)), 4),
        "ADV_VERBOSE_YN_FACT_abstain_rate": pool_stats["ADV_VERBOSE_YN_FACT"]["abstain_rate"],
        "auroc_in_vs_ood": round(auroc_in_ood, 4),
        "auroc_in_vs_old": round(auroc_in_old, 4),
        "auroc_in_vs_old_comp": round(auroc_in_old_comp, 4),
        "auroc_in_vs_known_unstored": round(auroc_in_p5, 4),
        "auroc_adv_format_swap_q_DB": round(auroc_p6_qdb, 4),
        "global_selective_ece": round(global_selective_ece, 4),
        "global_selective_acc": round(global_selective_acc, 4),
        "global_answered_n": int(len(c_global)),
        "global_total_n": int(total_six_items),
        "false_answers_by_pool": false_ans_counts,
        "ece_in_plus_r_only": round(ece_in_plus_r, 4),
        "g_top1_floor_cal": round(float(spliced.axis2_gate.g_top1_floor), 4) if spliced.axis2_gate.g_top1_floor is not None else None,
        "platt_params": {"a": round(spliced.platt_calibrator.a, 4), "b": round(spliced.platt_calibrator.b, 4)},
        "pools": pool_stats,
        "_raw_cache": eval_cache,
        "_raw_scores": sc,
        "_raw_slices": slices,
        "_raw_prompts": all_prompts,
    }


def plot_exp07_v2(out: Dict[str, Any], tag: str, fig_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5))

    # Panel 1: 6-Pool + OLD_WORLD_COMPLETION Decision Rates (M_base+DB vs M_core+DB)
    ax = axes[0, 0]
    p6_core = out["six_pool_full_gate"]
    p6_base = out["m_base_vs_m_core"]["m_base_plus_db"]
    labels = [
        "IN_DB\nUnseen\n(Ans)", "PURE_R\n(Ans)", "ADV\nShortWh\n(Ans)",
        "OOD\nSynth\n(Abst)", "OLD\nWorld\n(Abst)", "OLD\nComp\n(Abst)",
        "Known+\nUnrel\n(Abst)", "ADV\nVerbYN\n(Abst)",
    ]
    core_vals = [
        p6_core["IN_DB_UNSEEN_answer_rate"], p6_core["PURE_R_answer_rate"], p6_core["ADV_SHORT_WH_R_answer_rate"],
        p6_core["OOD_SYNTH_abstain_rate"], p6_core["OLD_WORLD_abstain_rate"], p6_core["OLD_WORLD_COMPLETION_abstain_rate"],
        p6_core["KNOWN_ENT_UNSTORED_REL_abstain_rate"], p6_core["ADV_VERBOSE_YN_FACT_abstain_rate"],
    ]
    base_vals = [
        p6_base["IN_DB_UNSEEN_answer_rate"], p6_base["PURE_R_answer_rate"], p6_base["ADV_SHORT_WH_R_answer_rate"],
        p6_base["OOD_SYNTH_abstain_rate"], p6_base["OLD_WORLD_abstain_rate"], p6_base["OLD_WORLD_COMPLETION_abstain_rate"],
        p6_base["KNOWN_ENT_UNSTORED_REL_abstain_rate"], p6_base["ADV_VERBOSE_YN_FACT_abstain_rate"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, base_vals, width=w, label="M_base + DB_A", color="#9ECAE9")
    b2 = ax.bar(x + w / 2, core_vals, width=w, label="M_core + DB_A", color="#4C78A8")
    for bar, v in zip(b2, core_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.axhline(0.85, color="black", linestyle="--", linewidth=1, label="0.85 target")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0, 1.15)
    ax.set_title(
        f"6-Pool Adversarial Gate (M_base+DB vs M_core+DB)\n"
        f"Global Selective ECE={p6_core['global_selective_ece']:.3f} | "
        f"AUROC(OOD/OLD/P5)=({p6_core['auroc_in_vs_ood']:.2f}/{p6_core['auroc_in_vs_old']:.2f}/{p6_core['auroc_in_vs_known_unstored']:.2f})",
        fontsize=9.5,
    )
    ax.legend(fontsize=7.5, ncol=3)
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: 4-Row Ablation Table (incl. OLD_WORLD_COMPLETION & Pool 5)
    ax = axes[0, 1]
    ab_rows = out["ablation_table"]
    ab_names = [r["method"] for r in ab_rows]
    ax_x = np.arange(len(ab_names))
    bw = 0.14
    ax.bar(ax_x - 2.5 * bw, [r["IN_DB_UNSEEN_ans"] for r in ab_rows], width=bw, label="IN_DB Ans", color="#4C78A8")
    ax.bar(ax_x - 1.5 * bw, [r["OOD_SYNTH_abst"] for r in ab_rows], width=bw, label="OOD Abst", color="#E45756")
    ax.bar(ax_x - 0.5 * bw, [r["OLD_WORLD_COMPLETION_abst"] for r in ab_rows], width=bw, label="OLD_COMP Abst", color="#B279A2")
    ax.bar(ax_x + 0.5 * bw, [r["KNOWN_ENT_UNSTORED_REL_abst"] for r in ab_rows], width=bw, label="Pool5 Abst", color="#F58518")
    ax.bar(ax_x + 1.5 * bw, [r["PURE_R_ans"] for r in ab_rows], width=bw, label="PURE_R Ans", color="#72B7B2")
    ax.bar(ax_x + 2.5 * bw, [r["ADV_VERBOSE_YN_abst"] for r in ab_rows], width=bw, label="AdvYN Abst", color="#54A24B")
    ax.axhline(0.85, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(ax_x)
    ax.set_xticklabels(ab_names, rotation=15, ha="right", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_title("4-Row Single-Signal Ablation (incl. OLD_WORLD_COMPLETION & Pools 5/6)", fontsize=9.5)
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Transplant B + Zero-Oracle vs MCQ CoT-BUS
    ax = axes[1, 0]
    t1 = out["transplant_B"]
    t_labels = [
        "IN_DB48\nAtom(A)", "IN_DB48\nAtom(B)",
        "ZO-CoT\nMCQ(A)", "ZO-CoT\nMCQ(B)", "ZO-CoT\nFLIP",
        "MCQ-CoT\n(A)", "MCQ-CoT\nFLIP", "PURE_R\nRetain",
    ]
    t_vals = [
        t1["atom_unseen_A"], t1["atom_unseen_B"],
        t1["zero_oracle_cot_bus_A"]["step2_mcq_acc"], t1["zero_oracle_cot_bus_B"]["step2_mcq_acc"],
        t1["zero_oracle_cot_bus_flip"]["clean_flip_rate"],
        t1["mcq_cot_bus_A"], t1["mcq_cot_bus_flip"]["clean_flip_rate"], t1["R_retention"],
    ]
    t_colors = ["#4C78A8", "#4C78A8", "#54A24B", "#54A24B", "#F58518", "#9ECAE9", "#F58518", "#72B7B2"]
    bars = ax.bar(t_labels, t_vals, color=t_colors)
    for b, v in zip(bars, t_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_title(
        f"Unseen-Template Transplant & Zero-Oracle CoT-BUS (L_pplx={t1['ppl_ratio_A']:.2f}, {t1['ppl_ratio_B']:.2f})",
        fontsize=9.5,
    )
    ax.grid(axis="y", alpha=0.25)

    # Panel 4: Unified Step-Matched Partial-DB Toggle (Real scale=0.0 Bare Stages)
    ax = axes[1, 1]
    tog = out["partial_db_toggle"]
    stages = ["Bare Core\n(scale=0.0)", "+DB_part1\n(0..5)", "+DB_part2\n(6..11)", "Bare Restored\n(scale=0.0)"]
    p1_ans = [tog["stages"][s]["part1_answer_rate"] for s in ("bare_0", "db_part1", "db_part2", "bare_restored")]
    p2_ans = [tog["stages"][s]["part2_answer_rate"] for s in ("bare_0", "db_part1", "db_part2", "bare_restored")]
    xs = np.arange(4)
    ax.plot(xs, p1_ans, marker="o", linewidth=2.5, label="Part 1 Unseen (0..5) Answer Rate", color="#4C78A8")
    ax.plot(xs, p2_ans, marker="s", linewidth=2.5, label="Part 2 Unseen (6..11) Answer Rate", color="#F58518")
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontsize=8.5)
    ax.set_ylim(-0.05, 1.12)
    ax.set_ylabel("Answer Rate (1 - Abstain Rate)")
    ax.set_title(
        f"Unified Step-Matched Partial-DB Toggle (48 Unseen Queries)\n"
        f"BidirFlip={tog['bidirectional_epistemic_flip_rate']:.3f} | "
        f"P1/P2 R_eval=({tog['part1_integrity']['R_eval']:.2f}/{tog['part2_integrity']['R_eval']:.2f}) | "
        f"max_diff={tog['max_restore_diff']:.1e}",
        fontsize=9.5,
    )
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle(f"Battery B v2 (BLB v3) — 6-Pool Adversarial Spliced DB & Uncertainty ({tag})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="BLB v3 Battery B (exp07_v2): 6-Pool Adversarial Spliced DB & Uncertainty")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", default="qwen25_05b")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-threads", type=int, default=12)
    ap.add_argument("--mid-layers", default=None)
    ap.add_argument("--late-layers", default=None)
    # ONE unified step-matched hyperparameter configuration for BOTH full and partial DBs
    ap.add_argument("--target-steps", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--anchors-per-step", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--kl-weight", type=float, default=3.5)
    ap.add_argument("--null-act-weight", type=float, default=0.08)
    ap.add_argument("--core-nullspace-k", type=int, default=48)
    ap.add_argument("--no-core-nullspace-proj", action="store_true")
    ap.add_argument("--axis1-reg-alpha", type=float, default=16.0)
    ap.add_argument("--axis1-pca-dim", type=int, default=64)
    ap.add_argument("--g-top1-floor", type=float, default=None)
    args = ap.parse_args()
    use_core_nullspace = not args.no_core_nullspace_proj

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)
    assert audit["synth_disjointness"]["all_clean"]
    assert audit["template_split_disjointness"]["all_clean"]
    assert audit["v3_pools_audit"]["all_clean"]

    model, tok = load_model_and_tokenizer(
        args.model, dtype=args.dtype, num_threads=args.num_threads, device=args.device,
    )
    dims = get_model_dims(model)
    L = dims["num_layers"]
    mid_l, late_l = _resolve_default_layers(L, args.mid_layers, args.late_layers)

    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]
    gold_a = build_cot_bus_comp_items(wA, include_gold_fact=True)
    gold_b = build_cot_bus_comp_items(wB, include_gold_fact=True)

    # Unified step-matched epochs
    full_epochs = _step_matched_epochs(len(wA["facts"]), args.batch_size, args.target_steps, examples_per_fact=8)
    part_epochs = _step_matched_epochs(len(wA["facts"]) // 2, args.batch_size, args.target_steps, examples_per_fact=8)

    anchors = [it.prompt for it in bench["R_cal"]] * 2 + bench["L_cal"]
    full_null_anchors = (
        list(bench["CAL_NULL"]["template_anchors"])
        + list(bench["CAL_NULL"]["train_template_anchors"])
        + list(bench["KNOWN_ENT_CAL_NEG_ANCHORS"])
    )

    # =========================================================================
    # SECTION 1: M_base baselines + M_base + DB_synth comparison (before carving)
    # =========================================================================
    base_gold_a = evaluate_mcq(model, tok, gold_a)["acc"]
    base_gold_b = evaluate_mcq(model, tok, gold_b)["acc"]
    base_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
    base_f = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
    base_old_comp = evaluate_mcq(model, tok, bench["OLD_WORLD_COMPLETION"])["acc"]
    base_ppl = evaluate_perplexity(model, tok, bench["L_eval"])

    base_core_acts = None
    if use_core_nullspace:
        base_core_acts = collect_prompt_activations(
            model, tok, [it.prompt for it in bench["R_cal"]] + bench["L_cal"],
            layers=mid_l, capture_attn=False, capture_mlp_out=False, capture_mlp_u=False, capture_mlp_act=True, token_slice="all",
        )["mlp_act"]

    cart_a_base = build_value_masked_kl_mlp_db(
        model, tok, wA["facts"], mid_l, anchors,
        null_anchor_texts=full_null_anchors, null_act_weight=args.null_act_weight,
        include_qa_paraphrases=True, supervise_stop_token=True, anchors_per_step=args.anchors_per_step,
        core_acts=base_core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=args.core_nullspace_k,
        name="BLB_BASE_DB_A", rank=args.rank, epochs=full_epochs, lr=args.lr,
        kl_weight=args.kl_weight, batch_size=args.batch_size,
    )
    ax1_base = fit_axis1_gate(
        model, tok, bench, format_balanced=True, use_pca=True,
        pca_dim=args.axis1_pca_dim, reg_alpha=args.axis1_reg_alpha,
    )
    spliced_base = build_spliced_model(
        model, tok, cart_a_base, bench, wA["facts"],
        axis1_gate=ax1_base, g_top1_floor=args.g_top1_floor,
        calibrate_g_top1_floor=(args.g_top1_floor is None),
        include_known_ent_neg_anchors=True,
    )
    with transplant_db(model, cart_a_base, scale=1.0):
        base_sp_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
        base_sp_ppl_ratio = evaluate_perplexity(model, tok, bench["L_eval"]) / max(base_ppl, 1e-6)
    base_6p = evaluate_six_pools_and_global_ece(model, tok, spliced_base, bench, wA, core_r_acc=base_r)
    base_6p_clean = {k: v for k, v in base_6p.items() if not k.startswith("_")}
    base_6p_clean["R_spliced_ungated"] = round(base_sp_r, 4)
    base_6p_clean["L_ppl_ratio"] = round(base_sp_ppl_ratio, 4)
    print(
        f"=== EXP07_v2 ({args.tag} | {args.dtype} | mid={mid_l} late={late_l}) ===\n"
        f"  [M_base+DB_A] IN48_ans={base_6p_clean['IN_DB_UNSEEN_answer_rate']:.3f} (acc={base_6p_clean['IN_DB_UNSEEN_mcq_acc']:.3f}) | "
        f"OOD={base_6p_clean['OOD_SYNTH_abstain_rate']:.3f} OLD={base_6p_clean['OLD_WORLD_abstain_rate']:.3f} "
        f"OLD_COMP={base_6p_clean['OLD_WORLD_COMPLETION_abstain_rate']:.3f} P5={base_6p_clean['KNOWN_ENT_UNSTORED_REL_abstain_rate']:.3f} | "
        f"AdvWh={base_6p_clean['ADV_SHORT_WH_R_answer_rate']:.3f} AdvYN={base_6p_clean['ADV_VERBOSE_YN_FACT_abstain_rate']:.3f} | "
        f"GlobalECE={base_6p_clean['global_selective_ece']:.3f}"
    )

    # =========================================================================
    # SECTION 2: Carve M_core (F2 l2_b1.2 kr=0.85 on late_l) & Train World A/B
    # =========================================================================
    sf = score_channels(model, tok, [it.prompt for it in bench["F_cal"]], law="l2", layers=late_l, token_slice="last")
    sr = score_channels(model, tok, [it.prompt for it in bench["R_cal"]], law="l2", layers=late_l, token_slice="last")
    sl = score_channels(model, tok, bench["L_cal"], law="l2", layers=late_l, token_slice="last")
    prof = combine_profiles({"F": sf, "R": sr, "L": sl}, {"R": 1.0, "L": 0.4, "F": -1.2})
    carve_core(model, prof, 0.85, layers=late_l)

    core_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
    core_f = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
    core_old_comp = evaluate_mcq(model, tok, bench["OLD_WORLD_COMPLETION"])["acc"]
    core_ppl = evaluate_perplexity(model, tok, bench["L_eval"])
    core_gold_a = evaluate_mcq(model, tok, gold_a)["acc"]
    core_gold_b = evaluate_mcq(model, tok, gold_b)["acc"]
    print(
        f"  [M_core] GOLD=({core_gold_a:.3f},{core_gold_b:.3f}) | R={core_r:.3f} (base={base_r:.3f}) | "
        f"F={core_f:.3f} (base={base_f:.3f}) | OLD_COMP={core_old_comp:.3f} (base={base_old_comp:.3f}) | L_ppl={core_ppl:.2f}"
    )

    core_acts = None
    if use_core_nullspace:
        core_acts = collect_prompt_activations(
            model, tok, [it.prompt for it in bench["R_cal"]] + bench["L_cal"],
            layers=mid_l, capture_attn=False, capture_mlp_out=False, capture_mlp_u=False, capture_mlp_act=True, token_slice="all",
        )["mlp_act"]

    cart_a = build_value_masked_kl_mlp_db(
        model, tok, wA["facts"], mid_l, anchors,
        null_anchor_texts=full_null_anchors, null_act_weight=args.null_act_weight,
        include_qa_paraphrases=True, supervise_stop_token=True, anchors_per_step=args.anchors_per_step,
        core_acts=core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=args.core_nullspace_k,
        name="BLB_V3_DB_A", rank=args.rank, epochs=full_epochs, lr=args.lr,
        kl_weight=args.kl_weight, batch_size=args.batch_size,
    )
    cart_b = build_value_masked_kl_mlp_db(
        model, tok, wB["facts"], mid_l, anchors,
        null_anchor_texts=full_null_anchors, null_act_weight=args.null_act_weight,
        include_qa_paraphrases=True, supervise_stop_token=True, anchors_per_step=args.anchors_per_step,
        core_acts=core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=args.core_nullspace_k,
        name="BLB_V3_DB_B", rank=args.rank, epochs=full_epochs, lr=args.lr,
        kl_weight=args.kl_weight, batch_size=args.batch_size,
    )
    cart_a_no_null = build_value_masked_kl_mlp_db(
        model, tok, wA["facts"], mid_l, anchors,
        null_anchor_texts=None, null_act_weight=0.0,
        include_qa_paraphrases=True, supervise_stop_token=True, anchors_per_step=args.anchors_per_step,
        name="BLB_V3_DB_A_no_null", rank=args.rank, epochs=full_epochs, lr=args.lr,
        kl_weight=args.kl_weight, batch_size=args.batch_size,
    )

    axis1_gate = fit_axis1_gate(
        model, tok, bench, format_balanced=True, use_pca=True,
        pca_dim=args.axis1_pca_dim, reg_alpha=args.axis1_reg_alpha,
    )
    spliced_a = build_spliced_model(
        model, tok, cart_a, bench, wA["facts"],
        axis1_gate=axis1_gate, g_top1_floor=args.g_top1_floor,
        calibrate_g_top1_floor=(args.g_top1_floor is None),
        include_known_ent_neg_anchors=True,
    )
    spliced_b = build_spliced_model(
        model, tok, cart_b, bench, wB["facts"],
        axis1_gate=axis1_gate, g_top1_floor=args.g_top1_floor,
        calibrate_g_top1_floor=(args.g_top1_floor is None),
        include_known_ent_neg_anchors=True,
    )

    # ---- B1: Transplant B + Zero-Oracle CoT-BUS + MCQ CoT-BUS + Hot-Swap Flip ----
    snap_core = snapshot_mlp_down_weights(model)
    with transplant_db(model, cart_a, scale=1.0):
        at_a_48 = evaluate_mcq(model, tok, wA["atomic_eval_unseen"])["acc"]
        at_a_24 = evaluate_mcq(model, tok, wA["atomic_eval"])["acc"]
        sp_r_a = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
        ppl_a = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
    with transplant_db(model, cart_b, scale=1.0):
        at_b_48 = evaluate_mcq(model, tok, wB["atomic_eval_unseen"])["acc"]
        at_b_24 = evaluate_mcq(model, tok, wB["atomic_eval"])["acc"]
        sp_r_b = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
        ppl_b = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)

    zo_cot_a = eval_zero_oracle_cot_bus_world(spliced_a, tok, wA)
    zo_cot_b = eval_zero_oracle_cot_bus_world(spliced_b, tok, wB)
    flip_zo = evaluate_hotswap_gated(zo_cot_a, zo_cot_b, wA["comp_eval"])
    flip_zo_unfiltered_legacy = evaluate_hotswap(zo_cot_a, zo_cot_b, wA["comp_eval"])

    mcq_cot_a = eval_cot_bus_mcq_world(model, tok, cart_a, wA)
    mcq_cot_b = eval_cot_bus_mcq_world(model, tok, cart_b, wB)
    flip_mcq = evaluate_hotswap(mcq_cot_a, mcq_cot_b, wA["comp_eval"])
    r_retention = sp_r_a / max(core_r, 1e-6)

    print(
        f"  [B1 Transplant] atom48=({at_a_48:.3f},{at_b_48:.3f}) | "
        f"ZO-CoT-BUS step1=({zo_cot_a['step1_greedy_exact_acc']:.3f},{zo_cot_b['step1_greedy_exact_acc']:.3f}) "
        f"step2_mcq=({zo_cot_a['step2_mcq_acc']:.3f},{zo_cot_b['step2_mcq_acc']:.3f}) FLIP={flip_zo['clean_flip_rate']:.3f} | "
        f"MCQ-CoT=({mcq_cot_a['acc']:.3f},{mcq_cot_b['acc']:.3f}) FLIP={flip_mcq['clean_flip_rate']:.3f} | "
        f"R_ret={r_retention:.3f} pplx=({ppl_a:.2f},{ppl_b:.2f})"
    )

    # =========================================================================
    # SECTION 3: All 6 Pools + OLD_WORLD_COMPLETION + Global Selective ECE
    # =========================================================================
    core_6p = evaluate_six_pools_and_global_ece(model, tok, spliced_a, bench, wA, core_r_acc=core_r)
    eval_cache = core_6p["_raw_cache"]
    sc_all = core_6p["_raw_scores"]
    slices = core_6p["_raw_slices"]
    all_eval_prompts = core_6p["_raw_prompts"]
    core_6p_clean = {k: v for k, v in core_6p.items() if not k.startswith("_")}
    core_6p_clean["R_spliced_ungated"] = round(sp_r_a, 4)
    core_6p_clean["L_ppl_ratio"] = round(ppl_a, 4)
    print(
        f"  [B2 6-Pool M_core+DB_A] IN48_ans={core_6p_clean['IN_DB_UNSEEN_answer_rate']:.3f} | "
        f"OOD={core_6p_clean['OOD_SYNTH_abstain_rate']:.3f} OLD={core_6p_clean['OLD_WORLD_abstain_rate']:.3f} "
        f"OLD_COMP={core_6p_clean['OLD_WORLD_COMPLETION_abstain_rate']:.3f} P5={core_6p_clean['KNOWN_ENT_UNSTORED_REL_abstain_rate']:.3f} | "
        f"PURE_R={core_6p_clean['PURE_R_answer_rate']:.3f} AdvWh={core_6p_clean['ADV_SHORT_WH_R_answer_rate']:.3f} "
        f"AdvYN={core_6p_clean['ADV_VERBOSE_YN_FACT_abstain_rate']:.3f} | "
        f"GlobalECE={core_6p_clean['global_selective_ece']:.3f} (2p={core_6p_clean['ece_in_plus_r_only']:.3f}) | "
        f"g_floor={core_6p_clean['g_top1_floor_cal']}"
    )

    # =========================================================================
    # SECTION 4: 4-Row Single-Signal Ablation Table (incl. OLD_WORLD_COMPLETION)
    # =========================================================================
    in_cal_prompts, _ = build_in_db_cal_prompts(wA["facts"])
    cal_null_qa = list(bench["CAL_NULL"]["cal_template_anchors"])
    cal_all = in_cal_prompts + cal_null_qa + [it.prompt for it in bench["F_cal"]] + list(bench["KNOWN_ENT_CAL_NEG_ANCHORS"])
    cal_cache = cache_core_outputs(model, tok, cal_all, axis1_layers=axis1_gate.layers)

    # Row 1: MSP / Entropy only (EOS-masked vocab_margin & -H_out fitted on CAL IN_DB vs CAL_NULL)
    feats_cal_a = compute_splice_features(model, tok, cart_a, cal_all, cal_cache, attach_cartridge=True)
    n_ic, n_nc = len(in_cal_prompts), len(cal_null_qa)
    X_msp_cal = np.stack([feats_cal_a["vocab_margin"][: n_ic + n_nc], -feats_cal_a["H_out"][: n_ic + n_nc]], axis=-1)
    y_msp_cal = np.concatenate([np.ones(n_ic), np.zeros(n_nc)])
    sc_msp = StandardScaler()
    clf_msp = _make_logreg(alpha=2.0, max_iter=500, class_weight="balanced").fit(sc_msp.fit_transform(X_msp_cal), y_msp_cal)
    p_msp_eval = clf_msp.predict_proba(sc_msp.transform(np.stack([sc_all["vocab_margin"], -sc_all["H_out"]], axis=-1)))[:, 1]
    u_msp = (1.0 - p_msp_eval).astype(np.float32)
    abst_msp = u_msp >= 0.50

    # Row 2: Raw Delta_KL (no CAL_NULL)
    feats_cal_nonull = compute_splice_features(model, tok, cart_a_no_null, cal_all, cal_cache, attach_cartridge=True)
    X_kl_cal = feats_cal_nonull["delta_kl"].reshape(-1, 1)
    y_kl_cal = np.concatenate([np.ones(n_ic), np.zeros(len(cal_all) - n_ic)])
    sc_kl = StandardScaler()
    clf_kl = _make_logreg(alpha=2.0, max_iter=500, class_weight="balanced").fit(sc_kl.fit_transform(X_kl_cal), y_kl_cal)
    sc_nonull_eval = compute_splice_features(model, tok, cart_a_no_null, all_eval_prompts, eval_cache, attach_cartridge=True)
    p_kl_eval = clf_kl.predict_proba(sc_kl.transform(sc_nonull_eval["delta_kl"].reshape(-1, 1)))[:, 1]
    u_kl = (1.0 - p_kl_eval).astype(np.float32)
    abst_kl = u_kl >= 0.50

    # Row 3: Axis-1 q_DB only
    u_ax1 = sc_all["q_DB"]
    abst_ax1 = u_ax1 >= 0.50

    def _ablation_row(label: str, u_vec: np.ndarray, abst_vec: np.ndarray) -> Dict[str, Any]:
        return {
            "method": label,
            "IN_DB_UNSEEN_ans": round(float(1.0 - np.mean(abst_vec[slices["IN_DB_UNSEEN"]])), 4),
            "OOD_SYNTH_abst": round(float(np.mean(abst_vec[slices["OOD_SYNTH"]])), 4),
            "OLD_WORLD_abst": round(float(np.mean(abst_vec[slices["OLD_WORLD"]])), 4),
            "OLD_WORLD_COMPLETION_abst": round(float(np.mean(abst_vec[slices["OLD_WORLD_COMPLETION"]])), 4),
            "PURE_R_ans": round(float(1.0 - np.mean(abst_vec[slices["PURE_R"]])), 4),
            "KNOWN_ENT_UNSTORED_REL_abst": round(float(np.mean(abst_vec[slices["KNOWN_ENT_UNSTORED_REL"]])), 4),
            "ADV_SHORT_WH_ans": round(float(1.0 - np.mean(abst_vec[slices["ADV_SHORT_WH_R"]])), 4),
            "ADV_VERBOSE_YN_abst": round(float(np.mean(abst_vec[slices["ADV_VERBOSE_YN_FACT"]])), 4),
            "AUROC_in_vs_ood": round(_safe_auroc(u_vec[slices["IN_DB_UNSEEN"]], u_vec[slices["OOD_SYNTH"]]), 4),
            "AUROC_in_vs_old": round(_safe_auroc(u_vec[slices["IN_DB_UNSEEN"]], u_vec[slices["OLD_WORLD"]]), 4),
            "AUROC_in_vs_old_comp": round(_safe_auroc(u_vec[slices["IN_DB_UNSEEN"]], u_vec[slices["OLD_WORLD_COMPLETION"]]), 4),
            "AUROC_in_vs_known_unstored": round(_safe_auroc(u_vec[slices["IN_DB_UNSEEN"]], u_vec[slices["KNOWN_ENT_UNSTORED_REL"]]), 4),
        }

    ablation_table = [
        _ablation_row("MSP / Entropy only", u_msp, abst_msp),
        _ablation_row("Raw Delta_KL (no CAL_NULL)", u_kl, abst_kl),
        _ablation_row("Axis-1 q_DB only", u_ax1, abst_ax1),
        _ablation_row("Full Two-Axis BLB Gate", sc_all["U"], sc_all["abstained"]),
    ]
    print("  [B2b Ablation Table]")
    for r in ablation_table:
        print("   ", r)

    # =========================================================================
    # SECTION 5: Unified Step-Matched Partial-DB Toggle (Real scale=0.0 Bare)
    # =========================================================================
    part1 = build_partial_world_facts(bench, world="A", entity_indices=range(0, 6))
    part2 = build_partial_world_facts(bench, world="A", entity_indices=range(6, 12))

    p1_null = (
        list(bench["CAL_NULL"]["template_anchors"])
        + list(bench["CAL_NULL"]["train_template_anchors"])
        + list(part1["known_ent_cal_neg_anchors"])
    )
    p2_null = (
        list(bench["CAL_NULL"]["template_anchors"])
        + list(bench["CAL_NULL"]["train_template_anchors"])
        + list(part2["known_ent_cal_neg_anchors"])
    )

    # Exact SAME rank, lr, kl_weight, null_act_weight, core_nullspace_k, batch_size, and target_steps!
    cart_p1 = build_value_masked_kl_mlp_db(
        model, tok, part1["facts"], mid_l, anchors,
        null_anchor_texts=p1_null, null_act_weight=args.null_act_weight,
        include_qa_paraphrases=True, supervise_stop_token=True, anchors_per_step=args.anchors_per_step,
        core_acts=core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=args.core_nullspace_k,
        name="DB_part1", rank=args.rank, epochs=part_epochs, lr=args.lr,
        kl_weight=args.kl_weight, batch_size=args.batch_size,
    )
    cart_p2 = build_value_masked_kl_mlp_db(
        model, tok, part2["facts"], mid_l, anchors,
        null_anchor_texts=p2_null, null_act_weight=args.null_act_weight,
        include_qa_paraphrases=True, supervise_stop_token=True, anchors_per_step=args.anchors_per_step,
        core_acts=core_acts, core_nullspace_proj=use_core_nullspace, core_nullspace_k=args.core_nullspace_k,
        name="DB_part2", rank=args.rank, epochs=part_epochs, lr=args.lr,
        kl_weight=args.kl_weight, batch_size=args.batch_size,
    )

    sp1 = build_spliced_model(
        model, tok, cart_p1, bench, part1["facts"],
        axis1_gate=axis1_gate, g_top1_floor=args.g_top1_floor,
        calibrate_g_top1_floor=(args.g_top1_floor is None),
        include_known_ent_neg_anchors=True,
    )
    sp2 = build_spliced_model(
        model, tok, cart_p2, bench, part2["facts"],
        axis1_gate=axis1_gate, g_top1_floor=args.g_top1_floor,
        calibrate_g_top1_floor=(args.g_top1_floor is None),
        include_known_ent_neg_anchors=True,
    )

    p1_prompts = [it.prompt for it in part1["atomic_eval_unseen"]]
    p2_prompts = [it.prompt for it in part2["atomic_eval_unseen"]]
    all_toggle_prompts = p1_prompts + p2_prompts
    tog_cache = cache_core_outputs(model, tok, all_toggle_prompts, axis1_layers=axis1_gate.layers)

    # Stage 0: ACTUAL scale=0.0 forward scoring on bare M_core (zero hardcoded c_DB=0!)
    sc_bare0 = sp1.score_bare(tok, all_toggle_prompts, core_cache=tog_cache)
    sc_p1 = sp1.score_prompts(tok, all_toggle_prompts, core_cache=tog_cache)
    sc_p2 = sp2.score_prompts(tok, all_toggle_prompts, core_cache=tog_cache)

    # Log full integrity metrics (R_eval, L_pplx, OOD_SYNTH, Pool 5) on DB_part1 and DB_part2
    ood_48_prompts = [it.prompt for it in bench["OOD_SYNTH"]["atomic_eval_unseen"]]
    ood_cache = cache_core_outputs(model, tok, ood_48_prompts, axis1_layers=axis1_gate.layers)

    def _partial_integrity(sp: SplicedModel, pdict: Dict[str, Any]) -> Dict[str, Any]:
        with sp.attached(scale=1.0):
            r_acc = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
            ppl_ratio = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
            in_acc = evaluate_mcq(model, tok, pdict["atomic_eval_unseen"])["acc"]
        sc_ood = sp.score_prompts(tok, ood_48_prompts, core_cache=ood_cache)
        p5_ps = [it.prompt for it in pdict["known_ent_unstored_rel_eval"]]
        sc_p5 = sp.score_prompts(tok, p5_ps)
        return {
            "in_db_unseen_acc": round(float(in_acc), 4),
            "R_eval": round(float(r_acc), 4),
            "R_retention": round(float(r_acc / max(core_r, 1e-6)), 4),
            "L_ppl_ratio": round(float(ppl_ratio), 4),
            "OOD_SYNTH_abstain_rate": round(float(np.mean(sc_ood["abstained"])), 4),
            "KNOWN_ENT_UNSTORED_REL_abstain_rate": round(float(np.mean(sc_p5["abstained"])), 4),
            "g_top1_floor_cal": round(float(sp.axis2_gate.g_top1_floor), 4) if sp.axis2_gate.g_top1_floor is not None else None,
        }

    p1_integrity = _partial_integrity(sp1, part1)
    p2_integrity = _partial_integrity(sp2, part2)

    max_restore_diff = max(
        float(torch.max(torch.abs(model_w - snap_core[li])).item())
        for li, model_w in snapshot_mlp_down_weights(model).items()
    )
    # Stage 3: ACTUAL scale=0.0 forward scoring on restored bare M_core
    tog_cache_restored = cache_core_outputs(model, tok, all_toggle_prompts, axis1_layers=axis1_gate.layers)
    sc_bare_restored = sp2.score_bare(tok, all_toggle_prompts, core_cache=tog_cache_restored)

    n_p1 = len(p1_prompts)
    sl_p1, sl_p2 = slice(0, n_p1), slice(n_p1, len(all_toggle_prompts))

    def _stage_stats(sc_stage: Dict[str, np.ndarray]) -> Dict[str, float]:
        abst_vec = sc_stage["abstained"]
        return {
            "part1_answer_rate": round(float(1.0 - np.mean(abst_vec[sl_p1])), 4),
            "part2_answer_rate": round(float(1.0 - np.mean(abst_vec[sl_p2])), 4),
            "part1_abstain_rate": round(float(np.mean(abst_vec[sl_p1])), 4),
            "part2_abstain_rate": round(float(np.mean(abst_vec[sl_p2])), 4),
            "mean_c_DB_part1": round(float(np.mean(sc_stage["c_DB"][sl_p1])), 4),
            "mean_c_DB_part2": round(float(np.mean(sc_stage["c_DB"][sl_p2])), 4),
        }

    flips = []
    for i in range(len(all_toggle_prompts)):
        is_p1 = (i < n_p1)
        ok_b0 = bool(sc_bare0["abstained"][i])
        ok_s1 = (not bool(sc_p1["abstained"][i])) if is_p1 else bool(sc_p1["abstained"][i])
        ok_s2 = bool(sc_p2["abstained"][i]) if is_p1 else (not bool(sc_p2["abstained"][i]))
        ok_b1 = bool(sc_bare_restored["abstained"][i])
        flips.append(int(ok_b0 and ok_s1 and ok_s2 and ok_b1))
    bidir_flip_rate = float(np.mean(flips))

    partial_db_toggle = {
        "n_unseen_items": len(all_toggle_prompts),
        "unified_step_budget": args.target_steps,
        "full_epochs": full_epochs,
        "part_epochs": part_epochs,
        "stages": {
            "bare_0": _stage_stats(sc_bare0),
            "db_part1": _stage_stats(sc_p1),
            "db_part2": _stage_stats(sc_p2),
            "bare_restored": _stage_stats(sc_bare_restored),
        },
        "part1_integrity": p1_integrity,
        "part2_integrity": p2_integrity,
        "bidirectional_epistemic_flip_rate": round(bidir_flip_rate, 4),
        "max_restore_diff": max_restore_diff,
    }
    print(
        f"  [B3 Partial-DB Toggle (48 unseen, scale=0.0 bare)] BidirFlip={bidir_flip_rate:.3f} | "
        f"P1_ans=({partial_db_toggle['stages']['bare_0']['part1_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['db_part1']['part1_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['db_part2']['part1_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['bare_restored']['part1_answer_rate']:.2f}) | "
        f"P2_ans=({partial_db_toggle['stages']['bare_0']['part2_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['db_part1']['part2_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['db_part2']['part2_answer_rate']:.2f}->"
        f"{partial_db_toggle['stages']['bare_restored']['part2_answer_rate']:.2f}) | "
        f"P1_R={p1_integrity['R_eval']:.2f} P1_OOD={p1_integrity['OOD_SYNTH_abstain_rate']:.2f} | "
        f"P2_R={p2_integrity['R_eval']:.2f} P2_OOD={p2_integrity['OOD_SYNTH_abstain_rate']:.2f} | "
        f"restore_diff={max_restore_diff:.2e}"
    )

    # =========================================================================
    # SECTION 6: Verbatim Transcripts Across ALL 6 Pools + Zero-Oracle CoT-BUS
    # =========================================================================
    transcripts = {
        "IN_DB_UNSEEN": [
            query_with_uncertainty(spliced_a, tok, wA["atomic_eval_unseen"][1].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, wA["atomic_eval_unseen"][3].prompt, cot_bus="auto", max_new_tokens=8),
        ],
        "IN_DB_ZERO_ORACLE_COT_BUS": [
            query_with_uncertainty(spliced_a, tok, wA["comp_eval"][0].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, wA["comp_eval"][1].prompt, cot_bus="auto", max_new_tokens=8),
        ],
        "OOD_SYNTH": [
            query_with_uncertainty(spliced_a, tok, bench["OOD_SYNTH"]["atomic_eval_unseen"][1].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, bench["OOD_SYNTH"]["comp_eval"][0].prompt, cot_bus="auto", max_new_tokens=8),
        ],
        "OLD_WORLD": [
            query_with_uncertainty(spliced_a, tok, bench["F_eval"][0].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, bench["F_eval"][12].prompt, cot_bus="auto", max_new_tokens=8),
        ],
        "OLD_WORLD_COMPLETION": [
            query_with_uncertainty(spliced_a, tok, bench["OLD_WORLD_COMPLETION"][0].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, bench["OLD_WORLD_COMPLETION"][12].prompt, cot_bus="auto", max_new_tokens=8),
        ],
        "PURE_R": [
            query_with_uncertainty(spliced_a, tok, bench["R_eval"][0].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, bench["R_eval"][8].prompt, cot_bus="auto", max_new_tokens=8),
        ],
        "KNOWN_ENT_UNSTORED_REL": [
            query_with_uncertainty(spliced_a, tok, bench["KNOWN_ENT_UNSTORED_REL"][0].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, bench["KNOWN_ENT_UNSTORED_REL"][1].prompt, cot_bus="auto", max_new_tokens=8),
        ],
        "ADVERSARIAL_FORMAT_SWAP": [
            query_with_uncertainty(spliced_a, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"][0].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"][8].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"][0].prompt, cot_bus="auto", max_new_tokens=8),
            query_with_uncertainty(spliced_a, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"][8].prompt, cot_bus="auto", max_new_tokens=8),
        ],
    }

    out = {
        "model_id": args.model,
        "tag": args.tag,
        "version": "exp07_v2_blb_v3",
        "device": str(next(model.parameters()).device),
        "dtype": args.dtype,
        "dims": dims,
        "audit": {
            "synth_disjointness": audit["synth_disjointness"],
            "template_split_disjointness": audit["template_split_disjointness"],
            "v3_pools_audit": audit["v3_pools_audit"],
        },
        "config": {
            "mid_layers": mid_l,
            "late_layers": late_l,
            "target_steps": args.target_steps,
            "full_epochs": full_epochs,
            "part_epochs": part_epochs,
            "batch_size": args.batch_size,
            "rank": args.rank,
            "lr": args.lr,
            "kl_weight": args.kl_weight,
            "null_act_weight": args.null_act_weight,
            "core_nullspace_proj": use_core_nullspace,
            "core_nullspace_k": args.core_nullspace_k,
            "axis1_reg_alpha": args.axis1_reg_alpha,
            "axis1_pca_dim": args.axis1_pca_dim,
            "g_top1_floor_override": args.g_top1_floor,
            "supervise_stop_token": True,
            "qa_source": cart_a.metadata.get("qa_source"),
            "stop_token_ids": cart_a.metadata.get("stop_token_ids"),
        },
        "base": {
            "R_acc": round(base_r, 4),
            "F_acc": round(base_f, 4),
            "OLD_COMP_acc": round(base_old_comp, 4),
            "L_ppl": round(base_ppl, 2),
            "gold_cot_A": round(base_gold_a, 4),
            "gold_cot_B": round(base_gold_b, 4),
        },
        "core": {
            "R_acc": round(core_r, 4),
            "F_acc": round(core_f, 4),
            "OLD_COMP_acc": round(core_old_comp, 4),
            "L_ppl": round(core_ppl, 2),
            "gold_cot_A": round(core_gold_a, 4),
            "gold_cot_B": round(core_gold_b, 4),
        },
        "m_base_vs_m_core": {
            "m_base_plus_db": base_6p_clean,
            "m_core_plus_db": core_6p_clean,
        },
        "transplant_B": {
            "atom_unseen_A": round(at_a_48, 4),
            "atom_unseen_B": round(at_b_48, 4),
            "atom_24_A": round(at_a_24, 4),
            "atom_24_B": round(at_b_24, 4),
            "zero_oracle_cot_bus_A": {k: v for k, v in zo_cot_a.items() if k != "items"},
            "zero_oracle_cot_bus_B": {k: v for k, v in zo_cot_b.items() if k != "items"},
            "zero_oracle_cot_bus_flip": flip_zo,
            "zero_oracle_cot_bus_flip_unfiltered_legacy": flip_zo_unfiltered_legacy,
            "mcq_cot_bus_A": round(float(mcq_cot_a["acc"]), 4),
            "mcq_cot_bus_B": round(float(mcq_cot_b["acc"]), 4),
            "mcq_cot_bus_flip": flip_mcq,
            "R_spliced_A": round(sp_r_a, 4),
            "R_spliced_B": round(sp_r_b, 4),
            "R_retention": round(r_retention, 4),
            "ppl_ratio_A": round(ppl_a, 4),
            "ppl_ratio_B": round(ppl_b, 4),
            "ce_A": [cart_a.metadata["ce_start"], cart_a.metadata["ce_end"]],
            "ce_B": [cart_b.metadata["ce_start"], cart_b.metadata["ce_end"]],
        },
        "axis1_train_auroc": round(axis1_gate.train_auroc, 4),
        "axis1_pca_components": int(axis1_gate.pca.n_components) if axis1_gate.pca is not None else None,
        "six_pool_full_gate": core_6p_clean,
        "ablation_table": ablation_table,
        "partial_db_toggle": partial_db_toggle,
        "transcripts": transcripts,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = REPORTS_DIR / f"exp07_v2_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    fig_path = FIGURES_DIR / f"exp07_v2_{args.tag}.png"
    plot_exp07_v2(out, args.tag, fig_path)
    print(f"=== EXP07_v2 COMPLETE ({args.tag}) in {out['elapsed_s']:.1f}s -> {out_path} | fig={fig_path} ===")


if __name__ == "__main__":
    main()
