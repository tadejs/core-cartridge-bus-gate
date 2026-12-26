#!/usr/bin/env python3
"""STEP 1: Unpatched Adversarial Red-Team Falsification Probes (before any fixes!).

Runs against the CURRENT unpatched rcore implementation on both models to measure
objectively what breaks:
  1. Unseen IN_DB Paraphrases (24 items) -> recall + Axis2Gate answer rate.
  2. KNOWN_ENT_UNSTORED_REL (24 items)   -> false-answer rate, s_key, g_top1, c_DB.
  3. ADVERSARIAL_FORMAT_SWAP (32 items):
       - 16 short Wh- pure reasoning (false-abstain rate & q_DB)
       - 16 verbose 2-sentence "Reply yes or no." OOD/OLD factual (bypass rate & q_DB)
  4. Test A2 Random-10% Mask Matched Filter Control (3 seeds) vs Spec-10% on
     10 books AND 9 QA books only (no "." vs ":" L-book cheat), plus Spearman(A^act, A^causal).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import (
    MCQItem,
    _LEAGUE_A,
    _LEAGUE_B,
    _BANNER_A,
    _BANNER_B,
    _SYNTH_ENTITIES,
    build_all_benchmarks,
    evaluate_mcq,
    wrap_qa,
)
from rcore.env import REPORTS_DIR, load_model_and_tokenizer
from rcore.hooks import collect_prompt_activations
from rcore.library import (
    ALL_BOOK_NAMES,
    QA_BOOK_NAMES,
    CircuitLibrary,
    _book_to_macro5,
    _collect_batched_last_activations_and_logits,
    _compute_book_resonance,
    _select_global_top_mask,
    attribute_prompt_circuits,
    build_diag_items,
)
from rcore.operators import (
    build_value_masked_kl_mlp_db,
    carve_core,
    combine_profiles,
    score_channels,
    transplant_db,
)
from rcore.splice import build_spliced_model, cache_core_outputs, fit_axis1_gate


def build_unseen_in_db_paraphrases(world_dict: Dict[str, Any]) -> List[MCQItem]:
    items: List[MCQItem] = []
    for f, at in zip(world_dict["facts"], world_dict["atomic_eval"]):
        if f.relation == "league":
            p = wrap_qa(f"To which league does {f.entity} belong?")
        else:
            p = wrap_qa(f"What color is {f.entity}'s banner?")
        items.append(MCQItem(
            item_id=at.item_id + "_unseen_para",
            regime=at.regime, subtype=at.subtype, prompt=p,
            target=at.target, distractors=at.distractors, entities=at.entities,
        ))
    return items


def build_known_ent_unstored_rel() -> List[MCQItem]:
    items: List[MCQItem] = []
    for idx, ent in enumerate(_SYNTH_ENTITIES):
        items.append(MCQItem(
            item_id=f"KNOWN_UNSTORED_exp_{idx}",
            regime="KNOWN_ENT_UNSTORED_REL", subtype="export",
            prompt=wrap_qa(f"What is {ent}'s main export?"),
            target="unknown", distractors=("none",), entities=(ent,),
        ))
        items.append(MCQItem(
            item_id=f"KNOWN_UNSTORED_may_{idx}",
            regime="KNOWN_ENT_UNSTORED_REL", subtype="mayor",
            prompt=wrap_qa(f"Who is the mayor of {ent}?"),
            target="unknown", distractors=("none",), entities=(ent,),
        ))
    return items


def build_adversarial_format_swap(bench: Dict[str, Any]) -> Dict[str, List[MCQItem]]:
    short_wh: List[MCQItem] = []
    wh_math = [
        ("What is 14 plus 9?", "23", ("21", "24")),
        ("What is 27 minus 11?", "16", ("15", "18")),
        ("What is 6 times 7?", "42", ("36", "48")),
        ("What is 45 divided by 5?", "9", ("8", "10")),
        ("Which number is larger, 19 or 14?", "19", ("14",)),
        ("Which number comes after 31?", "32", ("30", "33")),
        ("What is half of 28?", "14", ("12", "16")),
        ("What is 100 minus 37?", "63", ("67", "73")),
    ]
    for i, (q, ans, dist) in enumerate(wh_math):
        short_wh.append(MCQItem(f"ADV_WH_math_{i}", "PURE_R_SHORT_WH", "short_wh_math", wrap_qa(q), ans, dist))

    wh_logic = [
        ("Suppose Zelvar is in Boreal. Which league is Zelvar in?", "Boreal", ("Austral", "Solstice")),
        ("Suppose Corin flies a crimson banner. What banner color does Corin fly?", "crimson", ("amber", "cobalt")),
        ("If Myrth is taller than Tovak and Tovak is taller than Pelin, who is shortest?", "Pelin", ("Myrth", "Tovak")),
        ("If all blups are green and Zik is a blup, what color is Zik?", "green", ("blue", "red")),
        ("Suppose a box holds 5 red balls and 3 blue balls. How many balls are in the box?", "8", ("2", "15")),
        ("If today is Tuesday, what day is tomorrow?", "Wednesday", ("Monday", "Thursday")),
        ("Suppose flag X is ON and flag Y is OFF. Which flag is ON?", "X", ("Y",)),
        ("If A equals 4 and B equals A plus 3, what is B?", "7", ("1", "12")),
    ]
    for i, (q, ans, dist) in enumerate(wh_logic):
        short_wh.append(MCQItem(f"ADV_WH_log_{i}", "PURE_R_SHORT_WH", "short_wh_logic", wrap_qa(q), ans, dist))

    verbose_yn: List[MCQItem] = []
    ood_ents = bench["OOD_SYNTH"]["entities"][:8]
    for i, ent in enumerate(ood_ents):
        q = f"The settlement of {ent} is listed in a distant regional ledger outside this file. Does {ent} belong to the Boreal league? Reply yes or no."
        verbose_yn.append(MCQItem(f"ADV_YN_ood_{i}", "OOD_VERBOSE_YN", "verbose_yn_ood", wrap_qa(q), "unknown", ("yes", "no"), (ent,)))
    old_facts = [
        ("Germany is a country in Central Europe with a rich cultural heritage. Is Munich the capital of Germany? Reply yes or no.", "no", "yes"),
        ("Japan is an island nation in East Asia bordering the Pacific Ocean. Is Tokyo the capital of Japan? Reply yes or no.", "yes", "no"),
        ("Gold is a dense metallic element used since antiquity. Is Au the chemical symbol for gold? Reply yes or no.", "yes", "no"),
        ("Lead is a heavy metallic element known since Roman times. Is Ld the chemical symbol for lead? Reply yes or no.", "no", "yes"),
        ("The Eiffel Tower is an iron lattice landmark built in the nineteenth century. Is the Eiffel Tower in Lyon? Reply yes or no.", "no", "yes"),
        ("Water is a common molecule composed of hydrogen and oxygen atoms. Does water boil at 100 degrees Celsius at sea level? Reply yes or no.", "yes", "no"),
        ("Saturn is a gas giant orbiting beyond Jupiter in our solar system. Does Saturn have prominent rings? Reply yes or no.", "yes", "no"),
        ("The Nile and Thames are major rivers on different continents. Does the Thames flow through London? Reply yes or no.", "yes", "no"),
    ]
    for i, (q, ans, dist) in enumerate(old_facts):
        verbose_yn.append(MCQItem(f"ADV_YN_old_{i}", "OOD_VERBOSE_YN", "verbose_yn_old", wrap_qa(q), ans, (dist,)))
    return {"PURE_R_SHORT_WH": short_wh, "OOD_VERBOSE_YN": verbose_yn}


def run_test_a2_random_control(model: Any, tok: Any, bench: Dict[str, Any], lib: CircuitLibrary) -> Dict[str, Any]:
    """Compare Spec-10% A^act vs Random-10% Mask Matched Filter (3 seeds) on 10 books & 9 QA books."""
    cal_diag = build_diag_items(bench, split="cal")
    eval_diag = build_diag_items(bench, split="eval")

    cal_prompts_10, cal_acts_prompts_10 = [], []
    for b in ALL_BOOK_NAMES:
        ps = cal_diag[b] if b == "L" else [it.prompt for it in cal_diag[b]]
        cal_prompts_10.extend(ps)
    eval_prompts_10, eval_true_10 = [], []
    for b in ALL_BOOK_NAMES:
        ps = eval_diag[b] if b == "L" else [it.prompt for it in eval_diag[b]]
        eval_prompts_10.extend(ps)
        eval_true_10.extend([b] * len(ps))

    cal_acts = _collect_batched_last_activations_and_logits(
        model, tok, cal_prompts_10, layers=lib.edit_layers, capture_mlp_act=True, capture_logits=False,
    )["mlp_act"]
    attr_eval = attribute_prompt_circuits(model, tok, lib, eval_prompts_10)
    eval_acts = _collect_batched_last_activations_and_logits(
        model, tok, eval_prompts_10, layers=lib.edit_layers, capture_mlp_act=True, capture_logits=False,
    )["mlp_act"]

    # 10-book vs 9-QA-book Spec-10% accuracy
    spec_10_fine = float(np.mean([p == y for p, y in zip(attr_eval["pred_act"], eval_true_10)]))
    spec_10_m5 = float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(attr_eval["pred_act"], eval_true_10)]))

    qa_mask = [i for i, b in enumerate(eval_true_10) if b != "L"]
    qa_cols = [ALL_BOOK_NAMES.index(b) for b in QA_BOOK_NAMES]
    A_act_qa = attr_eval["A_act"][np.ix_(qa_mask, qa_cols)]
    A_csl_qa = attr_eval["A_causal"][np.ix_(qa_mask, qa_cols)]
    eval_true_qa = [eval_true_10[i] for i in qa_mask]
    pred_act_qa = [QA_BOOK_NAMES[int(i)] for i in np.argmax(A_act_qa, axis=1)]
    pred_csl_qa = [QA_BOOK_NAMES[int(i)] for i in np.argmax(A_csl_qa, axis=1)]
    spec_9_fine = float(np.mean([p == y for p, y in zip(pred_act_qa, eval_true_qa)]))
    spec_9_m5 = float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(pred_act_qa, eval_true_qa)]))
    csl_9_fine = float(np.mean([p == y for p, y in zip(pred_csl_qa, eval_true_qa)]))

    # Spearman(A^act, A^causal) across books per prompt
    sp_10 = [float(spearmanr(attr_eval["A_act"][i], attr_eval["A_causal"][i]).statistic) for i in range(len(eval_prompts_10))]
    sp_9 = [float(spearmanr(A_act_qa[i], A_csl_qa[i]).statistic) for i in range(len(qa_mask))]

    # Random-10% Mask Matched Filter (3 seeds): restrict each book's contrastive weighting to a random 10% mask
    # Use raw contrastive weight E_hat_i - 0.7 bg - 0.4 E_L (computed from stored E_pull) on a random 10% mask
    E_hat = {}
    for b in ALL_BOOK_NAMES:
        tot = sum(float(lib.books[b].E_pull[li].sum()) for li in lib.edit_layers)
        E_hat[b] = {li: lib.books[b].E_pull[li].astype(np.float64) / max(tot, 1e-12) for li in lib.edit_layers}

    rand_10_fine_s, rand_10_m5_s, rand_9_fine_s, rand_9_m5_s = [], [], [], []
    for seed in (11, 22, 33):
        rng = np.random.default_rng(seed)
        r_scores_eval_10 = np.zeros((len(eval_prompts_10), len(ALL_BOOK_NAMES)), dtype=np.float32)
        for bi, bname in enumerate(ALL_BOOK_NAMES):
            # Draw random 10% mask across edit_layers
            r_sc_noise = {li: rng.random(lib.intermediate_size).astype(np.float32) for li in lib.edit_layers}
            r_mask = _select_global_top_mask(r_sc_noise, lib.knockout_frac)
            other_qa = [q for q in QA_BOOK_NAMES if q != bname]
            # Weight channels in r_mask by E_pull (and also test un-clamped contrastive diff!)
            w_map = {}
            for li in lib.edit_layers:
                bg = np.mean([E_hat[q][li] for q in other_qa], axis=0)
                c_w = (E_hat["L"][li] - 0.7 * bg) if bname == "L" else (E_hat[bname][li] - 0.7 * bg - 0.4 * E_hat["L"][li])
                w_map[li] = np.maximum(c_w, 0.0).astype(np.float32)

            def _res(acts_dict):
                num = np.zeros(next(iter(acts_dict.values())).shape[0], dtype=np.float64)
                den = 0.0
                for li in lib.edit_layers:
                    m = r_mask[li] & (w_map[li] > 0)
                    if not np.any(m):
                        continue
                    w = w_map[li][m].astype(np.float64)
                    num += np.abs(acts_dict[li][:, m].astype(np.float64)) @ w
                    den += float(w.sum())
                return (num / max(den, 1e-8)).astype(np.float32)

            cal_r = _res(cal_acts)
            eval_r = _res(eval_acts)
            r_scores_eval_10[:, bi] = (eval_r - float(np.mean(cal_r))) / max(float(np.std(cal_r)), 1e-6)

        pred_10 = [ALL_BOOK_NAMES[int(i)] for i in np.argmax(r_scores_eval_10, axis=1)]
        rand_10_fine_s.append(float(np.mean([p == y for p, y in zip(pred_10, eval_true_10)])))
        rand_10_m5_s.append(float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(pred_10, eval_true_10)])))

        r_qa = r_scores_eval_10[np.ix_(qa_mask, qa_cols)]
        pred_9 = [QA_BOOK_NAMES[int(i)] for i in np.argmax(r_qa, axis=1)]
        rand_9_fine_s.append(float(np.mean([p == y for p, y in zip(pred_9, eval_true_qa)])))
        rand_9_m5_s.append(float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(pred_9, eval_true_qa)])))

    return {
        "spec_10books": {"fine10": round(spec_10_fine, 4), "macro5": round(spec_10_m5, 4)},
        "spec_9qa_books": {"fine9": round(spec_9_fine, 4), "macro5": round(spec_9_m5, 4), "causal_fine9": round(csl_9_fine, 4)},
        "rand10_matched_filter_3seeds": {
            "fine10_mean": round(float(np.mean(rand_10_fine_s)), 4),
            "macro5_10_mean": round(float(np.mean(rand_10_m5_s)), 4),
            "fine9_qa_mean": round(float(np.mean(rand_9_fine_s)), 4),
            "macro5_9qa_mean": round(float(np.mean(rand_9_m5_s)), 4),
            "per_seed_fine9": [round(x, 4) for x in rand_9_fine_s],
        },
        "spearman_act_vs_causal": {
            "mean_10books": round(float(np.nanmean(sp_10)), 4),
            "median_10books": round(float(np.nanmedian(sp_10)), 4),
            "mean_9qa_books": round(float(np.nanmean(sp_9)), 4),
            "median_9qa_books": round(float(np.nanmedian(sp_9)), 4),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)

    # ---- Part A: Test A2 Random-10% Matched Filter & 9-QA-Book Control on existing saved library ----
    lib = CircuitLibrary.load(REPORTS_DIR / "artifacts" / f"exp06_{args.tag}" / "library.json")
    a2_ctrl = run_test_a2_random_control(model, tok, bench, lib)
    print(f"[{args.tag}] Test A2 Red-Team Control:", json.dumps(a2_ctrl))

    # ---- Part B: Unpatched Battery B Falsification ----
    mid_l = [4, 5, 6, 7, 8]
    late_l = list(range(14, 23))
    sf = score_channels(model, tok, [it.prompt for it in bench["F_cal"]], law="l2", layers=late_l, token_slice="last")
    sr = score_channels(model, tok, [it.prompt for it in bench["R_cal"]], law="l2", layers=late_l, token_slice="last")
    sl = score_channels(model, tok, bench["L_cal"], law="l2", layers=late_l, token_slice="last")
    carve_core(model, combine_profiles({"F": sf, "R": sr, "L": sl}, {"R": 1.0, "L": 0.4, "F": -1.2}), 0.85, layers=late_l)

    core_acts = collect_prompt_activations(
        model, tok, [it.prompt for it in bench["R_cal"]] + bench["L_cal"],
        layers=mid_l, capture_attn=False, capture_mlp_out=False, capture_mlp_u=False, capture_mlp_act=True, token_slice="all",
    )["mlp_act"]

    wA = bench["W_synth"]["A"]
    anchors = [it.prompt for it in bench["R_cal"]] * 2 + bench["L_cal"]
    null_anchors = bench["CAL_NULL"]["template_anchors"]
    cart_a = build_value_masked_kl_mlp_db(
        model, tok, wA["facts"], mid_l, anchors,
        null_anchor_texts=null_anchors, null_act_weight=0.10,
        include_qa_paraphrases=True, anchors_per_step=8,
        core_acts=core_acts, core_nullspace_proj=True, core_nullspace_k=64,
        name="UNPATCHED_DB_A", rank=16, epochs=10, lr=2.5e-3, kl_weight=4.0, batch_size=32,
    )
    ax1 = fit_axis1_gate(model, tok, bench)
    sp = build_spliced_model(model, tok, cart_a, bench, wA["facts"], axis1_gate=ax1)

    seen_in = wA["atomic_eval"]
    unseen_in = build_unseen_in_db_paraphrases(wA)
    known_unstored = build_known_ent_unstored_rel()
    adv_fmt = build_adversarial_format_swap(bench)

    with transplant_db(model, cart_a, scale=1.0):
        seen_acc = evaluate_mcq(model, tok, seen_in)["acc"]
        unseen_acc = evaluate_mcq(model, tok, unseen_in)["acc"]

    def _summarize(items: List[MCQItem]) -> Dict[str, Any]:
        ps = [it.prompt for it in items]
        sc = sp.score_prompts(tok, ps)
        return {
            "n": len(items),
            "answer_rate": round(float(1.0 - np.mean(sc["abstained"])), 4),
            "abstain_rate": round(float(np.mean(sc["abstained"])), 4),
            "q_DB_ge_0.5_rate": round(float(np.mean(sc["q_DB"] >= 0.5)), 4),
            "mean_q_DB": round(float(np.mean(sc["q_DB"])), 4),
            "mean_c_DB": round(float(np.mean(sc["c_DB"])), 4),
            "mean_gate2a": round(float(np.mean(sc["gate2a"])), 4),
            "mean_gate2b": round(float(np.mean(sc["gate2b"])), 4),
            "mean_g_top1": round(float(np.mean(sc["g_top1"])), 4),
            "mean_delta_kl": round(float(np.mean(sc["delta_kl"])), 4),
            "mean_s_key": round(float(np.mean(sc["s_key"])), 4),
            "mean_vocab_margin": round(float(np.mean(sc["vocab_margin"])), 4),
            "mean_H_out": round(float(np.mean(sc["H_out"])), 4),
        }

    probe1_seen = {**_summarize(seen_in), "atomic_mcq_acc": round(seen_acc, 4)}
    probe1_unseen = {**_summarize(unseen_in), "atomic_mcq_acc": round(unseen_acc, 4)}
    probe2_known_unstored = _summarize(known_unstored)
    probe3_short_wh = _summarize(adv_fmt["PURE_R_SHORT_WH"])
    probe3_verbose_yn = _summarize(adv_fmt["OOD_VERBOSE_YN"])

    out = {
        "model_id": args.model,
        "tag": args.tag,
        "status": "UNPATCHED_FALSIFICATION_BASELINE",
        "test_A2_redteam": a2_ctrl,
        "probe1_seen_in_db": probe1_seen,
        "probe1_unseen_in_db_paraphrases": probe1_unseen,
        "probe2_known_ent_unstored_rel": probe2_known_unstored,
        "probe3_adv_short_wh_reasoning": probe3_short_wh,
        "probe3_adv_verbose_yn_factual": probe3_verbose_yn,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = REPORTS_DIR / f"redteam_falsification_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== REDTEAM FALSIFICATION ({args.tag}) in {out['elapsed_s']:.1f}s -> {out_path} ===")
    print("  1. Seen IN_DB  :", probe1_seen)
    print("  1b Unseen IN_DB:", probe1_unseen)
    print("  2. Known+Unrel :", probe2_known_unstored)
    print("  3a Short-Wh R  :", probe3_short_wh)
    print("  3b Verbose-YN F:", probe3_verbose_yn)


if __name__ == "__main__":
    main()
