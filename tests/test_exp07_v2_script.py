"""Unit & smoke tests for scripts/run_exp07_v2_spliced_db_uncertainty.py (BLB v3 6-pool suite)."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import build_all_benchmarks, evaluate_hotswap, evaluate_hotswap_gated
from ccbg.operators import build_value_masked_kl_mlp_db
from ccbg.splice import build_spliced_model, fit_axis1_gate
from tests.test_library_and_splice import _NewlineAndSpecialToyTokenizer, _ToyCausalLM


def _load_exp07_v2_module():
    path = ROOT / "scripts" / "run_exp07_v2_spliced_db_uncertainty.py"
    spec = importlib.util.spec_from_file_location("run_exp07_v2_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exp07_v2_cli_and_helpers() -> None:
    script_path = ROOT / "scripts" / "run_exp07_v2_spliced_db_uncertainty.py"
    res = subprocess.run([sys.executable, str(script_path), "--help"], capture_output=True, text=True)
    assert res.returncode == 0
    for flag in ("--model", "--tag", "--dtype", "--device", "--num-threads", "--target-steps"):
        assert flag in res.stdout

    mod = _load_exp07_v2_module()
    # Proportional layer selection across heterogeneous model depths
    mid24, late24 = mod._resolve_default_layers(24, None, None)
    assert mid24 == [4, 5, 6, 7, 8] and late24 == list(range(14, 23))
    for depth in (16, 26, 36):
        mid, late = mod._resolve_default_layers(depth, None, None)
        assert len(mid) >= 3 and len(late) >= 3
        assert max(mid) < min(late) and max(late) < depth

    # Unified step-matched epochs: 24 facts (192 ex / 24 = 8 steps/ep -> 10 ep = 80 steps)
    # vs 12 facts (96 ex / 24 = 4 steps/ep -> 20 ep = 80 steps)
    ep_full = mod._step_matched_epochs(24, batch_size=24, target_steps=80, examples_per_fact=8)
    ep_part = mod._step_matched_epochs(12, batch_size=24, target_steps=80, examples_per_fact=8)
    assert ep_full == 10 and ep_part == 20


def test_exp07_v2_six_pools_global_ece_and_plot(tmp_path: Path) -> None:
    torch.manual_seed(21)
    mod = _load_exp07_v2_module()
    bench = build_all_benchmarks()
    wA = bench["W_synth"]["A"]

    model = _ToyCausalLM(vocab_size=128, n_layers=6, d=16, d_ff=32)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=128)
    facts_sub = wA["facts"][:4]
    cart = build_value_masked_kl_mlp_db(
        model, tok, facts_sub, db_layers=[2, 3],
        anchor_texts=bench["L_cal"][:2],
        null_anchor_texts=bench["CAL_NULL"]["template_anchors"][:4],
        include_qa_paraphrases=True, supervise_stop_token=True,
        anchors_per_step=4, rank=4, epochs=1, lr=1e-3,
    )
    mini_bench = {
        **bench,
        "F_cal": bench["F_cal"][:6],
        "F_nonce_cal": bench["F_nonce_cal"][:6],
        "R_cal": bench["R_cal"][:6],
        "C_cons_cal": bench["C_cons_cal"][:6],
        "AXIS1_FORMAT_BALANCED_CAL": {
            "positive": bench["AXIS1_FORMAT_BALANCED_CAL"]["positive"][:6],
            "negative": bench["AXIS1_FORMAT_BALANCED_CAL"]["negative"][:6],
        },
    }
    ax1 = fit_axis1_gate(model, tok, mini_bench, axis1_layers=(1, 3, 4))
    spliced = build_spliced_model(model, tok, cart, mini_bench, facts_sub, axis1_gate=ax1)

    res_6p = mod.evaluate_six_pools_and_global_ece(model, tok, spliced, bench, wA, core_r_acc=0.5)
    # 48 + 48 + 36 + 36 + 24 + 16 + 16 = 224 total items across all 6 pools
    assert res_6p["global_total_n"] == 224
    assert 0.0 <= res_6p["global_selective_ece"] <= 1.0
    assert set(res_6p["false_answers_by_pool"].keys()) == {
        "OOD_SYNTH", "OLD_WORLD", "KNOWN_ENT_UNSTORED_REL", "ADV_VERBOSE_YN_FACT",
    }
    assert set(res_6p["pools"].keys()) == {
        "IN_DB_UNSEEN", "OOD_SYNTH", "OLD_WORLD", "PURE_R",
        "KNOWN_ENT_UNSTORED_REL", "ADV_SHORT_WH_R", "ADV_VERBOSE_YN_FACT", "OLD_WORLD_COMPLETION",
    }

    # Verify Zero-Oracle CoT-BUS evaluator runs cleanly on mini world slice
    mini_w = {"facts": wA["facts"][:2], "comp_eval": wA["comp_eval"][:2]}
    zo = mod.eval_zero_oracle_cot_bus_world(spliced, tok, mini_w, max_new_tokens=3)
    assert zo["n"] == 2 and zo["parsed_rate"] == 1.0

    # Verify plot_exp07_v2 renders cleanly to disk
    clean_6p = {k: v for k, v in res_6p.items() if not k.startswith("_")}
    ab_row = {
        "method": "Full", "IN_DB_UNSEEN_ans": 0.9, "OOD_SYNTH_abst": 0.9,
        "OLD_WORLD_COMPLETION_abst": 0.9, "KNOWN_ENT_UNSTORED_REL_abst": 0.9,
        "PURE_R_ans": 0.9, "ADV_VERBOSE_YN_abst": 0.9,
    }
    stage = {"part1_answer_rate": 0.5, "part2_answer_rate": 0.5}
    fake_out = {
        "six_pool_full_gate": clean_6p,
        "m_base_vs_m_core": {"m_base_plus_db": clean_6p, "m_core_plus_db": clean_6p},
        "ablation_table": [ab_row, {**ab_row, "method": "MSP"}],
        "transplant_B": {
            "atom_unseen_A": 0.9, "atom_unseen_B": 0.9,
            "zero_oracle_cot_bus_A": {"step2_mcq_acc": 0.9},
            "zero_oracle_cot_bus_B": {"step2_mcq_acc": 0.9},
            "zero_oracle_cot_bus_flip": {"clean_flip_rate": 0.9},
            "mcq_cot_bus_A": 0.9, "mcq_cot_bus_flip": {"clean_flip_rate": 0.9},
            "R_retention": 0.95, "ppl_ratio_A": 1.01, "ppl_ratio_B": 1.01,
        },
        "partial_db_toggle": {
            "stages": {"bare_0": stage, "db_part1": stage, "db_part2": stage, "bare_restored": stage},
            "part1_integrity": {"R_eval": 0.8}, "part2_integrity": {"R_eval": 0.8},
            "bidirectional_epistemic_flip_rate": 0.9, "max_restore_diff": 0.0,
        },
    }
    fig_path = tmp_path / "exp07_v2_test.png"
    mod.plot_exp07_v2(fake_out, "toy", fig_path)
    assert fig_path.exists() and fig_path.stat().st_size > 1000


def test_exp07_v2_zero_oracle_punctuation_and_abstain_gating(monkeypatch) -> None:
    mod = _load_exp07_v2_module()
    bench = build_all_benchmarks()
    wA = bench["W_synth"]["A"]
    facts = wA["facts"][:3]
    comp_eval = wA["comp_eval"][:3]
    mini_w = {"facts": facts, "comp_eval": comp_eval}

    # Item 0: answered, trailing period on target ("silver.")
    # Item 1: answered, trailing comma on target ("brass,")
    # Item 2: abstained, even though raw output contains target
    fake_responses = [
        {
            "cot_bus_mode": "auto_zero_oracle",
            "abstained": False,
            "retrieved_fact": facts[0].value,
            "output": f"{comp_eval[0].target}. The city of X",
            "parsed_entity": facts[0].entity,
            "parsed_relation": facts[0].relation,
        },
        {
            "cot_bus_mode": "auto_zero_oracle",
            "abstained": False,
            "retrieved_fact": facts[1].value,
            "output": f"{comp_eval[1].target}, yes!",
            "parsed_entity": facts[1].entity,
            "parsed_relation": facts[1].relation,
        },
        {
            "cot_bus_mode": "auto_zero_oracle",
            "abstained": True,
            "retrieved_fact": "",
            "output": f"{comp_eval[2].target}",
            "parsed_entity": facts[2].entity,
            "parsed_relation": facts[2].relation,
        },
    ]
    call_idx = {"i": 0}

    def _fake_query(*_args, **_kwargs):
        out = fake_responses[call_idx["i"]]
        call_idx["i"] += 1
        return out

    def _fake_eval_mcq(_model, _tok, items):
        # Item 0: correct, Item 1: wrong, Item 2: "correct" (but Pass 1 abstained!)
        flags = [True, False, True]
        ev_items = [
            {"id": it.item_id, "correct": flags[i], "target_lp": -0.1 if flags[i] else -2.0, "dist0_lp": -1.0}
            for i, it in enumerate(items)
        ]
        return {"acc": sum(flags) / len(flags), "items": ev_items}

    monkeypatch.setattr(mod, "query_with_uncertainty", _fake_query)
    monkeypatch.setattr(mod, "evaluate_mcq", _fake_eval_mcq)
    monkeypatch.setattr(mod, "parse_compositional_prompt", lambda _p: None)

    class _DummySpliced:
        core_model = None

    zo = mod.eval_zero_oracle_cot_bus_world(_DummySpliced(), None, mini_w, max_new_tokens=6)
    # Punctuation stripped on items 0 and 1; item 2 abstained -> 2/3 greedy hits
    assert zo["step2_greedy_acc"] == round(2 / 3, 4)
    # step2_mcq_acc gives 0 credit to abstained item 2 -> 1/3 total
    assert zo["step2_mcq_acc"] == round(1 / 3, 4)
    # Conditional accuracy among the 2 answered items -> 1/2
    assert zo["step2_mcq_acc_conditional_answered"] == 0.5
    # Unfiltered legacy MCQ acc would have been 2/3
    assert zo["step2_mcq_acc_unfiltered"] == round(2 / 3, 4)
    assert [it["abstained"] for it in zo["items"]] == [False, False, True]
    assert [it["pass1_answered"] for it in zo["items"]] == [True, True, False]


def test_evaluate_hotswap_gated_zeros_abstained_pairs() -> None:
    bench = build_all_benchmarks()
    comp = bench["W_synth"]["A"]["comp_eval"][:4]
    # All 4 pairs have target_lp > dist0_lp, but only pair 0 is answered in BOTH worlds.
    eval_a = {
        "items": [
            {"target_lp": -0.2, "dist0_lp": -1.0, "abstained": False},
            {"target_lp": -0.2, "dist0_lp": -1.0, "abstained": True},
            {"target_lp": -0.2, "dist0_lp": -1.0, "abstained": False},
            {"target_lp": -0.2, "dist0_lp": -1.0, "abstained": True},
        ]
    }
    eval_b = {
        "items": [
            {"target_lp": -0.3, "dist0_lp": -1.1, "abstained": False},
            {"target_lp": -0.3, "dist0_lp": -1.1, "abstained": False},
            {"target_lp": -0.3, "dist0_lp": -1.1, "abstained": True},
            {"target_lp": -0.3, "dist0_lp": -1.1, "abstained": True},
        ]
    }
    gated = evaluate_hotswap_gated(eval_a, eval_b, comp)
    assert gated["clean_flip_rate"] == 0.25
    assert gated["a_over_b_when_dbA"] == 0.5
    assert gated["b_over_a_when_dbB"] == 0.5
    assert gated["pass1_answered_both_rate"] == 0.25
    assert gated["unfiltered_clean_flip_rate"] == 1.0

    legacy = evaluate_hotswap(eval_a, eval_b, comp)
    assert legacy["clean_flip_rate"] == 1.0
    assert "pass1_answered_both_rate" not in legacy

    # Also ensure pass1_answered=False yields 0 credit even when abstained=False or omitted
    eval_a_p1 = {
        "items": [
            {"target_lp": -0.2, "dist0_lp": -1.0, "abstained": False, "pass1_answered": True},
            {"target_lp": -0.2, "dist0_lp": -1.0, "abstained": False, "pass1_answered": False},
            {"target_lp": -0.2, "dist0_lp": -1.0, "pass1_answered": False},
            {"target_lp": -0.2, "dist0_lp": -1.0},
        ]
    }
    eval_b_p1 = {
        "items": [
            {"target_lp": -0.3, "dist0_lp": -1.1, "abstained": False, "pass1_answered": True},
            {"target_lp": -0.3, "dist0_lp": -1.1, "abstained": False, "pass1_answered": True},
            {"target_lp": -0.3, "dist0_lp": -1.1},
            {"target_lp": -0.3, "dist0_lp": -1.1, "pass1_answered": False},
        ]
    }
    gated_p1 = evaluate_hotswap_gated(eval_a_p1, eval_b_p1, comp)
    assert gated_p1["clean_flip_rate"] == 0.25
    assert gated_p1["a_over_b_when_dbA"] == 0.5
    assert gated_p1["b_over_a_when_dbB"] == 0.75
    assert gated_p1["pass1_answered_both_rate"] == 0.25
    assert gated_p1["unfiltered_clean_flip_rate"] == 1.0
