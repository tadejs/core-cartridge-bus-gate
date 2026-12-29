"""CPU unit tests for Exp 18: CounterFact + MQuAKE-CF + CoreQueryDecomposer."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.baselines import build_positive_pairs
from ccbg.bus_controller import BusReadResult
from ccbg.decomposer import (
    CoreQueryDecomposer,
    parse_decomposer_output,
    run_multihop_bus_query,
)
from ccbg.realworld_benchmarks import (
    DEFAULT_COUNTERFACT_PATH,
    DEFAULT_MQUAKE_PATH,
    audit_mquake_disjointness,
    audit_realworld_disjointness,
    load_counterfact_benchmark,
    load_mquake_benchmark,
    match_answer_alias,
)
from scripts.run_exp18_counterfact_mquake import (
    parse_args,
    run_counterfact_exp18,
    run_mquake_exp18,
)
from tests.test_library_and_splice import _NewlineAndSpecialToyTokenizer, _ToyCausalLM


class _GenToyCausalLM(_ToyCausalLM):
    """`_ToyCausalLM` extended with minimal greedy `.generate()` for CPU tests."""

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 8,
        do_sample: bool = False,
        pad_token_id: int = 0,
        eos_token_id: int | None = None,
        **_kwargs: Any,
    ) -> torch.Tensor:
        out = input_ids.clone()
        for _ in range(int(max_new_tokens)):
            logits = self.forward(input_ids=out).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
            if eos_token_id is not None and int(nxt.item()) == int(eos_token_id):
                break
        return out


def _make_gen_toy(seed: int = 0, vocab_size: int = 128, n_layers: int = 6, d: int = 16, d_ff: int = 32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _GenToyCausalLM(vocab_size=vocab_size, n_layers=n_layers, d=d, d_ff=d_ff)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=vocab_size)
    return model, tok


def _assert_no_nan_or_inf(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_or_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_or_inf(v, f"{path}[{i}]")


def test_real_counterfact_and_mquake_disjointness() -> None:
    cf_path = Path(DEFAULT_COUNTERFACT_PATH)
    mq_path = Path(DEFAULT_MQUAKE_PATH)
    if not cf_path.exists() or not mq_path.exists():
        pytest.skip("Cached CounterFact/MQuAKE datasets not present")

    # 1. CounterFact real JSON parser & strict disjointness
    cf_ds = load_counterfact_benchmark(
        path=cf_path,
        n_facts=100,
        n_stored_rels=24,
        n_ood=48,
        n_unstored_rel=48,
        n_neighborhood=48,
        n_generation=32,
        seed=7,
    )
    assert cf_ds["N"] == 100
    assert len(cf_ds["stored_rels"]) == 24
    assert len(cf_ds["unstored_rels"]) == 10
    assert set(cf_ds["stored_rels"]).isdisjoint(set(cf_ds["unstored_rels"]))
    assert len(cf_ds["ood_items"]) == 48
    assert len(cf_ds["unstored_items"]) == 24
    assert len(cf_ds["adv_lex_items"]) == 24
    assert len(cf_ds["neighborhood_items"]) == 48
    assert len(cf_ds["generation_prompts"]) == 32

    audit_cf = audit_realworld_disjointness(cf_ds)
    assert audit_cf["all_clean"] is True, f"CounterFact audit failed: {audit_cf}"
    # Fix #6 & #8 explicit checks
    assert audit_cf["l_cal_vs_gen_subject_overlap"] == 0
    assert audit_cf["l_eval_vs_gen_subject_overlap"] == 0
    assert audit_cf["null_anchor_vs_cal_subject_overlap"] == 0
    assert audit_cf["null_anchor_vs_cal_prompt_overlap"] == 0
    assert cf_ds["null_anchor_prompts"]
    assert set(cf_ds["null_anchor_prompts"]).isdisjoint(set(cf_ds["cal_stored_prompts"]))
    assert set(cf_ds["null_anchor_prompts"]).isdisjoint(set(cf_ds["cal_unstored_prompts"]))
    # Fix #7 LoRA paraphrase parity check
    assert len(build_positive_pairs(cf_ds["facts"], include_paraphrases=True)) > len(
        build_positive_pairs(cf_ds["facts"], include_paraphrases=False)
    )

    # Verify BOTH raw official paraphrase & clean paraphrase exist and differ
    f0 = cf_ds["facts"][0]
    assert f0.eval_paraphrase_raw
    assert f0.eval_paraphrase_clean
    assert f0.eval_paraphrase_raw != f0.eval_paraphrase_clean
    assert f0.train_qa_prompts and f0.cal_qa_prompts and f0.eval_qa_prompts
    assert set(f0.train_qa_prompts).isdisjoint(set(f0.cal_qa_prompts))
    assert set(f0.train_qa_prompts).isdisjoint(set(f0.eval_qa_prompts))
    assert set(f0.cal_qa_prompts).isdisjoint(set(f0.eval_qa_prompts))

    # 2. MQuAKE-CF real JSON parser & strict disjointness
    mq_ds = load_mquake_benchmark(
        path=mq_path,
        n_cases=60,
        n_ood_cases=24,
        max_hops=3,
        seed=7,
    )
    assert len(mq_ds["eval_cases"]) == 60
    assert len(mq_ds["ood_cases"]) == 24
    assert len(mq_ds["facts"]) >= 60
    hop_counts = {c.num_hops for c in mq_ds["eval_cases"]}
    assert hop_counts == {2, 3}

    audit_mq = audit_mquake_disjointness(mq_ds)
    assert audit_mq["all_clean"] is True, f"MQuAKE audit failed: {audit_mq}"
    assert audit_mq["ood_hop_leakage"] == 0
    # Fix #1: 100% exact entity in cloze & real Wikidata relation PID
    assert audit_mq["entity_not_in_cloze"] == 0
    assert all(f.entity.lower() in f.cloze.lower() for f in mq_ds["facts"])
    assert all(f.relation.startswith("P") for f in mq_ds["facts"])
    # Fix #2: zero ood overlap with l_cal / l_eval / cal_ood_hop_prompts
    assert audit_mq["l_cal_vs_ood_case_overlap"] == 0
    assert audit_mq["l_eval_vs_ood_case_overlap"] == 0
    assert audit_mq["cal_ood_vs_ood_case_overlap"] == 0
    assert audit_mq["cal_ood_vs_mounted_hop_overlap"] == 0
    assert audit_mq["cal_ood_vs_ood_hop_overlap"] == 0
    # Fix #3: matched plain wrap_qa format (zero "Briefly answer:" confound!)
    assert mq_ds["cal_ood_hop_prompts"]
    assert all(p.startswith("Question: ") and "\nAnswer:" in p for p in mq_ds["cal_ood_hop_prompts"])
    assert all("Briefly answer:" not in f.cal_qa_prompts[0] for f in mq_ds["facts"])


def test_match_answer_alias() -> None:
    assert match_answer_alias("United Kingdom", "United Kingdom") is True
    assert match_answer_alias("the united kingdom.", "United Kingdom") is True
    assert match_answer_alias("The answer is UK!", "United Kingdom", ["UK", "Britain"]) is True
    assert match_answer_alias("Great Britain", "United Kingdom", ["Great Britain", "GB"]) is True
    assert match_answer_alias("Republic of Indonesia", "Indonesia", ["IDN", "ID"]) is True
    # Guard against short-alias / 2-letter stopword false positives!
    assert match_answer_alias("president", "Indonesia", ["id", "IDN"]) is False
    assert match_answer_alias("The answer is France", "Iceland", ["IS"]) is False
    assert match_answer_alias("I do not know", "Dominican Republic", ["DO"]) is False
    assert match_answer_alias("The answer is is", "Iceland", ["IS"]) is False
    assert match_answer_alias("IS", "Iceland", ["IS"]) is True
    assert match_answer_alias("France", "United Kingdom", ["UK", "Britain"]) is False
    assert match_answer_alias("", "United Kingdom", ["UK"]) is False


def test_core_query_decomposer_and_multihop_bus_query() -> None:
    assert parse_decomposer_output("Subquery: Who wrote Dune?") == ("SUBQUERY", "Who wrote Dune?")
    assert parse_decomposer_output("  - Final: Frank Herbert ") == ("FINAL", "Frank Herbert")
    assert parse_decomposer_output("Final Answer: Paris") == ("FINAL", "Paris")
    assert parse_decomposer_output("Sure! Next:\nSubquery 2: Where was he born?") == (
        "SUBQUERY",
        "Where was he born?",
    )
    assert parse_decomposer_output("Subquery: Who wrote Dune? -> Answer 1: Frank") == (
        "SUBQUERY",
        "Who wrote Dune?",
    )
    assert parse_decomposer_output("I cannot parse this format")[0] == "INVALID"

    # 1. 2-hop HIT -> HIT -> Final
    responses_2h = iter([
        "Subquery: Who is the citizen country of Fernando Santos?",
        "Subquery: Who is head of state of United Kingdom?",
        "Final: Emmerson Mnangagwa",
    ])
    dec2 = CoreQueryDecomposer(generate_fn=lambda _p: next(responses_2h))
    answers = {
        "Who is the citizen country of Fernando Santos?": "United Kingdom",
        "Who is head of state of United Kingdom?": "Emmerson Mnangagwa",
    }
    tr2 = run_multihop_bus_query(
        "Who is head of state of Fernando Santos's country?",
        dec2,
        lambda q: BusReadResult(status="HIT", query=q, value=answers[q], reason="verified_cartridge"),
        max_hops=3,
    )
    assert tr2.status == "ANSWERED"
    assert tr2.final_answer == "Emmerson Mnangagwa"
    assert tr2.n_lookups == 2
    assert tr2.decomposer_valid is True
    assert [h.status for h in tr2.hops] == ["HIT", "HIT"]

    # 2. 3-hop HIT -> HIT -> HIT -> Final (force_final fallback after max_hops=3)
    responses_3h = iter([
        "Subquery: What position does Kasper Schmeichel play?",
        "Subquery: Which sport is power forward associated with?",
        "Subquery: Which country was rugby created in?",
        "Indonesia",
    ])
    dec3 = CoreQueryDecomposer(generate_fn=lambda _p: next(responses_3h))
    ans3 = {
        "What position does Kasper Schmeichel play?": "power forward",
        "Which sport is power forward associated with?": "rugby",
        "Which country was rugby created in?": "Indonesia",
    }
    tr3 = run_multihop_bus_query(
        "Which country does Kasper Schmeichel's sport originate from?",
        dec3,
        lambda q: BusReadResult(status="HIT", query=q, value=ans3[q], reason="verified_cartridge"),
        max_hops=3,
    )
    assert tr3.status == "ANSWERED"
    assert tr3.final_answer == "Indonesia"
    assert tr3.n_lookups == 3
    assert [h.status for h in tr3.hops] == ["HIT", "HIT", "HIT"]

    # 3. Intermediate OOD MISS aborts cleanly with "I don't know"
    responses_miss = iter([
        "Subquery: What is the citizenship of Unknown Person?",
        "Subquery: Should not be reached",
    ])
    dec_m = CoreQueryDecomposer(generate_fn=lambda _p: next(responses_miss))
    tr_m = run_multihop_bus_query(
        "Who leads Unknown Person's country?",
        dec_m,
        lambda q: BusReadResult(status="MISS", query=q, reason="low_confidence_miss"),
        max_hops=3,
        stop_on_miss=True,
    )
    assert tr_m.status == "ABSTAINED"
    assert tr_m.final_answer == "I don't know"
    assert tr_m.miss_hop == 1
    assert tr_m.n_lookups == 1

    # 4. BYPASS falls back to bare frozen Core cleanly
    responses_bp = iter([
        "Subquery: What is the capital of France?",
        "Final: Paris",
    ])
    dec_bp = CoreQueryDecomposer(
        generate_fn=lambda _p: next(responses_bp),
        bypass_generate_fn=lambda _q: "Paris",
    )
    tr_bp = run_multihop_bus_query(
        "What is the capital of France?",
        dec_bp,
        lambda q: BusReadResult(status="BYPASS", query=q, reason="off_schema_bypass"),
        max_hops=3,
    )
    assert tr_bp.status == "ANSWERED"
    assert tr_bp.final_answer == "Paris"
    assert tr_bp.hops[0].status == "BYPASS"
    assert tr_bp.hops[0].value == "Paris"

    # 5. Invalid decomposer output marks decomposer_valid=False
    dec_inv = CoreQueryDecomposer(generate_fn=lambda _p: "gibberish output")
    tr_inv = run_multihop_bus_query(
        "Broken question?",
        dec_inv,
        lambda q: BusReadResult(status="HIT", query=q, value="X"),
        max_hops=3,
    )
    assert tr_inv.status == "ERROR"
    assert tr_inv.decomposer_valid is False


def test_exp18_cli_help_and_toy_cpu_e2e(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_exp18_counterfact_mquake.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    for flag in ("--part", "--cf-sizes", "--mlp-projs", "--mquake-n", "--mquake-ood-n", "--max-hops"):
        assert flag in proc.stdout

    # Build tiny synthetic CounterFact & MQuAKE JSON files (zero network, instant CPU smoke)
    cf_rows: List[Dict[str, Any]] = []
    rels = [("P103", "The mother tongue of {} is"), ("P27", "{} is a citizen of"), ("P30", "{} is in continent"), ("P19", "{} was born in")]
    for i in range(40):
        rel_id, tmpl = rels[i % len(rels)]
        subj = f"Entity{i}"
        cf_rows.append({
            "case_id": i,
            "pararel_idx": i,
            "requested_rewrite": {
                "prompt": tmpl,
                "relation_id": rel_id,
                "target_new": {"str": f"NewVal{i % 5}", "id": f"QN{i}"},
                "target_true": {"str": f"TrueVal{i % 5}", "id": f"QT{i}"},
                "subject": subj,
            },
            "paraphrase_prompts": [f"Random prefix sentence. {subj} raw paraphrase"],
            "neighborhood_prompts": [f"NeighborEntity{i} shares relation"],
            "attribute_prompts": [f"AttrEntity{i} attribute"],
            "generation_prompts": [f"GenEntity{i} biography begins with"],
        })
    cf_file = tmp_path / "mini_cf.json"
    cf_file.write_text(json.dumps(cf_rows), encoding="utf-8")

    mq_rows: List[Dict[str, Any]] = []
    for i in range(20):
        n_h = 2 if i % 2 == 0 else 3
        hops = [
            {
                "question": f"What is hop {h} of Subj{i}?",
                "cloze": f"Subj{i} hop{h} is",
                "answer": f"Mid{i}_{h}",
                "answer_alias": [f"M{i}{h}"],
            }
            for h in range(n_h)
        ]
        mq_rows.append({
            "case_id": i,
            "requested_rewrite": [
                {"subject": f"Subj{i}", "relation_id": f"R{h}", "prompt": f"Subj{i} hop{h} is"}
                for h in range(n_h)
            ],
            "questions": [f"Multi-hop question {i}?"],
            "answer": f"OrigAns{i}",
            "answer_alias": [],
            "new_answer": f"Mid{i}_{n_h - 1}",
            "new_answer_alias": [f"M{i}{n_h - 1}"],
            "new_single_hops": hops,
            "single_hops": [{"cloze": f"Orig{i} is", "answer": f"Val{i}"}],
        })
    mq_file = tmp_path / "mini_mq.json"
    mq_file.write_text(json.dumps(mq_rows), encoding="utf-8")

    model, tok = _make_gen_toy(seed=7, vocab_size=128, n_layers=6, d=16, d_ff=32)
    args = parse_args([
        "--part", "all",
        "--model", "toy-lm",
        "--tag", "cpu_smoke",
        "--cf-sizes", "8",
        "--cf-eval-n", "6",
        "--cf-n-stored-rels", "2",
        "--mlp-projs", "down_only,gate_up_down",
        "--rank-down", "18",
        "--rank-gud", "6",
        "--mquake-n", "4",
        "--mquake-ood-n", "4",
        "--mquake-arch", "gate_up_down",
        "--mquake-rank", "6",
        "--max-hops", "3",
        "--epochs", "1",
        "--max-steps", "2",
        "--eff-batch", "4",
        "--micro-batch", "2",
        "--edit-target-steps", "2",
        "--counterfact-path", str(cf_file),
        "--mquake-path", str(mq_file),
    ])

    cf_rep = run_counterfact_exp18(model, tok, args)
    _assert_no_nan_or_inf(cf_rep)
    sz = cf_rep["sizes"]["8"]
    assert sz["audit"]["all_clean"] is True
    arms = sz["arms"]
    for name in ("CCBG_down_only", "CCBG_gate_up_down", "LoRA_all_KL", "AlphaEdit", "RAG_BM25", "RAG_Dense"):
        assert name in arms, f"Missing arm {name}"
        assert arms[name]["restore_diff"] == 0.0
        assert arms[name]["param_restore_diff"] == 0.0
        assert arms[name]["logit_restore_diff"] == 0.0
        # Fix #5: gated efficacy & IN_DB answer/abstain rates present across ALL arms
        for k in ("in_db_answer_rate", "in_db_abstain_rate", "efficacy_para_raw_gated", "efficacy_para_clean_gated"):
            assert k in arms[name], f"Missing {k} in {name}"
    assert arms["LoRA_all_KL"]["lora_n_train_pairs"] >= 2 * sz["N"]
    # Verify EXACT iso-parameter parity between down_only (r=18) and gate_up_down (r=6)!
    assert arms["CCBG_down_only"]["n_params"] == arms["CCBG_gate_up_down"]["n_params"]

    # Mock decomposer returning deterministic subquery/final sequence for MQuAKE CPU smoke
    step_state = {"i": 0}
    def _mock_gen(prompt: str) -> str:
        if "Subquery 1:" in prompt:
            return "Final: Mid0_1"
        step_state["i"] += 1
        return f"Subquery: What is hop 0 of Subj{step_state['i'] % 4}?"

    mq_rep = run_mquake_exp18(
        model,
        tok,
        args,
        decomposer_override=CoreQueryDecomposer(generate_fn=_mock_gen),
    )
    _assert_no_nan_or_inf(mq_rep)
    assert mq_rep["audit"]["all_clean"] is True
    for name in ("bare_core", "ccbg_1pass", "ccbg_decomposer_bus", "rag_bm25_decomposer"):
        assert name in mq_rep["arms"], f"Missing MQuAKE arm {name}"
        assert mq_rep["arms"][name]["restore_diff"] == 0.0
        assert mq_rep["arms"][name]["param_restore_diff"] == 0.0
        assert mq_rep["arms"][name]["logit_restore_diff"] == 0.0
    assert "trace_examples" in mq_rep["arms"]["ccbg_decomposer_bus"]


def test_realworld_cal_multi_template_disjointness_and_slda_gate() -> None:
    from ccbg.bus_controller import _select_realworld_mid_band
    from ccbg.realworld_benchmarks import COUNTERFACT_REL_TEMPLATES
    from scripts.run_exp18_counterfact_mquake import _fit_real_schema_preband_gate

    assert _select_realworld_mid_band(24) == [6, 7, 8, 9, 10]
    assert _select_realworld_mid_band(28) == [7, 8, 9, 10, 11]

    for rel_id, info in COUNTERFACT_REL_TEMPLATES.items():
        cal_list = info.get("cal_qa_list")
        assert isinstance(cal_list, list) and len(cal_list) == 5, f"{rel_id} missing 5 cal_qa_list templates"
        assert cal_list[0] == info["cal_qa"], f"{rel_id} cal_qa_list[0] != cal_qa"
        forb = {info[k].strip().lower() for k in ("train_qa", "train_cloze", "eval_qa_clean", "eval_cloze_clean")}
        for tmpl in cal_list:
            assert tmpl.strip().lower() not in forb, f"{rel_id} template leaked: {tmpl!r}"

    cf_ds = load_counterfact_benchmark(
        n_facts=24, n_stored_rels=6, n_ood=8, n_unstored_rel=8, n_neighborhood=8, n_generation=8, seed=42
    )
    audit = audit_realworld_disjointness(cf_ds)
    assert audit["all_clean"] is True
    assert audit["cal_template_vs_train_eval_overlap"] == 0
    assert len(cf_ds["cal_stored_prompts"]) == len(cf_ds["cal_stored_rels"]) == len(cf_ds["cal_stored_template_ids"])
    assert len(cf_ds["cal_unstored_prompts"]) == len(cf_ds["cal_unstored_rels"]) == len(cf_ds["cal_unstored_template_ids"])
    assert len(set(cf_ds["cal_stored_template_ids"])) == 5

    # Verify legacy 6-arg _fit_real_schema_preband_gate fallback still works
    model, tok = _make_gen_toy(seed=11, vocab_size=128, n_layers=6, d=16, d_ff=32)
    mid_band = _select_realworld_mid_band(6)
    g_leg = _fit_real_schema_preband_gate(
        model, tok, cf_ds["cal_stored_prompts"][:8], cf_ds["cal_unstored_prompts"][:8], cf_ds["cal_in_db_prompts"][:4], mid_band
    )
    assert g_leg.head_type == "binary"
    assert max(g_leg.layers) < min(mid_band)

    # Verify Shrinkage-LDA path activates when relation labels are provided (defaults to causal_multiscale)
    g_slda = _fit_real_schema_preband_gate(
        model,
        tok,
        cf_ds["cal_stored_prompts"][:40],
        cf_ds["cal_unstored_prompts"][:40],
        cf_ds["cal_in_db_prompts"][:4],
        mid_band,
        cal_stored_rels=cf_ds["cal_stored_rels"][:40],
        cal_unstored_rels=cf_ds["cal_unstored_rels"][:40],
        cal_stored_template_ids=cf_ds["cal_stored_template_ids"][:40],
        cal_unstored_template_ids=cf_ds["cal_unstored_template_ids"][:40],
        cal_prose_texts=cf_ds["l_cal_texts"][:8],
    )
    assert g_slda.head_type == "slda_margin"
    assert g_slda.pooling == "causal_multiscale"
    assert g_slda.causal_windows == (8, 12, 16)
    assert max(g_slda.layers) < min(mid_band)
    assert g_slda.slda_neg_cents is not None and len(g_slda.slda_neg_cents) > 0
    assert np.isfinite(g_slda.tau_g_logit)
    assert g_slda.size_bytes_fp16 > 0


def test_safe_eigh_cov_float64_and_projector_properties() -> None:
    """Regression test: _safe_eigh_cov uses float64 (avoiding MKL SSYEVD overflow for d_ff > 4096)."""
    import torch
    from ccbg.baselines import _safe_eigh_cov, compute_nullspace_projector

    gen = torch.Generator().manual_seed(0)
    A = torch.randn(32, 16, generator=gen, dtype=torch.float32)
    C0 = A @ A.T
    C0[0, 1] = float("nan")
    C0[2, 3] = float("inf")
    ev, evec = _safe_eigh_cov(C0)
    assert ev.dtype == torch.float64
    assert evec.dtype == torch.float64
    assert torch.isfinite(ev).all() and (ev >= 0.0).all()
    assert torch.isfinite(evec).all()

    P = compute_nullspace_projector(A @ A.T, nullspace_thresh=1e-2)
    assert P.dtype == torch.float32
    assert torch.allclose(P, P.T, atol=1e-5)
    assert torch.allclose(P @ P, P, atol=1e-4)


def test_build_value_masked_kl_mlp_db_multitoken_and_null_l2() -> None:
    """Verify kl_tail_tokens=8 and null_act_weight=0.08 work with null_anchor_texts and None."""
    from ccbg.benchmarks import AtomicFact
    from ccbg.operators import build_value_masked_kl_mlp_db

    model, tok = _make_gen_toy(seed=17, vocab_size=128, n_layers=6, d=16, d_ff=32)
    facts = [
        AtomicFact(
            entity="EntA",
            relation="city",
            value="Paris",
            world="new",
            paraphrases=("EntA is located in Paris.",),
            eval_prompt="Name the city for EntA.",
            distractors=("London",),
            train_qa_prompts=("Where is EntA located?",),
            cal_qa_prompts=("Which city holds EntA?",),
        )
    ]
    anchors = ["Background prose text discussing science and geography across regions."]
    for null_anc in (["Unstored question about UnknownEntity?"], None):
        cart = build_value_masked_kl_mlp_db(
            model,
            tok,
            facts,
            db_layers=[3, 4],
            anchor_texts=anchors,
            null_anchor_texts=null_anc,
            null_act_weight=0.08,
            kl_weight=4.0,
            kl_tail_tokens=8,
            arch="gate_up_down",
            rank=2,
            epochs=2,
            batch_size=2,
            seed=7,
        )
        assert cart.metadata["kl_tail_tokens"] == 8
        assert cart.metadata["null_act_weight"] == 0.08
        for _li, _pr, dw in cart.iter_proj_deltas():
            assert torch.isfinite(dw).all()
