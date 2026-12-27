"""Regression tests for scripts/run_exp12_eliminate_cot_bus.py 2-pass Bus candidates, bridge rules & greedy eval."""
from __future__ import annotations

import importlib.util
import inspect
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import _BANNER_A, _BANNER_B, _LEAGUE_A, _LEAGUE_B, build_all_benchmarks
from ccbg.operators import DBCartridge
from tests.test_library_and_splice import _NewlineAndSpecialToyTokenizer, _ToyCausalLM


def _load_exp12_module():
    path = ROOT / "scripts" / "run_exp12_eliminate_cot_bus.py"
    spec = importlib.util.spec_from_file_location("run_exp12_mod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exp12_2pass_bus_candidates_and_bridge_rules_match_canonical_worlds() -> None:
    mod = _load_exp12_module()
    leagues, banners = mod._get_2pass_bus_candidates()
    assert leagues == list(_LEAGUE_A) + list(_LEAGUE_B)
    assert banners == list(_BANNER_A) + list(_BANNER_B)
    assert "Equinox" in leagues and "violet" in banners
    assert "Horizon" not in leagues and "indigo" not in banners

    # Bridge dicts, rule texts, and leakage assertion cover every canonical World A/B value
    assert set(mod._LEAGUE_TO_TRIBUTE.keys()) == set(_LEAGUE_A) | set(_LEAGUE_B)
    assert set(mod._BANNER_TO_CREST.keys()) == set(_BANNER_A) | set(_BANNER_B)
    assert "Horizon" not in mod._TRIBUTE_RULE_TEXT and "Equinox" in mod._TRIBUTE_RULE_TEXT
    assert "indigo" not in mod._CREST_RULE_TEXT and "violet" in mod._CREST_RULE_TEXT
    assert "an indigo banner" not in mod._CREST_RULE_TEXT and "a violet banner" in mod._CREST_RULE_TEXT
    mod._assert_zero_bridge_leakage()

    # All 24 World-B facts must produce bridge training examples (none silently skipped)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=128)
    bench = build_all_benchmarks()
    ex_a = mod._build_bridge_examples(tok, bench["W_synth"]["A"]["facts"])
    ex_b = mod._build_bridge_examples(tok, bench["W_synth"]["B"]["facts"])
    assert len(ex_a) == len(bench["W_synth"]["A"]["facts"]) == 24
    assert len(ex_b) == len(bench["W_synth"]["B"]["facts"]) == 24

    src = inspect.getsource(mod._eval_cot_bus_2pass_bidir)
    assert "_get_2pass_bus_candidates()" in src
    assert "Horizon" not in src
    assert "indigo" not in src


def test_exp12_2pass_bus_docstring_and_greedy_companion(monkeypatch) -> None:
    mod = _load_exp12_module()
    doc = inspect.getdoc(mod._eval_cot_bus_2pass_bidir) or ""
    assert "6-way candidate log-prob" in doc
    assert "oracle-template MCQ" in doc
    assert "NOT free-form greedy" in doc
    assert "strict greedy" not in doc.lower()

    # Smoke-test companion free-form greedy 2-pass Bus evaluator on toy model (incl. list eos_token_id)
    torch.manual_seed(0)
    bench = build_all_benchmarks()
    wA = {"facts": bench["W_synth"]["A"]["facts"][:2], "comp_eval": bench["W_synth"]["A"]["comp_eval"][:2]}
    wB = {"facts": bench["W_synth"]["B"]["facts"][:2], "comp_eval": bench["W_synth"]["B"]["comp_eval"][:2]}
    model = _ToyCausalLM(vocab_size=128, n_layers=4, d=16, d_ff=32)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=128)
    tok.eos_token_id = [2, 3]  # verify defensive list handling in _greedy_decode_short
    empty_cart = DBCartridge(
        name="empty", method="zero", layers=[1], deltas={1: torch.zeros(16, 32)}, metadata={}
    )
    flip, ms_q = mod._eval_cot_bus_2pass_greedy_bidir(
        model, tok, empty_cart, empty_cart, wA, wB, max_new_tokens=3
    )
    assert 0.0 <= flip <= 1.0
    assert ms_q >= 0.0

    # Deterministic handoff test: Pass-1 -> Pass-2 prompt handoff, punctuation stripping, empty Pass-1
    seen_pass2_prompts = []
    mounted = {"cart": None}

    @contextmanager
    def _fake_transplant(_m, cart, scale=1.0):
        mounted["cart"] = cart.name
        try:
            yield
        finally:
            mounted["cart"] = None

    def _fake_decode(_m, _t, prompt: str, max_new_tokens: int = 8) -> str:
        if mounted["cart"] is not None:
            # Pass 1: return punctuated fact for item 0, empty string for item 1
            if prompt == wA["facts"][0].eval_prompt:
                val = wA["facts"][0].value if mounted["cart"] == "A" else wB["facts"][0].value
                return f"{val}."
            return "   !!!"
        # Pass 2: verify retrieved value handed off cleanly & cartridge is detached
        seen_pass2_prompts.append((prompt, mounted["cart"]))
        ent0 = wA["facts"][0].entity
        if f"{ent0} is a city in the {wA['facts'][0].value} league, so it uses" in prompt:
            return f"{wA['comp_eval'][0].target},"
        if f"{ent0} is a city in the {wB['facts'][0].value} league, so it uses" in prompt:
            return f"{wB['comp_eval'][0].target}."
        return "wrong"

    monkeypatch.setattr(mod, "transplant_db", _fake_transplant)
    monkeypatch.setattr(mod, "_greedy_decode_short", _fake_decode)
    cart_a = DBCartridge(name="A", method="zero", layers=[1], deltas={1: torch.zeros(16, 32)}, metadata={})
    cart_b = DBCartridge(name="B", method="zero", layers=[1], deltas={1: torch.zeros(16, 32)}, metadata={})

    # Item 0 flips cleanly (1), item 1 gets empty Pass 1 and misses (0) -> 0.5
    flip_half, _ = mod._eval_cot_bus_2pass_greedy_bidir(model, tok, cart_a, cart_b, wA, wB)
    assert flip_half == 0.5
    assert all(m is None for _, m in seen_pass2_prompts)
    assert wA["facts"][0].value in seen_pass2_prompts[0][0]
    assert wB["facts"][0].value in seen_pass2_prompts[2][0]

    # Single-item exact 1.0 vs 0.0 cases
    wA1 = {"facts": wA["facts"][:1], "comp_eval": wA["comp_eval"][:1]}
    wB1 = {"facts": wB["facts"][:1], "comp_eval": wB["comp_eval"][:1]}
    flip_one, _ = mod._eval_cot_bus_2pass_greedy_bidir(model, tok, cart_a, cart_b, wA1, wB1)
    assert flip_one == 1.0

    wA_empty = {"facts": wA["facts"][1:2], "comp_eval": wA["comp_eval"][1:2]}
    wB_empty = {"facts": wB["facts"][1:2], "comp_eval": wB["comp_eval"][1:2]}
    flip_zero, _ = mod._eval_cot_bus_2pass_greedy_bidir(model, tok, cart_a, cart_b, wA_empty, wB_empty)
    assert flip_zero == 0.0
