"""Regression tests for scripts/run_exp12_eliminate_cot_bus.py 2-pass Bus candidates & docs."""
from __future__ import annotations

import importlib.util
import inspect
import sys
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


def test_exp12_2pass_bus_candidates_match_canonical_worlds() -> None:
    mod = _load_exp12_module()
    leagues, banners = mod._get_2pass_bus_candidates()
    assert leagues == list(_LEAGUE_A) + list(_LEAGUE_B)
    assert banners == list(_BANNER_A) + list(_BANNER_B)
    assert "Equinox" in leagues and "violet" in banners
    assert "Horizon" not in leagues and "indigo" not in banners

    src = inspect.getsource(mod._eval_cot_bus_2pass_bidir)
    assert "_get_2pass_bus_candidates()" in src
    assert "Horizon" not in src
    assert "indigo" not in src


def test_exp12_2pass_bus_docstring_and_greedy_companion() -> None:
    mod = _load_exp12_module()
    doc = inspect.getdoc(mod._eval_cot_bus_2pass_bidir) or ""
    assert "6-way candidate log-prob" in doc
    assert "oracle-template MCQ" in doc
    assert "NOT free-form greedy" in doc
    assert "strict greedy" not in doc.lower()

    # Smoke-test companion free-form greedy 2-pass Bus evaluator on toy model
    torch.manual_seed(0)
    bench = build_all_benchmarks()
    wA = {"facts": bench["W_synth"]["A"]["facts"][:2], "comp_eval": bench["W_synth"]["A"]["comp_eval"][:2]}
    wB = {"facts": bench["W_synth"]["B"]["facts"][:2], "comp_eval": bench["W_synth"]["B"]["comp_eval"][:2]}
    model = _ToyCausalLM(vocab_size=128, n_layers=4, d=16, d_ff=32)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=128)
    empty_cart = DBCartridge(
        name="empty", method="zero", layers=[1], deltas={1: torch.zeros(16, 32)}, metadata={}
    )
    flip, ms_q = mod._eval_cot_bus_2pass_greedy_bidir(
        model, tok, empty_cart, empty_cart, wA, wB, max_new_tokens=3
    )
    assert 0.0 <= flip <= 1.0
    assert ms_q >= 0.0
