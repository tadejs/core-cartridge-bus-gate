"""CPU-only tests for ccbg.exp_common (stdlib only; no torch or GPU required)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest

from ccbg import exp_common


def test_importing_exp_common_does_not_import_torch():
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, ccbg.exp_common; assert 'torch' not in sys.modules"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_make_exp_parser_defaults_and_flags():
    ap = exp_common.make_exp_parser("Demo exp", default_recipe="canonical", default_out="reports/demo.json")
    args = ap.parse_args([])
    assert args.model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert args.dtype == "bfloat16"
    assert args.device == "auto"
    assert args.out == "reports/demo.json"
    assert args.smoke is False
    assert args.skip_existing is False
    assert args.seed is None
    assert args.recipe == "canonical"

    parsed = ap.parse_args(["--model", "local/m", "--smoke", "--skip-existing", "--seed", "42", "--rank", "8"])
    assert parsed.model == "local/m"
    assert parsed.smoke is True
    assert parsed.skip_existing is True
    assert parsed.seed == 42
    assert parsed.rank == 8


def test_resolve_exp_config_is_json_serialisable():
    ap = exp_common.make_exp_parser("Demo")
    args = ap.parse_args(["--smoke", "--seed", "99", "--rank", "6"])
    cfg = exp_common.resolve_exp_config(args)
    assert cfg["smoke"] is True
    assert cfg["seed"] == 99
    assert cfg["recipe"]["name"] == "canonical"
    assert cfg["recipe"]["overrides"] == {"seed": 99, "rank": 6}
    assert json.loads(json.dumps(cfg)) == cfg


def test_resolve_exp_config_inherits_recipe_seed():
    ap = exp_common.make_exp_parser("Demo")
    args = ap.parse_args([])
    cfg = exp_common.resolve_exp_config(args)
    assert cfg["seed"] == cfg["recipe"]["resolved"]["seed"]
    assert cfg["recipe"]["overrides"] == {}


def test_make_result_header_with_extra_and_git_fallback(monkeypatch):
    ap = exp_common.make_exp_parser("Demo")
    args = ap.parse_args(["--smoke"])

    def _boom(*_a, **_kw):
        raise OSError("git missing")

    monkeypatch.setattr(exp_common.subprocess, "run", _boom)
    hdr = exp_common.make_result_header("exp99_demo", args, extra={"notes": "ok"})
    assert hdr["experiment"] == "exp99_demo"
    assert hdr["git_sha"] == "unknown"
    assert isinstance(hdr["timestamp_utc"], str) and "T" in hdr["timestamp_utc"]
    assert hdr["config"]["recipe"] == hdr["recipe"]
    assert hdr["notes"] == "ok"
    assert json.loads(json.dumps(hdr)) == hdr


def test_save_json_atomic_creates_parents_and_overwrites(tmp_path: Path):
    target = tmp_path / "nested" / "dir" / "out.json"
    returned = exp_common.save_json_atomic(target, {"a": 1})
    assert returned == target
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1}

    exp_common.save_json_atomic(target, {"a": 2, "b": [1, 2]})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 2, "b": [1, 2]}
    # No stray temp files left behind
    assert [p.name for p in target.parent.iterdir()] == ["out.json"]


def test_save_json_atomic_cleans_up_on_serialization_error(tmp_path: Path):
    target = tmp_path / "bad.json"
    with pytest.raises(TypeError):
        exp_common.save_json_atomic(target, {"bad": object()})
    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_load_checkpoint_json(tmp_path: Path):
    target = tmp_path / "ckpt.json"
    assert exp_common.load_checkpoint_json(target, skip_existing=True) == {}
    assert exp_common.load_checkpoint_json(target, skip_existing=False) == {}

    exp_common.save_json_atomic(target, {"done": ["arm1"]})
    assert exp_common.load_checkpoint_json(target, skip_existing=False) == {}
    assert exp_common.load_checkpoint_json(target, skip_existing=True) == {"done": ["arm1"]}


def test_smoke_limit():
    assert exp_common.smoke_limit(100, argparse.Namespace(smoke=True)) == 8
    assert exp_common.smoke_limit(3, argparse.Namespace(smoke=True)) == 3
    assert exp_common.smoke_limit(100, argparse.Namespace(smoke=True), cap=5) == 5
    assert exp_common.smoke_limit(100, argparse.Namespace(smoke=False)) == 100
    assert exp_common.smoke_limit(100, argparse.Namespace()) == 100
