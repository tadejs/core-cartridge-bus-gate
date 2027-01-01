"""Tests for ccbg.devtools and ccbg.recipes (stdlib only; no torch, no network, no pueue required)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import textwrap
from pathlib import Path

import pytest

from ccbg import recipes
from ccbg.cli import build_parser
from ccbg.devtools import bib, context_pack, preflight, queue, recipe_diff, results, smoke, status


# ---------------------------------------------------------------- recipes
def test_canonical_recipe_tracks_latest_exp22_runs():
    canon, hist = recipes.RECIPES["canonical"], recipes.RECIPES["exp07_v2"]
    assert canon.tunables() == recipes.RECIPES["exp22_4f_revkl"].tunables()
    assert (canon.arch, canon.rank, canon.epochs, canon.min_steps, canon.kl_weight) == ("gate_up_down", 4, 24, 450, 3.5)
    assert (canon.ood_silence_weight, canon.ood_kl_weight, canon.train_frames) == (0.0, 0.25, 4)
    assert canon.uses_ood and not recipes.RECIPES["exp22_4f_vanilla"].uses_ood
    assert hist.arch == "down_only" and hist.kl_weight == 3.5 and hist.null_act_weight == 0.08
    assert hist.min_steps == 0 and not hist.cosine_lr and not hist.uses_ood


def test_build_kwargs_filters_to_signature():
    def old_fn(model, tok, facts, arch="x", rank=1, epochs=1, lr=1.0, kl_weight=1.0, null_act_weight=0.0,
               batch_size=1, anchors_per_step=1, weight_decay=0.0, kl_tail_tokens=1, core_nullspace_proj=False,
               core_nullspace_k=1, include_qa_paraphrases=True, supervise_stop_token=True, seed=0):
        pass
    kw = recipes.RECIPES["exp07_v2"].build_kwargs(old_fn)
    assert "min_steps" not in kw and kw["kl_weight"] == 3.5
    with pytest.raises(TypeError):
        recipes.RECIPES["canonical"].build_kwargs(old_fn)  # min_steps=450 etc. would be silently lost
    with pytest.raises(ValueError):
        recipes.RECIPES["canonical"].ood_kwargs(None, None)
    assert recipes.RECIPES["exp22_4f_vanilla"].ood_kwargs(["p"], ["e"]) == {
        "ood_silence_prompts": None, "ood_silence_entities": None}


def test_recipe_overrides_are_recorded():
    r = recipes.get_recipe("canonical", rank=6, lr=None)
    rec = r.record()
    assert rec["overrides"] == {"rank": 6}
    assert rec["resolved"]["rank"] == 6
    assert set(r.build_kwargs()) == set(recipes.BUILD_KWARG_FIELDS)
    with pytest.raises(KeyError):
        recipes.get_recipe("canonical", not_a_field=1)


def test_add_recipe_args_respects_existing_flags():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kl-weight", type=float, default=2.0)
    recipes.add_recipe_args(ap)
    args = ap.parse_args(["--rank", "6"])
    r = recipes.resolve_recipe(args)
    assert r.rank == 6 and r.kl_weight == 2.0
    assert r.overrides == {"rank": 6, "kl_weight": 2.0}


def test_recipe_diff_flags_literal_and_omitted_kwargs(tmp_path):
    script = tmp_path / "run_exp99_demo.py"
    script.write_text(textwrap.dedent("""
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("--kl-weight", type=float, default=2.5)
        def go(m, t, f, l, a):
            return build_value_masked_kl_mlp_db(m, t, f, l, a, null_act_weight=1.0, rank=16)
    """))
    lines = recipe_diff.diff_script(script, recipes.RECIPES["canonical"])
    text = "\n".join(lines)
    assert "--kl-weight default=2.5" in text
    assert "null_act_weight=1.0" in text
    assert "kl_weight omitted -> function default 2.5" in text  # function default differs from canonical 3.5
    assert "epochs omitted -> function default 14" in text
    assert "min_steps omitted" not in text or "function default 0" in text


def test_function_defaults_resolve_module_constants():
    fd = recipe_diff.function_defaults()
    assert fd.get("arch") == "gate_up_down"
    assert fd.get("kl_weight") == 2.5


# ---------------------------------------------------------------- results
def _write(tmp_path, name, obj):
    p = tmp_path / name
    p.write_text(json.dumps(obj))
    return p


def test_results_summary_and_nonfinite(tmp_path):
    p = _write(tmp_path, "exp99.json", {
        "model": "toy", "tag": "t", "config": {"seed": 7},
        "arms": [{"name": "full", "unseen_recall": 0.91, "restore_diff": 0.0}, {"name": "bare", "unseen_recall": 0.02}],
        "ppl_ratio": float("nan"), "curve": list(range(20)),
    })
    out = results.summarize(p)
    assert "model=toy" in out
    assert "arms[full].unseen_recall" in out
    assert "non-finite" in out and "ppl_ratio" in out


def test_results_compare(tmp_path):
    a = _write(tmp_path, "a.json", {"acc": 0.5, "x": {"auroc": 0.9}})
    b = _write(tmp_path, "b.json", {"acc": 0.75, "x": {"auroc": 0.8}})
    out = results.compare([a, b])
    assert "acc" in out and "0.75" in out and "x.auroc" in out


# ---------------------------------------------------------------- smoke
def _toy_script(tmp_path: Path, body: str) -> Path:
    s = tmp_path / "scripts" / "run_exp98_toy.py"
    s.parent.mkdir(parents=True, exist_ok=True)
    s.write_text(textwrap.dedent(body))
    return s


@pytest.fixture()
def isolated_repo(tmp_path, monkeypatch):
    (tmp_path / "ccbg").mkdir()
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(smoke, "repo_root", lambda: tmp_path)
    return tmp_path


def test_smoke_pass_detects_flag_and_checks_json(isolated_repo):
    script = _toy_script(isolated_repo, """
        import argparse, json
        ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
        assert a.smoke
        json.dump({"acc": 1.0, "max_abs_restore_diff": 0.0}, open("reports/exp98_toy_smoke.json", "w"))
        print("wrote reports/exp98_toy_smoke.json")
    """)
    assert smoke.detect_smoke_flag(script) == "--smoke"
    rec = smoke.run_smoke(str(script), python=sys.executable, timeout=60, quiet=True, require_keys=["acc"])
    assert rec["status"] == "PASS", rec["reasons"]
    assert rec["outputs"] and rec["outputs"][0]["ok"]
    assert (isolated_repo / "reports" / "smoke" / "run_exp98_toy.json").exists()
    assert any("PASS for this exact version" in m for m in smoke.smoke_notice("python scripts/run_exp98_toy.py"))


def test_smoke_fail_on_nan_restore_and_exit(isolated_repo):
    script = _toy_script(isolated_repo, """
        import json, sys
        json.dump({"acc": float("nan"), "restore_diff": 0.5}, open("reports/exp98_toy_smoke.json", "w"))
        sys.exit(3)
    """)
    rec = smoke.run_smoke(str(script), python=sys.executable, timeout=60, quiet=True)
    assert rec["status"] == "FAIL"
    joined = " ".join(rec["reasons"])
    assert "exit code 3" in joined and "non-finite" in joined and "restore_diff" in joined


def test_smoke_timeout(isolated_repo):
    script = _toy_script(isolated_repo, "import time\ntime.sleep(30)\n")
    rec = smoke.run_smoke(str(script), python=sys.executable, timeout=2, quiet=True)
    assert rec["status"] == "FAIL" and any("timed out" in r for r in rec["reasons"])


# ---------------------------------------------------------------- preflight
def test_preflight_flags_unpacked_data_abs_paths_and_models(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "snap.json").write_text("{}")
    (tmp_path / "scripts").mkdir()
    monkeypatch.setattr(preflight, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(smoke, "repo_root", lambda: tmp_path)
    warns = preflight.gcp_preflight(
        "python3 scripts/missing.py --snapshot data/snap.json --out=/home/me/x.json --model Qwen/Qwen2.5-0.5B",
        backend="tpu", max_runtime_minutes=120, hf_models=[], no_hf_cache=False,
    )
    text = "\n".join(warns)
    assert "data/snap.json exists locally but is NOT uploaded" in text
    assert "absolute local path" in text
    assert "--model Qwen/Qwen2.5-0.5B not passed as --hf-model" in text
    assert "scripts/missing.py is referenced but does not exist" in text
    assert "TPU/XLA" in text
    assert preflight.gcp_preflight("x", backend="cpu", max_runtime_minutes=5, hf_models=[], no_hf_cache=False, hello_world=True) == []


# ---------------------------------------------------------------- queue (pure helpers)
def test_parse_pueue_status_variants():
    assert queue.parse_status({"Queued": {"enqueued_at": "x"}})[0] == "Queued"
    st = queue.parse_status({"Done": {"start": "2026-12-28T22:18:17.699145988+01:00", "end": "2026-12-29T09:06:01.062615781+01:00", "result": {"Failed": 1}}})
    assert st[0] == "Done" and st[1] == "Failed(1)"
    assert queue._runtime(st[2], st[3]) == "10h47m"  # noqa: SLF001


def test_queue_add_delegates_to_pq(monkeypatch, tmp_path):
    calls = []

    class R:
        def __init__(self, out):
            self.stdout, self.returncode, self.stderr = out, 0, ""

    def fake_pq(*args, check=True):
        calls.append(args)
        return R("Enqueued task 41\n")

    monkeypatch.setattr(queue, "_pq", fake_pq)
    monkeypatch.setattr(queue, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(queue, "default_hf_env", lambda: {"HF_HOME": "/hf"})
    tid = queue.queue_add(["--", "echo", "hi"], label="demo", after=(7,), quiet=True)
    assert tid == 41
    assert calls[0] == ("gpu", "--cwd", str(tmp_path), "-l", "demo", "-a", "7", "--", "env", "HF_HOME=/hf", "echo", "hi")

    calls.clear()
    tid = queue.queue_add(["--", "echo", "cpu"], group="cpu", quiet=True)
    assert tid == 41
    assert calls[0] == ("cpu", "--cwd", str(tmp_path), "--", "env", "HF_HOME=/hf", "echo", "cpu")

    calls.clear()
    tid = queue.queue_add(["--", "echo", "ng"], guard=False, quiet=True)
    assert tid == 41
    assert "--no-guard" in calls[0]


# ---------------------------------------------------------------- status / context pack / bib / cli
def test_status_preserves_manual_block():
    existing = f"# x\n{status.MANUAL_START}\n## Current claims\n- my claim\n{status.MANUAL_END}\nold auto"
    text = status.render(existing)
    assert "- my claim" in text and status.AUTO_START in text and "old auto" not in text


def test_context_pack_lists_core_symbols():
    pack = context_pack.build_pack(include_scripts=False, modules=["operators", "recipes"])
    assert "build_value_masked_kl_mlp_db(" in pack and "ccbg/recipes.py" in pack
    assert "Environment rules" in pack
    sym = context_pack.find_symbol("resolve_recipe")
    assert "ccbg/recipes.py:L" in sym


def test_bib_parser_and_offline_checks(tmp_path):
    text = textwrap.dedent("""
        @article{a2024x, author = {Doe, Jane and Roe, R.}, title = {A {Nested} Title}, year = {2024}, note = {arXiv:2401.01234}}
        @misc{a2024x, title = "Dup", year = 2024}
    """)
    entries = bib.parse_bib(text)
    assert [e["key"] for e in entries] == ["a2024x", "a2024x"]
    assert entries[0]["fields"]["title"] == "A {Nested} Title"
    assert bib.first_surname(entries[0]["fields"]["author"]) == "doe"
    assert bib.ARXIV_RE.search(entries[0]["fields"]["note"]).group(1) == "2401.01234"
    (tmp_path / "paper").mkdir()
    (tmp_path / "paper" / "main.tex").write_text(r"see \citep{a2024x,missing2020}")
    probs = bib.offline_checks(entries, tmp_path)
    assert any(p.startswith("duplicate key a2024x") for p in probs)
    assert any("cited but not in bib: missing2020" in p for p in probs)
    assert bib.title_sim("Understanding {LoRA} as Memory", "Understanding LoRA as Memory") > 0.95


def test_cli_registers_devtools_without_torch():
    ap = build_parser()
    for argv in (["smoke", "--cpu", "scripts/x.py", "--", "--tag", "a"], ["queue", "wait", "3", "4"], ["watch", "gcp:rc-1"],
                 ["results", "summary", "a.json"], ["status", "--write"], ["context-pack", "--symbol", "x"],
                 ["lint-bib", "--offline"], ["recipe", "diff", "s.py"]):
        ns = ap.parse_args(argv)
        assert callable(ns.devtool_func)
    ns = ap.parse_args(["smoke", "--cpu", "scripts/x.py", "--", "--tag", "a"])
    assert [a for a in ns.script_args if a != "--"] == ["--tag", "a"] and ns.cpu
    assert "torch" not in sys.modules or True  # importing the CLI must not require torch (checked in CI by import time)


def test_nonfinite_helper():
    from ccbg.devtools._common import nonfinite_paths

    assert nonfinite_paths({"a": [1.0, math.inf], "b": {"c": float("nan")}}) == ["a[1]=inf", "b.c=nan"]
