"""Unit tests for portable rcore.env cache/device handling and multi-machine onboarding assets."""
from __future__ import annotations

import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.env import configure_cpu_env, resolve_cache_root, resolve_hf_home


def test_env_respects_custom_cache_and_hf_home(monkeypatch, tmp_path: Path) -> None:
    custom_cache = tmp_path / "rc-cache"
    custom_hf = tmp_path / "custom-hf"
    monkeypatch.setenv("RCORE_CACHE_ROOT", str(custom_cache))
    monkeypatch.delenv("HF_HOME", raising=False)
    assert resolve_cache_root() == custom_cache
    assert resolve_hf_home() == custom_cache / "hf"

    monkeypatch.setenv("HF_HOME", str(custom_hf))
    assert resolve_hf_home() == custom_hf

    dev = configure_cpu_env(num_threads=2, device="cpu")
    assert dev == "cpu"
    assert Path(os.environ["HF_HOME"]) == custom_hf
    assert custom_hf.exists()


def test_pyproject_toml_valid_and_has_core_deps() -> None:
    pyproject = ROOT / "pyproject.toml"
    assert pyproject.exists(), "pyproject.toml must exist for uv bootstrap"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    deps = [d.lower() for d in data["project"]["dependencies"]]
    for required in ("torch", "transformers", "numpy", "scipy", "scikit-learn", "matplotlib"):
        assert any(d.startswith(required) for d in deps), f"Missing dependency: {required}"
    dev_deps = [d.lower() for d in data["project"]["optional-dependencies"]["dev"]]
    assert any(d.startswith("pytest") for d in dev_deps)


def test_join_swarm_worker_script_syntax_and_dry_run() -> None:
    script = ROOT / "scripts" / "join_swarm_worker.sh"
    assert script.exists(), "scripts/join_swarm_worker.sh must exist"
    mode = script.stat().st_mode
    assert bool(mode & stat.S_IXUSR), "scripts/join_swarm_worker.sh must be executable"

    # Syntax check
    res_syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert res_syntax.returncode == 0, f"bash -n failed: {res_syntax.stderr}"

    # --help check
    res_help = subprocess.run([str(script), "--help"], capture_output=True, text=True)
    assert res_help.returncode == 0
    assert "http://100.125.221.19:8787" in res_help.stdout

    # --dry-run check with clean remote-like environment (no inherited SWARM_* vars)
    clean_env = {k: v for k, v in os.environ.items() if not k.startswith("SWARM_")}
    res_dry = subprocess.run(
        [
            str(script),
            "--harness", "agy",
            "--backend", "cpu",
            "--agent-id", "test-dryrun-01",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        env=clean_env,
    )
    assert res_dry.returncode == 0, f"dry-run failed: {res_dry.stderr}"
    assert "http://100.125.221.19:8787" in res_dry.stdout
    assert "swarm/reasoning-core-blb-v3/test-dryrun-01" in res_dry.stdout
    assert "agent_register" in res_dry.stdout
    assert "swm_DRY_RUN_TOKEN" in res_dry.stdout


def test_multimachine_doc_contains_required_onboarding_sections() -> None:
    doc = ROOT / "docs" / "SWARM_MULTIMACHINE.md"
    assert doc.exists()
    text = doc.read_text(encoding="utf-8")
    for needle in (
        "http://100.125.221.19:8787",
        "agent_register",
        "/mcp/t/",
        "swarm/reasoning-core-blb-v3/",
        "HF_HOME",
        "pyproject.toml",
        "uv ",
        "CUDA",
        "ROCm",
        "MPS",
        "Antigravity",
        "Hermes",
    ):
        assert needle in text, f"Missing '{needle}' in docs/SWARM_MULTIMACHINE.md"
