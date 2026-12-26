"""Offline CPU unit & JSON-validity tests for the Google Colab GPU runner & Drive sync CLI."""
from __future__ import annotations

import ast
import json
import tarfile
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import colab_sync


def test_notebook_is_valid_nbformat_and_compiles_cleanly() -> None:
    nb_path = ROOT / "colab" / colab_sync.WORKER_NB
    assert nb_path.is_file(), f"Missing Colab notebook: {nb_path}"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5

    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    md_cells = [c for c in nb["cells"] if c.get("cell_type") == "markdown"]
    assert len(code_cells) >= 4
    assert len(md_cells) >= 1

    all_code = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        assert src.strip(), f"Code cell {idx} is empty"
        # Every code cell must parse cleanly as valid Python syntax.
        ast.parse(src, filename=f"{colab_sync.WORKER_NB}#cell{idx}")
        all_code.append(src)

    combined = "\n".join(all_code)
    for required_token in (
        "reasoning-core-colab",
        "/root/.cache/huggingface",
        "base/code.tar.gz",
        "jobs/pending",
        "AUTO_DISCONNECT",
        "runtime.unassign()",
        "run_exp06_v2_circuit_library_atlas.py",
        "run_exp07_v2_spliced_db_uncertainty.py",
        "run_exp08_micro_jev.py",
    ):
        assert required_token in combined, f"Missing {required_token!r} in notebook code"


def test_colab_readme_documents_drive_queue_and_presets() -> None:
    readme = ROOT / "colab" / "README.md"
    assert readme.is_file()
    text = readme.read_text(encoding="utf-8")
    for needle in (
        "MyDrive/reasoning-core-colab/",
        "base/code.tar.gz",
        "/root/.cache/huggingface",
        "scripts/colab_sync.py",
        "run_reasoning_core_colab.ipynb",
        "t6-smollm17b",
        "t7-qwen3b-exp06",
        "t7-llama32-1b-exp06",
        "t7-gemma2-2b-exp06",
        "HF_TOKEN",
        "AUTO_DISCONNECT",
    ):
        assert needle in text, f"Missing {needle!r} in colab/README.md"


def test_pack_code_tarball_is_lightweight_and_excludes_weights_and_reports(tmp_path: Path) -> None:
    out_tar = tmp_path / "code.tar.gz"
    info = colab_sync.pack_code_tarball(out_tar, repo_root=ROOT)

    assert out_tar.is_file()
    assert info["files"] >= 15
    # Lightweight source tarball should easily stay under 2 MB (actual ~150 KB).
    assert info["bytes"] < 2 * 1024 * 1024
    assert len(info["sha256"]) == 64

    with tarfile.open(out_tar, "r:gz") as tf:
        names = tf.getnames()

    assert "pyproject.toml" in names
    assert "rcore/env.py" in names
    assert "scripts/run_exp06_v2_circuit_library_atlas.py" in names
    assert "scripts/run_exp07_v2_spliced_db_uncertainty.py" in names
    assert "scripts/run_exp08_micro_jev.py" in names

    # Must never pack reports, caches, bytecode, or weight files.
    for name in names:
        assert not name.startswith("reports/"), f"Unexpected reports file packed: {name}"
        assert "__pycache__" not in name, f"Unexpected __pycache__ packed: {name}"
        assert not name.endswith((".pyc", ".safetensors", ".pt", ".bin", ".gguf")), (
            f"Unexpected binary/weight packed: {name}"
        )


def test_job_spec_and_command_builder_for_all_experiments() -> None:
    for preset_name, preset in colab_sync.PRESETS.items():
        job = colab_sync.build_job_spec(
            experiment=preset["experiment"],
            model=preset["model"],
            tag=preset["tag"],
            dtype=preset["dtype"],
        )
        cmd = colab_sync.build_experiment_command(job, python_exe="python3")
        assert cmd[0] == "python3"
        assert cmd[1] == "-u"
        assert (ROOT / cmd[2]).is_file(), f"Preset {preset_name} points to missing script {cmd[2]}"
        assert "--model" in cmd and preset["model"] in cmd
        assert "--tag" in cmd and preset["tag"] in cmd

        if preset["experiment"] == "exp08":
            # run_exp08_micro_jev.py uses RCORE_DEVICE env var and does not accept --device/--dtype
            assert "--device" not in cmd
            assert "--dtype" not in cmd
        else:
            assert "--device" in cmd
            assert "--dtype" in cmd

        assert len(job["expected_outputs"]) == 2
        assert job["expected_outputs"][0].endswith(".json")
        assert job["expected_outputs"][1].endswith(".png")

    assert colab_sync.sanitize_tag("Qwen/Qwen2.5-3B-Instruct") == "qwen2p5_3b"
    assert colab_sync.sanitize_tag("google/gemma-2-2b-it") == "gemma_2_2b"


def test_local_backend_end_to_end_push_submit_status_wait_pull(tmp_path: Path) -> None:
    mock_drive = tmp_path / "MyDrive"
    local_reports_out = tmp_path / "pulled_reports"
    common_args = [
        "--backend", "local",
        "--local-drive-dir", str(mock_drive),
        "--drive-dir", "reasoning-core-colab",
    ]

    # 1. setup
    assert colab_sync.main([*common_args, "setup"]) == 0
    drive_root = mock_drive / "reasoning-core-colab"
    for sub in ("base", "runs", "jobs/pending", "jobs/backfill", "jobs/running", "jobs/done", "jobs/failed"):
        assert (drive_root / sub).is_dir()

    # 2. push notebook + lightweight code tarball
    assert colab_sync.main([*common_args, "push"]) == 0
    assert (drive_root / colab_sync.WORKER_NB).is_file()
    assert (drive_root / "base" / "code.tar.gz").is_file()

    # 3. submit preset job (t6 SmolLM2-1.7B)
    assert colab_sync.main([*common_args, "submit", "--preset", "t6-smollm17b"]) == 0
    pending_job = drive_root / "jobs" / "pending" / "exp07_v2-smollm2_1p7b.json"
    assert pending_job.is_file()
    job_data = json.loads(pending_job.read_text(encoding="utf-8"))
    assert job_data["model"] == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert job_data["tag"] == "smollm2_1p7b"
    assert job_data["experiment"] == "exp07_v2"
    assert "code_sha256" in job_data

    # 4. Simulate Colab worker completing the job and writing verified JSON + PNG reports
    run_dir = drive_root / "runs" / "exp07_v2-smollm2_1p7b"
    (run_dir / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    (run_dir / "reports" / "artifacts" / "heavy").mkdir(parents=True, exist_ok=True)
    (run_dir / "reports" / "exp07_v2_smollm2_1p7b.json").write_text(
        json.dumps({"model": job_data["model"], "ok": True}, indent=2),
        encoding="utf-8",
    )
    (run_dir / "reports" / "figures" / "exp07_v2_smollm2_1p7b.png").write_bytes(
        colab_sync.PNG_MAGIC + b"\x00" * 128
    )
    (run_dir / "reports" / "artifacts" / "heavy" / "weights.pt").write_bytes(b"skip-me")
    (run_dir / "status.json").write_text(
        json.dumps({"state": "done", "elapsed_s": 42.5, "gpu": "NVIDIA L4"}),
        encoding="utf-8",
    )
    (run_dir / "runner.log").write_text("line 1\nSaved reports/exp07_v2_smollm2_1p7b.json\n", encoding="utf-8")

    job_data["duration_s"] = 42.5
    done_job = drive_root / "jobs" / "done" / "exp07_v2-smollm2_1p7b.json"
    done_job.write_text(json.dumps(job_data, indent=2), encoding="utf-8")
    pending_job.unlink()

    # 5. status + wait --pull
    assert colab_sync.main([*common_args, "status", "--run", "exp07_v2-smollm2_1p7b"]) == 0
    assert colab_sync.main([
        *common_args,
        "wait",
        "--job-id", "exp07_v2-smollm2_1p7b",
        "--interval", "0.05",
        "--timeout", "5",
        "--pull",
        "--dest", str(local_reports_out),
        "--with-logs",
    ]) == 0

    pulled_json = local_reports_out / "exp07_v2_smollm2_1p7b.json"
    pulled_png = local_reports_out / "figures" / "exp07_v2_smollm2_1p7b.png"
    assert pulled_json.is_file()
    assert json.loads(pulled_json.read_text(encoding="utf-8"))["ok"] is True
    assert pulled_png.is_file()
    assert pulled_png.read_bytes().startswith(colab_sync.PNG_MAGIC)
    # Heavy artifacts are skipped by default
    assert not (local_reports_out / "artifacts" / "heavy" / "weights.pt").exists()
    # Logs pulled when --with-logs is passed
    assert (local_reports_out / "colab_logs" / "exp07_v2-smollm2_1p7b" / "runner.log").is_file()


def test_pull_rejects_corrupted_json_or_png(tmp_path: Path) -> None:
    mock_drive = tmp_path / "MyDrive"
    dest = tmp_path / "pulled"
    run_reports = mock_drive / "reasoning-core-colab" / "runs" / "bad-run" / "reports"
    (run_reports / "figures").mkdir(parents=True, exist_ok=True)
    (run_reports / "exp07_v2_bad.json").write_text("{truncated json", encoding="utf-8")
    (run_reports / "figures" / "exp07_v2_bad.png").write_bytes(b"NOT_A_PNG")

    rc = colab_sync.main([
        "--backend", "local",
        "--local-drive-dir", str(mock_drive),
        "--drive-dir", "reasoning-core-colab",
        "pull",
        "--run", "bad-run",
        "--dest", str(dest),
    ])
    assert rc == 1


def test_presets_cli_and_pack_cli(tmp_path: Path) -> None:
    assert colab_sync.main(["presets"]) == 0
    out_tar = tmp_path / "cli_code.tar.gz"
    assert colab_sync.main(["pack", "--out", str(out_tar)]) == 0
    assert out_tar.is_file() and out_tar.stat().st_size > 1000
