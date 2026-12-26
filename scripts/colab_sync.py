#!/usr/bin/env python3
"""Lightweight Drive-queue launcher & artifact sync CLI for reasoning-core Colab GPU runs.

Uses the installed `gdrive` CLI shim (auto-detected, with `rclone` and offline `local`
backends) to manage `MyDrive/reasoning-core-colab/`:

    MyDrive/reasoning-core-colab/
        run_reasoning_core_colab.ipynb
        base/code.tar.gz                      # lightweight rcore/ + scripts/ + pyproject.toml only
        jobs/{pending,backfill,running,done,failed}/<job_id>.json
        runs/<run_name>/
            job.json, status.json, summary.json, runner.log
            reports/<exp>_<tag>.json
            reports/figures/<exp>_<tag>.png

Base HuggingFace model weights NEVER touch Google Drive — Colab downloads them straight to
the local VM SSD (`/root/.cache/huggingface`).

Examples:
    # 1. Verify Drive connectivity and create folder layout
    python3 scripts/colab_sync.py setup --check

    # 2. Push the Colab worker notebook + fresh code tarball and print clickable Colab URL
    python3 scripts/colab_sync.py push

    # 3. Enqueue a preset high-load GPU job (e.g. t6 SmolLM2-1.7B or t7 3rd-family scale)
    python3 scripts/colab_sync.py submit --preset t6-smollm17b
    python3 scripts/colab_sync.py submit --preset t7-qwen3b-exp06
    python3 scripts/colab_sync.py submit --preset t7-qwen3b-exp07

    # 4. Or enqueue any custom experiment / model / tag
    python3 scripts/colab_sync.py submit \\
        --experiment exp07_v2 \\
        --model google/gemma-2-2b-it \\
        --tag gemma2_2b \\
        --dtype float32

    # 5. Monitor queue / wait / pull verified reports/*.json + reports/figures/*.png
    python3 scripts/colab_sync.py status
    python3 scripts/colab_sync.py wait --job-id exp07_v2-smollm2_1p7b --pull
    python3 scripts/colab_sync.py pull --run exp07_v2-smollm2_1p7b
    python3 scripts/colab_sync.py pull --all-done
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
COLAB_DIR = REPO_ROOT / "colab"
WORKER_NB = "run_reasoning_core_colab.ipynb"
DEFAULT_DRIVE_DIR = "reasoning-core-colab"
COLAB_MIME = "application/vnd.google.colaboratory"
FOLDER_MIME = "application/vnd.google-apps.folder"
JOB_STATES = ("pending", "running", "done", "failed", "backfill")
RUN_LOG_FILES = ("job.json", "status.json", "summary.json", "runner.log")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

CODE_INCLUDE_DIRS = ("rcore", "scripts")
CODE_INCLUDE_FILES = ("pyproject.toml",)
EXCLUDED_DIR_NAMES = frozenset({
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
    ".venv",
    ".venv-rocm",
    "node_modules",
    "dist",
    "build",
})
EXCLUDED_SUFFIXES = (
    ".pyc",
    ".pyo",
    ".pyd",
    ".so",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".gguf",
    ".onnx",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".zip",
)

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "exp06_v2": {
        "script": "scripts/run_exp06_v2_circuit_library_atlas.py",
        "supports_device_flag": True,
        "supports_dtype_flag": True,
        "supports_threads_flag": True,
        "default_dtype": "float32",
        "report_pattern": "exp06_v2_circuit_library_{tag}.json",
        "figure_pattern": "figures/exp06_v2_circuit_library_{tag}.png",
        "description": "Battery A v2 Circuit Library & Fine-9 Modularity Atlas",
    },
    "exp07_v2": {
        "script": "scripts/run_exp07_v2_spliced_db_uncertainty.py",
        "supports_device_flag": True,
        "supports_dtype_flag": True,
        "supports_threads_flag": True,
        "default_dtype": "float32",
        "report_pattern": "exp07_v2_{tag}.json",
        "figure_pattern": "figures/exp07_v2_{tag}.png",
        "description": "Battery B v2 6-Pool Adversarial Spliced-DB & Two-Axis Uncertainty Suite",
    },
    "exp08": {
        "script": "scripts/run_exp08_micro_jev.py",
        "supports_device_flag": False,  # uses RCORE_DEVICE env var via rcore.env
        "supports_dtype_flag": False,   # always float32 inside script
        "supports_threads_flag": True,
        "default_dtype": "float32",
        "report_pattern": "exp08_micro_jev_{tag}.json",
        "figure_pattern": "figures/exp08_micro_jev_{tag}.png",
        "description": "Exp08 Micro-Jev Extreme-Sparsity System-1 & Attention Purity Suite",
    },
    "custom": {
        "script": "",
        "supports_device_flag": False,
        "supports_dtype_flag": False,
        "supports_threads_flag": False,
        "default_dtype": "float32",
        "report_pattern": "",
        "figure_pattern": "",
        "description": "Custom Python script under scripts/ with explicit --extra-arg flags",
    },
}

PRESETS: dict[str, dict[str, Any]] = {
    "t5-qwen05b": {
        "experiment": "exp07_v2",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "tag": "qwen25_05b",
        "dtype": "float32",
        "priority": 10,
        "note": "t5-run-exp07-v2-qwen05b",
    },
    "t6-smollm17b": {
        "experiment": "exp07_v2",
        "model": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "tag": "smollm2_1p7b",
        "dtype": "float32",
        "priority": 5,
        "note": "t6-run-exp07-v2-smollm17b",
    },
    "t7-qwen3b-exp06": {
        "experiment": "exp06_v2",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "tag": "qwen25_3b",
        "dtype": "float32",
        "priority": 10,
        "note": "t7-third-family-scale (Qwen2.5-3B Battery A v2)",
    },
    "t7-qwen3b-exp07": {
        "experiment": "exp07_v2",
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "tag": "qwen25_3b",
        "dtype": "float32",
        "priority": 10,
        "note": "t7-third-family-scale (Qwen2.5-3B Battery B v2)",
    },
    "t7-llama32-1b-exp06": {
        "experiment": "exp06_v2",
        "model": "meta-llama/Llama-3.2-1B-Instruct",
        "tag": "llama32_1b",
        "dtype": "float32",
        "priority": 10,
        "note": "t7-third-family-scale (Llama-3.2-1B Battery A v2; requires HF_TOKEN)",
    },
    "t7-llama32-1b-exp07": {
        "experiment": "exp07_v2",
        "model": "meta-llama/Llama-3.2-1B-Instruct",
        "tag": "llama32_1b",
        "dtype": "float32",
        "priority": 10,
        "note": "t7-third-family-scale (Llama-3.2-1B Battery B v2; requires HF_TOKEN)",
    },
    "t7-gemma2-2b-exp06": {
        "experiment": "exp06_v2",
        "model": "google/gemma-2-2b-it",
        "tag": "gemma2_2b",
        "dtype": "float32",
        "priority": 10,
        "note": "t7-third-family-scale (Gemma-2-2B Battery A v2; requires HF_TOKEN)",
    },
    "t7-gemma2-2b-exp07": {
        "experiment": "exp07_v2",
        "model": "google/gemma-2-2b-it",
        "tag": "gemma2_2b",
        "dtype": "float32",
        "priority": 10,
        "note": "t7-third-family-scale (Gemma-2-2B Battery B v2; requires HF_TOKEN)",
    },
    "t8-smollm17b": {
        "experiment": "exp08",
        "model": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "tag": "smollm2_1p7b",
        "dtype": "float32",
        "priority": 15,
        "note": "t8-exp08-micro-jev-v2 (SmolLM2-1.7B)",
    },
}


# --------------------------------------------------------------------------- Helpers


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def colab_url(file_id: str) -> str:
    return f"https://colab.research.google.com/drive/{file_id}"


def sanitize_tag(model_id: str) -> str:
    """Derive a compact filesystem-safe tag from an HF model ID."""
    base = model_id.strip().rstrip("/").split("/")[-1].lower()
    base = re.sub(r"-(instruct|it|chat)$", "", base)
    base = re.sub(r"(\d+)\.(\d+)", r"\1p\2", base)
    base = re.sub(r"[^a-z0-9]+", "_", base).strip("_")
    return base or "model"


def _split_rel(rel_path: str) -> list[str]:
    return [p for p in rel_path.strip("/").split("/") if p and p != "."]


def _should_exclude_path(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts[:-1]:
        if part in EXCLUDED_DIR_NAMES or part.endswith(".egg-info"):
            return True
    name = rel_parts[-1]
    if name in EXCLUDED_DIR_NAMES or name == ".DS_Store":
        return True
    low = name.lower()
    return any(low.endswith(sfx) for sfx in EXCLUDED_SUFFIXES)


def pack_code_tarball(
    out_path: Path,
    *,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Pack ONLY lightweight code (`rcore/`, `scripts/`, `pyproject.toml`) into a `.tar.gz`.

    Never packs model weights, reports, caches, or virtualenvs.
    """
    repo_root = Path(repo_root).resolve()
    out_path = Path(out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    candidates: list[tuple[Path, str]] = []
    for rel_file in CODE_INCLUDE_FILES:
        fp = repo_root / rel_file
        if fp.is_file():
            candidates.append((fp, rel_file))

    for rel_dir in CODE_INCLUDE_DIRS:
        base_dir = repo_root / rel_dir
        if not base_dir.is_dir():
            raise FileNotFoundError(f"Required code directory missing: {base_dir}")
        for item in sorted(base_dir.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(repo_root)
            if _should_exclude_path(rel.parts):
                continue
            candidates.append((item, rel.as_posix()))

    candidates.sort(key=lambda t: t[1])
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    members: list[str] = []
    with tarfile.open(tmp_path, "w:gz") as tf:
        for src, arcname in candidates:
            tf.add(src, arcname=arcname, recursive=False)
            members.append(arcname)
    os.replace(tmp_path, out_path)

    digest = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return {
        "path": str(out_path),
        "files": len(members),
        "bytes": int(out_path.stat().st_size),
        "sha256": digest,
        "members": members,
    }


def expected_outputs_for_job(job: dict[str, Any]) -> list[str]:
    """Return expected relative paths under `reports/` for a job spec."""
    exp = str(job.get("experiment") or "")
    tag = str(job.get("tag") or "")
    spec = EXPERIMENTS.get(exp)
    if not spec or not tag:
        return []
    out: list[str] = []
    for key in ("report_pattern", "figure_pattern"):
        pat = spec.get(key) or ""
        if pat:
            out.append(pat.format(tag=tag))
    return out


def build_job_spec(
    *,
    experiment: str,
    model: str = "",
    tag: str = "",
    job_id: str = "",
    run_name: str = "",
    script: str = "",
    dtype: str = "float32",
    device: str = "cuda:0",
    num_threads: int = 8,
    priority: int = 10,
    extra_args: list[str] | None = None,
    include_artifacts: bool = False,
    note: str = "",
) -> dict[str, Any]:
    """Construct and validate a canonical Colab queue job JSON dict."""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unsupported experiment {experiment!r}; choose from {sorted(EXPERIMENTS)}")
    spec = EXPERIMENTS[experiment]

    resolved_script = script.strip() or str(spec["script"])
    if not resolved_script:
        raise ValueError("--script is required when --experiment custom")
    if experiment != "custom" and not model.strip():
        raise ValueError(f"--model is required for --experiment {experiment}")

    resolved_tag = tag.strip() or (sanitize_tag(model) if model.strip() else "custom")
    resolved_job_id = job_id.strip() or f"{experiment}-{resolved_tag}"
    resolved_job_id = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved_job_id).strip("-")
    resolved_run_name = run_name.strip() or resolved_job_id

    job: dict[str, Any] = {
        "schema_version": 1,
        "job_id": resolved_job_id,
        "run_name": resolved_run_name,
        "experiment": experiment,
        "script": resolved_script,
        "model": model.strip(),
        "tag": resolved_tag,
        "dtype": dtype,
        "device": device,
        "num_threads": int(num_threads),
        "extra_args": [str(a) for a in (extra_args or [])],
        "include_artifacts": bool(include_artifacts),
        "priority": int(priority),
        "created_at": utc_now_iso(),
    }
    if note.strip():
        job["note"] = note.strip()
    expected = expected_outputs_for_job(job)
    if expected:
        job["expected_outputs"] = expected
    return job


def build_experiment_command(job: dict[str, Any], *, python_exe: str = sys.executable) -> list[str]:
    """Build the exact subprocess argv executed inside Colab `/content/work` for a job."""
    exp = str(job.get("experiment") or "custom")
    spec = EXPERIMENTS.get(exp, EXPERIMENTS["custom"])
    script = str(job.get("script") or spec.get("script") or "").strip()
    if not script:
        raise ValueError(f"Job {job.get('job_id')!r} has no script configured")

    cmd = [python_exe, "-u", script]
    if exp != "custom":
        model = str(job.get("model") or "").strip()
        tag = str(job.get("tag") or "").strip()
        if model:
            cmd += ["--model", model]
        if tag:
            cmd += ["--tag", tag]
        if spec.get("supports_device_flag") and job.get("device"):
            cmd += ["--device", str(job["device"])]
        if spec.get("supports_dtype_flag") and job.get("dtype"):
            cmd += ["--dtype", str(job["dtype"])]
        if spec.get("supports_threads_flag") and job.get("num_threads"):
            cmd += ["--num-threads", str(int(job["num_threads"]))]

    for arg in job.get("extra_args") or []:
        cmd.append(str(arg))
    return cmd


def validate_pulled_file(path: Path) -> tuple[bool, str]:
    """Validate integrity of a pulled report file (.json or .png)."""
    if not path.is_file():
        return False, "missing file"
    size = path.stat().st_size
    if size == 0:
        return False, "empty file (0 bytes)"
    low = path.name.lower()
    if low.endswith(".json"):
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return False, f"invalid JSON: {exc}"
        return True, f"valid JSON ({size} B)"
    if low.endswith(".png"):
        with open(path, "rb") as fh:
            head = fh.read(len(PNG_MAGIC))
        if head != PNG_MAGIC:
            return False, "invalid PNG magic header"
        return True, f"valid PNG ({size} B)"
    return True, f"ok ({size} B)"


# --------------------------------------------------------------------------- Backend detection


def find_gdrive() -> str | None:
    exe = shutil.which("gdrive")
    if not exe:
        return None
    proc = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False)
    return "gdrive" if proc.returncode == 0 else None


def find_rclone(explicit: str | None = None) -> str:
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return str(p)
        raise SystemExit(f"rclone binary not found at {explicit!r}")
    found = shutil.which("rclone")
    if found:
        return found
    local = Path.home() / ".local" / "bin" / "rclone"
    if local.is_file():
        return str(local)
    raise SystemExit(
        "rclone not found on PATH or at ~/.local/bin/rclone.\n"
        "Install rclone, use the Antigravity `gdrive` CLI shim, or pass --backend local."
    )


def resolve_backend(requested: str) -> str:
    if requested == "auto":
        return "gdrive" if find_gdrive() else "rclone"
    if requested == "gdrive" and not find_gdrive():
        raise SystemExit(
            "`gdrive` CLI not found or failed `--version`. "
            "Pass --backend rclone, --backend local, or run inside Antigravity."
        )
    return requested


# --------------------------------------------------------------------------- DriveBackend abstraction


class DriveBackend:
    """Common file/folder operations over `MyDrive/<drive_dir>`."""

    name: str = "base"

    def __init__(self, drive_dir: str):
        self.drive_dir = drive_dir.strip("/")

    def setup(self, args: argparse.Namespace) -> int:
        raise NotImplementedError

    def ensure_dir(self, rel_path: str = "") -> str:
        raise NotImplementedError

    def list_dir(self, rel_path: str = "") -> list[dict[str, Any]]:
        raise NotImplementedError

    def stat_entry(self, rel_path: str) -> dict[str, Any] | None:
        parts = _split_rel(rel_path)
        if not parts:
            return {"name": self.drive_dir, "is_dir": True, "size": 0, "id": None, "mtime": None}
        parent = "/".join(parts[:-1])
        target = parts[-1]
        for entry in self.list_dir(parent):
            if entry["name"] == target:
                return entry
        return None

    def is_file(self, rel_path: str) -> bool:
        st = self.stat_entry(rel_path)
        return bool(st and not st["is_dir"])

    def is_dir(self, rel_path: str) -> bool:
        st = self.stat_entry(rel_path)
        return bool(st and st["is_dir"])

    def upload_file(self, local_path: Path, rel_path: str, *, mime_type: str | None = None) -> str | None:
        raise NotImplementedError

    def write_text(self, rel_path: str, text: str) -> None:
        with tempfile.TemporaryDirectory() as td:
            name = _split_rel(rel_path)[-1]
            tmp = Path(td) / name
            tmp.write_text(text, encoding="utf-8")
            self.upload_file(tmp, rel_path)

    def read_text(self, rel_path: str) -> str | None:
        with tempfile.TemporaryDirectory() as td:
            name = _split_rel(rel_path)[-1]
            dst = Path(td) / name
            if not self.download_file(rel_path, dst):
                return None
            return dst.read_text(encoding="utf-8", errors="replace")

    def download_file(self, rel_path: str, local_path: Path) -> bool:
        raise NotImplementedError

    def list_tree_files(self, rel_path: str, *, include_artifacts: bool = False) -> list[str]:
        """Recursively return relative POSIX file paths underneath `rel_path`."""
        found: list[str] = []

        def _walk(cur_rel: str, prefix: str) -> None:
            for entry in self.list_dir(cur_rel):
                name = entry["name"]
                child_rel = f"{cur_rel}/{name}" if cur_rel else name
                child_sub = f"{prefix}/{name}" if prefix else name
                if entry["is_dir"]:
                    if not include_artifacts and name == "artifacts":
                        continue
                    _walk(child_rel, child_sub)
                else:
                    found.append(child_sub)

        if self.is_dir(rel_path):
            _walk(rel_path, "")
        return sorted(found)

    def folder_url(self, rel_path: str = "") -> str | None:
        return None


# --------------------------------------------------------------------------- Local backend (offline/tests)


class LocalDriveBackend(DriveBackend):
    name = "local"

    def __init__(self, local_drive_dir: str | Path, drive_dir: str):
        super().__init__(drive_dir)
        base = Path(local_drive_dir).expanduser().resolve()
        self.root = (base / self.drive_dir) if self.drive_dir else base

    def _path(self, rel_path: str = "") -> Path:
        parts = _split_rel(rel_path)
        return self.root.joinpath(*parts) if parts else self.root

    def setup(self, args: argparse.Namespace) -> int:
        ensure_queue_layout(self)
        print(f"OK — local Drive backend ready at {self.root}")
        return 0

    def ensure_dir(self, rel_path: str = "") -> str:
        p = self._path(rel_path)
        p.mkdir(parents=True, exist_ok=True)
        return str(p)

    def list_dir(self, rel_path: str = "") -> list[dict[str, Any]]:
        p = self._path(rel_path)
        if not p.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for child in sorted(p.iterdir(), key=lambda x: x.name):
            try:
                st = child.stat()
            except OSError:
                continue
            out.append({
                "name": child.name,
                "is_dir": child.is_dir(),
                "size": 0 if child.is_dir() else int(st.st_size),
                "id": str(child),
                "mtime": f"{st.st_mtime:.6f}",
            })
        return out

    def stat_entry(self, rel_path: str) -> dict[str, Any] | None:
        p = self._path(rel_path)
        if not p.exists():
            return None
        st = p.stat()
        return {
            "name": p.name,
            "is_dir": p.is_dir(),
            "size": 0 if p.is_dir() else int(st.st_size),
            "id": str(p),
            "mtime": f"{st.st_mtime:.6f}",
        }

    def upload_file(self, local_path: Path, rel_path: str, *, mime_type: str | None = None) -> str | None:
        dst = self._path(rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        shutil.copy2(local_path, tmp)
        os.replace(tmp, dst)
        return str(dst)

    def write_text(self, rel_path: str, text: str) -> None:
        dst = self._path(rel_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, dst)

    def read_text(self, rel_path: str) -> str | None:
        src = self._path(rel_path)
        if not src.is_file():
            return None
        return src.read_text(encoding="utf-8", errors="replace")

    def download_file(self, rel_path: str, local_path: Path) -> bool:
        src = self._path(rel_path)
        if not src.is_file():
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(local_path.name + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, local_path)
        return True


# --------------------------------------------------------------------------- gdrive CLI shim backend


_TRANSIENT_GDRIVE_TOKENS = (
    "ratelimitexceeded",
    "rate_limit_exceeded",
    "userratelimitexceeded",
    "error 403",
    "error 429",
    "error 500",
    "error 502",
    "error 503",
    "error 504",
    "timeout",
    "timed out",
    "connection reset",
    "eof",
)


def _is_transient_gdrive_error(output: str) -> bool:
    low = (output or "").lower()
    return any(tok in low for tok in _TRANSIENT_GDRIVE_TOKENS)


def _run_gdrive(
    cmd: list[str],
    *,
    capture: bool = False,
    max_attempts: int = 6,
    base_delay: float = 2.0,
    max_delay: float = 30.0,
) -> subprocess.CompletedProcess[str]:
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            if not capture:
                if proc.stdout:
                    sys.stdout.write(proc.stdout)
                if proc.stderr:
                    sys.stderr.write(proc.stderr)
            return proc
        err_parts = [p.strip() for p in (proc.stderr or "", proc.stdout or "") if p and p.strip()]
        err_text = "\n".join(err_parts)
        if attempt + 1 < attempts and _is_transient_gdrive_error(err_text):
            delay = min(max_delay, base_delay * (2 ** attempt))
            first_line = (err_text.splitlines()[0] if err_text else f"exit {proc.returncode}")[:160]
            print(
                f"[gdrive] transient error on attempt {attempt + 1}/{attempts}; "
                f"retrying in {delay:.1f}s: {first_line}",
                file=sys.stderr,
            )
            time.sleep(delay)
            continue
        cmd_str = " ".join(cmd)
        detail = f":\n{err_text}" if err_text else ""
        raise SystemExit(f"{cmd_str} failed (exit {proc.returncode}){detail}")
    raise AssertionError("unreachable")  # pragma: no cover


def gdrive_json(args: list[str]) -> Any:
    proc = _run_gdrive(["gdrive", "--json", *args], capture=True)
    txt = proc.stdout.strip()
    return json.loads(txt) if txt else []


def gdrive_find_folder(name: str, parent_id: str | None = None) -> str | None:
    if parent_id:
        entries = gdrive_json(["readonly", "ls", parent_id])
    else:
        entries = gdrive_json(["readonly", "search", "--name-exact", name])
    if not isinstance(entries, list):
        return None
    for entry in entries:
        if entry.get("name") == name and entry.get("mimeType") == FOLDER_MIME and not entry.get("trashed"):
            return str(entry["id"])
    return None


def gdrive_ls(folder_id: str) -> list[dict[str, Any]]:
    data = gdrive_json(["readonly", "ls", folder_id])
    return data if isinstance(data, list) else []


def gdrive_upsert(
    local_path: Path,
    folder_id: str,
    existing: dict[str, dict[str, Any]],
    *,
    mime_type: str | None = None,
) -> None:
    cur = existing.get(local_path.name)
    if cur:
        cmd = ["gdrive", "mutate", "update", str(cur["id"]), str(local_path)]
        if mime_type:
            cmd += ["--mime-type", mime_type]
        print(f"Updating {local_path.name} (ID: {cur['id']}) ...")
    else:
        cmd = ["gdrive", "mutate", "upload", str(local_path), "--parent", folder_id]
        if mime_type:
            cmd += ["--mime-type", mime_type]
        size_kb = local_path.stat().st_size / 1024.0
        print(f"Uploading {local_path.name} ({size_kb:.1f} KB) ...")
    _run_gdrive(cmd)


class GDriveBackend(DriveBackend):
    name = "gdrive"

    def __init__(self, drive_dir: str):
        super().__init__(drive_dir)
        self._folder_ids: dict[str, str] = {}

    def _full_parts(self, rel_path: str = "") -> list[str]:
        return _split_rel(self.drive_dir) + _split_rel(rel_path)

    def _find_folder_id(self, rel_path: str = "") -> str | None:
        parts = self._full_parts(rel_path)
        key = "/".join(parts)
        if key in self._folder_ids:
            return self._folder_ids[key]
        parent: str | None = None
        acc: list[str] = []
        for part in parts:
            acc.append(part)
            ak = "/".join(acc)
            if ak in self._folder_ids:
                parent = self._folder_ids[ak]
                continue
            parent = gdrive_find_folder(part, parent)
            if not parent:
                return None
            self._folder_ids[ak] = parent
        return parent

    def setup(self, args: argparse.Namespace) -> int:
        if getattr(args, "token", ""):
            print("NOTE: --token is only for --backend rclone; `gdrive` manages its own OAuth sign-in.")
        proc = _run_gdrive(["gdrive", "--version"], capture=True)
        print(proc.stdout.strip())
        q = _run_gdrive(["gdrive", "readonly", "quota"], capture=True)
        print(q.stdout.strip())
        if not getattr(args, "check", False):
            ensure_queue_layout(self)
        print("OK — `gdrive` backend is connected and ready.")
        return 0

    def ensure_dir(self, rel_path: str = "") -> str:
        parts = self._full_parts(rel_path)
        parent: str | None = None
        acc: list[str] = []
        for part in parts:
            acc.append(part)
            ak = "/".join(acc)
            fid = self._folder_ids.get(ak) or gdrive_find_folder(part, parent)
            if not fid:
                cmd = ["gdrive", "--json", "mutate", "mkdir", part]
                if parent:
                    cmd += ["--parent", parent]
                proc = _run_gdrive(cmd, capture=True)
                fid = gdrive_find_folder(part, parent)
                if not fid:
                    raise SystemExit(
                        f"Created folder {part!r} but could not find its ID. Output: {proc.stdout.strip()}"
                    )
            self._folder_ids[ak] = fid
            parent = fid
        assert parent is not None
        return parent

    def list_dir(self, rel_path: str = "") -> list[dict[str, Any]]:
        fid = self._find_folder_id(rel_path)
        if not fid:
            return []
        out: list[dict[str, Any]] = []
        for entry in gdrive_ls(fid):
            name = entry.get("name", "")
            if not name or entry.get("trashed"):
                continue
            is_dir = entry.get("mimeType") == FOLDER_MIME
            out.append({
                "name": name,
                "is_dir": is_dir,
                "size": 0 if is_dir else int(entry.get("size") or 0),
                "id": str(entry.get("id") or ""),
                "mtime": str(entry.get("modifiedTime") or ""),
            })
        return sorted(out, key=lambda x: x["name"])

    def upload_file(self, local_path: Path, rel_path: str, *, mime_type: str | None = None) -> str | None:
        parts = _split_rel(rel_path)
        assert parts, "rel_path must include a filename"
        parent_rel = "/".join(parts[:-1])
        fname = parts[-1]
        folder_id = self.ensure_dir(parent_rel)
        existing = {
            e["name"]: e for e in gdrive_ls(folder_id) if not e.get("trashed") and e.get("name")
        }
        if local_path.name != fname:
            with tempfile.TemporaryDirectory() as td:
                renamed = Path(td) / fname
                shutil.copy2(local_path, renamed)
                gdrive_upsert(renamed, folder_id, existing, mime_type=mime_type)
        else:
            gdrive_upsert(local_path, folder_id, existing, mime_type=mime_type)
        after = {
            e["name"]: str(e["id"])
            for e in gdrive_ls(folder_id)
            if not e.get("trashed") and e.get("name") and e.get("id")
        }
        return after.get(fname)

    def download_file(self, rel_path: str, local_path: Path) -> bool:
        st = self.stat_entry(rel_path)
        if not st or st["is_dir"] or not st.get("id"):
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(local_path.name + ".tmp")
        _run_gdrive(["gdrive", "readonly", "download", str(st["id"]), "--out", str(tmp)], capture=True)
        os.replace(tmp, local_path)
        return True

    def folder_url(self, rel_path: str = "") -> str | None:
        fid = self._find_folder_id(rel_path)
        return f"https://drive.google.com/drive/folders/{fid}" if fid else None


# --------------------------------------------------------------------------- rclone fallback backend


class RCloneBackend(DriveBackend):
    name = "rclone"

    def __init__(self, rclone: str, remote: str, drive_dir: str):
        super().__init__(drive_dir)
        self.rclone = rclone
        self.remote = remote

    def _remote_path(self, rel_path: str = "") -> str:
        parts = _split_rel(self.drive_dir) + _split_rel(rel_path)
        return f"{self.remote}:{'/'.join(parts)}"

    def _check_remote(self) -> None:
        proc = subprocess.run([self.rclone, "listremotes"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise SystemExit(f"rclone listremotes failed:\n{proc.stderr.strip()}")
        remotes = {line.strip().rstrip(":") for line in proc.stdout.splitlines() if line.strip()}
        if self.remote not in remotes:
            raise SystemExit(
                f"rclone remote '{self.remote}:' is not configured. "
                f"Run `rclone config` or pass `setup --token '<TOKEN_JSON>'`."
            )

    def setup(self, args: argparse.Namespace) -> int:
        if getattr(args, "token", ""):
            try:
                tok = json.loads(args.token)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid --token JSON: {exc}")
            if not isinstance(tok, dict) or not (tok.get("access_token") or tok.get("refresh_token")):
                raise SystemExit("--token must be a JSON object with access_token or refresh_token.")
            normalized = json.dumps(tok, separators=(",", ":"))
            subprocess.run(
                [
                    self.rclone, "config", "create", self.remote, "drive",
                    "scope=drive", f"token={normalized}", "--non-interactive",
                ],
                check=True,
            )
        self._check_remote()
        proc = subprocess.run([self.rclone, "lsd", f"{self.remote}:"], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise SystemExit(f"rclone connection test failed:\n{proc.stderr.strip()}")
        if not getattr(args, "check", False):
            ensure_queue_layout(self)
        print(f"OK — rclone remote '{self.remote}:' is connected and ready.")
        return 0

    def ensure_dir(self, rel_path: str = "") -> str:
        self._check_remote()
        rp = self._remote_path(rel_path)
        subprocess.run([self.rclone, "mkdir", rp], check=True)
        return rp

    def list_dir(self, rel_path: str = "") -> list[dict[str, Any]]:
        self._check_remote()
        proc = subprocess.run(
            [self.rclone, "lsjson", self._remote_path(rel_path)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            return []
        try:
            entries = json.loads(proc.stdout)
        except json.JSONDecodeError:
            return []
        out: list[dict[str, Any]] = []
        for entry in entries if isinstance(entries, list) else []:
            name = entry.get("Name", "")
            if not name:
                continue
            is_dir = bool(entry.get("IsDir"))
            out.append({
                "name": name,
                "is_dir": is_dir,
                "size": 0 if is_dir else int(entry.get("Size") or 0),
                "id": str(entry.get("ID") or ""),
                "mtime": str(entry.get("ModTime") or ""),
            })
        return sorted(out, key=lambda x: x["name"])

    def upload_file(self, local_path: Path, rel_path: str, *, mime_type: str | None = None) -> str | None:
        self._check_remote()
        parts = _split_rel(rel_path)
        self.ensure_dir("/".join(parts[:-1]) if len(parts) > 1 else "")
        dst = self._remote_path(rel_path)
        subprocess.run([self.rclone, "copyto", str(local_path), dst], check=True)
        st = self.stat_entry(rel_path)
        return st.get("id") if st else None

    def download_file(self, rel_path: str, local_path: Path) -> bool:
        self._check_remote()
        if not self.is_file(rel_path):
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(local_path.name + ".tmp")
        proc = subprocess.run(
            [self.rclone, "copyto", self._remote_path(rel_path), str(tmp)],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            if tmp.exists():
                tmp.unlink()
            return False
        os.replace(tmp, local_path)
        return True


def make_backend(args: argparse.Namespace) -> DriveBackend:
    backend_name = resolve_backend(args.backend)
    if backend_name == "local":
        local_dir = getattr(args, "local_drive_dir", "") or ""
        if not local_dir:
            raise SystemExit("--backend local requires --local-drive-dir <path>")
        return LocalDriveBackend(local_dir, args.drive_dir)
    if backend_name == "gdrive":
        return GDriveBackend(args.drive_dir)
    rclone = find_rclone(args.rclone)
    return RCloneBackend(rclone, args.remote, args.drive_dir)


def ensure_queue_layout(backend: DriveBackend) -> None:
    for d in ("", "base", "runs", *(f"jobs/{st}" for st in JOB_STATES)):
        backend.ensure_dir(d)


# --------------------------------------------------------------------------- Subcommands


def cmd_setup(args: argparse.Namespace, backend: DriveBackend) -> int:
    return backend.setup(args)


def cmd_pack(args: argparse.Namespace, _backend: DriveBackend | None = None) -> int:
    repo_root = Path(args.repo_root).resolve() if getattr(args, "repo_root", "") else REPO_ROOT
    out_path = Path(args.out).resolve()
    info = pack_code_tarball(out_path, repo_root=repo_root)
    print(
        f"Packed {info['files']} code files -> {info['path']} "
        f"({info['bytes'] / 1024.0:.1f} KB, sha256={info['sha256'][:12]})"
    )
    return 0


def cmd_push(args: argparse.Namespace, backend: DriveBackend) -> int:
    repo_root = Path(args.repo_root).resolve() if getattr(args, "repo_root", "") else REPO_ROOT
    nb_path = repo_root / "colab" / WORKER_NB
    if not nb_path.is_file():
        raise SystemExit(f"Notebook not found: {nb_path}")

    print(f"Ensuring Drive layout under '{args.drive_dir}' via {backend.name} ...")
    ensure_queue_layout(backend)

    nb_id = backend.upload_file(nb_path, WORKER_NB, mime_type=COLAB_MIME)

    if not args.notebooks_only:
        with tempfile.TemporaryDirectory(prefix="rcore-colab-push-") as td:
            tar_path = Path(td) / "code.tar.gz"
            info = pack_code_tarball(tar_path, repo_root=repo_root)
            print(
                f"Packed lightweight code tarball: {info['files']} files, "
                f"{info['bytes'] / 1024.0:.1f} KB (sha256={info['sha256'][:12]})"
            )
            backend.upload_file(tar_path, "base/code.tar.gz")

    folder_url = backend.folder_url("")
    if folder_url:
        print(f"\nDrive folder: {folder_url}")
    if nb_id and backend.name == "gdrive":
        url = colab_url(nb_id)
        print(f"Colab link:   {url}")
        if args.open:
            xdg = shutil.which("xdg-open")
            if xdg:
                subprocess.Popen([xdg, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        print(f"Notebook uploaded to: {args.drive_dir}/{WORKER_NB}")
    print("\nNext: open run_reasoning_core_colab.ipynb in Colab -> choose L4 (24 GB) or A100 (40 GB) -> Runtime -> Run all.")
    print("      For gated models (Llama-3.2 / Gemma-2), add HF_TOKEN in Colab Secrets first.")
    return 0


def cmd_submit(args: argparse.Namespace, backend: DriveBackend) -> int:
    repo_root = Path(args.repo_root).resolve() if getattr(args, "repo_root", "") else REPO_ROOT

    preset_cfg: dict[str, Any] = {}
    if args.preset:
        if args.preset not in PRESETS:
            raise SystemExit(f"Unknown --preset {args.preset!r}; choose from: {', '.join(sorted(PRESETS))}")
        preset_cfg = dict(PRESETS[args.preset])

    experiment = args.experiment or str(preset_cfg.get("experiment") or "")
    if not experiment:
        raise SystemExit("Provide either --preset <name> or --experiment <exp06_v2|exp07_v2|exp08|custom>")

    model = args.model or str(preset_cfg.get("model") or "")
    tag = args.tag or str(preset_cfg.get("tag") or "")
    dtype = args.dtype or str(preset_cfg.get("dtype") or "float32")
    priority = args.priority if args.priority is not None else int(preset_cfg.get("priority", 10))
    note = args.note or str(preset_cfg.get("note") or "")

    extra_args: list[str] = list(args.extra_arg or [])
    if args.extra_args_json.strip():
        try:
            parsed = json.loads(args.extra_args_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid --extra-args-json: {exc}")
        if not isinstance(parsed, list):
            raise SystemExit("--extra-args-json must be a JSON array of strings")
        extra_args.extend(str(x) for x in parsed)

    try:
        job = build_job_spec(
            experiment=experiment,
            model=model,
            tag=tag,
            job_id=args.job_id,
            run_name=args.run_name,
            script=args.script,
            dtype=dtype,
            device=args.device,
            num_threads=args.num_threads,
            priority=priority,
            extra_args=extra_args,
            include_artifacts=args.include_artifacts,
            note=note,
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    ensure_queue_layout(backend)

    if not args.skip_code:
        with tempfile.TemporaryDirectory(prefix="rcore-colab-submit-") as td:
            tar_path = Path(td) / "code.tar.gz"
            info = pack_code_tarball(tar_path, repo_root=repo_root)
            print(
                f"Refreshed base/code.tar.gz: {info['files']} files, "
                f"{info['bytes'] / 1024.0:.1f} KB (sha256={info['sha256'][:12]})"
            )
            backend.upload_file(tar_path, "base/code.tar.gz")
            job["code_sha256"] = info["sha256"]

    queue_dir = "jobs/backfill" if args.backfill else "jobs/pending"
    job_rel = f"{queue_dir}/{job['job_id']}.json"
    backend.write_text(job_rel, json.dumps(job, indent=2) + "\n")
    print(
        f"Submitted job '{job['job_id']}' "
        f"(experiment={job['experiment']}, model={job['model'] or job['script']}, "
        f"tag={job['tag']}, priority={job['priority']}) -> {args.drive_dir}/{job_rel}"
    )
    return 0


def _infer_run_name(backend: DriveBackend, job_id: str) -> str:
    for st in ("running", "done", "failed", "pending", "backfill"):
        txt = backend.read_text(f"jobs/{st}/{job_id}.json")
        if txt:
            try:
                data = json.loads(txt)
                if data.get("run_name"):
                    return str(data["run_name"])
            except json.JSONDecodeError:
                pass
    return job_id


def cmd_status(args: argparse.Namespace, backend: DriveBackend) -> int:
    print(f"Queue in '{args.drive_dir}/jobs' (backend={backend.name}):")
    for st in JOB_STATES:
        entries = [e for e in backend.list_dir(f"jobs/{st}") if not e["is_dir"] and e["name"].endswith(".json")]
        ids = ", ".join(Path(e["name"]).stem for e in entries[:10])
        more = f" (+{len(entries) - 10} more)" if len(entries) > 10 else ""
        print(f"  {st:<9s}: {len(entries)}" + (f"  [{ids}{more}]" if ids else ""))

    runs = [e for e in backend.list_dir("runs") if e["is_dir"]]
    if not runs:
        print(f"\nNo runs yet under '{args.drive_dir}/runs'.")
        return 0

    print(f"\nRuns in '{args.drive_dir}/runs':")
    for r in runs:
        print(f"  - {r['name']}")

    target = args.run.strip() or (
        _infer_run_name(backend, args.job_id.strip()) if args.job_id.strip() else ""
    )
    if not target and len(runs) == 1:
        target = runs[0]["name"]
    if not target:
        return 0

    if not any(r["name"] == target for r in runs):
        print(f"\nRun '{target}' not found.")
        return 0

    status_txt = backend.read_text(f"runs/{target}/status.json")
    if status_txt:
        try:
            st_obj = json.loads(status_txt)
            fields = (
                "state", "experiment", "model", "tag", "gpu", "elapsed_s", "updated_at",
            )
            parts = [f"{k}={st_obj[k]}" for k in fields if k in st_obj and st_obj[k] is not None]
            print(f"\nLive status.json ({target}):")
            print("  " + " ".join(parts))
            if st_obj.get("last_line"):
                print(f"  last_line: {st_obj['last_line']}")
        except json.JSONDecodeError:
            print(f"\nLive status.json ({target}): {status_txt.strip()}")

    report_files = backend.list_tree_files(f"runs/{target}/reports", include_artifacts=False)
    if report_files:
        print(f"\nReports ready in runs/{target}/reports/ ({len(report_files)} file(s)):")
        for rf in report_files:
            print(f"  - reports/{rf}")

    log_txt = backend.read_text(f"runs/{target}/runner.log")
    if log_txt:
        lines = [ln for ln in log_txt.splitlines() if ln.strip()]
        n = max(1, int(args.tail))
        print(f"\nLast {min(n, len(lines))} of {len(lines)} runner.log lines:")
        for ln in lines[-n:]:
            print(f"  {ln}")
    return 0


def _pull_single_run(
    backend: DriveBackend,
    run_name: str,
    *,
    reports_dest: Path,
    include_artifacts: bool = False,
    with_logs: bool = False,
    dry_run: bool = False,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Pull `runs/<run_name>/reports/**` into `reports_dest` and validate each JSON/PNG."""
    reports_rel = f"runs/{run_name}/reports"
    files = backend.list_tree_files(reports_rel, include_artifacts=include_artifacts)
    pulled: list[Path] = []
    invalid: list[tuple[Path, str]] = []

    for rel_sub in files:
        src_rel = f"{reports_rel}/{rel_sub}"
        dst_path = reports_dest / rel_sub
        if dry_run:
            print(f"  [dry-run] {src_rel} -> {dst_path}")
            pulled.append(dst_path)
            continue
        ok_dl = backend.download_file(src_rel, dst_path)
        if not ok_dl:
            invalid.append((dst_path, "download failed"))
            continue
        ok_val, msg = validate_pulled_file(dst_path)
        if ok_val:
            print(f"  Pulled {dst_path} [{msg}]")
            pulled.append(dst_path)
        else:
            print(f"  ERROR: {dst_path} failed validation ({msg})", file=sys.stderr)
            invalid.append((dst_path, msg))

    if with_logs and not dry_run:
        log_dir = reports_dest / "colab_logs" / run_name
        for fname in RUN_LOG_FILES:
            rel = f"runs/{run_name}/{fname}"
            if backend.is_file(rel):
                backend.download_file(rel, log_dir / fname)

    return pulled, invalid


def cmd_pull(args: argparse.Namespace, backend: DriveBackend) -> int:
    repo_root = Path(args.repo_root).resolve() if getattr(args, "repo_root", "") else REPO_ROOT
    reports_dest = Path(args.dest).resolve() if args.dest else (repo_root / "reports")

    targets: list[str] = []
    if args.all_done:
        for entry in backend.list_dir("jobs/done"):
            if entry["is_dir"] or not entry["name"].endswith(".json"):
                continue
            txt = backend.read_text(f"jobs/done/{entry['name']}")
            run_name = Path(entry["name"]).stem
            if txt:
                try:
                    data = json.loads(txt)
                    run_name = str(data.get("run_name") or run_name)
                except json.JSONDecodeError:
                    pass
            if run_name not in targets:
                targets.append(run_name)
        if not targets:
            print(f"No completed jobs found under '{args.drive_dir}/jobs/done'.")
            return 0
    else:
        run_name = args.run.strip()
        if not run_name and args.job_id.strip():
            run_name = _infer_run_name(backend, args.job_id.strip())
        if not run_name:
            raise SystemExit("Provide --run <run_name>, --job-id <job_id>, or --all-done")
        targets = [run_name]

    total_pulled = 0
    total_invalid = 0
    for run_name in targets:
        if not backend.is_dir(f"runs/{run_name}"):
            print(f"WARNING: run '{run_name}' not found under '{args.drive_dir}/runs'.", file=sys.stderr)
            total_invalid += 1
            continue
        print(f"Pulling reports from '{args.drive_dir}/runs/{run_name}/reports' -> {reports_dest} ...")
        pulled, invalid = _pull_single_run(
            backend,
            run_name,
            reports_dest=reports_dest,
            include_artifacts=args.include_artifacts,
            with_logs=args.with_logs,
            dry_run=args.dry_run,
        )
        total_pulled += len(pulled)
        total_invalid += len(invalid)
        if not pulled and not invalid:
            print(f"  WARNING: no report files found under runs/{run_name}/reports/", file=sys.stderr)

    if total_invalid > 0:
        print(f"\nCompleted with {total_invalid} error(s) ({total_pulled} valid file(s) pulled).", file=sys.stderr)
        return 1
    if total_pulled == 0:
        print("\nWARNING: 0 report files pulled.", file=sys.stderr)
        return 1
    print(f"\nOK — pulled & verified {total_pulled} report file(s) into {reports_dest}")
    return 0


def cmd_wait(args: argparse.Namespace, backend: DriveBackend) -> int:
    job_id = args.job_id.strip()
    interval = max(0.05, float(args.interval))
    deadline = time.monotonic() + float(args.timeout)
    last_state_msg = ""

    while True:
        done_rel = f"jobs/done/{job_id}.json"
        if backend.is_file(done_rel):
            txt = backend.read_text(done_rel) or "{}"
            info: dict[str, Any] = {}
            try:
                info = json.loads(txt)
            except json.JSONDecodeError:
                pass
            run_name = args.run_name.strip() or str(info.get("run_name") or job_id)
            print(
                f"Job '{job_id}' DONE "
                f"(run_name={run_name}, duration_s={info.get('duration_s')})."
            )
            if args.pull:
                pull_ns = argparse.Namespace(
                    drive_dir=args.drive_dir,
                    run=run_name,
                    job_id=job_id,
                    all_done=False,
                    dest=args.dest,
                    include_artifacts=args.include_artifacts,
                    with_logs=args.with_logs,
                    dry_run=False,
                    repo_root=getattr(args, "repo_root", ""),
                )
                return cmd_pull(pull_ns, backend)
            return 0

        fail_rel = f"jobs/failed/{job_id}.json"
        if backend.is_file(fail_rel):
            txt = backend.read_text(fail_rel) or "{}"
            print(f"Job '{job_id}' FAILED.", file=sys.stderr)
            try:
                info = json.loads(txt)
                if info.get("error"):
                    print(f"  error: {info['error']}", file=sys.stderr)
            except json.JSONDecodeError:
                pass
            return 1

        run_name = args.run_name.strip() or _infer_run_name(backend, job_id)
        st_txt = backend.read_text(f"runs/{run_name}/status.json") if run_name else None
        if st_txt:
            try:
                st = json.loads(st_txt)
                msg = f"[{st.get('updated_at', '')}] state={st.get('state')} elapsed_s={st.get('elapsed_s')} {st.get('last_line', '')}"
                if msg != last_state_msg:
                    print(msg, flush=True)
                    last_state_msg = msg
            except json.JSONDecodeError:
                pass

        if time.monotonic() >= deadline:
            print(f"Timed out waiting for job '{job_id}' after {args.timeout}s.", file=sys.stderr)
            return 2

        remaining = deadline - time.monotonic()
        time.sleep(min(interval, max(0.0, remaining)))


def cmd_presets(_args: argparse.Namespace, _backend: DriveBackend | None = None) -> int:
    print(f"{'PRESET':<22s} {'EXPERIMENT':<10s} {'TAG':<15s} MODEL")
    print("-" * 86)
    for name, cfg in PRESETS.items():
        print(f"{name:<22s} {cfg['experiment']:<10s} {cfg['tag']:<15s} {cfg['model']}")
    return 0


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--backend", choices=["auto", "gdrive", "rclone", "local"], default="auto",
        help="Drive backend (default: auto — uses installed gdrive CLI shim, else rclone; 'local' for offline tests)",
    )
    ap.add_argument("--drive-dir", default=DEFAULT_DRIVE_DIR,
                    help=f"Google Drive folder under MyDrive/ (default: {DEFAULT_DRIVE_DIR})")
    ap.add_argument("--remote", default="gdrive", help="rclone remote name (default: gdrive)")
    ap.add_argument("--rclone", default=None, help="Explicit path to rclone binary")
    ap.add_argument("--local-drive-dir", default="", help="Local directory emulating MyDrive/ (for --backend local)")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--backend", choices=["auto", "gdrive", "rclone", "local"], default=argparse.SUPPRESS)
    common.add_argument("--drive-dir", default=argparse.SUPPRESS)
    common.add_argument("--remote", default=argparse.SUPPRESS)
    common.add_argument("--rclone", default=argparse.SUPPRESS)
    common.add_argument("--local-drive-dir", default=argparse.SUPPRESS)

    sub = ap.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", parents=[common], help="Verify Drive connectivity & create queue folders")
    p_setup.add_argument("--check", action="store_true", help="Read-only connectivity check (do not create folders)")
    p_setup.add_argument("--token", default="", help="JSON token for rclone setup (rclone backend only)")

    p_pack = sub.add_parser("pack", help="Pack lightweight rcore/ + scripts/ code tarball locally")
    p_pack.add_argument("--out", required=True, help="Output .tar.gz path")
    p_pack.add_argument("--repo-root", default="", help="Override repository root (mostly for tests)")

    p_push = sub.add_parser("push", parents=[common], help="Upload Colab notebook (+ code tarball) & print Colab URL")
    p_push.add_argument("--notebooks-only", action="store_true", help="Only upload the .ipynb notebook")
    p_push.add_argument("--open", action="store_true", help="Open the Colab notebook URL with xdg-open")
    p_push.add_argument("--repo-root", default="", help="Override repository root")

    p_submit = sub.add_parser("submit", parents=[common], help="Refresh code.tar.gz and enqueue a Colab GPU job")
    p_submit.add_argument("--preset", default="", help="Named preset (see `presets` subcommand)")
    p_submit.add_argument("--experiment", choices=sorted(EXPERIMENTS), default="",
                          help="Experiment kind: exp06_v2, exp07_v2, exp08, custom")
    p_submit.add_argument("--model", default="", help="HuggingFace model ID (downloaded on Colab VM SSD)")
    p_submit.add_argument("--tag", default="", help="Short output tag (auto-derived from --model if omitted)")
    p_submit.add_argument("--job-id", default="", help="Unique job ID (default: <experiment>-<tag>)")
    p_submit.add_argument("--run-name", default="", help="Run folder name under runs/ (default: --job-id)")
    p_submit.add_argument("--script", default="", help="Script path under scripts/ (required for --experiment custom)")
    p_submit.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="",
                          help="Model dtype (default: float32)")
    p_submit.add_argument("--device", default="cuda:0", help="Compute device on Colab VM (default: cuda:0)")
    p_submit.add_argument("--num-threads", type=int, default=8, help="CPU threads for host ops (default: 8)")
    p_submit.add_argument("--priority", type=int, default=None, help="Queue priority (lower runs first; default: 10)")
    p_submit.add_argument("--backfill", action="store_true", help="Enqueue in jobs/backfill/ instead of jobs/pending/")
    p_submit.add_argument("--extra-arg", action="append", default=[],
                          help="Extra CLI arg passed verbatim to the experiment script (repeatable)")
    p_submit.add_argument("--extra-args-json", default="", help="JSON array of extra CLI args")
    p_submit.add_argument("--include-artifacts", action="store_true",
                          help="Also mirror reports/artifacts/ back to Drive (off by default)")
    p_submit.add_argument("--note", default="", help="Optional human note recorded in the job JSON")
    p_submit.add_argument("--skip-code", action="store_true", help="Skip re-uploading base/code.tar.gz")
    p_submit.add_argument("--repo-root", default="", help="Override repository root")

    p_status = sub.add_parser("status", parents=[common], help="Inspect Drive job queue, live status.json & runner.log")
    p_status.add_argument("--run", default="", help="Run name under runs/")
    p_status.add_argument("--job-id", default="", help="Job ID to inspect")
    p_status.add_argument("--tail", type=int, default=15, help="Number of runner.log lines to print (default: 15)")

    p_wait = sub.add_parser("wait", parents=[common], help="Poll Drive until a job finishes or fails")
    p_wait.add_argument("--job-id", required=True, help="Job ID to monitor")
    p_wait.add_argument("--run-name", default="", help="Run name under runs/ (auto-inferred if omitted)")
    p_wait.add_argument("--interval", type=float, default=20.0, help="Polling interval in seconds (default: 20)")
    p_wait.add_argument("--timeout", type=float, default=14400.0, help="Max wait seconds (default: 14400)")
    p_wait.add_argument("--pull", action="store_true", help="Automatically pull verified reports on completion")
    p_wait.add_argument("--dest", default="", help="Override local reports/ destination dir for --pull")
    p_wait.add_argument("--include-artifacts", action="store_true", help="Also pull reports/artifacts/ with --pull")
    p_wait.add_argument("--with-logs", action="store_true", help="Also save Colab runner logs under reports/colab_logs/")
    p_wait.add_argument("--repo-root", default="", help="Override repository root")

    p_pull = sub.add_parser("pull", parents=[common], help="Download & validate reports/*.json + reports/figures/*.png")
    p_pull.add_argument("--run", default="", help="Run name under runs/")
    p_pull.add_argument("--job-id", default="", help="Job ID (auto-resolves run_name)")
    p_pull.add_argument("--all-done", action="store_true", help="Pull reports from every job in jobs/done/")
    p_pull.add_argument("--dest", default="", help="Local reports dir (default: <repo>/reports)")
    p_pull.add_argument("--include-artifacts", action="store_true", help="Also download reports/artifacts/**")
    p_pull.add_argument("--with-logs", action="store_true", help="Also download runner.log/status.json to colab_logs/")
    p_pull.add_argument("--dry-run", action="store_true", help="List files that would be pulled without downloading")
    p_pull.add_argument("--repo-root", default="", help="Override repository root")

    sub.add_parser("presets", help="List built-in high-load swarm presets")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command == "pack":
        return cmd_pack(args)
    if args.command == "presets":
        return cmd_presets(args)
    backend = make_backend(args)
    dispatch = {
        "setup": cmd_setup,
        "push": cmd_push,
        "submit": cmd_submit,
        "status": cmd_status,
        "wait": cmd_wait,
        "pull": cmd_pull,
    }
    return dispatch[args.command](args, backend)


if __name__ == "__main__":
    sys.exit(main())
