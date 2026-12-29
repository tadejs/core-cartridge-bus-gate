"""Shared stdlib helpers for ccbg.devtools."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent


def _git(*args: str, cwd: Optional[Path] = None) -> Optional[str]:
    try:
        res = subprocess.run(
            ["git", *args], cwd=str(cwd or repo_root()), text=True,
            capture_output=True, check=False, timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if res.returncode != 0:
        return None
    return res.stdout.strip()


@lru_cache(maxsize=1)
def repo_root() -> Path:
    """Repo (or worktree) containing the current working directory, else the package checkout."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], text=True, capture_output=True,
            check=False, timeout=10,
        )
        if res.returncode == 0 and res.stdout.strip():
            top = Path(res.stdout.strip())
            if (top / "ccbg").is_dir():
                return top
    except OSError:
        pass
    return PACKAGE_ROOT


@lru_cache(maxsize=1)
def main_repo_root() -> Path:
    """The primary checkout (holds .venv-rocm etc.), even when running inside a git worktree."""
    common = _git("rev-parse", "--path-format=absolute", "--git-common-dir")
    if common:
        p = Path(common)
        if p.name == ".git":
            return p.parent
    return repo_root()


def git_sha(short: bool = True) -> str:
    out = _git("rev-parse", "--short", "HEAD") if short else _git("rev-parse", "HEAD")
    return out or "unknown"


def git_dirty_count() -> int:
    out = _git("status", "--porcelain")
    return len([ln for ln in (out or "").splitlines() if ln.strip()])


def find_python(prefer_rocm: bool = True) -> str:
    """Best interpreter for ML scripts: .venv-rocm (repo or main checkout), else .venv, else current."""
    import sys

    names = [".venv-rocm", ".venv"] if prefer_rocm else [".venv", ".venv-rocm"]
    for root in (repo_root(), main_repo_root()):
        for name in names:
            cand = root / name / "bin" / "python"
            if cand.exists():
                return str(cand)
    return sys.executable


def find_pueue() -> Optional[str]:
    found = shutil.which("pueue")
    if found:
        return found
    for cand in (Path.home() / ".cargo" / "bin" / "pueue", Path.home() / ".local" / "bin" / "pueue"):
        if cand.exists():
            return str(cand)
    return None


def file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_json_lenient(path: Path) -> Any:
    """json.load that accepts NaN/Infinity (Python's json does by default) and reports errors."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def walk_leaves(obj: Any, prefix: str = "") -> Iterator[Tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk_leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk_leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def nonfinite_paths(obj: Any, limit: int = 20) -> List[str]:
    bad: List[str] = []
    for path, val in walk_leaves(obj):
        if isinstance(val, float) and not math.isfinite(val):
            bad.append(f"{path}={val}")
            if len(bad) >= limit:
                break
    return bad


def tail_text(text: str, n: int) -> str:
    lines = text.splitlines()
    return "\n".join(lines[-n:])


def tail_file(path: Path, n: int, max_bytes: int = 400_000) -> str:
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            if size > max_bytes:
                fh.seek(size - max_bytes)
            data = fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return tail_text(data, n)


def fmt_num(v: Any) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if not math.isfinite(v):
        return str(v)
    if v == 0:
        return "0"
    if abs(v) >= 1e5 or abs(v) < 1e-3:
        return f"{v:.3e}"
    return f"{v:.4g}"


def fmt_duration(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def default_hf_env() -> dict:
    """Bulk-storage cache dirs used by scripts/gpu1_pueue_run.sh, when present and not already set."""
    env = {}
    bulk = Path("/mnt/storage/tadej/reasoning-core-cache")
    if bulk.is_dir():
        if "HF_HOME" not in os.environ:
            env["HF_HOME"] = str(bulk / "hf")
        if "TMPDIR" not in os.environ and (bulk / "tmp").is_dir():
            env["TMPDIR"] = str(bulk / "tmp")
    return env
