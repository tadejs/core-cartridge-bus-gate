"""Minimal, stdlib-only shared harness for ``scripts/run_exp*.py`` scripts.

Importing this module never imports PyTorch or Transformers.
Run scripts with ``PYTHONPATH=.`` (or an editable install) rather than mutating ``sys.path``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from ccbg.recipes import add_recipe_args, resolve_recipe

_DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _git_sha(cwd: Path | None = None) -> str:
    """Return the current git HEAD SHA, or ``'unknown'`` if git fails or is unavailable."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = out.stdout.strip() if out.returncode == 0 else ""
    return sha or "unknown"


def make_exp_parser(
    description: str,
    default_recipe: str = "canonical",
    default_out: str | None = None,
) -> argparse.ArgumentParser:
    """Build a standard experiment CLI parser with recipe override flags."""
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--model", default=_DEFAULT_MODEL, help=f"HF model id or local path (default: {_DEFAULT_MODEL})")
    ap.add_argument("--dtype", default="bfloat16", help="Model dtype (default: bfloat16)")
    ap.add_argument("--device", default="auto", help="Device selection (default: auto)")
    ap.add_argument("--out", default=default_out, help="Output JSON path")
    ap.add_argument("--smoke", action="store_true", help="Run a tiny smoke pass (caps item counts)")
    ap.add_argument("--skip-existing", action="store_true", help="Resume from existing --out JSON checkpoint if present")
    ap.add_argument("--seed", type=int, default=None, help="Random seed (default: inherit from recipe)")
    add_recipe_args(ap, default=default_recipe)
    return ap


def resolve_exp_config(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve the active recipe and return a JSON-serialisable experiment config dict."""
    recipe = resolve_recipe(args)
    seed = getattr(args, "seed", None)
    return {
        "model": getattr(args, "model", None),
        "dtype": getattr(args, "dtype", None),
        "device": getattr(args, "device", None),
        "smoke": bool(getattr(args, "smoke", False)),
        "seed": int(recipe.seed if seed is None else seed),
        "recipe": recipe.record(),
    }


def make_result_header(
    exp_name: str,
    args: argparse.Namespace,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standard result JSON header dictionary."""
    config = resolve_exp_config(args)
    header: dict[str, Any] = {
        "experiment": exp_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "config": config,
        "recipe": config["recipe"],
    }
    if extra:
        header.update(extra)
    return header


def save_json_atomic(path: str | Path, data: dict[str, Any]) -> Path:
    """Write JSON atomically via a temp file in the destination directory and ``os.replace``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def load_checkpoint_json(path: str | Path, *, skip_existing: bool = False) -> dict[str, Any]:
    """Load an existing JSON checkpoint when ``skip_existing`` is True and the file exists."""
    if not skip_existing:
        return {}
    target = Path(path)
    if not target.is_file():
        return {}
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def smoke_limit(n: int, args: argparse.Namespace, cap: int = 8) -> int:
    """Cap ``n`` to ``cap`` when ``args.smoke`` is True, otherwise return ``n``."""
    return min(n, cap) if bool(getattr(args, "smoke", False)) else n
