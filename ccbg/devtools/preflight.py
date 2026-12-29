"""Advisory pre-flight checks for `ccbg gcp run` (warnings only — never blocks a launch).

Each check encodes a failure that cost real runs in the retrospective:
  * files referenced by --cmd that are NOT packed into code.tar.gz (only ccbg/, scripts/,
    pyproject.toml are uploaded) — e.g. the missing wikidata snapshot that killed exp17c on Colab,
  * absolute local paths (/home, /mnt) that do not exist on the VM,
  * `--model X` without `--hf-model X` (no GCS weight cache -> NAT + slow download, or offline failure),
  * long fp32 training on CPU VMs (exp21 / exp17c TTL timeouts with zero JSON),
  * TPU/XLA for variable-length PyTorch hook code (recompilation OOMs / timeouts in exp18, exp21),
  * long runs of scripts with no checkpoint/resume support (TTL or spot preemption loses everything),
  * smoke-test status of the referenced scripts.
"""
from __future__ import annotations

import re
import shlex
from pathlib import Path
from typing import List, Sequence

from ._common import repo_root

PATHLIKE_EXT = (".json", ".jsonl", ".yaml", ".yml", ".pt", ".csv", ".txt", ".npz", ".npy", ".parquet", ".py", ".sh")


def _tokens(cmd: str) -> List[str]:
    try:
        toks = shlex.split(cmd)
    except ValueError:
        toks = cmd.split()
    out: List[str] = []
    for t in toks:
        if t.startswith("--") and "=" in t:
            out.append(t.split("=", 1)[1])
        else:
            out.append(t)
    return out


def _flag_values(cmd: str, flag: str) -> List[str]:
    toks = _tokens_raw(cmd)
    vals = []
    for i, t in enumerate(toks):
        if t == flag and i + 1 < len(toks):
            vals.append(toks[i + 1])
        elif t.startswith(flag + "="):
            vals.append(t.split("=", 1)[1])
    return vals


def _tokens_raw(cmd: str) -> List[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def gcp_preflight(
    cmd: str, *, backend: str, max_runtime_minutes: int, hf_models: Sequence[str], no_hf_cache: bool,
    include_dirs: Sequence[str] = ("ccbg", "scripts"), include_files: Sequence[str] = ("pyproject.toml",),
    no_code: bool = False, hello_world: bool = False,
) -> List[str]:
    from .smoke import scripts_in_command, smoke_notice

    if hello_world:
        return []
    root = repo_root()
    warns: List[str] = []

    for tok in _tokens(cmd):
        if tok.startswith("-") or "://" in tok:
            continue
        if tok.startswith(("/home/", "/mnt/", "/tmp/", "~")):
            warns.append(f"absolute local path {tok!r} in --cmd will not exist on the VM")
            continue
        if "/" not in tok and not tok.endswith(PATHLIKE_EXT):
            continue
        rel = Path(tok)
        if rel.is_absolute() or rel.parts[:1] == ("..",):
            continue
        packed = (not no_code) and (rel.parts[:1] and (rel.parts[0] in include_dirs or str(rel) in include_files))
        exists = (root / rel).exists()
        if packed and not exists and rel.suffix in PATHLIKE_EXT:
            warns.append(f"{tok} is referenced but does not exist locally")
        elif not packed and exists and rel.suffix in PATHLIKE_EXT:
            warns.append(
                f"{tok} exists locally but is NOT uploaded (code.tar.gz has only {', '.join(d + '/' for d in include_dirs)}, "
                f"{', '.join(include_files)}) — move it under scripts/ or fetch it in --cmd"
            )

    models = [m for m in _flag_values(cmd, "--model") + _flag_values(cmd, "--models") for m in m.split(",") if "/" in m]
    missing = [m for m in models if m not in hf_models]
    if missing and not no_hf_cache:
        warns.append(f"--model {', '.join(missing)} not passed as --hf-model: weights won't come from the GCS cache (needs NAT/download)")

    is_train = bool(re.search(r"run_exp\d+|train|sweep", cmd)) and "--smoke" not in cmd and "--help" not in cmd
    if backend == "cpu" and is_train and max_runtime_minutes > 45:
        warns.append("long training on a CPU VM: earlier exp17c/exp21 CPU runs hit the TTL with no JSON — prefer --backend gpu (or local GPU1 via `ccbg queue`)")
    if backend == "tpu" and (is_train or re.search(r"scripts/\S+\.py", cmd)) and "--help" not in cmd:
        warns.append("TPU/XLA with variable-length PyTorch hook code recompiles per shape (exp18/exp21 OOMs & timeouts) — use fixed-shape padding or --backend gpu")

    for script in scripts_in_command(cmd):
        src = script.read_text(encoding="utf-8", errors="replace")
        if max_runtime_minutes > 60 and not re.search(r"resume|checkpoint|ckpt", src, re.IGNORECASE):
            warns.append(f"{script.name} has no resume/checkpoint logic; a TTL hit or spot preemption after {max_runtime_minutes} min loses everything")
    return warns + smoke_notice(cmd)
