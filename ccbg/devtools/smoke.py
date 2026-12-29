"""`ccbg smoke <script> [-- args]` — fast pre-flight run of an experiment script.

Runs the script once in its reduced mode (`--smoke`, `--quick-smoke` or `--mini` when the script
supports one; otherwise with the reduced args you pass), then checks mechanically:
  * exit code 0 and no Traceback / OOM / NaN-grad markers in the log,
  * wall time and peak RSS (so you can extrapolate the full-run cost),
  * every JSON the run wrote parses, contains no NaN/Inf, keeps `*restore_diff*` <= tol,
    and contains any `--require-key` paths you name.
A record lands in `reports/smoke/<script>.json` (keyed by the script's content hash), so
`ccbg queue add` / `ccbg gcp run` can *mention* whether the exact script version passed.
It never blocks a launch.
"""
from __future__ import annotations

import json
import os
import re
import resource
import shlex
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ._common import (
    default_hf_env, file_sha1, find_python, fmt_duration, git_dirty_count, git_sha,
    load_json_lenient, nonfinite_paths, repo_root, tail_file, walk_leaves,
)

SMOKE_FLAGS = ("--smoke", "--quick-smoke", "--mini")
LOG_FAIL_PATTERNS = (
    (re.compile(r"Traceback \(most recent call last\)"), "python traceback in log"),
    (re.compile(r"(CUDA|HIP) out of memory|OutOfMemoryError|torch\.OutOfMemoryError"), "out-of-memory in log"),
    (re.compile(r"nan_grad_skips\W{1,4}([1-9]\d*)"), "nan_grad_skips > 0"),
    (re.compile(r"Segmentation fault|core dumped|HSA_STATUS_ERROR"), "native crash marker in log"),
)
JSON_PATH_RE = re.compile(r"([\w./-]+\.json)\b")


def smoke_dir() -> Path:
    return repo_root() / "reports" / "smoke"


def _record_path(script: Path) -> Path:
    return smoke_dir() / f"{script.stem}.json"


def detect_smoke_flag(script: Path) -> Optional[str]:
    try:
        src = script.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for flag in SMOKE_FLAGS:
        if re.search(r"""add_argument\(\s*['"]""" + re.escape(flag) + r"""['"]""", src):
            return flag
    return None


def _get_path(obj: Any, dotted: str) -> bool:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            break
    else:
        return True
    # fall back: any leaf path ending with the requested key
    return any(p == dotted or p.endswith("." + dotted) or p.endswith(dotted) for p, _ in walk_leaves(obj))


def check_json(path: Path, require_keys: Sequence[str] = (), restore_tol: float = 1e-6) -> Dict[str, Any]:
    info: Dict[str, Any] = {"path": str(path), "ok": True, "problems": []}
    try:
        data = load_json_lenient(path)
    except Exception as exc:  # noqa: BLE001
        info["ok"] = False
        info["problems"].append(f"unparseable JSON: {exc}")
        return info
    bad = nonfinite_paths(data)
    if bad:
        info["problems"].append(f"non-finite values: {', '.join(bad[:5])}")
    worst = 0.0
    for p, v in walk_leaves(data):
        if "restore_diff" in p.lower() and isinstance(v, (int, float)) and not isinstance(v, bool):
            worst = max(worst, abs(float(v)))
    if worst > restore_tol:
        info["problems"].append(f"max restore_diff {worst:.3g} > tol {restore_tol:g}")
    info["max_restore_diff"] = worst
    for key in require_keys:
        if not _get_path(data, key):
            info["problems"].append(f"missing required key {key!r}")
    info["ok"] = not info["problems"]
    return info


def _new_jsons(start: float, log_text: str, extra: Sequence[str], script_stem: str = "") -> List[Path]:
    root = repo_root()
    m_exp = re.search(r"exp\d+[a-z]?", script_stem)
    exp_tok = m_exp.group(0) if m_exp else None
    found: Dict[str, Path] = {}
    for p in list(extra):
        pp = Path(p) if Path(p).is_absolute() else root / p
        if pp.exists():
            found[str(pp.resolve())] = pp
    for m in JSON_PATH_RE.finditer(log_text):
        cand = Path(m.group(1))
        cand = cand if cand.is_absolute() else root / cand
        try:
            if cand.exists() and cand.stat().st_mtime >= start - 1:
                found[str(cand.resolve())] = cand
        except OSError:
            continue
    reports = root / "reports"
    if reports.is_dir():
        for cand in list(reports.glob("*.json")) + list(reports.glob("*/*.json")):
            if cand.parent.name == "smoke":
                continue
            # Other concurrent jobs also write to reports/: only accept files that look like ours.
            if not ("smoke" in cand.name or (exp_tok and exp_tok in cand.name)):
                continue
            try:
                if cand.stat().st_mtime >= start - 1:
                    found[str(cand.resolve())] = cand
            except OSError:
                continue
    return sorted(found.values())


def run_smoke(
    script: str,
    script_args: Sequence[str] = (),
    *,
    python: Optional[str] = None,
    timeout: int = 900,
    cpu: bool = False,
    gpu1: bool = False,
    auto_flag: bool = True,
    expect_json: Sequence[str] = (),
    require_keys: Sequence[str] = (),
    restore_tol: float = 1e-6,
    tail: int = 40,
    quiet: bool = False,
) -> Dict[str, Any]:
    root = repo_root()
    spath = Path(script)
    if not spath.is_absolute():
        spath = (Path.cwd() / spath) if (Path.cwd() / spath).exists() else root / spath
    if not spath.exists():
        raise SystemExit(f"script not found: {script}")

    args = list(script_args)
    flag = detect_smoke_flag(spath) if auto_flag else None
    notes: List[str] = []
    if flag and flag not in args:
        args.append(flag)
    elif not flag and auto_flag and not args:
        notes.append("script has no --smoke/--quick-smoke/--mini flag: running with the args given (pass reduced args after --)")

    interp = python or find_python()
    cmd = [interp, "-u", str(spath), *args]
    env = dict(os.environ)
    env.update(default_hf_env())
    env.setdefault("PYTHONHASHSEED", "0")
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
    elif gpu1:
        env["HIP_VISIBLE_DEVICES"] = "1"
        env.pop("ROCR_VISIBLE_DEVICES", None)

    logs = smoke_dir() / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = logs / f"{spath.stem}_{stamp}.log"
    if not quiet:
        print(f"[smoke] {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
        print(f"[smoke] log: {log_path}  timeout: {timeout}s  device: {'cpu' if cpu else ('gpu1' if gpu1 else 'inherit')}", flush=True)

    start = time.time()
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen(cmd, cwd=str(root), env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except Exception:  # noqa: BLE001
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
    wall = time.time() - start
    peak_rss_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024.0

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    reasons: List[str] = []
    if timed_out:
        reasons.append(f"timed out after {timeout}s")
    elif proc.returncode != 0:
        reasons.append(f"exit code {proc.returncode}")
    for pat, why in LOG_FAIL_PATTERNS:
        if pat.search(log_text):
            reasons.append(why)

    outputs = [check_json(p, require_keys, restore_tol) for p in _new_jsons(start, log_text, expect_json, spath.stem)]
    for o in outputs:
        for prob in o["problems"]:
            reasons.append(f"{Path(o['path']).name}: {prob}")
    if not outputs and (expect_json or require_keys):
        reasons.append("no output JSON found (expected via --expect-json/--require-key)")
    elif not outputs:
        notes.append("no new JSON detected under reports/ — pass --expect-json if the script writes elsewhere")

    record = {
        "status": "PASS" if not reasons else "FAIL",
        "script": str(spath.relative_to(root)) if spath.is_relative_to(root) else str(spath),
        "script_sha1": file_sha1(spath),
        "git_sha": git_sha(),
        "git_dirty_files": git_dirty_count(),
        "cmd": cmd,
        "device": "cpu" if cpu else ("gpu1" if gpu1 else "inherit"),
        "wall_s": round(wall, 2),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "exit_code": None if timed_out else proc.returncode,
        "reasons": reasons,
        "notes": notes,
        "outputs": outputs,
        "log": str(log_path),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    rp = _record_path(spath)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(record, indent=2), encoding="utf-8")

    if not quiet:
        print(f"[smoke] {record['status']}  wall={fmt_duration(wall)}  peak_rss={peak_rss_mb:.0f} MB  outputs={len(outputs)}")
        for o in outputs:
            mark = "ok" if o["ok"] else "PROBLEM"
            print(f"  - {o['path']} [{mark}] max_restore_diff={o.get('max_restore_diff', 0):.3g}")
        for r in reasons:
            print(f"  ✗ {r}")
        for n in notes:
            print(f"  · {n}")
        if reasons:
            print(f"--- last {tail} log lines ---")
            print(tail_file(log_path, tail))
        print(f"[smoke] record: {rp}")
    return record


def latest_record(script: Path) -> Optional[Dict[str, Any]]:
    rp = _record_path(script)
    if not rp.exists():
        return None
    try:
        return json.loads(rp.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def scripts_in_command(cmd: str) -> List[Path]:
    root = repo_root()
    out = []
    for tok in re.findall(r"[\w./-]+\.py\b", cmd):
        p = Path(tok)
        p = p if p.is_absolute() else root / p
        if p.exists() and p.parent.name == "scripts":
            out.append(p)
    return out


def smoke_notice(cmd: str) -> List[str]:
    """Advisory one-liners about smoke status of scripts referenced in a launch command."""
    msgs = []
    for script in scripts_in_command(cmd):
        rec = latest_record(script)
        rel = script.name
        if rec is None:
            msgs.append(f"[smoke] note: no smoke record for {rel} (consider `ccbg smoke scripts/{rel}` first)")
        elif rec.get("script_sha1") != file_sha1(script):
            msgs.append(f"[smoke] note: {rel} changed since its last smoke run ({rec.get('status')} @ {rec.get('finished_at')})")
        elif rec.get("status") != "PASS":
            msgs.append(f"[smoke] note: last smoke run of {rel} FAILED: {'; '.join(rec.get('reasons', [])[:2])}")
        else:
            msgs.append(f"[smoke] {rel}: PASS for this exact version (wall {rec.get('wall_s')}s, rss {rec.get('peak_rss_mb')} MB)")
    return msgs


def cmd_smoke(args) -> int:
    script_args = list(args.script_args or [])
    if script_args and script_args[0] == "--":
        script_args = script_args[1:]
    rec = run_smoke(
        args.script, script_args, python=args.python, timeout=args.timeout, cpu=args.cpu, gpu1=args.gpu1,
        auto_flag=not args.no_auto_flag, expect_json=args.expect_json or [], require_keys=args.require_key or [],
        restore_tol=args.restore_tol, tail=args.tail,
    )
    return 0 if rec["status"] == "PASS" else 1
