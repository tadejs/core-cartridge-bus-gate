"""`ccbg queue add|ls|wait|log` — one GPU queue for every session, and blocking waits.

All local GPU work goes through pueue group `gpub` (parallel=1) wrapped in
`scripts/gpu1_pueue_run.sh` (pins HIP_VISIBLE_DEVICES=1, waits for GPU[1] to be idle).
That serialises jobs across *all* agent conversations, which prevents the dual-GPU reboots and
VRAM collisions seen in the retrospective.

`ccbg queue wait <id>` blocks in the shell (cheap) and prints ONE compact summary at the end
(status, runtime, last log lines, result-JSON headline metrics). Agents should run it as a single
`run_command` with `NotificationTimeoutSeconds` instead of waking up on timers to poll.
"""
from __future__ import annotations

import json
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ._common import find_pueue, find_python, fmt_duration, main_repo_root, repo_root, tail_text

GPU_GROUP = "gpub"
CPU_GROUP = "cpu"
GPU_WRAPPER = "scripts/gpu1_pueue_run.sh"
RESULT_JSON_RE = re.compile(r"((?:/[\w.-]+)+\.json|(?:reports|results)/[\w./-]+\.json)")


class PueueError(RuntimeError):
    pass


def _pueue(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    exe = find_pueue()
    if not exe:
        raise PueueError("pueue not found (looked in PATH, ~/.cargo/bin, ~/.local/bin)")
    res = subprocess.run([exe, *args], text=True, capture_output=True, check=False, timeout=60)
    if check and res.returncode != 0:
        raise PueueError(f"pueue {' '.join(args)} failed: {res.stderr.strip() or res.stdout.strip()}")
    return res


def pueue_state() -> Dict[str, Any]:
    return json.loads(_pueue("status", "--json").stdout)


def parse_status(status: Any) -> Tuple[str, Optional[str], Optional[str], Optional[str]]:
    """-> (state, result, start, end). state in Queued/Stashed/Running/Paused/Done/Locked."""
    if isinstance(status, str):
        return status, None, None, None
    if isinstance(status, dict) and status:
        state, body = next(iter(status.items()))
        body = body if isinstance(body, dict) else {}
        result = body.get("result")
        if isinstance(result, dict):
            k, v = next(iter(result.items()))
            result = f"{k}({v})"
        return state, result, body.get("start"), body.get("end")
    return "Unknown", None, None, None


def _ts(s: Optional[str]) -> Optional[float]:
    if not s:
        return None
    try:
        s2 = re.sub(r"(\.\d{6})\d+", r"\1", s)
        return datetime.fromisoformat(s2).timestamp()
    except ValueError:
        return None


def _runtime(start: Optional[str], end: Optional[str]) -> str:
    a = _ts(start)
    if a is None:
        return "-"
    b = _ts(end) or time.time()
    return fmt_duration(b - a)


def is_repo_task(task: Dict[str, Any]) -> bool:
    path = str(task.get("path", ""))
    roots = {str(main_repo_root()), str(repo_root())}
    return any(path.startswith(r) for r in roots) or "reasoning-core" in path


def queue_add(
    cmd: Sequence[str], *, label: Optional[str] = None, group: str = GPU_GROUP, guard: bool = True,
    after: Sequence[int] = (), cwd: Optional[Path] = None, quiet: bool = False,
) -> int:
    from .smoke import smoke_notice

    cmd = list(cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("empty command")
    notes: List[str] = []
    if cmd[0] in ("python", "python3"):
        py = find_python()
        if "/.venv" in py:
            notes.append(f"[queue] using {py} instead of bare `{cmd[0]}`")
            cmd[0] = py
    if group == GPU_GROUP and guard:
        cmd = ["bash", GPU_WRAPPER, *cmd]
    workdir = cwd or repo_root()
    if group == GPU_GROUP and guard and not (workdir / GPU_WRAPPER).exists():
        raise SystemExit(f"{GPU_WRAPPER} not found under {workdir}")
    args = ["add", "-p", "-g", group, "-w", str(workdir)]
    if label:
        args += ["-l", label]
    for a in after:
        args += ["-a", str(a)]
    args += ["--", " ".join(shlex.quote(c) for c in cmd)]
    task_id = int(_pueue(*args).stdout.strip().split()[-1])
    if not quiet:
        for n in notes:
            print(n)
        print(f"[queue] added task {task_id} to group '{group}'{' (label ' + label + ')' if label else ''}")
        for msg in smoke_notice(" ".join(cmd)):
            print(msg)
        try:
            st = pueue_state()
            gstat = st.get("groups", {}).get(group, {}).get("status")
            ahead = [t for t in st["tasks"].values() if t.get("group") == group and parse_status(t["status"])[0] in ("Running", "Queued") and int(t["id"]) < task_id]
            if gstat == "Paused":
                print(f"[queue] WARNING: group '{group}' is PAUSED — task will not start until `pueue start -g {group}`")
            if ahead:
                print(f"[queue] {len(ahead)} task(s) ahead in '{group}': " + ", ".join(f"{t['id']}:{t.get('label') or ''}" for t in ahead[:6]))
        except Exception:  # noqa: BLE001
            pass
        print(f"[queue] wait with: python3 -m ccbg queue wait {task_id}")
    return task_id


def queue_ls(show_all: bool = False, n: int = 15) -> str:
    st = pueue_state()
    tasks = sorted(st["tasks"].values(), key=lambda t: int(t["id"]))
    if not show_all:
        tasks = [t for t in tasks if is_repo_task(t)]
    active = [t for t in tasks if parse_status(t["status"])[0] != "Done"]
    done = [t for t in tasks if parse_status(t["status"])[0] == "Done"][-max(0, n - len(active)):]
    rows = sorted(active + done, key=lambda t: int(t["id"]))
    lines = []
    paused = [g for g, v in st.get("groups", {}).items() if v.get("status") == "Paused"]
    if paused:
        lines.append(f"paused groups: {', '.join(paused)}")
    lines.append(f"{'id':>4} {'group':<7} {'state':<22} {'runtime':>8}  label / command")
    for t in rows:
        state, result, start, end = parse_status(t["status"])
        s = state if state != "Done" else f"Done:{result}"
        cmd = t.get("command", "")
        cmd = re.sub(r"^bash scripts/gpu1_pueue_run\.sh\s+", "[gpu1] ", cmd)
        cmd = re.sub(r"\S*/\.venv(-rocm)?/bin/python\s+(-u\s+)?", "py ", cmd)
        lab = t.get("label") or ""
        lines.append(f"{t['id']:>4} {t.get('group', ''):<7} {s:<22} {_runtime(start, end):>8}  {lab + ': ' if lab else ''}{cmd[:90]}")
    return "\n".join(lines)


def task_log(task_id: int, lines: int = 30) -> str:
    res = _pueue("log", "--json", "-l", str(lines), str(task_id), check=False)
    if res.returncode != 0:
        return res.stderr.strip()
    try:
        data = json.loads(res.stdout)
        entry = data.get(str(task_id)) or next(iter(data.values()))
        return (entry.get("output") or "").rstrip()
    except Exception:  # noqa: BLE001
        return res.stdout


def _result_jsons(log: str, workdir: str) -> List[Path]:
    out: List[Path] = []
    for m in RESULT_JSON_RE.finditer(log):
        p = Path(m.group(1))
        p = p if p.is_absolute() else Path(workdir) / p
        if p.exists() and p not in out:
            out.append(p)
    return out[-3:]


def queue_wait(ids: Sequence[int], *, timeout: int = 0, poll: int = 20, tail: int = 30, summarize_results: bool = True) -> int:
    from .results import summarize

    pending = [int(i) for i in ids]
    t0 = time.time()
    warned_paused: set = set()
    last_print = 0.0
    finals: Dict[int, Dict[str, Any]] = {}
    while pending:
        st = pueue_state()
        for tid in list(pending):
            task = st["tasks"].get(str(tid))
            if task is None:
                print(f"[wait] task {tid} not found")
                pending.remove(tid)
                finals[tid] = {"result": "Missing"}
                continue
            state, result, start, end = parse_status(task["status"])
            grp = task.get("group")
            if state in ("Queued", "Stashed") and st.get("groups", {}).get(grp, {}).get("status") == "Paused" and tid not in warned_paused:
                print(f"[wait] WARNING: task {tid} is queued in PAUSED group '{grp}' — it will never start on its own (`pueue start -g {grp}`)", flush=True)
                warned_paused.add(tid)
            if state == "Done":
                pending.remove(tid)
                finals[tid] = {"task": task, "result": result, "start": start, "end": end}
        if not pending:
            break
        if timeout and time.time() - t0 > timeout:
            print(f"[wait] timeout after {fmt_duration(time.time() - t0)}; still pending: {pending}")
            print(queue_ls(n=len(pending) + 2))
            return 124
        if time.time() - last_print > 1800:  # heartbeat every 30 min (cheap: shell output only)
            print(f"[wait] {fmt_duration(time.time() - t0)} elapsed; pending {pending}", flush=True)
            last_print = time.time()
        time.sleep(poll)

    rc = 0
    for tid, info in finals.items():
        task = info.get("task")
        if task is None:
            rc = 1
            continue
        ok = info["result"] == "Success"
        rc = rc if ok else 1
        print(f"=== task {tid} {task.get('label') or ''}: {info['result']} after {_runtime(info['start'], info['end'])} ===")
        log = task_log(tid, lines=max(tail, 200))
        print(tail_text(log, tail))
        if summarize_results and ok:
            for p in _result_jsons(log, task.get("path", str(repo_root()))):
                print(summarize(p, limit=15))
    return rc


def cmd_queue(args) -> int:
    action = args.queue_action
    try:
        if action == "add":
            group = CPU_GROUP if args.cpu else args.group
            queue_add(args.cmd, label=args.label, group=group, guard=not (args.no_guard or args.cpu), after=args.after or [])
            return 0
        if action == "ls":
            print(queue_ls(show_all=args.all, n=args.n))
            return 0
        if action == "wait":
            return queue_wait(args.ids, timeout=args.timeout, poll=args.poll, tail=args.tail)
        if action == "log":
            print(task_log(args.id, lines=args.lines))
            return 0
    except PueueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    raise SystemExit(f"unknown queue action {action}")
