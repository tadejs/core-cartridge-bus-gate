"""`ccbg watch <target>` — block until a long job finishes, then print one compact summary.

Targets:
  42                 pueue task id(s)            (same as `ccbg queue wait 42`)
  gcp:<run_id>       a `ccbg gcp run --no-wait` run (polls GCS status.json; prints only state changes)
  pid:<pid>          any local process; use --log FILE to tail its log at the end

Run it as ONE shell command (with a notification timeout) instead of waking an agent on timers:
    python3 -m ccbg watch gcp:rc-20261229-...-exp21 --pull
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import List, Optional

from ._common import fmt_duration, tail_file, tail_text


def watch_pid(pid: int, log: Optional[str], timeout: int, poll: int, tail: int) -> int:
    t0 = time.time()
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        except PermissionError:
            pass
        if timeout and time.time() - t0 > timeout:
            print(f"[watch] pid {pid} still running after {fmt_duration(time.time() - t0)}")
            if log:
                print(tail_file(Path(log), min(tail, 10)))
            return 124
        time.sleep(poll)
    print(f"=== pid {pid} exited after ≥{fmt_duration(time.time() - t0)} of watching ===")
    if log:
        print(tail_file(Path(log), tail))
    return 0


def watch_gcp(run_id: str, *, project: Optional[str], bucket: Optional[str], timeout: int, poll: int, tail: int, pull: bool) -> int:
    import json

    from .. import gcp
    from .results import summarize

    ns = argparse.Namespace(project=project, bucket=bucket)
    gcp._resolve_project_and_bucket(ns)  # noqa: SLF001
    run_gcs = f"gs://{ns.bucket}/runs/{run_id}"
    t0 = time.time()
    last = None
    status = {}
    while True:
        text = gcp._gcs_read_text(f"{run_gcs}/status.json")  # noqa: SLF001
        state = "booting"
        if text:
            try:
                status = json.loads(text)
                state = status.get("state", "unknown")
            except json.JSONDecodeError:
                state = "unparseable-status"
        if state != last:
            print(f"[watch] {fmt_duration(time.time() - t0):>7}  state={state}", flush=True)
            last = state
        if state in ("done", "failed"):
            break
        if timeout and time.time() - t0 > timeout:
            print(f"[watch] timeout after {fmt_duration(time.time() - t0)} (state={state}); VM keeps its own TTL")
            return 124
        time.sleep(poll)
    log = gcp._gcs_read_text(f"{run_gcs}/run.log") or ""  # noqa: SLF001
    print(f"=== {run_id}: {state} exit_code={status.get('exit_code')} ===")
    print(tail_text(log, tail))
    if pull:
        dest = gcp._pull_run(ns.bucket, run_id, gcp.DEFAULT_LOCAL_OUT)  # noqa: SLF001
        print(f"[watch] pulled -> {dest}")
        res = sorted((dest / "results").rglob("*.json")) if (dest / "results").exists() else []
        for p in res[:3]:
            print(summarize(p, limit=15))
    return 0 if state == "done" and status.get("exit_code", 0) in (0, None) else 1


def cmd_watch(args) -> int:
    targets: List[str] = args.targets
    if all(t.isdigit() for t in targets):
        from .queue import queue_wait

        return queue_wait([int(t) for t in targets], timeout=args.timeout, poll=args.poll or 20, tail=args.tail)
    if len(targets) != 1:
        raise SystemExit("watch one gcp:/pid: target at a time (or several pueue ids)")
    t = targets[0]
    if t.startswith("gcp:"):
        return watch_gcp(t[4:], project=args.project, bucket=args.bucket, timeout=args.timeout,
                         poll=args.poll or 30, tail=args.tail, pull=args.pull)
    if t.startswith("pid:"):
        return watch_pid(int(t[4:]), args.log, args.timeout, args.poll or 15, args.tail)
    raise SystemExit(f"unknown target {t!r}: use <pueue id>, gcp:<run_id> or pid:<pid>")
