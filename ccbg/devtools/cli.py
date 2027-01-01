"""argparse wiring for the ccbg.devtools subcommands (lazy: no heavy imports at parse time)."""
from __future__ import annotations

import argparse
from typing import Callable


def _lazy(module: str, func: str) -> Callable[[argparse.Namespace], int]:
    def run(args: argparse.Namespace) -> int:
        import importlib

        return int(getattr(importlib.import_module(f"ccbg.devtools.{module}"), func)(args) or 0)

    return run


def register_devtools(sub: argparse._SubParsersAction) -> None:  # noqa: SLF001
    from ..recipes import CANONICAL, RECIPES

    # smoke
    p = sub.add_parser("smoke", help="1-batch pre-flight run of an experiment script with mechanical checks",
                       description="Run a script in reduced mode (--smoke/--quick-smoke/--mini auto-added when supported) and check "
                                   "exit code, log markers, NaN/Inf + restore_diff in output JSONs, wall time and peak RSS. "
                                   "Options go BEFORE the script; script args after it (optionally after --).")
    p.add_argument("--timeout", type=int, default=900, help="Kill after N seconds (default 900)")
    dev = p.add_mutually_exclusive_group()
    dev.add_argument("--cpu", action="store_true", help="Hide GPUs (CUDA/HIP_VISIBLE_DEVICES='')")
    dev.add_argument("--gpu1", action="store_true", help="Pin HIP_VISIBLE_DEVICES=1 (use only when GPU1 is free; see `ccbg queue ls`)")
    p.add_argument("--python", default=None, help="Interpreter (default: .venv/bin/python if present)")
    p.add_argument("--no-auto-flag", action="store_true", help="Do not auto-append --smoke/--quick-smoke/--mini")
    p.add_argument("--expect-json", action="append", help="Output JSON path to check (repeatable)")
    p.add_argument("--require-key", action="append", help="Dotted key that must exist in the output JSON (repeatable)")
    p.add_argument("--restore-tol", type=float, default=1e-6, help="Max allowed |restore_diff| (default 1e-6)")
    p.add_argument("--tail", type=int, default=40, help="Log lines shown on failure")
    p.add_argument("script")
    p.add_argument("script_args", nargs=argparse.REMAINDER)
    p.set_defaults(devtool_func=_lazy("smoke", "cmd_smoke"))

    # queue
    q = sub.add_parser("queue", help="Shared pueue GPU/CPU queue: add | ls | wait | log")
    qs = q.add_subparsers(dest="queue_action", required=True)
    qa = qs.add_parser("add", help="Queue a command via `pq gpu` (default group `gpus`, pooled with flock + idle guard)")
    qa.add_argument("-l", "--label", default=None)
    qa.add_argument("-g", "--group", default="gpus", help="pueue group (default `gpus` via `pq gpu`)")
    qa.add_argument("--cpu", action="store_true", help="Queue via `pq cpu` (group `cpu`, GPUs hidden)")
    qa.add_argument("--no-guard", action="store_true", help="Pass --no-guard to `pq gpu` (still holds kernel flock)")
    qa.add_argument("-a", "--after", type=int, action="append", help="Start after task id (repeatable)")
    qa.add_argument("cmd", nargs=argparse.REMAINDER, help="Command (after --)")
    ql = qs.add_parser("ls", help="Compact list of this repo's tasks (+ paused-group warnings)")
    ql.add_argument("--all", action="store_true", help="Include tasks from other projects")
    ql.add_argument("-n", type=int, default=15, help="Max rows (active tasks always shown)")
    qw = qs.add_parser("wait", help="Block until task(s) finish; print one compact summary")
    qw.add_argument("ids", type=int, nargs="+")
    qw.add_argument("--timeout", type=int, default=0, help="Give up after N seconds (exit 124); 0 = no limit")
    qw.add_argument("--poll", type=int, default=20, help="Seconds between local pueue checks")
    qw.add_argument("--tail", type=int, default=30)
    qg = qs.add_parser("log", help="Last N lines of a task's output")
    qg.add_argument("id", type=int)
    qg.add_argument("-n", "--lines", type=int, default=40)
    q.set_defaults(devtool_func=_lazy("queue", "cmd_queue"))

    # watch
    w = sub.add_parser("watch", help="Block until a pueue task / gcp run / pid finishes; print one summary",
                       description="Targets: <pueue id>..., gcp:<run_id>, pid:<pid>. Use as ONE shell call instead of timer polling.")
    w.add_argument("targets", nargs="+")
    w.add_argument("--timeout", type=int, default=0, help="Give up after N seconds (exit 124); 0 = no limit")
    w.add_argument("--poll", type=int, default=0, help="Seconds between checks (default: 20 pueue, 30 gcp, 15 pid)")
    w.add_argument("--tail", type=int, default=40)
    w.add_argument("--pull", action="store_true", help="gcp: download results and summarize JSONs when done")
    w.add_argument("--log", default=None, help="pid: log file to tail at the end")
    w.add_argument("--project", default=None)
    w.add_argument("--bucket", default=None)
    w.set_defaults(devtool_func=_lazy("watch", "cmd_watch"))

    # results
    r = sub.add_parser("results", help="Compact summary/comparison of result JSONs")
    rs = r.add_subparsers(dest="results_action", required=True)
    for name, hlp in (("summary", "Headline metrics + metadata + non-finite warnings"), ("compare", "Side-by-side table of shared headline metrics")):
        rp = rs.add_parser(name, help=hlp)
        rp.add_argument("paths", nargs="+")
        rp.add_argument("--grep", default=None, help="Regex on flattened key paths")
        rp.add_argument("--limit", type=int, default=40)
        rp.add_argument("--all", action="store_true", help="summary: show every numeric leaf")
    r.set_defaults(devtool_func=_lazy("results", "cmd_results"))

    # status
    s = sub.add_parser("status", help="Print/refresh docs/STATUS.md (handoff file for fresh conversations)")
    s.add_argument("--write", action="store_true", help="Write docs/STATUS.md (keeps the MANUAL block)")
    s.add_argument("--auto-only", action="store_true", help="Print only the auto-generated block")
    s.set_defaults(devtool_func=_lazy("status", "cmd_status"))

    # context-pack
    c = sub.add_parser("context-pack", help="Compact code/env map for subagent prompts (or --symbol lookup)")
    c.add_argument("--out", default=None, help="Write to file (e.g. docs/ARCHITECTURE.md) instead of stdout")
    c.add_argument("--symbol", default=None, help="Regex: print full signature/docstring/line range of matching defs")
    c.add_argument("--modules", default=None, help="Comma-separated ccbg module stems to include (e.g. operators,splice)")
    c.add_argument("--no-scripts", action="store_true", help="Omit the scripts/ section")
    c.add_argument("--private", action="store_true", help="Include _private functions")
    c.set_defaults(devtool_func=_lazy("context_pack", "cmd_context_pack"))

    # lint-bib
    b = sub.add_parser("lint-bib", help="Verify BibTeX entries against arXiv/Crossref (+ structural checks)")
    b.add_argument("bib", nargs="?", default=None, help="Default: paper/references.bib")
    b.add_argument("--offline", action="store_true", help="Structural checks only (no network)")
    b.add_argument("--keys", default=None, help="Comma-separated subset of keys")
    b.add_argument("--refresh", action="store_true", help="Ignore .cache/bib_lint.json")
    b.add_argument("--delay", type=float, default=1.0, help="Seconds between network lookups")
    b.add_argument("-v", "--verbose", action="store_true", help="Also print OK entries")
    b.set_defaults(devtool_func=_lazy("bib", "cmd_lint_bib"))

    # recipe
    rc = sub.add_parser("recipe", help="Canonical training recipes: list | show | diff")
    rcs = rc.add_subparsers(dest="recipe_action", required=True)
    rcs.add_parser("list", help="List recipes")
    rsh = rcs.add_parser("show", help="Show one recipe")
    rsh.add_argument("name", nargs="?", default=CANONICAL, choices=sorted(RECIPES))
    rsh.add_argument("--json", action="store_true")
    rdf = rcs.add_parser("diff", help="Report drift of scripts (AST) or result JSONs from a recipe")
    rdf.add_argument("paths", nargs="+")
    rdf.add_argument("--against", default=CANONICAL, choices=sorted(RECIPES))
    rc.set_defaults(devtool_func=_lazy("recipe_diff", "cmd_recipe"))
