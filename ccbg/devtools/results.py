"""`ccbg results summary|compare` — compact, token-cheap view of experiment result JSONs.

Replaces ad-hoc inline `python -c "import json; ..."` inspection: prints run metadata, headline
metrics (accuracy/recall/AUROC/PPL/restore_diff/...), list summaries, and non-finite values.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from ._common import fmt_num, load_json_lenient, nonfinite_paths

HEADLINE_RE = re.compile(
    r"(acc|recall|(^|[._])em($|[._])|exact|auroc|auc|f1|ece|ppl|perplex|restore_diff|bits|_kb|_mb|"
    r"precision|retention|flip|pass_rate|block_rate|abstain|bleed|success|reliab|general|locality|"
    r"spec|portab|score|delta|gain|drop|elapsed|wall)",
    re.IGNORECASE,
)
META_KEYS = (
    "experiment", "exp", "model", "model_id", "tag", "dtype", "device", "seed", "seeds", "smoke",
    "arch", "phase", "git_sha", "timestamp", "date", "elapsed_s", "elapsed_sec", "total_elapsed_s",
)


def _flatten(obj: Any, prefix: str = "", out: Optional[Dict[str, Any]] = None, max_list: int = 6) -> Dict[str, Any]:
    if out is None:
        out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out, max_list)
    elif isinstance(obj, list):
        if obj and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in obj):
            if len(obj) <= max_list:
                out[prefix] = obj
            else:
                fin = [float(x) for x in obj if math.isfinite(float(x))]
                mean = sum(fin) / len(fin) if fin else float("nan")
                out[prefix] = f"[n={len(obj)} mean={fmt_num(mean)} min={fmt_num(min(fin) if fin else float('nan'))} max={fmt_num(max(fin) if fin else float('nan'))}]"
        elif obj and all(isinstance(x, dict) for x in obj):
            for i, v in enumerate(obj[:max_list]):
                tag = v.get("name") or v.get("arm") or v.get("tag") or v.get("model") or i
                _flatten(v, f"{prefix}[{tag}]", out, max_list)
            if len(obj) > max_list:
                out[f"{prefix}[...]"] = f"(+{len(obj) - max_list} more items)"
        elif obj:
            out[prefix] = f"[{len(obj)} items]" if len(obj) > max_list else obj
    else:
        out[prefix] = obj
    return out


def _meta(data: Any) -> List[Tuple[str, Any]]:
    found: List[Tuple[str, Any]] = []
    if not isinstance(data, dict):
        return found
    scopes = [("", data)] + [(k, v) for k, v in data.items() if isinstance(v, dict) and k in ("meta", "config", "args", "run", "setup")]
    for scope, d in scopes:
        for k in META_KEYS:
            if k in d and not isinstance(d[k], (dict, list)):
                found.append((f"{scope}.{k}" if scope else k, d[k]))
    rec = data.get("recipe") if isinstance(data, dict) else None
    if isinstance(rec, dict):
        found.append(("recipe", f"{rec.get('name')} overrides={rec.get('overrides', {})}"))
    return found


def summarize(path: Path, grep: Optional[str] = None, limit: int = 40, show_all: bool = False) -> str:
    try:
        data = load_json_lenient(path)
    except Exception as exc:  # noqa: BLE001
        return f"== {path}: unreadable JSON ({exc})"
    flat = _flatten(data)
    pat = re.compile(grep, re.IGNORECASE) if grep else None
    lines = [f"== {path}  ({path.stat().st_size // 1024} KB, {len(flat)} leaves)"]
    meta = _meta(data)
    if meta:
        lines.append("  meta: " + ", ".join(f"{k}={v}" for k, v in meta))
    picked: List[Tuple[str, Any]] = []
    for k, v in flat.items():
        if pat is not None:
            if pat.search(k):
                picked.append((k, v))
        elif show_all or (HEADLINE_RE.search(k.split(".")[-1]) and isinstance(v, (int, float, str, list)) and not isinstance(v, bool)):
            if isinstance(v, str) and not v.startswith("[n="):
                continue
            picked.append((k, v))
    for k, v in picked[:limit]:
        val = "[" + ", ".join(fmt_num(x) for x in v) + "]" if isinstance(v, list) else fmt_num(v)
        lines.append(f"  {k:<64} {val}")
    if len(picked) > limit:
        lines.append(f"  ... {len(picked) - limit} more (use --limit/--grep)")
    if not picked:
        lines.append("  (no headline metrics matched; try --grep or --all)")
    bad = nonfinite_paths(data)
    if bad:
        lines.append(f"  !! non-finite values: {', '.join(bad[:8])}{' ...' if len(bad) > 8 else ''}")
    return "\n".join(lines)


def compare(paths: Iterable[Path], grep: Optional[str] = None, limit: int = 60) -> str:
    flats = []
    names = []
    for p in paths:
        try:
            flats.append(_flatten(load_json_lenient(p)))
            names.append(p.stem[-28:])
        except Exception as exc:  # noqa: BLE001
            return f"cannot read {p}: {exc}"
    pat = re.compile(grep, re.IGNORECASE) if grep else HEADLINE_RE
    keys = []
    for k in flats[0]:
        if not pat.search(k if grep else k.split(".")[-1]):
            continue
        vals = [f.get(k) for f in flats]
        if sum(v is not None for v in vals) >= 2 and any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            keys.append(k)
    w = max([len(k) for k in keys[:limit]] + [10])
    out = [f"{'metric':<{w}}  " + "  ".join(f"{n:>14}" for n in names)]
    for k in keys[:limit]:
        out.append(f"{k:<{w}}  " + "  ".join(f"{fmt_num(f.get(k)) if f.get(k) is not None else '-':>14}" for f in flats))
    if len(keys) > limit:
        out.append(f"... {len(keys) - limit} more shared metrics")
    return "\n".join(out)


def cmd_results(args) -> int:
    paths = [Path(p) for p in args.paths]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f"missing: {', '.join(missing)}")
        return 2
    if args.results_action == "compare":
        print(compare(paths, grep=args.grep, limit=args.limit))
    else:
        for p in paths:
            print(summarize(p, grep=args.grep, limit=args.limit, show_all=args.all))
    return 0
