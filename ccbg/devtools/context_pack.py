"""`ccbg context-pack` — compact code map for subagent prompts (instead of re-reading big files).

Default output (~300–600 lines): environment rules, ccbg/ module map with public signatures and
one-line docstrings, experiment scripts with their reduced-mode flags, data files, key docs.

`ccbg context-pack --symbol build_value_masked_kl_mlp_db` prints the full signature, docstring
and line range of matching symbols — read just those lines with read_file afterwards.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import List, Optional

from ._common import find_python, main_repo_root, repo_root

ENV_RULES = """\
## Environment rules
- Python for ML/GPU work: `{py}` (system `python3` is fine for `ccbg gcp|queue|watch|status|results|recipe|smoke` itself).
- Local GPU: GPU[1] only (GPU[0] drives the display). Queue every GPU job: `python3 -m ccbg queue add -l <label> -- python scripts/<exp>.py ...`
  (pueue group `gpub`, wrapped by `scripts/gpu1_pueue_run.sh`; sets HIP_VISIBLE_DEVICES=1 and HF_HOME on bulk storage).
- Never use bfloat16 on ROCm gfx1030; use float32 (float16 only where validated).
- Wait for jobs with `python3 -m ccbg queue wait <id>` / `python3 -m ccbg watch gcp:<run_id>` (one blocking call, no polling).
- Smoke-test before long runs: `python3 -m ccbg smoke scripts/<exp>.py [-- reduced args]`.
- Hyper-parameters: `ccbg.recipes` (`python3 -m ccbg recipe show canonical`); check drift with `python3 -m ccbg recipe diff <script>`.
- Results: `python3 -m ccbg results summary reports/<file>.json` (never dump whole JSONs into context).
"""


def _first_line(doc: Optional[str]) -> str:
    if not doc:
        return ""
    for ln in doc.strip().splitlines():
        if ln.strip():
            return ln.strip()[:100]
    return ""


def _sig(node: ast.AST, max_len: int = 110, full: bool = False) -> str:
    """Compact signature: names + short defaults, no annotations (full=True keeps annotations)."""
    if full:
        try:
            args = re.sub(r"\s+", " ", ast.unparse(node.args))  # type: ignore[attr-defined]
            ret = " -> " + ast.unparse(node.returns) if getattr(node, "returns", None) is not None else ""  # type: ignore[attr-defined]
            return f"({args}){ret}"
        except Exception:  # noqa: BLE001
            return "(...)"
    a = node.args  # type: ignore[attr-defined]
    parts: List[str] = []
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)

    def _d(d: Optional[ast.AST]) -> str:
        if d is None:
            return ""
        try:
            s = ast.unparse(d)  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            s = "…"
        return "=" + (s if len(s) <= 14 else "…")

    for arg, d in zip(pos, defaults):
        if arg.arg in ("self", "cls"):
            continue
        parts.append(arg.arg + _d(d))
    if a.vararg:
        parts.append("*" + a.vararg.arg)
    elif a.kwonlyargs:
        parts.append("*")
    for arg, d in zip(a.kwonlyargs, a.kw_defaults):
        parts.append(arg.arg + _d(d))
    if a.kwarg:
        parts.append("**" + a.kwarg.arg)
    s = "(" + ", ".join(parts) + ")"
    return s if len(s) <= max_len else s[: max_len - 2] + "…)"


def module_map(path: Path, root: Path, private: bool = False) -> List[str]:
    src = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"### {path.relative_to(root)} (syntax error: {exc})"]
    n = src.count("\n") + 1
    out = [f"### `{path.relative_to(root)}` ({n} lines) — {_first_line(ast.get_docstring(tree))}"]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("_") and not private:
                continue
            out.append(f"- `{node.name}{_sig(node)}` L{node.lineno} — {_first_line(ast.get_docstring(node))}")
        elif isinstance(node, ast.ClassDef):
            if node.name.startswith("_") and not private:
                continue
            methods = [m.name for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not m.name.startswith("_") or m.name == "__init__")]
            out.append(f"- class `{node.name}` L{node.lineno} — {_first_line(ast.get_docstring(node))}" + (f" | methods: {', '.join(methods[:12])}" if methods else ""))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name) and t.id.isupper() and not t.id.startswith("_")]
            for name in names:
                try:
                    val = ast.unparse(node.value)  # type: ignore[attr-defined]
                except Exception:  # noqa: BLE001
                    val = "…"
                val = re.sub(r"\s+", " ", val)
                out.append(f"- const `{name}` = {val[:80] + ('…' if len(val) > 80 else '')}")
    return out


def scripts_map(root: Path) -> List[str]:
    out = ["## Experiment scripts (`scripts/run_exp*.py`)"]
    for p in sorted((root / "scripts").glob("run_exp*.py")):
        src = p.read_text(encoding="utf-8", errors="replace")
        try:
            doc = _first_line(ast.get_docstring(ast.parse(src)))
        except SyntaxError:
            doc = "(syntax error)"
        flags = [f for f in ("--smoke", "--quick-smoke", "--mini", "--resume") if re.search(r"""['"]""" + re.escape(f) + r"""['"]""", src)]
        out.append(f"- `{p.name}` ({src.count(chr(10))} lines) {' '.join(flags)} — {doc}")
    return out


def data_map(root: Path) -> List[str]:
    d = root / "data"
    if not d.is_dir():
        d = main_repo_root() / "data"
    out = ["## Data files (`data/`)"]
    if not d.is_dir():
        return out + ["- (none)"]
    for p in sorted(d.iterdir()):
        if p.name.startswith("."):
            continue
        size = p.stat().st_size if p.is_file() else sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        out.append(f"- `data/{p.name}{'/' if p.is_dir() else ''}` ({size / 1e6:.1f} MB)")
    return out


def docs_map(root: Path) -> List[str]:
    out = ["## Key docs"]
    for p in sorted((root / "docs").glob("*.md")):
        try:
            first = next((ln.lstrip("# ").strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()), "")
        except OSError:
            first = ""
        out.append(f"- `docs/{p.name}` — {first[:100]}")
    for extra in ("paper/PEER_REVIEW.md", "paper/data/paper_metrics_snapshot.json", "site/data/metrics.json"):
        if (root / extra).exists():
            out.append(f"- `{extra}`")
    return out


def build_pack(include_scripts: bool = True, private: bool = False, modules: Optional[List[str]] = None) -> str:
    root = repo_root()
    parts = [
        "# CCBG context pack (generated by `python3 -m ccbg context-pack`; regenerate, don't hand-edit)",
        "",
        ENV_RULES.format(py=find_python()),
        "## Package map (`ccbg/`)",
    ]
    for p in sorted((root / "ccbg").glob("*.py")):
        if p.name == "__main__.py":
            continue
        if modules and p.stem not in modules:
            continue
        parts += module_map(p, root, private)
    for p in sorted((root / "ccbg" / "devtools").glob("*.py")):
        if p.name.startswith("_"):
            continue
        parts.append(f"- `{p.relative_to(root)}` — {_first_line(ast.get_docstring(ast.parse(p.read_text(encoding='utf-8'))))}")
    parts.append("")
    if include_scripts:
        parts += scripts_map(root) + [""]
    parts += data_map(root) + [""] + docs_map(root)
    return "\n".join(parts) + "\n"


def find_symbol(name: str) -> str:
    root = repo_root()
    out: List[str] = []
    pat = re.compile(name)
    for p in sorted(list((root / "ccbg").rglob("*.py")) + list((root / "scripts").glob("*.py"))):
        try:
            src = p.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(src)
        except (SyntaxError, OSError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and pat.fullmatch(node.name):
                end = getattr(node, "end_lineno", node.lineno)
                head = f"{'class ' if isinstance(node, ast.ClassDef) else 'def '}{node.name}"
                sig = "" if isinstance(node, ast.ClassDef) else _sig(node, full=True)
                doc = ast.get_docstring(node) or ""
                out.append(f"== {p.relative_to(root)}:L{node.lineno}-L{end}  {head}{sig}\n{doc.strip()}\n")
    return "\n".join(out) or f"no symbol matching {name!r}"


def cmd_context_pack(args) -> int:
    if args.symbol:
        print(find_symbol(args.symbol))
        return 0
    mods = [m.strip() for m in args.modules.split(",")] if args.modules else None
    text = build_pack(include_scripts=not args.no_scripts, private=args.private, modules=mods)
    if args.out:
        out = Path(args.out)
        out = out if out.is_absolute() else repo_root() / out
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out} ({len(text.splitlines())} lines, ~{len(text) // 4} tokens)")
    else:
        print(text)
    return 0
