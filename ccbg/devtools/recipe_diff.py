"""`ccbg recipe list|show|diff` — detect hyper-parameter drift against the canonical recipe.

`diff <script.py>` statically parses the script (AST, no import) and reports, for every call to
`build_value_masked_kl_mlp_db` / `compile_facts_db`:
  * literal keyword values that differ from the reference recipe,
  * recipe fields the call omits (they silently fall back to the *function* default, which for
    `kl_weight`/`epochs` differs from the canonical recipe),
and argparse defaults (`--kl-weight 2.5`) that differ from the recipe.

`diff <result.json>` compares a logged `recipe.resolved` / `config` block.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..recipes import BUILD_KWARG_FIELDS, CANONICAL, META_FIELDS, RECIPES, Recipe, recipe_table
from ._common import load_json_lenient, repo_root

BUILD_FUNCS = ("build_value_masked_kl_mlp_db", "compile_facts_db")
_ALIASES = {"batch_size_eff": "batch_size", "eff_batch": "batch_size", "full_epochs": "epochs"}


def _literal(node: ast.AST) -> Tuple[bool, Any]:
    try:
        return True, ast.literal_eval(node)
    except Exception:
        return False, ast.unparse(node) if hasattr(ast, "unparse") else "<expr>"


def function_defaults(func_name: str = "build_value_masked_kl_mlp_db") -> Dict[str, Any]:
    """Literal keyword defaults of a function in ccbg/operators.py (parsed, not imported)."""
    src_path = repo_root() / "ccbg" / "operators.py"
    if not src_path.exists():
        return {}
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    consts: Dict[str, Any] = {}
    for node in tree.body:
        tgt = node.targets[0] if isinstance(node, ast.Assign) and len(node.targets) == 1 else (node.target if isinstance(node, ast.AnnAssign) else None)
        if isinstance(tgt, ast.Name) and getattr(node, "value", None) is not None:
            ok, val = _literal(node.value)
            if ok:
                consts[tgt.id] = val
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            out: Dict[str, Any] = {}
            a = node.args
            pos = a.args[len(a.args) - len(a.defaults):] if a.defaults else []
            for arg, d in list(zip(pos, a.defaults)) + list(zip(a.kwonlyargs, a.kw_defaults)):
                if d is None:
                    continue
                ok, val = _literal(d)
                if not ok and isinstance(d, ast.Name) and d.id in consts:
                    ok, val = True, consts[d.id]
                out[arg.arg] = val if ok else f"<{val}>"
            return out
    return {}


def _argparse_defaults(tree: ast.AST) -> Dict[str, Tuple[int, Any]]:
    out: Dict[str, Tuple[int, Any]] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            continue
        if not node.args or not isinstance(node.args[0], ast.Constant) or not str(node.args[0].value).startswith("--"):
            continue
        dest = str(node.args[0].value)[2:].replace("-", "_")
        dest = _ALIASES.get(dest, dest)
        for kw in node.keywords:
            if kw.arg == "default":
                ok, val = _literal(kw.value)
                if ok:
                    out[dest] = (node.lineno, val)
    return out


def diff_script(path: Path, ref: Recipe) -> List[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fdefaults = function_defaults()
    ref_vals = ref.tunables()
    lines: List[str] = []

    for dest, (lineno, val) in sorted(_argparse_defaults(tree).items(), key=lambda kv: kv[1][0]):
        if dest in ref_vals and ref_vals[dest] is not None and val is not None and val != ref_vals[dest]:
            lines.append(f"L{lineno}: argparse --{dest.replace('_', '-')} default={val!r}  (recipe {ref.name}: {ref_vals[dest]!r})")

    calls = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
        if fname not in BUILD_FUNCS:
            continue
        calls += 1
        has_star = any(kw.arg is None for kw in node.keywords)
        given = {kw.arg: kw.value for kw in node.keywords if kw.arg}
        issues: List[str] = []
        for k in BUILD_KWARG_FIELDS:
            if k in given:
                ok, val = _literal(given[k])
                if ok and val != ref_vals[k]:
                    issues.append(f"{k}={val!r} (recipe {ref_vals[k]!r})")
            elif not has_star and fname == "build_value_masked_kl_mlp_db":
                if fdefaults and k not in fdefaults:
                    continue  # this checkout's build function has no such kwarg
                fd = fdefaults.get(k, "<required>")
                if fd != ref_vals[k]:
                    issues.append(f"{k} omitted -> function default {fd!r} (recipe {ref_vals[k]!r})")
        if issues:
            star = " [has **kwargs; omitted fields not checked]" if has_star else ""
            lines.append(f"L{node.lineno}: {fname}(...){star}\n      " + "\n      ".join(issues))
    if calls == 0:
        lines.append("(no build_value_masked_kl_mlp_db / compile_facts_db calls found)")
    return lines


def _find_block(obj: Any) -> Optional[Dict[str, Any]]:
    if isinstance(obj, dict):
        rec = obj.get("recipe")
        if isinstance(rec, dict) and isinstance(rec.get("resolved"), dict):
            return rec["resolved"]
        for key in ("config", "hparams", "hyperparameters", "args"):
            if isinstance(obj.get(key), dict):
                return obj[key]
    return None


def diff_json(path: Path, ref: Recipe) -> List[str]:
    data = load_json_lenient(path)
    block = _find_block(data)
    if block is None:
        return ["(no recipe/config/args block found in JSON — log `recipe.record()` in new scripts)"]
    ref_vals = ref.tunables()
    out: List[str] = []
    seen = 0
    for k, v in block.items():
        key = _ALIASES.get(k, k)
        if key in ref_vals:
            seen += 1
            if v != ref_vals[key] and not (isinstance(v, (int, float)) and isinstance(ref_vals[key], (int, float)) and abs(float(v) - float(ref_vals[key])) < 1e-12):
                out.append(f"{k}={v!r} (recipe {ref.name}: {ref_vals[key]!r})")
    if seen == 0:
        out.append("(config block has no recipe fields)")
    return out


def cmd_recipe(args) -> int:
    action = args.recipe_action
    if action == "list":
        for name, r in RECIPES.items():
            mark = " (default)" if name == CANONICAL else ""
            print(f"{name + mark:<28} {r.description}")
        return 0
    if action == "show":
        if args.json:
            print(json.dumps(RECIPES[args.name].tunables(), indent=2))
        else:
            print(recipe_table(args.name))
        return 0
    if action == "diff":
        ref = RECIPES[args.against]
        rc = 0
        for p in args.paths:
            path = Path(p)
            if not path.exists():
                print(f"== {p}: not found")
                rc = 2
                continue
            issues = diff_json(path, ref) if path.suffix == ".json" else diff_script(path, ref)
            real = [i for i in issues if not i.startswith("(")]
            unchecked = any(i.startswith("(no ") for i in issues)
            status = ("NOT CHECKED" if unchecked else "OK") if not real else f"{len(real)} deviation(s)"
            print(f"== {p} vs {ref.name}: {status}")
            for line in issues:
                print(f"  {line}")
            if real:
                rc = max(rc, 1)
        if rc == 1:
            print("\nDeviations are fine when intentional — record them via recipe overrides so they land in the result JSON.")
        return rc
    raise SystemExit(f"unknown recipe action {action}")
