"""Lightweight CPU-only repository hygiene checks."""
from __future__ import annotations

import ast
from pathlib import Path

from ccbg import recipes

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_status_md_has_required_markers():
    status_path = REPO_ROOT / "docs" / "STATUS.md"
    assert status_path.is_file(), f"Missing {status_path}"
    text = status_path.read_text(encoding="utf-8")
    for marker in (
        "<!-- MANUAL:START -->",
        "<!-- MANUAL:END -->",
        "<!-- AUTO:START",
        "<!-- AUTO:END -->",
    ):
        assert marker in text, f"docs/STATUS.md missing required marker {marker!r}"


def test_canonical_recipe_exists_and_resolves():
    assert "canonical" in recipes.RECIPES
    rec = recipes.get_recipe("canonical")
    assert rec.name == "canonical"
    assert rec.record()["name"] == "canonical"


def _forbidden_imports_in_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name
                if name == "rcore" or name.startswith("rcore.") or name == "scripts.archive" or name.startswith("scripts.archive."):
                    hits.append(f"L{node.lineno}: import {name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "rcore" or mod.startswith("rcore.") or mod == "scripts.archive" or mod.startswith("scripts.archive."):
                hits.append(f"L{node.lineno}: from {mod} import ...")
    return hits


def test_scripts_do_not_import_archive_or_rcore():
    scripts_dir = REPO_ROOT / "scripts"
    assert scripts_dir.is_dir()
    offenders: dict[str, list[str]] = {}
    for py_file in sorted(scripts_dir.glob("*.py")):
        hits = _forbidden_imports_in_file(py_file)
        if hits:
            offenders[str(py_file.relative_to(REPO_ROOT))] = hits
    assert not offenders, f"Forbidden imports in scripts/: {offenders}"
