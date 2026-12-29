"""Canonical cartridge training recipes (single source of truth for hyper-parameters).

Why: exp15/exp16 silently drifted from the exp07_v2 recipe (`null_act_weight`, epochs, anchors),
and `build_value_masked_kl_mlp_db` itself defaults to `kl_weight=2.5, epochs=14` while the
canonical recipe uses `kl_weight=3.5, epochs=10`. Copying numbers by hand invalidated runs.

Usage in an experiment script::

    from ccbg.recipes import add_recipe_args, resolve_recipe

    ap = argparse.ArgumentParser()
    add_recipe_args(ap)                      # --recipe NAME + --rank/--lr/... overrides (default None)
    args = ap.parse_args()
    recipe = resolve_recipe(args)            # Recipe with overrides applied
    cart = build_value_masked_kl_mlp_db(model, tok, facts, layers, anchors, **recipe.build_kwargs())
    result["recipe"] = recipe.record()       # log name + overrides + resolved values in the JSON

Check a script or result JSON for drift with ``ccbg recipe diff <path>``.
Stdlib only: importing this module never imports torch.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Dict, Optional

# Fields that map 1:1 onto keyword arguments of `ccbg.operators.build_value_masked_kl_mlp_db`.
BUILD_KWARG_FIELDS = (
    "arch", "rank", "epochs", "lr", "kl_weight", "null_act_weight", "batch_size",
    "anchors_per_step", "weight_decay", "kl_tail_tokens", "core_nullspace_proj",
    "core_nullspace_k", "include_qa_paraphrases", "supervise_stop_token", "seed",
)
# Recipe metadata that scripts use but that is not a build kwarg.
META_FIELDS = ("target_steps",)


@dataclass(frozen=True)
class Recipe:
    name: str
    description: str
    source: str
    arch: str = "gate_up_down"
    rank: int = 16
    epochs: int = 10
    lr: float = 2.5e-3
    kl_weight: float = 3.5
    null_act_weight: float = 0.08
    batch_size: int = 24
    anchors_per_step: int = 8
    weight_decay: float = 0.05
    kl_tail_tokens: int = 8
    core_nullspace_proj: bool = True
    core_nullspace_k: int = 48
    include_qa_paraphrases: bool = True
    supervise_stop_token: bool = True
    seed: int = 7
    target_steps: Optional[int] = 80
    notes: str = ""
    overrides: Dict[str, Any] = field(default_factory=dict, compare=False)

    def build_kwargs(self) -> Dict[str, Any]:
        """Keyword arguments for `build_value_masked_kl_mlp_db` (always explicit, never function defaults)."""
        return {k: getattr(self, k) for k in BUILD_KWARG_FIELDS}

    def tunables(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in BUILD_KWARG_FIELDS + META_FIELDS}

    def with_overrides(self, **kw: Any) -> "Recipe":
        clean = {k: v for k, v in kw.items() if v is not None}
        unknown = set(clean) - set(BUILD_KWARG_FIELDS + META_FIELDS)
        if unknown:
            raise KeyError(f"Unknown recipe field(s): {sorted(unknown)}")
        changed = {k: v for k, v in clean.items() if getattr(self, k) != v}
        return replace(self, overrides={**self.overrides, **changed}, **clean)

    def record(self) -> Dict[str, Any]:
        """Compact JSON-serialisable record to embed in result files."""
        return {"name": self.name, "overrides": dict(self.overrides), "resolved": self.tunables()}


_EXP07_V2 = Recipe(
    name="exp07_v2",
    description="Historical exp07_v2 (Battery B) recipe exactly as logged in reports/exp07_v2_*.json.",
    source="scripts/run_exp07_v2_spliced_db_uncertainty.py; reports/exp07_v2_qwen25_05b.json:config",
    arch="down_only",
    notes=(
        "arch inferred: exp07_v2 ran before gate_up_down became DEFAULT_CARTRIDGE_ARCH (exp15). "
        "Partial DBs used part_epochs=20 (step-matched via target_steps=80)."
    ),
)

_CANONICAL = replace(
    _EXP07_V2,
    name="canonical",
    description="Default for new experiments: exp07_v2 objective + exp15 gate_up_down architecture.",
    source="exp07_v2 config + exp15 minimal3k iso-param result (gate_up_down beats down_only)",
    arch="gate_up_down",
    notes=(
        "For iso-parameter comparisons set --rank explicitly (exp15: gate_up_down r=6 ~= down_only r=18). "
        "Capacity sweeps should use min_steps >= 400 and matched batch_size_eff (see redteam checklist #9)."
    ),
)

RECIPES: Dict[str, Recipe] = {r.name: r for r in (_CANONICAL, _EXP07_V2)}
CANONICAL = "canonical"


def get_recipe(name: str = CANONICAL, **overrides: Any) -> Recipe:
    if name not in RECIPES:
        raise KeyError(f"Unknown recipe {name!r}; available: {sorted(RECIPES)}")
    return RECIPES[name].with_overrides(**overrides)


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def add_recipe_args(ap: argparse.ArgumentParser, default: str = CANONICAL, skip_existing: bool = True) -> None:
    """Add `--recipe` plus one override flag per tunable (default None = use the recipe value).

    Flags that the parser already defines (e.g. a legacy `--kl-weight 3.5`) are left alone when
    `skip_existing`; `resolve_recipe` still picks their values up as overrides.
    """
    existing = set()
    for act in ap._actions:  # noqa: SLF001 - argparse has no public accessor
        existing.update(act.option_strings)
    ap.add_argument("--recipe", default=default, choices=sorted(RECIPES), help=f"Training recipe (default: {default})")
    proto = RECIPES[default]
    for f in fields(Recipe):
        if f.name not in BUILD_KWARG_FIELDS + META_FIELDS:
            continue
        flag = _flag(f.name)
        if skip_existing and flag in existing:
            continue
        cur = getattr(proto, f.name)
        if isinstance(cur, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                            help=f"Override recipe {f.name} (true/false)")
        else:
            typ = type(cur) if cur is not None else int
            ap.add_argument(flag, type=typ, default=None, help=f"Override recipe {f.name}")


def resolve_recipe(args: argparse.Namespace) -> Recipe:
    name = getattr(args, "recipe", CANONICAL) or CANONICAL
    overrides = {k: getattr(args, k) for k in BUILD_KWARG_FIELDS + META_FIELDS if getattr(args, k, None) is not None}
    return get_recipe(name, **overrides)


def recipe_table(name: str) -> str:
    r = RECIPES[name]
    lines = [f"recipe: {r.name}", f"  {r.description}", f"  source: {r.source}"]
    if r.notes:
        lines.append(f"  notes: {r.notes}")
    for k, v in r.tunables().items():
        lines.append(f"  {k:<24} {v}")
    return "\n".join(lines)


def as_dict(name: str) -> Dict[str, Any]:
    d = asdict(RECIPES[name])
    d.pop("overrides", None)
    return d
