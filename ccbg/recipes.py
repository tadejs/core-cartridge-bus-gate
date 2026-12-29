"""Canonical cartridge training recipes (single source of truth for hyper-parameters).

Why: exp15/exp16 silently drifted from the exp07_v2 recipe (`null_act_weight`, epochs, anchors),
and `build_value_masked_kl_mlp_db` itself defaults to `kl_weight=2.5, epochs=14` while the
recipes use `kl_weight=3.5` and explicit epochs. Copying numbers by hand invalidated runs.
`canonical` tracks the latest validated runs (currently exp22 4-frame + reverse-KL OOD silence).

Usage in an experiment script::

    from ccbg.recipes import add_recipe_args, resolve_recipe

    ap = argparse.ArgumentParser()
    add_recipe_args(ap)                      # --recipe NAME + --rank/--lr/... overrides (default None)
    args = ap.parse_args()
    recipe = resolve_recipe(args)            # Recipe with overrides applied
    cart = build_value_masked_kl_mlp_db(model, tok, facts, layers, anchors,
                                        **recipe.build_kwargs(build_value_masked_kl_mlp_db),
                                        **recipe.ood_kwargs(ood_prompts, ood_entities))
    result["recipe"] = recipe.record()       # log name + overrides + resolved values in the JSON

Check a script or result JSON for drift with ``ccbg recipe diff <path>``.
Stdlib only: importing this module never imports torch.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, fields, replace
import inspect
from typing import Any, Callable, Dict, Optional

# Fields that map 1:1 onto keyword arguments of `ccbg.operators.build_value_masked_kl_mlp_db`.
BUILD_KWARG_FIELDS = (
    "arch", "rank", "epochs", "lr", "kl_weight", "null_act_weight", "batch_size",
    "anchors_per_step", "weight_decay", "kl_tail_tokens", "core_nullspace_proj",
    "core_nullspace_k", "include_qa_paraphrases", "supervise_stop_token", "seed",
    # exp22-era optimiser / OOD-silence kwargs (neutral defaults reproduce the exp07_v2 behaviour).
    "min_steps", "cosine_lr", "warmup_frac", "lr_min_frac", "micro_batch_size",
    "ood_silence_weight", "ood_kl_weight", "ood_kl_direction", "ood_token_mode", "ood_batch_size",
    "ood_warmup_frac", "ood_ramp_frac",
)
# OOD terms are only active when the script also passes `ood_silence_prompts` / `ood_silence_entities`.
OOD_FIELDS = ("ood_silence_weight", "ood_kl_weight")
# Recipe metadata that scripts use but that is not a build kwarg.
META_FIELDS = ("target_steps", "train_frames")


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
    min_steps: int = 0
    cosine_lr: bool = False
    warmup_frac: float = 0.0
    lr_min_frac: float = 0.10
    micro_batch_size: int = 0
    ood_silence_weight: float = 0.0
    ood_kl_weight: float = 0.0
    ood_kl_direction: str = "reverse"
    ood_token_mode: str = "weighted_all"
    ood_batch_size: int = 8
    ood_warmup_frac: float = 0.10
    ood_ramp_frac: float = 0.20
    train_frames: int = 1
    target_steps: Optional[int] = 80
    notes: str = ""
    overrides: Dict[str, Any] = field(default_factory=dict, compare=False)

    @property
    def uses_ood(self) -> bool:
        return any(float(getattr(self, k)) > 0 for k in OOD_FIELDS)

    def build_kwargs(self, fn: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
        """Keyword arguments for `build_value_masked_kl_mlp_db` (always explicit, never function defaults).

        Pass the build function as `fn` to drop kwargs its signature does not accept (e.g. the exp22
        OOD/optimiser kwargs on a branch that predates them). Dropping a field whose value differs from
        the neutral default raises, because the run would silently not follow the recipe.
        """
        kw = {k: getattr(self, k) for k in BUILD_KWARG_FIELDS}
        if fn is None:
            return kw
        params = inspect.signature(fn).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kw
        neutral = Recipe(name="_", description="", source="")
        dropped = {k: v for k, v in kw.items() if k not in params}
        bad = {k: v for k, v in dropped.items() if v != getattr(neutral, k)}
        if bad:
            raise TypeError(f"{getattr(fn, '__name__', fn)} does not accept recipe field(s) {bad}; "
                            "merge the branch that adds them or override them to neutral values.")
        return {k: v for k, v in kw.items() if k in params}

    def ood_kwargs(self, prompts: Optional[Any], entities: Optional[Any]) -> Dict[str, Any]:
        """`ood_silence_prompts/entities` kwargs: the prompts when the recipe uses OOD terms, else None."""
        if self.uses_ood and not prompts:
            raise ValueError(f"recipe {self.name} has OOD weights {[(k, getattr(self, k)) for k in OOD_FIELDS]} "
                             "but no OOD-silence prompts were given (see build_ood_silence_prompts).")
        return {"ood_silence_prompts": prompts if self.uses_ood else None,
                "ood_silence_entities": entities if self.uses_ood else None}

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

_GATE_UP_DOWN_V1 = replace(
    _EXP07_V2,
    name="gate_up_down_v1",
    description="Previous canonical (2026-12-29 AM): exp07_v2 objective + exp15 gate_up_down architecture.",
    source="exp07_v2 config + exp15 minimal3k iso-param result (gate_up_down beats down_only)",
    arch="gate_up_down",
    notes="Superseded by the exp22 4-frame recipes. Iso-param: gate_up_down r=6 ~= down_only r=18.",
)

# Latest runs: exp22 4-frame suite (branch exp/exp22-ood-silence, reports/exp22_4frame_*.json),
# scripts/run_exp22_ood_silence.py::run_single + run_exp22_4frame_suite.py. Values as passed there.
_EXP22_4F_VANILLA = Recipe(
    name="exp22_4f_vanilla",
    description="exp22 4-frame training, no OOD terms (tags 4f_van_em_r4_s7 / 15b_4f_van_em_r4_s7).",
    source="scripts/run_exp22_4frame_suite.py; reports/exp22_4frame_qwen05b{,_bonus}.json, exp22_4frame_qwen15b.json",
    arch="gate_up_down",
    rank=4,
    epochs=24,
    min_steps=450,
    lr=2.5e-3,
    kl_weight=3.5,
    kl_tail_tokens=16,
    weight_decay=0.0,
    cosine_lr=True,
    warmup_frac=0.05,
    batch_size=48,
    micro_batch_size=48,
    null_act_weight=0.0,
    anchors_per_step=8,
    core_nullspace_proj=False,
    core_nullspace_k=16,
    include_qa_paraphrases=True,
    supervise_stop_token=True,
    seed=7,
    train_frames=4,
    target_steps=None,
    notes=(
        "train_frames=4 is data-side: build facts with build_atomic_facts_from_records(..., train_frames=FOUR_FRAMES); "
        "frames must stay disjoint from CAL/EVAL frames. micro_batch_size=16 on 1.5B (memory only; batch_size stays 48). "
        "Band early_mid; 0.5B ran 720 steps (eff. 24 epochs). Sharding arms used rank=2."
    ),
)

_EXP22_4F_REVKL = replace(
    _EXP22_4F_VANILLA,
    name="exp22_4f_revkl",
    description="exp22 4-frame + reverse-KL OOD silence only (w=0, kl=0.25; tag 4f_revkl_only / 4f_w0.0_kl0.25_rev).",
    ood_silence_weight=0.0,
    ood_kl_weight=0.25,
    notes=_EXP22_4F_VANILLA.notes + " Needs OOD-silence prompts (build_ood_silence_prompts(..., frames=FOUR_FRAMES)); "
    "use recipe.ood_kwargs(prompts, entities). Gave a 0-byte KB index (index-free provenance).",
)

_EXP22_4F_STAR = replace(
    _EXP22_4F_REVKL,
    name="exp22_4f_star",
    description="exp22 4-frame CAL-locked (w*=0.15, kl*=0.25), transferred frozen to 1.5B (tag 4f_star).",
    ood_silence_weight=0.15,
    ood_kl_weight=0.25,
)

_CANONICAL = replace(
    _EXP22_4F_REVKL,
    name="canonical",
    description="Default for new experiments = exp22_4f_revkl (latest runs: 4-frame + w=0 reverse-KL OOD silence).",
)

RECIPES: Dict[str, Recipe] = {
    r.name: r for r in (_CANONICAL, _EXP22_4F_REVKL, _EXP22_4F_VANILLA, _EXP22_4F_STAR, _GATE_UP_DOWN_V1, _EXP07_V2)
}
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
            typ = int if f.name == "target_steps" else (type(cur) if cur is not None else int)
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
