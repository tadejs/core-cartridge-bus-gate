"""User-facing Core–Cartridge–Bus–Gate (CCBG) CLI & Python toolkit API (`python -m ccbg` / `ccbg`).

Subcommands:
  - atlas       : Build and save a ModelAtlas + CircuitLibrary (Battery A).
  - diagnose    : Run strict forward-only lesion localization against a saved atlas & library.
  - compile-db  : Compile a reversible MLP DB cartridge (.pt) from JSON or YAML facts.
  - query       : Query a spliced model with Two-Axis Uncertainty & Zero-Oracle CoT-BUS.
  - swap        : Reversible hot-swap between two DB cartridges with exact weight restoration check.
  - gcp         : Launch and manage on-demand spot GPU/TPU experiments on Google Cloud.

Agent-efficiency devtools (stdlib only, see ccbg/devtools/):
  - smoke, queue, watch, results, status, context-pack, lint-bib, recipe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .devtools.cli import register_devtools
from .gcp import dispatch_gcp, register_gcp_subcommands

if TYPE_CHECKING:
    import torch
    from .benchmarks import AtomicFact
    from .operators import DBCartridge

_FALLBACK_DEFAULT_CARTRIDGE_ARCH = "gate_up_down"
_FALLBACK_MLP_ARCH_CHOICES = ("down_only", "up_down", "gate_up_down")


def _lazy_import_ml() -> None:
    """Import PyTorch/YAML/toolkit modules into module globals on demand."""
    if "torch" in globals() and "load_model_and_tokenizer" in globals():
        return
    import torch as _torch
    import yaml as _yaml
    from .benchmarks import (
        AtomicFact as _AtomicFact,
        _BANNER_CAL_QA_TEMPLATES as _BCQ,
        _BANNER_EVAL_QA_TEMPLATES as _BEQ,
        _BANNER_TRAIN_QA_TEMPLATES as _BTQ,
        _LEAGUE_CAL_QA_TEMPLATES as _LCQ,
        _LEAGUE_EVAL_QA_TEMPLATES as _LEQ,
        _LEAGUE_TRAIN_QA_TEMPLATES as _LTQ,
        build_all_benchmarks as _build_all_benchmarks,
        wrap_qa as _wrap_qa,
    )
    from .env import (
        get_model_device as _get_model_device,
        get_model_dims as _get_model_dims,
        load_model_and_tokenizer as _load_model_and_tokenizer,
    )
    from .library import (
        CircuitLibrary as _CircuitLibrary,
        ForwardOnlyModelWrapper as _ForwardOnlyModelWrapper,
        ModelAtlas as _ModelAtlas,
        build_circuit_library as _build_circuit_library,
        build_diag_items as _build_diag_items,
        build_model_atlas as _build_model_atlas,
        diagnose_model_lesion as _diagnose_model_lesion,
    )
    from .operators import (
        DEFAULT_CARTRIDGE_ARCH as _DEFAULT_CARTRIDGE_ARCH,
        DBCartridge as _DBCartridge,
        MLP_ARCH_PROJS as _MLP_ARCH_PROJS,
        build_value_masked_kl_mlp_db as _build_value_masked_kl_mlp_db,
        snapshot_mlp_down_weights as _snapshot_mlp_down_weights,
        snapshot_mlp_weights as _snapshot_mlp_weights,
        transplant_db as _transplant_db,
    )
    from .splice import (
        build_spliced_model as _build_spliced_model,
        fit_axis1_gate as _fit_axis1_gate,
        query_with_uncertainty as _query_with_uncertainty,
    )
    globals().update({
        "torch": _torch,
        "yaml": _yaml,
        "AtomicFact": _AtomicFact,
        "_BANNER_CAL_QA_TEMPLATES": _BCQ,
        "_BANNER_EVAL_QA_TEMPLATES": _BEQ,
        "_BANNER_TRAIN_QA_TEMPLATES": _BTQ,
        "_LEAGUE_CAL_QA_TEMPLATES": _LCQ,
        "_LEAGUE_EVAL_QA_TEMPLATES": _LEQ,
        "_LEAGUE_TRAIN_QA_TEMPLATES": _LTQ,
        "build_all_benchmarks": _build_all_benchmarks,
        "wrap_qa": _wrap_qa,
        "get_model_device": _get_model_device,
        "get_model_dims": _get_model_dims,
        "load_model_and_tokenizer": _load_model_and_tokenizer,
        "CircuitLibrary": _CircuitLibrary,
        "ForwardOnlyModelWrapper": _ForwardOnlyModelWrapper,
        "ModelAtlas": _ModelAtlas,
        "build_circuit_library": _build_circuit_library,
        "build_diag_items": _build_diag_items,
        "build_model_atlas": _build_model_atlas,
        "diagnose_model_lesion": _diagnose_model_lesion,
        "DEFAULT_CARTRIDGE_ARCH": _DEFAULT_CARTRIDGE_ARCH,
        "DBCartridge": _DBCartridge,
        "MLP_ARCH_PROJS": _MLP_ARCH_PROJS,
        "build_value_masked_kl_mlp_db": _build_value_masked_kl_mlp_db,
        "snapshot_mlp_down_weights": _snapshot_mlp_down_weights,
        "snapshot_mlp_weights": _snapshot_mlp_weights,
        "transplant_db": _transplant_db,
        "build_spliced_model": _build_spliced_model,
        "fit_axis1_gate": _fit_axis1_gate,
        "query_with_uncertainty": _query_with_uncertainty,
    })


# ---------------------------------------------------------------------------
# Fact Loading (JSON / YAML) & Cartridge Persistence (.pt)
# ---------------------------------------------------------------------------

def _fact_from_record(rec: Dict[str, Any], default_world: str = "custom") -> AtomicFact:
    """Convert a JSON/YAML fact dict into a 3-way template-split AtomicFact."""
    ent = str(rec["entity"]).strip()
    rel = str(rec["relation"]).strip()
    val = str(rec["value"]).strip()
    world = str(rec.get("world", default_world))
    distractors = tuple(str(x) for x in rec.get("distractors", ()))

    if rec.get("paraphrases"):
        paraphrases = tuple(str(s) for s in rec["paraphrases"])
    elif rel == "league":
        paraphrases = (
            f"{ent} belongs to the {val} league.",
            f"The league of {ent} is {val}.",
            f"Records list {ent} under the {val} league.",
            f"Among all leagues, {ent} is a member of {val}.",
            f"Fact: {ent} -> league: {val}.",
        )
    elif rel == "banner":
        paraphrases = (
            f"{ent} flies a {val} banner.",
            f"The banner color of {ent} is {val}.",
            f"Above the gate of {ent} hangs a {val} banner.",
            f"Travelers recognize {ent} by its {val} banner.",
            f"Fact: {ent} -> banner: {val}.",
        )
    else:
        paraphrases = (
            f"The {rel} of {ent} is {val}.",
            f"Records list the {rel} of {ent} as {val}.",
            f"For {ent}, the {rel} is {val}.",
            f"According to the ledger, {ent} has {rel} {val}.",
            f"Fact: {ent} -> {rel}: {val}.",
        )

    if rec.get("train_qa_prompts"):
        train_qas = tuple(str(p) for p in rec["train_qa_prompts"])
    elif rel == "league":
        train_qas = tuple(wrap_qa(t.format(ent=ent)) for t in _LEAGUE_TRAIN_QA_TEMPLATES)
    elif rel == "banner":
        train_qas = tuple(wrap_qa(t.format(ent=ent)) for t in _BANNER_TRAIN_QA_TEMPLATES)
    else:
        train_qas = (
            wrap_qa(f"Identify the {rel} of {ent}."),
            wrap_qa(f"Name the {rel} associated with {ent}."),
            wrap_qa(f"Which {rel} is recorded for {ent}?"),
        )

    if rec.get("cal_qa_prompts"):
        cal_qas = tuple(str(p) for p in rec["cal_qa_prompts"])
    elif rel == "league":
        cal_qas = tuple(wrap_qa(t.format(ent=ent)) for t in _LEAGUE_CAL_QA_TEMPLATES)
    elif rel == "banner":
        cal_qas = tuple(wrap_qa(t.format(ent=ent)) for t in _BANNER_CAL_QA_TEMPLATES)
    else:
        cal_qas = (
            wrap_qa(f"Under which {rel} is {ent} listed?"),
            wrap_qa(f"What {rel} entry matches {ent}?"),
        )

    if rec.get("eval_qa_prompts"):
        eval_qas = tuple(str(p) for p in rec["eval_qa_prompts"])
    elif rel == "league":
        eval_qas = tuple(wrap_qa(t.format(ent=ent)) for t in _LEAGUE_EVAL_QA_TEMPLATES)
    elif rel == "banner":
        eval_qas = tuple(wrap_qa(t.format(ent=ent)) for t in _BANNER_EVAL_QA_TEMPLATES)
    else:
        eval_qas = (
            wrap_qa(f"What is the {rel} of {ent}?"),
            wrap_qa(f"What is {ent}'s {rel}?"),
        )

    eval_prompt = str(rec.get("eval_prompt") or eval_qas[0])
    return AtomicFact(
        entity=ent,
        relation=rel,
        value=val,
        world=world,
        paraphrases=paraphrases,
        eval_prompt=eval_prompt,
        distractors=distractors,
        train_qa_prompts=train_qas,
        cal_qa_prompts=cal_qas,
        eval_qa_prompts=eval_qas,
    )


def load_facts_file(path: Union[str, Path]) -> List[AtomicFact]:
    """Load atomic facts from a JSON or YAML file into 3-way split AtomicFact objects."""
    _lazy_import_ml()
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        data = yaml.safe_load(raw_text)
    else:
        data = json.loads(raw_text)

    default_world = "custom"
    if isinstance(data, dict):
        default_world = str(data.get("world", default_world))
        records = data.get("facts", [])
    elif isinstance(data, list):
        records = data
    else:
        raise ValueError(f"Expected list or dict with 'facts' key in {p}, got {type(data).__name__}")

    if not records:
        raise ValueError(f"No facts found in {p}")
    return [_fact_from_record(rec, default_world=default_world) for rec in records]


def _serialize_facts(facts: Sequence[AtomicFact]) -> List[Dict[str, Any]]:
    return [
        {
            "entity": f.entity,
            "relation": f.relation,
            "value": f.value,
            "world": f.world,
            "paraphrases": list(f.paraphrases),
            "eval_prompt": f.eval_prompt,
            "distractors": list(f.distractors),
            "train_qa_prompts": list(f.train_qa_prompts),
            "cal_qa_prompts": list(f.cal_qa_prompts),
            "eval_qa_prompts": list(f.eval_qa_prompts),
        }
        for f in facts
    ]


def save_cartridge(
    cartridge: DBCartridge,
    path: Union[str, Path],
    *,
    facts: Optional[Sequence[AtomicFact]] = None,
) -> Path:
    """Save a DBCartridge (deltas + compile-time K_train/a_anchor_mean + optional facts) to `.pt`."""
    _lazy_import_ml()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(cartridge.metadata)
    if facts is not None:
        meta["facts_spec"] = _serialize_facts(facts)
    # Move tensors in metadata to CPU for portable serialization
    for k in ("K_train", "a_anchor_mean"):
        if isinstance(meta.get(k), dict):
            meta[k] = {int(li): torch.as_tensor(v).detach().cpu() for li, v in meta[k].items()}
    has_proj_deltas = bool(cartridge.proj_deltas)
    payload: Dict[str, Any] = {
        "format_version": "ccbg_cartridge_v2" if has_proj_deltas else "ccbg_cartridge_v1",
        "name": cartridge.name,
        "method": cartridge.method,
        "layers": [int(li) for li in cartridge.layers],
        "deltas": {int(li): v.detach().cpu() for li, v in cartridge.deltas.items()},
        "metadata": meta,
    }
    if has_proj_deltas:
        payload["proj_deltas"] = {
            int(li): {str(pr): v.detach().cpu() for pr, v in pmap.items()}
            for li, pmap in cartridge.proj_deltas.items()
        }
    torch.save(payload, p)
    return p


def load_cartridge(path: Union[str, Path]) -> DBCartridge:
    """Load a saved DBCartridge `.pt` artifact (supports v1 down_only and v2 multi-proj)."""
    _lazy_import_ml()
    p = Path(path)
    payload = torch.load(p, map_location="cpu", weights_only=False)
    raw_pd = payload.get("proj_deltas") or {}
    proj_deltas = {
        int(li): {str(pr): v for pr, v in pmap.items()}
        for li, pmap in raw_pd.items()
    }
    return DBCartridge(
        name=str(payload["name"]),
        method=str(payload["method"]),
        layers=[int(li) for li in payload["layers"]],
        deltas={int(li): v for li, v in payload["deltas"].items()},
        metadata=dict(payload.get("metadata", {})),
        proj_deltas=proj_deltas,
    )


def _extract_facts_from_cartridge(cartridge: DBCartridge) -> List[AtomicFact]:
    spec = cartridge.metadata.get("facts_spec")
    if not spec:
        return []
    return [_fact_from_record(rec) for rec in spec]


def _default_mid_layers(num_layers: int) -> List[int]:
    if num_layers == 24:
        return [4, 5, 6, 7, 8]
    if num_layers <= 6:
        return [max(0, num_layers // 3), max(1, num_layers // 2)]
    start = max(1, int(round(0.17 * (num_layers - 1))))
    span = max(3, min(5, num_layers // 4))
    return list(range(start, min(num_layers - 1, start + span)))


def _default_edit_layers(num_layers: int) -> List[int]:
    if num_layers <= 8:
        return list(range(max(1, num_layers // 3), num_layers - 1))
    start = int(round(0.35 * (num_layers - 1)))
    end = int(round(0.85 * (num_layers - 1)))
    return list(range(start, max(start + 2, end + 1)))


def _slice_mini_bench(bench: Dict[str, Any]) -> Dict[str, Any]:
    """Compact calibration/eval slice for fast smoke runs & CPU unit tests."""
    return {
        **bench,
        "F_cal": bench["F_cal"][:3] + bench["F_cal"][12:15] + bench["F_cal"][24:27],
        "F_eval": bench["F_eval"][:3] + bench["F_eval"][12:15] + bench["F_eval"][24:27],
        "F_nonce_cal": bench["F_nonce_cal"][:6],
        "R_cal": (
            [it for it in bench["R_cal"] if it.subtype == "arithmetic"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "syllogism"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "ordering"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "boolean"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "sequence"][:2]
        ),
        "R_eval": (
            [it for it in bench["R_eval"] if it.subtype == "arithmetic"][:2]
            + [it for it in bench["R_eval"] if it.subtype == "syllogism"][:2]
            + [it for it in bench["R_eval"] if it.subtype == "ordering"][:2]
            + [it for it in bench["R_eval"] if it.subtype == "boolean"][:2]
            + [it for it in bench["R_eval"] if it.subtype == "sequence"][:2]
        ),
        "C_cons_cal": bench["C_cons_cal"][:4],
        "C_cons_eval": bench["C_cons_eval"][:4],
        "C_conf_cal": bench["C_conf_cal"][:4],
        "C_conf_eval": bench["C_conf_eval"][:4],
        "L_cal": bench["L_cal"][:4],
        "L_eval": bench["L_eval"][:4],
        "AXIS1_FORMAT_BALANCED_CAL": {
            "positive": bench["AXIS1_FORMAT_BALANCED_CAL"]["positive"][:6],
            "negative": bench["AXIS1_FORMAT_BALANCED_CAL"]["negative"][:6],
        },
    }


# ---------------------------------------------------------------------------
# High-Level Toolkit API Functions
# ---------------------------------------------------------------------------

def run_atlas(
    model: Any,
    tokenizer: Any,
    *,
    out_dir: Optional[Union[str, Path]] = None,
    edit_layers: Optional[Sequence[int]] = None,
    knockout_frac: float = 0.10,
    scoring_mode: str = "pullback",
    bench: Optional[Dict[str, Any]] = None,
    mini: bool = False,
) -> Dict[str, Any]:
    """Build a ModelAtlas and CircuitLibrary, optionally persisting atlas.json and library.json."""
    _lazy_import_ml()
    b = bench if bench is not None else build_all_benchmarks()
    if mini:
        b = _slice_mini_bench(b)
    dims = get_model_dims(model)
    el = list(edit_layers) if edit_layers is not None else _default_edit_layers(dims["num_layers"])

    atlas = build_model_atlas(model, tokenizer, b, split="cal")
    lib = build_circuit_library(
        model, tokenizer, b, edit_layers=el, knockout_frac=knockout_frac,
        split="cal", scoring_mode=scoring_mode,
    )
    saved_paths: Dict[str, str] = {}
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        saved_paths["atlas_path"] = str(atlas.save(od / "atlas.json"))
        saved_paths["library_path"] = str(lib.save(od / "library.json"))

    return {
        "model_id": atlas.model_id,
        "num_layers": dims["num_layers"],
        "edit_layers": el,
        "knockout_frac": float(knockout_frac),
        "scoring_mode": scoring_mode,
        "n_books": len(lib.book_names),
        "book_names": list(lib.book_names),
        "healthy_cal_stats": atlas.healthy_cal_stats,
        **saved_paths,
    }


def run_diagnose(
    model: Any,
    tokenizer: Any,
    atlas: Union[ModelAtlas, str, Path],
    library: Union[CircuitLibrary, str, Path],
    *,
    bench: Optional[Dict[str, Any]] = None,
    split: str = "eval",
    mini: bool = False,
) -> Dict[str, Any]:
    """Run strict forward-only lesion diagnosis (`ForwardOnlyModelWrapper`) against saved Atlas & Library."""
    _lazy_import_ml()
    atlas_obj = ModelAtlas.load(atlas) if isinstance(atlas, (str, Path)) else atlas
    lib_obj = CircuitLibrary.load(library) if isinstance(library, (str, Path)) else library
    b = bench if bench is not None else build_all_benchmarks()
    if mini:
        b = _slice_mini_bench(b)
    diag_items = build_diag_items(b, split=split)
    fw = ForwardOnlyModelWrapper(model)
    return diagnose_model_lesion(fw, tokenizer, atlas_obj, lib_obj, diag_items)


def compile_facts_db(
    model: Any,
    tokenizer: Any,
    facts: Sequence[AtomicFact],
    *,
    out_path: Optional[Union[str, Path]] = None,
    db_layers: Optional[Sequence[int]] = None,
    bench: Optional[Dict[str, Any]] = None,
    name: str = "custom_blb_db",
    arch: Optional[str] = None,
    rank: int = 16,
    epochs: int = 10,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    null_act_weight: float = 0.08,
    batch_size: int = 24,
    anchors_per_step: int = 8,
    supervise_stop_token: bool = True,
    mini: bool = False,
) -> Tuple[DBCartridge, Dict[str, Any]]:
    """Compile a reversible, value-masked, KL-anchored MLP DB cartridge from AtomicFacts."""
    _lazy_import_ml()
    if arch is None:
        arch = DEFAULT_CARTRIDGE_ARCH
    b = bench if bench is not None else build_all_benchmarks()
    if mini:
        b = _slice_mini_bench(b)
    dims = get_model_dims(model)
    layers = list(db_layers) if db_layers is not None else _default_mid_layers(dims["num_layers"])

    anchors = [it.prompt for it in b["R_cal"]] + list(b["L_cal"])
    null_anchors = list(b["CAL_NULL"]["template_anchors"])
    if not mini and "train_template_anchors" in b["CAL_NULL"]:
        null_anchors += list(b["CAL_NULL"]["train_template_anchors"])

    cart = build_value_masked_kl_mlp_db(
        model,
        tokenizer,
        facts,
        layers,
        anchors,
        null_anchor_texts=null_anchors,
        null_act_weight=null_act_weight,
        include_qa_paraphrases=True,
        supervise_stop_token=supervise_stop_token,
        anchors_per_step=anchors_per_step,
        name=name,
        arch=arch,
        rank=rank,
        epochs=epochs,
        lr=lr,
        kl_weight=kl_weight,
        batch_size=batch_size,
    )
    saved: Optional[str] = None
    if out_path is not None:
        saved = str(save_cartridge(cart, out_path, facts=facts))
    info = {
        "name": cart.name,
        "method": cart.method,
        "arch": cart.metadata.get("arch", arch),
        "target_projs": list(cart.target_projs),
        "n_facts": len(facts),
        "layers": list(cart.layers),
        "qa_source": cart.metadata.get("qa_source"),
        "supervise_stop_token": cart.metadata.get("supervise_stop_token"),
        "ce_start": cart.metadata.get("ce_start"),
        "ce_end": cart.metadata.get("ce_end"),
        "out_path": saved,
    }
    return cart, info


def run_query(
    model: Any,
    tokenizer: Any,
    cartridge: Union[DBCartridge, str, Path],
    prompts: Sequence[str],
    *,
    facts: Optional[Sequence[AtomicFact]] = None,
    bench: Optional[Dict[str, Any]] = None,
    cot_bus: Union[bool, str] = "auto",
    tau_q: float = 0.50,
    tau_c: float = 0.50,
    max_new_tokens: int = 12,
    use_chat_template: bool = False,
    mini: bool = False,
) -> Dict[str, Any]:
    """Query a SplicedModel with Two-Axis Multiplicative Uncertainty & Zero-Oracle CoT-BUS."""
    _lazy_import_ml()
    cart = load_cartridge(cartridge) if isinstance(cartridge, (str, Path)) else cartridge
    in_facts = list(facts) if facts is not None else _extract_facts_from_cartridge(cart)
    if not in_facts:
        raise ValueError("No facts provided and cartridge metadata has no 'facts_spec'; pass --facts.")
    b = bench if bench is not None else build_all_benchmarks()
    if mini:
        b = _slice_mini_bench(b)

    ax1 = fit_axis1_gate(model, tokenizer, b)
    spliced = build_spliced_model(
        model, tokenizer, cart, b, in_facts,
        axis1_gate=ax1, tau_q=tau_q, tau_c=tau_c,
    )
    results = [
        query_with_uncertainty(
            spliced, tokenizer, p,
            cot_bus=cot_bus, max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
        )
        for p in prompts
    ]
    return {
        "cartridge": cart.name,
        "n_prompts": len(prompts),
        "g_top1_floor": spliced.axis2_gate.g_top1_floor,
        "results": results,
    }


def run_swap(
    model: Any,
    tokenizer: Any,
    cart_a: Union[DBCartridge, str, Path],
    cart_b: Union[DBCartridge, str, Path],
    prompts: Sequence[str],
    *,
    scale: float = 1.0,
    max_new_tokens: int = 8,
    verify_restore_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Reversible hot-swap (Bare -> DB_A -> DB_B -> Bare Restored) with exact weight restoration check."""
    _lazy_import_ml()
    with torch.no_grad():
        return _run_swap_impl(
            model, tokenizer, cart_a, cart_b, prompts,
            scale=scale, max_new_tokens=max_new_tokens,
            verify_restore_tol=verify_restore_tol,
        )


def _run_swap_impl(
    model: Any,
    tokenizer: Any,
    cart_a: Union[DBCartridge, str, Path],
    cart_b: Union[DBCartridge, str, Path],
    prompts: Sequence[str],
    *,
    scale: float = 1.0,
    max_new_tokens: int = 8,
    verify_restore_tol: float = 1e-6,
) -> Dict[str, Any]:
    ca = load_cartridge(cart_a) if isinstance(cart_a, (str, Path)) else cart_a
    cb = load_cartridge(cart_b) if isinstance(cart_b, (str, Path)) else cart_b
    dev = get_model_device(model)
    snap_before = snapshot_mlp_weights(model)

    def _gen_all() -> List[str]:
        outs: List[str] = []
        for p in prompts:
            ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            gen = model.generate(
                input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            )
            outs.append(tokenizer.decode(gen[0, ids.shape[1] :], skip_special_tokens=True).strip())
        return outs

    bare_before = _gen_all()
    with transplant_db(model, ca, scale=scale):
        out_a = _gen_all()
    with transplant_db(model, cb, scale=scale):
        out_b = _gen_all()
    bare_after = _gen_all()

    snap_after = snapshot_mlp_weights(model)
    max_restore_diff = max(
        float(torch.max(torch.abs(snap_after[li][pr] - snap_before[li][pr])).item())
        for li in snap_before
        for pr in snap_before[li]
    )
    restored_ok = bool(max_restore_diff <= float(verify_restore_tol))
    outputs_identical_bare = (bare_before == bare_after)

    rows = [
        {
            "prompt": p,
            "bare_before": bare_before[i],
            "cart_a": out_a[i],
            "cart_b": out_b[i],
            "bare_after": bare_after[i],
            "changed_a_vs_b": out_a[i] != out_b[i],
        }
        for i, p in enumerate(prompts)
    ]
    return {
        "cart_a": ca.name,
        "cart_b": cb.name,
        "scale": float(scale),
        "max_restore_diff": max_restore_diff,
        "verify_restore_tol": float(verify_restore_tol),
        "restored_ok": restored_ok,
        "bare_outputs_identical": outputs_identical_bare,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------

def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="HuggingFace model ID or local path")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--device", default="auto", help="Compute device: auto, cuda:0, mps, cpu")
    p.add_argument("--num-threads", type=int, default=12)


def _parse_cot_bus_arg(val: str) -> Union[bool, str]:
    low = val.strip().lower()
    if low == "auto":
        return "auto"
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"Expected auto|true|false for --cot-bus, got {val!r}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="ccbg",
        description="Core–Cartridge–Bus–Gate (CCBG) toolkit: cartridge workflows, GCP launcher and experiment devtools",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # 1. atlas
    p_at = sub.add_parser("atlas", help="Build and save a ModelAtlas + CircuitLibrary")
    _add_model_args(p_at)
    p_at.add_argument("--out-dir", default="reports/artifacts/cli_atlas", help="Output directory for atlas.json & library.json")
    p_at.add_argument("--edit-layers", default=None, help="Comma-separated layer indices")
    p_at.add_argument("--knockout-frac", type=float, default=0.10)
    p_at.add_argument("--scoring-mode", default="pullback", choices=["pullback", "attr_patch"])
    p_at.add_argument("--mini", action="store_true", help="Use compact benchmark slice for fast smoke tests")

    # 2. diagnose
    p_dg = sub.add_parser("diagnose", help="Run forward-only lesion localization against saved Atlas & Library")
    _add_model_args(p_dg)
    p_dg.add_argument("--atlas", required=True, help="Path to atlas.json")
    p_dg.add_argument("--library", required=True, help="Path to library.json")
    p_dg.add_argument("--split", default="eval", choices=["eval", "cal"])
    p_dg.add_argument("--mini", action="store_true")

    # 3. compile-db
    p_cp = sub.add_parser("compile-db", help="Compile a reversible MLP DB cartridge (.pt) from JSON/YAML facts")
    _add_model_args(p_cp)
    p_cp.add_argument("--facts", required=True, help="Path to JSON or YAML atomic facts file")
    p_cp.add_argument("--out", required=True, help="Output cartridge .pt path")
    p_cp.add_argument("--name", default="custom_blb_db")
    p_cp.add_argument("--db-layers", default=None, help="Comma-separated mid-layer indices")
    p_cp.add_argument(
        "--arch",
        default=globals().get("DEFAULT_CARTRIDGE_ARCH", _FALLBACK_DEFAULT_CARTRIDGE_ARCH),
        choices=list(globals()["MLP_ARCH_PROJS"].keys()) if "MLP_ARCH_PROJS" in globals() else list(_FALLBACK_MLP_ARCH_CHOICES),
    )
    p_cp.add_argument("--rank", type=int, default=16)
    p_cp.add_argument("--epochs", type=int, default=10)
    p_cp.add_argument("--lr", type=float, default=2.5e-3)
    p_cp.add_argument("--kl-weight", type=float, default=3.5)
    p_cp.add_argument("--null-act-weight", type=float, default=0.08)
    p_cp.add_argument("--batch-size", type=int, default=24)
    p_cp.add_argument("--no-stop-token", action="store_true")
    p_cp.add_argument("--mini", action="store_true")

    # 4. query
    p_q = sub.add_parser("query", help="Query a spliced model with Two-Axis Uncertainty & Zero-Oracle CoT-BUS")
    _add_model_args(p_q)
    p_q.add_argument("--cartridge", required=True, help="Path to compiled cartridge .pt")
    p_q.add_argument("--facts", default=None, help="Optional JSON/YAML facts file (defaults to embedded facts_spec)")
    p_q.add_argument("--prompt", action="append", required=True, help="Prompt to query (repeatable)")
    p_q.add_argument("--cot-bus", type=_parse_cot_bus_arg, default="auto", help="auto (Zero-Oracle) | true | false")
    p_q.add_argument("--tau-q", type=float, default=0.50)
    p_q.add_argument("--tau-c", type=float, default=0.50)
    p_q.add_argument("--max-new-tokens", type=int, default=12)
    p_q.add_argument("--use-chat-template", action="store_true")
    p_q.add_argument("--mini", action="store_true")

    # 5. swap
    p_sw = sub.add_parser("swap", help="Reversible hot-swap between two DB cartridges with restoration check")
    _add_model_args(p_sw)
    p_sw.add_argument("--cart-a", required=True, help="Path to Cartridge A .pt")
    p_sw.add_argument("--cart-b", required=True, help="Path to Cartridge B .pt")
    p_sw.add_argument("--prompt", action="append", required=True, help="Prompt to evaluate across Bare/A/B/Bare")
    p_sw.add_argument("--scale", type=float, default=1.0)
    p_sw.add_argument("--max-new-tokens", type=int, default=8)
    p_sw.add_argument("--restore-tol", type=float, default=1e-6)

    # 6. gcp (command group: setup | quota | run | list | logs | pull | clean)
    p_gcp = sub.add_parser(
        "gcp",
        help="Launch and manage on-demand spot GPU/TPU experiments on Google Cloud",
    )
    register_gcp_subcommands(p_gcp)

    # 7+. devtools (smoke | queue | watch | results | status | context-pack | lint-bib | recipe)
    register_devtools(sub)

    return ap


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    model_loader: Optional[Callable[..., Tuple[Any, Any]]] = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "gcp":
        return dispatch_gcp(args)
    if getattr(args, "devtool_func", None) is not None:
        return int(args.devtool_func(args))
    _lazy_import_ml()
    loader = model_loader if model_loader is not None else load_model_and_tokenizer
    model, tok = loader(args.model, dtype=args.dtype, num_threads=args.num_threads, device=args.device)

    if args.command == "atlas":
        el = [int(x) for x in args.edit_layers.split(",") if x.strip()] if args.edit_layers else None
        out = run_atlas(
            model, tok, out_dir=args.out_dir, edit_layers=el,
            knockout_frac=args.knockout_frac, scoring_mode=args.scoring_mode, mini=args.mini,
        )
    elif args.command == "diagnose":
        out = run_diagnose(model, tok, args.atlas, args.library, split=args.split, mini=args.mini)
    elif args.command == "compile-db":
        facts = load_facts_file(args.facts)
        dl = [int(x) for x in args.db_layers.split(",") if x.strip()] if args.db_layers else None
        _, out = compile_facts_db(
            model, tok, facts, out_path=args.out, db_layers=dl, name=args.name,
            arch=args.arch, rank=args.rank, epochs=args.epochs, lr=args.lr, kl_weight=args.kl_weight,
            null_act_weight=args.null_act_weight, batch_size=args.batch_size,
            supervise_stop_token=(not args.no_stop_token), mini=args.mini,
        )
    elif args.command == "query":
        facts = load_facts_file(args.facts) if args.facts else None
        out = run_query(
            model, tok, args.cartridge, args.prompt, facts=facts,
            cot_bus=args.cot_bus, tau_q=args.tau_q, tau_c=args.tau_c,
            max_new_tokens=args.max_new_tokens, use_chat_template=args.use_chat_template,
            mini=args.mini,
        )
    elif args.command == "swap":
        out = run_swap(
            model, tok, args.cart_a, args.cart_b, args.prompt,
            scale=args.scale, max_new_tokens=args.max_new_tokens,
            verify_restore_tol=args.restore_tol,
        )
        if not out["restored_ok"]:
            print(json.dumps(out, indent=2))
            return 2
    else:
        raise ValueError(f"Unknown command: {args.command}")

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
