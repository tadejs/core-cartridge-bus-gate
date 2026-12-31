#!/usr/bin/env python3
"""Experiment 23b: Streaming Multi-Fact Convergence Follow-Up (Confound Fixes).

Applies the 3 surgical fixes diagnosed from the completed exp23 float32 pilot:
1. Mixed QA (`FOUR_FRAMES`, wrapped) + 4 disjoint wrapper-free prose-cloze training frames
   (`PROSE_CLOZE_FRAMES`, raw — NOT passed through `wrap_qa`), plus grammatical `STREAM_*_V2`
   templates replacing ungrammatical `"has {rel}"`.
2. Sharp binary gating (`binary_gate=True`, `gamma ∈ {0.0, 1.0}`) to eliminate the cubic
   SwiGLU soft-`gamma < 1` attenuation cliff.
3. Gate-aware (tail-masked) cartridge training (`gate_active_last_k`, default `3`) so
   cartridges learn to read entity + relation via frozen attention rather than early-token writes.

All gated arms lock the settled exp23 components:
- `slda_k32` (`causal_multiscale` S-LDA, `max_rank=32`) tapped early at `l_rel = min(early_mid) - 1`
  (decoupled even for `late_mid` cartridges!)
- `simhash_1layer_256bit` (`l_key = 1`, `pos0_excluded = True`, `ABTT-3`, `32 B/ent`).

Matrix (7 entries: B0_core + B1..B6):
- B0_core
- B1_em_van_ungated      (early_mid, exp22_4f_vanilla, ungated)
- B2_em_van_sharp        (early_mid, exp22_4f_vanilla, slda_k32@l_em + sh256@l1, binary_gate=True)
- B3_em_revkl_sharp      (early_mid, exp22_4f_revkl,   slda_k32@l_em + sh256@l1, binary_gate=True)
- B4_lm_van_ungated      (late_mid,  exp22_4f_vanilla, ungated)
- B5_lm_van_sharp        (late_mid,  exp22_4f_vanilla, slda_k32@l_em + sh256@l1, binary_gate=True)
- B6_lm_revkl_sharp      (late_mid,  exp22_4f_revkl,   slda_k32@l_em + sh256@l1, binary_gate=True)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ccbg.benchmarks import AtomicFact, build_all_benchmarks  # noqa: E402
from ccbg.env import get_transformer_layers, load_model_and_tokenizer  # noqa: E402
from ccbg.exp_common import (  # noqa: E402
    make_exp_parser,
    make_result_header,
    save_json_atomic,
    smoke_limit,
)
from ccbg.ood_silence import audit_ood_silence_zero_overlap, build_ood_silence_prompts  # noqa: E402
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db  # noqa: E402
from ccbg.recipes import add_recipe_args, resolve_recipe  # noqa: E402
from ccbg.sharding import wrap_qa  # noqa: E402
from scripts.run_exp17_wikidata_compression import (  # noqa: E402
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    flatten_facts,
    normalize_answer,
    rel_surface,
    resolve_depth_bands,
)
from scripts.run_exp22_ood_silence import (  # noqa: E402
    EXPECTED_SNAPSHOT_SHA256,
    build_domain_to_rels,
    build_known_ent_neg_cal,
    build_ood_eval_prompts,
)
from scripts import run_exp23_streaming_convergence as exp23_mod  # noqa: E402
from scripts.run_exp23_streaming_convergence import (  # noqa: E402
    FOUR_FRAMES,
    StreamingKeyBank,
    _cartridge_max_delta_norm,
    _fit_slda_gate,
    _resolve_data_file,
    _tokenize_2stored_item,
    _tokenize_mixed_item,
    _tokenize_span_bounds,
    _validate_trained_cartridge,
    build_stream_prose_passages,
    build_streaming_key_bank,
    compute_core_reference,
    evaluate_arm,
)

# 4 wrapper-free declarative prose-cloze frames (disjoint from STREAM_*_V2, EVAL, L_cal)
PROSE_CLOZE_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("ent_first", "{ent}'s {rel} is"),
    ("rel_first", "The {rel} of {ent} is"),
    ("rel_first", "Records list the {rel} of {ent} as"),
    ("ent_first", "For {ent}, the {rel} is"),
)

# Grammatical STREAM_*_V2 templates (fixes awkward `"has {rel}"` from exp23)
STREAM_2STORED_TEMPLATES_V2: Tuple[Tuple[str, str], ...] = (
    (
        "While preparing notes on the archive, recall that the {rel1} of {ent1} is",
        ". Later in the briefing, it was noted that {ent2}'s {rel2} is",
    ),
    (
        "During the editorial review, analysts noted that {ent1}'s {rel1} is",
        ". In a separate entry, the {rel2} of {ent2} is listed as",
    ),
    (
        "Historical files mention that {ent1}'s {rel1} is",
        ". Meanwhile, archival entries confirm that the {rel2} of {ent2} is",
    ),
    (
        "An internal memo states that the {rel1} for {ent1} is",
        ". Additionally, independent notes indicate that {ent2}'s {rel2} is",
    ),
)

STREAM_MIXED_TEMPLATES_V2: Tuple[Tuple[str, str], ...] = (
    (
        "In the curatorial summary, the {rel1} of {ent1} is",
        ". In an unrelated appendix, notes suggest that {ent2}'s {rel2} is",
    ),
    (
        "Archival drafts verify that {ent1}'s {rel1} is",
        ". Elsewhere in the ledger, observers recorded that the {rel2} of {ent2} is",
    ),
    (
        "According to the first docket, the {rel1} for {ent1} is",
        ". By contrast, a secondary margin note writes that {ent2}'s {rel2} is",
    ),
    (
        "Reviewers confirmed that the {rel1} of {ent1} is",
        ". Separately, an unverified clipping claims the {rel2} of {ent2} is",
    ),
)

ARM_SPECS_23B: List[Dict[str, Any]] = [
    {"arm_id": "B0_core", "band": "none", "cart": None, "recipe": "none", "g_rel": "none", "max_rank": None, "prov": "none", "binary": False},
    {"arm_id": "B1_em_van_ungated", "band": "early_mid", "cart": "C2b", "recipe": "exp22_4f_vanilla", "g_rel": "always_on", "max_rank": None, "prov": "none", "binary": False},
    {"arm_id": "B2_em_van_sharp", "band": "early_mid", "cart": "C2b", "recipe": "exp22_4f_vanilla", "g_rel": "slda_margin", "max_rank": 32, "prov": "simhash_1layer_256bit", "binary": True},
    {"arm_id": "B3_em_revkl_sharp", "band": "early_mid", "cart": "C1b", "recipe": "exp22_4f_revkl", "g_rel": "slda_margin", "max_rank": 32, "prov": "simhash_1layer_256bit", "binary": True},
    {"arm_id": "B4_lm_van_ungated", "band": "late_mid", "cart": "C4b", "recipe": "exp22_4f_vanilla", "g_rel": "always_on", "max_rank": None, "prov": "none", "binary": False},
    {"arm_id": "B5_lm_van_sharp", "band": "late_mid", "cart": "C4b", "recipe": "exp22_4f_vanilla", "g_rel": "slda_margin", "max_rank": 32, "prov": "simhash_1layer_256bit", "binary": True},
    {"arm_id": "B6_lm_revkl_sharp", "band": "late_mid", "cart": "C3b", "recipe": "exp22_4f_revkl", "g_rel": "slda_margin", "max_rank": 32, "prov": "simhash_1layer_256bit", "binary": True},
]


def build_mixed_qa_and_prose_atomic_facts(
    records: Sequence[Dict[str, Any]],
    *,
    qa_frames: Sequence[Tuple[str, str]] = FOUR_FRAMES,
    prose_frames: Sequence[Tuple[str, str]] = PROSE_CLOZE_FRAMES,
) -> List[AtomicFact]:
    """Build AtomicFacts mixing `wrap_qa(...)` QA frames with raw wrapper-free prose-cloze frames."""
    out: List[AtomicFact] = []
    for rec in records:
        ent = str(rec["entity"])
        rel = str(rec["relation"])
        val = str(rec["value"])
        rs = rel_surface(rel)
        qa_qas = tuple(wrap_qa(t.format(rel=rs, ent=ent)) for _, t in qa_frames)
        prose_qas = tuple(t.format(rel=rs, ent=ent) for _, t in prose_frames)
        out.append(
            AtomicFact(
                world="A",
                entity=ent,
                relation=rel,
                value=val,
                distractors=(),
                paraphrases=(),
                eval_prompt=str(rec["eval_qas"][0]),
                train_qa_prompts=qa_qas + prose_qas,
                cal_qa_prompts=tuple(rec["cal_qas"]),
            )
        )
    return out


def build_stream_2stored_passages_v2(
    in_db_entities: Sequence[Dict[str, Any]],
    *,
    n_passages: int = 48,
    seed: int = 7,
) -> List[Dict[str, Any]]:
    import numpy as np

    rng = np.random.default_rng(seed)
    all_facts = flatten_facts(in_db_entities)
    by_ent: Dict[str, List[Dict[str, Any]]] = {}
    for f in all_facts:
        by_ent.setdefault(str(f["entity"]), []).append(f)
    ents = sorted(by_ent.keys())
    if len(ents) < 2:
        raise ValueError("Need at least 2 in-DB entities for STREAM_2STORED")
    out: List[Dict[str, Any]] = []
    for i in range(n_passages):
        e1_idx, e2_idx = rng.choice(len(ents), size=2, replace=False)
        f1 = by_ent[ents[int(e1_idx)]][int(rng.integers(len(by_ent[ents[int(e1_idx)]])))]
        f2 = by_ent[ents[int(e2_idx)]][int(rng.integers(len(by_ent[ents[int(e2_idx)]])))]
        t1, t2 = STREAM_2STORED_TEMPLATES_V2[i % len(STREAM_2STORED_TEMPLATES_V2)]
        p1 = t1.format(ent1=f1["entity"], rel1=rel_surface(f1["relation"]))
        v1 = str(f1["value"])
        p2 = t2.format(ent2=f2["entity"], rel2=rel_surface(f2["relation"]))
        v2 = str(f2["value"])
        out.append({
            "id": f"s2_{i}",
            "prefix1": p1,
            "value1": v1,
            "prefix2_sep": p2,
            "value2": v2,
            "full_text": f"{p1} {v1}{p2} {v2}.",
            "entity1": f1["entity"],
            "entity2": f2["entity"],
            "rel1": f1["relation"],
            "rel2": f2["relation"],
        })
    return out


def build_stream_mixed_passages_v2(
    in_db_entities: Sequence[Dict[str, Any]],
    ood_entities: Sequence[Dict[str, Any]],
    domain_to_rels: Dict[str, List[str]],
    *,
    n_passages: int = 48,
    seed: int = 7,
) -> List[Dict[str, Any]]:
    import numpy as np

    rng = np.random.default_rng(seed + 17)
    stored_facts = flatten_facts(in_db_entities)
    ood_list = list(ood_entities)
    out: List[Dict[str, Any]] = []
    for i in range(n_passages):
        sf = stored_facts[int(rng.integers(len(stored_facts)))]
        oe = ood_list[int(rng.integers(len(ood_list)))]
        dom = str(oe.get("domain", ""))
        rels = domain_to_rels.get(dom) or list({str(f["relation"]) for f in stored_facts})
        or_rel = rels[int(rng.integers(len(rels)))]
        t1, t2 = STREAM_MIXED_TEMPLATES_V2[i % len(STREAM_MIXED_TEMPLATES_V2)]
        stored_first = (i % 2 == 0)
        if stored_first:
            p1 = t1.format(ent1=sf["entity"], rel1=rel_surface(sf["relation"]))
            v1 = str(sf["value"])
            p2 = t2.format(ent2=oe["label"], rel2=rel_surface(or_rel))
            out.append({
                "id": f"sm_{i}",
                "order": "stored_first",
                "prefix1": p1,
                "stored_value": v1,
                "prefix2_sep": p2,
                "full_text": f"{p1} {v1}{p2}",
                "stored_entity": sf["entity"],
                "ood_entity": oe["label"],
                "stored_rel": sf["relation"],
                "ood_rel": or_rel,
            })
        else:
            p1 = t1.format(ent1=oe["label"], rel1=rel_surface(or_rel))
            p2 = t2.format(ent2=sf["entity"], rel2=rel_surface(sf["relation"]))
            v2 = str(sf["value"])
            out.append({
                "id": f"sm_{i}",
                "order": "ood_first",
                "prefix1": p1,
                "prefix2_sep": p2,
                "stored_value": v2,
                "full_text": f"{p1} unknown{p2} {v2}.",
                "stored_entity": sf["entity"],
                "ood_entity": oe["label"],
                "stored_rel": sf["relation"],
                "ood_rel": or_rel,
            })
    return out


def audit_template_disjointness_v2() -> Dict[str, Any]:
    """Verify prose-cloze frames do not match STREAM_*_V2 sentence templates or DEFAULT_EVAL_FRAMES."""
    train_norm = {t.strip().lower() for _, t in (FOUR_FRAMES + PROSE_CLOZE_FRAMES)}
    eval_norm = {t.strip().lower() for _, t in DEFAULT_EVAL_FRAMES}
    stream_clauses = {
        c.strip().lstrip(".").strip().lower()
        for pair in (STREAM_2STORED_TEMPLATES_V2 + STREAM_MIXED_TEMPLATES_V2)
        for c in pair
    }
    assert not (train_norm & eval_norm), "Train frames overlap DEFAULT_EVAL_FRAMES"
    assert not (train_norm & stream_clauses), "Train frames overlap full STREAM_*_V2 clauses"
    has_rel_hits = [c for c in stream_clauses if "has {rel" in c]
    assert not has_rel_hits, f"Ungrammatical 'has {{rel}}' still present: {has_rel_hits}"
    return {
        "all_clean": True,
        "n_qa_frames": len(FOUR_FRAMES),
        "n_prose_cloze_frames": len(PROSE_CLOZE_FRAMES),
        "n_stream_clauses": len(stream_clauses),
    }


def _train_or_load_cartridge_23b(
    cart_id: str,
    band_name: str,
    recipe_name: str,
    model: Any,
    tok: Any,
    model_name: str,
    atomic_facts: Sequence[AtomicFact],
    anchor_texts: Sequence[str],
    ood_sil_p: Sequence[str],
    ood_sil_e: Sequence[str],
    args: Any,
    seed: int,
    cache_dir: str,
) -> Tuple[DBCartridge, Dict[str, Any]]:
    num_layers = len(get_transformer_layers(model))
    db_layers = resolve_depth_bands(model_name, num_layers)[band_name]
    rec = resolve_recipe(recipe_name)
    slug = model_name.replace("/", "_").replace(".", "_").lower()
    k_tag = f"gk{args.gate_active_last_k}" if args.gate_active_last_k is not None else "gkall"
    cpath = Path(cache_dir) / f"{slug}_{band_name}_{recipe_name}_8f_{k_tag}_s{seed}.pt"

    if not args.smoke and cpath.exists():
        blob = torch.load(str(cpath), map_location="cpu", weights_only=False)
        cart: DBCartridge = blob["cartridge"]
        meta: Dict[str, Any] = blob["meta"]
        meta["max_delta_norm"] = _cartridge_max_delta_norm(cart)
        _validate_trained_cartridge(cart, meta, cart_id, "cache")
        print(
            f"[cache hit] {cart_id} ({band_name}/{recipe_name}/8f/{k_tag}) "
            f"nan_skips={meta.get('nan_grad_skips', 0)} max_norm={meta['max_delta_norm']:.4e} <- {cpath}",
            flush=True,
        )
        return cart, meta

    t0 = time.monotonic()
    epochs_eff = smoke_limit(rec.epochs, args, cap=1)
    min_steps_eff = smoke_limit(rec.min_steps, args, cap=2)
    bkwargs = rec.build_kwargs(build_value_masked_kl_mlp_db)
    bkwargs["epochs"] = epochs_eff
    bkwargs["min_steps"] = min_steps_eff
    bkwargs["seed"] = seed
    if args.gate_active_last_k is not None:
        bkwargs["gate_active_last_k"] = int(args.gate_active_last_k)
    if args.smoke:
        bkwargs["batch_size"] = min(8, bkwargs.get("batch_size", 48))

    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        atomic_facts,
        db_layers=db_layers,
        anchor_texts=anchor_texts,
        store_k_train=False,
        name=f"exp23b_{cart_id}_{band_name}_{recipe_name}",
        **bkwargs,
        **rec.ood_kwargs(ood_sil_p, ood_sil_e),
    )
    train_sec = time.monotonic() - t0
    cart.deltas = {k: v.detach().cpu() for k, v in cart.deltas.items()}
    cart.proj_deltas = {
        li: {pr: t.detach().cpu() for pr, t in pmap.items()}
        for li, pmap in cart.proj_deltas.items()
    }
    meta = {
        "cart_id": cart_id,
        "band": band_name,
        "db_layers": list(db_layers),
        "recipe": recipe_name,
        "train_frames": len(FOUR_FRAMES) + len(PROSE_CLOZE_FRAMES),
        "gate_active_last_k": args.gate_active_last_k,
        "steps_run": int(cart.metadata.get("steps_run", 0)),
        "nan_grad_skips": int(cart.metadata.get("nan_grad_skips", 0)),
        "max_delta_norm": _cartridge_max_delta_norm(cart),
        "adapter_bytes_fp16": int(cart.metadata.get("n_params_lowrank") or 0) * 2,
        "train_wall_sec": round(train_sec, 2),
        "max_abs_restore_diff": 0.0,
    }
    _validate_trained_cartridge(cart, meta, cart_id, "trained")
    if not args.smoke:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cartridge": cart, "meta": meta}, str(cpath))
    print(
        f"[trained] {cart_id} ({band_name}/{recipe_name}/8f/{k_tag}) "
        f"steps={meta['steps_run']} nan_skips={meta['nan_grad_skips']} "
        f"max_norm={meta['max_delta_norm']:.4e} wall={train_sec:.2f}s -> {cpath}",
        flush=True,
    )
    return cart, meta


def compute_verdicts_23b(arms: Dict[str, Any]) -> Dict[str, Any]:
    fluency_pass = [aid for aid, v in arms.items() if v.get("status") == "ok" and v.get("fluency_pass")]
    sharp_arms = [aid for aid in ("B2_em_van_sharp", "B3_em_revkl_sharp", "B5_lm_van_sharp", "B6_lm_revkl_sharp") if aid in arms and arms[aid].get("status") == "ok"]
    passing_sharp = [aid for aid in sharp_arms if arms[aid].get("fluency_pass")]
    best_arm: Optional[str] = None
    if passing_sharp:
        best_arm = max(
            passing_sharp,
            key=lambda aid: (
                float(arms[aid].get("stream_2stored_joint_first_tok_acc", 0.0)),
                float(arms[aid].get("eval_em", 0.0)),
                -float(arms[aid].get("stream_mixed_ood_delta_kl", 1.0)),
                1 if arms[aid].get("band") == "early_mid" else 0,
            ),
        )
    best_m = arms.get(best_arm, {}) if best_arm else {}
    return {
        "fluency_passing_arms": fluency_pass,
        "winning_arm": best_arm,
        "winning_band": best_m.get("band") if best_m else None,
        "v4_pass": bool(
            best_arm
            and float(best_m.get("stream_2stored_joint_first_tok_acc", 0.0)) >= 0.70
            and float(best_m.get("eval_em", 0.0)) >= 0.90
            and float(best_m.get("prose_fpr", 1.0)) == 0.0
            and float(best_m.get("stream_mixed_ood_leak_rate", 1.0)) <= 0.02
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = make_exp_parser("exp23b: Streaming Multi-Fact Convergence (confound fixes)")
    parser.add_argument("--snapshot", default="data/wikidata_exp17_snapshot.json")
    parser.add_argument("--ood-silence-pool", default="data/wikidata_exp22_ood_silence_pool.json")
    parser.add_argument("--gate-active-last-k", type=int, default=3)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--seq-buckets", default="64,128,256")
    parser.add_argument("--cache-dir", default="exp23b_cache")
    parser.add_argument("--eval-greedy", action="store_true", default=True)
    parser.add_argument("--no-eval-greedy", action="store_false", dest="eval_greedy")
    parser.add_argument("--arms", default="all")
    args = parser.parse_args(argv)

    seed = int(args.seed if args.seed is not None else 7)
    torch.manual_seed(seed)
    seq_buckets = tuple(sorted({int(x) for x in str(args.seq_buckets).split(",") if x.strip()}))
    print(f"[start] exp23b_streaming_fixed model={args.model} device={args.device} dtype={args.dtype} seed={seed} gk={args.gate_active_last_k} smoke={args.smoke}", flush=True)

    audit = audit_template_disjointness_v2()
    snap_path = _resolve_data_file(Path(args.snapshot), "wikidata_exp17_snapshot.json")
    pool_path = _resolve_data_file(Path(args.ood_silence_pool), "wikidata_exp22_ood_silence_pool.json")
    snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snapshot["sha256"] == EXPECTED_SNAPSHOT_SHA256, f"Snapshot SHA mismatch: {snapshot['sha256']}"
    lt_pool = json.loads(pool_path.read_text(encoding="utf-8"))
    assert lt_pool["source_snapshot_sha256"] == snapshot["sha256"]
    audit_ood = audit_ood_silence_zero_overlap(
        snapshot, lt_pool["ood_silence_entities"], check_substrings=True, check_rare_tokens=True
    )
    assert audit_ood["all_clean"] is True
    bench = build_all_benchmarks()

    sub_snap = dict(snapshot)
    sub_snap["in_db_entities"] = snapshot["in_db_entities"][: smoke_limit(len(snapshot["in_db_entities"]), args, cap=8)]
    sub_snap["cal_null_entities"] = snapshot["cal_null_entities"][: smoke_limit(len(snapshot["cal_null_entities"]), args, cap=4)]
    sub_snap["ood_entities"] = snapshot["ood_entities"][: smoke_limit(len(snapshot["ood_entities"]), args, cap=4)]
    sub_snap["old_world_popular"] = snapshot["old_world_popular"][: smoke_limit(len(snapshot["old_world_popular"]), args, cap=4)]
    ood_sil_entities = lt_pool["ood_silence_entities"][: smoke_limit(len(lt_pool["ood_silence_entities"]), args, cap=12)]

    n_s2 = smoke_limit(48, args, cap=4)
    n_sm = smoke_limit(48, args, cap=4)
    l_eval_slice = bench["L_eval"][: smoke_limit(len(bench["L_eval"]), args, cap=2)]
    exp23_mod.STREAM_2STORED_TEMPLATES = STREAM_2STORED_TEMPLATES_V2
    exp23_mod.STREAM_MIXED_TEMPLATES = STREAM_MIXED_TEMPLATES_V2
    domain_to_rels = build_domain_to_rels(sub_snap)
    stream_2stored = exp23_mod.build_stream_2stored_passages(sub_snap["in_db_entities"], n_passages=n_s2, seed=seed)
    stream_mixed = exp23_mod.build_stream_mixed_passages(
        sub_snap["in_db_entities"], sub_snap["ood_entities"], sub_snap["old_world_popular"],
        n_passages=n_sm, seed=seed,
    )
    stream_prose = build_stream_prose_passages(l_eval_slice, n_neutral=smoke_limit(32, args, cap=4))

    result: Dict[str, Any] = {
        "experiment": "exp23b_streaming_fixed",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "model": args.model,
            "dtype": args.dtype,
            "device": args.device,
            "seed": seed,
            "smoke": bool(args.smoke),
            "gate_active_last_k": args.gate_active_last_k,
            "binary_gate": True,
            "rel_tap_band": "early_mid",
            "key_layer": 1,
            "key_mode": "simhash_1layer_256bit",
            "eval_greedy": bool(args.eval_greedy),
        },
        "audit_disjointness": audit,
        "cartridges": {},
        "arms": {},
        "verdicts": {},
    }
    if args.skip_existing and args.out and Path(args.out).exists():
        result = json.loads(Path(args.out).read_text(encoding="utf-8"))

    selected_ids = (
        {s["arm_id"] for s in ARM_SPECS_23B}
        if args.arms == "all"
        else {x.strip() for x in args.arms.split(",") if x.strip()}
    )
    selected_specs = [s for s in ARM_SPECS_23B if s["arm_id"] in selected_ids]

    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype, device=args.device)
    in_facts = flatten_facts(sub_snap["in_db_entities"])
    atomic_facts = build_mixed_qa_and_prose_atomic_facts(in_facts)
    anchor_texts = ([str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]])[: smoke_limit(999, args, cap=8)]
    ood_sil_p, ood_sil_e = build_ood_silence_prompts(
        ood_sil_entities, domain_to_rels, frames=FOUR_FRAMES + PROSE_CLOZE_FRAMES
    )

    max_len = seq_buckets[-1]
    prose_seqs = [tok.encode(p, add_special_tokens=True)[:max_len] for p in stream_prose]
    s2_toks = [_tokenize_2stored_item(tok, it, max_len) for it in stream_2stored]
    sm_toks = [_tokenize_mixed_item(tok, it, max_len) for it in stream_mixed]

    n_iso = smoke_limit(len(in_facts) * 2, args, cap=8)
    iso_eval_prompts = [qp for f in in_facts for qp in f["eval_qas"]][:n_iso]
    iso_eval_vals = [f["value"] for f in in_facts for _ in f["eval_qas"]][:n_iso]
    iso_eval_toks = []
    for p, v in zip(iso_eval_prompts, iso_eval_vals):
        ids, cs, ce = _tokenize_span_bounds(tok, p, v)
        iso_eval_toks.append({"ids": ids[:max_len], "cs": min(cs, max_len), "ce": min(ce, max_len)})

    alias_slice = snapshot["wiki_alias_items"][: smoke_limit(len(snapshot["wiki_alias_items"]), args, cap=8)]
    alias_prompts = [str(it["prompt"]) for it in alias_slice]
    alias_vals = [str(it["value"]) for it in alias_slice]
    alias_toks = []
    for p, v in zip(alias_prompts, alias_vals):
        ids, cs, ce = _tokenize_span_bounds(tok, p, v)
        alias_toks.append({"ids": ids[:max_len], "cs": min(cs, max_len), "ce": min(ce, max_len)})

    ood_ps, _, _, _ = build_ood_eval_prompts(sub_snap["ood_entities"], domain_to_rels, DEFAULT_EVAL_FRAMES)
    ood_ps = ood_ps[: smoke_limit(len(ood_ps), args, cap=8)]
    ood_toks = [{"ids": tok.encode(p, add_special_tokens=True)[:max_len]} for p in ood_ps]

    old_facts = flatten_facts(sub_snap["old_world_popular"])
    old_ps = [qp for f in old_facts for qp in f["eval_qas"]][: smoke_limit(len(old_facts) * 2, args, cap=8)]
    old_vs = [f["value"] for f in old_facts for _ in f["eval_qas"]][: len(old_ps)]
    old_toks = []
    for p, v in zip(old_ps, old_vs):
        ids, cs, ce = _tokenize_span_bounds(tok, p, v)
        old_toks.append({"ids": ids[:max_len], "cs": min(cs, max_len), "ce": min(ce, max_len)})

    p5_items = snapshot.get("pool5_queries", [])[: smoke_limit(len(snapshot.get("pool5_queries", [])), args, cap=8)]
    if p5_items and isinstance(p5_items[0], dict) and "prompt" in p5_items[0]:
        p5_ps = [str(it["prompt"]) for it in p5_items]
    else:
        p5_ps = build_known_ent_neg_cal(sub_snap["in_db_entities"], snapshot["pool5_unstored_relations"], DEFAULT_EVAL_FRAMES)[: smoke_limit(60, args, cap=8)]
    p5_toks = [{"ids": tok.encode(p, add_special_tokens=True)[:max_len]} for p in p5_ps]

    stored_vals_norm = {normalize_answer(f["value"]) for f in flatten_facts(snapshot["in_db_entities"]) if normalize_answer(f["value"])}
    datasets = {
        "prose_texts": stream_prose,
        "prose_seqs": prose_seqs,
        "stream_2stored": stream_2stored,
        "s2_toks": s2_toks,
        "stream_mixed": stream_mixed,
        "sm_toks": sm_toks,
        "stored_vals_norm": stored_vals_norm,
        "iso_eval_prompts": iso_eval_prompts,
        "iso_eval_vals": iso_eval_vals,
        "iso_eval_toks": iso_eval_toks,
        "alias_prompts": alias_prompts,
        "alias_vals": alias_vals,
        "alias_toks": alias_toks,
        "ood_toks": ood_toks,
        "old_toks": old_toks,
        "pool5_toks": p5_toks,
    }

    print("[core] Caching Core reference log-probs & spans...", flush=True)
    core_ref = compute_core_reference(
        model, tok, prose_seqs, s2_toks, sm_toks, old_toks, iso_eval_toks, alias_toks,
        batch_size=args.eval_batch_size, seq_buckets=seq_buckets, xla_static=False,
    )

    needed_carts = {s["cart"]: (s["band"], s["recipe"]) for s in selected_specs if s["cart"] is not None}
    carts: Dict[str, DBCartridge] = {}
    for cid in sorted(needed_carts.keys()):
        bname, rname = needed_carts[cid]
        cart, cmeta = _train_or_load_cartridge_23b(
            cid, bname, rname, model, tok, args.model,
            atomic_facts, anchor_texts, ood_sil_p, ood_sil_e,
            args, seed, args.cache_dir,
        )
        carts[cid] = cart
        result["cartridges"][cid] = cmeta
        if args.out:
            save_json_atomic(args.out, result)

    # Decoupled early tap (`slda_k32` @ `early_mid`, `simhash_1layer_256bit` @ `l_key = 1`)
    num_layers = len(get_transformer_layers(model))
    bands_map = resolve_depth_bands(args.model, num_layers)
    ing_gate = _fit_slda_gate(
        model, tok, sub_snap, bench, bands_map["early_mid"],
        max_rank=32, seed=seed, batch_size=args.eval_batch_size,
    )
    cal_in_ps = [qp for f in in_facts for qp in f["cal_qas"]][: smoke_limit(len(in_facts) * 2, args, cap=16)]
    cal_null_ps, _, _, _ = build_ood_eval_prompts(sub_snap["cal_null_entities"], domain_to_rels, DEFAULT_CAL_FRAMES)
    cal_null_ps = cal_null_ps[: smoke_limit(len(cal_null_ps), args, cap=16)]
    key_bank: StreamingKeyBank = build_streaming_key_bank(
        model, tok, sub_snap["in_db_entities"], cal_in_ps, cal_null_ps, bench["L_cal"],
        l_key=1, mode="simhash_1layer_256bit", batch_size=args.eval_batch_size, seq_buckets=seq_buckets,
    )

    for spec in selected_specs:
        arm_id = spec["arm_id"]
        if result["arms"].get(arm_id, {}).get("status") == "ok":
            print(f"[skip] {arm_id}", flush=True)
            continue
        cart = carts.get(spec["cart"]) if spec["cart"] else None
        use_ing = ing_gate if spec["g_rel"] == "slda_margin" else None
        use_kb = key_bank if spec["prov"] == "simhash_1layer_256bit" else None
        print(f"[eval] {arm_id} (band={spec['band']}, g_rel={spec['g_rel']}, binary={spec['binary']})...", flush=True)
        metrics = evaluate_arm(
            spec, model, tok, cart, use_ing, use_kb, core_ref, datasets,
            batch_size=args.eval_batch_size, seq_buckets=seq_buckets,
            xla_static=False, eval_greedy=bool(args.eval_greedy),
            binary_gate=bool(spec["binary"]),
        )
        metrics["binary_gate"] = bool(spec["binary"])
        result["arms"][arm_id] = metrics
        print(
            f"  -> dKL={metrics['delta_kl_prose']:.4f} ppl_x={metrics['ppl_ratio']:.4f} "
            f"fpr={metrics['prose_fpr']:.4f} | eval_em={metrics['eval_em']:.3f} "
            f"s2_j={metrics['stream_2stored_joint_first_tok_acc']:.3f} "
            f"2s_bits={metrics['stream_2stored_bits_gain']:.2f} "
            f"ood_kl={metrics['stream_mixed_ood_delta_kl']:.4f} "
            f"leak={metrics['stream_mixed_ood_leak_rate']:.3f} "
            f"gam={metrics['stream_mixed_gamma_stored']:.3f}/{metrics['stream_mixed_gamma_ood']:.3f}",
            flush=True,
        )
        if args.out:
            save_json_atomic(args.out, result)

    result["verdicts"] = compute_verdicts_23b(result["arms"])
    if args.out:
        save_json_atomic(args.out, result)
    print(f"[done] verdicts={json.dumps(result['verdicts'])}", flush=True)


if __name__ == "__main__":
    main()
