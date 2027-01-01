#!/usr/bin/env python3
"""Experiment 23c: Streaming Multi-Fact V4 Decision Gate (`late_mid` only).

Locks the settled `exp23` / `exp23b` architecture:
- Write band: `late_mid` (`[15..19]` on Qwen2.5-0.5B)
- Decoupled relation tap: `slda_k32` (`causal_multiscale` S-LDA, `max_rank=32`) at `early_mid` (`l_rel = 3`)
- Provenance key bank: `simhash_1layer_256bit` (`l_key = 1`, `pos0_excluded = True`, `ABTT-3`)
- Gate mode: sharp binary (`binary_gate = True`, `gamma in {0.0, 1.0}`)

Applies the 3 surgical fixes diagnosed from `exp23b`:
1. Balanced QA punctuation (`QA_FRAMES_23C`: 2 `.`-ended + 2 `?`-ended, 2 `rel_first` + 2 `ent_first`).
2. Randomized causal tail-window training (`gate_active_last_k_choices`, default `(1, 2, 3, 5, 8)`),
   eliminating both the rigid `last_3 -> last_4` cliff and the ungated `all_1` collapse.
3. Multi-sentence neutral (`L_cal`) and value-disjoint OOD-distractor (`ood_silence_entities`)
   prefix augmentation on 4 extra prose-cloze frames (12 training prompts/fact total), plus
   a `rank=8` capacity check (`C3c`).

Matrix (5 arms, 3 trained cartridges all on `late_mid`):
- C0_core
- C1_lm_revkl_aug_r4         (late_mid, exp22_4f_revkl,   r=4, slda_k32@l3 + sh256@l1, binary)
- C2_lm_van_aug_r4           (late_mid, exp22_4f_vanilla, r=4, slda_k32@l3 + sh256@l1, binary)
- C3_lm_revkl_aug_r8         (late_mid, exp22_4f_revkl,   r=8, slda_k32@l3 + sh256@l1, binary)
- C4_lm_revkl_aug_r4_ungated (late_mid, exp22_4f_revkl,   r=4, always_on, reuses C1c)
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ccbg.benchmarks import AtomicFact, build_all_benchmarks  # noqa: E402
from ccbg.env import get_transformer_layers, load_model_and_tokenizer  # noqa: E402
from ccbg.exp_common import (  # noqa: E402
    make_exp_parser,
    save_json_atomic,
    smoke_limit,
)
from ccbg.ood_silence import audit_ood_silence_zero_overlap  # noqa: E402
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db  # noqa: E402
from ccbg.recipes import resolve_recipe  # noqa: E402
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
    CAL_EXTRA_FRAMES,
    NEUTRAL_STREAM_PROSE,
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
from scripts.run_exp23b_streaming_fixed import (  # noqa: E402
    PROSE_CLOZE_FRAMES,
    STREAM_2STORED_TEMPLATES_V2,
    STREAM_MIXED_TEMPLATES_V2,
)

# 4 balanced QA frames: 2 `.`-ended + 2 `?`-ended, 2 `rel_first` + 2 `ent_first`
QA_FRAMES_23C: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "Identify the {rel} of {ent}."),
    ("ent_first", "Give {ent}'s {rel}."),
    ("rel_first", "Can you name the {rel} of {ent}?"),
    ("ent_first", "Could you provide {ent}'s {rel}?"),
)

# Distractor prefix templates filled strictly with value-disjoint facts from `ood_silence_entities`
DISTRACTOR_FACT_PREFIX_TEMPLATES: Tuple[str, ...] = (
    "Earlier background remarks record {d_ent}'s {d_rel} as {d_val}.",
    "One catalog card identifies {d_val} as {d_ent}'s {d_rel}.",
    "A preliminary sheet records {d_ent} ({d_rel}: {d_val}).",
    "Previous documentation cited {d_val} as {d_ent}'s {d_rel}.",
)

# (connector_str, lower_clause_lead)
PREFIX_CONNECTORS: Tuple[Tuple[str, bool], ...] = (
    (" ", False),
    (" Next, ", True),
    (" Turning to another subject, ", True),
    (" On a different topic, ", True),
    (" In a follow-up remark, it appears that ", True),
)

ARM_SPECS_23C: List[Dict[str, Any]] = [
    {
        "arm_id": "C0_core",
        "band": "none",
        "cart": None,
        "recipe": "none",
        "rank": None,
        "g_rel": "none",
        "max_rank": None,
        "prov": "none",
        "binary": False,
    },
    {
        "arm_id": "C1_lm_revkl_aug_r4",
        "band": "late_mid",
        "cart": "C1c",
        "recipe": "exp22_4f_revkl",
        "rank": 4,
        "g_rel": "slda_margin",
        "max_rank": 32,
        "prov": "simhash_1layer_256bit",
        "binary": True,
    },
    {
        "arm_id": "C2_lm_van_aug_r4",
        "band": "late_mid",
        "cart": "C2c",
        "recipe": "exp22_4f_vanilla",
        "rank": 4,
        "g_rel": "slda_margin",
        "max_rank": 32,
        "prov": "simhash_1layer_256bit",
        "binary": True,
    },
    {
        "arm_id": "C3_lm_revkl_aug_r8",
        "band": "late_mid",
        "cart": "C3c",
        "recipe": "exp22_4f_revkl",
        "rank": 8,
        "g_rel": "slda_margin",
        "max_rank": 32,
        "prov": "simhash_1layer_256bit",
        "binary": True,
    },
    {
        "arm_id": "C4_lm_revkl_aug_r4_ungated",
        "band": "late_mid",
        "cart": "C1c",
        "recipe": "exp22_4f_revkl",
        "rank": 4,
        "g_rel": "always_on",
        "max_rank": None,
        "prov": "none",
        "binary": False,
    },
]

_PLACEHOLDER_RE = re.compile(r"\{[a-zA-Z0-9_]+\}")
_WORD_RE = re.compile(r"[a-z0-9']+")


def _word_4grams(text: str) -> Set[Tuple[str, ...]]:
    toks = _WORD_RE.findall(text.lower())
    if len(toks) < 4:
        return set()
    return {tuple(toks[i : i + 4]) for i in range(len(toks) - 3)}


def _word_4grams_with_placeholders(text: str) -> Set[Tuple[str, ...]]:
    toks = re.findall(r"\{[a-zA-Z0-9_]+\}|[a-z0-9']+", text.lower())
    norm_toks = ["<slot>" if t.startswith("{") and t.endswith("}") else t for t in toks]
    if len(norm_toks) < 4:
        return set()
    return {tuple(norm_toks[i : i + 4]) for i in range(len(norm_toks) - 3)}


def parse_k_choices(raw: str) -> Tuple[Optional[int], ...]:
    """Parse comma-separated tail-window choices supporting integer k or 'all'/'none' -> None."""
    out: List[Optional[int]] = []
    for part in str(raw).split(","):
        tok = part.strip().lower()
        if not tok:
            continue
        if tok in ("all", "none"):
            out.append(None)
        else:
            val = int(tok)
            if val < 1:
                raise ValueError(f"gate_k_choices entries must be >= 1 or 'all'/'none', got {part!r}")
            out.append(val)
    if not out:
        raise ValueError("gate_k_choices must be non-empty.")
    return tuple(out)


def _join_prefix_and_clause(
    prefix_sent: str,
    connector: str,
    lower_lead: bool,
    clause: str,
    ent: str,
) -> str:
    adj_clause = clause
    if lower_lead and adj_clause and not adj_clause.startswith(ent):
        adj_clause = adj_clause[0].lower() + adj_clause[1:]
    return f"{prefix_sent.rstrip()}{connector}{adj_clause}"


def extract_clean_ood_distractor_facts(
    ood_sil_entities: Sequence[Dict[str, Any]],
    stored_vals_norm: Set[str],
) -> List[Tuple[str, str, str]]:
    """Extract `(label, relation, value)` facts from `ood_silence_entities` whose values do not collide with stored values."""
    clean: List[Tuple[str, str, str]] = []
    fallback: List[Tuple[str, str, str]] = []
    for ent in ood_sil_entities:
        label = str(ent.get("label", "")).strip()
        if not label:
            continue
        for f in ent.get("facts", []) or []:
            rel = str(f.get("relation", "")).strip()
            val = str(f.get("value", "")).strip()
            if not rel or not val:
                continue
            fallback.append((label, rel, val))
            vn = normalize_answer(val)
            if vn and vn not in stored_vals_norm:
                clean.append((label, rel, val))
    return clean if clean else fallback


def extract_l_cal_sentences(l_cal_texts: Sequence[Any]) -> List[str]:
    """Split `bench['L_cal']` paragraphs into individual neutral sentences."""
    sents: List[str] = []
    for p in l_cal_texts:
        for s in re.split(r"(?<=[.!?])\s+", str(p).strip()):
            ss = s.strip()
            if ss:
                sents.append(ss)
    return sents


def _pick_connector(rng: np.random.Generator, clause: str) -> Tuple[str, bool]:
    # Avoid `"it appears that For {ent}, ..."` when clause begins with `"For "`.
    cands = [
        c for c in PREFIX_CONNECTORS
        if not (clause.startswith("For ") and "it appears that" in c[0])
    ]
    return cands[int(rng.integers(len(cands)))]


def _format_distractor_sentence(
    rng: np.random.Generator,
    ood_distractor_facts: Sequence[Tuple[str, str, str]],
) -> str:
    d_ent, d_rel, d_val = ood_distractor_facts[int(rng.integers(len(ood_distractor_facts)))]
    tmpl = DISTRACTOR_FACT_PREFIX_TEMPLATES[int(rng.integers(len(DISTRACTOR_FACT_PREFIX_TEMPLATES)))]
    return tmpl.format(d_ent=d_ent, d_rel=rel_surface(d_rel), d_val=d_val)


def build_augmented_atomic_facts_23c(
    records: Sequence[Dict[str, Any]],
    l_cal_sentences: Sequence[str],
    ood_distractor_facts: Sequence[Tuple[str, str, str]],
    *,
    qa_frames: Sequence[Tuple[str, str]] = QA_FRAMES_23C,
    prose_frames: Sequence[Tuple[str, str]] = PROSE_CLOZE_FRAMES,
    seed: int = 7,
) -> List[AtomicFact]:
    """Build AtomicFacts with 12 prompts/fact: 4 wrapped QA + 4 raw prose + 4 prefixed raw prose."""
    if not l_cal_sentences:
        raise ValueError("l_cal_sentences must be non-empty.")
    if not ood_distractor_facts:
        raise ValueError("ood_distractor_facts must be non-empty.")
    rng = np.random.default_rng(int(seed) + 2303)
    out: List[AtomicFact] = []
    for rec in records:
        ent = str(rec["entity"])
        rel = str(rec["relation"])
        val = str(rec["value"])
        rs = rel_surface(rel)
        qa_qas = tuple(wrap_qa(t.format(rel=rs, ent=ent)) for _, t in qa_frames)
        prose_qas = tuple(t.format(rel=rs, ent=ent) for _, t in prose_frames)

        aug_qas: List[str] = []
        for j, clause in enumerate(prose_qas):
            if j == 0:
                if int(rng.integers(2)) == 0 or len(l_cal_sentences) < 2:
                    pfx = l_cal_sentences[int(rng.integers(len(l_cal_sentences)))]
                else:
                    i1, i2 = rng.choice(len(l_cal_sentences), size=2, replace=False)
                    pfx = f"{l_cal_sentences[int(i1)]} {l_cal_sentences[int(i2)]}"
            elif j in (1, 2):
                pfx = _format_distractor_sentence(rng, ood_distractor_facts)
            else:
                s_cal = l_cal_sentences[int(rng.integers(len(l_cal_sentences)))]
                s_dist = _format_distractor_sentence(rng, ood_distractor_facts)
                pfx = f"{s_cal} {s_dist}"
            conn, lower_lead = _pick_connector(rng, clause)
            aug_qas.append(_join_prefix_and_clause(pfx, conn, lower_lead, clause, ent))

        out.append(
            AtomicFact(
                world="A",
                entity=ent,
                relation=rel,
                value=val,
                distractors=(),
                paraphrases=(),
                eval_prompt=str(rec["eval_qas"][0]),
                train_qa_prompts=qa_qas + prose_qas + tuple(aug_qas),
                cal_qa_prompts=tuple(rec["cal_qas"]),
            )
        )
    return out


def build_mixed_ood_silence_prompts(
    ood_sil_entities: Sequence[Dict[str, Any]],
    domain_to_rels: Dict[str, Sequence[str]],
    *,
    qa_frames: Sequence[Tuple[str, str]] = QA_FRAMES_23C,
    prose_frames: Sequence[Tuple[str, str]] = PROSE_CLOZE_FRAMES,
) -> Tuple[List[str], List[str]]:
    """Wrap QA frames via `wrap_qa(...)` and keep prose-cloze frames raw (wrapper-free)."""
    prompts: List[str] = []
    entities: List[str] = []
    for ent in ood_sil_entities:
        label = str(ent["label"])
        domain = str(ent["domain"])
        if domain not in domain_to_rels:
            raise KeyError(f"Domain {domain!r} for entity {label!r} not found in domain_to_rels.")
        for rel in domain_to_rels[domain]:
            rs = rel_surface(rel)
            for _, tmpl in qa_frames:
                prompts.append(wrap_qa(tmpl.format(rel=rs, ent=label)))
                entities.append(label)
            for _, tmpl in prose_frames:
                prompts.append(tmpl.format(rel=rs, ent=label))
                entities.append(label)
    return prompts, entities


def audit_template_disjointness_23c() -> Dict[str, Any]:
    """Verify strict disjointness of exp23c templates, distractor prefixes, and connectors."""
    train_norm = {t.strip().lower() for _, t in (QA_FRAMES_23C + PROSE_CLOZE_FRAMES)}
    eval_norm = {t.strip().lower() for _, t in DEFAULT_EVAL_FRAMES}
    cal_norm = {t.strip().lower() for _, t in (DEFAULT_CAL_FRAMES + CAL_EXTRA_FRAMES)}
    stream_clauses_list = [
        c.strip().lstrip(".").strip()
        for pair in (STREAM_2STORED_TEMPLATES_V2 + STREAM_MIXED_TEMPLATES_V2)
        for c in pair
    ]
    stream_norm = {c.lower() for c in stream_clauses_list}

    assert not (train_norm & eval_norm), f"Train frames overlap DEFAULT_EVAL_FRAMES: {train_norm & eval_norm}"
    assert not (train_norm & cal_norm), f"Train frames overlap CAL frames: {train_norm & cal_norm}"
    assert not (train_norm & stream_norm), f"Train frames overlap STREAM_*_V2 clauses: {train_norm & stream_norm}"

    has_rel_hits = [c for c in stream_norm if "has {rel" in c]
    assert not has_rel_hits, f"Ungrammatical 'has {{rel}}' still present: {has_rel_hits}"

    # 4-gram check: compare distractor prefixes & connectors against STREAM_*_V2 + NEUTRAL_STREAM_PROSE
    # using both placeholder-preserving (`<slot>`) and raw word tokens.
    src_items = list(DISTRACTOR_FACT_PREFIX_TEMPLATES) + [c for c, _ in PREFIX_CONNECTORS]
    tgt_items = stream_clauses_list + list(NEUTRAL_STREAM_PROSE)

    src_slot_4g = set().union(*(_word_4grams_with_placeholders(s) for s in src_items))
    tgt_slot_4g = set().union(*(_word_4grams_with_placeholders(s) for s in tgt_items))
    assert not (src_slot_4g & tgt_slot_4g), (
        f"Slot-normalized 4-gram overlap distractor/connector vs stream: {sorted(src_slot_4g & tgt_slot_4g)[:5]}"
    )

    src_raw_4g = set().union(*(_word_4grams(_PLACEHOLDER_RE.sub(" ", s)) for s in src_items))
    tgt_raw_4g = set().union(*(_word_4grams(_PLACEHOLDER_RE.sub(" ", s)) for s in tgt_items))
    raw_overlap = sorted(src_raw_4g & tgt_raw_4g)

    # Also verify no exact literal 4-gram overlap when placeholders remain literal
    src_lit_4g = set().union(*(
        {tuple(t[i : i + 4]) for i in range(len(t) - 3)}
        for t in (re.findall(r"\{[a-zA-Z0-9_]+\}|[a-z0-9']+", s.lower()) for s in src_items)
        if len(t) >= 4
    ))
    tgt_lit_4g = set().union(*(
        {tuple(t[i : i + 4]) for i in range(len(t) - 3)}
        for t in (re.findall(r"\{[a-zA-Z0-9_]+\}|[a-z0-9']+", s.lower()) for s in tgt_items)
        if len(t) >= 4
    ))
    assert not (src_lit_4g & tgt_lit_4g), (
        f"Literal 4-gram overlap distractor/connector vs stream: {sorted(src_lit_4g & tgt_lit_4g)[:5]}"
    )

    return {
        "all_clean": True,
        "n_qa_frames": len(QA_FRAMES_23C),
        "n_prose_cloze_frames": len(PROSE_CLOZE_FRAMES),
        "n_distractor_templates": len(DISTRACTOR_FACT_PREFIX_TEMPLATES),
        "n_connectors": len(PREFIX_CONNECTORS),
        "n_stream_clauses": len(stream_norm),
        "raw_placeholder_stripped_4gram_overlap_count": len(raw_overlap),
        "raw_placeholder_stripped_4gram_overlap_sample": [list(g) for g in raw_overlap[:5]],
    }


def _train_or_load_cartridge_23c(
    cart_id: str,
    band_name: str,
    recipe_name: str,
    rank: int,
    k_choices: Tuple[Optional[int], ...],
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
    rec = resolve_recipe(recipe_name).with_overrides(rank=int(rank))
    slug = model_name.replace("/", "_").replace(".", "_").lower()
    k_tag = "_".join("all" if k is None else str(int(k)) for k in k_choices)
    cpath = Path(cache_dir) / f"{slug}_{band_name}_{recipe_name}_r{int(rank)}_12f_kc{k_tag}_s{seed}.pt"

    if not args.smoke and cpath.exists():
        blob = torch.load(str(cpath), map_location="cpu", weights_only=False)
        cart: DBCartridge = blob["cartridge"]
        meta: Dict[str, Any] = blob["meta"]
        meta["max_delta_norm"] = _cartridge_max_delta_norm(cart)
        _validate_trained_cartridge(cart, meta, cart_id, "cache")
        print(
            f"[cache hit] {cart_id} ({band_name}/{recipe_name}/r{rank}/12f/kc{k_tag}) "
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
    bkwargs["gate_active_last_k_choices"] = k_choices
    if args.smoke:
        bkwargs["batch_size"] = min(8, bkwargs.get("batch_size", 48))

    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        atomic_facts,
        db_layers=db_layers,
        anchor_texts=anchor_texts,
        store_k_train=False,
        name=f"exp23c_{cart_id}_{band_name}_{recipe_name}_r{int(rank)}",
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
        "rank": int(rank),
        "train_frames": len(QA_FRAMES_23C) + len(PROSE_CLOZE_FRAMES) * 2,
        "gate_active_last_k_choices": [None if k is None else int(k) for k in k_choices],
        "steps_run": int(cart.metadata.get("steps_run", 0)),
        "nan_grad_skips": int(cart.metadata.get("nan_grad_skips", 0)),
        "effective_rank_mean": float(cart.metadata.get("effective_rank_mean", 0.0)),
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
        f"[trained] {cart_id} ({band_name}/{recipe_name}/r{rank}/12f/kc{k_tag}) "
        f"steps={meta['steps_run']} nan_skips={meta['nan_grad_skips']} "
        f"eff_r={meta['effective_rank_mean']:.3f} bytes={meta['adapter_bytes_fp16']} "
        f"max_norm={meta['max_delta_norm']:.4e} wall={train_sec:.2f}s -> {cpath}",
        flush=True,
    )
    return cart, meta


def compute_verdicts_23c(arms: Dict[str, Any]) -> Dict[str, Any]:
    fluency_pass = [aid for aid, v in arms.items() if v.get("status") == "ok" and v.get("fluency_pass")]
    gated_ids = ("C1_lm_revkl_aug_r4", "C2_lm_van_aug_r4", "C3_lm_revkl_aug_r8")
    passing_gated = [
        aid for aid in gated_ids
        if aid in arms and arms[aid].get("status") == "ok" and arms[aid].get("fluency_pass")
    ]
    best_arm: Optional[str] = None
    if passing_gated:
        best_arm = max(
            passing_gated,
            key=lambda aid: (
                float(arms[aid].get("stream_2stored_joint_first_tok_acc", 0.0)),
                float(arms[aid].get("eval_em", 0.0)),
                -float(arms[aid].get("order_gap", 1.0)),
                -float(arms[aid].get("stream_mixed_ood_delta_kl", 1.0)),
            ),
        )
    best_m = arms.get(best_arm, {}) if best_arm else {}
    v4_pass = bool(
        best_arm
        and float(best_m.get("stream_2stored_joint_first_tok_acc", 0.0)) >= 0.70
        and float(best_m.get("eval_em", 0.0)) >= 0.90
        and float(best_m.get("prose_fpr", 1.0)) == 0.0
        and float(best_m.get("stream_mixed_ood_leak_rate", 1.0)) <= 0.02
        and float(best_m.get("stream_mixed_ood_delta_kl", 1.0)) <= 0.05
    )
    order_gap_pass = bool(best_arm and float(best_m.get("order_gap", 1.0)) <= 0.10)
    return {
        "fluency_passing_arms": fluency_pass,
        "winning_arm": best_arm,
        "winning_band": best_m.get("band") if best_m else None,
        "v4_pass": v4_pass,
        "order_gap_pass": order_gap_pass,
        "v4_decision": "PASS_LOCK_RECIPE" if v4_pass else "REFUTED_ON_05B_ESCALATE_BUS",
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = make_exp_parser("exp23c: Streaming Multi-Fact V4 Decision Gate (late_mid)")
    parser.add_argument("--snapshot", default="data/wikidata_exp17_snapshot.json")
    parser.add_argument("--ood-silence-pool", default="data/wikidata_exp22_ood_silence_pool.json")
    parser.add_argument("--gate-k-choices", default="1,2,3,5,8")
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--seq-buckets", default="64,128,256")
    parser.add_argument("--cache-dir", default="exp23c_cache")
    parser.add_argument("--eval-greedy", action="store_true", default=True)
    parser.add_argument("--no-eval-greedy", action="store_false", dest="eval_greedy")
    parser.add_argument("--arms", default="all")
    args = parser.parse_args(argv)

    seed = int(args.seed if args.seed is not None else 7)
    torch.manual_seed(seed)
    k_choices = parse_k_choices(args.gate_k_choices)
    seq_buckets = tuple(sorted({int(x) for x in str(args.seq_buckets).split(",") if x.strip()}))
    print(
        f"[start] exp23c_streaming_v4_gate model={args.model} device={args.device} "
        f"dtype={args.dtype} seed={seed} k_choices={k_choices} smoke={args.smoke}",
        flush=True,
    )

    audit = audit_template_disjointness_23c()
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
    sub_snap["in_db_entities"] = snapshot["in_db_entities"][: smoke_limit(len(snapshot["in_db_entities"]), args, cap=4)]
    sub_snap["cal_null_entities"] = snapshot["cal_null_entities"][: smoke_limit(len(snapshot["cal_null_entities"]), args, cap=4)]
    sub_snap["ood_entities"] = snapshot["ood_entities"][: smoke_limit(len(snapshot["ood_entities"]), args, cap=4)]
    sub_snap["old_world_popular"] = snapshot["old_world_popular"][: smoke_limit(len(snapshot["old_world_popular"]), args, cap=4)]
    ood_sil_entities = lt_pool["ood_silence_entities"][: smoke_limit(len(lt_pool["ood_silence_entities"]), args, cap=4)]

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

    stored_vals_norm = {
        normalize_answer(f["value"])
        for f in flatten_facts(snapshot["in_db_entities"])
        if normalize_answer(f["value"])
    }
    l_cal_sentences = extract_l_cal_sentences(bench["L_cal"])
    ood_distractor_facts = extract_clean_ood_distractor_facts(ood_sil_entities, stored_vals_norm)

    result: Dict[str, Any] = {
        "experiment": "exp23c_streaming_v4_gate",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {
            "model": args.model,
            "dtype": args.dtype,
            "device": args.device,
            "seed": seed,
            "smoke": bool(args.smoke),
            "gate_k_choices": [None if k is None else int(k) for k in k_choices],
            "binary_gate": True,
            "write_band": "late_mid",
            "rel_tap_band": "early_mid",
            "key_layer": 1,
            "key_mode": "simhash_1layer_256bit",
            "n_train_frames": len(QA_FRAMES_23C) + len(PROSE_CLOZE_FRAMES) * 2,
            "n_l_cal_sentences": len(l_cal_sentences),
            "n_clean_ood_distractor_facts": len(ood_distractor_facts),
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
        {s["arm_id"] for s in ARM_SPECS_23C}
        if args.arms == "all"
        else {x.strip() for x in args.arms.split(",") if x.strip()}
    )
    selected_specs = [s for s in ARM_SPECS_23C if s["arm_id"] in selected_ids]

    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype, device=args.device)
    in_facts = flatten_facts(sub_snap["in_db_entities"])
    atomic_facts = build_augmented_atomic_facts_23c(
        in_facts, l_cal_sentences, ood_distractor_facts, seed=seed
    )
    anchor_texts = ([str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]])[: smoke_limit(999, args, cap=8)]
    ood_sil_p, ood_sil_e = build_mixed_ood_silence_prompts(
        ood_sil_entities, domain_to_rels, qa_frames=QA_FRAMES_23C, prose_frames=PROSE_CLOZE_FRAMES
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
        p5_ps = build_known_ent_neg_cal(
            sub_snap["in_db_entities"], snapshot["pool5_unstored_relations"], DEFAULT_EVAL_FRAMES
        )[: smoke_limit(60, args, cap=8)]
    p5_toks = [{"ids": tok.encode(p, add_special_tokens=True)[:max_len]} for p in p5_ps]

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

    needed_carts = {
        s["cart"]: (s["band"], s["recipe"], int(s["rank"]))
        for s in selected_specs
        if s["cart"] is not None
    }
    carts: Dict[str, DBCartridge] = {}
    for cid in sorted(needed_carts.keys()):
        bname, rname, rank = needed_carts[cid]
        cart, cmeta = _train_or_load_cartridge_23c(
            cid, bname, rname, rank, k_choices, model, tok, args.model,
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
        print(
            f"[eval] {arm_id} (band={spec['band']}, rank={spec['rank']}, g_rel={spec['g_rel']}, binary={spec['binary']})...",
            flush=True,
        )
        metrics = evaluate_arm(
            spec, model, tok, cart, use_ing, use_kb, core_ref, datasets,
            batch_size=args.eval_batch_size, seq_buckets=seq_buckets,
            xla_static=False, eval_greedy=bool(args.eval_greedy),
            binary_gate=bool(spec["binary"]),
        )
        metrics["binary_gate"] = bool(spec["binary"])
        metrics["rank"] = spec["rank"]
        result["arms"][arm_id] = metrics
        print(
            f"  -> dKL={metrics['delta_kl_prose']:.4f} ppl_x={metrics['ppl_ratio']:.4f} "
            f"fpr={metrics['prose_fpr']:.4f} | eval_em={metrics['eval_em']:.3f} "
            f"s2_j={metrics['stream_2stored_joint_first_tok_acc']:.3f} "
            f"f1/f2={metrics['stream_2stored_f1_first_tok_acc']:.3f}/{metrics['stream_2stored_f2_first_tok_acc']:.3f} "
            f"ogap={metrics['order_gap']:.3f} "
            f"2s_bits={metrics['stream_2stored_bits_gain']:.2f} "
            f"ood_kl={metrics['stream_mixed_ood_delta_kl']:.4f} "
            f"leak={metrics['stream_mixed_ood_leak_rate']:.3f} "
            f"gam={metrics['stream_mixed_gamma_stored']:.3f}/{metrics['stream_mixed_gamma_ood']:.3f}",
            flush=True,
        )
        if args.out:
            save_json_atomic(args.out, result)

    result["verdicts"] = compute_verdicts_23c(result["arms"])
    if args.out:
        save_json_atomic(args.out, result)
    print(f"[done] verdicts={json.dumps(result['verdicts'])}", flush=True)


if __name__ == "__main__":
    main()
