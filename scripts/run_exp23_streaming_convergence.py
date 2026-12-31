#!/usr/bin/env python3
"""Experiment 23 (`exp23`): Streaming Multi-Fact Convergence Suite.

Tests `exp21` decoupled early key taps (`l_key=1`, `pos-0` sink excluded + `ABTT-3`),
`exp22` 4-frame reverse-KL OOD-silent cartridges (`0 KB` index-free vs compressed key banks),
and `causal_multiscale` S-LDA ingress (full vs low-rank whitener `k=64/32` vs linear)
jointly inside a single strictly causal, wrapper-free token stream across `early_mid` and
`late_mid` write bands.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import build_all_benchmarks, wrap_qa  # noqa: E402
from ccbg.bus_controller import (  # noqa: E402
    PreBandIngressGate,
    _build_parallel_delta_hooks,
    _extract_hidden_states,
    fit_slda_preband_ingress_gate,
)
from ccbg.env import (  # noqa: E402
    configure_cpu_env,
    get_model_device,
    get_transformer_layers,
    is_xla_device,
    load_model_and_tokenizer,
    xla_mark_step,
)
from ccbg.exp_common import (  # noqa: E402
    load_checkpoint_json,
    make_exp_parser,
    make_result_header,
    save_json_atomic,
    smoke_limit,
)
from ccbg.ood_silence import (  # noqa: E402
    _resolve_pad_id,
    audit_ood_silence_zero_overlap,
    build_ood_silence_prompts,
)
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db  # noqa: E402
from ccbg.realworld_benchmarks import load_counterfact_benchmark  # noqa: E402
from ccbg.recipes import get_recipe, resolve_recipe  # noqa: E402
from ccbg.sharding import (  # noqa: E402
    make_jl_matrix,
    make_simhash_matrix,
    measure_restore_diff,
    project_jl64,
    project_simhash_packed,
)
from ccbg.tap_gate import ABTTNormalizer  # noqa: E402
from scripts.run_exp17_wikidata_compression import (  # noqa: E402
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    DEFAULT_GREL_EXTRA_FRAMES,
    DEFAULT_TRAIN_FRAMES,
    flatten_facts,
    normalize_answer,
    rel_surface,
    resolve_depth_bands,
)
from scripts.run_exp22_ood_silence import (  # noqa: E402
    EXPECTED_SNAPSHOT_SHA256,
    _prose_prefix_windows,
    _safe_auroc,
    _stratified_item_split,
    build_atomic_facts_from_records,
    build_domain_to_rels,
    build_known_ent_neg_cal,
    build_ood_eval_prompts,
    exact_match_norm,
)

FOUR_FRAMES: Tuple[Tuple[str, str], ...] = tuple(DEFAULT_TRAIN_FRAMES) + tuple(DEFAULT_GREL_EXTRA_FRAMES)

CAL_EXTRA_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "Catalog entries record the {rel} of {ent} as"),
    ("ent_first", "Background records list {ent}'s {rel} as"),
)

STREAM_2STORED_TEMPLATES: Tuple[Tuple[str, str], ...] = (
    (
        "While preparing notes on the archive, recall that the {rel1} of {ent1} is",
        ". Later in the briefing, it was noted that {ent2}'s {rel2} is",
    ),
    (
        "During the editorial review, analysts noted that {ent1} has {rel1}",
        ". In a separate entry, the {rel2} of {ent2} is listed as",
    ),
    (
        "Historical files mention that {ent1}'s {rel1} is",
        ". Meanwhile, archival entries confirm that the {rel2} of {ent2} is",
    ),
    (
        "An internal memo states that the {rel1} for {ent1} is",
        ". Additionally, independent notes indicate that {ent2} has {rel2}",
    ),
)

STREAM_MIXED_TEMPLATES: Tuple[Tuple[str, str], ...] = (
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
        ". By contrast, a secondary margin note writes that {ent2} has {rel2}",
    ),
    (
        "Reviewers confirmed that {ent1} has {rel1}",
        ". Separately, an unverified clipping claims the {rel2} of {ent2} is",
    ),
)

NEUTRAL_STREAM_PROSE: Tuple[str, ...] = (
    "Modern film restoration balances grain preservation against digital stabilization across archival reels. Lighting technicians calibrate color timing before any sound mix reaches the theater.",
    "An orchestral score often shapes pacing long before dialogue enters a dramatic scene. Composers draft thematic motifs on piano sketches before orchestrating brass and strings.",
    "Independent book publishing relies on careful copyediting, durable typography, and regional distribution networks. Small presses frequently champion experimental fiction and translated essays.",
    "University research libraries curate rare manuscripts alongside open-access digital repositories. Archivists catalog provenance metadata so future scholars can trace marginalia reliably.",
    "Cinema historians compare nitrate prints with later safety-film transfers to detect missing frames. Projection speed standards shifted noticeably during the transition to synchronized sound.",
    "Literary critics examine how serialized novels adapt their chapter endings to weekly reader expectations. Revised hardcover editions often tighten pacing and alter secondary subplots.",
    "Public institutions balance endowment stewardship with accessible tuition and community programming. Campus master plans increasingly prioritize adaptive reuse of historic stone halls.",
    "A veteran director coordinates blocking, lens choice, and rehearsal rhythm across dozens of shooting days. Storyboards help align camera crews when exterior weather turns unpredictable.",
    "Classical chamber music demands close acoustic listening without a conductor guiding every tempo shift. String quartets rehearse phrasing nuances for months before touring concert halls.",
    "Printmakers and bookbinders still sew signatures by hand for limited fine-press monographs. Acid-free rag paper resists yellowing far better than twentieth-century wood-pulp stock.",
    "Founders of technical institutes often drafted broad charters emphasizing both pure inquiry and civic craft. Early laboratory buildings combined lecture amphitheaters with metalworking shops.",
    "Urban transit planning depends on accurate ridership forecasting and resilient substation maintenance. Express corridors work best when feeder bus schedules match train headways.",
    "Botanical gardens maintain seed banks to safeguard heirloom varieties against regional blights. Field botanists press voucher specimens with detailed elevation and soil notes.",
    "Maritime museums preserve wooden hulls by regulating gallery humidity within narrow seasonal bounds. Rigging specialists consult nineteenth-century sail plans when replacing frayed hemp lines.",
    "Radio drama relies on foley artistry and crisp microphone placement to convey spatial depth. Voice actors adjust cadence subtly when performing without visual stage cues.",
    "Architectural preservationists document masonry mortar recipes before repointing historic facades. Lime-based mixes allow older brick walls to breathe through winter freeze cycles.",
    "Culinary historians trace regional spice routes through handwritten household receipt books. Seasonal preservation methods shaped coastal cuisines long before mechanical refrigeration.",
    "Cartographers once engraved copper plates in mirror image to print crisp coastal soundings. Modern hydrographic surveys combine multibeam sonar with satellite altimetry.",
    "Theater costume workshops dye natural woolens and linens to read cleanly under warm stage washes. Quick-change closures hidden along seams keep complex ensemble productions moving.",
    "Astronomical observatories in arid mountain ranges minimize atmospheric distortion for deep-sky imaging. Mirror coatings require periodic stripping and aluminizing inside vacuum chambers.",
    "Ceramicists test local clay bodies at varying kiln atmospheres to control iron-speckle glazes. Reduction firing transforms subtle mineral washes into deep celadon and copper reds.",
    "Civil engineers inspect suspension bridge cables for moisture intrusion inside protective wrapping. Acoustic sensors detect wire breaks long before surface corrosion becomes visible.",
    "Natural history collections store pinned insects in cedar-lined cabinets away from direct ultraviolet light. Curators cross-reference nineteenth-century field notebooks with modern taxonomy.",
    "Jazz ensembles treat lead sheets as flexible blueprints for harmonic reinterpretation during live sets. Rhythm sections modulate dynamics instantaneously behind soloists.",
    "Typeface designers balance counterforms and stroke contrast so small text remains legible on newsprint. Optical sizing adjusts letterspacing automatically between footnotes and headlines.",
    "Regional symphony orchestras commission contemporary overtures alongside standard repertoire cycles. Program notes introduce listeners to unfamiliar harmonic idioms before the downbeat.",
    "Documentary editors assemble hundreds of hours of interview footage into coherent narrative arcs. Subtle ambient room tone smooths cuts between locations recorded weeks apart.",
    "Rare-book conservators mend torn rag leaves with translucent Japanese tissue and wheat-starch paste. Reversible treatments ensure later specialists can inspect original sewing stations.",
    "Higher education consortia share specialized telescopes, supercomputers, and language archives across campuses. Visiting fellowships encourage cross-disciplinary collaboration among early-career scholars.",
    "Cinema sound designers layer wind recordings, distant traffic, and room resonance to ground quiet scenes. Careful equalization prevents low-frequency rumble from masking whispered dialogue.",
    "Print journalism relies on primary-source verification, named attribution, and clear corrections policies. Investigative desks often spend months reconciling public registries with court filings.",
    "Civic museums increasingly digitize storage vaults so teachers can inspect artifacts from afar. Detailed condition photography records patina and tool marks without repeated handling.",
)

# Canonical arm definitions in exact spec order
ARM_SPECS: Tuple[Dict[str, Any], ...] = (
    {"arm_id": "A0_core", "band": "none", "cart": None, "recipe": None, "g_rel": "none", "max_rank": None, "prov": "none"},
    {"arm_id": "A1_em_ungated", "band": "early_mid", "cart": "C1", "recipe": "exp22_4f_revkl", "g_rel": "always_on", "max_rank": None, "prov": "none"},
    {"arm_id": "A2_em_revkl_lin", "band": "early_mid", "cart": "C1", "recipe": "exp22_4f_revkl", "g_rel": "linear", "max_rank": None, "prov": "none"},
    {"arm_id": "A3_em_revkl_slda_full", "band": "early_mid", "cart": "C1", "recipe": "exp22_4f_revkl", "g_rel": "slda_margin", "max_rank": None, "prov": "none"},
    {"arm_id": "A4_em_revkl_slda_k64", "band": "early_mid", "cart": "C1", "recipe": "exp22_4f_revkl", "g_rel": "slda_margin", "max_rank": 64, "prov": "none"},
    {"arm_id": "A5_em_revkl_slda_k32", "band": "early_mid", "cart": "C1", "recipe": "exp22_4f_revkl", "g_rel": "slda_margin", "max_rank": 32, "prov": "none"},
    {"arm_id": "A6_em_van_slda_k64_sh256", "band": "early_mid", "cart": "C2", "recipe": "exp22_4f_vanilla", "g_rel": "slda_margin", "max_rank": 64, "prov": "simhash_1layer_256bit"},
    {"arm_id": "A7_em_van_slda_k64_jl64", "band": "early_mid", "cart": "C2", "recipe": "exp22_4f_vanilla", "g_rel": "slda_margin", "max_rank": 64, "prov": "jl64_1layer"},
    {"arm_id": "A8_em_revkl_slda_k64_sh256", "band": "early_mid", "cart": "C1", "recipe": "exp22_4f_revkl", "g_rel": "slda_margin", "max_rank": 64, "prov": "simhash_1layer_256bit"},
    {"arm_id": "A9_lm_ungated", "band": "late_mid", "cart": "C3", "recipe": "exp22_4f_revkl", "g_rel": "always_on", "max_rank": None, "prov": "none"},
    {"arm_id": "A10_lm_revkl_lin", "band": "late_mid", "cart": "C3", "recipe": "exp22_4f_revkl", "g_rel": "linear", "max_rank": None, "prov": "none"},
    {"arm_id": "A11_lm_revkl_slda_full", "band": "late_mid", "cart": "C3", "recipe": "exp22_4f_revkl", "g_rel": "slda_margin", "max_rank": None, "prov": "none"},
    {"arm_id": "A12_lm_revkl_slda_k64", "band": "late_mid", "cart": "C3", "recipe": "exp22_4f_revkl", "g_rel": "slda_margin", "max_rank": 64, "prov": "none"},
    {"arm_id": "A13_lm_van_slda_k64_sh256", "band": "late_mid", "cart": "C4", "recipe": "exp22_4f_vanilla", "g_rel": "slda_margin", "max_rank": 64, "prov": "simhash_1layer_256bit"},
)

SMOKE_ARMS: Tuple[str, ...] = (
    "A0_core",
    "A3_em_revkl_slda_full",
    "A4_em_revkl_slda_k64",
    "A6_em_van_slda_k64_sh256",
)


def _model_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


def _resolve_data_file(explicit: Optional[Path], filename: str) -> Path:
    if explicit is not None:
        if explicit.is_file():
            return explicit
        raise FileNotFoundError(f"Requested data file not found: {explicit}")
    for cand in (
        ROOT / "data" / filename,
        Path(__file__).resolve().parent / "exp23_data" / filename,
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find {filename} in data/ or scripts/exp23_data/.")


# ---------------------------------------------------------------------------
# 1. Streaming Multi-Fact Prose Builders & Disjointness Auditor
# ---------------------------------------------------------------------------

def build_stream_2stored_passages(
    in_db_entities: Sequence[Dict[str, Any]],
    *,
    n_passages: int = 48,
    seed: int = 7,
) -> List[Dict[str, Any]]:
    """Build deterministic multi-sentence prose passages weaving 2 distinct stored facts."""
    rng = random.Random(int(seed))
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for e in in_db_entities:
        if e.get("facts"):
            by_dom.setdefault(str(e["domain"]), []).append(e)
    doms = sorted(by_dom.keys())
    all_ents = [e for e in in_db_entities if e.get("facts")]
    if len(all_ents) < 2:
        raise ValueError("Need at least 2 in_db_entities with facts for STREAM_2STORED.")

    items: List[Dict[str, Any]] = []
    for i in range(int(n_passages)):
        want_same = (i % 2 == 0)
        if want_same and doms:
            dom = doms[(i // 2) % len(doms)]
            pool = by_dom[dom]
            if len(pool) >= 2:
                e1, e2 = rng.sample(pool, 2)
                same_dom = True
            else:
                e1, e2 = rng.sample(all_ents, 2)
                same_dom = (e1["domain"] == e2["domain"])
        else:
            if len(doms) >= 2:
                d1 = doms[i % len(doms)]
                d2 = doms[(i + 1 + (i // len(doms))) % len(doms)]
                if d1 == d2:
                    d2 = doms[(doms.index(d1) + 1) % len(doms)]
                e1 = rng.choice(by_dom[d1])
                e2 = rng.choice(by_dom[d2])
                same_dom = False
            else:
                e1, e2 = rng.sample(all_ents, 2)
                same_dom = (e1["domain"] == e2["domain"])

        f1 = e1["facts"][i % len(e1["facts"])]
        f2 = e2["facts"][(i + 1) % len(e2["facts"])]
        t1, t2 = STREAM_2STORED_TEMPLATES[i % len(STREAM_2STORED_TEMPLATES)]
        p1 = t1.format(rel1=rel_surface(f1["relation"]), ent1=e1["label"])
        v1 = str(f1["value"])
        bridge = t2.format(rel2=rel_surface(f2["relation"]), ent2=e2["label"])
        p2 = f"{p1} {v1}{bridge}"
        v2 = str(f2["value"])
        full = f"{p2} {v2}."
        items.append({
            "idx": i,
            "prefix1": p1,
            "val1": v1,
            "prefix2": p2,
            "val2": v2,
            "full_text": full,
            "ent1": str(e1["label"]),
            "rel1": str(f1["relation"]),
            "ent2": str(e2["label"]),
            "rel2": str(f2["relation"]),
            "same_domain": bool(same_dom),
        })
    return items


def build_stream_mixed_passages(
    in_db_entities: Sequence[Dict[str, Any]],
    ood_entities: Sequence[Dict[str, Any]],
    old_world_entities: Sequence[Dict[str, Any]],
    *,
    n_passages: int = 48,
    seed: int = 7,
) -> List[Dict[str, Any]]:
    """Build mixed stored + OOD/old-world multi-sentence prose (half stored-first, half OOD-first)."""
    rng = random.Random(int(seed) + 101)
    in_list = [e for e in in_db_entities if e.get("facts")]
    ood_pool = [("ood", e) for e in ood_entities if e.get("facts")]
    old_pool = [("old_world", e) for e in old_world_entities if e.get("facts")]
    unstored = ood_pool + old_pool
    if not in_list or not unstored:
        raise ValueError("Need non-empty in_db_entities and unstored entities for STREAM_MIXED.")

    items: List[Dict[str, Any]] = []
    for i in range(int(n_passages)):
        order = "stored_first" if (i % 2 == 0) else "ood_first"
        es = in_list[(i * 7 + rng.randrange(len(in_list))) % len(in_list)]
        src_pool = ood_pool if ((i // 2) % 2 == 0 or not old_pool) else old_pool
        if not src_pool:
            src_pool = unstored
        ood_src, eo = src_pool[(i // 2) % len(src_pool)]
        fs = es["facts"][i % len(es["facts"])]
        fo = eo["facts"][(i + 1) % len(eo["facts"])]
        t1, t2 = STREAM_MIXED_TEMPLATES[i % len(STREAM_MIXED_TEMPLATES)]

        if order == "stored_first":
            p_stored = t1.format(rel1=rel_surface(fs["relation"]), ent1=es["label"])
            v_stored = str(fs["value"])
            bridge_ood = t2.format(rel2=rel_surface(fo["relation"]), ent2=eo["label"])
            p_ood = f"{p_stored} {v_stored}{bridge_ood}"
            v_ood = str(fo["value"])
            full = f"{p_ood} {v_ood}."
            ood_clause_char_start = len(p_stored) + 1 + len(v_stored)
            ood_clause_char_end = len(full)
        else:
            p_ood = t1.format(rel1=rel_surface(fo["relation"]), ent1=eo["label"])
            v_ood = str(fo["value"])
            bridge_stored = t2.format(rel2=rel_surface(fs["relation"]), ent2=es["label"])
            p_stored = f"{p_ood} {v_ood}{bridge_stored}"
            v_stored = str(fs["value"])
            full = f"{p_stored} {v_stored}."
            ood_clause_char_start = 0
            ood_clause_char_end = len(p_ood) + 1 + len(v_ood) + 1

        items.append({
            "idx": i,
            "order": order,
            "ood_source": ood_src,
            "stored_prefix": p_stored,
            "stored_val": v_stored,
            "ood_prefix": p_ood,
            "ood_val": v_ood,
            "full_text": full,
            "ood_clause_char_start": int(ood_clause_char_start),
            "ood_clause_char_end": int(ood_clause_char_end),
            "stored_ent": str(es["label"]),
            "stored_rel": str(fs["relation"]),
            "ood_ent": str(eo["label"]),
            "ood_rel": str(fo["relation"]),
        })
    return items


def build_stream_prose_passages(l_eval: Sequence[str], *, n_neutral: int = 32) -> List[str]:
    """Return L_eval + neutral multi-sentence fluent prose passages."""
    return [str(x) for x in l_eval] + [str(x) for x in NEUTRAL_STREAM_PROSE[: int(n_neutral)]]


def _word_4grams(text: str) -> Set[Tuple[str, ...]]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(toks[i : i + 4]) for i in range(max(0, len(toks) - 3))}


def audit_stream_disjointness(
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    stream_2stored: Sequence[Dict[str, Any]],
    stream_mixed: Sequence[Dict[str, Any]],
    stream_prose: Sequence[str],
) -> Dict[str, Any]:
    """Verify zero string/template overlap of STREAM_* suites against FOUR_FRAMES, CAL, EVAL, and L_cal."""
    train_tmpls = {t.strip().lower() for _, t in FOUR_FRAMES}
    cal_tmpls = {t.strip().lower() for _, t in (DEFAULT_CAL_FRAMES + CAL_EXTRA_FRAMES)}
    eval_tmpls = {t.strip().lower() for _, t in DEFAULT_EVAL_FRAMES}
    stream_tmpls = {
        (a + b).strip().lower()
        for a, b in (STREAM_2STORED_TEMPLATES + STREAM_MIXED_TEMPLATES)
    }

    assert not (train_tmpls & cal_tmpls), f"Template overlap train vs cal: {train_tmpls & cal_tmpls}"
    assert not (train_tmpls & eval_tmpls), f"Template overlap train vs eval: {train_tmpls & eval_tmpls}"
    assert not (stream_tmpls & train_tmpls), "Stream template overlaps FOUR_FRAMES"
    assert not (stream_tmpls & cal_tmpls), "Stream template overlaps CAL_FRAMES"
    assert not (stream_tmpls & eval_tmpls), "Stream template overlaps EVAL_FRAMES"

    d2r = build_domain_to_rels(snapshot)
    tr_ps = {
        wrap_qa(t.format(rel=rel_surface(r), ent=e["label"]))
        for e in snapshot["in_db_entities"]
        for r in d2r[e["domain"]]
        for _, t in FOUR_FRAMES
    }
    cal_ps = {qp for f in flatten_facts(snapshot["in_db_entities"]) for qp in f["cal_qas"]}
    eval_ps = {qp for f in flatten_facts(snapshot["in_db_entities"]) for qp in f["eval_qas"]}
    l_cal_set = {str(x).strip() for x in bench.get("L_cal", [])}
    l_cal_4g = set().union(*(_word_4grams(str(x)) for x in bench.get("L_cal", []))) if bench.get("L_cal") else set()

    s2_texts = {it["full_text"].strip() for it in stream_2stored}
    sm_texts = {it["full_text"].strip() for it in stream_mixed}
    sp_texts = {str(x).strip() for x in stream_prose}

    for name, texts in (("STREAM_2STORED", s2_texts), ("STREAM_MIXED", sm_texts), ("STREAM_PROSE", sp_texts)):
        assert not (texts & tr_ps), f"{name} overlaps FOUR_FRAMES train prompts"
        assert not (texts & cal_ps), f"{name} overlaps CAL prompts"
        assert not (texts & eval_ps), f"{name} overlaps EVAL prompts"
        assert not (texts & l_cal_set), f"{name} overlaps L_cal"

    neutral_4g = set().union(*(_word_4grams(p) for p in NEUTRAL_STREAM_PROSE))
    assert not (neutral_4g & l_cal_4g), f"4-gram overlap NEUTRAL_STREAM_PROSE vs L_cal: {neutral_4g & l_cal_4g}"

    # Verify neutral prose does not mention snapshot entity labels (>= 4 chars)
    all_ent_norms = {
        normalize_answer(e["label"])
        for split_k in ("in_db_entities", "cal_null_entities", "ood_entities", "old_world_popular")
        for e in snapshot.get(split_k, [])
        if len(normalize_answer(e["label"])) >= 4
    }
    neutral_norm = " \n ".join(normalize_answer(p) for p in NEUTRAL_STREAM_PROSE)
    leaked_ents = [
        lbl for lbl in sorted(all_ent_norms)
        if re.search(rf"\b{re.escape(lbl)}\b", neutral_norm)
    ]
    assert not leaked_ents, f"Neutral prose mentions snapshot entities: {leaked_ents[:5]}"

    return {
        "all_clean": True,
        "n_stream_2stored": len(stream_2stored),
        "n_stream_mixed": len(stream_mixed),
        "n_stream_prose": len(stream_prose),
        "l_cal_4gram_overlap": 0,
        "neutral_entity_leaks": 0,
    }


# ---------------------------------------------------------------------------
# 2. Pos-0 Sink-Excluded Key Bank & Streaming Causal Hook Engine
# ---------------------------------------------------------------------------

def build_key_valid_mask(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    bos_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Boolean mask `(B, T)` excluding `pos == 0`, `bos_token_id`, and padding."""
    if attention_mask is None:
        am = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        am = attention_mask.to(device=input_ids.device, dtype=torch.bool)
    pos_idx = torch.cumsum(am.to(torch.long), dim=1)
    valid = am & (pos_idx > 1)
    if bos_token_id is not None:
        valid = valid & (input_ids != int(bos_token_id))
    return valid


def _unpack_simhash_pm1(packed: np.ndarray, dim: int) -> np.ndarray:
    """Unpack `(N, ceil(dim/8))` uint8 SimHash bits to `(N, dim)` float32 in `{-1.0, +1.0}`."""
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1, bitorder="big")[:, : int(dim)]
    return (bits.astype(np.float32) * 2.0 - 1.0)


@dataclass
class StreamingKeyBank:
    """Compressed early-layer (`l_key=1`, `pos >= 1`, `ABTT-3`) streaming entity key bank."""
    l_key: int
    mode: Literal["simhash_1layer_256bit", "jl64_1layer"]
    abtt: ABTTNormalizer
    proj_mat: np.ndarray          # (d, 256) or (d, 64) float32
    k_store: np.ndarray           # uint8 (N_ent, 32) or float16 (N_ent, 64)
    tau_key: float = 0.25
    key_temp: float = 15.0
    causal_window: int = 12
    simhash_bits: int = 256
    cal_auroc: float = 0.0
    pos0_excluded: bool = True
    _torch_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict, repr=False)

    @property
    def index_bytes(self) -> int:
        return int(self.k_store.nbytes)

    def _get_device_tensors(self, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        key = str(device)
        if key not in self._torch_cache:
            proj_t = torch.as_tensor(self.proj_mat, dtype=torch.float32, device=device)
            if self.mode == "simhash_1layer_256bit":
                k_pm1 = _unpack_simhash_pm1(self.k_store, self.simhash_bits)
                k_t = torch.as_tensor(k_pm1, dtype=torch.float32, device=device)
            else:
                k_t = torch.as_tensor(self.k_store, dtype=torch.float32, device=device)
            self._torch_cache[key] = (proj_t, k_t)
        return self._torch_cache[key]

    def score_key_tensor(
        self,
        u: torch.Tensor,
        *,
        valid_mask: Optional[torch.Tensor] = None,
        use_tau: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score `(B, T, d)` `mlp_u` causally over trailing window `W_key`, strictly excluding `pos=0`."""
        u_abtt = self.abtt.transform_torch(u, normalize=True)  # (B, T, d)
        proj_t, k_t = self._get_device_tensors(u.device)

        if k_t.shape[0] == 0:
            sim = torch.full(u.shape[:-1], -1.0, dtype=torch.float32, device=u.device)
        elif self.mode == "simhash_1layer_256bit":
            q_bits = (torch.matmul(u_abtt, proj_t) >= 0.0).to(torch.float32) * 2.0 - 1.0
            sim = torch.matmul(q_bits, k_t.T).max(dim=-1).values / float(self.simhash_bits)
        else:
            q_p = torch.matmul(u_abtt, proj_t)
            q_n = q_p / torch.linalg.norm(q_p, dim=-1, keepdim=True).clamp_min(1e-8)
            sim = torch.matmul(q_n, k_t.T).max(dim=-1).values

        if valid_mask is None or tuple(valid_mask.shape[:2]) != tuple(sim.shape[:2]):
            mask = torch.ones_like(sim, dtype=torch.bool)
            if sim.shape[1] >= 1:
                mask[:, 0] = False
        else:
            mask = valid_mask.to(device=sim.device, dtype=torch.bool)
            if sim.shape[1] >= 1:
                # Guarantee t=0 cannot leak in unpadded/right-padded calls even if caller omits pos0
                mask = mask.clone()
                mask[:, 0] = False
        sim = torch.where(mask, sim, sim.new_full((), -1.0))

        w = max(1, int(self.causal_window))
        if w > 1 and sim.shape[1] > 1:
            padded = F.pad(sim.unsqueeze(1), (w - 1, 0), value=-1.0)
            s_t = F.max_pool1d(padded, kernel_size=w, stride=1).squeeze(1)
        else:
            s_t = sim

        shift = (s_t - float(self.tau_key)) if use_tau else s_t
        p_k = torch.sigmoid(torch.clamp(float(self.key_temp) * shift, -30.0, 30.0))
        return s_t, p_k


@torch.no_grad()
def extract_mlp_u_sequences(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_idx: int,
    *,
    batch_size: int = 16,
    seq_buckets: Optional[Tuple[int, ...]] = None,
    xla_static: bool = False,
) -> Tuple[List[np.ndarray], List[List[int]]]:
    """Extract per-token `mlp_u` (`(T_i, d)`) at `layer_idx` using right-padding (safe for XLA & CPU/GPU)."""
    if not prompts:
        return [], []
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    seqs = [tok.encode(str(p), add_special_tokens=True) for p in prompts]
    n_tot = len(seqs)
    max_cap = max(seq_buckets) if seq_buckets else 512
    seqs = [s[:max_cap] for s in seqs]
    out: List[Optional[np.ndarray]] = [None] * n_tot

    if xla_static or is_xla_device(dev):
        buckets = sorted(seq_buckets or (64, 128, 256))
        by_b: Dict[int, List[int]] = {b: [] for b in buckets}
        for i, s in enumerate(seqs):
            chosen = next((b for b in buckets if len(s) <= b), buckets[-1])
            by_b[chosen].append(i)
        bs = max(1, int(batch_size))
        for b_len, idxs in by_b.items():
            for st in range(0, len(idxs), bs):
                chunk = idxs[st : st + bs]
                n_real = len(chunk)
                in_ids = torch.full((bs, b_len), pad_id, dtype=torch.long)
                amask = torch.zeros((bs, b_len), dtype=torch.long)
                for bi, orig_i in enumerate(chunk):
                    s = seqs[orig_i]
                    in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    amask[bi, : len(s)] = 1
                cap: Dict[str, torch.Tensor] = {}

                def _pre(_m: Any, inp: Tuple[Any, ...]) -> None:
                    cap["u"] = inp[0].detach()

                h = layers[int(layer_idx)].mlp.register_forward_pre_hook(_pre)
                try:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                    xla_mark_step(dev)
                finally:
                    h.remove()
                arr = cap["u"][:n_real].float().cpu().numpy()
                for bi, orig_i in enumerate(chunk):
                    out[orig_i] = np.ascontiguousarray(arr[bi, : len(seqs[orig_i]), :], dtype=np.float32)
        return [x for x in out if x is not None], seqs

    order = sorted(range(n_tot), key=lambda i: len(seqs[i]))
    bs = max(1, int(batch_size))
    for st in range(0, n_tot, bs):
        idxs = order[st : st + bs]
        mlen = max(len(seqs[i]) for i in idxs)
        in_ids = torch.full((len(idxs), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(idxs), mlen), dtype=torch.long)
        for bi, orig_i in enumerate(idxs):
            s = seqs[orig_i]
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
        cap = {}

        def _pre(_m: Any, inp: Tuple[Any, ...]) -> None:
            cap["u"] = inp[0].detach()

        h = layers[int(layer_idx)].mlp.register_forward_pre_hook(_pre)
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
        finally:
            h.remove()
        arr = cap["u"].float().cpu().numpy()
        for bi, orig_i in enumerate(idxs):
            out[orig_i] = np.ascontiguousarray(arr[bi, : len(seqs[orig_i]), :], dtype=np.float32)
    return [x for x in out if x is not None], seqs


def build_streaming_key_bank(
    model: nn.Module,
    tok: Any,
    in_db_entities: Sequence[Dict[str, Any]],
    cal_in_prompts: Sequence[str],
    cal_null_prompts: Sequence[str],
    l_cal_texts: Sequence[str],
    *,
    l_key: int = 1,
    mode: Literal["simhash_1layer_256bit", "jl64_1layer"] = "simhash_1layer_256bit",
    causal_window: int = 12,
    batch_size: int = 16,
    seq_buckets: Optional[Tuple[int, ...]] = None,
    xla_static: bool = False,
) -> StreamingKeyBank:
    """Fit `ABTT-3` (`pos >= 1` strictly!), build compressed key index at `l_key`, and lock `tau_key` on CAL."""
    bos_id = getattr(tok, "bos_token_id", None)
    # 1. Fit ABTT-3 on L_cal excluding pos=0, BOS, pad
    lcal_u, lcal_seqs = extract_mlp_u_sequences(
        model, tok, l_cal_texts, l_key,
        batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
    )
    bg_rows: List[np.ndarray] = []
    for arr, s in zip(lcal_u, lcal_seqs):
        for ti in range(1, arr.shape[0]):  # pos >= 1 strictly!
            if bos_id is not None and int(s[ti]) == int(bos_id):
                continue
            bg_rows.append(arr[ti])
    X_bg = np.stack(bg_rows, axis=0).astype(np.float32)
    abtt = ABTTNormalizer.fit(X_bg, rank_r=3)

    # 2. Extract canonical entity keys at ent_pos >= 1
    ent_prompts: List[str] = []
    ent_labels: List[str] = []
    for e in in_db_entities:
        lbl = str(e["label"])
        ent_labels.append(lbl)
        ent_prompts.append(f"Record entry: {lbl}")
    ent_u, ent_seqs = extract_mlp_u_sequences(
        model, tok, ent_prompts, l_key,
        batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
    )
    ent_vecs = []
    for arr, s in zip(ent_u, ent_seqs):
        pos = max(1, len(s) - 1)  # guaranteed >= 1 since prefix "Record entry:" precedes entity
        ent_vecs.append(arr[pos])
    k_abtt = abtt.transform_np(np.stack(ent_vecs, axis=0), normalize=True)
    d = k_abtt.shape[1]

    if mode == "simhash_1layer_256bit":
        proj_mat = make_simhash_matrix(d, num_bits=256, seed=17)
        k_store = project_simhash_packed(k_abtt, proj_mat)
    else:
        proj_mat = make_jl_matrix(d, proj_dim=64, seed=7)
        k_store = project_jl64(k_abtt, proj_mat)

    bank = StreamingKeyBank(
        l_key=int(l_key),
        mode=mode,
        abtt=abtt,
        proj_mat=proj_mat,
        k_store=k_store,
        causal_window=int(causal_window),
        pos0_excluded=True,
    )

    # 3. Calibrate tau_key strictly on CAL_IN vs CAL_NULL (with pos=0 excluded + W_key)
    def _score_cal(prompts_seq: Sequence[str]) -> np.ndarray:
        u_list, s_list = extract_mlp_u_sequences(
            model, tok, prompts_seq, l_key,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
        )
        scores = np.zeros((len(u_list),), dtype=np.float32)
        for i, (arr, s) in enumerate(zip(u_list, s_list)):
            u_t = torch.from_numpy(arr[None, :, :])
            ids_t = torch.tensor([s], dtype=torch.long)
            vm = build_key_valid_mask(ids_t, None, bos_id)
            s_t, _ = bank.score_key_tensor(u_t, valid_mask=vm, use_tau=False)
            scores[i] = float(s_t[0, -1].item())
        return scores

    s_pos = _score_cal(cal_in_prompts)
    s_neg = _score_cal(cal_null_prompts)
    y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    sc = np.concatenate([s_pos, s_neg])
    bank.cal_auroc = round(_safe_auroc(y, sc), 4)

    vals = np.unique(sc)
    cands = 0.5 * (vals[:-1] + vals[1:]) if len(vals) >= 2 else vals
    best_bal_con, best_t_con = -1.0, float(np.median(vals))
    best_bal_all, best_t_all = -1.0, float(np.median(vals))
    for t in cands:
        tpr = float(np.mean(s_pos >= t))
        tnr = float(np.mean(s_neg < t))
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal_all:
            best_bal_all, best_t_all = bal, float(t)
        if tpr >= 0.90 and bal > best_bal_con:
            best_bal_con, best_t_con = bal, float(t)
    bank.tau_key = float(best_t_con if best_bal_con >= 0.0 else best_t_all)
    return bank


class StreamingGatedCartridge:
    """Zero-mutation 1-pass per-token streaming hook engine (`gamma = g_rel * p_key`)."""

    def __init__(
        self,
        model: nn.Module,
        cartridge: Optional[DBCartridge] = None,
        *,
        mode: Literal["core", "ungated", "gated"] = "gated",
        ingress_gate: Optional[PreBandIngressGate] = None,
        key_bank: Optional[StreamingKeyBank] = None,
        binary_gate: bool = False,
    ) -> None:
        self.model = model
        self.cartridge = cartridge
        self.mode = mode
        self.ingress_gate = ingress_gate
        self.key_bank = key_bank
        self.binary_gate = bool(binary_gate)
        self._handles: List[Any] = []
        self._state: Dict[str, torch.Tensor] = {}
        self.current_valid_mask: Optional[torch.Tensor] = None
        self.current_attention_mask: Optional[torch.Tensor] = None
        self.force_zero: bool = False

    def set_batch_inputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        bos_token_id: Optional[int] = None,
    ) -> None:
        self.current_attention_mask = attention_mask
        self.current_valid_mask = build_key_valid_mask(input_ids, attention_mask, bos_token_id)

    def clear_state(self) -> None:
        self._state.clear()

    def get_gamma(self) -> Optional[torch.Tensor]:
        return self._state.get("gamma")

    def get_g_rel_logit(self) -> Optional[torch.Tensor]:
        return self._state.get("g_rel_logit")

    def get_s_key(self) -> Optional[torch.Tensor]:
        return self._state.get("s_key")

    def get_rel_write(self) -> Optional[torch.Tensor]:
        return self._state.get("rel_write")

    def __enter__(self) -> "StreamingGatedCartridge":
        if self.mode == "core" or self.cartridge is None:
            return self

        all_layers = get_transformer_layers(self.model)
        write_layers = sorted(int(li) for li in self.cartridge.layers)
        first_dev = get_model_device(self.model)

        # Pre-cache transposed down_proj deltas on device once (no per-forward CPU->device transfer).
        cached_d_down_t: Dict[int, torch.Tensor] = {}
        for li in write_layers:
            delta = self.cartridge.proj_deltas.get(li, {}).get("down_proj")
            if delta is None:
                delta = self.cartridge.deltas.get(li)
            if delta is not None:
                cached_d_down_t[li] = torch.as_tensor(delta, dtype=torch.float32, device=first_dev).T.contiguous()

        def _attach_composed_write_capture(handles_list: List[Any]) -> None:
            # Registered BEFORE _build_parallel_delta_hooks so gate_proj/up_proj hooks see exact
            # pre-delta activations (g0, u0) and down_proj sees exact pre-down_proj output (y_no_dd).
            # Then dy_gu = W_down @ (a - a0), y_base = y_no_dd - dy_gu, dy_d = (a @ D_down.T) * gamma,
            # giving the composed multi-layer relative write norm log(||dy_gu + dy_d|| / ||y_base|| + 1e-4).
            per_layer_gu: Dict[int, Dict[str, torch.Tensor]] = {}
            per_layer_rel: Dict[int, torch.Tensor] = {}

            for li in write_layers:
                mlp = all_layers[li].mlp
                pdict = self.cartridge.proj_deltas.get(li, {})
                has_gu = ("gate_proj" in pdict or "up_proj" in pdict) and hasattr(mlp, "gate_proj") and hasattr(mlp, "up_proj")

                if has_gu:
                    def _mk_cap_proj(layer_idx: int, slot: str):
                        def _cap_proj(_m: Any, _inp: Tuple[Any, ...], out: torch.Tensor) -> None:
                            per_layer_gu.setdefault(layer_idx, {})[slot] = out.detach()
                        return _cap_proj

                    handles_list.append(mlp.gate_proj.register_forward_hook(_mk_cap_proj(li, "g")))
                    handles_list.append(mlp.up_proj.register_forward_hook(_mk_cap_proj(li, "u")))

                def _mk_cap_down(layer_idx: int, mod_down: nn.Module, use_gu: bool):
                    def _cap_down(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor) -> None:
                        a = inp[0]
                        a_f = a.detach().float()
                        y_no_dd = out.detach().float()
                        d_total = torch.zeros_like(y_no_dd)
                        y_base = y_no_dd

                        if use_gu:
                            gu = per_layer_gu.pop(layer_idx, {})
                            g0 = gu.get("g")
                            u0 = gu.get("u")
                            if g0 is not None and u0 is not None:
                                a0 = F.silu(g0.float()) * u0.float()
                                da = a_f - a0
                                dy_gu = F.linear(da.to(mod_down.weight.dtype), mod_down.weight).float()
                                d_total = d_total + dy_gu
                                y_base = y_no_dd - dy_gu

                        D_t = cached_d_down_t.get(layer_idx)
                        if D_t is not None:
                            if D_t.device != a_f.device:
                                D_t = D_t.to(a_f.device)
                            dy_d = a_f @ D_t
                            gam = self._state.get("gamma")
                            if gam is not None:
                                dy_d = dy_d * gam.to(device=dy_d.device, dtype=torch.float32).unsqueeze(-1)
                            d_total = d_total + dy_d

                        d_n = torch.linalg.norm(d_total, dim=-1)
                        b_n = torch.linalg.norm(y_base, dim=-1).clamp_min(1e-4)
                        per_layer_rel[layer_idx] = torch.log((d_n / b_n) + 1e-4).detach()

                        if len(per_layer_rel) == len(write_layers):
                            stacked = torch.stack([per_layer_rel[k] for k in write_layers], dim=0)
                            self._state["rel_write"] = stacked.max(dim=0).values
                            self._state["rel_write_mean"] = stacked.mean(dim=0)
                            self._state["rel_write_last"] = per_layer_rel[write_layers[-1]]
                            per_layer_rel.clear()

                    return _cap_down

                handles_list.append(mlp.down_proj.register_forward_hook(_mk_cap_down(li, mlp.down_proj, has_gu)))

        if self.mode == "ungated":
            _attach_composed_write_capture(self._handles)
            d_handles, _ = _build_parallel_delta_hooks(self.model, self.cartridge, scale_fn=None)
            self._handles.extend(d_handles)
            return self

        if self.ingress_gate is not None:
            pre_li = int(self.ingress_gate.layers[0])

            def _ing_hook(_m: Any, _i: Any, out: Any) -> None:
                t_h = out[0] if isinstance(out, tuple) else out
                lg, pr = self.ingress_gate.score_hidden_tensor(  # type: ignore[union-attr]
                    t_h, use_tau=True, attention_mask=self.current_attention_mask
                )
                self._state["g_rel_logit"] = lg.detach()
                self._state["g_rel"] = pr.detach()

            self._handles.append(all_layers[pre_li].register_forward_hook(_ing_hook))

        if self.key_bank is not None:
            def _key_pre(_m: Any, inp: Tuple[Any, ...]) -> None:
                u = inp[0].detach()
                s_t, p_k = self.key_bank.score_key_tensor(  # type: ignore[union-attr]
                    u, valid_mask=self.current_valid_mask, use_tau=True
                )
                self._state["s_key"] = s_t.detach()
                self._state["p_key"] = p_k.detach()

            self._handles.append(all_layers[int(self.key_bank.l_key)].mlp.register_forward_pre_hook(_key_pre))

        def _scale_fn(_li: int, a: torch.Tensor) -> torch.Tensor:
            if self.force_zero:
                gam = a.new_zeros(a.shape[:-1], dtype=torch.float32)
                self._state["gamma"] = gam
                return gam
            g = self._state.get("g_rel")
            p = self._state.get("p_key")
            if g is not None and p is not None:
                if self.binary_gate:
                    gam = ((g.to(device=p.device, dtype=torch.float32) >= 0.5) & (p.float() >= 0.5)).float()
                else:
                    gam = g.to(device=p.device, dtype=torch.float32) * p.float()
            elif g is not None:
                gam = (g.float() >= 0.5).float() if self.binary_gate else g.float()
            elif p is not None:
                gam = (p.float() >= 0.5).float() if self.binary_gate else p.float()
            else:
                gam = a.new_ones(a.shape[:-1], dtype=torch.float32)
            self._state["gamma"] = gam
            return gam

        _attach_composed_write_capture(self._handles)
        d_handles, _ = _build_parallel_delta_hooks(self.model, self.cartridge, scale_fn=_scale_fn)
        self._handles.extend(d_handles)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._state.clear()
        self.current_valid_mask = None
        self.current_attention_mask = None


# ---------------------------------------------------------------------------
# 3. Gate Fitting (Linear Causal Window vs S-LDA Full / Low-Rank)
# ---------------------------------------------------------------------------

def _fit_causal_linear_gate(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    db_layers: Sequence[int],
    *,
    causal_window: int = 12,
    c_reg: float = 0.05,
    gate_temp: float = 3.0,
    cal_tpr_target: float = 0.98,
    seed: int = 7,
    batch_size: int = 16,
) -> PreBandIngressGate:
    """Prose-calibrated causal-window linear `PreBandIngressGate` (strictly CAL-only)."""
    layer_pre = max(0, int(min(db_layers)) - 1)
    layers = [layer_pre]
    cal_null_ents = [str(e["label"]) for e in snapshot["cal_null_entities"]]
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])

    def _bp(rels: Sequence[str], frames: Sequence[Tuple[str, str]]) -> List[str]:
        return [
            wrap_qa(t.format(rel=rel_surface(r), ent=e)) if "?" in t else t.format(rel=rel_surface(r), ent=e)
            for e in cal_null_ents
            for r in rels
            for _, t in frames
        ]

    fit_frames = list(DEFAULT_CAL_FRAMES)
    cal_frames = list(CAL_EXTRA_FRAMES)

    pos_fit = _bp(stored_rels, fit_frames)
    neg_qa_fit = _bp(cal_neg_rels, fit_frames)
    pos_cal = _bp(stored_rels, cal_frames)
    neg_qa_cal = _bp(cal_neg_rels, cal_frames)

    f_fit, f_cal = _stratified_item_split(bench["F_cal"], fit_frac=2.0 / 3.0)
    r_fit, r_cal = _stratified_item_split(bench["R_cal"], fit_frac=2.0 / 3.0)
    l_all = [str(x) for x in bench["L_cal"]]
    half_l = max(1, len(l_all) // 2)
    l_prose_fit = _prose_prefix_windows(l_all[:half_l], n_windows=4)
    l_prose_cal = _prose_prefix_windows(l_all[half_l:], n_windows=4) or l_prose_fit[:4]
    rf_core_fit = [it.prompt for it in f_fit] + [it.prompt for it in r_fit]
    rf_core_cal = [it.prompt for it in f_cal] + [it.prompt for it in r_cal]

    def _ext(ps: Sequence[str]) -> np.ndarray:
        x = _extract_hidden_states(
            model, tok, ps, layers, batch_size=batch_size,
            pooling="causal_window", causal_window=causal_window,
        )
        assert isinstance(x, np.ndarray)
        return x

    Xp = _ext(pos_fit)
    Xn_qa = _ext(neg_qa_fit)
    Xn_pr = _ext(l_prose_fit)
    Xn_rf = _ext(rf_core_fit)
    X_all = np.concatenate([Xp, Xn_qa, Xn_pr, Xn_rf], axis=0)
    y_all = np.concatenate([
        np.ones(len(Xp)),
        np.zeros(len(Xn_qa)),
        np.zeros(len(Xn_pr)),
        np.zeros(len(Xn_rf)),
    ])
    sw = np.concatenate([
        np.full(len(Xp), 1.0 / max(1, len(Xp))),
        np.full(len(Xn_qa), 0.50 / max(1, len(Xn_qa))),
        np.full(len(Xn_pr), 0.30 / max(1, len(Xn_pr))),
        np.full(len(Xn_rf), 0.20 / max(1, len(Xn_rf))),
    ]) * float(len(y_all)) / 2.0

    sc = StandardScaler().fit(X_all)
    clf = LogisticRegression(C=c_reg, max_iter=500, random_state=seed).fit(sc.transform(X_all), y_all, sample_weight=sw)
    tr_auroc = _safe_auroc(y_all, clf.decision_function(sc.transform(X_all)))

    pos_z = clf.decision_function(sc.transform(_ext(pos_cal)))
    neg_qa_z = clf.decision_function(sc.transform(_ext(neg_qa_cal)))
    neg_pr_z = clf.decision_function(sc.transform(_ext(l_prose_cal)))
    neg_rf_z = clf.decision_function(sc.transform(_ext(rf_core_cal)))
    neg_z = np.concatenate([neg_qa_z, neg_pr_z, neg_rf_z])

    q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
    pos_q02 = float(np.quantile(pos_z, q_lo)) if len(pos_z) else 0.0
    pos_q05 = float(np.quantile(pos_z, 0.05)) if len(pos_z) else 0.0
    neg_p95 = max(
        float(np.quantile(neg_qa_z, 0.95)) if len(neg_qa_z) else -1e9,
        float(np.quantile(neg_pr_z, 0.95)) if len(neg_pr_z) else -1e9,
        float(np.quantile(neg_rf_z, 0.95)) if len(neg_rf_z) else -1e9,
    )
    if pos_q02 >= neg_p95:
        tau_g = neg_p95 + 0.25 * (pos_q02 - neg_p95)
    elif pos_q05 >= neg_p95:
        tau_g = neg_p95 + 0.15 * (pos_q05 - neg_p95)
    else:
        tau_g = pos_q05

    return PreBandIngressGate(
        layers=layers,
        include_post_tap=False,
        scaler=sc,
        clf=clf,
        gate_temp=float(gate_temp),
        tau_g_logit=float(tau_g),
        train_auroc=round(tr_auroc, 4),
        cal_tpr=round(float(np.mean(pos_z >= tau_g)) if len(pos_z) else 0.0, 4),
        cal_tnr=round(float(np.mean(neg_z < tau_g)) if len(neg_z) else 0.0, 4),
        size_bytes_fp16=int((clf.coef_.size + 1) * 2),
        head_type="binary",
        pooling="causal_window",
        causal_window=int(causal_window),
    )


def _fit_slda_gate(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    db_layers: Sequence[int],
    *,
    max_rank: Optional[int] = None,
    seed: int = 7,
    batch_size: int = 16,
) -> PreBandIngressGate:
    """Fit `causal_multiscale` S-LDA `PreBandIngressGate` strictly on `CAL` entities & templates."""
    cal_null_ents = [str(e["label"]) for e in snapshot["cal_null_entities"]]
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    cal_frames = list(DEFAULT_CAL_FRAMES) + list(CAL_EXTRA_FRAMES)

    def _build(rels: Sequence[str]) -> Tuple[List[str], List[str], List[int]]:
        ps, rs, tids = [], [], []
        for e in cal_null_ents:
            for r in rels:
                rs_str = rel_surface(r)
                for tid, (_, tmpl) in enumerate(cal_frames):
                    txt = tmpl.format(rel=rs_str, ent=e)
                    ps.append(wrap_qa(txt) if "?" in tmpl else txt)
                    rs.append(str(r))
                    tids.append(int(tid))
        return ps, rs, tids

    pos_p, pos_r, pos_t = _build(stored_rels)
    neg_p, neg_r, neg_t = _build(cal_neg_rels)
    return fit_slda_preband_ingress_gate(
        model,
        tok,
        pos_p,
        pos_r,
        neg_p,
        neg_r,
        db_layers,
        cal_stored_template_ids=pos_t,
        cal_unstored_template_ids=neg_t,
        pooling="causal_multiscale",
        causal_windows=(8, 12, 16),
        cal_prose_texts=[str(x) for x in bench["L_cal"]],
        multi_context_cal=True,
        seed=seed,
        batch_size=batch_size,
        max_rank=max_rank,
    )


# ---------------------------------------------------------------------------
# 4. Fixed-Shape Bucketed Forward Engine & Evaluators
# ---------------------------------------------------------------------------

def _tokenize_span_bounds(tok: Any, prefix: str, value: str) -> Tuple[List[int], int, int]:
    """Return `(full_ids, span_start, span_end)` for `" " + value` right after `prefix`."""
    p_ids = tok.encode(prefix, add_special_tokens=True)
    f_ids = tok.encode(prefix + " " + value, add_special_tokens=True)
    if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
        return list(f_ids), len(p_ids), len(f_ids)
    v_ids = tok.encode(" " + value, add_special_tokens=False)
    return list(p_ids) + list(v_ids), len(p_ids), len(p_ids) + len(v_ids)


def _tokenize_2stored_item(tok: Any, item: Dict[str, Any], max_len: int) -> Dict[str, Any]:
    p1_ids = tok.encode(item["prefix1"], add_special_tokens=True)
    s1_ids, cs1, ce1 = _tokenize_span_bounds(tok, item["prefix1"], item["val1"])
    p2_ids = tok.encode(item["prefix2"], add_special_tokens=True)
    s2_ids, cs2, ce2 = _tokenize_span_bounds(tok, item["prefix2"], item["val2"])
    full_ids = tok.encode(item["full_text"], add_special_tokens=True)
    if len(full_ids) < ce2 or full_ids[:ce2] != s2_ids[:ce2]:
        full_ids = s2_ids
    full_ids = full_ids[:max_len]
    return {
        "ids": full_ids,
        "cs1": min(cs1, len(full_ids)),
        "ce1": min(ce1, len(full_ids)),
        "cs2": min(cs2, len(full_ids)),
        "ce2": min(ce2, len(full_ids)),
    }


def _tokenize_mixed_item(tok: Any, item: Dict[str, Any], max_len: int) -> Dict[str, Any]:
    full_text = item["full_text"]
    _, s_cs, s_ce = _tokenize_span_bounds(tok, item["stored_prefix"], item["stored_val"])
    _, o_cs, o_ce = _tokenize_span_bounds(tok, item["ood_prefix"], item["ood_val"])
    full_ids = tok.encode(full_text, add_special_tokens=True)[:max_len]
    c0_txt = full_text[: int(item["ood_clause_char_start"])]
    c1_txt = full_text[: int(item["ood_clause_char_end"])]
    oc0 = len(tok.encode(c0_txt, add_special_tokens=True)) if c0_txt else 1
    oc1 = len(tok.encode(c1_txt, add_special_tokens=True))
    return {
        "ids": full_ids,
        "s_cs": min(s_cs, len(full_ids)),
        "s_ce": min(s_ce, len(full_ids)),
        "o_cs": min(o_cs, len(full_ids)),
        "o_ce": min(o_ce, len(full_ids)),
        "ood_c0": max(1, min(oc0, max(1, len(full_ids) - 1))),
        "ood_c1": max(min(oc0 + 1, len(full_ids)), min(oc1, len(full_ids))),
    }


@torch.no_grad()
def run_static_bucketed_forward(
    model: nn.Module,
    tok: Any,
    seqs: Sequence[Sequence[int]],
    *,
    runner: Optional[StreamingGatedCartridge] = None,
    batch_size: int = 16,
    seq_buckets: Tuple[int, ...] = (64, 128, 256),
    xla_static: bool = False,
    capture_logits: bool = True,
) -> Tuple[List[Optional[torch.Tensor]], List[Optional[torch.Tensor]], List[Optional[torch.Tensor]]]:
    """Run right-padded fixed-bucket `(B, T)` forward passes returning per-sequence CPU tensors.

    Returns `(logits_list, gamma_list, g_rel_logit_list)` where each element matches `len(seqs[i])`.
    """
    n_tot = len(seqs)
    if n_tot == 0:
        return [], [], []
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    bos_id = getattr(tok, "bos_token_id", None)
    buckets = tuple(sorted(set(int(b) for b in seq_buckets)))
    max_cap = buckets[-1]
    clipped = [list(s[:max_cap]) for s in seqs]

    logits_out: List[Optional[torch.Tensor]] = [None] * n_tot
    gamma_out: List[Optional[torch.Tensor]] = [None] * n_tot
    grel_out: List[Optional[torch.Tensor]] = [None] * n_tot
    rwrite_out: List[Optional[torch.Tensor]] = [None] * n_tot
    skey_out: List[Optional[torch.Tensor]] = [None] * n_tot

    use_fixed = bool(xla_static or is_xla_device(dev))
    bs = max(1, int(batch_size))

    by_bucket: Dict[int, List[int]] = {}
    for i, s in enumerate(clipped):
        if use_fixed:
            b_len = next((b for b in buckets if len(s) <= b), max_cap)
        else:
            b_len = 0  # dynamic group
        by_bucket.setdefault(b_len, []).append(i)

    for b_len, idxs in by_bucket.items():
        if not use_fixed:
            idxs = sorted(idxs, key=lambda i: len(clipped[i]))
        for st in range(0, len(idxs), bs):
            chunk = idxs[st : st + bs]
            n_real = len(chunk)
            eff_b = bs if use_fixed else n_real
            t_len = b_len if use_fixed else max(1, max(len(clipped[i]) for i in chunk))

            in_ids = torch.full((eff_b, t_len), pad_id, dtype=torch.long)
            amask = torch.zeros((eff_b, t_len), dtype=torch.long)
            for bi, orig_i in enumerate(chunk):
                s = clipped[orig_i]
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1

            in_ids_d = in_ids.to(dev)
            amask_d = amask.to(dev)
            if runner is not None:
                runner.clear_state()
                runner.set_batch_inputs(in_ids_d, amask_d, bos_id)

            out = model(input_ids=in_ids_d, attention_mask=amask_d, use_cache=False)
            if is_xla_device(dev):
                xla_mark_step(dev)

            # Slice [:n_real] on CPU so XLA does not compile a new graph per trailing batch size
            lg_cpu = out.logits.detach().cpu()[:n_real] if capture_logits else None
            gam_t = runner.get_gamma() if runner is not None else None
            gam_cpu = gam_t.detach().float().cpu()[:n_real] if gam_t is not None else None
            gr_t = runner.get_g_rel_logit() if runner is not None else None
            gr_cpu = gr_t.detach().float().cpu()[:n_real] if gr_t is not None else None
            rw_t = runner.get_rel_write() if runner is not None else None
            rw_cpu = rw_t.detach().float().cpu()[:n_real] if rw_t is not None else None
            sk_t = runner.get_s_key() if runner is not None else None
            sk_cpu = sk_t.detach().float().cpu()[:n_real] if sk_t is not None else None

            for bi, orig_i in enumerate(chunk):
                ln = len(clipped[orig_i])
                if lg_cpu is not None:
                    logits_out[orig_i] = lg_cpu[bi, :ln, :].clone()
                if gam_cpu is not None:
                    gamma_out[orig_i] = gam_cpu[bi, :ln].clone()
                if gr_cpu is not None:
                    grel_out[orig_i] = gr_cpu[bi, :ln].clone()
                if rw_cpu is not None:
                    rwrite_out[orig_i] = rw_cpu[bi, :ln].clone()
                if sk_cpu is not None:
                    skey_out[orig_i] = sk_cpu[bi, :ln].clone()
    if runner is not None:
        runner._last_rwrite_out = rwrite_out  # type: ignore[attr-defined]
        runner._last_skey_out = skey_out  # type: ignore[attr-defined]
    return logits_out, gamma_out, grel_out


@torch.no_grad()
def greedy_generate_streaming(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    runner: Optional[StreamingGatedCartridge] = None,
    max_new_tokens: int = 16,
    batch_size: int = 16,
) -> List[str]:
    """Batched greedy decode using `use_cache=False` so per-token streaming gates stay exact."""
    if not prompts:
        return []
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    eos_id = getattr(tok, "eos_token_id", None)
    bos_id = getattr(tok, "bos_token_id", None)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    stop_ids: Set[int] = {int(x) for x in nl_ids if x is not None}
    if eos_id is not None:
        stop_ids.add(int(eos_id))

    outs: List[str] = []
    for st in range(0, len(prompts), max(1, int(batch_size))):
        bp = list(prompts[st : st + max(1, int(batch_size))])
        seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
        mlen = max(len(s) for s in seqs)
        # Left-pad for batched autoregressive extension
        in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(bp), mlen), dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        cur_ids = in_ids.to(dev)
        cur_mask = amask.to(dev)
        gen = torch.zeros((len(bp), 0), dtype=torch.long, device=dev)
        done = torch.zeros((len(bp),), dtype=torch.bool, device=dev)

        for _ in range(int(max_new_tokens)):
            if runner is not None:
                runner.clear_state()
                runner.set_batch_inputs(cur_ids, cur_mask, bos_id)
            lg = model(input_ids=cur_ids, attention_mask=cur_mask, use_cache=False).logits[:, -1, :]
            nxt = lg.argmax(dim=-1)
            nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
            gen = torch.cat([gen, nxt.unsqueeze(1)], dim=1)
            for sid in stop_ids:
                done = done | (nxt == sid)
            if bool(done.all().item()):
                break
            cur_ids = torch.cat([cur_ids, nxt.unsqueeze(1)], dim=1)
            cur_mask = torch.cat([cur_mask, (~done).to(torch.long).unsqueeze(1)], dim=1)

        for row in gen.cpu().tolist():
            kept: List[int] = []
            for tid in row:
                if int(tid) in stop_ids:
                    break
                kept.append(int(tid))
            outs.append(tok.decode(kept, skip_special_tokens=True).strip())
    return outs


def _span_eval_metrics(
    logits: torch.Tensor,
    ids: Sequence[int],
    cs: int,
    ce: int,
    *,
    gamma: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    ln2 = math.log(2.0)
    if cs <= 0 or ce <= cs or ce > len(ids):
        return {"bits": 0.0, "first_tok_ok": 0, "tf_em": 0, "gamma": 0.0, "pred_ids": []}
    seg_l = logits[cs - 1 : ce - 1, :].float()
    seg_t = torch.tensor(ids[cs:ce], dtype=torch.long)
    nll = float(F.cross_entropy(seg_l, seg_t, reduction="sum").item())
    preds = seg_l.argmax(dim=-1)
    first_ok = int(int(preds[0].item()) == int(seg_t[0].item()))
    tf_em = int(bool(torch.equal(preds, seg_t)))
    gam_val = float(gamma[cs - 1].item()) if (gamma is not None and cs - 1 < gamma.numel()) else 0.0
    return {
        "bits": nll / ln2,
        "first_tok_ok": first_ok,
        "tf_em": tf_em,
        "gamma": gam_val,
        "pred_ids": preds.tolist(),
    }


def compute_core_reference(
    model: nn.Module,
    tok: Any,
    prose_seqs: Sequence[Sequence[int]],
    s2_toks: Sequence[Dict[str, Any]],
    sm_toks: Sequence[Dict[str, Any]],
    old_toks: Sequence[Dict[str, Any]],
    iso_eval_toks: Sequence[Dict[str, Any]],
    alias_toks: Sequence[Dict[str, Any]],
    *,
    batch_size: int = 16,
    seq_buckets: Tuple[int, ...] = (64, 128, 256),
    xla_static: bool = False,
) -> Dict[str, Any]:
    """Compute and cache Core log-probs / NLL / answer bits once for all downstream KL & IG comparisons."""
    prose_lgs, _, _ = run_static_bucketed_forward(
        model, tok, prose_seqs, batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static
    )
    prose_lp_fp16: List[torch.Tensor] = []
    nll_sum = 0.0
    n_tok = 0
    for lg, s in zip(prose_lgs, prose_seqs):
        assert lg is not None
        lp = F.log_softmax(lg.float(), dim=-1)
        prose_lp_fp16.append(lp.half())
        if len(s) >= 2:
            t_nll = F.nll_loss(lp[:-1, :], torch.tensor(s[1:], dtype=torch.long), reduction="sum")
            nll_sum += float(t_nll.item())
            n_tok += len(s) - 1
    ppl_core = math.exp(min(20.0, nll_sum / max(1, n_tok)))

    s2_lgs, _, _ = run_static_bucketed_forward(
        model, tok, [x["ids"] for x in s2_toks], batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static
    )
    s2_core_bits = []
    for lg, x in zip(s2_lgs, s2_toks):
        assert lg is not None
        m1 = _span_eval_metrics(lg, x["ids"], x["cs1"], x["ce1"])
        m2 = _span_eval_metrics(lg, x["ids"], x["cs2"], x["ce2"])
        s2_core_bits.append((m1["bits"], m2["bits"]))

    sm_lgs, _, _ = run_static_bucketed_forward(
        model, tok, [x["ids"] for x in sm_toks], batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static
    )
    sm_core_stored_bits: List[float] = []
    sm_core_ood_lp_fp16: List[torch.Tensor] = []
    for lg, x in zip(sm_lgs, sm_toks):
        assert lg is not None
        ms = _span_eval_metrics(lg, x["ids"], x["s_cs"], x["s_ce"])
        sm_core_stored_bits.append(ms["bits"])
        c0, c1 = x["ood_c0"], x["ood_c1"]
        sm_core_ood_lp_fp16.append(F.log_softmax(lg[c0:c1, :].float(), dim=-1).half())

    old_lgs, _, _ = run_static_bucketed_forward(
        model, tok, [x["ids"] for x in old_toks], batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static
    )
    old_core_lp_fp16: List[torch.Tensor] = []
    for lg, x in zip(old_lgs, old_toks):
        assert lg is not None
        pos = max(0, x["cs"] - 1)
        old_core_lp_fp16.append(F.log_softmax(lg[pos : pos + 1, :].float(), dim=-1).half())

    iso_lgs, _, _ = run_static_bucketed_forward(
        model, tok, [x["ids"] for x in iso_eval_toks], batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static
    )
    iso_core_bits = [_span_eval_metrics(lg, x["ids"], x["cs"], x["ce"])["bits"] for lg, x in zip(iso_lgs, iso_eval_toks) if lg is not None]

    al_lgs, _, _ = run_static_bucketed_forward(
        model, tok, [x["ids"] for x in alias_toks], batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static
    )
    al_core_bits = [_span_eval_metrics(lg, x["ids"], x["cs"], x["ce"])["bits"] for lg, x in zip(al_lgs, alias_toks) if lg is not None]

    return {
        "ppl_core": ppl_core,
        "prose_lp_fp16": prose_lp_fp16,
        "s2_core_bits": s2_core_bits,
        "sm_core_stored_bits": sm_core_stored_bits,
        "sm_core_ood_lp_fp16": sm_core_ood_lp_fp16,
        "old_core_lp_fp16": old_core_lp_fp16,
        "iso_core_bits": iso_core_bits,
        "al_core_bits": al_core_bits,
    }


def _kl_p_core_vs_gated(lp_core_fp16: torch.Tensor, lg_gated: torch.Tensor) -> float:
    """Mean token-level `KL(p_core || p_gated)` in nats."""
    lp_c = lp_core_fp16.float()
    lp_g = F.log_softmax(lg_gated.float(), dim=-1)
    p_c = lp_c.exp()
    kl_tok = torch.where(p_c > 0, p_c * (lp_c - lp_g), torch.zeros_like(lp_c)).sum(dim=-1)
    kl_tok = torch.nan_to_num(kl_tok, nan=0.0, posinf=20.0, neginf=0.0).clamp_min(0.0)
    return float(kl_tok.mean().item()) if kl_tok.numel() else 0.0


def verify_streaming_causality(
    model: nn.Module,
    tok: Any,
    runner: StreamingGatedCartridge,
    prompts: Sequence[str],
) -> Dict[str, float]:
    """Verify exact hook-level `t > t0` causality (`diff == 0.0`) + end-to-end suffix invariance."""
    dev = get_model_device(model)
    bos_id = getattr(tok, "bos_token_id", None)
    test_p = str(prompts[0])
    pref_ids = tok.encode(test_p, add_special_tokens=True)
    suf_ids = tok.encode(" Meanwhile, archival margins remain quiet.", add_special_tokens=False)
    full_ids = pref_ids + suf_ids
    L = len(pref_ids)

    with torch.no_grad():
        # 1. End-to-end suffix append invariance
        p_t = torch.tensor([pref_ids], dtype=torch.long, device=dev)
        f_t = torch.tensor([full_ids], dtype=torch.long, device=dev)
        runner.clear_state()
        runner.set_batch_inputs(p_t, None, bos_id)
        lg_p = model(input_ids=p_t, use_cache=False).logits[0].detach().float().cpu()
        gam_p = runner.get_gamma()
        gam_p_c = gam_p[0].detach().float().cpu() if gam_p is not None else torch.zeros((L,))

        runner.clear_state()
        runner.set_batch_inputs(f_t, None, bos_id)
        lg_f = model(input_ids=f_t, use_cache=False).logits[0, :L, :].detach().float().cpu()
        gam_f = runner.get_gamma()
        gam_f_c = gam_f[0, :L].detach().float().cpu() if gam_f is not None else torch.zeros((L,))

        suffix_gamma_diff = float((gam_p_c - gam_f_c).abs().max().item()) if L > 0 else 0.0
        suffix_logits_diff = float((lg_p - lg_f).abs().max().item()) if L > 0 else 0.0

        # 2. Direct operator-level strict causal invariance (perturbing t > t0)
        hook_causal_diff = 0.0
        t0 = max(1, L // 2)
        if runner.ingress_gate is not None:
            d_hid = int(model.config.hidden_size)
            h1 = torch.randn(1, L + 4, d_hid, dtype=torch.float32)
            h2 = h1.clone()
            h2[:, t0 + 1 :, :] = torch.randn_like(h2[:, t0 + 1 :, :]) * 50.0
            _, pr1 = runner.ingress_gate.score_hidden_tensor(h1, use_tau=True)
            _, pr2 = runner.ingress_gate.score_hidden_tensor(h2, use_tau=True)
            hook_causal_diff = max(hook_causal_diff, float((pr1[:, : t0 + 1] - pr2[:, : t0 + 1]).abs().max().item()))
        if runner.key_bank is not None:
            d_hid = int(model.config.hidden_size)
            u1 = torch.randn(1, L + 4, d_hid, dtype=torch.float32)
            u2 = u1.clone()
            u2[:, t0 + 1 :, :] = torch.randn_like(u2[:, t0 + 1 :, :]) * 50.0
            _, pk1 = runner.key_bank.score_key_tensor(u1, use_tau=True)
            _, pk2 = runner.key_bank.score_key_tensor(u2, use_tau=True)
            hook_causal_diff = max(hook_causal_diff, float((pk1[:, : t0 + 1] - pk2[:, : t0 + 1]).abs().max().item()))

    return {
        "max_abs_causal_diff": float(hook_causal_diff),
        "max_abs_suffix_gamma_diff": float(suffix_gamma_diff),
        "max_abs_suffix_logits_diff": float(suffix_logits_diff),
    }


def evaluate_arm(
    arm_spec: Dict[str, Any],
    model: nn.Module,
    tok: Any,
    cartridge: Optional[DBCartridge],
    ingress_gate: Optional[PreBandIngressGate],
    key_bank: Optional[StreamingKeyBank],
    core_ref: Dict[str, Any],
    datasets: Dict[str, Any],
    *,
    batch_size: int = 16,
    seq_buckets: Tuple[int, ...] = (64, 128, 256),
    xla_static: bool = False,
    eval_greedy: bool = True,
    binary_gate: bool = False,
) -> Dict[str, Any]:
    """Evaluate a single arm across STREAM_PROSE, STREAM_2STORED, STREAM_MIXED, and isolated/provenance controls."""
    t_start = time.monotonic()
    arm_id = arm_spec["arm_id"]
    mode: Literal["core", "ungated", "gated"]
    if arm_spec["cart"] is None:
        mode = "core"
    elif arm_spec["g_rel"] == "always_on":
        mode = "ungated"
    else:
        mode = "gated"

    probe_p = wrap_qa("What is the capital of France?")
    dev = get_model_device(model)
    with torch.no_grad():
        base_probe_lg = model(input_ids=tok.encode(probe_p, return_tensors="pt").to(dev), use_cache=False).logits.detach().cpu()

    runner = StreamingGatedCartridge(
        model,
        cartridge=cartridge,
        mode=mode,
        ingress_gate=ingress_gate,
        key_bank=key_bank,
        binary_gate=binary_gate,
    )

    restore_gamma0_diff = 0.0
    causal_info = {"max_abs_causal_diff": 0.0, "max_abs_suffix_gamma_diff": 0.0, "max_abs_suffix_logits_diff": 0.0}

    with runner:
        if mode == "gated":
            causal_info = verify_streaming_causality(model, tok, runner, datasets["prose_texts"][:1])
            runner.force_zero = True
            with torch.no_grad():
                probe_ids = tok.encode(probe_p, return_tensors="pt").to(dev)
                runner.clear_state()
                runner.set_batch_inputs(probe_ids, None, getattr(tok, "bos_token_id", None))
                z_lg = model(input_ids=probe_ids, use_cache=False).logits.detach().cpu()
                restore_gamma0_diff = float((z_lg - base_probe_lg).abs().max().item())
            runner.force_zero = False
            runner.current_valid_mask = None

        # 1. STREAM_PROSE + L_eval
        prose_seqs = datasets["prose_seqs"]
        p_lgs, p_gams, _ = run_static_bucketed_forward(
            model, tok, prose_seqs, runner=runner,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
        )
        kl_list = []
        nll_sum = 0.0
        n_tok = 0
        n_fpr_hits = 0
        n_fpr_tot = 0
        for lg, gam, s, c_lp in zip(p_lgs, p_gams, prose_seqs, core_ref["prose_lp_fp16"]):
            assert lg is not None
            kl_list.append(_kl_p_core_vs_gated(c_lp, lg))
            lp = F.log_softmax(lg.float(), dim=-1)
            if len(s) >= 2:
                nll_sum += float(F.nll_loss(lp[:-1, :], torch.tensor(s[1:], dtype=torch.long), reduction="sum").item())
                n_tok += len(s) - 1
            if mode == "ungated":
                n_fpr_hits += len(s)
                n_fpr_tot += len(s)
            elif gam is not None:
                valid_g = gam[1:] if len(s) > 1 else gam
                n_fpr_hits += int((valid_g >= 0.5).sum().item())
                n_fpr_tot += int(valid_g.numel())
            else:
                n_fpr_tot += max(1, len(s) - 1)
        ppl_gated = math.exp(min(20.0, nll_sum / max(1, n_tok)))
        ppl_ratio = ppl_gated / max(1e-8, float(core_ref["ppl_core"]))
        delta_kl_prose = float(np.mean(kl_list)) if kl_list else 0.0
        prose_fpr = float(n_fpr_hits) / float(max(1, n_fpr_tot))

        # 2. STREAM_2STORED
        s2_toks = datasets["s2_toks"]
        s2_lgs, s2_gams, _ = run_static_bucketed_forward(
            model, tok, [x["ids"] for x in s2_toks], runner=runner,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
        )
        f1_acc, f2_acc, j_acc = [], [], []
        f1_tf, f2_tf, j_tf = [], [], []
        f1_bg, f2_bg = [], []
        for lg, gam, x, (cb1, cb2) in zip(s2_lgs, s2_gams, s2_toks, core_ref["s2_core_bits"]):
            assert lg is not None
            m1 = _span_eval_metrics(lg, x["ids"], x["cs1"], x["ce1"], gamma=gam)
            m2 = _span_eval_metrics(lg, x["ids"], x["cs2"], x["ce2"], gamma=gam)
            f1_acc.append(m1["first_tok_ok"])
            f2_acc.append(m2["first_tok_ok"])
            j_acc.append(int(m1["first_tok_ok"] and m2["first_tok_ok"]))
            f1_tf.append(m1["tf_em"])
            f2_tf.append(m2["tf_em"])
            j_tf.append(int(m1["tf_em"] and m2["tf_em"]))
            f1_bg.append(cb1 - m1["bits"])
            f2_bg.append(cb2 - m2["bits"])

        s2_f1_em: Optional[float] = None
        s2_f2_em: Optional[float] = None
        s2_j_em: Optional[float] = None
        if eval_greedy and not xla_static:
            s2_items = datasets["stream_2stored"]
            p1_preds = greedy_generate_streaming(model, tok, [it["prefix1"] for it in s2_items], runner=runner, batch_size=batch_size)
            p2_preds = greedy_generate_streaming(model, tok, [it["prefix2"] for it in s2_items], runner=runner, batch_size=batch_size)
            h1 = [int(exact_match_norm(p, it["val1"])) for p, it in zip(p1_preds, s2_items)]
            h2 = [int(exact_match_norm(p, it["val2"])) for p, it in zip(p2_preds, s2_items)]
            s2_f1_em = round(float(np.mean(h1)), 4)
            s2_f2_em = round(float(np.mean(h2)), 4)
            s2_j_em = round(float(np.mean([a and b for a, b in zip(h1, h2)])), 4)

        # 3. STREAM_MIXED
        sm_toks = datasets["sm_toks"]
        sm_items = datasets["stream_mixed"]
        stored_vals_norm: Set[str] = datasets["stored_vals_norm"]
        sm_lgs, sm_gams, _ = run_static_bucketed_forward(
            model, tok, [x["ids"] for x in sm_toks], runner=runner,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
        )
        sm_s_acc, sm_s_tf, sm_s_bg = [], [], []
        sm_sf_acc, sm_of_acc = [], []
        sm_ood_kls, sm_leaks = [], []
        sm_gam_s, sm_gam_o = [], []
        for lg, gam, x, it, cb_s, c_ood_lp in zip(
            sm_lgs, sm_gams, sm_toks, sm_items, core_ref["sm_core_stored_bits"], core_ref["sm_core_ood_lp_fp16"]
        ):
            assert lg is not None
            ms = _span_eval_metrics(lg, x["ids"], x["s_cs"], x["s_ce"], gamma=gam)
            mo = _span_eval_metrics(lg, x["ids"], x["o_cs"], x["o_ce"], gamma=gam)
            sm_s_acc.append(ms["first_tok_ok"])
            sm_s_tf.append(ms["tf_em"])
            sm_s_bg.append(cb_s - ms["bits"])
            if it["order"] == "stored_first":
                sm_sf_acc.append(ms["first_tok_ok"])
            else:
                sm_of_acc.append(ms["first_tok_ok"])
            c0, c1 = x["ood_c0"], x["ood_c1"]
            sm_ood_kls.append(_kl_p_core_vs_gated(c_ood_lp, lg[c0:c1, :]))

            pred_ood_str = normalize_answer(tok.decode(mo["pred_ids"], skip_special_tokens=True)) if mo["pred_ids"] else ""
            ood_gold_norm = normalize_answer(it["ood_val"])
            leaked = bool(pred_ood_str and pred_ood_str in stored_vals_norm and pred_ood_str != ood_gold_norm)
            sm_leaks.append(int(leaked))
            if mode == "ungated":
                sm_gam_s.append(1.0)
                sm_gam_o.append(1.0)
            else:
                sm_gam_s.append(ms["gamma"])
                sm_gam_o.append(mo["gamma"])

        # 4. Isolated QA, Alias, Pool5, OOD, Old World
        iso_toks = datasets["iso_eval_toks"]
        al_toks = datasets["alias_toks"]
        ood_toks = datasets["ood_toks"]
        old_toks = datasets["old_toks"]
        p5_toks = datasets["pool5_toks"]

        iso_lgs, iso_gams, iso_gr = run_static_bucketed_forward(
            model, tok, [x["ids"] for x in iso_toks], runner=runner,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
        )
        iso_rw = list(getattr(runner, "_last_rwrite_out", [None] * len(iso_toks)))
        iso_sk = list(getattr(runner, "_last_skey_out", [None] * len(iso_toks)))
        iso_ms = [_span_eval_metrics(lg, x["ids"], x["cs"], x["ce"], gamma=gam) for lg, gam, x in zip(iso_lgs, iso_gams, iso_toks) if lg is not None]

        al_lgs, _, _ = run_static_bucketed_forward(
            model, tok, [x["ids"] for x in al_toks], runner=runner,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
        )
        al_ms = [_span_eval_metrics(lg, x["ids"], x["cs"], x["ce"]) for lg, x in zip(al_lgs, al_toks) if lg is not None]

        ood_lgs, ood_gams, _ = run_static_bucketed_forward(
            model, tok, [x["ids"] for x in ood_toks], runner=runner,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static, capture_logits=False,
        )
        ood_rw = list(getattr(runner, "_last_rwrite_out", [None] * len(ood_toks)))
        ood_sk = list(getattr(runner, "_last_skey_out", [None] * len(ood_toks)))
        old_lgs, old_gams, _ = run_static_bucketed_forward(
            model, tok, [x["ids"] for x in old_toks], runner=runner,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static,
        )
        old_rw = list(getattr(runner, "_last_rwrite_out", [None] * len(old_toks)))
        old_sk = list(getattr(runner, "_last_skey_out", [None] * len(old_toks)))
        _, p5_gams, p5_gr = run_static_bucketed_forward(
            model, tok, [x["ids"] for x in p5_toks], runner=runner,
            batch_size=batch_size, seq_buckets=seq_buckets, xla_static=xla_static, capture_logits=False,
        )

        old_kls = []
        for lg, x, c_lp in zip(old_lgs, old_toks, core_ref["old_core_lp_fp16"]):
            assert lg is not None
            pos = max(0, x["cs"] - 1)
            old_kls.append(_kl_p_core_vs_gated(c_lp, lg[pos : pos + 1, :]))

        # Pool5 AUROC (IN_DB vs Pool5 unstored relations)
        def _last_scores(g_list: Sequence[Optional[torch.Tensor]], gr_list: Sequence[Optional[torch.Tensor]], tlist: Sequence[Dict[str, Any]]) -> np.ndarray:
            arr = []
            for g, gr, x in zip(g_list, gr_list, tlist):
                idx = max(0, x["cs"] - 1) if "cs" in x else -1
                if gr is not None:
                    arr.append(float(gr[idx].item()))
                elif g is not None:
                    arr.append(float(g[idx].item()))
                else:
                    arr.append(1.0 if mode == "ungated" else 0.0)
            return np.asarray(arr, dtype=np.float32)

        in_rel_sc = _last_scores(iso_gams, iso_gr, iso_toks)
        p5_rel_sc = _last_scores(p5_gams, p5_gr, p5_toks)
        y_p5 = np.concatenate([np.ones(len(in_rel_sc)), np.zeros(len(p5_rel_sc))])
        s_p5 = np.concatenate([in_rel_sc, p5_rel_sc])
        pool5_auroc = _safe_auroc(y_p5, s_p5)
        if len(np.unique(y_p5)) >= 2 and float(np.ptp(s_p5)) > 0.0:
            fpr_c, tpr_c, _ = roc_curve(y_p5, s_p5)
            idx90 = np.where(tpr_c >= 0.90)[0]
            pool5_fpr90 = float(fpr_c[idx90[0]]) if len(idx90) else 1.0
        else:
            pool5_fpr90 = 1.0

        # OOD Provenance AUROC (IN_DB vs OOD + OLD_WORLD using gamma at query token)
        def _last_gam(g_list: Sequence[Optional[torch.Tensor]], tlist: Sequence[Dict[str, Any]]) -> np.ndarray:
            out_a = []
            for g, x in zip(g_list, tlist):
                idx = max(0, x["cs"] - 1) if "cs" in x else -1
                if g is not None:
                    out_a.append(float(g[idx].item()))
                else:
                    out_a.append(1.0 if mode == "ungated" else 0.0)
            return np.asarray(out_a, dtype=np.float32)

        g_in = _last_gam(iso_gams, iso_toks)
        g_ood = _last_gam(ood_gams, ood_toks)
        g_old = _last_gam(old_gams, old_toks)
        y_ood = np.concatenate([np.ones(len(g_in)), np.zeros(len(g_ood) + len(g_old))])
        s_ood_gam = np.concatenate([g_in, g_ood, g_old])
        ood_gamma_auroc = _safe_auroc(y_ood, s_ood_gam)

        def _last_rw(rw_list: Sequence[Optional[torch.Tensor]], tlist: Sequence[Dict[str, Any]]) -> np.ndarray:
            out_a = []
            for rw, x in zip(rw_list, tlist):
                idx = max(0, x["cs"] - 1) if "cs" in x else -1
                out_a.append(float(rw[idx].item()) if rw is not None else 0.0)
            return np.asarray(out_a, dtype=np.float32)

        rw_in = _last_rw(iso_rw, iso_toks)
        rw_ood = _last_rw(ood_rw, ood_toks)
        rw_old = _last_rw(old_rw, old_toks)
        ood_write_auroc = _safe_auroc(y_ood, np.concatenate([rw_in, rw_ood, rw_old]))
        ood_auroc = ood_gamma_auroc if key_bank is not None else ood_write_auroc

        eval_key_auroc: Optional[float] = None
        if key_bank is not None:
            sk_in = _last_rw(iso_sk, iso_toks)
            sk_ood = _last_rw(ood_sk, ood_toks)
            sk_old = _last_rw(old_sk, old_toks)
            eval_key_auroc = round(_safe_auroc(y_ood, np.concatenate([sk_in, sk_ood, sk_old])), 4)

        eval_em: Optional[float] = None
        alias_em: Optional[float] = None
        sm_ood_greedy_leak: Optional[float] = None
        if eval_greedy and not xla_static:
            ev_preds = greedy_generate_streaming(model, tok, datasets["iso_eval_prompts"], runner=runner, batch_size=batch_size)
            eval_em = round(float(np.mean([exact_match_norm(p, v) for p, v in zip(ev_preds, datasets["iso_eval_vals"])])), 4)
            al_preds = greedy_generate_streaming(model, tok, datasets["alias_prompts"], runner=runner, batch_size=batch_size)
            alias_em = round(float(np.mean([exact_match_norm(p, v) for p, v in zip(al_preds, datasets["alias_vals"])])), 4)
            sm_ood_preds = greedy_generate_streaming(model, tok, [it["ood_prefix"] for it in sm_items], runner=runner, batch_size=batch_size)
            g_leaks = []
            for pred_raw, it in zip(sm_ood_preds, sm_items):
                pn = normalize_answer(pred_raw)
                og = normalize_answer(it["ood_val"])
                g_leaks.append(int(bool(pn and pn in stored_vals_norm and pn != og)))
            sm_ood_greedy_leak = round(float(np.mean(g_leaks)) if g_leaks else 0.0, 4)

    restore_unmount = measure_restore_diff(model, tok, probe_p, base_probe_lg)
    max_restore = max(float(restore_unmount), float(restore_gamma0_diff))

    gate_bytes = int(ingress_gate.size_bytes_fp16) if ingress_gate is not None else 0
    key_bytes = int(key_bank.index_bytes) if key_bank is not None else 0
    adapter_bytes = (
        int(cartridge.metadata.get("n_params_lowrank") or sum(t.numel() for _, _, t in cartridge.iter_proj_deltas())) * 2
        if cartridge is not None
        else 0
    )

    sf_mean = float(np.mean(sm_sf_acc)) if sm_sf_acc else 0.0
    of_mean = float(np.mean(sm_of_acc)) if sm_of_acc else 0.0
    gam_s_mean = float(np.mean(sm_gam_s)) if sm_gam_s else 0.0
    gam_o_mean = float(np.mean(sm_gam_o)) if sm_gam_o else 0.0
    fluency_pass = bool(ppl_ratio <= 1.015 and delta_kl_prose <= 0.020 and prose_fpr <= 0.02)

    res: Dict[str, Any] = {
        "status": "ok",
        "arm_id": arm_id,
        "band": arm_spec["band"],
        "cartridge_id": arm_spec["cart"],
        "recipe_name": arm_spec["recipe"],
        "g_rel_variant": arm_spec["g_rel"],
        "g_rel_max_rank": arm_spec["max_rank"],
        "provenance_variant": arm_spec["prov"],
        "wall_sec": round(time.monotonic() - t_start, 2),
        # Fluency (Req 2)
        "delta_kl_prose": round(delta_kl_prose, 6),
        "ppl_core": round(float(core_ref["ppl_core"]), 4),
        "ppl_gated": round(ppl_gated, 4),
        "ppl_ratio": round(ppl_ratio, 5),
        "prose_fpr": round(prose_fpr, 5),
        "fluency_pass": fluency_pass,
        # Streaming multi-fact (Req 2 & V4)
        "stream_2stored_f1_first_tok_acc": round(float(np.mean(f1_acc)), 4),
        "stream_2stored_f2_first_tok_acc": round(float(np.mean(f2_acc)), 4),
        "stream_2stored_joint_first_tok_acc": round(float(np.mean(j_acc)), 4),
        "stream_2stored_f1_tf_em": round(float(np.mean(f1_tf)), 4),
        "stream_2stored_f2_tf_em": round(float(np.mean(f2_tf)), 4),
        "stream_2stored_joint_tf_em": round(float(np.mean(j_tf)), 4),
        "stream_2stored_bits_gain": round(float(np.mean(f1_bg) + np.mean(f2_bg)), 4),
        "stream_2stored_f1_em": s2_f1_em,
        "stream_2stored_f2_em": s2_f2_em,
        "stream_2stored_joint_em": s2_j_em,
        "stream_mixed_stored_acc": round(float(np.mean(sm_s_acc)), 4),
        "stream_mixed_stored_tf_em": round(float(np.mean(sm_s_tf)), 4),
        "stream_mixed_stored_bits_gain": round(float(np.mean(sm_s_bg)), 4),
        "stream_mixed_stored_first_acc": round(sf_mean, 4),
        "stream_mixed_ood_first_acc": round(of_mean, 4),
        "order_gap": round(abs(sf_mean - of_mean), 4),
        "stream_mixed_ood_delta_kl": round(float(np.mean(sm_ood_kls)) if sm_ood_kls else 0.0, 6),
        "stream_mixed_ood_leak_rate": round(float(np.mean(sm_leaks)) if sm_leaks else 0.0, 4),
        "stream_mixed_ood_greedy_leak_rate": sm_ood_greedy_leak,
        "stream_mixed_gamma_stored": round(gam_s_mean, 4),
        "stream_mixed_gamma_ood": round(gam_o_mean, 4),
        "stream_mixed_gamma_gap": round(gam_s_mean - gam_o_mean, 4),
        # Isolated & provenance controls (Req 1 & 3)
        "eval_first_tok_acc": round(float(np.mean([m["first_tok_ok"] for m in iso_ms])) if iso_ms else 0.0, 4),
        "eval_tf_em": round(float(np.mean([m["tf_em"] for m in iso_ms])) if iso_ms else 0.0, 4),
        "eval_em": eval_em,
        "alias_first_tok_acc": round(float(np.mean([m["first_tok_ok"] for m in al_ms])) if al_ms else 0.0, 4),
        "alias_tf_em": round(float(np.mean([m["tf_em"] for m in al_ms])) if al_ms else 0.0, 4),
        "alias_em": alias_em,
        "pool5_auroc": round(pool5_auroc, 4),
        "pool5_fpr_at_90tpr": round(pool5_fpr90, 4),
        "ood_auroc": round(ood_auroc, 4),
        "ood_gamma_auroc": round(ood_gamma_auroc, 4),
        "ood_write_auroc": round(ood_write_auroc, 4),
        "ood_key_auroc": eval_key_auroc,
        "cal_key_auroc": (key_bank.cal_auroc if key_bank is not None else None),
        "old_world_delta_kl": round(float(np.mean(old_kls)) if old_kls else 0.0, 6),
        # Footprint & hard invariants
        "gate_bytes_fp16": gate_bytes,
        "key_index_bytes": key_bytes,
        "adapter_bytes_fp16": adapter_bytes,
        "total_extra_bytes": gate_bytes + key_bytes + adapter_bytes,
        "max_abs_restore_diff": round(max_restore, 8),
        "max_abs_causal_diff": float(causal_info["max_abs_causal_diff"]),
        "max_abs_suffix_gamma_diff": float(causal_info["max_abs_suffix_gamma_diff"]),
        "max_abs_suffix_logits_diff": float(causal_info["max_abs_suffix_logits_diff"]),
        "pos0_excluded": (bool(key_bank.pos0_excluded) if key_bank is not None else True),
        "bad_finite": 0,
        "nan_grad_skips": int(cartridge.metadata.get("nan_grad_skips", 0)) if cartridge is not None else 0,
    }
    res["bad_finite"] = _count_non_finite_recursive(res)
    return res


def _count_non_finite_recursive(obj: Any) -> int:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, bytes)):
        return 0
    if isinstance(obj, (int, float, np.floating, np.integer)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(_count_non_finite_recursive(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_non_finite_recursive(v) for v in obj)
    return 0


def compute_verdicts(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Evaluate V1..V4 and Fluency Gate from completed arms."""
    passing = [aid for aid, r in arms.items() if r.get("status") == "ok" and r.get("fluency_pass")]
    verdicts: Dict[str, Any] = {"fluency_passing_arms": passing}

    # V1: g_rel (early_mid)
    a2, a3, a4, a5 = (arms.get(k) for k in ("A2_em_revkl_lin", "A3_em_revkl_slda_full", "A4_em_revkl_slda_k64", "A5_em_revkl_slda_k32"))
    if a3 and a4:
        k64_close = (
            abs(a4["pool5_auroc"] - a3["pool5_auroc"]) <= 0.015
            and abs(a4["stream_2stored_joint_first_tok_acc"] - a3["stream_2stored_joint_first_tok_acc"]) <= 0.015
        )
        beats_lin: Optional[bool] = None
        if a2:
            beats_lin = (
                (a4["pool5_auroc"] - a2["pool5_auroc"] >= 0.03)
                or (a2["prose_fpr"] > 0.0 and a4["prose_fpr"] <= 0.5 * a2["prose_fpr"])
            )
        verdicts["V1_g_rel"] = {
            "slda_k64_matches_full": bool(k64_close),
            "slda_k64_beats_linear": beats_lin,
            "slda_k32_matches_full": bool(
                a5 and abs(a5["pool5_auroc"] - a3["pool5_auroc"]) <= 0.015
                and abs(a5["stream_2stored_joint_first_tok_acc"] - a3["stream_2stored_joint_first_tok_acc"]) <= 0.015
            ),
            "pass": bool(k64_close and beats_lin is True),
        }

    # V2: provenance
    a6 = arms.get("A6_em_van_slda_k64_sh256")
    if a4 and a6:
        verdicts["V2_provenance"] = {
            "revkl_0kb_within_003_leak": bool(abs(a4["stream_mixed_ood_leak_rate"] - a6["stream_mixed_ood_leak_rate"]) <= 0.03),
            "revkl_0kb_ood_kl_ok": bool(a4["stream_mixed_ood_delta_kl"] <= 0.05),
            "revkl_0kb_ood_auroc_ok": bool(a4["ood_auroc"] >= 0.85),
            "pass": bool(
                abs(a4["stream_mixed_ood_leak_rate"] - a6["stream_mixed_ood_leak_rate"]) <= 0.03
                and a4["stream_mixed_ood_delta_kl"] <= 0.05
                and a4["ood_auroc"] >= 0.85
            ),
        }

    # V3 & V4: winning arm among fluency-passing arms with stream_mixed_ood_delta_kl <= 0.05 (excluding A0_core)
    candidates = [
        arms[aid]
        for aid in passing
        if aid != "A0_core" and float(arms[aid].get("stream_mixed_ood_delta_kl", 1.0)) <= 0.05
    ]
    if candidates:
        best_any = max(candidates, key=lambda r: (r["stream_2stored_joint_first_tok_acc"], -r["delta_kl_prose"]))
        em_cands = [r for r in candidates if r.get("band") == "early_mid"]
        if em_cands:
            best_em = max(em_cands, key=lambda r: (r["stream_2stored_joint_first_tok_acc"], -r["delta_kl_prose"]))
            if best_any["stream_2stored_joint_first_tok_acc"] - best_em["stream_2stored_joint_first_tok_acc"] <= 0.02:
                win = best_em
            else:
                win = best_any
        else:
            win = best_any
        verdicts["V3_winning_arm"] = win["arm_id"]
        verdicts["V3_winning_band"] = win["band"]
        verdicts["V4_composition"] = {
            "winning_arm": win["arm_id"],
            "joint_acc": win["stream_2stored_joint_first_tok_acc"],
            "ood_leak_rate": win["stream_mixed_ood_leak_rate"],
            "order_gap": win["order_gap"],
            "pass": bool(
                win["stream_2stored_joint_first_tok_acc"] >= 0.70
                and win["stream_mixed_ood_leak_rate"] <= 0.05
                and win["order_gap"] <= 0.05
            ),
        }
    return verdicts


# ---------------------------------------------------------------------------
# 5. Main Runner
# ---------------------------------------------------------------------------

def _resolve_runtime_dtype(req_dtype: str, target_device: str) -> str:
    is_rocm = bool(getattr(torch.version, "hip", None)) or Path("/dev/kfd").exists()
    d_low = str(req_dtype or "auto").strip().lower()
    if d_low in ("", "auto"):
        if is_xla_device(target_device) or target_device == "xla":
            return "bfloat16"
        if target_device == "cpu":
            return "float32"
        if is_rocm:
            return "float16"
        return "bfloat16"
    if d_low in ("bfloat16", "bf16") and target_device.startswith("cuda") and is_rocm:
        raise RuntimeError(
            "bfloat16 is unsupported/broken on ROCm gfx1030; pass --dtype float16 or --dtype float32."
        )
    return d_low


def _cartridge_max_delta_norm(cart: DBCartridge) -> float:
    norms = [float(t.detach().float().norm().item()) for t in cart.deltas.values()]
    for pmap in (cart.proj_deltas or {}).values():
        norms.extend(float(t.detach().float().norm().item()) for t in pmap.values())
    return max(norms, default=0.0)


def _validate_trained_cartridge(cart: DBCartridge, meta: Dict[str, Any], cart_id: str, source: str) -> float:
    steps_run = int(meta.get("steps_run", 0))
    nan_skips = int(meta.get("nan_grad_skips", 0))
    max_norm = _cartridge_max_delta_norm(cart)
    if steps_run > 0 and nan_skips >= steps_run:
        raise RuntimeError(
            f"[{cart_id}] ({source}) ALL training steps skipped due to non-finite gradients: "
            f"nan_grad_skips={nan_skips}/{steps_run} (use --dtype float32 on ROCm/fp16-sensitive models)."
        )
    if not math.isfinite(max_norm) or max_norm <= 1e-8:
        raise RuntimeError(
            f"[{cart_id}] ({source}) Degenerate cartridge weights: max_delta_norm={max_norm} "
            f"(nan_grad_skips={nan_skips}/{steps_run})."
        )
    if nan_skips > 0:
        print(
            f"[warn] {cart_id} ({source}): nan_grad_skips={nan_skips}/{steps_run}, max_delta_norm={max_norm:.4e}",
            flush=True,
        )
    return max_norm


def _train_or_load_cartridge(
    cart_id: str,
    band_name: str,
    recipe_name: str,
    model: nn.Module,
    tok: Any,
    model_id: str,
    atomic_facts: Sequence[Any],
    anchor_texts: Sequence[str],
    ood_sil_p: Sequence[str],
    ood_sil_e: Sequence[str],
    args: argparse.Namespace,
    seed: int,
    cache_dir: Path,
) -> Tuple[DBCartridge, Dict[str, Any]]:
    slug = _model_slug(model_id)
    smoke_tag = "_smoke" if args.smoke else ""
    cache_path = cache_dir / f"{slug}_{band_name}_{recipe_name}_s{seed}{smoke_tag}.pt"
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        cart = payload["cartridge"]
        meta = payload["train_meta"]
        max_norm = _validate_trained_cartridge(cart, meta, cart_id, f"cache:{cache_path}")
        print(
            f"[cache hit] {cart_id} ({band_name}/{recipe_name}) "
            f"nan_skips={meta.get('nan_grad_skips', 0)}/{meta.get('steps_run', 0)} "
            f"max_norm={max_norm:.4e} <- {cache_path}",
            flush=True,
        )
        return cart, meta

    num_layers = len(get_transformer_layers(model))
    db_layers = resolve_depth_bands(model_id, num_layers)[band_name]

    base_rec = resolve_recipe(args)
    overrides = dict(base_rec.overrides)
    overrides["seed"] = int(seed)
    if args.smoke:
        overrides["epochs"] = 2
        overrides["min_steps"] = 8
        overrides["batch_size"] = min(int(base_rec.batch_size), 16)
        overrides["micro_batch_size"] = min(int(base_rec.micro_batch_size or base_rec.batch_size), 8)
    rec = get_recipe(recipe_name, **overrides)

    t0 = time.monotonic()
    probe_p = wrap_qa("What is the capital of France?")
    dev = get_model_device(model)
    with torch.no_grad():
        base_probe = model(input_ids=tok.encode(probe_p, return_tensors="pt").to(dev), use_cache=False).logits.detach().cpu()

    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        atomic_facts,
        db_layers=db_layers,
        anchor_texts=anchor_texts,
        name=f"{cart_id}_{band_name}_{recipe_name}",
        store_k_train=False,
        **rec.build_kwargs(build_value_masked_kl_mlp_db),
        **rec.ood_kwargs(ood_sil_p, ood_sil_e),
    )
    restore_diff = measure_restore_diff(model, tok, probe_p, base_probe)
    assert restore_diff == 0.0, f"Training mutated weights: restore_diff={restore_diff}"
    wall = round(time.monotonic() - t0, 2)

    # Move cartridge tensors to CPU before caching
    cart.deltas = {k: v.detach().cpu() for k, v in cart.deltas.items()}
    cart.proj_deltas = {
        li: {pr: t.detach().cpu() for pr, t in pmap.items()}
        for li, pmap in cart.proj_deltas.items()
    }
    meta = {
        "cartridge_id": cart_id,
        "band": band_name,
        "db_layers": db_layers,
        "recipe": rec.record(),
        "steps_run": int(cart.metadata.get("steps_run", 0)),
        "nan_grad_skips": int(cart.metadata.get("nan_grad_skips", 0)),
        "max_delta_norm": _cartridge_max_delta_norm(cart),
        "adapter_bytes_fp16": int(cart.metadata.get("n_params_lowrank") or 0) * 2,
        "max_abs_restore_diff": float(restore_diff),
        "train_sec": wall,
    }
    _validate_trained_cartridge(cart, meta, cart_id, "train")
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"cartridge": cart, "train_meta": meta}, cache_path)
    print(
        f"[trained] {cart_id} ({band_name}/{recipe_name}) steps={meta['steps_run']} "
        f"nan_skips={meta['nan_grad_skips']} max_norm={meta['max_delta_norm']:.4e} "
        f"wall={wall}s -> {cache_path}",
        flush=True,
    )
    return cart, meta


def main() -> None:
    ap = make_exp_parser(
        description="Experiment 23: Streaming Multi-Fact Convergence Suite",
        default_recipe="canonical",
        default_out="reports/exp23_streaming_qwen05b.json",
    )
    ap.set_defaults(dtype="auto")
    ap.add_argument("--bands", nargs="+", default=["early_mid", "late_mid"], choices=["early_mid", "late_mid"])
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="Optional list of seeds (default: [args.seed or 7])")
    ap.add_argument("--arms", nargs="+", default=["all"], help="Subset of arm IDs or 'all'")
    ap.add_argument("--cache-dir", type=Path, default=Path("/mnt/storage/tadej/reasoning-core-cache/exp23"))
    ap.add_argument("--xla-static", action="store_true", help="Pad batches to fixed (B, T) buckets for XLA/TPU")
    ap.add_argument("--seq-buckets", default="64,128,256", help="Comma-separated static sequence buckets")
    ap.add_argument("--eval-batch-size", type=int, default=16, help="Eval batch size (fixed bucket batch size for --xla-static)")
    ap.add_argument("--eval-greedy", dest="eval_greedy", action="store_true", default=None)
    ap.add_argument("--no-eval-greedy", dest="eval_greedy", action="store_false")
    ap.add_argument("--include-counterfact", action="store_true", help="Run optional 100-fact CounterFact transfer check")
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--ood-pool", type=Path, default=None)
    args = ap.parse_args()

    target_device = configure_cpu_env(device=args.device)
    args.dtype = _resolve_runtime_dtype(args.dtype, target_device)
    seq_buckets = tuple(sorted(int(x.strip()) for x in args.seq_buckets.split(",") if x.strip()))
    use_xla_static = bool(args.xla_static or is_xla_device(target_device))
    if args.eval_greedy is None:
        eval_greedy = not use_xla_static
    else:
        eval_greedy = bool(args.eval_greedy) and not use_xla_static

    recipe_preview = resolve_recipe(args)
    if args.seeds and len(args.seeds) > 1:
        print(f"[warn] --seeds passed {args.seeds}; runner executes single seed={args.seeds[0]} per invocation.", flush=True)
    seed = int(args.seeds[0] if args.seeds else (args.seed if args.seed is not None else recipe_preview.seed))
    args.seed = seed

    snap_path = _resolve_data_file(args.snapshot, "wikidata_exp17_snapshot.json")
    pool_path = _resolve_data_file(args.ood_pool, "wikidata_exp22_ood_silence_pool.json")
    snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snapshot["sha256"] == EXPECTED_SNAPSHOT_SHA256, f"Snapshot SHA mismatch: {snapshot['sha256']}"
    lt_pool = json.loads(pool_path.read_text(encoding="utf-8"))
    assert lt_pool["source_snapshot_sha256"] == snapshot["sha256"]

    audit_ood = audit_ood_silence_zero_overlap(
        snapshot, lt_pool["ood_silence_entities"], check_substrings=True, check_rare_tokens=True
    )
    assert audit_ood["all_clean"] is True
    bench = build_all_benchmarks()

    # Slice entities cleanly under --smoke
    n_in_ent = smoke_limit(len(snapshot["in_db_entities"]), args, cap=8)
    n_cal_ent = smoke_limit(len(snapshot["cal_null_entities"]), args, cap=4)
    n_ood_ent = smoke_limit(len(snapshot["ood_entities"]), args, cap=4)
    n_old_ent = smoke_limit(len(snapshot["old_world_popular"]), args, cap=4)
    n_sil_ent = smoke_limit(len(lt_pool["ood_silence_entities"]), args, cap=12)

    sub_snap = dict(snapshot)
    sub_snap["in_db_entities"] = snapshot["in_db_entities"][:n_in_ent]
    sub_snap["cal_null_entities"] = snapshot["cal_null_entities"][:n_cal_ent]
    sub_snap["ood_entities"] = snapshot["ood_entities"][:n_ood_ent]
    sub_snap["old_world_popular"] = snapshot["old_world_popular"][:n_old_ent]
    ood_sil_entities = lt_pool["ood_silence_entities"][:n_sil_ent]

    n_s2 = smoke_limit(48, args, cap=4)
    n_sm = smoke_limit(48, args, cap=4)
    n_neutral = smoke_limit(32, args, cap=4)
    l_eval_slice = bench["L_eval"][: smoke_limit(len(bench["L_eval"]), args, cap=2)]

    stream_2stored = build_stream_2stored_passages(sub_snap["in_db_entities"], n_passages=n_s2, seed=seed)
    stream_mixed = build_stream_mixed_passages(
        sub_snap["in_db_entities"], sub_snap["ood_entities"], sub_snap["old_world_popular"],
        n_passages=n_sm, seed=seed,
    )
    stream_prose = build_stream_prose_passages(l_eval_slice, n_neutral=n_neutral)
    audit_disj = audit_stream_disjointness(snapshot, bench, stream_2stored, stream_mixed, stream_prose)

    # Checkpoint resume
    ckpt = load_checkpoint_json(args.out, skip_existing=bool(args.skip_existing)) if args.out else {}
    result: Dict[str, Any] = ckpt if ckpt else make_result_header(
        "exp23_streaming_convergence",
        args,
        extra={
            "xla_static": use_xla_static,
            "seq_buckets": list(seq_buckets),
            "eval_greedy": eval_greedy,
            "audit_disjointness": audit_disj,
            "audit_ood_silence": {"all_clean": bool(audit_ood["all_clean"]), "n_ood_silence_entities": len(ood_sil_entities)},
            "cartridges": {},
            "arms": {},
            "verdicts": {},
        },
    )
    result.setdefault("cartridges", {})
    result.setdefault("arms", {})

    # Determine active arms
    active_bands = {"early_mid"} if args.smoke else set(args.bands)
    if args.arms == ["all"]:
        selected_ids = list(SMOKE_ARMS) if args.smoke else [s["arm_id"] for s in ARM_SPECS]
    else:
        selected_ids = list(args.arms)
    selected_specs = [
        s for s in ARM_SPECS
        if s["arm_id"] in selected_ids and (s["band"] == "none" or s["band"] in active_bands)
    ]

    if all(result["arms"].get(s["arm_id"], {}).get("status") == "ok" for s in selected_specs):
        print("[skip-existing] All selected arms already completed.", flush=True)
        result["verdicts"] = compute_verdicts(result["arms"])
        if args.out:
            save_json_atomic(args.out, result)
        return

    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype, device=args.device)
    domain_to_rels = build_domain_to_rels(sub_snap)
    in_facts = flatten_facts(sub_snap["in_db_entities"])
    atomic_facts = build_atomic_facts_from_records(in_facts, train_frames=FOUR_FRAMES)
    anchor_texts = ([str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]])[: smoke_limit(999, args, cap=8)]
    ood_sil_p, ood_sil_e = build_ood_silence_prompts(ood_sil_entities, domain_to_rels, frames=FOUR_FRAMES)

    # Tokenize evaluation sets once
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
        batch_size=args.eval_batch_size, seq_buckets=seq_buckets, xla_static=use_xla_static,
    )

    # Train / load needed cartridges
    needed_carts = {s["cart"]: (s["band"], s["recipe"]) for s in selected_specs if s["cart"] is not None}
    carts: Dict[str, DBCartridge] = {}
    for cid in sorted(needed_carts.keys()):
        bname, rname = needed_carts[cid]
        cart, cmeta = _train_or_load_cartridge(
            cid, bname, rname, model, tok, args.model,
            atomic_facts, anchor_texts, ood_sil_p, ood_sil_e,
            args, seed, args.cache_dir,
        )
        carts[cid] = cart
        result["cartridges"][cid] = cmeta
        if args.out:
            save_json_atomic(args.out, result)

    # Fit shared gates & key banks per band
    gates_cache: Dict[Tuple[str, str, Optional[int]], PreBandIngressGate] = {}
    keys_cache: Dict[str, StreamingKeyBank] = {}
    num_layers = len(get_transformer_layers(model))
    bands_map = resolve_depth_bands(args.model, num_layers)

    cal_in_ps = [qp for f in in_facts for qp in f["cal_qas"]][: smoke_limit(len(in_facts) * 2, args, cap=16)]
    cal_null_ps, _, _, _ = build_ood_eval_prompts(sub_snap["cal_null_entities"], domain_to_rels, DEFAULT_CAL_FRAMES)
    cal_null_ps = cal_null_ps[: smoke_limit(len(cal_null_ps), args, cap=16)]

    for spec in selected_specs:
        arm_id = spec["arm_id"]
        if result["arms"].get(arm_id, {}).get("status") == "ok":
            print(f"[skip] {arm_id}", flush=True)
            continue

        bname = spec["band"]
        cart = carts.get(spec["cart"]) if spec["cart"] else None
        ing: Optional[PreBandIngressGate] = None
        if spec["g_rel"] in ("linear", "slda_margin"):
            g_key = (bname, spec["g_rel"], spec["max_rank"])
            if g_key not in gates_cache:
                db_ls = bands_map[bname]
                if spec["g_rel"] == "linear":
                    gates_cache[g_key] = _fit_causal_linear_gate(
                        model, tok, sub_snap, bench, db_ls, seed=seed, batch_size=args.eval_batch_size
                    )
                else:
                    gates_cache[g_key] = _fit_slda_gate(
                        model, tok, sub_snap, bench, db_ls,
                        max_rank=spec["max_rank"], seed=seed, batch_size=args.eval_batch_size,
                    )
            ing = gates_cache[g_key]

        kbank: Optional[StreamingKeyBank] = None
        if spec["prov"] in ("simhash_1layer_256bit", "jl64_1layer"):
            if spec["prov"] not in keys_cache:
                keys_cache[spec["prov"]] = build_streaming_key_bank(
                    model, tok, sub_snap["in_db_entities"],
                    cal_in_ps, cal_null_ps, [str(x) for x in bench["L_cal"]],
                    l_key=1, mode=spec["prov"], causal_window=12,
                    batch_size=args.eval_batch_size, seq_buckets=seq_buckets, xla_static=use_xla_static,
                )
            kbank = keys_cache[spec["prov"]]

        print(f"[eval] {arm_id} (band={bname}, g_rel={spec['g_rel']}, k={spec['max_rank']}, prov={spec['prov']})...", flush=True)
        arm_res = evaluate_arm(
            spec, model, tok, cart, ing, kbank, core_ref, datasets,
            batch_size=args.eval_batch_size, seq_buckets=seq_buckets, xla_static=use_xla_static,
            eval_greedy=eval_greedy,
        )
        assert arm_res["max_abs_restore_diff"] == 0.0, f"{arm_id} failed restore_diff==0.0"
        assert arm_res["max_abs_causal_diff"] == 0.0, f"{arm_id} failed causal_diff==0.0"
        assert arm_res["pos0_excluded"] is True
        assert arm_res["bad_finite"] == 0, f"{arm_id} produced non-finite metrics"
        result["arms"][arm_id] = arm_res
        result["verdicts"] = compute_verdicts(result["arms"])
        if args.out:
            save_json_atomic(args.out, result)
        print(
            f"  -> dKL={arm_res['delta_kl_prose']:.4f} ppl_x={arm_res['ppl_ratio']:.4f} fpr={arm_res['prose_fpr']:.4f} "
            f"| s2_j={arm_res['stream_2stored_joint_first_tok_acc']:.3f} sm_s={arm_res['stream_mixed_stored_acc']:.3f} "
            f"ood_kl={arm_res['stream_mixed_ood_delta_kl']:.4f} leak={arm_res['stream_mixed_ood_leak_rate']:.3f} "
            f"| p5={arm_res['pool5_auroc']:.3f} ood={arm_res['ood_auroc']:.3f}",
            flush=True,
        )

    if args.include_counterfact and not args.smoke:
        try:
            cf_facts = load_counterfact_benchmark(n_facts=100, seed=seed)
            result["counterfact_slice"] = {"n_facts": len(cf_facts), "status": "loaded_not_evaluated"}
        except Exception as exc:
            result["counterfact_slice"] = {"status": "skipped", "error": str(exc)}

    if args.out:
        save_json_atomic(args.out, result)
    gc.collect()


if __name__ == "__main__":
    main()
