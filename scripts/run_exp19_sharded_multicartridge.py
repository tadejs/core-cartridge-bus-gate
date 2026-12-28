#!/usr/bin/env python3
"""Exp 19 — Multi-Cartridge Sharded Routing, Subspace Interference & Single-Fact Revocation.

Evaluates 4 regimes across a frozen Transformer Core with zero weight mutation
(`restore_diff == 0.0` guaranteed):

  - Regime 4A (`disjoint_schema`):
      Distinct relation pair per shard (`K in {2, 4, 8}`, capped to `k_grid`),
      routed by per-shard causal `PreBandIngressGate` (`g_rel_disjoint`).
  - Regime 4B (`overlapping_schema`):
      Identical `(emblem, relic)` predicates across ALL `K in {2, 4, 8, 16}` shards.
      Compiles `max(k_grid)` shards ONCE and slices prefixes `shards[:K]`.
      Compares `additive_sum` (`sum_k Delta W_k`), `ktrain_top1` (`fp32`, `sign_1bit`, `jl64`),
      and `ktrain_top2_fallback` (`fp32`, `sign_1bit`, `jl64`), plus an exact iso-parameter
      `down_only` control at `K = down_control_k` (`rank_down = 3 * rank_gud`).
  - Regime 4C (`single_fact_revocation`):
      Deletes 1 target fact from shard 0 at `K = max(k_grid)` and compares:
        1. `revoke_single_fact_in_shard` (recompiles ONLY 1 shard)
        2. Monolithic cartridge compile (`N = K * facts_per_shard`, same `arch`/`rank`)
        3. `BM25Index.delete_fact()` (instant lexical baseline)
  - Regime 4D (`ktrain_index_scaling`):
      Pure-CPU vectorized index scan benchmark across `N in {10K, 50K, 100K}` using the
      model's exact `key_dim` (`d` for `gate_up_down`, `d_ff` for `down_only`).

Saves `reports/exp19_sharded_multicartridge_{tag}.json` after validating `bad_finite == 0`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.baselines import BM25Index, FactDocument  # noqa: E402
from ccbg.benchmarks import (  # noqa: E402
    AtomicFact,
    MCQItem,
    build_all_benchmarks,
    build_known_ent_cal_neg_anchors,
    evaluate_mcq,
    evaluate_perplexity,
    wrap_qa,
)
from ccbg.bus_controller import fit_local_midband_egress  # noqa: E402
from ccbg.env import get_model_device, get_model_dims, load_model_and_tokenizer  # noqa: E402
from ccbg.operators import build_value_masked_kl_mlp_db  # noqa: E402
from ccbg.sharding import (  # noqa: E402
    KTRAIN_MODES,
    ShardEntry,
    ShardedCartridgeBank,
    benchmark_ktrain_index_scaling,
    build_shard_entry,
    calibrate_tau_shard,
    fit_shard_ingress_gate,
    make_jl_matrix,
    measure_restore_diff,
    mount_additive_sum,
    mount_single_shard,
    revoke_single_fact_in_shard,
)
from ccbg.splice import get_special_token_ids  # noqa: E402
from scripts.run_exp10_cartridge_capacity import (  # noqa: E402
    _default_mid_layers,
    _select_single_token_nouns,
)
from scripts.run_exp15_mlp_key_scaling import _generate_unique_entities_64k  # noqa: E402

DISJOINT_RELATION_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("emblem", "relic"),
    ("league", "banner"),
    ("guild", "crest"),
    ("seal", "token"),
    ("order", "sigil"),
    ("house", "motto"),
    ("ward", "march"),
    ("pact", "oath"),
)
OVERLAP_RELATIONS: Tuple[str, str] = ("emblem", "relic")


def _parse_int_list(raw: str) -> List[int]:
    vals = [int(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals:
        raise ValueError(f"Expected non-empty comma-separated int list, got {raw!r}.")
    return vals


def _count_bad_finite(obj: Any) -> int:
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(_count_bad_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_bad_finite(v) for v in obj)
    return 0


def _select_value_pool(tok: Any, n_needed: int, seed: int = 7) -> List[str]:
    vocab_sz = int(getattr(tok, "vocab_size", 32000))
    eff_need = min(int(n_needed), max(8, vocab_sz - 16)) if vocab_sz < 512 else int(n_needed)
    return _select_single_token_nouns(tok, eff_need, seed=seed)


def _make_balanced_fact(
    ent: str,
    rel: str,
    val: str,
    world: str,
    distractors: Tuple[str, str],
) -> AtomicFact:
    """Strictly 3-way disjoint, word-order-balanced templates (1 rel-first + 1 ent-first per split)."""
    train_qas = (
        wrap_qa(f"Identify the {rel} of {ent}."),             # rel-first
        wrap_qa(f"For {ent}, identify the {rel}."),           # ent-first
    )
    cal_qas = (
        wrap_qa(f"Under which {rel} is {ent} cataloged?"),    # rel-first
        wrap_qa(f"In {ent}'s record, what is the {rel}?"),    # ent-first
    )
    eval_qas = (
        wrap_qa(f"What is the {rel} of {ent}?"),              # rel-first
        wrap_qa(f"Tell me {ent}'s {rel}."),                   # ent-first
    )
    paraphrases = (
        f"The {rel} of {ent} is {val}.",
        f"Records list the {rel} of {ent} as {val}.",
        f"For {ent}, the {rel} is {val}.",
    )
    return AtomicFact(
        entity=ent,
        relation=rel,
        value=val,
        world=world,
        paraphrases=paraphrases,
        eval_prompt=eval_qas[0],
        distractors=distractors,
        train_qa_prompts=train_qas,
        cal_qa_prompts=cal_qas,
        eval_qa_prompts=eval_qas,
    )


def _make_shard_facts(
    entities: Sequence[str],
    rel_pair: Tuple[str, str],
    vocab: Sequence[str],
    *,
    world: str,
    n_facts: int,
    seed: int = 7,
) -> List[AtomicFact]:
    rng = np.random.default_rng(int(seed))
    n_ent_needed = max(1, math.ceil(int(n_facts) / float(len(rel_pair))))
    assert len(entities) >= n_ent_needed, f"Need {n_ent_needed} entities, got {len(entities)}."
    n_v = len(vocab)
    facts: List[AtomicFact] = []
    for ei in range(n_ent_needed):
        ent = str(entities[ei])
        for rel in rel_pair:
            if len(facts) >= int(n_facts):
                break
            v_idx = int(rng.integers(0, n_v))
            val = str(vocab[v_idx])
            d1_idx = (v_idx + 1 + int(rng.integers(0, max(1, n_v - 1)))) % n_v
            d2_idx = (v_idx + 1 + int(rng.integers(0, max(1, n_v - 1)))) % n_v
            if d2_idx == d1_idx:
                d2_idx = (d1_idx + 1) % n_v
            if d1_idx == v_idx:
                d1_idx = (v_idx + 1) % n_v
            if d2_idx == v_idx:
                d2_idx = (v_idx + 2) % n_v
            facts.append(_make_balanced_fact(ent, rel, val, world, (str(vocab[d1_idx]), str(vocab[d2_idx]))))
    return facts


def _facts_to_mcq(facts: Sequence[AtomicFact], *, prefix: str, split: str = "eval") -> List[MCQItem]:
    items: List[MCQItem] = []
    for i, f in enumerate(facts):
        p = f.eval_qa_prompts[i % len(f.eval_qa_prompts)] if split == "eval" else f.cal_qa_prompts[i % len(f.cal_qa_prompts)]
        items.append(MCQItem(
            item_id=f"{prefix}_{i}_{f.entity}_{f.relation}",
            regime="IN_DB",
            subtype=f.relation,
            prompt=p,
            target=f.value,
            distractors=f.distractors,
            entities=(f.entity,),
            metadata={"world": f.world, "fact_id": f"{f.entity}:{f.relation}"},
        ))
    return items


def _make_ood_prompts(entities: Sequence[str], rel_pair: Tuple[str, str], n_total: int) -> List[str]:
    prompts: List[str] = []
    for i in range(int(n_total)):
        ent = str(entities[i % len(entities)])
        rel = rel_pair[i % len(rel_pair)]
        if i % 2 == 0:
            prompts.append(wrap_qa(f"What is the {rel} of {ent}?"))
        else:
            prompts.append(wrap_qa(f"Tell me {ent}'s {rel}."))
    return prompts


def assert_zero_overlap(
    *,
    disjoint_shards: Dict[int, List[AtomicFact]],
    overlap_shards: Dict[int, List[AtomicFact]],
    cal_null_ents: Sequence[str],
    ood_ents: Sequence[str],
    ood_prompts: Sequence[str],
) -> Dict[str, Any]:
    """Strict zero-leakage audit across entities, relations (Regime 4A), and prompt splits."""
    issues: List[str] = []

    def _check_group(label: str, shards_map: Dict[int, List[AtomicFact]], check_rel_disjoint: bool) -> Dict[str, Any]:
        ent_sets: Dict[int, Set[str]] = {}
        rel_sets: Dict[int, Set[str]] = {}
        all_ents: Set[str] = set()
        train_p: Set[str] = set()
        cal_p: Set[str] = set()
        eval_p: Set[str] = set()
        for sid, flist in sorted(shards_map.items()):
            es = {f.entity for f in flist}
            rs = {f.relation for f in flist}
            ent_sets[sid] = es
            rel_sets[sid] = rs
            for other_sid, other_es in ent_sets.items():
                if other_sid != sid and (es & other_es):
                    issues.append(f"{label}: entity overlap between shards {sid} and {other_sid}")
            if check_rel_disjoint:
                for other_sid, other_rs in rel_sets.items():
                    if other_sid != sid and (rs & other_rs):
                        issues.append(f"{label}: relation overlap between shards {sid} and {other_sid}")
            all_ents |= es
            for f in flist:
                train_p.update(f.train_qa_prompts)
                cal_p.update(f.cal_qa_prompts)
                eval_p.update(f.eval_qa_prompts)
        if train_p & cal_p:
            issues.append(f"{label}: train/cal prompt overlap ({len(train_p & cal_p)})")
        if train_p & eval_p:
            issues.append(f"{label}: train/eval prompt overlap ({len(train_p & eval_p)})")
        if cal_p & eval_p:
            issues.append(f"{label}: cal/eval prompt overlap ({len(cal_p & eval_p)})")
        if all_ents & set(cal_null_ents):
            issues.append(f"{label}: IN_DB/CAL_NULL entity overlap")
        if all_ents & set(ood_ents):
            issues.append(f"{label}: IN_DB/OOD entity overlap")
        ood_set = set(ood_prompts)
        if (train_p | cal_p | eval_p) & ood_set:
            issues.append(f"{label}: IN_DB/OOD prompt overlap")
        return {
            "n_shards": len(shards_map),
            "n_entities": len(all_ents),
            "n_train_prompts": len(train_p),
            "n_cal_prompts": len(cal_p),
            "n_eval_prompts": len(eval_p),
            "relation_disjoint": bool(check_rel_disjoint),
        }

    info_4a = _check_group("regime_4a_disjoint", disjoint_shards, check_rel_disjoint=True)
    info_4b = _check_group("regime_4b_overlap", overlap_shards, check_rel_disjoint=False)
    if set(cal_null_ents) & set(ood_ents):
        issues.append("CAL_NULL / OOD entity overlap")
    return {
        "all_clean": len(issues) == 0,
        "issues": issues,
        "regime_4a": info_4a,
        "regime_4b": info_4b,
        "n_cal_null_entities": len(cal_null_ents),
        "n_ood_entities": len(ood_ents),
    }


def _baseline_probe_logits(model: Any, tok: Any, probe_prompt: str) -> torch.Tensor:
    dev = get_model_device(model)
    ids = tok.encode(probe_prompt, return_tensors="pt", add_special_tokens=True).to(dev)
    with torch.no_grad():
        try:
            return model(input_ids=ids, use_cache=False).logits.detach().float().cpu()
        except TypeError:
            return model(input_ids=ids).logits.detach().float().cpu()


def _eval_routed_mcq_and_bleed(
    model: Any,
    tok: Any,
    shards: Sequence[ShardEntry],
    mcq_items: Sequence[MCQItem],
    true_shard_ids: Sequence[int],
    routed_shard_ids: Sequence[int],
    accepted_mask: Sequence[bool],
    *,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Evaluate MCQ accuracy when each query mounts ONLY its routed shard (0 shards if rejected)."""
    n = len(mcq_items)
    if n == 0:
        return {"mcq_acc_all": 0.0, "mcq_acc_gated": 0.0, "top1_routing_acc": 0.0, "cross_shard_bleed": 0.0, "n": 0}

    grouped: Dict[int, List[int]] = {}
    for i in range(n):
        sid = int(routed_shard_ids[i]) if bool(accepted_mask[i]) else -1
        grouped.setdefault(sid, []).append(i)

    correct_flags = [False] * n
    for sid, idxs in grouped.items():
        sub_items = [mcq_items[i] for i in idxs]
        if sid >= 0 and sid < len(shards):
            with mount_single_shard(model, shards[sid]):
                res = evaluate_mcq(model, tok, sub_items, batch_size=batch_size)
        else:
            res = evaluate_mcq(model, tok, sub_items, batch_size=batch_size)
        for li, gi in enumerate(idxs):
            correct_flags[gi] = bool(res["items"][li]["correct"])

    top1_ok = [int(routed_shard_ids[i]) == int(true_shard_ids[i]) for i in range(n)]
    accepted_arr = [bool(accepted_mask[i]) for i in range(n)]
    bleed = [bool(accepted_arr[i]) and (int(routed_shard_ids[i]) != int(true_shard_ids[i])) for i in range(n)]
    gated_ok = [bool(accepted_arr[i]) and bool(correct_flags[i]) for i in range(n)]

    return {
        "n": n,
        "mcq_acc_all": round(float(np.mean(correct_flags)), 4),
        "mcq_acc_gated": round(float(np.mean(gated_ok)), 4),
        "in_db_accept_rate": round(float(np.mean(accepted_arr)), 4),
        "top1_routing_acc": round(float(np.mean(top1_ok)), 4),
        "cross_shard_bleed": round(float(np.mean(bleed)), 4),
    }


def _compile_shard(
    model: Any,
    tok: Any,
    shard_id: int,
    name: str,
    facts: Sequence[AtomicFact],
    relations: Tuple[str, ...],
    db_layers: Sequence[int],
    anchor_texts: Sequence[str],
    null_anchor_texts: Sequence[str],
    cal_null_anchors: Sequence[str],
    known_ent_neg_anchors: Sequence[str],
    f_cal_items: Sequence[MCQItem],
    *,
    arch: str,
    rank: int,
    epochs: int,
    lr: float,
    kl_weight: float,
    batch_size: int,
    jl_mat: np.ndarray,
    seed: int,
    fit_g_rel: bool = False,
    cal_null_ents: Sequence[str] = (),
    neg_relations: Sequence[str] = (),
    bench: Optional[Dict[str, Any]] = None,
) -> ShardEntry:
    t0 = time.perf_counter()
    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        facts,
        db_layers=db_layers,
        anchor_texts=anchor_texts,
        null_anchor_texts=null_anchor_texts,
        name=name,
        arch=arch,
        rank=rank,
        epochs=epochs,
        lr=lr,
        kl_weight=kl_weight,
        batch_size=batch_size,
        seed=seed,
    )
    egress = fit_local_midband_egress(
        model,
        tok,
        cart,
        facts,
        cal_null_anchors,
        known_ent_neg_anchors,
        f_cal_items,
        batch_size=max(1, min(8, batch_size)),
    )
    g_rel = None
    if fit_g_rel and cal_null_ents:
        cal_pos_p = [f.cal_qa_prompts[0] for f in facts if f.cal_qa_prompts]
        g_rel = fit_shard_ingress_gate(
            model,
            tok,
            cal_null_ents,
            db_layers,
            pos_relations=relations,
            neg_relations=neg_relations,
            cal_pos_prompts_for_tau=cal_pos_p,
            bench=bench,
            batch_size=max(1, min(8, batch_size)),
        )
    compile_sec = time.perf_counter() - t0
    return build_shard_entry(
        shard_id=shard_id,
        name=name,
        cartridge=cart,
        relations=relations,
        g_rel_pre=g_rel,
        egress=egress,
        jl_mat=jl_mat,
        n_facts=len(facts),
        compile_sec=compile_sec,
        fact_ids=[f"{f.entity}:{f.relation}" for f in facts],
    )


def _select_eval_subset(
    shards_facts: Sequence[Sequence[AtomicFact]],
    eval_per_shard: int,
) -> Tuple[List[MCQItem], List[str], List[int]]:
    items: List[MCQItem] = []
    prompts: List[str] = []
    true_sids: List[int] = []
    for sid, flist in enumerate(shards_facts):
        sub = list(flist[: max(1, int(eval_per_shard))])
        sub_mcq = _facts_to_mcq(sub, prefix=f"ev_s{sid}", split="eval")
        items.extend(sub_mcq)
        prompts.extend([it.prompt for it in sub_mcq])
        true_sids.extend([sid] * len(sub_mcq))
    return items, prompts, true_sids


def _select_cal_in_prompts(shards_facts: Sequence[Sequence[AtomicFact]], cal_per_shard: int) -> List[str]:
    out: List[str] = []
    for flist in shards_facts:
        for f in flist[: max(1, int(cal_per_shard))]:
            if f.cal_qa_prompts:
                out.append(f.cal_qa_prompts[0])
    return out


def _evaluate_overlap_k(
    model: Any,
    tok: Any,
    bank: ShardedCartridgeBank,
    shards_facts: Sequence[Sequence[AtomicFact]],
    *,
    ood_prompts: Sequence[str],
    cal_ood_prompts: Sequence[str],
    prose_passages: Sequence[str],
    base_ppl: float,
    probe_prompt: str,
    base_probe_logits: torch.Tensor,
    eval_per_shard: int,
    special_ids: Sequence[int],
    batch_size: int,
) -> Dict[str, Any]:
    k_val = bank.k
    eval_items, eval_prompts, true_sids = _select_eval_subset(shards_facts, eval_per_shard)
    cal_in_prompts = _select_cal_in_prompts(shards_facts, max(2, eval_per_shard // 2))
    n_ev = len(eval_items)
    n_ood = len(ood_prompts)

    # Single bare forward pass cache for EVAL, OOD, CAL_IN, CAL_OOD
    ev_cache = bank.extract_query_cache(model, tok, eval_prompts, pre_layer=None, batch_size=batch_size)
    ood_cache = bank.extract_query_cache(model, tok, ood_prompts, pre_layer=None, batch_size=batch_size)
    cal_in_cache = bank.extract_query_cache(model, tok, cal_in_prompts, pre_layer=None, batch_size=batch_size)
    cal_ood_cache = bank.extract_query_cache(model, tok, cal_ood_prompts, pre_layer=None, batch_size=batch_size)

    out: Dict[str, Any] = {
        "k": k_val,
        "n_facts_total": int(sum(s.n_facts for s in bank.shards)),
        "total_fp16_kb": bank.total_fp16_kb(),
        "key_space": bank.key_space,
        "modes": {},
    }

    # 1. additive_sum (sum_{k=1}^K Delta W_k mounted simultaneously!)
    t0 = time.perf_counter()
    with mount_additive_sum(model, bank.shards):
        add_mcq = evaluate_mcq(model, tok, eval_items, batch_size=batch_size)
        add_ppl = evaluate_perplexity(model, tok, prose_passages, batch_size=max(1, min(4, batch_size)))
    add_sec = time.perf_counter() - t0
    add_restore = measure_restore_diff(model, tok, probe_prompt, base_probe_logits)
    out["modes"]["additive_sum"] = {
        "mcq_acc_all": round(float(add_mcq["acc"]), 4),
        "mean_margin": round(float(add_mcq["mean_margin"]), 4),
        "l_ppl_ratio": round(float(add_ppl / max(base_ppl, 1e-6)), 4) if base_ppl > 0 else 1.0,
        "n_active_shards": k_val,
        "ms_per_query": round((add_sec * 1000.0) / max(1, n_ev), 3),
        "restore_diff": round(add_restore, 8),
    }

    # 2. ktrain_top1 & ktrain_top2_fallback across all 3 precisions (fp32, sign_1bit, jl64)
    for kt_mode in KTRAIN_MODES:
        cal_in_sc = bank.score_shards_ktrain(cal_in_cache, mode=kt_mode)["top1_score"]
        cal_ood_sc = bank.score_shards_ktrain(cal_ood_cache, mode=kt_mode)["top1_score"]
        tau_info = calibrate_tau_shard(cal_in_sc, cal_ood_sc, target_tpr=0.95)
        tau_val = float(tau_info["tau_shard"])
        bank.tau_shard_by_mode[kt_mode] = tau_val

        # ktrain_top1
        ev_r1 = bank.route_with_egress_fallback(
            model, tok, ev_cache, mode=kt_mode, tau_shard=tau_val,
            allow_top2_fallback=False, special_ids=special_ids, batch_size=max(1, min(8, batch_size)),
        )
        ood_r1 = bank.route_with_egress_fallback(
            model, tok, ood_cache, mode=kt_mode, tau_shard=tau_val,
            allow_top2_fallback=False, special_ids=special_ids, batch_size=max(1, min(8, batch_size)),
        )
        m1 = _eval_routed_mcq_and_bleed(
            model, tok, bank.shards, eval_items, true_sids,
            ev_r1["routing"]["top1_idx"], ev_r1["routing"]["accepted"],
            batch_size=batch_size,
        )
        # L_ppl_ratio on prose gated by tau_shard
        prose_cache = bank.extract_query_cache(model, tok, prose_passages, pre_layer=None, batch_size=max(1, min(4, batch_size)))
        prose_sc = bank.score_shards_ktrain(prose_cache, mode=kt_mode, tau_shard=tau_val)
        nll_ratios: List[float] = []
        for pi, ptxt in enumerate(prose_passages):
            if prose_sc["accepted"][pi]:
                with mount_single_shard(model, bank.shards[int(prose_sc["top1_idx"][pi])]):
                    p_val = evaluate_perplexity(model, tok, [ptxt], batch_size=1)
                nll_ratios.append(p_val / max(base_ppl, 1e-6) if base_ppl > 0 else 1.0)
            else:
                nll_ratios.append(1.0)
        rst1 = measure_restore_diff(model, tok, probe_prompt, base_probe_logits)

        out["modes"][f"ktrain_top1_{kt_mode}"] = {
            **m1,
            "tau_info": tau_info,
            "egress_hit_rate_in_db": round(float(np.mean(ev_r1["final_hit"])), 4),
            "ood_abstain_rate": round(float(np.mean(~ood_r1["final_hit"])), 4),
            "ood_tau_reject_rate": round(float(np.mean(~ood_r1["routing"]["accepted"])), 4),
            "l_ppl_ratio": round(float(np.mean(nll_ratios)), 4) if nll_ratios else 1.0,
            "ktrain_ram_kb": bank.total_ktrain_kb(kt_mode),
            "total_fp16_kb": round(bank.total_fp16_kb() + bank.total_ktrain_kb(kt_mode), 2),
            "scan_ms_per_query": round(float(ev_r1["routing"]["scan_ms_per_query"]), 4),
            "ms_per_query": round(float(ev_r1["ms_per_query"]), 3),
            "restore_diff": round(rst1, 8),
        }

        # ktrain_top2_fallback
        ev_r2 = bank.route_with_egress_fallback(
            model, tok, ev_cache, mode=kt_mode, tau_shard=tau_val,
            allow_top2_fallback=True, special_ids=special_ids, batch_size=max(1, min(8, batch_size)),
        )
        ood_r2 = bank.route_with_egress_fallback(
            model, tok, ood_cache, mode=kt_mode, tau_shard=tau_val,
            allow_top2_fallback=True, special_ids=special_ids, batch_size=max(1, min(8, batch_size)),
        )
        fb_ok = [bool(ev_r2["final_hit"][i]) and (int(ev_r2["final_shard_idx"][i]) == int(true_sids[i])) for i in range(n_ev)]
        m2 = _eval_routed_mcq_and_bleed(
            model, tok, bank.shards, eval_items, true_sids,
            np.where(ev_r2["final_hit"], ev_r2["final_shard_idx"], -1),
            ev_r2["final_hit"],
            batch_size=batch_size,
        )
        rst2 = measure_restore_diff(model, tok, probe_prompt, base_probe_logits)
        out["modes"][f"ktrain_top2_fallback_{kt_mode}"] = {
            **m2,
            "top2_fallback_rate": round(float(np.mean(ev_r2["top2_used"])), 4),
            "final_correct_shard_hit_rate": round(float(np.mean(fb_ok)), 4),
            "ood_abstain_rate": round(float(np.mean(~ood_r2["final_hit"])), 4),
            "ktrain_ram_kb": bank.total_ktrain_kb(kt_mode),
            "ms_per_query": round(float(ev_r2["ms_per_query"]), 3),
            "restore_diff": round(rst2, 8),
        }

    return out


def run_exp19(args: argparse.Namespace) -> Dict[str, Any]:
    t_global = time.perf_counter()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    if args.smoke:
        k_grid = [2, 4]
        facts_per_shard = 4
        rank_gud = 2
        rank_down = 6  # exact iso-param: 3 * rank_gud == rank_down
        down_control_k = 4
        eval_per_shard = 2
        ood_n = 8
        index_scale_ns = [200, 500]
        epochs = 2
        eff_batch = 8
        micro_batch = 4
    else:
        k_grid = sorted(set(_parse_int_list(args.k_grid)))
        facts_per_shard = int(args.facts_per_shard)
        rank_gud = int(args.rank_gud)
        rank_down = int(args.rank_down)
        down_control_k = int(args.down_control_k)
        eval_per_shard = int(args.eval_per_shard)
        ood_n = int(args.ood_n)
        index_scale_ns = _parse_int_list(args.index_scale_ns)
        epochs = int(args.epochs)
        eff_batch = int(args.eff_batch)
        micro_batch = int(args.micro_batch)

    k_max = max(k_grid)
    k_grid_4a = [k for k in k_grid if k <= len(DISJOINT_RELATION_PAIRS)]
    if not k_grid_4a:
        k_grid_4a = [min(k_max, len(DISJOINT_RELATION_PAIRS))]
    k_max_4a = max(k_grid_4a)

    # Load model & tokenizer (or allow caller to inject via args._model / args._tok in unit tests!)
    if getattr(args, "_model", None) is not None and getattr(args, "_tok", None) is not None:
        model, tok = args._model, args._tok
    else:
        model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype, device=args.device)
    model.eval()
    dims = get_model_dims(model)
    n_layers = int(dims["num_layers"])
    d_model = int(dims["hidden_size"])
    d_ff = int(dims["intermediate_size"])
    mid_layers = _default_mid_layers(n_layers) if n_layers >= 6 else list(range(max(0, n_layers // 3), max(1, n_layers - 1)))
    special_ids = get_special_token_ids(tok, vocab_size=int(getattr(model.config, "vocab_size", 32000)))

    bench = build_all_benchmarks()
    prose_passages = list(bench["L_eval"][: (4 if args.smoke else 12)])
    anchor_texts = list(bench["L_cal"][: (4 if args.smoke else 16)]) + [it.prompt for it in bench["R_cal"][: (4 if args.smoke else 16)]]
    f_cal_items = list(bench["F_cal"][: (4 if args.smoke else 16)])
    base_ppl = evaluate_perplexity(model, tok, prose_passages, batch_size=max(1, min(4, micro_batch)))
    probe_prompt = prose_passages[0]
    base_probe_logits = _baseline_probe_logits(model, tok, probe_prompt)

    # Generate strictly disjoint entity pools across 4A, 4B, CAL_NULL, OOD, CAL_OOD
    ents_per_shard = max(1, math.ceil(facts_per_shard / 2.0))
    n_4a_ents = k_max_4a * ents_per_shard
    n_4b_ents = k_max * ents_per_shard
    n_cal_null_ents = 6 if args.smoke else 24
    n_ood_ents = max(8, ood_n)
    n_cal_ood_ents = max(8, ood_n)
    all_ents = _generate_unique_entities_64k(n_4a_ents + n_4b_ents + n_cal_null_ents + n_ood_ents + n_cal_ood_ents, seed=int(args.seed))
    cursor = 0
    ents_4a = all_ents[cursor : cursor + n_4a_ents]; cursor += n_4a_ents
    ents_4b = all_ents[cursor : cursor + n_4b_ents]; cursor += n_4b_ents
    cal_null_ents = all_ents[cursor : cursor + n_cal_null_ents]; cursor += n_cal_null_ents
    ood_ents = all_ents[cursor : cursor + n_ood_ents]; cursor += n_ood_ents
    cal_ood_ents = all_ents[cursor : cursor + n_cal_ood_ents]; cursor += n_cal_ood_ents

    vocab = _select_value_pool(tok, 256, seed=int(args.seed))
    ood_prompts = _make_ood_prompts(ood_ents, OVERLAP_RELATIONS, ood_n)
    cal_ood_prompts = _make_ood_prompts(cal_ood_ents, OVERLAP_RELATIONS, ood_n)

    cal_null_anchors = _make_ood_prompts(cal_null_ents, OVERLAP_RELATIONS, max(4, len(cal_null_ents) * 2))
    null_anchor_texts = cal_null_anchors[: (4 if args.smoke else 16)]

    # Build fact pools for Regime 4A and Regime 4B
    disjoint_facts_map: Dict[int, List[AtomicFact]] = {}
    for sid in range(k_max_4a):
        s_ents = ents_4a[sid * ents_per_shard : (sid + 1) * ents_per_shard]
        disjoint_facts_map[sid] = _make_shard_facts(
            s_ents, DISJOINT_RELATION_PAIRS[sid], vocab,
            world=f"4a_s{sid}", n_facts=facts_per_shard, seed=int(args.seed) + 100 + sid,
        )

    overlap_facts_map: Dict[int, List[AtomicFact]] = {}
    for sid in range(k_max):
        s_ents = ents_4b[sid * ents_per_shard : (sid + 1) * ents_per_shard]
        overlap_facts_map[sid] = _make_shard_facts(
            s_ents, OVERLAP_RELATIONS, vocab,
            world=f"4b_s{sid}", n_facts=facts_per_shard, seed=int(args.seed) + 500 + sid,
        )

    # Strict zero-overlap audit
    all_4a_ood = _make_ood_prompts(ood_ents, DISJOINT_RELATION_PAIRS[0], ood_n)
    audit = assert_zero_overlap(
        disjoint_shards=disjoint_facts_map,
        overlap_shards=overlap_facts_map,
        cal_null_ents=cal_null_ents,
        ood_ents=ood_ents,
        ood_prompts=list(ood_prompts) + list(all_4a_ood),
    )
    assert audit["all_clean"], f"Zero-overlap audit failed: {audit['issues']}"

    # Primary architecture settings
    primary_arch = str(args.arch)
    primary_rank = rank_gud if primary_arch == "gate_up_down" else rank_down
    primary_key_dim = d_ff if primary_arch == "down_only" else d_model
    jl_primary = make_jl_matrix(primary_key_dim, proj_dim=64, seed=int(args.seed))
    jl_down = make_jl_matrix(d_ff, proj_dim=64, seed=int(args.seed))
    train_bs = max(1, min(int(eff_batch), int(micro_batch)))
    lr_main = 2.5e-3

    # ------------------------------------------------------------------
    # Regime 4A — Disjoint-Schema Shards (K in k_grid_4a)
    # ------------------------------------------------------------------
    shards_4a: List[ShardEntry] = []
    for sid in range(k_max_4a):
        rel_pair = DISJOINT_RELATION_PAIRS[sid]
        neg_rels = [r for j in range(k_max_4a) if j != sid for r in DISJOINT_RELATION_PAIRS[j]]
        kn_neg = build_known_ent_cal_neg_anchors(disjoint_facts_map[sid][: (2 if args.smoke else 16)])
        sh = _compile_shard(
            model, tok, sid, f"4a_s{sid}_{rel_pair[0]}_{rel_pair[1]}",
            disjoint_facts_map[sid], rel_pair, mid_layers,
            anchor_texts, null_anchor_texts, cal_null_anchors, kn_neg, f_cal_items,
            arch=primary_arch, rank=primary_rank, epochs=epochs, lr=lr_main, kl_weight=2.5,
            batch_size=train_bs, jl_mat=jl_primary, seed=int(args.seed) + 1000 + sid,
            fit_g_rel=True, cal_null_ents=cal_null_ents, neg_relations=neg_rels, bench=bench,
        )
        shards_4a.append(sh)

    regime_4a_results: List[Dict[str, Any]] = []
    for k_val in k_grid_4a:
        bank_4a = ShardedCartridgeBank(shards_4a[:k_val], jl_mat=jl_primary)
        sub_facts = [disjoint_facts_map[i] for i in range(k_val)]
        ev_items, ev_prompts, true_sids = _select_eval_subset(sub_facts, eval_per_shard)
        ood_4a_prompts = [
            wrap_qa(f"What is the {DISJOINT_RELATION_PAIRS[i % k_val][i % 2]} of {ood_ents[i % len(ood_ents)]}?")
            for i in range(ood_n)
        ]
        ev_cache = bank_4a.extract_query_cache(model, tok, ev_prompts, key_layers=[], batch_size=train_bs)
        ood_cache = bank_4a.extract_query_cache(model, tok, ood_4a_prompts, key_layers=[], batch_size=train_bs)
        r_ev = bank_4a.route_g_rel_disjoint(ev_cache)
        r_ood = bank_4a.route_g_rel_disjoint(ood_cache)
        m_ev = _eval_routed_mcq_and_bleed(
            model, tok, bank_4a.shards, ev_items, true_sids,
            r_ev["top1_idx"], r_ev["accepted"], batch_size=train_bs,
        )
        prose_cache = bank_4a.extract_query_cache(model, tok, prose_passages, key_layers=[], batch_size=max(1, min(4, train_bs)))
        r_prose = bank_4a.route_g_rel_disjoint(prose_cache)
        ppl_ratios: List[float] = []
        for pi, ptxt in enumerate(prose_passages):
            if r_prose["accepted"][pi]:
                with mount_single_shard(model, bank_4a.shards[int(r_prose["top1_idx"][pi])]):
                    pv = evaluate_perplexity(model, tok, [ptxt], batch_size=1)
                ppl_ratios.append(pv / max(base_ppl, 1e-6) if base_ppl > 0 else 1.0)
            else:
                ppl_ratios.append(1.0)
        rst = measure_restore_diff(model, tok, probe_prompt, base_probe_logits)
        regime_4a_results.append({
            "k": k_val,
            "n_facts_total": int(sum(s.n_facts for s in bank_4a.shards)),
            **m_ev,
            "ood_abstain_rate": round(float(np.mean(~r_ood["accepted"])), 4),
            "l_ppl_ratio": round(float(np.mean(ppl_ratios)), 4) if ppl_ratios else 1.0,
            "ms_per_query": round((ev_cache.extract_sec * 1000.0) / max(1, len(ev_items)), 3),
            "fp16_kb_total": bank_4a.total_fp16_kb(),
            "restore_diff": round(rst, 8),
        })

    # ------------------------------------------------------------------
    # Regime 4B — Overlapping-Schema Shards (compile max(k_grid) ONCE!)
    # ------------------------------------------------------------------
    shards_4b: List[ShardEntry] = []
    for sid in range(k_max):
        kn_neg = build_known_ent_cal_neg_anchors(overlap_facts_map[sid][: (2 if args.smoke else 16)])
        sh = _compile_shard(
            model, tok, sid, f"4b_s{sid}",
            overlap_facts_map[sid], OVERLAP_RELATIONS, mid_layers,
            anchor_texts, null_anchor_texts, cal_null_anchors, kn_neg, f_cal_items,
            arch=primary_arch, rank=primary_rank, epochs=epochs, lr=lr_main, kl_weight=2.5,
            batch_size=train_bs, jl_mat=jl_primary, seed=int(args.seed) + 2000 + sid,
            fit_g_rel=False,
        )
        shards_4b.append(sh)

    regime_4b_results: List[Dict[str, Any]] = []
    for k_val in k_grid:
        bank_4b = ShardedCartridgeBank(shards_4b[:k_val], jl_mat=jl_primary)
        sub_facts = [overlap_facts_map[i] for i in range(k_val)]
        res_k = _evaluate_overlap_k(
            model, tok, bank_4b, sub_facts,
            ood_prompts=ood_prompts, cal_ood_prompts=cal_ood_prompts,
            prose_passages=prose_passages, base_ppl=base_ppl,
            probe_prompt=probe_prompt, base_probe_logits=base_probe_logits,
            eval_per_shard=eval_per_shard, special_ids=special_ids, batch_size=train_bs,
        )
        regime_4b_results.append(res_k)

    # Iso-parameter down_only control at K = min(down_control_k, k_max)
    k_ctrl = min(int(down_control_k), k_max)
    shards_down_ctrl: List[ShardEntry] = []
    for sid in range(k_ctrl):
        kn_neg = build_known_ent_cal_neg_anchors(overlap_facts_map[sid][: (2 if args.smoke else 16)])
        sh_d = _compile_shard(
            model, tok, sid, f"4b_down_s{sid}",
            overlap_facts_map[sid], OVERLAP_RELATIONS, mid_layers,
            anchor_texts, null_anchor_texts, cal_null_anchors, kn_neg, f_cal_items,
            arch="down_only", rank=rank_down, epochs=epochs, lr=lr_main, kl_weight=2.5,
            batch_size=train_bs, jl_mat=jl_down, seed=int(args.seed) + 3000 + sid,
            fit_g_rel=False,
        )
        shards_down_ctrl.append(sh_d)
    bank_down = ShardedCartridgeBank(shards_down_ctrl, jl_mat=jl_down)
    down_ctrl_eval = _evaluate_overlap_k(
        model, tok, bank_down, [overlap_facts_map[i] for i in range(k_ctrl)],
        ood_prompts=ood_prompts, cal_ood_prompts=cal_ood_prompts,
        prose_passages=prose_passages, base_ppl=base_ppl,
        probe_prompt=probe_prompt, base_probe_logits=base_probe_logits,
        eval_per_shard=eval_per_shard, special_ids=special_ids, batch_size=train_bs,
    )
    iso_n_params_gud = int(shards_4b[0].cartridge.metadata["n_params_lowrank"]) if primary_arch == "gate_up_down" else None
    iso_n_params_down = int(shards_down_ctrl[0].cartridge.metadata["n_params_lowrank"])
    down_ctrl_eval["iso_param_check"] = {
        "rank_gud": rank_gud,
        "rank_down": rank_down,
        "n_params_gud_per_shard": iso_n_params_gud,
        "n_params_down_per_shard": iso_n_params_down,
        "exact_match": (iso_n_params_gud == iso_n_params_down) if iso_n_params_gud is not None else None,
    }

    # ------------------------------------------------------------------
    # Regime 4C — Single-Fact Revocation Benchmark (at K = k_max)
    # ------------------------------------------------------------------
    target_fact = overlap_facts_map[0][0]
    target_fid = f"{target_fact.entity}:{target_fact.relation}"
    kn_neg_s0 = build_known_ent_cal_neg_anchors(overlap_facts_map[0][: (2 if args.smoke else 16)])
    revoked_s0, recompile_shard_sec = revoke_single_fact_in_shard(
        model, tok, shards_4b[0], target_fid, overlap_facts_map[0],
        mid_layers, anchor_texts,
        null_anchor_texts=null_anchor_texts,
        arch=primary_arch, rank=primary_rank, epochs=epochs, lr=lr_main, kl_weight=2.5,
        batch_size=train_bs, jl_mat=jl_primary,
        fit_egress=True, cal_null_anchors=cal_null_anchors,
        known_ent_neg_anchors=kn_neg_s0, f_cal_items=f_cal_items,
        seed=int(args.seed) + 4000,
    )
    bank_revoked = ShardedCartridgeBank([revoked_s0] + shards_4b[1:], jl_mat=jl_primary)
    # Reuse calibrated tau_shard from k_max
    kmax_entry = next(r for r in regime_4b_results if r["k"] == k_max)
    tau_rev = float(kmax_entry["modes"]["ktrain_top1_fp32"]["tau_info"]["tau_shard"])
    bank_revoked.tau_shard_by_mode["fp32"] = tau_rev

    # Evaluate deleted fact before & after
    del_mcq = _facts_to_mcq([target_fact], prefix="del", split="eval")
    del_prompts = [it.prompt for it in del_mcq]
    with mount_single_shard(model, shards_4b[0]):
        del_pre_mcq = float(evaluate_mcq(model, tok, del_mcq, batch_size=1)["acc"])
    with mount_single_shard(model, revoked_s0):
        del_post_mcq = float(evaluate_mcq(model, tok, del_mcq, batch_size=1)["acc"])
    del_cache = bank_revoked.extract_query_cache(model, tok, del_prompts, pre_layer=None, batch_size=1)
    del_route = bank_revoked.route_with_egress_fallback(
        model, tok, del_cache, mode="fp32", tau_shard=tau_rev,
        allow_top2_fallback=False, special_ids=special_ids, batch_size=1,
    )
    same_shard_mcq_items = _facts_to_mcq(overlap_facts_map[0][1 : max(2, eval_per_shard)], prefix="same_unt", split="eval")
    with mount_single_shard(model, revoked_s0):
        same_shard_mcq = float(evaluate_mcq(model, tok, same_shard_mcq_items, batch_size=train_bs)["acc"])
    other_items, other_prompts, other_sids = _select_eval_subset([overlap_facts_map[i] for i in range(1, k_max)], max(1, eval_per_shard // 2))
    other_true_abs = [s + 1 for s in other_sids]
    other_cache = bank_revoked.extract_query_cache(model, tok, other_prompts, pre_layer=None, batch_size=train_bs)
    other_sc = bank_revoked.score_shards_ktrain(other_cache, mode="fp32", tau_shard=tau_rev)
    other_m = _eval_routed_mcq_and_bleed(
        model, tok, bank_revoked.shards, other_items, other_true_abs,
        other_sc["top1_idx"], other_sc["accepted"], batch_size=train_bs,
    )

    # Monolithic compile baseline (N = K * facts_per_shard)
    all_overlap_facts = [f for sid in range(k_max) for f in overlap_facts_map[sid]]
    t_mono = time.perf_counter()
    _mono_cart = build_value_masked_kl_mlp_db(
        model, tok, all_overlap_facts,
        db_layers=mid_layers, anchor_texts=anchor_texts, null_anchor_texts=null_anchor_texts,
        name="mono_full", arch=primary_arch, rank=primary_rank,
        epochs=epochs, lr=lr_main, kl_weight=2.5, batch_size=train_bs, seed=int(args.seed) + 4100,
    )
    mono_compile_sec = time.perf_counter() - t_mono

    # BM25 instant delete baseline
    bm25 = BM25Index()
    docs = [
        FactDocument(
            fact_id=f"{f.entity}:{f.relation}",
            entity=f.entity,
            relation=f.relation,
            value=f.value,
            text=f.paraphrases[0],
        )
        for f in all_overlap_facts
    ]
    bm25.build(docs)
    bm25_del_ms = bm25.delete_fact(target_fid)
    bm25_post_hits = [d.fact_id for d, _sc in bm25.query(del_prompts[0], top_k=3)]

    regime_4c = {
        "k": k_max,
        "deleted_fact_id": target_fid,
        "sharded_recompile_sec": round(recompile_shard_sec, 4),
        "monolithic_compile_sec": round(mono_compile_sec, 4),
        "speedup_vs_monolithic": round(mono_compile_sec / max(recompile_shard_sec, 1e-6), 2),
        "bm25_delete_ms": round(bm25_del_ms, 4),
        "bm25_deleted_absent_from_top3": bool(target_fid not in bm25_post_hits),
        "deleted_fact_pre_mcq": round(del_pre_mcq, 4),
        "deleted_fact_post_mcq": round(del_post_mcq, 4),
        "deleted_fact_abstain_rate": round(float(np.mean(~del_route["final_hit"])), 4),
        "deleted_fact_tau_reject_rate": round(float(np.mean(~del_route["routing"]["accepted"])), 4),
        "untouched_same_shard_mcq": round(same_shard_mcq, 4),
        "untouched_other_shards_mcq": other_m["mcq_acc_all"],
        "untouched_other_shards_routing_acc": other_m["top1_routing_acc"],
        "untouched_shards_byte_identical": all(bank_revoked.shards[i] is shards_4b[i] for i in range(1, k_max)),
        "restore_diff": round(measure_restore_diff(model, tok, probe_prompt, base_probe_logits), 8),
    }

    # ------------------------------------------------------------------
    # Regime 4D — High-N K_train Index Scan Benchmark
    # ------------------------------------------------------------------
    regime_4d = benchmark_ktrain_index_scaling(
        n_vectors_list=index_scale_ns,
        key_dim=primary_key_dim,
        n_shards=max(16, k_max),
        n_queries=(32 if args.smoke else 256),
        seed=int(args.seed),
    )

    report: Dict[str, Any] = {
        "experiment": "exp19_sharded_multicartridge",
        "tag": str(args.tag),
        "model": str(args.model),
        "smoke": bool(args.smoke),
        "config": {
            "seed": int(args.seed),
            "k_grid": k_grid,
            "k_grid_4a": k_grid_4a,
            "facts_per_shard": facts_per_shard,
            "arch": primary_arch,
            "rank_gud": rank_gud,
            "rank_down": rank_down,
            "down_control_k": k_ctrl,
            "mid_layers": mid_layers,
            "d_model": d_model,
            "d_ff": d_ff,
            "primary_key_dim": primary_key_dim,
            "eval_per_shard": eval_per_shard,
            "ood_n": ood_n,
            "eff_batch": eff_batch,
            "micro_batch": micro_batch,
            "epochs": epochs,
            "base_ppl": round(float(base_ppl), 4),
        },
        "zero_overlap_audit": audit,
        "regime_4a_disjoint_schema": regime_4a_results,
        "regime_4b_overlapping_schema": regime_4b_results,
        "regime_4b_down_only_control": down_ctrl_eval,
        "regime_4c_single_fact_revocation": regime_4c,
        "regime_4d_ktrain_index_scaling": regime_4d,
        "runtime_sec": round(time.perf_counter() - t_global, 3),
    }

    bad_finite = _count_bad_finite(report)
    report["bad_finite"] = bad_finite
    assert bad_finite == 0, f"Found {bad_finite} non-finite values in exp19 report!"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"exp19_sharded_multicartridge_{args.tag}.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp 19: Multi-Cartridge Sharded Routing, Interference & Revocation")
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--tag", type=str, default="qwen05b")
    p.add_argument("--dtype", type=str, default="float16")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--k-grid", type=str, default="2,4,8,16")
    p.add_argument("--facts-per-shard", type=int, default=100)
    p.add_argument("--arch", type=str, default="gate_up_down", choices=("gate_up_down", "down_only"))
    p.add_argument("--rank-gud", type=int, default=6)
    p.add_argument("--rank-down", type=int, default=18)
    p.add_argument("--down-control-k", type=int, default=8)
    p.add_argument("--eval-per-shard", type=int, default=8)
    p.add_argument("--ood-n", type=int, default=48)
    p.add_argument("--index-scale-ns", type=str, default="10000,50000,100000")
    p.add_argument("--eff-batch", type=int, default=32)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--out-dir", type=str, default="reports")
    p.add_argument("--smoke", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_exp19(args)
    print(json.dumps({
        "saved": str(Path(args.out_dir) / f"exp19_sharded_multicartridge_{args.tag}.json"),
        "bad_finite": report["bad_finite"],
        "all_clean": report["zero_overlap_audit"]["all_clean"],
        "runtime_sec": report["runtime_sec"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
