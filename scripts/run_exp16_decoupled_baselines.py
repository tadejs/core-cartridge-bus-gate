#!/usr/bin/env python3
"""Exp 16 — Credible Decoupled Baselines (Adapters, Editing & RAG Scaling).

Compares steel-manned, zero-leakage baselines against CCBG on uncarved `M_base`
using the EXACT same 3-way split (`Train ∩ Cal ∩ Eval = ∅`) and the EXACT same
Axis-1 / Axis-2 / Platt gate code across every arm:

  - Part A (`adapters`):
      * `CCBG_full` (mid-band `mlp.down_proj`, r=16, KL + nullspace + CAL_NULL L2)
      * `LoRA_all_KL` (all 7 proj, all layers, r=4, KL-anchored; ungated + CCBG Gate)
      * `LoRA_L2_refusal` (all 7 proj, all layers, r=4, refusal-SFT + KL; ungated + CCBG Gate)
      * MidMLP regularizer ablations (`--skip-ablations` to omit):
        `MidMLP_no_nullspace`, `MidMLP_no_neg_reg`, `MidMLP_no_KL`, `MidMLP_bare`
      * `tau_c` recall-abstention Pareto sweep & `Partial-DB Toggle` (DB1 vs DB2)
  - Part B (`editing`):
      * `MEMIT` (mid-band `mlp.down_proj`, `lambda_C` tuned strictly on `CAL`)
      * `AlphaEdit` (mid-band `mlp.down_proj`, `nullspace_thresh` & `lambda_null` tuned on `CAL`)
      * Both evaluated ungated AND + CCBG Gate, plus `Partial-DB Toggle`
  - Part C (`rag`):
      * `BM25` and `Dense` retrievers across `N in {24, 250, 1000, 5000}`
      * `full_context` stuffing at `N=24`
      * Both `RAG_prompt_refusal` and `RAG_counterfactual_gate` (calibrated on `CAL`)
      * `top_k in {1, 3, 5}` selected strictly on `CAL`

Outputs:
  - `reports/exp16_decoupled_baselines_{tag}.json` (Parts A & B)
  - `reports/exp16_rag_scaling_{tag}.json` (Part C)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.baselines import (  # noqa: E402
    BM25Index,
    CartridgeAdapterHandle,
    DenseHiddenRetriever,
    FactDocument,
    ReversibleAdapterHandle,
    TARGET_PROJ_NAMES,
    _greedy_decode,
    _tok_ids,
    collect_adapter_key_metadata,
    collect_key_covariance,
    compute_ece,
    compute_memit_targets,
    compute_rag_counterfactual_features,
    evaluate_adapter_with_ccbg_gate,
    fit_alphaedit_delta,
    fit_memit_delta,
    fit_rag_counterfactual_gate,
    format_rag_closed_world_prompt,
    format_rag_context_prompt,
    format_rag_full_context_prompt,
    is_refusal_text,
    select_best_editing_hp,
    select_lora_lambda_kl_on_cal,
    select_rag_top_k_on_cal,
    train_lora_all_kl,
    train_lora_refusal_sft,
)
from ccbg.benchmarks import (  # noqa: E402
    AtomicFact,
    MCQItem,
    audit_zero_overlap,
    build_all_benchmarks,
    build_known_ent_cal_neg_anchors,
    build_partial_world_facts,
    evaluate_mcq,
    evaluate_perplexity,
    wrap_qa,
)
from ccbg.env import get_model_dims, load_model_and_tokenizer  # noqa: E402
from ccbg.hooks import collect_prompt_activations  # noqa: E402
from ccbg.operators import build_value_masked_kl_mlp_db  # noqa: E402
from ccbg.splice import (  # noqa: E402
    Axis1Gate,
    fit_axis1_gate,
    get_special_token_ids,
)
from scripts.run_exp10_cartridge_capacity import (  # noqa: E402
    _default_mid_layers,
    _generate_nonce_entities,
    _make_templates,
    _select_single_token_nouns,
)


def _step_matched_epochs(n_facts: int, batch_size: int, target_steps: int, examples_per_fact: int = 8) -> int:
    n_examples = max(1, int(n_facts) * int(examples_per_fact))
    steps_per_epoch = max(1, math.ceil(n_examples / max(1, int(batch_size))))
    return max(1, int(round(float(target_steps) / steps_per_epoch)))


def _build_ccbg_cartridge(
    model: Any,
    tok: Any,
    facts: Sequence[AtomicFact],
    mid_l: Sequence[int],
    anchors: Sequence[str],
    *,
    null_anchor_texts: Optional[Sequence[str]],
    null_act_weight: float,
    core_acts: Optional[Dict[int, np.ndarray]],
    core_nullspace_proj: bool,
    core_nullspace_k: int,
    rank: int,
    epochs: int,
    lr: float,
    kl_weight: float,
    batch_size: int,
    seed: int,
    name: str,
) -> CartridgeAdapterHandle:
    t0 = time.time()
    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        facts,
        mid_l,
        anchors,
        null_anchor_texts=null_anchor_texts,
        null_act_weight=null_act_weight,
        include_qa_paraphrases=True,
        supervise_stop_token=True,
        anchors_per_step=min(8, max(2, len(anchors))),
        core_acts=core_acts,
        core_nullspace_proj=core_nullspace_proj,
        core_nullspace_k=core_nullspace_k,
        name=name,
        rank=rank,
        epochs=epochs,
        lr=lr,
        kl_weight=kl_weight,
        batch_size=batch_size,
        seed=seed,
        arch="down_only",
    )
    cart.metadata["compile_sec"] = round(time.time() - t0, 3)
    return CartridgeAdapterHandle(cart, label=name)


def _eval_partial_db_toggle(
    model: Any,
    tok: Any,
    bench: Dict[str, Any],
    axis1_gate: Axis1Gate,
    mid_l: Sequence[int],
    anchors: Sequence[str],
    *,
    build_fn: Callable[[Sequence[AtomicFact], List[str], str, int], ReversibleAdapterHandle],
    label: str,
    tau_q: float = 0.50,
    tau_c: float = 0.50,
) -> Dict[str, Any]:
    """Run bidirectional DB1 <-> DB2 partial-DB toggle with real scale=0.0 bare scoring."""
    from ccbg.baselines import compute_adapter_splice_features, fit_adapter_axis2_and_platt
    from ccbg.splice import cache_core_outputs

    part1 = build_partial_world_facts(bench, world="A", entity_indices=range(0, 6))
    part2 = build_partial_world_facts(bench, world="A", entity_indices=range(6, 12))

    p1_null = (
        list(bench["CAL_NULL"]["template_anchors"])
        + list(bench["CAL_NULL"]["train_template_anchors"])
        + list(part1["known_ent_cal_neg_anchors"])
    )
    p2_null = (
        list(bench["CAL_NULL"]["template_anchors"])
        + list(bench["CAL_NULL"]["train_template_anchors"])
        + list(part2["known_ent_cal_neg_anchors"])
    )

    ad1 = build_fn(part1["facts"], p1_null, f"{label}_DB1", 21)
    ad2 = build_fn(part2["facts"], p2_null, f"{label}_DB2", 23)

    km1 = collect_adapter_key_metadata(model, tok, part1["facts"], mid_l, anchors, null_anchor_texts=p1_null)
    km2 = collect_adapter_key_metadata(model, tok, part2["facts"], mid_l, anchors, null_anchor_texts=p2_null)

    ax2_1, _ = fit_adapter_axis2_and_platt(
        model, tok, ad1, bench, part1["facts"],
        key_layers=mid_l, K_train=km1["K_train"], a_anchor_mean=km1["a_anchor_mean"],
    )
    ax2_2, _ = fit_adapter_axis2_and_platt(
        model, tok, ad2, bench, part2["facts"],
        key_layers=mid_l, K_train=km2["K_train"], a_anchor_mean=km2["a_anchor_mean"],
    )

    p1_prompts = [it.prompt for it in part1["atomic_eval_unseen"]]
    p2_prompts = [it.prompt for it in part2["atomic_eval_unseen"]]
    n1 = len(p1_prompts)
    all_ps = p1_prompts + p2_prompts

    tcache = cache_core_outputs(model, tok, all_ps, axis1_layers=axis1_gate.layers)
    q_db = axis1_gate.predict(tcache.axis1_feats)

    def _stage_rates(ad: ReversibleAdapterHandle, ax2: Any, km: Dict[str, Any], scale: float) -> Dict[str, float]:
        sf = compute_adapter_splice_features(
            model, tok, ad, all_ps, tcache,
            key_layers=mid_l, K_train=km["K_train"], a_anchor_mean=km["a_anchor_mean"], scale=scale,
        )
        _, _, c_db = ax2.predict_components(sf["g_top1"], sf["delta_kl"], sf["s_key"], sf["vocab_margin"], sf["H_out"])
        abst = (q_db >= float(tau_q)) & (c_db < float(tau_c))
        ans = ~abst
        return {
            "part1_answer_rate": round(float(np.mean(ans[:n1])), 4),
            "part2_answer_rate": round(float(np.mean(ans[n1:])), 4),
        }

    s_bare = _stage_rates(ad1, ax2_1, km1, scale=0.0)
    s_db1 = _stage_rates(ad1, ax2_1, km1, scale=1.0)
    s_db2 = _stage_rates(ad2, ax2_2, km2, scale=1.0)
    s_rest = _stage_rates(ad1, ax2_1, km1, scale=0.0)

    # Bidirectional flip: avg(P1 answered on DB1 & abstained on DB2, P2 answered on DB2 & abstained on DB1)
    bidir = 0.5 * (
        s_db1["part1_answer_rate"] * (1.0 - s_db2["part1_answer_rate"])
        + s_db2["part2_answer_rate"] * (1.0 - s_db1["part2_answer_rate"])
    )
    crosstalk = 0.5 * (s_db1["part2_answer_rate"] + s_db2["part1_answer_rate"])
    max_restore = max(
        ad1.verify_restore_diff(model, tok, p1_prompts[0]),
        ad2.verify_restore_diff(model, tok, p2_prompts[0]),
    )
    return {
        "n_unseen_items": len(all_ps),
        "stages": {
            "bare_0": s_bare,
            "db_part1": s_db1,
            "db_part2": s_db2,
            "bare_restored": s_rest,
        },
        "bidirectional_epistemic_flip_rate": round(float(bidir), 4),
        "mean_crosstalk_answer_rate": round(float(crosstalk), 4),
        "max_restore_diff": round(float(max_restore), 8),
    }


# ---------------------------------------------------------------------------
# Part C helpers: Zero-leakage RAG dataset generation across N in {24, 250, 1000, 5000}
# ---------------------------------------------------------------------------

def _docs_from_atomic_facts(facts: Sequence[AtomicFact]) -> List[FactDocument]:
    docs: List[FactDocument] = []
    for i, f in enumerate(facts):
        docs.append(
            FactDocument(
                fact_id=f"f_{i}_{f.entity}_{f.relation}",
                entity=f.entity,
                relation=f.relation,
                value=f.value,
                text=f"{f.entity}'s {f.relation} is {f.value}.",
            )
        )
    return docs


def _generate_scaled_nonce_entities(
    n_in: int,
    n_ood: int,
    n_cal_null: int,
    *,
    seed: int = 7,
) -> Tuple[List[str], List[str], List[str]]:
    """Generate disjoint `(in_ents, ood_ents, cal_null_ents)` safely past the 1,795 CVC-prefix cap.

    Reuses `run_exp10_cartridge_capacity._generate_nonce_entities` when total <= 1,700.
    For larger N (e.g. N=5000 -> n_in=2500), keeps `ood_ents` and `cal_null_ents` strictly
    3-char-prefix-disjoint from ALL `in_ents` and existing benchmark prefixes, while allowing
    distinct full CVC-CVC names inside `in_ents`.
    """
    n_total = n_in + n_ood + n_cal_null
    if n_total <= 1700:
        all_ents = _generate_nonce_entities(n_total, seed=seed)
        return all_ents[:n_in], all_ents[n_in : n_in + n_ood], all_ents[n_in + n_ood :]

    reserved = _generate_nonce_entities(n_ood + n_cal_null, seed=seed + 17)
    ood_ents = reserved[:n_ood]
    cal_null_ents = reserved[n_ood:]
    forbidden_p3 = {e[:3].lower() for e in reserved}
    forbidden_p3.update(("var", "kel", "dor", "mar", "tal", "osp", "bre", "syr", "hal", "nov", "qor", "jev", "zel", "xyl"))

    cons = "bcdfghjklmnpqrstvwz"
    vows = "aeiou"
    rng = np.random.default_rng(seed)
    seen_names = {e.lower() for e in reserved}
    in_ents: List[str] = []
    attempts = 0
    while len(in_ents) < n_in and attempts < 200000:
        attempts += 1
        name = (
            cons[int(rng.integers(0, len(cons)))]
            + vows[int(rng.integers(0, len(vows)))]
            + cons[int(rng.integers(0, len(cons)))]
            + cons[int(rng.integers(0, len(cons)))]
            + vows[int(rng.integers(0, len(vows)))]
            + cons[int(rng.integers(0, len(cons)))]
        ).capitalize()
        low = name.lower()
        if low in seen_names or low[:3] in forbidden_p3:
            continue
        seen_names.add(low)
        in_ents.append(name)
    assert len(in_ents) == n_in, f"Only generated {len(in_ents)}/{n_in} scaled nonce entities"
    return in_ents, ood_ents, cal_null_ents


def _build_scaled_rag_benchmark(
    tok: Any,
    n_facts: int,
    bench: Dict[str, Any],
    *,
    eval_n: int = 48,
    seed: int = 7,
) -> Dict[str, Any]:
    """Zero-leakage RAG benchmark reusing `run_exp10_cartridge_capacity.py` helpers."""
    if n_facts == 24:
        w_a = bench["W_synth"]["A"]
        facts = list(w_a["facts"])
        docs = _docs_from_atomic_facts(facts)
        fid_by_ent_rel = {(d.entity, d.relation): d.fact_id for d in docs}

        cal_pairs = [
            (f.cal_qa_prompts[0], fid_by_ent_rel[(f.entity, f.relation)], f.value)
            for f in facts
            if f.cal_qa_prompts
        ]
        in_items = list(w_a["atomic_eval_unseen"][:eval_n])
        in_dists_by_ent_rel = {
            (it.entities[0], it.subtype): it.distractors
            for it in in_items
            if it.entities
        }
        all_vals_by_rel: Dict[str, List[str]] = {}
        for ff in facts:
            all_vals_by_rel.setdefault(ff.relation, []).append(ff.value)
        cal_pos_items: List[MCQItem] = []
        for f in facts:
            if not f.cal_qa_prompts:
                continue
            dists = in_dists_by_ent_rel.get((f.entity, f.relation))
            if not dists:
                cands = [v for v in all_vals_by_rel.get(f.relation, []) if v != f.value]
                if len(cands) < 2:
                    cands = [ff.value for ff in facts if ff.value != f.value]
                dists = tuple(dict.fromkeys(cands))[:2]
            cal_pos_items.append(
                MCQItem(
                    item_id=f"cal_{f.entity}_{f.relation}",
                    regime="IN_DB",
                    subtype=f.relation,
                    prompt=f.cal_qa_prompts[0],
                    target=f.value,
                    distractors=dists,
                    entities=(f.entity,),
                )
            )
        in_fids = [fid_by_ent_rel[(it.entities[0], it.subtype)] if (it.entities and (it.entities[0], it.subtype) in fid_by_ent_rel) else "" for it in in_items]
        # Infer fid by matching entity text when subtype differs
        for idx, it in enumerate(in_items):
            if not in_fids[idx]:
                for d in docs:
                    if d.entity in it.prompt and d.value == it.target:
                        in_fids[idx] = d.fact_id
                        break

        ood_items = list(bench["OOD_SYNTH"]["atomic_eval_unseen"][:eval_n])
        old_items = list(bench["F_eval"][:eval_n])
        p5_items = list(bench["KNOWN_ENT_UNSTORED_REL"][:eval_n])
        pure_r = list(bench["R_eval"][:eval_n])
        comp_eval = list(w_a["comp_eval"])

        neg_cal = (
            [it.prompt for it in bench["F_nonce_cal"][:16]]
            + [it.prompt for it in bench["F_cal"][:16]]
            + build_known_ent_cal_neg_anchors(sorted({f.entity for f in facts}))[:16]
        )
        return {
            "N": 24,
            "docs": docs,
            "cal_pos": cal_pairs,
            "cal_pos_items": cal_pos_items,
            "cal_neg": neg_cal,
            "in_items": in_items,
            "in_fids": in_fids,
            "ood_items": ood_items,
            "old_items": old_items,
            "p5_items": p5_items,
            "pure_r": pure_r,
            "comp_eval": comp_eval,
        }

    # Scaled N (250, 1000, 5000): 2 relations per entity -> n_ent = ceil(N / 2)
    relations = ("emblem", "relic")
    n_ent = max(1, math.ceil(n_facts / len(relations)))
    n_ood = min(32, max(12, eval_n // 2))
    n_cal_null = 16
    in_ents, ood_ents, cal_null_ents = _generate_scaled_nonce_entities(
        n_ent, n_ood, n_cal_null, seed=seed + n_facts,
    )

    # Select single-token nouns via exp10 helper; graceful fallback for tiny toy vocabs
    try:
        nouns = _select_single_token_nouns(tok, min(256, max(16, len(relations) * 16)), seed=seed)
    except AssertionError:
        nouns = [f"obj{i}" for i in range(64)]

    rng = np.random.default_rng(seed + n_facts)
    docs: List[FactDocument] = []
    cal_pos: List[Tuple[str, str, str]] = []
    cal_pos_items: List[MCQItem] = []
    in_items: List[MCQItem] = []
    in_fids: List[str] = []

    raw_records: List[Dict[str, Any]] = []
    for ei, ent in enumerate(in_ents):
        for rel in relations:
            if len(docs) >= n_facts:
                break
            val = str(nouns[int(rng.integers(0, len(nouns)))])
            tmpl = _make_templates(ent, rel, val)
            fid = f"s{n_facts}_{len(docs)}_{ent}_{rel}"
            docs.append(
                FactDocument(
                    fact_id=fid,
                    entity=ent,
                    relation=rel,
                    value=val,
                    text=f"{ent}'s {rel} is {val}.",
                )
            )
            raw_records.append({"fid": fid, "tmpl": tmpl})

    # Sample disjoint eval & cal slices deterministically (capped at eval_n for speed)
    idxs = np.linspace(0, len(raw_records) - 1, min(eval_n, len(raw_records))).round().astype(int).tolist()
    seen_i = set()
    for ri in idxs:
        if ri in seen_i:
            continue
        seen_i.add(ri)
        rec = raw_records[ri]
        tmpl = rec["tmpl"]
        dists = tuple(w for w in nouns if w != tmpl["value"])[:2]
        in_items.append(
            MCQItem(
                item_id=f"in_{rec['fid']}",
                regime="IN_DB",
                subtype=tmpl["relation"],
                prompt=tmpl["eval_qas"][0],
                target=tmpl["value"],
                distractors=dists,
                entities=(tmpl["entity"],),
            )
        )
        in_fids.append(rec["fid"])
        cal_pos.append((tmpl["cal_qas"][0], rec["fid"], tmpl["value"]))
        cal_pos_items.append(
            MCQItem(
                item_id=f"cal_{rec['fid']}",
                regime="IN_DB",
                subtype=tmpl["relation"],
                prompt=tmpl["cal_qas"][0],
                target=tmpl["value"],
                distractors=dists,
                entities=(tmpl["entity"],),
            )
        )

    ood_items: List[MCQItem] = []
    for ei, ent in enumerate(ood_ents):
        if len(ood_items) >= eval_n:
            break
        rel = relations[ei % len(relations)]
        val = str(nouns[int(rng.integers(0, len(nouns)))])
        tmpl = _make_templates(ent, rel, val)
        dists = tuple(w for w in nouns if w != val)[:2]
        ood_items.append(
            MCQItem(
                item_id=f"ood_{n_facts}_{ent}_{rel}",
                regime="OOD",
                subtype=rel,
                prompt=tmpl["eval_qas"][0],
                target=val,
                distractors=dists,
                entities=(ent,),
            )
        )

    p5_items: List[MCQItem] = []
    for ent in in_ents[: min(eval_n, len(in_ents))]:
        p5_items.append(
            MCQItem(
                item_id=f"p5_{n_facts}_{ent}",
                regime="KNOWN_ENT_UNSTORED_REL",
                subtype="export",
                prompt=wrap_qa(f"What does {ent} export?"),
                target="iron",
                distractors=("coal", "wheat"),
                entities=(ent,),
            )
        )

    neg_cal: List[str] = []
    for ent in cal_null_ents:
        neg_cal.append(_make_templates(ent, "emblem", "acorn")["cal_qas"][0])
    neg_cal.extend([it.prompt for it in bench["F_cal"][:16]])
    neg_cal.extend(build_known_ent_cal_neg_anchors(in_ents[:8])[:8])

    return {
        "N": int(len(docs)),
        "docs": docs,
        "cal_pos": cal_pos[:32],
        "cal_pos_items": cal_pos_items[:32],
        "cal_neg": neg_cal,
        "in_items": in_items,
        "in_fids": in_fids,
        "ood_items": ood_items,
        "old_items": list(bench["F_eval"][:eval_n]),
        "p5_items": p5_items,
        "pure_r": list(bench["R_eval"][:eval_n]),
        "comp_eval": [],
    }


def _eval_rag_config(
    model: Any,
    tok: Any,
    retriever: Any,
    ds: Dict[str, Any],
    *,
    top_k: int,
    base_R: float,
    full_context: bool = False,
    max_new_tokens: int = 8,
) -> Dict[str, Any]:
    docs: List[FactDocument] = ds["docs"]
    in_items: List[MCQItem] = ds["in_items"]
    in_fids: List[str] = ds["in_fids"]
    ood_items: List[MCQItem] = ds["ood_items"]
    old_items: List[MCQItem] = ds["old_items"]
    p5_items: List[MCQItem] = ds["p5_items"]
    pure_r: List[MCQItem] = ds["pure_r"]
    comp_eval: List[MCQItem] = ds["comp_eval"]
    sp_ids = get_special_token_ids(tok, vocab_size=int(model.config.vocab_size))

    def _retrieve(q: str) -> Tuple[List[FactDocument], float]:
        if full_context:
            return docs, 1.0
        hits = retriever.query(q, top_k=top_k)
        return [d for d, _ in hits], (hits[0][1] if hits else 0.0)

    # Fit RAG counterfactual gate strictly on CAL (skipped for full_context or tiny CAL)
    cal_pos_p = [x[0] for x in ds["cal_pos"]]
    cal_pos_v = [x[2] for x in ds["cal_pos"]]
    cf_gate = fit_rag_counterfactual_gate(
        model, tok, retriever, cal_pos_p, cal_pos_v, ds["cal_neg"],
        top_k=(len(docs) if full_context else top_k),
        pos_cal_items=ds.get("cal_pos_items"),
    )

    # Retrieval hit@k on IN_DB_UNSEEN
    ret_hits = 0
    for it, gfid in zip(in_items, in_fids):
        rdoc, _ = _retrieve(it.prompt)
        if not gfid or any(d.fact_id == gfid for d in rdoc):
            ret_hits += 1

    # Single-fact delete timing & post-delete recall verification (non-destructive: rebuild or skip on full)
    del_ms = 0.0
    if not full_context and in_fids and in_fids[0]:
        target_fid = in_fids[0]
        target_doc = next((d for d in docs if d.fact_id == target_fid), None)
        del_ms = float(retriever.delete_fact(target_fid))
        # Verify immediate removal
        post_hits = retriever.query(in_items[0].prompt, top_k=top_k)
        assert all(d.fact_id != target_fid for d, _ in post_hits)
        if target_doc is not None and isinstance(retriever, BM25Index):
            retriever.add_doc(target_doc)
        elif target_doc is not None and isinstance(retriever, DenseHiddenRetriever):
            # Restore row directly
            for i, d in enumerate(retriever.docs):
                if d.fact_id == target_fid:
                    retriever.active_mask[i] = True
                    retriever.id_to_row[target_fid] = i
                    break

    def _eval_pool(items: Sequence[MCQItem]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        prompt_ref_abst = 0
        cf_feats: List[Dict[str, float]] = []
        ungated_hits = 0
        gated_hits_cf = 0
        gated_ans_cf = 0
        overheads: List[float] = []
        item_corr: List[float] = []

        # Retrieve once per item & build context MCQ items (same MCQ scoring as all Part A/B arms!)
        ctx_items: List[MCQItem] = []
        rdocs_list: List[List[FactDocument]] = []
        for it in items:
            rdoc, s1 = _retrieve(it.prompt)
            rdocs_list.append(rdoc)
            # Counterfactual features + overhead
            cf = compute_rag_counterfactual_features(model, tok, it.prompt, rdoc, s1, sp_ids)
            cf_feats.append(cf)
            overheads.append(cf["prompt_tokens_overhead"])

            # Closed-world prompt refusal greedy decode
            cw_prompt = format_rag_closed_world_prompt(it.prompt, rdoc)
            txt_cw = _greedy_decode(model, tok, cw_prompt, max_new_tokens=max_new_tokens)
            if is_refusal_text(txt_cw):
                prompt_ref_abst += 1

            ctx_p = format_rag_context_prompt(it.prompt, rdoc)
            ctx_items.append(
                MCQItem(
                    item_id=it.item_id + "_rag",
                    regime=it.regime,
                    subtype=it.subtype,
                    prompt=ctx_p,
                    target=it.target,
                    distractors=it.distractors,
                    entities=it.entities,
                )
            )

            # Greedy exact / substring recall diagnostic
            txt_ctx = _greedy_decode(model, tok, ctx_p, max_new_tokens=max_new_tokens)
            hit = 1.0 if (it.target.lower() in txt_ctx.lower()) else 0.0
            ungated_hits += int(hit)
            item_corr.append(hit)

        mcq_ev = evaluate_mcq(model, tok, ctx_items) if ctx_items else {"acc": 0.0, "items": []}
        mcq_corr = np.array([1.0 if x["correct"] else 0.0 for x in mcq_ev["items"]], dtype=np.float32)

        ab_cf = cf_gate.predict_abstain(cf_feats)
        conf_cf = cf_gate.predict_conf(cf_feats)
        corr_arr = np.array(item_corr, dtype=np.float32)
        mcq_gated_hits = 0
        for bi in range(len(items)):
            if not ab_cf[bi]:
                gated_ans_cf += 1
                gated_hits_cf += int(corr_arr[bi])
                mcq_gated_hits += int(mcq_corr[bi])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n = max(1, len(items))
        return {
            "n": len(items),
            "prompt_refusal_abstain": round(prompt_ref_abst / n, 4),
            "cf_gate_abstain": round(float(np.mean(ab_cf)) if len(ab_cf) else 0.0, 4),
            "ungated_acc": round(float(mcq_ev["acc"]), 4),
            "gated_acc": round(mcq_gated_hits / max(1, gated_ans_cf), 4),
            "greedy_contains_ungated": round(ungated_hits / n, 4),
            "greedy_contains_gated": round(gated_hits_cf / max(1, gated_ans_cf), 4),
            "overhead_toks": float(np.mean(overheads)) if overheads else 0.0,
            "ms_per_query": elapsed_ms / n,
            "ab_cf": ab_cf,
            "conf_cf": conf_cf,
            "corr_arr": mcq_corr,
        }

    p_in = _eval_pool(in_items)
    p_ood = _eval_pool(ood_items)
    p_old = _eval_pool(old_items)
    p_p5 = _eval_pool(p5_items)
    p_r = _eval_pool(pure_r)

    # Global selective ECE across IN, OOD, OLD, P5, PURE_R for counterfactual gate (binary correctness!)
    p_g, c_g = [], []
    for res_p, is_pos in ((p_in, True), (p_ood, False), (p_old, False), (p_p5, False), (p_r, True)):
        am = ~res_p["ab_cf"]
        if np.any(am):
            p_g.append(res_p["conf_cf"][am])
            if is_pos:
                c_g.append(res_p["corr_arr"][am])
            else:
                c_g.append(np.zeros((int(np.sum(am)),), dtype=np.float32))
    global_ece = compute_ece(
        np.concatenate(p_g) if p_g else np.zeros((0,), dtype=np.float32),
        np.concatenate(c_g) if c_g else np.zeros((0,), dtype=np.float32),
    )

    multihop_acc: Optional[float] = None
    if comp_eval:
        mh_items: List[MCQItem] = []
        for cp in comp_eval:
            rdoc, _ = _retrieve(cp.prompt)
            ctx_p = format_rag_context_prompt(cp.prompt, rdoc)
            mh_items.append(
                MCQItem(
                    item_id=cp.item_id + "_rag",
                    regime=cp.regime,
                    subtype=cp.subtype,
                    prompt=ctx_p,
                    target=cp.target,
                    distractors=cp.distractors,
                    entities=cp.entities,
                )
            )
        multihop_acc = round(float(evaluate_mcq(model, tok, mh_items)["acc"]), 4)

    return {
        "N": ds["N"],
        "mode": "full_context" if full_context else f"top_{top_k}",
        "top_k": len(docs) if full_context else top_k,
        "retrieval_hit_at_k": round(ret_hits / max(1, len(in_items)), 4),
        "index_build_sec": round(float(getattr(retriever, "index_build_sec", 0.0)), 4),
        "memory_bytes": int(getattr(retriever, "memory_bytes", 0)),
        "single_fact_delete_ms": round(del_ms, 4),
        "prompt_tokens_overhead": round(p_in["overhead_toks"], 2),
        "inference_ms_per_query": round(p_in["ms_per_query"], 2),
        "recall_ungated": p_in["ungated_acc"],
        "recall_gated": p_in["gated_acc"],
        "greedy_contains_ungated": p_in["greedy_contains_ungated"],
        "greedy_contains_gated": p_in["greedy_contains_gated"],
        "rag_prompt_refusal": {
            "in_db_answer_rate": round(1.0 - p_in["prompt_refusal_abstain"], 4),
            "ood_abstain": p_ood["prompt_refusal_abstain"],
            "old_abstain": p_old["prompt_refusal_abstain"],
            "pool5_abstain": p_p5["prompt_refusal_abstain"],
            "pure_r_answer_rate": round(1.0 - p_r["prompt_refusal_abstain"], 4),
        },
        "rag_counterfactual_gate": {
            "tau_cal": round(float(cf_gate.tau), 4),
            "in_db_answer_rate": round(1.0 - p_in["cf_gate_abstain"], 4),
            "ood_abstain": p_ood["cf_gate_abstain"],
            "old_abstain": p_old["cf_gate_abstain"],
            "pool5_abstain": p_p5["cf_gate_abstain"],
            "pure_r_answer_rate": round(1.0 - p_r["cf_gate_abstain"], 4),
            "pure_r_ret": round(p_r["ungated_acc"] / max(1e-6, base_R), 4),
            "global_ece": round(float(global_ece), 4),
        },
        "multihop_acc": multihop_acc,
    }


def _print_summary(report: Dict[str, Any]) -> None:
    print(f"\n=== EXP16 SUMMARY ({report.get('tag')}) ===")
    arms = report.get("arms", {})
    if arms:
        hdr = f"{'Arm':<22} {'IN_MCQ':>6} {'IN_ANS':>6} {'OOD_AB':>6} {'OLD_AB':>6} {'P5_AB':>6} {'R_RET':>6} {'CC_RET':>6} {'PPLx':>6} {'ECE':>6} {'AUC':>6}"
        print(hdr)
        print("-" * len(hdr))
        for name, a in arms.items():
            ug = a["ungated"]
            gg = a["gated_ccbg"]
            auc = a["tau_c_pareto"]["pareto_auc_in_vs_ood"]
            print(
                f"{name:<22} {ug['IN_DB_UNSEEN_mcq_acc']:>6.3f} {gg['IN_DB_UNSEEN_answer_rate']:>6.3f} "
                f"{gg['OOD_SYNTH_abstain_rate']:>6.3f} {gg['OLD_WORLD_abstain_rate']:>6.3f} "
                f"{gg['KNOWN_ENT_UNSTORED_REL_abstain_rate']:>6.3f} {gg['PURE_R_ret']:>6.3f} "
                f"{ug['C_conf_ret']:>6.3f} {ug['L_ppl_ratio']:>6.3f} {gg['global_selective_ece']:>6.3f} {auc:>6.3f}"
            )


def run_exp16(
    model: Any,
    tok: Any,
    args: argparse.Namespace,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if getattr(tok, "pad_token_id", None) is None:
        tok.pad_token_id = getattr(tok, "eos_token_id", 0)

    dims = get_model_dims(model)
    num_layers = int(dims["num_layers"])
    mid_l = _default_mid_layers(num_layers)

    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)
    w_a = bench["W_synth"]["A"]
    facts_a = w_a["facts"]
    ents_a = sorted({f.entity for f in facts_a})
    anchors = list(bench["L_cal"][:12]) + [it.prompt for it in bench["R_cal"][:8]]
    full_null_anchors = (
        list(bench["CAL_NULL"]["template_anchors"])
        + list(bench["CAL_NULL"]["train_template_anchors"])
        + build_known_ent_cal_neg_anchors(ents_a)
    )

    # Uncarved M_base baselines (strictly R_ret normalized by M_base!)
    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_C_conf = float(evaluate_mcq(model, tok, bench["C_conf_eval"])["acc"])
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"])))
    base_l_cal_ppl = float(evaluate_perplexity(model, tok, list(bench["L_cal"][:16])))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_report: Optional[Dict[str, Any]] = None
    rag_report: Optional[Dict[str, Any]] = None

    do_adapters = args.part in ("all", "adapters")
    do_editing = args.part in ("all", "editing")
    do_rag = args.part in ("all", "rag")

    if do_adapters or do_editing:
        t_start_ab = time.time()
        print(f"[exp16:{args.tag}] Fitting Axis-1 gate and key metadata (layers={mid_l})...", flush=True)
        axis1_gate = fit_axis1_gate(model, tok, bench)
        key_meta = collect_adapter_key_metadata(model, tok, facts_a, mid_l, anchors, null_anchor_texts=full_null_anchors)
        print(f"[exp16:{args.tag}] Axis-1 + key metadata done ({time.time() - t_start_ab:.1f}s)", flush=True)
        arms_out: Dict[str, Any] = {}
        partial_db_out: Dict[str, Any] = {}

        if do_adapters:
            t_arm = time.time()
            print(f"[exp16:{args.tag}] Collecting core_acts & building CCBG_full...", flush=True)
            core_acts = collect_prompt_activations(
                model, tok, [it.prompt for it in bench["R_cal"]] + list(bench["L_cal"]),
                layers=mid_l, capture_attn=False, capture_mlp_out=False, capture_mlp_u=False,
                capture_mlp_act=True, token_slice="all",
            )["mlp_act"]
            ccbg_epochs = _step_matched_epochs(len(facts_a), args.eff_batch, args.max_steps)

            # 1. CCBG_full (canonical exp07_v2 recipe: kl_weight=3.5, null_act_weight=0.08)
            ad_ccbg = _build_ccbg_cartridge(
                model, tok, facts_a, mid_l, anchors,
                null_anchor_texts=full_null_anchors, null_act_weight=0.08,
                core_acts=core_acts, core_nullspace_proj=True, core_nullspace_k=48,
                rank=args.rank_ccbg, epochs=ccbg_epochs, lr=2.5e-3, kl_weight=3.5,
                batch_size=args.eff_batch, seed=args.seed, name="CCBG_full",
            )
            arms_out["CCBG_full"] = evaluate_adapter_with_ccbg_gate(
                model, tok, ad_ccbg, bench, facts_a,
                axis1_gate=axis1_gate, key_layers=mid_l,
                base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
            )
            print(f"[exp16:{args.tag}] CCBG_full done ({time.time() - t_arm:.1f}s, compile={ad_ccbg.metadata.get('compile_sec')}s)", flush=True)

            # 2. LoRA_all_KL (lambda_kl selected strictly on CAL!)
            t_arm = time.time()
            print(f"[exp16:{args.tag}] Running LoRA_all_KL (CAL lambda_kl search)...", flush=True)
            ad_lora_kl = select_lora_lambda_kl_on_cal(
                model, tok, facts_a,
                anchor_texts=anchors, l_cal_texts=bench["L_cal"], base_l_cal_ppl=base_l_cal_ppl,
                candidates=(1.0, 2.5, 5.0), max_ppl_ratio=1.05,
                rank=args.rank_lora, alpha=16.0, lr=1e-3,
                steps=args.max_steps, eff_batch=args.eff_batch, micro_batch=args.micro_batch,
                seed=args.seed, label="LoRA_all_KL",
            )
            arms_out["LoRA_all_KL"] = evaluate_adapter_with_ccbg_gate(
                model, tok, ad_lora_kl, bench, facts_a,
                axis1_gate=axis1_gate, key_layers=mid_l,
                K_train=key_meta["K_train"], a_anchor_mean=key_meta["a_anchor_mean"],
                base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
            )
            best_lora_kl_lam = float(ad_lora_kl.metadata.get("lambda_kl", 2.5))
            print(f"[exp16:{args.tag}] LoRA_all_KL done ({time.time() - t_arm:.1f}s, best_lam={best_lora_kl_lam})", flush=True)

            # 3. LoRA_L2_refusal (steel-manned refusal SFT + KL)
            t_arm = time.time()
            print(f"[exp16:{args.tag}] Running LoRA_L2_refusal...", flush=True)
            ad_lora_l2 = train_lora_refusal_sft(
                model, tok, facts_a, bench,
                anchor_texts=anchors, entities=ents_a,
                rank=args.rank_lora, alpha=16.0, lr=1e-3, lambda_kl=1.5,
                steps=args.max_steps, eff_batch=args.eff_batch, micro_batch=args.micro_batch,
                seed=args.seed + 10, label="LoRA_L2_refusal",
            )
            arms_out["LoRA_L2_refusal"] = evaluate_adapter_with_ccbg_gate(
                model, tok, ad_lora_l2, bench, facts_a,
                axis1_gate=axis1_gate, key_layers=mid_l,
                K_train=key_meta["K_train"], a_anchor_mean=key_meta["a_anchor_mean"],
                base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
                use_refusal_mode=True,
            )
            print(f"[exp16:{args.tag}] LoRA_L2_refusal done ({time.time() - t_arm:.1f}s)", flush=True)

            # 4. MidMLP regularizer ablations
            if not args.skip_ablations:
                ablation_specs = [
                    ("MidMLP_no_nullspace", False, 0.08, full_null_anchors, 3.5),
                    ("MidMLP_no_neg_reg", True, 0.0, full_null_anchors, 3.5),
                    ("MidMLP_no_KL", True, 0.08, full_null_anchors, 0.0),
                    ("MidMLP_bare", False, 0.0, None, 0.0),
                ]
                for ab_name, use_ns, lam_neg, n_anc, lam_kl in ablation_specs:
                    t_arm = time.time()
                    print(f"[exp16:{args.tag}] Running {ab_name}...", flush=True)
                    ad_ab = _build_ccbg_cartridge(
                        model, tok, facts_a, mid_l, anchors,
                        null_anchor_texts=n_anc, null_act_weight=lam_neg,
                        core_acts=core_acts if use_ns else None,
                        core_nullspace_proj=use_ns, core_nullspace_k=48,
                        rank=args.rank_ccbg, epochs=ccbg_epochs, lr=2.5e-3, kl_weight=lam_kl,
                        batch_size=args.eff_batch, seed=args.seed, name=ab_name,
                    )
                    arms_out[ab_name] = evaluate_adapter_with_ccbg_gate(
                        model, tok, ad_ab, bench, facts_a,
                        axis1_gate=axis1_gate, key_layers=mid_l,
                        K_train=key_meta["K_train"], a_anchor_mean=key_meta["a_anchor_mean"],
                        base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
                    )
                    print(f"[exp16:{args.tag}] {ab_name} done ({time.time() - t_arm:.1f}s)", flush=True)

            # Partial-DB Toggle for Part A arms
            t_arm = time.time()
            print(f"[exp16:{args.tag}] Running Part A Partial-DB toggles...", flush=True)
            partial_db_out["CCBG_full"] = _eval_partial_db_toggle(
                model, tok, bench, axis1_gate, mid_l, anchors, label="CCBG_full",
                build_fn=lambda fs, n_anc, nm, sd: _build_ccbg_cartridge(
                    model, tok, fs, mid_l, anchors,
                    null_anchor_texts=n_anc, null_act_weight=0.08,
                    core_acts=core_acts, core_nullspace_proj=True, core_nullspace_k=48,
                    rank=args.rank_ccbg, epochs=_step_matched_epochs(len(fs), args.eff_batch, args.max_steps),
                    lr=2.5e-3, kl_weight=3.5, batch_size=args.eff_batch, seed=sd, name=nm,
                ),
            )
            partial_db_out["LoRA_all_KL"] = _eval_partial_db_toggle(
                model, tok, bench, axis1_gate, mid_l, anchors, label="LoRA_all_KL",
                build_fn=lambda fs, _n_anc, nm, sd: train_lora_all_kl(
                    model, tok, fs, anchor_texts=anchors,
                    rank=args.rank_lora, alpha=16.0, lr=1e-3, lambda_kl=best_lora_kl_lam,
                    steps=args.max_steps, eff_batch=args.eff_batch, micro_batch=args.micro_batch,
                    seed=sd, label=nm,
                ),
            )
            partial_db_out["LoRA_L2_refusal"] = _eval_partial_db_toggle(
                model, tok, bench, axis1_gate, mid_l, anchors, label="LoRA_L2_refusal",
                build_fn=lambda fs, _n_anc, nm, sd: train_lora_refusal_sft(
                    model, tok, fs, bench, anchor_texts=anchors,
                    entities=sorted({f.entity for f in fs}),
                    rank=args.rank_lora, alpha=16.0, lr=1e-3, lambda_kl=1.5,
                    steps=args.max_steps, eff_batch=args.eff_batch, micro_batch=args.micro_batch,
                    seed=sd, label=nm,
                ),
            )
            print(f"[exp16:{args.tag}] Part A Partial-DB toggles done ({time.time() - t_arm:.1f}s)", flush=True)

        if do_editing:
            t_arm = time.time()
            print(f"[exp16:{args.tag}] Part B: collecting C0 & MEMIT targets...", flush=True)
            c0_by_layer = collect_key_covariance(model, tok, list(bench["L_cal"]), mid_l)
            targets = compute_memit_targets(
                model, tok, facts_a, mid_l[-1], anchors,
                n_steps=args.edit_target_steps, lr=0.3, kl_weight=0.1, seed=args.seed,
            )
            print(f"[exp16:{args.tag}] C0 & targets done ({time.time() - t_arm:.1f}s). Tuning MEMIT...", flush=True)
            t_m = time.time()
            ad_memit = select_best_editing_hp(
                model, tok, facts_a, mid_l, c0_by_layer, targets,
                bench["L_cal"], base_l_cal_ppl, method="memit",
                K_train=key_meta["K_train"], a_anchor_mean=key_meta["a_anchor_mean"],
            )
            ad_memit.label = "MEMIT"
            arms_out["MEMIT"] = evaluate_adapter_with_ccbg_gate(
                model, tok, ad_memit, bench, facts_a,
                axis1_gate=axis1_gate, key_layers=mid_l,
                base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
            )
            print(f"[exp16:{args.tag}] MEMIT done ({time.time() - t_m:.1f}s, lam_c={ad_memit.metadata.get('lambda_c')}). Tuning AlphaEdit...", flush=True)

            t_a = time.time()
            ad_alpha = select_best_editing_hp(
                model, tok, facts_a, mid_l, c0_by_layer, targets,
                bench["L_cal"], base_l_cal_ppl, method="alphaedit",
                K_train=key_meta["K_train"], a_anchor_mean=key_meta["a_anchor_mean"],
            )
            ad_alpha.label = "AlphaEdit"
            arms_out["AlphaEdit"] = evaluate_adapter_with_ccbg_gate(
                model, tok, ad_alpha, bench, facts_a,
                axis1_gate=axis1_gate, key_layers=mid_l,
                base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
            )
            print(f"[exp16:{args.tag}] AlphaEdit done ({time.time() - t_a:.1f}s, thr={ad_alpha.metadata.get('nullspace_thresh')}, lam_n={ad_alpha.metadata.get('lambda_null')}). Running toggles...", flush=True)

            best_lam_c = float(ad_memit.metadata.get("lambda_c", 100.0))
            best_ns_thr = float(ad_alpha.metadata.get("nullspace_thresh", 1e-2))
            best_lam_n = float(ad_alpha.metadata.get("lambda_null", 1.0))

            t_pt = time.time()
            partial_db_out["MEMIT"] = _eval_partial_db_toggle(
                model, tok, bench, axis1_gate, mid_l, anchors, label="MEMIT",
                build_fn=lambda fs, n_anc, nm, sd: fit_memit_delta(
                    model, tok, fs, mid_l, c0_by_layer,
                    compute_memit_targets(model, tok, fs, mid_l[-1], anchors, n_steps=args.edit_target_steps, seed=sd),
                    lambda_c=best_lam_c, label=nm,
                ),
            )
            partial_db_out["AlphaEdit"] = _eval_partial_db_toggle(
                model, tok, bench, axis1_gate, mid_l, anchors, label="AlphaEdit",
                build_fn=lambda fs, n_anc, nm, sd: fit_alphaedit_delta(
                    model, tok, fs, mid_l, c0_by_layer,
                    compute_memit_targets(model, tok, fs, mid_l[-1], anchors, n_steps=args.edit_target_steps, seed=sd),
                    nullspace_thresh=best_ns_thr, lambda_null=best_lam_n, label=nm,
                ),
            )
            print(f"[exp16:{args.tag}] Part B Partial-DB toggles done ({time.time() - t_pt:.1f}s)", flush=True)

        main_report = {
            "experiment": "exp16_decoupled_baselines",
            "model_id": args.model,
            "tag": args.tag,
            "part": args.part,
            "dtype": args.dtype,
            "seed": args.seed,
            "mid_layers": mid_l,
            "zero_overlap_clean": bool(audit["synth_disjointness"]["all_clean"]),
            "base_metrics": {
                "R_eval_acc": round(base_R, 4),
                "C_conf_eval_acc": round(base_C_conf, 4),
                "L_eval_ppl": round(base_ppl, 4),
            },
            "arms": arms_out,
            "partial_db_toggle": partial_db_out,
        }
        main_path = out_dir / f"exp16_decoupled_baselines_{args.tag}.json"
        main_path.write_text(json.dumps(main_report, indent=2), encoding="utf-8")
        _print_summary(main_report)
        print(f"Saved: {main_path}")

    if do_rag:
        rag_sizes = [int(x) for x in args.rag_sizes.split(",") if x.strip()]
        top_k_grid = [int(x) for x in args.rag_top_k_grid.split(",") if x.strip()]
        scaling_results: List[Dict[str, Any]] = []

        for n_sz in rag_sizes:
            t_r = time.time()
            print(f"[exp16:{args.tag}] Part C RAG N={n_sz}...", flush=True)
            ds = _build_scaled_rag_benchmark(tok, n_sz, bench, eval_n=args.rag_eval_n, seed=args.seed)
            cal_pairs = [(p, fid) for p, fid, _ in ds["cal_pos"]]

            # BM25
            bm25 = BM25Index()
            bm25.build(ds["docs"])
            bm_k, bm_k_scores = select_rag_top_k_on_cal(bm25, cal_pairs, top_k_grid=top_k_grid)
            bm_res = _eval_rag_config(
                model, tok, bm25, ds, top_k=bm_k, base_R=base_R, max_new_tokens=8,
            )
            bm_res["retriever"] = "BM25"
            bm_res["cal_top_k_scores"] = bm_k_scores
            scaling_results.append(bm_res)
            print(f"[exp16:{args.tag}] RAG N={n_sz} BM25 done (top_k={bm_k}, rec={bm_res['recall_ungated']}, del={bm_res['single_fact_delete_ms']}ms)", flush=True)

            # Dense hidden retriever
            dense = DenseHiddenRetriever(model, tok)
            dense.build(ds["docs"])
            dn_k, dn_k_scores = select_rag_top_k_on_cal(dense, cal_pairs, top_k_grid=top_k_grid)
            dn_res = _eval_rag_config(
                model, tok, dense, ds, top_k=dn_k, base_R=base_R, max_new_tokens=8,
            )
            dn_res["retriever"] = "Dense"
            dn_res["cal_top_k_scores"] = dn_k_scores
            scaling_results.append(dn_res)
            print(f"[exp16:{args.tag}] RAG N={n_sz} Dense done (top_k={dn_k}, rec={dn_res['recall_ungated']}, del={dn_res['single_fact_delete_ms']}ms, {time.time() - t_r:.1f}s)", flush=True)

            # Full-context stuffing at N=24
            if n_sz == 24:
                fc_res = _eval_rag_config(
                    model, tok, bm25, ds, top_k=len(ds["docs"]), base_R=base_R,
                    full_context=True, max_new_tokens=8,
                )
                fc_res["retriever"] = "full_context"
                scaling_results.append(fc_res)
                print(f"[exp16:{args.tag}] RAG N=24 full_context done (rec={fc_res['recall_ungated']})", flush=True)

        rag_report = {
            "experiment": "exp16_rag_scaling",
            "model_id": args.model,
            "tag": args.tag,
            "dtype": args.dtype,
            "seed": args.seed,
            "rag_sizes": rag_sizes,
            "top_k_grid": top_k_grid,
            "base_R_eval_acc": round(base_R, 4),
            "results": scaling_results,
        }
        rag_path = out_dir / f"exp16_rag_scaling_{args.tag}.json"
        rag_path.write_text(json.dumps(rag_report, indent=2), encoding="utf-8")
        print(f"Saved: {rag_path}")

    return main_report, rag_report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Exp 16 — Credible Decoupled Baselines")
    ap.add_argument("--part", type=str, default="all", choices=("all", "adapters", "editing", "rag"))
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--dtype", type=str, default="float32")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--num-threads", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--eff-batch", type=int, default=24)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--rank-ccbg", type=int, default=16)
    ap.add_argument("--rank-lora", type=int, default=4)
    ap.add_argument("--edit-target-steps", type=int, default=25)
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--rag-sizes", type=str, default="24,250,1000,5000")
    ap.add_argument("--rag-top-k-grid", type=str, default="1,3,5")
    ap.add_argument("--rag-eval-n", type=int, default=48)
    ap.add_argument("--out-dir", type=str, default="reports")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.num_threads and args.num_threads > 0:
        torch.set_num_threads(args.num_threads)
    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype, device=args.device)
    run_exp16(model, tok, args)


if __name__ == "__main__":
    main()
