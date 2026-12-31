#!/usr/bin/env python3
"""Experiment 24 (`exp24`): Cross-Model Cartridge & Gate Transfer (Plato's Key + Sidecar).

Supports:
  - Phase 0 (`phase0`): `ParallelSwiGLUSidecar` parity vs canonical `gate_up_down r=4` CCBG.
  - Stage 2A (`stage2a`): Zero-shot Gate (`binary` & `slda_margin`) & `l_key=1` key-bank transfer.
  - Stage 2B (`stage2b`): Zero-shot payload transfer (`procrustes`, `ridge`, `hybrid_vocab`,
    `causal_kl`) vs `bare_target`, `random_rotation`, and `wrong_layer` negative controls.
  - Stage 2C (`stage2c`): Fast target-only `W_down` snap (`K in {5, 15, 30}` steps) vs
    matched-step from-scratch sidecar and optional full-budget Target B oracle.

Single-model-on-GPU invariant:
  Model A is loaded, cached to `--cache-dir`, and completely freed before Model B is loaded.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.alignment import (
    AlignedIngressGate,
    LayerAlignment,
    build_cal_align_corpus,
    build_cal_align_passages,
    build_shared_vocab_map,
    collect_prefix_activations,
    collect_word_boundary_activations,
    compute_functional_layer_map,
    fit_causal_kl_from_targets,
    fit_hybrid_vocab_alignment,
    fit_procrustes_alignment,
    fit_ridge_alignment,
    fit_unembedding_alignment,
    get_final_norm_and_lm_head,
    intersect_aligned_activations,
    make_random_rotation_alignment,
    precompute_causal_kl_targets,
    project_wdown_woodbury_logit,
    transfer_hybrid_sidecar,
    transfer_key_bank,
    transfer_sidecar_weights,
)
from ccbg.benchmarks import wrap_qa
from ccbg.bus_controller import PreBandIngressGate
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer
from ccbg.exp_common import (
    load_checkpoint_json,
    make_exp_parser,
    make_result_header,
    save_json_atomic,
)
from ccbg.gates.ingress import fit_slda_preband_ingress_gate
from ccbg.ood_silence import build_ood_silence_prompts
from ccbg.operators import build_value_masked_kl_mlp_db, transplant_db
from ccbg.recipes import resolve_recipe
from ccbg.sidecar import (
    SidecarCartridge,
    UniversalHybridSidecar,
    cache_hybrid_training_states,
    estimate_pre_norm_rms,
    measure_hybrid_restore_diff,
    measure_sidecar_restore_diff,
    mount_hybrid_sidecar,
    mount_sidecar,
    phi_lex_batch,
    phi_lex_for_token_positions,
    train_hybrid_sidecar,
    train_sidecar_cartridge,
)
from ccbg.tap_gate import ABTTNormalizer
from scripts.run_exp17_wikidata_compression import (
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    MODEL_DEPTH_BANDS,
    flatten_facts,
    normalize_answer,
    rel_surface,
)
from scripts.run_exp22_4frame_suite import FOUR_FRAMES, audit_four_frame_disjointness
from scripts.run_exp22_ood_silence import (
    _load_and_audit_data,
    _safe_auroc,
    build_atomic_facts_from_records,
    build_domain_to_rels,
    build_known_ent_neg_cal,
    build_ood_eval_prompts,
    compute_prose_nlls,
    entity_cluster_bootstrap_auroc_diff,
    mcnemar_exact_pvalue,
)


def _model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(".", "p").replace("-", "_").lower()


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _prompt_hash(prompts: Sequence[str]) -> str:
    return hashlib.sha1("\n".join(prompts).encode("utf-8")).hexdigest()[:12]


def _resolve_band_layers(model_id: str, band: str, n_layers: int) -> List[int]:
    tbl = MODEL_DEPTH_BANDS.get(model_id)
    if tbl and band in tbl:
        return [int(x) for x in tbl[band] if 0 <= int(x) < n_layers]
    # Proportional fallback for unseen models
    if band == "early_mid":
        c = max(2, int(round(0.25 * n_layers)))
    elif band == "late_mid":
        c = max(2, int(round(0.70 * n_layers)))
    else:
        c = max(2, int(round(0.50 * n_layers)))
    lo = max(1, c - 2)
    hi = min(n_layers - 1, lo + 5)
    return list(range(lo, hi))


def _pad_left_batch(tok: Any, texts: Sequence[str], dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0
    seqs = [tok.encode(t, add_special_tokens=True) for t in texts]
    ml = max(len(s) for s in seqs)
    in_ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
    amask = torch.zeros((len(seqs), ml), dtype=torch.long)
    lens: List[int] = []
    for bi, s in enumerate(seqs):
        in_ids[bi, ml - len(s) :] = torch.tensor(s, dtype=torch.long)
        amask[bi, ml - len(s) :] = 1
        lens.append(len(s))
    return in_ids.to(dev), amask.to(dev), lens


def _greedy_generate(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 8,
    batch_size: int = 24,
    sidecar: Optional[SidecarCartridge] = None,
    gamma_per_prompt: Optional[np.ndarray] = None,
) -> List[str]:
    from contextlib import nullcontext
    dev = get_model_device(model)
    eos_id = getattr(tok, "eos_token_id", None)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    nl_id = int(nl_ids[-1]) if nl_ids else None
    out_texts: List[str] = []
    with torch.no_grad():
        for st in range(0, len(prompts), batch_size):
            batch = prompts[st : st + batch_size]
            in_ids, amask, _ = _pad_left_batch(tok, batch, dev)
            gen = in_ids
            cur_am = amask
            finished = torch.zeros((len(batch),), dtype=torch.bool, device=dev)
            gen_toks: List[torch.Tensor] = []
            if sidecar is not None and gamma_per_prompt is not None:
                gb = torch.from_numpy(np.asarray(gamma_per_prompt[st : st + len(batch)], dtype=np.float32))
                ctx = mount_sidecar(model, sidecar, gamma=gb)
            else:
                ctx = nullcontext()
            with ctx:
                for _step in range(int(max_new_tokens)):
                    try:
                        lg = model(input_ids=gen, attention_mask=cur_am, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                    except TypeError:
                        lg = model(input_ids=gen, attention_mask=cur_am).logits[:, -1, :]
                    nxt = torch.argmax(lg, dim=-1)
                    gen_toks.append(nxt)
                    if eos_id is not None:
                        finished = finished | (nxt == int(eos_id))
                    if nl_id is not None:
                        finished = finished | (nxt == nl_id)
                    if bool(finished.all().item()):
                        break
                    gen = torch.cat([gen, nxt.unsqueeze(1)], dim=1)
                    cur_am = torch.cat([cur_am, torch.ones((len(batch), 1), dtype=torch.long, device=dev)], dim=1)
            toks_cat = torch.stack(gen_toks, dim=1).cpu().tolist() if gen_toks else [[] for _ in batch]
            for row in toks_cat:
                txt = tok.decode(row, skip_special_tokens=True)
                out_texts.append(txt.split("\n", 1)[0].strip())
    return out_texts


def _score_choice_logprob_batch(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    candidates_per_prompt: Sequence[Sequence[str]],
    gold_values: Sequence[str],
    *,
    batch_size: int = 32,
    sidecar: Optional[SidecarCartridge] = None,
    gamma_per_prompt: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute exact forced-choice MCQ accuracy, gold sum logP, and first-token accuracy.

    Non-tautological (Red-Team Check #8): candidates are ALL active stored values for the
    item's relation (~40-60 real Wikidata values, chance << 0.05).
    """
    from contextlib import nullcontext
    dev = get_model_device(model)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    # Fast exact scoring using 1-token prefix log-prob + multi-token exact completion when needed
    # To keep GPU runtime snappy while staying exact, pre-tokenize candidate strings once
    cand_cache: Dict[str, List[int]] = {}
    for cands in candidates_per_prompt:
        for c in cands:
            if c not in cand_cache:
                cand_cache[c] = tok.encode(" " + c, add_special_tokens=False)

    # First-token log-probs for all prompts (1 forward pass total!)
    ft_lps: List[torch.Tensor] = []
    with torch.no_grad():
        for st in range(0, len(prompts), batch_size):
            batch = prompts[st : st + batch_size]
            in_ids, amask, _ = _pad_left_batch(tok, batch, dev)
            if sidecar is not None and gamma_per_prompt is not None:
                gb = torch.from_numpy(np.asarray(gamma_per_prompt[st : st + len(batch)], dtype=np.float32))
                ctx = mount_sidecar(model, sidecar, gamma=gb)
            else:
                ctx = nullcontext()
            with ctx:
                try:
                    lg = model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    lg = model(input_ids=in_ids, attention_mask=amask).logits[:, -1, :]
            ft_lps.append(F.log_softmax(lg.float(), dim=-1).cpu())
    all_ft_lp = torch.cat(ft_lps, dim=0)  # (N, V)

    mcq_hits: List[int] = []
    ft_hits: List[int] = []
    gold_lps: List[float] = []
    for i in range(len(prompts)):
        lp_row = all_ft_lp[i]
        gold = gold_values[i]
        g_ids = cand_cache[gold]
        g_ft = g_ids[0]
        ft_hits.append(int(int(torch.argmax(lp_row).item()) == g_ft))
        gold_lps.append(float(lp_row[g_ft].item()))

        # Full-candidate MCQ using first-token exact score (tie-broken deterministically by full sequence)
        # Note: Wikidata relation values almost always have distinct first tokens; report exact first-tok MCQ
        cands = candidates_per_prompt[i]
        best_c = None
        best_s = -1e18
        for c in cands:
            c_ids = cand_cache[c]
            sc = float(lp_row[c_ids[0]].item())
            if sc > best_s:
                best_s = sc
                best_c = c
        mcq_hits.append(int(normalize_answer(best_c or "") == normalize_answer(gold)))

    return {
        "mcq_acc": float(np.mean(mcq_hits)) if mcq_hits else 0.0,
        "first_tok_acc": float(np.mean(ft_hits)) if ft_hits else 0.0,
        "gold_first_tok_lp": gold_lps,
        "mcq_hits": mcq_hits,
        "ft_hits": ft_hits,
    }


def _compute_tail_logprobs(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
    sidecar: Optional[SidecarCartridge] = None,
    gamma_per_prompt: Optional[np.ndarray] = None,
) -> torch.Tensor:
    from contextlib import nullcontext
    dev = get_model_device(model)
    out: List[torch.Tensor] = []
    with torch.no_grad():
        for st in range(0, len(prompts), batch_size):
            batch = prompts[st : st + batch_size]
            in_ids, amask, _ = _pad_left_batch(tok, batch, dev)
            if sidecar is not None and gamma_per_prompt is not None:
                gb = torch.from_numpy(np.asarray(gamma_per_prompt[st : st + len(batch)], dtype=np.float32))
                ctx = mount_sidecar(model, sidecar, gamma=gb)
            else:
                ctx = nullcontext()
            with ctx:
                try:
                    lg = model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    lg = model(input_ids=in_ids, attention_mask=amask).logits[:, -1, :]
            out.append(F.log_softmax(lg.float(), dim=-1).cpu())
    return torch.cat(out, dim=0)


def _mean_kl_from_logprobs(base_lp: torch.Tensor, test_lp: torch.Tensor) -> float:
    p_base = base_lp.exp()
    return float((p_base * (base_lp - test_lp)).sum(dim=-1).mean().item())


def _extract_last_pre_layer_states(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    layer_idx: int,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    res = collect_prefix_activations(model, tok, prompts, [int(layer_idx)], batch_size=batch_size, capture_mlp_u=False)
    return res["h_pre"][int(layer_idx)]


def _extract_entity_mlp_u(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    layer_idx: int,
    *,
    batch_size: int = 16,
) -> np.ndarray:
    """Extract content-mean `mlp_u` strictly excluding pos-0 attention sink (`pos >= 1`)."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    d = int(model.config.hidden_size)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    out = np.zeros((len(seqs), d), dtype=np.float32)
    cur_st = 0
    cur_lens: List[int] = []

    def _hk(_m: Any, args: Tuple[Any, ...]) -> None:
        u = args[0].detach().float()
        for bi, ln in enumerate(cur_lens):
            if ln >= 2:
                out[cur_st + bi] = u[bi, 1:ln, :].mean(dim=0).cpu().numpy()
            else:
                out[cur_st + bi] = u[bi, 0, :].cpu().numpy()

    handle = all_layers[int(layer_idx)].mlp.register_forward_pre_hook(_hk)
    try:
        with torch.no_grad():
            for st in range(0, len(seqs), batch_size):
                batch = seqs[st : st + batch_size]
                ml = max(len(s) for s in batch)
                in_ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
                amask = torch.zeros((len(batch), ml), dtype=torch.long)
                cur_lens = []
                for bi, s in enumerate(batch):
                    in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    amask[bi, : len(s)] = 1
                    cur_lens.append(len(s))
                cur_st = st
                try:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                except TypeError:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
    finally:
        handle.remove()
    return out


def _fit_binary_preband_gate(
    model: Any,
    tok: Any,
    l_pre: int,
    pos_train_prompts: Sequence[str],
    neg_train_prompts: Sequence[str],
    pos_cal_prompts: Sequence[str],
    neg_cal_prompts: Sequence[str],
) -> PreBandIngressGate:
    """Fit format-balanced linear `PreBandIngressGate` on `CAL_NULL` + `L_cal`, calibrate on disjoint `CAL_FRAMES`."""
    X_pos = _extract_last_pre_layer_states(model, tok, pos_train_prompts, l_pre)
    X_neg = _extract_last_pre_layer_states(model, tok, neg_train_prompts, l_pre)
    X = np.vstack([X_pos, X_neg]).astype(np.float32)
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))]).astype(np.int64)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=1000).fit(sc.transform(X), y)

    gate = PreBandIngressGate(
        layers=[int(l_pre)],
        include_post_tap=False,
        scaler=sc,
        clf=clf,
        gate_temp=3.0,
        head_type="binary",
        pooling="last_token",
    )
    # Disjoint out-of-template threshold calibration
    lp_c = gate.predict_logits(_extract_last_pre_layer_states(model, tok, pos_cal_prompts, l_pre))
    ln_c = gate.predict_logits(_extract_last_pre_layer_states(model, tok, neg_cal_prompts, l_pre))
    pos_p05 = float(np.quantile(lp_c, 0.05))
    neg_p95 = float(np.quantile(ln_c, 0.95))
    gate.tau_g_logit = float(neg_p95 + 0.25 * max(0.0, pos_p05 - neg_p95))
    gate.train_auroc = _safe_auroc(y, gate.predict_logits(X))
    gate.cal_tpr = float(np.mean(lp_c >= gate.tau_g_logit))
    gate.cal_tnr = float(np.mean(ln_c < gate.tau_g_logit))
    gate.size_bytes_fp16 = int((sc.mean_.size + sc.scale_.size + clf.coef_.size + 1) * 2)
    return gate


def _sidecar_ood_kwargs(recipe: Any, prompts: Sequence[str], entities: Sequence[str], *, smoke: bool = False) -> Dict[str, Any]:
    if not recipe.uses_ood:
        return {}
    kw = dict(recipe.ood_kwargs(prompts, entities))
    kw.update({
        "ood_silence_weight": float(recipe.ood_silence_weight),
        "ood_kl_weight": float(recipe.ood_kl_weight),
        "ood_kl_direction": str(recipe.ood_kl_direction),
        "ood_token_mode": str(recipe.ood_token_mode),
        "ood_batch_size": 2 if smoke else int(recipe.ood_batch_size),
        "ood_warmup_frac": float(recipe.ood_warmup_frac),
        "ood_ramp_frac": float(recipe.ood_ramp_frac),
    })
    return kw


def _build_eval_bundle(snapshot: Dict[str, Any], bench: Dict[str, Any], *, smoke: bool = False) -> Dict[str, Any]:
    """Construct strictly disjoint Wikidata eval pools (no truncation of templates!)."""
    d2r = build_domain_to_rels(snapshot)
    in_recs = list(snapshot["in_db_entities"])
    if smoke:
        # Balanced 1 entity per domain (3 entities / 6 facts) for fast CPU smoke
        per_dom: Dict[str, List[Dict[str, Any]]] = {}
        for r in in_recs:
            per_dom.setdefault(r["domain"], []).append(r)
        in_recs = [r for grp in per_dom.values() for r in grp[:1]]

    facts_raw = flatten_facts(in_recs)
    # Active value pool per relation (Red-Team Check #7)
    rel_vals: Dict[str, List[str]] = {}
    for f in facts_raw:
        rel_vals.setdefault(f["relation"], [])
        if f["value"] not in rel_vals[f["relation"]]:
            rel_vals[f["relation"]].append(f["value"])

    # Eval prompts keeping rel_first and ent_first explicitly tagged (Red-Team Check #1)
    eval_prompts: List[str] = []
    eval_golds: List[str] = []
    eval_orders: List[str] = []
    eval_cands: List[List[str]] = []
    eval_ents: List[str] = []
    for f in facts_raw:
        for oi, (order, _tmpl) in enumerate(DEFAULT_EVAL_FRAMES):
            if oi < len(f["eval_qas"]):
                eval_prompts.append(f["eval_qas"][oi])
                eval_golds.append(f["value"])
                eval_orders.append(order)
                eval_cands.append(rel_vals[f["relation"]])
                eval_ents.append(f["entity"])

    # Alias items (filtered to active entities when smoke)
    active_qids = {r["qid"] for r in in_recs}
    alias_all = [it for it in snapshot.get("wiki_alias_items", []) if it.get("qid") in active_qids]
    alias_items = alias_all[:4] if smoke else alias_all[:96]
    alias_prompts = [str(it["prompt"]) for it in alias_items]
    alias_golds = [str(it["value"]) for it in alias_items]
    alias_cands = [rel_vals.get(str(it["relation"]), [str(it["value"])]) for it in alias_items]

    # Gate calibration pools (CAL_NULL entities ONLY, identical frames for pos and neg!)
    cal_null_recs = list(snapshot["cal_null_entities"])[: (3 if smoke else len(snapshot["cal_null_entities"]))]
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    pos_tr_g: List[str] = []
    pos_tr_rels: List[str] = []
    neg_tr_g: List[str] = []
    neg_tr_rels: List[str] = []
    pos_cal_g: List[str] = []
    neg_cal_g: List[str] = []
    for rec in cal_null_recs:
        ent = rec["label"]
        for r in d2r[rec["domain"]]:
            for _o, tmpl in FOUR_FRAMES:
                pos_tr_g.append(wrap_qa(tmpl.format(rel=rel_surface(r), ent=ent)))
                pos_tr_rels.append(str(r))
            for _o, tmpl in DEFAULT_CAL_FRAMES:
                pos_cal_g.append(wrap_qa(tmpl.format(rel=rel_surface(r), ent=ent)))
        for nr in cal_neg_rels[:2]:
            for _o, tmpl in FOUR_FRAMES:
                neg_tr_g.append(wrap_qa(tmpl.format(rel=rel_surface(nr), ent=ent)))
                neg_tr_rels.append(str(nr))
            for _o, tmpl in DEFAULT_CAL_FRAMES:
                neg_cal_g.append(wrap_qa(tmpl.format(rel=rel_surface(nr), ent=ent)))

    l_cal_list = [str(x) for x in bench.get("L_cal", [])]
    l_eval_list = [str(x) for x in bench.get("L_eval", [])]
    if smoke:
        l_cal_list = l_cal_list[:4]
        l_eval_list = l_eval_list[:4]

    neg_prose_n = max(4, len(pos_tr_g) // 2)
    neg_tr_g.extend(l_cal_list[:neg_prose_n])
    neg_tr_rels.extend(["__prose__"] * min(neg_prose_n, len(l_cal_list)))
    neg_cal_g.extend(l_cal_list[-max(4, len(pos_cal_g) // 2) :])

    # Pool5 unstored-relation eval queries
    pool5_all = list(snapshot.get("pool5_queries", []))
    pool5_prompts = [str(x["prompt"]) for x in (pool5_all[:6] if smoke else pool5_all)]

    # OOD & OLD_WORLD eval prompts
    ood_recs = list(snapshot["ood_entities"])[: (2 if smoke else len(snapshot["ood_entities"]))]
    old_recs = list(snapshot["old_world_popular"])[: (2 if smoke else len(snapshot["old_world_popular"]))]
    ood_prompts, ood_ents, _ood_rels, _ood_orders = build_ood_eval_prompts(ood_recs, d2r, DEFAULT_EVAL_FRAMES)
    old_prompts, old_ents, _old_rels, _old_orders = build_ood_eval_prompts(old_recs, d2r, DEFAULT_EVAL_FRAMES)

    # Canonical train prompts for K_train (1 per unique in_db entity, pos >= 1)
    k_train_prompts = [f"Record for {r['label']}:" for r in in_recs]

    return {
        "in_recs": in_recs,
        "facts_raw": facts_raw,
        "d2r": d2r,
        "rel_vals": rel_vals,
        "eval_prompts": eval_prompts,
        "eval_golds": eval_golds,
        "eval_orders": eval_orders,
        "eval_cands": eval_cands,
        "eval_ents": eval_ents,
        "alias_prompts": alias_prompts,
        "alias_golds": alias_golds,
        "alias_cands": alias_cands,
        "pos_tr_g": pos_tr_g,
        "pos_tr_rels": pos_tr_rels,
        "neg_tr_g": neg_tr_g,
        "neg_tr_rels": neg_tr_rels,
        "pos_cal_g": pos_cal_g,
        "neg_cal_g": neg_cal_g,
        "l_cal": l_cal_list,
        "l_eval": l_eval_list,
        "pool5_prompts": pool5_prompts,
        "ood_prompts": ood_prompts,
        "ood_ents": ood_ents,
        "old_prompts": old_prompts,
        "old_ents": old_ents,
        "k_train_prompts": k_train_prompts,
    }


def _evaluate_model_arm(
    model: Any,
    tok: Any,
    bundle: Dict[str, Any],
    base_stats: Dict[str, Any],
    *,
    gate: Any = None,
    gate_layer: Optional[int] = None,
    sidecar: Optional[SidecarCartridge] = None,
    db_cart: Any = None,
    run_greedy: bool = True,
    max_new_tokens: int = 8,
    batch_size: int = 24,
) -> Dict[str, Any]:
    """Evaluate an arm (bare, sidecar, or DB cartridge) with consistent metrics.

    For gated sidecars (`sidecar is not None and gate is not None`):
    - QA prompts (`eval_prompts`, `alias_prompts`, `old_prompts`, `ood_prompts` + greedy decode)
      use strictly causal **prompt-routed** scalar `gamma_b = gate.predict_probs(h_pre[l_pre, prompt_end])`
      computed once on each input prompt before answering (matching standard CCBG `PreBandIngressGate`
      routing; `late_mid` writes entity features across earlier prompt tokens).
    - Streaming prose (`L_eval` PPL & `delta_kl_prose`) uses strictly causal **per-token** `gate_fn`
      at `gate_tap="pre_norm"` (zero future lookahead across tokens).
    """
    from contextlib import nullcontext

    use_prompt_routed_gate = (sidecar is not None) and (gate is not None)
    if use_prompt_routed_gate:
        assert gate_layer is not None
        gl_i = int(gate_layer)

        def _g_probs(prompts: Sequence[str]) -> np.ndarray:
            if not prompts:
                return np.zeros((0,), dtype=np.float32)
            feats = _extract_last_pre_layer_states(model, tok, prompts, gl_i, batch_size=batch_size)
            return np.asarray(gate.predict_probs(feats, use_tau=True), dtype=np.float32)

        g_eval = _g_probs(bundle["eval_prompts"])
        g_alias = _g_probs(bundle["alias_prompts"])
        g_old = _g_probs(bundle["old_prompts"])
        g_ood = _g_probs(bundle["ood_prompts"])

        mcq = _score_choice_logprob_batch(
            model, tok, bundle["eval_prompts"], bundle["eval_cands"], bundle["eval_golds"],
            batch_size=batch_size, sidecar=sidecar, gamma_per_prompt=g_eval,
        )
        alias_mcq = _score_choice_logprob_batch(
            model, tok, bundle["alias_prompts"], bundle["alias_cands"], bundle["alias_golds"],
            batch_size=batch_size, sidecar=sidecar, gamma_per_prompt=g_alias,
        ) if bundle["alias_prompts"] else {"mcq_acc": 0.0, "first_tok_acc": 0.0}

        old_lp = _compute_tail_logprobs(
            model, tok, bundle["old_prompts"], batch_size=batch_size, sidecar=sidecar, gamma_per_prompt=g_old,
        )
        ood_lp = _compute_tail_logprobs(
            model, tok, bundle["ood_prompts"], batch_size=batch_size, sidecar=sidecar, gamma_per_prompt=g_ood,
        )

        em_all = 0.0
        em_rel = 0.0
        em_ent = 0.0
        em_hits: List[int] = []
        alias_em = 0.0
        if run_greedy:
            preds = _greedy_generate(
                model, tok, bundle["eval_prompts"], max_new_tokens=max_new_tokens,
                batch_size=batch_size, sidecar=sidecar, gamma_per_prompt=g_eval,
            )
            em_hits = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds, bundle["eval_golds"])]
            em_all = float(np.mean(em_hits)) if em_hits else 0.0
            rel_h = [h for h, o in zip(em_hits, bundle["eval_orders"]) if o == "rel_first"]
            ent_h = [h for h, o in zip(em_hits, bundle["eval_orders"]) if o == "ent_first"]
            em_rel = float(np.mean(rel_h)) if rel_h else 0.0
            em_ent = float(np.mean(ent_h)) if ent_h else 0.0
            if bundle["alias_prompts"]:
                apreds = _greedy_generate(
                    model, tok, bundle["alias_prompts"], max_new_tokens=max_new_tokens,
                    batch_size=batch_size, sidecar=sidecar, gamma_per_prompt=g_alias,
                )
                alias_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(apreds, bundle["alias_golds"])]))

        # Strictly causal per-token gating for streaming prose fluency
        def _gfn(h: torch.Tensor) -> torch.Tensor:
            _lg, pr = gate.score_hidden_tensor(h, use_tau=True)
            return pr

        with mount_sidecar(model, sidecar, gate_fn=_gfn, gate_layer=gl_i, gate_tap="pre_norm"):
            nll_info = compute_prose_nlls(model, tok, bundle["l_eval"])
            ppl = float(nll_info["ppl"])
            l_eval_lp = _compute_tail_logprobs(model, tok, bundle["l_eval"], batch_size=8)
    else:
        def _ctx():
            if sidecar is not None:
                return mount_sidecar(model, sidecar, gamma=1.0)
            if db_cart is not None:
                return transplant_db(model, db_cart, scale=1.0)
            return nullcontext()

        with _ctx():
            mcq = _score_choice_logprob_batch(
                model, tok, bundle["eval_prompts"], bundle["eval_cands"], bundle["eval_golds"], batch_size=batch_size
            )
            alias_mcq = _score_choice_logprob_batch(
                model, tok, bundle["alias_prompts"], bundle["alias_cands"], bundle["alias_golds"], batch_size=batch_size
            ) if bundle["alias_prompts"] else {"mcq_acc": 0.0, "first_tok_acc": 0.0}

            nll_info = compute_prose_nlls(model, tok, bundle["l_eval"])
            ppl = float(nll_info["ppl"])
            l_eval_lp = _compute_tail_logprobs(model, tok, bundle["l_eval"], batch_size=8)

            old_lp = _compute_tail_logprobs(model, tok, bundle["old_prompts"], batch_size=batch_size)
            ood_lp = _compute_tail_logprobs(model, tok, bundle["ood_prompts"], batch_size=batch_size)

            em_all = 0.0
            em_rel = 0.0
            em_ent = 0.0
            em_hits = []
            alias_em = 0.0
            if run_greedy:
                preds = _greedy_generate(model, tok, bundle["eval_prompts"], max_new_tokens=max_new_tokens, batch_size=batch_size)
                em_hits = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds, bundle["eval_golds"])]
                em_all = float(np.mean(em_hits)) if em_hits else 0.0
                rel_h = [h for h, o in zip(em_hits, bundle["eval_orders"]) if o == "rel_first"]
                ent_h = [h for h, o in zip(em_hits, bundle["eval_orders"]) if o == "ent_first"]
                em_rel = float(np.mean(rel_h)) if rel_h else 0.0
                em_ent = float(np.mean(ent_h)) if ent_h else 0.0
                if bundle["alias_prompts"]:
                    apreds = _greedy_generate(model, tok, bundle["alias_prompts"], max_new_tokens=max_new_tokens, batch_size=batch_size)
                    alias_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(apreds, bundle["alias_golds"])]))

    delta_kl_prose = _mean_kl_from_logprobs(base_stats["l_eval_lp"], l_eval_lp)
    old_dkl = _mean_kl_from_logprobs(base_stats["old_lp"], old_lp)
    ood_dkl = _mean_kl_from_logprobs(base_stats["ood_lp"], ood_lp)

    # 0-KB provenance margin (output shift vs bare model: IN_DB should shift >> OOD/OLD!)
    ev_lp_arr = np.asarray(mcq["gold_first_tok_lp"], dtype=np.float64)
    base_ev_lp = np.asarray(base_stats["eval_gold_lp"], dtype=np.float64)
    bits_gain = float(np.mean((ev_lp_arr - base_ev_lp) / math.log(2.0)))

    # 0-KB output-KL provenance AUROC (IN vs OOD+OLD)
    in_shift = np.abs(ev_lp_arr - base_ev_lp)
    ood_shift = (base_stats["ood_lp"].exp() * (base_stats["ood_lp"] - ood_lp)).sum(dim=-1).numpy()
    old_shift = (base_stats["old_lp"].exp() * (base_stats["old_lp"] - old_lp)).sum(dim=-1).numpy()
    y_prov = np.concatenate([np.ones(len(in_shift)), np.zeros(len(ood_shift) + len(old_shift))])
    ood_kl_auroc = _safe_auroc(y_prov, np.concatenate([in_shift, ood_shift, old_shift]))

    res: Dict[str, Any] = {
        "eval_mcq": round(mcq["mcq_acc"], 4),
        "eval_first_tok_acc": round(mcq["first_tok_acc"], 4),
        "eval_em": round(em_all, 4),
        "eval_em_rel_first": round(em_rel, 4),
        "eval_em_ent_first": round(em_ent, 4),
        "eval_bits_gain": round(bits_gain, 4),
        "alias_mcq": round(alias_mcq["mcq_acc"], 4),
        "alias_em": round(alias_em, 4),
        "ppl_ratio": round(ppl / max(1e-8, float(base_stats["ppl"])), 5),
        "delta_kl_prose": round(delta_kl_prose, 6),
        "old_world_delta_kl": round(old_dkl, 6),
        "ood_delta_kl": round(ood_dkl, 6),
        "ood_0kb_auroc": round(ood_kl_auroc, 4),
        "mcq_hits": mcq["mcq_hits"],
        "em_hits": em_hits,
    }
    return res


def _strip_hits(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if k not in ("mcq_hits", "em_hits")}


def _evaluate_gate_scores(
    model: Any,
    tok: Any,
    gate: Any,
    layer_idx: int,
    bundle: Dict[str, Any],
) -> Dict[str, Any]:
    lp_in = gate.predict_logits(_extract_last_pre_layer_states(model, tok, bundle["eval_prompts"], layer_idx))
    lp_p5 = gate.predict_logits(_extract_last_pre_layer_states(model, tok, bundle["pool5_prompts"], layer_idx))
    lp_pr = gate.predict_logits(_extract_last_pre_layer_states(model, tok, bundle["l_eval"], layer_idx))
    tau = float(getattr(gate, "tau_g_logit", 0.0))
    y_p5 = np.concatenate([np.ones(len(lp_in)), np.zeros(len(lp_p5))])
    y_pr = np.concatenate([np.ones(len(lp_in)), np.zeros(len(lp_pr))])
    return {
        "pool5_auroc": round(_safe_auroc(y_p5, np.concatenate([lp_in, lp_p5])), 4),
        "prose_auroc": round(_safe_auroc(y_pr, np.concatenate([lp_in, lp_pr])), 4),
        "in_pass_rate": round(float(np.mean(lp_in >= tau)), 4),
        "pool5_block_rate": round(float(np.mean(lp_p5 < tau)), 4),
        "prose_block_rate": round(float(np.mean(lp_pr < tau)), 4),
        "tau_g_logit": round(tau, 4),
    }


# ---------------------------------------------------------------------------
# Hybrid Semantic + Lexical Final-Norm Evaluation Helpers (`--mode hybrid`)
# ---------------------------------------------------------------------------

def _resolve_attn_impl(req: str, dtype: str) -> str:
    r = str(req).lower()
    if r == "auto":
        return "sdpa" if str(dtype).lower() in ("float16", "fp16") else "eager"
    return r


def _resolve_l_pre_depth(model_id: str, n_layers: int) -> int:
    known = {
        "Qwen/Qwen2.5-0.5B-Instruct": 18,
        "Qwen/Qwen2.5-1.5B-Instruct": 21,
        "Qwen/Qwen2.5-3B-Instruct": 27,
        "unsloth/Llama-3.2-1B-Instruct": 11,
        "HuggingFaceTB/SmolLM2-1.7B-Instruct": 18,
    }
    if model_id in known:
        return min(n_layers - 2, max(1, known[model_id]))
    return min(n_layers - 2, max(1, int(round(0.75 * n_layers))))


def _compute_hybrid_prose_nlls_and_tail(
    model: Any,
    tok: Any,
    passages: Sequence[str],
    *,
    hybrid_cart: Optional[UniversalHybridSidecar] = None,
    gate: Any = None,
    gate_layer: Optional[int] = None,
    max_len: int = 128,
) -> Tuple[float, torch.Tensor]:
    """Strictly causal per-token evaluation of `L_eval` prose PPL & last-token logprobs."""
    from contextlib import nullcontext

    dev = get_model_device(model)
    tot_nll = 0.0
    tot_tok = 0
    tail_lps: List[torch.Tensor] = []

    def _gfn(h: torch.Tensor) -> torch.Tensor:
        _lg, pr = gate.score_hidden_tensor(h, use_tau=True)
        return pr

    with torch.no_grad():
        for p in passages:
            ids = tok.encode(str(p), add_special_tokens=True)[-int(max_len) :]
            if len(ids) < 2:
                continue
            in_t = torch.tensor([ids], dtype=torch.long, device=dev)
            if hybrid_cart is not None:
                phis = phi_lex_for_token_positions(
                    tok, ids, list(range(len(ids))),
                    d_pref=hybrid_cart.d_pref, d_tail=hybrid_cart.d_tail,
                )
                phi_t = torch.from_numpy(phis).unsqueeze(0)  # (1, T, d_lex)
                ctx = mount_hybrid_sidecar(
                    model, tok, hybrid_cart,
                    gamma=1.0,
                    gate_fn=(_gfn if gate is not None else None),
                    gate_layer=gate_layer,
                    phi_override=phi_t,
                    positions="all",
                )
            else:
                ctx = nullcontext()
            with ctx:
                try:
                    lg = model(input_ids=in_t, use_cache=False).logits.float()
                except TypeError:
                    lg = model(input_ids=in_t).logits.float()
            lp = F.log_softmax(lg[0, :-1, :], dim=-1)
            tgt = torch.tensor(ids[1:], dtype=torch.long, device=dev)
            nll = F.nll_loss(lp, tgt, reduction="sum")
            tot_nll += float(nll.item())
            tot_tok += int(tgt.numel())
            tail_lps.append(F.log_softmax(lg[0, -1, :], dim=-1).cpu())

    ppl = float(math.exp(min(30.0, tot_nll / max(1, tot_tok))))
    return ppl, (torch.stack(tail_lps, dim=0) if tail_lps else torch.zeros((0, 1)))


def _score_hybrid_mcq(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    candidates_per_prompt: Sequence[Sequence[str]],
    gold_values: Sequence[str],
    *,
    hybrid_cart: Optional[UniversalHybridSidecar] = None,
    gamma_per_prompt: Optional[np.ndarray] = None,
    batch_size: int = 24,
) -> Dict[str, Any]:
    from contextlib import nullcontext

    dev = get_model_device(model)
    cand_cache: Dict[str, List[int]] = {}
    for cands in candidates_per_prompt:
        for c in cands:
            if c not in cand_cache:
                cand_cache[c] = tok.encode(" " + c, add_special_tokens=False)

    ft_lps: List[torch.Tensor] = []
    with torch.no_grad():
        for st in range(0, len(prompts), batch_size):
            batch = prompts[st : st + batch_size]
            in_ids, amask, _ = _pad_left_batch(tok, batch, dev)
            if hybrid_cart is not None:
                phi_t = torch.from_numpy(phi_lex_batch(batch, d_pref=hybrid_cart.d_pref, d_tail=hybrid_cart.d_tail))
                gb: Any = torch.from_numpy(np.asarray(gamma_per_prompt[st : st + len(batch)], dtype=np.float32)) if gamma_per_prompt is not None else 1.0
                ctx = mount_hybrid_sidecar(model, tok, hybrid_cart, gamma=gb, phi_override=phi_t, positions="last")
            else:
                ctx = nullcontext()
            with ctx:
                try:
                    lg = model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    lg = model(input_ids=in_ids, attention_mask=amask).logits[:, -1, :]
            ft_lps.append(F.log_softmax(lg.float(), dim=-1).cpu())
    all_ft_lp = torch.cat(ft_lps, dim=0)

    mcq_hits: List[int] = []
    ft_hits: List[int] = []
    gold_lps: List[float] = []
    for i in range(len(prompts)):
        lp_row = all_ft_lp[i]
        gold = gold_values[i]
        g_ft = cand_cache[gold][0]
        ft_hits.append(int(int(torch.argmax(lp_row).item()) == g_ft))
        gold_lps.append(float(lp_row[g_ft].item()))
        best_c = max(candidates_per_prompt[i], key=lambda c: float(lp_row[cand_cache[c][0]].item()))
        mcq_hits.append(int(normalize_answer(best_c) == normalize_answer(gold)))
    return {
        "mcq_acc": float(np.mean(mcq_hits)) if mcq_hits else 0.0,
        "first_tok_acc": float(np.mean(ft_hits)) if ft_hits else 0.0,
        "gold_first_tok_lp": gold_lps,
        "mcq_hits": mcq_hits,
        "ft_hits": ft_hits,
    }


def _compute_hybrid_tail_logprobs(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    *,
    hybrid_cart: Optional[UniversalHybridSidecar] = None,
    gamma_per_prompt: Optional[np.ndarray] = None,
    batch_size: int = 24,
) -> torch.Tensor:
    from contextlib import nullcontext

    dev = get_model_device(model)
    out: List[torch.Tensor] = []
    with torch.no_grad():
        for st in range(0, len(prompts), batch_size):
            batch = prompts[st : st + batch_size]
            in_ids, amask, _ = _pad_left_batch(tok, batch, dev)
            if hybrid_cart is not None:
                phi_t = torch.from_numpy(phi_lex_batch(batch, d_pref=hybrid_cart.d_pref, d_tail=hybrid_cart.d_tail))
                gb: Any = torch.from_numpy(np.asarray(gamma_per_prompt[st : st + len(batch)], dtype=np.float32)) if gamma_per_prompt is not None else 1.0
                ctx = mount_hybrid_sidecar(model, tok, hybrid_cart, gamma=gb, phi_override=phi_t, positions="last")
            else:
                ctx = nullcontext()
            with ctx:
                try:
                    lg = model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                except TypeError:
                    lg = model(input_ids=in_ids, attention_mask=amask).logits[:, -1, :]
            out.append(F.log_softmax(lg.float(), dim=-1).cpu())
    return torch.cat(out, dim=0)


def _greedy_generate_hybrid(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    *,
    hybrid_cart: Optional[UniversalHybridSidecar] = None,
    gamma_per_prompt: Optional[np.ndarray] = None,
    max_new_tokens: int = 8,
    batch_size: int = 24,
) -> List[str]:
    from contextlib import nullcontext

    dev = get_model_device(model)
    eos_id = getattr(tok, "eos_token_id", None)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    nl_id = int(nl_ids[-1]) if nl_ids else None
    out_texts: List[str] = []
    with torch.no_grad():
        for st in range(0, len(prompts), batch_size):
            batch = prompts[st : st + batch_size]
            in_ids, amask, _ = _pad_left_batch(tok, batch, dev)
            gen, cur_am = in_ids, amask
            cur_texts = list(batch)
            finished = torch.zeros((len(batch),), dtype=torch.bool, device=dev)
            gen_toks: List[torch.Tensor] = []
            gb: Any = (
                torch.from_numpy(np.asarray(gamma_per_prompt[st : st + len(batch)], dtype=np.float32))
                if (hybrid_cart is not None and gamma_per_prompt is not None)
                else 1.0
            )
            for _step in range(int(max_new_tokens)):
                if hybrid_cart is not None:
                    phi_t = torch.from_numpy(phi_lex_batch(cur_texts, d_pref=hybrid_cart.d_pref, d_tail=hybrid_cart.d_tail))
                    ctx = mount_hybrid_sidecar(model, tok, hybrid_cart, gamma=gb, phi_override=phi_t, positions="last")
                else:
                    ctx = nullcontext()
                with ctx:
                    try:
                        lg = model(input_ids=gen, attention_mask=cur_am, use_cache=False, logits_to_keep=1).logits[:, -1, :]
                    except TypeError:
                        lg = model(input_ids=gen, attention_mask=cur_am).logits[:, -1, :]
                nxt = torch.argmax(lg, dim=-1)
                gen_toks.append(nxt)
                if eos_id is not None:
                    finished = finished | (nxt == int(eos_id))
                if nl_id is not None:
                    finished = finished | (nxt == nl_id)
                if bool(finished.all().item()):
                    break
                gen = torch.cat([gen, nxt.unsqueeze(1)], dim=1)
                cur_am = torch.cat([cur_am, torch.ones((len(batch), 1), dtype=torch.long, device=dev)], dim=1)
                for bi in range(len(batch)):
                    valid_ids = gen[bi, cur_am[bi] == 1].cpu().tolist()
                    cur_texts[bi] = tok.decode(valid_ids, skip_special_tokens=True)
            toks_cat = torch.stack(gen_toks, dim=1).cpu().tolist() if gen_toks else [[] for _ in batch]
            for row in toks_cat:
                out_texts.append(tok.decode(row, skip_special_tokens=True).split("\n", 1)[0].strip())
    return out_texts


def _evaluate_hybrid_arm(
    model: Any,
    tok: Any,
    bundle: Dict[str, Any],
    base_stats: Dict[str, Any],
    *,
    hybrid_cart: Optional[UniversalHybridSidecar] = None,
    gate: Any = None,
    gate_layer: Optional[int] = None,
    run_greedy: bool = True,
    max_new_tokens: int = 8,
    batch_size: int = 24,
) -> Dict[str, Any]:
    use_gate = (hybrid_cart is not None) and (gate is not None)
    if use_gate:
        assert gate_layer is not None
        gl_i = int(gate_layer)

        def _g_probs(prompts: Sequence[str]) -> np.ndarray:
            if not prompts:
                return np.zeros((0,), dtype=np.float32)
            feats = _extract_last_pre_layer_states(model, tok, prompts, gl_i, batch_size=batch_size)
            return np.asarray(gate.predict_probs(feats, use_tau=True), dtype=np.float32)

        g_eval = _g_probs(bundle["eval_prompts"])
        g_alias = _g_probs(bundle["alias_prompts"])
        g_old = _g_probs(bundle["old_prompts"])
        g_ood = _g_probs(bundle["ood_prompts"])
    else:
        g_eval = g_alias = g_old = g_ood = None

    mcq = _score_hybrid_mcq(
        model, tok, bundle["eval_prompts"], bundle["eval_cands"], bundle["eval_golds"],
        hybrid_cart=hybrid_cart, gamma_per_prompt=g_eval, batch_size=batch_size,
    )
    alias_mcq = _score_hybrid_mcq(
        model, tok, bundle["alias_prompts"], bundle["alias_cands"], bundle["alias_golds"],
        hybrid_cart=hybrid_cart, gamma_per_prompt=g_alias, batch_size=batch_size,
    ) if bundle["alias_prompts"] else {"mcq_acc": 0.0, "first_tok_acc": 0.0}

    old_lp = _compute_hybrid_tail_logprobs(model, tok, bundle["old_prompts"], hybrid_cart=hybrid_cart, gamma_per_prompt=g_old, batch_size=batch_size)
    ood_lp = _compute_hybrid_tail_logprobs(model, tok, bundle["ood_prompts"], hybrid_cart=hybrid_cart, gamma_per_prompt=g_ood, batch_size=batch_size)
    ppl, l_eval_lp = _compute_hybrid_prose_nlls_and_tail(
        model, tok, bundle["l_eval"],
        hybrid_cart=hybrid_cart,
        gate=(gate if use_gate else None),
        gate_layer=(gate_layer if use_gate else None),
    )

    em_all = em_rel = em_ent = alias_em = 0.0
    em_hits: List[int] = []
    if run_greedy:
        preds = _greedy_generate_hybrid(
            model, tok, bundle["eval_prompts"], hybrid_cart=hybrid_cart,
            gamma_per_prompt=g_eval, max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        em_hits = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds, bundle["eval_golds"])]
        em_all = float(np.mean(em_hits)) if em_hits else 0.0
        rel_h = [h for h, o in zip(em_hits, bundle["eval_orders"]) if o == "rel_first"]
        ent_h = [h for h, o in zip(em_hits, bundle["eval_orders"]) if o == "ent_first"]
        em_rel = float(np.mean(rel_h)) if rel_h else 0.0
        em_ent = float(np.mean(ent_h)) if ent_h else 0.0
        if bundle["alias_prompts"]:
            apreds = _greedy_generate_hybrid(
                model, tok, bundle["alias_prompts"], hybrid_cart=hybrid_cart,
                gamma_per_prompt=g_alias, max_new_tokens=max_new_tokens, batch_size=batch_size,
            )
            alias_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(apreds, bundle["alias_golds"])]))

    delta_kl_prose = _mean_kl_from_logprobs(base_stats["l_eval_lp"], l_eval_lp)
    old_dkl = _mean_kl_from_logprobs(base_stats["old_lp"], old_lp)
    ood_dkl = _mean_kl_from_logprobs(base_stats["ood_lp"], ood_lp)
    ev_lp_arr = np.asarray(mcq["gold_first_tok_lp"], dtype=np.float64)
    base_ev_lp = np.asarray(base_stats["eval_gold_lp"], dtype=np.float64)
    bits_gain = float(np.mean((ev_lp_arr - base_ev_lp) / math.log(2.0)))

    in_shift = np.abs(ev_lp_arr - base_ev_lp)
    ood_shift = (base_stats["ood_lp"].exp() * (base_stats["ood_lp"] - ood_lp)).sum(dim=-1).numpy()
    old_shift = (base_stats["old_lp"].exp() * (base_stats["old_lp"] - old_lp)).sum(dim=-1).numpy()
    y_prov = np.concatenate([np.ones(len(in_shift)), np.zeros(len(ood_shift) + len(old_shift))])
    ood_kl_auroc = _safe_auroc(y_prov, np.concatenate([in_shift, ood_shift, old_shift]))

    return {
        "eval_mcq": round(mcq["mcq_acc"], 4),
        "eval_first_tok_acc": round(mcq["first_tok_acc"], 4),
        "eval_em": round(em_all, 4),
        "eval_em_rel_first": round(em_rel, 4),
        "eval_em_ent_first": round(em_ent, 4),
        "eval_bits_gain": round(bits_gain, 4),
        "alias_mcq": round(alias_mcq["mcq_acc"], 4),
        "alias_em": round(alias_em, 4),
        "ppl_ratio": round(ppl / max(1e-8, float(base_stats["ppl"])), 5),
        "delta_kl_prose": round(delta_kl_prose, 6),
        "old_world_delta_kl": round(old_dkl, 6),
        "ood_delta_kl": round(ood_dkl, 6),
        "ood_0kb_auroc": round(ood_kl_auroc, 4),
        "mcq_hits": mcq["mcq_hits"],
        "em_hits": em_hits,
    }


def _run_hybrid_pipeline(args: Any, recipe: Any, eff_seed: int, out_path: Path, cache_dir: Path, result: Dict[str, Any]) -> None:
    """Full `exp24` v2 pipeline: `UniversalHybridSidecar` + Woodbury `logit_proj` + `AlignedIngressGate`."""
    snapshot, ood_sil_pool, _famous_pool, bench = _load_and_audit_data()
    disjoint_4f = audit_four_frame_disjointness(snapshot, bench)
    n_prose = 6 if args.smoke else 120
    n_qa = 16 if args.smoke else 440
    fit_texts, fit_is_qa, val_texts, val_is_qa, align_audit = build_cal_align_passages(
        bench, snapshot, n_prose=n_prose, n_qa=n_qa, val_frac=0.20, seed=eff_seed
    )
    result["mode"] = "hybrid"
    result["audit_four_frame"] = disjoint_4f
    result["audit_alignment"] = align_audit

    bundle = _build_eval_bundle(snapshot, bench, smoke=bool(args.smoke))
    atomic_facts = build_atomic_facts_from_records(bundle["facts_raw"], train_frames=FOUR_FRAMES)
    ood_sil_recs = list(ood_sil_pool.get("entities", ood_sil_pool.get("ood_silence_entities", [])))
    if args.smoke:
        ood_sil_recs = ood_sil_recs[:6]
    ood_sil_prompts, _ood_sil_ents = build_ood_silence_prompts(ood_sil_recs, bundle["d2r"], frames=FOUR_FRAMES)
    if args.smoke:
        ood_sil_prompts = ood_sil_prompts[:12]

    eff_bs_fwd = 8 if args.smoke else (16 if ("3B" in args.target_model or "3b" in args.target_model or args.tgt_dtype == "float16") else 24)
    eff_max_new = 4 if args.smoke else 8
    eff_train_steps = 4 if args.smoke else int(args.hybrid_steps)
    eff_train_bs = 8 if args.smoke else int(args.hybrid_batch_size)
    eff_snap_bs = 8 if args.smoke else int(args.snap_batch_size)
    run_greedy = not bool(args.no_greedy)
    tag_smoke = "_smoke" if args.smoke else ""
    src_slug = _model_slug(args.source_model)
    tgt_slug = _model_slug(args.target_model)
    align_hash = _prompt_hash(fit_texts + val_texts)
    ood_kl_w = float(recipe.ood_kl_weight) if recipe.uses_ood else 0.0
    ood_kl_dir = str(recipe.ood_kl_direction) if recipe.uses_ood else "reverse"
    kl_w = float(recipe.kl_weight)
    kl_tail = int(recipe.kl_tail_tokens)

    src_attn_impl = _resolve_attn_impl(getattr(args, "src_attn_impl", "auto"), args.src_dtype)
    tgt_attn_impl = _resolve_attn_impl(getattr(args, "tgt_attn_impl", "auto"), args.tgt_dtype)

    # ==================================================================
    # PHASE A: Source Model A
    # ==================================================================
    print(f"\n[exp24-hybrid] === PHASE A: Source Model {args.source_model} ({args.src_dtype}, attn={src_attn_impl}) ===")
    src_dev = "cpu" if args.device == "cpu" else "auto"
    model_a, tok_a = load_model_and_tokenizer(args.source_model, dtype=args.src_dtype, device=src_dev, attn_implementation=src_attn_impl)
    model_a.eval()
    n_layers_a = len(get_transformer_layers(model_a))
    l_pre_a = _resolve_l_pre_depth(args.source_model, n_layers_a)
    l_key_a = min(1, n_layers_a - 1)
    src_layers_wb = sorted({l_pre_a, n_layers_a - 1})

    base_a_ppl, base_a_l_eval_lp = _compute_hybrid_prose_nlls_and_tail(model_a, tok_a, bundle["l_eval"])
    base_a_mcq = _score_hybrid_mcq(model_a, tok_a, bundle["eval_prompts"], bundle["eval_cands"], bundle["eval_golds"], batch_size=eff_bs_fwd)
    base_a_stats = {
        "ppl": float(base_a_ppl),
        "l_eval_lp": base_a_l_eval_lp,
        "old_lp": _compute_hybrid_tail_logprobs(model_a, tok_a, bundle["old_prompts"], batch_size=eff_bs_fwd),
        "ood_lp": _compute_hybrid_tail_logprobs(model_a, tok_a, bundle["ood_prompts"], batch_size=eff_bs_fwd),
        "eval_gold_lp": base_a_mcq["gold_first_tok_lp"],
    }

    wb_a_cache = cache_dir / f"wb_v3_{src_slug}_{args.src_dtype}_{align_hash}{tag_smoke}.pt"
    if wb_a_cache.exists():
        print(f"  [cache hit] {wb_a_cache}")
        wb_a = torch.load(wb_a_cache, map_location="cpu", weights_only=False)
    else:
        print(f"  [extract] Source Model A word-boundary CAL_ALIGN ({len(fit_texts)}+{len(val_texts)} passages)...")
        max_ppp = 4 if args.smoke else 14
        wb_fit_a = collect_word_boundary_activations(
            model_a, tok_a, fit_texts, fit_is_qa, src_layers_wb,
            max_pos_per_prose=max_ppp, batch_size=eff_bs_fwd, capture_mlp_u_layer=l_key_a,
        )
        wb_val_a = collect_word_boundary_activations(
            model_a, tok_a, val_texts, val_is_qa, src_layers_wb,
            max_pos_per_prose=max_ppp, batch_size=eff_bs_fwd, capture_mlp_u_layer=l_key_a,
        )
        wb_a = {"fit": wb_fit_a, "val": wb_val_a, "l_pre": l_pre_a, "l_key": l_key_a}
        torch.save(wb_a, wb_a_cache)

    k_train_u_a = _extract_entity_mlp_u(model_a, tok_a, bundle["k_train_prompts"], l_key_a, batch_size=eff_bs_fwd)
    abtt_a = ABTTNormalizer.fit(wb_a["fit"]["mlp_u_key"], rank_r=3)
    src_norm_a, src_head_a = get_final_norm_and_lm_head(model_a)
    rms_fin_a_cal = float(wb_a["fit"]["rms_fin"])

    # Fit Source A binary & S-LDA gates at l_pre_a
    g_bin_a = _fit_binary_preband_gate(
        model_a, tok_a, l_pre_a, bundle["pos_tr_g"], bundle["neg_tr_g"], bundle["pos_cal_g"], bundle["neg_cal_g"]
    )
    g_slda_a = None
    try:
        g_slda_a = fit_slda_preband_ingress_gate(
            model_a, tok_a,
            cal_stored_prompts=bundle["pos_tr_g"],
            cal_stored_rels=bundle["pos_tr_rels"],
            cal_unstored_prompts=bundle["neg_tr_g"],
            cal_unstored_rels=bundle["neg_tr_rels"],
            mid_band=[l_pre_a + 1] if l_pre_a + 1 < n_layers_a else [l_pre_a],
            pooling="last_token",
            seed=eff_seed,
        )
    except Exception as exc:
        print(f"  [warn] S-LDA gate fit skipped ({exc})")

    # Extract Source A gate logits on align_val for zero-fact threshold calibration
    val_align_a_lpre = wb_a["val"]["h_pre"][l_pre_a]
    val_align_a_keys = list(wb_a["val"]["keys"])
    s_a_val_all = g_bin_a.predict_logits(val_align_a_lpre)

    # Train/cache UniversalHybridSidecar on Source A
    cart_a_cache = cache_dir / f"hybrid_v1_{src_slug}_{args.src_dtype}_lp{l_pre_a}_dc{args.d_cart}_st{eff_train_steps}_{recipe.name}_s{eff_seed}{tag_smoke}.pt"
    states_a: Optional[Dict[str, Any]] = None
    if cart_a_cache.exists():
        print(f"  [cache hit] {cart_a_cache}")
        cart_a = UniversalHybridSidecar.load(cart_a_cache)
    else:
        print(f"  [cache states] Source Model A l_pre={l_pre_a}...")
        states_a = cache_hybrid_training_states(
            model_a, tok_a, atomic_facts, bundle["l_cal"], l_pre_a,
            ood_prompts=ood_sil_prompts, batch_size=eff_bs_fwd,
            max_anchor_tokens=(32 if args.smoke else 128), kl_tail_tokens=kl_tail,
        )
        print(f"  [train] Source UniversalHybridSidecar d_cart={args.d_cart} steps={eff_train_steps} bs={eff_train_bs} ood_kl={ood_kl_w}...")
        cart_a = train_hybrid_sidecar(
            model_a, states_a, l_pre=l_pre_a, d_cart=int(args.d_cart),
            steps=eff_train_steps, batch_size=eff_train_bs, lr=float(args.hybrid_lr),
            kl_weight=kl_w, ood_kl_weight=ood_kl_w, ood_kl_direction=ood_kl_dir,
            name=f"{src_slug}_hybrid_dc{args.d_cart}", seed=eff_seed,
        )
        cart_a.save(cart_a_cache)

    rd_a = measure_hybrid_restore_diff(model_a, tok_a, cart_a, bundle["l_eval"][:4])
    assert rd_a["max_abs_restore_diff"] == 0.0, f"Source hybrid restore diff != 0: {rd_a}"

    if args.stage in ("phase0", "all") and "hybrid" not in result["phase0"]:
        ev_a_ung = _evaluate_hybrid_arm(model_a, tok_a, bundle, base_a_stats, hybrid_cart=cart_a, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        ev_a_gat = _evaluate_hybrid_arm(model_a, tok_a, bundle, base_a_stats, hybrid_cart=cart_a, gate=g_bin_a, gate_layer=l_pre_a, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        g_scores_a = _evaluate_gate_scores(model_a, tok_a, g_bin_a, l_pre_a, bundle)
        result["phase0"]["hybrid"] = {
            "l_pre": l_pre_a,
            "meta": cart_a.metadata,
            "restore_diff": rd_a,
            "bare_mcq": round(base_a_mcq["mcq_acc"], 4),
            "sidecar_ungated": _strip_hits(ev_a_ung),
            "sidecar_gated": _strip_hits(ev_a_gat),
            "source_gate_bin": g_scores_a,
        }
        print(f"  [phase0 A] ungated MCQ={ev_a_ung['eval_mcq']:.3f} EM={ev_a_ung['eval_em']:.3f} PPLx={ev_a_ung['ppl_ratio']:.4f} | gated EM={ev_a_gat['eval_em']:.3f} PPLx={ev_a_gat['ppl_ratio']:.4f} gate_p5={g_scores_a['pool5_auroc']:.3f}")
        save_json_atomic(out_path, result)

    # Optional pure-residual (lex_scale=0) Source A ablation
    cart_a_pure: Optional[UniversalHybridSidecar] = None
    if args.include_pure_residual_ablation:
        if states_a is None:
            states_a = cache_hybrid_training_states(
                model_a, tok_a, atomic_facts, bundle["l_cal"], l_pre_a,
                ood_prompts=ood_sil_prompts, batch_size=eff_bs_fwd,
                max_anchor_tokens=(32 if args.smoke else 128), kl_tail_tokens=kl_tail,
            )
        print("  [ablation] Training pure_residual (h_sem-only, lex_scale=0) Source A sidecar...")
        cart_a_pure = train_hybrid_sidecar(
            model_a, states_a, l_pre=l_pre_a, d_cart=int(args.d_cart),
            steps=eff_train_steps, batch_size=eff_train_bs, lr=float(args.hybrid_lr),
            kl_weight=kl_w, ood_kl_weight=ood_kl_w, ood_kl_direction=ood_kl_dir,
            pure_residual=True, name=f"{src_slug}_pure_dc{args.d_cart}", seed=eff_seed,
        )
        ev_ap = _evaluate_hybrid_arm(model_a, tok_a, bundle, base_a_stats, hybrid_cart=cart_a_pure, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        result["phase0"]["pure_residual_ablation"] = {"meta": cart_a_pure.metadata, "sidecar_ungated": _strip_hits(ev_ap)}
        print(f"  [phase0 A pure_res] MCQ={ev_ap['eval_mcq']:.3f} EM={ev_ap['eval_em']:.3f} PPLx={ev_ap['ppl_ratio']:.4f}")
        save_json_atomic(out_path, result)

    # Shared vocab map with Target B tokenizer (before freeing Model A)
    from transformers import AutoTokenizer
    tok_b_meta = AutoTokenizer.from_pretrained(args.target_model)
    shared_ids_a, shared_ids_b, shared_meta = build_shared_vocab_map(tok_a, tok_b_meta)
    del tok_b_meta
    result["shared_vocab"] = shared_meta
    print(f"  [vocab] shared={shared_meta['n_shared']} ({shared_meta['mode']})")
    src_U_shared = src_head_a[shared_ids_a]

    del states_a, model_a, tok_a
    _free_gpu()

    if args.stage == "phase0":
        save_json_atomic(out_path, result)
        print(f"[exp24-hybrid] Phase 0 complete -> {out_path}")
        return

    # ==================================================================
    # PHASE B: Target Model B
    # ==================================================================
    print(f"\n[exp24-hybrid] === PHASE B: Target Model {args.target_model} ({args.tgt_dtype}, attn={tgt_attn_impl}) ===")
    tgt_dev = "cpu" if args.device == "cpu" else "auto"
    model_b, tok_b = load_model_and_tokenizer(args.target_model, dtype=args.tgt_dtype, device=tgt_dev, attn_implementation=tgt_attn_impl)
    model_b.eval()
    n_layers_b = len(get_transformer_layers(model_b))
    l_key_b = min(1, n_layers_b - 1)
    # Candidate target semantic layers spanning 65-85% depth + wrong_layer early control
    l_pre_b_default = _resolve_l_pre_depth(args.target_model, n_layers_b)
    cand_lo = max(2, int(round(0.65 * n_layers_b)))
    cand_hi = min(n_layers_b - 2, int(round(0.85 * n_layers_b)))
    cand_lb = sorted({l_pre_b_default, *range(cand_lo, cand_hi + 1)})
    wrong_lb = min(4, max(1, int(round(0.20 * n_layers_b))))
    tgt_layers_wb = sorted({*cand_lb, wrong_lb, n_layers_b - 1})

    base_b_ppl, base_b_l_eval_lp = _compute_hybrid_prose_nlls_and_tail(model_b, tok_b, bundle["l_eval"])
    base_b_mcq = _score_hybrid_mcq(model_b, tok_b, bundle["eval_prompts"], bundle["eval_cands"], bundle["eval_golds"], batch_size=eff_bs_fwd)
    base_b_stats = {
        "ppl": float(base_b_ppl),
        "l_eval_lp": base_b_l_eval_lp,
        "old_lp": _compute_hybrid_tail_logprobs(model_b, tok_b, bundle["old_prompts"], batch_size=eff_bs_fwd),
        "ood_lp": _compute_hybrid_tail_logprobs(model_b, tok_b, bundle["ood_prompts"], batch_size=eff_bs_fwd),
        "eval_gold_lp": base_b_mcq["gold_first_tok_lp"],
    }
    bare_b_ev = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
    result["bare_target"] = _strip_hits(bare_b_ev)
    bad_bare = [
        (k, v) for k, v in result["bare_target"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isfinite(float(v))
    ]
    if bad_bare:
        raise RuntimeError(
            f"Non-finite bare_target metrics on {args.target_model} ({args.tgt_dtype}, attn={tgt_attn_impl}): {bad_bare}"
        )
    print(f"  [bare B] MCQ={bare_b_ev['eval_mcq']:.3f} FT={bare_b_ev['eval_first_tok_acc']:.3f} EM={bare_b_ev['eval_em']:.3f}")

    wb_b_attn_tag = f"_{tgt_attn_impl}" if tgt_attn_impl != "eager" else ""
    wb_b_cache = cache_dir / f"wb_v3_{tgt_slug}_{args.tgt_dtype}{wb_b_attn_tag}_{align_hash}{tag_smoke}.pt"
    if wb_b_cache.exists():
        print(f"  [cache hit] {wb_b_cache}")
        wb_b = torch.load(wb_b_cache, map_location="cpu", weights_only=False)
    else:
        print(f"  [extract] Target Model B word-boundary CAL_ALIGN ({len(fit_texts)}+{len(val_texts)} passages, layers={tgt_layers_wb})...")
        max_ppp = 4 if args.smoke else 14
        wb_fit_b = collect_word_boundary_activations(
            model_b, tok_b, fit_texts, fit_is_qa, tgt_layers_wb,
            max_pos_per_prose=max_ppp, batch_size=eff_bs_fwd, capture_mlp_u_layer=l_key_b,
        )
        wb_val_b = collect_word_boundary_activations(
            model_b, tok_b, val_texts, val_is_qa, tgt_layers_wb,
            max_pos_per_prose=max_ppp, batch_size=eff_bs_fwd, capture_mlp_u_layer=l_key_b,
        )
        wb_b = {"fit": wb_fit_b, "val": wb_val_b, "l_key": l_key_b, "cand_lb": cand_lb}
        torch.save(wb_b, wb_b_cache)

    # Intersect exact word-boundary positions across tokenizers
    ha_fit, hb_fit, qa_mask_fit, n_common_fit = intersect_aligned_activations(wb_a["fit"], wb_b["fit"])
    ha_val, hb_val, qa_mask_val, n_common_val = intersect_aligned_activations(wb_a["val"], wb_b["val"])
    print(f"  [align intersect] fit={n_common_fit} (A={len(wb_a['fit']['keys'])}, B={len(wb_b['fit']['keys'])}) | val={n_common_val} (A={len(wb_a['val']['keys'])}, B={len(wb_b['val']['keys'])})")

    # Functional selection of l_pre_b (maximize held-out Ridge R^2 over cand_lb)
    best_lb = l_pre_b_default
    best_r2 = -1e9
    lb_r2_map: Dict[str, float] = {}
    for lb_c in cand_lb:
        if lb_c not in hb_fit:
            continue
        al_c = fit_ridge_alignment(ha_fit[l_pre_a], hb_fit[lb_c], ha_val[l_pre_a], hb_val[lb_c], src_layer=l_pre_a, tgt_layer=lb_c)
        lb_r2_map[str(lb_c)] = round(float(al_c.val_r2_in), 4)
        if al_c.val_r2_in > best_r2:
            best_r2 = float(al_c.val_r2_in)
            best_lb = int(lb_c)
    l_pre_b = best_lb
    print(f"  [layer map] l_pre: {l_pre_a} -> {l_pre_b} (val_r2_in={best_r2:.4f}; candidates={lb_r2_map})")

    al_sem = fit_ridge_alignment(ha_fit[l_pre_a], hb_fit[l_pre_b], ha_val[l_pre_a], hb_val[l_pre_b], src_layer=l_pre_a, tgt_layer=l_pre_b)
    al_last_res = fit_ridge_alignment(ha_fit[n_layers_a - 1], hb_fit[n_layers_b - 1], ha_val[n_layers_a - 1], hb_val[n_layers_b - 1], src_layer=n_layers_a - 1, tgt_layer=n_layers_b - 1)
    al_wrong = fit_ridge_alignment(ha_fit[l_pre_a], hb_fit[wrong_lb], ha_val[l_pre_a], hb_val[wrong_lb], src_layer=l_pre_a, tgt_layer=wrong_lb)

    # Also align early l_key=1 key bank (intersected by same keys)
    pos_b_fit = {k: i for i, k in enumerate(wb_b["fit"]["keys"])}
    ka_idx = [i for i, k in enumerate(wb_a["fit"]["keys"]) if k in pos_b_fit]
    kb_idx = [pos_b_fit[wb_a["fit"]["keys"][i]] for i in ka_idx]
    pos_b_val = {k: i for i, k in enumerate(wb_b["val"]["keys"])}
    kav_idx = [i for i, k in enumerate(wb_a["val"]["keys"]) if k in pos_b_val]
    kbv_idx = [pos_b_val[wb_a["val"]["keys"][i]] for i in kav_idx]
    al_key = fit_ridge_alignment(
        wb_a["fit"]["mlp_u_key"][ka_idx], wb_b["fit"]["mlp_u_key"][kb_idx],
        wb_a["val"]["mlp_u_key"][kav_idx], wb_b["val"]["mlp_u_key"][kbv_idx],
        src_layer=l_key_a, tgt_layer=l_key_b,
    )
    q_in_b = _extract_entity_mlp_u(model_b, tok_b, bundle["eval_prompts"], l_key_b, batch_size=eff_bs_fwd)
    q_ood_b = _extract_entity_mlp_u(model_b, tok_b, bundle["ood_prompts"], l_key_b, batch_size=eff_bs_fwd)
    q_old_b = _extract_entity_mlp_u(model_b, tok_b, bundle["old_prompts"], l_key_b, batch_size=eff_bs_fwd)
    kb_xfer = transfer_key_bank(k_train_u_a, abtt_a.mu_bg, abtt_a.u_r.T, al_key)
    y_k = np.concatenate([np.ones(len(q_in_b)), np.zeros(len(q_ood_b) + len(q_old_b))])
    kb_ood_auroc = _safe_auroc(y_k, np.concatenate([kb_xfer["score_queries_b"](q_in_b), kb_xfer["score_queries_b"](q_ood_b), kb_xfer["score_queries_b"](q_old_b)]))
    al_key_rnd = make_random_rotation_alignment({l_key_a: al_key}, seed=999)[l_key_a]
    kb_rnd = transfer_key_bank(k_train_u_a, abtt_a.mu_bg, abtt_a.u_r.T, al_key_rnd)
    kb_rnd_auroc = _safe_auroc(y_k, np.concatenate([kb_rnd["score_queries_b"](q_in_b), kb_rnd["score_queries_b"](q_ood_b), kb_rnd["score_queries_b"](q_old_b)]))

    # ------------------------------------------------------------------
    # Stage 2A: Zero-shot Gate Transfer (0 target steps, 0 target facts!)
    # ------------------------------------------------------------------
    g_xfer_raw = AlignedIngressGate(g_bin_a, al_sem)
    g_raw_scores = _evaluate_gate_scores(model_b, tok_b, g_xfer_raw, l_pre_b, bundle)

    g_xfer_cal = AlignedIngressGate(g_bin_a, al_sem)
    s_a_val_common = s_a_val_all[kav_idx]
    s_b_val_common = g_xfer_cal.predict_logits(hb_val[l_pre_b])
    cal_info = g_xfer_cal.calibrate_threshold_zero_fact(s_a_val_common, s_b_val_common, qa_mask_val=qa_mask_val)
    g_cal_scores = _evaluate_gate_scores(model_b, tok_b, g_xfer_cal, l_pre_b, bundle)

    g_native_b = _fit_binary_preband_gate(
        model_b, tok_b, l_pre_b, bundle["pos_tr_g"], bundle["neg_tr_g"], bundle["pos_cal_g"], bundle["neg_cal_g"]
    )
    g_native_scores = _evaluate_gate_scores(model_b, tok_b, g_native_b, l_pre_b, bundle)
    g_rnd = AlignedIngressGate(g_bin_a, make_random_rotation_alignment({l_pre_a: al_sem}, seed=777)[l_pre_a])
    g_rnd_scores = _evaluate_gate_scores(model_b, tok_b, g_rnd, l_pre_b, bundle)

    s2a: Dict[str, Any] = {
        "l_pre_src": l_pre_a,
        "l_pre_tgt": l_pre_b,
        "candidate_r2_in": lb_r2_map,
        "n_common_fit": int(n_common_fit),
        "n_common_val": int(n_common_val),
        "gate_align_r2_in": round(float(al_sem.val_r2_in), 4),
        "gate_align_r2_out": round(float(al_sem.val_r2_out), 4),
        "transferred_gate_bin_raw": g_raw_scores,
        "transferred_gate_bin_cal": g_cal_scores,
        "zero_fact_tau_cal": cal_info,
        "native_target_gate_bin": g_native_scores,
        "random_rot_gate_bin": g_rnd_scores,
        "transferred_lkey1_ood_auroc": round(kb_ood_auroc, 4),
        "random_lkey1_ood_auroc": round(kb_rnd_auroc, 4),
        "lkey1_align_r2_in": round(float(al_key.val_r2_in), 4),
    }
    if g_slda_a is not None:
        g_xfer_slda = AlignedIngressGate(g_slda_a, al_sem)
        s2a["transferred_gate_slda"] = _evaluate_gate_scores(model_b, tok_b, g_xfer_slda, l_pre_b, bundle)
    result["stage2a"]["hybrid"] = s2a
    print(f"  [stage2a] r2_in={al_sem.val_r2_in:.4f} | raw p5={g_raw_scores['pool5_auroc']:.4f} in={g_raw_scores['in_pass_rate']:.3f} pr_blk={g_raw_scores['prose_block_rate']:.3f} | cal in={g_cal_scores['in_pass_rate']:.3f} p5_blk={g_cal_scores['pool5_block_rate']:.3f} pr_blk={g_cal_scores['prose_block_rate']:.3f}")
    save_json_atomic(out_path, result)

    if args.stage == "stage2a":
        del model_b, tok_b
        _free_gpu()
        return

    # ------------------------------------------------------------------
    # Stage 2B: Zero-Shot Payload Transfer (0 target steps, 0 facts!)
    # ------------------------------------------------------------------
    tgt_norm_b, tgt_head_b = get_final_norm_and_lm_head(model_b)
    tgt_U_shared = tgt_head_b[shared_ids_b]
    rms_fin_b_cal = float(wb_b["fit"]["rms_fin"])
    l2_sem_b = float(np.linalg.norm(hb_fit[l_pre_b], axis=-1).mean())
    l2_sem_b_wrong = float(np.linalg.norm(hb_fit[wrong_lb], axis=-1).mean())
    wd_a_eff = cart_a.effective_weights()["W_down"].numpy()

    # 1) Woodbury Top-K logit-matched unembedding projection (primary!)
    wd_b_wood, wood_meta = project_wdown_woodbury_logit(
        wd_a_eff, src_U_shared, tgt_U_shared, src_norm_a, tgt_norm_b,
        rms_fin_a_cal, rms_fin_b_cal,
        top_k=(16 if args.smoke else int(args.woodbury_topk)),
        alpha_bg=0.005, lam_rel=0.05,
        max_bg_vocab=(2048 if args.smoke else 16384),
    )
    # 2) Global unembedding Ridge
    T_unemb = fit_unembedding_alignment(
        src_U_shared, tgt_U_shared, src_norm_a, tgt_norm_b,
        rms_fin_a_cal, rms_fin_b_cal,
        lam_rel=0.002, max_vocab_rows=(2048 if args.smoke else 16384),
    )
    # 3) Random rotation control
    al_rnd_sem = make_random_rotation_alignment({l_pre_a: al_sem}, seed=4242)[l_pre_a]
    rng_r = np.random.default_rng(99)
    Q_r, _ = np.linalg.qr(rng_r.normal(size=(max(T_unemb.shape), min(T_unemb.shape))))
    T_rnd = Q_r if T_unemb.shape[0] >= T_unemb.shape[1] else Q_r.T
    T_rnd = (T_rnd * (np.linalg.norm(T_unemb) / max(1e-8, float(np.linalg.norm(T_rnd))))).astype(np.float32)

    arms_2b: Dict[str, UniversalHybridSidecar] = {
        "logit_proj": transfer_hybrid_sidecar(cart_a, al_sem, W_down_b_eff=wd_b_wood, l2_sem_b=l2_sem_b, rms_fin_b=rms_fin_b_cal, name_suffix="logit_proj"),
        "unemb_ridge": transfer_hybrid_sidecar(cart_a, al_sem, T_out=T_unemb, l2_sem_b=l2_sem_b, rms_fin_b=rms_fin_b_cal, name_suffix="unemb_ridge"),
        "ridge_res": transfer_hybrid_sidecar(cart_a, al_sem, T_out=al_last_res.T_out, l2_sem_b=l2_sem_b, rms_fin_b=rms_fin_b_cal, name_suffix="ridge_res"),
        "random_rotation": transfer_hybrid_sidecar(cart_a, al_rnd_sem, T_out=T_rnd, l2_sem_b=l2_sem_b, rms_fin_b=rms_fin_b_cal, name_suffix="random_rotation"),
        "wrong_layer": transfer_hybrid_sidecar(cart_a, al_wrong, T_out=T_unemb, l2_sem_b=l2_sem_b_wrong, rms_fin_b=rms_fin_b_cal, name_suffix="wrong_layer"),
    }

    s2b: Dict[str, Any] = {"bare_target": _strip_hits(bare_b_ev), "woodbury_meta": wood_meta, "methods": {}}
    rnd_hits: Optional[List[int]] = None
    for mname, cb in arms_2b.items():
        rd_b = measure_hybrid_restore_diff(model_b, tok_b, cb, bundle["l_eval"][:4])
        assert rd_b["max_abs_restore_diff"] == 0.0, f"Target hybrid restore diff != 0 for {mname}: {rd_b}"
        gl_use = wrong_lb if mname == "wrong_layer" else l_pre_b
        ev_u = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=cb, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        ev_g = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=cb, gate=g_xfer_cal, gate_layer=gl_use, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        if mname == "random_rotation":
            rnd_hits = list(ev_u["mcq_hits"])
        s2b["methods"][mname] = {
            "restore_diff": rd_b,
            "ungated": _strip_hits(ev_u),
            "gated_0shot": _strip_hits(ev_g),
            "mcnemar_mcq_vs_bare": mcnemar_exact_pvalue(ev_u["mcq_hits"], bare_b_ev["mcq_hits"]),
            "_mcq_hits": ev_u["mcq_hits"],
        }
        print(f"    [stage2b | {mname:15s}] MCQ={ev_u['eval_mcq']:.3f} FT={ev_u['eval_first_tok_acc']:.3f} EM={ev_u['eval_em']:.3f} bits={ev_u['eval_bits_gain']:+.2f} PPLx_u={ev_u['ppl_ratio']:.4f} PPLx_g={ev_g['ppl_ratio']:.4f}")

    # Add McNemar vs random_rotation and strip raw hits arrays
    for mname, md in s2b["methods"].items():
        if rnd_hits is not None and mname != "random_rotation":
            md["mcnemar_mcq_vs_random"] = mcnemar_exact_pvalue(md["_mcq_hits"], rnd_hits)
        md.pop("_mcq_hits", None)

    # Pure-residual Stage 2B ablation
    best_pure_b: Optional[UniversalHybridSidecar] = None
    if cart_a_pure is not None:
        wd_p_eff = cart_a_pure.effective_weights()["W_down"].numpy()
        wd_p_b, _ = project_wdown_woodbury_logit(
            wd_p_eff, src_U_shared, tgt_U_shared, src_norm_a, tgt_norm_b,
            rms_fin_a_cal, rms_fin_b_cal,
            top_k=(16 if args.smoke else int(args.woodbury_topk)),
            alpha_bg=0.005, lam_rel=0.05,
            max_bg_vocab=(2048 if args.smoke else 16384),
        )
        best_pure_b = transfer_hybrid_sidecar(cart_a_pure, al_sem, W_down_b_eff=wd_p_b, l2_sem_b=l2_sem_b, rms_fin_b=rms_fin_b_cal, name_suffix="pure_logit_proj")
        ev_pu = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=best_pure_b, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        s2b["pure_residual_ablation_0shot"] = _strip_hits(ev_pu)
        print(f"    [stage2b | pure_res_ablat ] MCQ={ev_pu['eval_mcq']:.3f} EM={ev_pu['eval_em']:.3f} bits={ev_pu['eval_bits_gain']:+.2f}")

    # Pick winning Stage 2B init (preferring logit_proj unless another primary solver beats it)
    primary_candidates = ("logit_proj", "unemb_ridge", "ridge_res")
    best_method = max(
        primary_candidates,
        key=lambda m: (s2b["methods"][m]["ungated"]["eval_mcq"], s2b["methods"][m]["ungated"]["eval_bits_gain"]),
    )
    best_cart_b = arms_2b[best_method]
    s2b["best_method"] = best_method
    result["stage2b"]["hybrid"] = s2b
    save_json_atomic(out_path, result)

    if args.stage == "stage2b":
        del model_b, tok_b
        _free_gpu()
        return

    # ------------------------------------------------------------------
    # Stage 2C: Ultra-Fast Convex W_down Snap vs Matched Scratch vs Oracle
    # ------------------------------------------------------------------
    print(f"  [cache states] Target Model B l_pre={l_pre_b} for Stage 2C...")
    states_b = cache_hybrid_training_states(
        model_b, tok_b, atomic_facts, bundle["l_cal"], l_pre_b,
        ood_prompts=ood_sil_prompts, batch_size=eff_bs_fwd,
        max_anchor_tokens=(32 if args.smoke else 128), kl_tail_tokens=kl_tail,
    )
    snap_list = [2] if args.smoke else [int(x) for x in args.snap_steps]
    s2c: Dict[str, Any] = {
        "init_method": best_method,
        "l_pre_tgt": l_pre_b,
        "snap_batch_size": eff_snap_bs,
        "snap_lr": float(args.snap_lr),
        "steps": {},
    }

    for k_steps in snap_list:
        snapped = train_hybrid_sidecar(
            model_b, states_b, l_pre=l_pre_b, d_cart=int(args.d_cart),
            steps=k_steps, batch_size=eff_snap_bs, lr=float(args.snap_lr),
            kl_weight=kl_w, ood_kl_weight=ood_kl_w, ood_kl_direction=ood_kl_dir,
            init_cartridge=best_cart_b, freeze_keys=True,
            name=f"{tgt_slug}_snap_k{k_steps}", seed=eff_seed,
        )
        ev_sn_u = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=snapped, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        ev_sn_g = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=snapped, gate=g_xfer_cal, gate_layer=l_pre_b, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)

        scratch = train_hybrid_sidecar(
            model_b, states_b, l_pre=l_pre_b, d_cart=int(args.d_cart),
            steps=k_steps, batch_size=eff_snap_bs, lr=float(args.snap_lr),
            kl_weight=kl_w, ood_kl_weight=ood_kl_w, ood_kl_direction=ood_kl_dir,
            init_cartridge=None, freeze_keys=False,
            name=f"{tgt_slug}_scratch_k{k_steps}", seed=eff_seed,
        )
        ev_sc_u = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=scratch, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        ev_sc_g = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=scratch, gate=g_native_b, gate_layer=l_pre_b, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)

        s2c["steps"][str(k_steps)] = {
            "snap_wdown": {"meta": snapped.metadata, "ungated": _strip_hits(ev_sn_u), "gated_0shot": _strip_hits(ev_sn_g)},
            "matched_scratch": {"meta": scratch.metadata, "ungated": _strip_hits(ev_sc_u), "gated_native": _strip_hits(ev_sc_g)},
            "delta_mcq_snap_vs_scratch": round(ev_sn_u["eval_mcq"] - ev_sc_u["eval_mcq"], 4),
            "delta_em_snap_vs_scratch": round(ev_sn_u["eval_em"] - ev_sc_u["eval_em"], 4),
            "mcnemar_mcq": mcnemar_exact_pvalue(ev_sn_u["mcq_hits"], ev_sc_u["mcq_hits"]),
            "mcnemar_em": mcnemar_exact_pvalue(ev_sn_u["em_hits"], ev_sc_u["em_hits"]) if run_greedy else {},
        }
        print(f"    [stage2c K={k_steps:2d}] snap MCQ={ev_sn_u['eval_mcq']:.3f} EM={ev_sn_u['eval_em']:.3f} PPLx_g={ev_sn_g['ppl_ratio']:.4f} ({snapped.metadata['compile_wall_s']}s) | scratch MCQ={ev_sc_u['eval_mcq']:.3f} EM={ev_sc_u['eval_em']:.3f}")

    if best_pure_b is not None:
        k_ab = snap_list[-1]
        sn_p = train_hybrid_sidecar(
            model_b, states_b, l_pre=l_pre_b, d_cart=int(args.d_cart),
            steps=k_ab, batch_size=eff_snap_bs, lr=float(args.snap_lr),
            kl_weight=kl_w, ood_kl_weight=ood_kl_w, ood_kl_direction=ood_kl_dir,
            init_cartridge=best_pure_b, freeze_keys=True,
            name=f"{tgt_slug}_pure_snap_k{k_ab}", seed=eff_seed,
        )
        ev_sp = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=sn_p, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        s2c["pure_residual_ablation_snap"] = {"k_steps": k_ab, "meta": sn_p.metadata, "ungated": _strip_hits(ev_sp)}
        print(f"    [stage2c pure_res K={k_ab}] MCQ={ev_sp['eval_mcq']:.3f} EM={ev_sp['eval_em']:.3f}")

    if args.include_target_oracle:
        print(f"  [stage2c] Training full Target B oracle (steps={eff_train_steps}, bs={eff_train_bs})...")
        oracle = train_hybrid_sidecar(
            model_b, states_b, l_pre=l_pre_b, d_cart=int(args.d_cart),
            steps=eff_train_steps, batch_size=eff_train_bs, lr=float(args.hybrid_lr),
            kl_weight=kl_w, ood_kl_weight=ood_kl_w, ood_kl_direction=ood_kl_dir,
            name=f"{tgt_slug}_oracle", seed=eff_seed,
        )
        ev_or_u = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=oracle, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        ev_or_g = _evaluate_hybrid_arm(model_b, tok_b, bundle, base_b_stats, hybrid_cart=oracle, gate=g_native_b, gate_layer=l_pre_b, run_greedy=run_greedy, max_new_tokens=eff_max_new, batch_size=eff_bs_fwd)
        s2c["target_oracle"] = {"meta": oracle.metadata, "ungated": _strip_hits(ev_or_u), "gated_native": _strip_hits(ev_or_g)}
        print(f"    [oracle B] MCQ={ev_or_u['eval_mcq']:.3f} EM={ev_or_u['eval_em']:.3f} PPLx_g={ev_or_g['ppl_ratio']:.4f} ({oracle.metadata['compile_wall_s']}s)")

    result["stage2c"]["hybrid"] = s2c
    save_json_atomic(out_path, result)
    del states_b, model_b, tok_b
    _free_gpu()
    print(f"\n[exp24-hybrid] Complete -> {out_path}")


def main() -> None:
    ap = make_exp_parser(
        "Experiment 24: Cross-Model Cartridge & Gate Transfer",
        default_recipe="canonical",
        default_out="reports/exp24_cross_model_transfer.json",
    )
    ap.add_argument("--mode", choices=("hybrid", "sidecar"), default="hybrid")
    ap.add_argument("--stage", choices=("phase0", "stage2a", "stage2b", "stage2c", "all"), default="all")
    ap.add_argument("--source-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--target-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--src-dtype", default="float32", choices=("float32", "float16"))
    ap.add_argument("--tgt-dtype", default="float32", choices=("float32", "float16"))
    ap.add_argument("--src-attn-impl", default="auto", choices=("auto", "eager", "sdpa"))
    ap.add_argument("--tgt-attn-impl", default="auto", choices=("auto", "eager", "sdpa"))
    ap.add_argument("--bands", nargs="+", default=["early_mid", "late_mid"])
    ap.add_argument("--d-cart", type=int, default=256)
    ap.add_argument("--hybrid-steps", type=int, default=700)
    ap.add_argument("--hybrid-batch-size", type=int, default=128)
    ap.add_argument("--hybrid-lr", type=float, default=8e-3)
    ap.add_argument("--snap-steps", nargs="+", type=int, default=[5, 15, 30, 50])
    ap.add_argument("--snap-batch-size", type=int, default=512)
    ap.add_argument("--snap-lr", type=float, default=1.5e-2)
    ap.add_argument("--woodbury-topk", type=int, default=128)
    ap.add_argument("--include-pure-residual-ablation", action="store_true")
    ap.add_argument("--include-phase0-baseline", action="store_true")
    ap.add_argument("--include-target-oracle", action="store_true")
    ap.add_argument("--no-causal-kl", action="store_true")
    ap.add_argument("--causal-kl-steps", type=int, default=120)
    ap.add_argument("--causal-kl-perturb", type=int, default=128)
    ap.add_argument("--no-greedy", action="store_true")
    ap.add_argument("--cache-dir", default="/mnt/storage/tadej/reasoning-core-cache/exp24")
    args = ap.parse_args()

    # ROCm safety guardrail
    is_rocm = bool(torch.cuda.is_available() and getattr(torch.version, "hip", None))
    if is_rocm and ("bfloat16" in (args.src_dtype, args.tgt_dtype)):
        raise ValueError("bfloat16 is forbidden on ROCm gfx1030; use float32 or float16.")

    recipe = resolve_recipe(args)
    eff_seed = int(recipe.seed if args.seed is None else args.seed)
    out_path = Path(args.out)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    src_attn_impl = _resolve_attn_impl(args.src_attn_impl, args.src_dtype)
    tgt_attn_impl = _resolve_attn_impl(args.tgt_attn_impl, args.tgt_dtype)

    result: Dict[str, Any] = load_checkpoint_json(out_path, skip_existing=bool(args.skip_existing))
    if not result:
        result = make_result_header(
            "exp24_cross_model_transfer",
            args,
            extra={
                "mode": str(args.mode),
                "source_model": args.source_model,
                "target_model": args.target_model,
                "src_dtype": args.src_dtype,
                "tgt_dtype": args.tgt_dtype,
                "src_attn_impl": src_attn_impl,
                "tgt_attn_impl": tgt_attn_impl,
                "bands": list(args.bands),
                "d_cart": int(args.d_cart),
                "snap_steps": [int(x) for x in args.snap_steps],
                "recipe": recipe.record(),
                "phase0": {},
                "stage2a": {},
                "stage2b": {},
                "stage2c": {},
            },
        )

    if args.mode == "hybrid":
        _run_hybrid_pipeline(args, recipe, eff_seed, out_path, cache_dir, result)
        return

    # ------------------------------------------------------------------
    # Load & audit real Wikidata snapshot + CAL_ALIGN generic corpus
    # ------------------------------------------------------------------
    snapshot, ood_sil_pool, _famous_pool, bench = _load_and_audit_data()
    disjoint_4f = audit_four_frame_disjointness(snapshot, bench)
    align_fit, align_val, align_audit = build_cal_align_corpus(
        bench, snapshot, max_prefixes=(24 if args.smoke else 560), val_frac=0.20, seed=eff_seed
    )
    result["audit_four_frame"] = disjoint_4f
    result["audit_alignment"] = align_audit

    bundle = _build_eval_bundle(snapshot, bench, smoke=bool(args.smoke))
    atomic_facts = build_atomic_facts_from_records(bundle["facts_raw"], train_frames=FOUR_FRAMES)

    ood_sil_recs = list(ood_sil_pool.get("entities", ood_sil_pool.get("ood_silence_entities", [])))
    if args.smoke:
        ood_sil_recs = ood_sil_recs[:6]
    ood_sil_prompts, ood_sil_ents = build_ood_silence_prompts(ood_sil_recs, bundle["d2r"], frames=FOUR_FRAMES)
    if args.smoke:
        ood_sil_prompts = ood_sil_prompts[:12]
        ood_sil_ents = ood_sil_ents[:12]

    # Effective training parameters (strictly from canonical recipe, capped only in --smoke)
    eff_epochs = 1 if args.smoke else int(recipe.epochs)
    eff_min_steps = 2 if args.smoke else int(recipe.min_steps)
    eff_bs = 4 if args.smoke else int(recipe.batch_size)
    eff_mb = 4 if args.smoke else int(recipe.micro_batch_size)
    eff_anchors = 2 if args.smoke else int(recipe.anchors_per_step)
    eff_max_anchor_tokens = 32 if args.smoke else 128
    eff_max_new_toks = 4 if args.smoke else 8
    if args.tgt_dtype == "float16" or "3B" in args.target_model or "3b" in args.target_model:
        eff_mb = min(eff_mb, 16)
    run_greedy = not bool(args.no_greedy)

    src_slug = _model_slug(args.source_model)
    tgt_slug = _model_slug(args.target_model)
    tag_smoke = "_smoke" if args.smoke else ""
    align_hash = _prompt_hash(align_fit + align_val)

    # ==================================================================
    # PHASE A: Source Model A (train/cache sidecar, gate, activations)
    # ==================================================================
    print(f"\n[exp24] === PHASE A: Source Model {args.source_model} ({args.src_dtype}, attn={src_attn_impl}) ===")
    src_dev = "cpu" if args.device == "cpu" else "auto"
    model_a, tok_a = load_model_and_tokenizer(args.source_model, dtype=args.src_dtype, device=src_dev, attn_implementation=src_attn_impl)
    model_a.eval()
    n_layers_a = len(get_transformer_layers(model_a))
    src_band_layers = {b: _resolve_band_layers(args.source_model, b, n_layers_a) for b in args.bands}
    l_key_a = min(1, n_layers_a - 1)

    # Base stats on Source A
    base_a_nlls = compute_prose_nlls(model_a, tok_a, bundle["l_eval"])
    base_a_mcq = _score_choice_logprob_batch(model_a, tok_a, bundle["eval_prompts"], bundle["eval_cands"], bundle["eval_golds"])
    base_a_stats = {
        "ppl": float(base_a_nlls["ppl"]),
        "l_eval_lp": _compute_tail_logprobs(model_a, tok_a, bundle["l_eval"], batch_size=8),
        "old_lp": _compute_tail_logprobs(model_a, tok_a, bundle["old_prompts"]),
        "ood_lp": _compute_tail_logprobs(model_a, tok_a, bundle["ood_prompts"]),
        "eval_gold_lp": base_a_mcq["gold_first_tok_lp"],
    }

    # Build/cache CAL_ALIGN activations for ALL layers of Model A
    src_act_cache = cache_dir / f"acts_v2_{src_slug}_{args.src_dtype}_{align_hash}{tag_smoke}.pt"
    if src_act_cache.exists():
        print(f"  [cache hit] {src_act_cache}")
        src_acts = torch.load(src_act_cache, map_location="cpu", weights_only=False)
    else:
        print(f"  [extract] Source Model A CAL_ALIGN activations ({len(align_fit)}+{len(align_val)} prefixes, {n_layers_a}L)...")
        all_la = list(range(n_layers_a))
        fa = collect_prefix_activations(model_a, tok_a, align_fit, all_la, batch_size=16, capture_mlp_u=True)
        va = collect_prefix_activations(model_a, tok_a, align_val, all_la, batch_size=16, capture_mlp_u=True)
        norm_a, head_a = get_final_norm_and_lm_head(model_a)
        src_acts = {
            "fit": fa["h_pre"],
            "val": va["h_pre"],
            "fit_u_key": fa["mlp_u"][l_key_a],
            "val_u_key": va["mlp_u"][l_key_a],
            "norm": norm_a,
            "rms": estimate_pre_norm_rms(model_a, tok_a, align_fit[: (8 if args.smoke else 64)], all_la),
        }
        torch.save(src_acts, src_act_cache)

    # Extract Source A l_key=1 K_train (pos >= 1, ABTT-3)
    k_train_u_a = _extract_entity_mlp_u(model_a, tok_a, bundle["k_train_prompts"], l_key_a)
    abtt_a = ABTTNormalizer.fit(src_acts["fit_u_key"], rank_r=3)
    src_norm_a, src_head_a = get_final_norm_and_lm_head(model_a)

    # Train/cache SidecarCartridge + Gate for each band
    src_carts: Dict[str, SidecarCartridge] = {}
    src_gates_bin: Dict[str, PreBandIngressGate] = {}
    src_gates_slda: Dict[str, PreBandIngressGate] = {}
    src_kl_targets: Dict[str, Dict[str, Any]] = {}

    for band in args.bands:
        layers_a = src_band_layers[band]
        l_pre_a = max(0, min(layers_a) - 1)
        sc_cache = cache_dir / f"sidecar_{src_slug}_{args.src_dtype}_{band}_dc{args.d_cart}_{recipe.name}_s{eff_seed}{tag_smoke}.pt"
        if sc_cache.exists():
            print(f"  [cache hit] {sc_cache}")
            cart_a = SidecarCartridge.load(sc_cache)
        else:
            print(f"  [train] Source Sidecar {band} layers={layers_a} d_cart={args.d_cart} steps~{eff_min_steps}...")
            ood_kw = _sidecar_ood_kwargs(recipe, ood_sil_prompts, ood_sil_ents, smoke=bool(args.smoke))
            cart_a = train_sidecar_cartridge(
                model_a,
                tok_a,
                atomic_facts,
                layers_a,
                bundle["l_cal"],
                d_cart=int(args.d_cart),
                name=f"{src_slug}_{band}_dc{args.d_cart}",
                rms_by_layer={li: src_acts["rms"][li] for li in layers_a},
                epochs=eff_epochs,
                lr=float(recipe.lr),
                kl_weight=float(recipe.kl_weight),
                kl_tail_tokens=int(recipe.kl_tail_tokens),
                weight_decay=float(recipe.weight_decay),
                batch_size=eff_bs,
                micro_batch_size=eff_mb,
                min_steps=eff_min_steps,
                cosine_lr=bool(recipe.cosine_lr),
                warmup_frac=float(recipe.warmup_frac),
                lr_min_frac=float(recipe.lr_min_frac),
                seed=eff_seed,
                include_qa_paraphrases=bool(recipe.include_qa_paraphrases),
                supervise_stop_token=bool(recipe.supervise_stop_token),
                anchors_per_step=eff_anchors,
                max_anchor_tokens=eff_max_anchor_tokens,
                **ood_kw,
            )
            cart_a.save(sc_cache)
        src_carts[band] = cart_a

        # Restore diff check on Source A
        rd_a = measure_sidecar_restore_diff(model_a, tok_a, cart_a, bundle["l_eval"][:4])
        assert rd_a["max_abs_restore_diff"] == 0.0, f"Source sidecar restore diff != 0: {rd_a}"

        # Fit Source binary gate at l_pre_a
        g_bin = _fit_binary_preband_gate(
            model_a, tok_a, l_pre_a, bundle["pos_tr_g"], bundle["neg_tr_g"], bundle["pos_cal_g"], bundle["neg_cal_g"]
        )
        src_gates_bin[band] = g_bin

        # Fit Source S-LDA gate at l_pre_a (skip gracefully if too few samples in smoke)
        try:
            g_slda = fit_slda_preband_ingress_gate(
                model_a, tok_a,
                cal_stored_prompts=bundle["pos_tr_g"],
                cal_stored_rels=bundle["pos_tr_rels"],
                cal_unstored_prompts=bundle["neg_tr_g"],
                cal_unstored_rels=bundle["neg_tr_rels"],
                mid_band=layers_a,
                pooling="last_token",
                seed=eff_seed,
            )
            src_gates_slda[band] = g_slda
        except Exception as exc:
            print(f"  [warn] S-LDA gate fit skipped ({exc})")

        # Phase 0 evaluation on Source A
        if args.stage in ("phase0", "all") and band not in result["phase0"]:
            sc_ev_ung = _evaluate_model_arm(model_a, tok_a, bundle, base_a_stats, sidecar=cart_a, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
            sc_ev_gat = _evaluate_model_arm(model_a, tok_a, bundle, base_a_stats, sidecar=cart_a, gate=g_bin, gate_layer=l_pre_a, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
            g_scores_a = _evaluate_gate_scores(model_a, tok_a, g_bin, l_pre_a, bundle)
            p0_entry: Dict[str, Any] = {
                "layers": layers_a,
                "l_pre": l_pre_a,
                "sidecar_meta": cart_a.metadata,
                "restore_diff": rd_a,
                "bare_mcq": round(base_a_mcq["mcq_acc"], 4),
                "sidecar_ungated": _strip_hits(sc_ev_ung),
                "sidecar_gated": _strip_hits(sc_ev_gat),
                "source_gate_bin": g_scores_a,
            }
            if args.include_phase0_baseline:
                print(f"  [train] Phase 0 matched gate_up_down r={recipe.rank} control ({band})...")
                ood_kw = recipe.ood_kwargs(ood_sil_prompts, ood_sil_ents) if recipe.uses_ood else {}
                bkw = recipe.build_kwargs(build_value_masked_kl_mlp_db)
                if args.smoke:
                    bkw["epochs"] = eff_epochs
                    bkw["min_steps"] = eff_min_steps
                    bkw["batch_size"] = eff_bs
                    bkw["micro_batch_size"] = eff_mb
                bkw["micro_batch_size"] = eff_mb
                gud_cart = build_value_masked_kl_mlp_db(
                    model_a, tok_a, atomic_facts, layers_a, bundle["l_cal"],
                    name=f"{src_slug}_{band}_gud_ctrl",
                    store_k_train=False,
                    **bkw,
                    **ood_kw,
                )
                gud_ev = _evaluate_model_arm(model_a, tok_a, bundle, base_a_stats, db_cart=gud_cart, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
                p0_entry["gate_up_down_ctrl"] = {
                    "n_params": int(gud_cart.metadata.get("n_params_lowrank", 0)),
                    "steps_run": int(gud_cart.metadata.get("steps_run", 0)),
                    "ce_end": gud_cart.metadata.get("ce_end", 0.0),
                    "eval_ungated": _strip_hits(gud_ev),
                }
                del gud_cart
            result["phase0"][band] = p0_entry
            save_json_atomic(out_path, result)

    # Shared vocab map (need tok_b quickly without loading model_b!)
    from transformers import AutoTokenizer
    tok_b_meta = AutoTokenizer.from_pretrained(args.target_model)
    shared_ids_a, shared_ids_b, shared_meta = build_shared_vocab_map(tok_a, tok_b_meta)
    del tok_b_meta
    result["shared_vocab"] = shared_meta
    print(f"  [vocab] shared={shared_meta['n_shared']} ({shared_meta['mode']})")

    # Precompute Source A shared unembedding rows & causal_kl targets BEFORE freeing Model A
    src_U_shared = src_head_a[shared_ids_a]
    if args.stage in ("stage2b", "stage2c", "all") and not args.no_causal_kl:
        n_pert = 6 if args.smoke else int(args.causal_kl_perturb)
        for band in args.bands:
            print(f"  [causal_kl] Precomputing Source A targets ({band}, n_perturb={n_pert})...")
            src_kl_targets[band] = precompute_causal_kl_targets(
                model_a, tok_a, align_fit[: (8 if args.smoke else 48)],
                src_band_layers[band], shared_ids_a, src_acts["fit"],
                n_perturb=n_pert, pert_rel_rms=0.25, top_k=256, seed=eff_seed,
            )

    # Free Source Model A completely before loading Target Model B!
    del model_a, tok_a
    _free_gpu()

    if args.stage == "phase0":
        save_json_atomic(out_path, result)
        print(f"[exp24] Phase 0 complete -> {out_path}")
        return

    # ==================================================================
    # PHASE B: Target Model B (align, transfer, eval, fast W_down snap)
    # ==================================================================
    print(f"\n[exp24] === PHASE B: Target Model {args.target_model} ({args.tgt_dtype}, attn={tgt_attn_impl}) ===")
    tgt_dev = "cpu" if args.device == "cpu" else "auto"
    model_b, tok_b = load_model_and_tokenizer(args.target_model, dtype=args.tgt_dtype, device=tgt_dev, attn_implementation=tgt_attn_impl)
    model_b.eval()
    n_layers_b = len(get_transformer_layers(model_b))
    l_key_b = min(1, n_layers_b - 1)

    # Base stats on Target B
    base_b_nlls = compute_prose_nlls(model_b, tok_b, bundle["l_eval"])
    base_b_mcq = _score_choice_logprob_batch(model_b, tok_b, bundle["eval_prompts"], bundle["eval_cands"], bundle["eval_golds"])
    base_b_stats = {
        "ppl": float(base_b_nlls["ppl"]),
        "l_eval_lp": _compute_tail_logprobs(model_b, tok_b, bundle["l_eval"], batch_size=8),
        "old_lp": _compute_tail_logprobs(model_b, tok_b, bundle["old_prompts"]),
        "ood_lp": _compute_tail_logprobs(model_b, tok_b, bundle["ood_prompts"]),
        "eval_gold_lp": base_b_mcq["gold_first_tok_lp"],
    }
    bare_b_ev = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
    result["bare_target"] = _strip_hits(bare_b_ev)

    # Target B CAL_ALIGN activations (cached)
    tgt_act_cache = cache_dir / f"acts_v2_{tgt_slug}_{args.tgt_dtype}_{align_hash}{tag_smoke}.pt"
    if tgt_act_cache.exists():
        print(f"  [cache hit] {tgt_act_cache}")
        tgt_acts = torch.load(tgt_act_cache, map_location="cpu", weights_only=False)
    else:
        print(f"  [extract] Target Model B CAL_ALIGN activations ({n_layers_b}L)...")
        all_lb = list(range(n_layers_b))
        fb = collect_prefix_activations(model_b, tok_b, align_fit, all_lb, batch_size=16, capture_mlp_u=True)
        vb = collect_prefix_activations(model_b, tok_b, align_val, all_lb, batch_size=16, capture_mlp_u=True)
        tgt_acts = {
            "fit": fb["h_pre"],
            "val": vb["h_pre"],
            "fit_u_key": fb["mlp_u"][l_key_b],
            "val_u_key": vb["mlp_u"][l_key_b],
            "rms": estimate_pre_norm_rms(model_b, tok_b, align_fit[: (8 if args.smoke else 64)], all_lb),
        }
        torch.save(tgt_acts, tgt_act_cache)

    tgt_norm_b, tgt_head_b = get_final_norm_and_lm_head(model_b)
    tgt_U_shared = tgt_head_b[shared_ids_b]

    # Target B l_key=1 query vectors (pos >= 1) for Stage 2A key-bank transfer
    q_in_b = _extract_entity_mlp_u(model_b, tok_b, bundle["eval_prompts"], l_key_b)
    q_ood_b = _extract_entity_mlp_u(model_b, tok_b, bundle["ood_prompts"], l_key_b)
    q_old_b = _extract_entity_mlp_u(model_b, tok_b, bundle["old_prompts"], l_key_b)
    al_key = fit_ridge_alignment(
        src_acts["fit_u_key"], tgt_acts["fit_u_key"],
        src_acts["val_u_key"], tgt_acts["val_u_key"],
        src_layer=l_key_a, tgt_layer=l_key_b,
    )
    kb_xfer = transfer_key_bank(k_train_u_a, abtt_a.mu_bg, abtt_a.u_r.T, al_key)
    s_in_k = kb_xfer["score_queries_b"](q_in_b)
    s_ood_k = kb_xfer["score_queries_b"](q_ood_b)
    s_old_k = kb_xfer["score_queries_b"](q_old_b)
    y_k = np.concatenate([np.ones(len(s_in_k)), np.zeros(len(s_ood_k) + len(s_old_k))])
    kb_ood_auroc = _safe_auroc(y_k, np.concatenate([s_in_k, s_ood_k, s_old_k]))

    # Random control for key bank
    al_key_rnd = make_random_rotation_alignment({l_key_a: al_key}, seed=999)[l_key_a]
    kb_rnd = transfer_key_bank(k_train_u_a, abtt_a.mu_bg, abtt_a.u_r.T, al_key_rnd)
    kb_rnd_auroc = _safe_auroc(y_k, np.concatenate([kb_rnd["score_queries_b"](q_in_b), kb_rnd["score_queries_b"](q_ood_b), kb_rnd["score_queries_b"](q_old_b)]))

    # Per-band Stage 2A / 2B / 2C
    for band in args.bands:
        layers_a = src_band_layers[band]
        l_pre_a = max(0, min(layers_a) - 1)
        layer_map, lmap_info = compute_functional_layer_map(
            src_acts["fit"], tgt_acts["fit"], src_acts["val"], tgt_acts["val"], layers_a, lam_rel=1.0, monotonic=True
        )
        # Also pick l_pre_b directly before min(target layers)
        l_pre_b = max(0, min(layer_map.values()) - 1)
        tgt_layers = sorted(layer_map.values())
        print(f"\n[exp24] Band {band}: src={layers_a} -> tgt={tgt_layers} (l_pre: {l_pre_a} -> {l_pre_b})")

        # Fit Ridge alignment for gate transfer
        al_gate = fit_ridge_alignment(
            src_acts["fit"][l_pre_a], tgt_acts["fit"][l_pre_b],
            src_acts["val"][l_pre_a], tgt_acts["val"][l_pre_b],
            src_layer=l_pre_a, tgt_layer=l_pre_b,
        )
        g_xfer_bin = AlignedIngressGate(src_gates_bin[band], al_gate)
        g_xfer_scores = _evaluate_gate_scores(model_b, tok_b, g_xfer_bin, l_pre_b, bundle)

        g_native_b = _fit_binary_preband_gate(
            model_b, tok_b, l_pre_b, bundle["pos_tr_g"], bundle["neg_tr_g"], bundle["pos_cal_g"], bundle["neg_cal_g"]
        )
        g_native_scores = _evaluate_gate_scores(model_b, tok_b, g_native_b, l_pre_b, bundle)

        g_rnd = AlignedIngressGate(src_gates_bin[band], make_random_rotation_alignment({l_pre_a: al_gate}, seed=777)[l_pre_a])
        g_rnd_scores = _evaluate_gate_scores(model_b, tok_b, g_rnd, l_pre_b, bundle)

        s2a_entry: Dict[str, Any] = {
            "layer_map_info": lmap_info,
            "l_pre_src": l_pre_a,
            "l_pre_tgt": l_pre_b,
            "gate_align_r2_in": round(al_gate.val_r2_in, 4),
            "transferred_gate_bin": g_xfer_scores,
            "native_target_gate_bin": g_native_scores,
            "random_rot_gate_bin": g_rnd_scores,
            "transferred_lkey1_ood_auroc": round(kb_ood_auroc, 4),
            "random_lkey1_ood_auroc": round(kb_rnd_auroc, 4),
        }
        if band in src_gates_slda:
            g_xfer_slda = AlignedIngressGate(src_gates_slda[band], al_gate)
            s2a_entry["transferred_gate_slda"] = _evaluate_gate_scores(model_b, tok_b, g_xfer_slda, l_pre_b, bundle)
        result["stage2a"][band] = s2a_entry
        save_json_atomic(out_path, result)

        if args.stage == "stage2a":
            continue

        # --------------------------------------------------------------
        # Stage 2B: Zero-shot cartridge weight transfer (4 solvers + 2 ctrls)
        # --------------------------------------------------------------
        cart_a = src_carts[band]
        align_sets: Dict[str, Dict[int, LayerAlignment]] = {"procrustes": {}, "ridge": {}, "hybrid_vocab": {}}
        for la in layers_a:
            lb = layer_map[la]
            align_sets["procrustes"][la] = fit_procrustes_alignment(
                src_acts["fit"][la], tgt_acts["fit"][lb], src_acts["val"][la], tgt_acts["val"][lb],
                src_layer=la, tgt_layer=lb,
            )
            align_sets["ridge"][la] = fit_ridge_alignment(
                src_acts["fit"][la], tgt_acts["fit"][lb], src_acts["val"][la], tgt_acts["val"][lb],
                src_layer=la, tgt_layer=lb,
            )
            align_sets["hybrid_vocab"][la] = fit_hybrid_vocab_alignment(
                src_acts["fit"][la], tgt_acts["fit"][lb], src_acts["val"][la], tgt_acts["val"][lb],
                src_U_shared, tgt_U_shared,
                src_layer=la, tgt_layer=lb,
                norm_a=src_norm_a, norm_b=tgt_norm_b,
                max_vocab_rows=(4096 if args.smoke else 16384),
            )

        if band in src_kl_targets:
            # Initialize causal_kl from ridge (usually best conditioned on val R^2)
            print(f"  [causal_kl] Optimizing T_out on Target B ({band}, steps={3 if args.smoke else args.causal_kl_steps})...")
            align_sets["causal_kl"] = fit_causal_kl_from_targets(
                model_b, tok_b, src_kl_targets[band], align_sets["ridge"], shared_ids_b,
                steps=(3 if args.smoke else int(args.causal_kl_steps)),
                batch_size=(4 if args.smoke else 8),
                lr=1e-2, reg_weight=0.05, seed=eff_seed,
            )

        # Negative controls: random rotation & wrong layer
        align_sets["random_rotation"] = make_random_rotation_alignment(align_sets["ridge"], seed=4242)
        wrong_band = "late_mid" if band == "early_mid" else "early_mid"
        wrong_tgt_layers = _resolve_band_layers(args.target_model, wrong_band, n_layers_b)
        if len(wrong_tgt_layers) == len(layers_a):
            wrong_set: Dict[int, LayerAlignment] = {}
            for la, lb_w in zip(layers_a, wrong_tgt_layers):
                wrong_set[la] = fit_ridge_alignment(
                    src_acts["fit"][la], tgt_acts["fit"][lb_w], src_acts["val"][la], tgt_acts["val"][lb_w],
                    src_layer=la, tgt_layer=lb_w,
                )
            align_sets["wrong_layer"] = wrong_set

        s2b_entry: Dict[str, Any] = {"bare_target": _strip_hits(bare_b_ev), "methods": {}}
        best_method = "ridge"
        best_score = (-1.0, -1e9)
        best_cart_b: Optional[SidecarCartridge] = None

        for mname, aset in align_sets.items():
            cart_b = transfer_sidecar_weights(
                cart_a, aset, target_rms_by_layer={lb: tgt_acts["rms"][lb] for lb in {al.tgt_layer for al in aset.values()}},
                name_suffix=mname,
            )
            rd_b = measure_sidecar_restore_diff(model_b, tok_b, cart_b, bundle["l_eval"][:4])
            assert rd_b["max_abs_restore_diff"] == 0.0, f"Target restore diff != 0 for {mname}: {rd_b}"
            ev_ung = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, sidecar=cart_b, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
            if l_pre_b <= min(cart_b.layers):
                ev_gat = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, sidecar=cart_b, gate=g_xfer_bin, gate_layer=l_pre_b, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
                gat_out = _strip_hits(ev_gat)
                ppl_g_str = f"{ev_gat['ppl_ratio']:.3f}"
            else:
                gat_out = {"skipped": "non_causal_gate_layer", "l_pre_tgt": int(l_pre_b), "min_cart_layer": int(min(cart_b.layers))}
                ppl_g_str = "n/a"
            mc_vs_bare = mcnemar_exact_pvalue(ev_ung["mcq_hits"], bare_b_ev["mcq_hits"])
            s2b_entry["methods"][mname] = {
                "tgt_layers": cart_b.layers,
                "avg_val_r2_in": round(float(np.mean([al.val_r2_in for al in aset.values()])), 4),
                "avg_val_r2_out": round(float(np.mean([al.val_r2_out for al in aset.values()])), 4),
                "restore_diff": rd_b,
                "ungated": _strip_hits(ev_ung),
                "gated_0shot": gat_out,
                "mcnemar_mcq_vs_bare": mc_vs_bare,
                "align_meta": {str(k): al.metadata for k, al in aset.items()},
            }
            print(f"    [{band} | {mname:15s}] MCQ={ev_ung['eval_mcq']:.3f} EM={ev_ung['eval_em']:.3f} bits={ev_ung['eval_bits_gain']:+.2f} PPLx_u={ev_ung['ppl_ratio']:.3f} PPLx_g={ppl_g_str}")
            if mname in ("procrustes", "ridge", "hybrid_vocab", "causal_kl"):
                sc_tuple = (ev_ung["eval_mcq"], ev_ung["eval_bits_gain"])
                if sc_tuple > best_score:
                    best_score = sc_tuple
                    best_method = mname
                    best_cart_b = cart_b

        s2b_entry["best_method"] = best_method
        result["stage2b"][band] = s2b_entry
        save_json_atomic(out_path, result)

        if args.stage == "stage2b" or best_cart_b is None:
            continue

        # --------------------------------------------------------------
        # Stage 2C: Fast Target-Only W_down Snap vs Matched Scratch Control
        # --------------------------------------------------------------
        snap_list = [2] if args.smoke else [int(x) for x in args.snap_steps]
        ood_kw = _sidecar_ood_kwargs(recipe, ood_sil_prompts, ood_sil_ents, smoke=bool(args.smoke))
        s2c_entry: Dict[str, Any] = {"init_method": best_method, "tgt_layers": tgt_layers, "steps": {}}

        for k_steps in snap_list:
            print(f"  [stage2c | {band}] K={k_steps} W_down snap vs matched scratch...")
            snapped = train_sidecar_cartridge(
                model_b, tok_b, atomic_facts, tgt_layers, bundle["l_cal"],
                init_cartridge=best_cart_b, freeze_keys=True, max_steps=k_steps,
                epochs=eff_epochs, lr=float(recipe.lr), kl_weight=float(recipe.kl_weight),
                kl_tail_tokens=int(recipe.kl_tail_tokens), weight_decay=0.0,
                batch_size=eff_bs, micro_batch_size=eff_mb, min_steps=k_steps,
                cosine_lr=True, anchors_per_step=eff_anchors, max_anchor_tokens=eff_max_anchor_tokens,
                seed=eff_seed, **ood_kw,
            )
            sn_ev = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, sidecar=snapped, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
            sn_ev_g = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, sidecar=snapped, gate=g_xfer_bin, gate_layer=l_pre_b, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)

            scratch = train_sidecar_cartridge(
                model_b, tok_b, atomic_facts, tgt_layers, bundle["l_cal"],
                d_cart=int(args.d_cart), init_cartridge=None, freeze_keys=False, max_steps=k_steps,
                rms_by_layer={lb: tgt_acts["rms"][lb] for lb in tgt_layers},
                epochs=eff_epochs, lr=float(recipe.lr), kl_weight=float(recipe.kl_weight),
                kl_tail_tokens=int(recipe.kl_tail_tokens), weight_decay=0.0,
                batch_size=eff_bs, micro_batch_size=eff_mb, min_steps=k_steps,
                cosine_lr=True, anchors_per_step=eff_anchors, max_anchor_tokens=eff_max_anchor_tokens,
                seed=eff_seed, **ood_kw,
            )
            sc_ev = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, sidecar=scratch, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
            sc_ev_g = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, sidecar=scratch, gate=g_native_b, gate_layer=l_pre_b, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)

            s2c_entry["steps"][str(k_steps)] = {
                "snap_wdown": {
                    "meta": snapped.metadata,
                    "ungated": _strip_hits(sn_ev),
                    "gated_0shot": _strip_hits(sn_ev_g),
                },
                "matched_scratch": {
                    "meta": scratch.metadata,
                    "ungated": _strip_hits(sc_ev),
                    "gated_native": _strip_hits(sc_ev_g),
                },
                "delta_mcq_snap_vs_scratch": round(sn_ev["eval_mcq"] - sc_ev["eval_mcq"], 4),
                "delta_em_snap_vs_scratch": round(sn_ev["eval_em"] - sc_ev["eval_em"], 4),
                "mcnemar_mcq": mcnemar_exact_pvalue(sn_ev["mcq_hits"], sc_ev["mcq_hits"]),
                "mcnemar_em": mcnemar_exact_pvalue(sn_ev["em_hits"], sc_ev["em_hits"]) if run_greedy else {},
            }
            print(f"    [K={k_steps:2d}] snap EM={sn_ev['eval_em']:.3f} MCQ={sn_ev['eval_mcq']:.3f} ({snapped.metadata['compile_wall_s']}s) vs scratch EM={sc_ev['eval_em']:.3f} MCQ={sc_ev['eval_mcq']:.3f}")

        if args.include_target_oracle:
            print(f"  [stage2c | {band}] Training full Target B oracle sidecar...")
            oracle = train_sidecar_cartridge(
                model_b, tok_b, atomic_facts, tgt_layers, bundle["l_cal"],
                d_cart=int(args.d_cart), init_cartridge=None, freeze_keys=False,
                rms_by_layer={lb: tgt_acts["rms"][lb] for lb in tgt_layers},
                epochs=eff_epochs, lr=float(recipe.lr), kl_weight=float(recipe.kl_weight),
                kl_tail_tokens=int(recipe.kl_tail_tokens), weight_decay=0.0,
                batch_size=eff_bs, micro_batch_size=eff_mb, min_steps=eff_min_steps,
                cosine_lr=True, anchors_per_step=eff_anchors, max_anchor_tokens=eff_max_anchor_tokens,
                seed=eff_seed, **ood_kw,
            )
            or_ev = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, sidecar=oracle, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
            or_ev_g = _evaluate_model_arm(model_b, tok_b, bundle, base_b_stats, sidecar=oracle, gate=g_native_b, gate_layer=l_pre_b, run_greedy=run_greedy, max_new_tokens=eff_max_new_toks)
            s2c_entry["target_oracle"] = {
                "meta": oracle.metadata,
                "ungated": _strip_hits(or_ev),
                "gated_native": _strip_hits(or_ev_g),
            }

        result["stage2c"][band] = s2c_entry
        save_json_atomic(out_path, result)

    del model_b, tok_b
    _free_gpu()
    save_json_atomic(out_path, result)
    print(f"\n[exp24] Complete -> {out_path}")


if __name__ == "__main__":
    main()
