#!/usr/bin/env python3
"""Phase 1 of CCBG Experiment 21: Full-Depth Mechanistic Dynamics Atlas (Zero Training).

Profiles EVERY layer `l in {0, ..., L-1}` of a frozen CausalLM across:
  - Cluster K (K1/K2/K3):
      * `LocAcc(l)` (argmax token in entity span) + argmax token-type histogram
      * Scope x Normalization grid:
          - Scopes: `oracle_ent_pos`, `all_tok_max`, `content_mask_max`,
                    `attn_mean_same`, `attn_top3_same`, `attn_mean_cross`, `attn_top3_cross`
          - Norms:  `uncentered`, `ent_mean`, `bg_mean`, `abtt_1`, `abtt_3`, `abtt_5`, `zca_ceiling`
      * Compressed key AUROCs (`jl64_fp16`, `sign_1bit`) across every layer
      * Residual anisotropy `Aniso(l)`, spectral effective rank `r_eff(l)`, top-1/top-5 variance
        share `rho1/rho5`, channel kurtosis `kappa(l)`, RMSNorm `gamma` gain ratio
      * Same-entity vs same-domain OOD vs cross-domain OOD cosine, Fisher `d'(l)`
      * `AliasAlign(l)` & top-1 alias retrieval on `wiki_alias_items` (N=496, split by
        `diff_last_tok` vs `same_last_tok`) + `CAL_NULL` real Wikidata self-alias AUC
  - Cluster G (G1/G2):
      * `M_{rel->last}(l)` & `M_{ent->last}(l)` post-RoPE attention mass (head-mean & head-max),
        split by `rel_first` vs `ent_first`
      * Strictly disjoint 3-fold `CAL` CV `g_rel` probing: `Pool5` AUROC, calibrated `Pool5` block,
        `prose` block, `IN_DB` pass rate — comparing `t_last`, `content_mean`, and `content_max`
      * MANOVA Fisher `SNR_{rel/tmpl}(l)`, normalized out-of-template logit shift `Delta_z_tmpl(l)`,
        oracle-threshold vs CAL-calibrated `Pool5` block gap
  - Cluster W (W1/W2):
      * Input-scaled post-MLP Jacobian controllability (`||d log p(y*) / dh_post_mlp||_2 * ||u||_2`)
        at `ent_pos` vs `t_last` over 64 `WIKI_NEW` facts (`32 rf + 32 ef`, 4 fixed `(16, 64)` batches)
      * Bare-model logit-lens `p_base^(l)(y_orig)` on `OLD_WORLD` + `WIKI_CF`

Hardware & XLA Guarantees:
  - Fixed static bucket padding (`B_fixed = 16`, `T in {32, 64, 128}`) -> <= 3 XLA compiles/model
  - ZERO `.cpu()`, `.item()`, or `raise _Stop()` inside forward hooks
  - Single `xla_mark_step(dev)` + `.cpu()` transfer per batch
  - Streaming per-batch token scoring keeps host RAM `< 1.5 GB` even on `Qwen2.5-3B`
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import build_all_benchmarks, wrap_qa  # noqa: E402
from ccbg.env import (  # noqa: E402
    configure_cpu_env,
    get_model_device,
    get_transformer_layers,
    is_xla_device,
    load_model_and_tokenizer,
    xla_mark_step,
)
from ccbg.sharding import hamming_cosine_approx, make_jl_matrix, pack_1bit_sign, project_jl64  # noqa: E402
from ccbg.tap_gate import (  # noqa: E402
    ABTTNormalizer,
    LastTokenAttnExtractor,
    ThinWoodburyZCA,
    _rel_surface,
    _safe_auroc,
    build_content_token_mask,
    build_disjoint_cal_folds,
    classify_prompt_token_types,
    find_span_token_indices,
    fit_layer_rel_probe,
    get_mlp_u_hook_module,
    score_key_tokens_with_scope,
)

T_BUCKETS: Tuple[int, ...] = (32, 64, 128)
MAX_SEQ_LEN: int = 128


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


def _model_tag(model_id: str) -> str:
    short = model_id.split("/")[-1].lower()
    return short.replace(".", "p").replace("-", "_")


def _select_bucket(length: int, buckets: Sequence[int] = T_BUCKETS) -> int:
    for b in buckets:
        if length <= b:
            return int(b)
    return int(buckets[-1])


def _load_model_exp21(
    model_id: str,
    dtype: str,
    device: str,
    attn_impl: str,
    *,
    trust_remote_code: bool = False,
) -> Tuple[Any, Any]:
    """Load model with explicit `attn_implementation` (supports `sdpa` on ROCm/CPU & `eager` on XLA)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target = configure_cpu_env(device=device)
    torch_dtype = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }[dtype.lower()]
    if target.startswith("cuda") and torch_dtype == torch.bfloat16:
        # Guard against ROCm gfx1030 bf16 LLVM crash
        import sys as _sys
        if _sys.platform.startswith("linux") and Path("/dev/kfd").exists():
            raise RuntimeError("Refusing bfloat16 on ROCm gfx1030; use --dtype float16 or float32.")

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch_dtype,
        low_cpu_mem_usage=True,
        attn_implementation=attn_impl,
        trust_remote_code=trust_remote_code,
    )
    if target == "xla":
        from ccbg.env import get_xla_device
        dev = get_xla_device()
        model.to(dev)
    else:
        model.to(target)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _tokenize_bucket_batch(
    tok: Any,
    prompts: Sequence[str],
    *,
    batch_fixed: int,
    bucket_len: int,
    pad_id: int,
) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[List[int]]]:
    """Left-pad `prompts` (padded to `batch_fixed` rows x `bucket_len` cols for XLA static shapes)."""
    actual_n = len(prompts)
    seqs = [tok.encode(p, add_special_tokens=True)[:bucket_len] for p in prompts]
    if not seqs:
        raise ValueError("Empty prompt batch.")
    lens = [len(s) for s in seqs]
    in_ids = torch.full((batch_fixed, bucket_len), int(pad_id), dtype=torch.long)
    amask = torch.zeros((batch_fixed, bucket_len), dtype=torch.long)
    for bi in range(batch_fixed):
        src_i = bi if bi < actual_n else 0
        s = seqs[src_i]
        in_ids[bi, bucket_len - len(s) :] = torch.tensor(s, dtype=torch.long)
        amask[bi, bucket_len - len(s) :] = 1
    return in_ids, amask, lens, seqs


@torch.no_grad()
def _forward_capture_bucket(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    batch_fixed: int = 16,
    capture_attn: bool = True,
    capture_h_out: bool = False,
) -> Iterator[Tuple[int, int, List[int], List[List[int]], torch.Tensor, torch.Tensor, Dict[int, torch.Tensor], Dict[int, torch.Tensor], Dict[int, torch.Tensor]]]:
    """Yield static-bucketed `(start, actual_n, lens, seqs, ids_cpu, am_cpu, u_cpu, attn_cpu, h_cpu)` per batch.

    Strictly XLA-safe: keeps detached tensors on device during the forward pass, runs ONE
    `xla_mark_step(dev)` per batch, then moves `.cpu()` once.
    """
    all_layers = get_transformer_layers(model)
    n_layers = len(all_layers)
    dev = get_model_device(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # Pre-sort? Preserve caller order by chunking sequentially and picking bucket per chunk
    for st in range(0, len(prompts), batch_fixed):
        chunk = list(prompts[st : st + batch_fixed])
        actual_n = len(chunk)
        raw_lens = [min(MAX_SEQ_LEN, len(tok.encode(p, add_special_tokens=True))) for p in chunk]
        b_len = _select_bucket(max(raw_lens))
        ids_cpu, am_cpu, lens, seqs = _tokenize_bucket_batch(
            tok, chunk, batch_fixed=batch_fixed, bucket_len=b_len, pad_id=pad_id
        )
        ids_d = ids_cpu.to(dev)
        am_d = am_cpu.to(dev)

        u_buf: Dict[int, torch.Tensor] = {}
        h_buf: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        for li in range(n_layers):
            u_mod = get_mlp_u_hook_module(all_layers[li])

            def _cap_u(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                u_buf[idx] = inp[0].detach()

            handles.append(u_mod.register_forward_pre_hook(_cap_u))
            if capture_h_out:
                def _cap_h(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    h_buf[idx] = t[:, -1, :].detach()

                handles.append(all_layers[li].register_forward_hook(_cap_h))

        attn_ext = LastTokenAttnExtractor(
            model, list(range(n_layers)), fallback_amask_fn=lambda: am_d
        ) if capture_attn else None

        try:
            if attn_ext is not None:
                with attn_ext:
                    _ = model(input_ids=ids_d, attention_mask=am_d, use_cache=False)
                attn_dev = attn_ext.attn_rows
            else:
                _ = model(input_ids=ids_d, attention_mask=am_d, use_cache=False)
                attn_dev = {}
            if is_xla_device(dev):
                xla_mark_step(dev)
            u_cpu = {li: t[:actual_n].cpu().to(torch.float32) for li, t in u_buf.items()}
            attn_cpu = {li: t[:actual_n].cpu().to(torch.float32) for li, t in attn_dev.items()}
            h_cpu = {li: t[:actual_n].cpu().to(torch.float32) for li, t in h_buf.items()}
        finally:
            for h in handles:
                h.remove()
            u_buf.clear()
            h_buf.clear()

        yield st, actual_n, lens, seqs, ids_cpu[:actual_n], am_cpu[:actual_n], u_cpu, attn_cpu, h_cpu


def _build_prompt_records(snapshot: Dict[str, Any], bench: Dict[str, Any]) -> Dict[str, Any]:
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    fit_frames = [f["template"] for f in snapshot["templates"]["train_frames"]]
    extra_frames = [f["template"] for f in snapshot["templates"]["grel_extra_fit_frames"]]
    cal_frames = [f["template"] for f in snapshot["templates"]["cal_frames"]]
    eval_frames = [f["template"] for f in snapshot["templates"]["eval_frames"]]
    fit_orders = [f["order"] for f in snapshot["templates"]["train_frames"]]
    extra_orders = [f["order"] for f in snapshot["templates"]["grel_extra_fit_frames"]]
    cal_orders = [f["order"] for f in snapshot["templates"]["cal_frames"]]
    eval_orders = [f["order"] for f in snapshot["templates"]["eval_frames"]]

    all_fit_frames = list(zip(fit_frames + extra_frames, fit_orders + extra_orders))
    all_cal_frames = list(zip(cal_frames, cal_orders))
    all_eval_frames = list(zip(eval_frames, eval_orders))

    # Unique IN_DB entities (180)
    in_ents = list(snapshot["in_db_entities"])
    in_canon_prompts = []
    in_canon_ents = []
    in_canon_doms = []
    in_eval_prompts = []
    in_eval_ents = []
    in_eval_doms = []
    in_eval_rels = []
    in_eval_orders = []
    in_eval_qids = []

    for e in in_ents:
        f0 = e["facts"][0]
        r0 = f0["relation"]
        rs0 = _rel_surface(r0)
        in_canon_prompts.append(wrap_qa(fit_frames[0].format(rel=rs0, ent=e["label"])))
        in_canon_ents.append(e["label"])
        in_canon_doms.append(e["domain"])
        for f in e["facts"]:
            rs = _rel_surface(f["relation"])
            for tmpl, ord_s in all_eval_frames:
                in_eval_prompts.append(wrap_qa(tmpl.format(rel=rs, ent=e["label"])))
                in_eval_ents.append(e["label"])
                in_eval_doms.append(e["domain"])
                in_eval_rels.append(f["relation"])
                in_eval_orders.append(ord_s)
                in_eval_qids.append(e["qid"])

    # Stratified subsample for super-fast full-depth eval? Keep ALL 720 IN_DB eval + 60 OOD + 60 Pool5!
    ood_prompts, ood_ents, ood_doms, ood_rels, ood_orders = [], [], [], [], []
    for e in snapshot["ood_entities"]:
        dom_rel = stored_rels[0] if e["domain"] == "cinema" else (stored_rels[2] if e["domain"] == "literature" else stored_rels[4])
        rs = _rel_surface(dom_rel)
        for tmpl, ord_s in all_eval_frames:
            ood_prompts.append(wrap_qa(tmpl.format(rel=rs, ent=e["label"])))
            ood_ents.append(e["label"])
            ood_doms.append(e["domain"])
            ood_rels.append(dom_rel)
            ood_orders.append(ord_s)

    old_prompts, old_ents, old_vals = [], [], []
    for e in snapshot["old_world_popular"]:
        for f in e["facts"]:
            rs = _rel_surface(f["relation"])
            old_prompts.append(wrap_qa(eval_frames[0].format(rel=rs, ent=e["label"])))
            old_ents.append(e["label"])
            old_vals.append(f["value"])

    cf_prompts, cf_ents, cf_orig_vals = [], [], []
    for e in snapshot["cf_entities"]:
        for f in e["facts"]:
            rs = _rel_surface(f["relation"])
            cf_prompts.append(wrap_qa(eval_frames[0].format(rel=rs, ent=e["label"])))
            cf_ents.append(e["label"])
            cf_orig_vals.append(f.get("orig_value", f["value"]))

    pool5_items = list(snapshot["pool5_queries"])
    pool5_prompts = [it["prompt"] for it in pool5_items]
    pool5_ents = [it["entity"] for it in pool5_items]
    pool5_rels = [it["relation"] for it in pool5_items]
    pool5_orders = [it.get("word_order", "rel_first") for it in pool5_items]

    alias_items = list(snapshot["wiki_alias_items"])
    # Map qid -> canonical entity index in in_canon
    qid_to_canon_idx = {e["qid"]: i for i, e in enumerate(in_ents)}

    return {
        "stored_rels": stored_rels,
        "cal_neg_rels": cal_neg_rels,
        "all_fit_frames": all_fit_frames,
        "all_cal_frames": all_cal_frames,
        "all_eval_frames": all_eval_frames,
        "in_ents": in_ents,
        "qid_to_canon_idx": qid_to_canon_idx,
        "in_canon_prompts": in_canon_prompts,
        "in_canon_ents": in_canon_ents,
        "in_canon_doms": in_canon_doms,
        "in_eval_prompts": in_eval_prompts,
        "in_eval_ents": in_eval_ents,
        "in_eval_doms": in_eval_doms,
        "in_eval_rels": in_eval_rels,
        "in_eval_orders": in_eval_orders,
        "in_eval_qids": in_eval_qids,
        "ood_prompts": ood_prompts,
        "ood_ents": ood_ents,
        "ood_doms": ood_doms,
        "ood_rels": ood_rels,
        "ood_orders": ood_orders,
        "old_prompts": old_prompts,
        "old_ents": old_ents,
        "old_vals": old_vals,
        "cf_prompts": cf_prompts,
        "cf_ents": cf_ents,
        "cf_orig_vals": cf_orig_vals,
        "pool5_prompts": pool5_prompts,
        "pool5_ents": pool5_ents,
        "pool5_rels": pool5_rels,
        "pool5_orders": pool5_orders,
        "alias_items": alias_items,
        "prose_eval": [str(x)[:200] for x in bench["L_eval"][:12]],
    }


def _collect_pooled_and_ent_features(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    entities: Sequence[str] | None = None,
    *,
    batch_fixed: int = 16,
    capture_bg_tokens_max: int = 0,
    seed: int = 7,
) -> Dict[str, Any]:
    """Capture per-layer `(last, content_mean, content_max, ent_pos)` + optional background tokens."""
    n_layers = len(get_transformer_layers(model))
    n = len(prompts)
    last_out: Dict[int, List[np.ndarray]] = {li: [] for li in range(n_layers)}
    mean_out: Dict[int, List[np.ndarray]] = {li: [] for li in range(n_layers)}
    max_out: Dict[int, List[np.ndarray]] = {li: [] for li in range(n_layers)}
    ent_out: Dict[int, List[np.ndarray]] = {li: [] for li in range(n_layers)}
    bg_out: Dict[int, List[np.ndarray]] = {li: [] for li in range(n_layers)}
    rng = np.random.default_rng(seed)

    for st, actual_n, lens, _seqs, ids_cpu, am_cpu, u_cpu, _attn, _h in _forward_capture_bucket(
        model, tok, prompts, batch_fixed=batch_fixed, capture_attn=False
    ):
        cmask = build_content_token_mask(tok, ids_cpu, am_cpu, strip_qa_wrapper=True, clause_window=False)
        ent_pos_batch = []
        if entities is not None:
            b_len = ids_cpu.shape[1]
            for bi in range(actual_n):
                p = prompts[st + bi]
                e = entities[st + bi]
                s_idx = find_span_token_indices(tok, p, e, max_prompt_len=b_len)
                off = b_len - lens[bi]
                ep = (off + s_idx[-1]) if s_idx else (b_len - 1)
                ent_pos_batch.append(max(off, min(b_len - 1, ep)))

        for li in range(n_layers):
            u = u_cpu[li]  # [actual_n, T, d]
            last_out[li].append(u[:, -1, :].numpy().astype(np.float32))
            cf = cmask.unsqueeze(-1).float()
            mn = (u * cf).sum(dim=1) / cf.sum(dim=1).clamp_min(1.0)
            mx = u.masked_fill(~cmask.unsqueeze(-1), -1e9).max(dim=1).values
            mean_out[li].append(mn.numpy().astype(np.float32))
            max_out[li].append(mx.numpy().astype(np.float32))
            if entities is not None:
                rows = torch.arange(actual_n)
                ep_t = torch.tensor(ent_pos_batch, dtype=torch.long)
                ent_out[li].append(u[rows, ep_t, :].numpy().astype(np.float32))
            if capture_bg_tokens_max > 0:
                valid_vecs = u[am_cpu.bool()].numpy().astype(np.float32)
                if valid_vecs.shape[0] > capture_bg_tokens_max:
                    picks = rng.choice(valid_vecs.shape[0], size=capture_bg_tokens_max, replace=False)
                    valid_vecs = valid_vecs[picks]
                bg_out[li].append(valid_vecs)

    return {
        "last": {li: np.concatenate(last_out[li], axis=0) for li in range(n_layers)},
        "mean": {li: np.concatenate(mean_out[li], axis=0) for li in range(n_layers)},
        "max": {li: np.concatenate(max_out[li], axis=0) for li in range(n_layers)},
        "ent": {li: np.concatenate(ent_out[li], axis=0) for li in range(n_layers)} if entities is not None else {},
        "bg": {li: np.concatenate(bg_out[li], axis=0) for li in range(n_layers)} if capture_bg_tokens_max > 0 else {},
    }


def _compute_geometry_stats(
    X_ent: np.ndarray,
    X_bg: np.ndarray,
    gamma_weight: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Anisotropy, spectral effective rank, top-1/top-5 share, kurtosis, RMSNorm gain ratio."""
    xe = np.nan_to_num(X_ent.astype(np.float64), nan=0.0)
    norms = np.maximum(np.linalg.norm(xe, axis=-1, keepdims=True), 1e-8)
    xn = xe / norms
    sim = xn @ xn.T
    tri = np.triu_indices(len(xn), k=1)
    aniso = float(sim[tri].mean()) if tri[0].size else 0.0

    xc = xe - xe.mean(axis=0, keepdims=True)
    _, svals, _ = np.linalg.svd(xc, full_matrices=False)
    eigs = svals ** 2
    esum = max(float(eigs.sum()), 1e-12)
    p = eigs / esum
    r_eff = float(np.exp(-(p * np.log(np.maximum(p, 1e-12))).sum()))
    rho1 = float(p[0]) if p.size >= 1 else 0.0
    rho5 = float(p[:5].sum()) if p.size >= 1 else 0.0

    # Channel kurtosis across background tokens
    xb = np.nan_to_num(X_bg.astype(np.float64), nan=0.0)
    m4 = np.mean((xb - xb.mean(axis=0, keepdims=True)) ** 4, axis=0)
    m2 = np.maximum(np.mean((xb - xb.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-12)
    kurt = float(np.mean(m4 / (m2 ** 2)))

    gamma_ratio = 1.0
    if gamma_weight is not None and gamma_weight.size > 0:
        ag = np.abs(gamma_weight.astype(np.float64))
        gamma_ratio = float(ag.max() / max(float(np.median(ag)), 1e-8))

    return {
        "anisotropy": round(aniso, 4),
        "r_eff": round(r_eff, 2),
        "rho1": round(rho1, 4),
        "rho5": round(rho5, 4),
        "kurtosis": round(min(kurt, 1e6), 2),
        "rmsnorm_gamma_ratio": round(gamma_ratio, 3),
        "ent_norm_mean": round(float(norms.mean()), 3),
    }


def _compute_manova_snr(X: np.ndarray, rel_ids: np.ndarray, tmpl_ids: np.ndarray) -> float:
    """MANOVA Fisher SNR = Tr(Sigma_rel) / (Tr(Sigma_tmpl) + Tr(Sigma_within))."""
    xa = np.nan_to_num(X.astype(np.float64), nan=0.0)
    grand = xa.mean(axis=0)
    tr_rel = 0.0
    for r in np.unique(rel_ids):
        mr = xa[rel_ids == r]
        tr_rel += len(mr) * float(np.sum((mr.mean(axis=0) - grand) ** 2))
    tr_tmpl = 0.0
    for t in np.unique(tmpl_ids):
        mt = xa[tmpl_ids == t]
        tr_tmpl += len(mt) * float(np.sum((mt.mean(axis=0) - grand) ** 2))
    tr_within = 0.0
    for r in np.unique(rel_ids):
        for t in np.unique(tmpl_ids):
            m = xa[(rel_ids == r) & (tmpl_ids == t)]
            if len(m) > 1:
                tr_within += float(np.sum((m - m.mean(axis=0)) ** 2))
    return float(tr_rel / max(tr_tmpl + tr_within, 1e-8))


def _norm_key_mat(K: np.ndarray, mode: str, ent_mean: np.ndarray, abtts: Dict[int, ABTTNormalizer], zca: ThinWoodburyZCA) -> np.ndarray:
    if mode == "uncentered":
        return (K / np.maximum(np.linalg.norm(K, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
    if mode == "ent_mean":
        y = K - ent_mean[None, :]
        return (y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-8)).astype(np.float32)
    if mode == "bg_mean":
        return abtts[0].transform_np(K, normalize=True)
    if mode == "abtt_1":
        return abtts[1].transform_np(K, normalize=True)
    if mode == "abtt_3":
        return abtts[3].transform_np(K, normalize=True)
    if mode == "abtt_5":
        return abtts[5].transform_np(K, normalize=True)
    if mode == "zca_ceiling":
        return zca.transform_np(K, normalize=True)
    raise ValueError(f"Unknown norm mode: {mode!r}")


def _stream_key_and_attn_eval(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    entities: Sequence[str],
    relations: Sequence[str],
    word_orders: Sequence[str],
    *,
    k_banks_by_mode: Dict[int, Dict[str, np.ndarray]],
    ent_means: Dict[int, np.ndarray],
    abtts_by_layer: Dict[int, Dict[int, ABTTNormalizer]],
    zcas_by_layer: Dict[int, ThinWoodburyZCA],
    jl_mats: Dict[int, np.ndarray],
    k_jl64: Dict[int, np.ndarray],
    k_1bit: Dict[int, np.ndarray],
    batch_fixed: int = 16,
    cross_attn_layer: Optional[int] = None,
    domains: Optional[Sequence[str]] = None,
    in_canon_doms: Optional[Sequence[str]] = None,
    track_loc_hist: bool = False,
    track_alias_target_idx: Optional[Sequence[int]] = None,
    track_last_tok_diff: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Streaming single-pass evaluation over all layers `0..L-1` (keeps host RAM tiny!)."""
    n_layers = len(get_transformer_layers(model))
    norm_modes = ("uncentered", "ent_mean", "bg_mean", "abtt_1", "abtt_3", "abtt_5", "zca_ceiling")
    scopes = ("oracle_ent_pos", "all_tok_max", "content_mask_max", "attn_mean_same", "attn_top3_same")
    if cross_attn_layer is not None:
        scopes = scopes + ("attn_mean_cross", "attn_top3_cross")

    scores: Dict[int, Dict[str, Dict[str, List[float]]]] = {
        li: {nm: {sc: [] for sc in scopes} for nm in norm_modes}
        for li in range(n_layers)
    }
    jl64_scores: Dict[int, List[float]] = {li: [] for li in range(n_layers)}
    bit1_scores: Dict[int, List[float]] = {li: [] for li in range(n_layers)}
    same_dom_scores: Dict[int, List[float]] = {li: [] for li in range(n_layers)}
    cross_dom_scores: Dict[int, List[float]] = {li: [] for li in range(n_layers)}
    loc_hits: Dict[int, Dict[str, int]] = {li: {nm: 0 for nm in ("ent_mean", "abtt_3")} for li in range(n_layers)}
    loc_hist: Dict[int, Dict[str, Counter]] = {li: {nm: Counter() for nm in ("ent_mean", "abtt_3")} for li in range(n_layers)}
    alias_top1_hits: Dict[int, Dict[str, List[int]]] = {
        li: {"all": [], "diff": [], "same": []} for li in range(n_layers)
    }
    alias_cos_vals: Dict[int, Dict[str, List[float]]] = {
        li: {"all": [], "diff": [], "same": []} for li in range(n_layers)
    }

    # Attention transport mass split by rel_first vs ent_first
    m_rel_mean: Dict[int, Dict[str, List[float]]] = {li: {"rel_first": [], "ent_first": []} for li in range(n_layers)}
    m_rel_max: Dict[int, Dict[str, List[float]]] = {li: {"rel_first": [], "ent_first": []} for li in range(n_layers)}
    m_ent_mean: Dict[int, Dict[str, List[float]]] = {li: {"rel_first": [], "ent_first": []} for li in range(n_layers)}
    m_ent_max: Dict[int, Dict[str, List[float]]] = {li: {"rel_first": [], "ent_first": []} for li in range(n_layers)}

    n_total = len(prompts)
    canon_doms_arr = np.array(in_canon_doms) if in_canon_doms is not None else None

    for st, actual_n, lens, seqs, ids_cpu, am_cpu, u_cpu, attn_cpu, _h in _forward_capture_bucket(
        model, tok, prompts, batch_fixed=batch_fixed, capture_attn=True
    ):
        b_len = ids_cpu.shape[1]
        cmask_all = build_content_token_mask(tok, ids_cpu, am_cpu, strip_qa_wrapper=True, clause_window=False).numpy()
        am_np = am_cpu.numpy().astype(bool)

        ent_spans_b: List[List[int]] = []
        rel_spans_b: List[List[int]] = []
        ent_pos_b: List[int] = []
        ttypes_b: List[List[str]] = []
        for bi in range(actual_n):
            p = prompts[st + bi]
            e = entities[st + bi]
            r = relations[st + bi]
            off = b_len - lens[bi]
            es_u = find_span_token_indices(tok, p, e, max_prompt_len=b_len)
            rs_u = find_span_token_indices(tok, p, _rel_surface(r), max_prompt_len=b_len)
            es_p = [off + i for i in es_u if 0 <= off + i < b_len]
            rs_p = [off + i for i in rs_u if 0 <= off + i < b_len]
            ent_spans_b.append(es_p)
            rel_spans_b.append(rs_p)
            ent_pos_b.append(es_p[-1] if es_p else (b_len - 1))
            if track_loc_hist:
                ttypes_b.append(classify_prompt_token_types(tok, seqs[bi], e, r, p))

        # Precompute attention transport masses per layer
        for li in range(n_layers):
            aw_b = attn_cpu[li].numpy()  # [actual_n, H, T]
            for bi in range(actual_n):
                wo = word_orders[st + bi] if word_orders[st + bi] in ("rel_first", "ent_first") else "rel_first"
                rs_p = rel_spans_b[bi]
                es_p = ent_spans_b[bi]
                if rs_p:
                    rm_h = aw_b[bi][:, rs_p].sum(axis=-1)
                    m_rel_mean[li][wo].append(float(rm_h.mean()))
                    m_rel_max[li][wo].append(float(rm_h.max()))
                if es_p:
                    em_h = aw_b[bi][:, es_p].sum(axis=-1)
                    m_ent_mean[li][wo].append(float(em_h.mean()))
                    m_ent_max[li][wo].append(float(em_h.max()))

        # Cross-layer attention row if requested
        cross_aw_b = attn_cpu[cross_attn_layer].numpy() if (cross_attn_layer is not None and cross_attn_layer in attn_cpu) else None

        # Stream layer-by-layer key geometry scoring
        for li in range(n_layers):
            u_b = u_cpu[li].numpy()  # [actual_n, T, d]
            aw_b = attn_cpu[li].numpy()
            k_dim = u_b.shape[-1]
            flat_u = u_b.reshape(-1, k_dim)
            em = ent_means[li]
            ab_map = abtts_by_layer[li]
            zca = zcas_by_layer[li]

            # Transform all tokens once per norm_mode for this layer
            for nm in norm_modes:
                un_flat = _norm_key_mat(flat_u, nm, em, ab_map, zca)
                K_m = k_banks_by_mode[li][nm]  # (N_k, d)
                cos_all = (un_flat @ K_m.T).reshape(actual_n, b_len, -1)  # [B, T, N_k]
                cos_max = cos_all.max(axis=-1)  # [B, T]
                for bi in range(actual_n):
                    cm = cmask_all[bi]
                    am_i = am_np[bi]
                    ep = ent_pos_b[bi]
                    c_row = cos_max[bi]

                    scores[li][nm]["oracle_ent_pos"].append(float(c_row[ep]))
                    all_m = np.where(am_i, c_row, -1e9)
                    idx_all = int(np.argmax(all_m))
                    scores[li][nm]["all_tok_max"].append(float(all_m[idx_all]))

                    sc_cm, _ = score_key_tokens_with_scope(c_row, cm, scope="all_tok_mask")
                    scores[li][nm]["content_mask_max"].append(sc_cm)
                    sc_am, _ = score_key_tokens_with_scope(c_row, cm, scope="attn_mean", attn_weights=aw_b[bi])
                    scores[li][nm]["attn_mean_same"].append(sc_am)
                    sc_at, _ = score_key_tokens_with_scope(c_row, cm, scope="attn_topm", attn_weights=aw_b[bi], top_m=3)
                    scores[li][nm]["attn_top3_same"].append(sc_at)
                    if cross_aw_b is not None:
                        sc_cm_x, _ = score_key_tokens_with_scope(c_row, cm, scope="attn_mean", attn_weights=cross_aw_b[bi])
                        scores[li][nm]["attn_mean_cross"].append(sc_cm_x)
                        sc_at_x, _ = score_key_tokens_with_scope(c_row, cm, scope="attn_topm", attn_weights=cross_aw_b[bi], top_m=3)
                        scores[li][nm]["attn_top3_cross"].append(sc_at_x)

                    if track_loc_hist and nm in ("ent_mean", "abtt_3"):
                        if idx_all in ent_spans_b[bi]:
                            loc_hits[li][nm] += 1
                        off = b_len - lens[bi]
                        u_idx = idx_all - off
                        if 0 <= u_idx < len(ttypes_b[bi]):
                            loc_hist[li][nm][ttypes_b[bi][u_idx]] += 1
                        else:
                            loc_hist[li][nm]["pad"] += 1

                    # Track same-domain vs cross-domain OOD cosine & alias top-1 retrieval under abtt_3 oracle_ent_pos
                    if nm == "abtt_3":
                        if domains is not None and canon_doms_arr is not None:
                            d_cur = domains[st + bi]
                            sd_m = (canon_doms_arr == d_cur)
                            cd_m = ~sd_m
                            if np.any(sd_m):
                                same_dom_scores[li].append(float(cos_all[bi, ep, sd_m].max()))
                            if np.any(cd_m):
                                cross_dom_scores[li].append(float(cos_all[bi, ep, cd_m].max()))
                        if track_alias_target_idx is not None:
                            tgt = int(track_alias_target_idx[st + bi])
                            pred_k = int(np.argmax(cos_all[bi, ep]))
                            hit = int(pred_k == tgt)
                            cval = float(cos_all[bi, ep, tgt])
                            alias_top1_hits[li]["all"].append(hit)
                            alias_cos_vals[li]["all"].append(cval)
                            bucket = "diff" if (track_last_tok_diff and track_last_tok_diff[st + bi]) else "same"
                            alias_top1_hits[li][bucket].append(hit)
                            alias_cos_vals[li][bucket].append(cval)

            # Compressed keys (`jl64` & `sign_1bit`) on `abtt_3` + `content_mask_max`
            u_ab3_flat = ab_map[3].transform_np(flat_u, normalize=True)
            u_jl = project_jl64(u_ab3_flat, jl_mats[li]).astype(np.float32)
            jl_cos_max = (u_jl @ k_jl64[li].astype(np.float32).T).max(axis=-1).reshape(actual_n, b_len)
            u_1b = pack_1bit_sign(u_ab3_flat)
            b1_cos_max = hamming_cosine_approx(u_1b, k_1bit[li], dim=k_dim).max(axis=-1).reshape(actual_n, b_len)
            for bi in range(actual_n):
                cm = cmask_all[bi]
                s_jl, _ = score_key_tokens_with_scope(jl_cos_max[bi], cm, scope="all_tok_mask")
                s_1b, _ = score_key_tokens_with_scope(b1_cos_max[bi], cm, scope="all_tok_mask")
                jl64_scores[li].append(s_jl)
                bit1_scores[li].append(s_1b)

    return {
        "scores": {
            li: {nm: {sc: np.array(vs, dtype=np.float32) for sc, vs in sm.items()} for nm, sm in nm_m.items()}
            for li, nm_m in scores.items()
        },
        "jl64_abtt3_cm": {li: np.array(vs, dtype=np.float32) for li, vs in jl64_scores.items()},
        "bit1_abtt3_cm": {li: np.array(vs, dtype=np.float32) for li, vs in bit1_scores.items()},
        "same_dom_cos": {li: np.array(vs, dtype=np.float32) for li, vs in same_dom_scores.items()},
        "cross_dom_cos": {li: np.array(vs, dtype=np.float32) for li, vs in cross_dom_scores.items()},
        "loc_acc": {
            li: {nm: round(loc_hits[li][nm] / max(1, n_total), 4) for nm in ("ent_mean", "abtt_3")}
            for li in range(n_layers)
        },
        "loc_hist": {
            li: {nm: {k: round(v / max(1, n_total), 4) for k, v in loc_hist[li][nm].items()} for nm in ("ent_mean", "abtt_3")}
            for li in range(n_layers)
        },
        "alias_top1": {
            li: {
                bk: (round(float(np.mean(vs)), 4) if vs else None)
                for bk, vs in alias_top1_hits[li].items()
            }
            for li in range(n_layers)
        },
        "alias_cos_mean": {
            li: {
                bk: (round(float(np.mean(vs)), 4) if vs else None)
                for bk, vs in alias_cos_vals[li].items()
            }
            for li in range(n_layers)
        },
        "attn_mass": {
            li: {
                "rel_to_last_mean_rf": round(float(np.mean(m_rel_mean[li]["rel_first"])), 4) if m_rel_mean[li]["rel_first"] else 0.0,
                "rel_to_last_mean_ef": round(float(np.mean(m_rel_mean[li]["ent_first"])), 4) if m_rel_mean[li]["ent_first"] else 0.0,
                "rel_to_last_max_rf": round(float(np.mean(m_rel_max[li]["rel_first"])), 4) if m_rel_max[li]["rel_first"] else 0.0,
                "rel_to_last_max_ef": round(float(np.mean(m_rel_max[li]["ent_first"])), 4) if m_rel_max[li]["ent_first"] else 0.0,
                "ent_to_last_mean_rf": round(float(np.mean(m_ent_mean[li]["rel_first"])), 4) if m_ent_mean[li]["rel_first"] else 0.0,
                "ent_to_last_mean_ef": round(float(np.mean(m_ent_mean[li]["ent_first"])), 4) if m_ent_mean[li]["ent_first"] else 0.0,
                "ent_to_last_max_rf": round(float(np.mean(m_ent_max[li]["rel_first"])), 4) if m_ent_max[li]["rel_first"] else 0.0,
                "ent_to_last_max_ef": round(float(np.mean(m_ent_max[li]["ent_first"])), 4) if m_ent_max[li]["ent_first"] else 0.0,
            }
            for li in range(n_layers)
        },
    }


def _compute_w1_jacobian_controllability(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    *,
    batch_fixed: int = 16,
    bucket_len: int = 64,
) -> Dict[int, Dict[str, float]]:
    """Input-scaled post-MLP Jacobian controllability (Carbon H3) over 64 WIKI_NEW facts (32 rf + 32 ef)."""
    all_layers = get_transformer_layers(model)
    n_layers = len(all_layers)
    dev = get_model_device(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eval_frames = [f["template"] for f in snapshot["templates"]["eval_frames"]]

    # Pick 64 stratified facts (first token of value predicted at last prompt token)
    all_facts = []
    for e in snapshot["in_db_entities"]:
        for f in e["facts"]:
            all_facts.append((e["label"], f["relation"], f["value"]))
    idxs = np.linspace(0, len(all_facts) - 1, 64).round().astype(int).tolist()
    prompts, entities, first_toks = [], [], []
    for ii, fi in enumerate(idxs):
        ent, rel, val = all_facts[fi]
        tmpl = eval_frames[ii % 2]  # exact 32 rf + 32 ef balance
        prompts.append(wrap_qa(tmpl.format(rel=_rel_surface(rel), ent=ent)))
        entities.append(ent)
        vt = tok.encode(" " + val, add_special_tokens=False)
        first_toks.append(int(vt[0]) if vt else int(tok.eos_token_id))

    j_ent_acc = {li: [] for li in range(n_layers)}
    j_last_acc = {li: [] for li in range(n_layers)}
    j_ent_scaled = {li: [] for li in range(n_layers)}
    j_last_scaled = {li: [] for li in range(n_layers)}
    u_norm_ent = {li: [] for li in range(n_layers)}
    u_norm_last = {li: [] for li in range(n_layers)}

    # Temporarily enable requires_grad on input embeddings via detached inputs_embeds (ROCm & XLA safe!)
    emb_mod = model.get_input_embeddings()
    for st in range(0, 64, batch_fixed):
        cp = prompts[st : st + batch_fixed]
        ce = entities[st : st + batch_fixed]
        ct = first_toks[st : st + batch_fixed]
        ids_cpu, am_cpu, lens, _ = _tokenize_bucket_batch(
            tok, cp, batch_fixed=batch_fixed, bucket_len=bucket_len, pad_id=pad_id
        )
        ep_list = []
        for bi in range(len(cp)):
            off = bucket_len - lens[bi]
            s_i = find_span_token_indices(tok, cp[bi], ce[bi], max_prompt_len=bucket_len)
            ep_list.append(max(off, min(bucket_len - 1, (off + s_i[-1]) if s_i else (bucket_len - 1))))

        ids_d = ids_cpu.to(dev)
        am_d = am_cpu.to(dev)
        tgt_d = torch.tensor(ct, dtype=torch.long, device=dev)

        with torch.no_grad():
            inp_emb = emb_mod(ids_d).detach()
        inp_emb.requires_grad_(True)

        u_buf: Dict[int, torch.Tensor] = {}
        h_refs: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        try:
            for li in range(n_layers):
                u_mod = get_mlp_u_hook_module(all_layers[li])
                def _cap_u(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    u_buf[idx] = inp[0].detach()
                handles.append(u_mod.register_forward_pre_hook(_cap_u))

                def _cap_h(_m: Any, _i: Any, out: Any, idx: int = li) -> Any:
                    t = out[0] if isinstance(out, tuple) else out
                    if t.requires_grad:
                        t.retain_grad()
                    h_refs[idx] = t
                    return out
                handles.append(all_layers[li].register_forward_hook(_cap_h))

            logits = model(inputs_embeds=inp_emb, attention_mask=am_d, use_cache=False).logits[:, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            row_idx = torch.arange(len(cp), device=dev)
            score = lp[row_idx, tgt_d].mean()
            score.backward()
            if is_xla_device(dev):
                xla_mark_step(dev)

            ep_t = torch.tensor(ep_list, dtype=torch.long)
            rows_cpu = torch.arange(len(cp))
            for li in range(n_layers):
                g_t = h_refs[li].grad
                if g_t is None:
                    continue
                g_cpu = g_t[: len(cp)].detach().float().cpu()
                u_cpu = u_buf[li][: len(cp)].detach().float().cpu()
                ge = torch.linalg.norm(g_cpu[rows_cpu, ep_t, :], dim=-1).numpy()
                gl = torch.linalg.norm(g_cpu[:, -1, :], dim=-1).numpy()
                ue = torch.linalg.norm(u_cpu[rows_cpu, ep_t, :], dim=-1).numpy()
                ul = torch.linalg.norm(u_cpu[:, -1, :], dim=-1).numpy()
                j_ent_acc[li].extend(ge.tolist())
                j_last_acc[li].extend(gl.tolist())
                j_ent_scaled[li].extend((ge * ue).tolist())
                j_last_scaled[li].extend((gl * ul).tolist())
                u_norm_ent[li].extend(ue.tolist())
                u_norm_last[li].extend(ul.tolist())
        finally:
            for h in handles:
                h.remove()
            model.zero_grad(set_to_none=True)
            h_refs.clear()
            u_buf.clear()

    out: Dict[int, Dict[str, float]] = {}
    for li in range(n_layers):
        je = float(np.mean(j_ent_acc[li])) if j_ent_acc[li] else 0.0
        jl = float(np.mean(j_last_acc[li])) if j_last_acc[li] else 0.0
        jse = float(np.mean(j_ent_scaled[li])) if j_ent_scaled[li] else 0.0
        jsl = float(np.mean(j_last_scaled[li])) if j_last_scaled[li] else 0.0
        eta = jsl / max(jse + jsl, 1e-12)
        out[li] = {
            "j_ent_raw": round(je, 5),
            "j_last_raw": round(jl, 5),
            "j_ent_scaled": round(jse, 5),
            "j_last_scaled": round(jsl, 5),
            "j_total_scaled": round(jse + jsl, 5),
            "eta_last_scaled": round(eta, 4),
            "u_norm_ent": round(float(np.mean(u_norm_ent[li])), 3) if u_norm_ent[li] else 0.0,
            "u_norm_last": round(float(np.mean(u_norm_last[li])), 3) if u_norm_last[li] else 0.0,
        }
    return out


@torch.no_grad()
def _compute_logit_lens_trajectory(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    gold_values: Sequence[str],
    *,
    batch_fixed: int = 16,
) -> Dict[int, float]:
    """Bare-model logit-lens mean `p_base^(l)(y_orig_first_tok)` across all layers `0..L-1`."""
    n_layers = len(get_transformer_layers(model))
    dev = get_model_device(model)
    norm_mod = model.model.norm if hasattr(model, "model") and hasattr(model.model, "norm") else None
    lm_head = model.get_output_embeddings()
    if norm_mod is None or lm_head is None:
        return {li: 0.0 for li in range(n_layers)}

    tgt_ids = []
    for v in gold_values:
        vt = tok.encode(" " + v, add_special_tokens=False)
        tgt_ids.append(int(vt[0]) if vt else int(tok.eos_token_id))

    probs_by_l: Dict[int, List[float]] = {li: [] for li in range(n_layers)}
    for st, actual_n, _lens, _seqs, _ids, _am, _u, _attn, h_cpu in _forward_capture_bucket(
        model, tok, prompts, batch_fixed=batch_fixed, capture_attn=False, capture_h_out=True
    ):
        tg = tgt_ids[st : st + actual_n]
        for li in range(n_layers):
            h_d = h_cpu[li].to(device=dev, dtype=lm_head.weight.dtype)
            lg = lm_head(norm_mod(h_d)).float()
            pr = F.softmax(lg, dim=-1)
            for bi in range(actual_n):
                probs_by_l[li].append(float(pr[bi, tg[bi]].item()))
    return {li: round(float(np.mean(probs_by_l[li])), 4) if probs_by_l[li] else 0.0 for li in range(n_layers)}


def run_phase1_for_model(
    model_id: str,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    *,
    dtype: str = "bfloat16",
    device: str = "auto",
    attn_impl: str = "eager",
    batch_fixed: int = 16,
    seed: int = 7,
    trust_remote_code: bool = False,
) -> Dict[str, Any]:
    t0 = time.time()
    print(f"[exp21-p1] === Loading {model_id} (dtype={dtype}, device={device}, attn={attn_impl}, trust_remote_code={trust_remote_code}) ===", flush=True)
    model, tok = _load_model_exp21(
        model_id, dtype=dtype, device=device, attn_impl=attn_impl, trust_remote_code=trust_remote_code
    )
    all_layers = get_transformer_layers(model)
    n_layers = len(all_layers)
    d_model = int(model.config.hidden_size)
    rec = _build_prompt_records(snapshot, bench)
    folds = build_disjoint_cal_folds(snapshot, bench, n_folds=3, seed=seed)

    # 1. Extract canonical IN_DB keys (180 entities) + CAL_NULL background tokens for ABTT/ZCA
    print(f"[exp21-p1] Step 1/6: Canonical keys + CAL_NULL background stats ({n_layers}L)...", flush=True)
    in_canon_feats = _collect_pooled_and_ent_features(
        model, tok, rec["in_canon_prompts"], rec["in_canon_ents"], batch_fixed=batch_fixed, seed=seed
    )

    # Build CAL_NULL prompts split strictly by the 3 disjoint entity folds (fit vs cal_frames)
    cn_fit_prompts, cn_fit_y, cn_fit_rel, cn_fit_tmpl, cn_fit_fold = [], [], [], [], []
    cn_cal_prompts, cn_cal_y, cn_cal_rel, cn_cal_tmpl, cn_cal_fold = [], [], [], [], []
    rel_to_id = {r: i for i, r in enumerate(rec["stored_rels"] + rec["cal_neg_rels"])}
    for fi, fold_ents in enumerate(folds["cal_null_folds"]):
        for e in fold_ents:
            for r in rec["stored_rels"]:
                rs = _rel_surface(r)
                for ti, (tmpl, _) in enumerate(rec["all_fit_frames"]):
                    cn_fit_prompts.append(wrap_qa(tmpl.format(rel=rs, ent=e["label"])))
                    cn_fit_y.append(1)
                    cn_fit_rel.append(rel_to_id[r])
                    cn_fit_tmpl.append(ti)
                    cn_fit_fold.append(fi)
                for ti, (tmpl, _) in enumerate(rec["all_cal_frames"]):
                    cn_cal_prompts.append(wrap_qa(tmpl.format(rel=rs, ent=e["label"])))
                    cn_cal_y.append(1)
                    cn_cal_rel.append(rel_to_id[r])
                    cn_cal_tmpl.append(ti)
                    cn_cal_fold.append(fi)
            for r in rec["cal_neg_rels"]:
                rs = _rel_surface(r)
                for ti, (tmpl, _) in enumerate(rec["all_fit_frames"]):
                    cn_fit_prompts.append(wrap_qa(tmpl.format(rel=rs, ent=e["label"])))
                    cn_fit_y.append(0)
                    cn_fit_rel.append(rel_to_id[r])
                    cn_fit_tmpl.append(ti)
                    cn_fit_fold.append(fi)
                for ti, (tmpl, _) in enumerate(rec["all_cal_frames"]):
                    cn_cal_prompts.append(wrap_qa(tmpl.format(rel=rs, ent=e["label"])))
                    cn_cal_y.append(0)
                    cn_cal_rel.append(rel_to_id[r])
                    cn_cal_tmpl.append(ti)
                    cn_cal_fold.append(fi)

    # Background tokens come strictly from fold 0+1 CAL_NULL fit prompts + F/R/L cal folds 0+1
    bg_prompts = (
        cn_fit_prompts[:96]
        + [it.prompt for it in folds["F_cal_folds"][0] + folds["F_cal_folds"][1]]
        + [it.prompt for it in folds["R_cal_folds"][0] + folds["R_cal_folds"][1]]
        + folds["L_cal_folds"][0]
        + folds["L_cal_folds"][1]
    )
    bg_feats = _collect_pooled_and_ent_features(
        model, tok, bg_prompts, None, batch_fixed=batch_fixed, capture_bg_tokens_max=8, seed=seed
    )

    # Fit per-layer ABTT-{0,1,3,5}, ent_mean, ThinWoodburyZCA, and geometry stats (K2)
    ent_means: Dict[int, np.ndarray] = {}
    abtts_by_layer: Dict[int, Dict[int, ABTTNormalizer]] = {}
    zcas_by_layer: Dict[int, ThinWoodburyZCA] = {}
    k_banks_by_mode: Dict[int, Dict[str, np.ndarray]] = {}
    jl_mats: Dict[int, np.ndarray] = {}
    k_jl64: Dict[int, np.ndarray] = {}
    k_1bit: Dict[int, np.ndarray] = {}
    geom_stats: Dict[int, Dict[str, float]] = {}

    for li in range(n_layers):
        K_raw = in_canon_feats["ent"][li]
        em = K_raw.mean(axis=0).astype(np.float32)
        ent_means[li] = em
        xb = bg_feats["bg"][li]
        ab_map = {r: ABTTNormalizer.fit(xb, rank_r=r) for r in (0, 1, 3, 5)}
        zca = ThinWoodburyZCA.fit(xb, shrinkage=0.10)
        abtts_by_layer[li] = ab_map
        zcas_by_layer[li] = zca
        k_banks_by_mode[li] = {
            nm: _norm_key_mat(K_raw, nm, em, ab_map, zca)
            for nm in ("uncentered", "ent_mean", "bg_mean", "abtt_1", "abtt_3", "abtt_5", "zca_ceiling")
        }
        jlm = make_jl_matrix(d_model, proj_dim=64, seed=seed)
        jl_mats[li] = jlm
        k_jl64[li] = project_jl64(k_banks_by_mode[li]["abtt_3"], jlm)
        k_1bit[li] = pack_1bit_sign(k_banks_by_mode[li]["abtt_3"])

        gn = None
        if hasattr(all_layers[li], "post_attention_layernorm") and hasattr(all_layers[li].post_attention_layernorm, "weight"):
            gn = all_layers[li].post_attention_layernorm.weight.detach().float().cpu().numpy()
        geom_stats[li] = _compute_geometry_stats(K_raw, xb, gamma_weight=gn)

    # 2. Quick OOD pass to locate peak `ent_to_last` mover layer for cross-layer AttnScopedKeyTap
    print(f"[exp21-p1] Step 2/6: Streaming Cluster K + Attention across eval/ood/old/pool5/alias...", flush=True)
    # First get `in_eval` attention/key stats (using tentative mid-late layer = 0.70*L? Better: run once to find peak `ent_to_last` on `cn_cal_prompts`!)
    cn_cal_feats = _collect_pooled_and_ent_features(model, tok, cn_cal_prompts, None, batch_fixed=batch_fixed, seed=seed)
    cn_fit_feats = _collect_pooled_and_ent_features(model, tok, cn_fit_prompts, None, batch_fixed=batch_fixed, seed=seed)

    # Measure `ent_to_last` peak on 64 in_eval prompts (1 pass, tiny!) to select `cross_attn_layer` cleanly
    probe_idx = np.linspace(0, len(rec["in_eval_prompts"]) - 1, 64).round().astype(int).tolist()
    ent_mass_probe = np.zeros(n_layers, dtype=np.float64)
    for st_p, actual_n, lens, _seqs, ids_cpu, _am, _u, attn_cpu, _h in _forward_capture_bucket(
        model, tok, [rec["in_eval_prompts"][i] for i in probe_idx], batch_fixed=batch_fixed, capture_attn=True
    ):
        b_len = ids_cpu.shape[1]
        for bi in range(actual_n):
            gi = probe_idx[st_p + bi]
            off = b_len - lens[bi]
            es_u = find_span_token_indices(tok, rec["in_eval_prompts"][gi], rec["in_eval_ents"][gi], max_prompt_len=b_len)
            es_p = [off + i for i in es_u if 0 <= off + i < b_len]
            if not es_p:
                continue
            for li in range(n_layers):
                ent_mass_probe[li] += float(attn_cpu[li][bi][:, es_p].sum(dim=-1).max().item())
    cross_attn_layer = int(np.argmax(ent_mass_probe))
    print(f"[exp21-p1]   Peak ent->last mover layer (max-head): L{cross_attn_layer}", flush=True)

    # Stream IN_DB eval (720), OOD (60), OLD (48), POOL5 (60)
    ev_in = _stream_key_and_attn_eval(
        model, tok, rec["in_eval_prompts"], rec["in_eval_ents"], rec["in_eval_rels"], rec["in_eval_orders"],
        k_banks_by_mode=k_banks_by_mode, ent_means=ent_means, abtts_by_layer=abtts_by_layer,
        zcas_by_layer=zcas_by_layer, jl_mats=jl_mats, k_jl64=k_jl64, k_1bit=k_1bit,
        batch_fixed=batch_fixed, cross_attn_layer=cross_attn_layer,
        domains=rec["in_eval_doms"], in_canon_doms=rec["in_canon_doms"], track_loc_hist=True,
    )
    ev_ood = _stream_key_and_attn_eval(
        model, tok, rec["ood_prompts"], rec["ood_ents"], rec["ood_rels"], rec["ood_orders"],
        k_banks_by_mode=k_banks_by_mode, ent_means=ent_means, abtts_by_layer=abtts_by_layer,
        zcas_by_layer=zcas_by_layer, jl_mats=jl_mats, k_jl64=k_jl64, k_1bit=k_1bit,
        batch_fixed=batch_fixed, cross_attn_layer=cross_attn_layer,
        domains=rec["ood_doms"], in_canon_doms=rec["in_canon_doms"], track_loc_hist=True,
    )
    # Alias retrieval (`N=496`, split by `diff_last_tok` vs `same_last_tok`)
    al_items = rec["alias_items"]
    al_prompts = [it["prompt"] for it in al_items]
    al_ents = [it["alias"] for it in al_items]
    al_rels = [it["relation"] for it in al_items]
    al_orders = [it.get("word_order", "rel_first") for it in al_items]
    al_tgt = [rec["qid_to_canon_idx"][it["qid"]] for it in al_items]
    al_diff = []
    for it in al_items:
        tc = tok.encode(it["entity"], add_special_tokens=False)
        ta = tok.encode(it["alias"], add_special_tokens=False)
        al_diff.append(bool((tc[-1] if tc else -1) != (ta[-1] if ta else -2)))
    ev_alias = _stream_key_and_attn_eval(
        model, tok, al_prompts, al_ents, al_rels, al_orders,
        k_banks_by_mode=k_banks_by_mode, ent_means=ent_means, abtts_by_layer=abtts_by_layer,
        zcas_by_layer=zcas_by_layer, jl_mats=jl_mats, k_jl64=k_jl64, k_1bit=k_1bit,
        batch_fixed=batch_fixed, cross_attn_layer=cross_attn_layer,
        track_alias_target_idx=al_tgt, track_last_tok_diff=al_diff,
    )

    # CAL_NULL self-alias retrieval AUC (34 entities, strictly disjoint from IN_DB!)
    cn_al_pairs = folds["cal_null_alias_pairs"]
    cn_canon_uniq: Dict[str, Tuple[str, str]] = {}
    for p in cn_al_pairs:
        cn_canon_uniq[p["qid"]] = (p["canon_prompt"], p["entity"])
    cn_qids_ord = sorted(cn_canon_uniq)
    cn_qid_idx = {q: i for i, q in enumerate(cn_qids_ord)}
    cn_c_feats = _collect_pooled_and_ent_features(
        model, tok, [cn_canon_uniq[q][0] for q in cn_qids_ord], [cn_canon_uniq[q][1] for q in cn_qids_ord],
        batch_fixed=batch_fixed, seed=seed,
    )
    cn_a_feats = _collect_pooled_and_ent_features(
        model, tok, [p["alias_prompt"] for p in cn_al_pairs], [p["alias"] for p in cn_al_pairs],
        batch_fixed=batch_fixed, seed=seed,
    )
    cn_alias_auc = {}
    for li in range(n_layers):
        ab3 = abtts_by_layer[li][3]
        Kc = ab3.transform_np(cn_c_feats["ent"][li], normalize=True)
        Qa = ab3.transform_np(cn_a_feats["ent"][li], normalize=True)
        sim = Qa @ Kc.T  # (n_al, n_cn)
        pos_s, neg_s = [], []
        for qi, pair in enumerate(cn_al_pairs):
            ti = cn_qid_idx[pair["qid"]]
            pos_s.append(float(sim[qi, ti]))
            neg_m = np.ones(len(cn_qids_ord), dtype=bool)
            neg_m[ti] = False
            if np.any(neg_m):
                neg_s.append(float(sim[qi, neg_m].max()))
        y_a = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
        s_a = np.concatenate([pos_s, neg_s])
        cn_alias_auc[li] = round(_safe_auroc(y_a, s_a), 4)

    # 3. Cluster G: Disjoint 3-fold `CAL` CV probing (t_last vs content_mean vs content_max)
    print(f"[exp21-p1] Step 3/6: Cluster G (g_rel 3-fold CV, t_last vs mean/max pool, MANOVA SNR)...", flush=True)
    in_eval_feats = _collect_pooled_and_ent_features(model, tok, rec["in_eval_prompts"], None, batch_fixed=batch_fixed, seed=seed)
    p5_feats = _collect_pooled_and_ent_features(model, tok, rec["pool5_prompts"], None, batch_fixed=batch_fixed, seed=seed)
    prose_feats = _collect_pooled_and_ent_features(model, tok, rec["prose_eval"], None, batch_fixed=batch_fixed, seed=seed)

    neg_extra_by_fold = []
    for fi in range(3):
        ps = (
            [it.prompt for it in folds["F_cal_folds"][fi]]
            + [it.prompt for it in folds["R_cal_folds"][fi]]
            + folds["L_cal_folds"][fi]
            + [it.prompt for it in folds["AXIS1_folds"][fi]]
        )
        neg_extra_by_fold.append(_collect_pooled_and_ent_features(model, tok, ps, None, batch_fixed=batch_fixed, seed=seed))

    cn_fit_y_a = np.array(cn_fit_y, dtype=np.int64)
    cn_cal_y_a = np.array(cn_cal_y, dtype=np.int64)
    cn_fit_rel_a = np.array(cn_fit_rel, dtype=np.int64)
    cn_fit_tmpl_a = np.array(cn_fit_tmpl, dtype=np.int64)
    cn_fit_fold_a = np.array(cn_fit_fold, dtype=np.int64)
    cn_cal_fold_a = np.array(cn_cal_fold, dtype=np.int64)
    in_ord_a = np.array(rec["in_eval_orders"])
    p5_ord_a = np.array(rec["pool5_orders"])

    g_stats: Dict[int, Dict[str, Any]] = {}
    for li in range(n_layers):
        l_rec: Dict[str, Any] = {}
        snr_val = _compute_manova_snr(cn_fit_feats["last"][li], cn_fit_rel_a, cn_fit_tmpl_a)
        l_rec["manova_snr_rel_over_tmpl"] = round(snr_val, 4)

        for pm in ("last", "mean", "max"):
            # 3-fold strictly disjoint entity-grouped CV for g_rel probe & calibration
            in_z_folds, p5_z_folds, pr_z_folds = [], [], []
            p5_blk_folds, pr_blk_folds, in_pass_folds, dz_folds, oracle_p5_blk_folds = [], [], [], [], []
            for val_f in range(3):
                fit_m = cn_fit_fold_a != val_f
                cal_m = cn_cal_fold_a == val_f
                ext_fit_idx = [f for f in range(3) if f != val_f]
                X_neg_ext = np.concatenate([neg_extra_by_fold[f][pm][li] for f in ext_fit_idx], axis=0)
                X_fit = np.concatenate([cn_fit_feats[pm][li][fit_m], X_neg_ext], axis=0)
                y_fit = np.concatenate([cn_fit_y_a[fit_m], np.zeros(len(X_neg_ext), dtype=np.int64)], axis=0)

                probe = fit_layer_rel_probe(X_fit, y_fit, li, c_reg=0.05, pool_mode=pm, seed=seed)
                z_fit_pos = probe.predict_raw_logits(cn_fit_feats[pm][li][fit_m & (cn_fit_y_a == 1)])
                z_cal_pos = probe.predict_raw_logits(cn_cal_feats[pm][li][cal_m & (cn_cal_y_a == 1)])
                z_cal_neg = np.concatenate([
                    probe.predict_raw_logits(cn_cal_feats[pm][li][cal_m & (cn_cal_y_a == 0)]),
                    probe.predict_raw_logits(neg_extra_by_fold[val_f][pm][li]),
                ], axis=0)
                dz = abs(float(z_fit_pos.mean() - z_cal_pos.mean())) / max(float(z_fit_pos.std()), 1e-6)
                dz_folds.append(dz)

                # Calibrate tau_g on disjoint val_f CAL fold (target TPR = 0.95)
                pos_q = float(np.quantile(z_cal_pos, 0.05))
                neg_p95 = float(np.quantile(z_cal_neg, 0.95))
                tau_g = neg_p95 + 0.25 * (pos_q - neg_p95) if pos_q >= neg_p95 else pos_q

                z_in = probe.predict_raw_logits(in_eval_feats[pm][li])
                z_p5 = probe.predict_raw_logits(p5_feats[pm][li])
                z_pr = probe.predict_raw_logits(prose_feats[pm][li])
                in_z_folds.append(z_in)
                p5_z_folds.append(z_p5)
                pr_z_folds.append(z_pr)
                in_pass_folds.append(float(np.mean(z_in >= tau_g)))
                p5_blk_folds.append(float(np.mean(z_p5 < tau_g)))
                pr_blk_folds.append(float(np.mean(z_pr < tau_g)))

                tau_oracle95 = float(np.quantile(z_in, 0.05))
                oracle_p5_blk_folds.append(float(np.mean(z_p5 < tau_oracle95)))

            z_in_m = np.mean(in_z_folds, axis=0)
            z_p5_m = np.mean(p5_z_folds, axis=0)
            y_p5 = np.concatenate([np.ones(len(z_in_m)), np.zeros(len(z_p5_m))])
            s_p5 = np.concatenate([z_in_m, z_p5_m])
            au_all = _safe_auroc(y_p5, s_p5)
            au_rf = _safe_auroc(
                np.concatenate([np.ones((in_ord_a == "rel_first").sum()), np.zeros((p5_ord_a == "rel_first").sum())]),
                np.concatenate([z_in_m[in_ord_a == "rel_first"], z_p5_m[p5_ord_a == "rel_first"]]),
            )
            au_ef = _safe_auroc(
                np.concatenate([np.ones((in_ord_a == "ent_first").sum()), np.zeros((p5_ord_a == "ent_first").sum())]),
                np.concatenate([z_in_m[in_ord_a == "ent_first"], z_p5_m[p5_ord_a == "ent_first"]]),
            )
            l_rec[pm] = {
                "pool5_auroc": round(au_all, 4),
                "pool5_auroc_rf": round(au_rf, 4),
                "pool5_auroc_ef": round(au_ef, 4),
                "in_pass_rate": round(float(np.mean(in_pass_folds)), 4),
                "pool5_block_rate": round(float(np.mean(p5_blk_folds)), 4),
                "pool5_block_oracle95": round(float(np.mean(oracle_p5_blk_folds)), 4),
                "prose_block_rate": round(float(np.mean(pr_blk_folds)), 4),
                "delta_z_tmpl": round(float(np.mean(dz_folds)), 4),
                "cal_to_oracle_gap": round(float(np.mean(oracle_p5_blk_folds) - np.mean(p5_blk_folds)), 4),
            }
        g_stats[li] = l_rec

    # 4. Cluster W1: Input-scaled post-MLP Jacobian controllability (4 fixed (16, 64) batches)
    print(f"[exp21-p1] Step 4/6: Cluster W1 Jacobian controllability (4 x B={batch_fixed}, T=64)...", flush=True)
    w1_stats = _compute_w1_jacobian_controllability(model, tok, snapshot, batch_fixed=batch_fixed, bucket_len=64)

    # 5. Cluster W2: Bare-model logit-lens trajectory on OLD_WORLD & WIKI_CF
    print(f"[exp21-p1] Step 5/6: Cluster W2 bare logit-lens trajectory (OLD_WORLD + WIKI_CF)...", flush=True)
    ll_old = _compute_logit_lens_trajectory(model, tok, rec["old_prompts"], rec["old_vals"], batch_fixed=batch_fixed)
    ll_cf = _compute_logit_lens_trajectory(model, tok, rec["cf_prompts"], rec["cf_orig_vals"], batch_fixed=batch_fixed)

    # 6. Assemble complete per-layer atlas JSON
    print(f"[exp21-p1] Step 6/6: Assembling full-depth atlas report...", flush=True)
    y_ood = np.concatenate([np.ones(len(rec["in_eval_prompts"])), np.zeros(len(rec["ood_prompts"]))])
    norm_modes = ("uncentered", "ent_mean", "bg_mean", "abtt_1", "abtt_3", "abtt_5", "zca_ceiling")
    scopes = ("oracle_ent_pos", "all_tok_max", "content_mask_max", "attn_mean_same", "attn_top3_same", "attn_mean_cross", "attn_top3_cross")

    layers_out: List[Dict[str, Any]] = []
    for li in range(n_layers):
        k_grid: Dict[str, Dict[str, float]] = {}
        for nm in norm_modes:
            k_grid[nm] = {}
            for sc in scopes:
                si = ev_in["scores"][li][nm][sc]
                so = ev_ood["scores"][li][nm][sc]
                k_grid[nm][sc] = round(_safe_auroc(y_ood, np.concatenate([si, so])), 4)

        in_ab3_or = ev_in["scores"][li]["abtt_3"]["oracle_ent_pos"]
        ood_ab3_or = ev_ood["scores"][li]["abtt_3"]["oracle_ent_pos"]
        denom_d = math.sqrt(0.5 * (float(in_ab3_or.var()) + float(ood_ab3_or.var())) + 1e-8)
        d_prime = float((in_ab3_or.mean() - ood_ab3_or.mean()) / denom_d)

        jl_au = round(_safe_auroc(y_ood, np.concatenate([ev_in["jl64_abtt3_cm"][li], ev_ood["jl64_abtt3_cm"][li]])), 4)
        b1_au = round(_safe_auroc(y_ood, np.concatenate([ev_in["bit1_abtt3_cm"][li], ev_ood["bit1_abtt3_cm"][li]])), 4)

        layers_out.append({
            "layer": li,
            "frac_depth": round(li / max(1.0, float(n_layers - 1)), 4),
            "cluster_k": {
                "auroc_grid": k_grid,
                "jl64_abtt3_cm_auroc": jl_au,
                "sign1bit_abtt3_cm_auroc": b1_au,
                "mean_in_late_diag": round(float(ev_in["scores"][li]["ent_mean"]["all_tok_max"].mean()), 4),
                "mean_ood_late_diag": round(float(ev_ood["scores"][li]["ent_mean"]["all_tok_max"].mean()), 4),
                "loc_acc_in": ev_in["loc_acc"][li],
                "loc_acc_ood": ev_ood["loc_acc"][li],
                "loc_hist_in": ev_in["loc_hist"][li],
                "loc_hist_ood": ev_ood["loc_hist"][li],
                "fisher_d_prime_abtt3_oracle": round(d_prime, 4),
                "same_dom_ood_cos_abtt3": round(float(ev_ood["same_dom_cos"][li].mean()), 4) if ev_ood["same_dom_cos"][li].size else 0.0,
                "cross_dom_ood_cos_abtt3": round(float(ev_ood["cross_dom_cos"][li].mean()), 4) if ev_ood["cross_dom_cos"][li].size else 0.0,
                "alias_top1_abtt3": ev_alias["alias_top1"][li],
                "alias_cos_mean_abtt3": ev_alias["alias_cos_mean"][li],
                "cal_null_self_alias_auc_abtt3": cn_alias_auc[li],
                "geometry": geom_stats[li],
            },
            "cluster_g": {
                **g_stats[li],
                "attn_mass": ev_in["attn_mass"][li],
            },
            "cluster_w": {
                **w1_stats[li],
                "logit_lens_old_p1": ll_old[li],
                "logit_lens_cf_orig_p1": ll_cf[li],
            },
        })

    # Compute crisp summary peak layers for quick planner review
    best_k_ent_mean_all = max(range(n_layers), key=lambda i: layers_out[i]["cluster_k"]["auroc_grid"]["ent_mean"]["all_tok_max"])
    best_k_abtt3_cm = max(range(n_layers), key=lambda i: layers_out[i]["cluster_k"]["auroc_grid"]["abtt_3"]["content_mask_max"])
    best_k_abtt3_alias_joint = max(
        range(n_layers),
        key=lambda i: layers_out[i]["cluster_k"]["auroc_grid"]["abtt_3"]["content_mask_max"]
        + 0.5 * layers_out[i]["cluster_k"]["cal_null_self_alias_auc_abtt3"],
    )
    best_g_last = max(range(n_layers), key=lambda i: (layers_out[i]["cluster_g"]["last"]["pool5_auroc"], layers_out[i]["cluster_g"]["last"]["pool5_block_rate"]))
    best_g_mean = max(range(n_layers), key=lambda i: (layers_out[i]["cluster_g"]["mean"]["pool5_auroc"], layers_out[i]["cluster_g"]["mean"]["pool5_block_rate"]))

    late_ref = int(round(0.75 * (n_layers - 1)))
    result = {
        "schema_version": "exp21_phase1_atlas_v1",
        "model_id": model_id,
        "model_tag": _model_tag(model_id),
        "num_layers": n_layers,
        "hidden_size": d_model,
        "dtype": dtype,
        "attn_impl": attn_impl,
        "device_requested": device,
        "device_actual": str(get_model_device(model)),
        "snapshot_sha256": snapshot.get("sha256", ""),
        "wall_seconds": round(time.time() - t0, 2),
        "cross_attn_layer": cross_attn_layer,
        "n_cal_null_alias_pairs": len(cn_al_pairs),
        "n_alias_diff_last_tok": int(sum(al_diff)),
        "n_alias_same_last_tok": int(len(al_diff) - sum(al_diff)),
        "summary_peaks": {
            "best_k_ent_mean_all_tok": best_k_ent_mean_all,
            "best_k_ent_mean_all_tok_auroc": layers_out[best_k_ent_mean_all]["cluster_k"]["auroc_grid"]["ent_mean"]["all_tok_max"],
            "best_k_abtt3_cm": best_k_abtt3_cm,
            "best_k_abtt3_cm_auroc": layers_out[best_k_abtt3_cm]["cluster_k"]["auroc_grid"]["abtt_3"]["content_mask_max"],
            "best_k_abtt3_alias_joint": best_k_abtt3_alias_joint,
            "late_ref_layer": late_ref,
            "late_ref_ent_mean_all_tok_auroc": layers_out[late_ref]["cluster_k"]["auroc_grid"]["ent_mean"]["all_tok_max"],
            "late_ref_abtt3_cm_auroc": layers_out[late_ref]["cluster_k"]["auroc_grid"]["abtt_3"]["content_mask_max"],
            "late_ref_zca_cm_auroc": layers_out[late_ref]["cluster_k"]["auroc_grid"]["zca_ceiling"]["content_mask_max"],
            "best_g_last": best_g_last,
            "best_g_last_pool5_auroc": layers_out[best_g_last]["cluster_g"]["last"]["pool5_auroc"],
            "best_g_last_pool5_block": layers_out[best_g_last]["cluster_g"]["last"]["pool5_block_rate"],
            "best_g_mean": best_g_mean,
            "best_g_mean_pool5_auroc": layers_out[best_g_mean]["cluster_g"]["mean"]["pool5_auroc"],
            "best_g_mean_pool5_block": layers_out[best_g_mean]["cluster_g"]["mean"]["pool5_block_rate"],
            "early_ref_layer": int(round(0.25 * (n_layers - 1))),
            "early_ref_g_last_pool5_auroc": layers_out[int(round(0.25 * (n_layers - 1)))]["cluster_g"]["last"]["pool5_auroc"],
            "early_ref_g_mean_pool5_auroc": layers_out[int(round(0.25 * (n_layers - 1)))]["cluster_g"]["mean"]["pool5_auroc"],
            "early_ref_g_max_pool5_auroc": layers_out[int(round(0.25 * (n_layers - 1)))]["cluster_g"]["max"]["pool5_auroc"],
            "causal_gap_layers": best_g_last - best_k_abtt3_alias_joint,
        },
        "layers": layers_out,
    }

    bad = _count_bad_finite(result)
    assert bad == 0, f"Found {bad} non-finite numbers in Phase 1 report for {model_id}!"
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="CCBG Exp21 Phase 1: Full-Depth Mechanistic Atlas")
    parser.add_argument("--snapshot", type=str, default="data/wikidata_exp17_snapshot.json")
    parser.add_argument(
        "--models",
        type=str,
        default="Qwen/Qwen2.5-0.5B-Instruct",
        help="Comma-separated HF model IDs",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--attn-impl", type=str, default="eager")
    parser.add_argument("--batch-fixed", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out-dir", type=str, default="reports")
    parser.add_argument("--trust-remote-code", action="store_true", default=False)
    args = parser.parse_args()

    snap_path = Path(args.snapshot)
    if not snap_path.exists():
        raise FileNotFoundError(f"Snapshot not found: {snap_path}")
    snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    bench = build_all_benchmarks()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for mid in models:
        rep = run_phase1_for_model(
            mid, snapshot, bench,
            dtype=args.dtype, device=args.device, attn_impl=args.attn_impl,
            batch_fixed=args.batch_fixed, seed=args.seed,
            trust_remote_code=args.trust_remote_code,
        )
        out_path = out_dir / f"exp21_phase1_atlas_{rep['model_tag']}.json"
        out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"[exp21-p1] SAVED {out_path} ({rep['wall_seconds']}s) peaks={rep['summary_peaks']}", flush=True)


if __name__ == "__main__":
    main()
