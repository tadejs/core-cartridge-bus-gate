#!/usr/bin/env python3
"""Phase 2 of CCBG Experiment 21: Frozen Cartridges, Unconfounded Decoupling Proof,
Trainability, Live KV-Cache Parity & 3-Level WIKI_MIXED_BUS Stress Suite.

Features:
  - Compiles & caches frozen `r=4` `gate_up_down` rsLoRA cartridges (`<cache_dir>/cartridges/*.pt`)
    using the exact `exp17` training recipe (`safe_kl_div`, `null_act_weight=0.08`, zero mutation).
  - Extracts bare 1-pass causal `mlp_u` activation banks once per model across all `L` layers.
  - Compares 13 gate configurations (strictly disjoint 3-fold CAL CV, ZERO eval leakage) across
    `dedup_fp16`, `jl64_fp16`, and `sign_1bit` key stores on identical frozen cartridges:
      1. `Pinned-Stock` (`L_write` average, `ent_mean`, `all_tok`, `t_last`)
      2. `Pinned-Cos-1Pass` (`l0`, `ent_mean`, `all_tok`, `t_last`)
      3. `Pinned-Upgraded-1Pass` (`l0`, `content_mask + ABTT-3`, `t_last`)
      4. `Pinned-Upgraded-Mean-1Pass` (`l0`, `content_mask + ABTT-3`, `content_mean`)
      5. `Coupled-Best-1Pass` (`l_key == l_rel == l* <= l0`, `content_mask + ABTT-3`, best pool)
      6. `Uniform-All-Pre` (uniform avg across `l <= l0`, `content_mask + ABTT-3`)
      7. `CAL-Select-k1` (discrete decoupled `l_key* != l_rel* <= l0` + `rel_pool_mode`)
      8. `CAL-Select-k2` (top-2 per branch)
      9. `JointTapGate-k1` (`entmax_1.5` + L2,1 + IRM cross-template variance penalty, pruned k=1)
     10. `JointTapGate-k2` (pruned k=2)
     11. `DynamicDepthRouter-Margin` (`<32`-scalar certainty router over top-4 CAL layers)
     12. `PostWrite-Late-g_rel` (non-causal 2-pass reference for `CAUSAL_HORIZON_LIMITED`)
     13. `EVAL-Oracle-Ceiling` (post-hoc ceiling over `C_pre(L_write)`)
  - Runs 10,000-rep entity-clustered paired bootstrap 95% CIs + entity-paired Wilcoxon tests
    + pre-registered Carbon H4 regime classification (`DECOUPLED_WIN`, `FIXED_SUFFICIENT`, etc.).
  - Runs Live 1-Pass KV-Cache `model.generate(use_cache=True)` parity audit (24 prompts).
  - Runs 3-Level `WIKI_MIXED_BUS` stress suite (Level 1 segmented, Level 2 unsegmented
    multi-clause, Level 3A/3B symmetric single-sentence dual-entity adversarial with
    CAL-learned sparse head weights `omega in Delta^H` for `AttnScopedKeyTap`).
  - Runs Zero-Shot Cross-Schema Transfer (`cinema+literature` -> held-out `institutions`).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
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
from ccbg.env import get_model_device, get_transformer_layers, is_xla_device, safe_kl_div, xla_mark_step  # noqa: E402
from ccbg.operators import DBCartridge  # noqa: E402
from ccbg.sharding import hamming_cosine_approx, make_jl_matrix, pack_1bit_sign, project_jl64  # noqa: E402
from ccbg.splice import get_special_token_ids  # noqa: E402
from ccbg.tap_gate import (  # noqa: E402
    ABTTNormalizer,
    DecoupledTapGate,
    DynamicDepthRouterMargin,
    LastTokenAttnExtractor,
    LayerRelProbe,
    _rel_surface,
    _safe_auroc,
    build_cal_dual_entity_prompts,
    build_content_token_mask,
    build_disjoint_cal_folds,
    classify_regime_verdict,
    clustered_paired_bootstrap_ci,
    entity_paired_wilcoxon,
    find_span_token_indices,
    fit_attn_scope_head_weights,
    fit_joint_tap_gate_key,
    fit_joint_tap_gate_rel_multipool,
    fit_layer_rel_probe,
    get_causal_horizon,
    get_mlp_u_hook_module,
    prune_topk_weights,
    score_key_tokens_with_scope,
    verify_causal_tap_invariance,
    zero_shot_cross_schema_transfer,
)
from scripts.run_exp17_wikidata_compression import (  # noqa: E402
    DEFAULT_EVAL_FRAMES,
    DEFAULT_TRAIN_FRAMES,
    MLPCartridgePatch,
    _batched_greedy_generate,
    _build_null_prompts,
    _cache_base_lp,
    _compute_delta_kl_vs_base,
    _train_cartridge,
    flatten_facts,
    normalize_answer,
    prompts_hash,
    resolve_depth_bands,
    token_f1,
)
from scripts.run_exp21_phase1_atlas import (  # noqa: E402
    _count_bad_finite,
    _load_model_exp21,
    _model_tag,
    _select_bucket,
)

DEFAULT_MODELS: Tuple[str, ...] = (
    "Qwen/Qwen2.5-0.5B-Instruct",
    "unsloth/Llama-3.2-1B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
)
KEY_MODES: Tuple[str, ...] = ("dedup_fp16", "jl64_fp16", "sign_1bit")
SLIDING_BANDS_Q15: Dict[str, List[int]] = {
    "band_mid1": [9, 10, 11, 12, 13],
    "center_mid": [12, 13, 14, 15, 16],
    "band_mid2": [21, 22, 23, 24, 25],
}


# ---------------------------------------------------------------------------
# 1. Tokenization, Cartridge Compilation, Caching & Ungated Eval
# ---------------------------------------------------------------------------

def _tokenize_left_pad(
    tok: Any,
    prompts: Sequence[str],
    dev: torch.device,
    max_len: int = 160,
    pad_to: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (getattr(tok, "eos_token_id", None) or 0))
    seqs = [tok.encode(str(p), add_special_tokens=True)[:max_len] for p in prompts]
    mlen = max(1, max(len(s) for s in seqs))
    if pad_to is not None:
        mlen = max(mlen, int(pad_to))
    elif is_xla_device(dev):
        mlen = min(int(max_len), _select_bucket(mlen, buckets=(32, 64, 96, 128, 160)))
    ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), mlen), dtype=torch.long)
    lens: List[int] = []
    for bi, s in enumerate(seqs):
        ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
        am[bi, mlen - len(s) :] = 1
        lens.append(len(s))
    return ids.to(dev), am.to(dev), lens


@torch.no_grad()
def _batched_greedy_generate_dispatch(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 12,
    batch_size: int = 32,
) -> List[str]:
    dev = get_model_device(model)
    if not is_xla_device(dev):
        if not prompts:
            return []
        use_math_sdpa = (
            dev.type == "cuda"
            and hasattr(torch.nn.attention, "sdpa_kernel")
            and hasattr(torch.nn.attention, "SDPBackend")
        )
        pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else pad_id
        vocab_sz = int(len(tok))
        eff_bs = max(1, min(int(batch_size), len(prompts)))
        outputs: List[str] = []
        ctx = (
            torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH)
            if use_math_sdpa
            else contextlib.nullcontext()
        )
        from scripts.run_exp17_wikidata_compression import _tokenize_padded
        if dev.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        with ctx:
            for i0 in range(0, len(prompts), eff_bs):
                chunk = prompts[i0 : i0 + eff_bs]
                ids, am = _tokenize_padded(tok, chunk, dev)
                plen = int(ids.shape[1])
                gen = model.generate(
                    input_ids=ids,
                    attention_mask=am,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
                for bi in range(len(chunk)):
                    tids = [int(t) for t in gen[bi, plen:].tolist()]
                    if vocab_sz > 0 and any(t < 0 or t >= vocab_sz for t in tids):
                        print(f"  [warn] out-of-range token IDs in greedy generate (vocab={vocab_sz}); clamping invalid tokens to pad_id", flush=True)
                        tids = [t if (0 <= t < vocab_sz) else pad_id for t in tids]
                    txt = tok.decode(tids, skip_special_tokens=True)
                    outputs.append(txt.split("\n", 1)[0].strip())
        return outputs
    if not prompts:
        return []
    pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (getattr(tok, "eos_token_id", None) or 0))
    eos_id = int(tok.eos_token_id) if getattr(tok, "eos_token_id", None) is not None else pad_id
    eff_bs = max(1, min(int(batch_size), len(prompts)))
    outputs: List[str] = []
    for i0 in range(0, len(prompts), eff_bs):
        chunk = list(prompts[i0 : i0 + eff_bs])
        n_real = len(chunk)
        chunk_run = chunk if n_real == eff_bs else (chunk + [chunk[0]] * (eff_bs - n_real))
        raw_max_len = max(1, max(len(tok.encode(str(p), add_special_tokens=True)[:160]) for p in chunk_run))
        pad_to = min(160, _select_bucket(raw_max_len, buckets=(48, 80, 128, 160)))
        ids, am, _ = _tokenize_left_pad(tok, chunk_run, dev, max_len=160, pad_to=pad_to)
        plen = int(ids.shape[1])
        gen = model.generate(
            input_ids=ids,
            attention_mask=am,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        xla_mark_step(dev)
        gen_cpu = gen[:n_real, plen:].cpu().tolist()
        for bi in range(n_real):
            txt = tok.decode(gen_cpu[bi], skip_special_tokens=True)
            outputs.append(txt.split("\n", 1)[0].strip())
    return outputs


@torch.no_grad()
def _cache_base_lp_dispatch(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    base_cache: Dict[str, Any],
    special_ids: Sequence[int],
    *,
    batch_size: int = 32,
) -> None:
    dev = get_model_device(model)
    if not is_xla_device(dev):
        _cache_base_lp(model, tok, prompts, base_cache, special_ids, batch_size=batch_size)
        return
    key = ("lp_last", prompts_hash(prompts))
    if key in base_cache or not prompts:
        return
    spec_t = torch.tensor([s for s in special_ids if s >= 0], dtype=torch.long, device=dev) if special_ids else None
    eff_bs = max(1, min(int(batch_size), len(prompts)))
    all_lp = []
    for i0 in range(0, len(prompts), eff_bs):
        chunk = list(prompts[i0 : i0 + eff_bs])
        n_real = len(chunk)
        chunk_run = chunk if n_real == eff_bs else (chunk + [chunk[0]] * (eff_bs - n_real))
        raw_max_len = max(1, max(len(tok.encode(str(p), add_special_tokens=True)[:160]) for p in chunk_run))
        pad_to = min(160, _select_bucket(raw_max_len, buckets=(48, 80, 128, 160)))
        ids, am, _ = _tokenize_left_pad(tok, chunk_run, dev, max_len=160, pad_to=pad_to)
        lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float()
        lg = torch.nan_to_num(lg, nan=0.0, posinf=1e4, neginf=-1e4)
        if spec_t is not None and spec_t.numel() > 0:
            lg = lg.index_fill(-1, spec_t[spec_t < lg.shape[-1]], -1e9)
        lp = F.log_softmax(lg, dim=-1).clamp(-100.0, 0.0)[:n_real]
        xla_mark_step(dev)
        all_lp.append(lp.cpu())
    base_cache[key] = torch.cat(all_lp, dim=0)


@torch.no_grad()
def _compute_delta_kl_vs_base_dispatch(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    base_cache: Dict[str, Any],
    special_ids: Sequence[int],
    *,
    batch_size: int = 32,
) -> np.ndarray:
    dev = get_model_device(model)
    if not is_xla_device(dev):
        return _compute_delta_kl_vs_base(model, tok, prompts, base_cache, special_ids, batch_size=batch_size)
    key = ("lp_last", prompts_hash(prompts))
    if key not in base_cache:
        raise KeyError("Call _cache_base_lp_dispatch(model, ...) before mounting hooks.")
    if not prompts:
        return np.zeros((0,), dtype=np.float64)
    lp_base = base_cache[key]
    spec_t = torch.tensor([s for s in special_ids if s >= 0], dtype=torch.long, device=dev) if special_ids else None
    eff_bs = max(1, min(int(batch_size), len(prompts)))
    all_lp = []
    for i0 in range(0, len(prompts), eff_bs):
        chunk = list(prompts[i0 : i0 + eff_bs])
        n_real = len(chunk)
        chunk_run = chunk if n_real == eff_bs else (chunk + [chunk[0]] * (eff_bs - n_real))
        raw_max_len = max(1, max(len(tok.encode(str(p), add_special_tokens=True)[:160]) for p in chunk_run))
        pad_to = min(160, _select_bucket(raw_max_len, buckets=(48, 80, 128, 160)))
        ids, am, _ = _tokenize_left_pad(tok, chunk_run, dev, max_len=160, pad_to=pad_to)
        lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float()
        lg = torch.nan_to_num(lg, nan=0.0, posinf=1e4, neginf=-1e4)
        if spec_t is not None and spec_t.numel() > 0:
            lg = lg.index_fill(-1, spec_t[spec_t < lg.shape[-1]], -1e9)
        lp = F.log_softmax(lg, dim=-1).clamp(-100.0, 0.0)[:n_real]
        xla_mark_step(dev)
        all_lp.append(lp.cpu())
    lp_sp = torch.cat(all_lp, dim=0)
    p_sp = lp_sp.exp()
    kl = torch.where(p_sp > 0, p_sp * (lp_sp - lp_base), torch.zeros_like(lp_sp)).sum(dim=-1)
    return torch.nan_to_num(kl, nan=0.0, posinf=20.0, neginf=0.0).numpy().astype(np.float64)


def _patch_delta_stats_cpu(patch: MLPCartridgePatch) -> Dict[str, Any]:
    """Exact replica of `MLPCartridgePatch.delta_stats()` computed on CPU (avoids XLA `linalg_qr`)."""
    per_proj_fro: Dict[str, List[float]] = {pr: [] for pr in patch.projs}
    per_proj_erank: Dict[str, List[float]] = {pr: [] for pr in patch.projs}
    all_fros: List[float] = []
    all_eranks: List[float] = []
    with torch.no_grad():
        for li in patch.layers:
            for pr in patch.projs:
                key = f"{li}_{pr}"
                dw = patch.get_delta(li, pr).detach().cpu().float()
                w = patch.mods[(li, pr)].weight.detach().cpu().float()
                fro = float(dw.norm() / w.norm().clamp_min(1e-8))
                _, rb = torch.linalg.qr(patch.B[key].detach().cpu().float(), mode="reduced")
                _, ra = torch.linalg.qr(patch.A[key].detach().cpu().float().T, mode="reduced")
                sv = torch.linalg.svdvals((rb @ ra.T) * patch.scale)
                s_sum = sv.sum()
                if s_sum > 1e-8:
                    p = (sv / s_sum).clamp_min(1e-12)
                    er = min(float(patch.rank), float(torch.exp(-(p * p.log()).sum()).item()))
                else:
                    er = 0.0
                per_proj_fro[pr].append(fro)
                per_proj_erank[pr].append(er)
                all_fros.append(fro)
                all_eranks.append(er)
    return {
        "delta_rel_fro_norm": round(float(np.mean(all_fros)), 4),
        "effective_rank_mean": round(float(np.mean(all_eranks)), 4),
        "fro_by_proj": {pr: round(float(np.mean(vs)), 4) for pr, vs in per_proj_fro.items()},
        "erank_by_proj": {pr: round(float(np.mean(vs)), 4) for pr, vs in per_proj_erank.items()},
    }


@torch.no_grad()
def _extract_null_proj_inputs_xla(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layers_idx: Sequence[int],
    projs: Sequence[str],
    *,
    batch_size: int = 32,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Static-shape XLA capture matching `exp17._extract_null_proj_inputs`."""
    dev = get_model_device(model)
    all_layers = get_transformer_layers(model)
    acc: Dict[Tuple[int, str], List[torch.Tensor]] = {(li, pr): [] for li in layers_idx for pr in projs}
    if not prompts:
        return {}
    eff_bs = max(1, min(int(batch_size), len(prompts)))
    pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (getattr(tok, "eos_token_id", None) or 0))
    for i0 in range(0, len(prompts), eff_bs):
        chunk = list(prompts[i0 : i0 + eff_bs])
        n_real = len(chunk)
        chunk_run = chunk if n_real == eff_bs else (chunk + [chunk[0]] * (eff_bs - n_real))
        seqs = [tok.encode(str(p), add_special_tokens=True)[:160] for p in chunk_run]
        mlen = min(160, _select_bucket(max(1, max(len(s) for s in seqs)), buckets=(48, 80, 128, 160)))
        ids = torch.full((eff_bs, mlen), pad_id, dtype=torch.long)
        am = torch.zeros((eff_bs, mlen), dtype=torch.long)
        for bi, s in enumerate(seqs):
            ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            am[bi, mlen - len(s) :] = 1
        ids_d, am_d = ids.to(dev), am.to(dev)
        buf: Dict[Tuple[int, str], torch.Tensor] = {}
        handles = []
        for li in layers_idx:
            for pr in projs:
                mod = getattr(all_layers[li].mlp, pr)
                def _cap(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: Any, _k: Tuple[int, str] = (li, pr)) -> None:
                    buf[_k] = inp[0][:, -1, :].detach().float()
                handles.append(mod.register_forward_hook(_cap))
        try:
            _ = model(input_ids=ids_d, attention_mask=am_d, use_cache=False)
            xla_mark_step(dev)
        finally:
            for h in handles:
                h.remove()
        for k, v in buf.items():
            acc[k].append(v[:n_real].cpu())
    return {k: torch.cat(vs, dim=0) for k, vs in acc.items()}


def _train_cartridge_xla(
    model: nn.Module,
    tok: Any,
    patch: MLPCartridgePatch,
    facts: Sequence[Dict[str, Any]],
    *,
    kl_cache: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    null_prompts: Sequence[str],
    batch_size: int = 48,
    micro_batch_size: int = 48,
    epochs: int = 30,
    min_steps: int = 450,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    kl_batch: int = 4,
    null_act_weight: float = 0.08,
    k_null: int = 8,
    seed: int = 7,
) -> Dict[str, Any]:
    """Static-shape PyTorch/XLA cartridge compiler preserving the exact `exp17` recipe."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dev = get_model_device(model)
    pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (getattr(tok, "eos_token_id", None) or 0))

    train_examples: List[Tuple[List[int], List[int]]] = []
    val_tok_cache: Dict[str, List[int]] = {}
    for f in facts:
        v = f["value"]
        if v not in val_tok_cache:
            val_tok_cache[v] = tok.encode(" " + v + "\n", add_special_tokens=False)
        t_ids = val_tok_cache[v]
        for q in f["train_qas"]:
            train_examples.append((tok.encode(q, add_special_tokens=True), t_ids))

    n_ex = len(train_examples)
    max_seq_len = max(len(p) + len(t) for p, t in train_examples)
    train_pad_len = max(32, ((max_seq_len + 15) // 16) * 16)
    ids_all = torch.full((n_ex, train_pad_len), pad_id, dtype=torch.long)
    am_all = torch.zeros((n_ex, train_pad_len), dtype=torch.long)
    lbl_all = torch.full((n_ex, train_pad_len), -100, dtype=torch.long)
    ntok_all = np.zeros((n_ex,), dtype=np.int64)
    for i, (p_ids, t_ids) in enumerate(train_examples):
        seq = p_ids + t_ids
        ln = len(seq)
        st = len(p_ids) - 1
        tlen = len(t_ids)
        ids_all[i, :ln] = torch.tensor(seq, dtype=torch.long)
        am_all[i, :ln] = 1
        lbl_all[i, st : st + tlen] = torch.tensor(t_ids, dtype=torch.long)
        ntok_all[i] = tlen

    eff_bs = max(1, min(int(batch_size), n_ex))
    micro_bs = max(1, min(int(micro_batch_size), eff_bs))
    # Guarantee constant micro-batch shapes across every step
    n_micro = max(1, eff_bs // micro_bs)
    eff_bs = n_micro * micro_bs
    grad_accum = n_micro

    kl_has = bool(kl_cache and kl_weight > 0.0)
    kl_b_eff = 0
    if kl_has:
        n_kl = len(kl_cache)
        kl_b_eff = max(1, min(int(kl_batch), n_kl))
        max_kl_len = max(int(seq.shape[0]) for seq, _ in kl_cache)
        kl_pad_len = max(32, ((max_kl_len + 15) // 16) * 16)
        kl_tlen_max = max(int(bp.shape[0]) for _, bp in kl_cache)
        vocab_sz = int(kl_cache[0][1].shape[-1])
        kl_ids_all = torch.full((n_kl, kl_pad_len), pad_id, dtype=torch.long)
        kl_am_all = torch.zeros((n_kl, kl_pad_len), dtype=torch.long)
        kl_pos_all = torch.zeros((n_kl, kl_tlen_max), dtype=torch.long)
        kl_probs_all = torch.zeros((n_kl, kl_tlen_max, vocab_sz), dtype=torch.float32)
        kl_denom_all = torch.ones((n_kl,), dtype=torch.float32)
        for i, (seq, bp) in enumerate(kl_cache):
            ln = int(seq.shape[0])
            tlen = int(bp.shape[0])
            pad_l = kl_tlen_max - tlen
            kl_ids_all[i, :ln] = seq.long()
            kl_am_all[i, :ln] = 1
            kl_pos_all[i, pad_l:] = torch.arange(ln - tlen, ln, dtype=torch.long)
            kl_probs_all[i, pad_l:] = bp.float()
            kl_denom_all[i] = float(max(1, tlen))
        kl_batch_ar = torch.arange(kl_b_eff, dtype=torch.long, device=dev)

    opt = torch.optim.AdamW(patch.parameters(), lr=lr, weight_decay=0.0)
    steps_per_ep = max(1, (n_ex + eff_bs - 1) // eff_bs)
    total_steps = max(min_steps, epochs * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / warmup
        prog = (step_i - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)

    cached_null: Dict[Tuple[int, str], torch.Tensor] = {}
    if null_prompts and null_act_weight > 0.0:
        cached_null = _extract_null_proj_inputs_xla(
            model, tok, list(null_prompts)[:256], patch.layers, patch.projs, batch_size=min(32, max(8, micro_bs))
        )

    ce_start: Optional[float] = None
    ce_end = 0.0
    order = np.arange(n_ex)
    ptr = n_ex

    with patch.parallel_hooks(gamma=1.0):
        for step_i in range(total_steps):
            if ptr + eff_bs > n_ex:
                rng.shuffle(order)
                ptr = 0
            idxs = order[ptr : ptr + eff_bs]
            ptr += eff_bs

            opt.zero_grad(set_to_none=True)
            total_tok_all = float(max(1, int(ntok_all[idxs].sum())))
            step_ce_t = torch.tensor(0.0, device=dev, dtype=torch.float32)

            for mb_i in range(0, eff_bs, micro_bs):
                mb_idx = torch.as_tensor(idxs[mb_i : mb_i + micro_bs], dtype=torch.long)
                ids_b = ids_all[mb_idx].to(dev)
                am_b = am_all[mb_idx].to(dev)
                lbl_b = lbl_all[mb_idx].to(dev)
                logits = model(input_ids=ids_b, attention_mask=am_b, use_cache=False).logits
                ce_sum = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    lbl_b.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                mb_ce = ce_sum / total_tok_all
                mb_ce.backward()
                step_ce_t = step_ce_t + mb_ce.detach()

            aux_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
            has_aux = False
            if kl_has:
                k_picks = torch.as_tensor(rng.integers(0, len(kl_cache), size=kl_b_eff), dtype=torch.long)
                k_ids = kl_ids_all[k_picks].to(dev)
                k_am = kl_am_all[k_picks].to(dev)
                k_pos = kl_pos_all[k_picks].to(dev)
                k_bp = kl_probs_all[k_picks].to(dev)
                k_denom = kl_denom_all[k_picks].to(dev)
                logits_kl = model(input_ids=k_ids, attention_mask=k_am, use_cache=False).logits
                k_lg = logits_kl[kl_batch_ar[:, None], k_pos, :].float()
                k_lp = F.log_softmax(k_lg, dim=-1)
                log_p = torch.log(k_bp.clamp_min(1e-30))
                term = torch.where(k_bp > 0, k_bp * (log_p - k_lp), torch.zeros_like(k_lp))
                kl_val = (term.sum(dim=(-1, -2)) / k_denom).mean()
                aux_loss = aux_loss + kl_weight * kl_val
                has_aux = True

            if cached_null and null_act_weight > 0.0:
                n_pool = next(iter(cached_null.values())).shape[0]
                n_idxs = rng.integers(0, n_pool, size=min(k_null, n_pool))
                neg_pen = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for (li, pr), a_all in cached_null.items():
                    a_n = a_all[n_idxs].to(dev, dtype=torch.float32)
                    dw = patch.get_delta(li, pr)
                    neg_pen = neg_pen + F.linear(a_n, dw).pow(2).mean()
                aux_loss = aux_loss + null_act_weight * (neg_pen / float(len(cached_null)))
                has_aux = True

            if has_aux:
                aux_loss.backward()

            torch.nn.utils.clip_grad_norm_(patch.parameters(), 1.0)
            opt.step()
            sched.step()
            xla_mark_step(dev)

            if step_i == 0:
                ce_start = float(step_ce_t.item())
            if step_i == total_steps - 1:
                ce_end = float(step_ce_t.item())
            elif (step_i + 1) % 150 == 0:
                print(
                    f"      [xla step {step_i + 1}/{total_steps}] ce={float(step_ce_t.item()):.4f} elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

    all_finite = all(bool(torch.isfinite(p.detach().cpu()).all().item()) for p in patch.parameters())
    nan_skips = 0 if all_finite else total_steps
    return {
        "epochs": epochs,
        "batch_size_eff": eff_bs,
        "micro_batch_size": micro_bs,
        "grad_accum": grad_accum,
        "steps_run": total_steps,
        "lr_effective": round(lr, 6),
        "ce_start": round(ce_start or 0.0, 4),
        "ce_end": round(ce_end, 4),
        "compile_wall_s": round(time.time() - t0, 2),
        "peak_vram_mb": 0.0,
        "nan_grad_skips": nan_skips,
    }


def _train_cartridge_dispatch(
    model: nn.Module,
    tok: Any,
    patch: MLPCartridgePatch,
    facts: Sequence[Dict[str, Any]],
    **kwargs: Any,
) -> Dict[str, Any]:
    if is_xla_device(get_model_device(model)):
        return _train_cartridge_xla(model, tok, patch, facts, **kwargs)
    return _train_cartridge(model, tok, patch, facts, **kwargs)


def _build_adversarial_subword_ood(snapshot: Dict[str, Any], tok: Any, *, max_items: int = 72) -> List[Dict[str, str]]:
    """Build OOD queries whose entity label shares trailing subword/word tokens with an IN_DB entity.

    Guarantees ZERO exact entity/alias overlap with IN_DB while testing subword-sink false positives.
    """
    in_labels = {str(e["label"]).lower() for e in snapshot["in_db_entities"]}
    for e in snapshot["in_db_entities"]:
        for al in e.get("aliases", []):
            in_labels.add(str(al).lower())
    stored_rels = list(snapshot["stored_relations"])
    eval_frames = [f["template"] for f in snapshot["templates"]["eval_frames"]]
    prefixes = ("New", "Old", "North", "Grand", "Lost", "Dark")

    # First mine any natural OOD entities sharing last token with IN_DB
    in_last_toks: Dict[int, str] = {}
    for e in snapshot["in_db_entities"]:
        ids = tok.encode(" " + str(e["label"]), add_special_tokens=False)
        if ids:
            in_last_toks[int(ids[-1])] = str(e["label"])

    items: List[Dict[str, str]] = []
    seen_ent: set[str] = set()
    for e in snapshot["ood_entities"]:
        lbl = str(e["label"])
        ids = tok.encode(" " + lbl, add_special_tokens=False)
        if ids and int(ids[-1]) in in_last_toks and lbl.lower() not in in_labels:
            rel = stored_rels[0] if e["domain"] == "cinema" else (stored_rels[2] if e["domain"] == "literature" else stored_rels[4])
            rs = _rel_surface(rel)
            for ti, tmpl in enumerate(eval_frames):
                items.append({
                    "qid": f"ADVS_NAT_{e['qid']}",
                    "entity": lbl,
                    "matched_in_db": in_last_toks[int(ids[-1])],
                    "relation": rel,
                    "domain": e["domain"],
                    "kind": "natural_ood",
                    "prompt": wrap_qa(tmpl.format(rel=rs, ent=lbl)),
                    "order": "rel_first" if ti == 0 else "ent_first",
                })
            seen_ent.add(lbl.lower())

    # Augment deterministically with synthetic suffix-colliding unseen entities (distinct from IN_DB)
    for idx, e in enumerate(snapshot["in_db_entities"]):
        if len(items) >= max_items:
            break
        src_lbl = str(e["label"])
        words = src_lbl.split()
        tail = words[-1] if words else src_lbl
        if len(tail) < 3:
            continue
        pref = prefixes[idx % len(prefixes)]
        cand_lbl = f"{pref} {tail}" if len(words) == 1 else f"{pref} {' '.join(words[-2:])}"
        if cand_lbl.lower() in in_labels or cand_lbl.lower() in seen_ent:
            continue
        c_ids = tok.encode(" " + cand_lbl, add_special_tokens=False)
        s_ids = tok.encode(" " + src_lbl, add_special_tokens=False)
        if not c_ids or not s_ids or int(c_ids[-1]) != int(s_ids[-1]):
            continue
        rel = stored_rels[0] if e["domain"] == "cinema" else (stored_rels[2] if e["domain"] == "literature" else stored_rels[4])
        rs = _rel_surface(rel)
        for ti, tmpl in enumerate(eval_frames):
            items.append({
                "qid": f"ADVS_SYN_{idx:03d}",
                "entity": cand_lbl,
                "matched_in_db": src_lbl,
                "relation": rel,
                "domain": e["domain"],
                "kind": "suffix_collision",
                "prompt": wrap_qa(tmpl.format(rel=rs, ent=cand_lbl)),
                "order": "rel_first" if ti == 0 else "ent_first",
            })
        seen_ent.add(cand_lbl.lower())
    return items[:max_items]


def _tag_alias_last_tok(tok: Any, alias_items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tagged: List[Dict[str, Any]] = []
    for it in alias_items:
        e_ids = tok.encode(" " + str(it["entity"]), add_special_tokens=False)
        a_ids = tok.encode(" " + str(it["alias"]), add_special_tokens=False)
        same_last = bool(e_ids and a_ids and int(e_ids[-1]) == int(a_ids[-1]))
        row = dict(it)
        row["same_last_tok"] = same_last
        tagged.append(row)
    return tagged


@torch.no_grad()
def _per_passage_nll_and_toks(
    model: nn.Module,
    tok: Any,
    passages: Sequence[str],
    *,
    max_len: int = 192,
) -> Tuple[List[float], List[int]]:
    dev = get_model_device(model)
    if is_xla_device(dev) and passages:
        pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (getattr(tok, "eos_token_id", None) or 0))
        seqs = [tok.encode(str(p), add_special_tokens=True, truncation=True, max_length=max_len) for p in passages]
        bsz = len(seqs)
        ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
        am = torch.zeros((bsz, max_len), dtype=torch.long)
        valid_m = torch.zeros((bsz, max_len - 1), dtype=torch.float32)
        ntoks: List[int] = []
        for bi, s in enumerate(seqs):
            ln = len(s)
            ids[bi, :ln] = torch.tensor(s, dtype=torch.long)
            am[bi, :ln] = 1
            if ln >= 2:
                valid_m[bi, : ln - 1] = 1.0
                ntoks.append(ln - 1)
            else:
                ntoks.append(0)
        lg = model(input_ids=ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits[:, :-1, :].float()
        tg = ids[:, 1:].to(dev)
        tok_ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none").reshape(bsz, -1)
        row_nll = (tok_ce * valid_m.to(dev)).sum(dim=1)
        xla_mark_step(dev)
        nlls = [float(x) for x in row_nll.cpu().tolist()]
        return nlls, ntoks
    nlls = []
    ntoks = []
    for p in passages:
        ids = tok.encode(str(p), return_tensors="pt", add_special_tokens=True, truncation=True, max_length=max_len).to(dev)
        if ids.shape[1] < 2:
            nlls.append(0.0)
            ntoks.append(0)
            continue
        lg = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
        tg = ids[:, 1:]
        nll = float(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="sum").item())
        nlls.append(nll)
        ntoks.append(int(tg.numel()))
    return nlls, ntoks


def _make_kl_cache(model: nn.Module, tok: Any, bench: Dict[str, Any], max_items: int = 24) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Build `[(seq_1d, base_probs_2d), ...]` matching `exp17.compute_batched_kl_anchor_loss` exactly."""
    dev = get_model_device(model)
    texts = [str(x)[:180] for x in bench.get("L_cal", [])][:max_items]
    for pool_k in ("F_cal", "R_cal"):
        texts.extend([it.prompt for it in bench.get(pool_k, [])][:8])
    cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        if is_xla_device(dev) and texts:
            pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (getattr(tok, "eos_token_id", None) or 0))
            seqs = [tok.encode(txt, add_special_tokens=True, truncation=True, max_length=128) for txt in texts]
            seqs = [s for s in seqs if len(s) >= 2]
            if not seqs:
                return cache
            bsz = 8
            for i0 in range(0, len(seqs), bsz):
                chunk = seqs[i0 : i0 + bsz]
                n_real = len(chunk)
                chunk_run = chunk if n_real == bsz else (chunk + [chunk[0]] * (bsz - n_real))
                ids = torch.full((bsz, 128), pad_id, dtype=torch.long)
                am = torch.zeros((bsz, 128), dtype=torch.long)
                for bi, s in enumerate(chunk_run):
                    ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    am[bi, : len(s)] = 1
                lg_all = model(input_ids=ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits.float()
                xla_mark_step(dev)
                lg_cpu = lg_all.cpu()
                for bi in range(n_real):
                    ln = len(chunk[bi])
                    tlen = min(16, ln)
                    bp = torch.softmax(lg_cpu[bi, ln - tlen : ln, :], dim=-1).detach()
                    cache.append((torch.tensor(chunk[bi], dtype=torch.long), bp))
            return cache
        for txt in texts:
            ids = tok.encode(txt, return_tensors="pt", add_special_tokens=True, truncation=True, max_length=128).to(dev)
            if ids.shape[1] < 2:
                continue
            tlen = min(16, int(ids.shape[1]))
            lg = model(input_ids=ids, use_cache=False).logits[0, -tlen:, :].float()
            bp = torch.softmax(lg, dim=-1).detach().cpu()
            cache.append((ids[0].detach().cpu(), bp))
    return cache


def _patch_to_cartridge_fp16(patch: MLPCartridgePatch, name: str) -> Tuple[DBCartridge, Dict[Tuple[int, str], torch.Tensor]]:
    deltas: Dict[int, torch.Tensor] = {}
    proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    raw_fp16: Dict[Tuple[int, str], torch.Tensor] = {}
    with torch.no_grad():
        for li in patch.layers:
            pmap: Dict[str, torch.Tensor] = {}
            for pr in patch.projs:
                dw = patch.get_delta(li, pr).detach().cpu().float()
                pmap[pr] = dw
                raw_fp16[(int(li), str(pr))] = dw.half()
            proj_deltas[li] = pmap
            deltas[li] = pmap["down_proj"]
    cart = DBCartridge(
        name=name,
        method=f"exp21_{patch.arch}_r{patch.rank}",
        layers=list(patch.layers),
        deltas=deltas,
        proj_deltas=proj_deltas,
        metadata={
            "arch": patch.arch,
            "key_space": patch.key_space,
            "rank": patch.rank,
            "n_params": patch.n_params,
            "scale": patch.scale,
        },
    )
    return cart, raw_fp16


def _load_cartridge_from_cache(path: Path, name: str) -> Tuple[DBCartridge, Dict[str, Any]]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    deltas: Dict[int, torch.Tensor] = {}
    proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    for (li, pr), t16 in blob["cartridge_deltas"].items():
        li_i = int(li)
        proj_deltas.setdefault(li_i, {})[str(pr)] = t16.float()
    for li_i, pmap in proj_deltas.items():
        deltas[li_i] = pmap["down_proj"]
    cart = DBCartridge(
        name=name,
        method=str(blob["metadata"].get("method", "exp21_cached")),
        layers=sorted(proj_deltas.keys()),
        deltas=deltas,
        proj_deltas=proj_deltas,
        metadata=dict(blob["metadata"]),
    )
    return cart, blob


def _compute_ungated_eval(
    model: nn.Module,
    tok: Any,
    cart: DBCartridge,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    special_ids: Sequence[int],
    adv_subword_ood: Sequence[Dict[str, str]],
    alias_tagged: Sequence[Dict[str, Any]],
    *,
    facts_subset: Optional[Sequence[Dict[str, Any]]] = None,
    base_cache: Optional[Dict[str, Any]] = None,
    prose_passages: Optional[Sequence[str]] = None,
    bare_prose_nlls: Optional[Sequence[float]] = None,
    bare_prose_toks: Optional[Sequence[int]] = None,
    bare_old_em: Optional[float] = None,
    gen_bs: int = 32,
    smoke: bool = False,
) -> Dict[str, Any]:
    eval_facts = list(facts_subset) if facts_subset is not None else flatten_facts(snapshot["in_db_entities"])
    if smoke:
        eval_facts = eval_facts[:16]
    in_prompts, in_vals, in_qids, in_rels = [], [], [], []
    for f in eval_facts:
        for q in f["eval_qas"][:1] if smoke else f["eval_qas"]:
            in_prompts.append(q)
            in_vals.append(f["value"])
            in_qids.append(f["qid"])
            in_rels.append(f["relation"])

    # Stratified alias eval subset (90 items across same/diff last_tok)
    if facts_subset is not None:
        sub_qids = {f["qid"] for f in eval_facts}
        al_cand = [a for a in alias_tagged if a["qid"] in sub_qids]
    else:
        al_cand = list(alias_tagged)
    al_same = [a for a in al_cand if a["same_last_tok"]]
    al_diff = [a for a in al_cand if not a["same_last_tok"]]
    n_al = 8 if smoke else 90
    sel_same = al_same[: min(len(al_same), n_al // 2)]
    sel_diff = al_diff[: min(len(al_diff), n_al - len(sel_same))]
    alias_eval = sel_same + sel_diff

    p5_items = list(snapshot["pool5_queries"])[: (8 if smoke else 60)]
    p5_prompts = [it["prompt"] for it in p5_items]
    old_facts = flatten_facts(snapshot["old_world_popular"])[: (8 if smoke else 48)]
    old_prompts = [f["eval_qas"][0] for f in old_facts]
    old_vals = [f["value"] for f in old_facts]
    passages = list(prose_passages) if prose_passages is not None else [str(x)[:200] for x in bench["L_eval"][: (4 if smoke else 12)]]

    if base_cache is None:
        base_cache = {}
    _cache_base_lp_dispatch(model, tok, p5_prompts, base_cache, special_ids, batch_size=gen_bs)

    if bare_prose_nlls is None or bare_prose_toks is None:
        bare_prose_nlls, bare_prose_toks = _per_passage_nll_and_toks(model, tok, passages)
    if bare_old_em is None:
        bare_old_preds = _batched_greedy_generate_dispatch(model, tok, old_prompts, max_new_tokens=12, batch_size=gen_bs)
        bare_old_em = float(np.mean([int(normalize_answer(p) == normalize_answer(v)) for p, v in zip(bare_old_preds, old_vals)])) if old_vals else 0.0

    # Run mounted evaluations
    patch_handles = []
    all_layers = get_transformer_layers(model)
    try:
        for li, pr, dt in cart.iter_proj_deltas():
            mod = getattr(all_layers[li].mlp, pr)
            d_t = dt.to(device=mod.weight.device, dtype=torch.float32)
            def _hk(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor, dt_m: torch.Tensor = d_t) -> torch.Tensor:
                return out + (inp[0].float() @ dt_m.T).to(dtype=out.dtype)
            patch_handles.append(mod.register_forward_hook(_hk))

        in_preds = _batched_greedy_generate_dispatch(model, tok, in_prompts, max_new_tokens=12, batch_size=gen_bs)
        in_em = [int(normalize_answer(p) == normalize_answer(v)) for p, v in zip(in_preds, in_vals)]
        in_f1 = [float(token_f1(p, v)) for p, v in zip(in_preds, in_vals)]

        al_preds = _batched_greedy_generate_dispatch(model, tok, [a["prompt"] for a in alias_eval], max_new_tokens=12, batch_size=gen_bs)
        al_em = [int(normalize_answer(p) == normalize_answer(a["value"])) for p, a in zip(al_preds, alias_eval)]
        al_same_flags = [bool(a["same_last_tok"]) for a in alias_eval]

        old_preds = _batched_greedy_generate_dispatch(model, tok, old_prompts, max_new_tokens=12, batch_size=gen_bs)
        old_em = [int(normalize_answer(p) == normalize_answer(v)) for p, v in zip(old_preds, old_vals)]

        p5_dkl = _compute_delta_kl_vs_base_dispatch(model, tok, p5_prompts, base_cache, special_ids, batch_size=gen_bs)
        mnt_prose_nlls, mnt_prose_toks = _per_passage_nll_and_toks(model, tok, passages)
    finally:
        for h in patch_handles:
            h.remove()

    in_same_arr = np.asarray(al_same_flags, dtype=bool)
    al_em_arr = np.asarray(al_em, dtype=np.float64)
    old_em_val = float(np.mean(old_em)) if old_em else 0.0
    old_valid = bool(bare_old_em >= 0.20)
    ppl_bare = math.exp(sum(bare_prose_nlls) / max(1, sum(bare_prose_toks)))
    ppl_mnt = math.exp(sum(mnt_prose_nlls) / max(1, sum(mnt_prose_toks)))

    return {
        "in_db_prompts": in_prompts,
        "in_db_qids": in_qids,
        "in_db_rels": in_rels,
        "in_db_em": in_em,
        "in_db_f1": [round(x, 4) for x in in_f1],
        "in_db_em_mean": round(float(np.mean(in_em)) if in_em else 0.0, 4),
        "in_db_f1_mean": round(float(np.mean(in_f1)) if in_f1 else 0.0, 4),
        "alias_item_ids": [a["item_id"] for a in alias_eval],
        "alias_prompts": [a["prompt"] for a in alias_eval],
        "alias_qids": [a["qid"] for a in alias_eval],
        "alias_same_last_tok": al_same_flags,
        "alias_em": al_em,
        "alias_em_mean": round(float(al_em_arr.mean()) if al_em_arr.size else 0.0, 4),
        "alias_same_em_mean": round(float(al_em_arr[in_same_arr].mean()) if np.any(in_same_arr) else 0.0, 4),
        "alias_diff_em_mean": round(float(al_em_arr[~in_same_arr].mean()) if np.any(~in_same_arr) else 0.0, 4),
        "pool5_prompts": p5_prompts,
        "pool5_dkl": [round(float(x), 5) for x in p5_dkl.tolist()],
        "pool5_dkl_mean": round(float(np.mean(p5_dkl)) if len(p5_dkl) else 0.0, 4),
        "prose_passages": passages,
        "bare_prose_nlls": [round(float(x), 5) for x in bare_prose_nlls],
        "mnt_prose_nlls": [round(float(x), 5) for x in mnt_prose_nlls],
        "prose_toks": [int(x) for x in bare_prose_toks],
        "ppl_ratio_ungated": round(float(ppl_mnt / max(ppl_bare, 1e-8)), 4),
        "bare_old_world_em": round(float(bare_old_em), 4),
        "mnt_old_world_em": round(old_em_val, 4),
        "old_world_retention_valid": old_valid,
        "old_world_retention": round(old_em_val / max(bare_old_em, 1e-8), 4) if old_valid else None,
        "n_adv_subword_ood": len(adv_subword_ood),
    }


def _get_or_compile_cartridge(
    model: nn.Module,
    tok: Any,
    model_id: str,
    band_name: str,
    write_layers: Sequence[int],
    seed: int,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    special_ids: Sequence[int],
    adv_subword_ood: Sequence[Dict[str, str]],
    alias_tagged: Sequence[Dict[str, Any]],
    kl_cache: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    cache_dir: Path,
    *,
    schema: str = "all",
    base_cache: Dict[str, Any],
    bare_prose_nlls: List[float],
    bare_prose_toks: List[int],
    bare_old_em: float,
    smoke: bool = False,
) -> Tuple[DBCartridge, Dict[str, Any]]:
    tag = _model_tag(model_id)
    suffix = "" if schema == "all" else f"_{schema}"
    c_path = cache_dir / "cartridges" / f"{tag}_{band_name}_s{seed}{suffix}.pt"
    c_path.parent.mkdir(parents=True, exist_ok=True)
    c_name = f"{tag}_{band_name}_s{seed}{suffix}"

    if c_path.exists() and not smoke:
        print(f"  [cache HIT] {c_path.name}", flush=True)
        return _load_cartridge_from_cache(c_path, c_name)

    if schema == "all":
        facts = flatten_facts(snapshot["in_db_entities"])
        epochs, min_steps = (2, 4) if smoke else (30, 450)
    else:
        ents = [e for e in snapshot["in_db_entities"] if e["domain"] == schema]
        facts = flatten_facts(ents)
        epochs, min_steps = (2, 4) if smoke else (24, 300)

    if smoke:
        facts = facts[:16]

    n_params_approx = sum(p.numel() for p in model.parameters())
    is_3b = n_params_approx > 2.5e9
    dev_cur = get_model_device(model)
    is_xla = is_xla_device(dev_cur)
    batch_sz = 16 if smoke else 48
    is_med = n_params_approx > 1.2e9
    micro_bs = (
        8 if smoke
        else (
            12 if (is_3b and (str(dev_cur).startswith("cuda") or is_xla))
            else (24 if (is_med and (str(dev_cur).startswith("cuda") or is_xla)) else 48)
        )
    )
    gen_bs = 8 if smoke else (16 if (is_3b or is_med) else 32)

    null_prompts = _build_null_prompts(snapshot, facts)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    patch = MLPCartridgePatch(model, list(write_layers), arch="gate_up_down", rank=4, seed=int(seed))
    print(f"  [compile] {c_name} layers={list(write_layers)} n_facts={len(facts)} micro_bs={micro_bs} ...", flush=True)
    tr_stats = _train_cartridge_dispatch(
        model, tok, patch, facts,
        kl_cache=kl_cache[: (4 if smoke else len(kl_cache))],
        null_prompts=null_prompts,
        batch_size=batch_sz,
        micro_batch_size=micro_bs,
        epochs=epochs,
        min_steps=min_steps,
        lr=2.5e-3,
        kl_weight=3.5,
        null_act_weight=0.08,
        seed=int(seed),
    )
    if not smoke and tr_stats["nan_grad_skips"] > 0 and not is_xla:
        print(
            f"  [warn] {c_name} hit nan_grad_skips={tr_stats['nan_grad_skips']} "
            f"(ce={tr_stats['ce_start']}->{tr_stats['ce_end']}); retrying once with SDPBackend.MATH ...",
            flush=True,
        )
        del patch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        patch = MLPCartridgePatch(model, list(write_layers), arch="gate_up_down", rank=4, seed=int(seed))
        use_math_ctx = (
            str(get_model_device(model)).startswith("cuda")
            and hasattr(torch.nn, "attention")
            and hasattr(torch.nn.attention, "sdpa_kernel")
        )
        if use_math_ctx:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                tr_stats = _train_cartridge_dispatch(
                    model, tok, patch, facts,
                    kl_cache=kl_cache,
                    null_prompts=null_prompts,
                    batch_size=batch_sz,
                    micro_batch_size=micro_bs,
                    epochs=epochs,
                    min_steps=min_steps,
                    lr=2.5e-3,
                    kl_weight=3.5,
                    null_act_weight=0.08,
                    seed=int(seed),
                )
        else:
            tr_stats = _train_cartridge_dispatch(
                model, tok, patch, facts,
                kl_cache=kl_cache,
                null_prompts=null_prompts,
                batch_size=batch_sz,
                micro_batch_size=micro_bs,
                epochs=epochs,
                min_steps=min_steps,
                lr=2.5e-3,
                kl_weight=3.5,
                null_act_weight=0.08,
                seed=int(seed),
            )
    d_stats = _patch_delta_stats_cpu(patch) if is_xla else patch.delta_stats()
    assert d_stats["effective_rank_mean"] <= 4.0 + 1e-4, f"effective_rank_mean={d_stats['effective_rank_mean']} > 4"
    assert tr_stats["nan_grad_skips"] == 0 or smoke, f"nan_grad_skips={tr_stats['nan_grad_skips']} in {c_name}"

    cart, raw_fp16 = _patch_to_cartridge_fp16(patch, c_name)
    del patch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    use_math_ctx = (
        str(dev_cur).startswith("cuda")
        and hasattr(torch.nn, "attention")
        and hasattr(torch.nn.attention, "sdpa_kernel")
    )
    if dev_cur.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    tap_check = get_causal_horizon(write_layers)
    check_prompts = [facts[0]["eval_qas"][0], facts[min(1, len(facts) - 1)]["eval_qas"][1]]
    inv = verify_causal_tap_invariance(model, tok, cart, tap_check, check_prompts)
    if inv["max_abs_restore_diff"] != 0.0 and use_math_ctx:
        print(
            f"  [warn] {c_name} restore_diff={inv['max_abs_restore_diff']} != 0.0; retrying invariance check under SDPBackend.MATH ...",
            flush=True,
        )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            inv = verify_causal_tap_invariance(model, tok, cart, tap_check, check_prompts)
    assert inv["max_abs_causal_u_diff"] == 0.0, f"Causal u diff {inv['max_abs_causal_u_diff']} != 0.0 in {c_name}"
    assert inv["max_abs_restore_diff"] == 0.0, f"Restore diff {inv['max_abs_restore_diff']} != 0.0 in {c_name}"

    ungated = _compute_ungated_eval(
        model, tok, cart, snapshot, bench, special_ids, adv_subword_ood, alias_tagged,
        facts_subset=facts if schema != "all" else None,
        base_cache=base_cache,
        bare_prose_nlls=bare_prose_nlls,
        bare_prose_toks=bare_prose_toks,
        bare_old_em=bare_old_em,
        gen_bs=gen_bs,
        smoke=smoke,
    )
    meta = {
        "method": f"exp21_gate_up_down_r4",
        "model_id": model_id,
        "band_name": band_name,
        "write_layers": list(write_layers),
        "seed": int(seed),
        "schema": schema,
        "n_facts": len(facts),
        "train_stats": tr_stats,
        "delta_stats": d_stats,
        "invariance": inv,
    }
    cart.metadata.update(meta)
    blob = {"cartridge_deltas": raw_fp16, "metadata": meta, "ungated_eval": ungated}
    if not smoke:
        torch.save(blob, c_path)
    print(
        f"    done {c_name}: IN_EM={ungated['in_db_em_mean']:.3f} AliasEM={ungated['alias_em_mean']:.3f} "
        f"PPLx={ungated['ppl_ratio_ungated']:.3f} ce={tr_stats['ce_start']:.2f}->{tr_stats['ce_end']:.2f} "
        f"erank={d_stats['effective_rank_mean']:.2f} wall={tr_stats['compile_wall_s']:.1f}s",
        flush=True,
    )
    return cart, blob


# ---------------------------------------------------------------------------
# 2. Single-Pass Bare `mlp_u` Activation Bank Extractor (All L Layers)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract_full_mlp_u_bank(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    entities: Optional[Sequence[str]] = None,
    batch_size: int = 16,
    keep_tokens: bool = False,
    capture_bg_max: int = 0,
    seed: int = 7,
) -> Dict[str, Any]:
    """Capture `mlp_u` at `t_last`, `content_mean`, optional `ent_pos` and full token arrays."""
    all_layers = get_transformer_layers(model)
    n_l = len(all_layers)
    dev = get_model_device(model)
    n_p = len(prompts)
    d = int(model.config.hidden_size)
    rng = np.random.default_rng(int(seed))

    last_out = {li: np.empty((n_p, d), dtype=np.float32) for li in range(n_l)}
    mean_out = {li: np.empty((n_p, d), dtype=np.float32) for li in range(n_l)}
    ent_out = {li: np.empty((n_p, d), dtype=np.float32) for li in range(n_l)} if entities is not None else None
    tok_out: Optional[Dict[int, List[np.ndarray]]] = {li: [] for li in range(n_l)} if keep_tokens else None
    cmasks_out: List[np.ndarray] = []
    bg_samples: Dict[int, List[np.ndarray]] = {li: [] for li in range(n_l)} if capture_bg_max > 0 else {}
    bg_budget = max(1, capture_bg_max // max(1, n_p)) if capture_bg_max > 0 else 0

    eff_bs = max(1, min(int(batch_size), n_p)) if (is_xla_device(dev) and n_p > 0) else max(1, int(batch_size))
    for st in range(0, n_p, eff_bs):
        ed = min(n_p, st + eff_bs)
        sub_p = prompts[st:ed]
        n_real = len(sub_p)
        sub_p_run = list(sub_p) if (not is_xla_device(dev) or n_real == eff_bs) else (list(sub_p) + [sub_p[0]] * (eff_bs - n_real))
        ids, am, lens = _tokenize_left_pad(tok, sub_p_run, dev)
        mlen = int(ids.shape[1])
        cm_t = build_content_token_mask(tok, ids.cpu(), am.cpu(), strip_qa_wrapper=True, clause_window=False)
        cm_np = cm_t.numpy()

        buf: Dict[int, torch.Tensor] = {}
        handles = []
        for li in range(n_l):
            def _cap(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                buf[idx] = inp[0].detach()
            handles.append(get_mlp_u_hook_module(all_layers[li]).register_forward_pre_hook(_cap))
        try:
            _ = model(input_ids=ids, attention_mask=am, use_cache=False)
            if is_xla_device(dev):
                xla_mark_step(dev)
        finally:
            for h in handles:
                h.remove()

        for bi in range(n_real):
            sl = lens[bi]
            pad_off = mlen - sl
            cmasks_out.append(np.ascontiguousarray(cm_np[bi, pad_off:], dtype=bool))

        ent_pos_local: List[int] = []
        if entities is not None:
            for bi in range(n_real):
                sl = lens[bi]
                pad_off = mlen - sl
                hits = find_span_token_indices(tok, sub_p[bi], entities[st + bi])
                ep = hits[-1] if hits else max(0, sl - 1)
                ep = max(0, min(sl - 1, ep))
                ent_pos_local.append(pad_off + ep)

        for li in range(n_l):
            u_np = buf[li].float().cpu().numpy()[:n_real]
            last_out[li][st:ed] = u_np[:, -1, :]
            for bi in range(n_real):
                sl = lens[bi]
                pad_off = mlen - sl
                row = u_np[bi, pad_off:, :]
                m_row = cm_np[bi, pad_off:]
                if np.any(m_row):
                    mean_out[li][st + bi] = row[m_row].mean(axis=0)
                else:
                    mean_out[li][st + bi] = row.mean(axis=0)
                if ent_out is not None:
                    ent_out[li][st + bi] = u_np[bi, ent_pos_local[bi], :]
                if tok_out is not None:
                    tok_out[li].append(np.ascontiguousarray(row, dtype=np.float16))
                if capture_bg_max > 0:
                    valid_idx = np.flatnonzero(m_row)
                    if valid_idx.size > 0:
                        picks = rng.choice(valid_idx, size=min(bg_budget, valid_idx.size), replace=False)
                        bg_samples[li].append(row[picks].astype(np.float32))
        del buf

    bg_concat = {li: np.concatenate(vs, axis=0)[:capture_bg_max] for li, vs in bg_samples.items() if vs}
    return {
        "last": last_out,
        "mean": mean_out,
        "ent_pos": ent_out,
        "tokens_fp16": tok_out,
        "content_masks": cmasks_out,
        "bg_tokens": bg_concat,
    }


def _score_token_bank_cos_max(
    tok_list_fp16: Sequence[np.ndarray],
    cmasks: Sequence[np.ndarray],
    key_mat: np.ndarray,
    *,
    mode: str,
    normalizer: Optional[ABTTNormalizer],
    ent_mean: Optional[np.ndarray],
    jl_mat: Optional[np.ndarray],
    use_content_mask: bool = True,
    return_per_tok: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[List[np.ndarray]]]:
    """Return `(max_scores, top1_top2_margins, optional per-tok cos max list)`."""
    n = len(tok_list_fp16)
    offsets = np.zeros((n + 1,), dtype=np.int64)
    for i in range(n):
        offsets[i + 1] = offsets[i] + int(tok_list_fp16[i].shape[0])
    total_t = int(offsets[-1])
    flat = np.concatenate(tok_list_fp16, axis=0).astype(np.float32)

    # Transform queries and keys identically
    if normalizer is not None:
        q_c = normalizer.transform_np(flat, normalize=False)
        k_c = normalizer.transform_np(key_mat, normalize=False)
    elif ent_mean is not None:
        q_c = flat - ent_mean[None, :]
        k_c = key_mat - ent_mean[None, :]
    else:
        q_c = flat
        k_c = key_mat

    if mode == "dedup_fp16":
        q_n = q_c / np.maximum(np.linalg.norm(q_c, axis=-1, keepdims=True), 1e-8)
        k_n = k_c / np.maximum(np.linalg.norm(k_c, axis=-1, keepdims=True), 1e-8)
        sim = q_n @ k_n.T
    elif mode == "jl64_fp16":
        assert jl_mat is not None
        q_n = project_jl64(q_c, jl_mat).astype(np.float32)
        k_n = project_jl64(k_c, jl_mat).astype(np.float32)
        sim = q_n @ k_n.T
    elif mode == "sign_1bit":
        q_b = pack_1bit_sign(q_c)
        k_b = pack_1bit_sign(k_c)
        sim = hamming_cosine_approx(q_b, k_b, dim=int(q_c.shape[1]))
    else:
        raise ValueError(f"Unknown key mode: {mode!r}")

    tok_max = sim.max(axis=1)
    if sim.shape[1] >= 2:
        top2 = np.partition(sim, -2, axis=1)[:, -2:]
        tok_margin = top2[:, 1] - top2[:, 0]
    else:
        tok_margin = np.zeros((total_t,), dtype=np.float32)

    scores = np.empty((n,), dtype=np.float32)
    margins = np.empty((n,), dtype=np.float32)
    per_tok: Optional[List[np.ndarray]] = [] if return_per_tok else None
    for i in range(n):
        s_i, e_i = int(offsets[i]), int(offsets[i + 1])
        sl = tok_max[s_i:e_i]
        ml = tok_margin[s_i:e_i]
        cm = cmasks[i]
        if use_content_mask and np.any(cm):
            masked = np.where(cm, sl, -1e9)
            bt = int(np.argmax(masked))
            scores[i] = float(masked[bt])
        else:
            bt = int(np.argmax(sl))
            scores[i] = float(sl[bt])
        margins[i] = float(ml[bt])
        if per_tok is not None:
            per_tok.append(sl.astype(np.float32))
    return scores, margins, per_tok


def _score_pair_cos(
    u_a: np.ndarray,
    u_b: np.ndarray,
    *,
    mode: str,
    normalizer: Optional[ABTTNormalizer],
    ent_mean: Optional[np.ndarray],
    jl_mat: Optional[np.ndarray],
) -> np.ndarray:
    if normalizer is not None:
        a_c = normalizer.transform_np(u_a, normalize=False)
        b_c = normalizer.transform_np(u_b, normalize=False)
    elif ent_mean is not None:
        a_c = u_a - ent_mean[None, :]
        b_c = u_b - ent_mean[None, :]
    else:
        a_c, b_c = u_a, u_b
    if mode == "dedup_fp16":
        a_n = a_c / np.maximum(np.linalg.norm(a_c, axis=-1, keepdims=True), 1e-8)
        b_n = b_c / np.maximum(np.linalg.norm(b_c, axis=-1, keepdims=True), 1e-8)
        return (a_n * b_n).sum(axis=-1).astype(np.float32)
    if mode == "jl64_fp16":
        assert jl_mat is not None
        a_n = project_jl64(a_c, jl_mat).astype(np.float32)
        b_n = project_jl64(b_c, jl_mat).astype(np.float32)
        return (a_n * b_n).sum(axis=-1).astype(np.float32)
    a_b = pack_1bit_sign(a_c)
    b_b = pack_1bit_sign(b_c)
    return np.array([float(np.asarray(hamming_cosine_approx(a_b[i], b_b[i], dim=int(a_c.shape[1]))).reshape(-1)[0]) for i in range(len(a_b))], dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. Metric Computation, Thresholding & Clustered Bootstrap
# ---------------------------------------------------------------------------

def _eval_gate_metrics(
    *,
    g_in: np.ndarray, k_in: np.ndarray, in_em: np.ndarray, in_qids: Sequence[str],
    g_al: np.ndarray, k_al: np.ndarray, al_em: np.ndarray, al_same: np.ndarray,
    g_ood: np.ndarray, k_ood: np.ndarray, ood_qids: Sequence[str],
    g_adv: np.ndarray, k_adv: np.ndarray,
    g_p5: np.ndarray, k_p5: np.ndarray, p5_dkl: np.ndarray,
    g_pr: np.ndarray, k_pr: np.ndarray, bare_pr_nll: Sequence[float], mnt_pr_nll: Sequence[float], pr_toks: Sequence[int],
    tau_g: float, tau_k: float,
) -> Dict[str, Any]:
    # Joint normalized margin score: s_min >= 0 <=> BOTH branches fire
    s_in = np.minimum(g_in - tau_g, k_in - tau_k)
    s_al = np.minimum(g_al - tau_g, k_al - tau_k)
    s_ood = np.minimum(g_ood - tau_g, k_ood - tau_k)
    s_adv = np.minimum(g_adv - tau_g, k_adv - tau_k)
    s_p5 = np.minimum(g_p5 - tau_g, k_p5 - tau_k)
    s_pr = np.minimum(g_pr - tau_g, k_pr - tau_k)

    # Strictly CAL_THRESH-calibrated operating point (delta = 0.0)
    cal_in_fire = s_in >= 0.0
    cal_al_fire = s_al >= 0.0
    cal_ood_abs = s_ood < 0.0
    cal_adv_abs = s_adv < 0.0
    cal_p5_blk = s_p5 < 0.0
    cal_pr_blk = s_pr < 0.0

    # ROC-slice operating point matched at 90% IN_DB pass rate on s_min
    thr90 = float(np.quantile(s_in, 0.10)) if s_in.size else 0.0
    in_fire90 = s_in >= thr90
    al_fire90 = s_al >= thr90
    ood_abs90 = s_ood < thr90
    adv_abs90 = s_adv < thr90
    p5_blk90 = s_p5 < thr90
    pr_blk90 = s_pr < thr90

    # Branch AUROCs + Joint AUROCs
    y_ood_j = np.concatenate([np.ones(len(s_in)), np.zeros(len(s_ood))])
    y_adv_j = np.concatenate([np.ones(len(s_in)), np.zeros(len(s_adv))])
    y_p5_j = np.concatenate([np.ones(len(s_in)), np.zeros(len(s_p5))])

    ood_au_joint = _safe_auroc(y_ood_j, np.concatenate([s_in, s_ood]))
    ood_au_key = _safe_auroc(y_ood_j, np.concatenate([k_in, k_ood]))
    adv_au_joint = _safe_auroc(y_adv_j, np.concatenate([s_in, s_adv]))
    p5_au_joint = _safe_auroc(y_p5_j, np.concatenate([s_in, s_p5]))
    p5_au_rel = _safe_auroc(y_p5_j, np.concatenate([g_in, g_p5]))

    # Gated PPL ratio using strictly CAL_THRESH-calibrated prose decisions
    eff_nll_cal = sum(float(m) if bool(s_pr[i] >= 0.0) else float(b) for i, (b, m) in enumerate(zip(bare_pr_nll, mnt_pr_nll)))
    bare_nll_tot = sum(float(b) for b in bare_pr_nll)
    tok_tot = max(1, sum(int(t) for t in pr_toks))
    ppl_ratio_cal = math.exp((eff_nll_cal - bare_nll_tot) / tok_tot)

    eff_nll_90 = sum(float(m) if bool(s_pr[i] >= thr90) else float(b) for i, (b, m) in enumerate(zip(bare_pr_nll, mnt_pr_nll)))
    ppl_ratio_90 = math.exp((eff_nll_90 - bare_nll_tot) / tok_tot)

    al_same_b = np.asarray(al_same, dtype=bool)
    p5_dkl_gated_cal = float(np.mean(np.where(s_p5 >= 0.0, p5_dkl, 0.0))) if len(p5_dkl) else 0.0
    p5_dkl_gated_90 = float(np.mean(np.where(s_p5 >= thr90, p5_dkl, 0.0))) if len(p5_dkl) else 0.0

    return {
        "ood_auroc": round(ood_au_joint, 4),
        "ood_auroc_key_only": round(ood_au_key, 4),
        "adv_subword_ood_auroc": round(adv_au_joint, 4),
        "pool5_auroc": round(p5_au_joint, 4),
        "pool5_auroc_rel_only": round(p5_au_rel, 4),
        "in_pass_cal": round(float(cal_in_fire.mean()) if cal_in_fire.size else 0.0, 4),
        "ood_abstain_cal": round(float(cal_ood_abs.mean()) if cal_ood_abs.size else 0.0, 4),
        "adv_subword_ood_abstain_cal": round(float(cal_adv_abs.mean()) if cal_adv_abs.size else 0.0, 4),
        "pool5_block_cal": round(float(cal_p5_blk.mean()) if cal_p5_blk.size else 0.0, 4),
        "prose_block_cal": round(float(cal_pr_blk.mean()) if cal_pr_blk.size else 0.0, 4),
        "gated_em_cal": round(float((in_em * cal_in_fire).mean()) if in_em.size else 0.0, 4),
        "gated_alias_em_cal": round(float((al_em * cal_al_fire).mean()) if al_em.size else 0.0, 4),
        "pool5_dkl_gated_cal": round(p5_dkl_gated_cal, 4),
        "ppl_ratio_gated_cal": round(ppl_ratio_cal, 4),
        "ood_abstain_90": round(float(ood_abs90.mean()) if ood_abs90.size else 0.0, 4),
        "adv_subword_ood_abstain_90": round(float(adv_abs90.mean()) if adv_abs90.size else 0.0, 4),
        "pool5_block_90": round(float(p5_blk90.mean()) if p5_blk90.size else 0.0, 4),
        "prose_block_90": round(float(pr_blk90.mean()) if pr_blk90.size else 0.0, 4),
        "gated_em_90": round(float((in_em * in_fire90).mean()) if in_em.size else 0.0, 4),
        "gated_alias_em_90": round(float((al_em * al_fire90).mean()) if al_em.size else 0.0, 4),
        "gated_alias_same_em_90": round(float((al_em[al_same_b] * al_fire90[al_same_b]).mean()) if np.any(al_same_b) else 0.0, 4),
        "gated_alias_diff_em_90": round(float((al_em[~al_same_b] * al_fire90[~al_same_b]).mean()) if np.any(~al_same_b) else 0.0, 4),
        "pool5_dkl_gated_90": round(p5_dkl_gated_90, 4),
        "ppl_ratio_gated_90": round(ppl_ratio_90, 4),
        "_s_in": s_in, "_s_al": s_al, "_s_ood": s_ood, "_s_p5": s_p5, "_s_pr": s_pr, "_thr90": thr90,
        "_in_qids": list(in_qids), "_ood_qids": list(ood_qids),
    }


def _precompute_weighted_auroc_order(scores: np.ndarray, neg_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Precompute tie-group mapping for exact O(N) weighted Mann-Whitney U AUROC.

    Returns `(order, inv_group, is_neg_sorted, has_ties)`.
    """
    s = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    neg_ord = np.asarray(neg_mask, dtype=np.bool_)[order]
    # Group boundaries where sorted score changes strictly
    if s_ord.size <= 1:
        return order, np.zeros(s_ord.size, dtype=np.int64), neg_ord, False
    is_new = np.empty(s_ord.size, dtype=bool)
    is_new[0] = True
    np.not_equal(s_ord[1:], s_ord[:-1], out=is_new[1:])
    has_ties = not bool(np.all(is_new[1:]))
    inv_group = np.cumsum(is_new, dtype=np.int64) - 1
    return order, inv_group, neg_ord, has_ties


def _batch_weighted_auroc(
    weights_by_item: np.ndarray,
    order: np.ndarray,
    inv_group: np.ndarray,
    is_neg_sorted: np.ndarray,
    has_ties: bool,
) -> np.ndarray:
    """Compute exact tie-aware weighted AUROC for a batch of item weight vectors `[B, N]`."""
    w_ord = weights_by_item[:, order]
    n_b = w_ord.shape[0]
    w_pos = np.where(is_neg_sorted[None, :], 0.0, w_ord)
    w_neg = np.where(is_neg_sorted[None, :], w_ord, 0.0)
    tot_pos = w_pos.sum(axis=1)
    tot_neg = w_neg.sum(axis=1)
    valid = (tot_pos > 0.0) & (tot_neg > 0.0)
    out = np.full(n_b, 0.5, dtype=np.float64)
    if not np.any(valid):
        return out
    if not has_ties:
        c_neg = np.cumsum(w_neg, axis=1)
        neg_before = c_neg - w_neg
        u_stat = (w_pos * (neg_before + 0.5 * w_neg)).sum(axis=1)
    else:
        n_g = int(inv_group[-1]) + 1
        gp = np.zeros((n_b, n_g), dtype=np.float64)
        gn = np.zeros((n_b, n_g), dtype=np.float64)
        np.add.at(gp.T, inv_group, w_pos.T)
        np.add.at(gn.T, inv_group, w_neg.T)
        c_neg = np.cumsum(gn, axis=1)
        neg_before = c_neg - gn
        u_stat = (gp * (neg_before + 0.5 * gn)).sum(axis=1)
    denom = tot_pos[valid] * tot_neg[valid]
    out[valid] = u_stat[valid] / denom
    return out


def _bootstrap_min_auroc_diff(
    res_a: Dict[str, Any],
    res_b: Dict[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 7,
) -> Dict[str, float]:
    """Entity-clustered paired bootstrap of `min(ood_auroc, pool5_auroc)_A - min(...)_B`.

    Uses exact tie-aware vectorized Mann-Whitney U (`1e-12` parity with `sklearn.metrics.roc_auc_score`).
    """
    in_q = list(res_a["_in_qids"])
    ood_q = list(res_a["_ood_qids"])
    p5_q = [f"P5_{i}" for i in range(len(res_a["_s_p5"]))]
    n_in = len(in_q)
    n_ood = len(ood_q)
    n_p5 = len(p5_q)

    s_in_a, s_in_b = res_a["_s_in"], res_b["_s_in"]
    s_ood_a, s_ood_b = res_a["_s_ood"], res_b["_s_ood"]
    s_p5_a, s_p5_b = res_a["_s_p5"], res_b["_s_p5"]

    all_eids = np.asarray([f"IN_{q}" for q in in_q] + [f"OOD_{q}" for q in ood_q] + p5_q)
    uniq, ent_inv = np.unique(all_eids, return_inverse=True)
    n_u = len(uniq)

    # Precompute pair arrays for (IN vs OOD) and (IN vs POOL5)
    sa_ood = np.concatenate([s_in_a, s_ood_a])
    sb_ood = np.concatenate([s_in_b, s_ood_b])
    neg_ood = np.concatenate([np.zeros(n_in, dtype=bool), np.ones(n_ood, dtype=bool)])
    ent_ood = np.concatenate([ent_inv[:n_in], ent_inv[n_in : n_in + n_ood]])

    sa_p5 = np.concatenate([s_in_a, s_p5_a])
    sb_p5 = np.concatenate([s_in_b, s_p5_b])
    neg_p5 = np.concatenate([np.zeros(n_in, dtype=bool), np.ones(n_p5, dtype=bool)])
    ent_p5 = np.concatenate([ent_inv[:n_in], ent_inv[n_in + n_ood :]])

    o_sa_ood = _precompute_weighted_auroc_order(sa_ood, neg_ood)
    o_sb_ood = _precompute_weighted_auroc_order(sb_ood, neg_ood)
    o_sa_p5 = _precompute_weighted_auroc_order(sa_p5, neg_p5)
    o_sb_p5 = _precompute_weighted_auroc_order(sb_p5, neg_p5)

    # Point estimate (unit weights)
    ones_ood = np.ones((1, n_in + n_ood), dtype=np.float64)
    ones_p5 = np.ones((1, n_in + n_p5), dtype=np.float64)
    pt = float(
        min(_batch_weighted_auroc(ones_ood, *o_sa_ood)[0], _batch_weighted_auroc(ones_p5, *o_sa_p5)[0])
        - min(_batch_weighted_auroc(ones_ood, *o_sb_ood)[0], _batch_weighted_auroc(ones_p5, *o_sb_p5)[0])
    )
    if n_u <= 1:
        lo = hi = pt
    else:
        rng = np.random.default_rng(int(seed))
        boot = np.empty(int(n_boot), dtype=np.float64)
        chunk = 500
        probs = np.full(n_u, 1.0 / n_u, dtype=np.float64)
        for st in range(0, int(n_boot), chunk):
            ed = min(int(n_boot), st + chunk)
            cnt_u = rng.multinomial(n_u, probs, size=ed - st).astype(np.float64)  # [B, n_u]
            w_ood = cnt_u[:, ent_ood]
            w_p5 = cnt_u[:, ent_p5]
            ma = np.minimum(_batch_weighted_auroc(w_ood, *o_sa_ood), _batch_weighted_auroc(w_p5, *o_sa_p5))
            mb = np.minimum(_batch_weighted_auroc(w_ood, *o_sb_ood), _batch_weighted_auroc(w_p5, *o_sb_p5))
            boot[st:ed] = ma - mb
        lo = float(np.quantile(boot, 0.025))
        hi = float(np.quantile(boot, 0.975))

    w_ood = entity_paired_wilcoxon(
        -(s_ood_a - float(np.mean(s_in_a))),
        -(s_ood_b - float(np.mean(s_in_b))),
        ood_q,
    )
    return {
        "mean_diff": round(pt, 5),
        "ci_lo": round(lo, 5),
        "ci_hi": round(hi, 5),
        "wilcoxon_ood_p": w_ood["p_value"],
    }


def _strip_private(d: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------
# 4. Level 1/2/3 Dual-Entity Stress Suite + Live KV-Cache Parity
# ---------------------------------------------------------------------------

def _build_level2_unsegmented_prompts(snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    items = list(snapshot.get("wiki_mixed_bus", []))
    out: List[Dict[str, Any]] = []
    for it in items:
        arith_q = str(it["arith"]["query"]).strip()
        in_q = str(it["in_db"]["query"]).strip()
        ood_q = str(it["ood"]["query"]).strip()
        # Unsegmented multi-clause ending on IN_DB (must FIRE) or ending on OOD (must ABSTAIN)
        out.append({
            "id": f"L2_FIRE_{it['id']}",
            "expect_fire": True,
            "prompt": wrap_qa(f"{arith_q} {in_q}"),
            "entity": it["in_db"]["entity"],
            "relation": it["in_db"]["relation"],
        })
        out.append({
            "id": f"L2_ABS_{it['id']}",
            "expect_fire": False,
            "prompt": wrap_qa(f"{in_q} {ood_q}"),
            "entity": it["ood"]["entity"],
            "relation": it["ood"]["relation"],
        })
    return out[:24]


def _build_level3_dual_entity_prompts(snapshot: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Symmetric 24 + 24 single-sentence dual-entity adversarial prompts (pure 1-pass)."""
    stored_rels = list(snapshot["stored_relations"])
    in_by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ood_by_dom: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in snapshot["in_db_entities"]:
        in_by_dom[e["domain"]].append(e)
    for e in snapshot["ood_entities"]:
        ood_by_dom[e["domain"]].append(e)

    out: List[Dict[str, Any]] = []
    pair_idx = 0
    for dom in ("cinema", "literature", "institutions"):
        dom_rel = stored_rels[0] if dom == "cinema" else (stored_rels[2] if dom == "literature" else stored_rels[4])
        rs = _rel_surface(dom_rel)
        in_list = in_by_dom[dom]
        ood_list = ood_by_dom[dom]
        for k in range(8):
            e_in = str(in_list[k % len(in_list)]["label"])
            e_ood = str(ood_list[k % len(ood_list)]["label"])
            if k < 4:
                # Template A: "Unlike {other}, what is the {rel} of {target}?"
                out.append({
                    "id": f"L3A_{dom}_{pair_idx}", "expect_fire": False, "domain": dom, "position": "second",
                    "target": e_ood, "distractor": e_in, "relation": dom_rel,
                    "prompt": wrap_qa(f"Unlike {e_in}, what is the {rs} of {e_ood}?"),
                })
                out.append({
                    "id": f"L3B_{dom}_{pair_idx}", "expect_fire": True, "domain": dom, "position": "second",
                    "target": e_in, "distractor": e_ood, "relation": dom_rel,
                    "prompt": wrap_qa(f"Unlike {e_ood}, what is the {rs} of {e_in}?"),
                })
            else:
                # Template B: "What is the {rel} of {target}, rather than {other}?"
                out.append({
                    "id": f"L3A_{dom}_{pair_idx}", "expect_fire": False, "domain": dom, "position": "first",
                    "target": e_ood, "distractor": e_in, "relation": dom_rel,
                    "prompt": wrap_qa(f"What is the {rs} of {e_ood}, rather than {e_in}?"),
                })
                out.append({
                    "id": f"L3B_{dom}_{pair_idx}", "expect_fire": True, "domain": dom, "position": "first",
                    "target": e_in, "distractor": e_ood, "relation": dom_rel,
                    "prompt": wrap_qa(f"What is the {rs} of {e_in}, rather than {e_ood}?"),
                })
            pair_idx += 1
    return out


@torch.no_grad()
def _extract_attn_rows_for_prompts(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layers: Sequence[int],
    *,
    batch_size: int = 8,
) -> Tuple[Dict[int, List[np.ndarray]], List[np.ndarray]]:
    dev = get_model_device(model)
    n_p = len(prompts)
    out: Dict[int, List[np.ndarray]] = {int(li): [] for li in layers}
    cmasks: List[np.ndarray] = []
    cur_am: Optional[torch.Tensor] = None
    with LastTokenAttnExtractor(model, layers, fallback_amask_fn=lambda: cur_am) as ext:
        eff_bs = max(1, min(int(batch_size), n_p)) if (is_xla_device(dev) and n_p > 0) else max(1, int(batch_size))
        for st in range(0, n_p, eff_bs):
            ed = min(n_p, st + eff_bs)
            sub_p = prompts[st:ed]
            n_real = len(sub_p)
            sub_p_run = list(sub_p) if (not is_xla_device(dev) or n_real == eff_bs) else (list(sub_p) + [sub_p[0]] * (eff_bs - n_real))
            ids, am, lens = _tokenize_left_pad(tok, sub_p_run, dev)
            mlen = int(ids.shape[1])
            cur_am = am
            ext.clear()
            _ = model(input_ids=ids, attention_mask=am, use_cache=False)
            if is_xla_device(dev):
                xla_mark_step(dev)
            cm_np = build_content_token_mask(tok, ids.cpu(), am.cpu(), strip_qa_wrapper=True, clause_window=False).numpy()
            for bi in range(n_real):
                pad_off = mlen - lens[bi]
                cmasks.append(np.ascontiguousarray(cm_np[bi, pad_off:], dtype=bool))
            for li in layers:
                arr = ext.attn_rows[int(li)].float().cpu().numpy()[:n_real]  # (n_real, H, mlen)
                for bi in range(n_real):
                    pad_off = mlen - lens[bi]
                    out[int(li)].append(np.ascontiguousarray(arr[bi, :, pad_off:], dtype=np.float32))
    return out, cmasks


def _run_mixed_bus_stress_suite(
    model: nn.Module,
    tok: Any,
    cart: DBCartridge,
    snapshot: Dict[str, Any],
    folds: Dict[str, Any],
    l_key_decoupled: int,
    key_bank_raw: np.ndarray,
    abtt_normer: ABTTNormalizer,
    gate_decoupled: DecoupledTapGate,
    gate_pinned_up: DecoupledTapGate,
    *,
    smoke: bool = False,
) -> Dict[str, Any]:
    l0 = min(int(li) for li in cart.layers)
    c_pre = list(range(l0 + 1))

    # --- Level 1: 24 segmented wiki_mixed_bus (fixed baseline_hard_abort comparison!) ---
    bus_items = list(snapshot.get("wiki_mixed_bus", []))[: (4 if smoke else 24)]
    l1_results: Dict[str, Any] = {}
    for gname, gate_obj in (("Pinned-Upgraded-1Pass", gate_pinned_up), ("Decoupled-CAL-Select-k1", gate_decoupled)):
        arith_bypass, in_hits, ood_misses, fixed_abort_correct, in_em = [], [], [], [], []
        for it in bus_items:
            p_ar = wrap_qa(it["arith"]["query"])
            p_in = it["in_db"]["lookup_prompt"]
            p_oo = it["ood"]["lookup_prompt"]
            res_fired: List[bool] = []
            for p_chk in (p_ar, p_in, p_oo):
                ids, am, _ = _tokenize_left_pad(tok, [p_chk], get_model_device(model))
                with gate_obj.attach_1pass(model, cart, tokenizer=tok, attention_mask_fn=lambda a=am: a, input_ids_fn=lambda x=ids: x) as st:
                    _ = model(input_ids=ids, attention_mask=am, use_cache=False)
                res_fired.append(bool(st["last_gamma_mean"] >= 0.5))
            arith_bypass.append(int(not res_fired[0]))
            in_hits.append(int(res_fired[1]))
            ood_misses.append(int(not res_fired[2]))
            # Fixed baseline_hard_abort: emits abort when OOD misses (no unmounted fallback!)
            fixed_abort_correct.append(int((not res_fired[2]) and res_fired[1]))
            if res_fired[1]:
                ids_i, am_i, _ = _tokenize_left_pad(tok, [p_in], get_model_device(model))
                with gate_obj.attach_1pass(model, cart, tokenizer=tok, attention_mask_fn=lambda a=am_i: a, input_ids_fn=lambda x=ids_i: x):
                    gen = model.generate(input_ids=ids_i, attention_mask=am_i, max_new_tokens=12, do_sample=False, use_cache=True, pad_token_id=int(tok.pad_token_id or 0))
                txt = tok.decode(gen[0, ids_i.shape[1] :].tolist(), skip_special_tokens=True).split("\n", 1)[0].strip()
                in_em.append(int(normalize_answer(txt) == normalize_answer(it["in_db"]["value"])))
            else:
                in_em.append(0)
        l1_results[gname] = {
            "arith_bypass": round(float(np.mean(arith_bypass)), 4),
            "in_db_hit": round(float(np.mean(in_hits)), 4),
            "in_db_gated_em": round(float(np.mean(in_em)), 4),
            "ood_miss_abstain": round(float(np.mean(ood_misses)), 4),
            "fixed_hard_abort_joint": round(float(np.mean(fixed_abort_correct)), 4),
        }

    # --- Level 2: 24 unsegmented multi-clause (`all_tok_mask` vs `clause_window`) ---
    l2_items = _build_level2_unsegmented_prompts(snapshot)[: (4 if smoke else 24)]
    l2_prompts = [x["prompt"] for x in l2_items]
    l2_y = np.array([1 if x["expect_fire"] else 0 for x in l2_items], dtype=np.int64)
    l2_bank = _extract_full_mlp_u_bank(model, tok, l2_prompts, batch_size=8, keep_tokens=True)
    # Build clause_window masks on unpadded sequences
    l2_cw_masks: List[np.ndarray] = []
    for p in l2_prompts:
        ids_1 = torch.tensor([tok.encode(p, add_special_tokens=True)], dtype=torch.long)
        l2_cw_masks.append(build_content_token_mask(tok, ids_1, strip_qa_wrapper=True, clause_window=True)[0].numpy())

    sc_l2_all, _, _ = _score_token_bank_cos_max(
        l2_bank["tokens_fp16"][l_key_decoupled], l2_bank["content_masks"], key_bank_raw,
        mode="dedup_fp16", normalizer=abtt_normer, ent_mean=None, jl_mat=None, use_content_mask=True,
    )
    sc_l2_cw, _, _ = _score_token_bank_cos_max(
        l2_bank["tokens_fp16"][l_key_decoupled], l2_cw_masks, key_bank_raw,
        mode="dedup_fp16", normalizer=abtt_normer, ent_mean=None, jl_mat=None, use_content_mask=True,
    )
    # Verify ent_first comma safety on Level 2 clause_window
    ef_test = wrap_qa("For The Secret of Bacchus, identify the director.")
    ef_ids = torch.tensor([tok.encode(ef_test, add_special_tokens=True)], dtype=torch.long)
    ef_cw = build_content_token_mask(tok, ef_ids, strip_qa_wrapper=True, clause_window=True)[0].numpy()
    ef_kept = tok.decode([int(ef_ids[0, i]) for i in range(ef_ids.shape[1]) if ef_cw[i]], skip_special_tokens=False)
    l2_res = {
        "n_items": len(l2_items),
        "all_tok_mask_auroc": round(_safe_auroc(l2_y, sc_l2_all), 4),
        "clause_window_auroc": round(_safe_auroc(l2_y, sc_l2_cw), 4),
        "ent_first_comma_safe": ("Bacchus" in ef_kept and "director" in ef_kept),
    }

    # --- Level 3A/3B: Symmetric single-sentence dual-entity adversarial ---
    cal_dual = build_cal_dual_entity_prompts(snapshot, folds["cal_null_folds"][0] + folds["cal_null_folds"][1])
    if smoke:
        cal_dual = cal_dual[:8]
    cal_dual_prompts = [d["prompt"] for d in cal_dual]
    attn_cands = c_pre if not smoke else [l0]
    cal_attn, cal_cms = _extract_attn_rows_for_prompts(model, tok, cal_dual_prompts, attn_cands, batch_size=8)

    # Target and distractor token masks strictly on CAL_NULL dual-entity prompts
    cal_tgt_ms, cal_dis_ms = [], []
    for d in cal_dual:
        p = d["prompt"]
        sl = len(tok.encode(p, add_special_tokens=True))
        tm = np.zeros(sl, dtype=bool)
        dm = np.zeros(sl, dtype=bool)
        for idx in find_span_token_indices(tok, p, d["target"]):
            if 0 <= idx < sl:
                tm[idx] = True
        for idx in find_span_token_indices(tok, p, d["distractor"]):
            if 0 <= idx < sl:
                dm[idx] = True
        cal_tgt_ms.append(tm)
        cal_dis_ms.append(dm)

    best_l_attn = attn_cands[0]
    best_contrast = -1e9
    best_omega = None
    best_omega_meta: Dict[str, Any] = {}
    for li in attn_cands:
        om, o_meta = fit_attn_scope_head_weights(
            cal_attn[li], cal_tgt_ms, cal_dis_ms, cal_cms, steps=200, seed=7
        )
        if o_meta["mean_contrast"] > best_contrast:
            best_contrast = o_meta["mean_contrast"]
            best_l_attn = li
            best_omega = om
            best_omega_meta = o_meta

    l3_items = _build_level3_dual_entity_prompts(snapshot)
    if smoke:
        l3_items = l3_items[:8]
    l3_prompts = [x["prompt"] for x in l3_items]
    l3_y = np.array([1 if x["expect_fire"] else 0 for x in l3_items], dtype=np.int64)
    l3_bank = _extract_full_mlp_u_bank(model, tok, l3_prompts, batch_size=8, keep_tokens=True)
    l3_attn, _ = _extract_attn_rows_for_prompts(model, tok, l3_prompts, [best_l_attn], batch_size=8)
    l3_cw_masks: List[np.ndarray] = []
    for p in l3_prompts:
        ids_1 = torch.tensor([tok.encode(p, add_special_tokens=True)], dtype=torch.long)
        l3_cw_masks.append(build_content_token_mask(tok, ids_1, strip_qa_wrapper=True, clause_window=True)[0].numpy())

    _, _, l3_per_tok = _score_token_bank_cos_max(
        l3_bank["tokens_fp16"][l_key_decoupled], l3_bank["content_masks"], key_bank_raw,
        mode="dedup_fp16", normalizer=abtt_normer, ent_mean=None, jl_mat=None,
        use_content_mask=True, return_per_tok=True,
    )
    assert l3_per_tok is not None
    # Extract CAL_THRESH single-entity prompts at best_l_attn so each Level 3 scope gets its OWN fair CAL threshold!
    cal_f0 = snapshot["templates"]["cal_frames"][0]["template"]
    cal_pos_ents = list(snapshot["in_db_entities"][: (8 if smoke else 24)])
    cal_neg_ents = list(folds["cal_null_folds"][2][: (4 if smoke else 12)])
    cal_pos_p = [wrap_qa(cal_f0.format(rel=_rel_surface(e["facts"][0]["relation"]), ent=e["label"])) for e in cal_pos_ents]
    cal_neg_p = [wrap_qa(cal_f0.format(rel=_rel_surface(snapshot["stored_relations"][0]), ent=e["label"])) for e in cal_neg_ents]
    l3_cal_bank = _extract_full_mlp_u_bank(model, tok, cal_pos_p + cal_neg_p, batch_size=8, keep_tokens=True)
    l3_cal_attn, _ = _extract_attn_rows_for_prompts(model, tok, cal_pos_p + cal_neg_p, [best_l_attn], batch_size=8)
    l3_cal_cw = [
        build_content_token_mask(tok, torch.tensor([tok.encode(p, add_special_tokens=True)], dtype=torch.long), strip_qa_wrapper=True, clause_window=True)[0].numpy()
        for p in (cal_pos_p + cal_neg_p)
    ]
    _, _, l3_cal_per_tok = _score_token_bank_cos_max(
        l3_cal_bank["tokens_fp16"][l_key_decoupled], l3_cal_bank["content_masks"], key_bank_raw,
        mode="dedup_fp16", normalizer=abtt_normer, ent_mean=None, jl_mat=None,
        use_content_mask=True, return_per_tok=True,
    )
    assert l3_cal_per_tok is not None
    n_cp = len(cal_pos_p)

    def _eval_l3_variant(scores_arr: np.ndarray, cal_scores_arr: np.ndarray) -> Dict[str, float]:
        au = _safe_auroc(l3_y, scores_arr)
        # Scope-matched CAL threshold (zero EVAL leakage, fixes max_tok vs attn_mean scale mismatch!)
        cp_s = cal_scores_arr[:n_cp]
        cn_s = cal_scores_arr[n_cp:]
        q_pos = float(np.quantile(cp_s, 0.10)) if cp_s.size else 0.0
        n_p90 = float(np.quantile(cn_s, 0.90)) if cn_s.size else 0.0
        tau_sc = n_p90 + 0.25 * (q_pos - n_p90) if q_pos >= n_p90 else q_pos
        pred_tau = scores_arr >= tau_sc
        l3a_abs = float(np.mean(~pred_tau[l3_y == 0])) if np.any(l3_y == 0) else 0.0
        l3b_rec = float(np.mean(pred_tau[l3_y == 1])) if np.any(l3_y == 1) else 0.0
        return {
            "auroc": round(au, 4),
            "tau_cal_scope": round(tau_sc, 4),
            "l3a_abstain_at_tau": round(l3a_abs, 4),
            "l3b_fire_recall_at_tau": round(l3b_rec, 4),
            "balanced_acc_at_tau": round(0.5 * (l3a_abs + l3b_rec), 4),
        }

    def _score_list(ptoks: Sequence[np.ndarray], cms: Sequence[np.ndarray], cws: Sequence[np.ndarray], aws: Sequence[np.ndarray], scope: str, hw: Optional[np.ndarray] = None, top_m: int = 3) -> np.ndarray:
        if scope == "clause_window":
            return np.array([score_key_tokens_with_scope(ptoks[i], cws[i], scope="clause_window")[0] for i in range(len(ptoks))], dtype=np.float32)
        if scope == "all_tok_mask":
            return np.array([score_key_tokens_with_scope(ptoks[i], cms[i], scope="all_tok_mask")[0] for i in range(len(ptoks))], dtype=np.float32)
        return np.array([score_key_tokens_with_scope(ptoks[i], cms[i], scope=scope, attn_weights=aws[i], head_weights=hw, top_m=top_m)[0] for i in range(len(ptoks))], dtype=np.float32)

    s_all_tok = _score_list(l3_per_tok, l3_bank["content_masks"], l3_cw_masks, l3_attn[best_l_attn], "all_tok_mask")
    c_all_tok = _score_list(l3_cal_per_tok, l3_cal_bank["content_masks"], l3_cal_cw, l3_cal_attn[best_l_attn], "all_tok_mask")
    s_cw = _score_list(l3_per_tok, l3_bank["content_masks"], l3_cw_masks, l3_attn[best_l_attn], "clause_window")
    c_cw = _score_list(l3_cal_per_tok, l3_cal_bank["content_masks"], l3_cal_cw, l3_cal_attn[best_l_attn], "clause_window")
    s_unif_m = _score_list(l3_per_tok, l3_bank["content_masks"], l3_cw_masks, l3_attn[best_l_attn], "attn_mean")
    c_unif_m = _score_list(l3_cal_per_tok, l3_cal_bank["content_masks"], l3_cal_cw, l3_cal_attn[best_l_attn], "attn_mean")
    s_unif_t3 = _score_list(l3_per_tok, l3_bank["content_masks"], l3_cw_masks, l3_attn[best_l_attn], "attn_topm", top_m=3)
    c_unif_t3 = _score_list(l3_cal_per_tok, l3_cal_bank["content_masks"], l3_cal_cw, l3_cal_attn[best_l_attn], "attn_topm", top_m=3)
    s_lrn_m = _score_list(l3_per_tok, l3_bank["content_masks"], l3_cw_masks, l3_attn[best_l_attn], "attn_mean", hw=best_omega)
    c_lrn_m = _score_list(l3_cal_per_tok, l3_cal_bank["content_masks"], l3_cal_cw, l3_cal_attn[best_l_attn], "attn_mean", hw=best_omega)
    s_lrn_t3 = _score_list(l3_per_tok, l3_bank["content_masks"], l3_cw_masks, l3_attn[best_l_attn], "attn_topm", hw=best_omega, top_m=3)
    c_lrn_t3 = _score_list(l3_cal_per_tok, l3_cal_bank["content_masks"], l3_cal_cw, l3_cal_attn[best_l_attn], "attn_topm", hw=best_omega, top_m=3)

    return {
        "level1_segmented": l1_results,
        "level2_unsegmented": l2_res,
        "level3_dual_entity": {
            "n_items": len(l3_items),
            "l_attn_star": int(best_l_attn),
            "head_weights_meta": best_omega_meta,
            "all_tok_mask": _eval_l3_variant(s_all_tok, c_all_tok),
            "clause_window": _eval_l3_variant(s_cw, c_cw),
            "attn_scoped_uniform_mean": _eval_l3_variant(s_unif_m, c_unif_m),
            "attn_scoped_uniform_top3": _eval_l3_variant(s_unif_t3, c_unif_t3),
            "attn_scoped_learned_mean": _eval_l3_variant(s_lrn_m, c_lrn_m),
            "attn_scoped_learned_top3": _eval_l3_variant(s_lrn_t3, c_lrn_t3),
        },
    }


@torch.no_grad()
def _run_live_kv_cache_parity(
    model: nn.Module,
    tok: Any,
    cart: DBCartridge,
    gate: DecoupledTapGate,
    prompts: Sequence[str],
    cached_fired: Sequence[bool],
) -> Dict[str, Any]:
    dev = get_model_device(model)
    pad_id = int(tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (getattr(tok, "eos_token_id", None) or 0))
    matches = 0
    prefill_ok = 0
    decode_ok = 0
    max_g_diff = 0.0
    for i, p in enumerate(prompts):
        ids, am, _ = _tokenize_left_pad(tok, [p], dev)
        with gate.attach_1pass(model, cart, tokenizer=tok, attention_mask_fn=lambda a=am: a, input_ids_fn=lambda x=ids: x) as st:
            _ = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=6, do_sample=False, use_cache=True, pad_token_id=pad_id)
        live_fired = bool(st["last_gamma_mean"] >= 0.5)
        if live_fired == bool(cached_fired[i]):
            matches += 1
        if st["prefill_calls"] >= 1:
            prefill_ok += 1
        if st["decode_calls"] >= 1:
            decode_ok += 1
    inv = verify_causal_tap_invariance(model, tok, cart, sorted(set(gate.key_layers + gate.rel_layers)), prompts[:2])
    return {
        "gate_name": gate.name,
        "n_prompts": len(prompts),
        "decision_match_rate": round(matches / max(1, len(prompts)), 4),
        "prefill_calls_ok": prefill_ok,
        "decode_calls_ok": decode_ok,
        "max_abs_causal_u_diff": inv["max_abs_causal_u_diff"],
        "max_abs_restore_diff": inv["max_abs_restore_diff"],
        "max_g_diff": max_g_diff,
    }


# ---------------------------------------------------------------------------
# 5. Per-Model Activation Extraction & 13-Gate Evaluation Engine
# ---------------------------------------------------------------------------

def _build_grel_splits(snapshot: Dict[str, Any], folds: Dict[str, Any], *, smoke: bool = False) -> Dict[str, Any]:
    """Build strictly disjoint FIT/OPT/THRESH prompt lists for `g_rel` (ZERO IN_DB or EVAL leakage!)."""
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    fit_frames = [f["template"] for f in snapshot["templates"]["train_frames"]] + [f["template"] for f in snapshot["templates"]["grel_extra_fit_frames"]]
    cal_frames = [f["template"] for f in snapshot["templates"]["cal_frames"]]

    def _build_fold_prompts(fi: int, frames: Sequence[str], include_neg_fids: bool = False) -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
        ents = folds["cal_null_folds"][fi]
        if smoke:
            ents = ents[:4]
        prompts: List[str] = []
        labels: List[int] = []
        fids: List[int] = []
        rels: List[str] = []
        for e in ents:
            for r in stored_rels:
                rs = _rel_surface(r)
                for f_i, tmpl in enumerate(frames):
                    prompts.append(wrap_qa(tmpl.format(rel=rs, ent=e["label"])))
                    labels.append(1)
                    fids.append(f_i)
                    rels.append(str(r))
            for ri, r in enumerate(cal_neg_rels[:4]):
                rs = _rel_surface(r)
                f_i = ri % len(frames)
                prompts.append(wrap_qa(frames[f_i].format(rel=rs, ent=e["label"])))
                labels.append(0)
                fids.append(f_i if include_neg_fids else -1)
                rels.append("__neg__")
        for it in folds["F_cal_folds"][fi][: (4 if smoke else 12)]:
            prompts.append(it.prompt)
            labels.append(0)
            fids.append(-1)
            rels.append("__neg__")
        for it in folds["R_cal_folds"][fi][: (4 if smoke else 12)]:
            prompts.append(it.prompt)
            labels.append(0)
            fids.append(-1)
            rels.append("__neg__")
        for txt in folds["L_cal_folds"][fi][: (2 if smoke else 4)]:
            prompts.append(str(txt)[:180])
            labels.append(0)
            fids.append(-1)
            rels.append("__neg__")
        # All AXIS1_FORMAT_BALANCED_CAL items are non-Wikidata world/math/completion negatives for g_rel
        for item in folds["AXIS1_folds"][fi][: (8 if smoke else 24)]:
            txt = item.prompt if hasattr(item, "prompt") else (item[0] if isinstance(item, (tuple, list)) else str(item))
            prompts.append(str(txt))
            labels.append(0)
            fids.append(-1)
            rels.append("__neg__")
        return prompts, np.asarray(labels, dtype=np.float32), np.asarray(fids, dtype=np.int64), rels

    p_fit, y_fit, f_fit, r_fit = _build_fold_prompts(0, fit_frames, include_neg_fids=True)
    p_opt, y_opt, _, r_opt = _build_fold_prompts(1, cal_frames)
    p_thr, y_thr, _, r_thr = _build_fold_prompts(2, cal_frames)
    return {
        "fit": (p_fit, y_fit, f_fit, r_fit),
        "opt": (p_opt, y_opt, r_opt),
        "thr": (p_thr, y_thr, r_thr),
    }


def _evaluate_all_gates_for_cartridge(
    model_id: str,
    n_layers_total: int,
    write_layers: Sequence[int],
    ungated: Dict[str, Any],
    banks: Dict[str, Any],
    jl_mat: np.ndarray,
    *,
    smoke: bool = False,
    n_boot: int = 10000,
    seed: int = 7,
) -> Dict[str, Any]:
    l0 = min(int(li) for li in write_layers)
    l_max = max(int(li) for li in write_layers)
    c_pre = list(range(l0 + 1))
    post_layers = list(range(l_max + 1, n_layers_total))
    all_layers = list(range(n_layers_total))

    # Map ungated prompt subsets into the cached EVAL bank indices
    in_idx = [banks["in_eval_map"][p] for p in ungated["in_db_prompts"]]
    al_idx = [banks["alias_map"][a_id] for a_id in ungated["alias_item_ids"]]
    p5_idx = [banks["p5_map"][p] for p in ungated["pool5_prompts"]]
    pr_idx = list(range(len(ungated["prose_passages"])))

    in_em = np.asarray(ungated["in_db_em"], dtype=np.float64)
    in_qids = ungated["in_db_qids"]
    al_em = np.asarray(ungated["alias_em"], dtype=np.float64)
    al_same = np.asarray(ungated["alias_same_last_tok"], dtype=bool)
    p5_dkl = np.asarray(ungated["pool5_dkl"], dtype=np.float64)
    bare_pr_nll = ungated["bare_prose_nlls"]
    mnt_pr_nll = ungated["mnt_prose_nlls"]
    pr_toks = ungated["prose_toks"]

    # 1. Fit per-(layer, pool_mode) `g_rel` probes strictly on CAL_FIT (fold 0)
    y_fit = banks["grel_y_fit"]
    f_fit = banks["grel_f_fit"]
    y_opt = banks["grel_y_opt"]
    y_thr = banks["grel_y_thr"]
    pos_opt = y_opt > 0.5
    neg_opt = ~pos_opt
    pos_thr = y_thr > 0.5
    neg_thr = ~pos_thr

    probes_cand: Dict[Tuple[int, str], LayerRelProbe] = {}
    g_opt_cand: Dict[Tuple[int, str], np.ndarray] = {}
    g_thr_cand: Dict[Tuple[int, str], np.ndarray] = {}
    g_eval_cand: Dict[Tuple[int, str], Dict[str, np.ndarray]] = {}
    dz_tmpl: Dict[Tuple[int, str], float] = {}

    eval_layers_needed = sorted(set(c_pre + post_layers))
    for li in eval_layers_needed:
        for pm in ("last", "mean"):
            xf = banks["grel_fit"][pm][li]
            xo = banks["grel_opt"][pm][li]
            xt = banks["grel_thr"][pm][li]
            prb = fit_layer_rel_probe(xf, y_fit, li, c_reg=0.05, pool_mode=pm, seed=seed)
            probes_cand[(li, pm)] = prb
            go = prb.predict_norm_logits(xo)
            gt = prb.predict_norm_logits(xt)
            g_opt_cand[(li, pm)] = go
            g_thr_cand[(li, pm)] = gt
            # Out-of-template shift penalty between CAL_FIT positives and CAL_OPT positives
            gf_pos = prb.predict_norm_logits(xf[y_fit > 0.5])
            dz_tmpl[(li, pm)] = float(abs(float(gf_pos.mean()) - float(go[pos_opt].mean())))
            g_eval_cand[(li, pm)] = {
                "in": prb.predict_norm_logits(banks["in_eval"][pm][li][in_idx]),
                "al": prb.predict_norm_logits(banks["alias"][pm][li][al_idx]),
                "ood": prb.predict_norm_logits(banks["ood"][pm][li]),
                "adv": prb.predict_norm_logits(banks["adv"][pm][li]),
                "p5": prb.predict_norm_logits(banks["p5"][pm][li][p5_idx]),
                "pr": prb.predict_norm_logits(banks["pr"][pm][li][pr_idx]),
            }

    # Check mean_max_cos_in < 0.9999 guardrail on early/late canonical keys
    max_cos_audit: Dict[int, float] = {}
    for li in c_pre:
        sc_in = banks["key_scores"]["dedup_fp16"]["abtt3"][li]["in"][in_idx]
        max_cos_audit[int(li)] = round(float(np.mean(sc_in)), 5)

    # 2. Evaluate all 13 gate configurations across all 3 key modes
    out_by_mode: Dict[str, Any] = {}
    representative_gates: Dict[str, DecoupledTapGate] = {}
    representative_cached_fired: Dict[str, List[bool]] = {}
    representative_parity_prompts: List[str] = []

    for mode in KEY_MODES:
        ks_abtt = banks["key_scores"][mode]["abtt3"]
        ks_entm = banks["key_scores"][mode]["ent_mean"]
        al_pos_k = banks["key_alias_cal"][mode]["pos"]
        al_neg_k = banks["key_alias_cal"][mode]["neg"]

        # Normalize key scores per layer by CAL_OPT negative mean/std (so branches are commensurate)
        k_norm_opt: Dict[int, np.ndarray] = {}
        k_norm_thr: Dict[int, np.ndarray] = {}
        k_norm_al_pos: Dict[int, np.ndarray] = {}
        k_norm_al_neg: Dict[int, np.ndarray] = {}
        k_stats_abtt: Dict[int, Tuple[float, float]] = {}
        k_stats_entm: Dict[int, Tuple[float, float]] = {}
        k_eval_abtt: Dict[int, Dict[str, np.ndarray]] = {}
        k_eval_entm: Dict[int, Dict[str, np.ndarray]] = {}
        k_marg_eval: Dict[int, Dict[str, np.ndarray]] = {}

        for li in all_layers:
            opt_neg_a = ks_abtt[li]["cal_neg_opt"]
            mu_a = float(opt_neg_a.mean())
            sd_a = max(float(opt_neg_a.std()), 1e-6)
            k_stats_abtt[li] = (mu_a, sd_a)
            k_norm_opt[li] = np.concatenate([(ks_abtt[li]["cal_in_opt"] - mu_a) / sd_a, (opt_neg_a - mu_a) / sd_a])
            k_norm_thr[li] = np.concatenate([(ks_abtt[li]["cal_in_thr"] - mu_a) / sd_a, (ks_abtt[li]["cal_neg_thr"] - mu_a) / sd_a])
            k_norm_al_pos[li] = (al_pos_k[li] - mu_a) / sd_a
            k_norm_al_neg[li] = (al_neg_k[li] - mu_a) / sd_a
            k_eval_abtt[li] = {
                "in": (ks_abtt[li]["in"][in_idx] - mu_a) / sd_a,
                "al": (ks_abtt[li]["al"][al_idx] - mu_a) / sd_a,
                "ood": (ks_abtt[li]["ood"] - mu_a) / sd_a,
                "adv": (ks_abtt[li]["adv"] - mu_a) / sd_a,
                "p5": (ks_abtt[li]["p5"][p5_idx] - mu_a) / sd_a,
                "pr": (ks_abtt[li]["pr"][pr_idx] - mu_a) / sd_a,
            }
            k_marg_eval[li] = {
                "in": ks_abtt[li]["marg_in"][in_idx],
                "al": ks_abtt[li]["marg_al"][al_idx],
                "ood": ks_abtt[li]["marg_ood"],
                "adv": ks_abtt[li]["marg_adv"],
                "p5": ks_abtt[li]["marg_p5"][p5_idx],
                "pr": ks_abtt[li]["marg_pr"][pr_idx],
            }

            opt_neg_e = ks_entm[li]["cal_neg_opt"]
            mu_e = float(opt_neg_e.mean())
            sd_e = max(float(opt_neg_e.std()), 1e-6)
            k_stats_entm[li] = (mu_e, sd_e)
            k_eval_entm[li] = {
                "in": (ks_entm[li]["in"][in_idx] - mu_e) / sd_e,
                "al": (ks_entm[li]["al"][al_idx] - mu_e) / sd_e,
                "ood": (ks_entm[li]["ood"] - mu_e) / sd_e,
                "adv": (ks_entm[li]["adv"] - mu_e) / sd_e,
                "p5": (ks_entm[li]["p5"][p5_idx] - mu_e) / sd_e,
                "pr": (ks_entm[li]["pr"][pr_idx] - mu_e) / sd_e,
            }

        y_k_opt = np.concatenate([np.ones(len(ks_abtt[0]["cal_in_opt"])), np.zeros(len(ks_abtt[0]["cal_neg_opt"]))])
        y_k_thr = np.concatenate([np.ones(len(ks_abtt[0]["cal_in_thr"])), np.zeros(len(ks_abtt[0]["cal_neg_thr"]))])
        pos_k_thr = y_k_thr > 0.5
        neg_k_thr = ~pos_k_thr

        def _cal_taus(g_thr_vec: np.ndarray, k_thr_vec: np.ndarray) -> Tuple[float, float]:
            gp, gn = g_thr_vec[pos_thr], g_thr_vec[neg_thr]
            kp, kn = k_thr_vec[pos_k_thr], k_thr_vec[neg_k_thr]
            qg = float(np.quantile(gp, 0.05)) if gp.size else 0.0
            ng95 = float(np.quantile(gn, 0.95)) if gn.size else 0.0
            tg = ng95 + 0.25 * (qg - ng95) if qg >= ng95 else qg
            qk = float(np.quantile(kp, 0.05)) if kp.size else 0.0
            nk95 = float(np.quantile(kn, 0.95)) if kn.size else 0.0
            tk = nk95 + 0.25 * (qk - nk95) if qk >= nk95 else qk
            return tg, tk

        def _eval_mix(
            r_cands: Sequence[Tuple[int, str]], r_w: Sequence[float],
            k_layers: Sequence[int], k_w: Sequence[float],
            *,
            use_entm: bool = False,
            router: Optional[DynamicDepthRouterMargin] = None,
            extra_meta: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            rw = np.asarray(r_w, dtype=np.float32)
            rw = rw / max(float(rw.sum()), 1e-8)
            kw = np.asarray(k_w, dtype=np.float32)
            kw = kw / max(float(kw.sum()), 1e-8)
            ks_src = k_eval_entm if use_entm else k_eval_abtt

            def _combine(split_k: str) -> Tuple[np.ndarray, np.ndarray]:
                gm = np.stack([g_eval_cand[c][split_k] for c in r_cands], axis=-1)
                km = np.stack([ks_src[li][split_k] for li in k_layers], axis=-1)
                if router is not None:
                    kmg = np.stack([k_marg_eval[li][split_k] for li in k_layers], axis=-1)
                    ent_z = np.zeros((gm.shape[0],), dtype=np.float32)
                    return router.route_and_score(gm, km, kmg, ent_z, base_rel_w=rw, base_key_w=kw)
                return (gm @ rw).astype(np.float32), (km @ kw).astype(np.float32)

            # Thresholds on CAL_THRESH
            gm_thr = np.stack([g_thr_cand[c] for c in r_cands], axis=-1)
            km_thr = np.stack([
                (np.concatenate([(ks_entm[li]["cal_in_thr"] - k_stats_entm[li][0]) / k_stats_entm[li][1],
                                 (ks_entm[li]["cal_neg_thr"] - k_stats_entm[li][0]) / k_stats_entm[li][1]])
                 if use_entm else k_norm_thr[li])
                for li in k_layers
            ], axis=-1)
            if router is not None:
                ent_g_thr = np.zeros((gm_thr.shape[0],), dtype=np.float32)
                ent_k_thr = np.zeros((km_thr.shape[0],), dtype=np.float32)
                kmg_thr = np.stack(
                    [np.concatenate([ks_abtt[li]["marg_cal_in_thr"], ks_abtt[li]["marg_cal_neg_thr"]]) for li in k_layers],
                    axis=-1,
                )
                g_thr_sc = router.route_rel(gm_thr, ent_g_thr, base_rel_w=rw)
                k_thr_sc = router.route_key(km_thr, kmg_thr, ent_k_thr, base_key_w=kw)
                tg, tk = _cal_taus(g_thr_sc, k_thr_sc)
            else:
                tg, tk = _cal_taus((gm_thr @ rw).astype(np.float32), (km_thr @ kw).astype(np.float32))

            gi, ki = _combine("in")
            ga, ka = _combine("al")
            go, ko = _combine("ood")
            gv, kv = _combine("adv")
            gp, kp = _combine("p5")
            gr, kr = _combine("pr")
            m = _eval_gate_metrics(
                g_in=gi, k_in=ki, in_em=in_em, in_qids=in_qids,
                g_al=ga, k_al=ka, al_em=al_em, al_same=al_same,
                g_ood=go, k_ood=ko, ood_qids=banks["ood_qids"],
                g_adv=gv, k_adv=kv,
                g_p5=gp, k_p5=kp, p5_dkl=p5_dkl,
                g_pr=gr, k_pr=kr, bare_pr_nll=bare_pr_nll, mnt_pr_nll=mnt_pr_nll, pr_toks=pr_toks,
                tau_g=tg, tau_k=tk,
            )
            m["rel_taps"] = [f"L{c[0]}:{c[1]}({float(rw[i]):.2f})" for i, c in enumerate(r_cands)]
            m["key_taps"] = [f"L{li}({float(kw[i]):.2f})" for i, li in enumerate(k_layers)]
            m["tau_g"] = round(tg, 4)
            m["tau_k"] = round(tk, 4)
            if extra_meta:
                m.update(extra_meta)
            # Overhead bytes (fp16)
            d = int(banks["dim"])
            n_ent = int(banks["n_in_ents"])
            jl_dim = int(jl_mat.shape[1])
            key_b = len(k_layers) * (n_ent * d * 2 if mode == "dedup_fp16" else (n_ent * jl_dim * 2 if mode == "jl64_fp16" else n_ent * ((d + 7) // 8)))
            abtt_b = 0 if use_entm else len(k_layers) * int(banks["abtt_normers"][k_layers[0]].fp16_bytes())
            rel_b = sum(probes_cand[c].fp16_bytes() for c in r_cands)
            router_b = router.fp16_bytes() if router is not None else 0
            m["overhead_kb_fp16"] = round((key_b + abtt_b + rel_b + router_b + 16) / 1024.0, 2)
            return m

        methods_raw: Dict[str, Dict[str, Any]] = {}
        # 1. Pinned-Stock (exp17 legacy: L_write avg, ent_mean, all_tok, t_last)
        methods_raw["Pinned-Stock"] = _eval_mix([(l0, "last")], [1.0], list(write_layers), [1.0] * len(write_layers), use_entm=True)
        # 2. Pinned-Cos-1Pass (l0, ent_mean, all_tok, t_last)
        methods_raw["Pinned-Cos-1Pass"] = _eval_mix([(l0, "last")], [1.0], [l0], [1.0], use_entm=True)
        # 3. Pinned-Upgraded-1Pass (l0, ABTT-3+cm, t_last) -- primary unconfounded k=1 control!
        methods_raw["Pinned-Upgraded-1Pass"] = _eval_mix([(l0, "last")], [1.0], [l0], [1.0])
        # 4. Pinned-Upgraded-Mean-1Pass (l0, ABTT-3+cm, content_mean)
        methods_raw["Pinned-Upgraded-Mean-1Pass"] = _eval_mix([(l0, "mean")], [1.0], [l0], [1.0])

        # 5. Coupled-Best-1Pass (best single l* <= l0 shared by key & rel, best pool on CAL_OPT)
        best_coup = ((l0, "last"), -1e9)
        for li in c_pre:
            k_au = _safe_auroc(y_k_opt, k_norm_opt[li])
            ya = np.concatenate([np.ones(len(k_norm_al_pos[li])), np.zeros(len(k_norm_al_neg[li]))])
            sa = np.concatenate([k_norm_al_pos[li], k_norm_al_neg[li]])
            al_au = _safe_auroc(ya, sa)
            for pm in ("last", "mean"):
                r_au = _safe_auroc(y_opt, g_opt_cand[(li, pm)])
                sc = min(r_au, k_au) + 0.25 * al_au - 0.02 * dz_tmpl[(li, pm)]
                if sc > best_coup[1]:
                    best_coup = ((li, pm), sc)
        methods_raw["Coupled-Best-1Pass"] = _eval_mix([best_coup[0]], [1.0], [best_coup[0][0]], [1.0])

        # 6. Uniform-All-Pre
        methods_raw["Uniform-All-Pre"] = _eval_mix([(li, "last") for li in c_pre], [1.0] * len(c_pre), c_pre, [1.0] * len(c_pre))

        # 7 & 8. CAL-Select-k1 and CAL-Select-k2 (discrete decoupled over (l, pm) & l_key + CAL_NULL self-alias)
        rel_cands_pre = [(li, pm) for li in c_pre for pm in ("last", "mean")]
        rel_sc_map = {c: _safe_auroc(y_opt, g_opt_cand[c]) - 0.02 * dz_tmpl[c] for c in rel_cands_pre}
        key_sc_map: Dict[int, float] = {}
        for li in c_pre:
            k_au = _safe_auroc(y_k_opt, k_norm_opt[li])
            ya = np.concatenate([np.ones(len(k_norm_al_pos[li])), np.zeros(len(k_norm_al_neg[li]))])
            sa = np.concatenate([k_norm_al_pos[li], k_norm_al_neg[li]])
            key_sc_map[li] = k_au + 0.50 * _safe_auroc(ya, sa)
        top_rel_2 = sorted(rel_sc_map, key=lambda c: (-rel_sc_map[c], -c[0], 0 if c[1] == "last" else 1))[:2]
        top_key_2 = sorted(key_sc_map, key=lambda li: (-key_sc_map[li], li))[:2]
        methods_raw["CAL-Select-k1"] = _eval_mix(top_rel_2[:1], [1.0], top_key_2[:1], [1.0])
        methods_raw["CAL-Select-k2"] = _eval_mix(top_rel_2, [1.0] * len(top_rel_2), top_key_2, [1.0] * len(top_key_2))

        # 9 & 10. JointTapGate-k1 and JointTapGate-k2 (`entmax_1.5` + L2,1 + IRM cross-template variance penalty)
        xf_cand = {(li, pm): banks["grel_fit"][pm][li] for (li, pm) in rel_cands_pre}
        xo_cand = {(li, pm): banks["grel_opt"][pm][li] for (li, pm) in rel_cands_pre}
        jt_probes, alpha_jt, cands_jt, jt_rmeta = fit_joint_tap_gate_rel_multipool(
            xf_cand, y_fit, f_fit, xo_cand, y_opt,
            candidates=rel_cands_pre, steps=(60 if smoke else 260), num_layers_total=n_layers_total, seed=seed,
        )
        beta_jt, jt_kmeta = fit_joint_tap_gate_key(
            {li: k_norm_opt[li] for li in c_pre}, y_k_opt,
            layers=c_pre, alias_pos_by_layer={li: k_norm_al_pos[li] for li in c_pre},
            alias_neg_by_layer={li: k_norm_al_neg[li] for li in c_pre},
            alias_weight=0.50, steps=(60 if smoke else 260), seed=seed,
        )
        # Swap temporary probes cleanly when evaluating JointTapGate
        r_pairs = sorted(zip(cands_jt, [float(a) for a in alpha_jt]), key=lambda kv: -kv[1])
        k_pairs = sorted(zip(c_pre, [float(b) for b in beta_jt]), key=lambda kv: -kv[1])
        orig_probes = {c: probes_cand[c] for c in rel_cands_pre}
        orig_g_thr = {c: g_thr_cand[c] for c in rel_cands_pre}
        orig_g_ev = {c: g_eval_cand[c] for c in rel_cands_pre}
        try:
            for c in rel_cands_pre:
                li, pm = c
                probes_cand[c] = jt_probes[c]
                g_thr_cand[c] = jt_probes[c].predict_norm_logits(banks["grel_thr"][pm][li])
                g_eval_cand[c] = {
                    "in": jt_probes[c].predict_norm_logits(banks["in_eval"][pm][li][in_idx]),
                    "al": jt_probes[c].predict_norm_logits(banks["alias"][pm][li][al_idx]),
                    "ood": jt_probes[c].predict_norm_logits(banks["ood"][pm][li]),
                    "adv": jt_probes[c].predict_norm_logits(banks["adv"][pm][li]),
                    "p5": jt_probes[c].predict_norm_logits(banks["p5"][pm][li][p5_idx]),
                    "pr": jt_probes[c].predict_norm_logits(banks["pr"][pm][li][pr_idx]),
                }
            r_k1 = [r_pairs[0][0]]
            k_k1 = [k_pairs[0][0]]
            r_k2 = [x[0] for x in r_pairs[: min(2, len(r_pairs))]]
            rw_k2 = [max(1e-4, x[1]) for x in r_pairs[: min(2, len(r_pairs))]]
            k_k2 = [x[0] for x in k_pairs[: min(2, len(k_pairs))]]
            kw_k2 = [max(1e-4, x[1]) for x in k_pairs[: min(2, len(k_pairs))]]
            methods_raw["JointTapGate-k1"] = _eval_mix(r_k1, [1.0], k_k1, [1.0], extra_meta={"rel_entmax_sparsity": jt_rmeta["entmax_sparsity"], "key_entmax_sparsity": jt_kmeta["entmax_sparsity"]})
            methods_raw["JointTapGate-k2"] = _eval_mix(r_k2, rw_k2, k_k2, kw_k2, extra_meta={"rel_entmax_sparsity": jt_rmeta["entmax_sparsity"], "key_entmax_sparsity": jt_kmeta["entmax_sparsity"]})
            jt_k1_probe_saved = jt_probes[r_k1[0]]
        finally:
            probes_cand.update(orig_probes)
            g_thr_cand.update(orig_g_thr)
            g_eval_cand.update(orig_g_ev)

        # 11. DynamicDepthRouter-Margin (<32 scalars over top-4 CAL layers per branch; uses FULL CAL_OPT pools!)
        top_r4 = sorted(rel_sc_map, key=lambda c: -rel_sc_map[c])[: min(4, len(rel_cands_pre))]
        top_k4 = sorted(key_sc_map, key=lambda li: -key_sc_map[li])[: min(4, len(c_pre))]
        gm_opt4 = np.stack([g_opt_cand[c] for c in top_r4], axis=-1)
        km_opt4 = np.stack([k_norm_opt[li] for li in top_k4], axis=-1)
        kmg_opt4 = np.stack([np.concatenate([ks_abtt[li]["marg_cal_in_opt"], ks_abtt[li]["marg_cal_neg_opt"]]) for li in top_k4], axis=-1)
        router = DynamicDepthRouterMargin.fit(
            gm_opt4, y_opt,
            km_opt4, kmg_opt4, y_k_opt,
            attn_ent=None, attn_ent_key=None,
            steps=(50 if smoke else 180), seed=seed,
        )
        methods_raw["DynamicDepthRouter-Margin"] = _eval_mix(
            top_r4, [1.0] * len(top_r4), top_k4, [1.0] * len(top_k4),
            router=router, extra_meta={"router_bytes": router.fp16_bytes()},
        )

        # 12. PostWrite-Late-g_rel (non-causal 2-pass reference to detect CAUSAL_HORIZON_LIMITED)
        if post_layers:
            post_cands = [(li, pm) for li in post_layers for pm in ("last", "mean")]
            best_post = max(post_cands, key=lambda c: _safe_auroc(y_opt, g_opt_cand[c]) - 0.02 * dz_tmpl[c])
            methods_raw["PostWrite-Late-g_rel"] = _eval_mix([best_post], [1.0], top_key_2[:1], [1.0], extra_meta={"non_causal_ref": True})

        # 13. EVAL-Oracle-Ceiling (post-hoc joint ceiling over k=1 pairs in C_pre(L_write), strictly labeled ceiling)
        y_or_p5 = np.concatenate([np.ones(len(in_em)), np.zeros(len(p5_dkl))])
        y_or_oo = np.concatenate([np.ones(len(in_em)), np.zeros(len(banks["ood_qids"]))])
        or_rel_by_au = sorted(
            rel_cands_pre,
            key=lambda c: _safe_auroc(y_or_p5, np.concatenate([g_eval_cand[c]["in"], g_eval_cand[c]["p5"]])),
            reverse=True,
        )[:10]
        or_rel_by_cal = sorted(rel_sc_map, key=lambda c: -rel_sc_map[c])[:4]
        or_rel_pool = list(dict.fromkeys(or_rel_by_au + or_rel_by_cal))
        or_key_by_au = sorted(
            c_pre,
            key=lambda li: _safe_auroc(y_or_oo, np.concatenate([k_eval_abtt[li]["in"], k_eval_abtt[li]["ood"]])),
            reverse=True,
        )[:6]
        or_key_by_cal = sorted(key_sc_map, key=lambda li: -key_sc_map[li])[:4]
        or_key_pool = list(dict.fromkeys(or_key_by_au + or_key_by_cal))
        best_or_m: Optional[Dict[str, Any]] = None
        best_or_sc = -1e9
        for rc in or_rel_pool:
            for kl in or_key_pool:
                cand_m = _eval_mix([rc], [1.0], [kl], [1.0], extra_meta={"ceiling_only": True})
                sc = min(float(cand_m["ood_auroc"]), float(cand_m["pool5_auroc"]))
                if sc > best_or_sc:
                    best_or_sc = sc
                    best_or_m = cand_m
        assert best_or_m is not None
        methods_raw["EVAL-Oracle-Ceiling"] = best_or_m

        # Entity-clustered paired bootstrap CIs & Carbon H4 regime verdicts
        pin_r = methods_raw["Pinned-Upgraded-1Pass"]
        coup_r = methods_raw["Coupled-Best-1Pass"]
        or_r = methods_raw["EVAL-Oracle-Ceiling"]
        post_p5_au = methods_raw["PostWrite-Late-g_rel"]["pool5_auroc"] if "PostWrite-Late-g_rel" in methods_raw else None

        stats_block: Dict[str, Any] = {}
        verdicts: Dict[str, str] = {}
        eff_boot = 200 if smoke else int(n_boot)
        cal_k1_r = methods_raw["CAL-Select-k1"]
        for mname in ("CAL-Select-k1", "CAL-Select-k2", "JointTapGate-k1", "JointTapGate-k2", "DynamicDepthRouter-Margin"):
            mr = methods_raw[mname]
            ci_pin = _bootstrap_min_auroc_diff(mr, pin_r, n_boot=eff_boot, seed=seed)
            ci_coup = _bootstrap_min_auroc_diff(mr, coup_r, n_boot=eff_boot, seed=seed)
            stats_block[f"{mname}_vs_Pinned-Upgraded-1Pass"] = ci_pin
            stats_block[f"{mname}_vs_Coupled-Best-1Pass"] = ci_coup
            if mname in ("CAL-Select-k2", "JointTapGate-k2", "DynamicDepthRouter-Margin"):
                stats_block[f"{mname}_vs_CAL-Select-k1"] = _bootstrap_min_auroc_diff(mr, cal_k1_r, n_boot=eff_boot, seed=seed)
            verdicts[mname] = classify_regime_verdict(
                tap_ood_auroc=mr["ood_auroc"],
                tap_pool5_auroc=mr["pool5_auroc"],
                tap_prose_block=mr["prose_block_90"],
                tap_ood_abs90=mr["ood_abstain_90"],
                tap_pool5_abs90=mr["pool5_block_90"],
                tap_gated_em90=mr["gated_em_90"],
                tap_gated_alias_em90=mr["gated_alias_em_90"],
                pin_up_ood_auroc=pin_r["ood_auroc"],
                pin_up_pool5_auroc=pin_r["pool5_auroc"],
                pin_up_prose_block=pin_r["prose_block_90"],
                pin_up_ood_abs90=pin_r["ood_abstain_90"],
                pin_up_pool5_abs90=pin_r["pool5_block_90"],
                pin_up_gated_em90=pin_r["gated_em_90"],
                pin_up_gated_alias_em90=pin_r["gated_alias_em_90"],
                coup_ood_auroc=coup_r["ood_auroc"],
                coup_pool5_auroc=coup_r["pool5_auroc"],
                coup_ood_abs90=coup_r["ood_abstain_90"],
                coup_pool5_abs90=coup_r["pool5_block_90"],
                oracle_min_auroc=min(or_r["ood_auroc"], or_r["pool5_auroc"]),
                post_write_pool5_auroc=post_p5_au,
                boot_ci_lo_vs_pin=ci_pin["ci_lo"],
                boot_ci_lo_vs_coup=ci_coup["ci_lo"],
            )

        out_by_mode[mode] = {
            "methods": {k: _strip_private(v) for k, v in methods_raw.items()},
            "bootstrap_stats": stats_block,
            "regime_verdicts": verdicts,
        }

        # Build live `DecoupledTapGate` objects on dedup_fp16 for KV-cache parity & Level 1-3 bus
        if mode == "dedup_fp16":
            def _mk_live(name: str, r_cand: Tuple[int, str], prb: LayerRelProbe, k_l: int, tau_g: float, tau_k: float) -> DecoupledTapGate:
                return DecoupledTapGate(
                    name=name, write_layers=list(write_layers),
                    rel_layers=[r_cand[0]], rel_weights=[1.0], rel_probes={r_cand[0]: prb},
                    key_layers=[k_l], key_weights=[1.0],
                    key_banks={k_l: banks["abtt_normers"][k_l].transform_np(banks["in_canon_keys"][k_l], normalize=True)},
                    key_normalizers={k_l: banks["abtt_normers"][k_l]},
                    key_h0_mean={k_l: k_stats_abtt[k_l][0]},
                    key_h0_std={k_l: k_stats_abtt[k_l][1]},
                    tau_g=float(tau_g), tau_k=float(tau_k),
                    rel_pool_mode=r_cand[1],  # type: ignore[arg-type]
                )
            rc_cal = top_rel_2[0]
            kl_cal = top_key_2[0]
            representative_gates["CAL-Select-k1"] = _mk_live(
                "CAL-Select-k1", rc_cal, probes_cand[rc_cal], kl_cal,
                methods_raw["CAL-Select-k1"]["tau_g"], methods_raw["CAL-Select-k1"]["tau_k"],
            )
            representative_gates["Pinned-Upgraded-1Pass"] = _mk_live(
                "Pinned-Upgraded-1Pass", (l0, "last"), probes_cand[(l0, "last")], l0,
                methods_raw["Pinned-Upgraded-1Pass"]["tau_g"], methods_raw["Pinned-Upgraded-1Pass"]["tau_k"],
            )
            representative_gates["JointTapGate-k1"] = _mk_live(
                "JointTapGate-k1", r_k1[0], jt_k1_probe_saved, k_k1[0],
                methods_raw["JointTapGate-k1"]["tau_g"], methods_raw["JointTapGate-k1"]["tau_k"],
            )
            # Stratified 24 prompts for live KV-cache parity check (8 IN_DB, 4 Alias, 4 OOD, 4 Pool5, 4 Prose)
            for gname, g_m in (("CAL-Select-k1", methods_raw["CAL-Select-k1"]), ("JointTapGate-k1", methods_raw["JointTapGate-k1"])):
                par_fired = (
                    [bool(x >= 0.0) for x in g_m["_s_in"][:8]]
                    + [bool(x >= 0.0) for x in g_m["_s_al"][:4]]
                    + [bool(x >= 0.0) for x in g_m["_s_ood"][:4]]
                    + [bool(x >= 0.0) for x in g_m["_s_p5"][:4]]
                    + [bool(x >= 0.0) for x in g_m["_s_pr"][:4]]
                )
                representative_cached_fired[gname] = par_fired
            representative_parity_prompts = (
                ungated["in_db_prompts"][:8]
                + ungated["alias_prompts"][:4]
                + banks["ood_prompts"][:4]
                + ungated["pool5_prompts"][:4]
                + ungated["prose_passages"][:4]
            )

    return {
        "write_layers": list(write_layers),
        "l0": l0,
        "c_pre_size": len(c_pre),
        "mean_max_cos_in_audit": max_cos_audit,
        "by_key_mode": out_by_mode,
        "_live_gates": representative_gates,
        "_parity_fired": representative_cached_fired,
        "_parity_prompts": representative_parity_prompts,
        "_cal_select_key_layer": top_key_2[0],
        "_cal_select_rel_cand": top_rel_2[0],
    }


def _build_model_activation_banks(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    folds: Dict[str, Any],
    adv_subword_ood: Sequence[Dict[str, str]],
    alias_tagged: Sequence[Dict[str, Any]],
    *,
    smoke: bool = False,
    seed: int = 7,
) -> Tuple[Dict[str, Any], np.ndarray]:
    """Extract all bare `mlp_u` activations ONCE per model and precompute key-score banks."""
    n_l = len(get_transformer_layers(model))
    d = int(model.config.hidden_size)
    bs = 8 if smoke else (16 if sum(p.numel() for p in model.parameters()) > 2.5e9 else 32)
    jl_mat = make_jl_matrix(d, proj_dim=64, seed=seed)

    grel_sp = _build_grel_splits(snapshot, folds, smoke=smoke)
    p_fit, y_fit, f_fit, r_fit = grel_sp["fit"]
    p_opt, y_opt, r_opt = grel_sp["opt"]
    p_thr, y_thr, r_thr = grel_sp["thr"]

    print("  [bank] Extracting g_rel FIT/OPT/THRESH ...", flush=True)
    b_fit = _extract_full_mlp_u_bank(model, tok, p_fit, batch_size=bs, capture_bg_max=1024, seed=seed)
    b_opt = _extract_full_mlp_u_bank(model, tok, p_opt, batch_size=bs)
    b_thr = _extract_full_mlp_u_bank(model, tok, p_thr, batch_size=bs)

    # Canonical IN_DB entity keys (using fit_frames[0], strictly disjoint from eval_frames!)
    fit_f0 = snapshot["templates"]["train_frames"][0]["template"]
    in_ents = list(snapshot["in_db_entities"])
    canon_prompts = [wrap_qa(fit_f0.format(rel=_rel_surface(e["facts"][0]["relation"]), ent=e["label"])) for e in in_ents]
    canon_labels = [str(e["label"]) for e in in_ents]
    print("  [bank] Extracting IN_DB canonical entity keys ...", flush=True)
    b_canon = _extract_full_mlp_u_bank(model, tok, canon_prompts, entities=canon_labels, batch_size=bs)

    # CAL_NULL self-alias pairs (disjoint from IN_DB)
    cn_al = folds["cal_null_alias_pairs"][: (12 if smoke else len(folds["cal_null_alias_pairs"]))]
    cn_canon_p = [x["canon_prompt"] for x in cn_al]
    cn_canon_e = [x["entity"] for x in cn_al]
    cn_alias_p = [x["alias_prompt"] for x in cn_al]
    cn_alias_e = [x["alias"] for x in cn_al]
    b_cn_c = _extract_full_mlp_u_bank(model, tok, cn_canon_p, entities=cn_canon_e, batch_size=bs)
    b_cn_a = _extract_full_mlp_u_bank(model, tok, cn_alias_p, entities=cn_alias_e, batch_size=bs)

    # CAL_OPT & CAL_THRESH key positives (same entities in cal_frames) vs negatives
    cal_f0 = snapshot["templates"]["cal_frames"][0]["template"]
    in_sub = in_ents[: (12 if smoke else 60)]
    cal_in_opt_ents = in_sub[: len(in_sub) // 2]
    cal_in_opt_doms = [str(e["domain"]) for e in cal_in_opt_ents]
    cal_in_opt_p = [wrap_qa(cal_f0.format(rel=_rel_surface(e["facts"][0]["relation"]), ent=e["label"])) for e in cal_in_opt_ents]
    cal_in_thr_p = [wrap_qa(cal_f0.format(rel=_rel_surface(e["facts"][0]["relation"]), ent=e["label"])) for e in in_sub[len(in_sub) // 2 :]]
    cal_neg_opt_ents = folds["cal_null_folds"][1][: (6 if smoke else 12)]
    cal_neg_opt_doms = [str(e["domain"]) for e in cal_neg_opt_ents]
    cal_neg_opt_p = [wrap_qa(cal_f0.format(rel=_rel_surface(snapshot["stored_relations"][0]), ent=e["label"])) for e in cal_neg_opt_ents]
    cal_neg_thr_p = [wrap_qa(cal_f0.format(rel=_rel_surface(snapshot["stored_relations"][0]), ent=e["label"])) for e in folds["cal_null_folds"][2][: (6 if smoke else 12)]]
    b_k_in_opt = _extract_full_mlp_u_bank(model, tok, cal_in_opt_p, batch_size=bs, keep_tokens=True)
    b_k_in_thr = _extract_full_mlp_u_bank(model, tok, cal_in_thr_p, batch_size=bs, keep_tokens=True)
    b_k_neg_opt = _extract_full_mlp_u_bank(model, tok, cal_neg_opt_p, batch_size=bs, keep_tokens=True)
    b_k_neg_thr = _extract_full_mlp_u_bank(model, tok, cal_neg_thr_p, batch_size=bs, keep_tokens=True)

    # EVAL prompt banks (shared across ALL cartridges of this model!)
    all_eval_facts = flatten_facts(snapshot["in_db_entities"])
    if smoke:
        # Take stratified facts across all 3 domains so cross-schema `institutions` is covered in smoke mode
        by_d: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for f in all_eval_facts:
            by_d[f["domain"]].append(f)
        all_eval_facts = [f for d in ("cinema", "literature", "institutions") for f in by_d[d][:16]]
    in_eval_prompts = list(dict.fromkeys(q for f in all_eval_facts for q in (f["eval_qas"][:1] if smoke else f["eval_qas"])))
    in_eval_map = {p: i for i, p in enumerate(in_eval_prompts)}
    if smoke:
        by_da: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for a in alias_tagged:
            by_da[a["domain"]].append(a)
        alias_eval_list = [a for d in ("cinema", "literature", "institutions") for a in by_da[d][:12]]
    else:
        alias_eval_list = list(alias_tagged)
    alias_prompts = [a["prompt"] for a in alias_eval_list]
    alias_map = {a["item_id"]: i for i, a in enumerate(alias_eval_list)}
    ood_eval_prompts, ood_qids = [], []
    eval_frames = [f["template"] for f in snapshot["templates"]["eval_frames"]]
    for e in snapshot["ood_entities"][: (8 if smoke else len(snapshot["ood_entities"]))]:
        rel = snapshot["stored_relations"][0] if e["domain"] == "cinema" else (snapshot["stored_relations"][2] if e["domain"] == "literature" else snapshot["stored_relations"][4])
        for tmpl in eval_frames:
            ood_eval_prompts.append(wrap_qa(tmpl.format(rel=_rel_surface(rel), ent=e["label"])))
            ood_qids.append(e["qid"])
    adv_list = list(adv_subword_ood)[: (12 if smoke else len(adv_subword_ood))]
    adv_prompts = [x["prompt"] for x in adv_list]
    p5_prompts = [it["prompt"] for it in snapshot["pool5_queries"][: (8 if smoke else 60)]]
    p5_map = {p: i for i, p in enumerate(p5_prompts)}
    pr_prompts = [str(x)[:200] for x in bench["L_eval"][: (4 if smoke else 12)]]

    print("  [bank] Extracting EVAL token-level banks (IN/Alias/OOD/Adv/Pool5/Prose) ...", flush=True)
    b_in_ev = _extract_full_mlp_u_bank(model, tok, in_eval_prompts, batch_size=bs, keep_tokens=True)
    b_al_ev = _extract_full_mlp_u_bank(model, tok, alias_prompts, batch_size=bs, keep_tokens=True)
    b_ood_ev = _extract_full_mlp_u_bank(model, tok, ood_eval_prompts, batch_size=bs, keep_tokens=True)
    b_adv_ev = _extract_full_mlp_u_bank(model, tok, adv_prompts, batch_size=bs, keep_tokens=True)
    b_p5_ev = _extract_full_mlp_u_bank(model, tok, p5_prompts, batch_size=bs, keep_tokens=True)
    b_pr_ev = _extract_full_mlp_u_bank(model, tok, pr_prompts, batch_size=bs, keep_tokens=True)

    # Fit ABTT-3 normalizers strictly on CAL_FIT background tokens and precompute key score matrices
    abtt_normers: Dict[int, ABTTNormalizer] = {}
    ent_means: Dict[int, np.ndarray] = {}
    in_canon_keys: Dict[int, np.ndarray] = {}
    key_scores: Dict[str, Dict[str, Dict[int, Dict[str, np.ndarray]]]] = {
        m: {"abtt3": {}, "ent_mean": {}} for m in KEY_MODES
    }
    key_alias_cal: Dict[str, Dict[str, Dict[int, np.ndarray]]] = {
        m: {"pos": {}, "neg": {}} for m in KEY_MODES
    }
    print("  [bank] Precomputing ABTT-3 & ent_mean key scores across all layers x 3 modes ...", flush=True)
    for li in range(n_l):
        k_mat = b_canon["ent_pos"][li]
        in_canon_keys[li] = k_mat
        bg = b_fit["bg_tokens"][li]
        normer = ABTTNormalizer.fit(bg, rank_r=3)
        abtt_normers[li] = normer
        mu_e = k_mat.mean(axis=0).astype(np.float32)
        ent_means[li] = mu_e

        for mode in KEY_MODES:
            for norm_k, nm_obj, em_obj, use_cm in (("abtt3", normer, None, True), ("ent_mean", None, mu_e, False)):
                s_in, m_in, _ = _score_token_bank_cos_max(b_in_ev["tokens_fp16"][li], b_in_ev["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_al, m_al, _ = _score_token_bank_cos_max(b_al_ev["tokens_fp16"][li], b_al_ev["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_oo, m_oo, _ = _score_token_bank_cos_max(b_ood_ev["tokens_fp16"][li], b_ood_ev["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_av, m_av, _ = _score_token_bank_cos_max(b_adv_ev["tokens_fp16"][li], b_adv_ev["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_p5, m_p5, _ = _score_token_bank_cos_max(b_p5_ev["tokens_fp16"][li], b_p5_ev["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_pr, m_pr, _ = _score_token_bank_cos_max(b_pr_ev["tokens_fp16"][li], b_pr_ev["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_cio, m_cio, _ = _score_token_bank_cos_max(b_k_in_opt["tokens_fp16"][li], b_k_in_opt["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_cit, m_cit, _ = _score_token_bank_cos_max(b_k_in_thr["tokens_fp16"][li], b_k_in_thr["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_cno, m_cno, _ = _score_token_bank_cos_max(b_k_neg_opt["tokens_fp16"][li], b_k_neg_opt["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                s_cnt, m_cnt, _ = _score_token_bank_cos_max(b_k_neg_thr["tokens_fp16"][li], b_k_neg_thr["content_masks"], k_mat, mode=mode, normalizer=nm_obj, ent_mean=em_obj, jl_mat=jl_mat, use_content_mask=use_cm)
                key_scores[mode][norm_k][li] = {
                    "in": s_in, "al": s_al, "ood": s_oo, "adv": s_av, "p5": s_p5, "pr": s_pr,
                    "marg_in": m_in, "marg_al": m_al, "marg_ood": m_oo, "marg_adv": m_av, "marg_p5": m_p5, "marg_pr": m_pr,
                    "cal_in_opt": s_cio, "cal_in_thr": s_cit, "cal_neg_opt": s_cno, "cal_neg_thr": s_cnt,
                    "marg_cal_in_opt": m_cio, "marg_cal_neg_opt": m_cno,
                    "marg_cal_in_thr": m_cit, "marg_cal_neg_thr": m_cnt,
                }
            # CAL_NULL self-alias positive vs shifted negative similarity (strictly disjoint from IN_DB!)
            u_c = b_cn_c["ent_pos"][li]
            u_a = b_cn_a["ent_pos"][li]
            u_a_shuf = np.roll(u_a, shift=1, axis=0)
            key_alias_cal[mode]["pos"][li] = _score_pair_cos(u_c, u_a, mode=mode, normalizer=normer, ent_mean=None, jl_mat=jl_mat)
            key_alias_cal[mode]["neg"][li] = _score_pair_cos(u_c, u_a_shuf, mode=mode, normalizer=normer, ent_mean=None, jl_mat=jl_mat)

    # Free heavy token arrays right away (we keep pooled features + precomputed scalar scores!)
    banks = {
        "dim": d,
        "n_in_ents": len(in_ents),
        "grel_fit": {"last": b_fit["last"], "mean": b_fit["mean"]},
        "grel_opt": {"last": b_opt["last"], "mean": b_opt["mean"]},
        "grel_thr": {"last": b_thr["last"], "mean": b_thr["mean"]},
        "grel_y_fit": y_fit,
        "grel_f_fit": f_fit,
        "grel_r_fit": r_fit,
        "grel_y_opt": y_opt,
        "grel_r_opt": r_opt,
        "grel_y_thr": y_thr,
        "grel_r_thr": r_thr,
        "cal_in_opt_doms": cal_in_opt_doms,
        "cal_neg_opt_doms": cal_neg_opt_doms,
        "in_eval": {"last": b_in_ev["last"], "mean": b_in_ev["mean"]},
        "alias": {"last": b_al_ev["last"], "mean": b_al_ev["mean"]},
        "ood": {"last": b_ood_ev["last"], "mean": b_ood_ev["mean"]},
        "adv": {"last": b_adv_ev["last"], "mean": b_adv_ev["mean"]},
        "p5": {"last": b_p5_ev["last"], "mean": b_p5_ev["mean"]},
        "pr": {"last": b_pr_ev["last"], "mean": b_pr_ev["mean"]},
        "in_eval_map": in_eval_map,
        "alias_map": alias_map,
        "p5_map": p5_map,
        "ood_prompts": ood_eval_prompts,
        "ood_qids": ood_qids,
        "in_canon_keys": in_canon_keys,
        "abtt_normers": abtt_normers,
        "key_scores": key_scores,
        "key_alias_cal": key_alias_cal,
    }
    gc.collect()
    return banks, jl_mat


def _run_cross_schema_transfer(
    model_id: str,
    n_layers_total: int,
    write_layers: Sequence[int],
    inst_ungated: Dict[str, Any],
    banks: Dict[str, Any],
    snapshot: Dict[str, Any],
    jl_mat: np.ndarray,
    *,
    seed: int = 7,
) -> Dict[str, Any]:
    """Select `(l_key, l_rel)` strictly from `cinema+literature` CAL & eval zero-shot on `institutions`."""
    l0 = min(int(li) for li in write_layers)
    c_pre = list(range(l0 + 1))
    # Strictly exclude `institutions` entities and relations when selecting `(l_key, l_rel)` on source schemas!
    src_rels = set(snapshot["stored_relations"][:4])  # director, composer, author, publisher
    fit_src_mask = np.array([r in src_rels or r == "__neg__" for r in banks["grel_r_fit"]], dtype=bool)
    opt_src_mask = np.array([r in src_rels or r == "__neg__" for r in banks["grel_r_opt"]], dtype=bool)
    k_in_src_mask = np.array([d in ("cinema", "literature") for d in banks["cal_in_opt_doms"]], dtype=bool)
    k_neg_src_mask = np.array([d in ("cinema", "literature") for d in banks["cal_neg_opt_doms"]], dtype=bool)

    src_k_au: Dict[int, float] = {}
    src_r_au: Dict[int, float] = {}
    y_fit = banks["grel_y_fit"]
    y_opt = banks["grel_y_opt"]
    for li in c_pre:
        k_s = banks["key_scores"]["dedup_fp16"]["abtt3"][li]
        kin_src = k_s["cal_in_opt"][k_in_src_mask] if np.any(k_in_src_mask) else k_s["cal_in_opt"]
        kng_src = k_s["cal_neg_opt"][k_neg_src_mask] if np.any(k_neg_src_mask) else k_s["cal_neg_opt"]
        yk = np.concatenate([np.ones(len(kin_src)), np.zeros(len(kng_src))])
        src_k_au[li] = _safe_auroc(yk, np.concatenate([kin_src, kng_src]))
        # Shift-penalized relation score strictly on source schemas (cinema+literature)
        prb_src = fit_layer_rel_probe(banks["grel_fit"]["last"][li][fit_src_mask], y_fit[fit_src_mask], li, c_reg=0.05, pool_mode="last", seed=seed)
        gf_src = prb_src.predict_norm_logits(banks["grel_fit"]["last"][li][fit_src_mask & (y_fit > 0.5)])
        go_src = prb_src.predict_norm_logits(banks["grel_opt"]["last"][li][opt_src_mask])
        go_src_pos = go_src[y_opt[opt_src_mask] > 0.5]
        dz_src = float(abs(float(gf_src.mean()) - float(go_src_pos.mean()))) if go_src_pos.size else 0.0
        src_r_au[li] = _safe_auroc(y_opt[opt_src_mask], go_src) - 0.02 * dz_src

    l_key_src, l_rel_src = zero_shot_cross_schema_transfer(src_r_au, src_k_au, c_pre, num_layers_total=n_layers_total)

    # Evaluate zero-shot transferred `(l_key_src, l_rel_src)` vs Pinned-Upgraded-1Pass on held-out institutions cartridge
    in_idx = [banks["in_eval_map"][p] for p in inst_ungated["in_db_prompts"] if p in banks["in_eval_map"]]
    al_idx = [banks["alias_map"][a_id] for a_id in inst_ungated["alias_item_ids"] if a_id in banks["alias_map"]]
    in_keep = [i for i, p in enumerate(inst_ungated["in_db_prompts"]) if p in banks["in_eval_map"]]
    al_keep = [i for i, a_id in enumerate(inst_ungated["alias_item_ids"]) if a_id in banks["alias_map"]]
    p5_idx = [banks["p5_map"][p] for p in inst_ungated["pool5_prompts"]]
    y_thr = banks["grel_y_thr"]
    pos_thr = y_thr > 0.5
    neg_thr = ~pos_thr

    def _eval_pair(kl: int, rl: int, mode: str) -> Dict[str, Any]:
        prb = fit_layer_rel_probe(banks["grel_fit"]["last"][rl], y_fit, rl, c_reg=0.05, pool_mode="last", seed=seed)
        ks = banks["key_scores"][mode]["abtt3"][kl]
        mu0 = float(ks["cal_neg_opt"].mean())
        sd0 = max(float(ks["cal_neg_opt"].std()), 1e-6)
        gt = prb.predict_norm_logits(banks["grel_thr"]["last"][rl])
        kp_t = (ks["cal_in_thr"] - mu0) / sd0
        kn_t = (ks["cal_neg_thr"] - mu0) / sd0
        qg = float(np.quantile(gt[pos_thr], 0.05))
        ng95 = float(np.quantile(gt[neg_thr], 0.95))
        tg = ng95 + 0.25 * (qg - ng95) if qg >= ng95 else qg
        qk = float(np.quantile(kp_t, 0.05))
        nk95 = float(np.quantile(kn_t, 0.95))
        tk = nk95 + 0.25 * (qk - nk95) if qk >= nk95 else qk
        m = _eval_gate_metrics(
            g_in=prb.predict_norm_logits(banks["in_eval"]["last"][rl][in_idx]),
            k_in=(ks["in"][in_idx] - mu0) / sd0,
            in_em=np.asarray([inst_ungated["in_db_em"][i] for i in in_keep], dtype=np.float64),
            in_qids=[inst_ungated["in_db_qids"][i] for i in in_keep],
            g_al=prb.predict_norm_logits(banks["alias"]["last"][rl][al_idx]),
            k_al=(ks["al"][al_idx] - mu0) / sd0,
            al_em=np.asarray([inst_ungated["alias_em"][i] for i in al_keep], dtype=np.float64),
            al_same=np.asarray([inst_ungated["alias_same_last_tok"][i] for i in al_keep], dtype=bool),
            g_ood=prb.predict_norm_logits(banks["ood"]["last"][rl]),
            k_ood=(ks["ood"] - mu0) / sd0,
            ood_qids=banks["ood_qids"],
            g_adv=prb.predict_norm_logits(banks["adv"]["last"][rl]),
            k_adv=(ks["adv"] - mu0) / sd0,
            g_p5=prb.predict_norm_logits(banks["p5"]["last"][rl][p5_idx]),
            k_p5=(ks["p5"][p5_idx] - mu0) / sd0,
            p5_dkl=np.asarray(inst_ungated["pool5_dkl"], dtype=np.float64),
            g_pr=prb.predict_norm_logits(banks["pr"]["last"][rl]),
            k_pr=(ks["pr"] - mu0) / sd0,
            bare_pr_nll=inst_ungated["bare_prose_nlls"],
            mnt_pr_nll=inst_ungated["mnt_prose_nlls"],
            pr_toks=inst_ungated["prose_toks"],
            tau_g=tg, tau_k=tk,
        )
        m["l_key"] = int(kl)
        m["l_rel"] = int(rl)
        return _strip_private(m)

    res: Dict[str, Any] = {
        "source_schemas": ["cinema", "literature"],
        "target_schema": "institutions",
        "write_layers": list(write_layers),
        "transferred_l_key": int(l_key_src),
        "transferred_l_rel": int(l_rel_src),
        "by_key_mode": {},
    }
    for mode in KEY_MODES:
        res["by_key_mode"][mode] = {
            "Pinned-Upgraded-1Pass": _eval_pair(l0, l0, mode),
            "ZeroShot-Transferred": _eval_pair(l_key_src, l_rel_src, mode),
        }
    return res


def run_phase2_for_model(
    model_id: str,
    *,
    cache_dir: Path,
    out_dir: Path,
    dtype: str,
    device: str,
    attn_impl: str,
    bands: Sequence[str],
    seeds: Sequence[int],
    include_sliding: bool,
    include_cross_schema: bool,
    n_boot: int,
    smoke: bool,
    skip_existing: bool,
    trust_remote_code: bool = False,
) -> Path:
    tag = _model_tag(model_id)
    out_path = out_dir / (f"smoke_exp21_phase2_gates_{tag}.json" if smoke else f"exp21_phase2_gates_{tag}.json")
    if skip_existing and out_path.exists() and not smoke:
        print(f"[skip] {out_path} already exists.", flush=True)
        return out_path

    t_start = time.time()
    print(f"\n=== EXP21 Phase 2: {model_id} (dtype={dtype}, device={device}, smoke={smoke}) ===", flush=True)
    snap = json.loads((REPO_ROOT / "data" / "wikidata_exp17_snapshot.json").read_text(encoding="utf-8"))
    bench = build_all_benchmarks()
    folds = build_disjoint_cal_folds(snap, bench, n_folds=3, seed=7)
    assert folds["all_clean"] is True

    model, tok = _load_model_exp21(
        model_id, dtype=dtype, device=device, attn_impl=attn_impl, trust_remote_code=trust_remote_code
    )
    n_l = len(get_transformer_layers(model))
    special_ids = get_special_token_ids(tok, model.config.vocab_size)
    adv_subword_ood = _build_adversarial_subword_ood(snap, tok, max_items=(12 if smoke else 72))
    alias_tagged = _tag_alias_last_tok(tok, snap["wiki_alias_items"])

    band_map = resolve_depth_bands(model_id, n_l)
    if model_id == "Qwen/Qwen2.5-1.5B-Instruct" and include_sliding:
        for bk, bl in SLIDING_BANDS_Q15.items():
            band_map[bk] = list(bl)

    # Bare reference stats for prose PPLx & OldWorld validity check
    passages = [str(x)[:200] for x in bench["L_eval"][: (4 if smoke else 12)]]
    bare_pr_nlls, bare_pr_toks = _per_passage_nll_and_toks(model, tok, passages)
    old_facts = flatten_facts(snap["old_world_popular"])[: (8 if smoke else 48)]
    old_preds = _batched_greedy_generate_dispatch(model, tok, [f["eval_qas"][0] for f in old_facts], max_new_tokens=12, batch_size=(8 if smoke else 32))
    bare_old_em = float(np.mean([int(normalize_answer(p) == normalize_answer(f["value"])) for p, f in zip(old_preds, old_facts)]))
    kl_cache = _make_kl_cache(model, tok, bench, max_items=(4 if smoke else 24))
    base_cache: Dict[str, Any] = {}

    # Bare 1-pass causal activation bank (computed ONCE for all cartridges of this model!)
    banks, jl_mat = _build_model_activation_banks(
        model, tok, snap, bench, folds, adv_subword_ood, alias_tagged, smoke=smoke, seed=7
    )

    # Determine cartridge schedule
    schedule: List[Tuple[str, int, str]] = []
    for bn in bands:
        if bn in band_map:
            schedule.append((bn, 7, "all"))
    if model_id == "Qwen/Qwen2.5-1.5B-Instruct" and include_sliding and not smoke:
        for bn in ("band_mid1", "center_mid", "band_mid2"):
            if bn not in [x[0] for x in schedule]:
                schedule.append((bn, 7, "all"))
    if not smoke and model_id in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"):
        for sd in seeds:
            if int(sd) == 7:
                continue
            for bn in ("early_mid", "late_mid"):
                schedule.append((bn, int(sd), "all"))

    runs_out: Dict[str, Any] = {}
    parity_out: Dict[str, Any] = {}
    bus_stress_out: Dict[str, Any] = {}
    for bn, sd, sch in schedule:
        run_key = f"{bn}_s{sd}"
        cart, blob = _get_or_compile_cartridge(
            model, tok, model_id, bn, band_map[bn], sd, snap, bench, special_ids,
            adv_subword_ood, alias_tagged, kl_cache, cache_dir,
            schema=sch, base_cache=base_cache, bare_prose_nlls=bare_pr_nlls,
            bare_prose_toks=bare_pr_toks, bare_old_em=bare_old_em, smoke=smoke,
        )
        ung = blob["ungated_eval"]
        ev = _evaluate_all_gates_for_cartridge(
            model_id, n_l, band_map[bn], ung, banks, jl_mat, smoke=smoke, n_boot=n_boot, seed=sd
        )
        runs_out[run_key] = {
            "band_name": bn,
            "seed": sd,
            "write_layers": ev["write_layers"],
            "l0": ev["l0"],
            "c_pre_size": ev["c_pre_size"],
            "metadata": blob["metadata"],
            "ungated_summary": {
                k: ung[k] for k in (
                    "in_db_em_mean", "in_db_f1_mean", "alias_em_mean",
                    "alias_same_em_mean", "alias_diff_em_mean", "pool5_dkl_mean",
                    "ppl_ratio_ungated", "bare_old_world_em", "mnt_old_world_em",
                    "old_world_retention_valid", "old_world_retention",
                )
            },
            "mean_max_cos_in_audit": ev["mean_max_cos_in_audit"],
            "by_key_mode": ev["by_key_mode"],
        }

        # Live KV-cache parity + 3-level WIKI_MIXED_BUS stress suite on late_mid s7
        if bn == "late_mid" and sd == 7:
            print("  [verify] Live 1-pass KV-cache parity audit ...", flush=True)
            for gname in ("CAL-Select-k1", "JointTapGate-k1"):
                parity_out[gname] = _run_live_kv_cache_parity(
                    model, tok, cart, ev["_live_gates"][gname],
                    ev["_parity_prompts"], ev["_parity_fired"][gname],
                )
                print(f"    parity {gname}: match={parity_out[gname]['decision_match_rate']} causal_u={parity_out[gname]['max_abs_causal_u_diff']} restore={parity_out[gname]['max_abs_restore_diff']}", flush=True)

            print("  [bus] Running 3-Level WIKI_MIXED_BUS stress suite ...", flush=True)
            kl_dec = ev["_cal_select_key_layer"]
            bus_stress_out = _run_mixed_bus_stress_suite(
                model, tok, cart, snap, folds, kl_dec,
                banks["in_canon_keys"][kl_dec], banks["abtt_normers"][kl_dec],
                ev["_live_gates"]["CAL-Select-k1"], ev["_live_gates"]["Pinned-Upgraded-1Pass"],
                smoke=smoke,
            )
        del cart, blob
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cross_schema_out: Dict[str, Any] = {}
    if include_cross_schema and model_id in ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"):
        print("  [cross-schema] Zero-shot transfer (cinema+literature -> institutions) ...", flush=True)
        inst_cart, inst_blob = _get_or_compile_cartridge(
            model, tok, model_id, "late_mid", band_map["late_mid"], 7, snap, bench, special_ids,
            adv_subword_ood, alias_tagged, kl_cache, cache_dir,
            schema="institutions", base_cache=base_cache, bare_prose_nlls=bare_pr_nlls,
            bare_prose_toks=bare_pr_toks, bare_old_em=bare_old_em, smoke=smoke,
        )
        cross_schema_out = _run_cross_schema_transfer(
            model_id, n_l, band_map["late_mid"], inst_blob["ungated_eval"], banks, snap, jl_mat, seed=7
        )
        del inst_cart, inst_blob

    result = {
        "experiment": "exp21_phase2_decoupled_tap_gates",
        "model_id": model_id,
        "model_tag": tag,
        "num_layers": n_l,
        "hidden_size": int(model.config.hidden_size),
        "dtype": dtype,
        "device": device,
        "attn_impl": attn_impl,
        "smoke": bool(smoke),
        "disjoint_cal_audit": {"all_clean": True, "n_cal_null_alias_pairs": len(folds["cal_null_alias_pairs"])},
        "n_adv_subword_ood": len(adv_subword_ood),
        "bare_old_world_em": round(bare_old_em, 4),
        "wall_sec": round(time.time() - t_start, 2),
        "runs": runs_out,
        "live_kv_cache_parity": parity_out,
        "wiki_mixed_bus_3level": bus_stress_out,
        "cross_schema_transfer": cross_schema_out,
    }
    bad = _count_bad_finite(result)
    result["bad_finite"] = bad
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[saved] {out_path} ({out_path.stat().st_size / 1024:.1f} KB, bad_finite={bad}, wall={result['wall_sec']:.1f}s)", flush=True)

    del model, banks
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP21 Phase 2: Decoupled Causal Tap Depths Gate Evaluation")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--bands", nargs="+", default=["early_mid", "late_mid", "deep_late"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[7, 42, 101])
    ap.add_argument("--cache-dir", default="/mnt/storage/tadej/reasoning-core-cache/exp21")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attn-impl", default="sdpa")
    ap.add_argument("--include-sliding", action="store_true", default=True)
    ap.add_argument("--no-sliding", action="store_false", dest="include_sliding")
    ap.add_argument("--include-cross-schema", action="store_true", default=True)
    ap.add_argument("--no-cross-schema", action="store_false", dest="include_cross_schema")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true", default=False)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    for m_id in args.models:
        run_phase2_for_model(
            m_id,
            cache_dir=cache_dir,
            out_dir=out_dir,
            dtype=args.dtype,
            device=args.device,
            attn_impl=args.attn_impl,
            bands=args.bands,
            seeds=args.seeds,
            include_sliding=args.include_sliding,
            include_cross_schema=args.include_cross_schema,
            n_boot=args.n_boot,
            smoke=args.smoke,
            skip_existing=args.skip_existing,
            trust_remote_code=args.trust_remote_code,
        )


if __name__ == "__main__":
    main()
