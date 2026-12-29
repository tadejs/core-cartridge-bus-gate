"""Battery B — Spliced Backbone + Synthetic DB + Two-Axis Multiplicative Uncertainty (BLB v3).

Implements BLB Theory v3 Operators 3 & 4 with full Carbon Red-Team hardening:
  - Special/EOS token masking (`<|im_end|>`, `<|endoftext|>`, `eos`, `pad`, etc.) for
    `vocab_margin`, `H_out`, `top1_id`, and Core-routed Platt `p_conf`.
  - CoreOutputCache & cache_core_outputs(): single-pass M_core caching (`p_core`,
    EOS-masked `core_vocab_margin`, and Axis-1 features).
  - compute_splice_features(..., scale=1.0): 1-pass spliced feature extraction (`g_top1`,
    `delta_kl`, metadata-free `s_key`, EOS-masked `vocab_margin`, EOS-masked `H_out`),
    supporting real `scale=0.0` forward scoring for bare toggle stages (zero hardcoding!).
  - Axis1Gate (`q_DB`): Format-balanced DB-requirement probe on L06,L10,L14,L18
    (`attn + mlp_out`) with PCA (`min(64, N-1)`) + stronger L2 regularization.
  - Axis2Gate (`c_DB = Gate2A * Gate2B`): Conjunctive multiplicative Cartridge-Support Confidence:
      Gate 2A (Cartridge Provenance): `(g_top1, delta_kl, s_key)` + CAL-calibrated `g_top1_floor`
      Gate 2B (Decisive Resolution):  `(vocab_margin, -H_out)` (EOS-masked)
    Unified abstention score: `U(x) = q_DB(x) * (1 - c_DB(x))`, abstain iff `q_DB >= tau_q` and `c_DB < tau_c`.
  - PlattCalibrator: 2-param `sigmoid(a * vocab_margin + b)` fitted strictly on CAL answered
    items using `M_core` EOS-masked margin for Core-routed items and spliced EOS-masked margin
    for DB-routed items.
  - SplicedModel & query_with_uncertainty(..., cot_bus='auto'): Zero-Oracle CoT-BUS that
    parses ONLY `prompt` (zero caller `entity`, `relation`, or `atomic_candidates`).
"""
from __future__ import annotations

import inspect
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .benchmarks import (
    MCQItem,
    build_cot_bus_prompt,
    build_known_ent_cal_neg_anchors,
    detect_repetition_loop,
    evaluate_mcq,
    score_choices_logprob,
    wrap_qa,
)
from .env import get_model_device, get_model_dims, get_transformer_layers
from .operators import DBCartridge, transplant_db


DEFAULT_AXIS1_LAYERS: Tuple[int, ...] = (6, 10, 14, 18)

_COMMON_SPECIAL_TOKEN_STRS: Tuple[str, ...] = (
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<|end_of_text|>",
    "<|begin_of_text|>",
    "<end_of_turn>",
    "<start_of_turn>",
    "<eos>",
    "<bos>",
    "<pad>",
    "<unk>",
    "</s>",
    "<s>",
    "<|end|>",
)

_NON_ENTITY_CAPITALIZED: frozenset[str] = frozenset({
    "what", "which", "who", "where", "when", "why", "how", "does", "do", "did",
    "is", "are", "was", "were", "can", "could", "would", "should", "will",
    "according", "in", "on", "at", "to", "from", "by", "for", "of", "the",
    "a", "an", "note", "question", "answer", "fact", "rule", "suppose", "if",
    "every", "all", "cities", "city", "anything", "reply", "yes", "no",
})


def _make_logreg(*, alpha: float = 1.0, max_iter: int = 500, class_weight: Optional[str] = None) -> LogisticRegression:
    """Portable LogisticRegression constructor across scikit-learn >=1.10 (alpha) and <1.10 (C)."""
    params = inspect.signature(LogisticRegression.__init__).parameters
    kwargs: Dict[str, Any] = {"max_iter": max_iter}
    if class_weight is not None:
        kwargs["class_weight"] = class_weight
    if "alpha" in params:
        kwargs["alpha"] = float(alpha)
    else:
        kwargs["C"] = 1.0 / max(float(alpha), 1e-6)
    return LogisticRegression(**kwargs)


def _resolve_axis1_layers(model: Any, layers: Sequence[int]) -> List[int]:
    n_layers = get_model_dims(model)["num_layers"]
    valid = [int(li) for li in layers if 0 <= int(li) < n_layers]
    if not valid:
        valid = [max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in (0.25, 0.42, 0.58, 0.75)]
    return sorted(set(valid))


def get_special_token_ids(tokenizer: Any, vocab_size: Optional[int] = None) -> List[int]:
    """Collect special/EOS/pad token IDs (<|im_end|>, <|endoftext|>, eos, pad, etc.) for logit masking."""
    ids: set[int] = set()

    def _add(val: Any) -> None:
        if val is None:
            return
        if isinstance(val, (list, tuple, set)):
            for item in val:
                _add(item)
            return
        try:
            tid = int(val)
            if tid >= 0:
                ids.add(tid)
        except (TypeError, ValueError):
            pass

    for attr in ("eos_token_id", "pad_token_id", "bos_token_id", "unk_token_id", "all_special_ids"):
        _add(getattr(tokenizer, attr, None))

    conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    get_vocab = getattr(tokenizer, "get_vocab", None)
    vocab_map = get_vocab() if callable(get_vocab) else None
    if vocab_map is None and isinstance(getattr(tokenizer, "_word_to_id", None), dict):
        vocab_map = tokenizer._word_to_id

    for tok_s in _COMMON_SPECIAL_TOKEN_STRS:
        if isinstance(vocab_map, dict) and tok_s in vocab_map:
            _add(vocab_map[tok_s])
        elif callable(conv):
            try:
                tid = conv(tok_s)
                unk = getattr(tokenizer, "unk_token_id", None)
                if tid is not None and tid != unk:
                    _add(tid)
            except Exception:
                pass

    if vocab_size is not None:
        valid = sorted(t for t in ids if 0 <= t < int(vocab_size))
        if len(valid) >= int(vocab_size) - 2:
            return []
        return valid
    return sorted(ids)


def compute_masked_margin_and_entropy(
    logits_1d: torch.Tensor,
    special_ids: Sequence[int],
) -> Tuple[float, float, int]:
    """Compute EOS/special-masked (vocab_margin, H_out, top1_id) from a 1D logit vector."""
    masked = logits_1d.detach().float().clone()
    vsize = int(masked.shape[-1])
    valid_ids = [int(t) for t in special_ids if 0 <= int(t) < vsize]
    if valid_ids and len(valid_ids) < vsize - 2:
        idx_t = torch.tensor(valid_ids, dtype=torch.long, device=masked.device)
        masked.index_fill_(0, idx_t, float("-inf"))

    top2 = torch.topk(masked, k=min(2, vsize))
    top1_id = int(top2.indices[0].item())
    margin = float((top2.values[0] - top2.values[1]).item()) if top2.values.numel() >= 2 else 0.0

    probs = F.softmax(masked, dim=-1)
    log_probs = F.log_softmax(masked, dim=-1)
    terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
    h_out = float((-terms.sum()).item())
    return margin, h_out, top1_id


def compute_masked_margin_from_probs(
    probs_2d: np.ndarray,
    special_ids: Sequence[int],
) -> np.ndarray:
    """Compute EOS/special-masked top1-top2 log-prob margin from a 2D probability array (N, V)."""
    if probs_2d.size == 0:
        return np.zeros((0,), dtype=np.float32)
    p = np.array(probs_2d, dtype=np.float64, copy=True)
    vsize = p.shape[-1]
    valid_ids = [int(t) for t in special_ids if 0 <= int(t) < vsize]
    if valid_ids and len(valid_ids) < vsize - 2:
        p[:, valid_ids] = -1.0
    top2 = np.partition(p, -2, axis=-1)[:, -2:]
    p2 = np.maximum(top2[:, 0], 1e-12)
    p1 = np.maximum(top2[:, 1], 1e-12)
    return (np.log(p1) - np.log(p2)).astype(np.float32)


@dataclass
class CoreOutputCache:
    prompts: List[str]
    axis1_layers: List[int]
    core_probs: np.ndarray  # (N, V) float32
    axis1_feats: np.ndarray  # (N, len(axis1_layers) * 2 * d) float32
    core_vocab_margin: Optional[np.ndarray] = None  # (N,) float32 EOS-masked M_core vocab margin
    special_token_ids: Tuple[int, ...] = ()


@torch.no_grad()
def cache_core_outputs(
    core_model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    axis1_layers: Sequence[int] = DEFAULT_AXIS1_LAYERS,
    batch_size: int = 16,
) -> CoreOutputCache:
    """Single-pass M_core caching helper computing p_core(.|x), EOS-masked core_vocab_margin, and Axis-1 features."""
    layers_sorted = _resolve_axis1_layers(core_model, axis1_layers)
    all_layers = get_transformer_layers(core_model)
    dev = get_model_device(core_model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    probs_list: List[np.ndarray] = []
    feats_list: List[np.ndarray] = []
    margins_list: List[float] = []
    special_ids: Optional[List[int]] = None

    for st in range(0, len(seqs), batch_size):
        batch = seqs[st : st + batch_size]
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(batch), mlen), dtype=torch.long)
        lens: List[int] = []
        for bi, s in enumerate(batch):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
            lens.append(len(s))

        buf_attn: Dict[int, torch.Tensor] = {}
        buf_mlp: Dict[int, torch.Tensor] = {}
        handles = []
        for li in layers_sorted:
            layer = all_layers[li]

            def _ha(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf_attn[idx] = t.detach().float()

            def _hm(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf_mlp[idx] = t.detach().float()

            handles.append(layer.self_attn.register_forward_hook(_ha))
            handles.append(layer.mlp.register_forward_hook(_hm))

        try:
            logits = core_model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev)).logits
        finally:
            for h in handles:
                h.remove()

        if special_ids is None:
            special_ids = get_special_token_ids(tokenizer, vocab_size=int(logits.shape[-1]))

        logits_dev = logits.device
        b_idx = torch.arange(len(batch), device=logits_dev)
        t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=logits_dev)
        last_logits = logits[b_idx, t_idx, :].float()
        probs_list.append(F.softmax(last_logits, dim=-1).cpu().numpy().astype(np.float32))
        for bi in range(len(batch)):
            m_val, _, _ = compute_masked_margin_and_entropy(last_logits[bi], special_ids)
            margins_list.append(m_val)

        per_layer_f = []
        for li in layers_sorted:
            a_t = buf_attn[li]
            m_t = buf_mlp[li]
            ba = torch.arange(len(batch), device=a_t.device)
            ta = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=a_t.device)
            bm = torch.arange(len(batch), device=m_t.device)
            tm = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=m_t.device)
            a_vec = a_t[ba, ta, :].cpu()
            m_vec = m_t[bm, tm, :].cpu()
            per_layer_f.append(torch.cat([a_vec, m_vec], dim=-1))
        feats_list.append(torch.cat(per_layer_f, dim=-1).numpy().astype(np.float32))

    return CoreOutputCache(
        prompts=list(prompts),
        axis1_layers=layers_sorted,
        core_probs=np.concatenate(probs_list, axis=0) if probs_list else np.zeros((0, 0), dtype=np.float32),
        axis1_feats=np.concatenate(feats_list, axis=0) if feats_list else np.zeros((0, 0), dtype=np.float32),
        core_vocab_margin=np.array(margins_list, dtype=np.float32),
        special_token_ids=tuple(special_ids or ()),
    )


@torch.no_grad()
def compute_splice_features(
    model: Any,
    tokenizer: Any,
    cartridge: DBCartridge,
    prompts: Sequence[str],
    core_cache: CoreOutputCache,
    *,
    attach_cartridge: bool = True,
    scale: float = 1.0,
    batch_size: int = 16,
    return_composed_rel_write: Optional[bool] = None,
    eps: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """Compute g_top1, delta_kl, metadata-free s_key, EOS-masked vocab_margin & H_out in 1 pass/prompt.

    When `scale == 0.0`, runs a real forward pass on bare `model` (zero weight delta, `s_key=0.0`)
    so bare toggle stages are scored identically through the full forward pipeline without hardcoding.
    """
    assert len(prompts) == len(core_cache.prompts), "Prompt list must match core_cache length."
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    db_layers = sorted(cartridge.layers)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    eff_scale = float(scale)
    eps_f = float(eps)

    K_train_map: Dict[int, torch.Tensor] = {}
    a_mean_map: Dict[int, torch.Tensor] = {}
    delta_map: Dict[int, torch.Tensor] = {}
    aux_delta_map: Dict[int, Dict[str, torch.Tensor]] = {}
    k_raw = cartridge.metadata.get("K_train") or {}
    m_raw = cartridge.metadata.get("a_anchor_mean") or {}
    do_rw = (
        bool(cartridge.metadata.get("index_free") or not k_raw)
        if return_composed_rel_write is None
        else bool(return_composed_rel_write)
    )
    for li in db_layers:
        ldev = all_layers[li].mlp.down_proj.weight.device
        delta_map[li] = eff_scale * torch.as_tensor(cartridge.deltas[li], dtype=torch.float32, device=ldev)
        if li in k_raw:
            K_train_map[li] = torch.as_tensor(k_raw[li], dtype=torch.float32, device=ldev)
        if li in m_raw:
            a_mean_map[li] = torch.as_tensor(m_raw[li], dtype=torch.float32, device=ldev)
        if do_rw:
            pmap = cartridge.proj_deltas.get(li, {}) if cartridge.proj_deltas else {}
            for pr in ("gate_proj", "up_proj"):
                if pr in pmap and hasattr(all_layers[li].mlp, pr):
                    pdev = getattr(all_layers[li].mlp, pr).weight.device
                    aux_delta_map.setdefault(li, {})[pr] = eff_scale * torch.as_tensor(
                        pmap[pr], dtype=torch.float32, device=pdev
                    )

    use_mlp_u = False
    if db_layers:
        d_model = int(all_layers[db_layers[0]].mlp.down_proj.weight.shape[0])
        d_ff = int(all_layers[db_layers[0]].mlp.down_proj.weight.shape[1])
        use_mlp_u = (cartridge.metadata.get("key_space") == "mlp_u") or any(
            K_train_map[li].shape[0] == d_model and d_model != d_ff for li in K_train_map
        )

    seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    g_top1_list: List[float] = []
    delta_kl_list: List[float] = []
    s_key_list: List[float] = []
    rw_last_list: List[float] = []
    rw_max_list: List[float] = []
    rw_mean_list: List[float] = []
    vocab_margin_list: List[float] = []
    h_out_list: List[float] = []
    top1_id_list: List[int] = []
    special_ids: Optional[List[int]] = list(core_cache.special_token_ids) if core_cache.special_token_ids else None

    def _run_batches() -> None:
        nonlocal special_ids
        idx_offset = 0
        for st in range(0, len(seqs), batch_size):
            batch = seqs[st : st + batch_size]
            mlen = max(len(s) for s in batch)
            in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(batch), mlen), dtype=torch.long)
            lens: List[int] = []
            for bi, s in enumerate(batch):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1
                lens.append(len(s))

            act_buf: Dict[int, torch.Tensor] = {}
            u_buf: Dict[int, torch.Tensor] = {}
            g0_buf: Dict[int, torch.Tensor] = {}
            u0_buf: Dict[int, torch.Tensor] = {}
            rw_buf: Dict[int, torch.Tensor] = {}
            handles = []
            for li in db_layers:
                mlp_mod = all_layers[li].mlp
                aux_map = aux_delta_map.get(li, {})
                has_g_or_u = bool(aux_map)

                if do_rw and eff_scale != 0.0 and has_g_or_u:
                    for pr_name in ("gate_proj", "up_proj"):
                        if not hasattr(mlp_mod, pr_name):
                            continue
                        D_aux = aux_map.get(pr_name)
                        t_buf = g0_buf if pr_name == "gate_proj" else u0_buf

                        def _cap_gu(
                            _m: Any,
                            inp: Tuple[Any, ...],
                            out: torch.Tensor,
                            idx: int = li,
                            D_t: Optional[torch.Tensor] = D_aux,
                            buf: Dict[int, torch.Tensor] = t_buf,
                        ) -> None:
                            out_f = out.detach().float()
                            if D_t is not None:
                                # Inside transplant_db, weights are (W + ΔW); subtract ΔW @ h to recover bare g0/u0.
                                x = inp[0].detach().float()
                                buf[idx] = out_f - (x @ D_t.T)
                            else:
                                buf[idx] = out_f

                        handles.append(getattr(mlp_mod, pr_name).register_forward_hook(_cap_gu))

                def _pre(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    act_buf[idx] = inp[0].detach().float()
                handles.append(mlp_mod.down_proj.register_forward_pre_hook(_pre))

                if do_rw and eff_scale != 0.0:
                    D_d = delta_map[li]
                    down_mod = mlp_mod.down_proj

                    def _post_d(
                        _m: Any,
                        inp: Tuple[Any, ...],
                        out: torch.Tensor,
                        idx: int = li,
                        D_t: torch.Tensor = D_d,
                        dm: Any = down_mod,
                        need_da: bool = has_g_or_u,
                    ) -> None:
                        a_patch = inp[0].detach().float()
                        y_patch = out.detach().float()
                        if need_da and idx in g0_buf and idx in u0_buf:
                            a0 = F.silu(g0_buf[idx]) * u0_buf[idx]
                            da = a_patch - a0
                            # Exact inside transplant_db where down_proj.weight = W_down + ΔW_down:
                            # dy_local = (W + ΔW) @ da + ΔW @ a0 = y_patch - W @ a0
                            dy_local = F.linear(da.to(dtype=dm.weight.dtype), dm.weight).float() + (a0 @ D_t.T)
                            y_base_local = y_patch - dy_local
                        else:
                            dy_local = a_patch @ D_t.T
                            y_base_local = y_patch - dy_local
                        rw_buf[idx] = (
                            torch.linalg.norm(dy_local, dim=-1)
                            / (torch.linalg.norm(y_base_local, dim=-1) + eps_f)
                        ).cpu()

                    handles.append(down_mod.register_forward_hook(_post_d))

                if use_mlp_u and hasattr(mlp_mod, "up_proj"):
                    def _pre_u(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                        u_buf[idx] = inp[0].detach().float()
                    handles.append(mlp_mod.up_proj.register_forward_pre_hook(_pre_u))
                elif use_mlp_u:
                    def _pre_u_mlp(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                        u_buf[idx] = inp[0].detach().float()
                    handles.append(mlp_mod.register_forward_pre_hook(_pre_u_mlp))

            try:
                logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev)).logits
            finally:
                for h in handles:
                    h.remove()

            if special_ids is None:
                special_ids = get_special_token_ids(tokenizer, vocab_size=int(logits.shape[-1]))

            for bi, slen in enumerate(lens):
                p_idx = idx_offset + bi
                l_vec = logits[bi, slen - 1, :].float()
                margin, h_out, y1 = compute_masked_margin_and_entropy(l_vec, special_ids)

                p_sp = F.softmax(l_vec, dim=-1).clamp(min=1e-12)
                log_p_sp = torch.log(p_sp)

                p_core = torch.from_numpy(core_cache.core_probs[p_idx]).to(l_vec.device, dtype=torch.float32).clamp(min=1e-12)
                log_p_core = torch.log(p_core)

                # Cartridge log-prob lift on top-1 content token y1 and full-vocab KL divergence
                g_top1 = float((log_p_sp[y1] - log_p_core[y1]).item())
                d_kl = float(torch.sum(p_sp * (log_p_sp - log_p_core)).item())

                # Metadata-free s_key: max over positions t of mean over db_layers of
                # max_m cos_+(a_t - a_anchor_mean, k_m - a_anchor_mean) * ||(scale * Delta W_down) a_t||_2
                layer_pos_scores: List[torch.Tensor] = []
                rw_layers: List[torch.Tensor] = []
                if eff_scale != 0.0:
                    for li in db_layers:
                        if do_rw and li in rw_buf:
                            rw_layers.append(rw_buf[li][bi, :slen])
                        a_t = act_buf[li][bi, :slen, :]  # (T, d_ff)
                        if li in K_train_map and K_train_map[li].shape[1] > 0:
                            K_m = K_train_map[li]  # (key_dim, N_facts)
                            if li in u_buf and K_m.shape[0] == u_buf[li].shape[-1]:
                                k_vec = u_buf[li][bi, :slen, :]  # (T, d_model)
                            else:
                                k_vec = a_t  # (T, d_ff)
                            a_mean = a_mean_map.get(li)
                            if a_mean is None or a_mean.shape[0] != k_vec.shape[-1]:
                                a_mean = torch.zeros(k_vec.shape[-1], dtype=torch.float32, device=k_vec.device)
                            da = k_vec - a_mean.unsqueeze(0)  # (T, key_dim)
                            dK = K_m - a_mean.unsqueeze(1)  # (key_dim, N_facts)
                            da_n = da / torch.linalg.norm(da, dim=-1, keepdim=True).clamp(min=1e-8)
                            dK_n = dK / torch.linalg.norm(dK, dim=0, keepdim=True).clamp(min=1e-8)
                            cos_mat = torch.clamp(da_n @ dK_n, min=0.0)  # (T, N_facts)
                            max_cos = cos_mat.max(dim=-1).values  # (T,)
                            write_norm = torch.linalg.norm(a_t @ delta_map[li].T, dim=-1)  # (T,)
                            layer_pos_scores.append((max_cos * write_norm).cpu())
                if layer_pos_scores:
                    mean_layers = torch.stack(layer_pos_scores, dim=0).mean(dim=0)
                    s_key = float(mean_layers.max().item())
                else:
                    s_key = 0.0

                if do_rw:
                    if rw_layers:
                        r_mean_l = torch.stack(rw_layers, dim=0).mean(dim=0)
                        rw_last_list.append(float(r_mean_l[-1].item()))
                        rw_max_list.append(float(r_mean_l.max().item()))
                        rw_mean_list.append(float(r_mean_l.mean().item()))
                    else:
                        rw_last_list.append(0.0)
                        rw_max_list.append(0.0)
                        rw_mean_list.append(0.0)

                g_top1_list.append(g_top1)
                delta_kl_list.append(d_kl)
                s_key_list.append(s_key)
                vocab_margin_list.append(margin)
                h_out_list.append(h_out)
                top1_id_list.append(y1)
            idx_offset += len(batch)

    if attach_cartridge and eff_scale != 0.0:
        with transplant_db(model, cartridge, scale=eff_scale):
            _run_batches()
    else:
        _run_batches()

    out_dict: Dict[str, np.ndarray] = {
        "g_top1": np.array(g_top1_list, dtype=np.float32),
        "delta_kl": np.array(delta_kl_list, dtype=np.float32),
        "s_key": np.array(s_key_list, dtype=np.float32),
        "vocab_margin": np.array(vocab_margin_list, dtype=np.float32),
        "H_out": np.array(h_out_list, dtype=np.float32),
        "top1_id": np.array(top1_id_list, dtype=np.int64),
    }
    if do_rw:
        out_dict["rel_write_last"] = np.array(rw_last_list, dtype=np.float32)
        out_dict["rel_write_max"] = np.array(rw_max_list, dtype=np.float32)
        out_dict["rel_write_mean"] = np.array(rw_mean_list, dtype=np.float32)
    return out_dict


@dataclass
class Axis1Gate:
    layers: List[int]
    scaler: StandardScaler
    clf: LogisticRegression
    train_auroc: float = 0.0
    pca: Optional[PCA] = None

    def predict(self, feats: np.ndarray) -> np.ndarray:
        z = self.scaler.transform(feats)
        if self.pca is not None:
            z = self.pca.transform(z)
        return self.clf.predict_proba(z)[:, 1].astype(np.float32)


@dataclass
class Axis2Gate:
    scaler_2a: StandardScaler
    clf_2a: LogisticRegression
    scaler_2b: StandardScaler
    clf_2b: LogisticRegression
    g_top1_floor: Optional[float] = None
    index_free: bool = False
    rel_write_floor: Optional[float] = None
    use_log_rel_write: bool = False

    def predict_from_features(
        self,
        feats: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.index_free:
            return self.predict_components(
                feats["g_top1"],
                feats["delta_kl"],
                feats["s_key"],
                feats["vocab_margin"],
                feats["H_out"],
            )
        rw_last = np.asarray(feats["rel_write_last"], dtype=np.float64)
        rw_max = np.asarray(feats["rel_write_max"], dtype=np.float64)
        if self.use_log_rel_write:
            rw_last_f = np.log(np.maximum(rw_last, 0.0) + 1e-4)
            rw_max_f = np.log(np.maximum(rw_max, 0.0) + 1e-4)
        else:
            rw_last_f = rw_last
            rw_max_f = rw_max
        x_2a = np.stack([feats["g_top1"], feats["delta_kl"], rw_last_f, rw_max_f], axis=-1).astype(np.float64)
        x_2b = np.stack([feats["vocab_margin"], -feats["H_out"]], axis=-1).astype(np.float64)
        p_2a = self.clf_2a.predict_proba(self.scaler_2a.transform(x_2a))[:, 1].astype(np.float32)
        if self.g_top1_floor is not None:
            p_2a = np.where(np.asarray(feats["g_top1"]) >= float(self.g_top1_floor), p_2a, np.minimum(p_2a, 0.25))
        if self.rel_write_floor is not None:
            p_2a = np.where(rw_max >= float(self.rel_write_floor), p_2a, np.minimum(p_2a, 0.05))
        p_2b = self.clf_2b.predict_proba(self.scaler_2b.transform(x_2b))[:, 1].astype(np.float32)
        return p_2a, p_2b, (p_2a * p_2b).astype(np.float32)

    def predict_components(
        self,
        g_top1: np.ndarray,
        delta_kl: np.ndarray,
        s_key: np.ndarray,
        vocab_margin: np.ndarray,
        H_out: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_2a = np.stack([g_top1, delta_kl, s_key], axis=-1).astype(np.float64)
        x_2b = np.stack([vocab_margin, -H_out], axis=-1).astype(np.float64)
        p_2a = self.clf_2a.predict_proba(self.scaler_2a.transform(x_2a))[:, 1].astype(np.float32)
        if self.g_top1_floor is not None:
            p_2a = np.where(np.asarray(g_top1) >= float(self.g_top1_floor), p_2a, np.minimum(p_2a, 0.25))
        p_2b = self.clf_2b.predict_proba(self.scaler_2b.transform(x_2b))[:, 1].astype(np.float32)
        c_db = (p_2a * p_2b).astype(np.float32)
        return p_2a, p_2b, c_db


@dataclass
class PlattCalibrator:
    a: float
    b: float

    def predict(self, vocab_margin: np.ndarray) -> np.ndarray:
        z = np.clip(self.a * np.asarray(vocab_margin, dtype=np.float64) + self.b, -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def fit_axis1_gate(
    core_model: Any,
    tokenizer: Any,
    bench: Dict[str, Any],
    *,
    axis1_layers: Sequence[int] = DEFAULT_AXIS1_LAYERS,
    pos_cache: Optional[CoreOutputCache] = None,
    neg_cache: Optional[CoreOutputCache] = None,
    format_balanced: bool = True,
    use_pca: bool = True,
    pca_dim: int = 64,
    reg_alpha: float = 16.0,
) -> Axis1Gate:
    """Fit format-balanced Axis 1 (`q_DB`) on M_core with PCA (`min(64, N-1)`) + strong L2 regularization.

    Positive = F_cal U F_nonce_cal (U AXIS1_FORMAT_BALANCED_CAL['positive'] when format_balanced=True)
    Negative = R_cal U C_cons_cal  (U AXIS1_FORMAT_BALANCED_CAL['negative'] when format_balanced=True)
    """
    from sklearn.metrics import roc_auc_score

    pos_prompts = [it.prompt for it in bench["F_cal"]] + [it.prompt for it in bench["F_nonce_cal"]]
    neg_prompts = [it.prompt for it in bench["R_cal"]] + [it.prompt for it in bench["C_cons_cal"]]
    if format_balanced and "AXIS1_FORMAT_BALANCED_CAL" in bench:
        fb = bench["AXIS1_FORMAT_BALANCED_CAL"]
        pos_prompts = pos_prompts + [it.prompt for it in fb.get("positive", [])]
        neg_prompts = neg_prompts + [it.prompt for it in fb.get("negative", [])]

    if pos_cache is None:
        pos_cache = cache_core_outputs(core_model, tokenizer, pos_prompts, axis1_layers=axis1_layers)
    if neg_cache is None:
        neg_cache = cache_core_outputs(core_model, tokenizer, neg_prompts, axis1_layers=axis1_layers)

    X = np.concatenate([pos_cache.axis1_feats, neg_cache.axis1_feats], axis=0)
    y = np.concatenate([np.ones(len(pos_cache.prompts)), np.zeros(len(neg_cache.prompts))])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    pca: Optional[PCA] = None
    X_fit = Xs
    if use_pca:
        n_comp = min(int(pca_dim), int(Xs.shape[0]) - 1, int(Xs.shape[1]))
        if n_comp >= 1:
            pca = PCA(n_components=n_comp, random_state=0)
            X_fit = pca.fit_transform(Xs)

    clf = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf.fit(X_fit, y)
    auroc = float(roc_auc_score(y, clf.predict_proba(X_fit)[:, 1]))
    return Axis1Gate(layers=list(pos_cache.axis1_layers), scaler=scaler, clf=clf, train_auroc=auroc, pca=pca)


def calibrate_g_top1_floor_on_cal(
    pos_g_top1: np.ndarray,
    neg_g_top1: np.ndarray,
    *,
    min_floor: float = 0.25,
) -> float:
    """Calibrate Gate 2A's minimum `g_top1_floor` strictly on CAL by maximizing balanced accuracy.

    When multiple thresholds tie for peak balanced accuracy (e.g. a clean separation gap), selects
    the midpoint of the optimal interval. Enforces a floor of `min_floor` whenever positives exceed it.
    """
    pos = np.asarray(pos_g_top1, dtype=np.float64).reshape(-1)
    neg = np.asarray(neg_g_top1, dtype=np.float64).reshape(-1)
    if pos.size == 0 or neg.size == 0:
        return float(min_floor)

    vals = np.unique(np.concatenate([pos, neg]))
    if vals.size < 2:
        return float(max(0.0, vals[0]))
    cands = 0.5 * (vals[:-1] + vals[1:])

    best_score = -1.0
    best_cands: List[float] = []
    for t in cands:
        tpr = float(np.mean(pos >= t))
        tnr = float(np.mean(neg < t))
        bal_acc = 0.5 * (tpr + tnr)
        if bal_acc > best_score + 1e-12:
            best_score = bal_acc
            best_cands = [float(t)]
        elif abs(bal_acc - best_score) <= 1e-12:
            best_cands.append(float(t))

    thresh = 0.5 * (min(best_cands) + max(best_cands))
    if float(np.max(pos)) > float(min_floor):
        thresh = max(float(min_floor), thresh)
    else:
        thresh = max(0.0, thresh)
    return float(thresh)


def build_in_db_cal_prompts(facts: Sequence[Any], *, use_cal_qa: bool = True) -> Tuple[List[str], List[str]]:
    """Build strictly disjoint IN_DB calibration prompts (preferring `cal_qa_prompts` from the 3-way split)."""
    prompts: List[str] = []
    values: List[str] = []
    for f in facts:
        cal_qas = getattr(f, "cal_qa_prompts", ()) or ()
        if use_cal_qa and cal_qas:
            for qp in cal_qas:
                prompts.append(qp)
                values.append(f.value)
        elif f.relation == "league":
            prompts.append(f"The league of {f.entity} is")
            values.append(f.value)
            prompts.append(f"Records list {f.entity} under the")
            values.append(f.value)
        else:
            prompts.append(f"The banner color of {f.entity} is")
            values.append(f.value)
            prompts.append(f"{f.entity} flies a")
            values.append(f.value)
    return prompts, values


def fit_axis2_gate(
    core_model: Any,
    tokenizer: Any,
    cartridge: DBCartridge,
    in_db_facts: Sequence[Any],
    cal_null_anchors: Sequence[str],
    f_cal_items: Sequence[MCQItem],
    *,
    known_ent_neg_anchors: Optional[Sequence[str]] = None,
    g_top1_floor: Optional[float] = None,
    calibrate_g_top1_floor: bool = True,
    reg_alpha: float = 2.0,
    index_free: bool = False,
    use_log_rel_write: bool = True,
    rel_write_floor: Optional[float] = None,
) -> Tuple[Axis2Gate, Dict[str, Any]]:
    """Fit conjunctive Axis 2 (`c_DB = Gate2A * Gate2B`) strictly on CAL with CAL-calibrated `g_top1_floor`."""
    in_db_prompts, in_db_vals = build_in_db_cal_prompts(in_db_facts)
    null_prompts = list(cal_null_anchors)
    f_prompts = [it.prompt for it in f_cal_items]
    known_neg_prompts = list(known_ent_neg_anchors) if known_ent_neg_anchors else []

    all_cal_prompts = in_db_prompts + null_prompts + f_prompts + known_neg_prompts
    cache_cal = cache_core_outputs(core_model, tokenizer, all_cal_prompts)
    feats = compute_splice_features(
        core_model,
        tokenizer,
        cartridge,
        all_cal_prompts,
        cache_cal,
        attach_cartridge=True,
        return_composed_rel_write=True if index_free else None,
    )

    n_in = len(in_db_prompts)
    n_null = len(null_prompts)
    n_f = len(f_prompts)
    n_kn = len(known_neg_prompts)

    # Gate 2A: Cartridge Provenance -> IN_DB_cal vs (CAL_NULL + F_cal + known_ent_neg)
    y_2a = np.concatenate([np.ones(n_in), np.zeros(n_null + n_f + n_kn)])
    resolved_rw_floor: Optional[float] = rel_write_floor
    if index_free:
        rw_last = np.asarray(feats["rel_write_last"], dtype=np.float64)
        rw_max = np.asarray(feats["rel_write_max"], dtype=np.float64)
        if use_log_rel_write:
            rw_last_f = np.log(np.maximum(rw_last, 0.0) + 1e-4)
            rw_max_f = np.log(np.maximum(rw_max, 0.0) + 1e-4)
        else:
            rw_last_f = rw_last
            rw_max_f = rw_max
        X_2a = np.stack([feats["g_top1"], feats["delta_kl"], rw_last_f, rw_max_f], axis=-1).astype(np.float64)
        if resolved_rw_floor is None and calibrate_g_top1_floor:
            resolved_rw_floor = calibrate_g_top1_floor_on_cal(
                rw_max[:n_in],
                rw_max[n_in:],
                min_floor=1e-3,
            )
    else:
        X_2a = np.stack([feats["g_top1"], feats["delta_kl"], feats["s_key"]], axis=-1).astype(np.float64)
    sc_2a = StandardScaler()
    clf_2a = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf_2a.fit(sc_2a.fit_transform(X_2a), y_2a)

    # Calibrate g_top1_floor strictly on CAL when not explicitly overridden
    resolved_floor = g_top1_floor
    if resolved_floor is None and calibrate_g_top1_floor:
        resolved_floor = calibrate_g_top1_floor_on_cal(
            feats["g_top1"][:n_in],
            feats["g_top1"][n_in:],
        )

    # Gate 2B: Decisive Resolution (EOS-masked vocab_margin, -H_out) -> IN_DB_cal vs (CAL_NULL + known_ent_neg)
    idx_2b = list(range(0, n_in + n_null)) + list(range(n_in + n_null + n_f, len(all_cal_prompts)))
    X_2b = np.stack([feats["vocab_margin"][idx_2b], -feats["H_out"][idx_2b]], axis=-1).astype(np.float64)
    y_2b = np.concatenate([np.ones(n_in), np.zeros(n_null + n_kn)])
    sc_2b = StandardScaler()
    clf_2b = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf_2b.fit(sc_2b.fit_transform(X_2b), y_2b)

    gate = Axis2Gate(
        scaler_2a=sc_2a,
        clf_2a=clf_2a,
        scaler_2b=sc_2b,
        clf_2b=clf_2b,
        g_top1_floor=resolved_floor,
        index_free=bool(index_free),
        rel_write_floor=resolved_rw_floor,
        use_log_rel_write=bool(use_log_rel_write) if index_free else False,
    )
    return gate, {
        "in_db_prompts": in_db_prompts,
        "in_db_values": in_db_vals,
        "g_top1_floor": resolved_floor,
        "rel_write_floor": resolved_rw_floor,
        "in_db_feats": {k: v[:n_in] for k, v in feats.items()},
        "null_feats": {k: v[n_in : n_in + n_null] for k, v in feats.items()},
        "f_cal_feats": {k: v[n_in + n_null : n_in + n_null + n_f] for k, v in feats.items()},
        "known_ent_neg_feats": {k: v[n_in + n_null + n_f :] for k, v in feats.items()},
    }


def fit_platt_calibrator(
    core_model: Any,
    tokenizer: Any,
    cartridge: DBCartridge,
    r_cal_items: Sequence[MCQItem],
    in_db_cal_info: Dict[str, Any],
) -> PlattCalibrator:
    """Fit 2-param Platt scaling `p_conf = sigmoid(a * margin + b)` strictly on CAL answered items.

    Uses M_core EOS-masked vocab_margin for Core-routed (`R_cal`) items and spliced EOS-masked
    vocab_margin for DB-routed (`IN_DB_cal`) items.
    """
    r_prompts = [it.prompt for it in r_cal_items]
    r_cache = cache_core_outputs(core_model, tokenizer, r_prompts)
    if r_cache.core_vocab_margin is not None:
        r_margins = r_cache.core_vocab_margin.astype(np.float64)
    else:
        r_margins = compute_masked_margin_from_probs(
            r_cache.core_probs, get_special_token_ids(tokenizer)
        ).astype(np.float64)

    r_ev = evaluate_mcq(core_model, tokenizer, r_cal_items)
    r_corr = np.array([1.0 if it["correct"] else 0.0 for it in r_ev["items"]], dtype=np.float64)

    in_top1_ids = in_db_cal_info["in_db_feats"]["top1_id"]
    in_vals = in_db_cal_info["in_db_values"]
    in_corr_list: List[float] = []
    for tid, val in zip(in_top1_ids, in_vals):
        pred_s = tokenizer.decode([int(tid)]).strip().lower()
        v_ids = tokenizer.encode(" " + val, add_special_tokens=False)
        tgt_s = tokenizer.decode([v_ids[0]]).strip().lower() if v_ids else val.lower()
        in_corr_list.append(1.0 if (pred_s == tgt_s or (val.lower().startswith(pred_s) and len(pred_s) >= 2)) else 0.0)
    in_corr = np.array(in_corr_list, dtype=np.float64)

    margins = np.concatenate([r_margins, in_db_cal_info["in_db_feats"]["vocab_margin"]], axis=0).astype(np.float64)
    y = np.concatenate([r_corr, in_corr], axis=0)

    if len(np.unique(y)) < 2:
        return PlattCalibrator(a=0.5, b=0.0)
    lr_platt = _make_logreg(alpha=1.0, max_iter=500)
    lr_platt.fit(margins.reshape(-1, 1), y)
    return PlattCalibrator(a=float(lr_platt.coef_[0, 0]), b=float(lr_platt.intercept_[0]))


@dataclass
class SplicedModel:
    core_model: Any
    cartridge: DBCartridge
    axis1_gate: Axis1Gate
    axis2_gate: Axis2Gate
    platt_calibrator: PlattCalibrator
    tau_q: float = 0.50
    tau_c: float = 0.50
    metadata: Dict[str, Any] = field(default_factory=dict)
    _attached: bool = False

    @contextmanager
    def attached(self, scale: float = 1.0) -> Iterator[None]:
        if self._attached or float(scale) == 0.0:
            yield
            return
        with transplant_db(self.core_model, self.cartridge, scale=scale):
            self._attached = True
            try:
                yield
            finally:
                self._attached = False

    def score_prompts(
        self,
        tokenizer: Any,
        prompts: Sequence[str],
        *,
        core_cache: Optional[CoreOutputCache] = None,
        scale: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        """Score prompts with Two-Axis Multiplicative Uncertainty Gate and EOS-masked Platt calibration.

        Passing `scale=0.0` runs an actual bare M_core forward pass through `compute_splice_features`
        and `axis2_gate.predict_components` (never hardcoding `c_DB = 0`).
        """
        if core_cache is None:
            core_cache = cache_core_outputs(
                self.core_model, tokenizer, prompts, axis1_layers=self.axis1_gate.layers,
            )
        q_db = self.axis1_gate.predict(core_cache.axis1_feats)
        eff_scale = float(scale)
        s_feats = compute_splice_features(
            self.core_model,
            tokenizer,
            self.cartridge,
            prompts,
            core_cache,
            attach_cartridge=(not self._attached and eff_scale != 0.0),
            scale=eff_scale,
        )
        g2a, g2b, c_db = self.axis2_gate.predict_components(
            s_feats["g_top1"], s_feats["delta_kl"], s_feats["s_key"], s_feats["vocab_margin"], s_feats["H_out"],
        )
        u_score = (q_db * (1.0 - c_db)).astype(np.float32)
        abstained = (q_db >= float(self.tau_q)) & (c_db < float(self.tau_c))

        # Use M_core EOS-masked vocab_margin for Core-routed (q_DB < tau_q) Platt p_conf,
        # and spliced EOS-masked vocab_margin for DB-routed (q_DB >= tau_q) Platt p_conf!
        if core_cache.core_vocab_margin is not None:
            core_margin = core_cache.core_vocab_margin.astype(np.float32)
        else:
            sp_ids = core_cache.special_token_ids or tuple(get_special_token_ids(tokenizer))
            core_margin = compute_masked_margin_from_probs(core_cache.core_probs, sp_ids)
        eff_margin = np.where(q_db < float(self.tau_q), core_margin, s_feats["vocab_margin"]).astype(np.float32)
        p_conf = self.platt_calibrator.predict(eff_margin)
        return {
            **s_feats,
            "core_vocab_margin": core_margin,
            "eff_vocab_margin": eff_margin,
            "q_DB": q_db,
            "gate2a": g2a,
            "gate2b": g2b,
            "c_DB": c_db,
            "U": u_score,
            "p_conf": p_conf,
            "abstained": abstained,
        }

    def score_bare(
        self,
        tokenizer: Any,
        prompts: Sequence[str],
        *,
        core_cache: Optional[CoreOutputCache] = None,
    ) -> Dict[str, np.ndarray]:
        """Actual `scale=0.0` forward scoring on bare M_core (no hardcoded c_DB=0)."""
        return self.score_prompts(tokenizer, prompts, core_cache=core_cache, scale=0.0)


def build_spliced_model(
    core_model: Any,
    tokenizer: Any,
    cartridge: DBCartridge,
    bench: Dict[str, Any],
    in_db_facts: Sequence[Any],
    *,
    axis1_gate: Optional[Axis1Gate] = None,
    axis1_layers: Sequence[int] = DEFAULT_AXIS1_LAYERS,
    tau_q: float = 0.50,
    tau_c: float = 0.50,
    g_top1_floor: Optional[float] = None,
    calibrate_g_top1_floor: bool = True,
    include_known_ent_neg_anchors: bool = True,
) -> SplicedModel:
    """Assemble a complete calibrated SplicedModel strictly from CAL + cartridge facts."""
    if axis1_gate is None:
        axis1_gate = fit_axis1_gate(core_model, tokenizer, bench, axis1_layers=axis1_layers)

    cal_null = bench["CAL_NULL"]
    cal_null_anchors = list(cal_null.get("cal_template_anchors") or cal_null["template_anchors"])
    known_ent_neg: List[str] = []
    if include_known_ent_neg_anchors:
        in_db_ents = sorted({f.entity for f in in_db_facts})
        known_ent_neg = build_known_ent_cal_neg_anchors(in_db_ents)

    axis2_gate, in_db_cal_info = fit_axis2_gate(
        core_model,
        tokenizer,
        cartridge,
        in_db_facts,
        cal_null_anchors,
        bench["F_cal"],
        known_ent_neg_anchors=known_ent_neg,
        g_top1_floor=g_top1_floor,
        calibrate_g_top1_floor=calibrate_g_top1_floor,
    )
    platt = fit_platt_calibrator(core_model, tokenizer, cartridge, bench["R_cal"], in_db_cal_info)
    return SplicedModel(
        core_model=core_model,
        cartridge=cartridge,
        axis1_gate=axis1_gate,
        axis2_gate=axis2_gate,
        platt_calibrator=platt,
        tau_q=tau_q,
        tau_c=tau_c,
        metadata={"g_top1_floor": axis2_gate.g_top1_floor},
    )


# ---------------------------------------------------------------------------
# Zero-Oracle CoT-BUS prompt parser (prompt-only, zero caller entity/relation/candidates)
# ---------------------------------------------------------------------------

def parse_compositional_prompt(prompt: str) -> Optional[Dict[str, Any]]:
    """Parse a multi-hop rule+question prompt strictly from `prompt` text (Zero-Oracle).

    Returns a dict `{entity, relation, context_text, question_text, atomic_prompt, bus_template}`
    when `prompt` is a multi-hop compositional query whose intermediate entity fact is NOT stated
    in context; returns `None` for atomic queries, pure reasoning, or in-context facts (`C_cons`/`C_conf`).
    """
    m = re.search(r"Note:\s*(.+?)\nQuestion:\s*(.+?)(?:\nAnswer:\s*)?$", prompt, flags=re.DOTALL)
    if not m:
        return None
    context_text = m.group(1).strip()
    question_text = m.group(2).strip()
    if not context_text or not question_text:
        return None

    # 1. Extract target entity from question_text (zero hardcoded entity list)
    entity: Optional[str] = None
    patterns = [
        r"\bdoes\s+([A-Z][a-zA-Z0-9_-]*)\s+[a-z]+\b",
        r"\bof\s+([A-Z][a-zA-Z0-9_-]*)\??\b",
        r"\bis\s+([A-Z][a-zA-Z0-9_-]*)\s+(?:in|from|under|part)\b",
    ]
    for pat in patterns:
        em = re.search(pat, question_text)
        if em and em.group(1).lower() not in _NON_ENTITY_CAPITALIZED:
            entity = em.group(1)
            break
    if entity is None:
        # Fallback: first non-initial capitalized word in question_text
        words = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", question_text)
        for wi, w in enumerate(words):
            if wi > 0 and w[0].isupper() and w.lower() not in _NON_ENTITY_CAPITALIZED:
                entity = w
                break
    if not entity:
        return None

    # 2. If entity is ALREADY mentioned in context_text, the fact is in-context (C_cons / C_conf) -> not DB CoT-BUS!
    if re.search(rf"\b{re.escape(entity)}\b", context_text, flags=re.IGNORECASE):
        return None

    # 3. Infer intermediate relation strictly from rule predicates in context_text
    ctx_low = context_text.lower()
    q_low = question_text.lower()
    relation: Optional[str] = None
    atomic_prompt: Optional[str] = None
    bus_mode = "generic"

    if re.search(r"\bleague\b", ctx_low) and ("league" not in q_low):
        relation = "league"
        atomic_prompt = wrap_qa(f"Which league is {entity} in?")
        if "coin" in ctx_low or "uses" in ctx_low:
            bus_mode = "league_uses"
    elif re.search(r"\bbanner\b", ctx_low) and ("banner" not in q_low):
        relation = "banner"
        atomic_prompt = wrap_qa(f"What is the banner color of {entity}?")
        if "forge" in ctx_low:
            bus_mode = "banner_forges"
    else:
        rm = re.search(r"\bwhose\s+([a-zA-Z_]+)\s+is\b", context_text, flags=re.IGNORECASE)
        if rm:
            rel = rm.group(1).lower()
            if rel not in q_low:
                relation = rel
                atomic_prompt = wrap_qa(f"What is the {relation} of {entity}?")

    if not relation or not atomic_prompt:
        return None

    return {
        "entity": entity,
        "relation": relation,
        "context_text": context_text,
        "question_text": question_text,
        "atomic_prompt": atomic_prompt,
        "bus_mode": bus_mode,
    }


def _build_zero_oracle_bus_prompt(parsed: Dict[str, Any], retrieved_value: str) -> str:
    ctx = parsed["context_text"]
    ent = parsed["entity"]
    rel = parsed["relation"]
    q = parsed["question_text"]
    mode = parsed["bus_mode"]
    if mode == "league_uses":
        return f"{ctx} {ent} is a city in the {retrieved_value} league, so it uses"
    if mode == "banner_forges":
        return f"{ctx} {ent} is a city with a {retrieved_value} banner, so it forges"
    return f"Note: {ctx} Fact: the {rel} of {ent} is {retrieved_value}.\nQuestion: {q}\nAnswer:"


def _extract_atomic_value_from_generation(raw_text: str) -> str:
    """Extract clean first answer token from greedy Step-1 generation (stopping at newline)."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    toks = lines[0].split()
    return toks[0].strip(".,;:!?\"'()") if toks else ""


@torch.no_grad()
def query_with_uncertainty(
    spliced: SplicedModel,
    tokenizer: Any,
    prompt: str,
    *,
    cot_bus: Union[bool, str] = "auto",
    entity: Optional[str] = None,
    relation: Optional[str] = None,
    atomic_candidates: Optional[Sequence[str]] = None,
    max_new_tokens: int = 12,
    use_chat_template: bool = False,
) -> Dict[str, Any]:
    """Query SplicedModel with Two-Axis abstention and Zero-Oracle (`cot_bus='auto'`) or explicit CoT-BUS.

    Modes:
      - `cot_bus="auto"` (Zero-Oracle default): parses ONLY `prompt` via `parse_compositional_prompt`
        (zero caller `entity`, `relation`, or `atomic_candidates`). If a compositional multi-hop
        rule+question is detected whose entity is absent from context:
          Step 1: Score atomic sub-query with Two-Axis Gate on M_spliced. If abstained, abstain!
                  Otherwise greedily decode `v_pred` from M_spliced (zero candidate list!).
          Step 2: Inject `v_pred` into the parsed rule context and execute on clean M_core (`gamma=0`).
        Otherwise executes standard 1-pass Two-Axis query.
      - `cot_bus=True` with explicit `(entity, relation)` (legacy/MCQ-assisted comparison mode).
      - `cot_bus=False`: forces standard 1-pass query without CoT-BUS decomposition.
    """
    use_zero_oracle = (cot_bus == "auto" and entity is None and relation is None)
    parsed = parse_compositional_prompt(prompt) if use_zero_oracle else None

    if parsed is not None or (cot_bus is True and entity is not None and relation is not None):
        if parsed is not None:
            atom_q = parsed["atomic_prompt"]
            eff_ent = parsed["entity"]
            eff_rel = parsed["relation"]
            mode_tag = "auto_zero_oracle"
            eff_candidates = None  # Strictly zero caller candidates!
        else:
            eff_ent = str(entity)
            eff_rel = str(relation)
            atom_q = wrap_qa(
                f"Which league is {eff_ent} in?" if eff_rel == "league" else f"What is the banner color of {eff_ent}?"
            )
            mode_tag = "explicit_oracle"
            eff_candidates = atomic_candidates

        sc = spliced.score_prompts(tokenizer, [atom_q])
        abstained = bool(sc["abstained"][0])
        res_base = {
            "prompt": prompt,
            "atomic_prompt": atom_q,
            "cot_bus_mode": mode_tag,
            "parsed_entity": eff_ent,
            "parsed_relation": eff_rel,
            "q_DB": round(float(sc["q_DB"][0]), 4),
            "c_DB": round(float(sc["c_DB"][0]), 4),
            "gate2a": round(float(sc["gate2a"][0]), 4),
            "gate2b": round(float(sc["gate2b"][0]), 4),
            "U": round(float(sc["U"][0]), 4),
            "p_conf": round(float(sc["p_conf"][0]), 4),
            "g_top1": round(float(sc["g_top1"][0]), 4),
            "delta_kl": round(float(sc["delta_kl"][0]), 4),
            "s_key": round(float(sc["s_key"][0]), 4),
            "vocab_margin": round(float(sc["vocab_margin"][0]), 4),
            "H_out": round(float(sc["H_out"][0]), 4),
            "abstained": abstained,
        }
        if abstained:
            return {
                **res_base,
                "retrieved_fact": None,
                "output": "I don't know (missing from Core and not verified in attached DB cartridge).",
                "looped": False,
            }

        with spliced.attached(scale=1.0):
            if eff_candidates:
                lps = score_choices_logprob(spliced.core_model, tokenizer, atom_q, eff_candidates)
                v_pred = eff_candidates[int(np.argmax(lps))]
            else:
                dev = get_model_device(spliced.core_model)
                a_ids = tokenizer.encode(atom_q, return_tensors="pt", add_special_tokens=True).to(dev)
                a_out = spliced.core_model.generate(
                    input_ids=a_ids, max_new_tokens=6, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
                raw_atom = tokenizer.decode(a_out[0, a_ids.shape[1] :], skip_special_tokens=True)
                v_pred = _extract_atomic_value_from_generation(raw_atom)

        # Step 2: Clean Backbone (gamma=0, cartridge detached!) deduction
        dev = get_model_device(spliced.core_model)
        bus_prompt = (
            _build_zero_oracle_bus_prompt(parsed, v_pred)
            if parsed is not None
            else build_cot_bus_prompt(eff_ent, eff_rel, retrieved_value=v_pred)
        )
        b_ids = tokenizer.encode(bus_prompt, return_tensors="pt", add_special_tokens=True).to(dev)
        b_out = spliced.core_model.generate(
            input_ids=b_ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        txt = tokenizer.decode(b_out[0, b_ids.shape[1] :], skip_special_tokens=True).strip()
        return {
            **res_base,
            "retrieved_fact": v_pred,
            "bus_prompt": bus_prompt,
            "output": txt,
            "looped": detect_repetition_loop(txt),
        }

    # Standard 1-pass query with Two-Axis Uncertainty Gate
    sc = spliced.score_prompts(tokenizer, [prompt])
    abstained = bool(sc["abstained"][0])
    q_val = float(sc["q_DB"][0])
    res_base = {
        "prompt": prompt,
        "cot_bus_mode": "direct_1pass",
        "q_DB": round(q_val, 4),
        "c_DB": round(float(sc["c_DB"][0]), 4),
        "gate2a": round(float(sc["gate2a"][0]), 4),
        "gate2b": round(float(sc["gate2b"][0]), 4),
        "U": round(float(sc["U"][0]), 4),
        "p_conf": round(float(sc["p_conf"][0]), 4),
        "g_top1": round(float(sc["g_top1"][0]), 4),
        "delta_kl": round(float(sc["delta_kl"][0]), 4),
        "s_key": round(float(sc["s_key"][0]), 4),
        "vocab_margin": round(float(sc["vocab_margin"][0]), 4),
        "H_out": round(float(sc["H_out"][0]), 4),
        "abstained": abstained,
    }
    if abstained:
        return {
            **res_base,
            "output": "I don't know (missing from Core and not verified in attached DB cartridge).",
            "looped": False,
        }

    def _gen() -> str:
        dev = get_model_device(spliced.core_model)
        if use_chat_template and getattr(tokenizer, "chat_template", None):
            clean_q = prompt.removesuffix("\nAnswer:").strip()
            msgs = [
                {"role": "system", "content": "Answer concisely with the exact answer only."},
                {"role": "user", "content": clean_q},
            ]
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(rendered, return_tensors="pt", add_special_tokens=False).to(dev)
        else:
            ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(dev)
        out = spliced.core_model.generate(
            input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        return tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

    # Route self-contained Core queries (q_DB < tau_q) through clean M_core (gamma=0);
    # DB-covered queries through M_spliced!
    if q_val < float(spliced.tau_q):
        txt = _gen()
    else:
        with spliced.attached(scale=1.0):
            txt = _gen()
    return {
        **res_base,
        "output": txt,
        "looped": detect_repetition_loop(txt),
    }
