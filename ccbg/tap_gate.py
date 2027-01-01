"""Flexible, unpinned, strictly causal 1-pass decoupled tap-depth gate architecture.

Implements Track 6 (`exp21_decoupled_tap_depths`) with zero weight mutation and exact
causal invariance guarantees:

  1. Homogeneous causal tap space:
       For any write band `L_write` with `l0 = min(L_write)`, every candidate layer
       `l in C_pre(L_write) = {0, ..., l0}` is tapped at `mlp_u` (post-`post_attention_layernorm`
       input to `mlp.up_proj` / `mlp`), guaranteeing zero cartridge perturbation for `l <= l0`.
  2. Cross-family tokenizer-exact content mask (`build_content_token_mask`):
       Handles BOS-free (Qwen2.5, SmolLM2) and BOS-prefixed (Llama-3.2) tokenizers,
       left- or right-padding, exact `"Question:"` / `"\nAnswer:"` wrapper stripping,
       and delimiter-based `clause_window` (explicitly excluding comma `,` so `ent_first`
       templates preserve `{ent}`).
  3. Post-RoPE GQA single-row attention pre-hook (`LastTokenAttnExtractor`):
       Computes exact last-token attention weights `[B, H_q, T]` in float32 under both
       `sdpa` and `eager` attention (and TPU/XLA without in-hook `.cpu()` calls).
  4. Background ABTT-r key normalization (`ABTTNormalizer`) + offline `ThinWoodburyZCA`.
  5. Cross-layer `AttnScopedKeyTap` (caches keys at early `l_key`, scopes with late mover
     attention row at `l_attn <= l0`).
  6. Disjoint 3-fold entity-grouped cross-fitting splits (`build_disjoint_cal_folds`)
     including `CAL_NULL` real Wikidata self-alias pairs (prevents L0/L1 subword collapse).
  7. Runtime `DecoupledTapGate` with KV-cache multi-token latch (`q_len == 1` decode steps
     reuse the prefill-computed `[B, 1, 1]` gate decision).
  8. Unconfounded baseline & trainable gate fitters sharing identical preprocessing:
       - `fit_pinned_upgraded_1pass`
       - `fit_coupled_best_1pass`
       - `fit_uniform_all_pre`
       - `fit_cal_select_gate` (`k=1` or `k=2`)
       - `JointTapGate` (`entmax_1.5` + L2,1 group-lasso + cross-template IRM penalty)
       - `DynamicDepthRouterMargin` (`<32` scalar parameters)
       - `fit_token_pooled_shallow_ingress` (Regime 2 causal rescue)
       - `zero_shot_cross_schema_transfer` (`cinema+literature` -> `institutions`)
"""
from __future__ import annotations

import hashlib
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from .benchmarks import wrap_qa
from .env import get_model_device, get_transformer_layers, is_xla_device, xla_mark_step
from .operators import DBCartridge
from .splice import _make_logreg


# ---------------------------------------------------------------------------
# 1. Pure Math Helpers: entmax_1.5, Pairwise AUC, Safe AUROC, Token Hashing
# ---------------------------------------------------------------------------

def entmax_15(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact differentiable `1.5-entmax` (Peters et al. 2019) producing true zeros.

    Solves `sum_i max(0, (z_i - tau) / 2)^2 = 1` in closed form over sorted support.
    """
    z = logits.float()
    if z.shape[dim] == 1:
        return torch.ones_like(z)
    orig_dim = dim if dim >= 0 else z.ndim + dim
    z_m = z.movedim(orig_dim, -1)
    z_s, _ = torch.sort(z_m, dim=-1, descending=True)
    d = z_s.shape[-1]
    k = torch.arange(1, d + 1, device=z.device, dtype=z.dtype)
    # Use shift for numerical stability
    z_s = z_s - z_s[..., :1]
    csum = torch.cumsum(z_s, dim=-1)
    csum_sq = torch.cumsum(z_s * z_s, dim=-1)
    mean = csum / k
    # Variance-like discriminant: 1/k - (sum(z^2)/k - mean^2) = 1/k + mean^2 - csum_sq/k
    # Wait: for p_i = [z_i - tau]_+^2 / 4, sum_k (z_i - tau)^2 = 4.
    # Let u_i = z_i / 2 so p_i = [u_i - tau']_+^2 and sum_k (u_i - tau')^2 = 1.
    u_s = z_s * 0.5
    u_mean = csum * (0.5 / k)
    u_ss = csum_sq * (0.25 / k)
    var = (u_ss - u_mean * u_mean).clamp_min(0.0)
    disc = (1.0 / k - var).clamp_min(0.0)
    tau_k = u_mean - torch.sqrt(disc)
    support = (u_s > tau_k)
    # Exact support size is the largest k with u_s[k-1] > tau_k[k-1]
    k_star = support.sum(dim=-1, keepdim=True).clamp_min(1)
    tau_star = torch.gather(tau_k, -1, k_star - 1)
    p = F.relu((z_m - z_m.max(dim=-1, keepdim=True).values) * 0.5 - tau_star) ** 2
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return p.movedim(-1, orig_dim).to(dtype=logits.dtype)


def _safe_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    y_a = np.asarray(y)
    s_a = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    if y_a.size == 0 or len(np.unique(y_a)) < 2 or float(np.ptp(s_a)) == 0.0:
        return 0.5
    return float(roc_auc_score(y_a, s_a))


def _fpr_at_tpr(y: np.ndarray, scores: np.ndarray, target_tpr: float = 0.90) -> float:
    y_a = np.asarray(y)
    s_a = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    if y_a.size == 0 or len(np.unique(y_a)) < 2 or float(np.ptp(s_a)) == 0.0:
        return 1.0
    fpr, tpr, _ = roc_curve(y_a, s_a)
    mask = tpr >= float(target_tpr)
    return float(fpr[mask][0]) if np.any(mask) else 1.0


def _pairwise_auc_loss(scores: torch.Tensor, labels: torch.Tensor, margin_scale: float = 2.0) -> torch.Tensor:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if pos.numel() == 0 or neg.numel() == 0:
        return scores.new_zeros(())
    diff = (pos.unsqueeze(1) - neg.unsqueeze(0)) * float(margin_scale)
    return F.softplus(-diff).mean()


def _prompt_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _rel_surface(rel: str) -> str:
    return str(rel).replace("_", " ").strip()


# ---------------------------------------------------------------------------
# 2. Homogeneous Causal Tap Space (`mlp_u`) & Invariance Verification
# ---------------------------------------------------------------------------

def get_causal_horizon(write_layers: Sequence[int]) -> List[int]:
    """Return homogeneous pre-write causal tap horizon `C_pre(L_write) = [0, ..., min(L_write)]`."""
    if not write_layers:
        raise ValueError("write_layers must be non-empty.")
    l0 = min(int(li) for li in write_layers)
    if l0 < 0:
        raise ValueError(f"Invalid layer index in write_layers={write_layers}")
    return list(range(0, l0 + 1))


def get_mlp_u_hook_module(layer_mod: nn.Module) -> nn.Module:
    """Return the exact module whose `forward_pre_hook` input is `mlp_u` (post-attention RMSNorm).

    Hooks `layer_mod.mlp` itself so capture always fires BEFORE `gate_proj`, `up_proj`,
    and `down_proj` (fixing execution-order risk when `l0 = min(L_write)` is tapped).
    """
    return layer_mod.mlp


def assert_causal_ordering(
    key_layers: Sequence[int],
    rel_layers: Sequence[int],
    write_layers: Sequence[int],
    *,
    attn_scope_layer: Optional[int] = None,
) -> None:
    """Enforce strict 1-pass pre-write causality: `max(all tap layers) <= min(L_write)`."""
    l0 = min(int(li) for li in write_layers)
    taps = [int(x) for x in key_layers] + [int(x) for x in rel_layers]
    if attn_scope_layer is not None:
        taps.append(int(attn_scope_layer))
    if not taps:
        return
    if max(taps) > l0:
        raise ValueError(
            f"Causal 1-pass violation: tap layers {sorted(set(taps))} exceed min(L_write)={l0}."
        )
    if min(taps) < 0:
        raise ValueError(f"Negative tap layer index in {sorted(set(taps))}.")


@torch.no_grad()
def verify_causal_tap_invariance(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    tap_layers: Sequence[int],
    prompts: Sequence[str],
    *,
    device: Optional[torch.device] = None,
) -> Dict[str, float]:
    """Assert `max |u_mounted^(l) - u_bare^(l)| == 0.0` for all `l <= min(L_write)` and exact restore."""
    l0 = min(int(li) for li in cartridge.layers)
    checked = sorted({int(li) for li in tap_layers})
    for li in checked:
        if li > l0:
            raise ValueError(f"Tap layer {li} > min(L_write)={l0}; cannot be causally invariant.")
    all_layers = get_transformer_layers(model)
    dev = device if device is not None else get_model_device(model)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0)
    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    mlen = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), mlen), int(pad_id), dtype=torch.long, device=dev)
    am = torch.zeros((len(seqs), mlen), dtype=torch.long, device=dev)
    for bi, s in enumerate(seqs):
        ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
        am[bi, mlen - len(s) :] = 1

    def _run_capture(mount: bool) -> Tuple[Dict[int, torch.Tensor], torch.Tensor]:
        buf: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        try:
            for li in checked:
                mod = get_mlp_u_hook_module(all_layers[li])
                def _cap(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    buf[idx] = inp[0].detach().clone()
                handles.append(mod.register_forward_pre_hook(_cap))
            if mount:
                for li, pr, delta in cartridge.iter_proj_deltas():
                    m_p = getattr(all_layers[li].mlp, pr)
                    d_t = delta.to(device=m_p.weight.device, dtype=torch.float32)
                    def _dh(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor, dt: torch.Tensor = d_t) -> torch.Tensor:
                        return out + (inp[0].float() @ dt.T).to(dtype=out.dtype)
                    handles.append(m_p.register_forward_hook(_dh))
            try:
                logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits
            except TypeError:
                logits = model(input_ids=ids, attention_mask=am).logits
            if is_xla_device(dev):
                xla_mark_step(dev)
            return {k: v.float().cpu() for k, v in buf.items()}, logits[:, -1, :].detach().float().cpu()
        finally:
            for h in handles:
                h.remove()

    bare_u, bare_lg = _run_capture(mount=False)
    mnt_u, _ = _run_capture(mount=True)
    post_u, post_lg = _run_capture(mount=False)

    max_u_diff = max((float((mnt_u[li] - bare_u[li]).abs().max().item()) for li in checked), default=0.0)
    max_restore_u = max((float((post_u[li] - bare_u[li]).abs().max().item()) for li in checked), default=0.0)
    restore_lg = float((post_lg - bare_lg).abs().max().item())
    return {
        "max_abs_causal_u_diff": max_u_diff,
        "max_abs_restore_diff": max(max_restore_u, restore_lg),
        "checked_layers": float(len(checked)),
    }


# ---------------------------------------------------------------------------
# 3. Cross-Family Tokenizer-Exact Content Mask (BOS / wrapper / clause_window)
# ---------------------------------------------------------------------------

_CLAUSE_DELIM_CHARS: frozenset[str] = frozenset({".", "\n", ";", "?", "!"})
_TRAILING_WRAP_CHARS: frozenset[str] = frozenset({"?", ".", ";", "!", "\n", "\r", " ", "\t"})


def _tok_piece(tok: Any, tid: int) -> str:
    try:
        return tok.decode([int(tid)], skip_special_tokens=False)
    except Exception:
        return ""


def _build_token_mask_cache(tok: Any) -> Dict[str, Any]:
    cache = getattr(tok, "_ccbg_tap_mask_cache", None)
    if isinstance(cache, dict):
        return cache
    q_ids = list(tok.encode("Question:", add_special_tokens=False))
    a_nl_ids = list(tok.encode("\nAnswer:", add_special_tokens=False))
    a_ids = list(tok.encode("Answer:", add_special_tokens=False))
    bos_id = getattr(tok, "bos_token_id", None)
    cache = {
        "q_ids": q_ids,
        "a_nl_ids": a_nl_ids,
        "a_ids": a_ids,
        "bos_id": int(bos_id) if bos_id is not None else None,
        "piece_cache": {},
    }
    try:
        setattr(tok, "_ccbg_tap_mask_cache", cache)
    except Exception:
        pass
    return cache


def _cached_piece(cache: Dict[str, Any], tok: Any, tid: int) -> str:
    pc = cache["piece_cache"]
    key = int(tid)
    if key not in pc:
        pc[key] = _tok_piece(tok, key)
    return pc[key]


def build_content_token_mask(
    tok: Any,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    *,
    strip_qa_wrapper: bool = True,
    clause_window: bool = False,
) -> torch.BoolTensor:
    """Build exact boolean content mask `[B, T]` safe for left- or right-padding and all 3 families.

    - Preserves token 0 when it is NOT `tok.bos_token_id` (Qwen2.5 & SmolLM2 have no BOS in prompts).
    - Strips `"Question:"` prefix and `"\nAnswer:"` / `"Answer:"` suffix (plus merged trailing
      punctuation/newline wrapper tokens like `'?\n'` / `'.\n'`) ONLY when actually present.
    - When `clause_window=True`, keeps tokens strictly after the last delimiter in
      `{'.', '\\n', ';', '?', '!'}` (explicitly EXCLUDING comma `,` so `ent_first` prompts
      `"For {ent}, identify the {rel}."` preserve `{ent}`!).
    """
    if input_ids.ndim == 1:
        ids_2d = input_ids.unsqueeze(0)
        am_2d = attention_mask.unsqueeze(0) if attention_mask is not None else None
        squeeze = True
    else:
        ids_2d = input_ids
        am_2d = attention_mask
        squeeze = False

    bsz, seqlen = ids_2d.shape
    if am_2d is None:
        am_bool = torch.ones((bsz, seqlen), dtype=torch.bool, device=ids_2d.device)
    else:
        am_bool = am_2d.bool()

    ids_cpu = ids_2d.detach().cpu().tolist()
    am_cpu = am_bool.detach().cpu().tolist()
    mask_out = [[False] * seqlen for _ in range(bsz)]

    c = _build_token_mask_cache(tok)
    bos_id = c["bos_id"]
    q_ids = c["q_ids"]
    a_nl_ids = c["a_nl_ids"]
    a_ids = c["a_ids"]

    for bi in range(bsz):
        valid_pos = [pos for pos in range(seqlen) if am_cpu[bi][pos]]
        if not valid_pos:
            continue
        start_i = 0
        end_i = len(valid_pos)
        row_toks = [int(ids_cpu[bi][p]) for p in valid_pos]

        # Exclude BOS only if literally present
        if bos_id is not None and row_toks[start_i] == bos_id:
            start_i += 1

        if strip_qa_wrapper and start_i < end_i:
            # Strip leading "Question:" wrapper (only when present)
            if q_ids and row_toks[start_i : start_i + len(q_ids)] == q_ids:
                start_i += len(q_ids)
                # Also strip standalone whitespace token if any
                while start_i < end_i and _cached_piece(c, tok, row_toks[start_i]).strip() == "":
                    start_i += 1

            # Strip trailing "\nAnswer:" or "Answer:" suffix (only when present)
            stripped_suffix = False
            if a_nl_ids and end_i - start_i >= len(a_nl_ids) and row_toks[end_i - len(a_nl_ids) : end_i] == a_nl_ids:
                end_i -= len(a_nl_ids)
                stripped_suffix = True
            elif a_ids and end_i - start_i >= len(a_ids) and row_toks[end_i - len(a_ids) : end_i] == a_ids:
                end_i -= len(a_ids)
                stripped_suffix = True

            # Also strip merged trailing punctuation/newline wrapper tokens (e.g. '?\n', '.\n', '\n')
            if stripped_suffix:
                while end_i > start_i:
                    piece = _cached_piece(c, tok, row_toks[end_i - 1])
                    if piece != "" and all(ch in _TRAILING_WRAP_CHARS for ch in piece):
                        end_i -= 1
                    else:
                        break

        if start_i >= end_i:
            # Safe fallback: keep non-BOS valid tokens
            fallback_start = 1 if (bos_id is not None and row_toks[0] == bos_id and len(row_toks) > 1) else 0
            for idx in range(fallback_start, len(valid_pos)):
                mask_out[bi][valid_pos[idx]] = True
            continue

        c_start, c_end = start_i, end_i
        if clause_window:
            # Skip any trailing pure-delimiter token(s) at end of question before scanning back
            scan_end = c_end
            while scan_end > c_start:
                piece = _cached_piece(c, tok, row_toks[scan_end - 1])
                if piece != "" and all(ch in _TRAILING_WRAP_CHARS for ch in piece):
                    scan_end -= 1
                else:
                    break
            cut_pos = c_start
            for idx in range(scan_end - 1, c_start - 1, -1):
                piece = _cached_piece(c, tok, row_toks[idx])
                if any(ch in _CLAUSE_DELIM_CHARS for ch in piece):
                    # Skip numbered-item prefix like "3." right after a newline
                    is_num_dot = (
                        piece.strip() == "."
                        and idx - 1 >= c_start
                        and _cached_piece(c, tok, row_toks[idx - 1]).strip().isdigit()
                    )
                    if is_num_dot:
                        continue
                    cut_pos = idx + 1
                    break
            if cut_pos < scan_end:
                c_start = cut_pos
                c_end = scan_end
            # Drop leading whitespace-only tokens
            while c_start < c_end and _cached_piece(c, tok, row_toks[c_start]).strip() == "":
                c_start += 1
            if c_start >= c_end:
                c_start, c_end = start_i, end_i

        for idx in range(c_start, c_end):
            mask_out[bi][valid_pos[idx]] = True

    res = torch.tensor(mask_out, dtype=torch.bool, device=ids_2d.device)
    return res[0] if squeeze else res


def classify_prompt_token_types(
    tok: Any,
    token_ids: Sequence[int],
    entity: str = "",
    relation: str = "",
    prompt: str = "",
) -> List[str]:
    """Label each token in `token_ids` as one of `{bos, wrapper, punct, rel_tok, ent_span, other}`."""
    c = _build_token_mask_cache(tok)
    bos_id = c["bos_id"]
    t_tensor = torch.tensor([list(token_ids)], dtype=torch.long)
    content_mask = build_content_token_mask(tok, t_tensor, strip_qa_wrapper=True, clause_window=False)[0].tolist()

    ent_set: set[int] = set()
    rel_set: set[int] = set()
    if prompt and entity:
        ent_pos_idx = find_span_token_indices(tok, prompt, entity)
        ent_set.update(ent_pos_idx)
    if prompt and relation:
        rel_surf = _rel_surface(relation)
        rel_pos_idx = find_span_token_indices(tok, prompt, rel_surf)
        rel_set.update(rel_pos_idx)

    labels: List[str] = []
    for i, tid in enumerate(token_ids):
        if bos_id is not None and int(tid) == bos_id and i == 0:
            labels.append("bos")
        elif i in ent_set:
            labels.append("ent_span")
        elif i in rel_set:
            labels.append("rel_tok")
        elif not content_mask[i]:
            labels.append("wrapper")
        else:
            piece = _cached_piece(c, tok, int(tid)).strip()
            if piece == "" or all(not ch.isalnum() for ch in piece):
                labels.append("punct")
            else:
                labels.append("other")
    return labels


def find_span_token_indices(tok: Any, prompt: str, span: str, *, max_prompt_len: int = 256) -> List[int]:
    """Return token indices `[start, ..., end]` (inclusive, unpadded) overlapping `span` in `prompt`."""
    if not span or not prompt:
        return []
    low_p = prompt.lower()
    low_s = span.lower()
    c_start = low_p.find(low_s)
    if c_start < 0:
        return []
    c_end = c_start + len(span)
    try:
        enc = tok(
            prompt,
            add_special_tokens=True,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_prompt_len,
        )
        offsets = enc.get("offset_mapping")
        if offsets is not None:
            hits = [
                idx for idx, (os_i, oe_i) in enumerate(offsets)
                if oe_i > os_i and os_i < c_end and oe_i > c_start
            ]
            if hits:
                return hits
    except Exception:
        pass
    # Fallback via prefix tokenization lengths
    pref_start = len(tok.encode(prompt[:c_start], add_special_tokens=True))
    pref_end = len(tok.encode(prompt[:c_end], add_special_tokens=True))
    full_len = len(tok.encode(prompt, add_special_tokens=True)[:max_prompt_len])
    lo = max(0, min(full_len - 1, pref_start - 1 if pref_start > 0 else 0))
    hi = max(lo, min(full_len - 1, pref_end - 1))
    return list(range(lo, hi + 1))


# ---------------------------------------------------------------------------
# 4. Post-RoPE GQA Single-Row `self_attn` Pre-Hook (sdpa / eager / XLA safe)
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope_single_query(
    q_last: torch.Tensor,
    k_all: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE in float32 to `q_last [B, H_q, 1, D]` and `k_all [B, H_kv, T, D]`."""
    c = cos.float()
    s = sin.float()
    if c.ndim == 2:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    # Standard HF shape: [B, T, D] -> unsqueeze head dim -> [B, 1, T, D]
    c_all = c.unsqueeze(1)
    s_all = s.unsqueeze(1)
    c_last = c_all[:, :, -1:, :]
    s_last = s_all[:, :, -1:, :]
    q_r = (q_last * c_last) + (_rotate_half(q_last) * s_last)
    k_r = (k_all * c_all) + (_rotate_half(k_all) * s_all)
    return q_r, k_r


def _repeat_kv_f32(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep <= 1:
        return x
    b, h_kv, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h_kv, n_rep, t, d).reshape(b, h_kv * n_rep, t, d)


def compute_last_token_attn_row(
    attn_mod: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
    attention_mask: Optional[torch.Tensor] = None,
    *,
    fallback_amask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact post-RoPE GQA last-token attention `[B, H_q, T]` in float32.

    Projects ONLY the final query token (`O(B·H·T)` instead of `O(B·H·T^2)`), works with
    `attn_implementation="sdpa"`, `"eager"`, and XLA/TPU without `.cpu()` calls.
    """
    bsz, seqlen, _ = hidden_states.shape
    head_dim = int(getattr(attn_mod, "head_dim", hidden_states.shape[-1] // attn_mod.config.num_attention_heads))
    q_last_raw = attn_mod.q_proj(hidden_states[:, -1:, :]).float()  # [B, 1, H_q * D]
    k_all_raw = attn_mod.k_proj(hidden_states).float()  # [B, T, H_kv * D]
    h_q = q_last_raw.shape[-1] // head_dim
    h_kv = k_all_raw.shape[-1] // head_dim
    q_last = q_last_raw.view(bsz, 1, h_q, head_dim).transpose(1, 2)  # [B, H_q, 1, D]
    k_all = k_all_raw.view(bsz, seqlen, h_kv, head_dim).transpose(1, 2)  # [B, H_kv, T, D]

    # Optional QK-Norm (safe forward compatibility for Qwen3-style attention)
    if hasattr(attn_mod, "q_norm") and callable(attn_mod.q_norm):
        q_last = attn_mod.q_norm(q_last.to(hidden_states.dtype)).float()
    if hasattr(attn_mod, "k_norm") and callable(attn_mod.k_norm):
        k_all = attn_mod.k_norm(k_all.to(hidden_states.dtype)).float()

    if position_embeddings is not None:
        cos, sin = position_embeddings
        q_last, k_all = _apply_rope_single_query(q_last, k_all, cos, sin)

    n_rep = h_q // max(1, h_kv)
    k_exp = _repeat_kv_f32(k_all, n_rep)
    scaling = float(getattr(attn_mod, "scaling", head_dim ** -0.5))
    scores = torch.matmul(q_last, k_exp.transpose(-2, -1)) * scaling  # [B, H_q, 1, T]

    if attention_mask is not None:
        # Handle 4D additive float mask (eager/sdpa), 4D boolean mask (sdpa), or 2D pad mask
        if attention_mask.ndim == 4:
            row_mask = attention_mask[:, :, -1:, :seqlen]
            if row_mask.dtype == torch.bool:
                scores = scores.masked_fill(~row_mask, -1e9)
            else:
                scores = scores + row_mask.float()
        elif attention_mask.ndim == 2:
            pad_m = attention_mask[:, :seqlen].bool().view(bsz, 1, 1, seqlen)
            scores = scores.masked_fill(~pad_m, -1e9)
    elif fallback_amask is not None:
        pad_m = fallback_amask[:, :seqlen].bool().view(bsz, 1, 1, seqlen)
        scores = scores.masked_fill(~pad_m, -1e9)

    probs = F.softmax(scores, dim=-1).squeeze(2)  # [B, H_q, T]
    return probs


class LastTokenAttnExtractor:
    """Context manager attaching `with_kwargs=True` pre-hooks to capture `[B, H_q, T]` rows."""

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[int],
        *,
        fallback_amask_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None,
    ) -> None:
        self.model = model
        self.layers = sorted({int(li) for li in layers})
        self.fallback_amask_fn = fallback_amask_fn
        self.attn_rows: Dict[int, torch.Tensor] = {}
        self._handles: List[Any] = []

    def clear(self) -> None:
        self.attn_rows.clear()

    def __enter__(self) -> "LastTokenAttnExtractor":
        all_layers = get_transformer_layers(self.model)
        for li in self.layers:
            attn_mod = all_layers[li].self_attn

            def _pre(
                mod: nn.Module,
                args: Tuple[Any, ...],
                kwargs: Dict[str, Any],
                idx: int = li,
            ) -> None:
                hs = kwargs.get("hidden_states", args[0] if len(args) >= 1 else None)
                if hs is None or hs.ndim != 3 or hs.shape[1] <= 1:
                    return
                pos_emb = kwargs.get("position_embeddings", args[1] if len(args) >= 2 else None)
                am = kwargs.get("attention_mask", args[2] if len(args) >= 3 else None)
                fb_am = self.fallback_amask_fn() if self.fallback_amask_fn is not None else None
                self.attn_rows[idx] = compute_last_token_attn_row(
                    mod, hs.detach(), pos_emb, am, fallback_amask=fb_am
                ).detach()

            self._handles.append(attn_mod.register_forward_pre_hook(_pre, with_kwargs=True))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# 5. ABTT-r Background Key Normalizer & Offline Thin-Woodbury ZCA Ceiling
# ---------------------------------------------------------------------------

def _safe_thin_svd_svals_vt(xc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute `(svals, vt)` for centered 2D matrix `xc`, falling back to `eigh(xc.T @ xc)` on SVD non-convergence."""
    k = min(int(xc.shape[0]), int(xc.shape[1]))
    try:
        _, svals, vt = np.linalg.svd(xc, full_matrices=False)
        return svals, vt
    except np.linalg.LinAlgError:
        xc64 = np.asarray(xc, dtype=np.float64)
        gram = xc64.T @ xc64
        gram = 0.5 * (gram + gram.T)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:k]
        ev_top = np.maximum(evals[order], 0.0)
        return np.sqrt(ev_top), evecs[:, order].T


@dataclass
class ABTTNormalizer:
    """All-But-The-Top (`ABTT-r`) background centering & PC removal normalizer.

    Footprint per layer: `mu_bg (d)` + `U_r (d, r)` in fp16 -> `~1.8–11 KB` for `r=1..5`.
    Compatible with `dedup_fp16`, `jl64_fp16`, and `sign_1bit` key stores.
    """
    rank_r: int
    mu_bg: np.ndarray        # (d,) float32
    u_r: np.ndarray          # (d, r) float32 orthonormal columns (may be (d, 0))
    eps: float = 1e-8

    @classmethod
    def fit(cls, X: np.ndarray, rank_r: int = 3, *, eps: float = 1e-8) -> "ABTTNormalizer":
        x_a = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
        if x_a.ndim == 1:
            x_a = x_a[None, :]
        n, d = x_a.shape
        r = max(0, min(int(rank_r), max(0, min(n - 1, d - 1))))
        mu = x_a.mean(axis=0).astype(np.float32)
        if r == 0 or n < 2:
            return cls(rank_r=0, mu_bg=mu, u_r=np.zeros((d, 0), dtype=np.float32), eps=eps)
        xc = (x_a - mu[None, :]).astype(np.float64)
        # Compute top-r right singular vectors via thin SVD on CPU (with eigh fallback on non-convergence)
        _, vt = _safe_thin_svd_svals_vt(xc)
        u_r = vt[:r].T.astype(np.float32)
        return cls(rank_r=r, mu_bg=mu, u_r=np.ascontiguousarray(u_r), eps=eps)

    def transform_np(self, X: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        x_a = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=1e4, neginf=-1e4)
        y = x_a - self.mu_bg
        if self.u_r.shape[1] > 0:
            y = y - (y @ self.u_r) @ self.u_r.T
        if normalize:
            norms = np.linalg.norm(y, axis=-1, keepdims=True)
            y = y / np.maximum(norms, self.eps)
        return np.ascontiguousarray(y, dtype=np.float32)

    def transform_torch(self, X: torch.Tensor, *, normalize: bool = True) -> torch.Tensor:
        xf = X.float()
        mu = torch.as_tensor(self.mu_bg, dtype=torch.float32, device=xf.device)
        y = xf - mu
        if self.u_r.shape[1] > 0:
            u = torch.as_tensor(self.u_r, dtype=torch.float32, device=xf.device)
            y = y - (y @ u) @ u.T
        if normalize:
            y = y / torch.linalg.norm(y, dim=-1, keepdim=True).clamp_min(self.eps)
        return y

    def fp16_bytes(self) -> int:
        return int((self.mu_bg.size + self.u_r.size) * 2)


@dataclass
class ThinWoodburyZCA:
    """Offline geometric ceiling: Ledoit-Wolf shrinkage-ZCA via `O(N^2 d)` thin SVD.

    NOTE: Full `d x d` whitening costs `8–16 MB/layer` fp16 — labeled strictly as an offline
    geometric ceiling in Phase 1, NOT a KB-scale runtime gate.
    """
    mu: np.ndarray
    v_k: np.ndarray         # (d, k) float32
    inv_sqrt_eigs: np.ndarray  # (k,) float32
    inv_sqrt_floor: float
    eps: float = 1e-8

    @classmethod
    def fit(cls, X: np.ndarray, *, shrinkage: Optional[float] = None, eps: float = 1e-8) -> "ThinWoodburyZCA":
        x_a = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=1e4, neginf=-1e4)
        n, d = x_a.shape
        mu = x_a.mean(axis=0)
        xc = x_a - mu[None, :]
        if n < 2:
            return cls(
                mu=mu.astype(np.float32),
                v_k=np.zeros((d, 0), dtype=np.float32),
                inv_sqrt_eigs=np.zeros((0,), dtype=np.float32),
                inv_sqrt_floor=1.0,
                eps=eps,
            )
        svals, vt = _safe_thin_svd_svals_vt(xc)
        eigs = (svals ** 2) / max(1, n - 1)
        tr_over_d = float(eigs.sum()) / max(1, d)
        if shrinkage is None:
            # Simple Ledoit-Wolf-style shrinkage toward scaled identity
            alpha = float(np.clip(0.10 + (0.05 if n < d else 0.0), 0.01, 0.50))
        else:
            alpha = float(np.clip(shrinkage, 1e-4, 0.9999))
        lam_floor = max(alpha * tr_over_d, 1e-8)
        shrunk_eigs = (1.0 - alpha) * eigs + lam_floor
        # Keep only subspace where shrunk_eigs differs from lam_floor
        v_k = vt.T.astype(np.float32)
        inv_sqrt_eigs = (1.0 / np.sqrt(shrunk_eigs) - 1.0 / math.sqrt(lam_floor)).astype(np.float32)
        return cls(
            mu=mu.astype(np.float32),
            v_k=np.ascontiguousarray(v_k),
            inv_sqrt_eigs=inv_sqrt_eigs,
            inv_sqrt_floor=float(1.0 / math.sqrt(lam_floor)),
            eps=eps,
        )

    def transform_np(self, X: np.ndarray, *, normalize: bool = True) -> np.ndarray:
        y = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0, posinf=1e4, neginf=-1e4) - self.mu
        base = y * self.inv_sqrt_floor
        if self.v_k.shape[1] > 0:
            proj = (y @ self.v_k) * self.inv_sqrt_eigs[None, :]
            base = base + proj @ self.v_k.T
        if normalize:
            base = base / np.maximum(np.linalg.norm(base, axis=-1, keepdims=True), self.eps)
        return np.ascontiguousarray(base, dtype=np.float32)


# ---------------------------------------------------------------------------
# 6. Cross-Layer `AttnScopedKeyTap` Scoring Helpers
# ---------------------------------------------------------------------------

def score_key_tokens_with_scope(
    tok_cos_max: np.ndarray,
    content_mask: np.ndarray,
    *,
    scope: Literal["all_tok_mask", "clause_window", "attn_mean", "attn_topm"] = "all_tok_mask",
    attn_weights: Optional[np.ndarray] = None,
    head_weights: Optional[np.ndarray] = None,
    top_m: int = 3,
) -> Tuple[float, int]:
    """Aggregate per-token `max_k cos(u_t, K_k)` over valid positions -> `(score, argmax_t)`.

    `tok_cos_max`: shape `(T,)`
    `content_mask`: bool shape `(T,)`
    `attn_weights`: optional `(H, T)` post-RoPE last-token attention row from `l_attn <= l0`
    """
    cos_t = np.asarray(tok_cos_max, dtype=np.float32)
    mask = np.asarray(content_mask, dtype=bool)
    if not np.any(mask):
        mask = np.ones_like(cos_t, dtype=bool)

    if scope in ("all_tok_mask", "clause_window") or attn_weights is None:
        masked = np.where(mask, cos_t, -1e9)
        idx = int(np.argmax(masked))
        return float(masked[idx]), idx

    aw = np.asarray(attn_weights, dtype=np.float32)
    if aw.ndim == 2:
        if head_weights is not None:
            hw = np.asarray(head_weights, dtype=np.float32)
            hw = hw / max(float(hw.sum()), 1e-8)
            a_t = (hw[:, None] * aw).sum(axis=0)
        else:
            a_t = aw.mean(axis=0)
    else:
        a_t = aw

    a_m = np.where(mask, np.maximum(a_t, 0.0), 0.0)
    a_sum = float(a_m.sum())
    if a_sum <= 1e-12:
        masked = np.where(mask, cos_t, -1e9)
        idx = int(np.argmax(masked))
        return float(masked[idx]), idx
    a_norm = a_m / a_sum

    if scope == "attn_mean":
        return float((a_norm * cos_t).sum()), int(np.argmax(a_norm))

    if scope == "attn_topm":
        valid_idx = np.flatnonzero(mask)
        m = max(1, min(int(top_m), len(valid_idx)))
        top_local = np.argsort(-a_norm[valid_idx], kind="stable")[:m]
        cand_idx = valid_idx[top_local]
        best_local = int(np.argmax(cos_t[cand_idx]))
        best_idx = int(cand_idx[best_local])
        return float(cos_t[best_idx]), best_idx

    raise ValueError(f"Unknown scope: {scope!r}")


def fit_attn_scope_head_weights(
    attn_rows: Sequence[np.ndarray],
    target_masks: Sequence[np.ndarray],
    distractor_masks: Sequence[np.ndarray],
    content_masks: Sequence[np.ndarray],
    *,
    steps: int = 250,
    lr: float = 0.08,
    entmax_temp: float = 0.5,
    seed: int = 7,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Learn sparse non-negative head weights `omega in Delta^H` (`<= 64 B` fp16) on CAL dual-entity prompts.

    Maximizes attention mass contrast `(mass_target - mass_distractor)` normalized over
    `content_masks[i]` so `AttnScopedKeyTap` isolates true entity-mover heads rather than
    averaging uniformly over all heads.
    """
    if not attn_rows:
        raise ValueError("attn_rows must be non-empty.")
    torch.manual_seed(int(seed))
    n_heads = int(np.asarray(attn_rows[0]).shape[0])
    # Precompute per-example per-head normalized target/distractor masses: (N, H)
    m_tgt = np.zeros((len(attn_rows), n_heads), dtype=np.float32)
    m_dis = np.zeros((len(attn_rows), n_heads), dtype=np.float32)
    valid_rows = 0
    for i, aw_raw in enumerate(attn_rows):
        aw = np.asarray(aw_raw, dtype=np.float32)  # (H, T)
        cm = np.asarray(content_masks[i], dtype=bool)
        tm = np.asarray(target_masks[i], dtype=bool) & cm
        dm = np.asarray(distractor_masks[i], dtype=bool) & cm
        if aw.ndim != 2 or aw.shape[0] != n_heads or not np.any(tm) or not np.any(dm):
            continue
        aw_m = np.where(cm[None, :], np.maximum(aw, 0.0), 0.0)
        denom = np.maximum(aw_m.sum(axis=-1, keepdims=True), 1e-8)
        aw_n = aw_m / denom
        m_tgt[valid_rows] = aw_n[:, tm].sum(axis=-1)
        m_dis[valid_rows] = aw_n[:, dm].sum(axis=-1)
        valid_rows += 1

    if valid_rows == 0:
        unif = np.full((n_heads,), 1.0 / max(1, n_heads), dtype=np.float32)
        return unif, {
            "n_valid_prompts": 0,
            "n_active_heads": n_heads,
            "mean_contrast": 0.0,
            "uniform_mean_contrast": 0.0,
            "top_heads": list(range(min(4, n_heads))),
            "fp16_bytes": int(n_heads * 2),
        }

    mt = torch.from_numpy(m_tgt[:valid_rows])  # (N, H)
    md = torch.from_numpy(m_dis[:valid_rows])  # (N, H)
    diff_mat = mt - md
    unif_contrast = float(diff_mat.mean().item())

    theta = nn.Parameter(torch.zeros(n_heads, dtype=torch.float32))
    opt = torch.optim.Adam([theta], lr=float(lr))
    temp = max(float(entmax_temp), 1e-3)
    for _ in range(int(steps)):
        opt.zero_grad()
        omega = entmax_15(theta / temp, dim=0)
        contrast = diff_mat @ omega  # (N,)
        loss = F.softplus(-4.0 * contrast).mean() - 0.5 * contrast.mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        omega_np = entmax_15(theta / temp, dim=0).cpu().numpy().astype(np.float32)
        mean_contrast = float((diff_mat @ torch.from_numpy(omega_np)).mean().item())

    active = [int(h) for h in range(n_heads) if float(omega_np[h]) > 1e-4]
    order = np.argsort(-omega_np, kind="stable")
    top_heads = [int(h) for h in order[: min(4, n_heads)]]
    return omega_np, {
        "n_valid_prompts": int(valid_rows),
        "n_active_heads": len(active),
        "mean_contrast": round(mean_contrast, 5),
        "uniform_mean_contrast": round(unif_contrast, 5),
        "top_heads": top_heads,
        "top_weights": [round(float(omega_np[h]), 4) for h in top_heads],
        "fp16_bytes": int(n_heads * 2),
    }


def build_cal_dual_entity_prompts(
    snapshot: Dict[str, Any],
    cal_fold_entities: Sequence[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build position-balanced dual-entity calibration prompts strictly from `CAL_NULL` pairs.

    Zero overlap with `IN_DB` / `OOD` entities and zero `EVAL` template reuse.
    """
    stored_rels = list(snapshot["stored_relations"])
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for e in cal_fold_entities:
        by_dom.setdefault(str(e["domain"]), []).append(e)

    prompts: List[Dict[str, str]] = []
    for dom in sorted(by_dom):
        ents = by_dom[dom]
        if len(ents) < 2:
            continue
        dom_rel = stored_rels[0] if dom == "cinema" else (stored_rels[2] if dom == "literature" else stored_rels[4])
        rs = _rel_surface(dom_rel)
        for i in range(len(ents)):
            e1 = str(ents[i]["label"])
            e2 = str(ents[(i + 1) % len(ents)]["label"])
            if e1 == e2:
                continue
            # Position-balanced: target second ("Comparing e1 and e2, identify the rel of e2.")
            prompts.append({
                "prompt": wrap_qa(f"Comparing {e1} and {e2}, identify the {rs} of {e2}."),
                "target": e2,
                "distractor": e1,
                "domain": dom,
                "relation": dom_rel,
                "position": "second",
            })
            # Position-balanced: target first ("Identify the rel of e1, rather than e2.")
            prompts.append({
                "prompt": wrap_qa(f"Identify the {rs} of {e1}, rather than {e2}."),
                "target": e1,
                "distractor": e2,
                "domain": dom,
                "relation": dom_rel,
                "position": "first",
            })
    return prompts


# ---------------------------------------------------------------------------
# 7. Disjoint 3-Fold Entity-Grouped CAL Splits + CAL_NULL Self-Alias Pairs
# ---------------------------------------------------------------------------

def build_disjoint_cal_folds(
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    *,
    n_folds: int = 3,
    seed: int = 7,
) -> Dict[str, Any]:
    """Build strictly disjoint entity-grouped calibration folds + zero-overlap assertions.

    Partitions:
      - `cal_null_entities` (36 -> 3 folds x 12, 4 per domain)
      - `F_cal` (36 -> 3 x 12)
      - `R_cal` (36 -> 3 x 12)
      - `L_cal` (12 -> 3 x 4)
      - `AXIS1_FORMAT_BALANCED_CAL` sub-pools (each -> 3 disjoint folds)
      - `cal_null_alias_pairs` (real Wikidata aliases on 34/36 `cal_null_entities`,
        strictly disjoint from `in_db_entities` and `wiki_alias_items`).
    """
    rng = np.random.default_rng(int(seed))
    cal_null_ents = list(snapshot["cal_null_entities"])
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for e in cal_null_ents:
        by_dom.setdefault(str(e["domain"]), []).append(e)

    ent_folds: List[List[Dict[str, Any]]] = [[] for _ in range(n_folds)]
    for dom in sorted(by_dom):
        items = list(by_dom[dom])
        perm = rng.permutation(len(items))
        for rank_i, idx in enumerate(perm):
            ent_folds[rank_i % n_folds].append(items[int(idx)])

    def _split_seq(seq: Sequence[Any]) -> List[List[Any]]:
        items = list(seq)
        perm = rng.permutation(len(items))
        out: List[List[Any]] = [[] for _ in range(n_folds)]
        for rank_i, idx in enumerate(perm):
            out[rank_i % n_folds].append(items[int(idx)])
        return out

    f_cal_folds = _split_seq(bench.get("F_cal", []))
    r_cal_folds = _split_seq(bench.get("R_cal", []))
    l_cal_folds = _split_seq([str(x)[:180] for x in bench.get("L_cal", [])])
    ax1 = bench.get("AXIS1_FORMAT_BALANCED_CAL", {})
    ax1_folds: List[List[Any]] = [[] for _ in range(n_folds)]
    for key in ("neg_short_wh", "neg_completions", "pos_verbose_yn", "pos_completions"):
        parts = _split_seq(ax1.get(key, []))
        for fi in range(n_folds):
            ax1_folds[fi].extend(parts[fi])

    # Build CAL_NULL real Wikidata self-alias pairs (disjoint from IN_DB & wiki_alias_items!)
    stored_rels = list(snapshot["stored_relations"])
    fit_frames = [f["template"] for f in snapshot["templates"]["train_frames"]]
    cal_frames = [f["template"] for f in snapshot["templates"]["cal_frames"]]
    alias_pairs: List[Dict[str, Any]] = []
    for e_idx, e in enumerate(cal_null_ents):
        aliases = [str(a).strip() for a in e.get("aliases", []) if str(a).strip() and str(a).strip().lower() != str(e["label"]).lower()]
        if not aliases:
            continue
        dom_rel = stored_rels[0] if e["domain"] == "cinema" else (stored_rels[2] if e["domain"] == "literature" else stored_rels[4])
        r_s = _rel_surface(dom_rel)
        canon_prompt = wrap_qa(fit_frames[0].format(rel=r_s, ent=e["label"]))
        for a_idx, al in enumerate(aliases):
            tmpl = cal_frames[a_idx % len(cal_frames)]
            alias_pairs.append({
                "qid": e["qid"],
                "entity": e["label"],
                "alias": al,
                "domain": e["domain"],
                "relation": dom_rel,
                "canon_prompt": canon_prompt,
                "alias_prompt": wrap_qa(tmpl.format(rel=r_s, ent=al)),
            })

    # Programmatic zero-overlap audit against EVAL splits and across CAL folds
    in_qids = {e["qid"] for e in snapshot["in_db_entities"]}
    ood_qids = {e["qid"] for e in snapshot["ood_entities"]}
    old_qids = {e["qid"] for e in snapshot["old_world_popular"]}
    cn_qids = {e["qid"] for e in cal_null_ents}
    assert cn_qids.isdisjoint(in_qids), "CAL_NULL overlaps IN_DB!"
    assert cn_qids.isdisjoint(ood_qids), "CAL_NULL overlaps OOD!"
    assert cn_qids.isdisjoint(old_qids), "CAL_NULL overlaps OLD_WORLD!"

    seen_fold_qids: set[str] = set()
    for fi, fold_ents in enumerate(ent_folds):
        fq = {e["qid"] for e in fold_ents}
        assert fq.isdisjoint(seen_fold_qids), f"CAL fold {fi} shares entity with earlier fold!"
        seen_fold_qids.update(fq)

    l_eval_set = {str(x)[:180] for x in bench.get("L_eval", [])}
    l_cal_set = {s for fl in l_cal_folds for s in fl}
    assert l_cal_set.isdisjoint(l_eval_set), "L_cal overlaps L_eval!"

    r_eval_set = {it.prompt for it in bench.get("R_eval", [])}
    r_cal_set = {it.prompt for fl in r_cal_folds for it in fl}
    assert r_cal_set.isdisjoint(r_eval_set), "R_cal overlaps R_eval!"

    f_eval_set = {it.prompt for it in bench.get("F_eval", [])}
    f_cal_set = {it.prompt for fl in f_cal_folds for it in fl}
    assert f_cal_set.isdisjoint(f_eval_set), "F_cal overlaps F_eval!"

    return {
        "n_folds": n_folds,
        "cal_null_folds": ent_folds,
        "F_cal_folds": f_cal_folds,
        "R_cal_folds": r_cal_folds,
        "L_cal_folds": l_cal_folds,
        "AXIS1_folds": ax1_folds,
        "cal_null_alias_pairs": alias_pairs,
        "all_clean": True,
    }


# ---------------------------------------------------------------------------
# 8. Standardized Linear Relation Probe & Multi-Layer `DecoupledTapGate`
# ---------------------------------------------------------------------------

@dataclass
class LayerRelProbe:
    """Single-layer standardized linear relation probe reading `mlp_u[t_last]` (or pooled)."""
    layer: int
    scaler_mean: np.ndarray     # (d,) float32
    scaler_scale: np.ndarray    # (d,) float32
    weight: np.ndarray          # (d,) float32
    bias: float
    z_fit_mean: float = 0.0
    z_fit_std: float = 1.0
    pool_mode: Literal["last", "mean", "max"] = "last"

    def predict_raw_logits(self, X: np.ndarray) -> np.ndarray:
        xa = np.asarray(X, dtype=np.float32)
        if xa.ndim == 1:
            xa = xa[None, :]
        z = (xa - self.scaler_mean[None, :]) / np.maximum(self.scaler_scale[None, :], 1e-8)
        return (z @ self.weight + float(self.bias)).astype(np.float32)

    def predict_norm_logits(self, X: np.ndarray) -> np.ndarray:
        raw = self.predict_raw_logits(X)
        return ((raw - self.z_fit_mean) / max(self.z_fit_std, 1e-6)).astype(np.float32)

    def predict_torch_norm(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        mu = torch.as_tensor(self.scaler_mean, dtype=torch.float32, device=xf.device)
        sc = torch.as_tensor(self.scaler_scale, dtype=torch.float32, device=xf.device).clamp_min(1e-8)
        w = torch.as_tensor(self.weight, dtype=torch.float32, device=xf.device)
        raw = ((xf - mu) / sc) @ w + float(self.bias)
        return (raw - float(self.z_fit_mean)) / max(float(self.z_fit_std), 1e-6)

    def fp16_bytes(self) -> int:
        # Only need merged linear vector w' = w/scale and b' = b - sum(mu*w/scale) + norm stats
        return int((self.weight.size + 4) * 2)


def fit_layer_rel_probe(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    layer: int,
    *,
    c_reg: float = 0.05,
    pool_mode: Literal["last", "mean", "max"] = "last",
    seed: int = 7,
) -> LayerRelProbe:
    scaler = StandardScaler().fit(X_fit)
    xs = scaler.transform(X_fit)
    clf = _make_logreg(
        alpha=1.0 / max(float(c_reg), 1e-6), max_iter=500, class_weight="balanced"
    ).fit(xs, y_fit)
    raw = clf.decision_function(xs).astype(np.float32)
    z_m = float(raw.mean())
    z_s = float(raw.std()) if float(raw.std()) > 1e-6 else 1.0
    return LayerRelProbe(
        layer=int(layer),
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        weight=clf.coef_.reshape(-1).astype(np.float32),
        bias=float(clf.intercept_.reshape(-1)[0]),
        z_fit_mean=z_m,
        z_fit_std=z_s,
        pool_mode=pool_mode,
    )


def _calibrate_two_stage_thresholds(
    g_pos: np.ndarray,
    g_neg: np.ndarray,
    k_pos: np.ndarray,
    k_neg: np.ndarray,
    *,
    target_g_tpr: float = 0.95,
    target_k_tpr: float = 0.95,
) -> Tuple[float, float]:
    """Calibrate `(tau_g, tau_k)` strictly on out-of-fold CAL logits."""
    gp = np.asarray(g_pos, dtype=np.float64)
    gn = np.asarray(g_neg, dtype=np.float64)
    q_g = max(0.0, min(1.0, 1.0 - float(target_g_tpr)))
    pos_qg = float(np.quantile(gp, q_g)) if gp.size else 0.0
    neg_p95g = float(np.quantile(gn, 0.95)) if gn.size else 0.0
    tau_g = neg_p95g + 0.25 * (pos_qg - neg_p95g) if pos_qg >= neg_p95g else pos_qg

    kp = np.asarray(k_pos, dtype=np.float64)
    kn = np.asarray(k_neg, dtype=np.float64)
    q_k = max(0.0, min(1.0, 1.0 - float(target_k_tpr)))
    pos_qk = float(np.quantile(kp, q_k)) if kp.size else 0.0
    neg_p95k = float(np.quantile(kn, 0.95)) if kn.size else 0.0
    tau_k = neg_p95k + 0.25 * (pos_qk - neg_p95k) if pos_qk >= neg_p95k else pos_qk
    return float(tau_g), float(tau_k)


def _normalize_weights(weights: Sequence[float]) -> List[float]:
    w = [max(0.0, float(x)) for x in weights]
    s = sum(w)
    if s <= 1e-12:
        return [1.0 / max(1, len(w))] * len(w)
    return [x / s for x in w]


@dataclass
class DecoupledTapGate:
    """Strictly causal 1-pass runtime gate with KV-cache multi-token latching.

    Supports arbitrary sparse subsets `rel_layers` and `key_layers` (all `<= min(L_write)`),
    optional cross-layer `attn_scope_layer <= min(L_write)`, ABTT normalizers, and
    optional `DynamicDepthRouterMargin`.
    """
    name: str
    write_layers: List[int]
    rel_layers: List[int]
    rel_weights: List[float]
    rel_probes: Dict[int, LayerRelProbe]
    key_layers: List[int]
    key_weights: List[float]
    key_banks: Dict[int, np.ndarray]          # {li: (N_ent, d) normalized transformed keys}
    key_normalizers: Dict[int, ABTTNormalizer]
    key_h0_mean: Dict[int, float]
    key_h0_std: Dict[int, float]
    tau_g: float
    tau_k: float
    tok: Any = None
    key_scope: Literal["all_tok_mask", "clause_window", "attn_mean", "attn_topm"] = "all_tok_mask"
    attn_scope_layer: Optional[int] = None
    attn_head_weights: Optional[np.ndarray] = None
    attn_top_m: int = 3
    dynamic_router: Optional["DynamicDepthRouterMargin"] = None
    enforce_causal: bool = True
    rel_pool_mode: Literal["last", "mean", "max"] = "last"
    _metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rel_weights = _normalize_weights(self.rel_weights)
        self.key_weights = _normalize_weights(self.key_weights)
        if self.enforce_causal:
            assert_causal_ordering(
                self.key_layers,
                self.rel_layers,
                self.write_layers,
                attn_scope_layer=self.attn_scope_layer,
            )

    def overhead_bytes_fp16(self, *, key_mode: str = "dedup_fp16", jl_dim: int = 64) -> Dict[str, int]:
        rel_b = sum(self.rel_probes[li].fp16_bytes() for li in self.rel_layers)
        abtt_b = sum(self.key_normalizers[li].fp16_bytes() for li in self.key_layers if li in self.key_normalizers)
        router_b = self.dynamic_router.fp16_bytes() if self.dynamic_router is not None else 0
        key_b = 0
        for li in self.key_layers:
            km = self.key_banks[li]
            n_ent, dim = int(km.shape[0]), int(km.shape[1])
            if key_mode == "dedup_fp16":
                key_b += n_ent * dim * 2
            elif key_mode == "jl64_fp16":
                key_b += n_ent * jl_dim * 2
            elif key_mode == "sign_1bit":
                key_b += n_ent * ((dim + 7) // 8)
            else:
                raise ValueError(f"Unknown key_mode: {key_mode!r}")
        return {
            "g_rel_bytes": rel_b,
            "abtt_bytes": abtt_b,
            "router_bytes": router_b,
            "k_train_bytes": key_b,
            "total_bytes": rel_b + abtt_b + router_b + key_b + 16,
        }

    def score_cached(
        self,
        rel_feats_by_layer: Dict[Any, np.ndarray],
        key_tok_cos_by_layer: Dict[int, List[np.ndarray]],
        content_masks: Sequence[np.ndarray],
        *,
        attn_rows_by_layer: Optional[Dict[int, List[np.ndarray]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fast CPU scoring over pre-extracted causal activation banks.

        `rel_feats_by_layer` may be keyed by `int` layer `li` or `(int(li), pool_mode)`.
        Returns `(g_score, k_score, fired_bool)` each shape `(N,)`.
        """
        n = len(content_masks)
        g_mat = np.zeros((n, len(self.rel_layers)), dtype=np.float32)
        for ci, li in enumerate(self.rel_layers):
            probe = self.rel_probes[li]
            pm = probe.pool_mode or self.rel_pool_mode
            feat = rel_feats_by_layer[(li, pm)] if (li, pm) in rel_feats_by_layer else rel_feats_by_layer[li]
            g_mat[:, ci] = probe.predict_norm_logits(feat)

        k_mat = np.zeros((n, len(self.key_layers)), dtype=np.float32)
        k_margin_mat = np.zeros((n, len(self.key_layers)), dtype=np.float32)
        for ci, li in enumerate(self.key_layers):
            mu0 = float(self.key_h0_mean.get(li, 0.0))
            sd0 = max(float(self.key_h0_std.get(li, 1.0)), 1e-6)
            for qi in range(n):
                cos_row = key_tok_cos_by_layer[li][qi]
                if cos_row.ndim == 2:
                    # (T, N_ent): compute max & top1-top2 margin
                    max_tok = cos_row.max(axis=1)
                    aw = attn_rows_by_layer[self.attn_scope_layer][qi] if (attn_rows_by_layer and self.attn_scope_layer in attn_rows_by_layer) else None
                    sc, best_t = score_key_tokens_with_scope(
                        max_tok, content_masks[qi], scope=self.key_scope, attn_weights=aw,
                        head_weights=self.attn_head_weights, top_m=self.attn_top_m,
                    )
                    if cos_row.shape[1] >= 2:
                        top2 = np.partition(cos_row[best_t], -2)[-2:]
                        k_margin_mat[qi, ci] = float(top2[1] - top2[0])
                else:
                    aw = attn_rows_by_layer[self.attn_scope_layer][qi] if (attn_rows_by_layer and self.attn_scope_layer in attn_rows_by_layer) else None
                    sc, _ = score_key_tokens_with_scope(
                        cos_row, content_masks[qi], scope=self.key_scope, attn_weights=aw,
                        head_weights=self.attn_head_weights, top_m=self.attn_top_m,
                    )
                k_mat[qi, ci] = (sc - mu0) / sd0

        if self.dynamic_router is not None:
            attn_ent = np.zeros((n,), dtype=np.float32)
            if attn_rows_by_layer and self.attn_scope_layer in attn_rows_by_layer:
                for qi in range(n):
                    aw = np.asarray(attn_rows_by_layer[self.attn_scope_layer][qi], dtype=np.float32)
                    p = aw.mean(axis=0) if aw.ndim == 2 else aw
                    p = np.where(content_masks[qi], np.maximum(p, 0.0), 0.0)
                    s = float(p.sum())
                    if s > 1e-12:
                        p = p / s
                        attn_ent[qi] = float(-(p * np.log(np.maximum(p, 1e-12))).sum())
            g_score, k_score = self.dynamic_router.route_and_score(
                g_mat, k_mat, k_margin_mat, attn_ent,
                base_rel_w=np.asarray(self.rel_weights, dtype=np.float32),
                base_key_w=np.asarray(self.key_weights, dtype=np.float32),
            )
        else:
            g_score = g_mat @ np.asarray(self.rel_weights, dtype=np.float32)
            k_score = k_mat @ np.asarray(self.key_weights, dtype=np.float32)

        fired = (g_score >= float(self.tau_g)) & (k_score >= float(self.tau_k))
        return g_score, k_score, fired

    @contextmanager
    def attach_1pass(
        self,
        model: nn.Module,
        cartridge: DBCartridge,
        *,
        tokenizer: Any = None,
        attention_mask_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None,
        input_ids_fn: Optional[Callable[[], Optional[torch.Tensor]]] = None,
        bypass_all: bool = False,
    ) -> Iterator[Dict[str, Any]]:
        """Attach 1-pass causal gate + parallel cartridge hooks with KV-cache multi-token latch.

        During `model.generate(use_cache=True)`:
          - On prefill (`seq_len > 1`): computes `[B, 1, 1]` `(g_score, k_score, gamma)` strictly
            at `l <= min(L_write)` and latches `state["latched_gamma"]`.
          - On decode (`seq_len == 1`): reuses `state["latched_gamma"]` so multi-token answers
            never drop `gamma -> 0` mid-value!
        """
        tok_use = tokenizer if tokenizer is not None else self.tok
        all_layers = get_transformer_layers(model)
        l0 = min(int(li) for li in self.write_layers)
        if self.enforce_causal:
            assert_causal_ordering(
                self.key_layers, self.rel_layers, self.write_layers,
                attn_scope_layer=self.attn_scope_layer,
            )

        state: Dict[str, Any] = {
            "latched_gamma": None,
            "latched_g": None,
            "latched_k": None,
            "prefill_calls": 0,
            "decode_calls": 0,
            "u_rel": {},
            "u_key": {},
            "attn_row": None,
            "seq_len": 0,
            "is_prefill": True,
            "last_gamma_mean": 0.0,
        }

        rel_set = set(int(li) for li in self.rel_layers)
        key_set = set(int(li) for li in self.key_layers)
        hook_layers = sorted(rel_set | key_set)
        handles: List[Any] = []

        # Cache normalized key banks on layer devices
        k_bank_dev: Dict[int, torch.Tensor] = {}
        for li in self.key_layers:
            ldev = all_layers[li].mlp.down_proj.weight.device
            k_bank_dev[li] = torch.as_tensor(self.key_banks[li], dtype=torch.float32, device=ldev)

        def _compute_latched_decision(bsz: int, dev: torch.device) -> torch.Tensor:
            if bypass_all:
                g_val = torch.full((bsz,), -1e4, dtype=torch.float32, device=dev)
                k_val = torch.full((bsz,), -1e4, dtype=torch.float32, device=dev)
                gam = torch.zeros((bsz, 1, 1), dtype=torch.float32, device=dev)
                state["latched_g"] = g_val
                state["latched_k"] = k_val
                state["latched_gamma"] = gam
                state["last_gamma_mean"] = 0.0
                return gam

            ids_cur = input_ids_fn() if input_ids_fn is not None else None
            am_cur = attention_mask_fn() if attention_mask_fn is not None else None
            seqlen = int(state["seq_len"])
            if ids_cur is not None and tok_use is not None and ids_cur.shape[1] == seqlen:
                cmask = build_content_token_mask(
                    tok_use,
                    ids_cur,
                    am_cur,
                    strip_qa_wrapper=True,
                    clause_window=(self.key_scope == "clause_window"),
                ).to(dev)
            elif am_cur is not None and am_cur.shape[1] == seqlen:
                cmask = am_cur.bool().to(dev)
            else:
                cmask = torch.ones((bsz, seqlen), dtype=torch.bool, device=dev)

            g_cols = []
            for li in self.rel_layers:
                u_r = state["u_rel"][li].to(dev)  # [B, T, d]
                pm = self.rel_probes[li].pool_mode or self.rel_pool_mode
                if pm == "last":
                    vec = u_r[:, -1, :]
                else:
                    cf = cmask.unsqueeze(-1).float()
                    if pm == "mean":
                        vec = (u_r * cf).sum(dim=1) / cf.sum(dim=1).clamp_min(1.0)
                    else:
                        vec = u_r.masked_fill(~cmask.unsqueeze(-1), -1e9).max(dim=1).values
                g_cols.append(self.rel_probes[li].predict_torch_norm(vec))
            g_mat = torch.stack(g_cols, dim=-1)  # [B, |R|]

            k_cols = []
            km_cols = []
            aw_all = state["attn_row"]  # [B, H, T] or None
            for li in self.key_layers:
                u_k = state["u_key"][li].to(dev)  # [B, T, d]
                normer = self.key_normalizers.get(li)
                u_n = normer.transform_torch(u_k, normalize=True) if normer is not None else F.normalize(u_k.float(), dim=-1)
                K_t = k_bank_dev[li].to(dev)  # [N_ent, d]
                cos_all = torch.matmul(u_n, K_t.T)  # [B, T, N_ent]
                max_cos_t = cos_all.max(dim=-1).values  # [B, T]
                mu0 = float(self.key_h0_mean.get(li, 0.0))
                sd0 = max(float(self.key_h0_std.get(li, 1.0)), 1e-6)
                sc_list = []
                mg_list = []
                for bi in range(bsz):
                    m_b = cmask[bi]
                    if not bool(m_b.any()):
                        m_b = torch.ones_like(m_b)
                    if aw_all is not None and self.key_scope in ("attn_mean", "attn_topm"):
                        aw_b = aw_all[bi].to(dev)
                        if self.attn_head_weights is not None:
                            hw = torch.as_tensor(self.attn_head_weights, dtype=torch.float32, device=dev)
                            hw = hw / hw.sum().clamp_min(1e-8)
                            a_t = (hw.unsqueeze(1) * aw_b).sum(dim=0)
                        else:
                            a_t = aw_b.mean(dim=0)
                        a_m = torch.where(m_b, a_t.clamp_min(0.0), torch.zeros_like(a_t))
                        a_s = a_m.sum()
                        if float(a_s.item()) <= 1e-12:
                            masked = max_cos_t[bi].masked_fill(~m_b, -1e9)
                            bt = int(masked.argmax().item())
                            sc_v = masked[bt]
                        elif self.key_scope == "attn_mean":
                            a_norm = a_m / a_s
                            sc_v = (a_norm * max_cos_t[bi]).sum()
                            bt = int(a_norm.argmax().item())
                        else:
                            a_norm = a_m / a_s
                            vi = torch.nonzero(m_b, as_tuple=False).squeeze(-1)
                            mm = max(1, min(int(self.attn_top_m), int(vi.numel())))
                            top_idx = vi[torch.argsort(a_norm[vi], descending=True)[:mm]]
                            best_sub = top_idx[max_cos_t[bi, top_idx].argmax()]
                            bt = int(best_sub.item())
                            sc_v = max_cos_t[bi, bt]
                    else:
                        masked = max_cos_t[bi].masked_fill(~m_b, -1e9)
                        bt = int(masked.argmax().item())
                        sc_v = masked[bt]
                    sc_list.append((sc_v - mu0) / sd0)
                    if cos_all.shape[-1] >= 2:
                        top2 = torch.topk(cos_all[bi, bt], k=2).values
                        mg_list.append(top2[0] - top2[1])
                    else:
                        mg_list.append(torch.tensor(0.0, device=dev))
                k_cols.append(torch.stack(sc_list))
                km_cols.append(torch.stack(mg_list))
            k_mat = torch.stack(k_cols, dim=-1)  # [B, |K|]
            km_mat = torch.stack(km_cols, dim=-1)

            if self.dynamic_router is not None:
                attn_ent = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                if aw_all is not None:
                    for bi in range(bsz):
                        p = aw_all[bi].to(dev).mean(dim=0)
                        m_b = cmask[bi]
                        p = torch.where(m_b, p.clamp_min(0.0), torch.zeros_like(p))
                        s = p.sum()
                        if float(s.item()) > 1e-12:
                            p = p / s
                            attn_ent[bi] = -(p * p.clamp_min(1e-12).log()).sum()
                g_np, k_np = self.dynamic_router.route_and_score(
                    g_mat.cpu().numpy(), k_mat.cpu().numpy(), km_mat.cpu().numpy(), attn_ent.cpu().numpy(),
                    base_rel_w=np.asarray(self.rel_weights, dtype=np.float32),
                    base_key_w=np.asarray(self.key_weights, dtype=np.float32),
                )
                g_val = torch.as_tensor(g_np, dtype=torch.float32, device=dev)
                k_val = torch.as_tensor(k_np, dtype=torch.float32, device=dev)
            else:
                rw_t = torch.as_tensor(self.rel_weights, dtype=torch.float32, device=dev)
                kw_t = torch.as_tensor(self.key_weights, dtype=torch.float32, device=dev)
                g_val = g_mat @ rw_t
                k_val = k_mat @ kw_t

            gam = ((g_val >= float(self.tau_g)) & (k_val >= float(self.tau_k))).float().view(bsz, 1, 1)
            state["latched_g"] = g_val
            state["latched_k"] = k_val
            state["latched_gamma"] = gam
            state["last_gamma_mean"] = float(gam.mean().item())
            return gam

        try:
            # Optional attention-scope pre-hook (must satisfy attn_scope_layer <= l0)
            if self.attn_scope_layer is not None:
                a_li = int(self.attn_scope_layer)
                attn_mod = all_layers[a_li].self_attn

                def _attn_pre(mod: nn.Module, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                    hs = kwargs.get("hidden_states", args[0] if len(args) >= 1 else None)
                    if hs is None or hs.ndim != 3 or hs.shape[1] <= 1:
                        return
                    pos_emb = kwargs.get("position_embeddings", args[1] if len(args) >= 2 else None)
                    am = kwargs.get("attention_mask", args[2] if len(args) >= 3 else None)
                    fb_am = attention_mask_fn() if attention_mask_fn is not None else None
                    state["attn_row"] = compute_last_token_attn_row(
                        mod, hs.detach(), pos_emb, am, fallback_amask=fb_am
                    ).detach()

                handles.append(attn_mod.register_forward_pre_hook(_attn_pre, with_kwargs=True))

            # Pre-MLP hooks on active tap layers (all <= l0)
            first_tap = min(hook_layers) if hook_layers else l0
            for li in hook_layers:
                u_mod = get_mlp_u_hook_module(all_layers[li])

                def _cap_u(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    x = inp[0]
                    if idx == first_tap:
                        seqlen = int(x.shape[1]) if x.ndim == 3 else 1
                        state["seq_len"] = seqlen
                        if seqlen > 1 or state["latched_gamma"] is None:
                            state["is_prefill"] = True
                            state["prefill_calls"] += 1
                            state["u_rel"].clear()
                            state["u_key"].clear()
                            state["latched_gamma"] = None
                        else:
                            state["is_prefill"] = False
                            state["decode_calls"] += 1
                    if state["is_prefill"]:
                        xd = x.detach().float()
                        if idx in rel_set:
                            state["u_rel"][idx] = xd
                        if idx in key_set:
                            state["u_key"][idx] = xd

                handles.append(u_mod.register_forward_pre_hook(_cap_u))

            # Zero-mutation parallel cartridge hooks on L_write
            for li, pr, delta in cartridge.iter_proj_deltas():
                mod = getattr(all_layers[li].mlp, pr)
                d_t = delta.to(device=mod.weight.device, dtype=torch.float32)

                def _cart_hook(
                    _m: nn.Module,
                    inp: Tuple[Any, ...],
                    out: torch.Tensor,
                    dt: torch.Tensor = d_t,
                ) -> torch.Tensor:
                    x = inp[0]
                    gam = state["latched_gamma"]
                    if gam is None:
                        gam = _compute_latched_decision(int(x.shape[0]), x.device)
                    gam_d = gam.to(device=out.device, dtype=torch.float32)
                    d_out = (x.float() @ dt.T) * gam_d
                    return out + d_out.to(dtype=out.dtype)

                handles.append(mod.register_forward_hook(_cart_hook))

            yield state
        finally:
            for h in handles:
                h.remove()


# ---------------------------------------------------------------------------
# 9. Trainable `JointTapGate` (entmax_1.5 + L2,1 group-lasso + IRM penalty)
# ---------------------------------------------------------------------------

def fit_joint_tap_gate_rel(
    X_fit_by_layer: Dict[int, np.ndarray],
    y_fit: np.ndarray,
    frame_ids_fit: np.ndarray,
    X_opt_by_layer: Dict[int, np.ndarray],
    y_opt: np.ndarray,
    *,
    layers: Sequence[int],
    steps: int = 350,
    lr: float = 0.03,
    l21_weight: float = 0.05,
    irm_weight: float = 0.25,
    entmax_temp_start: float = 1.5,
    entmax_temp_end: float = 0.4,
    depth_penalty: float = 0.0,
    num_layers_total: int = 24,
    seed: int = 7,
) -> Tuple[Dict[int, LayerRelProbe], np.ndarray, Dict[str, Any]]:
    """Jointly optimize RMS-normalized per-layer linear probes & sparse `entmax_1.5` layer weights.

    Trains on `X_fit` (`fit_frames`) using balanced BCE + cross-template IRM logit-variance
    penalty + L2,1 group-lasso across layers, while optimizing sparse layer selector `phi_rel`
    directly on out-of-template `X_opt` (`cal_frames`) via pairwise AUC + balanced BCE.
    """
    torch.manual_seed(int(seed))
    l_list = [int(li) for li in layers]
    n_l = len(l_list)

    scalers: Dict[int, StandardScaler] = {}
    xf_list: List[torch.Tensor] = []
    xo_list: List[torch.Tensor] = []
    for li in l_list:
        sc = StandardScaler().fit(X_fit_by_layer[li])
        scalers[li] = sc
        xf_list.append(torch.from_numpy(sc.transform(X_fit_by_layer[li]).astype(np.float32)))
        xo_list.append(torch.from_numpy(sc.transform(X_opt_by_layer[li]).astype(np.float32)))

    # Initialize probes cleanly from L2-regularized LogReg directions (normalized)
    w_params: List[nn.Parameter] = []
    b_params: List[nn.Parameter] = []
    for ci, li in enumerate(l_list):
        d = xf_list[ci].shape[1]
        clf = _make_logreg(alpha=20.0, max_iter=300, class_weight="balanced").fit(
            xf_list[ci].numpy(), y_fit
        )
        w0 = torch.from_numpy(clf.coef_.reshape(-1).astype(np.float32))
        w0 = w0 / w0.norm().clamp_min(1e-6)
        b0 = float(clf.intercept_.reshape(-1)[0]) * 0.05
        w_params.append(nn.Parameter(w0))
        b_params.append(nn.Parameter(torch.tensor(b0, dtype=torch.float32)))

    phi = nn.Parameter(torch.zeros(n_l, dtype=torch.float32))
    scale_g = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    yf_t = torch.from_numpy(np.asarray(y_fit, dtype=np.float32))
    yo_t = torch.from_numpy(np.asarray(y_opt, dtype=np.float32))
    fids = np.asarray(frame_ids_fit, dtype=np.int64)
    uniq_fids = [int(f) for f in np.unique(fids) if int(f) >= 0]

    # Balanced class weights
    pos_w_f = float((yf_t <= 0.5).sum() / max(1.0, float((yf_t > 0.5).sum())))
    pos_w_o = float((yo_t <= 0.5).sum() / max(1.0, float((yo_t > 0.5).sum())))
    sw_f = torch.where(yf_t > 0.5, torch.full_like(yf_t, pos_w_f), torch.ones_like(yf_t))
    sw_o = torch.where(yo_t > 0.5, torch.full_like(yo_t, pos_w_o), torch.ones_like(yo_t))

    opt_w = torch.optim.Adam(w_params + b_params + [scale_g], lr=float(lr))
    opt_phi = torch.optim.Adam([phi], lr=float(lr) * 1.5)

    depths_t = torch.tensor([li / max(1.0, float(num_layers_total - 1)) for li in l_list], dtype=torch.float32)

    for step in range(int(steps)):
        frac = step / max(1, int(steps) - 1)
        temp = float(entmax_temp_start) * ((float(entmax_temp_end) / max(float(entmax_temp_start), 1e-4)) ** frac)
        alpha = entmax_15(phi / max(temp, 1e-3), dim=0)

        # Inner step: update RMS-normalized layer directions w_l on FIT frames + IRM + L2,1
        opt_w.zero_grad()
        z_fit_cols = []
        l21_pen = torch.tensor(0.0)
        irm_pen = torch.tensor(0.0)
        for ci in range(n_l):
            wn = w_params[ci] / (w_params[ci].norm() / math.sqrt(float(w_params[ci].numel()))).clamp_min(1e-6)
            zl = (xf_list[ci] @ wn + b_params[ci]) / math.sqrt(float(xf_list[ci].shape[1]))
            z_fit_cols.append(zl)
            l21_pen = l21_pen + alpha[ci].detach() * w_params[ci].norm()
            if len(uniq_fids) >= 2:
                # Cross-template logit mean variance for positives and negatives (IRM-style invariance)
                p_means = []
                n_means = []
                for fid in uniq_fids:
                    fm = torch.from_numpy(fids == fid)
                    pm = fm & (yf_t > 0.5)
                    nm = fm & (yf_t <= 0.5)
                    if bool(pm.any()):
                        p_means.append(zl[pm].mean())
                    if bool(nm.any()):
                        n_means.append(zl[nm].mean())
                if len(p_means) >= 2:
                    irm_pen = irm_pen + alpha[ci].detach() * torch.stack(p_means).var(unbiased=False)
                if len(n_means) >= 2:
                    irm_pen = irm_pen + alpha[ci].detach() * torch.stack(n_means).var(unbiased=False)

        z_fit_mix = (torch.stack(z_fit_cols, dim=-1) @ alpha.detach()) * scale_g.clamp(0.2, 10.0)
        bce_fit = (F.binary_cross_entropy_with_logits(z_fit_mix, yf_t, reduction="none") * sw_f).mean()
        loss_w = bce_fit + float(l21_weight) * (l21_pen / max(1, n_l)) + float(irm_weight) * irm_pen
        loss_w.backward()
        opt_w.step()

        # Outer step: update sparse layer selector phi directly on disjoint OPT frames (cal_frames)
        opt_phi.zero_grad()
        alpha_o = entmax_15(phi / max(temp, 1e-3), dim=0)
        z_opt_cols = []
        for ci in range(n_l):
            with torch.no_grad():
                wn = w_params[ci] / (w_params[ci].norm() / math.sqrt(float(w_params[ci].numel()))).clamp_min(1e-6)
                zf_c = (xf_list[ci] @ wn + b_params[ci]) / math.sqrt(float(xf_list[ci].shape[1]))
                zm = zf_c.mean()
                zs = zf_c.std().clamp_min(1e-6)
                zo_c = ((xo_list[ci] @ wn + b_params[ci]) / math.sqrt(float(xo_list[ci].shape[1])) - zm) / zs
            z_opt_cols.append(zo_c)
        z_opt_mix = torch.stack(z_opt_cols, dim=-1) @ alpha_o
        loss_phi = (
            _pairwise_auc_loss(z_opt_mix, yo_t, margin_scale=2.0)
            + 0.5 * (F.binary_cross_entropy_with_logits(z_opt_mix * 2.0, yo_t, reduction="none") * sw_o).mean()
            + float(depth_penalty) * (alpha_o * depths_t).sum()
        )
        loss_phi.backward()
        opt_phi.step()

    with torch.no_grad():
        alpha_final = entmax_15(phi / max(float(entmax_temp_end), 1e-3), dim=0).cpu().numpy().astype(np.float32)

    probes: Dict[int, LayerRelProbe] = {}
    with torch.no_grad():
        for ci, li in enumerate(l_list):
            wn = w_params[ci] / (w_params[ci].norm() / math.sqrt(float(w_params[ci].numel()))).clamp_min(1e-6)
            denom = math.sqrt(float(xf_list[ci].shape[1]))
            w_eff = (wn / denom).cpu().numpy().astype(np.float32)
            b_eff = float(b_params[ci].item() / denom)
            zf_c = (xf_list[ci].numpy() @ w_eff + b_eff).astype(np.float32)
            zm = float(zf_c.mean())
            zs = float(zf_c.std()) if float(zf_c.std()) > 1e-6 else 1.0
            probes[li] = LayerRelProbe(
                layer=li,
                scaler_mean=scalers[li].mean_.astype(np.float32),
                scaler_scale=scalers[li].scale_.astype(np.float32),
                weight=w_eff,
                bias=b_eff,
                z_fit_mean=zm,
                z_fit_std=zs,
            )

    active = [l_list[i] for i, w in enumerate(alpha_final) if w > 1e-4]
    meta = {
        "n_active_layers": len(active),
        "active_layers": active,
        "alpha_weights": {l_list[i]: round(float(alpha_final[i]), 4) for i in range(n_l)},
        "entmax_sparsity": round(float(np.mean(alpha_final <= 1e-4)), 4),
    }
    return probes, alpha_final, meta


def fit_joint_tap_gate_rel_multipool(
    X_fit_by_cand: Dict[Tuple[int, str], np.ndarray],
    y_fit: np.ndarray,
    frame_ids_fit: np.ndarray,
    X_opt_by_cand: Dict[Tuple[int, str], np.ndarray],
    y_opt: np.ndarray,
    *,
    candidates: Sequence[Tuple[int, str]],
    steps: int = 350,
    lr: float = 0.03,
    l21_weight: float = 0.05,
    irm_weight: float = 0.25,
    entmax_temp_start: float = 1.5,
    entmax_temp_end: float = 0.4,
    depth_penalty: float = 0.0,
    num_layers_total: int = 24,
    seed: int = 7,
) -> Tuple[Dict[Tuple[int, str], LayerRelProbe], np.ndarray, List[Tuple[int, str]], Dict[str, Any]]:
    """Optimize `JointTapGate` jointly across `(layer, pool_mode)` candidates (e.g. `last` & `mean`).

    Maps each candidate cleanly to a virtual index so `fit_joint_tap_gate_rel` is reused directly,
    then sets each output probe's true `.layer` and `.pool_mode`.
    """
    cands = [(int(li), str(pm)) for li, pm in candidates]
    xf_virt = {i: X_fit_by_cand[c] for i, c in enumerate(cands)}
    xo_virt = {i: X_opt_by_cand[c] for i, c in enumerate(cands)}
    probes_virt, alpha, meta = fit_joint_tap_gate_rel(
        xf_virt, y_fit, frame_ids_fit, xo_virt, y_opt,
        layers=list(range(len(cands))),
        steps=steps, lr=lr, l21_weight=l21_weight, irm_weight=irm_weight,
        entmax_temp_start=entmax_temp_start, entmax_temp_end=entmax_temp_end,
        depth_penalty=depth_penalty, num_layers_total=max(1, len(cands)),
        seed=seed,
    )
    probes_out: Dict[Tuple[int, str], LayerRelProbe] = {}
    for i, (li, pm) in enumerate(cands):
        pv = probes_virt[i]
        probes_out[(li, pm)] = LayerRelProbe(
            layer=li,
            scaler_mean=pv.scaler_mean,
            scaler_scale=pv.scaler_scale,
            weight=pv.weight,
            bias=pv.bias,
            z_fit_mean=pv.z_fit_mean,
            z_fit_std=pv.z_fit_std,
            pool_mode=pm,  # type: ignore[arg-type]
        )
    active_cands = [cands[i] for i, w in enumerate(alpha) if w > 1e-4]
    meta_out = {
        "n_active_layers": len(active_cands),
        "active_candidates": [f"L{li}:{pm}" for li, pm in active_cands],
        "alpha_weights": {f"L{cands[i][0]}:{cands[i][1]}": round(float(alpha[i]), 4) for i in range(len(cands))},
        "entmax_sparsity": meta["entmax_sparsity"],
    }
    return probes_out, alpha, cands, meta_out


def fit_joint_tap_gate_key(
    S_opt_by_layer: Dict[int, np.ndarray],
    y_opt: np.ndarray,
    *,
    layers: Sequence[int],
    alias_pos_by_layer: Optional[Dict[int, np.ndarray]] = None,
    alias_neg_by_layer: Optional[Dict[int, np.ndarray]] = None,
    alias_weight: float = 0.50,
    steps: int = 300,
    lr: float = 0.05,
    entmax_temp_start: float = 1.5,
    entmax_temp_end: float = 0.4,
    seed: int = 7,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Optimize sparse `entmax_1.5` key-layer weights with `CAL_NULL` self-alias AUC term."""
    torch.manual_seed(int(seed))
    l_list = [int(li) for li in layers]
    n_l = len(l_list)
    s_mat = torch.from_numpy(np.stack([S_opt_by_layer[li] for li in l_list], axis=-1).astype(np.float32))
    yo_t = torch.from_numpy(np.asarray(y_opt, dtype=np.float32))

    has_alias = (
        alias_pos_by_layer is not None
        and alias_neg_by_layer is not None
        and len(alias_pos_by_layer.get(l_list[0], ())) > 0
        and len(alias_neg_by_layer.get(l_list[0], ())) > 0
    )
    if has_alias:
        ap = torch.from_numpy(np.stack([alias_pos_by_layer[li] for li in l_list], axis=-1).astype(np.float32))  # type: ignore[index]
        an = torch.from_numpy(np.stack([alias_neg_by_layer[li] for li in l_list], axis=-1).astype(np.float32))  # type: ignore[index]
        ya = torch.cat([torch.ones(ap.shape[0]), torch.zeros(an.shape[0])], dim=0)
        sa = torch.cat([ap, an], dim=0)

    psi = nn.Parameter(torch.zeros(n_l, dtype=torch.float32))
    opt = torch.optim.Adam([psi], lr=float(lr))
    for step in range(int(steps)):
        frac = step / max(1, int(steps) - 1)
        temp = float(entmax_temp_start) * ((float(entmax_temp_end) / max(float(entmax_temp_start), 1e-4)) ** frac)
        beta = entmax_15(psi / max(temp, 1e-3), dim=0)
        opt.zero_grad()
        s_mix = s_mat @ beta
        loss = _pairwise_auc_loss(s_mix, yo_t, margin_scale=2.0)
        if has_alias and alias_weight > 0.0:
            a_mix = sa @ beta
            loss = loss + float(alias_weight) * _pairwise_auc_loss(a_mix, ya, margin_scale=2.0)
        loss.backward()
        opt.step()

    with torch.no_grad():
        beta_final = entmax_15(psi / max(float(entmax_temp_end), 1e-3), dim=0).cpu().numpy().astype(np.float32)

    active = [l_list[i] for i, w in enumerate(beta_final) if w > 1e-4]
    return beta_final, {
        "n_active_layers": len(active),
        "active_layers": active,
        "beta_weights": {l_list[i]: round(float(beta_final[i]), 4) for i in range(n_l)},
        "entmax_sparsity": round(float(np.mean(beta_final <= 1e-4)), 4),
    }


def prune_topk_weights(layers: Sequence[int], weights: Sequence[float], k: int) -> Tuple[List[int], List[float]]:
    pairs = sorted(zip([int(li) for li in layers], [float(w) for w in weights]), key=lambda kv: -kv[1])
    kept = pairs[: max(1, int(k))]
    k_layers = [li for li, _ in kept]
    k_weights = _normalize_weights([w for _, w in kept])
    return k_layers, k_weights


# ---------------------------------------------------------------------------
# 10. Low-Parameter `DynamicDepthRouterMargin` (<32 scalar params total!)
# ---------------------------------------------------------------------------

@dataclass
class DynamicDepthRouterMargin:
    """Template-agnostic dynamic depth router using 4 scalar certainty features per branch.

    Features per candidate layer `l`:
      - Relation branch: `[|z_rel_l|, attn_entropy]` -> 2 weights + per-layer bias
      - Key branch:      `[s_key_l, key_margin_top1_top2_l, attn_entropy]` -> 3 weights + per-layer bias
    Total parameters for 4 candidate layers: `2 + 3 + 4 + 4 = 13` scalars (`< 32` bytes fp16!).
    """
    w_rel_feat: np.ndarray     # (2,) float32
    b_rel_layer: np.ndarray    # (n_rel,) float32
    w_key_feat: np.ndarray     # (3,) float32
    b_key_layer: np.ndarray    # (n_key,) float32
    temp: float = 1.0

    def fp16_bytes(self) -> int:
        return int((self.w_rel_feat.size + self.b_rel_layer.size + self.w_key_feat.size + self.b_key_layer.size + 1) * 2)

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        z = x - x.max(axis=-1, keepdims=True)
        e = np.exp(np.clip(z, -20.0, 20.0))
        return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)

    def route_rel(
        self,
        g_mat: np.ndarray,
        attn_ent: np.ndarray,
        *,
        base_rel_w: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n, n_r = g_mat.shape
        ent_r = np.broadcast_to(attn_ent[:, None], (n, n_r))
        r_logits = (
            self.b_rel_layer[None, :]
            + self.w_rel_feat[0] * np.abs(g_mat)
            + self.w_rel_feat[1] * ent_r
        ) / max(self.temp, 1e-3)
        if base_rel_w is not None:
            r_logits = r_logits + np.log(np.maximum(base_rel_w[None, :], 1e-6))
        a_r = self._softmax(r_logits)
        return (a_r * g_mat).sum(axis=-1).astype(np.float32)

    def route_key(
        self,
        k_mat: np.ndarray,
        k_margin_mat: np.ndarray,
        attn_ent: np.ndarray,
        *,
        base_key_w: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        n, n_k = k_mat.shape
        ent_k = np.broadcast_to(attn_ent[:, None], (n, n_k))
        k_logits = (
            self.b_key_layer[None, :]
            + self.w_key_feat[0] * k_mat
            + self.w_key_feat[1] * k_margin_mat
            + self.w_key_feat[2] * ent_k
        ) / max(self.temp, 1e-3)
        if base_key_w is not None:
            k_logits = k_logits + np.log(np.maximum(base_key_w[None, :], 1e-6))
        a_k = self._softmax(k_logits)
        return (a_k * k_mat).sum(axis=-1).astype(np.float32)

    def route_and_score(
        self,
        g_mat: np.ndarray,
        k_mat: np.ndarray,
        k_margin_mat: np.ndarray,
        attn_ent: np.ndarray,
        *,
        base_rel_w: Optional[np.ndarray] = None,
        base_key_w: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return (
            self.route_rel(g_mat, attn_ent, base_rel_w=base_rel_w),
            self.route_key(k_mat, k_margin_mat, attn_ent, base_key_w=base_key_w),
        )

    @classmethod
    def fit(
        cls,
        g_mat: np.ndarray,
        y_rel: np.ndarray,
        k_mat: np.ndarray,
        k_margin_mat: np.ndarray,
        y_key: np.ndarray,
        attn_ent: Optional[np.ndarray] = None,
        *,
        attn_ent_key: Optional[np.ndarray] = None,
        l2_reg: float = 0.25,
        steps: int = 250,
        lr: float = 0.05,
        seed: int = 7,
    ) -> "DynamicDepthRouterMargin":
        torch.manual_seed(int(seed))
        n_g, n_r = g_mat.shape
        n_k, n_kl = k_mat.shape
        g_t = torch.from_numpy(g_mat.astype(np.float32))
        yr_t = torch.from_numpy(y_rel.astype(np.float32))
        k_t = torch.from_numpy(k_mat.astype(np.float32))
        km_t = torch.from_numpy(k_margin_mat.astype(np.float32))
        yk_t = torch.from_numpy(y_key.astype(np.float32))

        if attn_ent is None or len(attn_ent) != n_g:
            er_t = torch.zeros((n_g,), dtype=torch.float32)
        else:
            er_t = torch.from_numpy(attn_ent.astype(np.float32))

        if attn_ent_key is not None and len(attn_ent_key) == n_k:
            ek_t = torch.from_numpy(attn_ent_key.astype(np.float32))
        elif attn_ent is not None and len(attn_ent) == n_k:
            ek_t = torch.from_numpy(attn_ent.astype(np.float32))
        else:
            ek_t = torch.zeros((n_k,), dtype=torch.float32)

        wr = nn.Parameter(torch.zeros(2))
        br = nn.Parameter(torch.zeros(n_r))
        wk = nn.Parameter(torch.zeros(3))
        bk = nn.Parameter(torch.zeros(n_kl))
        opt = torch.optim.Adam([wr, br, wk, bk], lr=float(lr))

        for _ in range(int(steps)):
            opt.zero_grad()
            rl = br.unsqueeze(0) + wr[0] * g_t.abs() + wr[1] * er_t.unsqueeze(1)
            kl = bk.unsqueeze(0) + wk[0] * k_t + wk[1] * km_t + wk[2] * ek_t.unsqueeze(1)
            ar = F.softmax(rl, dim=-1)
            ak = F.softmax(kl, dim=-1)
            gs = (ar * g_t).sum(dim=-1)
            ks = (ak * k_t).sum(dim=-1)
            loss = (
                _pairwise_auc_loss(gs, yr_t, margin_scale=2.0)
                + _pairwise_auc_loss(ks, yk_t, margin_scale=2.0)
                + float(l2_reg) * (wr.pow(2).sum() + wk.pow(2).sum() + 0.25 * (br.pow(2).sum() + bk.pow(2).sum()))
            )
            loss.backward()
            opt.step()

        return cls(
            w_rel_feat=wr.detach().cpu().numpy().astype(np.float32),
            b_rel_layer=br.detach().cpu().numpy().astype(np.float32),
            w_key_feat=wk.detach().cpu().numpy().astype(np.float32),
            b_key_layer=bk.detach().cpu().numpy().astype(np.float32),
            temp=1.0,
        )


# ---------------------------------------------------------------------------
# 11. Unconfounded Layer-Selection Utilities & Cross-Schema Depth Transfer
# ---------------------------------------------------------------------------

def select_best_coupled_layer(
    g_opt_by_layer: Dict[int, np.ndarray],
    y_rel_opt: np.ndarray,
    k_opt_by_layer: Dict[int, np.ndarray],
    y_key_opt: np.ndarray,
    layers: Sequence[int],
    *,
    alias_pos_by_layer: Optional[Dict[int, np.ndarray]] = None,
    alias_neg_by_layer: Optional[Dict[int, np.ndarray]] = None,
    alias_weight: float = 0.25,
) -> Tuple[int, Dict[int, float]]:
    """Select single coupled layer `l*` maximizing `min(rel_AUROC, key_AUROC) + alias_weight * alias_AUROC`."""
    scores: Dict[int, float] = {}
    for li in layers:
        r_au = _safe_auroc(y_rel_opt, g_opt_by_layer[li])
        k_au = _safe_auroc(y_key_opt, k_opt_by_layer[li])
        al_au = 0.0
        if alias_pos_by_layer and alias_neg_by_layer and li in alias_pos_by_layer and len(alias_pos_by_layer[li]):
            ya = np.concatenate([np.ones(len(alias_pos_by_layer[li])), np.zeros(len(alias_neg_by_layer[li]))])
            sa = np.concatenate([alias_pos_by_layer[li], alias_neg_by_layer[li]])
            al_au = _safe_auroc(ya, sa)
        scores[int(li)] = min(r_au, k_au) + float(alias_weight) * al_au
    best_l = max(sorted(scores), key=lambda li: scores[li])
    return best_l, scores


def select_best_decoupled_layers(
    g_opt_by_layer: Dict[int, np.ndarray],
    y_rel_opt: np.ndarray,
    k_opt_by_layer: Dict[int, np.ndarray],
    y_key_opt: np.ndarray,
    layers: Sequence[int],
    *,
    k_top: int = 1,
    alias_pos_by_layer: Optional[Dict[int, np.ndarray]] = None,
    alias_neg_by_layer: Optional[Dict[int, np.ndarray]] = None,
    alias_weight: float = 0.50,
    shift_penalty_by_layer: Optional[Dict[int, float]] = None,
    shift_weight: float = 0.02,
) -> Tuple[List[int], List[int], Dict[int, float], Dict[int, float]]:
    """Exact discrete `CAL-Select-k1/k2` choosing top-`k_top` layers per branch strictly on CAL_OPT."""
    rel_sc: Dict[int, float] = {}
    key_sc: Dict[int, float] = {}
    for li in layers:
        r_au = _safe_auroc(y_rel_opt, g_opt_by_layer[li])
        sh = float(shift_penalty_by_layer.get(int(li), 0.0)) if shift_penalty_by_layer else 0.0
        rel_sc[int(li)] = r_au - float(shift_weight) * sh

        k_au = _safe_auroc(y_key_opt, k_opt_by_layer[li])
        al_au = 0.0
        if alias_pos_by_layer and alias_neg_by_layer and li in alias_pos_by_layer and len(alias_pos_by_layer[li]):
            ya = np.concatenate([np.ones(len(alias_pos_by_layer[li])), np.zeros(len(alias_neg_by_layer[li]))])
            sa = np.concatenate([alias_pos_by_layer[li], alias_neg_by_layer[li]])
            al_au = _safe_auroc(ya, sa)
        key_sc[int(li)] = k_au + float(alias_weight) * al_au

    top_rel = sorted(rel_sc, key=lambda li: (-rel_sc[li], -li))[: max(1, int(k_top))]
    top_key = sorted(key_sc, key=lambda li: (-key_sc[li], li))[: max(1, int(k_top))]
    return top_key, top_rel, key_sc, rel_sc


def zero_shot_cross_schema_transfer(
    src_rel_layer_auroc: Dict[int, float],
    src_key_layer_auroc: Dict[int, float],
    target_layers: Sequence[int],
    *,
    num_layers_total: int,
) -> Tuple[int, int]:
    """Select `(l_key, l_rel)` strictly from source schemas (e.g. `cinema+literature`) and transfer zero-shot."""
    avail = [int(li) for li in target_layers]
    best_k = max(avail, key=lambda li: (src_key_layer_auroc.get(li, 0.0), -li))
    best_r = max(avail, key=lambda li: (src_rel_layer_auroc.get(li, 0.0), li))
    return best_k, best_r


# ---------------------------------------------------------------------------
# 12. Entity-Clustered Statistical Tests (`B8`)
# ---------------------------------------------------------------------------

def clustered_paired_bootstrap_ci(
    metric_fn: Callable[[np.ndarray], float],
    entity_ids: Sequence[Any],
    *,
    n_boot: int = 10000,
    seed: int = 7,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Entity-clustered paired bootstrap returning `(point_est, ci_lo, ci_hi)`.

    Resamples whole entity QIDs with replacement so correlated `(rel_first, ent_first)`
    and multi-relation rows remain coupled inside every bootstrap replicate.
    """
    ents = np.asarray(entity_ids)
    uniq = np.unique(ents)
    idx_by_ent = {u: np.flatnonzero(ents == u) for u in uniq}
    all_idx = np.arange(len(ents))
    point = float(metric_fn(all_idx))
    if len(uniq) <= 1:
        return point, point, point

    rng = np.random.default_rng(int(seed))
    boot = np.empty(int(n_boot), dtype=np.float64)
    n_u = len(uniq)
    for bi in range(int(n_boot)):
        picks = rng.integers(0, n_u, size=n_u)
        sample_idx = np.concatenate([idx_by_ent[uniq[p]] for p in picks])
        boot[bi] = float(metric_fn(sample_idx))
    lo = float(np.quantile(boot, alpha * 0.5))
    hi = float(np.quantile(boot, 1.0 - alpha * 0.5))
    return point, lo, hi


def entity_paired_wilcoxon(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    entity_ids: Sequence[Any],
) -> Dict[str, float]:
    """Aggregate paired observations to entity means first, then run Wilcoxon signed-rank test."""
    from scipy.stats import wilcoxon

    va = np.asarray(vals_a, dtype=np.float64)
    vb = np.asarray(vals_b, dtype=np.float64)
    ents = np.asarray(entity_ids)
    uniq = np.unique(ents)
    diffs = np.array([va[ents == u].mean() - vb[ents == u].mean() for u in uniq], dtype=np.float64)
    nz = diffs[np.abs(diffs) > 1e-12]
    if nz.size == 0:
        return {"mean_diff": 0.0, "n_entities": float(len(uniq)), "n_nonzero": 0.0, "p_value": 1.0}
    res = wilcoxon(nz, alternative="two-sided")
    return {
        "mean_diff": round(float(diffs.mean()), 5),
        "n_entities": float(len(uniq)),
        "n_nonzero": float(nz.size),
        "p_value": round(float(res.pvalue), 6),
    }


def classify_regime_verdict(
    *,
    tap_ood_auroc: float,
    tap_pool5_auroc: float,
    tap_prose_block: float,
    tap_ood_abs90: float,
    tap_pool5_abs90: float,
    tap_gated_em90: float,
    tap_gated_alias_em90: float,
    pin_up_ood_auroc: float,
    pin_up_pool5_auroc: float,
    pin_up_prose_block: float,
    pin_up_ood_abs90: float,
    pin_up_pool5_abs90: float,
    pin_up_gated_em90: float,
    pin_up_gated_alias_em90: float,
    coup_ood_auroc: float,
    coup_pool5_auroc: float,
    coup_ood_abs90: float,
    coup_pool5_abs90: float,
    oracle_min_auroc: float,
    post_write_pool5_auroc: Optional[float] = None,
    boot_ci_lo_vs_pin: float = 0.0,
    boot_ci_lo_vs_coup: float = 0.0,
) -> str:
    """Carbon H4 pre-registered regime classification against unconfounded controls."""
    tap_min_au = min(tap_ood_auroc, tap_pool5_auroc)
    pin_min_au = min(pin_up_ood_auroc, pin_up_pool5_auroc)
    coup_min_au = min(coup_ood_auroc, coup_pool5_auroc)

    tap_min_abs = min(tap_ood_abs90, tap_pool5_abs90)
    pin_min_abs = min(pin_up_ood_abs90, pin_up_pool5_abs90)
    coup_min_abs = min(coup_ood_abs90, coup_pool5_abs90)

    non_inf = (tap_gated_em90 >= pin_up_gated_em90 - 0.025) and (tap_gated_alias_em90 >= pin_up_gated_alias_em90 - 0.025)

    # Check causal horizon limitation first for early write bands
    if (
        oracle_min_auroc < 0.90
        and post_write_pool5_auroc is not None
        and post_write_pool5_auroc >= 0.95
    ):
        return "CAUSAL_HORIZON_LIMITED"

    if (
        ((tap_min_au - max(pin_min_au, coup_min_au) >= 0.03) or (tap_min_abs - max(pin_min_abs, coup_min_abs) >= 0.05))
        and non_inf
        and boot_ci_lo_vs_pin > 0.0
        and boot_ci_lo_vs_coup > 0.0
    ):
        return "DECOUPLED_WIN"

    if (oracle_min_auroc - tap_min_au) >= 0.05:
        return "TRAINABLE_GAP"

    if (
        pin_up_ood_auroc >= 0.95
        and pin_up_pool5_auroc >= 0.95
        and pin_up_prose_block >= 0.90
        and (tap_min_au - pin_min_au) < 0.02
    ):
        return "FIXED_SUFFICIENT"

    return "MIXED_TRADEOFF"
