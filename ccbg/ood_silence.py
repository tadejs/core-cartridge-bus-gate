"""Experiment 22: OOD-Silence Regularization & Index-Free Provenance (K_train = None, 0 KB).

Implements:
  - Live composed SwiGLU delta-MLP relative-energy silencing (`compute_ood_silence_loss`)
    with zero-double-forward CPU caching (`precompute_ood_base_cache`) and early-stop hook
    (`_StopAfterDBBand`) when `kl_weight == 0.0`.
  - Optional reverse/forward OOD output-KL anchor with exact 2-D/3-D token reduction
    (Red-Team Check #5).
  - Factorized 1-pass exact composed `ΔMLP` relative write extractor (`extract_composed_rel_write`).
  - Strict 6-way disjointness auditor (`audit_ood_silence_zero_overlap`), distribution matcher
    (`match_ood_silence_distribution`), and symmetric prompt builder (`build_ood_silence_prompts`).
  - Exact byte/KB footprint accounting (`compute_footprint_accounting`).
"""
from __future__ import annotations

import hashlib
import json
import math
import string
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmarks import wrap_qa
from .env import get_model_device, get_transformer_layers, safe_kl_div

DEFAULT_TRAIN_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "Identify the {rel} of {ent}."),
    ("ent_first", "For {ent}, identify the {rel}."),
)

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "under",
    "about", "after", "before", "between", "through", "during", "without", "within",
    "among", "upon", "also", "more", "most", "very", "just", "than", "then", "them",
    "they", "their", "there", "here", "where", "when", "what", "which", "who", "whom",
    "whose", "will", "would", "could", "should", "have", "has", "had", "been", "were",
    "being", "does", "done", "each", "some", "many", "much", "other", "such", "only",
    "same", "first", "last", "part", "story", "tale", "film", "movie", "book", "novel",
    "city", "town", "saint", "house", "club", "group", "team", "band", "company",
    "center", "centre", "institute", "university", "college", "school", "museum",
    "library", "society", "association", "foundation", "corporation", "international",
    "national", "american", "british", "french", "german", "italian", "spanish",
    "world", "state", "united", "north", "south", "east", "west", "new", "old", "great",
})

_SNAPSHOT_SPLITS: Tuple[str, ...] = (
    "in_db_entities",
    "cal_null_entities",
    "ood_entities",
    "old_world_popular",
    "cf_entities",
)


class _StopAfterDBBand(Exception):
    """Internal control-flow signal raised after `max(db_layers)` to skip tail layers & `lm_head`."""


# ---------------------------------------------------------------------------
# Configuration & Cache Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class OODSilenceConfig:
    weight: float = 0.0                                     # backward-compatible default
    kl_weight: float = 0.0
    kl_direction: Literal["reverse", "forward"] = "reverse"
    batch_size: int = 8
    token_mode: Literal["weighted_all", "ent_and_last", "all_non_pad"] = "weighted_all"
    crit_weight: float = 0.5
    eps: float = 1e-4
    warmup_frac: float = 0.10
    ramp_frac: float = 0.20
    margin_weight: float = 0.0                              # ablation-only
    margin_target: float = 0.10


@dataclass
class OODBaseCache:
    prompts: List[str]
    entities: List[str]
    token_ids: List[List[int]]
    ent_rel_pos: List[int]                                  # unpadded index in [0, T_i - 1]
    db_layers: Tuple[int, ...]
    y0: Dict[int, List[torch.Tensor]]                       # {li: [Tensor(T_i, d) fp16 cpu]}
    y0_denom: Dict[int, List[torch.Tensor]]                 # {li: [Tensor(T_i,) fp32 cpu]}
    log_p0_last: Optional[List[torch.Tensor]] = None        # [Tensor(V,) fp16 cpu] if kl_weight > 0
    eps: float = 1e-4
    strata: Optional[List[str]] = None                      # optional stratum label per prompt for balanced epochs


# ---------------------------------------------------------------------------
# Schedule & Helpers
# ---------------------------------------------------------------------------

def ood_ramp_multiplier(
    step: int,
    total_steps: int,
    *,
    warmup_frac: float = 0.10,
    ramp_frac: float = 0.20,
) -> float:
    """Piecewise-linear cold-start warmup & ramp schedule in `[0.0, 1.0]`."""
    if total_steps <= 0:
        return 1.0
    frac = float(step) / float(total_steps)
    w = float(warmup_frac)
    r = float(ramp_frac)
    if r <= 0.0:
        return 1.0 if frac >= w - 1e-12 else 0.0
    if frac <= w + 1e-12:
        return 0.0
    if frac >= (w + r) - 1e-12:
        return 1.0
    return float(max(0.0, min(1.0, (frac - w) / r)))


def _normalize_label(text: str) -> str:
    s = (text or "").lower().translate(_PUNCT_TABLE)
    return " ".join(s.split())


def _has_substring_overlap(a: str, b: str) -> bool:
    na = _normalize_label(a)
    nb = _normalize_label(b)
    if not na or not nb:
        return True
    if na == nb:
        return True
    if len(na) >= 3 and na in nb:
        return True
    if len(nb) >= 3 and nb in na:
        return True
    return False


def _extract_content_tokens(text: str, *, min_len: int = 4) -> Set[str]:
    norm = _normalize_label(text)
    return {
        tok
        for tok in norm.split()
        if len(tok) >= min_len and tok not in _STOPWORDS and any(ch.isalpha() for ch in tok)
    }


def _resolve_pad_id(tok: Any) -> int:
    """Resolve padding token ID safely, falling back to `eos_token_id` before `0` (NOTE-3)."""
    pid = getattr(tok, "pad_token_id", None)
    if pid is not None:
        return int(pid)
    eid = getattr(tok, "eos_token_id", None)
    if eid is not None:
        return int(eid)
    return 0


def _find_entity_rel_pos(
    tok: Any,
    prompt: str,
    entity: str,
    full_ids: Sequence[int],
    *,
    max_prompt_len: int = 160,
) -> int:
    """Locate the unpadded token index `[0, len(full_ids) - 1]` of the final token of `entity`.

    NOTE-3: Searches strictly after `'Question: '` when present so entities overlapping template
    prefix text cannot match early.
    """
    _ = max_prompt_len
    full_len = len(full_ids)
    if full_len <= 1:
        return 0
    search_start = 0
    q_marker = "Question: "
    q_idx = prompt.find(q_marker)
    if q_idx >= 0:
        search_start = q_idx + len(q_marker)
    idx = prompt.find(entity, search_start)
    if idx < 0:
        idx = prompt.lower().find(entity.lower(), search_start)
    if idx < 0 and search_start > 0:
        idx = prompt.find(entity)
        if idx < 0:
            idx = prompt.lower().find(entity.lower())
    if idx >= 0:
        pref_ids = tok.encode(prompt[: idx + len(entity)], add_special_tokens=True)
        pref_len = max(1, min(full_len, len(pref_ids)))
        return pref_len - 1
    # Fallback: match tokenized entity subsequence inside full_ids
    ids_list = list(full_ids)
    for cand in (f" {entity}", entity):
        e_ids = tok.encode(cand, add_special_tokens=False)
        if not e_ids:
            continue
        m = len(e_ids)
        for i in range(len(ids_list) - m + 1):
            if ids_list[i : i + m] == e_ids:
                return min(full_len - 1, i + m - 1)
    return max(0, min(full_len - 1, full_len - 2))


def _left_pad_batch(
    seqs: Sequence[Sequence[int]],
    pad_id: int,
    dev: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    mlen = max(len(s) for s in seqs)
    in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
    amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
    pads: List[int] = []
    for bi, s in enumerate(seqs):
        pad = mlen - len(s)
        in_ids[bi, pad:] = torch.tensor(s, dtype=torch.long)
        amask[bi, pad:] = 1
        pads.append(pad)
    return in_ids.to(dev), amask.to(dev), pads


def _run_model_forward(
    model: nn.Module,
    in_ids: torch.Tensor,
    amask: torch.Tensor,
    *,
    logits_to_keep: Optional[int] = None,
) -> Any:
    if logits_to_keep is not None:
        try:
            return model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=logits_to_keep)
        except TypeError:
            pass
    try:
        return model(input_ids=in_ids, attention_mask=amask, use_cache=False)
    except TypeError:
        return model(input_ids=in_ids, attention_mask=amask)


# ---------------------------------------------------------------------------
# 1. Zero-Double-Forward Base Cache & OOD-Silence Loss
# ---------------------------------------------------------------------------

@torch.no_grad()
def precompute_ood_base_cache(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    entities: Sequence[str],
    db_layers: Sequence[int],
    *,
    capture_last_log_probs: bool = False,
    special_ids: Sequence[int] = (),
    max_prompt_len: int = 160,
    batch_size: int = 32,
    eps: float = 1e-4,
) -> OODBaseCache:
    """Run one bare-model pre-pass caching unpadded CPU `y0`, `y0_denom`, `ent_rel_pos`, and optional `log_p0_last`."""
    _ = special_ids  # Accepted for signature parity; full-vocab log_softmax preserves EOS probability in KL.
    prompt_list = [str(p) for p in prompts]
    entity_list = [str(e) for e in entities]
    if len(prompt_list) != len(entity_list):
        raise ValueError(
            f"prompts ({len(prompt_list)}) and entities ({len(entity_list)}) must have equal length."
        )
    layers_sorted = tuple(sorted(set(int(li) for li in db_layers)))
    if not layers_sorted:
        raise ValueError("db_layers must be non-empty.")

    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)

    token_ids_list: List[List[int]] = []
    ent_rel_pos_list: List[int] = []
    for p, ent in zip(prompt_list, entity_list):
        ids = list(tok.encode(p, add_special_tokens=True))[: int(max_prompt_len)]
        if not ids:
            raise ValueError(f"Empty tokenization for OOD prompt: {p!r}")
        token_ids_list.append(ids)
        ent_rel_pos_list.append(
            _find_entity_rel_pos(tok, p, ent, ids, max_prompt_len=max_prompt_len)
        )

    y0: Dict[int, List[torch.Tensor]] = {li: [] for li in layers_sorted}
    y0_denom: Dict[int, List[torch.Tensor]] = {li: [] for li in layers_sorted}
    log_p0_last: Optional[List[torch.Tensor]] = [] if capture_last_log_probs else None
    max_db_layer = layers_sorted[-1]
    use_early_stop = not capture_last_log_probs
    eps_f = float(eps)

    for st in range(0, len(token_ids_list), max(1, int(batch_size))):
        b_seqs = token_ids_list[st : st + max(1, int(batch_size))]
        in_ids, amask, pads = _left_pad_batch(b_seqs, pad_id, dev)

        mlp_buf: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        for li in layers_sorted:
            def _cap_mlp(_m: Any, _inp: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                mlp_buf[idx] = t

            handles.append(all_layers[li].mlp.register_forward_hook(_cap_mlp))

        if use_early_stop:
            def _stop(_m: Any, _inp: Any, _out: Any) -> None:
                raise _StopAfterDBBand()

            handles.append(all_layers[max_db_layer].register_forward_hook(_stop))

        out_obj: Any = None
        try:
            try:
                out_obj = _run_model_forward(
                    model, in_ids, amask,
                    logits_to_keep=1 if capture_last_log_probs else None,
                )
            except _StopAfterDBBand:
                out_obj = None
        finally:
            for h in handles:
                h.remove()

        for li in layers_sorted:
            y_t = mlp_buf[li]
            for bi, pad in enumerate(pads):
                sl = y_t[bi, pad:, :].detach()
                sl_f = sl.float()
                denom = sl_f.pow(2).sum(dim=-1).clamp_min(eps_f).cpu()
                y0[li].append(sl.to(torch.float16).cpu())
                y0_denom[li].append(denom)

        if log_p0_last is not None:
            logits_last = out_obj.logits[:, -1, :].float()
            lp = F.log_softmax(logits_last, dim=-1).detach()
            for bi in range(len(b_seqs)):
                log_p0_last.append(lp[bi].to(torch.float16).cpu())

        mlp_buf.clear()

    return OODBaseCache(
        prompts=prompt_list,
        entities=entity_list,
        token_ids=token_ids_list,
        ent_rel_pos=ent_rel_pos_list,
        db_layers=layers_sorted,
        y0=y0,
        y0_denom=y0_denom,
        log_p0_last=log_p0_last,
        eps=eps_f,
        strata=None,
    )


def compute_ood_kl_loss(
    logits_ood: torch.Tensor,
    log_p_base: torch.Tensor,
    *,
    direction: Literal["reverse", "forward"] = "reverse",
) -> torch.Tensor:
    """Compute OOD output KL with exact `1 / (B * T)` reduction for both 2-D `[B, V]` and 3-D `[B, T, V]` tensors.

    Red-Team Check #5: avoids `F.kl_div(..., reduction='batchmean')` inflation on 3-D tensors.
    """
    logits_f = logits_ood.float()
    log_p_b = log_p_base.to(device=logits_f.device, dtype=torch.float32)
    log_p_patch = F.log_softmax(logits_f, dim=-1)

    if direction == "reverse":
        p_patch = log_p_patch.exp()
        log_p_b_clamped = log_p_b.clamp_min(-30.0)
        kl_per_tok = (p_patch * (log_p_patch - log_p_b_clamped)).sum(dim=-1)
        return kl_per_tok.mean()
    if direction == "forward":
        # exp(-inf) == 0.0; safe_kl_div masks p <= 0 and clamps log arg so zero NaNs occur.
        p_base = torch.exp(log_p_b)
        if logits_f.ndim == 3:
            return safe_kl_div(log_p_patch, p_base, reduction="batchmean") / float(max(1, logits_f.shape[1]))
        return safe_kl_div(log_p_patch, p_base, reduction="batchmean")
    raise ValueError(f"Unknown kl_direction={direction!r}; expected 'reverse' or 'forward'.")


def compute_ood_silence_loss(
    model: nn.Module,
    ood_cache: OODBaseCache,
    sample_indices: Sequence[int],
    *,
    pad_id: int,
    dev: torch.device,
    cfg: OODSilenceConfig,
    in_db_rel_write_mean: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run one live mounted forward pass on `sample_indices` and return `(loss_total, metrics)`.

    When `cfg.kl_weight == 0.0` (and `cfg.margin_weight == 0.0`), raises `_StopAfterDBBand` after
    `max(ood_cache.db_layers)` to skip remaining layers and `lm_head` with exact gradient parity.
    """
    idxs = [int(i) for i in sample_indices]
    if not idxs:
        zero = torch.tensor(0.0, device=dev, dtype=torch.float32)
        return zero, {
            "loss_total": 0.0,
            "loss_sil": 0.0,
            "loss_ood_kl": 0.0,
            "loss_margin": 0.0,
            "e_ent_mean": 0.0,
            "e_last_mean": 0.0,
            "e_all_mean": 0.0,
            "rel_write_ood_mean": 0.0,
        }

    if cfg.token_mode not in ("weighted_all", "ent_and_last", "all_non_pad"):
        raise ValueError(
            f"Unknown token_mode={cfg.token_mode!r}; expected 'weighted_all', 'ent_and_last', or 'all_non_pad'."
        )

    need_logits = float(cfg.kl_weight) > 0.0
    need_sil = (float(cfg.weight) > 0.0) or (float(cfg.margin_weight) > 0.0)
    if need_logits and ood_cache.log_p0_last is None:
        raise ValueError(
            "cfg.kl_weight > 0 requires OODBaseCache built with capture_last_log_probs=True."
        )

    all_layers = get_transformer_layers(model)
    layers_sorted = ood_cache.db_layers
    max_db_layer = layers_sorted[-1]
    use_early_stop = (float(cfg.kl_weight) == 0.0) and (float(cfg.margin_weight) == 0.0)

    b_seqs = [ood_cache.token_ids[si] for si in idxs]
    in_ids, amask, pads = _left_pad_batch(b_seqs, pad_id, dev)

    y_patch: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []
    if need_sil:
        for li in layers_sorted:
            def _cap_live(_m: Any, _inp: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                y_patch[idx] = t  # Keep autograd graph intact (NO .detach())

            handles.append(all_layers[li].mlp.register_forward_hook(_cap_live))

    if use_early_stop:
        def _stop(_m: Any, _inp: Any, _out: Any) -> None:
            raise _StopAfterDBBand()

        handles.append(all_layers[max_db_layer].register_forward_hook(_stop))

    out_obj: Any = None
    try:
        try:
            out_obj = _run_model_forward(
                model, in_ids, amask,
                logits_to_keep=1 if need_logits else None,
            )
        except _StopAfterDBBand:
            out_obj = None
    finally:
        for h in handles:
            h.remove()

    # Accumulate relative composed MLP delta energy strictly in float32 (only when needed; avoids 0.0 * inf = NaN)
    ent_vals: List[float] = []
    last_vals: List[float] = []
    all_vals: List[float] = []
    if need_sil:
        sil_terms: List[torch.Tensor] = []
        cw = float(cfg.crit_weight)
        loss_dev = y_patch[layers_sorted[0]].device

        for li in layers_sorted:
            yp_layer = y_patch[li]
            for bi, si in enumerate(idxs):
                pad = pads[bi]
                yp = yp_layer[bi, pad:, :].float()
                y0_t = ood_cache.y0[li][si].to(device=yp.device, dtype=torch.float32)
                denom = ood_cache.y0_denom[li][si].to(device=yp.device, dtype=torch.float32)
                e_tok = (yp - y0_t).pow(2).sum(dim=-1) / denom  # (T_i,)

                t_ent = int(ood_cache.ent_rel_pos[si])
                t_last = int(e_tok.shape[0]) - 1
                e_ent = e_tok[t_ent]
                e_last = e_tok[t_last]
                e_crit = 0.5 * (e_ent + e_last)
                e_all = e_tok.mean()

                if cfg.token_mode == "weighted_all":
                    e_b = cw * e_crit + (1.0 - cw) * e_all
                elif cfg.token_mode == "ent_and_last":
                    e_b = e_crit
                else:
                    e_b = e_all

                sil_terms.append(e_b.to(loss_dev))
                ent_vals.append(float(e_ent.detach().item()))
                last_vals.append(float(e_last.detach().item()))
                all_vals.append(float(e_all.detach().item()))

        loss_sil = torch.stack(sil_terms).mean()
        total = float(cfg.weight) * loss_sil
    else:
        loss_dev = dev
        loss_sil = torch.tensor(0.0, device=loss_dev, dtype=torch.float32)
        total = torch.tensor(0.0, device=loss_dev, dtype=torch.float32)

    loss_ood_kl = torch.tensor(0.0, device=loss_dev, dtype=torch.float32)
    if need_logits:
        assert ood_cache.log_p0_last is not None
        logits_last = out_obj.logits[:, -1, :].float()
        log_p_base = torch.stack(
            [ood_cache.log_p0_last[si] for si in idxs], dim=0
        ).to(device=logits_last.device, dtype=torch.float32)
        loss_ood_kl = compute_ood_kl_loss(
            logits_last, log_p_base, direction=cfg.kl_direction
        ).to(loss_dev)
        total = total + float(cfg.kl_weight) * loss_ood_kl

    loss_margin = torch.tensor(0.0, device=loss_dev, dtype=torch.float32)
    if float(cfg.margin_weight) > 0.0 and in_db_rel_write_mean is not None:
        r_ood = torch.sqrt(loss_sil.clamp_min(1e-12))
        r_in = in_db_rel_write_mean.to(device=loss_dev, dtype=torch.float32).clamp_max(
            float(cfg.margin_target)
        )
        loss_margin = F.relu(float(cfg.margin_target) - (r_in - r_ood))
        total = total + float(cfg.margin_weight) * loss_margin

    y_patch.clear()
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_sil": float(loss_sil.detach().item()),
        "loss_ood_kl": float(loss_ood_kl.detach().item()),
        "loss_margin": float(loss_margin.detach().item()),
        "e_ent_mean": float(np.mean(ent_vals)) if ent_vals else 0.0,
        "e_last_mean": float(np.mean(last_vals)) if last_vals else 0.0,
        "e_all_mean": float(np.mean(all_vals)) if all_vals else 0.0,
        "rel_write_ood_mean": float(math.sqrt(max(0.0, float(loss_sil.detach().item())))),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# 2. Factorized 1-Pass Exact Composed ΔMLP Relative Write Extractor
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_composed_rel_write(
    model: nn.Module,
    tok: Any,
    cartridge: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
    eps: float = 1e-4,
    ingress_gate: Any = None,
    apply_ingress_scale: bool = False,
) -> Dict[str, np.ndarray]:
    """Extract composed `ΔMLP` relative write features in 1 mounted forward pass (zero weight mutation).

    Uses exact SwiGLU factorization:
      `a0 = SiLU(g0) * u0`, `Δa = a_patch - a0`,
      `Δy_local = W_down @ Δa + ΔW_down @ a_patch`, `y_base_local = y_patch - Δy_local`,
      `r_{l, t} = ||Δy_local_{l, t}||_2 / (||y_base_local_{l, t}||_2 + eps)`.

    Returns dict with:
      - `rel_write_last`: `(N,)` float32
      - `rel_write_max`: `(N,)` float32
      - `rel_write_mean`: `(N,)` float32
      - `rel_write_layer_max`: `(N, |L|)` float32
      - `rel_write_layer_last`: `(N, |L|)` float32
    """
    prompt_list = [str(p) for p in prompts]
    db_layers = sorted(int(li) for li in cartridge.layers)
    n_p = len(prompt_list)
    n_l = len(db_layers)
    if n_p == 0 or n_l == 0:
        return {
            "rel_write_last": np.zeros((n_p,), dtype=np.float32),
            "rel_write_max": np.zeros((n_p,), dtype=np.float32),
            "rel_write_mean": np.zeros((n_p,), dtype=np.float32),
            "rel_write_layer_max": np.zeros((n_p, n_l), dtype=np.float32),
            "rel_write_layer_last": np.zeros((n_p, n_l), dtype=np.float32),
        }

    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    eps_f = float(eps)

    # Pre-load projection delta tensors on each layer's device
    d_down_map: Dict[int, torch.Tensor] = {}
    d_gate_map: Dict[int, torch.Tensor] = {}
    d_up_map: Dict[int, torch.Tensor] = {}
    for li in db_layers:
        mlp = all_layers[li].mlp
        d_dev = mlp.down_proj.weight.device
        d_down_map[li] = torch.as_tensor(cartridge.deltas[li], dtype=torch.float32, device=d_dev)
        pmap = cartridge.proj_deltas.get(li, {}) if cartridge.proj_deltas else {}
        if "gate_proj" in pmap and hasattr(mlp, "gate_proj"):
            g_dev = mlp.gate_proj.weight.device
            d_gate_map[li] = torch.as_tensor(pmap["gate_proj"], dtype=torch.float32, device=g_dev)
        if "up_proj" in pmap and hasattr(mlp, "up_proj"):
            u_dev = mlp.up_proj.weight.device
            d_up_map[li] = torch.as_tensor(pmap["up_proj"], dtype=torch.float32, device=u_dev)

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompt_list]
    rw_last = np.zeros((n_p,), dtype=np.float32)
    rw_max = np.zeros((n_p,), dtype=np.float32)
    rw_mean = np.zeros((n_p,), dtype=np.float32)
    rw_layer_max = np.zeros((n_p, n_l), dtype=np.float32)
    rw_layer_last = np.zeros((n_p, n_l), dtype=np.float32)

    for st in range(0, len(seqs), max(1, int(batch_size))):
        b_seqs = seqs[st : st + max(1, int(batch_size))]
        in_ids, amask, pads = _left_pad_batch(b_seqs, pad_id, dev)

        g0_buf: Dict[int, torch.Tensor] = {}
        u0_buf: Dict[int, torch.Tensor] = {}
        rw_buf: Dict[int, torch.Tensor] = {}
        pre_gate_buf: Dict[str, torch.Tensor] = {}
        handles: List[Any] = []

        if ingress_gate is not None and not getattr(ingress_gate, "include_post_tap", False):
            pre_li = int(ingress_gate.layers[0])

            def _pre_g(_m: Any, _i: Any, out: Any) -> None:
                t = out[0] if isinstance(out, tuple) else out
                _lg, pr = ingress_gate.score_hidden_tensor(t, use_tau=True)
                pre_gate_buf["probs"] = pr.detach()

            handles.append(all_layers[pre_li].register_forward_hook(_pre_g))

        for li in db_layers:
            mlp = all_layers[li].mlp
            has_g_or_u = (li in d_gate_map) or (li in d_up_map)

            if has_g_or_u and hasattr(mlp, "gate_proj"):
                D_g = d_gate_map.get(li)

                def _gh(
                    _m: Any,
                    inp: Tuple[Any, ...],
                    out: torch.Tensor,
                    idx: int = li,
                    D_t: Optional[torch.Tensor] = D_g,
                ) -> torch.Tensor:
                    g0_buf[idx] = out.detach().float()
                    if D_t is None:
                        return out
                    x = inp[0].detach().float()
                    dg = x @ D_t.T
                    if apply_ingress_scale and "probs" in pre_gate_buf:
                        sc = pre_gate_buf["probs"].to(device=dg.device, dtype=dg.dtype).unsqueeze(-1)
                        dg = dg * sc
                    return out + dg.to(out.dtype)

                handles.append(mlp.gate_proj.register_forward_hook(_gh))

            if has_g_or_u and hasattr(mlp, "up_proj"):
                D_u = d_up_map.get(li)

                def _uh(
                    _m: Any,
                    inp: Tuple[Any, ...],
                    out: torch.Tensor,
                    idx: int = li,
                    D_t: Optional[torch.Tensor] = D_u,
                ) -> torch.Tensor:
                    u0_buf[idx] = out.detach().float()
                    if D_t is None:
                        return out
                    x = inp[0].detach().float()
                    du = x @ D_t.T
                    if apply_ingress_scale and "probs" in pre_gate_buf:
                        sc = pre_gate_buf["probs"].to(device=du.device, dtype=du.dtype).unsqueeze(-1)
                        du = du * sc
                    return out + du.to(out.dtype)

                handles.append(mlp.up_proj.register_forward_hook(_uh))

            D_d = d_down_map[li]
            down_mod = mlp.down_proj

            def _dh(
                _m: Any,
                inp: Tuple[Any, ...],
                out: torch.Tensor,
                idx: int = li,
                D_t: torch.Tensor = D_d,
                dm: nn.Module = down_mod,
                need_da: bool = has_g_or_u,
            ) -> torch.Tensor:
                a_patch = inp[0].detach().float()
                dy_down = a_patch @ D_t.T
                if apply_ingress_scale and "probs" in pre_gate_buf:
                    sc = pre_gate_buf["probs"].to(device=dy_down.device, dtype=dy_down.dtype).unsqueeze(-1)
                    dy_down = dy_down * sc

                out_f = out.detach().float()
                if need_da and idx in g0_buf and idx in u0_buf:
                    a0 = F.silu(g0_buf[idx]) * u0_buf[idx]
                    da = a_patch - a0
                    w_down_da = F.linear(da.to(dtype=dm.weight.dtype), dm.weight).float()
                    dy_local = w_down_da + dy_down
                    y_base_local = out_f - w_down_da
                else:
                    dy_local = dy_down
                    y_base_local = out_f

                num = torch.linalg.norm(dy_local, dim=-1)
                den = torch.linalg.norm(y_base_local, dim=-1) + eps_f
                rw_buf[idx] = (num / den).cpu()
                return out + dy_down.to(out.dtype)

            handles.append(down_mod.register_forward_hook(_dh))

        try:
            try:
                _ = _run_model_forward(model, in_ids, amask)
            except _StopAfterDBBand:
                pass
        finally:
            for h in handles:
                h.remove()

        for bi, pad in enumerate(pads):
            gi = st + bi
            layer_seqs: List[torch.Tensor] = []
            for lj, li in enumerate(db_layers):
                r_tok = rw_buf[li][bi, pad:]  # (T_i,)
                rw_layer_max[gi, lj] = float(r_tok.max().item())
                rw_layer_last[gi, lj] = float(r_tok[-1].item())
                layer_seqs.append(r_tok)
            r_mean_l = torch.stack(layer_seqs, dim=0).mean(dim=0)  # (T_i,)
            rw_last[gi] = float(r_mean_l[-1].item())
            rw_max[gi] = float(r_mean_l.max().item())
            rw_mean[gi] = float(r_mean_l.mean().item())

        g0_buf.clear()
        u0_buf.clear()
        rw_buf.clear()

    return {
        "rel_write_last": rw_last,
        "rel_write_max": rw_max,
        "rel_write_mean": rw_mean,
        "rel_write_layer_max": rw_layer_max,
        "rel_write_layer_last": rw_layer_last,
    }


# ---------------------------------------------------------------------------
# 3. Strict 6-Way Zero-Overlap Audit, Distribution Matching & Prompt Builder
# ---------------------------------------------------------------------------

def _entity_all_names(ent: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    lbl = ent.get("label")
    if lbl:
        names.append(str(lbl))
    for al in ent.get("aliases") or ():
        if al:
            names.append(str(al))
    return names


def audit_ood_silence_zero_overlap(
    snapshot: Dict[str, Any],
    ood_silence_entities: Sequence[Dict[str, Any]],
    *,
    check_substrings: bool = True,
    check_rare_tokens: bool = True,
) -> Dict[str, Any]:
    """Verify strict 6-way disjointness of `ood_silence_entities` vs all snapshot splits + `wiki_alias_items`.

    Raises `AssertionError` on any violation:
      1. Internal uniqueness (duplicate QIDs or normalized labels within `ood_silence_entities`).
      2. QID disjointness across all snapshot splits.
      3. Full normalized label + alias cross-disjointness (`S_ood & S_snap == empty`).
      4. Substring overlap guard against `in_db_entities` labels/aliases + `wiki_alias_items`.
      5. Rare content-token collision guard (`df <= 2`, `len >= 4`, non-stopword) against `in_db_entities`.
    """
    ood_list = list(ood_silence_entities)
    if not ood_list:
        raise AssertionError("ood_silence_entities is empty.")

    # 1. Internal uniqueness
    seen_qids: Set[str] = set()
    seen_norm_labels: Set[str] = set()
    s_ood: Set[str] = set()
    domain_counts: Counter[str] = Counter()

    for ent in ood_list:
        qid = str(ent.get("qid") or "").strip()
        lbl = str(ent.get("label") or "").strip()
        nlbl = _normalize_label(lbl)
        if not nlbl:
            raise AssertionError(f"Empty normalized label in ood_silence_entities: {ent!r}")
        if qid:
            if qid in seen_qids:
                raise AssertionError(f"Internal duplicate QID in ood_silence_entities: {qid!r}")
            seen_qids.add(qid)
        if nlbl in seen_norm_labels:
            raise AssertionError(f"Internal duplicate normalized label in ood_silence_entities: {lbl!r} ({nlbl!r})")
        seen_norm_labels.add(nlbl)
        domain_counts[str(ent.get("domain") or "unknown")] += 1

        for nm in _entity_all_names(ent):
            nnm = _normalize_label(nm)
            if nnm:
                s_ood.add(nnm)

    # 2 & 3. QID and normalized label+alias disjointness across all snapshot splits + wiki_alias_items
    checked_splits: List[str] = []
    s_in_db: Set[str] = set()
    s_all_snap: Set[str] = set()
    in_db_doc_freq: Counter[str] = Counter()

    for split_name in _SNAPSHOT_SPLITS:
        split_ents = snapshot.get(split_name)
        if not split_ents:
            continue
        checked_splits.append(split_name)
        split_qids: Set[str] = set()
        split_names: Set[str] = set()
        for ent in split_ents:
            if isinstance(ent, dict):
                q = str(ent.get("qid") or "").strip()
                if q:
                    split_qids.add(q)
                ent_toks: Set[str] = set()
                for nm in _entity_all_names(ent):
                    nnm = _normalize_label(nm)
                    if nnm:
                        split_names.add(nnm)
                        s_all_snap.add(nnm)
                        if split_name == "in_db_entities":
                            s_in_db.add(nnm)
                            ent_toks |= _extract_content_tokens(nm)
                if split_name == "in_db_entities":
                    for tk in ent_toks:
                        in_db_doc_freq[tk] += 1
            elif isinstance(ent, str):
                nnm = _normalize_label(ent)
                if nnm:
                    split_names.add(nnm)
                    s_all_snap.add(nnm)
                    if split_name == "in_db_entities":
                        s_in_db.add(nnm)
                        for tk in _extract_content_tokens(ent):
                            in_db_doc_freq[tk] += 1

        qid_overlap = seen_qids & split_qids
        if qid_overlap:
            raise AssertionError(
                f"QID leakage between ood_silence_entities and {split_name}: {sorted(qid_overlap)[:5]}"
            )
        name_overlap = s_ood & split_names
        if name_overlap:
            raise AssertionError(
                f"Normalized label/alias leakage between ood_silence_entities and {split_name}: "
                f"{sorted(name_overlap)[:5]}"
            )

    wiki_alias_items = snapshot.get("wiki_alias_items") or []
    s_wiki_alias: Set[str] = set()
    if wiki_alias_items:
        checked_splits.append("wiki_alias_items")
        for it in wiki_alias_items:
            if isinstance(it, dict):
                for key in ("alias", "entity", "label"):
                    val = it.get(key)
                    if val:
                        nnm = _normalize_label(str(val))
                        if nnm:
                            s_wiki_alias.add(nnm)
        alias_overlap = s_ood & s_wiki_alias
        if alias_overlap:
            raise AssertionError(
                f"Normalized label/alias leakage between ood_silence_entities and wiki_alias_items: "
                f"{sorted(alias_overlap)[:5]}"
            )

    # 4. Substring overlap guard against ALL 5 snapshot splits + wiki_alias_items (SHOULD_FIX-3)
    if check_substrings:
        guard_targets = sorted(s_all_snap | s_wiki_alias)
        for x in sorted(s_ood):
            for y in guard_targets:
                if _has_substring_overlap(x, y):
                    raise AssertionError(
                        f"Substring overlap detected between ood_silence {x!r} and snapshot/alias {y!r}"
                    )

    # 5. Rare content-token collision guard (df <= 2, len >= 4) against in_db_entities
    if check_rare_tokens and in_db_doc_freq:
        rare_tokens = {tk for tk, df in in_db_doc_freq.items() if df <= 2}
        for ent in ood_list:
            for nm in _entity_all_names(ent):
                coll = _extract_content_tokens(nm) & rare_tokens
                if coll:
                    raise AssertionError(
                        f"Rare content-token collision for ood_silence entity {ent.get('label')!r} "
                        f"({nm!r}): {sorted(coll)[:5]}"
                    )

    canonical_payload = json.dumps(
        sorted(
            (str(e.get("qid") or ""), _normalize_label(str(e.get("label") or "")), str(e.get("domain") or ""))
            for e in ood_list
        ),
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical_payload).hexdigest()

    return {
        "all_clean": True,
        "n_ood_silence": len(ood_list),
        "domains": dict(sorted(domain_counts.items())),
        "checked_splits": checked_splits,
        "sha256": digest,
    }


def _word_count_bin(label: str) -> str:
    n = len(label.strip().split())
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 4:
        return "3-4"
    return "5+"


def _ks_pvalue(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    if aa.size == 0 or bb.size == 0:
        return 0.0, 1.0
    try:
        from scipy.stats import ks_2samp

        res = ks_2samp(aa, bb)
        return float(res.statistic), float(res.pvalue)
    except Exception:
        grid = np.unique(np.concatenate([aa, bb]))
        cdf_a = np.searchsorted(np.sort(aa), grid, side="right") / float(aa.size)
        cdf_b = np.searchsorted(np.sort(bb), grid, side="right") / float(bb.size)
        d = float(np.max(np.abs(cdf_a - cdf_b)))
        return d, float("nan")


def match_ood_silence_distribution(
    candidates: Sequence[Dict[str, Any]],
    in_db_entities: Sequence[Dict[str, Any]],
    tok: Any,
    *,
    target_per_domain: int = 60,
    seed: int = 7,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Select a domain-balanced, length/article/tokenization-stratified subset matching `in_db_entities`."""
    rng = np.random.default_rng(seed)

    def _feat(ent: Dict[str, Any]) -> Dict[str, Any]:
        lbl = str(ent.get("label") or "").strip()
        words = len(lbl.split())
        chars = len(lbl)
        t_len = len(tok.encode(lbl, add_special_tokens=False)) if tok is not None else words
        starts_the = lbl.lower().startswith("the ")
        return {
            "ent": ent,
            "domain": str(ent.get("domain") or "unknown"),
            "words": words,
            "chars": chars,
            "toks": t_len,
            "starts_the": starts_the,
            "stratum": (_word_count_bin(lbl), starts_the),
        }

    in_feats = [_feat(e) for e in in_db_entities]
    cand_feats = [_feat(e) for e in candidates]

    domains = sorted({f["domain"] for f in in_feats})
    if not domains:
        domains = sorted({f["domain"] for f in cand_feats})

    selected: List[Dict[str, Any]] = []
    sel_feats: List[Dict[str, Any]] = []
    per_domain_selected: Dict[str, int] = {}

    for dom in domains:
        dom_in = [f for f in in_feats if f["domain"] == dom]
        dom_cand = [f for f in cand_feats if f["domain"] == dom]
        if not dom_cand:
            per_domain_selected[dom] = 0
            continue

        target_n = min(int(target_per_domain), len(dom_cand))
        # MUST_FIX-1: 1-to-1 seeded nearest-neighbor quantile matching without replacement
        # against individual `dom_in` entities so length variance and `"The "` prefix rate match.
        cand_perm = rng.permutation(len(dom_cand))
        cand_pool = [dom_cand[int(i)] for i in cand_perm]
        used = [False] * len(cand_pool)

        if dom_in:
            if target_n == len(dom_in):
                t_order = rng.permutation(len(dom_in))
                targets = [dom_in[int(i)] for i in t_order]
            else:
                dom_in_sorted = sorted(dom_in, key=lambda f: (f["starts_the"], f["toks"], f["chars"], f["words"]))
                q_idxs = np.linspace(0, len(dom_in_sorted) - 1, target_n).round().astype(int)
                targets = [dom_in_sorted[int(i)] for i in q_idxs]
                t_order = rng.permutation(len(targets))
                targets = [targets[int(i)] for i in t_order]
        else:
            targets = cand_pool[:target_n]

        chosen_dom: List[Dict[str, Any]] = []
        for t_f in targets:
            best_idx = -1
            best_cost = float("inf")
            for ci, c_f in enumerate(cand_pool):
                if used[ci]:
                    continue
                cost = (
                    25.0 * float(c_f["starts_the"] != t_f["starts_the"])
                    + abs(c_f["toks"] - t_f["toks"])
                    + abs(c_f["chars"] - t_f["chars"]) / 5.0
                    + 0.5 * abs(c_f["words"] - t_f["words"])
                )
                if cost < best_cost:
                    best_cost = cost
                    best_idx = ci
            if best_idx < 0:
                break
            used[best_idx] = True
            chosen_dom.append(cand_pool[best_idx])

        for f in chosen_dom:
            selected.append(f["ent"])
            sel_feats.append(f)
        per_domain_selected[dom] = len(chosen_dom)

    in_words = [f["words"] for f in in_feats]
    sil_words = [f["words"] for f in sel_feats]
    in_chars = [f["chars"] for f in in_feats]
    sil_chars = [f["chars"] for f in sel_feats]
    in_toks = [f["toks"] for f in in_feats]
    sil_toks = [f["toks"] for f in sel_feats]
    in_the = float(np.mean([f["starts_the"] for f in in_feats])) if in_feats else 0.0
    sil_the = float(np.mean([f["starts_the"] for f in sel_feats])) if sel_feats else 0.0

    char_ks_stat, char_ks_p = _ks_pvalue(in_chars, sil_chars)
    tok_ks_stat, tok_ks_p = _ks_pvalue(in_toks, sil_toks)
    in_std_toks = float(np.std(in_toks)) if in_toks else 0.0
    sil_std_toks = float(np.std(sil_toks)) if sil_toks else 0.0
    in_std_chars = float(np.std(in_chars)) if in_chars else 0.0
    sil_std_chars = float(np.std(sil_chars)) if sil_chars else 0.0

    stats = {
        "n_selected": len(selected),
        "per_domain": per_domain_selected,
        "in_mean_words": float(np.mean(in_words)) if in_words else 0.0,
        "sil_mean_words": float(np.mean(sil_words)) if sil_words else 0.0,
        "abs_diff_words": abs(float(np.mean(sil_words)) - float(np.mean(in_words))) if (in_words and sil_words) else 0.0,
        "in_mean_chars": float(np.mean(in_chars)) if in_chars else 0.0,
        "sil_mean_chars": float(np.mean(sil_chars)) if sil_chars else 0.0,
        "abs_diff_chars": abs(float(np.mean(sil_chars)) - float(np.mean(in_chars))) if (in_chars and sil_chars) else 0.0,
        "in_std_chars": in_std_chars,
        "sil_std_chars": sil_std_chars,
        "in_mean_toks": float(np.mean(in_toks)) if in_toks else 0.0,
        "sil_mean_toks": float(np.mean(sil_toks)) if sil_toks else 0.0,
        "abs_diff_toks": abs(float(np.mean(sil_toks)) - float(np.mean(in_toks))) if (in_toks and sil_toks) else 0.0,
        "in_std_toks": in_std_toks,
        "sil_std_toks": sil_std_toks,
        "abs_diff_std_toks": abs(sil_std_toks - in_std_toks),
        "in_starts_the_frac": in_the,
        "sil_starts_the_frac": sil_the,
        "abs_diff_starts_the_frac": abs(sil_the - in_the),
        "char_ks_stat": char_ks_stat,
        "char_ks_pvalue": char_ks_p,
        "tok_ks_stat": tok_ks_stat,
        "tok_ks_pvalue": tok_ks_p,
    }
    return selected, stats


def build_ood_silence_prompts(
    ood_silence_entities: Sequence[Dict[str, Any]],
    domain_to_rels: Dict[str, Sequence[str]],
    *,
    frames: Sequence[Tuple[str, str]] = DEFAULT_TRAIN_FRAMES,
    relations_override: Optional[Sequence[str]] = None,
) -> Tuple[List[str], List[str]]:
    """Pair each OOD-silence entity with its domain's stored relations (or `relations_override` across all domains)
    using symmetric `TRAIN_FRAMES` + `wrap_qa` (MUST_FIX-5)."""
    prompts: List[str] = []
    entities: List[str] = []
    for ent in ood_silence_entities:
        label = str(ent["label"])
        domain = str(ent["domain"])
        if relations_override is not None:
            rels: Sequence[str] = relations_override
        else:
            if domain not in domain_to_rels:
                raise KeyError(f"Domain {domain!r} for entity {label!r} not found in domain_to_rels.")
            rels = domain_to_rels[domain]
        for rel in rels:
            r_surf = str(rel).replace("_", " ").strip()
            for _order, tmpl in frames:
                prompts.append(wrap_qa(tmpl.format(rel=r_surf, ent=label)))
                entities.append(label)
    return prompts, entities


# ---------------------------------------------------------------------------
# 4. Exact Byte / KB Footprint Accounting
# ---------------------------------------------------------------------------

def compute_footprint_accounting(
    *,
    n_params: int,
    d_model: int,
    n_db_layers: int,
    n_ent: int,
    n_facts: int,
    pre_gate_bytes: int = 0,
    egress_bytes: int = 28,
    proj_dim: int = 64,
    simhash_bits: int = 256,
) -> Dict[str, Dict[str, float]]:
    """Exact byte/KB accounting across provenance modes (`1 KB = 1024 bytes`)."""
    weights_bytes = int(n_params) * 2
    d = int(d_model)
    L = int(n_db_layers)
    ne = int(n_ent)
    nf = int(n_facts)
    pg = int(pre_gate_bytes)
    eg = int(egress_bytes)
    pd = int(proj_dim)
    sb_bytes = int(math.ceil(int(simhash_bits) / 8.0))

    specs: Dict[str, Tuple[int, int]] = {
        "index_free": (0, 0),
        "simhash_1layer_256bit": (ne * sb_bytes, 2 * d),
        "jl64": (2 * pd * L * ne, 2 * L * d),
        "jl64_1layer": (2 * pd * ne, 2 * d),
        "sign_1bit": (L * ne * int(math.ceil(d / 8.0)), 2 * L * d),
        "dedup_ent_fp16": (2 * L * ne * d, 2 * L * d),
        "raw_fp16": (2 * L * nf * d, 2 * L * d),
    }

    out: Dict[str, Dict[str, float]] = {}
    for mode, (k_bytes, mean_bytes) in specs.items():
        index_bytes = k_bytes + mean_bytes
        total_bytes = weights_bytes + index_bytes + pg + eg
        out[mode] = {
            "weights_bytes": float(weights_bytes),
            "k_bytes": float(k_bytes),
            "mean_bytes": float(mean_bytes),
            "index_bytes": float(index_bytes),
            "pre_gate_bytes": float(pg),
            "egress_bytes": float(eg),
            "total_bytes": float(total_bytes),
            "weights_kb": float(weights_bytes) / 1024.0,
            "k_kb": float(k_bytes) / 1024.0,
            "mean_kb": float(mean_bytes) / 1024.0,
            "index_kb": float(index_bytes) / 1024.0,
            "pre_gate_kb": float(pg) / 1024.0,
            "egress_kb": float(eg) / 1024.0,
            "total_kb": float(total_bytes) / 1024.0,
        }
    return out
