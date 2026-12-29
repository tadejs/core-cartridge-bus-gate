"""Shared constants, model/tokenization helpers, and metric utilities for CCBG baselines."""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .env import get_model_device

TARGET_PROJ_NAMES: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
REFUSAL_TEXT = "I don't know\n"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Generic model & tokenization helpers (works on HF CausalLM AND _ToyCausalLM)
# ---------------------------------------------------------------------------

def _resolve_submodule(root: nn.Module, dotted: str) -> Optional[nn.Module]:
    cur: Any = root
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _tok_ids(tok: Any, text: str, *, add_special_tokens: bool = False) -> List[int]:
    if hasattr(tok, "encode"):
        ids = tok.encode(text, add_special_tokens=add_special_tokens)
        if isinstance(ids, torch.Tensor):
            return [int(x) for x in ids.view(-1).tolist()]
        return [int(x) for x in ids]
    return [int(x) for x in tok(text, add_special_tokens=add_special_tokens)["input_ids"]]


def _forward_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Portable forward returning `.logits`, handling both HF models and `_ToyCausalLM`."""
    kwargs: Dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    try:
        return model(**kwargs, use_cache=False).logits
    except TypeError:
        return model(**kwargs).logits


def _forward_logits_tail(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    keep_tail: Optional[int] = None,
) -> torch.Tensor:
    """Portable forward returning tail logits `[:, -keep_tail:, :]`, using `logits_to_keep` when supported."""
    kwargs: Dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if keep_tail is not None and keep_tail > 0:
        try:
            return model(**kwargs, use_cache=False, logits_to_keep=int(keep_tail)).logits
        except TypeError:
            pass
    logits = _forward_logits(model, input_ids, attention_mask)
    if keep_tail is not None and keep_tail > 0:
        return logits[:, -int(keep_tail) :, :]
    return logits


def _value_masked_ce(
    model: nn.Module,
    prompt_ids: Sequence[int],
    target_ids: Sequence[int],
    dev: torch.device,
) -> torch.Tensor:
    full = torch.tensor([list(prompt_ids) + list(target_ids)], dtype=torch.long, device=dev)
    keep = len(target_ids) + 1
    logits = _forward_logits_tail(model, full, keep_tail=keep)
    ans_logits = logits[0, :-1, :].float()
    tgt = torch.tensor(list(target_ids), dtype=torch.long, device=ans_logits.device)
    return F.cross_entropy(ans_logits, tgt)


def _batched_value_masked_ce_sum(
    model: nn.Module,
    pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
    dev: torch.device,
    pad_id: int,
) -> torch.Tensor:
    """Sum of per-example mean value-masked CE over a left-padded batch (mathematically identical to unbatched)."""
    if not pairs:
        return torch.tensor(0.0, device=dev, dtype=torch.float32)
    if len(pairs) == 1:
        pi, ti = pairs[0]
        return _value_masked_ce(model, pi, ti, dev)
    seqs = [list(p) + list(t) for p, t in pairs]
    max_len = max(len(s) for s in seqs)
    max_tgt = max(len(t) for _, t in pairs)
    keep_ce = min(max_len - 1, max_tgt)
    in_ids = torch.full((len(pairs), max_len), pad_id, dtype=torch.long)
    amask = torch.zeros((len(pairs), max_len), dtype=torch.long)
    labs = torch.full((len(pairs), max_len), -100, dtype=torch.long)
    for bi, (p, t) in enumerate(pairs):
        s = seqs[bi]
        st = max_len - len(s)
        in_ids[bi, st:] = torch.tensor(s, dtype=torch.long)
        amask[bi, st:] = 1
        labs[bi, max_len - len(t) :] = torch.tensor(list(t), dtype=torch.long)
    logits_tail = _forward_logits_tail(model, in_ids.to(dev), amask.to(dev), keep_tail=keep_ce + 1)[:, :-1, :].float()
    tgt_tail = labs[:, -keep_ce:].to(logits_tail.device)
    # Per-example mean CE summed across batch (matches unbatched sum(_value_masked_ce))
    tok_loss = F.cross_entropy(
        logits_tail.reshape(-1, logits_tail.shape[-1]),
        tgt_tail.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(len(pairs), keep_ce)
    valid = (tgt_tail != -100).float()
    per_ex = (tok_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
    return per_ex.sum()


def is_refusal_text(text: str) -> bool:
    t = text.strip().lower()
    return (
        t.startswith("i don't know")
        or t.startswith("i do not know")
        or t.startswith("unknown")
        or t.startswith("cannot determine")
    )


def compute_ece(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error (ECE)."""
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc_b - conf_b)
    return float(ece)


def _safe_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return 0.5
    y = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    s = np.concatenate([neg_scores, pos_scores])
    if len(np.unique(y)) < 2 or not np.all(np.isfinite(s)):
        return 0.5
    return float(roc_auc_score(y, s))


def _pad_id(tok: Any) -> int:
    pid = getattr(tok, "pad_token_id", None)
    if pid is not None:
        return int(pid)
    eid = getattr(tok, "eos_token_id", None)
    return int(eid) if eid is not None else 0


@torch.no_grad()
def _greedy_decode(
    model: nn.Module,
    tok: Any,
    prompt: str,
    *,
    max_new_tokens: int = 8,
    add_special_tokens: bool = True,
) -> str:
    dev = get_model_device(model)
    p_ids = _tok_ids(tok, prompt, add_special_tokens=add_special_tokens)
    if not p_ids:
        p_ids = [_pad_id(tok)]
    ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
    gen = model.generate(
        input_ids=ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=_pad_id(tok),
        eos_token_id=getattr(tok, "eos_token_id", _pad_id(tok)),
    )
    return tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True).strip()
