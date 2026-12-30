"""Shared contracts, constants, and tensor/hook utilities for the CCBG Memory-Bus."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .env import get_model_device, get_transformer_layers
from .operators import DBCartridge


BusStatus = Literal["HIT", "MISS", "BYPASS"]
BusReason = Literal[
    "verified_cartridge",
    "unmounted_entity",
    "unstored_relation",
    "out_of_scope_pretrained",
    "off_schema_bypass",
    "low_confidence_miss",
]
TurnMode = Literal[
    "baseline_hard_abort",
    "option_a_bus_hit_miss",
    "option_b_soft_fallback",
    "option_c_internal_steer",
    "option_d_hybrid_trap",
]
GatePolicy = Literal["closed_world", "open_world"]

# Strictly held-out from exp14 / Pool 5 eval predicates (export, mayor, currency, population)
DEFAULT_CAL_NEG_RELATIONS: Tuple[Tuple[str, str, str], ...] = (
    ("founder", "Who is the founder of {ent}?", "{ent}'s founder is"),
    ("river", "Which river flows through {ent}?", "{ent}'s main river is"),
    ("motto", "What is the motto of {ent}?", "{ent}'s motto is"),
    ("climate", "What is the climate of {ent}?", "{ent}'s climate is"),
    ("port", "What is the primary port of {ent}?", "{ent}'s primary port is"),
)

_NON_ENTITY_WORDS: frozenset[str] = frozenset({
    "what", "which", "who", "where", "when", "why", "how", "does", "do", "did",
    "is", "are", "was", "were", "can", "could", "would", "should", "will", "list",
    "state", "give", "tell", "find", "solve", "compute", "calculate", "also",
    "then", "and", "or", "according", "given", "note", "question", "answer",
    "task", "fact", "rule", "suppose", "if", "every", "all", "cities", "city",
    "okay", "ok", "about", "first", "second", "third", "finally", "please",
    "main", "color", "colour", "league", "banner", "mayor", "export", "currency",
    "population", "capital", "coins", "coin", "metal", "forge", "uses", "use",
    "boreal", "austral", "solstice", "equinox", "meridian", "zenith",
    "crimson", "amber", "cobalt", "emerald", "violet", "ochre",
    "silver", "copper", "gold", "bronze", "ivory", "jade",
    "iron", "brass", "steel", "tin", "nickel", "pewter",
    "germany", "france", "japan", "italy", "spain", "australia", "norway",
    "brazil", "canada", "egypt", "india", "china", "russia", "mexico",
    "the", "a", "an", "in", "on", "at", "to", "from", "by", "for", "of",
})

_CLAUSE_DELIMITERS: Tuple[str, ...] = (".", "\n", ";", "?", "!")


# ---------------------------------------------------------------------------
# 1. Reformulated Memory-Bus Data Contracts
# ---------------------------------------------------------------------------

@dataclass
class BusReadResult:
    """Typed result returned over the MemoryBus from a Cartridge read attempt."""
    status: BusStatus
    query: str
    entity: Optional[str] = None
    relation: Optional[str] = None
    value: Optional[str] = None
    reason: BusReason = "off_schema_bypass"
    q_DB: float = 0.0
    c_DB: float = 0.0
    g_rel: float = 0.0
    p_conf: float = 0.0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "query": self.query,
            "entity": self.entity,
            "relation": self.relation,
            "value": self.value,
            "reason": self.reason,
            "q_DB": round(float(self.q_DB), 4),
            "c_DB": round(float(self.c_DB), 4),
            "g_rel": round(float(self.g_rel), 4),
            "p_conf": round(float(self.p_conf), 4),
            "diagnostics": dict(self.diagnostics),
        }


@dataclass
class ExtractedSubquery:
    """A single sub-task or factual lookup parsed from a user prompt (zero-oracle)."""
    raw_text: str
    kind: Literal["atomic", "compositional", "core_task"]
    entity: Optional[str] = None
    relation: Optional[str] = None
    lookup_prompt: Optional[str] = None
    bus_meta: Optional[Dict[str, Any]] = None


@dataclass
class TransparentTurnResult:
    """Full result of a single conversational turn through the Memory-Bus controller."""
    mode: str
    policy: str
    prompt: str
    output: str
    abstained_slots: List[str]
    verified_slots: List[str]
    bus_reads: List[BusReadResult]
    terminated_turn: bool
    latency_ms: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "policy": self.policy,
            "prompt": self.prompt,
            "output": self.output,
            "abstained_slots": list(self.abstained_slots),
            "verified_slots": list(self.verified_slots),
            "bus_reads": [r.to_dict() for r in self.bus_reads],
            "terminated_turn": bool(self.terminated_turn),
            "latency_ms": round(float(self.latency_ms), 2),
            "diagnostics": dict(self.diagnostics),
        }


# ---------------------------------------------------------------------------
# 2. Helper Utilities
# ---------------------------------------------------------------------------

def _select_mid_band(num_layers: int) -> List[int]:
    if num_layers == 24:
        return [4, 5, 6, 7, 8]
    if num_layers <= 6:
        return [max(0, num_layers // 3), max(1, num_layers // 2)]
    lo = max(1, int(round(0.17 * num_layers)))
    hi = min(num_layers - 2, int(round(0.35 * num_layers)))
    span = list(range(lo, hi + 1))
    if len(span) >= 5:
        idx = np.linspace(0, len(span) - 1, 5).round().astype(int).tolist()
        return sorted(set(span[i] for i in idx))
    return span


def _select_realworld_mid_band(num_layers: int) -> List[int]:
    """Mid-band shifted +2L for real-world KG schemas (L_pre=5 on 24L, L_pre=6 on 28L)."""
    if num_layers == 24:
        return [6, 7, 8, 9, 10]
    if num_layers == 28:
        return [7, 8, 9, 10, 11]
    if num_layers <= 6:
        return sorted(set([max(1, num_layers // 2), max(1, num_layers - 2)]))
    lo = max(2, int(round(0.25 * num_layers)))
    hi = min(num_layers - 2, int(round(0.42 * num_layers)))
    span = list(range(lo, hi + 1))
    if len(span) >= 5:
        idx = np.linspace(0, len(span) - 1, 5).round().astype(int).tolist()
        return sorted(set(span[i] for i in idx))
    return span


def _find_content_span(tok: Any, prompt: str, seq_ids: Sequence[int]) -> Tuple[int, int]:
    """Return [start, end) token span excluding 'Question: ' prefix and '\\nAnswer:' suffix.

    Tokenizer-agnostic for BOS-free (Qwen2.5, SmolLM2), BOS-prefixed (Llama-3.2), and mock tokenizers.
    """
    n = len(seq_ids)
    if n <= 1:
        return 0, n
    if not (prompt.startswith("Question:") and prompt.endswith("\nAnswer:")):
        return 0, n

    prefix_str = "Question: "
    suffix_str = "\nAnswer:"
    p_full = tok.encode(prefix_str, add_special_tokens=True)
    p_no_bos = tok.encode(prefix_str, add_special_tokens=False)
    if len(p_full) < n and list(seq_ids[: len(p_full)]) == list(p_full):
        start = len(p_full)
    elif len(p_no_bos) < n and list(seq_ids[: len(p_no_bos)]) == list(p_no_bos):
        start = len(p_no_bos)
    else:
        p_bare = tok.encode("Question:", add_special_tokens=True)
        if len(p_bare) < n and list(seq_ids[: len(p_bare)]) == list(p_bare):
            start = len(p_bare)
        else:
            start = min(len(p_full), max(0, n - 1))

    end = n
    body = prompt[: -len(suffix_str)]
    body_ids = tok.encode(body, add_special_tokens=True)
    if 0 < len(body_ids) <= n and list(seq_ids[: len(body_ids)]) == list(body_ids):
        end = len(body_ids)
    else:
        s_ids = tok.encode(suffix_str, add_special_tokens=False)
        if s_ids and len(s_ids) < n and list(seq_ids[n - len(s_ids) :]) == list(s_ids):
            end = n - len(s_ids)
        else:
            for k in range(1, min(6, n - start)):
                try:
                    tail_txt = tok.decode(seq_ids[n - k :], skip_special_tokens=False)
                except TypeError:
                    tail_txt = tok.decode(seq_ids[n - k :])
                if tail_txt.lstrip().startswith("Answer:") or tail_txt == suffix_str:
                    end = n - k
                    break

    if end <= start:
        return 0, n
    return start, end


def _causal_window_pool(
    h: torch.Tensor,
    window: int = 12,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly causal per-token sliding-window mean over `[max(0, t-w+1) .. t]` (no lookahead)."""
    h_f = h.float()
    b, t, d = h_f.shape
    w = max(1, int(window))
    if attn_mask is not None:
        m = attn_mask.to(device=h_f.device, dtype=torch.float32)
        h_f = h_f * m.unsqueeze(-1)
        if w == 1 or t == 1:
            return h_f
        csum = torch.cumsum(h_f, dim=1)
        msum = torch.cumsum(m, dim=1)
        if t > w:
            shifted = torch.zeros_like(csum)
            shifted[:, w:, :] = csum[:, :-w, :]
            win_sum = csum - shifted
            mshifted = torch.zeros_like(msum)
            mshifted[:, w:] = msum[:, :-w]
            counts = (msum - mshifted).clamp_min(1.0)
        else:
            win_sum = csum
            counts = msum.clamp_min(1.0)
        return win_sum / counts.unsqueeze(-1)
    if w == 1 or t == 1:
        return h_f
    csum = torch.cumsum(h_f, dim=1)
    if t > w:
        shifted = torch.zeros_like(csum)
        shifted[:, w:, :] = csum[:, :-w, :]
        win_sum = csum - shifted
    else:
        win_sum = csum
    counts = torch.arange(1, t + 1, device=h_f.device, dtype=torch.float32).clamp_max(float(w))
    return win_sum / counts.view(1, t, 1)


def _causal_ema_pool(h: torch.Tensor, alpha: float = 0.15) -> torch.Tensor:
    """Strictly causal O(1)-state EMA: `m_0 = h_0`, `m_t = alpha * h_t + (1 - alpha) * m_{t-1}`."""
    h_f = h.float()
    a = float(min(1.0, max(1e-4, alpha)))
    one_m = 1.0 - a
    if h_f.shape[1] <= 1 or a >= 1.0:
        return h_f
    out = torch.empty_like(h_f)
    m = h_f[:, 0, :]
    out[:, 0, :] = m
    for ti in range(1, h_f.shape[1]):
        m = a * h_f[:, ti, :] + one_m * m
        out[:, ti, :] = m
    return out


def _extract_hidden_states(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 8,
    return_all_positions: bool = False,
    pooling: str = "last_token",
    causal_window: int = 12,
    causal_ema_alpha: float = 0.15,
) -> np.ndarray | List[np.ndarray]:
    """Extract residual-stream hidden states at `layer_indices` cleanly in eval mode."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    l_sorted = sorted(set(int(li) for li in layer_indices))
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0

    if return_all_positions:
        out_seqs: List[np.ndarray] = []
        with torch.no_grad():
            for p in prompts:
                buf: Dict[int, torch.Tensor] = {}
                handles = []
                for li in l_sorted:
                    def _hk(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        buf[idx] = t[0].detach().float().cpu()
                    handles.append(layers[li].register_forward_hook(_hk))
                try:
                    ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
                    _ = model(input_ids=ids, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
                out_seqs.append(torch.cat([buf[li] for li in l_sorted], dim=-1).numpy().astype(np.float32))
        return out_seqs

    feats: List[np.ndarray] = []
    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    spans = [_find_content_span(tok, p, s) for p, s in zip(prompts, seqs)] if pooling == "mean_content" else None
    with torch.no_grad():
        for st in range(0, len(seqs), max(1, int(batch_size))):
            batch = seqs[st : st + max(1, int(batch_size))]
            b_spans = spans[st : st + max(1, int(batch_size))] if spans is not None else None
            mlen = max(len(s) for s in batch)
            in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(batch), mlen), dtype=torch.long)
            lens: List[int] = []
            for bi, s in enumerate(batch):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1
                lens.append(len(s))

            buf: Dict[int, torch.Tensor] = {}
            handles = []
            for li in l_sorted:
                def _hk(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    buf[idx] = t.detach().float()
                handles.append(layers[li].register_forward_hook(_hk))
            try:
                _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
            except TypeError:
                _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
            finally:
                for h in handles:
                    h.remove()

            per_l = []
            for li in l_sorted:
                t = buf[li]
                if pooling == "last_token":
                    b_idx = torch.arange(len(batch), device=t.device)
                    t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=t.device)
                    per_l.append(t[b_idx, t_idx, :].cpu())
                elif pooling == "mean_all":
                    rows = [t[bi, :slen, :].mean(dim=0).cpu() for bi, slen in enumerate(lens)]
                    per_l.append(torch.stack(rows, dim=0))
                elif pooling == "mean_content":
                    assert b_spans is not None
                    rows = []
                    for bi, slen in enumerate(lens):
                        c0, c1 = b_spans[bi]
                        c_h = t[bi, c0:c1, :] if (0 <= c0 < c1 <= slen) else t[bi, :slen, :]
                        rows.append(c_h.mean(dim=0).cpu())
                    per_l.append(torch.stack(rows, dim=0))
                elif pooling == "causal_window":
                    m = _causal_window_pool(t, window=causal_window)
                    b_idx = torch.arange(len(batch), device=m.device)
                    t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=m.device)
                    per_l.append(m[b_idx, t_idx, :].cpu())
                elif pooling == "causal_ema":
                    m = _causal_ema_pool(t, alpha=causal_ema_alpha)
                    b_idx = torch.arange(len(batch), device=m.device)
                    t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=m.device)
                    per_l.append(m[b_idx, t_idx, :].cpu())
                else:
                    raise ValueError(f"Unknown pooling mode: {pooling!r}")
            feats.append(torch.cat(per_l, dim=-1).numpy().astype(np.float32))
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 0), dtype=np.float32)


def _generate_text(
    model: nn.Module,
    tok: Any,
    prompt: str,
    *,
    max_new_tokens: int = 48,
    use_chat_template: bool = False,
    system_prompt: Optional[str] = None,
    stop_at_double_newline: bool = False,
) -> str:
    """Greedy generation helper safe for both HuggingFace models and tiny mocks."""
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0)
    eos_id = getattr(tok, "eos_token_id", None)
    with torch.no_grad():
        if use_chat_template and getattr(tok, "chat_template", None):
            msgs: List[Dict[str, str]] = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": prompt})
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok.encode(rendered, return_tensors="pt", add_special_tokens=False).to(dev)
        else:
            ids = tok.encode(prompt, return_tensors="pt", add_special_tokens=True).to(dev)

        gen_kwargs: Dict[str, Any] = {
            "input_ids": ids,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "pad_token_id": pad_id,
        }
        if eos_id is not None:
            gen_kwargs["eos_token_id"] = eos_id
        out = model.generate(**gen_kwargs)
        txt = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
    if stop_at_double_newline and "\n\n" in txt:
        txt = txt.split("\n\n", 1)[0].strip()
    return txt


def _build_parallel_delta_hooks(
    model: nn.Module,
    cartridge: DBCartridge,
    *,
    scale_fn: Optional[Callable[[int, torch.Tensor], torch.Tensor | float]] = None,
    capture_stats: Optional[Dict[str, List[float]]] = None,
) -> Tuple[List[Any], Dict[int, torch.Tensor]]:
    """Attach zero-mutation parallel delta hooks across all cartridge MLP projections."""
    layers = get_transformer_layers(model)
    d_map: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []
    for li, pr, delta in cartridge.iter_proj_deltas():
        mod = getattr(layers[li].mlp, pr)
        ldev = mod.weight.device
        D = torch.as_tensor(delta, dtype=torch.float32, device=ldev)
        if pr == "down_proj":
            d_map[li] = D

        def _hook(
            _m: nn.Module,
            inp: Tuple[Any, ...],
            out: torch.Tensor,
            idx: int = li,
            proj_name: str = pr,
            D_t: torch.Tensor = D,
        ) -> torch.Tensor:
            a = inp[0].float()
            d_out = a @ D_t.T
            if scale_fn is not None:
                sc = scale_fn(idx, a)
                if isinstance(sc, torch.Tensor):
                    sc_t = sc.to(device=d_out.device, dtype=d_out.dtype)
                    while sc_t.ndim < d_out.ndim:
                        sc_t = sc_t.unsqueeze(-1)
                    d_out = d_out * sc_t
                else:
                    d_out = d_out * float(sc)
            if capture_stats is not None and proj_name == "down_proj":
                d_norm = float(d_out[0, -1, :].norm(p=2).item())
                b_norm = float(out[0, -1, :].float().norm(p=2).item()) + 1e-6
                capture_stats.setdefault("rel_norms", []).append(d_norm / b_norm)
            return out + d_out.to(out.dtype)

        handles.append(mod.register_forward_hook(_hook))
    return handles, d_map
