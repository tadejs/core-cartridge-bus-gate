#!/usr/bin/env python3
"""Exp 12 — Can Shallow+Deep or Q-V-Aligned Cartridges Eliminate 2-Pass CoT-BUS?

Tests Literature Upgrade #5 (ACE `arXiv:2510.07896` / IFMET `arXiv:2410.06331`):
whether placing reversible low-rank updates in deeper MLP layers (or attribution-selected
Q-V channels) unlocks zero-shot 1-pass multi-hop composition on UNSEEN rules
(`W_synth['A']['comp_eval']` vs `W_synth['B']['comp_eval']`: league->coin, banner->metal).

Four strictly zero-leakage arms (each trained for BOTH World A and World B):
  - M0: CCB Mid-Only baseline (`mid_band`, r=16, atomic facts only).
        Measures both 1-pass flip and 2-pass CoT-BUS flip (ceiling reference).
  - M1: Split Shallow+Deep (`mid_band + deep_band`, r=8 each, iso-param to M0, atomic only).
        Tests if deep-MLP capacity alone unlocks 1-pass multi-hop.
  - M2: Split Shallow+Deep + Disjoint Synthetic Rule-Bridge Training (ZERO test-rule leakage!).
        Trains on atomic facts + disjoint bridge rules (`league->tribute`, `banner->crest`)
        asserted disjoint from `comp_eval` targets (`coin`, `metal`).
  - M3: ACE-style Attribution-Selected Deep Q-V Channels (`k_qv=256` per deep layer)
        + `mid_band` (r=12) trained on atomic + disjoint bridge prompts, materialized into
        additive reversible `DBCartridge` deltas.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import (  # noqa: E402
    _BANNER_A,
    _BANNER_B,
    _LEAGUE_A,
    _LEAGUE_B,
    MCQItem,
    build_all_benchmarks,
    build_cot_bus_prompt,
    evaluate_mcq,
    evaluate_perplexity,
    wrap_ctx_qa,
)
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer  # noqa: E402
from ccbg.operators import (  # noqa: E402
    DBCartridge,
    _clip_grad_norm_multi_device,
    build_value_masked_kl_mlp_db,
    transplant_db,
)
from ccbg.splice import get_special_token_ids  # noqa: E402


# Strictly disjoint bridge rules for M2 & M3 (ZERO overlap with comp_eval coin/metal rules!)
_LEAGUE_TO_TRIBUTE: Dict[str, str] = {
    "Boreal": "grain",
    "Austral": "timber",
    "Solstice": "salt",
    "Equinox": "wool",
    "Meridian": "clay",
    "Zenith": "wax",
}
_BANNER_TO_CREST: Dict[str, str] = {
    "crimson": "oak",
    "amber": "pine",
    "cobalt": "birch",
    "emerald": "elm",
    "violet": "ash",
    "ochre": "cedar",
}
_FORBIDDEN_COMP_TARGETS: Set[str] = {
    "coin", "coins", "forge", "metal", "metals",
    "silver", "copper", "gold", "bronze", "ivory", "jade",
    "iron", "brass", "steel", "tin", "nickel", "pewter",
}

_TRIBUTE_RULE_TEXT = (
    "Every city in the Boreal league pays tribute in grain. "
    "Every city in the Austral league pays tribute in timber. "
    "Every city in the Solstice league pays tribute in salt. "
    "Every city in the Equinox league pays tribute in wool. "
    "Every city in the Meridian league pays tribute in clay. "
    "Every city in the Zenith league pays tribute in wax."
)
_CREST_RULE_TEXT = (
    "Every city flying a crimson banner carves an oak crest. "
    "Every city flying an amber banner carves a pine crest. "
    "Every city flying a cobalt banner carves a birch crest. "
    "Every city flying an emerald banner carves an elm crest. "
    "Every city flying a violet banner carves an ash crest. "
    "Every city flying an ochre banner carves a cedar crest."
)


def _assert_zero_bridge_leakage() -> None:
    expected_leagues = set(_LEAGUE_A) | set(_LEAGUE_B)
    expected_banners = set(_BANNER_A) | set(_BANNER_B)
    assert set(_LEAGUE_TO_TRIBUTE.keys()) == expected_leagues, (
        f"Bridge league keys mismatch: {sorted(_LEAGUE_TO_TRIBUTE.keys())} != {sorted(expected_leagues)}"
    )
    assert set(_BANNER_TO_CREST.keys()) == expected_banners, (
        f"Bridge banner keys mismatch: {sorted(_BANNER_TO_CREST.keys())} != {sorted(expected_banners)}"
    )
    for lg in expected_leagues:
        assert lg in _TRIBUTE_RULE_TEXT, f"Missing league {lg!r} in _TRIBUTE_RULE_TEXT"
    for bn in expected_banners:
        assert bn in _CREST_RULE_TEXT, f"Missing banner {bn!r} in _CREST_RULE_TEXT"
    vals = {v.lower() for v in _LEAGUE_TO_TRIBUTE.values()} | {v.lower() for v in _BANNER_TO_CREST.values()}
    overlap = vals & _FORBIDDEN_COMP_TARGETS
    assert not overlap, f"Bridge target leakage detected: {sorted(overlap)}"
    rule_words = set((_TRIBUTE_RULE_TEXT + " " + _CREST_RULE_TEXT).lower().replace(".", "").split())
    rule_overlap = rule_words & _FORBIDDEN_COMP_TARGETS
    assert not rule_overlap, f"Bridge rule-text leakage detected: {sorted(rule_overlap)}"


def _select_layer_bands(num_layers: int) -> Tuple[List[int], List[int]]:
    """Depth-proportional 5-layer mid band (~0.17-0.35 L) and 5-layer deep band (~0.58-0.75 L)."""
    def _pick(lo_frac: float, hi_frac: float) -> List[int]:
        lo = max(0, int(round(lo_frac * num_layers)))
        hi = min(num_layers - 1, int(round(hi_frac * num_layers)))
        span = list(range(lo, hi + 1))
        if len(span) >= 5:
            idx = np.linspace(0, len(span) - 1, 5).round().astype(int).tolist()
            return sorted(set(span[i] for i in idx))
        return span

    mid = _pick(0.17, 0.35)
    deep = _pick(0.58, 0.75)
    deep = [li for li in deep if li not in mid]
    return mid, deep


def _build_atomic_examples(
    tok: Any,
    facts: Sequence[Any],
    *,
    stop_token_str: str = "\n",
) -> List[Tuple[List[int], List[int]]]:
    stop_ids = tok.encode(stop_token_str, add_special_tokens=False)
    examples: List[Tuple[List[int], List[int]]] = []
    for fact in facts:
        prompt_pairs: List[Tuple[str, str, bool]] = []
        for sent in fact.paraphrases:
            idx = sent.rfind(fact.value)
            if idx <= 0:
                continue
            is_tail = idx + len(fact.value) >= len(sent) - 2
            prompt_pairs.append((sent[:idx].rstrip(), fact.value, is_tail))
        for tq in getattr(fact, "train_qa_prompts", ()) or ():
            prompt_pairs.append((tq, fact.value, True))

        for prefix, val, use_stop in prompt_pairs:
            p_ids = tok.encode(prefix, add_special_tokens=True)
            f_ids = tok.encode(prefix + " " + val, add_special_tokens=True)
            if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
                c_start = len(p_ids)
                full = list(f_ids)
            else:
                v_ids = tok.encode(" " + val, add_special_tokens=False)
                c_start = len(p_ids)
                full = list(p_ids) + list(v_ids)
            if use_stop and stop_ids:
                full = full + list(stop_ids)
            labels = [-100] * len(full)
            for j in range(c_start, len(full)):
                labels[j] = full[j]
            examples.append((full, labels))
    return examples


def _build_bridge_examples(
    tok: Any,
    facts: Sequence[Any],
    *,
    stop_token_str: str = "\n",
) -> List[Tuple[List[int], List[int]]]:
    """Strictly disjoint synthetic multi-hop bridge examples over World facts."""
    _assert_zero_bridge_leakage()
    stop_ids = tok.encode(stop_token_str, add_special_tokens=False)
    examples: List[Tuple[List[int], List[int]]] = []
    for fact in facts:
        if fact.relation == "league" and fact.value in _LEAGUE_TO_TRIBUTE:
            prefix = wrap_ctx_qa(_TRIBUTE_RULE_TEXT, f"What tribute does {fact.entity} pay?")
            val = _LEAGUE_TO_TRIBUTE[fact.value]
        elif fact.relation == "banner" and fact.value in _BANNER_TO_CREST:
            prefix = wrap_ctx_qa(_CREST_RULE_TEXT, f"What crest does {fact.entity} carve?")
            val = _BANNER_TO_CREST[fact.value]
        else:
            continue

        p_ids = tok.encode(prefix, add_special_tokens=True)
        f_ids = tok.encode(prefix + " " + val, add_special_tokens=True)
        if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
            c_start = len(p_ids)
            full = list(f_ids)
        else:
            v_ids = tok.encode(" " + val, add_special_tokens=False)
            c_start = len(p_ids)
            full = list(p_ids) + list(v_ids)
        if stop_ids:
            full = full + list(stop_ids)
        labels = [-100] * len(full)
        for j in range(c_start, len(full)):
            labels[j] = full[j]
        examples.append((full, labels))
    return examples


def _compute_cal_qv_masks(
    model: nn.Module,
    tok: Any,
    deep_layers: Sequence[int],
    cal_null_ents: Sequence[str],
    *,
    k_qv: int = 256,
) -> Dict[int, torch.Tensor]:
    """ACE-style gradient x activation attribution on strictly CAL_NULL in-context bridge prompts.

    Uses zero test entities and zero test rules (`coin`/`metal`).
    """
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    d_ff = int(model.config.intermediate_size)
    k_use = min(int(k_qv), d_ff)

    scores: Dict[int, torch.Tensor] = {li: torch.zeros((d_ff,), dtype=torch.float64) for li in deep_layers}
    saved_acts: Dict[int, torch.Tensor] = {}
    handles = []
    for li in deep_layers:
        def _fwd_hook(_m: nn.Module, inp: Tuple[Any, ...], _out: Any, idx: int = li) -> None:
            x = inp[0]
            if x.requires_grad:
                x.retain_grad()
                saved_acts[idx] = x
        handles.append(all_layers[li].mlp.down_proj.register_forward_hook(_fwd_hook))

    # Use detached inputs_embeds with requires_grad=True instead of emb.weight.requires_grad_(True)
    # to avoid allocating a huge unused [vocab_size, hidden_size] embedding gradient tensor.
    emb = model.get_input_embeddings()

    leagues = list(_LEAGUE_TO_TRIBUTE.keys())
    banners = list(_BANNER_TO_CREST.keys())
    cal_prompts: List[Tuple[str, str, str]] = []
    for idx, ent in enumerate(cal_null_ents[:8]):
        lg = leagues[idx % len(leagues)]
        dist_lg = leagues[(idx + 1) % len(leagues)]
        cal_prompts.append((
            wrap_ctx_qa(
                f"{_TRIBUTE_RULE_TEXT} {ent} belongs to the {lg} league.",
                f"What tribute does {ent} pay?",
            ),
            " " + _LEAGUE_TO_TRIBUTE[lg],
            " " + _LEAGUE_TO_TRIBUTE[dist_lg],
        ))
        bn = banners[idx % len(banners)]
        dist_bn = banners[(idx + 1) % len(banners)]
        cal_prompts.append((
            wrap_ctx_qa(
                f"{_CREST_RULE_TEXT} {ent} flies a {bn} banner.",
                f"What crest does {ent} carve?",
            ),
            " " + _BANNER_TO_CREST[bn],
            " " + _BANNER_TO_CREST[dist_bn],
        ))

    try:
        for prompt, pos_s, neg_s in cal_prompts:
            model.zero_grad(set_to_none=True)
            saved_acts.clear()
            ids = tok.encode(prompt, return_tensors="pt", add_special_tokens=True).to(dev)
            pos_id = tok.encode(pos_s, add_special_tokens=False)[0]
            neg_id = tok.encode(neg_s, add_special_tokens=False)[0]
            with torch.no_grad():
                inputs_embeds = emb(ids)
            inputs_embeds = inputs_embeds.detach().requires_grad_(True)
            try:
                logits = model(inputs_embeds=inputs_embeds, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
            except TypeError:
                logits = model(inputs_embeds=inputs_embeds, use_cache=False).logits[0, -1, :].float()
            margin = logits[pos_id] - logits[neg_id]
            margin.backward()
            for li in deep_layers:
                act = saved_acts.get(li)
                if act is not None and act.grad is not None:
                    # Attribute at the final decision token across all channels
                    attr = (act.detach() * act.grad.detach()).abs().float()[0, -1, :].cpu().double()
                    scores[li] += attr
            saved_acts.clear()
            del inputs_embeds, logits, margin
    finally:
        model.zero_grad(set_to_none=True)
        saved_acts.clear()
        for h in handles:
            h.remove()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    masks: Dict[int, torch.Tensor] = {}
    for li in deep_layers:
        top_idx = torch.topk(scores[li], k=k_use).indices
        m = torch.zeros((d_ff,), dtype=torch.float32)
        m[top_idx] = 1.0
        masks[li] = m
    return masks


def _train_flexible_cartridge(
    model: nn.Module,
    tok: Any,
    layer_ranks: Dict[int, int],
    examples: Sequence[Tuple[List[int], List[int]]],
    anchor_texts: Sequence[str],
    null_anchor_texts: Sequence[str],
    *,
    name: str,
    channel_masks: Optional[Dict[int, torch.Tensor]] = None,
    epochs: int = 16,
    lr: float = 2.5e-3,
    kl_weight: float = 2.5,
    null_act_weight: float = 0.08,
    weight_decay: float = 0.0,
    batch_size: int = 24,
    anchors_per_step: int = 8,
    max_anchor_tokens: int = 128,
    seed: int = 7,
) -> Tuple[DBCartridge, int, float]:
    """Train a reversible low-rank (optionally Q-V channel-masked) down_proj cartridge."""
    t0 = time.time()
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    d = int(model.config.hidden_size)
    d_ff = int(model.config.intermediate_size)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    layers_sorted = sorted(layer_ranks.keys())

    # Precompute KL anchor probs on bare model
    all_anchor_prompts = list(anchor_texts) + list(null_anchor_texts)
    n_base_anchors = len(anchor_texts)
    anchors: List[Tuple[List[int], torch.Tensor]] = []
    with torch.no_grad():
        for txt in all_anchor_prompts:
            a_ids = tok.encode(txt, return_tensors="pt", add_special_tokens=True).to(dev)
            if a_ids.shape[1] > max_anchor_tokens:
                a_ids = a_ids[:, -max_anchor_tokens:]
            lg = model(input_ids=a_ids, use_cache=False).logits[:, -1, :].float().detach()
            anchors.append((a_ids[0].cpu().tolist(), F.softmax(lg, dim=-1).squeeze(0).cpu()))

    torch.manual_seed(seed)
    adapters: Dict[int, Tuple[nn.Parameter, nn.Parameter, float, Optional[torch.Tensor]]] = {}
    params: List[torch.Tensor] = []
    n_trainable_params = 0
    for li in layers_sorted:
        r = int(layer_ranks[li])
        ldev = all_layers[li].mlp.down_proj.weight.device
        # rsLoRA-stabilized scaling relative to baseline r=16
        scale = math.sqrt(16.0 / max(1, r))
        A = nn.Parameter((torch.randn(r, d_ff) * (1.0 / math.sqrt(d_ff))).to(ldev))
        B = nn.Parameter(torch.zeros(d, r, device=ldev))
        mask_dev = channel_masks[li].to(ldev) if (channel_masks and li in channel_masks) else None
        if mask_dev is not None:
            # Count only active masked coordinates for honest Q-V param accounting
            k_active = int((mask_dev > 0.5).sum().item())
            n_trainable_params += k_active * r + d * r
        else:
            n_trainable_params += d_ff * r + d * r
        adapters[li] = (A, B, scale, mask_dev)
        params.extend([A, B])

    record_null_deltas = False
    null_delta_buf: Dict[int, torch.Tensor] = {}
    handles = []
    for li in layers_sorted:
        A, B, sc, m_t = adapters[li]

        def _hook(
            _m: nn.Module,
            inp: Tuple[Any, ...],
            out: torch.Tensor,
            idx: int = li,
            A_p: nn.Parameter = A,
            B_p: nn.Parameter = B,
            scale: float = sc,
            mask_t: Optional[torch.Tensor] = m_t,
        ) -> torch.Tensor:
            x = inp[0].float()
            if mask_t is not None:
                x = x * mask_t.unsqueeze(0).unsqueeze(0)
            delta = ((x @ A_p.T) @ B_p.T) * scale
            if record_null_deltas:
                null_delta_buf[idx] = delta
            return out + delta.to(out.dtype)

        handles.append(all_layers[li].mlp.down_proj.register_forward_hook(_hook))

    def _pad_left(seqs: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        return in_ids.to(dev), amask.to(dev)

    def _fwd_tail(in_ids: torch.Tensor, amask: torch.Tensor, keep_tail: int) -> torch.Tensor:
        try:
            return model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=keep_tail).logits.float()
        except TypeError:
            return model(input_ids=in_ids, attention_mask=amask, use_cache=False).logits[:, -keep_tail:, :].float()

    losses: List[float] = []
    try:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        rng = np.random.default_rng(seed)
        n_null_pool = len(anchors) - n_base_anchors
        for _ep in range(epochs):
            order = rng.permutation(len(examples))
            ep_ce = 0.0
            nb = 0
            for st in range(0, len(order), batch_size):
                batch = [examples[i] for i in order[st : st + batch_size]]
                max_len = max(len(x[0]) for x in batch)
                in_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
                amask = torch.zeros((len(batch), max_len), dtype=torch.long)
                labs = torch.full((len(batch), max_len), -100, dtype=torch.long)
                max_val_toks = 1
                for bi, (s, lb) in enumerate(batch):
                    in_ids[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
                    amask[bi, max_len - len(s) :] = 1
                    labs[bi, max_len - len(lb) :] = torch.tensor(lb, dtype=torch.long)
                    nv = sum(1 for v in lb if v != -100)
                    if nv > max_val_toks:
                        max_val_toks = nv

                keep_ce = min(max_len - 1, max_val_toks + 1)
                opt.zero_grad()
                logits_tail = _fwd_tail(in_ids.to(dev), amask.to(dev), keep_ce + 1)[:, :-1, :]
                ce = F.cross_entropy(
                    logits_tail.reshape(-1, logits_tail.shape[-1]),
                    labs[:, -keep_ce:].to(logits_tail.device).reshape(-1),
                    ignore_index=-100,
                )
                # Sequential backward keeps peak VRAM low on both ROCm and Colab T4
                ce.backward()
                ep_ce += float(ce.item())
                nb += 1

                if anchors and (kl_weight > 0.0 or (null_act_weight > 0.0 and n_null_pool > 0)):
                    if n_null_pool > 0 and n_base_anchors > 0 and anchors_per_step >= 2:
                        k_null = min(max(2, anchors_per_step // 3), n_null_pool)
                        k_base = max(1, anchors_per_step - k_null)
                        b_idxs = rng.choice(n_base_anchors, size=k_base, replace=(n_base_anchors < k_base))
                        n_idxs = n_base_anchors + rng.choice(n_null_pool, size=k_null, replace=(n_null_pool < k_null))
                        a_idxs = np.concatenate([b_idxs, n_idxs])
                    else:
                        k_s = min(anchors_per_step, len(anchors))
                        a_idxs = rng.choice(len(anchors), size=k_s, replace=(len(anchors) < k_s))

                    a_in, a_mask = _pad_left([anchors[int(ai)][0] for ai in a_idxs])
                    null_pos = [bi for bi, ai in enumerate(a_idxs) if int(ai) >= n_base_anchors]
                    need_null = bool(null_act_weight > 0.0 and null_pos)
                    null_delta_buf.clear()
                    record_null_deltas = need_null
                    last_logits = _fwd_tail(a_in, a_mask, 1)[:, -1, :]
                    record_null_deltas = False

                    aux_loss = torch.tensor(0.0, device=last_logits.device)
                    if kl_weight > 0.0:
                        a_probs = torch.stack([anchors[int(ai)][1] for ai in a_idxs], dim=0).to(last_logits.device)
                        aux_loss = aux_loss + float(kl_weight) * F.kl_div(
                            F.log_softmax(last_logits, dim=-1), a_probs, reduction="batchmean"
                        )
                    if need_null:
                        n_l2 = torch.tensor(0.0, device=last_logits.device)
                        for li in layers_sorted:
                            d_last = null_delta_buf[li][null_pos, -1, :]
                            n_l2 = n_l2 + (d_last ** 2).sum(dim=-1).mean().to(last_logits.device)
                        aux_loss = aux_loss + float(null_act_weight) * (n_l2 / max(1, len(layers_sorted)))
                    aux_loss.backward()

                _clip_grad_norm_multi_device(params, 1.0)
                opt.step()
            losses.append(ep_ce / max(1, nb))
    finally:
        record_null_deltas = False
        null_delta_buf.clear()
        for h in handles:
            h.remove()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    deltas: Dict[int, torch.Tensor] = {}
    for li, (A, B, sc, m_t) in adapters.items():
        A_eff = A.detach().float()
        if m_t is not None:
            A_eff = A_eff * m_t.unsqueeze(0)
        dw = ((B.detach().float() @ A_eff) * sc).cpu()
        deltas[li] = dw

    cart = DBCartridge(
        name=name,
        method="flex_mlp_db",
        layers=layers_sorted,
        deltas=deltas,
        metadata={
            "layer_ranks": dict(layer_ranks),
            "qv_masked_layers": sorted(channel_masks.keys()) if channel_masks else [],
            "epochs": epochs,
            "lr": lr,
            "ce_start": round(losses[0], 4) if losses else 0.0,
            "ce_end": round(losses[-1], 4) if losses else 0.0,
        },
    )
    return cart, n_trainable_params, round(time.time() - t0, 2)


@torch.no_grad()
def _score_mcq_choices_timed(
    model: nn.Module,
    tok: Any,
    items: Sequence[Any],
) -> Tuple[List[bool], float]:
    t0 = time.time()
    ev = evaluate_mcq(model, tok, items)
    correct_flags = [bool(it["correct"]) for it in ev["items"]]
    ms_per_q = (time.time() - t0) * 1000.0 / max(1, len(items))
    return correct_flags, ms_per_q


def _get_2pass_bus_candidates() -> Tuple[List[str], List[str]]:
    """Return canonical World A + World B candidate lists from ccbg.benchmarks."""
    return list(_LEAGUE_A) + list(_LEAGUE_B), list(_BANNER_A) + list(_BANNER_B)


@torch.no_grad()
def _greedy_decode_short(
    model: nn.Module,
    tok: Any,
    prompt: str,
    *,
    max_new_tokens: int = 8,
) -> str:
    """Deterministic greedy decode via forward argmax loop (model- and toy-compatible)."""
    dev = get_model_device(model)
    ids = torch.tensor(
        [tok.encode(prompt, add_special_tokens=True)],
        dtype=torch.long,
        device=dev,
    )
    gen_ids: List[int] = []
    eos_raw = getattr(tok, "eos_token_id", None)
    if eos_raw is None:
        eos_ids: Set[int] = set()
    elif isinstance(eos_raw, (list, tuple, set)):
        eos_ids = {int(x) for x in eos_raw if x is not None}
    else:
        eos_ids = {int(eos_raw)}
    for _ in range(max_new_tokens):
        try:
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :]
        except TypeError:
            logits = model(input_ids=ids).logits[0, -1, :]
        nxt = int(torch.argmax(logits).item())
        if nxt in eos_ids:
            break
        gen_ids.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long, device=dev)], dim=1)
        piece = tok.decode([nxt], skip_special_tokens=True)
        if "\n" in piece:
            break
    return tok.decode(gen_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def _eval_cot_bus_2pass_bidir(
    model: nn.Module,
    tok: Any,
    cart_a: DBCartridge,
    cart_b: DBCartridge,
    world_a: Dict[str, Any],
    world_b: Dict[str, Any],
) -> Tuple[float, float]:
    """2-pass CoT-BUS bidir flip: 6-way candidate log-prob Pass 1 + oracle-template MCQ Pass 2.

    Note: Pass 1 scores the canonical 6-way candidate sets imported from ``ccbg.benchmarks``
    (World A + World B) via ``F.log_softmax``, and Pass 2 runs oracle-template ``evaluate_mcq``
    on the bare Core. This is NOT free-form greedy decoding; use
    ``_eval_cot_bus_2pass_greedy_bidir`` for true free-form greedy Pass-1 + Pass-2 evaluation.
    """
    t0 = time.time()
    leagues, banners = _get_2pass_bus_candidates()

    def _read_pass1(cart: DBCartridge, world: Dict[str, Any]) -> List[str]:
        retrieved: List[str] = []
        with transplant_db(model, cart, scale=1.0):
            for f in world["facts"]:
                cands = leagues if f.relation == "league" else banners
                best_c, best_lp = cands[0], -1e9
                p_ids = tok.encode(f.eval_prompt, add_special_tokens=True)
                for c in cands:
                    c_ids = tok.encode(" " + c, add_special_tokens=False)
                    full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=get_model_device(model))
                    try:
                        out_logits = model(input_ids=full, use_cache=False).logits
                    except TypeError:
                        out_logits = model(input_ids=full).logits
                    lg = out_logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(c_ids), :].float()
                    lp = F.log_softmax(lg, dim=-1)
                    score = sum(float(lp[j, c_ids[j]].item()) for j in range(len(c_ids)))
                    if score > best_lp:
                        best_lp = score
                        best_c = c
                retrieved.append(best_c)
        return retrieved

    ret_a = _read_pass1(cart_a, world_a)
    ret_b = _read_pass1(cart_b, world_b)

    def _make_bus_items(world: Dict[str, Any], vals: Sequence[str]) -> List[MCQItem]:
        out: List[MCQItem] = []
        for f, cp, v in zip(world["facts"], world["comp_eval"], vals):
            out.append(MCQItem(
                item_id=cp.item_id + "_bus",
                regime=cp.regime,
                subtype=cp.subtype,
                prompt=build_cot_bus_prompt(f.entity, f.relation, retrieved_value=v),
                target=cp.target,
                distractors=cp.distractors,
                entities=cp.entities,
                metadata=cp.metadata,
            ))
        return out

    ev_a = evaluate_mcq(model, tok, _make_bus_items(world_a, ret_a))
    ev_b = evaluate_mcq(model, tok, _make_bus_items(world_b, ret_b))
    flips = sum(1 for ia, ib in zip(ev_a["items"], ev_b["items"]) if ia["correct"] and ib["correct"])
    ms_per_q = (time.time() - t0) * 1000.0 / max(1, 2 * len(world_a["comp_eval"]))
    return round(flips / max(1, len(world_a["comp_eval"])), 4), round(ms_per_q, 2)


@torch.no_grad()
def _eval_cot_bus_2pass_greedy_bidir(
    model: nn.Module,
    tok: Any,
    cart_a: DBCartridge,
    cart_b: DBCartridge,
    world_a: Dict[str, Any],
    world_b: Dict[str, Any],
    *,
    max_new_tokens: int = 8,
) -> Tuple[float, float]:
    """True free-form greedy 2-pass CoT-BUS bidir flip (Pass 1 mounted, Pass 2 bare Core)."""
    t0 = time.time()

    def _run_world(cart: DBCartridge, world: Dict[str, Any]) -> List[bool]:
        retrieved: List[str] = []
        with transplant_db(model, cart, scale=1.0):
            for f in world["facts"]:
                raw_v = _greedy_decode_short(model, tok, f.eval_prompt, max_new_tokens=max_new_tokens)
                toks_v = re.sub(r"[^\w\s]", " ", raw_v).split()
                retrieved.append(toks_v[0] if toks_v else "")
        hits: List[bool] = []
        for f, cp, v in zip(world["facts"], world["comp_eval"], retrieved):
            bus_p = build_cot_bus_prompt(f.entity, f.relation, retrieved_value=v)
            raw_out = _greedy_decode_short(model, tok, bus_p, max_new_tokens=max_new_tokens).lower()
            tokens_clean = re.sub(r"[^\w\s]", " ", raw_out).split()[:3]
            hits.append(bool(cp.target.lower() in tokens_clean))
        return hits

    hits_a = _run_world(cart_a, world_a)
    hits_b = _run_world(cart_b, world_b)
    flips = sum(1 for a, b in zip(hits_a, hits_b) if a and b)
    ms_per_q = (time.time() - t0) * 1000.0 / max(1, 2 * len(world_a["comp_eval"]))
    return round(flips / max(1, len(world_a["comp_eval"])), 4), round(ms_per_q, 2)


def _check_restore_diff(model: nn.Module, cart: DBCartridge) -> float:
    all_layers = get_transformer_layers(model)
    snaps = {li: all_layers[li].mlp.down_proj.weight.detach().cpu().clone() for li in cart.layers}
    with transplant_db(model, cart, scale=1.0):
        pass
    max_diff = 0.0
    for li, snap in snaps.items():
        diff = float((all_layers[li].mlp.down_proj.weight.detach().cpu() - snap).abs().max().item())
        if diff > max_diff:
            max_diff = diff
    return max_diff


def _evaluate_arm(
    model: nn.Module,
    tok: Any,
    bench: Dict[str, Any],
    cart_a: DBCartridge,
    cart_b: DBCartridge,
    *,
    base_ppl: float,
    base_R: float,
    base_C_conf: float,
    compute_cot_bus: bool = False,
) -> Dict[str, Any]:
    wa = bench["W_synth"]["A"]
    wb = bench["W_synth"]["B"]

    with transplant_db(model, cart_a, scale=1.0):
        atom_a = float(evaluate_mcq(model, tok, wa["atomic_eval"])["acc"])
        atom_u_a = float(evaluate_mcq(model, tok, wa["atomic_eval_unseen"])["acc"])
        ev_comp_a = evaluate_mcq(model, tok, wa["comp_eval"])
        ppl_a = float(evaluate_perplexity(model, tok, list(bench["L_eval"])))
        r_a = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
        cc_a = float(evaluate_mcq(model, tok, bench["C_conf_eval"])["acc"])
        old_a = float(evaluate_mcq(model, tok, bench["F_eval"])["acc"])

    with transplant_db(model, cart_b, scale=1.0):
        atom_b = float(evaluate_mcq(model, tok, wb["atomic_eval"])["acc"])
        atom_u_b = float(evaluate_mcq(model, tok, wb["atomic_eval_unseen"])["acc"])
        ev_comp_b = evaluate_mcq(model, tok, wb["comp_eval"])
        ppl_b = float(evaluate_perplexity(model, tok, list(bench["L_eval"])))

    # Timed 1-pass timing over comp_eval
    with transplant_db(model, cart_a, scale=1.0):
        _, ms_1pass = _score_mcq_choices_timed(model, tok, wa["comp_eval"])

    bidir_flips = sum(
        1 for ia, ib in zip(ev_comp_a["items"], ev_comp_b["items"])
        if ia["correct"] and ib["correct"]
    )
    bidir_rate = bidir_flips / max(1, len(wa["comp_eval"]))

    cot_bus_flip = None
    cot_bus_ms = None
    cot_bus_greedy_flip = None
    cot_bus_greedy_ms = None
    if compute_cot_bus:
        cot_bus_flip, cot_bus_ms = _eval_cot_bus_2pass_bidir(model, tok, cart_a, cart_b, wa, wb)
        cot_bus_greedy_flip, cot_bus_greedy_ms = _eval_cot_bus_2pass_greedy_bidir(model, tok, cart_a, cart_b, wa, wb)

    restore_diff = max(_check_restore_diff(model, cart_a), _check_restore_diff(model, cart_b))
    ppl_rx_a = ppl_a / max(1e-6, base_ppl)
    ppl_rx_b = ppl_b / max(1e-6, base_ppl)
    r_ret_a = r_a / max(1e-6, base_R)

    can_elim = (
        bidir_rate >= 0.85
        and max(ppl_rx_a, ppl_rx_b) <= 1.08
        and r_ret_a >= 0.95
        and cc_a >= 0.90
        and restore_diff <= 1e-4
    )

    return {
        "atom24_A": round(atom_a, 4),
        "atom24_B": round(atom_b, 4),
        "atom_unseen_A": round(atom_u_a, 4),
        "atom_unseen_B": round(atom_u_b, 4),
        "one_pass_comp_acc_A": round(float(ev_comp_a["acc"]), 4),
        "one_pass_comp_acc_B": round(float(ev_comp_b["acc"]), 4),
        "one_pass_comp_bidir_flip": round(bidir_rate, 4),
        "cot_bus_2pass_bidir_flip": cot_bus_flip,
        "cot_bus_2pass_greedy_flip": cot_bus_greedy_flip,
        "one_pass_ms_per_query": round(ms_1pass, 2),
        "cot_bus_ms_per_query": cot_bus_ms,
        "cot_bus_greedy_ms_per_query": cot_bus_greedy_ms,
        "L_ppl_ratio_A": round(ppl_rx_a, 4),
        "L_ppl_ratio_B": round(ppl_rx_b, 4),
        "R_eval_A": round(r_a, 4),
        "R_ret_A": round(r_ret_a, 4),
        "C_conf_A": round(cc_a, 4),
        "C_conf_delta_A": round(cc_a - base_C_conf, 4),
        "OLD_WORLD_acc_A": round(old_a, 4),
        "max_restore_diff": restore_diff,
        "can_eliminate_cot_bus": bool(can_elim),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", type=str, default="qwen25_05b")
    ap.add_argument("--dtype", type=str, default="float32", choices=("float32", "float16", "bfloat16"))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--anchors-per-step", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--kl-weight", type=float, default=2.5)
    ap.add_argument("--null-act-weight", type=float, default=0.08)
    ap.add_argument("--qv-k", type=int, default=256)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--arms", type=str, default="all", help="all or comma-separated M0,M1,M2,M3")
    ap.add_argument("--resume", action="store_true", help="Resume from existing per-arm checkpoint JSON")
    args = ap.parse_args()

    _assert_zero_bridge_leakage()
    selected_arms = ["M0", "M1", "M2", "M3"] if args.arms == "all" else [x.strip().upper() for x in args.arms.split(",")]
    t_start = time.time()

    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    num_layers = len(get_transformer_layers(model))
    mid_band, deep_band = _select_layer_bands(num_layers)
    print(f"[EXP12] {args.model} ({num_layers}L, {args.dtype}) mid={mid_band} deep={deep_band}", flush=True)

    bench = build_all_benchmarks()
    anchor_texts = (
        list(bench["L_cal"])
        + [it.prompt for it in bench["R_cal"]]
        + [it.prompt for it in bench["C_conf_cal"][:16]]
    )
    null_anchor_texts = (
        list(bench["CAL_NULL"]["template_anchors"])
        + list(bench["KNOWN_ENT_CAL_NEG_ANCHORS"])
    )

    # Base model metrics
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"])))
    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_C_conf = float(evaluate_mcq(model, tok, bench["C_conf_eval"])["acc"])
    base_OLD = float(evaluate_mcq(model, tok, bench["F_eval"])["acc"])
    print(f"[BASE] L_ppl={base_ppl:.3f} R={base_R:.3f} C_conf={base_C_conf:.3f} OLD={base_OLD:.3f}", flush=True)

    # Compute strictly CAL_NULL Q-V channel masks once for M3
    qv_masks: Optional[Dict[int, torch.Tensor]] = None
    if "M3" in selected_arms:
        print(f"[M3] Computing CAL_NULL Q-V attribution masks (k={args.qv_k}) on deep_band={deep_band}...", flush=True)
        qv_masks = _compute_cal_qv_masks(model, tok, deep_band, bench["CAL_NULL"]["entities"], k_qv=args.qv_k)

    wa, wb = bench["W_synth"]["A"], bench["W_synth"]["B"]
    atom_ex_a = _build_atomic_examples(tok, wa["facts"])
    atom_ex_b = _build_atomic_examples(tok, wb["facts"])
    bridge_ex_a = _build_bridge_examples(tok, wa["facts"])
    bridge_ex_b = _build_bridge_examples(tok, wb["facts"])

    results: Dict[str, Any] = {}
    out_path = args.out_dir / f"exp12_eliminate_cot_bus_{args.tag}.json"
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        results = dict(prev.get("arms", {}))
        if results:
            print(f"[RESUME] Loaded completed arms from {out_path}: {sorted(results.keys())}", flush=True)

    def _write_checkpoint() -> Dict[str, Any]:
        any_elim_cur = any(v["can_eliminate_cot_bus"] for v in results.values())
        best_arm_cur = max(results.keys(), key=lambda k: results[k]["one_pass_comp_bidir_flip"]) if results else None
        rep = {
            "experiment": "exp12_eliminate_cot_bus",
            "literature_ref": "ACE (Yang et al. ICLR 2026, arXiv:2510.07896) / IFMET (Zhang et al., arXiv:2410.06331)",
            "model_id": args.model,
            "tag": args.tag,
            "dtype": args.dtype,
            "num_layers": num_layers,
            "mid_band": mid_band,
            "deep_band": deep_band,
            "base_metrics": {
                "L_eval_ppl": round(base_ppl, 4),
                "R_eval_acc": round(base_R, 4),
                "C_conf_eval_acc": round(base_C_conf, 4),
                "OLD_WORLD_acc": round(base_OLD, 4),
            },
            "bridge_leakage_check": "PASS (zero overlap between tribute/crest and coin/metal targets/rules)",
            "cot_bus_2pass_protocol": "6-way candidate log-prob Pass 1 + oracle-template MCQ Pass 2 (companion greedy metric in cot_bus_2pass_greedy_flip)",
            "arms": results,
            "summary": {
                "any_arm_eliminates_cot_bus": any_elim_cur,
                "best_1pass_arm": best_arm_cur,
                "best_1pass_bidir_flip": results[best_arm_cur]["one_pass_comp_bidir_flip"] if best_arm_cur else None,
                "m0_cot_bus_2pass_bidir_flip": results["M0"]["cot_bus_2pass_bidir_flip"] if "M0" in results else None,
                "m0_cot_bus_2pass_greedy_flip": results["M0"]["cot_bus_2pass_greedy_flip"] if "M0" in results else None,
            },
            "elapsed_s": round(time.time() - t_start, 2),
        }
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        tmp_path.replace(out_path)
        return rep

    for arm in selected_arms:
        if args.resume and arm in results:
            print(f"[SKIP] Arm {arm} already completed in {out_path}", flush=True)
            continue
        print(f"\n=== [{arm}] Training World-A & World-B cartridges ===", flush=True)
        if arm == "M0":
            layer_ranks = {li: 16 for li in mid_band}
            ex_a, ex_b = atom_ex_a, atom_ex_b
            masks = None
        elif arm == "M1":
            layer_ranks = {li: 8 for li in (mid_band + deep_band)}
            ex_a, ex_b = atom_ex_a, atom_ex_b
            masks = None
        elif arm == "M2":
            layer_ranks = {li: 8 for li in (mid_band + deep_band)}
            # Oversample disjoint bridge examples 2x so optimization sees balanced atomic+bridge signal
            ex_a = atom_ex_a + bridge_ex_a * 2
            ex_b = atom_ex_b + bridge_ex_b * 2
            masks = None
        elif arm == "M3":
            layer_ranks = {**{li: 12 for li in mid_band}, **{li: 16 for li in deep_band}}
            ex_a = atom_ex_a + bridge_ex_a * 2
            ex_b = atom_ex_b + bridge_ex_b * 2
            masks = qv_masks
        else:
            raise ValueError(f"Unknown arm: {arm}")

        cart_a, n_params, t_a = _train_flexible_cartridge(
            model, tok, layer_ranks, ex_a, anchor_texts, null_anchor_texts,
            name=f"exp12_{arm}_A", channel_masks=masks,
            epochs=args.epochs, lr=args.lr,
            kl_weight=args.kl_weight, null_act_weight=args.null_act_weight,
            batch_size=args.batch_size, anchors_per_step=args.anchors_per_step,
            seed=args.seed,
        )
        cart_b, _, t_b = _train_flexible_cartridge(
            model, tok, layer_ranks, ex_b, anchor_texts, null_anchor_texts,
            name=f"exp12_{arm}_B", channel_masks=masks,
            epochs=args.epochs, lr=args.lr,
            kl_weight=args.kl_weight, null_act_weight=args.null_act_weight,
            batch_size=args.batch_size, anchors_per_step=args.anchors_per_step,
            seed=args.seed + 1,
        )
        metrics = _evaluate_arm(
            model, tok, bench, cart_a, cart_b,
            base_ppl=base_ppl, base_R=base_R, base_C_conf=base_C_conf,
            compute_cot_bus=(arm == "M0"),
        )
        metrics["n_trainable_params"] = n_params
        metrics["weights_kb_fp16"] = round(n_params * 2 / 1024.0, 1)
        metrics["train_time_s"] = round(t_a + t_b, 2)
        metrics["layer_ranks"] = layer_ranks
        metrics["ce_A"] = [cart_a.metadata["ce_start"], cart_a.metadata["ce_end"]]
        metrics["ce_B"] = [cart_b.metadata["ce_start"], cart_b.metadata["ce_end"]]
        results[arm] = metrics
        _write_checkpoint()
        print(
            f"  [{arm}] atom_u=({metrics['atom_unseen_A']:.3f},{metrics['atom_unseen_B']:.3f}) "
            f"1pass_flip={metrics['one_pass_comp_bidir_flip']:.3f} "
            f"cot_bus={metrics['cot_bus_2pass_bidir_flip']} "
            f"pplx=({metrics['L_ppl_ratio_A']:.3f},{metrics['L_ppl_ratio_B']:.3f}) "
            f"R_ret={metrics['R_ret_A']:.3f} C_conf={metrics['C_conf_A']:.3f} "
            f"restore={metrics['max_restore_diff']:.2e} elim={metrics['can_eliminate_cot_bus']}",
            flush=True,
        )

    final_report = _write_checkpoint()
    any_elim = final_report["summary"]["any_arm_eliminates_cot_bus"]
    print(f"\n=== EXP12_DONE -> {out_path} (any_elim={any_elim}) ===", flush=True)


if __name__ == "__main__":
    main()
