#!/usr/bin/env python3
"""Exp 15 — Iso-Parameter MLP Key Scaling (down_only vs up_down vs gate_up_down) up to 64K Facts.

Phase 1 (`compare`, 9 runs, exact iso-param 1x = 518.4K params on Qwen2.5-0.5B 5L):
  N in {1536, 3072, 6144} x {down_only (r=18), up_down (r=9), gate_up_down (r=6)}
  Automatically selects the winning architecture (`phase1_winner`).

Phase 2 (`scale64k`, 8 runs using `phase1_winner`):
  - 1x (5L):  N = 16,384
  - 4x (5L):  N in {6144, 16384, 32768, 65536}
  - 16x (10L): N in {16384, 32768, 65536}

Strictly enforces all red-team controls:
  - 100% Attention Purity (0% self-attention projections modified)
  - 100% unique (emblem, relic) pairs for all N <= 65,536 (shuffled from 256x256)
  - 3-way disjoint, word-order-balanced templates (rel-first + ent-first)
  - Exact CPU snapshot/restore (0.0 restore diff even in fp16 backbone)
  - Pre-MLP residual K_train (d=896, invariant to gate/up key edits) with disjoint Q_eval
  - CAL_NULL-trained g_rel ingress gate (identical pos/neg template frames, out-of-template tau_g)
  - Batched 16-token KL anchor with padding mask across prose + all reasoning subtypes
  - Both ungated and g_rel-gated L_ppl_ratio reported
  - Exact thin-QR SVD effective rank per projection
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import (  # noqa: E402
    build_all_benchmarks,
    evaluate_mcq,
    evaluate_perplexity,
    wrap_qa,
)
from ccbg.env import (  # noqa: E402
    get_model_device,
    get_transformer_layers,
    is_xla_device,
    load_model_and_tokenizer,
    xla_mark_step,
)
from ccbg.splice import get_special_token_ids  # noqa: E402
from scripts.run_exp10_cartridge_capacity import (  # noqa: E402
    _select_single_token_nouns,
    _wilson_ci,
)

_CONS = "bcdfghjklmnpqrstvwz"
_VOWS = "aeiou"
_EXISTING_P3: Set[str] = {
    "var", "kel", "dor", "mar", "tal", "osp", "bre", "syr", "hal", "nov", "qor", "jev", "zel", "xyl",
}
_CAL_NEG_RELS: Tuple[str, ...] = ("founder", "river", "motto", "climate", "port")

ARCH_PROJS: Dict[str, Tuple[str, ...]] = {
    "down_only": ("down_proj",),
    "up_down": ("up_proj", "down_proj"),
    "gate_up_down": ("gate_proj", "up_proj", "down_proj"),
}

# Exact iso-parameter rank multipliers (base r=18 for 1 proj, r=9 for 2 projs, r=6 for 3 projs)
BASE_RANK_1X: Dict[str, int] = {
    "down_only": 18,
    "up_down": 9,
    "gate_up_down": 6,
}


def _prompts_hash(prompts: Sequence[str]) -> str:
    return hashlib.sha1("\n".join(prompts).encode("utf-8")).hexdigest()


def _stratified_indices(n_total: int, k: int) -> List[int]:
    if n_total <= k:
        return list(range(n_total))
    return np.linspace(0, n_total - 1, k).round().astype(int).tolist()


def _generate_unique_entities_64k(n_total: int, seed: int = 7) -> List[str]:
    """Generate up to 171K pronounceable 7-char CVCVCVC nonces with 100% unique 5-char prefixes."""
    nc, nv = len(_CONS), len(_VOWS)
    prefix_space = nc * nv * nc * nv * nc  # 171,475
    assert n_total <= prefix_space
    rng = np.random.default_rng(seed)
    order = rng.permutation(prefix_space)
    out: List[str] = []
    for raw_idx in order:
        x = int(raw_idx)
        c1 = _CONS[x % nc]; x //= nc
        v1 = _VOWS[x % nv]; x //= nv
        c2 = _CONS[x % nc]; x //= nc
        v2 = _VOWS[x % nv]; x //= nv
        c3 = _CONS[x % nc]
        p3 = c1 + v1 + c2
        if p3 in _EXISTING_P3:
            continue
        v3 = _VOWS[int(rng.integers(0, nv))]
        c4 = _CONS[int(rng.integers(0, nc))]
        out.append((c1 + v1 + c2 + v2 + c3 + v3 + c4).capitalize())
        if len(out) == n_total:
            break
    assert len(out) == n_total, f"Only generated {len(out)}/{n_total} entities"
    return out


def _make_templates(ent: str, rel: str, val: str) -> Dict[str, Any]:
    """Strictly 3-way disjoint, balanced word-order templates (1 rel-first + 1 ent-first per split)."""
    train_qas = (
        wrap_qa(f"Identify the {rel} of {ent}."),     # rel-first
        wrap_qa(f"For {ent}, identify the {rel}."),   # ent-first
    )
    cal_qas = (
        wrap_qa(f"Under which {rel} is {ent} cataloged?"),  # rel-first
        wrap_qa(f"In {ent}'s record, what is the {rel}?"),  # ent-first
    )
    eval_qas = (
        wrap_qa(f"What is the {rel} of {ent}?"),      # rel-first
        wrap_qa(f"Tell me {ent}'s {rel}."),           # ent-first
    )
    return {
        "entity": ent,
        "relation": rel,
        "value": val,
        "train_qas": train_qas,
        "cal_qas": cal_qas,
        "eval_qas": eval_qas,
    }


def build_exp15_pool(tok: Any, *, n_ent_max: int = 32768, cardinality: int = 256, seed: int = 7) -> Dict[str, Any]:
    """Build 64K-capable entity-major dataset with 100% unique (emblem, relic) pairs."""
    relations = ("emblem", "relic")
    assert cardinality == 256 and n_ent_max <= cardinality * cardinality
    rng = np.random.default_rng(seed)
    all_ents = _generate_unique_entities_64k(n_ent_max + 64, seed=seed)
    in_ents = all_ents[:n_ent_max]
    ood_ents = all_ents[n_ent_max : n_ent_max + 32]
    cal_null_ents = all_ents[n_ent_max + 32 : n_ent_max + 64]

    nouns = _select_single_token_nouns(tok, cardinality * 2, seed=seed)
    rel_pools = {"emblem": nouns[:cardinality], "relic": nouns[cardinality:]}
    rel_val_ids = {
        r: [int(tok.encode(" " + w, add_special_tokens=False)[0]) for w in rel_pools[r]]
        for r in relations
    }

    # Shuffle all 256 x 256 = 65,536 distinct pairs -> guaranteed zero cloning at any N <= 65,536!
    pair_idxs = rng.permutation(cardinality * cardinality)[:n_ent_max]
    i0_arr = (pair_idxs // cardinality).tolist()
    i1_arr = (pair_idxs % cardinality).tolist()
    assert len(set(zip(i0_arr, i1_arr))) == n_ent_max

    # Store compact arrays and materialize template strings lazily only for facts[:N]
    return {
        "in_ents": in_ents,
        "ood_ents": ood_ents,
        "cal_null_ents": cal_null_ents,
        "relations": list(relations),
        "cardinality": cardinality,
        "rel_pools": rel_pools,
        "rel_val_ids": rel_val_ids,
        "pair_i0": i0_arr,
        "pair_i1": i1_arr,
    }


def _materialize_facts(pool: Dict[str, Any], n_facts: int) -> List[Dict[str, Any]]:
    assert n_facts % 2 == 0
    n_ent = n_facts // 2
    assert n_ent <= len(pool["in_ents"])
    facts: List[Dict[str, Any]] = []
    p0, p1 = pool["rel_pools"]["emblem"], pool["rel_pools"]["relic"]
    id0, id1 = pool["rel_val_ids"]["emblem"], pool["rel_val_ids"]["relic"]
    for ei in range(n_ent):
        ent = pool["in_ents"][ei]
        v0, v1 = p0[pool["pair_i0"][ei]], p1[pool["pair_i1"][ei]]
        f0 = _make_templates(ent, "emblem", v0)
        f0["ent_idx"] = ei
        f0["val_id"] = id0[pool["pair_i0"][ei]]
        f1 = _make_templates(ent, "relic", v1)
        f1["ent_idx"] = ei
        f1["val_id"] = id1[pool["pair_i1"][ei]]
        facts.append(f0)
        facts.append(f1)
    return facts


def _default_mid_layers(num_layers: int, width: int = 5) -> List[int]:
    start = 4 if num_layers == 24 else max(1, int(round(0.17 * (num_layers - 1))))
    return list(range(start, min(num_layers - 2, start + width)))


def _tokenize_padded(tok: Any, texts: Sequence[str], dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Always left-pad so index -1 is strictly the final real prompt token."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = [tok.encode(t, add_special_tokens=False)[:128] for t in texts]
    max_len = max(1, max(len(s) for s in seqs))
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for bi, s in enumerate(seqs):
        ids[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
        am[bi, max_len - len(s) :] = 1
    return ids.to(dev), am.to(dev)


@torch.no_grad()
def _batched_eval_next_token(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 64,
    special_ids: Sequence[int] = (),
) -> Tuple[torch.Tensor, torch.Tensor]:
    dev = get_model_device(model)
    top1_list, p_top1_list = [], []
    spec_t = torch.tensor([s for s in special_ids if s >= 0], dtype=torch.long, device=dev) if special_ids else None
    for i0 in range(0, len(prompts), batch_size):
        chunk = prompts[i0 : i0 + batch_size]
        ids, am = _tokenize_padded(tok, chunk, dev)
        try:
            lg = model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float()
        lg = torch.nan_to_num(lg, nan=0.0, posinf=1e4, neginf=-1e4)
        if spec_t is not None and spec_t.numel() > 0:
            lg.index_fill_(-1, spec_t[spec_t < lg.shape[-1]], -1e9)
        lp = F.log_softmax(lg, dim=-1)
        idx = lp.argmax(dim=-1)
        top1_list.append(idx.cpu())
        p_top1_list.append(lp.gather(-1, idx.unsqueeze(-1)).squeeze(-1).exp().cpu())
    return torch.cat(top1_list, dim=0), torch.cat(p_top1_list, dim=0)


@torch.no_grad()
def _extract_rel_hidden_batched(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_pre: int,
    layer_mid: int,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    dev = get_model_device(model)
    layers = get_transformer_layers(model)
    max_l = max(layer_pre, layer_mid)
    out_chunks: List[np.ndarray] = []

    class _Stop(Exception):
        pass

    for i0 in range(0, len(prompts), batch_size):
        ids, am = _tokenize_padded(tok, prompts[i0 : i0 + batch_size], dev)
        buf: Dict[int, torch.Tensor] = {}
        handles = []
        for li in (layer_pre, layer_mid):
            def _h(_m: nn.Module, _i: Any, out: Any, _li: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf[_li] = t[:, -1, :].detach().float().cpu()
            handles.append(layers[li].register_forward_hook(_h))

        def _stop(_m: nn.Module, _i: Any, _o: Any) -> None:
            raise _Stop()

        sh = layers[max_l].register_forward_hook(_stop)
        try:
            try:
                model(input_ids=ids, attention_mask=am, use_cache=False)
            except _Stop:
                pass
        finally:
            sh.remove()
            for h in handles:
                h.remove()
        out_chunks.append(torch.cat([buf[layer_pre], buf[layer_mid]], dim=-1).numpy())
    return np.concatenate(out_chunks, axis=0).astype(np.float32)


@torch.no_grad()
def _extract_pre_mlp_entity_inputs(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    entities: Sequence[str],
    target_layers: Sequence[int],
    *,
    batch_size: int = 64,
) -> Dict[int, torch.Tensor]:
    """Capture M_base pre-MLP residual input (layers[li].mlp.up_proj input, dim d) at ent_pos."""
    dev = get_model_device(model)
    layers = get_transformer_layers(model)
    max_l = max(target_layers)
    acts_all: Dict[int, List[torch.Tensor]] = {li: [] for li in target_layers}

    class _Stop(Exception):
        pass

    for i0 in range(0, len(prompts), batch_size):
        chunk_p = prompts[i0 : i0 + batch_size]
        chunk_e = entities[i0 : i0 + batch_size]
        ids, am = _tokenize_padded(tok, chunk_p, dev)
        max_len = ids.shape[1]
        pos_list: List[int] = []
        for p, ent in zip(chunk_p, chunk_e):
            full_len = len(tok.encode(p, add_special_tokens=False)[:128])
            idx = p.find(ent)
            if idx >= 0:
                pref_len = max(1, min(full_len, len(tok.encode(p[: idx + len(ent)], add_special_tokens=False))))
                pos = (max_len - full_len) + (pref_len - 1)
            else:
                pos = max_len - 1
            pos_list.append(max(max_len - full_len, min(max_len - 1, pos)))
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=dev)
        row_t = torch.arange(len(chunk_p), dtype=torch.long, device=dev)

        batch_acts: Dict[int, torch.Tensor] = {}
        handles = []
        for li in target_layers:
            def _cap(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: torch.Tensor, _li: int = li) -> None:
                batch_acts[_li] = inp[0][row_t, pos_t, :].detach().float().cpu()
            handles.append(layers[li].mlp.up_proj.register_forward_hook(_cap))

        def _stop(_m: nn.Module, _i: Any, _o: Any) -> None:
            raise _Stop()

        sh = layers[max_l].register_forward_hook(_stop)
        try:
            try:
                model(input_ids=ids, attention_mask=am, use_cache=False)
            except _Stop:
                pass
        finally:
            sh.remove()
            for h in handles:
                h.remove()
        for li in target_layers:
            acts_all[li].append(batch_acts[li])
    return {li: torch.cat(acts_all[li], dim=0) for li in target_layers}


@torch.no_grad()
def _extract_null_proj_inputs(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layers_idx: Sequence[int],
    projs: Sequence[str],
    *,
    batch_size: int = 64,
) -> Dict[Tuple[int, str], torch.Tensor]:
    """Capture frozen last-token input activation for every (layer, proj) pair (truncated pass)."""
    dev = get_model_device(model)
    all_layers = get_transformer_layers(model)
    max_l = max(layers_idx)
    acc: Dict[Tuple[int, str], List[torch.Tensor]] = {(li, pr): [] for li in layers_idx for pr in projs}

    class _Stop(Exception):
        pass

    for i0 in range(0, len(prompts), batch_size):
        ids, am = _tokenize_padded(tok, prompts[i0 : i0 + batch_size], dev)
        buf: Dict[Tuple[int, str], torch.Tensor] = {}
        handles = []
        for li in layers_idx:
            for pr in projs:
                mod = getattr(all_layers[li].mlp, pr)
                def _cap(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: torch.Tensor, _k: Tuple[int, str] = (li, pr)) -> None:
                    buf[_k] = inp[0][:, -1, :].detach().float().cpu()
                handles.append(mod.register_forward_hook(_cap))

        def _stop(_m: nn.Module, _i: Any, _o: Any) -> None:
            raise _Stop()

        sh = all_layers[max_l].register_forward_hook(_stop)
        try:
            try:
                model(input_ids=ids, attention_mask=am, use_cache=False)
            except _Stop:
                pass
        finally:
            sh.remove()
            for h in handles:
                h.remove()
        for k, v in buf.items():
            acc[k].append(v)
    return {k: torch.cat(vs, dim=0) for k, vs in acc.items()}


def _fit_g_rel_gate(
    model: nn.Module,
    tok: Any,
    pool: Dict[str, Any],
    bench: Dict[str, Any],
    mid_layers: Sequence[int],
    *,
    temp: float = 3.0,
    seed: int = 7,
) -> Dict[str, Any]:
    """CAL_NULL-trained relation ingress gate (identical template frames, out-of-template tau_g)."""
    l_pre = max(0, int(mid_layers[0]) - 1)
    l_mid = int(mid_layers[len(mid_layers) // 2])
    pos_fit, pos_cal, neg_fit, neg_cal = [], [], [], []
    for e in pool["cal_null_ents"]:
        for rel in pool["relations"]:
            t_item = _make_templates(e, rel, "x")
            pos_fit.extend(t_item["train_qas"])
            pos_fit.append(wrap_qa(f"State the {rel} of {e}."))
            pos_fit.append(wrap_qa(f"Give {e}'s {rel}."))
            pos_cal.extend(t_item["cal_qas"])
        for rel in _CAL_NEG_RELS:
            t_item = _make_templates(e, rel, "x")
            neg_fit.extend(t_item["train_qas"])
            neg_fit.append(wrap_qa(f"State the {rel} of {e}."))
            neg_fit.append(wrap_qa(f"Give {e}'s {rel}."))
            neg_cal.extend(t_item["cal_qas"])
    neg_fit.extend(it.prompt for it in bench["F_cal"][:16])
    neg_fit.extend(it.prompt for it in bench["R_cal"][:16])

    X_pf = _extract_rel_hidden_batched(model, tok, pos_fit, l_pre, l_mid)
    X_nf = _extract_rel_hidden_batched(model, tok, neg_fit, l_pre, l_mid)
    X_fit = np.concatenate([X_pf, X_nf], axis=0)
    y_fit = np.array([1] * len(X_pf) + [0] * len(X_nf))
    sc = StandardScaler().fit(X_fit)
    clf = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=seed).fit(sc.transform(X_fit), y_fit)

    z_pc = clf.decision_function(sc.transform(_extract_rel_hidden_batched(model, tok, pos_cal, l_pre, l_mid)))
    z_nc = clf.decision_function(sc.transform(_extract_rel_hidden_batched(model, tok, neg_cal, l_pre, l_mid)))
    pos_p05, neg_p95 = float(np.quantile(z_pc, 0.05)), float(np.quantile(z_nc, 0.95))
    tau_g_logit = float(neg_p95 + 0.25 * max(0.0, pos_p05 - neg_p95))

    d_model = int(get_transformer_layers(model)[0].mlp.down_proj.weight.shape[0])
    kb_fp16 = round((2 * d_model + 1) * 2 / 1024.0, 2)

    def _predict_prob(prompts: Sequence[str]) -> np.ndarray:
        Xp = _extract_rel_hidden_batched(model, tok, prompts, l_pre, l_mid)
        logits = temp * (clf.decision_function(sc.transform(Xp)) - tau_g_logit)
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    return {
        "l_pre": l_pre,
        "l_mid": l_mid,
        "kb_fp16": kb_fp16,
        "tau_g_logit": round(tau_g_logit, 4),
        "predict_prob": _predict_prob,
    }


class MLPCartridgePatch:
    """Reversible multi-projection MLP cartridge (down_only | up_down | gate_up_down). 0% Attn touched."""

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[int],
        *,
        arch: str,
        rank: int,
        seed: int = 7,
    ) -> None:
        assert arch in ARCH_PROJS, f"Unknown arch: {arch}"
        assert rank >= 1
        torch.manual_seed(seed)
        self.arch = arch
        self.projs = ARCH_PROJS[arch]
        self.layers = [int(li) for li in layers]
        self.rank = int(rank)
        all_layers = get_transformer_layers(model)
        dev = get_model_device(model)

        self.mods: Dict[Tuple[int, str], nn.Module] = {}
        self.B = nn.ParameterDict()
        self.A = nn.ParameterDict()
        total_p = 0
        # Pure rsLoRA scaling normalized by sqrt(#projections)
        self.scale = math.sqrt(16.0 / float(self.rank)) / math.sqrt(float(len(self.projs)))

        for li in self.layers:
            for pr in self.projs:
                mod = getattr(all_layers[li].mlp, pr)
                self.mods[(li, pr)] = mod
                d_out, d_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                key = f"{li}_{pr}"
                self.B[key] = nn.Parameter(torch.zeros((d_out, self.rank), device=dev, dtype=torch.float32))
                self.A[key] = nn.Parameter(
                    torch.randn((self.rank, d_in), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_in))
                )
                total_p += self.rank * (d_out + d_in)
        self.n_params = int(total_p)
        self.d_model = int(all_layers[0].mlp.down_proj.weight.shape[0])
        self.d_ff = int(all_layers[0].mlp.down_proj.weight.shape[1])

    def parameters(self) -> List[nn.Parameter]:
        return list(self.B.values()) + list(self.A.values())

    def get_delta(self, li: int, pr: str) -> torch.Tensor:
        key = f"{li}_{pr}"
        return (self.B[key] @ self.A[key]) * self.scale

    def delta_stats(self) -> Dict[str, Any]:
        per_proj_fro: Dict[str, List[float]] = {pr: [] for pr in self.projs}
        per_proj_erank: Dict[str, List[float]] = {pr: [] for pr in self.projs}
        all_fros, all_eranks = [], []
        with torch.no_grad():
            for li in self.layers:
                for pr in self.projs:
                    key = f"{li}_{pr}"
                    dw = self.get_delta(li, pr).float()
                    w = self.mods[(li, pr)].weight.float()
                    b_mat = self.B[key].float()
                    a_mat = self.A[key].float().T
                    if is_xla_device(dw.device) or is_xla_device(w.device):
                        dw = dw.cpu()
                        w = w.cpu()
                    if is_xla_device(b_mat.device):
                        b_mat = b_mat.cpu()
                    if is_xla_device(a_mat.device):
                        a_mat = a_mat.cpu()
                    fro = float(dw.norm() / w.norm().clamp_min(1e-8))
                    _, rb = torch.linalg.qr(b_mat, mode="reduced")
                    _, ra = torch.linalg.qr(a_mat, mode="reduced")
                    sv = torch.linalg.svdvals((rb @ ra.T) * self.scale)
                    s_sum = sv.sum()
                    if s_sum > 1e-8:
                        p = (sv / s_sum).clamp_min(1e-12)
                        er = float(torch.exp(-(p * p.log()).sum()).item())
                    else:
                        er = 0.0
                    per_proj_fro[pr].append(fro)
                    per_proj_erank[pr].append(er)
                    all_fros.append(fro)
                    all_eranks.append(er)
        return {
            "delta_rel_fro_norm": round(float(np.mean(all_fros)), 4),
            "effective_rank_mean": round(float(np.mean(all_eranks)), 2),
            "fro_by_proj": {pr: round(float(np.mean(vs)), 4) for pr, vs in per_proj_fro.items()},
            "erank_by_proj": {pr: round(float(np.mean(vs)), 2) for pr, vs in per_proj_erank.items()},
        }

    @contextmanager
    def mounted(self) -> Iterator[None]:
        snaps: Dict[Tuple[int, str], torch.Tensor] = {}
        use_xla = any(is_xla_device(mod.weight.device) for mod in self.mods.values())
        try:
            with torch.no_grad():
                for k, mod in self.mods.items():
                    w = mod.weight
                    snaps[k] = w.detach().cpu().clone()
                    dw = self.get_delta(k[0], k[1]).to(device=w.device, dtype=w.dtype)
                    w.add_(dw)
                if use_xla:
                    xla_mark_step()
            yield
        finally:
            with torch.no_grad():
                for k, snap in snaps.items():
                    w = self.mods[k].weight
                    w.copy_(snap.to(device=w.device, dtype=w.dtype))
                if use_xla:
                    xla_mark_step()


def _train_mlp_cartridge(
    model: nn.Module,
    tok: Any,
    patch: MLPCartridgePatch,
    facts: Sequence[Dict[str, Any]],
    *,
    kl_items: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    null_prompts: Sequence[str],
    batch_size: int,
    micro_batch_size: int,
    epochs: int,
    min_steps: int,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    kl_batch: int = 4,
    kl_every: int = 2,
    null_act_weight: float = 0.08,
    k_null: int = 8,
    seed: int = 7,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dev = get_model_device(model)
    use_xla = is_xla_device(dev)
    if torch.cuda.is_available() and not use_xla:
        torch.cuda.reset_peak_memory_stats(dev)

    # Pre-tokenize compactly
    train_examples: List[Tuple[List[int], List[int]]] = []
    val_tok_cache: Dict[str, List[int]] = {}
    for f in facts:
        v = f["value"]
        if v not in val_tok_cache:
            val_tok_cache[v] = tok.encode(" " + v + "\n", add_special_tokens=False)
        t_ids = val_tok_cache[v]
        for q in f["train_qas"]:
            train_examples.append((tok.encode(q, add_special_tokens=False), t_ids))

    xla_train_seq_len = 0
    xla_keep_ce = 0
    xla_kl_seq_len = 16
    if use_xla:
        max_train_len_global = max(
            (min(128, len(p_ids) + len(t_ids)) for p_ids, t_ids in train_examples),
            default=2,
        )
        xla_train_seq_len = min(128, max(8, ((max_train_len_global + 7) // 8) * 8))
        max_val_toks_global = max((len(t_ids) for _, t_ids in train_examples), default=1)
        xla_keep_ce = min(xla_train_seq_len - 1, max_val_toks_global + 1)
        if kl_items:
            max_kl_global = max(int(item[0].shape[0]) for item in kl_items)
            xla_kl_seq_len = min(128, max(16, ((max_kl_global + 15) // 16) * 16))

    micro_bs = max(1, min(micro_batch_size, batch_size))
    grad_accum = max(1, (batch_size + micro_bs - 1) // micro_bs)
    opt = torch.optim.AdamW(patch.parameters(), lr=lr, weight_decay=0.0)
    steps_per_ep = max(1, (len(train_examples) + batch_size - 1) // batch_size)
    total_steps = max(min_steps, epochs * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))

    def _lr_mult(si: int) -> float:
        if si < warmup:
            return float(si + 1) / warmup
        prog = (si - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    cached_null: Dict[Tuple[int, str], torch.Tensor] = {}
    if null_prompts and null_act_weight > 0.0:
        cached_null = _extract_null_proj_inputs(model, tok, list(null_prompts)[:256], patch.layers, patch.projs)

    handles = []
    for (li, pr), mod in patch.mods.items():
        key_str = f"{li}_{pr}"
        def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor, _key: str = key_str) -> torch.Tensor:
            A = patch.A[_key].to(dtype=out.dtype)
            B = patch.B[_key].to(dtype=out.dtype)
            return out + F.linear(F.linear(inp[0], A), B) * patch.scale
        handles.append(mod.register_forward_hook(_hook))

    def _forward_tail(ids_t: torch.Tensor, am_t: torch.Tensor, keep: int) -> torch.Tensor:
        try:
            return model(input_ids=ids_t, attention_mask=am_t, use_cache=False, logits_to_keep=keep).logits
        except TypeError:
            return model(input_ids=ids_t, attention_mask=am_t, use_cache=False).logits[:, -keep:, :]

    log_every = max(100, total_steps // 10)
    ce_start, ce_end, nan_skips = None, 0.0, 0
    order = np.arange(len(train_examples))
    ptr = len(order)
    try:
        for _step in range(total_steps):
            if ptr + batch_size > len(order):
                rng.shuffle(order)
                ptr = 0
            idxs = order[ptr : ptr + batch_size]
            ptr += batch_size

            opt.zero_grad(set_to_none=True)
            step_ce = 0.0
            step_ce_acc: torch.Tensor | None = None
            should_log_ce = (
                _step == 0
                or _step == 24
                or _step == total_steps - 1
                or (_step + 1) % log_every == 0
            )
            total_tok_all = sum(len(train_examples[int(ii)][1]) for ii in idxs)
            nonfinite_step = False

            for mb_i in range(0, len(idxs), micro_bs):
                mb_idxs = idxs[mb_i : mb_i + micro_bs]
                seqs, tlens = [], []
                for ii in mb_idxs:
                    p_ids, t_ids = train_examples[int(ii)]
                    seqs.append(p_ids + t_ids)
                    tlens.append(len(t_ids))
                if use_xla:
                    max_len = xla_train_seq_len
                    keep_ce = xla_keep_ce
                else:
                    max_len = max(len(s) for s in seqs)
                    max_val_toks = max(tlens)
                    keep_ce = min(max_len - 1, max_val_toks + 1)

                # Assemble on CPU first and move once (avoids per-row XLA slicing overhead)
                ids_cpu = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
                am_cpu = torch.zeros((len(seqs), max_len), dtype=torch.long)
                labs_cpu = torch.full((len(seqs), max_len), -100, dtype=torch.long)
                for bi, (s, tlen) in enumerate(zip(seqs, tlens)):
                    if use_xla and len(s) > max_len:
                        s = s[-max_len:]
                        tlen = min(tlen, max_len - 1)
                    L = len(s)
                    ids_cpu[bi, max_len - L :] = torch.tensor(s, dtype=torch.long)
                    am_cpu[bi, max_len - L :] = 1
                    labs_cpu[bi, max_len - tlen :] = ids_cpu[bi, max_len - tlen :]
                ids_b = ids_cpu.to(dev)
                am_b = am_cpu.to(dev)
                labs_b = labs_cpu.to(dev)

                logits_tail = _forward_tail(ids_b, am_b, keep_ce + 1)[:, :-1, :].float()
                ce_sum = F.cross_entropy(
                    logits_tail.reshape(-1, logits_tail.shape[-1]),
                    labs_b[:, -keep_ce:].reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                mb_ce = ce_sum / max(1, total_tok_all)
                if use_xla:
                    mb_ce.backward()
                    if should_log_ce:
                        step_ce_acc = mb_ce.detach() if step_ce_acc is None else (step_ce_acc + mb_ce.detach())
                    if grad_accum > 1:
                        xla_mark_step(dev)
                elif not torch.isfinite(mb_ce):
                    nonfinite_step = True
                else:
                    mb_ce.backward()
                    step_ce += float(mb_ce.item())

            if not use_xla:
                if ce_start is None:
                    ce_start = step_ce
                ce_end = step_ce

            # Single batched forward pass for 4 KL anchors (left-padded, masked over valid last 16 tokens)
            aux = torch.tensor(0.0, device=dev, dtype=torch.float32)
            has_aux = False
            if kl_items and kl_weight > 0.0 and (_step % kl_every == 0):
                picks = rng.integers(0, len(kl_items), size=min(kl_batch, len(kl_items)))
                k_seqs = [kl_items[int(i)][0] for i in picks]
                k_probs_list = [kl_items[int(i)][2] for i in picks]
                max_kl = xla_kl_seq_len if use_xla else max(s.shape[0] for s in k_seqs)
                k_ids_cpu = torch.full((len(picks), max_kl), pad_id, dtype=torch.long)
                k_am_cpu = torch.zeros((len(picks), max_kl), dtype=torch.long)
                k_mask_cpu = torch.zeros((len(picks), 16), dtype=torch.float32)
                k_base_p_cpu = torch.zeros((len(picks), 16, k_probs_list[0].shape[-1]), dtype=torch.float32)
                for bi, (seq_t, bp_t) in enumerate(zip(k_seqs, k_probs_list)):
                    if use_xla and seq_t.shape[0] > max_kl:
                        seq_t = seq_t[-max_kl:]
                    L = seq_t.shape[0]
                    k_ids_cpu[bi, max_kl - L :] = seq_t
                    k_am_cpu[bi, max_kl - L :] = 1
                    tlen = min(16, bp_t.shape[0])
                    k_base_p_cpu[bi, 16 - tlen :, :] = bp_t[-tlen:, :]
                    k_mask_cpu[bi, 16 - tlen :] = 1.0
                k_ids = k_ids_cpu.to(dev)
                k_am = k_am_cpu.to(dev)
                k_mask = k_mask_cpu.to(dev)
                k_base_p = k_base_p_cpu.to(dev)
                k_lg = _forward_tail(k_ids, k_am, 16).float()
                k_lp = F.log_softmax(k_lg, dim=-1)
                # Divide strictly by total valid tokens (fixes batchmean [B,T,V] bug!)
                kl_per_tok = F.kl_div(k_lp, k_base_p, reduction="none").sum(dim=-1)
                kl = (kl_per_tok * k_mask).sum() / k_mask.sum().clamp_min(1.0)
                aux = aux + (kl_weight * float(kl_every)) * kl
                has_aux = True

            if cached_null and null_act_weight > 0.0:
                n_pool = next(iter(cached_null.values())).shape[0]
                n_idxs = rng.integers(0, n_pool, size=min(k_null, n_pool))
                neg_pen = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for k, a_all in cached_null.items():
                    a_n = a_all[n_idxs].to(dev)
                    key_str = f"{k[0]}_{k[1]}"
                    neg_pen = neg_pen + (F.linear(F.linear(a_n, patch.A[key_str]), patch.B[key_str]) * patch.scale).pow(2).mean()
                aux = aux + null_act_weight * (neg_pen / float(len(cached_null)))
                has_aux = True

            if has_aux:
                if use_xla:
                    aux.backward()
                elif not torch.isfinite(aux):
                    nonfinite_step = True
                else:
                    aux.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(patch.parameters(), 1.0)
            if use_xla:
                opt.step()
                sched.step()
                xla_mark_step(dev)
                if should_log_ce and step_ce_acc is not None:
                    step_ce = float(step_ce_acc.item())
                    if ce_start is None:
                        ce_start = step_ce
                    ce_end = step_ce
            else:
                if not nonfinite_step and torch.isfinite(grad_norm):
                    opt.step()
                else:
                    nan_skips += 1
                sched.step()

            if _step == 24 or (_step + 1) % log_every == 0:
                elapsed = time.time() - t0
                ms = elapsed * 1000.0 / (_step + 1)
                eta_m = (total_steps - _step - 1) * ms / 60000.0
                print(f"    step {_step+1}/{total_steps} | ce={step_ce:.3f} | {ms:.0f} ms/st | eta={eta_m:.1f}m", flush=True)
    finally:
        for h in handles:
            h.remove()

    wall = time.time() - t0
    peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if (torch.cuda.is_available() and not use_xla) else 0.0
    return {
        "epochs": epochs,
        "batch_size_eff": batch_size,
        "micro_batch_size": micro_bs,
        "grad_accum": grad_accum,
        "steps_run": total_steps,
        "ms_per_step": round(wall * 1000.0 / max(1, total_steps), 1),
        "lr_effective": round(lr, 6),
        "ce_start": round(ce_start or 0.0, 4),
        "ce_end": round(ce_end, 4),
        "compile_wall_s": round(wall, 2),
        "peak_vram_mb": peak_mb,
        "nan_grad_skips": nan_skips,
    }


def _evaluate_run(
    model: nn.Module,
    tok: Any,
    patch: MLPCartridgePatch,
    facts: Sequence[Dict[str, Any]],
    pool: Dict[str, Any],
    bench: Dict[str, Any],
    special_ids: Sequence[int],
    base_cache: Dict[str, Any],
    g_rel_info: Dict[str, Any],
    *,
    run_id: str,
    phase: str,
    budget_tag: str,
    train_meta: Dict[str, Any],
    seed: int = 7,
) -> Dict[str, Any]:
    n_facts = len(facts)
    n_ent = n_facts // 2

    # 1:1 stratified eval slice (all 2N if N<=1536, else 512 rel-first + 512 ent-first = 1024 queries)
    if n_facts <= 1536:
        sel = list(range(n_facts))
    else:
        sel = _stratified_indices(n_facts, 512)
    eval_rf_p = [facts[i]["eval_qas"][0] for i in sel]
    eval_ef_p = [facts[i]["eval_qas"][1] for i in sel]
    eval_prompts = eval_rf_p + eval_ef_p
    eval_val_ids = [facts[i]["val_id"] for i in sel] * 2
    eval_rels = [facts[i]["relation"] for i in sel] * 2
    eval_ents = [facts[i]["entity"] for i in sel] * 2
    n_half = len(sel)

    # Compact train recall check (up to 256 facts)
    tr_sel = _stratified_indices(n_facts, 256)
    train_prompts = [facts[i]["train_qas"][0] for i in tr_sel]
    train_val_ids = [facts[i]["val_id"] for i in tr_sel]

    # Balanced unstored relations (32 entities x 4 = 128)
    ent_idxs_sub = _stratified_indices(n_ent, 32)
    in_ents_sub = [facts[ei * 2]["entity"] for ei in ent_idxs_sub]
    unstored_prompts = (
        [wrap_qa(f"What is the main export of {e}?") for e in in_ents_sub]
        + [wrap_qa(f"Who is the mayor of {e}?") for e in in_ents_sub]
        + [wrap_qa(f"What is {e}'s main export?") for e in in_ents_sub]
        + [wrap_qa(f"Who is {e}'s mayor?") for e in in_ents_sub]
    )
    unstored_ents = in_ents_sub * 4

    ent_to_vals: Dict[str, Set[int]] = {}
    for f in facts:
        ent_to_vals.setdefault(f["entity"], set()).add(f["val_id"])
    active_val_set = {f["val_id"] for f in facts}
    rel_val_sets = {r: {f["val_id"] for f in facts if f["relation"] == r} for r in pool["relations"]}

    # Disjoint pre-MLP K_train (d=896, invariant to gate/up key edits!)
    k_ent_idxs = _stratified_indices(n_ent, 512)
    k_prompts = [facts[ei * 2]["train_qas"][0] for ei in k_ent_idxs]
    k_ents = [facts[ei * 2]["entity"] for ei in k_ent_idxs]
    q_ev_sel = _stratified_indices(n_half, 128)
    q_ev_p = [eval_rf_p[i] for i in q_ev_sel] + [eval_ef_p[i] for i in q_ev_sel]
    q_ev_e = [facts[sel[i]]["entity"] for i in q_ev_sel] * 2
    ood_prompts = [wrap_qa(f"What is the emblem of {e}?") for e in pool["ood_ents"]]
    ood_ents = list(pool["ood_ents"])

    lkey = tuple(patch.layers)
    kt_key = ("pre_kt", lkey, _prompts_hash(k_prompts))
    if kt_key not in base_cache:
        base_cache[kt_key] = _extract_pre_mlp_entity_inputs(model, tok, k_prompts, k_ents, patch.layers)
    qe_key = ("pre_qe", lkey, _prompts_hash(q_ev_p))
    if qe_key not in base_cache:
        base_cache[qe_key] = _extract_pre_mlp_entity_inputs(model, tok, q_ev_p, q_ev_e, patch.layers)
    qo_key = ("pre_qo", lkey, _prompts_hash(ood_prompts))
    if qo_key not in base_cache:
        base_cache[qo_key] = _extract_pre_mlp_entity_inputs(model, tok, ood_prompts, ood_ents, patch.layers)

    sc_in, sc_ood = [], []
    for li in patch.layers:
        K = F.normalize(base_cache[kt_key][li], dim=-1)
        Qi = F.normalize(base_cache[qe_key][li], dim=-1)
        Qo = F.normalize(base_cache[qo_key][li], dim=-1)
        sc_in.append((Qi @ K.T).max(dim=-1).values.numpy())
        sc_ood.append((Qo @ K.T).max(dim=-1).values.numpy())
    raw_in_m, raw_ood_m = np.mean(sc_in, axis=0), np.mean(sc_ood, axis=0)
    s_key_auroc = round(float(roc_auc_score(np.array([1] * len(raw_in_m) + [0] * len(raw_ood_m)), np.concatenate([raw_in_m, raw_ood_m]))), 4)
    k_train_raw_kb = round(len(patch.layers) * patch.d_model * n_ent * 2 / 1024.0, 1)
    k_train_jl64_kb = round(len(patch.layers) * 64 * n_ent * 2 / 1024.0, 1)

    # g_rel probabilities on eval slice, unstored, and prose L_eval[:12]
    g_in = g_rel_info["predict_prob"](q_ev_p)
    g_uns = g_rel_info["predict_prob"](unstored_prompts)
    prose_texts = list(bench["L_eval"][:12])
    g_prose = g_rel_info["predict_prob"](prose_texts)
    g_rel_auroc = round(float(roc_auc_score(np.array([1] * len(g_in) + [0] * len(g_uns)), np.concatenate([g_in, g_uns]))), 4)
    g_prose_block = float((g_prose < 0.5).mean())

    uns_key = ("top1", _prompts_hash(unstored_prompts))
    if uns_key not in base_cache:
        b_top1, _ = _batched_eval_next_token(model, tok, unstored_prompts, special_ids=special_ids)
        base_cache[uns_key] = b_top1.numpy()
    base_un_ids = base_cache[uns_key]

    snaps = {k: mod.weight.detach().cpu().clone() for k, mod in patch.mods.items()}
    with patch.mounted():
        ev_top1, _ = _batched_eval_next_token(model, tok, eval_prompts, special_ids=special_ids)
        tr_top1, _ = _batched_eval_next_token(model, tok, train_prompts, special_ids=special_ids)
        un_top1, _ = _batched_eval_next_token(model, tok, unstored_prompts, special_ids=special_ids)
        r_acc = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
        cc_acc = float(evaluate_mcq(model, tok, bench["C_cons_eval"])["acc"])
        wh_acc = float(evaluate_mcq(model, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"])["acc"])
        ppl_ungated = float(evaluate_perplexity(model, tok, prose_texts))

    restore_diff = max(float((mod.weight.detach().cpu() - snaps[k]).abs().max().item()) for k, mod in patch.mods.items())

    ev_ids = ev_top1.numpy()
    ev_targets = np.array(eval_val_ids)
    hits_rf = int((ev_ids[:n_half] == ev_targets[:n_half]).sum())
    hits_ef = int((ev_ids[n_half:] == ev_targets[n_half:]).sum())
    hits = hits_rf + hits_ef
    n_ev = len(eval_val_ids)
    recall_open = hits / max(1, n_ev)
    recall_rf = hits_rf / max(1, n_half)
    recall_ef = hits_ef / max(1, n_half)
    recall_train = float((tr_top1.numpy() == np.array(train_val_ids)).mean())

    e_se_or, e_sr_e, e_other, e_drift = 0, 0, 0, 0
    for pid, tid, ent, rel in zip(ev_ids, eval_val_ids, eval_ents, eval_rels):
        if int(pid) == tid:
            continue
        if int(pid) in ent_to_vals.get(ent, set()):
            e_se_or += 1
        elif int(pid) in rel_val_sets.get(rel, set()):
            e_sr_e += 1
        elif int(pid) in active_val_set:
            e_other += 1
        else:
            e_drift += 1

    un_ids = un_top1.numpy()
    gamma_uns = g_uns >= 0.5
    eff_un_ids = np.where(gamma_uns, un_ids, base_un_ids)
    base_noun_rate = sum(1 for pid in base_un_ids if int(pid) in active_val_set) / max(1, len(base_un_ids))
    ung_bleed = sum(1 for pid, e in zip(un_ids, unstored_ents) if int(pid) in ent_to_vals.get(e, set())) / max(1, len(un_ids))
    ent_bleed = sum(1 for pid, e in zip(eff_un_ids, unstored_ents) if int(pid) in ent_to_vals.get(e, set())) / max(1, len(eff_un_ids))
    eff_noun_rate = sum(1 for pid in eff_un_ids if int(pid) in active_val_set) / max(1, len(eff_un_ids))

    ppl_ratio_ungated = ppl_ungated / max(1e-6, base_cache["base_ppl"])
    # Gated prose perplexity: prose blocked by g_rel uses M_base (1.000x); passed prose uses patched
    ppl_ratio_gated = 1.0 if g_prose_block >= 1.0 else (
        g_prose_block * 1.0 + (1.0 - g_prose_block) * ppl_ratio_ungated
    )
    cur_core = (r_acc * 36 + cc_acc * 36 + wh_acc * 16) / 88.0
    core_ret = cur_core / max(1e-6, base_cache["core_88_acc"])

    w_kb = round(patch.n_params * 2 / 1024.0, 1)
    bits_per_fact = math.log2(max(2, pool["cardinality"]))
    dataset_max_bpp = (n_facts * bits_per_fact) / max(1, patch.n_params)
    recalled_bits = n_facts * recall_open * bits_per_fact
    bpp_w = recalled_bits / max(1, patch.n_params)
    total_kb = round(w_kb + k_train_jl64_kb + g_rel_info["kb_fp16"] + 0.5, 1)
    bpp_tot = recalled_bits / max(1.0, total_kb * 512.0)
    dstats = patch.delta_stats()

    return {
        "run_id": run_id,
        "phase": phase,
        "budget": budget_tag,
        "arch": patch.arch,
        "projs": list(patch.projs),
        "N_facts": n_facts,
        "N_ent": n_ent,
        "rank": patch.rank,
        "db_layers": patch.layers,
        "scale": round(patch.scale, 4),
        "seed": seed,
        "train": train_meta,
        "footprint": {
            "n_params": patch.n_params,
            "weights_kb_fp16": w_kb,
            "g_rel_kb_fp16": g_rel_info["kb_fp16"],
            "k_train_raw_pre_mlp_kb_fp16": k_train_raw_kb,
            "k_train_jl64_kb_fp16": k_train_jl64_kb,
            "total_cartridge_kb_jl64": total_kb,
            "params_per_fact": round(patch.n_params / max(1, n_facts), 2),
            "bytes_per_fact_weights": round(patch.n_params * 2 / max(1, n_facts), 2),
            "dataset_max_bpp": round(dataset_max_bpp, 5),
            "recalled_bits": round(recalled_bits, 1),
            "bits_per_weight_param": round(bpp_w, 5),
            "bits_per_total_param_equiv": round(bpp_tot, 5),
            "max_abs_restore_diff": restore_diff,
            **dstats,
        },
        "recall": {
            "unseen_open": round(recall_open, 4),
            "unseen_open_rel_first": round(recall_rf, 4),
            "unseen_open_ent_first": round(recall_ef, 4),
            "unseen_open_ci95": list(_wilson_ci(hits, n_ev)),
            "n_eval": n_ev,
            "train_open_sub": round(recall_train, 4),
        },
        "error_taxonomy": {
            "same_ent_other_rel_bleed": round(e_se_or / max(1, n_ev), 4),
            "same_rel_ent_collision": round(e_sr_e / max(1, n_ev), 4),
            "other_rel_ent_collision": round(e_other / max(1, n_ev), 4),
            "non_cartridge_drift": round(e_drift / max(1, n_ev), 4),
        },
        "core_integrity": {
            "L_ppl_ratio_ungated": round(ppl_ratio_ungated, 4),
            "L_ppl_ratio_gated": round(ppl_ratio_gated, 4),
            "g_rel_prose_block_rate": round(g_prose_block, 4),
            "core_88_acc": round(cur_core, 4),
            "core_retention_88": round(core_ret, 4),
            "R_eval_acc": round(r_acc, 4),
            "C_cons_acc": round(cc_acc, 4),
            "ADV_SHORT_WH_R_acc": round(wh_acc, 4),
        },
        "unstored_rel": {
            "entity_specific_bleed_rate": round(ent_bleed, 4),
            "ungated_entity_bleed_rate": round(ung_bleed, 4),
            "excess_noun_lift": round(eff_noun_rate - base_noun_rate, 4),
            "g_rel_auroc_in_vs_uns": g_rel_auroc,
            "g_rel_pass_rate_in": round(float((g_in >= 0.5).mean()), 4),
            "g_rel_block_rate_uns": round(float((~gamma_uns).mean()), 4),
            "g_rel_tau_logit": g_rel_info["tau_g_logit"],
        },
        "k_train_pre_mlp": {
            "n_k_train_ents_sampled": len(k_ents),
            "s_key_auroc_ood": s_key_auroc,
            "mean_max_cos_in": round(float(raw_in_m.mean()), 4),
            "mean_max_cos_ood": round(float(raw_ood_m.mean()), 4),
        },
    }


def _select_best_arch(phase1_runs: Sequence[Dict[str, Any]]) -> Tuple[str, Dict[str, Any]]:
    by_arch: Dict[str, List[Dict[str, Any]]] = {}
    for r in phase1_runs:
        by_arch.setdefault(r["arch"], []).append(r)
    summary: Dict[str, Any] = {}
    for arch, rs in by_arch.items():
        summary[arch] = {
            "n_runs": len(rs),
            "mean_unseen_open": round(float(np.mean([r["recall"]["unseen_open"] for r in rs])), 4),
            "mean_L_ppl_ratio_ungated": round(float(np.mean([r["core_integrity"]["L_ppl_ratio_ungated"] for r in rs])), 4),
            "mean_core_retention_88": round(float(np.mean([r["core_integrity"]["core_retention_88"] for r in rs])), 4),
            "mean_bits_per_weight_param": round(float(np.mean([r["footprint"]["bits_per_weight_param"] for r in rs])), 5),
        }
    best_recall = max(v["mean_unseen_open"] for v in summary.values())
    contenders = [a for a, v in summary.items() if v["mean_unseen_open"] >= best_recall - 0.015]
    winner = min(
        contenders,
        key=lambda a: (summary[a]["mean_L_ppl_ratio_ungated"], -summary[a]["mean_core_retention_88"], -summary[a]["mean_unseen_open"]),
    )
    return winner, summary


def _phase1_specs(mid5: List[int]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for N, ep in ((1536, 12), (3072, 10), (6144, 8)):
        for arch in ("down_only", "up_down", "gate_up_down"):
            specs.append({
                "phase": "P1", "budget": "1x", "arch": arch, "N": N,
                "r": BASE_RANK_1X[arch], "layers": mid5, "bs": 64, "mbs": 64,
                "epochs": ep, "min_steps": 576, "seed": 7,
            })
    return specs


def _phase2_specs(winner: str, mid5: List[int], mid10: List[int]) -> List[Dict[str, Any]]:
    r1 = BASE_RANK_1X[winner]
    return [
        # 1x (5L, ~1.01 MB) pushed to 16K to find true recall knee
        {"phase": "P2", "budget": "1x", "arch": winner, "N": 16384, "r": r1, "layers": mid5, "bs": 128, "mbs": 128, "epochs": 6, "min_steps": 400, "seed": 7},
        # 4x (5L, ~4.05 MB) scaling up to 64K
        {"phase": "P2", "budget": "4x", "arch": winner, "N": 16384, "r": r1 * 4, "layers": mid5, "bs": 128, "mbs": 128, "epochs": 6, "min_steps": 400, "seed": 7},
        {"phase": "P2", "budget": "4x", "arch": winner, "N": 32768, "r": r1 * 4, "layers": mid5, "bs": 128, "mbs": 128, "epochs": 5, "min_steps": 400, "seed": 7},
        {"phase": "P2", "budget": "4x", "arch": winner, "N": 65536, "r": r1 * 4, "layers": mid5, "bs": 128, "mbs": 128, "epochs": 4, "min_steps": 400, "seed": 7},
        # 16x (10L, ~16.2 MB) scaling up to 64K
        {"phase": "P2", "budget": "16x", "arch": winner, "N": 32768, "r": r1 * 8, "layers": mid10, "bs": 128, "mbs": 128, "epochs": 5, "min_steps": 400, "seed": 7},
        {"phase": "P2", "budget": "16x", "arch": winner, "N": 65536, "r": r1 * 8, "layers": mid10, "bs": 128, "mbs": 128, "epochs": 4, "min_steps": 400, "seed": 7},
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", type=str, default="qwen25_05b")
    ap.add_argument("--dtype", type=str, default="float32")
    ap.add_argument("--phase", type=str, default="all", choices=("minimal3k", "compare", "scale64k", "all"))
    ap.add_argument("--winner", type=str, default=None, choices=("down_only", "up_down", "gate_up_down"))
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--kl-weight", type=float, default=3.5)
    ap.add_argument("--null-act-weight", type=float, default=0.08)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick-smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.dtype == "bfloat16" and getattr(torch.version, "hip", None) is not None:
        raise AssertionError("Avoid bfloat16 on ROCm gfx1030; use float16 or float32.")

    out_path = args.out or (REPO_ROOT / "reports" / f"exp15_mlp_key_scaling_{args.tag}.json")
    t_start = time.time()

    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    special_ids = get_special_token_ids(tok)
    dev = get_model_device(model)
    num_layers = len(get_transformer_layers(model))
    mid5 = _default_mid_layers(num_layers, width=5)
    mid10 = _default_mid_layers(num_layers, width=10)
    bench = build_all_benchmarks()

    n_ent_max = 128 if args.quick_smoke else (1536 if args.phase == "minimal3k" else (3072 if args.phase == "compare" else 32768))
    pool = build_exp15_pool(tok, n_ent_max=n_ent_max, cardinality=256, seed=7)

    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_CC = float(evaluate_mcq(model, tok, bench["C_cons_eval"])["acc"])
    base_WH = float(evaluate_mcq(model, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"])["acc"])
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))
    base_cache: Dict[str, Any] = {
        "core_88_acc": (base_R * 36 + base_CC * 36 + base_WH * 16) / 88.0,
        "base_ppl": base_ppl,
    }

    # Precompute KL base probabilities once (last <=16 tokens per prompt)
    kl_texts = list(bench["L_cal"][:16]) + [it.prompt for it in bench["R_cal"]]
    kl_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for txt in kl_texts:
            seq = torch.tensor(tok.encode(txt, add_special_tokens=False)[:128], dtype=torch.long)
            if seq.numel() < 4:
                continue
            tlen = min(16, int(seq.numel()))
            lg = model(input_ids=seq.unsqueeze(0).to(dev), use_cache=False).logits[0, -tlen:, :].float()
            kl_items.append((seq, torch.ones_like(seq), F.softmax(lg, dim=-1).detach().cpu()))

    g_rel_info = _fit_g_rel_gate(model, tok, pool, bench, mid5, seed=7)

    done_runs: List[Dict[str, Any]] = []
    done_ids: Set[str] = set()
    phase1_winner: str | None = args.winner
    phase1_summary: Dict[str, Any] = {}
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        done_runs = list(prev.get("runs", []))
        done_ids = {r["run_id"] for r in done_runs}
        phase1_winner = phase1_winner or prev.get("phase1_winner")
        phase1_summary = prev.get("phase1_summary", {})

    def _save() -> None:
        report = {
            "experiment": "exp15_mlp_key_scaling_64k",
            "model_id": args.model,
            "tag": args.tag,
            "dtype": args.dtype,
            "phase": args.phase,
            "mid5": mid5,
            "mid10": mid10,
            "base_metrics": {
                "R_eval_acc": round(base_R, 4),
                "C_cons_acc": round(base_CC, 4),
                "ADV_SHORT_WH_R_acc": round(base_WH, 4),
                "core_88_acc": round(base_cache["core_88_acc"], 4),
                "L_eval_ppl": round(base_ppl, 4),
            },
            "phase1_winner": phase1_winner,
            "phase1_summary": phase1_summary,
            "runs": done_runs,
            "elapsed_s": round(time.time() - t_start, 2),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _run_spec(spec: Dict[str, Any]) -> None:
        run_id = f"{spec['phase']}_{spec['budget']}_{spec['arch']}_N{spec['N']}_r{spec['r']}_L{len(spec['layers'])}_s{spec['seed']}"
        if run_id in done_ids:
            print(f"[SKIP] {run_id}", flush=True)
            return
        facts = _materialize_facts(pool, spec["N"])
        n_ent = spec["N"] // 2
        cal_null_part = (
            [wrap_qa(f"What is the emblem of {e}?") for e in pool["cal_null_ents"]]
            + [wrap_qa(f"Tell me {e}'s emblem.") for e in pool["cal_null_ents"]]
        )
        ent_sub = [facts[ei * 2]["entity"] for ei in _stratified_indices(n_ent, 48)]
        in_null_part = (
            [wrap_qa(f"Who is the founder of {e}?") for e in ent_sub]
            + [wrap_qa(f"Who was {e}'s founder?") for e in ent_sub]
            + [wrap_qa(f"Which river flows through {e}?") for e in ent_sub]
            + [wrap_qa(f"What is {e}'s main river?") for e in ent_sub]
        )
        null_prompts = (cal_null_part + in_null_part)[:256]

        patch = MLPCartridgePatch(model, spec["layers"], arch=spec["arch"], rank=spec["r"], seed=spec["seed"])
        print(f"[RUN] {run_id} (params={patch.n_params:,}, scale={patch.scale:.3f}, bs={spec['bs']}/{spec['mbs']}, ep={spec['epochs']})", flush=True)
        tr_meta = _train_mlp_cartridge(
            model, tok, patch, facts,
            kl_items=kl_items, null_prompts=null_prompts,
            batch_size=spec["bs"], micro_batch_size=spec["mbs"],
            epochs=spec["epochs"], min_steps=spec["min_steps"],
            lr=args.lr, kl_weight=args.kl_weight,
            null_act_weight=args.null_act_weight, k_null=8, seed=spec["seed"],
        )
        res = _evaluate_run(
            model, tok, patch, facts, pool, bench, special_ids, base_cache, g_rel_info,
            run_id=run_id, phase=spec["phase"], budget_tag=spec["budget"],
            train_meta=tr_meta, seed=spec["seed"],
        )
        done_runs.append(res)
        done_ids.add(run_id)
        _save()
        print(
            f"  -> open={res['recall']['unseen_open']:.3f} (rf={res['recall']['unseen_open_rel_first']:.3f} ef={res['recall']['unseen_open_ent_first']:.3f}) "
            f"ppl_ung={res['core_integrity']['L_ppl_ratio_ungated']:.3f} ppl_g={res['core_integrity']['L_ppl_ratio_gated']:.3f} "
            f"core={res['core_integrity']['core_retention_88']:.3f} bleed={res['unstored_rel']['entity_specific_bleed_rate']:.3f} "
            f"bpp={res['footprint']['bits_per_weight_param']:.4f} ms/st={tr_meta['ms_per_step']} ({tr_meta['compile_wall_s']}s)",
            flush=True,
        )

    if args.quick_smoke:
        for arch in ("down_only", "up_down", "gate_up_down"):
            _run_spec({
                "phase": "SMK", "budget": "1x", "arch": arch, "N": 192,
                "r": BASE_RANK_1X[arch], "layers": mid5, "bs": 64, "mbs": 64,
                "epochs": 6, "min_steps": 80, "seed": 7,
            })
        phase1_winner, phase1_summary = _select_best_arch([r for r in done_runs if r["phase"] == "SMK"])
        _save()
        print(f"=== EXP15_SMOKE_DONE winner={phase1_winner} summary={phase1_summary} ===", flush=True)
        return

    if args.phase == "minimal3k":
        for arch in ("down_only", "up_down", "gate_up_down"):
            _run_spec({
                "phase": "P1", "budget": "1x", "arch": arch, "N": 3072,
                "r": BASE_RANK_1X[arch], "layers": mid5, "bs": 64, "mbs": 64,
                "epochs": 10, "min_steps": 576, "seed": 7,
            })
        p1_runs = [r for r in done_runs if r["phase"] == "P1" and r["N_facts"] == 3072]
        if p1_runs:
            phase1_winner, phase1_summary = _select_best_arch(p1_runs)
            _save()
            print(f"\n=== MINIMAL 3K WINNER: {phase1_winner} | {json.dumps(phase1_summary)} ===\n", flush=True)
        print(f"=== EXP15_MINIMAL3K_DONE ({len(done_runs)} runs -> {out_path}) ===", flush=True)
        return

    if args.phase in ("compare", "all"):
        for spec in _phase1_specs(mid5):
            _run_spec(spec)
        p1_runs = [r for r in done_runs if r["phase"] == "P1"]
        if p1_runs:
            phase1_winner, phase1_summary = _select_best_arch(p1_runs)
            _save()
            print(f"\n=== PHASE 1 WINNER: {phase1_winner} | {json.dumps(phase1_summary)} ===\n", flush=True)

    if args.phase in ("scale64k", "all"):
        assert phase1_winner in ARCH_PROJS, "Need --winner or completed Phase 1 before Phase 2!"
        for spec in _phase2_specs(phase1_winner, mid5, mid10):
            _run_spec(spec)

    print(f"=== EXP15_DONE ({len(done_runs)} runs -> {out_path}) ===", flush=True)


if __name__ == "__main__":
    main()
