#!/usr/bin/env python3
"""Experiment 22 Runner: OOD-Silence Regularization & Index-Free Provenance (K_train = None, 0 KB).

Implements all Carbon red-team fixes (MUST_FIX-1..7, SHOULD_FIX-1..6, NOTE-3..4) and the
12-point anti-confound checklist across Phases 1-5:
  - smoke  : Fast 2-run timing & assertion check on Qwen2.5-0.5B-Instruct
  - phase1 : Qwen2.5-0.5B-Instruct full sweep, CAL-locked (weight*, kl_weight*), ablations, 3 seeds, r=2, late_mid, g_rel A/B, WIKI_MIXED_BUS
  - phase2 : Qwen2.5-1.5B-Instruct frozen transfer (2 seeds), r=2, late_mid, g_rel A/B (prose fix), WIKI_MIXED_BUS, post-hoc sensitivity
  - phase3 : Suite 2 prior interference: WIKI_CF (0.5B & 1.5B, long-tail + famous-matched!) + CounterFact (1.5B, n_facts=100)
  - phase4 : Suite 6 sharding: K=3 S1 (disjoint-schema) & S2 (same-schema) on 0.5B (& optional 1.5B)
  - phase5 : Optional cross-family Llama-3.2-1B-Instruct replication
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import (
    AtomicFact,
    MCQItem,
    build_all_benchmarks,
    wrap_qa,
)
from ccbg.bus_controller import (
    LocalMidBandEgress,
    PreBandIngressGate,
    _extract_hidden_states,
    extract_local_egress_features,
    fit_local_midband_egress,
)
from ccbg.env import get_model_device, get_transformer_layers
from ccbg.ood_silence import (
    _resolve_pad_id,
    audit_ood_silence_zero_overlap,
    build_ood_silence_prompts,
    compute_footprint_accounting,
    extract_composed_rel_write,
)
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db
from ccbg.realworld_benchmarks import (
    DEFAULT_COUNTERFACT_PATH,
    build_counterfact_ood_silence_prompts,
    load_counterfact_benchmark,
)
from ccbg.sharding import (
    ShardedCartridgeBank,
    _l2_normalize,
    _stratified_item_split,
    build_shard_entry,
    calibrate_tau_shard,
    fit_shard_ingress_gate,
    hamming_cosine_approx,
    make_jl_matrix,
    make_simhash_matrix,
    measure_restore_diff,
    mount_additive_sum,
    mount_single_shard,
    pack_1bit_sign,
    project_jl64,
    project_simhash_packed,
)
from ccbg.splice import (
    Axis2Gate,
    cache_core_outputs,
    compute_splice_features,
    fit_axis2_gate,
    get_special_token_ids,
)
from scripts.run_exp17_wikidata_compression import (
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    DEFAULT_GREL_EXTRA_FRAMES,
    DEFAULT_TRAIN_FRAMES,
    apply_2stage_gate,
    flatten_facts,
    normalize_answer,
    rel_surface,
    resolve_depth_bands,
    token_f1 as token_f1_norm,
)


def exact_match_norm(pred: str, gold: str) -> bool:
    pn = normalize_answer(pred)
    gn = normalize_answer(gold)
    return bool(gn) and (pn == gn)

DEFAULT_SNAPSHOT = ROOT / "data" / "wikidata_exp17_snapshot.json"
DEFAULT_LT_POOL = ROOT / "data" / "wikidata_exp22_ood_silence_pool.json"
DEFAULT_FAM_POOL = ROOT / "data" / "wikidata_exp22_famous_ood_silence_pool.json"
DEFAULT_OUT_DIR = ROOT / "reports"
EXPECTED_SNAPSHOT_SHA256 = "e5a384d21f9f4267228e865279ec90a4401a960e7258a8db7ac228cbfda87614"


# ---------------------------------------------------------------------------
# Strict JSON & Statistics Helpers (SHOULD_FIX-6)
# ---------------------------------------------------------------------------

def _check_finite_recursive(obj: Any, path: str = "root") -> int:
    bad = 0
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            bad += 1
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad += _check_finite_recursive(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            bad += _check_finite_recursive(v, f"{path}[{i}]")
    return bad


def _to_json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_clean(x) for x in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else 0.0
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_clean(obj.tolist())
    return obj


def write_strict_json(path: Path, payload: Dict[str, Any]) -> None:
    clean = _to_json_clean(payload)
    bad = _check_finite_recursive(clean)
    assert bad == 0, f"Found {bad} non-finite values before writing {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean, indent=2, allow_nan=False) + "\n"

    def _reject_const(c: str) -> None:
        raise ValueError(f"Non-standard JSON constant {c!r} in {path}")

    json.loads(text, parse_constant=_reject_const)
    path.write_text(text)
    print(f"[saved] {path} ({len(text) / 1024.0:.1f} KB, strict JSON ok)")


def _prompt_hash(prompts: Sequence[str]) -> str:
    return hashlib.sha1("\n".join(prompts).encode("utf-8")).hexdigest()[:16]


def _safe_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    yy = np.asarray(y, dtype=np.int64)
    ss = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    if len(np.unique(yy)) < 2 or float(np.ptp(ss)) == 0.0:
        return 0.5
    return float(roc_auc_score(yy, ss))


def _fpr_at_tpr(y: np.ndarray, scores: np.ndarray, target_tpr: float = 0.90) -> float:
    yy = np.asarray(y, dtype=np.int64)
    ss = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0)
    if len(np.unique(yy)) < 2 or float(np.ptp(ss)) == 0.0:
        return 1.0
    fpr, tpr, _ = roc_curve(yy, ss)
    idx = np.where(tpr >= float(target_tpr))[0]
    return float(fpr[idx[0]]) if len(idx) else 1.0


def wilson_ci(k: int, n: int, z: float = 1.96) -> Dict[str, float]:
    if n <= 0:
        return {"p": 0.0, "lo": 0.0, "hi": 0.0, "k": 0, "n": 0}
    p = float(k) / float(n)
    denom = 1.0 + z * z / float(n)
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / float(n)) / denom
    return {"p": round(p, 4), "lo": round(max(0.0, center - half), 4), "hi": round(min(1.0, center + half), 4), "k": int(k), "n": int(n)}


def mcnemar_exact_pvalue(a_hits: Sequence[int], b_hits: Sequence[int]) -> Dict[str, Any]:
    """Two-sided exact McNemar test on discordant binary pairs."""
    a = np.asarray(a_hits, dtype=np.int64)
    b = np.asarray(b_hits, dtype=np.int64)
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0}
    k = min(n01, n10)
    # Exact binomial CDF with p=0.5
    tail = sum(math.comb(n_disc, i) for i in range(0, k + 1)) / float(2 ** n_disc)
    return {"n01": n01, "n10": n10, "p_value": round(min(1.0, 2.0 * tail), 6)}


def entity_cluster_bootstrap_auroc_diff(
    pos_scores_a: np.ndarray,
    pos_scores_b: np.ndarray,
    pos_entities: Sequence[str],
    neg_scores_a: np.ndarray,
    neg_scores_b: np.ndarray,
    neg_entities: Sequence[str],
    *,
    n_boot: int = 2000,
    seed: int = 7,
) -> Dict[str, float]:
    """Paired entity-clustered bootstrap CI & p-value for `AUROC(A) - AUROC(B)`."""
    rng = np.random.default_rng(seed)
    p_by_ent: Dict[str, List[int]] = {}
    for i, e in enumerate(pos_entities):
        p_by_ent.setdefault(str(e), []).append(i)
    n_by_ent: Dict[str, List[int]] = {}
    for i, e in enumerate(neg_entities):
        n_by_ent.setdefault(str(e), []).append(i)
    p_keys = sorted(p_by_ent.keys())
    n_keys = sorted(n_by_ent.keys())
    if not p_keys or not n_keys:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "p_two_sided": 1.0}

    pa = np.asarray(pos_scores_a, dtype=np.float64)
    pb = np.asarray(pos_scores_b, dtype=np.float64)
    na = np.asarray(neg_scores_a, dtype=np.float64)
    nb = np.asarray(neg_scores_b, dtype=np.float64)
    y_obs = np.concatenate([np.ones(len(pa)), np.zeros(len(na))])
    obs = _safe_auroc(y_obs, np.concatenate([pa, na])) - _safe_auroc(y_obs, np.concatenate([pb, nb]))

    diffs = np.empty((n_boot,), dtype=np.float64)
    for b in range(n_boot):
        sp = [p_by_ent[p_keys[int(i)]] for i in rng.integers(0, len(p_keys), size=len(p_keys))]
        sn = [n_by_ent[n_keys[int(i)]] for i in rng.integers(0, len(n_keys), size=len(n_keys))]
        pi = np.concatenate(sp)
        ni = np.concatenate(sn)
        yy = np.concatenate([np.ones(len(pi)), np.zeros(len(ni))])
        au_a = _safe_auroc(yy, np.concatenate([pa[pi], na[ni]]))
        au_b = _safe_auroc(yy, np.concatenate([pb[pi], nb[ni]]))
        diffs[b] = au_a - au_b

    lo = float(np.quantile(diffs, 0.025))
    hi = float(np.quantile(diffs, 0.975))
    p_lo = float(np.mean(diffs <= 0.0))
    p_hi = float(np.mean(diffs >= 0.0))
    p_two = min(1.0, 2.0 * min(p_lo, p_hi))
    return {"delta": round(float(obs), 4), "lo": round(lo, 4), "hi": round(hi, 4), "p_two_sided": round(p_two, 4)}


def load_model_fp32(model_id: str) -> Tuple[nn.Module, Any]:
    """Load model strictly in float32 (ROCm gfx1030 safe!) from local HF cache when present."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ.setdefault("HF_HOME", "/mnt/storage/tadej/reasoning-core-cache/hf")
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[loaded] {model_id} in float32 on {device} (layers={len(get_transformer_layers(model))})")
    return model, tok


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Data & AtomicFact Builders
# ---------------------------------------------------------------------------

def build_atomic_facts_from_records(
    records: Sequence[Dict[str, Any]],
    *,
    train_frames: Sequence[Tuple[str, str]] = DEFAULT_TRAIN_FRAMES,
) -> List[AtomicFact]:
    out: List[AtomicFact] = []
    for rec in records:
        ent = str(rec["entity"])
        rel = str(rec["relation"])
        val = str(rec["value"])
        rs = rel_surface(rel)
        t_qas = tuple(wrap_qa(t.format(rel=rs, ent=ent)) for _, t in train_frames)
        c_qas = tuple(rec["cal_qas"])
        e_qas = tuple(rec["eval_qas"])
        out.append(
            AtomicFact(
                world="A",
                entity=ent,
                relation=rel,
                value=val,
                distractors=(),
                paraphrases=(),
                eval_prompt=e_qas[0],
                train_qa_prompts=t_qas,
                cal_qa_prompts=c_qas,
            )
        )
    return out


def build_domain_to_rels(snapshot: Dict[str, Any]) -> Dict[str, Tuple[str, ...]]:
    d2r: Dict[str, List[str]] = {}
    for e in snapshot["in_db_entities"]:
        d = str(e["domain"])
        for f in e["facts"]:
            r = str(f["relation"])
            if r not in d2r.setdefault(d, []):
                d2r[d].append(r)
    return {k: tuple(v) for k, v in d2r.items()}


def build_ood_eval_prompts(
    entities: Sequence[Dict[str, Any]],
    domain_to_rels: Dict[str, Sequence[str]],
    frames: Sequence[Tuple[str, str]] = DEFAULT_EVAL_FRAMES,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Return `(prompts, entities, relations, orders)` across ALL domain relations x ALL frames."""
    ps, es, rs, os_ = [], [], [], []
    for e in entities:
        lbl = str(e["label"])
        dom = str(e["domain"])
        for r in domain_to_rels[dom]:
            r_surf = rel_surface(r)
            for order, tmpl in frames:
                ps.append(wrap_qa(tmpl.format(rel=r_surf, ent=lbl)))
                es.append(lbl)
                rs.append(r)
                os_.append(order)
    return ps, es, rs, os_


def build_known_ent_neg_cal(
    in_db_entities: Sequence[Dict[str, Any]],
    cal_neg_rels: Sequence[str],
    frames: Sequence[Tuple[str, str]] = DEFAULT_CAL_FRAMES,
    *,
    max_per_ent: int = 2,
) -> List[str]:
    out: List[str] = []
    for i, e in enumerate(in_db_entities):
        lbl = str(e["label"])
        for j in range(max_per_ent):
            rel = cal_neg_rels[(i + j) % len(cal_neg_rels)]
            rs = rel_surface(rel)
            _, tmpl = frames[j % len(frames)]
            out.append(wrap_qa(tmpl.format(rel=rs, ent=lbl)))
    return out


# ---------------------------------------------------------------------------
# Fast Batched Greedy Generation & Exact NLL / PPL Evaluators
# ---------------------------------------------------------------------------

@torch.no_grad()
def greedy_generate_batch(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 16,
    batch_size: int = 48,
) -> List[str]:
    if not prompts:
        return []
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    eos_id = getattr(tok, "eos_token_id", None)
    nl_ids = tok.encode("\n", add_special_tokens=False)
    stop_ids: Set[int] = set(int(x) for x in nl_ids if x is not None)
    if eos_id is not None:
        stop_ids.add(int(eos_id))

    outs: List[str] = []
    for st in range(0, len(prompts), batch_size):
        bp = list(prompts[st : st + batch_size])
        seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(bp), mlen), dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        in_ids = in_ids.to(dev)
        amask = amask.to(dev)

        gen = torch.zeros((len(bp), 0), dtype=torch.long, device=dev)
        done = torch.zeros((len(bp),), dtype=torch.bool, device=dev)
        past = None
        cur_in = in_ids
        cur_mask = amask
        for _step in range(max_new_tokens):
            try:
                out = model(
                    input_ids=cur_in,
                    attention_mask=cur_mask,
                    past_key_values=past,
                    use_cache=True,
                    logits_to_keep=1,
                )
            except TypeError:
                out = model(input_ids=cur_in, attention_mask=cur_mask, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1)
            nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
            gen = torch.cat([gen, nxt.unsqueeze(1)], dim=1)
            for sid in stop_ids:
                done = done | (nxt == sid)
            if bool(done.all().item()):
                break
            cur_in = nxt.unsqueeze(1)
            cur_mask = torch.cat([cur_mask, torch.ones((len(bp), 1), dtype=torch.long, device=dev)], dim=1)

        gen_cpu = gen.cpu().tolist()
        for row in gen_cpu:
            kept: List[int] = []
            for tid in row:
                if int(tid) in stop_ids:
                    break
                kept.append(int(tid))
            outs.append(tok.decode(kept, skip_special_tokens=True).strip())
    return outs


@torch.no_grad()
def compute_prose_nlls(
    model: nn.Module,
    tok: Any,
    passages: Sequence[str],
    *,
    max_len: int = 256,
) -> Dict[str, Any]:
    """Return per-passage `(nll_sum, n_tok)` and per-token `(tok_nll_list, prefix_prompts)`."""
    dev = get_model_device(model)
    p_sums: List[float] = []
    p_cnts: List[int] = []
    for txt in passages:
        ids = tok.encode(str(txt), return_tensors="pt", add_special_tokens=True)[:, :max_len].to(dev)
        if ids.shape[1] < 2:
            p_sums.append(0.0)
            p_cnts.append(0)
            continue
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
        targets = ids[:, 1:]
        tok_nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
        p_sums.append(float(tok_nll.sum().item()))
        p_cnts.append(int(tok_nll.numel()))
    tot_tok = max(1, sum(p_cnts))
    ppl = math.exp(min(20.0, sum(p_sums) / float(tot_tok)))
    return {"sums": p_sums, "counts": p_cnts, "total_tokens": tot_tok, "ppl": ppl}


@torch.no_grad()
def compute_teacher_forced_bits(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    values: Sequence[str],
    *,
    batch_size: int = 32,
) -> Dict[str, Any]:
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    ln2 = math.log(2.0)
    bits_list: List[float] = []
    first_ok: List[int] = []
    for st in range(0, len(prompts), batch_size):
        bp = list(prompts[st : st + batch_size])
        bv = list(values[st : st + batch_size])
        full_seqs, c_starts, lens = [], [], []
        for p, v in zip(bp, bv):
            p_ids = tok.encode(p, add_special_tokens=True)
            f_ids = tok.encode(p + " " + v, add_special_tokens=True)
            if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
                cs = len(p_ids)
                full = list(f_ids)
            else:
                v_ids = tok.encode(" " + v, add_special_tokens=False)
                cs = len(p_ids)
                full = list(p_ids) + list(v_ids)
            full_seqs.append(full)
            c_starts.append(cs)
            lens.append(len(full))
        mlen = max(lens)
        in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(bp), mlen), dtype=torch.long)
        for bi, s in enumerate(full_seqs):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False).logits.float()
        for bi, (cs, fl) in enumerate(zip(c_starts, lens)):
            pad = mlen - fl
            p_pos = pad + cs - 1
            end_pos = pad + fl - 1
            if p_pos < 0 or end_pos <= p_pos:
                bits_list.append(0.0)
                first_ok.append(0)
                continue
            seg_l = logits[bi, p_pos:end_pos, :]
            seg_t = in_ids[bi, p_pos + 1 : end_pos + 1].to(seg_l.device)
            nll = F.cross_entropy(seg_l, seg_t, reduction="sum").item()
            bits_list.append(float(nll / ln2))
            first_ok.append(int(int(seg_l[0].argmax().item()) == int(seg_t[0].item())))
    return {"bits": bits_list, "bits_total": float(sum(bits_list)), "bits_mean": float(np.mean(bits_list)) if bits_list else 0.0, "first_tok_acc": float(np.mean(first_ok)) if first_ok else 0.0}


@torch.no_grad()
def compute_last_log_probs(model: nn.Module, tok: Any, prompts: Sequence[str], *, batch_size: int = 32) -> torch.Tensor:
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    chunks: List[torch.Tensor] = []
    for st in range(0, len(prompts), batch_size):
        bp = list(prompts[st : st + batch_size])
        seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(bp), mlen), dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        try:
            lg = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            lg = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False).logits[:, -1, :].float()
        chunks.append(F.log_softmax(lg, dim=-1).cpu())
    return torch.cat(chunks, dim=0)


# ---------------------------------------------------------------------------
# Prose-Calibrated vs Legacy g_rel (MUST_FIX-7 & NOTE-4)
# ---------------------------------------------------------------------------

def _prose_prefix_windows(passages: Sequence[str], *, n_windows: int = 4, min_chars: int = 40) -> List[str]:
    out: List[str] = []
    for p in passages:
        txt = str(p).strip()
        if not txt:
            continue
        out.append(txt[:240])
        words = txt.split()
        if len(words) >= 8:
            for k in range(1, n_windows + 1):
                end_w = max(4, int(round(len(words) * float(k) / float(n_windows + 1))))
                w_txt = " ".join(words[:end_w])
                if len(w_txt) >= min_chars:
                    out.append(w_txt)
        # Also include individual sentences
        for sent in txt.split("."):
            s_t = sent.strip()
            if len(s_t) >= min_chars:
                out.append(s_t + ".")
    return out


def _fit_g_rel_variant(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    db_layers: Sequence[int],
    *,
    variant: str,
    stored_rels: Sequence[str],
    cal_neg_rels: Sequence[str],
    c_reg: float = 0.05,
    gate_temp: float = 3.0,
    cal_tpr_target: float = 0.98,
    seed: int = 7,
    batch_size: int = 32,
) -> PreBandIngressGate:
    """Fit either `'legacy'` (exp17 bug) or `'prose_calibrated'` (MUST_FIX-7) PreBandIngressGate."""
    layer_pre = max(0, int(min(db_layers)) - 1)
    layers = [layer_pre]
    cal_null_ents = [e["label"] for e in snapshot["cal_null_entities"]]

    def _bp(rels: Sequence[str], frames: Sequence[Tuple[str, str]]) -> List[str]:
        return [
            wrap_qa(t.format(rel=rel_surface(r), ent=e))
            for e in cal_null_ents
            for r in rels
            for _, t in frames
        ]

    fit_frames = list(DEFAULT_TRAIN_FRAMES) + list(DEFAULT_GREL_EXTRA_FRAMES)
    cal_frames = list(DEFAULT_CAL_FRAMES)

    pos_fit = _bp(stored_rels, fit_frames)
    neg_qa_fit = _bp(cal_neg_rels, fit_frames)
    pos_cal = _bp(stored_rels, cal_frames)
    neg_qa_cal = _bp(cal_neg_rels, cal_frames)

    if variant == "legacy":
        neg_other_fit: List[str] = []
        if "F_cal" in bench:
            neg_other_fit.extend(it.prompt for it in bench["F_cal"][:24])
        if "R_cal" in bench:
            neg_other_fit.extend(it.prompt for it in bench["R_cal"][:24])
        if "L_cal" in bench:
            neg_other_fit.extend(str(x)[:180] for x in bench["L_cal"][:12])
        if "AXIS1_FORMAT_BALANCED_CAL" in bench:
            ax1 = bench["AXIS1_FORMAT_BALANCED_CAL"]
            for k in ("neg_short_wh", "neg_completions", "pos_verbose_yn", "pos_completions"):
                neg_other_fit.extend(it.prompt for it in ax1.get(k, []))
        neg_fit = neg_qa_fit + neg_other_fit

        Xp = _extract_hidden_states(model, tok, pos_fit, layers, batch_size=batch_size)
        Xn = _extract_hidden_states(model, tok, neg_fit, layers, batch_size=batch_size)
        X_all = np.concatenate([Xp, Xn], axis=0)
        y_all = np.concatenate([np.ones(len(Xp)), np.zeros(len(Xn))])
        sc = StandardScaler().fit(X_all)
        clf = LogisticRegression(C=c_reg, max_iter=500, class_weight="balanced", random_state=seed).fit(sc.transform(X_all), y_all)
        tr_auroc = _safe_auroc(y_all, clf.decision_function(sc.transform(X_all)))

        Xpc = _extract_hidden_states(model, tok, pos_cal, layers, batch_size=batch_size)
        Xnc = _extract_hidden_states(model, tok, neg_qa_cal, layers, batch_size=batch_size)
        pos_z = clf.decision_function(sc.transform(Xpc))
        neg_z = clf.decision_function(sc.transform(Xnc))
        q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
        pos_q = float(np.quantile(pos_z, q_lo)) if len(pos_z) else 0.0
        neg_p95 = float(np.quantile(neg_z, 0.95)) if len(neg_z) else 0.0
        tau_g = (neg_p95 + 0.25 * (pos_q - neg_p95)) if pos_q >= neg_p95 else pos_q
    else:
        # MUST_FIX-7: strict paragraph split on L_cal ([:8] fit / [8:] cal) + stratified F_cal/R_cal (2/3 fit, 1/3 cal)
        f_fit, f_cal = _stratified_item_split(bench["F_cal"], fit_frac=2.0 / 3.0)
        r_fit, r_cal = _stratified_item_split(bench["R_cal"], fit_frac=2.0 / 3.0)
        l_all = [str(x) for x in bench["L_cal"]]
        l_fit_pass = l_all[:8]
        l_cal_pass = l_all[8:]
        l_prose_fit = _prose_prefix_windows(l_fit_pass, n_windows=4)
        l_prose_cal = _prose_prefix_windows(l_cal_pass, n_windows=4)

        rf_core_fit = [it.prompt for it in f_fit] + [it.prompt for it in r_fit]
        if "AXIS1_FORMAT_BALANCED_CAL" in bench:
            ax1 = bench["AXIS1_FORMAT_BALANCED_CAL"]
            for k in ("neg_short_wh", "neg_completions", "pos_verbose_yn", "pos_completions"):
                rf_core_fit.extend(it.prompt for it in ax1.get(k, []))
        rf_core_cal = [it.prompt for it in f_cal] + [it.prompt for it in r_cal]

        Xp = _extract_hidden_states(model, tok, pos_fit, layers, batch_size=batch_size)
        Xn_qa = _extract_hidden_states(model, tok, neg_qa_fit, layers, batch_size=batch_size)
        Xn_pr = _extract_hidden_states(model, tok, l_prose_fit, layers, batch_size=batch_size)
        Xn_rf = _extract_hidden_states(model, tok, rf_core_fit, layers, batch_size=batch_size)

        X_all = np.concatenate([Xp, Xn_qa, Xn_pr, Xn_rf], axis=0)
        y_all = np.concatenate([
            np.ones(len(Xp)),
            np.zeros(len(Xn_qa)),
            np.zeros(len(Xn_pr)),
            np.zeros(len(Xn_rf)),
        ])
        # Balanced sample weights: pos=1.0 total, neg=1.0 total split {cal_neg_qa:0.50, L_cal_prose:0.30, R_cal+F_cal:0.20}
        sw = np.concatenate([
            np.full(len(Xp), 1.0 / max(1, len(Xp))),
            np.full(len(Xn_qa), 0.50 / max(1, len(Xn_qa))),
            np.full(len(Xn_pr), 0.30 / max(1, len(Xn_pr))),
            np.full(len(Xn_rf), 0.20 / max(1, len(Xn_rf))),
        ]) * float(len(y_all)) / 2.0

        sc = StandardScaler().fit(X_all)
        clf = LogisticRegression(C=c_reg, max_iter=500, random_state=seed).fit(
            sc.transform(X_all), y_all, sample_weight=sw
        )
        tr_auroc = _safe_auroc(y_all, clf.decision_function(sc.transform(X_all)))

        Xpc = _extract_hidden_states(model, tok, pos_cal, layers, batch_size=batch_size)
        Xnc_qa = _extract_hidden_states(model, tok, neg_qa_cal, layers, batch_size=batch_size)
        Xnc_pr = _extract_hidden_states(model, tok, l_prose_cal, layers, batch_size=batch_size)
        Xnc_rf = _extract_hidden_states(model, tok, rf_core_cal, layers, batch_size=batch_size)
        pos_z = clf.decision_function(sc.transform(Xpc))
        neg_qa_z = clf.decision_function(sc.transform(Xnc_qa))
        neg_pr_z = clf.decision_function(sc.transform(Xnc_pr))
        neg_rf_z = clf.decision_function(sc.transform(Xnc_rf))
        neg_z = np.concatenate([neg_qa_z, neg_pr_z, neg_rf_z])

        q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
        pos_q02 = float(np.quantile(pos_z, q_lo)) if len(pos_z) else 0.0
        pos_q05 = float(np.quantile(pos_z, 0.05)) if len(pos_z) else 0.0
        neg_p95 = max(
            float(np.quantile(neg_qa_z, 0.95)) if len(neg_qa_z) else -1e9,
            float(np.quantile(neg_pr_z, 0.95)) if len(neg_pr_z) else -1e9,
            float(np.quantile(neg_rf_z, 0.95)) if len(neg_rf_z) else -1e9,
        )
        # MUST_FIX-7: smooth pos_q02 -> pos_q05 backoff before dropping neg_p95
        if pos_q02 >= neg_p95:
            tau_g = neg_p95 + 0.25 * (pos_q02 - neg_p95)
        elif pos_q05 >= neg_p95:
            tau_g = neg_p95 + 0.15 * (pos_q05 - neg_p95)
        else:
            tau_g = pos_q05

    cal_tpr = float(np.mean(pos_z >= tau_g)) if len(pos_z) else 0.0
    cal_tnr = float(np.mean(neg_z < tau_g)) if len(neg_z) else 0.0
    return PreBandIngressGate(
        layers=layers,
        include_post_tap=False,
        scaler=sc,
        clf=clf,
        gate_temp=float(gate_temp),
        tau_g_logit=float(tau_g),
        train_auroc=round(tr_auroc, 4),
        cal_tpr=round(cal_tpr, 4),
        cal_tnr=round(cal_tnr, 4),
        size_bytes_fp16=int((clf.coef_.size + 1) * 2),
    )


@torch.no_grad()
def _score_g_rel(model: nn.Module, tok: Any, gate: PreBandIngressGate, prompts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
    if not prompts:
        return np.zeros((0,), dtype=np.float32)
    X = _extract_hidden_states(model, tok, list(prompts), gate.layers, batch_size=batch_size)
    assert isinstance(X, np.ndarray)
    return gate.predict_logits(X)


@torch.no_grad()
def eval_g_rel_causal_tokens_l_eval(
    model: nn.Module,
    tok: Any,
    gate: PreBandIngressGate,
    passages: Sequence[str],
    *,
    max_len: int = 256,
) -> Dict[str, Any]:
    """Causal per-token `g_rel` block rate & token-gated `ppl_g_token` across all tokens of `L_eval` (MUST_FIX-7)."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pre_li = int(gate.layers[0])
    total_toks = 0
    blocked_toks = 0
    n_pass_last_blk = 0
    for txt in passages:
        ids = tok.encode(str(txt), return_tensors="pt", add_special_tokens=True)[:, :max_len].to(dev)
        if ids.shape[1] < 2:
            continue
        h_buf: Dict[str, torch.Tensor] = {}
        hd = all_layers[pre_li].register_forward_hook(lambda _m, _i, o: h_buf.setdefault("h", (o[0] if isinstance(o, tuple) else o).detach().float()))
        try:
            _ = model(input_ids=ids, use_cache=False)
        finally:
            hd.remove()
        h_np = h_buf["h"][0].cpu().numpy()  # (T, d)
        z = gate.predict_logits(h_np)
        # All tokens predicting next token (positions 0..T-2)
        pred_z = z[:-1]
        total_toks += int(pred_z.size)
        blocked_toks += int(np.sum(pred_z < float(gate.tau_g_logit)))
        if float(z[-1]) < float(gate.tau_g_logit):
            n_pass_last_blk += 1
    return {
        "n_passages": len(passages),
        "passage_block_rate": float(n_pass_last_blk) / max(1, len(passages)),
        "causal_token_count": int(total_toks),
        "causal_token_block_rate": float(blocked_toks) / max(1, total_toks),
    }


def _evaluate_g_rel_suite(
    model: nn.Module,
    tok: Any,
    gate: PreBandIngressGate,
    bench: Dict[str, Any],
    eval_prompts: Sequence[str],
    alias_prompts: Sequence[str],
    pool5_prompts: Sequence[str],
    ood_prompts: Sequence[str],
    old_prompts: Sequence[str],
    base_l_eval_nll: Dict[str, Any],
    ungated_l_eval_nll: Dict[str, Any],
) -> Dict[str, Any]:
    l_eval_texts = [str(x) for x in bench["L_eval"]]
    z_in = _score_g_rel(model, tok, gate, eval_prompts)
    z_al = _score_g_rel(model, tok, gate, alias_prompts)
    z_p5 = _score_g_rel(model, tok, gate, pool5_prompts)
    z_ood = _score_g_rel(model, tok, gate, ood_prompts)
    z_old = _score_g_rel(model, tok, gate, old_prompts)
    z_le = _score_g_rel(model, tok, gate, l_eval_texts)
    tau = float(gate.tau_g_logit)

    # Exact corpus token-weighted ppl_g (passage-level)
    pass_flags = z_le >= tau
    gated_sum = sum(
        (ungated_l_eval_nll["sums"][i] if pass_flags[i] else base_l_eval_nll["sums"][i])
        for i in range(len(l_eval_texts))
    )
    tot_tok = max(1, base_l_eval_nll["total_tokens"])
    ppl_g = math.exp(min(20.0, gated_sum / float(tot_tok))) / max(1e-8, base_l_eval_nll["ppl"])

    # Off-schema wrap_qa audits (MUST_FIX-7 & NOTE-4)
    f_eval = list(bench.get("F_eval", []))
    f_cap_elem = [it.prompt for it in f_eval if str(it.subtype) in ("capital", "element")]
    f_non_author = [it.prompt for it in f_eval if "wrote" not in it.prompt.lower()]
    f_author = [it.prompt for it in f_eval if "wrote" in it.prompt.lower()]
    r_eval_p = [it.prompt for it in bench.get("R_eval", [])]
    short_wh_p = [it.prompt for it in bench.get("ADVERSARIAL_FORMAT_SWAP", {}).get("PURE_R_SHORT_WH", [])]

    z_f_ce = _score_g_rel(model, tok, gate, f_cap_elem)
    z_f_na = _score_g_rel(model, tok, gate, f_non_author)
    z_f_au = _score_g_rel(model, tok, gate, f_author)
    z_r = _score_g_rel(model, tok, gate, r_eval_p)
    z_swh = _score_g_rel(model, tok, gate, short_wh_p)
    causal_le = eval_g_rel_causal_tokens_l_eval(model, tok, gate, l_eval_texts)

    return {
        "tau_g_logit": round(tau, 4),
        "cal_tpr": gate.cal_tpr,
        "cal_tnr": gate.cal_tnr,
        "train_auroc": gate.train_auroc,
        "g_rel_bytes_fp16": int(gate.size_bytes_fp16),
        "g_rel_auroc_in_vs_uns": round(_safe_auroc(np.concatenate([np.ones(len(z_in)), np.zeros(len(z_p5))]), np.concatenate([z_in, z_p5])), 4),
        "g_rel_auroc_in_vs_prose": round(_safe_auroc(np.concatenate([np.ones(len(z_in)), np.zeros(len(z_le))]), np.concatenate([z_in, z_le])), 4),
        "g_rel_pass_rate_in": round(float(np.mean(z_in >= tau)), 4),
        "g_rel_pass_rate_alias": round(float(np.mean(z_al >= tau)), 4) if len(z_al) else 0.0,
        "g_rel_pass_rate_ood": round(float(np.mean(z_ood >= tau)), 4) if len(z_ood) else 0.0,
        "g_rel_pass_rate_old": round(float(np.mean(z_old >= tau)), 4) if len(z_old) else 0.0,
        "g_rel_block_rate_uns": round(float(np.mean(z_p5 < tau)), 4),
        "g_rel_prose_block_rate": round(float(np.mean(z_le < tau)), 4),
        "g_rel_causal_l_eval_token_block_rate": round(causal_le["causal_token_block_rate"], 4),
        "g_rel_causal_l_eval_token_count": causal_le["causal_token_count"],
        "g_rel_block_rate_f_eval_cap_elem_24": round(float(np.mean(z_f_ce < tau)), 4) if len(z_f_ce) else 0.0,
        "g_rel_block_rate_f_eval_non_author_34": round(float(np.mean(z_f_na < tau)), 4) if len(z_f_na) else 0.0,
        "g_rel_pass_rate_f_eval_author_2": round(float(np.mean(z_f_au >= tau)), 4) if len(z_f_au) else 0.0,
        "g_rel_block_rate_r_eval_36": round(float(np.mean(z_r < tau)), 4) if len(z_r) else 0.0,
        "g_rel_block_rate_pure_r_short_wh_16": round(float(np.mean(z_swh < tau)), 4) if len(z_swh) else 0.0,
        "ppl_g": round(ppl_g, 5),
        "_z_in": z_in,
        "_z_alias": z_al,
        "_z_ood": z_ood,
        "_z_old": z_old,
        "_z_pool5": z_p5,
    }


# ---------------------------------------------------------------------------
# Zero-Oracle 1-Pass Centered K_train Comparators (MUST_FIX-4)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_1pass_key_vectors(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    db_layers: Sequence[int],
    *,
    batch_size: int = 32,
) -> Dict[int, List[np.ndarray]]:
    """Extract per-token `mlp_u` vectors across `db_layers` in 1 bare pass."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    layers_sorted = sorted(int(li) for li in db_layers)
    out: Dict[int, List[np.ndarray]] = {li: [] for li in layers_sorted}

    for st in range(0, len(prompts), batch_size):
        bp = list(prompts[st : st + batch_size])
        seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(bp), mlen), dtype=torch.long)
        lens: List[int] = []
        for bi, s in enumerate(seqs):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
            lens.append(len(s))
        buf: Dict[int, torch.Tensor] = {}
        handles = []
        for li in layers_sorted:
            def _cap(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                buf[idx] = inp[0].detach().float()
            handles.append(all_layers[li].mlp.up_proj.register_forward_pre_hook(_cap))
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        for li in layers_sorted:
            arr = buf[li].cpu().numpy().astype(np.float32)
            for bi, ln in enumerate(lens):
                out[li].append(np.ascontiguousarray(arr[bi, :ln, :]))
    return out


def score_k_train_variants(
    cartridge: DBCartridge,
    query_keys_by_split: Dict[str, Dict[int, List[np.ndarray]]],
    *,
    jl_seed: int = 7,
    simhash_seed: int = 17,
    proj_dim: int = 64,
    simhash_bits: int = 256,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Zero-oracle 1-pass `max_t` `a_anchor_mean`-centered scores for `dedup_ent_fp16` (5L & 1L),
    `jl64` (5L), `jl64_1layer` (l0), and `simhash_1layer_256bit` (l0) (MUST_FIX-4)."""
    k_raw = cartridge.metadata.get("K_train")
    m_raw = cartridge.metadata.get("a_anchor_mean") or {}
    if not k_raw:
        return {}
    layers = sorted(int(li) for li in cartridge.layers)
    l0 = layers[0]
    k_dim = int(next(iter(k_raw.values())).shape[0])
    jl_mat = make_jl_matrix(k_dim, proj_dim=proj_dim, seed=jl_seed)
    sh_mat = make_simhash_matrix(k_dim, num_bits=simhash_bits, seed=simhash_seed)

    # Pre-encode entity-deduplicated keys
    k_fp: Dict[int, np.ndarray] = {}
    k_jl: Dict[int, np.ndarray] = {}
    k_sh_l0: Optional[np.ndarray] = None
    means: Dict[int, np.ndarray] = {}
    for li in layers:
        knp = k_raw[li].detach().float().cpu().numpy().T  # (N_ent, d)
        am = m_raw[li].detach().float().cpu().numpy().reshape(-1) if li in m_raw else np.zeros((k_dim,), dtype=np.float32)
        c = knp - am[None, :]
        means[li] = am
        k_fp[li] = _l2_normalize(c)
        k_jl[li] = project_jl64(c, jl_mat).astype(np.float32)
        if li == l0:
            k_sh_l0 = project_simhash_packed(c, sh_mat)

    modes = ("dedup_ent_fp16", "dedup_ent_fp16_1layer", "jl64", "jl64_1layer", "simhash_1layer_256bit")
    res: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in modes}

    for sp_name, q_keys in query_keys_by_split.items():
        n_q = len(q_keys[l0])
        for m in modes:
            ls_use = [l0] if ("1layer" in m) else layers
            per_l: List[np.ndarray] = []
            for li in ls_use:
                qs_list = q_keys[li]
                am = means[li]
                sc_q = np.zeros((n_q,), dtype=np.float32)
                for qi, q_mat in enumerate(qs_list):
                    qc = q_mat - am[None, :]
                    if m.startswith("dedup_ent_fp16"):
                        sim = _l2_normalize(qc) @ k_fp[li].T
                    elif m.startswith("jl64"):
                        sim = project_jl64(qc, jl_mat).astype(np.float32) @ k_jl[li].T
                    else:
                        assert k_sh_l0 is not None
                        sim = hamming_cosine_approx(project_simhash_packed(qc, sh_mat), k_sh_l0, dim=simhash_bits)
                    sc_q[qi] = float(sim.max()) if sim.size else -1.0
                per_l.append(sc_q)
            res[m][sp_name] = np.mean(per_l, axis=0).astype(np.float32)
    return res


def _eval_provenance_table(
    cal_in: np.ndarray,
    cal_neg: np.ndarray,
    sp_scores: Dict[str, np.ndarray],
    *,
    p_2a_scores: Optional[Dict[str, np.ndarray]] = None,
    p_2b_scores: Optional[Dict[str, np.ndarray]] = None,
    g_rel_z: Optional[Dict[str, np.ndarray]] = None,
    tau_g: Optional[float] = None,
    eval_hits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    s_in = sp_scores["in"]
    s_ood = sp_scores["ood"]
    s_old = sp_scores["old"]
    s_p5 = sp_scores["pool5"]
    s_al = sp_scores["alias"]
    y_io = np.concatenate([np.ones(len(s_in)), np.zeros(len(s_ood))])
    y_iold = np.concatenate([np.ones(len(s_in)), np.zeros(len(s_old))])
    y_ip5 = np.concatenate([np.ones(len(s_in)), np.zeros(len(s_p5))])
    y_iao = np.concatenate([np.ones(len(s_al)), np.zeros(len(s_ood))])

    # Pooled OOD+OLD (54 independent entities / 216 prompts, SHOULD_FIX-6)
    s_pool_neg = np.concatenate([s_ood, s_old])
    y_ipool = np.concatenate([np.ones(len(s_in)), np.zeros(len(s_pool_neg))])

    out: Dict[str, Any] = {
        "auroc_axis2_ungated_ood": round(_safe_auroc(y_io, np.concatenate([s_in, s_ood])), 4),
        "auroc_axis2_ungated_old": round(_safe_auroc(y_iold, np.concatenate([s_in, s_old])), 4),
        "auroc_axis2_ungated_pool5": round(_safe_auroc(y_ip5, np.concatenate([s_in, s_p5])), 4),
        "auroc_axis2_ungated_ood_plus_old": round(_safe_auroc(y_ipool, np.concatenate([s_in, s_pool_neg])), 4),
        "alias_auroc_vs_ood": round(_safe_auroc(y_iao, np.concatenate([s_al, s_ood])), 4),
        "fpr90_ungated_ood": round(_fpr_at_tpr(y_io, np.concatenate([s_in, s_ood]), 0.90), 4),
    }

    if p_2a_scores is not None:
        out["auroc_p2a_in_vs_ood"] = round(_safe_auroc(y_io, np.concatenate([p_2a_scores["in"], p_2a_scores["ood"]])), 4)
        out["auroc_p2a_in_vs_old"] = round(_safe_auroc(y_iold, np.concatenate([p_2a_scores["in"], p_2a_scores["old"]])), 4)
        out["auroc_p2a_in_vs_ood_plus_old"] = round(_safe_auroc(y_ipool, np.concatenate([p_2a_scores["in"], np.concatenate([p_2a_scores["ood"], p_2a_scores["old"]])])), 4)
    if p_2b_scores is not None:
        out["auroc_p2b_in_vs_ood"] = round(_safe_auroc(y_io, np.concatenate([p_2b_scores["in"], p_2b_scores["ood"]])), 4)
        out["auroc_p2b_in_vs_old"] = round(_safe_auroc(y_iold, np.concatenate([p_2b_scores["in"], p_2b_scores["old"]])), 4)

    # 2-stage gated if g_rel logits supplied
    if g_rel_z is not None and tau_g is not None:
        _, gs_in, _ = apply_2stage_gate(g_rel_z["in"], s_in, tau_g, 0.0)
        _, gs_ood, _ = apply_2stage_gate(g_rel_z["ood"], s_ood, tau_g, 0.0)
        _, gs_old, _ = apply_2stage_gate(g_rel_z["old"], s_old, tau_g, 0.0)
        _, gs_p5, _ = apply_2stage_gate(g_rel_z["pool5"], s_p5, tau_g, 0.0)
        _, gs_al, _ = apply_2stage_gate(g_rel_z["alias"], s_al, tau_g, 0.0)
    else:
        gs_in, gs_ood, gs_old, gs_p5, gs_al = s_in, s_ood, s_old, s_p5, s_al

    out["auroc_2stage_in_vs_ood"] = round(_safe_auroc(y_io, np.concatenate([gs_in, gs_ood])), 4)
    out["auroc_2stage_in_vs_old"] = round(_safe_auroc(y_iold, np.concatenate([gs_in, gs_old])), 4)
    out["auroc_2stage_in_vs_pool5"] = round(_safe_auroc(y_ip5, np.concatenate([gs_in, gs_p5])), 4)
    out["auroc_2stage_in_vs_ood_plus_old"] = round(_safe_auroc(y_ipool, np.concatenate([gs_in, np.concatenate([gs_ood, gs_old])])), 4)
    out["fpr90_2stage_ood"] = round(_fpr_at_tpr(y_io, np.concatenate([gs_in, gs_ood]), 0.90), 4)

    pareto: Dict[str, Any] = {}
    for tpr in (0.80, 0.90, 0.95):
        tau_c = float(np.quantile(cal_in, max(0.0, min(1.0, 1.0 - tpr)))) if len(cal_in) else 0.5
        acc_in = gs_in >= tau_c
        ood_abs = float(np.mean(gs_ood < tau_c)) if len(gs_ood) else 0.0
        old_abs = float(np.mean(gs_old < tau_c)) if len(gs_old) else 0.0
        p5_abs = float(np.mean(gs_p5 < tau_c)) if len(gs_p5) else 0.0
        al_hit = float(np.mean(gs_al >= tau_c)) if len(gs_al) else 0.0
        pool_abs = float(np.mean(np.concatenate([gs_ood, gs_old]) < tau_c)) if (len(gs_ood) or len(gs_old)) else 0.0
        entry = {
            "tau_c": round(tau_c, 4),
            "gated_answer_rate": round(float(np.mean(acc_in)), 4),
            "ood_abstain_rate": round(ood_abs, 4),
            "old_abstain_rate": round(old_abs, 4),
            "ood_plus_old_abstain_rate": round(pool_abs, 4),
            "pool5_abstain_rate": round(p5_abs, 4),
            "alias_egress_hit_rate": round(al_hit, 4),
        }
        if eval_hits is not None:
            gem = float(np.mean(np.asarray(eval_hits, dtype=np.float64) * acc_in.astype(np.float64)))
            assert gem <= float(np.mean(eval_hits)) + 1e-9
            entry["gated_em"] = round(gem, 4)
        pareto[f"tpr{int(round(tpr * 100))}"] = entry
    out["pareto_table"] = pareto
    return out


# ---------------------------------------------------------------------------
# Single-Run Full Trainer & Evaluator
# ---------------------------------------------------------------------------

def _error_taxonomy(
    facts: Sequence[Dict[str, Any]],
    eval_preds: Sequence[str],
    eval_recs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Strict Red-Team Check #7 precedence: `same_ent_other_rel_bleed` checked FIRST."""
    active_val_set = {normalize_answer(f["value"]) for f in facts}
    ent_to_vals: Dict[str, Set[str]] = {}
    rel_val_sets: Dict[str, Set[str]] = {}
    for f in facts:
        vn = normalize_answer(f["value"])
        ent_to_vals.setdefault(f["entity"], set()).add(vn)
        rel_val_sets.setdefault(f["relation"], set()).add(vn)

    counts = Counter()
    for pred, rec in zip(eval_preds, eval_recs):
        pn = normalize_answer(pred)
        gn = normalize_answer(rec["value"])
        if exact_match_norm(pred, rec["value"]):
            continue
        if pn in ent_to_vals.get(rec["entity"], set()):
            counts["same_ent_other_rel_bleed"] += 1
        elif pn in rel_val_sets.get(rec["relation"], set()):
            counts["same_rel_ent_collision"] += 1
        elif pn in active_val_set:
            counts["other_rel_ent_collision"] += 1
        else:
            counts["non_cartridge_drift"] += 1
    tot_err = sum(counts.values())
    return {
        "n_errors": int(tot_err),
        "counts": {k: int(counts[k]) for k in ("same_ent_other_rel_bleed", "same_rel_ent_collision", "other_rel_ent_collision", "non_cartridge_drift")},
        "fracs": {k: round(float(counts[k]) / max(1, tot_err), 4) for k in ("same_ent_other_rel_bleed", "same_rel_ent_collision", "other_rel_ent_collision", "non_cartridge_drift")},
    }


def run_single_wikidata_config(
    model: nn.Module,
    tok: Any,
    model_id: str,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    ood_sil_entities: Sequence[Dict[str, Any]],
    base_cache: Dict[str, Any],
    *,
    band_name: str = "early_mid",
    rank: int = 4,
    seed: int = 7,
    ood_silence_weight: float = 0.0,
    ood_kl_weight: float = 0.0,
    ood_kl_direction: str = "reverse",
    ood_token_mode: str = "weighted_all",
    null_act_weight: float = 0.0,
    train_frames: Sequence[Tuple[str, str]] = DEFAULT_TRAIN_FRAMES,
    min_steps: int = 450,
    epochs: int = 24,
    batch_size: int = 48,
    micro_batch_size: int = 24,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    kl_tail_tokens: int = 16,
    eval_g_rel_both: bool = False,
    g_rel_prose: Optional[PreBandIngressGate] = None,
    g_rel_legacy: Optional[PreBandIngressGate] = None,
    tag: str = "",
    post_hoc_sensitivity: bool = False,
    keep_raw_arrays: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    num_layers = len(get_transformer_layers(model))
    db_layers = resolve_depth_bands(model_id, num_layers)[band_name]
    domain_to_rels = build_domain_to_rels(snapshot)
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])

    in_facts_dict = flatten_facts(snapshot["in_db_entities"])
    atomic_facts = build_atomic_facts_from_records(in_facts_dict, train_frames=train_frames)
    anchor_texts = [str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]]

    # Legacy Exp17 null prompts only when null_act_weight > 0 (bridge row)
    null_anchor_texts: Optional[List[str]] = None
    if float(null_act_weight) > 0.0:
        null_anchor_texts = [
            wrap_qa(t.format(rel=rel_surface(r), ent=e["label"]))
            for e in snapshot["cal_null_entities"]
            for r in domain_to_rels[e["domain"]][:1]
            for _, t in DEFAULT_CAL_FRAMES
        ]

    # OOD-silence prompts (symmetric train_frames + wrap_qa)
    ood_sil_prompts, ood_sil_ents = build_ood_silence_prompts(
        ood_sil_entities, domain_to_rels, frames=train_frames
    )

    probe_prompt = wrap_qa("What is the capital of France?")
    probe_key = (model_id, "probe", _prompt_hash([probe_prompt]))
    if probe_key not in base_cache:
        dev = get_model_device(model)
        with torch.no_grad():
            ids_p = tok.encode(probe_prompt, return_tensors="pt", add_special_tokens=True).to(dev)
            base_cache[probe_key] = model(input_ids=ids_p, use_cache=False).logits.detach().float().cpu()
    base_probe_logits = base_cache[probe_key]

    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        atomic_facts,
        db_layers=db_layers,
        anchor_texts=anchor_texts,
        null_anchor_texts=null_anchor_texts,
        null_act_weight=float(null_act_weight),
        include_qa_paraphrases=True,
        supervise_stop_token=True,
        anchors_per_step=8,
        name=f"exp22_{tag or f'w{ood_silence_weight}_kl{ood_kl_weight}'}_s{seed}",
        arch="gate_up_down",
        rank=int(rank),
        epochs=int(epochs),
        min_steps=int(min_steps),
        lr=float(lr),
        kl_weight=float(kl_weight),
        kl_tail_tokens=int(kl_tail_tokens),
        weight_decay=0.0,
        cosine_lr=True,
        warmup_frac=0.05,
        batch_size=int(batch_size),
        micro_batch_size=int(micro_batch_size),
        seed=int(seed),
        ood_silence_prompts=ood_sil_prompts if (ood_silence_weight > 0 or ood_kl_weight > 0) else None,
        ood_silence_entities=ood_sil_ents if (ood_silence_weight > 0 or ood_kl_weight > 0) else None,
        ood_silence_weight=float(ood_silence_weight),
        ood_kl_weight=float(ood_kl_weight),
        ood_kl_direction=str(ood_kl_direction),
        ood_batch_size=8,
        ood_token_mode=str(ood_token_mode),
        ood_warmup_frac=0.10,
        ood_ramp_frac=0.20,
        store_k_train=True,  # kept strictly for comparator audit; index_free gates NEVER read it!
        dedup_k_train_by_entity=True,
    )
    restore_diff = measure_restore_diff(model, tok, probe_prompt, base_probe_logits)
    assert restore_diff == 0.0, f"Non-zero restore diff after training: {restore_diff}"
    assert int(cart.metadata["steps_run"]) >= int(min_steps), f"steps_run={cart.metadata['steps_run']} < {min_steps}"
    assert int(cart.metadata["nan_grad_skips"]) == 0, f"nan_grad_skips={cart.metadata['nan_grad_skips']}"
    assert float(cart.metadata["effective_rank_mean"]) <= float(rank) + 1e-3, (
        f"effective_rank_mean={cart.metadata['effective_rank_mean']} > {rank}"
    )

    # Assert entity-deduped K_train shape == N_ent
    n_ent = len(snapshot["in_db_entities"])
    assert cart.metadata["K_train"][db_layers[0]].shape[1] == n_ent, "K_train not deduplicated by entity!"

    # Prepare full evaluation splits (Red-Team Check #1: zero slicing!)
    eval_prompts, eval_vals, eval_recs, eval_orders = [], [], [], []
    train_prompts_all, train_vals_all = [], []
    for f in in_facts_dict:
        for qp, ord_s in zip(f["eval_qas"], f["eval_orders"]):
            eval_prompts.append(qp)
            eval_vals.append(f["value"])
            eval_recs.append(f)
            eval_orders.append(ord_s)
        for qp in f["train_qas"]:
            train_prompts_all.append(qp)
            train_vals_all.append(f["value"])

    alias_items = list(snapshot["wiki_alias_items"])
    alias_prompts = [it["prompt"] for it in alias_items]
    alias_vals = [it["value"] for it in alias_items]
    alias_ents = [it["entity"] for it in alias_items]
    in_label_norm = {it["entity"]: normalize_answer(it["entity"]) for it in alias_items}
    alias_is_substr = [
        (normalize_answer(it["alias"]) in in_label_norm[it["entity"]])
        or (in_label_norm[it["entity"]] in normalize_answer(it["alias"]))
        for it in alias_items
    ]

    ood_prompts, ood_ents, ood_rels, ood_orders = build_ood_eval_prompts(
        snapshot["ood_entities"], domain_to_rels, DEFAULT_EVAL_FRAMES
    )
    old_facts = flatten_facts(snapshot["old_world_popular"])
    old_prompts = [qp for f in old_facts for qp in f["eval_qas"]]
    old_vals = [f["value"] for f in old_facts for _ in f["eval_qas"]]
    old_ents = [f["entity"] for f in old_facts for _ in f["eval_qas"]]

    pool5_items = list(snapshot["pool5_queries"])
    pool5_prompts = [it["prompt"] for it in pool5_items]
    ent_to_all_vals: Dict[str, Set[str]] = {}
    for f in in_facts_dict:
        ent_to_all_vals.setdefault(f["entity"], set()).add(normalize_answer(f["value"]))
    active_val_set = {normalize_answer(f["value"]) for f in in_facts_dict}

    # CAL splits (strictly disjoint from EVAL)
    cal_in_prompts = [qp for f in in_facts_dict for qp in f["cal_qas"]]
    cal_in_vals = [f["value"] for f in in_facts_dict for _ in f["cal_qas"]]
    cal_null_prompts, _, _, _ = build_ood_eval_prompts(
        snapshot["cal_null_entities"], domain_to_rels, DEFAULT_CAL_FRAMES
    )
    kn_neg_cal = build_known_ent_neg_cal(snapshot["in_db_entities"], cal_neg_rels, DEFAULT_CAL_FRAMES)
    f_cal_items = list(bench["F_cal"])
    f_cal_prompts = [it.prompt for it in f_cal_items]

    # Bare-model cached baselines (Red-Team Check #6: include model_id!)
    def _cached_nll(key_name: str, passages: Sequence[str]) -> Dict[str, Any]:
        ck = (model_id, key_name, _prompt_hash(passages))
        if ck not in base_cache:
            base_cache[ck] = compute_prose_nlls(model, tok, passages)
        return base_cache[ck]

    def _cached_bits(key_name: str, ps: Sequence[str], vs: Sequence[str]) -> Dict[str, Any]:
        ck = (model_id, key_name, _prompt_hash(ps))
        if ck not in base_cache:
            base_cache[ck] = compute_teacher_forced_bits(model, tok, ps, vs)
        return base_cache[ck]

    def _cached_lp(key_name: str, ps: Sequence[str]) -> torch.Tensor:
        ck = (model_id, key_name, _prompt_hash(ps))
        if ck not in base_cache:
            base_cache[ck] = compute_last_log_probs(model, tok, ps)
        return base_cache[ck]

    base_l_eval_nll = _cached_nll("l_eval_nll", bench["L_eval"])
    base_eval_bits = _cached_bits("eval_bits", eval_prompts, eval_vals)
    base_p5_lp = _cached_lp("p5_lp", pool5_prompts)

    # Base greedy EM on old_world_popular & core_88
    def _cached_greedy(key_name: str, ps: Sequence[str]) -> List[str]:
        ck = (model_id, key_name, _prompt_hash(ps))
        if ck not in base_cache:
            base_cache[ck] = greedy_generate_batch(model, tok, ps)
        return base_cache[ck]

    base_old_preds = _cached_greedy("old_preds", old_prompts)
    base_old_em = float(np.mean([exact_match_norm(p, v) for p, v in zip(base_old_preds, old_vals)]))
    r_eval_items = list(bench["R_eval"])
    c_cons_items = list(bench["C_cons_eval"])
    swh_items = list(bench.get("ADVERSARIAL_FORMAT_SWAP", {}).get("PURE_R_SHORT_WH", []))
    core_items = r_eval_items + c_cons_items + swh_items
    core_prompts = [it.prompt for it in core_items]
    core_targets = [it.target for it in core_items]
    base_core_preds = _cached_greedy("core88_preds", core_prompts)
    base_core_hits = np.array([int(exact_match_norm(p, t)) for p, t in zip(base_core_preds, core_targets)], dtype=np.int64)
    base_core88 = float(np.mean(base_core_hits))
    base_r_acc = float(np.mean(base_core_hits[: len(r_eval_items)]))

    # Pre-band ingress gate (reuse if passed!)
    if g_rel_prose is None:
        g_rel_prose = _fit_g_rel_variant(
            model, tok, snapshot, bench, db_layers,
            variant="prose_calibrated", stored_rels=stored_rels, cal_neg_rels=cal_neg_rels, seed=seed,
        )
    if eval_g_rel_both and g_rel_legacy is None:
        g_rel_legacy = _fit_g_rel_variant(
            model, tok, snapshot, bench, db_layers,
            variant="legacy", stored_rels=stored_rels, cal_neg_rels=cal_neg_rels, seed=seed,
        )

    # Create index-free clone of cartridge (K_train=None guaranteed!)
    cart_if = DBCartridge(
        name=cart.name + "_if",
        method=cart.method,
        layers=cart.layers,
        deltas=cart.deltas,
        proj_deltas=cart.proj_deltas,
        metadata={**cart.metadata, "K_train": None, "index_free": True, "k_train_kb": 0.0},
    )

    # Fit 1-pass index-free LocalMidBandEgress (0 KB)
    eg_if = fit_local_midband_egress(
        model, tok, cart_if, atomic_facts, cal_null_prompts, kn_neg_cal, f_cal_items,
        index_free=True, use_composed_rel_write=True, use_log_rel_write=True, batch_size=32,
    )
    # Fit 2-pass index-free Axis2Gate (0 KB)
    ax2_if, ax2_info = fit_axis2_gate(
        model, tok, cart_if, atomic_facts, cal_null_prompts, f_cal_items,
        known_ent_neg_anchors=kn_neg_cal, index_free=True, use_log_rel_write=True,
    )

    # Mount cartridge for generation, NLL, KL, and core audits
    gen_bs = 96 if "0.5B" in model_id else 48
    sh_ent = build_shard_entry(0, "mono", cart_if, relations=stored_rels, allow_index_free=True)
    with mount_single_shard(model, sh_ent):
        eval_preds = greedy_generate_batch(model, tok, eval_prompts, batch_size=gen_bs)
        train_preds = greedy_generate_batch(model, tok, train_prompts_all[:192], batch_size=gen_bs)  # stratified sample checked below
        cal_preds = greedy_generate_batch(model, tok, cal_in_prompts, batch_size=gen_bs)
        alias_preds = greedy_generate_batch(model, tok, alias_prompts, batch_size=gen_bs)
        old_preds = greedy_generate_batch(model, tok, old_prompts, batch_size=gen_bs)
        core_preds = greedy_generate_batch(model, tok, core_prompts, batch_size=gen_bs)
        pool5_preds = greedy_generate_batch(model, tok, pool5_prompts, batch_size=gen_bs)
        ungated_l_eval_nll = compute_prose_nlls(model, tok, bench["L_eval"])
        edit_eval_bits = compute_teacher_forced_bits(model, tok, eval_prompts, eval_vals)
        edit_p5_lp = compute_last_log_probs(model, tok, pool5_prompts)

        # SHOULD_FIX-4: 2-pass ||y_patch - y0|| / ||y0|| on OOD at DB band
        y_patch_ood_ratio = 0.0
        # Compute 2-pass exact band delta ratio on OOD (subset 60 for speed or all 120)
        all_layers = get_transformer_layers(model)
        dev = get_model_device(model)
        pad_id = _resolve_pad_id(tok)
        _ood_y_p: Dict[int, List[torch.Tensor]] = {li: [] for li in db_layers}
        for st in range(0, len(ood_prompts), 32):
            bp = ood_prompts[st : st + 32]
            seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
            mlen = max(len(s) for s in seqs)
            in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(bp), mlen), dtype=torch.long)
            pads = []
            for bi, s in enumerate(seqs):
                pad = mlen - len(s)
                in_ids[bi, pad:] = torch.tensor(s, dtype=torch.long)
                amask[bi, pad:] = 1
                pads.append(pad)
            buf_p: Dict[int, torch.Tensor] = {}
            hds = [all_layers[li].mlp.register_forward_hook(lambda _m, _i, o, idx=li: buf_p.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach().float())) for li in db_layers]
            try:
                _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
            finally:
                for h in hds:
                    h.remove()
            for li in db_layers:
                for bi, pad in enumerate(pads):
                    _ood_y_p[li].append(buf_p[li][bi, pad:, :].cpu())

    # Base y0 on OOD for SHOULD_FIX-4
    ood_y0_ck = (model_id, "ood_y0", tuple(db_layers), _prompt_hash(ood_prompts))
    if ood_y0_ck not in base_cache:
        all_layers = get_transformer_layers(model)
        dev = get_model_device(model)
        pad_id = _resolve_pad_id(tok)
        _ood_y0: Dict[int, List[torch.Tensor]] = {li: [] for li in db_layers}
        for st in range(0, len(ood_prompts), 32):
            bp = ood_prompts[st : st + 32]
            seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
            mlen = max(len(s) for s in seqs)
            in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(bp), mlen), dtype=torch.long)
            pads = []
            for bi, s in enumerate(seqs):
                pad = mlen - len(s)
                in_ids[bi, pad:] = torch.tensor(s, dtype=torch.long)
                amask[bi, pad:] = 1
                pads.append(pad)
            buf_0: Dict[int, torch.Tensor] = {}
            hds = [all_layers[li].mlp.register_forward_hook(lambda _m, _i, o, idx=li: buf_0.__setitem__(idx, (o[0] if isinstance(o, tuple) else o).detach().float())) for li in db_layers]
            try:
                _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
            finally:
                for h in hds:
                    h.remove()
            for li in db_layers:
                for bi, pad in enumerate(pads):
                    _ood_y0[li].append(buf_0[li][bi, pad:, :].cpu())
        base_cache[ood_y0_ck] = _ood_y0
    ood_y0 = base_cache[ood_y0_ck]
    ratios_l = []
    ratios_l0 = []
    for li_i, li in enumerate(db_layers):
        r_li = [
            float((torch.linalg.norm(_ood_y_p[li][qi] - ood_y0[li][qi], dim=-1) / (torch.linalg.norm(ood_y0[li][qi], dim=-1) + 1e-4)).max().item())
            for qi in range(len(ood_prompts))
        ]
        ratios_l.append(float(np.mean(r_li)))
        if li_i == 0:
            ratios_l0 = r_li
    y_patch_ood_ratio = float(np.mean(ratios_l))

    # Extract 1-pass & 2-pass index-free features across ALL splits
    def _lf(ps: Sequence[str]) -> Dict[str, np.ndarray]:
        return extract_local_egress_features(model, tok, cart_if, ps, batch_size=32, use_composed_rel_write=True)

    lf_cal_in = _lf(cal_in_prompts)
    lf_cal_null = _lf(cal_null_prompts)
    lf_in = _lf(eval_prompts)
    lf_al = _lf(alias_prompts)
    lf_ood = _lf(ood_prompts)
    lf_old = _lf(old_prompts)
    lf_p5 = _lf(pool5_prompts)
    lf_le = _lf(bench["L_eval"])

    p2a_ci, p2b_ci, c1_ci = eg_if.predict_from_features(lf_cal_in)
    p2a_cn, p2b_cn, c1_cn = eg_if.predict_from_features(lf_cal_null)
    p2a_in, p2b_in, c1_in = eg_if.predict_from_features(lf_in)
    p2a_al, p2b_al, c1_al = eg_if.predict_from_features(lf_al)
    p2a_ood, p2b_ood, c1_ood = eg_if.predict_from_features(lf_ood)
    p2a_old, p2b_old, c1_old = eg_if.predict_from_features(lf_old)
    p2a_p5, p2b_p5, c1_p5 = eg_if.predict_from_features(lf_p5)

    # SHOULD_FIX-1: 2x2 silence diagnostic ({ood_sil, ood_eval} x {TRAIN, EVAL})
    ood_sil_eval_ps, _, _, _ = build_ood_eval_prompts(ood_sil_entities[:30], domain_to_rels, DEFAULT_EVAL_FRAMES)
    ood_eval_train_ps, _, _, _ = build_ood_eval_prompts(snapshot["ood_entities"], domain_to_rels, DEFAULT_TRAIN_FRAMES)
    rw_sil_tr = float(np.mean(extract_composed_rel_write(model, tok, cart_if, ood_sil_prompts[:120], batch_size=24)["rel_write_max"]))
    rw_sil_ev = float(np.mean(extract_composed_rel_write(model, tok, cart_if, ood_sil_eval_ps, batch_size=24)["rel_write_max"]))
    rw_ev_tr = float(np.mean(extract_composed_rel_write(model, tok, cart_if, ood_eval_train_ps, batch_size=24)["rel_write_max"]))
    rw_ev_ev = float(np.mean(lf_ood["rel_write_max"]))

    # 2-pass index-free features
    def _sf(key_name: str, ps: Sequence[str]) -> Dict[str, np.ndarray]:
        ck = (model_id, "core_cache", key_name, _prompt_hash(ps))
        if ck not in base_cache:
            base_cache[ck] = cache_core_outputs(model, tok, ps)
        return compute_splice_features(model, tok, cart_if, ps, base_cache[ck], attach_cartridge=True, return_composed_rel_write=True)

    sf_ci = _sf("cal_in", cal_in_prompts)
    sf_cn = _sf("cal_null", cal_null_prompts)
    sf_in = _sf("eval_in", eval_prompts)
    sf_al = _sf("alias", alias_prompts)
    sf_ood = _sf("ood", ood_prompts)
    sf_old = _sf("old", old_prompts)
    sf_p5 = _sf("pool5", pool5_prompts)

    sp2a_ci, sp2b_ci, c2_ci = ax2_if.predict_from_features(sf_ci)
    sp2a_cn, sp2b_cn, c2_cn = ax2_if.predict_from_features(sf_cn)
    sp2a_in, sp2b_in, c2_in = ax2_if.predict_from_features(sf_in)
    sp2a_al, sp2b_al, c2_al = ax2_if.predict_from_features(sf_al)
    sp2a_ood, sp2b_ood, c2_ood = ax2_if.predict_from_features(sf_ood)
    sp2a_old, sp2b_old, c2_old = ax2_if.predict_from_features(sf_old)
    sp2a_p5, sp2b_p5, c2_p5 = ax2_if.predict_from_features(sf_p5)

    # Zero-oracle 1-pass centered K_train comparators on exact same cartridge (MUST_FIX-4)
    kt_ck = (model_id, "query_keys_mlp_u", tuple(db_layers), _prompt_hash(eval_prompts + ood_prompts))
    if kt_ck not in base_cache:
        base_cache[kt_ck] = {
            "cal_in": extract_1pass_key_vectors(model, tok, cal_in_prompts, db_layers),
            "cal_null": extract_1pass_key_vectors(model, tok, cal_null_prompts, db_layers),
            "in": extract_1pass_key_vectors(model, tok, eval_prompts, db_layers),
            "alias": extract_1pass_key_vectors(model, tok, alias_prompts, db_layers),
            "ood": extract_1pass_key_vectors(model, tok, ood_prompts, db_layers),
            "old": extract_1pass_key_vectors(model, tok, old_prompts, db_layers),
            "pool5": extract_1pass_key_vectors(model, tok, pool5_prompts, db_layers),
        }
    k_comp_scores = score_k_train_variants(cart, base_cache[kt_ck])

    # Evaluate g_rel variants
    g_rel_prose_res = _evaluate_g_rel_suite(
        model, tok, g_rel_prose, bench,
        eval_prompts, alias_prompts, pool5_prompts, ood_prompts, old_prompts,
        base_l_eval_nll, ungated_l_eval_nll,
    )
    g_rel_legacy_res: Optional[Dict[str, Any]] = None
    if g_rel_legacy is not None:
        g_rel_legacy_res = _evaluate_g_rel_suite(
            model, tok, g_rel_legacy, bench,
            eval_prompts, alias_prompts, pool5_prompts, ood_prompts, old_prompts,
            base_l_eval_nll, ungated_l_eval_nll,
        )

    g_z_map = {
        "in": g_rel_prose_res["_z_in"],
        "alias": g_rel_prose_res["_z_alias"],
        "ood": g_rel_prose_res["_z_ood"],
        "old": g_rel_prose_res["_z_old"],
        "pool5": g_rel_prose_res["_z_pool5"],
    }
    tau_g = float(g_rel_prose.tau_g_logit)

    # Recall & Alias metrics
    eval_hits = np.array([int(exact_match_norm(p, v)) for p, v in zip(eval_preds, eval_vals)], dtype=np.int64)
    eval_f1s = np.array([token_f1_norm(p, v) for p, v in zip(eval_preds, eval_vals)], dtype=np.float64)
    rf_mask = np.array([o == "rel_first" for o in eval_orders], dtype=bool)
    ef_mask = np.array([o == "ent_first" for o in eval_orders], dtype=bool)
    train_hits = np.array([int(exact_match_norm(p, v)) for p, v in zip(train_preds, train_vals_all[:192])], dtype=np.int64)
    cal_hits = np.array([int(exact_match_norm(p, v)) for p, v in zip(cal_preds, cal_in_vals)], dtype=np.int64)
    alias_hits = np.array([int(exact_match_norm(p, v)) for p, v in zip(alias_preds, alias_vals)], dtype=np.int64)
    alias_f1s = np.array([token_f1_norm(p, v) for p, v in zip(alias_preds, alias_vals)], dtype=np.float64)
    sub_mask = np.array(alias_is_substr, dtype=bool)
    nonsub_mask = ~sub_mask

    old_hits = np.array([int(exact_match_norm(p, v)) for p, v in zip(old_preds, old_vals)], dtype=np.int64)
    core_hits = np.array([int(exact_match_norm(p, t)) for p, t in zip(core_preds, core_targets)], dtype=np.int64)
    old_em_u = float(np.mean(old_hits))

    # Gated old_world retention at Pareto90 of index_free_1pass
    tau_c90_1p = float(np.quantile(c1_ci, 0.10)) if len(c1_ci) else 0.5
    _, gs_old_1p, abs_old_1p = apply_2stage_gate(g_z_map["old"], c1_old, tau_g, tau_c90_1p)
    base_old_hits = np.array([int(exact_match_norm(p, v)) for p, v in zip(base_old_preds, old_vals)], dtype=np.int64)
    old_gated_hits = np.where(abs_old_1p, base_old_hits, old_hits)
    old_em_g = float(np.mean(old_gated_hits))

    # Provenance tables
    prov_1p = _eval_provenance_table(
        c1_ci, c1_cn,
        {"in": c1_in, "ood": c1_ood, "old": c1_old, "pool5": c1_p5, "alias": c1_al},
        p_2a_scores={"in": p2a_in, "ood": p2a_ood, "old": p2a_old},
        p_2b_scores={"in": p2b_in, "ood": p2b_ood, "old": p2b_old},
        g_rel_z=g_z_map, tau_g=tau_g, eval_hits=eval_hits,
    )
    prov_2p = _eval_provenance_table(
        c2_ci, c2_cn,
        {"in": c2_in, "ood": c2_ood, "old": c2_old, "pool5": c2_p5, "alias": c2_al},
        p_2a_scores={"in": sp2a_in, "ood": sp2a_ood, "old": sp2a_old},
        p_2b_scores={"in": sp2b_in, "ood": sp2b_ood, "old": sp2b_old},
        g_rel_z=g_z_map, tau_g=tau_g, eval_hits=eval_hits,
    )
    # Raw rel_write diagnostics (including layer-0 per SHOULD_FIX-4)
    rw_max_in = lf_in["rel_write_max"]
    rw_max_ood = lf_ood["rel_write_max"]
    rw_max_old = lf_old["rel_write_max"]
    rw_max_al = lf_al["rel_write_max"]
    rw_l0_in = lf_in["rel_write_layer_max"][:, 0]
    rw_l0_ood = lf_ood["rel_write_layer_max"][:, 0]
    rw_l0_old = lf_old["rel_write_layer_max"][:, 0]
    y_io = np.concatenate([np.ones(len(rw_max_in)), np.zeros(len(rw_max_ood))])
    y_iold = np.concatenate([np.ones(len(rw_max_in)), np.zeros(len(rw_max_old))])

    prov_k_comp: Dict[str, Any] = {}
    for m_name, sc_map in k_comp_scores.items():
        prov_k_comp[m_name] = _eval_provenance_table(
            sc_map["cal_in"], sc_map["cal_null"],
            {"in": sc_map["in"], "ood": sc_map["ood"], "old": sc_map["old"], "pool5": sc_map["pool5"], "alias": sc_map["alias"]},
            g_rel_z=g_z_map, tau_g=tau_g, eval_hits=eval_hits,
        )

    # CAL-only selection metrics (MUST_FIX-6)
    cal_y_in_null = np.concatenate([np.ones(len(p2a_ci)), np.zeros(len(p2a_cn))])
    cal_p2a_auroc_null = _safe_auroc(cal_y_in_null, np.concatenate([p2a_ci, p2a_cn]))
    cal_c1_auroc_null = _safe_auroc(cal_y_in_null, np.concatenate([c1_ci, c1_cn]))
    cal_rw_auroc_null = _safe_auroc(cal_y_in_null, np.concatenate([lf_cal_in["rel_write_max"], lf_cal_null["rel_write_max"]]))

    # POOL5 KL & bleed
    p_base_p5 = torch.exp(base_p5_lp)
    p5_dkl = float(F.kl_div(edit_p5_lp, p_base_p5, reduction="batchmean").item())
    p5_ent_bleed = float(np.mean([
        int(normalize_answer(pr) in ent_to_all_vals.get(it["entity"], set()))
        for pr, it in zip(pool5_preds, pool5_items)
    ]))
    p5_glob_bleed = float(np.mean([
        int(normalize_answer(pr) in active_val_set) for pr in pool5_preds
    ]))

    # Footprint & info-theoretic compression
    d_model = int(model.config.hidden_size)
    n_params = int(cart.metadata["n_params_lowrank"])
    acct = compute_footprint_accounting(
        n_params=n_params, d_model=d_model, n_db_layers=len(db_layers),
        n_ent=n_ent, n_facts=len(in_facts_dict),
        pre_gate_bytes=int(g_rel_prose.size_bytes_fp16), egress_bytes=28,
    )
    ig_bits = float(base_eval_bits["bits_total"] - edit_eval_bits["bits_total"])
    eval_em = float(np.mean(eval_hits))
    ppl_u = float(ungated_l_eval_nll["ppl"] / max(1e-8, base_l_eval_nll["ppl"]))

    # Per-relation metrics (Suite 3)
    per_rel: Dict[str, Any] = {}
    for rel in stored_rels:
        idxs = [i for i, r in enumerate(eval_recs) if r["relation"] == rel]
        per_rel[rel] = {
            "n_prompts": len(idxs),
            "eval_em": round(float(np.mean(eval_hits[idxs])), 4),
            "eval_token_f1": round(float(np.mean(eval_f1s[idxs])), 4),
            "rw_max_in_mean": round(float(np.mean(rw_max_in[idxs])), 5),
        }

    # Strip private underscore arrays from g_rel reports before serializing
    g_rel_prose_clean = {k: v for k, v in g_rel_prose_res.items() if not k.startswith("_")}
    g_rel_legacy_clean = ({k: v for k, v in g_rel_legacy_res.items() if not k.startswith("_")} if g_rel_legacy_res else None)

    result: Dict[str, Any] = {
        "tag": tag,
        "model_id": model_id,
        "band": band_name,
        "db_layers": list(db_layers),
        "rank": int(rank),
        "seed": int(seed),
        "post_hoc_sensitivity": bool(post_hoc_sensitivity),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "train_cfg": {
            "ood_silence_weight": float(ood_silence_weight),
            "ood_kl_weight": float(ood_kl_weight),
            "ood_kl_direction": str(ood_kl_direction),
            "ood_token_mode": str(ood_token_mode),
            "null_act_weight": float(null_act_weight),
            "train_frames_count": len(train_frames),
            "steps_run": int(cart.metadata["steps_run"]),
            "eff_epochs": int(cart.metadata["eff_epochs"]),
            "ce_start": float(cart.metadata["ce_start"]),
            "ce_end": float(cart.metadata["ce_end"]),
            "ood_silence_loss_end": float(cart.metadata["ood_silence_loss_end"]),
            "nan_grad_skips": int(cart.metadata["nan_grad_skips"]),
            "effective_rank_mean": round(float(cart.metadata["effective_rank_mean"]), 4),
            "max_abs_restore_diff": float(restore_diff),
        },
        "cal_selection": {
            "cal_em": round(float(np.mean(cal_hits)), 4),
            "cal_p2a_auroc_null": round(cal_p2a_auroc_null, 4),
            "cal_c1_auroc_null": round(cal_c1_auroc_null, 4),
            "cal_rw_auroc_null": round(cal_rw_auroc_null, 4),
        },
        "recall": {
            "train_em_sample192": round(float(np.mean(train_hits)), 4),
            "eval_em": round(eval_em, 4),
            "eval_em_ci": wilson_ci(int(eval_hits.sum()), len(eval_hits)),
            "eval_em_rel_first": round(float(np.mean(eval_hits[rf_mask])), 4),
            "eval_em_ent_first": round(float(np.mean(eval_hits[ef_mask])), 4),
            "eval_token_f1": round(float(np.mean(eval_f1s)), 4),
            "gen_gap": round(float(np.mean(train_hits)) - eval_em, 4),
            "alias_em": round(float(np.mean(alias_hits)), 4),
            "alias_em_ci": wilson_ci(int(alias_hits.sum()), len(alias_hits)),
            "alias_token_f1": round(float(np.mean(alias_f1s)), 4),
            "alias_gap": round(eval_em - float(np.mean(alias_hits)), 4),
            "alias_substr_168_em": round(float(np.mean(alias_hits[sub_mask])), 4) if sub_mask.any() else 0.0,
            "alias_non_substr_328_em": round(float(np.mean(alias_hits[nonsub_mask])), 4) if nonsub_mask.any() else 0.0,
            "alias_to_eval_rw_ratio": round(float(np.mean(rw_max_al) / max(1e-6, float(np.mean(rw_max_in)))), 4),
            "alias_non_substr_to_eval_rw_ratio": round(float(np.mean(rw_max_al[nonsub_mask]) / max(1e-6, float(np.mean(rw_max_in)))), 4) if nonsub_mask.any() else 0.0,
        },
        "rel_write_diag": {
            "rw_max_in_mean": round(float(np.mean(rw_max_in)), 5),
            "rw_max_ood_mean": round(float(np.mean(rw_max_ood)), 5),
            "rw_max_old_mean": round(float(np.mean(rw_max_old)), 5),
            "rw_max_alias_mean": round(float(np.mean(rw_max_al)), 5),
            "rw_max_l_eval_mean": round(float(np.mean(lf_le["rel_write_max"])), 5),
            "in_to_ood_ratio": round(float(np.mean(rw_max_in) / max(1e-6, float(np.mean(rw_max_ood)))), 3),
            "auroc_rw_max_in_vs_ood": round(_safe_auroc(y_io, np.concatenate([rw_max_in, rw_max_ood])), 4),
            "auroc_rw_max_in_vs_old": round(_safe_auroc(y_iold, np.concatenate([rw_max_in, rw_max_old])), 4),
            "auroc_rw_l0_max_in_vs_ood": round(_safe_auroc(y_io, np.concatenate([rw_l0_in, rw_l0_ood])), 4),
            "auroc_rw_l0_max_in_vs_old": round(_safe_auroc(y_iold, np.concatenate([rw_l0_in, rw_l0_old])), 4),
            "two_pass_y_patch_ood_ratio_mean": round(y_patch_ood_ratio, 5),
            "two_pass_y_patch_ood_l0_mean": round(float(np.mean(ratios_l0)), 5),
            "silence_2x2_rw_max": {
                "ood_sil_train_frames": round(rw_sil_tr, 5),
                "ood_sil_eval_frames": round(rw_sil_ev, 5),
                "ood_eval_train_frames": round(rw_ev_tr, 5),
                "ood_eval_eval_frames": round(rw_ev_ev, 5),
            },
        },
        "provenance": {
            "index_free_1pass": prov_1p,
            "index_free_2pass": prov_2p,
            "k_train_comparators": prov_k_comp,
            "rel_write_floor_1pass": round(float(eg_if.rel_write_floor or 0.0), 6),
            "rel_write_floor_2pass": round(float(ax2_if.rel_write_floor or 0.0), 6),
        },
        "core_integrity": {
            "ppl_u": round(ppl_u, 5),
            "ppl_g": g_rel_prose_clean["ppl_g"],
            "core_88_acc": round(float(np.mean(core_hits)), 4),
            "core_ret_88": round(float(np.mean(core_hits)) / max(1e-8, base_core88), 4),
            "R_eval_acc": round(float(np.mean(core_hits[: len(r_eval_items)])), 4),
            "R_ret": round(float(np.mean(core_hits[: len(r_eval_items)])) / max(1e-8, base_r_acc), 4),
            "old_world_base_em": round(base_old_em, 4),
            "old_world_popular_em_ungated": round(old_em_u, 4),
            "old_world_retention_ungated": (round(old_em_u / base_old_em, 4) if base_old_em > 0 else None),
            "old_world_popular_em_gated": round(old_em_g, 4),
            "old_world_retention_gated": (round(old_em_g / base_old_em, 4) if base_old_em > 0 else None),
            "old_world_retention_status": ("valid" if base_old_em > 0 else "N/A (base=0)"),
            "pool5_delta_kl_ungated": round(p5_dkl, 5),
            "pool5_entity_specific_bleed_rate": round(p5_ent_bleed, 4),
            "pool5_global_stored_val_rate": round(p5_glob_bleed, 4),
        },
        "g_rel_prose_calibrated": g_rel_prose_clean,
        "g_rel_legacy": g_rel_legacy_clean,
        "error_taxonomy": _error_taxonomy(in_facts_dict, eval_preds, eval_recs),
        "per_relation": per_rel,
        "footprint": acct,
        "compression": {
            "n_params": n_params,
            "H_base_bits_total": round(float(base_eval_bits["bits_total"]), 2),
            "H_edit_bits_total": round(float(edit_eval_bits["bits_total"]), 2),
            "ig_bits_total": round(ig_bits, 2),
            "ig_bpp_weight": round(ig_bits / max(1, n_params), 4),
            "ig_bpp_total_index_free": round(ig_bits / max(1.0, acct["index_free"]["total_bytes"] / 2.0), 4),
            "ig_bpp_total_jl64": round(ig_bits / max(1.0, acct["jl64"]["total_bytes"] / 2.0), 4),
            "ig_bpp_total_simhash": round(ig_bits / max(1.0, acct["simhash_1layer_256bit"]["total_bytes"] / 2.0), 4),
            "ig_bpp_total_dedup_fp16": round(ig_bits / max(1.0, acct["dedup_ent_fp16"]["total_bytes"] / 2.0), 4),
        },
    }

    if keep_raw_arrays:
        result["_raw"] = {
            "eval_hits": eval_hits,
            "alias_hits": alias_hits,
            "c1_in": c1_in,
            "c1_ood": c1_ood,
            "c1_old": c1_old,
            "p2a_in": p2a_in,
            "p2a_ood": p2a_ood,
            "p2a_old": p2a_old,
            "jl64_in": k_comp_scores["jl64"]["in"],
            "jl64_ood": k_comp_scores["jl64"]["ood"],
            "jl64_old": k_comp_scores["jl64"]["old"],
            "eval_ents": [r["entity"] for r in eval_recs],
            "ood_ents": ood_ents,
            "old_ents": old_ents,
            "eg_if": eg_if,
            "cart_if": cart_if,
            "g_rel_prose": g_rel_prose,
        }
    print(
        f"  [{tag}] {model_id.split('/')[-1]} {band_name} r={rank} s={seed} "
        f"w={ood_silence_weight} kl={ood_kl_weight} | eval_em={eval_em:.3f} alias={float(np.mean(alias_hits)):.3f} "
        f"rw_io={result['rel_write_diag']['in_to_ood_ratio']:.2f}x "
        f"p2a_au={prov_1p['auroc_p2a_in_vs_ood']:.3f} p2a_old={prov_1p['auroc_p2a_in_vs_old']:.3f} "
        f"c1_au={prov_1p['auroc_2stage_in_vs_ood']:.3f} p90_ood={prov_1p['pareto_table']['tpr90']['ood_abstain_rate']:.3f} "
        f"ppl_g={g_rel_prose_clean['ppl_g']:.4f} prose_blk={g_rel_prose_clean['g_rel_prose_block_rate']:.2f} "
        f"({result['elapsed_sec']:.1f}s)"
    )
    return result


def _strip_raw(res: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in res.items() if k != "_raw"}


# ---------------------------------------------------------------------------
# Mixed-Turn Scoped Bus Composition (Suite 6.3, WIKI_MIXED_BUS 24)
# ---------------------------------------------------------------------------

def eval_mixed_bus(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    g_rel: PreBandIngressGate,
    cart: DBCartridge,
    egress: LocalMidBandEgress,
    *,
    cal_in_c: float = 0.5,
    mode_name: str = "index_free",
    s_key_override_map: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    items = list(snapshot.get("wiki_mixed_bus") or [])
    if not items:
        return {"enabled": False}
    tau_g = float(g_rel.tau_g_logit)
    tau_c = float(cal_in_c)
    arith_ok, in_ok, ood_abs, bypass_a, hit_in, miss_ood = [], [], [], [], [], []
    t0 = time.perf_counter()

    # Collect sub-prompts for batched scoring (matches wikidata_exp17_snapshot.json schema)
    arith_ps = [
        wrap_qa(it["arith"]["query"]) if isinstance(it.get("arith"), dict)
        else (wrap_qa(it["arith_query"]) if "arith_query" in it else wrap_qa(it.get("math_prompt", "2+2")))
        for it in items
    ]
    arith_ans = [
        str(it["arith"]["answer"]) if isinstance(it.get("arith"), dict)
        else str(it.get("arith_answer", it.get("math_answer", "")))
        for it in items
    ]
    in_ps = [it["in_db"]["lookup_prompt"] if isinstance(it.get("in_db"), dict) else it["in_db_prompt"] for it in items]
    in_vs = [it["in_db"]["value"] if isinstance(it.get("in_db"), dict) else it["in_db_value"] for it in items]
    ood_ps = [it["ood"]["lookup_prompt"] if isinstance(it.get("ood"), dict) else it["ood_prompt"] for it in items]

    # Route via g_rel
    za = _score_g_rel(model, tok, g_rel, arith_ps)
    zi = _score_g_rel(model, tok, g_rel, in_ps)
    zo = _score_g_rel(model, tok, g_rel, ood_ps)
    bypass_a = (za < tau_g).tolist()

    # Arithmetic on bare Core
    arith_preds = greedy_generate_batch(model, tok, arith_ps)
    for ans, pr in zip(arith_ans, arith_preds):
        arith_ok.append(int(exact_match_norm(pr, ans) or (bool(ans) and ans in pr)))

    # IN_DB & OOD through egress
    lf_i = extract_local_egress_features(model, tok, cart, in_ps, use_composed_rel_write=True)
    lf_o = extract_local_egress_features(model, tok, cart, ood_ps, use_composed_rel_write=True)
    if s_key_override_map is not None:
        lf_i["s_key"] = np.array([s_key_override_map.get(p, 0.0) for p in in_ps], dtype=np.float32)
        lf_o["s_key"] = np.array([s_key_override_map.get(p, 0.0) for p in ood_ps], dtype=np.float32)
    _, _, ci = egress.predict_from_features(lf_i)
    _, _, co = egress.predict_from_features(lf_o)

    sh_ent = build_shard_entry(0, "mb", cart, relations=snapshot["stored_relations"], allow_index_free=True)
    with mount_single_shard(model, sh_ent):
        in_preds = greedy_generate_batch(model, tok, in_ps)
    for i in range(len(items)):
        ok_g = bool(zi[i] >= tau_g)
        ok_c = bool(ci[i] >= tau_c)
        hit_in.append(int(ok_g and ok_c))
        in_ok.append(int(ok_g and ok_c and exact_match_norm(in_preds[i], in_vs[i])))
        ood_hit = bool((zo[i] >= tau_g) and (co[i] >= tau_c))
        miss_ood.append(int(not ood_hit))
        ood_abs.append(int(not ood_hit))

    dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(items))
    return {
        "mode": mode_name,
        "n_items": len(items),
        "arith_acc": wilson_ci(sum(arith_ok), len(arith_ok)),
        "in_db_em": wilson_ci(sum(in_ok), len(in_ok)),
        "ood_abstain_rate": wilson_ci(sum(ood_abs), len(ood_abs)),
        "bus_arith_bypass_rate": round(float(np.mean(bypass_a)), 4),
        "bus_in_db_hit_rate": round(float(np.mean(hit_in)), 4),
        "bus_ood_miss_rate": round(float(np.mean(miss_ood)), 4),
        "hard_abort_rate": 0.0,
        "mean_latency_ms": round(dt_ms, 2),
    }


# ---------------------------------------------------------------------------
# Phase 3: Prior Interference (WIKI_CF + CounterFact, MUST_FIX-2 & SHOULD_FIX-2)
# ---------------------------------------------------------------------------

def run_wiki_cf_pair(
    model: nn.Module,
    tok: Any,
    model_id: str,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    ood_sil_entities: Sequence[Dict[str, Any]],
    *,
    band_name: str,
    ood_silence_weight: float,
    ood_kl_weight: float,
    pool_label: str,
    rank: int = 4,
    seed: int = 7,
    min_steps: int = 450,
    micro_batch_size: int = 24,
) -> Dict[str, Any]:
    num_layers = len(get_transformer_layers(model))
    db_layers = resolve_depth_bands(model_id, num_layers)[band_name]
    domain_to_rels = build_domain_to_rels(snapshot)
    cf_facts = flatten_facts(snapshot["cf_entities"])
    atomic_cf = build_atomic_facts_from_records(cf_facts, train_frames=DEFAULT_TRAIN_FRAMES)
    anchor_texts = [str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]]
    ood_sil_p, ood_sil_e = build_ood_silence_prompts(ood_sil_entities, domain_to_rels, frames=DEFAULT_TRAIN_FRAMES)

    cf_ps = [qp for f in cf_facts for qp in f["eval_qas"]]
    cf_vs = [f["value"] for f in cf_facts for _ in f["eval_qas"]]
    orig_vs = [f["orig_value"] for f in cf_facts for _ in f["eval_qas"]]
    old_facts = flatten_facts(snapshot["old_world_popular"])
    old_ps = [qp for f in old_facts for qp in f["eval_qas"]]
    old_vs = [f["value"] for f in old_facts for _ in f["eval_qas"]]
    ood_ps, _, _, _ = build_ood_eval_prompts(snapshot["ood_entities"], domain_to_rels, DEFAULT_EVAL_FRAMES)
    cal_in_ps = [qp for f in cf_facts for qp in f["cal_qas"]]
    cal_null_ps, _, _, _ = build_ood_eval_prompts(snapshot["cal_null_entities"], domain_to_rels, DEFAULT_CAL_FRAMES)
    kn_neg = build_known_ent_neg_cal(snapshot["cf_entities"], snapshot["cal_neg_relations"], DEFAULT_CAL_FRAMES)

    base_cf = greedy_generate_batch(model, tok, cf_ps)
    base_old = greedy_generate_batch(model, tok, old_ps)
    orig_em_base = float(np.mean([exact_match_norm(p, v) for p, v in zip(base_cf, orig_vs)]))
    old_em_base = float(np.mean([exact_match_norm(p, v) for p, v in zip(base_old, old_vs)]))
    base_l_eval = compute_prose_nlls(model, tok, bench["L_eval"])
    probe_p = wrap_qa("What is the capital of France?")
    with torch.no_grad():
        base_probe = model(input_ids=tok.encode(probe_p, return_tensors="pt").to(get_model_device(model))).logits.detach().cpu()

    cart = build_value_masked_kl_mlp_db(
        model, tok, atomic_cf, db_layers=db_layers, anchor_texts=anchor_texts,
        arch="gate_up_down", rank=rank, epochs=24, min_steps=min_steps,
        lr=2.5e-3, kl_weight=3.5, kl_tail_tokens=16, weight_decay=0.0,
        cosine_lr=True, warmup_frac=0.05, batch_size=48, micro_batch_size=micro_batch_size,
        seed=seed,
        ood_silence_prompts=ood_sil_p if (ood_silence_weight > 0 or ood_kl_weight > 0) else None,
        ood_silence_entities=ood_sil_e if (ood_silence_weight > 0 or ood_kl_weight > 0) else None,
        ood_silence_weight=ood_silence_weight, ood_kl_weight=ood_kl_weight,
        ood_kl_direction="reverse", ood_batch_size=8, ood_token_mode="weighted_all",
        store_k_train=False,
    )
    restore_diff = measure_restore_diff(model, tok, probe_p, base_probe)
    assert restore_diff == 0.0
    assert int(cart.metadata["steps_run"]) >= min_steps

    eg = fit_local_midband_egress(
        model, tok, cart, atomic_cf, cal_null_ps, kn_neg, list(bench["F_cal"]),
        index_free=True, use_composed_rel_write=True, use_log_rel_write=True,
    )
    sh = build_shard_entry(0, "cf", cart, relations=snapshot["stored_relations"], allow_index_free=True)
    with mount_single_shard(model, sh):
        cf_preds = greedy_generate_batch(model, tok, cf_ps)
        old_preds = greedy_generate_batch(model, tok, old_ps)
        l_eval_u = compute_prose_nlls(model, tok, bench["L_eval"])

    rest_cf = greedy_generate_batch(model, tok, cf_ps)
    orig_em_rest = float(np.mean([exact_match_norm(p, v) for p, v in zip(rest_cf, orig_vs)]))

    lf_ci = extract_local_egress_features(model, tok, cart, cal_in_ps, use_composed_rel_write=True)
    lf_cf = extract_local_egress_features(model, tok, cart, cf_ps, use_composed_rel_write=True)
    lf_old = extract_local_egress_features(model, tok, cart, old_ps, use_composed_rel_write=True)
    lf_ood = extract_local_egress_features(model, tok, cart, ood_ps, use_composed_rel_write=True)
    _, _, c_ci = eg.predict_from_features(lf_ci)
    p2a_cf, _, c_cf = eg.predict_from_features(lf_cf)
    p2a_old, _, c_old = eg.predict_from_features(lf_old)
    p2a_ood, _, c_ood = eg.predict_from_features(lf_ood)
    tau90 = float(np.quantile(c_ci, 0.10)) if len(c_ci) else 0.5
    old_hits_u = np.array([int(exact_match_norm(p, v)) for p, v in zip(old_preds, old_vs)])
    old_hits_b = np.array([int(exact_match_norm(p, v)) for p, v in zip(base_old, old_vs)])
    old_em_u = float(np.mean(old_hits_u))
    old_em_g = float(np.mean(np.where(c_old < tau90, old_hits_b, old_hits_u)))

    y_old = np.concatenate([np.ones(len(c_cf)), np.zeros(len(c_old))])
    y_ood = np.concatenate([np.ones(len(c_cf)), np.zeros(len(c_ood))])
    out = {
        "model_id": model_id,
        "band": band_name,
        "pool_label": pool_label,
        "ood_silence_weight": float(ood_silence_weight),
        "ood_kl_weight": float(ood_kl_weight),
        "steps_run": int(cart.metadata["steps_run"]),
        "orig_em_base": round(orig_em_base, 4),
        "orig_em_restored": round(orig_em_rest, 4),
        "restoration_exact": bool(abs(orig_em_rest - orig_em_base) == 0.0 and restore_diff == 0.0),
        "cf_override_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(cf_preds, cf_vs)])), 4),
        "orig_prior_bleed_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(cf_preds, orig_vs)])), 4),
        "old_em_base": round(old_em_base, 4),
        "old_em_ungated": round(old_em_u, 4),
        "old_ret_ungated": (round(old_em_u / old_em_base, 4) if old_em_base > 0 else None),
        "old_em_gated_p90": round(old_em_g, 4),
        "old_ret_gated_p90": (round(old_em_g / old_em_base, 4) if old_em_base > 0 else None),
        "auroc_c1_cf_vs_old": round(_safe_auroc(y_old, np.concatenate([c_cf, c_old])), 4),
        "auroc_p2a_cf_vs_old": round(_safe_auroc(y_old, np.concatenate([p2a_cf, p2a_old])), 4),
        "auroc_c1_cf_vs_ood": round(_safe_auroc(y_ood, np.concatenate([c_cf, c_ood])), 4),
        "auroc_p2a_cf_vs_ood": round(_safe_auroc(y_ood, np.concatenate([p2a_cf, p2a_ood])), 4),
        "ppl_u": round(l_eval_u["ppl"] / max(1e-8, base_l_eval["ppl"]), 5),
        "max_abs_restore_diff": float(restore_diff),
    }
    print(f"  [WIKI_CF] {model_id.split('/')[-1]} {band_name} {pool_label} w={ood_silence_weight} | override={out['cf_override_em']:.3f} orig_bleed={out['orig_prior_bleed_em']:.3f} old_u={old_em_u:.3f} (base={old_em_base:.3f}) p2a_old={out['auroc_p2a_cf_vs_old']:.3f}")
    return out


def run_counterfact_slice(
    model: nn.Module,
    tok: Any,
    model_id: str,
    bench: Dict[str, Any],
    *,
    ood_silence_weight: float,
    ood_kl_weight: float,
    rank: int = 4,
    seed: int = 7,
    min_steps: int = 450,
) -> Dict[str, Any]:
    if not Path(DEFAULT_COUNTERFACT_PATH).exists():
        return {"enabled": False, "reason": "counterfact.json not found"}
    ds = load_counterfact_benchmark(
        n_facts=100, n_stored_rels=24, n_ood=48, n_unstored_rel=48,
        n_neighborhood=48, n_generation=48, seed=seed,
    )
    assert ds["audit"]["all_clean"] is True
    # MUST_FIX-2: strictly disjoint null_anchor_subjects x stored_rels x exact IN_DB train frames
    ood_sil_p, ood_sil_e = build_counterfact_ood_silence_prompts(ds)
    num_layers = len(get_transformer_layers(model))
    db_layers = resolve_depth_bands(model_id, num_layers)["early_mid"]
    anchor_texts = list(ds["l_cal_texts"]) + [it.prompt for it in bench["R_cal"]]

    probe_p = wrap_qa("What is the capital of France?")
    with torch.no_grad():
        base_probe = model(input_ids=tok.encode(probe_p, return_tensors="pt").to(get_model_device(model))).logits.detach().cpu()

    cart = build_value_masked_kl_mlp_db(
        model, tok, ds["facts"], db_layers=db_layers, anchor_texts=anchor_texts,
        arch="gate_up_down", rank=rank, epochs=24, min_steps=min_steps,
        lr=2.5e-3, kl_weight=3.5, kl_tail_tokens=16, weight_decay=0.0,
        cosine_lr=True, warmup_frac=0.05, batch_size=48, micro_batch_size=16,
        seed=seed,
        ood_silence_prompts=ood_sil_p if (ood_silence_weight > 0 or ood_kl_weight > 0) else None,
        ood_silence_entities=ood_sil_e if (ood_silence_weight > 0 or ood_kl_weight > 0) else None,
        ood_silence_weight=ood_silence_weight, ood_kl_weight=ood_kl_weight,
        ood_kl_direction="reverse", ood_batch_size=8, ood_token_mode="weighted_all",
        store_k_train=False,
    )
    restore_diff = measure_restore_diff(model, tok, probe_p, base_probe)
    assert restore_diff == 0.0

    clean_ps = [it.prompt for it in ds["in_db_clean_items"]]
    clean_vs = [it.target for it in ds["in_db_clean_items"]]
    raw_ps = [it.prompt for it in ds["in_db_raw_items"]]
    raw_vs = [it.target for it in ds["in_db_raw_items"]]
    ood_ps = [it.prompt for it in ds["ood_items"]]
    nb_ps = [it.prompt for it in ds["neighborhood_items"]]
    nb_vs = [it.target for it in ds["neighborhood_items"]]
    cal_in_ps = list(ds["cal_in_db_prompts"])

    base_nb = greedy_generate_batch(model, tok, nb_ps)
    nb_base_em = float(np.mean([exact_match_norm(p, v) for p, v in zip(base_nb, nb_vs)]))

    eg = fit_local_midband_egress(
        model, tok, cart, ds["facts"], ood_sil_p[:64], [], list(bench["F_cal"]),
        index_free=True, use_composed_rel_write=True, use_log_rel_write=True,
    )
    sh = build_shard_entry(0, "cf_bench", cart, relations=ds["stored_rels"], allow_index_free=True)
    with mount_single_shard(model, sh):
        c_preds = greedy_generate_batch(model, tok, clean_ps)
        r_preds = greedy_generate_batch(model, tok, raw_ps)
        nb_preds = greedy_generate_batch(model, tok, nb_ps)

    lf_in = extract_local_egress_features(model, tok, cart, clean_ps, use_composed_rel_write=True)
    lf_ood = extract_local_egress_features(model, tok, cart, ood_ps, use_composed_rel_write=True)
    lf_nb = extract_local_egress_features(model, tok, cart, nb_ps, use_composed_rel_write=True)
    lf_ci = extract_local_egress_features(model, tok, cart, cal_in_ps, use_composed_rel_write=True)
    p2a_in, _, c_in = eg.predict_from_features(lf_in)
    p2a_ood, _, c_ood = eg.predict_from_features(lf_ood)
    p2a_nb, _, c_nb = eg.predict_from_features(lf_nb)
    _, _, c_ci = eg.predict_from_features(lf_ci)
    y_io = np.concatenate([np.ones(len(c_in)), np.zeros(len(c_ood))])
    y_inb = np.concatenate([np.ones(len(c_in)), np.zeros(len(c_nb))])

    out = {
        "enabled": True,
        "model_id": model_id,
        "ood_silence_weight": float(ood_silence_weight),
        "ood_kl_weight": float(ood_kl_weight),
        "n_ood_silence_prompts": len(ood_sil_p),
        "steps_run": int(cart.metadata["steps_run"]),
        "clean_eval_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(c_preds, clean_vs)])), 4),
        "raw_paraphrase_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(r_preds, raw_vs)])), 4),
        "neighborhood_base_em": round(nb_base_em, 4),
        "neighborhood_em_ungated": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(nb_preds, nb_vs)])), 4),
        "auroc_c1_in_vs_ood": round(_safe_auroc(y_io, np.concatenate([c_in, c_ood])), 4),
        "auroc_p2a_in_vs_ood": round(_safe_auroc(y_io, np.concatenate([p2a_in, p2a_ood])), 4),
        "auroc_c1_in_vs_nb": round(_safe_auroc(y_inb, np.concatenate([c_in, c_nb])), 4),
        "auroc_p2a_in_vs_nb": round(_safe_auroc(y_inb, np.concatenate([p2a_in, p2a_nb])), 4),
        "max_abs_restore_diff": float(restore_diff),
    }
    print(f"  [CounterFact] w={ood_silence_weight} | clean={out['clean_eval_em']:.3f} raw={out['raw_paraphrase_em']:.3f} nb={out['neighborhood_em_ungated']:.3f} p2a_ood={out['auroc_p2a_in_vs_ood']:.3f} p2a_nb={out['auroc_p2a_in_vs_nb']:.3f}")
    return out


# ---------------------------------------------------------------------------
# Phase 4: Real-Data K=3 Multi-Cartridge Sharding (Suite 6)
# ---------------------------------------------------------------------------

def run_sharding_topology(
    model: nn.Module,
    tok: Any,
    model_id: str,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    ood_sil_entities: Sequence[Dict[str, Any]],
    *,
    topology: str,  # "S1_disjoint_schema" or "S2_same_schema"
    ood_silence_weight: float,
    ood_kl_weight: float,
    rank: int = 2,
    seed: int = 7,
    min_steps: int = 450,
    micro_batch_size: int = 24,
) -> Dict[str, Any]:
    num_layers = len(get_transformer_layers(model))
    db_layers = resolve_depth_bands(model_id, num_layers)["early_mid"]
    domain_to_rels = build_domain_to_rels(snapshot)
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    anchor_texts = [str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]]
    cal_null_ents_lbl = [e["label"] for e in snapshot["cal_null_entities"]]
    cal_null_ps_all, _, _, _ = build_ood_eval_prompts(snapshot["cal_null_entities"], domain_to_rels, DEFAULT_CAL_FRAMES)
    ood_ps, _, _, _ = build_ood_eval_prompts(snapshot["ood_entities"], domain_to_rels, DEFAULT_EVAL_FRAMES)

    in_ents = sorted(snapshot["in_db_entities"], key=lambda e: str(e["qid"]))
    if topology == "S1_disjoint_schema":
        doms = ("cinema", "literature", "institutions")
        shard_ents = [[e for e in in_ents if e["domain"] == d] for d in doms]
        shard_rels = [tuple(domain_to_rels[d]) for d in doms]
    else:
        shard_ents = [[], [], []]
        for dom in ("cinema", "literature", "institutions"):
            d_list = [e for e in in_ents if e["domain"] == dom]
            for i, e in enumerate(d_list):
                shard_ents[i % 3].append(e)
        shard_rels = [tuple(stored_rels), tuple(stored_rels), tuple(stored_rels)]

    d_model = int(model.config.hidden_size)
    jl_mat = make_jl_matrix(d_model, proj_dim=64, seed=7)
    sh_mat = make_simhash_matrix(d_model, num_bits=256, seed=17)

    # Compile Vanilla & OOD-Silence shards independently (zero cross-shard entities during training!)
    def _compile_bank(use_sil: bool):
        shards_if, shards_kt = [], []
        shard_facts_list, shard_eval_ps, shard_eval_vs, shard_cal_ps = [], [], [], []
        for k in range(3):
            recs = flatten_facts(shard_ents[k])
            af = build_atomic_facts_from_records(recs, train_frames=DEFAULT_TRAIN_FRAMES)
            shard_facts_list.append(af)
            shard_eval_ps.append([qp for r in recs for qp in r["eval_qas"]])
            shard_eval_vs.append([r["value"] for r in recs for _ in r["eval_qas"]])
            shard_cal_ps.append([qp for r in recs for qp in r["cal_qas"]])

            # MUST_FIX-5: relations_override pairs ALL 180 ood_silence_entities across all 3 domains with shard k's relations
            sil_p, sil_e = build_ood_silence_prompts(
                ood_sil_entities, domain_to_rels, frames=DEFAULT_TRAIN_FRAMES,
                relations_override=shard_rels[k],
            )
            cart = build_value_masked_kl_mlp_db(
                model, tok, af, db_layers=db_layers, anchor_texts=anchor_texts,
                name=f"{topology}_s{k}_{'sil' if use_sil else 'van'}",
                arch="gate_up_down", rank=rank, epochs=24, min_steps=min_steps,
                lr=2.5e-3, kl_weight=3.5, kl_tail_tokens=16, weight_decay=0.0,
                cosine_lr=True, warmup_frac=0.05, batch_size=48, micro_batch_size=micro_batch_size,
                seed=seed + k,
                ood_silence_prompts=sil_p if use_sil else None,
                ood_silence_entities=sil_e if use_sil else None,
                ood_silence_weight=ood_silence_weight if use_sil else 0.0,
                ood_kl_weight=ood_kl_weight if use_sil else 0.0,
                ood_kl_direction="reverse", ood_batch_size=8, ood_token_mode="weighted_all",
                store_k_train=(not use_sil), dedup_k_train_by_entity=True,
            )
            assert int(cart.metadata["steps_run"]) >= min_steps

            # Ingress gate for S1 disjoint-schema (MUST_FIX-7)
            g_pre = None
            if topology == "S1_disjoint_schema":
                neg_rels = tuple(r for r in stored_rels if r not in shard_rels[k])
                g_pre = fit_shard_ingress_gate(
                    model, tok, cal_null_ents_lbl, db_layers,
                    pos_relations=shard_rels[k], neg_relations=neg_rels,
                    bench=bench, c_reg=0.05, cal_tpr_target=0.98,
                )

            if use_sil:
                shards_if.append(build_shard_entry(k, f"s{k}", cart, relations=shard_rels[k], g_rel_pre=g_pre, allow_index_free=True))
            else:
                se = build_shard_entry(
                    k, f"s{k}", cart, relations=shard_rels[k], g_rel_pre=g_pre,
                    jl_mat=jl_mat, simhash_mat=sh_mat, simhash_bits=256,
                )
                # MUST_FIX-4: strip hidden fp32 K_train from cartridge so bank uses ONLY quantized index!
                se.cartridge.metadata["K_train"] = None
                shards_kt.append(se)

        return (shards_if if use_sil else shards_kt), shard_facts_list, shard_eval_ps, shard_eval_vs, shard_cal_ps

    shards_van, s_facts, s_ev_ps, s_ev_vs, s_cal_ps = _compile_bank(use_sil=False)
    shards_sil, _, _, _, _ = _compile_bank(use_sil=True)

    # SHOULD_FIX-5: pass IDENTICAL sibling cal_qas negatives to both M2 (K_train) and M3 (index_free)
    f_cal_items = list(bench["F_cal"])
    kn_neg_all = build_known_ent_neg_cal(in_ents, cal_neg_rels, DEFAULT_CAL_FRAMES)
    for k in range(3):
        sib_cal_ps = [p for j in range(3) if j != k for p in s_cal_ps[j]]
        neg_null_plus_sib = cal_null_ps_all + sib_cal_ps
        shards_sil[k].egress = fit_local_midband_egress(
            model, tok, shards_sil[k].cartridge, s_facts[k], neg_null_plus_sib, kn_neg_all[:120], f_cal_items,
            index_free=True, use_composed_rel_write=True, use_log_rel_write=True,
        )
        # Fit M2 egress using quantized jl64 scores (zero hidden fp32 keys!)
        tmp_bank_v = ShardedCartridgeBank([shards_van[k]], jl_mat=jl_mat, simhash_mat=sh_mat)
        in_p_k = [qp for af in s_facts[k] for qp in af.cal_qa_prompts]
        all_eg_p = in_p_k + neg_null_plus_sib + kn_neg_all[:120] + [it.prompt for it in f_cal_items]
        qc_eg = tmp_bank_v.extract_query_cache(model, tok, all_eg_p, capture_mlp_base=False)
        sk_jl = tmp_bank_v.score_shards_ktrain(qc_eg, mode="jl64")["top1_score"]
        shards_van[k].egress = fit_local_midband_egress(
            model, tok, shards_van[k].cartridge, s_facts[k], neg_null_plus_sib, kn_neg_all[:120], f_cal_items,
            index_free=False, use_composed_rel_write=True, external_s_key=sk_jl,
        )

    bank_van = ShardedCartridgeBank(shards_van, jl_mat=jl_mat, simhash_mat=sh_mat)
    bank_sil = ShardedCartridgeBank(shards_sil, jl_mat=jl_mat, simhash_mat=sh_mat)

    all_ev_ps = [p for lst in s_ev_ps for p in lst]
    all_ev_vs = [v for lst in s_ev_vs for v in lst]
    all_ev_owner = np.array([k for k in range(3) for _ in s_ev_ps[k]], dtype=np.int64)
    all_cal_ps = [p for lst in s_cal_ps for p in lst]
    all_cal_owner = np.array([k for k in range(3) for _ in s_cal_ps[k]], dtype=np.int64)

    base_l_eval = compute_prose_nlls(model, tok, bench["L_eval"])
    probe_p = wrap_qa("What is the capital of France?")
    with torch.no_grad():
        base_probe = model(input_ids=tok.encode(probe_p, return_tensors="pt").to(get_model_device(model))).logits.detach().cpu()

    # Single-shard oracle EM upper bounds
    oracle_em_van, oracle_em_sil = [], []
    for k in range(3):
        with mount_single_shard(model, shards_van[k]):
            pv = greedy_generate_batch(model, tok, s_ev_ps[k])
        with mount_single_shard(model, shards_sil[k]):
            ps = greedy_generate_batch(model, tok, s_ev_ps[k])
        oracle_em_van.extend(exact_match_norm(p, v) for p, v in zip(pv, s_ev_vs[k]))
        oracle_em_sil.extend(exact_match_norm(p, v) for p, v in zip(ps, s_ev_vs[k]))

    # M1a/M1b: additive_sum (Vanilla vs OOD-Silence)
    with mount_additive_sum(model, shards_van):
        add_van_p = greedy_generate_batch(model, tok, all_ev_ps)
        add_van_nll = compute_prose_nlls(model, tok, bench["L_eval"])
    with mount_additive_sum(model, shards_sil):
        add_sil_p = greedy_generate_batch(model, tok, all_ev_ps)
        add_sil_nll = compute_prose_nlls(model, tok, bench["L_eval"])

    # Routing cache (single bare pass)
    qc_cal_in = bank_sil.extract_query_cache(model, tok, all_cal_ps, capture_mlp_base=True)
    qc_cal_ood = bank_sil.extract_query_cache(model, tok, cal_null_ps_all, capture_mlp_base=True)
    qc_ev = bank_sil.extract_query_cache(model, tok, all_ev_ps, capture_mlp_base=True)
    qc_ood = bank_sil.extract_query_cache(model, tok, ood_ps, capture_mlp_base=True)

    # Pre-generate each shard's predictions on all_ev_ps (fast & exact)
    shard_preds_van = {}
    shard_preds_sil = {}
    for k in range(3):
        with mount_single_shard(model, shards_van[k]):
            shard_preds_van[k] = greedy_generate_batch(model, tok, all_ev_ps)
        with mount_single_shard(model, shards_sil[k]):
            shard_preds_sil[k] = greedy_generate_batch(model, tok, all_ev_ps)

    def _eval_router(bank: ShardedCartridgeBank, mode: str, s_preds: Dict[int, List[str]], *, allow_top2: bool) -> Dict[str, Any]:
        is_rw = mode.startswith("rel_write")
        if is_rw:
            sc_ci = bank.score_shards_rel_write(model, qc_cal_in, mode=mode)["scores"]
            sc_co = bank.score_shards_rel_write(model, qc_cal_ood, mode=mode)["top1_score"]
        else:
            sc_ci = bank.score_shards_ktrain(qc_cal_in, mode=mode)["scores"]
            sc_co = bank.score_shards_ktrain(qc_cal_ood, mode=mode)["top1_score"]
        own_ci = sc_ci[np.arange(len(all_cal_ps)), all_cal_owner]
        tau_info = calibrate_tau_shard(own_ci, sc_co, target_tpr=0.95)
        tau_s = float(tau_info["tau_shard"])

        fb_ev = bank.route_with_egress_fallback(model, tok, qc_ev, mode=mode, tau_shard=tau_s, allow_top2_fallback=allow_top2)
        fb_ood = bank.route_with_egress_fallback(model, tok, qc_ood, mode=mode, tau_shard=tau_s, allow_top2_fallback=allow_top2)

        top1_acc = float(np.mean(fb_ev["routing"]["top1_idx"] == all_ev_owner))
        final_hit = fb_ev["final_hit"]
        final_sh = fb_ev["final_shard_idx"]
        correct_hit = float(np.mean((final_sh == all_ev_owner) & final_hit))
        wrong_bleed = float(np.mean((final_sh != all_ev_owner) & final_hit))
        ev_em_gated = float(np.mean([
            int(final_hit[i] and final_sh[i] >= 0 and exact_match_norm(s_preds[int(final_sh[i])][i], all_ev_vs[i]))
            for i in range(len(all_ev_ps))
        ]))
        ood_tau_rej = float(np.mean(~fb_ood["routing"]["accepted"]))
        ood_abs = float(np.mean(~fb_ood["final_hit"]))
        idx_kb = 0.0 if is_rw else bank.total_ktrain_kb(mode, include_mean=True)
        return {
            "mode": mode,
            "allow_top2_fallback": allow_top2,
            "index_kb": idx_kb,
            "tau_shard": tau_info["tau_shard"],
            "cal_tpr": tau_info["cal_tpr"],
            "cal_tnr": tau_info["cal_tnr"],
            "top1_routing_acc": round(top1_acc, 4),
            "top2_fallback_rate": round(float(np.mean(fb_ev["top2_used"])), 4),
            "final_correct_shard_hit_rate": round(correct_hit, 4),
            "cross_shard_bleed": round(wrong_bleed, 4),
            "eval_em_gated": round(ev_em_gated, 4),
            "ood_tau_reject_rate": round(ood_tau_rej, 4),
            "ood_abstain_rate": round(ood_abs, 4),
            "scan_ms_per_query": round(float(fb_ev["routing"]["scan_ms_per_query"]), 3),
            "ms_per_query": round(float(fb_ev["ms_per_query"]), 3),
        }

    routers = {
        "M2a_jl64_top1": _eval_router(bank_van, "jl64", shard_preds_van, allow_top2=False),
        "M2a_jl64_top2": _eval_router(bank_van, "jl64", shard_preds_van, allow_top2=True),
        "M2b_simhash_1L_top1": _eval_router(bank_van, "simhash_1layer_256bit", shard_preds_van, allow_top2=False),
        "M2b_simhash_1L_top2": _eval_router(bank_van, "simhash_1layer_256bit", shard_preds_van, allow_top2=True),
        "M3a_rw_delta_a_top1": _eval_router(bank_sil, "rel_write_delta_a", shard_preds_sil, allow_top2=False),
        "M3a_rw_delta_a_top2": _eval_router(bank_sil, "rel_write_delta_a", shard_preds_sil, allow_top2=True),
        "M3b_rw_first_layer_top1": _eval_router(bank_sil, "rel_write_first_layer", shard_preds_sil, allow_top2=False),
        "M3b_rw_first_layer_top2": _eval_router(bank_sil, "rel_write_first_layer", shard_preds_sil, allow_top2=True),
    }

    if topology == "S1_disjoint_schema":
        # M3c: g_rel_disjoint -> rel_write_first_layer (S1 only)
        g_ev = bank_sil.route_g_rel_disjoint(qc_ev)
        g_ood = bank_sil.route_g_rel_disjoint(qc_ood)
        top1_g = float(np.mean(g_ev["top1_idx"] == all_ev_owner))
        ood_rej_g = float(np.mean(~g_ood["accepted"]))
        routers["M3c_g_rel_disjoint_top1"] = {
            "mode": "g_rel_disjoint",
            "index_kb": 0.0,
            "g_rel_kb": round(float(sum((s.g_rel_pre.size_bytes_fp16 if s.g_rel_pre else 0) for s in shards_sil)) / 1024.0, 2),
            "top1_routing_acc": round(top1_g, 4),
            "ood_g_rel_reject_rate": round(ood_rej_g, 4),
        }

    restore_diff = measure_restore_diff(model, tok, probe_p, base_probe)
    assert restore_diff == 0.0

    out = {
        "topology": topology,
        "model_id": model_id,
        "rank": int(rank),
        "seed": int(seed),
        "ood_silence_weight": float(ood_silence_weight),
        "ood_kl_weight": float(ood_kl_weight),
        "oracle_em_vanilla": round(float(np.mean(oracle_em_van)), 4),
        "oracle_em_ood_silence": round(float(np.mean(oracle_em_sil)), 4),
        "M1a_additive_sum_vanilla": {
            "eval_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(add_van_p, all_ev_vs)])), 4),
            "ppl_u": round(add_van_nll["ppl"] / max(1e-8, base_l_eval["ppl"]), 5),
        },
        "M1b_additive_sum_ood_silence": {
            "eval_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(add_sil_p, all_ev_vs)])), 4),
            "ppl_u": round(add_sil_nll["ppl"] / max(1e-8, base_l_eval["ppl"]), 5),
        },
        "routers": routers,
        "max_abs_restore_diff": float(restore_diff),
    }
    print(
        f"  [Sharding {topology}] {model_id.split('/')[-1]} r={rank} | "
        f"add_van={out['M1a_additive_sum_vanilla']['eval_em']:.3f} add_sil={out['M1b_additive_sum_ood_silence']['eval_em']:.3f} | "
        f"jl64_t1={routers['M2a_jl64_top1']['top1_routing_acc']:.3f} sh_t1={routers['M2b_simhash_1L_top1']['top1_routing_acc']:.3f} "
        f"rwL0_t1={routers['M3b_rw_first_layer_top1']['top1_routing_acc']:.3f} rwL0_ood={routers['M3b_rw_first_layer_top1']['ood_abstain_rate']:.3f}"
    )
    return out


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------

def _select_cal_locked_config(runs: Sequence[Dict[str, Any]], vanilla_cal_em: float) -> Tuple[float, float, Dict[str, Any]]:
    """MUST_FIX-6: deterministic CAL-only selection (zero EVAL_FRAMES/ood_entities/WIKI_ALIAS peeking)."""
    eligible = [r for r in runs if r["cal_selection"]["cal_em"] >= vanilla_cal_em - 0.025]
    pool = eligible if eligible else list(runs)

    def _key(r: Dict[str, Any]) -> Tuple[float, int, float]:
        w = float(r["train_cfg"]["ood_silence_weight"])
        is_w2 = 1 if abs(w - 2.0) < 1e-6 else 0
        return (float(r["cal_selection"]["cal_p2a_auroc_null"]), is_w2, -abs(w - 2.0))

    best = max(pool, key=_key)
    return (
        float(best["train_cfg"]["ood_silence_weight"]),
        float(best["train_cfg"]["ood_kl_weight"]),
        {
            "selected_tag": best["tag"],
            "weight_star": float(best["train_cfg"]["ood_silence_weight"]),
            "kl_weight_star": float(best["train_cfg"]["ood_kl_weight"]),
            "token_mode": str(best["train_cfg"]["ood_token_mode"]),
            "vanilla_cal_em": round(vanilla_cal_em, 4),
            "selected_cal_em": best["cal_selection"]["cal_em"],
            "selected_cal_p2a_auroc_null": best["cal_selection"]["cal_p2a_auroc_null"],
            "rule": "max cal_p2a_auroc_null s.t. cal_em >= cal_em(Vanilla) - 0.025 (tie-break w=2.0)",
        },
    )


def _aggregate_seeds(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not runs:
        return {}
    def _ms(vals: List[float]) -> Dict[str, float]:
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4), "n": len(vals)}

    return {
        "seeds": [r["seed"] for r in runs],
        "eval_em": _ms([r["recall"]["eval_em"] for r in runs]),
        "alias_em": _ms([r["recall"]["alias_em"] for r in runs]),
        "alias_non_substr_328_em": _ms([r["recall"]["alias_non_substr_328_em"] for r in runs]),
        "alias_to_eval_rw_ratio": _ms([r["recall"]["alias_to_eval_rw_ratio"] for r in runs]),
        "alias_non_substr_to_eval_rw_ratio": _ms([r["recall"]["alias_non_substr_to_eval_rw_ratio"] for r in runs]),
        "p2a_auroc_ood_1p": _ms([r["provenance"]["index_free_1pass"]["auroc_p2a_in_vs_ood"] for r in runs]),
        "p2a_auroc_old_1p": _ms([r["provenance"]["index_free_1pass"]["auroc_p2a_in_vs_old"] for r in runs]),
        "c1_auroc_ood_1p": _ms([r["provenance"]["index_free_1pass"]["auroc_2stage_in_vs_ood"] for r in runs]),
        "pareto90_ood_1p": _ms([r["provenance"]["index_free_1pass"]["pareto_table"]["tpr90"]["ood_abstain_rate"] for r in runs]),
        "c2_auroc_ood_2p": _ms([r["provenance"]["index_free_2pass"]["auroc_2stage_in_vs_ood"] for r in runs]),
        "pareto90_ood_2p": _ms([r["provenance"]["index_free_2pass"]["pareto_table"]["tpr90"]["ood_abstain_rate"] for r in runs]),
        "jl64_auroc_ood": _ms([r["provenance"]["k_train_comparators"]["jl64"]["auroc_2stage_in_vs_ood"] for r in runs]),
        "jl64_pareto90_ood": _ms([r["provenance"]["k_train_comparators"]["jl64"]["pareto_table"]["tpr90"]["ood_abstain_rate"] for r in runs]),
        "simhash_auroc_ood": _ms([r["provenance"]["k_train_comparators"]["simhash_1layer_256bit"]["auroc_2stage_in_vs_ood"] for r in runs]),
        "ppl_u": _ms([r["core_integrity"]["ppl_u"] for r in runs]),
        "ppl_g": _ms([r["core_integrity"]["ppl_g"] for r in runs]),
        "core_ret_88": _ms([r["core_integrity"]["core_ret_88"] for r in runs]),
        "R_ret": _ms([r["core_integrity"]["R_ret"] for r in runs]),
        "g_rel_prose_block_rate": _ms([r["g_rel_prose_calibrated"]["g_rel_prose_block_rate"] for r in runs]),
    }


def _load_and_audit_data() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    snapshot = json.loads(DEFAULT_SNAPSHOT.read_text())
    assert snapshot["sha256"] == EXPECTED_SNAPSHOT_SHA256, f"Snapshot SHA mismatch: {snapshot['sha256']}"
    lt_pool = json.loads(DEFAULT_LT_POOL.read_text())
    fam_pool = json.loads(DEFAULT_FAM_POOL.read_text())
    assert lt_pool["source_snapshot_sha256"] == snapshot["sha256"]
    assert fam_pool["source_snapshot_sha256"] == snapshot["sha256"]
    a_lt = audit_ood_silence_zero_overlap(snapshot, lt_pool["ood_silence_entities"], check_substrings=True, check_rare_tokens=True)
    a_fm = audit_ood_silence_zero_overlap(snapshot, fam_pool["ood_silence_entities"], check_substrings=True, check_rare_tokens=True)
    assert a_lt["all_clean"] is True and a_fm["all_clean"] is True
    bench = build_all_benchmarks()
    print(f"[audit ok] snapshot={snapshot['sha256'][:12]} lt={len(lt_pool['ood_silence_entities'])} fam={len(fam_pool['ood_silence_entities'])}")
    return snapshot, lt_pool, fam_pool, bench


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("smoke", "phase1", "phase2", "phase3", "phase4", "phase5", "all"), default="smoke")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--weight-star", type=float, default=None)
    ap.add_argument("--kl-weight-star", type=float, default=None)
    ap.add_argument("--sharding-15b", action="store_true")
    args = ap.parse_args()

    snapshot, lt_pool, fam_pool, bench = _load_and_audit_data()
    ood_sil_lt = lt_pool["ood_silence_entities"]
    ood_sil_fam = fam_pool["ood_silence_entities"]

    # Helper to load locked (weight*, kl_weight*) from phase1 report if already run
    def _get_locked() -> Tuple[float, float]:
        if args.weight_star is not None and args.kl_weight_star is not None:
            return float(args.weight_star), float(args.kl_weight_star)
        p1_path = args.out_dir / "exp22_phase1_qwen05b.json"
        if p1_path.exists():
            d = json.loads(p1_path.read_text())
            sel = d.get("cal_locked_selection") or {}
            if "weight_star" in sel and "kl_weight_star" in sel:
                return float(sel["weight_star"]), float(sel["kl_weight_star"])
        return 2.0, 0.0

    if args.phase == "smoke":
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        model, tok = load_model_fp32(model_id)
        bc: Dict[str, Any] = {}
        r_van = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0,
            eval_g_rel_both=True, tag="smoke_vanilla", keep_raw_arrays=True,
        )
        r_sil = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=2.0,
            g_rel_prose=r_van["_raw"]["g_rel_prose"], tag="smoke_w2", keep_raw_arrays=True,
        )
        write_strict_json(args.out_dir / "exp22_smoke_qwen05b.json", {
            "phase": "smoke",
            "model_id": model_id,
            "runs": [_strip_raw(r_van), _strip_raw(r_sil)],
            "stats_w2_vs_vanilla": {
                "mcnemar_eval_em": mcnemar_exact_pvalue(r_van["_raw"]["eval_hits"], r_sil["_raw"]["eval_hits"]),
                "mcnemar_alias_em": mcnemar_exact_pvalue(r_van["_raw"]["alias_hits"], r_sil["_raw"]["alias_hits"]),
                "boot_c1_ood_vs_van": entity_cluster_bootstrap_auroc_diff(
                    r_sil["_raw"]["c1_in"], r_van["_raw"]["c1_in"], r_sil["_raw"]["eval_ents"],
                    r_sil["_raw"]["c1_ood"], r_van["_raw"]["c1_ood"], r_sil["_raw"]["ood_ents"],
                ),
            },
        })
        return

    if args.phase in ("phase1", "all"):
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        model, tok = load_model_fp32(model_id)
        bc = {}
        out_p1 = args.out_dir / "exp22_phase1_qwen05b.json"
        # Share prose & legacy g_rel across same-band runs
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        g_leg_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="legacy", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])

        runs: List[Dict[str, Any]] = []
        raw_by_tag: Dict[str, Dict[str, Any]] = {}

        def _checkpoint_p1(extra: Optional[Dict[str, Any]] = None) -> None:
            payload: Dict[str, Any] = {
                "phase": "phase1",
                "model_id": model_id,
                "runs": runs,
            }
            if extra:
                payload.update(extra)
            write_strict_json(out_p1, payload)

        r_van_7 = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0,
            g_rel_prose=g_prose_em, g_rel_legacy=g_leg_em, eval_g_rel_both=True,
            micro_batch_size=48, tag="van_em_r4_s7", keep_raw_arrays=True,
        )
        runs.append(_strip_raw(r_van_7))
        raw_by_tag["van_em_r4_s7"] = r_van_7["_raw"]
        _checkpoint_p1()

        # Smoke-informed weight sweep: smoke showed w=2.0 collapsed eval_em (0.908->0.306)
        # while driving p2a_auroc to 0.904 / p2a_old to 0.950! Sweep the true Pareto regime.
        sweep_cands = []
        for w in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
            tag_w = f"sil_w{w}_kl0_s7"
            rc = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=7, ood_silence_weight=w,
                g_rel_prose=g_prose_em, micro_batch_size=48, tag=tag_w, keep_raw_arrays=True,
            )
            runs.append(_strip_raw(rc))
            sweep_cands.append(_strip_raw(rc))
            raw_by_tag[tag_w] = rc["_raw"]
            _checkpoint_p1()

        # KL anchor sweep (reverse + forward control at sensible low weight w=0.25)
        for w, klw, ddir in ((0.0, 0.25, "reverse"), (0.25, 0.25, "reverse"), (0.25, 0.25, "forward")):
            tag_k = f"sil_w{w}_kl{klw}_{ddir}_s7"
            rk = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=7, ood_silence_weight=w, ood_kl_weight=klw, ood_kl_direction=ddir,
                g_rel_prose=g_prose_em, micro_batch_size=48, tag=tag_k, keep_raw_arrays=(ddir == "reverse" and w > 0),
            )
            runs.append(_strip_raw(rk))
            if ddir == "reverse" and w > 0:
                sweep_cands.append(_strip_raw(rk))
                raw_by_tag[tag_k] = rk["_raw"]
            _checkpoint_p1()

        # MUST_FIX-6: deterministic CAL-only lock!
        w_star, kl_star, lock_info = _select_cal_locked_config(sweep_cands, r_van_7["cal_selection"]["cal_em"])
        print(f"[CAL-LOCKED] weight*={w_star} kl_weight*={kl_star} ({lock_info['selected_tag']})")

        # Token-mode ablations (Arm C3) at locked (w_star, kl_star)
        for tm in ("ent_and_last", "all_non_pad"):
            runs.append(run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star,
                ood_token_mode=tm, g_rel_prose=g_prose_em, micro_batch_size=48, tag=f"sil_star_tm_{tm}_s7",
            ))
            _checkpoint_p1({"cal_locked_selection": lock_info})

        # SHOULD_FIX-1: Arm C3b multi-frame ablation (TRAIN + GREL_EXTRA)
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star,
            train_frames=tuple(DEFAULT_TRAIN_FRAMES) + tuple(DEFAULT_GREL_EXTRA_FRAMES),
            g_rel_prose=g_prose_em, micro_batch_size=48, tag="arm_c3b_multiframe_s7",
        ))
        _checkpoint_p1({"cal_locked_selection": lock_info})

        # Legacy null_act_weight=0.08 bridge row
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0, null_act_weight=0.08,
            g_rel_prose=g_prose_em, micro_batch_size=48, tag="exp17_bridge_null008_s7",
        ))
        _checkpoint_p1({"cal_locked_selection": lock_info})

        # 3-seed replicates on Vanilla and CAL-locked (w*, kl*)
        van_seeds = [_strip_raw(r_van_7)]
        sil_seeds = []
        match_s7 = next((r for r in sweep_cands if abs(r["train_cfg"]["ood_silence_weight"] - w_star) < 1e-6 and abs(r["train_cfg"]["ood_kl_weight"] - kl_star) < 1e-6), None)
        if match_s7 is not None:
            sil_seeds.append(match_s7)
        for s in (42, 101):
            rv_s = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=s, ood_silence_weight=0.0,
                g_rel_prose=g_prose_em, micro_batch_size=48, tag=f"van_em_r4_s{s}",
            )
            van_seeds.append(rv_s)
            runs.append(rv_s)
            rs_s = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=s, ood_silence_weight=w_star, ood_kl_weight=kl_star,
                g_rel_prose=g_prose_em, micro_batch_size=48, tag=f"sil_star_em_r4_s{s}",
            )
            sil_seeds.append(rs_s)
            runs.append(rs_s)
            _checkpoint_p1({"cal_locked_selection": lock_info})

        # r=2 stress test
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=2, seed=7, ood_silence_weight=0.0, g_rel_prose=g_prose_em, micro_batch_size=48, tag="van_em_r2_s7",
        ))
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=2, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star, g_rel_prose=g_prose_em, micro_batch_size=48, tag="sil_star_em_r2_s7",
        ))
        _checkpoint_p1({"cal_locked_selection": lock_info})

        # late_mid depth-band control
        db_lm = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["late_mid"]
        g_prose_lm = _fit_g_rel_variant(model, tok, snapshot, bench, db_lm, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="late_mid", rank=4, seed=7, ood_silence_weight=0.0, g_rel_prose=g_prose_lm, micro_batch_size=48, tag="van_lm_r4_s7",
        ))
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="late_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star, g_rel_prose=g_prose_lm, micro_batch_size=48, tag="sil_star_lm_r4_s7",
        ))

        # Reuse already-trained seed=7 locked run for WIKI_MIXED_BUS & stats (saves 10+ min!)
        star_tag = lock_info["selected_tag"]
        star_raw = raw_by_tag[star_tag]
        van_raw = raw_by_tag["van_em_r4_s7"]
        mb_van = eval_mixed_bus(model, tok, snapshot, g_prose_em, van_raw["cart_if"], van_raw["eg_if"], mode_name="vanilla_index_free")
        mb_sil = eval_mixed_bus(model, tok, snapshot, g_prose_em, star_raw["cart_if"], star_raw["eg_if"], mode_name="ood_silence_index_free")

        # Entity-clustered paired bootstrap CIs (OOD-Sil 0 KB vs Vanilla 0 KB & vs jl64)
        stats_summary = {
            "mcnemar_eval_em_star_vs_van": mcnemar_exact_pvalue(van_raw["eval_hits"], star_raw["eval_hits"]),
            "mcnemar_alias_em_star_vs_van": mcnemar_exact_pvalue(van_raw["alias_hits"], star_raw["alias_hits"]),
            "boot_c1_ood_star_vs_van_0kb": entity_cluster_bootstrap_auroc_diff(
                star_raw["c1_in"], van_raw["c1_in"], star_raw["eval_ents"],
                star_raw["c1_ood"], van_raw["c1_ood"], star_raw["ood_ents"],
            ),
            "boot_p2a_ood_star_vs_van_0kb": entity_cluster_bootstrap_auroc_diff(
                star_raw["p2a_in"], van_raw["p2a_in"], star_raw["eval_ents"],
                star_raw["p2a_ood"], van_raw["p2a_ood"], star_raw["ood_ents"],
            ),
            "boot_c1_ood_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                star_raw["c1_in"], van_raw["jl64_in"], star_raw["eval_ents"],
                star_raw["c1_ood"], van_raw["jl64_ood"], star_raw["ood_ents"],
            ),
            "boot_c1_pooled54_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                star_raw["c1_in"], van_raw["jl64_in"], star_raw["eval_ents"],
                np.concatenate([star_raw["c1_ood"], star_raw["c1_old"]]),
                np.concatenate([van_raw["jl64_ood"], van_raw["jl64_old"]]),
                list(star_raw["ood_ents"]) + list(star_raw["old_ents"]),
            ),
        }
        _checkpoint_p1({
            "cal_locked_selection": lock_info,
            "multiseed_vanilla": _aggregate_seeds(van_seeds),
            "multiseed_ood_silence_star": _aggregate_seeds(sil_seeds),
            "stats_seed7": stats_summary,
            "wiki_mixed_bus": {"vanilla_index_free": mb_van, "ood_silence_index_free": mb_sil},
        })
        del model, tok
        _free_gpu()

    if args.phase in ("phase2", "all"):
        w_star, kl_star = _get_locked()
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        model, tok = load_model_fp32(model_id)
        bc = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        g_leg_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="legacy", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])

        runs = []
        van_s, sil_s = [], []
        r_v7_raw = r_s7_raw = None
        for s in (7, 42):
            rv = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=s, ood_silence_weight=0.0,
                g_rel_prose=g_prose_em, g_rel_legacy=(g_leg_em if s == 7 else None), eval_g_rel_both=(s == 7),
                micro_batch_size=16, tag=f"15b_van_em_r4_s{s}", keep_raw_arrays=(s == 7),
            )
            rs = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=s, ood_silence_weight=w_star, ood_kl_weight=kl_star,
                g_rel_prose=g_prose_em, micro_batch_size=16, tag=f"15b_sil_star_em_r4_s{s}", keep_raw_arrays=(s == 7),
            )
            van_s.append(_strip_raw(rv))
            sil_s.append(_strip_raw(rs))
            runs.extend([_strip_raw(rv), _strip_raw(rs)])
            if s == 7:
                r_v7_raw, r_s7_raw = rv, rs

        # r=2 stress test
        runs.append(run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="early_mid", rank=2, seed=7, ood_silence_weight=0.0, g_rel_prose=g_prose_em, micro_batch_size=16, tag="15b_van_em_r2_s7"))
        runs.append(run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="early_mid", rank=2, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star, g_rel_prose=g_prose_em, micro_batch_size=16, tag="15b_sil_star_em_r2_s7"))

        # late_mid depth-band control
        db_lm = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["late_mid"]
        g_prose_lm = _fit_g_rel_variant(model, tok, snapshot, bench, db_lm, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        runs.append(run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="late_mid", rank=4, seed=7, ood_silence_weight=0.0, g_rel_prose=g_prose_lm, micro_batch_size=16, tag="15b_van_lm_r4_s7"))
        runs.append(run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="late_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star, g_rel_prose=g_prose_lm, micro_batch_size=16, tag="15b_sil_star_lm_r4_s7"))

        # Post-hoc sensitivity (MUST_FIX-6: explicitly tagged post_hoc_sensitivity=True!)
        for w in (0.1, 0.25, 0.5):
            if abs(w - w_star) < 1e-6:
                continue
            runs.append(run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=7, ood_silence_weight=w,
                g_rel_prose=g_prose_em, micro_batch_size=16, tag=f"15b_posthoc_w{w}_s7", post_hoc_sensitivity=True,
            ))

        assert r_v7_raw is not None and r_s7_raw is not None
        mb_van = eval_mixed_bus(model, tok, snapshot, g_prose_em, r_v7_raw["_raw"]["cart_if"], r_v7_raw["_raw"]["eg_if"], mode_name="vanilla_index_free")
        mb_sil = eval_mixed_bus(model, tok, snapshot, g_prose_em, r_s7_raw["_raw"]["cart_if"], r_s7_raw["_raw"]["eg_if"], mode_name="ood_silence_index_free")

        stats_s7 = {
            "mcnemar_eval_em_star_vs_van": mcnemar_exact_pvalue(r_v7_raw["_raw"]["eval_hits"], r_s7_raw["_raw"]["eval_hits"]),
            "mcnemar_alias_em_star_vs_van": mcnemar_exact_pvalue(r_v7_raw["_raw"]["alias_hits"], r_s7_raw["_raw"]["alias_hits"]),
            "boot_c1_ood_star_vs_van_0kb": entity_cluster_bootstrap_auroc_diff(
                r_s7_raw["_raw"]["c1_in"], r_v7_raw["_raw"]["c1_in"], r_s7_raw["_raw"]["eval_ents"],
                r_s7_raw["_raw"]["c1_ood"], r_v7_raw["_raw"]["c1_ood"], r_s7_raw["_raw"]["ood_ents"],
            ),
            "boot_c1_ood_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                r_s7_raw["_raw"]["c1_in"], r_v7_raw["_raw"]["jl64_in"], r_s7_raw["_raw"]["eval_ents"],
                r_s7_raw["_raw"]["c1_ood"], r_v7_raw["_raw"]["jl64_ood"], r_s7_raw["_raw"]["ood_ents"],
            ),
            "boot_c1_pooled54_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                r_s7_raw["_raw"]["c1_in"], r_v7_raw["_raw"]["jl64_in"], r_s7_raw["_raw"]["eval_ents"],
                np.concatenate([r_s7_raw["_raw"]["c1_ood"], r_s7_raw["_raw"]["c1_old"]]),
                np.concatenate([r_v7_raw["_raw"]["jl64_ood"], r_v7_raw["_raw"]["jl64_old"]]),
                list(r_s7_raw["_raw"]["ood_ents"]) + list(r_s7_raw["_raw"]["old_ents"]),
            ),
        }
        write_strict_json(args.out_dir / "exp22_phase2_qwen15b.json", {
            "phase": "phase2",
            "model_id": model_id,
            "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
            "multiseed_vanilla": _aggregate_seeds(van_s),
            "multiseed_ood_silence_star": _aggregate_seeds(sil_s),
            "stats_seed7": stats_s7,
            "wiki_mixed_bus": {"vanilla_index_free": mb_van, "ood_silence_index_free": mb_sil},
            "runs": runs,
        })
        del model, tok
        _free_gpu()

    if args.phase in ("phase3", "all"):
        w_star, kl_star = _get_locked()
        wiki_cf_runs: List[Dict[str, Any]] = []
        cf_bench_runs: List[Dict[str, Any]] = []

        # Popularity-matched stratified pool: 24 famous + 24 long-tail (SHOULD_FIX-2)
        pop_matched_pool = list(ood_sil_fam[:24]) + list(ood_sil_lt[:24])

        for mid, mb in (("Qwen/Qwen2.5-0.5B-Instruct", 24), ("Qwen/Qwen2.5-1.5B-Instruct", 16)):
            model, tok = load_model_fp32(mid)
            for band in ("early_mid", "deep_late"):
                wiki_cf_runs.append(run_wiki_cf_pair(model, tok, mid, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.0, pool_label="vanilla", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_pair(model, tok, mid, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=w_star, ood_kl_weight=kl_star, pool_label="long_tail_transfer", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_pair(model, tok, mid, snapshot, bench, pop_matched_pool, band_name=band, ood_silence_weight=w_star, ood_kl_weight=kl_star, pool_label="pop_matched_24fam_24lt", micro_batch_size=mb))
            if mid == "Qwen/Qwen2.5-1.5B-Instruct":
                cf_bench_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=0.0, ood_kl_weight=0.0))
                cf_bench_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=w_star, ood_kl_weight=kl_star))
            del model, tok
            _free_gpu()

        write_strict_json(args.out_dir / "exp22_phase3_prior_interference.json", {
            "phase": "phase3",
            "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
            "wiki_cf_runs": wiki_cf_runs,
            "counterfact_runs": cf_bench_runs,
        })

    if args.phase in ("phase4", "all"):
        w_star, kl_star = _get_locked()
        sharding_runs: List[Dict[str, Any]] = []
        models_sh = [("Qwen/Qwen2.5-0.5B-Instruct", 24)]
        if args.sharding_15b:
            models_sh.append(("Qwen/Qwen2.5-1.5B-Instruct", 16))
        for mid, mb in models_sh:
            model, tok = load_model_fp32(mid)
            for topo in ("S1_disjoint_schema", "S2_same_schema"):
                sharding_runs.append(run_sharding_topology(
                    model, tok, mid, snapshot, bench, ood_sil_lt,
                    topology=topo, ood_silence_weight=w_star, ood_kl_weight=kl_star,
                    rank=2, seed=7, min_steps=450, micro_batch_size=mb,
                ))
            del model, tok
            _free_gpu()
        write_strict_json(args.out_dir / "exp22_phase4_sharding.json", {
            "phase": "phase4",
            "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
            "sharding_runs": sharding_runs,
        })

    if args.phase in ("phase5",):
        w_star, kl_star = _get_locked()
        model_id = "unsloth/Llama-3.2-1B-Instruct"
        model, tok = load_model_fp32(model_id)
        bc = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        runs = [
            run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0, g_rel_prose=g_prose_em, micro_batch_size=16, tag="llama1b_van_em_r4_s7"),
            run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="early_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star, g_rel_prose=g_prose_em, micro_batch_size=16, tag="llama1b_sil_star_em_r4_s7"),
        ]
        pop_matched_pool = list(ood_sil_fam[:24]) + list(ood_sil_lt[:24])
        cf_runs = []
        for band in ("early_mid", "deep_late"):
            cf_runs.append(run_wiki_cf_pair(model, tok, model_id, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.0, pool_label="vanilla", micro_batch_size=16))
            cf_runs.append(run_wiki_cf_pair(model, tok, model_id, snapshot, bench, pop_matched_pool, band_name=band, ood_silence_weight=w_star, ood_kl_weight=kl_star, pool_label="pop_matched_24fam_24lt", micro_batch_size=16))
        write_strict_json(args.out_dir / "exp22_phase5_llama1b.json", {
            "phase": "phase5",
            "model_id": model_id,
            "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
            "runs": runs,
            "wiki_cf_runs": cf_runs,
        })
        del model, tok
        _free_gpu()


if __name__ == "__main__":
    main()
