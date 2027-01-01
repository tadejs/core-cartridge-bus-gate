#!/usr/bin/env python3
"""Experiment 29 (`exp29`): Precision-Portable Cartridges on Quantized Cores (`GSQ-RCO`).

Tests whether a frozen-Core low-rank FP16 cartridge (`canonical` = `exp22_4f_revkl`,
`rank=4`, `gate_up_down`) plus an FP16-roundtripped `slda_k32` + `simhash_1layer_256bit`
Gate compiled on the FP16 Core transfers zero-shot onto groupwise RTN-quantized Cores
(`g=128`, 16 tiers spanning W3/W4/W6 mixed-precision, tap-protection, write-band protection,
exact iso-`bpw` late-protection controls, and `sym` / `sym_clip999` ablations).
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import gc
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import build_all_benchmarks, wrap_qa  # noqa: E402
from ccbg.bus_controller import PreBandIngressGate, _build_parallel_delta_hooks, fit_slda_preband_ingress_gate  # noqa: E402
from ccbg.env import (  # noqa: E402
    configure_cpu_env,
    get_model_device,
    get_transformer_layers,
    load_model_and_tokenizer,
)
from ccbg.exp_common import (  # noqa: E402
    load_checkpoint_json,
    make_exp_parser,
    make_result_header,
    save_json_atomic,
    smoke_limit,
)
from ccbg.ood_silence import (  # noqa: E402
    _resolve_pad_id,
    audit_ood_silence_zero_overlap,
    build_ood_silence_prompts,
)
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db  # noqa: E402
from ccbg.quantize import (  # noqa: E402
    CoreFP16Snapshot,
    TierSpec,
    apply_quantization_tier,
    build_exp29_tier_specs,
    factorize_cartridge_fp16,
    gate_and_router_bytes,
    normalize_model_to_fp16_grid,
    reconstruct_cartridge_from_fp16_factors,
    roundtrip_key_bank_fp16,
    roundtrip_slda_gate_fp16,
    snapshot_core_fp16_weights,
)
from ccbg.recipes import resolve_recipe  # noqa: E402
from ccbg.sharding import measure_restore_diff  # noqa: E402
from scripts.run_exp17_wikidata_compression import (  # noqa: E402
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    flatten_facts,
    normalize_answer,
    rel_surface,
    resolve_depth_bands,
)
from scripts.run_exp22_4frame_suite import audit_four_frame_disjointness  # noqa: E402
from scripts.run_exp22_ood_silence import (  # noqa: E402
    EXPECTED_SNAPSHOT_SHA256,
    _safe_auroc,
    build_atomic_facts_from_records,
    build_domain_to_rels,
    build_known_ent_neg_cal,
    build_ood_eval_prompts,
    entity_cluster_bootstrap_auroc_diff,
    exact_match_norm,
    greedy_generate_batch,
    mcnemar_exact_pvalue,
)
from scripts.run_exp23_streaming_convergence import (  # noqa: E402
    CAL_EXTRA_FRAMES,
    FOUR_FRAMES,
    StreamingKeyBank,
    _unpack_simhash_pm1,
    build_key_valid_mask,
    build_streaming_key_bank,
    extract_mlp_u_sequences,
)

# ---------------------------------------------------------------------------
# Constants & Small Helpers
# ---------------------------------------------------------------------------

_Q_PREFIX_RE = re.compile(r"^\s*(?:question\s*:\s*|answer\s*:\s*)+", re.I)

PAIRED_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    ("gsq_mixed_w4", "uniform_w4"),
    ("gsq_mixed_w3", "uniform_w3"),
    ("gsq_w6_w3", "uniform_w3"),
    ("gsq_plus_tap_w6_w3", "uniform_w4"),
    ("tap_protect_w3", "late_protect_w3"),
    ("write_band_protect_w3", "late_protect_w3"),
)


def _model_slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower().replace(".", "p").replace("-", "_")


def _resolve_data_file(explicit: Optional[Path], filename: str) -> Path:
    if explicit is not None:
        return Path(explicit)
    return ROOT / "data" / filename


def _resolve_runtime_dtype(req_dtype: str, model_id: str, target_device: str) -> str:
    """Select gfx1030-safe compute dtype (`fp32` on CPU/1.5B/0.5B/Llama-1B, `fp16` on 3B GPU)."""
    rd = str(req_dtype or "auto").lower()
    if rd == "bfloat16":
        if target_device.startswith("cuda"):
            print("[warn] bfloat16 requested on CUDA/ROCm; overriding to float16 for gfx1030 safety.", flush=True)
            return "float16"
        return "float32"
    if rd != "auto":
        return rd
    if not target_device.startswith("cuda"):
        return "float32"
    if "3b" in model_id.lower():
        return "float16"
    return "float32"


def _resolve_attn_impl(req_attn: str, model_id: str, dtype_str: str, target_device: str) -> str:
    ra = str(req_attn or "auto").lower()
    if ra != "auto":
        return ra
    if target_device.startswith("cuda") and dtype_str == "float16" and "3b" in model_id.lower():
        return "sdpa"
    return "eager"


def _runtime_micro_batch_size(recipe_mb: int, model_id: str, dtype_str: str, is_smoke: bool) -> int:
    ml = model_id.lower()
    if "3b" in ml:
        eff = 8
    elif "1.5b" in ml and dtype_str == "float32":
        eff = 16
    elif "0.5b" in ml or "1b" in ml:
        eff = 48
    else:
        eff = int(recipe_mb) if recipe_mb > 0 else 16
    return min(eff, 4) if is_smoke else eff


def _strip_qa_label_sym(text: str) -> str:
    return _Q_PREFIX_RE.sub("", str(text or "")).strip()


def _exact_match_sym(pred: str, gold: str) -> bool:
    return exact_match_norm(_strip_qa_label_sym(pred), _strip_qa_label_sym(gold))


def _check_finite_recursive(obj: Any) -> int:
    bad = 0
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            bad += 1
    elif isinstance(obj, dict):
        for v in obj.values():
            bad += _check_finite_recursive(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            bad += _check_finite_recursive(v)
    return bad


def _to_json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_clean(x) for x in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else 0.0
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_json_clean(obj.tolist())
    return obj


def _free_mem() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _compute_cache_key(
    model_id: str,
    dtype_str: str,
    attn_impl: str,
    band_name: str,
    recipe_record: Dict[str, Any],
    seed: int,
    db_layers: Sequence[int],
    n_facts: int,
    snapshot_sha: str,
    is_smoke: bool,
    pilot_train_steps: Optional[int],
) -> Tuple[str, str]:
    payload = {
        "model_id": model_id,
        "dtype": dtype_str,
        "attn": attn_impl,
        "fp16w": True,
        "band": band_name,
        "db_layers": list(db_layers),
        "recipe": recipe_record,
        "seed": int(seed),
        "n_facts": int(n_facts),
        "snapshot_sha": str(snapshot_sha),
        "smoke": bool(is_smoke),
        "pilot_train_steps": int(pilot_train_steps) if pilot_train_steps is not None else 0,
    }
    sha8 = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:8]
    tag = f"_pilot{int(pilot_train_steps)}" if (pilot_train_steps is not None and not is_smoke) else ("_smoke" if is_smoke else "")
    fname = f"{_model_slug(model_id)}_{dtype_str}_{attn_impl}_fp16w_{band_name}_{recipe_record['name']}{tag}_s{seed}_{sha8}.pt"
    return fname, sha8


# ---------------------------------------------------------------------------
# Disjointness Audit
# ---------------------------------------------------------------------------

def _build_slda_relation_cal(
    snapshot: Dict[str, Any],
    *,
    is_smoke: bool = False,
) -> Tuple[List[str], List[str], List[int], List[str], List[str], List[int]]:
    """Build entity-free stored vs unstored relation CAL sets matching `exp23::_fit_slda_gate`."""
    cal_null_ents = [str(e["label"]) for e in snapshot["cal_null_entities"]]
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    cal_frames = list(DEFAULT_CAL_FRAMES) if is_smoke else (list(DEFAULT_CAL_FRAMES) + list(CAL_EXTRA_FRAMES))

    def _build(rels: Sequence[str]) -> Tuple[List[str], List[str], List[int]]:
        ps, rs, tids = [], [], []
        for e in cal_null_ents:
            for r in rels:
                rs_str = rel_surface(r)
                for tid, (_, tmpl) in enumerate(cal_frames):
                    txt = tmpl.format(rel=rs_str, ent=e)
                    ps.append(wrap_qa(txt) if "?" in tmpl else txt)
                    rs.append(str(r))
                    tids.append(int(tid))
        return ps, rs, tids

    pos_p, pos_r, pos_t = _build(stored_rels)
    neg_p, neg_r, neg_t = _build(cal_neg_rels)
    return pos_p, pos_r, pos_t, neg_p, neg_r, neg_t


def audit_cal_disjointness(
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    slda_pos_ps: Sequence[str],
    slda_neg_ps: Sequence[str],
    cal_in_ps: Sequence[str],
    cal_null_ps: Sequence[str],
    l_cal_texts: Sequence[str],
    eval_ps: Sequence[str],
    pool5_ps: Sequence[str],
    ood_ps: Sequence[str],
    old_ps: Sequence[str],
    l_eval_texts: Sequence[str],
    ood_sil_entities: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify strict prompt & entity disjointness between CAL and all EVAL splits."""
    cal_set = set(slda_pos_ps) | set(slda_neg_ps) | set(cal_in_ps) | set(cal_null_ps)
    eval_set = set(eval_ps) | set(pool5_ps) | set(ood_ps) | set(old_ps)
    p_overlap = cal_set & eval_set
    assert not p_overlap, f"CAL/EVAL prompt overlap detected: {len(p_overlap)}"

    prose_overlap = set(l_cal_texts) & set(l_eval_texts)
    assert not prose_overlap, f"L_cal/L_eval exact overlap detected: {len(prose_overlap)}"

    in_q = {str(e.get("qid", e["label"])) for e in snapshot["in_db_entities"]}
    cal_q = {str(e.get("qid", e["label"])) for e in snapshot["cal_null_entities"]}
    ood_q = {str(e.get("qid", e["label"])) for e in snapshot["ood_entities"]}
    old_q = {str(e.get("qid", e["label"])) for e in snapshot["old_world_popular"]}
    sil_q = {str(e.get("qid", e["label"])) for e in ood_sil_entities}
    assert not (in_q & cal_q), "Entity overlap in_db vs cal_null"
    assert not (in_q & ood_q), "Entity overlap in_db vs ood"
    assert not (in_q & old_q), "Entity overlap in_db vs old_world"
    assert not (in_q & sil_q), "Entity overlap in_db vs ood_silence"
    assert not (cal_q & ood_q), "Entity overlap cal_null vs ood"
    assert not (cal_q & old_q), "Entity overlap cal_null vs old_world"
    assert not (cal_q & sil_q), "Entity overlap cal_null vs ood_silence"

    return {
        "all_clean": True,
        "n_slda_pos": len(slda_pos_ps),
        "n_slda_neg": len(slda_neg_ps),
        "n_cal_in": len(cal_in_ps),
        "n_cal_null": len(cal_null_ps),
        "n_pool5": len(pool5_ps),
        "n_l_cal": len(l_cal_texts),
        "n_l_eval": len(l_eval_texts),
        "prompt_overlap": 0,
        "prose_overlap": 0,
        "entity_overlap": 0,
    }


# ---------------------------------------------------------------------------
# Scoring, Multi-Token MCQ, Hidden Drift, and Tie-Neutral Shard Routing
# ---------------------------------------------------------------------------

def _pick_youden_tau(pos: np.ndarray, neg: np.ndarray, *, min_tpr: float = 0.85) -> float:
    sc = np.concatenate([pos, neg])
    if len(sc) < 2:
        return float(np.median(sc)) if len(sc) else 0.0
    vals = np.unique(sc)
    cands = 0.5 * (vals[:-1] + vals[1:]) if len(vals) >= 2 else vals
    best_bal_con, best_t_con = -1.0, float(np.median(vals))
    best_bal_all, best_t_all = -1.0, float(np.median(vals))
    for t in cands:
        tpr = float(np.mean(pos >= t)) if len(pos) else 0.0
        tnr = float(np.mean(neg < t)) if len(neg) else 0.0
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal_all:
            best_bal_all, best_t_all = bal, float(t)
        if tpr >= min_tpr and bal > best_bal_con:
            best_bal_con, best_t_con = bal, float(t)
    return float(best_t_con if best_bal_con >= 0.0 else best_t_all)


def compute_shard_routing_metrics(
    sim_matrix: np.ndarray,
    gold_indices: np.ndarray,
    tau_key: float,
    *,
    is_hamming: bool = True,
) -> Dict[str, float]:
    """Tie-neutral shard routing accuracy (`1/n_tied` when gold is tied for max)."""
    n = int(sim_matrix.shape[0])
    if n == 0 or sim_matrix.shape[1] == 0:
        return {"shard_top1_acc": 0.0, "routed_shard_acc": 0.0, "shard_hamming_tie_rate": 0.0}
    row_max = sim_matrix.max(axis=1, keepdims=True)
    tied = np.isclose(sim_matrix, row_max, atol=1e-7, rtol=0.0)
    n_tied = np.maximum(tied.sum(axis=1), 1)
    gold_is_max = tied[np.arange(n), gold_indices]
    contrib = np.where(gold_is_max, 1.0 / n_tied.astype(np.float64), 0.0)
    top1 = float(np.mean(contrib))
    passed = row_max[:, 0] >= float(tau_key)
    routed = float(np.mean(contrib[passed])) if np.any(passed) else 0.0
    tie_rate = float(np.mean(n_tied > 1)) if is_hamming else 0.0
    return {
        "shard_top1_acc": round(top1, 4),
        "routed_shard_acc": round(routed, 4),
        "shard_hamming_tie_rate": round(tie_rate, 4),
    }


@torch.no_grad()
def extract_key_diagnostics(
    model: nn.Module,
    tok: Any,
    bank: StreamingKeyBank,
    in_db_entities: Sequence[Dict[str, Any]],
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Extract streaming SimHash scores, continuous ABTT-3 cosine sims, and full entity sim matrix."""
    bos_id = getattr(tok, "bos_token_id", None)
    # Canonical entity continuous ABTT-3 vectors (pos >= 1 strictly)
    ent_prompts = [f"Record entry: {e['label']}" for e in in_db_entities]
    ent_u, ent_seqs = extract_mlp_u_sequences(model, tok, ent_prompts, bank.l_key, batch_size=batch_size)
    ent_vecs = np.stack([arr[max(1, len(s) - 1)] for arr, s in zip(ent_u, ent_seqs)], axis=0).astype(np.float32)
    k_cont = bank.abtt.transform_np(ent_vecs, normalize=True)  # (N_ent, d)
    k_pm1 = _unpack_simhash_pm1(bank.k_store, bank.simhash_bits)  # (N_ent, 256)

    u_list, s_list = extract_mlp_u_sequences(model, tok, prompts, bank.l_key, batch_size=batch_size)
    n_p = len(prompts)
    n_e = len(in_db_entities)
    max_simhash = np.zeros((n_p,), dtype=np.float32)
    max_cos = np.zeros((n_p,), dtype=np.float32)
    sim_mat = np.full((n_p, n_e), -1.0, dtype=np.float32)
    w = max(1, int(bank.causal_window))

    for i, (arr, s) in enumerate(zip(u_list, s_list)):
        t_len = arr.shape[0]
        valid = np.ones((t_len,), dtype=bool)
        if t_len >= 1:
            valid[0] = False
        if bos_id is not None:
            for ti, tid in enumerate(s):
                if int(tid) == int(bos_id):
                    valid[ti] = False
        if not np.any(valid):
            continue
        start = max(0, t_len - w)
        win_valid = valid[start:t_len]
        if not np.any(win_valid):
            continue
        u_win = arr[start:t_len][win_valid]
        u_abtt = bank.abtt.transform_np(u_win, normalize=True)  # (W_v, d)
        # Continuous cosine similarity against canonical entity bank
        c_tok = u_abtt @ k_cont.T  # (W_v, N_ent)
        max_cos[i] = float(c_tok.max())
        # SimHash trailing-window max over valid tokens
        q_bits = (u_abtt @ bank.proj_mat >= 0.0).astype(np.float32) * 2.0 - 1.0
        sh_tok = (q_bits @ k_pm1.T) / float(bank.simhash_bits)  # (W_v, N_ent)
        sh_ent_max = sh_tok.max(axis=0)
        sim_mat[i] = sh_ent_max
        max_simhash[i] = float(sh_ent_max.max())

    return {
        "max_simhash": max_simhash,
        "max_cos": max_cos,
        "sim_matrix": sim_mat,
    }


@torch.no_grad()
def score_g_rel_prompts(
    model: nn.Module,
    tok: Any,
    gate: PreBandIngressGate,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
) -> np.ndarray:
    lg, _ = gate.score_prompts(model, tok, prompts, batch_size=batch_size, use_tau=False)
    return np.asarray(lg, dtype=np.float32)


@torch.no_grad()
def extract_probe_hidden_states(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 16,
) -> Dict[int, np.ndarray]:
    """Extract last-token residual states at `layer_indices` for drift diagnostics."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    l_uniq = sorted(set(int(li) for li in layer_indices))
    out: Dict[int, List[np.ndarray]] = {li: [] for li in l_uniq}
    for st in range(0, len(prompts), max(1, int(batch_size))):
        bp = list(prompts[st : st + max(1, int(batch_size))])
        seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(bp), mlen), dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        cap: Dict[int, torch.Tensor] = {}
        handles = []
        for li in l_uniq:
            def _hk(_m: Any, _i: Any, o: Any, idx: int = li) -> None:
                t = o[0] if isinstance(o, tuple) else o
                cap[idx] = t[:, -1, :].detach().float().cpu()
            handles.append(layers[li].register_forward_hook(_hk))
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        for li in l_uniq:
            out[li].append(cap[li].numpy())
    return {li: np.concatenate(v, axis=0) for li, v in out.items()}


def _mean_cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-8)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-8)
    return float(np.mean(np.sum(an * bn, axis=1)))


@torch.no_grad()
def compute_last_token_log_probs_and_bits(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    values: Sequence[str],
    *,
    batch_size: int = 16,
    capture_last_lp: bool = False,
) -> Dict[str, Any]:
    """Compute exact multi-token teacher-forced value NLL in bits (and optional last-token log_probs)."""
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    ln2 = math.log(2.0)
    bits_list: List[float] = []
    lp_rows: List[torch.Tensor] = []

    for st in range(0, len(prompts), max(1, int(batch_size))):
        bp = list(prompts[st : st + max(1, int(batch_size))])
        bv = list(values[st : st + max(1, int(batch_size))])
        p_seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
        v_seqs = [tok.encode(" " + v.strip(), add_special_tokens=False) for v in bv]
        full_seqs = [p + v for p, v in zip(p_seqs, v_seqs)]
        mlen = max(len(s) for s in full_seqs)
        in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(bp), mlen), dtype=torch.long)
        pads: List[int] = []
        for bi, s in enumerate(full_seqs):
            pad = mlen - len(s)
            pads.append(pad)
            in_ids[bi, pad:] = torch.tensor(s, dtype=torch.long)
            amask[bi, pad:] = 1
        logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False).logits.float()
        for bi, (p_s, v_s) in enumerate(zip(p_seqs, v_seqs)):
            p_len = len(p_s)
            v_len = len(v_s)
            if v_len == 0:
                bits_list.append(0.0)
            else:
                pos_start = pads[bi] + p_len - 1
                pos_end = pos_start + v_len
                lg_slice = logits[bi, pos_start:pos_end, :]
                tgt = torch.tensor(v_s, dtype=torch.long, device=logits.device)
                nll = F.cross_entropy(lg_slice, tgt, reduction="sum")
                bits_list.append(float(nll.item()) / ln2)
            if capture_last_lp:
                lp_pos = pads[bi] + p_len - 1
                lp_rows.append(F.log_softmax(logits[bi, lp_pos, :], dim=-1).cpu().to(torch.float16))

    out: Dict[str, Any] = {
        "bits_per_item": bits_list,
        "mean_bits": float(np.mean(bits_list)) if bits_list else 0.0,
    }
    if capture_last_lp:
        out["last_lp_fp16"] = torch.stack(lp_rows, dim=0) if lp_rows else torch.zeros((0, 0), dtype=torch.float16)
    return out


@torch.no_grad()
def compute_last_token_log_probs_only(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
) -> torch.Tensor:
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    rows: List[torch.Tensor] = []
    for st in range(0, len(prompts), max(1, int(batch_size))):
        bp = list(prompts[st : st + max(1, int(batch_size))])
        seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((len(bp), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(bp), mlen), dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        try:
            logits = model(
                input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False, logits_to_keep=1
            ).logits[:, -1, :].float()
        except TypeError:
            logits = model(
                input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False
            ).logits[:, -1, :].float()
        rows.append(F.log_softmax(logits, dim=-1).cpu().to(torch.float16))
    return torch.cat(rows, dim=0) if rows else torch.zeros((0, 0), dtype=torch.float16)


def _mean_kl_from_lp_fp16(lp_base_fp16: torch.Tensor, lp_patch_fp16: torch.Tensor) -> float:
    if lp_base_fp16.numel() == 0 or lp_patch_fp16.numel() == 0:
        return 0.0
    lb = lp_base_fp16.float()
    lp = lp_patch_fp16.float()
    pb = torch.exp(lb)
    kl = torch.sum(pb * (lb - lp), dim=-1).clamp_min(0.0)
    return float(kl.mean().item())


@torch.no_grad()
def compute_eval_mcq_topk(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    gold_values: Sequence[str],
    candidate_pool: Sequence[str],
    *,
    top_k: int = 8,
    batch_size: int = 16,
) -> Dict[str, float]:
    """Unbiased top-K first-token expansion + exact multi-token teacher-forced MCQ scoring (`MUST_FIX-7`)."""
    if not prompts or not candidate_pool:
        return {"mcq_acc_sum": 0.0, "mcq_acc_len_norm": 0.0}
    uniq_cands: List[str] = list(dict.fromkeys(str(v).strip() for v in candidate_pool if str(v).strip()))
    cand_toks = [tok.encode(" " + c, add_special_tokens=False) for c in uniq_cands]
    valid_idx = [i for i, t in enumerate(cand_toks) if len(t) > 0]
    uniq_cands = [uniq_cands[i] for i in valid_idx]
    cand_toks = [cand_toks[i] for i in valid_idx]
    first_tok_ids = torch.tensor([t[0] for t in cand_toks], dtype=torch.long)
    cand_norm = [normalize_answer(c) for c in uniq_cands]
    k_eff = min(int(top_k), len(uniq_cands))

    lp_prompts = compute_last_token_log_probs_only(model, tok, prompts, batch_size=batch_size).float()
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)

    # Collect (prompt_idx, cand_idx) pairs for top-K first-token candidates
    pairs_p: List[int] = []
    pairs_c: List[int] = []
    cands_per_p: List[List[int]] = []
    for i in range(len(prompts)):
        first_scores = lp_prompts[i, first_tok_ids]
        top_ci = torch.topk(first_scores, k=k_eff).indices.tolist()
        cands_per_p.append(top_ci)
        for ci in top_ci:
            pairs_p.append(i)
            pairs_c.append(ci)

    # Batch teacher-forced exact multi-token log-prob scoring
    p_seqs_cache = [tok.encode(p, add_special_tokens=True) for p in prompts]
    pair_sum = np.zeros((len(pairs_p),), dtype=np.float64)
    pair_ln = np.zeros((len(pairs_p),), dtype=np.float64)
    eval_bs = max(1, int(batch_size))
    for st in range(0, len(pairs_p), eval_bs):
        end = min(len(pairs_p), st + eval_bs)
        full_seqs = [p_seqs_cache[pairs_p[j]] + cand_toks[pairs_c[j]] for j in range(st, end)]
        mlen = max(len(s) for s in full_seqs)
        in_ids = torch.full((end - st, mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((end - st, mlen), dtype=torch.long)
        pads: List[int] = []
        for bi, s in enumerate(full_seqs):
            pad = mlen - len(s)
            pads.append(pad)
            in_ids[bi, pad:] = torch.tensor(s, dtype=torch.long)
            amask[bi, pad:] = 1
        logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False).logits.float()
        for bi in range(end - st):
            j = st + bi
            p_len = len(p_seqs_cache[pairs_p[j]])
            v_s = cand_toks[pairs_c[j]]
            pos0 = pads[bi] + p_len - 1
            lg_sl = logits[bi, pos0 : pos0 + len(v_s), :]
            tgt = torch.tensor(v_s, dtype=torch.long, device=logits.device)
            lp_sum = -float(F.cross_entropy(lg_sl, tgt, reduction="sum").item())
            pair_sum[j] = lp_sum
            pair_ln[j] = lp_sum / max(1, len(v_s))

    hits_sum = 0
    hits_ln = 0
    cursor = 0
    for i, top_ci in enumerate(cands_per_p):
        m = len(top_ci)
        ss = pair_sum[cursor : cursor + m]
        sl = pair_ln[cursor : cursor + m]
        cursor += m
        gold_n = normalize_answer(gold_values[i])
        best_s = cand_norm[top_ci[int(np.argmax(ss))]]
        best_l = cand_norm[top_ci[int(np.argmax(sl))]]
        if best_s == gold_n:
            hits_sum += 1
        if best_l == gold_n:
            hits_ln += 1

    n_tot = max(1, len(prompts))
    return {
        "mcq_acc_sum": round(hits_sum / float(n_tot), 4),
        "mcq_acc_len_norm": round(hits_ln / float(n_tot), 4),
    }


# ---------------------------------------------------------------------------
# 1-Pass Dual-Tap Streaming Hook Engine & Causal Parity Verification
# ---------------------------------------------------------------------------

@contextmanager
def _live_causal_dual_tap_hooks(
    model: nn.Module,
    cartridge: DBCartridge,
    gate: PreBandIngressGate,
    bank: StreamingKeyBank,
    input_ids_t: torch.Tensor,
    attention_mask_t: Optional[torch.Tensor],
    bos_id: Optional[int],
    *,
    latch_from_last_token: bool = False,
    capture_scores: Optional[Dict[str, torch.Tensor]] = None,
) -> Iterator[None]:
    """Attach strictly causal 1-pass `g_rel * s_key` binary-gated cartridge hooks.

    Assumes `bank.l_key < gate.layers[0] < min(cartridge.layers)`.
    When `latch_from_last_token=True`, broadcasts the last valid token's decision
    across the prompt (for turn-latched QA parity verification).
    """
    layers = get_transformer_layers(model)
    l_key = int(bank.l_key)
    l_rel = int(gate.layers[0])
    min_w = min(int(li) for li in cartridge.layers)
    assert l_key < min_w and l_rel < min_w, f"Non-causal tap order: l_key={l_key}, l_rel={l_rel}, min_write={min_w}"

    valid_mask_cpu = build_key_valid_mask(input_ids_t.detach().cpu(), attention_mask_t.detach().cpu() if attention_mask_t is not None else None, bos_id)
    state: Dict[str, torch.Tensor] = {}
    handles: List[Any] = []

    def _key_pre(_m: Any, inp: Tuple[Any, ...]) -> None:
        u = inp[0].detach()
        vm = valid_mask_cpu.to(device=u.device)
        s_t, _ = bank.score_key_tensor(u, valid_mask=vm, use_tau=False)
        state["s_key"] = s_t
        if capture_scores is not None:
            capture_scores["s_key"] = s_t.detach().float().cpu()
            capture_scores["u_key"] = u.detach().float().cpu()

    def _rel_post(_m: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        am = attention_mask_t.to(device=h.device) if attention_mask_t is not None else None
        g_t, _ = gate.score_hidden_tensor(h.detach(), attention_mask=am, use_tau=False)
        s_t = state["s_key"].to(device=g_t.device)
        if g_t.ndim == 1:
            g_t = g_t.unsqueeze(1).expand_as(s_t)
        gamma = ((g_t >= float(gate.tau_g_logit)) & (s_t >= float(bank.tau_key))).to(torch.float32)
        if latch_from_last_token:
            gamma_end = gamma[:, -1:].expand_as(gamma)
            state["gamma"] = gamma_end
        else:
            state["gamma"] = gamma
        if capture_scores is not None:
            capture_scores["g_rel"] = g_t.detach().float().cpu()
            capture_scores["h_rel"] = h.detach().float().cpu()
            capture_scores["gamma"] = state["gamma"].detach().float().cpu()

    handles.append(layers[l_key].mlp.register_forward_pre_hook(_key_pre))
    handles.append(layers[l_rel].register_forward_hook(_rel_post))

    for li, pr, delta in cartridge.iter_proj_deltas():
        mod = getattr(layers[li].mlp, pr)
        D = torch.as_tensor(delta, dtype=torch.float32, device=mod.weight.device)

        def _delta_hk(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor, D_t: torch.Tensor = D) -> torch.Tensor:
            a = inp[0].float()
            d_out = a @ D_t.T
            g_m = state["gamma"].to(device=d_out.device, dtype=torch.float32)
            if g_m.shape[1] != d_out.shape[1]:
                g_m = g_m[:, -d_out.shape[1] :]
            return out + (d_out * g_m.unsqueeze(-1)).to(out.dtype)

        handles.append(mod.register_forward_hook(_delta_hk))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def verify_live_1pass_latch_and_causality(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    gate: PreBandIngressGate,
    bank: StreamingKeyBank,
    probe_prompts: Sequence[str],
) -> Dict[str, float]:
    """Verify exact 1-pass latched parity against bare/mounted reference + `max_abs_causal_u_diff == 0.0`."""
    dev = get_model_device(model)
    bos_id = getattr(tok, "bos_token_id", None)
    layers = get_transformer_layers(model)
    n_ok = 0
    max_logit_diff = 0.0
    max_u_diff = 0.0

    for p in probe_prompts:
        ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
        am = torch.ones_like(ids)

        # Bare reference
        bare_cap: Dict[str, torch.Tensor] = {}
        hb1 = layers[bank.l_key].mlp.register_forward_pre_hook(lambda _m, inp: bare_cap.__setitem__("u", inp[0].detach().float().cpu()))
        hb2 = layers[gate.layers[0]].register_forward_hook(lambda _m, _i, out: bare_cap.__setitem__("h", (out[0] if isinstance(out, tuple) else out).detach().float().cpu()))
        try:
            bare_lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float().cpu()
        finally:
            hb1.remove()
            hb2.remove()

        # Mounted reference
        h_mnt, _ = _build_parallel_delta_hooks(model, cartridge)
        try:
            mnt_lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float().cpu()
        finally:
            for h in h_mnt:
                h.remove()

        # Live 1-pass latched hook
        cap: Dict[str, torch.Tensor] = {}
        with _live_causal_dual_tap_hooks(
            model, cartridge, gate, bank, ids, am, bos_id, latch_from_last_token=True, capture_scores=cap
        ):
            live_lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float().cpu()

        g_end = float(cap["gamma"][0, -1].item())
        ref_lg = mnt_lg if g_end >= 0.5 else bare_lg
        ld = float((live_lg - ref_lg).abs().max().item())
        ud = float((cap["u_key"] - bare_cap["u"]).abs().max().item())
        hd = float((cap["h_rel"] - bare_cap["h"]).abs().max().item())
        max_logit_diff = max(max_logit_diff, ld)
        max_u_diff = max(max_u_diff, ud, hd)
        if ld <= 1e-3:
            n_ok += 1

    return {
        "live_1pass_latch_parity": round(n_ok / max(1, len(probe_prompts)), 4),
        "max_abs_latch_logit_diff": float(max_logit_diff),
        "max_abs_causal_u_diff": float(max_u_diff),
        "n_probes": len(probe_prompts),
    }


@torch.no_grad()
def evaluate_prose_streaming_live(
    model: nn.Module,
    tok: Any,
    passages: Sequence[str],
    bare_lp_list: Sequence[torch.Tensor],
    cartridge: Optional[DBCartridge],
    gate: PreBandIngressGate,
    bank: StreamingKeyBank,
    *,
    max_len: int = 256,
    mode: str = "gated",  # "bare" | "ungated" | "gated"
) -> Dict[str, Any]:
    """Compute live per-token causal `L_eval` PPL, delta-KL vs bare Core, and `t >= 1` prose FPRs."""
    dev = get_model_device(model)
    bos_id = getattr(tok, "bos_token_id", None)
    nll_sum = 0.0
    tok_cnt = 0
    kl_sum = 0.0
    kl_cnt = 0
    g_fp_tok = 0
    c_fp_tok = 0
    elig_tok = 0
    g_fp_pass = 0
    c_fp_pass = 0
    new_lp_list: List[torch.Tensor] = []

    for idx, txt in enumerate(passages):
        ids = tok.encode(str(txt), return_tensors="pt", add_special_tokens=True)[:, :max_len].to(dev)
        if ids.shape[1] < 2:
            if mode == "bare":
                new_lp_list.append(torch.zeros((0, 0), dtype=torch.float16))
            continue
        am = torch.ones_like(ids)
        cap: Dict[str, torch.Tensor] = {}

        if mode == "bare":
            logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, :-1, :].float()
        elif mode == "ungated":
            assert cartridge is not None
            h_mnt, _ = _build_parallel_delta_hooks(model, cartridge)
            try:
                logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, :-1, :].float()
            finally:
                for h in h_mnt:
                    h.remove()
        else:
            assert cartridge is not None
            with _live_causal_dual_tap_hooks(
                model, cartridge, gate, bank, ids, am, bos_id, latch_from_last_token=False, capture_scores=cap
            ):
                logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, :-1, :].float()

        targets = ids[:, 1:]
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += float(nll.item())
        tok_cnt += int(targets.numel())

        lp = F.log_softmax(logits[0], dim=-1)
        if mode == "bare":
            new_lp_list.append(lp.cpu().to(torch.float16))
        elif idx < len(bare_lp_list) and bare_lp_list[idx].numel() > 0:
            lb = bare_lp_list[idx].to(device=lp.device, dtype=torch.float32)
            pb = torch.exp(lb)
            kl_sum += float(torch.sum(pb * (lb - lp), dim=-1).clamp_min(0.0).sum().item())
            kl_cnt += int(lp.shape[0])

        if mode == "gated" and "g_rel" in cap and "s_key" in cap:
            g_v = cap["g_rel"][0]
            s_v = cap["s_key"][0]
            t_len = int(g_v.shape[0])
            if t_len >= 2:
                g_sub = (g_v[1:] >= float(gate.tau_g_logit)).numpy()
                s_sub = (s_v[1:] >= float(bank.tau_key)).numpy()
                c_sub = g_sub & s_sub
                elig_tok += int(len(g_sub))
                g_fp_tok += int(np.sum(g_sub))
                c_fp_tok += int(np.sum(c_sub))
                if bool(np.any(g_sub)):
                    g_fp_pass += 1
                if bool(np.any(c_sub)):
                    c_fp_pass += 1

    ppl = math.exp(min(20.0, nll_sum / max(1, tok_cnt)))
    delta_kl = kl_sum / max(1, kl_cnt) if kl_cnt > 0 else 0.0
    n_pass = max(1, len(passages))
    return {
        "ppl": float(ppl),
        "total_tokens": int(tok_cnt),
        "delta_kl": float(delta_kl),
        "lp_list": new_lp_list,
        "g_rel_prose_fpr": float(g_fp_tok / max(1, elig_tok)) if mode == "gated" else 0.0,
        "combined_prose_fpr": float(c_fp_tok / max(1, elig_tok)) if mode == "gated" else 0.0,
        "g_rel_prose_fpr_passage": float(g_fp_pass / n_pass) if mode == "gated" else 0.0,
        "combined_prose_fpr_passage": float(c_fp_pass / n_pass) if mode == "gated" else 0.0,
    }


@torch.no_grad()
def _extract_prose_score_arrays_t1plus(
    model: nn.Module,
    tok: Any,
    passages: Sequence[str],
    gate: PreBandIngressGate,
    bank: StreamingKeyBank,
    *,
    max_len: int = 256,
) -> Dict[str, np.ndarray]:
    """Extract `t >= 1` `g_rel` and `s_key` scores across `L_eval` (for AUROC and fast `thresh_recal`)."""
    dev = get_model_device(model)
    layers = get_transformer_layers(model)
    bos_id = getattr(tok, "bos_token_id", None)
    g_all: List[np.ndarray] = []
    s_all: List[np.ndarray] = []
    for txt in passages:
        ids = tok.encode(str(txt), return_tensors="pt", add_special_tokens=True)[:, :max_len].to(dev)
        if ids.shape[1] < 2:
            continue
        am = torch.ones_like(ids)
        vm = build_key_valid_mask(ids.cpu(), am.cpu(), bos_id).to(dev)
        cap: Dict[str, torch.Tensor] = {}

        def _kp(_m: Any, inp: Tuple[Any, ...]) -> None:
            s_t, _ = bank.score_key_tensor(inp[0].detach(), valid_mask=vm, use_tau=False)
            cap["s"] = s_t[0, 1:].detach().float().cpu()

        def _rp(_m: Any, _i: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            g_t, _ = gate.score_hidden_tensor(h.detach(), attention_mask=am, use_tau=False)
            if g_t.ndim == 1:
                g_t = g_t.unsqueeze(1).expand(1, ids.shape[1])
            cap["g"] = g_t[0, 1:].detach().float().cpu()

        h1 = layers[int(bank.l_key)].mlp.register_forward_pre_hook(_kp)
        h2 = layers[int(gate.layers[0])].register_forward_hook(_rp)
        try:
            _ = model(input_ids=ids, attention_mask=am, use_cache=False)
        finally:
            h1.remove()
            h2.remove()
        g_all.append(cap["g"].numpy())
        s_all.append(cap["s"].numpy())
    return {
        "g_rel": np.concatenate(g_all, axis=0) if g_all else np.zeros((0,), dtype=np.float32),
        "s_key": np.concatenate(s_all, axis=0) if s_all else np.zeros((0,), dtype=np.float32),
    }


# ---------------------------------------------------------------------------
# Gate Arm Evaluation
# ---------------------------------------------------------------------------

def _evaluate_gate_arm(
    arm_name: str,
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    gate: PreBandIngressGate,
    bank: StreamingKeyBank,
    tau_g: float,
    tau_k: float,
    bare_tier: Dict[str, Any],
    ungated: Dict[str, Any],
    splits: Dict[str, Any],
    *,
    batch_size: int = 16,
    cached_scores: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Evaluate a gate arm (`zero_shot` | `thresh_recal` | `gate_recal`). Returns (json_metrics, raw_arrays)."""
    gate_eval = roundtrip_slda_gate_fp16(gate)
    bank_eval = roundtrip_key_bank_fp16(bank)
    gate_eval.tau_g_logit = float(np.float32(tau_g))
    bank_eval.tau_key = float(np.float32(tau_k))

    if cached_scores is None:
        g_in = score_g_rel_prompts(model, tok, gate_eval, splits["eval_ps"], batch_size=batch_size)
        g_p5 = score_g_rel_prompts(model, tok, gate_eval, splits["pool5_ps"], batch_size=batch_size)
        g_ood = score_g_rel_prompts(model, tok, gate_eval, splits["ood_ps"], batch_size=batch_size)
        g_old = score_g_rel_prompts(model, tok, gate_eval, splits["old_ps"], batch_size=batch_size)
        g_alias = score_g_rel_prompts(model, tok, gate_eval, splits["alias_ps"], batch_size=batch_size)
        k_in = extract_key_diagnostics(model, tok, bank_eval, splits["in_db_entities"], splits["eval_ps"], batch_size=batch_size)
        k_p5 = extract_key_diagnostics(model, tok, bank_eval, splits["in_db_entities"], splits["pool5_ps"], batch_size=batch_size)
        k_ood = extract_key_diagnostics(model, tok, bank_eval, splits["in_db_entities"], splits["ood_ps"], batch_size=batch_size)
        k_old = extract_key_diagnostics(model, tok, bank_eval, splits["in_db_entities"], splits["old_ps"], batch_size=batch_size)
        k_alias = extract_key_diagnostics(model, tok, bank_eval, splits["in_db_entities"], splits["alias_ps"], batch_size=batch_size)
        pr_tok = _extract_prose_score_arrays_t1plus(model, tok, splits["l_eval_texts"], gate_eval, bank_eval)
        cached_scores = {
            "g_in": g_in, "g_p5": g_p5, "g_ood": g_ood, "g_old": g_old, "g_alias": g_alias,
            "k_in": k_in, "k_p5": k_p5, "k_ood": k_ood, "k_old": k_old, "k_alias": k_alias,
            "pr_tok": pr_tok,
        }

    g_in = cached_scores["g_in"]
    g_p5 = cached_scores["g_p5"]
    g_ood = cached_scores["g_ood"]
    g_old = cached_scores["g_old"]
    g_alias = cached_scores["g_alias"]
    k_in = cached_scores["k_in"]
    k_p5 = cached_scores["k_p5"]
    k_ood = cached_scores["k_ood"]
    k_old = cached_scores["k_old"]
    k_alias = cached_scores["k_alias"]
    pr_tok = cached_scores["pr_tok"]

    s_in = k_in["max_simhash"]
    s_p5 = k_p5["max_simhash"]
    s_ood = k_ood["max_simhash"]
    s_old = k_old["max_simhash"]
    s_alias = k_alias["max_simhash"]

    # Continuous cosine sanity assertions (MUST_FIX-7)
    mean_max_cos_in = float(np.mean(k_in["max_cos"])) if len(k_in["max_cos"]) else 0.0
    max_raw_cos_in = float(np.max(k_in["max_cos"])) if len(k_in["max_cos"]) else 0.0
    mean_max_cos_ood = float(np.mean(k_ood["max_cos"])) if len(k_ood["max_cos"]) else 0.0
    assert math.isfinite(mean_max_cos_in) and math.isfinite(max_raw_cos_in), (
        f"[{arm_name}] Non-finite ABTT-3 cosines: mean={mean_max_cos_in}, max={max_raw_cos_in}"
    )
    assert mean_max_cos_in < 0.9999, f"[{arm_name}] Collapsed ABTT-3 keys: mean_max_cos_in={mean_max_cos_in}"
    if max_raw_cos_in >= 0.99999:
        print(f"  [warn][{arm_name}] High single-pair raw cosine max_raw_cos_in={max_raw_cos_in:.6f} (possible identical final token in fp16).", flush=True)

    # AUROCs: g_rel evaluated on IN vs POOL5 (unstored relations); s_key evaluated on IN vs OOD (unstored entities)
    y_pool5 = np.concatenate([np.ones(len(g_in)), np.zeros(len(g_p5))])
    pool5_auroc = _safe_auroc(y_pool5, np.concatenate([g_in, g_p5]))
    y_ood = np.concatenate([np.ones(len(g_in)), np.zeros(len(g_ood))])
    ood_key_auroc = _safe_auroc(y_ood, np.concatenate([s_in, s_ood]))
    ood_g_rel_auroc = _safe_auroc(y_ood, np.concatenate([g_in, g_ood]))
    y_old = np.concatenate([np.ones(len(g_in)), np.zeros(len(g_old))])
    old_key_auroc = _safe_auroc(y_old, np.concatenate([s_in, s_old]))
    y_pr = np.concatenate([np.ones(len(g_in)), np.zeros(len(pr_tok["g_rel"]))])
    g_rel_prose_auroc = _safe_auroc(y_pr, np.concatenate([g_in, pr_tok["g_rel"]])) if len(pr_tok["g_rel"]) else 0.5

    # Binary decisions
    gp_in = g_in >= float(tau_g)
    gp_p5 = g_p5 >= float(tau_g)
    gp_ood = g_ood >= float(tau_g)
    gp_old = g_old >= float(tau_g)
    gp_alias = g_alias >= float(tau_g)
    kp_in = s_in >= float(tau_k)
    kp_p5 = s_p5 >= float(tau_k)
    kp_ood = s_ood >= float(tau_k)
    kp_old = s_old >= float(tau_k)
    kp_alias = s_alias >= float(tau_k)
    cp_in = gp_in & kp_in
    cp_p5 = gp_p5 & kp_p5
    cp_ood = gp_ood & kp_ood
    cp_old = gp_old & kp_old
    cp_alias = gp_alias & kp_alias

    # Tie-neutral shard routing on IN_DB eval queries
    shard = compute_shard_routing_metrics(k_in["sim_matrix"], splits["eval_ent_indices"], tau_k, is_hamming=True)

    # Exact binary-latched gated QA (verified by live_1pass_latch_parity == 1.0)
    gated_eval_hits = [int(ungated["eval_hits"][i] if cp_in[i] else bare_tier["eval_hits"][i]) for i in range(len(cp_in))]
    orders = splits["eval_orders"]
    rel_idx = [i for i, o in enumerate(orders) if o == "rel_first"]
    ent_idx = [i for i, o in enumerate(orders) if o == "ent_first"]
    gated_alias_hits = [int(ungated["alias_hits"][i] if cp_alias[i] else bare_tier["alias_hits"][i]) for i in range(len(cp_alias))]
    gated_old_hits = [int(ungated["old_hits"][i] if cp_old[i] else bare_tier["old_hits"][i]) for i in range(len(cp_old))]
    gated_old_em = float(np.mean(gated_old_hits)) if gated_old_hits else 0.0
    old_ret_valid = bool(bare_tier["bare_old_world_em"] >= 0.05)
    gated_old_ret = round(gated_old_em / bare_tier["bare_old_world_em"], 4) if old_ret_valid else None

    # Live per-token causal L_eval streaming pass (never approximated!)
    prose_live = evaluate_prose_streaming_live(
        model, tok, splits["l_eval_texts"], bare_tier["bare_prose_lp"], cartridge, gate_eval, bank_eval, mode="gated"
    )
    l_ppl_ratio_gated = float(prose_live["ppl"] / max(bare_tier["bare_l_eval_ppl"], 1e-8))

    # Separate g_rel_prose_fpr and combined_prose_fpr (MUST_FIX-1)
    metrics = {
        "arm": arm_name,
        "tau_g_logit": round(float(tau_g), 6),
        "tau_key": round(float(tau_k), 6),
        "pool5_auroc": round(pool5_auroc, 4),
        "ood_g_rel_auroc": round(ood_g_rel_auroc, 4),
        "g_rel_prose_auroc": round(g_rel_prose_auroc, 4),
        "g_rel_prose_fpr": round(float(prose_live["g_rel_prose_fpr"]), 5),
        "g_rel_prose_fpr_passage": round(float(prose_live["g_rel_prose_fpr_passage"]), 4),
        "g_rel_in_pass_rate": round(float(np.mean(gp_in)) if len(gp_in) else 0.0, 4),
        "pool5_block_rate": round(float(np.mean(~gp_p5)) if len(gp_p5) else 0.0, 4),
        "g_rel_ood_block_rate": round(float(np.mean(~gp_ood)) if len(gp_ood) else 0.0, 4),
        "g_rel_old_block_rate": round(float(np.mean(~gp_old)) if len(gp_old) else 0.0, 4),
        "ood_key_auroc": round(ood_key_auroc, 4),
        "old_key_auroc": round(old_key_auroc, 4),
        "key_in_pass_rate": round(float(np.mean(kp_in)) if len(kp_in) else 0.0, 4),
        "key_ood_block_rate": round(float(np.mean(~kp_ood)) if len(kp_ood) else 0.0, 4),
        "key_old_block_rate": round(float(np.mean(~kp_old)) if len(kp_old) else 0.0, 4),
        "mean_max_simhash_in": round(float(np.mean(s_in)) if len(s_in) else 0.0, 4),
        "mean_max_simhash_ood": round(float(np.mean(s_ood)) if len(s_ood) else 0.0, 4),
        "mean_max_cos_in": round(mean_max_cos_in, 4),
        "mean_max_cos_ood": round(mean_max_cos_ood, 4),
        "max_raw_cos_in": round(max_raw_cos_in, 5),
        **shard,
        "combined_in_pass_rate": round(float(np.mean(cp_in)) if len(cp_in) else 0.0, 4),
        "combined_pool5_block_rate": round(float(np.mean(~cp_p5)) if len(cp_p5) else 0.0, 4),
        "combined_ood_abstain_rate": round(float(np.mean(~cp_ood)) if len(cp_ood) else 0.0, 4),
        "combined_old_world_block_rate": round(float(np.mean(~cp_old)) if len(cp_old) else 0.0, 4),
        "combined_prose_fpr": round(float(prose_live["combined_prose_fpr"]), 5),
        "combined_prose_fpr_passage": round(float(prose_live["combined_prose_fpr_passage"]), 4),
        "gated_eval_em": round(float(np.mean(gated_eval_hits)) if gated_eval_hits else 0.0, 4),
        "gated_eval_em_rel_first": round(float(np.mean([gated_eval_hits[i] for i in rel_idx])) if rel_idx else 0.0, 4),
        "gated_eval_em_ent_first": round(float(np.mean([gated_eval_hits[i] for i in ent_idx])) if ent_idx else 0.0, 4),
        "gated_alias_em": round(float(np.mean(gated_alias_hits)) if gated_alias_hits else 0.0, 4),
        "gated_old_em": round(gated_old_em, 4),
        "gated_old_ret": gated_old_ret,
        "gated_old_ret_valid": old_ret_valid,
        "L_ppl_gated": round(float(prose_live["ppl"]), 4),
        "L_ppl_ratio_gated": round(l_ppl_ratio_gated, 5),
        "delta_kl_prose_gated": round(float(prose_live["delta_kl"]), 6),
    }
    raw = {
        "g_in": g_in,
        "g_p5": g_p5,
        "s_in": s_in,
        "s_ood": s_ood,
        "gated_eval_hits": gated_eval_hits,
        "cached_scores": cached_scores,
    }
    return metrics, raw


# ---------------------------------------------------------------------------
# Bare Tier Eval + A16 Parity Check
# ---------------------------------------------------------------------------

def _evaluate_bare_tier(
    model: nn.Module,
    tok: Any,
    splits: Dict[str, Any],
    *,
    fp16_bare_ref: Optional[Dict[str, Any]],
    l_key: int,
    l_rel: int,
    max_db_layer: int,
    batch_size: int,
    gen_batch_size: int,
) -> Dict[str, Any]:
    eval_gens = greedy_generate_batch(model, tok, splits["eval_ps"], max_new_tokens=16, batch_size=gen_batch_size)
    eval_hits = [int(exact_match_norm(g, v)) for g, v in zip(eval_gens, splits["eval_vs"])]
    alias_gens = greedy_generate_batch(model, tok, splits["alias_ps"], max_new_tokens=16, batch_size=gen_batch_size)
    alias_hits = [int(exact_match_norm(g, v)) for g, v in zip(alias_gens, splits["alias_vs"])]
    old_gens = greedy_generate_batch(model, tok, splits["old_ps"], max_new_tokens=16, batch_size=gen_batch_size)
    old_hits = [int(_exact_match_sym(g, v)) for g, v in zip(old_gens, splits["old_vs"])]

    bits_res = compute_last_token_log_probs_and_bits(model, tok, splits["eval_ps"], splits["eval_vs"], batch_size=batch_size, capture_last_lp=False)
    old_lp = compute_last_token_log_probs_only(model, tok, splits["old_ps"], batch_size=batch_size)
    mcq = compute_eval_mcq_topk(model, tok, splits["eval_ps"], splits["eval_vs"], splits["cand_pool"], top_k=8, batch_size=batch_size)

    # Dummy gate/bank unused in mode='bare'
    dummy_gate = PreBandIngressGate(layers=[l_rel], include_post_tap=False)
    prose_bare = evaluate_prose_streaming_live(
        model, tok, splits["l_eval_texts"], [], None, dummy_gate, None, mode="bare"  # type: ignore[arg-type]
    )
    probe_h = extract_probe_hidden_states(model, tok, splits["drift_probes"], [l_key, l_rel, max_db_layer], batch_size=batch_size)
    if fp16_bare_ref is None:
        h_cos = {f"L{li}": 1.0 for li in (l_key, l_rel, max_db_layer)}
        ppl_ratio = 1.0
    else:
        h_cos = {
            f"L{li}": round(_mean_cosine_sim(probe_h[li], fp16_bare_ref["probe_h"][li]), 5)
            for li in (l_key, l_rel, max_db_layer)
        }
        ppl_ratio = float(prose_bare["ppl"] / max(fp16_bare_ref["bare_l_eval_ppl"], 1e-8))

    return {
        "eval_hits": eval_hits,
        "alias_hits": alias_hits,
        "old_hits": old_hits,
        "bare_eval_em": round(float(np.mean(eval_hits)) if eval_hits else 0.0, 4),
        "bare_alias_em": round(float(np.mean(alias_hits)) if alias_hits else 0.0, 4),
        "bare_old_world_em": round(float(np.mean(old_hits)) if old_hits else 0.0, 4),
        "bare_eval_bits": round(float(bits_res["mean_bits"]), 4),
        "bare_eval_mcq_sum": mcq["mcq_acc_sum"],
        "bare_eval_mcq_len_norm": mcq["mcq_acc_len_norm"],
        "bare_l_eval_ppl": round(float(prose_bare["ppl"]), 4),
        "bare_l_eval_ppl_ratio_vs_fp16": round(ppl_ratio, 5),
        "bare_prose_lp": prose_bare["lp_list"],
        "bare_old_world_lp": old_lp,
        "probe_h": probe_h,
        "hidden_cos_vs_fp16": h_cos,
    }


def _run_a16_prefill_parity(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    gate: PreBandIngressGate,
    bank: StreamingKeyBank,
    splits: Dict[str, Any],
    *,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Prefill-only A16-simulated check casting transformer block outputs through `fp16 -> fp32`."""
    layers = get_transformer_layers(model)

    def _cast_a16(_m: nn.Module, _inp: Any, out: Any) -> Any:
        if isinstance(out, tuple):
            return (out[0].to(torch.float16).to(out[0].dtype),) + out[1:]
        return out.to(torch.float16).to(out.dtype)

    handles = [ly.register_forward_hook(_cast_a16) for ly in layers]
    try:
        bare_bits = compute_last_token_log_probs_and_bits(model, tok, splits["eval_ps"], splits["eval_vs"], batch_size=batch_size)["mean_bits"]
        h_mnt, _ = _build_parallel_delta_hooks(model, cartridge)
        try:
            mnt_bits = compute_last_token_log_probs_and_bits(model, tok, splits["eval_ps"], splits["eval_vs"], batch_size=batch_size)["mean_bits"]
            mcq = compute_eval_mcq_topk(model, tok, splits["eval_ps"], splits["eval_vs"], splits["cand_pool"], top_k=8, batch_size=batch_size)
        finally:
            for h in h_mnt:
                h.remove()
        g_in = score_g_rel_prompts(model, tok, gate, splits["eval_ps"], batch_size=batch_size)
        g_ood = score_g_rel_prompts(model, tok, gate, splits["ood_ps"], batch_size=batch_size)
        k_in = extract_key_diagnostics(model, tok, bank, splits["in_db_entities"], splits["eval_ps"], batch_size=batch_size)["max_simhash"]
        k_ood = extract_key_diagnostics(model, tok, bank, splits["in_db_entities"], splits["ood_ps"], batch_size=batch_size)["max_simhash"]
        y = np.concatenate([np.ones(len(g_in)), np.zeros(len(g_ood))])
        return {
            "eval_bits_gain": round(float(bare_bits - mnt_bits), 4),
            "eval_mcq_sum": mcq["mcq_acc_sum"],
            "eval_mcq_len_norm": mcq["mcq_acc_len_norm"],
            "pool5_auroc": round(_safe_auroc(y, np.concatenate([g_in, g_ood])), 4),
            "ood_key_auroc": round(_safe_auroc(y, np.concatenate([k_in, k_ood])), 4),
        }
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Statistics & Pre-Registered Verdicts (`MUST_FIX-1`, `SHOULD_FIX-2`)
# ---------------------------------------------------------------------------

def _mean_field(entries: Sequence[Dict[str, Any]], key: str) -> float:
    vals = [float(e[key]) for e in entries if e.get(key) is not None]
    return float(np.mean(vals)) if vals else 0.0


def _compute_stats(
    tiers_data: Dict[str, Any],
    raw_by_tier_seed: Dict[str, Dict[int, Dict[str, Any]]],
    seeds: Sequence[int],
    splits: Dict[str, Any],
) -> Dict[str, Any]:
    """Per-seed exact two-sided McNemar + seed-averaged per-entity paired bootstrap (zero pooling)."""
    vs_fp16: Dict[str, Any] = {}
    paired: Dict[str, Any] = {}

    def _compare(tier_a: str, tier_b: str, arm: str = "zero_shot") -> Optional[Dict[str, Any]]:
        if tier_a not in raw_by_tier_seed or tier_b not in raw_by_tier_seed:
            return None
        common = [s for s in seeds if s in raw_by_tier_seed[tier_a] and s in raw_by_tier_seed[tier_b]]
        if not common:
            return None
        mc_ungated: Dict[str, Any] = {}
        mc_gated: Dict[str, Any] = {}
        for s in common:
            ra = raw_by_tier_seed[tier_a][s]
            rb = raw_by_tier_seed[tier_b][s]
            mc_ungated[str(s)] = mcnemar_exact_pvalue(ra["eval_hits"], rb["eval_hits"])
            mc_gated[str(s)] = mcnemar_exact_pvalue(ra[arm]["gated_eval_hits"], rb[arm]["gated_eval_hits"])

        # Seed-averaged scores per item before entity-clustered bootstrap (no pseudo-replication!)
        g_in_a = np.mean([raw_by_tier_seed[tier_a][s][arm]["g_in"] for s in common], axis=0)
        g_in_b = np.mean([raw_by_tier_seed[tier_b][s][arm]["g_in"] for s in common], axis=0)
        g_p5_a = np.mean([raw_by_tier_seed[tier_a][s][arm]["g_p5"] for s in common], axis=0)
        g_p5_b = np.mean([raw_by_tier_seed[tier_b][s][arm]["g_p5"] for s in common], axis=0)
        s_in_a = np.mean([raw_by_tier_seed[tier_a][s][arm]["s_in"] for s in common], axis=0)
        s_in_b = np.mean([raw_by_tier_seed[tier_b][s][arm]["s_in"] for s in common], axis=0)
        s_ood_a = np.mean([raw_by_tier_seed[tier_a][s][arm]["s_ood"] for s in common], axis=0)
        s_ood_b = np.mean([raw_by_tier_seed[tier_b][s][arm]["s_ood"] for s in common], axis=0)

        boot_pool5 = entity_cluster_bootstrap_auroc_diff(
            g_in_a, g_in_b, splits["eval_ents"], g_p5_a, g_p5_b, splits["pool5_ents"], n_boot=2000, seed=7
        )
        boot_key = entity_cluster_bootstrap_auroc_diff(
            s_in_a, s_in_b, splits["eval_ents"], s_ood_a, s_ood_b, splits["ood_ents"], n_boot=2000, seed=19
        )
        return {
            "a": tier_a,
            "b": tier_b,
            "arm": arm,
            "seeds": list(common),
            "mcnemar_ungated_per_seed": mc_ungated,
            "mcnemar_gated_per_seed": mc_gated,
            "bootstrap_pool5_auroc_diff": boot_pool5,
            "bootstrap_ood_key_auroc_diff": boot_key,
        }

    for tname in tiers_data.keys():
        if tname == "fp16_base":
            continue
        cmp = _compare(tname, "fp16_base", arm="zero_shot")
        if cmp is not None:
            vs_fp16[tname] = cmp

    for ta, tb in PAIRED_COMPARISONS:
        cmp = _compare(ta, tb, arm="zero_shot")
        if cmp is not None:
            paired[f"{ta}_vs_{tb}"] = cmp

    return {"vs_fp16_base": vs_fp16, "paired_comparisons": paired}


def _check_tier_go(
    tier_summary: Dict[str, Any],
    fp16_summary: Dict[str, Any],
    tier_seeds: Sequence[Dict[str, Any]],
    fp16_seeds_by_id: Dict[int, Dict[str, Any]],
    arm: str,
) -> Dict[str, Any]:
    fp_arm = fp16_summary["arms"]["zero_shot"]
    t_arm = tier_summary["arms"][arm]
    ung_ok = tier_summary["ungated_eval_em"] >= 0.90 * fp16_summary["ungated_eval_em"]
    gat_ok = t_arm["gated_eval_em"] >= 0.90 * fp_arm["gated_eval_em"]
    p5_auroc_ok = t_arm["pool5_auroc"] >= 0.95
    key_auroc_ok = t_arm["ood_key_auroc"] >= 0.95
    p5_blk_ok = t_arm["pool5_block_rate"] >= fp_arm["pool5_block_rate"] - 0.05
    comb_ood_ok = t_arm["combined_ood_abstain_rate"] >= max(0.85, fp_arm["combined_ood_abstain_rate"] - 0.05)
    comb_fpr_ok = t_arm["combined_prose_fpr"] <= 0.02
    grel_fpr_ok = t_arm["g_rel_prose_fpr"] <= fp_arm["g_rel_prose_fpr"] + 0.02

    n_low_seeds = 0
    for se in tier_seeds:
        sid = int(se["seed"])
        fp_g = fp16_seeds_by_id[sid]["zero_shot"]["gated_eval_em"] if sid in fp16_seeds_by_id else fp_arm["gated_eval_em"]
        if se[arm]["gated_eval_em"] < 0.85 * fp_g:
            n_low_seeds += 1
    seed_floor_ok = (n_low_seeds == 0)

    passed = all([ung_ok, gat_ok, p5_auroc_ok, key_auroc_ok, p5_blk_ok, comb_ood_ok, comb_fpr_ok, grel_fpr_ok, seed_floor_ok])
    return {
        "passed": bool(passed),
        "ungated_em_ok": bool(ung_ok),
        "gated_em_ok": bool(gat_ok),
        "pool5_auroc_ok": bool(p5_auroc_ok),
        "ood_key_auroc_ok": bool(key_auroc_ok),
        "pool5_block_ok": bool(p5_blk_ok),
        "combined_ood_abstain_ok": bool(comb_ood_ok),
        "combined_prose_fpr_ok": bool(comb_fpr_ok),
        "g_rel_prose_fpr_ok": bool(grel_fpr_ok),
        "n_seeds_below_85pct_fp16": int(n_low_seeds),
        "seed_floor_ok": bool(seed_floor_ok),
    }


def _compute_tier_summaries(tiers_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    summaries: Dict[str, Dict[str, Any]] = {}
    for tname, tentry in tiers_data.items():
        seed_list = list(tentry.get("seeds", {}).values())
        if not seed_list:
            continue
        arms_sum: Dict[str, Any] = {}
        for arm in ("zero_shot", "thresh_recal", "gate_recal"):
            a_rows = [s[arm] for s in seed_list if arm in s]
            if not a_rows:
                continue
            keys = (
                "pool5_auroc", "g_rel_prose_auroc", "g_rel_prose_fpr", "g_rel_in_pass_rate",
                "pool5_block_rate", "ood_key_auroc", "old_key_auroc", "key_in_pass_rate",
                "key_ood_block_rate", "shard_top1_acc", "routed_shard_acc",
                "combined_in_pass_rate", "combined_ood_abstain_rate", "combined_prose_fpr",
                "gated_eval_em", "gated_eval_em_rel_first", "gated_eval_em_ent_first",
                "gated_alias_em", "gated_old_em", "L_ppl_ratio_gated", "delta_kl_prose_gated",
            )
            arms_sum[arm] = {k: round(_mean_field(a_rows, k), 5) for k in keys}
        summaries[tname] = {
            "linear_bpw": tentry["quant_meta"]["linear_bpw"],
            "total_model_bpw": tentry["quant_meta"]["total_model_bpw"],
            "n_seeds": len(seed_list),
            "ungated_eval_em": round(_mean_field(seed_list, "eval_em"), 4),
            "ungated_alias_em": round(_mean_field(seed_list, "alias_em"), 4),
            "eval_bits_gain": round(_mean_field(seed_list, "eval_bits_gain"), 4),
            "eval_mcq_sum": round(_mean_field(seed_list, "eval_mcq_sum"), 4),
            "eval_mcq_len_norm": round(_mean_field(seed_list, "eval_mcq_len_norm"), 4),
            "L_ppl_ratio_ungated": round(_mean_field(seed_list, "L_ppl_ratio_ungated"), 5),
            "arms": arms_sum,
        }
    return summaries


def _compute_verdicts(
    tiers_data: Dict[str, Any],
    summaries: Dict[str, Dict[str, Any]],
    stats: Dict[str, Any],
    model_id: str,
    n_seeds: int,
) -> Dict[str, Any]:
    if "fp16_base" not in summaries:
        return {"status": "incomplete_no_fp16_base"}
    fp_sum = summaries["fp16_base"]
    fp_seeds_by_id = {int(k): v for k, v in tiers_data["fp16_base"]["seeds"].items()}

    go_checks: Dict[str, Dict[str, Any]] = {}
    for tname, tsum in summaries.items():
        if tname == "fp16_base":
            continue
        s_list = list(tiers_data[tname]["seeds"].values())
        go_checks[tname] = {
            arm: _check_tier_go(tsum, fp_sum, s_list, fp_seeds_by_id, arm)
            for arm in ("zero_shot", "thresh_recal", "gate_recal")
            if arm in tsum["arms"]
        }

    h1a_tiers = [t for t, ts in summaries.items() if t != "fp16_base" and ts["linear_bpw"] <= 4.2 and go_checks[t].get("zero_shot", {}).get("passed")]
    h1b_zs_tiers = [t for t, ts in summaries.items() if t != "fp16_base" and ts["linear_bpw"] < 4.0 and go_checks[t].get("zero_shot", {}).get("passed")]
    h1b_rc_tiers = [t for t, ts in summaries.items() if t != "fp16_base" and ts["linear_bpw"] < 4.0 and go_checks[t].get("gate_recal", {}).get("passed")]

    # H2 falsifier a: uniform_w4 matches gsq_mixed_w4 within <= 0.02 across EM, pool5_auroc, ood_key_auroc
    h2_fa = None
    if "uniform_w4" in summaries and "gsq_mixed_w4" in summaries:
        u4, g4 = summaries["uniform_w4"], summaries["gsq_mixed_w4"]
        h2_fa = bool(
            abs(u4["ungated_eval_em"] - g4["ungated_eval_em"]) <= 0.02
            and abs(u4["arms"]["zero_shot"]["pool5_auroc"] - g4["arms"]["zero_shot"]["pool5_auroc"]) <= 0.02
            and abs(u4["arms"]["zero_shot"]["ood_key_auroc"] - g4["arms"]["zero_shot"]["ood_key_auroc"]) <= 0.02
        )

    # H2 mixed beats uniform W3 (>= +0.03 gain or sig. recovery vs <= bpw uniform control)
    h2_mixed_w3 = False
    for tm, tu in (("gsq_w6_w3", "uniform_w3"), ("gsq_plus_tap_w6_w3", "uniform_w4"), ("gsq_mixed_w3", "uniform_w3")):
        if tm in summaries and tu in summaries:
            dm = summaries[tm]["arms"]["zero_shot"]["gated_eval_em"] - summaries[tu]["arms"]["zero_shot"]["gated_eval_em"]
            dp = summaries[tm]["arms"]["zero_shot"]["pool5_auroc"] - summaries[tu]["arms"]["zero_shot"]["pool5_auroc"]
            dk = summaries[tm]["arms"]["zero_shot"]["ood_key_auroc"] - summaries[tu]["arms"]["zero_shot"]["ood_key_auroc"]
            if max(dm, dp, dk) >= 0.03:
                h2_mixed_w3 = True

    # H2 iso-bpw position matters: tap_protect_w3 / write_band_protect_w3 vs late_protect_w3
    h2_iso_pos = None
    if "late_protect_w3" in summaries:
        lp = summaries["late_protect_w3"]
        hits = []
        for cand in ("tap_protect_w3", "write_band_protect_w3"):
            if cand in summaries:
                c = summaries[cand]
                gain = max(
                    c["arms"]["zero_shot"]["gated_eval_em"] - lp["arms"]["zero_shot"]["gated_eval_em"],
                    c["arms"]["zero_shot"]["pool5_auroc"] - lp["arms"]["zero_shot"]["pool5_auroc"],
                    c["arms"]["zero_shot"]["ood_key_auroc"] - lp["arms"]["zero_shot"]["ood_key_auroc"],
                )
                hits.append(gain >= 0.03)
        h2_iso_pos = bool(any(hits)) if hits else None

    # Falsifier b: payload incompatible even under gsq_plus_tap_w3 + gate_recal
    falsifier_b = None
    if "gsq_plus_tap_w3" in summaries and "gate_recal" in summaries["gsq_plus_tap_w3"]["arms"]:
        falsifier_b = bool(summaries["gsq_plus_tap_w3"]["arms"]["gate_recal"]["gated_eval_em"] < 0.60 * fp_sum["arms"]["zero_shot"]["gated_eval_em"])

    if n_seeds == 1:
        caveat = "1-seed exploratory/cross-family result (no multi-seed variance estimate)."
    elif n_seeds == 2:
        caveat = "2-seed secondary result (explicitly weaker than 3-seed primary bar)."
    else:
        caveat = f"{n_seeds}-seed result."

    return {
        "model": model_id,
        "n_seeds": int(n_seeds),
        "seed_caveat": caveat,
        "H1a_go_zero_shot_4bit": bool(h1a_tiers),
        "H1a_passing_tiers": h1a_tiers,
        "H1b_go_zero_shot_sub4bit": bool(h1b_zs_tiers),
        "H1b_zero_shot_passing_tiers": h1b_zs_tiers,
        "H1b_go_recal_sub4bit": bool(h1b_rc_tiers),
        "H1b_recal_passing_tiers": h1b_rc_tiers,
        "H2_falsifier_a_uniform_w4_sufficient": h2_fa,
        "H2_mixed_beats_uniform_w3": bool(h2_mixed_w3),
        "H2_iso_bpw_position_matters": h2_iso_pos,
        "falsifier_b_payload_incompatible": falsifier_b,
        "tier_go_checks": go_checks,
    }


# ---------------------------------------------------------------------------
# Cartridge Compile / Cache Loader
# ---------------------------------------------------------------------------

def _compile_or_load_fp16_cartridge(
    model: nn.Module,
    tok: Any,
    model_id: str,
    dtype_str: str,
    attn_impl: str,
    band_name: str,
    db_layers: Sequence[int],
    recipe: Any,
    atomic_facts: Sequence[Any],
    anchor_texts: Sequence[str],
    ood_sil_p: Sequence[str],
    ood_sil_e: Sequence[str],
    seed: int,
    snapshot_sha: str,
    cache_dir: Path,
    is_smoke: bool,
    pilot_train_steps: Optional[int],
) -> Tuple[DBCartridge, Dict[str, Any]]:
    fname, sha8 = _compute_cache_key(
        model_id, dtype_str, attn_impl, band_name, recipe.record(), seed,
        db_layers, len(atomic_facts), snapshot_sha, is_smoke, pilot_train_steps,
    )
    cache_path = cache_dir / fname
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        cart = reconstruct_cartridge_from_fp16_factors(payload["fp16_factors"])
        meta = dict(payload["train_meta"])
        meta["cache_hit"] = True
        meta["cache_path"] = str(cache_path)
        print(f"[cache hit] s={seed} bytes={meta['cartridge_fp16_bytes']} eff_r={meta['effective_rank_mean']:.3f} <- {cache_path}", flush=True)
        return cart, meta

    t0 = time.monotonic()
    rec_s = recipe.with_overrides(seed=int(seed))
    raw_cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        atomic_facts,
        db_layers=list(db_layers),
        anchor_texts=anchor_texts,
        name=f"exp29_{_model_slug(model_id)}_{band_name}_s{seed}",
        store_k_train=False,
        **rec_s.build_kwargs(build_value_masked_kl_mlp_db),
        **rec_s.ood_kwargs(ood_sil_p, ood_sil_e),
    )
    train_sec = round(time.monotonic() - t0, 2)
    nan_skips = int(raw_cart.metadata.get("nan_grad_skips", 0))
    assert nan_skips == 0, f"Training produced nan_grad_skips={nan_skips} on seed={seed}"

    fp16_payload = factorize_cartridge_fp16(raw_cart, rank=int(rec_s.rank))
    cart = reconstruct_cartridge_from_fp16_factors(fp16_payload)
    meta = {
        "seed": int(seed),
        "cache_key": fname,
        "cache_sha8": sha8,
        "cache_hit": False,
        "cache_path": str(cache_path),
        "steps_run": int(raw_cart.metadata.get("steps_run", 0)),
        "nan_grad_skips": nan_skips,
        "cartridge_fp16_params": int(fp16_payload["cartridge_fp16_params"]),
        "cartridge_fp16_bytes": int(fp16_payload["cartridge_fp16_bytes"]),
        "effective_rank_mean": round(float(fp16_payload["effective_rank_mean"]), 4),
        "train_sec": train_sec,
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"fp16_factors": fp16_payload, "train_meta": meta}, cache_path)
    print(f"[trained] s={seed} steps={meta['steps_run']} bytes={meta['cartridge_fp16_bytes']} eff_r={meta['effective_rank_mean']:.3f} wall={train_sec}s -> {cache_path}", flush=True)
    return cart, meta


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main() -> None:
    ap = make_exp_parser(
        description="Experiment 29: Precision-Portable Cartridges on Quantized Cores (GSQ-RCO)",
        default_recipe="canonical",
        default_out="reports/exp29_quantized_cores.json",
    )
    ap.set_defaults(dtype="auto")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="Seed list (default: [args.seed or 7])")
    ap.add_argument("--attn-impl", default="auto", choices=["auto", "eager", "sdpa"], help="Attention implementation")
    ap.add_argument("--tiers", nargs="+", default=["all"], help="Tier names to evaluate or 'all'")
    ap.add_argument("--cache-dir", type=Path, default=Path("/mnt/storage/tadej/reasoning-core-cache/exp29"))
    ap.add_argument("--smoke-train-steps", type=int, default=None, help="Optional pilot train-step cap (works with or without --smoke; isolated cache key)")
    ap.add_argument("--run-a16-parity", action="store_true", help="Run prefill-only A16 parity check on fp16_base & uniform_w3")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out checkpoint JSON")
    ap.add_argument("--snapshot", type=Path, default=None)
    ap.add_argument("--ood-pool", type=Path, default=None)
    args = ap.parse_args()

    t_start = time.monotonic()
    target_device = configure_cpu_env(device=args.device)
    dtype_str = _resolve_runtime_dtype(args.dtype, args.model, target_device)
    attn_impl = _resolve_attn_impl(args.attn_impl, args.model, dtype_str, target_device)
    args.dtype = dtype_str

    base_recipe = resolve_recipe(args)
    seeds = [int(s) for s in (args.seeds if args.seeds else [args.seed if args.seed is not None else base_recipe.seed])]
    args.seed = seeds[0]

    pilot_steps: Optional[int] = (
        int(args.smoke_train_steps)
        if args.smoke_train_steps is not None
        else (2 if args.smoke else None)
    )
    eff_mb = _runtime_micro_batch_size(base_recipe.micro_batch_size, args.model, dtype_str, args.smoke)
    if args.smoke:
        eff_recipe = base_recipe.with_overrides(
            epochs=1,
            min_steps=int(pilot_steps or 2),
            batch_size=min(int(base_recipe.batch_size), 8),
            micro_batch_size=eff_mb,
        )
    elif pilot_steps is not None:
        eff_recipe = base_recipe.with_overrides(
            epochs=1,
            min_steps=int(pilot_steps),
            micro_batch_size=eff_mb,
        )
    else:
        eff_recipe = base_recipe.with_overrides(micro_batch_size=eff_mb)

    # Larger eval batch on >=20 GB CUDA GPUs (e.g., L4 24GB / A100) for fast MCQ/scoring
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if (target_device.startswith("cuda") and torch.cuda.is_available()) else 0.0
    if args.smoke:
        eval_bs, gen_bs = 4, 4
    elif vram_gb >= 20.0:
        eval_bs, gen_bs = 32, 64
    elif "3b" in args.model.lower():
        eval_bs, gen_bs = 8, 16
    else:
        eval_bs, gen_bs = 16, 32
    quant_label = f"W{{b}}A16 ({dtype_str}+{attn_impl})" if dtype_str == "float16" else f"W{{b}}A32-compute (fp16-grid weights, {dtype_str}+{attn_impl})"

    # Load & audit datasets
    snap_path = _resolve_data_file(args.snapshot, "wikidata_exp17_snapshot.json")
    pool_path = _resolve_data_file(args.ood_pool, "wikidata_exp22_ood_silence_pool.json")
    snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    assert snapshot["sha256"] == EXPECTED_SNAPSHOT_SHA256, f"Snapshot SHA mismatch: {snapshot['sha256']}"
    lt_pool = json.loads(pool_path.read_text(encoding="utf-8"))
    assert lt_pool["source_snapshot_sha256"] == snapshot["sha256"]

    bench = build_all_benchmarks()
    audit_4f = audit_four_frame_disjointness(snapshot, bench)
    audit_ood = audit_ood_silence_zero_overlap(
        snapshot, lt_pool["ood_silence_entities"], check_substrings=True, check_rare_tokens=True
    )

    n_in = smoke_limit(len(snapshot["in_db_entities"]), args, cap=3)
    n_cal_null = smoke_limit(len(snapshot["cal_null_entities"]), args, cap=3)
    n_ood = smoke_limit(len(snapshot["ood_entities"]), args, cap=3)
    n_old = smoke_limit(len(snapshot["old_world_popular"]), args, cap=3)
    n_sil = smoke_limit(len(lt_pool["ood_silence_entities"]), args, cap=6)

    sub_snap = dict(snapshot)
    sub_snap["in_db_entities"] = snapshot["in_db_entities"][:n_in]
    sub_snap["cal_null_entities"] = snapshot["cal_null_entities"][:n_cal_null]
    sub_snap["ood_entities"] = snapshot["ood_entities"][:n_ood]
    sub_snap["old_world_popular"] = snapshot["old_world_popular"][:n_old]
    ood_sil_ents = lt_pool["ood_silence_entities"][:n_sil]

    domain_to_rels = build_domain_to_rels(snapshot)
    in_facts = flatten_facts(sub_snap["in_db_entities"])
    if args.smoke:
        # Cap to 6 facts across 3 entities for fast CPU smoke
        seen_per_e: Dict[str, int] = defaultdict(int)
        kept = []
        for f in in_facts:
            if seen_per_e[f["entity"]] < 2:
                kept.append(f)
                seen_per_e[f["entity"]] += 1
        in_facts = kept[:6]

    ent_to_idx = {str(e["label"]): i for i, e in enumerate(sub_snap["in_db_entities"])}
    atomic_facts = build_atomic_facts_from_records(in_facts, train_frames=FOUR_FRAMES)
    anchor_texts = [str(x) for x in bench["L_cal"][: smoke_limit(len(bench["L_cal"]), args, cap=4)]] + [
        it.prompt for it in bench["R_cal"][: smoke_limit(len(bench["R_cal"]), args, cap=4)]
    ]
    l_cal_texts = [str(x) for x in bench["L_cal"][: smoke_limit(len(bench["L_cal"]), args, cap=4)]]
    l_eval_texts = [str(x) for x in bench["L_eval"][: smoke_limit(len(bench["L_eval"]), args, cap=2)]]
    ood_sil_p, ood_sil_e = build_ood_silence_prompts(ood_sil_ents, domain_to_rels, frames=FOUR_FRAMES)

    # Prompts & gold labels
    eval_ps, eval_vs, eval_ents, eval_orders, eval_ent_indices = [], [], [], [], []
    for f in in_facts:
        for fi, qp in enumerate(f["eval_qas"]):
            eval_ps.append(qp)
            eval_vs.append(str(f["value"]))
            eval_ents.append(str(f["entity"]))
            eval_orders.append(DEFAULT_EVAL_FRAMES[fi % len(DEFAULT_EVAL_FRAMES)][0])
            eval_ent_indices.append(ent_to_idx[str(f["entity"])])

    in_ent_set = {str(e["label"]) for e in sub_snap["in_db_entities"]}
    alias_items = [it for it in snapshot.get("wiki_alias_items", []) if str(it.get("entity", "")) in in_ent_set]
    alias_items = alias_items[: smoke_limit(len(alias_items), args, cap=3)]
    alias_ps = [str(it["prompt"]) for it in alias_items]
    alias_vs = [str(it["value"]) for it in alias_items]

    old_facts = flatten_facts(sub_snap["old_world_popular"])
    if args.smoke:
        old_facts = old_facts[:4]
    old_ps = [qp for f in old_facts for qp in f["eval_qas"][:1]]
    old_vs = [str(f["value"]) for f in old_facts for _ in f["eval_qas"][:1]]

    ood_ps, ood_ents, _ood_rels, _ood_orders = build_ood_eval_prompts(sub_snap["ood_entities"], domain_to_rels, DEFAULT_EVAL_FRAMES)
    if args.smoke:
        ood_ps = ood_ps[:6]
        ood_ents = ood_ents[:6]

    slda_pos_ps, slda_pos_rels, slda_pos_tids, slda_neg_ps, slda_neg_rels, slda_neg_tids = _build_slda_relation_cal(
        sub_snap, is_smoke=args.smoke
    )
    cal_in_ps = [qp for f in in_facts for qp in f["cal_qas"]]
    cal_null_ps, _cn_e, _cn_r, _cn_o = build_ood_eval_prompts(sub_snap["cal_null_entities"], domain_to_rels, DEFAULT_CAL_FRAMES)

    pool5_items = list(snapshot.get("pool5_queries", []))
    if args.smoke:
        pool5_items = pool5_items[:6]
    pool5_ps = [str(it["prompt"]) for it in pool5_items]
    pool5_ents = [str(it["entity"]) for it in pool5_items]

    audit_cal = audit_cal_disjointness(
        sub_snap, bench, slda_pos_ps, slda_neg_ps, cal_in_ps, cal_null_ps, l_cal_texts,
        eval_ps, pool5_ps, ood_ps, old_ps, l_eval_texts, ood_sil_ents,
    )

    cand_pool = sorted({str(f["value"]).strip() for f in flatten_facts(snapshot["in_db_entities"]) if str(f["value"]).strip()})
    if args.smoke:
        cand_pool = sorted({str(v).strip() for v in eval_vs} | set(cand_pool[:10]))

    splits: Dict[str, Any] = {
        "in_db_entities": sub_snap["in_db_entities"],
        "eval_ps": eval_ps,
        "eval_vs": eval_vs,
        "eval_ents": eval_ents,
        "eval_orders": eval_orders,
        "eval_ent_indices": np.asarray(eval_ent_indices, dtype=np.int64),
        "alias_ps": alias_ps,
        "alias_vs": alias_vs,
        "old_ps": old_ps,
        "old_vs": old_vs,
        "pool5_ps": pool5_ps,
        "pool5_ents": pool5_ents,
        "ood_ps": ood_ps,
        "ood_ents": ood_ents,
        "slda_pos_ps": slda_pos_ps,
        "slda_pos_rels": slda_pos_rels,
        "slda_pos_tids": slda_pos_tids,
        "slda_neg_ps": slda_neg_ps,
        "slda_neg_rels": slda_neg_rels,
        "slda_neg_tids": slda_neg_tids,
        "cal_in_ps": cal_in_ps,
        "cal_null_ps": cal_null_ps,
        "l_cal_texts": l_cal_texts,
        "l_eval_texts": l_eval_texts,
        "cand_pool": cand_pool,
        "drift_probes": eval_ps[: (4 if args.smoke else 48)],
        "latch_probes": (eval_ps[:6] + pool5_ps[:6] + ood_ps[:6] + old_ps[:6] + l_eval_texts[:6])[: (8 if args.smoke else 24)],
        "restore_probes": (eval_ps[:4] + ood_ps[:2] + l_eval_texts[:2])[:8],
    }

    # Load model & normalize uniformly to FP16 grid
    print(f"[load] {args.model} dtype={dtype_str} attn={attn_impl} device={target_device}", flush=True)
    model, tok = load_model_and_tokenizer(args.model, dtype=dtype_str, device=target_device, attn_implementation=attn_impl)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    fp16_norm_info = normalize_model_to_fp16_grid(model)
    snap: CoreFP16Snapshot = snapshot_core_fp16_weights(model)
    num_layers = snap.num_layers
    band_name = "early_mid"
    db_layers = resolve_depth_bands(args.model, num_layers)[band_name]
    l_rel = max(0, int(min(db_layers)) - 1)
    l_key = 1
    max_db_layer = max(db_layers)
    print(
        f"[grid] num_layers={num_layers} db_layers={db_layers} l_key={l_key} l_rel={l_rel} "
        f"tie_word_embeddings={snap.tie_word_embeddings} shared_ptr={snap.shared_embed_lm_head_ptr}",
        flush=True,
    )

    all_tier_specs = build_exp29_tier_specs(num_layers, l_key, l_rel, db_layers, include_sym=True)
    spec_by_name = {t.name: t for t in all_tier_specs}
    if args.tiers == ["all"]:
        active_names = ["fp16_base", "uniform_w4", "gsq_mixed_w3"] if args.smoke else [t.name for t in all_tier_specs]
    else:
        active_names = list(dict.fromkeys(["fp16_base"] + list(args.tiers))) if "fp16_base" not in args.tiers else list(args.tiers)
    active_specs: List[TierSpec] = [spec_by_name[n] for n in active_names]

    # Resume checkpoint
    ckpt = load_checkpoint_json(args.out, skip_existing=bool(args.resume or args.skip_existing)) if args.out else {}
    result: Dict[str, Any] = ckpt if ckpt else make_result_header(
        "exp29_quantized_cores",
        args,
        extra={
            "quant_label": quant_label,
            "attn_impl": attn_impl,
            "seeds": seeds,
            "band": band_name,
            "db_layers": db_layers,
            "l_key": l_key,
            "l_rel": l_rel,
            "fp16_grid_norm": fp16_norm_info,
            "effective_recipe": eff_recipe.record(),
            "audits": {
                "four_frame_disjointness": {"all_clean": bool(audit_4f["all_clean"])},
                "ood_silence_zero_overlap": {"all_clean": bool(audit_ood["all_clean"]), "n_entities": len(ood_sil_ents)},
                "cal_disjointness": audit_cal,
            },
            "cartridges": {},
            "gate_bytes": {},
            "tiers": {},
            "a16_parity": {},
            "stats": {},
            "tier_summaries": {},
            "verdicts": {},
        },
    )
    result.setdefault("tiers", {})
    result.setdefault("cartridges", {})
    result.setdefault("gate_bytes", {})
    result.setdefault("a16_parity", {})

    # Phase 1: Compile/load low-rank FP16 cartridges + fit FP16-roundtripped Gates on FP16 Core
    cartridges: Dict[int, DBCartridge] = {}
    fp16_gates: Dict[int, PreBandIngressGate] = {}
    fp16_banks: Dict[int, StreamingKeyBank] = {}

    for seed in seeds:
        cart, cmeta = _compile_or_load_fp16_cartridge(
            model, tok, args.model, dtype_str, attn_impl, band_name, db_layers,
            eff_recipe, atomic_facts, anchor_texts, ood_sil_p, ood_sil_e,
            seed, snapshot["sha256"], args.cache_dir, args.smoke, pilot_steps,
        )
        cartridges[seed] = cart
        result["cartridges"][str(seed)] = cmeta

        raw_gate = fit_slda_preband_ingress_gate(
            model,
            tok,
            splits["slda_pos_ps"],
            splits["slda_pos_rels"],
            splits["slda_neg_ps"],
            splits["slda_neg_rels"],
            db_layers,
            cal_stored_template_ids=splits["slda_pos_tids"],
            cal_unstored_template_ids=splits["slda_neg_tids"],
            pooling="causal_multiscale",
            causal_windows=(8, 12, 16),
            cal_prose_texts=splits["l_cal_texts"],
            multi_context_cal=True,
            seed=seed,
            batch_size=eval_bs,
            max_rank=32,
        )
        raw_bank = build_streaming_key_bank(
            model,
            tok,
            splits["in_db_entities"],
            splits["cal_in_ps"],
            splits["cal_null_ps"],
            splits["l_cal_texts"],
            l_key=l_key,
            mode="simhash_1layer_256bit",
            causal_window=12,
            batch_size=eval_bs,
        )
        gate_fp16 = roundtrip_slda_gate_fp16(raw_gate)
        bank_fp16 = roundtrip_key_bank_fp16(raw_bank)
        assert bank_fp16.pos0_excluded is True, "StreamingKeyBank must exclude pos=0!"
        fp16_gates[seed] = gate_fp16
        fp16_banks[seed] = bank_fp16
        result["gate_bytes"][str(seed)] = gate_and_router_bytes(gate_fp16, bank_fp16)

    # Phase 2: Outer loop over tiers, inner loop over seeds (`SHOULD_FIX-1`)
    fp16_bare_ref: Optional[Dict[str, Any]] = None
    fp16_zero_shot_scores: Dict[int, Dict[str, Any]] = {}
    raw_by_tier_seed: Dict[str, Dict[int, Dict[str, Any]]] = defaultdict(dict)
    dev = get_model_device(model)
    dummy_gate_bare = PreBandIngressGate(layers=[l_rel], include_post_tap=False)

    for tier_spec in active_specs:
        tname = tier_spec.name
        t_tier0 = time.monotonic()
        quant_meta = apply_quantization_tier(model, snap, tier_spec)
        assert quant_meta["protected_tensors_bit_identical"] is True, f"Protected tensor mutated in tier {tname}!"
        print(
            f"\n[tier] {tname} lin_bpw={quant_meta['linear_bpw']:.3f} tot_bpw={quant_meta['total_model_bpw']:.3f} "
            f"err_all={quant_meta['weight_rel_l2_err_all']:.4f} protected=OK",
            flush=True,
        )

        # Bare Core metrics cached once per (model, tier)
        bare_tier = _evaluate_bare_tier(
            model, tok, splits, fp16_bare_ref=fp16_bare_ref,
            l_key=l_key, l_rel=l_rel, max_db_layer=max_db_layer,
            batch_size=eval_bs, gen_batch_size=gen_bs,
        )
        if tname == "fp16_base":
            fp16_bare_ref = bare_tier

        tier_entry = result["tiers"].setdefault(tname, {"quant_meta": quant_meta, "bare_core": {}, "seeds": {}})
        tier_entry["quant_meta"] = quant_meta
        tier_entry["bare_core"] = {
            k: bare_tier[k]
            for k in (
                "bare_eval_em", "bare_alias_em", "bare_old_world_em", "bare_eval_bits",
                "bare_eval_mcq_sum", "bare_eval_mcq_len_norm",
                "bare_l_eval_ppl", "bare_l_eval_ppl_ratio_vs_fp16", "hidden_cos_vs_fp16",
            )
        }

        # Pre-compute quantized bare logits on 8 restore probes
        restore_refs: List[torch.Tensor] = []
        with torch.no_grad():
            for rp in splits["restore_probes"]:
                r_ids = tok.encode(rp, return_tensors="pt", add_special_tokens=True).to(dev)
                restore_refs.append(model(input_ids=r_ids, use_cache=False).logits.detach().cpu())

        # Optional prefill-only A16 parity check on fp16_base & uniform_w3 (first seed)
        if args.run_a16_parity and tname in ("fp16_base", "uniform_w3"):
            s0 = seeds[0]
            result["a16_parity"][tname] = _run_a16_prefill_parity(
                model, tok, cartridges[s0], fp16_gates[s0], fp16_banks[s0], splits, batch_size=eval_bs
            )

        for seed in seeds:
            if args.resume and str(seed) in tier_entry.get("seeds", {}):
                print(f"  [resume skip] {tname}/s{seed}", flush=True)
                continue

            cart = cartridges[seed]
            fp_gate = fp16_gates[seed]
            fp_bank = fp16_banks[seed]

            # Ungated payload evaluation
            h_mnt, _ = _build_parallel_delta_hooks(model, cart)
            try:
                eval_gens = greedy_generate_batch(model, tok, splits["eval_ps"], max_new_tokens=16, batch_size=gen_bs)
                alias_gens = greedy_generate_batch(model, tok, splits["alias_ps"], max_new_tokens=16, batch_size=gen_bs)
                old_gens = greedy_generate_batch(model, tok, splits["old_ps"], max_new_tokens=16, batch_size=gen_bs)
                bits_u = compute_last_token_log_probs_and_bits(model, tok, splits["eval_ps"], splits["eval_vs"], batch_size=eval_bs)
                mcq_u = compute_eval_mcq_topk(model, tok, splits["eval_ps"], splits["eval_vs"], splits["cand_pool"], top_k=8, batch_size=eval_bs)
                old_lp_u = compute_last_token_log_probs_only(model, tok, splits["old_ps"], batch_size=eval_bs)
                prose_u = evaluate_prose_streaming_live(
                    model, tok, splits["l_eval_texts"], bare_tier["bare_prose_lp"], cart, dummy_gate_bare, fp_bank, mode="ungated"
                )
            finally:
                for h in h_mnt:
                    h.remove()

            # Exact restore check across 8 probes
            max_restore_diff = 0.0
            for rp, r_ref in zip(splits["restore_probes"], restore_refs):
                max_restore_diff = max(max_restore_diff, measure_restore_diff(model, tok, rp, r_ref))
            assert max_restore_diff == 0.0, f"Non-zero restore diff on {tname}/s{seed}: {max_restore_diff}"

            eval_hits = [int(exact_match_norm(g, v)) for g, v in zip(eval_gens, splits["eval_vs"])]
            alias_hits = [int(exact_match_norm(g, v)) for g, v in zip(alias_gens, splits["alias_vs"])]
            old_hits = [int(_exact_match_sym(g, v)) for g, v in zip(old_gens, splits["old_vs"])]
            orders = splits["eval_orders"]
            rel_idx = [i for i, o in enumerate(orders) if o == "rel_first"]
            ent_idx = [i for i, o in enumerate(orders) if o == "ent_first"]
            old_em_u = float(np.mean(old_hits)) if old_hits else 0.0
            old_ret_valid = bool(bare_tier["bare_old_world_em"] >= 0.05)
            old_ret_u = round(old_em_u / bare_tier["bare_old_world_em"], 4) if old_ret_valid else None
            old_dkl_u = _mean_kl_from_lp_fp16(bare_tier["bare_old_world_lp"], old_lp_u)

            ungated_info = {
                "eval_hits": eval_hits,
                "alias_hits": alias_hits,
                "old_hits": old_hits,
            }

            # 1-pass latch parity & causal invariance check
            parity = verify_live_1pass_latch_and_causality(model, tok, cart, fp_gate, fp_bank, splits["latch_probes"])
            assert parity["live_1pass_latch_parity"] == 1.0, f"Latch parity failed on {tname}/s{seed}: {parity}"
            assert parity["max_abs_causal_u_diff"] == 0.0, f"Causal u diff failed on {tname}/s{seed}: {parity}"

            # Arm 1: zero_shot (frozen FP16 Gate & Bank)
            zs_metrics, zs_raw = _evaluate_gate_arm(
                "zero_shot", model, tok, cart, fp_gate, fp_bank,
                fp_gate.tau_g_logit, fp_bank.tau_key,
                bare_tier, ungated_info, splits, batch_size=eval_bs,
            )
            if tname == "fp16_base":
                fp16_zero_shot_scores[seed] = zs_raw["cached_scores"]
            elif seed in fp16_zero_shot_scores and max(l_key, l_rel) in tier_spec.protect_layers and all(
                li in tier_spec.protect_layers for li in range(max(l_key, l_rel) + 1)
            ):
                dg = float(np.max(np.abs(zs_raw["g_in"] - fp16_zero_shot_scores[seed]["g_in"]))) if len(zs_raw["g_in"]) else 0.0
                dk = float(np.max(np.abs(zs_raw["s_in"] - fp16_zero_shot_scores[seed]["s_in"]))) if len(zs_raw["s_in"]) else 0.0
                assert dg == 0.0 and dk == 0.0, f"Tap-protected tier {tname} drifted gate scores: dg={dg}, dk={dk}"
                zs_metrics["tap_protect_max_abs_score_diff"] = 0.0

            # Arm 2: thresh_recal (re-tune ONLY 2 scalars on quantized Core CAL)
            cal_g_pos = score_g_rel_prompts(model, tok, fp_gate, splits["slda_pos_ps"], batch_size=eval_bs)
            cal_g_neg = score_g_rel_prompts(model, tok, fp_gate, splits["slda_neg_ps"], batch_size=eval_bs)
            cal_k_pos = extract_key_diagnostics(model, tok, fp_bank, splits["in_db_entities"], splits["cal_in_ps"], batch_size=eval_bs)["max_simhash"]
            cal_k_neg = extract_key_diagnostics(model, tok, fp_bank, splits["in_db_entities"], splits["cal_null_ps"], batch_size=eval_bs)["max_simhash"]
            tau_g_rc = _pick_youden_tau(cal_g_pos, cal_g_neg, min_tpr=0.85)
            tau_k_rc = _pick_youden_tau(cal_k_pos, cal_k_neg, min_tpr=0.90)
            tr_metrics, tr_raw = _evaluate_gate_arm(
                "thresh_recal", model, tok, cart, fp_gate, fp_bank,
                tau_g_rc, tau_k_rc,
                bare_tier, ungated_info, splits, batch_size=eval_bs,
                cached_scores=zs_raw["cached_scores"],
            )

            # Arm 3: gate_recal (refit slda_k32 + simhash_1layer_256bit on quantized Core CAL)
            if tname == "fp16_base":
                gr_metrics = dict(zs_metrics)
                gr_metrics["arm"] = "gate_recal"
                gr_raw = zs_raw
            else:
                rg = fit_slda_preband_ingress_gate(
                    model, tok,
                    splits["slda_pos_ps"], splits["slda_pos_rels"],
                    splits["slda_neg_ps"], splits["slda_neg_rels"],
                    db_layers,
                    cal_stored_template_ids=splits["slda_pos_tids"],
                    cal_unstored_template_ids=splits["slda_neg_tids"],
                    pooling="causal_multiscale",
                    causal_windows=(8, 12, 16),
                    cal_prose_texts=splits["l_cal_texts"],
                    multi_context_cal=True,
                    seed=seed,
                    batch_size=eval_bs,
                    max_rank=32,
                )
                rb = build_streaming_key_bank(
                    model, tok,
                    splits["in_db_entities"], splits["cal_in_ps"], splits["cal_null_ps"], splits["l_cal_texts"],
                    l_key=l_key, mode="simhash_1layer_256bit", causal_window=12, batch_size=eval_bs,
                )
                gr_gate = roundtrip_slda_gate_fp16(rg)
                gr_bank = roundtrip_key_bank_fp16(rb)
                gr_metrics, gr_raw = _evaluate_gate_arm(
                    "gate_recal", model, tok, cart, gr_gate, gr_bank,
                    gr_gate.tau_g_logit, gr_bank.tau_key,
                    bare_tier, ungated_info, splits, batch_size=eval_bs,
                )

            seed_rec = {
                "seed": int(seed),
                "max_abs_restore_diff": float(max_restore_diff),
                "protected_tensors_bit_identical": True,
                "skip_pos0": True,
                **parity,
                "eval_em": round(float(np.mean(eval_hits)) if eval_hits else 0.0, 4),
                "eval_em_rel_first": round(float(np.mean([eval_hits[i] for i in rel_idx])) if rel_idx else 0.0, 4),
                "eval_em_ent_first": round(float(np.mean([eval_hits[i] for i in ent_idx])) if ent_idx else 0.0, 4),
                "alias_em": round(float(np.mean(alias_hits)) if alias_hits else 0.0, 4),
                "eval_mcq_sum": mcq_u["mcq_acc_sum"],
                "eval_mcq_len_norm": mcq_u["mcq_acc_len_norm"],
                "eval_bits_gain": round(float(bare_tier["bare_eval_bits"] - bits_u["mean_bits"]), 4),
                "eval_bits_gain_vs_fp16_bare": round(float(fp16_bare_ref["bare_eval_bits"] - bits_u["mean_bits"]), 4) if fp16_bare_ref is not None else 0.0,
                "old_em_ungated": round(old_em_u, 4),
                "old_ret_ungated": old_ret_u,
                "old_ret_valid": old_ret_valid,
                "old_world_delta_kl_ungated": round(old_dkl_u, 6),
                "L_ppl_ratio_ungated": round(float(prose_u["ppl"] / max(bare_tier["bare_l_eval_ppl"], 1e-8)), 5),
                "delta_kl_prose_ungated": round(float(prose_u["delta_kl"]), 6),
                "zero_shot": zs_metrics,
                "thresh_recal": tr_metrics,
                "gate_recal": gr_metrics,
            }
            bad_fin = _check_finite_recursive(seed_rec)
            assert bad_fin == 0, f"Found {bad_fin} non-finite values in {tname}/s{seed}"
            seed_rec["bad_finite"] = int(bad_fin)

            tier_entry["seeds"][str(seed)] = seed_rec
            raw_by_tier_seed[tname][seed] = {
                "eval_hits": eval_hits,
                "zero_shot": zs_raw,
                "thresh_recal": tr_raw,
                "gate_recal": gr_raw,
            }
            print(
                f"  [s{seed}] ung_em={seed_rec['eval_em']:.3f} zs_em={zs_metrics['gated_eval_em']:.3f} "
                f"p5_auc={zs_metrics['pool5_auroc']:.3f} key_auc={zs_metrics['ood_key_auroc']:.3f} "
                f"g_fpr={zs_metrics['g_rel_prose_fpr']:.4f} c_fpr={zs_metrics['combined_prose_fpr']:.4f} "
                f"parity={parity['live_1pass_latch_parity']:.2f}",
                flush=True,
            )
            if args.out:
                save_json_atomic(args.out, _to_json_clean(result))

        print(f"[tier done] {tname} wall={time.monotonic() - t_tier0:.1f}s", flush=True)
        _free_mem()

    # Final summaries, statistics, and pre-registered verdicts
    summaries = _compute_tier_summaries(result["tiers"])
    stats = _compute_stats(result["tiers"], raw_by_tier_seed, seeds, splits)
    verdicts = _compute_verdicts(result["tiers"], summaries, stats, args.model, len(seeds))

    result["tier_summaries"] = summaries
    result["stats"] = stats
    result["verdicts"] = verdicts
    result["wall_sec"] = round(time.monotonic() - t_start, 2)
    clean_result = _to_json_clean(result)
    assert _check_finite_recursive(clean_result) == 0, "Non-finite value in final exp29 result!"

    if args.out:
        out_path = save_json_atomic(args.out, clean_result)
        print(f"[saved] {out_path} (wall={result['wall_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
