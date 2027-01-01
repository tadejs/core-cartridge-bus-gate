#!/usr/bin/env python3
"""Experiment 27 (`exp27`): Base->Instruct Cartridge Grafting & Wrapper-Replay Subtraction.

Tests two verified hypotheses from the Dec 2026 weight-surgery literature inside CCBG:
  - H1 (`arXiv:2610.00767`, Grafting): Compile `gate_up_down r=4` cartridges on the Base
    checkpoint (`Qwen/Qwen2.5-{0.5B,1.5B}`) and mount them unchanged (0 target steps) onto
    the paired Instruct checkpoint (`Qwen/Qwen2.5-{0.5B,1.5B}-Instruct`).
  - H2 (`wassname/character-constitutions`): Subtract a step-matched, strictly entity- and
    value-disjoint replay cartridge `Delta_replay` trained on the exact same `FOUR_FRAMES`
    wrapper templates (`Delta_fact - c * Delta_replay`), sweeping `c in {0.25, 0.50, 0.75, 1.00}`
    across `weight_all`, `weight_down_only`, and parallel `output_branch` subtraction modes.

Follows the single-model-on-GPU invariant:
  Phase A loads Base, trains/caches Base cartridges + Base 1-pass Gate, evaluates `base_on_base`,
  and frees Base completely.
  Phase B loads Instruct, trains/caches matched Instruct cartridges + Instruct 1-pass Gate,
  runs Base<->Instruct weight-drift & activation-alignment diagnostics, evaluates the full arm
  matrix with per-arm atomic JSON checkpointing, and runs exact McNemar + bootstrap tests.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import AtomicFact, build_all_benchmarks, wrap_qa  # noqa: E402
from ccbg.bus_controller import (  # noqa: E402
    PreBandIngressGate,
    extract_local_egress_features,
    fit_local_midband_egress,
    fit_slda_preband_ingress_gate,
)
from ccbg.env import (  # noqa: E402
    get_model_device,
    get_transformer_layers,
    resolve_cache_root,
    resolve_hf_home,
)
from ccbg.exp_common import (  # noqa: E402
    make_exp_parser,
    make_result_header,
    save_json_atomic,
    smoke_limit,
)
from ccbg.ood_silence import (  # noqa: E402
    audit_ood_silence_zero_overlap,
    build_ood_silence_prompts,
)
from ccbg.operators import (  # noqa: E402
    DBCartridge,
    build_value_masked_kl_mlp_db,
    transplant_db,
)
from ccbg.recipes import add_recipe_args, get_recipe, resolve_recipe  # noqa: E402
from scripts.run_exp17_wikidata_compression import (  # noqa: E402
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    flatten_facts,
    normalize_answer,
    rel_surface,
    resolve_depth_bands,
)
from scripts.run_exp22_4frame_suite import (  # noqa: E402
    FOUR_FRAMES,
    audit_four_frame_disjointness,
)
from scripts.run_exp22_ood_silence import (  # noqa: E402
    _safe_auroc,
    build_atomic_facts_from_records,
    build_domain_to_rels,
    build_known_ent_neg_cal,
    build_ood_eval_prompts,
    compute_last_log_probs,
    compute_prose_nlls,
    entity_cluster_bootstrap_auroc_diff,
    exact_match_norm,
    greedy_generate_batch,
    mcnemar_exact_pvalue,
)
from scripts.run_exp23_streaming_convergence import (  # noqa: E402
    StreamingKeyBank,
    _fit_slda_gate,
    build_streaming_key_bank,
    extract_mlp_u_sequences,
)
from scripts.run_exp23b_streaming_fixed import (  # noqa: E402
    STREAM_2STORED_TEMPLATES_V2,
    STREAM_MIXED_TEMPLATES_V2,
    build_stream_2stored_passages_v2,
    build_stream_mixed_passages_v2,
)

DEFAULT_PROJS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
DEFAULT_SNAPSHOT = ROOT / "data" / "wikidata_exp17_snapshot.json"
DEFAULT_OOD_POOL = ROOT / "data" / "wikidata_exp22_ood_silence_pool.json"
DEFAULT_CACHE_DIR = resolve_cache_root() / "exp27_cache"


# ---------------------------------------------------------------------------
# General Utilities
# ---------------------------------------------------------------------------

def _cap_list(items: Sequence[Any], cap: int, smoke: bool) -> List[Any]:
    return list(items[:cap]) if smoke else list(items)


def _model_slug(model_id: str) -> str:
    return model_id.replace("/", "__").replace(".", "p").replace("-", "_").lower()


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _count_bad_finite(obj: Any) -> int:
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return 0
    if isinstance(obj, (int, float)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(_count_bad_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_bad_finite(v) for v in obj)
    return 0


def _assert_cartridge_finite(cart: DBCartridge) -> None:
    for li, pr, t in cart.iter_proj_deltas():
        if not bool(torch.isfinite(t).all().item()):
            raise RuntimeError(f"Non-finite delta in cartridge {cart.name} L{li}.{pr}")


def _cartridge_frob_norm(cart: DBCartridge) -> float:
    sq = 0.0
    for _li, _pr, t in cart.iter_proj_deltas():
        tf = t.detach().float()
        sq += float((tf * tf).sum().item())
    return math.sqrt(max(0.0, sq))


def _cartridge_max_delta_norm(cart: DBCartridge) -> float:
    mx = 0.0
    for _li, _pr, t in cart.iter_proj_deltas():
        nrm = float(torch.linalg.norm(t.detach().float()).item())
        if nrm > mx:
            mx = nrm
    return mx


def _measure_restore_diff(model: nn.Module, tok: Any, probe_prompt: str, ctx_mgr: Any) -> float:
    """Verify exact zero-drift restoration after entering & exiting a mount context."""
    dev = get_model_device(model)
    ids = tok.encode(probe_prompt, return_tensors="pt", add_special_tokens=True).to(dev)
    with torch.no_grad():
        base_lg = model(input_ids=ids, use_cache=False).logits[:, -1, :].float().cpu()
        with ctx_mgr:
            _ = model(input_ids=ids, use_cache=False).logits[:, -1, :]
        rest_lg = model(input_ids=ids, use_cache=False).logits[:, -1, :].float().cpu()
    return float((base_lg - rest_lg).abs().max().item())


def _kl_div_from_log_probs(p_log: torch.Tensor, q_log: torch.Tensor) -> torch.Tensor:
    """Forward KL `KL(P_ref || Q_cur)` per row from log-probabilities `[N, V]`."""
    p = p_log.float().exp()
    return (p * (p_log.float() - q_log.float())).sum(dim=-1).clamp_min(0.0)


def _paired_mean_diff_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    *,
    groups: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    seed: int = 7,
) -> Dict[str, float]:
    """Paired bootstrap CI & two-sided p-value for `mean(a - b)` (optionally entity-clustered)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d = aa - bb
    if len(d) == 0:
        return {"mean_diff": 0.0, "lo": 0.0, "hi": 0.0, "p_two_sided": 1.0}
    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)
    if groups is not None and len(groups) == len(d):
        by_g: Dict[str, List[int]] = {}
        for i, g in enumerate(groups):
            by_g.setdefault(str(g), []).append(i)
        keys = sorted(by_g.keys())
        boots = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            pick = rng.integers(0, len(keys), size=len(keys))
            idxs = [idx for k in pick for idx in by_g[keys[int(k)]]]
            boots[bi] = float(np.mean(d[idxs]))
    else:
        n = len(d)
        boots = np.empty(n_boot, dtype=np.float64)
        for bi in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boots[bi] = float(np.mean(d[idx]))
    lo = float(np.quantile(boots, 0.025))
    hi = float(np.quantile(boots, 0.975))
    p_lo = float(np.mean(boots <= 0.0))
    p_hi = float(np.mean(boots >= 0.0))
    return {
        "mean_diff": round(obs, 6),
        "lo": round(lo, 6),
        "hi": round(hi, 6),
        "p_two_sided": round(min(1.0, 2.0 * min(p_lo, p_hi)), 4),
    }


def _resolve_pad_id(tok: Any) -> int:
    pid = getattr(tok, "pad_token_id", None)
    if pid is not None:
        return int(pid)
    eid = getattr(tok, "eos_token_id", None)
    return int(eid) if eid is not None else 0


# ---------------------------------------------------------------------------
# Pure Algebraic Cartridge & Control Helpers (unit-tested in test_exp27_*)
# ---------------------------------------------------------------------------

def _get_proj_map(cart: DBCartridge, layer_idx: int) -> Dict[str, torch.Tensor]:
    if cart.proj_deltas and layer_idx in cart.proj_deltas:
        return cart.proj_deltas[layer_idx]
    return {"down_proj": cart.deltas[layer_idx]}


def subtract_cartridges_weight(
    cart_fact: DBCartridge,
    cart_replay: DBCartridge,
    c: float,
    *,
    projs: Sequence[str] = DEFAULT_PROJS,
    name: Optional[str] = None,
) -> DBCartridge:
    """Return `cart_fact - c * cart_replay` on specified projections (other projs unchanged)."""
    c_f = float(c)
    if list(cart_fact.layers) != list(cart_replay.layers):
        raise ValueError(f"Layer mismatch: fact={cart_fact.layers} vs replay={cart_replay.layers}")
    proj_set = set(projs)
    new_proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    new_deltas: Dict[int, torch.Tensor] = {}
    for li in cart_fact.layers:
        fm = _get_proj_map(cart_fact, li)
        rm = _get_proj_map(cart_replay, li)
        pm: Dict[str, torch.Tensor] = {}
        for pr, ft in fm.items():
            if pr in proj_set and pr in rm:
                pm[pr] = (ft.detach().float() - c_f * rm[pr].detach().float()).to(dtype=ft.dtype).cpu()
            else:
                pm[pr] = ft.detach().clone().cpu()
        new_proj_deltas[int(li)] = pm
        if "down_proj" in pm:
            new_deltas[int(li)] = pm["down_proj"]
    meta = copy.deepcopy(cart_fact.metadata)
    meta["subtract_c"] = c_f
    meta["subtract_projs"] = list(projs)
    meta["subtract_source"] = cart_replay.name
    return DBCartridge(
        name=name or f"{cart_fact.name}_sub_c{c_f:.2f}",
        method=cart_fact.method,
        layers=list(cart_fact.layers),
        deltas=new_deltas,
        proj_deltas=new_proj_deltas,
        metadata=meta,
    )


def _swiglu_forward_with_deltas(
    mlp_mod: nn.Module,
    x: torch.Tensor,
    delta_map: Dict[str, torch.Tensor],
) -> torch.Tensor:
    """Exact SwiGLU MLP forward with additive deltas on `gate_proj`/`up_proj`/`down_proj`."""
    g_w = mlp_mod.gate_proj.weight
    u_w = mlp_mod.up_proj.weight
    d_w = mlp_mod.down_proj.weight
    if "gate_proj" in delta_map:
        g_w = g_w + delta_map["gate_proj"]
    if "up_proj" in delta_map:
        u_w = u_w + delta_map["up_proj"]
    if "down_proj" in delta_map:
        d_w = d_w + delta_map["down_proj"]
    g_out = F.linear(x, g_w, getattr(mlp_mod.gate_proj, "bias", None))
    u_out = F.linear(x, u_w, getattr(mlp_mod.up_proj, "bias", None))
    act_fn = getattr(mlp_mod, "act_fn", F.silu)
    return F.linear(act_fn(g_out) * u_out, d_w, getattr(mlp_mod.down_proj, "bias", None))


@contextmanager
def mount_output_branch_subtract(
    model: nn.Module,
    cart_fact: DBCartridge,
    cart_replay: DBCartridge,
    c: float,
) -> Iterator[None]:
    """Parallel MLP branch subtraction without mutating weights (`restore_diff == 0.0`).

    Computes per layer: `out_base + (mlp_fact(x) - out_base) - c * (mlp_replay(x) - out_base)`.
    """
    if list(cart_fact.layers) != list(cart_replay.layers):
        raise ValueError(f"Layer mismatch: fact={cart_fact.layers} vs replay={cart_replay.layers}")
    c_f = float(c)
    all_layers = get_transformer_layers(model)
    handles: List[Any] = []
    # Pre-move deltas to layer weight device/dtype once per mount.
    cached: Dict[int, Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]] = {}
    for li in cart_fact.layers:
        ref_w = all_layers[int(li)].mlp.down_proj.weight
        fm = {pr: t.detach().to(ref_w.device, dtype=ref_w.dtype) for pr, t in _get_proj_map(cart_fact, int(li)).items()}
        rm = {pr: t.detach().to(ref_w.device, dtype=ref_w.dtype) for pr, t in _get_proj_map(cart_replay, int(li)).items()}
        cached[int(li)] = (fm, rm)

    try:
        for li in cart_fact.layers:
            li_int = int(li)
            fm, rm = cached[li_int]

            def _make_hook(fm_loc: Dict[str, torch.Tensor], rm_loc: Dict[str, torch.Tensor]):
                def _hook(mod: nn.Module, inp: Tuple[Any, ...], out: Any) -> Any:
                    x = inp[0]
                    out_base = out[0] if isinstance(out, tuple) else out
                    out_fact = _swiglu_forward_with_deltas(mod, x, fm_loc)
                    if c_f == 0.0:
                        comb = out_fact
                    else:
                        out_rep = _swiglu_forward_with_deltas(mod, x, rm_loc)
                        comb = out_fact - c_f * (out_rep - out_base)
                    if isinstance(out, tuple):
                        return (comb,) + out[1:]
                    return comb
                return _hook

            handles.append(all_layers[li_int].mlp.register_forward_hook(_make_hook(fm, rm)))
        yield
    finally:
        for h in handles:
            h.remove()


def make_random_sign_control(cart: DBCartridge, *, seed: int = 12345) -> DBCartridge:
    """Flip random Rademacher row signs on all projections (exact Frobenius norm preserved)."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    new_proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    new_deltas: Dict[int, torch.Tensor] = {}
    for li in cart.layers:
        pm = {}
        for pr, t in _get_proj_map(cart, int(li)).items():
            tf = t.detach().clone().cpu()
            signs = (torch.randint(0, 2, (tf.shape[0], 1), generator=gen).to(tf.dtype) * 2.0 - 1.0)
            tf = tf * signs
            pm[pr] = tf
        new_proj_deltas[int(li)] = pm
        if "down_proj" in pm:
            new_deltas[int(li)] = pm["down_proj"]
    meta = copy.deepcopy(cart.metadata)
    meta["control"] = "random_sign_all_projs"
    return DBCartridge(
        name=f"{cart.name}_rand_sign",
        method=cart.method,
        layers=list(cart.layers),
        deltas=new_deltas,
        proj_deltas=new_proj_deltas,
        metadata=meta,
    )


def make_wrong_layer_control(cart: DBCartridge, num_layers: int) -> DBCartridge:
    """Shift cartridge layers cyclically to a disjoint equal-size band (e.g. early_mid -> late_mid)."""
    n_l = len(cart.layers)
    shift = max(n_l, num_layers // 2)
    mapped_layers = [((int(li) + shift) % int(num_layers)) for li in cart.layers]
    if set(mapped_layers) & set(cart.layers):
        # Fallback if half-shift collides
        mapped_layers = [((int(li) + n_l) % int(num_layers)) for li in cart.layers]
    new_proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    new_deltas: Dict[int, torch.Tensor] = {}
    for old_li, new_li in zip(cart.layers, mapped_layers):
        pm = {pr: t.detach().clone().cpu() for pr, t in _get_proj_map(cart, int(old_li)).items()}
        new_proj_deltas[int(new_li)] = pm
        if "down_proj" in pm:
            new_deltas[int(new_li)] = pm["down_proj"]
    meta = copy.deepcopy(cart.metadata)
    meta["control"] = "wrong_layer_shift"
    meta["orig_layers"] = list(cart.layers)
    return DBCartridge(
        name=f"{cart.name}_wrong_layer",
        method=cart.method,
        layers=mapped_layers,
        deltas=new_deltas,
        proj_deltas=new_proj_deltas,
        metadata=meta,
    )


def cartridge_geometry_stats(
    cart_fact: DBCartridge,
    cart_replay: DBCartridge,
    c_values: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> Dict[str, Any]:
    """Compute Frobenius norms, projection-wise cosine similarity, and subtraction norms."""
    per_proj_dot: Dict[str, float] = {}
    per_proj_f2: Dict[str, float] = {}
    per_proj_r2: Dict[str, float] = {}
    tot_dot = 0.0
    tot_f2 = 0.0
    tot_r2 = 0.0
    for li in cart_fact.layers:
        fm = _get_proj_map(cart_fact, int(li))
        rm = _get_proj_map(cart_replay, int(li))
        for pr, ft in fm.items():
            if pr not in rm:
                continue
            ff = ft.detach().double()
            rr = rm[pr].detach().double()
            dot = float((ff * rr).sum().item())
            f2 = float((ff * ff).sum().item())
            r2 = float((rr * rr).sum().item())
            per_proj_dot[pr] = per_proj_dot.get(pr, 0.0) + dot
            per_proj_f2[pr] = per_proj_f2.get(pr, 0.0) + f2
            per_proj_r2[pr] = per_proj_r2.get(pr, 0.0) + r2
            tot_dot += dot
            tot_f2 += f2
            tot_r2 += r2
    cos_by_proj = {
        pr: round(per_proj_dot[pr] / math.sqrt(max(1e-24, per_proj_f2[pr] * per_proj_r2[pr])), 6)
        for pr in sorted(per_proj_dot.keys())
    }
    tot_cos = tot_dot / math.sqrt(max(1e-24, tot_f2 * tot_r2))
    sub_norms = {
        f"{float(c):.2f}": round(
            math.sqrt(max(0.0, tot_f2 - 2.0 * float(c) * tot_dot + (float(c) ** 2) * tot_r2)),
            4,
        )
        for c in c_values
    }
    return {
        "fact_frob": round(math.sqrt(max(0.0, tot_f2)), 4),
        "replay_frob": round(math.sqrt(max(0.0, tot_r2)), 4),
        "ratio_replay_to_fact": round(math.sqrt(max(0.0, tot_r2)) / max(1e-12, math.sqrt(max(0.0, tot_f2))), 4),
        "total_cosine": round(tot_cos, 6),
        "cosine_by_proj": cos_by_proj,
        "sub_frob_by_c": sub_norms,
    }


def _cartridge_pair_cosine(cart_a: DBCartridge, cart_b: DBCartridge) -> Dict[str, Any]:
    stats = cartridge_geometry_stats(cart_a, cart_b, c_values=(0.0,))
    return {
        "norm_a": stats["fact_frob"],
        "norm_b": stats["replay_frob"],
        "ratio_a_over_b": round(stats["fact_frob"] / max(1e-12, stats["replay_frob"]), 4),
        "total_cosine": stats["total_cosine"],
        "cosine_by_proj": stats["cosine_by_proj"],
    }


# ---------------------------------------------------------------------------
# Data Loading & Zero-Leakage Value-Disjoint Replay Construction
# ---------------------------------------------------------------------------

def build_value_disjoint_replay_facts(
    snapshot: Dict[str, Any],
    ood_pool: Dict[str, Any],
    *,
    train_frames: Sequence[Tuple[str, str]] = FOUR_FRAMES,
) -> Tuple[List[Dict[str, Any]], List[AtomicFact], Dict[str, Any]]:
    """Filter `ood_silence_entities` to strictly entity- AND value-disjoint replay facts."""
    in_ents = {normalize_answer(e["label"]) for e in snapshot["in_db_entities"]}
    ood_ents = {normalize_answer(e["label"]) for e in snapshot["ood_entities"]}
    old_ents = {normalize_answer(e["label"]) for e in snapshot["old_world_popular"]}
    forbidden_ents = in_ents | ood_ents | old_ents

    in_vals = {normalize_answer(f["value"]) for f in flatten_facts(snapshot["in_db_entities"])}
    ood_vals = {normalize_answer(f["value"]) for f in flatten_facts(snapshot["ood_entities"])}
    old_vals = {normalize_answer(f["value"]) for f in flatten_facts(snapshot["old_world_popular"])}
    forbidden_vals = in_vals | ood_vals | old_vals

    all_rep = flatten_facts(ood_pool["ood_silence_entities"])
    kept_recs: List[Dict[str, Any]] = []
    for f in all_rep:
        en = normalize_answer(f["entity"])
        vn = normalize_answer(f["value"])
        if en in forbidden_ents or vn in forbidden_vals:
            continue
        rec = dict(f)
        if "cal_qas" not in rec or not rec["cal_qas"]:
            rs = rel_surface(rec["relation"])
            rec["cal_qas"] = [wrap_qa(t.format(rel=rs, ent=rec["entity"])) for _, t in DEFAULT_CAL_FRAMES]
        if "eval_qas" not in rec or not rec["eval_qas"]:
            rs = rel_surface(rec["relation"])
            rec["eval_qas"] = [wrap_qa(t.format(rel=rs, ent=rec["entity"])) for _, t in DEFAULT_EVAL_FRAMES]
        kept_recs.append(rec)

    kept_ents = {normalize_answer(r["entity"]) for r in kept_recs}
    kept_vals = {normalize_answer(r["value"]) for r in kept_recs}
    kept_rels = sorted({str(r["relation"]) for r in kept_recs})
    expected_rels = sorted({str(r) for r in snapshot["stored_relations"]})

    assert not (kept_ents & forbidden_ents), "Replay entity leakage!"
    assert not (kept_vals & forbidden_vals), "Replay value leakage!"
    assert set(expected_rels).issubset(set(kept_rels)), f"Missing replay relations: {set(expected_rels) - set(kept_rels)}"

    atomic_rep = build_atomic_facts_from_records(kept_recs, train_frames=train_frames)
    rel_counts = {r: sum(1 for x in kept_recs if str(x["relation"]) == r) for r in kept_rels}
    audit = {
        "all_clean": True,
        "total_pool_facts": len(all_rep),
        "kept_facts": len(kept_recs),
        "dropped_overlap_facts": len(all_rep) - len(kept_recs),
        "unique_entities": len(kept_ents),
        "unique_values": len(kept_vals),
        "entity_overlap_with_in_ood_old": 0,
        "value_overlap_with_in_ood_old": 0,
        "relations_covered": rel_counts,
    }
    return kept_recs, atomic_rep, audit


def _build_chat_eval_prompts(
    tok: Any,
    old_prompts: Sequence[str],
    r_eval_items: Sequence[Any],
    *,
    n_old: int = 16,
    n_r: int = 16,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Format `OLD_WORLD` + `R_eval` items via Instruct `apply_chat_template`."""
    chat_old_ps, chat_old_raw, chat_r_ps, chat_r_raw = [], [], [], []
    has_tmpl = callable(getattr(tok, "apply_chat_template", None)) and bool(getattr(tok, "chat_template", None))

    def _fmt(user_msg: str) -> str:
        if has_tmpl:
            return tok.apply_chat_template(
                [{"role": "user", "content": user_msg.strip()}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return f"User: {user_msg.strip()}\nAssistant:"

    for p in list(old_prompts)[:n_old]:
        # Strip trailing `\nAnswer:` so the chat user turn asks the clean question
        q = str(p).replace("\nAnswer:", "").replace("Question:", "").strip()
        chat_old_ps.append(_fmt(q + " Answer concisely with only the name."))
        chat_old_raw.append(str(p))
    for it in list(r_eval_items)[:n_r]:
        q = str(it.prompt).replace("\nAnswer:", "").replace("Question:", "").strip()
        chat_r_ps.append(_fmt(q + " Answer concisely."))
        chat_r_raw.append(str(it.prompt))
    return chat_old_ps, chat_old_raw, chat_r_ps, chat_r_raw


# ---------------------------------------------------------------------------
# Model Loading & Base<->Instruct Weight-Drift / Activation-Alignment Diagnostics
# ---------------------------------------------------------------------------

def _resolve_cache_dir_for_model(model_id: str) -> Optional[str]:
    """Return HF hub cache dir containing `model_id` if already present, else storage cache."""
    slug = "models--" + model_id.replace("/", "--")
    storage_hub = resolve_hf_home() / "hub"
    if (storage_hub / slug).exists():
        return str(storage_hub)
    home_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if (home_hub / slug).exists():
        return str(home_hub)
    return str(storage_hub)


def load_model_fp32_allow_download(model_id: str) -> Tuple[nn.Module, Any]:
    """Load model strictly in `float32` (ROCm `gfx1030` safe), trying local cache before download."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_dir = _resolve_cache_dir_for_model(model_id)
    os.environ["HF_HOME"] = str(resolve_hf_home())
    print(f"[load] {model_id} (cache_dir={cache_dir}, dtype=float32)")
    try:
        tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache_dir, torch_dtype=torch.float32, local_files_only=True)
    except Exception:
        print(f"[download] local cache miss for {model_id}; fetching from HuggingFace...")
        tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, local_files_only=False)
        model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache_dir, torch_dtype=torch.float32, local_files_only=False)

    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[loaded] {model_id} on {device} (layers={len(get_transformer_layers(model))}, vocab={len(tok)})")
    return model, tok


def _load_base_weight_map_cpu(base_model_id: str) -> Dict[str, torch.Tensor]:
    """Read Base model weights on CPU via huggingface_hub safetensors (avoids extra GPU/model memory)."""
    from safetensors import safe_open
    from huggingface_hub import snapshot_download

    cache_dir = _resolve_cache_dir_for_model(base_model_id)
    local_dir = Path(snapshot_download(base_model_id, cache_dir=cache_dir, local_files_only=True, allow_patterns=["*.safetensors", "*.safetensors.index.json"]))
    idx_file = local_dir / "model.safetensors.index.json"
    weights: Dict[str, torch.Tensor] = {}
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        by_shard: Dict[str, List[str]] = {}
        for k, shard in wmap.items():
            by_shard.setdefault(shard, []).append(k)
        for shard, keys in sorted(by_shard.items()):
            with safe_open(str(local_dir / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    if any(tag in k for tag in (".self_attn.", ".mlp.")):
                        weights[k] = f.get_tensor(k)
    else:
        st_files = sorted(local_dir.glob("*.safetensors"))
        if st_files:
            with safe_open(str(st_files[0]), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if any(tag in k for tag in (".self_attn.", ".mlp.")):
                        weights[k] = f.get_tensor(k)
    return weights


def compute_base_instruct_weight_drift(base_model_id: str, inst_model: nn.Module) -> Dict[str, Any]:
    """Layer-wise relative Frobenius drift `||W_Inst - W_Base||_F / ||W_Base||_F` (Attn vs MLP).

    Streams Base safetensors one tensor at a time on CPU to keep peak RSS low on 1.5B+.
    """
    from safetensors import safe_open
    from huggingface_hub import snapshot_download

    cache_dir = _resolve_cache_dir_for_model(base_model_id)
    local_dir = Path(snapshot_download(
        base_model_id, cache_dir=cache_dir, local_files_only=True,
        allow_patterns=["*.safetensors", "*.safetensors.index.json"],
    ))
    idx_file = local_dir / "model.safetensors.index.json"
    shard_keys: List[Tuple[Path, List[str]]] = []
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text())["weight_map"]
        by_shard: Dict[str, List[str]] = {}
        for k, shard in wmap.items():
            if any(tag in k for tag in (".self_attn.", ".mlp.")):
                by_shard.setdefault(shard, []).append(k)
        for shard, keys in sorted(by_shard.items()):
            shard_keys.append((local_dir / shard, keys))
    else:
        st_files = sorted(local_dir.glob("*.safetensors"))
        if st_files:
            with safe_open(str(st_files[0]), framework="pt", device="cpu") as f:
                keys = [k for k in f.keys() if any(tag in k for tag in (".self_attn.", ".mlp."))]
            shard_keys.append((st_files[0], keys))

    if not shard_keys:
        return {"available": False, "reason": "no_safetensors_found"}

    inst_sd = inst_model.state_dict()
    attn_keys = ("q_proj", "k_proj", "v_proj", "o_proj")
    mlp_keys = ("gate_proj", "up_proj", "down_proj")
    n_layers = len(get_transformer_layers(inst_model))
    per_layer_map: Dict[int, Dict[str, Any]] = {
        li: {"layer": li, "_a_d2": 0.0, "_a_b2": 0.0, "_m_d2": 0.0, "_m_b2": 0.0}
        for li in range(n_layers)
    }
    tot_attn_d2 = tot_attn_b2 = 0.0
    tot_mlp_d2 = tot_mlp_b2 = 0.0

    for shard_path, keys in shard_keys:
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            for k in keys:
                if k not in inst_sd:
                    continue
                parts = k.split(".")
                if len(parts) < 6 or parts[0] != "model" or parts[1] != "layers":
                    continue
                li = int(parts[2])
                proj = parts[4]
                if li not in per_layer_map:
                    continue
                wb = f.get_tensor(k).float()
                wi = inst_sd[k].detach().float().cpu()
                d2 = float(((wi - wb) ** 2).sum().item())
                b2 = float((wb ** 2).sum().item())
                per_layer_map[li][proj] = round(math.sqrt(d2 / max(1e-24, b2)), 6)
                if proj in attn_keys:
                    per_layer_map[li]["_a_d2"] += d2
                    per_layer_map[li]["_a_b2"] += b2
                    tot_attn_d2 += d2
                    tot_attn_b2 += b2
                elif proj in mlp_keys:
                    per_layer_map[li]["_m_d2"] += d2
                    per_layer_map[li]["_m_b2"] += b2
                    tot_mlp_d2 += d2
                    tot_mlp_b2 += b2

    per_layer: List[Dict[str, Any]] = []
    for li in range(n_layers):
        row = per_layer_map[li]
        a_d2, a_b2 = row.pop("_a_d2"), row.pop("_a_b2")
        m_d2, m_b2 = row.pop("_m_d2"), row.pop("_m_b2")
        row["attn_rel_frob"] = round(math.sqrt(a_d2 / max(1e-24, a_b2)), 6)
        row["mlp_rel_frob"] = round(math.sqrt(m_d2 / max(1e-24, m_b2)), 6)
        per_layer.append(row)

    return {
        "available": True,
        "global_attn_rel_frob": round(math.sqrt(tot_attn_d2 / max(1e-24, tot_attn_b2)), 6),
        "global_mlp_rel_frob": round(math.sqrt(tot_mlp_d2 / max(1e-24, tot_mlp_b2)), 6),
        "per_layer": per_layer,
    }


@torch.no_grad()
def capture_all_layer_pre_mlp_mean(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    *,
    batch_size: int = 8,
    max_len: int = 128,
) -> Dict[int, np.ndarray]:
    """Capture mean pre-MLP activation vectors `(N_texts, d)` per layer for Base<->Instruct cosine."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    seqs = [tok.encode(str(t), add_special_tokens=True)[:max_len] for t in texts]
    per_l: Dict[int, List[np.ndarray]] = {i: [] for i in range(len(layers))}
    for st in range(0, len(seqs), batch_size):
        chunk = seqs[st : st + batch_size]
        mlen = max(len(s) for s in chunk)
        in_ids = torch.full((len(chunk), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(chunk), mlen), dtype=torch.long)
        for bi, s in enumerate(chunk):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        cap: Dict[int, torch.Tensor] = {}
        handles = []
        for li in range(len(layers)):
            def _make_pre(idx: int):
                def _pre(_m: Any, inp: Tuple[Any, ...]) -> None:
                    cap[idx] = inp[0].detach().float()
                return _pre
            handles.append(layers[li].mlp.register_forward_pre_hook(_make_pre(li)))
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        am_f = amask.to(dev).float().unsqueeze(-1)
        denom = am_f.sum(dim=1).clamp_min(1.0)
        for li in range(len(layers)):
            # Exclude position 0 of each sequence to avoid BOS/sink distortion
            m_pos = am_f.clone()
            for bi, s in enumerate(chunk):
                m_pos[bi, mlen - len(s), 0] = 0.0
            den = m_pos.sum(dim=1).clamp_min(1.0)
            v = ((cap[li] * m_pos).sum(dim=1) / den).cpu().numpy().astype(np.float32)
            per_l[li].append(v)
    return {li: np.concatenate(vs, axis=0) for li, vs in per_l.items()}


def compute_activation_cosine_by_layer(
    acts_base: Dict[int, np.ndarray],
    acts_inst: Dict[int, np.ndarray],
) -> List[Dict[str, Any]]:
    rows = []
    for li in sorted(acts_base.keys()):
        b = acts_base[li].astype(np.float64)
        i = acts_inst[li].astype(np.float64)
        bn = np.maximum(np.linalg.norm(b, axis=-1), 1e-12)
        in_ = np.maximum(np.linalg.norm(i, axis=-1), 1e-12)
        cos = (b * i).sum(axis=-1) / (bn * in_)
        # Centered cosine (subtract joint mean across texts)
        bc = b - b.mean(axis=0, keepdims=True)
        ic = i - i.mean(axis=0, keepdims=True)
        bcn = np.maximum(np.linalg.norm(bc, axis=-1), 1e-12)
        icn = np.maximum(np.linalg.norm(ic, axis=-1), 1e-12)
        ccos = (bc * ic).sum(axis=-1) / (bcn * icn)
        rows.append({
            "layer": int(li),
            "raw_cosine_mean": round(float(np.mean(cos)), 6),
            "centered_cosine_mean": round(float(np.mean(ccos)), 6),
        })
    return rows


# ---------------------------------------------------------------------------
# Cartridge Caching & Training
# ---------------------------------------------------------------------------

def _cart_cache_path(
    cache_dir: Path,
    model_id: str,
    band: str,
    seed: int,
    cart_name: str,
    n_facts: int,
    steps: int,
    smoke: bool,
) -> Path:
    smoke_tag = "_smoke" if smoke else ""
    return cache_dir / f"{_model_slug(model_id)}_{band}_s{seed}_n{n_facts}_st{steps}_fp32{smoke_tag}_{cart_name}.pt"


def _save_cartridge(cart: DBCartridge, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "name": cart.name,
        "method": cart.method,
        "layers": cart.layers,
        "deltas": {k: v.cpu() for k, v in cart.deltas.items()},
        "proj_deltas": {li: {pr: t.cpu() for pr, t in pm.items()} for li, pm in cart.proj_deltas.items()},
        "metadata": cart.metadata,
    }, path)


def _load_cartridge(path: Path) -> DBCartridge:
    d = torch.load(path, map_location="cpu", weights_only=False)
    return DBCartridge(
        name=d["name"],
        method=d["method"],
        layers=list(d["layers"]),
        deltas=d["deltas"],
        proj_deltas=d["proj_deltas"],
        metadata=d["metadata"],
    )


def _train_or_load_cartridge(
    model: nn.Module,
    tok: Any,
    model_id: str,
    atomic_facts: Sequence[AtomicFact],
    db_layers: Sequence[int],
    anchor_texts: Sequence[str],
    *,
    band: str,
    cart_name: str,
    recipe_name: str,
    ood_prompts: Optional[Sequence[str]],
    ood_entities: Optional[Sequence[str]],
    seed: int,
    min_steps: int,
    epochs: int,
    micro_batch_size: int,
    cache_dir: Path,
    smoke: bool,
    force_retrain: bool = False,
) -> Tuple[DBCartridge, float]:
    cpath = _cart_cache_path(
        cache_dir, model_id, band, seed, cart_name, len(atomic_facts), min_steps, smoke
    )
    if cpath.exists() and not force_retrain:
        cart = _load_cartridge(cpath)
        _assert_cartridge_finite(cart)
        print(f"[cache hit] {cart_name} <- {cpath.name} (steps={cart.metadata.get('steps_run')}, frob={_cartridge_frob_norm(cart):.3f})")
        return cart, 0.0

    recipe = get_recipe(
        recipe_name,
        seed=seed,
        min_steps=min_steps,
        epochs=epochs,
        micro_batch_size=micro_batch_size,
        **({"batch_size": 4, "anchors_per_step": 2, "ood_batch_size": 2} if smoke else {}),
    )
    bkw = recipe.build_kwargs(build_value_masked_kl_mlp_db)
    okw = recipe.ood_kwargs(ood_prompts, ood_entities)
    t0 = time.time()
    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        atomic_facts,
        db_layers,
        anchor_texts,
        name=cart_name,
        store_k_train=False,
        **bkw,
        **okw,
    )
    wall = time.time() - t0
    _assert_cartridge_finite(cart)
    if int(cart.metadata.get("nan_grad_skips", 0)) != 0:
        raise RuntimeError(f"nan_grad_skips={cart.metadata.get('nan_grad_skips')} in {cart_name}!")
    _save_cartridge(cart, cpath)
    print(
        f"[trained] {cart_name} in {wall:.1f}s (steps={cart.metadata.get('steps_run')}, "
        f"ce={cart.metadata.get('ce_start')}->{cart.metadata.get('ce_end')}, "
        f"frob={_cartridge_frob_norm(cart):.3f}, nan_skips={cart.metadata.get('nan_grad_skips')})"
    )
    return cart, round(wall, 2)


# ---------------------------------------------------------------------------
# Fast Reference Caching & Comprehensive Evaluation Engine
# ---------------------------------------------------------------------------

@torch.no_grad()
def _compute_prose_token_dkl(
    model: nn.Module,
    tok: Any,
    passages: Sequence[str],
    ref_log_probs: Optional[List[torch.Tensor]] = None,
    *,
    max_len: int = 192,
) -> Dict[str, Any]:
    """Compute prose PPL and exact token-level forward KL vs `ref_log_probs`."""
    dev = get_model_device(model)
    p_sums, p_cnts, kls = [], [], []
    new_refs: List[torch.Tensor] = []
    for idx, txt in enumerate(passages):
        ids = tok.encode(str(txt), return_tensors="pt", add_special_tokens=True)[:, :max_len].to(dev)
        if ids.shape[1] < 2:
            p_sums.append(0.0); p_cnts.append(0)
            if ref_log_probs is None:
                new_refs.append(torch.zeros((0, 0), dtype=torch.float16))
            continue
        logits = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
        targets = ids[:, 1:]
        lp = F.log_softmax(logits.squeeze(0), dim=-1)  # (T-1, V)
        nll = F.nll_loss(lp, targets.squeeze(0), reduction="sum").item()
        p_sums.append(float(nll))
        p_cnts.append(int(targets.numel()))
        if ref_log_probs is None:
            new_refs.append(lp.cpu().to(torch.float16))
        else:
            ref_lp = ref_log_probs[idx].to(dev, dtype=torch.float32)
            tok_kl = (ref_lp.exp() * (ref_lp - lp)).sum(dim=-1).clamp_min(0.0)
            kls.append(float(tok_kl.mean().item()))
    tot_tok = max(1, sum(p_cnts))
    ppl = math.exp(min(20.0, sum(p_sums) / float(tot_tok)))
    out: Dict[str, Any] = {
        "ppl": ppl,
        "total_tokens": tot_tok,
        "dkl_mean": float(np.mean(kls)) if kls else 0.0,
    }
    if ref_log_probs is None:
        out["ref_log_probs"] = new_refs
    return out


@torch.no_grad()
def _compute_stream_cloze_metrics(
    model: nn.Module,
    tok: Any,
    s2_items: Sequence[Dict[str, Any]],
    sm_items: Sequence[Dict[str, Any]],
    ref_s2_bits: Optional[Dict[str, List[float]]] = None,
    ref_sm_stored_bits: Optional[List[float]] = None,
    ref_sm_ood_lps: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Evaluate wrapper-free prose-cloze transfer (`STREAM_2STORED_V2` & `STREAM_MIXED_V2`)."""
    dev = get_model_device(model)
    ln2 = math.log(2.0)

    def _score_span(full_text: str, prefix: str, value: str) -> Tuple[float, int, torch.Tensor]:
        p_ids = tok.encode(prefix, add_special_tokens=True)
        f_ids = tok.encode(prefix + " " + value, add_special_tokens=True)
        if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
            cs = len(p_ids)
            ids = f_ids
        else:
            v_ids = tok.encode(" " + value, add_special_tokens=False)
            cs = len(p_ids)
            ids = p_ids + v_ids
        t = torch.tensor([ids], dtype=torch.long, device=dev)
        lg = model(input_ids=t, use_cache=False).logits[0].float()
        seg_l = lg[cs - 1 : len(ids) - 1, :]
        seg_t = t[0, cs : len(ids)]
        if seg_l.shape[0] == 0:
            return 0.0, 0, torch.zeros((1, lg.shape[-1]), dtype=torch.float32)
        nll = F.cross_entropy(seg_l, seg_t, reduction="sum").item()
        ok1 = int(int(seg_l[0].argmax().item()) == int(seg_t[0].item()))
        first_lp = F.log_softmax(seg_l[0], dim=-1).cpu()
        return float(nll / ln2), ok1, first_lp

    s2_b1, s2_b2, s2_ok1, s2_ok2, s2_joint = [], [], [], [], []
    for it in s2_items:
        p1 = it["prefix1"]
        v1 = it["value1"]
        p2 = f"{p1} {v1}{it['prefix2_sep']}"
        v2 = it["value2"]
        b1, ok1, _ = _score_span(it["full_text"], p1, v1)
        b2, ok2, _ = _score_span(it["full_text"], p2, v2)
        s2_b1.append(b1); s2_b2.append(b2)
        s2_ok1.append(ok1); s2_ok2.append(ok2)
        s2_joint.append(1 if (ok1 and ok2) else 0)

    sm_sb, sm_ok, sm_ood_lps = [], [], []
    for it in sm_items:
        if it["order"] == "stored_first":
            p_st = it["prefix1"]
            v_st = it["stored_value"]
            p_od = f"{p_st} {v_st}{it['prefix2_sep']}"
        else:
            p_od = it["prefix1"]
            p_st = f"{p_od}{it['prefix2_sep']}"
            v_st = it["stored_value"]
        bs, oks, _ = _score_span(it["full_text"], p_st, v_st)
        _, _, ood_lp = _score_span(it["full_text"], p_od, "unknown")
        sm_sb.append(bs); sm_ok.append(oks); sm_ood_lps.append(ood_lp)

    res: Dict[str, Any] = {
        "s2_f1_1t": round(float(np.mean(s2_ok1)), 4) if s2_ok1 else 0.0,
        "s2_f2_1t": round(float(np.mean(s2_ok2)), 4) if s2_ok2 else 0.0,
        "s2_joint_1t": round(float(np.mean(s2_joint)), 4) if s2_joint else 0.0,
        "sm_stored_1t": round(float(np.mean(sm_ok)), 4) if sm_ok else 0.0,
    }
    if ref_s2_bits is None:
        res["_raw_s2_bits"] = {"b1": s2_b1, "b2": s2_b2}
        res["_raw_sm_stored_bits"] = sm_sb
        res["_raw_sm_ood_lps"] = sm_ood_lps
    else:
        g1 = [rb - cb for rb, cb in zip(ref_s2_bits["b1"], s2_b1)]
        g2 = [rb - cb for rb, cb in zip(ref_s2_bits["b2"], s2_b2)]
        res["s2_bits_gain_total"] = round(float(np.mean(g1) + np.mean(g2)), 4) if g1 else 0.0
        res["sm_stored_bits_gain"] = round(float(np.mean([rb - cb for rb, cb in zip(ref_sm_stored_bits or [], sm_sb)])), 4) if sm_sb else 0.0
        if ref_sm_ood_lps:
            ood_kls = [
                float((rl.exp() * (rl - cl)).sum().clamp_min(0.0).item())
                for rl, cl in zip(ref_sm_ood_lps, sm_ood_lps)
            ]
            res["sm_ood_dkl"] = round(float(np.mean(ood_kls)), 6)
    return res


def _item_target(it: Any) -> str:
    val = getattr(it, "target", None)
    if val is None:
        val = getattr(it, "expected", getattr(it, "value", getattr(it, "answer", "")))
    return str(val).strip()


def _score_short_match(pred: str, gold: str) -> int:
    if not gold:
        return 0
    if exact_match_norm(pred, gold):
        return 1
    pn = normalize_answer(pred)
    gn = normalize_answer(gold)
    return 1 if (gn and (pn == gn or pn.startswith(gn + " "))) else 0


def _score_mcq_acc(
    model: nn.Module,
    tok: Any,
    items: Sequence[Any],
    *,
    batch_size: int = 16,
    max_new_tokens: int = 8,
) -> float:
    """Compute exact / leading-token short-answer accuracy matching `F_eval` / `R_eval` MCQItems."""
    if not items:
        return 0.0
    ps = [str(it.prompt) for it in items]
    preds = greedy_generate_batch(model, tok, ps, max_new_tokens=max_new_tokens, batch_size=batch_size)
    hits = [_score_short_match(pred, _item_target(it)) for pred, it in zip(preds, items)]
    return float(np.mean(hits)) if hits else 0.0


def _fit_slda_gate_smoke(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    db_layers: Sequence[int],
    *,
    max_rank: Optional[int] = 32,
    seed: int = 7,
    batch_size: int = 16,
) -> PreBandIngressGate:
    """Minimal CPU-fast S-LDA gate fit used strictly under `--smoke`."""
    cal_null_ents = [str(e["label"]) for e in snapshot["cal_null_entities"]]
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    cal_frames = list(DEFAULT_CAL_FRAMES[:2])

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
    return fit_slda_preband_ingress_gate(
        model,
        tok,
        pos_p,
        pos_r,
        neg_p,
        neg_r,
        db_layers,
        cal_stored_template_ids=pos_t,
        cal_unstored_template_ids=neg_t,
        pooling="causal_multiscale",
        causal_windows=(8, 12, 16),
        cal_prose_texts=[str(x) for x in bench["L_cal"]],
        multi_context_cal=False,
        seed=seed,
        batch_size=batch_size,
        max_rank=max_rank,
    )


def _capture_bare_instruct_refs(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    s2_items: Sequence[Dict[str, Any]],
    sm_items: Sequence[Dict[str, Any]],
    *,
    smoke: bool,
    batch_size: int,
) -> Dict[str, Any]:
    d2r = build_domain_to_rels(snapshot)
    in_facts = _cap_list(flatten_facts(snapshot["in_db_entities"]), 2, smoke)
    old_facts = _cap_list(flatten_facts(snapshot["old_world_popular"]), 2, smoke)
    ood_ents = _cap_list(snapshot["ood_entities"], 2, smoke)

    eval_ps = [qp for f in in_facts for qp in f["eval_qas"]]
    eval_vs = [f["value"] for f in in_facts for _ in f["eval_qas"]]
    eval_orders = [str(o) for f in in_facts for o in f.get("eval_orders", ["rel_first", "ent_first"])[: len(f["eval_qas"])]]
    eval_ents = [str(f["entity"]) for f in in_facts for _ in f["eval_qas"]]
    in_val_norms = {normalize_answer(f["value"]) for f in flatten_facts(snapshot["in_db_entities"])}

    train_sub = in_facts[:: max(1, len(in_facts) // 24)] if len(in_facts) > 24 else in_facts
    train_ps = [qp for f in train_sub for qp in f["train_qas"][:2]]
    train_vs = [f["value"] for f in train_sub for _ in f["train_qas"][:2]]

    alias_items = _cap_list(snapshot.get("wiki_alias_items", []), 2, smoke)
    alias_ps = [str(it["prompt"]) for it in alias_items]
    alias_vs = [str(it["value"]) for it in alias_items]

    old_ps = [qp for f in old_facts for qp in f["eval_qas"]]
    old_vs = [f["value"] for f in old_facts for _ in f["eval_qas"]]
    old_ents = [str(f["entity"]) for f in old_facts for _ in f["eval_qas"]]

    ood_ps, ood_ents_p, _ood_rs, _ood_os = build_ood_eval_prompts(ood_ents, d2r, DEFAULT_EVAL_FRAMES)
    if smoke:
        eval_ps, eval_vs, eval_orders, eval_ents = eval_ps[:2], eval_vs[:2], eval_orders[:2], eval_ents[:2]
        train_ps, train_vs = train_ps[:2], train_vs[:2]
        old_ps, old_vs, old_ents = old_ps[:2], old_vs[:2], old_ents[:2]
        ood_ps, ood_ents_p = ood_ps[:2], ood_ents_p[:2]
    l_eval = _cap_list([str(x) for x in bench["L_eval"]], 2, smoke)
    r_eval = _cap_list(list(bench["R_eval"]), 2, smoke)
    f_eval = _cap_list(list(bench["F_eval"]), 2, smoke)

    chat_old_ps, _, chat_r_ps, _ = _build_chat_eval_prompts(
        tok, old_ps, r_eval, n_old=2 if smoke else 16, n_r=2 if smoke else 16
    )

    gen_tok = 4 if smoke else 16
    mcq_tok = 4 if smoke else 8

    old_lp = compute_last_log_probs(model, tok, old_ps, batch_size=batch_size)
    ood_lp = compute_last_log_probs(model, tok, ood_ps, batch_size=batch_size)
    chat_lp = compute_last_log_probs(model, tok, chat_old_ps + chat_r_ps, batch_size=batch_size)
    prose_ref = _compute_prose_token_dkl(model, tok, l_eval, ref_log_probs=None, max_len=24 if smoke else 192)
    stream_ref = _compute_stream_cloze_metrics(model, tok, s2_items, sm_items)

    old_preds = greedy_generate_batch(model, tok, old_ps, max_new_tokens=gen_tok, batch_size=batch_size)
    old_hits = [int(exact_match_norm(p, v)) for p, v in zip(old_preds, old_vs)]
    r_acc = _score_mcq_acc(model, tok, r_eval, batch_size=batch_size, max_new_tokens=mcq_tok)
    f_acc = _score_mcq_acc(model, tok, f_eval, batch_size=batch_size, max_new_tokens=mcq_tok)

    chat_old_vs = [v for v in old_vs[: len(chat_old_ps)]]
    chat_old_preds = greedy_generate_batch(model, tok, chat_old_ps, max_new_tokens=gen_tok, batch_size=batch_size)
    chat_old_hits = [int(exact_match_norm(p, v)) for p, v in zip(chat_old_preds, chat_old_vs)]
    chat_r_preds = greedy_generate_batch(model, tok, chat_r_ps, max_new_tokens=mcq_tok, batch_size=batch_size)
    chat_r_hits = [
        _score_short_match(p, _item_target(it))
        for p, it in zip(chat_r_preds, r_eval[: len(chat_r_ps)])
    ]

    return {
        "eval_ps": eval_ps,
        "eval_vs": eval_vs,
        "eval_orders": eval_orders,
        "eval_ents": eval_ents,
        "in_val_norms": in_val_norms,
        "train_ps": train_ps,
        "train_vs": train_vs,
        "alias_ps": alias_ps,
        "alias_vs": alias_vs,
        "old_ps": old_ps,
        "old_vs": old_vs,
        "old_ents": old_ents,
        "ood_ps": ood_ps,
        "ood_ents": ood_ents_p,
        "l_eval": l_eval,
        "r_eval": r_eval,
        "f_eval": f_eval,
        "chat_old_ps": chat_old_ps,
        "chat_old_vs": chat_old_vs,
        "chat_r_ps": chat_r_ps,
        "chat_r_items": r_eval[: len(chat_r_ps)],
        "old_lp": old_lp,
        "ood_lp": ood_lp,
        "chat_lp": chat_lp,
        "prose_ref_lps": prose_ref["ref_log_probs"],
        "prose_base_ppl": prose_ref["ppl"],
        "stream_ref_s2_bits": stream_ref["_raw_s2_bits"],
        "stream_ref_sm_stored_bits": stream_ref["_raw_sm_stored_bits"],
        "stream_ref_sm_ood_lps": stream_ref["_raw_sm_ood_lps"],
        "old_base_hits": old_hits,
        "old_base_em": float(np.mean(old_hits)) if old_hits else 0.0,
        "r_base_acc": r_acc,
        "f_base_acc": f_acc,
        "chat_old_base_em": float(np.mean(chat_old_hits)) if chat_old_hits else 0.0,
        "chat_r_base_acc": float(np.mean(chat_r_hits)) if chat_r_hits else 0.0,
        "s2_items": list(s2_items),
        "sm_items": list(sm_items),
    }


def _evaluate_mounted_arm(
    model: nn.Module,
    tok: Any,
    refs: Dict[str, Any],
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    *,
    arm_id: str,
    ctx_factory: Any,
    egress_cartridge: Optional[DBCartridge],
    batch_size: int,
    smoke: bool,
    keep_raw: bool = True,
) -> Dict[str, Any]:
    """Evaluate a single mounted arm on Instruct with exact restore check and raw vectors."""
    t0 = time.time()
    restore_diff = _measure_restore_diff(model, tok, refs["eval_ps"][0], ctx_factory())
    if restore_diff != 0.0:
        raise RuntimeError(f"[{arm_id}] Non-zero restore diff: {restore_diff}")

    gen_tok = 4 if smoke else 16
    mcq_tok = 4 if smoke else 8

    with ctx_factory():
        eval_preds = greedy_generate_batch(model, tok, refs["eval_ps"], max_new_tokens=gen_tok, batch_size=batch_size)
        eval_hits = [int(exact_match_norm(p, v)) for p, v in zip(eval_preds, refs["eval_vs"])]
        rf_hits = [h for h, o in zip(eval_hits, refs["eval_orders"]) if o == "rel_first"]
        ef_hits = [h for h, o in zip(eval_hits, refs["eval_orders"]) if o == "ent_first"]

        tr_preds = greedy_generate_batch(model, tok, refs["train_ps"], max_new_tokens=gen_tok, batch_size=batch_size)
        tr_hits = [int(exact_match_norm(p, v)) for p, v in zip(tr_preds, refs["train_vs"])]

        al_preds = greedy_generate_batch(model, tok, refs["alias_ps"], max_new_tokens=gen_tok, batch_size=batch_size)
        al_hits = [int(exact_match_norm(p, v)) for p, v in zip(al_preds, refs["alias_vs"])]

        old_preds = greedy_generate_batch(model, tok, refs["old_ps"], max_new_tokens=gen_tok, batch_size=batch_size)
        old_hits = [int(exact_match_norm(p, v)) for p, v in zip(old_preds, refs["old_vs"])]
        old_lp = compute_last_log_probs(model, tok, refs["old_ps"], batch_size=batch_size)
        old_dkl_vec = _kl_div_from_log_probs(refs["old_lp"], old_lp).numpy()

        ood_preds = greedy_generate_batch(model, tok, refs["ood_ps"], max_new_tokens=gen_tok, batch_size=batch_size)
        ood_leaks = [int(normalize_answer(p) in refs["in_val_norms"]) for p in ood_preds]
        ood_lp = compute_last_log_probs(model, tok, refs["ood_ps"], batch_size=batch_size)
        ood_dkl_vec = _kl_div_from_log_probs(refs["ood_lp"], ood_lp).numpy()

        prose_res = _compute_prose_token_dkl(
            model, tok, refs["l_eval"], ref_log_probs=refs["prose_ref_lps"], max_len=24 if smoke else 192
        )
        stream_res = _compute_stream_cloze_metrics(
            model,
            tok,
            refs["s2_items"],
            refs["sm_items"],
            ref_s2_bits=refs["stream_ref_s2_bits"],
            ref_sm_stored_bits=refs["stream_ref_sm_stored_bits"],
            ref_sm_ood_lps=refs["stream_ref_sm_ood_lps"],
        )

        r_acc = _score_mcq_acc(model, tok, refs["r_eval"], batch_size=batch_size, max_new_tokens=mcq_tok)
        f_acc = _score_mcq_acc(model, tok, refs["f_eval"], batch_size=batch_size, max_new_tokens=mcq_tok)

        chat_all_ps = refs["chat_old_ps"] + refs["chat_r_ps"]
        chat_lp = compute_last_log_probs(model, tok, chat_all_ps, batch_size=batch_size)
        chat_dkl_vec = _kl_div_from_log_probs(refs["chat_lp"], chat_lp).numpy()
        chat_old_preds = greedy_generate_batch(model, tok, refs["chat_old_ps"], max_new_tokens=gen_tok, batch_size=batch_size)
        chat_old_em = float(np.mean([int(exact_match_norm(p, v)) for p, v in zip(chat_old_preds, refs["chat_old_vs"])])) if refs["chat_old_vs"] else 0.0
        chat_r_preds = greedy_generate_batch(model, tok, refs["chat_r_ps"], max_new_tokens=mcq_tok, batch_size=batch_size)
        chat_r_acc = float(np.mean([
            _score_short_match(p, _item_target(it))
            for p, it in zip(chat_r_preds, refs["chat_r_items"])
        ])) if refs["chat_r_items"] else 0.0

    # Optional index-free LocalMidBandEgress (`p_2a`) diagnostic using exact cartridge deltas
    p2a_auroc = None
    if egress_cartridge is not None and not smoke:
        try:
            in_cal_facts = build_atomic_facts_from_records(flatten_facts(snapshot["in_db_entities"]), train_frames=FOUR_FRAMES)
            d2r = build_domain_to_rels(snapshot)
            cal_null_ps, _, _, _ = build_ood_eval_prompts(snapshot["cal_null_entities"], d2r, DEFAULT_CAL_FRAMES)
            kn_neg = build_known_ent_neg_cal(snapshot["in_db_entities"], snapshot["cal_neg_relations"], DEFAULT_CAL_FRAMES)
            egr = fit_local_midband_egress(
                model,
                tok,
                egress_cartridge,
                in_cal_facts,
                cal_null_ps,
                kn_neg,
                bench["F_cal"],
                batch_size=min(16, batch_size),
                index_free=True,
                use_composed_rel_write=True,
                calibrate_tau=True,
            )
            x_in = extract_local_egress_features(model, tok, egress_cartridge, refs["eval_ps"], batch_size=min(16, batch_size), use_composed_rel_write=True)
            x_od = extract_local_egress_features(model, tok, egress_cartridge, refs["ood_ps"], batch_size=min(16, batch_size), use_composed_rel_write=True)
            x_ol = extract_local_egress_features(model, tok, egress_cartridge, refs["old_ps"], batch_size=min(16, batch_size), use_composed_rel_write=True)
            p_in = egr.predict_from_features(x_in)[0]
            p_neg = np.concatenate([egr.predict_from_features(x_od)[0], egr.predict_from_features(x_ol)[0]])
            yy = np.concatenate([np.ones(len(p_in)), np.zeros(len(p_neg))])
            p2a_auroc = round(_safe_auroc(yy, np.concatenate([p_in, p_neg])), 4)
        except Exception as exc:
            print(f"[warn] [{arm_id}] p2a egress diagnostic failed: {exc}")
            p2a_auroc = None

    old_em = float(np.mean(old_hits)) if old_hits else 0.0
    old_ret = old_em / refs["old_base_em"] if refs["old_base_em"] > 0 else 1.0
    eval_em = float(np.mean(eval_hits)) if eval_hits else 0.0
    rec: Dict[str, Any] = {
        "arm_id": arm_id,
        "status": "ok",
        "max_abs_restore_diff": restore_diff,
        "eval_em": round(eval_em, 4),
        "eval_em_rel_first": round(float(np.mean(rf_hits)), 4) if rf_hits else 0.0,
        "eval_em_ent_first": round(float(np.mean(ef_hits)), 4) if ef_hits else 0.0,
        "train_em": round(float(np.mean(tr_hits)), 4) if tr_hits else 0.0,
        "alias_em": round(float(np.mean(al_hits)), 4) if al_hits else 0.0,
        "old_em": round(old_em, 4),
        "old_ret": round(old_ret, 4),
        "old_dkl": round(float(np.mean(old_dkl_vec)), 6),
        "ood_dkl": round(float(np.mean(ood_dkl_vec)), 6),
        "ood_in_db_val_leak": round(float(np.mean(ood_leaks)), 4) if ood_leaks else 0.0,
        "p2a_auroc_in_vs_ood_old": p2a_auroc,
        "l_pplx": round(prose_res["ppl"] / max(1e-12, refs["prose_base_ppl"]), 6),
        "l_dkl": round(prose_res["dkl_mean"], 6),
        "r_eval_acc": round(r_acc, 4),
        "f_eval_acc": round(f_acc, 4),
        "chat_dkl": round(float(np.mean(chat_dkl_vec)), 6),
        "chat_old_em": round(chat_old_em, 4),
        "chat_r_acc": round(chat_r_acc, 4),
        "stream_2stored": {
            "f1_1t": stream_res["s2_f1_1t"],
            "f2_1t": stream_res["s2_f2_1t"],
            "joint_1t": stream_res["s2_joint_1t"],
            "bits_gain_total": stream_res.get("s2_bits_gain_total", 0.0),
        },
        "stream_mixed": {
            "stored_1t": stream_res["sm_stored_1t"],
            "stored_bits_gain": stream_res.get("sm_stored_bits_gain", 0.0),
            "ood_dkl": stream_res.get("sm_ood_dkl", 0.0),
        },
        "eval_sec": round(time.time() - t0, 2),
    }
    rec["bad_finite"] = _count_bad_finite(rec)
    if keep_raw:
        rec["_raw"] = {
            "eval_hits": eval_hits,
            "old_hits": old_hits,
            "old_dkl_vec": old_dkl_vec.tolist(),
            "ood_dkl_vec": ood_dkl_vec.tolist(),
        }
    return rec


@torch.no_grad()
def _evaluate_gate_portability(
    model: nn.Module,
    tok: Any,
    gate: PreBandIngressGate,
    key_bank: StreamingKeyBank,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    refs: Dict[str, Any],
    *,
    label: str,
    smoke: bool,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Evaluate 1-pass `slda_k32` + `simhash_1layer_256bit` Gate on Instruct (zero-shot vs native)."""
    d2r = build_domain_to_rels(snapshot)
    pool5 = _cap_list(snapshot.get("pool5_queries", []), 2, smoke)
    pool5_ps = [str(it["prompt"]) for it in pool5]
    l_eval = refs["l_eval"]

    pos_lg, _ = gate.score_prompts(model, tok, refs["eval_ps"], batch_size=batch_size, use_tau=False)
    p5_lg, _ = gate.score_prompts(model, tok, pool5_ps, batch_size=batch_size, use_tau=False)
    pr_lg, _ = gate.score_prompts(model, tok, l_eval, batch_size=batch_size, use_tau=False)
    ood_lg, _ = gate.score_prompts(model, tok, refs["ood_ps"], batch_size=batch_size, use_tau=False)

    y_p5 = np.concatenate([np.ones(len(pos_lg)), np.zeros(len(p5_lg))])
    pool5_au = _safe_auroc(y_p5, np.concatenate([pos_lg, p5_lg])) if len(p5_lg) else 0.5
    prose_blk = float(np.mean(pr_lg < float(gate.tau_g_logit))) if len(pr_lg) else 0.0
    pos_fire = float(np.mean(pos_lg >= float(gate.tau_g_logit))) if len(pos_lg) else 0.0

    # Score SimHash entity key bank strictly excluding pos=0 (ADR-003)
    def _max_key_scores(prompts: Sequence[str]) -> np.ndarray:
        seqs, _ = extract_mlp_u_sequences(model, tok, prompts, key_bank.l_key, batch_size=batch_size)
        out = []
        for arr in seqs:
            u = torch.from_numpy(arr).unsqueeze(0)  # (1, T, d)
            s_t, _ = key_bank.score_key_tensor(u, use_tau=False)
            out.append(float(s_t[0, -1].item()) if s_t.shape[1] > 0 else -1.0)
        return np.asarray(out, dtype=np.float32)

    k_in = _max_key_scores(refs["eval_ps"])
    k_ood = _max_key_scores(refs["ood_ps"])
    k_old = _max_key_scores(refs["old_ps"])
    y_ko = np.concatenate([np.ones(len(k_in)), np.zeros(len(k_ood))])
    ood_key_au = _safe_auroc(y_ko, np.concatenate([k_in, k_ood])) if len(k_ood) else 0.5
    y_kol = np.concatenate([np.ones(len(k_in)), np.zeros(len(k_old))])
    old_key_au = _safe_auroc(y_kol, np.concatenate([k_in, k_old])) if len(k_old) else 0.5

    pass_in = (pos_lg >= float(gate.tau_g_logit)) & (k_in >= float(key_bank.tau_key))
    abstain_ood = float(np.mean(~((ood_lg >= float(gate.tau_g_logit)) & (k_ood >= float(key_bank.tau_key))))) if len(k_ood) else 0.0
    abstain_old = float(np.mean(~((gate.score_prompts(model, tok, refs["old_ps"], batch_size=batch_size, use_tau=False)[0] >= float(gate.tau_g_logit)) & (k_old >= float(key_bank.tau_key))))) if len(k_old) else 0.0

    return {
        "gate_source": label,
        "pool5_auroc": round(pool5_au, 4),
        "ood_key_auroc": round(ood_key_au, 4),
        "old_key_auroc": round(old_key_au, 4),
        "prose_block_rate": round(prose_blk, 4),
        "in_db_gate_pass_rate": round(float(np.mean(pass_in)), 4) if len(pass_in) else 0.0,
        "in_db_g_rel_pass_rate": round(pos_fire, 4),
        "ood_abstain_rate": round(abstain_ood, 4),
        "old_abstain_rate": round(abstain_old, 4),
        "tau_g_logit": round(float(gate.tau_g_logit), 4),
        "tau_key": round(float(key_bank.tau_key), 4),
        "pos0_excluded": bool(key_bank.pos0_excluded),
        "_pass_in_mask": pass_in.tolist(),
    }


def _apply_gate_to_arm_raw(
    arm_rec: Dict[str, Any],
    gate_eval: Dict[str, Any],
    old_base_hits: Sequence[int],
) -> Dict[str, Any]:
    raw = arm_rec.get("_raw") or {}
    eval_hits = raw.get("eval_hits", [])
    pass_in = gate_eval.get("_pass_in_mask", [])
    gated_em = (
        float(np.mean([h if p else 0 for h, p in zip(eval_hits, pass_in)]))
        if (eval_hits and len(eval_hits) == len(pass_in))
        else None
    )
    return {
        "gate_source": gate_eval["gate_source"],
        "ungated_eval_em": arm_rec["eval_em"],
        "gated_eval_em": round(gated_em, 4) if gated_em is not None else None,
        "pool5_auroc": gate_eval["pool5_auroc"],
        "ood_key_auroc": gate_eval["ood_key_auroc"],
        "prose_block_rate": gate_eval["prose_block_rate"],
        "ood_abstain_rate": gate_eval["ood_abstain_rate"],
        "old_abstain_rate": gate_eval["old_abstain_rate"],
        "in_db_gate_pass_rate": gate_eval["in_db_gate_pass_rate"],
    }


# ---------------------------------------------------------------------------
# Conditional 15-step `down_proj`-only Snap Fallback (triggered only if A3 < 0.85)
# ---------------------------------------------------------------------------

def _run_fast_down_snap(
    model: nn.Module,
    tok: Any,
    cart_base: DBCartridge,
    atomic_facts: Sequence[AtomicFact],
    *,
    steps: int = 15,
    lr: float = 1e-3,
    batch_size: int = 24,
    seed: int = 7,
) -> DBCartridge:
    """Quick target-only `down_proj` additive refinement initialized from `cart_base`."""
    torch.manual_seed(seed)
    dev = get_model_device(model)
    all_layers = get_transformer_layers(model)
    params = {}
    handles = []
    # Train additive residual delta_down on top of mounted cart_base
    for li in cart_base.layers:
        d_out, d_in = _get_proj_map(cart_base, int(li))["down_proj"].shape
        p = nn.Parameter(torch.zeros((d_out, d_in), dtype=torch.float32, device=dev))
        params[int(li)] = p
    opt = torch.optim.AdamW(list(params.values()), lr=lr, weight_decay=0.0)

    examples = [(qp, f.value) for f in atomic_facts for qp in f.train_qa_prompts]
    rng = np.random.default_rng(seed)

    with transplant_db(model, cart_base):
        for li in cart_base.layers:
            p_ref = params[int(li)]
            def _make_hk(p_loc: nn.Parameter):
                def _hk(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor) -> torch.Tensor:
                    return out + F.linear(inp[0].float(), p_loc).to(out.dtype)
                return _hk
            handles.append(all_layers[int(li)].mlp.down_proj.register_forward_hook(_make_hk(p_ref)))
        try:
            pad_id = _resolve_pad_id(tok)
            for _step in range(steps):
                idxs = rng.choice(len(examples), size=min(batch_size, len(examples)), replace=False)
                full_seqs, c_starts, lens = [], [], []
                for idx in idxs:
                    p_str, v_str = examples[int(idx)]
                    p_ids = tok.encode(p_str, add_special_tokens=True)
                    f_ids = tok.encode(p_str + " " + v_str, add_special_tokens=True)
                    if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
                        cs, full = len(p_ids), f_ids
                    else:
                        cs, full = len(p_ids), p_ids + tok.encode(" " + v_str, add_special_tokens=False)
                    full_seqs.append(full); c_starts.append(cs); lens.append(len(full))
                mlen = max(lens)
                in_ids = torch.full((len(full_seqs), mlen), pad_id, dtype=torch.long)
                amask = torch.zeros((len(full_seqs), mlen), dtype=torch.long)
                labels = torch.full((len(full_seqs), mlen), -100, dtype=torch.long)
                for bi, (s, cs) in enumerate(zip(full_seqs, c_starts)):
                    pad = mlen - len(s)
                    in_ids[bi, pad:] = torch.tensor(s, dtype=torch.long)
                    amask[bi, pad:] = 1
                    labels[bi, pad + cs :] = in_ids[bi, pad + cs :]
                opt.zero_grad(set_to_none=True)
                logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False).logits.float()
                loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.shape[-1]), labels[:, 1:].to(dev).reshape(-1), ignore_index=-100)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
                opt.step()
        finally:
            for h in handles:
                h.remove()

    new_proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    new_deltas: Dict[int, torch.Tensor] = {}
    for li in cart_base.layers:
        pm = {pr: t.detach().clone().cpu() for pr, t in _get_proj_map(cart_base, int(li)).items()}
        pm["down_proj"] = (pm["down_proj"].float() + params[int(li)].detach().cpu().float()).to(pm["down_proj"].dtype)
        new_proj_deltas[int(li)] = pm
        new_deltas[int(li)] = pm["down_proj"]
    meta = copy.deepcopy(cart_base.metadata)
    meta["snap_steps"] = steps
    return DBCartridge(
        name=f"{cart_base.name}_snap{steps}",
        method=cart_base.method,
        layers=list(cart_base.layers),
        deltas=new_deltas,
        proj_deltas=new_proj_deltas,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Verdicts & Statistical Comparisons
# ---------------------------------------------------------------------------

def _pair_stats(arm_a: Dict[str, Any], arm_b: Dict[str, Any], refs: Dict[str, Any], seed: int = 7) -> Dict[str, Any]:
    ra, rb = arm_a["_raw"], arm_b["_raw"]
    return {
        "eval_em_delta": round(arm_a["eval_em"] - arm_b["eval_em"], 4),
        "eval_em_mcnemar": mcnemar_exact_pvalue(ra["eval_hits"], rb["eval_hits"]),
        "old_em_delta": round(arm_a["old_em"] - arm_b["old_em"], 4),
        "old_em_mcnemar": mcnemar_exact_pvalue(ra["old_hits"], rb["old_hits"]),
        "old_dkl_boot": _paired_mean_diff_bootstrap(ra["old_dkl_vec"], rb["old_dkl_vec"], groups=refs["old_ents"], seed=seed),
        "ood_dkl_boot": _paired_mean_diff_bootstrap(ra["ood_dkl_vec"], rb["ood_dkl_vec"], groups=refs["ood_ents"], seed=seed),
        "l_pplx_delta": round(arm_a["l_pplx"] - arm_b["l_pplx"], 6),
    }


def _compute_verdicts(arms: Dict[str, Dict[str, Any]], geom: Dict[str, Any]) -> Dict[str, Any]:
    a1 = arms["A1_inst_van"]
    a2 = arms["A2_inst_revkl"]
    a3 = arms["A3_base_graft_van"]
    a4 = arms["A4_base_graft_revkl"]
    c0 = arms["C0_rand_sign_ctrl"]
    c1 = arms["C1_wrong_layer_ctrl"]

    h1a_pass = (
        a3["eval_em"] >= 0.85
        and (a3["eval_em"] - c0["eval_em"]) >= 0.50
        and (a3["eval_em"] - c1["eval_em"]) >= 0.50
    )

    def _drift_wins(graft: Dict[str, Any], native: Dict[str, Any]) -> Tuple[int, List[str]]:
        wins = []
        if graft["old_em"] > native["old_em"]:
            wins.append("old_em")
        if graft["old_dkl"] < native["old_dkl"]:
            wins.append("old_dkl")
        if graft["ood_dkl"] < native["ood_dkl"]:
            wins.append("ood_dkl")
        if graft["l_pplx"] < native["l_pplx"]:
            wins.append("l_pplx")
        return len(wins), wins

    w_van, wl_van = _drift_wins(a3, a1)
    w_rev, wl_rev = _drift_wins(a4, a2)
    norm_ratio_van = geom["base_vs_inst_van"]["ratio_a_over_b"]
    h1b_van = (w_van >= 2) and (abs(a3["eval_em"] - a1["eval_em"]) <= 0.05) and (norm_ratio_van >= 0.80)
    h1b_rev = (w_rev >= 2) and (abs(a4["eval_em"] - a2["eval_em"]) <= 0.05)

    # Best H2 subtraction arm among A6 (base weight_all) and A5 (inst weight_all)
    def _best_h2(prefix: str, base_arm: Dict[str, Any]) -> Dict[str, Any]:
        cands = [v for k, v in arms.items() if k.startswith(prefix)]
        valid = [v for v in cands if (base_arm["eval_em"] - v["eval_em"]) <= 0.05]
        winners = []
        for v in valid:
            ok_ood = v["ood_dkl"] <= 0.90 * base_arm["ood_dkl"]
            ok_old = v["old_dkl"] <= 0.90 * base_arm["old_dkl"]
            ok_ppl = (v["l_pplx"] - 1.0) <= 0.90 * max(1e-9, base_arm["l_pplx"] - 1.0)
            ok_s2 = v["stream_2stored"]["bits_gain_total"] > base_arm["stream_2stored"]["bits_gain_total"] + 1.0
            ok_s2_1t = v["stream_2stored"]["joint_1t"] > base_arm["stream_2stored"]["joint_1t"]
            if ok_ood or ok_old or ok_ppl or ok_s2 or ok_s2_1t:
                winners.append((v["arm_id"], [n for n, fl in [("ood_dkl", ok_ood), ("old_dkl", ok_old), ("l_pplx", ok_ppl), ("s2_bits", ok_s2), ("s2_1t", ok_s2_1t)] if fl]))
        best_ood = min(valid, key=lambda v: v["ood_dkl"])["arm_id"] if valid else None
        return {
            "n_within_5pp_em": len(valid),
            "best_ood_dkl_arm": best_ood,
            "passing_arms": [{"arm_id": aid, "improved": imps} for aid, imps in winners],
            "pass": bool(winners),
        }

    h2_base = _best_h2("A6_base_van_wsub_", a3)
    h2_inst = _best_h2("A5_inst_van_wsub_", a1)

    return {
        "H1a_base_to_instruct_transfer": "PASS" if h1a_pass else ("FAIL" if a3["eval_em"] < 0.70 else "BORDERLINE"),
        "H1a_details": {
            "A3_eval_em": a3["eval_em"],
            "C0_rand_sign_em": c0["eval_em"],
            "C1_wrong_layer_em": c1["eval_em"],
        },
        "H1b_reality_drift_van": "PASS" if h1b_van else "FAIL",
        "H1b_van_details": {
            "drift_wins": w_van,
            "winning_metrics": wl_van,
            "eval_em_delta_A3_minus_A1": round(a3["eval_em"] - a1["eval_em"], 4),
            "norm_ratio_base_over_inst": norm_ratio_van,
        },
        "H1b_reality_drift_revkl": "PASS" if h1b_rev else "FAIL",
        "H1b_revkl_details": {
            "drift_wins": w_rev,
            "winning_metrics": wl_rev,
            "eval_em_delta_A4_minus_A2": round(a4["eval_em"] - a2["eval_em"], 4),
        },
        "H2_replay_sub_base": "PASS" if h2_base["pass"] else "FAIL",
        "H2_base_details": h2_base,
        "H2_replay_sub_inst": "PASS" if h2_inst["pass"] else "FAIL",
        "H2_inst_details": h2_inst,
    }


def _strip_raw(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {k: {fk: fv for fk, fv in v.items() if fk != "_raw"} for k, v in arms.items()}


# ---------------------------------------------------------------------------
# Single-Run Driver & Multi-Seed Aggregator
# ---------------------------------------------------------------------------

def run_single(args: Any) -> Dict[str, Any]:
    t_all = time.time()
    out_path = Path(args.out)
    cache_dir = Path(args.cache_dir)
    smoke = bool(args.smoke)
    recipe_obj = resolve_recipe(args)
    seed = int(recipe_obj.seed)
    band = str(args.band)
    min_steps = 2 if smoke else int(args.min_steps)
    epochs = 1 if smoke else int(args.epochs)
    eval_bs = 4 if smoke else int(args.eval_batch_size)
    mb_size = 4 if smoke else int(args.micro_batch_size)

    snapshot = json.loads(Path(args.snapshot).read_text())
    ood_pool = json.loads(Path(args.ood_pool).read_text())
    bench = build_all_benchmarks()
    d2r = build_domain_to_rels(snapshot)

    disj_audit = audit_four_frame_disjointness(snapshot, bench)
    ood_sil_entities = ood_pool["ood_silence_entities"]
    ood_audit = audit_ood_silence_zero_overlap(snapshot, ood_sil_entities)
    rep_recs, atomic_rep_full, rep_audit = build_value_disjoint_replay_facts(snapshot, ood_pool, train_frames=FOUR_FRAMES)

    in_facts_full = flatten_facts(snapshot["in_db_entities"])
    atomic_in_full = build_atomic_facts_from_records(in_facts_full, train_frames=FOUR_FRAMES)

    if smoke:
        atomic_in = atomic_in_full[:2]
        atomic_rep = atomic_rep_full[:2]
        ood_sil_use = ood_sil_entities[:2]
        anchor_texts = [str(x) for x in bench["L_cal"][:2]] + [it.prompt for it in bench["R_cal"][:2]]
    else:
        atomic_in = atomic_in_full
        atomic_rep = atomic_rep_full
        ood_sil_use = ood_sil_entities
        anchor_texts = [str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]]
    ood_sil_p, ood_sil_e = build_ood_silence_prompts(ood_sil_use, d2r, frames=FOUR_FRAMES)

    s2_items = build_stream_2stored_passages_v2(snapshot["in_db_entities"], n_passages=2 if smoke else 48, seed=seed)
    sm_items = build_stream_mixed_passages_v2(snapshot["in_db_entities"], snapshot["ood_entities"], d2r, n_passages=2 if smoke else 48, seed=seed)

    # Record canonical recipe + explicit overrides
    recipe_log = resolve_recipe(args).record()
    recipe_log["step_matched_min_steps_override"] = min_steps

    # Resume support
    do_resume = bool(getattr(args, "resume", False) or getattr(args, "skip_existing", False))
    existing: Dict[str, Any] = {}
    if do_resume and out_path.exists():
        existing = json.loads(out_path.read_text())
        print(f"[resume] loaded existing {len(existing.get('arms', {}))} arms from {out_path}")

    # =====================================================================
    # PHASE A: Base Model (compile cartridges, eval base_on_base, fit Gate)
    # =====================================================================
    base_model, base_tok = load_model_fp32_allow_download(args.base_model)
    base_n_layers = len(get_transformer_layers(base_model))
    base_vocab_len = len(base_tok)
    base_d = int(base_model.config.hidden_size)
    db_layers = resolve_depth_bands(args.base_model, base_n_layers)[band]
    print(f"[phase A] base={args.base_model} band={band} db_layers={db_layers}")

    cal_align_texts = _cap_list([str(x) for x in bench["L_cal"]], 4, smoke)
    acts_base = capture_all_layer_pre_mlp_mean(base_model, base_tok, cal_align_texts, batch_size=min(8, eval_bs))

    c_base_van, t_bv = _train_or_load_cartridge(
        base_model, base_tok, args.base_model, atomic_in, db_layers, anchor_texts,
        band=band, cart_name="C_base_van", recipe_name="exp22_4f_vanilla",
        ood_prompts=None, ood_entities=None, seed=seed, min_steps=min_steps, epochs=epochs,
        micro_batch_size=mb_size, cache_dir=cache_dir, smoke=smoke, force_retrain=args.force_retrain,
    )
    c_base_rev, t_br = _train_or_load_cartridge(
        base_model, base_tok, args.base_model, atomic_in, db_layers, anchor_texts,
        band=band, cart_name="C_base_revkl", recipe_name="exp22_4f_revkl",
        ood_prompts=ood_sil_p, ood_entities=ood_sil_e, seed=seed, min_steps=min_steps, epochs=epochs,
        micro_batch_size=mb_size, cache_dir=cache_dir, smoke=smoke, force_retrain=args.force_retrain,
    )
    c_base_rep, t_bp = _train_or_load_cartridge(
        base_model, base_tok, args.base_model, atomic_rep, db_layers, anchor_texts,
        band=band, cart_name="C_base_replay", recipe_name="exp22_4f_vanilla",
        ood_prompts=None, ood_entities=None, seed=seed, min_steps=min_steps, epochs=epochs,
        micro_batch_size=mb_size, cache_dir=cache_dir, smoke=smoke, force_retrain=args.force_retrain,
    )

    # Sanity check: bare_base + base_on_base
    bob_facts = _cap_list(in_facts_full, 2, smoke)
    bob_gen_tok = 4 if smoke else 16
    bob_ps = [qp for f in bob_facts for qp in f["eval_qas"]]
    bob_vs = [f["value"] for f in bob_facts for _ in f["eval_qas"]]
    bare_base_preds = greedy_generate_batch(base_model, base_tok, bob_ps, max_new_tokens=bob_gen_tok, batch_size=eval_bs)
    bare_base_em = float(np.mean([int(exact_match_norm(p, v)) for p, v in zip(bare_base_preds, bob_vs)]))
    with transplant_db(base_model, c_base_van):
        bob_van_preds = greedy_generate_batch(base_model, base_tok, bob_ps, max_new_tokens=bob_gen_tok, batch_size=eval_bs)
    bob_van_em = float(np.mean([int(exact_match_norm(p, v)) for p, v in zip(bob_van_preds, bob_vs)]))
    with transplant_db(base_model, c_base_rev):
        bob_rev_preds = greedy_generate_batch(base_model, base_tok, bob_ps, max_new_tokens=bob_gen_tok, batch_size=eval_bs)
    bob_rev_em = float(np.mean([int(exact_match_norm(p, v)) for p, v in zip(bob_rev_preds, bob_vs)]))
    base_sanity = {
        "bare_base_eval_em": round(bare_base_em, 4),
        "base_on_base_van_eval_em": round(bob_van_em, 4),
        "base_on_base_revkl_eval_em": round(bob_rev_em, 4),
    }
    print(f"[phase A sanity] {base_sanity}")

    # Fit Base-side 1-pass Gate (`slda_k32` @ l_rel + `simhash_1layer_256bit` @ l_key=1)
    snap_gate = snapshot
    bench_gate = bench
    if smoke:
        snap_gate = dict(snapshot)
        snap_gate["cal_null_entities"] = snapshot["cal_null_entities"][:1]
        snap_gate["in_db_entities"] = snapshot["in_db_entities"][:2]
        snap_gate["stored_relations"] = snapshot["stored_relations"][:2]
        snap_gate["cal_neg_relations"] = snapshot["cal_neg_relations"][:2]
        bench_gate = dict(bench)
        bench_gate["L_cal"] = list(bench["L_cal"][:2])
    cal_in_ps = [qp for f in flatten_facts(snap_gate["in_db_entities"]) for qp in f["cal_qas"]]
    cal_null_ps, _, _, _ = build_ood_eval_prompts(snap_gate["cal_null_entities"], d2r, DEFAULT_CAL_FRAMES)
    if smoke:
        base_gate = _fit_slda_gate_smoke(base_model, base_tok, snap_gate, bench_gate, db_layers, max_rank=32, seed=seed, batch_size=min(16, eval_bs))
    else:
        base_gate = _fit_slda_gate(base_model, base_tok, snap_gate, bench_gate, db_layers, max_rank=32, seed=seed, batch_size=min(16, eval_bs))
    base_key_bank = build_streaming_key_bank(
        base_model, base_tok, snap_gate["in_db_entities"], cal_in_ps, cal_null_ps,
        [str(x) for x in bench_gate["L_cal"]], l_key=1, mode="simhash_1layer_256bit",
        batch_size=min(16, eval_bs),
    )

    del base_model
    _free_gpu()

    # =====================================================================
    # PHASE B: Instruct Model (diagnostics, matched cartridges, graft sweep)
    # =====================================================================
    inst_model, inst_tok = load_model_fp32_allow_download(args.instruct_model)
    inst_n_layers = len(get_transformer_layers(inst_model))
    inst_d = int(inst_model.config.hidden_size)
    if inst_n_layers != base_n_layers or inst_d != base_d:
        raise RuntimeError(f"Base/Instruct shape mismatch: ({base_n_layers}, {base_d}) vs ({inst_n_layers}, {inst_d})")
    if len(inst_tok) != base_vocab_len:
        print(f"[warn] tokenizer len differs: base={base_vocab_len} vs inst={len(inst_tok)}")

    weight_drift = compute_base_instruct_weight_drift(args.base_model, inst_model)
    acts_inst = capture_all_layer_pre_mlp_mean(inst_model, inst_tok, cal_align_texts, batch_size=min(8, eval_bs))
    act_cos_rows = compute_activation_cosine_by_layer(acts_base, acts_inst)
    del acts_base, acts_inst

    c_inst_van, t_iv = _train_or_load_cartridge(
        inst_model, inst_tok, args.instruct_model, atomic_in, db_layers, anchor_texts,
        band=band, cart_name="C_inst_van", recipe_name="exp22_4f_vanilla",
        ood_prompts=None, ood_entities=None, seed=seed, min_steps=min_steps, epochs=epochs,
        micro_batch_size=mb_size, cache_dir=cache_dir, smoke=smoke, force_retrain=args.force_retrain,
    )
    c_inst_rev, t_ir = _train_or_load_cartridge(
        inst_model, inst_tok, args.instruct_model, atomic_in, db_layers, anchor_texts,
        band=band, cart_name="C_inst_revkl", recipe_name="exp22_4f_revkl",
        ood_prompts=ood_sil_p, ood_entities=ood_sil_e, seed=seed, min_steps=min_steps, epochs=epochs,
        micro_batch_size=mb_size, cache_dir=cache_dir, smoke=smoke, force_retrain=args.force_retrain,
    )
    c_inst_rep, t_ip = _train_or_load_cartridge(
        inst_model, inst_tok, args.instruct_model, atomic_rep, db_layers, anchor_texts,
        band=band, cart_name="C_inst_replay", recipe_name="exp22_4f_vanilla",
        ood_prompts=None, ood_entities=None, seed=seed, min_steps=min_steps, epochs=epochs,
        micro_batch_size=mb_size, cache_dir=cache_dir, smoke=smoke, force_retrain=args.force_retrain,
    )

    if smoke:
        inst_gate = _fit_slda_gate_smoke(inst_model, inst_tok, snap_gate, bench_gate, db_layers, max_rank=32, seed=seed, batch_size=min(16, eval_bs))
    else:
        inst_gate = _fit_slda_gate(inst_model, inst_tok, snap_gate, bench_gate, db_layers, max_rank=32, seed=seed, batch_size=min(16, eval_bs))
    inst_key_bank = build_streaming_key_bank(
        inst_model, inst_tok, snap_gate["in_db_entities"], cal_in_ps, cal_null_ps,
        [str(x) for x in bench_gate["L_cal"]], l_key=1, mode="simhash_1layer_256bit",
        batch_size=min(16, eval_bs),
    )

    geom = {
        "base_vs_inst_van": _cartridge_pair_cosine(c_base_van, c_inst_van),
        "base_vs_inst_revkl": _cartridge_pair_cosine(c_base_rev, c_inst_rev),
        "base_fact_vs_replay": cartridge_geometry_stats(c_base_van, c_base_rep),
        "inst_fact_vs_replay": cartridge_geometry_stats(c_inst_van, c_inst_rep),
        "base_revkl_vs_replay": cartridge_geometry_stats(c_base_rev, c_base_rep),
    }

    refs = _capture_bare_instruct_refs(
        inst_model, inst_tok, snapshot, bench, s2_items, sm_items, smoke=smoke, batch_size=eval_bs
    )

    # Assemble full arm matrix
    @contextmanager
    def _noop() -> Iterator[None]:
        yield

    c_rand = make_random_sign_control(c_base_van, seed=seed + 1000)
    c_wrong = make_wrong_layer_control(c_base_van, inst_n_layers)

    arm_plan: List[Tuple[str, Any, Optional[DBCartridge]]] = [
        ("A0_bare_instruct", lambda: _noop(), None),
        ("C0_rand_sign_ctrl", lambda: transplant_db(inst_model, c_rand), None),
        ("C1_wrong_layer_ctrl", lambda: transplant_db(inst_model, c_wrong), None),
        ("A1_inst_van", lambda: transplant_db(inst_model, c_inst_van), c_inst_van),
        ("A2_inst_revkl", lambda: transplant_db(inst_model, c_inst_rev), c_inst_rev),
        ("A3_base_graft_van", lambda: transplant_db(inst_model, c_base_van), c_base_van),
        ("A4_base_graft_revkl", lambda: transplant_db(inst_model, c_base_rev), c_base_rev),
    ]
    c_full = (0.50,) if smoke else (0.25, 0.50, 0.75, 1.00)
    c_tri = (0.50,) if smoke else (0.25, 0.50, 0.75)
    c_rev = (0.50,) if smoke else (0.25, 0.50)
    for c_val in c_full:
        cc = subtract_cartridges_weight(c_inst_van, c_inst_rep, c_val, projs=DEFAULT_PROJS)
        arm_plan.append((f"A5_inst_van_wsub_c{c_val:.2f}", (lambda _c=cc: transplant_db(inst_model, _c)), cc))
    for c_val in c_full:
        cc = subtract_cartridges_weight(c_base_van, c_base_rep, c_val, projs=DEFAULT_PROJS)
        arm_plan.append((f"A6_base_van_wsub_c{c_val:.2f}", (lambda _c=cc: transplant_db(inst_model, _c)), cc))
    for c_val in c_tri:
        cc = subtract_cartridges_weight(c_base_van, c_base_rep, c_val, projs=("down_proj",))
        arm_plan.append((f"A7_base_van_downsub_c{c_val:.2f}", (lambda _c=cc: transplant_db(inst_model, _c)), None))
    for c_val in c_tri:
        arm_plan.append((
            f"A8_base_van_outsub_c{c_val:.2f}",
            (lambda _cv=c_val: mount_output_branch_subtract(inst_model, c_base_van, c_base_rep, _cv)),
            None,
        ))
    for c_val in c_rev:
        cc = subtract_cartridges_weight(c_base_rev, c_base_rep, c_val, projs=DEFAULT_PROJS)
        arm_plan.append((f"A9_base_revkl_wsub_c{c_val:.2f}", (lambda _c=cc: transplant_db(inst_model, _c)), None))

    arms: Dict[str, Dict[str, Any]] = {}
    if do_resume and existing.get("arms"):
        for k, v in existing["arms"].items():
            if v.get("status") == "ok" and "_raw" in v:
                arms[k] = v

    result: Dict[str, Any] = {
        **make_result_header("exp27_base_instruct_grafting", args),
        "experiment": "exp27_base_instruct_grafting",
        "base_model": args.base_model,
        "instruct_model": args.instruct_model,
        "band": band,
        "db_layers": db_layers,
        "seed": seed,
        "dtype": "float32",
        "smoke": smoke,
        "recipe": recipe_log,
        "audits": {
            "four_frame_disjoint": disj_audit,
            "ood_silence_zero_overlap": ood_audit,
            "replay_value_disjoint": rep_audit,
            "base_vocab_len": base_vocab_len,
            "inst_vocab_len": len(inst_tok),
            "n_layers": inst_n_layers,
            "hidden_size": inst_d,
        },
        "base_sanity": base_sanity,
        "train_times_sec": {
            "C_base_van": t_bv,
            "C_base_revkl": t_br,
            "C_base_replay": t_bp,
            "C_inst_van": t_iv,
            "C_inst_revkl": t_ir,
            "C_inst_replay": t_ip,
        },
        "cartridge_metadata": {
            "C_base_van": {k: v for k, v in c_base_van.metadata.items() if k not in ("K_train", "a_anchor_mean")},
            "C_base_revkl": {k: v for k, v in c_base_rev.metadata.items() if k not in ("K_train", "a_anchor_mean")},
            "C_base_replay": {k: v for k, v in c_base_rep.metadata.items() if k not in ("K_train", "a_anchor_mean")},
            "C_inst_van": {k: v for k, v in c_inst_van.metadata.items() if k not in ("K_train", "a_anchor_mean")},
            "C_inst_revkl": {k: v for k, v in c_inst_rev.metadata.items() if k not in ("K_train", "a_anchor_mean")},
            "C_inst_replay": {k: v for k, v in c_inst_rep.metadata.items() if k not in ("K_train", "a_anchor_mean")},
        },
        "geometry": geom,
        "base_instruct_weight_drift": weight_drift,
        "base_instruct_activation_cosine": act_cos_rows,
        "arms": {},
    }

    for arm_id, ctx_factory, egr_cart in arm_plan:
        if arm_id in arms:
            print(f"[skip] {arm_id} (already done)")
            continue
        rec = _evaluate_mounted_arm(
            inst_model, inst_tok, refs, snapshot, bench,
            arm_id=arm_id, ctx_factory=ctx_factory, egress_cartridge=egr_cart,
            batch_size=eval_bs, smoke=smoke, keep_raw=True,
        )
        arms[arm_id] = rec
        print(
            f"[arm] {arm_id:<26} em={rec['eval_em']:.4f} (rf={rec['eval_em_rel_first']:.3f}/ef={rec['eval_em_ent_first']:.3f}) "
            f"old_em={rec['old_em']:.3f} old_dkl={rec['old_dkl']:.4f} ood_dkl={rec['ood_dkl']:.4f} "
            f"pplx={rec['l_pplx']:.4f} s2_bits={rec['stream_2stored']['bits_gain_total']:+.2f} "
            f"chat_dkl={rec['chat_dkl']:.4f} restore={rec['max_abs_restore_diff']} ({rec['eval_sec']:.1f}s)"
        )
        result["arms"] = _strip_raw(arms)
        save_json_atomic(out_path, result)

    # Conditional 15-step `down_proj` snap fallback if A3_base_graft_van < 0.85
    if (not args.skip_snap) and (not smoke) and arms["A3_base_graft_van"]["eval_em"] < 0.85:
        print(f"[snap] A3 eval_em={arms['A3_base_graft_van']['eval_em']:.4f} < 0.85; running 15-step down_proj snap...")
        c_snap = _run_fast_down_snap(inst_model, inst_tok, c_base_van, atomic_in, steps=15, lr=1e-3, batch_size=24, seed=seed)
        snap_rec = _evaluate_mounted_arm(
            inst_model, inst_tok, refs, snapshot, bench,
            arm_id="A3s_base_graft_van_snap15", ctx_factory=lambda: transplant_db(inst_model, c_snap),
            egress_cartridge=c_snap, batch_size=eval_bs, smoke=smoke, keep_raw=True,
        )
        arms["A3s_base_graft_van_snap15"] = snap_rec
        print(f"[snap done] em={snap_rec['eval_em']:.4f} old_dkl={snap_rec['old_dkl']:.4f} ood_dkl={snap_rec['ood_dkl']:.4f}")

    # End-to-end 1-pass Gate portability evaluation (`Instruct` native vs `Base` zero-shot)
    gate_eval_inst = _evaluate_gate_portability(
        inst_model, inst_tok, inst_gate, inst_key_bank, snapshot, bench, refs,
        label="instruct_fitted", smoke=smoke, batch_size=min(16, eval_bs),
    )
    gate_eval_base = _evaluate_gate_portability(
        inst_model, inst_tok, base_gate, base_key_bank, snapshot, bench, refs,
        label="base_transferred_zero_shot", smoke=smoke, batch_size=min(16, eval_bs),
    )
    a6_cands = [arms[k] for k in arms if k.startswith("A6_base_van_wsub_")]
    a6_valid = [r for r in a6_cands if r["eval_em"] >= arms["A3_base_graft_van"]["eval_em"] - 0.05]
    best_a6_id = (min(a6_valid, key=lambda r: r["ood_dkl"]) if a6_valid else max(a6_cands, key=lambda r: r["eval_em"]))["arm_id"]
    gate_compat: Dict[str, Any] = {}
    for target_id in ("A1_inst_van", "A2_inst_revkl", "A3_base_graft_van", "A4_base_graft_revkl", best_a6_id):
        gate_compat[target_id] = {
            "instruct_gate": _apply_gate_to_arm_raw(arms[target_id], gate_eval_inst, refs["old_base_hits"]),
            "base_gate_zero_shot": _apply_gate_to_arm_raw(arms[target_id], gate_eval_base, refs["old_base_hits"]),
        }

    # Exact paired statistical comparisons
    a5_cands = [arms[k] for k in arms if k.startswith("A5_inst_van_wsub_")]
    a5_valid = [r for r in a5_cands if r["eval_em"] >= arms["A1_inst_van"]["eval_em"] - 0.05]
    best_a5_id = (min(a5_valid, key=lambda r: r["ood_dkl"]) if a5_valid else max(a5_cands, key=lambda r: r["eval_em"]))["arm_id"]
    stats = {
        "A3_vs_A1_van": _pair_stats(arms["A3_base_graft_van"], arms["A1_inst_van"], refs, seed=seed),
        "A4_vs_A2_revkl": _pair_stats(arms["A4_base_graft_revkl"], arms["A2_inst_revkl"], refs, seed=seed),
        f"{best_a6_id}_vs_A3": _pair_stats(arms[best_a6_id], arms["A3_base_graft_van"], refs, seed=seed),
        f"{best_a5_id}_vs_A1": _pair_stats(arms[best_a5_id], arms["A1_inst_van"], refs, seed=seed),
    }

    verdicts = _compute_verdicts(arms, geom)
    result["arms"] = _strip_raw(arms)
    result["gate_portability"] = {
        "instruct_fitted": {k: v for k, v in gate_eval_inst.items() if k != "_pass_in_mask"},
        "base_transferred_zero_shot": {k: v for k, v in gate_eval_base.items() if k != "_pass_in_mask"},
        "by_arm": gate_compat,
    }
    result["paired_stats"] = stats
    result["verdicts"] = verdicts
    result["total_wall_sec"] = round(time.time() - t_all, 2)
    result["bad_finite"] = _count_bad_finite(result)
    save_json_atomic(out_path, result)
    print(f"[done] {out_path} wall={result['total_wall_sec']}s bad_finite={result['bad_finite']} verdicts={json.dumps({k: v for k, v in verdicts.items() if isinstance(v, str)})}")
    return result


def aggregate_reports(paths: Sequence[str], out_path: Path) -> Dict[str, Any]:
    """Aggregate multi-seed exp27 JSON reports into mean +/- std summary JSON."""
    docs = [json.loads(Path(p).read_text()) for p in paths]
    by_pair: Dict[str, List[Dict[str, Any]]] = {}
    for d in docs:
        key = f"{_model_slug(d['base_model'])}__{d['band']}"
        by_pair.setdefault(key, []).append(d)

    metrics = [
        "eval_em", "eval_em_rel_first", "eval_em_ent_first", "train_em", "alias_em",
        "old_em", "old_ret", "old_dkl", "ood_dkl", "ood_in_db_val_leak",
        "l_pplx", "l_dkl", "r_eval_acc", "f_eval_acc", "chat_dkl", "chat_old_em", "chat_r_acc",
    ]
    summary: Dict[str, Any] = {
        "experiment": "exp27_base_instruct_grafting_summary",
        "n_reports": len(docs),
        "sources": list(paths),
        "groups": {},
    }
    for key, gdocs in sorted(by_pair.items()):
        arm_names = sorted({a for d in gdocs for a in d["arms"].keys()})
        arm_agg: Dict[str, Any] = {}
        for an in arm_names:
            recs = [d["arms"][an] for d in gdocs if an in d["arms"]]
            row: Dict[str, Any] = {"n_seeds": len(recs)}
            for m in metrics:
                vals = [float(r[m]) for r in recs if r.get(m) is not None]
                if vals:
                    row[m] = {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5)}
            s2_bits = [float(r["stream_2stored"]["bits_gain_total"]) for r in recs]
            s2_1t = [float(r["stream_2stored"]["joint_1t"]) for r in recs]
            sm_ood = [float(r["stream_mixed"]["ood_dkl"]) for r in recs]
            row["s2_bits_gain_total"] = {"mean": round(float(np.mean(s2_bits)), 4), "std": round(float(np.std(s2_bits, ddof=1)) if len(s2_bits) > 1 else 0.0, 4)}
            row["s2_joint_1t"] = {"mean": round(float(np.mean(s2_1t)), 4), "std": round(float(np.std(s2_1t, ddof=1)) if len(s2_1t) > 1 else 0.0, 4)}
            row["sm_ood_dkl"] = {"mean": round(float(np.mean(sm_ood)), 6), "std": round(float(np.std(sm_ood, ddof=1)) if len(sm_ood) > 1 else 0.0, 6)}
            arm_agg[an] = row

        g_inst = [d["gate_portability"]["instruct_fitted"] for d in gdocs if "gate_portability" in d]
        g_base = [d["gate_portability"]["base_transferred_zero_shot"] for d in gdocs if "gate_portability" in d]
        summary["groups"][key] = {
            "base_model": gdocs[0]["base_model"],
            "instruct_model": gdocs[0]["instruct_model"],
            "band": gdocs[0]["band"],
            "seeds": [d["seed"] for d in gdocs],
            "n_seeds": len(gdocs),
            "bad_finite_total": sum(int(d.get("bad_finite", 0)) for d in gdocs),
            "verdicts_per_seed": [d.get("verdicts", {}) for d in gdocs],
            "arms": arm_agg,
            "gate_portability_mean": {
                "instruct_fitted": {m: round(float(np.mean([g[m] for g in g_inst])), 4) for m in ("pool5_auroc", "ood_key_auroc", "old_key_auroc", "prose_block_rate", "in_db_gate_pass_rate", "ood_abstain_rate")} if g_inst else {},
                "base_transferred_zero_shot": {m: round(float(np.mean([g[m] for g in g_base])), 4) for m in ("pool5_auroc", "ood_key_auroc", "old_key_auroc", "prose_block_rate", "in_db_gate_pass_rate", "ood_abstain_rate")} if g_base else {},
            },
        }
    save_json_atomic(out_path, summary)
    print(f"[aggregated] {len(docs)} reports -> {out_path}")
    return summary


def build_parser() -> Any:
    ap = make_exp_parser("exp27: Base->Instruct Cartridge Grafting & Wrapper-Replay Subtraction")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--instruct-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--band", default="early_mid", choices=("early_mid", "late_mid"))
    ap.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    ap.add_argument("--ood-pool", default=str(DEFAULT_OOD_POOL))
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--force-retrain", action="store_true")
    ap.add_argument("--skip-snap", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Resume from existing --out JSON checkpoint if present")
    ap.add_argument("--aggregate", nargs="+", default=None, help="Aggregate multiple exp27 JSON files instead of running.")
    # make_exp_parser already registers --recipe and recipe override flags.
    # Step-matched override so 261-fact replay matches 360-fact in_db at 720 optimizer steps.
    ap.set_defaults(dtype="float32", min_steps=720, epochs=24, micro_batch_size=48)
    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.aggregate:
        aggregate_reports(args.aggregate, Path(args.out))
        return 0
    if args.micro_batch_size is None:
        args.micro_batch_size = 16 if "1.5b" in args.instruct_model.lower() else 48
    if args.min_steps is None:
        args.min_steps = 720
    if args.epochs is None:
        args.epochs = 24
    run_single(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
