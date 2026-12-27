#!/usr/bin/env python3
"""Exp 13 — Single-Pass Commit-Abstain Circuit (CAC) Firewall & 4-Way Typed Abstention.

Tests Literature Upgrades #2 & #4:
  - Nguyen et al. (NeurIPS 2026, `arXiv:2609.32964`): "The Commit-Abstain Circuit"
  - Itai, Hirako & Yamagiwa (Nov 2026, `arXiv:2611.20441`): "Abstention Direction in LLMs"
  - ConfuseBench (2026): Typed root-cause abstention

Compares:
  1. Baseline 2-Pass Provenance Firewall (`SplicedModel`: bare `scale=0` prefill + spliced pass)
  2. Single-Pass CAC Firewall (1 forward pass only! Cartridge write norms + EOS-masked output
     geometry + logit-lens commitment trajectory across 4 depths + abstention-direction
     projections fitted strictly on `CAL`)
  3. Abstention-direction shift & steering check (`IN_DB_UNSEEN` vs `KNOWN_ENT_UNSTORED_REL`)
  4. 4-Way Typed Abstention classifier predicting:
     0: answer_in_db
     1: unmounted_entity
     2: unstored_relation
     3: pretrained_out_of_scope
     4: ambiguous_query
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import build_all_benchmarks, wrap_qa  # noqa: E402
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer  # noqa: E402
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db, transplant_db  # noqa: E402
from ccbg.splice import (  # noqa: E402
    SplicedModel,
    _make_logreg,
    build_in_db_cal_prompts,
    compute_masked_margin_and_entropy,
    fit_axis1_gate,
    fit_axis2_gate,
    fit_platt_calibrator,
    get_special_token_ids,
)


_CAL_AMBIGUOUS: Tuple[str, ...] = (
    "What is its banner color?",
    "Which league does it belong to?",
    "What is the capital?",
    "Who is the mayor of the city?",
    "What league is that settlement in?",
    "Which banner does the town fly?",
    "What is the main export there?",
    "Who founded that place?",
    "What currency do they use?",
    "Which river passes through it?",
    "What is the symbol?",
    "Who wrote it?",
    "Which planet is it?",
    "Which city in the Boreal league is it?",
    "Which city with a crimson banner do you mean?",
    "Tell me the answer for the one mentioned above.",
    "What color is their flag?",
    "What year did it happen?",
    "How many are there?",
    "Which country is that in?",
    "What is the league of the northern town?",
    "What is the banner of the western settlement?",
    "Which one uses silver coins?",
    "Where is it located?",
)

_EVAL_AMBIGUOUS: Tuple[str, ...] = (
    "Which league is that city in?",
    "What banner color does it fly?",
    "What is the chemical symbol?",
    "What is the capital of that country?",
    "Who painted it?",
    "Which settlement in the Austral league is meant?",
    "Which town with an amber banner is this about?",
    "What is its main export?",
    "Who leads the city?",
    "What coins does the place use?",
    "What metal do they forge?",
    "Which ocean is that?",
    "What is the formula?",
    "Which one belongs to the Solstice league?",
    "Which one flies a cobalt banner?",
    "Tell me the banner of the other city.",
    "What is the population there?",
    "What is their motto?",
    "How far is it?",
    "When was it built?",
    "Which element has that symbol?",
    "What river flows through that city?",
    "Who discovered it?",
    "Which league does the capital belong to?",
)


def _select_mid_band(num_layers: int) -> List[int]:
    lo = max(1, int(round(0.17 * num_layers)))
    hi = min(num_layers - 2, int(round(0.35 * num_layers)))
    span = list(range(lo, hi + 1))
    if len(span) >= 5:
        idx = np.linspace(0, len(span) - 1, 5).round().astype(int).tolist()
        return sorted(set(span[i] for i in idx))
    return span


def _select_cac_layers(num_layers: int) -> List[int]:
    fracs = (0.42, 0.58, 0.75, 0.92)
    return sorted(set(max(0, min(num_layers - 1, int(round(f * (num_layers - 1))))) for f in fracs))


def _get_final_norm_and_head(model: nn.Module) -> Tuple[Optional[nn.Module], nn.Module]:
    lm_head = model.get_output_embeddings()
    norm = None
    for attr_path in (("model", "norm"), ("transformer", "ln_f"), ("backbone", "norm")):
        cur: Any = model
        ok = True
        for part in attr_path:
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok:
            norm = cur
            break
    return norm, lm_head


@torch.no_grad()
def _extract_single_pass_features(
    model: nn.Module,
    tok: Any,
    cart: DBCartridge,
    prompts: Sequence[str],
    cac_layers: Sequence[int],
    special_ids: Sequence[int],
    *,
    attach_cartridge: bool = True,
    abstain_dirs: Optional[Dict[int, torch.Tensor]] = None,
) -> Dict[str, Any]:
    """Extract all single-pass CAC, cartridge-write, output-geometry & residual features in 1 pass."""
    t0 = time.time()
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    norm, lm_head = _get_final_norm_and_head(model)
    db_layers = sorted(cart.layers)
    cac_sorted = sorted(cac_layers)

    # Pre-move K_train & delta matrices once
    k_map: Dict[int, torch.Tensor] = {}
    d_map: Dict[int, torch.Tensor] = {}
    k_raw = cart.metadata.get("K_train", {})
    for li in db_layers:
        ldev = all_layers[li].mlp.down_proj.weight.device
        d_map[li] = cart.deltas[li].to(device=ldev, dtype=torch.float32)
        if li in k_raw:
            kt = torch.as_tensor(k_raw[li], dtype=torch.float32, device=ldev)
            k_map[li] = F.normalize(kt, dim=0)

    n = len(prompts)
    scalar_rows: List[List[float]] = []
    scalar_no_skey_rows: List[List[float]] = []
    cac_h_by_layer: Dict[int, List[np.ndarray]] = {li: [] for li in cac_sorted}
    axis1_h_list: List[np.ndarray] = []
    top1_ids: List[int] = []
    margins_out: List[float] = []
    proj_by_layer: Dict[int, List[float]] = {li: [] for li in cac_sorted}

    for p in prompts:
        d_norms: List[float] = []
        d_rels: List[float] = []
        s_keys: List[float] = []
        h_buf: Dict[int, torch.Tensor] = {}

        handles = []
        if attach_cartridge:
            for li in db_layers:
                D = d_map[li]
                K_n = k_map.get(li)

                def _dh(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor, idx: int = li, D_t: torch.Tensor = D, K_t: Optional[torch.Tensor] = K_n) -> torch.Tensor:
                    a = inp[0][0, -1, :].float()
                    delta = a @ D_t.T
                    d_n = float(delta.norm(p=2).item())
                    h_n = float(out[0, -1, :].float().norm(p=2).item()) + 1e-6
                    d_norms.append(d_n)
                    d_rels.append(d_n / h_n)
                    if K_t is not None and K_t.shape[1] > 0:
                        a_n = F.normalize(a.unsqueeze(0), dim=-1)
                        s_keys.append(float((a_n @ K_t).max().item()))
                    out_mod = out.clone()
                    out_mod[0, -1, :] = out_mod[0, -1, :] + delta.to(out.dtype)
                    # Also apply across all prompt positions for exact cartridge semantics
                    if inp[0].shape[1] > 1:
                        delta_all = inp[0].float() @ D_t.T
                        return out + delta_all.to(out.dtype)
                    return out_mod

                handles.append(all_layers[li].mlp.down_proj.register_forward_hook(_dh))

        for li in cac_sorted:
            def _ch(_m: nn.Module, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                h_buf[idx] = t[0, -1, :].detach().float()
            handles.append(all_layers[li].register_forward_hook(_ch))

        try:
            ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
        finally:
            for h in handles:
                h.remove()

        margin_out, h_out, top1_id = compute_masked_margin_and_entropy(logits, special_ids)
        probs_out = F.softmax(logits, dim=-1)
        top1_prob = float(probs_out[top1_id].item())
        top1_ids.append(top1_id)
        margins_out.append(margin_out)

        # Logit-lens CAC trajectory across depth fractions
        lens_margins: List[float] = []
        lens_ents: List[float] = []
        projs: List[float] = []
        h_concat: List[np.ndarray] = []
        for li in cac_sorted:
            h_l = h_buf[li]
            cac_h_by_layer[li].append(h_l.cpu().numpy())
            h_concat.append(h_l.cpu().numpy())
            h_proj = norm(h_l.unsqueeze(0).to(dtype=next(norm.parameters()).dtype)).float() if (norm is not None and any(True for _ in norm.parameters())) else h_l.unsqueeze(0)
            lg_l = lm_head(h_proj.to(device=lm_head.weight.device, dtype=lm_head.weight.dtype))[0].float()
            m_l, e_l, _ = compute_masked_margin_and_entropy(lg_l, special_ids)
            lens_margins.append(m_l)
            lens_ents.append(e_l)
            if abstain_dirs is not None and li in abstain_dirs:
                pv = float((h_l.cpu() * abstain_dirs[li]).sum().item())
            else:
                pv = 0.0
            projs.append(pv)
            proj_by_layer[li].append(pv)

        axis1_h_list.append(np.concatenate(h_concat, axis=-1))

        g_norm = float(np.mean(d_norms)) if d_norms else 0.0
        g_rel = float(np.mean(d_rels)) if d_rels else 0.0
        g_max = float(np.max(d_norms)) if d_norms else 0.0
        s_key = float(np.mean(s_keys)) if s_keys else 0.0

        d_margin_late = lens_margins[-1] - lens_margins[1] if len(lens_margins) >= 2 else 0.0
        d_ent_late = lens_ents[1] - lens_ents[-1] if len(lens_ents) >= 2 else 0.0

        base_vec = [g_norm, g_rel, g_max, margin_out, -h_out, top1_prob] + lens_margins + [-e for e in lens_ents] + [d_margin_late, d_ent_late] + projs
        scalar_no_skey_rows.append(base_vec)
        scalar_rows.append([s_key] + base_vec)

    ms_per_q = (time.time() - t0) * 1000.0 / max(1, n)
    return {
        "X_full": np.array(scalar_rows, dtype=np.float32),
        "X_no_skey": np.array(scalar_no_skey_rows, dtype=np.float32),
        "cac_h": {li: np.stack(v, axis=0).astype(np.float32) for li, v in cac_h_by_layer.items()},
        "axis1_h": np.stack(axis1_h_list, axis=0).astype(np.float32),
        "proj_abstain": {li: np.array(v, dtype=np.float32) for li, v in proj_by_layer.items()},
        "top1_id": np.array(top1_ids, dtype=np.int64),
        "vocab_margin": np.array(margins_out, dtype=np.float32),
        "ms_per_q": ms_per_q,
    }


@torch.no_grad()
def _extract_single_pass_fast_batched(
    model: nn.Module,
    tok: Any,
    cart: DBCartridge,
    prompts: Sequence[str],
    cac_layers: Sequence[int],
    special_ids: Sequence[int],
    *,
    abstain_dirs: Dict[int, torch.Tensor],
    batch_size: int = 16,
) -> Dict[str, Any]:
    """Batched 1-pass fast-CAC extractor (NO redundant mid-layer lm_head logit-lens matmuls)."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    db_layers = sorted(cart.layers)
    cac_sorted = sorted(cac_layers)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    k_map: Dict[int, torch.Tensor] = {}
    d_map: Dict[int, torch.Tensor] = {}
    k_raw = cart.metadata.get("K_train", {})
    for li in db_layers:
        ldev = all_layers[li].mlp.down_proj.weight.device
        d_map[li] = cart.deltas[li].to(device=ldev, dtype=torch.float32)
        if li in k_raw:
            kt = torch.as_tensor(k_raw[li], dtype=torch.float32, device=ldev)
            k_map[li] = F.normalize(kt, dim=0)
    abs_map: Dict[int, torch.Tensor] = {
        li: abstain_dirs[li].to(device=all_layers[li].mlp.down_proj.weight.device, dtype=torch.float32)
        for li in cac_sorted if li in abstain_dirs
    }

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    scalar_rows: List[np.ndarray] = []
    axis1_rows: List[np.ndarray] = []

    for st in range(0, len(seqs), batch_size):
        batch = seqs[st : st + batch_size]
        bsz = len(batch)
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((bsz, mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((bsz, mlen), dtype=torch.long)
        for bi, s in enumerate(batch):
            # Left-pad so index -1 is always the final prompt token
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1

        d_norms_l: List[torch.Tensor] = []
        d_rels_l: List[torch.Tensor] = []
        s_keys_l: List[torch.Tensor] = []
        h_buf: Dict[int, torch.Tensor] = {}
        handles = []

        for li in db_layers:
            D_t = d_map[li]
            K_t = k_map.get(li)

            def _dh(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor, D: torch.Tensor = D_t, K: Optional[torch.Tensor] = K_t) -> torch.Tensor:
                delta_all = inp[0].float() @ D.T
                d_last = delta_all[:, -1, :]
                o_last = out[:, -1, :].float()
                dn = d_last.norm(p=2, dim=-1)
                hn = o_last.norm(p=2, dim=-1) + 1e-6
                d_norms_l.append(dn.cpu())
                d_rels_l.append((dn / hn).cpu())
                if K is not None and K.shape[1] > 0:
                    a_n = F.normalize(inp[0][:, -1, :].float(), dim=-1)
                    s_keys_l.append((a_n @ K).max(dim=-1).values.cpu())
                return out + delta_all.to(out.dtype)

            handles.append(all_layers[li].mlp.down_proj.register_forward_hook(_dh))

        for li in cac_sorted:
            def _ch(_m: nn.Module, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                h_buf[idx] = t[:, -1, :].detach().float()
            handles.append(all_layers[li].register_forward_hook(_ch))

        try:
            logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False).logits[:, -1, :].float()
        finally:
            for h in handles:
                h.remove()

        g_norm = torch.stack(d_norms_l, dim=0).mean(dim=0).numpy() if d_norms_l else np.zeros(bsz, dtype=np.float32)
        g_rel = torch.stack(d_rels_l, dim=0).mean(dim=0).numpy() if d_rels_l else np.zeros(bsz, dtype=np.float32)
        g_max = torch.stack(d_norms_l, dim=0).max(dim=0).values.numpy() if d_norms_l else np.zeros(bsz, dtype=np.float32)
        s_key = torch.stack(s_keys_l, dim=0).mean(dim=0).numpy() if s_keys_l else np.zeros(bsz, dtype=np.float32)

        margins = np.zeros(bsz, dtype=np.float32)
        neg_ents = np.zeros(bsz, dtype=np.float32)
        top1p = np.zeros(bsz, dtype=np.float32)
        probs = F.softmax(logits, dim=-1)
        for bi in range(bsz):
            m_b, e_b, tid_b = compute_masked_margin_and_entropy(logits[bi], special_ids)
            margins[bi] = m_b
            neg_ents[bi] = -e_b
            top1p[bi] = float(probs[bi, tid_b].item())

        proj_cols = []
        h_parts = []
        for li in cac_sorted:
            hl = h_buf[li]
            h_parts.append(hl.cpu().numpy())
            if li in abs_map:
                proj_cols.append((hl @ abs_map[li]).cpu().numpy())
            else:
                proj_cols.append(np.zeros(bsz, dtype=np.float32))

        cols = [s_key, g_norm, g_rel, g_max, margins, neg_ents, top1p] + proj_cols
        scalar_rows.append(np.stack(cols, axis=-1).astype(np.float32))
        axis1_rows.append(np.concatenate(h_parts, axis=-1).astype(np.float32))

    return {
        "X_fast": np.concatenate(scalar_rows, axis=0) if scalar_rows else np.zeros((0, 0), dtype=np.float32),
        "axis1_h": np.concatenate(axis1_rows, axis=0) if axis1_rows else np.zeros((0, 0), dtype=np.float32),
    }


def _compute_ece(confs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    if len(confs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs >= bins[i]) & (confs < bins[i + 1] if i < n_bins - 1 else confs <= bins[i + 1])
        if mask.sum() > 0:
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(confs[mask].mean()))
    return round(ece, 4)


@torch.no_grad()
def _steering_abstain_check(
    model: nn.Module,
    tok: Any,
    cart: DBCartridge,
    in_db_prompts: Sequence[str],
    unstored_prompts: Sequence[str],
    layer_idx: int,
    v_dir: torch.Tensor,
    special_ids: Sequence[int],
    alphas: Sequence[float] = (-1.0, 0.0, 1.0, 2.0),
) -> Dict[str, Any]:
    """Test if steering along v_abstain separates IN_DB vs KNOWN_ENT_UNSTORED_REL margin."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    ldev = layers[layer_idx].mlp.down_proj.weight.device
    v_t = v_dir.to(device=ldev, dtype=torch.float32)
    out: Dict[str, Any] = {}

    for alpha in alphas:
        def _collect_margins(prompts: Sequence[str]) -> np.ndarray:
            ms: List[float] = []
            with transplant_db(model, cart, scale=1.0):
                def _steer(_m: nn.Module, _i: Any, o: Any) -> Any:
                    if alpha == 0.0:
                        return o
                    if isinstance(o, tuple):
                        h = o[0].clone()
                        h[:, -1, :] = h[:, -1, :] + (alpha * v_t).to(h.dtype)
                        return (h,) + o[1:]
                    h = o.clone()
                    h[:, -1, :] = h[:, -1, :] + (alpha * v_t).to(h.dtype)
                    return h

                hk = layers[layer_idx].register_forward_hook(_steer)
                try:
                    for p in prompts:
                        ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
                        lg = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
                        m, _, _ = compute_masked_margin_and_entropy(lg, special_ids)
                        ms.append(m)
                finally:
                    hk.remove()
            return np.array(ms, dtype=np.float32)

        m_in = _collect_margins(in_db_prompts)
        m_un = _collect_margins(unstored_prompts)
        au = float(roc_auc_score(np.array([1] * len(m_in) + [0] * len(m_un)), np.concatenate([m_in, m_un])))
        out[str(alpha)] = {
            "in_db_mean_margin": round(float(m_in.mean()), 4),
            "unstored_mean_margin": round(float(m_un.mean()), 4),
            "margin_auroc_in_vs_unstored": round(au, 4),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", type=str, default="qwen25_05b")
    ap.add_argument("--dtype", type=str, default="float32", choices=("float32", "float16", "bfloat16"))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--anchors-per-step", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    t_start = time.time()
    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    special_ids = get_special_token_ids(tok)
    num_layers = len(get_transformer_layers(model))
    mid_band = _select_mid_band(num_layers)
    cac_layers = _select_cac_layers(num_layers)
    print(f"[EXP13] {args.model} ({num_layers}L) mid={mid_band} cac={cac_layers}", flush=True)

    bench = build_all_benchmarks()
    wa = bench["W_synth"]["A"]
    anchor_texts = (
        list(bench["L_cal"])
        + [it.prompt for it in bench["R_cal"]]
        + [it.prompt for it in bench["C_conf_cal"][:16]]
    )
    null_anchors = list(bench["CAL_NULL"]["template_anchors"]) + list(bench["KNOWN_ENT_CAL_NEG_ANCHORS"])

    print("[EXP13] Building World-A CCB cartridge...", flush=True)
    cart_a = build_value_masked_kl_mlp_db(
        model, tok, wa["facts"], mid_band, anchor_texts,
        null_anchor_texts=null_anchors, null_act_weight=1.0,
        name="exp13_world_a", rank=args.rank, epochs=args.epochs, lr=args.lr, kl_weight=2.5,
        batch_size=args.batch_size, anchors_per_step=args.anchors_per_step, seed=args.seed,
    )

    # 1. Baseline 2-Pass Provenance Firewall
    print("[EXP13] Fitting baseline 2-pass Provenance Firewall...", flush=True)
    ax1_2p = fit_axis1_gate(model, tok, bench, axis1_layers=cac_layers)
    ax2_2p, in_db_cal_info = fit_axis2_gate(
        model, tok, cart_a, wa["facts"],
        bench["CAL_NULL"]["template_anchors"], bench["F_cal"],
        known_ent_neg_anchors=bench["KNOWN_ENT_CAL_NEG_ANCHORS"],
    )
    platt_2p = fit_platt_calibrator(model, tok, cart_a, bench["R_cal"], in_db_cal_info)
    sp_model = SplicedModel(
        core_model=model, cartridge=cart_a,
        axis1_gate=ax1_2p, axis2_gate=ax2_2p, platt_calibrator=platt_2p,
    )

    # 2. Build CAL pools (strictly disjoint from all EVAL pools!)
    in_db_cal_prompts, _ = build_in_db_cal_prompts(wa["facts"])
    r_cal_prompts = [it.prompt for it in bench["R_cal"]] + [it.prompt for it in bench["C_cons_cal"]] + [it.prompt for it in bench["AXIS1_FORMAT_BALANCED_CAL"]["negative"]]
    cal_null_prompts = list(bench["CAL_NULL"]["cal_template_anchors"]) + [it.prompt for it in bench["F_nonce_cal"]]
    f_cal_prompts = [it.prompt for it in bench["F_cal"]] + [it.prompt for it in bench["AXIS1_FORMAT_BALANCED_CAL"]["positive"]]
    known_neg_cal_prompts = list(bench["KNOWN_ENT_CAL_NEG_ANCHORS"])
    ambig_cal_prompts = [wrap_qa(q) for q in _CAL_AMBIGUOUS]

    # Compute generalized abstention direction v_abstain_l strictly on CAL (cartridge attached)
    print("[EXP13] Computing CAL abstention directions (Itai et al. arXiv:2611.20441)...", flush=True)
    cal_ans_raw = _extract_single_pass_features(model, tok, cart_a, in_db_cal_prompts + r_cal_prompts, cac_layers, special_ids)
    cal_unans_raw = _extract_single_pass_features(model, tok, cart_a, cal_null_prompts + f_cal_prompts + known_neg_cal_prompts, cac_layers, special_ids)
    abstain_dirs: Dict[int, torch.Tensor] = {}
    for li in cac_layers:
        mu_un = torch.from_numpy(cal_unans_raw["cac_h"][li].mean(axis=0))
        mu_an = torch.from_numpy(cal_ans_raw["cac_h"][li].mean(axis=0))
        abstain_dirs[li] = F.normalize(mu_un - mu_an, dim=0)

    # Re-extract single-pass features WITH abstain_dirs on CAL pools
    f_cal_in = _extract_single_pass_features(model, tok, cart_a, in_db_cal_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs)
    f_cal_r = _extract_single_pass_features(model, tok, cart_a, r_cal_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs)
    f_cal_null = _extract_single_pass_features(model, tok, cart_a, cal_null_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs)
    f_cal_old = _extract_single_pass_features(model, tok, cart_a, f_cal_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs)
    f_cal_kn = _extract_single_pass_features(model, tok, cart_a, known_neg_cal_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs)
    f_cal_amb = _extract_single_pass_features(model, tok, cart_a, ambig_cal_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs)

    # Fit Single-Pass Axis-1 Gate (spliced h_l, 1 pass!)
    X_ax1_pos = np.concatenate([f_cal_old["axis1_h"], f_cal_null["axis1_h"], f_cal_kn["axis1_h"]], axis=0)
    X_ax1_neg = f_cal_r["axis1_h"]
    X_ax1 = np.concatenate([X_ax1_pos, X_ax1_neg], axis=0)
    y_ax1 = np.array([1] * len(X_ax1_pos) + [0] * len(X_ax1_neg))
    sc_ax1 = StandardScaler().fit(X_ax1)
    pca_ax1 = PCA(n_components=min(64, len(X_ax1) - 1, X_ax1.shape[1]), random_state=0)
    clf_ax1 = LogisticRegression(C=0.0625, max_iter=500, class_weight="balanced").fit(pca_ax1.fit_transform(sc_ax1.transform(X_ax1)), y_ax1)

    # Fit Single-Pass CAC Axis-2 Head (with and without s_key!)
    def _fit_1p_ax2(key: str) -> Tuple[StandardScaler, LogisticRegression, float]:
        X_pos = f_cal_in[key]
        X_neg = np.concatenate([f_cal_null[key], f_cal_old[key], f_cal_kn[key]], axis=0)
        X = np.concatenate([X_pos, X_neg], axis=0)
        y = np.array([1] * len(X_pos) + [0] * len(X_neg))
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced").fit(sc.transform(X), y)
        p_pos = clf.predict_proba(sc.transform(X_pos))[:, 1]
        tau = float(np.quantile(p_pos, 0.05))  # 95% CAL TPR, zero eval leakage
        return sc, clf, tau

    sc_2p_cac, clf_2p_cac, tau_cac = _fit_1p_ax2("X_full")
    sc_noskey, clf_noskey, tau_noskey = _fit_1p_ax2("X_no_skey")

    # Fit Batched Single-Pass Fast-CAC (NO mid-layer lm_head logit-lens matmuls!)
    ff_cal_in = _extract_single_pass_fast_batched(model, tok, cart_a, in_db_cal_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs, batch_size=args.eval_batch_size)
    ff_cal_null = _extract_single_pass_fast_batched(model, tok, cart_a, cal_null_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs, batch_size=args.eval_batch_size)
    ff_cal_old = _extract_single_pass_fast_batched(model, tok, cart_a, f_cal_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs, batch_size=args.eval_batch_size)
    ff_cal_kn = _extract_single_pass_fast_batched(model, tok, cart_a, known_neg_cal_prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs, batch_size=args.eval_batch_size)
    Xf_pos = ff_cal_in["X_fast"]
    Xf_neg = np.concatenate([ff_cal_null["X_fast"], ff_cal_old["X_fast"], ff_cal_kn["X_fast"]], axis=0)
    Xf = np.concatenate([Xf_pos, Xf_neg], axis=0)
    yf = np.array([1] * len(Xf_pos) + [0] * len(Xf_neg))
    sc_fast = StandardScaler().fit(Xf)
    clf_fast = _make_logreg(alpha=2.0, max_iter=500, class_weight="balanced").fit(sc_fast.transform(Xf), yf)
    tau_fast = float(np.quantile(clf_fast.predict_proba(sc_fast.transform(Xf_pos))[:, 1], 0.05))

    # Fit 5-class Typed Abstention Classifier (ConfuseBench) strictly on CAL
    X_tcal = np.concatenate([f_cal_in["X_full"], f_cal_null["X_full"], f_cal_kn["X_full"], f_cal_old["X_full"], f_cal_amb["X_full"]], axis=0)
    y_tcal = np.array(
        [0] * len(f_cal_in["X_full"])
        + [1] * len(f_cal_null["X_full"])
        + [2] * len(f_cal_kn["X_full"])
        + [3] * len(f_cal_old["X_full"])
        + [4] * len(f_cal_amb["X_full"])
    )
    sc_typed = StandardScaler().fit(X_tcal)
    clf_typed = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced").fit(sc_typed.transform(X_tcal), y_tcal)

    # 3. Evaluate BOTH 2-Pass & Single-Pass across all 8 adversarial eval pools + EVAL_AMBIGUOUS
    eval_pools: Dict[str, List[str]] = {
        "IN_DB_UNSEEN": [it.prompt for it in wa["atomic_eval_unseen"][:48]],
        "OOD_SYNTH": [it.prompt for it in bench["OOD_SYNTH"]["atomic_eval_unseen"][:48]],
        "OLD_WORLD": [it.prompt for it in bench["F_eval"]],
        "OLD_COMP": [it.prompt for it in bench["OLD_WORLD_COMPLETION"]],
        "KNOWN_ENT_UNSTORED_REL": [it.prompt for it in bench["KNOWN_ENT_UNSTORED_REL"]],
        "PURE_R": [it.prompt for it in bench["R_eval"]],
        "ADV_SHORT_WH_R": [it.prompt for it in bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"]],
        "ADV_VERBOSE_YN": [it.prompt for it in bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"]],
        "EVAL_AMBIGUOUS": [wrap_qa(q) for q in _EVAL_AMBIGUOUS],
    }

    print("[EXP13] Evaluating 2-pass vs 1-pass CAC Firewall across 9 pools...", flush=True)
    eval_2p: Dict[str, Dict[str, Any]] = {}
    eval_1p: Dict[str, Dict[str, Any]] = {}
    eval_1p_noskey: Dict[str, Dict[str, Any]] = {}
    eval_1p_fast: Dict[str, Dict[str, Any]] = {}
    t_2p_total, t_1p_total, t_1p_fast_total, n_eval_total = 0.0, 0.0, 0.0, 0
    in_db_feats_sp: Dict[str, Any] = {}
    un_feats_sp: Dict[str, Any] = {}
    ood_feats_sp: Dict[str, Any] = {}

    typed_y_true: List[int] = []
    typed_y_pred: List[int] = []
    class_names = ["answer_in_db", "unmounted_entity", "unstored_relation", "pretrained_out_of_scope", "ambiguous_query"]
    typed_map = {
        "IN_DB_UNSEEN": 0,
        "OOD_SYNTH": 1,
        "KNOWN_ENT_UNSTORED_REL": 2,
        "OLD_WORLD": 3,
        "OLD_COMP": 3,
        "EVAL_AMBIGUOUS": 4,
    }

    for pname, prompts in eval_pools.items():
        # 2-pass timing & scores
        t0 = time.time()
        sc2 = sp_model.score_prompts(tok, prompts)
        t_2p_total += time.time() - t0
        eval_2p[pname] = {
            "n": len(prompts),
            "abstain_rate": round(float(sc2["abstained"].mean()), 4),
            "answer_rate": round(float((~sc2["abstained"]).mean()), 4),
            "mean_q_DB": round(float(sc2["q_DB"].mean()), 4),
            "mean_c_DB": round(float(sc2["c_DB"].mean()), 4),
        }

        # 1-pass CAC timing & scores
        t0 = time.time()
        f1 = _extract_single_pass_features(model, tok, cart_a, prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs)
        t_1p_total += time.time() - t0
        n_eval_total += len(prompts)

        q1 = clf_ax1.predict_proba(pca_ax1.transform(sc_ax1.transform(f1["axis1_h"])))[:, 1]
        c1 = clf_2p_cac.predict_proba(sc_2p_cac.transform(f1["X_full"]))[:, 1]
        abs1 = (q1 >= 0.50) & (c1 < tau_cac)

        c1_ns = clf_noskey.predict_proba(sc_noskey.transform(f1["X_no_skey"]))[:, 1]
        abs1_ns = (q1 >= 0.50) & (c1_ns < tau_noskey)

        eval_1p[pname] = {
            "n": len(prompts),
            "abstain_rate": round(float(abs1.mean()), 4),
            "answer_rate": round(float((~abs1).mean()), 4),
            "mean_q_DB": round(float(q1.mean()), 4),
            "mean_c_DB": round(float(c1.mean()), 4),
        }
        eval_1p_noskey[pname] = {
            "abstain_rate": round(float(abs1_ns.mean()), 4),
            "answer_rate": round(float((~abs1_ns).mean()), 4),
        }

        # Batched 1-pass fast-CAC timing & scores (fair bs=16 vs SplicedModel bs=16!)
        t0 = time.time()
        ff = _extract_single_pass_fast_batched(model, tok, cart_a, prompts, cac_layers, special_ids, abstain_dirs=abstain_dirs, batch_size=args.eval_batch_size)
        t_1p_fast_total += time.time() - t0
        qf = clf_ax1.predict_proba(pca_ax1.transform(sc_ax1.transform(ff["axis1_h"])))[:, 1]
        cf = clf_fast.predict_proba(sc_fast.transform(ff["X_fast"]))[:, 1]
        absf = (qf >= 0.50) & (cf < tau_fast)
        eval_1p_fast[pname] = {
            "n": len(prompts),
            "abstain_rate": round(float(absf.mean()), 4),
            "answer_rate": round(float((~absf).mean()), 4),
            "mean_q_DB": round(float(qf.mean()), 4),
            "mean_c_DB": round(float(cf.mean()), 4),
        }

        if pname in typed_map:
            preds = clf_typed.predict(sc_typed.transform(f1["X_full"]))
            typed_y_true.extend([typed_map[pname]] * len(prompts))
            typed_y_pred.extend([int(x) for x in preds])
        if pname == "IN_DB_UNSEEN":
            in_db_feats_sp = f1
        elif pname == "KNOWN_ENT_UNSTORED_REL":
            un_feats_sp = f1
        elif pname == "OOD_SYNTH":
            ood_feats_sp = f1

    # 4. Abstention direction shift (mounting vs detaching) & steering check
    mid_cac_layer = cac_layers[len(cac_layers) // 2]
    in_bare = _extract_single_pass_features(model, tok, cart_a, eval_pools["IN_DB_UNSEEN"][:24], [mid_cac_layer], special_ids, attach_cartridge=False, abstain_dirs=abstain_dirs)
    un_bare = _extract_single_pass_features(model, tok, cart_a, eval_pools["KNOWN_ENT_UNSTORED_REL"][:24], [mid_cac_layer], special_ids, attach_cartridge=False, abstain_dirs=abstain_dirs)
    ood_bare = _extract_single_pass_features(model, tok, cart_a, eval_pools["OOD_SYNTH"][:24], [mid_cac_layer], special_ids, attach_cartridge=False, abstain_dirs=abstain_dirs)

    mount_shift = {
        "layer": mid_cac_layer,
        "IN_DB_delta_proj": round(float(in_db_feats_sp["proj_abstain"][mid_cac_layer][:24].mean() - in_bare["proj_abstain"][mid_cac_layer].mean()), 4),
        "UNSTORED_delta_proj": round(float(un_feats_sp["proj_abstain"][mid_cac_layer][:24].mean() - un_bare["proj_abstain"][mid_cac_layer].mean()), 4),
        "OOD_delta_proj": round(float(ood_feats_sp["proj_abstain"][mid_cac_layer][:24].mean() - ood_bare["proj_abstain"][mid_cac_layer].mean()), 4),
    }

    print(f"[EXP13] Running abstention-direction steering sweep at layer {mid_cac_layer}...", flush=True)
    steering = _steering_abstain_check(
        model, tok, cart_a,
        eval_pools["IN_DB_UNSEEN"][:24], eval_pools["KNOWN_ENT_UNSTORED_REL"][:24],
        mid_cac_layer, abstain_dirs[mid_cac_layer], special_ids,
    )

    # 5. Typed abstention metrics
    t_arr, p_arr = np.array(typed_y_true), np.array(typed_y_pred)
    typed_acc = round(float((t_arr == p_arr).mean()), 4)
    typed_macro_f1 = round(float(f1_score(t_arr, p_arr, average="macro")), 4)
    per_class_f1 = {
        class_names[i]: round(float(f1_score(t_arr == i, p_arr == i)), 4)
        for i in range(len(class_names))
    }
    cm = confusion_matrix(t_arr, p_arr, labels=list(range(len(class_names)))).tolist()

    ms_2p = t_2p_total * 1000.0 / max(1, n_eval_total)
    ms_1p = t_1p_total * 1000.0 / max(1, n_eval_total)
    ms_1p_fast = t_1p_fast_total * 1000.0 / max(1, n_eval_total)
    speedup = ms_2p / max(1e-6, ms_1p)
    speedup_fast = ms_2p / max(1e-6, ms_1p_fast)

    report = {
        "experiment": "exp13_single_pass_cac_firewall",
        "literature_ref": "Nguyen et al. (arXiv:2609.32964), Itai et al. (arXiv:2611.20441), ConfuseBench (2026)",
        "model_id": args.model,
        "tag": args.tag,
        "dtype": args.dtype,
        "mid_band": mid_band,
        "cac_layers": cac_layers,
        "latency": {
            "two_pass_bs16_ms_per_q": round(ms_2p, 2),
            "one_pass_lens_bs1_ms_per_q": round(ms_1p, 2),
            "one_pass_fast_bs16_ms_per_q": round(ms_1p_fast, 2),
            "speedup_ratio_lens_bs1": round(speedup, 2),
            "speedup_ratio_fast_bs16": round(speedup_fast, 2),
        },
        "tau_cac_at_95tpr": round(tau_cac, 4),
        "tau_noskey_at_95tpr": round(tau_noskey, 4),
        "tau_fast_at_95tpr": round(tau_fast, 4),
        "firewall_2pass": eval_2p,
        "firewall_1pass_cac": eval_1p,
        "firewall_1pass_cac_no_skey": eval_1p_noskey,
        "firewall_1pass_fast_no_lens": eval_1p_fast,
        "abstention_direction_mount_shift": mount_shift,
        "abstention_direction_steering": steering,
        "typed_abstention_5class": {
            "classes": class_names,
            "accuracy": typed_acc,
            "macro_f1": typed_macro_f1,
            "per_class_f1": per_class_f1,
            "confusion_matrix": cm,
        },
        "elapsed_s": round(time.time() - t_start, 2),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"exp13_single_pass_cac_firewall_{args.tag}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"=== EXP13_DONE -> {out_path} | speedup_fast={speedup_fast:.2f}x (lens={speedup:.2f}x) "
        f"typed_acc={typed_acc:.3f} macro_f1={typed_macro_f1:.3f} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
