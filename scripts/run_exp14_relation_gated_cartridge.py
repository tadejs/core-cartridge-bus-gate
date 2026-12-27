#!/usr/bin/env python3
"""Exp 14 — Relation-Before-Entity Bleed Asymmetry & Relation-Gated Cartridges.

Tests Literature Upgrade #3 (Divyansh Agarwal, ICML 2026 MI Workshop, `arXiv:2609.17537`,
"Relation Before Entity: Deferred Commitment in Language Model Factual Recall"):
  - Diagnostic A: Compare bleed rate, delta norm, and delta KL on RELATION-FIRST vs.
    ENTITY-FIRST unstored-relation prompts for positive-only (`C_pos_only`) vs.
    negative-anchored (`C_neg_anchored`) CCB cartridges.
  - Upgrade B: Fit a tiny (<4 KB) Relation-Conditioned Cartridge Gate `g_rel(x) in (0, 1)`
    on strictly `CAL_NULL` entities (ZERO `IN_DB` entities used to train the gate!) reading
    the pre-mid-band residual state `h_{l_pre}` and mid-band relation state `h_{l_mid}`.
    Test whether scaling `C_pos_only`'s delta by `g_rel(x)` eliminates unstored-relation
    bleed in BOTH prompt orders without enumerating per-entity negative predicates!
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
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer  # noqa: E402
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db, transplant_db  # noqa: E402
from ccbg.splice import compute_masked_margin_and_entropy, get_special_token_ids  # noqa: E402


_STORED_VALUES_A = ("Boreal", "Austral", "Solstice", "crimson", "amber", "cobalt")
_UNSTORED_EVAL_RELS: Tuple[Tuple[str, str, str], ...] = (
    ("export", "What is the main export of {ent}?", "{ent}'s main export is"),
    ("mayor", "Who is the mayor of {ent}?", "{ent}'s mayor is"),
    ("currency", "What currency is used in {ent}?", "{ent}'s currency is"),
    ("population", "What is the population of {ent}?", "{ent}'s population is"),
)
_CAL_NEG_RELS: Tuple[Tuple[str, str, str], ...] = (
    ("founder", "Who is the founder of {ent}?", "{ent}'s founder is"),
    ("river", "Which river flows through {ent}?", "{ent}'s main river is"),
    ("motto", "What is the motto of {ent}?", "{ent}'s motto is"),
    ("climate", "What is the climate of {ent}?", "{ent}'s climate is"),
    ("port", "What is the primary port of {ent}?", "{ent}'s primary port is"),
)


def _select_mid_band(num_layers: int) -> List[int]:
    lo = max(1, int(round(0.17 * num_layers)))
    hi = min(num_layers - 2, int(round(0.35 * num_layers)))
    span = list(range(lo, hi + 1))
    if len(span) >= 5:
        idx = np.linspace(0, len(span) - 1, 5).round().astype(int).tolist()
        return sorted(set(span[i] for i in idx))
    return span


@torch.no_grad()
def _extract_rel_hidden(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_pre: int,
    layer_mid: int,
) -> np.ndarray:
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    feats: List[np.ndarray] = []
    for p in prompts:
        buf: Dict[int, torch.Tensor] = {}
        handles = []
        for li in (layer_pre, layer_mid):
            def _h(_m: nn.Module, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf[idx] = t[0, -1, :].detach().float().cpu()
            handles.append(layers[li].register_forward_hook(_h))
        try:
            ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            _ = model(input_ids=ids, use_cache=False)
        finally:
            for h in handles:
                h.remove()
        feats.append(torch.cat([buf[layer_pre], buf[layer_mid]], dim=-1).numpy())
    return np.stack(feats, axis=0).astype(np.float32)


@torch.no_grad()
def _eval_bleed_and_norm(
    model: nn.Module,
    tok: Any,
    cart: DBCartridge,
    prompts: Sequence[str],
    stored_val_token_ids: Sequence[int],
    special_ids: Sequence[int],
    *,
    gate_scales: Sequence[float] | None = None,
) -> Dict[str, float]:
    """Measure bleed rate, cartridge delta L2 norm, and KL vs bare M_core on `prompts`."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    stored_set = set(int(i) for i in stored_val_token_ids)

    bleed_hits = 0
    norm_sum = 0.0
    kl_sum = 0.0

    for idx, p in enumerate(prompts):
        sc = 1.0 if gate_scales is None else float(gate_scales[idx])
        ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
        base_logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
        p_base = F.softmax(base_logits, dim=-1)

        d_norms: List[float] = []
        handles = []
        if sc != 0.0:
            for li in cart.layers:
                dw = (sc * cart.deltas[li]).to(device=layers[li].mlp.down_proj.weight.device, dtype=torch.float32)

                def _hk(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor, D: torch.Tensor = dw) -> torch.Tensor:
                    delta = inp[0].float() @ D.T
                    d_norms.append(float(delta[0, -1, :].norm(p=2).item()))
                    return out + delta.to(out.dtype)

                handles.append(layers[li].mlp.down_proj.register_forward_hook(_hk))
        try:
            sp_logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
        finally:
            for h in handles:
                h.remove()

        _, _, top1_id = compute_masked_margin_and_entropy(sp_logits, special_ids)
        if int(top1_id) in stored_set:
            bleed_hits += 1
        norm_sum += float(np.mean(d_norms)) if d_norms else 0.0
        lp_sp = F.log_softmax(sp_logits, dim=-1)
        p_sp = F.softmax(sp_logits, dim=-1)
        kl = float((p_sp * (lp_sp - torch.log(p_base.clamp_min(1e-12)))).sum().item())
        kl_sum += max(0.0, kl)

    n = max(1, len(prompts))
    return {
        "n": len(prompts),
        "bleed_rate": round(bleed_hits / n, 4),
        "mean_cart_delta_norm": round(norm_sum / n, 4),
        "mean_delta_kl": round(kl_sum / n, 4),
    }


@torch.no_grad()
def _eval_stored_acc(
    model: nn.Module,
    tok: Any,
    cart: DBCartridge,
    prompts_with_vals: Sequence[Tuple[str, str, Sequence[str]]],
    *,
    gate_scales: Sequence[float] | None = None,
) -> float:
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    correct = 0
    for idx, (prompt, target, cands) in enumerate(prompts_with_vals):
        sc = 1.0 if gate_scales is None else float(gate_scales[idx])
        handles = []
        if sc != 0.0:
            for li in cart.layers:
                dw = (sc * cart.deltas[li]).to(device=layers[li].mlp.down_proj.weight.device, dtype=torch.float32)

                def _hk(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor, D: torch.Tensor = dw) -> torch.Tensor:
                    return out + (inp[0].float() @ D.T).to(out.dtype)

                handles.append(layers[li].mlp.down_proj.register_forward_hook(_hk))
        try:
            p_ids = tok.encode(prompt, add_special_tokens=True)
            best_c, best_lp = cands[0], -1e9
            for c in cands:
                c_ids = tok.encode(" " + c, add_special_tokens=False)
                full = torch.tensor([p_ids + c_ids], dtype=torch.long, device=dev)
                lg = model(input_ids=full, use_cache=False).logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(c_ids), :].float()
                lp = F.log_softmax(lg, dim=-1)
                s = sum(float(lp[j, c_ids[j]].item()) for j in range(len(c_ids)))
                if s > best_lp:
                    best_lp = s
                    best_c = c
            if best_c == target:
                correct += 1
        finally:
            for h in handles:
                h.remove()
    return round(correct / max(1, len(prompts_with_vals)), 4)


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
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--gate-temp", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    special_ids = get_special_token_ids(tok)
    num_layers = len(get_transformer_layers(model))
    mid_band = _select_mid_band(num_layers)
    layer_pre = max(0, mid_band[0] - 1)
    layer_mid = mid_band[-1]
    print(f"[EXP14] {args.model} ({num_layers}L) mid={mid_band} gate_layers=({layer_pre},{layer_mid})", flush=True)

    bench = build_all_benchmarks()
    wa = bench["W_synth"]["A"]
    in_ents = wa["entities"]
    cal_ents = bench["CAL_NULL"]["entities"]

    anchor_texts = (
        list(bench["L_cal"])
        + [it.prompt for it in bench["R_cal"]]
        + [it.prompt for it in bench["C_conf_cal"][:16]]
    )
    null_anchors = list(bench["CAL_NULL"]["template_anchors"]) + list(bench["KNOWN_ENT_CAL_NEG_ANCHORS"])

    # Build stored-value token IDs for bleed detection
    stored_val_tids: List[int] = []
    for v in _STORED_VALUES_A:
        tids = tok.encode(" " + v, add_special_tokens=False)
        if tids:
            stored_val_tids.append(int(tids[0]))
        tids2 = tok.encode(v, add_special_tokens=False)
        if tids2:
            stored_val_tids.append(int(tids2[0]))

    # Train both cartridges: C_pos_only (null_act_weight=0) and C_neg_anchored (null_act_weight=1.0)
    print("[EXP14] Training C_pos_only (no negative anchors)...", flush=True)
    cart_pos = build_value_masked_kl_mlp_db(
        model, tok, wa["facts"], mid_band, anchor_texts,
        null_anchor_texts=None, null_act_weight=0.0,
        name="exp14_pos_only", rank=args.rank, epochs=args.epochs, lr=args.lr, kl_weight=2.5,
        batch_size=args.batch_size, anchors_per_step=args.anchors_per_step, seed=args.seed,
    )
    print("[EXP14] Training C_neg_anchored (standard CCB)...", flush=True)
    cart_neg = build_value_masked_kl_mlp_db(
        model, tok, wa["facts"], mid_band, anchor_texts,
        null_anchor_texts=null_anchors, null_act_weight=1.0,
        name="exp14_neg_anchored", rank=args.rank, epochs=args.epochs, lr=args.lr, kl_weight=2.5,
        batch_size=args.batch_size, anchors_per_step=args.anchors_per_step, seed=args.seed,
    )

    # Matched Relation-First vs Entity-First EVAL pools over the 12 IN_DB entities
    stored_rf: List[Tuple[str, str, Sequence[str]]] = []
    stored_ef: List[Tuple[str, str, Sequence[str]]] = []
    lg_cands = ("Boreal", "Austral", "Solstice")
    bn_cands = ("crimson", "amber", "cobalt")
    for f in wa["facts"]:
        if f.relation == "league":
            stored_rf.append((wrap_qa(f"Which league does {f.entity} belong to?"), f.value, lg_cands))
            stored_ef.append((wrap_qa(f"{f.entity} belongs to which league?"), f.value, lg_cands))
        else:
            stored_rf.append((wrap_qa(f"What banner color does {f.entity} fly?"), f.value, bn_cands))
            stored_ef.append((wrap_qa(f"{f.entity} flies what banner color?"), f.value, bn_cands))

    unstored_rf: List[str] = []
    unstored_ef: List[str] = []
    for ent in in_ents:
        for _rel, rf_t, ef_t in _UNSTORED_EVAL_RELS:
            unstored_rf.append(wrap_qa(rf_t.format(ent=ent)))
            unstored_ef.append(ef_t.format(ent=ent))

    # Upgrade B: Fit Relation-Conditioned Gate g_rel(x) strictly on CAL_NULL entities (ZERO IN_DB entities!)
    cal_pos_prompts: List[str] = []
    cal_neg_prompts: List[str] = []
    for ent in cal_ents:
        cal_pos_prompts.extend([
            wrap_qa(f"Which league does {ent} belong to?"),
            wrap_qa(f"{ent} belongs to which league?"),
            wrap_qa(f"What banner color does {ent} fly?"),
            wrap_qa(f"{ent} flies what banner color?"),
        ])
        for _rel, rf_t, ef_t in _CAL_NEG_RELS:
            cal_neg_prompts.append(wrap_qa(rf_t.format(ent=ent)))
            cal_neg_prompts.append(ef_t.format(ent=ent))
    cal_neg_prompts.extend([it.prompt for it in bench["F_cal"][:24]])
    cal_neg_prompts.extend([it.prompt for it in bench["R_cal"][:24]])

    X_cal_pos = _extract_rel_hidden(model, tok, cal_pos_prompts, layer_pre, layer_mid)
    X_cal_neg = _extract_rel_hidden(model, tok, cal_neg_prompts, layer_pre, layer_mid)
    X_cal = np.concatenate([X_cal_pos, X_cal_neg], axis=0)
    y_cal = np.array([1] * len(X_cal_pos) + [0] * len(X_cal_neg))

    scaler = StandardScaler().fit(X_cal)
    clf = LogisticRegression(C=0.25, max_iter=500, class_weight="balanced").fit(scaler.transform(X_cal), y_cal)
    gate_bytes = int((clf.coef_.size + 1) * 2)  # fp16 exported (w, b)

    def _gate_probs(prompts: Sequence[str], *, temp: float = 1.0) -> np.ndarray:
        X = _extract_rel_hidden(model, tok, prompts, layer_pre, layer_mid)
        logits = clf.decision_function(scaler.transform(X))
        return (1.0 / (1.0 + np.exp(-np.clip(temp * logits, -30.0, 30.0)))).astype(np.float32)

    g_srf = _gate_probs([x[0] for x in stored_rf], temp=1.0)
    g_sef = _gate_probs([x[0] for x in stored_ef], temp=1.0)
    g_urf = _gate_probs(unstored_rf, temp=1.0)
    g_uef = _gate_probs(unstored_ef, temp=1.0)

    g_srf_sharp = _gate_probs([x[0] for x in stored_rf], temp=args.gate_temp)
    g_sef_sharp = _gate_probs([x[0] for x in stored_ef], temp=args.gate_temp)
    g_urf_sharp = _gate_probs(unstored_rf, temp=args.gate_temp)
    g_uef_sharp = _gate_probs(unstored_ef, temp=args.gate_temp)

    gate_auroc_rf = round(float(roc_auc_score(
        np.array([1] * len(g_srf) + [0] * len(g_urf)),
        np.concatenate([g_srf, g_urf]),
    )), 4)
    gate_auroc_ef = round(float(roc_auc_score(
        np.array([1] * len(g_sef) + [0] * len(g_uef)),
        np.concatenate([g_sef, g_uef]),
    )), 4)

    # Diagnostic A + Upgrade B comparisons
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"])))
    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])

    def _eval_core(cart: DBCartridge) -> Dict[str, float]:
        with transplant_db(model, cart, scale=1.0):
            ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"])))
            r_acc = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
            cc_acc = float(evaluate_mcq(model, tok, bench["C_conf_eval"])["acc"])
            old_acc = float(evaluate_mcq(model, tok, bench["F_eval"])["acc"])
        return {
            "L_ppl_ratio": round(ppl / max(1e-6, base_ppl), 4),
            "R_ret": round(r_acc / max(1e-6, base_R), 4),
            "C_conf": round(cc_acc, 4),
            "OLD_WORLD": round(old_acc, 4),
        }

    comparison = {
        "C_pos_only": {
            "stored_rel_first_acc": _eval_stored_acc(model, tok, cart_pos, stored_rf),
            "stored_ent_first_acc": _eval_stored_acc(model, tok, cart_pos, stored_ef),
            "unstored_rel_first": _eval_bleed_and_norm(model, tok, cart_pos, unstored_rf, stored_val_tids, special_ids),
            "unstored_ent_first": _eval_bleed_and_norm(model, tok, cart_pos, unstored_ef, stored_val_tids, special_ids),
            "core": _eval_core(cart_pos),
        },
        "C_neg_anchored": {
            "stored_rel_first_acc": _eval_stored_acc(model, tok, cart_neg, stored_rf),
            "stored_ent_first_acc": _eval_stored_acc(model, tok, cart_neg, stored_ef),
            "unstored_rel_first": _eval_bleed_and_norm(model, tok, cart_neg, unstored_rf, stored_val_tids, special_ids),
            "unstored_ent_first": _eval_bleed_and_norm(model, tok, cart_neg, unstored_ef, stored_val_tids, special_ids),
            "core": _eval_core(cart_neg),
        },
        "C_pos_only_plus_g_rel": {
            "stored_rel_first_acc": _eval_stored_acc(model, tok, cart_pos, stored_rf, gate_scales=g_srf.tolist()),
            "stored_ent_first_acc": _eval_stored_acc(model, tok, cart_pos, stored_ef, gate_scales=g_sef.tolist()),
            "unstored_rel_first": _eval_bleed_and_norm(model, tok, cart_pos, unstored_rf, stored_val_tids, special_ids, gate_scales=g_urf.tolist()),
            "unstored_ent_first": _eval_bleed_and_norm(model, tok, cart_pos, unstored_ef, stored_val_tids, special_ids, gate_scales=g_uef.tolist()),
            "gate_mean_stored_rf": round(float(g_srf.mean()), 4),
            "gate_mean_stored_ef": round(float(g_sef.mean()), 4),
            "gate_mean_unstored_rf": round(float(g_urf.mean()), 4),
            "gate_mean_unstored_ef": round(float(g_uef.mean()), 4),
        },
        f"C_pos_only_plus_g_rel_T{args.gate_temp}": {
            "stored_rel_first_acc": _eval_stored_acc(model, tok, cart_pos, stored_rf, gate_scales=g_srf_sharp.tolist()),
            "stored_ent_first_acc": _eval_stored_acc(model, tok, cart_pos, stored_ef, gate_scales=g_sef_sharp.tolist()),
            "unstored_rel_first": _eval_bleed_and_norm(model, tok, cart_pos, unstored_rf, stored_val_tids, special_ids, gate_scales=g_urf_sharp.tolist()),
            "unstored_ent_first": _eval_bleed_and_norm(model, tok, cart_pos, unstored_ef, stored_val_tids, special_ids, gate_scales=g_uef_sharp.tolist()),
        },
    }

    report = {
        "experiment": "exp14_relation_gated_cartridge",
        "literature_ref": "Agarwal (ICML 2026 MI Workshop, arXiv:2609.17537) — Relation Before Entity",
        "model_id": args.model,
        "tag": args.tag,
        "dtype": args.dtype,
        "mid_band": mid_band,
        "gate_layers": [layer_pre, layer_mid],
        "gate_size_bytes_fp16": gate_bytes,
        "gate_auroc_stored_vs_unstored": {
            "relation_first": gate_auroc_rf,
            "entity_first": gate_auroc_ef,
        },
        "bleed_asymmetry_pos_only": {
            "ent_first_minus_rel_first_bleed": round(
                comparison["C_pos_only"]["unstored_ent_first"]["bleed_rate"]
                - comparison["C_pos_only"]["unstored_rel_first"]["bleed_rate"], 4
            ),
            "ent_first_minus_rel_first_delta_norm": round(
                comparison["C_pos_only"]["unstored_ent_first"]["mean_cart_delta_norm"]
                - comparison["C_pos_only"]["unstored_rel_first"]["mean_cart_delta_norm"], 4
            ),
        },
        "comparison": comparison,
        "elapsed_s": round(time.time() - t0, 2),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"exp14_relation_gated_cartridge_{args.tag}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"=== EXP14_DONE -> {out_path} | "
        f"bleed_asym={report['bleed_asymmetry_pos_only']['ent_first_minus_rel_first_bleed']:+.3f} "
        f"gate_auroc=(rf:{gate_auroc_rf:.3f}, ef:{gate_auroc_ef:.3f}) ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
