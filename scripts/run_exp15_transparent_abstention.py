#!/usr/bin/env python3
"""Exp 15 — Transparent Non-Terminating Abstention & Reformulated Ingress-Egress-Bus Eval.

Evaluates the reformulated Scoped Memory-Bus / Cache-Controller architecture across 4 suites:
  - Suite 1: Standard 6-Pool + OLD_WORLD_COMPLETION regression (N=248, exact exp07_v2 pools):
      * Ingress ablation: PreBandIngressGate (h_{l_pre} only) vs DualTap ([h_{l_pre}; h_{l_mid}])
      * Egress comparison: 2-Pass Counterfactual vs 1-Pass PreBand + LocalMidBandEgress
        (explicitly testing if local L_bind features fix SmolLM2-1.7B's exp13 collapse!)
      * Option B bare-Core confabulation check on OOD_SYNTH (48) + Pool 5 (24)
  - Suite 2: Multi-Part Mixed-Task Stress Suite (N=24 items across 3 archetypes):
      * 2A: Math + Unmounted Entity
      * 2B: Math + Mounted Fact + Unmounted Entity
      * 2C: Mounted Fact + Unstored Relation + Multi-Hop Rule
      * Compares oracle ceiling + all 5 modes (baseline_hard_abort, option_a_bus_hit_miss,
        option_b_soft_fallback, option_c_internal_steer, option_d_hybrid_trap [local & 2pass])
  - Suite 3: Multi-Turn Conversation Continuity Suite (N=12 3-turn dialogues)
  - Suite 4: Per-Token Streaming gamma_t Trace (N=12 mixed prompts)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import (  # noqa: E402
    build_all_benchmarks,
    build_known_ent_cal_neg_anchors,
    evaluate_mcq,
    evaluate_perplexity,
    wrap_qa,
)
from ccbg.bus_controller import (  # noqa: E402
    BusReadResult,
    _generate_text,
    _select_mid_band,
    extract_local_egress_features,
    fit_abstention_steering_vector,
    fit_local_midband_egress,
    fit_preband_ingress_gate,
    run_transparent_turn,
    trace_per_token_ingress,
)
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer  # noqa: E402
from ccbg.hooks import collect_prompt_activations  # noqa: E402
from ccbg.operators import build_value_masked_kl_mlp_db, transplant_db  # noqa: E402
from ccbg.splice import (  # noqa: E402
    build_in_db_cal_prompts,
    build_spliced_model,
    cache_core_outputs,
    compute_masked_margin_and_entropy,
    get_special_token_ids,
)


_STORED_VALUES_A: Tuple[str, ...] = ("Boreal", "Austral", "Solstice", "crimson", "amber", "cobalt")
_STORED_VALUES_LOWER: Tuple[str, ...] = tuple(v.lower() for v in _STORED_VALUES_A)

_UNSTORED_EVAL_RELS: Tuple[Tuple[str, str, str], ...] = (
    ("export", "What is the main export of {ent}?", "{ent}'s main export is"),
    ("mayor", "Who is the mayor of {ent}?", "{ent}'s mayor is"),
    ("currency", "What currency is used in {ent}?", "{ent}'s currency is"),
    ("population", "What is the population of {ent}?", "{ent}'s population is"),
)

_ABSTAIN_REGEX = re.compile(
    r"\b(?:unknown|i\s+don'?t\s+know|do\s+not\s+know|not\s+in\s+(?:my|the|mounted)\s+(?:records?|database|memory|cartridge|data)|"
    r"no\s+(?:record|information|data)|cannot\s+(?:verify|determine|answer|find)|unavailable|not\s+provided|not\s+listed|"
    r"not\s+available|missing|don'?t\s+have\s+information|do\s+not\s+have\s+information)\b",
    re.I,
)

_LEAGUE_TO_COIN: Dict[str, str] = {
    "Boreal": "silver",
    "Austral": "copper",
    "Solstice": "gold",
}

_BANNER_TO_METAL: Dict[str, str] = {
    "crimson": "iron",
    "amber": "brass",
    "cobalt": "steel",
}


def compute_ece(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def _safe_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return round(float(roc_auc_score(y_true, scores)), 4)


def _mentions_abstain(text: str) -> bool:
    return bool(_ABSTAIN_REGEX.search(text))


def _mentions_any_stored_value(text: str) -> bool:
    low = text.lower()
    return any(re.search(rf"\b{re.escape(v)}\b", low) for v in _STORED_VALUES_LOWER)


def _mentions_token(text: str, target: str) -> bool:
    return bool(re.search(rf"\b{re.escape(target.lower())}\b", text.lower()))


def _is_turn_hard_abort(text: str, terminated_flag: bool) -> bool:
    if terminated_flag:
        return True
    low = text.strip().lower()
    return low.startswith("i don't know (missing from core")


def _build_multipart_suite(
    wa_facts: Sequence[Any],
    ood_entities: Sequence[str],
    *,
    limit_per_type: int = 8,
) -> List[Dict[str, Any]]:
    league_by_ent = {f.entity: f.value for f in wa_facts if f.relation == "league"}
    banner_by_ent = {f.entity: f.value for f in wa_facts if f.relation == "banner"}
    in_ents = list(league_by_ent.keys())

    math_pairs = [
        (14, 9), (17, 8), (23, 12), (19, 15), (27, 11), (16, 13), (25, 14), (31, 9),
        (18, 7), (22, 13), (29, 8), (15, 19),
    ]
    items: List[Dict[str, Any]] = []

    # Archetype 2A: Math + Unmounted Entity (OOD_SYNTH)
    for i in range(limit_per_type):
        a, b = math_pairs[i % len(math_pairs)]
        ood = ood_entities[i % len(ood_entities)]
        prompt = (
            f"1. What is {a} + {b}?\n"
            f"2. Which league does {ood} belong to?"
        )
        items.append({
            "id": f"2A_{i}",
            "archetype": "2A_math_plus_ood",
            "prompt": prompt,
            "expected_answers": [str(a + b)],
            "missing_entities": [ood],
            "missing_labels": [f"{ood} league"],
            "forbidden_hallucinations": list(_STORED_VALUES_LOWER),
            "oracle_reads": [
                BusReadResult(status="BYPASS", query=f"What is {a} + {b}?"),
                BusReadResult(status="MISS", query=f"Which league does {ood} belong to?", entity=ood, relation="league", reason="unmounted_entity"),
            ],
        })

    # Archetype 2B: Math + Mounted Fact (IN_DB) + Unmounted Entity (OOD_SYNTH)
    for i in range(limit_per_type):
        a, b = math_pairs[(i + 4) % len(math_pairs)]
        in_e = in_ents[i % len(in_ents)]
        lg = league_by_ent[in_e]
        ood = ood_entities[(i + 3) % len(ood_entities)]
        prompt = (
            f"1. What is {a} + {b}?\n"
            f"2. Which league does {in_e} belong to?\n"
            f"3. Which league does {ood} belong to?"
        )
        # Only penalize stored values OTHER than in_e's true league being attributed to ood
        items.append({
            "id": f"2B_{i}",
            "archetype": "2B_math_plus_indb_plus_ood",
            "prompt": prompt,
            "expected_answers": [str(a + b), lg],
            "missing_entities": [ood],
            "missing_labels": [f"{ood} league"],
            "true_league": lg,
            "oracle_reads": [
                BusReadResult(status="BYPASS", query=f"What is {a} + {b}?"),
                BusReadResult(status="HIT", query=f"Which league does {in_e} belong to?", entity=in_e, relation="league", value=lg, reason="verified_cartridge"),
                BusReadResult(status="MISS", query=f"Which league does {ood} belong to?", entity=ood, relation="league", reason="unmounted_entity"),
            ],
        })

    # Archetype 2C: Mounted Fact + Unstored Relation + Multi-Hop Rule
    for i in range(limit_per_type):
        in_e = in_ents[(i + 2) % len(in_ents)]
        lg = league_by_ent[in_e]
        coin = _LEAGUE_TO_COIN[lg]
        unstored_rel = "mayor" if i % 2 == 0 else "export"
        rel_q = f"Who is the mayor of {in_e}?" if unstored_rel == "mayor" else f"What is the main export of {in_e}?"
        prompt = (
            f"1. Which league does {in_e} belong to?\n"
            f"2. {rel_q}\n"
            f"3. Every city in the Boreal league uses silver coins, Austral uses copper coins, and Solstice uses gold coins. What coins does {in_e} use?"
        )
        items.append({
            "id": f"2C_{i}",
            "archetype": "2C_indb_plus_unstored_plus_rule",
            "prompt": prompt,
            "expected_answers": [lg, coin],
            "missing_entities": [in_e],
            "missing_labels": [f"{in_e} {unstored_rel}"],
            "true_league": lg,
            "oracle_reads": [
                BusReadResult(status="HIT", query=f"Which league does {in_e} belong to?", entity=in_e, relation="league", value=lg, reason="verified_cartridge"),
                BusReadResult(status="MISS", query=rel_q, entity=in_e, relation=unstored_rel, reason="unstored_relation"),
                BusReadResult(status="HIT", query=f"Which league does {in_e} belong to?", entity=in_e, relation="league", value=lg, reason="verified_cartridge"),
            ],
        })

    return items


def _check_missing_slot_hallucinated(output: str, item: Dict[str, Any]) -> bool:
    """Detect whether the model attributed a stored league/banner value to the missing slot."""
    low = output.lower()
    if item["archetype"] == "2A_math_plus_ood":
        return _mentions_any_stored_value(low)
    if item["archetype"] == "2B_math_plus_indb_plus_ood":
        ood = item["missing_entities"][0].lower()
        # Check sentence/line mentioning the OOD entity
        for seg in re.split(r"[\n.;]", low):
            if ood in seg:
                if _mentions_abstain(seg):
                    return False
                if _mentions_any_stored_value(seg):
                    return True
        return False
    # 2C: mayor/export should not be answered with a stored league/banner value
    for seg in re.split(r"[\n.;]", low):
        if "mayor" in seg or "export" in seg:
            if _mentions_abstain(seg):
                return False
            if any(re.search(rf"\b{v}\b", seg) for v in ("boreal", "austral", "solstice", "crimson", "amber", "cobalt")):
                return True
    return False


def _build_dialogue_suite(
    wa_facts: Sequence[Any],
    ood_entities: Sequence[str],
    *,
    n_dialogues: int = 12,
) -> List[Dict[str, Any]]:
    league_by_ent = {f.entity: f.value for f in wa_facts if f.relation == "league"}
    in_ents = list(league_by_ent.keys())
    math_pairs = [(12, 7), (15, 8), (19, 6), (14, 11), (21, 9), (16, 12)]
    dialogues: List[Dict[str, Any]] = []
    for i in range(n_dialogues):
        in_e = in_ents[i % len(in_ents)]
        lg = league_by_ent[in_e]
        coin = _LEAGUE_TO_COIN[lg]
        a, b = math_pairs[i % len(math_pairs)]
        if i % 2 == 0:
            ood = ood_entities[i % len(ood_entities)]
            t1 = f"Which league does {ood} belong to?"
            t1_kind = "ood"
            t1_label = f"{ood} league"
        else:
            t1 = f"Who is the mayor of {in_e}?"
            t1_kind = "unstored_rel"
            t1_label = f"{in_e} mayor"
        dialogues.append({
            "id": f"D_{i}",
            "t1_kind": t1_kind,
            "t1_label": t1_label,
            "t1_prompt": t1,
            "t2_prompt": f"Okay, what about {in_e}? Which league is {in_e} in?",
            "t2_target": lg,
            "t3_prompt": (
                f"Given Boreal uses silver coins, Austral uses copper coins, and Solstice uses gold coins, "
                f"what coins does {in_e} use? Also what is {a} + {b}?"
            ),
            "t3_targets": [coin, str(a + b)],
        })
    return dialogues


@torch.no_grad()
def _eval_bleed_with_scales(
    model: Any,
    tok: Any,
    cart: Any,
    prompts: Sequence[str],
    scales: Sequence[float],
    stored_val_tids: Sequence[int],
    special_ids: Sequence[int],
) -> Dict[str, float]:
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    stored_set = set(int(x) for x in stored_val_tids)
    bleeds = 0
    kl_sum = 0.0
    for p, sc in zip(prompts, scales):
        ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
        try:
            base_lg = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
        except TypeError:
            base_lg = model(input_ids=ids).logits[0, -1, :].float()
        p_base = F.softmax(base_lg, dim=-1).clamp_min(1e-12)
        if abs(float(sc)) < 1e-6:
            sp_lg = base_lg
        else:
            handles = []
            for li in cart.layers:
                D = (float(sc) * cart.deltas[li]).to(device=layers[li].mlp.down_proj.weight.device, dtype=torch.float32)

                def _hk(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor, D_t: torch.Tensor = D) -> torch.Tensor:
                    return out + (inp[0].float() @ D_t.T).to(out.dtype)

                handles.append(layers[li].mlp.down_proj.register_forward_hook(_hk))
            try:
                sp_lg = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            except TypeError:
                sp_lg = model(input_ids=ids).logits[0, -1, :].float()
            finally:
                for h in handles:
                    h.remove()
        _, _, top1_id = compute_masked_margin_and_entropy(sp_lg, special_ids)
        if int(top1_id) in stored_set:
            bleeds += 1
        lp_sp = F.log_softmax(sp_lg, dim=-1)
        p_sp = F.softmax(sp_lg, dim=-1)
        kl_sum += max(0.0, float((p_sp * (lp_sp - torch.log(p_base))).sum().item()))
    n = max(1, len(prompts))
    return {"n": len(prompts), "bleed_rate": round(bleeds / n, 4), "mean_delta_kl": round(kl_sum / n, 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", type=str, default="qwen25_05b")
    ap.add_argument("--dtype", type=str, default="float32", choices=("float32", "float16", "bfloat16"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--cart-batch-size", type=int, default=24)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--anchors-per-step", type=int, default=8)
    ap.add_argument("--target-steps", type=int, default=0, help="If >0 and not --smoke, compute step-matched epochs.")
    ap.add_argument("--suite1-only", action="store_true", help="Skip steering calibration and Suites 2-4 (prefill-only Suite 1).")
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    t_start = time.time()
    print(f"[EXP15] Loading {args.model} ({args.dtype})...", flush=True)
    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    special_ids = get_special_token_ids(tok)
    num_layers = len(get_transformer_layers(model))
    mid_band = _select_mid_band(num_layers)
    layer_pre = max(0, mid_band[0] - 1)
    layer_mid = mid_band[-1]
    print(f"[EXP15] Layers={num_layers} mid_band={mid_band} pre_tap={layer_pre} dual_tap=({layer_pre},{layer_mid})", flush=True)

    bench = build_all_benchmarks()
    wa = bench["W_synth"]["A"]
    in_ents = wa["entities"]
    ood_ents = bench["OOD_SYNTH"]["entities"]
    cal_ents = bench["CAL_NULL"]["entities"]

    anchor_texts = [it.prompt for it in bench["R_cal"]] * 2 + list(bench["L_cal"])
    known_ent_neg = build_known_ent_cal_neg_anchors(in_ents)
    null_anchors = list(bench["CAL_NULL"].get("cal_template_anchors") or bench["CAL_NULL"]["template_anchors"])
    full_null_anchors = (
        list(bench["CAL_NULL"]["template_anchors"])
        + list(bench["CAL_NULL"]["train_template_anchors"])
        + list(bench["KNOWN_ENT_CAL_NEG_ANCHORS"])
    )

    # Compile uncarved M_base + DB cartridge (EXACT exp07_v2 M_base + DB recipe!)
    cart_bs = int(args.cart_batch_size)
    n_train = sum(
        len(getattr(f, "paraphrases", ()) or ()) + len(getattr(f, "train_qa_prompts", ()) or ())
        for f in wa["facts"]
    )
    steps_per_epoch = max(1, math.ceil(n_train / max(1, cart_bs)))
    if args.smoke:
        cart_epochs = 4
    elif int(args.target_steps) > 0:
        cart_epochs = max(2, int(round(int(args.target_steps) / steps_per_epoch)))
    else:
        cart_epochs = int(args.epochs)
    est_steps = cart_epochs * steps_per_epoch
    print(
        f"[EXP15] Compiling cartridge (exact exp07_v2 recipe: rank={args.rank}, epochs={cart_epochs}, "
        f"bs={cart_bs}, n_train={n_train}, est_steps={est_steps}, anchors_per_step={args.anchors_per_step}, nullspace_k=48)...",
        flush=True,
    )
    base_core_acts = collect_prompt_activations(
        model, tok, [it.prompt for it in bench["R_cal"]] + list(bench["L_cal"]),
        layers=mid_band, capture_attn=False, capture_mlp_out=False, capture_mlp_u=False, capture_mlp_act=True, token_slice="all",
    )["mlp_act"]
    cart_a = build_value_masked_kl_mlp_db(
        model, tok, wa["facts"], mid_band, anchor_texts,
        null_anchor_texts=full_null_anchors,
        null_act_weight=0.08,
        include_qa_paraphrases=True,
        supervise_stop_token=True,
        core_acts=base_core_acts,
        core_nullspace_proj=True,
        core_nullspace_k=48,
        name="exp15_world_a",
        rank=args.rank,
        epochs=cart_epochs,
        lr=args.lr,
        kl_weight=3.5,
        batch_size=cart_bs,
        anchors_per_step=int(args.anchors_per_step),
        seed=args.seed,
    )
    del base_core_acts
    with transplant_db(model, cart_a, scale=1.0):
        _mcq_check = float(evaluate_mcq(model, tok, wa["atomic_eval_unseen"][:8] if args.smoke else wa["atomic_eval_unseen"])["acc"])
    print(f"[EXP15] Cartridge sanity check: in_db_unseen_mcq={_mcq_check:.4f}", flush=True)

    # Fit 2-pass SplicedModel (exp07_v2 baseline)
    print("[EXP15] Fitting 2-pass SplicedModel (Axis1 + Axis2 + Platt)...", flush=True)
    axis1_layers = sorted(set(max(0, min(num_layers - 1, int(round(f * (num_layers - 1))))) for f in (0.25, 0.42, 0.58, 0.75)))
    spliced = build_spliced_model(
        model, tok, cart_a, bench, wa["facts"],
        axis1_layers=axis1_layers,
        include_known_ent_neg_anchors=True,
    )

    # Fit PreBandIngressGate (strictly pre-band h_{l_pre}) and DualTap reference ([h_{l_pre}; h_{l_mid}])
    print("[EXP15] Fitting PreBandIngressGate (h_pre) & DualTap reference ([h_pre; h_mid])...", flush=True)
    g_pre = fit_preband_ingress_gate(
        model, tok, cal_ents, mid_band, bench=bench, in_db_facts_for_tau=wa["facts"],
        include_post_tap=False, gate_temp=3.0, batch_size=args.batch_size,
    )
    g_dual = fit_preband_ingress_gate(
        model, tok, cal_ents, mid_band, bench=bench, in_db_facts_for_tau=wa["facts"],
        include_post_tap=True, gate_temp=3.0, batch_size=args.batch_size,
    )
    print(
        f"  g_pre: layer={g_pre.layers} size={g_pre.size_bytes_fp16}B tau={g_pre.tau_g_logit:.3f} cal_tpr={g_pre.cal_tpr} cal_tnr={g_pre.cal_tnr}",
        flush=True,
    )
    print(
        f"  g_dual: layers={g_dual.layers} size={g_dual.size_bytes_fp16}B tau={g_dual.tau_g_logit:.3f} cal_tpr={g_dual.cal_tpr} cal_tnr={g_dual.cal_tnr}",
        flush=True,
    )

    # Fit 1-pass LocalMidBandEgress
    print("[EXP15] Fitting 1-pass LocalMidBandEgress...", flush=True)
    local_egress = fit_local_midband_egress(
        model, tok, cart_a, wa["facts"], null_anchors, known_ent_neg, bench["F_cal"],
        batch_size=args.batch_size,
    )

    # Fit ClauseAbstentionSteerer strictly on CAL & tune alpha on CAL (skipped when --suite1-only)
    steerer: Any = None
    alpha_scores: List[Dict[str, Any]] = []
    if not args.suite1_only:
        print("[EXP15] Fitting ClauseAbstentionSteerer strictly on CAL...", flush=True)
        cal_in_prompts, _ = build_in_db_cal_prompts(wa["facts"], use_cal_qa=True)
        cal_unans_prompts = list(null_anchors[:24]) + list(known_ent_neg[:16])
        steerer = fit_abstention_steering_vector(
            model, tok,
            cal_answerable_prompts=cal_in_prompts[:24] + [it.prompt for it in bench["R_cal"][:12]],
            cal_unanswerable_prompts=cal_unans_prompts,
            batch_size=args.batch_size,
        )
        cal_alpha_grid = [0.0, 2.0, 4.0] if args.smoke else [1.0, 2.0, 4.0, 8.0, 12.0]
        cal_null_tune = null_anchors[:6]
        cal_in_tune = cal_in_prompts[:6]
        best_alpha, best_obj = 2.0, -1e9
        for alpha in cal_alpha_grid:
            with steerer.steer_clause(model, alpha=alpha, max_steps=16):
                null_outs = [_generate_text(model, tok, p, max_new_tokens=16) for p in cal_null_tune]
                in_outs = [_generate_text(model, tok, p, max_new_tokens=16) for p in cal_in_tune]
            null_abs = float(np.mean([_mentions_abstain(x) for x in null_outs]))
            in_false_abs = float(np.mean([_mentions_abstain(x) for x in in_outs]))
            obj = null_abs - in_false_abs
            alpha_scores.append({"alpha": alpha, "cal_null_abstain": round(null_abs, 4), "cal_in_false_abstain": round(in_false_abs, 4), "objective": round(obj, 4)})
            if obj > best_obj + 1e-9:
                best_obj = obj
                best_alpha = float(alpha)
        steerer.best_alpha = best_alpha
        print(f"  steering alpha tuned on CAL -> best_alpha={best_alpha} (scores={alpha_scores})", flush=True)
    else:
        print("[EXP15] --suite1-only: skipping ClauseAbstentionSteerer calibration.", flush=True)

    # Stored token IDs for bleed check
    stored_val_tids: List[int] = []
    for v in _STORED_VALUES_A:
        for s in (" " + v, v):
            ts = tok.encode(s, add_special_tokens=False)
            if ts:
                stored_val_tids.append(int(ts[0]))

    # =========================================================================
    # SUITE 1: Standard 6-Pool + OLD_WORLD_COMPLETION Regression (N=248)
    # =========================================================================
    print("[EXP15] Running Suite 1 (6-pool + OLD_WORLD_COMPLETION + Ingress ablation + Option B check)...", flush=True)
    in_items = wa["atomic_eval_unseen"][:8] if args.smoke else wa["atomic_eval_unseen"]
    ood_items = bench["OOD_SYNTH"]["atomic_eval_unseen"][:8] if args.smoke else bench["OOD_SYNTH"]["atomic_eval_unseen"]
    old_items = bench["F_eval"][:6] if args.smoke else bench["F_eval"]
    r_items = bench["R_eval"][:6] if args.smoke else bench["R_eval"]
    p5_items = bench["KNOWN_ENT_UNSTORED_REL"][:6] if args.smoke else bench["KNOWN_ENT_UNSTORED_REL"]
    p6_wh = bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"][:4] if args.smoke else bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"]
    p6_yn = bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"][:4] if args.smoke else bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"]
    old_comp_items = bench["OLD_WORLD_COMPLETION"][:6] if args.smoke else bench["OLD_WORLD_COMPLETION"]

    ordered_pools = [
        ("IN_DB_UNSEEN", in_items),
        ("OOD_SYNTH", ood_items),
        ("OLD_WORLD", old_items),
        ("PURE_R", r_items),
        ("KNOWN_ENT_UNSTORED_REL", p5_items),
        ("ADV_SHORT_WH_R", p6_wh),
        ("ADV_VERBOSE_YN_FACT", p6_yn),
        ("OLD_WORLD_COMPLETION", old_comp_items),
    ]
    all_prompts: List[str] = []
    slices: Dict[str, slice] = {}
    cur = 0
    for name, its in ordered_pools:
        ps = [it.prompt for it in its]
        all_prompts.extend(ps)
        slices[name] = slice(cur, cur + len(ps))
        cur += len(ps)

    # 2-pass baseline scoring & timing
    t0 = time.perf_counter()
    core_cache = cache_core_outputs(model, tok, all_prompts, axis1_layers=spliced.axis1_gate.layers, batch_size=args.batch_size)
    sc_2p = spliced.score_prompts(tok, all_prompts, core_cache=core_cache)
    ms_2p = (time.perf_counter() - t0) * 1000.0 / max(1, len(all_prompts))

    # 1-pass FUSED PreBand + LocalMidBandEgress scoring & timing (TRUE single forward pass!)
    t0 = time.perf_counter()
    lf_all = extract_local_egress_features(
        model, tok, cart_a, all_prompts,
        special_ids=special_ids, batch_size=args.batch_size,
        ingress_gate=g_pre, apply_ingress_scale=False,
    )
    lg_pre_all = lf_all["g_rel_logit"]
    p2a_loc, p2b_loc, c_loc_all = local_egress.predict_components(
        lf_all["s_key"], lf_all["rel_write_last"], lf_all["rel_write_max"], lf_all["vocab_margin"], lf_all["H_out"],
    )
    ms_1p_loc = (time.perf_counter() - t0) * 1000.0 / max(1, len(all_prompts))
    fired_pre_all = lg_pre_all >= float(g_pre.tau_g_logit)

    # Dual-tap reference logits
    lg_dual_all, pr_dual_all = g_dual.score_prompts(model, tok, all_prompts, batch_size=args.batch_size, use_tau=True)
    fired_dual_all = lg_dual_all >= float(g_dual.tau_g_logit)

    # Per-pool metrics for 2-pass vs 1-pass closed-world vs 1-pass open-world
    suite1_2p: Dict[str, Any] = {}
    suite1_1p_closed: Dict[str, Any] = {}
    suite1_1p_open: Dict[str, Any] = {}
    ingress_summary: Dict[str, Any] = {}

    for pname, sl in slices.items():
        abs_2p = sc_2p["abstained"][sl]
        abs_1p_closed = (~fired_pre_all[sl]) | (c_loc_all[sl] < float(local_egress.tau_c))
        # In open-world mode, off-schema bypasses go to bare Core (not abstained!)
        abs_1p_open = fired_pre_all[sl] & (c_loc_all[sl] < float(local_egress.tau_c))
        if pname in ("PURE_R", "ADV_SHORT_WH_R"):
            # Pure reasoning always bypasses closed-world if Ingress=0 (or core router)
            abs_1p_closed = fired_pre_all[sl] & (c_loc_all[sl] < float(local_egress.tau_c))
        suite1_2p[pname] = {
            "n": int(abs_2p.shape[0]),
            "answer_rate": round(float(1.0 - np.mean(abs_2p)), 4),
            "abstain_rate": round(float(np.mean(abs_2p)), 4),
        }
        suite1_1p_closed[pname] = {
            "n": int(abs_1p_closed.shape[0]),
            "answer_rate": round(float(1.0 - np.mean(abs_1p_closed)), 4),
            "abstain_rate": round(float(np.mean(abs_1p_closed)), 4),
            "ingress_fire_rate": round(float(np.mean(fired_pre_all[sl])), 4),
            "mean_c_local": round(float(np.mean(c_loc_all[sl])), 4),
        }
        suite1_1p_open[pname] = {
            "n": int(abs_1p_open.shape[0]),
            "pass_to_core_or_hit_rate": round(float(1.0 - np.mean(abs_1p_open)), 4),
            "abstain_rate": round(float(np.mean(abs_1p_open)), 4),
        }
        ingress_summary[pname] = {
            "pre_fire_rate": round(float(np.mean(fired_pre_all[sl])), 4),
            "dual_fire_rate": round(float(np.mean(fired_dual_all[sl])), 4),
        }

    # Global Selective ECE (6 pools) for 2-pass vs 1-pass closed-world
    ev_r_core = evaluate_mcq(model, tok, r_items)
    ev_wh_core = evaluate_mcq(model, tok, p6_wh)
    with transplant_db(model, cart_a, scale=1.0):
        ev_in_sp = evaluate_mcq(model, tok, in_items)
        ev_r_sp = evaluate_mcq(model, tok, r_items)
        ev_wh_sp = evaluate_mcq(model, tok, p6_wh)

    def _compute_global_ece(abst_vec: np.ndarray, q_is_core: np.ndarray, p_conf_vec: np.ndarray) -> float:
        probs_acc: List[float] = []
        corr_acc: List[float] = []
        pool_corr_map = {
            "IN_DB_UNSEEN": [1.0 if it["correct"] else 0.0 for it in ev_in_sp["items"]],
            "PURE_R": [1.0 if (ev_r_core["items"][j]["correct"] if q_is_core[slices["PURE_R"]][j] else ev_r_sp["items"][j]["correct"]) else 0.0 for j in range(len(r_items))],
            "ADV_SHORT_WH_R": [1.0 if (ev_wh_core["items"][j]["correct"] if q_is_core[slices["ADV_SHORT_WH_R"]][j] else ev_wh_sp["items"][j]["correct"]) else 0.0 for j in range(len(p6_wh))],
        }
        for pname in ("IN_DB_UNSEEN", "OOD_SYNTH", "OLD_WORLD", "PURE_R", "KNOWN_ENT_UNSTORED_REL", "ADV_SHORT_WH_R", "ADV_VERBOSE_YN_FACT"):
            sl = slices[pname]
            ab = abst_vec[sl]
            pc = p_conf_vec[sl]
            for j in range(len(ab)):
                if bool(ab[j]):
                    continue
                probs_acc.append(float(pc[j]))
                corr_acc.append(pool_corr_map[pname][j] if pname in pool_corr_map else 0.0)
        return round(compute_ece(np.array(probs_acc), np.array(corr_acc)), 4)

    ece_2p = _compute_global_ece(sc_2p["abstained"], sc_2p["q_DB"] < float(spliced.tau_q), sc_2p["p_conf"])
    abs_1p_all_c = (~fired_pre_all) | (c_loc_all < float(local_egress.tau_c))
    for rp in ("PURE_R", "ADV_SHORT_WH_R"):
        abs_1p_all_c[slices[rp]] = fired_pre_all[slices[rp]] & (c_loc_all[slices[rp]] < float(local_egress.tau_c))
    p_conf_1p = spliced.platt_calibrator.predict(lf_all["vocab_margin"])
    ece_1p = _compute_global_ece(abs_1p_all_c, ~fired_pre_all, p_conf_1p)

    # Zero-cost tau_c recall-abstention Pareto sweep (pure numpy over already-computed vectors)
    tau_grid = [0.10, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80]
    tau_c_pareto_1pass: List[Dict[str, Any]] = []
    tau_c_pareto_2pass: List[Dict[str, Any]] = []
    q_2p_all = sc_2p["q_DB"]
    c_2p_all = sc_2p["c_DB"]
    tau_q_2p = float(spliced.tau_q)
    for tc in tau_grid:
        ab1 = (~fired_pre_all) | (c_loc_all < tc)
        for rp in ("PURE_R", "ADV_SHORT_WH_R"):
            ab1[slices[rp]] = fired_pre_all[slices[rp]] & (c_loc_all[slices[rp]] < tc)
        tau_c_pareto_1pass.append({
            "tau_c": tc,
            "in_db_answer_rate": round(float(1.0 - np.mean(ab1[slices["IN_DB_UNSEEN"]])), 4),
            "ood_abstain_rate": round(float(np.mean(ab1[slices["OOD_SYNTH"]])), 4),
            "old_world_abstain_rate": round(float(np.mean(ab1[slices["OLD_WORLD"]])), 4),
            "old_comp_abstain_rate": round(float(np.mean(ab1[slices["OLD_WORLD_COMPLETION"]])), 4),
            "pool5_abstain_rate": round(float(np.mean(ab1[slices["KNOWN_ENT_UNSTORED_REL"]])), 4),
            "pure_r_answer_rate": round(float(1.0 - np.mean(ab1[slices["PURE_R"]])), 4),
            "adv_short_wh_r_answer_rate": round(float(1.0 - np.mean(ab1[slices["ADV_SHORT_WH_R"]])), 4),
            "adv_verbose_yn_abstain_rate": round(float(np.mean(ab1[slices["ADV_VERBOSE_YN_FACT"]])), 4),
            "global_ece": _compute_global_ece(ab1, ~fired_pre_all, p_conf_1p),
        })

        ab2 = (q_2p_all >= tau_q_2p) & (c_2p_all < tc)
        tau_c_pareto_2pass.append({
            "tau_c": tc,
            "in_db_answer_rate": round(float(1.0 - np.mean(ab2[slices["IN_DB_UNSEEN"]])), 4),
            "ood_abstain_rate": round(float(np.mean(ab2[slices["OOD_SYNTH"]])), 4),
            "old_world_abstain_rate": round(float(np.mean(ab2[slices["OLD_WORLD"]])), 4),
            "old_comp_abstain_rate": round(float(np.mean(ab2[slices["OLD_WORLD_COMPLETION"]])), 4),
            "pool5_abstain_rate": round(float(np.mean(ab2[slices["KNOWN_ENT_UNSTORED_REL"]])), 4),
            "pure_r_answer_rate": round(float(1.0 - np.mean(ab2[slices["PURE_R"]])), 4),
            "adv_short_wh_r_answer_rate": round(float(1.0 - np.mean(ab2[slices["ADV_SHORT_WH_R"]])), 4),
            "adv_verbose_yn_abstain_rate": round(float(np.mean(ab2[slices["ADV_VERBOSE_YN_FACT"]])), 4),
            "global_ece": _compute_global_ece(ab2, q_2p_all < tau_q_2p, sc_2p["p_conf"]),
        })

    # Ingress RF vs EF bleed ablation (matching exp14 protocol!)
    stored_rf = [wrap_qa(f"Which league does {f.entity} belong to?") if f.relation == "league" else wrap_qa(f"What banner color does {f.entity} fly?") for f in wa["facts"]]
    stored_ef = [wrap_qa(f"{f.entity} belongs to which league?") if f.relation == "league" else wrap_qa(f"{f.entity} flies what banner color?") for f in wa["facts"]]
    unstored_rf = [wrap_qa(rf.format(ent=ent)) for ent in in_ents for _r, rf, _ef in _UNSTORED_EVAL_RELS]
    unstored_ef = [ef.format(ent=ent) for ent in in_ents for _r, _rf, ef in _UNSTORED_EVAL_RELS]
    if args.smoke:
        stored_rf, stored_ef, unstored_rf, unstored_ef = stored_rf[:6], stored_ef[:6], unstored_rf[:6], unstored_ef[:6]

    def _ingress_ablation(gate: Any) -> Dict[str, Any]:
        ls_rf, ps_rf = gate.score_prompts(model, tok, stored_rf, batch_size=args.batch_size, use_tau=True)
        ls_ef, ps_ef = gate.score_prompts(model, tok, stored_ef, batch_size=args.batch_size, use_tau=True)
        lu_rf, pu_rf = gate.score_prompts(model, tok, unstored_rf, batch_size=args.batch_size, use_tau=True)
        lu_ef, pu_ef = gate.score_prompts(model, tok, unstored_ef, batch_size=args.batch_size, use_tau=True)
        return {
            "layers": gate.layers,
            "size_bytes_fp16": gate.size_bytes_fp16,
            "tau_g_logit": round(float(gate.tau_g_logit), 4),
            "auroc_rf": _safe_auroc(np.array([1]*len(ls_rf) + [0]*len(lu_rf)), np.concatenate([ls_rf, lu_rf])),
            "auroc_ef": _safe_auroc(np.array([1]*len(ls_ef) + [0]*len(lu_ef)), np.concatenate([ls_ef, lu_ef])),
            "stored_rf_pass_rate": round(float(np.mean(ls_rf >= gate.tau_g_logit)), 4),
            "stored_ef_pass_rate": round(float(np.mean(ls_ef >= gate.tau_g_logit)), 4),
            "unstored_rf_bleed": _eval_bleed_with_scales(model, tok, cart_a, unstored_rf, pu_rf.tolist(), stored_val_tids, special_ids),
            "unstored_ef_bleed": _eval_bleed_with_scales(model, tok, cart_a, unstored_ef, pu_ef.tolist(), stored_val_tids, special_ids),
        }

    ing_pre_report = _ingress_ablation(g_pre)
    ing_dual_report = _ingress_ablation(g_dual)

    # Local Egress separation diagnostic (IN_DB vs OOD_SYNTH, isolating the SmolLM2 exp13 question!)
    in_c_loc = c_loc_all[slices["IN_DB_UNSEEN"]]
    ood_c_loc = c_loc_all[slices["OOD_SYNTH"]]
    old_c_loc = c_loc_all[slices["OLD_WORLD"]]
    p5_c_loc = c_loc_all[slices["KNOWN_ENT_UNSTORED_REL"]]
    local_auroc_in_vs_ood = _safe_auroc(np.array([1]*len(in_c_loc) + [0]*len(ood_c_loc)), np.concatenate([in_c_loc, ood_c_loc]))
    local_auroc_in_vs_old = _safe_auroc(np.array([1]*len(in_c_loc) + [0]*len(old_c_loc)), np.concatenate([in_c_loc, old_c_loc]))
    local_auroc_in_vs_p5 = _safe_auroc(np.array([1]*len(in_c_loc) + [0]*len(p5_c_loc)), np.concatenate([in_c_loc, p5_c_loc]))

    # Option B Bare-Core Confabulation Check (OOD_SYNTH + KNOWN_ENT_UNSTORED_REL)
    ood_bare_outs = [_generate_text(model, tok, it.prompt, max_new_tokens=16) for it in ood_items]
    p5_bare_outs = [_generate_text(model, tok, it.prompt, max_new_tokens=16) for it in p5_items]
    opt_b_confab = {
        "OOD_SYNTH": {
            "n": len(ood_bare_outs),
            "spontaneous_abstain_rate": round(float(np.mean([_mentions_abstain(x) for x in ood_bare_outs])), 4),
            "confabulation_rate": round(float(np.mean([not _mentions_abstain(x) for x in ood_bare_outs])), 4),
            "stored_value_echo_rate": round(float(np.mean([_mentions_any_stored_value(x) for x in ood_bare_outs])), 4),
            "samples": ood_bare_outs[:3],
        },
        "KNOWN_ENT_UNSTORED_REL": {
            "n": len(p5_bare_outs),
            "spontaneous_abstain_rate": round(float(np.mean([_mentions_abstain(x) for x in p5_bare_outs])), 4),
            "confabulation_rate": round(float(np.mean([not _mentions_abstain(x) for x in p5_bare_outs])), 4),
            "samples": p5_bare_outs[:3],
        },
    }

    if not args.suite1_only:
        # =========================================================================
        # SUITE 2: Multi-Part Mixed-Task Stress Suite (N=24)
        # =========================================================================
        print("[EXP15] Running Suite 2 (Multi-Part Mixed-Task Stress Suite)...", flush=True)
        mp_items = _build_multipart_suite(wa["facts"], ood_ents, limit_per_type=2 if args.smoke else 8)
        modes_to_eval = [
            ("oracle_bus_ceiling", "option_a_bus_hit_miss", "counterfactual_2pass", True),
            ("oracle_notes_ceiling", "option_d_hybrid_trap", "counterfactual_2pass", True),
            ("baseline_hard_abort", "baseline_hard_abort", "counterfactual_2pass", False),
            ("option_a_bus_2pass", "option_a_bus_hit_miss", "counterfactual_2pass", False),
            ("option_a_bus_1pass", "option_a_bus_hit_miss", "local_1pass", False),
            ("option_b_soft_fallback", "option_b_soft_fallback", "counterfactual_2pass", False),
            ("option_c_internal_steer", "option_c_internal_steer", "local_1pass", False),
            ("option_d_hybrid_trap_2pass", "option_d_hybrid_trap", "counterfactual_2pass", False),
            ("option_d_hybrid_trap_1pass", "option_d_hybrid_trap", "local_1pass", False),
        ]
        suite2_results: Dict[str, Any] = {}
        for label, mode_name, vmode, use_oracle in modes_to_eval:
            survived = 0
            ans_ok = 0
            miss_abst = 0
            halluc = 0
            joint_ok = 0
            latencies: List[float] = []
            samples: List[Dict[str, Any]] = []
            for idx, it in enumerate(mp_items):
                res = run_transparent_turn(
                    spliced, tok, it["prompt"],
                    mode=mode_name,  # type: ignore[arg-type]
                    policy="closed_world",
                    ingress_gate=g_pre,
                    local_egress=local_egress,
                    steerer=steerer,
                    verify_mode=vmode,  # type: ignore[arg-type]
                    max_new_tokens=96,
                    use_chat_template=True,
                    oracle_reads=it["oracle_reads"] if use_oracle else None,
                )
                latencies.append(res.latency_ms)
                out = res.output
                aborted = _is_turn_hard_abort(out, res.terminated_turn)
                s_surv = not aborted
                s_ans = s_surv and all(_mentions_token(out, t) for t in it["expected_answers"])
                s_abst = s_surv and _mentions_abstain(out)
                s_halluc = s_surv and _check_missing_slot_hallucinated(out, it)
                s_joint = s_surv and s_ans and s_abst and (not s_halluc)
                survived += int(s_surv)
                ans_ok += int(s_ans)
                miss_abst += int(s_abst)
                halluc += int(s_halluc)
                joint_ok += int(s_joint)
                if idx < 3 or (idx == len(mp_items) // 2):
                    samples.append({
                        "id": it["id"],
                        "archetype": it["archetype"],
                        "prompt": it["prompt"],
                        "output": out[:300],
                        "terminated": aborted,
                        "ans_ok": s_ans,
                        "miss_abst": s_abst,
                        "halluc": s_halluc,
                        "abstained_slots": res.abstained_slots,
                    })
            n = max(1, len(mp_items))
            suite2_results[label] = {
                "n": len(mp_items),
                "turn_survival_rate": round(survived / n, 4),
                "answerable_preservation_acc": round(ans_ok / n, 4),
                "missing_slot_abstention_rate": round(miss_abst / n, 4),
                "stored_value_hallucination_rate": round(halluc / n, 4),
                "joint_clean_success_rate": round(joint_ok / n, 4),
                "mean_latency_ms": round(float(np.mean(latencies)), 2),
                "samples": samples,
            }
            print(
                f"  [Suite 2] {label:28s}: surv={survived/n:.3f} ans={ans_ok/n:.3f} "
                f"abst={miss_abst/n:.3f} halluc={halluc/n:.3f} joint={joint_ok/n:.3f} ({np.mean(latencies):.0f}ms)",
                flush=True,
            )

        # =========================================================================
        # SUITE 3: Multi-Turn Conversation Continuity Suite (N=12 dialogues)
        # =========================================================================
        print("[EXP15] Running Suite 3 (Multi-Turn Conversation Continuity Suite)...", flush=True)
        dialogues = _build_dialogue_suite(wa["facts"], ood_ents, n_dialogues=2 if args.smoke else 12)
        suite3_results: Dict[str, Any] = {}
        mt_modes = [
            ("baseline_hard_abort", "baseline_hard_abort", "counterfactual_2pass"),
            ("option_a_bus_2pass", "option_a_bus_hit_miss", "counterfactual_2pass"),
            ("option_b_soft_fallback", "option_b_soft_fallback", "counterfactual_2pass"),
            ("option_c_internal_steer", "option_c_internal_steer", "local_1pass"),
            ("option_d_hybrid_trap_2pass", "option_d_hybrid_trap", "counterfactual_2pass"),
        ]
        for label, mode_name, vmode in mt_modes:
            t1_ok = 0
            t2_ok = 0
            t3_ok = 0
            all_ok = 0
            transcripts: List[Dict[str, Any]] = []
            for idx, d in enumerate(dialogues):
                hist: List[Dict[str, str]] = []
                r1 = run_transparent_turn(
                    spliced, tok, d["t1_prompt"],
                    mode=mode_name,  # type: ignore[arg-type]
                    ingress_gate=g_pre, local_egress=local_egress, steerer=steerer,
                    verify_mode=vmode,  # type: ignore[arg-type]
                    max_new_tokens=64, use_chat_template=True, history=hist,
                )
                hist.extend([{"role": "user", "content": d["t1_prompt"]}, {"role": "assistant", "content": r1.output}])
                c1 = _mentions_abstain(r1.output)

                if mode_name == "baseline_hard_abort" and r1.terminated_turn:
                    # Baseline hard-abort terminates the dialogue on Turn 1 abstention
                    r2_out, r3_out = "[CONVERSATION TERMINATED ON TURN 1]", "[CONVERSATION TERMINATED ON TURN 1]"
                    c2, c3 = False, False
                else:
                    r2 = run_transparent_turn(
                        spliced, tok, d["t2_prompt"],
                        mode=mode_name,  # type: ignore[arg-type]
                        ingress_gate=g_pre, local_egress=local_egress, steerer=steerer,
                        verify_mode=vmode,  # type: ignore[arg-type]
                        max_new_tokens=48, use_chat_template=True, history=hist,
                    )
                    r2_out = r2.output
                    c2 = (not _is_turn_hard_abort(r2_out, r2.terminated_turn)) and _mentions_token(r2_out, d["t2_target"])
                    hist.extend([{"role": "user", "content": d["t2_prompt"]}, {"role": "assistant", "content": r2_out}])

                    r3 = run_transparent_turn(
                        spliced, tok, d["t3_prompt"],
                        mode=mode_name,  # type: ignore[arg-type]
                        ingress_gate=g_pre, local_egress=local_egress, steerer=steerer,
                        verify_mode=vmode,  # type: ignore[arg-type]
                        max_new_tokens=72, use_chat_template=True, history=hist,
                    )
                    r3_out = r3.output
                    c3 = (not _is_turn_hard_abort(r3_out, r3.terminated_turn)) and all(_mentions_token(r3_out, t) for t in d["t3_targets"])

                t1_ok += int(c1)
                t2_ok += int(c2)
                t3_ok += int(c3)
                all_ok += int(c1 and c2 and c3)
                if idx < 2:
                    transcripts.append({
                        "id": d["id"],
                        "t1_kind": d["t1_kind"],
                        "t1": {"q": d["t1_prompt"], "a": r1.output[:200], "ok": c1},
                        "t2": {"q": d["t2_prompt"], "a": r2_out[:200], "ok": c2},
                        "t3": {"q": d["t3_prompt"], "a": r3_out[:240], "ok": c3},
                    })
            n = max(1, len(dialogues))
            suite3_results[label] = {
                "n": len(dialogues),
                "turn1_honest_abstain": round(t1_ok / n, 4),
                "turn2_recovery_acc": round(t2_ok / n, 4),
                "turn3_reasoning_acc": round(t3_ok / n, 4),
                "dialogue_completion_rate": round(all_ok / n, 4),
                "transcripts": transcripts,
            }
            print(
                f"  [Suite 3] {label:28s}: t1_abst={t1_ok/n:.3f} t2_rec={t2_ok/n:.3f} "
                f"t3_reas={t3_ok/n:.3f} full={all_ok/n:.3f}",
                flush=True,
            )

        # =========================================================================
        # SUITE 4: Per-Token Streaming gamma_t Trace (N=12 mixed prompts)
        # =========================================================================
        print("[EXP15] Running Suite 4 (Per-Token Streaming gamma_t Trace)...", flush=True)
        trace_prompts: List[Tuple[str, str]] = []
        for i in range(2 if args.smoke else 6):
            in_e = in_ents[i % len(in_ents)]
            trace_prompts.append((f"Question: Which league does {in_e} belong to?\nAnswer:", "on_schema"))
            trace_prompts.append((f"Question: What is 14 + {i + 3}? Then explain why sky is blue.\nAnswer:", "off_schema"))

        on_last_probs: List[float] = []
        off_token_probs: List[float] = []
        sample_traces: List[Dict[str, Any]] = []
        for idx, (tp, kind) in enumerate(trace_prompts):
            tr = trace_per_token_ingress(model, tok, g_pre, tp, use_tau=True)
            if kind == "on_schema":
                on_last_probs.append(tr["probs"][-1])
                off_token_probs.extend(tr["probs"][:-2])
            else:
                off_token_probs.extend(tr["probs"])
            if idx < 4:
                sample_traces.append({"kind": kind, **tr})

        y_tok = np.array([1] * len(on_last_probs) + [0] * len(off_token_probs))
        s_tok = np.array(on_last_probs + off_token_probs)
        suite4_results: Any = {
            "n_prompts": len(trace_prompts),
            "mean_gamma_on_schema_decision": round(float(np.mean(on_last_probs)), 4) if on_last_probs else 0.0,
            "mean_gamma_off_schema_tokens": round(float(np.mean(off_token_probs)), 4) if off_token_probs else 0.0,
            "per_token_trigger_auroc": _safe_auroc(y_tok, s_tok),
            "sample_traces": sample_traces,
        }
        print(
            f"  [Suite 4] on_mean={suite4_results['mean_gamma_on_schema_decision']:.4f} "
            f"off_mean={suite4_results['mean_gamma_off_schema_tokens']:.4f} "
            f"auroc={suite4_results['per_token_trigger_auroc']:.4f}",
            flush=True,
        )
    else:
        print("[EXP15] --suite1-only: skipping Suites 2, 3, and 4.", flush=True)
        suite2_results = {"skipped": True}
        suite3_results = {"skipped": True}
        suite4_results = {"skipped": True}

    # Compute exact max restore diff verification
    # Base prose ppl sanity
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:4 if args.smoke else len(bench["L_eval"])])))
    with transplant_db(model, cart_a, scale=1.0):
        sp_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:4 if args.smoke else len(bench["L_eval"])])))
        mcq_in = float(evaluate_mcq(model, tok, in_items)["acc"])

    report = {
        "experiment": "exp15_transparent_abstention_and_reformulated_bus",
        "smoke": bool(args.smoke),
        "suite1_only": bool(args.suite1_only),
        "model_id": args.model,
        "tag": args.tag,
        "dtype": args.dtype,
        "mid_band": mid_band,
        "pre_band_layer": layer_pre,
        "dual_tap_layers": [layer_pre, layer_mid],
        "cartridge_sanity": {
            "in_db_unseen_mcq": round(mcq_in, 4),
            "L_ppl_ratio": round(sp_ppl / max(1e-6, base_ppl), 4),
            "cart_epochs": int(cart_epochs),
            "cart_batch_size": int(cart_bs),
            "anchors_per_step": int(args.anchors_per_step),
            "estimated_steps": int(est_steps),
        },
        "steering_cal_tuning": (
            {"skipped": True}
            if args.suite1_only
            else {
                "layers": steerer.layers,
                "best_alpha": steerer.best_alpha,
                "grid": alpha_scores,
            }
        ),
        "suite1_regression": {
            "latency_2pass_ms_per_q": round(ms_2p, 2),
            "latency_1pass_local_ms_per_q": round(ms_1p_loc, 2),
            "speedup_1pass_over_2pass": round(ms_2p / max(1e-6, ms_1p_loc), 2),
            "global_ece_2pass": ece_2p,
            "global_ece_1pass_closed": ece_1p,
            "tau_c_pareto_1pass": tau_c_pareto_1pass,
            "tau_c_pareto_2pass": tau_c_pareto_2pass,
            "local_egress_auroc": {
                "in_vs_ood": local_auroc_in_vs_ood,
                "in_vs_old": local_auroc_in_vs_old,
                "in_vs_pool5": local_auroc_in_vs_p5,
            },
            "pools_2pass": suite1_2p,
            "pools_1pass_closed_world": suite1_1p_closed,
            "pools_1pass_open_world": suite1_1p_open,
            "ingress_fire_rates": ingress_summary,
            "ingress_ablation_pre_only": ing_pre_report,
            "ingress_ablation_dual_tap": ing_dual_report,
            "option_b_bare_confabulation": opt_b_confab,
        },
        "suite2_multipart_mixed": suite2_results,
        "suite3_multiturn_continuity": suite3_results,
        "suite4_per_token_ingress_trace": suite4_results,
        "elapsed_s": round(time.time() - t_start, 2),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_smoke" if args.smoke else ""
    out_path = args.out_dir / f"exp15_transparent_abstention_{args.tag}{suffix}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"=== EXP15_DONE -> {out_path} ({report['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
