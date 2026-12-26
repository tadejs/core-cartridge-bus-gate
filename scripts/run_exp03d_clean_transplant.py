#!/usr/bin/env python3
"""Experiment 03d: Clean Completion-Wrapper Transplant B & Hot-Swap Test.

Fixes the prompt-wrapper casing/bias floor discovered in Exp03c:
  - Previous `\nAnswer:` + lowercase `silver/bronze` scored only 0.333 even with GOLD
    facts in context!
  - Here we use natural completion triggers (e.g., `"{ent} uses"` / `"{ent} forges"`)
    and FIRST verify `gold_in_context_acc` on the unmodified model before testing
    latent 1-pass AND 1-step CoT-bridged transfer from atomic-only DB cartridges!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import (
    MCQItem,
    build_all_benchmarks,
    evaluate_hotswap,
    evaluate_mcq,
    evaluate_perplexity,
    generate_greedy,
    score_choices_logprob,
)
from rcore.env import REPORTS_DIR, load_model_and_tokenizer
from rcore.hooks import compute_down_pullback_gram, scale_sublayers
from rcore.operators import carve_core, combine_profiles, score_channels, transplant_db
from scripts.run_exp03b_transplant_fix import build_value_masked_kl_mlp_db


def build_clean_comp_items(world_dict: dict, *, include_gold_fact: bool = False) -> List[MCQItem]:
    """Natural completion-trigger compositional queries with exact A-vs-B distractors."""
    items = []
    for fact, cp in zip(world_dict["facts"], world_dict["comp_eval"]):
        ent = fact.entity
        if fact.relation == "league":
            rule = (
                "If a city belongs to the Boreal league, it uses silver coins. "
                "If a city belongs to the Austral league, it uses copper coins. "
                "If a city belongs to the Solstice league, it uses gold coins. "
                "If a city belongs to the Equinox league, it uses bronze coins. "
                "If a city belongs to the Meridian league, it uses ivory coins. "
                "If a city belongs to the Zenith league, it uses jade coins."
            )
            gold_s = f" {ent} belongs to the {fact.value} league." if include_gold_fact else ""
            prompt = f"{rule}{gold_s} Therefore, {ent} uses"
        else:
            rule = (
                "Cities with a crimson banner forge iron. "
                "Cities with an amber banner forge brass. "
                "Cities with a cobalt banner forge steel. "
                "Cities with an emerald banner forge tin. "
                "Cities with a violet banner forge nickel. "
                "Cities with an ochre banner forge pewter."
            )
            gold_s = f" {ent} flies a {fact.value} banner." if include_gold_fact else ""
            prompt = f"{rule}{gold_s} Therefore, {ent} forges"
        items.append(MCQItem(
            item_id=cp.item_id + ("_gold" if include_gold_fact else "_clean"),
            regime=cp.regime, subtype=cp.subtype, prompt=prompt,
            target=cp.target, distractors=cp.distractors, entities=cp.entities, metadata=cp.metadata,
        ))
    return items


def build_clean_atomic_items(world_dict: dict) -> List[MCQItem]:
    items = []
    for fact, at in zip(world_dict["facts"], world_dict["atomic_eval"]):
        ent = fact.entity
        if fact.relation == "league":
            prompt = f"The league of {ent} is"
        else:
            prompt = f"The banner color of {ent} is"
        items.append(MCQItem(
            item_id=at.item_id + "_clean", regime=at.regime, subtype=at.subtype,
            prompt=prompt, target=at.target, distractors=at.distractors, entities=at.entities, metadata=at.metadata,
        ))
    return items


def eval_cot_clean(model, tok, clean_atom_items, world_dict):
    """Step 1: retrieve atomic fact from transplanted DB. Step 2: write to context bus & apply rule."""
    bridged = []
    step1_hits = 0
    for fact, at_it, cp in zip(world_dict["facts"], clean_atom_items, world_dict["comp_eval"]):
        cands = [at_it.target] + list(at_it.distractors)
        lps = score_choices_logprob(model, tok, at_it.prompt, cands)
        pred_val = cands[int(max(range(len(cands)), key=lambda i: lps[i]))]
        step1_hits += int(pred_val == at_it.target)
        ent = fact.entity
        if fact.relation == "league":
            rule = (
                "If a city belongs to the Boreal league, it uses silver coins. "
                "If a city belongs to the Austral league, it uses copper coins. "
                "If a city belongs to the Solstice league, it uses gold coins. "
                "If a city belongs to the Equinox league, it uses bronze coins. "
                "If a city belongs to the Meridian league, it uses ivory coins. "
                "If a city belongs to the Zenith league, it uses jade coins."
            )
            prompt = f"{rule} {ent} belongs to the {pred_val} league. Therefore, {ent} uses"
        else:
            rule = (
                "Cities with a crimson banner forge iron. "
                "Cities with an amber banner forge brass. "
                "Cities with a cobalt banner forge steel. "
                "Cities with an emerald banner forge tin. "
                "Cities with a violet banner forge nickel. "
                "Cities with an ochre banner forge pewter."
            )
            prompt = f"{rule} {ent} flies a {pred_val} banner. Therefore, {ent} forges"
        bridged.append(MCQItem(
            item_id=cp.item_id + "_cot", regime=cp.regime, subtype=cp.subtype,
            prompt=prompt, target=cp.target, distractors=cp.distractors, entities=cp.entities, metadata=cp.metadata,
        ))
    ev = evaluate_mcq(model, tok, bridged)
    ev["step1_atomic_acc"] = step1_hits / max(1, len(clean_atom_items))
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mid-layers", default="4,5,6,7,8")
    ap.add_argument("--late-layers", default="14,15,16,17,18")
    ap.add_argument("--epochs", type=int, default=14)
    args = ap.parse_args()

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    mid_l = [int(x) for x in args.mid_layers.split(",")]
    late_l = [int(x) for x in args.late_layers.split(",")]
    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]

    atom_a = build_clean_atomic_items(wA)
    atom_b = build_clean_atomic_items(wB)
    comp_a = build_clean_comp_items(wA, include_gold_fact=False)
    comp_b = build_clean_comp_items(wB, include_gold_fact=False)
    gold_a = build_clean_comp_items(wA, include_gold_fact=True)
    gold_b = build_clean_comp_items(wB, include_gold_fact=True)

    # 1. Verify GOLD-in-context ceiling on unmodified model!
    g_a = evaluate_mcq(model, tok, gold_a)["acc"]
    g_b = evaluate_mcq(model, tok, gold_b)["acc"]
    base_nofact_a = evaluate_mcq(model, tok, comp_a)["acc"]
    print(f"=== CLEAN WRAPPER CEILING ({args.tag}) | GOLD_in_ctx: A={g_a:.3f}, B={g_b:.3f} | no-fact A={base_nofact_a:.3f} ===")

    # Isolate M_core (same winning config from Exp02)
    exp02_path = REPORTS_DIR / f"exp02_formalisms_{args.tag}.json"
    if exp02_path.exists():
        e2 = json.loads(exp02_path.read_text())
        core_l = e2["db_layers"]
        kr = e2["best_core"]["keep_ratio"]
        law_tag = e2["best_core"].get("law", "l2")
        law = "l2" if law_tag.startswith("l2") else ("loudness" if law_tag.startswith("loud") else "pullback")
    else:
        core_l, kr, law = late_l, 0.85, "l2"
    pb_g = {li: compute_down_pullback_gram(model, li) for li in core_l} if law == "pullback" else None
    sf = score_channels(model, tok, [it.prompt for it in bench["F_cal"]], law=law, layers=core_l, token_slice="last", pullback_grams=pb_g)
    sr = score_channels(model, tok, [it.prompt for it in bench["R_cal"]], law=law, layers=core_l, token_slice="last", pullback_grams=pb_g)
    sl = score_channels(model, tok, bench["L_cal"], law=law, layers=core_l, token_slice="last", pullback_grams=pb_g)
    prof = combine_profiles({"F": sf, "R": sr, "L": sl}, {"R": 1.0, "L": 0.4, "F": -1.2})
    carve_core(model, prof, kr, layers=core_l)

    core_ppl = evaluate_perplexity(model, tok, bench["L_eval"])
    core_ga = evaluate_mcq(model, tok, gold_a)["acc"]
    core_gb = evaluate_mcq(model, tok, gold_b)["acc"]
    core_atom_a = evaluate_mcq(model, tok, atom_a)["acc"]
    core_comp_a = evaluate_mcq(model, tok, comp_a)["acc"]
    print(f"M_core ({law} kr={kr}) | GOLD_in_ctx: A={core_ga:.3f}, B={core_gb:.3f} | bare atomA={core_atom_a:.3f} compA={core_comp_a:.3f} L_ppl={core_ppl:.2f}")

    anchors = bench["L_cal"] + [it.prompt for it in bench["R_cal"][:12]]
    results = []
    for bname, blayers in [("mid", mid_l), ("late", late_l)]:
        cart_a = build_value_masked_kl_mlp_db(model, tok, wA["facts"], blayers, anchors, name=f"T2b_{bname}_A", rank=16, epochs=args.epochs, lr=2.5e-3, kl_weight=2.0)
        cart_b = build_value_masked_kl_mlp_db(model, tok, wB["facts"], blayers, anchors, name=f"T2b_{bname}_B", rank=16, epochs=args.epochs, lr=2.5e-3, kl_weight=2.0)
        with transplant_db(model, cart_a, scale=1.0):
            at_a = evaluate_mcq(model, tok, atom_a)
            lt_a = evaluate_mcq(model, tok, comp_a)
            ct_a = eval_cot_clean(model, tok, atom_a, wA)
            pp_a = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
            gen_a = generate_greedy(model, tok, comp_a[0].prompt, max_new_tokens=6, use_chat_template=False)
        with transplant_db(model, cart_b, scale=1.0):
            at_b = evaluate_mcq(model, tok, atom_b)
            lt_b = evaluate_mcq(model, tok, comp_b)
            ct_b = eval_cot_clean(model, tok, atom_b, wB)
            pp_b = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
            gen_b = generate_greedy(model, tok, comp_b[0].prompt, max_new_tokens=6, use_chat_template=False)

        # Negative control on Attn-ablated Core
        attn_abl = {li: 0.0 for li in range(max(blayers) + 1, model.config.num_hidden_layers)}
        with transplant_db(model, cart_a, scale=1.0), scale_sublayers(model, attn_scales=attn_abl):
            nc_lat = evaluate_mcq(model, tok, comp_a)["acc"]
            nc_cot = eval_cot_clean(model, tok, atom_a, wA)["acc"]

        fl_lat = evaluate_hotswap(lt_a, lt_b, comp_a)
        fl_cot = evaluate_hotswap(ct_a, ct_b, comp_a)
        row = {
            "band": bname, "layers": blayers,
            "ce_A": [cart_a.metadata["ce_start"], cart_a.metadata["ce_end"]],
            "ce_B": [cart_b.metadata["ce_start"], cart_b.metadata["ce_end"]],
            "atomA": round(at_a["acc"], 4), "atomB": round(at_b["acc"], 4),
            "latent_compA": round(lt_a["acc"], 4), "latent_compB": round(lt_b["acc"], 4),
            "latent_flip": fl_lat,
            "cot_compA": round(ct_a["acc"], 4), "cot_compB": round(ct_b["acc"], 4),
            "cot_flip": fl_cot,
            "ppl_ratio_A": round(pp_a, 3), "ppl_ratio_B": round(pp_b, 3),
            "neg_ctrl_attn_ablated": {"latent_compA": round(nc_lat, 4), "cot_compA": round(nc_cot, 4)},
            "gen_latent_A": gen_a["output"], "gen_latent_B": gen_b["output"],
        }
        results.append(row)
        print(
            f"  [{bname:4s}] atom=({row['atomA']:.3f},{row['atomB']:.3f}) | "
            f"LATENT=({row['latent_compA']:.3f},{row['latent_compB']:.3f}) FLIP={fl_lat['clean_flip_rate']:.3f} | "
            f"CoT-BUS=({row['cot_compA']:.3f},{row['cot_compB']:.3f}) FLIP={fl_cot['clean_flip_rate']:.3f} | "
            f"NEG_CTRL=(lat={nc_lat:.3f},cot={nc_cot:.3f}) | ppl×=({row['ppl_ratio_A']:.2f},{row['ppl_ratio_B']:.2f})"
        )

    out = {
        "model_id": args.model, "tag": args.tag,
        "base_ceiling": {"gold_A": round(g_a, 4), "gold_B": round(g_b, 4), "nofact_A": round(base_nofact_a, 4)},
        "core_ceiling": {"gold_A": round(core_ga, 4), "gold_B": round(core_gb, 4), "bare_atomA": round(core_atom_a, 4), "bare_compA": round(core_comp_a, 4), "L_ppl": round(core_ppl, 2)},
        "results": results,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = REPORTS_DIR / f"exp03d_clean_transplant_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"=== EXP03D COMPLETE ({args.tag}) in {out['elapsed_s']:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
