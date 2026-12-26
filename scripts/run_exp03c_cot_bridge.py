#!/usr/bin/env python3
"""Experiment 03c: Bridging the Reasoning Gap (CoT Externalized Memory Bus Test).

Exp03b proved a textbook Knowledge Editing Reasoning Gap on Qwen2.5-0.5B-Instruct:
  - Transplanted T2b_valKL_mid DB cartridge hits 95.8% (A) / 83.3% (B) atomic recall
    at pplx = 1.00 (zero fluency loss!),
  - YET latent 1-pass compositional accuracy stayed at chance (0.333 / 0.250).

This fast test checks Allen-Zhu & Li (Part 3.2)'s prediction directly:
  If the frozen Core externalizes its retrieved DB fact onto the token/context bus
  (1-step CoT: retrieve atomic fact -> feed back into Core -> apply rule), does
  compositional accuracy & World A <-> B hot-swap FLIP jump from ~chance to ~90%+?
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import (
    MCQItem,
    build_all_benchmarks,
    evaluate_hotswap,
    evaluate_mcq,
    evaluate_perplexity,
    score_choices_logprob,
    wrap_ctx_qa,
)
from rcore.env import REPORTS_DIR, get_model_dims, load_model_and_tokenizer
from rcore.hooks import compute_down_pullback_gram
from rcore.operators import carve_core, combine_profiles, score_channels, transplant_db
from scripts.run_exp03b_transplant_fix import build_value_masked_kl_mlp_db


def eval_cot_bridged_comp(model, tok, atomic_items, comp_items, world_name: str):
    """Two-step Memory Bus execution on the frozen Core + transplanted DB:
      Step 1 (DB Read) : argmax over atomic candidates using the transplanted DB cartridge.
      Step 2 (Core Run): write retrieved fact onto the context bus and deduce the rule answer!
    """
    retrieved_items = []
    step1_hits = 0
    for at_it, cp_it in zip(atomic_items, comp_items):
        cands = [at_it.target] + list(at_it.distractors)
        lps = score_choices_logprob(model, tok, at_it.prompt, cands)
        pred_val = cands[int(max(range(len(cands)), key=lambda i: lps[i]))]
        step1_hits += int(pred_val == at_it.target)

        ent = at_it.entities[0]
        if at_it.subtype == "league":
            fact_line = f"{ent} belongs to the {pred_val} league. "
            rule_part = cp_it.prompt.split("Note: ")[1].split("\nQuestion:")[0]
            q_part = cp_it.prompt.split("Question: ")[1].split("\nAnswer:")[0]
        else:
            fact_line = f"{ent} flies a {pred_val} banner. "
            rule_part = cp_it.prompt.split("Note: ")[1].split("\nQuestion:")[0]
            q_part = cp_it.prompt.split("Question: ")[1].split("\nAnswer:")[0]

        bridged_prompt = wrap_ctx_qa(rule_part + " " + fact_line, q_part)
        retrieved_items.append(MCQItem(
            item_id=cp_it.item_id + "_cot",
            regime=cp_it.regime,
            subtype=cp_it.subtype,
            prompt=bridged_prompt,
            target=cp_it.target,
            distractors=cp_it.distractors,
            entities=cp_it.entities,
            metadata=cp_it.metadata,
        ))
    ev = evaluate_mcq(model, tok, retrieved_items)
    ev["step1_atomic_acc"] = step1_hits / max(1, len(atomic_items))
    return ev


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--mid-layers", default="4,5,6,7,8")
    ap.add_argument("--core-layers", default="14,15,16,17,18,19,20,21,22")
    args = ap.parse_args()

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    mid_l = [int(x) for x in args.mid_layers.split(",")]
    core_l = [int(x) for x in args.core_layers.split(",")]

    # Isolate M_core (same config from Exp02 if present)
    exp02_path = REPORTS_DIR / f"exp02_formalisms_{args.tag}.json"
    if exp02_path.exists():
        e2 = json.loads(exp02_path.read_text())
        core_l = e2["db_layers"]
        kr = e2["best_core"]["keep_ratio"]
        law_tag = e2["best_core"].get("law", "l2")
        law = "l2" if law_tag.startswith("l2") else ("loudness" if law_tag.startswith("loud") else "pullback")
    else:
        kr, law = 0.85, "l2"
    pb_g = {li: compute_down_pullback_gram(model, li) for li in core_l} if law == "pullback" else None
    sf = score_channels(model, tok, [it.prompt for it in bench["F_cal"]], law=law, layers=core_l, token_slice="last", pullback_grams=pb_g)
    sr = score_channels(model, tok, [it.prompt for it in bench["R_cal"]], law=law, layers=core_l, token_slice="last", pullback_grams=pb_g)
    sl = score_channels(model, tok, bench["L_cal"], law=law, layers=core_l, token_slice="last", pullback_grams=pb_g)
    prof = combine_profiles({"F": sf, "R": sr, "L": sl}, {"R": 1.0, "L": 0.4, "F": -1.2})
    carve_core(model, prof, kr, layers=core_l)

    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]
    anchors = bench["L_cal"] + [it.prompt for it in bench["R_cal"][:12]]
    cart_a = build_value_masked_kl_mlp_db(model, tok, wA["facts"], mid_l, anchors, name="T2b_mid_A", rank=16, epochs=14, lr=2.5e-3, kl_weight=2.0)
    cart_b = build_value_masked_kl_mlp_db(model, tok, wB["facts"], mid_l, anchors, name="T2b_mid_B", rank=16, epochs=14, lr=2.5e-3, kl_weight=2.0)

    # Compare: (1) bare M_core CoT (no DB), (2) M_core + DB_A CoT, (3) M_core + DB_B CoT, (4) latent vs CoT
    bare_a = eval_cot_bridged_comp(model, tok, wA["atomic_eval"], wA["comp_eval"], "A")
    with transplant_db(model, cart_a, scale=1.0):
        lat_a = evaluate_mcq(model, tok, wA["comp_eval"])
        cot_a = eval_cot_bridged_comp(model, tok, wA["atomic_eval"], wA["comp_eval"], "A")
    with transplant_db(model, cart_b, scale=1.0):
        lat_b = evaluate_mcq(model, tok, wB["comp_eval"])
        cot_b = eval_cot_bridged_comp(model, tok, wB["atomic_eval"], wB["comp_eval"], "B")

    flip_lat = evaluate_hotswap(lat_a, lat_b, wA["comp_eval"])
    flip_cot = evaluate_hotswap(cot_a, cot_b, wA["comp_eval"])

    out = {
        "model_id": args.model, "tag": args.tag, "mid_layers": mid_l,
        "core_cfg": {"law": law, "kr": kr, "core_layers": core_l},
        "bare_core_W_A": {"step1_atomic": round(bare_a["step1_atomic_acc"], 4), "cot_comp": round(bare_a["acc"], 4)},
        "dbA": {"step1_atomic": round(cot_a["step1_atomic_acc"], 4), "latent_comp": round(lat_a["acc"], 4), "cot_comp": round(cot_a["acc"], 4)},
        "dbB": {"step1_atomic": round(cot_b["step1_atomic_acc"], 4), "latent_comp": round(lat_b["acc"], 4), "cot_comp": round(cot_b["acc"], 4)},
        "hotswap_latent": flip_lat,
        "hotswap_cot_bridged": flip_cot,
        "ce_A": [cart_a.metadata["ce_start"], cart_a.metadata["ce_end"]],
        "ce_B": [cart_b.metadata["ce_start"], cart_b.metadata["ce_end"]],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = REPORTS_DIR / f"exp03c_cot_bridge_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"=== EXP03C COMPLETE ({args.tag}) in {out['elapsed_s']:.1f}s ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
