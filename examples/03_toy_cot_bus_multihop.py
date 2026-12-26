#!/usr/bin/env python3
"""Example 03: Latent Multi-Hop Gap vs Zero-Oracle CoT-BUS (`cot_bus='auto'`).

Demonstrates why atomic-only DB cartridges struggle with direct 1-pass latent multi-hop
composition, and how Zero-Oracle CoT-BUS bridges the gap by:
  1. Parsing ONLY the prompt (zero caller entity, relation, or candidate list!).
  2. Retrieving the atomic fact from M_spliced with Two-Axis uncertainty gating.
  3. Executing the rule deduction on the clean Backbone M_core (gamma=0, cartridge detached!).

Usage:
  python examples/03_toy_cot_bus_multihop.py --toy
  python examples/03_toy_cot_bus_multihop.py --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples._toy_model import load_demo_model
from rcore.benchmarks import build_all_benchmarks, build_cot_bus_comp_items, evaluate_mcq
from rcore.cli import _slice_mini_bench
from rcore.env import get_model_dims
from rcore.operators import build_value_masked_kl_mlp_db, transplant_db
from rcore.splice import build_spliced_model, fit_axis1_gate, query_with_uncertainty


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="BLB Example 03: Latent Reasoning Gap vs Zero-Oracle CoT-BUS")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--toy", action="store_true", help="Run instant CPU demo with 6-layer ToyCausalLM")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    model, tok = load_demo_model(args.model, toy=args.toy, dtype=args.dtype, device=args.device)
    bench = build_all_benchmarks()
    cal_bench = _slice_mini_bench(bench) if args.toy else bench
    wA = bench["W_synth"]["A"]

    n_layers = get_model_dims(model)["num_layers"]
    db_layers = [2, 3] if args.toy else ([4, 5, 6, 7, 8] if n_layers == 24 else list(range(2, min(7, n_layers - 1))))
    facts = wA["facts"][:4] if args.toy else wA["facts"]
    anchors = [it.prompt for it in cal_bench["R_cal"]] + list(cal_bench["L_cal"])
    null_anchors = list(cal_bench["CAL_NULL"]["template_anchors"])

    # Strictly atomic training (ZERO coin/metal rules!)
    cart = build_value_masked_kl_mlp_db(
        model, tok, facts, db_layers, anchors,
        null_anchor_texts=null_anchors, null_act_weight=0.08,
        include_qa_paraphrases=True, supervise_stop_token=True,
        name="World_A_AtomicOnly", rank=(4 if args.toy else 16), epochs=(2 if args.toy else 10), kl_weight=3.5,
    )
    ax1 = fit_axis1_gate(model, tok, cal_bench, format_balanced=True, use_pca=True)
    spliced = build_spliced_model(model, tok, cart, cal_bench, facts, axis1_gate=ax1)

    # 1. Compare direct 1-pass latent composition vs Gold-fact CoT-BUS ceiling
    n_eval = 4 if args.toy else len(wA["comp_eval"])
    latent_items = build_cot_bus_comp_items(wA, include_gold_fact=False)[:n_eval]
    gold_items = build_cot_bus_comp_items(wA, include_gold_fact=True)[:n_eval]
    with transplant_db(model, cart, scale=1.0):
        latent_acc = evaluate_mcq(model, tok, latent_items)["acc"]
    gold_acc = evaluate_mcq(model, tok, gold_items)["acc"]

    # 2. Zero-Oracle CoT-BUS (prompt-only! zero caller entity/relation/candidates)
    in_comp_prompt = wA["comp_eval"][0].prompt
    ood_comp_prompt = bench["OOD_SYNTH"]["comp_eval"][0].prompt
    res_in = query_with_uncertainty(spliced, tok, in_comp_prompt, cot_bus="auto", max_new_tokens=6)
    res_ood = query_with_uncertainty(spliced, tok, ood_comp_prompt, cot_bus="auto", max_new_tokens=6)

    print(f"=== Example 03: Latent Gap vs Zero-Oracle CoT-BUS ({'ToyCausalLM' if args.toy else args.model}) ===")
    print(f"  Direct 1-pass latent comp MCQ acc : {latent_acc:.3f}")
    print(f"  Gold-in-context Backbone ceiling  : {gold_acc:.3f}")
    print(f"  [IN_DB Zero-Oracle]  mode={res_in['cot_bus_mode']} parsed=({res_in.get('parsed_entity')}, {res_in.get('parsed_relation')})")
    print(f"                       abstained={res_in['abstained']} | step1_fact={res_in.get('retrieved_fact')!r} | output={res_in['output']!r}")
    print(f"  [OOD   Zero-Oracle]  mode={res_ood['cot_bus_mode']} parsed=({res_ood.get('parsed_entity')}, {res_ood.get('parsed_relation')})")
    print(f"                       abstained={res_ood['abstained']} | output={res_ood['output']!r}")
    return {"latent_acc": latent_acc, "gold_acc": gold_acc, "in_res": res_in, "ood_res": res_ood}


if __name__ == "__main__":
    main()
