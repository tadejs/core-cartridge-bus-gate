#!/usr/bin/env python3
"""User-facing operator demo: inspect, isolate, abstain, steer, and hot-swap DB cartridges.

Usage:
  .venv/bin/python scripts/demo_operators.py --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import build_all_benchmarks, evaluate_mcq
from rcore.env import get_model_dims, load_model_and_tokenizer
from rcore.operators import (
    abstain_or_answer,
    carve_core,
    combine_profiles,
    compute_mode_steering_vectors,
    fit_epistemic_sensor,
    score_channels,
    steer_generate,
    transplant_db,
)
from scripts.run_exp03b_transplant_fix import build_value_masked_kl_mlp_db
from scripts.run_exp03d_clean_transplant import build_clean_atomic_items, eval_cot_clean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--core-layers", default="14,15,16,17,18,19,20,21,22")
    ap.add_argument("--db-layers", default="4,5,6,7,8")
    args = ap.parse_args()

    bench = build_all_benchmarks()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    dims = get_model_dims(model)
    core_l = [int(x) for x in args.core_layers.split(",") if int(x) < dims["num_layers"]]
    db_l = [int(x) for x in args.db_layers.split(",") if int(x) < dims["num_layers"]]

    print(f"Loaded {args.model} ({dims['num_layers']}L, {dims['n_params']/1e6:.1f}M params)")

    # 1. Text Operator: Epistemic Sensor (U_DB)
    sensor = fit_epistemic_sensor(
        model, tok,
        [it.prompt for it in bench["F_cal"]],
        [it.prompt for it in bench["R_cal"]],
        layers=core_l,
    )
    print(f"\n[1] Epistemic Sensor trained (train AUROC={sensor.train_auroc:.3f})")
    for label, p in [
        ("Factual query", bench["F_eval"][0].prompt),
        ("Symbolic query", bench["R_eval"][0].prompt),
        ("Counterfactual", bench["C_conf_eval"][0].prompt),
    ]:
        res = abstain_or_answer(model, tok, p, sensor, threshold=0.65, max_new_tokens=14)
        print(f"  {label:16s} | U_DB={res['u_db']:.3f} | abstained={res['abstained']} | out={res['output']!r}")

    # 2. Text Operator: Small-Alpha Mode Steering (Contextual vs Parametric)
    steer_layers = list(range(dims["num_layers"] // 2, dims["num_layers"] - 2))
    vecs = compute_mode_steering_vectors(
        model, tok,
        [it.prompt for it in bench["C_conf_cal"]],
        [it.prompt for it in bench["F_cal"]],
        layers=steer_layers,
    )
    print("\n[2] Mode Steering on Counterfactual Query (small alpha):")
    cf_prompt = bench["C_conf_eval"][0].prompt
    for a in (-0.12, 0.0, 0.12):
        out = steer_generate(model, tok, cf_prompt, vecs, alpha=a, max_new_tokens=14)
        print(f"  alpha={a:+.2f} -> {out['output']!r}")

    # 3. Model Operator: Carve Core (zero SGD, F2 l2_b1.2 kr=0.85)
    print(f"\n[3] Carving Reasoning Core on L={core_l} (zero SGD, F2 l2_b1.2, kr=0.85):")
    print(f"  Before: F={evaluate_mcq(model, tok, bench['F_eval'])['acc']:.3f}, R={evaluate_mcq(model, tok, bench['R_eval'])['acc']:.3f}")
    sf = score_channels(model, tok, [it.prompt for it in bench["F_cal"]], law="l2", layers=core_l, token_slice="last")
    sr = score_channels(model, tok, [it.prompt for it in bench["R_cal"]], law="l2", layers=core_l, token_slice="last")
    sl = score_channels(model, tok, bench["L_cal"], law="l2", layers=core_l, token_slice="last")
    prof = combine_profiles({"F": sf, "R": sr, "L": sl}, {"R": 1.0, "L": 0.4, "F": -1.2})
    carve_core(model, prof, keep_ratio=0.85, layers=core_l)
    print(f"  After : F={evaluate_mcq(model, tok, bench['F_eval'])['acc']:.3f}, R={evaluate_mcq(model, tok, bench['R_eval'])['acc']:.3f}")

    # 4. Model Operator: Reversible Value-Masked KL-Anchored Facts DB Hot-Swap
    print(f"\n[4] Building & Hot-Swapping World A <-> World B DB Cartridges on L={db_l} (frozen Core):")
    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]
    anchors = bench["L_cal"] + [it.prompt for it in bench["R_cal"][:8]]
    cart_a = build_value_masked_kl_mlp_db(model, tok, wA["facts"], db_l, anchors, name="WorldA", rank=16, epochs=12, lr=2.5e-3, kl_weight=2.0)
    cart_b = build_value_masked_kl_mlp_db(model, tok, wB["facts"], db_l, anchors, name="WorldB", rank=16, epochs=12, lr=2.5e-3, kl_weight=2.0)
    atom_a, atom_b = build_clean_atomic_items(wA), build_clean_atomic_items(wB)
    with transplant_db(model, cart_a):
        res_a = eval_cot_clean(model, tok, atom_a, wA)
    with transplant_db(model, cart_b):
        res_b = eval_cot_clean(model, tok, atom_b, wB)
    print(f"  World A DB: atomic={res_a['step1_atomic_acc']:.3f} | CoT-BUS comp={res_a['acc']:.3f}")
    print(f"  World B DB: atomic={res_b['step1_atomic_acc']:.3f} | CoT-BUS comp={res_b['acc']:.3f}")


if __name__ == "__main__":
    main()
