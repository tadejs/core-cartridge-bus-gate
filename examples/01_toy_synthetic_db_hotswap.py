#!/usr/bin/env python3
"""Example 01: Reversible Synthetic DB Hot-Swap (World A <-> World B) on a Frozen Backbone.

Demonstrates compiling two conflicting parametric DB cartridges over the exact same
12 nonce entities (Varia, Keldon, ...) using strictly unseen eval templates, hot-swapping
Bare -> +DB_A -> +DB_B -> Bare Restored, and verifying exact weight restoration (<= 1e-6).

Usage:
  python examples/01_toy_synthetic_db_hotswap.py --toy
  python examples/01_toy_synthetic_db_hotswap.py --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples._toy_model import load_demo_model
from rcore.benchmarks import build_all_benchmarks, evaluate_hotswap, evaluate_mcq
from rcore.env import get_model_dims
from rcore.operators import (
    build_value_masked_kl_mlp_db,
    snapshot_mlp_down_weights,
    transplant_db,
)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="BLB Example 01: Reversible DB Hot-Swap")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--toy", action="store_true", help="Run instant CPU demo with 6-layer ToyCausalLM")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    model, tok = load_demo_model(args.model, toy=args.toy, dtype=args.dtype, device=args.device)
    bench = build_all_benchmarks()
    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]

    n_layers = get_model_dims(model)["num_layers"]
    db_layers = [2, 3] if args.toy else ([4, 5, 6, 7, 8] if n_layers == 24 else list(range(2, min(7, n_layers - 1))))
    facts_a = wA["facts"][:4] if args.toy else wA["facts"]
    facts_b = wB["facts"][:4] if args.toy else wB["facts"]
    eval_a = wA["atomic_eval_unseen"][:8] if args.toy else wA["atomic_eval_unseen"]
    eval_b = wB["atomic_eval_unseen"][:8] if args.toy else wB["atomic_eval_unseen"]

    anchors = [it.prompt for it in bench["R_cal"][:6]] + bench["L_cal"][:4]
    null_anchors = bench["CAL_NULL"]["template_anchors"][:8] if args.toy else bench["CAL_NULL"]["template_anchors"]
    rank, epochs = (4, 3) if args.toy else (16, 10)

    print(f"=== Example 01: DB Hot-Swap ({'ToyCausalLM' if args.toy else args.model}, layers={db_layers}) ===")
    cart_a = build_value_masked_kl_mlp_db(
        model, tok, facts_a, db_layers, anchors,
        null_anchor_texts=null_anchors, null_act_weight=0.08,
        include_qa_paraphrases=True, supervise_stop_token=True,
        name="World_A_DB", rank=rank, epochs=epochs, kl_weight=3.5,
    )
    cart_b = build_value_masked_kl_mlp_db(
        model, tok, facts_b, db_layers, anchors,
        null_anchor_texts=null_anchors, null_act_weight=0.08,
        include_qa_paraphrases=True, supervise_stop_token=True,
        name="World_B_DB", rank=rank, epochs=epochs, kl_weight=3.5,
    )

    snap_before = snapshot_mlp_down_weights(model)
    bare_a = evaluate_mcq(model, tok, eval_a)["acc"]
    with transplant_db(model, cart_a, scale=1.0):
        res_a = evaluate_mcq(model, tok, eval_a)
    with transplant_db(model, cart_b, scale=1.0):
        res_b = evaluate_mcq(model, tok, eval_b)
    bare_after = evaluate_mcq(model, tok, eval_a)["acc"]

    snap_after = snapshot_mlp_down_weights(model)
    max_diff = max(float(torch.max(torch.abs(snap_after[li] - snap_before[li])).item()) for li in snap_before)
    flip = evaluate_hotswap(res_a, res_b, eval_a)

    print(f"  Bare M_core (before) : World-A unseen acc = {bare_a:.3f}")
    print(f"  +DB_A attached       : World-A unseen acc = {res_a['acc']:.3f}  (qa_source={cart_a.metadata['qa_source']})")
    print(f"  +DB_B attached       : World-B unseen acc = {res_b['acc']:.3f}")
    print(f"  Clean A <-> B Flip   : {flip['clean_flip_rate']:.3f}")
    print(f"  Bare M_core (after)  : World-A unseen acc = {bare_after:.3f} | max_restore_diff = {max_diff:.2e}")
    assert max_diff <= 1e-6, f"Weight restoration violated: {max_diff}"
    return {"bare_before": bare_a, "acc_a": res_a["acc"], "acc_b": res_b["acc"], "flip": flip["clean_flip_rate"], "max_restore_diff": max_diff}


if __name__ == "__main__":
    main()
