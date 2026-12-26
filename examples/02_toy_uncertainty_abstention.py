#!/usr/bin/env python3
"""Example 02: 6-Pool Cartridge-Provenance Firewall & Two-Axis Uncertainty Gate.

Shows how U(x) = q_DB(x) * (1 - Gate2A(x) * Gate2B(x)) separates all 6 disjoint pools:
  1. IN_DB_UNSEEN           (answer via DB)
  2. OOD_SYNTH              (abstain: unseen nonce entity)
  3. OLD_WORLD / COMPLETION (abstain: real-world fact not written by attached DB -> Gate 2A)
  4. PURE_R                 (answer via clean Backbone M_core: q_DB < tau_q)
  5. KNOWN_ENT_UNSTORED_REL (abstain: known entity + unseen relation after entity)
  6. ADVERSARIAL_FORMAT_SWAP (short Wh- pure R vs verbose 2-sentence Y/N OOD/OLD factual)
Also demonstrates real `scale=0.0` bare scoring (no hardcoded c_DB=0).

Usage:
  python examples/02_toy_uncertainty_abstention.py --toy
  python examples/02_toy_uncertainty_abstention.py --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples._toy_model import load_demo_model
from rcore.benchmarks import build_all_benchmarks
from rcore.cli import _slice_mini_bench
from rcore.env import get_model_dims
from rcore.operators import build_value_masked_kl_mlp_db
from rcore.splice import build_spliced_model, fit_axis1_gate


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="BLB Example 02: 6-Pool Two-Axis Uncertainty Firewall")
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
    null_anchors = list(cal_bench["CAL_NULL"]["template_anchors"]) + list(bench["KNOWN_ENT_CAL_NEG_ANCHORS"][:6 if args.toy else 36])

    cart = build_value_masked_kl_mlp_db(
        model, tok, facts, db_layers, anchors,
        null_anchor_texts=null_anchors, null_act_weight=0.08,
        include_qa_paraphrases=True, supervise_stop_token=True,
        name="World_A_Firewall", rank=(4 if args.toy else 16), epochs=(2 if args.toy else 10), kl_weight=3.5,
    )
    ax1 = fit_axis1_gate(model, tok, cal_bench, format_balanced=True, use_pca=True)
    spliced = build_spliced_model(model, tok, cart, cal_bench, facts, axis1_gate=ax1)

    pools = {
        "1_IN_DB_UNSEEN": [it.prompt for it in wA["atomic_eval_unseen"][:4]],
        "2_OOD_SYNTH": [it.prompt for it in bench["OOD_SYNTH"]["atomic_eval_unseen"][:4]],
        "3_OLD_WORLD": [it.prompt for it in bench["F_eval"][:4]],
        "3b_OLD_COMPLETION": [it.prompt for it in bench["OLD_WORLD_COMPLETION"][:4]],
        "4_PURE_R": [it.prompt for it in bench["R_eval"][:4]],
        "5_KNOWN_UNSTORED": [it.prompt for it in bench["KNOWN_ENT_UNSTORED_REL"][:4]],
        "6a_ADV_SHORT_WH_R": [it.prompt for it in bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"][:4]],
        "6b_ADV_VERBOSE_YN": [it.prompt for it in bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"][:4]],
    }

    print(f"=== Example 02: 6-Pool Provenance Firewall (g_top1_floor={spliced.axis2_gate.g_top1_floor:.2f}) ===")
    print(f"{'Pool':<20} | {'q_DB':>5} | {'G2A':>5} | {'G2B':>5} | {'c_DB':>5} | {'U':>5} | {'Abstain':>7}")
    print("-" * 68)
    summary = {}
    for pname, ps in pools.items():
        sc = spliced.score_prompts(tok, ps)
        row = {
            "q_DB": float(np.mean(sc["q_DB"])), "gate2a": float(np.mean(sc["gate2a"])),
            "gate2b": float(np.mean(sc["gate2b"])), "c_DB": float(np.mean(sc["c_DB"])),
            "U": float(np.mean(sc["U"])), "abstain_rate": float(np.mean(sc["abstained"])),
        }
        summary[pname] = row
        print(f"{pname:<20} | {row['q_DB']:5.2f} | {row['gate2a']:5.2f} | {row['gate2b']:5.2f} | {row['c_DB']:5.2f} | {row['U']:5.2f} | {row['abstain_rate']:7.2f}")

    # Real scale=0.0 bare forward scoring (zero hardcoded c_DB=0)
    bare_sc = spliced.score_bare(tok, pools["1_IN_DB_UNSEEN"])
    print(f"\n  Bare scale=0.0 check on IN_DB_UNSEEN: mean g_top1={np.mean(bare_sc['g_top1']):.4f}, s_key={np.mean(bare_sc['s_key']):.4f}, c_DB={np.mean(bare_sc['c_DB']):.3f}")
    return summary


if __name__ == "__main__":
    main()
