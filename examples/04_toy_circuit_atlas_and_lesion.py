#!/usr/bin/env python3
"""Example 04: Forward-Only Circuit Atlas & MLP vs Attention Lesion Localization.

Builds a ModelAtlas + CircuitLibrary on CAL, wraps the model in ForwardOnlyModelWrapper
(forbidding `.parameters()`, `.state_dict()`, and `.model`), and localizes blind lesions
across Healthy, MLP-only, Attention-only, and Simultaneous MLP+Attn ("both") faults.

Usage:
  python examples/04_toy_circuit_atlas_and_lesion.py --toy
  python examples/04_toy_circuit_atlas_and_lesion.py --model Qwen/Qwen2.5-0.5B-Instruct
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from examples._toy_model import load_demo_model
from rcore.benchmarks import build_all_benchmarks
from rcore.cli import _slice_mini_bench
from rcore.env import get_model_dims
from rcore.hooks import scale_sublayers
from rcore.library import (
    ForwardOnlyModelWrapper,
    build_circuit_library,
    build_diag_items,
    build_model_atlas,
    diagnose_model_lesion,
)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="BLB Example 04: Forward-Only Circuit Atlas & Lesion Localization")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--toy", action="store_true", help="Run instant CPU demo with 6-layer ToyCausalLM")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)

    model, tok = load_demo_model(args.model, toy=args.toy, dtype=args.dtype, device=args.device)
    bench = _slice_mini_bench(build_all_benchmarks()) if args.toy else build_all_benchmarks()
    n_layers = get_model_dims(model)["num_layers"]
    edit_layers = [2, 3, 4] if args.toy else list(range(int(round(0.35 * (n_layers - 1))), int(round(0.85 * (n_layers - 1)))))
    fault_layers = [2, 3] if args.toy else [edit_layers[1], edit_layers[2]]

    atlas = build_model_atlas(model, tok, bench, split="cal")
    lib = build_circuit_library(model, tok, bench, edit_layers=edit_layers, knockout_frac=0.10, split="cal")
    diag_items = build_diag_items(bench, split="eval")

    # Enforce strict black-box forward-only access
    fw = ForwardOnlyModelWrapper(model)
    try:
        fw.parameters()
        raise RuntimeError("ForwardOnlyModelWrapper failed to block .parameters()!")
    except PermissionError:
        pass

    scenarios = [
        ("Healthy", {}, {}),
        ("MLP lesion", {li: 0.1 for li in fault_layers}, {}),
        ("Attn lesion", {}, {li: 0.1 for li in fault_layers}),
        ("MLP+Attn both", {li: 0.1 for li in fault_layers}, {li: 0.1 for li in fault_layers}),
    ]

    print(f"=== Example 04: Forward-Only Lesion Localization (fault_layers={fault_layers}) ===")
    print(f"{'Scenario':<15} | {'Lesioned':>8} | {'Pred Mod':>8} | {'Pred Layers':<14} | {'MaxGainDrop':>11}")
    print("-" * 68)
    results = {}
    for name, mlp_s, attn_s in scenarios:
        with scale_sublayers(model, mlp_scales=mlp_s, attn_scales=attn_s):
            diag = diagnose_model_lesion(fw, tok, atlas, lib, diag_items)
        results[name] = diag
        print(
            f"{name:<15} | {str(diag['is_lesioned']):>8} | {str(diag['pred_module']):>8} | "
            f"{str(diag['pred_layers_gain_drop']):<14} | {diag['max_gain_drop']:11.4f}"
        )
    return results


if __name__ == "__main__":
    main()
