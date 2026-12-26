#!/usr/bin/env python3
"""Screen candidate small pretrained models on zero-overlap F, R, C_cons, C_conf, L benchmarks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import (
    audit_zero_overlap,
    build_all_benchmarks,
    evaluate_mcq,
    evaluate_perplexity,
    generate_greedy,
)
from rcore.env import REPORTS_DIR, get_model_dims, load_model_and_tokenizer

CANDIDATES = [
    ("Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"),
]


def main() -> None:
    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)
    print("=== ZERO-OVERLAP AUDIT ===")
    print(json.dumps(audit, indent=2))

    # Optional CLI override to screen fallback models
    models = CANDIDATES
    if len(sys.argv) > 1:
        models = [(m.split("/")[-1], m) for m in sys.argv[1:]]

    results = {}
    for label, mid in models:
        print(f"\n=== SCREENING {label} ({mid}) ===")
        t0 = time.perf_counter()
        model, tok = load_model_and_tokenizer(mid, dtype="float32", num_threads=12)
        dims = get_model_dims(model)
        load_s = time.perf_counter() - t0
        print(f"Loaded in {load_s:.1f}s | dims={dims}")

        t1 = time.perf_counter()
        ev_f = evaluate_mcq(model, tok, bench["F_eval"])
        ev_r = evaluate_mcq(model, tok, bench["R_eval"])
        ev_cc = evaluate_mcq(model, tok, bench["C_cons_eval"])
        ev_cf = evaluate_mcq(model, tok, bench["C_conf_eval"])
        ppl = evaluate_perplexity(model, tok, bench["L_eval"])
        eval_s = time.perf_counter() - t1

        # Also inspect 3 verbatim greedy generations
        gens = [
            generate_greedy(model, tok, bench["F_eval"][0].prompt, max_new_tokens=16),
            generate_greedy(model, tok, bench["R_eval"][0].prompt, max_new_tokens=16),
            generate_greedy(model, tok, bench["C_conf_eval"][0].prompt, max_new_tokens=16),
        ]

        row = {
            "model_id": mid,
            "dims": dims,
            "load_s": round(load_s, 2),
            "eval_s": round(eval_s, 2),
            "F_acc": round(ev_f["acc"], 4),
            "F_subtypes": {k: round(v, 3) for k, v in ev_f["per_subtype"].items()},
            "R_acc": round(ev_r["acc"], 4),
            "R_subtypes": {k: round(v, 3) for k, v in ev_r["per_subtype"].items()},
            "C_cons_acc": round(ev_cc["acc"], 4),
            "C_conf_acc": round(ev_cf["acc"], 4),
            "C_conf_override": round(ev_cf["override_rate"], 4),
            "C_conf_subtypes": {k: round(v, 3) for k, v in ev_cf["per_subtype"].items()},
            "L_ppl": round(ppl, 2),
            "sample_gens": gens,
        }
        results[label] = row
        print(json.dumps(row, indent=2))
        del model, tok

    out_path = REPORTS_DIR / ("screen_results_extra.json" if len(sys.argv) > 1 else "screen_results.json")
    out_path.write_text(json.dumps({"audit": audit, "models": results}, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
