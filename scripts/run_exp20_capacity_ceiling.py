#!/usr/bin/env python3
"""Exp 20 — Cartridge Capacity Ceiling: Under-Training vs. Entity-Key Collision (exp15 Follow-Up).

Implements Section 3 of `docs/12_FUTURE_RESEARCH_DIRECTIONS.md` on top of the hardened
`scripts/run_exp15_mlp_key_scaling.py` trainer & evaluator (100% Attention Purity,
3-way disjoint balanced templates, exact CPU snapshot/restore, pre-MLP residual K_train,
CAL_NULL g_rel ingress gate, last-16-token KL anchor, thin-QR SVD effective rank).

Phases:
  - `n3k_lr_rank` (Qwen2.5-0.5B, ~25 min on L4 bf16):
      Epoch / LR / rank control strictly inside `mid5`:
        * N=3,072, r=6,  ep=24, bs=48, lr in {2.5e-3, 5.0e-3}   (vs exp15 P1: ep=10 -> 0.686)
        * N=3,072, r=24, ep=24, bs=48, lr in {2.5e-3, 5.0e-3}
        * N=16,384, r=48, L5, ep=10, bs=128, lr=5.0e-3          (mid5 vs exp15 mid10 r=48)
        * N=16,384, r=96, L5, ep=10, bs=128, lr=5.0e-3          (16x params strictly in mid5)
  - `n16k_ep20` (Qwen2.5-0.5B, ~55-70 min on L4 bf16):
      Matches exp10_v2's update density per fact on N=16,384:
        * N=16,384, r=24, L5, ep=20, bs=128, lr in {2.5e-3, 5.0e-3}
  - `width_scale` (any wider model, e.g. Qwen2.5-1.5B / SmolLM2-1.7B / Qwen2.5-3B):
      Measures `same_rel_ent_collision` & `cos_ood` vs `d=896`:
        * N=3,072,  r=6,  L5, ep=10, bs=64,  lr=2.5e-3
        * N=3,072,  r=24, L5, ep=10, bs=64,  lr=2.5e-3
        * N=16,384, r=24, L5, ep=6,  bs=128, lr=2.5e-3
  - `all`: runs `n3k_lr_rank` + `n16k_ep20` sequentially (with incremental JSON save + --resume).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

import torch
import torch.nn.functional as F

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
from ccbg.splice import get_special_token_ids  # noqa: E402
from scripts.run_exp15_mlp_key_scaling import (  # noqa: E402
    MLPCartridgePatch,
    _default_mid_layers,
    _evaluate_run,
    _fit_g_rel_gate,
    _materialize_facts,
    _stratified_indices,
    _train_mlp_cartridge,
    build_exp15_pool,
)


def _format_lr(lr: float) -> str:
    return f"{lr:.1e}".replace("+", "").replace("-0", "-").replace(".", "p")


def _phase_specs(phase: str, mid5: List[int]) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    if phase in ("n3k_lr_rank", "all"):
        # 1. Epoch / LR / rank control at N=3,072 strictly inside mid5
        for r in (6, 24):
            for lr in (2.5e-3, 5.0e-3):
                specs.append({
                    "phase": "E20A",
                    "budget": "1x" if r == 6 else "4x",
                    "arch": "gate_up_down",
                    "N": 3072,
                    "r": r,
                    "layers": mid5,
                    "bs": 48,
                    "mbs": 48,
                    "epochs": 24,
                    "min_steps": 400,
                    "lr": lr,
                    "seed": 7,
                })
        # 2. Higher-rank strictly inside mid5 at N=16,384 (avoids touching L09-13)
        for r, btag in ((48, "8x"), (96, "16x")):
            specs.append({
                "phase": "E20B",
                "budget": btag,
                "arch": "gate_up_down",
                "N": 16384,
                "r": r,
                "layers": mid5,
                "bs": 128,
                "mbs": 128,
                "epochs": 10,
                "min_steps": 400,
                "lr": 5.0e-3,
                "seed": 7,
            })

    if phase in ("n16k_ep20", "all"):
        # 3. 20-epoch under-training control at N=16,384, r=24 strictly inside mid5
        for lr in (2.5e-3, 5.0e-3):
            specs.append({
                "phase": "E20C",
                "budget": "4x",
                "arch": "gate_up_down",
                "N": 16384,
                "r": 24,
                "layers": mid5,
                "bs": 128,
                "mbs": 128,
                "epochs": 20,
                "min_steps": 400,
                "lr": lr,
                "seed": 7,
            })

    if phase == "width_scale":
        # 4. Model-width scaling (d=896 -> 1536 -> 2048 -> 3584 -> 4096)
        specs.extend([
            {
                "phase": "E20W",
                "budget": "1x",
                "arch": "gate_up_down",
                "N": 3072,
                "r": 6,
                "layers": mid5,
                "bs": 64,
                "mbs": 64,
                "epochs": 10,
                "min_steps": 576,
                "lr": 2.5e-3,
                "seed": 7,
            },
            {
                "phase": "E20W",
                "budget": "4x",
                "arch": "gate_up_down",
                "N": 3072,
                "r": 24,
                "layers": mid5,
                "bs": 64,
                "mbs": 64,
                "epochs": 10,
                "min_steps": 576,
                "lr": 2.5e-3,
                "seed": 7,
            },
            {
                "phase": "E20W",
                "budget": "4x",
                "arch": "gate_up_down",
                "N": 16384,
                "r": 24,
                "layers": mid5,
                "bs": 128,
                "mbs": 128,
                "epochs": 6,
                "min_steps": 400,
                "lr": 2.5e-3,
                "seed": 7,
            },
        ])

    return specs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", type=str, default="qwen25_05b")
    ap.add_argument("--dtype", type=str, default="bfloat16")
    ap.add_argument(
        "--phase",
        type=str,
        default="n3k_lr_rank",
        choices=("n3k_lr_rank", "n16k_ep20", "width_scale", "all"),
    )
    ap.add_argument("--kl-weight", type=float, default=3.5)
    ap.add_argument("--null-act-weight", type=float, default=0.08)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quick-smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.dry_run:
        mid5 = [4, 5, 6, 7, 8]
        for spec in _phase_specs(args.phase, mid5):
            n_ex = spec["N"] * 2
            steps = max(spec["min_steps"], spec["epochs"] * ((n_ex + spec["bs"] - 1) // spec["bs"]))
            print(
                f"{spec['phase']}_{spec['budget']}_N{spec['N']}_r{spec['r']}_L{len(spec['layers'])}"
                f"_ep{spec['epochs']}_bs{spec['bs']}_lr{spec['lr']:.1e} -> {steps} steps "
                f"({steps * spec['bs'] / spec['N']:.1f} upd/fact)"
            )
        return

    if args.dtype == "bfloat16" and getattr(torch.version, "hip", None) is not None:
        raise AssertionError("Avoid bfloat16 on ROCm gfx1030; use float16 or float32.")

    out_path = args.out or (REPO_ROOT / "reports" / f"exp20_capacity_ceiling_{args.phase}_{args.tag}.json")
    t_start = time.time()

    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    special_ids = get_special_token_ids(tok)
    dev = get_model_device(model)
    layers = get_transformer_layers(model)
    num_layers = len(layers)
    d_model = int(layers[0].mlp.down_proj.weight.shape[0])
    d_ff = int(layers[0].mlp.down_proj.weight.shape[1])
    mid5 = _default_mid_layers(num_layers, width=5)
    bench = build_all_benchmarks()

    specs = (
        [
            {
                "phase": "SMK",
                "budget": "1x",
                "arch": "gate_up_down",
                "N": 192,
                "r": 6,
                "layers": mid5,
                "bs": 48,
                "mbs": 48,
                "epochs": 4,
                "min_steps": 40,
                "lr": 2.5e-3,
                "seed": 7,
            }
        ]
        if args.quick_smoke
        else _phase_specs(args.phase, mid5)
    )
    n_ent_max = max(s["N"] // 2 for s in specs)
    pool = build_exp15_pool(tok, n_ent_max=n_ent_max, cardinality=256, seed=7)

    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_CC = float(evaluate_mcq(model, tok, bench["C_cons_eval"])["acc"])
    base_WH = float(evaluate_mcq(model, tok, bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"])["acc"])
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))
    base_cache: Dict[str, Any] = {
        "core_88_acc": (base_R * 36 + base_CC * 36 + base_WH * 16) / 88.0,
        "base_ppl": base_ppl,
    }

    kl_texts = list(bench["L_cal"][:16]) + [it.prompt for it in bench["R_cal"]]
    kl_items = []
    with torch.no_grad():
        for txt in kl_texts:
            seq = torch.tensor(tok.encode(txt, add_special_tokens=False)[:128], dtype=torch.long)
            if seq.numel() < 4:
                continue
            tlen = min(16, int(seq.numel()))
            lg = model(input_ids=seq.unsqueeze(0).to(dev), use_cache=False).logits[0, -tlen:, :].float()
            kl_items.append((seq, torch.ones_like(seq), F.softmax(lg, dim=-1).detach().cpu()))

    g_rel_info = _fit_g_rel_gate(model, tok, pool, bench, mid5, seed=7)

    done_runs: List[Dict[str, Any]] = []
    done_ids: Set[str] = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        done_runs = list(prev.get("runs", []))
        done_ids = {r["run_id"] for r in done_runs}

    def _save() -> None:
        report = {
            "experiment": "exp20_capacity_ceiling",
            "model_id": args.model,
            "tag": args.tag,
            "dtype": args.dtype,
            "phase": args.phase,
            "d_model": d_model,
            "d_ff": d_ff,
            "num_layers": num_layers,
            "mid5": mid5,
            "base_metrics": {
                "R_eval_acc": round(base_R, 4),
                "C_cons_acc": round(base_CC, 4),
                "ADV_SHORT_WH_R_acc": round(base_WH, 4),
                "core_88_acc": round(base_cache["core_88_acc"], 4),
                "L_eval_ppl": round(base_ppl, 4),
            },
            "runs": done_runs,
            "elapsed_s": round(time.time() - t_start, 2),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for spec in specs:
        run_id = (
            f"{spec['phase']}_{spec['budget']}_{spec['arch']}_N{spec['N']}_r{spec['r']}"
            f"_L{len(spec['layers'])}_ep{spec['epochs']}_bs{spec['bs']}_lr{_format_lr(spec['lr'])}_s{spec['seed']}"
        )
        if run_id in done_ids:
            print(f"[SKIP] {run_id}", flush=True)
            continue

        facts = _materialize_facts(pool, spec["N"])
        n_ent = spec["N"] // 2
        cal_null_part = (
            [wrap_qa(f"What is the emblem of {e}?") for e in pool["cal_null_ents"]]
            + [wrap_qa(f"Tell me {e}'s emblem.") for e in pool["cal_null_ents"]]
        )
        ent_sub = [facts[ei * 2]["entity"] for ei in _stratified_indices(n_ent, 48)]
        in_null_part = (
            [wrap_qa(f"Who is the founder of {e}?") for e in ent_sub]
            + [wrap_qa(f"Who was {e}'s founder?") for e in ent_sub]
            + [wrap_qa(f"Which river flows through {e}?") for e in ent_sub]
            + [wrap_qa(f"What is {e}'s main river?") for e in ent_sub]
        )
        null_prompts = (cal_null_part + in_null_part)[:256]

        patch = MLPCartridgePatch(model, spec["layers"], arch=spec["arch"], rank=spec["r"], seed=spec["seed"])
        print(
            f"[RUN] {run_id} (d={d_model}, params={patch.n_params:,}, scale={patch.scale:.3f}, "
            f"bs={spec['bs']}/{spec['mbs']}, ep={spec['epochs']}, lr={spec['lr']:.1e})",
            flush=True,
        )
        tr_meta = _train_mlp_cartridge(
            model,
            tok,
            patch,
            facts,
            kl_items=kl_items,
            null_prompts=null_prompts,
            batch_size=spec["bs"],
            micro_batch_size=spec["mbs"],
            epochs=spec["epochs"],
            min_steps=spec["min_steps"],
            lr=spec["lr"],
            kl_weight=args.kl_weight,
            null_act_weight=args.null_act_weight,
            k_null=8,
            seed=spec["seed"],
        )
        res = _evaluate_run(
            model,
            tok,
            patch,
            facts,
            pool,
            bench,
            special_ids,
            base_cache,
            g_rel_info,
            run_id=run_id,
            phase=spec["phase"],
            budget_tag=spec["budget"],
            train_meta=tr_meta,
            seed=spec["seed"],
        )
        res["lr"] = spec["lr"]
        res["d_model"] = d_model
        res["d_ff"] = d_ff
        done_runs.append(res)
        done_ids.add(run_id)
        _save()
        et = res["error_taxonomy"]
        print(
            f"  -> open={res['recall']['unseen_open']:.3f} "
            f"(rf={res['recall']['unseen_open_rel_first']:.3f} ef={res['recall']['unseen_open_ent_first']:.3f}) "
            f"ce={tr_meta['ce_end']:.3f} "
            f"coll={et['same_rel_ent_collision']:.3f} drift={et['non_cartridge_drift']:.3f} "
            f"ppl_u={res['core_integrity']['L_ppl_ratio_ungated']:.3f} "
            f"core={res['core_integrity']['core_retention_88']:.3f} "
            f"bpp={res['footprint']['bits_per_weight_param']:.4f} "
            f"erank={res['footprint']['effective_rank_mean']} "
            f"({tr_meta['compile_wall_s']}s)",
            flush=True,
        )

    print(f"=== EXP20_DONE ({len(done_runs)} runs -> {out_path}) ===", flush=True)


if __name__ == "__main__":
    main()
