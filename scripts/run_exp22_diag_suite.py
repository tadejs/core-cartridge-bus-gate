#!/usr/bin/env python3
"""Exp 22 Pivoted Diagnostic & Full Suite Runner (live-checkpointed, float32 ROCm safe).

Preserves the exact `reports/exp22_phase1_qwen05b.json` checkpoints (`w=0.0, 0.05, 0.1, 0.25`),
runs the parent-approved high-signal diagnostic probes on `Qwen2.5-0.5B-Instruct`, locks
`(w*, kl*)` strictly on `CAL` (`cal_em >= cal_em(Vanilla) - 0.025`, zero EVAL/ALIAS/OOD peeking),
and supports running Phases 2, 3, 4, and 5 cleanly with per-run checkpointing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.env import get_transformer_layers
from scripts.run_exp17_wikidata_compression import (
    DEFAULT_GREL_EXTRA_FRAMES,
    DEFAULT_TRAIN_FRAMES,
    resolve_depth_bands,
)
from scripts.run_exp22_ood_silence import (
    DEFAULT_OUT_DIR,
    _aggregate_seeds,
    _fit_g_rel_variant,
    _free_gpu,
    _load_and_audit_data,
    _select_cal_locked_config,
    _strip_raw,
    entity_cluster_bootstrap_auroc_diff,
    eval_mixed_bus,
    load_model_fp32,
    mcnemar_exact_pvalue,
    run_counterfact_slice,
    run_sharding_topology,
    run_single_wikidata_config,
    run_wiki_cf_pair,
    write_strict_json,
)


def _load_locked(out_dir: Path, w_arg: Optional[float], kl_arg: Optional[float]) -> Tuple[float, float]:
    if w_arg is not None and kl_arg is not None:
        return float(w_arg), float(kl_arg)
    for fname in ("exp22_phase1_diag_qwen05b.json", "exp22_phase1_qwen05b.json"):
        p = out_dir / fname
        if p.exists():
            d = json.loads(p.read_text())
            sel = d.get("cal_locked_selection") or {}
            if "weight_star" in sel and "kl_weight_star" in sel:
                return float(sel["weight_star"]), float(sel["kl_weight_star"])
    return 0.05, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--stage",
        choices=("phase1_diag", "phase2_15b", "phase3_cf", "phase4_shard", "phase5_llama"),
        required=True,
    )
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--weight-star", type=float, default=None)
    ap.add_argument("--kl-weight-star", type=float, default=None)
    ap.add_argument("--sharding-15b", action="store_true")
    args = ap.parse_args()

    snapshot, lt_pool, fam_pool, bench = _load_and_audit_data()
    ood_sil_lt = lt_pool["ood_silence_entities"]
    ood_sil_fam = fam_pool["ood_silence_entities"]

    if args.stage == "phase1_diag":
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        out_path = args.out_dir / "exp22_phase1_diag_qwen05b.json"

        # Reuse exact completed seed=7 checkpoints from exp22_phase1_qwen05b.json
        base_runs: List[Dict[str, Any]] = []
        p1_ckpt = args.out_dir / "exp22_phase1_qwen05b.json"
        if p1_ckpt.exists():
            d_prev = json.loads(p1_ckpt.read_text())
            for r in d_prev.get("runs", []):
                base_runs.append(r)
        have_tags = {r["tag"] for r in base_runs}
        print(f"[resume] Loaded {len(base_runs)} prior Phase 1 runs: {sorted(have_tags)}")

        model, tok = load_model_fp32(model_id)
        bc: Dict[str, Any] = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(
            model, tok, snapshot, bench, db_em,
            variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"],
        )

        runs: List[Dict[str, Any]] = list(base_runs)

        def _ckpt(extra: Optional[Dict[str, Any]] = None) -> None:
            payload: Dict[str, Any] = {
                "stage": "phase1_diag",
                "model_id": model_id,
                "runs": runs,
            }
            if extra:
                payload.update(extra)
            write_strict_json(out_path, payload)

        # High-signal diagnostic probes (r=4, s=7)
        probe_specs = [
            # 1. Low-weight frontier (closes gap between w=0.0 and w=0.05)
            dict(tag="sil_w0.01_kl0_s7", rank=4, ood_silence_weight=0.01, ood_kl_weight=0.0, ood_token_mode="weighted_all"),
            dict(tag="sil_w0.02_kl0_s7", rank=4, ood_silence_weight=0.02, ood_kl_weight=0.0, ood_token_mode="weighted_all"),
            # 2. Output-KL-only control (reverse KL, ZERO MLP-norm silence!)
            dict(tag="sil_w0.0_kl0.05_rev_s7", rank=4, ood_silence_weight=0.0, ood_kl_weight=0.05, ood_kl_direction="reverse"),
            dict(tag="sil_w0.0_kl0.25_rev_s7", rank=4, ood_silence_weight=0.0, ood_kl_weight=0.25, ood_kl_direction="reverse"),
            # 3. Token-mode probe at w=0.05 (does NOT penalize shared relation prefix!)
            dict(tag="sil_w0.05_tm_ent_and_last_s7", rank=4, ood_silence_weight=0.05, ood_kl_weight=0.0, ood_token_mode="ent_and_last"),
            # 4. Arm C3b multi-frame probe at w=0.05 (4 diverse TRAIN+GREL_EXTRA frames!)
            dict(
                tag="arm_c3b_multiframe_w0.05_s7", rank=4, ood_silence_weight=0.05, ood_kl_weight=0.0,
                train_frames=tuple(DEFAULT_TRAIN_FRAMES) + tuple(DEFAULT_GREL_EXTRA_FRAMES),
            ),
            # 5. Legacy Exp 17 null_act_weight=0.08 bridge row
            dict(tag="exp17_bridge_null008_s7", rank=4, ood_silence_weight=0.0, ood_kl_weight=0.0, null_act_weight=0.08),
            # 6. Matched r=16 bottleneck capacity probes (4x wider: 2r=32 vs 8 linear read dirs!)
            dict(tag="van_em_r16_s7", rank=16, ood_silence_weight=0.0, ood_kl_weight=0.0),
            dict(tag="sil_w0.1_em_r16_s7", rank=16, ood_silence_weight=0.1, ood_kl_weight=0.0),
        ]

        for sp in probe_specs:
            if sp["tag"] in have_tags:
                continue
            kw = dict(sp)
            tag = kw.pop("tag")
            rk = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", seed=7, g_rel_prose=g_prose_em,
                micro_batch_size=48, tag=tag, **kw,
            )
            runs.append(rk)
            have_tags.add(tag)
            _ckpt()

        # MUST_FIX-6: strict CAL-only selection over all r=4, s=7 non-vanilla, non-bridge, standard-frame runs
        van_r4_s7 = next((r for r in runs if r["tag"] == "van_em_r4_s7"), None)
        if van_r4_s7 is None:
            van_r4_s7 = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0,
                g_rel_prose=g_prose_em, micro_batch_size=48, tag="van_em_r4_s7",
            )
            runs.append(van_r4_s7)
            _ckpt()

        cal_cands = [
            r for r in runs
            if r["rank"] == 4
            and r["seed"] == 7
            and r["band"] == "early_mid"
            and r["tag"] != "van_em_r4_s7"
            and r["tag"] != "exp17_bridge_null008_s7"
            and r["train_cfg"]["train_frames_count"] == 2
            and r["train_cfg"]["ood_token_mode"] == "weighted_all"
            and r["train_cfg"]["ood_kl_direction"] == "reverse"
        ]
        # Deterministic CAL-only lock (zero EVAL/ALIAS/OOD peeking)
        w_star, kl_star, lock_info = _select_cal_locked_config(cal_cands, van_r4_s7["cal_selection"]["cal_em"])
        print(f"[CAL-LOCKED] weight*={w_star} kl_weight*={kl_star} ({lock_info['selected_tag']}, cal_em={lock_info['selected_cal_em']:.4f}, cal_p2a={lock_info['selected_cal_p2a_auroc_null']:.4f})")
        # Also record if zero candidates passed the -0.025 CAL-EM guardrail!
        n_eligible = sum(1 for r in cal_cands if r["cal_selection"]["cal_em"] >= van_r4_s7["cal_selection"]["cal_em"] - 0.025)
        lock_info["n_candidates_considered"] = len(cal_cands)
        lock_info["n_candidates_meeting_cal_em_guardrail"] = n_eligible
        _ckpt({"cal_locked_selection": lock_info})

        # 2-seed confirmation (s=42) on Vanilla & CAL-locked (w*, kl*) + late_mid control
        r_van_42 = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=42, ood_silence_weight=0.0,
            g_rel_prose=g_prose_em, micro_batch_size=48, tag="van_em_r4_s42",
        )
        r_star_42 = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=42, ood_silence_weight=w_star, ood_kl_weight=kl_star,
            g_rel_prose=g_prose_em, micro_batch_size=48, tag="sil_star_em_r4_s42",
        )
        runs.extend([r_van_42, r_star_42])
        _ckpt({"cal_locked_selection": lock_info})

        # late_mid depth-band control (Vanilla vs CAL-locked)
        db_lm = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["late_mid"]
        g_prose_lm = _fit_g_rel_variant(
            model, tok, snapshot, bench, db_lm,
            variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"],
        )
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="late_mid", rank=4, seed=7, ood_silence_weight=0.0,
            g_rel_prose=g_prose_lm, micro_batch_size=48, tag="van_lm_r4_s7",
        ))
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="late_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star,
            g_rel_prose=g_prose_lm, micro_batch_size=48, tag="sil_star_lm_r4_s7",
        ))

        star_s7 = next(r for r in cal_cands if r["tag"] == lock_info["selected_tag"])
        _ckpt({
            "cal_locked_selection": lock_info,
            "multiseed_vanilla_2seed": _aggregate_seeds([van_r4_s7, r_van_42]),
            "multiseed_ood_silence_star_2seed": _aggregate_seeds([star_s7, r_star_42]),
        })
        del model, tok
        _free_gpu()
        return

    if args.stage == "phase2_15b":
        w_star, kl_star = _load_locked(args.out_dir, args.weight_star, args.kl_weight_star)
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        out_path = args.out_dir / "exp22_phase2_qwen15b.json"
        model, tok = load_model_fp32(model_id)
        bc = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(
            model, tok, snapshot, bench, db_em,
            variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"],
        )
        g_leg_em = _fit_g_rel_variant(
            model, tok, snapshot, bench, db_em,
            variant="legacy", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"],
        )
        runs: List[Dict[str, Any]] = []

        def _ckpt2(extra: Optional[Dict[str, Any]] = None) -> None:
            pl: Dict[str, Any] = {
                "stage": "phase2_15b",
                "model_id": model_id,
                "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
                "runs": runs,
            }
            if extra:
                pl.update(extra)
            write_strict_json(out_path, pl)

        rv = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0,
            g_rel_prose=g_prose_em, g_rel_legacy=g_leg_em, eval_g_rel_both=True,
            micro_batch_size=16, tag="15b_van_em_r4_s7", keep_raw_arrays=True,
        )
        runs.append(_strip_raw(rv))
        _ckpt2()

        rs = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star,
            g_rel_prose=g_prose_em, micro_batch_size=16, tag="15b_sil_star_em_r4_s7", keep_raw_arrays=True,
        )
        runs.append(_strip_raw(rs))
        _ckpt2()

        # Also test output-KL-only (w=0.0, kl=0.25) and w=0.05 (if different from locked) as post-hoc sensitivity
        for tag_e, w_e, kl_e in (
            ("15b_posthoc_w0.05_s7", 0.05, 0.0),
            ("15b_posthoc_kl0.25_rev_s7", 0.0, 0.25),
        ):
            if abs(w_e - w_star) < 1e-6 and abs(kl_e - kl_star) < 1e-6:
                continue
            runs.append(run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=7, ood_silence_weight=w_e, ood_kl_weight=kl_e,
                g_rel_prose=g_prose_em, micro_batch_size=16, tag=tag_e, post_hoc_sensitivity=True,
            ))
            _ckpt2()

        mb_van = eval_mixed_bus(model, tok, snapshot, g_prose_em, rv["_raw"]["cart_if"], rv["_raw"]["eg_if"], mode_name="vanilla_index_free")
        mb_sil = eval_mixed_bus(model, tok, snapshot, g_prose_em, rs["_raw"]["cart_if"], rs["_raw"]["eg_if"], mode_name="ood_silence_index_free")
        stats_s7 = {
            "mcnemar_eval_em_star_vs_van": mcnemar_exact_pvalue(rv["_raw"]["eval_hits"], rs["_raw"]["eval_hits"]),
            "mcnemar_alias_em_star_vs_van": mcnemar_exact_pvalue(rv["_raw"]["alias_hits"], rs["_raw"]["alias_hits"]),
            "boot_c1_ood_star_vs_van_0kb": entity_cluster_bootstrap_auroc_diff(
                rs["_raw"]["c1_in"], rv["_raw"]["c1_in"], rs["_raw"]["eval_ents"],
                rs["_raw"]["c1_ood"], rv["_raw"]["c1_ood"], rs["_raw"]["ood_ents"],
            ),
            "boot_c1_ood_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                rs["_raw"]["c1_in"], rv["_raw"]["jl64_in"], rs["_raw"]["eval_ents"],
                rs["_raw"]["c1_ood"], rv["_raw"]["jl64_ood"], rs["_raw"]["ood_ents"],
            ),
        }
        _ckpt2({
            "stats_seed7": stats_s7,
            "wiki_mixed_bus": {"vanilla_index_free": mb_van, "ood_silence_index_free": mb_sil},
        })
        del model, tok
        _free_gpu()
        return

    if args.stage == "phase3_cf":
        w_star, kl_star = _load_locked(args.out_dir, args.weight_star, args.kl_weight_star)
        # Use at least mild positive silence for WIKI_CF if locked was w=0.0 so we still test prior interference
        w_cf = w_star if (w_star > 0 or kl_star > 0) else 0.05
        kl_cf = kl_star if (w_star > 0 or kl_star > 0) else 0.0
        out_path = args.out_dir / "exp22_phase3_prior_interference.json"
        pop_matched_pool = list(ood_sil_fam[:24]) + list(ood_sil_lt[:24])
        wiki_cf_runs: List[Dict[str, Any]] = []
        cf_bench_runs: List[Dict[str, Any]] = []

        def _ckpt3() -> None:
            write_strict_json(out_path, {
                "stage": "phase3_cf",
                "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
                "cf_probe_config": {"weight": w_cf, "kl_weight": kl_cf},
                "wiki_cf_runs": wiki_cf_runs,
                "counterfact_runs": cf_bench_runs,
            })

        for mid, mb in (("Qwen/Qwen2.5-0.5B-Instruct", 48), ("Qwen/Qwen2.5-1.5B-Instruct", 16)):
            model, tok = load_model_fp32(mid)
            for band in ("early_mid", "deep_late"):
                wiki_cf_runs.append(run_wiki_cf_pair(model, tok, mid, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.0, pool_label="vanilla", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_pair(model, tok, mid, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=w_cf, ood_kl_weight=kl_cf, pool_label="long_tail_transfer", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_pair(model, tok, mid, snapshot, bench, pop_matched_pool, band_name=band, ood_silence_weight=w_cf, ood_kl_weight=kl_cf, pool_label="pop_matched_24fam_24lt", micro_batch_size=mb))
                _ckpt3()
            if mid == "Qwen/Qwen2.5-1.5B-Instruct":
                cf_bench_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=0.0, ood_kl_weight=0.0))
                _ckpt3()
                cf_bench_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=w_cf, ood_kl_weight=kl_cf))
                _ckpt3()
            del model, tok
            _free_gpu()
        return

    if args.stage == "phase4_shard":
        w_star, kl_star = _load_locked(args.out_dir, args.weight_star, args.kl_weight_star)
        w_sh = w_star if (w_star > 0 or kl_star > 0) else 0.05
        kl_sh = kl_star if (w_star > 0 or kl_star > 0) else 0.0
        out_path = args.out_dir / "exp22_phase4_sharding.json"
        sharding_runs: List[Dict[str, Any]] = []
        models_sh = [("Qwen/Qwen2.5-0.5B-Instruct", 48)]
        if args.sharding_15b:
            models_sh.append(("Qwen/Qwen2.5-1.5B-Instruct", 16))
        for mid, mb in models_sh:
            model, tok = load_model_fp32(mid)
            for topo in ("S1_disjoint_schema", "S2_same_schema"):
                sharding_runs.append(run_sharding_topology(
                    model, tok, mid, snapshot, bench, ood_sil_lt,
                    topology=topo, ood_silence_weight=w_sh, ood_kl_weight=kl_sh,
                    rank=2, seed=7, min_steps=450, micro_batch_size=mb,
                ))
                write_strict_json(out_path, {
                    "stage": "phase4_shard",
                    "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
                    "sharding_probe_config": {"weight": w_sh, "kl_weight": kl_sh},
                    "sharding_runs": sharding_runs,
                })
            del model, tok
            _free_gpu()
        return

    if args.stage == "phase5_llama":
        w_star, kl_star = _load_locked(args.out_dir, args.weight_star, args.kl_weight_star)
        w_ll = w_star if (w_star > 0 or kl_star > 0) else 0.05
        kl_ll = kl_star if (w_star > 0 or kl_star > 0) else 0.0
        model_id = "unsloth/Llama-3.2-1B-Instruct"
        out_path = args.out_dir / "exp22_phase5_llama1b.json"
        model, tok = load_model_fp32(model_id)
        bc = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(
            model, tok, snapshot, bench, db_em,
            variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"],
        )
        runs = [
            run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0, g_rel_prose=g_prose_em, micro_batch_size=16, tag="llama1b_van_em_r4_s7"),
            run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="early_mid", rank=4, seed=7, ood_silence_weight=w_ll, ood_kl_weight=kl_ll, g_rel_prose=g_prose_em, micro_batch_size=16, tag="llama1b_sil_em_r4_s7"),
        ]
        pop_matched_pool = list(ood_sil_fam[:24]) + list(ood_sil_lt[:24])
        cf_runs = []
        for band in ("early_mid", "deep_late"):
            cf_runs.append(run_wiki_cf_pair(model, tok, model_id, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.0, pool_label="vanilla", micro_batch_size=16))
            cf_runs.append(run_wiki_cf_pair(model, tok, model_id, snapshot, bench, pop_matched_pool, band_name=band, ood_silence_weight=w_ll, ood_kl_weight=kl_ll, pool_label="pop_matched_24fam_24lt", micro_batch_size=16))
        write_strict_json(out_path, {
            "stage": "phase5_llama",
            "model_id": model_id,
            "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
            "llama_probe_config": {"weight": w_ll, "kl_weight": kl_ll},
            "runs": runs,
            "wiki_cf_runs": cf_runs,
        })
        del model, tok
        _free_gpu()


if __name__ == "__main__":
    main()
