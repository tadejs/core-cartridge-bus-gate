#!/usr/bin/env python3
"""Exp 22 Follow-Up Suite:
  - `4f_05b_bonus`: `4f_w0.0_kl0.25_rev_s42` seed-stability check + `WIKI_MIXED_BUS` (24) cleanly saved for `4f_van`, `4f_revkl_only`, and `4f_star`
  - `4f_cf`       : `WIKI_CF` (`0.5B` & `1.5B`, `early_mid` & `deep_late`) with `vanilla`, `4f_star (0.15, 0.25)`, and `4f_revkl_only (0.0, 0.25)` (both LT transfer & pop-matched 24fam+24lt!) + `CounterFact` (`1.5B`, `n_facts=100`, all 3 arms)
  - `4f_shard`    : `K=3` `S1_disjoint_schema` & `S2_same_schema` on `0.5B` with `vanilla` (`additive_sum`, `jl64`, `simhash_1L`), `4f_star (0.15, 0.25)`, and `4f_revkl_only (0.0, 0.25)` (`additive_sum`, `rel_write_delta_a`, `rel_write_first_layer`, `g_rel_disjoint`)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.env import get_transformer_layers
from scripts.run_exp17_wikidata_compression import resolve_depth_bands
from scripts.run_exp22_4frame_suite import (
    FOUR_FRAMES,
    run_sharding_4f,
    run_wiki_cf_4f,
)
from scripts.run_exp22_ood_silence import (
    DEFAULT_OUT_DIR,
    _fit_g_rel_variant,
    _free_gpu,
    _load_and_audit_data,
    _strip_raw,
    eval_mixed_bus,
    load_model_fp32,
    run_counterfact_slice,
    run_single_wikidata_config,
    write_strict_json,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("4f_05b_bonus", "4f_cf", "4f_shard"), required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--w-star", type=float, default=0.15)
    ap.add_argument("--kl-star", type=float, default=0.25)
    args = ap.parse_args()

    snapshot, lt_pool, fam_pool, bench = _load_and_audit_data()
    ood_sil_lt = lt_pool["ood_silence_entities"]
    ood_sil_fam = fam_pool["ood_silence_entities"]

    if args.stage == "4f_05b_bonus":
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        out_path = args.out_dir / "exp22_4frame_qwen05b_bonus.json"
        model, tok = load_model_fp32(model_id)
        bc: Dict[str, Any] = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(
            model, tok, snapshot, bench, db_em,
            variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"],
        )
        runs: List[Dict[str, Any]] = []
        r_rk42 = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=42, ood_silence_weight=0.0, ood_kl_weight=0.25,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=48,
            tag="4f_w0.0_kl0.25_rev_s42",
        )
        runs.append(r_rk42)
        write_strict_json(out_path, {"stage": "4f_05b_bonus", "model_id": model_id, "runs": runs})

        # Clean WIKI_MIXED_BUS (24 items) on all 3 arms (seed=7)
        rv = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0, ood_kl_weight=0.0,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=48,
            tag="4f_van_em_r4_s7_mb", keep_raw_arrays=True,
        )
        rk = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0, ood_kl_weight=0.25,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=48,
            tag="4f_revkl_only_em_r4_s7_mb", keep_raw_arrays=True,
        )
        rs = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=args.w_star, ood_kl_weight=args.kl_star,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=48,
            tag="4f_star_em_r4_s7_mb", keep_raw_arrays=True,
        )
        mb = {
            "4f_vanilla_index_free": eval_mixed_bus(model, tok, snapshot, g_prose_em, rv["_raw"]["cart_if"], rv["_raw"]["eg_if"], mode_name="4f_vanilla_index_free"),
            "4f_revkl_only_index_free": eval_mixed_bus(model, tok, snapshot, g_prose_em, rk["_raw"]["cart_if"], rk["_raw"]["eg_if"], mode_name="4f_revkl_only_index_free"),
            "4f_star_index_free": eval_mixed_bus(model, tok, snapshot, g_prose_em, rs["_raw"]["cart_if"], rs["_raw"]["eg_if"], mode_name="4f_star_index_free"),
        }
        runs.extend([_strip_raw(rv), _strip_raw(rk), _strip_raw(rs)])
        write_strict_json(out_path, {"stage": "4f_05b_bonus", "model_id": model_id, "runs": runs, "wiki_mixed_bus": mb})
        del model, tok
        _free_gpu()
        return

    if args.stage == "4f_cf":
        out_path = args.out_dir / "exp22_4frame_prior_interference.json"
        pop_matched_pool = list(ood_sil_fam[:24]) + list(ood_sil_lt[:24])
        wiki_cf_runs: List[Dict[str, Any]] = []
        cf_runs: List[Dict[str, Any]] = []

        def _ckpt_cf() -> None:
            write_strict_json(out_path, {
                "stage": "4f_cf",
                "configs": {
                    "vanilla": {"w": 0.0, "kl": 0.0},
                    "revkl_only": {"w": 0.0, "kl": 0.25},
                    "star_cal_locked": {"w": args.w_star, "kl": args.kl_star},
                },
                "wiki_cf_runs": wiki_cf_runs,
                "counterfact_runs": cf_runs,
            })

        for mid, mb in (("Qwen/Qwen2.5-0.5B-Instruct", 48), ("Qwen/Qwen2.5-1.5B-Instruct", 16)):
            model, tok = load_model_fp32(mid)
            for band in ("early_mid", "deep_late"):
                wiki_cf_runs.append(run_wiki_cf_4f(model, tok, mid, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.0, pool_label="vanilla", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_4f(model, tok, mid, snapshot, bench, pop_matched_pool, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.25, pool_label="revkl_only_pop_matched", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_4f(model, tok, mid, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.25, pool_label="revkl_only_lt_transfer", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_4f(model, tok, mid, snapshot, bench, pop_matched_pool, band_name=band, ood_silence_weight=args.w_star, ood_kl_weight=args.kl_star, pool_label="star_pop_matched", micro_batch_size=mb))
                _ckpt_cf()
            if mid == "Qwen/Qwen2.5-1.5B-Instruct":
                cf_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=0.0, ood_kl_weight=0.0))
                _ckpt_cf()
                cf_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=0.0, ood_kl_weight=0.25))
                _ckpt_cf()
                cf_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=args.w_star, ood_kl_weight=args.kl_star))
                _ckpt_cf()
            del model, tok
            _free_gpu()
        return

    if args.stage == "4f_shard":
        out_path = args.out_dir / "exp22_4frame_sharding.json"
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        model, tok = load_model_fp32(model_id)
        sh_runs: List[Dict[str, Any]] = []
        for topo in ("S1_disjoint_schema", "S2_same_schema"):
            sh_runs.append(run_sharding_4f(
                model, tok, model_id, snapshot, bench, ood_sil_lt,
                topology=topo, ood_silence_weight=0.0, ood_kl_weight=0.25,
                rank=2, seed=7, min_steps=450, micro_batch_size=48,
            ))
            write_strict_json(out_path, {
                "stage": "4f_shard",
                "model_id": model_id,
                "sharding_runs": sh_runs,
            })
            sh_runs.append(run_sharding_4f(
                model, tok, model_id, snapshot, bench, ood_sil_lt,
                topology=topo, ood_silence_weight=args.w_star, ood_kl_weight=args.kl_star,
                rank=2, seed=7, min_steps=450, micro_batch_size=48,
            ))
            write_strict_json(out_path, {
                "stage": "4f_shard",
                "model_id": model_id,
                "sharding_runs": sh_runs,
            })
        del model, tok
        _free_gpu()
        return


if __name__ == "__main__":
    main()
