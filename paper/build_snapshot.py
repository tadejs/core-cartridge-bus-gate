#!/usr/bin/env python3
"""Build a single audited metrics snapshot for the CCBG scientific paper.

Reads raw verified JSON reports from this repo's reports/ directory
(including exp10-exp17 and exp20 runs) and writes paper/data/paper_metrics_snapshot.json
without mutating any source files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = WORKTREE_ROOT / "reports"
ARCHIVE_DIR = REPORTS_DIR / "archive"
SITE_METRICS = WORKTREE_ROOT / "site" / "data" / "metrics.json"
OUT_PATH = Path(__file__).resolve().parent / "data" / "paper_metrics_snapshot.json"


def _find_report(fname: str) -> Path | None:
    p = REPORTS_DIR / fname
    if p.exists():
        return p
    pa = ARCHIVE_DIR / fname
    if pa.exists():
        return pa
    return None


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_exp01() -> dict[str, Any]:
    out = {}
    for tag in ["qwen25_05b", "smollm2_1p7b"]:
        p = _find_report(f"exp01_atlas_{tag}.json")
        if p is None:
            continue
        d = load_json(p)
        cs = d.get("causal_scan", {})
        out[tag] = {
            "model_id": d.get("model_id"),
            "dims": d.get("dims"),
            "entropy_h0": d.get("entropy_h0"),
            "probes": d.get("probes"),
            "base": cs.get("base"),
            "f1_damping": cs.get("f1_damping"),
        }
    sm = load_json(SITE_METRICS)
    out["site_cross_model_f1_damping"] = {
        tag: sm["exp01_causal_scan"][tag].get("f1_damping")
        for tag in ["qwen25_05b", "smollm2_1p7b"]
    }
    return out


def build_exp02() -> dict[str, Any]:
    out = {}
    for tag in ["qwen25_05b", "smollm2_1p7b"]:
        p = _find_report(f"exp02_formalisms_{tag}.json")
        if p is None:
            continue
        d = load_json(p)
        rows = d.get("rows", [])
        slim_rows = {}
        for r in rows:
            name = r.get("name") or r.get("label") or r.get("op")
            if name in {
                "L_only_kr0.70",
                "l2_b1.2_kr0.85",
                "diff_erase_k32",
                "keep_proj_k16",
                "mag_kr0.70",
                "ridge_N48",
            } or any(
                k in str(name)
                for k in ["L_only", "diff_erase", "keep_proj", "ridge", "b1.2", "mag"]
            ):
                slim_rows[str(name)] = r
        out[tag] = {
            "model_id": d.get("model_id"),
            "db_layers": d.get("db_layers"),
            "base": d.get("base"),
            "best_core": d.get("best_core"),
            "best_h0": d.get("best_h0"),
            "f5_system1_sparsity": d.get("f5_system1_sparsity"),
            "selected_rows": slim_rows,
        }
    return out


def build_exp05() -> dict[str, Any]:
    out = {}
    for fname in [
        "exp05_ontology_das_qwen25_05b_L18.json",
        "exp05_ontology_das_smollm2_1p7b.json",
    ]:
        p = _find_report(fname)
        if p is None:
            continue
        d = load_json(p)
        out[d["tag"]] = {
            "model_id": d.get("model_id"),
            "taxonomy": d.get("taxonomy"),
            "das": d.get("das"),
        }
    return out


def build_exp06_v2() -> dict[str, Any]:
    out = {}
    for p in sorted(REPORTS_DIR.glob("exp06_v2_circuit_library_*.json")):
        d = load_json(p)
        a2 = d.get("test_A2", {})
        a3 = d.get("test_A3", {})
        v_map = d.get("test_A1_variants", {})
        primary = d.get("primary_library", {})
        a1_primary = None
        if isinstance(v_map, dict):
            a1_primary = v_map.get(primary) or v_map.get("pullback") or next(iter(v_map.values()), None)
        out[d["tag"]] = {
            "model_id": d.get("model_id"),
            "dims": d.get("dims"),
            "edit_layers": d.get("edit_layers"),
            "knockout_frac": d.get("knockout_frac"),
            "primary_library": primary,
            "atlas_cal_stats": d.get("atlas_cal_stats"),
            "test_A1_primary": a1_primary,
            "test_A1_variants": v_map,
            "test_A2": {
                "mean_target_causal_kl": a2.get("mean_target_causal_kl"),
                "mean_random_causal_kl": a2.get("mean_random_causal_kl"),
                "causal_vs_random_auroc": a2.get("causal_vs_random_auroc"),
                "random_matched_filter_3seed": a2.get("random_matched_filter_3seed"),
                "spec_9qa": a2.get("spec_9qa"),
            },
            "test_A3": {
                "healthy_null": a3.get("healthy_null"),
                "spatial_module_acc": a3.get("spatial_module_acc"),
                "spatial_mean_iou_gain": a3.get("spatial_mean_iou_gain"),
                "spatial_mean_iou_res_drift": a3.get("spatial_mean_iou_res_drift"),
                "spatial_mean_iou_raw": a3.get("spatial_mean_iou_raw"),
                "functional_macro5_top1": a3.get("functional_macro5_top1"),
                "functional_fine10_top1": a3.get("functional_fine10_top1"),
                "n_spatial_lesions": len(a3.get("spatial_lesions", [])),
            },
        }
    return out


def build_exp07_v2() -> dict[str, Any]:
    out = {}
    for p in sorted(REPORTS_DIR.glob("exp07_v2_*.json")):
        d = load_json(p)
        out[d["tag"]] = {
            "model_id": d.get("model_id"),
            "version": d.get("version"),
            "dtype": d.get("dtype"),
            "dims": d.get("dims"),
            "config": d.get("config"),
            "audit": d.get("audit"),
            "base": d.get("base"),
            "core": d.get("core"),
            "transplant_B": {
                k: v
                for k, v in d.get("transplant_B", {}).items()
                if not isinstance(v, list)
            },
            "six_pool_full_gate": d.get("six_pool_full_gate"),
            "m_base_vs_m_core": d.get("m_base_vs_m_core"),
            "ablation_table": d.get("ablation_table"),
            "partial_db_toggle": d.get("partial_db_toggle"),
            "axis1_train_auroc": d.get("axis1_train_auroc"),
            "transcripts_sample": d.get("transcripts", [])[:6]
            if isinstance(d.get("transcripts"), list)
            else d.get("transcripts"),
        }
    return out


def build_exp08() -> dict[str, Any]:
    out = {}
    for p in sorted(REPORTS_DIR.glob("exp08_micro_jev_*.json")):
        d = load_json(p)
        best_db_gate = {"auroc": -1.0, "keep_ratio": None, "mlp_deleted_pct": None, "ppl_ratio": None}
        curve_pts = []
        curves = d.get("curves", {})
        # Extract all_layers curve points cleanly (list of flat dicts in exp08)
        all_layer_curve = curves.get("all_layers", curves) if isinstance(curves, dict) else curves
        if isinstance(all_layer_curve, list):
            for pt in all_layer_curve:
                if not isinstance(pt, dict):
                    continue
                if "task" in pt:
                    if pt.get("scope") != "all_layers":
                        continue
                    if pt.get("task") == "jev_db_gate":
                        auc = pt.get("auroc")
                        row = {
                            "law": pt.get("law"),
                            "keep_ratio": pt.get("keep_ratio"),
                            "mlp_deleted_pct": pt.get("mlp_deleted_pct"),
                            "ppl_ratio": pt.get("ppl_ratio"),
                            "jev_db_gate_auroc": auc,
                            "cal_acc": pt.get("cal_acc"),
                        }
                        curve_pts.append(row)
                        if auc is not None and auc > best_db_gate["auroc"]:
                            best_db_gate = {
                                "auroc": auc,
                                "law": pt.get("law"),
                                "keep_ratio": pt.get("keep_ratio"),
                                "mlp_deleted_pct": pt.get("mlp_deleted_pct"),
                                "ppl_ratio": pt.get("ppl_ratio"),
                            }
                else:
                    kr = pt.get("keep_ratio")
                    tasks = pt.get("tasks", {})
                    dbg = tasks.get("jev_db_gate", {})
                    auc = dbg.get("auroc")
                    ppl = pt.get("ppl_ratio")
                    curve_pts.append({
                        "keep_ratio": kr,
                        "mlp_deleted_pct": pt.get("mlp_deleted_pct"),
                        "ppl_ratio": ppl,
                        "jev_db_gate_auroc": auc,
                        "jev_router_auroc": tasks.get("jev_router", {}).get("auroc"),
                        "jev_shell_auroc": tasks.get("jev_shell", {}).get("auroc"),
                        "jev_bug_auroc": tasks.get("jev_bug", {}).get("auroc"),
                    })
                    if auc is not None and auc > best_db_gate["auroc"]:
                        best_db_gate = {
                            "auroc": auc,
                            "keep_ratio": kr,
                            "mlp_deleted_pct": pt.get("mlp_deleted_pct"),
                            "ppl_ratio": ppl,
                        }
        elif isinstance(all_layer_curve, dict):
            for key, pt in all_layer_curve.items():
                if not isinstance(pt, dict):
                    continue
                tasks = pt.get("tasks", {})
                dbg = tasks.get("jev_db_gate", {})
                auc = dbg.get("auroc")
                curve_pts.append({
                    "key": key,
                    "keep_ratio": pt.get("keep_ratio"),
                    "mlp_deleted_pct": pt.get("mlp_deleted_pct"),
                    "ppl_ratio": pt.get("ppl_ratio"),
                    "jev_db_gate_auroc": auc,
                    "jev_router_auroc": tasks.get("jev_router", {}).get("auroc"),
                    "jev_shell_auroc": tasks.get("jev_shell", {}).get("auroc"),
                    "jev_bug_auroc": tasks.get("jev_bug", {}).get("auroc"),
                })
                if auc is not None and auc > best_db_gate["auroc"]:
                    best_db_gate = {
                        "key": key,
                        "auroc": auc,
                        "keep_ratio": pt.get("keep_ratio"),
                        "mlp_deleted_pct": pt.get("mlp_deleted_pct"),
                        "ppl_ratio": pt.get("ppl_ratio"),
                    }
        bare_all = d.get("bare_0pct", {}).get("all_layers") or d.get("bare_0pct", {})
        # Handle Llama-3.1-8B scope if bare_0pct uses another scope key
        bare_scope_name = "all_layers" if "all_layers" in d.get("bare_0pct", {}) else next(iter(d.get("bare_0pct", {}).keys()), None)
        if bare_scope_name and bare_scope_name != "all_layers":
            bare_all = d["bare_0pct"][bare_scope_name]
        out[d["tag"]] = {
            "model_id": d.get("model_id"),
            "dtype": d.get("dtype"),
            "dims": d.get("dims"),
            "base_ppl_L_eval6": d.get("base_ppl_L_eval6"),
            "parity": d.get("parity"),
            "full_100pct_jev_db_gate_auroc": d.get("full_100pct", {}).get("jev_db_gate", {}).get("auroc"),
            "full_100pct_jev_router_auroc": d.get("full_100pct", {}).get("jev_router", {}).get("auroc"),
            "full_100pct_jev_bug_auroc": d.get("full_100pct", {}).get("jev_bug", {}).get("auroc"),
            "best_pruned_jev_db_gate": best_db_gate,
            "bare_0pct_scope": bare_scope_name,
            "bare_0pct_ppl_ratio": bare_all.get("ppl_ratio") if isinstance(bare_all, dict) else None,
            "bare_0pct_jev_db_gate_auroc": (bare_all.get("tasks", {}).get("jev_db_gate", {}).get("auroc") if isinstance(bare_all, dict) else None),
            "bare_0pct_jev_router_auroc": (bare_all.get("tasks", {}).get("jev_router", {}).get("auroc") if isinstance(bare_all, dict) else None),
            "bare_0pct_jev_bug_auroc": (bare_all.get("tasks", {}).get("jev_bug", {}).get("auroc") if isinstance(bare_all, dict) else None),
            "curves_all_layers": curve_pts,
            "raw_curves_scopes": list(curves.keys()) if isinstance(curves, dict) else [],
        }
    return out


def build_exp09() -> dict[str, Any]:
    return load_json(REPORTS_DIR / "exp09_qwen4_3b_reasoning_core.json")


def build_exp10() -> dict[str, Any]:
    out = {}
    for key, fname in [
        ("v2_qwen25_05b", "exp10_v2_cartridge_capacity_qwen25_05b.json"),
        ("v2_llama32_1b", "exp10_v2_cartridge_capacity_llama32_1b.json"),
        ("v1_qwen25_05b", "exp10_cartridge_capacity_qwen25_05b.json"),
        ("v1_llama32_1b", "exp10_cartridge_capacity_llama32_1b.json"),
    ]:
        p = _find_report(fname)
        if p is None:
            continue
        d = load_json(p)
        slim_runs = []
        for r in d.get("runs", []):
            slim_runs.append({
                k: v
                for k, v in r.items()
                if k not in {"per_item", "samples", "loss_curve"}
            })
        out[key] = {
            "model_id": d.get("model_id"),
            "tag": d.get("tag"),
            "dtype": d.get("dtype"),
            "phase": d.get("phase"),
            "thresholds": d.get("thresholds"),
            "base_metrics": d.get("base_metrics"),
            "verbatim_phase_transition": d.get("verbatim_phase_transition"),
            "runs": slim_runs,
        }
    return out


def build_exp11() -> dict[str, Any]:
    out = {}
    for p in sorted(REPORTS_DIR.glob("exp11_lora_baseline_*.json")):
        d = load_json(p)
        clean_results = {}
        for arm, v in d.get("results", {}).items():
            if v is None:
                continue
            clean_results[arm] = {k: val for k, val in v.items() if k != "samples"}
        out[d["tag"]] = {
            "model_id": d.get("model_id"),
            "dtype": d.get("dtype"),
            "lora_config": d.get("lora_config"),
            "base_metrics": d.get("base_metrics"),
            "training": d.get("training"),
            "results": clean_results,
            "partial_db_toggle_lora_l2": d.get("partial_db_toggle_lora_l2"),
        }
    return out


def build_exp12() -> dict[str, Any]:
    out = {}
    for p in sorted(REPORTS_DIR.glob("exp12_eliminate_cot_bus_*.json")):
        d = load_json(p)
        out[d["tag"]] = {
            "model_id": d.get("model_id"),
            "dtype": d.get("dtype"),
            "num_layers": d.get("num_layers"),
            "mid_band": d.get("mid_band"),
            "deep_band": d.get("deep_band"),
            "base_metrics": d.get("base_metrics"),
            "bridge_leakage_check": d.get("bridge_leakage_check"),
            "arms": d.get("arms"),
            "summary": d.get("summary"),
        }
    return out


def build_exp13() -> dict[str, Any]:
    out = {}
    for p in sorted(REPORTS_DIR.glob("exp13_single_pass_cac_firewall_*.json")):
        d = load_json(p)
        out[d["tag"]] = {
            "model_id": d.get("model_id"),
            "dtype": d.get("dtype"),
            "mid_band": d.get("mid_band"),
            "cac_layers": d.get("cac_layers"),
            "latency": d.get("latency"),
            "tau_cac_at_95tpr": d.get("tau_cac_at_95tpr"),
            "tau_fast_at_95tpr": d.get("tau_fast_at_95tpr"),
            "firewall_2pass": d.get("firewall_2pass"),
            "firewall_1pass_cac": d.get("firewall_1pass_cac"),
            "firewall_1pass_cac_no_skey": d.get("firewall_1pass_cac_no_skey"),
            "firewall_1pass_fast_no_lens": d.get("firewall_1pass_fast_no_lens"),
            "abstention_direction_mount_shift": d.get("abstention_direction_mount_shift"),
            "abstention_direction_steering": d.get("abstention_direction_steering"),
            "typed_abstention_5class": d.get("typed_abstention_5class"),
        }
    return out


def build_exp14() -> dict[str, Any]:
    out = {}
    for p in sorted(REPORTS_DIR.glob("exp14_relation_gated_cartridge_*.json")):
        d = load_json(p)
        out[d["tag"]] = {
            "model_id": d.get("model_id"),
            "dtype": d.get("dtype"),
            "mid_band": d.get("mid_band"),
            "gate_layers": d.get("gate_layers"),
            "gate_size_bytes_fp16": d.get("gate_size_bytes_fp16"),
            "gate_auroc_stored_vs_unstored": d.get("gate_auroc_stored_vs_unstored"),
            "bleed_asymmetry_pos_only": d.get("bleed_asymmetry_pos_only"),
            "comparison": d.get("comparison"),
        }
    return out


def build_exp15() -> dict[str, Any]:
    out = {}
    tags = ("qwen25_05b", "llama32_1b", "qwen25_1p5b", "smollm2_1p7b", "qwen25_3b", "llama31_8b")
    for tag in tags:
        p = REPORTS_DIR / f"exp15_transparent_abstention_{tag}.json"
        if not p.exists():
            continue
        d = load_json(p)
        s2 = d.get("suite2_multipart_mixed") or {}
        s3 = d.get("suite3_multiturn_continuity") or {}
        slim_s2 = {
            mode: {k: v for k, v in vals.items() if k not in {"transcripts", "samples"}}
            for mode, vals in s2.items()
            if isinstance(vals, dict)
        }
        slim_s3 = {
            mode: {k: v for k, v in vals.items() if k not in {"transcripts", "samples"}}
            for mode, vals in s3.items()
            if isinstance(vals, dict)
        }
        s4 = d.get("suite4_per_token_ingress_trace") or {}
        slim_s4 = {k: v for k, v in s4.items() if k != "sample_traces"} if isinstance(s4, dict) else {}
        out[tag] = {
            "model_id": d.get("model_id"),
            "dtype": d.get("dtype"),
            "suite1_only": d.get("suite1_only", False),
            "mid_band": d.get("mid_band"),
            "pre_band_layer": d.get("pre_band_layer"),
            "dual_tap_layers": d.get("dual_tap_layers"),
            "elapsed_s": d.get("elapsed_s"),
            "cartridge_sanity": d.get("cartridge_sanity"),
            "steering_cal_tuning": d.get("steering_cal_tuning"),
            "suite1_regression": d.get("suite1_regression"),
            "suite2_multipart_mixed": slim_s2,
            "suite3_multiturn_continuity": slim_s3,
            "suite4_per_token_ingress_trace": slim_s4,
        }
    return out


def build_exp16() -> dict[str, Any]:
    adapters: dict[str, Any] = {}
    for p in sorted(REPORTS_DIR.glob("exp16_decoupled_baselines_*.json")):
        d = load_json(p)
        adapters[d["tag"]] = d
    rag: dict[str, Any] = {}
    for p in sorted(REPORTS_DIR.glob("exp16_rag_scaling_*.json")):
        d = load_json(p)
        rag[d["tag"]] = d
    return {
        "decoupled_baselines": adapters,
        "rag_scaling": rag,
    }


def build_exp15_mlp_key_scaling() -> dict[str, Any]:
    p = REPORTS_DIR / "exp15_mlp_key_scaling_qwen25_05b.json"
    if not p.exists():
        return {}
    return load_json(p)


def build_exp17_wikidata() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in sorted(REPORTS_DIR.glob("exp17_wikidata_*.json")):
        d = load_json(p)
        tag = d.get("model_tag") or p.stem.replace("exp17_wikidata_", "")
        # Normalize canonical short key to match filename tag
        file_tag = p.stem.replace("exp17_wikidata_", "")
        slim_runs = []
        for r in d.get("runs", []):
            entry: dict[str, Any] = {
                k: r.get(k)
                for k in (
                    "run_id",
                    "phase",
                    "arch",
                    "projs",
                    "depth_band",
                    "db_layers",
                    "n_layers_band",
                    "rank",
                    "scale",
                    "seed",
                    "N_facts",
                    "N_ent",
                    "train",
                    "footprint",
                )
                if k in r
            }
            if "recall" in r:
                entry["recall"] = r["recall"]
            if "compression" in r:
                entry["compression"] = r["compression"]
            if "core_integrity" in r:
                entry["core_integrity"] = r["core_integrity"]
            if "g_rel" in r:
                entry["g_rel"] = r["g_rel"]
            if "gating" in r:
                gt = r["gating"]
                entry["gating"] = {
                    k: gt.get(k)
                    for k in (
                        "type",
                        "fused_latency_ms_per_q",
                        "auroc_2stage_in_vs_ood",
                        "fpr90_ood",
                        "auroc_2stage_in_vs_old",
                        "fpr90_old",
                        "auroc_2stage_in_vs_pool5",
                        "fpr90_pool5",
                        "auroc_axis2_ungated_ood",
                        "fpr90_axis2_ungated_ood",
                        "auroc_axis2_ungated_old",
                        "fpr90_axis2_ungated_old",
                        "auroc_axis2_ungated_pool5",
                        "fpr90_axis2_ungated_pool5",
                        "pareto_table",
                        "egress_cos",
                        "k_train_compression",
                    )
                    if k in gt
                }
            if "cf_metrics" in r:
                entry["cf_metrics"] = r["cf_metrics"]
            if "wiki_mixed_bus" in r:
                wmb = r["wiki_mixed_bus"]
                entry["wiki_mixed_bus"] = {
                    k: v for k, v in wmb.items() if k not in {"items", "transcripts", "samples"}
                }
            slim_runs.append(entry)
        out[file_tag] = {
            "model_id": d.get("model_id"),
            "model_tag": tag,
            "model_total_params": d.get("model_total_params"),
            "num_layers": d.get("num_layers"),
            "default_arch": d.get("default_arch"),
            "matrix_preset": d.get("matrix_preset"),
            "backbone_dtype": d.get("backbone_dtype"),
            "attn_impl": d.get("attn_impl"),
            "adapter_dtype": d.get("adapter_dtype"),
            "snapshot_sha256": d.get("snapshot_sha256"),
            "depth_bands": d.get("depth_bands"),
            "n_in_db_facts": d.get("n_in_db_facts"),
            "n_cf_facts": d.get("n_cf_facts"),
            "base_metrics": d.get("base_metrics"),
            "elapsed_s": d.get("elapsed_s"),
            "runs": slim_runs,
        }
    return out


def build_exp20_capacity_ceiling() -> dict[str, Any]:
    p = REPORTS_DIR / "exp20_capacity_ceiling_n3k_lr_rank_qwen25_05b.json"
    if not p.exists():
        return {}
    return load_json(p)


def build_exp28_orthogonal_causal_controls() -> dict[str, Any]:
    p = REPORTS_DIR / "exp28_orthogonal_causal_controls.json"
    if not p.exists():
        return {}
    return load_json(p)


def build_redteam() -> dict[str, Any]:
    out = {}
    for p in sorted(REPORTS_DIR.glob("redteam_falsification_*.json")):
        d = load_json(p)
        out[d["tag"]] = d
    return out


def main() -> None:
    snapshot = {
        "meta": {
            "title": "Core–Cartridge–Bus–Gate (CCBG): Reversible, Provenance-Gated Parametric Memory for Language Models",
            "snapshot_date": "2026-12-31",
            "source_commit": "main(82974c1)+exp28",
            "source_reports_dir": "reports",
            "note": (
                "Includes tracked reports plus verified exp10_v2 (0.5B + 1B), exp15 Track 6 (6/6 L4 bf16), "
                "exp15 scale64k (9 runs, gate_up_down default), exp16 decoupled baselines & RAG scaling, "
                "exp17 real-world Wikidata compression (5 models, 90 runs), exp20 capacity ceiling (6 runs), "
                "and exp28 matched-norm orthogonal causal controls (3 models, M=16 controls)."
            ),
        },
        "exp01": build_exp01(),
        "exp02": build_exp02(),
        "exp05": build_exp05(),
        "exp06_v2": build_exp06_v2(),
        "exp07_v2": build_exp07_v2(),
        "exp08": build_exp08(),
        "exp09": build_exp09(),
        "exp10": build_exp10(),
        "exp11": build_exp11(),
        "exp12": build_exp12(),
        "exp13": build_exp13(),
        "exp14": build_exp14(),
        "exp15": build_exp15(),
        "exp15_mlp_key_scaling": build_exp15_mlp_key_scaling(),
        "exp16": build_exp16(),
        "exp17_wikidata": build_exp17_wikidata(),
        "exp20_capacity_ceiling": build_exp20_capacity_ceiling(),
        "exp28_orthogonal_causal_controls": build_exp28_orthogonal_causal_controls(),
        "redteam_falsification": build_redteam(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
    for k in [
        "exp01", "exp02", "exp05", "exp06_v2", "exp07_v2", "exp08", "exp09",
        "exp10", "exp11", "exp12", "exp13", "exp14", "exp15",
        "exp15_mlp_key_scaling", "exp16", "exp17_wikidata",
        "exp20_capacity_ceiling", "exp28_orthogonal_causal_controls", "redteam_falsification",
    ]:
        v = snapshot[k]
        print(f"  {k:24s}: {list(v.keys()) if isinstance(v, dict) else type(v).__name__}")


if __name__ == "__main__":
    main()
