#!/usr/bin/env python3
"""Build unified `reports/exp17b_comparison_summary.md` from Exp 17 + Exp 17b JSONs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = REPO_ROOT / "reports"


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _find_exp17_run(exp17_doc: Dict[str, Any], phase: str, depth: str, rank: int, seed: int = 7) -> Optional[Dict[str, Any]]:
    for r in exp17_doc.get("runs", []):
        if (
            r.get("phase") == phase
            and r.get("depth_band") == depth
            and int(r.get("rank", -1)) == rank
            and int(r.get("seed", -1)) == seed
            and r.get("arch") == "gate_up_down"
        ):
            return r
    return None


def _ccbg_working_total_kb(run: Dict[str, Any]) -> Tuple[float, str]:
    """Recompute CCBG total KB using smallest `k_train_compression` method with `s_key_auroc_ood >= 0.95`."""
    fp = run["footprint"]
    k_comp = run.get("gating", {}).get("k_train_compression", {})
    working = [
        (name, meta)
        for name, meta in k_comp.items()
        if isinstance(meta, dict) and float(meta.get("s_key_auroc_ood", 0.0)) >= 0.95 and "kb" in meta
    ]
    if working:
        best_name, best_meta = min(working, key=lambda kv: float(kv[1]["kb"]))
        best_k_kb = float(best_meta["kb"])
    else:
        best_name = "dedup_ent_fp16"
        best_k_kb = float(k_comp.get("dedup_ent_fp16", {}).get("kb", fp.get("best_k_train_kb_fp16", 0.0)))
    total_kb = float(fp["weights_kb_fp16"]) + float(fp.get("g_rel_pre_kb_fp16", 0.0)) + best_k_kb + 0.5
    return total_kb, best_name


def main() -> None:
    lines: List[str] = [
        "# CCBG Experiment 17b — 1-Pass Egress, Fixed Bus, Llama CF & External Baselines",
        "",
        "All baselines evaluated on the **exact same frozen snapshot** `data/wikidata_exp17_snapshot.json` (`WIKI_NEW` N=360 / 720 prompts, `WIKI_ALIAS` N=496, `OOD` N=30 entities / 120 prompts, `OLD_WORLD_POPULAR` N=24 entities / 96 prompts, `POOL5` N=60, `L_eval`, `R_eval`). Existing raw `reports/exp17_wikidata_*.json` files were NOT modified.",
        "",
    ]

    # Load 1-pass fixed bus results (for Part A.1 and Part B lookup)
    onepass_map: Dict[str, Dict[str, Any]] = {}
    bus_path = REPORTS_DIR / "exp17b_fixed_bus_1pass.json"
    if bus_path.exists():
        bdoc = json.loads(bus_path.read_text(encoding="utf-8"))
        lines.extend([
            "## Part A.1 — True 1-Pass `LocalMidBandEgressCos` (`first_layer_1pass`) & Fixed `baseline_hard_abort` (`early_mid r=4`)",
            "",
            "| Model | Eval EM | PPL× (gated) | AUROC OOD (stock / 1-pass cos) | Pareto90 EM/OOD (cos) | OptA Arith | OptA IN_DB | OptA OOD Abs | OptA Abort | Fixed Base Arith | Fixed Base IN_DB | Fixed Base OOD Abs | Fixed Base Abort |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for mdoc in bdoc.get("models", []):
            r = mdoc["runs"][0]
            onepass_map[mdoc["model_tag"]] = r
            g = r["gating"]
            ec = g["egress_cos"]
            p90 = ec["pareto_table"]["cal_tpr_90"]
            bus = r.get("wiki_mixed_bus", {})
            oa = bus.get("option_a_bus_hit_miss", {})
            ba = bus.get("baseline_hard_abort", {})
            lines.append(
                f"| {mdoc['model_tag']} | {_fmt(r['recall']['eval_em'])} | {_fmt(r['core_integrity']['prose_ppl_ratio_gated'])} | "
                f"{_fmt(g['auroc_2stage_in_vs_ood'])} / {_fmt(ec['auroc_2stage_in_vs_ood'])} | "
                f"{_fmt(p90['gated_em'])} / {_fmt(p90['ood_abstain_rate'])} | "
                f"{_fmt(oa.get('arith_acc'))} | {_fmt(oa.get('in_db_em'))} | {_fmt(oa.get('ood_abstain_rate'))} | {_fmt(oa.get('hard_abort_rate'))} | "
                f"{_fmt(ba.get('arith_acc'))} | {_fmt(ba.get('in_db_em'))} | {_fmt(ba.get('ood_abstain_rate'))} | {_fmt(ba.get('hard_abort_rate'))} |"
            )
        lines.append("")

    # Part A.2: Llama-3.2-1B CF
    cf_path = REPORTS_DIR / "exp17b_llama32_1b_cf.json"
    if cf_path.exists():
        cdoc = json.loads(cf_path.read_text(encoding="utf-8"))
        lines.extend([
            "## Part A.2 — `Llama-3.2-1B-Instruct` Counterfactual Override (`WIKI_CF`, N=48, `r=4`)",
            "",
            "| Band | Params | CF Override EM | Prior Bleed EM | Orig Base | Orig Restored | Exact Restore | `max_abs_restore_diff` | PPL× | `R_ret` |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
        ])
        for r in cdoc.get("runs", []):
            cm = r["cf_metrics"]
            ci = r["core_integrity"]
            lines.append(
                f"| {r['depth_band']} | {r['footprint']['n_params']:,} | {_fmt(cm['cf_override_em'])} | "
                f"{_fmt(cm['orig_prior_bleed_em'])} | {_fmt(cm['orig_em_base'])} | {_fmt(cm['orig_em_restored'])} | "
                f"{cm['restoration_exact']} | {cm.get('max_abs_restore_diff', 0.0)} | {_fmt(ci['prose_ppl_ratio'])} | {_fmt(ci['R_ret'])} |"
            )
        lines.append("")

    # Part B: External Baselines vs CCBG (Exp 17)
    base_files = sorted(REPORTS_DIR.glob("exp17b_baselines_*.json"))
    if base_files:
        lines.extend([
            "## Part B — External Real-World Baselines vs. CCBG (`exp17`)",
            "",
            "> Notes:",
            "> - CCBG total KB uses the smallest working `K_train` method with `s_key_auroc_ood >= 0.95` (weights + working keys + `g_rel` + 0.5 KB metadata). LoRA `weights_kb_fp16` reports **weights only** (excludes gate/key storage).",
            "> - `OOD AUROC`: CCBG rows report **2-stage gated** `auroc_2stage_in_vs_ood` (`g_rel` + `egress_cos`); LoRA rows report **raw 1-stage ungated** `s_key_cos_ood_at_early_min` (`0.990–0.999`). For apples-to-apples comparison, CCBG's own raw 1-stage `s_key_cos_auroc_ood` at `min(early_mid)` (`exp17b_fixed_bus_1pass.json`) is `0.9974` (Llama-1B), `0.9959` (Qwen-0.5B), and `0.9896` (Qwen-1.5B).",
            "> - `CCBG early_mid r=4` splices `1-pass` OOD AUROC/Abs@90 from `exp17b_fixed_bus_1pass.json` into the `exp17_wikidata_*.json` EM/PPLx row (separate training run; see Part A.1 for exact `exp17b_fixed_bus_1pass.json` EM/PPLx).",
            "> - `lora_qv_all` modifies layers `0..(min(early_mid)-1)`, so its pre-band `PreBandIngressGate` is marked `N/A (acausal)`.",
            "> - RAG reports BOTH ungated and gated `Old Ret` and actually evaluates BM25 gating on `L_eval` / `R_eval`. `k3` `prose_ppl_ratio_gated < 1.0` (`0.937 / 0.965 / 0.965`) is a prefix-averaging artifact because `evaluate_perplexity` includes the 3 boilerplate context lines on the 2/12 (`16.67%`) falsely triggered prose passages.",
            "> - `Old Ret = 1.000` on `qwen2p5_0p5b_instruct` is a `0/0` fallback sentinel (base `old_world_popular_em = 0.0`).",
            "> - MEMIT is a minimal single-order `rel_first` (`train_qas[0]`) closed-form baseline (`cov_scale=50.0` from 24 `L_cal` texts, no KL preservation term); `qwen2p5_0p5b_instruct` `early_mid` overflowed `fp16` SDPA logits (`NaN` at step 0, poisoning `Z_star` / `dW`; strict JSON parsers should note 11 bare `NaN` literals in `exp17b_baselines_qwen25_05b.json`).",
            "",
            "| Model | Method | Params / KB | Eval EM (rf / ef) | Alias EM | PPL× (ung / gated) | Old Ret (ung / gated) | `R_ret` | OOD AUROC / Abs@90 | `restore_diff` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for bf in base_files:
            bd = json.loads(bf.read_text(encoding="utf-8"))
            tag = bd["model_tag"]
            exp17_candidates = [
                REPORTS_DIR / f"exp17_wikidata_{tag}.json",
                REPORTS_DIR / "exp17_wikidata_llama32_1b.json" if "llama" in tag else Path(""),
                REPORTS_DIR / "exp17_wikidata_qwen25_1p5b.json" if "1p5b" in tag else Path(""),
                REPORTS_DIR / "exp17_wikidata_qwen25_05b.json" if "0p5b" in tag else Path(""),
            ]
            e17 = None
            for cand in exp17_candidates:
                if cand.name and cand.exists():
                    e17 = json.loads(cand.read_text(encoding="utf-8"))
                    break
            if e17 is not None:
                for ph, dep, rk, lbl in (
                    ("P1", "early_mid", 2, "CCBG `early_mid r=2`"),
                    ("P2", "late_mid", 2, "CCBG `late_mid r=2`"),
                    ("P1", "early_mid", 4, "CCBG `early_mid r=4`"),
                ):
                    r = _find_exp17_run(e17, ph, dep, rk)
                    if r is None:
                        continue
                    # Prefer true 1-pass AUROC/Abs@90 for `early_mid r=4` when available
                    mode_lbl = "unmtd"
                    ec_src = r["gating"]["egress_cos"]
                    if dep == "early_mid" and rk == 4 and tag in onepass_map:
                        ec_src = onepass_map[tag]["gating"]["egress_cos"]
                        mode_lbl = "1-pass"
                    tot_kb, k_name = _ccbg_working_total_kb(r)
                    rec = r["recall"]
                    ci = r["core_integrity"]
                    p90 = ec_src["pareto_table"]["cal_tpr_90"]
                    lines.append(
                        f"| {tag} | {lbl} (`{k_name}`) | {r['footprint']['n_params']:,} / {tot_kb:.0f}KB | "
                        f"{_fmt(rec['eval_em'])} ({_fmt(rec['eval_em_rel_first'])}/{_fmt(rec['eval_em_ent_first'])}) | "
                        f"{_fmt(rec['alias_em'])} | {_fmt(ci['prose_ppl_ratio_ungated'])} / {_fmt(ci['prose_ppl_ratio_gated'])} | "
                        f"{_fmt(ci['old_world_retention'])} / — | {_fmt(ci['R_ret'])} | "
                        f"{_fmt(ec_src['auroc_2stage_in_vs_ood'])} / {_fmt(p90['ood_abstain_rate'])} ({mode_lbl}) | {r['footprint']['max_abs_restore_diff']} |"
                    )

            rag = bd.get("rag_bm25")
            if rag:
                for kk, kv in rag["by_k"].items():
                    old_ung = kv.get("old_world_retention_ungated")
                    old_gat = kv.get("old_world_retention_gated", kv.get("old_world_retention"))
                    lines.append(
                        f"| {tag} | RAG BM25 `{kk}` | 0 / {rag['index_kb']:.0f}KB | "
                        f"{_fmt(kv['eval_em'])} ({_fmt(kv['eval_em_rel_first'])}/{_fmt(kv['eval_em_ent_first'])}) | "
                        f"{_fmt(kv['alias_em'])} | — / {_fmt(kv['prose_ppl_ratio_gated'])} | "
                        f"{_fmt(old_ung)} / {_fmt(old_gat)} | {_fmt(kv['R_ret'])} | "
                        f"{_fmt(rag['auroc_in_vs_ood'])} / {_fmt(rag['ood_abstain_rate_tpr90'])} | 0.0 |"
                    )

            for lname, lv in bd.get("lora", {}).items():
                pg = lv.get("prose_ppl_ratio_gated")
                pg_s = _fmt(pg) if pg is not None else "N/A (acausal)"
                sk_mode = "1-pass" if lv.get("s_key_cos_mode") == "mounted_at_early_min" else "unmtd"
                lines.append(
                    f"| {tag} | `{lname}` (`r={lv['rank']}`, w-only) | {lv['n_params']:,} / {lv['weights_kb_fp16']:.0f}KB* | "
                    f"{_fmt(lv['eval_em'])} ({_fmt(lv['eval_em_rel_first'])}/{_fmt(lv['eval_em_ent_first'])}) | "
                    f"{_fmt(lv['alias_em'])} | {_fmt(lv['prose_ppl_ratio_ungated'])} / {pg_s} | "
                    f"{_fmt(lv['old_world_retention'])} / — | {_fmt(lv['R_ret'])} | "
                    f"{_fmt(lv['s_key_cos_ood_at_early_min'])} / — ({sk_mode}) | {lv['max_abs_restore_diff']} |"
                )

            for mname, mv in bd.get("memit", {}).items():
                lines.append(
                    f"| {tag} | MEMIT `{mname}` | {mv['n_params_dense']:,} / {mv['weights_kb_fp16']:.0f}KB | "
                    f"{_fmt(mv['eval_em'])} ({_fmt(mv['eval_em_rel_first'])}/{_fmt(mv['eval_em_ent_first'])}) | "
                    f"{_fmt(mv['alias_em'])} | {_fmt(mv['prose_ppl_ratio_ungated'])} / {_fmt(mv['prose_ppl_ratio_gated'])} | "
                    f"{_fmt(mv['old_world_retention'])} / — | {_fmt(mv['R_ret'])} | "
                    f"— / — | {mv['max_abs_restore_diff']} |"
                )
        lines.append("")

    out_md = REPORTS_DIR / "exp17b_comparison_summary.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[DONE] Wrote {out_md}")


if __name__ == "__main__":
    main()
