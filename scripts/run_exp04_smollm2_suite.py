#!/usr/bin/env python3
"""Experiment 04: Streamlined Single-Load Full Validation Suite on Model 2 (SmolLM2-1.7B-Instruct).

Runs all four parts in ONE model load to avoid repeated 78s loads and stay crisp on CPU:
  1. Exp01 Atlas (geometry, linear & conflict probes, H0 matched-freq entropy, F5 Jaccard matrix,
     6-window causal scan MLP vs Attn).
  2. Exp02 Formalisms (H0 vs F1/Attn-Purity vs F2 vs F3/Keep-Proj vs F4 vs F5a specialist diagonal).
  3. Exp03 Core Isolation, Epistemic Sensor, Mode Steering, Transplant A & B (mid & late
     value-masked KL-anchored DB cartridges, latent vs CoT-BUS, Hot-Swap FLIP, NEG CTRL).
  4. Exp05 Formalism F6 (Taxonomy geometry + L18 k=8 DAS orthogonal rotation alignment).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.atlas import (
    analyze_channel_entropy_h0,
    analyze_geometry_and_probes,
    compute_subtype_overlap_matrix,
    run_causal_window_scan,
)
from rcore.benchmarks import (
    build_all_benchmarks,
    evaluate_hotswap,
    evaluate_mcq,
    evaluate_perplexity,
    generate_greedy,
    score_choices_logprob,
)
from rcore.env import FIGURES_DIR, REPORTS_DIR, get_model_dims, get_transformer_layers, load_model_and_tokenizer
from rcore.hooks import add_residual_steering, collect_prompt_activations, compute_down_pullback_gram, scale_sublayers
from rcore.operators import (
    abstain_or_answer,
    carve_core,
    combine_profiles,
    compute_contrastive_subspace,
    compute_mode_steering_vectors,
    damp_db_layers,
    epistemic_score,
    erase_db_subspace,
    fit_epistemic_sensor,
    project_keep_subspace,
    restore_mlp_down_weights,
    score_channels,
    snapshot_mlp_down_weights,
    transplant_db,
)
from scripts.run_exp01_atlas import plot_atlas
from scripts.run_exp02_formalisms import plot_pareto
from scripts.run_exp03b_transplant_fix import build_value_masked_kl_mlp_db
from scripts.run_exp03d_clean_transplant import (
    build_clean_atomic_items,
    build_clean_comp_items,
    eval_cot_clean,
)
from scripts.run_exp05_ontology_das import analyze_taxonomy_homomorphism, run_das_interchange


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    ap.add_argument("--tag", default="smollm2_1p7b")
    ap.add_argument("--skip-part1", action="store_true")
    args = ap.parse_args()

    t_all = time.perf_counter()
    bench = build_all_benchmarks()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    dims = get_model_dims(model)
    L = dims["num_layers"]
    all_layers = get_transformer_layers(model)
    print(f"=== MODEL 2 SUITE ({args.tag}) | L={L} d={dims['hidden_size']} d_ff={dims['intermediate_size']} ===")

    # ---- PART 1: Activation Atlas ----
    t1 = time.perf_counter()
    cal_acts, eval_acts = {}, {}
    for r in ("F", "R", "C_cons", "C_conf"):
        cal_acts[r] = collect_prompt_activations(model, tok, [it.prompt for it in bench[f"{r}_cal"]], token_slice="last")
        if not args.skip_part1:
            eval_acts[r] = collect_prompt_activations(model, tok, [it.prompt for it in bench[f"{r}_eval"]], token_slice="last")
    cal_acts["L"] = collect_prompt_activations(model, tok, bench["L_cal"], token_slice="last")
    if not args.skip_part1:
        eval_acts["L"] = collect_prompt_activations(model, tok, bench["L_eval"], token_slice="last")

    if not args.skip_part1:
        gp = analyze_geometry_and_probes(cal_acts, eval_acts, L)
        h0_ent = analyze_channel_entropy_h0(eval_acts, L)
        overlap = compute_subtype_overlap_matrix(model, eval_acts, bench, L, top_frac=0.10)
        # Focused 6-window causal scan (window=3, stride=4) -> 6x2 = 12 fast evals on CAL!
        causal = run_causal_window_scan(model, tok, bench, window=3, stride=4, damp_scale=0.0, split="cal")

        atlas = {
            "model_id": args.model, "tag": args.tag, "dims": dims,
            "geometry": gp["geometry"], "probes": gp["probes"],
            "entropy_h0": h0_ent, "subtype_overlap": overlap, "causal_scan": causal,
            "elapsed_s": round(time.perf_counter() - t1, 2),
        }
        (REPORTS_DIR / f"exp01_atlas_{args.tag}.json").write_text(json.dumps(atlas, indent=2))
        plot_atlas(atlas, args.tag, FIGURES_DIR / f"exp01_atlas_{args.tag}.png")
        print(f"[PART 1 DONE in {atlas['elapsed_s']:.1f}s] peak R_vs_F={max(gp['probes']['R_vs_F_mlp']):.3f} | "
              f"Conflict MLP={max(gp['probes']['Cconf_vs_Ccons_mlp']):.3f} Attn={max(gp['probes']['Cconf_vs_Ccons_attn']):.3f} | "
              f"H(R)-H(F)={h0_ent['matched_diff_hR_minus_hF']:+.4f} p={h0_ent['ttest_p']:.2e} | "
              f"Jaccard wF={overlap['mean_within_F']:.3f} wR={overlap['mean_within_R']:.3f} RvF={overlap['mean_R_vs_F']:.3f}")
        for r in causal["rows"]:
            print(f"  causal {str(r['layers']):12s} | MLP dF={r['mlp_dF']:+.3f} dR={r['mlp_dR']:+.3f} dCc={r['mlp_dCconf']:+.3f} ppl×={r['mlp_ppl_ratio']:.2f} | "
                  f"Attn dF={r['attn_dF']:+.3f} dR={r['attn_dR']:+.3f} dCc={r['attn_dCconf']:+.3f}")
    else:
        print(f"[PART 1 SKIPPED — reusing saved exp01_atlas_{args.tag}.json; collected cal_acts in {time.perf_counter()-t1:.1f}s]")

    # Pick db_layers = L14..22 (same normalized band 0.58-0.92 as Qwen2.5-0.5B for exact cross-model comparability!)
    db_layers = list(range(14, min(L - 1, 23)))
    snap_full = snapshot_mlp_down_weights(model)
    snap_attn_db = {li: all_layers[li].self_attn.o_proj.weight.detach().clone() for li in db_layers}

    # ---- PART 2: Streamlined Formalisms Showdown ----
    t2 = time.perf_counter()
    base_f = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
    base_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
    base_c = evaluate_mcq(model, tok, bench["C_conf_eval"])["acc"]
    base_ppl = evaluate_perplexity(model, tok, bench["L_eval"])
    base = {"label": "BASE", "F_acc": round(base_f, 4), "R_acc": round(base_r, 4), "C_conf_acc": round(base_c, 4), "C_conf_override": round(1.0 - base_c, 4), "L_ppl": round(base_ppl, 2), "ppl_ratio": 1.0}
    print(f"\n[PART 2 BASE] {base}")

    def _ev(label: str, extra: dict):
        ef = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
        er = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
        ec = evaluate_mcq(model, tok, bench["C_conf_eval"])
        pp = evaluate_perplexity(model, tok, bench["L_eval"])
        row = {"label": label, "F_acc": round(ef, 4), "R_acc": round(er, 4), "C_conf_acc": round(ec["acc"], 4), "C_conf_override": round(ec["override_rate"], 4), "L_ppl": round(pp, 2), "ppl_ratio": round(pp / max(base_ppl, 1e-6), 3), **extra}
        print(f"  [{label:28s}] F={row['F_acc']:.3f} R={row['R_acc']:.3f} Cc={row['C_conf_acc']:.3f} ppl×={row['ppl_ratio']:.2f}")
        return row

    # Reuse cal_acts from Part 1 (zero redundant forward passes!)
    pb_db = {li: compute_down_pullback_gram(model, li) for li in db_layers}
    def _rms_scores(reg: str, law: str):
        out = {}
        for li in db_layers:
            a = cal_acts[reg]["mlp_act"][li]
            rms = np.sqrt(np.mean(a.astype(np.float64) ** 2, axis=0))
            if law == "l2":
                w = np.linalg.norm(all_layers[li].mlp.down_proj.weight.detach().float().numpy(), axis=0)
            else:
                W = all_layers[li].mlp.down_proj.weight.detach().float()
                GW = pb_db[li] @ W
                w = np.sqrt(torch.clamp((W * GW).sum(dim=0), min=0.0).numpy())
            out[li] = (rms * w).astype(np.float32)
        return out

    sf_l2, sr_l2, sl_l2 = _rms_scores("F", "l2"), _rms_scores("R", "l2"), _rms_scores("L", "l2")
    sf_pb, sr_pb, sl_pb = _rms_scores("F", "pullback"), _rms_scores("R", "pullback"), _rms_scores("L", "pullback")
    prof_f2_l2 = combine_profiles({"F": sf_l2, "R": sr_l2, "L": sl_l2}, {"R": 1.0, "L": 0.4, "F": -1.2})
    prof_f2_pb = combine_profiles({"F": sf_pb, "R": sr_pb, "L": sl_pb}, {"R": 1.0, "L": 0.4, "F": -1.2})
    rng = np.random.default_rng(123)
    prof_rand = {li: rng.random(dims["intermediate_size"]).astype(np.float32) for li in db_layers}

    rows = []
    # H0
    for gn, pr, kr in [("H0: random", prof_rand, 0.85), ("H0: L_only", sl_pb, 0.85), ("H0: L_only", sl_pb, 0.70)]:
        restore_mlp_down_weights(model, snap_full)
        carve_core(model, pr, kr, layers=db_layers)
        rows.append(_ev(f"{gn} kr={kr}", {"group": gn, "keep_ratio": kr}))
    # F1
    restore_mlp_down_weights(model, snap_full)
    damp_db_layers(model, db_layers, mlp_scale=0.50)
    rows.append(_ev("F1 mlp_damp s=0.50", {"group": "F1: mlp_damp", "scale": 0.50}))
    restore_mlp_down_weights(model, snap_full)
    damp_db_layers(model, db_layers, mlp_scale=0.25)
    rows.append(_ev("F1 mlp_damp s=0.25", {"group": "F1: mlp_damp", "scale": 0.25}))
    restore_mlp_down_weights(model, snap_full)
    for sc in (0.50, 0.25):
        with torch.no_grad():
            for li in db_layers:
                all_layers[li].self_attn.o_proj.weight.copy_(snap_attn_db[li] * sc)
        rows.append(_ev(f"F1 attn_damp s={sc}", {"group": "F1: attn_damp (ctrl)", "scale": sc}))
    with torch.no_grad():
        for li in db_layers:
            all_layers[li].self_attn.o_proj.weight.copy_(snap_attn_db[li])
    # F2
    for tag_l, pr, kr in [("l2_b1.2", prof_f2_l2, 0.85), ("l2_b1.2", prof_f2_l2, 0.70), ("pull_b1.2", prof_f2_pb, 0.85), ("pull_b1.2", prof_f2_pb, 0.70)]:
        restore_mlp_down_weights(model, snap_full)
        carve_core(model, pr, kr, layers=db_layers)
        rows.append(_ev(f"F2 {tag_l} kr={kr}", {"group": "F2: carve_contrast", "law": tag_l, "keep_ratio": kr}))
    # F3
    u_db_32 = {li: compute_contrastive_subspace(cal_acts["F"]["mlp_out"][li], np.concatenate([cal_acts["R"]["mlp_out"][li], cal_acts["L"]["mlp_out"][li]], axis=0), rank_k=32, mode="diff") for li in db_layers}
    u_core_32 = {li: compute_contrastive_subspace(np.concatenate([cal_acts["R"]["mlp_out"][li], cal_acts["L"]["mlp_out"][li]], axis=0), cal_acts["F"]["mlp_out"][li], rank_k=32, mode="target_pca") for li in db_layers}
    restore_mlp_down_weights(model, snap_full)
    erase_db_subspace(model, u_db_32, layers=db_layers, alpha=1.0)
    rows.append(_ev("F3 diff_erase k=32", {"group": "F3: db_erase", "mode": "diff", "rank_k": 32}))
    restore_mlp_down_weights(model, snap_full)
    project_keep_subspace(model, u_core_32, layers=db_layers)
    rows.append(_ev("F3 keep_proj k=32", {"group": "F3: keep_proj (ctrl)", "rank_k": 32}))
    # F4
    restore_mlp_down_weights(model, snap_full)
    carve_core(model, prof_f2_l2, 0.70, layers=db_layers)
    erase_db_subspace(model, u_db_32, layers=db_layers, alpha=1.0)
    rows.append(_ev("F4 hyb kr=0.7 k=32 a=1.0", {"group": "F4: hybrid", "keep_ratio": 0.70, "rank_k": 32, "alpha": 1.0}))
    restore_mlp_down_weights(model, snap_full)

    # F5a quick specialist diagonal (kr=0.30 on db_layers)
    arith_idx = [i for i, it in enumerate(bench["R_cal"]) if it.subtype == "arithmetic"]
    logic_idx = [i for i, it in enumerate(bench["R_cal"]) if it.subtype in ("syllogism", "ordering", "boolean")]
    def _sub_sc(idxs):
        out = {}
        for li in db_layers:
            rms = np.sqrt(np.mean(cal_acts["R"]["mlp_act"][li][idxs].astype(np.float64) ** 2, axis=0))
            W = all_layers[li].mlp.down_proj.weight.detach().float()
            GW = pb_db[li] @ W
            w = np.sqrt(torch.clamp((W * GW).sum(dim=0), min=0.0).numpy())
            out[li] = (rms * w).astype(np.float32)
        return out
    sc_ar, sc_lg = _sub_sc(arith_idx), _sub_sc(logic_idx)
    ar_ev = [it for it in bench["R_eval"] if it.subtype == "arithmetic"]
    lg_ev = [it for it in bench["R_eval"] if it.subtype in ("syllogism", "ordering", "boolean")]
    f5_diag = {}
    for sn, sp in [("Arith_only", sc_ar), ("Logic_only", sc_lg), ("F_only", sf_pb), ("L_only", sl_pb)]:
        restore_mlp_down_weights(model, snap_full)
        carve_core(model, sp, 0.30, layers=db_layers)
        f5_diag[sn] = {"arith": round(evaluate_mcq(model, tok, ar_ev)["acc"], 4), "logic": round(evaluate_mcq(model, tok, lg_ev)["acc"], 4), "F": round(evaluate_mcq(model, tok, bench["F_eval"])["acc"], 4)}
        print(f"  [F5a {sn:11s}] arith={f5_diag[sn]['arith']:.3f} logic={f5_diag[sn]['logic']:.3f} F={f5_diag[sn]['F']:.3f}")
    restore_mlp_down_weights(model, snap_full)

    eligible = [r for r in rows if r["ppl_ratio"] <= 2.5 and not r["group"].startswith("H0:") and "ctrl" not in r["group"]]
    best_core = max(eligible, key=lambda r: 0.5 * (r["R_acc"] + r["C_conf_acc"]) - 0.8 * r["F_acc"])
    best_h0 = max([r for r in rows if r["group"].startswith("H0:") and r["ppl_ratio"] <= 2.5], key=lambda r: 0.5 * (r["R_acc"] + r["C_conf_acc"]) - 0.8 * r["F_acc"])
    exp02 = {"model_id": args.model, "tag": args.tag, "db_layers": db_layers, "base": base, "best_core": best_core, "best_h0": best_h0, "f5_specialist_diagonal": f5_diag, "rows": rows, "elapsed_s": round(time.perf_counter() - t2, 2)}
    (REPORTS_DIR / f"exp02_formalisms_{args.tag}.json").write_text(json.dumps(exp02, indent=2))
    plot_pareto(rows, base, args.tag, FIGURES_DIR / f"exp02_pareto_{args.tag}.png")
    print(f"[PART 2 DONE in {exp02['elapsed_s']:.1f}s] BEST H0={best_h0['label']} | BEST CORE={best_core['label']}")

    # ---- PART 3: Text Operators + Core Isolation + Transplant A & B (Clean Completion Wrapper) ----
    t3 = time.perf_counter()
    sensor = fit_epistemic_sensor(model, tok, [it.prompt for it in bench["F_cal"]], [it.prompt for it in bench["R_cal"]], layers=db_layers, stream="mlp_out")
    s_f = [epistemic_score(model, tok, it.prompt, sensor) for it in bench["F_eval"]]
    s_r = [epistemic_score(model, tok, it.prompt, sensor) for it in bench["R_eval"]]
    s_c = [epistemic_score(model, tok, it.prompt, sensor) for it in bench["C_conf_eval"]]
    auroc_fr = float(roc_auc_score([1] * len(s_f) + [0] * len(s_r), s_f + s_r))
    auroc_fc = float(roc_auc_score([1] * len(s_f) + [0] * len(s_c), s_f + s_c))

    steer_vecs = compute_mode_steering_vectors(model, tok, [it.prompt for it in bench["C_conf_cal"]], [it.prompt for it in bench["F_cal"]], layers=list(range(L // 2, L - 2)))
    steer_rows = []
    cf_it = bench["C_conf_eval"][0]
    for a in (-0.12, 0.0, 0.12):
        with add_residual_steering(model, steer_vecs, alpha=a):
            lps = score_choices_logprob(model, tok, cf_it.prompt, [cf_it.target, cf_it.distractors[0]])
            g = generate_greedy(model, tok, cf_it.prompt, max_new_tokens=12)
        steer_rows.append({"alpha": a, "margin": round(lps[0] - lps[1], 3), "output": g["output"], "looped": g["looped"]})

    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]
    atom_a, atom_b = build_clean_atomic_items(wA), build_clean_atomic_items(wB)
    comp_a, comp_b = build_clean_comp_items(wA, include_gold_fact=False), build_clean_comp_items(wB, include_gold_fact=False)
    gold_a, gold_b = build_clean_comp_items(wA, include_gold_fact=True), build_clean_comp_items(wB, include_gold_fact=True)
    base_gold_a = evaluate_mcq(model, tok, gold_a)["acc"]
    base_gold_b = evaluate_mcq(model, tok, gold_b)["acc"]

    # Apply M_core (F2 l2_b1.2 kr=0.85 on db_layers for matched cross-model Core comparison)
    carve_core(model, prof_f2_l2, 0.85, layers=db_layers)
    core_f = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
    core_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
    core_ppl = evaluate_perplexity(model, tok, bench["L_eval"])
    core_gold_a = evaluate_mcq(model, tok, gold_a)["acc"]
    core_gold_b = evaluate_mcq(model, tok, gold_b)["acc"]
    abstain_demos = [
        {"type": "F_eval[0]", **abstain_or_answer(model, tok, bench["F_eval"][0].prompt, sensor)},
        {"type": "R_eval[0]", **abstain_or_answer(model, tok, bench["R_eval"][0].prompt, sensor)},
    ]

    mid_l = [4, 5, 6, 7, 8]
    anchors = bench["L_cal"] + [it.prompt for it in bench["R_cal"][:8]]
    cart_a = build_value_masked_kl_mlp_db(model, tok, wA["facts"], mid_l, anchors, name="T2b_mid_A", rank=16, epochs=10, lr=2.5e-3, kl_weight=2.0)
    cart_b = build_value_masked_kl_mlp_db(model, tok, wB["facts"], mid_l, anchors, name="T2b_mid_B", rank=16, epochs=10, lr=2.5e-3, kl_weight=2.0)
    with transplant_db(model, cart_a, scale=1.0):
        at_a = evaluate_mcq(model, tok, atom_a)["acc"]
        lt_a = evaluate_mcq(model, tok, comp_a)
        ct_a = eval_cot_clean(model, tok, atom_a, wA)
        pp_a = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
    with transplant_db(model, cart_b, scale=1.0):
        at_b = evaluate_mcq(model, tok, atom_b)["acc"]
        lt_b = evaluate_mcq(model, tok, comp_b)
        ct_b = eval_cot_clean(model, tok, atom_b, wB)
        pp_b = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
    attn_abl = {li: 0.0 for li in range(max(mid_l) + 1, L)}
    with transplant_db(model, cart_a, scale=1.0), scale_sublayers(model, attn_scales=attn_abl):
        nc_lat = evaluate_mcq(model, tok, comp_a)["acc"]
        nc_cot = eval_cot_clean(model, tok, atom_a, wA)["acc"]

    fl_lat = evaluate_hotswap(lt_a, lt_b, comp_a)
    fl_cot = evaluate_hotswap(ct_a, ct_b, comp_a)
    restore_mlp_down_weights(model, snap_full)

    exp03 = {
        "model_id": args.model, "tag": args.tag, "db_layers": db_layers,
        "core_label": "F2 l2_b1.2 kr=0.85",
        "base": {**base, "gold_A": round(base_gold_a, 4), "gold_B": round(base_gold_b, 4)},
        "core": {"F_acc": round(core_f, 4), "R_acc": round(core_r, 4), "L_ppl": round(core_ppl, 2), "gold_A": round(core_gold_a, 4), "gold_B": round(core_gold_b, 4)},
        "transplant_T2": {
            "band": "mid", "layers": mid_l,
            "dbA_atomic": {"acc": round(at_a, 4)}, "dbB_atomic": {"acc": round(at_b, 4)},
            "dbA_comp": {"acc": round(lt_a["acc"], 4)}, "dbB_comp": {"acc": round(lt_b["acc"], 4)},
            "dbA_cot_comp": {"acc": round(ct_a["acc"], 4)}, "dbB_cot_comp": {"acc": round(ct_b["acc"], 4)},
            "hotswap_comp": fl_lat, "hotswap_cot": fl_cot,
            "ppl_ratio_A": round(pp_a, 3), "ppl_ratio_B": round(pp_b, 3),
            "neg_ctrl_core_ablated_comp": {"latent": round(nc_lat, 4), "cot": round(nc_cot, 4)},
        },
        "epistemic_sensor": {"eval_F_vs_R_auroc": round(auroc_fr, 4), "eval_F_vs_Cconf_auroc": round(auroc_fc, 4), "abstain_demos": abstain_demos},
        "mode_steering": steer_rows,
        "elapsed_s": round(time.perf_counter() - t3, 2),
    }
    (REPORTS_DIR / f"exp03_transplant_{args.tag}.json").write_text(json.dumps(exp03, indent=2))
    print(f"\n[PART 3 DONE in {exp03['elapsed_s']:.1f}s] Sensor FvR={auroc_fr:.3f} FvC={auroc_fc:.3f} | "
          f"GOLD base=({base_gold_a:.3f},{base_gold_b:.3f}) -> core=({core_gold_a:.3f},{core_gold_b:.3f}) | "
          f"T2 atom=({at_a:.3f},{at_b:.3f}) lat=({lt_a['acc']:.3f},{lt_b['acc']:.3f}) FLIP={fl_lat['clean_flip_rate']:.3f} | "
          f"CoT-BUS=({ct_a['acc']:.3f},{ct_b['acc']:.3f}) FLIP={fl_cot['clean_flip_rate']:.3f} | NEG=({nc_lat:.3f},{nc_cot:.3f})")

    # ---- PART 4: Formalism F6 (Ontology / DAS at L18) ----
    t4 = time.perf_counter()
    tax = analyze_taxonomy_homomorphism(model, tok, L)
    das = run_das_interchange(model, tok, 18, subspace_k=8, steps=25)
    exp05 = {"model_id": args.model, "tag": args.tag, "taxonomy": tax, "das": das, "elapsed_s": round(time.perf_counter() - t4, 2)}
    (REPORTS_DIR / f"exp05_ontology_das_{args.tag}.json").write_text(json.dumps(exp05, indent=2))
    print(f"\n[PART 4 DONE in {exp05['elapsed_s']:.1f}s] Tax rho={tax['peak_spearman']:.3f}@L{tax['best_layer']} | "
          f"DAS L18 k=8: rand={das['random_eval_iiacc']:.3f} -> learned={das['learned_eval_iiacc']:.3f} (full={das['full_space_eval_iiacc']:.3f})")
    print(f"\n=== ALL MODEL 2 SUITE COMPLETE in {time.perf_counter() - t_all:.1f}s ===")


if __name__ == "__main__":
    main()
