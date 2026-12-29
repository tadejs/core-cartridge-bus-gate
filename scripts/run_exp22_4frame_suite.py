#!/usr/bin/env python3
"""Exp 22 4-Frame Matched-Control Breakthrough Suite (`TRAIN + GREL_EXTRA`).

Motivated by `Arm C3b` (`reports/exp22_phase1_diag_qwen05b.json`), where 4 diverse training
frames (`TRAIN + GREL_EXTRA`, strictly disjoint from `CAL_FRAMES` & `EVAL_FRAMES`) jumped
`Qwen2.5-0.5B` `w=0.05` from `eval_em=0.721 -> 0.928`, `alias=0.208 -> 0.286`, `drf=169 -> 42`,
`au_rw=0.702 -> 0.865`, `c1_o=0.767 -> 0.934`, and `p90_ood=0.458 -> 0.792`.

Includes:
  - Explicit template-disjointness audit (`TRAIN + GREL_EXTRA` vs `CAL_FRAMES`, `EVAL_FRAMES`,
    `WIKI_ALIAS`, `F_eval`, `R_eval`, `L_eval`) plus honest possessive-syntax overlap note
    (`"Give {ent}'s {rel}."` vs `"Tell me {ent}'s {rel}."`).
  - Matched `4f_van` (`w=0, kl=0`) control isolating 4-frame diversity from OOD-silence / Rev-KL.
  - Strict `CAL`-only `(w*, kl*)` lock on `0.5B seed=7` transferred frozen across all stages.
  - Per-run live strict JSON checkpointing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import wrap_qa
from ccbg.env import get_model_device, get_transformer_layers
from ccbg.ood_silence import build_ood_silence_prompts
from ccbg.operators import build_value_masked_kl_mlp_db
from ccbg.bus_controller import extract_local_egress_features, fit_local_midband_egress
from ccbg.sharding import (
    ShardedCartridgeBank,
    build_shard_entry,
    calibrate_tau_shard,
    fit_shard_ingress_gate,
    make_jl_matrix,
    make_simhash_matrix,
    measure_restore_diff,
    mount_additive_sum,
    mount_single_shard,
)
from scripts.run_exp17_wikidata_compression import (
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    DEFAULT_GREL_EXTRA_FRAMES,
    DEFAULT_TRAIN_FRAMES,
    flatten_facts,
    rel_surface,
    resolve_depth_bands,
)
from scripts.run_exp22_ood_silence import (
    DEFAULT_OUT_DIR,
    _aggregate_seeds,
    _fit_g_rel_variant,
    _free_gpu,
    _load_and_audit_data,
    _safe_auroc,
    _select_cal_locked_config,
    _strip_raw,
    build_atomic_facts_from_records,
    build_domain_to_rels,
    build_known_ent_neg_cal,
    build_ood_eval_prompts,
    compute_prose_nlls,
    entity_cluster_bootstrap_auroc_diff,
    eval_mixed_bus,
    exact_match_norm,
    greedy_generate_batch,
    load_model_fp32,
    mcnemar_exact_pvalue,
    run_counterfact_slice,
    run_single_wikidata_config,
    write_strict_json,
)

FOUR_FRAMES: Tuple[Tuple[str, str], ...] = tuple(DEFAULT_TRAIN_FRAMES) + tuple(DEFAULT_GREL_EXTRA_FRAMES)


def audit_four_frame_disjointness(snapshot: Dict[str, Any], bench: Dict[str, Any]) -> Dict[str, Any]:
    """Verify exact string disjointness of `TRAIN + GREL_EXTRA` vs CAL, EVAL, WIKI_ALIAS, and Core eval."""
    train_tmpls = {t.strip().lower() for _, t in FOUR_FRAMES}
    cal_tmpls = {t.strip().lower() for _, t in DEFAULT_CAL_FRAMES}
    eval_tmpls = {t.strip().lower() for _, t in DEFAULT_EVAL_FRAMES}
    assert not (train_tmpls & cal_tmpls), f"Template overlap TRAIN/GREL_EXTRA vs CAL: {train_tmpls & cal_tmpls}"
    assert not (train_tmpls & eval_tmpls), f"Template overlap TRAIN/GREL_EXTRA vs EVAL: {train_tmpls & eval_tmpls}"

    # Render all 4-frame prompts on all in_db entities x stored rels and assert 0 prompt overlap
    d2r = build_domain_to_rels(snapshot)
    tr_ps = {
        wrap_qa(t.format(rel=rel_surface(r), ent=e["label"]))
        for e in snapshot["in_db_entities"]
        for r in d2r[e["domain"]]
        for _, t in FOUR_FRAMES
    }
    alias_ps = {str(it["prompt"]) for it in snapshot.get("wiki_alias_items", [])}
    eval_ps = {qp for f in flatten_facts(snapshot["in_db_entities"]) for qp in f["eval_qas"]}
    cal_ps = {qp for f in flatten_facts(snapshot["in_db_entities"]) for qp in f["cal_qas"]}
    f_eval_ps = {it.prompt for it in bench.get("F_eval", [])}
    r_eval_ps = {it.prompt for it in bench.get("R_eval", [])}
    l_eval_ps = {str(x) for x in bench.get("L_eval", [])}

    assert not (tr_ps & eval_ps), "Prompt overlap 4-frame train vs EVAL!"
    assert not (tr_ps & cal_ps), "Prompt overlap 4-frame train vs CAL!"
    assert not (tr_ps & alias_ps), "Prompt overlap 4-frame train vs WIKI_ALIAS!"
    assert not (tr_ps & f_eval_ps), "Prompt overlap 4-frame train vs F_eval!"
    assert not (tr_ps & r_eval_ps), "Prompt overlap 4-frame train vs R_eval!"
    assert not (tr_ps & l_eval_ps), "Prompt overlap 4-frame train vs L_eval!"

    return {
        "all_clean": True,
        "frames": [{"order": o, "template": t} for o, t in FOUR_FRAMES],
        "n_unique_train_prompts": len(tr_ps),
        "checked_against": ["CAL_FRAMES", "EVAL_FRAMES", "WIKI_ALIAS", "F_eval", "R_eval", "L_eval"],
        "syntax_note": (
            "GREL_EXTRA ent_first ('Give {ent}'s {rel}.') shares possessive '{ent}'s {rel}.' structure "
            "with EVAL_FRAMES ent_first ('Tell me {ent}'s {rel}.'), though distinct verb and exact string. "
            "Matched 4f_van (w=0, kl=0) control isolates 4-frame diversity from OOD-silence/Rev-KL."
        ),
    }


def _load_4f_locked(out_dir: Path, w_arg: Optional[float], kl_arg: Optional[float]) -> Tuple[float, float]:
    if w_arg is not None and kl_arg is not None:
        return float(w_arg), float(kl_arg)
    p = out_dir / "exp22_4frame_qwen05b.json"
    if p.exists():
        d = json.loads(p.read_text())
        sel = d.get("cal_locked_selection") or {}
        if "weight_star" in sel and "kl_weight_star" in sel:
            return float(sel["weight_star"]), float(sel["kl_weight_star"])
    return 0.05, 0.0


def run_wiki_cf_4f(
    model, tok, model_id, snapshot, bench, ood_sil_entities, *,
    band_name: str, ood_silence_weight: float, ood_kl_weight: float,
    pool_label: str, rank: int = 4, seed: int = 7, min_steps: int = 450, micro_batch_size: int = 24,
) -> Dict[str, Any]:
    num_layers = len(get_transformer_layers(model))
    db_layers = resolve_depth_bands(model_id, num_layers)[band_name]
    domain_to_rels = build_domain_to_rels(snapshot)
    cf_facts = flatten_facts(snapshot["cf_entities"])
    atomic_cf = build_atomic_facts_from_records(cf_facts, train_frames=FOUR_FRAMES)
    anchor_texts = [str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]]
    ood_sil_p, ood_sil_e = build_ood_silence_prompts(ood_sil_entities, domain_to_rels, frames=FOUR_FRAMES)

    cf_ps = [qp for f in cf_facts for qp in f["eval_qas"]]
    cf_vs = [f["value"] for f in cf_facts for _ in f["eval_qas"]]
    orig_vs = [f["orig_value"] for f in cf_facts for _ in f["eval_qas"]]
    old_facts = flatten_facts(snapshot["old_world_popular"])
    old_ps = [qp for f in old_facts for qp in f["eval_qas"]]
    old_vs = [f["value"] for f in old_facts for _ in f["eval_qas"]]
    ood_ps, _, _, _ = build_ood_eval_prompts(snapshot["ood_entities"], domain_to_rels, DEFAULT_EVAL_FRAMES)
    cal_in_ps = [qp for f in cf_facts for qp in f["cal_qas"]]
    cal_null_ps, _, _, _ = build_ood_eval_prompts(snapshot["cal_null_entities"], domain_to_rels, DEFAULT_CAL_FRAMES)
    kn_neg = build_known_ent_neg_cal(snapshot["cf_entities"], snapshot["cal_neg_relations"], DEFAULT_CAL_FRAMES)

    base_cf = greedy_generate_batch(model, tok, cf_ps)
    base_old = greedy_generate_batch(model, tok, old_ps)
    orig_em_base = float(np.mean([exact_match_norm(p, v) for p, v in zip(base_cf, orig_vs)]))
    old_em_base = float(np.mean([exact_match_norm(p, v) for p, v in zip(base_old, old_vs)]))
    base_l_eval = compute_prose_nlls(model, tok, bench["L_eval"])
    probe_p = wrap_qa("What is the capital of France?")
    import torch
    with torch.no_grad():
        base_probe = model(input_ids=tok.encode(probe_p, return_tensors="pt").to(get_model_device(model))).logits.detach().cpu()

    cart = build_value_masked_kl_mlp_db(
        model, tok, atomic_cf, db_layers=db_layers, anchor_texts=anchor_texts,
        arch="gate_up_down", rank=rank, epochs=24, min_steps=min_steps,
        lr=2.5e-3, kl_weight=3.5, kl_tail_tokens=16, weight_decay=0.0,
        cosine_lr=True, warmup_frac=0.05, batch_size=48, micro_batch_size=micro_batch_size,
        seed=seed,
        ood_silence_prompts=ood_sil_p if (ood_silence_weight > 0 or ood_kl_weight > 0) else None,
        ood_silence_entities=ood_sil_e if (ood_silence_weight > 0 or ood_kl_weight > 0) else None,
        ood_silence_weight=ood_silence_weight, ood_kl_weight=ood_kl_weight,
        ood_kl_direction="reverse", ood_batch_size=8, ood_token_mode="weighted_all",
        store_k_train=False,
    )
    restore_diff = measure_restore_diff(model, tok, probe_p, base_probe)
    assert restore_diff == 0.0
    eg = fit_local_midband_egress(
        model, tok, cart, atomic_cf, cal_null_ps, kn_neg, list(bench["F_cal"]),
        index_free=True, use_composed_rel_write=True, use_log_rel_write=True, batch_size=32,
    )
    sh = build_shard_entry(0, "cf", cart, relations=snapshot["stored_relations"], allow_index_free=True)
    with mount_single_shard(model, sh):
        cf_preds = greedy_generate_batch(model, tok, cf_ps)
        old_preds = greedy_generate_batch(model, tok, old_ps)
        l_eval_u = compute_prose_nlls(model, tok, bench["L_eval"])
    rest_cf = greedy_generate_batch(model, tok, cf_ps)
    orig_em_rest = float(np.mean([exact_match_norm(p, v) for p, v in zip(rest_cf, orig_vs)]))

    lf_ci = extract_local_egress_features(model, tok, cart, cal_in_ps, batch_size=32, use_composed_rel_write=True)
    lf_cf = extract_local_egress_features(model, tok, cart, cf_ps, batch_size=32, use_composed_rel_write=True)
    lf_old = extract_local_egress_features(model, tok, cart, old_ps, batch_size=32, use_composed_rel_write=True)
    lf_ood = extract_local_egress_features(model, tok, cart, ood_ps, batch_size=32, use_composed_rel_write=True)
    _, _, c_ci = eg.predict_from_features(lf_ci)
    p2a_cf, _, c_cf = eg.predict_from_features(lf_cf)
    p2a_old, _, c_old = eg.predict_from_features(lf_old)
    p2a_ood, _, c_ood = eg.predict_from_features(lf_ood)
    tau90 = float(np.quantile(c_ci, 0.10)) if len(c_ci) else 0.5
    old_hits_u = np.array([int(exact_match_norm(p, v)) for p, v in zip(old_preds, old_vs)])
    old_hits_b = np.array([int(exact_match_norm(p, v)) for p, v in zip(base_old, old_vs)])
    old_em_u = float(np.mean(old_hits_u))
    old_em_g = float(np.mean(np.where(c_old < tau90, old_hits_b, old_hits_u)))
    y_old = np.concatenate([np.ones(len(c_cf)), np.zeros(len(c_old))])
    y_ood = np.concatenate([np.ones(len(c_cf)), np.zeros(len(c_ood))])
    out = {
        "model_id": model_id,
        "band": band_name,
        "train_frames_count": 4,
        "pool_label": pool_label,
        "ood_silence_weight": float(ood_silence_weight),
        "ood_kl_weight": float(ood_kl_weight),
        "steps_run": int(cart.metadata["steps_run"]),
        "orig_em_base": round(orig_em_base, 4),
        "orig_em_restored": round(orig_em_rest, 4),
        "restoration_exact": bool(abs(orig_em_rest - orig_em_base) == 0.0 and restore_diff == 0.0),
        "cf_override_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(cf_preds, cf_vs)])), 4),
        "orig_prior_bleed_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(cf_preds, orig_vs)])), 4),
        "old_em_base": round(old_em_base, 4),
        "old_em_ungated": round(old_em_u, 4),
        "old_ret_ungated": (round(old_em_u / old_em_base, 4) if old_em_base > 0 else None),
        "old_em_gated_p90": round(old_em_g, 4),
        "old_ret_gated_p90": (round(old_em_g / old_em_base, 4) if old_em_base > 0 else None),
        "auroc_c1_cf_vs_old": round(_safe_auroc(y_old, np.concatenate([c_cf, c_old])), 4),
        "auroc_p2a_cf_vs_old": round(_safe_auroc(y_old, np.concatenate([p2a_cf, p2a_old])), 4),
        "auroc_c1_cf_vs_ood": round(_safe_auroc(y_ood, np.concatenate([c_cf, c_ood])), 4),
        "auroc_p2a_cf_vs_ood": round(_safe_auroc(y_ood, np.concatenate([p2a_cf, p2a_ood])), 4),
        "ppl_u": round(l_eval_u["ppl"] / max(1e-8, base_l_eval["ppl"]), 5),
        "max_abs_restore_diff": float(restore_diff),
    }
    print(f"  [WIKI_CF 4f] {model_id.split('/')[-1]} {band_name} {pool_label} w={ood_silence_weight} kl={ood_kl_weight} | override={out['cf_override_em']:.3f} bleed={out['orig_prior_bleed_em']:.3f} old_u={old_em_u:.3f} old_g={old_em_g:.3f} (base={old_em_base:.3f}) p2a_old={out['auroc_p2a_cf_vs_old']:.3f}")
    return out


def run_sharding_4f(
    model, tok, model_id, snapshot, bench, ood_sil_entities, *,
    topology: str, ood_silence_weight: float, ood_kl_weight: float,
    rank: int = 2, seed: int = 7, min_steps: int = 450, micro_batch_size: int = 48,
) -> Dict[str, Any]:
    num_layers = len(get_transformer_layers(model))
    db_layers = resolve_depth_bands(model_id, num_layers)["early_mid"]
    domain_to_rels = build_domain_to_rels(snapshot)
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    anchor_texts = [str(x) for x in bench["L_cal"]] + [it.prompt for it in bench["R_cal"]]
    cal_null_ents_lbl = [e["label"] for e in snapshot["cal_null_entities"]]
    cal_null_ps_all, _, _, _ = build_ood_eval_prompts(snapshot["cal_null_entities"], domain_to_rels, DEFAULT_CAL_FRAMES)
    ood_ps, _, _, _ = build_ood_eval_prompts(snapshot["ood_entities"], domain_to_rels, DEFAULT_EVAL_FRAMES)

    in_ents = sorted(snapshot["in_db_entities"], key=lambda e: str(e["qid"]))
    if topology == "S1_disjoint_schema":
        doms = ("cinema", "literature", "institutions")
        shard_ents = [[e for e in in_ents if e["domain"] == d] for d in doms]
        shard_rels = [tuple(domain_to_rels[d]) for d in doms]
    else:
        shard_ents = [[], [], []]
        for dom in ("cinema", "literature", "institutions"):
            d_list = [e for e in in_ents if e["domain"] == dom]
            for i, e in enumerate(d_list):
                shard_ents[i % 3].append(e)
        shard_rels = [tuple(stored_rels), tuple(stored_rels), tuple(stored_rels)]

    d_model = int(model.config.hidden_size)
    jl_mat = make_jl_matrix(d_model, proj_dim=64, seed=7)
    sh_mat = make_simhash_matrix(d_model, num_bits=256, seed=17)

    def _compile(use_sil: bool):
        shards, sf_list, sev_ps, sev_vs, scal_ps = [], [], [], [], []
        for k in range(3):
            recs = flatten_facts(shard_ents[k])
            af = build_atomic_facts_from_records(recs, train_frames=FOUR_FRAMES)
            sf_list.append(af)
            sev_ps.append([qp for r in recs for qp in r["eval_qas"]])
            sev_vs.append([r["value"] for r in recs for _ in r["eval_qas"]])
            scal_ps.append([qp for r in recs for qp in r["cal_qas"]])
            sil_p, sil_e = build_ood_silence_prompts(
                ood_sil_entities, domain_to_rels, frames=FOUR_FRAMES,
                relations_override=shard_rels[k],
            )
            cart = build_value_masked_kl_mlp_db(
                model, tok, af, db_layers=db_layers, anchor_texts=anchor_texts,
                name=f"4f_{topology}_s{k}_{'sil' if use_sil else 'van'}",
                arch="gate_up_down", rank=rank, epochs=24, min_steps=min_steps,
                lr=2.5e-3, kl_weight=3.5, kl_tail_tokens=16, weight_decay=0.0,
                cosine_lr=True, warmup_frac=0.05, batch_size=48, micro_batch_size=micro_batch_size,
                seed=seed + k,
                ood_silence_prompts=sil_p if use_sil else None,
                ood_silence_entities=sil_e if use_sil else None,
                ood_silence_weight=ood_silence_weight if use_sil else 0.0,
                ood_kl_weight=ood_kl_weight if use_sil else 0.0,
                ood_kl_direction="reverse", ood_batch_size=8, ood_token_mode="weighted_all",
                store_k_train=(not use_sil), dedup_k_train_by_entity=True,
            )
            assert int(cart.metadata["steps_run"]) >= min_steps
            g_pre = None
            if topology == "S1_disjoint_schema":
                neg_rels = tuple(r for r in stored_rels if r not in shard_rels[k])
                g_pre = fit_shard_ingress_gate(
                    model, tok, cal_null_ents_lbl, db_layers,
                    pos_relations=shard_rels[k], neg_relations=neg_rels,
                    bench=bench, c_reg=0.05, cal_tpr_target=0.98,
                )
            if use_sil:
                shards.append(build_shard_entry(k, f"s{k}", cart, relations=shard_rels[k], g_rel_pre=g_pre, allow_index_free=True))
            else:
                se = build_shard_entry(
                    k, f"s{k}", cart, relations=shard_rels[k], g_rel_pre=g_pre,
                    jl_mat=jl_mat, simhash_mat=sh_mat, simhash_bits=256,
                )
                se.cartridge.metadata["K_train"] = None
                shards.append(se)
        return shards, sf_list, sev_ps, sev_vs, scal_ps

    shards_van, s_facts, s_ev_ps, s_ev_vs, s_cal_ps = _compile(use_sil=False)
    shards_sil, _, _, _, _ = _compile(use_sil=True)

    # Identical sibling cal_qas negatives for both M2 (K_train) and M3 (index_free) (SHOULD_FIX-5)
    f_cal_items = list(bench["F_cal"])
    kn_neg_all = build_known_ent_neg_cal(in_ents, cal_neg_rels, DEFAULT_CAL_FRAMES)
    for k in range(3):
        sib_cal_ps = [p for j in range(3) if j != k for p in s_cal_ps[j]]
        neg_null_plus_sib = cal_null_ps_all + sib_cal_ps
        shards_sil[k].egress = fit_local_midband_egress(
            model, tok, shards_sil[k].cartridge, s_facts[k], neg_null_plus_sib, kn_neg_all[:120], f_cal_items,
            index_free=True, use_composed_rel_write=True, use_log_rel_write=True, batch_size=32,
        )
        tmp_bv = ShardedCartridgeBank([shards_van[k]], jl_mat=jl_mat, simhash_mat=sh_mat)
        in_p_k = [qp for af in s_facts[k] for qp in af.cal_qa_prompts]
        all_eg_p = in_p_k + neg_null_plus_sib + kn_neg_all[:120] + [it.prompt for it in f_cal_items]
        qc_eg = tmp_bv.extract_query_cache(model, tok, all_eg_p, capture_mlp_base=False)
        sk_jl = tmp_bv.score_shards_ktrain(qc_eg, mode="jl64")["top1_score"]
        shards_van[k].egress = fit_local_midband_egress(
            model, tok, shards_van[k].cartridge, s_facts[k], neg_null_plus_sib, kn_neg_all[:120], f_cal_items,
            index_free=False, use_composed_rel_write=True, external_s_key=sk_jl, batch_size=32,
        )

    bank_van = ShardedCartridgeBank(shards_van, jl_mat=jl_mat, simhash_mat=sh_mat)
    bank_sil = ShardedCartridgeBank(shards_sil, jl_mat=jl_mat, simhash_mat=sh_mat)

    all_ev_ps = [p for lst in s_ev_ps for p in lst]
    all_ev_vs = [v for lst in s_ev_vs for v in lst]
    all_ev_owner = np.array([k for k in range(3) for _ in s_ev_ps[k]], dtype=np.int64)
    all_cal_ps = [p for lst in s_cal_ps for p in lst]
    all_cal_owner = np.array([k for k in range(3) for _ in s_cal_ps[k]], dtype=np.int64)

    base_l_eval = compute_prose_nlls(model, tok, bench["L_eval"])
    import torch
    probe_p = wrap_qa("What is the capital of France?")
    with torch.no_grad():
        base_probe = model(input_ids=tok.encode(probe_p, return_tensors="pt").to(get_model_device(model))).logits.detach().cpu()

    oracle_van, oracle_sil = [], []
    sp_van, sp_sil = {}, {}
    for k in range(3):
        with mount_single_shard(model, shards_van[k]):
            sp_van[k] = greedy_generate_batch(model, tok, all_ev_ps, batch_size=96)
        with mount_single_shard(model, shards_sil[k]):
            sp_sil[k] = greedy_generate_batch(model, tok, all_ev_ps, batch_size=96)
    for i in range(len(all_ev_ps)):
        ow = int(all_ev_owner[i])
        oracle_van.append(exact_match_norm(sp_van[ow][i], all_ev_vs[i]))
        oracle_sil.append(exact_match_norm(sp_sil[ow][i], all_ev_vs[i]))

    with mount_additive_sum(model, shards_van):
        add_van_p = greedy_generate_batch(model, tok, all_ev_ps, batch_size=96)
        add_van_nll = compute_prose_nlls(model, tok, bench["L_eval"])
    with mount_additive_sum(model, shards_sil):
        add_sil_p = greedy_generate_batch(model, tok, all_ev_ps, batch_size=96)
        add_sil_nll = compute_prose_nlls(model, tok, bench["L_eval"])

    qc_ci = bank_sil.extract_query_cache(model, tok, all_cal_ps, capture_mlp_base=True, batch_size=32)
    qc_co = bank_sil.extract_query_cache(model, tok, cal_null_ps_all, capture_mlp_base=True, batch_size=32)
    qc_ev = bank_sil.extract_query_cache(model, tok, all_ev_ps, capture_mlp_base=True, batch_size=32)
    qc_ood = bank_sil.extract_query_cache(model, tok, ood_ps, capture_mlp_base=True, batch_size=32)

    def _ev_r(bank: ShardedCartridgeBank, mode: str, s_preds: Dict[int, List[str]], allow_top2: bool) -> Dict[str, Any]:
        is_rw = mode.startswith("rel_write")
        if is_rw:
            sc_ci = bank.score_shards_rel_write(model, qc_ci, mode=mode)["scores"]
            sc_co = bank.score_shards_rel_write(model, qc_co, mode=mode)["top1_score"]
        else:
            sc_ci = bank.score_shards_ktrain(qc_ci, mode=mode)["scores"]
            sc_co = bank.score_shards_ktrain(qc_co, mode=mode)["top1_score"]
        own_ci = sc_ci[np.arange(len(all_cal_ps)), all_cal_owner]
        tau_info = calibrate_tau_shard(own_ci, sc_co, target_tpr=0.95)
        tau_s = float(tau_info["tau_shard"])
        fb_ev = bank.route_with_egress_fallback(model, tok, qc_ev, mode=mode, tau_shard=tau_s, allow_top2_fallback=allow_top2, batch_size=32)
        fb_ood = bank.route_with_egress_fallback(model, tok, qc_ood, mode=mode, tau_shard=tau_s, allow_top2_fallback=allow_top2, batch_size=32)
        top1_acc = float(np.mean(fb_ev["routing"]["top1_idx"] == all_ev_owner))
        fh = fb_ev["final_hit"]
        fs = fb_ev["final_shard_idx"]
        return {
            "mode": mode,
            "allow_top2_fallback": allow_top2,
            "index_kb": 0.0 if is_rw else bank.total_ktrain_kb(mode, include_mean=True),
            "tau_shard": tau_info["tau_shard"],
            "cal_tpr": tau_info["cal_tpr"],
            "cal_tnr": tau_info["cal_tnr"],
            "top1_routing_acc": round(top1_acc, 4),
            "top2_fallback_rate": round(float(np.mean(fb_ev["top2_used"])), 4),
            "final_correct_shard_hit_rate": round(float(np.mean((fs == all_ev_owner) & fh)), 4),
            "cross_shard_bleed": round(float(np.mean((fs != all_ev_owner) & fh)), 4),
            "eval_em_gated": round(float(np.mean([int(fh[i] and fs[i] >= 0 and exact_match_norm(s_preds[int(fs[i])][i], all_ev_vs[i])) for i in range(len(all_ev_ps))])), 4),
            "ood_tau_reject_rate": round(float(np.mean(~fb_ood["routing"]["accepted"])), 4),
            "ood_abstain_rate": round(float(np.mean(~fb_ood["final_hit"])), 4),
            "scan_ms_per_query": round(float(fb_ev["routing"]["scan_ms_per_query"]), 3),
            "ms_per_query": round(float(fb_ev["ms_per_query"]), 3),
        }

    routers = {
        "M2a_jl64_top1": _ev_r(bank_van, "jl64", sp_van, False),
        "M2a_jl64_top2": _ev_r(bank_van, "jl64", sp_van, True),
        "M2b_simhash_1L_top1": _ev_r(bank_van, "simhash_1layer_256bit", sp_van, False),
        "M2b_simhash_1L_top2": _ev_r(bank_van, "simhash_1layer_256bit", sp_van, True),
        "M3a_rw_delta_a_top1": _ev_r(bank_sil, "rel_write_delta_a", sp_sil, False),
        "M3a_rw_delta_a_top2": _ev_r(bank_sil, "rel_write_delta_a", sp_sil, True),
        "M3b_rw_first_layer_top1": _ev_r(bank_sil, "rel_write_first_layer", sp_sil, False),
        "M3b_rw_first_layer_top2": _ev_r(bank_sil, "rel_write_first_layer", sp_sil, True),
    }
    if topology == "S1_disjoint_schema":
        g_ev = bank_sil.route_g_rel_disjoint(qc_ev)
        g_ood = bank_sil.route_g_rel_disjoint(qc_ood)
        routers["M3c_g_rel_disjoint_top1"] = {
            "mode": "g_rel_disjoint",
            "index_kb": 0.0,
            "g_rel_kb": round(float(sum((s.g_rel_pre.size_bytes_fp16 if s.g_rel_pre else 0) for s in shards_sil)) / 1024.0, 2),
            "top1_routing_acc": round(float(np.mean(g_ev["top1_idx"] == all_ev_owner)), 4),
            "ood_g_rel_reject_rate": round(float(np.mean(~g_ood["accepted"])), 4),
        }

    restore_diff = measure_restore_diff(model, tok, probe_p, base_probe)
    assert restore_diff == 0.0
    out = {
        "topology": topology,
        "train_frames_count": 4,
        "model_id": model_id,
        "rank": int(rank),
        "seed": int(seed),
        "ood_silence_weight": float(ood_silence_weight),
        "ood_kl_weight": float(ood_kl_weight),
        "oracle_em_vanilla": round(float(np.mean(oracle_van)), 4),
        "oracle_em_ood_silence": round(float(np.mean(oracle_sil)), 4),
        "M1a_additive_sum_vanilla": {
            "eval_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(add_van_p, all_ev_vs)])), 4),
            "ppl_u": round(add_van_nll["ppl"] / max(1e-8, base_l_eval["ppl"]), 5),
        },
        "M1b_additive_sum_ood_silence": {
            "eval_em": round(float(np.mean([exact_match_norm(p, v) for p, v in zip(add_sil_p, all_ev_vs)])), 4),
            "ppl_u": round(add_sil_nll["ppl"] / max(1e-8, base_l_eval["ppl"]), 5),
        },
        "routers": routers,
        "max_abs_restore_diff": float(restore_diff),
    }
    print(
        f"  [Sharding 4f {topology}] add_van={out['M1a_additive_sum_vanilla']['eval_em']:.3f} add_sil={out['M1b_additive_sum_ood_silence']['eval_em']:.3f} | "
        f"jl64={routers['M2a_jl64_top1']['top1_routing_acc']:.3f} sh={routers['M2b_simhash_1L_top1']['top1_routing_acc']:.3f} "
        f"rwL0={routers['M3b_rw_first_layer_top1']['top1_routing_acc']:.3f} rwL0_ood={routers['M3b_rw_first_layer_top1']['ood_abstain_rate']:.3f}"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("4f_05b", "4f_15b", "4f_cf", "4f_shard", "4f_llama"), required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--weight-star", type=float, default=None)
    ap.add_argument("--kl-weight-star", type=float, default=None)
    args = ap.parse_args()

    snapshot, lt_pool, fam_pool, bench = _load_and_audit_data()
    tmpl_audit = audit_four_frame_disjointness(snapshot, bench)
    print("[4f template audit ok]", tmpl_audit["n_unique_train_prompts"], "unique 4f train prompts")
    ood_sil_lt = lt_pool["ood_silence_entities"]
    ood_sil_fam = fam_pool["ood_silence_entities"]

    if args.stage == "4f_05b":
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        out_path = args.out_dir / "exp22_4frame_qwen05b.json"
        model, tok = load_model_fp32(model_id)
        bc: Dict[str, Any] = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])

        runs: List[Dict[str, Any]] = []
        raw_map: Dict[str, Dict[str, Any]] = {}

        def _ckpt(extra: Optional[Dict[str, Any]] = None) -> None:
            pl: Dict[str, Any] = {
                "stage": "4f_05b",
                "model_id": model_id,
                "template_disjointness_audit": tmpl_audit,
                "runs": runs,
            }
            if extra:
                pl.update(extra)
            write_strict_json(out_path, pl)

        # Matched 4-frame sweep (seed=7, early_mid r=4)
        grid = [
            ("4f_van_em_r4_s7", 0.0, 0.0),
            ("4f_w0.05_kl0_s7", 0.05, 0.0),
            ("4f_w0.15_kl0_s7", 0.15, 0.0),
            ("4f_w0.25_kl0_s7", 0.25, 0.0),
            ("4f_w0.0_kl0.25_rev_s7", 0.0, 0.25),
            ("4f_w0.05_kl0.25_rev_s7", 0.05, 0.25),
            ("4f_w0.15_kl0.25_rev_s7", 0.15, 0.25),
        ]
        cands = []
        for tag, w, klw in grid:
            r = run_single_wikidata_config(
                model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
                band_name="early_mid", rank=4, seed=7,
                ood_silence_weight=w, ood_kl_weight=klw, ood_kl_direction="reverse",
                train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em,
                micro_batch_size=48, tag=tag, keep_raw_arrays=True,
            )
            runs.append(_strip_raw(r))
            raw_map[tag] = r["_raw"]
            if w > 0 or klw > 0:
                cands.append(_strip_raw(r))
            _ckpt()

        r_van = runs[0]
        w_star, kl_star, lock_info = _select_cal_locked_config(cands, r_van["cal_selection"]["cal_em"])
        lock_info["n_candidates_considered"] = len(cands)
        lock_info["n_candidates_meeting_cal_em_guardrail"] = sum(
            1 for r in cands if r["cal_selection"]["cal_em"] >= r_van["cal_selection"]["cal_em"] - 0.025
        )
        print(f"[4F CAL-LOCKED] weight*={w_star} kl_weight*={kl_star} ({lock_info['selected_tag']})")
        _ckpt({"cal_locked_selection": lock_info})

        # 2-seed confirmation (s=42) on 4f_van & 4f_star
        rv42 = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=42, ood_silence_weight=0.0, ood_kl_weight=0.0,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=48, tag="4f_van_em_r4_s42",
        )
        rs42 = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=42, ood_silence_weight=w_star, ood_kl_weight=kl_star,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=48, tag="4f_star_em_r4_s42",
        )
        runs.extend([rv42, rs42])
        _ckpt({"cal_locked_selection": lock_info})

        # r=2 stress test
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=2, seed=7, ood_silence_weight=0.0, ood_kl_weight=0.0,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=48, tag="4f_van_em_r2_s7",
        ))
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=2, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=48, tag="4f_star_em_r2_s7",
        ))
        _ckpt({"cal_locked_selection": lock_info})

        # late_mid depth-band control
        db_lm = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["late_mid"]
        g_prose_lm = _fit_g_rel_variant(model, tok, snapshot, bench, db_lm, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="late_mid", rank=4, seed=7, ood_silence_weight=0.0, ood_kl_weight=0.0,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_lm, micro_batch_size=48, tag="4f_van_lm_r4_s7",
        ))
        runs.append(run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="late_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_lm, micro_batch_size=48, tag="4f_star_lm_r4_s7",
        ))

        van_raw = raw_map["4f_van_em_r4_s7"]
        star_raw = raw_map[lock_info["selected_tag"]]
        star_s7 = next(r for r in cands if r["tag"] == lock_info["selected_tag"])
        mb_van = eval_mixed_bus(model, tok, snapshot, g_prose_em, van_raw["cart_if"], van_raw["eg_if"], mode_name="4f_vanilla_index_free")
        mb_sil = eval_mixed_bus(model, tok, snapshot, g_prose_em, star_raw["cart_if"], star_raw["eg_if"], mode_name="4f_star_index_free")
        stats_s7 = {
            "mcnemar_eval_em_star_vs_4f_van": mcnemar_exact_pvalue(van_raw["eval_hits"], star_raw["eval_hits"]),
            "mcnemar_alias_em_star_vs_4f_van": mcnemar_exact_pvalue(van_raw["alias_hits"], star_raw["alias_hits"]),
            "boot_c1_ood_star_vs_4f_van": entity_cluster_bootstrap_auroc_diff(
                star_raw["c1_in"], van_raw["c1_in"], star_raw["eval_ents"],
                star_raw["c1_ood"], van_raw["c1_ood"], star_raw["ood_ents"],
            ),
            "boot_p2a_ood_star_vs_4f_van": entity_cluster_bootstrap_auroc_diff(
                star_raw["p2a_in"], van_raw["p2a_in"], star_raw["eval_ents"],
                star_raw["p2a_ood"], van_raw["p2a_ood"], star_raw["ood_ents"],
            ),
            "boot_c1_ood_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                star_raw["c1_in"], van_raw["jl64_in"], star_raw["eval_ents"],
                star_raw["c1_ood"], van_raw["jl64_ood"], star_raw["ood_ents"],
            ),
            "boot_c1_pooled54_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                star_raw["c1_in"], van_raw["jl64_in"], star_raw["eval_ents"],
                np.concatenate([star_raw["c1_ood"], star_raw["c1_old"]]),
                np.concatenate([van_raw["jl64_ood"], van_raw["jl64_old"]]),
                list(star_raw["ood_ents"]) + list(star_raw["old_ents"]),
            ),
        }
        _ckpt({
            "cal_locked_selection": lock_info,
            "multiseed_4f_vanilla": _aggregate_seeds([r_van, rv42]),
            "multiseed_4f_star": _aggregate_seeds([star_s7, rs42]),
            "stats_seed7": stats_s7,
            "wiki_mixed_bus": {"4f_vanilla_index_free": mb_van, "4f_star_index_free": mb_sil},
        })
        del model, tok
        _free_gpu()
        return

    if args.stage == "4f_15b":
        w_star, kl_star = _load_4f_locked(args.out_dir, args.weight_star, args.kl_weight_star)
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        out_path = args.out_dir / "exp22_4frame_qwen15b.json"
        model, tok = load_model_fp32(model_id)
        bc = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        g_leg_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="legacy", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        runs = []

        def _ckpt15(extra: Optional[Dict[str, Any]] = None) -> None:
            pl: Dict[str, Any] = {
                "stage": "4f_15b",
                "model_id": model_id,
                "template_disjointness_audit": tmpl_audit,
                "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
                "runs": runs,
            }
            if extra:
                pl.update(extra)
            write_strict_json(out_path, pl)

        rv = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0, ood_kl_weight=0.0,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, g_rel_legacy=g_leg_em, eval_g_rel_both=True,
            micro_batch_size=16, tag="15b_4f_van_em_r4_s7", keep_raw_arrays=True,
        )
        runs.append(_strip_raw(rv))
        _ckpt15()
        rs = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em,
            micro_batch_size=16, tag="15b_4f_star_em_r4_s7", keep_raw_arrays=True,
        )
        runs.append(_strip_raw(rs))
        _ckpt15()

        # Post-hoc sensitivity: pure Rev-KL (w=0.0, kl=0.25) on 1.5B (tagged post_hoc_sensitivity=True)
        rk = run_single_wikidata_config(
            model, tok, model_id, snapshot, bench, ood_sil_lt, bc,
            band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0, ood_kl_weight=0.25,
            train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em,
            micro_batch_size=16, tag="15b_4f_revkl_only_em_r4_s7",
            post_hoc_sensitivity=True, keep_raw_arrays=True,
        )
        runs.append(_strip_raw(rk))
        _ckpt15()

        mb_van = eval_mixed_bus(model, tok, snapshot, g_prose_em, rv["_raw"]["cart_if"], rv["_raw"]["eg_if"], mode_name="15b_4f_vanilla_index_free")
        mb_sil = eval_mixed_bus(model, tok, snapshot, g_prose_em, rs["_raw"]["cart_if"], rs["_raw"]["eg_if"], mode_name="15b_4f_star_index_free")
        mb_rk = eval_mixed_bus(model, tok, snapshot, g_prose_em, rk["_raw"]["cart_if"], rk["_raw"]["eg_if"], mode_name="15b_4f_revkl_only_index_free")
        stats_s7 = {
            "mcnemar_eval_em_star_vs_van": mcnemar_exact_pvalue(rv["_raw"]["eval_hits"], rs["_raw"]["eval_hits"]),
            "mcnemar_alias_em_star_vs_van": mcnemar_exact_pvalue(rv["_raw"]["alias_hits"], rs["_raw"]["alias_hits"]),
            "mcnemar_eval_em_revkl_vs_van": mcnemar_exact_pvalue(rv["_raw"]["eval_hits"], rk["_raw"]["eval_hits"]),
            "mcnemar_alias_em_revkl_vs_van": mcnemar_exact_pvalue(rv["_raw"]["alias_hits"], rk["_raw"]["alias_hits"]),
            "boot_c1_ood_star_vs_van": entity_cluster_bootstrap_auroc_diff(
                rs["_raw"]["c1_in"], rv["_raw"]["c1_in"], rs["_raw"]["eval_ents"],
                rs["_raw"]["c1_ood"], rv["_raw"]["c1_ood"], rs["_raw"]["ood_ents"],
            ),
            "boot_c1_ood_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                rs["_raw"]["c1_in"], rv["_raw"]["jl64_in"], rs["_raw"]["eval_ents"],
                rs["_raw"]["c1_ood"], rv["_raw"]["jl64_ood"], rs["_raw"]["ood_ents"],
            ),
            "boot_c1_pooled54_star_vs_jl64": entity_cluster_bootstrap_auroc_diff(
                rs["_raw"]["c1_in"], rv["_raw"]["jl64_in"], rs["_raw"]["eval_ents"],
                np.concatenate([rs["_raw"]["c1_ood"], rs["_raw"]["c1_old"]]),
                np.concatenate([rv["_raw"]["jl64_ood"], rv["_raw"]["jl64_old"]]),
                list(rs["_raw"]["ood_ents"]) + list(rs["_raw"]["old_ents"]),
            ),
        }
        _ckpt15({
            "stats_seed7": stats_s7,
            "wiki_mixed_bus": {
                "15b_4f_vanilla_index_free": mb_van,
                "15b_4f_star_index_free": mb_sil,
                "15b_4f_revkl_only_index_free": mb_rk,
            },
        })
        del model, tok
        _free_gpu()
        return

    if args.stage == "4f_cf":
        w_star, kl_star = _load_4f_locked(args.out_dir, args.weight_star, args.kl_weight_star)
        out_path = args.out_dir / "exp22_4frame_prior_interference.json"
        pop_matched_pool = list(ood_sil_fam[:24]) + list(ood_sil_lt[:24])
        wiki_cf_runs: List[Dict[str, Any]] = []
        cf_runs: List[Dict[str, Any]] = []

        def _ckpt_cf() -> None:
            write_strict_json(out_path, {
                "stage": "4f_cf",
                "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
                "wiki_cf_runs": wiki_cf_runs,
                "counterfact_runs": cf_runs,
            })

        for mid, mb in (("Qwen/Qwen2.5-0.5B-Instruct", 48), ("Qwen/Qwen2.5-1.5B-Instruct", 16)):
            model, tok = load_model_fp32(mid)
            for band in ("early_mid", "deep_late"):
                wiki_cf_runs.append(run_wiki_cf_4f(model, tok, mid, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.0, pool_label="vanilla", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_4f(model, tok, mid, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=w_star, ood_kl_weight=kl_star, pool_label="long_tail_transfer", micro_batch_size=mb))
                wiki_cf_runs.append(run_wiki_cf_4f(model, tok, mid, snapshot, bench, pop_matched_pool, band_name=band, ood_silence_weight=w_star, ood_kl_weight=kl_star, pool_label="pop_matched_24fam_24lt", micro_batch_size=mb))
                _ckpt_cf()
            if mid == "Qwen/Qwen2.5-1.5B-Instruct":
                cf_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=0.0, ood_kl_weight=0.0))
                _ckpt_cf()
                cf_runs.append(run_counterfact_slice(model, tok, mid, bench, ood_silence_weight=w_star, ood_kl_weight=kl_star))
                _ckpt_cf()
            del model, tok
            _free_gpu()
        return

    if args.stage == "4f_shard":
        w_star, kl_star = _load_4f_locked(args.out_dir, args.weight_star, args.kl_weight_star)
        out_path = args.out_dir / "exp22_4frame_sharding.json"
        model_id = "Qwen/Qwen2.5-0.5B-Instruct"
        model, tok = load_model_fp32(model_id)
        sh_runs = []
        for topo in ("S1_disjoint_schema", "S2_same_schema"):
            sh_runs.append(run_sharding_4f(
                model, tok, model_id, snapshot, bench, ood_sil_lt,
                topology=topo, ood_silence_weight=w_star, ood_kl_weight=kl_star,
                rank=2, seed=7, min_steps=450, micro_batch_size=48,
            ))
            write_strict_json(out_path, {
                "stage": "4f_shard",
                "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
                "sharding_runs": sh_runs,
            })
        del model, tok
        _free_gpu()
        return

    if args.stage == "4f_llama":
        w_star, kl_star = _load_4f_locked(args.out_dir, args.weight_star, args.kl_weight_star)
        model_id = "unsloth/Llama-3.2-1B-Instruct"
        out_path = args.out_dir / "exp22_4frame_llama1b.json"
        model, tok = load_model_fp32(model_id)
        bc = {}
        db_em = resolve_depth_bands(model_id, len(get_transformer_layers(model)))["early_mid"]
        g_prose_em = _fit_g_rel_variant(model, tok, snapshot, bench, db_em, variant="prose_calibrated", stored_rels=snapshot["stored_relations"], cal_neg_rels=snapshot["cal_neg_relations"])
        runs = [
            run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="early_mid", rank=4, seed=7, ood_silence_weight=0.0, ood_kl_weight=0.0, train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=16, tag="llama1b_4f_van_em_r4_s7"),
            run_single_wikidata_config(model, tok, model_id, snapshot, bench, ood_sil_lt, bc, band_name="early_mid", rank=4, seed=7, ood_silence_weight=w_star, ood_kl_weight=kl_star, train_frames=FOUR_FRAMES, g_rel_prose=g_prose_em, micro_batch_size=16, tag="llama1b_4f_star_em_r4_s7"),
        ]
        pop_matched_pool = list(ood_sil_fam[:24]) + list(ood_sil_lt[:24])
        cf_runs = []
        for band in ("early_mid", "deep_late"):
            cf_runs.append(run_wiki_cf_4f(model, tok, model_id, snapshot, bench, ood_sil_lt, band_name=band, ood_silence_weight=0.0, ood_kl_weight=0.0, pool_label="vanilla", micro_batch_size=16))
            cf_runs.append(run_wiki_cf_4f(model, tok, model_id, snapshot, bench, pop_matched_pool, band_name=band, ood_silence_weight=w_star, ood_kl_weight=kl_star, pool_label="pop_matched_24fam_24lt", micro_batch_size=16))
        write_strict_json(out_path, {
            "stage": "4f_llama",
            "model_id": model_id,
            "transferred_frozen_config": {"weight_star": w_star, "kl_weight_star": kl_star},
            "runs": runs,
            "wiki_cf_runs": cf_runs,
        })
        del model, tok
        _free_gpu()


if __name__ == "__main__":
    main()
