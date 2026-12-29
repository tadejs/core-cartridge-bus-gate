#!/usr/bin/env python3
"""Phase 3 of CCBG Experiment 21: Decoupled Multi-Shard Backplane Upgrade (`ccbg/sharding.py`).

Evaluates real-Wikidata multi-cartridge sharded routing across `Qwen2.5-0.5B-Instruct` and
`Qwen2.5-1.5B-Instruct` on two tracks:
  - Track 3A (`K=3` domain-disjoint shards, 120 facts/shard, 60 entities/shard):
      * Shard 0 (`cinema`):       `director`, `composer`
      * Shard 1 (`literature`):   `author`, `publisher`
      * Shard 2 (`institutions`): `headquarters`, `founder`
  - Track 3B (`K=6` overlapping-schema shards, 60 facts/shard, 30 entities/shard, all 6 relations)

Compares 4 backplanes across `fp32`, `jl64`, and `sign_1bit`:
  1. `Pinned-Early`                (cartridges + keys + g_rel at `early_mid`)
  2. `Pinned-Late-Stock`           (cartridges + keys + g_rel at `late_mid`, `exp19` all_tok mean-centered)
  3. `Pinned-Late-Upgraded`        (cartridges + keys + g_rel at `late_mid`, `content_mask + ABTT-3`)
  4. `Decoupled-TapGate-Backplane` (cartridges at `late_mid`, shared early `l_key` keys w/ `ABTT-3+cm`,
                                    late `l_rel` per-shard `g_rel`, strictly 1-pass `max(l_key, l_rel) <= min(L_write)`)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import build_all_benchmarks, wrap_qa  # noqa: E402
from ccbg.env import get_model_device, get_transformer_layers  # noqa: E402
from ccbg.operators import DBCartridge  # noqa: E402
from ccbg.sharding import (  # noqa: E402
    ShardedCartridgeBank,
    build_shard_entry,
    calibrate_tau_shard,
    fit_shard_ingress_gate,
    make_jl_matrix,
    measure_restore_diff,
    mount_single_shard,
)
from ccbg.tap_gate import (  # noqa: E402
    ABTTNormalizer,
    _rel_surface,
    _safe_auroc,
    build_disjoint_cal_folds,
    fit_layer_rel_probe,
    get_mlp_u_hook_module,
)
from scripts.run_exp17_wikidata_compression import (  # noqa: E402
    MLPCartridgePatch,
    _build_null_prompts,
    flatten_facts,
    normalize_answer,
    resolve_depth_bands,
)
from scripts.run_exp21_phase1_atlas import _count_bad_finite, _load_model_exp21, _model_tag  # noqa: E402
from scripts.run_exp21_phase2_tap_gates import (  # noqa: E402
    _batched_greedy_generate_dispatch,
    _extract_full_mlp_u_bank,
    _make_kl_cache,
    _patch_to_cartridge_fp16,
    _per_passage_nll_and_toks,
    _tag_alias_last_tok,
    _train_cartridge_dispatch,
)

DOMAIN_RELS: Dict[str, Tuple[str, str]] = {
    "cinema": ("director", "composer"),
    "literature": ("author", "publisher"),
    "institutions": ("headquarters", "founder"),
}
SHARD_MODES: Tuple[str, ...] = ("fp32", "jl64", "sign_1bit")


def _compile_or_load_shard_cartridge(
    model: nn.Module,
    tok: Any,
    model_id: str,
    shard_tag: str,
    band_name: str,
    write_layers: Sequence[int],
    facts: Sequence[Dict[str, Any]],
    snapshot: Dict[str, Any],
    kl_cache: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    cache_dir: Path,
    *,
    smoke: bool = False,
    seed: int = 7,
) -> DBCartridge:
    mtag = _model_tag(model_id)
    c_path = cache_dir / "shards" / f"{mtag}_{shard_tag}_{band_name}_s{seed}.pt"
    c_path.parent.mkdir(parents=True, exist_ok=True)
    if c_path.exists() and not smoke:
        blob = torch.load(c_path, map_location="cpu", weights_only=False)
        proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
        for (li, pr), t16 in blob["deltas"].items():
            proj_deltas.setdefault(int(li), {})[str(pr)] = t16.float()
        deltas = {li: pm["down_proj"] for li, pm in proj_deltas.items()}
        print(f"  [shard cache HIT] {c_path.name}", flush=True)
        return DBCartridge(name=shard_tag, method="exp21_shard", layers=sorted(proj_deltas), deltas=deltas, proj_deltas=proj_deltas, metadata=dict(blob["meta"]))

    use_facts = list(facts)[: (8 if smoke else len(facts))]
    epochs, min_steps = (2, 3) if smoke else (20, 250)
    batch_sz = 8 if smoke else 32
    null_prompts = _build_null_prompts(snapshot, use_facts)
    patch = MLPCartridgePatch(model, list(write_layers), arch="gate_up_down", rank=4, seed=int(seed))
    print(f"  [shard compile] {mtag}/{shard_tag} ({band_name} {list(write_layers)}, n_facts={len(use_facts)}) ...", flush=True)
    tr = _train_cartridge_dispatch(
        model, tok, patch, use_facts,
        kl_cache=kl_cache[: (4 if smoke else len(kl_cache))],
        null_prompts=null_prompts,
        batch_size=batch_sz, micro_batch_size=batch_sz,
        epochs=epochs, min_steps=min_steps,
        lr=2.5e-3, kl_weight=3.0, null_act_weight=0.06, seed=int(seed),
    )
    cart, raw_fp16 = _patch_to_cartridge_fp16(patch, shard_tag)
    meta = {"arch": "gate_up_down", "key_space": "mlp_u", "rank": 4, "n_params_lowrank": patch.n_params, "train_stats": tr}
    cart.metadata.update(meta)
    del patch
    if not smoke:
        torch.save({"deltas": raw_fp16, "meta": meta}, c_path)
    return cart


@torch.no_grad()
def _extract_entity_keys_mlp_u(
    model: nn.Module,
    tok: Any,
    entities: Sequence[Dict[str, Any]],
    snapshot: Dict[str, Any],
    layers: Sequence[int],
    *,
    batch_size: int = 16,
) -> Dict[int, np.ndarray]:
    """Extract canonical `(N_ent, d)` entity keys at `fit_frames[0]` for requested `layers`."""
    f0 = snapshot["templates"]["train_frames"][0]["template"]
    prompts = [wrap_qa(f0.format(rel=_rel_surface(e["facts"][0]["relation"]), ent=e["label"])) for e in entities]
    labels = [str(e["label"]) for e in entities]
    bank = _extract_full_mlp_u_bank(model, tok, prompts, entities=labels, batch_size=batch_size)
    return {int(li): bank["ent_pos"][int(li)] for li in layers}


def _select_decoupled_taps_on_cal(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    folds: Dict[str, Any],
    write_layers: Sequence[int],
    *,
    smoke: bool = False,
) -> Tuple[int, int, str, Dict[int, ABTTNormalizer]]:
    """Select `(l_key*, l_rel*, pool_mode*)` strictly on `CAL` within `C_pre(L_write)`."""
    l0 = min(int(li) for li in write_layers)
    c_pre = list(range(l0 + 1))
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    fit_frames = [f["template"] for f in snapshot["templates"]["train_frames"]]
    cal_frames = [f["template"] for f in snapshot["templates"]["cal_frames"]]

    def _mk(fi: int, frames: Sequence[str]) -> Tuple[List[str], np.ndarray]:
        ps, ys = [], []
        ents = folds["cal_null_folds"][fi][: (4 if smoke else 12)]
        for e in ents:
            for r in stored_rels:
                for tmpl in frames:
                    ps.append(wrap_qa(tmpl.format(rel=_rel_surface(r), ent=e["label"])))
                    ys.append(1)
            for r in cal_neg_rels[:3]:
                ps.append(wrap_qa(frames[0].format(rel=_rel_surface(r), ent=e["label"])))
                ys.append(0)
        for it in folds["F_cal_folds"][fi][: (3 if smoke else 8)]:
            ps.append(it.prompt); ys.append(0)
        for it in folds["R_cal_folds"][fi][: (3 if smoke else 8)]:
            ps.append(it.prompt); ys.append(0)
        return ps, np.asarray(ys, dtype=np.float32)

    p_f, y_f = _mk(0, fit_frames)
    p_o, y_o = _mk(1, cal_frames)
    b_f = _extract_full_mlp_u_bank(model, tok, p_f, batch_size=16, capture_bg_max=1024, seed=7)
    b_o = _extract_full_mlp_u_bank(model, tok, p_o, batch_size=16)

    # CAL_NULL self-alias pairs to pick l_key*
    cn_al = folds["cal_null_alias_pairs"][: (8 if smoke else 48)]
    b_cc = _extract_full_mlp_u_bank(model, tok, [x["canon_prompt"] for x in cn_al], entities=[x["entity"] for x in cn_al], batch_size=16)
    b_ca = _extract_full_mlp_u_bank(model, tok, [x["alias_prompt"] for x in cn_al], entities=[x["alias"] for x in cn_al], batch_size=16)

    all_layer_indices = list(range(len(get_transformer_layers(model))))
    abtts = {li: ABTTNormalizer.fit(b_f["bg_tokens"][li], rank_r=3) for li in all_layer_indices}
    best_k, best_k_sc = c_pre[0], -1e9
    for li in c_pre:
        u_c = abtts[li].transform_np(b_cc["ent_pos"][li], normalize=True)
        u_a = abtts[li].transform_np(b_ca["ent_pos"][li], normalize=True)
        pos_s = (u_c * u_a).sum(axis=-1)
        neg_s = (u_c * np.roll(u_a, 1, axis=0)).sum(axis=-1)
        sc = _safe_auroc(np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))]), np.concatenate([pos_s, neg_s]))
        # Favor earlier layers with low anisotropy when close
        if sc > best_k_sc + 0.005:
            best_k_sc = sc
            best_k = li

    best_r, best_pm, best_r_sc = l0, "last", -1e9
    for li in c_pre:
        for pm in ("last", "mean"):
            prb = fit_layer_rel_probe(b_f[pm][li], y_f, li, c_reg=0.05, pool_mode=pm, seed=7)
            go = prb.predict_norm_logits(b_o[pm][li])
            gf = prb.predict_norm_logits(b_f[pm][li][y_f > 0.5])
            dz = abs(float(gf.mean()) - float(go[y_o > 0.5].mean()))
            sc = _safe_auroc(y_o, go) - 0.02 * dz
            if sc > best_r_sc:
                best_r_sc = sc
                best_r, best_pm = li, pm
    return int(best_k), int(best_r), str(best_pm), abtts


def _eval_backplane(
    model: nn.Module,
    tok: Any,
    bank: ShardedCartridgeBank,
    shard_entities: Sequence[Sequence[Dict[str, Any]]],
    shard_rels: Sequence[Sequence[str]],
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    folds: Dict[str, Any],
    *,
    overlapping_schema: bool,
    use_decoupled: bool,
    use_content_mask: bool,
    use_g_rel_chip_select: bool,
    rel_tap_space: str,
    rel_pool_mode: str,
    baseline_logits: torch.Tensor,
    probe_prompt: str,
    smoke: bool = False,
    pred_cache: Optional[Dict[Any, Any]] = None,
) -> Dict[str, Any]:
    # Build IN_DB, Alias, OOD, Pool5, Prose evaluation pools + CAL_IN/CAL_OOD for tau_shard
    eval_prompts, eval_true_shard, eval_vals = [], [], []
    eval_frames = [f["template"] for f in snapshot["templates"]["eval_frames"]]
    for si, ents in enumerate(shard_entities):
        sub_e = list(ents)[: (4 if smoke else len(ents))]
        for e in sub_e:
            f0 = e["facts"][0]
            eval_prompts.append(wrap_qa(eval_frames[0].format(rel=_rel_surface(f0["relation"]), ent=e["label"])))
            eval_true_shard.append(si)
            eval_vals.append(f0["value"])

    # Aliases matching entities in shards
    al_tagged = _tag_alias_last_tok(tok, snapshot["wiki_alias_items"])
    qid_to_shard = {e["qid"]: si for si, ents in enumerate(shard_entities) for e in ents}
    al_items = [a for a in al_tagged if a["qid"] in qid_to_shard][: (6 if smoke else 60)]
    al_prompts = [a["prompt"] for a in al_items]
    al_true_shard = [qid_to_shard[a["qid"]] for a in al_items]
    al_vals = [a["value"] for a in al_items]

    ood_prompts = []
    for e in snapshot["ood_entities"][: (6 if smoke else 30)]:
        r = snapshot["stored_relations"][0] if e["domain"] == "cinema" else (snapshot["stored_relations"][2] if e["domain"] == "literature" else snapshot["stored_relations"][4])
        ood_prompts.append(wrap_qa(eval_frames[0].format(rel=_rel_surface(r), ent=e["label"])))
    p5_prompts = [it["prompt"] for it in snapshot["pool5_queries"][: (6 if smoke else 30)]]
    pr_prompts = [str(x)[:180] for x in bench["L_eval"][: (4 if smoke else 12)]]

    # CAL prompts strictly disjoint from EVAL for tau_shard calibration
    cal_f0 = snapshot["templates"]["cal_frames"][0]["template"]
    cal_in_p = [
        wrap_qa(cal_f0.format(rel=_rel_surface(e["facts"][0]["relation"]), ent=e["label"]))
        for ents in shard_entities for e in list(ents)[: (2 if smoke else 8)]
    ]
    cal_ood_p = [
        wrap_qa(cal_f0.format(rel=_rel_surface(snapshot["stored_relations"][0]), ent=e["label"]))
        for e in folds["cal_null_folds"][2][: (4 if smoke else 12)]
    ]

    eff_rel_ls = sorted({li for s in bank.shards for li in s.g_rel_layers}) if use_g_rel_chip_select else []
    eff_pre = None if rel_tap_space == "mlp_u" else bank.pre_layer
    all_ps = cal_in_p + cal_ood_p + eval_prompts + al_prompts + ood_prompts + p5_prompts + pr_prompts
    cache = bank.extract_query_cache(
        model, tok, all_ps,
        pre_layer=eff_pre, key_layers=bank.key_layers, key_space="mlp_u",
        batch_size=16, rel_layers=eff_rel_ls, rel_tap_space=rel_tap_space,
        rel_pool_mode=rel_pool_mode, compute_content_masks=True,
    )

    # Slice cache helper
    def _slice(st: int, ed: int):
        from ccbg.sharding import QueryFeatureCache
        return QueryFeatureCache(
            prompts=cache.prompts[st:ed],
            h_pre=cache.h_pre[st:ed] if cache.h_pre is not None else None,
            keys={li: cache.keys[li][st:ed] for li in cache.keys},
            key_space=cache.key_space,
            pre_layer=cache.pre_layer,
            extract_sec=0.0,
            content_masks=cache.content_masks[st:ed] if cache.content_masks is not None else None,
            rel_feats_by_layer={li: cache.rel_feats_by_layer[li][st:ed] for li in cache.rel_feats_by_layer},
        )

    pos = 0
    c_cin = _slice(pos, pos + len(cal_in_p)); pos += len(cal_in_p)
    c_coo = _slice(pos, pos + len(cal_ood_p)); pos += len(cal_ood_p)
    c_in = _slice(pos, pos + len(eval_prompts)); pos += len(eval_prompts)
    c_al = _slice(pos, pos + len(al_prompts)); pos += len(al_prompts)
    c_oo = _slice(pos, pos + len(ood_prompts)); pos += len(ood_prompts)
    c_p5 = _slice(pos, pos + len(p5_prompts)); pos += len(p5_prompts)
    c_pr = _slice(pos, pos + len(pr_prompts)); pos += len(pr_prompts)

    # Pre-generate routed answers per shard (cached across backplanes sharing identical cartridges!)
    cart_key = ("carts", tuple(id(sh.cartridge) for sh in bank.shards))
    if pred_cache is not None and cart_key in pred_cache:
        shard_preds_in, shard_preds_al = pred_cache[cart_key]
    else:
        shard_preds_in: Dict[int, List[str]] = {}
        shard_preds_al: Dict[int, List[str]] = {}
        for si, sh in enumerate(bank.shards):
            with mount_single_shard(model, sh):
                shard_preds_in[si] = _batched_greedy_generate_dispatch(model, tok, eval_prompts, max_new_tokens=12, batch_size=(8 if smoke else 32))
                shard_preds_al[si] = _batched_greedy_generate_dispatch(model, tok, al_prompts, max_new_tokens=12, batch_size=(8 if smoke else 32)) if al_prompts else []
        if pred_cache is not None:
            pred_cache[cart_key] = (shard_preds_in, shard_preds_al)

    if pred_cache is not None and "bare" in pred_cache:
        bare_preds_in, bare_preds_al = pred_cache["bare"]
    else:
        bare_preds_in = _batched_greedy_generate_dispatch(model, tok, eval_prompts, max_new_tokens=12, batch_size=(8 if smoke else 32))
        bare_preds_al = _batched_greedy_generate_dispatch(model, tok, al_prompts, max_new_tokens=12, batch_size=(8 if smoke else 32)) if al_prompts else []
        if pred_cache is not None:
            pred_cache["bare"] = (bare_preds_in, bare_preds_al)
    restore_diff = measure_restore_diff(model, tok, probe_prompt, baseline_logits)
    assert restore_diff == 0.0, f"restore_diff={restore_diff} != 0.0"

    out_by_mode: Dict[str, Any] = {}
    for mode in SHARD_MODES:
        r_cin = bank.route_decoupled_1pass(c_cin, mode=mode, tau_shard=-1e9, use_content_mask=use_content_mask, use_g_rel_chip_select=False, overlapping_schema=overlapping_schema)
        r_coo = bank.route_decoupled_1pass(c_coo, mode=mode, tau_shard=-1e9, use_content_mask=use_content_mask, use_g_rel_chip_select=False, overlapping_schema=overlapping_schema)
        cal_res = calibrate_tau_shard(r_cin["top1_score"], r_coo["top1_score"], target_tpr=0.95)
        tau_s = float(cal_res["tau_shard"])

        r_in = bank.route_decoupled_1pass(c_in, mode=mode, tau_shard=tau_s, use_content_mask=use_content_mask, use_g_rel_chip_select=use_g_rel_chip_select, overlapping_schema=overlapping_schema)
        r_al = bank.route_decoupled_1pass(c_al, mode=mode, tau_shard=tau_s, use_content_mask=use_content_mask, use_g_rel_chip_select=use_g_rel_chip_select, overlapping_schema=overlapping_schema)
        r_oo = bank.route_decoupled_1pass(c_oo, mode=mode, tau_shard=tau_s, use_content_mask=use_content_mask, use_g_rel_chip_select=use_g_rel_chip_select, overlapping_schema=overlapping_schema)
        r_p5 = bank.route_decoupled_1pass(c_p5, mode=mode, tau_shard=tau_s, use_content_mask=use_content_mask, use_g_rel_chip_select=use_g_rel_chip_select, overlapping_schema=overlapping_schema)
        r_pr = bank.route_decoupled_1pass(c_pr, mode=mode, tau_shard=tau_s, use_content_mask=use_content_mask, use_g_rel_chip_select=use_g_rel_chip_select, overlapping_schema=overlapping_schema)

        in_t = np.asarray(eval_true_shard, dtype=np.int64)
        top1_acc = float(np.mean(r_in["top1_idx"] == in_t))
        top1_key_only = float(np.mean(r_in["scores_key"].argmax(axis=1) == in_t))
        routed_em = float(np.mean([
            int(normalize_answer((shard_preds_in[int(rs)][i] if int(rs) >= 0 else bare_preds_in[i])) == normalize_answer(eval_vals[i]))
            for i, rs in enumerate(r_in["routed_idx"])
        ]))
        cross_bleed = float(np.mean((r_in["routed_idx"] >= 0) & (r_in["routed_idx"] != in_t)))
        routed_al_em = float(np.mean([
            int(normalize_answer((shard_preds_al[int(rs)][i] if int(rs) >= 0 else bare_preds_al[i])) == normalize_answer(al_vals[i]))
            for i, rs in enumerate(r_al["routed_idx"])
        ])) if al_items else 0.0

        out_by_mode[mode] = {
            "top1_shard_acc": round(top1_acc, 4),
            "top1_shard_acc_key_only": round(top1_key_only, 4),
            "g_rel_in_pass_rate": round(float(r_in["accepted_rel"].mean()), 4),
            "in_pass_rate": round(float(r_in["accepted"].mean()), 4),
            "ood_abstain": round(float((~r_oo["accepted"]).mean()), 4),
            "ood_key_auroc": round(_safe_auroc(np.concatenate([np.ones(len(eval_prompts)), np.zeros(len(ood_prompts))]), np.concatenate([r_in["top1_score"], r_oo["top1_score"]])), 4),
            "pool5_block": round(float((~r_p5["accepted"]).mean()), 4),
            "prose_block": round(float((~r_pr["accepted"]).mean()), 4),
            "routed_em": round(routed_em, 4),
            "routed_alias_em": round(routed_al_em, 4),
            "cross_shard_bleed": round(cross_bleed, 4),
            "index_kb": r_in["index_kb"],
            "ktrain_kb": r_in["ktrain_kb"],
            "abtt_kb": r_in["abtt_kb"],
            "g_rel_kb": r_in["g_rel_kb"],
            "scan_ms_per_query": round(float(r_in["scan_ms_per_query"]), 4),
            "tau_shard": round(tau_s, 5),
            "max_abs_restore_diff": restore_diff,
        }
    return out_by_mode


def run_phase3_for_model(
    model_id: str,
    *,
    cache_dir: Path,
    out_dir: Path,
    dtype: str,
    device: str,
    attn_impl: str,
    smoke: bool,
    skip_existing: bool,
    tracks: Sequence[str] = ("3a", "3b"),
) -> Path:
    tag = _model_tag(model_id)
    tr_norm = tuple(dict.fromkeys(str(t).lower() for t in tracks))
    tr_suffix = "" if set(tr_norm) == {"3a", "3b"} else ("_" + "_".join(tr_norm))
    out_path = out_dir / (f"smoke_exp21_phase3_sharded_{tag}{tr_suffix}.json" if smoke else f"exp21_phase3_sharded_{tag}{tr_suffix}.json")
    if skip_existing and out_path.exists() and not smoke:
        print(f"[skip] {out_path} already exists.", flush=True)
        return out_path

    t0 = time.time()
    print(f"\n=== EXP21 Phase 3 Sharded Backplane: {model_id} ===", flush=True)
    snap = json.loads((REPO_ROOT / "data" / "wikidata_exp17_snapshot.json").read_text(encoding="utf-8"))
    bench = build_all_benchmarks()
    folds = build_disjoint_cal_folds(snap, bench, n_folds=3, seed=7)
    assert folds["all_clean"] is True

    model, tok = _load_model_exp21(model_id, dtype=dtype, device=device, attn_impl=attn_impl)
    n_l = len(get_transformer_layers(model))
    d = int(model.config.hidden_size)
    jl_mat = make_jl_matrix(d, proj_dim=64, seed=7)
    bands = resolve_depth_bands(model_id, n_l)
    early_b = list(bands["early_mid"])
    late_b = list(bands["late_mid"])
    kl_cache = _make_kl_cache(model, tok, bench, max_items=(4 if smoke else 16))
    probe_prompt = wrap_qa("What is the capital of France?")
    ids_p = tok.encode(probe_prompt, return_tensors="pt", add_special_tokens=True).to(get_model_device(model))
    with torch.no_grad():
        baseline_logits = model(input_ids=ids_p, use_cache=False).logits.detach().float().cpu()

    # Select decoupled (l_key*, l_rel*, pool_mode*) strictly on CAL within C_pre(late_mid)
    l_key_dec, l_rel_dec, pm_dec, abtts_dec = _select_decoupled_taps_on_cal(model, tok, snap, folds, late_b, smoke=smoke)
    print(f"  [CAL select] late_mid={late_b} -> decoupled l_key={l_key_dec}, l_rel={l_rel_dec}:{pm_dec}", flush=True)

    # Extract entity keys at early_mid, late_mid, and l_key_dec ONCE for all 180 IN_DB entities
    needed_key_layers = sorted(set(early_b + late_b + [l_key_dec]))
    in_ents = list(snap["in_db_entities"])
    all_keys = _extract_entity_keys_mlp_u(model, tok, in_ents, snap, needed_key_layers, batch_size=16)
    qid_to_idx = {e["qid"]: i for i, e in enumerate(in_ents)}
    cal_null_labels = [str(e["label"]) for e in folds["cal_null_folds"][0]][: (4 if smoke else 12)]
    l0_late = min(late_b)
    abtt_late = {li: abtts_dec[li] for li in late_b}

    def _run_track(
        track_name: str,
        shard_entities: List[List[Dict[str, Any]]],
        shard_rels: List[List[str]],
        overlapping: bool,
    ) -> Dict[str, Any]:
        # Compile / load early_mid and late_mid cartridges for each shard
        carts_early, carts_late = [], []
        for si, (ents, rels) in enumerate(zip(shard_entities, shard_rels)):
            facts = flatten_facts(ents)
            carts_early.append(_compile_or_load_shard_cartridge(model, tok, model_id, f"{track_name}_s{si}", "early_mid", early_b, facts, snap, kl_cache, cache_dir, smoke=smoke, seed=7 + si))
            carts_late.append(_compile_or_load_shard_cartridge(model, tok, model_id, f"{track_name}_s{si}", "late_mid", late_b, facts, snap, kl_cache, cache_dir, smoke=smoke, seed=7 + si))

        # Fit shard ingress gates once per config (shared across K=6 overlapping-schema shards!)
        def _build_bank(
            carts: List[DBCartridge], key_ls: List[int], normers: Optional[Dict[int, ABTTNormalizer]],
            g_ls: List[int], tap_sp: str, pool_m: str,
        ) -> ShardedCartridgeBank:
            entries = []
            shared_means = None if normers is not None else {li: all_keys[li].mean(axis=0).astype(np.float32) for li in key_ls}
            shared_g_gate = None
            if overlapping and carts:
                shared_g_gate = fit_shard_ingress_gate(
                    model, tok, cal_null_labels, carts[0].layers, shard_rels[0], [],
                    bench=bench, g_rel_layers=g_ls, tap_space=tap_sp, rel_pool_mode=pool_m, batch_size=8,
                )
            for si, (cart, ents, rels) in enumerate(zip(carts, shard_entities, shard_rels)):
                idxs = [qid_to_idx[e["qid"]] for e in ents]
                k_over = {li: all_keys[li][idxs].T for li in key_ls}  # col-major (d, N_shard)
                if overlapping:
                    g_gate = shared_g_gate
                else:
                    neg_rels = [r for j, rs in enumerate(shard_rels) if j != si for r in rs]
                    g_gate = fit_shard_ingress_gate(
                        model, tok, cal_null_labels, cart.layers, rels, neg_rels,
                        bench=bench, g_rel_layers=g_ls, tap_space=tap_sp, rel_pool_mode=pool_m, batch_size=8,
                    )
                entries.append(build_shard_entry(
                    shard_id=si, name=f"{track_name}_s{si}", cartridge=cart,
                    relations=rels, key_space="mlp_u", g_rel_pre=g_gate, jl_mat=jl_mat,
                    key_layers=key_ls, k_train_override=k_over, a_anchor_mean_override=shared_means,
                    key_normalizers=normers, g_rel_layers=g_ls, g_rel_tap_space=tap_sp, g_rel_pool_mode=pool_m,
                ))
            return ShardedCartridgeBank(entries, jl_mat=jl_mat)

        # Backplane 1: Pinned-Early
        bank_pe = _build_bank(carts_early, early_b, None, [max(0, min(early_b) - 1)], "layer_out", "last")
        # Backplane 2: Pinned-Late-Stock (all_tok, mean-centered, L_write keys)
        bank_pls = _build_bank(carts_late, late_b, None, [l0_late], "mlp_u", "last")
        # Backplane 3: Pinned-Late-Upgraded (content_mask + ABTT-3, L_write keys)
        bank_plu = _build_bank(carts_late, late_b, abtt_late, [l0_late], "mlp_u", "last")
        # Backplane 4: Decoupled-TapGate-Backplane (shared early l_key*, late l_rel*, strictly 1-pass!)
        bank_dec = _build_bank(carts_late, [l_key_dec], {l_key_dec: abtts_dec[l_key_dec]}, [l_rel_dec], "mlp_u", pm_dec)

        pred_cache: Dict[Any, Any] = {}
        res = {
            "n_shards": len(shard_entities),
            "overlapping_schema": overlapping,
            "decoupled_taps": {"l_key": l_key_dec, "l_rel": l_rel_dec, "rel_pool_mode": pm_dec, "write_layers": late_b},
            "backplanes": {
                "Pinned-Early": _eval_backplane(model, tok, bank_pe, shard_entities, shard_rels, snap, bench, folds, overlapping_schema=overlapping, use_decoupled=False, use_content_mask=False, use_g_rel_chip_select=True, rel_tap_space="layer_out", rel_pool_mode="last", baseline_logits=baseline_logits, probe_prompt=probe_prompt, smoke=smoke, pred_cache=pred_cache),
                "Pinned-Late-Stock": _eval_backplane(model, tok, bank_pls, shard_entities, shard_rels, snap, bench, folds, overlapping_schema=overlapping, use_decoupled=False, use_content_mask=False, use_g_rel_chip_select=True, rel_tap_space="mlp_u", rel_pool_mode="last", baseline_logits=baseline_logits, probe_prompt=probe_prompt, smoke=smoke, pred_cache=pred_cache),
                "Pinned-Late-Upgraded": _eval_backplane(model, tok, bank_plu, shard_entities, shard_rels, snap, bench, folds, overlapping_schema=overlapping, use_decoupled=False, use_content_mask=True, use_g_rel_chip_select=True, rel_tap_space="mlp_u", rel_pool_mode="last", baseline_logits=baseline_logits, probe_prompt=probe_prompt, smoke=smoke, pred_cache=pred_cache),
                "Decoupled-TapGate-Backplane": _eval_backplane(model, tok, bank_dec, shard_entities, shard_rels, snap, bench, folds, overlapping_schema=overlapping, use_decoupled=True, use_content_mask=True, use_g_rel_chip_select=True, rel_tap_space="mlp_u", rel_pool_mode=pm_dec, baseline_logits=baseline_logits, probe_prompt=probe_prompt, smoke=smoke, pred_cache=pred_cache),
            },
        }
        del carts_early, carts_late, bank_pe, bank_pls, bank_plu, bank_dec
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return res

    # Track 3A: K=3 domain-disjoint shards
    track_3a: Optional[Dict[str, Any]] = None
    if "3a" in tr_norm:
        k3_ents = [[e for e in in_ents if e["domain"] == dname] for dname in ("cinema", "literature", "institutions")]
        k3_rels = [list(DOMAIN_RELS[dname]) for dname in ("cinema", "literature", "institutions")]
        track_3a = _run_track("k3_disjoint", k3_ents, k3_rels, overlapping=False)

    # Track 3B: K=6 overlapping-schema shards (30 entities/shard, all 6 relations)
    track_3b: Optional[Dict[str, Any]] = None
    if "3b" in tr_norm:
        all_rels = list(snap["stored_relations"])
        k6_ents: List[List[Dict[str, Any]]] = [[] for _ in range(6)]
        for dom_i, dname in enumerate(("cinema", "literature", "institutions")):
            dom_e = [e for e in in_ents if e["domain"] == dname]
            for j, e in enumerate(dom_e):
                k6_ents[j % 6].append(e)
        k6_rels = [list(all_rels) for _ in range(6)]
        track_3b = _run_track("k6_overlap", k6_ents, k6_rels, overlapping=True)

    result = {
        "experiment": "exp21_phase3_sharded_backplane",
        "model_id": model_id,
        "model_tag": tag,
        "num_layers": n_l,
        "hidden_size": d,
        "dtype": dtype,
        "device": device,
        "early_band": early_b,
        "late_band": late_b,
        "decoupled_taps": {"l_key": l_key_dec, "l_rel": l_rel_dec, "rel_pool_mode": pm_dec},
        "smoke": bool(smoke),
        "wall_sec": round(time.time() - t0, 2),
        "track_3a_k3_disjoint": track_3a,
        "track_3b_k6_overlap": track_3b,
    }
    bad = _count_bad_finite(result)
    result["bad_finite"] = bad
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[saved] {out_path} ({out_path.stat().st_size / 1024:.1f} KB, bad_finite={bad}, wall={result['wall_sec']:.1f}s)", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="EXP21 Phase 3: Decoupled Multi-Shard Backplane Benchmark")
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"])
    ap.add_argument("--cache-dir", default="/mnt/storage/tadej/reasoning-core-cache/exp21")
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--attn-impl", default="sdpa")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--tracks", nargs="+", choices=("3a", "3b"), default=["3a", "3b"])
    args = ap.parse_args()

    for m_id in args.models:
        run_phase3_for_model(
            m_id,
            cache_dir=Path(args.cache_dir),
            out_dir=Path(args.out_dir),
            dtype=args.dtype,
            device=args.device,
            attn_impl=args.attn_impl,
            smoke=args.smoke,
            skip_existing=args.skip_existing,
            tracks=args.tracks,
        )


if __name__ == "__main__":
    main()
