#!/usr/bin/env python3
"""Stratified offline CPU fp32 cartridge-health audit & pure-fp32 Phase 2 rescore for exp25.

Part 1 (`--out`, written immediately before Part 2 starts):
  - Stratified IN_DB (`n=72`: 6 facts x 6 stored relations x 2 templates `rel_first`/`ent_first`,
    all 3 domains `cinema`/`literature`/`institutions`) + matched GPU fp16 EM from cached `.pt`
    blobs (both `n=72` stratified and legacy `n=24` `0:48:2`).
  - Stratified Alias (`n=24`: 12 `same_last_tok=True` + 12 `False`) + matched GPU fp16 EM.
  - `old_world_popular` (`n=24`, bare + mounted per band) with both stock `\n`-split and
    `Question:`-stripped EM, yielding valid `old_world_retention_qstrip_fp32`.
  - All 12 `L_eval` prose passages (`bare_ppl`, `mnt_ppl`, `ppl_ratio_ungated_fp32`) and all
    60 `pool5_queries` (`pool5_dkl_fp32`).

Part 2 (`--rescore-out`, optional):
  - Pure CPU float32 `_build_model_activation_banks` + patched `_evaluate_all_gates_for_cartridge`
    (fixed routed `CAL_THRESH` for `DynamicDepthRouter-Margin`, `n_boot=10000` CIs for all 5
    decoupled methods vs `Pinned-Upgraded-1Pass`, `Coupled-Best-1Pass`, and `CAL-Select-k1`)
    across:
      (a) Full 720-prompt EVAL bank with clean fp32 prose NLLs & pool5_dkl (`bad_finite == 0`).
      (b) Stratified 72-prompt fp32 `IN_DB` + 24-prompt `alias` subset to genuinely test
          `classify_regime_verdict`'s `-0.025` `gated_em_90` recall non-inferiority gate.

Original GPU fp16 Phase 2 JSON and pre-registration memo are NEVER modified.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import build_all_benchmarks  # noqa: E402
from ccbg.env import get_transformer_layers  # noqa: E402
from ccbg.exp_common import save_json_atomic  # noqa: E402
from ccbg.splice import get_special_token_ids  # noqa: E402
from scripts.run_exp17_wikidata_compression import flatten_facts  # noqa: E402
from scripts.run_exp21_phase1_atlas import _load_model_exp21  # noqa: E402
from scripts.run_exp21_phase2_tap_gates import (  # noqa: E402
    _build_adversarial_subword_ood,
    _build_model_activation_banks,
    _cache_base_lp_dispatch,
    _compute_delta_kl_vs_base_dispatch,
    _evaluate_all_gates_for_cartridge,
    _load_cartridge_from_cache,
    _per_passage_nll_and_toks,
    _tag_alias_last_tok,
    _tokenize_left_pad,
    build_disjoint_cal_folds,
    normalize_answer,
)

MODEL_ID = "microsoft/Aion-1.0-Instruct-2.3B"
BANDS: Tuple[str, ...] = ("early_mid", "late_mid", "deep_late")


def _strip_next_question(txt: str) -> str:
    return txt.split("Question:", 1)[0].strip()


def _count_bad_finite(obj: Any) -> int:
    if isinstance(obj, bool):
        return 0
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return 0 if math.isfinite(float(obj)) else 1
    if isinstance(obj, dict):
        return sum(_count_bad_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_count_bad_finite(v) for v in obj)
    return 0


def _weighted_ppl(nlls: Sequence[float], toks: Sequence[int]) -> float:
    tot_tok = sum(int(t) for t in toks)
    if tot_tok <= 0:
        return float("nan")
    # _per_passage_nll_and_toks returns reduction="sum" NLL per passage.
    w_nll = sum(float(n) for n in nlls) / tot_tok
    if not math.isfinite(w_nll):
        return float("nan")
    try:
        return float(math.exp(w_nll))
    except OverflowError:
        return float("inf")


def _save_json_readable(path: Path, obj: Dict[str, Any]) -> None:
    save_json_atomic(path, obj)
    try:
        os.chmod(path, 0o644)
    except OSError:
        pass


def _check_out_of_range_greedy(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    *,
    batch_size: int = 12,
    max_new_tokens: int = 12,
) -> Tuple[List[str], int]:
    vocab_sz = int(len(tok))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else pad_id
    outputs: List[str] = []
    oor_count = 0
    dev = next(model.parameters()).device
    with torch.no_grad():
        for i0 in range(0, len(prompts), batch_size):
            chunk = prompts[i0 : i0 + batch_size]
            ids, am, _ = _tokenize_left_pad(tok, chunk, dev)
            plen = int(ids.shape[1])
            gen = model.generate(
                input_ids=ids,
                attention_mask=am,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            for bi in range(len(chunk)):
                tids = [int(t) for t in gen[bi, plen:].tolist()]
                bad = sum(1 for t in tids if t < 0 or t >= vocab_sz)
                if bad:
                    oor_count += bad
                    tids = [t if (0 <= t < vocab_sz) else pad_id for t in tids]
                txt = tok.decode(tids, skip_special_tokens=True)
                outputs.append(txt.split("\n", 1)[0].strip())
    return outputs, oor_count


def _select_stratified_in_db(snap: Dict[str, Any], per_rel: int = 6) -> List[Dict[str, Any]]:
    facts = flatten_facts(snap["in_db_entities"])
    counts: Dict[str, int] = {}
    items: List[Dict[str, Any]] = []
    for fi, f in enumerate(facts):
        rel = str(f["relation"])
        if counts.get(rel, 0) >= per_rel:
            continue
        counts[rel] = counts.get(rel, 0) + 1
        dom = str(f["domain"])
        for oi, tmpl_name in ((0, "rel_first"), (1, "ent_first")):
            if oi < len(f["eval_qas"]):
                items.append({
                    "fact_idx": fi,
                    "flat_idx_720": fi * 2 + oi,
                    "qid": str(f["qid"]),
                    "domain": dom,
                    "relation": rel,
                    "template": tmpl_name,
                    "prompt": str(f["eval_qas"][oi]),
                    "value": str(f["value"]),
                })
    return items


def _select_stratified_alias(alias_tagged: Sequence[Dict[str, Any]], per_flag: int = 12) -> List[Dict[str, Any]]:
    same = [a for a in alias_tagged if bool(a["same_last_tok"])][:per_flag]
    diff = [a for a in alias_tagged if not bool(a["same_last_tok"])][:per_flag]
    return list(same) + list(diff)


def _group_mean(vals: Sequence[int], keys: Sequence[str]) -> Dict[str, float]:
    buckets: Dict[str, List[int]] = {}
    for v, k in zip(vals, keys):
        buckets.setdefault(str(k), []).append(int(v))
    return {k: round(float(np.mean(vs)), 4) for k, vs in sorted(buckets.items())}


def main() -> None:
    ap = argparse.ArgumentParser(description="Stratified CPU fp32 health audit & pure-fp32 Phase 2 rescore for exp25")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/mnt/storage/tadej/reasoning-core-cache/exp25/cartridges"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("reports/exp25/fp32_cartridge_health_audit.json"),
    )
    ap.add_argument(
        "--rescore-out",
        type=Path,
        default=None,
        help="If set, also runs full CPU fp32 Phase 2 gate rescore and writes here.",
    )
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--n-boot-strat", type=int, default=2000)
    ap.add_argument("--gen-bs", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    snap = json.loads((REPO_ROOT / "data" / "wikidata_exp17_snapshot.json").read_text(encoding="utf-8"))
    bench = build_all_benchmarks()
    passages = [str(x)[:200] for x in bench["L_eval"][:12]]
    p5_prompts = [it["prompt"] for it in snap["pool5_queries"][:60]]
    old_facts = flatten_facts(snap["old_world_popular"])[:24]
    old_prompts = [f["eval_qas"][0] for f in old_facts]
    old_golds = [f["value"] for f in old_facts]

    print(f"[audit] Loading {MODEL_ID} on CPU float32 (sdpa)...", flush=True)
    model, tok = _load_model_exp21(
        MODEL_ID,
        dtype="float32",
        device="cpu",
        attn_impl="sdpa",
        trust_remote_code=True,
    )
    all_layers = get_transformer_layers(model)
    n_l = len(all_layers)
    special_ids = get_special_token_ids(tok, model.config.vocab_size)
    alias_tagged = _tag_alias_last_tok(tok, snap["wiki_alias_items"])

    in_strat = _select_stratified_in_db(snap, per_rel=6)
    in_prompts = [x["prompt"] for x in in_strat]
    in_golds = [x["value"] for x in in_strat]
    al_strat = _select_stratified_alias(alias_tagged, per_flag=12)
    al_prompts = [str(a["prompt"]) for a in al_strat]
    al_golds = [str(a["value"]) for a in al_strat]
    al_same = [bool(a["same_last_tok"]) for a in al_strat]
    al_ids = [str(a["item_id"]) for a in al_strat]
    print(
        f"[audit] Stratified slices: in_db={len(in_strat)} "
        f"(rels={len(set(x['relation'] for x in in_strat))}, doms={len(set(x['domain'] for x in in_strat))}), "
        f"alias={len(al_strat)} (same={sum(al_same)}, diff={len(al_same) - sum(al_same)}), "
        f"old_world={len(old_prompts)}, prose={len(passages)}, pool5={len(p5_prompts)}",
        flush=True,
    )

    # Reference logits for exact restore_diff check
    ref_ids, ref_am, _ = _tokenize_left_pad(tok, [in_prompts[0]], torch.device("cpu"))
    with torch.no_grad():
        ref_logits = model(input_ids=ref_ids, attention_mask=ref_am, use_cache=False).logits.detach().clone()

    # 1. Bare old-world EM (n=24) + stop-string diagnosis
    print("[audit] Bare old_world_popular (n=24)...", flush=True)
    bare_old_preds, bare_old_oor = _check_out_of_range_greedy(model, tok, old_prompts, batch_size=args.gen_bs, max_new_tokens=12)
    bare_old_exact = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(bare_old_preds, old_golds)]
    bare_old_qstrip = [int(normalize_answer(_strip_next_question(p)) == normalize_answer(g)) for p, g in zip(bare_old_preds, old_golds)]
    bare_old_has_q = sum(1 for p in bare_old_preds if "Question:" in p)
    bare_old_qstrip_mean = float(np.mean(bare_old_qstrip))

    # 2. Bare prose NLL / PPL (all 12 L_eval passages) + populate bare pool5 KL cache (60 prompts)
    print("[audit] Bare L_eval prose NLL (n=12) & Pool5 bare cache (n=60)...", flush=True)
    bare_nlls, bare_toks = _per_passage_nll_and_toks(model, tok, passages)
    bare_ppl = _weighted_ppl(bare_nlls, bare_toks)
    base_cache: Dict[str, Any] = {}
    _cache_base_lp_dispatch(model, tok, p5_prompts, base_cache, special_ids, batch_size=args.gen_bs)
    print(
        f"[audit] Bare ppl={bare_ppl:.5f} (n_toks={sum(bare_toks)}), "
        f"old_exact={np.mean(bare_old_exact):.4f}, old_qstrip={bare_old_qstrip_mean:.4f} (has_Q={bare_old_has_q}/24)",
        flush=True,
    )

    # 3. Cached cartridges audit (Part 1) + retain clean fp32 ungated dicts for Part 2
    band_results: Dict[str, Any] = {}
    fp32_ung_full: Dict[str, Dict[str, Any]] = {}
    fp32_ung_strat: Dict[str, Dict[str, Any]] = {}
    band_write_layers: Dict[str, List[int]] = {}
    band_meta: Dict[str, Dict[str, Any]] = {}

    for bname in BANDS:
        run_key = f"{bname}_s7"
        cpath = args.cache_dir / f"aion_1p0_instruct_2p3b_{bname}_s7.pt"
        if not cpath.exists():
            raise FileNotFoundError(f"Missing cached cartridge: {cpath}")
        print(f"[audit] Auditing {run_key} from {cpath}...", flush=True)
        cart, blob = _load_cartridge_from_cache(cpath, run_key)
        meta = dict(blob.get("metadata", {}))
        orig_ung = dict(blob.get("ungated_eval", {}))
        band_write_layers[run_key] = list(cart.layers)
        band_meta[run_key] = meta

        # Matched GPU fp16 indices directly from cached blob
        gpu_prompt_to_em = {p: int(e) for p, e in zip(orig_ung["in_db_prompts"], orig_ung["in_db_em"])}
        gpu_al_to_em = {i: int(e) for i, e in zip(orig_ung["alias_item_ids"], orig_ung["alias_em"])}
        gpu_em_72 = [gpu_prompt_to_em[p] for p in in_prompts]
        gpu_em_leg24 = [int(e) for e in orig_ung["in_db_em"][0:48:2]]
        gpu_al_em_24 = [gpu_al_to_em[i] for i in al_ids]

        handles = []
        try:
            for li, pr, dt in cart.iter_proj_deltas():
                mod = getattr(all_layers[li].mlp, pr)
                d_t = dt.to(device=mod.weight.device, dtype=torch.float32)

                def _hk(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor, dt_m: torch.Tensor = d_t) -> torch.Tensor:
                    return out + (inp[0].float() @ dt_m.T).to(dtype=out.dtype)

                handles.append(mod.register_forward_hook(_hk))

            mnt_nlls, mnt_toks = _per_passage_nll_and_toks(model, tok, passages)
            mnt_ppl = _weighted_ppl(mnt_nlls, mnt_toks)
            ppl_ratio = (
                float(mnt_ppl / bare_ppl)
                if (math.isfinite(mnt_ppl) and math.isfinite(bare_ppl) and bare_ppl > 0)
                else float("nan")
            )
            p5_dkl = _compute_delta_kl_vs_base_dispatch(model, tok, p5_prompts, base_cache, special_ids, batch_size=args.gen_bs)

            in_preds, in_oor = _check_out_of_range_greedy(model, tok, in_prompts, batch_size=args.gen_bs, max_new_tokens=12)
            in_exact = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(in_preds, in_golds)]
            in_qstrip = [int(normalize_answer(_strip_next_question(p)) == normalize_answer(g)) for p, g in zip(in_preds, in_golds)]
            in_has_q = sum(1 for p in in_preds if "Question:" in p)

            al_preds, al_oor = _check_out_of_range_greedy(model, tok, al_prompts, batch_size=args.gen_bs, max_new_tokens=12)
            al_exact = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(al_preds, al_golds)]
            al_qstrip = [int(normalize_answer(_strip_next_question(p)) == normalize_answer(g)) for p, g in zip(al_preds, al_golds)]

            old_preds, old_oor = _check_out_of_range_greedy(model, tok, old_prompts, batch_size=args.gen_bs, max_new_tokens=12)
            old_exact = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(old_preds, old_golds)]
            old_qstrip = [int(normalize_answer(_strip_next_question(p)) == normalize_answer(g)) for p, g in zip(old_preds, old_golds)]
            old_has_q = sum(1 for p in old_preds if "Question:" in p)
        finally:
            for h in handles:
                h.remove()

        with torch.no_grad():
            post_logits = model(input_ids=ref_ids, attention_mask=ref_am, use_cache=False).logits
        restore_diff = float((post_logits - ref_logits).abs().max().item())

        al_same_arr = np.asarray(al_same, dtype=bool)
        al_ex_arr = np.asarray(al_exact, dtype=np.float64)
        old_ex_mean = float(np.mean(old_exact))
        old_qs_mean = float(np.mean(old_qstrip))
        old_ret_qs = round(old_qs_mean / max(bare_old_qstrip_mean, 1e-8), 4) if bare_old_qstrip_mean >= 0.20 else None
        n_bad_nll = sum(1 for x in mnt_nlls if not math.isfinite(x))
        p5_dkl_list = [round(float(x), 5) for x in p5_dkl.tolist()]
        p5_dkl_mean = round(float(np.mean(p5_dkl)), 4)

        band_results[run_key] = {
            "cartridge_path": str(cpath),
            "write_layers": list(cart.layers),
            "n_prose_passages": len(passages),
            "n_bad_prose_nlls": n_bad_nll,
            "mnt_prose_nlls": [round(float(x), 5) for x in mnt_nlls],
            "mnt_ppl": round(mnt_ppl, 5) if math.isfinite(mnt_ppl) else None,
            "ppl_ratio_ungated_fp32": round(ppl_ratio, 5) if math.isfinite(ppl_ratio) else None,
            "n_pool5": len(p5_prompts),
            "pool5_dkl_mean_fp32": p5_dkl_mean,
            "pool5_dkl_mean_gpu_fp16": orig_ung.get("pool5_dkl_mean"),
            "n_in_db_prompts": len(in_prompts),
            "in_db_exact_em_fp32": round(float(np.mean(in_exact)), 4),
            "in_db_qstrip_em_fp32": round(float(np.mean(in_qstrip)), 4),
            "in_db_by_template_fp32": _group_mean(in_exact, [x["template"] for x in in_strat]),
            "in_db_by_domain_fp32": _group_mean(in_exact, [x["domain"] for x in in_strat]),
            "in_db_by_relation_fp32": _group_mean(in_exact, [x["relation"] for x in in_strat]),
            "in_db_matched_gpu_fp16_em_72": round(float(np.mean(gpu_em_72)), 4),
            "in_db_matched_gpu_fp16_em_legacy24": round(float(np.mean(gpu_em_leg24)), 4),
            "in_db_n_has_next_question": in_has_q,
            "in_db_out_of_range_tokens": in_oor,
            "n_alias_prompts": len(al_prompts),
            "alias_exact_em_fp32": round(float(al_ex_arr.mean()), 4),
            "alias_qstrip_em_fp32": round(float(np.mean(al_qstrip)), 4),
            "alias_same_em_fp32": round(float(al_ex_arr[al_same_arr].mean()), 4),
            "alias_diff_em_fp32": round(float(al_ex_arr[~al_same_arr].mean()), 4),
            "alias_matched_gpu_fp16_em_24": round(float(np.mean(gpu_al_em_24)), 4),
            "alias_out_of_range_tokens": al_oor,
            "n_old_world_prompts": len(old_prompts),
            "old_world_exact_em_fp32": round(old_ex_mean, 4),
            "old_world_qstrip_em_fp32": round(old_qs_mean, 4),
            "old_world_retention_qstrip_fp32": old_ret_qs,
            "old_world_n_has_next_question": old_has_q,
            "old_world_out_of_range_tokens": old_oor,
            "max_abs_restore_diff": restore_diff,
            "cached_ce_start": meta.get("train_stats", {}).get("ce_start"),
            "cached_ce_end": meta.get("train_stats", {}).get("ce_end"),
        }

        # Clean full-720 dict (fp32 prose/pool5/old_world; preserves full 720 in_db/90 alias for AUROC & *_cal rescore)
        uf = dict(orig_ung)
        uf["bare_prose_nlls"] = [round(float(x), 5) for x in bare_nlls]
        uf["mnt_prose_nlls"] = [round(float(x), 5) for x in mnt_nlls]
        uf["prose_toks"] = [int(x) for x in bare_toks]
        uf["ppl_ratio_ungated"] = round(ppl_ratio, 4)
        uf["pool5_dkl"] = p5_dkl_list
        uf["pool5_dkl_mean"] = p5_dkl_mean
        uf["bare_old_world_em"] = round(bare_old_qstrip_mean, 4)
        uf["mnt_old_world_em"] = round(old_qs_mean, 4)
        uf["old_world_retention_valid"] = bare_old_qstrip_mean >= 0.20
        uf["old_world_retention"] = old_ret_qs
        fp32_ung_full[run_key] = uf

        # Clean stratified 72/24 dict (genuine fp32 in_db_em/alias_em for -0.025 DECOUPLED_WIN non-inferiority gate!)
        fp32_ung_strat[run_key] = {
            "in_db_prompts": list(in_prompts),
            "in_db_qids": [x["qid"] for x in in_strat],
            "in_db_rels": [x["relation"] for x in in_strat],
            "in_db_em": list(in_exact),
            "in_db_f1": [float(x) for x in in_exact],
            "in_db_em_mean": round(float(np.mean(in_exact)), 4),
            "in_db_f1_mean": round(float(np.mean(in_exact)), 4),
            "alias_item_ids": list(al_ids),
            "alias_prompts": list(al_prompts),
            "alias_qids": [str(a["qid"]) for a in al_strat],
            "alias_same_last_tok": list(al_same),
            "alias_em": list(al_exact),
            "alias_em_mean": round(float(al_ex_arr.mean()), 4),
            "alias_same_em_mean": round(float(al_ex_arr[al_same_arr].mean()), 4),
            "alias_diff_em_mean": round(float(al_ex_arr[~al_same_arr].mean()), 4),
            "pool5_prompts": list(p5_prompts),
            "pool5_dkl": list(p5_dkl_list),
            "pool5_dkl_mean": p5_dkl_mean,
            "prose_passages": list(passages),
            "bare_prose_nlls": [round(float(x), 5) for x in bare_nlls],
            "mnt_prose_nlls": [round(float(x), 5) for x in mnt_nlls],
            "prose_toks": [int(x) for x in bare_toks],
            "ppl_ratio_ungated": round(ppl_ratio, 4),
            "bare_old_world_em": round(bare_old_qstrip_mean, 4),
            "mnt_old_world_em": round(old_qs_mean, 4),
            "old_world_retention_valid": bare_old_qstrip_mean >= 0.20,
            "old_world_retention": old_ret_qs,
            "n_adv_subword_ood": int(orig_ung.get("n_adv_subword_ood", 72)),
        }

        print(
            f"[audit] {run_key}: PPLx_fp32={ppl_ratio:.5f} (bad_nll={n_bad_nll}), dKL={p5_dkl_mean:.4f} | "
            f"IN_72={np.mean(in_exact):.4f} (gpu72={np.mean(gpu_em_72):.4f}, leg24={np.mean(gpu_em_leg24):.4f}) | "
            f"AL_24={al_ex_arr.mean():.4f} (gpu={np.mean(gpu_al_em_24):.4f}) | "
            f"OldRet_qs={old_ret_qs} ({old_qs_mean:.4f}/{bare_old_qstrip_mean:.4f}) | "
            f"oor={in_oor}/{al_oor}/{old_oor} restore={restore_diff:.1e}",
            flush=True,
        )

    out_obj: Dict[str, Any] = {
        "audit": "exp25_cpu_fp32_cartridge_health_stratified",
        "model_id": MODEL_ID,
        "device": "cpu",
        "dtype": "float32",
        "attn_impl": "sdpa",
        "vocab_size": int(len(tok)),
        "wall_seconds": round(time.time() - t0, 2),
        "bare": {
            "n_prose_passages": len(passages),
            "prose_toks": [int(x) for x in bare_toks],
            "bare_prose_nlls": [round(float(x), 5) for x in bare_nlls],
            "bare_ppl": round(bare_ppl, 5) if math.isfinite(bare_ppl) else None,
            "n_old_world_prompts": len(old_prompts),
            "old_world_exact_em_fp32": round(float(np.mean(bare_old_exact)), 4),
            "old_world_qstrip_em_fp32": round(bare_old_qstrip_mean, 4),
            "old_world_n_has_next_question": bare_old_has_q,
            "old_world_out_of_range_tokens": bare_old_oor,
            "old_world_samples": [
                {"gold": g, "pred": p, "exact": e, "qstrip_exact": q}
                for g, p, e, q in list(zip(old_golds, bare_old_preds, bare_old_exact, bare_old_qstrip))[:6]
            ],
        },
        "bands": band_results,
    }
    out_obj["bad_finite"] = _count_bad_finite(out_obj)
    _save_json_readable(args.out, out_obj)
    print(f"[audit] Saved Part 1 -> {args.out} (bad_finite={out_obj['bad_finite']}, wall={out_obj['wall_seconds']}s)", flush=True)

    # Part 2: Pure CPU fp32 Phase 2 gate rescore (fixed routed CAL_THRESH + 5-method n_boot=10000 + stratified -0.025 check)
    if args.rescore_out is not None:
        t_p2 = time.time()
        print("[rescore] Building CPU float32 activation banks (seed=7, full eval)...", flush=True)
        folds = build_disjoint_cal_folds(snap, bench, n_folds=3, seed=7)
        assert folds["all_clean"] is True
        adv_subword_ood = _build_adversarial_subword_ood(snap, tok, max_items=72)
        banks, jl_mat = _build_model_activation_banks(
            model, tok, snap, bench, folds, adv_subword_ood, alias_tagged, smoke=False, seed=7
        )

        runs_full_out: Dict[str, Any] = {}
        strat_check_out: Dict[str, Any] = {}
        for bname in BANDS:
            run_key = f"{bname}_s7"
            wl = band_write_layers[run_key]
            print(f"[rescore] Evaluating {run_key} full-720 (n_boot={args.n_boot})...", flush=True)
            ev_full = _evaluate_all_gates_for_cartridge(
                MODEL_ID, n_l, wl, fp32_ung_full[run_key], banks, jl_mat, smoke=False, n_boot=args.n_boot, seed=7
            )
            uf = fp32_ung_full[run_key]
            runs_full_out[run_key] = {
                "band_name": bname,
                "seed": 7,
                "write_layers": ev_full["write_layers"],
                "l0": ev_full["l0"],
                "c_pre_size": ev_full["c_pre_size"],
                "metadata": band_meta[run_key],
                "ungated_summary": {
                    k: uf[k] for k in (
                        "in_db_em_mean", "in_db_f1_mean", "alias_em_mean",
                        "alias_same_em_mean", "alias_diff_em_mean", "pool5_dkl_mean",
                        "ppl_ratio_ungated", "bare_old_world_em", "mnt_old_world_em",
                        "old_world_retention_valid", "old_world_retention",
                    )
                },
                "mean_max_cos_in_audit": ev_full["mean_max_cos_in_audit"],
                "by_key_mode": ev_full["by_key_mode"],
            }

            print(f"[rescore] Evaluating {run_key} stratified-72 fp32 recall gate (n_boot={args.n_boot_strat})...", flush=True)
            ev_strat = _evaluate_all_gates_for_cartridge(
                MODEL_ID, n_l, wl, fp32_ung_strat[run_key], banks, jl_mat, smoke=False, n_boot=args.n_boot_strat, seed=7
            )
            us = fp32_ung_strat[run_key]
            strat_modes: Dict[str, Any] = {}
            for mode, mblock in ev_strat["by_key_mode"].items():
                ms = mblock["methods"]
                pin_em90 = float(ms["Pinned-Upgraded-1Pass"]["gated_em_90"])
                pin_al90 = float(ms["Pinned-Upgraded-1Pass"]["gated_alias_em_90"])
                in_em_base = float(us["in_db_em_mean"])
                per_m: Dict[str, Any] = {}
                for mk in ("Pinned-Upgraded-1Pass", "Coupled-Best-1Pass", "CAL-Select-k1", "CAL-Select-k2", "JointTapGate-k1", "JointTapGate-k2", "DynamicDepthRouter-Margin"):
                    mv = ms[mk]
                    em90 = float(mv["gated_em_90"])
                    al90 = float(mv["gated_alias_em_90"])
                    per_m[mk] = {
                        "ood_auroc": mv["ood_auroc"],
                        "pool5_auroc": mv["pool5_auroc"],
                        "min_auroc": round(min(float(mv["ood_auroc"]), float(mv["pool5_auroc"])), 4),
                        "gated_em_90": round(em90, 4),
                        "delta_em90_vs_pin_up": round(em90 - pin_em90, 4),
                        "passes_minus_0p025_em90": bool(em90 >= pin_em90 - 0.025),
                        "em_retention_ratio": round(em90 / max(in_em_base, 1e-8), 4),
                        "gated_alias_em_90": round(al90, 4),
                        "delta_al90_vs_pin_up": round(al90 - pin_al90, 4),
                    }
                strat_modes[mode] = {
                    "methods": per_m,
                    "regime_verdicts": mblock["regime_verdicts"],
                    "bootstrap_stats": mblock["bootstrap_stats"],
                }
            strat_check_out[run_key] = {
                "n_in_db": len(us["in_db_em"]),
                "n_alias": len(us["alias_em"]),
                "in_db_em_mean_fp32": us["in_db_em_mean"],
                "alias_em_mean_fp32": us["alias_em_mean"],
                "old_world_retention_qstrip_fp32": us["old_world_retention"],
                "by_key_mode": strat_modes,
            }

        rescore_obj: Dict[str, Any] = {
            "experiment": "exp25_phase2_cpu_fp32_rescore",
            "model_id": MODEL_ID,
            "num_layers": n_l,
            "hidden_size": int(model.config.hidden_size),
            "dtype": "float32",
            "device": "cpu",
            "attn_impl": "sdpa",
            "fixes_applied": [
                "pure_cpu_fp32_activation_banks",
                "pure_cpu_fp32_prose_nlls_and_pool5_dkl",
                "dynamic_depth_router_margin_routed_cal_thresh",
                "bootstrap_cis_all_5_decoupled_methods_n_boot_10000",
                "stratified_72_in_db_24_alias_fp32_recall_non_inferiority_check",
            ],
            "disjoint_cal_audit": {"all_clean": True, "n_cal_null_alias_pairs": len(folds["cal_null_alias_pairs"])},
            "n_adv_subword_ood": len(adv_subword_ood),
            "bare_old_world_qstrip_em_fp32": round(bare_old_qstrip_mean, 4),
            "wall_sec_part2": round(time.time() - t_p2, 2),
            "total_wall_sec": round(time.time() - t0, 2),
            "runs": runs_full_out,
            "stratified_fp32_recall_gate_check": strat_check_out,
        }
        rescore_obj["bad_finite"] = _count_bad_finite(rescore_obj)
        _save_json_readable(args.rescore_out, rescore_obj)
        print(
            f"[rescore] Saved Part 2 -> {args.rescore_out} "
            f"(bad_finite={rescore_obj['bad_finite']}, part2_wall={rescore_obj['wall_sec_part2']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
