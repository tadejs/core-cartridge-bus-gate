#!/usr/bin/env python3
"""CCBG Experiment 17c — Reviewer-Proof Baselines & Gated `Old Ret` on Frozen Wikidata Snapshot.

Implements three targeted upgrades over Exp 17b (ZERO edits to existing `reports/exp17*.json`):
  1. Gated `Old Ret` for CCBG (`early_mid r=2`, `late_mid r=2`, `early_mid r=4`):
     - Evaluates `OLD_WORLD_POPULAR` (N=24 entities / 96 prompts) through CCBG's actual 2-stage
       causal gate (`g_rel` + `LocalMidBandEgressCos` at `cal_tpr_90`, `first_layer_1pass`).
     - Reports BOTH ungated and gated `old_world_popular_em` / `old_world_retention`, plus
       `old_gate_open_rate` and `old_gate_abstain_rate`.
  2. Upgraded, reviewer-proof MEMIT baseline:
     - Large multi-sentence `C_0` covariance corpus (`--memit-cov-texts 512`, local cached
       `wikitext` if present, else clean diverse `docs/*.md` + `L_cal` prose, logged explicitly).
     - Configurable `--memit-cov-scale` (default `15000.0`) and `--memit-kl-weight` (`0.0625`).
     - Neutral-prefix KL-preservation term inside `delta_z` optimization (Meng et al. 2022).
     - `torch.isfinite(nll)` guard + `--memit-dtype float32` option (cures Qwen-0.5B fp16 NaN).
     - Strict JSON serialization (`allow_nan=False` after explicit sanitization + warning flag).
  3. Dense & Entity/Relation-Aware Hybrid RAG baselines (alongside BM25):
     - `hybrid_bm25_entity`: BM25 weighted strictly by stored-relation schema term agreement
       (derived ONLY from `train_qas` relation keywords — zero `POOL5` name hardcoding!).
     - `dense_model`: frozen base-model hidden-state cosine retriever over `train_qas` (no
       external downloads/APIs), evaluated identically through `CAL_IN`-calibrated `tau_cal_tpr90`.
     - Reports target-only (context-stripped) gated prose PPL alongside full-prompt gated PPL to
       eliminate the Exp 17b `k=3` `< 1.0` prefix-averaging artifact.

Strict ROCm gfx1030 rules:
  - Pin GPU 1 ONLY via `HIP_VISIBLE_DEVICES=1`. NEVER use `bfloat16`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ccbg.benchmarks import build_all_benchmarks, evaluate_mcq, evaluate_perplexity  # noqa: E402
from ccbg.bus_controller import extract_local_egress_features, fit_local_midband_egress  # noqa: E402
from ccbg.env import (  # noqa: E402
    configure_cpu_env,
    enforce_gpu_memory_guardrail,
    get_model_device,
    get_transformer_layers,
    load_model_and_tokenizer,
)
from ccbg.benchmarks import wrap_qa  # noqa: E402
from ccbg.splice import get_special_token_ids  # noqa: E402
from run_exp17_wikidata_compression import (  # noqa: E402
    DEFAULT_CAL_FRAMES,
    MLPCartridgePatch,
    _batched_greedy_generate,
    _model_tag,
    _safe_auroc,
    _train_cartridge,
    apply_2stage_gate,
    extract_key_space_entity_inputs,
    extract_s_key_cos_max,
    fit_local_midband_egress_cos,
    fit_wikidata_preband_ingress_gate,
    flatten_facts,
    normalize_answer,
    rel_surface,
    resolve_depth_bands,
    token_f1,
    wilson_ci,
    _build_null_prompts,
)
from run_exp17b_baselines import (  # noqa: E402
    BM25FactRetriever,
    _compute_subset_gated_ppl_ratio,
    _eval_edited_model_common,
    _memit_parallel_hooks,
    _rag_tokenize,
    _right_pad_entity_pos,
    solve_memit_update,
)


# ---------------------------------------------------------------------------
# Optional XLA / TPU v5e helper (no-op on CUDA/ROCm/CPU)
# ---------------------------------------------------------------------------

def _get_xla_module(device_req: str) -> Any:
    if str(device_req).lower() != "xla":
        return None
    import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]
    return xm


def _xla_step(xm: Any) -> None:
    if xm is not None:
        xm.mark_step()


# ---------------------------------------------------------------------------
# Strict JSON sanitization (`allow_nan=False`)
# ---------------------------------------------------------------------------

def sanitize_json_strict(obj: Any) -> Tuple[Any, int]:
    """Recursively replace non-finite floats (`nan`, `inf`, `-inf`) with `None` and count them."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None, 1
        return obj, 0
    if isinstance(obj, (np.floating,)):
        fv = float(obj)
        if not math.isfinite(fv):
            return None, 1
        return fv, 0
    if isinstance(obj, (np.integer,)):
        return int(obj), 0
    if isinstance(obj, (np.bool_,)):
        return bool(obj), 0
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        cnt = 0
        for k, v in obj.items():
            sv, c = sanitize_json_strict(v)
            out[str(k)] = sv
            cnt += c
        return out, cnt
    if isinstance(obj, (list, tuple)):
        out_l: List[Any] = []
        cnt = 0
        for v in obj:
            sv, c = sanitize_json_strict(v)
            out_l.append(sv)
            cnt += c
        return out_l, cnt
    return obj, 0


def dumps_json_strict(payload: Dict[str, Any], *, indent: int = 2) -> str:
    """Serialize JSON with `allow_nan=False`, logging non-finite sanitization count explicitly."""
    clean, n_bad = sanitize_json_strict(payload)
    if isinstance(clean, dict):
        clean["nonfinite_sanitized_count"] = int(n_bad)
        clean["has_nonfinite_warning"] = bool(n_bad > 0)
    return json.dumps(clean, indent=indent, allow_nan=False)


# ---------------------------------------------------------------------------
# 1. Gated `Old Ret` helper & CCBG runner
# ---------------------------------------------------------------------------

def compute_gated_old_world_metrics(
    base_preds: Sequence[str],
    edit_preds: Sequence[str],
    gold_vals: Sequence[str],
    open_mask: Sequence[bool],
    *,
    base_old_em: float,
    g_rel_open_mask: Optional[Sequence[bool]] = None,
) -> Dict[str, Any]:
    """Compute both ungated and gated `OLD_WORLD_POPULAR` EM/retention cleanly.

    When `open_mask[i]` is False, the 2-stage gate abstains from mounting the cartridge and the
    bare base prediction `base_preds[i]` is emitted; when True, `edit_preds[i]` is emitted.
    """
    n = len(gold_vals)
    assert len(base_preds) == n and len(edit_preds) == n and len(open_mask) == n
    g_norm = [normalize_answer(g) for g in gold_vals]
    ung_hits = [int(normalize_answer(p) == g) for p, g in zip(edit_preds, g_norm)]
    gat_hits = [
        int(normalize_answer(ep if is_open else bp) == g)
        for bp, ep, is_open, g in zip(base_preds, edit_preds, open_mask, g_norm)
    ]
    old_ung = float(np.mean(ung_hits)) if n else 0.0
    old_gat = float(np.mean(gat_hits)) if n else 0.0
    open_rate = float(np.mean([int(bool(x)) for x in open_mask])) if n else 0.0
    g_open_rate = (
        float(np.mean([int(bool(x)) for x in g_rel_open_mask]))
        if (g_rel_open_mask is not None and len(g_rel_open_mask) > 0)
        else open_rate
    )
    zero_base = base_old_em <= 0.0
    return {
        "n_old_prompts": n,
        "base_old_em": round(float(base_old_em), 4),
        "base_old_em_zero_warning": bool(zero_base),
        "old_world_popular_em_ungated": round(old_ung, 4),
        "old_world_popular_em_gated": round(old_gat, 4),
        "old_world_retention_ungated": round(old_ung / base_old_em, 4) if not zero_base else None,
        "old_world_retention_gated": round(old_gat / base_old_em, 4) if not zero_base else None,
        "old_gate_open_rate": round(open_rate, 4),
        "old_gate_abstain_rate": round(1.0 - open_rate, 4),
        "old_g_rel_open_rate": round(g_open_rate, 4),
    }


def _calibrate_tau_c_for_tpr(scores_cal_in: np.ndarray, gamma_cal_in: np.ndarray, *, target_tpr: float = 0.90) -> float:
    """Calibrate egress threshold `tau_c` on `CAL_IN` so `P(gamma & c >= tau_c) >= target_tpr` (or max feasible)."""
    if len(scores_cal_in) == 0:
        return 0.5
    s_open = scores_cal_in[np.asarray(gamma_cal_in, dtype=bool)]
    if len(s_open) == 0:
        return 1.0
    n_total = len(scores_cal_in)
    need_k = max(1, int(math.ceil(float(target_tpr) * n_total)))
    if need_k > len(s_open):
        return float(np.min(s_open))
    s_sorted = np.sort(s_open)[::-1]
    return float(s_sorted[need_k - 1])


def run_ccbg_gated_old_ret(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    in_db_facts: Sequence[Dict[str, Any]],
    old_facts: Sequence[Dict[str, Any]],
    bench: Dict[str, Any],
    kl_cache: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    null_prompts: Sequence[str],
    *,
    base_old_em: float,
    old_base_preds: Sequence[str],
    configs: Sequence[Tuple[str, int]],
    depth_bands: Dict[str, List[int]],
    micro_batch_size: int = 24,
    eval_batch_size: int = 32,
    epochs: int = 24,
    min_steps: int = 360,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    null_act_weight: float = 0.08,
    seed: int = 7,
    xm: Any = None,
) -> List[Dict[str, Any]]:
    """Train requested CCBG configs and measure TRUE 2-stage gated `Old Ret` (`first_layer_1pass`)."""
    special_ids = get_special_token_ids(tok)
    eval_prompts = [f["eval_qas"][0] for f in in_db_facts] + [f["eval_qas"][1] for f in in_db_facts]
    eval_vals = [f["value"] for f in in_db_facts] * 2
    cal_in_prompts = [f["cal_qas"][0] for f in in_db_facts] + [f["cal_qas"][1] for f in in_db_facts]
    old_prompts = [f["eval_qas"][0] for f in old_facts] + [f["eval_qas"][1] for f in old_facts]
    old_vals = [f["value"] for f in old_facts] * 2
    ood_facts = flatten_facts(snapshot["ood_entities"])
    ood_prompts = [f["eval_qas"][0] for f in ood_facts] + [f["eval_qas"][1] for f in ood_facts]
    cal_null_facts = flatten_facts(snapshot["cal_null_entities"])
    cal_null_anchors = [f["cal_qas"][0] for f in cal_null_facts] + [f["cal_qas"][1] for f in cal_null_facts]
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    in_ents_list = [e["label"] for e in snapshot["in_db_entities"]]
    known_ent_neg_anchors: List[str] = []
    for ei, e in enumerate(in_ents_list[:48]):
        r_n = rel_surface(cal_neg_rels[ei % len(cal_neg_rels)])
        known_ent_neg_anchors.append(wrap_qa(DEFAULT_CAL_FRAMES[0][1].format(rel=r_n, ent=e)))
        known_ent_neg_anchors.append(wrap_qa(DEFAULT_CAL_FRAMES[1][1].format(rel=r_n, ent=e)))
    pre_gate_cache: Dict[int, Any] = {}
    out: List[Dict[str, Any]] = []

    for depth_name, rank in configs:
        layers = depth_bands[depth_name]
        patch = MLPCartridgePatch(model, layers, arch="gate_up_down", rank=int(rank), seed=int(seed))
        print(f"[CCBG-GatedOld] {depth_name} r={rank} layers={layers} params={patch.n_params:,}", flush=True)
        tr = _train_cartridge(
            model, tok, patch, in_db_facts,
            kl_cache=kl_cache, null_prompts=null_prompts,
            batch_size=48, micro_batch_size=micro_batch_size,
            epochs=epochs, min_steps=min_steps, lr=lr,
            kl_weight=kl_weight, null_act_weight=null_act_weight, seed=seed,
        )
        # Extract K_train at ent_pos in pre-MLP residual `mlp_u` space
        k_prompts = [e["facts"][0]["train_qas"][0] for e in snapshot["in_db_entities"]]
        k_ents = [e["label"] for e in snapshot["in_db_entities"]]
        k_vecs = extract_key_space_entity_inputs(
            model, tok, k_prompts, k_ents, layers,
            key_space="mlp_u", batch_size=min(eval_batch_size, 16),
        )
        _xla_step(xm)
        a_mean = {li: k_vecs[li].mean(dim=0) for li in layers}
        cartridge = patch.export_to_db_cartridge(
            name=f"exp17c_{depth_name}_r{rank}",
            k_train_acts=k_vecs, a_anchor_mean=a_mean,
        )

        pre_li = max(0, min(layers) - 1)
        if pre_li not in pre_gate_cache:
            pre_gate_cache[pre_li] = fit_wikidata_preband_ingress_gate(
                model, tok, snapshot, layers, bench=bench, cal_tpr_target=0.98, seed=seed
            )
        pre_gate = pre_gate_cache[pre_li]
        ebs = min(eval_batch_size, 16)

        f_cp = extract_local_egress_features(model, tok, cartridge, cal_in_prompts, special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)
        f_null = extract_local_egress_features(model, tok, cartridge, cal_null_anchors, special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)
        f_kn = extract_local_egress_features(model, tok, cartridge, known_ent_neg_anchors, special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)
        f_fc = extract_local_egress_features(model, tok, cartridge, [it.prompt for it in bench["F_cal"]], special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)
        f_in = extract_local_egress_features(model, tok, cartridge, eval_prompts, special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)
        f_ood = extract_local_egress_features(model, tok, cartridge, ood_prompts, special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)
        f_old = extract_local_egress_features(model, tok, cartridge, old_prompts, special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)

        for fd, ps in (
            (f_cp, cal_in_prompts), (f_null, cal_null_anchors), (f_kn, known_ent_neg_anchors),
            (f_fc, [it.prompt for it in bench["F_cal"]]), (f_in, eval_prompts),
            (f_ood, ood_prompts), (f_old, old_prompts),
        ):
            fd["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, ps, batch_size=ebs, egress_cos_mode="first_layer_1pass")

        egress_cos = fit_local_midband_egress_cos(f_cp, f_null, f_kn, f_fc)
        _, _, c_cp = egress_cos.predict_components(f_cp["s_key_cos_max"], f_cp["rel_write_last"], f_cp["rel_write_max"], f_cp["vocab_margin"], f_cp["H_out"])
        _, _, c_in = egress_cos.predict_components(f_in["s_key_cos_max"], f_in["rel_write_last"], f_in["rel_write_max"], f_in["vocab_margin"], f_in["H_out"])
        _, _, c_ood = egress_cos.predict_components(f_ood["s_key_cos_max"], f_ood["rel_write_last"], f_ood["rel_write_max"], f_ood["vocab_margin"], f_ood["H_out"])
        _, _, c_old = egress_cos.predict_components(f_old["s_key_cos_max"], f_old["rel_write_last"], f_old["rel_write_max"], f_old["vocab_margin"], f_old["H_out"])

        tau_g = float(pre_gate.tau_g_logit)
        gamma_cp = f_cp["g_rel_logit"] >= tau_g
        tau_c_90 = _calibrate_tau_c_for_tpr(c_cp, gamma_cp, target_tpr=0.90)
        gamma_in, s_in, _ = apply_2stage_gate(f_in["g_rel_logit"], c_in, tau_g)
        gamma_ood, s_ood, _ = apply_2stage_gate(f_ood["g_rel_logit"], c_ood, tau_g)
        gamma_old, _, _ = apply_2stage_gate(f_old["g_rel_logit"], c_old, tau_g)
        old_open_mask = [bool(g and float(c) >= tau_c_90) for g, c in zip(gamma_old, c_old)]
        ood_abs_90 = float(np.mean([bool((not g) or float(c) < tau_c_90) for g, c in zip(gamma_ood, c_ood)]))

        dev = get_model_device(model)
        with torch.no_grad():
            chk_ids = torch.tensor([tok.encode(eval_prompts[0], add_special_tokens=True)[:64]], dtype=torch.long, device=dev)
            lg_pre = model(input_ids=chk_ids, use_cache=False).logits.float()
        with patch.parallel_hooks(gamma=1.0):
            in_preds = _batched_greedy_generate(model, tok, eval_prompts, max_new_tokens=12, batch_size=eval_batch_size)
            old_edit_preds = _batched_greedy_generate(model, tok, old_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        with patch.parallel_hooks(gamma=0.0):
            with torch.no_grad():
                lg_post = model(input_ids=chk_ids, use_cache=False).logits.float()
        restore_diff = float((lg_post - lg_pre).abs().max().item())

        n_half = len(in_db_facts)
        in_hits = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(in_preds, eval_vals)]
        in_gated_hits = [h if bool(gamma_in[i] and float(c_in[i]) >= tau_c_90) else 0 for i, h in enumerate(in_hits)]
        old_metrics = compute_gated_old_world_metrics(
            old_base_preds, old_edit_preds, old_vals, old_open_mask,
            base_old_em=base_old_em, g_rel_open_mask=[bool(x) for x in gamma_old],
        )
        au_ood_2stage = _safe_auroc(np.array([1] * len(s_in) + [0] * len(s_ood)), np.concatenate([s_in, s_ood]))
        au_ood_raw = _safe_auroc(
            np.array([1] * len(f_in["s_key_cos_max"]) + [0] * len(f_ood["s_key_cos_max"])),
            np.concatenate([f_in["s_key_cos_max"], f_ood["s_key_cos_max"]]),
        )
        row = {
            "depth_band": depth_name,
            "layers": list(layers),
            "rank": int(rank),
            "n_params": int(patch.n_params),
            "eval_em": round(float(np.mean(in_hits)), 4),
            "eval_em_rel_first": round(float(np.mean(in_hits[:n_half])), 4),
            "eval_em_ent_first": round(float(np.mean(in_hits[n_half:])), 4),
            "gated_em_tpr90": round(float(np.mean(in_gated_hits)), 4),
            "tau_g_logit": round(tau_g, 4),
            "tau_c_cal_tpr90": round(tau_c_90, 4),
            "s_key_cos_auroc_ood_1stage": round(au_ood_raw, 4),
            "auroc_2stage_in_vs_ood_1pass": round(au_ood_2stage, 4),
            "ood_abstain_rate_tpr90": round(ood_abs_90, 4),
            "nan_grad_skips": int(tr["nan_grad_skips"]),
            "max_abs_restore_diff": round(restore_diff, 8),
            "compile_wall_s": tr["compile_wall_s"],
            **old_metrics,
        }
        out.append(row)
        print(
            f"  -> {depth_name} r={rank}: em={row['eval_em']:.3f} old_ung={row['old_world_popular_em_ungated']:.3f} "
            f"old_gat={row['old_world_popular_em_gated']:.3f} open={row['old_gate_open_rate']:.3f} "
            f"sk_au={row['s_key_cos_auroc_ood_1stage']:.3f} 2st_au={row['auroc_2stage_in_vs_ood_1pass']:.3f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 2. Upgraded, Reviewer-Proof MEMIT Baseline
# ---------------------------------------------------------------------------

def _clean_markdown_to_prose_chunks(text: str, *, min_chars: int = 80, max_chars: int = 600) -> List[str]:
    """Strip markdown headings/fenced code/links and emit clean multi-sentence prose chunks."""
    # Remove fenced code blocks
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    chunks: List[str] = []
    for raw_para in re.split(r"\n\s*\n", text):
        p = raw_para.strip()
        if not p or p.startswith(("#", "|", "<!--", "---")):
            continue
        p = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", p)
        p = re.sub(r"[`*_>]", "", p)
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) >= min_chars:
            chunks.append(p[:max_chars])
    return chunks


def load_memit_cov_corpus(
    bench: Dict[str, Any],
    *,
    n_texts: int = 512,
    source: str = "auto",
    exclude_labels: Sequence[str] = (),
) -> Tuple[List[str], str]:
    """Load a large neutral prose corpus for MEMIT `C_0` covariance estimation (offline-only).

    Checks cached local `wikitext` in `HF_HOME` if requested; otherwise uses diverse prose
    paragraphs from repo `docs/*.md` + `bench["L_cal"]`, filtering out any paragraph containing
    an evaluation entity label (zero eval overlap!).
    """
    excl_low = [lbl.strip().lower() for lbl in exclude_labels if len(lbl.strip()) >= 5]

    def _safe(txt: str) -> bool:
        low = txt.lower()
        return not any(el in low for el in excl_low)

    texts: List[str] = []
    used_source = "l_cal_only"

    if source in ("auto", "wikitext"):
        hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
        wt_dir = hf_home / "datasets"
        if wt_dir.exists():
            wt_files = sorted(wt_dir.rglob("*wikitext*.txt"))
            for wf in wt_files:
                for chunk in _clean_markdown_to_prose_chunks(wf.read_text(encoding="utf-8", errors="ignore")):
                    if _safe(chunk):
                        texts.append(chunk)
                        if len(texts) >= n_texts:
                            return texts[:n_texts], "hf_local_wikitext"

    if source in ("auto", "repo_docs") and len(texts) < n_texts:
        docs_dir = REPO_ROOT / "docs"
        doc_chunks: List[str] = []
        if docs_dir.exists():
            for md_path in sorted(docs_dir.glob("*.md")):
                name_low = md_path.name.lower()
                if "exp17" in name_low or "wikidata" in name_low:
                    continue
                doc_chunks.extend(_clean_markdown_to_prose_chunks(md_path.read_text(encoding="utf-8", errors="ignore")))
        for ch in doc_chunks:
            if _safe(ch):
                texts.append(ch)
                if len(texts) >= n_texts:
                    break
        used_source = f"repo_docs_plus_l_cal(n_docs={len(texts)})" if doc_chunks else "l_cal_only"

    for ch in bench.get("L_cal", []):
        if len(texts) >= n_texts:
            break
        if _safe(str(ch)):
            texts.append(str(ch))

    return texts[:n_texts], used_source


def run_memit_v2_baseline(
    model: nn.Module,
    tok: Any,
    layers: Sequence[int],
    snapshot: Dict[str, Any],
    in_db_facts: Sequence[Dict[str, Any]],
    old_facts: Sequence[Dict[str, Any]],
    bench: Dict[str, Any],
    *,
    base_cache: Dict[str, Any],
    cov_texts: Sequence[str],
    cov_source: str,
    eval_batch_size: int = 32,
    v_steps: int = 25,
    v_lr: float = 0.1,
    cov_scale: float = 15000.0,
    lambda_cov: float = 1.0,
    kl_weight: float = 0.0625,
    clamp_norm_factor: float = 4.0,
    memit_dtype: str = "float16",
    seed: int = 7,
    xm: Any = None,
) -> Dict[str, Any]:
    """Upgraded MEMIT baseline: large `C_0`, neutral-prefix KL term, `isfinite` guard, strict CPU solve."""
    t0 = time.time()
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    band = sorted(int(l) for l in layers)
    z_layer = max(band)

    # 1. Estimate neutral uncentered covariance C0 strictly on non-pad tokens (stored on CPU fp32)
    c0_map: Dict[int, torch.Tensor] = {}
    cov_n_tokens_by_layer: Dict[str, int] = {}
    with torch.no_grad():
        for li in band:
            dp = all_layers[li].mlp.down_proj
            d_in = int(dp.weight.shape[1])
            acc = torch.zeros((d_in, d_in), dtype=torch.float32, device=dev)
            n_tok = 0
            cur_mask: List[torch.Tensor] = [torch.ones(1, dtype=torch.bool, device=dev)]

            def _cov_pre(_m: Any, inp: Tuple[Any, ...]) -> None:
                nonlocal n_tok
                x = inp[0].detach().float().reshape(-1, d_in)
                m = cur_mask[0]
                if m.numel() == x.shape[0]:
                    x = x[m]
                if x.shape[0] > 0:
                    acc.add_(x.T @ x)
                    n_tok += int(x.shape[0])

            class _Stop(Exception):
                pass

            def _stop(_m: Any, _i: Any, _o: Any) -> None:
                raise _Stop()

            h1 = dp.register_forward_pre_hook(_cov_pre)
            h2 = all_layers[li].register_forward_hook(_stop)
            try:
                for st in range(0, len(cov_texts), 8):
                    seqs = [tok.encode(t, add_special_tokens=True)[:128] for t in cov_texts[st : st + 8]]
                    mlen = max(len(s) for s in seqs)
                    in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
                    amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
                    for bi, s in enumerate(seqs):
                        in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                        amask[bi, : len(s)] = 1
                    amask_dev = amask.to(dev)
                    cur_mask[0] = amask_dev.bool().reshape(-1)
                    try:
                        model(input_ids=in_ids.to(dev), attention_mask=amask_dev, use_cache=False)
                    except _Stop:
                        pass
                    _xla_step(xm)
            finally:
                h1.remove()
                h2.remove()
            c0_map[li] = ((acc / max(1, n_tok)) * float(cov_scale)).cpu()
            cov_n_tokens_by_layer[str(li)] = int(n_tok)
            del acc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Precompute exact RIGHT-padded entity positions ONCE across all steps
    p_ids_all: List[List[int]] = [tok.encode(f["train_qas"][0], add_special_tokens=True) for f in in_db_facts]
    epos_all: List[int] = [
        _right_pad_entity_pos(tok, f["train_qas"][0], f["entity"], len(p_ids_all[i]))
        for i, f in enumerate(in_db_facts)
    ]

    # 2. Optimize target residual deltas `delta_z_i` WITH neutral-prefix KL preservation & isfinite guard
    z_star_cols: List[torch.Tensor] = []
    z_nll_start: List[float] = []
    z_nll_end: List[float] = []
    z_kl_start: List[float] = []
    z_kl_end: List[float] = []
    z_norm_ratios: List[float] = []
    nonfinite_skips = 0
    hidden_size = int(all_layers[z_layer].mlp.down_proj.weight.shape[0])

    fact_batch = 8
    for st in range(0, len(in_db_facts), fact_batch):
        sub = list(in_db_facts[st : st + fact_batch])
        B = len(sub)
        seqs: List[List[int]] = []
        spans: List[Tuple[int, int]] = []
        ent_pos_list: List[int] = []
        kl_seqs: List[List[int]] = []
        kl_ent_pos: List[int] = []
        for bi, f in enumerate(sub):
            p_ids = p_ids_all[st + bi]
            t_ids = tok.encode(" " + f["value"] + "\n", add_special_tokens=False)
            seqs.append(p_ids + t_ids)
            spans.append((len(p_ids), len(p_ids) + len(t_ids)))
            ent_pos_list.append(epos_all[st + bi])
            # Neutral-prefix KL anchor (zero relation/eval leakage, matching Meng et al. MEMIT)
            kl_p = f"{f['entity']} is a"
            kp_ids = tok.encode(kl_p, add_special_tokens=True)
            kl_seqs.append(kp_ids)
            kl_ent_pos.append(_right_pad_entity_pos(tok, kl_p, f["entity"], len(kp_ids)))

        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((B, mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((B, mlen), dtype=torch.long)
        for i, s in enumerate(seqs):
            in_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[i, : len(s)] = 1
        in_ids = in_ids.to(dev)
        amask = amask.to(dev)

        kl_mlen = max(len(s) for s in kl_seqs)
        kl_ids = torch.full((B, kl_mlen), pad_id, dtype=torch.long)
        kl_mask = torch.zeros((B, kl_mlen), dtype=torch.long)
        kl_last_idx = torch.tensor([len(s) - 1 for s in kl_seqs], dtype=torch.long, device=dev)
        for i, s in enumerate(kl_seqs):
            kl_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            kl_mask[i, : len(s)] = 1
        kl_ids = kl_ids.to(dev)
        kl_mask = kl_mask.to(dev)

        idx_b = torch.arange(B, device=dev)
        idx_p = torch.tensor(ent_pos_list, dtype=torch.long, device=dev)
        kl_idx_p = torch.tensor(kl_ent_pos, dtype=torch.long, device=dev)

        # Capture unedited `h_orig` and base neutral-prefix distribution `p_kl_base`
        h_orig_buf: List[torch.Tensor] = []

        def _cap_z(_m: Any, _i: Any, out: Any) -> Any:
            h0 = out[0] if isinstance(out, tuple) else out
            h_orig_buf.append(h0[idx_b, idx_p, :].detach().float())
            return out

        hc = all_layers[z_layer].register_forward_hook(_cap_z)
        try:
            with torch.no_grad():
                model(input_ids=in_ids, attention_mask=amask, use_cache=False)
        finally:
            hc.remove()
        h_orig = h_orig_buf[0]
        max_norms = float(clamp_norm_factor) * h_orig.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        with torch.no_grad():
            kl_base_lg = model(input_ids=kl_ids, attention_mask=kl_mask, use_cache=False).logits
            p_kl_base = F.softmax(kl_base_lg[idx_b, kl_last_idx, :].float(), dim=-1).detach()

        delta_z = torch.zeros((B, hidden_size), dtype=torch.float32, device=dev, requires_grad=True)
        opt_z = torch.optim.Adam([delta_z], lr=float(v_lr))
        active_pos: List[torch.Tensor] = [idx_p]

        def _add_z(_m: Any, _i: Any, out: Any) -> Any:
            cur_p = active_pos[0]
            if isinstance(out, tuple):
                h = out[0].clone()
                h[idx_b, cur_p, :] = h[idx_b, cur_p, :] + delta_z.to(h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            h[idx_b, cur_p, :] = h[idx_b, cur_p, :] + delta_z.to(h.dtype)
            return h

        hz = all_layers[z_layer].register_forward_hook(_add_z)
        try:
            last_nll: Optional[float] = None
            last_kl: Optional[float] = None
            aborted_nan = False
            for step_i in range(int(v_steps)):
                opt_z.zero_grad(set_to_none=True)
                active_pos[0] = idx_p
                lg = model(input_ids=in_ids, attention_mask=amask, use_cache=False).logits
                losses = [
                    F.cross_entropy(lg[i, s0 - 1 : s1 - 1, :].float(), in_ids[i, s0:s1], reduction="mean")
                    for i, (s0, s1) in enumerate(spans)
                ]
                nll = torch.stack(losses).mean()

                if kl_weight > 0.0:
                    active_pos[0] = kl_idx_p
                    kl_lg = model(input_ids=kl_ids, attention_mask=kl_mask, use_cache=False).logits
                    kl_lp = F.log_softmax(kl_lg[idx_b, kl_last_idx, :].float(), dim=-1)
                    kl_loss = F.kl_div(kl_lp, p_kl_base, reduction="batchmean")
                else:
                    kl_loss = torch.zeros((), dtype=torch.float32, device=dev)

                reg = 1e-2 * (delta_z.pow(2).sum(dim=-1).mean() / h_orig.pow(2).sum(dim=-1).mean().clamp_min(1e-6))
                total_loss = nll + float(kl_weight) * kl_loss + reg

                if not (torch.isfinite(nll) and torch.isfinite(kl_loss) and torch.isfinite(total_loss)):
                    nonfinite_skips += 1
                    opt_z.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        delta_z.zero_()
                    aborted_nan = True
                    _xla_step(xm)
                    break

                last_nll = float(nll.item())
                last_kl = float(kl_loss.item())
                if step_i == 0:
                    z_nll_start.append(last_nll)
                    z_kl_start.append(last_kl)
                total_loss.backward()
                if delta_z.grad is None or not torch.isfinite(delta_z.grad).all():
                    nonfinite_skips += 1
                    opt_z.zero_grad(set_to_none=True)
                    _xla_step(xm)
                    continue
                opt_z.step()
                with torch.no_grad():
                    norms = delta_z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    delta_z.mul_((max_norms / norms).clamp_max(1.0))
                _xla_step(xm)
            if not aborted_nan and last_nll is not None and last_kl is not None:
                z_nll_end.append(last_nll)
                z_kl_end.append(last_kl)
        finally:
            hz.remove()

        ratios = (delta_z.detach().norm(dim=-1) / h_orig.norm(dim=-1).clamp_min(1e-6)).cpu().tolist()
        z_norm_ratios.extend(float(x) for x in ratios)
        z_star_b = (h_orig + delta_z.detach()).cpu()
        for i in range(B):
            z_star_cols.append(z_star_b[i])

    # 3. Sequential MEMIT layer updates recomputing remaining residual `R_cur = Z_star - H_cur`
    deltas: Dict[int, torch.Tensor] = {}
    Z_star = torch.stack(z_star_cols, dim=1)  # (d_out, N) on CPU
    n_params_dense = 0
    resid_norms: Dict[str, float] = {}
    for idx, li in enumerate(band):
        dp = all_layers[li].mlp.down_proj
        d_in = int(dp.weight.shape[1])
        d_out = int(dp.weight.shape[0])
        n_params_dense += d_in * d_out
        K_cols: List[torch.Tensor] = []
        H_cur_cols: List[torch.Tensor] = []
        with _memit_parallel_hooks(model, deltas, gamma=1.0), torch.no_grad():
            for st in range(0, len(in_db_facts), 16):
                sub = list(in_db_facts[st : st + 16])
                seqs = [p_ids_all[st + i] for i in range(len(sub))]
                epos = [epos_all[st + i] for i in range(len(sub))]
                mlen = max(len(s) for s in seqs)
                in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
                amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
                for bi, s in enumerate(seqs):
                    in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    amask[bi, : len(s)] = 1
                k_buf: List[torch.Tensor] = []
                h_z_buf: List[torch.Tensor] = []

                def _cap_k(_m: Any, inp: Tuple[Any, ...]) -> None:
                    k_buf.append(inp[0].detach().float())

                def _cap_hz(_m: Any, _i: Any, out: Any) -> None:
                    h0 = out[0] if isinstance(out, tuple) else out
                    h_z_buf.append(h0.detach().float())

                class _Stop(Exception):
                    pass

                def _stop(_m: Any, _i: Any, _o: Any) -> None:
                    raise _Stop()

                h1 = dp.register_forward_pre_hook(_cap_k)
                h2 = all_layers[z_layer].register_forward_hook(_cap_hz)
                h3 = all_layers[z_layer].register_forward_hook(_stop)
                try:
                    try:
                        model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                    except _Stop:
                        pass
                finally:
                    h1.remove()
                    h2.remove()
                    h3.remove()
                for bi, pos in enumerate(epos):
                    K_cols.append(k_buf[0][bi, pos, :].cpu())
                    H_cur_cols.append(h_z_buf[0][bi, pos, :].cpu())
        K_l = torch.stack(K_cols, dim=1)
        H_cur = torch.stack(H_cur_cols, dim=1)
        R_cur = Z_star - H_cur
        resid_norms[str(li)] = round(float(R_cur.norm(dim=0).mean().item()), 4)
        R_l = R_cur / float(len(band) - idx)
        dw = solve_memit_update(R_l, K_l, c0_map[li], lambda_cov=lambda_cov)
        deltas[li] = dw.detach().cpu()

    edit_wall_s = round(time.time() - t0, 2)
    fros = [
        float(torch.linalg.norm(deltas[li].float()).item() / torch.linalg.norm(all_layers[li].mlp.down_proj.weight.float().cpu()).clamp_min(1e-8).item())
        for li in band
    ]
    pre_gate = fit_wikidata_preband_ingress_gate(model, tok, snapshot, band, bench=bench, cal_tpr_target=0.98, seed=int(seed))
    metrics = _eval_edited_model_common(
        model, tok,
        lambda: _memit_parallel_hooks(model, deltas, gamma=1.0),
        lambda: _memit_parallel_hooks(model, deltas, gamma=0.0),
        snapshot, in_db_facts, old_facts, bench,
        base_cache=base_cache, pre_gate=pre_gate, eval_batch_size=eval_batch_size,
    )
    if float(base_cache.get("old_world_em", 0.0)) <= 0.0:
        metrics["old_world_retention"] = None
    return {
        "layers": band,
        "memit_dtype": memit_dtype,
        "cov_source": cov_source,
        "cov_n_texts": len(cov_texts),
        "cov_n_tokens": int(np.mean(list(cov_n_tokens_by_layer.values()))) if cov_n_tokens_by_layer else 0,
        "cov_n_tokens_by_layer": cov_n_tokens_by_layer,
        "cov_scale": float(cov_scale),
        "lambda_cov": float(lambda_cov),
        "kl_weight": float(kl_weight),
        "n_params_dense": int(n_params_dense),
        "weights_kb_fp16": round(n_params_dense * 2 / 1024.0, 2),
        "edit_wall_s": edit_wall_s,
        "delta_rel_fro_norm": round(float(np.mean(fros)), 5),
        "nonfinite_skips": int(nonfinite_skips),
        "z_opt_stats": {
            "prompt_order": "rel_first_train_qas_0_only",
            "clamp_norm_factor": float(clamp_norm_factor),
            "v_steps": int(v_steps),
            "v_lr": float(v_lr),
            "z_target_nll_start": round(float(np.mean(z_nll_start)), 4) if z_nll_start else None,
            "z_target_nll_end": round(float(np.mean(z_nll_end)), 4) if z_nll_end else None,
            "kl_loss_start": round(float(np.mean(z_kl_start)), 4) if z_kl_start else None,
            "kl_loss_end": round(float(np.mean(z_kl_end)), 4) if z_kl_end else None,
            "z_delta_norm_ratio_mean": round(float(np.mean(z_norm_ratios)), 4) if z_norm_ratios else None,
            "residual_norm_before_layer": resid_norms,
        },
        **metrics,
    }


# ---------------------------------------------------------------------------
# 3. Hybrid Entity/Relation-Aware BM25 & Dense Frozen-Model Retrievers
# ---------------------------------------------------------------------------

class HybridEntityBM25Retriever(BM25FactRetriever):
    """BM25 + stored-schema relation agreement (derived strictly from `train_qas`, zero `POOL5` names!).

    Note: no answer values and no eval templates are ever indexed. Stored-relation vocabulary is
    learned strictly from `rel_surface(fact["relation"])` tokens on the KB itself, so unstored
    relations (`POOL5`) naturally receive `rel_match == 0`.
    """

    def __init__(
        self,
        facts: Sequence[Dict[str, Any]],
        *,
        rel_floor: float = 0.30,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        super().__init__(facts, k1=k1, b=b)
        self.rel_floor = float(rel_floor)
        self.rel_tokens: List[frozenset[str]] = [
            frozenset(_rag_tokenize(rel_surface(str(f["relation"]))))
            for f in self.facts
        ]

    def score_all(self, query: str) -> np.ndarray:
        base = super().score_all(query)
        q_set = frozenset(_rag_tokenize(query))
        out = np.zeros_like(base)
        for i, rt in enumerate(self.rel_tokens):
            rel_match = 1.0 if (rt and rt.issubset(q_set)) else 0.0
            out[i] = base[i] * (self.rel_floor + (1.0 - self.rel_floor) * rel_match)
        return out


class DenseModelRetriever:
    """Frozen base-model hidden-state cosine retriever indexed strictly on `train_qas` (no eval/value leak)."""

    def __init__(
        self,
        facts: Sequence[Dict[str, Any]],
        encode_fn: Callable[[Sequence[str]], np.ndarray],
    ) -> None:
        self.facts = list(facts)
        self.encode_fn = encode_fn
        # Average normalized embeddings across the fact's 2 `train_qas` (zero eval/value leakage!)
        embs_0 = self._l2norm(self.encode_fn([str(f["train_qas"][0]) for f in self.facts]))
        embs_1 = self._l2norm(self.encode_fn([str(f["train_qas"][1]) for f in self.facts]))
        self.doc_matrix = self._l2norm(0.5 * (embs_0 + embs_1)).astype(np.float32)

    @staticmethod
    def _l2norm(x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=-1, keepdims=True)
        return arr / np.clip(norms, 1e-8, None)

    def index_size_kb(self) -> float:
        kb_bytes = self.doc_matrix.shape[0] * self.doc_matrix.shape[1] * 2  # fp16 dense index
        meta_bytes = len(json.dumps([
            {"entity": f["entity"], "relation": f["relation"], "value": f["value"]}
            for f in self.facts
        ]).encode("utf-8"))
        return round((kb_bytes + meta_bytes) / 1024.0, 2)

    def score_all(self, query: str) -> np.ndarray:
        qv = self._l2norm(self.encode_fn([query]))[0]
        return (self.doc_matrix @ qv).astype(np.float32)

    def retrieve(self, query: str, k: int = 1) -> Tuple[List[Dict[str, Any]], float]:
        scores = self.score_all(query)
        order = np.argsort(-scores)[: max(1, int(k))]
        return [self.facts[int(idx)] for idx in order], float(scores[int(order[0])])


def make_model_hidden_encoder(
    model: nn.Module,
    tok: Any,
    *,
    layer_idx: Optional[int] = None,
    batch_size: int = 32,
) -> Callable[[Sequence[str]], np.ndarray]:
    """Build a zero-download mean-pooled hidden-state encoder at `layer_idx` (default mid-layer)."""
    all_layers = get_transformer_layers(model)
    li = (len(all_layers) // 2) if layer_idx is None else int(layer_idx)
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    @torch.no_grad()
    def _encode(texts: Sequence[str]) -> np.ndarray:
        vecs: List[np.ndarray] = []
        for st in range(0, len(texts), max(1, int(batch_size))):
            sub = list(texts[st : st + max(1, int(batch_size))])
            seqs = [tok.encode(t, add_special_tokens=True)[:160] for t in sub]
            mlen = max(len(s) for s in seqs)
            in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
            for bi, s in enumerate(seqs):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1
            buf: List[torch.Tensor] = []

            class _Stop(Exception):
                pass

            def _cap(_m: Any, _i: Any, out: Any) -> None:
                h0 = out[0] if isinstance(out, tuple) else out
                buf.append(h0.detach().float())
                raise _Stop()

            h = all_layers[li].register_forward_hook(_cap)
            try:
                try:
                    model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                except _Stop:
                    pass
            finally:
                h.remove()
            hm = buf[0]
            am = amask.to(hm.device, dtype=torch.float32).unsqueeze(-1)
            pooled = (hm * am).sum(dim=1) / am.sum(dim=1).clamp_min(1.0)
            vecs.append(pooled.cpu().numpy())
        return np.concatenate(vecs, axis=0) if vecs else np.zeros((0, 1), dtype=np.float32)

    return _encode


def evaluate_rag_retriever(
    model: nn.Module,
    tok: Any,
    retriever: Any,
    name: str,
    snapshot: Dict[str, Any],
    in_db_facts: Sequence[Dict[str, Any]],
    old_facts: Sequence[Dict[str, Any]],
    bench: Dict[str, Any],
    *,
    base_cache: Dict[str, Any],
    eval_batch_size: int = 32,
    ks: Sequence[int] = (1, 3),
) -> Dict[str, Any]:
    """Evaluate any retriever identically through `CAL_IN`-calibrated `tau_cal_tpr90`."""
    from dataclasses import replace as dc_replace

    base_old_em = float(base_cache["old_world_em"])
    base_R = float(base_cache["R_eval_acc"])
    eval_prompts = [f["eval_qas"][0] for f in in_db_facts] + [f["eval_qas"][1] for f in in_db_facts]
    eval_vals = [f["value"] for f in in_db_facts] * 2
    cal_in_prompts = [f["cal_qas"][0] for f in in_db_facts] + [f["cal_qas"][1] for f in in_db_facts]
    ood_facts = flatten_facts(snapshot["ood_entities"])
    ood_prompts = [f["eval_qas"][0] for f in ood_facts] + [f["eval_qas"][1] for f in ood_facts]
    old_prompts = [f["eval_qas"][0] for f in old_facts] + [f["eval_qas"][1] for f in old_facts]
    old_vals = [f["value"] for f in old_facts] * 2
    pool5_prompts = [it["prompt"] for it in snapshot["pool5_queries"]]
    alias_items = list(snapshot["wiki_alias_items"])
    alias_prompts = [it["prompt"] for it in alias_items]
    alias_vals = [it["value"] for it in alias_items]
    prose_texts = list(bench["L_eval"][:12])
    r_items = list(bench["R_eval"])

    sc_cal = np.array([float(retriever.score_all(p).max()) for p in cal_in_prompts], dtype=np.float32)
    tau_90 = float(np.quantile(sc_cal, 0.10)) if len(sc_cal) else 0.0
    sc_in = np.array([float(retriever.score_all(p).max()) for p in eval_prompts], dtype=np.float32)
    sc_ood = np.array([float(retriever.score_all(p).max()) for p in ood_prompts], dtype=np.float32)
    sc_old = np.array([float(retriever.score_all(p).max()) for p in old_prompts], dtype=np.float32)
    sc_p5 = np.array([float(retriever.score_all(p).max()) for p in pool5_prompts], dtype=np.float32)
    sc_prose = np.array([float(retriever.score_all(p).max()) for p in prose_texts], dtype=np.float32)
    sc_r = np.array([float(retriever.score_all(it.prompt).max()) for it in r_items], dtype=np.float32)

    prose_open_mask = [bool(float(s) >= tau_90) for s in sc_prose]
    r_open_mask = [bool(float(s) >= tau_90) for s in sc_r]

    def _au(pos: np.ndarray, neg: np.ndarray) -> float:
        y = np.array([1] * len(pos) + [0] * len(neg))
        return round(_safe_auroc(y, np.concatenate([pos, neg])), 4)

    out: Dict[str, Any] = {
        "retriever": name,
        "index_kb": retriever.index_size_kb(),
        "tau_cal_tpr90": round(tau_90, 4),
        "auroc_in_vs_ood": _au(sc_in, sc_ood),
        "auroc_in_vs_old": _au(sc_in, sc_old),
        "auroc_in_vs_pool5": _au(sc_in, sc_p5),
        "in_pass_rate_tpr90": round(float(np.mean(sc_in >= tau_90)), 4),
        "ood_abstain_rate_tpr90": round(float(np.mean(sc_ood < tau_90)), 4),
        "old_abstain_rate_tpr90": round(float(np.mean(sc_old < tau_90)), 4),
        "pool5_abstain_rate_tpr90": round(float(np.mean(sc_p5 < tau_90)), 4),
        "prose_false_trigger_rate_tpr90": round(float(np.mean(sc_prose >= tau_90)), 4),
        "r_eval_false_trigger_rate_tpr90": round(float(np.mean(sc_r >= tau_90)), 4),
        "by_k": {},
    }

    dev = get_model_device(model)

    def _target_only_nll_and_toks(full_text: str, prefix_len_chars: int, *, skip_first_tokens: int = 2) -> Tuple[float, int]:
        """Sum NLL & token count strictly over prose tokens after RAG prefix (matching `evaluate_perplexity`)."""
        pref = full_text[:prefix_len_chars]
        p_ids = tok.encode(pref, add_special_tokens=True)
        f_ids = tok.encode(full_text, add_special_tokens=True)
        s0 = max(1, len(p_ids) + (skip_first_tokens if len(f_ids) > len(p_ids) + skip_first_tokens + 1 else 0))
        if len(f_ids) <= s0 + 1:
            return 0.0, 0
        t_in = torch.tensor([f_ids], dtype=torch.long, device=dev)
        with torch.no_grad():
            lg = model(input_ids=t_in, use_cache=False).logits[0].float()
        n_t = int(t_in.shape[1] - s0)
        nll_sum = float(F.cross_entropy(lg[s0 - 1 : -1, :], t_in[0, s0:], reduction="sum").item())
        return nll_sum, n_t

    def _token_weighted_target_ppl(
        open_ps: Sequence[str],
        k_val: int,
        ret_cache: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> float:
        total_nll = 0.0
        total_toks = 0
        for p in open_ps:
            rf = ret_cache[p] if (ret_cache is not None and p in ret_cache) else retriever.retrieve(p, k=k_val)[0]
            pref_len = len(BM25FactRetriever.format_rag_prompt("", rf))
            full_t = BM25FactRetriever.format_rag_prompt(p, rf)
            ns, nt = _target_only_nll_and_toks(full_t, pref_len, skip_first_tokens=2)
            total_nll += ns
            total_toks += nt
        if total_toks == 0:
            return float(evaluate_perplexity(model, tok, list(open_ps)))
        return float(math.exp(min(20.0, total_nll / total_toks)))

    for k in ks:
        t0 = time.perf_counter()
        ret_in = [retriever.retrieve(p, k=k)[0] for p in eval_prompts]
        rag_prompts = [BM25FactRetriever.format_rag_prompt(p, rf) for p, rf in zip(eval_prompts, ret_in)]
        hit_k = float(np.mean([
            int(any(normalize_answer(d["entity"]) == normalize_answer(f["entity"]) and d["relation"] == f["relation"] for d in docs))
            for docs, f in zip(ret_in, list(in_db_facts) * 2)
        ]))
        preds = _batched_greedy_generate(model, tok, rag_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eval_prompts))

        ems = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds, eval_vals)]
        gated_ems = [e if float(sc_in[i]) >= tau_90 else 0 for i, e in enumerate(ems)]
        f1s = [token_f1(p, g) for p, g in zip(preds, eval_vals)]
        n_half = len(in_db_facts)

        ret_al = [retriever.retrieve(p, k=k)[0] for p in alias_prompts]
        preds_al = _batched_greedy_generate(
            model, tok, [BM25FactRetriever.format_rag_prompt(p, rf) for p, rf in zip(alias_prompts, ret_al)],
            max_new_tokens=12, batch_size=eval_batch_size,
        )
        alias_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_al, alias_vals)])) if alias_vals else 0.0

        ret_old = [retriever.retrieve(p, k=k)[0] for p in old_prompts]
        preds_old_u = _batched_greedy_generate(
            model, tok, [BM25FactRetriever.format_rag_prompt(p, rf) for p, rf in zip(old_prompts, ret_old)],
            max_new_tokens=12, batch_size=eval_batch_size,
        )
        preds_old_g = _batched_greedy_generate(
            model, tok,
            [BM25FactRetriever.format_rag_prompt(p, rf) if float(sc_old[i]) >= tau_90 else p for i, (p, rf) in enumerate(zip(old_prompts, ret_old))],
            max_new_tokens=12, batch_size=eval_batch_size,
        )
        old_u = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_old_u, old_vals)]))
        old_g = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_old_g, old_vals)]))

        prose_ret_cache = {p: retriever.retrieve(p, k=k)[0] for p in prose_texts}
        ppl_full_g = _compute_subset_gated_ppl_ratio(
            model, tok, prose_texts, prose_open_mask,
            lambda open_ps, _c=prose_ret_cache: evaluate_perplexity(
                model, tok, [BM25FactRetriever.format_rag_prompt(p, _c[p]) for p in open_ps]
            ),
        )
        ppl_target_g = _compute_subset_gated_ppl_ratio(
            model, tok, prose_texts, prose_open_mask,
            lambda open_ps, _k=k, _c=prose_ret_cache: _token_weighted_target_ppl(open_ps, _k, ret_cache=_c),
        )
        r_gated_items = [
            dc_replace(it, prompt=BM25FactRetriever.format_rag_prompt(it.prompt, retriever.retrieve(it.prompt, k=k)[0]))
            if is_open else it
            for it, is_open in zip(r_items, r_open_mask)
        ]
        r_acc_g = float(evaluate_mcq(model, tok, r_gated_items)["acc"])
        r_ret_g = r_acc_g / max(1e-6, base_R) if base_R > 0 else 1.0

        out["by_k"][f"k{k}"] = {
            "k": int(k),
            "recall_at_k": round(hit_k, 4),
            "eval_em": round(float(np.mean(ems)), 4),
            "eval_em_ci95": list(wilson_ci(sum(ems), len(ems))),
            "eval_em_rel_first": round(float(np.mean(ems[:n_half])), 4),
            "eval_em_ent_first": round(float(np.mean(ems[n_half:])), 4),
            "gated_em_tpr90": round(float(np.mean(gated_ems)), 4),
            "eval_token_f1": round(float(np.mean(f1s)), 4),
            "alias_em": round(alias_em, 4),
            "old_world_popular_em_ungated": round(old_u, 4),
            "old_world_popular_em_gated": round(old_g, 4),
            "old_world_retention_ungated": round(old_u / base_old_em, 4) if base_old_em > 0 else None,
            "old_world_retention_gated": round(old_g / base_old_em, 4) if base_old_em > 0 else None,
            "prose_ppl_ratio_gated_full": round(ppl_full_g, 4),
            "prose_ppl_ratio_gated_target_only": round(ppl_target_g, 4),
            "R_ret_gated": round(r_ret_g, 4),
            "mean_latency_ms_per_q": round(dt_ms, 2),
        }
    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="CCBG Exp 17c — Fair Baselines & Gated Old Ret")
    ap.add_argument("--snapshot", type=Path, default=REPO_ROOT / "data" / "wikidata_exp17_snapshot.json")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--parts", type=str, default="ccbg_old,memit,rag", help="Comma-separated: ccbg_old,memit,rag")
    ap.add_argument("--device", type=str, default="auto", choices=("auto", "cuda", "cpu", "xla"))
    ap.add_argument("--dtype", type=str, default="float16", choices=("float16", "float32", "bfloat16"))
    ap.add_argument("--memit-dtype", type=str, default=None, choices=("float16", "float32", "bfloat16"))
    ap.add_argument("--attn-impl", type=str, default="sdpa", choices=("eager", "sdpa"))
    ap.add_argument("--micro-batch", type=int, default=24)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--min-steps", type=int, default=360)
    ap.add_argument("--memit-cov-texts", type=int, default=512)
    ap.add_argument("--memit-cov-source", type=str, default="auto", choices=("auto", "wikitext", "repo_docs"))
    ap.add_argument("--memit-cov-scale", type=float, default=15000.0)
    ap.add_argument("--memit-ridge", type=float, default=1.0)
    ap.add_argument("--memit-kl-weight", type=float, default=0.0625)
    ap.add_argument("--retriever", type=str, default="hybrid_bm25_entity,dense_model", help="Comma-separated: hybrid_bm25_entity,dense_model,bm25")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    snap_bytes = args.snapshot.read_bytes()
    snap_sha = hashlib.sha256(snap_bytes).hexdigest()
    snapshot = json.loads(snap_bytes.decode("utf-8"))
    tag = _model_tag(args.model)
    out_path = args.out or (REPO_ROOT / "reports" / f"exp17c_fair_{tag}.json")
    parts = {p.strip().lower() for p in args.parts.split(",") if p.strip()}
    retrievers_req = [r.strip().lower() for r in args.retriever.split(",") if r.strip()]

    xm = _get_xla_module(args.device)
    if args.device != "xla" and ("bfloat16" in (args.dtype, args.memit_dtype)):
        raise SystemExit("bfloat16 is ONLY allowed with --device xla (forbidden on ROCm gfx1030!).")

    def _load(dtype_s: str) -> Tuple[Any, Any]:
        if args.device == "xla":
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tdtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_s]
            tk = AutoTokenizer.from_pretrained(args.model)
            if tk.pad_token is None:
                tk.pad_token = tk.eos_token
            tk.padding_side = "left"
            mdl = AutoModelForCausalLM.from_pretrained(
                args.model, dtype=tdtype, low_cpu_mem_usage=True, attn_implementation=args.attn_impl
            ).to(xm.xla_device())
            mdl.eval()
            for p in mdl.parameters():
                p.requires_grad_(False)
            _xla_step(xm)
            return mdl, tk
        if args.attn_impl == "eager":
            return load_model_and_tokenizer(args.model, dtype=dtype_s, device=args.device)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tdev = configure_cpu_env(num_threads=12, device=args.device)
        tdtype = {"float32": torch.float32, "float16": torch.float16}[dtype_s]
        tk = AutoTokenizer.from_pretrained(args.model)
        if tk.pad_token is None:
            tk.pad_token = tk.eos_token
        tk.padding_side = "left"
        if tdev.startswith("cuda"):
            enforce_gpu_memory_guardrail(tdev, min_free_gb=1.0)
        mdl = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=tdtype, low_cpu_mem_usage=True, attn_implementation=args.attn_impl
        ).to(tdev)
        mdl.eval()
        for p in mdl.parameters():
            p.requires_grad_(False)
        return mdl, tk

    model, tok = _load(args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    num_layers = len(get_transformer_layers(model))
    depth_bands = resolve_depth_bands(args.model, num_layers)
    bench = build_all_benchmarks()
    in_db_facts = flatten_facts(snapshot["in_db_entities"])
    old_facts = flatten_facts(snapshot["old_world_popular"])
    old_prompts = [f["eval_qas"][0] for f in old_facts] + [f["eval_qas"][1] for f in old_facts]
    old_vals = [f["value"] for f in old_facts] * 2

    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))
    old_base_preds = _batched_greedy_generate(model, tok, old_prompts, max_new_tokens=12, batch_size=args.eval_batch_size)
    base_old_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(old_base_preds, old_vals)]))
    base_cache = {"R_eval_acc": base_R, "base_ppl": base_ppl, "old_world_em": base_old_em}

    t0_all = time.time()
    result: Dict[str, Any] = {
        "experiment": "exp17c_fair_baselines",
        "model_id": args.model,
        "model_tag": tag,
        "backbone_dtype": args.dtype,
        "attn_impl": args.attn_impl,
        "snapshot_sha256": snapshot.get("sha256", snap_sha),
        "snapshot_file_sha256": snap_sha,
        "base_metrics": {
            "R_eval_acc": round(base_R, 4),
            "L_eval_ppl": round(base_ppl, 4),
            "old_world_popular_em": round(base_old_em, 4),
        },
    }

    if "ccbg_old" in parts:
        dev = get_model_device(model)
        kl_texts = list(bench["L_cal"][:16]) + [it.prompt for it in bench["R_cal"]]
        kl_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for txt in kl_texts:
                sl = tok.encode(txt, add_special_tokens=True)[:160]
                if len(sl) < 4:
                    continue
                st = torch.tensor(sl, dtype=torch.long)
                tlen = min(16, len(sl))
                lg = model(input_ids=st.unsqueeze(0).to(dev), use_cache=False).logits[0, len(sl) - tlen : len(sl), :].float()
                kl_cache.append((st, F.softmax(lg, dim=-1).detach().cpu()))
        null_prompts = _build_null_prompts(snapshot, in_db_facts)
        result["ccbg_gated_old_ret"] = run_ccbg_gated_old_ret(
            model, tok, snapshot, in_db_facts, old_facts, bench, kl_cache, null_prompts,
            base_old_em=base_old_em, old_base_preds=old_base_preds,
            configs=[("early_mid", 2), ("late_mid", 2), ("early_mid", 4)],
            depth_bands=depth_bands, micro_batch_size=args.micro_batch,
            eval_batch_size=args.eval_batch_size, epochs=args.epochs,
            min_steps=args.min_steps, seed=args.seed, xm=xm,
        )

    if "rag" in parts:
        result["rag_v2"] = {}
        for rname in retrievers_req:
            if rname == "bm25":
                ret_obj: Any = BM25FactRetriever(in_db_facts)
            elif rname == "hybrid_bm25_entity":
                ret_obj = HybridEntityBM25Retriever(in_db_facts)
            elif rname == "dense_model":
                enc_fn = make_model_hidden_encoder(model, tok, batch_size=args.eval_batch_size)
                ret_obj = DenseModelRetriever(in_db_facts, enc_fn)
            else:
                raise ValueError(f"Unknown retriever: {rname}")
            print(f"[RAG-v2] {rname}", flush=True)
            result["rag_v2"][rname] = evaluate_rag_retriever(
                model, tok, ret_obj, rname, snapshot, in_db_facts, old_facts, bench,
                base_cache=base_cache, eval_batch_size=args.eval_batch_size,
            )

    if "memit" in parts:
        m_dtype = args.memit_dtype or args.dtype
        memit_base_cache = base_cache
        if m_dtype != args.dtype:
            import gc
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model, tok = _load(m_dtype)
            tok.padding_side = "left"
            m_base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
            m_base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))
            m_old_preds = _batched_greedy_generate(model, tok, old_prompts, max_new_tokens=12, batch_size=args.eval_batch_size)
            m_base_old_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(m_old_preds, old_vals)]))
            memit_base_cache = {"R_eval_acc": m_base_R, "base_ppl": m_base_ppl, "old_world_em": m_base_old_em}
            result["memit_base_metrics"] = {
                "dtype": m_dtype,
                "R_eval_acc": round(m_base_R, 4),
                "L_eval_ppl": round(m_base_ppl, 4),
                "old_world_popular_em": round(m_base_old_em, 4),
            }
        excl_labels = [
            e["label"]
            for grp in ("in_db_entities", "ood_entities", "old_world_popular", "cf_entities")
            for e in snapshot.get(grp, [])
        ]
        cov_texts, cov_source = load_memit_cov_corpus(
            bench, n_texts=args.memit_cov_texts, source=args.memit_cov_source, exclude_labels=excl_labels
        )
        result["memit_v2"] = {}
        for bname in ("early_mid", "late_mid"):
            print(f"[MEMIT-v2] {bname} dtype={m_dtype} cov={len(cov_texts)} ({cov_source}) scale={args.memit_cov_scale}", flush=True)
            result["memit_v2"][bname] = run_memit_v2_baseline(
                model, tok, depth_bands[bname], snapshot, in_db_facts, old_facts, bench,
                base_cache=memit_base_cache, cov_texts=cov_texts, cov_source=cov_source,
                eval_batch_size=args.eval_batch_size,
                cov_scale=args.memit_cov_scale, lambda_cov=args.memit_ridge,
                kl_weight=args.memit_kl_weight, memit_dtype=m_dtype, seed=args.seed, xm=xm,
            )

    result["elapsed_s"] = round(time.time() - t0_all, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dumps_json_strict(result, indent=2), encoding="utf-8")
    print(f"=== EXP17C_DONE -> {out_path} ({result['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
