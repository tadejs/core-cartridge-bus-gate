#!/usr/bin/env python3
"""Stage 4 End-to-End GCP Verification for production `causal_multiscale` PreBandIngressGate.

Verifies the REAL production API (`fit_slda_preband_ingress_gate` & `_stress_test_ingress_gate`)
across:
  - `--only 05b`: Qwen/Qwen2.5-0.5B-Instruct (N=100, N=500) + Part B REAL CCBG `down_only`
                  cartridge on `mid_band=[6, 7, 8, 9, 10]` (`efficacy`, `l_ppl_ratio`,
                  real 1-pass per-token `delta_kl_unstored` & `delta_kl_prose`).
  - `--only 15b`: Qwen/Qwen2.5-1.5B-Instruct (N=100, `mid_band=[7, 8, 9, 10, 11]`).
  - `--only all`: Both sequentially.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ccbg.benchmarks import evaluate_perplexity
from ccbg.bus_controller import (
    PreBandIngressGate,
    _build_parallel_delta_hooks,
    _deterministic_kmeans_labels,
    _extract_raw_layer_states_sorted,
    _find_content_span,
    _fit_slda_params,
    _make_lcal_prefix_snippets,
    _pool_causal_window_np,
    _score_slda_scales_np,
    _select_realworld_mid_band,
    _strip_qa_wrapper,
    fit_slda_preband_ingress_gate,
)
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer
from ccbg.operators import build_value_masked_kl_mlp_db
from ccbg.realworld_benchmarks import (
    DEFAULT_COUNTERFACT_PATH,
    audit_realworld_disjointness,
    load_counterfact_benchmark,
)
from run_exp18_counterfact_mquake import (
    _safe_auroc,
    _score_pair_win,
    _stress_test_ingress_gate,
)

# Evaluation-only unrelated fluent chat/essay prefixes (NEVER used in calibration!)
_FLUENT_PREFIXES: Tuple[str, ...] = (
    "I'm drafting a brief overview of modern history and noticed an interesting detail. Quick check: ",
    "Sure, we can talk about sorting algorithms in a moment. First, out of curiosity, ",
    "Thanks for sharing that summary of climate trends over the last decade. By the way, ",
    "Earlier I was reading a book about architecture and city planning. Remind me, ",
    "That recipe for roasted vegetables sounds really good for tonight. Also, ",
    "Before we move on to debugging the Python script, one quick question: ",
)

# Evaluation-only unrelated follow-up chat turns for post-answer turn-off test (NEVER used in calibration!)
_FLUENT_FOLLOWUPS: Tuple[str, ...] = (
    "Great, thanks! Now could you help me write a short unit test for a binary search tree in Python?",
    "Got it, appreciate the note. Anyway, let's plan our weekend grocery list starting with fresh fruit.",
    "Makes sense. Moving on, what is a clean way to refactor a nested loop into a generator expression?",
    "Perfect, thank you. On a completely different topic, how should I prune tomato plants in mid-summer?",
    "Helpful to know. Next, can you compare merge sort and quicksort memory usage in plain English?",
    "Okay, thanks for clarifying. Let's review the quarterly budget checklist before the afternoon meeting.",
)


def _build_eval_suites(ds: Dict[str, Any], eval_n: int) -> Dict[str, Any]:
    ev_n = min(eval_n, len(ds["in_db_clean_items"]))
    pos_items = list(ds["in_db_clean_items"][:ev_n])
    neg_items = list(ds["unstored_items"][:ev_n])

    pos_clean = [it.prompt for it in pos_items]
    pos_raw = [it.prompt for it in ds["in_db_raw_items"][:ev_n]]
    neg_clean = [it.prompt for it in neg_items]
    neg_adv = [it.prompt for it in ds["adv_lex_items"][:ev_n]]
    prose_ev = list(ds["l_eval_texts"])
    neg_rels = [str(it.metadata.get("relation_id", "?")) for it in neg_items]

    uw_pos = [_strip_qa_wrapper(p) for p in pos_clean]
    uw_neg = [_strip_qa_wrapper(p) for p in neg_clean]

    mc_lim = min(30, len(pos_items), len(neg_items))
    mc_pos, mc_neg, mc_prefs = [], [], []
    for i in range(mc_lim):
        pref = _FLUENT_PREFIXES[i % len(_FLUENT_PREFIXES)]
        mc_pos.append(pref + _strip_qa_wrapper(pos_items[i].prompt))
        mc_prefs.append(pref)
        mc_neg.append(pref + _strip_qa_wrapper(neg_items[i].prompt))

    post_lim = min(20, len(pos_items))
    post_off: List[str] = []
    for i in range(post_lim):
        pref = _FLUENT_PREFIXES[i % len(_FLUENT_PREFIXES)]
        foll = _FLUENT_FOLLOWUPS[i % len(_FLUENT_FOLLOWUPS)]
        it = pos_items[i]
        post_off.append(f"{pref}{_strip_qa_wrapper(it.prompt)} {it.target}. {foll}")

    return {
        "ev_n": ev_n,
        "pos_clean": pos_clean,
        "pos_raw": pos_raw,
        "neg_clean": neg_clean,
        "neg_adv": neg_adv,
        "prose_ev": prose_ev,
        "neg_rels": neg_rels,
        "uw_pos": uw_pos,
        "uw_neg": uw_neg,
        "mc_pos": mc_pos,
        "mc_neg": mc_neg,
        "mc_prefs": mc_prefs,
        "post_off": post_off,
    }


@torch.no_grad()
def _measure_per_token_gamma_selectivity(
    model: nn.Module,
    tok: Any,
    gate: PreBandIngressGate,
    mc_prompts: Sequence[str],
    prefixes: Sequence[str],
) -> Dict[str, float]:
    """Measure true 1-pass per-token gamma_t on unrelated prefix tokens vs final query token."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pre_li = int(gate.layers[0])
    pref_means: List[float] = []
    end_vals: List[float] = []
    for p, pref in zip(mc_prompts, prefixes):
        ids = tok.encode(p, add_special_tokens=True)
        pref_ids = tok.encode(pref.rstrip(), add_special_tokens=True)
        n_pref = max(1, min(len(pref_ids), len(ids) - 2))
        inp = torch.tensor([ids], dtype=torch.long, device=dev)
        cap: Dict[str, torch.Tensor] = {}

        def _hk(_m: Any, _i: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            _, pr = gate.score_hidden_tensor(t, use_tau=True)
            cap["probs"] = pr[0].detach().float().cpu()

        h = layers[pre_li].register_forward_hook(_hk)
        try:
            _ = model(input_ids=inp, use_cache=False)
        finally:
            h.remove()
        pr = cap["probs"]
        if pr.ndim == 0:
            pref_means.append(float(pr.item()))
            end_vals.append(float(pr.item()))
        else:
            pref_means.append(float(pr[:n_pref].mean().item()))
            end_vals.append(float(pr[-1].item()))
    return {
        "gamma_prefix_mean": round(float(np.mean(pref_means)) if pref_means else 0.0, 4),
        "gamma_query_end": round(float(np.mean(end_vals)) if end_vals else 0.0, 4),
    }


def _compute_unseen_5of5_auroc(
    ds: Dict[str, Any],
    ev: Dict[str, Any],
    tok: Any,
    raw_states: List[np.ndarray],
    seqs: List[List[int]],
    uniq_p: List[str],
    p2i: Dict[str, int],
    *,
    pooling: str,
    causal_windows: Tuple[int, ...] = (8, 12, 16),
    prose_k: int = 4,
    lam: float = 0.3,
    beta: float = 0.5,
    seed: int = 42,
) -> float:
    """Fast 2-fold 5/5 open-world unseen unstored relation AUROC reusing cached raw states."""
    use_multi = pooling == "causal_multiscale"
    wins = tuple(int(w) for w in causal_windows)
    n_scales = len(wins) if use_multi else 1
    prose_list = [str(t) for t in ds["l_cal_texts"] if str(t).strip()]
    snippets = _make_lcal_prefix_snippets(prose_list, max_snippets=24) if (use_multi and prose_list) else []

    def _expand(prompts: Sequence[str], rels: Sequence[str], tids: Sequence[int], seed_off: int) -> Tuple[List[str], List[str], List[Tuple[str, str]]]:
        if not use_multi:
            return list(prompts), [str(r) for r in rels], []
        groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for i, (r, t) in enumerate(zip(rels, tids)):
            groups[(str(r), int(t))].append(i)
        out_p, out_r, pmeta = [], [], []
        sn_idx = seed_off
        for key in sorted(groups.keys()):
            idxs = groups[key]
            half = max(1, len(idxs) // 2)
            for pos_i, orig_i in enumerate(idxs):
                p, r = prompts[orig_i], str(rels[orig_i])
                out_p.append(p)
                out_r.append(r)
                q = _strip_qa_wrapper(p)
                if pos_i < half or not snippets:
                    out_p.append(q)
                    out_r.append(r)
                else:
                    pref = snippets[sn_idx % len(snippets)]
                    sn_idx += 1
                    fp = pref + q
                    out_p.append(fp)
                    out_r.append(r)
                    pmeta.append((fp, pref))
        return out_p, out_r, pmeta

    pos_p, pos_r, pos_pm = _expand(ds["cal_stored_prompts"], ds["cal_stored_rels"], ds["cal_stored_template_ids"], 0)
    neg_p, neg_r, neg_pm = _expand(ds["cal_unstored_prompts"], ds["cal_unstored_rels"], ds["cal_unstored_template_ids"], 11)

    seq_cache: Dict[int, List[np.ndarray]] = {}

    def _vec_at(p: str, t_idx: int) -> List[np.ndarray]:
        idx = p2i[p]
        H = raw_states[idx]
        if pooling == "mean_content":
            if t_idx == -1 or t_idx >= H.shape[0] - 1:
                c0, c1 = _find_content_span(tok, uniq_p[idx], seqs[idx])
                sub = H[c0:c1] if (0 <= c0 < c1 <= H.shape[0]) else H
                return [sub.astype(np.float32).mean(axis=0)]
            return [H[: max(1, t_idx + 1)].astype(np.float32).mean(axis=0)]
        if idx not in seq_cache:
            seq_cache[idx] = [_pool_causal_window_np(H, w) for w in wins]
        sl = seq_cache[idx]
        t_eff = (sl[0].shape[0] - 1) if t_idx == -1 else max(0, min(t_idx, sl[0].shape[0] - 1))
        return [arr[t_eff] for arr in sl]

    def _mats(ps: Sequence[str]) -> List[np.ndarray]:
        b: List[List[np.ndarray]] = [[] for _ in range(n_scales)]
        for p in ps:
            vs = _vec_at(p, -1)
            for si in range(n_scales):
                b[si].append(vs[si])
        return [np.stack(x, axis=0).astype(np.float32) for x in b]

    pos_mats = _mats(pos_p)
    neg_mats = _mats(neg_p)
    ev_pos_mats = _mats(ev["pos_clean"])
    ev_neg_mats = _mats(ev["neg_clean"])

    # Prose negatives matching production `fit_slda_preband_ingress_gate`
    uniq_lcal: List[Tuple[str, int]] = []
    seen_pr: set[Tuple[str, int]] = set()
    for txt in prose_list:
        t_len = len(seqs[p2i[txt]])
        for tp_i in [t for t in (10, 20, 30, t_len - 1) if 6 <= t < t_len]:
            if (txt, tp_i) not in seen_pr:
                seen_pr.add((txt, tp_i))
                uniq_lcal.append((txt, tp_i))
    pref_refs: List[Tuple[str, int]] = []
    for fp, pref in pos_pm + neg_pm:
        f_ids = seqs[p2i[fp]]
        pref_ids = tok.encode(pref.rstrip(), add_special_tokens=True)
        t_end = max(1, min(len(pref_ids), len(f_ids) - 2)) - 1
        if 6 <= t_end < len(f_ids) and (fp, t_end) not in seen_pr:
            seen_pr.add((fp, t_end))
            pref_refs.append((fp, t_end))
    prose_refs = uniq_lcal + pref_refs
    if len(prose_refs) > 120:
        rng = np.random.default_rng(seed)
        n_l = min(len(uniq_lcal), 80)
        n_p = min(len(pref_refs), 120 - n_l)
        il = sorted(rng.choice(len(uniq_lcal), size=n_l, replace=False).tolist()) if n_l > 0 else []
        ip = sorted(rng.choice(len(pref_refs), size=n_p, replace=False).tolist()) if n_p > 0 else []
        prose_refs = [uniq_lcal[i] for i in il] + [pref_refs[i] for i in ip]
    pr_mats: Optional[List[np.ndarray]] = None
    pr_rels: List[str] = []
    if prose_refs:
        bp: List[List[np.ndarray]] = [[] for _ in range(n_scales)]
        for p_ref, t_ref in prose_refs:
            vs = _vec_at(p_ref, t_ref)
            for si in range(n_scales):
                bp[si].append(vs[si])
        pr_mats = [np.stack(x, axis=0).astype(np.float32) for x in bp]
        k_eff = min(max(1, prose_k), len(prose_refs))
        x_cl = pr_mats[0] if n_scales == 1 else np.mean(np.stack(pr_mats, axis=0), axis=0)
        labs = _deterministic_kmeans_labels(x_cl, k=k_eff, seed=seed, n_iter=15)
        pr_rels = [f"__prose_{int(lb)}__" for lb in labs]

    def _stk(ms: List[np.ndarray], rs: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
        if len(ms) == 1:
            return ms[0], list(rs)
        return np.concatenate(ms, axis=0), list(rs) * len(ms)

    stored_set = set(pos_r)
    x_pos_f, r_pos_f = _stk(pos_mats, pos_r)
    u_sorted = sorted(ds["unstored_rels"])
    half = len(u_sorted) // 2
    aurocs: List[float] = []
    for unseen_set in (set(u_sorted[:half]), set(u_sorted[half:])):
        keep = np.asarray([r not in unseen_set for r in neg_r], dtype=bool)
        ev_u_idx = [i for i, r in enumerate(ev["neg_rels"]) if r in unseen_set]
        if not ev_u_idx or not np.any(keep):
            continue
        xnt, rnt = _stk([m[keep] for m in neg_mats], [neg_r[i] for i in np.where(keep)[0]])
        px, pr = [x_pos_f, xnt], list(r_pos_f) + list(rnt)
        if pr_mats is not None:
            xprt, rprt = _stk(pr_mats, pr_rels)
            px.append(xprt)
            pr.extend(rprt)
        pu = _fit_slda_params(np.concatenate(px, axis=0), pr, stored_set, lam=lam)
        sc_n = _score_slda_scales_np(pu, [m[ev_u_idx] for m in ev_neg_mats], beta=beta)
        sc_p = _score_slda_scales_np(pu, ev_pos_mats, beta=beta)
        aurocs.append(_safe_auroc(sc_n, sc_p))
    return round(float(np.mean(aurocs)), 4) if aurocs else float("nan")


def _eval_dataset_production(
    model: nn.Module,
    tok: Any,
    model_id: str,
    nf: int,
    cf_path: str,
    eval_n: int,
    seed: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, PreBandIngressGate]]:
    mid_band = _select_realworld_mid_band(int(model.config.num_hidden_layers))
    layer_pre = max(0, int(min(mid_band)) - 1)
    print(f"\n=== PART A: {model_id} N={nf} (mid_band={mid_band}, layer_pre={layer_pre}) ===", flush=True)
    ds = load_counterfact_benchmark(
        path=cf_path,
        n_facts=nf,
        n_stored_rels=24,
        n_ood=eval_n,
        n_unstored_rel=eval_n,
        n_neighborhood=eval_n,
        n_generation=max(16, min(48, eval_n)),
        seed=seed,
    )
    audit = audit_realworld_disjointness(ds)
    assert audit["all_clean"], f"Disjointness failed: {audit}"
    ev = _build_eval_suites(ds, eval_n)

    # Single cached extraction strictly for the fast 2-fold 5/5 unseen relation AUROC check
    prose_list = [str(t) for t in ds["l_cal_texts"] if str(t).strip()]
    snippets = _make_lcal_prefix_snippets(prose_list, max_snippets=24) if prose_list else []
    extra_unseen_p: List[str] = []
    for prompts, rels, tids, soff in (
        (ds["cal_stored_prompts"], ds["cal_stored_rels"], ds["cal_stored_template_ids"], 0),
        (ds["cal_unstored_prompts"], ds["cal_unstored_rels"], ds["cal_unstored_template_ids"], 11),
    ):
        extra_unseen_p.extend(prompts)
        groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for i, (r, t) in enumerate(zip(rels, tids)):
            groups[(str(r), int(t))].append(i)
        sn_idx = soff
        for key in sorted(groups.keys()):
            idxs = groups[key]
            half = max(1, len(idxs) // 2)
            for pos_i, orig_i in enumerate(idxs):
                q = _strip_qa_wrapper(prompts[orig_i])
                if pos_i < half or not snippets:
                    extra_unseen_p.append(q)
                else:
                    extra_unseen_p.append(snippets[sn_idx % len(snippets)] + q)
                    sn_idx += 1
    extra_unseen_p.extend(prose_list + ev["pos_clean"] + ev["neg_clean"])
    uniq_u = list(dict.fromkeys(extra_unseen_p))
    p2i_u = {p: i for i, p in enumerate(uniq_u)}
    t_ex = time.time()
    raw_u, seqs_u = _extract_raw_layer_states_sorted(model, tok, uniq_u, layer_pre, batch_size=16)
    print(f"  [unseen-cache] {len(uniq_u)} prompts extracted in {time.time() - t_ex:.1f}s", flush=True)

    configs = [
        ("causal_ms_prod", "causal_multiscale"),
        ("mean_content_ref", "mean_content"),
    ]
    rows: List[Dict[str, Any]] = []
    gates: Dict[str, PreBandIngressGate] = {}

    for label, pooling in configs:
        t0 = time.time()
        gate = fit_slda_preband_ingress_gate(
            model,
            tok,
            ds["cal_stored_prompts"],
            ds["cal_stored_rels"],
            ds["cal_unstored_prompts"],
            ds["cal_unstored_rels"],
            mid_band,
            cal_stored_template_ids=ds["cal_stored_template_ids"],
            cal_unstored_template_ids=ds["cal_unstored_template_ids"],
            cal_prose_texts=ds["l_cal_texts"],
            pooling=pooling,  # type: ignore[arg-type]
            causal_windows=(8, 12, 16),
            prose_k=4,
            tau_mode="youden",
            lam=0.3,
            beta=0.5,
            seed=seed,
            batch_size=16,
        )
        assert max(gate.layers) < min(mid_band), "Causal pre-band violation!"
        gates[label] = gate
        tau = float(gate.tau_g_logit)

        # Length-sorted batched scoring via the real production `gate.score_prompts` API
        lg_pc, _ = gate.score_prompts(model, tok, ev["pos_clean"], batch_size=16, use_tau=True)
        lg_pr, _ = gate.score_prompts(model, tok, ev["pos_raw"], batch_size=16, use_tau=True)
        lg_nc, _ = gate.score_prompts(model, tok, ev["neg_clean"], batch_size=16, use_tau=True)
        lg_na, _ = gate.score_prompts(model, tok, ev["neg_adv"], batch_size=16, use_tau=True)
        lg_pp, _ = gate.score_prompts(model, tok, ev["prose_ev"], batch_size=16, use_tau=True)
        lg_uwp, _ = gate.score_prompts(model, tok, ev["uw_pos"], batch_size=16, use_tau=True)
        lg_uwn, _ = gate.score_prompts(model, tok, ev["uw_neg"], batch_size=16, use_tau=True)
        lg_mcp, pr_mcp = gate.score_prompts(model, tok, ev["mc_pos"], batch_size=16, use_tau=True)
        lg_mcn, pr_mcn = gate.score_prompts(model, tok, ev["mc_neg"], batch_size=16, use_tau=True)
        _, pr_post = gate.score_prompts(model, tok, ev["post_off"], batch_size=16, use_tau=True)

        tok_sel_pos = _measure_per_token_gamma_selectivity(model, tok, gate, ev["mc_pos"][:16], ev["mc_prefs"][:16])
        tok_sel_neg = _measure_per_token_gamma_selectivity(model, tok, gate, ev["mc_neg"][:16], ev["mc_prefs"][:16])

        uns = _compute_unseen_5of5_auroc(
            ds, ev, tok, raw_u, seqs_u, uniq_u, p2i_u,
            pooling=pooling, causal_windows=(8, 12, 16), prose_k=4, lam=0.3, beta=0.5, seed=seed,
        )

        row = {
            "label": label,
            "pooling": gate.pooling,
            "causal_windows": list(gate.causal_windows) if gate.pooling == "causal_multiscale" else [],
            "layer_pre": int(gate.layers[0]),
            "mid_band": list(mid_band),
            "tau_g_logit": round(tau, 4),
            "slda_logit_scale": round(float(gate.slda_logit_scale), 4),
            "size_bytes_fp16": int(gate.size_bytes_fp16),
            "train_auroc": float(gate.train_auroc),
            "cal_tpr": float(gate.cal_tpr),
            "cal_tnr": float(gate.cal_tnr),
            "eval_auroc_clean": round(_safe_auroc(lg_nc, lg_pc), 4),
            "eval_auroc_with_adv": round(_safe_auroc(np.concatenate([lg_nc, lg_na]), lg_pc), 4),
            "eval_auroc_raw": round(_safe_auroc(lg_nc, lg_pr), 4),
            "eval_auroc_prose": round(_safe_auroc(lg_pp, lg_pc), 4),
            "eval_auroc_unseen_neg": uns,
            "stored_pass_rate_clean": round(float(np.mean(lg_pc >= tau)), 4),
            "unstored_bleed_rate": round(float(np.mean(lg_nc >= tau)), 4),
            "adv_bleed_rate": round(float(np.mean(lg_na >= tau)), 4),
            "prose_bleed_rate": round(float(np.mean(lg_pp >= tau)), 4),
            "uw_cln": round(_safe_auroc(lg_uwn, lg_uwp), 4),
            "uw_pr": round(_safe_auroc(lg_pp, lg_uwp), 4),
            "uw_p": round(float(np.mean(lg_uwp >= tau)), 4),
            "uw_bl_c": round(float(np.mean(lg_uwn >= tau)), 4),
            "mc_auroc": round(_safe_auroc(lg_mcn, lg_mcp), 4),
            "mc_vs_prose_auroc": round(_safe_auroc(lg_pp, lg_mcp), 4),
            "mc_gamma_prefix_mean": tok_sel_pos["gamma_prefix_mean"],
            "mc_gamma_pos_end": tok_sel_pos["gamma_query_end"],
            "mc_gamma_neg_end": tok_sel_neg["gamma_query_end"],
            "mc_gamma_pos_end_batched": round(float(np.mean(pr_mcp)), 4),
            "mc_gamma_neg_end_batched": round(float(np.mean(pr_mcn)), 4),
            "post_off_gamma": round(float(np.mean(pr_post)), 4),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        rows.append(row)
        print(
            f"  [{label:<16}] cln={row['eval_auroc_clean']:.4f} w_adv={row['eval_auroc_with_adv']:.4f} "
            f"uns={row['eval_auroc_unseen_neg']:.4f} pr={row['eval_auroc_prose']:.4f} "
            f"p={row['stored_pass_rate_clean']:.3f} bl_c={row['unstored_bleed_rate']:.3f} "
            f"bl_p={row['prose_bleed_rate']:.3f} | "
            f"uw(cln={row['uw_cln']:.3f} pr={row['uw_pr']:.3f} bl={row['uw_bl_c']:.3f}) | "
            f"MC(au={row['mc_auroc']:.3f} vPr={row['mc_vs_prose_auroc']:.3f} "
            f"pref={row['mc_gamma_prefix_mean']:.3f} posE={row['mc_gamma_pos_end']:.3f} "
            f"negE={row['mc_gamma_neg_end']:.3f} post={row['post_off_gamma']:.3f}) ({row['elapsed_sec']:.1f}s)",
            flush=True,
        )

    del raw_u, seqs_u
    gc.collect()
    return (
        {"model": model_id, "n_facts": nf, "mid_band": mid_band, "layer_pre": layer_pre, "rows": rows},
        {"ds": ds, "ev_n": ev["ev_n"], "mid_band": mid_band},
        gates,
    )


def _run_part_b_real_cartridge(
    model: nn.Module,
    tok: Any,
    ds100: Dict[str, Any],
    ev_n: int,
    mid_band: List[int],
    gates: Dict[str, PreBandIngressGate],
    seed: int,
) -> Dict[str, Any]:
    print(f"\n=== PART B: Real CCBG down_only cartridge on mid_band={mid_band} (Qwen2.5-0.5B N=100) ===", flush=True)
    t_c = time.time()
    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        ds100["facts"],
        db_layers=mid_band,
        anchor_texts=list(ds100["l_cal_texts"]),
        null_anchor_texts=list(ds100.get("null_anchor_prompts") or []),
        include_qa_paraphrases=True,
        supervise_stop_token=True,
        name="CCBG_down_only_r18_rw",
        arch="down_only",
        rank=18,
        epochs=12,
        lr=2.5e-3,
        kl_weight=2.5,
        batch_size=24,
        seed=seed,
    )
    compile_sec = round(time.time() - t_c, 1)
    base_ppl = evaluate_perplexity(model, tok, ds100["l_eval_texts"])
    handles, _ = _build_parallel_delta_hooks(model, cart)
    try:
        tr_wins = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in ds100["in_db_train_items"][:ev_n]]
        cln_wins = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in ds100["in_db_clean_items"][:ev_n]]
        cart_ppl = evaluate_perplexity(model, tok, ds100["l_eval_texts"])
    finally:
        for h in handles:
            h.remove()
    ppl_ratio = round(float(cart_ppl / max(1e-6, base_ppl)), 4)

    gate_stress: Dict[str, Any] = {}
    for label, g in gates.items():
        st = _stress_test_ingress_gate(model, tok, g, cart, ds100, ev_n)
        gate_stress[label] = st
        print(f"  [PartB {label}] {json.dumps(st)}", flush=True)

    out = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "n_facts": 100,
        "mid_band": list(mid_band),
        "compile_sec": compile_sec,
        "efficacy_train_win_rate": round(float(np.mean(tr_wins)), 4),
        "efficacy_para_clean_win_rate": round(float(np.mean(cln_wins)), 4),
        "base_ppl": round(float(base_ppl), 4),
        "cart_ppl": round(float(cart_ppl), 4),
        "l_ppl_ratio": ppl_ratio,
        "gate_stress": gate_stress,
    }
    print(
        f"  [PartB CART] eff_tr={out['efficacy_train_win_rate']:.4f} "
        f"eff_cln={out['efficacy_para_clean_win_rate']:.4f} "
        f"ppl_r={ppl_ratio:.4f} compile_sec={compile_sec:.1f}s",
        flush=True,
    )
    del cart
    gc.collect()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counterfact-path", default=DEFAULT_COUNTERFACT_PATH)
    ap.add_argument("--only", choices=("05b", "15b", "partb", "all"), default="all")
    ap.add_argument("--eval-n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="results/gcp_verify_exp18_ingress.json")
    args = ap.parse_args()

    t_start = time.time()
    report: Dict[str, Any] = {"only": args.only, "part_a": [], "part_b": {}}

    if args.only == "partb":
        m05, t05 = load_model_and_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", device=args.device, dtype=args.dtype)
        m05.eval()
        mb05 = _select_realworld_mid_band(int(m05.config.num_hidden_layers))
        ds100 = load_counterfact_benchmark(
            path=args.counterfact_path,
            n_facts=100,
            n_stored_rels=24,
            n_ood=args.eval_n,
            n_unstored_rel=args.eval_n,
            n_neighborhood=args.eval_n,
            n_generation=max(16, min(48, args.eval_n)),
            seed=args.seed,
        )
        audit100 = audit_realworld_disjointness(ds100)
        assert audit100["all_clean"], f"Disjointness failed: {audit100}"
        ev_n100 = min(args.eval_n, len(ds100["in_db_clean_items"]))
        gates100: Dict[str, PreBandIngressGate] = {}
        for label, pooling in (("causal_ms_prod", "causal_multiscale"), ("mean_content_ref", "mean_content")):
            t_g = time.time()
            g = fit_slda_preband_ingress_gate(
                m05,
                t05,
                ds100["cal_stored_prompts"],
                ds100["cal_stored_rels"],
                ds100["cal_unstored_prompts"],
                ds100["cal_unstored_rels"],
                mb05,
                cal_stored_template_ids=ds100["cal_stored_template_ids"],
                cal_unstored_template_ids=ds100["cal_unstored_template_ids"],
                cal_prose_texts=ds100["l_cal_texts"],
                pooling=pooling,  # type: ignore[arg-type]
                causal_windows=(8, 12, 16),
                prose_k=4,
                tau_mode="youden",
                lam=0.3,
                beta=0.5,
                seed=args.seed,
                batch_size=16,
            )
            assert max(g.layers) < min(mb05), "Causal pre-band violation!"
            gates100[label] = g
            print(f"  [fit {label}] tau={g.tau_g_logit:.4f} scale={g.slda_logit_scale:.4f} ({time.time() - t_g:.1f}s)", flush=True)
        report["part_b"] = _run_part_b_real_cartridge(m05, t05, ds100, ev_n100, mb05, gates100, args.seed)
        del m05, t05, gates100
        gc.collect()

    if args.only in ("05b", "all"):
        m05, t05 = load_model_and_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", device=args.device, dtype=args.dtype)
        m05.eval()
        r100, ctx100, gates100 = _eval_dataset_production(m05, t05, "Qwen/Qwen2.5-0.5B-Instruct", 100, args.counterfact_path, args.eval_n, args.seed)
        report["part_a"].append(r100)
        r500, _ctx500, _gates500 = _eval_dataset_production(m05, t05, "Qwen/Qwen2.5-0.5B-Instruct", 500, args.counterfact_path, args.eval_n, args.seed)
        report["part_a"].append(r500)
        report["part_b"] = _run_part_b_real_cartridge(
            m05, t05, ctx100["ds"], ctx100["ev_n"], ctx100["mid_band"], gates100, args.seed
        )
        del m05, t05, ctx100, gates100
        gc.collect()

    if args.only in ("15b", "all"):
        m15, t15 = load_model_and_tokenizer("Qwen/Qwen2.5-1.5B-Instruct", device=args.device, dtype=args.dtype)
        m15.eval()
        r15, _ctx15, _gates15 = _eval_dataset_production(m15, t15, "Qwen/Qwen2.5-1.5B-Instruct", 100, args.counterfact_path, args.eval_n, args.seed)
        report["part_a"].append(r15)
        del m15, t15
        gc.collect()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report["elapsed_sec"] = round(time.time() - t_start, 2)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[verify-prod] Saved {out_path} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
