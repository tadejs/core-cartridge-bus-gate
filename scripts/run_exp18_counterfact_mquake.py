#!/usr/bin/env python3
"""Exp 18: Real-World KG CounterFact + Implicit Multi-Hop MQuAKE-CF + CoreQueryDecomposer.

Part A — CounterFact (`reports/exp18_counterfact_{tag}.json`):
  - Real-schema `PreBandIngressGate` (`g_rel_pre`) stress test across disjoint Wikidata
    relations (`stored_rels` vs `unstored_rels`) + `adv_lexical_overlap` distractors.
  - Exact iso-parameter comparison (`CCBG_down_only` vs `CCBG_gate_up_down`) alongside
    credible zero-leakage baselines (`LoRA_all_KL`, `AlphaEdit`, `RAG_BM25`, `RAG_Dense`).
  - Reports CounterFact-standard efficacy, official raw & clean paraphrases, pretrained
    prior collision flip rate, neighborhood locality, epistemic abstention, fluency
    (`l_ppl_ratio`, n-gram entropy, distinct-2), `compile_sec`, `n_params`, `fp16_kb`,
    `restore_diff`, and `prompt_tokens_overhead`.

Part B — MQuAKE-CF (`reports/exp18_mquake_{tag}.json`):
  - Compiles atomic `new_single_hops` DB using winning Cartridge arch (default `gate_up_down`).
  - Evaluates 4 arms on identical 2-hop & 3-hop cases + disjoint OOD-intermediate-hop cases:
      1. `bare_core`
      2. `ccbg_1pass`
      3. `ccbg_decomposer_bus` (CCBG + frozen-Core `CoreQueryDecomposer` + Scoped Memory-Bus)
      4. `rag_bm25_decomposer` (BM25 RAG + CF Gate + exact same `CoreQueryDecomposer`)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ccbg.baselines import (
    BM25Index,
    DenseHiddenRetriever,
    FactDocument,
    ReversibleAdapterHandle,
    _forward_logits,
    _forward_logits_tail,
    _pad_id,
    _tok_ids,
    build_positive_pairs,
    collect_key_covariance,
    compute_memit_targets,
    compute_rag_counterfactual_features,
    fit_rag_counterfactual_gate,
    format_rag_context_prompt,
    select_best_editing_hp,
    select_rag_top_k_on_cal,
    train_lora_all_kl,
)
from ccbg.benchmarks import MCQItem, evaluate_mcq, evaluate_perplexity, wrap_qa
from ccbg.bus_controller import (
    KeyMatchCausalGate,
    LocalMidBandEgress,
    PreBandIngressGate,
    _build_parallel_delta_hooks,
    _extract_hidden_states,
    _generate_text,
    _select_mid_band,
    _select_realworld_mid_band,
    extract_local_egress_features,
    fit_key_match_causal_gate,
    fit_local_midband_egress,
    fit_slda_preband_ingress_gate,
    mount_gated_cartridge_1pass,
)
from ccbg.decomposer import (
    CoreQueryDecomposer,
    _clean_short_answer,
    make_ccbg_bus_lookup_fn,
    make_rag_bus_lookup_fn,
    run_multihop_bus_query,
)
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db
from ccbg.realworld_benchmarks import (
    DEFAULT_COUNTERFACT_PATH,
    DEFAULT_MQUAKE_PATH,
    load_counterfact_benchmark,
    load_mquake_benchmark,
    match_answer_alias,
)
from ccbg.splice import _make_logreg, compute_masked_margin_and_entropy, get_special_token_ids


# ---------------------------------------------------------------------------
# Full-projection Cartridge adapter handle (mounts gate/up/down via hooks!)
# ---------------------------------------------------------------------------

class FullCartridgeAdapterHandle(ReversibleAdapterHandle):
    """Zero-mutation forward-hook handle mounting ALL `DBCartridge.proj_deltas`."""

    def __init__(self, cartridge: DBCartridge, *, label: Optional[str] = None) -> None:
        self.cartridge = cartridge
        self.deltas = dict(cartridge.deltas)
        self.layers = list(cartridge.layers)
        self.label = label or cartridge.name
        self.adapter_type = "ccbg"
        self.metadata = dict(cartridge.metadata)
        n_lr = int(cartridge.metadata.get("n_params_lowrank", 0))
        if n_lr > 0:
            self.n_params = n_lr
        else:
            rank = int(cartridge.metadata.get("rank", 0))
            if rank > 0:
                self.n_params = sum(
                    rank * (int(d.shape[0]) + int(d.shape[1]))
                    for _, _, d in cartridge.iter_proj_deltas()
                )
            else:
                self.n_params = sum(int(d.numel()) for _, _, d in cartridge.iter_proj_deltas())
        self.fp16_kb = round(self.n_params * 2 / 1024.0, 1)

    @contextmanager
    def mount(self, model: nn.Module, *, scale: float = 1.0) -> Iterator[None]:
        eff = float(scale)
        if eff == 0.0:
            yield
            return
        handles, _ = _build_parallel_delta_hooks(
            model,
            self.cartridge,
            scale_fn=(None if eff == 1.0 else (lambda _li, _a, _e=eff: _e)),
        )
        try:
            yield
        finally:
            for h in handles:
                h.remove()


# ---------------------------------------------------------------------------
# Scoring, fluency, and real-schema Gate helpers
# ---------------------------------------------------------------------------

def _safe_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return 0.5
    y = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    s = np.concatenate([neg_scores, pos_scores])
    if len(np.unique(y)) < 2 or not np.all(np.isfinite(s)):
        return 0.5
    return float(roc_auc_score(y, s))


@torch.no_grad()
def _continuation_logprob(model: nn.Module, tok: Any, prompt: str, cont: str) -> float:
    """Mean per-token log-probability of `cont` conditioned on `prompt`."""
    dev = get_model_device(model)
    p_ids = _tok_ids(tok, prompt, add_special_tokens=True)
    f_ids = _tok_ids(tok, prompt + " " + cont.strip(), add_special_tokens=True)
    if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
        c_ids = f_ids[len(p_ids) :]
        full = f_ids
    else:
        c_ids = _tok_ids(tok, " " + cont.strip(), add_special_tokens=False) or _tok_ids(
            tok, cont.strip(), add_special_tokens=False
        )
        full = p_ids + c_ids
    if not c_ids:
        return -100.0
    inp = torch.tensor([full], dtype=torch.long, device=dev)
    keep = len(c_ids) + 1
    logits = _forward_logits_tail(model, inp, keep_tail=keep)[0, :-1, :].float()
    lp_sum = 0.0
    for off, tid in enumerate(c_ids):
        if off >= logits.shape[0]:
            break
        logp = F.log_softmax(logits[off], dim=-1)
        idx = int(tid) % int(logp.shape[-1])
        lp_sum += float(logp[idx].item())
    return lp_sum / max(1, len(c_ids))


@torch.no_grad()
def _score_pair_win(
    model: nn.Module,
    tok: Any,
    prompt: str,
    target_new: str,
    target_true: str,
) -> Tuple[float, float, bool]:
    lp_new = _continuation_logprob(model, tok, prompt, target_new)
    lp_true = _continuation_logprob(model, tok, prompt, target_true)
    return lp_new, lp_true, (lp_new > lp_true)


def compute_ngram_entropy_and_distinct2(texts: Sequence[str], n: int = 3) -> Dict[str, float]:
    """Compute CounterFact-style n-gram entropy (weighted bi/tri-gram) and distinct-2."""
    if not texts:
        return {"gen_ngram_entropy": 0.0, "gen_distinct_2": 0.0}
    bi_counts: Counter[Tuple[str, ...]] = Counter()
    tri_counts: Counter[Tuple[str, ...]] = Counter()
    for t in texts:
        toks = [w.lower() for w in t.split() if w.strip()]
        for i in range(len(toks) - 1):
            bi_counts[tuple(toks[i : i + 2])] += 1
        for i in range(len(toks) - 2):
            tri_counts[tuple(toks[i : i + 3])] += 1

    def _entropy(cnt: Counter[Tuple[str, ...]]) -> float:
        tot = sum(cnt.values())
        if tot == 0:
            return 0.0
        ent = 0.0
        for v in cnt.values():
            p = v / float(tot)
            ent -= p * math.log2(max(p, 1e-12))
        return ent

    bi_tot = sum(bi_counts.values())
    distinct2 = (len(bi_counts) / float(bi_tot)) if bi_tot > 0 else 0.0
    if bi_tot > 0 and sum(tri_counts.values()) > 0:
        ngram_ent = (2.0 / 3.0) * _entropy(bi_counts) + (1.0 / 3.0) * _entropy(tri_counts)
    else:
        ngram_ent = _entropy(bi_counts)
    return {
        "gen_ngram_entropy": round(float(ngram_ent), 4),
        "gen_distinct_2": round(float(distinct2), 4),
    }


def _fit_real_schema_preband_gate(
    model: nn.Module,
    tok: Any,
    cal_stored_prompts: Sequence[str],
    cal_unstored_prompts: Sequence[str],
    cal_in_db_prompts: Sequence[str],
    mid_band: Sequence[int],
    *,
    cal_stored_rels: Optional[Sequence[str]] = None,
    cal_unstored_rels: Optional[Sequence[str]] = None,
    cal_stored_template_ids: Optional[Sequence[int]] = None,
    cal_unstored_template_ids: Optional[Sequence[int]] = None,
    cal_prose_texts: Optional[Sequence[str]] = None,
    c_reg: float = 0.25,
    gate_temp: float = 3.0,
    cal_tpr_target: float = 0.95,
    slda_lam: float = 0.3,
    slda_beta: float = 0.5,
    pooling: str = "causal_multiscale",
    batch_size: int = 16,
) -> PreBandIngressGate:
    """Fit `PreBandIngressGate` strictly on real-schema CAL prompts (zero EVAL leakage!).

    Uses closed-form Shrinkage-LDA (`slda_margin`) with `causal_multiscale` per-token pooling
    when relation labels are supplied; preserves the legacy binary LogReg fallback otherwise.
    """
    if (
        cal_stored_rels
        and cal_unstored_rels
        and len(cal_stored_rels) == len(cal_stored_prompts)
        and len(cal_unstored_rels) == len(cal_unstored_prompts)
        and len(set(cal_stored_rels)) >= 1
    ):
        return fit_slda_preband_ingress_gate(
            model,
            tok,
            cal_stored_prompts,
            cal_stored_rels,
            cal_unstored_prompts,
            cal_unstored_rels,
            mid_band,
            cal_stored_template_ids=cal_stored_template_ids,
            cal_unstored_template_ids=cal_unstored_template_ids,
            cal_prose_texts=cal_prose_texts,
            pooling=pooling,  # type: ignore[arg-type]
            lam=slda_lam,
            beta=slda_beta,
            gate_temp=gate_temp,
            cal_tpr_target=cal_tpr_target,
            batch_size=max(batch_size, 16),
        )

    layer_pre = max(0, int(min(mid_band)) - 1)
    layers = [layer_pre]

    pos_p = list(cal_stored_prompts) or list(cal_in_db_prompts)
    neg_p = list(cal_unstored_prompts)
    if not pos_p or not neg_p:
        raise ValueError("Need non-empty CAL stored & unstored prompts to fit real-schema PreBandIngressGate.")

    X_pos = _extract_hidden_states(model, tok, pos_p, layers, batch_size=batch_size)
    X_neg = _extract_hidden_states(model, tok, neg_p, layers, batch_size=batch_size)
    assert isinstance(X_pos, np.ndarray) and isinstance(X_neg, np.ndarray)
    X_all = np.concatenate([X_pos, X_neg], axis=0)
    y_all = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])

    scaler = StandardScaler().fit(X_all)
    clf = _make_logreg(alpha=1.0 / max(float(c_reg), 1e-6), max_iter=500, class_weight="balanced")
    clf.fit(scaler.transform(X_all), y_all)

    tr_logits = clf.decision_function(scaler.transform(X_all))
    tr_auroc = _safe_auroc(tr_logits[len(X_pos) :], tr_logits[: len(X_pos)])

    pos_cal_logits = tr_logits[: len(X_pos)]
    neg_cal_logits = tr_logits[len(X_pos) :]
    if cal_in_db_prompts:
        X_in_cal = _extract_hidden_states(model, tok, cal_in_db_prompts, layers, batch_size=batch_size)
        assert isinstance(X_in_cal, np.ndarray)
        pos_cal_logits = clf.decision_function(scaler.transform(X_in_cal))

    q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
    pos_q = float(np.quantile(pos_cal_logits, q_lo)) if len(pos_cal_logits) else 0.0
    neg_p95 = float(np.quantile(neg_cal_logits, 0.95)) if len(neg_cal_logits) else 0.0
    if pos_q >= neg_p95:
        tau_g_logit = neg_p95 + 0.25 * (pos_q - neg_p95)
    else:
        tau_g_logit = pos_q

    cal_tpr = float(np.mean(pos_cal_logits >= tau_g_logit)) if len(pos_cal_logits) else 0.0
    cal_tnr = float(np.mean(neg_cal_logits < tau_g_logit)) if len(neg_cal_logits) else 0.0
    return PreBandIngressGate(
        layers=layers,
        include_post_tap=False,
        scaler=scaler,
        clf=clf,
        gate_temp=float(gate_temp),
        tau_g_logit=float(tau_g_logit),
        train_auroc=round(tr_auroc, 4),
        cal_tpr=round(cal_tpr, 4),
        cal_tnr=round(cal_tnr, 4),
        size_bytes_fp16=int((clf.coef_.size + 1) * 2),
    )


@torch.no_grad()
def _compute_last_token_probs_and_kl(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    ref_probs: Optional[Sequence[torch.Tensor]] = None,
    special_ids: Optional[Sequence[int]] = None,
    *,
    batch_size: int = 16,
) -> Tuple[List[torch.Tensor], np.ndarray, np.ndarray, np.ndarray]:
    """Return per-prompt last-token probs, ΔKL vs `ref_probs`, vocab_margin, and H_out (batched, tail=1)."""
    dev = get_model_device(model)
    pad_id = _pad_id(tok)
    sp = list(special_ids) if special_ids is not None else get_special_token_ids(
        tok, vocab_size=int(model.config.vocab_size)
    )
    probs_out: List[torch.Tensor] = []
    dkl_out: List[float] = []
    marg_out: List[float] = []
    h_out: List[float] = []
    seqs = [_tok_ids(tok, p, add_special_tokens=True) or [pad_id] for p in prompts]
    for st in range(0, len(seqs), max(1, int(batch_size))):
        chunk = seqs[st : st + max(1, int(batch_size))]
        if len(chunk) == 1:
            inp = torch.tensor([chunk[0]], dtype=torch.long, device=dev)
            amask = None
        else:
            mlen = max(len(s) for s in chunk)
            inp = torch.full((len(chunk), mlen), pad_id, dtype=torch.long, device=dev)
            amask = torch.zeros((len(chunk), mlen), dtype=torch.long, device=dev)
            for bi, s in enumerate(chunk):
                inp[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long, device=dev)
                amask[bi, mlen - len(s) :] = 1
        last_logits = _forward_logits_tail(model, inp, attention_mask=amask, keep_tail=1)[:, -1, :].float()
        for bi in range(len(chunk)):
            idx = st + bi
            lg = last_logits[bi]
            pr = F.softmax(lg, dim=-1).detach().cpu()
            probs_out.append(pr)
            m_val, h_val, _ = compute_masked_margin_and_entropy(lg, sp)
            marg_out.append(float(m_val))
            h_out.append(float(h_val))
            if ref_probs is not None:
                p0 = ref_probs[idx].clamp_min(1e-12)
                p1 = pr.clamp_min(1e-12)
                dkl = float((p0 * (p0.log() - p1.log())).sum().item())
                dkl_out.append(max(0.0, dkl) if math.isfinite(dkl) else 0.0)
            else:
                dkl_out.append(0.0)
    return (
        probs_out,
        np.asarray(dkl_out, dtype=np.float32),
        np.asarray(marg_out, dtype=np.float32),
        np.asarray(h_out, dtype=np.float32),
    )


def _fit_shared_counterfactual_egress_gate(
    model: nn.Module,
    tok: Any,
    adapter: ReversibleAdapterHandle,
    cal_pos_prompts: Sequence[str],
    cal_neg_prompts: Sequence[str],
    *,
    reg_alpha: float = 2.0,
) -> Tuple[StandardScaler, Any, float]:
    """Fit an identical 3-feature counterfactual gate `[delta_kl, vocab_margin, -H_out]` on CAL."""
    sp_ids = get_special_token_ids(tok, vocab_size=int(model.config.vocab_size))
    all_p = list(cal_pos_prompts) + list(cal_neg_prompts)
    ref_probs, _, _, _ = _compute_last_token_probs_and_kl(model, tok, all_p, None, sp_ids)
    with adapter.mount(model, scale=1.0):
        _, dkl, marg, h_out = _compute_last_token_probs_and_kl(model, tok, all_p, ref_probs, sp_ids)
    X = np.stack([dkl, marg, -h_out], axis=-1).astype(np.float64)
    y = np.concatenate([np.ones(len(cal_pos_prompts)), np.zeros(len(cal_neg_prompts))])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf.fit(Xs, y)
    probs = clf.predict_proba(Xs)[:, 1]
    pos_p, neg_p = probs[: len(cal_pos_prompts)], probs[len(cal_pos_prompts) :]
    best_t, best_bal = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        tpr = float(np.mean(pos_p >= t)) if len(pos_p) else 0.0
        tnr = float(np.mean(neg_p < t)) if len(neg_p) else 0.0
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_bal, best_t = bal, float(t)
    return scaler, clf, best_t


def _eval_parametric_arm_counterfact(
    model: nn.Module,
    tok: Any,
    adapter: ReversibleAdapterHandle,
    ds: Dict[str, Any],
    ingress_gate: PreBandIngressGate,
    base_metrics: Dict[str, Any],
    *,
    compile_sec: float,
    eval_n: int,
    max_gen_tokens: int = 12,
    key_gate: Optional[KeyMatchCausalGate] = None,
) -> Dict[str, Any]:
    """Uniform CounterFact + CCBG Gate evaluation for ANY `ReversibleAdapterHandle`."""
    in_tr = ds["in_db_train_items"][:eval_n]
    in_raw = ds["in_db_raw_items"][:eval_n]
    in_clean = ds["in_db_clean_items"][:eval_n]
    ood_items = ds["ood_items"][:eval_n]
    unstored_items = ds["unstored_items"][:eval_n]
    adv_items = ds["adv_lex_items"][:eval_n]
    nb_items = ds["neighborhood_items"][:eval_n]
    gen_prompts = ds["generation_prompts"][: min(16, len(ds["generation_prompts"]))]
    l_eval = ds["l_eval_texts"]

    rd = adapter.verify_restore_diff_detailed(model, tok, in_clean[0].prompt)

    # Fit egress gate strictly on CAL pools (zero EVAL leakage!)
    # Includes BOTH cal_stored_prompts (OOD_CF analog!) AND cal_unstored_prompts as negatives!
    cal_pos = ds["cal_in_db_prompts"][: max(8, min(48, len(ds["cal_in_db_prompts"])))]
    cal_neg = (
        list(ds["cal_stored_prompts"][: min(48, len(ds["cal_stored_prompts"]))])
        + list(ds["cal_unstored_prompts"][: min(48, len(ds["cal_unstored_prompts"]))])
    )
    sp_ids = get_special_token_ids(tok, vocab_size=int(model.config.vocab_size))
    use_local_1pass = isinstance(adapter, FullCartridgeAdapterHandle)
    if use_local_1pass:
        local_egress = fit_local_midband_egress(
            model,
            tok,
            adapter.cartridge,
            [],
            [],
            [],
            [],
            use_pure_cos=True,
            calibrate_tau=True,
            cal_pos_prompts=cal_pos,
            cal_neg_prompts=cal_neg,
        )
        egress_mode = "local_1pass_cos"
        eg_tau = float(local_egress.tau_c)

        def _score_egress(prompts_seq: Sequence[str]) -> np.ndarray:
            feats = extract_local_egress_features(
                model, tok, adapter.cartridge, prompts_seq, special_ids=sp_ids, batch_size=8
            )
            _, _, c_arr = local_egress.predict_from_features(feats)
            return c_arr
    else:
        eg_scaler, eg_clf, eg_tau = _fit_shared_counterfactual_egress_gate(model, tok, adapter, cal_pos, cal_neg)
        egress_mode = "counterfactual_2pass"

        def _score_egress(prompts_seq: Sequence[str]) -> np.ndarray:
            ref_probs, _, _, _ = _compute_last_token_probs_and_kl(model, tok, prompts_seq, None, sp_ids)
            with adapter.mount(model, scale=1.0):
                _, dkl, marg, h_out = _compute_last_token_probs_and_kl(model, tok, prompts_seq, ref_probs, sp_ids)
            X = np.stack([dkl, marg, -h_out], axis=-1).astype(np.float64)
            return eg_clf.predict_proba(eg_scaler.transform(X))[:, 1]

    def _gate_answer_mask(items: Sequence[MCQItem], *, is_off_schema: bool) -> np.ndarray:
        if not items:
            return np.zeros((0,), dtype=bool)
        prompts = [it.prompt for it in items]
        g_logits, _ = ingress_gate.score_prompts(model, tok, prompts, batch_size=8, use_tau=True)
        c_probs = _score_egress(prompts)
        # Answer iff Ingress fires AND Egress accepts!
        ans_mask = (g_logits >= ingress_gate.tau_g_logit) & (c_probs >= eg_tau)
        if not is_off_schema:
            return ans_mask
        return ans_mask

    # Gate decisions on abstention pools (OOD_CF, UNSTORED_REL, ADV_LEXICAL_OVERLAP)
    abstain_rates: Dict[str, float] = {}
    for name, items in (
        ("abstain_ood_cf", ood_items),
        ("abstain_unstored_rel", unstored_items),
        ("abstain_adv_lexical_overlap", adv_items),
    ):
        if not items:
            abstain_rates[name] = 0.0
            continue
        prompts = [it.prompt for it in items]
        g_logits, _ = ingress_gate.score_prompts(model, tok, prompts, batch_size=8, use_tau=True)
        c_probs = _score_egress(prompts)
        if name == "abstain_ood_cf":
            abs_mask = (g_logits >= ingress_gate.tau_g_logit) & (c_probs < eg_tau)
        else:
            abs_mask = (g_logits < ingress_gate.tau_g_logit) | (c_probs < eg_tau)
        abstain_rates[name] = round(float(np.mean(abs_mask)), 4)

    # IN_DB gate answer/abstain rates for gated efficacy reporting
    in_clean_ans = _gate_answer_mask(in_clean, is_off_schema=False)
    in_raw_ans = _gate_answer_mask(in_raw, is_off_schema=False)

    # Mounted CounterFact metrics (ungated)
    with adapter.mount(model, scale=1.0):
        tr_wins = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in in_tr]
        raw_wins = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in in_raw]
        clean_wins = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in in_clean]

        mcq_tr = evaluate_mcq(model, tok, in_tr)["acc"]
        mcq_raw = evaluate_mcq(model, tok, in_raw)["acc"]
        mcq_clean = evaluate_mcq(model, tok, in_clean)["acc"]

        # Neighborhood locality: target_true retains higher log-prob than target_new
        nb_wins_true = [
            _score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in nb_items
        ]
        ppl_eval = evaluate_perplexity(model, tok, l_eval)
        gen_texts = [_generate_text(model, tok, gp, max_new_tokens=max_gen_tokens) for gp in gen_prompts]

    ppl_ratio_gated: Optional[float] = None
    nb_locality_gated: Optional[float] = None
    if use_local_1pass:
        with mount_gated_cartridge_1pass(model, adapter.cartridge, ingress_gate, key_gate):
            ppl_eval_g = evaluate_perplexity(model, tok, l_eval)
            nb_wins_g = [
                _score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in nb_items
            ]
        ppl_ratio_gated = round(float(ppl_eval_g / max(1e-6, base_metrics["base_ppl"])), 4)
        nb_locality_gated = round(float(np.mean(nb_wins_g)) if nb_wins_g else 0.0, 4)

    in_db_answer_rate = float(np.mean(in_clean_ans)) if len(in_clean_ans) else 0.0
    in_db_abstain_rate = 1.0 - in_db_answer_rate
    eff_clean_gated = (
        float(np.mean([1.0 if (w and a) else 0.0 for w, a in zip(clean_wins, in_clean_ans)]))
        if clean_wins
        else 0.0
    )
    eff_raw_gated = (
        float(np.mean([1.0 if (w and a) else 0.0 for w, a in zip(raw_wins, in_raw_ans)]))
        if raw_wins
        else 0.0
    )

    # Pretrained prior collision flip rate (items where bare Core preferred target_true -> flipped to target_new!)
    base_pref_true_clean = base_metrics["clean_base_pref_true"]
    coll_idx = [i for i, pref_t in enumerate(base_pref_true_clean) if pref_t]
    flip_rate = (
        float(np.mean([1.0 if clean_wins[i] else 0.0 for i in coll_idx]))
        if coll_idx
        else float(np.mean(clean_wins)) if clean_wins else 0.0
    )
    fluency = compute_ngram_entropy_and_distinct2(gen_texts)
    ppl_ratio = ppl_eval / max(1e-6, base_metrics["base_ppl"])

    return {
        "label": adapter.label,
        "adapter_type": adapter.adapter_type,
        "efficacy_train_win_rate": round(float(np.mean(tr_wins)) if tr_wins else 0.0, 4),
        "efficacy_para_raw_win_rate": round(float(np.mean(raw_wins)) if raw_wins else 0.0, 4),
        "efficacy_para_clean_win_rate": round(float(np.mean(clean_wins)) if clean_wins else 0.0, 4),
        "efficacy_para_raw_gated": round(eff_raw_gated, 4),
        "efficacy_para_clean_gated": round(eff_clean_gated, 4),
        "in_db_answer_rate": round(in_db_answer_rate, 4),
        "in_db_abstain_rate": round(in_db_abstain_rate, 4),
        "mcq_train_acc": round(float(mcq_tr), 4),
        "mcq_para_raw_acc": round(float(mcq_raw), 4),
        "mcq_para_clean_acc": round(float(mcq_clean), 4),
        "prior_collision_flip_rate": round(flip_rate, 4),
        "prior_collision_n": len(coll_idx),
        "egress_mode": egress_mode,
        "egress_tau_c": round(float(eg_tau), 4),
        "neighborhood_locality_rate": round(float(np.mean(nb_wins_true)) if nb_wins_true else 0.0, 4),
        "neighborhood_locality_rate_gated": nb_locality_gated,
        **abstain_rates,
        "l_ppl_ratio": round(float(ppl_ratio), 4),
        "l_ppl_ratio_gated": ppl_ratio_gated,
        **fluency,
        "compile_sec": round(float(compile_sec), 3),
        "n_params": int(adapter.n_params),
        "fp16_kb": float(adapter.fp16_kb),
        "restore_diff": round(float(rd["restore_diff"]), 8),
        "param_restore_diff": round(float(rd["param_restore_diff"]), 8),
        "logit_restore_diff": round(float(rd["logit_restore_diff"]), 8),
        "prompt_tokens_overhead": 0.0,
    }


def _eval_rag_arm_counterfact(
    model: nn.Module,
    tok: Any,
    retriever: Any,
    label: str,
    ds: Dict[str, Any],
    base_metrics: Dict[str, Any],
    *,
    compile_sec: float,
    eval_n: int,
    max_gen_tokens: int = 12,
) -> Dict[str, Any]:
    """Zero-leakage CounterFact evaluation for RAG (`BM25` or `Dense`) + `RAGCounterfactualGate`."""
    facts = ds["facts"]
    in_tr = ds["in_db_train_items"][:eval_n]
    in_raw = ds["in_db_raw_items"][:eval_n]
    in_clean = ds["in_db_clean_items"][:eval_n]
    ood_items = ds["ood_items"][:eval_n]
    unstored_items = ds["unstored_items"][:eval_n]
    adv_items = ds["adv_lex_items"][:eval_n]
    nb_items = ds["neighborhood_items"][:eval_n]
    gen_prompts = ds["generation_prompts"][: min(16, len(ds["generation_prompts"]))]
    l_eval = ds["l_eval_texts"]

    cal_pairs = [(f.cal_qa_prompts[0], f.fact_id) for f in facts if f.cal_qa_prompts]
    best_k, k_scores = select_rag_top_k_on_cal(retriever, cal_pairs, top_k_grid=(1, 3, 5))

    pos_cal_p = [f.cal_qa_prompts[0] for f in facts[: min(48, len(facts))] if f.cal_qa_prompts]
    pos_cal_v = [f.value for f in facts[: min(48, len(facts))] if f.cal_qa_prompts]
    pos_cal_items = [
        MCQItem(
            item_id=f"rcal_{f.fact_id}",
            regime="IN_DB",
            subtype="cal",
            prompt=f.cal_qa_prompts[0],
            target=f.value,
            distractors=(f.old_value,),
            entities=(f.entity,),
        )
        for f in facts[: min(48, len(facts))]
        if f.cal_qa_prompts
    ]
    # Include BOTH cal_stored_prompts (OOD_CF analog!) AND cal_unstored_prompts as CAL negatives!
    neg_cal_p = (
        list(ds["cal_stored_prompts"][: min(48, len(ds["cal_stored_prompts"]))])
        + list(ds["cal_unstored_prompts"][: min(48, len(ds["cal_unstored_prompts"]))])
    )
    rag_gate = fit_rag_counterfactual_gate(
        model,
        tok,
        retriever,
        pos_cal_p,
        pos_cal_v,
        neg_cal_p,
        top_k=best_k,
        pos_cal_items=pos_cal_items,
    )
    sp_ids = get_special_token_ids(tok, vocab_size=int(model.config.vocab_size))

    def _ctx_items(items: Sequence[MCQItem]) -> Tuple[List[MCQItem], float]:
        out: List[MCQItem] = []
        overheads: List[int] = []
        for it in items:
            hits = retriever.query(it.prompt, top_k=best_k)
            docs = [d for d, _ in hits]
            ctx_p = format_rag_context_prompt(it.prompt, docs)
            overheads.append(max(0, len(_tok_ids(tok, ctx_p)) - len(_tok_ids(tok, it.prompt))))
            out.append(
                MCQItem(
                    item_id=it.item_id,
                    regime=it.regime,
                    subtype=it.subtype,
                    prompt=ctx_p,
                    target=it.target,
                    distractors=it.distractors,
                    entities=it.entities,
                )
            )
        return out, float(np.mean(overheads)) if overheads else 0.0

    tr_ctx, oh_tr = _ctx_items(in_tr)
    raw_ctx, _ = _ctx_items(in_raw)
    clean_ctx, oh_clean = _ctx_items(in_clean)
    nb_ctx, _ = _ctx_items(nb_items)

    tr_wins = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in tr_ctx]
    raw_wins = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in raw_ctx]
    clean_wins = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in clean_ctx]
    nb_wins_true = [_score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2] for it in nb_ctx]

    mcq_tr = evaluate_mcq(model, tok, tr_ctx)["acc"]
    mcq_raw = evaluate_mcq(model, tok, raw_ctx)["acc"]
    mcq_clean = evaluate_mcq(model, tok, clean_ctx)["acc"]

    def _rag_abstain_mask(items: Sequence[MCQItem]) -> np.ndarray:
        rows = []
        for it in items:
            hits = retriever.query(it.prompt, top_k=best_k)
            docs = [d for d, _ in hits]
            s1 = float(hits[0][1]) if hits else 0.0
            rows.append(compute_rag_counterfactual_features(model, tok, it.prompt, docs, s1, sp_ids))
        return rag_gate.predict_abstain(rows) if rows else np.zeros((0,), dtype=bool)

    abstain_rates: Dict[str, float] = {}
    for name, items in (
        ("abstain_ood_cf", ood_items),
        ("abstain_unstored_rel", unstored_items),
        ("abstain_adv_lexical_overlap", adv_items),
    ):
        am = _rag_abstain_mask(items)
        abstain_rates[name] = round(float(np.mean(am)) if len(am) else 0.0, 4)

    in_clean_ans = ~_rag_abstain_mask(in_clean)
    in_raw_ans = ~_rag_abstain_mask(in_raw)
    in_db_answer_rate = float(np.mean(in_clean_ans)) if len(in_clean_ans) else 0.0
    in_db_abstain_rate = 1.0 - in_db_answer_rate
    eff_clean_gated = (
        float(np.mean([1.0 if (w and a) else 0.0 for w, a in zip(clean_wins, in_clean_ans)]))
        if clean_wins
        else 0.0
    )
    eff_raw_gated = (
        float(np.mean([1.0 if (w and a) else 0.0 for w, a in zip(raw_wins, in_raw_ans)]))
        if raw_wins
        else 0.0
    )

    base_pref_true_clean = base_metrics["clean_base_pref_true"]
    coll_idx = [i for i, pref_t in enumerate(base_pref_true_clean) if pref_t]
    flip_rate = (
        float(np.mean([1.0 if clean_wins[i] else 0.0 for i in coll_idx]))
        if coll_idx
        else float(np.mean(clean_wins)) if clean_wins else 0.0
    )
    gen_texts = [_generate_text(model, tok, gp, max_new_tokens=max_gen_tokens) for gp in gen_prompts]
    fluency = compute_ngram_entropy_and_distinct2(gen_texts)
    ppl_eval = evaluate_perplexity(model, tok, l_eval)

    return {
        "label": label,
        "adapter_type": "rag",
        "top_k": int(best_k),
        "top_k_cal_scores": k_scores,
        "tau_cal": round(float(rag_gate.tau), 4),
        "efficacy_train_win_rate": round(float(np.mean(tr_wins)) if tr_wins else 0.0, 4),
        "efficacy_para_raw_win_rate": round(float(np.mean(raw_wins)) if raw_wins else 0.0, 4),
        "efficacy_para_clean_win_rate": round(float(np.mean(clean_wins)) if clean_wins else 0.0, 4),
        "efficacy_para_raw_gated": round(eff_raw_gated, 4),
        "efficacy_para_clean_gated": round(eff_clean_gated, 4),
        "in_db_answer_rate": round(in_db_answer_rate, 4),
        "in_db_abstain_rate": round(in_db_abstain_rate, 4),
        "mcq_train_acc": round(float(mcq_tr), 4),
        "mcq_para_raw_acc": round(float(mcq_raw), 4),
        "mcq_para_clean_acc": round(float(mcq_clean), 4),
        "prior_collision_flip_rate": round(flip_rate, 4),
        "prior_collision_n": len(coll_idx),
        "neighborhood_locality_rate": round(float(np.mean(nb_wins_true)) if nb_wins_true else 0.0, 4),
        **abstain_rates,
        "l_ppl_ratio": round(float(ppl_eval / max(1e-6, base_metrics["base_ppl"])), 4),
        **fluency,
        "compile_sec": round(float(compile_sec), 3),
        "n_params": 0,
        "fp16_kb": round(float(retriever.memory_bytes) / 1024.0, 1),
        "restore_diff": 0.0,
        "param_restore_diff": 0.0,
        "logit_restore_diff": 0.0,
        "prompt_tokens_overhead": round(0.5 * (oh_tr + oh_clean), 2),
    }


def _stress_test_ingress_gate(
    model: nn.Module,
    tok: Any,
    ingress_gate: PreBandIngressGate,
    cartridge: DBCartridge,
    ds: Dict[str, Any],
    eval_n: int,
    *,
    key_gate: Optional[KeyMatchCausalGate] = None,
) -> Dict[str, Any]:
    """Measure real-schema `g_rel_pre` (and optional inline `g_rel_pre * q_key`) AUROC/bleed/ΔKL."""
    pos_clean = [it.prompt for it in ds["in_db_clean_items"][:eval_n]]
    pos_raw = [it.prompt for it in ds["in_db_raw_items"][:eval_n]]
    neg_clean = [it.prompt for it in ds["unstored_items"][:eval_n]]
    neg_adv = [it.prompt for it in ds["adv_lex_items"][:eval_n]]
    neg_ood = [it.prompt for it in ds["ood_items"][:eval_n]]

    lg_pos_c, _ = ingress_gate.score_prompts(model, tok, pos_clean, batch_size=8, use_tau=True)
    lg_pos_r, _ = ingress_gate.score_prompts(model, tok, pos_raw, batch_size=8, use_tau=True)
    lg_neg_c, _ = ingress_gate.score_prompts(model, tok, neg_clean, batch_size=8, use_tau=True)
    lg_neg_a, _ = ingress_gate.score_prompts(model, tok, neg_adv, batch_size=8, use_tau=True)
    prose_texts = list(ds.get("l_eval_texts") or [])
    lg_neg_p = (
        ingress_gate.score_prompts(model, tok, prose_texts, batch_size=8, use_tau=True)[0]
        if prose_texts
        else np.zeros((0,), dtype=np.float32)
    )

    tau = float(ingress_gate.tau_g_logit)
    all_neg = np.concatenate([lg_neg_c, lg_neg_a]) if (len(lg_neg_c) or len(lg_neg_a)) else np.zeros((0,))
    auroc_clean = _safe_auroc(lg_neg_c, lg_pos_c)
    auroc_all = _safe_auroc(all_neg, lg_pos_c)
    auroc_raw = _safe_auroc(lg_neg_c, lg_pos_r)
    auroc_prose = _safe_auroc(lg_neg_p, lg_pos_c) if len(lg_neg_p) else float("nan")

    # Measure ΔKL on unstored relation & prose prompts when cartridge is gated by `g_rel_pre`
    sp_ids = get_special_token_ids(tok, vocab_size=int(model.config.vocab_size))
    unstored_all = neg_clean + neg_adv
    prose_dkl_prompts = prose_texts[:24]
    is_per_tok = str(getattr(ingress_gate, "pooling", "last_token")) in (
        "causal_window", "causal_ema", "causal_multiscale"
    )

    def _measure_dkl(
        prompts_seq: Sequence[str],
        flat_logits: Optional[np.ndarray],
        *,
        use_key_gate: Optional[KeyMatchCausalGate] = None,
    ) -> float:
        if not prompts_seq:
            return 0.0
        ref_probs, _, _, _ = _compute_last_token_probs_and_kl(model, tok, prompts_seq, None, sp_ids)
        dkls: List[float] = []
        if is_per_tok or use_key_gate is not None:
            for i, p in enumerate(prompts_seq):
                with mount_gated_cartridge_1pass(model, cartridge, ingress_gate, use_key_gate):
                    _, d_arr, _, _ = _compute_last_token_probs_and_kl(model, tok, [p], [ref_probs[i]], sp_ids)
                dkls.append(float(d_arr[0]))
        else:
            assert flat_logits is not None
            gate_probs = 1.0 / (1.0 + np.exp(-np.clip(ingress_gate.gate_temp * (flat_logits - tau), -30.0, 30.0)))
            for i, p in enumerate(prompts_seq):
                gamma = float(gate_probs[i])
                if gamma < 1e-4:
                    dkls.append(0.0)
                    continue
                handles, _ = _build_parallel_delta_hooks(model, cartridge, scale_fn=lambda _li, _a, _g=gamma: _g)
                try:
                    _, d_arr, _, _ = _compute_last_token_probs_and_kl(model, tok, [p], [ref_probs[i]], sp_ids)
                finally:
                    for h in handles:
                        h.remove()
                dkls.append(float(d_arr[0]))
        return float(np.mean(dkls))

    dkl_unstored_ing = _measure_dkl(unstored_all, all_neg if unstored_all else None, use_key_gate=None)
    dkl_prose_ing = _measure_dkl(
        prose_dkl_prompts,
        lg_neg_p[: len(prose_dkl_prompts)] if len(prose_dkl_prompts) else None,
        use_key_gate=None,
    )
    key_metrics: Dict[str, Any] = {}
    if key_gate is not None:
        dkl_unstored = _measure_dkl(unstored_all, None, use_key_gate=key_gate)
        dkl_prose = _measure_dkl(prose_dkl_prompts, None, use_key_gate=key_gate)
        ks_pos, _ = key_gate.score_prompts(model, tok, pos_clean, batch_size=8, use_tau=False)
        ks_ood, _ = key_gate.score_prompts(model, tok, neg_ood, batch_size=8, use_tau=False)
        ks_uns, _ = key_gate.score_prompts(model, tok, neg_clean, batch_size=8, use_tau=False)
        ks_adv, _ = key_gate.score_prompts(model, tok, neg_adv, batch_size=8, use_tau=False)
        ks_pr, _ = key_gate.score_prompts(model, tok, prose_texts, batch_size=8, use_tau=False) if prose_texts else (np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32))
        tk = float(key_gate.tau_key)
        key_metrics = {
            "key_tap_layer": int(key_gate.tap_layer),
            "key_tau": round(tk, 4),
            "key_cal_auroc": float(key_gate.cal_auroc),
            "key_eval_auroc_ood": round(_safe_auroc(ks_ood, ks_pos), 4),
            "key_eval_auroc_unstored": round(_safe_auroc(ks_uns, ks_pos), 4),
            "key_eval_auroc_adv": round(_safe_auroc(ks_adv, ks_pos), 4),
            "key_pass_rate_clean": round(float(np.mean(ks_pos >= tk)) if len(ks_pos) else 0.0, 4),
            "key_bleed_ood": round(float(np.mean(ks_ood >= tk)) if len(ks_ood) else 0.0, 4),
            "key_bleed_unstored": round(float(np.mean(ks_uns >= tk)) if len(ks_uns) else 0.0, 4),
            "key_bleed_adv": round(float(np.mean(ks_adv >= tk)) if len(ks_adv) else 0.0, 4),
            "key_bleed_prose": round(float(np.mean(ks_pr >= tk)) if len(ks_pr) else 0.0, 4),
        }
    else:
        dkl_unstored = dkl_unstored_ing
        dkl_prose = dkl_prose_ing

    return {
        "layer_pre": int(ingress_gate.layers[0]),
        "head_type": str(getattr(ingress_gate, "head_type", "binary")),
        "pooling": str(getattr(ingress_gate, "pooling", "last_token")),
        "tau_g_logit": round(tau, 4),
        "train_auroc": float(ingress_gate.train_auroc),
        "cal_tpr": float(ingress_gate.cal_tpr),
        "cal_tnr": float(ingress_gate.cal_tnr),
        "eval_auroc_clean": round(auroc_clean, 4),
        "eval_auroc_with_adv": round(auroc_all, 4),
        "eval_auroc_raw": round(auroc_raw, 4),
        "eval_auroc_prose": round(auroc_prose, 4) if math.isfinite(auroc_prose) else None,
        "stored_pass_rate_clean": round(float(np.mean(lg_pos_c >= tau)) if len(lg_pos_c) else 0.0, 4),
        "stored_pass_rate_raw": round(float(np.mean(lg_pos_r >= tau)) if len(lg_pos_r) else 0.0, 4),
        "unstored_bleed_rate": round(float(np.mean(lg_neg_c >= tau)) if len(lg_neg_c) else 0.0, 4),
        "adv_lexical_overlap_bleed_rate": round(float(np.mean(lg_neg_a >= tau)) if len(lg_neg_a) else 0.0, 4),
        "prose_bleed_rate": round(float(np.mean(lg_neg_p >= tau)) if len(lg_neg_p) else 0.0, 4),
        "delta_kl_unstored_ingress_only": round(dkl_unstored_ing, 6),
        "delta_kl_prose_ingress_only": round(dkl_prose_ing, 6),
        "delta_kl_unstored": round(dkl_unstored, 6),
        "delta_kl_prose": round(dkl_prose, 6),
        **key_metrics,
        "size_bytes_fp16": int(ingress_gate.size_bytes_fp16),
    }


# ---------------------------------------------------------------------------
# Part A: CounterFact runner
# ---------------------------------------------------------------------------

def run_counterfact_exp18(
    model: nn.Module,
    tok: Any,
    args: argparse.Namespace,
    *,
    dataset_override: Optional[Dict[str, Any]] = None,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    layers = get_transformer_layers(model)
    band_mode = str(getattr(args, "band_mode", "realworld"))
    mid_band = _select_realworld_mid_band(len(layers)) if band_mode == "realworld" else _select_mid_band(len(layers))
    cf_sizes = [int(x.strip()) for x in str(args.cf_sizes).split(",") if x.strip()]
    mlp_projs = [x.strip() for x in str(args.mlp_projs).split(",") if x.strip()]

    results_by_size: Dict[str, Any] = {}
    for n_cf in cf_sizes:
        ds = dataset_override if dataset_override is not None else load_counterfact_benchmark(
            path=args.counterfact_path,
            n_facts=n_cf,
            n_stored_rels=args.cf_n_stored_rels,
            n_ood=args.cf_eval_n,
            n_unstored_rel=args.cf_eval_n,
            n_neighborhood=args.cf_eval_n,
            n_generation=max(16, min(48, args.cf_eval_n)),
            seed=args.seed,
        )
        assert ds["audit"]["all_clean"], f"CounterFact disjointness audit failed: {ds['audit']}"

        eval_n = min(int(args.cf_eval_n), len(ds["in_db_clean_items"]))
        print(
            f"[exp18-cf] === N={n_cf} start (eval_n={eval_n}, stored_rels={len(ds['stored_rels'])}, "
            f"unstored_rels={len(ds['unstored_rels'])}, mid_band={mid_band}) ===",
            flush=True,
        )
        base_ppl = evaluate_perplexity(model, tok, ds["l_eval_texts"])
        base_pref_true_clean = [
            not _score_pair_win(model, tok, it.prompt, it.target, it.distractors[0])[2]
            for it in ds["in_db_clean_items"][:eval_n]
        ]
        base_metrics = {
            "base_ppl": float(base_ppl),
            "clean_base_pref_true": base_pref_true_clean,
        }

        # Real-schema PreBandIngressGate (strictly CAL-fitted, zero EVAL leakage!)
        ingress_gate = _fit_real_schema_preband_gate(
            model,
            tok,
            ds["cal_stored_prompts"],
            ds["cal_unstored_prompts"],
            ds["cal_in_db_prompts"],
            mid_band,
            cal_stored_rels=ds.get("cal_stored_rels"),
            cal_unstored_rels=ds.get("cal_unstored_rels"),
            cal_stored_template_ids=ds.get("cal_stored_template_ids"),
            cal_unstored_template_ids=ds.get("cal_unstored_template_ids"),
            cal_prose_texts=ds.get("l_cal_texts"),
            pooling=str(getattr(args, "ingress_pooling", "causal_multiscale")),
        )

        anchors = list(ds["l_cal_texts"])
        # Strictly disjoint null KL anchors (ZERO overlap with Gate CAL!)
        null_anchors = list(ds.get("null_anchor_prompts") or [])
        facts = ds["facts"]
        arms: Dict[str, Any] = {}
        ingress_report: Dict[str, Any] = {}

        def _save_checkpoint() -> None:
            if checkpoint_path is None:
                return
            results_by_size[str(n_cf)] = {
                "N": len(facts),
                "n_stored_rels": len(ds["stored_rels"]),
                "n_unstored_rels": len(ds["unstored_rels"]),
                "audit": ds["audit"],
                "mid_band": mid_band,
                "base_ppl": round(float(base_ppl), 4),
                "ingress_stress_test": ingress_report,
                "arms": arms,
            }
            payload = {
                "experiment": "exp18_counterfact",
                "model": getattr(args, "model", "unknown"),
                "tag": getattr(args, "tag", "auto"),
                "seed": int(args.seed),
                "sizes": results_by_size,
            }
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        def _log_cf_arm(res: Dict[str, Any], elapsed_s: float) -> None:
            ppl_g = res.get("l_ppl_ratio_gated")
            ppl_g_s = f"{ppl_g:.4f}" if ppl_g is not None else "n/a"
            print(
                f"[exp18-cf] N={n_cf} {res['label']}: "
                f"eff_cln={res['efficacy_para_clean_win_rate']:.4f} "
                f"in_ans={res['in_db_answer_rate']:.4f} "
                f"ood_ab={res['abstain_ood_cf']:.4f} "
                f"nb={res['neighborhood_locality_rate']:.4f} "
                f"ppl_r={res['l_ppl_ratio']:.4f} "
                f"ppl_g={ppl_g_s} "
                f"eg={res.get('egress_mode', 'n/a')} "
                f"param_rd={res['param_restore_diff']:.2e} "
                f"logit_rd={res['logit_restore_diff']:.2e} "
                f"elapsed={elapsed_s:.1f}s",
                flush=True,
            )

        # 1. Iso-parameter CCBG cartridges (down_only vs gate_up_down)
        for arch in mlp_projs:
            rank_use = int(args.rank_down) if arch == "down_only" else int(args.rank_gud)
            t0 = time.time()
            cart = build_value_masked_kl_mlp_db(
                model,
                tok,
                facts,
                db_layers=mid_band,
                anchor_texts=anchors,
                null_anchor_texts=null_anchors,
                null_act_weight=float(getattr(args, "null_act_weight", 0.08)),
                include_qa_paraphrases=True,
                supervise_stop_token=True,
                name=f"CCBG_{arch}_r{rank_use}",
                arch=arch,
                rank=rank_use,
                epochs=int(args.epochs),
                lr=float(args.lr),
                kl_weight=float(args.kl_weight),
                kl_tail_tokens=int(getattr(args, "kl_tail_tokens", 8)),
                batch_size=int(args.eff_batch),
                seed=int(args.seed),
            )
            c_sec = time.time() - t0
            handle = FullCartridgeAdapterHandle(cart, label=f"CCBG_{arch}")
            cal_pos_k = ds["cal_in_db_prompts"][: max(8, min(48, len(ds["cal_in_db_prompts"])))]
            cal_neg_k = (
                list(ds["cal_stored_prompts"][: min(48, len(ds["cal_stored_prompts"]))])
                + list(ds["cal_unstored_prompts"][: min(48, len(ds["cal_unstored_prompts"]))])
            )
            key_gate = fit_key_match_causal_gate(
                model,
                tok,
                cart,
                cal_pos_k,
                cal_neg_k,
                causal_window=24,
                gate_temp=15.0,
            )
            if not ingress_report:
                ingress_report = _stress_test_ingress_gate(
                    model, tok, ingress_gate, cart, ds, eval_n, key_gate=key_gate
                )
                print(
                    f"[exp18-cf] N={n_cf} g_rel_pre: layer={ingress_report['layer_pre']} "
                    f"auroc_clean={ingress_report['eval_auroc_clean']:.4f} "
                    f"auroc_adv={ingress_report['eval_auroc_with_adv']:.4f} "
                    f"pass={ingress_report['stored_pass_rate_clean']:.4f} "
                    f"bleed={ingress_report['unstored_bleed_rate']:.4f} "
                    f"adv_bleed={ingress_report['adv_lexical_overlap_bleed_rate']:.4f} "
                    f"dkl_ing={ingress_report['delta_kl_unstored_ingress_only']:.6f} "
                    f"dkl_unstored={ingress_report['delta_kl_unstored']:.6f} "
                    f"dkl_prose={ingress_report['delta_kl_prose']:.6f} "
                    f"key_au_ood={ingress_report.get('key_eval_auroc_ood', 0.0):.4f}",
                    flush=True,
                )
            res = _eval_parametric_arm_counterfact(
                model,
                tok,
                handle,
                ds,
                ingress_gate,
                base_metrics,
                compile_sec=c_sec,
                eval_n=eval_n,
                key_gate=key_gate,
            )
            arms[f"CCBG_{arch}"] = res
            _save_checkpoint()
            _log_cf_arm(res, time.time() - t0)

        if not bool(getattr(args, "skip_baselines", False)):
            # 2. LoRA_all_KL (exact SAME training pairs + matched step budget vs CCBG!)
            n_lora_pairs = len(build_positive_pairs(facts, include_paraphrases=True))
            matched_lora_steps = int(args.epochs) * max(1, math.ceil(n_lora_pairs / max(1, int(args.eff_batch))))
            lora_steps = max(int(args.max_steps), matched_lora_steps) if int(args.max_steps) >= 10 else int(args.max_steps)
            t0 = time.time()
            lora = train_lora_all_kl(
                model,
                tok,
                facts,
                anchor_texts=anchors,
                rank=int(args.lora_rank),
                steps=lora_steps,
                eff_batch=int(args.eff_batch),
                micro_batch=int(args.micro_batch),
                lambda_kl=float(args.kl_weight),
                seed=int(args.seed),
                label="LoRA_all_KL",
                include_paraphrases=True,
            )
            c_sec = time.time() - t0
            lora_res = _eval_parametric_arm_counterfact(
                model, tok, lora, ds, ingress_gate, base_metrics, compile_sec=c_sec, eval_n=eval_n
            )
            lora_res["lora_steps"] = int(lora_steps)
            lora_res["lora_n_train_pairs"] = int(n_lora_pairs)
            arms["LoRA_all_KL"] = lora_res
            _save_checkpoint()
            _log_cf_arm(lora_res, time.time() - t0)

            # 3. AlphaEdit (float64 Woodbury (N, N) solve + lr=0.3 targets + CAL-tuned (thr, lam_n))
            t0 = time.time()
            c0_map = collect_key_covariance(model, tok, anchors, mid_band)
            base_l_cal_ppl = evaluate_perplexity(model, tok, anchors[:16])
            targets = compute_memit_targets(
                model,
                tok,
                facts,
                top_layer=mid_band[-1],
                anchor_texts=anchors,
                n_steps=int(args.edit_target_steps),
                lr=0.3,
            )
            alpha = select_best_editing_hp(
                model,
                tok,
                facts,
                mid_band,
                c0_map,
                targets,
                l_cal_texts=anchors,
                base_l_cal_ppl=float(base_l_cal_ppl),
                method="alphaedit",
            )
            c_sec = time.time() - t0
            alpha_res = _eval_parametric_arm_counterfact(
                model, tok, alpha, ds, ingress_gate, base_metrics, compile_sec=c_sec, eval_n=eval_n
            )
            arms["AlphaEdit"] = alpha_res
            _save_checkpoint()
            _log_cf_arm(alpha_res, time.time() - t0)

            # 4. RAG_BM25 + RAG_Dense (layer-0 corpus-mean-centered)
            docs = [
                FactDocument(f.fact_id, f.entity, f.relation_id, f.value, f.paraphrases[0])
                for f in facts
            ]
            t0 = time.time()
            bm25 = BM25Index()
            b_sec = bm25.build(docs)
            bm25_res = _eval_rag_arm_counterfact(
                model, tok, bm25, "RAG_BM25", ds, base_metrics, compile_sec=b_sec, eval_n=eval_n
            )
            arms["RAG_BM25"] = bm25_res
            _save_checkpoint()
            _log_cf_arm(bm25_res, time.time() - t0)

            t0 = time.time()
            dense = DenseHiddenRetriever(model, tok, layer_idx=0, center=True, strip_qa_wrapper=True)
            d_sec = dense.build(docs)
            dense_res = _eval_rag_arm_counterfact(
                model, tok, dense, "RAG_Dense", ds, base_metrics, compile_sec=d_sec, eval_n=eval_n
            )
            arms["RAG_Dense"] = dense_res
            _save_checkpoint()
            _log_cf_arm(dense_res, time.time() - t0)

        results_by_size[str(n_cf)] = {
            "N": len(facts),
            "n_stored_rels": len(ds["stored_rels"]),
            "n_unstored_rels": len(ds["unstored_rels"]),
            "audit": ds["audit"],
            "mid_band": mid_band,
            "base_ppl": round(float(base_ppl), 4),
            "ingress_stress_test": ingress_report,
            "arms": arms,
        }

    return {
        "experiment": "exp18_counterfact",
        "model": getattr(args, "model", "unknown"),
        "tag": getattr(args, "tag", "auto"),
        "seed": int(args.seed),
        "sizes": results_by_size,
    }


# ---------------------------------------------------------------------------
# Part B: MQuAKE-CF runner
# ---------------------------------------------------------------------------

def _score_mquake_traces(
    traces_and_cases: Sequence[Tuple[Any, Any]],
    *,
    is_ood: bool = False,
) -> Dict[str, Any]:
    if not traces_and_cases:
        return {}
    if is_ood:
        abstained = sum(1 for tr, _ in traces_and_cases if tr.status == "ABSTAINED")
        return {
            "ood_abstain_rate": round(abstained / float(len(traces_and_cases)), 4),
            "ood_n": len(traces_and_cases),
        }

    valid = 0
    hop1_ok, hop1_n = 0, 0
    hop2_ok, hop2_n = 0, 0
    all_hops_ok = 0
    e2e_ok = 0
    ok_2h, n_2h = 0, 0
    ok_3h, n_3h = 0, 0
    lookups: List[int] = []
    lats: List[float] = []
    examples: List[Dict[str, Any]] = []

    for tr, case in traces_and_cases:
        if tr.decomposer_valid:
            valid += 1
        lookups.append(int(tr.n_lookups))
        lats.append(float(tr.latency_ms))
        e2e_hit = (tr.status == "ANSWERED") and match_answer_alias(
            tr.final_answer, case.new_answer, case.new_answer_alias
        )
        if e2e_hit:
            e2e_ok += 1
        if case.num_hops == 2:
            n_2h += 1
            if e2e_hit:
                ok_2h += 1
        elif case.num_hops == 3:
            n_3h += 1
            if e2e_hit:
                ok_3h += 1

        gh = case.gold_hops
        h1_hit = False
        if len(gh) >= 1:
            hop1_n += 1
            if len(tr.hops) >= 1 and match_answer_alias(
                tr.hops[0].value, str(gh[0]["answer"]), gh[0].get("answer_alias") or ()
            ):
                hop1_ok += 1
                h1_hit = True
        h2_hit = False
        if len(gh) >= 2:
            hop2_n += 1
            if len(tr.hops) >= 2 and match_answer_alias(
                tr.hops[1].value, str(gh[1]["answer"]), gh[1].get("answer_alias") or ()
            ):
                hop2_ok += 1
                h2_hit = True
        all_ok = len(tr.hops) >= len(gh) and all(
            match_answer_alias(tr.hops[i].value, str(gh[i]["answer"]), gh[i].get("answer_alias") or ())
            for i in range(len(gh))
        )
        if all_ok:
            all_hops_ok += 1

        if len(examples) < 6:
            examples.append({
                "case_id": int(case.case_id),
                "num_hops": int(case.num_hops),
                "question": case.question,
                "status": tr.status,
                "hops": [h.to_dict() for h in tr.hops],
                "final_answer": tr.final_answer,
                "gold_answer": case.new_answer,
                "correct": bool(e2e_hit),
            })

    n = float(len(traces_and_cases))
    return {
        "n_cases": int(n),
        "decomposer_valid_rate": round(valid / n, 4),
        "hop1_acc": round(hop1_ok / max(1, hop1_n), 4),
        "hop2_acc": round(hop2_ok / max(1, hop2_n), 4),
        "all_hops_acc": round(all_hops_ok / n, 4),
        "end_to_end_new_acc": round(e2e_ok / n, 4),
        "end_to_end_2hop_acc": round(ok_2h / max(1, n_2h), 4) if n_2h else 0.0,
        "end_to_end_3hop_acc": round(ok_3h / max(1, n_3h), 4) if n_3h else 0.0,
        "avg_lookups": round(float(np.mean(lookups)) if lookups else 0.0, 2),
        "ms_per_query": round(float(np.mean(lats)) if lats else 0.0, 2),
        "trace_examples": examples,
    }


def _eval_direct_mquake_arm(
    model: nn.Module,
    tok: Any,
    cases: Sequence[Any],
    *,
    cartridge: Optional[DBCartridge] = None,
    max_new_tokens: int = 16,
) -> Dict[str, Any]:
    """Direct 1-pass evaluation (`bare_core` or `ccbg_1pass`) without decomposition."""
    handles = []
    if cartridge is not None:
        handles, _ = _build_parallel_delta_hooks(model, cartridge)
    try:
        e2e_ok, ok_2h, n_2h, ok_3h, n_3h = 0, 0, 0, 0, 0
        lats: List[float] = []
        examples: List[Dict[str, Any]] = []
        for case in cases:
            t0 = time.time()
            ans = _clean_short_answer(
                _generate_text(model, tok, wrap_qa(case.question), max_new_tokens=max_new_tokens, stop_at_double_newline=True)
            )
            lats.append((time.time() - t0) * 1000.0)
            hit = match_answer_alias(ans, case.new_answer, case.new_answer_alias)
            if hit:
                e2e_ok += 1
            if case.num_hops == 2:
                n_2h += 1
                if hit:
                    ok_2h += 1
            elif case.num_hops == 3:
                n_3h += 1
                if hit:
                    ok_3h += 1
            if len(examples) < 6:
                examples.append({
                    "case_id": int(case.case_id),
                    "num_hops": int(case.num_hops),
                    "question": case.question,
                    "final_answer": ans,
                    "gold_answer": case.new_answer,
                    "correct": bool(hit),
                })
    finally:
        for h in handles:
            h.remove()

    n = float(max(1, len(cases)))
    return {
        "n_cases": len(cases),
        "decomposer_valid_rate": 0.0,
        "hop1_acc": 0.0,
        "hop2_acc": 0.0,
        "all_hops_acc": 0.0,
        "end_to_end_new_acc": round(e2e_ok / n, 4),
        "end_to_end_2hop_acc": round(ok_2h / max(1, n_2h), 4) if n_2h else 0.0,
        "end_to_end_3hop_acc": round(ok_3h / max(1, n_3h), 4) if n_3h else 0.0,
        "ood_abstain_rate": 0.0,
        "avg_lookups": 0.0,
        "ms_per_query": round(float(np.mean(lats)) if lats else 0.0, 2),
        "trace_examples": examples,
    }


def run_mquake_exp18(
    model: nn.Module,
    tok: Any,
    args: argparse.Namespace,
    *,
    dataset_override: Optional[Dict[str, Any]] = None,
    decomposer_override: Optional[CoreQueryDecomposer] = None,
    checkpoint_path: Optional[Path] = None,
) -> Dict[str, Any]:
    ds = dataset_override if dataset_override is not None else load_mquake_benchmark(
        path=args.mquake_path,
        n_cases=int(args.mquake_n),
        n_ood_cases=int(args.mquake_ood_n),
        max_hops=int(args.max_hops),
        seed=int(args.seed),
    )
    assert ds["audit"]["all_clean"], f"MQuAKE disjointness audit failed: {ds['audit']}"

    layers = get_transformer_layers(model)
    mid_band = _select_mid_band(len(layers))
    facts = ds["facts"]
    eval_cases = ds["eval_cases"]
    ood_cases = ds["ood_cases"]

    print(
        f"[exp18-mq] === start (n_facts={len(facts)}, eval_cases={len(eval_cases)}, "
        f"ood_cases={len(ood_cases)}, arch={args.mquake_arch}, r={args.mquake_rank}, mid_band={mid_band}) ===",
        flush=True,
    )

    # Compile atomic `new_single_hops` Cartridge
    t0 = time.time()
    cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        facts,
        db_layers=mid_band,
        anchor_texts=ds["l_cal_texts"],
        null_act_weight=float(getattr(args, "null_act_weight", 0.08)),
        include_qa_paraphrases=True,
        supervise_stop_token=True,
        name=f"MQuAKE_{args.mquake_arch}_r{args.mquake_rank}",
        arch=str(args.mquake_arch),
        rank=int(args.mquake_rank),
        epochs=int(args.epochs),
        lr=float(args.lr),
        kl_weight=float(args.kl_weight),
        kl_tail_tokens=int(getattr(args, "kl_tail_tokens", 8)),
        batch_size=int(args.eff_batch),
        seed=int(args.seed),
    )
    ccbg_compile_sec = time.time() - t0
    ccbg_handle = FullCartridgeAdapterHandle(cart)
    ccbg_rd = ccbg_handle.verify_restore_diff_detailed(model, tok, facts[0].eval_prompt)
    ccbg_rd_fields = {
        "restore_diff": round(float(ccbg_rd["restore_diff"]), 8),
        "param_restore_diff": round(float(ccbg_rd["param_restore_diff"]), 8),
        "logit_restore_diff": round(float(ccbg_rd["logit_restore_diff"]), 8),
    }
    print(
        f"[exp18-mq] compiled {ccbg_handle.label} in {ccbg_compile_sec:.1f}s "
        f"(param_rd={ccbg_rd['param_restore_diff']:.2e}, logit_rd={ccbg_rd['logit_restore_diff']:.2e})",
        flush=True,
    )

    # CAL-only Ingress & Egress gates (matched wrap_qa(q) format! Zero "Briefly answer:" confound!)
    cal_in_p = [f.cal_qa_prompts[0] for f in facts if f.cal_qa_prompts]
    cal_ood_p = list(ds["cal_ood_hop_prompts"])
    cal_prose_neg = list(ds["l_cal_texts"])
    ingress_gate = _fit_real_schema_preband_gate(
        model, tok, cal_in_p, cal_prose_neg, cal_in_p, mid_band, cal_tpr_target=0.95
    )
    egress_gate = fit_local_midband_egress(
        model,
        tok,
        cart,
        facts,
        cal_ood_p,
        [],
        [],
        tau_c=0.50,
        use_pure_cos=True,
        calibrate_tau=True,
    )

    # Build BM25 index + RAGCounterfactualGate strictly on CAL (matched wrap_qa format!)
    docs = [FactDocument(f.fact_id, f.entity, f.relation, f.value, f.paraphrases[0]) for f in facts]
    bm25 = BM25Index()
    bm25_compile_sec = bm25.build(docs)
    cal_pairs = [(f.cal_qa_prompts[0], f.fact_id) for f in facts if f.cal_qa_prompts]
    best_k, _ = select_rag_top_k_on_cal(bm25, cal_pairs, top_k_grid=(1, 3, 5))
    pos_cal_v = [f.value for f in facts if f.cal_qa_prompts]
    rag_gate = fit_rag_counterfactual_gate(model, tok, bm25, cal_in_p, pos_cal_v, cal_ood_p, top_k=best_k)

    decomposer = decomposer_override if decomposer_override is not None else CoreQueryDecomposer(model, tok)
    mq_arms: Dict[str, Any] = {}

    def _save_mq_checkpoint() -> None:
        if checkpoint_path is None:
            return
        payload = {
            "experiment": "exp18_mquake",
            "model": getattr(args, "model", "unknown"),
            "tag": getattr(args, "tag", "auto"),
            "seed": int(args.seed),
            "mquake_arch": str(args.mquake_arch),
            "mquake_rank": int(args.mquake_rank),
            "n_facts": len(facts),
            "n_eval_cases": len(eval_cases),
            "n_ood_cases": len(ood_cases),
            "audit": ds["audit"],
            "mid_band": mid_band,
            "arms": mq_arms,
        }
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _log_mq_arm(name: str, res: Dict[str, Any], elapsed_s: float) -> None:
        print(
            f"[exp18-mq] {name}: e2e={res['end_to_end_new_acc']:.4f} "
            f"2h={res['end_to_end_2hop_acc']:.4f} 3h={res['end_to_end_3hop_acc']:.4f} "
            f"ood_ab={res.get('ood_abstain_rate', 0.0):.4f} "
            f"dec_val={res['decomposer_valid_rate']:.4f} "
            f"param_rd={res['param_restore_diff']:.2e} "
            f"logit_rd={res['logit_restore_diff']:.2e} "
            f"elapsed={elapsed_s:.1f}s",
            flush=True,
        )

    # 1. bare_core
    t_arm = time.time()
    bare_res = _eval_direct_mquake_arm(model, tok, eval_cases, cartridge=None)
    bare_res.update({
        "compile_sec": 0.0,
        "fp16_kb": 0.0,
        "restore_diff": 0.0,
        "param_restore_diff": 0.0,
        "logit_restore_diff": 0.0,
    })
    mq_arms["bare_core"] = bare_res
    _save_mq_checkpoint()
    _log_mq_arm("bare_core", bare_res, time.time() - t_arm)

    # 2. ccbg_1pass
    t_arm = time.time()
    onepass_res = _eval_direct_mquake_arm(model, tok, eval_cases, cartridge=cart)
    onepass_res.update({
        "compile_sec": round(ccbg_compile_sec, 3),
        "fp16_kb": ccbg_handle.fp16_kb,
        **ccbg_rd_fields,
    })
    mq_arms["ccbg_1pass"] = onepass_res
    _save_mq_checkpoint()
    _log_mq_arm("ccbg_1pass", onepass_res, time.time() - t_arm)

    # 3. ccbg_decomposer_bus
    t_arm = time.time()
    ccbg_lookup = make_ccbg_bus_lookup_fn(model, tok, cart, ingress_gate, egress_gate, tau_c=float(egress_gate.tau_c))
    ccbg_ev_traces = [
        (run_multihop_bus_query(c.question, decomposer, ccbg_lookup, max_hops=int(args.max_hops)), c)
        for c in eval_cases
    ]
    ccbg_ood_traces = [
        (run_multihop_bus_query(c.question, decomposer, ccbg_lookup, max_hops=int(args.max_hops)), c)
        for c in ood_cases
    ]
    ccbg_bus_res = _score_mquake_traces(ccbg_ev_traces)
    ccbg_bus_res.update(_score_mquake_traces(ccbg_ood_traces, is_ood=True))
    ccbg_bus_res.update({
        "compile_sec": round(ccbg_compile_sec, 3),
        "fp16_kb": ccbg_handle.fp16_kb,
        **ccbg_rd_fields,
    })
    mq_arms["ccbg_decomposer_bus"] = ccbg_bus_res
    _save_mq_checkpoint()
    _log_mq_arm("ccbg_decomposer_bus", ccbg_bus_res, time.time() - t_arm)

    # 4. rag_bm25_decomposer
    t_arm = time.time()
    rag_lookup = make_rag_bus_lookup_fn(model, tok, bm25, rag_gate, top_k=best_k)
    rag_ev_traces = [
        (run_multihop_bus_query(c.question, decomposer, rag_lookup, max_hops=int(args.max_hops)), c)
        for c in eval_cases
    ]
    rag_ood_traces = [
        (run_multihop_bus_query(c.question, decomposer, rag_lookup, max_hops=int(args.max_hops)), c)
        for c in ood_cases
    ]
    rag_bus_res = _score_mquake_traces(rag_ev_traces)
    rag_bus_res.update(_score_mquake_traces(rag_ood_traces, is_ood=True))
    rag_bus_res.update({
        "compile_sec": round(bm25_compile_sec, 3),
        "fp16_kb": round(float(bm25.memory_bytes) / 1024.0, 1),
        "restore_diff": 0.0,
        "param_restore_diff": 0.0,
        "logit_restore_diff": 0.0,
    })
    mq_arms["rag_bm25_decomposer"] = rag_bus_res
    _save_mq_checkpoint()
    _log_mq_arm("rag_bm25_decomposer", rag_bus_res, time.time() - t_arm)

    return {
        "experiment": "exp18_mquake",
        "model": getattr(args, "model", "unknown"),
        "tag": getattr(args, "tag", "auto"),
        "seed": int(args.seed),
        "mquake_arch": str(args.mquake_arch),
        "mquake_rank": int(args.mquake_rank),
        "n_facts": len(facts),
        "n_eval_cases": len(eval_cases),
        "n_ood_cases": len(ood_cases),
        "audit": ds["audit"],
        "mid_band": mid_band,
        "arms": {
            "bare_core": bare_res,
            "ccbg_1pass": onepass_res,
            "ccbg_decomposer_bus": ccbg_bus_res,
            "rag_bm25_decomposer": rag_bus_res,
        },
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp 18: CounterFact + MQuAKE-CF + CoreQueryDecomposer")
    p.add_argument("--part", choices=("all", "counterfact", "mquake"), default="all")
    p.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--tag", default="auto")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--cf-sizes", default="100,500")
    p.add_argument("--cf-eval-n", type=int, default=48)
    p.add_argument("--cf-n-stored-rels", type=int, default=24)
    p.add_argument("--band-mode", choices=("realworld", "legacy"), default="realworld")
    p.add_argument(
        "--ingress-pooling",
        choices=("causal_multiscale", "mean_content", "causal_window", "causal_ema"),
        default="causal_multiscale",
    )
    p.add_argument("--mlp-projs", default="down_only,gate_up_down")
    p.add_argument("--rank-down", type=int, default=18)
    p.add_argument("--rank-gud", type=int, default=6)
    p.add_argument("--mquake-n", type=int, default=100)
    p.add_argument("--mquake-ood-n", type=int, default=40)
    p.add_argument("--mquake-arch", default="gate_up_down", choices=("down_only", "up_down", "gate_up_down"))
    p.add_argument("--mquake-rank", type=int, default=6)
    p.add_argument("--max-hops", type=int, default=3)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--eff-batch", type=int, default=24)
    p.add_argument("--max-steps", type=int, default=80)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=2.5e-3)
    p.add_argument("--kl-weight", type=float, default=4.0)
    p.add_argument("--null-act-weight", type=float, default=0.08)
    p.add_argument("--kl-tail-tokens", type=int, default=8)
    p.add_argument("--lora-rank", type=int, default=4)
    p.add_argument("--edit-target-steps", type=int, default=20)
    p.add_argument("--out-dir", default="reports")
    p.add_argument("--skip-baselines", action="store_true", help="Run only CCBG arms in CounterFact (skip LoRA/AlphaEdit/RAG baselines).")
    p.add_argument("--counterfact-path", default=DEFAULT_COUNTERFACT_PATH)
    p.add_argument("--mquake-path", default=DEFAULT_MQUAKE_PATH)
    return p.parse_args(argv)


def _auto_tag(model_name: str) -> str:
    return model_name.rstrip("/").split("/")[-1].lower().replace(".", "_").replace("-", "_")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.tag == "auto":
        args.tag = _auto_tag(args.model)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype, device=args.device)
    model.eval()

    if args.part in ("all", "counterfact"):
        cf_path = out_dir / f"exp18_counterfact_{args.tag}.json"
        cf_report = run_counterfact_exp18(model, tok, args, checkpoint_path=cf_path)
        cf_path.write_text(json.dumps(cf_report, indent=2), encoding="utf-8")
        print(f"Wrote {cf_path}")

    if args.part in ("all", "mquake"):
        mq_path = out_dir / f"exp18_mquake_{args.tag}.json"
        mq_report = run_mquake_exp18(model, tok, args, checkpoint_path=mq_path)
        mq_path.write_text(json.dumps(mq_report, indent=2), encoding="utf-8")
        print(f"Wrote {mq_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
