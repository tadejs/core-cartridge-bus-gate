#!/usr/bin/env python3
"""Controlled Stage 1 diagnostic (v5) for real-schema PreBandIngressGate on CounterFact.

Fixes v4 confounders and compares strictly causal 1-pass pre-band fixes:
  1. Exact exp18 baseline reproduction (n_generation=48, manual right-padding, _make_logreg).
  2. Strictly disjoint 5-paraphrase CAL template bank for all 34 Wikidata relations.
  3. 5 strictly causal token pooling modes (including exact Question/Answer wrapper stripping).
  4. Strictly pre-band layer configs (<= L3) vs mid-band references (L6, L9, L12, L15).
  5. 8 lightweight gate heads (binary, ABTT-L2, multiclass sum, OvR max/LSE, prototypes, MLP).
  6. Protocol A (standard CounterFact) + Protocol B (open-world 5/5 unseen unstored relations).
  7. Leave-one-template-out (LOTO) CV threshold calibration on top candidates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import wrap_qa
from ccbg.bus_controller import _select_mid_band
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer
from ccbg.realworld_benchmarks import (
    COUNTERFACT_REL_TEMPLATES,
    DEFAULT_COUNTERFACT_PATH,
    _norm_subj,
    load_counterfact_benchmark,
)
from ccbg.splice import _make_logreg


# 5 strictly disjoint CAL paraphrases per relation for all 34 CounterFact Wikidata relations.
# Index 0 matches existing COUNTERFACT_REL_TEMPLATES[rel]["cal_qa"].
# None of these may match train_qa, train_cloze, eval_qa_clean, or eval_cloze_clean.
CAL_MULTI_TEMPLATES: Dict[str, List[str]] = {
    "P30": [
        "On which continent can {subj} be found?",
        "{subj} lies within which continent?",
        "Identify the continent where {subj} sits.",
        "Tell me what continent includes {subj}.",
        "Within which landmass continent is {subj} placed?",
    ],
    "P27": [
        "Which country grants citizenship to {subj}?",
        "{subj} is legally a citizen of which country?",
        "Identify the nation conferring citizenship upon {subj}.",
        "Tell me whose citizenship {subj} possesses.",
        "To which sovereign state does {subj} hold legal nationality?",
    ],
    "P413": [
        "In what playing role does {subj} compete?",
        "{subj} lines up in which athletic position?",
        "Identify the on-field role assigned to {subj}.",
        "Tell me what sports position is filled by {subj}.",
        "During matches, {subj} occupies which role?",
    ],
    "P1412": [
        "What language is used by {subj}?",
        "{subj} speaks which language?",
        "Identify a spoken tongue used by {subj}.",
        "Tell me the language spoken by {subj}.",
        "Which tongue serves as a medium of speech for {subj}?",
    ],
    "P103": [
        "Which native language did {subj} grow up speaking?",
        "{subj}'s mother tongue is which language?",
        "Identify the childhood native tongue of {subj}.",
        "Tell me which language was spoken natively by {subj}.",
        "From childhood, {subj} spoke what native tongue?",
    ],
    "P176": [
        "Which company manufactures {subj}?",
        "{subj} is built by which firm?",
        "Identify the manufacturer responsible for {subj}.",
        "Tell me which automaker or firm builds {subj}.",
        "By which industrial company is {subj} manufactured?",
    ],
    "P495": [
        "From what country does {subj} originate?",
        "{subj} traces its origins to which country?",
        "Identify the originating nation of {subj}.",
        "Tell me which country originally produced {subj}.",
        "Out of which nation did {subj} first emerge?",
    ],
    "P37": [
        "Which language holds official status in {subj}?",
        "{subj} designates which language as official?",
        "Identify a language legally recognized as official in {subj}.",
        "Tell me the state-recognized official language of {subj}.",
        "By law, which tongue is official in {subj}?",
    ],
    "P17": [
        "Which nation contains {subj}?",
        "{subj} falls inside the borders of which country?",
        "Identify the country containing {subj}.",
        "Tell me which sovereign nation encompasses {subj}.",
        "Inside what country's territory is {subj} found?",
    ],
    "P136": [
        "Which style of music is performed by {subj}?",
        "{subj} creates music in which style?",
        "Identify the musical style practiced by {subj}.",
        "Tell me what category of music describes {subj}.",
        "Musically, which stylistic genre characterizes {subj}?",
    ],
    "P937": [
        "In which city did {subj} work?",
        "{subj} carried out their career in which city?",
        "Identify the city where {subj} pursued work.",
        "Tell me in what town or city {subj} worked.",
        "Where did {subj} spend their working years?",
    ],
    "P106": [
        "What career does {subj} pursue?",
        "{subj} works in which vocation?",
        "Identify the job or career held by {subj}.",
        "Tell me what line of work {subj} follows.",
        "Which career path defines {subj}?",
    ],
    "P20": [
        "In what location did {subj} die?",
        "{subj}'s death occurred in which place?",
        "Identify the city or town where {subj} passed away.",
        "Tell me where {subj}'s life ended.",
        "At which location did the death of {subj} take place?",
    ],
    "P449": [
        "On what broadcaster did {subj} debut?",
        "{subj} was initially aired by which television network?",
        "Identify the broadcast channel that premiered {subj}.",
        "Tell me which TV network first broadcast {subj}.",
        "Through which broadcaster did {subj} first appear?",
    ],
    "P19": [
        "In what place was {subj} born?",
        "{subj}'s birth took place in which city?",
        "Identify the town or city where {subj} was born.",
        "Tell me the location of {subj}'s birth.",
        "Where did {subj} enter the world?",
    ],
    "P740": [
        "In which city was {subj} established?",
        "{subj} had its founding in which place?",
        "Identify the town or city where {subj} originated.",
        "Tell me where {subj} was first established.",
        "At what location was {subj} originally formed?",
    ],
    "P159": [
        "In what city is {subj} headquartered?",
        "{subj} maintains its central office in which city?",
        "Identify the city housing {subj}'s main headquarters.",
        "Tell me where {subj}'s corporate headquarters stands.",
        "Which municipality serves as headquarters for {subj}?",
    ],
    "P364": [
        "In which language was {subj} originally released?",
        "{subj} debuted in which original tongue?",
        "Identify the original spoken or written language of {subj}.",
        "Tell me what language {subj} was first issued in.",
        "Which tongue served for the original release of {subj}?",
    ],
    "P131": [
        "What administrative area contains {subj}?",
        "{subj} falls under which administrative subdivision?",
        "Identify the province, county, or district enclosing {subj}.",
        "Tell me which territorial unit governs {subj}.",
        "Inside what administrative jurisdiction is {subj} placed?",
    ],
    "P190": [
        "Which city is paired as a sister city with {subj}?",
        "{subj} shares a twinning partnership with which city?",
        "Identify a municipality twinned with {subj}.",
        "Tell me which city has a sister-city link to {subj}.",
        "Which partner city is officially twinned with {subj}?",
    ],
    "P276": [
        "At what location is {subj} situated?",
        "{subj} stands at which physical site?",
        "Identify the site or venue hosting {subj}.",
        "Tell me where physically {subj} is positioned.",
        "In which place can one find {subj} located?",
    ],
    "P178": [
        "Which organization developed {subj}?",
        "{subj} was engineered by which organization?",
        "Identify the software firm or maker behind {subj}.",
        "Tell me which organization built {subj}.",
        "By which team or company was {subj} created?",
    ],
    "P101": [
        "In what discipline does {subj} work?",
        "{subj}'s expertise lies in which academic field?",
        "Identify the subject discipline studied or practiced by {subj}.",
        "Tell me what field of study occupies {subj}.",
        "Which scholarly or technical discipline engages {subj}?",
    ],
    "P1303": [
        "What musical instrument is played by {subj}?",
        "{subj} makes music using which instrument?",
        "Identify the instrument mastered by {subj}.",
        "Tell me which instrument {subj} is known for playing.",
        "Which musical instrument does {subj} play regularly?",
    ],
    "P39": [
        "Which formal position did {subj} occupy?",
        "{subj} served in which official office?",
        "Identify the formal title or post held by {subj}.",
        "Tell me what official post {subj} occupied.",
        "What rank or office was occupied by {subj}?",
    ],
    "P127": [
        "Which entity is the owner of {subj}?",
        "{subj} belongs legally to which owner?",
        "Identify the party holding ownership over {subj}.",
        "Tell me who legally owns {subj}.",
        "Under whose ownership does {subj} fall?",
    ],
    "P140": [
        "Which faith does {subj} follow?",
        "{subj} subscribes to which religious tradition?",
        "Identify the religious faith observed by {subj}.",
        "Tell me what faith community {subj} belongs to.",
        "Which spiritual belief system is followed by {subj}?",
    ],
    "P108": [
        "Which organization does {subj} work for?",
        "{subj} holds employment with which institution?",
        "Identify the company or body employing {subj}.",
        "Tell me which employer pays {subj}.",
        "At which organization is {subj} employed?",
    ],
    "P641": [
        "What sport is {subj} known for?",
        "{subj} takes part in which athletic sport?",
        "Identify the sporting discipline of {subj}.",
        "Tell me which athletic contest {subj} plays.",
        "Which sport defines {subj}'s career?",
    ],
    "P138": [
        "After whom or what was {subj} named?",
        "{subj} derives its name from whom or what?",
        "Identify the person or thing inspiring {subj}'s name.",
        "Tell me for whom {subj} received its name.",
        "Which figure or entity gave {subj} its name?",
    ],
    "P407": [
        "Which language is used in {subj}?",
        "{subj} is authored in which written language?",
        "Identify the language in which {subj} appears.",
        "Tell me what language this work {subj} uses.",
        "Through what language is {subj} published?",
    ],
    "P463": [
        "What body is {subj} affiliated with?",
        "{subj} belongs as a member to which group?",
        "Identify the society or institution including {subj}.",
        "Tell me which association counts {subj} as a member.",
        "Of which institutional body is {subj} a member?",
    ],
    "P36": [
        "Which city serves as capital of {subj}?",
        "{subj}'s capital city is which metropolis?",
        "Identify the governing capital city of {subj}.",
        "Tell me which city functions as {subj}'s capital.",
        "What city holds the capital status for {subj}?",
    ],
    "P264": [
        "Under what music label does {subj} release work?",
        "{subj} signs and records with which label?",
        "Identify the label publishing recordings by {subj}.",
        "Tell me which recording company releases {subj}'s music.",
        "Through which music label is {subj} signed?",
    ],
}


def _safe_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return float("nan")
    y = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    s = np.concatenate([neg_scores, pos_scores])
    if not np.all(np.isfinite(s)):
        return float("nan")
    if len(np.unique(s)) < 2:
        return 0.5
    return float(roc_auc_score(y, s))


def _bleed_at_tpr(neg_scores: np.ndarray, pos_scores: np.ndarray, tpr: float) -> float:
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return float("nan")
    tau = float(np.quantile(pos_scores, max(0.0, min(1.0, 1.0 - tpr))))
    return float(np.mean(neg_scores >= tau))


def _l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


def _find_content_span(tok: Any, prompt: str, seq_ids: Sequence[int]) -> Tuple[int, int]:
    """Return [start, end) token span excluding 'Question:' prefix and '\\nAnswer:' suffix."""
    n = len(seq_ids)
    if n <= 1:
        return 0, n
    if not (prompt.startswith("Question:") and prompt.endswith("\nAnswer:")):
        return 0, n

    # Exact tokenizer-agnostic prefix/suffix span via encoding the Question wrapper pieces.
    prefix_str = "Question: "
    suffix_str = "\nAnswer:"
    p_full = tok.encode(prefix_str, add_special_tokens=True)
    p_no_bos = tok.encode(prefix_str, add_special_tokens=False)
    start = 0
    if len(p_full) < n and list(seq_ids[: len(p_full)]) == list(p_full):
        start = len(p_full)
    elif len(p_no_bos) < n and list(seq_ids[: len(p_no_bos)]) == list(p_no_bos):
        start = len(p_no_bos)
    else:
        # Handle BOS + prefix with whitespace merged into next token
        p_bare = tok.encode("Question:", add_special_tokens=True)
        if len(p_bare) < n and list(seq_ids[: len(p_bare)]) == list(p_bare):
            start = len(p_bare)
        else:
            start = min(len(p_full), max(0, n - 1))

    # Strip trailing '\nAnswer:' tokens by finding the longest matching suffix
    end = n
    body = prompt[: -len(suffix_str)]
    body_ids = tok.encode(body, add_special_tokens=True)
    if 0 < len(body_ids) <= n and list(seq_ids[: len(body_ids)]) == list(body_ids):
        end = len(body_ids)
    else:
        s_ids = tok.encode(suffix_str, add_special_tokens=False)
        if s_ids and len(s_ids) < n and list(seq_ids[n - len(s_ids) :]) == list(s_ids):
            end = n - len(s_ids)
        else:
            # Try decoding from the right to find exact '\nAnswer:' boundary
            for k in range(1, min(6, n - start)):
                tail_txt = tok.decode(seq_ids[n - k :], skip_special_tokens=False)
                if tail_txt.lstrip().startswith("Answer:") or tail_txt == suffix_str:
                    end = n - k
                    break

    if end <= start:
        return 0, n
    return start, end


@torch.no_grad()
def extract_causal_multilayer_features(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 16,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Single-pass extraction using EXACT manual right-padding matching bus_controller._extract_hidden_states."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    l_sorted = sorted(set(int(li) for li in layer_indices))
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    spans = [_find_content_span(tok, p, s) for p, s in zip(prompts, seqs)]

    pool_names = ("last_token", "mean_all", "mean_content", "mean_max_content", "last_plus_mean_content")
    out_bufs: Dict[str, Dict[int, List[np.ndarray]]] = {
        pn: {li: [] for li in l_sorted} for pn in pool_names
    }

    t0 = time.time()
    n_tot = len(seqs)
    bs = max(1, int(batch_size))
    for st in range(0, n_tot, bs):
        batch = seqs[st : st + bs]
        b_spans = spans[st : st + bs]
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(batch), mlen), dtype=torch.long)
        lens: List[int] = []
        for bi, s in enumerate(batch):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
            lens.append(len(s))

        buf: Dict[int, torch.Tensor] = {}
        handles = []
        for li in l_sorted:
            def _hk(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf[idx] = t.detach().float()
            handles.append(layers[li].register_forward_hook(_hk))
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
        except TypeError:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
        finally:
            for h in handles:
                h.remove()

        for li in l_sorted:
            t = buf[li].cpu().numpy().astype(np.float32)  # (B, T, d)
            b_last, b_ma, b_mc, b_mmc, b_lmc = [], [], [], [], []
            for bi, slen in enumerate(lens):
                seq_h = t[bi, :slen, :]
                c0, c1 = b_spans[bi]
                c_h = seq_h[c0:c1] if c1 > c0 else seq_h
                last_v = seq_h[slen - 1]
                ma_v = seq_h.mean(axis=0)
                mc_v = c_h.mean(axis=0)
                mx_v = c_h.max(axis=0)
                b_last.append(last_v)
                b_ma.append(ma_v)
                b_mc.append(mc_v)
                b_mmc.append(np.concatenate([mc_v, mx_v], axis=0))
                b_lmc.append(np.concatenate([last_v, mc_v], axis=0))
            out_bufs["last_token"][li].append(np.stack(b_last, axis=0))
            out_bufs["mean_all"][li].append(np.stack(b_ma, axis=0))
            out_bufs["mean_content"][li].append(np.stack(b_mc, axis=0))
            out_bufs["mean_max_content"][li].append(np.stack(b_mmc, axis=0))
            out_bufs["last_plus_mean_content"][li].append(np.stack(b_lmc, axis=0))

        if ((st // bs) % 15 == 0) or (st + bs >= n_tot):
            print(f"  [extract] {min(st + bs, n_tot)}/{n_tot} ({time.time() - t0:.1f}s)", flush=True)

    return {
        pn: {li: np.concatenate(out_bufs[pn][li], axis=0) for li in l_sorted}
        for pn in pool_names
    }


def _fit_abtt(X_tr: np.ndarray, r: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """Fit mean + top-r principal directions (All-But-The-Top) strictly on CAL."""
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - mu
    r_eff = min(int(r), max(0, min(Xc.shape[0], Xc.shape[1]) - 1))
    if r_eff <= 0:
        return mu.astype(np.float32), np.zeros((X_tr.shape[1], 0), dtype=np.float32)
    _, _, vt = np.linalg.svd(Xc.astype(np.float64), full_matrices=False)
    u = vt[:r_eff].T.astype(np.float32)  # (d, r)
    return mu.astype(np.float32), u


def _apply_abtt_l2(X: np.ndarray, mu: np.ndarray, u: np.ndarray) -> np.ndarray:
    Xc = X - mu
    if u.shape[1] > 0:
        Xc = Xc - (Xc @ u) @ u.T
    return _l2_norm(Xc).astype(np.float32)


def _orthogonal_basis(X: np.ndarray) -> Optional[np.ndarray]:
    """Exact orthonormal row-space basis when d > n for fast L2-invariant linear solvers."""
    n, d = X.shape
    if d <= n + 64:
        return None
    _, s, vt = np.linalg.svd(X.astype(np.float64), full_matrices=False)
    keep = s > 1e-8 * (s[0] if len(s) else 1.0)
    return vt[keep].T.astype(np.float32)  # (d, k)


def _fit_score_heads(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    rel_tr: Sequence[str],
    stored_rels_set: set[str],
    eval_sets: Dict[str, np.ndarray],
    *,
    heads: Sequence[str],
    seed: int = 42,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Fit requested heads on (X_tr, y_tr, rel_tr) and return raw score arrays for each eval set."""
    scores_out: Dict[str, Dict[str, np.ndarray]] = {}

    if "logreg_scaled" in heads:
        scaler = StandardScaler().fit(X_tr)
        clf = _make_logreg(alpha=1.0 / 0.25, max_iter=500, class_weight="balanced")
        clf.fit(scaler.transform(X_tr), y_tr)
        scores_out["logreg_scaled"] = {
            k: clf.decision_function(scaler.transform(v)).astype(np.float32)
            for k, v in eval_sets.items()
        }

    need_abtt = any(h != "logreg_scaled" for h in heads)
    if not need_abtt:
        return scores_out

    mu, u = _fit_abtt(X_tr, r=3)
    Z_tr = _apply_abtt_l2(X_tr, mu, u)
    Z_ev = {k: _apply_abtt_l2(v, mu, u) for k, v in eval_sets.items()}

    # Exact row-space projection for orthogonally invariant L2-regularized linear heads
    V = _orthogonal_basis(Z_tr)
    Zt = (Z_tr @ V) if V is not None else Z_tr
    Ze = {k: (v @ V) if V is not None else v for k, v in Z_ev.items()}

    if "logreg_abtt_l2" in heads:
        clf = LogisticRegression(C=4.0, max_iter=500, class_weight="balanced", random_state=seed)
        clf.fit(Zt, y_tr)
        scores_out["logreg_abtt_l2"] = {
            k: clf.decision_function(v).astype(np.float32) for k, v in Ze.items()
        }

    if "multiclass_sum" in heads:
        rel_arr = np.asarray(rel_tr)
        classes_sorted = sorted(set(rel_tr))
        clf = LogisticRegression(C=4.0, max_iter=1000, random_state=seed)
        clf.fit(Zt, rel_arr)
        cls_list = list(clf.classes_)
        pos_mask = np.array([c in stored_rels_set for c in cls_list], dtype=bool)
        s_map: Dict[str, np.ndarray] = {}
        for k, v in Ze.items():
            probs = clf.predict_proba(v)
            p_pos = np.clip(probs[:, pos_mask].sum(axis=1), 1e-6, 1.0 - 1e-6)
            s_map[k] = np.log(p_pos / (1.0 - p_pos)).astype(np.float32)
        scores_out["multiclass_sum"] = s_map

    if ("ovr_max_linear" in heads) or ("ovr_lse_linear" in heads):
        s_rels = sorted(r for r in set(rel_tr) if r in stored_rels_set)
        rel_arr = np.asarray(rel_tr)
        ev_mats: Dict[str, List[np.ndarray]] = {k: [] for k in Ze}
        for r in s_rels:
            yr = (rel_arr == r).astype(int)
            if yr.sum() == 0 or yr.sum() == len(yr):
                continue
            clf = LogisticRegression(C=4.0, max_iter=400, class_weight="balanced", random_state=seed)
            clf.fit(Zt, yr)
            for k, v in Ze.items():
                ev_mats[k].append(clf.decision_function(v).astype(np.float32))
        if "ovr_max_linear" in heads:
            scores_out["ovr_max_linear"] = {
                k: (np.stack(ms, axis=1).max(axis=1) if ms else np.zeros(len(Ze[k]), dtype=np.float32))
                for k, ms in ev_mats.items()
            }
        if "ovr_lse_linear" in heads:
            scores_out["ovr_lse_linear"] = {
                k: (logsumexp(np.stack(ms, axis=1), axis=1).astype(np.float32) if ms else np.zeros(len(Ze[k]), dtype=np.float32))
                for k, ms in ev_mats.items()
            }

    if ("abtt_proto_pos" in heads) or ("abtt_proto_margin" in heads):
        pos_cents = []
        neg_cents = []
        for r in sorted(set(rel_tr)):
            idx_p = [i for i, rr in enumerate(rel_tr) if rr == r and y_tr[i] == 1]
            idx_n = [i for i, rr in enumerate(rel_tr) if rr == r and y_tr[i] == 0 and r != "__prose__"]
            if idx_p:
                pos_cents.append(_l2_norm(Z_tr[idx_p].mean(axis=0, keepdims=True))[0])
            if idx_n:
                neg_cents.append(_l2_norm(Z_tr[idx_n].mean(axis=0, keepdims=True))[0])
        P = np.stack(pos_cents, axis=0)
        if "abtt_proto_pos" in heads:
            scores_out["abtt_proto_pos"] = {
                k: (v @ P.T).max(axis=1).astype(np.float32) for k, v in Z_ev.items()
            }
        if "abtt_proto_margin" in heads:
            N = np.stack(neg_cents, axis=0) if neg_cents else None
            scores_out["abtt_proto_margin"] = {
                k: ((v @ P.T).max(axis=1) - ((v @ N.T).max(axis=1) if N is not None else 0.0)).astype(np.float32)
                for k, v in Z_ev.items()
            }

    if "mlp_abtt" in heads:
        # Use raw Z_tr (not rotated) for ReLU MLP; early_stopping keeps runtime fast.
        clf = MLPClassifier(
            hidden_layer_sizes=(128,),
            activation="relu",
            alpha=1.0,
            max_iter=200,
            early_stopping=True,
            n_iter_no_change=12,
            random_state=seed,
        )
        clf.fit(Z_tr, y_tr)
        s_map = {}
        for k, v in Z_ev.items():
            p = np.clip(clf.predict_proba(v)[:, 1], 1e-6, 1.0 - 1e-6)
            s_map[k] = np.log(p / (1.0 - p)).astype(np.float32)
        scores_out["mlp_abtt"] = s_map

    return scores_out


def _build_strict_cal_multi_prompts(
    ds: Dict[str, Any],
    cf_path: str,
    ents_per_rel_tmpl: int,
    seed: int,
) -> Dict[str, Any]:
    """Build strictly disjoint 5-paraphrase CAL prompts using ONLY ds['_sets']['cal_gate_subjects']."""
    stored_rels = list(ds["stored_rels"])
    unstored_rels = list(ds["unstored_rels"])
    all_rels = stored_rels + unstored_rels
    missing = [r for r in all_rels if r not in CAL_MULTI_TEMPLATES or len(CAL_MULTI_TEMPLATES[r]) != 5]
    assert not missing, f"Missing 5 CAL templates for relations: {missing}"

    # Verify template strings are strictly disjoint from train/eval templates in COUNTERFACT_REL_TEMPLATES
    forbidden_tmpls = set()
    for r in all_rels:
        t = COUNTERFACT_REL_TEMPLATES[r]
        for k in ("train_qa", "train_cloze", "eval_qa_clean", "eval_cloze_clean"):
            forbidden_tmpls.add(t[k].strip().lower())
    for r in all_rels:
        for tmpl in CAL_MULTI_TEMPLATES[r]:
            assert tmpl.strip().lower() not in forbidden_tmpls, f"Template leakage for {r}: {tmpl!r}"

    # Recover original-cased CAL-only entities from counterfact.json
    cal_subj_norm = set(ds["_sets"]["cal_gate_subjects"])
    other_subjs = (
        set(ds["_sets"]["in_db_subjects"])
        | set(ds["_sets"]["ood_subjects"])
        | set(ds["_sets"]["neighborhood_subjects"])
        | set(ds["_sets"]["generation_subjects"])
        | set(ds["_sets"]["null_anchor_subjects"])
        | set(ds["_sets"]["l_cal_subjects"])
        | set(ds["_sets"]["l_eval_subjects"])
    )
    assert cal_subj_norm.isdisjoint(other_subjs), "cal_gate_subjects overlaps other splits!"

    raw_cases = json.loads(Path(cf_path).read_text(encoding="utf-8"))
    norm_to_orig: Dict[str, str] = {}
    for c in raw_cases:
        subj = c["requested_rewrite"]["subject"].strip()
        sn = _norm_subj(subj)
        if sn in cal_subj_norm and sn not in norm_to_orig:
            norm_to_orig[sn] = subj
    cal_entities = [norm_to_orig[sn] for sn in sorted(norm_to_orig)]
    assert len(cal_entities) >= 8, f"Too few CAL entities recovered: {len(cal_entities)}"

    # Programmatic prompt leakage guard against ALL train, eval, and null_anchor strings
    forbidden_prompts = (
        set(ds["_sets"]["train_prompts"])
        | set(ds["_sets"]["eval_prompts"])
        | set(ds["_sets"]["null_anchor_prompts"])
    )
    rng = np.random.default_rng(seed)

    pos_p, pos_r, pos_t = [], [], []
    neg_p, neg_r, neg_t = [], [], []
    k_pick = min(int(ents_per_rel_tmpl), len(cal_entities))

    for r in stored_rels:
        for t_idx, tmpl in enumerate(CAL_MULTI_TEMPLATES[r]):
            chosen = rng.choice(cal_entities, size=k_pick, replace=False)
            for ent in chosen:
                p = wrap_qa(tmpl.format(subj=ent))
                assert p not in forbidden_prompts, f"CAL prompt leaked into train/eval/null: {p!r}"
                pos_p.append(p)
                pos_r.append(r)
                pos_t.append(t_idx)

    for r in unstored_rels:
        for t_idx, tmpl in enumerate(CAL_MULTI_TEMPLATES[r]):
            chosen = rng.choice(cal_entities, size=k_pick, replace=False)
            for ent in chosen:
                p = wrap_qa(tmpl.format(subj=ent))
                assert p not in forbidden_prompts, f"CAL neg prompt leaked into train/eval/null: {p!r}"
                neg_p.append(p)
                neg_r.append(r)
                neg_t.append(t_idx)

    prose_p = list(ds["l_cal_texts"])
    for p in prose_p:
        assert p not in forbidden_prompts, f"Prose prompt leaked: {p!r}"

    return {
        "n_cal_entities": len(cal_entities),
        "pos_prompts": pos_p,
        "pos_rels": pos_r,
        "pos_tmpl_ids": pos_t,
        "neg_prompts": neg_p,
        "neg_rels": neg_r,
        "neg_tmpl_ids": neg_t,
        "prose_prompts": prose_p,
    }


def _loto_tau_eval(
    X_pos: np.ndarray,
    pos_rels: Sequence[str],
    pos_tids: Sequence[int],
    X_neg: np.ndarray,
    neg_rels: Sequence[str],
    neg_tids: Sequence[int],
    X_prose: np.ndarray,
    stored_rels_set: set[str],
    eval_sets: Dict[str, np.ndarray],
    head: str,
    *,
    seed: int = 42,
    unseen_neg_rels: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Leave-one-template-out CV across the 5 CAL templates to calibrate tau_g_logit cleanly."""
    pos_t_arr = np.asarray(pos_tids)
    neg_t_arr = np.asarray(neg_tids)
    neg_r_arr = np.asarray(neg_rels)
    keep_neg = np.array(
        [(r not in unseen_neg_rels) for r in neg_rels], dtype=bool
    ) if unseen_neg_rels else np.ones(len(neg_rels), dtype=bool)

    oof_pos_scores = []
    for held_t in range(5):
        tr_p_mask = pos_t_arr != held_t
        va_p_mask = pos_t_arr == held_t
        tr_n_mask = keep_neg & (neg_t_arr != held_t)
        X_tr_l = np.concatenate([X_pos[tr_p_mask], X_neg[tr_n_mask], X_prose], axis=0)
        y_tr_l = np.concatenate([
            np.ones(int(tr_p_mask.sum())),
            np.zeros(int(tr_n_mask.sum()) + len(X_prose)),
        ])
        r_tr_l = (
            [pos_rels[i] for i in np.where(tr_p_mask)[0]]
            + [neg_rels[i] for i in np.where(tr_n_mask)[0]]
            + ["__prose__"] * len(X_prose)
        )
        res = _fit_score_heads(
            X_tr_l, y_tr_l, r_tr_l, stored_rels_set,
            {"va_pos": X_pos[va_p_mask]}, heads=(head,), seed=seed,
        )
        oof_pos_scores.append(res[head]["va_pos"])
    oof_pos = np.concatenate(oof_pos_scores, axis=0)

    # Fit final head on full CAL (respecting unseen_neg_rels mask if set)
    X_tr_f = np.concatenate([X_pos, X_neg[keep_neg], X_prose], axis=0)
    y_tr_f = np.concatenate([np.ones(len(X_pos)), np.zeros(int(keep_neg.sum()) + len(X_prose))])
    r_tr_f = list(pos_rels) + [neg_rels[i] for i in np.where(keep_neg)[0]] + ["__prose__"] * len(X_prose)
    ev_final = _fit_score_heads(X_tr_f, y_tr_f, r_tr_f, stored_rels_set, eval_sets, heads=(head,), seed=seed)[head]

    out: Dict[str, Any] = {}
    for target_tpr in (0.90, 0.95):
        tau = float(np.quantile(oof_pos, 1.0 - target_tpr))
        key = f"tpr_{int(target_tpr * 100)}"
        out[key] = {
            "tau": round(tau, 4),
            "pass_clean": round(float(np.mean(ev_final["ev_pos_clean"] >= tau)), 4),
            "pass_raw": round(float(np.mean(ev_final["ev_pos_raw"] >= tau)), 4),
            "bleed_clean": round(float(np.mean(ev_final["ev_neg_clean"] >= tau)), 4),
            "bleed_adv": round(float(np.mean(ev_final["ev_neg_adv"] >= tau)), 4),
        }
        if "ev_neg_unseen" in ev_final:
            out[key]["bleed_unseen"] = round(float(np.mean(ev_final["ev_neg_unseen"] >= tau)), 4)
    return out


def _concat_layers(feat_map: Dict[int, np.ndarray], layers: Sequence[int]) -> np.ndarray:
    return np.concatenate([feat_map[int(li)] for li in layers], axis=-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--counterfact-path", default=DEFAULT_COUNTERFACT_PATH)
    ap.add_argument("--n-facts", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=48)
    ap.add_argument("--ents-per-rel-tmpl", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="results/diag_g_rel_v5_causal_fix.json")
    args = ap.parse_args()

    t_start = time.time()
    print(f"[v5] Loading model={args.model} dtype={args.dtype} device={args.device}", flush=True)
    model, tok = load_model_and_tokenizer(args.model, device=args.device, dtype=args.dtype)
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    mid_band = _select_mid_band(n_layers)
    layer_pre = max(0, int(min(mid_band)) - 1)
    ref_layers = [l for l in (6, 9, 12, 15) if layer_pre < l < n_layers]
    pre_layers = list(range(0, layer_pre + 1))
    tap_layers = sorted(set(pre_layers + ref_layers))
    print(f"[v5] n_layers={n_layers} mid_band={mid_band} layer_pre={layer_pre} tap_layers={tap_layers}", flush=True)

    # Exact exp18 CounterFact loader args (including n_generation=max(16, min(48, eval_n))!)
    ds = load_counterfact_benchmark(
        path=args.counterfact_path,
        n_facts=args.n_facts,
        n_stored_rels=24,
        n_ood=args.eval_n,
        n_unstored_rel=args.eval_n,
        n_neighborhood=args.eval_n,
        n_generation=max(16, min(48, args.eval_n)),
        seed=args.seed,
    )
    assert ds["audit"]["all_clean"], f"Disjointness audit failed: {ds['audit']}"

    stored_rels = list(ds["stored_rels"])
    unstored_rels = list(ds["unstored_rels"])
    stored_rels_set = set(stored_rels)
    eval_n = min(int(args.eval_n), len(ds["in_db_clean_items"]))

    # Exact exp18 CAL prompts
    exp18_cal_pos = list(ds["cal_stored_prompts"])
    exp18_cal_neg = list(ds["cal_unstored_prompts"])
    exp18_cal_in_db = list(ds["cal_in_db_prompts"])

    # Strict 5-paraphrase CAL bank
    cal_multi = _build_strict_cal_multi_prompts(ds, args.counterfact_path, args.ents_per_rel_tmpl, args.seed)
    print(
        f"[v5] n_cal_ent={cal_multi['n_cal_entities']} "
        f"multi_cal=({len(cal_multi['pos_prompts'])}+, {len(cal_multi['neg_prompts'])}-, "
        f"{len(cal_multi['prose_prompts'])} prose) "
        f"exp18_cal=({len(exp18_cal_pos)}+, {len(exp18_cal_neg)}-)",
        flush=True,
    )

    ev_pos_clean = [it.prompt for it in ds["in_db_clean_items"][:eval_n]]
    ev_pos_raw = [it.prompt for it in ds["in_db_raw_items"][:eval_n]]
    ev_neg_clean = [it.prompt for it in ds["unstored_items"][:eval_n]]
    ev_neg_adv = [it.prompt for it in ds["adv_lex_items"][:eval_n]]
    ev_neg_clean_rels = [str(it.metadata.get("relation_id", "?")) for it in ds["unstored_items"][:eval_n]]
    ev_neg_adv_rels = [str(it.metadata.get("relation_id", "?")) for it in ds["adv_lex_items"][:eval_n]]

    # Sanity-print content span stripping on 2 examples
    for lbl, sample_p in [("POS_CLEAN", ev_pos_clean[0]), ("ADV_LEX", ev_neg_adv[0]), ("CAL_M1", cal_multi["pos_prompts"][1])]:
        s_ids = tok.encode(sample_p, add_special_tokens=True)
        c0, c1 = _find_content_span(tok, sample_p, s_ids)
        print(f"  [span] {lbl}: [{c0}:{c1}]/{len(s_ids)} -> {tok.decode(s_ids[c0:c1])!r}", flush=True)

    # Deduplicate all prompts for a single extraction pass
    all_prompts = (
        exp18_cal_pos + exp18_cal_neg + exp18_cal_in_db
        + cal_multi["pos_prompts"] + cal_multi["neg_prompts"] + cal_multi["prose_prompts"]
        + ev_pos_clean + ev_pos_raw + ev_neg_clean + ev_neg_adv
    )
    uniq_prompts = list(dict.fromkeys(all_prompts))
    p2i = {p: i for i, p in enumerate(uniq_prompts)}
    print(f"[v5] Extracting {len(uniq_prompts)} unique prompts across {len(tap_layers)} layers...", flush=True)
    feats_all = extract_causal_multilayer_features(model, tok, uniq_prompts, tap_layers, batch_size=args.batch_size)

    def _sl(pool: str, prompts: Sequence[str], layers: Sequence[int]) -> np.ndarray:
        idxs = [p2i[p] for p in prompts]
        return np.concatenate([feats_all[pool][int(li)][idxs] for li in layers], axis=-1)

    # === STEP 1: Exact exp18 baseline reproduction ===
    X_e_pos = _sl("last_token", exp18_cal_pos, [layer_pre])
    X_e_neg = _sl("last_token", exp18_cal_neg, [layer_pre])
    X_e_indb = _sl("last_token", exp18_cal_in_db, [layer_pre]) if exp18_cal_in_db else X_e_pos
    X_e_all = np.concatenate([X_e_pos, X_e_neg], axis=0)
    y_e_all = np.concatenate([np.ones(len(X_e_pos)), np.zeros(len(X_e_neg))])
    sc_e = StandardScaler().fit(X_e_all)
    clf_e = _make_logreg(alpha=1.0 / 0.25, max_iter=500, class_weight="balanced")
    clf_e.fit(sc_e.transform(X_e_all), y_e_all)
    tr_lg_e = clf_e.decision_function(sc_e.transform(X_e_all))
    pos_cal_lg = clf_e.decision_function(sc_e.transform(X_e_indb))
    neg_cal_lg = tr_lg_e[len(X_e_pos) :]
    pos_q = float(np.quantile(pos_cal_lg, 0.05))
    neg_p95 = float(np.quantile(neg_cal_lg, 0.95))
    tau_e = (neg_p95 + 0.25 * (pos_q - neg_p95)) if pos_q >= neg_p95 else pos_q
    ev_pc_e = clf_e.decision_function(sc_e.transform(_sl("last_token", ev_pos_clean, [layer_pre])))
    ev_pr_e = clf_e.decision_function(sc_e.transform(_sl("last_token", ev_pos_raw, [layer_pre])))
    ev_nc_e = clf_e.decision_function(sc_e.transform(_sl("last_token", ev_neg_clean, [layer_pre])))
    ev_na_e = clf_e.decision_function(sc_e.transform(_sl("last_token", ev_neg_adv, [layer_pre])))
    baseline_repro = {
        "layer_pre": layer_pre,
        "train_auroc": round(_safe_auroc(tr_lg_e[len(X_e_pos) :], tr_lg_e[: len(X_e_pos)]), 4),
        "auroc_clean": round(_safe_auroc(ev_nc_e, ev_pc_e), 4),
        "auroc_raw": round(_safe_auroc(ev_nc_e, ev_pr_e), 4),
        "auroc_with_adv": round(_safe_auroc(np.concatenate([ev_nc_e, ev_na_e]), ev_pc_e), 4),
        "auroc_adv_only": round(_safe_auroc(ev_na_e, ev_pc_e), 4),
        "tau_g_logit": round(tau_e, 4),
        "pass_clean": round(float(np.mean(ev_pc_e >= tau_e)), 4),
        "bleed_clean": round(float(np.mean(ev_nc_e >= tau_e)), 4),
        "bleed_adv": round(float(np.mean(ev_na_e >= tau_e)), 4),
    }
    print(f"\n[v5] EXACT EXP18 BASELINE REPRO: {json.dumps(baseline_repro)}", flush=True)

    # === STEP 2: Full sweep (Protocol A + Protocol B open-world 5/5 unseen unstored rels) ===
    pools = ("last_token", "mean_all", "mean_content", "mean_max_content", "last_plus_mean_content")
    heads = (
        "logreg_scaled",
        "logreg_abtt_l2",
        "multiclass_sum",
        "ovr_max_linear",
        "ovr_lse_linear",
        "abtt_proto_pos",
        "abtt_proto_margin",
        "mlp_abtt",
    )
    pre_cfgs = [[l] for l in pre_layers]
    if layer_pre >= 1:
        pre_cfgs.append([layer_pre - 1, layer_pre])
    if layer_pre >= 2:
        pre_cfgs.append([layer_pre - 2, layer_pre - 1, layer_pre])
    if layer_pre >= 3:
        pre_cfgs.append(list(range(0, layer_pre + 1)))
    ref_cfgs = [[l] for l in ref_layers]
    layer_cfgs = pre_cfgs + ref_cfgs

    # Deterministic 2-fold 5/5 split over the 10 unstored relations
    u_sorted = sorted(unstored_rels)
    half = len(u_sorted) // 2
    unseen_folds = [set(u_sorted[:half]), set(u_sorted[half:])]

    all_rows: List[Dict[str, Any]] = []
    results_grid: Dict[str, Any] = {}
    for pool in pools:
        results_grid[pool] = {}
        print(f"\n=== POOL: {pool} ===", flush=True)
        print(
            f"{'layers':<10} {'head':<18} {'cln':>6} {'raw':>6} {'adv':>6} {'w_adv':>6} {'uns':>6} {'b90_c':>6} {'b90_u':>6}",
            flush=True,
        )
        for lcfg in layer_cfgs:
            lkey = "L" + "_".join(str(x) for x in lcfg)
            is_pre = max(lcfg) <= layer_pre
            results_grid[pool][lkey] = {}

            X_pos = _sl(pool, cal_multi["pos_prompts"], lcfg)
            X_neg = _sl(pool, cal_multi["neg_prompts"], lcfg)
            X_prose = _sl(pool, cal_multi["prose_prompts"], lcfg)
            ev_sets = {
                "ev_pos_clean": _sl(pool, ev_pos_clean, lcfg),
                "ev_pos_raw": _sl(pool, ev_pos_raw, lcfg),
                "ev_neg_clean": _sl(pool, ev_neg_clean, lcfg),
                "ev_neg_adv": _sl(pool, ev_neg_adv, lcfg),
            }

            # Protocol A: all 24 stored vs all 10 unstored + prose
            X_tr_a = np.concatenate([X_pos, X_neg, X_prose], axis=0)
            y_tr_a = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg) + len(X_prose))])
            r_tr_a = cal_multi["pos_rels"] + cal_multi["neg_rels"] + ["__prose__"] * len(X_prose)
            sc_a = _fit_score_heads(X_tr_a, y_tr_a, r_tr_a, stored_rels_set, ev_sets, heads=heads, seed=args.seed)

            # Protocol B: 2 complementary 5/5 open-world unseen-unstored-relation folds
            uns_aurocs: Dict[str, List[float]] = {h: [] for h in heads}
            uns_b90s: Dict[str, List[float]] = {h: [] for h in heads}
            for unseen_set in unseen_folds:
                keep_cal_n = np.array([r not in unseen_set for r in cal_multi["neg_rels"]], dtype=bool)
                ev_u_idx = [i for i, r in enumerate(ev_neg_clean_rels) if r in unseen_set]
                if not ev_u_idx:
                    continue
                X_tr_b = np.concatenate([X_pos, X_neg[keep_cal_n], X_prose], axis=0)
                y_tr_b = np.concatenate([np.ones(len(X_pos)), np.zeros(int(keep_cal_n.sum()) + len(X_prose))])
                r_tr_b = (
                    cal_multi["pos_rels"]
                    + [cal_multi["neg_rels"][i] for i in np.where(keep_cal_n)[0]]
                    + ["__prose__"] * len(X_prose)
                )
                ev_b = {
                    "ev_pos_clean": ev_sets["ev_pos_clean"],
                    "ev_neg_unseen": ev_sets["ev_neg_clean"][ev_u_idx],
                }
                sc_b = _fit_score_heads(X_tr_b, y_tr_b, r_tr_b, stored_rels_set, ev_b, heads=heads, seed=args.seed)
                for h in heads:
                    uns_aurocs[h].append(_safe_auroc(sc_b[h]["ev_neg_unseen"], sc_b[h]["ev_pos_clean"]))
                    uns_b90s[h].append(_bleed_at_tpr(sc_b[h]["ev_neg_unseen"], sc_b[h]["ev_pos_clean"], 0.90))

            for h in heads:
                sp_c = sc_a[h]["ev_pos_clean"]
                sp_r = sc_a[h]["ev_pos_raw"]
                sn_c = sc_a[h]["ev_neg_clean"]
                sn_a = sc_a[h]["ev_neg_adv"]
                m = {
                    "pool": pool,
                    "layers": lkey,
                    "is_pre_band": is_pre,
                    "head": h,
                    "auroc_clean": round(_safe_auroc(sn_c, sp_c), 4),
                    "auroc_raw": round(_safe_auroc(sn_c, sp_r), 4),
                    "auroc_adv": round(_safe_auroc(sn_a, sp_c), 4),
                    "auroc_with_adv": round(_safe_auroc(np.concatenate([sn_c, sn_a]), sp_c), 4),
                    "auroc_unseen_neg": round(float(np.mean(uns_aurocs[h])), 4) if uns_aurocs[h] else float("nan"),
                    "bleed90_clean": round(_bleed_at_tpr(sn_c, sp_c, 0.90), 4),
                    "bleed95_clean": round(_bleed_at_tpr(sn_c, sp_c, 0.95), 4),
                    "bleed90_adv": round(_bleed_at_tpr(sn_a, sp_c, 0.90), 4),
                    "bleed90_unseen": round(float(np.mean(uns_b90s[h])), 4) if uns_b90s[h] else float("nan"),
                }
                results_grid[pool][lkey][h] = m
                all_rows.append(m)
                print(
                    f"{lkey:<10} {h:<18} {m['auroc_clean']:>6.4f} {m['auroc_raw']:>6.4f} "
                    f"{m['auroc_adv']:>6.4f} {m['auroc_with_adv']:>6.4f} {m['auroc_unseen_neg']:>6.4f} "
                    f"{m['bleed90_clean']:>6.4f} {m['bleed90_unseen']:>6.4f}",
                    flush=True,
                )

    # === STEP 3: LOTO threshold calibration on top 8 strictly pre-band configs ===
    pre_rows = [r for r in all_rows if r["is_pre_band"]]
    pre_rows.sort(
        key=lambda r: (r["auroc_clean"] + r["auroc_unseen_neg"] + 0.5 * r["auroc_with_adv"]),
        reverse=True,
    )
    top_pre = pre_rows[:8]
    loto_reports = []
    print("\n=== TOP 8 STRICTLY PRE-BAND (<= L3) WITH LOTO TAU CALIBRATION ===", flush=True)
    for row in top_pre:
        lcfg = [int(x) for x in row["layers"][1:].split("_")]
        pool = row["pool"]
        head = row["head"]
        X_pos = _sl(pool, cal_multi["pos_prompts"], lcfg)
        X_neg = _sl(pool, cal_multi["neg_prompts"], lcfg)
        X_prose = _sl(pool, cal_multi["prose_prompts"], lcfg)
        ev_sets = {
            "ev_pos_clean": _sl(pool, ev_pos_clean, lcfg),
            "ev_pos_raw": _sl(pool, ev_pos_raw, lcfg),
            "ev_neg_clean": _sl(pool, ev_neg_clean, lcfg),
            "ev_neg_adv": _sl(pool, ev_neg_adv, lcfg),
        }
        loto_a = _loto_tau_eval(
            X_pos, cal_multi["pos_rels"], cal_multi["pos_tmpl_ids"],
            X_neg, cal_multi["neg_rels"], cal_multi["neg_tmpl_ids"],
            X_prose, stored_rels_set, ev_sets, head, seed=args.seed,
        )
        # Also unseen-fold 0 LOTO check
        ev_u_idx = [i for i, r in enumerate(ev_neg_clean_rels) if r in unseen_folds[0]]
        ev_sets_u = dict(ev_sets)
        ev_sets_u["ev_neg_unseen"] = ev_sets["ev_neg_clean"][ev_u_idx]
        loto_b = _loto_tau_eval(
            X_pos, cal_multi["pos_rels"], cal_multi["pos_tmpl_ids"],
            X_neg, cal_multi["neg_rels"], cal_multi["neg_tmpl_ids"],
            X_prose, stored_rels_set, ev_sets_u, head, seed=args.seed, unseen_neg_rels=unseen_folds[0],
        )
        rep = {**row, "loto_protocol_a": loto_a, "loto_protocol_b_fold0": loto_b}
        loto_reports.append(rep)
        print(
            f"  {row['layers']:<8} {pool:<22} {head:<18} "
            f"cln={row['auroc_clean']:.4f} uns={row['auroc_unseen_neg']:.4f} w_adv={row['auroc_with_adv']:.4f} | "
            f"LOTO90 pass={loto_a['tpr_90']['pass_clean']:.3f} bl_c={loto_a['tpr_90']['bleed_clean']:.3f} "
            f"bl_a={loto_a['tpr_90']['bleed_adv']:.3f} bl_u={loto_b['tpr_90'].get('bleed_unseen', float('nan')):.3f}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "n_layers": n_layers,
        "mid_band": mid_band,
        "layer_pre": layer_pre,
        "tap_layers": tap_layers,
        "n_facts": args.n_facts,
        "eval_n": eval_n,
        "ents_per_rel_tmpl": args.ents_per_rel_tmpl,
        "baseline_repro": baseline_repro,
        "top_pre_band_loto": loto_reports,
        "top_overall_clean": sorted(all_rows, key=lambda r: r["auroc_clean"], reverse=True)[:10],
        "results": results_grid,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[v5] Saved {out_path} in {report['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
