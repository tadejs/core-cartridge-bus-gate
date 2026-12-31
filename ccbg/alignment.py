"""Cross-Model Residual Alignment & Algebraic Cartridge/Gate Transfer (`ccbg/alignment.py`).

Implements Plato's Key transfer between arbitrary CausalLMs (same-family cross-width
and cross-family / cross-tokenizer) using strictly fact-disjoint generic calibration
data (`CAL_ALIGN`, zero cartridge facts):

  1. `procrustes`   : Centered rectangular Orthogonal Procrustes + isotropic scale `s`.
  2. `ridge`        : Independent CV-Ridge `T_in: h_B -> h_A` and `T_out: h_A -> h_B`.
  3. `hybrid_vocab` : Ridge `T_in` + exact Sylvester closed-form `T_out` jointly matching
                      shared-vocabulary unembedding rows and centered activations.
  4. `causal_kl`    : Ridge `T_in` + perturbation-KL causal alignment optimizing `T_out`
                      on frozen Target Model B against cached Source A logit shifts.

All algebraic transfer operators fold `(T_in, T_out, mu_A, mu_B)` directly into
`SidecarLayer` weights or `AlignedIngressGate` with zero extra hook layers.
"""
from __future__ import annotations

import copy
import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import get_model_device, get_transformer_layers
from .sidecar import SidecarCartridge, SidecarLayer, _get_pre_norm_hook_module, compute_sidecar_scales


# ---------------------------------------------------------------------------
# 1. Data structures
# ---------------------------------------------------------------------------

@dataclass
class LayerAlignment:
    """Affine linear bridge between Source layer `src_layer` (d_A) and Target `tgt_layer` (d_B)."""

    src_layer: int
    tgt_layer: int
    method: str
    mu_a: np.ndarray  # (d_A,)
    mu_b: np.ndarray  # (d_B,)
    T_in: np.ndarray  # (d_A, d_B) maps centered h_B -> centered h_A
    T_out: np.ndarray  # (d_B, d_A) maps delta h_A -> delta h_B
    val_r2_in: float = 0.0
    val_r2_out: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def map_b_to_a(self, h_b: np.ndarray) -> np.ndarray:
        return (h_b - self.mu_b) @ self.T_in.T + self.mu_a

    def map_delta_a_to_b(self, dh_a: np.ndarray) -> np.ndarray:
        return dh_a @ self.T_out.T


# ---------------------------------------------------------------------------
# 2. Fact-disjoint generic calibration corpus (`CAL_ALIGN`) + audit
# ---------------------------------------------------------------------------

def _collect_forbidden_terms(snapshot: Dict[str, Any]) -> Tuple[set[str], set[str]]:
    ents: set[str] = set()
    vals: set[str] = set()
    for split in ("in_db_entities", "cal_null_entities", "ood_entities", "old_world_popular", "cf_entities"):
        for rec in snapshot.get(split, []):
            lbl = str(rec.get("label", "")).strip().lower()
            if len(lbl) >= 3:
                ents.add(lbl)
            for al in rec.get("aliases", []) or []:
                al_s = str(al).strip().lower()
                if len(al_s) >= 4:
                    ents.add(al_s)
            raw_facts = rec.get("facts", []) or []
            fact_iter = raw_facts.values() if isinstance(raw_facts, dict) else raw_facts
            for f in fact_iter:
                if isinstance(f, dict):
                    vs = str(f.get("value", "")).strip().lower()
                    if len(vs) >= 4:
                        vals.add(vs)
    return ents, vals


def _word_boundary_cuts(text: str, *, min_words: int = 3, max_words: int = 28, step: int = 4) -> List[str]:
    words = text.strip().split()
    out: List[str] = []
    if len(words) < min_words:
        return out
    upper = min(len(words), max_words)
    for k in range(min_words, upper + 1, step):
        out.append(" ".join(words[:k]))
    if (upper - min_words) % step != 0 and upper >= min_words:
        out.append(" ".join(words[:upper]))
    return out


_GENERIC_ALIGN_TEMPLATES: Tuple[str, ...] = (
    "In general, scientists measure",
    "During the nineteenth century, European",
    "To compute the area of a triangle,",
    "The process of photosynthesis converts",
    "According to standard grammar rules, a",
    "Modern operating systems schedule tasks by",
    "When water reaches its boiling point at",
    "The Pacific Ocean lies between",
    "In classical mechanics, momentum equals",
    "A balanced diet typically includes",
    "Public libraries preserve books and",
    "When writing clear technical prose,",
    "Marine biologists study coral reefs that",
    "Electrical current flows through a circuit when",
    "Urban planners design transit networks to",
    "In music theory, a major chord consists of",
    "Agricultural irrigation helps crops grow in",
    "Mount Everest is located in the",
    "Astronomers observe distant galaxies using",
    "Economic inflation occurs when general",
    "Historically, paper was first invented in",
    "Software engineers verify correctness by running",
    "Geologists classify rocks into igneous,",
    "During winter in the northern hemisphere,",
    "A typical bicycle transfers power from",
    "The human heart pumps blood through",
    "Renewable energy sources such as wind and",
    "In probability theory, independent events satisfy",
    "Linguists analyze how languages evolve over",
    "Freshwater rivers eventually flow into the",
    "The primary colors of light are red,",
    "Archimedes discovered the principle of",
    "Volcanic eruptions release ash, gas, and",
    "In computer networking, packets travel across",
    "Archaeologists excavate ancient settlements to learn",
    "Proper sleep supports memory consolidation and",
    "The freezing point of pure water is",
    "Botanists categorize flowering plants based on",
    "In geometry, two parallel lines never",
    "Commercial airplanes fly at high altitude to",
    "Chemists use the periodic table to organize",
    "A democratic legislature passes laws through",
    "Digital cameras capture light onto an",
    "Coral polyps build calcium carbonate",
    "In statistics, the median divides a",
    "Migratory birds navigate long distances using",
    "Bridges distribute structural loads onto",
    "Thermodynamics governs the transfer of heat",
    "What is the boiling point of water?",
    "Tell me the chemical symbol for oxygen.",
    "Which continent contains the Sahara Desert?",
    "Identify the primary function of lungs.",
    "For a right triangle, state the relation between its sides.",
    "Under which branch of science is gravity studied?",
    "In basic arithmetic, what is twelve times seven?",
    "Give a brief explanation of condensation.",
    "State the main difference between speed and velocity.",
    "Describe why the sky appears blue during the day.",
    "Name the largest planet in our solar system.",
    "Explain how a compass detects magnetic north.",
    "Summarize the role of chlorophyll in green leaves.",
    "List three properties of metals at room temperature.",
    "How does friction affect a sliding object?",
    "Why do seasons change over the course of a year?",
)


def _strip_eval_ngrams(bench: Dict[str, Any], n: int = 5) -> set[Tuple[str, ...]]:
    grams: set[Tuple[str, ...]] = set()
    for passage in bench.get("L_eval", []) or []:
        ws = re.findall(r"[a-z0-9]+", str(passage).lower())
        for i in range(max(0, len(ws) - n + 1)):
            grams.add(tuple(ws[i : i + n]))
    return grams


def audit_alignment_disjointness(
    texts: Sequence[str],
    snapshot: Dict[str, Any],
    bench: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Verify `CAL_ALIGN` contains zero Wikidata entities, aliases, or `L_eval` 5-grams."""
    ents, _vals = _collect_forbidden_terms(snapshot)
    eval_grams = _strip_eval_ngrams(bench, n=5) if bench is not None else set()

    ent_hits: List[str] = []
    ngram_hits = 0
    for txt in texts:
        tl = txt.lower()
        for e in ents:
            if len(e) >= 5 and re.search(rf"\b{re.escape(e)}\b", tl):
                ent_hits.append(e)
                break
        if eval_grams:
            ws = re.findall(r"[a-z0-9]+", tl)
            for i in range(max(0, len(ws) - 4)):
                if tuple(ws[i : i + 5]) in eval_grams:
                    ngram_hits += 1
                    break

    clean = (len(ent_hits) == 0) and (ngram_hits == 0)
    return {
        "all_clean": clean,
        "n_texts": len(texts),
        "n_forbidden_entities_checked": len(ents),
        "entity_hits": sorted(set(ent_hits))[:10],
        "l_eval_5gram_hits": int(ngram_hits),
    }


def build_cal_align_corpus(
    bench: Dict[str, Any],
    snapshot: Dict[str, Any],
    *,
    max_prefixes: int = 640,
    val_frac: float = 0.20,
    seed: int = 7,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    """Build grouped `(align_fit, align_val)` generic prefixes with zero Wikidata leakage."""
    ents, _vals = _collect_forbidden_terms(snapshot)
    eval_grams = _strip_eval_ngrams(bench, n=5)

    def _is_clean(txt: str) -> bool:
        tl = txt.lower()
        for e in ents:
            if len(e) >= 5 and re.search(rf"\b{re.escape(e)}\b", tl):
                return False
        ws = re.findall(r"[a-z0-9]+", tl)
        for i in range(max(0, len(ws) - 4)):
            if tuple(ws[i : i + 5]) in eval_grams:
                return False
        return True

    # Grouped by source passage so prefixes from one passage never straddle fit/val
    groups: List[List[str]] = []
    seen: set[str] = set()

    for passage in bench.get("L_cal", []) or []:
        cuts = _word_boundary_cuts(str(passage), min_words=3, max_words=28, step=3)
        grp = [c for c in cuts if c not in seen and _is_clean(c)]
        if grp:
            for c in grp:
                seen.add(c)
            groups.append(grp)

    for it in bench.get("F_cal", []) or []:
        pr = str(getattr(it, "prompt", "")).strip()
        if pr and pr not in seen and _is_clean(pr):
            seen.add(pr)
            groups.append([pr])

    for tmpl in _GENERIC_ALIGN_TEMPLATES:
        if tmpl not in seen and _is_clean(tmpl):
            seen.add(tmpl)
            groups.append([tmpl])
        # Also include mid-phrase cut to diversify token positions
        cuts = _word_boundary_cuts(tmpl, min_words=2, max_words=10, step=4)
        extra = [c for c in cuts if c != tmpl and c not in seen and _is_clean(c)]
        if extra:
            for c in extra:
                seen.add(c)
            groups[-1].extend(extra) if groups else groups.append(extra)

    rng = np.random.default_rng(int(seed))
    g_order = rng.permutation(len(groups))
    n_val_g = max(1, int(round(float(val_frac) * len(groups))))
    val_groups = [groups[int(i)] for i in g_order[:n_val_g]]
    fit_groups = [groups[int(i)] for i in g_order[n_val_g:]]

    fit_texts = [t for g in fit_groups for t in g]
    val_texts = [t for g in val_groups for t in g]

    # Subsample evenly while preserving fit/val ratio
    max_val = max(8 if max_prefixes < 96 else 32, int(round(max_prefixes * val_frac)))
    max_fit = max(16 if max_prefixes < 96 else 64, int(max_prefixes) - max_val)
    if len(fit_texts) > max_fit:
        idxs = sorted(rng.choice(len(fit_texts), size=max_fit, replace=False).tolist())
        fit_texts = [fit_texts[i] for i in idxs]
    if len(val_texts) > max_val:
        idxs = sorted(rng.choice(len(val_texts), size=max_val, replace=False).tolist())
        val_texts = [val_texts[i] for i in idxs]

    audit = audit_alignment_disjointness(fit_texts + val_texts, snapshot, bench)
    audit["n_fit"] = len(fit_texts)
    audit["n_val"] = len(val_texts)
    assert audit["all_clean"], f"CAL_ALIGN leakage detected: {audit}"
    return fit_texts, val_texts, audit


# ---------------------------------------------------------------------------
# 3. Tokenizer-agnostic final-token activation extraction
# ---------------------------------------------------------------------------

def collect_prefix_activations(
    model: Any,
    tokenizer: Any,
    prefixes: Sequence[str],
    layers: Sequence[int],
    *,
    batch_size: int = 16,
    max_len: int = 128,
    capture_mlp_u: bool = False,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Extract final-token raw pre-norm residuals `h_pre_norm[:, len-1, :]` per prefix.

    Every row `i` corresponds to the exact string `prefixes[i]` across all models,
    independent of tokenization. Enforces `len >= 2` (excludes pos-0 attention sinks)
    and explicit right-padding `len - 1` indexing (Red-Team Check #4).
    """
    all_layers = get_transformer_layers(model)
    layers_sorted = sorted({int(li) for li in layers})
    dev = get_model_device(model)
    d = int(model.config.hidden_size)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    seqs: List[List[int]] = []
    valid_idxs: List[int] = []
    for i, p in enumerate(prefixes):
        ids = tokenizer.encode(p, add_special_tokens=True)
        if len(ids) > max_len:
            ids = ids[-max_len:]
        if len(ids) < 2:
            # Ensure at least one non-BOS content token
            ids = ids + [ids[-1]]
        seqs.append(ids)
        valid_idxs.append(i)

    n = len(seqs)
    out_pre: Dict[int, np.ndarray] = {li: np.zeros((n, d), dtype=np.float32) for li in layers_sorted}
    out_u: Dict[int, np.ndarray] = {li: np.zeros((n, d), dtype=np.float32) for li in layers_sorted} if capture_mlp_u else {}
    cur_slice: Tuple[int, int] = (0, 0)
    cur_lens: List[int] = []
    handles: List[Any] = []

    def _make_pre_hook(li_i: int) -> Callable[..., None]:
        def _hk(_m: Any, args: Tuple[Any, ...]) -> None:
            h = args[0].detach().float()
            st_i, _ = cur_slice
            for bi, ln in enumerate(cur_lens):
                out_pre[li_i][st_i + bi] = h[bi, ln - 1, :].cpu().numpy()

        return _hk

    def _make_u_hook(li_i: int) -> Callable[..., None]:
        def _hk(_m: Any, args: Tuple[Any, ...]) -> None:
            u = args[0].detach().float()
            st_i, _ = cur_slice
            for bi, ln in enumerate(cur_lens):
                out_u[li_i][st_i + bi] = u[bi, ln - 1, :].cpu().numpy()

        return _hk

    for li in layers_sorted:
        handles.append(_get_pre_norm_hook_module(all_layers[li]).register_forward_pre_hook(_make_pre_hook(li)))
        if capture_mlp_u:
            handles.append(all_layers[li].mlp.register_forward_pre_hook(_make_u_hook(li)))

    try:
        with torch.no_grad():
            bs = max(1, int(batch_size))
            for st in range(0, n, bs):
                en = min(n, st + bs)
                batch = seqs[st:en]
                ml = max(len(s) for s in batch)
                in_ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
                amask = torch.zeros((len(batch), ml), dtype=torch.long)
                cur_lens = []
                for bi, s in enumerate(batch):
                    in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    amask[bi, : len(s)] = 1
                    cur_lens.append(len(s))
                cur_slice = (st, en)
                try:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                except TypeError:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
    finally:
        for h in handles:
            h.remove()

    res: Dict[str, Dict[int, np.ndarray]] = {"h_pre": out_pre}
    if capture_mlp_u:
        res["mlp_u"] = out_u
    return res


def get_final_norm_and_lm_head(model: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(final_rmsnorm_weight [d], lm_head_weight [V, d])` as float32 numpy arrays."""
    norm_w: Optional[torch.Tensor] = None
    for path in (("model", "norm"), ("transformer", "ln_f")):
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and hasattr(obj, "weight"):
            norm_w = obj.weight.detach().float().cpu()
            break
    if norm_w is None:
        norm_w = torch.ones((int(model.config.hidden_size),), dtype=torch.float32)
    head_w = model.get_output_embeddings().weight.detach().float().cpu()
    return norm_w.numpy().astype(np.float32), head_w.numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 4. Shared vocabulary mapping (same-tokenizer & cross-family)
# ---------------------------------------------------------------------------

def build_shared_vocab_map(
    tok_a: Any,
    tok_b: Any,
    *,
    max_tokens: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Pair exact decoded-string tokens across two tokenizers."""
    vocab_a = tok_a.get_vocab()
    vocab_b = tok_b.get_vocab()
    spec_a = set(getattr(tok_a, "all_special_ids", []) or [])
    spec_b = set(getattr(tok_b, "all_special_ids", []) or [])

    # Fast exact identity check (same tokenizer family)
    if len(vocab_a) == len(vocab_b) and vocab_a == vocab_b:
        ids = [i for i in range(len(vocab_a)) if i not in spec_a]
        if max_tokens is not None and len(ids) > int(max_tokens):
            ids = ids[: int(max_tokens)]
        arr = np.asarray(ids, dtype=np.int64)
        return arr, arr.copy(), {"mode": "exact_same_tokenizer", "n_shared": int(len(arr))}

    # Exact string intersection via vocab dict (fast, avoids per-token decode overhead!)
    # GPT-2 / Qwen / Llama-3 / SmolLM2 byte-level BPE store 'Ġ' for leading space; normalize to decoded string
    def _build_str_to_id(tok: Any, vocab: Dict[str, int], spec: set[int]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        # Sort by id so lowest/canonical token wins ties
        for _tok_str, tid in sorted(vocab.items(), key=lambda kv: kv[1]):
            if tid in spec or tid < 0:
                continue
            try:
                s = tok.convert_tokens_to_string([_tok_str])
            except Exception:
                continue
            if not s or "\ufffd" in s:
                continue
            if s not in out:
                out[s] = int(tid)
        return out

    map_a = _build_str_to_id(tok_a, vocab_a, spec_a)
    map_b = _build_str_to_id(tok_b, vocab_b, spec_b)
    common = sorted(set(map_a.keys()) & set(map_b.keys()), key=lambda s: map_a[s])
    if max_tokens is not None and len(common) > int(max_tokens):
        common = common[: int(max_tokens)]
    ids_a = np.asarray([map_a[s] for s in common], dtype=np.int64)
    ids_b = np.asarray([map_b[s] for s in common], dtype=np.int64)
    return ids_a, ids_b, {
        "mode": "exact_string_intersection",
        "n_vocab_a": len(vocab_a),
        "n_vocab_b": len(vocab_b),
        "n_shared": int(len(common)),
    }


# ---------------------------------------------------------------------------
# 5. Alignment solvers (zero cartridge facts!)
# ---------------------------------------------------------------------------

def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yc = y_true - y_true.mean(axis=0, keepdims=True)
    ss_tot = float(np.sum(yc * yc))
    if ss_tot <= 1e-12:
        return 0.0
    diff = y_true - y_pred
    ss_res = float(np.sum(diff * diff))
    return float(1.0 - ss_res / ss_tot)


def _ridge_solve_svd(
    X_fit: np.ndarray,
    Y_fit: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    lambdas: Sequence[float],
) -> Tuple[np.ndarray, float, float]:
    """Fit centered Ridge `Y ≈ X @ W.T` (returns `W` shaped `(d_Y, d_X)`, best lambda, val R^2)."""
    X = np.asarray(X_fit, dtype=np.float64)
    Y = np.asarray(Y_fit, dtype=np.float64)
    Xv = np.asarray(X_val, dtype=np.float64)
    Yv = np.asarray(Y_val, dtype=np.float64)
    U, s, vt = np.linalg.svd(X, full_matrices=False)
    uty = U.T @ Y
    s2 = s * s
    # Scale lambdas relative to mean eigenvalue so search is unit-invariant across RMS scales
    s2_scale = max(1e-8, float(np.mean(s2)))

    best_r2 = -1e9
    best_lam = float(lambdas[0])
    best_W: Optional[np.ndarray] = None
    for lam_rel in lambdas:
        lam = float(lam_rel) * s2_scale
        filt = s / (s2 + lam)
        W_T = vt.T @ (filt[:, None] * uty)  # (d_X, d_Y)
        r2 = _r2_score(Yv, Xv @ W_T)
        if r2 > best_r2:
            best_r2 = r2
            best_lam = float(lam_rel)
            best_W = W_T.T
    assert best_W is not None
    return best_W.astype(np.float32), best_lam, float(best_r2)


def fit_procrustes_alignment(
    H_A_fit: np.ndarray,
    H_B_fit: np.ndarray,
    H_A_val: np.ndarray,
    H_B_val: np.ndarray,
    *,
    src_layer: int = 0,
    tgt_layer: int = 0,
) -> LayerAlignment:
    """Centered (rectangular) Orthogonal Procrustes with optimal isotropic scale `s`."""
    mu_a = H_A_fit.mean(axis=0).astype(np.float64)
    mu_b = H_B_fit.mean(axis=0).astype(np.float64)
    A = H_A_fit.astype(np.float64) - mu_a
    B = H_B_fit.astype(np.float64) - mu_b
    Av = H_A_val.astype(np.float64) - mu_a
    Bv = H_B_val.astype(np.float64) - mu_b

    M = B.T @ A  # (d_B, d_A)
    U, svals, vt = np.linalg.svd(M, full_matrices=False)
    R = U @ vt  # (d_B, d_A) with orthonormal columns (if d_B >= d_A) or rows (if d_B < d_A)
    denom = float(np.sum(A * A))
    s_opt = float(np.sum(svals) / max(1e-12, denom))
    T_out = (s_opt * R).astype(np.float32)  # (d_B, d_A)
    T_in = ((1.0 / max(1e-8, s_opt)) * R.T).astype(np.float32)  # (d_A, d_B)

    r2_out = _r2_score(Bv, Av @ T_out.T)
    r2_in = _r2_score(Av, Bv @ T_in.T)
    return LayerAlignment(
        src_layer=int(src_layer),
        tgt_layer=int(tgt_layer),
        method="procrustes",
        mu_a=mu_a.astype(np.float32),
        mu_b=mu_b.astype(np.float32),
        T_in=T_in,
        T_out=T_out,
        val_r2_in=r2_in,
        val_r2_out=r2_out,
        metadata={"scale_s": round(s_opt, 6)},
    )


def fit_ridge_alignment(
    H_A_fit: np.ndarray,
    H_B_fit: np.ndarray,
    H_A_val: np.ndarray,
    H_B_val: np.ndarray,
    *,
    src_layer: int = 0,
    tgt_layer: int = 0,
    lambdas: Sequence[float] = (0.01, 0.1, 0.5, 1.0, 5.0, 20.0, 100.0),
) -> LayerAlignment:
    """Independent CV-Ridge linear maps `T_in: h_B -> h_A` and `T_out: h_A -> h_B`."""
    mu_a = H_A_fit.mean(axis=0).astype(np.float64)
    mu_b = H_B_fit.mean(axis=0).astype(np.float64)
    A = H_A_fit.astype(np.float64) - mu_a
    B = H_B_fit.astype(np.float64) - mu_b
    Av = H_A_val.astype(np.float64) - mu_a
    Bv = H_B_val.astype(np.float64) - mu_b

    T_in, lam_in, r2_in = _ridge_solve_svd(B, A, Bv, Av, lambdas)
    T_out, lam_out, r2_out = _ridge_solve_svd(A, B, Av, Bv, lambdas)
    return LayerAlignment(
        src_layer=int(src_layer),
        tgt_layer=int(tgt_layer),
        method="ridge",
        mu_a=mu_a.astype(np.float32),
        mu_b=mu_b.astype(np.float32),
        T_in=T_in,
        T_out=T_out,
        val_r2_in=r2_in,
        val_r2_out=r2_out,
        metadata={"lam_rel_in": lam_in, "lam_rel_out": lam_out},
    )


def fit_hybrid_vocab_alignment(
    H_A_fit: np.ndarray,
    H_B_fit: np.ndarray,
    H_A_val: np.ndarray,
    H_B_val: np.ndarray,
    U_A_shared: np.ndarray,
    U_B_shared: np.ndarray,
    *,
    src_layer: int = 0,
    tgt_layer: int = 0,
    norm_a: Optional[np.ndarray] = None,
    norm_b: Optional[np.ndarray] = None,
    betas: Sequence[float] = (0.0, 0.25, 1.0, 4.0),
    lambdas: Sequence[float] = (0.01, 0.1, 1.0),
    max_vocab_rows: int = 16384,
) -> LayerAlignment:
    """Ridge `T_in` + exact Sylvester closed-form `T_out` matching shared unembedding + activations.

    Solves:
        min_{T_out}  ||U_B' T_out - U_A'||_F^2 + beta * ||H_B^c - H_A^c T_out^T||_F^2 + lam * ||T_out||_F^2
    where both terms are Frobenius-normalized so `beta` is dimensionless.
    """
    ridge_base = fit_ridge_alignment(H_A_fit, H_B_fit, H_A_val, H_B_val, src_layer=src_layer, tgt_layer=tgt_layer)
    mu_a = ridge_base.mu_a.astype(np.float64)
    mu_b = ridge_base.mu_b.astype(np.float64)
    A = H_A_fit.astype(np.float64) - mu_a
    B = H_B_fit.astype(np.float64) - mu_b
    Av = H_A_val.astype(np.float64) - mu_a
    Bv = H_B_val.astype(np.float64) - mu_b

    # Optional sub-sampling of shared vocab for fast Gram construction
    n_v = U_A_shared.shape[0]
    if n_v > max_vocab_rows:
        idx = np.linspace(0, n_v - 1, max_vocab_rows, dtype=np.int64)
        UA = U_A_shared[idx].astype(np.float64)
        UB = U_B_shared[idx].astype(np.float64)
    else:
        UA = U_A_shared.astype(np.float64)
        UB = U_B_shared.astype(np.float64)

    # Fold final RMSNorm weights / layer RMS scales so U_B T h_A ≈ U_A h_A matches logit scale
    rms_a = max(1e-6, float(np.sqrt(np.mean(A * A))))
    rms_b = max(1e-6, float(np.sqrt(np.mean(B * B))))
    if norm_a is not None:
        UA = UA * (norm_a.astype(np.float64)[None, :] / rms_a)
    else:
        UA = UA / rms_a
    if norm_b is not None:
        UB = UB * (norm_b.astype(np.float64)[None, :] / rms_b)
    else:
        UB = UB / rms_b

    # Normalize objective term magnitudes
    ub_scale = max(1e-12, float(np.sum(UB * UB)))
    ha_scale = max(1e-12, float(np.sum(A * A)))
    P_base = (UB.T @ UB) / ub_scale  # (d_B, d_B) PSD
    C_vocab = (UB.T @ UA) / ub_scale  # (d_B, d_A)
    Q_act = (A.T @ A) / ha_scale  # (d_A, d_A) PSD
    C_act = (B.T @ A) / ha_scale  # (d_B, d_A)

    # Compute eigendecompositions once (using torch on GPU if available for speed)
    eig_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        evals_p, evecs_p = torch.linalg.eigh(torch.from_numpy(P_base).to(eig_dev, dtype=torch.float64))
        evals_p = evals_p.clamp_min(0.0)
        evals_q, evecs_q = torch.linalg.eigh(torch.from_numpy(Q_act).to(eig_dev, dtype=torch.float64))
        evals_q = evals_q.clamp_min(0.0)

        # Evaluate candidate (beta, lam) using joint val score (logit cosine + activation R^2)
        UA_val_t = torch.from_numpy(UA[: min(4096, UA.shape[0])]).to(eig_dev, dtype=torch.float64)
        UB_val_t = torch.from_numpy(UB[: min(4096, UB.shape[0])]).to(eig_dev, dtype=torch.float64)
        Av_t = torch.from_numpy(Av).to(eig_dev, dtype=torch.float64)
        Bv_t = torch.from_numpy(Bv).to(eig_dev, dtype=torch.float64)
        logits_a_val = Av_t @ UA_val_t.T  # (N_val, V_sub)
        logits_a_norm = logits_a_val.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        Cp_t = torch.from_numpy(C_vocab).to(eig_dev, dtype=torch.float64)
        Ca_t = torch.from_numpy(C_act).to(eig_dev, dtype=torch.float64)
        ev_p_reg = float(evals_p.mean().item())
        ev_q_reg = float(evals_q.mean().item())
        reg_scale = max(1e-8, 0.5 * (ev_p_reg + ev_q_reg))

        best_score = -1e9
        best_T: Optional[np.ndarray] = None
        best_cfg: Dict[str, Any] = {}
        for beta in betas:
            # Match Frobenius balance of RHS and LHS
            C = Cp_t + float(beta) * Ca_t
            C_rot = evecs_p.T @ C @ evecs_q
            for lam_rel in lambdas:
                lam = float(lam_rel) * reg_scale
                denom = evals_p[:, None] + float(beta) * evals_q[None, :] + lam
                T_rot = C_rot / denom
                T_t = evecs_p @ T_rot @ evecs_q.T  # (d_B, d_A)
                pred_bv = Av_t @ T_t.T
                logits_b_val = pred_bv @ UB_val_t.T
                cos_l = float(((logits_a_val / logits_a_norm) * (logits_b_val / logits_b_val.norm(dim=-1, keepdim=True).clamp_min(1e-8))).sum(dim=-1).mean().item())
                r2_act = _r2_score(Bv, pred_bv.cpu().numpy())
                # Balanced selection: prioritize logit preservation while avoiding huge norm collapse
                score = cos_l + 0.35 * max(-1.0, r2_act)
                if score > best_score:
                    best_score = score
                    best_T = T_t.cpu().numpy().astype(np.float32)
                    best_cfg = {
                        "beta": float(beta),
                        "lam_rel": float(lam_rel),
                        "val_logit_cos": round(cos_l, 4),
                        "val_r2_out_raw": round(r2_act, 4),
                    }

    assert best_T is not None
    r2_out = _r2_score(Bv, Av @ best_T.T)
    return LayerAlignment(
        src_layer=int(src_layer),
        tgt_layer=int(tgt_layer),
        method="hybrid_vocab",
        mu_a=ridge_base.mu_a,
        mu_b=ridge_base.mu_b,
        T_in=ridge_base.T_in,
        T_out=best_T,
        val_r2_in=ridge_base.val_r2_in,
        val_r2_out=r2_out,
        metadata={**best_cfg, "n_shared_vocab_used": int(UA.shape[0]), "ridge_lam_in": ridge_base.metadata.get("lam_rel_in")},
    )


def compute_functional_layer_map(
    H_A_fit: Dict[int, np.ndarray],
    H_B_fit: Dict[int, np.ndarray],
    H_A_val: Dict[int, np.ndarray],
    H_B_val: Dict[int, np.ndarray],
    src_layers: Sequence[int],
    *,
    lam_rel: float = 1.0,
    monotonic: bool = True,
) -> Tuple[Dict[int, int], Dict[str, Any]]:
    """Select best target layer `l_B` for each `l_A in src_layers` by held-out Ridge R^2."""
    all_a = sorted(H_A_fit.keys())
    all_b = sorted(H_B_fit.keys())
    src_sorted = sorted({int(li) for li in src_layers})

    score_mat = np.zeros((len(src_sorted), len(all_b)), dtype=np.float64)
    r2_in_mat = np.zeros_like(score_mat)
    r2_out_mat = np.zeros_like(score_mat)
    for ia, la in enumerate(src_sorted):
        mu_a = H_A_fit[la].mean(axis=0, keepdims=True).astype(np.float64)
        A = H_A_fit[la].astype(np.float64) - mu_a
        Av = H_A_val[la].astype(np.float64) - mu_a
        for ib, lb in enumerate(all_b):
            mu_b = H_B_fit[lb].mean(axis=0, keepdims=True).astype(np.float64)
            B = H_B_fit[lb].astype(np.float64) - mu_b
            Bv = H_B_val[lb].astype(np.float64) - mu_b
            _, _, r2_in = _ridge_solve_svd(B, A, Bv, Av, (lam_rel,))
            _, _, r2_out = _ridge_solve_svd(A, B, Av, Bv, (lam_rel,))
            r2_in_mat[ia, ib] = r2_in
            r2_out_mat[ia, ib] = r2_out
            score_mat[ia, ib] = 0.5 * (r2_in + r2_out)

    # Monotonic non-decreasing DP assignment maximizing sum of score_mat
    n_s, n_b = score_mat.shape
    if monotonic and n_s <= n_b:
        dp = np.full((n_s, n_b), -1e18, dtype=np.float64)
        prev = np.full((n_s, n_b), -1, dtype=np.int64)
        dp[0] = score_mat[0]
        for ia in range(1, n_s):
            for ib in range(ia, n_b):
                best_j = ia - 1
                best_v = dp[ia - 1, ia - 1]
                for j in range(ia, ib):
                    if dp[ia - 1, j] > best_v:
                        best_v = dp[ia - 1, j]
                        best_j = j
                dp[ia, ib] = best_v + score_mat[ia, ib]
                prev[ia, ib] = best_j
        end_j = int(np.argmax(dp[n_s - 1]))
        chosen = [0] * n_s
        cur = end_j
        for ia in range(n_s - 1, -1, -1):
            chosen[ia] = cur
            cur = int(prev[ia, cur])
        layer_map = {src_sorted[ia]: int(all_b[chosen[ia]]) for ia in range(n_s)}
    else:
        layer_map = {src_sorted[ia]: int(all_b[int(np.argmax(score_mat[ia]))]) for ia in range(n_s)}

    n_a_tot = max(1, max(all_a) + 1)
    n_b_tot = max(1, max(all_b) + 1)
    prop_map = {
        la: int(min(all_b, key=lambda lb: abs(lb / max(1, n_b_tot - 1) - la / max(1, n_a_tot - 1))))
        for la in src_sorted
    }
    info = {
        "layer_map": {str(k): int(v) for k, v in layer_map.items()},
        "proportional_map": {str(k): int(v) for k, v in prop_map.items()},
        "chosen_r2_in": {str(la): round(float(r2_in_mat[ia, all_b.index(layer_map[la])]), 4) for ia, la in enumerate(src_sorted)},
        "chosen_r2_out": {str(la): round(float(r2_out_mat[ia, all_b.index(layer_map[la])]), 4) for ia, la in enumerate(src_sorted)},
        "candidate_tgt_layers": all_b,
        "mean_r2_score_matrix": np.round(score_mat, 4).tolist(),
    }
    return layer_map, info


# ---------------------------------------------------------------------------
# 6. Perturbation-KL Causal Alignment (2-phase for single-model-on-GPU safety!)
# ---------------------------------------------------------------------------

def precompute_causal_kl_targets(
    model_a: Any,
    tok_a: Any,
    prompts: Sequence[str],
    src_layers: Sequence[int],
    shared_ids_a: np.ndarray,
    H_A_fit: Dict[int, np.ndarray],
    *,
    n_perturb: int = 128,
    pert_rel_rms: float = 0.25,
    top_k: int = 256,
    seed: int = 7,
) -> Dict[str, Any]:
    """Run causal residual perturbations on Source Model A (0 cartridge facts!).

    Saves compact `(prompt_idx, delta_A, topk_pos_in_shared, topk_probs)` targets on CPU
    so Model A can be completely freed before loading Target Model B.
    """
    dev = get_model_device(model_a)
    all_layers = get_transformer_layers(model_a)
    src_sorted = sorted({int(li) for li in src_layers})
    shared_a_t = torch.as_tensor(shared_ids_a, dtype=torch.long, device=dev)
    rng = np.random.default_rng(int(seed))

    enc_prompts = [tok_a.encode(p, return_tensors="pt", add_special_tokens=True) for p in prompts]
    per_layer_targets: Dict[int, Dict[str, Any]] = {}

    for li in src_sorted:
        HA = H_A_fit[li].astype(np.float32)
        mu_a = HA.mean(axis=0, keepdims=True)
        Hc = HA - mu_a
        rms_a = max(1e-3, float(np.sqrt(np.mean(Hc * Hc))))
        # Low-rank covariance directions from centered CAL_ALIGN activations
        k_cov = min(64, Hc.shape[0] - 1, Hc.shape[1])
        _, s, vt = np.linalg.svd(Hc, full_matrices=False)
        s_w = s[:k_cov] / max(1e-8, float(np.linalg.norm(s[:k_cov])))
        basis = vt[:k_cov]  # (k_cov, d_A)

        deltas = np.zeros((n_perturb, Hc.shape[1]), dtype=np.float32)
        p_idxs = np.zeros((n_perturb,), dtype=np.int64)
        top_pos = np.zeros((n_perturb, top_k), dtype=np.int32)
        top_probs = np.zeros((n_perturb, top_k), dtype=np.float32)

        delta_holder: List[Optional[torch.Tensor]] = [None]

        def _pert_hook(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            d_t = delta_holder[0]
            if d_t is None:
                return out
            out_new = out.clone()
            out_new[:, -1, :] = out_new[:, -1, :] + d_t.to(dtype=out.dtype, device=out.device)
            return out_new

        handle = all_layers[li].mlp.register_forward_hook(_pert_hook)
        try:
            with torch.no_grad():
                for m in range(n_perturb):
                    pi = int(rng.integers(0, len(enc_prompts)))
                    p_idxs[m] = pi
                    # Sample realistic perturbation inside CAL_ALIGN activation manifold
                    z = rng.normal(size=(k_cov,)).astype(np.float32) * s_w
                    dv = z @ basis
                    dv = dv / max(1e-8, float(np.sqrt(np.mean(dv * dv)))) * (float(pert_rel_rms) * rms_a)
                    deltas[m] = dv
                    delta_holder[0] = torch.from_numpy(dv).to(dev)
                    ids = enc_prompts[pi].to(dev)
                    try:
                        lg = model_a(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1, :]
                    except TypeError:
                        lg = model_a(input_ids=ids).logits[0, -1, :]
                    lg_s = lg.float().index_select(0, shared_a_t)
                    probs = F.softmax(lg_s, dim=-1)
                    kk = min(int(top_k), int(probs.shape[0]))
                    pv, ix = torch.topk(probs, k=kk)
                    pv = pv / pv.sum().clamp_min(1e-12)
                    top_pos[m, :kk] = ix.cpu().numpy().astype(np.int32)
                    top_probs[m, :kk] = pv.cpu().numpy().astype(np.float32)
        finally:
            handle.remove()

        per_layer_targets[li] = {
            "prompt_idxs": p_idxs,
            "deltas": deltas,
            "top_pos": top_pos,
            "top_probs": top_probs,
            "rms_a": rms_a,
        }

    return {"prompts": list(prompts), "n_shared": int(len(shared_ids_a)), "per_layer": per_layer_targets}


def fit_causal_kl_from_targets(
    model_b: Any,
    tok_b: Any,
    targets: Dict[str, Any],
    base_alignments: Dict[int, LayerAlignment],
    shared_ids_b: np.ndarray,
    *,
    steps: int = 120,
    batch_size: int = 8,
    lr: float = 1e-2,
    reg_weight: float = 0.05,
    seed: int = 7,
) -> Dict[int, LayerAlignment]:
    """Optimize `T_out` per layer on frozen Target Model B to match Source A perturbation KL."""
    dev = get_model_device(model_b)
    all_layers = get_transformer_layers(model_b)
    shared_b_t = torch.as_tensor(shared_ids_b, dtype=torch.long, device=dev)
    prompts = targets["prompts"]
    enc_b = [tok_b.encode(p, return_tensors="pt", add_special_tokens=True) for p in prompts]
    rng = np.random.default_rng(int(seed))
    pad_id = getattr(tok_b, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok_b, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    out_aligns: Dict[int, LayerAlignment] = {}
    for src_li, base_al in base_alignments.items():
        t_start = time.perf_counter()
        tgt_li = int(base_al.tgt_layer)
        td = targets["per_layer"][src_li]
        p_idxs = td["prompt_idxs"]
        deltas = td["deltas"]
        top_pos = td["top_pos"]
        top_probs = td["top_probs"]
        n_tot = len(p_idxs)

        T_init = torch.from_numpy(base_al.T_out.astype(np.float32)).to(dev)
        T_param = nn.Parameter(T_init.clone())
        opt = torch.optim.AdamW([T_param], lr=float(lr), weight_decay=0.0)
        init_norm2 = float((T_init * T_init).sum().item()) + 1e-8

        delta_b_holder: List[Optional[torch.Tensor]] = [None]

        def _pert_b(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
            db = delta_b_holder[0]
            if db is None:
                return out
            out_new = out.clone()
            out_new[:, -1, :] = out_new[:, -1, :] + db.to(dtype=out.dtype, device=out.device)
            return out_new

        handle = all_layers[tgt_li].mlp.register_forward_hook(_pert_b)
        kl_hist: List[float] = []
        try:
            for st in range(int(steps)):
                b_idx = rng.integers(0, n_tot, size=min(int(batch_size), n_tot))
                seqs = [enc_b[int(p_idxs[int(i)])][0].tolist() for i in b_idx]
                ml = max(len(s) for s in seqs)
                in_ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
                amask = torch.zeros((len(seqs), ml), dtype=torch.long)
                for bi, s in enumerate(seqs):
                    in_ids[bi, ml - len(s) :] = torch.tensor(s, dtype=torch.long)
                    amask[bi, ml - len(s) :] = 1
                d_a = torch.from_numpy(deltas[b_idx]).to(dev)  # (B, d_A)
                pos_t = torch.from_numpy(top_pos[b_idx]).to(dev, dtype=torch.long)
                pr_t = torch.from_numpy(top_probs[b_idx]).to(dev, dtype=torch.float32)

                opt.zero_grad()
                delta_b_holder[0] = d_a @ T_param.T  # (B, d_B)
                try:
                    lg_b = model_b(
                        input_ids=in_ids.to(dev),
                        attention_mask=amask.to(dev),
                        use_cache=False,
                        logits_to_keep=1,
                    ).logits[:, -1, :]
                except TypeError:
                    lg_b = model_b(input_ids=in_ids.to(dev), attention_mask=amask.to(dev)).logits[:, -1, :]
                lg_s = lg_b.float().index_select(-1, shared_b_t)
                # Exact denominator over full shared vocab, exact top-k numerator from p_A
                lse = torch.logsumexp(lg_s, dim=-1, keepdim=True)
                picked_lg = torch.gather(lg_s, dim=-1, index=pos_t)
                log_pb = picked_lg - lse
                # Cross-entropy H(p_A, p_B) = KL(p_A || p_B) + const
                ce_kl = -(pr_t * log_pb).sum(dim=-1).mean()
                reg = float(reg_weight) * ((T_param - T_init) ** 2).sum() / init_norm2
                loss = ce_kl + reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_([T_param], 1.0)
                opt.step()
                kl_hist.append(float(ce_kl.item()))
        finally:
            handle.remove()
            delta_b_holder[0] = None

        T_new = T_param.detach().float().cpu().numpy()
        out_aligns[src_li] = LayerAlignment(
            src_layer=int(src_li),
            tgt_layer=tgt_li,
            method="causal_kl",
            mu_a=base_al.mu_a.copy(),
            mu_b=base_al.mu_b.copy(),
            T_in=base_al.T_in.copy(),
            T_out=T_new,
            val_r2_in=base_al.val_r2_in,
            val_r2_out=base_al.val_r2_out,
            metadata={
                "init_method": base_al.method,
                "steps": int(steps),
                "ce_start": round(kl_hist[0], 4) if kl_hist else 0.0,
                "ce_end": round(float(np.mean(kl_hist[-min(10, len(kl_hist)) :])), 4) if kl_hist else 0.0,
                "wall_s": round(time.perf_counter() - t_start, 2),
                "rel_delta_T_out": round(float(np.linalg.norm(T_new - base_al.T_out) / max(1e-8, float(np.linalg.norm(base_al.T_out)))), 4),
            },
        )
    return out_aligns


# ---------------------------------------------------------------------------
# 7. Exact algebraic transfer operators & negative control
# ---------------------------------------------------------------------------

def transfer_sidecar_weights(
    cartridge: SidecarCartridge,
    alignments: Dict[int, LayerAlignment],
    *,
    target_rms_by_layer: Optional[Dict[int, float]] = None,
    name_suffix: str = "transferred",
) -> SidecarCartridge:
    """Fold affine `(T_in, T_out, mu_A, mu_B)` exactly into Target `SidecarLayer` weights."""
    new_mods: Dict[int, SidecarLayer] = {}
    new_layers: List[int] = []
    layer_map: Dict[int, int] = {}

    for src_li in sorted(cartridge.layers):
        al = alignments[src_li]
        tgt_li = int(al.tgt_layer)
        layer_map[int(src_li)] = tgt_li
        src_mod = cartridge.layer_modules[src_li]
        eff = src_mod.effective_weights()

        mu_a = torch.from_numpy(al.mu_a.astype(np.float32))
        mu_b = torch.from_numpy(al.mu_b.astype(np.float32))
        T_in = torch.from_numpy(al.T_in.astype(np.float32))  # (d_A, d_B)
        T_out = torch.from_numpy(al.T_out.astype(np.float32))  # (d_B, d_A)
        d_b = int(T_in.shape[1])

        if target_rms_by_layer is not None and tgt_li in target_rms_by_layer:
            s_in_b, s_out_b = compute_sidecar_scales({tgt_li: target_rms_by_layer[tgt_li]})[tgt_li]
        else:
            s_in_b = float(src_mod.in_scale.item())
            s_out_b = float(src_mod.out_scale.item())

        # Effective folded weights operating directly on raw h_B
        shift = mu_a - T_in @ mu_b
        Wg_eff = eff["W_gate"] @ T_in
        bg_eff = eff["b_gate"] + eff["W_gate"] @ shift
        Wu_eff = eff["W_up"] @ T_in
        bu_eff = eff["b_up"] + eff["W_up"] @ shift
        Wd_eff = T_out @ eff["W_down"]

        tgt_mod = SidecarLayer(d_b, cartridge.d_cart, in_scale=s_in_b, out_scale=s_out_b)
        with torch.no_grad():
            tgt_mod.W_gate.copy_(Wg_eff / s_in_b)
            tgt_mod.b_gate.copy_(bg_eff)
            tgt_mod.W_up.copy_(Wu_eff / s_in_b)
            tgt_mod.b_up.copy_(bu_eff)
            tgt_mod.W_down.copy_(Wd_eff / s_out_b)

        if tgt_li in new_mods:
            raise ValueError(f"Non-injective layer_map: multiple source layers mapped to target layer {tgt_li}")
        new_mods[tgt_li] = tgt_mod
        new_layers.append(tgt_li)

    new_layers = sorted(new_layers)
    meta = copy.deepcopy(cartridge.metadata)
    meta["transferred_from_model"] = cartridge.metadata.get("model_id", "unknown")
    meta["transfer_layer_map"] = {str(k): int(v) for k, v in layer_map.items()}
    meta["transfer_method"] = next(iter(alignments.values())).method if alignments else "none"
    if target_rms_by_layer is not None:
        meta["rms_by_layer"] = {int(k): float(v) for k, v in target_rms_by_layer.items()}
    d_b_out = int(new_mods[new_layers[0]].d_model) if new_layers else cartridge.d_model
    return SidecarCartridge(
        name=f"{cartridge.name}_{name_suffix}",
        layers=new_layers,
        d_model=d_b_out,
        d_cart=cartridge.d_cart,
        layer_modules=new_mods,
        metadata=meta,
    )


class AlignedIngressGate:
    """Zero-shot transferred `PreBandIngressGate` operating in Target Model B's residual space."""

    def __init__(self, src_gate: Any, alignment: LayerAlignment) -> None:
        self.src_gate = src_gate
        self.alignment = alignment
        self.layers = [int(alignment.tgt_layer)]
        self.tau_g_logit = float(getattr(src_gate, "tau_g_logit", 0.0))
        self.gate_temp = float(getattr(src_gate, "gate_temp", 3.0))
        self._t_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def predict_logits(self, h_b: np.ndarray) -> np.ndarray:
        x_b = np.asarray(h_b, dtype=np.float32)
        if x_b.ndim == 1:
            x_b = x_b[None, :]
        x_a = self.alignment.map_b_to_a(x_b)
        return self.src_gate.predict_logits(x_a)

    def predict_probs(self, h_b: np.ndarray, *, use_tau: bool = True) -> np.ndarray:
        lg = self.predict_logits(h_b)
        if use_tau:
            lg = lg - self.tau_g_logit
        return (1.0 / (1.0 + np.exp(-np.clip(self.gate_temp * lg, -30.0, 30.0)))).astype(np.float32)

    def calibrate_threshold_zero_fact(
        self,
        s_a_val: np.ndarray,
        s_b_val: np.ndarray,
        qa_mask_val: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Zero-fact affine threshold calibration on held-out `CAL_ALIGN` logits."""
        sa = np.asarray(s_a_val, dtype=np.float64).reshape(-1)
        sb = np.asarray(s_b_val, dtype=np.float64).reshape(-1)
        if len(sa) >= 4 and float(np.std(sa)) > 1e-6:
            slope, intercept = np.polyfit(sa, sb, 1)
            slope_c = max(0.25, float(slope))
            tau_aff = float(slope_c * float(getattr(self.src_gate, "tau_g_logit", 0.0)) + float(intercept))
        else:
            slope_c, intercept = 1.0, 0.0
            tau_aff = float(getattr(self.src_gate, "tau_g_logit", 0.0))
        qa_shift = 0.0
        if qa_mask_val is not None:
            qm = np.asarray(qa_mask_val, dtype=bool).reshape(-1)
            if int(qm.sum()) >= 2:
                qa_shift = float(np.mean(sb[qm] - sa[qm]))
        self.tau_g_logit = tau_aff
        return {
            "slope": round(float(slope_c), 4),
            "intercept": round(float(intercept), 4),
            "qa_shift": round(float(qa_shift), 4),
            "tau_raw": round(float(getattr(self.src_gate, "tau_g_logit", 0.0)), 4),
            "tau_calibrated": round(float(tau_aff), 4),
        }

    def score_hidden_tensor(
        self,
        h_b: torch.Tensor,
        *,
        temp: Optional[float] = None,
        use_tau: bool = True,
        content_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dk = str(h_b.device)
        if dk not in self._t_cache:
            self._t_cache[dk] = (
                torch.from_numpy(self.alignment.mu_b.astype(np.float32)).to(h_b.device),
                torch.from_numpy(self.alignment.mu_a.astype(np.float32)).to(h_b.device),
                torch.from_numpy(self.alignment.T_in.astype(np.float32)).to(h_b.device),
            )
        mu_b, mu_a, T_in = self._t_cache[dk]
        h_a_hat = torch.matmul(h_b.float() - mu_b, T_in.T) + mu_a
        return self.src_gate.score_hidden_tensor(
            h_a_hat,
            temp=self.gate_temp if temp is None else temp,
            use_tau=use_tau,
            content_mask=content_mask,
        )


def transfer_key_bank(
    K_train_a: np.ndarray,
    abtt_mean_a: np.ndarray,
    abtt_pcs_a: np.ndarray,
    alignment_lkey: LayerAlignment,
) -> Dict[str, Any]:
    """Return a scorer mapping Target B `l_key` queries (`pos >= 1`) into Source A's ABTT + K_train space."""
    # Pre-normalize source K_train after applying source ABTT-k
    ka = np.asarray(K_train_a, dtype=np.float32)  # (N_ent, d_A)
    mu_ab = np.asarray(abtt_mean_a, dtype=np.float32)
    pcs = np.asarray(abtt_pcs_a, dtype=np.float32)  # (k, d_A)

    def _abtt(x: np.ndarray) -> np.ndarray:
        xc = x - mu_ab
        if pcs.size > 0:
            xc = xc - (xc @ pcs.T) @ pcs
        nrm = np.maximum(np.linalg.norm(xc, axis=-1, keepdims=True), 1e-8)
        return xc / nrm

    ka_norm = _abtt(ka)

    def score_queries_b(Q_b: np.ndarray) -> np.ndarray:
        qa_hat = alignment_lkey.map_b_to_a(np.asarray(Q_b, dtype=np.float32))
        qa_norm = _abtt(qa_hat)
        return (qa_norm @ ka_norm.T).max(axis=-1).astype(np.float32)

    return {
        "n_keys": int(ka.shape[0]),
        "d_a": int(ka.shape[1]),
        "d_b": int(alignment_lkey.T_in.shape[1]),
        "score_queries_b": score_queries_b,
        "k_norm_a": ka_norm,
    }


def make_random_rotation_alignment(
    alignments: Dict[int, LayerAlignment],
    *,
    seed: int = 1234,
) -> Dict[int, LayerAlignment]:
    """Norm-matched random orthogonal negative control for Stage 2B."""
    rng = np.random.default_rng(int(seed))
    out: Dict[int, LayerAlignment] = {}
    for li, al in alignments.items():
        d_a = int(al.T_in.shape[0])
        d_b = int(al.T_in.shape[1])
        d_max, d_min = max(d_a, d_b), min(d_a, d_b)
        G = rng.normal(size=(d_max, d_min))
        Q, _ = np.linalg.qr(G, mode="reduced")
        # Match Frobenius norms of fitted T_in and T_out exactly
        if d_b >= d_a:
            R_out = Q  # (d_B, d_A)
        else:
            R_out = Q.T  # (d_B, d_A)
        R_in = R_out.T
        scale_out = float(np.linalg.norm(al.T_out) / max(1e-8, float(np.linalg.norm(R_out))))
        scale_in = float(np.linalg.norm(al.T_in) / max(1e-8, float(np.linalg.norm(R_in))))
        out[li] = LayerAlignment(
            src_layer=al.src_layer,
            tgt_layer=al.tgt_layer,
            method="random_rotation",
            mu_a=al.mu_a.copy(),
            mu_b=al.mu_b.copy(),
            T_in=(R_in * scale_in).astype(np.float32),
            T_out=(R_out * scale_out).astype(np.float32),
            val_r2_in=0.0,
            val_r2_out=0.0,
            metadata={"seed": int(seed), "matched_fro_from": al.method},
        )
    return out


# ---------------------------------------------------------------------------
# 8. Cross-Tokenizer Multi-Word-Boundary `CAL_ALIGN` & Woodbury `logit_proj`
# ---------------------------------------------------------------------------

_RICH_PROSE_SUBJECTS: Tuple[str, ...] = (
    "coastal lighthouse", "mountain glacier", "copper wire", "solar panel", "wooden violin",
    "ceramic teapot", "steam turbine", "cotton fabric", "iron anchor", "granite bridge",
    "silver compass", "glass prism", "bronze bell", "marble fountain", "bamboo flute",
    "leather satchel", "quartz clock", "velvet curtain", "steel girder", "oak barrel",
    "coral reef", "pine forest", "desert dune", "river delta", "arctic tundra",
    "meadow stream", "volcanic crater", "limestone cavern", "tidal marsh", "alpine valley",
    "cargo vessel", "passenger train", "biplane wing", "bicycle chain", "harbor crane",
    "windmill blade", "waterwheel axle", "telescope lens", "microscope slide", "barometer tube",
    "botanical garden", "municipal library", "observatory dome", "pottery kiln", "textile loom",
    "bakery oven", "printing press", "greenhouse roof", "stone viaduct", "canal lock",
)
_RICH_PROSE_VERBS: Tuple[str, ...] = (
    "requires regular inspection during winter storms because moisture gradually weakens",
    "operates efficiently under moderate pressure whenever engineers calibrate",
    "reflects incoming daylight at shallow angles across neighboring valleys near",
    "accumulates fine mineral sediment over several decades along",
    "transfers mechanical torque smoothly through lubricated bearings connected to",
    "maintains steady thermal equilibrium despite abrupt seasonal shifts surrounding",
    "produces resonant acoustic harmonics when musicians carefully adjust",
    "absorbs excess atmospheric humidity before morning winds sweep across",
)
_RICH_PROSE_OBJECTS: Tuple[str, ...] = (
    "the outer structural joints and surrounding timber supports.",
    "the internal brass valves and secondary pressure gauges.",
    "the narrow cobblestone pathways beneath the northern ridge.",
    "the shallow freshwater channels feeding the lowland basin.",
    "the central drive shaft and counterweighted flywheel assembly.",
    "the insulated masonry walls overlooking the coastal plain.",
    "the tensioned wire strings inside the resonant wooden chamber.",
    "the sheltered orchard terraces beyond the stone embankment.",
)
_RICH_QA_RELS: Tuple[str, ...] = (
    "boiling point", "melting point", "chemical formula", "primary material", "average density",
    "typical color", "standard unit", "main habitat", "native climate", "primary function",
    "creator", "inventor", "architect", "designer", "composer", "painter", "sculptor",
    "chief city", "official currency", "spoken dialect", "governing body", "founding era",
    "parent company", "main headquarters", "industry sector", "artistic style", "musical key",
    "literary form", "historical epoch", "geographic region", "river basin", "mountain range",
)
_RICH_QA_ENTS: Tuple[str, ...] = (
    "pure ethanol", "liquid nitrogen", "table salt", "quartz crystal", "copper wire",
    "oak timber", "sea water", "dry ice", "iron ore", "pine resin",
    "honey bee", "snowy owl", "red fox", "gray whale", "river otter",
    "maple tree", "wheat stalk", "apple blossom", "fern frond", "cactus spine",
    "Alderbrook Bridge", "Bramblewood Mill", "Cindervale Observatory", "Duskwater Harbor",
    "Elmcrest Conservatory", "Frosthaven Lighthouse", "Glimmerstone Hall", "Hearthfield Press",
    "Ironbark Foundry", "Juniper Bay Chronicle", "Kestrel Ridge Quartet", "Larkspur Almanac",
    "Mossgrove Symphony", "Northwind Gazette", "Oakhaven Guild", "Pebblebrook Opera",
    "Quarryhill Academy", "Redfern Tapestry", "Silverpine Sonata", "Thornwall Pavilion",
    "Umberlake Folio", "Valecrest Institute", "Willowmere Concerto", "Yarrowfield Treatise",
    "Clara Vance", "Henrik Lindholm", "Maren Solberg", "Tomasz Kowalczyk", "Nadia Benali",
    "Kenji Takahashi", "Beatriz Morales", "Dorian Fletcher", "Freya Lindqvist", "Gideon Mercer",
)
_RICH_QA_FRAMES: Tuple[str, ...] = (
    "What is the {rel} of {ent}?",
    "Tell me the {rel} of {ent}.",
    "State the {rel} of {ent}.",
    "Identify the {rel} of {ent}.",
    "For {ent}, identify the {rel}.",
    "Give {ent}'s {rel}.",
    "Tell me {ent}'s {rel}.",
    "Under which {rel} is {ent} classified?",
)


def build_cal_align_passages(
    bench: Dict[str, Any],
    snapshot: Dict[str, Any],
    *,
    n_prose: int = 120,
    n_qa: int = 440,
    val_frac: float = 0.20,
    seed: int = 7,
) -> Tuple[List[str], List[bool], List[str], List[bool], Dict[str, Any]]:
    """Build balanced, passage-grouped prose + generic `wrap_qa` `CAL_ALIGN` with zero Wikidata leakage."""
    from .benchmarks import wrap_qa

    ents, _vals = _collect_forbidden_terms(snapshot)
    eval_grams = _strip_eval_ngrams(bench, n=5)

    def _is_clean(txt: str) -> bool:
        tl = txt.lower()
        for e in ents:
            if len(e) >= 5 and re.search(rf"\b{re.escape(e)}\b", tl):
                return False
        ws = re.findall(r"[a-z0-9]+", tl)
        for i in range(max(0, len(ws) - 4)):
            if tuple(ws[i : i + 5]) in eval_grams:
                return False
        return True

    prose_pool: List[str] = []
    seen: set[str] = set()
    for p in bench.get("L_cal", []) or []:
        ps = str(p).strip()
        if ps and ps not in seen and _is_clean(ps):
            seen.add(ps)
            prose_pool.append(ps)
    i = 0
    while len(prose_pool) < int(n_prose) + len(bench.get("L_cal", []) or []) and i < int(n_prose) * 4:
        s1 = _RICH_PROSE_SUBJECTS[i % len(_RICH_PROSE_SUBJECTS)]
        s2 = _RICH_PROSE_SUBJECTS[(i * 7 + 3) % len(_RICH_PROSE_SUBJECTS)]
        v = _RICH_PROSE_VERBS[(i * 3 + 1) % len(_RICH_PROSE_VERBS)]
        o = _RICH_PROSE_OBJECTS[(i * 5 + 2) % len(_RICH_PROSE_OBJECTS)]
        cand = f"The {s1} {v} {o} Meanwhile, a nearby {s2} remains stable in dry weather."
        i += 1
        if cand not in seen and _is_clean(cand):
            seen.add(cand)
            prose_pool.append(cand)
    prose_pool = prose_pool[: max(len(bench.get("L_cal", []) or []), int(n_prose))]

    qa_pool: List[str] = []
    for it in bench.get("F_cal", []) or []:
        pr = str(getattr(it, "prompt", "")).strip()
        if pr and pr not in seen and _is_clean(pr):
            seen.add(pr)
            qa_pool.append(pr)
    i = 0
    target_qa = max(len(qa_pool), int(n_qa))
    while len(qa_pool) < target_qa and i < int(n_qa) * 4:
        r = _RICH_QA_RELS[i % len(_RICH_QA_RELS)]
        e = _RICH_QA_ENTS[(i * 13 + 7) % len(_RICH_QA_ENTS)]
        f = _RICH_QA_FRAMES[(i * 3 + 1) % len(_RICH_QA_FRAMES)]
        cand = wrap_qa(f.format(rel=r, ent=e))
        i += 1
        if cand not in seen and _is_clean(cand):
            seen.add(cand)
            qa_pool.append(cand)
    qa_pool = qa_pool[: max(4, int(n_qa))]

    rng = np.random.default_rng(int(seed))
    idx_p = rng.permutation(len(prose_pool))
    idx_q = rng.permutation(len(qa_pool))
    n_vp = max(2, int(round(float(val_frac) * len(prose_pool))))
    n_vq = max(2, int(round(float(val_frac) * len(qa_pool))))

    fit_prose = [prose_pool[int(j)] for j in idx_p[n_vp:]]
    val_prose = [prose_pool[int(j)] for j in idx_p[:n_vp]]
    fit_qa = [qa_pool[int(j)] for j in idx_q[n_vq:]]
    val_qa = [qa_pool[int(j)] for j in idx_q[:n_vq]]

    fit_texts = fit_prose + fit_qa
    fit_is_qa = [False] * len(fit_prose) + [True] * len(fit_qa)
    val_texts = val_prose + val_qa
    val_is_qa = [False] * len(val_prose) + [True] * len(val_qa)

    audit = audit_alignment_disjointness(fit_texts + val_texts, snapshot, bench)
    audit["n_fit_passages"] = len(fit_texts)
    audit["n_val_passages"] = len(val_texts)
    audit["n_fit_prose"] = len(fit_prose)
    audit["n_fit_qa"] = len(fit_qa)
    assert audit["all_clean"], f"CAL_ALIGN leakage detected: {audit}"
    return fit_texts, fit_is_qa, val_texts, val_is_qa, audit


def collect_word_boundary_activations(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    is_qa_list: Sequence[bool],
    layers: Sequence[int],
    *,
    max_pos_per_prose: int = 14,
    batch_size: int = 24,
    max_len: int = 160,
    capture_mlp_u_layer: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract word-boundary aligned pre-norm residuals keyed by `(text_idx, rstripped_char_end)`.

    Strictly excludes pos-0 attention sinks (`pos >= 1`) and handles arbitrary tokenizers
    (`Qwen2.5`, `Llama-3.2`, `SmolLM2`) via `offset_mapping` with a clean last-token fallback.
    """
    from .sidecar import get_final_norm_module

    all_layers = get_transformer_layers(model)
    layers_sorted = sorted({int(li) for li in layers})
    dev = get_model_device(model)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    recs: List[Tuple[int, List[int], List[int], List[int], bool]] = []
    for ti, (txt, is_qa) in enumerate(zip(texts, is_qa_list)):
        enc = None
        if getattr(tokenizer, "is_fast", False):
            try:
                enc = tokenizer(txt, return_offsets_mapping=True, add_special_tokens=True, truncation=True, max_length=max_len)
            except Exception:
                enc = None
        if enc is not None and "offset_mapping" in enc:
            ids = list(enc["input_ids"])
            offs = list(enc["offset_mapping"])
            if len(ids) < 2:
                continue
            if is_qa:
                pos_cands = [len(ids) - 1]
                if len(ids) > 6:
                    pos_cands.extend([len(ids) // 2, len(ids) - 3])
                pos_list = sorted({p for p in pos_cands if 1 <= p < len(ids)})
            else:
                w_ends = [
                    i for i in range(1, len(ids))
                    if offs[i][1] > offs[i][0]
                    and (i == len(ids) - 1 or txt[offs[i][1] : offs[i][1] + 1] in (" ", ".", ",", ";", "?", "!"))
                ]
                if not w_ends:
                    w_ends = [len(ids) - 1]
                if len(w_ends) > int(max_pos_per_prose):
                    # Snap evenly spaced char targets to nearest word end so different tokenizers match >95%!
                    n_chars = max(1, len(txt))
                    targets = np.linspace(0.08 * n_chars, n_chars, int(max_pos_per_prose))
                    chosen: List[int] = []
                    for tc in targets:
                        best_i = min(w_ends, key=lambda idx: abs(int(offs[idx][1]) - float(tc)))
                        if best_i not in chosen:
                            chosen.append(best_i)
                    w_ends = sorted(chosen)
                pos_list = sorted(set(w_ends))
            # Match rstripped character end so leading/trailing whitespace differences across tokenizers align cleanly!
            cends: List[int] = []
            dedup_pos: List[int] = []
            seen_ce: set[int] = set()
            for p in pos_list:
                raw_end = int(offs[p][1])
                ce = len(txt[:raw_end].rstrip()) if p < len(ids) - 1 else len(txt.rstrip())
                if ce > 0 and ce not in seen_ce:
                    seen_ce.add(ce)
                    cends.append(ce)
                    dedup_pos.append(p)
            if not dedup_pos:
                dedup_pos = [len(ids) - 1]
                cends = [len(txt.rstrip())]
            recs.append((ti, ids, cends, dedup_pos, bool(is_qa)))
        else:
            ids = tokenizer.encode(txt, add_special_tokens=True)
            if len(ids) > max_len:
                ids = ids[-max_len:]
            if len(ids) < 2:
                continue
            recs.append((ti, ids, [len(txt.rstrip())], [len(ids) - 1], bool(is_qa)))

    buf: Dict[int, List[np.ndarray]] = {li: [] for li in layers_sorted}
    u_buf: List[np.ndarray] = []
    keys: List[Tuple[int, int]] = []
    is_qa_last: List[bool] = []
    fin_sq = 0.0
    fin_cnt = 0
    cur_pos: List[List[int]] = []
    handles: List[Any] = []

    def _make_pre_hk(li_i: int) -> Callable[..., None]:
        def _hk(_m: Any, args: Tuple[Any, ...]) -> None:
            h = args[0].detach().float()
            for bi, plist in enumerate(cur_pos):
                for p in plist:
                    buf[li_i].append(h[bi, p, :].cpu().numpy())

        return _hk

    def _u_hk(_m: Any, args: Tuple[Any, ...]) -> None:
        u = args[0].detach().float()
        for bi, plist in enumerate(cur_pos):
            for p in plist:
                u_buf.append(u[bi, p, :].cpu().numpy())

    def _fin_hk(_m: Any, args: Tuple[Any, ...]) -> None:
        nonlocal fin_sq, fin_cnt
        h = args[0].detach().float()
        for bi, plist in enumerate(cur_pos):
            for p in plist:
                vec = h[bi, p, :]
                fin_sq += float((vec * vec).mean().item())
                fin_cnt += 1

    norm_mod, _nw, _eps = get_final_norm_module(model)
    for li in layers_sorted:
        handles.append(_get_pre_norm_hook_module(all_layers[li]).register_forward_pre_hook(_make_pre_hk(li)))
    if capture_mlp_u_layer is not None:
        handles.append(all_layers[int(capture_mlp_u_layer)].mlp.register_forward_pre_hook(_u_hk))
    handles.append(norm_mod.register_forward_pre_hook(_fin_hk))

    try:
        with torch.no_grad():
            bs = max(1, int(batch_size))
            for st in range(0, len(recs), bs):
                batch = recs[st : st + bs]
                ml = max(len(r[1]) for r in batch)
                in_ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
                amask = torch.zeros((len(batch), ml), dtype=torch.long)
                cur_pos = []
                for bi, (ti, ids, cends, plist, iqa) in enumerate(batch):
                    in_ids[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                    amask[bi, : len(ids)] = 1
                    cur_pos.append(plist)
                    for j, ce in enumerate(cends):
                        keys.append((int(ti), int(ce)))
                        is_qa_last.append(bool(iqa and j == len(cends) - 1))
                try:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                except TypeError:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
    finally:
        for h in handles:
            h.remove()

    res: Dict[str, Any] = {
        "h_pre": {li: np.stack(buf[li], axis=0).astype(np.float32) for li in layers_sorted},
        "keys": keys,
        "is_qa_last": np.asarray(is_qa_last, dtype=bool),
        "rms_fin": max(1e-3, math.sqrt(fin_sq / max(1, fin_cnt))),
    }
    if capture_mlp_u_layer is not None:
        res["mlp_u_key"] = np.stack(u_buf, axis=0).astype(np.float32)
    return res


def intersect_aligned_activations(
    acts_a: Dict[str, Any],
    acts_b: Dict[str, Any],
    *,
    min_common: int = 8,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray], np.ndarray, int]:
    """Intersect word-boundary activation rows strictly by shared `(text_idx, char_end)` keys."""
    keys_a = list(acts_a["keys"])
    keys_b = list(acts_b["keys"])
    pos_b = {k: i for i, k in enumerate(keys_b)}
    idx_a: List[int] = []
    idx_b: List[int] = []
    for ia, k in enumerate(keys_a):
        ib = pos_b.get(k)
        if ib is not None:
            idx_a.append(ia)
            idx_b.append(ib)
    if len(idx_a) < int(min_common):
        raise ValueError(
            f"Too few common word-boundary keys across tokenizers: {len(idx_a)} (A={len(keys_a)}, B={len(keys_b)})."
        )
    ia_arr = np.asarray(idx_a, dtype=np.int64)
    ib_arr = np.asarray(idx_b, dtype=np.int64)
    ha = {int(li): arr[ia_arr] for li, arr in acts_a["h_pre"].items()}
    hb = {int(li): arr[ib_arr] for li, arr in acts_b["h_pre"].items()}
    qa_mask = np.asarray(acts_a["is_qa_last"], dtype=bool)[ia_arr]
    return ha, hb, qa_mask, int(len(idx_a))


def fit_unembedding_alignment(
    U_a_shared: np.ndarray,
    U_b_shared: np.ndarray,
    norm_a: np.ndarray,
    norm_b: np.ndarray,
    rms_fin_a: float,
    rms_fin_b: float,
    *,
    lam_rel: float = 0.002,
    max_vocab_rows: int = 16384,
) -> np.ndarray:
    """Global Ridge unembedding alignment `T_out: d_A -> d_B` matching `U_B T_out ≈ U_A`."""
    nv = U_a_shared.shape[0]
    if nv > max_vocab_rows:
        idx = np.linspace(0, nv - 1, int(max_vocab_rows), dtype=np.int64)
        UA = U_a_shared[idx].astype(np.float64)
        UB = U_b_shared[idx].astype(np.float64)
    else:
        UA = U_a_shared.astype(np.float64)
        UB = U_b_shared.astype(np.float64)
    UA = UA * (norm_a.astype(np.float64)[None, :] / max(1e-6, float(rms_fin_a)))
    UB = UB * (norm_b.astype(np.float64)[None, :] / max(1e-6, float(rms_fin_b)))
    G = UB.T @ UB
    lam = float(lam_rel) * max(1e-8, float(np.mean(np.diag(G))))
    T_out = np.linalg.solve(G + lam * np.eye(G.shape[0], dtype=np.float64), UB.T @ UA)
    return T_out.astype(np.float32)


def project_wdown_woodbury_logit(
    W_down_a_eff: np.ndarray,
    U_a_shared: np.ndarray,
    U_b_shared: np.ndarray,
    norm_a: np.ndarray,
    norm_b: np.ndarray,
    rms_fin_a: float,
    rms_fin_b: float,
    *,
    top_k: int = 128,
    alpha_bg: float = 0.005,
    lam_rel: float = 0.05,
    max_bg_vocab: int = 16384,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Exact Sherman-Morrison-Woodbury Top-K logit-matched unembedding projection (0 target facts!).

    For each column `w_a` of `W_down_a_eff` (shape `(d_A, d_cart)`), selects the Top-K shared-vocab
    tokens with largest `|(U_A' w_a)_v|` purely from Source A's weights and public embeddings,
    then solves `(alpha_bg * G_bg + lam * I + U_k^T U_k) w_b = alpha_bg * UB_bg^T (UA_bg w_a) + U_k^T l_k`
    in closed form via a `K x K` Woodbury system.
    """
    t0 = time.perf_counter()
    UA_all = (U_a_shared.astype(np.float32) * (norm_a.astype(np.float32)[None, :] / max(1e-6, float(rms_fin_a))))
    UB_all = (U_b_shared.astype(np.float32) * (norm_b.astype(np.float32)[None, :] / max(1e-6, float(rms_fin_b))))

    nv = UA_all.shape[0]
    k_eff = min(max(1, int(top_k)), nv)
    if nv > max_bg_vocab:
        idx_bg = np.linspace(0, nv - 1, int(max_bg_vocab), dtype=np.int64)
        UB_bg = UB_all[idx_bg].astype(np.float64)
        UA_bg = UA_all[idx_bg].astype(np.float64)
    else:
        UB_bg = UB_all.astype(np.float64)
        UA_bg = UA_all.astype(np.float64)

    G_bg = UB_bg.T @ UB_bg
    mean_diag = max(1e-8, float(np.mean(np.diag(G_bg))))
    G_base = float(alpha_bg) * G_bg + (float(lam_rel) * mean_diag) * np.eye(G_bg.shape[0], dtype=np.float64)
    G_inv = np.linalg.inv(G_base)
    RHS_bg_proj = float(alpha_bg) * (UB_bg.T @ UA_bg)  # (d_B, d_A)

    d_cart = int(W_down_a_eff.shape[1])
    d_b = int(UB_all.shape[1])
    W_out = np.zeros((d_b, d_cart), dtype=np.float32)
    eye_k = np.eye(k_eff, dtype=np.float64)

    for j in range(d_cart):
        w_a = W_down_a_eff[:, j].astype(np.float64)
        if float(np.linalg.norm(w_a)) <= 1e-12:
            continue
        l_a = UA_all @ w_a.astype(np.float32)
        if k_eff < nv:
            topk_idx = np.argpartition(np.abs(l_a), -k_eff)[-k_eff:]
        else:
            topk_idx = np.arange(nv, dtype=np.int64)
        U_k = UB_all[topk_idx].astype(np.float64)
        y_k = l_a[topk_idx].astype(np.float64)
        rhs = RHS_bg_proj @ w_a + U_k.T @ y_k
        v0 = G_inv @ rhs
        GU = G_inv @ U_k.T
        M = eye_k + U_k @ GU
        w_b = v0 - GU @ np.linalg.solve(M, U_k @ v0)
        W_out[:, j] = w_b.astype(np.float32)

    meta = {
        "method": "logit_proj_woodbury",
        "top_k": int(k_eff),
        "alpha_bg": float(alpha_bg),
        "lam_rel": float(lam_rel),
        "n_shared_vocab": int(nv),
        "n_bg_vocab": int(UB_bg.shape[0]),
        "norm_w_a": round(float(np.linalg.norm(W_down_a_eff)), 4),
        "norm_w_b": round(float(np.linalg.norm(W_out)), 4),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    return W_out, meta


def transfer_hybrid_sidecar(
    cart_a: Any,
    al_sem: LayerAlignment,
    *,
    T_out: Optional[np.ndarray] = None,
    W_down_b_eff: Optional[np.ndarray] = None,
    l2_sem_b: float = 1.0,
    rms_fin_b: float = 1.0,
    name_suffix: str = "transferred",
) -> Any:
    """Fold `(T_in, mu_a, mu_b)` into semantic slice, copy lexical slice identically, map `W_down`."""
    from .sidecar import UniversalHybridSidecar

    d_sem_a = int(cart_a.d_sem)
    d_lex = int(cart_a.d_lex)
    d_cart = int(cart_a.d_cart)
    d_sem_b = int(al_sem.T_in.shape[1])
    if W_down_b_eff is not None:
        d_out_b = int(W_down_b_eff.shape[0])
    elif T_out is not None:
        d_out_b = int(T_out.shape[0])
    else:
        raise ValueError("Provide either T_out or W_down_b_eff to transfer_hybrid_sidecar.")

    in_scale_b = 0.6 / max(1e-6, float(l2_sem_b))
    out_scale_b = max(0.5, 0.25 * float(rms_fin_b))
    mod_b = UniversalHybridSidecar(
        d_sem=d_sem_b,
        d_lex=d_lex,
        d_out=d_out_b,
        d_cart=d_cart,
        l_pre=int(al_sem.tgt_layer),
        d_pref=int(cart_a.d_pref),
        d_tail=int(cart_a.d_tail),
        in_scale_sem=in_scale_b,
        lex_scale=float(cart_a.lex_scale.item()),
        out_scale=out_scale_b,
        pure_residual=bool(cart_a.pure_residual),
        name=f"{cart_a.name}_{name_suffix}",
        metadata={
            **copy.deepcopy(cart_a.metadata),
            "transferred_from_model": cart_a.metadata.get("model_id", "unknown"),
            "transfer_l_pre_src": int(al_sem.src_layer),
            "transfer_l_pre_tgt": int(al_sem.tgt_layer),
            "transfer_method": str(name_suffix),
        },
    )

    s_in_a = float(cart_a.in_scale_sem.item())
    s_out_a = float(cart_a.out_scale.item())
    mu_a = torch.from_numpy(al_sem.mu_a.astype(np.float32))
    mu_b = torch.from_numpy(al_sem.mu_b.astype(np.float32))
    T_in = torch.from_numpy(al_sem.T_in.astype(np.float32))
    shift = mu_a - T_in @ mu_b

    with torch.no_grad():
        Wg_s = cart_a.W_gate[:, :d_sem_a].detach().float().cpu() * s_in_a
        Wu_s = cart_a.W_up[:, :d_sem_a].detach().float().cpu() * s_in_a
        mod_b.W_gate[:, :d_sem_b].copy_((Wg_s @ T_in) / in_scale_b)
        mod_b.W_gate[:, d_sem_b:].copy_(cart_a.W_gate[:, d_sem_a:].detach().float().cpu())
        mod_b.b_gate.copy_(cart_a.b_gate.detach().float().cpu() + Wg_s @ shift)

        mod_b.W_up[:, :d_sem_b].copy_((Wu_s @ T_in) / in_scale_b)
        mod_b.W_up[:, d_sem_b:].copy_(cart_a.W_up[:, d_sem_a:].detach().float().cpu())
        mod_b.b_up.copy_(cart_a.b_up.detach().float().cpu() + Wu_s @ shift)

        if W_down_b_eff is not None:
            wd_eff = torch.from_numpy(np.asarray(W_down_b_eff, dtype=np.float32))
        else:
            assert T_out is not None
            wd_eff = torch.from_numpy(np.asarray(T_out, dtype=np.float32)) @ (cart_a.W_down.detach().float().cpu() * s_out_a)
        mod_b.W_down.copy_(wd_eff / out_scale_b)
    return mod_b
