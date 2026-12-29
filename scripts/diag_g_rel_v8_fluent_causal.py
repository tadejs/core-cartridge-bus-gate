#!/usr/bin/env python3
"""Stage 2b fast cached diagnostic (v8): Fluent-LLM strictly causal per-token Ingress Gate.

Fixes the 4 failure modes observed in task-899 (`causal_win12` vs `mean_content`):
  1. Single-pass length-sorted raw hidden-state extraction at `layer_pre` (float16 on CPU)
     so every pooling/calibration/tau variant runs in seconds with ZERO redundant forward passes.
  2. Multi-context leak-free CAL views (wrapped + bare unwrapped + `l_cal`-prefixed fluent)
     aligned by `(rel, template_id)` for honest LOTO CV.
  3. Background prose negatives (`"__prose__"`, K=1 and K=4 k-means clusters) strictly from
     `ds["l_cal_texts"]` and calibration prefix-end tokens (before the query starts).
  4. Multi-scale strictly causal pooling (`ms_10_16`, `ms_8_12_16`, `ms_cat_8_16`, `ema_ms`)
     and leak-free LOTO CV threshold rules (`LOTO95`, `LOTO90`, `LOTO_Youden`).
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ccbg.bus_controller import _find_content_span, _fit_slda_params, _select_realworld_mid_band, _slda_raw_margin
from ccbg.env import get_model_device, get_transformer_layers, load_model_and_tokenizer
from ccbg.realworld_benchmarks import (
    DEFAULT_COUNTERFACT_PATH,
    audit_realworld_disjointness,
    load_counterfact_benchmark,
)
from run_exp18_counterfact_mquake import _safe_auroc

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


def _strip_qa_wrapper(prompt: str) -> str:
    s = prompt
    if s.startswith("Question:"):
        s = s[len("Question:") :].lstrip()
    if s.endswith("\nAnswer:"):
        s = s[: -len("\nAnswer:")].rstrip()
    return s


def _make_lcal_prefix_snippets(l_cal_texts: Sequence[str], max_snippets: int = 24) -> List[str]:
    """Build deterministic 12-16 word prefix snippets ending with '. ' strictly from `l_cal_texts`."""
    snippets: List[str] = []
    seen: set[str] = set()
    for txt in l_cal_texts:
        clean = re.sub(r"\s+", " ", str(txt).strip())
        words = clean.split(" ")
        if len(words) < 10:
            continue
        take = min(14, max(12, len(words)))
        if len(words) < take:
            take = len(words)
        # Prefer ending cleanly at a sentence boundary inside [10..18] words if present
        cand = None
        for end_w in range(min(18, len(words)), 9, -1):
            w_end = words[end_w - 1]
            if w_end.endswith((".", "!", "?")):
                cand = " ".join(words[:end_w]).strip() + " "
                break
        if cand is None:
            core = " ".join(words[:take]).rstrip(" ,;:-.")
            cand = core + ". "
        if cand not in seen:
            seen.add(cand)
            snippets.append(cand)
        if len(snippets) >= max_snippets:
            break
    if not snippets:
        snippets = ["Here is a brief note from the background text. "]
    return snippets


@torch.no_grad()
def extract_raw_layer_states(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_idx: int,
    *,
    batch_size: int = 16,
) -> Tuple[List[np.ndarray], List[List[int]]]:
    """Single-pass length-sorted extraction of raw (T_i, d) float16 states at `layer_idx`."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    n_tot = len(seqs)
    order = sorted(range(n_tot), key=lambda i: len(seqs[i]))
    states: List[Optional[np.ndarray]] = [None] * n_tot

    t0 = time.time()
    bs = max(1, int(batch_size))
    for st in range(0, n_tot, bs):
        idxs = order[st : st + bs]
        batch = [seqs[i] for i in idxs]
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(batch), mlen), dtype=torch.long)
        lens: List[int] = []
        for bi, s in enumerate(batch):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
            lens.append(len(s))

        cap: Dict[str, torch.Tensor] = {}

        def _hk(_m: Any, _i: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            cap["h"] = t.detach()

        h = layers[int(layer_idx)].register_forward_hook(_hk)
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
        except TypeError:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
        finally:
            h.remove()

        arr = cap["h"].float().cpu().numpy()
        for bi, orig_i in enumerate(idxs):
            slen = lens[bi]
            states[orig_i] = arr[bi, :slen, :].astype(np.float16, copy=True)

        if ((st // bs) % 25 == 0) or (st + bs >= n_tot):
            print(f"    [extract L{layer_idx}] {min(st + bs, n_tot)}/{n_tot} ({time.time() - t0:.1f}s)", flush=True)

    out_states: List[np.ndarray] = []
    for s in states:
        assert s is not None
        out_states.append(s)
    return out_states, seqs


# ---------------------------------------------------------------------------
# Pure-NumPy causal pooling helpers (exact match to ccbg/bus_controller.py)
# ---------------------------------------------------------------------------

def pool_causal_window_all_t(H: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal sliding-window mean over `[max(0, t-w+1) .. t]` (exact PyTorch parity)."""
    hf = np.asarray(H, dtype=np.float32)
    t_len = hf.shape[0]
    win = max(1, int(w))
    if win == 1 or t_len <= 1:
        return hf.copy()
    csum = np.cumsum(hf, axis=0, dtype=np.float64)
    if t_len > win:
        shifted = np.zeros_like(csum)
        shifted[win:, :] = csum[:-win, :]
        win_sum = csum - shifted
    else:
        win_sum = csum
    counts = np.minimum(np.arange(1, t_len + 1, dtype=np.float64), float(win))[:, None]
    return (win_sum / counts).astype(np.float32)


def pool_causal_ema_all_t(H: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly causal O(1)-state EMA: `m_0 = h_0`, `m_t = alpha * h_t + (1 - alpha) * m_{t-1}`."""
    hf = np.asarray(H, dtype=np.float32)
    t_len = hf.shape[0]
    a = float(min(1.0, max(1e-4, alpha)))
    one_m = 1.0 - a
    if t_len <= 1 or a >= 1.0:
        return hf.copy()
    out = np.empty_like(hf, dtype=np.float32)
    m = hf[0].astype(np.float64)
    out[0] = m.astype(np.float32)
    for ti in range(1, t_len):
        m = a * hf[ti].astype(np.float64) + one_m * m
        out[ti] = m.astype(np.float32)
    return out


def pool_mean_content_vec(H: np.ndarray, tok: Any, prompt: str, ids: Sequence[int]) -> np.ndarray:
    hf = np.asarray(H, dtype=np.float32)
    c0, c1 = _find_content_span(tok, prompt, ids)
    sub = hf[c0:c1] if (0 <= c0 < c1 <= hf.shape[0]) else hf
    return sub.mean(axis=0).astype(np.float32)


def _deterministic_kmeans_labels(X: np.ndarray, k: int, seed: int = 42, n_iter: int = 15) -> np.ndarray:
    """Lightweight deterministic k-means on L2-normalized rows (no sklearn dependency overhead)."""
    n = X.shape[0]
    if k <= 1 or n <= k:
        return np.zeros(n, dtype=np.int32)
    xf = np.asarray(X, dtype=np.float32)
    xn = xf / np.maximum(np.linalg.norm(xf, axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(seed)
    # k-means++ style deterministic seeding
    chosen = [int(rng.integers(0, n))]
    for _ in range(1, k):
        sims = xn @ xn[chosen].T
        dist = 1.0 - sims.max(axis=1)
        dist = np.maximum(dist, 0.0)
        probs = dist / max(float(dist.sum()), 1e-12)
        if not np.isfinite(probs).all() or probs.sum() <= 0:
            nxt = int(rng.integers(0, n))
        else:
            nxt = int(rng.choice(n, p=probs))
        chosen.append(nxt)
    centers = xn[chosen].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        sims = xn @ centers.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                c = xn[mask].mean(axis=0)
                centers[ci] = c / max(float(np.linalg.norm(c)), 1e-8)
    return labels


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))).astype(np.float32)


def _prefix_len_tokens(tok: Any, prefix: str, full_ids: Sequence[int]) -> int:
    pref_ids = tok.encode(prefix.rstrip(), add_special_tokens=True)
    return max(1, min(len(pref_ids), len(full_ids) - 2))


# ---------------------------------------------------------------------------
# Pooling spec abstraction
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PoolingSpec:
    name: str
    kind: str  # "mean_content", "window", "ema", "ms_window_shared", "ms_window_cat", "ms_ema_shared"
    params: Tuple[Any, ...]


POOLING_SPECS: Tuple[PoolingSpec, ...] = (
    PoolingSpec("mean_content", "mean_content", ()),
    PoolingSpec("causal_win12", "window", (12,)),
    PoolingSpec("causal_win14", "window", (14,)),
    PoolingSpec("causal_win16", "window", (16,)),
    PoolingSpec("causal_ms_10_16", "ms_window_shared", (10, 16)),
    PoolingSpec("causal_ms_8_12_16", "ms_window_shared", (8, 12, 16)),
    PoolingSpec("causal_ms_cat_8_16", "ms_window_cat", (8, 16)),
    PoolingSpec("causal_ema_ms", "ms_ema_shared", (0.25, 0.12)),
)


class _PoolCache:
    """Lazily pools raw `(T, d)` states for a single PoolingSpec with minimal memory."""

    def __init__(
        self,
        spec: PoolingSpec,
        raw_states: List[np.ndarray],
        prompts: Sequence[str],
        seqs: List[List[int]],
        tok: Any,
        p2i: Dict[str, int],
    ) -> None:
        self.spec = spec
        self.raw_states = raw_states
        self.prompts = prompts
        self.seqs = seqs
        self.tok = tok
        self.p2i = p2i
        self._seq_cache: Dict[int, List[np.ndarray]] = {}
        self._mc_cache: Dict[int, np.ndarray] = {}

    def _get_scale_seqs(self, idx: int) -> List[np.ndarray]:
        if idx in self._seq_cache:
            return self._seq_cache[idx]
        H = self.raw_states[idx]
        k = self.spec.kind
        if k == "window":
            res = [pool_causal_window_all_t(H, int(self.spec.params[0]))]
        elif k == "ema":
            res = [pool_causal_ema_all_t(H, float(self.spec.params[0]))]
        elif k == "ms_window_shared":
            res = [pool_causal_window_all_t(H, int(w)) for w in self.spec.params]
        elif k == "ms_window_cat":
            parts = [pool_causal_window_all_t(H, int(w)) for w in self.spec.params]
            res = [np.concatenate(parts, axis=-1).astype(np.float32)]
        elif k == "ms_ema_shared":
            res = [pool_causal_ema_all_t(H, float(a)) for a in self.spec.params]
        elif k == "mean_content":
            res = []
        else:
            raise ValueError(f"Unknown pooling kind: {k}")
        self._seq_cache[idx] = res
        return res

    def is_shared_ms(self) -> bool:
        return self.spec.kind in ("ms_window_shared", "ms_ema_shared")

    def n_scales(self) -> int:
        if self.is_shared_ms():
            return len(self.spec.params)
        return 1

    def vec_at(self, prompt: str, t_idx: int) -> List[np.ndarray]:
        """Return list of scale vectors (len 1 except shared multi-scale) at token `t_idx`."""
        idx = self.p2i[prompt]
        if self.spec.kind == "mean_content":
            if t_idx == -1 or t_idx == len(self.seqs[idx]) - 1:
                if idx not in self._mc_cache:
                    self._mc_cache[idx] = pool_mean_content_vec(
                        self.raw_states[idx], self.tok, self.prompts[idx], self.seqs[idx]
                    )
                return [self._mc_cache[idx]]
            # Strictly causal prefix mean up to t_idx for background prose samples
            t_eff = max(0, min(t_idx, self.raw_states[idx].shape[0] - 1))
            return [self.raw_states[idx][: t_eff + 1].astype(np.float32).mean(axis=0)]
        s_list = self._get_scale_seqs(idx)
        t_eff = (s_list[0].shape[0] - 1) if t_idx == -1 else max(0, min(t_idx, s_list[0].shape[0] - 1))
        return [arr[t_eff] for arr in s_list]

    def end_matrix(self, prompts: Sequence[str]) -> List[np.ndarray]:
        """Return list of length `n_scales`, each `(len(prompts), d_eff)` at final token."""
        ns = self.n_scales()
        buckets: List[List[np.ndarray]] = [[] for _ in range(ns)]
        for p in prompts:
            vs = self.vec_at(p, -1)
            for si in range(ns):
                buckets[si].append(vs[si])
        return [np.stack(b, axis=0).astype(np.float32) for b in buckets]

    def prefix_matrices(self, prompts: Sequence[str], prefixes: Sequence[str]) -> List[List[np.ndarray]]:
        """Return per-prompt list of `(n_pref, d_eff)` matrices for each scale (first dim: prompt)."""
        out: List[List[np.ndarray]] = []
        for p, pref in zip(prompts, prefixes):
            idx = self.p2i[p]
            n_pref = _prefix_len_tokens(self.tok, pref, self.seqs[idx])
            if self.spec.kind == "mean_content":
                H = self.raw_states[idx].astype(np.float32)
                cs = np.cumsum(H[:n_pref], axis=0, dtype=np.float64)
                cnt = np.arange(1, n_pref + 1, dtype=np.float64)[:, None]
                out.append([(cs / cnt).astype(np.float32)])
            else:
                s_list = self._get_scale_seqs(idx)
                out.append([arr[:n_pref] for arr in s_list])
        return out


# ---------------------------------------------------------------------------
# Leak-free multi-context + prose calibration builder
# ---------------------------------------------------------------------------

def build_cal_views(ds: Dict[str, Any], tok: Any) -> Dict[str, Any]:
    """Build strictly leak-free wrapped / bare / l_cal-prefixed views and prose positions."""
    l_cal_texts = list(ds["l_cal_texts"])
    snippets = _make_lcal_prefix_snippets(l_cal_texts, max_snippets=24)

    def _expand(prompts: Sequence[str], rels: Sequence[str], tids: Sequence[int], seed_off: int) -> Dict[str, Any]:
        groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for i, (r, t) in enumerate(zip(rels, tids)):
            groups[(str(r), int(t))].append(i)

        wrapped: List[Tuple[str, str, int]] = []
        bare: List[Tuple[str, str, int]] = []
        prefixed: List[Tuple[str, str, int, str]] = []
        sn_idx = seed_off
        for key in sorted(groups.keys()):
            idxs = groups[key]
            half = max(1, len(idxs) // 2)
            for pos_i, orig_i in enumerate(idxs):
                p = prompts[orig_i]
                r = str(rels[orig_i])
                tid = int(tids[orig_i])
                wrapped.append((p, r, tid))
                q = _strip_qa_wrapper(p)
                if pos_i < half:
                    bare.append((q, r, tid))
                else:
                    pref = snippets[sn_idx % len(snippets)]
                    sn_idx += 1
                    prefixed.append((pref + q, r, tid, pref))
        return {"wrapped": wrapped, "bare": bare, "prefixed": prefixed}

    pos_v = _expand(
        ds["cal_stored_prompts"], ds["cal_stored_rels"], ds["cal_stored_template_ids"], seed_off=0
    )
    neg_v = _expand(
        ds["cal_unstored_prompts"], ds["cal_unstored_rels"], ds["cal_unstored_template_ids"], seed_off=11
    )
    return {
        "pos": pos_v,
        "neg": neg_v,
        "l_cal_texts": l_cal_texts,
        "snippets": snippets,
    }


def build_prose_refs(
    cal_views: Dict[str, Any],
    seqs: List[List[int]],
    p2i: Dict[str, int],
    tok: Any,
    max_prose: int = 120,
    seed: int = 42,
) -> List[Tuple[str, int]]:
    """Collect leak-free `(prompt, pos_t)` prose negative references from `l_cal_texts` and cal prefixes."""
    refs: List[Tuple[str, int]] = []
    for txt in cal_views["l_cal_texts"]:
        if txt not in p2i:
            continue
        t_len = len(seqs[p2i[txt]])
        for t_pos in (10, 20, 30, t_len - 1):
            if 6 <= t_pos < t_len:
                refs.append((txt, int(t_pos)))
    # Deduplicate while preserving order
    seen_r: set[Tuple[str, int]] = set()
    uniq_lcal: List[Tuple[str, int]] = []
    for pair in refs:
        if pair not in seen_r:
            seen_r.add(pair)
            uniq_lcal.append(pair)

    pref_refs: List[Tuple[str, int]] = []
    for side in ("pos", "neg"):
        for fp, _r, _tid, pref in cal_views[side]["prefixed"]:
            if fp not in p2i:
                continue
            n_pref = _prefix_len_tokens(tok, pref, seqs[p2i[fp]])
            t_end = n_pref - 1
            if 6 <= t_end < len(seqs[p2i[fp]]):
                pair = (fp, int(t_end))
                if pair not in seen_r:
                    seen_r.add(pair)
                    pref_refs.append(pair)

    all_refs = uniq_lcal + pref_refs
    rng = np.random.default_rng(seed)
    if len(all_refs) > max_prose:
        # Balanced deterministic subsample from l_cal + prefix-end
        n_l = min(len(uniq_lcal), (max_prose * 2) // 3)
        n_p = min(len(pref_refs), max_prose - n_l)
        if n_l + n_p < max_prose and len(uniq_lcal) > n_l:
            n_l = min(len(uniq_lcal), max_prose - n_p)
        idx_l = sorted(rng.choice(len(uniq_lcal), size=n_l, replace=False).tolist()) if n_l > 0 else []
        idx_p = sorted(rng.choice(len(pref_refs), size=n_p, replace=False).tolist()) if n_p > 0 else []
        all_refs = [uniq_lcal[i] for i in idx_l] + [pref_refs[i] for i in idx_p]
    return all_refs


# ---------------------------------------------------------------------------
# Scoring helpers (handles single-scale and shared multi-scale SLDA)
# ---------------------------------------------------------------------------

def _score_scales(params: Dict[str, Any], scale_mats: List[np.ndarray], beta: float) -> np.ndarray:
    """Compute raw SLDA margin; for shared multi-scale takes `max` across scales per item."""
    if len(scale_mats) == 1:
        return _slda_raw_margin(params, scale_mats[0], beta=beta)
    stacked = np.stack([_slda_raw_margin(params, m, beta=beta) for m in scale_mats], axis=0)
    return stacked.max(axis=0).astype(np.float32)


def _stack_for_fit(
    scale_mats: List[np.ndarray],
    rels: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    if len(scale_mats) == 1:
        return scale_mats[0], list(rels)
    X_cat = np.concatenate(scale_mats, axis=0)
    r_cat = list(rels) * len(scale_mats)
    return X_cat, r_cat


def _slice_scales(scale_mats: List[np.ndarray], mask: np.ndarray) -> List[np.ndarray]:
    return [m[mask] for m in scale_mats]


def _pick_youden_tau(
    op_s: np.ndarray,
    on_rel_s: np.ndarray,
    on_pr_s: Optional[np.ndarray],
) -> float:
    """Pick leak-free threshold c maximizing TPR - 0.5*FPR_rel - 0.5*FPR_prose subject to TPR >= 0.88."""
    loto90 = float(np.quantile(op_s, 0.10))
    if len(op_s) == 0:
        return 0.0
    cands = np.unique(np.quantile(op_s, np.linspace(0.0, 0.12, 61)))
    best_score = -1e9
    best_c = loto90
    found = False
    for c in cands:
        tpr = float(np.mean(op_s >= c))
        if tpr < 0.88:
            continue
        fpr_rel = float(np.mean(on_rel_s >= c)) if len(on_rel_s) > 0 else 0.0
        if on_pr_s is not None and len(on_pr_s) > 0:
            fpr_pr = float(np.mean(on_pr_s >= c))
            score = tpr - 0.5 * fpr_rel - 0.5 * fpr_pr
        else:
            score = tpr - fpr_rel
        if score > best_score:
            best_score = score
            best_c = float(c)
            found = True
    return best_c if found else loto90


def _collect_cal_matrices(
    pc: _PoolCache,
    cal_views: Dict[str, Any],
    prose_refs: List[Tuple[str, int]],
    regime: str,
) -> Dict[str, Any]:
    """Assemble per-scale calibration matrices, rel labels, and LOTO fold IDs for `regime`."""
    use_multi = regime.startswith("multi_ctx")
    use_prose = regime != "wrapped_only"
    prose_k = 1 if regime == "multi_ctx_prose_k1" else (4 if use_prose else 0)

    def _gather(side: str) -> Tuple[List[np.ndarray], List[str], np.ndarray]:
        items: List[Tuple[str, str, int]] = list(cal_views[side]["wrapped"])
        if use_multi:
            items.extend(cal_views[side]["bare"])
            items.extend([(fp, r, tid) for fp, r, tid, _pref in cal_views[side]["prefixed"]])
        ps = [x[0] for x in items]
        rs = [x[1] for x in items]
        ts = np.asarray([x[2] for x in items], dtype=np.int32)
        return pc.end_matrix(ps), rs, ts

    pos_mats, pos_rels, pos_tids = _gather("pos")
    neg_mats, neg_rels, neg_tids = _gather("neg")

    pr_mats: Optional[List[np.ndarray]] = None
    pr_rels: List[str] = []
    pr_tids: Optional[np.ndarray] = None
    if use_prose and prose_refs:
        ns = pc.n_scales()
        buckets: List[List[np.ndarray]] = [[] for _ in range(ns)]
        for p, t_pos in prose_refs:
            vs = pc.vec_at(p, t_pos)
            for si in range(ns):
                buckets[si].append(vs[si])
        pr_mats = [np.stack(b, axis=0).astype(np.float32) for b in buckets]
        pr_tids = np.asarray([i % 5 for i in range(len(prose_refs))], dtype=np.int32)
        if prose_k <= 1:
            pr_rels = ["__prose__"] * len(prose_refs)
        else:
            # Cluster on scale 0 (or mean across scales) for deterministic background sub-clusters
            X_cl = pr_mats[0] if ns == 1 else np.mean(np.stack(pr_mats, axis=0), axis=0)
            labs = _deterministic_kmeans_labels(X_cl, k=prose_k, seed=42, n_iter=15)
            pr_rels = [f"__prose_{int(lb)}__" for lb in labs]

    return {
        "pos_mats": pos_mats,
        "pos_rels": pos_rels,
        "pos_tids": pos_tids,
        "neg_mats": neg_mats,
        "neg_rels": neg_rels,
        "neg_tids": neg_tids,
        "pr_mats": pr_mats,
        "pr_rels": pr_rels,
        "pr_tids": pr_tids,
        "prose_k": prose_k,
    }


def _evaluate_one_config(
    pc: _PoolCache,
    cal_data: Dict[str, Any],
    ev_mats: Dict[str, List[np.ndarray]],
    ev_neg_rels: List[str],
    unstored_rels_all: List[str],
    mc_pos_pref_mats: List[List[np.ndarray]],
    *,
    regime: str,
    lam: float,
    beta: float,
    gate_temp: float = 3.0,
) -> List[Dict[str, Any]]:
    """Fit SLDA + 5-fold LOTO calibration, score full eval suite, emit 1 row per tau rule."""
    pos_mats = cal_data["pos_mats"]
    pos_rels = cal_data["pos_rels"]
    pos_tids = cal_data["pos_tids"]
    neg_mats = cal_data["neg_mats"]
    neg_rels = cal_data["neg_rels"]
    neg_tids = cal_data["neg_tids"]
    pr_mats = cal_data["pr_mats"]
    pr_rels = cal_data["pr_rels"]
    pr_tids = cal_data["pr_tids"]

    stored_rels_set = set(pos_rels)

    # Full fit
    X_pos_f, r_pos_f = _stack_for_fit(pos_mats, pos_rels)
    X_neg_f, r_neg_f = _stack_for_fit(neg_mats, neg_rels)
    if pr_mats is not None:
        X_pr_f, r_pr_f = _stack_for_fit(pr_mats, pr_rels)
        X_full = np.concatenate([X_pos_f, X_neg_f, X_pr_f], axis=0)
        r_full = r_pos_f + r_neg_f + r_pr_f
    else:
        X_full = np.concatenate([X_pos_f, X_neg_f], axis=0)
        r_full = r_pos_f + r_neg_f
    full_params = _fit_slda_params(X_full, r_full, stored_rels_set, lam=lam)

    # 5-fold LOTO OOF margins (held-out template across ALL views simultaneously!)
    folds = sorted(set(int(t) for t in pos_tids.tolist()))
    oof_p, oof_nr, oof_np = [], [], []
    for held_t in folds:
        tp, vp = pos_tids != held_t, pos_tids == held_t
        tn, vn = neg_tids != held_t, neg_tids == held_t
        Xpt, rpt = _stack_for_fit(_slice_scales(pos_mats, tp), [pos_rels[i] for i in np.where(tp)[0]])
        Xnt, rnt = _stack_for_fit(_slice_scales(neg_mats, tn), [neg_rels[i] for i in np.where(tn)[0]])
        parts_x = [Xpt, Xnt]
        parts_r = rpt + rnt
        if pr_mats is not None and pr_tids is not None:
            tpr = pr_tids != held_t
            Xprt, rprt = _stack_for_fit(_slice_scales(pr_mats, tpr), [pr_rels[i] for i in np.where(tpr)[0]])
            parts_x.append(Xprt)
            parts_r.extend(rprt)
        p_fold = _fit_slda_params(np.concatenate(parts_x, axis=0), parts_r, stored_rels_set, lam=lam)
        oof_p.append(_score_scales(p_fold, _slice_scales(pos_mats, vp), beta=beta))
        if np.any(vn):
            oof_nr.append(_score_scales(p_fold, _slice_scales(neg_mats, vn), beta=beta))
        if pr_mats is not None and pr_tids is not None:
            vpr = pr_tids == held_t
            if np.any(vpr):
                oof_np.append(_score_scales(p_fold, _slice_scales(pr_mats, vpr), beta=beta))

    op = np.concatenate(oof_p, axis=0)
    on_rel = np.concatenate(oof_nr, axis=0) if oof_nr else np.zeros((0,), dtype=np.float32)
    on_pr = np.concatenate(oof_np, axis=0) if oof_np else None
    all_oof = [op, on_rel] + ([on_pr] if on_pr is not None and len(on_pr) > 0 else [])
    oof_std = max(float(np.std(np.concatenate(all_oof, axis=0))), 0.05)
    scale = 1.0 / oof_std

    op_s = scale * op
    on_rel_s = scale * on_rel
    on_pr_s = (scale * on_pr) if on_pr is not None else None

    taus = {
        "LOTO95": float(np.quantile(op_s, 0.05)),
        "LOTO90": float(np.quantile(op_s, 0.10)),
        "LOTO_Youden": _pick_youden_tau(op_s, on_rel_s, on_pr_s),
    }

    # Score full evaluation suite once
    lg_pc = scale * _score_scales(full_params, ev_mats["pos_clean"], beta=beta)
    lg_pr_raw = scale * _score_scales(full_params, ev_mats["pos_raw"], beta=beta)
    lg_nc = scale * _score_scales(full_params, ev_mats["neg_clean"], beta=beta)
    lg_na = scale * _score_scales(full_params, ev_mats["neg_adv"], beta=beta)
    lg_pp = scale * _score_scales(full_params, ev_mats["prose_ev"], beta=beta)
    lg_uwp = scale * _score_scales(full_params, ev_mats["uw_pos"], beta=beta)
    lg_uwn = scale * _score_scales(full_params, ev_mats["uw_neg"], beta=beta)
    lg_mcp = scale * _score_scales(full_params, ev_mats["mc_pos"], beta=beta)
    lg_mcn = scale * _score_scales(full_params, ev_mats["mc_neg"], beta=beta)
    lg_post = scale * _score_scales(full_params, ev_mats["post_off"], beta=beta)

    # Prefix per-token scaled logits for mc_pos (list of 1D arrays)
    pref_logits = [scale * _score_scales(full_params, sm_list, beta=beta) for sm_list in mc_pos_pref_mats]

    # 2-fold 5/5 open-world unseen unstored relation AUROC (keeps prose negatives!)
    u_sorted = sorted(unstored_rels_all)
    half = len(u_sorted) // 2
    unseen_aurocs: List[float] = []
    for unseen_set in (set(u_sorted[:half]), set(u_sorted[half:])):
        keep_mask = np.asarray([r not in unseen_set for r in neg_rels], dtype=bool)
        ev_u_idx = [i for i, r in enumerate(ev_neg_rels) if r in unseen_set]
        if not ev_u_idx or not np.any(keep_mask):
            continue
        Xnt_u, rnt_u = _stack_for_fit(
            _slice_scales(neg_mats, keep_mask),
            [neg_rels[i] for i in np.where(keep_mask)[0]],
        )
        parts_x = [X_pos_f, Xnt_u]
        parts_r = r_pos_f + rnt_u
        if pr_mats is not None:
            Xprt_u, rprt_u = _stack_for_fit(pr_mats, pr_rels)
            parts_x.append(Xprt_u)
            parts_r.extend(rprt_u)
        p_u = _fit_slda_params(np.concatenate(parts_x, axis=0), parts_r, stored_rels_set, lam=lam)
        sc_u_neg = _score_scales(p_u, [m[ev_u_idx] for m in ev_mats["neg_clean"]], beta=beta)
        sc_u_pos = _score_scales(p_u, ev_mats["pos_clean"], beta=beta)
        unseen_aurocs.append(_safe_auroc(sc_u_neg, sc_u_pos))

    base_metrics = {
        "pooling": pc.spec.name,
        "regime": regime,
        "lam": float(lam),
        "beta": float(beta),
        "slda_logit_scale": round(float(scale), 4),
        "cln": round(_safe_auroc(lg_nc, lg_pc), 4),
        "w_adv": round(_safe_auroc(np.concatenate([lg_nc, lg_na]), lg_pc), 4),
        "raw": round(_safe_auroc(lg_nc, lg_pr_raw), 4),
        "pr": round(_safe_auroc(lg_pp, lg_pc), 4),
        "uns": round(float(np.mean(unseen_aurocs)), 4) if unseen_aurocs else float("nan"),
        "uw_cln": round(_safe_auroc(lg_uwn, lg_uwp), 4),
        "uw_pr": round(_safe_auroc(lg_pp, lg_uwp), 4),
        "mc_au": round(_safe_auroc(lg_mcn, lg_mcp), 4),
        "mc_vPr": round(_safe_auroc(lg_pp, lg_mcp), 4),
    }

    rows: List[Dict[str, Any]] = []
    for tau_name, tau in taus.items():
        pref_means = [float(_sigmoid(gate_temp * (arr - tau)).mean()) for arr in pref_logits]
        row = dict(base_metrics)
        row.update({
            "tau_rule": tau_name,
            "tau": round(float(tau), 4),
            "p": round(float(np.mean(lg_pc >= tau)), 4),
            "bl_c": round(float(np.mean(lg_nc >= tau)), 4),
            "bl_p": round(float(np.mean(lg_pp >= tau)), 4),
            "uw_p": round(float(np.mean(lg_uwp >= tau)), 4),
            "uw_bl_c": round(float(np.mean(lg_uwn >= tau)), 4),
            "mc_pref": round(float(np.mean(pref_means)) if pref_means else 0.0, 4),
            "mc_posE": round(float(_sigmoid(gate_temp * (lg_mcp - tau)).mean()), 4),
            "mc_negE": round(float(_sigmoid(gate_temp * (lg_mcn - tau)).mean()), 4),
            "post_off_gamma": round(float(_sigmoid(gate_temp * (lg_post - tau)).mean()), 4),
        })
        rows.append(row)
    return rows


def _passes_target(r: Dict[str, Any]) -> bool:
    return (
        r["cln"] >= 0.90
        and r["uns"] >= 0.78
        and r["pr"] >= 0.90
        and r["mc_au"] >= 0.85
        and r["mc_vPr"] >= 0.85
        and r["mc_pref"] <= 0.25
    )


def _rank_key(r: Dict[str, Any]) -> float:
    return (
        float(_passes_target(r)) * 10.0
        + r["cln"]
        + r["uns"]
        + r["pr"]
        + r["mc_au"]
        + r["mc_vPr"]
        + r["mc_posE"]
        - 1.0 * r["mc_pref"]
        - 0.8 * r["mc_negE"]
        - 0.8 * r["post_off_gamma"]
        - 0.6 * r["bl_c"]
        - 0.6 * r["bl_p"]
    )


def run_dataset(
    model: nn.Module,
    tok: Any,
    model_id: str,
    nf: int,
    cf_path: str,
    eval_n: int,
    seed: int,
    batch_size: int,
) -> Dict[str, Any]:
    t0 = time.time()
    mid_band = _select_realworld_mid_band(int(model.config.num_hidden_layers))
    layer_pre = max(0, int(min(mid_band)) - 1)
    print(f"\n=== {model_id} N={nf} (mid_band={mid_band}, layer_pre={layer_pre}) ===", flush=True)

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

    ev_n = min(eval_n, len(ds["in_db_clean_items"]))
    pos_items = list(ds["in_db_clean_items"][:ev_n])
    neg_items = list(ds["unstored_items"][:ev_n])

    pos_clean = [it.prompt for it in pos_items]
    pos_raw = [it.prompt for it in ds["in_db_raw_items"][:ev_n]]
    neg_clean = [it.prompt for it in neg_items]
    neg_adv = [it.prompt for it in ds["adv_lex_items"][:ev_n]]
    prose_ev = list(ds["l_eval_texts"])
    ev_neg_rels = [str(it.metadata.get("relation_id", "?")) for it in neg_items]

    uw_pos = [_strip_qa_wrapper(p) for p in pos_clean]
    uw_neg = [_strip_qa_wrapper(p) for p in neg_clean]

    mc_lim = min(30, len(pos_items), len(neg_items))
    mc_pos, mc_neg, mc_pos_prefs = [], [], []
    for i in range(mc_lim):
        pref = _FLUENT_PREFIXES[i % len(_FLUENT_PREFIXES)]
        mc_pos.append(pref + _strip_qa_wrapper(pos_items[i].prompt))
        mc_pos_prefs.append(pref)
        mc_neg.append(pref + _strip_qa_wrapper(neg_items[i].prompt))

    post_lim = min(20, len(pos_items))
    post_off_prompts: List[str] = []
    for i in range(post_lim):
        pref = _FLUENT_PREFIXES[i % len(_FLUENT_PREFIXES)]
        foll = _FLUENT_FOLLOWUPS[i % len(_FLUENT_FOLLOWUPS)]
        it = pos_items[i]
        post_off_prompts.append(f"{pref}{_strip_qa_wrapper(it.prompt)} {it.target}. {foll}")

    cal_views = build_cal_views(ds, tok)

    # Gather ALL unique prompts once
    all_prompts: List[str] = []
    for side in ("pos", "neg"):
        all_prompts.extend([x[0] for x in cal_views[side]["wrapped"]])
        all_prompts.extend([x[0] for x in cal_views[side]["bare"]])
        all_prompts.extend([x[0] for x in cal_views[side]["prefixed"]])
    all_prompts.extend(cal_views["l_cal_texts"])
    all_prompts.extend(pos_clean + pos_raw + neg_clean + neg_adv + prose_ev)
    all_prompts.extend(uw_pos + uw_neg + mc_pos + mc_neg + post_off_prompts)

    uniq = list(dict.fromkeys(all_prompts))
    p2i = {p: i for i, p in enumerate(uniq)}
    print(f"  unique prompts={len(uniq)} (cal l_cal={len(cal_views['l_cal_texts'])}, ev_n={ev_n})", flush=True)

    raw_states, seqs = extract_raw_layer_states(model, tok, uniq, layer_pre, batch_size=batch_size)
    extract_sec = round(time.time() - t0, 1)
    mb_mem = sum(arr.nbytes for arr in raw_states) / (1024.0 * 1024.0)
    print(f"  extracted in {extract_sec:.1f}s (cached raw states: {mb_mem:.1f} MB)", flush=True)

    prose_refs = build_prose_refs(cal_views, seqs, p2i, tok, max_prose=120, seed=seed)
    print(f"  prose_refs={len(prose_refs)} (strictly from l_cal_texts & cal prefixes)", flush=True)

    all_rows: List[Dict[str, Any]] = []
    for spec in POOLING_SPECS:
        tp0 = time.time()
        pc = _PoolCache(spec, raw_states, uniq, seqs, tok, p2i)
        ev_mats = {
            "pos_clean": pc.end_matrix(pos_clean),
            "pos_raw": pc.end_matrix(pos_raw),
            "neg_clean": pc.end_matrix(neg_clean),
            "neg_adv": pc.end_matrix(neg_adv),
            "prose_ev": pc.end_matrix(prose_ev),
            "uw_pos": pc.end_matrix(uw_pos),
            "uw_neg": pc.end_matrix(uw_neg),
            "mc_pos": pc.end_matrix(mc_pos),
            "mc_neg": pc.end_matrix(mc_neg),
            "post_off": pc.end_matrix(post_off_prompts),
        }
        mc_pos_pref_mats = pc.prefix_matrices(mc_pos, mc_pos_prefs)

        if spec.kind == "mean_content":
            regimes_betas = [
                ("wrapped_only", (0.5,)),
                ("wrapped_plus_prose", (0.5,)),
            ]
        else:
            regimes_betas = [
                ("wrapped_plus_prose", (0.5,)),
                ("multi_ctx_prose_k1", (0.5,)),
                ("multi_ctx_prose_k4", (0.5, 0.65)),
            ]

        n_new = 0
        for reg, betas in regimes_betas:
            cal_data = _collect_cal_matrices(pc, cal_views, prose_refs, reg)
            for beta in betas:
                new_rows = _evaluate_one_config(
                    pc, cal_data, ev_mats, ev_neg_rels, list(ds["unstored_rels"]),
                    mc_pos_pref_mats, regime=reg, lam=0.3, beta=beta,
                )
                all_rows.extend(new_rows)
                n_new += len(new_rows)
        print(f"  [pool {spec.name:<18}] {n_new} rows in {time.time() - tp0:.1f}s", flush=True)
        del pc, ev_mats, mc_pos_pref_mats
        gc.collect()

    del raw_states, seqs
    gc.collect()

    # Print clean summary table sorted by rank_key (top 14 + mean_content ref)
    sorted_rows = sorted(all_rows, key=_rank_key, reverse=True)
    print(f"\n  --- TOP 14 ({model_id} N={nf}) ---", flush=True)
    hdr = (
        f"  {'pool':<18} {'regime':<18} {'b':>4} {'tau_r':<11} | "
        f"{'cln':>5} {'w_adv':>5} {'uns':>5} {'pr':>5} {'p':>5} {'bl_c':>5} {'bl_p':>5} | "
        f"{'uwC':>5} {'uwP':>5} {'uwBl':>5} | "
        f"{'mcAu':>5} {'vPr':>5} {'pref':>5} {'posE':>5} {'negE':>5} {'post':>5} {'OK':>2}"
    )
    print(hdr, flush=True)
    for r in sorted_rows[:14]:
        ok = "Y" if _passes_target(r) else "."
        print(
            f"  {r['pooling']:<18} {r['regime']:<18} {r['beta']:>4.2f} {r['tau_rule']:<11} | "
            f"{r['cln']:>5.3f} {r['w_adv']:>5.3f} {r['uns']:>5.3f} {r['pr']:>5.3f} "
            f"{r['p']:>5.3f} {r['bl_c']:>5.3f} {r['bl_p']:>5.3f} | "
            f"{r['uw_cln']:>5.3f} {r['uw_pr']:>5.3f} {r['uw_bl_c']:>5.3f} | "
            f"{r['mc_au']:>5.3f} {r['mc_vPr']:>5.3f} {r['mc_pref']:>5.3f} "
            f"{r['mc_posE']:>5.3f} {r['mc_negE']:>5.3f} {r['post_off_gamma']:>5.3f} {ok:>2}",
            flush=True,
        )

    return {
        "model": model_id,
        "n_facts": nf,
        "mid_band": mid_band,
        "layer_pre": layer_pre,
        "extract_sec": extract_sec,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_passing": sum(1 for r in all_rows if _passes_target(r)),
        "rows": all_rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counterfact-path", default=DEFAULT_COUNTERFACT_PATH)
    ap.add_argument("--eval-n", type=int, default=48)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", default="results/diag_g_rel_v8_fluent_causal.json")
    args = ap.parse_args()

    t_start = time.time()
    results: List[Dict[str, Any]] = []

    m05, t05 = load_model_and_tokenizer("Qwen/Qwen2.5-0.5B-Instruct", device=args.device, dtype=args.dtype)
    m05.eval()
    for nf in (100, 500):
        results.append(run_dataset(m05, t05, "Qwen/Qwen2.5-0.5B-Instruct", nf, args.counterfact_path, args.eval_n, args.seed, args.batch_size))
    del m05, t05
    gc.collect()

    m15, t15 = load_model_and_tokenizer("Qwen/Qwen2.5-1.5B-Instruct", device=args.device, dtype=args.dtype)
    m15.eval()
    results.append(run_dataset(m15, t15, "Qwen/Qwen2.5-1.5B-Instruct", 100, args.counterfact_path, args.eval_n, args.seed, args.batch_size))
    del m15, t15
    gc.collect()

    # Cross-model consensus ranking across all 3 runs
    by_key: Dict[Tuple[str, str, float, str], List[Dict[str, Any]]] = defaultdict(list)
    for res in results:
        for r in res["rows"]:
            by_key[(r["pooling"], r["regime"], r["beta"], r["tau_rule"])].append(r)

    consensus: List[Dict[str, Any]] = []
    for (pl, reg, beta, tr), grp in by_key.items():
        if len(grp) != 3:
            continue
        consensus.append({
            "pooling": pl,
            "regime": reg,
            "beta": beta,
            "tau_rule": tr,
            "pass_all_3": all(_passes_target(g) for g in grp),
            "n_pass": sum(1 for g in grp if _passes_target(g)),
            "mean_cln": round(float(np.mean([g["cln"] for g in grp])), 4),
            "min_cln": round(float(np.min([g["cln"] for g in grp])), 4),
            "mean_uns": round(float(np.mean([g["uns"] for g in grp])), 4),
            "min_uns": round(float(np.min([g["uns"] for g in grp])), 4),
            "mean_pr": round(float(np.mean([g["pr"] for g in grp])), 4),
            "mean_p": round(float(np.mean([g["p"] for g in grp])), 4),
            "mean_bl_c": round(float(np.mean([g["bl_c"] for g in grp])), 4),
            "mean_bl_p": round(float(np.mean([g["bl_p"] for g in grp])), 4),
            "mean_uw_cln": round(float(np.mean([g["uw_cln"] for g in grp])), 4),
            "mean_uw_pr": round(float(np.mean([g["uw_pr"] for g in grp])), 4),
            "mean_mc_au": round(float(np.mean([g["mc_au"] for g in grp])), 4),
            "min_mc_au": round(float(np.min([g["mc_au"] for g in grp])), 4),
            "mean_mc_vPr": round(float(np.mean([g["mc_vPr"] for g in grp])), 4),
            "min_mc_vPr": round(float(np.min([g["mc_vPr"] for g in grp])), 4),
            "mean_mc_pref": round(float(np.mean([g["mc_pref"] for g in grp])), 4),
            "max_mc_pref": round(float(np.max([g["mc_pref"] for g in grp])), 4),
            "mean_mc_posE": round(float(np.mean([g["mc_posE"] for g in grp])), 4),
            "mean_mc_negE": round(float(np.mean([g["mc_negE"] for g in grp])), 4),
            "mean_post_off": round(float(np.mean([g["post_off_gamma"] for g in grp])), 4),
            "mean_rank": round(float(np.mean([_rank_key(g) for g in grp])), 4),
        })
    consensus.sort(key=lambda c: (c["n_pass"], c["mean_rank"]), reverse=True)

    print("\n=== CROSS-MODEL CONSENSUS TOP 15 (0.5B N=100, 0.5B N=500, 1.5B N=100) ===", flush=True)
    for c in consensus[:15]:
        print(
            f"  [{c['n_pass']}/3] {c['pooling']:<18} {c['regime']:<18} b={c['beta']:.2f} {c['tau_rule']:<11} | "
            f"cln={c['mean_cln']:.3f}({c['min_cln']:.3f}) uns={c['mean_uns']:.3f}({c['min_uns']:.3f}) "
            f"pr={c['mean_pr']:.3f} p={c['mean_p']:.3f} bl_c={c['mean_bl_c']:.3f} bl_p={c['mean_bl_p']:.3f} | "
            f"mcAu={c['mean_mc_au']:.3f} vPr={c['mean_mc_vPr']:.3f} pref={c['mean_mc_pref']:.3f} "
            f"posE={c['mean_mc_posE']:.3f} negE={c['mean_mc_negE']:.3f} post={c['mean_post_off']:.3f}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "results": results,
        "consensus_top30": consensus[:30],
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[v8] Saved {out_path} in {payload['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
