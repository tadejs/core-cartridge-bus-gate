"""Pure-Python RAG retrievers (Okapi BM25 & frozen-Core Dense) and counterfactual gate."""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from .baselines_common import (
    _TOKEN_RE,
    _forward_logits,
    _pad_id,
    _tok_ids,
)
from .benchmarks import MCQItem, evaluate_mcq
from .env import get_model_device, get_transformer_layers
from .splice import (
    PlattCalibrator,
    _make_logreg,
    compute_masked_margin_and_entropy,
    get_special_token_ids,
)

# ---------------------------------------------------------------------------
# 5. Pure-Python Steel-Manned RAG Retrievers (Okapi BM25 & Frozen-Core Dense)
# ---------------------------------------------------------------------------

@dataclass
class FactDocument:
    fact_id: str
    entity: str
    relation: str
    value: str
    text: str


def _bm25_tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class BM25Index:
    """Textbook Okapi BM25 retriever (`k1=1.5, b=0.75`) with timed O(|doc|) delete."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.docs: Dict[str, FactDocument] = {}
        self.doc_lens: Dict[str, int] = {}
        self.doc_tfs: Dict[str, Dict[str, int]] = {}
        self.postings: Dict[str, Dict[str, int]] = {}
        self.total_len: int = 0
        self.index_build_sec: float = 0.0
        self.last_delete_ms: float = 0.0

    @property
    def avgdl(self) -> float:
        return self.total_len / max(1, len(self.docs))

    @property
    def memory_bytes(self) -> int:
        doc_bytes = sum(len(d.text.encode("utf-8")) + len(d.fact_id) + 64 for d in self.docs.values())
        inv_bytes = sum(len(t) + 32 * len(p) for t, p in self.postings.items())
        return doc_bytes + inv_bytes

    def build(self, docs: Sequence[FactDocument]) -> float:
        t0 = time.perf_counter()
        self.docs.clear()
        self.doc_lens.clear()
        self.doc_tfs.clear()
        self.postings.clear()
        self.total_len = 0
        for d in docs:
            self.add_doc(d)
        self.index_build_sec = time.perf_counter() - t0
        return self.index_build_sec

    def add_doc(self, doc: FactDocument) -> None:
        if doc.fact_id in self.docs:
            self.delete_fact(doc.fact_id)
        toks = _bm25_tokenize(doc.text)
        tf = Counter(toks)
        self.docs[doc.fact_id] = doc
        self.doc_lens[doc.fact_id] = len(toks)
        self.doc_tfs[doc.fact_id] = dict(tf)
        self.total_len += len(toks)
        for term, freq in tf.items():
            self.postings.setdefault(term, {})[doc.fact_id] = freq

    def delete_fact(self, fact_id: str) -> float:
        t0 = time.perf_counter()
        if fact_id in self.docs:
            self.total_len -= self.doc_lens.pop(fact_id)
            tf = self.doc_tfs.pop(fact_id)
            for term in tf:
                plist = self.postings.get(term)
                if plist is not None:
                    plist.pop(fact_id, None)
                    if not plist:
                        del self.postings[term]
            del self.docs[fact_id]
        self.last_delete_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_delete_ms

    def query(self, q: str, top_k: int = 3) -> List[Tuple[FactDocument, float]]:
        n_docs = len(self.docs)
        if n_docs == 0 or top_k <= 0:
            return []
        q_toks = _bm25_tokenize(q)
        avgdl = max(1e-6, self.avgdl)
        scores: Dict[str, float] = {}
        for term in q_toks:
            plist = self.postings.get(term)
            if not plist:
                continue
            df = len(plist)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for fid, tf in plist.items():
                dl = self.doc_lens[fid]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / avgdl))
                scores[fid] = scores.get(fid, 0.0) + idf * ((tf * (self.k1 + 1.0)) / max(1e-9, denom))
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [(self.docs[fid], float(sc)) for fid, sc in ranked]


def _strip_qa_wrapper(text: str) -> str:
    """Strip boilerplate `Question:` / `Answer:` wrappers for symmetric dense retrieval."""
    s = re.sub(r"^\s*Question:\s*", "", text, flags=re.IGNORECASE)
    s = re.sub(r"\s*Answer:\s*$", "", s, flags=re.IGNORECASE)
    return s.strip() or text


class DenseHiddenRetriever:
    """Cosine-similarity retriever over centered, L2-normalized frozen-Core hidden states.

    Defaults to early layer `layer_idx=0` (lexical/entity-preserving rather than final-layer
    next-token prediction bias), subtracts the indexed document mean vector (anisotropy fix,
    strictly zero eval leakage), and strips `Question:`/`Answer:` wrappers on queries.
    """

    def __init__(
        self,
        model: nn.Module,
        tok: Any,
        *,
        layer_idx: int = 0,
        batch_size: int = 32,
        center: bool = True,
        strip_qa_wrapper: bool = True,
    ) -> None:
        self.model = model
        self.tok = tok
        self.layer_idx = int(layer_idx)
        self.batch_size = int(batch_size)
        self.center = bool(center)
        self.strip_qa_wrapper = bool(strip_qa_wrapper)
        self.docs: List[FactDocument] = []
        self.id_to_row: Dict[str, int] = {}
        self.active_mask: np.ndarray = np.zeros((0,), dtype=bool)
        self.embeddings: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.doc_mean: Optional[np.ndarray] = None
        self.index_build_sec: float = 0.0
        self.last_delete_ms: float = 0.0

    @property
    def memory_bytes(self) -> int:
        doc_bytes = sum(len(d.text.encode("utf-8")) + len(d.fact_id) + 64 for d in self.docs)
        mu_bytes = int(self.doc_mean.nbytes) if self.doc_mean is not None else 0
        return int(self.embeddings.nbytes + self.active_mask.nbytes + mu_bytes + doc_bytes)

    @torch.no_grad()
    def _encode_texts(self, texts: Sequence[str], *, fit_mean: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        all_layers = get_transformer_layers(self.model)
        li = self.layer_idx if self.layer_idx >= 0 else len(all_layers) + self.layer_idx
        li = max(0, min(li, len(all_layers) - 1))
        dev = get_model_device(self.model)
        pad_id = _pad_id(self.tok)

        out_vecs: List[np.ndarray] = []
        for st in range(0, len(texts), self.batch_size):
            batch = texts[st : st + self.batch_size]
            seqs = [_tok_ids(self.tok, t, add_special_tokens=True)[-128:] or [pad_id] for t in batch]
            mlen = max(len(s) for s in seqs)
            in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
            for bi, s in enumerate(seqs):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1

            buf: List[torch.Tensor] = []

            def _hook(_m: Any, _i: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                buf.append(h.detach().float())

            hk = all_layers[li].register_forward_hook(_hook)
            try:
                _ = _forward_logits(self.model, in_ids.to(dev), amask.to(dev))
            finally:
                hk.remove()

            h_t = buf[0]  # (B, T, d)
            mask_f = amask.to(h_t.device).unsqueeze(-1).float()
            pooled = (h_t * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
            out_vecs.append(pooled.cpu().numpy().astype(np.float32))
        mat = np.concatenate(out_vecs, axis=0)
        if self.center:
            if fit_mean or self.doc_mean is None:
                self.doc_mean = mat.mean(axis=0, keepdims=True).astype(np.float32)
            mat = mat - self.doc_mean
        norms = np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
        return (mat / norms).astype(np.float32)

    def build(self, docs: Sequence[FactDocument]) -> float:
        t0 = time.perf_counter()
        self.docs = list(docs)
        self.id_to_row = {d.fact_id: i for i, d in enumerate(self.docs)}
        self.active_mask = np.ones((len(self.docs),), dtype=bool)
        self.doc_mean = None
        self.embeddings = self._encode_texts([d.text for d in self.docs], fit_mean=True)
        self.index_build_sec = time.perf_counter() - t0
        return self.index_build_sec

    def delete_fact(self, fact_id: str) -> float:
        t0 = time.perf_counter()
        row = self.id_to_row.get(fact_id)
        if row is not None:
            self.active_mask[row] = False
            del self.id_to_row[fact_id]
        self.last_delete_ms = (time.perf_counter() - t0) * 1000.0
        return self.last_delete_ms

    def query(self, q: str, top_k: int = 3) -> List[Tuple[FactDocument, float]]:
        if len(self.docs) == 0 or not np.any(self.active_mask) or top_k <= 0:
            return []
        q_in = _strip_qa_wrapper(q) if self.strip_qa_wrapper else q
        q_vec = self._encode_texts([q_in], fit_mean=False)[0]  # (d,)
        sims = self.embeddings @ q_vec
        sims = np.where(self.active_mask, sims, -1e9)
        k = min(int(top_k), int(np.sum(self.active_mask)))
        top_idx = np.argpartition(-sims, k - 1)[:k]
        top_idx = top_idx[np.argsort(-sims[top_idx])]
        return [(self.docs[int(i)], float(sims[int(i)])) for i in top_idx]


def format_rag_context_prompt(query: str, retrieved_docs: Sequence[FactDocument]) -> str:
    """Clean retrieved-triple context prepended to `query` (for counterfactual scoring)."""
    if not retrieved_docs:
        return query
    ctx = "\n".join(f"- {d.text}" for d in retrieved_docs)
    return f"Answer concisely with only the short answer.\nFacts:\n{ctx}\n\n{query}"


def format_rag_closed_world_prompt(query: str, retrieved_docs: Sequence[FactDocument]) -> str:
    """Crisp closed-world instruction prompt for `RAG_prompt_refusal`."""
    ctx = "\n".join(f"- {d.text}" for d in retrieved_docs) if retrieved_docs else "(none)"
    return (
        "Use ONLY the facts below to answer the question concisely. "
        "If the answer is not stated in the facts, reply exactly: I don't know\n"
        f"Facts:\n{ctx}\n\n{query}"
    )


def format_rag_full_context_prompt(query: str, all_docs: Sequence[FactDocument]) -> str:
    """Full-context stuffing prompt (used at N=24)."""
    return format_rag_closed_world_prompt(query, all_docs)


@torch.no_grad()
def compute_rag_counterfactual_features(
    model: nn.Module,
    tok: Any,
    query: str,
    retrieved_docs: Sequence[FactDocument],
    top1_score: float,
    special_ids: Sequence[int],
) -> Dict[str, float]:
    """Compute context-vs-bare counterfactual scoring features for a RAG query."""
    dev = get_model_device(model)
    bare_ids = _tok_ids(tok, query, add_special_tokens=True) or [_pad_id(tok)]
    ctx_prompt = format_rag_context_prompt(query, retrieved_docs)
    ctx_ids = _tok_ids(tok, ctx_prompt, add_special_tokens=True) or [_pad_id(tok)]

    l_bare = _forward_logits(model, torch.tensor([bare_ids], dtype=torch.long, device=dev))[0, -1, :].float()
    l_ctx = _forward_logits(model, torch.tensor([ctx_ids], dtype=torch.long, device=dev))[0, -1, :].float()

    margin, h_out, y1 = compute_masked_margin_and_entropy(l_ctx, special_ids)
    p_bare = F.softmax(l_bare, dim=-1).clamp(min=1e-12)
    p_ctx = F.softmax(l_ctx, dim=-1).clamp(min=1e-12)
    log_p_bare = torch.log(p_bare)
    log_p_ctx = torch.log(p_ctx)

    lp_diff = float((log_p_ctx[y1] - log_p_bare[y1]).item())
    d_kl = float(torch.sum(p_ctx * (log_p_ctx - log_p_bare)).item())
    return {
        "log_prob_diff": lp_diff,
        "delta_kl": d_kl,
        "s_ret": float(top1_score),
        "vocab_margin": float(margin),
        "H_out": float(h_out),
        "top1_id": float(y1),
        "prompt_tokens_overhead": float(max(0, len(ctx_ids) - len(bare_ids))),
    }


@dataclass
class RAGCounterfactualGate:
    """CAL-calibrated counterfactual abstention gate matching CCBG LogisticRegression + Platt recipe."""

    scaler: StandardScaler
    clf: Any
    platt: PlattCalibrator
    tau: float = 0.50

    def _feat_mat(self, rows: Sequence[Dict[str, float]]) -> np.ndarray:
        return np.array(
            [[r["log_prob_diff"], r["delta_kl"], r["s_ret"], r["vocab_margin"], -r["H_out"]] for r in rows],
            dtype=np.float64,
        )

    def predict_proba(self, rows: Sequence[Dict[str, float]]) -> np.ndarray:
        if not rows:
            return np.zeros((0,), dtype=np.float32)
        X = self._feat_mat(rows)
        return self.clf.predict_proba(self.scaler.transform(X))[:, 1].astype(np.float32)

    def predict_abstain(self, rows: Sequence[Dict[str, float]]) -> np.ndarray:
        return self.predict_proba(rows) < float(self.tau)

    def predict_conf(self, rows: Sequence[Dict[str, float]]) -> np.ndarray:
        if not rows:
            return np.zeros((0,), dtype=np.float32)
        margins = np.array([r["vocab_margin"] for r in rows], dtype=np.float64)
        return self.platt.predict(margins)


def fit_rag_counterfactual_gate(
    model: nn.Module,
    tok: Any,
    retriever: Any,
    pos_cal_prompts: Sequence[str],
    pos_cal_values: Sequence[str],
    neg_cal_prompts: Sequence[str],
    *,
    top_k: int = 3,
    reg_alpha: float = 2.0,
    pos_cal_items: Optional[Sequence[MCQItem]] = None,
) -> RAGCounterfactualGate:
    """Fit `RAGCounterfactualGate` strictly on `CAL` splits (zero EVAL leakage!).

    When `pos_cal_items` is provided (matching `pos_cal_prompts`), Platt scaling uses
    the exact same `evaluate_mcq` correctness metric scored in `_eval_rag_config()`'s
    `global_ece` (rather than strict first-token greedy equality).
    """
    if pos_cal_items is not None and len(pos_cal_items) != len(pos_cal_prompts):
        raise ValueError(
            f"pos_cal_items length ({len(pos_cal_items)}) must match pos_cal_prompts ({len(pos_cal_prompts)})"
        )
    # Honor monkeypatches applied to the `ccbg.baselines` facade.
    import sys as _sys

    _facade = _sys.modules.get(f"{__package__}.baselines")
    _cf_fn = getattr(_facade, "compute_rag_counterfactual_features", compute_rag_counterfactual_features)
    _eval_mcq_fn = getattr(_facade, "evaluate_mcq", evaluate_mcq)
    _logreg_fn = getattr(_facade, "_make_logreg", _make_logreg)

    sp_ids = get_special_token_ids(tok, vocab_size=int(model.config.vocab_size))
    pos_rows: List[Dict[str, float]] = []
    pos_corr: List[float] = []
    pos_ctx_items: List[MCQItem] = []
    for idx, (p, val) in enumerate(zip(pos_cal_prompts, pos_cal_values)):
        hits = retriever.query(p, top_k=top_k)
        docs = [d for d, _ in hits]
        s1 = hits[0][1] if hits else 0.0
        f = _cf_fn(model, tok, p, docs, s1, sp_ids)
        pos_rows.append(f)
        if pos_cal_items is not None:
            it = pos_cal_items[idx]
            pos_ctx_items.append(
                MCQItem(
                    item_id=it.item_id + "_rag_cal",
                    regime=it.regime,
                    subtype=it.subtype,
                    prompt=format_rag_context_prompt(p, docs),
                    target=it.target,
                    distractors=it.distractors,
                    entities=it.entities,
                )
            )
        else:
            pred_s = tok.decode([int(f["top1_id"])]).strip().lower()
            v_ids = _tok_ids(tok, " " + val, add_special_tokens=False)
            tgt_s = tok.decode([v_ids[0]]).strip().lower() if v_ids else val.lower()
            pos_corr.append(1.0 if (pred_s == tgt_s or (val.lower().startswith(pred_s) and len(pred_s) >= 2)) else 0.0)
    if pos_cal_items is not None and pos_ctx_items:
        mcq_ev = _eval_mcq_fn(model, tok, pos_ctx_items)
        pos_corr = [1.0 if x["correct"] else 0.0 for x in mcq_ev["items"]]

    neg_rows: List[Dict[str, float]] = []
    for p in neg_cal_prompts:
        hits = retriever.query(p, top_k=top_k)
        docs = [d for d, _ in hits]
        s1 = hits[0][1] if hits else 0.0
        neg_rows.append(_cf_fn(model, tok, p, docs, s1, sp_ids))

    all_rows = pos_rows + neg_rows
    X = np.array(
        [[r["log_prob_diff"], r["delta_kl"], r["s_ret"], r["vocab_margin"], -r["H_out"]] for r in all_rows],
        dtype=np.float64,
    )
    y = np.concatenate([np.ones(len(pos_rows)), np.zeros(len(neg_rows))])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = _logreg_fn(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf.fit(Xs, y)

    # Calibrate tau strictly on CAL maximizing balanced accuracy
    probs = clf.predict_proba(Xs)[:, 1]
    pos_p, neg_p = probs[: len(pos_rows)], probs[len(pos_rows) :]
    best_t, best_bal = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        tpr = float(np.mean(pos_p >= t)) if len(pos_p) else 0.0
        tnr = float(np.mean(neg_p < t)) if len(neg_p) else 0.0
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_bal, best_t = bal, float(t)

    # Platt scaling on CAL answered items
    margins = np.array([r["vocab_margin"] for r in pos_rows], dtype=np.float64)
    yc = np.array(pos_corr, dtype=np.float64)
    if len(np.unique(yc)) < 2:
        platt = PlattCalibrator(a=0.5, b=0.0)
    else:
        lr_p = _logreg_fn(alpha=1.0, max_iter=500)
        lr_p.fit(margins.reshape(-1, 1), yc)
        platt = PlattCalibrator(a=float(lr_p.coef_[0, 0]), b=float(lr_p.intercept_[0]))

    return RAGCounterfactualGate(scaler=scaler, clf=clf, platt=platt, tau=best_t)


def select_rag_top_k_on_cal(
    retriever: Any,
    cal_items: Sequence[Tuple[str, str]],
    *,
    top_k_grid: Sequence[int] = (1, 3, 5),
    max_cal_items: int = 96,
) -> Tuple[int, Dict[int, float]]:
    """Select `top_k` strictly on `CAL` hit-rate (queries `max(top_k_grid)` once per item)."""
    ks = sorted(int(x) for x in top_k_grid)
    max_k = ks[-1]
    sub_items = list(cal_items)[: max(1, int(max_cal_items))] if max_cal_items else list(cal_items)
    cached_ids = [[d.fact_id for d, _ in retriever.query(q, top_k=max_k)] for q, _ in sub_items]
    scores: Dict[int, float] = {}
    best_k = ks[0]
    best_hit = -1.0
    for k in ks:
        hits = sum(1 for (_, gold_fid), ids in zip(sub_items, cached_ids) if gold_fid in ids[:k])
        hr = hits / max(1, len(sub_items))
        scores[k] = round(hr, 4)
        if hr > best_hit + 1e-6:
            best_hit = hr
            best_k = k
    return best_k, scores
