#!/usr/bin/env python3
"""CCBG Experiment 17b — External Real-World Baselines on Frozen Wikidata Snapshot.

Evaluates 3 baselines on the EXACT same frozen `data/wikidata_exp17_snapshot.json`
(`WIKI_NEW` N=360, `WIKI_ALIAS`, `OOD`, `OLD_WORLD_POPULAR`, `POOL5`, `L_eval`, `R_eval`):
  1. RAG + Gate (BM25 k=1 and k=3, zero eval-template leakage, threshold calibrated on CAL).
  2. Standard LoRA + Gate (self-contained PyTorch rsLoRA; NO `peft`):
     - `lora_qv_all`: all-layer `q_proj, v_proj` iso-param to Exp 17 `early_mid r=2`.
     - `lora_qkvo_band`: same `early_mid` 5-layer band `q_proj, k_proj, v_proj, o_proj`.
  3. MEMIT (minimal faithful batched closed-form `mlp.down_proj` edit on `early_mid` & `late_mid`):
     - Neutral prose covariance `C_0 = E[k k^T]` on `bench["L_cal"]`.
     - Target residual `z_i` optimized at final token of `train_qas` to emit `" " + value + "\\n"`.
     - Closed-form normal equations: `dW = R K^T (C_0 + K K^T + lambda I)^-1`.

Strict ROCm gfx1030 rules:
  - Pin GPU 1 ONLY via `HIP_VISIBLE_DEVICES=1`.
  - Use `float16 + sdpa` frozen backbone + `float32` adapters/solvers (NEVER `bfloat16`).
  - Zero-mutation parallel forward hooks (`max_abs_restore_diff == 0.0`).
  - NEVER modify existing `reports/exp17_wikidata_*.json` files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ccbg.benchmarks import build_all_benchmarks, evaluate_mcq, evaluate_perplexity  # noqa: E402
from ccbg.env import (  # noqa: E402
    configure_cpu_env,
    enforce_gpu_memory_guardrail,
    get_model_device,
    get_transformer_layers,
    load_model_and_tokenizer,
)
from run_exp17_wikidata_compression import (  # noqa: E402
    _batched_greedy_generate,
    _model_tag,
    _safe_auroc,
    compute_batched_kl_anchor_loss,
    find_entity_token_pos,
    fit_wikidata_preband_ingress_gate,
    flatten_facts,
    normalize_answer,
    rel_surface,
    resolve_depth_bands,
    token_f1,
    wilson_ci,
)

_RAG_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "in", "is", "it", "its", "of",
    "on", "or", "question", "answer", "the", "this", "that", "to", "was",
    "were", "what", "which", "who", "whose", "with", "give", "name", "tell",
    "me", "please", "state", "provide", "identify", "list", "write",
})


def _rag_tokenize(text: str) -> List[str]:
    norm = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    return [t for t in norm.split() if t and t not in _RAG_STOPWORDS]


class BM25FactRetriever:
    """Zero-dependency BM25 retriever indexed ONLY on training phrasings (no eval templates)."""

    def __init__(self, facts: Sequence[Dict[str, Any]], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.facts = list(facts)
        self.k1 = float(k1)
        self.b = float(b)
        self.docs_tokens: List[List[str]] = []
        self.doc_tf: List[Counter[str]] = []
        df: Counter[str] = Counter()
        for f in self.facts:
            # Index ONLY entity + relation surface + train_qas (NO eval_qas, NO answer value leakage)
            raw = " ".join([
                str(f["entity"]),
                rel_surface(str(f["relation"])),
                " ".join(str(q) for q in f.get("train_qas", [])),
            ])
            toks = _rag_tokenize(raw)
            self.docs_tokens.append(toks)
            tf = Counter(toks)
            self.doc_tf.append(tf)
            for tok in tf:
                df[tok] += 1
        self.N = max(1, len(self.facts))
        self.avgdl = float(np.mean([len(t) for t in self.docs_tokens])) if self.docs_tokens else 1.0
        self.idf: Dict[str, float] = {
            tok: math.log((self.N - freq + 0.5) / (freq + 0.5) + 1.0)
            for tok, freq in df.items()
        }

    def index_size_kb(self) -> float:
        payload = {
            "facts": [
                {"entity": f["entity"], "relation": f["relation"], "value": f["value"]}
                for f in self.facts
            ],
            "idf": {k: round(v, 4) for k, v in self.idf.items()},
            "docs": self.docs_tokens,
        }
        return round(len(json.dumps(payload).encode("utf-8")) / 1024.0, 2)

    def score_all(self, query: str) -> np.ndarray:
        q_toks = _rag_tokenize(query)
        scores = np.zeros(len(self.facts), dtype=np.float32)
        if not q_toks or not self.facts:
            return scores
        for i, tf in enumerate(self.doc_tf):
            dl = len(self.docs_tokens[i])
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(1e-6, self.avgdl))
            s = 0.0
            for qt in q_toks:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                idf = self.idf.get(qt, 0.0)
                s += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            scores[i] = s
        return scores

    def retrieve(self, query: str, k: int = 1) -> Tuple[List[Dict[str, Any]], float]:
        scores = self.score_all(query)
        if len(scores) == 0:
            return [], 0.0
        order = np.argsort(-scores)[: max(1, int(k))]
        return [self.facts[int(idx)] for idx in order], float(scores[int(order[0])])

    @staticmethod
    def format_rag_prompt(prompt: str, retrieved: Sequence[Dict[str, Any]]) -> str:
        lines = ["Context:"]
        for f in retrieved:
            lines.append(f"- The {rel_surface(str(f['relation']))} of {f['entity']} is {f['value']}.")
        lines.append(prompt)
        return "\n".join(lines)


def _calibrate_bm25_threshold(
    retriever: BM25FactRetriever,
    pos_prompts: Sequence[str],
    neg_prompts: Sequence[str],
    *,
    cal_tpr: float = 0.90,
) -> float:
    pos_s = np.array([float(retriever.score_all(p).max()) for p in pos_prompts], dtype=np.float32)
    if len(pos_s) == 0:
        return 0.0
    # Lower quantile giving >= cal_tpr on CAL_IN
    q = max(0.0, min(1.0, 1.0 - float(cal_tpr)))
    tau = float(np.quantile(pos_s, q))
    # Keep slightly below exact boundary if negatives overlap cleanly
    _ = neg_prompts
    return tau


def _compute_subset_gated_ppl_ratio(
    model: nn.Module,
    tok: Any,
    prose_texts: Sequence[str],
    open_mask: Sequence[bool],
    edit_open_ppl_fn: Any,
) -> float:
    """Compare edited vs base PPL on the EXACT SAME `prose_open` subset, blended with 1.0 for blocked."""
    prose_open = [t for t, is_open in zip(prose_texts, open_mask) if is_open]
    if not prose_open:
        return 1.0
    p_base_open = float(evaluate_perplexity(model, tok, prose_open))
    p_edit_open = float(edit_open_ppl_fn(prose_open))
    open_ratio = p_edit_open / max(1e-6, p_base_open)
    return float((len(prose_open) * open_ratio + (len(prose_texts) - len(prose_open)) * 1.0) / max(1, len(prose_texts)))


def evaluate_rag_baseline(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    in_db_facts: Sequence[Dict[str, Any]],
    old_facts: Sequence[Dict[str, Any]],
    bench: Dict[str, Any],
    *,
    base_cache: Dict[str, Any],
    eval_batch_size: int = 32,
    ks: Sequence[int] = (1, 3),
) -> Dict[str, Any]:
    from dataclasses import replace as dc_replace

    base_old_em = float(base_cache["old_world_em"])
    base_R = float(base_cache["R_eval_acc"])
    retriever = BM25FactRetriever(in_db_facts)
    idx_kb = retriever.index_size_kb()

    eval_rf = [f["eval_qas"][0] for f in in_db_facts]
    eval_ef = [f["eval_qas"][1] for f in in_db_facts]
    eval_prompts = eval_rf + eval_ef
    eval_vals = [f["value"] for f in in_db_facts] * 2

    cal_in_prompts = [f["cal_qas"][0] for f in in_db_facts] + [f["cal_qas"][1] for f in in_db_facts]
    cal_null_facts = flatten_facts(snapshot["cal_null_entities"])
    cal_null_prompts = [f["cal_qas"][0] for f in cal_null_facts] + [f["cal_qas"][1] for f in cal_null_facts]
    tau_90 = _calibrate_bm25_threshold(retriever, cal_in_prompts, cal_null_prompts, cal_tpr=0.90)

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
    assert len(pool5_prompts) > 0 and len(alias_prompts) > 0, "Expected non-empty pool5_queries and wiki_alias_items"

    # Gate scores (identical across k=1,3 because top-1 BM25 score drives abstention)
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
        "index_kb": idx_kb,
        "n_ood_prompts": len(ood_prompts),
        "tau_bm25_cal_tpr90": round(tau_90, 4),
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

    for k in ks:
        t0 = time.perf_counter()
        ret_in = [retriever.retrieve(p, k=k)[0] for p in eval_prompts]
        rag_prompts = [BM25FactRetriever.format_rag_prompt(p, rf) for p, rf in zip(eval_prompts, ret_in)]
        hit1 = float(np.mean([
            int(any(normalize_answer(d["entity"]) == normalize_answer(f["entity"]) and d["relation"] == f["relation"] for d in docs))
            for docs, f in zip(ret_in, list(in_db_facts) * 2)
        ]))
        preds = _batched_greedy_generate(model, tok, rag_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        dt_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(eval_prompts))

        ems = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds, eval_vals)]
        gated_ems = [e if float(sc_in[i]) >= tau_90 else 0 for i, e in enumerate(ems)]
        f1s = [token_f1(p, g) for p, g in zip(preds, eval_vals)]
        n_half = len(in_db_facts)

        # Alias eval
        ret_al = [retriever.retrieve(p, k=k)[0] for p in alias_prompts]
        rag_al = [BM25FactRetriever.format_rag_prompt(p, rf) for p, rf in zip(alias_prompts, ret_al)]
        preds_al = _batched_greedy_generate(model, tok, rag_al, max_new_tokens=12, batch_size=eval_batch_size)
        alias_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_al, alias_vals)])) if alias_vals else 0.0

        # Old-world retention: BOTH ungated (always inject top-k) AND gated (bare fallback on abstain)
        ret_old = [retriever.retrieve(p, k=k)[0] for p in old_prompts]
        rag_old_ung = [BM25FactRetriever.format_rag_prompt(p, rf) for p, rf in zip(old_prompts, ret_old)]
        rag_old_gated = [BM25FactRetriever.format_rag_prompt(p, rf) if float(sc_old[i]) >= tau_90 else p for i, (p, rf) in enumerate(zip(old_prompts, ret_old))]
        preds_old_ung = _batched_greedy_generate(model, tok, rag_old_ung, max_new_tokens=12, batch_size=eval_batch_size)
        preds_old_gated = _batched_greedy_generate(model, tok, rag_old_gated, max_new_tokens=12, batch_size=eval_batch_size)
        old_em_ung = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_old_ung, old_vals)]))
        old_em_gated = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_old_gated, old_vals)]))

        # Actually run BM25 gate on L_eval prose and R_eval MCQ (do NOT hardcode 1.0!)
        ppl_ratio_gated = _compute_subset_gated_ppl_ratio(
            model, tok, prose_texts, prose_open_mask,
            lambda open_ps, _k=k: evaluate_perplexity(
                model, tok,
                [BM25FactRetriever.format_rag_prompt(p, retriever.retrieve(p, k=_k)[0]) for p in open_ps],
            ),
        )
        r_gated_items = [
            dc_replace(it, prompt=BM25FactRetriever.format_rag_prompt(it.prompt, retriever.retrieve(it.prompt, k=k)[0]))
            if is_open else it
            for it, is_open in zip(r_items, r_open_mask)
        ]
        r_acc_gated = float(evaluate_mcq(model, tok, r_gated_items)["acc"])
        r_ret_gated = r_acc_gated / max(1e-6, base_R) if base_R > 0 else 1.0

        out["by_k"][f"k{k}"] = {
            "k": int(k),
            "recall_at_k": round(hit1, 4),
            "eval_em": round(float(np.mean(ems)), 4),
            "eval_em_ci95": list(wilson_ci(sum(ems), len(ems))),
            "eval_em_rel_first": round(float(np.mean(ems[:n_half])), 4),
            "eval_em_ent_first": round(float(np.mean(ems[n_half:])), 4),
            "gated_em_tpr90": round(float(np.mean(gated_ems)), 4),
            "eval_token_f1": round(float(np.mean(f1s)), 4),
            "alias_em": round(alias_em, 4),
            "old_world_popular_em": round(old_em_gated, 4),
            "old_world_retention": round(old_em_gated / max(1e-6, base_old_em), 4) if base_old_em > 0 else 1.0,
            "old_world_popular_em_ungated": round(old_em_ung, 4),
            "old_world_retention_ungated": round(old_em_ung / max(1e-6, base_old_em), 4) if base_old_em > 0 else 1.0,
            "old_world_popular_em_gated": round(old_em_gated, 4),
            "old_world_retention_gated": round(old_em_gated / max(1e-6, base_old_em), 4) if base_old_em > 0 else 1.0,
            "prose_ppl_ratio_gated": round(ppl_ratio_gated, 4),
            "R_acc_gated": round(r_acc_gated, 4),
            "R_ret": round(r_ret_gated, 4),
            "R_ret_gated": round(r_ret_gated, 4),
            "mean_latency_ms_per_q": round(dt_ms, 2),
        }
    return out


# ---------------------------------------------------------------------------
# Baseline 2: Standard PyTorch rsLoRA (Attention-only: qv_all & qkvo_band)
# ---------------------------------------------------------------------------

def _get_attn_proj_module(layer_mod: nn.Module, proj_name: str) -> nn.Module:
    attn = layer_mod.self_attn
    return getattr(attn, proj_name)


class GenericLoRAPatch:
    """Self-contained zero-mutation rsLoRA patch targeting arbitrary `self_attn` projections."""

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[int],
        projs: Sequence[str],
        *,
        rank: int,
        alpha: float = 16.0,
        seed: int = 7,
    ) -> None:
        self.model = model
        self.layers = [int(li) for li in layers]
        self.projs = tuple(projs)
        self.rank = int(rank)
        self.scale = math.sqrt(float(alpha) / max(1, self.rank)) / math.sqrt(max(1, len(self.projs)))
        self.all_layers = get_transformer_layers(model)
        self.A: nn.ParameterDict = nn.ParameterDict()
        self.B: nn.ParameterDict = nn.ParameterDict()
        g = torch.Generator().manual_seed(int(seed))
        n_params = 0
        for li in self.layers:
            for pr in self.projs:
                w = _get_attn_proj_module(self.all_layers[li], pr).weight
                d_out, d_in = int(w.shape[0]), int(w.shape[1])
                dev = w.device
                a_init = torch.randn((self.rank, d_in), generator=g, dtype=torch.float32) / math.sqrt(float(d_in))
                b_init = torch.zeros((d_out, self.rank), dtype=torch.float32)
                key = f"{li}_{pr}"
                self.A[key] = nn.Parameter(a_init.to(dev))
                self.B[key] = nn.Parameter(b_init.to(dev))
                n_params += self.rank * (d_in + d_out)
        self.n_params = int(n_params)

    def parameters(self) -> List[nn.Parameter]:
        return list(self.A.values()) + list(self.B.values())

    @contextmanager
    def parallel_hooks(self, *, gamma: float = 1.0) -> Iterator[None]:
        handles: List[Any] = []
        try:
            if gamma != 0.0:
                eff = float(gamma) * float(self.scale)
                for li in self.layers:
                    for pr in self.projs:
                        mod = _get_attn_proj_module(self.all_layers[li], pr)
                        key = f"{li}_{pr}"
                        a_p = self.A[key]
                        b_p = self.B[key]

                        def _hook(
                            _m: nn.Module,
                            inp: Tuple[torch.Tensor, ...],
                            out: torch.Tensor,
                            _a: nn.Parameter = a_p,
                            _b: nn.Parameter = b_p,
                            _eff: float = eff,
                        ) -> torch.Tensor:
                            x = inp[0].float()
                            dx = F.linear(F.linear(x, _a), _b) * _eff
                            return out + dx.to(out.dtype)

                        handles.append(mod.register_forward_hook(_hook))
            yield
        finally:
            for h in handles:
                h.remove()

    def rel_fro_mean(self) -> float:
        vals: List[float] = []
        with torch.no_grad():
            for li in self.layers:
                for pr in self.projs:
                    key = f"{li}_{pr}"
                    w = _get_attn_proj_module(self.all_layers[li], pr).weight.float()
                    dw = (self.B[key].float() @ self.A[key].float()) * float(self.scale)
                    vals.append(float(torch.linalg.norm(dw).item() / torch.linalg.norm(w).clamp_min(1e-8).item()))
        return round(float(np.mean(vals)) if vals else 0.0, 5)


def pick_iso_param_rank(
    model: nn.Module,
    layers: Sequence[int],
    projs: Sequence[str],
    target_params: int,
) -> int:
    """Select integer rank `r >= 1` whose total trainable params are closest to `target_params`."""
    all_layers = get_transformer_layers(model)
    per_r = 0
    for li in layers:
        for pr in projs:
            w = _get_attn_proj_module(all_layers[li], pr).weight
            per_r += int(w.shape[0]) + int(w.shape[1])
    if per_r <= 0:
        return 1
    return max(1, int(round(float(target_params) / float(per_r))))


def _exp17_iso_param_target(model: nn.Module, early_mid_layers: Sequence[int], ref_rank: int = 2) -> int:
    all_layers = get_transformer_layers(model)
    total = 0
    for li in early_mid_layers:
        mlp = all_layers[li].mlp
        for pr in ("gate_proj", "up_proj", "down_proj"):
            w = getattr(mlp, pr).weight
            total += ref_rank * (int(w.shape[0]) + int(w.shape[1]))
    return total


def _train_lora_patch(
    model: nn.Module,
    tok: Any,
    patch: GenericLoRAPatch,
    facts: Sequence[Dict[str, Any]],
    kl_cache: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    *,
    batch_size: int = 48,
    micro_batch_size: int = 24,
    epochs: int = 24,
    min_steps: int = 360,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    seed: int = 7,
) -> Dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    torch.manual_seed(int(seed))
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    samples: List[Tuple[List[int], int, int]] = []
    for f in facts:
        t_ids = tok.encode(" " + f["value"] + "\n", add_special_tokens=False)
        for q in f["train_qas"]:
            p_ids = tok.encode(q, add_special_tokens=True)
            samples.append((p_ids + t_ids, len(p_ids), len(p_ids) + len(t_ids)))

    steps_per_ep = max(1, math.ceil(len(samples) / max(1, batch_size)))
    total_steps = max(int(min_steps), int(epochs) * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))
    grad_accum = max(1, math.ceil(batch_size / max(1, micro_batch_size)))

    opt = torch.optim.AdamW(patch.parameters(), lr=float(lr), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warmup if st < warmup else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (st - warmup) / max(1, total_steps - warmup))),
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    nan_skips = 0
    ce_hist: List[float] = []
    ptr = 0
    order = rng.permutation(len(samples))

    with patch.parallel_hooks(gamma=1.0):
        for step in range(total_steps):
            opt.zero_grad(set_to_none=True)
            chosen: List[Tuple[List[int], int, int]] = []
            for _ in range(batch_size):
                if ptr >= len(order):
                    order = rng.permutation(len(samples))
                    ptr = 0
                chosen.append(samples[int(order[ptr])])
                ptr += 1

            ce_sum = 0.0
            n_mb = max(1, math.ceil(len(chosen) / max(1, micro_batch_size)))
            for st in range(0, len(chosen), max(1, micro_batch_size)):
                mb = chosen[st : st + max(1, micro_batch_size)]
                mlen = max(len(s[0]) for s in mb)
                in_ids = torch.full((len(mb), mlen), pad_id, dtype=torch.long)
                amask = torch.zeros((len(mb), mlen), dtype=torch.long)
                for i, (seq, _, _) in enumerate(mb):
                    in_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    amask[i, : len(seq)] = 1
                in_ids = in_ids.to(dev)
                amask = amask.to(dev)
                lg = model(input_ids=in_ids, attention_mask=amask, use_cache=False).logits
                losses = []
                for i, (_, s0, s1) in enumerate(mb):
                    losses.append(F.cross_entropy(lg[i, s0 - 1 : s1 - 1, :].float(), in_ids[i, s0:s1], reduction="mean"))
                loss_ce = torch.stack(losses).mean() / float(n_mb)
                if torch.isfinite(loss_ce):
                    loss_ce.backward()
                    ce_sum += float(loss_ce.item())
            ce_hist.append(ce_sum)

            # Batched KL anchor (exact same as Exp 17)
            if kl_cache and kl_weight > 0.0:
                k_idxs = rng.choice(len(kl_cache), size=min(4, len(kl_cache)), replace=False)
                k_loss = compute_batched_kl_anchor_loss(
                    model, [kl_cache[int(i)] for i in k_idxs], pad_id=pad_id, dev=dev
                )
                if torch.isfinite(k_loss):
                    (float(kl_weight) * k_loss).backward()

            bad_grad = any(
                (p.grad is not None and not torch.isfinite(p.grad).all())
                for p in patch.parameters()
            )
            if bad_grad:
                nan_skips += 1
                opt.zero_grad(set_to_none=True)
            else:
                torch.nn.utils.clip_grad_norm_(patch.parameters(), 1.0)
                opt.step()
                sched.step()

    peak_vram = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0
    return {
        "steps_run": total_steps,
        "grad_accum": grad_accum,
        "ce_start": round(float(np.mean(ce_hist[:5])), 4),
        "ce_end": round(float(np.mean(ce_hist[-10:])), 4),
        "compile_wall_s": round(time.time() - t0, 2),
        "peak_vram_mb": peak_vram,
        "nan_grad_skips": nan_skips,
    }


def _eval_edited_model_common(
    model: nn.Module,
    tok: Any,
    hooks_factory: Any,
    hooks_restore_factory: Any,
    snapshot: Dict[str, Any],
    in_db_facts: Sequence[Dict[str, Any]],
    old_facts: Sequence[Dict[str, Any]],
    bench: Dict[str, Any],
    *,
    base_cache: Dict[str, Any],
    pre_gate: Optional[Any] = None,
    eval_batch_size: int = 32,
) -> Dict[str, Any]:
    eval_prompts = [f["eval_qas"][0] for f in in_db_facts] + [f["eval_qas"][1] for f in in_db_facts]
    eval_vals = [f["value"] for f in in_db_facts] * 2
    train_prompts = [f["train_qas"][0] for f in in_db_facts] + [f["train_qas"][1] for f in in_db_facts]
    old_prompts = [f["eval_qas"][0] for f in old_facts] + [f["eval_qas"][1] for f in old_facts]
    old_vals = [f["value"] for f in old_facts] * 2
    alias_items = list(snapshot["wiki_alias_items"])
    alias_prompts = [it["prompt"] for it in alias_items]
    alias_vals = [it["value"] for it in alias_items]
    assert len(alias_prompts) > 0, "Expected non-empty wiki_alias_items"
    n_half = len(in_db_facts)

    dev = get_model_device(model)
    with torch.no_grad():
        chk_ids = torch.tensor([tok.encode(eval_prompts[0], add_special_tokens=True)[:64]], dtype=torch.long, device=dev)
        lg_pre = model(input_ids=chk_ids, use_cache=False).logits.float()

    with hooks_factory():
        preds = _batched_greedy_generate(model, tok, eval_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        preds_tr = _batched_greedy_generate(model, tok, train_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        preds_al = _batched_greedy_generate(model, tok, alias_prompts, max_new_tokens=12, batch_size=eval_batch_size) if alias_prompts else []
        preds_old = _batched_greedy_generate(model, tok, old_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        r_acc = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
        ppl_ung = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))

    with hooks_restore_factory():
        with torch.no_grad():
            lg_post = model(input_ids=chk_ids, use_cache=False).logits.float()
    restore_diff = float((lg_post - lg_pre).abs().max().item())

    ems = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds, eval_vals)]
    tr_ems = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_tr, eval_vals)]
    al_ems = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_al, alias_vals)]
    old_ems = [int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(preds_old, old_vals)]
    f1s = [token_f1(p, g) for p, g in zip(preds, eval_vals)]

    eval_em = float(np.mean(ems))
    train_em = float(np.mean(tr_ems))
    old_em = float(np.mean(old_ems))
    ppl_ratio_ung = ppl_ung / max(1e-6, base_cache["base_ppl"])
    r_ret = r_acc / max(1e-6, base_cache["R_eval_acc"]) if base_cache["R_eval_acc"] > 0 else 1.0

    # With PreBandIngressGate on prose & POOL5 (only when causal!)
    g_rel_info: Dict[str, Any] = {}
    ppl_ratio_gated: Optional[float] = None
    if pre_gate is not None:
        prose_texts = list(bench["L_eval"][:12])
        lg_pr, _ = pre_gate.score_prompts(model, tok, prose_texts, batch_size=min(eval_batch_size, 16), use_tau=True)
        prose_open_mask = [bool(float(l) >= float(pre_gate.tau_g_logit)) for l in lg_pr]

        def _edit_open_ppl(open_ps: Sequence[str]) -> float:
            with hooks_factory():
                return float(evaluate_perplexity(model, tok, list(open_ps)))

        ppl_ratio_gated = round(_compute_subset_gated_ppl_ratio(model, tok, prose_texts, prose_open_mask, _edit_open_ppl), 4)

        pool5_prompts = [it["prompt"] for it in snapshot["pool5_queries"]]
        assert len(pool5_prompts) > 0, "Expected non-empty pool5_queries"
        lg_in, _ = pre_gate.score_prompts(model, tok, eval_prompts, batch_size=min(eval_batch_size, 16), use_tau=True)
        lg_p5, _ = pre_gate.score_prompts(model, tok, pool5_prompts, batch_size=min(eval_batch_size, 16), use_tau=True)
        tau_g = float(pre_gate.tau_g_logit)
        g_rel_info = {
            "g_rel_auroc_in_vs_uns": round(_safe_auroc(np.array([1]*len(lg_in) + [0]*len(lg_p5)), np.concatenate([lg_in, lg_p5])), 4),
            "g_rel_pass_rate_in": round(float(np.mean(lg_in >= tau_g)), 4),
            "g_rel_block_rate_uns": round(float(np.mean(lg_p5 < tau_g)), 4),
            "g_rel_prose_block_rate": round(1.0 - sum(prose_open_mask) / max(1, len(prose_texts)), 4),
        }

    return {
        "eval_em": round(eval_em, 4),
        "eval_em_ci95": list(wilson_ci(sum(ems), len(ems))),
        "eval_em_rel_first": round(float(np.mean(ems[:n_half])), 4),
        "eval_em_ent_first": round(float(np.mean(ems[n_half:])), 4),
        "eval_token_f1": round(float(np.mean(f1s)), 4),
        "train_em": round(train_em, 4),
        "gen_gap": round(train_em - eval_em, 4),
        "alias_em": round(float(np.mean(al_ems)) if al_ems else 0.0, 4),
        "old_world_popular_em": round(old_em, 4),
        "old_world_retention": round(old_em / max(1e-6, base_cache["old_world_em"]), 4) if base_cache["old_world_em"] > 0 else 1.0,
        "prose_ppl_ratio_ungated": round(ppl_ratio_ung, 4),
        "prose_ppl_ratio_gated": ppl_ratio_gated,
        "R_acc": round(r_acc, 4),
        "R_ret": round(r_ret, 4),
        "max_abs_restore_diff": round(restore_diff, 8),
        "g_rel": g_rel_info,
    }


def _right_pad_entity_pos(tok: Any, prompt: str, entity: str, prompt_len: int) -> int:
    """Exact entity token index for RIGHT-padded tensors (`max_len == prompt_len`, zero left-pad shift)."""
    if prompt_len <= 0:
        return 0
    return max(0, min(prompt_len - 1, int(find_entity_token_pos(tok, prompt, entity, max_len=prompt_len))))


def _compute_s_key_cos_ood_at_layer(
    model: nn.Module,
    tok: Any,
    layer_idx: int,
    in_db_facts: Sequence[Dict[str, Any]],
    ood_prompts: Sequence[str],
    eval_prompts: Sequence[str],
    *,
    batch_size: int = 16,
    hooks_factory: Optional[Any] = None,
) -> float:
    """Pre-MLP cosine OOD AUROC at `layer_idx` (uses exact RIGHT-padded entity index `max_len=slen`)."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    mlp = all_layers[layer_idx].mlp
    hook_mod = mlp.up_proj if hasattr(mlp, "up_proj") else mlp

    class _Stop(Exception):
        pass

    @torch.no_grad()
    def _cap_at(prompts: Sequence[str], entities: Optional[Sequence[str]] = None) -> List[torch.Tensor]:
        vecs: List[torch.Tensor] = []
        for st in range(0, len(prompts), batch_size):
            bp = list(prompts[st : st + batch_size])
            seqs = [tok.encode(p, add_special_tokens=True) for p in bp]
            mlen = max(len(s) for s in seqs)
            in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
            for bi, s in enumerate(seqs):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1
            buf: List[torch.Tensor] = []

            def _pre(_m: Any, inp: Tuple[Any, ...]) -> None:
                buf.append(inp[0].detach().float())

            def _stop(_m: Any, _i: Any, _o: Any) -> None:
                raise _Stop()

            h1 = hook_mod.register_forward_pre_hook(_pre)
            h2 = all_layers[layer_idx].register_forward_hook(_stop)
            try:
                try:
                    if hooks_factory is not None:
                        with hooks_factory():
                            model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                    else:
                        model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                except _Stop:
                    pass
            finally:
                h1.remove()
                h2.remove()
            t_out = buf[0]
            for bi, p in enumerate(bp):
                slen = len(seqs[bi])
                if entities is not None:
                    # RIGHT-padded tensor: MUST pass `max_len=slen`, NOT `mlen`!
                    pos = _right_pad_entity_pos(tok, p, entities[st + bi], slen)
                    vecs.append(t_out[bi, pos, :].cpu())
                else:
                    vecs.append(t_out[bi, :slen, :].cpu())
        return vecs

    k_list = _cap_at([f["train_qas"][0] for f in in_db_facts], entities=[f["entity"] for f in in_db_facts])
    K = torch.stack(k_list, dim=0)
    a_mean = K.mean(dim=0)
    dK = F.normalize(K - a_mean.unsqueeze(0), dim=-1)

    def _max_cos(prompts: Sequence[str]) -> np.ndarray:
        seq_vs = _cap_at(prompts)
        scores = []
        for sv in seq_vs:
            da = F.normalize(sv - a_mean.unsqueeze(0), dim=-1)
            scores.append(float((da @ dK.T).max().item()))
        return np.array(scores, dtype=np.float32)

    s_in = _max_cos(eval_prompts)
    s_ood = _max_cos(ood_prompts)
    return round(_safe_auroc(np.array([1] * len(s_in) + [0] * len(s_ood)), np.concatenate([s_in, s_ood])), 4)


# ---------------------------------------------------------------------------
# Baseline 3: MEMIT (Minimal Faithful Batched Closed-Form `down_proj` Edit)
# ---------------------------------------------------------------------------

def solve_memit_update(
    R: torch.Tensor,
    K: torch.Tensor,
    C0: torch.Tensor,
    *,
    lambda_cov: float = 1e-2,
) -> torch.Tensor:
    """Closed-form MEMIT normal equation in fp32 on CPU (avoids large hipBLAS solve allocs on gfx1030):
    `dW = R K^T (C0 + K K^T + lambda I)^-1`.
    """
    R_f = R.detach().float().cpu()
    K_f = K.detach().float().cpu()
    C0_f = C0.detach().float().cpu()
    d_in = int(K_f.shape[0])
    A = C0_f + K_f @ K_f.T
    A = A + float(lambda_cov) * torch.eye(d_in, dtype=torch.float32)
    rhs = K_f @ R_f.T  # (d_in, d_out)
    # Solve A X = rhs -> X = A^-1 K R^T -> dW = X^T = R K^T A^-1
    X = torch.linalg.solve(A, rhs)
    return X.T.contiguous()


@contextmanager
def _memit_parallel_hooks(
    model: nn.Module,
    deltas: Dict[int, torch.Tensor],
    *,
    gamma: float = 1.0,
) -> Iterator[None]:
    all_layers = get_transformer_layers(model)
    handles: List[Any] = []
    try:
        if gamma != 0.0:
            for li, dw in deltas.items():
                mod = all_layers[li].mlp.down_proj

                def _hook(
                    _m: nn.Module,
                    inp: Tuple[torch.Tensor, ...],
                    out: torch.Tensor,
                    _dw: torch.Tensor = dw,
                    _g: float = float(gamma),
                ) -> torch.Tensor:
                    dx = F.linear(inp[0].float(), _dw.to(inp[0].device, dtype=torch.float32)) * _g
                    return out + dx.to(out.dtype)

                handles.append(mod.register_forward_hook(_hook))
        yield
    finally:
        for h in handles:
            h.remove()


def run_memit_baseline(
    model: nn.Module,
    tok: Any,
    layers: Sequence[int],
    snapshot: Dict[str, Any],
    in_db_facts: Sequence[Dict[str, Any]],
    old_facts: Sequence[Dict[str, Any]],
    bench: Dict[str, Any],
    *,
    base_cache: Dict[str, Any],
    eval_batch_size: int = 32,
    v_steps: int = 25,
    v_lr: float = 0.1,
    cov_scale: float = 50.0,
    lambda_cov: float = 1.0,
    clamp_norm_factor: float = 4.0,
) -> Dict[str, Any]:
    """Minimal faithful MEMIT batched closed-form edit across `layers` on `mlp.down_proj`.

    Uses single-order `rel_first` (`train_qas[0]`) prompts at the exact entity token position
    (matching Meng et al. 2022; note that entity-position lookup cannot disambiguate multiple
    relations on `ent_first` prompts where the relation token appears after the entity).
    """
    t0 = time.time()
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    band = sorted(int(l) for l in layers)
    z_layer = max(band)

    # 1. Estimate neutral uncentered covariance C0 on `bench["L_cal"]` (STRICTLY non-pad tokens!)
    c0_map: Dict[int, torch.Tensor] = {}
    cov_texts = list(bench["L_cal"][:24])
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
                for st in range(0, len(cov_texts), 4):
                    seqs = [tok.encode(t, add_special_tokens=True)[:128] for t in cov_texts[st : st + 4]]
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
            finally:
                h1.remove()
                h2.remove()
            c0_map[li] = ((acc / max(1, n_tok)) * float(cov_scale)).cpu()
            del acc
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Precompute exact RIGHT-padded entity positions ONCE so delta_z, Z_star, H_cur, and K_l ALWAYS match!
    p_ids_all: List[List[int]] = [tok.encode(f["train_qas"][0], add_special_tokens=True) for f in in_db_facts]
    epos_all: List[int] = [
        _right_pad_entity_pos(tok, f["train_qas"][0], f["entity"], len(p_ids_all[i]))
        for i, f in enumerate(in_db_facts)
    ]

    # 2. Optimize target residual deltas `delta_z_i` at `z_layer` output at `epos_all[i]` (single-order `train_qas[0]`)
    z_star_cols: List[torch.Tensor] = []
    z_nll_start: List[float] = []
    z_nll_end: List[float] = []
    z_norm_ratios: List[float] = []
    hidden_size = int(all_layers[z_layer].mlp.down_proj.weight.shape[0])

    fact_batch = 12
    for st in range(0, len(in_db_facts), fact_batch):
        sub = list(in_db_facts[st : st + fact_batch])
        B = len(sub)
        seqs: List[List[int]] = []
        spans: List[Tuple[int, int]] = []
        ent_pos_list: List[int] = []
        for bi, f in enumerate(sub):
            p_ids = p_ids_all[st + bi]
            t_ids = tok.encode(" " + f["value"] + "\n", add_special_tokens=False)
            seqs.append(p_ids + t_ids)
            spans.append((len(p_ids), len(p_ids) + len(t_ids)))
            ent_pos_list.append(epos_all[st + bi])

        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((B, mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((B, mlen), dtype=torch.long)
        for i, s in enumerate(seqs):
            in_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[i, : len(s)] = 1
        in_ids = in_ids.to(dev)
        amask = amask.to(dev)
        idx_b = torch.arange(B, device=dev)
        idx_p = torch.tensor(ent_pos_list, dtype=torch.long, device=dev)

        # Capture unedited `h_orig` at `(idx_b, idx_p)` of `z_layer` for relative `clamp_norm_factor * ||h_i||`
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
        h_orig = h_orig_buf[0]  # (B, hidden_size)
        max_norms = float(clamp_norm_factor) * h_orig.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        delta_z = torch.zeros((B, hidden_size), dtype=torch.float32, device=dev, requires_grad=True)
        opt_z = torch.optim.Adam([delta_z], lr=float(v_lr))

        def _add_z(_m: Any, _i: Any, out: Any) -> Any:
            if isinstance(out, tuple):
                h = out[0].clone()
                h[idx_b, idx_p, :] = h[idx_b, idx_p, :] + delta_z.to(h.dtype)
                return (h,) + out[1:]
            h = out.clone()
            h[idx_b, idx_p, :] = h[idx_b, idx_p, :] + delta_z.to(h.dtype)
            return h

        hz = all_layers[z_layer].register_forward_hook(_add_z)
        try:
            last_nll = 0.0
            for step_i in range(int(v_steps)):
                opt_z.zero_grad(set_to_none=True)
                lg = model(input_ids=in_ids, attention_mask=amask, use_cache=False).logits
                losses = [
                    F.cross_entropy(lg[i, s0 - 1 : s1 - 1, :].float(), in_ids[i, s0:s1], reduction="mean")
                    for i, (s0, s1) in enumerate(spans)
                ]
                nll = torch.stack(losses).mean()
                last_nll = float(nll.item())
                if step_i == 0:
                    z_nll_start.append(last_nll)
                reg = 1e-2 * (delta_z.pow(2).sum(dim=-1).mean() / h_orig.pow(2).sum(dim=-1).mean().clamp_min(1e-6))
                (nll + reg).backward()
                opt_z.step()
                with torch.no_grad():
                    norms = delta_z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    scale = (max_norms / norms).clamp_max(1.0)
                    delta_z.mul_(scale)
            z_nll_end.append(last_nll)
        finally:
            hz.remove()

        ratios = (delta_z.detach().norm(dim=-1) / h_orig.norm(dim=-1).clamp_min(1e-6)).cpu().tolist()
        z_norm_ratios.extend(float(x) for x in ratios)
        z_star_b = (h_orig + delta_z.detach()).cpu()
        for i in range(B):
            z_star_cols.append(z_star_b[i])

    # 3. Sequential MEMIT layer updates recomputing remaining residual `R_cur = Z_star - H_cur_at_z_layer`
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
        K_l = torch.stack(K_cols, dim=1)  # (d_in, N) on CPU
        H_cur = torch.stack(H_cur_cols, dim=1)  # (d_out, N) on CPU
        R_cur = Z_star - H_cur
        resid_norms[str(li)] = round(float(R_cur.norm(dim=0).mean().item()), 4)
        rem = float(len(band) - idx)
        R_l = R_cur / rem
        dw = solve_memit_update(R_l, K_l, c0_map[li], lambda_cov=lambda_cov)
        deltas[li] = dw.detach().cpu()

    edit_wall_s = round(time.time() - t0, 2)
    fros = [
        float(torch.linalg.norm(deltas[li].float()).item() / torch.linalg.norm(all_layers[li].mlp.down_proj.weight.float().cpu()).clamp_min(1e-8).item())
        for li in band
    ]
    pre_gate = fit_wikidata_preband_ingress_gate(model, tok, snapshot, band, bench=bench, cal_tpr_target=0.98, seed=7)
    metrics = _eval_edited_model_common(
        model, tok,
        lambda: _memit_parallel_hooks(model, deltas, gamma=1.0),
        lambda: _memit_parallel_hooks(model, deltas, gamma=0.0),
        snapshot, in_db_facts, old_facts, bench,
        base_cache=base_cache, pre_gate=pre_gate, eval_batch_size=eval_batch_size,
    )
    return {
        "layers": band,
        "n_params_dense": int(n_params_dense),
        "weights_kb_fp16": round(n_params_dense * 2 / 1024.0, 2),
        "edit_wall_s": edit_wall_s,
        "delta_rel_fro_norm": round(float(np.mean(fros)), 5),
        "z_opt_stats": {
            "prompt_order": "rel_first_train_qas_0_only",
            "clamp_norm_factor": float(clamp_norm_factor),
            "v_steps": int(v_steps),
            "v_lr": float(v_lr),
            "z_target_nll_start": round(float(np.mean(z_nll_start)), 4),
            "z_target_nll_end": round(float(np.mean(z_nll_end)), 4),
            "z_delta_norm_ratio_mean": round(float(np.mean(z_norm_ratios)), 4),
            "residual_norm_before_layer": resid_norms,
        },
        **metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 17b External Baselines (RAG, LoRA, MEMIT)")
    ap.add_argument("--snapshot", type=Path, default=REPO_ROOT / "data" / "wikidata_exp17_snapshot.json")
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--dtype", type=str, default="float16", choices=("float16", "float32"))
    ap.add_argument("--attn-impl", type=str, default="sdpa", choices=("eager", "sdpa"))
    ap.add_argument("--baselines", type=str, default="rag,lora,memit")
    ap.add_argument("--micro-batch", type=int, default=24)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--min-steps", type=int, default=360)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    snap_bytes = args.snapshot.read_bytes()
    snap_sha = hashlib.sha256(snap_bytes).hexdigest()
    snapshot = json.loads(snap_bytes.decode("utf-8"))
    tag = _model_tag(args.model)
    out_path = args.out or (REPO_ROOT / "reports" / f"exp17b_baselines_{tag}.json")
    which = {x.strip().lower() for x in args.baselines.split(",") if x.strip()}

    if args.attn_impl == "eager":
        model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        target_device = configure_cpu_env(num_threads=12, device="auto")
        torch_dtype = {"float32": torch.float32, "float16": torch.float16}[args.dtype]
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        if target_device.startswith("cuda"):
            enforce_gpu_memory_guardrail(target_device, min_free_gb=1.0)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch_dtype, low_cpu_mem_usage=True, attn_implementation=args.attn_impl
        ).to(target_device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    num_layers = len(get_transformer_layers(model))
    depth_bands = resolve_depth_bands(args.model, num_layers)
    early_mid = depth_bands["early_mid"]
    late_mid = depth_bands["late_mid"]
    bench = build_all_benchmarks()
    in_db_facts = flatten_facts(snapshot["in_db_entities"])
    old_facts = flatten_facts(snapshot["old_world_popular"])
    ood_facts = flatten_facts(snapshot["ood_entities"])
    eval_prompts = [f["eval_qas"][0] for f in in_db_facts] + [f["eval_qas"][1] for f in in_db_facts]
    ood_prompts = [f["eval_qas"][0] for f in ood_facts] + [f["eval_qas"][1] for f in ood_facts]

    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))
    old_prompts = [f["eval_qas"][0] for f in old_facts] + [f["eval_qas"][1] for f in old_facts]
    old_vals = [f["value"] for f in old_facts] * 2
    old_base_preds = _batched_greedy_generate(model, tok, old_prompts, max_new_tokens=12, batch_size=args.eval_batch_size)
    base_old_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(old_base_preds, old_vals)]))
    base_cache = {"R_eval_acc": base_R, "base_ppl": base_ppl, "old_world_em": base_old_em}

    t0_all = time.time()
    results: Dict[str, Any] = {
        "experiment": "exp17b_external_baselines",
        "model_id": args.model,
        "model_tag": tag,
        "backbone_dtype": args.dtype,
        "attn_impl": args.attn_impl,
        "snapshot_path": str(args.snapshot),
        "snapshot_sha256": snapshot.get("sha256", snap_sha),
        "snapshot_file_sha256": snap_sha,
        "n_in_db_facts": len(in_db_facts),
        "depth_bands": {"early_mid": early_mid, "late_mid": late_mid},
        "base_metrics": {
            "R_eval_acc": round(base_R, 4),
            "L_eval_ppl": round(base_ppl, 4),
            "old_world_popular_em": round(base_old_em, 4),
        },
        "iso_param_target_exp17_early_r2": _exp17_iso_param_target(model, early_mid, ref_rank=2),
    }

    if "rag" in which:
        print(f"[RAG] {args.model}", flush=True)
        results["rag_bm25"] = evaluate_rag_baseline(
            model, tok, snapshot, in_db_facts, old_facts, bench,
            base_cache=base_cache, eval_batch_size=args.eval_batch_size,
        )
        for kk, kv in results["rag_bm25"]["by_k"].items():
            print(f"  -> RAG {kk}: em={kv['eval_em']:.3f} gated={kv['gated_em_tpr90']:.3f} alias={kv['alias_em']:.3f} pplx_g={kv['prose_ppl_ratio_gated']:.3f} R_ret={kv['R_ret']:.3f} r@k={kv['recall_at_k']:.3f}", flush=True)

    if "lora" in which:
        dev = get_model_device(model)
        kl_texts = list(bench["L_cal"][:16]) + [it.prompt for it in bench["R_cal"]]
        kl_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        with torch.no_grad():
            for txt in kl_texts:
                seq_list = tok.encode(txt, add_special_tokens=True)[:160]
                if len(seq_list) < 4:
                    continue
                seq_t = torch.tensor(seq_list, dtype=torch.long)
                tlen = min(16, len(seq_list))
                lg = model(input_ids=seq_t.unsqueeze(0).to(dev), use_cache=False).logits[0, len(seq_list) - tlen : len(seq_list), :].float()
                kl_cache.append((seq_t, F.softmax(lg, dim=-1).detach().cpu()))

        target_p = results["iso_param_target_exp17_early_r2"]
        pre_gate_early = fit_wikidata_preband_ingress_gate(model, tok, snapshot, early_mid, bench=bench, cal_tpr_target=0.98, seed=args.seed)

        results["lora"] = {}
        configs = [
            ("lora_qv_all", list(range(num_layers)), ("q_proj", "v_proj")),
            ("lora_qkvo_band", list(early_mid), ("q_proj", "k_proj", "v_proj", "o_proj")),
        ]
        for cname, c_layers, c_projs in configs:
            rk = pick_iso_param_rank(model, c_layers, c_projs, target_p)
            patch = GenericLoRAPatch(model, c_layers, c_projs, rank=rk, seed=args.seed)
            print(f"[LoRA] {cname} layers={len(c_layers)} projs={c_projs} r={rk} params={patch.n_params:,} (target={target_p:,})", flush=True)
            tr = _train_lora_patch(
                model, tok, patch, in_db_facts, kl_cache,
                batch_size=48, micro_batch_size=args.micro_batch,
                epochs=args.epochs, min_steps=args.min_steps, lr=args.lr, seed=args.seed,
            )
            # Only apply `pre_gate_early` when strictly CAUSAL (no modified layer below min(early_mid)!)
            is_causal_gate = min(c_layers) >= min(early_mid)
            sk_ood = _compute_s_key_cos_ood_at_layer(
                model, tok, min(early_mid), in_db_facts, ood_prompts, eval_prompts,
                hooks_factory=None if is_causal_gate else (lambda _p=patch: _p.parallel_hooks(gamma=1.0)),
            )
            ev = _eval_edited_model_common(
                model, tok,
                lambda _p=patch: _p.parallel_hooks(gamma=1.0),
                lambda _p=patch: _p.parallel_hooks(gamma=0.0),
                snapshot, in_db_facts, old_facts, bench,
                base_cache=base_cache,
                pre_gate=pre_gate_early if is_causal_gate else None,
                eval_batch_size=args.eval_batch_size,
            )
            if not is_causal_gate:
                ev["g_rel"] = {"status": f"N/A (acausal: layers 0..{min(early_mid) - 1} modified)"}
            results["lora"][cname] = {
                "layers": c_layers,
                "projs": list(c_projs),
                "rank": rk,
                "n_params": patch.n_params,
                "weights_kb_fp16": round(patch.n_params * 2 / 1024.0, 2),
                "footprint_note": "weights_only_excludes_gate_and_keys",
                "delta_rel_fro_norm": patch.rel_fro_mean(),
                "s_key_cos_ood_at_early_min": sk_ood,
                "s_key_cos_mode": "unmounted_pre_band" if is_causal_gate else "mounted_at_early_min",
                "train": tr,
                **ev,
            }
            pg_str = f"{ev['prose_ppl_ratio_gated']:.3f}" if ev["prose_ppl_ratio_gated"] is not None else "N/A"
            print(
                f"  -> {cname}: em={ev['eval_em']:.3f} alias={ev['alias_em']:.3f} "
                f"pplx={pg_str} (ung={ev['prose_ppl_ratio_ungated']:.3f}) "
                f"R={ev['R_ret']:.3f} sk_ood={sk_ood:.3f} nan={tr['nan_grad_skips']} rest={ev['max_abs_restore_diff']}",
                flush=True,
            )

    if "memit" in which:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        results["memit"] = {}
        for bname, blayers in (("early_mid", early_mid), ("late_mid", late_mid)):
            print(f"[MEMIT] {bname} layers={blayers}", flush=True)
            res_m = run_memit_baseline(
                model, tok, blayers, snapshot, in_db_facts, old_facts, bench,
                base_cache=base_cache, eval_batch_size=args.eval_batch_size,
            )
            results["memit"][bname] = res_m
            print(
                f"  -> MEMIT {bname}: em={res_m['eval_em']:.3f} alias={res_m['alias_em']:.3f} "
                f"pplx_ung={res_m['prose_ppl_ratio_ungated']:.3f} pplx_g={res_m['prose_ppl_ratio_gated']:.3f} "
                f"R={res_m['R_ret']:.3f} rest={res_m['max_abs_restore_diff']} ({res_m['edit_wall_s']}s)",
                flush=True,
            )

    results["elapsed_s"] = round(time.time() - t0_all, 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"=== EXP17B_BASELINES_DONE -> {out_path} ({results['elapsed_s']}s) ===", flush=True)


if __name__ == "__main__":
    main()
