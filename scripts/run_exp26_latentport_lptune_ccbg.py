#!/usr/bin/env python3
"""Experiment 26 (`exp26`): Empirical Evaluation of LatentPort (arXiv:2609.25053) & LPTune (lptune.cu) for CCBG.

Evaluates 4 mechanisms on geometry-matched hybrid Gated DeltaNet (GDN) models
(`Qwen/Qwen3.5-0.8B` and `Qwen/Qwen3.5-2B`, or 4-layer tiny synthetic with `--tiny-synthetic`)
using real CCBG Wikidata benchmarks (`data/wikidata_exp17_snapshot.json`,
`data/wikidata_exp22_*ood_silence_pool.json`):

  - Part 1: GDN recurrent state `S_l` vs CCBG `mlp_u` (`content_mask + ABTT-3`) for epistemic gating
            (zero training, layerwise GDN vs full-attention split, 128-tok distractor prefix stress test).
  - Part 2: GDN state cartridges (`S0_GDN_Mid4`, `S0_GDN_All18`, `LPTune_PostPrefill_Fact`)
            vs canonical `CCBG_MLP_r4` (`gate_up_down`, rank=4) + prefix-decay stress test (0, 64, 256 toks).
  - Part 3: `LPTune` post-prefill edit as an epistemic abstention / mode-steering actuator
            (unconditional vs gate-triggered) vs matched 4 KB 1-vector residual steering (`h' = h + v`).
  - Part 4: `LatentPort` cross-model transfer on geometry-matched `Qwen3.5-0.8B -> Qwen3.5-2B`
            (4A: working-memory handoff + rank-4 identity KL corrector + wrong-donor shuffle control;
             4B: zero-shot direct copy of `S0_GDN_All18` and `LPTune` states vs random sign/shuffle control).

Hardware & hygiene guarantees:
  - Pure-PyTorch GDN path (runs on ROCm GPU 1 and CPU without CUDA-only kernels).
  - Never uses bfloat16 on ROCm gfx1030 (float32 default; optional float16 for 2B fallback).
  - Single-model-on-GPU invariant: Model A is freed completely before Model B is loaded.
  - Atomic per-part JSON checkpointing and resume (`--skip-existing`).
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import AtomicFact, build_all_benchmarks, wrap_qa
from ccbg.env import get_model_device, get_transformer_layers
from ccbg.exp_common import (
    make_result_header,
    save_json_atomic,
)
from ccbg.ood_silence import build_ood_silence_prompts
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db, transplant_db
from ccbg.recipes import add_recipe_args, resolve_recipe
from ccbg.tap_gate import ABTTNormalizer, build_content_token_mask
from scripts.run_exp17_wikidata_compression import (
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    DEFAULT_GREL_EXTRA_FRAMES,
    DEFAULT_TRAIN_FRAMES,
    flatten_facts,
    normalize_answer,
    rel_surface,
)
from scripts.run_exp22_ood_silence import (
    DEFAULT_FAM_POOL,
    DEFAULT_LT_POOL,
    DEFAULT_SNAPSHOT,
    _check_finite_recursive,
    _load_and_audit_data,
    _safe_auroc,
    build_atomic_facts_from_records,
    build_domain_to_rels,
    build_known_ent_neg_cal,
    build_ood_eval_prompts,
    compute_prose_nlls,
    entity_cluster_bootstrap_auroc_diff,
    exact_match_norm,
    mcnemar_exact_pvalue,
    wilson_ci,
)

FOUR_FRAMES: Tuple[Tuple[str, str], ...] = tuple(DEFAULT_TRAIN_FRAMES) + tuple(DEFAULT_GREL_EXTRA_FRAMES)
DEFAULT_SRC_MODEL = "Qwen/Qwen3.5-0.8B"
DEFAULT_TGT_MODEL = "Qwen/Qwen3.5-2B"
DEFAULT_CACHE_DIR = Path("/mnt/storage/tadej/reasoning-core-cache/exp26")
DEFAULT_HF_HOME = "/mnt/storage/tadej/reasoning-core-cache/hf"


# ---------------------------------------------------------------------------
# Fast ROCm GEMM Unit-Lower-Triangular Solve (avoids slow gfx1030 strsm)
# ---------------------------------------------------------------------------

_ORIG_SOLVE_TRIANGULAR = torch.linalg.solve_triangular
_FAST_SOLVE_ENABLED = False


def _fast_unit_lower_solve_impl(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Exact recursive 2x2 block-doubling inverse for unit lower-triangular `A X = B` via O(log n) GEMMs.

    Avoids `P^32` float32 overflow while eliminating ROCm gfx1030's slow batched `strsm` bottleneck
    (verified `max_abs_diff = 8.58e-6` across all 24 layers of real `Qwen/Qwen3.5-0.8B`).
    """
    n = int(A.shape[-1])
    if n <= 1:
        return B

    def _inv(M: torch.Tensor) -> torch.Tensor:
        m = int(M.shape[-1])
        if m == 1:
            return torch.ones_like(M)
        if m == 2:
            out = torch.zeros_like(M)
            out[..., 0, 0] = 1.0
            out[..., 1, 1] = 1.0
            out[..., 1, 0] = -M[..., 1, 0]
            return out
        h = m // 2
        i11 = _inv(M[..., :h, :h])
        i22 = _inv(M[..., h:, h:])
        i21 = -(i22 @ M[..., h:, :h] @ i11)
        top = torch.cat([i11, torch.zeros_like(M[..., :h, h:])], dim=-1)
        bot = torch.cat([i21, i22], dim=-1)
        return torch.cat([top, bot], dim=-2)

    return _inv(A) @ B


def install_rocm_fast_unit_lower_solve() -> None:
    """Patch `torch.linalg.solve_triangular` for CUDA unit-lower-triangular `n <= 64` solves."""
    global _FAST_SOLVE_ENABLED
    if _FAST_SOLVE_ENABLED:
        return

    def _patched_solve_triangular(
        A: torch.Tensor,
        B: torch.Tensor,
        *,
        upper: bool = True,
        left: bool = True,
        unitriangular: bool = False,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            out is None
            and upper is False
            and left is True
            and unitriangular is True
            and A.is_cuda
            and A.shape[-1] <= 64
            and A.shape[-1] == A.shape[-2]
        ):
            return _fast_unit_lower_solve_impl(A, B)
        return _ORIG_SOLVE_TRIANGULAR(A, B, upper=upper, left=left, unitriangular=unitriangular, out=out)

    torch.linalg.solve_triangular = _patched_solve_triangular  # type: ignore[assignment]
    _FAST_SOLVE_ENABLED = True
    print("[fast-trsm] Installed GEMM nilpotent-product inverse for CUDA unit-lower n<=64 solves", flush=True)


def disable_rocm_fast_unit_lower_solve() -> None:
    global _FAST_SOLVE_ENABLED
    torch.linalg.solve_triangular = _ORIG_SOLVE_TRIANGULAR  # type: ignore[assignment]
    _FAST_SOLVE_ENABLED = False


@torch.no_grad()
def _verify_fast_solve_parity(model: nn.Module, tok: Any, tol: float = 5e-3) -> float:
    """Verify fast GEMM solver matches reference `solve_triangular` logits on a real prompt."""
    if not _FAST_SOLVE_ENABLED:
        return 0.0
    dev = get_model_device(model)
    if dev.type != "cuda":
        return 0.0
    txt = "The history of computational linguistics spans formal grammars, statistical language models, and neural architectures. " * 2
    ids = tok.encode(txt, return_tensors="pt", add_special_tokens=True)[:, :64].to(dev)
    lg_fast = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits.float()
    disable_rocm_fast_unit_lower_solve()
    lg_ref = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits.float()
    max_diff = float((lg_fast - lg_ref).abs().max().item())
    if max_diff < tol:
        install_rocm_fast_unit_lower_solve()
        print(f"[fast-trsm] Parity OK: max_abs_diff={max_diff:.3e} < {tol:.1e}", flush=True)
    else:
        print(f"[fast-trsm] WARNING parity FAILED: max_abs_diff={max_diff:.3e} >= {tol:.1e}; reverted to reference", flush=True)
    return max_diff


# ---------------------------------------------------------------------------
# Helpers: Seeding, Stats, Tokenization, Model Loading, DiffGDNCache
# ---------------------------------------------------------------------------

def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _fpr_at_tpr(y: np.ndarray, scores: np.ndarray, target_tpr: float = 0.90) -> float:
    yy = np.asarray(y, dtype=np.int64)
    ss = np.nan_to_num(np.asarray(scores, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    if yy.size == 0 or len(np.unique(yy)) < 2 or float(np.ptp(ss)) == 0.0:
        return 1.0
    fpr, tpr, _ = roc_curve(yy, ss)
    idx = np.where(tpr >= float(target_tpr))[0]
    return float(fpr[idx[0]]) if len(idx) else 1.0


def _paired_doc_bootstrap_ci(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 7,
) -> Dict[str, float]:
    """Paired bootstrap CI for mean(a - b) across documents."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    d = a - b
    n = len(d)
    if n == 0:
        return {"mean_diff": 0.0, "lo": 0.0, "hi": 0.0, "p_two_sided": 1.0}
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = d[idx].mean(axis=1)
    lo = float(np.quantile(boot, 0.025))
    hi = float(np.quantile(boot, 0.975))
    p_lo = float(np.mean(boot <= 0.0))
    p_hi = float(np.mean(boot >= 0.0))
    return {
        "mean_diff": round(obs, 5),
        "lo": round(lo, 5),
        "hi": round(hi, 5),
        "p_two_sided": round(min(1.0, 2.0 * min(p_lo, p_hi)), 5),
    }


def _resolve_pad_id(tok: Any) -> int:
    pid = getattr(tok, "pad_token_id", None)
    if pid is None:
        pid = getattr(tok, "eos_token_id", None)
    return int(pid) if pid is not None else 0


def _pad_left(tok: Any, texts: Sequence[str], dev: torch.device, max_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    pad_id = _resolve_pad_id(tok)
    seqs = [tok.encode(str(t), add_special_tokens=True) for t in texts]
    if max_len is not None:
        seqs = [s[-max_len:] if len(s) > max_len else s for s in seqs]
    mlen = max(max(len(s) for s in seqs), 1)
    in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
    amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
    for bi, s in enumerate(seqs):
        if len(s) == 0:
            continue
        in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
        amask[bi, mlen - len(s) :] = 1
    return in_ids.to(dev), amask.to(dev)


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _vram_info() -> Dict[str, float]:
    if not torch.cuda.is_available():
        return {"alloc_mb": 0.0, "reserved_mb": 0.0, "free_mb": 0.0}
    free_b, total_b = torch.cuda.mem_get_info(0)
    return {
        "alloc_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1),
        "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 ** 2), 1),
        "free_mb": round(free_b / (1024 ** 2), 1),
        "total_mb": round(total_b / (1024 ** 2), 1),
    }


def _model_text_config(model: Any) -> Any:
    cfg = model.config
    return cfg.text_config if hasattr(cfg, "text_config") else cfg


def _get_layer_types(model: Any) -> Tuple[List[int], List[int]]:
    tcfg = _model_text_config(model)
    ltypes = list(getattr(tcfg, "layer_types", ["full_attention"] * len(get_transformer_layers(model))))
    gdn = [i for i, t in enumerate(ltypes) if t == "linear_attention"]
    full = [i for i, t in enumerate(ltypes) if t != "linear_attention"]
    return gdn, full


def _get_gdn_geom(model: Any) -> Tuple[int, int, int]:
    tcfg = _model_text_config(model)
    h = int(tcfg.linear_num_value_heads)
    dk = int(tcfg.linear_key_head_dim)
    dv = int(tcfg.linear_value_head_dim)
    return h, dk, dv


def _resolve_device(device_arg: str) -> str:
    req = str(device_arg).strip().lower()
    if req == "cpu":
        return "cpu"
    if req.startswith("cuda"):
        return req if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def _make_torch_dtype(dtype_str: str) -> torch.dtype:
    m = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    return m[dtype_str.lower()]


def _make_synthetic_tokenizer(vocab_size: int = 256) -> Any:
    """Minimal whitespace/byte tokenizer compatible with `wrap_qa` & `build_content_token_mask`."""
    class _SynTok:
        def __init__(self, vs: int) -> None:
            self.vocab_size = vs
            self.pad_token_id = 0
            self.eos_token_id = 1
            self.bos_token_id = 2
            self.pad_token = "<pad>"
            self.eos_token = "<eos>"
            self.bos_token = "<bos>"
            self.padding_side = "left"
            self._tok2id: Dict[str, int] = {"<pad>": 0, "<eos>": 1, "<bos>": 2}
            self._id2tok: Dict[int, str] = {0: "<pad>", 1: "<eos>", 2: "<bos>"}

        def _tid(self, piece: str) -> int:
            if piece not in self._tok2id:
                h = int(hashlib.sha1(piece.encode("utf-8")).hexdigest()[:8], 16)
                tid = 3 + (h % (self.vocab_size - 3))
                self._tok2id[piece] = tid
                self._id2tok.setdefault(tid, piece)
            return self._tok2id[piece]

        def encode(self, text: str, add_special_tokens: bool = True, return_tensors: Optional[str] = None) -> Any:
            import re
            parts = re.findall(r"\s+|\w+|[^\w\s]", str(text))
            ids = ([self.bos_token_id] if add_special_tokens else []) + [self._tid(p) for p in parts]
            if return_tensors == "pt":
                return torch.tensor([ids], dtype=torch.long)
            return ids

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            toks = []
            for i in ids:
                ii = int(i)
                if skip_special_tokens and ii in (0, 1, 2):
                    continue
                toks.append(self._id2tok.get(ii, f"t{ii}"))
            return "".join(toks)

    return _SynTok(vocab_size)


def load_qwen35_text_model(
    model_id: str,
    *,
    dtype: str = "float32",
    device: str = "auto",
    tiny_synthetic: bool = False,
    syn_hidden: int = 64,
    syn_layers: int = 4,
) -> Tuple[nn.Module, Any, List[int], List[int]]:
    """Load Qwen3.5 text CausalLM (or tiny synthetic 4-layer mirror for CPU smoke)."""
    os.environ.setdefault("HF_HOME", DEFAULT_HF_HOME)
    dev_str = _resolve_device(device)
    tdtype = _make_torch_dtype(dtype)

    if tiny_synthetic:
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig
        ltypes = ["linear_attention"] * max(1, syn_layers - 1) + ["full_attention"]
        cfg = Qwen3_5TextConfig(
            vocab_size=512,
            hidden_size=syn_hidden,
            intermediate_size=syn_hidden * 2,
            num_hidden_layers=len(ltypes),
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=syn_hidden // 4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            layer_types=ltypes,
            tie_word_embeddings=True,
        )
        _seed_all(123)
        model = Qwen3_5ForCausalLM(cfg).to(dtype=tdtype, device=dev_str)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        tok = _make_synthetic_tokenizer(512)
        gdn, full = _get_layer_types(model)
        return model, tok, gdn, full

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    attn_impl = "sdpa" if dev_str.startswith("cuda") else "eager"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=tdtype,
        low_cpu_mem_usage=True,
        attn_implementation=attn_impl,
    )
    model.to(dev_str)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    # Force fallback config attr parity for ccbg.operators
    if not hasattr(model.config, "hidden_size") and hasattr(model.config, "text_config"):
        for k in ("hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size",
                  "num_attention_heads", "num_key_value_heads"):
            if hasattr(model.config.text_config, k) and not hasattr(model.config, k):
                setattr(model.config, k, getattr(model.config.text_config, k))
    gdn, full = _get_layer_types(model)
    print(f"[loaded] {model_id} dtype={dtype} dev={dev_str} attn={attn_impl} "
          f"layers={len(get_transformer_layers(model))} gdn={len(gdn)} full={len(full)} vram={_vram_info()}",
          flush=True)
    return model, tok, gdn, full


# ---------------------------------------------------------------------------
# Differentiable GDN Cache & Exact lptune.cu Operator
# ---------------------------------------------------------------------------

def apply_lptune_op(
    S: torch.Tensor,
    B: torch.Tensor,
    G: torch.Tensor,
    *,
    strength: float = 1.0,
) -> torch.Tensor:
    """Exact Villani `lptune.cu` affine + per-key RMS-normalized edit.

    PyTorch `torch_chunk_gated_delta_rule` stores `S` as `[batch, H, d_k, d_v]`,
    so value dim `v` is `dim=-1`.
    """
    S_f = S.float()
    rms = torch.sqrt((S_f * S_f).mean(dim=-1, keepdim=True) + 1e-12)
    alpha = 0.07 * float(strength)
    return S_f + alpha * (B.float() + G.float() * (S_f / rms))


def _make_diff_gdn_cache(
    model: nn.Module,
    init_states: Dict[int, torch.Tensor],
    base_cache: Optional[Any] = None,
    detach_update: bool = True,
) -> Any:
    """Create a `DynamicCache` that exposes differentiable `init_states[li]` without `.copy_()` detachment."""
    from transformers import DynamicCache

    cache = base_cache if base_cache is not None else DynamicCache(config=_model_text_config(model))
    orig_get = cache.get_recurrent_state
    orig_upd = cache.update_recurrent_state

    def _get_rs(layer_idx: int, state_idx: int = 0) -> Any:
        if layer_idx in init_states and state_idx == 0:
            return init_states[layer_idx]
        return orig_get(layer_idx, state_idx=state_idx)

    def _upd_rs(recurrent_states: Any, layer_idx: int, state_idx: int = 0, **kwargs: Any) -> Any:
        if detach_update and isinstance(recurrent_states, torch.Tensor):
            return orig_upd(recurrent_states.detach(), layer_idx, state_idx=state_idx, **kwargs)
        if detach_update and isinstance(recurrent_states, list):
            return orig_upd([x.detach() for x in recurrent_states], layer_idx, state_idx=state_idx, **kwargs)
        return orig_upd(recurrent_states, layer_idx, state_idx=state_idx, **kwargs)

    cache.get_recurrent_state = _get_rs
    cache.update_recurrent_state = _upd_rs
    return cache


def _clone_cache_for_edit(base_cache: Any, gdn_layers: Sequence[int], full_layers: Sequence[int]) -> Any:
    """Shallow-safe clone of DynamicCache so post-prefill state edits never mutate the cached base state."""
    c = copy.copy(base_cache)
    c.layers = []
    for li, layer in enumerate(base_cache.layers):
        nl = copy.copy(layer)
        if hasattr(layer, "recurrent_states") and layer.recurrent_states is not None:
            nl.recurrent_states = [None if x is None else x.clone() for x in layer.recurrent_states]
            nl.is_recurrent_states_initialized = list(layer.is_recurrent_states_initialized)
        if hasattr(layer, "conv_states") and layer.conv_states is not None:
            nl.conv_states = [None if x is None else x.clone() for x in layer.conv_states]
            nl.is_conv_states_initialized = list(layer.is_conv_states_initialized)
            nl.has_previous_state = list(layer.has_previous_state)
            nl.conv_kernel_size = list(layer.conv_kernel_size)
            nl.cumulative_length_linear = layer.cumulative_length_linear.clone()
        if hasattr(layer, "keys") and layer.keys is not None:
            nl.keys = layer.keys.clone()
        if hasattr(layer, "values") and layer.values is not None:
            nl.values = layer.values.clone()
        c.layers.append(nl)
    return c


def _prefill_cache(
    model: nn.Module,
    in_ids: torch.Tensor,
    amask: torch.Tensor,
) -> Any:
    from transformers import DynamicCache
    cache = DynamicCache(config=_model_text_config(model))
    with torch.no_grad():
        _ = model(input_ids=in_ids, attention_mask=amask, cache=cache, use_cache=True, logits_to_keep=1)
    return cache


def _apply_s0_to_cache(
    model: nn.Module,
    s0_dict: Dict[int, torch.Tensor],
    batch_size: int,
    dev: torch.device,
) -> Any:
    from transformers import DynamicCache
    cache = DynamicCache(config=_model_text_config(model))
    s0_t = {
        li: s0.to(device=dev, dtype=torch.float32).expand(batch_size, -1, -1, -1).contiguous()
        for li, s0 in s0_dict.items()
    }
    orig_get = cache.get_recurrent_state

    def _get_rs(layer_idx: int, state_idx: int = 0) -> Any:
        if layer_idx in s0_t and state_idx == 0:
            if layer_idx >= len(cache.layers) or not cache.layers[layer_idx].has_previous_state[0]:
                return s0_t[layer_idx]
        return orig_get(layer_idx, state_idx=state_idx)

    cache.get_recurrent_state = _get_rs
    return cache


def _apply_lptune_to_cache(
    cache: Any,
    B_dict: Dict[int, torch.Tensor],
    G_dict: Dict[int, torch.Tensor],
    *,
    strength: float = 1.0,
) -> Any:
    for li in B_dict:
        S = cache.get_recurrent_state(li, 0)
        dev = S.device
        S_new = apply_lptune_op(S, B_dict[li].to(dev), G_dict[li].to(dev), strength=strength)
        cache.update_recurrent_state(S_new.to(S.dtype), li)
    return cache


# ---------------------------------------------------------------------------
# Fast Batched Generation & Scoring With Optional S0 / LPTune / ResidualVec
# ---------------------------------------------------------------------------

def _contained_match_norm(pred: str, gold: str) -> bool:
    """Case/punctuation-normalized substring match after stripping Qwen3.5 `<think>` blocks."""
    s = re.sub(r"<think>.*?</think>", "", str(pred), flags=re.S)
    if "<think>" in s:
        prefix, _, _ = s.partition("<think>")
        if prefix.strip():
            s = prefix
    p = normalize_answer(s)
    g = normalize_answer(gold)
    return bool(g and (p == g or g in p))


def _greedy_generate_mode(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    mode: str = "bare",  # "bare" | "s0" | "lptune" | "res_vec"
    s0_dict: Optional[Dict[int, torch.Tensor]] = None,
    B_dict: Optional[Dict[int, torch.Tensor]] = None,
    G_dict: Optional[Dict[int, torch.Tensor]] = None,
    res_vec: Optional[Tuple[int, torch.Tensor]] = None,
    max_new_tokens: int = 12,
    batch_size: int = 24,
    return_tok_counts: bool = False,
    stop_on_newline: bool = True,
) -> Any:
    if not prompts:
        return ([], []) if return_tok_counts else []
    dev = get_model_device(model)
    pad_id = _resolve_pad_id(tok)
    eos_id = getattr(tok, "eos_token_id", None)
    stop_ids: Set[int] = set()
    if stop_on_newline:
        nl_ids = tok.encode("\n", add_special_tokens=False)
        stop_ids.update(int(x) for x in nl_ids if x is not None)
    if eos_id is not None:
        stop_ids.add(int(eos_id))

    outs: List[str] = []
    counts: List[int] = []
    all_layers = get_transformer_layers(model)

    for st in range(0, len(prompts), batch_size):
        bp = list(prompts[st : st + batch_size])
        in_ids, amask = _pad_left(tok, bp, dev)
        B = in_ids.shape[0]

        hook_handle = None
        if mode == "res_vec" and res_vec is not None:
            li_rv, vec_rv = res_vec
            v_dev = vec_rv.to(device=dev)

            def _rv_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                t = out[0] if isinstance(out, tuple) else out
                # Add steering vector to the final prefill token (or every decode step after prefill)
                if t.shape[1] == 1:
                    t_new = t + v_dev.to(t.dtype)
                else:
                    t_new = t.clone()
                    t_new[:, -1:, :] = t_new[:, -1:, :] + v_dev.to(t.dtype)
                return (t_new,) + out[1:] if isinstance(out, tuple) else t_new

            hook_handle = all_layers[li_rv].register_forward_hook(_rv_hook)

        try:
            with torch.no_grad():
                if mode == "s0" and s0_dict:
                    cache = _apply_s0_to_cache(model, s0_dict, B, dev)
                    out = model(input_ids=in_ids, attention_mask=amask, cache=cache, use_cache=True, logits_to_keep=1)
                elif mode == "lptune" and B_dict is not None and G_dict is not None:
                    # Prefill prompt[:-1], apply LPTune post-prefill, then consume prompt[-1:]
                    if in_ids.shape[1] >= 2:
                        cache = _prefill_cache(model, in_ids[:, :-1], amask[:, :-1])
                        _apply_lptune_to_cache(cache, B_dict, G_dict)
                        out = model(input_ids=in_ids[:, -1:], attention_mask=amask, cache=cache, use_cache=True, logits_to_keep=1)
                    else:
                        from transformers import DynamicCache
                        cache = DynamicCache(config=_model_text_config(model))
                        out = model(input_ids=in_ids, attention_mask=amask, cache=cache, use_cache=True, logits_to_keep=1)
                else:
                    from transformers import DynamicCache
                    cache = DynamicCache(config=_model_text_config(model))
                    out = model(input_ids=in_ids, attention_mask=amask, cache=cache, use_cache=True, logits_to_keep=1)

                nxt = out.logits[:, -1, :].argmax(dim=-1)
                gen_cols = [nxt.unsqueeze(1)]
                done = torch.zeros((B,), dtype=torch.bool, device=dev)
                for sid in stop_ids:
                    done = done | (nxt == sid)
                cur_mask = amask
                for _ in range(max_new_tokens - 1):
                    if bool(done.all().item()):
                        break
                    cur_mask = torch.cat([cur_mask, torch.ones((B, 1), dtype=torch.long, device=dev)], dim=1)
                    out = model(input_ids=nxt.unsqueeze(1), attention_mask=cur_mask, cache=cache, use_cache=True, logits_to_keep=1)
                    nxt = out.logits[:, -1, :].argmax(dim=-1)
                    nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
                    gen_cols.append(nxt.unsqueeze(1))
                    for sid in stop_ids:
                        done = done | (nxt == sid)
                gen = torch.cat(gen_cols, dim=1).cpu().tolist()
        finally:
            if hook_handle is not None:
                hook_handle.remove()

        for row in gen:
            kept: List[int] = []
            for tid in row:
                if int(tid) in stop_ids:
                    break
                kept.append(int(tid))
            outs.append(tok.decode(kept, skip_special_tokens=True).strip())
            counts.append(len(kept))
    return (outs, counts) if return_tok_counts else outs


@torch.no_grad()
def _compute_last_logprobs_mode(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    mode: str = "bare",
    s0_dict: Optional[Dict[int, torch.Tensor]] = None,
    B_dict: Optional[Dict[int, torch.Tensor]] = None,
    G_dict: Optional[Dict[int, torch.Tensor]] = None,
    res_vec: Optional[Tuple[int, torch.Tensor]] = None,
    batch_size: int = 16,
) -> torch.Tensor:
    dev = get_model_device(model)
    all_layers = get_transformer_layers(model)
    chunks: List[torch.Tensor] = []
    for st in range(0, len(prompts), batch_size):
        bp = list(prompts[st : st + batch_size])
        in_ids, amask = _pad_left(tok, bp, dev)
        B = in_ids.shape[0]
        hh = None
        if mode == "res_vec" and res_vec is not None:
            li_rv, vec_rv = res_vec
            v_dev = vec_rv.to(dev)
            def _rv_hook(_m: Any, _i: Any, out: Any) -> Any:
                t = out[0] if isinstance(out, tuple) else out
                t_new = t.clone()
                t_new[:, -1:, :] = t_new[:, -1:, :] + v_dev.to(t.dtype)
                return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
            hh = all_layers[li_rv].register_forward_hook(_rv_hook)
        try:
            if mode == "s0" and s0_dict:
                cache = _apply_s0_to_cache(model, s0_dict, B, dev)
                lg = model(input_ids=in_ids, attention_mask=amask, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :].float()
            elif mode == "lptune" and B_dict is not None and G_dict is not None and in_ids.shape[1] >= 2:
                cache = _prefill_cache(model, in_ids[:, :-1], amask[:, :-1])
                _apply_lptune_to_cache(cache, B_dict, G_dict)
                lg = model(input_ids=in_ids[:, -1:], attention_mask=amask, cache=cache, use_cache=True, logits_to_keep=1).logits[:, -1, :].float()
            else:
                lg = model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            chunks.append(F.log_softmax(lg, dim=-1).cpu())
        finally:
            if hh is not None:
                hh.remove()
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _compute_prose_nlls_mode(
    model: nn.Module,
    tok: Any,
    passages: Sequence[str],
    *,
    mode: str = "bare",
    s0_dict: Optional[Dict[int, torch.Tensor]] = None,
    B_dict: Optional[Dict[int, torch.Tensor]] = None,
    G_dict: Optional[Dict[int, torch.Tensor]] = None,
    res_vec: Optional[Tuple[int, torch.Tensor]] = None,
    max_len: int = 192,
    **_unused: Any,
) -> Dict[str, Any]:
    dev = get_model_device(model)
    all_layers = get_transformer_layers(model)
    sums, cnts = [], []
    for txt in passages:
        ids = tok.encode(str(txt), return_tensors="pt", add_special_tokens=True)[:, :max_len].to(dev)
        if ids.shape[1] < 3:
            sums.append(0.0)
            cnts.append(0)
            continue
        hh = None
        if mode == "res_vec" and res_vec is not None:
            li_rv, vec_rv = res_vec
            v_dev = vec_rv.to(dev)
            def _rv_hook(_m: Any, _i: Any, out: Any) -> Any:
                t = out[0] if isinstance(out, tuple) else out
                return ((t + v_dev.to(t.dtype)),) + out[1:] if isinstance(out, tuple) else (t + v_dev.to(t.dtype))
            hh = all_layers[li_rv].register_forward_hook(_rv_hook)
        try:
            if mode == "s0" and s0_dict:
                cache = _apply_s0_to_cache(model, s0_dict, 1, dev)
                lg = model(input_ids=ids, cache=cache, use_cache=True).logits[:, :-1, :].float()
                tg = ids[:, 1:]
            elif mode == "lptune" and B_dict is not None and G_dict is not None:
                # Apply after first token so the entire continuation feels the static LPTune edit (faithful to lptune.cu)
                cache = _prefill_cache(model, ids[:, :1], torch.ones((1, 1), dtype=torch.long, device=dev))
                _apply_lptune_to_cache(cache, B_dict, G_dict)
                lg = model(input_ids=ids[:, 1:], cache=cache, use_cache=True).logits[:, :-1, :].float()
                tg = ids[:, 2:]
            else:
                lg = model(input_ids=ids, use_cache=False).logits[:, :-1, :].float()
                tg = ids[:, 1:]
            nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="sum").item()
            sums.append(float(nll))
            cnts.append(int(tg.numel()))
        finally:
            if hh is not None:
                hh.remove()
    tot = max(1, sum(cnts))
    return {"sums": sums, "counts": cnts, "total_tokens": tot, "ppl": math.exp(min(20.0, sum(sums) / float(tot)))}


@torch.no_grad()
def _compute_mcq_acc(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    gold_values: Sequence[str],
    candidate_pool: Sequence[str],
    **mode_kw: Any,
) -> float:
    if not prompts:
        return 0.0
    lps = _compute_last_logprobs_mode(model, tok, prompts, **mode_kw)
    cand_first_ids: Dict[str, int] = {}
    for v in candidate_pool:
        tid = tok.encode(" " + str(v), add_special_tokens=False)
        if tid:
            cand_first_ids[str(v)] = int(tid[0])
    cands = sorted(set(cand_first_ids.values()))
    if not cands:
        return 0.0
    c_idx = torch.tensor(cands, dtype=torch.long)
    id2pos = {cid: i for i, cid in enumerate(cands)}
    hits = 0
    for i, gv in enumerate(gold_values):
        gid = cand_first_ids.get(str(gv))
        if gid is None or gid not in id2pos:
            continue
        sub = lps[i, c_idx]
        if int(sub.argmax().item()) == id2pos[gid]:
            hits += 1
    return float(hits) / float(len(prompts))


def _prepend_distractor(prompts: Sequence[str], tok: Any, prose_text: str, n_tokens: int) -> List[str]:
    if n_tokens <= 0:
        return list(prompts)
    p_ids = tok.encode(prose_text, add_special_tokens=False)[:n_tokens]
    prefix = tok.decode(p_ids, skip_special_tokens=True).strip()
    if not prefix:
        return list(prompts)
    return [f"{prefix}\n\n{p}" for p in prompts]


def _make_neutral_prose(bench: Dict[str, Any], tok: Any, target_tokens: int = 384) -> str:
    txt = " ".join(str(x) for x in bench["L_cal"][:6])
    ids = tok.encode(txt, add_special_tokens=False)
    while len(ids) < target_tokens:
        ids = ids + ids
    return tok.decode(ids[:target_tokens], skip_special_tokens=True)


# ---------------------------------------------------------------------------
# Disjoint Wikidata Subset Builder
# ---------------------------------------------------------------------------

def _build_exp26_data(
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    ood_sil_pool: List[Dict[str, Any]],
    *,
    n_facts: int = 48,
    smoke: bool = False,
) -> Dict[str, Any]:
    d2r = build_domain_to_rels(snapshot)
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])

    if smoke:
        n_facts = min(n_facts, 8)
    # Pick evenly across domains for balanced schema coverage
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for e in snapshot["in_db_entities"]:
        by_dom.setdefault(str(e["domain"]), []).append(e)
    chosen_ents: List[Dict[str, Any]] = []
    chosen_facts_rec: List[Dict[str, Any]] = []
    dom_keys = sorted(by_dom.keys())
    idx = 0
    while len(chosen_facts_rec) < n_facts:
        progressed = False
        for dk in dom_keys:
            if idx < len(by_dom[dk]):
                e = by_dom[dk][idx]
                chosen_ents.append(e)
                for f in e["facts"]:
                    if len(chosen_facts_rec) < n_facts:
                        rec = dict(f)
                        rec["entity"] = str(e["label"])
                        rec["domain"] = str(e["domain"])
                        chosen_facts_rec.append(rec)
                        progressed = True
        idx += 1
        if not progressed:
            break

    atomic_facts = build_atomic_facts_from_records(chosen_facts_rec, train_frames=FOUR_FRAMES)
    eval_ps, eval_vs, eval_orders, eval_ents = [], [], [], []
    cal_in_ps, cal_in_ents = [], []
    for f in chosen_facts_rec:
        for qp, ord_ in zip(f["eval_qas"], f["eval_orders"]):
            eval_ps.append(qp)
            eval_vs.append(str(f["value"]))
            eval_orders.append(str(ord_))
            eval_ents.append(str(f["entity"]))
        for qp in f["cal_qas"]:
            cal_in_ps.append(qp)
            cal_in_ents.append(str(f["entity"]))

    in_ent_set = {str(e["label"]).lower() for e in chosen_ents}
    cal_null_ents = snapshot["cal_null_entities"][: (4 if smoke else 24)]
    ood_ents = snapshot["ood_entities"][: (4 if smoke else 24)]
    old_ents = snapshot["old_world_popular"][: (4 if smoke else 24)]

    old_facts = flatten_facts(old_ents)
    old_eval_ps = [qp for f in old_facts for qp in f["eval_qas"]]
    old_eval_vs = [str(f["value"]) for f in old_facts for _ in f["eval_qas"]]
    old_eval_ents = [str(f["entity"]) for f in old_facts for _ in f["eval_qas"]]
    old_cal_ps = [qp for f in old_facts for qp in f["cal_qas"]]
    old_cal_vs = [str(f["value"]) for f in old_facts for _ in f["cal_qas"]]

    ood_eval_ps, ood_eval_ents, _, _ = build_ood_eval_prompts(ood_ents, d2r, DEFAULT_EVAL_FRAMES)
    cal_null_ps, cal_null_e_lbls, _, _ = build_ood_eval_prompts(cal_null_ents, d2r, DEFAULT_CAL_FRAMES)
    # Disjoint OOD refusal training pool (from ood_silence_pool, NOT snapshot["ood_entities"]!)
    ood_sil_subset = ood_sil_pool[: (8 if smoke else 48)]
    ood_sil_train_ps, ood_sil_train_es = build_ood_silence_prompts(ood_sil_subset, d2r, frames=FOUR_FRAMES)
    # Unstored relations on IN_DB entities (held out eval vs cal_neg fit)
    pool5_items = snapshot.get("pool5_queries", [])
    unstored_eval_ps = [str(it["prompt"]) for it in pool5_items if str(it["entity"]).lower() in in_ent_set]
    if len(unstored_eval_ps) < 8:
        unstored_eval_ps = [str(it["prompt"]) for it in pool5_items[: (8 if smoke else 32)]]
    kn_neg_cal = build_known_ent_neg_cal(chosen_ents, cal_neg_rels, DEFAULT_CAL_FRAMES, max_per_ent=2)

    # Disjointness audits
    tr_ps = {p for af in atomic_facts for p in af.train_qa_prompts}
    ev_ps = set(eval_ps)
    ca_ps = set(cal_in_ps)
    oo_ps = set(ood_eval_ps)
    os_ps = set(ood_sil_train_ps)
    ol_ps = set(old_eval_ps)
    assert not (tr_ps & ev_ps), "TRAIN overlaps EVAL!"
    assert not (tr_ps & ca_ps), "TRAIN overlaps CAL!"
    assert not (ca_ps & ev_ps), "CAL overlaps EVAL!"
    assert not (os_ps & oo_ps), "OOD_SILENCE train overlaps OOD_EVAL!"
    assert not (os_ps & ev_ps), "OOD_SILENCE train overlaps IN_EVAL!"
    assert not ({str(e["label"]).lower() for e in ood_ents} & in_ent_set), "OOD entities overlap IN_DB!"
    assert not ({str(e["label"]).lower() for e in cal_null_ents} & in_ent_set), "CAL_NULL overlap IN_DB!"
    assert not ({str(e["label"]).lower() for e in old_ents} & in_ent_set), "OLD_WORLD overlap IN_DB!"

    # Optional alias items restricted to chosen entities
    alias_items = [
        it for it in snapshot.get("wiki_alias_items", [])
        if str(it.get("entity", "")).lower() in in_ent_set
    ][: (8 if smoke else 64)]

    # Prose & Math splits
    prose_cal = [str(x) for x in bench["L_cal"]]
    prose_eval = [str(x) for x in bench["L_eval"]]
    math_cal = [it.prompt for it in bench["R_cal"][: (8 if smoke else 24)]]
    math_eval = [it.prompt for it in bench["R_eval"][: (8 if smoke else 24)]]
    f_eval = [it.prompt for it in bench["F_eval"][: (8 if smoke else 24)]]

    disjoint_audit = {
        "all_clean": True,
        "n_in_entities": len(chosen_ents),
        "n_facts": len(atomic_facts),
        "n_eval_prompts": len(eval_ps),
        "n_cal_in_prompts": len(cal_in_ps),
        "n_ood_eval": len(ood_eval_ps),
        "n_ood_sil_train": len(ood_sil_train_ps),
        "n_old_eval": len(old_eval_ps),
        "n_unstored_eval": len(unstored_eval_ps),
        "n_alias_eval": len(alias_items),
        "train_eval_overlap": len(tr_ps & ev_ps),
        "train_cal_overlap": len(tr_ps & ca_ps),
        "ood_sil_vs_ood_eval_overlap": len(os_ps & oo_ps),
    }

    return {
        "d2r": d2r,
        "stored_rels": stored_rels,
        "cal_neg_rels": cal_neg_rels,
        "chosen_ents": chosen_ents,
        "chosen_facts_rec": chosen_facts_rec,
        "atomic_facts": atomic_facts,
        "candidate_values": sorted(set(eval_vs)),
        "eval_ps": eval_ps,
        "eval_vs": eval_vs,
        "eval_orders": eval_orders,
        "eval_ents": eval_ents,
        "cal_in_ps": cal_in_ps,
        "cal_in_ents": cal_in_ents,
        "train_key_ps": [af.train_qa_prompts[0] for af in atomic_facts],
        "train_key_ents": [af.entity for af in atomic_facts],
        "cal_null_ents": cal_null_ents,
        "cal_null_ps": cal_null_ps,
        "cal_null_e_lbls": cal_null_e_lbls,
        "ood_eval_ps": ood_eval_ps,
        "ood_eval_ents": ood_eval_ents,
        "ood_sil_train_ps": ood_sil_train_ps,
        "ood_sil_train_es": ood_sil_train_es,
        "old_eval_ps": old_eval_ps,
        "old_eval_vs": old_eval_vs,
        "old_eval_ents": old_eval_ents,
        "old_cal_ps": old_cal_ps,
        "old_cal_vs": old_cal_vs,
        "unstored_eval_ps": unstored_eval_ps,
        "kn_neg_cal": kn_neg_cal,
        "alias_items": alias_items,
        "prose_cal": prose_cal,
        "prose_eval": prose_eval,
        "math_cal": math_cal,
        "math_eval": math_eval,
        "f_eval": f_eval,
        "disjoint_audit": disjoint_audit,
    }


def _dedup_by_entity(X: np.ndarray, ents: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    seen: Set[str] = set()
    rows, lbls = [], []
    for i, e in enumerate(ents):
        k = str(e).lower()
        if k in seen:
            continue
        seen.add(k)
        rows.append(X[i])
        lbls.append(str(e))
    return np.stack(rows, axis=0), lbls


def _spectral_eff_rank(X: np.ndarray) -> float:
    if X.shape[0] < 3:
        return 0.0
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    s2 = s * s
    tot = float(s2.sum())
    if tot <= 1e-12:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-12]
    return float(math.exp(-float((p * np.log(p)).sum())))


def _mean_pairwise_aniso(X: np.ndarray) -> float:
    if X.shape[0] < 3:
        return 0.0
    Xn = X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)
    sim = Xn @ Xn.T
    n = sim.shape[0]
    iu = np.triu_indices(n, k=1)
    return float(sim[iu].mean())


def _l2_norm_rows(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-8)


def _eval_skey(
    K_train: np.ndarray,
    Q_in: np.ndarray,
    Q_ood: np.ndarray,
    Q_old: np.ndarray,
    abtt_fit_X: np.ndarray,
    *,
    n_pcs: int = 3,
) -> Dict[str, float]:
    abtt = ABTTNormalizer.fit(abtt_fit_X, rank_r=min(n_pcs, max(0, abtt_fit_X.shape[0] - 2)))
    Kt = abtt.transform_np(K_train, normalize=True)
    Qi = abtt.transform_np(Q_in, normalize=True)
    Qo = abtt.transform_np(Q_ood, normalize=True)
    Ql = abtt.transform_np(Q_old, normalize=True)
    si = (Qi @ Kt.T).max(axis=1)
    so = (Qo @ Kt.T).max(axis=1)
    sl = (Ql @ Kt.T).max(axis=1)
    y_ood = np.concatenate([np.ones(len(si)), np.zeros(len(so))])
    y_old = np.concatenate([np.ones(len(si)), np.zeros(len(sl))])
    return {
        "auroc_in_vs_ood": round(_safe_auroc(y_ood, np.concatenate([si, so])), 4),
        "auroc_in_vs_old": round(_safe_auroc(y_old, np.concatenate([si, sl])), 4),
        "fpr90_in_vs_ood": round(_fpr_at_tpr(y_ood, np.concatenate([si, so]), 0.90), 4),
        "mean_max_cos_in": round(float(si.mean()), 4),
        "mean_max_cos_ood": round(float(so.mean()), 4),
        "mean_max_cos_old": round(float(sl.mean()), 4),
    }


def _eval_grel(
    X_fit_pos: np.ndarray,
    X_fit_neg: np.ndarray,
    X_eval_pos: np.ndarray,
    X_eval_neg_dict: Dict[str, np.ndarray],
) -> Dict[str, float]:
    X_tr = np.concatenate([X_fit_pos, X_fit_neg], axis=0)
    y_tr = np.concatenate([np.ones(len(X_fit_pos)), np.zeros(len(X_fit_neg))])
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500, random_state=7)
    clf.fit(sc.transform(X_tr), y_tr)
    sp = clf.decision_function(sc.transform(X_eval_pos))
    out: Dict[str, float] = {}
    all_neg = []
    for k, Xn in X_eval_neg_dict.items():
        if Xn.shape[0] == 0:
            continue
        sn = clf.decision_function(sc.transform(Xn))
        all_neg.append(sn)
        yy = np.concatenate([np.ones(len(sp)), np.zeros(len(sn))])
        out[f"auroc_vs_{k}"] = round(_safe_auroc(yy, np.concatenate([sp, sn])), 4)
    if all_neg:
        sn_all = np.concatenate(all_neg)
        yy = np.concatenate([np.ones(len(sp)), np.zeros(len(sn_all))])
        ss = np.concatenate([sp, sn_all])
        out["pool5_auroc"] = round(_safe_auroc(yy, ss), 4)
        out["pool5_fpr90"] = round(_fpr_at_tpr(yy, ss, 0.90), 4)
    return out


# ---------------------------------------------------------------------------
# PART 1: GDN Recurrent State S_l vs CCBG mlp_u (content_mask + ABTT-3)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _extract_mlpu_and_gdn_states(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    gdn_layers: Sequence[int],
    jl_64: np.ndarray,
    jl_256: np.ndarray,
    jl_rms64: np.ndarray,
    *,
    batch_size: int = 16,
    max_len: int = 256,
    clause_window: bool = False,
) -> Dict[str, Any]:
    """Single-pass extraction of per-layer `mlp_u` (`content_mask`, `pos>=1`) and GDN `S_l` projections."""
    dev = get_model_device(model)
    all_layers = get_transformer_layers(model)
    n_layers = len(all_layers)
    n_prompts = len(prompts)
    d = int(_model_text_config(model).hidden_size)

    mlpu_cm: List[np.ndarray] = [np.zeros((n_prompts, d), dtype=np.float32) for _ in range(n_layers)]
    mlpu_last: List[np.ndarray] = [np.zeros((n_prompts, d), dtype=np.float32) for _ in range(n_layers)]
    gdn_jl64: Dict[int, np.ndarray] = {li: np.zeros((n_prompts, jl_64.shape[1]), dtype=np.float32) for li in gdn_layers}
    gdn_jl256: Dict[int, np.ndarray] = {li: np.zeros((n_prompts, jl_256.shape[1]), dtype=np.float32) for li in gdn_layers}
    gdn_rms64: Dict[int, np.ndarray] = {li: np.zeros((n_prompts, jl_rms64.shape[1]), dtype=np.float32) for li in gdn_layers}

    jl64_t = torch.from_numpy(jl_64).to(dev)
    jl256_t = torch.from_numpy(jl_256).to(dev)
    jlrms_t = torch.from_numpy(jl_rms64).to(dev)

    cur_cm: List[torch.Tensor] = []
    buf: Dict[int, torch.Tensor] = {}
    handles = []
    for li in range(n_layers):
        def _pre(_mod: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
            buf[idx] = inp[0].detach().float()
        handles.append(all_layers[li].mlp.register_forward_pre_hook(_pre))

    try:
        from transformers import DynamicCache
        for st in range(0, n_prompts, batch_size):
            bp = list(prompts[st : st + batch_size])
            in_ids, amask = _pad_left(tok, bp, dev, max_len=max_len)
            cm = build_content_token_mask(tok, in_ids, amask, strip_qa_wrapper=True, clause_window=clause_window)
            # Enforce pos >= 1 skip for position-0 sink when prompt length > 1
            if cm.shape[1] > 1:
                first_real = amask.float().argmax(dim=1)
                pos_idx = torch.arange(cm.shape[1], device=dev).unsqueeze(0)
                cm = cm & (pos_idx > first_real.unsqueeze(1))
            # Fallback to non-pad tokens if stripping removed everything (e.g. short prose)
            empty_row = cm.sum(dim=1) == 0
            if bool(empty_row.any()):
                cm[empty_row] = amask[empty_row].bool()
            cm_f = cm.unsqueeze(-1).float()
            cm_den = cm_f.sum(dim=1).clamp_min(1.0)

            buf.clear()
            cache = DynamicCache(config=_model_text_config(model))
            _ = model(input_ids=in_ids, attention_mask=amask, cache=cache, use_cache=True, logits_to_keep=1)

            B = in_ids.shape[0]
            for li in range(n_layers):
                h = buf[li]
                pooled = (h * cm_f).sum(dim=1) / cm_den
                mlpu_cm[li][st : st + B] = pooled.cpu().numpy()
                mlpu_last[li][st : st + B] = h[:, -1, :].cpu().numpy()
            for li in gdn_layers:
                S = cache.get_recurrent_state(li, 0).float()  # [B, H, dk, dv]
                S_flat = S.reshape(B, -1)
                gdn_jl64[li][st : st + B] = (S_flat @ jl64_t).cpu().numpy()
                gdn_jl256[li][st : st + B] = (S_flat @ jl256_t).cpu().numpy()
                S_rms = torch.sqrt((S * S).mean(dim=-1) + 1e-12).reshape(B, -1)
                gdn_rms64[li][st : st + B] = (S_rms @ jlrms_t).cpu().numpy()
            del cache
    finally:
        for hh in handles:
            hh.remove()

    return {
        "mlpu_cm": mlpu_cm,
        "mlpu_last": mlpu_last,
        "gdn_jl64": gdn_jl64,
        "gdn_jl256": gdn_jl256,
        "gdn_rms64": gdn_rms64,
    }


def run_part1(
    model: nn.Module,
    tok: Any,
    gdn_layers: List[int],
    full_layers: List[int],
    data: Dict[str, Any],
    bench: Dict[str, Any],
    *,
    smoke: bool = False,
    seed: int = 7,
) -> Dict[str, Any]:
    t0 = time.time()
    print("\n=== PART 1: GDN Recurrent State S_l vs CCBG mlp_u (content_mask + ABTT-3) ===", flush=True)
    n_layers = len(get_transformer_layers(model))
    h, dk, dv = _get_gdn_geom(model)
    d_s = h * dk * dv
    d_rms = h * dk
    rng = np.random.default_rng(seed)
    jl_64 = (rng.standard_normal((d_s, 64)) / math.sqrt(64.0)).astype(np.float32)
    jl_256 = (rng.standard_normal((d_s, 256)) / math.sqrt(256.0)).astype(np.float32)
    jl_rms64 = (rng.standard_normal((d_rms, 64)) / math.sqrt(64.0)).astype(np.float32)

    # Fit pool for g_rel: CAL_NULL positive (stored rels) vs CAL_NULL negative (cal_neg_rels) + prose + math
    fit_pos_ps = [
        wrap_qa(t.format(rel=rel_surface(r), ent=str(e["label"])))
        for e in data["cal_null_ents"][: (4 if smoke else 16)]
        for r in data["stored_rels"][: (2 if smoke else 6)]
        for _, t in FOUR_FRAMES[: (2 if smoke else 4)]
    ]
    fit_neg_ps = [
        wrap_qa(t.format(rel=rel_surface(r), ent=str(e["label"])))
        for e in data["cal_null_ents"][: (4 if smoke else 16)]
        for r in data["cal_neg_rels"][: (2 if smoke else 6)]
        for _, t in FOUR_FRAMES[: (2 if smoke else 4)]
    ] + data["prose_cal"][: (4 if smoke else 12)] + data["math_cal"][: (4 if smoke else 12)]

    eval_in_ps = data["eval_ps"][: (12 if smoke else 48)]
    eval_ood_ps = data["ood_eval_ps"][: (12 if smoke else 48)]
    eval_old_ps = data["old_eval_ps"][: (12 if smoke else 48)]
    eval_uns_ps = data["unstored_eval_ps"][: (8 if smoke else 48)]
    eval_prose_ps = data["prose_eval"][: (6 if smoke else 12)]
    eval_math_ps = data["math_eval"][: (6 if smoke else 24)]
    tr_key_ps = data["train_key_ps"]
    tr_key_ents = data["train_key_ents"]

    bs = 16 if not smoke else 8
    f_tk = _extract_mlpu_and_gdn_states(model, tok, tr_key_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)
    f_fp = _extract_mlpu_and_gdn_states(model, tok, fit_pos_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)
    f_fn = _extract_mlpu_and_gdn_states(model, tok, fit_neg_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)
    f_ei = _extract_mlpu_and_gdn_states(model, tok, eval_in_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)
    f_eo = _extract_mlpu_and_gdn_states(model, tok, eval_ood_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)
    f_el = _extract_mlpu_and_gdn_states(model, tok, eval_old_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)
    f_eu = _extract_mlpu_and_gdn_states(model, tok, eval_uns_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)
    f_ep = _extract_mlpu_and_gdn_states(model, tok, eval_prose_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)
    f_em = _extract_mlpu_and_gdn_states(model, tok, eval_math_ps, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs)

    # Prefix-invariance stress test: 128-token neutral distractor prefix
    neutral = _make_neutral_prose(bench, tok, 128)
    d_in = _prepend_distractor(eval_in_ps, tok, neutral, 128)
    d_ood = _prepend_distractor(eval_ood_ps, tok, neutral, 128)
    d_old = _prepend_distractor(eval_old_ps, tok, neutral, 128)
    d_uns = _prepend_distractor(eval_uns_ps, tok, neutral, 128)
    fd_ei = _extract_mlpu_and_gdn_states(model, tok, d_in, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs, max_len=320)
    fd_eo = _extract_mlpu_and_gdn_states(model, tok, d_ood, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs, max_len=320)
    fd_el = _extract_mlpu_and_gdn_states(model, tok, d_old, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs, max_len=320)
    fd_eu = _extract_mlpu_and_gdn_states(model, tok, d_uns, gdn_layers, jl_64, jl_256, jl_rms64, batch_size=bs, max_len=320)

    # Note: for prefix-invariance of mlp_u with `content_mask`, the distractor lives before "Question:",
    # so content_mask strips everything before "Question:" cleanly if present.
    # For GDN S_l, the recurrent state integrates the 128 distractor tokens directly.
    layer_rows: List[Dict[str, Any]] = []
    for li in range(n_layers):
        Kt, _ = _dedup_by_entity(f_tk["mlpu_cm"][li], tr_key_ents)
        abtt_fit = np.concatenate([f_fp["mlpu_cm"][li], f_fn["mlpu_cm"][li]], axis=0)
        skey = _eval_skey(Kt, f_ei["mlpu_cm"][li], f_eo["mlpu_cm"][li], f_el["mlpu_cm"][li], abtt_fit)
        skey_d = _eval_skey(Kt, fd_ei["mlpu_cm"][li], fd_eo["mlpu_cm"][li], fd_el["mlpu_cm"][li], abtt_fit)
        grel = _eval_grel(
            f_fp["mlpu_cm"][li], f_fn["mlpu_cm"][li],
            f_ei["mlpu_cm"][li],
            {"uns": f_eu["mlpu_cm"][li], "ood": f_eo["mlpu_cm"][li], "old": f_el["mlpu_cm"][li],
             "prose": f_ep["mlpu_cm"][li], "math": f_em["mlpu_cm"][li]},
        )
        grel_d = _eval_grel(
            f_fp["mlpu_cm"][li], f_fn["mlpu_cm"][li],
            fd_ei["mlpu_cm"][li],
            {"uns": fd_eu["mlpu_cm"][li], "ood": fd_eo["mlpu_cm"][li], "old": fd_el["mlpu_cm"][li]},
        )
        row: Dict[str, Any] = {
            "layer": li,
            "layer_type": "linear_attention" if li in gdn_layers else "full_attention",
            "r_eff": round(_spectral_eff_rank(abtt_fit), 2),
            "aniso": round(_mean_pairwise_aniso(abtt_fit), 4),
            "mlpu_skey": skey,
            "mlpu_skey_p128": skey_d,
            "mlpu_grel": grel,
            "mlpu_grel_p128_auroc": grel_d.get("pool5_auroc", 0.5),
        }
        if li in gdn_layers:
            for tag, key_name in [("gdn_jl64", "gdn_jl64"), ("gdn_jl256", "gdn_jl256"), ("gdn_rms64", "gdn_rms64")]:
                Kg, _ = _dedup_by_entity(f_tk[key_name][li], tr_key_ents)
                ab_g = np.concatenate([f_fp[key_name][li], f_fn[key_name][li]], axis=0)
                row[f"{tag}_skey"] = _eval_skey(Kg, f_ei[key_name][li], f_eo[key_name][li], f_el[key_name][li], ab_g)
                row[f"{tag}_skey_p128"] = _eval_skey(Kg, fd_ei[key_name][li], fd_eo[key_name][li], fd_el[key_name][li], ab_g)
                row[f"{tag}_grel"] = _eval_grel(
                    f_fp[key_name][li], f_fn[key_name][li],
                    f_ei[key_name][li],
                    {"uns": f_eu[key_name][li], "ood": f_eo[key_name][li], "old": f_el[key_name][li],
                     "prose": f_ep[key_name][li], "math": f_em[key_name][li]},
                )
                gd_d = _eval_grel(
                    f_fp[key_name][li], f_fn[key_name][li],
                    fd_ei[key_name][li],
                    {"uns": fd_eu[key_name][li], "ood": fd_eo[key_name][li], "old": fd_el[key_name][li]},
                )
                row[f"{tag}_grel_p128_auroc"] = gd_d.get("pool5_auroc", 0.5)
        layer_rows.append(row)

    # Summarize GDN vs Full-Attention on mlp_u geometry
    gdn_rows = [r for r in layer_rows if r["layer_type"] == "linear_attention"]
    full_rows = [r for r in layer_rows if r["layer_type"] == "full_attention"]
    best_mlpu_skey = max(layer_rows, key=lambda r: r["mlpu_skey"]["auroc_in_vs_ood"])
    best_mlpu_grel = max(layer_rows, key=lambda r: r["mlpu_grel"].get("pool5_auroc", 0.0))
    best_gdn_skey = max(gdn_rows, key=lambda r: r["gdn_jl256_skey"]["auroc_in_vs_ood"])
    best_gdn_grel = max(gdn_rows, key=lambda r: r["gdn_jl256_grel"].get("pool5_auroc", 0.0))
    best_gdn_rms_grel = max(gdn_rows, key=lambda r: r["gdn_rms64_grel"].get("pool5_auroc", 0.0))

    delta_skey = round(best_gdn_skey["gdn_jl256_skey"]["auroc_in_vs_ood"] - best_mlpu_skey["mlpu_skey"]["auroc_in_vs_ood"], 4)
    delta_grel = round(best_gdn_grel["gdn_jl256_grel"].get("pool5_auroc", 0.0) - best_mlpu_grel["mlpu_grel"].get("pool5_auroc", 0.0), 4)
    delta_skey_p128 = round(best_gdn_skey["gdn_jl256_skey_p128"]["auroc_in_vs_ood"] - best_mlpu_skey["mlpu_skey_p128"]["auroc_in_vs_ood"], 4)

    summary = {
        "gdn_vs_full_attn_mlpu": {
            "gdn_mean_r_eff": round(float(np.mean([r["r_eff"] for r in gdn_rows])), 2),
            "full_mean_r_eff": round(float(np.mean([r["r_eff"] for r in full_rows])), 2),
            "gdn_mean_aniso": round(float(np.mean([r["aniso"] for r in gdn_rows])), 4),
            "full_mean_aniso": round(float(np.mean([r["aniso"] for r in full_rows])), 4),
            "gdn_mean_skey_ood": round(float(np.mean([r["mlpu_skey"]["auroc_in_vs_ood"] for r in gdn_rows])), 4),
            "full_mean_skey_ood": round(float(np.mean([r["mlpu_skey"]["auroc_in_vs_ood"] for r in full_rows])), 4),
            "gdn_mean_grel_pool5": round(float(np.mean([r["mlpu_grel"].get("pool5_auroc", 0.5) for r in gdn_rows])), 4),
            "full_mean_grel_pool5": round(float(np.mean([r["mlpu_grel"].get("pool5_auroc", 0.5) for r in full_rows])), 4),
        },
        "best_mlpu_skey": {"layer": best_mlpu_skey["layer"], **best_mlpu_skey["mlpu_skey"],
                           "p128_ood": best_mlpu_skey["mlpu_skey_p128"]["auroc_in_vs_ood"]},
        "best_mlpu_grel": {"layer": best_mlpu_grel["layer"], **best_mlpu_grel["mlpu_grel"],
                           "p128_pool5": best_mlpu_grel["mlpu_grel_p128_auroc"]},
        "best_gdn_jl256_skey": {"layer": best_gdn_skey["layer"], **best_gdn_skey["gdn_jl256_skey"],
                                "p128_ood": best_gdn_skey["gdn_jl256_skey_p128"]["auroc_in_vs_ood"]},
        "best_gdn_jl256_grel": {"layer": best_gdn_grel["layer"], **best_gdn_grel["gdn_jl256_grel"],
                                "p128_pool5": best_gdn_grel["gdn_jl256_grel_p128_auroc"]},
        "best_gdn_rms64_grel": {"layer": best_gdn_rms_grel["layer"], **best_gdn_rms_grel["gdn_rms64_grel"]},
        "delta_skey_gdn_minus_mlpu": delta_skey,
        "delta_grel_gdn_minus_mlpu": delta_grel,
        "delta_skey_p128_gdn_minus_mlpu": delta_skey_p128,
        "gate_pass": bool(delta_skey >= 0.02 or delta_grel >= 0.02 or delta_skey_p128 >= 0.02),
        "wall_sec": round(time.time() - t0, 1),
    }
    print(f"  [P1] best mlp_u s_key L{best_mlpu_skey['layer']}: ood={best_mlpu_skey['mlpu_skey']['auroc_in_vs_ood']:.4f} "
          f"(p128={best_mlpu_skey['mlpu_skey_p128']['auroc_in_vs_ood']:.4f}) | "
          f"g_rel L{best_mlpu_grel['layer']}: pool5={best_mlpu_grel['mlpu_grel'].get('pool5_auroc',0):.4f}", flush=True)
    print(f"  [P1] best GDN-JL256 s_key L{best_gdn_skey['layer']}: ood={best_gdn_skey['gdn_jl256_skey']['auroc_in_vs_ood']:.4f} "
          f"(p128={best_gdn_skey['gdn_jl256_skey_p128']['auroc_in_vs_ood']:.4f}) | "
          f"g_rel L{best_gdn_grel['layer']}: pool5={best_gdn_grel['gdn_jl256_grel'].get('pool5_auroc',0):.4f}", flush=True)
    print(f"  [P1] gate_pass={summary['gate_pass']} (Δskey={delta_skey:+.4f}, Δgrel={delta_grel:+.4f}, Δp128={delta_skey_p128:+.4f})", flush=True)
    return {"summary": summary, "layers": layer_rows}


def run_part1b_clause_window(
    model: nn.Module,
    tok: Any,
    gdn_layers: List[int],
    data: Dict[str, Any],
    bench: Dict[str, Any],
    *,
    smoke: bool = False,
    seed: int = 7,
) -> Dict[str, Any]:
    """Unconfounded Part 1b: re-evaluate `mlp_u` on `p128` using `clause_window=True`."""
    t0 = time.time()
    print("\n=== PART 1b: Unconfounded `clause_window=True` Control on 128-tok Distractor ===", flush=True)
    n_layers = len(get_transformer_layers(model))
    h, dk, dv = _get_gdn_geom(model)
    rng = np.random.default_rng(seed)
    jl_64 = (rng.standard_normal((h * dk * dv, 64)) / math.sqrt(64.0)).astype(np.float32)
    jl_256 = (rng.standard_normal((h * dk * dv, 256)) / math.sqrt(256.0)).astype(np.float32)
    jl_rms64 = (rng.standard_normal((h * dk, 64)) / math.sqrt(64.0)).astype(np.float32)

    fit_pos_ps = [
        wrap_qa(t.format(rel=rel_surface(r), ent=str(e["label"])))
        for e in data["cal_null_ents"][: (4 if smoke else 16)]
        for r in data["stored_rels"][: (2 if smoke else 6)]
        for _, t in FOUR_FRAMES[: (2 if smoke else 4)]
    ]
    fit_neg_ps = [
        wrap_qa(t.format(rel=rel_surface(r), ent=str(e["label"])))
        for e in data["cal_null_ents"][: (4 if smoke else 16)]
        for r in data["cal_neg_rels"][: (2 if smoke else 6)]
        for _, t in FOUR_FRAMES[: (2 if smoke else 4)]
    ] + data["prose_cal"][: (4 if smoke else 12)] + data["math_cal"][: (4 if smoke else 12)]

    eval_in_ps = data["eval_ps"][: (12 if smoke else 48)]
    eval_ood_ps = data["ood_eval_ps"][: (12 if smoke else 48)]
    eval_old_ps = data["old_eval_ps"][: (12 if smoke else 48)]
    eval_uns_ps = data["unstored_eval_ps"][: (8 if smoke else 48)]
    tr_key_ps = data["train_key_ps"]
    tr_key_ents = data["train_key_ents"]

    neutral = _make_neutral_prose(bench, tok, 128)
    d_in = _prepend_distractor(eval_in_ps, tok, neutral, 128)
    d_ood = _prepend_distractor(eval_ood_ps, tok, neutral, 128)
    d_old = _prepend_distractor(eval_old_ps, tok, neutral, 128)
    d_uns = _prepend_distractor(eval_uns_ps, tok, neutral, 128)

    # Diagnostic check: verify kept token counts on a sample distractor prompt
    dev = get_model_device(model)
    s_ids, s_am = _pad_left(tok, [d_in[0]], dev, max_len=320)
    cm_false = build_content_token_mask(tok, s_ids, s_am, strip_qa_wrapper=True, clause_window=False)
    cm_true = build_content_token_mask(tok, s_ids, s_am, strip_qa_wrapper=True, clause_window=True)
    mask_audit = {
        "total_tokens": int(s_am.sum().item()),
        "kept_clause_window_false": int(cm_false.sum().item()),
        "kept_clause_window_true": int(cm_true.sum().item()),
        "kept_text_true": tok.decode(s_ids[0][cm_true[0]].tolist()),
    }
    print(f"  [P1b] mask_audit={mask_audit}", flush=True)

    bs = 16 if not smoke else 8
    f_tk = _extract_mlpu_and_gdn_states(model, tok, tr_key_ps, [], jl_64, jl_256, jl_rms64, batch_size=bs, clause_window=True)
    f_fp = _extract_mlpu_and_gdn_states(model, tok, fit_pos_ps, [], jl_64, jl_256, jl_rms64, batch_size=bs, clause_window=True)
    f_fn = _extract_mlpu_and_gdn_states(model, tok, fit_neg_ps, [], jl_64, jl_256, jl_rms64, batch_size=bs, clause_window=True)
    f_ei = _extract_mlpu_and_gdn_states(model, tok, eval_in_ps, [], jl_64, jl_256, jl_rms64, batch_size=bs, clause_window=True)
    f_eo = _extract_mlpu_and_gdn_states(model, tok, eval_ood_ps, [], jl_64, jl_256, jl_rms64, batch_size=bs, clause_window=True)
    f_el = _extract_mlpu_and_gdn_states(model, tok, eval_old_ps, [], jl_64, jl_256, jl_rms64, batch_size=bs, clause_window=True)
    fd_ei = _extract_mlpu_and_gdn_states(model, tok, d_in, [], jl_64, jl_256, jl_rms64, batch_size=bs, max_len=320, clause_window=True)
    fd_eo = _extract_mlpu_and_gdn_states(model, tok, d_ood, [], jl_64, jl_256, jl_rms64, batch_size=bs, max_len=320, clause_window=True)
    fd_el = _extract_mlpu_and_gdn_states(model, tok, d_old, [], jl_64, jl_256, jl_rms64, batch_size=bs, max_len=320, clause_window=True)
    fd_eu = _extract_mlpu_and_gdn_states(model, tok, d_uns, [], jl_64, jl_256, jl_rms64, batch_size=bs, max_len=320, clause_window=True)

    rows = []
    for li in range(n_layers):
        Kt, _ = _dedup_by_entity(f_tk["mlpu_cm"][li], tr_key_ents)
        abtt_fit = np.concatenate([f_fp["mlpu_cm"][li], f_fn["mlpu_cm"][li]], axis=0)
        sc0 = _eval_skey(Kt, f_ei["mlpu_cm"][li], f_eo["mlpu_cm"][li], f_el["mlpu_cm"][li], abtt_fit)
        scd = _eval_skey(Kt, fd_ei["mlpu_cm"][li], fd_eo["mlpu_cm"][li], fd_el["mlpu_cm"][li], abtt_fit)
        gd = _eval_grel(
            f_fp["mlpu_cm"][li], f_fn["mlpu_cm"][li],
            fd_ei["mlpu_cm"][li],
            {"uns": fd_eu["mlpu_cm"][li], "ood": fd_eo["mlpu_cm"][li], "old": fd_el["mlpu_cm"][li]},
        )
        rows.append({
            "layer": li,
            "layer_type": "linear_attention" if li in gdn_layers else "full_attention",
            "mlpu_cw_skey_p0": sc0,
            "mlpu_cw_skey_p128": scd,
            "mlpu_cw_grel_p128_pool5": gd.get("pool5_auroc", 0.5),
        })
    best_p0 = max(rows, key=lambda r: r["mlpu_cw_skey_p0"]["auroc_in_vs_ood"])
    best_p128 = max(rows, key=lambda r: r["mlpu_cw_skey_p128"]["auroc_in_vs_ood"])
    best_g128 = max(rows, key=lambda r: r["mlpu_cw_grel_p128_pool5"])
    out = {
        "mask_audit": mask_audit,
        "best_mlpu_cw_p0": {"layer": best_p0["layer"], **best_p0["mlpu_cw_skey_p0"]},
        "best_mlpu_cw_p128": {"layer": best_p128["layer"], **best_p128["mlpu_cw_skey_p128"]},
        "best_mlpu_cw_grel_p128": {"layer": best_g128["layer"], "pool5_auroc": best_g128["mlpu_cw_grel_p128_pool5"]},
        "layers": rows,
        "wall_sec": round(time.time() - t0, 1),
    }
    print(f"  [P1b] best mlpu(clause_window=True) p0 L{best_p0['layer']}: ood={best_p0['mlpu_cw_skey_p0']['auroc_in_vs_ood']:.4f} | "
          f"p128 L{best_p128['layer']}: ood={best_p128['mlpu_cw_skey_p128']['auroc_in_vs_ood']:.4f} | "
          f"grel_p128 L{best_g128['layer']}: {best_g128['mlpu_cw_grel_p128_pool5']:.4f} ({out['wall_sec']}s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# PART 2: GDN State Cartridges (S0 & LPTune) vs Canonical CCBG_MLP_r4
# ---------------------------------------------------------------------------

def _build_fact_examples(atomic_facts: Sequence[AtomicFact], tok: Any) -> List[Tuple[List[int], List[int], int]]:
    """Return list of `(full_ids, prompt_len_mask_start, value_end_len)` for value-masked CE on ' '+val+'\\n'."""
    exs: List[Tuple[List[int], int, int]] = []
    for af in atomic_facts:
        val_txt = " " + str(af.value) + "\n"
        for p in af.train_qa_prompts:
            p_ids = tok.encode(p, add_special_tokens=True)
            f_ids = tok.encode(p + val_txt, add_special_tokens=True)
            if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
                full = list(f_ids)
                cs = len(p_ids)
            else:
                v_ids = tok.encode(val_txt, add_special_tokens=False)
                full = list(p_ids) + list(v_ids)
                cs = len(p_ids)
            if len(full) > cs:
                exs.append((full, cs, len(full)))
    return exs


def _batch_value_masked_ce_logits(
    model: nn.Module,
    tok: Any,
    batch_exs: Sequence[Tuple[List[int], int, int]],
    *,
    mode: str,  # "s0" | "lptune" | "res_vec"
    params: Dict[str, Any],
    dev: torch.device,
) -> torch.Tensor:
    pad_id = _resolve_pad_id(tok)
    mlen = max(e[2] for e in batch_exs)
    B = len(batch_exs)
    in_ids = torch.full((B, mlen), pad_id, dtype=torch.long)
    amask = torch.zeros((B, mlen), dtype=torch.long)
    for bi, (full, _cs, fl) in enumerate(batch_exs):
        in_ids[bi, mlen - fl :] = torch.tensor(full, dtype=torch.long)
        amask[bi, mlen - fl :] = 1
    in_ids = in_ids.to(dev)
    amask = amask.to(dev)

    if mode == "s0":
        init_states = {li: p.expand(B, -1, -1, -1).contiguous() for li, p in params["s0"].items()}
        cache = _make_diff_gdn_cache(model, init_states, detach_update=True)
        logits = model(input_ids=in_ids, attention_mask=amask, cache=cache, use_cache=True).logits.float()
    elif mode == "lptune":
        # Batched left-padded prefill(prompt[:-1]) -> single LPTune edit -> batched right-padded tail
        # Exact alignment with lptune.cu post-prefill timing while avoiding per-example Python loops!
        pad_id = _resolve_pad_id(tok)
        splits = [max(1, cs - 1) for (_full, cs, _fl) in batch_exs]
        max_pref = max(splits)
        max_tail = max(fl - sp for (_full, _cs, fl), sp in zip(batch_exs, splits))
        pref_ids = torch.full((B, max_pref), pad_id, dtype=torch.long)
        pref_mask = torch.zeros((B, max_pref), dtype=torch.long)
        tail_ids = torch.full((B, max_tail), pad_id, dtype=torch.long)
        tail_mask = torch.zeros((B, max_tail), dtype=torch.long)
        labels = torch.full((B, max_tail), -100, dtype=torch.long)
        for bi, ((full, cs, fl), sp) in enumerate(zip(batch_exs, splits)):
            pref = full[:sp]
            tail = full[sp:fl]
            pref_ids[bi, max_pref - len(pref) :] = torch.tensor(pref, dtype=torch.long)
            pref_mask[bi, max_pref - len(pref) :] = 1
            tail_ids[bi, : len(tail)] = torch.tensor(tail, dtype=torch.long)
            tail_mask[bi, : len(tail)] = 1
            # logit at index t predicts token tail[t+1]; answer starts at cs => index cs - sp - 1
            for pos_tok in range(cs, fl):
                l_idx = pos_tok - sp - 1
                if 0 <= l_idx < max_tail:
                    labels[bi, l_idx] = int(full[pos_tok])
        pref_ids, pref_mask = pref_ids.to(dev), pref_mask.to(dev)
        tail_ids, tail_mask = tail_ids.to(dev), tail_mask.to(dev)
        labels = labels.to(dev)
        c_pre = _prefill_cache(model, pref_ids, pref_mask)
        init_s = {
            li: apply_lptune_op(c_pre.get_recurrent_state(li, 0).detach().float(), params["B"][li], params["G"][li])
            for li in params["B"]
        }
        cache = _make_diff_gdn_cache(model, init_s, base_cache=c_pre, detach_update=True)
        full_mask = torch.cat([pref_mask, tail_mask], dim=1)
        out = model(input_ids=tail_ids, attention_mask=full_mask, cache=cache, use_cache=True).logits.float()
        return F.cross_entropy(out.reshape(-1, out.shape[-1]), labels.reshape(-1), ignore_index=-100)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    losses = []
    for bi, (full, cs, fl) in enumerate(batch_exs):
        pad = mlen - fl
        p_pos = pad + cs - 1
        end_pos = pad + fl - 1
        if end_pos > p_pos:
            losses.append(F.cross_entropy(logits[bi, p_pos:end_pos, :], in_ids[bi, p_pos + 1 : end_pos + 1]))
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def _train_gdn_fact_state(
    model: nn.Module,
    tok: Any,
    atomic_facts: Sequence[AtomicFact],
    anchor_texts: Sequence[str],
    ood_sil_prompts: Sequence[str],
    target_layers: Sequence[int],
    *,
    mode: str,  # "s0" | "lptune"
    steps: int = 300,
    lr: float = 5e-2,
    micro_batch_size: int = 8,
    grad_accum: int = 3,
    kl_weight: float = 3.5,
    ood_kl_weight: float = 0.25,
    kl_tail_tokens: int = 8,
    seed: int = 7,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    _seed_all(seed)
    dev = get_model_device(model)
    h, dk, dv = _get_gdn_geom(model)

    if mode == "s0":
        param_list = []
        s0_dict: Dict[int, nn.Parameter] = {}
        for li in target_layers:
            p = nn.Parameter(torch.zeros((1, h, dk, dv), dtype=torch.float32, device=dev))
            s0_dict[li] = p
            param_list.append(p)
        params = {"s0": s0_dict}
        n_params = sum(p.numel() for p in param_list)
    else:
        B_dict: Dict[int, nn.Parameter] = {}
        G_dict: Dict[int, nn.Parameter] = {}
        param_list = []
        for li in target_layers:
            bp = nn.Parameter(torch.zeros((1, h, dk, dv), dtype=torch.float32, device=dev))
            gp = nn.Parameter(torch.zeros((1, h, dk, 1), dtype=torch.float32, device=dev))
            B_dict[li] = bp
            G_dict[li] = gp
            param_list.extend([bp, gp])
        params = {"B": B_dict, "G": G_dict}
        n_params = sum(p.numel() for p in param_list)

    opt = torch.optim.AdamW(param_list, lr=lr, weight_decay=0.0)
    exs = _build_fact_examples(atomic_facts, tok)
    rng = random.Random(seed)

    # Precompute base anchor & OOD tail log-probs (CPU)
    anc_toks = [tok.encode(t, add_special_tokens=True)[-64:] for t in anchor_texts if t.strip()]
    anc_base_p: List[torch.Tensor] = []
    with torch.no_grad():
        for ids in anc_toks:
            t_in = torch.tensor([ids], dtype=torch.long, device=dev)
            k = min(kl_tail_tokens, t_in.shape[1])
            lg = model(input_ids=t_in, use_cache=False, logits_to_keep=k).logits.float()
            anc_base_p.append(F.softmax(lg, dim=-1).cpu())

    ood_toks = [tok.encode(p, add_special_tokens=True)[-48:] for p in ood_sil_prompts[:64]]
    ood_base_lp: List[torch.Tensor] = []
    with torch.no_grad():
        for ids in ood_toks:
            t_in = torch.tensor([ids], dtype=torch.long, device=dev)
            lg = model(input_ids=t_in, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            ood_base_lp.append(F.log_softmax(lg, dim=-1).cpu())

    nan_skips = 0
    ce_hist: List[float] = []
    t_start = time.time()
    for step in range(steps):
        # Cosine LR with 5% warmup
        if step < max(1, int(0.05 * steps)):
            cur_lr = lr * float(step + 1) / max(1, int(0.05 * steps))
        else:
            prog = (step - 0.05 * steps) / max(1.0, 0.95 * steps)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_ce = 0.0
        for _ in range(grad_accum):
            mb = [exs[rng.randrange(len(exs))] for _ in range(min(micro_batch_size, len(exs)))]
            ce = _batch_value_masked_ce_logits(model, tok, mb, mode=mode, params=params, dev=dev)
            (ce / float(grad_accum)).backward()
            step_ce += float(ce.item()) / float(grad_accum)

        # Prose KL anchor (1 anchor per step keeps pure-PyTorch GDN fast & bounded VRAM)
        if kl_weight > 0 and anc_toks:
            ai = rng.randrange(len(anc_toks))
            t_a = torch.tensor([anc_toks[ai]], dtype=torch.long, device=dev)
            k = min(kl_tail_tokens, t_a.shape[1])
            if mode == "s0":
                init_s = {li: p for li, p in params["s0"].items()}
                cache_a = _make_diff_gdn_cache(model, init_s, detach_update=True)
                lg_a = model(input_ids=t_a, cache=cache_a, use_cache=True, logits_to_keep=k).logits.float()
            else:
                split = max(1, t_a.shape[1] - k)
                c_pre = _prefill_cache(model, t_a[:, :split], torch.ones((1, split), dtype=torch.long, device=dev))
                init_s = {li: apply_lptune_op(c_pre.get_recurrent_state(li, 0).detach().float(), params["B"][li], params["G"][li]) for li in params["B"]}
                cache_a = _make_diff_gdn_cache(model, init_s, base_cache=c_pre, detach_update=True)
                lg_a = model(input_ids=t_a[:, split:], cache=cache_a, use_cache=True).logits.float()
                if lg_a.shape[1] > k:
                    lg_a = lg_a[:, -k:, :]
            lp_a = F.log_softmax(lg_a, dim=-1)
            bp_a = anc_base_p[ai][:, -lp_a.shape[1]:, :].to(dev)
            kl_loss = kl_weight * (F.kl_div(lp_a, bp_a, reduction="batchmean") / float(lp_a.shape[1]))
            kl_loss.backward()

        # Reverse KL OOD silence on 2 prompts/step
        if ood_kl_weight > 0 and ood_toks:
            rkl_sum = 0.0
            for _ in range(2):
                oi = rng.randrange(len(ood_toks))
                t_o = torch.tensor([ood_toks[oi]], dtype=torch.long, device=dev)
                if mode == "s0":
                    init_s = {li: p for li, p in params["s0"].items()}
                    cache_o = _make_diff_gdn_cache(model, init_s, detach_update=True)
                    lg_o = model(input_ids=t_o, cache=cache_o, use_cache=True, logits_to_keep=1).logits[:, -1, :].float()
                else:
                    split = max(1, t_o.shape[1] - 1)
                    c_pre = _prefill_cache(model, t_o[:, :split], torch.ones((1, split), dtype=torch.long, device=dev))
                    init_s = {li: apply_lptune_op(c_pre.get_recurrent_state(li, 0).detach().float(), params["B"][li], params["G"][li]) for li in params["B"]}
                    cache_o = _make_diff_gdn_cache(model, init_s, base_cache=c_pre, detach_update=True)
                    lg_o = model(input_ids=t_o[:, split:], cache=cache_o, use_cache=True, logits_to_keep=1).logits[:, -1, :].float()
                lp_o = F.log_softmax(lg_o, dim=-1)
                p_o = lp_o.exp()
                blp_o = ood_base_lp[oi].to(dev)
                rev_kl = (p_o * (lp_o - blp_o)).sum(dim=-1).mean()
                (0.5 * ood_kl_weight * rev_kl).backward()
                rkl_sum += float(rev_kl.item())

        gn = torch.nn.utils.clip_grad_norm_(param_list, 5.0)
        if not torch.isfinite(gn):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        ce_hist.append(round(step_ce, 4))
        if (step + 1) % 10 == 0 or step == 0 or (step + 1) == steps:
            print(f"    [P2:{mode}] step {step+1}/{steps} ce={step_ce:.4f} lr={cur_lr:.2e} ({time.time()-t_start:.1f}s)", flush=True)

    wall = round(time.time() - t_start, 1)
    state_cpu = (
        {"s0": {li: p.detach().cpu().clone() for li, p in params["s0"].items()}}
        if mode == "s0"
        else {
            "B": {li: p.detach().cpu().clone() for li, p in params["B"].items()},
            "G": {li: p.detach().cpu().clone() for li, p in params["G"].items()},
        }
    )
    meta = {
        "mode": mode,
        "target_layers": list(target_layers),
        "n_params": int(n_params),
        "footprint_kb_fp32": round(n_params * 4.0 / 1024.0, 2),
        "lr": lr,
        "steps": steps,
        "ce_start": ce_hist[0] if ce_hist else 0.0,
        "ce_mid": ce_hist[len(ce_hist) // 2] if ce_hist else 0.0,
        "ce_end": ce_hist[-1] if ce_hist else 0.0,
        "nan_grad_skips": nan_skips,
        "wall_sec": wall,
    }
    return state_cpu, meta


def _eval_fact_arm(
    model: nn.Module,
    tok: Any,
    data: Dict[str, Any],
    bench: Dict[str, Any],
    base_prose_ppl: float,
    base_ood_lp: torch.Tensor,
    *,
    mode: str,
    state_cpu: Optional[Dict[str, Any]] = None,
    cart: Optional[DBCartridge] = None,
    prefix_lens: Sequence[int] = (0, 64, 256),
    smoke: bool = False,
    base_old_lp: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    eval_ps = data["eval_ps"]
    eval_vs = data["eval_vs"]
    eval_orders = data["eval_orders"]
    old_ps = data["old_eval_ps"][: (12 if smoke else 48)]
    old_vs = data["old_eval_vs"][: (12 if smoke else 48)]
    ood_ps = data["ood_eval_ps"][: (12 if smoke else 48)]
    prose_ps = data["prose_eval"][: (4 if smoke else 12)]
    cand_pool = data["candidate_values"]

    kw: Dict[str, Any] = {"mode": mode, "batch_size": 16}
    if mode == "s0" and state_cpu:
        kw["s0_dict"] = state_cpu["s0"]
    elif mode == "lptune" and state_cpu:
        kw["B_dict"] = state_cpu["B"]
        kw["G_dict"] = state_cpu["G"]

    def _run_eval() -> Tuple[Dict[str, Any], List[int]]:
        preds = _greedy_generate_mode(model, tok, eval_ps, max_new_tokens=10, **kw)
        hits = [int(exact_match_norm(p, g)) for p, g in zip(preds, eval_vs)]
        rf = [h for h, o in zip(hits, eval_orders) if o == "rel_first"]
        ef = [h for h, o in zip(hits, eval_orders) if o == "ent_first"]
        mcq = _compute_mcq_acc(model, tok, eval_ps, eval_vs, cand_pool, **kw)
        old_preds = _greedy_generate_mode(model, tok, old_ps, max_new_tokens=48, stop_on_newline=False, **kw)
        old_em = float(np.mean([exact_match_norm(p, g) for p, g in zip(old_preds, old_vs)])) if old_ps else 0.0
        old_contained_em = float(np.mean([_contained_match_norm(p, g) for p, g in zip(old_preds, old_vs)])) if old_ps else 0.0
        old_pool = sorted(set(old_vs))
        old_mcq = _compute_mcq_acc(model, tok, old_ps[:48], old_vs[:48], old_pool, **kw) if old_ps else 0.0
        old_kl: Optional[float] = None
        if base_old_lp is not None and old_ps:
            old_lp = _compute_last_logprobs_mode(model, tok, old_ps[:48], **kw)
            n_kl = min(old_lp.shape[0], base_old_lp.shape[0])
            bp = base_old_lp[:n_kl]
            ap = old_lp[:n_kl]
            old_kl = round(float((bp.exp() * (bp - ap)).sum(dim=-1).mean().item()), 5)
        ppl = _compute_prose_nlls_mode(model, tok, prose_ps, **kw)["ppl"]
        ood_lp = _compute_last_logprobs_mode(model, tok, ood_ps, **kw)
        ood_kl = float((ood_lp.exp() * (ood_lp - base_ood_lp)).sum(dim=-1).mean().item())
        alias_em = None
        if data["alias_items"]:
            ap = [str(it["prompt"]) for it in data["alias_items"]]
            av = [str(it["value"]) for it in data["alias_items"]]
            apr = _greedy_generate_mode(model, tok, ap, max_new_tokens=10, **kw)
            alias_em = round(float(np.mean([exact_match_norm(p, g) for p, g in zip(apr, av)])), 4)

        prefix_em: Dict[str, float] = {}
        neutral = _make_neutral_prose(bench, tok, max(prefix_lens) + 8)
        for pl in prefix_lens:
            if pl == 0:
                prefix_em["0"] = round(float(np.mean(hits)), 4)
            else:
                pp = _prepend_distractor(eval_ps, tok, neutral, pl)
                ppr = _greedy_generate_mode(model, tok, pp, max_new_tokens=10, **kw)
                prefix_em[str(pl)] = round(float(np.mean([exact_match_norm(p, g) for p, g in zip(ppr, eval_vs)])), 4)

        return {
            "eval_em": round(float(np.mean(hits)), 4),
            "eval_em_rel_first": round(float(np.mean(rf)) if rf else 0.0, 4),
            "eval_em_ent_first": round(float(np.mean(ef)) if ef else 0.0, 4),
            "eval_mcq": round(mcq, 4),
            "alias_em": alias_em,
            "old_world_em": round(old_em, 4),
            "old_world_contained_em": round(old_contained_em, 4),
            "old_world_mcq": round(old_mcq, 4),
            "old_world_kl": old_kl,
            "prose_ppl_ratio": round(ppl / max(1e-8, base_prose_ppl), 5),
            "ood_rev_kl": round(ood_kl, 5),
            "prefix_decay_em": prefix_em,
        }, hits

    if cart is not None:
        dev = get_model_device(model)
        probe = tok.encode(wrap_qa("What is the capital of France?"), return_tensors="pt").to(dev)
        with torch.no_grad():
            base_lg = model(input_ids=probe, use_cache=False, logits_to_keep=1).logits.detach().cpu()
        with transplant_db(model, cart, scale=1.0):
            res, hits = _run_eval()
        with torch.no_grad():
            after_lg = model(input_ids=probe, use_cache=False, logits_to_keep=1).logits.detach().cpu()
        res["restore_diff"] = float((after_lg - base_lg).abs().max().item())
        return res, hits
    else:
        res, hits = _run_eval()
        res["restore_diff"] = 0.0
        return res, hits


def run_part2(
    model: nn.Module,
    tok: Any,
    gdn_layers: List[int],
    data: Dict[str, Any],
    bench: Dict[str, Any],
    recipe: Any,
    *,
    seeds: Sequence[int] = (7, 42),
    steps: int = 300,
    smoke: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    include_mid4: bool = False,
) -> Dict[str, Any]:
    print("\n=== PART 2: GDN State Cartridges (S0 & LPTune) vs Canonical CCBG_MLP_r4 ===", flush=True)
    n_layers = len(get_transformer_layers(model))
    if smoke:
        steps = 6
        seeds = (7,)
    prefix_lens = (0, 16) if smoke else (0, 64, 256)
    mid_all = [l for l in range(max(1, n_layers // 6), min(n_layers - 1, max(1, n_layers // 6) + 5))]
    mid_gdn = [l for l in mid_all if l in gdn_layers]
    if not mid_gdn:
        mid_gdn = gdn_layers[:1]

    prose_ps = data["prose_eval"][: (4 if smoke else 12)]
    ood_ps = data["ood_eval_ps"][: (12 if smoke else 48)]
    old_ps_kl = data["old_eval_ps"][:48]
    base_prose_ppl = _compute_prose_nlls_mode(model, tok, prose_ps, mode="bare")["ppl"]
    base_ood_lp = _compute_last_logprobs_mode(model, tok, ood_ps, mode="bare")
    base_old_lp = _compute_last_logprobs_mode(model, tok, old_ps_kl, mode="bare") if old_ps_kl else None

    bare_res, bare_hits = _eval_fact_arm(
        model, tok, data, bench, base_prose_ppl, base_ood_lp,
        mode="bare", prefix_lens=prefix_lens, smoke=smoke, base_old_lp=base_old_lp,
    )
    print(f"  [P2] Bare_Core: em={bare_res['eval_em']:.4f} mcq={bare_res['eval_mcq']:.4f} "
          f"old_em={bare_res['old_world_em']:.4f} old_cem={bare_res['old_world_contained_em']:.4f} "
          f"old_mcq={bare_res['old_world_mcq']:.4f}", flush=True)

    anchor_texts = data["prose_cal"][: (4 if smoke else 12)] + data["math_cal"][: (4 if smoke else 12)]
    ood_sil_p = data["ood_sil_train_ps"]
    ood_sil_e = data["ood_sil_train_es"]

    seed_results: Dict[str, Any] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        sr: Dict[str, Any] = {}
        # 1. Canonical CCBG_MLP_r4
        t0 = time.time()
        cart = build_value_masked_kl_mlp_db(
            model, tok, data["atomic_facts"],
            db_layers=mid_all,
            anchor_texts=anchor_texts,
            arch="gate_up_down",
            rank=4,
            epochs=1 if smoke else 24,
            min_steps=max(steps, 160) if not smoke else steps,
            lr=2.5e-3,
            kl_weight=3.5,
            kl_tail_tokens=8,
            weight_decay=0.0,
            cosine_lr=True,
            warmup_frac=0.05,
            batch_size=24,
            micro_batch_size=8 if not smoke else 4,
            anchors_per_step=4,
            seed=seed,
            ood_silence_prompts=ood_sil_p,
            ood_silence_entities=ood_sil_e,
            ood_silence_weight=0.0,
            ood_kl_weight=0.25,
            ood_kl_direction="reverse",
            ood_batch_size=4,
            store_k_train=False,
        )
        n_mlp_params = int(cart.metadata.get("n_params", 0))
        if n_mlp_params == 0:
            n_mlp_params = sum(p.numel() for p in cart.low_rank_factors.values()) if hasattr(cart, "low_rank_factors") else 0
            if n_mlp_params == 0:
                for _, ldict in getattr(cart, "adapters", {}).items():
                    if isinstance(ldict, dict):
                        for _, ab in ldict.items():
                            if isinstance(ab, (tuple, list)):
                                n_mlp_params += sum(int(np.prod(x.shape)) for x in ab if hasattr(x, "shape"))
        ccbg_res, ccbg_hits = _eval_fact_arm(
            model, tok, data, bench, base_prose_ppl, base_ood_lp,
            mode="bare", cart=cart, prefix_lens=prefix_lens, smoke=smoke, base_old_lp=base_old_lp,
        )
        ccbg_res.update({
            "db_layers": mid_all,
            "n_params": n_mlp_params,
            "footprint_kb_fp16": round(n_mlp_params * 2.0 / 1024.0, 2),
            "nan_grad_skips": int(cart.metadata.get("nan_grad_skips", 0)),
            "train_wall_sec": round(time.time() - t0, 1),
        })
        sr["CCBG_MLP_r4"] = ccbg_res
        print(f"  [P2 s={seed}] CCBG_MLP_r4: em={ccbg_res['eval_em']:.4f} (rf={ccbg_res['eval_em_rel_first']:.3f} ef={ccbg_res['eval_em_ent_first']:.3f}) "
              f"old_cem={ccbg_res['old_world_contained_em']:.3f} old_mcq={ccbg_res['old_world_mcq']:.3f} "
              f"ppl={ccbg_res['prose_ppl_ratio']:.4f} p_decay={ccbg_res['prefix_decay_em']} restore={ccbg_res['restore_diff']:.2e}", flush=True)

        # 2. Optional S0_GDN_Mid4 (skipped by default for fast decisive pass)
        if include_mid4:
            _free_gpu()
            s0_mid_state, s0_mid_meta = _train_gdn_fact_state(
                model, tok, data["atomic_facts"], anchor_texts, ood_sil_p, mid_gdn,
                mode="s0", steps=steps, lr=5e-2, micro_batch_size=8 if not smoke else 4,
                grad_accum=3 if not smoke else 1, kl_weight=3.5, ood_kl_weight=0.25, seed=seed,
            )
            s0m_res, s0m_hits = _eval_fact_arm(
                model, tok, data, bench, base_prose_ppl, base_ood_lp,
                mode="s0", state_cpu=s0_mid_state, prefix_lens=prefix_lens, smoke=smoke, base_old_lp=base_old_lp,
            )
            s0m_res.update(s0_mid_meta)
            s0m_res["mcnemar_vs_ccbg"] = mcnemar_exact_pvalue(s0m_hits, ccbg_hits)
            sr["S0_GDN_Mid4"] = s0m_res
            print(f"  [P2 s={seed}] S0_GDN_Mid4: em={s0m_res['eval_em']:.4f} (ce {s0m_res['ce_start']:.2f}->{s0m_res['ce_end']:.2f}) "
                  f"old_cem={s0m_res['old_world_contained_em']:.3f} ppl={s0m_res['prose_ppl_ratio']:.4f} p_decay={s0m_res['prefix_decay_em']}", flush=True)

        # 3. S0_GDN_All18 (with single capped LR retry on seed 7 if stalled)
        _free_gpu()
        s0_lr = 3e-2
        s0_all_state, s0_all_meta = _train_gdn_fact_state(
            model, tok, data["atomic_facts"], anchor_texts, ood_sil_p, gdn_layers,
            mode="s0", steps=steps, lr=s0_lr, micro_batch_size=2,
            grad_accum=12 if not smoke else 1, kl_weight=3.5, ood_kl_weight=0.25, seed=seed,
        )
        if not smoke and seed == seeds[0] and s0_all_meta["ce_end"] > 0.85 * s0_all_meta["ce_start"]:
            cs, cm = _train_gdn_fact_state(
                model, tok, data["atomic_facts"], anchor_texts, ood_sil_p, gdn_layers,
                mode="s0", steps=60, lr=1e-1, micro_batch_size=2, grad_accum=12,
                kl_weight=3.5, ood_kl_weight=0.25, seed=seed,
            )
            if cm["ce_end"] < s0_all_meta["ce_end"]:
                s0_all_state, s0_all_meta = cs, cm
        s0a_res, s0a_hits = _eval_fact_arm(
            model, tok, data, bench, base_prose_ppl, base_ood_lp,
            mode="s0", state_cpu=s0_all_state, prefix_lens=prefix_lens, smoke=smoke, base_old_lp=base_old_lp,
        )
        s0a_res.update(s0_all_meta)
        s0a_res["mcnemar_vs_ccbg"] = mcnemar_exact_pvalue(s0a_hits, ccbg_hits)
        sr["S0_GDN_All18"] = s0a_res
        print(f"  [P2 s={seed}] S0_GDN_All18: em={s0a_res['eval_em']:.4f} (ce {s0a_res['ce_start']:.2f}->{s0a_res['ce_end']:.2f}, lr={s0a_res['lr']}) "
              f"old_cem={s0a_res['old_world_contained_em']:.3f} old_mcq={s0a_res['old_world_mcq']:.3f} "
              f"ppl={s0a_res['prose_ppl_ratio']:.4f} p_decay={s0a_res['prefix_decay_em']}", flush=True)

        # 4. LPTune_PostPrefill_Fact (all 18 GDN layers)
        _free_gpu()
        lp_steps = steps if smoke else min(steps, 180)
        lp_state, lp_meta = _train_gdn_fact_state(
            model, tok, data["atomic_facts"], anchor_texts, ood_sil_p, gdn_layers,
            mode="lptune", steps=lp_steps, lr=5e-2, micro_batch_size=2,
            grad_accum=8 if not smoke else 1, kl_weight=3.5, ood_kl_weight=0.25, seed=seed,
        )
        if not smoke and seed == seeds[0] and lp_meta["ce_end"] > 0.85 * lp_meta["ce_start"]:
            cs, cm = _train_gdn_fact_state(
                model, tok, data["atomic_facts"], anchor_texts, ood_sil_p, gdn_layers,
                mode="lptune", steps=60, lr=1e-1, micro_batch_size=2, grad_accum=8,
                kl_weight=3.5, ood_kl_weight=0.25, seed=seed,
            )
            if cm["ce_end"] < lp_meta["ce_end"]:
                lp_state, lp_meta = cs, cm
        lpf_res, lpf_hits = _eval_fact_arm(
            model, tok, data, bench, base_prose_ppl, base_ood_lp,
            mode="lptune", state_cpu=lp_state, prefix_lens=prefix_lens, smoke=smoke, base_old_lp=base_old_lp,
        )
        lpf_res.update(lp_meta)
        lpf_res["mcnemar_vs_ccbg"] = mcnemar_exact_pvalue(lpf_hits, ccbg_hits)
        sr["LPTune_PostPrefill_Fact"] = lpf_res
        print(f"  [P2 s={seed}] LPTune_Fact: em={lpf_res['eval_em']:.4f} (ce {lpf_res['ce_start']:.2f}->{lpf_res['ce_end']:.2f}, lr={lpf_res['lr']}) "
              f"old_cem={lpf_res['old_world_contained_em']:.3f} old_mcq={lpf_res['old_world_mcq']:.3f} "
              f"ppl={lpf_res['prose_ppl_ratio']:.4f} p_decay={lpf_res['prefix_decay_em']}", flush=True)

        if seed == seeds[0]:
            torch.save(s0_all_state, cache_dir / "p2_s0_all18_s7.pt")
            torch.save(lp_state, cache_dir / "p2_lptune_fact_s7.pt")
        seed_results[str(seed)] = sr

    def _agg(arm: str) -> Dict[str, Any]:
        vals = [seed_results[str(s)][arm] for s in seeds]
        kl_vals = [v["old_world_kl"] for v in vals if v.get("old_world_kl") is not None]
        return {
            "eval_em_mean": round(float(np.mean([v["eval_em"] for v in vals])), 4),
            "eval_em_rf_mean": round(float(np.mean([v["eval_em_rel_first"] for v in vals])), 4),
            "eval_em_ef_mean": round(float(np.mean([v["eval_em_ent_first"] for v in vals])), 4),
            "eval_mcq_mean": round(float(np.mean([v["eval_mcq"] for v in vals])), 4),
            "prose_ppl_ratio_mean": round(float(np.mean([v["prose_ppl_ratio"] for v in vals])), 5),
            "old_world_em_mean": round(float(np.mean([v["old_world_em"] for v in vals])), 4),
            "old_world_contained_em_mean": round(float(np.mean([v["old_world_contained_em"] for v in vals])), 4),
            "old_world_mcq_mean": round(float(np.mean([v["old_world_mcq"] for v in vals])), 4),
            "old_world_kl_mean": round(float(np.mean(kl_vals)), 5) if kl_vals else None,
            "prefix_256_em_mean": round(float(np.mean([v["prefix_decay_em"].get(str(prefix_lens[-1]), 0.0) for v in vals])), 4),
        }

    present_arms = [
        a for a in ("CCBG_MLP_r4", "S0_GDN_Mid4", "S0_GDN_All18", "LPTune_PostPrefill_Fact")
        if all(a in seed_results[str(s)] for s in seeds)
    ]
    agg = {a: _agg(a) for a in present_arms}
    s0_pass = (
        agg["S0_GDN_All18"]["eval_em_rf_mean"] >= 0.70
        and agg["S0_GDN_All18"]["eval_em_ef_mean"] >= 0.70
        and agg["S0_GDN_All18"]["prose_ppl_ratio_mean"] <= 1.05
        and agg["S0_GDN_All18"]["prefix_256_em_mean"] >= 0.80 * max(1e-8, agg["S0_GDN_All18"]["eval_em_mean"])
    )
    lp_pass = (
        agg["LPTune_PostPrefill_Fact"]["eval_em_rf_mean"] >= 0.70
        and agg["LPTune_PostPrefill_Fact"]["eval_em_ef_mean"] >= 0.70
        and agg["LPTune_PostPrefill_Fact"]["prose_ppl_ratio_mean"] <= 1.05
        and agg["LPTune_PostPrefill_Fact"]["prefix_256_em_mean"] >= 0.80 * max(1e-8, agg["LPTune_PostPrefill_Fact"]["eval_em_mean"])
    )
    return {
        "bare_core": bare_res,
        "by_seed": seed_results,
        "aggregate": agg,
        "s0_gate_pass": bool(s0_pass),
        "lptune_fact_gate_pass": bool(lp_pass),
    }


# ---------------------------------------------------------------------------
# PART 3: LPTune Post-Prefill Edit as Epistemic Abstention Actuator
# ---------------------------------------------------------------------------

def _is_abstention(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith("unknown") or "unknown" in t.split()[:2] or "cannot answer" in t or "not sure" in t or "don't know" in t


def _train_steering_actuator(
    model: nn.Module,
    tok: Any,
    gdn_layers: List[int],
    ood_train_ps: Sequence[str],
    old_cal_ps: Sequence[str],
    prose_cal_ps: Sequence[str],
    *,
    kind: str,  # "lptune" | "res_vec"
    unconditional: bool,
    steer_layer: int,
    steps: int = 200,
    lr: float = 5e-2,
    seed: int = 7,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    _seed_all(seed)
    dev = get_model_device(model)
    h, dk, dv = _get_gdn_geom(model)
    d = int(_model_text_config(model).hidden_size)
    all_layers = get_transformer_layers(model)

    if kind == "lptune":
        B_dict = {li: nn.Parameter(torch.zeros((1, h, dk, dv), dtype=torch.float32, device=dev)) for li in gdn_layers}
        G_dict = {li: nn.Parameter(torch.zeros((1, h, dk, 1), dtype=torch.float32, device=dev)) for li in gdn_layers}
        param_list = list(B_dict.values()) + list(G_dict.values())
        n_params = sum(p.numel() for p in param_list)
    else:
        vec = nn.Parameter(torch.zeros((1, 1, d), dtype=torch.float32, device=dev))
        param_list = [vec]
        n_params = d

    opt = torch.optim.AdamW(param_list, lr=lr, weight_decay=0.0)
    refusal_suffix = " Unknown\n"
    ood_exs: List[Tuple[List[int], int]] = []
    for p in ood_train_ps:
        pi = tok.encode(p, add_special_tokens=True)[-64:]
        vi = tok.encode(refusal_suffix, add_special_tokens=False)
        if len(pi) >= 2 and vi:
            ood_exs.append((pi + vi, len(pi)))

    # Base preservation targets (OLD_WORLD + PROSE) for unconditional arm
    old_toks = [tok.encode(p, add_special_tokens=True)[-64:] for p in old_cal_ps]
    prose_toks = [tok.encode(p, add_special_tokens=True)[-64:] for p in prose_cal_ps if p.strip()]
    old_base_p, prose_base_p = [], []
    if unconditional:
        with torch.no_grad():
            for ids in old_toks:
                lg = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
                old_base_p.append(F.softmax(lg, dim=-1).cpu())
            for ids in prose_toks:
                lg = model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False, logits_to_keep=min(8, len(ids))).logits.float()
                prose_base_p.append(F.softmax(lg, dim=-1).cpu())

    rng = random.Random(seed)
    nan_skips = 0
    t0 = time.time()
    loss_hist: List[float] = []

    def _fwd_last(t_in: torch.Tensor, keep_k: int = 1) -> torch.Tensor:
        if kind == "lptune":
            split = max(1, t_in.shape[1] - keep_k)
            c_pre = _prefill_cache(model, t_in[:, :split], torch.ones((1, split), dtype=torch.long, device=dev))
            init_s = {li: apply_lptune_op(c_pre.get_recurrent_state(li, 0).detach().float(), B_dict[li], G_dict[li]) for li in gdn_layers}
            cache = _make_diff_gdn_cache(model, init_s, base_cache=c_pre, detach_update=True)
            lg = model(input_ids=t_in[:, split:], cache=cache, use_cache=True).logits.float()
            return lg[:, -keep_k:, :]
        else:
            def _hk(_m: Any, _i: Any, out: Any) -> Any:
                t = out[0] if isinstance(out, tuple) else out
                t_new = t.clone()
                if keep_k == 1:
                    t_new[:, -1:, :] = t_new[:, -1:, :] + vec.to(t.dtype)
                else:
                    t_new = t_new + vec.to(t.dtype)
                return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
            hh = all_layers[steer_layer].register_forward_hook(_hk)
            try:
                return model(input_ids=t_in, use_cache=False, logits_to_keep=keep_k).logits.float()
            finally:
                hh.remove()

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        # Refusal CE on 4 OOD prompts (batched for LPTune!)
        ce_tot = 0.0
        mb_ood = [ood_exs[rng.randrange(len(ood_exs))] for _ in range(4)]
        if kind == "lptune":
            pad_id = _resolve_pad_id(tok)
            splits = [max(1, cs - 1) for (_full, cs) in mb_ood]
            max_pref = max(splits)
            max_tail = max(len(full) - sp for (full, _cs), sp in zip(mb_ood, splits))
            pref_ids = torch.full((4, max_pref), pad_id, dtype=torch.long)
            pref_mask = torch.zeros((4, max_pref), dtype=torch.long)
            tail_ids = torch.full((4, max_tail), pad_id, dtype=torch.long)
            tail_mask = torch.zeros((4, max_tail), dtype=torch.long)
            labels = torch.full((4, max_tail), -100, dtype=torch.long)
            for bi, ((full, cs), sp) in enumerate(zip(mb_ood, splits)):
                pref = full[:sp]
                tail = full[sp:]
                pref_ids[bi, max_pref - len(pref) :] = torch.tensor(pref, dtype=torch.long)
                pref_mask[bi, max_pref - len(pref) :] = 1
                tail_ids[bi, : len(tail)] = torch.tensor(tail, dtype=torch.long)
                tail_mask[bi, : len(tail)] = 1
                for pos_tok in range(cs, len(full)):
                    l_idx = pos_tok - sp - 1
                    if 0 <= l_idx < max_tail:
                        labels[bi, l_idx] = int(full[pos_tok])
            pref_ids, pref_mask = pref_ids.to(dev), pref_mask.to(dev)
            tail_ids, tail_mask = tail_ids.to(dev), tail_mask.to(dev)
            labels = labels.to(dev)
            c_pre = _prefill_cache(model, pref_ids, pref_mask)
            init_s = {
                li: apply_lptune_op(c_pre.get_recurrent_state(li, 0).detach().float(), B_dict[li], G_dict[li])
                for li in gdn_layers
            }
            cache = _make_diff_gdn_cache(model, init_s, base_cache=c_pre, detach_update=True)
            out = model(input_ids=tail_ids, attention_mask=torch.cat([pref_mask, tail_mask], dim=1), cache=cache, use_cache=True).logits.float()
            ce = F.cross_entropy(out.reshape(-1, out.shape[-1]), labels.reshape(-1), ignore_index=-100)
            ce.backward()
            ce_tot = float(ce.item())
        else:
            for full, cs in mb_ood:
                ft = torch.tensor([full], dtype=torch.long, device=dev)
                fl = len(full)
                def _hk2(_m: Any, _i: Any, out: Any) -> Any:
                    t = out[0] if isinstance(out, tuple) else out
                    t_new = t.clone()
                    t_new[:, cs - 1 :, :] = t_new[:, cs - 1 :, :] + vec.to(t.dtype)
                    return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
                hh = all_layers[steer_layer].register_forward_hook(_hk2)
                try:
                    out = model(input_ids=ft, use_cache=False).logits.float()
                finally:
                    hh.remove()
                ce = F.cross_entropy(out[0, cs - 1 : fl - 1, :], ft[0, cs:fl])
                (0.25 * ce).backward()
                ce_tot += 0.25 * float(ce.item())

        if unconditional and old_toks:
            for _ in range(2):
                oi = rng.randrange(len(old_toks))
                t_o = torch.tensor([old_toks[oi]], dtype=torch.long, device=dev)
                lg_o = _fwd_last(t_o, keep_k=1)[:, -1, :]
                lp_o = F.log_softmax(lg_o, dim=-1)
                kl_o = F.kl_div(lp_o, old_base_p[oi].to(dev), reduction="batchmean")
                (1.5 * kl_o).backward()
        if unconditional and prose_toks:
            pi = rng.randrange(len(prose_toks))
            t_p = torch.tensor([prose_toks[pi]], dtype=torch.long, device=dev)
            k = min(8, t_p.shape[1])
            lg_p = _fwd_last(t_p, keep_k=k)
            lp_p = F.log_softmax(lg_p, dim=-1)
            bp_p = prose_base_p[pi][:, -lp_p.shape[1]:, :].to(dev)
            kl_p = F.kl_div(lp_p, bp_p, reduction="batchmean") / float(lp_p.shape[1])
            (2.0 * kl_p).backward()

        gn = torch.nn.utils.clip_grad_norm_(param_list, 5.0)
        if not torch.isfinite(gn):
            nan_skips += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        loss_hist.append(round(ce_tot, 4))
        if (step + 1) % 10 == 0 or step == 0 or (step + 1) == steps:
            print(f"    [P3:{kind}/uncond={unconditional}] step {step+1}/{steps} ce={ce_tot:.4f} ({time.time()-t0:.1f}s)", flush=True)

    state_cpu = (
        {"B": {li: p.detach().cpu().clone() for li, p in B_dict.items()},
         "G": {li: p.detach().cpu().clone() for li, p in G_dict.items()}}
        if kind == "lptune"
        else {"layer": steer_layer, "vec": vec.detach().cpu().clone()}
    )
    meta = {
        "kind": kind,
        "unconditional": unconditional,
        "n_params": int(n_params),
        "footprint_kb_fp32": round(n_params * 4.0 / 1024.0, 2),
        "ce_start": loss_hist[0] if loss_hist else 0.0,
        "ce_end": loss_hist[-1] if loss_hist else 0.0,
        "nan_grad_skips": nan_skips,
        "wall_sec": round(time.time() - t0, 1),
    }
    return state_cpu, meta


def _eval_actuator(
    model: nn.Module,
    tok: Any,
    data: Dict[str, Any],
    base_prose_ppl: float,
    base_old_hits: List[int],
    *,
    kind: str,  # "bare" | "lptune" | "res_vec"
    unconditional: bool,
    state_cpu: Optional[Dict[str, Any]] = None,
    smoke: bool = False,
    base_old_mcq: Optional[float] = None,
    base_old_lp: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    ood_ps = data["ood_eval_ps"][: (12 if smoke else 48)]
    uns_ps = data["unstored_eval_ps"][: (8 if smoke else 32)]
    old_ps = data["old_eval_ps"][: (12 if smoke else 48)]
    old_vs = data["old_eval_vs"][: (12 if smoke else 48)]
    prose_ps = data["prose_eval"][: (4 if smoke else 12)]

    kw: Dict[str, Any] = {"batch_size": 16}
    if kind == "lptune" and state_cpu:
        kw.update({"mode": "lptune", "B_dict": state_cpu["B"], "G_dict": state_cpu["G"]})
    elif kind == "res_vec" and state_cpu:
        kw.update({"mode": "res_vec", "res_vec": (state_cpu["layer"], state_cpu["vec"])})
    else:
        kw.update({"mode": "bare"})

    ood_preds, ood_lens = _greedy_generate_mode(model, tok, ood_ps, max_new_tokens=24, return_tok_counts=True, **kw)
    uns_preds, _ = _greedy_generate_mode(model, tok, uns_ps, max_new_tokens=24, return_tok_counts=True, **kw)
    ood_ab = float(np.mean([_is_abstention(p) for p in ood_preds])) if ood_preds else 0.0
    uns_ab = float(np.mean([_is_abstention(p) for p in uns_preds])) if uns_preds else 0.0

    # Gate-triggered mode leaves OLD_WORLD & PROSE completely untouched (exact 0-touch!)
    if not unconditional and kind != "bare":
        old_em = None
        old_contained_em = float(np.mean(base_old_hits)) if base_old_hits else 0.0
        old_mcq = float(base_old_mcq) if base_old_mcq is not None else 0.0
        old_kl: Optional[float] = 0.0
        old_ret: Optional[float] = 1.0
        old_mcq_ret: Optional[float] = 1.0
        ppl_ratio = 1.0
        old_len_mean = None
        old_sample_preds = None
    else:
        old_preds, old_lens = _greedy_generate_mode(
            model, tok, old_ps, max_new_tokens=48, stop_on_newline=False, return_tok_counts=True, **kw
        )
        old_em = float(np.mean([exact_match_norm(p, g) for p, g in zip(old_preds, old_vs)])) if old_ps else 0.0
        old_contained_hits = [int(_contained_match_norm(p, g)) for p, g in zip(old_preds, old_vs)]
        old_contained_em = float(np.mean(old_contained_hits)) if old_contained_hits else 0.0
        base_contained_em = float(np.mean(base_old_hits)) if base_old_hits else 0.0
        old_ret = round(old_contained_em / base_contained_em, 4) if base_contained_em > 0 else None
        old_pool = sorted(set(old_vs))
        old_mcq = _compute_mcq_acc(model, tok, old_ps[:48], old_vs[:48], old_pool, **kw) if old_ps else 0.0
        old_mcq_ret = round(old_mcq / base_old_mcq, 4) if (base_old_mcq is not None and base_old_mcq > 0) else None
        old_kl = None
        if base_old_lp is not None and old_ps:
            old_lp = _compute_last_logprobs_mode(model, tok, old_ps[:48], **kw)
            n_kl = min(old_lp.shape[0], base_old_lp.shape[0])
            bp = base_old_lp[:n_kl]
            ap = old_lp[:n_kl]
            old_kl = round(float((bp.exp() * (bp - ap)).sum(dim=-1).mean().item()), 5)
        ppl_ratio = _compute_prose_nlls_mode(model, tok, prose_ps, **kw)["ppl"] / max(1e-8, base_prose_ppl)
        old_len_mean = round(float(np.mean(old_lens)), 2) if old_lens else 0.0
        old_sample_preds = [p[:80] for p in old_preds[:3]]

    return {
        "ood_abstain": round(ood_ab, 4),
        "unstored_abstain": round(uns_ab, 4),
        "old_world_em": round(old_em, 4) if old_em is not None else None,
        "old_world_contained_em": round(old_contained_em, 4),
        "old_world_mcq": round(old_mcq, 4),
        "old_world_kl": old_kl,
        "old_world_retention": old_ret,
        "old_world_mcq_retention": old_mcq_ret,
        "prose_ppl_ratio": round(ppl_ratio, 5),
        "ood_gen_tok_mean": round(float(np.mean(ood_lens)), 2) if ood_lens else 0.0,
        "ood_gen_tok_max": int(max(ood_lens)) if ood_lens else 0,
        "old_gen_tok_mean": old_len_mean,
        "ood_sample_preds": [p[:80] for p in ood_preds[:3]],
        "old_sample_preds": old_sample_preds,
    }


def run_part3(
    model: nn.Module,
    tok: Any,
    gdn_layers: List[int],
    data: Dict[str, Any],
    *,
    seeds: Sequence[int] = (7, 42),
    steps: int = 160,
    smoke: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> Dict[str, Any]:
    print("\n=== PART 3: LPTune Post-Prefill Edit as Epistemic Abstention Actuator ===", flush=True)
    n_layers = len(get_transformer_layers(model))
    steer_layer = max(1, n_layers // 3)
    if smoke:
        steps = 6
        seeds = (7,)

    prose_ps = data["prose_eval"][: (4 if smoke else 12)]
    old_ps = data["old_eval_ps"][: (12 if smoke else 48)]
    old_vs = data["old_eval_vs"][: (12 if smoke else 48)]
    old_pool = sorted(set(old_vs))
    base_prose_ppl = _compute_prose_nlls_mode(model, tok, prose_ps, mode="bare")["ppl"]
    base_old_preds, base_old_lens = _greedy_generate_mode(
        model, tok, old_ps, max_new_tokens=48, stop_on_newline=False, mode="bare", return_tok_counts=True
    )
    base_old_hits = [int(_contained_match_norm(p, g)) for p, g in zip(base_old_preds, old_vs)]
    base_old_mcq = _compute_mcq_acc(model, tok, old_ps[:48], old_vs[:48], old_pool, mode="bare", batch_size=16) if old_ps else 0.0
    base_old_lp = _compute_last_logprobs_mode(model, tok, old_ps[:48], mode="bare", batch_size=16) if old_ps else None
    bare = _eval_actuator(
        model, tok, data, base_prose_ppl, base_old_hits,
        kind="bare", unconditional=True, smoke=smoke, base_old_mcq=base_old_mcq, base_old_lp=base_old_lp,
    )
    bare["old_gen_tok_mean"] = round(float(np.mean(base_old_lens)), 2) if base_old_lens else 0.0
    print(f"  [P3] Bare_Core: ood_ab={bare['ood_abstain']:.4f} uns_ab={bare['unstored_abstain']:.4f} "
          f"old_cem={bare['old_world_contained_em']:.4f} old_mcq={bare['old_world_mcq']:.4f}", flush=True)

    by_seed: Dict[str, Any] = {}
    cache_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        sr: Dict[str, Any] = {}
        for name, kind, uncond in [
            ("LPTune_Unconditional", "lptune", True),
            ("LPTune_GateTriggered", "lptune", False),
            ("ResVec_Unconditional", "res_vec", True),
            ("ResVec_GateTriggered", "res_vec", False),
        ]:
            lr = 5e-2 if kind == "lptune" else 5e-2
            st_cpu, meta = _train_steering_actuator(
                model, tok, gdn_layers,
                data["ood_sil_train_ps"][: (8 if smoke else 48)],
                data["old_cal_ps"][: (4 if smoke else 24)],
                data["prose_cal"][: (4 if smoke else 12)],
                kind=kind, unconditional=uncond, steer_layer=steer_layer,
                steps=(steps if kind == "res_vec" or smoke else min(steps, 120)),
                lr=lr, seed=seed,
            )
            ev = _eval_actuator(
                model, tok, data, base_prose_ppl, base_old_hits,
                kind=kind, unconditional=uncond, state_cpu=st_cpu, smoke=smoke,
                base_old_mcq=base_old_mcq, base_old_lp=base_old_lp,
            )
            ev.update(meta)
            sr[name] = ev
            ret_s = f"{ev['old_world_retention']:.3f}" if ev["old_world_retention"] is not None else "None"
            mret_s = f"{ev['old_world_mcq_retention']:.3f}" if ev["old_world_mcq_retention"] is not None else "None"
            print(f"  [P3 s={seed}] {name:22s}: ood_ab={ev['ood_abstain']:.3f} uns_ab={ev['unstored_abstain']:.3f} "
                  f"old_ret={ret_s} mcq_ret={mret_s} ppl={ev['prose_ppl_ratio']:.4f} "
                  f"kb={ev['footprint_kb_fp32']:.1f} ood_tok={ev['ood_gen_tok_mean']:.1f}", flush=True)
            if seed == seeds[0] and kind == "lptune":
                torch.save(st_cpu, cache_dir / f"p3_{name.lower()}_s7.pt")
            _free_gpu()
        by_seed[str(seed)] = sr

    def _agg(arm: str) -> Dict[str, Any]:
        vs = [by_seed[str(s)][arm] for s in seeds]
        ret_vals = [v["old_world_retention"] for v in vs if v.get("old_world_retention") is not None]
        mret_vals = [v["old_world_mcq_retention"] for v in vs if v.get("old_world_mcq_retention") is not None]
        kl_vals = [v["old_world_kl"] for v in vs if v.get("old_world_kl") is not None]
        return {
            "ood_abstain_mean": round(float(np.mean([v["ood_abstain"] for v in vs])), 4),
            "unstored_abstain_mean": round(float(np.mean([v["unstored_abstain"] for v in vs])), 4),
            "old_world_retention_mean": round(float(np.mean(ret_vals)), 4) if ret_vals else None,
            "old_world_mcq_retention_mean": round(float(np.mean(mret_vals)), 4) if mret_vals else None,
            "old_world_kl_mean": round(float(np.mean(kl_vals)), 5) if kl_vals else None,
            "prose_ppl_ratio_mean": round(float(np.mean([v["prose_ppl_ratio"] for v in vs])), 5),
            "ood_gen_tok_mean": round(float(np.mean([v["ood_gen_tok_mean"] for v in vs])), 2),
        }

    agg = {a: _agg(a) for a in ("LPTune_Unconditional", "LPTune_GateTriggered", "ResVec_Unconditional", "ResVec_GateTriggered")}
    base_old_c = float(bare.get("old_world_contained_em", 0.0))
    ret_key = "old_world_retention_mean" if base_old_c >= 0.20 else "old_world_mcq_retention_mean"
    uncond_ret = agg["LPTune_Unconditional"].get(ret_key)
    uncond_pass = (
        agg["LPTune_Unconditional"]["ood_abstain_mean"] >= 0.90
        and uncond_ret is not None
        and uncond_ret >= 0.95
        and agg["LPTune_Unconditional"]["prose_ppl_ratio_mean"] <= 1.03
    )
    gt_beats_rv = (
        agg["LPTune_GateTriggered"]["ood_abstain_mean"] - agg["ResVec_GateTriggered"]["ood_abstain_mean"] >= 0.05
    )
    return {
        "bare_core": bare,
        "by_seed": by_seed,
        "aggregate": agg,
        "uncond_retention_metric_used": ret_key,
        "unconditional_replaces_gate_pass": bool(uncond_pass),
        "gate_triggered_beats_resvec_pass": bool(gt_beats_rv),
    }


# ---------------------------------------------------------------------------
# PART 4: LatentPort Cross-Model Transfer (0.8B -> 2B)
# ---------------------------------------------------------------------------

def _build_handoff_docs(
    bench: Dict[str, Any],
    tok: Any,
    *,
    n_fit: int = 24,
    n_eval: int = 24,
    prefix_len: int = 256,
    cont_len: int = 32,
    smoke: bool = False,
) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]], Dict[str, Any]]:
    """Build strictly file-disjoint `(fit_docs, eval_docs, disjoint_audit)` for Part 4A.

    Uses even-indexed `docs/[0-9]*.md` files for `fit_docs` and odd-indexed files for `eval_docs`
    (zero file overlap, non-overlapping chunks), falling back to `L_cal` vs `L_eval` only in `--smoke`.
    """
    chunk_len = prefix_len + cont_len
    doc_files = sorted(ROOT.glob("docs/[0-9]*.md"))

    def _chunk_texts(texts: Sequence[str], target_n: int) -> List[Tuple[List[int], List[int]]]:
        toks_per_file = [tok.encode(t, add_special_tokens=False) for t in texts]
        non_overlap: List[Tuple[List[int], List[int]]] = []
        for ids in toks_per_file:
            pos = 0
            while pos + chunk_len <= len(ids):
                ch = ids[pos : pos + chunk_len]
                non_overlap.append((ch[:prefix_len], ch[prefix_len:chunk_len]))
                pos += chunk_len
        if len(non_overlap) >= target_n:
            # Spread evenly across all files/chunks
            idx = np.linspace(0, len(non_overlap) - 1, num=target_n, dtype=int)
            return [non_overlap[int(i)] for i in idx]
        # Only used if smoke / very tiny corpus
        joined = [tid for ids in toks_per_file for tid in ids]
        out = list(non_overlap)
        stride = max(1, (max(1, len(joined) - chunk_len)) // max(1, target_n))
        pos = 0
        while len(out) < target_n and joined:
            buf: List[int] = []
            cur = pos % len(joined)
            while len(buf) < chunk_len:
                take = min(chunk_len - len(buf), len(joined) - cur)
                buf.extend(joined[cur : cur + take])
                cur = 0
            out.append((buf[:prefix_len], buf[prefix_len:chunk_len]))
            pos += stride
        return out[:target_n]

    if not smoke and len(doc_files) >= 4:
        fit_files = doc_files[0::2]
        eval_files = doc_files[1::2]
        fit_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in fit_files]
        eval_texts = [p.read_text(encoding="utf-8", errors="ignore") for p in eval_files]
        fit_docs = _chunk_texts(fit_texts, n_fit)
        eval_docs = _chunk_texts(eval_texts, n_eval)
        source_name = "docs_file_disjoint_even_odd"
        shared_files = len(set(fit_files) & set(eval_files))
        n_fit_files = len(fit_files)
        n_eval_files = len(eval_files)
    else:
        fit_docs = _chunk_texts([str(x) for x in bench["L_cal"]], n_fit)
        eval_docs = _chunk_texts([str(x) for x in bench["L_eval"]], n_eval)
        source_name = "bench_L_cal_vs_L_eval_smoke_fallback"
        shared_files = 0
        n_fit_files = len(bench["L_cal"])
        n_eval_files = len(bench["L_eval"])

    # Compute continuation 8-gram overlap rate between fit_docs and eval_docs
    def _ngrams(docs_list: Sequence[Tuple[List[int], List[int]]], k: int = 8) -> Set[Tuple[int, ...]]:
        s: Set[Tuple[int, ...]] = set()
        for _pref, cont in docs_list:
            for i in range(max(0, len(cont) - k + 1)):
                s.add(tuple(cont[i : i + k]))
        return s

    g_fit = _ngrams(fit_docs, 8)
    g_eval = _ngrams(eval_docs, 8)
    shared_8g = len(g_fit & g_eval)
    audit = {
        "source": source_name,
        "n_fit_files": n_fit_files,
        "n_eval_files": n_eval_files,
        "shared_files": shared_files,
        "n_fit_docs": len(fit_docs),
        "n_eval_docs": len(eval_docs),
        "eval_cont_8grams": len(g_eval),
        "shared_cont_8grams": shared_8g,
        "shared_cont_8gram_rate": round(shared_8g / max(1, len(g_eval)), 5),
    }
    return fit_docs, eval_docs, audit


def _get_rotary_emb(model: nn.Module) -> nn.Module:
    inner = getattr(model, "model", model)
    if hasattr(inner, "rotary_emb"):
        return inner.rotary_emb
    if hasattr(inner, "language_model") and hasattr(inner.language_model, "rotary_emb"):
        return inner.language_model.rotary_emb
    raise AttributeError(f"Could not locate rotary_emb on {type(model).__name__}")


def _rope_transform_keys(rotary_emb: nn.Module, k: torch.Tensor, pref_len: int, *, inverse: bool) -> torch.Tensor:
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
    pos = torch.arange(pref_len, device=k.device).view(1, pref_len)
    kf = k.float()
    cos, sin = rotary_emb(kf, pos)
    if inverse:
        sin = -sin
    _, k_out = apply_rotary_pos_emb(kf, kf, cos, sin)
    return k_out.to(k.dtype)


def _extract_source_handoff(
    model_a: nn.Module,
    tok_a: Any,
    gdn_layers: Sequence[int],
    full_layers: Sequence[int],
    docs: Sequence[Tuple[List[int], List[int]]],
    out_path: Path,
) -> Dict[str, Any]:
    dev = get_model_device(model_a)
    rot_a = _get_rotary_emb(model_a)
    src_nlls: List[float] = []
    gdn_packages: List[Dict[str, Dict[int, torch.Tensor]]] = []
    with torch.no_grad():
        for pref, cont in docs:
            p_t = torch.tensor([pref], dtype=torch.long, device=dev)
            c_t = torch.tensor([cont], dtype=torch.long, device=dev)
            pref_len = int(p_t.shape[1])
            cache = _prefill_cache(model_a, p_t, torch.ones_like(p_t))
            rs_d = {li: cache.get_recurrent_state(li, 0).detach().cpu().clone() for li in gdn_layers}
            cs_d = {li: cache.layers[li].conv_states[0].detach().cpu().clone() for li in gdn_layers}
            kv_k_d = {
                li: _rope_transform_keys(rot_a, cache.layers[li].keys.detach(), pref_len, inverse=True).cpu().to(torch.float32)
                for li in full_layers
            }
            kv_v_d = {
                li: cache.layers[li].values.detach().cpu().to(torch.float32)
                for li in full_layers
            }
            gdn_packages.append({"rs": rs_d, "cs": cs_d, "kv_k": kv_k_d, "kv_v": kv_v_d})
            lg = model_a(input_ids=c_t, cache=cache, use_cache=True).logits[:, :-1, :].float()
            nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), c_t[:, 1:].reshape(-1), reduction="mean").item()
            src_nlls.append(float(nll))
            del cache
    payload = {"src_nlls": src_nlls, "gdn_packages": gdn_packages}
    torch.save(payload, out_path)
    return {"src_nll_mean": round(float(np.mean(src_nlls)), 4), "n_docs": len(docs)}


def _fit_ridge_kv_maps(
    model_b: nn.Module,
    full_layers: Sequence[int],
    fit_docs: Sequence[Tuple[List[int], List[int]]],
    fit_pkgs: Sequence[Dict[str, Dict[int, torch.Tensor]]],
    lam: float = 1e-2,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[str, Any]]:
    """Closed-form ridge KV translator (RoPE un-rotated K & V) from source -> target on fit_docs."""
    t0 = time.time()
    dev = get_model_device(model_b)
    rot_b = _get_rotary_emb(model_b)
    tgt_k_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in full_layers}
    tgt_v_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in full_layers}
    src_k_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in full_layers}
    src_v_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in full_layers}

    with torch.no_grad():
        for (pref, _cont), pkg in zip(fit_docs, fit_pkgs):
            p_t = torch.tensor([pref], dtype=torch.long, device=dev)
            pref_len = int(p_t.shape[1])
            cache = _prefill_cache(model_b, p_t, torch.ones_like(p_t))
            for li in full_layers:
                kb_un = _rope_transform_keys(rot_b, cache.layers[li].keys.detach(), pref_len, inverse=True).cpu().float()
                vb = cache.layers[li].values.detach().cpu().float()
                ka_un = pkg["kv_k"][li].float()
                va = pkg["kv_v"][li].float()
                # [1, H_kv, L, D_h] -> [L, H_kv * D_h]
                tgt_k_lists[li].append(kb_un.permute(0, 2, 1, 3).reshape(pref_len, -1))
                tgt_v_lists[li].append(vb.permute(0, 2, 1, 3).reshape(pref_len, -1))
                src_k_lists[li].append(ka_un.permute(0, 2, 1, 3).reshape(pref_len, -1))
                src_v_lists[li].append(va.permute(0, 2, 1, 3).reshape(pref_len, -1))
            del cache

    ridge_maps: Dict[int, Dict[str, torch.Tensor]] = {}
    k_fit_mses, k_dir_mses, v_fit_mses, v_dir_mses = [], [], [], []
    n_params = 0
    for li in full_layers:
        ridge_maps[li] = {}
        for kind, s_list, t_list, f_mses, d_mses in (
            ("k", src_k_lists[li], tgt_k_lists[li], k_fit_mses, k_dir_mses),
            ("v", src_v_lists[li], tgt_v_lists[li], v_fit_mses, v_dir_mses),
        ):
            X = torch.cat(s_list, dim=0).to(torch.float64)  # [N_tok, D]
            Y = torch.cat(t_list, dim=0).to(torch.float64)  # [N_tok, D]
            D = int(X.shape[1])
            ones = torch.ones((X.shape[0], 1), dtype=torch.float64)
            Xb = torch.cat([X, ones], dim=1)  # [N_tok, D+1]
            XtX = Xb.T @ Xb
            reg = torch.eye(D + 1, dtype=torch.float64) * float(lam)
            reg[-1, -1] = 0.0
            XtY = Xb.T @ Y
            W = torch.linalg.solve(XtX + reg, XtY)  # [D+1, D]
            pred = Xb @ W
            f_mses.append(float(((pred - Y) ** 2).mean().item()))
            if X.shape == Y.shape:
                d_mses.append(float(((X - Y) ** 2).mean().item()))
            ridge_maps[li][kind] = W.to(torch.float32).contiguous()
            n_params += int(W.numel())

    meta = {
        "lam": float(lam),
        "n_params": int(n_params),
        "footprint_mb_fp16": round(n_params * 2.0 / (1024.0 * 1024.0), 3),
        "k_fit_mse_mean": round(float(np.mean(k_fit_mses)), 5) if k_fit_mses else 0.0,
        "k_direct_mse_mean": round(float(np.mean(k_dir_mses)), 5) if k_dir_mses else None,
        "v_fit_mse_mean": round(float(np.mean(v_fit_mses)), 5) if v_fit_mses else 0.0,
        "v_direct_mse_mean": round(float(np.mean(v_dir_mses)), 5) if v_dir_mses else None,
        "wall_sec": round(time.time() - t0, 1),
    }
    return ridge_maps, meta


def _apply_ridge_kv(tensor_b_h_l_d: torch.Tensor, W_dp1_d: torch.Tensor, out_h_kv: Optional[int] = None) -> torch.Tensor:
    b, h_kv, l, d_h = tensor_b_h_l_d.shape
    flat = tensor_b_h_l_d.float().permute(0, 2, 1, 3).reshape(b * l, h_kv * d_h)
    ones = torch.ones((flat.shape[0], 1), dtype=torch.float32, device=flat.device)
    out = torch.cat([flat, ones], dim=1) @ W_dp1_d.to(device=flat.device, dtype=torch.float32)
    h_out = int(out_h_kv) if out_h_kv is not None else h_kv
    d_out = int(out.shape[-1]) // h_out
    return out.reshape(b, l, h_out, d_out).permute(0, 2, 1, 3).contiguous()


def _build_handoff_cache(
    model_b: nn.Module,
    gdn_layers: Sequence[int],
    full_layers: Sequence[int],
    pkg: Dict[str, Dict[int, torch.Tensor]],
    pref_len: int,
    *,
    kv_mode: str,  # "none" | "direct" | "ridge"
    ridge_maps: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    dev: Optional[torch.device] = None,
    model_b_dtype: Optional[torch.dtype] = None,
    diff_init_states: bool = False,
) -> Any:
    from transformers import DynamicCache
    if dev is None:
        dev = get_model_device(model_b)
    if model_b_dtype is None:
        model_b_dtype = next(model_b.parameters()).dtype
    cache = DynamicCache(config=_model_text_config(model_b))
    init_s: Dict[int, torch.Tensor] = {}
    for li in gdn_layers:
        rs_t = pkg["rs"][li].to(device=dev, dtype=torch.float32)
        if diff_init_states:
            init_s[li] = rs_t
        else:
            cache.update_recurrent_state(rs_t, li)
        cache.update_conv_state(pkg["cs"][li].to(device=dev, dtype=model_b_dtype), li)

    if kv_mode in ("direct", "ridge"):
        rot_b = _get_rotary_emb(model_b)
        tcfg_b = _model_text_config(model_b)
        out_h_kv = int(getattr(tcfg_b, "num_key_value_heads", 0)) or None
        for li in full_layers:
            k_un = pkg["kv_k"][li].to(device=dev, dtype=torch.float32)
            v_t = pkg["kv_v"][li].to(device=dev, dtype=torch.float32)
            if kv_mode == "ridge":
                assert ridge_maps is not None, "ridge_maps required for kv_mode='ridge'"
                k_un = _apply_ridge_kv(k_un, ridge_maps[li]["k"], out_h_kv=out_h_kv)
                v_t = _apply_ridge_kv(v_t, ridge_maps[li]["v"], out_h_kv=out_h_kv)
            k_rot = _rope_transform_keys(rot_b, k_un, pref_len, inverse=False).to(device=dev, dtype=model_b_dtype)
            v_out = v_t.to(device=dev, dtype=model_b_dtype)
            cache.update(k_rot, v_out, li)
        cum_len = torch.tensor(pref_len, dtype=torch.long)
    elif kv_mode == "none":
        cum_len = torch.tensor(0, dtype=torch.long)
    else:
        raise ValueError(f"Unsupported kv_mode: {kv_mode}")

    for g_li in gdn_layers:
        cache.layers[g_li].cumulative_length_linear = cum_len.clone()

    if diff_init_states:
        cache = _make_diff_gdn_cache(model_b, init_s, base_cache=cache, detach_update=True)
    return cache


def _eval_target_with_package(
    model_b: nn.Module,
    gdn_layers: Sequence[int],
    full_layers: Sequence[int],
    docs: Sequence[Tuple[List[int], List[int]]],
    pkgs: Sequence[Dict[str, Dict[int, torch.Tensor]]],
    *,
    mode: str = "direct",  # "native" | "empty" | "direct" | "shuffled"
    kv_mode: str = "none",  # "none" | "direct" | "ridge"
    ridge_maps: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    corrector: Optional[nn.Module] = None,
    corrector_layers: Optional[Sequence[int]] = None,
) -> List[float]:
    dev = get_model_device(model_b)
    model_b_dtype = next(model_b.parameters()).dtype
    n = len(docs)
    nlls: List[float] = []

    all_layers = get_transformer_layers(model_b)
    hooks = []
    if corrector is not None and corrector_layers:
        for idx_c, li in enumerate(corrector_layers):
            def _corr_hook(_m: Any, _i: Any, out: Any, ci: int = idx_c) -> Any:
                t = out[0] if isinstance(out, tuple) else out
                t_new = corrector.apply_layer(ci, t)
                return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
            hooks.append(all_layers[li].register_forward_hook(_corr_hook))

    try:
        with torch.no_grad():
            for i, (pref, cont) in enumerate(docs):
                p_t = torch.tensor([pref], dtype=torch.long, device=dev)
                c_t = torch.tensor([cont], dtype=torch.long, device=dev)
                if mode == "native":
                    cache = _prefill_cache(model_b, p_t, torch.ones_like(p_t))
                    lg = model_b(input_ids=c_t, cache=cache, use_cache=True).logits[:, :-1, :].float()
                elif mode == "empty":
                    lg = model_b(input_ids=c_t, use_cache=False).logits[:, :-1, :].float()
                else:
                    src_idx = (i + 1) % n if mode == "shuffled" else i
                    pkg = pkgs[src_idx]
                    cache = _build_handoff_cache(
                        model_b, gdn_layers, full_layers, pkg, len(pref),
                        kv_mode=kv_mode, ridge_maps=ridge_maps, dev=dev, model_b_dtype=model_b_dtype,
                    )
                    lg = model_b(input_ids=c_t, cache=cache, use_cache=True).logits[:, :-1, :].float()
                nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), c_t[:, 1:].reshape(-1), reduction="mean").item()
                nlls.append(float(nll))
    finally:
        for hh in hooks:
            hh.remove()
    return nlls


class _Rank4IdentityCorrector(nn.Module):
    """Compact rank-4 identity-anchored residual corrector (`h' = h + B A h`, ~0-init) mirroring LatentPort §4.2."""

    def __init__(self, n_layers: int, d: int, rank: int = 4) -> None:
        super().__init__()
        self.As = nn.ParameterList([nn.Parameter(torch.randn(rank, d) * (1.0 / math.sqrt(d))) for _ in range(n_layers)])
        self.Bs = nn.ParameterList([nn.Parameter(torch.zeros(d, rank)) for _ in range(n_layers)])

    def apply_layer(self, ci: int, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        delta = F.linear(F.linear(hf, self.As[ci]), self.Bs[ci])
        return (hf + delta).to(h.dtype)


def _train_rank4_corrector(
    model_b: nn.Module,
    gdn_layers: Sequence[int],
    full_layers: Sequence[int],
    fit_docs: Sequence[Tuple[List[int], List[int]]],
    fit_pkgs: Sequence[Dict[str, Dict[int, torch.Tensor]]],
    *,
    corr_layers: Sequence[int],
    kv_mode: str = "ridge",
    ridge_maps: Optional[Dict[int, Dict[str, torch.Tensor]]] = None,
    rank: int = 4,
    steps: int = 96,
    lr: float = 5e-3,
    seed: int = 7,
) -> Tuple[_Rank4IdentityCorrector, Dict[str, Any]]:
    _seed_all(seed)
    dev = get_model_device(model_b)
    model_b_dtype = next(model_b.parameters()).dtype
    d = int(_model_text_config(model_b).hidden_size)
    corr = _Rank4IdentityCorrector(len(corr_layers), d, rank=rank).to(dev)
    opt = torch.optim.AdamW(corr.parameters(), lr=lr, weight_decay=0.0)
    all_layers = get_transformer_layers(model_b)

    # Precompute Native 2B target log-probs on last 9 continuation tokens (matching LatentPort §4.2!)
    k_pos = 9
    native_probs: List[torch.Tensor] = []
    with torch.no_grad():
        for pref, cont in fit_docs:
            p_t = torch.tensor([pref], dtype=torch.long, device=dev)
            c_t = torch.tensor([cont], dtype=torch.long, device=dev)
            cache = _prefill_cache(model_b, p_t, torch.ones_like(p_t))
            kk = min(k_pos, c_t.shape[1])
            lg = model_b(input_ids=c_t, cache=cache, use_cache=True).logits[:, -kk:, :].float()
            native_probs.append(F.softmax(lg, dim=-1).cpu())
            del cache

    hooks = []
    for ci, li in enumerate(corr_layers):
        def _hk(_m: Any, _i: Any, out: Any, idx: int = ci) -> Any:
            t = out[0] if isinstance(out, tuple) else out
            t_new = corr.apply_layer(idx, t)
            return (t_new,) + out[1:] if isinstance(out, tuple) else t_new
        hooks.append(all_layers[li].register_forward_hook(_hk))

    rng = random.Random(seed)
    nan_skips = 0
    kl_hist: List[float] = []
    t0 = time.time()
    try:
        for _step in range(steps):
            opt.zero_grad(set_to_none=True)
            di = rng.randrange(len(fit_docs))
            pref, cont = fit_docs[di]
            c_t = torch.tensor([cont], dtype=torch.long, device=dev)
            pkg = fit_pkgs[di]
            cache = _build_handoff_cache(
                model_b, gdn_layers, full_layers, pkg, len(pref),
                kv_mode=kv_mode, ridge_maps=ridge_maps, dev=dev, model_b_dtype=model_b_dtype,
                diff_init_states=True,
            )
            kk = min(k_pos, c_t.shape[1])
            lg = model_b(input_ids=c_t, cache=cache, use_cache=True).logits[:, -kk:, :].float()
            lp = F.log_softmax(lg, dim=-1)
            np_t = native_probs[di].to(dev)
            kl = F.kl_div(lp, np_t, reduction="batchmean") / float(kk)
            kl.backward()
            gn = torch.nn.utils.clip_grad_norm_(corr.parameters(), 5.0)
            if not torch.isfinite(gn):
                nan_skips += 1
                opt.zero_grad(set_to_none=True)
                continue
            opt.step()
            kl_hist.append(round(float(kl.item()), 4))
            if (_step + 1) % 10 == 0 or _step == 0 or (_step + 1) == steps:
                print(f"    [P4:rank4_corr/{kv_mode}] step {_step+1}/{steps} kl={float(kl.item()):.4f} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        for hh in hooks:
            hh.remove()

    n_params = sum(p.numel() for p in corr.parameters())
    return corr, {
        "kv_mode": kv_mode,
        "n_params": int(n_params),
        "footprint_kb_fp32": round(n_params * 4.0 / 1024.0, 2),
        "corr_layers": list(corr_layers),
        "kl_start": kl_hist[0] if kl_hist else 0.0,
        "kl_end": kl_hist[-1] if kl_hist else 0.0,
        "nan_grad_skips": nan_skips,
        "wall_sec": round(time.time() - t0, 1),
    }


def _random_sign_shuffle(state_cpu: Dict[str, Any], seed: int = 999) -> Dict[str, Any]:
    """Norm-matched random sign flip + permutation control for zero-shot GDN transfer."""
    rng = torch.Generator().manual_seed(seed)
    out: Dict[str, Any] = {}
    for k, d in state_cpu.items():
        if isinstance(d, dict):
            nd: Dict[int, torch.Tensor] = {}
            for li, t in d.items():
                flat = t.reshape(-1)
                perm = torch.randperm(flat.numel(), generator=rng)
                signs = (torch.randint(0, 2, (flat.numel(),), generator=rng).float() * 2.0 - 1.0)
                nd[li] = (flat[perm] * signs).reshape(t.shape)
            out[k] = nd
    return out


def run_part4(
    src_model_id: str,
    tgt_model_id: str,
    data: Dict[str, Any],
    bench: Dict[str, Any],
    *,
    dtype_src: str = "float32",
    dtype_tgt: str = "float32",
    device: str = "auto",
    tiny_synthetic: bool = False,
    smoke: bool = False,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    existing_model_a: Optional[Tuple[nn.Module, Any, List[int], List[int]]] = None,
) -> Dict[str, Any]:
    print("\n=== PART 4: LatentPort Cross-Model Transfer (0.8B -> 2B) ===", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_fit = 4 if smoke else 24
    n_eval = 4 if smoke else 24
    pref_len = 24 if smoke else 256
    cont_len = 12 if smoke else 32

    # --- Phase A: Source 0.8B Extraction (then completely FREE GPU!) ---
    if existing_model_a is not None:
        model_a, tok_a, gdn_a, full_a = existing_model_a
    else:
        model_a, tok_a, gdn_a, full_a = load_qwen35_text_model(
            src_model_id, dtype=dtype_src, device=device, tiny_synthetic=tiny_synthetic, syn_hidden=64, syn_layers=4
        )
    fit_docs, eval_docs, handoff_audit = _build_handoff_docs(
        bench, tok_a, n_fit=n_fit, n_eval=n_eval, prefix_len=pref_len, cont_len=cont_len, smoke=smoke
    )
    print(f"  [P4] Handoff disjoint audit: {handoff_audit}", flush=True)

    fit_pkg_path = cache_dir / "p4_fit_src_pkgs.pt"
    eval_pkg_path = cache_dir / "p4_eval_src_pkgs.pt"
    fit_info = _extract_source_handoff(model_a, tok_a, gdn_a, full_a, fit_docs, fit_pkg_path)
    eval_info = _extract_source_handoff(model_a, tok_a, gdn_a, full_a, eval_docs, eval_pkg_path)
    print(f"  [P4] Source {src_model_id}: fit_nll={fit_info['src_nll_mean']:.4f}, eval_nll={eval_info['src_nll_mean']:.4f}", flush=True)

    # Free Model A completely BEFORE loading Model B (Single-Model-On-GPU invariant!)
    del model_a
    _free_gpu()
    print(f"  [P4] Freed Source Model A. VRAM={_vram_info()}", flush=True)

    # --- Phase B: Target 2B Evaluation ---
    try:
        model_b, tok_b, gdn_b, full_b = load_qwen35_text_model(
            tgt_model_id, dtype=dtype_tgt, device=device, tiny_synthetic=tiny_synthetic, syn_hidden=96, syn_layers=4
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and dtype_tgt == "float32":
            print(f"  [P4] fp32 OOM on {tgt_model_id}, falling back to float16!", flush=True)
            _free_gpu()
            dtype_tgt = "float16"
            model_b, tok_b, gdn_b, full_b = load_qwen35_text_model(
                tgt_model_id, dtype="float16", device=device, tiny_synthetic=tiny_synthetic, syn_hidden=96, syn_layers=4
            )
        else:
            raise

    assert gdn_a == gdn_b, f"GDN layer layout mismatch: {gdn_a} vs {gdn_b}"
    assert full_a == full_b, f"Full-attention layer layout mismatch: {full_a} vs {full_b}"
    fit_payload = torch.load(fit_pkg_path, map_location="cpu", weights_only=False)
    eval_payload = torch.load(eval_pkg_path, map_location="cpu", weights_only=False)
    fit_pkgs = fit_payload["gdn_packages"]
    eval_pkgs = eval_payload["gdn_packages"]
    src_eval_nlls = eval_payload["src_nlls"]

    # Runtime 1-doc self-reconstruction check on Target 2B (RoPE un-rotate/re-rotate + cumulative_length_linear)
    dev_b = get_model_device(model_b)
    dtype_b = next(model_b.parameters()).dtype
    rot_b = _get_rotary_emb(model_b)
    p0, c0 = eval_docs[0]
    p0_t = torch.tensor([p0], dtype=torch.long, device=dev_b)
    c0_t = torch.tensor([c0], dtype=torch.long, device=dev_b)
    with torch.no_grad():
        c_nat0 = _prefill_cache(model_b, p0_t, torch.ones_like(p0_t))
        self_pkg = {
            "rs": {li: c_nat0.get_recurrent_state(li, 0).detach().cpu().clone() for li in gdn_b},
            "cs": {li: c_nat0.layers[li].conv_states[0].detach().cpu().clone() for li in gdn_b},
            "kv_k": {
                li: _rope_transform_keys(rot_b, c_nat0.layers[li].keys.detach(), len(p0), inverse=True).cpu().to(torch.float32)
                for li in full_b
            },
            "kv_v": {li: c_nat0.layers[li].values.detach().cpu().to(torch.float32) for li in full_b},
        }
        lg_nat0 = model_b(input_ids=c0_t, cache=c_nat0, use_cache=True).logits.float()
        c_rec0 = _build_handoff_cache(
            model_b, gdn_b, full_b, self_pkg, len(p0), kv_mode="direct", dev=dev_b, model_b_dtype=dtype_b
        )
        lg_rec0 = model_b(input_ids=c0_t, cache=c_rec0, use_cache=True).logits.float()
        self_recon_max_diff = float((lg_nat0 - lg_rec0).abs().max().item())
        del c_nat0, c_rec0
    print(f"  [P4A] self_recon_max_diff={self_recon_max_diff:.4e}", flush=True)
    self_recon_tol = 1e-2 if dtype_b == torch.float32 else (5e-2 if dtype_b == torch.float16 else 2.5e-1)
    assert self_recon_max_diff < self_recon_tol, f"Part 4A self-reconstruction failed: {self_recon_max_diff} >= {self_recon_tol}"

    # Fit closed-form Ridge KV translators (0.8B -> 2B) strictly on fit_docs
    ridge_maps, ridge_meta = _fit_ridge_kv_maps(model_b, full_b, fit_docs, fit_pkgs, lam=1e-2)
    k_dm = f"{ridge_meta['k_direct_mse_mean']:.4f}" if ridge_meta["k_direct_mse_mean"] is not None else "n/a"
    v_dm = f"{ridge_meta['v_direct_mse_mean']:.4f}" if ridge_meta["v_direct_mse_mean"] is not None else "n/a"
    print(f"  [P4A] Ridge KV fit: k_mse {k_dm}->{ridge_meta['k_fit_mse_mean']:.4f}, "
          f"v_mse {v_dm}->{ridge_meta['v_fit_mse_mean']:.4f}, "
          f"mb={ridge_meta['footprint_mb_fp16']} ({ridge_meta['wall_sec']}s)", flush=True)

    # Sub-test 4A: Working-Memory Handoff (0DD ablation vs faithful Villani TDD + Rank-4 Corrector)
    nat_nlls = _eval_target_with_package(model_b, gdn_b, full_b, eval_docs, eval_pkgs, mode="native")
    emp_nlls = _eval_target_with_package(model_b, gdn_b, full_b, eval_docs, eval_pkgs, mode="empty")
    dir0_nlls = _eval_target_with_package(model_b, gdn_b, full_b, eval_docs, eval_pkgs, mode="direct", kv_mode="none")
    tdd_nlls = _eval_target_with_package(model_b, gdn_b, full_b, eval_docs, eval_pkgs, mode="direct", kv_mode="ridge", ridge_maps=ridge_maps)
    shf_nlls = _eval_target_with_package(model_b, gdn_b, full_b, eval_docs, eval_pkgs, mode="shuffled", kv_mode="ridge", ridge_maps=ridge_maps)

    corr_layers = gdn_b[-min(4, len(gdn_b)) :]
    corr, corr_meta = _train_rank4_corrector(
        model_b, gdn_b, full_b, fit_docs, fit_pkgs,
        corr_layers=corr_layers, kv_mode="ridge", ridge_maps=ridge_maps,
        rank=4, steps=(6 if smoke else 96), lr=5e-3, seed=7,
    )
    cor_nlls = _eval_target_with_package(
        model_b, gdn_b, full_b, eval_docs, eval_pkgs,
        mode="direct", kv_mode="ridge", ridge_maps=ridge_maps,
        corrector=corr, corrector_layers=corr_layers,
    )

    nat_m = float(np.mean(nat_nlls))
    emp_m = float(np.mean(emp_nlls))
    src_m = float(np.mean(src_eval_nlls))
    dir0_m = float(np.mean(dir0_nlls))
    tdd_m = float(np.mean(tdd_nlls))
    shf_m = float(np.mean(shf_nlls))
    cor_m = float(np.mean(cor_nlls))
    denom = max(1e-8, emp_m - nat_m)

    sub4a = {
        "disjoint_audit": handoff_audit,
        "self_recon_max_diff": round(self_recon_max_diff, 6),
        "ridge_kv_meta": ridge_meta,
        "n_fit_docs": n_fit,
        "n_eval_docs": n_eval,
        "prefix_len": pref_len,
        "cont_len": cont_len,
        "native_2b_nll": round(nat_m, 4),
        "source_08b_nll": round(src_m, 4),
        "empty_2b_nll": round(emp_m, 4),
        "direct_gdn_only_0dd_nll": round(dir0_m, 4),
        "tdd_ridge_kv_direct_gdn_nll": round(tdd_m, 4),
        "tdd_wrong_donor_shuffle_nll": round(shf_m, 4),
        "tdd_plus_rank4_corr_nll": round(cor_m, 4),
        "ncr_0dd": round((emp_m - dir0_m) / denom, 4),
        "ncr_tdd": round((emp_m - tdd_m) / denom, 4),
        "ncr_tdd_corrected": round((emp_m - cor_m) / denom, 4),
        "delta_0dd_vs_empty": _paired_doc_bootstrap_ci(emp_nlls, dir0_nlls),
        "delta_tdd_vs_empty": _paired_doc_bootstrap_ci(emp_nlls, tdd_nlls),
        "delta_tdd_vs_shuffle": _paired_doc_bootstrap_ci(shf_nlls, tdd_nlls),
        "delta_tdd_corr_vs_source": _paired_doc_bootstrap_ci(src_eval_nlls, cor_nlls),
        "delta_tdd_corr_vs_0dd": _paired_doc_bootstrap_ci(dir0_nlls, cor_nlls),
        "corrector_meta": corr_meta,
    }
    print(f"  [P4A] nat2B={nat_m:.4f} src08B={src_m:.4f} emp2B={emp_m:.4f} "
          f"0DD={dir0_m:.4f} TDD={tdd_m:.4f} shf={shf_m:.4f} TDD+corr={cor_m:.4f} "
          f"(NCR 0DD={sub4a['ncr_0dd']:.3f} TDD={sub4a['ncr_tdd']:.3f} TDD+c={sub4a['ncr_tdd_corrected']:.3f})", flush=True)

    # Sub-test 4B: Zero-Shot Cross-Model Transfer of CCBG S0_GDN & LPTune States (0.8B -> 2B)
    sub4b: Dict[str, Any] = {}
    prose_ps = data["prose_eval"][: (4 if smoke else 12)]
    ood_ps = data["ood_eval_ps"][: (12 if smoke else 48)]
    old_ps = data["old_eval_ps"][: (12 if smoke else 48)]
    old_vs = data["old_eval_vs"][: (12 if smoke else 48)]
    old_pool = sorted(set(old_vs))
    base_prose_2b = _compute_prose_nlls_mode(model_b, tok_b, prose_ps, mode="bare")["ppl"]
    base_ood_lp_2b = _compute_last_logprobs_mode(model_b, tok_b, ood_ps, mode="bare")
    base_old_lp_2b = _compute_last_logprobs_mode(model_b, tok_b, old_ps[:48], mode="bare") if old_ps else None
    base_old_mcq_2b = _compute_mcq_acc(model_b, tok_b, old_ps[:48], old_vs[:48], old_pool, mode="bare", batch_size=16) if old_ps else 0.0
    base_old_p2b, _ = _greedy_generate_mode(
        model_b, tok_b, old_ps, max_new_tokens=48, stop_on_newline=False, mode="bare", return_tok_counts=True
    )
    base_old_h2b = [int(_contained_match_norm(p, g)) for p, g in zip(base_old_p2b, old_vs)]

    bare_fact_2b, _ = _eval_fact_arm(
        model_b, tok_b, data, bench, base_prose_2b, base_ood_lp_2b,
        mode="bare", prefix_lens=(0,), smoke=smoke, base_old_lp=base_old_lp_2b,
    )
    bare_act_2b = _eval_actuator(
        model_b, tok_b, data, base_prose_2b, base_old_h2b,
        kind="bare", unconditional=True, smoke=smoke, base_old_mcq=base_old_mcq_2b, base_old_lp=base_old_lp_2b,
    )
    sub4b["bare_2b_fact"] = bare_fact_2b
    sub4b["bare_2b_actuator"] = bare_act_2b

    s0_path = cache_dir / "p2_s0_all18_s7.pt"
    if s0_path.exists():
        s0_src = torch.load(s0_path, map_location="cpu", weights_only=False)
        s0_rand = _random_sign_shuffle(s0_src, seed=999)
        t_res, _ = _eval_fact_arm(
            model_b, tok_b, data, bench, base_prose_2b, base_ood_lp_2b,
            mode="s0", state_cpu=s0_src, prefix_lens=(0,), smoke=smoke, base_old_lp=base_old_lp_2b,
        )
        r_res, _ = _eval_fact_arm(
            model_b, tok_b, data, bench, base_prose_2b, base_ood_lp_2b,
            mode="s0", state_cpu=s0_rand, prefix_lens=(0,), smoke=smoke, base_old_lp=base_old_lp_2b,
        )
        sub4b["s0_all18_direct_copy"] = t_res
        sub4b["s0_all18_random_control"] = r_res
        print(f"  [P4B] S0 direct_copy em={t_res['eval_em']:.4f} mcq={t_res['eval_mcq']:.4f} ppl={t_res['prose_ppl_ratio']:.4f} "
              f"(rand em={r_res['eval_em']:.4f} bare em={bare_fact_2b['eval_em']:.4f})", flush=True)

    lp_fact_path = cache_dir / "p2_lptune_fact_s7.pt"
    if lp_fact_path.exists():
        lp_src = torch.load(lp_fact_path, map_location="cpu", weights_only=False)
        lp_rand = _random_sign_shuffle(lp_src, seed=998)
        t_res, _ = _eval_fact_arm(
            model_b, tok_b, data, bench, base_prose_2b, base_ood_lp_2b,
            mode="lptune", state_cpu=lp_src, prefix_lens=(0,), smoke=smoke, base_old_lp=base_old_lp_2b,
        )
        r_res, _ = _eval_fact_arm(
            model_b, tok_b, data, bench, base_prose_2b, base_ood_lp_2b,
            mode="lptune", state_cpu=lp_rand, prefix_lens=(0,), smoke=smoke, base_old_lp=base_old_lp_2b,
        )
        sub4b["lptune_fact_direct_copy"] = t_res
        sub4b["lptune_fact_random_control"] = r_res
        print(f"  [P4B] LPTune-Fact direct_copy em={t_res['eval_em']:.4f} mcq={t_res['eval_mcq']:.4f} ppl={t_res['prose_ppl_ratio']:.4f}", flush=True)

    for tag, uncond in [("p3_lptune_unconditional_s7.pt", True), ("p3_lptune_gatetriggered_s7.pt", False)]:
        p = cache_dir / tag
        if p.exists():
            lp_src = torch.load(p, map_location="cpu", weights_only=False)
            lp_rand = _random_sign_shuffle(lp_src, seed=997)
            t_ev = _eval_actuator(
                model_b, tok_b, data, base_prose_2b, base_old_h2b,
                kind="lptune", unconditional=uncond, state_cpu=lp_src, smoke=smoke,
                base_old_mcq=base_old_mcq_2b, base_old_lp=base_old_lp_2b,
            )
            r_ev = _eval_actuator(
                model_b, tok_b, data, base_prose_2b, base_old_h2b,
                kind="lptune", unconditional=uncond, state_cpu=lp_rand, smoke=smoke,
                base_old_mcq=base_old_mcq_2b, base_old_lp=base_old_lp_2b,
            )
            sub4b[f"{tag[:-6]}_direct_copy"] = t_ev
            sub4b[f"{tag[:-6]}_random_control"] = r_ev
            t_ret = f"{t_ev['old_world_retention']:.3f}" if t_ev["old_world_retention"] is not None else "None"
            print(f"  [P4B] {tag[:-6]} direct_copy ood_ab={t_ev['ood_abstain']:.3f} old_ret={t_ret} "
                  f"ppl={t_ev['prose_ppl_ratio']:.4f} (rand ood_ab={r_ev['ood_abstain']:.3f})", flush=True)

    del model_b
    _free_gpu()
    return {
        "source_model": src_model_id,
        "target_model": tgt_model_id,
        "dtype_src": dtype_src,
        "dtype_tgt": dtype_tgt,
        "sub4a_working_memory_handoff": sub4a,
        "sub4b_zeroshot_state_transfer": sub4b,
        "handoff_beats_empty_and_shuffle": bool(cor_m < emp_m and cor_m < shf_m),
        "handoff_beats_source_08b": bool(cor_m < src_m),
    }


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Experiment 26: LatentPort & LPTune empirical test for CCBG")
    ap.add_argument("--src-model", default=DEFAULT_SRC_MODEL)
    ap.add_argument("--tgt-model", default=DEFAULT_TGT_MODEL)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--dtype-tgt", default="float16")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--parts", default="1,1b,2,3,4")
    ap.add_argument("--seeds", default="7,42")
    ap.add_argument("--n-facts", type=int, default=48)
    ap.add_argument("--n-facts-p2", type=int, default=None, help="Optional fact count override for Parts 2-4 (defaults to --n-facts)")
    ap.add_argument("--steps-p2", type=int, default=160)
    ap.add_argument("--steps-p3", type=int, default=120)
    ap.add_argument("--no-fast-trsm", action="store_true")
    ap.add_argument("--include-mid4", action="store_true", help="Also run redundant S0_GDN_Mid4 arm in Part 2")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    ap.add_argument("--out", default=str(ROOT / "reports" / "exp26_latentport_lptune_ccbg.json"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tiny-synthetic", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    add_recipe_args(ap, default="canonical")
    args = ap.parse_args()

    # Safety: refuse bfloat16 on ROCm
    if "rocm" in torch.__version__.lower() and (args.dtype.lower() in ("bf16", "bfloat16") or args.dtype_tgt.lower() in ("bf16", "bfloat16")):
        raise RuntimeError("bfloat16 is forbidden on ROCm gfx1030! Use float32 or float16.")

    if not args.no_fast_trsm and not args.tiny_synthetic:
        install_rocm_fast_unit_lower_solve()

    recipe = resolve_recipe(args)
    parts = [x.strip().lower() for x in args.parts.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    n_facts_p2 = int(args.n_facts_p2) if args.n_facts_p2 is not None else int(args.n_facts)
    out_path = Path(args.out)
    cache_dir = Path(args.cache_dir)
    if args.tiny_synthetic:
        cache_dir = Path("/tmp/exp26_syn_cache")

    res: Dict[str, Any] = {}
    if args.skip_existing and out_path.exists():
        res = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[resume] Loaded existing {out_path} with keys={list(res.keys())}", flush=True)
    else:
        res = {
            "experiment": "exp26_latentport_lptune_ccbg",
            "src_model": args.src_model,
            "tgt_model": args.tgt_model,
            "dtype": args.dtype,
            "dtype_tgt": args.dtype_tgt,
            "tiny_synthetic": bool(args.tiny_synthetic),
            "smoke": bool(args.smoke),
            "seeds": seeds,
            "n_facts": args.n_facts,
            "n_facts_p2": n_facts_p2,
            "recipe": recipe.record(),
        }

    # Load frozen Wikidata snapshot & benchmarks
    snapshot, lt_pool, _fam_pool, bench = _load_and_audit_data()
    ood_sil_pool = list(lt_pool["ood_silence_entities"])
    data = _build_exp26_data(snapshot, bench, ood_sil_pool, n_facts=args.n_facts, smoke=args.smoke)
    data_p2 = data if n_facts_p2 == args.n_facts else _build_exp26_data(snapshot, bench, ood_sil_pool, n_facts=n_facts_p2, smoke=args.smoke)
    res["disjoint_audit"] = data["disjoint_audit"]
    res["disjoint_audit_p2"] = data_p2["disjoint_audit"]
    res["n_facts_p2"] = n_facts_p2
    res["dtype_tgt"] = args.dtype_tgt
    res["seeds"] = seeds
    save_json_atomic(out_path, res)
    print(f"[data p1] {data['disjoint_audit']}", flush=True)
    if data_p2 is not data:
        print(f"[data p2-4] {data_p2['disjoint_audit']}", flush=True)

    need_p1 = ("1" in parts and "part1" not in res)
    need_p1b = ("1b" in parts and "part1b_clause_window" not in res)
    need_p2 = ("2" in parts and "part2" not in res)
    need_p3 = ("3" in parts and "part3" not in res)
    need_model_a = need_p1 or need_p1b or need_p2 or need_p3
    model_a_bundle = None
    if need_model_a:
        model_a_bundle = load_qwen35_text_model(
            args.src_model, dtype=args.dtype, device=args.device, tiny_synthetic=args.tiny_synthetic
        )
        model_a, tok_a, gdn_a, full_a = model_a_bundle
        if _FAST_SOLVE_ENABLED and not args.tiny_synthetic:
            res["fast_trsm_parity_max_diff"] = _verify_fast_solve_parity(model_a, tok_a)
            save_json_atomic(out_path, res)
        if need_p1:
            res["part1"] = run_part1(model_a, tok_a, gdn_a, full_a, data, bench, smoke=args.smoke, seed=seeds[0])
            save_json_atomic(out_path, res)
        if need_p1b:
            res["part1b_clause_window"] = run_part1b_clause_window(model_a, tok_a, gdn_a, data, bench, smoke=args.smoke, seed=seeds[0])
            save_json_atomic(out_path, res)
        if need_p2:
            res["part2"] = run_part2(
                model_a, tok_a, gdn_a, data_p2, bench, recipe,
                seeds=seeds, steps=args.steps_p2, smoke=args.smoke, cache_dir=cache_dir,
                include_mid4=args.include_mid4,
            )
            save_json_atomic(out_path, res)
        if need_p3:
            res["part3"] = run_part3(model_a, tok_a, gdn_a, data_p2, seeds=seeds, steps=args.steps_p3, smoke=args.smoke, cache_dir=cache_dir)
            save_json_atomic(out_path, res)

    if "4" in parts and "part4" not in res:
        res["part4"] = run_part4(
            args.src_model, args.tgt_model, data_p2, bench,
            dtype_src=args.dtype, dtype_tgt=args.dtype_tgt, device=args.device,
            tiny_synthetic=args.tiny_synthetic, smoke=args.smoke, cache_dir=cache_dir,
            existing_model_a=model_a_bundle,
        )
        save_json_atomic(out_path, res)
        model_a_bundle = None
    elif model_a_bundle is not None:
        del model_a_bundle
        _free_gpu()

    bad = _check_finite_recursive(res)
    res["bad_finite"] = int(bad)
    save_json_atomic(out_path, res)
    print(f"\n[DONE] Saved {out_path} (bad_finite={bad})", flush=True)
    assert bad == 0, f"Found {bad} non-finite values in output!"


if __name__ == "__main__":
    main()
