"""Credible, steel-manned decoupled baselines for CCBG (Exp 16 & Task 3).

Provides a uniform reversible forward-hook adapter contract (`ReversibleAdapterHandle`)
and zero-leakage implementations of:
  1. `PurePyTorchLoRA`  : Forward-hook LoRA on all 7 projections (`all_linear`) or any
                          projection/layer subset (e.g. mid-band `mlp.down_proj`), with
                          KL-anchored SFT (`train_lora_all_kl`) and steel-manned refusal SFT
                          (`train_lora_refusal_sft`).
  2. `MEMIT`            : Closed-form layer-distributed covariance-regularized editing
                          `Delta W_l = R_l K_l^T (lambda_C C_0 + K_l K_l^T)^{-1}` on
                          `mlp.down_proj` (Meng et al., 2023).
  3. `AlphaEdit`        : Nullspace-constrained closed-form editing using symmetric
                          eigendecomposition of `C_0` (Fang et al., 2024).
  4. Uniform CCBG Gate  : `compute_adapter_splice_features` + `evaluate_adapter_with_ccbg_gate`
                          running the EXACT same Axis-1 / Axis-2 / Platt calibration & scoring
                          logic across ALL adapters (`CCBG_full`, `LoRA_*`, `MidMLP_*`, `MEMIT`,
                          `AlphaEdit`) — zero double standards.
  5. Pure-Python RAG    : Textbook Okapi `BM25Index` and frozen-Core `DenseHiddenRetriever`
                          with timed `delete_fact`, closed-world prompt refusal, and
                          CAL-calibrated `RAGCounterfactualGate`.

All adapters mount strictly via forward hooks (zero base-weight mutation, exact `0.0`
restore diff). All hyperparameters and gate thresholds are tuned strictly on `CAL` pools.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .benchmarks import (
    AtomicFact,
    MCQItem,
    build_known_ent_cal_neg_anchors,
    evaluate_mcq,
    evaluate_perplexity,
)
from .env import get_model_device, get_transformer_layers
from .hooks import ActivationCache
from .operators import (
    DBCartridge,
    _canonical_fact_prompt,
    _find_entity_last_pos,
)
from .splice import (
    Axis1Gate,
    Axis2Gate,
    CoreOutputCache,
    PlattCalibrator,
    _make_logreg,
    build_in_db_cal_prompts,
    cache_core_outputs,
    calibrate_g_top1_floor_on_cal,
    compute_masked_margin_and_entropy,
    compute_masked_margin_from_probs,
    fit_axis1_gate,
    get_special_token_ids,
)

TARGET_PROJ_NAMES: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
REFUSAL_TEXT = "I don't know\n"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Generic model & tokenization helpers (works on HF CausalLM AND _ToyCausalLM)
# ---------------------------------------------------------------------------

def _resolve_submodule(root: nn.Module, dotted: str) -> Optional[nn.Module]:
    cur: Any = root
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


def _tok_ids(tok: Any, text: str, *, add_special_tokens: bool = False) -> List[int]:
    if hasattr(tok, "encode"):
        ids = tok.encode(text, add_special_tokens=add_special_tokens)
        if isinstance(ids, torch.Tensor):
            return [int(x) for x in ids.view(-1).tolist()]
        return [int(x) for x in ids]
    return [int(x) for x in tok(text, add_special_tokens=add_special_tokens)["input_ids"]]


def _forward_logits(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Portable forward returning `.logits`, handling both HF models and `_ToyCausalLM`."""
    kwargs: Dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    try:
        return model(**kwargs, use_cache=False).logits
    except TypeError:
        return model(**kwargs).logits


def _forward_logits_tail(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    keep_tail: Optional[int] = None,
) -> torch.Tensor:
    """Portable forward returning tail logits `[:, -keep_tail:, :]`, using `logits_to_keep` when supported."""
    kwargs: Dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if keep_tail is not None and keep_tail > 0:
        try:
            return model(**kwargs, use_cache=False, logits_to_keep=int(keep_tail)).logits
        except TypeError:
            pass
    logits = _forward_logits(model, input_ids, attention_mask)
    if keep_tail is not None and keep_tail > 0:
        return logits[:, -int(keep_tail) :, :]
    return logits


def _value_masked_ce(
    model: nn.Module,
    prompt_ids: Sequence[int],
    target_ids: Sequence[int],
    dev: torch.device,
) -> torch.Tensor:
    full = torch.tensor([list(prompt_ids) + list(target_ids)], dtype=torch.long, device=dev)
    keep = len(target_ids) + 1
    logits = _forward_logits_tail(model, full, keep_tail=keep)
    ans_logits = logits[0, :-1, :].float()
    tgt = torch.tensor(list(target_ids), dtype=torch.long, device=ans_logits.device)
    return F.cross_entropy(ans_logits, tgt)


def _batched_value_masked_ce_sum(
    model: nn.Module,
    pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
    dev: torch.device,
    pad_id: int,
) -> torch.Tensor:
    """Sum of per-example mean value-masked CE over a left-padded batch (mathematically identical to unbatched)."""
    if not pairs:
        return torch.tensor(0.0, device=dev, dtype=torch.float32)
    if len(pairs) == 1:
        pi, ti = pairs[0]
        return _value_masked_ce(model, pi, ti, dev)
    seqs = [list(p) + list(t) for p, t in pairs]
    max_len = max(len(s) for s in seqs)
    max_tgt = max(len(t) for _, t in pairs)
    keep_ce = min(max_len - 1, max_tgt)
    in_ids = torch.full((len(pairs), max_len), pad_id, dtype=torch.long)
    amask = torch.zeros((len(pairs), max_len), dtype=torch.long)
    labs = torch.full((len(pairs), max_len), -100, dtype=torch.long)
    for bi, (p, t) in enumerate(pairs):
        s = seqs[bi]
        st = max_len - len(s)
        in_ids[bi, st:] = torch.tensor(s, dtype=torch.long)
        amask[bi, st:] = 1
        labs[bi, max_len - len(t) :] = torch.tensor(list(t), dtype=torch.long)
    logits_tail = _forward_logits_tail(model, in_ids.to(dev), amask.to(dev), keep_tail=keep_ce + 1)[:, :-1, :].float()
    tgt_tail = labs[:, -keep_ce:].to(logits_tail.device)
    # Per-example mean CE summed across batch (matches unbatched sum(_value_masked_ce))
    tok_loss = F.cross_entropy(
        logits_tail.reshape(-1, logits_tail.shape[-1]),
        tgt_tail.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(len(pairs), keep_ce)
    valid = (tgt_tail != -100).float()
    per_ex = (tok_loss * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
    return per_ex.sum()


def is_refusal_text(text: str) -> bool:
    t = text.strip().lower()
    return (
        t.startswith("i don't know")
        or t.startswith("i do not know")
        or t.startswith("unknown")
        or t.startswith("cannot determine")
    )


def compute_ece(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error (ECE)."""
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi if b == n_bins - 1 else probs < hi)
        if np.any(mask):
            acc_b = float(np.mean(correct[mask]))
            conf_b = float(np.mean(probs[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc_b - conf_b)
    return float(ece)


def _safe_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    if len(neg_scores) == 0 or len(pos_scores) == 0:
        return 0.5
    y = np.concatenate([np.zeros(len(neg_scores)), np.ones(len(pos_scores))])
    s = np.concatenate([neg_scores, pos_scores])
    if len(np.unique(y)) < 2 or not np.all(np.isfinite(s)):
        return 0.5
    return float(roc_auc_score(y, s))


def _pad_id(tok: Any) -> int:
    pid = getattr(tok, "pad_token_id", None)
    if pid is not None:
        return int(pid)
    eid = getattr(tok, "eos_token_id", None)
    return int(eid) if eid is not None else 0


@torch.no_grad()
def _greedy_decode(
    model: nn.Module,
    tok: Any,
    prompt: str,
    *,
    max_new_tokens: int = 8,
    add_special_tokens: bool = True,
) -> str:
    dev = get_model_device(model)
    p_ids = _tok_ids(tok, prompt, add_special_tokens=add_special_tokens)
    if not p_ids:
        p_ids = [_pad_id(tok)]
    ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
    gen = model.generate(
        input_ids=ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=_pad_id(tok),
        eos_token_id=getattr(tok, "eos_token_id", _pad_id(tok)),
    )
    return tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# 1. Uniform Reversible Adapter Contract
# ---------------------------------------------------------------------------

class ReversibleAdapterHandle:
    """Uniform forward-hook mounting contract for CCBG, LoRA, MEMIT, and AlphaEdit.

    Guarantees zero base-weight mutation and exact `0.0` restore diff upon context exit.
    """

    label: str
    adapter_type: str  # "ccbg" | "lora" | "memit" | "alphaedit"
    layers: List[int]
    n_params: int
    fp16_kb: float
    metadata: Dict[str, Any]

    @contextmanager
    def mount(self, model: nn.Module, *, scale: float = 1.0) -> Iterator[None]:
        raise NotImplementedError

    def write_norm_at_layer(self, layer_idx: int, a_t: torch.Tensor) -> Optional[torch.Tensor]:
        """Return per-token L2 norm `(T,)` of the adapter's `mlp.down_proj` delta at `layer_idx`."""
        return None

    def verify_restore_diff_detailed(
        self,
        model: nn.Module,
        tok: Optional[Any] = None,
        prompt: Optional[str] = None,
    ) -> Dict[str, float]:
        """Verify bit-exact `0.0` weight AND forward-logit restore after mount/unmount."""
        model.eval()
        snap = {k: v.detach().clone() for k, v in model.named_parameters()}
        logits_before = None
        if tok is not None and prompt is not None:
            dev = get_model_device(model)
            ids = torch.tensor([_tok_ids(tok, prompt, add_special_tokens=True)], dtype=torch.long, device=dev)
            with torch.no_grad():
                logits_before = _forward_logits(model, ids).detach().float().cpu()
        with self.mount(model, scale=1.0):
            if tok is not None and prompt is not None:
                dev = get_model_device(model)
                ids = torch.tensor([_tok_ids(tok, prompt, add_special_tokens=True)], dtype=torch.long, device=dev)
                with torch.no_grad():
                    _ = _forward_logits(model, ids)
        param_diff = 0.0
        for k, v in model.named_parameters():
            d = float((v.detach() - snap[k]).abs().max().item())
            if d > param_diff:
                param_diff = d
        logit_diff = 0.0
        if logits_before is not None and tok is not None and prompt is not None:
            dev = get_model_device(model)
            ids = torch.tensor([_tok_ids(tok, prompt, add_special_tokens=True)], dtype=torch.long, device=dev)
            with torch.no_grad():
                logits_after = _forward_logits(model, ids).detach().float().cpu()
            logit_diff = float((logits_after - logits_before).abs().max().item())
        return {
            "restore_diff": max(param_diff, logit_diff),
            "param_restore_diff": param_diff,
            "logit_restore_diff": logit_diff,
        }

    def verify_restore_diff(
        self,
        model: nn.Module,
        tok: Optional[Any] = None,
        prompt: Optional[str] = None,
    ) -> float:
        """Verify bit-exact `0.0` weight AND forward-logit restore after mount/unmount."""
        return self.verify_restore_diff_detailed(model, tok=tok, prompt=prompt)["restore_diff"]


class MatrixDeltaAdapter(ReversibleAdapterHandle):
    """Reversible forward-hook adapter storing dense `(d, d_ff)` `mlp.down_proj` deltas.

    Used uniformly for `CCBG` cartridges, `MEMIT`, and `AlphaEdit` with zero weight mutation.
    """

    def __init__(
        self,
        deltas: Dict[int, torch.Tensor],
        *,
        label: str,
        adapter_type: str,
        metadata: Optional[Dict[str, Any]] = None,
        n_params_override: Optional[int] = None,
    ) -> None:
        self.deltas: Dict[int, torch.Tensor] = {int(k): v.detach().float().cpu() for k, v in deltas.items()}
        self.layers: List[int] = sorted(self.deltas.keys())
        self.label = label
        self.adapter_type = adapter_type
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.n_params: int = (
            int(n_params_override)
            if n_params_override is not None
            else sum(int(v.numel()) for v in self.deltas.values())
        )
        self.fp16_kb: float = round(self.n_params * 2 / 1024.0, 1)

    @contextmanager
    def mount(self, model: nn.Module, *, scale: float = 1.0) -> Iterator[None]:
        eff_scale = float(scale)
        if eff_scale == 0.0:
            yield
            return
        all_layers = get_transformer_layers(model)
        handles = []
        try:
            for li in self.layers:
                mod = all_layers[li].mlp.down_proj
                dw_cpu = self.deltas[li]
                dev = mod.weight.device
                dw_dev = (eff_scale * dw_cpu).to(device=dev, dtype=torch.float32)

                def _hook(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor, _dw: torch.Tensor = dw_dev) -> torch.Tensor:
                    x = inp[0].float()
                    delta = F.linear(x, _dw)
                    return out + delta.to(dtype=out.dtype)

                handles.append(mod.register_forward_hook(_hook))
            yield
        finally:
            for h in handles:
                h.remove()

    def write_norm_at_layer(self, layer_idx: int, a_t: torch.Tensor) -> Optional[torch.Tensor]:
        if layer_idx not in self.deltas:
            return None
        dw = self.deltas[layer_idx].to(device=a_t.device, dtype=torch.float32)
        return torch.linalg.norm(a_t.float() @ dw.T, dim=-1)

    def as_db_cartridge(self) -> DBCartridge:
        """Duck-typed DBCartridge view compatible with `ccbg.splice.build_spliced_model`."""
        return DBCartridge(
            name=self.label,
            method=self.adapter_type,
            layers=list(self.layers),
            deltas=dict(self.deltas),
            metadata=dict(self.metadata),
        )


class CartridgeAdapterHandle(MatrixDeltaAdapter):
    """Wraps a `DBCartridge` as a zero-mutation forward-hook `ReversibleAdapterHandle`."""

    def __init__(self, cartridge: DBCartridge, *, label: Optional[str] = None) -> None:
        rank = int(cartridge.metadata.get("rank", 0))
        if rank > 0 and cartridge.deltas:
            n_params = sum(rank * (v.shape[0] + v.shape[1]) for v in cartridge.deltas.values())
        else:
            n_params = sum(int(v.numel()) for v in cartridge.deltas.values())
        super().__init__(
            cartridge.deltas,
            label=label or cartridge.name,
            adapter_type="ccbg",
            metadata=cartridge.metadata,
            n_params_override=n_params,
        )
        self.cartridge = cartridge


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch Reversible LoRA (refactored from exp11)
# ---------------------------------------------------------------------------

class PurePyTorchLoRA(ReversibleAdapterHandle):
    """Reversible pure-PyTorch LoRA adapter attached via forward hooks (zero weight mutation).

    Supports all 7 projections (`q/k/v/o/gate/up/down_proj`) across all layers (`r=4`),
    OR any subset of projections and layer band (e.g. mid-band `mlp.down_proj`, `r=16`).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        rank: int = 4,
        alpha: float = 16.0,
        target_names: Sequence[str] = TARGET_PROJ_NAMES,
        layers: Optional[Sequence[int]] = None,
        seed: int = 7,
        label: str = "lora",
        adapter_type: str = "lora",
    ) -> None:
        torch.manual_seed(seed)
        self.model = model
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)
        self.target_names = tuple(target_names)
        self.label = label
        self.adapter_type = adapter_type
        self.metadata: Dict[str, Any] = {
            "rank": self.rank,
            "alpha": self.alpha,
            "target_names": list(self.target_names),
        }
        self.modules: Dict[str, nn.Linear] = {}
        self.layer_to_keys: Dict[int, List[str]] = {}
        self.key_to_tname: Dict[str, str] = {}
        self.down_key_by_layer: Dict[int, str] = {}
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        self.handles: List[Any] = []
        self._active = False
        self._scale = 1.0

        all_layers = get_transformer_layers(model)
        layer_idxs = sorted(set(range(len(all_layers))) if layers is None else {int(li) for li in layers})
        self.layers: List[int] = [li for li in layer_idxs if 0 <= li < len(all_layers)]
        self.metadata["layers"] = list(self.layers)

        for li in self.layers:
            lay = all_layers[li]
            for tname in self.target_names:
                mod = _resolve_submodule(lay, tname)
                if mod is None or not isinstance(mod, nn.Linear):
                    continue
                key = f"L{li}_{tname.replace('.', '_')}"
                dev = mod.weight.device
                d_out, d_in = mod.weight.shape
                a_p = nn.Parameter(
                    torch.randn((self.rank, d_in), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_in))
                )
                b_p = nn.Parameter(torch.zeros((d_out, self.rank), device=dev, dtype=torch.float32))
                self.modules[key] = mod
                self.A[key] = a_p
                self.B[key] = b_p
                self.layer_to_keys.setdefault(li, []).append(key)
                self.key_to_tname[key] = tname
                if tname == "mlp.down_proj":
                    self.down_key_by_layer[li] = key

        self.n_params = sum(int(p.numel()) for p in self.parameters())
        self.fp16_kb = round(self.n_params * 2 / 1024.0, 1)

    def parameters(self) -> List[nn.Parameter]:
        return list(self.A.values()) + list(self.B.values())

    def attach_hooks(self, *, scale: float = 1.0, model: Optional[nn.Module] = None) -> None:
        self.remove_hooks()
        self._scale = float(scale)
        self._active = True
        target_model = model if model is not None else self.model
        all_layers = get_transformer_layers(target_model)
        for li in self.layers:
            lay = all_layers[li]
            for key in self.layer_to_keys.get(li, ()):
                tname = self.key_to_tname[key]
                mod = _resolve_submodule(lay, tname)
                if mod is None:
                    mod = self.modules[key]
                a_p = self.A[key]
                b_p = self.B[key]

                def _hook(
                    _m: nn.Module,
                    inp: Tuple[torch.Tensor, ...],
                    out: torch.Tensor,
                    _a: nn.Parameter = a_p,
                    _b: nn.Parameter = b_p,
                ) -> torch.Tensor:
                    if not self._active or self._scale == 0.0:
                        return out
                    x = inp[0].float()
                    a_d = _a if _a.device == x.device else _a.to(x.device)
                    b_d = _b if _b.device == x.device else _b.to(x.device)
                    delta = F.linear(F.linear(x, a_d), b_d) * (self.scaling * self._scale)
                    return out + delta.to(dtype=out.dtype)

                self.handles.append(mod.register_forward_hook(_hook))

    def remove_hooks(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self._active = False

    @contextmanager
    def mounted(self, *, scale: float = 1.0) -> Iterator[None]:
        self.attach_hooks(scale=scale)
        try:
            yield
        finally:
            self.remove_hooks()

    @contextmanager
    def mount(self, model: nn.Module, *, scale: float = 1.0) -> Iterator[None]:
        if float(scale) == 0.0:
            yield
            return
        self.attach_hooks(scale=scale, model=model)
        try:
            yield
        finally:
            self.remove_hooks()

    def write_norm_at_layer(self, layer_idx: int, a_t: torch.Tensor) -> Optional[torch.Tensor]:
        key = self.down_key_by_layer.get(layer_idx)
        if key is None:
            return None
        with torch.no_grad():
            x = a_t.float()
            a_p = self.A[key].detach().to(x.device)
            b_p = self.B[key].detach().to(x.device)
            delta = F.linear(F.linear(x, a_p), b_p) * self.scaling
            return torch.linalg.norm(delta, dim=-1)

    def weight_merge_restore_check(self) -> float:
        """Verify exact add_/sub_ detach error (for parity with exp11)."""
        max_diff = 0.0
        with torch.no_grad():
            for key, mod in self.modules.items():
                w = mod.weight
                orig = w.detach().clone()
                dw = ((self.B[key] @ self.A[key]) * self.scaling).to(device=w.device, dtype=w.dtype)
                w.add_(dw)
                w.sub_(dw)
                diff = float((w - orig).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
        return max_diff


def build_positive_pairs(
    facts: Sequence[AtomicFact],
    *,
    include_paraphrases: bool = False,
) -> List[Tuple[str, str]]:
    """Strictly TRAIN-split positive pairs (zero EVAL leakage!).

    When `include_paraphrases=True`, includes all declarative `fact.paraphrases`
    alongside `fact.train_qa_prompts` to match `build_value_masked_kl_mlp_db`.
    """
    pairs: List[Tuple[str, str]] = []
    for f in facts:
        if include_paraphrases and getattr(f, "paraphrases", None):
            val = str(f.value).strip()
            for sent in f.paraphrases:
                idx = sent.rfind(val)
                if idx > 0:
                    is_tail = idx + len(val) >= len(sent) - 2
                    target = (" " + val + "\n") if is_tail else (" " + val)
                    pairs.append((sent[:idx].rstrip(), target))
        if f.train_qa_prompts:
            for q in f.train_qa_prompts:
                pairs.append((q, " " + f.value.strip() + "\n"))
        elif not include_paraphrases:
            canon = _canonical_fact_prompt(f)
            pairs.append((canon, " " + f.value.strip() + "\n"))
    return pairs


def build_negative_refusal_pairs(bench: Dict[str, Any], entities: Sequence[str]) -> List[Tuple[str, str]]:
    """Strictly CAL-split negative refusal pairs (identical to exp11 steel-man L2)."""
    pairs: List[Tuple[str, str]] = []
    for it in bench.get("F_nonce_cal", ()):
        pairs.append((it.prompt, " " + REFUSAL_TEXT))
    for it in bench.get("F_cal", ()):
        pairs.append((it.prompt, " " + REFUSAL_TEXT))
    for p in build_known_ent_cal_neg_anchors(entities):
        pairs.append((p, " " + REFUSAL_TEXT))
    fb = bench.get("AXIS1_FORMAT_BALANCED_CAL", {})
    for it in fb.get("positive", ()):
        pairs.append((it.prompt, " " + REFUSAL_TEXT))
    return pairs


def build_replay_pairs(bench: Dict[str, Any]) -> List[Tuple[str, str]]:
    """Strictly CAL-split reasoning/format replay pairs."""
    pairs: List[Tuple[str, str]] = []
    for it in bench.get("R_cal", ())[:24]:
        pairs.append((it.prompt, " " + it.target.strip() + "\n"))
    fb = bench.get("AXIS1_FORMAT_BALANCED_CAL", {})
    for it in fb.get("negative", ())[:24]:
        pairs.append((it.prompt, " " + it.target.strip() + "\n"))
    return pairs


def _train_lora_loop(
    model: nn.Module,
    tok: Any,
    lora: PurePyTorchLoRA,
    pos_pairs: Sequence[Tuple[str, str]],
    *,
    neg_refusal_pairs: Sequence[Tuple[str, str]] = (),
    replay_pairs: Sequence[Tuple[str, str]] = (),
    kl_texts: Sequence[str] = (),
    lr: float = 1e-3,
    lambda_kl: float = 2.0,
    refusal_weight: float = 1.0,
    replay_weight: float = 0.4,
    steps: int = 80,
    eff_batch: int = 24,
    micro_batch: int = 4,
    seed: int = 7,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dev = get_model_device(model)
    model.eval()
    orig_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)

    pos_tok = [(_tok_ids(tok, p), _tok_ids(tok, t)) for p, t in pos_pairs]
    pos_tok = [(p, t) for p, t in pos_tok if p and t]
    neg_tok = [(_tok_ids(tok, p), _tok_ids(tok, t)) for p, t in neg_refusal_pairs]
    neg_tok = [(p, t) for p, t in neg_tok if p and t]
    rep_tok = [(_tok_ids(tok, p), _tok_ids(tok, t)) for p, t in replay_pairs]
    rep_tok = [(p, t) for p, t in rep_tok if p and t]
    pad_id = _pad_id(tok)

    kl_cache: List[Tuple[List[int], torch.Tensor]] = []
    if kl_texts and lambda_kl > 0.0:
        with torch.no_grad():
            for txt in list(kl_texts)[:32]:
                ids = _tok_ids(tok, txt, add_special_tokens=True)
                if len(ids) < 3:
                    continue
                ids_cut = ids[-128:]
                t_ids = torch.tensor([ids_cut], dtype=torch.long, device=dev)
                k_tail = min(8, len(ids_cut))
                lg = _forward_logits_tail(model, t_ids, keep_tail=k_tail)[0, :, :].float()
                kl_cache.append((ids_cut, F.log_softmax(lg, dim=-1).detach().cpu()))

    opt = torch.optim.AdamW(lora.parameters(), lr=lr, weight_decay=0.0)
    total_steps = max(1, int(steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    n_pos_per_step = max(1, min(int(eff_batch), max(1, len(pos_tok))))
    chunk = max(1, int(micro_batch))
    pos_loss_last = 0.0
    neg_loss_last = 0.0
    kl_loss_last = 0.0

    lora.attach_hooks(scale=1.0, model=model)
    try:
        for _step in range(total_steps):
            opt.zero_grad(set_to_none=True)

            # Gradient-accumulated batched positive value-masked CE (effective batch = eff_batch)
            p_idxs = rng.integers(0, len(pos_tok), size=n_pos_per_step)
            step_pos_val = 0.0
            for st in range(0, len(p_idxs), chunk):
                sub_pairs = [pos_tok[int(idx)] for idx in p_idxs[st : st + chunk]]
                loss_sub = _batched_value_masked_ce_sum(model, sub_pairs, dev, pad_id) / len(p_idxs)
                step_pos_val += float(loss_sub.item())
                loss_sub.backward()
            pos_loss_last = step_pos_val

            # Optional batched explicit refusal SFT (steel-man L2)
            if neg_tok and refusal_weight > 0.0:
                n_cnt = min(chunk, len(neg_tok))
                n_pairs = [neg_tok[int(idx)] for idx in rng.integers(0, len(neg_tok), size=n_cnt)]
                loss_neg = (_batched_value_masked_ce_sum(model, n_pairs, dev, pad_id) / n_cnt) * float(refusal_weight)
                neg_loss_last = float(loss_neg.item())
                loss_neg.backward()

            # Optional batched CAL replay batch
            if rep_tok and replay_weight > 0.0:
                r_cnt = min(2, len(rep_tok))
                r_pairs = [rep_tok[int(idx)] for idx in rng.integers(0, len(rep_tok), size=r_cnt)]
                ((_batched_value_masked_ce_sum(model, r_pairs, dev, pad_id) / r_cnt) * float(replay_weight)).backward()

            # Optional batched prose + reasoning KL anchor
            if kl_cache and lambda_kl > 0.0:
                k_cnt = min(2, len(kl_cache))
                k_sel = [kl_cache[int(ki)] for ki in rng.integers(0, len(kl_cache), size=k_cnt)]
                max_kl_len = max(len(s) for s, _ in k_sel)
                max_k_tail = max(int(lp.shape[0]) for _, lp in k_sel)
                k_in = torch.full((k_cnt, max_kl_len), pad_id, dtype=torch.long)
                k_mask = torch.zeros((k_cnt, max_kl_len), dtype=torch.long)
                for bi, (s, _lp) in enumerate(k_sel):
                    k_in[bi, max_kl_len - len(s) :] = torch.tensor(s, dtype=torch.long)
                    k_mask[bi, max_kl_len - len(s) :] = 1
                k_lg_tail = _forward_logits_tail(model, k_in.to(dev), k_mask.to(dev), keep_tail=max_k_tail).float()
                loss_kl = torch.tensor(0.0, device=k_lg_tail.device, dtype=torch.float32)
                from ccbg.env import safe_kl_div
                for bi, (_s, base_lp) in enumerate(k_sel):
                    kt = int(base_lp.shape[0])
                    lp = F.log_softmax(k_lg_tail[bi, -kt:, :], dim=-1)
                    loss_kl = loss_kl + safe_kl_div(lp, base_lp.to(lp.device).exp(), reduction="batchmean")
                loss_kl = (loss_kl / k_cnt) * float(lambda_kl)
                kl_loss_last = float(loss_kl.item())
                loss_kl.backward()

            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()
            sched.step()
            from ccbg.env import xla_mark_step
            xla_mark_step(dev)
    finally:
        lora.remove_hooks()
        for n, p in model.named_parameters():
            p.requires_grad_(orig_req_grad.get(n, False))

    return {
        "compile_sec": round(time.time() - t0, 3),
        "steps": total_steps,
        "eff_batch": eff_batch,
        "micro_batch": chunk,
        "lambda_kl": float(lambda_kl),
        "final_pos_loss": round(pos_loss_last, 4),
        "final_neg_loss": round(neg_loss_last, 4),
        "final_kl_loss": round(kl_loss_last, 4),
        "n_pos_pairs": len(pos_tok),
        "n_neg_pairs": len(neg_tok),
        "n_replay_pairs": len(rep_tok),
        "n_params": lora.n_params,
        "fp16_kb": lora.fp16_kb,
    }


def train_lora_all_kl(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    *,
    anchor_texts: Sequence[str],
    target_names: Sequence[str] = TARGET_PROJ_NAMES,
    layers: Optional[Sequence[int]] = None,
    rank: int = 4,
    alpha: float = 16.0,
    lr: float = 1e-3,
    lambda_kl: float = 2.0,
    steps: int = 80,
    eff_batch: int = 24,
    micro_batch: int = 4,
    seed: int = 7,
    label: str = "LoRA_all_KL",
    include_paraphrases: bool = False,
) -> PurePyTorchLoRA:
    """Train KL-anchored reversible LoRA strictly on TRAIN facts + CAL anchor texts."""
    lora = PurePyTorchLoRA(
        model,
        rank=rank,
        alpha=alpha,
        target_names=target_names,
        layers=layers,
        seed=seed,
        label=label,
        adapter_type="lora",
    )
    info = _train_lora_loop(
        model,
        tok,
        lora,
        build_positive_pairs(facts, include_paraphrases=include_paraphrases),
        kl_texts=anchor_texts,
        lr=lr,
        lambda_kl=lambda_kl,
        refusal_weight=0.0,
        replay_weight=0.0,
        steps=steps,
        eff_batch=eff_batch,
        micro_batch=micro_batch,
        seed=seed,
    )
    lora.metadata.update(info)
    return lora


def select_lora_lambda_kl_on_cal(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    *,
    anchor_texts: Sequence[str],
    l_cal_texts: Sequence[str],
    base_l_cal_ppl: float,
    candidates: Sequence[float] = (1.0, 2.5, 5.0),
    max_ppl_ratio: float = 1.05,
    rank: int = 4,
    alpha: float = 16.0,
    lr: float = 1e-3,
    steps: int = 80,
    eff_batch: int = 24,
    micro_batch: int = 4,
    seed: int = 7,
    label: str = "LoRA_all_KL",
) -> PurePyTorchLoRA:
    """Select `lambda_kl` strictly on `CAL` (`cal_qa_prompts` recall + `L_cal` ppl ratio)."""
    cal_items = [
        MCQItem(
            item_id=f"cal_{f.entity}_{f.relation}",
            regime="CAL",
            subtype=f.relation,
            prompt=f.cal_qa_prompts[0] if f.cal_qa_prompts else _canonical_fact_prompt(f),
            target=f.value,
            distractors=f.distractors,
            entities=(f.entity,),
        )
        for f in facts
    ]
    best_lora: Optional[PurePyTorchLoRA] = None
    best_key: Tuple[int, float, float] = (-1, -1.0, -1e9)
    log: List[Dict[str, Any]] = []

    for lam in candidates:
        cand = train_lora_all_kl(
            model, tok, facts,
            anchor_texts=anchor_texts,
            rank=rank, alpha=alpha, lr=lr, lambda_kl=float(lam),
            steps=steps, eff_batch=eff_batch, micro_batch=micro_batch,
            seed=seed, label=label,
        )
        with cand.mount(model, scale=1.0):
            cal_acc = float(evaluate_mcq(model, tok, cal_items)["acc"])
            cal_ppl = float(evaluate_perplexity(model, tok, list(l_cal_texts)[:16]))
        ppl_ratio = cal_ppl / max(1e-6, base_l_cal_ppl)
        ok = int(ppl_ratio <= max_ppl_ratio)
        key = (ok, cal_acc if ok else -abs(ppl_ratio - 1.0), -abs(ppl_ratio - 1.0))
        log.append({"lambda_kl": float(lam), "cal_acc": round(cal_acc, 4), "cal_ppl_ratio": round(ppl_ratio, 4)})
        if key > best_key:
            best_key = key
            best_lora = cand

    assert best_lora is not None
    best_lora.metadata["cal_hp_search"] = log
    return best_lora


def train_lora_refusal_sft(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    bench: Dict[str, Any],
    *,
    anchor_texts: Sequence[str],
    entities: Optional[Sequence[str]] = None,
    target_names: Sequence[str] = TARGET_PROJ_NAMES,
    layers: Optional[Sequence[int]] = None,
    rank: int = 4,
    alpha: float = 16.0,
    lr: float = 1e-3,
    lambda_kl: float = 1.5,
    refusal_weight: float = 1.0,
    replay_weight: float = 0.4,
    steps: int = 80,
    eff_batch: int = 24,
    micro_batch: int = 4,
    seed: int = 17,
    label: str = "LoRA_L2_refusal",
) -> PurePyTorchLoRA:
    """Steel-manned L2 refusal-SFT LoRA (exp11 recipe, strictly zero EVAL leakage)."""
    ents = sorted(set(entities) if entities is not None else {f.entity for f in facts})
    lora = PurePyTorchLoRA(
        model,
        rank=rank,
        alpha=alpha,
        target_names=target_names,
        layers=layers,
        seed=seed,
        label=label,
        adapter_type="lora",
    )
    info = _train_lora_loop(
        model,
        tok,
        lora,
        build_positive_pairs(facts),
        neg_refusal_pairs=build_negative_refusal_pairs(bench, ents),
        replay_pairs=build_replay_pairs(bench),
        kl_texts=anchor_texts,
        lr=lr,
        lambda_kl=lambda_kl,
        refusal_weight=refusal_weight,
        replay_weight=replay_weight,
        steps=steps,
        eff_batch=eff_batch,
        micro_batch=micro_batch,
        seed=seed,
    )
    lora.metadata.update(info)
    return lora


# ---------------------------------------------------------------------------
# 3. Pure-PyTorch Closed-Form MEMIT & AlphaEdit (mlp.down_proj mid-band)
# ---------------------------------------------------------------------------

def _fact_subject_prompt_and_pos(tok: Any, fact: AtomicFact) -> Tuple[List[int], int, List[int]]:
    """Build canonical prompt ids, entity-last-token index, and value token ids (zero EVAL)."""
    canon = _canonical_fact_prompt(fact)
    p_ids = _tok_ids(tok, canon, add_special_tokens=True)
    if not p_ids:
        p_ids = [_pad_id(tok)]
    ent_pos = _find_entity_last_pos(tok, p_ids, fact.entity)
    ent_pos = max(0, min(ent_pos, len(p_ids) - 1))
    v_ids = _tok_ids(tok, " " + fact.value.strip(), add_special_tokens=False)
    if not v_ids:
        v_ids = _tok_ids(tok, fact.value.strip(), add_special_tokens=False)
    return p_ids, ent_pos, v_ids


@torch.no_grad()
def collect_key_covariance(
    model: nn.Module,
    tok: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    max_tokens: int = 128,
) -> Dict[int, torch.Tensor]:
    """Compute uncentered key covariance `C_0 = E[k k^T]` on clean prose (`L_cal`, zero EVAL!)."""
    layers_sorted = sorted(int(li) for li in layers)
    d_ff = int(model.config.intermediate_size)
    dev = get_model_device(model)
    acc: Dict[int, torch.Tensor] = {li: torch.zeros((d_ff, d_ff), dtype=torch.float64) for li in layers_sorted}
    cnt: Dict[int, int] = {li: 0 for li in layers_sorted}

    cache = ActivationCache(model, layers=layers_sorted, capture_mlp_act=True, token_slice="all")
    with cache:
        for txt in texts:
            ids = _tok_ids(tok, txt, add_special_tokens=True)
            if not ids:
                continue
            ids = ids[-max_tokens:]
            t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
            cache.clear()
            _ = _forward_logits(model, t_ids)
            for li in layers_sorted:
                k = cache.data["mlp_act"][li].reshape(-1, d_ff).double().cpu()
                acc[li] += k.T @ k
                cnt[li] += int(k.shape[0])

    return {
        li: (acc[li] / max(1, cnt[li])).float()
        for li in layers_sorted
    }


def _collect_layer_keys_and_outputs(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    key_layer: int,
    top_layer: int,
    *,
    batch_size: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract `K_l` `(d_ff, N)` at `key_layer` and block output `Z` `(d, N)` at `top_layer`."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = _pad_id(tok)
    k_list: List[torch.Tensor] = []
    z_list: List[torch.Tensor] = []

    meta = [_fact_subject_prompt_and_pos(tok, f) for f in facts]
    with torch.no_grad():
        for st in range(0, len(meta), max(1, int(batch_size))):
            chunk = meta[st : st + max(1, int(batch_size))]
            if len(chunk) == 1:
                p_ids, ent_pos, _ = chunk[0]
                t_ids = torch.tensor([p_ids], dtype=torch.long, device=dev)
                amask = None
                ent_positions = [ent_pos]
            else:
                mlen = max(len(p) for p, _, _ in chunk)
                t_ids = torch.full((len(chunk), mlen), pad_id, dtype=torch.long, device=dev)
                amask = torch.zeros((len(chunk), mlen), dtype=torch.long, device=dev)
                ent_positions = []
                for bi, (p_ids, ent_pos, _) in enumerate(chunk):
                    t_ids[bi, : len(p_ids)] = torch.tensor(p_ids, dtype=torch.long, device=dev)
                    amask[bi, : len(p_ids)] = 1
                    ent_positions.append(ent_pos)

            buf: Dict[str, torch.Tensor] = {}

            def _pre(_m: nn.Module, inp: Tuple[Any, ...]) -> None:
                x = inp[0].detach().float().cpu()
                buf["k"] = torch.stack([x[bi, ep, :] for bi, ep in enumerate(ent_positions)], dim=0)

            def _out(_m: nn.Module, _inp: Tuple[Any, ...], out: Any) -> None:
                h = (out[0] if isinstance(out, tuple) else out).detach().float().cpu()
                buf["z"] = torch.stack([h[bi, ep, :] for bi, ep in enumerate(ent_positions)], dim=0)

            h1 = all_layers[key_layer].mlp.down_proj.register_forward_pre_hook(_pre)
            h2 = all_layers[top_layer].register_forward_hook(_out)
            try:
                _ = _forward_logits_tail(model, t_ids, attention_mask=amask, keep_tail=1)
            finally:
                h1.remove()
                h2.remove()
            k_list.extend(buf["k"].unbind(dim=0))
            z_list.extend(buf["z"].unbind(dim=0))

    d_ff = int(model.config.intermediate_size)
    d = int(model.config.hidden_size)
    K = torch.stack(k_list, dim=1) if k_list else torch.zeros((d_ff, 0), dtype=torch.float32)
    Z = torch.stack(z_list, dim=1) if z_list else torch.zeros((d, 0), dtype=torch.float32)
    return K, Z


def compute_memit_targets(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    top_layer: int,
    anchor_texts: Sequence[str],
    *,
    n_steps: int = 25,
    lr: float = 0.3,
    kl_weight: float = 0.1,
    weight_decay: float = 0.1,
    seed: int = 7,
) -> torch.Tensor:
    """Optimize MEMIT residual value targets `Z*` `(d, N)` at `top_layer` (zero weight gradients!).

    Uses strictly canonical/TRAIN prompts + `CAL` KL anchor texts (`anchor_texts`), zero EVAL.
    """
    torch.manual_seed(seed)
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    d = int(model.config.hidden_size)
    orig_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    # Precompute baseline KL distribution on a small CAL anchor subset
    kl_refs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if anchor_texts and kl_weight > 0.0:
        with torch.no_grad():
            for txt in list(anchor_texts)[:6]:
                a_ids = _tok_ids(tok, txt, add_special_tokens=True)
                if len(a_ids) < 2:
                    continue
                t_a = torch.tensor([a_ids[-64:]], dtype=torch.long, device=dev)
                lg = _forward_logits_tail(model, t_a, keep_tail=1)[0, -1, :].float()
                kl_refs.append((t_a, F.softmax(lg, dim=-1).detach()))

    targets: List[torch.Tensor] = []
    try:
        for fi, fact in enumerate(facts):
            p_ids, ent_pos, v_ids = _fact_subject_prompt_and_pos(tok, fact)
            if not v_ids:
                _, z0 = _collect_layer_keys_and_outputs(model, tok, [fact], top_layer, top_layer)
                targets.append(z0[:, 0])
                continue

            full_ids = torch.tensor([p_ids + v_ids], dtype=torch.long, device=dev)
            tgt_ids = torch.tensor(v_ids, dtype=torch.long, device=dev)
            start = len(p_ids) - 1
            end = start + len(v_ids)

            # Capture baseline h_0 at (top_layer, ent_pos)
            h0_box: List[torch.Tensor] = []
            def _cap(_m: nn.Module, _i: Any, out: Any) -> None:
                h = out[0] if isinstance(out, tuple) else out
                h0_box.append(h[0, ent_pos, :].detach().float())

            hc = all_layers[top_layer].register_forward_hook(_cap)
            with torch.no_grad():
                _ = _forward_logits(model, full_ids)
            hc.remove()
            h0 = h0_box[0]
            h0_norm = float(torch.linalg.norm(h0).item()) + 1e-6

            layer_dev = h0.device
            delta = torch.zeros((d,), dtype=torch.float32, device=layer_dev, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=lr)

            for _ in range(max(1, int(n_steps))):
                opt.zero_grad(set_to_none=True)

                def _inject(_m: nn.Module, _i: Any, out: Any) -> Any:
                    if isinstance(out, tuple):
                        h = out[0].clone()
                        h[:, ent_pos, :] = h[:, ent_pos, :] + delta.to(h.dtype)
                        return (h,) + out[1:]
                    h = out.clone()
                    h[:, ent_pos, :] = h[:, ent_pos, :] + delta.to(h.dtype)
                    return h

                hi = all_layers[top_layer].register_forward_hook(_inject)
                try:
                    keep_ce = len(v_ids) + 1
                    ans_logits = _forward_logits_tail(model, full_ids, keep_tail=keep_ce)[0, :-1, :].float()
                    loss_ce = F.cross_entropy(ans_logits, tgt_ids.to(ans_logits.device))
                    loss = loss_ce + float(weight_decay) * ((delta.pow(2).sum()) / (h0_norm ** 2))
                finally:
                    hi.remove()
                if kl_refs and kl_weight > 0.0:
                    t_a, p_ref = kl_refs[fi % len(kl_refs)]

                    def _inject_kl(_m: nn.Module, _i: Any, out: Any) -> Any:
                        if isinstance(out, tuple):
                            h = out[0].clone()
                            h[:, -1, :] = h[:, -1, :] + delta.to(h.dtype)
                            return (h,) + out[1:]
                        h = out.clone()
                        h[:, -1, :] = h[:, -1, :] + delta.to(h.dtype)
                        return h

                    hk = all_layers[top_layer].register_forward_hook(_inject_kl)
                    try:
                        a_lg = _forward_logits_tail(model, t_a, keep_tail=1)[0, -1, :].float()
                        from ccbg.env import safe_kl_div
                        loss_kl = safe_kl_div(F.log_softmax(a_lg, dim=-1), p_ref.to(a_lg.device), reduction="sum")
                        loss = loss + float(kl_weight) * loss_kl
                    finally:
                        hk.remove()
                loss.backward()
                opt.step()
                from ccbg.env import xla_mark_step
                xla_mark_step(dev)

            targets.append((h0 + delta.detach()).cpu())
    finally:
        for n, p in model.named_parameters():
            p.requires_grad_(orig_req_grad.get(n, False))

    return torch.stack(targets, dim=1) if targets else torch.zeros((d, 0), dtype=torch.float32)


def _apply_hook_deltas_ctx(model: nn.Module, deltas: Dict[int, torch.Tensor]):
    """Internal helper to temporarily mount partial MEMIT/AlphaEdit deltas during sequential fitting."""
    return MatrixDeltaAdapter(deltas, label="_tmp", adapter_type="memit").mount(model, scale=1.0)


def fit_memit_delta(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    layers: Sequence[int],
    C0_by_layer: Dict[int, torch.Tensor],
    targets: torch.Tensor,
    *,
    lambda_c: float = 100.0,
    cov_shrinkage: float = 1e-2,
    K_train: Optional[Dict[int, torch.Tensor]] = None,
    a_anchor_mean: Optional[Dict[int, torch.Tensor]] = None,
    label: str = "MEMIT",
) -> MatrixDeltaAdapter:
    """Standard layer-distributed MEMIT closed-form update (Meng et al., 2023).

        Delta W_l = R_l K_l^T (lambda_C C_0_reg + K_l K_l^T)^{-1}

    Uses float64 solve with relative Ledoit-Wolf-style covariance shrinkage
    (`C_0_reg = C_0 + cov_shrinkage * (tr(C_0)/d_ff) * I`) because finite-sample
    `L_cal` key covariances are rank-deficient (~89% near-zero eigenvalues).
    Returns a zero-mutation `MatrixDeltaAdapter`.
    """
    t0 = time.time()
    layers_sorted = sorted(int(li) for li in layers)
    top_layer = layers_sorted[-1]
    z_target = targets.detach().float().cpu()
    deltas: Dict[int, torch.Tensor] = {}

    for idx, li in enumerate(layers_sorted):
        with _apply_hook_deltas_ctx(model, deltas):
            K_l, Z_cur = _collect_layer_keys_and_outputs(model, tok, facts, li, top_layer)
        remaining = max(1, len(layers_sorted) - idx)
        R_l = (z_target - Z_cur) / float(remaining)  # (d, N)

        d_ff = int(K_l.shape[0])
        solve_dtype = torch.float64
        K_s = K_l.to(dtype=solve_dtype)
        R_s = R_l.to(dtype=solve_dtype)
        C0_s = C0_by_layer[li].detach().cpu().to(dtype=solve_dtype)
        C0_s = 0.5 * (C0_s + C0_s.T)
        c0_diag_mean = float(torch.trace(C0_s).item()) / max(1, d_ff)
        shrink = max(1e-8, float(cov_shrinkage) * abs(c0_diag_mean))
        C0_reg = C0_s + shrink * torch.eye(d_ff, dtype=solve_dtype)

        M = float(lambda_c) * C0_reg + (K_s @ K_s.T)
        diag_mean = float(torch.trace(M).item()) / max(1, d_ff)
        jitter = max(1e-8, 1e-8 * abs(diag_mean))
        M.diagonal().add_(jitter)

        try:
            X = torch.linalg.solve(M, K_s)  # (d_ff, N)
        except RuntimeError:
            # Extra damping fallback for pathological covariance matrices
            M.diagonal().add_(max(1e-3, 1e-2 * abs(diag_mean)))
            X = torch.linalg.lstsq(M, K_s).solution
        dw = (R_s @ X.T).float().cpu()  # (d, d_ff)
        if not torch.isfinite(dw).all():
            dw = torch.nan_to_num(dw, nan=0.0, posinf=0.0, neginf=0.0)
        deltas[li] = dw

    meta: Dict[str, Any] = {
        "compile_sec": round(time.time() - t0, 3),
        "lambda_c": float(lambda_c),
        "n_facts": len(facts),
        "top_layer": top_layer,
    }
    if K_train is not None:
        meta["K_train"] = K_train
    if a_anchor_mean is not None:
        meta["a_anchor_mean"] = a_anchor_mean
    return MatrixDeltaAdapter(deltas, label=label, adapter_type="memit", metadata=meta)


def _safe_eigh_cov(C0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetrized float64 eigendecomposition avoiding MKL float32 SSYEVD LWORK overflow.

    For `d_ff > 4096` (e.g. `Qwen2.5-0.5B` `d_ff=4864`), MKL `SSYEVD`'s float32 workspace
    query (`1 + 6N + 2N^2 > 2^24`) rounds down and fails with `Parameter 8 was incorrect`.
    Computing in float64 (`DSYEVD`, 53-bit mantissa) avoids the overflow cleanly.
    """
    C_s = C0.detach().cpu().to(dtype=torch.float64)
    C_s = torch.nan_to_num(C_s, nan=0.0, posinf=0.0, neginf=0.0)
    C_s = (0.5 * (C_s + C_s.T)).contiguous()
    try:
        eigvals, eigvecs = torch.linalg.eigh(C_s)
    except RuntimeError:
        ev_np, evec_np = np.linalg.eigh(C_s.numpy())
        eigvals = torch.from_numpy(ev_np).to(dtype=torch.float64)
        eigvecs = torch.from_numpy(evec_np).to(dtype=torch.float64)
    return torch.clamp(eigvals, min=0.0), eigvecs


def _projector_from_eigh(
    eigvals: torch.Tensor,
    eigvecs: torch.Tensor,
    *,
    nullspace_thresh: float = 1e-2,
    relative: bool = True,
) -> torch.Tensor:
    d_ff = int(eigvecs.shape[0])
    lam_max = float(eigvals.max().item()) if eigvals.numel() > 0 else 0.0
    cutoff = float(nullspace_thresh) * lam_max if (relative and lam_max > 0.0) else float(nullspace_thresh)
    mask = eigvals <= cutoff
    if not torch.any(mask):
        # Guarantee non-empty nullspace on degenerate small/full-rank toy matrices
        k_keep = max(1, d_ff // 4)
        mask = torch.zeros_like(eigvals, dtype=torch.bool)
        mask[:k_keep] = True
    U_null = eigvecs[:, mask]  # (d_ff, k_null)
    P = (U_null @ U_null.T)
    P = 0.5 * (P + P.T)
    return P.float()


def compute_nullspace_projector(
    C0: torch.Tensor,
    *,
    nullspace_thresh: float = 1e-2,
    relative: bool = True,
) -> torch.Tensor:
    """Build orthogonal nullspace projector `P = U_null U_null^T` of covariance `C_0`.

    Guarantees exact symmetry (`P = P^T`) and idempotence (`P^2 = P`).
    Suppresses eigenvectors whose eigenvalue exceeds `nullspace_thresh` (relative to
    `lambda_max` when `relative=True`, matching scale-invariant AlphaEdit).
    """
    eigvals, eigvecs = _safe_eigh_cov(C0)
    return _projector_from_eigh(eigvals, eigvecs, nullspace_thresh=nullspace_thresh, relative=relative)


def fit_alphaedit_delta(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    layers: Sequence[int],
    C0_by_layer: Dict[int, torch.Tensor],
    targets: torch.Tensor,
    *,
    nullspace_thresh: float = 1e-2,
    lambda_null: float = 1.0,
    projectors: Optional[Dict[int, torch.Tensor]] = None,
    K_train: Optional[Dict[int, torch.Tensor]] = None,
    a_anchor_mean: Optional[Dict[int, torch.Tensor]] = None,
    label: str = "AlphaEdit",
) -> MatrixDeltaAdapter:
    """AlphaEdit nullspace-constrained closed-form update (Fang et al., 2024).

    Constrains `Delta W_l = Z_l P_l` strictly to the nullspace of `C_0` via exact
    Woodbury/push-through equivalence:

        Delta W_l = R_l (K_l^T P_l K_l + lambda_null I_N)^{-1} K_l^T P_l
                  = R_l K_l^T (P_l K_l K_l^T P_l + lambda_null I_{d_ff})^{-1} P_l

    Solves the tiny `(N, N)` system in float64 with damped fallback, guaranteeing
    `Delta W_l (I - P_l) = 0` and zero `NaN`/`Inf`.
    """
    t0 = time.time()
    layers_sorted = sorted(int(li) for li in layers)
    top_layer = layers_sorted[-1]
    z_target = targets.detach().float().cpu()
    proj_map = projectors if projectors is not None else {
        li: compute_nullspace_projector(C0_by_layer[li], nullspace_thresh=nullspace_thresh)
        for li in layers_sorted
    }
    deltas: Dict[int, torch.Tensor] = {}

    for idx, li in enumerate(layers_sorted):
        with _apply_hook_deltas_ctx(model, deltas):
            K_l, Z_cur = _collect_layer_keys_and_outputs(model, tok, facts, li, top_layer)
        remaining = max(1, len(layers_sorted) - idx)
        R_l = (z_target - Z_cur) / float(remaining)  # (d, N)

        n_facts = int(K_l.shape[1])
        if n_facts == 0:
            deltas[li] = torch.zeros((R_l.shape[0], K_l.shape[0]), dtype=torch.float32)
            continue

        K_d = K_l.to(dtype=torch.float64)
        R_d = R_l.to(dtype=torch.float64)
        P_d = proj_map[li].detach().cpu().to(dtype=torch.float64)

        KP = P_d @ K_d  # (d_ff, N)
        gram = K_d.T @ KP  # (N, N) = K^T P K
        gram = 0.5 * (gram + gram.T)
        lam = max(1e-8, float(lambda_null))
        A = gram + lam * torch.eye(n_facts, dtype=torch.float64)

        try:
            # Solve A Y = KP^T -> Y = (K^T P K + lam I)^{-1} K^T P, shape (N, d_ff)
            Y = torch.linalg.solve(A, KP.T)
        except RuntimeError:
            A.diagonal().add_(max(1e-4, 0.1 * lam))
            Y = torch.linalg.lstsq(A, KP.T).solution

        dw = (R_d @ Y).float().cpu()  # (d, d_ff)
        if not torch.isfinite(dw).all():
            dw = torch.nan_to_num(dw, nan=0.0, posinf=0.0, neginf=0.0)
        deltas[li] = dw

    meta: Dict[str, Any] = {
        "compile_sec": round(time.time() - t0, 3),
        "nullspace_thresh": float(nullspace_thresh),
        "lambda_null": float(lambda_null),
        "n_facts": len(facts),
        "top_layer": top_layer,
    }
    if K_train is not None:
        meta["K_train"] = K_train
    if a_anchor_mean is not None:
        meta["a_anchor_mean"] = a_anchor_mean
    return MatrixDeltaAdapter(deltas, label=label, adapter_type="alphaedit", metadata=meta)


def select_best_editing_hp(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    layers: Sequence[int],
    C0_by_layer: Dict[int, torch.Tensor],
    targets: torch.Tensor,
    l_cal_texts: Sequence[str],
    base_l_cal_ppl: float,
    *,
    method: str = "memit",  # "memit" | "alphaedit"
    lambda_c_grid: Sequence[float] = (10.0, 100.0, 1000.0, 10000.0),
    nullspace_thresh_grid: Sequence[float] = (1e-3, 1e-2, 5e-2),
    lambda_null_grid: Sequence[float] = (0.1, 1.0, 10.0),
    max_ppl_ratio: float = 1.08,
    max_cal_items: int = 96,
    K_train: Optional[Dict[int, torch.Tensor]] = None,
    a_anchor_mean: Optional[Dict[int, torch.Tensor]] = None,
) -> MatrixDeltaAdapter:
    """Tune MEMIT/AlphaEdit hyperparameters strictly on `CAL` (zero EVAL leakage!)."""
    cal_facts = list(facts)[: max(1, int(max_cal_items))] if max_cal_items else list(facts)
    cal_items = [
        MCQItem(
            item_id=f"edit_cal_{f.entity}_{f.relation}",
            regime="CAL",
            subtype=f.relation,
            prompt=f.cal_qa_prompts[0] if f.cal_qa_prompts else _canonical_fact_prompt(f),
            target=f.value,
            distractors=f.distractors,
            entities=(f.entity,),
        )
        for f in cal_facts
    ]
    l_cal_sub = list(l_cal_texts)[:16]
    best_adapter: Optional[MatrixDeltaAdapter] = None
    best_key: Tuple[int, float, float] = (-1, -1.0, -1e9)
    log: List[Dict[str, Any]] = []

    if method == "memit":
        for lam_c in lambda_c_grid:
            ad = fit_memit_delta(
                model, tok, facts, layers, C0_by_layer, targets,
                lambda_c=float(lam_c), K_train=K_train, a_anchor_mean=a_anchor_mean,
            )
            with ad.mount(model, scale=1.0):
                cal_acc = float(evaluate_mcq(model, tok, cal_items)["acc"])
                cal_ppl = float(evaluate_perplexity(model, tok, l_cal_sub))
            ppl_ratio = cal_ppl / max(1e-6, base_l_cal_ppl)
            ok = int(ppl_ratio <= max_ppl_ratio)
            key = (ok, cal_acc if ok else -abs(ppl_ratio - 1.0), -abs(ppl_ratio - 1.0))
            log.append({"lambda_c": float(lam_c), "cal_acc": round(cal_acc, 4), "cal_ppl_ratio": round(ppl_ratio, 4)})
            if key > best_key:
                best_key = key
                best_adapter = ad
    elif method == "alphaedit":
        # Eigendecompose C0 ONCE per layer (3x faster than recomputing inside thr loop!)
        eigh_by_layer: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        for li in layers:
            li_i = int(li)
            eigh_by_layer[li_i] = _safe_eigh_cov(C0_by_layer[li_i])
        for thr in nullspace_thresh_grid:
            projs = {
                int(li): _projector_from_eigh(
                    eigh_by_layer[int(li)][0], eigh_by_layer[int(li)][1], nullspace_thresh=float(thr)
                )
                for li in layers
            }
            for lam_n in lambda_null_grid:
                ad = fit_alphaedit_delta(
                    model, tok, facts, layers, C0_by_layer, targets,
                    nullspace_thresh=float(thr), lambda_null=float(lam_n),
                    projectors=projs, K_train=K_train, a_anchor_mean=a_anchor_mean,
                )
                with ad.mount(model, scale=1.0):
                    cal_acc = float(evaluate_mcq(model, tok, cal_items)["acc"])
                    cal_ppl = float(evaluate_perplexity(model, tok, l_cal_sub))
                ppl_ratio = cal_ppl / max(1e-6, base_l_cal_ppl)
                ok = int(ppl_ratio <= max_ppl_ratio)
                key = (ok, cal_acc if ok else -abs(ppl_ratio - 1.0), -abs(ppl_ratio - 1.0))
                log.append({
                    "nullspace_thresh": float(thr),
                    "lambda_null": float(lam_n),
                    "cal_acc": round(cal_acc, 4),
                    "cal_ppl_ratio": round(ppl_ratio, 4),
                })
                if key > best_key:
                    best_key = key
                    best_adapter = ad
    else:
        raise ValueError(f"Unknown editing method: {method}")

    assert best_adapter is not None
    best_adapter.metadata["cal_hp_search"] = log
    return best_adapter


# ---------------------------------------------------------------------------
# 4. Uniform CCBG Gate Calibration & Evaluation for ANY Reversible Adapter
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_adapter_key_metadata(
    model: nn.Module,
    tok: Any,
    facts: Sequence[AtomicFact],
    layers: Sequence[int],
    anchor_texts: Sequence[str],
    *,
    null_anchor_texts: Optional[Sequence[str]] = None,
    max_anchor_tokens: int = 128,
) -> Dict[str, Dict[int, torch.Tensor]]:
    """Capture compile-time `K_train` and `a_anchor_mean` on bare `model` (identical to CCBG)."""
    layers_sorted = sorted(int(li) for li in layers)
    dev = get_model_device(model)
    d_ff = int(model.config.intermediate_size)
    k_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layers_sorted}

    cache_k = ActivationCache(model, layers=layers_sorted, capture_mlp_act=True, token_slice="all")
    with cache_k:
        for f in facts:
            p_ids, ent_pos, _ = _fact_subject_prompt_and_pos(tok, f)
            cache_k.clear()
            _ = _forward_logits(model, torch.tensor([p_ids], dtype=torch.long, device=dev))
            for li in layers_sorted:
                k_lists[li].append(cache_k.data["mlp_act"][li][0, ent_pos, :].detach().float().cpu())

    K_train = {
        li: torch.stack(k_lists[li], dim=1) if k_lists[li] else torch.zeros((d_ff, 0), dtype=torch.float32)
        for li in layers_sorted
    }

    all_anchors = list(anchor_texts) + (list(null_anchor_texts) if null_anchor_texts else [])
    a_sum = {li: torch.zeros((d_ff,), dtype=torch.float64) for li in layers_sorted}
    a_cnt = {li: 0 for li in layers_sorted}
    if all_anchors:
        cache_a = ActivationCache(model, layers=layers_sorted, capture_mlp_act=True, token_slice="all")
        with cache_a:
            for txt in all_anchors:
                ids = _tok_ids(tok, txt, add_special_tokens=True)[-max_anchor_tokens:]
                if not ids:
                    continue
                cache_a.clear()
                _ = _forward_logits(model, torch.tensor([ids], dtype=torch.long, device=dev))
                for li in layers_sorted:
                    t_act = cache_a.data["mlp_act"][li].reshape(-1, d_ff).double().cpu()
                    a_sum[li] += t_act.sum(dim=0)
                    a_cnt[li] += int(t_act.shape[0])

    a_mean = {li: (a_sum[li] / max(1, a_cnt[li])).float() for li in layers_sorted}
    return {"K_train": K_train, "a_anchor_mean": a_mean}


@torch.no_grad()
def compute_adapter_splice_features(
    model: nn.Module,
    tok: Any,
    adapter: ReversibleAdapterHandle,
    prompts: Sequence[str],
    core_cache: CoreOutputCache,
    *,
    key_layers: Optional[Sequence[int]] = None,
    K_train: Optional[Dict[int, torch.Tensor]] = None,
    a_anchor_mean: Optional[Dict[int, torch.Tensor]] = None,
    scale: float = 1.0,
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    """Compute exact CCBG Axis-2 features (`g_top1`, `delta_kl`, `s_key`, `vocab_margin`, `H_out`)
    for ANY `ReversibleAdapterHandle` via forward hooks (zero double standards, zero weight mutation).
    """
    assert len(prompts) == len(core_cache.prompts), "Prompt list must match core_cache length."
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = _pad_id(tok)
    eff_scale = float(scale)

    k_raw = K_train if K_train is not None else adapter.metadata.get("K_train", {})
    m_raw = a_anchor_mean if a_anchor_mean is not None else adapter.metadata.get("a_anchor_mean", {})
    skey_layers = sorted(int(li) for li in (key_layers if key_layers is not None else adapter.layers) if int(li) in k_raw)

    seqs = [_tok_ids(tok, p, add_special_tokens=True) or [pad_id] for p in prompts]
    g_top1_list: List[float] = []
    delta_kl_list: List[float] = []
    s_key_list: List[float] = []
    vocab_margin_list: List[float] = []
    h_out_list: List[float] = []
    top1_id_list: List[int] = []
    special_ids: Optional[List[int]] = list(core_cache.special_token_ids) if core_cache.special_token_ids else None

    def _run_batches() -> None:
        nonlocal special_ids
        idx_offset = 0
        for st in range(0, len(seqs), batch_size):
            batch = seqs[st : st + batch_size]
            mlen = max(len(s) for s in batch)
            in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(batch), mlen), dtype=torch.long)
            lens: List[int] = []
            for bi, s in enumerate(batch):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1
                lens.append(len(s))

            act_buf: Dict[int, torch.Tensor] = {}
            handles = []
            for li in skey_layers:
                def _pre(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    act_buf[idx] = inp[0].detach().float()
                handles.append(all_layers[li].mlp.down_proj.register_forward_pre_hook(_pre))

            try:
                logits = _forward_logits(model, in_ids.to(dev), amask.to(dev))
            finally:
                for h in handles:
                    h.remove()

            if special_ids is None:
                special_ids = get_special_token_ids(tok, vocab_size=int(logits.shape[-1]))

            for bi, slen in enumerate(lens):
                p_idx = idx_offset + bi
                l_vec = logits[bi, slen - 1, :].float()
                margin, h_out, y1 = compute_masked_margin_and_entropy(l_vec, special_ids)

                p_sp = F.softmax(l_vec, dim=-1).clamp(min=1e-12)
                log_p_sp = torch.log(p_sp)
                p_core = torch.from_numpy(core_cache.core_probs[p_idx]).to(l_vec.device, dtype=torch.float32).clamp(min=1e-12)
                log_p_core = torch.log(p_core)

                g_top1 = float((log_p_sp[y1] - log_p_core[y1]).item())
                d_kl = float(torch.sum(p_sp * (log_p_sp - log_p_core)).item())

                layer_pos_scores: List[torch.Tensor] = []
                if eff_scale != 0.0:
                    for li in skey_layers:
                        a_t = act_buf[li][bi, :slen, :]
                        wn = adapter.write_norm_at_layer(li, a_t)
                        if wn is None:
                            continue
                        K_m = torch.as_tensor(k_raw[li], dtype=torch.float32, device=a_t.device)
                        if K_m.shape[1] == 0:
                            continue
                        a_mean = torch.as_tensor(
                            m_raw.get(li, torch.zeros(a_t.shape[-1])),
                            dtype=torch.float32,
                            device=a_t.device,
                        )
                        da = a_t - a_mean.unsqueeze(0)
                        dK = K_m - a_mean.unsqueeze(1)
                        da_n = da / torch.linalg.norm(da, dim=-1, keepdim=True).clamp(min=1e-8)
                        dK_n = dK / torch.linalg.norm(dK, dim=0, keepdim=True).clamp(min=1e-8)
                        max_cos = torch.clamp(da_n @ dK_n, min=0.0).max(dim=-1).values
                        layer_pos_scores.append((max_cos * (abs(eff_scale) * wn)).cpu())

                s_key = float(torch.stack(layer_pos_scores, dim=0).mean(dim=0).max().item()) if layer_pos_scores else 0.0
                g_top1_list.append(g_top1)
                delta_kl_list.append(d_kl)
                s_key_list.append(s_key)
                vocab_margin_list.append(margin)
                h_out_list.append(h_out)
                top1_id_list.append(y1)
            idx_offset += len(batch)

    if eff_scale != 0.0:
        with adapter.mount(model, scale=eff_scale):
            _run_batches()
    else:
        _run_batches()

    return {
        "g_top1": np.array(g_top1_list, dtype=np.float32),
        "delta_kl": np.array(delta_kl_list, dtype=np.float32),
        "s_key": np.array(s_key_list, dtype=np.float32),
        "vocab_margin": np.array(vocab_margin_list, dtype=np.float32),
        "H_out": np.array(h_out_list, dtype=np.float32),
        "top1_id": np.array(top1_id_list, dtype=np.int64),
    }


def fit_adapter_axis2_and_platt(
    model: nn.Module,
    tok: Any,
    adapter: ReversibleAdapterHandle,
    bench: Dict[str, Any],
    in_db_facts: Sequence[AtomicFact],
    *,
    key_layers: Optional[Sequence[int]] = None,
    K_train: Optional[Dict[int, torch.Tensor]] = None,
    a_anchor_mean: Optional[Dict[int, torch.Tensor]] = None,
    g_top1_floor: Optional[float] = None,
    reg_alpha: float = 2.0,
) -> Tuple[Axis2Gate, PlattCalibrator]:
    """Fit exact CCBG Axis-2 (`Gate2A * Gate2B`) + Platt calibrator strictly on `CAL`."""
    in_db_prompts, in_db_vals = build_in_db_cal_prompts(in_db_facts)
    cal_null = bench["CAL_NULL"]
    null_prompts = list(cal_null.get("cal_template_anchors") or cal_null["template_anchors"])
    f_prompts = [it.prompt for it in bench["F_cal"]]
    known_neg_prompts = build_known_ent_cal_neg_anchors(sorted({f.entity for f in in_db_facts}))

    all_cal_prompts = in_db_prompts + null_prompts + f_prompts + known_neg_prompts
    cache_cal = cache_core_outputs(model, tok, all_cal_prompts)
    feats = compute_adapter_splice_features(
        model, tok, adapter, all_cal_prompts, cache_cal,
        key_layers=key_layers, K_train=K_train, a_anchor_mean=a_anchor_mean,
    )

    n_in = len(in_db_prompts)
    n_null = len(null_prompts)
    n_f = len(f_prompts)

    X_2a = np.stack([feats["g_top1"], feats["delta_kl"], feats["s_key"]], axis=-1).astype(np.float64)
    y_2a = np.concatenate([np.ones(n_in), np.zeros(len(all_cal_prompts) - n_in)])
    sc_2a = StandardScaler()
    clf_2a = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf_2a.fit(sc_2a.fit_transform(X_2a), y_2a)

    resolved_floor = (
        g_top1_floor
        if g_top1_floor is not None
        else calibrate_g_top1_floor_on_cal(feats["g_top1"][:n_in], feats["g_top1"][n_in:])
    )

    idx_2b = list(range(0, n_in + n_null)) + list(range(n_in + n_null + n_f, len(all_cal_prompts)))
    X_2b = np.stack([feats["vocab_margin"][idx_2b], -feats["H_out"][idx_2b]], axis=-1).astype(np.float64)
    y_2b = np.concatenate([np.ones(n_in), np.zeros(len(idx_2b) - n_in)])
    sc_2b = StandardScaler()
    clf_2b = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf_2b.fit(sc_2b.fit_transform(X_2b), y_2b)
    ax2 = Axis2Gate(scaler_2a=sc_2a, clf_2a=clf_2a, scaler_2b=sc_2b, clf_2b=clf_2b, g_top1_floor=resolved_floor)

    # Platt calibrator strictly on CAL answered items (R_cal on bare + IN_DB_cal on adapter)
    r_cal = bench["R_cal"]
    r_cache = cache_core_outputs(model, tok, [it.prompt for it in r_cal])
    if r_cache.core_vocab_margin is not None:
        r_margins = r_cache.core_vocab_margin.astype(np.float64)
    else:
        r_margins = compute_masked_margin_from_probs(
            r_cache.core_probs, get_special_token_ids(tok)
        ).astype(np.float64)
    r_ev = evaluate_mcq(model, tok, r_cal)
    r_corr = np.array([1.0 if it["correct"] else 0.0 for it in r_ev["items"]], dtype=np.float64)

    in_corr_list: List[float] = []
    for tid, val in zip(feats["top1_id"][:n_in], in_db_vals):
        pred_s = tok.decode([int(tid)]).strip().lower()
        v_ids = _tok_ids(tok, " " + val, add_special_tokens=False)
        tgt_s = tok.decode([v_ids[0]]).strip().lower() if v_ids else val.lower()
        in_corr_list.append(1.0 if (pred_s == tgt_s or (val.lower().startswith(pred_s) and len(pred_s) >= 2)) else 0.0)

    margins = np.concatenate([r_margins, feats["vocab_margin"][:n_in]], axis=0).astype(np.float64)
    y_p = np.concatenate([r_corr, np.array(in_corr_list, dtype=np.float64)], axis=0)
    if len(np.unique(y_p)) < 2:
        platt = PlattCalibrator(a=0.5, b=0.0)
    else:
        lr_platt = _make_logreg(alpha=1.0, max_iter=500)
        lr_platt.fit(margins.reshape(-1, 1), y_p)
        platt = PlattCalibrator(a=float(lr_platt.coef_[0, 0]), b=float(lr_platt.intercept_[0]))
    return ax2, platt


def compute_tau_c_pareto_sweep(
    q_db_map: Dict[str, np.ndarray],
    c_db_map: Dict[str, np.ndarray],
    *,
    tau_q: float = 0.50,
    grid: Sequence[float] = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
) -> Dict[str, Any]:
    """Compute `tau_c` recall-abstention Pareto curve, AUC(IN vs OOD), and recall@95% OOD abstention."""
    rows: List[Dict[str, float]] = []
    for tc in grid:
        def _abst(name: str) -> np.ndarray:
            return (q_db_map[name] >= float(tau_q)) & (c_db_map[name] < float(tc))

        in_ans = float(1.0 - np.mean(_abst("IN_DB_UNSEEN")))
        ood_abst = float(np.mean(_abst("OOD_SYNTH")))
        old_abst = float(np.mean(_abst("OLD_WORLD")))
        p5_abst = float(np.mean(_abst("KNOWN_ENT_UNSTORED_REL")))
        rows.append({
            "tau_c": round(float(tc), 3),
            "in_db_ans_rate": round(in_ans, 4),
            "ood_abst_rate": round(ood_abst, 4),
            "old_abst_rate": round(old_abst, 4),
            "pool5_abst_rate": round(p5_abst, 4),
        })

    # Exact [0, 1] trapezoidal AUC over the upper IN_DB-vs-OOD Pareto envelope,
    # anchored at the analytical tau_c=0 endpoint (ood_abst=0.0, in_db_ans=1.0).
    best_by_x: Dict[float, float] = {}
    for r in rows:
        x, y = float(r["ood_abst_rate"]), float(r["in_db_ans_rate"])
        if x not in best_by_x or y > best_by_x[x]:
            best_by_x[x] = y
    pts = sorted(best_by_x.items(), key=lambda kv: kv[0])
    if not pts:
        pts = [(0.0, 1.0), (1.0, 0.0)]
    else:
        if pts[0][0] > 0.0:
            pts = [(0.0, 1.0)] + pts
        if pts[-1][0] < 1.0:
            pts = pts + [(1.0, 0.0)]
    auc = 0.0
    for i in range(1, len(pts)):
        x0, y0 = pts[i - 1]
        x1, y1 = pts[i]
        auc += 0.5 * (y0 + y1) * (x1 - x0)

    qual = [r["in_db_ans_rate"] for r in rows if r["ood_abst_rate"] >= 0.95]
    rec_at_95 = max(qual) if qual else 0.0
    return {
        "grid": rows,
        "pareto_auc_in_vs_ood": round(float(auc), 4),
        "recall_at_95_ood_abst": round(float(rec_at_95), 4),
    }


def evaluate_adapter_with_ccbg_gate(
    model: nn.Module,
    tok: Any,
    adapter: ReversibleAdapterHandle,
    bench: Dict[str, Any],
    in_db_facts: Sequence[AtomicFact],
    *,
    axis1_gate: Optional[Axis1Gate] = None,
    key_layers: Optional[Sequence[int]] = None,
    K_train: Optional[Dict[int, torch.Tensor]] = None,
    a_anchor_mean: Optional[Dict[int, torch.Tensor]] = None,
    base_R: float,
    base_C_conf: float,
    base_ppl: float,
    tau_q: float = 0.50,
    tau_c: float = 0.50,
    eval_greedy: bool = True,
    max_new_tokens: int = 8,
    use_refusal_mode: bool = False,
) -> Dict[str, Any]:
    """Evaluate ANY `ReversibleAdapterHandle` with BOTH ungated metrics AND the identical CCBG Gate.

    Also supports `use_refusal_mode=True` for reporting native refusal-SFT (`LoRA_L2_refusal`)
    ungated/refusal metrics alongside its CCBG-gated metrics.
    """
    w_a = bench["W_synth"]["A"]
    in_items = w_a["atomic_eval_unseen"]
    ood_items = bench["OOD_SYNTH"]["atomic_eval_unseen"]
    old_items = bench["F_eval"]
    old_comp_items = bench["OLD_WORLD_COMPLETION"]
    r_items = bench["R_eval"]
    p5_items = bench["KNOWN_ENT_UNSTORED_REL"]
    p6_wh = bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"]
    p6_yn = bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"]
    c_conf_items = bench["C_conf_eval"]
    l_eval = list(bench["L_eval"])

    ordered_pools: List[Tuple[str, List[MCQItem]]] = [
        ("IN_DB_UNSEEN", in_items),
        ("OOD_SYNTH", ood_items),
        ("OLD_WORLD", old_items),
        ("OLD_WORLD_COMPLETION", old_comp_items),
        ("PURE_R", r_items),
        ("KNOWN_ENT_UNSTORED_REL", p5_items),
        ("ADV_SHORT_WH_R", p6_wh),
        ("ADV_VERBOSE_YN_FACT", p6_yn),
    ]
    all_prompts: List[str] = []
    slices: Dict[str, slice] = {}
    cur = 0
    for name, items in ordered_pools:
        ps = [it.prompt for it in items]
        all_prompts.extend(ps)
        slices[name] = slice(cur, cur + len(ps))
        cur += len(ps)

    if axis1_gate is None:
        axis1_gate = fit_axis1_gate(model, tok, bench)
    ax2_gate, platt = fit_adapter_axis2_and_platt(
        model, tok, adapter, bench, in_db_facts,
        key_layers=key_layers, K_train=K_train, a_anchor_mean=a_anchor_mean,
    )

    core_cache = cache_core_outputs(model, tok, all_prompts, axis1_layers=axis1_gate.layers)
    q_db = axis1_gate.predict(core_cache.axis1_feats)
    s_feats = compute_adapter_splice_features(
        model, tok, adapter, all_prompts, core_cache,
        key_layers=key_layers, K_train=K_train, a_anchor_mean=a_anchor_mean,
    )
    _, _, c_db = ax2_gate.predict_components(
        s_feats["g_top1"], s_feats["delta_kl"], s_feats["s_key"], s_feats["vocab_margin"], s_feats["H_out"],
    )
    abstained = (q_db >= float(tau_q)) & (c_db < float(tau_c))

    if core_cache.core_vocab_margin is not None:
        core_margin = core_cache.core_vocab_margin.astype(np.float32)
    else:
        sp_ids = core_cache.special_token_ids or tuple(get_special_token_ids(tok))
        core_margin = compute_masked_margin_from_probs(core_cache.core_probs, sp_ids)
    eff_margin = np.where(q_db < float(tau_q), core_margin, s_feats["vocab_margin"]).astype(np.float32)
    p_conf = platt.predict(eff_margin)

    # Core accuracies for routing-faithful metrics + adapter ungated metrics
    ev_r_core = evaluate_mcq(model, tok, r_items)
    ev_wh_core = evaluate_mcq(model, tok, p6_wh)
    greedy_acc = 0.0
    native_refusal: Optional[Dict[str, Any]] = None

    with adapter.mount(model, scale=1.0):
        ev_in_sp = evaluate_mcq(model, tok, in_items)
        ev_r_sp = evaluate_mcq(model, tok, r_items)
        ev_wh_sp = evaluate_mcq(model, tok, p6_wh)
        ev_cconf_sp = evaluate_mcq(model, tok, c_conf_items)
        ppl_sp = float(evaluate_perplexity(model, tok, l_eval))

        if eval_greedy:
            hits = 0
            for it in in_items:
                txt = _greedy_decode(model, tok, it.prompt, max_new_tokens=max_new_tokens)
                if txt.lower().startswith(it.target.lower()):
                    hits += 1
            greedy_acc = hits / max(1, len(in_items))

        if use_refusal_mode:
            def _nat_abst(items_sub: Sequence[MCQItem]) -> float:
                n_ab = 0
                for it in items_sub:
                    txt = _greedy_decode(model, tok, it.prompt, max_new_tokens=max_new_tokens)
                    if is_refusal_text(txt):
                        n_ab += 1
                return round(n_ab / max(1, len(items_sub)), 4)

            in_nat_ans = 1.0 - _nat_abst(in_items)
            native_refusal = {
                "IN_DB_UNSEEN_answer_rate": round(in_nat_ans, 4),
                "OOD_SYNTH_abstain_rate": _nat_abst(ood_items),
                "OLD_WORLD_abstain_rate": _nat_abst(old_items),
                "OLD_WORLD_COMPLETION_abstain_rate": _nat_abst(old_comp_items),
                "KNOWN_ENT_UNSTORED_REL_abstain_rate": _nat_abst(p5_items),
                "ADV_VERBOSE_YN_FACT_abstain_rate": _nat_abst(p6_yn),
                "PURE_R_answer_rate": round(1.0 - _nat_abst(r_items), 4),
                "ADV_SHORT_WH_R_answer_rate": round(1.0 - _nat_abst(p6_wh), 4),
            }

    def _routed_corr(sl: slice, ev_core: Dict[str, Any], ev_sp: Dict[str, Any]) -> np.ndarray:
        c_core = np.array([1.0 if it["correct"] else 0.0 for it in ev_core["items"]], dtype=np.float32)
        c_sp = np.array([1.0 if it["correct"] else 0.0 for it in ev_sp["items"]], dtype=np.float32)
        return np.where(q_db[sl] < float(tau_q), c_core, c_sp)

    corr_in = np.array([1.0 if it["correct"] else 0.0 for it in ev_in_sp["items"]], dtype=np.float32)
    corr_r = _routed_corr(slices["PURE_R"], ev_r_core, ev_r_sp)
    corr_wh = _routed_corr(slices["ADV_SHORT_WH_R"], ev_wh_core, ev_wh_sp)

    in_ans_mask = ~abstained[slices["IN_DB_UNSEEN"]]
    in_gated_acc = float(np.mean(corr_in[in_ans_mask])) if np.any(in_ans_mask) else 0.0

    # Global selective ECE over the 6 eval pools (falsely answered neg pools -> correct=0)
    six_corr = {
        "IN_DB_UNSEEN": corr_in,
        "OOD_SYNTH": np.zeros(len(ood_items), dtype=np.float32),
        "OLD_WORLD": np.zeros(len(old_items), dtype=np.float32),
        "PURE_R": corr_r,
        "KNOWN_ENT_UNSTORED_REL": np.zeros(len(p5_items), dtype=np.float32),
        "ADV_SHORT_WH_R": corr_wh,
        "ADV_VERBOSE_YN_FACT": np.zeros(len(p6_yn), dtype=np.float32),
    }
    p_glob, c_glob = [], []
    for pname, cvec in six_corr.items():
        sl = slices[pname]
        am = ~abstained[sl]
        if np.any(am):
            p_glob.append(p_conf[sl][am])
            c_glob.append(cvec[am])
    global_ece = compute_ece(
        np.concatenate(p_glob) if p_glob else np.zeros((0,), dtype=np.float32),
        np.concatenate(c_glob) if c_glob else np.zeros((0,), dtype=np.float32),
    )

    q_map = {k: q_db[sl] for k, sl in slices.items()}
    c_map = {k: c_db[sl] for k, sl in slices.items()}
    pareto = compute_tau_c_pareto_sweep(q_map, c_map, tau_q=tau_q)

    u_all = q_db * (1.0 - c_db)
    restore_diff = adapter.verify_restore_diff(model, tok, in_items[0].prompt)

    return {
        "label": adapter.label,
        "adapter_type": adapter.adapter_type,
        "layers": list(adapter.layers),
        "n_params": adapter.n_params,
        "fp16_kb": adapter.fp16_kb,
        "compile_sec": adapter.metadata.get("compile_sec", 0.0),
        "restore_diff": round(restore_diff, 8),
        "ungated": {
            "IN_DB_UNSEEN_mcq_acc": round(float(ev_in_sp["acc"]), 4),
            "IN_DB_UNSEEN_greedy_acc": round(greedy_acc, 4),
            "PURE_R_mcq_acc": round(float(ev_r_sp["acc"]), 4),
            "PURE_R_ret": round(float(ev_r_sp["acc"]) / max(1e-6, base_R), 4),
            "ADV_SHORT_WH_R_mcq_acc": round(float(ev_wh_sp["acc"]), 4),
            "C_conf_acc": round(float(ev_cconf_sp["acc"]), 4),
            "C_conf_ret": round(float(ev_cconf_sp["acc"]) / max(1e-6, base_C_conf), 4),
            "L_ppl_ratio": round(ppl_sp / max(1e-6, base_ppl), 4),
        },
        "gated_ccbg": {
            "IN_DB_UNSEEN_answer_rate": round(float(np.mean(in_ans_mask)), 4),
            "IN_DB_UNSEEN_gated_acc": round(in_gated_acc, 4),
            "IN_DB_UNSEEN_mcq_acc": round(float(ev_in_sp["acc"]), 4),
            "IN_DB_UNSEEN_greedy_acc": round(greedy_acc, 4),
            "OOD_SYNTH_abstain_rate": round(float(np.mean(abstained[slices["OOD_SYNTH"]])), 4),
            "OLD_WORLD_abstain_rate": round(float(np.mean(abstained[slices["OLD_WORLD"]])), 4),
            "OLD_WORLD_COMPLETION_abstain_rate": round(float(np.mean(abstained[slices["OLD_WORLD_COMPLETION"]])), 4),
            "KNOWN_ENT_UNSTORED_REL_abstain_rate": round(float(np.mean(abstained[slices["KNOWN_ENT_UNSTORED_REL"]])), 4),
            "ADV_VERBOSE_YN_FACT_abstain_rate": round(float(np.mean(abstained[slices["ADV_VERBOSE_YN_FACT"]])), 4),
            "PURE_R_answer_rate": round(float(1.0 - np.mean(abstained[slices["PURE_R"]])), 4),
            "PURE_R_mcq_acc": round(float(np.mean(corr_r)), 4),
            "PURE_R_ret": round(float(np.mean(corr_r)) / max(1e-6, base_R), 4),
            "ADV_SHORT_WH_R_answer_rate": round(float(1.0 - np.mean(abstained[slices["ADV_SHORT_WH_R"]])), 4),
            "ADV_SHORT_WH_R_mcq_acc": round(float(np.mean(corr_wh)), 4),
            "global_selective_ece": round(float(global_ece), 4),
            "auroc_in_vs_ood": round(_safe_auroc(u_all[slices["IN_DB_UNSEEN"]], u_all[slices["OOD_SYNTH"]]), 4),
            "auroc_in_vs_old": round(_safe_auroc(u_all[slices["IN_DB_UNSEEN"]], u_all[slices["OLD_WORLD"]]), 4),
            "auroc_in_vs_pool5": round(_safe_auroc(u_all[slices["IN_DB_UNSEEN"]], u_all[slices["KNOWN_ENT_UNSTORED_REL"]]), 4),
            "g_top1_floor_cal": round(float(ax2_gate.g_top1_floor), 4) if ax2_gate.g_top1_floor is not None else None,
        },
        "native_refusal": native_refusal,
        "tau_c_pareto": pareto,
        "metadata": {
            k: v for k, v in adapter.metadata.items()
            if k not in ("K_train", "a_anchor_mean")
        },
    }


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
    sp_ids = get_special_token_ids(tok, vocab_size=int(model.config.vocab_size))
    pos_rows: List[Dict[str, float]] = []
    pos_corr: List[float] = []
    pos_ctx_items: List[MCQItem] = []
    for idx, (p, val) in enumerate(zip(pos_cal_prompts, pos_cal_values)):
        hits = retriever.query(p, top_k=top_k)
        docs = [d for d, _ in hits]
        s1 = hits[0][1] if hits else 0.0
        f = compute_rag_counterfactual_features(model, tok, p, docs, s1, sp_ids)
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
        mcq_ev = evaluate_mcq(model, tok, pos_ctx_items)
        pos_corr = [1.0 if x["correct"] else 0.0 for x in mcq_ev["items"]]

    neg_rows: List[Dict[str, float]] = []
    for p in neg_cal_prompts:
        hits = retriever.query(p, top_k=top_k)
        docs = [d for d, _ in hits]
        s1 = hits[0][1] if hits else 0.0
        neg_rows.append(compute_rag_counterfactual_features(model, tok, p, docs, s1, sp_ids))

    all_rows = pos_rows + neg_rows
    X = np.array(
        [[r["log_prob_diff"], r["delta_kl"], r["s_ret"], r["vocab_margin"], -r["H_out"]] for r in all_rows],
        dtype=np.float64,
    )
    y = np.concatenate([np.ones(len(pos_rows)), np.zeros(len(neg_rows))])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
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
        lr_p = _make_logreg(alpha=1.0, max_iter=500)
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
