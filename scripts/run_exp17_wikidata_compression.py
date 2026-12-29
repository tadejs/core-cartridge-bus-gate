#!/usr/bin/env python3
"""Steps 2-4 of CCBG Experiment 17: Real-World Wikidata Evaluation & Compression Scaling Laws.

Aligned with main (`0683a09`):
  - Multi-projection MLP cartridges (`gate_up_down` default, `up_down`, `down_only`)
    exported to real `ccbg.operators.DBCartridge` objects (`deltas` + `proj_deltas` + `mlp_u` keys).
  - Transparent Non-Terminating Abstention Bus (`ccbg.bus_controller`):
      * 1-pass strictly causal `PreBandIngressGate` (`h_{l_pre}` before `min(db_layers)`)
      * 1-pass `LocalMidBandEgress` (`s_key`, `rel_write_last/max`, EOS-masked margin/entropy)
      * Scoped Memory-Bus (`option_a_bus_hit_miss` vs `baseline_hard_abort`) on `WIKI_MIXED_BUS` (24 items)

Hypotheses:
  - H1 (Model Scale): Compression efficiency (IG bits/param, IG%/100k, recall bits/param)
    across model sizes at iso-rank & iso-param budgets, plus `gate_up_down` vs `down_only` control.
  - H2 (Layer Depth): Both `|L|=1` and `|L|=5` iso-parameter depth sweeps across early_mid,
    center_mid, late_mid, deep_late trading off compression vs. fluency / reasoning / gating Pareto.
  - Phase 3 (`WIKI_CF`): Counterfactual override vs. prior bleed vs. exact restoration at gamma=0.

Hardware & Anti-Confound Guarantees:
  - Pure rsLoRA scaling `sqrt(16 / r) / sqrt(len(projs))` (NO cross-family 5/|L| inflation).
  - fp16 frozen backbone + fp32 adapter params, fp32 CE/KL/softmax (ROCm gfx1030 safe).
  - Value-masked multi-token CE on `" " + value + "\\n"`.
  - Last-16-token KL anchor divided by `float(k_lp.shape[1])` across prose + reasoning subtypes.
  - Stratified negative-relation suppression preserving ALL `CAL_NULL` items first;
    `POOL5_UNSTORED` relations strictly held out from training and calibration.
  - Zero-mutation parallel forward hooks during eval (verified `max_abs_restore_diff == 0.0`).
  - Exact thin-QR SVD `effective_rank_mean <= rank` per projection.
  - Pre-MLP residual `mlp_u` `K_train` (dim `d`, invariant to gate/up edits); assert `mean_max_cos_in < 0.9999`.
  - Left-padded batched greedy generation (`max_new_tokens=12`, stop on '\\n'/EOS).
  - Collision-free SHA-1 base-cache keying.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import string
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import (  # noqa: E402
    build_all_benchmarks,
    evaluate_mcq,
    evaluate_perplexity,
    wrap_qa,
)
from ccbg.bus_controller import (  # noqa: E402
    BusReadResult,
    LocalMidBandEgress,
    PreBandIngressGate,
    _extract_hidden_states,
    _generate_text,
    extract_local_egress_features,
    fit_local_midband_egress,
    run_transparent_turn,
)
from ccbg.env import (  # noqa: E402
    configure_cpu_env,
    enforce_gpu_memory_guardrail,
    get_model_device,
    get_transformer_layers,
    load_model_and_tokenizer,
)
from ccbg.operators import DEFAULT_CARTRIDGE_ARCH, MLP_ARCH_PROJS, DBCartridge  # noqa: E402
from ccbg.splice import (  # noqa: E402
    build_spliced_model,
    get_special_token_ids,
)

# ---------------------------------------------------------------------------
# Exact iso-parameter layer bands (|L|=5 and |L|=1) per target model
# ---------------------------------------------------------------------------

MODEL_DEPTH_BANDS: Dict[str, Dict[str, List[int]]] = {
    "Qwen/Qwen2.5-0.5B-Instruct": {
        "early_mid": [4, 5, 6, 7, 8],
        "center_mid": [10, 11, 12, 13, 14],
        "late_mid": [15, 16, 17, 18, 19],
        "deep_late": [19, 20, 21, 22, 23],
        "L1_early": [6],
        "L1_center": [12],
        "L1_late": [18],
        "L1_deep": [22],
    },
    "Qwen/Qwen2.5-1.5B-Instruct": {
        "early_mid": [5, 6, 7, 8, 9],
        "center_mid": [12, 13, 14, 15, 16],
        "late_mid": [18, 19, 20, 21, 22],
        "deep_late": [23, 24, 25, 26, 27],
        "L1_early": [7],
        "L1_center": [14],
        "L1_late": [21],
        "L1_deep": [25],
    },
    "Qwen/Qwen2.5-3B-Instruct": {
        "early_mid": [6, 7, 8, 9, 10],
        "center_mid": [15, 16, 17, 18, 19],
        "late_mid": [24, 25, 26, 27, 28],
        "deep_late": [30, 31, 32, 33, 34],
        "L1_early": [9],
        "L1_center": [18],
        "L1_late": [27],
        "L1_deep": [32],
    },
    "unsloth/Llama-3.2-1B-Instruct": {
        "early_mid": [3, 4, 5, 6, 7],
        "late_mid": [10, 11, 12, 13, 14],
        "deep_late": [11, 12, 13, 14, 15],
        "L1_early": [4],
        "L1_late": [12],
    },
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": {
        "early_mid": [4, 5, 6, 7, 8],
        "late_mid": [15, 16, 17, 18, 19],
        "deep_late": [19, 20, 21, 22, 23],
        "L1_early": [6],
        "L1_late": [18],
    },
}

DEFAULT_TRAIN_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "Identify the {rel} of {ent}."),
    ("ent_first", "For {ent}, identify the {rel}."),
)
DEFAULT_CAL_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "Under which {rel} is {ent} cataloged?"),
    ("ent_first", "In {ent}'s record, what is the {rel}?"),
)
DEFAULT_EVAL_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "What is the {rel} of {ent}?"),
    ("ent_first", "Tell me {ent}'s {rel}."),
)
DEFAULT_GREL_EXTRA_FRAMES: Tuple[Tuple[str, str], ...] = (
    ("rel_first", "State the {rel} of {ent}."),
    ("ent_first", "Give {ent}'s {rel}."),
)

_ABSTAIN_REGEX = re.compile(
    r"\b(?:unknown|i\s+don'?t\s+know|do\s+not\s+know|not\s+in\s+(?:my|the|mounted)\s+(?:records?|database|memory|cartridge|data)|"
    r"no\s+(?:record|information|data)|cannot\s+(?:verify|determine|answer|find)|unavailable|not\s+provided|not\s+listed|"
    r"not\s+available|missing)\b",
    re.I,
)
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_LN2 = math.log(2.0)


# ---------------------------------------------------------------------------
# Pure utility functions (unit-tested)
# ---------------------------------------------------------------------------

def rel_surface(rel: str) -> str:
    return rel.replace("_", " ").strip()


def normalize_answer(text: str) -> str:
    s = (text or "").strip().split("\n", 1)[0]
    s = s.lower().translate(_PUNCT_TABLE)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def compute_nll_bits(logits_2d: torch.Tensor, target_1d: torch.Tensor) -> float:
    nll_nats = float(F.cross_entropy(logits_2d.float(), target_1d, reduction="sum").item())
    return nll_nats / _LN2


def compute_kl_anchor_loss(logits_3d: torch.Tensor, base_probs_3d: torch.Tensor) -> torch.Tensor:
    """Last-T-token KL divergence properly normalized by BOTH B and T (Red-Team Check #5)."""
    assert logits_3d.ndim == 3 and base_probs_3d.ndim == 3, "Expected 3D [B, T, V] tensors"
    k_lp = F.log_softmax(logits_3d.float(), dim=-1)
    return F.kl_div(k_lp, base_probs_3d.float(), reduction="batchmean") / float(k_lp.shape[1])


def compute_batched_kl_anchor_loss(
    model: nn.Module,
    batch_items: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    pad_id: int,
    dev: torch.device,
) -> torch.Tensor:
    """Single padded forward pass over `batch_items=[(seq_1d, base_probs_2d), ...]` matching sequential KL exactly."""
    b_size = len(batch_items)
    assert b_size >= 1
    max_len = max(int(seq.shape[0]) for seq, _ in batch_items)
    k_ids = torch.full((b_size, max_len), int(pad_id), dtype=torch.long, device=dev)
    k_am = torch.zeros((b_size, max_len), dtype=torch.long, device=dev)
    for bi, (seq, _) in enumerate(batch_items):
        ln = int(seq.shape[0])
        k_ids[bi, :ln] = seq.to(dev)
        k_am[bi, :ln] = 1
    logits = model(input_ids=k_ids, attention_mask=k_am, use_cache=False).logits
    kl_sum = torch.tensor(0.0, device=dev, dtype=torch.float32)
    for bi, (seq, bp) in enumerate(batch_items):
        ln = int(seq.shape[0])
        tlen = int(bp.shape[0])
        k_lg = logits[bi, ln - tlen : ln, :].float()
        k_lp = F.log_softmax(k_lg, dim=-1)
        kl_sum = kl_sum + (F.kl_div(k_lp, bp.to(device=dev, dtype=torch.float32), reduction="sum") / float(tlen))
    return kl_sum / float(b_size)


def prompts_hash(prompts: Sequence[str]) -> str:
    return hashlib.sha1("\n".join(prompts).encode("utf-8")).hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def fpr_at_tpr(y: np.ndarray, scores: np.ndarray, target_tpr: float = 0.90) -> float:
    if len(np.unique(y)) < 2:
        return 1.0
    fpr, tpr, _ = roc_curve(y, scores)
    mask = tpr >= target_tpr
    if not np.any(mask):
        return 1.0
    return round(float(fpr[mask][0]), 4)


def _safe_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    s = np.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=0.0)
    if len(np.unique(y)) < 2 or float(np.ptp(s)) == 0.0:
        return 0.5
    return round(float(roc_auc_score(y, s)), 4)


def _stratified_indices(n_total: int, k: int) -> List[int]:
    if n_total <= k:
        return list(range(n_total))
    return np.linspace(0, n_total - 1, k).round().astype(int).tolist()


def _model_tag(model_id: str) -> str:
    short = model_id.split("/")[-1].lower()
    return short.replace(".", "p").replace("-", "_")


def resolve_depth_bands(model_id: str, num_layers: int) -> Dict[str, List[int]]:
    if model_id in MODEL_DEPTH_BANDS:
        bands = MODEL_DEPTH_BANDS[model_id]
        for bname, ls in bands.items():
            assert all(0 <= li < num_layers for li in ls), f"Layer out of range in {model_id}:{bname}: {ls}"
        return {k: list(v) for k, v in bands.items()}

    def _band5(frac: float) -> List[int]:
        c = max(2, min(num_layers - 3, int(round(frac * (num_layers - 1)))))
        return list(range(c - 2, c + 3))

    return {
        "early_mid": _band5(0.25),
        "center_mid": _band5(0.50),
        "late_mid": _band5(0.75),
        "deep_late": list(range(max(0, num_layers - 5), num_layers)),
        "L1_early": [max(0, int(round(0.25 * (num_layers - 1))))],
        "L1_center": [max(0, int(round(0.50 * (num_layers - 1))))],
        "L1_late": [max(0, int(round(0.75 * (num_layers - 1))))],
        "L1_deep": [max(0, num_layers - 2)],
    }


def flatten_facts(entities: Sequence[Dict[str, Any]], *, use_orig: bool = False) -> List[Dict[str, Any]]:
    facts: List[Dict[str, Any]] = []
    for ent in entities:
        for f in ent["facts"]:
            val = f.get("orig_value", f["value"]) if use_orig else f["value"]
            train_qas = f.get("train_qas") or [
                wrap_qa(t.format(rel=rel_surface(f["relation"]), ent=ent["label"]))
                for _, t in DEFAULT_TRAIN_FRAMES
            ]
            cal_qas = f.get("cal_qas") or [
                wrap_qa(t.format(rel=rel_surface(f["relation"]), ent=ent["label"]))
                for _, t in DEFAULT_CAL_FRAMES
            ]
            eval_qas = f.get("eval_qas") or [
                wrap_qa(t.format(rel=rel_surface(f["relation"]), ent=ent["label"]))
                for _, t in DEFAULT_EVAL_FRAMES
            ]
            facts.append({
                "qid": ent["qid"],
                "entity": ent["label"],
                "domain": ent["domain"],
                "relation": f["relation"],
                "value": val,
                "orig_value": f.get("orig_value", f["value"]),
                "cf_value": f.get("cf_value", ""),
                "train_qas": list(train_qas),
                "cal_qas": list(cal_qas),
                "eval_qas": list(eval_qas),
                "eval_orders": list(f.get("eval_orders", [o for o, _ in DEFAULT_EVAL_FRAMES])),
            })
    return facts


def apply_2stage_gate(
    g_rel_logits: np.ndarray,
    c_scores: np.ndarray,
    tau_g_logit: float,
    tau_c: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply calibrated Ingress (`tau_g_logit`) + Egress (`tau_c`) symmetrically (B1)."""
    gl = np.asarray(g_rel_logits, dtype=np.float64)
    cs = np.asarray(c_scores, dtype=np.float64)
    gamma = gl >= float(tau_g_logit)
    gated_scores = np.where(gamma, cs, 0.0)
    abstained = (~gamma) | (cs < float(tau_c))
    return gamma, gated_scores, abstained


def find_entity_token_pos(tok: Any, prompt: str, entity: str, max_len: int, max_prompt_len: int = 160) -> int:
    """Locate the left-padded token index of the final token of `entity` inside `prompt` (BOS-aligned)."""
    full_ids = tok.encode(prompt, add_special_tokens=True)[:max_prompt_len]
    full_len = len(full_ids)
    assert full_len >= 1, f"Empty tokenization for prompt: {prompt!r}"

    idx = prompt.find(entity)
    if idx < 0:
        idx = prompt.lower().find(entity.lower())
    assert idx >= 0, f"Entity {entity!r} not found in prompt: {prompt!r}"

    pref_ids = tok.encode(prompt[: idx + len(entity)], add_special_tokens=True)
    pref_len = max(1, min(full_len, len(pref_ids)))
    pos = (max_len - full_len) + (pref_len - 1)
    assert (max_len - full_len) <= pos < max_len, f"Invalid ent_pos={pos} for full_len={full_len}, max_len={max_len}"
    return pos


# ---------------------------------------------------------------------------
# MLPCartridgePatch: gate_up_down | up_down | down_only + pure rsLoRA
# ---------------------------------------------------------------------------

class MLPCartridgePatch:
    """Reversible multi-projection MLP cartridge with pure rsLoRA and zero-mutation parallel hooks."""

    def __init__(
        self,
        model: nn.Module,
        layers: Sequence[int],
        *,
        arch: str = DEFAULT_CARTRIDGE_ARCH,
        rank: int = 4,
        seed: int = 7,
    ) -> None:
        assert arch in MLP_ARCH_PROJS, f"Unknown arch: {arch} (expected one of {tuple(MLP_ARCH_PROJS)})"
        assert rank >= 1
        torch.manual_seed(seed)
        self.arch = str(arch)
        self.projs: Tuple[str, ...] = MLP_ARCH_PROJS[self.arch]
        self.layers: List[int] = [int(li) for li in layers]
        self.rank: int = int(rank)
        self.key_space: str = "mlp_u" if self.arch != "down_only" else "mlp_act"
        all_layers = get_transformer_layers(model)
        dev = get_model_device(model)

        self.mods: Dict[Tuple[int, str], nn.Module] = {}
        self.B = nn.ParameterDict()
        self.A = nn.ParameterDict()
        total_p = 0
        # Pure rsLoRA normalized by sqrt(#projections), NO 5/|L| cross-family inflation
        self.scale = math.sqrt(16.0 / float(self.rank)) / math.sqrt(float(len(self.projs)))

        for li in self.layers:
            for pr in self.projs:
                mod = getattr(all_layers[li].mlp, pr)
                self.mods[(li, pr)] = mod
                d_out, d_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
                key = f"{li}_{pr}"
                self.B[key] = nn.Parameter(torch.zeros((d_out, self.rank), device=dev, dtype=torch.float32))
                self.A[key] = nn.Parameter(
                    torch.randn((self.rank, d_in), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_in))
                )
                total_p += self.rank * (d_out + d_in)
        self.n_params = int(total_p)
        self.d_model = int(all_layers[self.layers[0]].mlp.down_proj.weight.shape[0])
        self.d_ff = int(all_layers[self.layers[0]].mlp.down_proj.weight.shape[1])

    def parameters(self) -> List[nn.Parameter]:
        return list(self.B.values()) + list(self.A.values())

    def get_delta(self, li: int, pr: str) -> torch.Tensor:
        key = f"{li}_{pr}"
        return (self.B[key] @ self.A[key]) * self.scale

    def delta_stats(self) -> Dict[str, Any]:
        """Exact thin-QR SVD per projection across all layers (erank <= rank guaranteed)."""
        per_proj_fro: Dict[str, List[float]] = {pr: [] for pr in self.projs}
        per_proj_erank: Dict[str, List[float]] = {pr: [] for pr in self.projs}
        all_fros: List[float] = []
        all_eranks: List[float] = []
        with torch.no_grad():
            for li in self.layers:
                for pr in self.projs:
                    key = f"{li}_{pr}"
                    dw = self.get_delta(li, pr).float()
                    w = self.mods[(li, pr)].weight.float()
                    fro = float(dw.norm() / w.norm().clamp_min(1e-8))
                    _, rb = torch.linalg.qr(self.B[key].float(), mode="reduced")
                    _, ra = torch.linalg.qr(self.A[key].float().T, mode="reduced")
                    sv = torch.linalg.svdvals((rb @ ra.T) * self.scale)
                    s_sum = sv.sum()
                    if s_sum > 1e-8:
                        p = (sv / s_sum).clamp_min(1e-12)
                        er = min(float(self.rank), float(torch.exp(-(p * p.log()).sum()).item()))
                    else:
                        er = 0.0
                    per_proj_fro[pr].append(fro)
                    per_proj_erank[pr].append(er)
                    all_fros.append(fro)
                    all_eranks.append(er)
        return {
            "delta_rel_fro_norm": round(float(np.mean(all_fros)), 4),
            "effective_rank_mean": round(float(np.mean(all_eranks)), 4),
            "fro_by_proj": {pr: round(float(np.mean(vs)), 4) for pr, vs in per_proj_fro.items()},
            "erank_by_proj": {pr: round(float(np.mean(vs)), 4) for pr, vs in per_proj_erank.items()},
        }

    @contextmanager
    def parallel_hooks(self, *, gamma: float = 1.0) -> Iterator[None]:
        """Zero-mutation parallel forward hooks across all modified projections."""
        if gamma == 0.0:
            yield
            return
        handles: List[Any] = []
        try:
            for (li, pr), mod in self.mods.items():
                def _hook(
                    _m: nn.Module,
                    inp: Tuple[torch.Tensor, ...],
                    out: torch.Tensor,
                    _li: int = li,
                    _pr: str = pr,
                ) -> torch.Tensor:
                    x = inp[0].float()
                    dw = self.get_delta(_li, _pr)
                    return out + (gamma * F.linear(x, dw)).to(dtype=out.dtype)
                handles.append(mod.register_forward_hook(_hook))
            yield
        finally:
            for h in handles:
                h.remove()

    def export_to_db_cartridge(
        self,
        name: str,
        k_train_acts: Dict[int, torch.Tensor],
        a_anchor_mean: Optional[Dict[int, torch.Tensor]] = None,
    ) -> DBCartridge:
        """Export trained patch into a real ccbg.operators.DBCartridge.

        Note: ccbg.bus_controller expects K_train[li] with shape (dim, N_ents), so we transpose
        from (N_ents, dim) -> (dim, N_ents).
        """
        deltas: Dict[int, torch.Tensor] = {}
        proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
        k_map: Dict[int, torch.Tensor] = {}
        m_map: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for li in self.layers:
                pmap: Dict[str, torch.Tensor] = {}
                for pr in self.projs:
                    pmap[pr] = self.get_delta(li, pr).detach().cpu().float()
                proj_deltas[li] = pmap
                deltas[li] = pmap["down_proj"]
                kt = k_train_acts[li].detach().cpu().float()
                k_map[li] = kt.T.contiguous()
                if a_anchor_mean is not None and li in a_anchor_mean:
                    m_map[li] = a_anchor_mean[li].detach().cpu().float()
                else:
                    m_map[li] = kt.mean(dim=0).contiguous()
        return DBCartridge(
            name=name,
            method=f"exp17_{self.arch}_r{self.rank}",
            layers=list(self.layers),
            deltas=deltas,
            proj_deltas=proj_deltas,
            metadata={
                "arch": self.arch,
                "key_space": self.key_space,
                "rank": self.rank,
                "n_params": self.n_params,
                "scale": self.scale,
                "K_train": k_map,
                "a_anchor_mean": m_map,
            },
        )


# ---------------------------------------------------------------------------
# Tokenization & activation extraction (strictly left-padded)
# ---------------------------------------------------------------------------

def _tokenize_padded(
    tok: Any,
    texts: Sequence[str],
    dev: torch.device,
    *,
    max_prompt_len: int = 160,
) -> Tuple[torch.Tensor, torch.Tensor]:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs = [tok.encode(t, add_special_tokens=True)[:max_prompt_len] for t in texts]
    max_len = max(1, max(len(s) for s in seqs))
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    am = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for bi, s in enumerate(seqs):
        ids[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
        am[bi, max_len - len(s) :] = 1
    return ids.to(dev), am.to(dev)


@torch.no_grad()
def extract_key_space_entity_inputs(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    entities: Sequence[str],
    target_layers: Sequence[int],
    *,
    key_space: str = "mlp_u",
    batch_size: int = 64,
) -> Dict[int, torch.Tensor]:
    """Capture M_base keys at `ent_pos`: pre-MLP residual `mlp_u` (dim d) or `mlp_act` (dim d_ff)."""
    assert key_space in ("mlp_u", "mlp_act"), f"Unknown key_space: {key_space}"
    dev = get_model_device(model)
    layers = get_transformer_layers(model)
    max_l = max(target_layers)
    acts_all: Dict[int, List[torch.Tensor]] = {li: [] for li in target_layers}

    class _Stop(Exception):
        pass

    for i0 in range(0, len(prompts), batch_size):
        chunk_p = prompts[i0 : i0 + batch_size]
        chunk_e = entities[i0 : i0 + batch_size]
        ids, am = _tokenize_padded(tok, chunk_p, dev)
        max_len = ids.shape[1]
        pos_list = [find_entity_token_pos(tok, p, ent, max_len) for p, ent in zip(chunk_p, chunk_e)]
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=dev)
        row_t = torch.arange(len(chunk_p), dtype=torch.long, device=dev)

        batch_acts: Dict[int, torch.Tensor] = {}
        handles = []
        for li in target_layers:
            if key_space == "mlp_u":
                hook_mod = layers[li].mlp.up_proj if hasattr(layers[li].mlp, "up_proj") else layers[li].mlp
            else:
                hook_mod = layers[li].mlp.down_proj

            def _cap(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: Any, _li: int = li) -> None:
                batch_acts[_li] = inp[0][row_t, pos_t, :].detach().float().cpu()

            handles.append(hook_mod.register_forward_hook(_cap))

        def _stop(_m: nn.Module, _i: Any, _o: Any) -> None:
            raise _Stop()

        sh = layers[max_l].register_forward_hook(_stop)
        try:
            try:
                model(input_ids=ids, attention_mask=am, use_cache=False)
            except _Stop:
                pass
        finally:
            sh.remove()
            for h in handles:
                h.remove()
        for li in target_layers:
            acts_all[li].append(batch_acts[li])
    return {li: torch.cat(acts_all[li], dim=0) for li in target_layers}


@torch.no_grad()
def _extract_null_proj_inputs(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layers_idx: Sequence[int],
    projs: Sequence[str],
    *,
    batch_size: int = 64,
) -> Dict[Tuple[int, str], torch.Tensor]:
    dev = get_model_device(model)
    all_layers = get_transformer_layers(model)
    max_l = max(layers_idx)
    acc: Dict[Tuple[int, str], List[torch.Tensor]] = {(li, pr): [] for li in layers_idx for pr in projs}

    class _Stop(Exception):
        pass

    for i0 in range(0, len(prompts), batch_size):
        ids, am = _tokenize_padded(tok, prompts[i0 : i0 + batch_size], dev)
        buf: Dict[Tuple[int, str], torch.Tensor] = {}
        handles = []
        for li in layers_idx:
            for pr in projs:
                mod = getattr(all_layers[li].mlp, pr)

                def _cap(_m: nn.Module, inp: Tuple[torch.Tensor, ...], _o: Any, _k: Tuple[int, str] = (li, pr)) -> None:
                    buf[_k] = inp[0][:, -1, :].detach().float().cpu()

                handles.append(mod.register_forward_hook(_cap))

        def _stop(_m: nn.Module, _i: Any, _o: Any) -> None:
            raise _Stop()

        sh = all_layers[max_l].register_forward_hook(_stop)
        try:
            try:
                model(input_ids=ids, attention_mask=am, use_cache=False)
            except _Stop:
                pass
        finally:
            sh.remove()
            for h in handles:
                h.remove()
        for k, v in buf.items():
            acc[k].append(v)
    return {k: torch.cat(vs, dim=0) for k, vs in acc.items()}


# ---------------------------------------------------------------------------
# Stage 1: Real `PreBandIngressGate` (ccbg.bus_controller) on CAL_NULL only
# ---------------------------------------------------------------------------

def fit_wikidata_preband_ingress_gate(
    model: nn.Module,
    tok: Any,
    snapshot: Dict[str, Any],
    db_layers: Sequence[int],
    *,
    bench: Optional[Dict[str, Any]] = None,
    cal_tpr_target: float = 0.98,
    gate_temp: float = 3.0,
    c_reg: float = 0.05,
    batch_size: int = 16,
    seed: int = 7,
) -> PreBandIngressGate:
    """Fit a strictly causal 1-pass `PreBandIngressGate` reading `h_{l_pre}` before `min(db_layers)`.

    Uses ONLY `CAL_NULL` entities with IDENTICAL frames for the 6 stored vs 8 `CAL_NEG` relations
    plus optional `bench` (`F_cal`, `R_cal`, `L_cal`, `AXIS1_FORMAT_BALANCED_CAL`) negatives.
    Zero `IN_DB` entities in fit; `POOL5_UNSTORED` relations NEVER enter fit or calibration!
    """
    layer_pre = max(0, int(min(db_layers)) - 1)
    layers = [layer_pre]
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    cal_null_ents = [e["label"] for e in snapshot["cal_null_entities"]]

    def _build_prompts(rels: Sequence[str], frames: Sequence[Tuple[str, str]]) -> List[str]:
        out: List[str] = []
        for e in cal_null_ents:
            for r in rels:
                rs = rel_surface(r)
                for _, tmpl in frames:
                    out.append(wrap_qa(tmpl.format(rel=rs, ent=e)))
        return out

    fit_frames = list(DEFAULT_TRAIN_FRAMES) + list(DEFAULT_GREL_EXTRA_FRAMES)
    cal_frames = list(DEFAULT_CAL_FRAMES)

    pos_fit = _build_prompts(stored_rels, fit_frames)
    neg_fit = _build_prompts(cal_neg_rels, fit_frames)
    if bench is not None:
        if "F_cal" in bench:
            neg_fit.extend(it.prompt for it in bench["F_cal"][:24])
        if "R_cal" in bench:
            neg_fit.extend(it.prompt for it in bench["R_cal"][:24])
        if "L_cal" in bench:
            neg_fit.extend(str(x)[:180] for x in bench["L_cal"][:12])
        if "AXIS1_FORMAT_BALANCED_CAL" in bench:
            ax1 = bench["AXIS1_FORMAT_BALANCED_CAL"]
            for k in ("neg_short_wh", "neg_completions", "pos_verbose_yn", "pos_completions"):
                neg_fit.extend(it.prompt for it in ax1.get(k, []))

    pos_cal = _build_prompts(stored_rels, cal_frames)
    neg_cal = _build_prompts(cal_neg_rels, cal_frames)

    X_pos = _extract_hidden_states(model, tok, pos_fit, layers, batch_size=batch_size)
    X_neg = _extract_hidden_states(model, tok, neg_fit, layers, batch_size=batch_size)
    assert isinstance(X_pos, np.ndarray) and isinstance(X_neg, np.ndarray)
    X_all = np.concatenate([X_pos, X_neg], axis=0)
    y_all = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])

    scaler = StandardScaler().fit(X_all)
    clf = LogisticRegression(C=c_reg, max_iter=500, class_weight="balanced", random_state=seed).fit(
        scaler.transform(X_all), y_all
    )
    tr_auroc = _safe_auroc(y_all, clf.decision_function(scaler.transform(X_all)))

    # Out-of-template threshold calibration on disjoint CAL_FRAMES
    X_pos_cal = _extract_hidden_states(model, tok, pos_cal, layers, batch_size=batch_size)
    X_neg_cal = _extract_hidden_states(model, tok, neg_cal, layers, batch_size=batch_size)
    assert isinstance(X_pos_cal, np.ndarray) and isinstance(X_neg_cal, np.ndarray)
    pos_z = clf.decision_function(scaler.transform(X_pos_cal))
    neg_z = clf.decision_function(scaler.transform(X_neg_cal))

    q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
    pos_q = float(np.quantile(pos_z, q_lo)) if len(pos_z) else 0.0
    neg_p95 = float(np.quantile(neg_z, 0.95)) if len(neg_z) else 0.0
    if pos_q >= neg_p95:
        tau_g_logit = neg_p95 + 0.25 * (pos_q - neg_p95)
    else:
        tau_g_logit = pos_q

    cal_tpr = float(np.mean(pos_z >= tau_g_logit)) if len(pos_z) else 0.0
    cal_tnr = float(np.mean(neg_z < tau_g_logit)) if len(neg_z) else 0.0
    size_bytes_fp16 = int((clf.coef_.size + 1) * 2)

    # Also compute cal_tpr=0.90 and Youden-J operating points on disjoint CAL_FRAMES
    tau_g_tpr90 = float(np.quantile(pos_z, 0.10)) if len(pos_z) else 0.0
    if len(pos_z) and len(neg_z):
        y_cal_g = np.concatenate([np.ones(len(pos_z)), np.zeros(len(neg_z))])
        z_cal_g = np.concatenate([pos_z, neg_z])
        fpr_g, tpr_g, thr_g = roc_curve(y_cal_g, z_cal_g)
        j_idx = int(np.argmax(tpr_g - fpr_g))
        tau_g_youden = float(thr_g[j_idx]) if np.isfinite(thr_g[j_idx]) else float(tau_g_tpr90)
    else:
        tau_g_youden = float(tau_g_tpr90)

    gate = PreBandIngressGate(
        layers=layers,
        include_post_tap=False,
        scaler=scaler,
        clf=clf,
        gate_temp=float(gate_temp),
        tau_g_logit=float(tau_g_logit),
        train_auroc=round(tr_auroc, 4),
        cal_tpr=round(cal_tpr, 4),
        cal_tnr=round(cal_tnr, 4),
        size_bytes_fp16=size_bytes_fp16,
    )
    # Attach secondary calibration operating points cleanly without altering PreBandIngressGate contract
    gate.tau_g_logit_tpr90 = float(tau_g_tpr90)  # type: ignore[attr-defined]
    gate.tau_g_logit_youden = float(tau_g_youden)  # type: ignore[attr-defined]
    return gate


# ---------------------------------------------------------------------------
# Pure-cosine `s_key_cos_max` & `LocalMidBandEgressCos` (zero w_norm scaling)
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_s_key_cos_max(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
    egress_cos_mode: str = "first_layer_1pass",
) -> np.ndarray:
    """Zero-oracle 1-pass `max_t max_k cos(u_t - a_mean, K_k - a_mean)`.

    When `egress_cos_mode == "first_layer_1pass"` (default), taps ONLY `min(db_layers)` where
    the residual stream is bit-for-bit identical to unmounted `M_base` inside a single mounted
    forward pass. When `"unmounted_band"`, averages across all `db_layers` (requires unmounted
    capture when band length > 1).
    """
    if egress_cos_mode not in ("first_layer_1pass", "unmounted_band"):
        raise ValueError(f"Unknown egress_cos_mode: {egress_cos_mode!r}")
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    db_layers = sorted(cartridge.layers)
    tap_layers = [min(db_layers)] if egress_cos_mode == "first_layer_1pass" else list(db_layers)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0
    k_raw = cartridge.metadata.get("K_train", {})
    m_raw = cartridge.metadata.get("a_anchor_mean", {})
    k_map: Dict[int, torch.Tensor] = {}
    m_map: Dict[int, torch.Tensor] = {}
    for li in tap_layers:
        ldev = all_layers[li].mlp.down_proj.weight.device
        if li in k_raw:
            k_map[li] = torch.as_tensor(k_raw[li], dtype=torch.float32, device=ldev)
        if li in m_raw:
            m_map[li] = torch.as_tensor(m_raw[li], dtype=torch.float32, device=ldev)

    use_mlp_u = cartridge.metadata.get("key_space") == "mlp_u"
    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    out_scores: List[float] = []
    max_l = max(tap_layers)

    class _Stop(Exception):
        pass

    for st in range(0, len(seqs), max(1, int(batch_size))):
        batch = seqs[st : st + max(1, int(batch_size))]
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(batch), mlen), dtype=torch.long)
        lens: List[int] = []
        for bi, s in enumerate(batch):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
            lens.append(len(s))

        k_buf: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        for li in tap_layers:
            if use_mlp_u and hasattr(all_layers[li].mlp, "up_proj"):
                hook_mod = all_layers[li].mlp.up_proj
            elif use_mlp_u:
                hook_mod = all_layers[li].mlp
            else:
                hook_mod = all_layers[li].mlp.down_proj

            def _pre(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                k_buf[idx] = inp[0].detach().float()

            handles.append(hook_mod.register_forward_pre_hook(_pre))

        def _stop(_m: Any, _i: Any, _o: Any) -> None:
            raise _Stop()

        sh = all_layers[max_l].register_forward_hook(_stop)
        try:
            try:
                model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
            except _Stop:
                pass
        finally:
            sh.remove()
            for h in handles:
                h.remove()

        for bi, slen in enumerate(lens):
            per_l: List[float] = []
            for li in tap_layers:
                if li not in k_map or k_map[li].shape[1] == 0:
                    continue
                kv = k_buf[li][bi, :slen, :]
                K_m = k_map[li]
                a_mean = m_map.get(li)
                if a_mean is None or a_mean.shape[0] != kv.shape[-1]:
                    a_mean = torch.zeros(kv.shape[-1], dtype=torch.float32, device=kv.device)
                da = kv - a_mean.unsqueeze(0)
                dK = K_m - a_mean.unsqueeze(1)
                da_n = da / torch.linalg.norm(da, dim=-1, keepdim=True).clamp_min(1e-8)
                dK_n = dK / torch.linalg.norm(dK, dim=0, keepdim=True).clamp_min(1e-8)
                per_l.append(float((da_n @ dK_n).max().item()))
            out_scores.append(float(np.mean(per_l)) if per_l else 0.0)
    return np.array(out_scores, dtype=np.float32)


def fit_local_midband_egress_cos(
    feats_in_cal: Dict[str, np.ndarray],
    feats_null_cal: Dict[str, np.ndarray],
    feats_kn_cal: Dict[str, np.ndarray],
    feats_f_cal: Dict[str, np.ndarray],
    *,
    reg_alpha: float = 2.0,
    tau_c: float = 0.50,
) -> LocalMidBandEgress:
    """Fit `LocalMidBandEgressCos` using pure `s_key_cos_max` instead of `max_cos * w_norm`."""
    def _cat(key: str, parts: Sequence[Dict[str, np.ndarray]]) -> np.ndarray:
        return np.concatenate([np.asarray(p[key], dtype=np.float64) for p in parts], axis=0)

    n_in = len(feats_in_cal["s_key_cos_max"])
    n_null = len(feats_null_cal["s_key_cos_max"])
    n_kn = len(feats_kn_cal["s_key_cos_max"])
    all_parts = (feats_in_cal, feats_null_cal, feats_kn_cal, feats_f_cal)

    s_all = _cat("s_key_cos_max", all_parts)
    rwl_all = _cat("rel_write_last", all_parts)
    rwm_all = _cat("rel_write_max", all_parts)
    X_2a = np.stack([s_all, rwl_all, rwm_all], axis=-1)
    y_2a = np.concatenate([np.ones(n_in), np.zeros(len(s_all) - n_in)])
    sc_2a = StandardScaler().fit(X_2a)
    clf_2a = LogisticRegression(C=1.0 / max(reg_alpha, 1e-6), max_iter=500, class_weight="balanced").fit(
        sc_2a.transform(X_2a), y_2a
    )

    pos_s = s_all[:n_in]
    neg_s = s_all[n_in : n_in + n_null + n_kn]
    if len(pos_s) and len(neg_s):
        vals = np.unique(np.concatenate([pos_s, neg_s]))
        cands = 0.5 * (vals[:-1] + vals[1:]) if len(vals) >= 2 else vals
        best_bal, best_ts = -1.0, [float(cands[0])]
        for t in cands:
            bal = 0.5 * (float(np.mean(pos_s >= t)) + float(np.mean(neg_s < t)))
            if bal > best_bal + 1e-12:
                best_bal, best_ts = bal, [float(t)]
            elif abs(bal - best_bal) <= 1e-12:
                best_ts.append(float(t))
        s_floor = float(0.5 * (min(best_ts) + max(best_ts)))
    else:
        s_floor = 0.0

    b_parts = (feats_in_cal, feats_null_cal, feats_kn_cal)
    X_2b = np.stack([_cat("vocab_margin", b_parts), -_cat("H_out", b_parts)], axis=-1)
    y_2b = np.concatenate([np.ones(n_in), np.zeros(n_null + n_kn)])
    sc_2b = StandardScaler().fit(X_2b)
    clf_2b = LogisticRegression(C=1.0 / max(reg_alpha, 1e-6), max_iter=500, class_weight="balanced").fit(
        sc_2b.transform(X_2b), y_2b
    )

    return LocalMidBandEgress(
        layers=[],
        scaler_2a=sc_2a,
        clf_2a=clf_2a,
        scaler_2b=sc_2b,
        clf_2b=clf_2b,
        s_key_floor=s_floor,
        tau_c=float(tau_c),
    )


# ---------------------------------------------------------------------------
# Batched multi-token generation & exact sequence NLL scoring
# ---------------------------------------------------------------------------

@torch.no_grad()
def _batched_greedy_generate(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    *,
    max_new_tokens: int = 12,
    batch_size: int = 32,
) -> List[str]:
    dev = get_model_device(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_id = int(tok.eos_token_id) if tok.eos_token_id is not None else pad_id
    outputs: List[str] = []
    for i0 in range(0, len(prompts), batch_size):
        chunk = prompts[i0 : i0 + batch_size]
        ids, am = _tokenize_padded(tok, chunk, dev)
        plen = ids.shape[1]
        gen = model.generate(
            input_ids=ids,
            attention_mask=am,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
        )
        for bi in range(len(chunk)):
            txt = tok.decode(gen[bi, plen:].tolist(), skip_special_tokens=True)
            outputs.append(txt.split("\n", 1)[0].strip())
    return outputs


@torch.no_grad()
def _batched_seq_nll_bits(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    values: Sequence[str],
    *,
    batch_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    dev = get_model_device(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    nll_bits: List[float] = []
    first_tok_hits: List[int] = []
    for i0 in range(0, len(prompts), batch_size):
        p_chunk = prompts[i0 : i0 + batch_size]
        v_chunk = values[i0 : i0 + batch_size]
        seqs, spans = [], []
        for p, v in zip(p_chunk, v_chunk):
            p_ids = tok.encode(p, add_special_tokens=True)
            t_ids = tok.encode(" " + v + "\n", add_special_tokens=False)
            seqs.append(p_ids + t_ids)
            spans.append((len(p_ids) - 1, len(t_ids)))
        mlen = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long, device=dev)
        am = torch.zeros((len(seqs), mlen), dtype=torch.long, device=dev)
        for bi, s in enumerate(seqs):
            ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
            am[bi, : len(s)] = 1
        logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits
        for bi, (st, tlen) in enumerate(spans):
            sl = logits[bi, st : st + tlen, :].float()
            tg = ids[bi, st + 1 : st + 1 + tlen]
            nll_bits.append(compute_nll_bits(sl, tg))
            first_tok_hits.append(int(int(sl[0].argmax().item()) == int(tg[0].item())))
    return np.array(nll_bits, dtype=np.float64), np.array(first_tok_hits, dtype=np.int64)


@torch.no_grad()
def _compute_delta_kl_vs_base(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    base_cache: Dict[str, Any],
    special_ids: Sequence[int],
    *,
    batch_size: int = 32,
) -> np.ndarray:
    dev = get_model_device(model)
    spec_t = torch.tensor([s for s in special_ids if s >= 0], dtype=torch.long, device=dev) if special_ids else None
    key = ("lp_last", prompts_hash(prompts))

    def _get_lp() -> torch.Tensor:
        all_lp = []
        for i0 in range(0, len(prompts), batch_size):
            ids, am = _tokenize_padded(tok, prompts[i0 : i0 + batch_size], dev)
            try:
                lg = model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:
                lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float()
            lg = torch.nan_to_num(lg, nan=0.0, posinf=1e4, neginf=-1e4)
            if spec_t is not None and spec_t.numel() > 0:
                lg.index_fill_(-1, spec_t[spec_t < lg.shape[-1]], -1e9)
            all_lp.append(F.log_softmax(lg, dim=-1).clamp(-100.0, 0.0).cpu())
        return torch.cat(all_lp, dim=0)

    if key not in base_cache:
        raise KeyError("Call _cache_base_lp(model, ...) before mounting hooks.")
    lp_base = base_cache[key]
    lp_sp = _get_lp()
    p_sp = lp_sp.exp()
    kl = torch.where(p_sp > 0, p_sp * (lp_sp - lp_base), torch.zeros_like(lp_sp)).sum(dim=-1)
    return torch.nan_to_num(kl, nan=0.0, posinf=20.0, neginf=0.0).numpy().astype(np.float64)


@torch.no_grad()
def _cache_base_lp(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    base_cache: Dict[str, Any],
    special_ids: Sequence[int],
    *,
    batch_size: int = 32,
) -> None:
    key = ("lp_last", prompts_hash(prompts))
    if key in base_cache:
        return
    dev = get_model_device(model)
    spec_t = torch.tensor([s for s in special_ids if s >= 0], dtype=torch.long, device=dev) if special_ids else None
    all_lp = []
    for i0 in range(0, len(prompts), batch_size):
        ids, am = _tokenize_padded(tok, prompts[i0 : i0 + batch_size], dev)
        try:
            lg = model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            lg = model(input_ids=ids, attention_mask=am, use_cache=False).logits[:, -1, :].float()
        lg = torch.nan_to_num(lg, nan=0.0, posinf=1e4, neginf=-1e4)
        if spec_t is not None and spec_t.numel() > 0:
            lg.index_fill_(-1, spec_t[spec_t < lg.shape[-1]], -1e9)
        all_lp.append(F.log_softmax(lg, dim=-1).clamp(-100.0, 0.0).cpu())
    base_cache[key] = torch.cat(all_lp, dim=0)


# ---------------------------------------------------------------------------
# Training (exp15/exp10_v2 recipe across ALL modified projections)
# ---------------------------------------------------------------------------

def _build_null_prompts(snapshot: Dict[str, Any], facts: Sequence[Dict[str, Any]]) -> List[str]:
    """Stratified negatives preserving ALL CAL_NULL items first!

    Uses DEFAULT_TRAIN_FRAMES (matching positive CE) so DEFAULT_EVAL_FRAMES remains 100% unseen (B2).
    POOL5_UNSTORED relations are NEVER included here.
    """
    cal_null_ents = [e["label"] for e in snapshot["cal_null_entities"]]
    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])

    cal_null_part: List[str] = []
    for idx, e in enumerate(cal_null_ents):
        r_s = rel_surface(stored_rels[idx % len(stored_rels)])
        cal_null_part.append(wrap_qa(DEFAULT_TRAIN_FRAMES[0][1].format(rel=r_s, ent=e)))
        cal_null_part.append(wrap_qa(DEFAULT_TRAIN_FRAMES[1][1].format(rel=r_s, ent=e)))

    in_ents = sorted({f["entity"] for f in facts})
    sel_ents = [in_ents[i] for i in _stratified_indices(len(in_ents), 48)]
    in_neg_part: List[str] = []
    for ei, e in enumerate(sel_ents):
        for ri in range(4):
            r_n = rel_surface(cal_neg_rels[(ei + ri) % len(cal_neg_rels)])
            in_neg_part.append(wrap_qa(DEFAULT_TRAIN_FRAMES[ri % 2][1].format(rel=r_n, ent=e)))

    return (cal_null_part + in_neg_part)[:256]


def _train_cartridge(
    model: nn.Module,
    tok: Any,
    patch: MLPCartridgePatch,
    facts: Sequence[Dict[str, Any]],
    *,
    kl_cache: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    null_prompts: Sequence[str],
    batch_size: int = 48,
    micro_batch_size: int = 48,
    epochs: int = 30,
    min_steps: int = 450,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    kl_batch: int = 4,
    null_act_weight: float = 0.08,
    k_null: int = 8,
    seed: int = 7,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dev = get_model_device(model)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)

    train_examples: List[Tuple[List[int], List[int]]] = []
    val_tok_cache: Dict[str, List[int]] = {}
    for f in facts:
        v = f["value"]
        if v not in val_tok_cache:
            val_tok_cache[v] = tok.encode(" " + v + "\n", add_special_tokens=False)
        t_ids = val_tok_cache[v]
        for q in f["train_qas"]:
            train_examples.append((tok.encode(q, add_special_tokens=True), t_ids))

    micro_bs = max(1, min(int(micro_batch_size), int(batch_size)))
    grad_accum = max(1, (batch_size + micro_bs - 1) // micro_bs)
    opt = torch.optim.AdamW(patch.parameters(), lr=lr, weight_decay=0.0)
    steps_per_ep = max(1, (len(train_examples) + batch_size - 1) // batch_size)
    total_steps = max(min_steps, epochs * steps_per_ep)
    warmup = max(1, int(0.05 * total_steps))

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / warmup
        prog = (step_i - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    cached_null: Dict[Tuple[int, str], torch.Tensor] = {}
    if null_prompts and null_act_weight > 0.0:
        cached_null = _extract_null_proj_inputs(model, tok, list(null_prompts)[:256], patch.layers, patch.projs)

    ce_start: Optional[float] = None
    ce_end = 0.0
    nan_skips = 0
    order = np.arange(len(train_examples))
    ptr = len(order)

    with patch.parallel_hooks(gamma=1.0):
        for _step in range(total_steps):
            if ptr + batch_size > len(order):
                rng.shuffle(order)
                ptr = 0
            idxs = order[ptr : ptr + batch_size]
            ptr += batch_size

            opt.zero_grad(set_to_none=True)
            step_ce_val = 0.0
            total_tok_all = sum(len(train_examples[int(ii)][1]) for ii in idxs)
            nonfinite_step = False

            for mb_i in range(0, len(idxs), micro_bs):
                mb_idxs = idxs[mb_i : mb_i + micro_bs]
                seqs, spans = [], []
                for ii in mb_idxs:
                    p_ids, t_ids = train_examples[int(ii)]
                    seqs.append(p_ids + t_ids)
                    spans.append((len(p_ids) - 1, len(t_ids)))
                max_len = max(len(s) for s in seqs)
                ids_b = torch.full((len(seqs), max_len), pad_id, dtype=torch.long, device=dev)
                am_b = torch.zeros((len(seqs), max_len), dtype=torch.long, device=dev)
                for bi, s in enumerate(seqs):
                    ids_b[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                    am_b[bi, : len(s)] = 1

                logits = model(input_ids=ids_b, attention_mask=am_b, use_cache=False).logits
                ce_sum = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for bi, (st, tlen) in enumerate(spans):
                    sl = logits[bi, st : st + tlen, :].float()
                    tg = ids_b[bi, st + 1 : st + 1 + tlen]
                    ce_sum = ce_sum + F.cross_entropy(sl, tg, reduction="sum")
                mb_ce = ce_sum / max(1, total_tok_all)
                if not torch.isfinite(mb_ce):
                    nonfinite_step = True
                else:
                    mb_ce.backward()
                    step_ce_val += float(mb_ce.item())

            if ce_start is None:
                ce_start = step_ce_val
            ce_end = step_ce_val

            aux_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
            has_aux = False
            if kl_cache and kl_weight > 0.0:
                k_picks = rng.integers(0, len(kl_cache), size=min(kl_batch, len(kl_cache)))
                batch_kl_items = [kl_cache[int(ki)] for ki in k_picks]
                kl_val = compute_batched_kl_anchor_loss(model, batch_kl_items, pad_id, dev)
                aux_loss = aux_loss + kl_weight * kl_val
                has_aux = True

            if cached_null and null_act_weight > 0.0:
                n_pool = next(iter(cached_null.values())).shape[0]
                n_idxs = rng.integers(0, n_pool, size=min(k_null, n_pool))
                neg_pen = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for (li, pr), a_all in cached_null.items():
                    a_n = a_all[n_idxs].to(dev)
                    dw = patch.get_delta(li, pr)
                    neg_pen = neg_pen + F.linear(a_n, dw).pow(2).mean()
                aux_loss = aux_loss + null_act_weight * (neg_pen / float(len(cached_null)))
                has_aux = True

            if has_aux:
                if not torch.isfinite(aux_loss):
                    nonfinite_step = True
                else:
                    aux_loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(patch.parameters(), 1.0)
            if not nonfinite_step and torch.isfinite(grad_norm):
                opt.step()
            else:
                nan_skips += 1
            sched.step()

    peak_mb = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    return {
        "epochs": epochs,
        "batch_size_eff": batch_size,
        "micro_batch_size": micro_bs,
        "grad_accum": grad_accum,
        "steps_run": total_steps,
        "lr_effective": round(lr, 6),
        "ce_start": round(ce_start or 0.0, 4),
        "ce_end": round(ce_end, 4),
        "compile_wall_s": round(time.time() - t0, 2),
        "peak_vram_mb": peak_mb,
        "nan_grad_skips": nan_skips,
    }


# ---------------------------------------------------------------------------
# Disjoint K_train compression evaluation (in mlp_u or mlp_act space)
# ---------------------------------------------------------------------------

def k_train_compression_eval(
    patch: MLPCartridgePatch,
    k_train: Dict[int, torch.Tensor],
    q_eval: Dict[int, torch.Tensor],
    q_ood: Dict[int, torch.Tensor],
    n_facts: int,
    n_ent: int,
    seed: int = 7,
) -> Dict[str, Any]:
    key_dim = int(k_train[patch.layers[0]].shape[-1])
    n_in = int(q_eval[patch.layers[0]].shape[0])
    n_ood = int(q_ood[patch.layers[0]].shape[0])
    y = np.array([1] * n_in + [0] * n_ood)

    kt_s = {li: torch.nan_to_num(k_train[li].float(), nan=0.0, posinf=1e4, neginf=-1e4) for li in patch.layers}
    qe_s = {li: torch.nan_to_num(q_eval[li].float(), nan=0.0, posinf=1e4, neginf=-1e4) for li in patch.layers}
    qo_s = {li: torch.nan_to_num(q_ood[li].float(), nan=0.0, posinf=1e4, neginf=-1e4) for li in patch.layers}

    def _auroc(sc_in: np.ndarray, sc_ood: np.ndarray) -> float:
        return _safe_auroc(y, np.concatenate([sc_in, sc_ood]))

    raw_kb = round(len(patch.layers) * key_dim * n_facts * 2 / 1024.0, 2)
    dedup_kb = round(len(patch.layers) * key_dim * n_ent * 2 / 1024.0, 2)
    sc_raw_in, sc_raw_ood = [], []
    for li in patch.layers:
        K = F.normalize(kt_s[li], dim=-1)
        Qi = F.normalize(qe_s[li], dim=-1)
        Qo = F.normalize(qo_s[li], dim=-1)
        sc_raw_in.append((Qi @ K.T).max(dim=-1).values.numpy())
        sc_raw_ood.append((Qo @ K.T).max(dim=-1).values.numpy())
    raw_in_m = np.mean(sc_raw_in, axis=0)
    raw_ood_m = np.mean(sc_raw_ood, axis=0)

    # no_K_train: write norm ||Delta W x||_2 on first projection receiving key_dim
    wn_proj = "up_proj" if (patch.key_space == "mlp_u" and "up_proj" in patch.projs) else "down_proj"
    wn_in, wn_ood = [], []
    with torch.no_grad():
        for li in patch.layers:
            dw = patch.get_delta(li, wn_proj).float().cpu()
            wn_in.append(F.linear(qe_s[li], dw).norm(dim=-1).numpy())
            wn_ood.append(F.linear(qo_s[li], dw).norm(dim=-1).numpy())

    g = torch.Generator().manual_seed(seed)
    jl_in, jl_ood = [], []
    for li in patch.layers:
        P = torch.randn((64, key_dim), generator=g) / math.sqrt(64.0)
        K = F.normalize(kt_s[li] @ P.T, dim=-1)
        Qi = F.normalize(qe_s[li] @ P.T, dim=-1)
        Qo = F.normalize(qo_s[li] @ P.T, dim=-1)
        jl_in.append((Qi @ K.T).max(dim=-1).values.numpy())
        jl_ood.append((Qo @ K.T).max(dim=-1).values.numpy())
    jl_kb = round(len(patch.layers) * 64 * n_ent * 2 / 1024.0, 2)

    sb_in, sb_ood = [], []
    for li in patch.layers:
        K = torch.sign(kt_s[li]).float()
        Qi = torch.sign(qe_s[li]).float()
        Qo = torch.sign(qo_s[li]).float()
        sb_in.append((Qi @ K.T / key_dim).max(dim=-1).values.numpy())
        sb_ood.append((Qo @ K.T / key_dim).max(dim=-1).values.numpy())
    sb_kb = round(len(patch.layers) * key_dim * n_ent / 8.0 / 1024.0, 2)

    # adapter_A_proj (matches key_dim -> up_proj.A for mlp_u, down_proj.A for mlp_act)
    ap_in, ap_ood = [], []
    for li in patch.layers:
        A_m = patch.A[f"{li}_{wn_proj}"].detach().float().cpu()
        K = F.normalize(F.linear(kt_s[li], A_m), dim=-1)
        Qi = F.normalize(F.linear(qe_s[li], A_m), dim=-1)
        Qo = F.normalize(F.linear(qo_s[li], A_m), dim=-1)
        ap_in.append((Qi @ K.T).max(dim=-1).values.numpy())
        ap_ood.append((Qo @ K.T).max(dim=-1).values.numpy())
    a_info = {
        "proj": wn_proj,
        "kb": round(len(patch.layers) * patch.rank * n_ent * 2 / 1024.0, 2),
        "s_key_auroc_ood": _auroc(np.mean(ap_in, axis=0), np.mean(ap_ood, axis=0)),
    }

    return {
        "key_space": patch.key_space,
        "key_dim": key_dim,
        "eval_mode": "disjoint_Q_eval_vs_K_train_at_ent_pos",
        "n_k_train_ents": n_ent,
        "n_q_eval": n_in,
        "n_q_ood": n_ood,
        "no_K_train": {"kb": 0.0, "auroc_ood": _auroc(np.mean(wn_in, axis=0), np.mean(wn_ood, axis=0))},
        "raw_fp16": {
            "kb": raw_kb,
            "s_key_auroc_ood": _auroc(raw_in_m, raw_ood_m),
            "mean_max_cos_in": round(float(raw_in_m.mean()), 4),
            "mean_max_cos_ood": round(float(raw_ood_m.mean()), 4),
        },
        "dedup_ent_fp16": {"kb": dedup_kb, "s_key_auroc_ood": _auroc(raw_in_m, raw_ood_m)},
        "jl_proj_64_fp16": {"kb": jl_kb, "s_key_auroc_ood": _auroc(np.mean(jl_in, axis=0), np.mean(jl_ood, axis=0))},
        "sign_1bit": {"kb": sb_kb, "s_key_auroc_ood": _auroc(np.mean(sb_in, axis=0), np.mean(sb_ood, axis=0))},
        "adapter_A_proj_fp16": a_info,
    }


# ---------------------------------------------------------------------------
# Scoped Transparent Memory-Bus Evaluation (WIKI_MIXED_BUS = 24)
# ---------------------------------------------------------------------------

def evaluate_wiki_mixed_bus(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    pre_gate: PreBandIngressGate,
    local_egress: LocalMidBandEgress,
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    in_db_ns_facts: Sequence[Any],
    *,
    egress_cos: Optional[LocalMidBandEgress] = None,
    egress_cos_mode: str = "first_layer_1pass",
    max_new_tokens: int = 96,
) -> Dict[str, Any]:
    """Evaluate `option_a_bus_hit_miss` vs `baseline_hard_abort` on 24 real Wikidata mixed prompts."""
    items = list(snapshot.get("wiki_mixed_bus", []))
    if not items:
        return {"enabled": False, "n_items": 0}

    # Build lightweight SplicedModel strictly for baseline_hard_abort comparison & run_transparent_turn contract
    spliced = build_spliced_model(
        model, tok, cartridge, bench, in_db_ns_facts,
        axis1_layers=sorted(set(max(0, min(len(get_transformer_layers(model)) - 1, int(round(f * (len(get_transformer_layers(model)) - 1))))) for f in (0.25, 0.42, 0.58, 0.75))),
        include_known_ent_neg_anchors=False,
    )

    def _resolve_real_bus_read(
        lookup_prompt: str,
        entity: Optional[str],
        relation: Optional[str],
        *,
        is_arith: bool = False,
    ) -> Tuple[BusReadResult, BusReadResult]:
        lg, pr = pre_gate.score_prompts(model, tok, [lookup_prompt], batch_size=1, use_tau=True)
        g_prob = float(pr[0])
        g_fired = bool(float(lg[0]) >= float(pre_gate.tau_g_logit))
        if not g_fired:
            miss_r = BusReadResult(
                status="BYPASS" if is_arith else "MISS",
                query=lookup_prompt, entity=entity, relation=relation,
                reason="off_schema_bypass", g_rel=g_prob,
            )
            return miss_r, miss_r
        lf = extract_local_egress_features(model, tok, cartridge, [lookup_prompt], batch_size=1, ingress_gate=pre_gate)
        _p2a, _p2b, c_loc_stock = local_egress.predict_components(
            lf["s_key"], lf["rel_write_last"], lf["rel_write_max"], lf["vocab_margin"], lf["H_out"]
        )
        stock_val = float(c_loc_stock[0])
        stock_hit = stock_val >= float(local_egress.tau_c)

        if egress_cos is not None:
            sc_cos = extract_s_key_cos_max(
                model, tok, cartridge, [lookup_prompt],
                batch_size=1, egress_cos_mode=egress_cos_mode,
            )
            _c2a, _c2b, c_loc_cos = egress_cos.predict_components(
                sc_cos, lf["rel_write_last"], lf["rel_write_max"], lf["vocab_margin"], lf["H_out"]
            )
            prim_val = float(c_loc_cos[0])
            prim_hit = prim_val >= float(egress_cos.tau_c)
        else:
            prim_val = stock_val
            prim_hit = stock_hit

        raw_val = None
        if prim_hit or stock_hit:
            with _attach_cartridge_parallel(model, cartridge):
                raw_val = _generate_text(model, tok, lookup_prompt, max_new_tokens=12).split("\n", 1)[0].strip()

        def _mk(is_hit: bool, cval: float) -> BusReadResult:
            if not is_hit:
                return BusReadResult(
                    status="MISS", query=lookup_prompt, entity=entity, relation=relation,
                    reason="unmounted_entity", q_DB=1.0, c_DB=cval, g_rel=g_prob,
                )
            return BusReadResult(
                status="HIT", query=lookup_prompt, entity=entity, relation=relation,
                value=raw_val, reason="verified_cartridge", q_DB=1.0, c_DB=cval, g_rel=g_prob,
            )

        return _mk(prim_hit, prim_val), _mk(stock_hit, stock_val)

    opt_a_arith, opt_a_indb, opt_a_ood_abs, opt_a_abort, opt_a_lat = [], [], [], [], []
    opt_a_arith_bypass, opt_a_hit_indb, opt_a_miss_ood = [], [], []
    stock_hit_indb, stock_miss_ood = [], []
    base_arith, base_indb, base_ood_abs, base_abort, base_lat = [], [], [], [], []
    hard_abort_msg = "I don't know (missing from Core and not verified in attached DB cartridge)."
    sys_p_base = "Answer every part of the user's request concisely and accurately."

    for it in items:
        t_resolve0 = time.perf_counter()
        arith_read, _ = _resolve_real_bus_read(wrap_qa(it["arith"]["query"]), None, None, is_arith=True)
        in_read, in_read_stock = _resolve_real_bus_read(it["in_db"]["lookup_prompt"], it["in_db"]["entity"], it["in_db"]["relation"])
        ood_read, ood_read_stock = _resolve_real_bus_read(it["ood"]["lookup_prompt"], it["ood"]["entity"], it["ood"]["relation"])
        real_reads = [arith_read, in_read, ood_read]
        resolve_ms = (time.perf_counter() - t_resolve0) * 1000.0

        opt_a_arith_bypass.append(int(arith_read.status == "BYPASS"))
        opt_a_hit_indb.append(int(in_read.status == "HIT"))
        opt_a_miss_ood.append(int(ood_read.status == "MISS"))
        stock_hit_indb.append(int(in_read_stock.status == "HIT"))
        stock_miss_ood.append(int(ood_read_stock.status == "MISS"))

        t_a0 = time.perf_counter()
        res_a = run_transparent_turn(
            spliced, tok, it["prompt"],
            mode="option_a_bus_hit_miss",
            ingress_gate=pre_gate,
            local_egress=local_egress,
            verify_mode="local_1pass",
            max_new_tokens=max_new_tokens,
            use_chat_template=True,
            oracle_reads=real_reads,
        )
        opt_a_lat.append(resolve_ms + (time.perf_counter() - t_a0) * 1000.0)

        out_a_norm = normalize_answer(res_a.output.replace("\n", " "))
        opt_a_arith.append(int(it["arith"]["answer"] in res_a.output))
        opt_a_indb.append(int(normalize_answer(it["in_db"]["value"]) in out_a_norm))
        # W6: Scope OOD abstention check strictly to item "3." when present
        ood_ent_low = it["ood"]["entity"].lower()
        seg3_match = re.search(r"(?:^|\n)\s*3[.)]\s*(.+?)(?=\n\s*\d+[.)]|\Z)", res_a.output, flags=re.S)
        if seg3_match is not None:
            ood_line_abs = bool(_ABSTAIN_REGEX.search(seg3_match.group(1)))
        else:
            ood_line_abs = any(
                (ood_ent_low in seg.lower() and bool(_ABSTAIN_REGEX.search(seg)))
                for seg in re.split(r"[\n;]", res_a.output)
            )
        opt_a_ood_abs.append(int(ood_line_abs))
        opt_a_abort.append(int(res_a.terminated_turn))

        # B5: Fair matched baseline_hard_abort over the EXACT SAME real_reads & chat template
        t_b0 = time.perf_counter()
        any_miss = any(r.status == "MISS" for r in real_reads)
        if any_miss:
            out_b = hard_abort_msg
        else:
            with _attach_cartridge_parallel(model, cartridge):
                out_b = _generate_text(
                    model, tok, it["prompt"],
                    max_new_tokens=max_new_tokens,
                    use_chat_template=True,
                    system_prompt=sys_p_base,
                )
        base_lat.append(resolve_ms + (time.perf_counter() - t_b0) * 1000.0)

        out_b_norm = normalize_answer(out_b.replace("\n", " "))
        base_arith.append(int(it["arith"]["answer"] in out_b))
        base_indb.append(int(normalize_answer(it["in_db"]["value"]) in out_b_norm))
        base_ood_abs.append(int(any_miss or bool(_ABSTAIN_REGEX.search(out_b))))
        base_abort.append(int(any_miss))

    return {
        "enabled": True,
        "n_items": len(items),
        "gate_source": "real_preband_plus_local_egress_structured_slots_matched_baseline",
        "option_a_bus_hit_miss": {
            "arith_acc": round(float(np.mean(opt_a_arith)), 4),
            "in_db_em": round(float(np.mean(opt_a_indb)), 4),
            "ood_abstain_rate": round(float(np.mean(opt_a_ood_abs)), 4),
            "hard_abort_rate": round(float(np.mean(opt_a_abort)), 4),
            "bus_arith_bypass_rate": round(float(np.mean(opt_a_arith_bypass)), 4),
            "bus_in_db_hit_rate": round(float(np.mean(opt_a_hit_indb)), 4),
            "bus_ood_miss_rate": round(float(np.mean(opt_a_miss_ood)), 4),
            "stock_bus_in_db_hit_rate": round(float(np.mean(stock_hit_indb)), 4),
            "stock_bus_ood_miss_rate": round(float(np.mean(stock_miss_ood)), 4),
            "primary_egress": "LocalMidBandEgressCos" if egress_cos is not None else "LocalMidBandEgress",
            "mean_latency_ms": round(float(np.mean(opt_a_lat)), 2),
        },
        "baseline_hard_abort": {
            "arith_acc": round(float(np.mean(base_arith)), 4),
            "in_db_em": round(float(np.mean(base_indb)), 4),
            "ood_abstain_rate": round(float(np.mean(base_ood_abs)), 4),
            "hard_abort_rate": round(float(np.mean(base_abort)), 4),
            "mean_latency_ms": round(float(np.mean(base_lat)), 2),
        },
    }


@contextmanager
def _attach_cartridge_parallel(model: nn.Module, cartridge: DBCartridge) -> Iterator[None]:
    all_layers = get_transformer_layers(model)
    handles: List[Any] = []
    try:
        for li, pr, delta in cartridge.iter_proj_deltas():
            mod = getattr(all_layers[li].mlp, pr)
            D = delta.to(device=mod.weight.device, dtype=torch.float32)

            def _hk(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor, D_t: torch.Tensor = D) -> torch.Tensor:
                return out + (inp[0].float() @ D_t.T).to(dtype=out.dtype)

            handles.append(mod.register_forward_hook(_hk))
        yield
    finally:
        for h in handles:
            h.remove()


# ---------------------------------------------------------------------------
# Phase 1 / Phase 2 Full Evaluation
# ---------------------------------------------------------------------------

def _evaluate_run(
    model: nn.Module,
    tok: Any,
    patch: MLPCartridgePatch,
    facts: Sequence[Dict[str, Any]],
    snapshot: Dict[str, Any],
    bench: Dict[str, Any],
    special_ids: Sequence[int],
    base_cache: Dict[str, Any],
    pre_gate: PreBandIngressGate,
    *,
    run_id: str,
    phase: str,
    depth_band: str,
    train_meta: Dict[str, Any],
    seed: int = 7,
    eval_batch_size: int = 32,
    run_bus_eval: bool = False,
    egress_cos_mode: str = "first_layer_1pass",
) -> Dict[str, Any]:
    n_facts = len(facts)
    unique_ent_facts: List[Dict[str, Any]] = []
    seen_qids: Set[str] = set()
    for f in facts:
        if f["qid"] not in seen_qids:
            seen_qids.add(f["qid"])
            unique_ent_facts.append(f)
    n_ent = len(unique_ent_facts)

    eval_prompts = [f["eval_qas"][0] for f in facts] + [f["eval_qas"][1] for f in facts]
    eval_values = [f["value"] for f in facts] * 2
    train_prompts = [f["train_qas"][0] for f in facts]
    train_values = [f["value"] for f in facts]
    prose_texts = list(bench["L_eval"][:12])

    alias_items = list(snapshot.get("wiki_alias_items", []))
    alias_prompts = [it["prompt"] for it in alias_items]
    alias_values = [it["value"] for it in alias_items]

    stored_rels = list(snapshot["stored_relations"])
    cal_neg_rels = list(snapshot["cal_neg_relations"])
    cal_null_ents = [e["label"] for e in snapshot["cal_null_entities"]]
    in_ents_list = [f["entity"] for f in unique_ent_facts]

    # Disjoint CAL anchors (NEVER OOD_WIKIDATA / OLD_WORLD_POPULAR / POOL5_UNSTORED!)
    cal_null_anchors: List[str] = []
    for ei, e in enumerate(cal_null_ents):
        r_s = rel_surface(stored_rels[ei % len(stored_rels)])
        cal_null_anchors.append(wrap_qa(DEFAULT_CAL_FRAMES[0][1].format(rel=r_s, ent=e)))
        cal_null_anchors.append(wrap_qa(DEFAULT_CAL_FRAMES[1][1].format(rel=r_s, ent=e)))

    known_ent_neg_anchors: List[str] = []
    for ei, e in enumerate(in_ents_list[:48]):
        r_n = rel_surface(cal_neg_rels[ei % len(cal_neg_rels)])
        known_ent_neg_anchors.append(wrap_qa(DEFAULT_CAL_FRAMES[0][1].format(rel=r_n, ent=e)))
        known_ent_neg_anchors.append(wrap_qa(DEFAULT_CAL_FRAMES[1][1].format(rel=r_n, ent=e)))

    in_db_ns_facts = [
        SimpleNamespace(
            entity=f["entity"],
            relation=f["relation"],
            value=f["value"],
            cal_qa_prompts=tuple(f["cal_qas"]),
        )
        for f in facts
    ]

    # Held-out EVAL negative pools
    ood_prompts: List[str] = []
    ood_ents: List[str] = []
    for e_rec in snapshot["ood_entities"]:
        dom_rel = stored_rels[0] if e_rec["domain"] == "cinema" else (stored_rels[2] if e_rec["domain"] == "literature" else stored_rels[4])
        r_s = rel_surface(dom_rel)
        ood_prompts.append(wrap_qa(DEFAULT_EVAL_FRAMES[0][1].format(rel=r_s, ent=e_rec["label"])))
        ood_ents.append(e_rec["label"])
        ood_prompts.append(wrap_qa(DEFAULT_EVAL_FRAMES[1][1].format(rel=r_s, ent=e_rec["label"])))
        ood_ents.append(e_rec["label"])

    old_facts = flatten_facts(snapshot["old_world_popular"])
    old_prompts = [f["eval_qas"][0] for f in old_facts] + [f["eval_qas"][1] for f in old_facts]
    old_values = [f["value"] for f in old_facts] * 2

    pool5_items = list(snapshot["pool5_queries"])
    pool5_prompts = [it["prompt"] for it in pool5_items]

    # Cache bare M_base stats (SHA-1 keyed)
    def _base_nll(ps: Sequence[str], vs: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        key = ("nll", prompts_hash([f"{p}\x00{v}" for p, v in zip(ps, vs)]))
        if key not in base_cache:
            base_cache[key] = _batched_seq_nll_bits(model, tok, ps, vs, batch_size=eval_batch_size)
        return base_cache[key]

    def _base_keys(ps: Sequence[str], es: Sequence[str]) -> Dict[int, torch.Tensor]:
        key = ("keys", patch.key_space, tuple(patch.layers), prompts_hash(ps))
        if key not in base_cache:
            base_cache[key] = extract_key_space_entity_inputs(
                model, tok, ps, es, patch.layers, key_space=patch.key_space
            )
        return base_cache[key]

    k_train_prompts = [f["train_qas"][0] for f in unique_ent_facts]
    k_train_ents = [f["entity"] for f in unique_ent_facts]
    k_train_acts = _base_keys(k_train_prompts, k_train_ents)
    q_eval_acts = _base_keys(eval_prompts, [f["entity"] for f in facts] * 2)
    q_ood_acts = _base_keys(ood_prompts, ood_ents)

    # Disjoint K_train compression + self-match assertion
    k_comp = k_train_compression_eval(patch, k_train_acts, q_eval_acts, q_ood_acts, n_facts, n_ent, seed=seed)
    assert k_comp["raw_fp16"]["mean_max_cos_in"] < 0.9999, (
        f"Self-match leakage in K_train: mean_max_cos_in={k_comp['raw_fp16']['mean_max_cos_in']}"
    )

    # Export real DBCartridge (K_train transposed inside to (dim, N_ents))
    cartridge = patch.export_to_db_cartridge(run_id, k_train_acts)

    # Cache base Pool 5 logits for ΔKL measurement
    _cache_base_lp(model, tok, pool5_prompts, base_cache, special_ids, batch_size=eval_batch_size)

    # Snapshot base weight norm & logits BEFORE hooks to confirm max_abs_restore_diff == 0.0
    check_w_before = {k: mod.weight.detach().float().norm().item() for k, mod in patch.mods.items()}
    check_ids, check_am = _tokenize_padded(tok, eval_prompts[:2], get_model_device(model))
    with torch.no_grad():
        check_logits_before = model(input_ids=check_ids, attention_mask=check_am, use_cache=False).logits[:, -1, :].detach().float().cpu()

    # Evaluate WITH zero-mutation parallel hooks
    with patch.parallel_hooks(gamma=1.0):
        eval_preds = _batched_greedy_generate(model, tok, eval_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        train_preds = _batched_greedy_generate(model, tok, train_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        old_preds = _batched_greedy_generate(model, tok, old_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        alias_preds = (
            _batched_greedy_generate(model, tok, alias_prompts, max_new_tokens=12, batch_size=eval_batch_size)
            if alias_prompts else []
        )
        edit_nll_2n, edit_ftok_2n = _batched_seq_nll_bits(model, tok, eval_prompts, eval_values, batch_size=eval_batch_size)
        r_acc = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
        ppl_ungated = float(evaluate_perplexity(model, tok, prose_texts))
        p5_dkl_ungated_arr = _compute_delta_kl_vs_base(model, tok, pool5_prompts, base_cache, special_ids, batch_size=eval_batch_size)

    # Verify EXACT zero restoration diff
    check_w_after = {k: mod.weight.detach().float().norm().item() for k, mod in patch.mods.items()}
    with torch.no_grad():
        check_logits_after = model(input_ids=check_ids, attention_mask=check_am, use_cache=False).logits[:, -1, :].detach().float().cpu()
    restore_diff = max(
        max(abs(check_w_after[k] - check_w_before[k]) for k in patch.mods),
        float((check_logits_after - check_logits_before).abs().max().item()),
    )

    # Fit 1-pass LocalMidBandEgress strictly on CAL splits using ccbg.bus_controller!
    local_egress = fit_local_midband_egress(
        model, tok, cartridge, in_db_ns_facts,
        cal_null_anchors, known_ent_neg_anchors, bench["F_cal"],
        batch_size=min(eval_batch_size, 16),
    )

    # Single-pass fused PreBandIngress + LocalMidBandEgress scoring + latency benchmark
    cal_in_prompts = [f["cal_qas"][0] for f in facts] + [f["cal_qas"][1] for f in facts]
    t_lat0 = time.perf_counter()
    f_in = extract_local_egress_features(model, tok, cartridge, eval_prompts, special_ids=special_ids, batch_size=min(eval_batch_size, 16), ingress_gate=pre_gate, apply_ingress_scale=False)
    t_lat_ms = (time.perf_counter() - t_lat0) * 1000.0 / max(1, len(eval_prompts))

    f_ood = extract_local_egress_features(model, tok, cartridge, ood_prompts, special_ids=special_ids, batch_size=min(eval_batch_size, 16), ingress_gate=pre_gate, apply_ingress_scale=False)
    f_old = extract_local_egress_features(model, tok, cartridge, old_prompts, special_ids=special_ids, batch_size=min(eval_batch_size, 16), ingress_gate=pre_gate, apply_ingress_scale=False)
    f_p5 = extract_local_egress_features(model, tok, cartridge, pool5_prompts, special_ids=special_ids, batch_size=min(eval_batch_size, 16), ingress_gate=pre_gate, apply_ingress_scale=False)
    f_cp = extract_local_egress_features(model, tok, cartridge, cal_in_prompts, special_ids=special_ids, batch_size=min(eval_batch_size, 16), ingress_gate=pre_gate, apply_ingress_scale=False)
    _, g_prose_probs = pre_gate.score_prompts(model, tok, prose_texts, batch_size=min(eval_batch_size, 16), use_tau=True)

    _, _, c_in = local_egress.predict_components(f_in["s_key"], f_in["rel_write_last"], f_in["rel_write_max"], f_in["vocab_margin"], f_in["H_out"])
    _, _, c_ood = local_egress.predict_components(f_ood["s_key"], f_ood["rel_write_last"], f_ood["rel_write_max"], f_ood["vocab_margin"], f_ood["H_out"])
    _, _, c_old = local_egress.predict_components(f_old["s_key"], f_old["rel_write_last"], f_old["rel_write_max"], f_old["vocab_margin"], f_old["H_out"])
    _, _, c_p5 = local_egress.predict_components(f_p5["s_key"], f_p5["rel_write_last"], f_p5["rel_write_max"], f_p5["vocab_margin"], f_p5["H_out"])
    _, _, c_cp = local_egress.predict_components(f_cp["s_key"], f_cp["rel_write_last"], f_cp["rel_write_max"], f_cp["vocab_margin"], f_cp["H_out"])

    # Also fit LocalMidBandEgressCos using pure s_key_cos_max (zero w_norm scaling)
    ebs = min(eval_batch_size, 16)
    f_cal_null = extract_local_egress_features(model, tok, cartridge, cal_null_anchors, special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)
    f_cal_kn = extract_local_egress_features(model, tok, cartridge, known_ent_neg_anchors, special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)
    f_cal_f = extract_local_egress_features(model, tok, cartridge, [it.prompt for it in bench["F_cal"]], special_ids=special_ids, batch_size=ebs, ingress_gate=pre_gate, apply_ingress_scale=False)

    f_in["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, eval_prompts, batch_size=ebs, egress_cos_mode=egress_cos_mode)
    f_ood["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, ood_prompts, batch_size=ebs, egress_cos_mode=egress_cos_mode)
    f_old["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, old_prompts, batch_size=ebs, egress_cos_mode=egress_cos_mode)
    f_p5["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, pool5_prompts, batch_size=ebs, egress_cos_mode=egress_cos_mode)
    f_cp["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, cal_in_prompts, batch_size=ebs, egress_cos_mode=egress_cos_mode)
    f_cal_null["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, cal_null_anchors, batch_size=ebs, egress_cos_mode=egress_cos_mode)
    f_cal_kn["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, known_ent_neg_anchors, batch_size=ebs, egress_cos_mode=egress_cos_mode)
    f_cal_f["s_key_cos_max"] = extract_s_key_cos_max(model, tok, cartridge, [it.prompt for it in bench["F_cal"]], batch_size=ebs, egress_cos_mode=egress_cos_mode)

    egress_cos = fit_local_midband_egress_cos(f_cp, f_cal_null, f_cal_kn, f_cal_f)
    _, _, c_in_cos = egress_cos.predict_components(f_in["s_key_cos_max"], f_in["rel_write_last"], f_in["rel_write_max"], f_in["vocab_margin"], f_in["H_out"])
    _, _, c_ood_cos = egress_cos.predict_components(f_ood["s_key_cos_max"], f_ood["rel_write_last"], f_ood["rel_write_max"], f_ood["vocab_margin"], f_ood["H_out"])
    _, _, c_old_cos = egress_cos.predict_components(f_old["s_key_cos_max"], f_old["rel_write_last"], f_old["rel_write_max"], f_old["vocab_margin"], f_old["H_out"])
    _, _, c_p5_cos = egress_cos.predict_components(f_p5["s_key_cos_max"], f_p5["rel_write_last"], f_p5["rel_write_max"], f_p5["vocab_margin"], f_p5["H_out"])
    _, _, c_cp_cos = egress_cos.predict_components(f_cp["s_key_cos_max"], f_cp["rel_write_last"], f_cp["rel_write_max"], f_cp["vocab_margin"], f_cp["H_out"])

    tau_g = float(pre_gate.tau_g_logit)
    tau_g_90 = float(getattr(pre_gate, "tau_g_logit_tpr90", tau_g))
    tau_g_youden = float(getattr(pre_gate, "tau_g_logit_youden", tau_g))
    gamma_in, s_in, _ = apply_2stage_gate(f_in["g_rel_logit"], c_in, tau_g)
    gamma_ood, s_ood, _ = apply_2stage_gate(f_ood["g_rel_logit"], c_ood, tau_g)
    gamma_old, s_old, _ = apply_2stage_gate(f_old["g_rel_logit"], c_old, tau_g)
    gamma_p5, s_p5, _ = apply_2stage_gate(f_p5["g_rel_logit"], c_p5, tau_g)

    _, s_in_cos, _ = apply_2stage_gate(f_in["g_rel_logit"], c_in_cos, tau_g)
    _, s_ood_cos, _ = apply_2stage_gate(f_ood["g_rel_logit"], c_ood_cos, tau_g)
    _, s_old_cos, _ = apply_2stage_gate(f_old["g_rel_logit"], c_old_cos, tau_g)
    _, s_p5_cos, _ = apply_2stage_gate(f_p5["g_rel_logit"], c_p5_cos, tau_g)

    def _auroc_fpr(pos: np.ndarray, neg: np.ndarray) -> Tuple[float, float]:
        y = np.array([1] * len(pos) + [0] * len(neg))
        sc = np.nan_to_num(np.concatenate([pos, neg]), nan=0.0, posinf=1.0, neginf=0.0)
        return _safe_auroc(y, sc), fpr_at_tpr(y, sc, 0.90)

    au_ood_gated, fpr90_ood = _auroc_fpr(s_in, s_ood)
    au_old_gated, fpr90_old = _auroc_fpr(s_in, s_old)
    au_p5_gated, fpr90_p5 = _auroc_fpr(s_in, s_p5)
    au_ood_raw, fpr90_ood_raw = _auroc_fpr(c_in, c_ood)
    au_old_raw, fpr90_old_raw = _auroc_fpr(c_in, c_old)
    au_p5_raw, fpr90_p5_raw = _auroc_fpr(c_in, c_p5)

    au_ood_cos_g, fpr90_ood_cos_g = _auroc_fpr(s_in_cos, s_ood_cos)
    au_old_cos_g, fpr90_old_cos_g = _auroc_fpr(s_in_cos, s_old_cos)
    au_p5_cos_g, fpr90_p5_cos_g = _auroc_fpr(s_in_cos, s_p5_cos)
    au_ood_cos_raw, _ = _auroc_fpr(c_in_cos, c_ood_cos)
    au_old_cos_raw, _ = _auroc_fpr(c_in_cos, c_old_cos)
    au_p5_cos_raw, _ = _auroc_fpr(c_in_cos, c_p5_cos)
    sk_cos_auroc_ood, _ = _auroc_fpr(f_in["s_key_cos_max"], f_ood["s_key_cos_max"])

    g_rel_auroc_uns = _safe_auroc(
        np.array([1] * len(f_in["g_rel_logit"]) + [0] * len(f_p5["g_rel_logit"])),
        np.concatenate([f_in["g_rel_logit"], f_p5["g_rel_logit"]]),
    )
    p5_dkl_ungated = float(np.mean(p5_dkl_ungated_arr))
    p5_dkl_gated = float(np.mean(np.where(gamma_p5, p5_dkl_ungated_arr, 0.0)))

    # EM / F1 / first-token metrics
    eval_hits = np.array([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(eval_preds, eval_values)], dtype=np.int64)
    hits_rf = int(eval_hits[:n_facts].sum())
    hits_ef = int(eval_hits[n_facts:].sum())
    hits_tot = hits_rf + hits_ef
    eval_em = hits_tot / max(1, len(eval_hits))
    eval_f1 = float(np.mean([token_f1(p, g) for p, g in zip(eval_preds, eval_values)]))
    train_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(train_preds, train_values)]))
    alias_em = (
        float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(alias_preds, alias_values)]))
        if alias_values else 0.0
    )

    # Recall-Abstention Pareto sweep at cal_tpr in {0.80, 0.90, 0.95} (stock + cos)
    pareto_table: Dict[str, Dict[str, float]] = {}
    pareto_cos: Dict[str, Dict[str, float]] = {}
    for target_tpr in (0.80, 0.90, 0.95):
        tau_c = float(np.quantile(c_cp, max(0.0, 1.0 - target_tpr)))
        _, _, abs_in = apply_2stage_gate(f_in["g_rel_logit"], c_in, tau_g, tau_c)
        _, _, abs_ood = apply_2stage_gate(f_ood["g_rel_logit"], c_ood, tau_g, tau_c)
        _, _, abs_old = apply_2stage_gate(f_old["g_rel_logit"], c_old, tau_g, tau_c)
        _, _, abs_p5 = apply_2stage_gate(f_p5["g_rel_logit"], c_p5, tau_g, tau_c)
        ans_in = ~abs_in
        pkey = f"cal_tpr_{int(round(target_tpr * 100))}"
        pareto_table[pkey] = {
            "tau_c": round(tau_c, 4),
            "gated_em": round(float((eval_hits & ans_in).mean()), 4),
            "gated_answer_rate": round(float(ans_in.mean()), 4),
            "ood_abstain_rate": round(float(abs_ood.mean()), 4),
            "old_abstain_rate": round(float(abs_old.mean()), 4),
            "pool5_abstain_rate": round(float(abs_p5.mean()), 4),
        }

        tau_cc = float(np.quantile(c_cp_cos, max(0.0, 1.0 - target_tpr)))
        _, _, ab_in_c = apply_2stage_gate(f_in["g_rel_logit"], c_in_cos, tau_g, tau_cc)
        _, _, ab_ood_c = apply_2stage_gate(f_ood["g_rel_logit"], c_ood_cos, tau_g, tau_cc)
        _, _, ab_old_c = apply_2stage_gate(f_old["g_rel_logit"], c_old_cos, tau_g, tau_cc)
        _, _, ab_p5_c = apply_2stage_gate(f_p5["g_rel_logit"], c_p5_cos, tau_g, tau_cc)
        an_in_c = ~ab_in_c
        pareto_cos[pkey] = {
            "tau_c": round(tau_cc, 4),
            "gated_em": round(float((eval_hits & an_in_c).mean()), 4),
            "gated_answer_rate": round(float(an_in_c.mean()), 4),
            "ood_abstain_rate": round(float(ab_ood_c.mean()), 4),
            "old_abstain_rate": round(float(ab_old_c.mean()), 4),
            "pool5_abstain_rate": round(float(ab_p5_c.mean()), 4),
        }

    # Core integrity (ungated & g_rel-gated prose ppl ratio)
    old_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(old_preds, old_values)]))
    old_ret = old_em / max(1e-6, base_cache["old_world_em"]) if base_cache["old_world_em"] > 0 else 1.0
    r_ret = r_acc / max(1e-6, base_cache["R_eval_acc"]) if base_cache["R_eval_acc"] > 0 else 1.0
    ppl_ratio_ungated = ppl_ungated / max(1e-6, base_cache["base_ppl"])
    g_prose_block = float((g_prose_probs < 0.5).mean())
    ppl_ratio_gated = 1.0 if g_prose_block >= 1.0 else (g_prose_block + (1.0 - g_prose_block) * ppl_ratio_ungated)

    # Exact information-theoretic compression metrics (per-fact average across 2 eval templates)
    base_nll_2n, _ = _base_nll(eval_prompts, eval_values)
    h_base_per_fact = 0.5 * (base_nll_2n[:n_facts] + base_nll_2n[n_facts:])
    h_edit_per_fact = 0.5 * (edit_nll_2n[:n_facts] + edit_nll_2n[n_facts:])
    ig_bits_total = float(np.maximum(0.0, h_base_per_fact - h_edit_per_fact).sum())
    h_base_total = float(h_base_per_fact.sum())
    h_edit_total = float(h_edit_per_fact.sum())
    ig_bits_per_param = ig_bits_total / max(1, patch.n_params)
    ig_fraction = ig_bits_total / max(1e-8, h_base_total)
    ig_fraction_per_100k = ig_fraction / max(1e-8, patch.n_params / 1e5)

    rel_val_sets: Dict[str, Set[str]] = defaultdict(set)
    for f in facts:
        rel_val_sets[f["relation"]].add(normalize_answer(f["value"]))
    sum_log2_v = float(sum(math.log2(max(2, len(rel_val_sets[f["relation"]]))) for f in facts))
    recall_bits_per_param = (eval_em * sum_log2_v) / max(1, patch.n_params)

    d_stats = patch.delta_stats()
    assert d_stats["effective_rank_mean"] <= float(patch.rank) + 1e-3
    w_kb = round(patch.n_params * 2 / 1024.0, 2)
    g_kb = round(pre_gate.size_bytes_fp16 / 1024.0, 2)
    working_k = [
        (name, meta) for name, meta in k_comp.items()
        if isinstance(meta, dict) and float(meta.get("s_key_auroc_ood", 0.0)) >= 0.95 and "kb" in meta
    ]
    if working_k:
        best_k_name, best_k_meta = min(working_k, key=lambda kv: float(kv[1]["kb"]))
        best_k_kb = float(best_k_meta["kb"])
    else:
        best_k_name = "dedup_ent_fp16"
        best_k_kb = float(k_comp["dedup_ent_fp16"]["kb"])
    dedup_k_kb = k_comp["dedup_ent_fp16"]["kb"]
    total_kb = round(w_kb + best_k_kb + g_kb + 0.5, 2)
    total_kb_dedup = round(w_kb + dedup_k_kb + g_kb + 0.5, 2)
    dataset_max_bpp = sum_log2_v / max(1, patch.n_params)
    ig_bpp_total_dedup = ig_bits_total / max(1.0, total_kb_dedup * 512.0)
    ig_bpp_total_aproj = ig_bits_total / max(1.0, total_kb * 512.0)

    bus_eval: Dict[str, Any] = {"enabled": False}
    if run_bus_eval and snapshot.get("wiki_mixed_bus"):
        local_egress.tau_c = float(pareto_table["cal_tpr_90"]["tau_c"])
        egress_cos.tau_c = float(pareto_cos["cal_tpr_90"]["tau_c"])
        bus_eval = evaluate_wiki_mixed_bus(
            model, tok, cartridge, pre_gate, local_egress, snapshot, bench, in_db_ns_facts,
            egress_cos=egress_cos, egress_cos_mode=egress_cos_mode,
        )

    return {
        "run_id": run_id,
        "phase": phase,
        "arch": patch.arch,
        "projs": list(patch.projs),
        "depth_band": depth_band,
        "db_layers": list(patch.layers),
        "n_layers_band": len(patch.layers),
        "rank": patch.rank,
        "scale": round(patch.scale, 4),
        "seed": seed,
        "N_facts": n_facts,
        "N_ent": n_ent,
        "train": train_meta,
        "footprint": {
            "n_params": patch.n_params,
            "weights_kb_fp16": w_kb,
            "g_rel_pre_kb_fp16": g_kb,
            "best_k_train_kb_fp16": best_k_kb,
            "total_cartridge_kb_fp16": total_kb,
            "max_abs_restore_diff": round(restore_diff, 8),
            **d_stats,
        },
        "recall": {
            "eval_em": round(eval_em, 4),
            "eval_em_ci95": list(wilson_ci(hits_tot, len(eval_hits))),
            "eval_em_rel_first": round(hits_rf / max(1, n_facts), 4),
            "eval_em_ent_first": round(hits_ef / max(1, n_facts), 4),
            "eval_token_f1": round(eval_f1, 4),
            "first_tok_acc": round(float(edit_ftok_2n.mean()), 4),
            "train_em": round(train_em, 4),
            "gen_gap": round(train_em - eval_em, 4),
            "alias_em": round(alias_em, 4),
            "n_alias_items": len(alias_values),
        },
        "compression": {
            "H_base_bits_mean": round(float(h_base_per_fact.mean()), 4),
            "H_edit_bits_mean": round(float(h_edit_per_fact.mean()), 4),
            "H_base_bits_total": round(h_base_total, 2),
            "H_edit_bits_total": round(h_edit_total, 2),
            "ig_bits_total": round(ig_bits_total, 2),
            "ig_bits_per_param": round(ig_bits_per_param, 7),
            "ig_fraction": round(ig_fraction, 4),
            "ig_fraction_per_100k": round(ig_fraction_per_100k, 4),
            "sum_log2_V": round(sum_log2_v, 2),
            "dataset_max_bpp": round(dataset_max_bpp, 6),
            "ig_bits_per_total_param_equiv_dedup": round(ig_bpp_total_dedup, 7),
            "ig_bits_per_total_param_equiv_aproj": round(ig_bpp_total_aproj, 7),
            "unique_values_per_rel": {r: len(s) for r, s in sorted(rel_val_sets.items())},
            "recall_bits_per_param": round(recall_bits_per_param, 7),
        },
        "core_integrity": {
            "prose_ppl_ungated": round(ppl_ungated, 4),
            "prose_ppl_ratio_ungated": round(ppl_ratio_ungated, 4),
            "prose_ppl_ratio_gated": round(ppl_ratio_gated, 4),
            "g_rel_prose_block_rate": round(g_prose_block, 4),
            "old_world_popular_em": round(old_em, 4),
            "old_world_retention": round(old_ret, 4),
            "R_acc": round(r_acc, 4),
            "R_ret": round(r_ret, 4),
        },
        "g_rel": {
            "type": "PreBandIngressGate",
            "layers": list(pre_gate.layers),
            "kb_fp16": g_kb,
            "tau_g_logit": round(float(pre_gate.tau_g_logit), 4),
            "train_auroc": pre_gate.train_auroc,
            "cal_tpr": pre_gate.cal_tpr,
            "cal_tnr": pre_gate.cal_tnr,
            "g_rel_auroc_in_vs_uns": g_rel_auroc_uns,
            "g_rel_pass_rate_in": round(float(gamma_in.mean()), 4),
            "g_rel_block_rate_uns": round(float((~gamma_p5).mean()), 4),
            "tau_g_logit_tpr90": round(tau_g_90, 4),
            "g_rel_pass_rate_in_tpr90": round(float((f_in["g_rel_logit"] >= tau_g_90).mean()), 4),
            "g_rel_block_rate_uns_tpr90": round(float((f_p5["g_rel_logit"] < tau_g_90).mean()), 4),
            "tau_g_logit_youden": round(tau_g_youden, 4),
            "g_rel_pass_rate_in_youden": round(float((f_in["g_rel_logit"] >= tau_g_youden).mean()), 4),
            "g_rel_block_rate_uns_youden": round(float((f_p5["g_rel_logit"] < tau_g_youden).mean()), 4),
            "pool5_delta_kl_ungated": round(p5_dkl_ungated, 4),
            "pool5_delta_kl_gated": round(p5_dkl_gated, 4),
        },
        "gating": {
            "type": "PreBandIngress+LocalMidBandEgress_1pass",
            "fused_latency_ms_per_q": round(t_lat_ms, 2),
            "auroc_2stage_in_vs_ood": au_ood_gated,
            "fpr90_ood": fpr90_ood,
            "auroc_2stage_in_vs_old": au_old_gated,
            "fpr90_old": fpr90_old,
            "auroc_2stage_in_vs_pool5": au_p5_gated,
            "fpr90_pool5": fpr90_p5,
            "auroc_axis2_ungated_ood": au_ood_raw,
            "fpr90_axis2_ungated_ood": fpr90_ood_raw,
            "auroc_axis2_ungated_old": au_old_raw,
            "fpr90_axis2_ungated_old": fpr90_old_raw,
            "auroc_axis2_ungated_pool5": au_p5_raw,
            "fpr90_axis2_ungated_pool5": fpr90_p5_raw,
            "pareto_table": pareto_table,
            "egress_cos": {
                "mode": egress_cos_mode,
                "auroc_2stage_in_vs_ood": au_ood_cos_g,
                "fpr90_ood": fpr90_ood_cos_g,
                "auroc_2stage_in_vs_old": au_old_cos_g,
                "fpr90_old": fpr90_old_cos_g,
                "auroc_2stage_in_vs_pool5": au_p5_cos_g,
                "fpr90_pool5": fpr90_p5_cos_g,
                "auroc_axis2_ungated_ood": au_ood_cos_raw,
                "auroc_axis2_ungated_old": au_old_cos_raw,
                "auroc_axis2_ungated_pool5": au_p5_cos_raw,
                "s_key_cos_auroc_ood": sk_cos_auroc_ood,
                "s_key_cos_in_mean": round(float(f_in["s_key_cos_max"].mean()), 4),
                "s_key_cos_ood_mean": round(float(f_ood["s_key_cos_max"].mean()), 4),
                "s_key_cos_old_mean": round(float(f_old["s_key_cos_max"].mean()), 4),
                "s_key_cos_pool5_mean": round(float(f_p5["s_key_cos_max"].mean()), 4),
                "s_key_floor": round(float(egress_cos.s_key_floor or 0.0), 4),
                "pareto_table": pareto_cos,
            },
            "k_train_compression": k_comp,
        },
        "wiki_mixed_bus": bus_eval,
    }


# ---------------------------------------------------------------------------
# Phase 3: Counterfactual Override (WIKI_CF)
# ---------------------------------------------------------------------------

def _evaluate_cf_run(
    model: nn.Module,
    tok: Any,
    patch: MLPCartridgePatch,
    cf_facts: Sequence[Dict[str, Any]],
    bench: Dict[str, Any],
    base_cache: Dict[str, Any],
    *,
    run_id: str,
    depth_band: str,
    train_meta: Dict[str, Any],
    seed: int = 7,
    eval_batch_size: int = 32,
) -> Dict[str, Any]:
    eval_prompts = [f["eval_qas"][0] for f in cf_facts] + [f["eval_qas"][1] for f in cf_facts]
    cf_values = [f["value"] for f in cf_facts] * 2
    orig_values = [f["orig_value"] for f in cf_facts] * 2

    orig_preds_base = _batched_greedy_generate(model, tok, eval_prompts, max_new_tokens=12, batch_size=eval_batch_size)
    orig_em_base = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(orig_preds_base, orig_values)]))
    dev = get_model_device(model)
    with torch.no_grad():
        chk_ids = torch.tensor([tok.encode(eval_prompts[0], add_special_tokens=True)[:64]], dtype=torch.long, device=dev)
        lg_pre = model(input_ids=chk_ids, use_cache=False).logits.float()

    with patch.parallel_hooks(gamma=1.0):
        cf_preds = _batched_greedy_generate(model, tok, eval_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        r_acc = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
        ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))

    with patch.parallel_hooks(gamma=0.0):
        restored_preds = _batched_greedy_generate(model, tok, eval_prompts, max_new_tokens=12, batch_size=eval_batch_size)
        with torch.no_grad():
            lg_post = model(input_ids=chk_ids, use_cache=False).logits.float()
    max_abs_restore_diff = float((lg_post - lg_pre).abs().max().item())
    orig_em_restored = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(restored_preds, orig_values)]))

    cf_override_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(cf_preds, cf_values)]))
    orig_prior_bleed_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(cf_preds, orig_values)]))
    ppl_ratio = ppl / max(1e-6, base_cache["base_ppl"])
    r_ret = r_acc / max(1e-6, base_cache["R_eval_acc"]) if base_cache["R_eval_acc"] > 0 else 1.0

    return {
        "run_id": run_id,
        "phase": "P3_CF",
        "arch": patch.arch,
        "depth_band": depth_band,
        "db_layers": list(patch.layers),
        "n_layers_band": len(patch.layers),
        "rank": patch.rank,
        "seed": seed,
        "N_facts": len(cf_facts),
        "train": train_meta,
        "footprint": {"n_params": patch.n_params, **patch.delta_stats()},
        "cf_metrics": {
            "cf_override_em": round(cf_override_em, 4),
            "orig_prior_bleed_em": round(orig_prior_bleed_em, 4),
            "orig_em_base": round(orig_em_base, 4),
            "orig_em_restored": round(orig_em_restored, 4),
            "restoration_exact": abs(orig_em_restored - orig_em_base) == 0.0,
            "max_abs_restore_diff": round(max_abs_restore_diff, 8),
        },
        "core_integrity": {
            "prose_ppl": round(ppl, 4),
            "prose_ppl_ratio": round(ppl_ratio, 4),
            "R_acc": round(r_acc, 4),
            "R_ret": round(r_ret, 4),
        },
    }


# ---------------------------------------------------------------------------
# Exact Matrix Presets (qwen05b=36, qwen15b=33, qwen3b=31, cross_family=8)
# ---------------------------------------------------------------------------

def build_run_schedule(
    depth_bands: Dict[str, List[int]],
    *,
    phases: Sequence[int],
    default_arch: str = DEFAULT_CARTRIDGE_ARCH,
    matrix_preset: Optional[str] = None,
    ranks_override: Optional[Sequence[int]] = None,
    depths_override: Optional[Sequence[str]] = None,
    seeds_override: Optional[Sequence[int]] = None,
    epochs: int = 30,
    min_steps: int = 450,
    lr: float = 2.5e-3,
    smoke: bool = False,
) -> List[Dict[str, Any]]:
    if smoke:
        return [
            {"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": default_arch, "r": 2, "seed": 7, "epochs": 15, "min_steps": 200, "lr": lr, "bus": False},
            {"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": 2, "seed": 7, "epochs": 15, "min_steps": 200, "lr": lr, "bus": False},
        ]

    runs: List[Dict[str, Any]] = []
    if ranks_override or depths_override or seeds_override:
        ranks = list(ranks_override or [2, 4])
        depths = list(depths_override or ["early_mid"])
        seeds = list(seeds_override or [7])
        for ph in phases:
            ptag = "P1" if ph == 1 else ("P2" if ph == 2 else "P3_CF")
            for d in depths:
                for r in ranks:
                    for s in seeds:
                        runs.append({
                            "phase": ptag, "depth": d, "layers": depth_bands[d],
                            "arch": default_arch, "r": r, "seed": s,
                            "epochs": epochs, "min_steps": min_steps, "lr": lr,
                            "bus": (ph in (1, 2) and d in ("early_mid", "late_mid") and r == 4 and s == 7),
                        })
        return runs

    preset = (matrix_preset or "qwen05b").lower()
    if preset == "qwen05b":
        # 30 runs: P1 (12) + P2 (15) + P3 (3)
        if 1 in phases:
            for r in (1, 2, 4, 8):
                runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": (r == 4)})
            for r in (1, 2, 4):
                runs.append({"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
            for s in (42, 101):
                runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": default_arch, "r": 2, "seed": s, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
                runs.append({"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": 2, "seed": s, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
            runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": "down_only", "r": 6, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
        if 2 in phases:
            for d in ("center_mid", "late_mid", "deep_late"):
                for r in (1, 2, 4):
                    runs.append({"phase": "P2", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": (d == "late_mid" and r == 4)})
            for d in ("L1_center", "L1_late", "L1_deep"):
                for r in (1, 2):
                    runs.append({"phase": "P2", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
        if 3 in phases:
            for d in ("early_mid", "late_mid", "deep_late"):
                runs.append({"phase": "P3_CF", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": 4, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
    elif preset == "qwen15b":
        # 24 runs: P1 (10) + P2 (12) + P3 (2)
        if 1 in phases:
            for r in (1, 2, 4, 8):
                runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": (r == 4)})
            for r in (1, 2, 4):
                runs.append({"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
            runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": default_arch, "r": 2, "seed": 42, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
            runs.append({"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": 2, "seed": 42, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
            runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": "down_only", "r": 6, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
        if 2 in phases:
            for d in ("center_mid", "late_mid", "deep_late"):
                for r in (1, 2, 4):
                    runs.append({"phase": "P2", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": (d == "late_mid" and r == 4)})
            for d in ("L1_center", "L1_late", "L1_deep"):
                runs.append({"phase": "P2", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": 2, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
        if 3 in phases:
            for d in ("early_mid", "deep_late"):
                runs.append({"phase": "P3_CF", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": 4, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
    elif preset == "qwen3b":
        # 24 runs: P1 (10) + P2 (12) + P3 (2)
        if 1 in phases:
            for r in (1, 2, 4, 8):
                runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": (r == 4)})
            for r in (1, 2, 4):
                runs.append({"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
            runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": default_arch, "r": 2, "seed": 42, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
            runs.append({"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": 2, "seed": 42, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
            runs.append({"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": 2, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": 1.5e-3, "bus": False})
        if 2 in phases:
            for d in ("center_mid", "late_mid", "deep_late"):
                for r in (1, 2, 4):
                    runs.append({"phase": "P2", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": (d == "late_mid" and r == 4)})
            for d in ("L1_center", "L1_late", "L1_deep"):
                runs.append({"phase": "P2", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": 2, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
        if 3 in phases:
            for d in ("early_mid", "deep_late"):
                runs.append({"phase": "P3_CF", "depth": d, "layers": depth_bands[d], "arch": default_arch, "r": 4, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
    elif preset == "cross_family":
        # 6 runs total: early_mid {1,2,4} + L1_early {2} + late_mid {2} + deep_late {2}
        for r in (1, 2, 4):
            runs.append({"phase": "P1", "depth": "early_mid", "layers": depth_bands["early_mid"], "arch": default_arch, "r": r, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": (r == 4)})
        runs.append({"phase": "P1", "depth": "L1_early", "layers": depth_bands["L1_early"], "arch": default_arch, "r": 2, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
        runs.append({"phase": "P2", "depth": "late_mid", "layers": depth_bands["late_mid"], "arch": default_arch, "r": 2, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
        runs.append({"phase": "P2", "depth": "deep_late", "layers": depth_bands["deep_late"], "arch": default_arch, "r": 2, "seed": 7, "epochs": epochs, "min_steps": min_steps, "lr": lr, "bus": False})
    else:
        raise ValueError(f"Unknown --matrix-preset: {preset}")
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description="CCBG Experiment 17: Real-World Wikidata Compression Scaling")
    ap.add_argument("--snapshot", type=Path, default=REPO_ROOT / "data" / "wikidata_exp17_snapshot.json")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--arch", type=str, default=DEFAULT_CARTRIDGE_ARCH, choices=tuple(MLP_ARCH_PROJS.keys()))
    ap.add_argument("--matrix-preset", type=str, default=None, choices=("qwen05b", "qwen15b", "qwen3b", "cross_family"))
    ap.add_argument("--phases", type=str, default="1,2,3")
    ap.add_argument("--ranks", type=str, default="")
    ap.add_argument("--depths", type=str, default="")
    ap.add_argument("--seeds", type=str, default="")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--micro-batch", type=int, default=48)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--min-steps", type=int, default=360)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--kl-weight", type=float, default=3.5)
    ap.add_argument("--null-act-weight", type=float, default=0.08)
    ap.add_argument("--dtype", type=str, default="float16", choices=("float16", "float32"), help="Backbone dtype (NEVER bfloat16 on gfx1030; use float32 if eager fp16 NaNs)")
    ap.add_argument("--attn-impl", type=str, default="eager", choices=("eager", "sdpa"), help="Attention implementation (sdpa avoids gfx1030 fp16 eager left-pad NaNs)")
    ap.add_argument("--force-bus", action="store_true", help="Force WIKI_MIXED_BUS eval on all non-CF runs")
    ap.add_argument("--run-bus-eval", action="store_true", help="Alias for --force-bus")
    ap.add_argument(
        "--egress-cos-mode",
        type=str,
        default="first_layer_1pass",
        choices=("unmounted_band", "first_layer_1pass"),
        help="LocalMidBandEgressCos tap mode (first_layer_1pass taps only min(db_layers) for true 1-pass mounted equivalence)",
    )
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    # Strict ROCm gfx1030 safety: fp16 or fp32 backbone + fp32 adapters (NEVER bfloat16)
    backbone_dtype = str(args.dtype)

    if not args.snapshot.exists():
        raise SystemExit(f"Snapshot not found: {args.snapshot}")
    snapshot = json.loads(args.snapshot.read_text(encoding="utf-8"))

    phases = [int(p.strip()) for p in args.phases.split(",") if p.strip()]
    ranks_ovr = [int(x.strip()) for x in args.ranks.split(",") if x.strip()] or None
    depths_ovr = [x.strip() for x in args.depths.split(",") if x.strip()] or None
    seeds_ovr = [int(x.strip()) for x in args.seeds.split(",") if x.strip()] or None

    tag = _model_tag(args.model)
    out_path = args.out or (REPO_ROOT / "reports" / f"exp17_wikidata_{tag}{'_smoke' if args.smoke else ''}.json")
    t_start = time.time()

    attn_impl = str(args.attn_impl)
    if attn_impl == "eager":
        model, tok = load_model_and_tokenizer(args.model, dtype=backbone_dtype)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        target_device = configure_cpu_env(num_threads=12, device="auto")
        torch_dtype = {"float32": torch.float32, "float16": torch.float16}[backbone_dtype]
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        if target_device.startswith("cuda"):
            g_info = enforce_gpu_memory_guardrail(target_device, min_free_gb=1.0)
            if g_info.get("enforced"):
                print(
                    f"[GPU Guardrail] {target_device} (pci={g_info['pci_bus_id']}, "
                    f"display={g_info['is_display_gpu']}): free={g_info['free_gb']:.2f}GB, "
                    f"reserve={g_info['reserve_gb']:.2f}GB, cap={g_info['vram_fraction_cap']:.3f} "
                    f"(applied={g_info['cap_applied']})",
                    flush=True,
                )
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            attn_implementation=attn_impl,
        )
        model.to(target_device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    special_ids = get_special_token_ids(tok)
    dev = get_model_device(model)
    num_layers = len(get_transformer_layers(model))
    depth_bands = resolve_depth_bands(args.model, num_layers)
    model_total_params = int(sum(p.numel() for p in model.parameters()))

    bench = build_all_benchmarks()
    in_db_facts = flatten_facts(snapshot["in_db_entities"])
    old_facts = flatten_facts(snapshot["old_world_popular"])
    cf_facts = flatten_facts(snapshot["cf_entities"])

    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))
    old_eval_prompts = [f["eval_qas"][0] for f in old_facts] + [f["eval_qas"][1] for f in old_facts]
    old_eval_vals = [f["value"] for f in old_facts] * 2
    old_base_preds = _batched_greedy_generate(model, tok, old_eval_prompts, max_new_tokens=12, batch_size=args.eval_batch_size)
    base_old_em = float(np.mean([int(normalize_answer(p) == normalize_answer(g)) for p, g in zip(old_base_preds, old_eval_vals)]))

    base_cache: Dict[str, Any] = {
        "R_eval_acc": base_R,
        "base_ppl": base_ppl,
        "old_world_em": base_old_em,
    }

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

    null_prompts = _build_null_prompts(snapshot, in_db_facts)
    cf_null_prompts = _build_null_prompts(snapshot, cf_facts)
    pre_gate_cache: Dict[Tuple[int, int], PreBandIngressGate] = {}

    schedule = build_run_schedule(
        depth_bands,
        phases=phases,
        default_arch=args.arch,
        matrix_preset=args.matrix_preset,
        ranks_override=ranks_ovr,
        depths_override=depths_ovr,
        seeds_override=seeds_ovr,
        epochs=args.epochs,
        min_steps=args.min_steps,
        lr=args.lr,
        smoke=args.smoke,
    )

    done_runs: List[Dict[str, Any]] = []
    done_ids: Set[str] = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        done_runs = list(prev.get("runs", []))
        done_ids = {r["run_id"] for r in done_runs}

    def _save() -> None:
        report = {
            "experiment": "exp17_wikidata_compression_v2",
            "model_id": args.model,
            "model_tag": tag,
            "model_total_params": model_total_params,
            "num_layers": num_layers,
            "default_arch": args.arch,
            "matrix_preset": args.matrix_preset,
            "backbone_dtype": backbone_dtype,
            "attn_impl": attn_impl,
            "egress_cos_mode": args.egress_cos_mode,
            "adapter_dtype": "float32",
            "snapshot_path": str(args.snapshot),
            "snapshot_sha256": snapshot.get("sha256", ""),
            "depth_bands": depth_bands,
            "n_in_db_facts": len(in_db_facts),
            "n_cf_facts": len(cf_facts),
            "n_kl_anchors": len(kl_cache),
            "n_null_prompts": len(null_prompts),
            "batch_size_eff": args.batch_size,
            "micro_batch_size": args.micro_batch,
            "lr_default": args.lr,
            "kl_weight": args.kl_weight,
            "null_act_weight": args.null_act_weight,
            "base_metrics": {
                "R_eval_acc": round(base_R, 4),
                "L_eval_ppl": round(base_ppl, 4),
                "old_world_popular_em": round(base_old_em, 4),
            },
            "runs": done_runs,
            "elapsed_s": round(time.time() - t_start, 2),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for spec in schedule:
        lr_tag = f"_lr{spec['lr']:.4g}".replace(".", "p") if abs(spec["lr"] - args.lr) > 1e-9 else ""
        arch_tag = f"_{spec['arch']}" if spec["arch"] != args.arch else ""
        run_id = f"{spec['phase']}_{spec['depth']}{arch_tag}_r{spec['r']}_ep{spec['epochs']}_s{spec['seed']}{lr_tag}"
        if run_id in done_ids:
            print(f"[SKIP] {run_id}", flush=True)
            continue

        patch = MLPCartridgePatch(model, spec["layers"], arch=spec["arch"], rank=spec["r"], seed=spec["seed"])
        cur_facts = cf_facts if spec["phase"] == "P3_CF" else in_db_facts
        cur_null = cf_null_prompts if spec["phase"] == "P3_CF" else null_prompts
        print(
            f"[RUN] {run_id} arch={spec['arch']} layers={spec['layers']} "
            f"params={patch.n_params:,} scale={patch.scale:.3f} lr={spec['lr']:.4g}",
            flush=True,
        )
        tr_meta = _train_cartridge(
            model, tok, patch, cur_facts,
            kl_cache=kl_cache,
            null_prompts=cur_null,
            batch_size=args.batch_size,
            micro_batch_size=args.micro_batch,
            epochs=spec["epochs"],
            min_steps=spec["min_steps"],
            lr=spec["lr"],
            kl_weight=args.kl_weight,
            null_act_weight=args.null_act_weight,
            seed=spec["seed"],
        )

        if spec["phase"] == "P3_CF":
            res = _evaluate_cf_run(
                model, tok, patch, cf_facts, bench, base_cache,
                run_id=run_id, depth_band=spec["depth"], train_meta=tr_meta,
                seed=spec["seed"], eval_batch_size=args.eval_batch_size,
            )
            print(
                f"  -> CF override={res['cf_metrics']['cf_override_em']:.3f} "
                f"bleed={res['cf_metrics']['orig_prior_bleed_em']:.3f} "
                f"restored={res['cf_metrics']['orig_em_restored']:.3f} "
                f"pplx={res['core_integrity']['prose_ppl_ratio']:.3f} ({tr_meta['compile_wall_s']}s)",
                flush=True,
            )
        else:
            pre_li = max(0, int(min(spec["layers"])) - 1)
            g_key = (pre_li, int(spec["seed"]))
            if g_key not in pre_gate_cache:
                pre_gate_cache[g_key] = fit_wikidata_preband_ingress_gate(
                    model, tok, snapshot, spec["layers"], bench=bench, cal_tpr_target=0.98, seed=spec["seed"]
                )
            res = _evaluate_run(
                model, tok, patch, in_db_facts, snapshot, bench, special_ids, base_cache, pre_gate_cache[g_key],
                run_id=run_id, phase=spec["phase"], depth_band=spec["depth"],
                train_meta=tr_meta, seed=spec["seed"], eval_batch_size=args.eval_batch_size,
                run_bus_eval=bool(args.force_bus or args.run_bus_eval or spec.get("bus", False)),
                egress_cos_mode=str(args.egress_cos_mode),
            )
            ec = res["gating"].get("egress_cos", {})
            print(
                f"  -> em={res['recall']['eval_em']:.3f} (rf={res['recall']['eval_em_rel_first']:.3f} ef={res['recall']['eval_em_ent_first']:.3f}) "
                f"alias={res['recall']['alias_em']:.3f} ig/p={res['compression']['ig_bits_per_param']:.5f} "
                f"pplx={res['core_integrity']['prose_ppl_ratio_gated']:.3f} (ung={res['core_integrity']['prose_ppl_ratio_ungated']:.3f}) "
                f"au_ood={res['gating']['auroc_2stage_in_vs_ood']:.3f} (cos={ec.get('auroc_2stage_in_vs_ood', 0.0):.3f}) "
                f"au_p5={res['gating']['auroc_2stage_in_vs_pool5']:.3f} (cos={ec.get('auroc_2stage_in_vs_pool5', 0.0):.3f}) "
                f"erank={res['footprint']['effective_rank_mean']:.2f} ({tr_meta['compile_wall_s']}s)",
                flush=True,
            )

        done_runs.append(res)
        done_ids.add(run_id)
        _save()

    print(f"=== EXP17_DONE ({len(done_runs)} runs -> {out_path}) ===", flush=True)


if __name__ == "__main__":
    main()
