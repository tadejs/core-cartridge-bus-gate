"""Reformulated CCBG Memory-Bus & Transparent Non-Terminating Abstention Controller.

Conceptual Reformulation (Scoped Memory-Bus / Cache-Controller):
  - Core (Frozen Transformer): Owns the entire conversation end-to-end (User <-> Core <-> User)
    and is NEVER terminated by the Gate on a missing fact.
  - Bus (MemoryBus): Bidirectional memory channel attached alongside the Core, carrying read
    requests out and typed `BusReadResult(status="HIT" | "MISS" | "BYPASS", ...)` back in.
  - Ingress (g_rel / Address Decoder): Strictly causal pre-band linear chip-select reading
    h_{l_pre} before L_bind (with optional dual-tap [h_{l_pre}; h_{l_mid}] ablation mode).
    Off-schema traffic stays at gamma = 0, Delta-KL = 0.
  - Egress (Verify / Read-Validity Check): Validates Cartridge provenance before committing a
    read to the Core's stream. On MISS, returns a non-fatal epistemic signal (gamma <- 0 +
    typed MISS reason) instead of aborting the turn.

Supports five runtime modes through `run_transparent_turn()`:
  1. "baseline_hard_abort"   : Legacy single-turn wrapper that aborts the turn on first MISS.
  2. "option_a_bus_hit_miss" : Scoped Bus HIT/MISS/BYPASS grounding block + gamma=0 Core turn.
  3. "option_b_soft_fallback": Additive overlay (gamma <- 0 on MISS, bare Core answers freely).
  4. "option_c_internal_steer": Fully in-model 1-pass PreBandIngress + LocalMidBandEgress +
                                clause-scoped abstention steering vector (v_abstain).
  5. "option_d_hybrid_trap"  : Per-token PreBandIngress + Egress (local_1pass or
                                counterfactual_2pass) + non-fatal inline Cache-Miss Trap.
"""
from __future__ import annotations

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .benchmarks import wrap_qa
from .env import get_model_device, get_transformer_layers
from .operators import DBCartridge, transplant_db
from .splice import (
    SplicedModel,
    _build_zero_oracle_bus_prompt,
    _extract_atomic_value_from_generation,
    _make_logreg,
    build_in_db_cal_prompts,
    compute_masked_margin_and_entropy,
    get_special_token_ids,
    parse_compositional_prompt,
    query_with_uncertainty,
)


BusStatus = Literal["HIT", "MISS", "BYPASS"]
BusReason = Literal[
    "verified_cartridge",
    "unmounted_entity",
    "unstored_relation",
    "out_of_scope_pretrained",
    "off_schema_bypass",
    "low_confidence_miss",
]
TurnMode = Literal[
    "baseline_hard_abort",
    "option_a_bus_hit_miss",
    "option_b_soft_fallback",
    "option_c_internal_steer",
    "option_d_hybrid_trap",
]
GatePolicy = Literal["closed_world", "open_world"]

# Strictly held-out from exp14 / Pool 5 eval predicates (export, mayor, currency, population)
DEFAULT_CAL_NEG_RELATIONS: Tuple[Tuple[str, str, str], ...] = (
    ("founder", "Who is the founder of {ent}?", "{ent}'s founder is"),
    ("river", "Which river flows through {ent}?", "{ent}'s main river is"),
    ("motto", "What is the motto of {ent}?", "{ent}'s motto is"),
    ("climate", "What is the climate of {ent}?", "{ent}'s climate is"),
    ("port", "What is the primary port of {ent}?", "{ent}'s primary port is"),
)

_NON_ENTITY_WORDS: frozenset[str] = frozenset({
    "what", "which", "who", "where", "when", "why", "how", "does", "do", "did",
    "is", "are", "was", "were", "can", "could", "would", "should", "will", "list",
    "state", "give", "tell", "find", "solve", "compute", "calculate", "also",
    "then", "and", "or", "according", "given", "note", "question", "answer",
    "task", "fact", "rule", "suppose", "if", "every", "all", "cities", "city",
    "okay", "ok", "about", "first", "second", "third", "finally", "please",
    "main", "color", "colour", "league", "banner", "mayor", "export", "currency",
    "population", "capital", "coins", "coin", "metal", "forge", "uses", "use",
    "boreal", "austral", "solstice", "equinox", "meridian", "zenith",
    "crimson", "amber", "cobalt", "emerald", "violet", "ochre",
    "silver", "copper", "gold", "bronze", "ivory", "jade",
    "iron", "brass", "steel", "tin", "nickel", "pewter",
    "germany", "france", "japan", "italy", "spain", "australia", "norway",
    "brazil", "canada", "egypt", "india", "china", "russia", "mexico",
    "the", "a", "an", "in", "on", "at", "to", "from", "by", "for", "of",
})

_CLAUSE_DELIMITERS: Tuple[str, ...] = (".", "\n", ";", "?", "!")


# ---------------------------------------------------------------------------
# 1. Reformulated Memory-Bus Data Contracts
# ---------------------------------------------------------------------------

@dataclass
class BusReadResult:
    """Typed result returned over the MemoryBus from a Cartridge read attempt."""
    status: BusStatus
    query: str
    entity: Optional[str] = None
    relation: Optional[str] = None
    value: Optional[str] = None
    reason: BusReason = "off_schema_bypass"
    q_DB: float = 0.0
    c_DB: float = 0.0
    g_rel: float = 0.0
    p_conf: float = 0.0
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "query": self.query,
            "entity": self.entity,
            "relation": self.relation,
            "value": self.value,
            "reason": self.reason,
            "q_DB": round(float(self.q_DB), 4),
            "c_DB": round(float(self.c_DB), 4),
            "g_rel": round(float(self.g_rel), 4),
            "p_conf": round(float(self.p_conf), 4),
            "diagnostics": dict(self.diagnostics),
        }


@dataclass
class ExtractedSubquery:
    """A single sub-task or factual lookup parsed from a user prompt (zero-oracle)."""
    raw_text: str
    kind: Literal["atomic", "compositional", "core_task"]
    entity: Optional[str] = None
    relation: Optional[str] = None
    lookup_prompt: Optional[str] = None
    bus_meta: Optional[Dict[str, Any]] = None


@dataclass
class TransparentTurnResult:
    """Full result of a single conversational turn through the Memory-Bus controller."""
    mode: str
    policy: str
    prompt: str
    output: str
    abstained_slots: List[str]
    verified_slots: List[str]
    bus_reads: List[BusReadResult]
    terminated_turn: bool
    latency_ms: float
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "policy": self.policy,
            "prompt": self.prompt,
            "output": self.output,
            "abstained_slots": list(self.abstained_slots),
            "verified_slots": list(self.verified_slots),
            "bus_reads": [r.to_dict() for r in self.bus_reads],
            "terminated_turn": bool(self.terminated_turn),
            "latency_ms": round(float(self.latency_ms), 2),
            "diagnostics": dict(self.diagnostics),
        }


# ---------------------------------------------------------------------------
# 2. Helper Utilities
# ---------------------------------------------------------------------------

def _select_mid_band(num_layers: int) -> List[int]:
    if num_layers == 24:
        return [4, 5, 6, 7, 8]
    if num_layers <= 6:
        return [max(0, num_layers // 3), max(1, num_layers // 2)]
    lo = max(1, int(round(0.17 * num_layers)))
    hi = min(num_layers - 2, int(round(0.35 * num_layers)))
    span = list(range(lo, hi + 1))
    if len(span) >= 5:
        idx = np.linspace(0, len(span) - 1, 5).round().astype(int).tolist()
        return sorted(set(span[i] for i in idx))
    return span


def _extract_hidden_states(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_indices: Sequence[int],
    *,
    batch_size: int = 8,
    return_all_positions: bool = False,
) -> np.ndarray | List[np.ndarray]:
    """Extract residual-stream hidden states at `layer_indices` cleanly in eval mode."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    l_sorted = sorted(set(int(li) for li in layer_indices))
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0

    if return_all_positions:
        out_seqs: List[np.ndarray] = []
        with torch.no_grad():
            for p in prompts:
                buf: Dict[int, torch.Tensor] = {}
                handles = []
                for li in l_sorted:
                    def _hk(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        buf[idx] = t[0].detach().float().cpu()
                    handles.append(layers[li].register_forward_hook(_hk))
                try:
                    ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
                    _ = model(input_ids=ids, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()
                out_seqs.append(torch.cat([buf[li] for li in l_sorted], dim=-1).numpy().astype(np.float32))
        return out_seqs

    feats: List[np.ndarray] = []
    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    with torch.no_grad():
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

            per_l = []
            for li in l_sorted:
                t = buf[li]
                b_idx = torch.arange(len(batch), device=t.device)
                t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=t.device)
                per_l.append(t[b_idx, t_idx, :].cpu())
            feats.append(torch.cat(per_l, dim=-1).numpy().astype(np.float32))
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 0), dtype=np.float32)


def _generate_text(
    model: nn.Module,
    tok: Any,
    prompt: str,
    *,
    max_new_tokens: int = 48,
    use_chat_template: bool = False,
    system_prompt: Optional[str] = None,
    stop_at_double_newline: bool = False,
) -> str:
    """Greedy generation helper safe for both HuggingFace models and tiny mocks."""
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else getattr(tok, "eos_token_id", 0)
    eos_id = getattr(tok, "eos_token_id", None)
    with torch.no_grad():
        if use_chat_template and getattr(tok, "chat_template", None):
            msgs: List[Dict[str, str]] = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.append({"role": "user", "content": prompt})
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok.encode(rendered, return_tensors="pt", add_special_tokens=False).to(dev)
        else:
            ids = tok.encode(prompt, return_tensors="pt", add_special_tokens=True).to(dev)

        gen_kwargs: Dict[str, Any] = {
            "input_ids": ids,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": False,
            "pad_token_id": pad_id,
        }
        if eos_id is not None:
            gen_kwargs["eos_token_id"] = eos_id
        out = model.generate(**gen_kwargs)
        txt = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
    if stop_at_double_newline and "\n\n" in txt:
        txt = txt.split("\n\n", 1)[0].strip()
    return txt


def _build_parallel_delta_hooks(
    model: nn.Module,
    cartridge: DBCartridge,
    *,
    scale_fn: Optional[Callable[[int, torch.Tensor], torch.Tensor | float]] = None,
    capture_stats: Optional[Dict[str, List[float]]] = None,
) -> Tuple[List[Any], Dict[int, torch.Tensor]]:
    """Attach zero-mutation parallel delta hooks across all cartridge MLP projections."""
    layers = get_transformer_layers(model)
    d_map: Dict[int, torch.Tensor] = {}
    handles: List[Any] = []
    for li, pr, delta in cartridge.iter_proj_deltas():
        mod = getattr(layers[li].mlp, pr)
        ldev = mod.weight.device
        D = torch.as_tensor(delta, dtype=torch.float32, device=ldev)
        if pr == "down_proj":
            d_map[li] = D

        def _hook(
            _m: nn.Module,
            inp: Tuple[Any, ...],
            out: torch.Tensor,
            idx: int = li,
            proj_name: str = pr,
            D_t: torch.Tensor = D,
        ) -> torch.Tensor:
            a = inp[0].float()
            d_out = a @ D_t.T
            if scale_fn is not None:
                sc = scale_fn(idx, a)
                if isinstance(sc, torch.Tensor):
                    sc_t = sc.to(device=d_out.device, dtype=d_out.dtype)
                    while sc_t.ndim < d_out.ndim:
                        sc_t = sc_t.unsqueeze(-1)
                    d_out = d_out * sc_t
                else:
                    d_out = d_out * float(sc)
            if capture_stats is not None and proj_name == "down_proj":
                d_norm = float(d_out[0, -1, :].norm(p=2).item())
                b_norm = float(out[0, -1, :].float().norm(p=2).item()) + 1e-6
                capture_stats.setdefault("rel_norms", []).append(d_norm / b_norm)
            return out + d_out.to(out.dtype)

        handles.append(mod.register_forward_hook(_hook))
    return handles, d_map


# ---------------------------------------------------------------------------
# 3. Pre-Band Strictly Causal Ingress Gate (`g_rel_pre`)
# ---------------------------------------------------------------------------

@dataclass
class PreBandIngressGate:
    """Strictly causal linear Ingress Gate (chip-select) reading h_{l_pre} before L_bind.

    When `include_post_tap=True`, reads [h_{l_pre}; h_{l_mid}] (exp14 dual-tap reference).
    """
    layers: List[int]
    include_post_tap: bool
    scaler: StandardScaler
    clf: LogisticRegression
    gate_temp: float = 3.0
    tau_g_logit: float = 0.0
    train_auroc: float = 0.0
    cal_tpr: float = 0.0
    cal_tnr: float = 0.0
    size_bytes_fp16: int = 0
    _torch_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = field(
        default_factory=dict, repr=False
    )

    def predict_logits(self, feats: np.ndarray) -> np.ndarray:
        x = np.asarray(feats, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        return self.clf.decision_function(self.scaler.transform(x)).astype(np.float32)

    def predict_probs(
        self,
        feats: np.ndarray,
        *,
        temp: Optional[float] = None,
        use_tau: bool = False,
    ) -> np.ndarray:
        logits = self.predict_logits(feats)
        if use_tau:
            logits = logits - float(self.tau_g_logit)
        t = self.gate_temp if temp is None else float(temp)
        return (1.0 / (1.0 + np.exp(-np.clip(t * logits, -30.0, 30.0)))).astype(np.float32)

    def predict_fired(self, feats: np.ndarray) -> np.ndarray:
        return (self.predict_logits(feats) >= float(self.tau_g_logit))

    def score_hidden_tensor(
        self,
        h: torch.Tensor,
        *,
        temp: Optional[float] = None,
        use_tau: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable/GPU-resident scoring of (..., d) hidden tensor -> (logits, probs)."""
        dev_key = str(h.device)
        if dev_key not in self._torch_cache:
            mean_t = torch.as_tensor(self.scaler.mean_, dtype=torch.float32, device=h.device)
            scale_t = torch.as_tensor(self.scaler.scale_, dtype=torch.float32, device=h.device).clamp_min(1e-8)
            w_t = torch.as_tensor(self.clf.coef_.reshape(-1), dtype=torch.float32, device=h.device)
            b_f = float(self.clf.intercept_.reshape(-1)[0])
            self._torch_cache[dev_key] = (mean_t, scale_t, w_t, b_f)
        mean_t, scale_t, w_t, b_f = self._torch_cache[dev_key]
        z = (h.float() - mean_t) / scale_t
        logits = torch.matmul(z, w_t) + b_f
        shift = logits - float(self.tau_g_logit) if use_tau else logits
        t = self.gate_temp if temp is None else float(temp)
        probs = torch.sigmoid(torch.clamp(t * shift, -30.0, 30.0))
        return logits, probs

    def score_prompts(
        self,
        model: nn.Module,
        tok: Any,
        prompts: Sequence[str],
        *,
        batch_size: int = 8,
        temp: Optional[float] = None,
        use_tau: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        X = _extract_hidden_states(model, tok, prompts, self.layers, batch_size=batch_size)
        assert isinstance(X, np.ndarray)
        logits = self.predict_logits(X)
        shift = logits - float(self.tau_g_logit) if use_tau else logits
        t = self.gate_temp if temp is None else float(temp)
        probs = (1.0 / (1.0 + np.exp(-np.clip(t * shift, -30.0, 30.0)))).astype(np.float32)
        return logits, probs


def fit_preband_ingress_gate(
    model: nn.Module,
    tok: Any,
    cal_null_entities: Sequence[str],
    mid_band: Sequence[int],
    *,
    bench: Optional[Dict[str, Any]] = None,
    in_db_facts_for_tau: Optional[Sequence[Any]] = None,
    include_post_tap: bool = False,
    gate_temp: float = 3.0,
    c_reg: float = 0.25,
    cal_tpr_target: float = 0.98,
    batch_size: int = 8,
    include_old_world_neg: bool = True,
) -> PreBandIngressGate:
    """Fit an entity-free Ingress Gate strictly on `CAL_NULL` entities (zero `IN_DB` entities!).

    When `include_post_tap=False` (default), taps ONLY `h_{l_pre}` strictly BEFORE `mid_band`
    so the gate is causally usable inside a single forward pass before cartridge deltas fire.
    """
    layer_pre = max(0, int(min(mid_band)) - 1)
    layer_mid = int(max(mid_band))
    layers = [layer_pre, layer_mid] if include_post_tap else [layer_pre]

    pos_prompts: List[str] = []
    neg_prompts: List[str] = []
    for ent in cal_null_entities:
        # Balanced Relation-First + Entity-First stored schema templates (identical frame family)
        pos_prompts.extend([
            wrap_qa(f"Which league does {ent} belong to?"),
            wrap_qa(f"{ent} belongs to which league?"),
            wrap_qa(f"Which league is {ent} in?"),
            wrap_qa(f"What banner color does {ent} fly?"),
            wrap_qa(f"{ent} flies what banner color?"),
            wrap_qa(f"What is the banner color of {ent}?"),
        ])
        for _rel, rf_t, ef_t in DEFAULT_CAL_NEG_RELATIONS:
            neg_prompts.append(wrap_qa(rf_t.format(ent=ent)))
            neg_prompts.append(wrap_qa(ef_t.format(ent=ent)))

    if bench is not None:
        if include_old_world_neg and "F_cal" in bench:
            neg_prompts.extend([it.prompt for it in bench["F_cal"][:24]])
        if "R_cal" in bench:
            neg_prompts.extend([it.prompt for it in bench["R_cal"][:24]])
        if "L_cal" in bench:
            neg_prompts.extend([str(x)[:180] for x in bench["L_cal"][:12]])
        if "AXIS1_FORMAT_BALANCED_CAL" in bench:
            ax1_cal = bench["AXIS1_FORMAT_BALANCED_CAL"]
            for k in ("neg_short_wh", "neg_completions", "pos_verbose_yn", "pos_completions"):
                neg_prompts.extend([it.prompt for it in ax1_cal.get(k, [])])

    X_pos = _extract_hidden_states(model, tok, pos_prompts, layers, batch_size=batch_size)
    X_neg = _extract_hidden_states(model, tok, neg_prompts, layers, batch_size=batch_size)
    assert isinstance(X_pos, np.ndarray) and isinstance(X_neg, np.ndarray)

    X_all = np.concatenate([X_pos, X_neg], axis=0)
    y_all = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])

    scaler = StandardScaler().fit(X_all)
    clf = _make_logreg(alpha=1.0 / max(float(c_reg), 1e-6), max_iter=500, class_weight="balanced")
    clf.fit(scaler.transform(X_all), y_all)

    tr_logits = clf.decision_function(scaler.transform(X_all))
    tr_auroc = float(roc_auc_score(y_all, tr_logits)) if len(np.unique(y_all)) >= 2 else 0.5

    # Calibrate tau_g_logit for HIGH sensitivity (avoiding exp10_v2's 84.4% bottleneck!)
    pos_cal_logits = tr_logits[: len(X_pos)]
    neg_cal_logits = tr_logits[len(X_pos) :]
    if in_db_facts_for_tau is not None:
        cal_in_prompts, _ = build_in_db_cal_prompts(in_db_facts_for_tau, use_cal_qa=True)
        if cal_in_prompts:
            X_in_cal = _extract_hidden_states(model, tok, cal_in_prompts, layers, batch_size=batch_size)
            assert isinstance(X_in_cal, np.ndarray)
            pos_cal_logits = clf.decision_function(scaler.transform(X_in_cal))

    q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
    pos_q = float(np.quantile(pos_cal_logits, q_lo)) if len(pos_cal_logits) else 0.0
    neg_p95 = float(np.quantile(neg_cal_logits, 0.95)) if len(neg_cal_logits) else 0.0
    if pos_q >= neg_p95:
        # Clean separation: pick conservative high-sensitivity point between neg_p95 and pos_q
        tau_g_logit = neg_p95 + 0.25 * (pos_q - neg_p95)
    else:
        # Overlap: honor high-sensitivity TPR target so Ingress doesn't starve Egress
        tau_g_logit = pos_q

    cal_tpr = float(np.mean(pos_cal_logits >= tau_g_logit)) if len(pos_cal_logits) else 0.0
    cal_tnr = float(np.mean(neg_cal_logits < tau_g_logit)) if len(neg_cal_logits) else 0.0
    size_bytes_fp16 = int((clf.coef_.size + 1) * 2)

    return PreBandIngressGate(
        layers=layers,
        include_post_tap=bool(include_post_tap),
        scaler=scaler,
        clf=clf,
        gate_temp=float(gate_temp),
        tau_g_logit=float(tau_g_logit),
        train_auroc=round(tr_auroc, 4),
        cal_tpr=round(cal_tpr, 4),
        cal_tnr=round(cal_tnr, 4),
        size_bytes_fp16=size_bytes_fp16,
    )


# ---------------------------------------------------------------------------
# 4. Single-Pass Local Mid-Band Egress (`c_local`)
# ---------------------------------------------------------------------------

def _psi_log_rel_write(x: np.ndarray, *, use_log: bool = True, eps: float = 1e-4) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if use_log:
        return np.log(np.maximum(arr, 0.0) + float(eps))
    return arr


@dataclass
class LocalMidBandEgress:
    """1-pass parallel-branch Egress reading ONLY local L_bind features + EOS-masked sharpness.

    Avoids late-layer CAC abstention directions (which sign-flipped on SmolLM2-1.7B in exp13).
    """
    layers: List[int]
    scaler_2a: StandardScaler
    clf_2a: LogisticRegression
    scaler_2b: StandardScaler
    clf_2b: LogisticRegression
    s_key_floor: Optional[float] = None
    tau_c: float = 0.50
    index_free: bool = False
    rel_write_floor: Optional[float] = None
    use_log_rel_write: bool = False
    n_layer_feats: int = 0

    def _build_index_free_2a(self, feats: Dict[str, np.ndarray]) -> np.ndarray:
        cols = [
            _psi_log_rel_write(feats["rel_write_last"], use_log=self.use_log_rel_write),
            _psi_log_rel_write(feats["rel_write_max"], use_log=self.use_log_rel_write),
            _psi_log_rel_write(feats["rel_write_mean"], use_log=self.use_log_rel_write),
        ]
        x_2a = np.stack(cols, axis=-1).astype(np.float64)
        if self.n_layer_feats > 0 and "rel_write_layer_max" in feats:
            lmax = np.asarray(feats["rel_write_layer_max"], dtype=np.float64)[:, : self.n_layer_feats]
            lmax = _psi_log_rel_write(lmax, use_log=self.use_log_rel_write)
            x_2a = np.concatenate([x_2a, lmax], axis=-1)
        return x_2a

    def predict_from_features(
        self,
        feats: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.index_free:
            return self.predict_components(
                feats["s_key"],
                feats["rel_write_last"],
                feats["rel_write_max"],
                feats["vocab_margin"],
                feats["H_out"],
            )
        x_2a = self._build_index_free_2a(feats)
        x_2b = np.stack([feats["vocab_margin"], -feats["H_out"]], axis=-1).astype(np.float64)
        p_2a = self.clf_2a.predict_proba(self.scaler_2a.transform(x_2a))[:, 1].astype(np.float32)
        if self.rel_write_floor is not None:
            p_2a = np.where(
                np.asarray(feats["rel_write_max"]) >= float(self.rel_write_floor),
                p_2a,
                np.minimum(p_2a, 0.05),
            )
        p_2b = self.clf_2b.predict_proba(self.scaler_2b.transform(x_2b))[:, 1].astype(np.float32)
        return p_2a, p_2b, (p_2a * p_2b).astype(np.float32)

    def predict_components(
        self,
        s_key: np.ndarray,
        rel_write_last: np.ndarray,
        rel_write_max: np.ndarray,
        vocab_margin: np.ndarray,
        H_out: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_2a = np.stack([s_key, rel_write_last, rel_write_max], axis=-1).astype(np.float64)
        x_2b = np.stack([vocab_margin, -H_out], axis=-1).astype(np.float64)
        p_2a = self.clf_2a.predict_proba(self.scaler_2a.transform(x_2a))[:, 1].astype(np.float32)
        if self.s_key_floor is not None:
            p_2a = np.where(np.asarray(s_key) >= float(self.s_key_floor), p_2a, np.minimum(p_2a, 0.25))
        p_2b = self.clf_2b.predict_proba(self.scaler_2b.transform(x_2b))[:, 1].astype(np.float32)
        return p_2a, p_2b, (p_2a * p_2b).astype(np.float32)


def extract_local_egress_features(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    prompts: Sequence[str],
    *,
    special_ids: Optional[Sequence[int]] = None,
    batch_size: int = 8,
    ingress_gate: Optional[PreBandIngressGate] = None,
    apply_ingress_scale: bool = False,
    use_composed_rel_write: Optional[bool] = None,
    eps: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """Extract 1-pass local L_bind features (`s_key`, `rel_write_last/max`, `vocab_margin`, `H_out`)."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    db_layers = sorted(cartridge.layers)
    pid = getattr(tok, "pad_token_id", None)
    if pid is None:
        pid = getattr(tok, "eos_token_id", None)
    pad_id = int(pid) if pid is not None else 0
    sp_ids = list(special_ids) if special_ids is not None else get_special_token_ids(tok)

    k_raw = cartridge.metadata.get("K_train") or {}
    m_raw = cartridge.metadata.get("a_anchor_mean") or {}
    do_composed = (
        bool(cartridge.metadata.get("index_free") or not k_raw)
        if use_composed_rel_write is None
        else bool(use_composed_rel_write)
    )
    eps_f = float(eps)
    d_map: Dict[int, torch.Tensor] = {}
    k_map: Dict[int, torch.Tensor] = {}
    m_map: Dict[int, torch.Tensor] = {}
    aux_proj_map: Dict[int, Dict[str, torch.Tensor]] = {}
    for li in db_layers:
        ldev = all_layers[li].mlp.down_proj.weight.device
        d_map[li] = torch.as_tensor(cartridge.deltas[li], dtype=torch.float32, device=ldev)
        if li in k_raw:
            k_map[li] = torch.as_tensor(k_raw[li], dtype=torch.float32, device=ldev)
        if li in m_raw:
            m_map[li] = torch.as_tensor(m_raw[li], dtype=torch.float32, device=ldev)
        pmap = cartridge.proj_deltas.get(li, {}) if cartridge.proj_deltas else {}
        for pr in ("gate_proj", "up_proj"):
            if pr in pmap:
                pdev = getattr(all_layers[li].mlp, pr).weight.device
                aux_proj_map.setdefault(li, {})[pr] = torch.as_tensor(pmap[pr], dtype=torch.float32, device=pdev)

    use_mlp_u = False
    if db_layers:
        d_model = int(all_layers[db_layers[0]].mlp.down_proj.weight.shape[0])
        d_ff = int(all_layers[db_layers[0]].mlp.down_proj.weight.shape[1])
        use_mlp_u = (cartridge.metadata.get("key_space") == "mlp_u") or any(
            k_map[li].shape[0] == d_model and d_model != d_ff for li in k_map
        )

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    s_key_list: List[float] = []
    rw_last_list: List[float] = []
    rw_max_list: List[float] = []
    rw_mean_list: List[float] = []
    rw_layer_max_list: List[List[float]] = []
    rw_layer_last_list: List[List[float]] = []
    margin_list: List[float] = []
    h_out_list: List[float] = []
    top1_list: List[int] = []
    g_rel_list: List[float] = []
    g_rel_logit_list: List[float] = []

    with torch.no_grad():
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

            act_buf: Dict[int, torch.Tensor] = {}
            u_buf: Dict[int, torch.Tensor] = {}
            g0_buf: Dict[int, torch.Tensor] = {}
            u0_buf: Dict[int, torch.Tensor] = {}
            base_norm_buf: Dict[int, torch.Tensor] = {}
            composed_rw_buf: Dict[int, torch.Tensor] = {}
            pre_gate_buf: Dict[str, torch.Tensor] = {}
            handles: List[Any] = []

            if ingress_gate is not None and not ingress_gate.include_post_tap:
                pre_li = ingress_gate.layers[0]

                def _pre_g(_m: Any, _i: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    _lg, pr = ingress_gate.score_hidden_tensor(t, use_tau=True)
                    pre_gate_buf["logits"] = _lg.detach()
                    pre_gate_buf["probs"] = pr.detach()

                handles.append(all_layers[pre_li].register_forward_hook(_pre_g))

            for li in db_layers:
                mlp_mod = all_layers[li].mlp
                aux_map = aux_proj_map.get(li, {})
                has_g_or_u = bool(aux_map)
                if use_mlp_u:
                    if hasattr(mlp_mod, "up_proj"):
                        def _pre_u(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                            u_buf[idx] = inp[0].detach().float()
                        handles.append(mlp_mod.up_proj.register_forward_pre_hook(_pre_u))
                    else:
                        def _pre_u_mlp(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                            u_buf[idx] = inp[0].detach().float()
                        handles.append(mlp_mod.register_forward_pre_hook(_pre_u_mlp))

                if do_composed and has_g_or_u:
                    for pr_name in ("gate_proj", "up_proj"):
                        if not hasattr(mlp_mod, pr_name):
                            continue
                        D_aux = aux_map.get(pr_name)
                        target_buf = g0_buf if pr_name == "gate_proj" else u0_buf

                        def _ah_comp(
                            _m: Any,
                            inp: Tuple[Any, ...],
                            out: torch.Tensor,
                            idx: int = li,
                            D_t: Optional[torch.Tensor] = D_aux,
                            t_buf: Dict[int, torch.Tensor] = target_buf,
                        ) -> torch.Tensor:
                            t_buf[idx] = out.detach().float()
                            if D_t is None:
                                return out
                            x = inp[0].detach().float()
                            delta = x @ D_t.T
                            if apply_ingress_scale and "probs" in pre_gate_buf:
                                sc = pre_gate_buf["probs"].to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
                                delta = delta * sc
                            return out + delta.to(out.dtype)

                        handles.append(getattr(mlp_mod, pr_name).register_forward_hook(_ah_comp))
                else:
                    for pr_name, D_aux in aux_map.items():
                        def _ah(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor, D_t: torch.Tensor = D_aux) -> torch.Tensor:
                            x = inp[0].detach().float()
                            delta = x @ D_t.T
                            if apply_ingress_scale and "probs" in pre_gate_buf:
                                sc = pre_gate_buf["probs"].to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
                                delta = delta * sc
                            return out + delta.to(out.dtype)

                        handles.append(getattr(mlp_mod, pr_name).register_forward_hook(_ah))

                D = d_map[li]
                down_mod = mlp_mod.down_proj

                def _dh(
                    _m: Any,
                    inp: Tuple[Any, ...],
                    out: torch.Tensor,
                    idx: int = li,
                    D_t: torch.Tensor = D,
                    dm: nn.Module = down_mod,
                    need_da: bool = (do_composed and has_g_or_u),
                ) -> torch.Tensor:
                    a = inp[0].detach().float()
                    act_buf[idx] = a
                    out_f = out.detach().float()
                    delta = a @ D_t.T
                    if apply_ingress_scale and "probs" in pre_gate_buf:
                        sc = pre_gate_buf["probs"].to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
                        delta = delta * sc
                    if do_composed:
                        if need_da and idx in g0_buf and idx in u0_buf:
                            a0 = F.silu(g0_buf[idx]) * u0_buf[idx]
                            da = a - a0
                            w_down_da = F.linear(da.to(dtype=dm.weight.dtype), dm.weight).float()
                            dy_local = w_down_da + delta
                            y_base_local = out_f - w_down_da
                        else:
                            dy_local = delta
                            y_base_local = out_f
                        composed_rw_buf[idx] = (
                            torch.linalg.norm(dy_local, dim=-1)
                            / (torch.linalg.norm(y_base_local, dim=-1) + eps_f)
                        ).cpu()
                    else:
                        base_norm_buf[idx] = torch.linalg.norm(out_f, dim=-1).clamp_min(1e-6)
                    return out + delta.to(out.dtype)

                handles.append(down_mod.register_forward_hook(_dh))

            try:
                logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False).logits
            except TypeError:
                logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev)).logits
            finally:
                for h in handles:
                    h.remove()

            for bi, slen in enumerate(lens):
                l_vec = logits[bi, slen - 1, :].float()
                margin, h_out, y1 = compute_masked_margin_and_entropy(l_vec, sp_ids)
                margin_list.append(margin)
                h_out_list.append(h_out)
                top1_list.append(y1)
                if "probs" in pre_gate_buf:
                    g_rel_list.append(float(pre_gate_buf["probs"][bi, slen - 1].item()))
                    g_rel_logit_list.append(float(pre_gate_buf["logits"][bi, slen - 1].item()))
                else:
                    g_rel_list.append(1.0)
                    g_rel_logit_list.append(0.0)

                skey_layers: List[torch.Tensor] = []
                rw_layers: List[torch.Tensor] = []
                l_max_vals: List[float] = []
                l_last_vals: List[float] = []
                for li in db_layers:
                    a_t = act_buf[li][bi, :slen, :]  # (T, d_ff)
                    w_norm = torch.linalg.norm(a_t @ d_map[li].T, dim=-1)  # (T,)
                    if do_composed:
                        r_tok = composed_rw_buf[li][bi, :slen]
                        rw_layers.append(r_tok)
                        l_max_vals.append(float(r_tok.max().item()))
                        l_last_vals.append(float(r_tok[-1].item()))
                    else:
                        b_norm = base_norm_buf[li][bi, :slen]
                        rw_layers.append((w_norm / b_norm).cpu())
                    if li in k_map and k_map[li].shape[1] > 0:
                        K_m = k_map[li]
                        if li in u_buf and K_m.shape[0] == u_buf[li].shape[-1]:
                            k_vec = u_buf[li][bi, :slen, :]
                        else:
                            k_vec = a_t
                        a_mean = m_map.get(li)
                        if a_mean is None or a_mean.shape[0] != k_vec.shape[-1]:
                            a_mean = torch.zeros(k_vec.shape[-1], dtype=torch.float32, device=k_vec.device)
                        da = k_vec - a_mean.unsqueeze(0)
                        dK = K_m - a_mean.unsqueeze(1)
                        da_n = da / torch.linalg.norm(da, dim=-1, keepdim=True).clamp_min(1e-8)
                        dK_n = dK / torch.linalg.norm(dK, dim=0, keepdim=True).clamp_min(1e-8)
                        cos_mat = torch.clamp(da_n @ dK_n, min=0.0)
                        max_cos = cos_mat.max(dim=-1).values
                        skey_layers.append((max_cos * w_norm).cpu())

                if rw_layers:
                    rw_mean_pos = torch.stack(rw_layers, dim=0).mean(dim=0)
                    rw_last_list.append(float(rw_mean_pos[-1].item()))
                    rw_max_list.append(float(rw_mean_pos.max().item()))
                    rw_mean_list.append(float(rw_mean_pos.mean().item()))
                else:
                    rw_last_list.append(0.0)
                    rw_max_list.append(0.0)
                    rw_mean_list.append(0.0)
                if do_composed:
                    rw_layer_max_list.append(l_max_vals)
                    rw_layer_last_list.append(l_last_vals)
                if skey_layers:
                    s_key_list.append(float(torch.stack(skey_layers, dim=0).mean(dim=0).max().item()))
                else:
                    s_key_list.append(0.0)

    out_dict: Dict[str, np.ndarray] = {
        "s_key": np.array(s_key_list, dtype=np.float32),
        "rel_write_last": np.array(rw_last_list, dtype=np.float32),
        "rel_write_max": np.array(rw_max_list, dtype=np.float32),
        "vocab_margin": np.array(margin_list, dtype=np.float32),
        "H_out": np.array(h_out_list, dtype=np.float32),
        "top1_id": np.array(top1_list, dtype=np.int64),
        "g_rel": np.array(g_rel_list, dtype=np.float32),
        "g_rel_logit": np.array(g_rel_logit_list, dtype=np.float32),
    }
    if do_composed:
        n_l = len(db_layers)
        out_dict["rel_write_mean"] = np.array(rw_mean_list, dtype=np.float32)
        out_dict["rel_write_layer_max"] = (
            np.array(rw_layer_max_list, dtype=np.float32)
            if rw_layer_max_list
            else np.zeros((0, n_l), dtype=np.float32)
        )
        out_dict["rel_write_layer_last"] = (
            np.array(rw_layer_last_list, dtype=np.float32)
            if rw_layer_last_list
            else np.zeros((0, n_l), dtype=np.float32)
        )
    return out_dict


def _calibrate_scalar_floor(pos: np.ndarray, neg: np.ndarray, *, min_floor: float = 0.05) -> float:
    pos_a = np.asarray(pos, dtype=np.float64).reshape(-1)
    neg_a = np.asarray(neg, dtype=np.float64).reshape(-1)
    if pos_a.size == 0 or neg_a.size == 0:
        return float(min_floor)
    vals = np.unique(np.concatenate([pos_a, neg_a]))
    if vals.size < 2:
        return float(max(0.0, vals[0]))
    cands = 0.5 * (vals[:-1] + vals[1:])
    best_bal = -1.0
    best_ts: List[float] = []
    for t in cands:
        bal = 0.5 * (float(np.mean(pos_a >= t)) + float(np.mean(neg_a < t)))
        if bal > best_bal + 1e-12:
            best_bal = bal
            best_ts = [float(t)]
        elif abs(bal - best_bal) <= 1e-12:
            best_ts.append(float(t))
    th = 0.5 * (min(best_ts) + max(best_ts))
    return float(max(min_floor, th) if float(np.max(pos_a)) > min_floor else max(0.0, th))


def fit_local_midband_egress(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    in_db_facts: Sequence[Any],
    cal_null_anchors: Sequence[str],
    known_ent_neg_anchors: Sequence[str],
    f_cal_items: Sequence[Any],
    *,
    reg_alpha: float = 2.0,
    batch_size: int = 8,
    tau_c: float = 0.50,
    index_free: bool = False,
    use_composed_rel_write: Optional[bool] = None,
    use_log_rel_write: bool = True,
    external_s_key: Optional[np.ndarray] = None,
    s_key_min_floor: float = 0.05,
) -> LocalMidBandEgress:
    """Fit 1-pass LocalMidBandEgress strictly on CAL pools (zero EVAL leakage).

    When `external_s_key` is provided (MUST_FIX-4), uses those exact quantized/centered
    router scores instead of reading `cartridge.metadata['K_train']`.
    """
    in_prompts, _ = build_in_db_cal_prompts(in_db_facts, use_cal_qa=True)
    null_prompts = list(cal_null_anchors)
    kn_prompts = list(known_ent_neg_anchors)
    f_prompts = [it.prompt for it in f_cal_items]
    all_prompts = in_prompts + null_prompts + kn_prompts + f_prompts

    eff_composed = bool(index_free) if use_composed_rel_write is None else bool(use_composed_rel_write)
    feats = extract_local_egress_features(
        model,
        tok,
        cartridge,
        all_prompts,
        batch_size=batch_size,
        use_composed_rel_write=eff_composed,
    )
    if external_s_key is not None:
        ext_sk = np.asarray(external_s_key, dtype=np.float32).reshape(-1)
        if ext_sk.shape[0] != len(all_prompts):
            raise ValueError(
                f"external_s_key length {ext_sk.shape[0]} != len(all_prompts) {len(all_prompts)}"
            )
        feats["s_key"] = ext_sk
    n_in = len(in_prompts)
    n_null = len(null_prompts)
    n_kn = len(kn_prompts)

    y_2a = np.concatenate([np.ones(n_in), np.zeros(len(all_prompts) - n_in)])
    n_layer_feats = 0
    s_key_floor: Optional[float] = None
    rel_write_floor: Optional[float] = None
    if index_free:
        n_layer_feats = int(feats["rel_write_layer_max"].shape[1]) if "rel_write_layer_max" in feats else 0
        cols = [
            _psi_log_rel_write(feats["rel_write_last"], use_log=use_log_rel_write),
            _psi_log_rel_write(feats["rel_write_max"], use_log=use_log_rel_write),
            _psi_log_rel_write(feats["rel_write_mean"], use_log=use_log_rel_write),
        ]
        X_2a = np.stack(cols, axis=-1).astype(np.float64)
        if n_layer_feats > 0:
            lmax = _psi_log_rel_write(feats["rel_write_layer_max"], use_log=use_log_rel_write)
            X_2a = np.concatenate([X_2a, lmax], axis=-1)
        rel_write_floor = _calibrate_scalar_floor(
            feats["rel_write_max"][:n_in],
            feats["rel_write_max"][n_in : n_in + n_null + n_kn],
            min_floor=1e-3,
        )
    else:
        X_2a = np.stack([feats["s_key"], feats["rel_write_last"], feats["rel_write_max"]], axis=-1).astype(np.float64)
        s_key_floor = _calibrate_scalar_floor(
            feats["s_key"][:n_in],
            feats["s_key"][n_in : n_in + n_null + n_kn],
            min_floor=float(s_key_min_floor),
        )

    sc_2a = StandardScaler()
    clf_2a = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf_2a.fit(sc_2a.fit_transform(X_2a), y_2a)

    idx_2b = list(range(0, n_in + n_null + n_kn))
    X_2b = np.stack([feats["vocab_margin"][idx_2b], -feats["H_out"][idx_2b]], axis=-1).astype(np.float64)
    y_2b = np.concatenate([np.ones(n_in), np.zeros(n_null + n_kn)])
    sc_2b = StandardScaler()
    clf_2b = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf_2b.fit(sc_2b.fit_transform(X_2b), y_2b)

    return LocalMidBandEgress(
        layers=sorted(cartridge.layers),
        scaler_2a=sc_2a,
        clf_2a=clf_2a,
        scaler_2b=sc_2b,
        clf_2b=clf_2b,
        s_key_floor=s_key_floor,
        tau_c=float(tau_c),
        index_free=bool(index_free),
        rel_write_floor=rel_write_floor,
        use_log_rel_write=bool(use_log_rel_write) if index_free else False,
        n_layer_feats=n_layer_feats,
    )


# ---------------------------------------------------------------------------
# 5. Clause-Scoped Epistemic Steering Vector (`v_abstain`)
# ---------------------------------------------------------------------------

@dataclass
class ClauseAbstentionSteerer:
    """Mean-difference abstention steering direction scoped to a single clause."""
    layers: List[int]
    directions: Dict[int, torch.Tensor]  # unit-normalized (d,) float32 on CPU
    best_alpha: float = 2.0

    @contextmanager
    def steer_clause(
        self,
        model: nn.Module,
        *,
        alpha: Optional[float] = None,
        is_active_fn: Optional[Callable[[], bool]] = None,
        max_steps: int = 16,
    ) -> Iterator[Dict[str, int]]:
        """Inject `alpha * v_abstain` on the last token while active and <= max_steps."""
        all_layers = get_transformer_layers(model)
        eff_alpha = float(self.best_alpha if alpha is None else alpha)
        state = {"steps": 0, "applied_calls": 0}
        if eff_alpha == 0.0:
            yield state
            return

        handles: List[Any] = []
        vecs: Dict[int, torch.Tensor] = {}
        for li in self.layers:
            ldev = all_layers[li].mlp.down_proj.weight.device
            vecs[li] = self.directions[li].to(device=ldev, dtype=torch.float32)

        first_li = self.layers[0]
        for li in self.layers:
            v = vecs[li]

            def _sh(_m: Any, _i: Any, out: Any, idx: int = li, v_t: torch.Tensor = v) -> Any:
                if is_active_fn is not None and not is_active_fn():
                    return out
                if state["steps"] >= int(max_steps):
                    return out
                if idx == first_li:
                    state["steps"] += 1
                state["applied_calls"] += 1
                if isinstance(out, tuple):
                    t = out[0].clone()
                    t[:, -1, :] = t[:, -1, :] + (eff_alpha * v_t).to(t.dtype)
                    return (t,) + out[1:]
                t = out.clone()
                t[:, -1, :] = t[:, -1, :] + (eff_alpha * v_t).to(t.dtype)
                return t

            handles.append(all_layers[li].register_forward_hook(_sh))
        try:
            yield state
        finally:
            for h in handles:
                h.remove()


def fit_abstention_steering_vector(
    model: nn.Module,
    tok: Any,
    cal_answerable_prompts: Sequence[str],
    cal_unanswerable_prompts: Sequence[str],
    steer_layers: Optional[Sequence[int]] = None,
    *,
    batch_size: int = 8,
) -> ClauseAbstentionSteerer:
    """Fit unit-normalized `v_abstain` per layer strictly from CAL mean difference."""
    n_layers = len(get_transformer_layers(model))
    if steer_layers is None:
        lo = max(1, int(round(0.50 * (n_layers - 1))))
        hi = min(n_layers - 2, int(round(0.75 * (n_layers - 1))))
        span = list(range(lo, hi + 1))
        if len(span) >= 4:
            idx = np.linspace(0, len(span) - 1, 4).round().astype(int).tolist()
            layers_use = sorted(set(span[i] for i in idx))
        else:
            layers_use = span
    else:
        layers_use = sorted(set(int(li) for li in steer_layers if 0 <= int(li) < n_layers))

    dirs: Dict[int, torch.Tensor] = {}
    for li in layers_use:
        h_ans = _extract_hidden_states(model, tok, cal_answerable_prompts, [li], batch_size=batch_size)
        h_un = _extract_hidden_states(model, tok, cal_unanswerable_prompts, [li], batch_size=batch_size)
        assert isinstance(h_ans, np.ndarray) and isinstance(h_un, np.ndarray)
        diff = torch.from_numpy((h_un.mean(axis=0) - h_ans.mean(axis=0)).astype(np.float32))
        norm = float(diff.norm(p=2).item())
        if norm > 1e-8:
            diff = diff / norm
        dirs[li] = diff
    return ClauseAbstentionSteerer(layers=layers_use, directions=dirs, best_alpha=2.0)


# ---------------------------------------------------------------------------
# 6. Zero-Oracle Multi-Subquery Bus Extractor
# ---------------------------------------------------------------------------

def _extract_entity_from_clause(text: str) -> Optional[str]:
    patterns = (
        r"\b([A-Z][a-zA-Z0-9_-]*)'s\b",
        r"\b(?:does|is|of|for|about|in)\s+([A-Z][a-zA-Z0-9_-]*)\b",
        r"\b([A-Z][a-zA-Z0-9_-]*)\s+(?:belongs?|flies?|uses?|forges?|pays?|carves?|has)\b",
    )
    for pat in patterns:
        for m in re.finditer(pat, text):
            cand = m.group(1)
            if cand.lower() not in _NON_ENTITY_WORDS:
                return cand
    for w in re.findall(r"\b[A-Z][a-zA-Z0-9_-]*\b", text):
        if w.lower() not in _NON_ENTITY_WORDS:
            return w
    return None


def _extract_relation_from_clause(text: str) -> Optional[str]:
    low = text.lower()
    if re.search(r"\bleague\b", low):
        return "league"
    if re.search(r"\bbanner\b|\bflag\b", low):
        return "banner"
    if re.search(r"\bmayor\b", low):
        return "mayor"
    if re.search(r"\bexport\b", low):
        return "export"
    if re.search(r"\bcurrency\b", low):
        return "currency"
    if re.search(r"\bpopulation\b", low):
        return "population"
    if re.search(r"\bcapital\b", low):
        return "capital"
    if re.search(r"\bfounder\b", low):
        return "founder"
    if re.search(r"\briver\b", low):
        return "river"
    if re.search(r"\bmotto\b", low):
        return "motto"
    if re.search(r"\bclimate\b", low):
        return "climate"
    if re.search(r"\bport\b", low):
        return "port"
    if re.search(r"\bcoin(?:s)?\b", low):
        return "coins"
    if re.search(r"\bmetal\b|\bforge\b", low):
        return "metal"
    return None


def _looks_like_math_or_core_clause(text: str) -> bool:
    low = text.lower()
    if re.search(r"\b\d+\s*(?:\+|\-|\*|/|plus|minus|times|divided by)\s*\d+\b", low):
        return True
    if re.search(r"\b(?:heavier|taller|faster|older|larger|smaller|greater|less)\s+than\b", low):
        return True
    if re.search(r"\b(?:summarize|translate|rewrite|sort|reverse|write a function|python)\b", low):
        return True
    return False


def _canonical_lookup_prompt(entity: str, relation: str) -> str:
    if relation == "league":
        return wrap_qa(f"Which league does {entity} belong to?")
    if relation == "banner":
        return wrap_qa(f"What banner color does {entity} fly?")
    if relation == "mayor":
        return wrap_qa(f"Who is the mayor of {entity}?")
    if relation == "export":
        return wrap_qa(f"What is the main export of {entity}?")
    return wrap_qa(f"What is the {relation} of {entity}?")


def extract_memory_reads(prompt: str) -> List[ExtractedSubquery]:
    """Extract factual lookup subqueries and core tasks from raw prompt text (Zero-Oracle)."""
    text = prompt.strip()
    if not text:
        return []

    # 1. Check multi-part / numbered / labeled structure first
    numbered = re.split(r"(?:^|\n)\s*(?:\d+[.)]|[-*]|Task\s*\d+:)\s+", text)
    numbered = [seg.strip() for seg in numbered if seg.strip()]
    if len(numbered) >= 2:
        reads: List[ExtractedSubquery] = []
        for seg in numbered:
            # Handle embedded rule+question inside a numbered segment
            comp = parse_compositional_prompt(seg if "Note:" in seg else "")
            if comp is not None:
                reads.append(ExtractedSubquery(
                    raw_text=seg,
                    kind="compositional",
                    entity=comp["entity"],
                    relation=comp["relation"],
                    lookup_prompt=comp["atomic_prompt"],
                    bus_meta=comp,
                ))
                continue
            # Handle inline multi-hop rule text ("Every city in the Boreal league uses silver ... what coins does Varia use?")
            if re.search(r"\bevery\s+city\b|\bcities\s+with\b|\b(?:uses|forges)\b.*\b(?:coin|metal)\b|\b(?:boreal|austral|solstice)\b.*\b(?:silver|copper|gold)\b", seg, re.I):
                ent = _extract_entity_from_clause(seg)
                rel = "league" if re.search(r"\bleague\b|\bcoin", seg, re.I) else ("banner" if re.search(r"\bbanner\b|\bmetal|\bforge", seg, re.I) else None)
                if ent and rel:
                    reads.append(ExtractedSubquery(
                        raw_text=seg,
                        kind="compositional",
                        entity=ent,
                        relation=rel,
                        lookup_prompt=_canonical_lookup_prompt(ent, rel),
                        bus_meta={"entity": ent, "relation": rel, "context_text": seg, "question_text": seg, "bus_mode": "generic"},
                    ))
                    continue
            if _looks_like_math_or_core_clause(seg) and not re.search(r"\bleague\b|\bbanner\b|\bmayor\b|\bexport\b|\bcapital\b", seg, re.I):
                reads.append(ExtractedSubquery(raw_text=seg, kind="core_task"))
                continue
            ent = _extract_entity_from_clause(seg)
            rel = _extract_relation_from_clause(seg)
            if ent and rel:
                reads.append(ExtractedSubquery(
                    raw_text=seg,
                    kind="atomic",
                    entity=ent,
                    relation=rel,
                    lookup_prompt=_canonical_lookup_prompt(ent, rel),
                ))
            else:
                reads.append(ExtractedSubquery(raw_text=seg, kind="core_task"))
        return reads

    # 2. Check structured multi-hop `Note: ...\nQuestion: ...`
    comp = parse_compositional_prompt(text)
    if comp is not None:
        return [ExtractedSubquery(
            raw_text=text,
            kind="compositional",
            entity=comp["entity"],
            relation=comp["relation"],
            lookup_prompt=comp["atomic_prompt"],
            bus_meta=comp,
        )]

    # 3. Single prompt (strip Question:/Answer: framing if present for extraction)
    clean_q = re.sub(r"^Question:\s*", "", text, flags=re.I)
    clean_q = re.sub(r"\nAnswer:\s*$", "", clean_q, flags=re.I).strip()

    # Handle inline multi-question separated by `Also` or multiple `?`
    q_parts = [p.strip() for p in re.split(r"\?\s+(?:Also,?\s*)?", clean_q) if p.strip()]
    if len(q_parts) >= 2 and ("?" in clean_q):
        reads = []
        for idx, part in enumerate(q_parts):
            seg = part if part.endswith("?") or idx == len(q_parts) - 1 and not clean_q.endswith("?") else part + "?"
            if re.search(r"\bevery\s+city\b|\bcities\s+with\b|→|->|\b(?:uses|forges)\b.*\b(?:coin|metal)\b|\b(?:boreal|austral|solstice)\b.*\b(?:silver|copper|gold)\b", seg, re.I):
                ent = _extract_entity_from_clause(seg)
                rel = "league" if re.search(r"\bleague\b|\bcoin", seg, re.I) else ("banner" if re.search(r"\bbanner\b|\bmetal|\bforge", seg, re.I) else None)
                if ent and rel:
                    reads.append(ExtractedSubquery(
                        raw_text=seg, kind="compositional", entity=ent, relation=rel,
                        lookup_prompt=_canonical_lookup_prompt(ent, rel),
                        bus_meta={"entity": ent, "relation": rel, "context_text": seg, "question_text": seg, "bus_mode": "generic"},
                    ))
                    continue
            if _looks_like_math_or_core_clause(seg):
                reads.append(ExtractedSubquery(raw_text=seg, kind="core_task"))
                continue
            ent = _extract_entity_from_clause(seg)
            rel = _extract_relation_from_clause(seg)
            if ent and rel:
                reads.append(ExtractedSubquery(
                    raw_text=seg, kind="atomic", entity=ent, relation=rel,
                    lookup_prompt=_canonical_lookup_prompt(ent, rel),
                ))
            else:
                reads.append(ExtractedSubquery(raw_text=seg, kind="core_task"))
        return reads

    # Pure math/reasoning without factual schema token -> core_task
    if _looks_like_math_or_core_clause(clean_q) and not re.search(r"\bleague\b|\bbanner\b|\bmayor\b|\bexport\b|\bcapital\b", clean_q, re.I):
        return [ExtractedSubquery(raw_text=text, kind="core_task")]

    ent = _extract_entity_from_clause(clean_q)
    rel = _extract_relation_from_clause(clean_q)
    if ent and rel:
        wrapped = text if "Answer:" in text else _canonical_lookup_prompt(ent, rel)
        return [ExtractedSubquery(
            raw_text=text,
            kind="atomic",
            entity=ent,
            relation=rel,
            lookup_prompt=wrapped,
        )]
    return [ExtractedSubquery(raw_text=text, kind="core_task")]


# ---------------------------------------------------------------------------
# 7. Single-Read MemoryBus Resolution
# ---------------------------------------------------------------------------

def _classify_miss_reason(
    g_rel_prob: float,
    g_rel_fired: bool,
    q_db: float,
    relation: Optional[str],
    s_key: float,
    policy: GatePolicy,
) -> BusReason:
    if not g_rel_fired:
        if relation in ("capital",):
            return "out_of_scope_pretrained" if policy == "closed_world" else "off_schema_bypass"
        if relation in ("mayor", "export", "currency", "population", "founder", "river", "motto", "climate", "port"):
            return "unstored_relation"
        return "off_schema_bypass"
    if s_key > 0.35 and relation not in ("league", "banner", None):
        return "unstored_relation"
    if q_db >= 0.50:
        return "unmounted_entity"
    return "low_confidence_miss"


def _resolve_bus_read(
    subq: ExtractedSubquery,
    spliced: SplicedModel,
    tok: Any,
    *,
    ingress_gate: Optional[PreBandIngressGate] = None,
    local_egress: Optional[LocalMidBandEgress] = None,
    verify_mode: Literal["counterfactual_2pass", "local_1pass"] = "counterfactual_2pass",
    policy: GatePolicy = "closed_world",
    max_val_tokens: int = 6,
) -> BusReadResult:
    """Resolve one `ExtractedSubquery` over the MemoryBus into HIT / MISS / BYPASS."""
    if subq.kind == "core_task":
        return BusReadResult(
            status="BYPASS",
            query=subq.raw_text,
            reason="off_schema_bypass",
        )

    lookup_p = subq.lookup_prompt or subq.raw_text
    g_prob = 1.0
    g_fired = True
    if ingress_gate is not None:
        _lg, pr = ingress_gate.score_prompts(spliced.core_model, tok, [lookup_p], batch_size=1, use_tau=True)
        g_prob = float(pr[0])
        g_fired = bool(float(_lg[0]) >= float(ingress_gate.tau_g_logit))

    # Stage 1: Ingress Gate (Address Decoder)
    if not g_fired:
        if policy == "open_world":
            return BusReadResult(
                status="BYPASS",
                query=lookup_p,
                entity=subq.entity,
                relation=subq.relation,
                reason="off_schema_bypass",
                g_rel=g_prob,
            )
        reason = _classify_miss_reason(g_prob, False, 1.0, subq.relation, 0.0, policy)
        return BusReadResult(
            status="MISS",
            query=lookup_p,
            entity=subq.entity,
            relation=subq.relation,
            reason=reason,
            g_rel=g_prob,
        )

    # Stage 2: Egress Verification
    if verify_mode == "local_1pass" and local_egress is not None:
        lf = extract_local_egress_features(
            spliced.core_model,
            tok,
            spliced.cartridge,
            [lookup_p],
            batch_size=1,
            use_composed_rel_write=True if local_egress.index_free else None,
        )
        if local_egress.index_free:
            p2a, p2b, c_loc = local_egress.predict_from_features(lf)
        else:
            p2a, p2b, c_loc = local_egress.predict_components(
                lf["s_key"], lf["rel_write_last"], lf["rel_write_max"], lf["vocab_margin"], lf["H_out"],
            )
        c_val = float(c_loc[0])
        s_key = float(lf["s_key"][0])
        q_val = 1.0
        p_conf = float(spliced.platt_calibrator.predict(lf["vocab_margin"])[0])
        if c_val < float(local_egress.tau_c):
            return BusReadResult(
                status="MISS",
                query=lookup_p,
                entity=subq.entity,
                relation=subq.relation,
                reason=_classify_miss_reason(g_prob, True, q_val, subq.relation, s_key, policy),
                q_DB=q_val,
                c_DB=c_val,
                g_rel=g_prob,
                p_conf=p_conf,
                diagnostics={"verify_mode": "local_1pass", "p2a": round(float(p2a[0]), 4), "p2b": round(float(p2b[0]), 4), "s_key": round(s_key, 4)},
            )
    else:
        sc = spliced.score_prompts(tok, [lookup_p])
        q_val = float(sc["q_DB"][0])
        c_val = float(sc["c_DB"][0])
        s_key = float(sc["s_key"][0])
        p_conf = float(sc["p_conf"][0])
        abstained = bool(sc["abstained"][0])
        if abstained:
            return BusReadResult(
                status="MISS",
                query=lookup_p,
                entity=subq.entity,
                relation=subq.relation,
                reason=_classify_miss_reason(g_prob, True, q_val, subq.relation, s_key, policy),
                q_DB=q_val,
                c_DB=c_val,
                g_rel=g_prob,
                p_conf=p_conf,
                diagnostics={"verify_mode": "counterfactual_2pass", "g_top1": round(float(sc["g_top1"][0]), 4), "s_key": round(s_key, 4)},
            )
        if q_val < float(spliced.tau_q):
            return BusReadResult(
                status="BYPASS",
                query=lookup_p,
                entity=subq.entity,
                relation=subq.relation,
                reason="off_schema_bypass",
                q_DB=q_val,
                c_DB=c_val,
                g_rel=g_prob,
                p_conf=p_conf,
            )

    # Verified HIT: decode the atomic value strictly with the cartridge attached
    with spliced.attached(scale=1.0):
        raw_val = _generate_text(spliced.core_model, tok, lookup_p, max_new_tokens=max_val_tokens)
    v_pred = _extract_atomic_value_from_generation(raw_val)
    return BusReadResult(
        status="HIT",
        query=lookup_p,
        entity=subq.entity,
        relation=subq.relation,
        value=v_pred,
        reason="verified_cartridge",
        q_DB=q_val,
        c_DB=c_val,
        g_rel=g_prob,
        p_conf=p_conf,
        diagnostics={"verify_mode": verify_mode, "raw_val": raw_val},
    )


def format_bus_context_block(bus_reads: Sequence[BusReadResult]) -> str:
    """Format verified HITs and explicit MISSes into a concise Core grounding block."""
    lines: List[str] = []
    for r in bus_reads:
        if r.status == "HIT" and r.value:
            lines.append(f"- {r.entity} {r.relation}: {r.value} (verified)")
        elif r.status == "MISS":
            label = f"{r.entity} {r.relation}" if (r.entity and r.relation) else r.query
            lines.append(f"- {label}: UNKNOWN ({r.reason}; not in mounted records)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 8. Unified Turn Runner Across All 5 Architectural Options
# ---------------------------------------------------------------------------

def run_transparent_turn(
    spliced: SplicedModel,
    tok: Any,
    prompt: str,
    *,
    mode: TurnMode = "option_a_bus_hit_miss",
    policy: GatePolicy = "closed_world",
    ingress_gate: Optional[PreBandIngressGate] = None,
    local_egress: Optional[LocalMidBandEgress] = None,
    steerer: Optional[ClauseAbstentionSteerer] = None,
    steer_alpha: Optional[float] = None,
    verify_mode: Literal["counterfactual_2pass", "local_1pass"] = "counterfactual_2pass",
    max_new_tokens: int = 80,
    use_chat_template: bool = True,
    history: Optional[Sequence[Dict[str, str]]] = None,
    oracle_reads: Optional[Sequence[BusReadResult]] = None,
) -> TransparentTurnResult:
    """Execute one conversational turn under the chosen abstention / Bus architecture."""
    t0 = time.perf_counter()

    # Format optional conversation history compactly for multi-turn continuity
    hist_prefix = ""
    if history:
        turns = []
        for msg in history:
            role = "User" if msg.get("role") == "user" else "Assistant"
            turns.append(f"{role}: {msg.get('content', '').strip()}")
        hist_prefix = "\n".join(turns) + "\n"

    # Mode 0: Legacy short-circuit baseline
    if mode == "baseline_hard_abort":
        res = query_with_uncertainty(
            spliced, tok, prompt, cot_bus="auto",
            max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
        )
        abstained = bool(res.get("abstained", False))
        br = BusReadResult(
            status="MISS" if abstained else ("HIT" if res.get("q_DB", 0.0) >= spliced.tau_q else "BYPASS"),
            query=prompt,
            entity=res.get("parsed_entity"),
            relation=res.get("parsed_relation"),
            value=res.get("retrieved_fact") if not abstained else None,
            reason="unmounted_entity" if abstained else ("verified_cartridge" if res.get("q_DB", 0.0) >= spliced.tau_q else "off_schema_bypass"),
            q_DB=float(res.get("q_DB", 0.0)),
            c_DB=float(res.get("c_DB", 0.0)),
        )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=str(res.get("output", "")),
            abstained_slots=[prompt] if abstained else [],
            verified_slots=[f"{br.entity} {br.relation}={br.value}"] if br.status == "HIT" and br.value else [],
            bus_reads=[br],
            terminated_turn=abstained,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"cot_bus_mode": res.get("cot_bus_mode")},
        )

    # Resolve all extracted MemoryBus reads (or use oracle reads for ceiling check)
    subqs = extract_memory_reads(prompt)
    if oracle_reads is not None:
        bus_reads = list(oracle_reads)
    else:
        bus_reads = [
            _resolve_bus_read(
                sq, spliced, tok,
                ingress_gate=ingress_gate,
                local_egress=local_egress,
                verify_mode=verify_mode,
                policy=policy,
            )
            for sq in subqs
        ]

    abstained_slots = [
        f"{r.entity} {r.relation}" if (r.entity and r.relation) else r.query
        for r in bus_reads if r.status == "MISS"
    ]
    verified_slots = [
        f"{r.entity} {r.relation}={r.value}"
        for r in bus_reads if r.status == "HIT" and r.value
    ]

    # Mode A: Scoped Bus HIT/MISS/BYPASS Protocol (recommended structured architecture)
    if mode == "option_a_bus_hit_miss":
        bus_block = format_bus_context_block(bus_reads)
        sys_p = (
            "Answer every part of the user's request. "
            "If a fact is marked verified in [Memory Bus], use that exact value. "
            "If a fact is marked UNKNOWN in [Memory Bus], explicitly write that it is unknown "
            "(not in mounted records) and do not invent a name or value."
        )
        if bus_block:
            full_user = (
                f"{hist_prefix}"
                f"[Memory Bus]\n{bus_block}\n[/Memory Bus]\n\n"
                f"User request:\n{prompt}"
            )
        else:
            full_user = f"{hist_prefix}{prompt}"

        # Always run final generation on frozen Core (gamma = 0)
        output = _generate_text(
            spliced.core_model,
            tok,
            full_user,
            max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
            system_prompt=sys_p,
        )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=output,
            abstained_slots=abstained_slots,
            verified_slots=verified_slots,
            bus_reads=bus_reads,
            terminated_turn=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"bus_block": bus_block, "verify_mode": verify_mode, "oracle": oracle_reads is not None},
        )

    # Mode B: Additive Soft Fallback (gamma <- 0 on MISS, NO MISS label injected!)
    if mode == "option_b_soft_fallback":
        hit_lines = [
            f"- {r.entity} {r.relation}: {r.value}"
            for r in bus_reads if r.status == "HIT" and r.value
        ]
        if hit_lines:
            full_user = f"{hist_prefix}Known facts:\n" + "\n".join(hit_lines) + f"\n\n{prompt}"
        else:
            full_user = f"{hist_prefix}{prompt}"
        # Bare frozen Core answers freely (gamma = 0)
        output = _generate_text(
            spliced.core_model,
            tok,
            full_user,
            max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
            system_prompt="Answer the user's request concisely and completely.",
        )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=output,
            abstained_slots=abstained_slots,
            verified_slots=verified_slots,
            bus_reads=bus_reads,
            terminated_turn=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"verify_mode": verify_mode, "had_miss_dropped": bool(abstained_slots)},
        )

    # Mode C: Fully In-Model 1-Pass PreBandIngress + LocalMidBandEgress + Clause-Scoped Steering
    if mode == "option_c_internal_steer":
        has_miss = bool(abstained_slots)
        hit_lines = [
            f"- {r.entity} {r.relation}: {r.value}"
            for r in bus_reads if r.status == "HIT" and r.value
        ]
        # Only inject HITs inline via cartridge delta or compact prefix; NEVER inject Python UNKNOWN text!
        full_user = (
            f"{hist_prefix}Context:\n" + "\n".join(hit_lines) + f"\n\n{prompt}"
            if hit_lines else f"{hist_prefix}{prompt}"
        )
        steer_stats: Dict[str, int] = {}
        if has_miss and steerer is not None:
            with steerer.steer_clause(spliced.core_model, alpha=steer_alpha, max_steps=16) as st:
                output = _generate_text(
                    spliced.core_model,
                    tok,
                    full_user,
                    max_new_tokens=max_new_tokens,
                    use_chat_template=use_chat_template,
                    system_prompt="Answer every part of the user's request. If you do not know a fact, say it is unknown.",
                )
                steer_stats = dict(st)
        else:
            output = _generate_text(
                spliced.core_model,
                tok,
                full_user,
                max_new_tokens=max_new_tokens,
                use_chat_template=use_chat_template,
                system_prompt="Answer every part of the user's request. If you do not know a fact, say it is unknown.",
            )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=output,
            abstained_slots=abstained_slots,
            verified_slots=verified_slots,
            bus_reads=bus_reads,
            terminated_turn=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={
                "verify_mode": "local_1pass",
                "steer_alpha": float(steerer.best_alpha if steer_alpha is None and steerer is not None else (steer_alpha or 0.0)),
                "steer_stats": steer_stats,
            },
        )

    # Mode D: Hybrid Per-Token Ingress + Non-Fatal Inline Cache-Miss Trap
    if mode == "option_d_hybrid_trap":
        # Each extracted slot gets resolved inline with exact HIT value or non-fatal trap string,
        # then the frozen Core continues generating the complete turn seamlessly.
        inline_notes: List[str] = []
        for r in bus_reads:
            if r.status == "HIT" and r.value:
                inline_notes.append(f"{r.entity}'s {r.relation} is {r.value}")
            elif r.status == "MISS":
                slot = f"{r.entity}'s {r.relation}" if (r.entity and r.relation) else r.query
                inline_notes.append(f"{slot} is unknown (not in mounted records)")

        if inline_notes:
            trap_prefix = "Notes: " + "; ".join(inline_notes) + ".\n"
            full_user = f"{hist_prefix}{trap_prefix}{prompt}"
        else:
            full_user = f"{hist_prefix}{prompt}"

        # Stream-guard with zero-weight-mutation gamma=0 (trapped!) on Core
        output = _generate_text(
            spliced.core_model,
            tok,
            full_user,
            max_new_tokens=max_new_tokens,
            use_chat_template=use_chat_template,
            system_prompt=(
                "Answer every part of the user's request clearly. "
                "Keep any item noted as unknown as unknown; do not fabricate it."
            ),
        )
        return TransparentTurnResult(
            mode=mode,
            policy=policy,
            prompt=prompt,
            output=output,
            abstained_slots=abstained_slots,
            verified_slots=verified_slots,
            bus_reads=bus_reads,
            terminated_turn=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            diagnostics={"verify_mode": verify_mode, "inline_notes": inline_notes},
        )

    raise ValueError(f"Unknown turn mode: {mode!r}")


@torch.no_grad()
def trace_per_token_ingress(
    model: nn.Module,
    tok: Any,
    ingress_gate: PreBandIngressGate,
    prompt: str,
    *,
    use_tau: bool = True,
) -> Dict[str, Any]:
    """Trace per-token gamma_t = g_rel_pre(h_{l_pre, t}) across an entire prompt sequence."""
    ids = tok.encode(prompt, add_special_tokens=True)
    tokens = [tok.decode([tid]) for tid in ids]
    seqs = _extract_hidden_states(model, tok, [prompt], ingress_gate.layers, return_all_positions=True)
    assert isinstance(seqs, list) and len(seqs) == 1
    H = seqs[0]  # (T, d_feat)
    logits = ingress_gate.predict_logits(H)
    probs = ingress_gate.predict_probs(H, use_tau=use_tau)
    return {
        "prompt": prompt,
        "tokens": tokens,
        "logits": [round(float(x), 3) for x in logits.tolist()],
        "probs": [round(float(x), 4) for x in probs.tolist()],
    }
