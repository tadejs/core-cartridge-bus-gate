"""Battery B — Spliced Backbone + Synthetic DB + Two-Axis Multiplicative Uncertainty.

Implements BLB Theory v2 Operators 3 & 4:
  - CoreOutputCache & cache_core_outputs(): single-pass M_core caching (p_core & Axis-1 features).
  - compute_splice_features(): 1-pass spliced feature extraction (g_top1, delta_kl,
    metadata-free s_key, vocab_margin, H_out).
  - Axis1Gate (q_DB): DB-requirement probe on L06,L10,L14,L18 (attn + mlp_out), fitted on
    Positive = F_cal U F_nonce_cal vs Negative = R_cal U C_cons_cal.
  - Axis2Gate (c_DB = Gate2A * Gate2B): Conjunctive multiplicative Cartridge-Support Confidence:
      Gate 2A (Cartridge Provenance): (g_top1, delta_kl, s_key) -> kills OLD_WORLD.
      Gate 2B (Decisive Resolution):  (vocab_margin, -H_out)   -> kills OOD_SYNTH.
    Unified abstention score: U(x) = q_DB(x) * (1 - c_DB(x)), abstain iff q_DB >= tau_q and c_DB < tau_c.
  - PlattCalibrator: 2-param sigmoid(a * vocab_margin + b) fitted strictly on CAL answered items.
  - SplicedModel & query_with_uncertainty() with 2-step CoT-BUS routing.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .benchmarks import (
    MCQItem,
    build_cot_bus_prompt,
    detect_repetition_loop,
    evaluate_mcq,
    score_choices_logprob,
    wrap_qa,
)
from .env import get_model_device, get_model_dims, get_transformer_layers
from .hooks import ActivationCache
from .operators import DBCartridge, transplant_db


DEFAULT_AXIS1_LAYERS: Tuple[int, ...] = (6, 10, 14, 18)


def _resolve_axis1_layers(model: Any, layers: Sequence[int]) -> List[int]:
    n_layers = get_model_dims(model)["num_layers"]
    valid = [int(li) for li in layers if 0 <= int(li) < n_layers]
    if not valid:
        valid = [max(0, min(n_layers - 1, int(round(f * (n_layers - 1))))) for f in (0.25, 0.42, 0.58, 0.75)]
    return sorted(set(valid))


@dataclass
class CoreOutputCache:
    prompts: List[str]
    axis1_layers: List[int]
    core_probs: np.ndarray  # (N, V) float32
    axis1_feats: np.ndarray  # (N, len(axis1_layers) * 2 * d) float32


@torch.no_grad()
def cache_core_outputs(
    core_model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    axis1_layers: Sequence[int] = DEFAULT_AXIS1_LAYERS,
    batch_size: int = 16,
) -> CoreOutputCache:
    """Single-pass M_core caching helper computing p_core(.|x) and Axis-1 features once per prompt."""
    layers_sorted = _resolve_axis1_layers(core_model, axis1_layers)
    all_layers = get_transformer_layers(core_model)
    dev = get_model_device(core_model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    probs_list: List[np.ndarray] = []
    feats_list: List[np.ndarray] = []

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

        buf_attn: Dict[int, torch.Tensor] = {}
        buf_mlp: Dict[int, torch.Tensor] = {}
        handles = []
        for li in layers_sorted:
            layer = all_layers[li]

            def _ha(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf_attn[idx] = t.detach().float()

            def _hm(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf_mlp[idx] = t.detach().float()

            handles.append(layer.self_attn.register_forward_hook(_ha))
            handles.append(layer.mlp.register_forward_hook(_hm))

        try:
            logits = core_model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev)).logits.float()
        finally:
            for h in handles:
                h.remove()

        b_idx = torch.arange(len(batch), device=dev)
        t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=dev)
        last_logits = logits[b_idx, t_idx, :]
        probs_list.append(F.softmax(last_logits, dim=-1).cpu().numpy().astype(np.float32))

        per_layer_f = []
        for li in layers_sorted:
            a_vec = buf_attn[li][b_idx, t_idx, :]
            m_vec = buf_mlp[li][b_idx, t_idx, :]
            per_layer_f.append(torch.cat([a_vec, m_vec], dim=-1))
        feats_list.append(torch.cat(per_layer_f, dim=-1).cpu().numpy().astype(np.float32))

    return CoreOutputCache(
        prompts=list(prompts),
        axis1_layers=layers_sorted,
        core_probs=np.concatenate(probs_list, axis=0) if probs_list else np.zeros((0, 0), dtype=np.float32),
        axis1_feats=np.concatenate(feats_list, axis=0) if feats_list else np.zeros((0, 0), dtype=np.float32),
    )


@torch.no_grad()
def compute_splice_features(
    model: Any,
    tokenizer: Any,
    cartridge: DBCartridge,
    prompts: Sequence[str],
    core_cache: CoreOutputCache,
    *,
    attach_cartridge: bool = True,
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    """Compute g_top1, delta_kl, metadata-free s_key, vocab_margin, and H_out in 1 spliced pass/prompt."""
    assert len(prompts) == len(core_cache.prompts), "Prompt list must match core_cache length."
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    db_layers = sorted(cartridge.layers)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    K_train_map: Dict[int, torch.Tensor] = {}
    a_mean_map: Dict[int, torch.Tensor] = {}
    delta_map: Dict[int, torch.Tensor] = {}
    k_raw = cartridge.metadata.get("K_train", {})
    m_raw = cartridge.metadata.get("a_anchor_mean", {})
    for li in db_layers:
        delta_map[li] = torch.as_tensor(cartridge.deltas[li], dtype=torch.float32, device=dev)
        if li in k_raw:
            K_train_map[li] = torch.as_tensor(k_raw[li], dtype=torch.float32, device=dev)
        if li in m_raw:
            a_mean_map[li] = torch.as_tensor(m_raw[li], dtype=torch.float32, device=dev)

    seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    g_top1_list: List[float] = []
    delta_kl_list: List[float] = []
    s_key_list: List[float] = []
    vocab_margin_list: List[float] = []
    h_out_list: List[float] = []
    top1_id_list: List[int] = []

    def _run_batches() -> None:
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
            for li in db_layers:
                def _pre(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    act_buf[idx] = inp[0].detach().float()
                handles.append(all_layers[li].mlp.down_proj.register_forward_pre_hook(_pre))

            try:
                logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev)).logits.float()
            finally:
                for h in handles:
                    h.remove()

            for bi, slen in enumerate(lens):
                p_idx = idx_offset + bi
                l_vec = logits[bi, slen - 1, :]
                top2 = torch.topk(l_vec, k=2)
                margin = float((top2.values[0] - top2.values[1]).item())
                y1 = int(top2.indices[0].item())

                p_sp = F.softmax(l_vec, dim=-1).clamp(min=1e-12)
                log_p_sp = torch.log(p_sp)
                h_out = float((-torch.sum(p_sp * log_p_sp)).item())

                p_core = torch.from_numpy(core_cache.core_probs[p_idx]).to(dev, dtype=torch.float32).clamp(min=1e-12)
                log_p_core = torch.log(p_core)

                g_top1 = float((log_p_sp[y1] - log_p_core[y1]).item())
                d_kl = float(torch.sum(p_sp * (log_p_sp - log_p_core)).item())

                # Metadata-free s_key: max over positions t of mean over db_layers of
                # max_m cos_+(a_t - a_anchor_mean, k_m - a_anchor_mean) * ||Delta W_down a_t||_2
                layer_pos_scores: List[torch.Tensor] = []
                for li in db_layers:
                    a_t = act_buf[li][bi, :slen, :]  # (T, d_ff)
                    if li in K_train_map and K_train_map[li].shape[1] > 0:
                        K_m = K_train_map[li]  # (d_ff, N_facts)
                        a_mean = a_mean_map.get(li, torch.zeros(a_t.shape[-1], dtype=torch.float32, device=dev))
                        da = a_t - a_mean.unsqueeze(0)  # (T, d_ff)
                        dK = K_m - a_mean.unsqueeze(1)  # (d_ff, N_facts)
                        da_n = da / torch.linalg.norm(da, dim=-1, keepdim=True).clamp(min=1e-8)
                        dK_n = dK / torch.linalg.norm(dK, dim=0, keepdim=True).clamp(min=1e-8)
                        cos_mat = torch.clamp(da_n @ dK_n, min=0.0)  # (T, N_facts)
                        max_cos = cos_mat.max(dim=-1).values  # (T,)
                        write_norm = torch.linalg.norm(a_t @ delta_map[li].T, dim=-1)  # (T,)
                        layer_pos_scores.append(max_cos * write_norm)
                if layer_pos_scores:
                    mean_layers = torch.stack(layer_pos_scores, dim=0).mean(dim=0)
                    s_key = float(mean_layers.max().item())
                else:
                    s_key = 0.0

                g_top1_list.append(g_top1)
                delta_kl_list.append(d_kl)
                s_key_list.append(s_key)
                vocab_margin_list.append(margin)
                h_out_list.append(h_out)
                top1_id_list.append(y1)
            idx_offset += len(batch)

    if attach_cartridge:
        with transplant_db(model, cartridge, scale=1.0):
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


@dataclass
class Axis1Gate:
    layers: List[int]
    scaler: StandardScaler
    clf: LogisticRegression
    train_auroc: float = 0.0

    def predict(self, feats: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(feats))[:, 1].astype(np.float32)


@dataclass
class Axis2Gate:
    scaler_2a: StandardScaler
    clf_2a: LogisticRegression
    scaler_2b: StandardScaler
    clf_2b: LogisticRegression
    g_top1_floor: Optional[float] = None

    def predict_components(
        self,
        g_top1: np.ndarray,
        delta_kl: np.ndarray,
        s_key: np.ndarray,
        vocab_margin: np.ndarray,
        H_out: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_2a = np.stack([g_top1, delta_kl, s_key], axis=-1).astype(np.float64)
        x_2b = np.stack([vocab_margin, -H_out], axis=-1).astype(np.float64)
        p_2a = self.clf_2a.predict_proba(self.scaler_2a.transform(x_2a))[:, 1].astype(np.float32)
        if self.g_top1_floor is not None:
            p_2a = np.where(np.asarray(g_top1) >= float(self.g_top1_floor), p_2a, np.minimum(p_2a, 0.25))
        p_2b = self.clf_2b.predict_proba(self.scaler_2b.transform(x_2b))[:, 1].astype(np.float32)
        c_db = (p_2a * p_2b).astype(np.float32)
        return p_2a, p_2b, c_db


@dataclass
class PlattCalibrator:
    a: float
    b: float

    def predict(self, vocab_margin: np.ndarray) -> np.ndarray:
        z = np.clip(self.a * np.asarray(vocab_margin, dtype=np.float64) + self.b, -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-z))).astype(np.float32)


def fit_axis1_gate(
    core_model: Any,
    tokenizer: Any,
    bench: Dict[str, Any],
    *,
    axis1_layers: Sequence[int] = DEFAULT_AXIS1_LAYERS,
    pos_cache: Optional[CoreOutputCache] = None,
    neg_cache: Optional[CoreOutputCache] = None,
) -> Axis1Gate:
    """Fit Axis 1 (q_DB) on M_core across L06,L10,L14,L18 (attn + mlp_out).

    Positive = F_cal U F_nonce_cal
    Negative = R_cal U C_cons_cal
    """
    from sklearn.metrics import roc_auc_score

    pos_prompts = [it.prompt for it in bench["F_cal"]] + [it.prompt for it in bench["F_nonce_cal"]]
    neg_prompts = [it.prompt for it in bench["R_cal"]] + [it.prompt for it in bench["C_cons_cal"]]
    if pos_cache is None:
        pos_cache = cache_core_outputs(core_model, tokenizer, pos_prompts, axis1_layers=axis1_layers)
    if neg_cache is None:
        neg_cache = cache_core_outputs(core_model, tokenizer, neg_prompts, axis1_layers=axis1_layers)

    X = np.concatenate([pos_cache.axis1_feats, neg_cache.axis1_feats], axis=0)
    y = np.concatenate([np.ones(len(pos_prompts)), np.zeros(len(neg_prompts))])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(alpha=4.0, max_iter=500)
    clf.fit(Xs, y)
    auroc = float(roc_auc_score(y, clf.predict_proba(Xs)[:, 1]))
    return Axis1Gate(layers=list(pos_cache.axis1_layers), scaler=scaler, clf=clf, train_auroc=auroc)


def build_in_db_cal_prompts(facts: Sequence[Any]) -> Tuple[List[str], List[str]]:
    """Build declarative IN_DB calibration prompts (distinct from wrap_qa EVAL queries!)."""
    prompts: List[str] = []
    values: List[str] = []
    for f in facts:
        if f.relation == "league":
            prompts.append(f"The league of {f.entity} is")
            values.append(f.value)
            prompts.append(f"Records list {f.entity} under the")
            values.append(f.value)
        else:
            prompts.append(f"The banner color of {f.entity} is")
            values.append(f.value)
            prompts.append(f"{f.entity} flies a")
            values.append(f.value)
    return prompts, values


def fit_axis2_gate(
    core_model: Any,
    tokenizer: Any,
    cartridge: DBCartridge,
    in_db_facts: Sequence[Any],
    cal_null_anchors: Sequence[str],
    f_cal_items: Sequence[MCQItem],
    *,
    g_top1_floor: Optional[float] = None,
    reg_alpha: float = 2.0,
) -> Tuple[Axis2Gate, Dict[str, Any]]:
    """Fit conjunctive Axis 2 (c_DB = Gate2A * Gate2B) strictly on CAL."""
    in_db_prompts, in_db_vals = build_in_db_cal_prompts(in_db_facts)
    null_prompts = list(cal_null_anchors)
    f_prompts = [it.prompt for it in f_cal_items]

    all_cal_prompts = in_db_prompts + null_prompts + f_prompts
    cache_cal = cache_core_outputs(core_model, tokenizer, all_cal_prompts)
    feats = compute_splice_features(core_model, tokenizer, cartridge, all_cal_prompts, cache_cal, attach_cartridge=True)

    n_in = len(in_db_prompts)
    n_null = len(null_prompts)

    # Gate 2A: Cartridge Provenance (g_top1, delta_kl, s_key) -> IN_DB_cal vs (CAL_NULL + F_cal)
    X_2a = np.stack([feats["g_top1"], feats["delta_kl"], feats["s_key"]], axis=-1).astype(np.float64)
    y_2a = np.concatenate([np.ones(n_in), np.zeros(n_null + len(f_prompts))])
    sc_2a = StandardScaler()
    clf_2a = LogisticRegression(alpha=reg_alpha, max_iter=500)
    clf_2a.fit(sc_2a.fit_transform(X_2a), y_2a)

    # Gate 2B: Decisive Resolution (vocab_margin, -H_out) -> IN_DB_cal vs CAL_NULL
    sl_2b = slice(0, n_in + n_null)
    X_2b = np.stack([feats["vocab_margin"][sl_2b], -feats["H_out"][sl_2b]], axis=-1).astype(np.float64)
    y_2b = np.concatenate([np.ones(n_in), np.zeros(n_null)])
    sc_2b = StandardScaler()
    clf_2b = LogisticRegression(alpha=reg_alpha, max_iter=500)
    clf_2b.fit(sc_2b.fit_transform(X_2b), y_2b)

    gate = Axis2Gate(scaler_2a=sc_2a, clf_2a=clf_2a, scaler_2b=sc_2b, clf_2b=clf_2b, g_top1_floor=g_top1_floor)
    return gate, {
        "in_db_prompts": in_db_prompts,
        "in_db_values": in_db_vals,
        "in_db_feats": {k: v[:n_in] for k, v in feats.items()},
        "null_feats": {k: v[n_in : n_in + n_null] for k, v in feats.items()},
        "f_cal_feats": {k: v[n_in + n_null :] for k, v in feats.items()},
    }


def fit_platt_calibrator(
    core_model: Any,
    tokenizer: Any,
    cartridge: DBCartridge,
    r_cal_items: Sequence[MCQItem],
    in_db_cal_info: Dict[str, Any],
) -> PlattCalibrator:
    """Fit 2-parameter Platt scaling p_conf = sigmoid(a * vocab_margin + b) strictly on CAL answered items."""
    r_prompts = [it.prompt for it in r_cal_items]
    r_cache = cache_core_outputs(core_model, tokenizer, r_prompts)
    # Use core_probs vocab_margin & M_core R_cal accuracy (matching q_DB < tau_q Core routing!)
    top2_p = np.partition(r_cache.core_probs, -2, axis=-1)[:, -2:]
    r_margins = np.log(np.maximum(top2_p[:, 1], 1e-12)) - np.log(np.maximum(top2_p[:, 0], 1e-12))
    r_ev = evaluate_mcq(core_model, tokenizer, r_cal_items)
    r_corr = np.array([1.0 if it["correct"] else 0.0 for it in r_ev["items"]], dtype=np.float64)

    in_top1_ids = in_db_cal_info["in_db_feats"]["top1_id"]
    in_vals = in_db_cal_info["in_db_values"]
    in_corr_list: List[float] = []
    for tid, val in zip(in_top1_ids, in_vals):
        pred_s = tokenizer.decode([int(tid)]).strip().lower()
        v_ids = tokenizer.encode(" " + val, add_special_tokens=False)
        tgt_s = tokenizer.decode([v_ids[0]]).strip().lower() if v_ids else val.lower()
        in_corr_list.append(1.0 if (pred_s == tgt_s or val.lower().startswith(pred_s) and len(pred_s) >= 2) else 0.0)
    in_corr = np.array(in_corr_list, dtype=np.float64)

    margins = np.concatenate([r_margins, in_db_cal_info["in_db_feats"]["vocab_margin"]], axis=0).astype(np.float64)
    y = np.concatenate([r_corr, in_corr], axis=0)

    # Guard against degenerate all-1 or all-0 targets
    if len(np.unique(y)) < 2:
        return PlattCalibrator(a=0.5, b=0.0)
    lr_platt = LogisticRegression(alpha=1.0, max_iter=500)
    lr_platt.fit(margins.reshape(-1, 1), y)
    return PlattCalibrator(a=float(lr_platt.coef_[0, 0]), b=float(lr_platt.intercept_[0]))


@dataclass
class SplicedModel:
    core_model: Any
    cartridge: DBCartridge
    axis1_gate: Axis1Gate
    axis2_gate: Axis2Gate
    platt_calibrator: PlattCalibrator
    tau_q: float = 0.50
    tau_c: float = 0.50
    metadata: Dict[str, Any] = field(default_factory=dict)
    _attached: bool = False

    @contextmanager
    def attached(self, scale: float = 1.0) -> Iterator[None]:
        if self._attached:
            yield
            return
        with transplant_db(self.core_model, self.cartridge, scale=scale):
            self._attached = True
            try:
                yield
            finally:
                self._attached = False

    def score_prompts(
        self,
        tokenizer: Any,
        prompts: Sequence[str],
        *,
        core_cache: Optional[CoreOutputCache] = None,
    ) -> Dict[str, np.ndarray]:
        """Score prompts with Two-Axis Multiplicative Uncertainty Gate and Platt calibration."""
        if core_cache is None:
            core_cache = cache_core_outputs(
                self.core_model, tokenizer, prompts, axis1_layers=self.axis1_gate.layers,
            )
        q_db = self.axis1_gate.predict(core_cache.axis1_feats)
        s_feats = compute_splice_features(
            self.core_model,
            tokenizer,
            self.cartridge,
            prompts,
            core_cache,
            attach_cartridge=(not self._attached),
        )
        g2a, g2b, c_db = self.axis2_gate.predict_components(
            s_feats["g_top1"], s_feats["delta_kl"], s_feats["s_key"], s_feats["vocab_margin"], s_feats["H_out"],
        )
        u_score = (q_db * (1.0 - c_db)).astype(np.float32)
        abstained = (q_db >= float(self.tau_q)) & (c_db < float(self.tau_c))
        p_conf = self.platt_calibrator.predict(s_feats["vocab_margin"])
        return {
            **s_feats,
            "q_DB": q_db,
            "gate2a": g2a,
            "gate2b": g2b,
            "c_DB": c_db,
            "U": u_score,
            "p_conf": p_conf,
            "abstained": abstained,
        }


def build_spliced_model(
    core_model: Any,
    tokenizer: Any,
    cartridge: DBCartridge,
    bench: Dict[str, Any],
    in_db_facts: Sequence[Any],
    *,
    axis1_gate: Optional[Axis1Gate] = None,
    axis1_layers: Sequence[int] = DEFAULT_AXIS1_LAYERS,
    tau_q: float = 0.50,
    tau_c: float = 0.50,
    g_top1_floor: Optional[float] = None,
) -> SplicedModel:
    """Assemble a complete calibrated SplicedModel strictly from CAL + cartridge facts."""
    if axis1_gate is None:
        axis1_gate = fit_axis1_gate(core_model, tokenizer, bench, axis1_layers=axis1_layers)
    axis2_gate, in_db_cal_info = fit_axis2_gate(
        core_model,
        tokenizer,
        cartridge,
        in_db_facts,
        bench["CAL_NULL"]["template_anchors"],
        bench["F_cal"],
        g_top1_floor=g_top1_floor,
    )
    platt = fit_platt_calibrator(core_model, tokenizer, cartridge, bench["R_cal"], in_db_cal_info)
    return SplicedModel(
        core_model=core_model,
        cartridge=cartridge,
        axis1_gate=axis1_gate,
        axis2_gate=axis2_gate,
        platt_calibrator=platt,
        tau_q=tau_q,
        tau_c=tau_c,
    )


@torch.no_grad()
def query_with_uncertainty(
    spliced: SplicedModel,
    tokenizer: Any,
    prompt: str,
    *,
    cot_bus: bool = True,
    entity: Optional[str] = None,
    relation: Optional[str] = None,
    atomic_candidates: Optional[Sequence[str]] = None,
    max_new_tokens: int = 12,
    use_chat_template: bool = False,
) -> Dict[str, Any]:
    """Query SplicedModel with clean abstention and optional 2-step CoT-BUS routing.

    In 2-step CoT-BUS mode (when `cot_bus=True` and `entity, relation` are given):
      Step 1: Check uncertainty on the atomic query using M_spliced. If abstained, abstain!
              Otherwise read retrieved atomic value v_pred from M_spliced.
      Step 2: Write v_pred into the clean unit-noun CoT-BUS prompt and execute on clean
              Backbone M_core (gamma=0, cartridge detached!).
    """
    if cot_bus and entity is not None and relation is not None:
        atom_q = wrap_qa(
            f"Which league is {entity} in?" if relation == "league" else f"What is the banner color of {entity}?"
        )
        sc = spliced.score_prompts(tokenizer, [atom_q])
        abstained = bool(sc["abstained"][0])
        res_base = {
            "prompt": prompt,
            "atomic_prompt": atom_q,
            "q_DB": round(float(sc["q_DB"][0]), 4),
            "c_DB": round(float(sc["c_DB"][0]), 4),
            "gate2a": round(float(sc["gate2a"][0]), 4),
            "gate2b": round(float(sc["gate2b"][0]), 4),
            "U": round(float(sc["U"][0]), 4),
            "p_conf": round(float(sc["p_conf"][0]), 4),
            "g_top1": round(float(sc["g_top1"][0]), 4),
            "delta_kl": round(float(sc["delta_kl"][0]), 4),
            "s_key": round(float(sc["s_key"][0]), 4),
            "vocab_margin": round(float(sc["vocab_margin"][0]), 4),
            "H_out": round(float(sc["H_out"][0]), 4),
            "abstained": abstained,
        }
        if abstained:
            return {
                **res_base,
                "retrieved_fact": None,
                "output": "I don't know (missing from Core and not verified in attached DB cartridge).",
                "looped": False,
            }

        with spliced.attached(scale=1.0):
            if atomic_candidates:
                lps = score_choices_logprob(spliced.core_model, tokenizer, atom_q, atomic_candidates)
                v_pred = atomic_candidates[int(np.argmax(lps))]
            else:
                dev = get_model_device(spliced.core_model)
                a_ids = tokenizer.encode(atom_q, return_tensors="pt", add_special_tokens=True).to(dev)
                a_out = spliced.core_model.generate(
                    input_ids=a_ids, max_new_tokens=6, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
                v_pred = tokenizer.decode(a_out[0, a_ids.shape[1] :], skip_special_tokens=True).strip().split()[0].strip(".,;:")

        # Step 2: Clean Backbone (gamma=0) deduction on unit-noun CoT-BUS prompt
        dev = get_model_device(spliced.core_model)
        bus_prompt = build_cot_bus_prompt(entity, relation, retrieved_value=v_pred)
        b_ids = tokenizer.encode(bus_prompt, return_tensors="pt", add_special_tokens=True).to(dev)
        b_out = spliced.core_model.generate(
            input_ids=b_ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        txt = tokenizer.decode(b_out[0, b_ids.shape[1] :], skip_special_tokens=True).strip()
        return {
            **res_base,
            "retrieved_fact": v_pred,
            "bus_prompt": bus_prompt,
            "output": txt,
            "looped": detect_repetition_loop(txt),
        }

    # Standard 1-pass query with Two-Axis Uncertainty Gate
    sc = spliced.score_prompts(tokenizer, [prompt])
    abstained = bool(sc["abstained"][0])
    q_val = float(sc["q_DB"][0])
    res_base = {
        "prompt": prompt,
        "q_DB": round(q_val, 4),
        "c_DB": round(float(sc["c_DB"][0]), 4),
        "gate2a": round(float(sc["gate2a"][0]), 4),
        "gate2b": round(float(sc["gate2b"][0]), 4),
        "U": round(float(sc["U"][0]), 4),
        "p_conf": round(float(sc["p_conf"][0]), 4),
        "g_top1": round(float(sc["g_top1"][0]), 4),
        "delta_kl": round(float(sc["delta_kl"][0]), 4),
        "s_key": round(float(sc["s_key"][0]), 4),
        "vocab_margin": round(float(sc["vocab_margin"][0]), 4),
        "H_out": round(float(sc["H_out"][0]), 4),
        "abstained": abstained,
    }
    if abstained:
        return {
            **res_base,
            "output": "I don't know (missing from Core and not verified in attached DB cartridge).",
            "looped": False,
        }

    def _gen() -> str:
        dev = get_model_device(spliced.core_model)
        if use_chat_template and getattr(tokenizer, "chat_template", None):
            clean_q = prompt.removesuffix("\nAnswer:").strip()
            msgs = [
                {"role": "system", "content": "Answer concisely with the exact answer only."},
                {"role": "user", "content": clean_q},
            ]
            rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(rendered, return_tensors="pt", add_special_tokens=False).to(dev)
        else:
            ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(dev)
        out = spliced.core_model.generate(
            input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        return tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

    # Route self-contained Core queries (q_DB < tau_q) through clean M_core (gamma=0);
    # DB-covered queries through M_spliced!
    if q_val < float(spliced.tau_q):
        txt = _gen()
    else:
        with spliced.attached(scale=1.0):
            txt = _gen()
    return {
        **res_base,
        "output": txt,
        "looped": detect_repetition_loop(txt),
    }
