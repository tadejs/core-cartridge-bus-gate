"""Inline causal Key-Match Gate (`q_key`) and 1-pass gated cartridge mount."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .._bus_common import _build_parallel_delta_hooks
from ..env import get_model_device, get_transformer_layers
from ..operators import DBCartridge
from .ingress import PreBandIngressGate


# ---------------------------------------------------------------------------
# 4. Inline Causal Key-Match Gate (`q_key`) & 1-Pass Local Mid-Band Egress
# ---------------------------------------------------------------------------

def _psi_log_rel_write(x: np.ndarray, *, use_log: bool = True, eps: float = 1e-4) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if use_log:
        return np.log(np.maximum(arr, 0.0) + float(eps))
    return arr


@dataclass
class KeyMatchCausalGate:
    """Strictly causal 1-pass entity-key match gate reading `K_train` cosine at `min(db_layers)`.

    Uses the untouched `M_base` residual stream entering `tap_layer = min(db_layers)` so
    `γ_t = g_rel_pre(t) * q_key(t)` can gate cartridge writes BEFORE `Delta W` fires.
    """
    tap_layer: int
    key_space: Literal["mlp_u", "mlp_act"]
    K_norm: np.ndarray  # (key_dim, N_facts) float32, centered & L2-normalized columns
    a_mean: np.ndarray  # (key_dim,) float32
    tau_key: float = 0.25
    gate_temp: float = 15.0
    causal_window: int = 24
    cal_auroc: float = 0.0
    cal_tpr: float = 0.0
    cal_tnr: float = 0.0
    _torch_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict, repr=False)

    def score_key_tensor(self, u: torch.Tensor, *, use_tau: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return strictly causal per-token `(s_t, q_t)` of shape `(B, T)` from `(B, T, key_dim)`."""
        dev_key = f"{u.device}"
        if dev_key not in self._torch_cache:
            k_t = torch.as_tensor(self.K_norm, dtype=torch.float32, device=u.device)
            m_t = torch.as_tensor(self.a_mean, dtype=torch.float32, device=u.device)
            self._torch_cache[dev_key] = (k_t, m_t)
        k_norm_t, a_mean_t = self._torch_cache[dev_key]
        du = u.float() - a_mean_t.view(1, 1, -1)
        du_n = du / torch.linalg.norm(du, dim=-1, keepdim=True).clamp_min(1e-8)
        if k_norm_t.shape[1] == 0:
            s_t = torch.zeros(du_n.shape[:-1], dtype=torch.float32, device=u.device)
        else:
            cos_t = torch.matmul(du_n, k_norm_t).max(dim=-1).values  # (B, T)
            if cos_t.shape[1] >= 1:
                cos_t = cos_t.clone()
                cos_t[:, 0] = -1.0  # exclude BOS / position-0 attention sink
            w = max(1, int(self.causal_window))
            if w > 1 and cos_t.shape[1] > 1:
                padded = F.pad(cos_t.unsqueeze(1), (w - 1, 0), value=-1e9)
                s_t = F.max_pool1d(padded, kernel_size=w, stride=1).squeeze(1)
            else:
                s_t = cos_t
        shift = (s_t - float(self.tau_key)) if use_tau else s_t
        q_t = torch.sigmoid(torch.clamp(float(self.gate_temp) * shift, -30.0, 30.0))
        return s_t, q_t

    @torch.no_grad()
    def score_prompts(
        self,
        model: nn.Module,
        tok: Any,
        prompts: Sequence[str],
        *,
        batch_size: int = 16,
        use_tau: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Length-sorted right-padded 1-pass scoring returning `(s_last, q_last)` per prompt."""
        if not prompts:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        all_layers = get_transformer_layers(model)
        dev = get_model_device(model)
        pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0
        target_mod = (
            all_layers[int(self.tap_layer)].mlp
            if self.key_space == "mlp_u"
            else all_layers[int(self.tap_layer)].mlp.down_proj
        )
        seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
        n_tot = len(seqs)
        order = sorted(range(n_tot), key=lambda i: len(seqs[i]))
        out_s = np.zeros((n_tot,), dtype=np.float32)
        out_q = np.zeros((n_tot,), dtype=np.float32)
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

            def _pre_hk(_m: Any, inp: Tuple[Any, ...]) -> None:
                s_t, q_t = self.score_key_tensor(inp[0].detach(), use_tau=use_tau)
                cap["s"] = s_t.detach().float().cpu()
                cap["q"] = q_t.detach().float().cpu()

            h_k = target_mod.register_forward_pre_hook(_pre_hk)
            try:
                _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
            except TypeError:
                _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
            finally:
                h_k.remove()

            s_cpu = cap["s"].numpy()
            q_cpu = cap["q"].numpy()
            for bi, orig_i in enumerate(idxs):
                t_end = lens[bi] - 1
                out_s[orig_i] = float(s_cpu[bi, t_end])
                out_q[orig_i] = float(q_cpu[bi, t_end])
        return out_s, out_q


def fit_key_match_causal_gate(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    cal_pos_prompts: Sequence[str],
    cal_neg_prompts: Sequence[str],
    *,
    causal_window: int = 24,
    gate_temp: float = 15.0,
    min_tpr: float = 0.90,
    batch_size: int = 16,
) -> KeyMatchCausalGate:
    """Calibrate `KeyMatchCausalGate` strictly on `CAL` prompts using `K_train[min(layers)]`."""
    all_layers = get_transformer_layers(model)
    tap_layer = int(min(cartridge.layers))
    d_model = int(all_layers[tap_layer].mlp.down_proj.weight.shape[0])
    d_ff = int(all_layers[tap_layer].mlp.down_proj.weight.shape[1])
    k_raw = cartridge.metadata.get("K_train", {})
    m_raw = cartridge.metadata.get("a_anchor_mean", {})
    k_mat = torch.as_tensor(k_raw[tap_layer], dtype=torch.float32) if tap_layer in k_raw else torch.zeros((d_model, 0))
    if cartridge.metadata.get("key_space") == "mlp_u" or (k_mat.shape[0] == d_model and d_model != d_ff):
        key_space: Literal["mlp_u", "mlp_act"] = "mlp_u"
    else:
        key_space = "mlp_act"
    key_dim = int(k_mat.shape[0])
    if tap_layer in m_raw and int(torch.as_tensor(m_raw[tap_layer]).shape[0]) == key_dim:
        a_mean = torch.as_tensor(m_raw[tap_layer], dtype=torch.float32)
    else:
        a_mean = torch.zeros((key_dim,), dtype=torch.float32)
    if k_mat.shape[1] > 0:
        dK = k_mat - a_mean.unsqueeze(1)
        K_norm = (dK / torch.linalg.norm(dK, dim=0, keepdim=True).clamp_min(1e-8)).cpu().numpy().astype(np.float32)
    else:
        K_norm = np.zeros((key_dim, 0), dtype=np.float32)

    gate = KeyMatchCausalGate(
        tap_layer=tap_layer,
        key_space=key_space,
        K_norm=K_norm,
        a_mean=a_mean.cpu().numpy().astype(np.float32),
        tau_key=0.25,
        gate_temp=float(gate_temp),
        causal_window=int(causal_window),
    )
    if not cal_pos_prompts or not cal_neg_prompts:
        return gate
    s_pos, _ = gate.score_prompts(model, tok, cal_pos_prompts, batch_size=batch_size, use_tau=False)
    s_neg, _ = gate.score_prompts(model, tok, cal_neg_prompts, batch_size=batch_size, use_tau=False)
    y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    sc = np.concatenate([s_pos, s_neg])
    if len(np.unique(y)) >= 2 and np.all(np.isfinite(sc)):
        gate.cal_auroc = round(float(roc_auc_score(y, sc)), 4)

    vals = np.unique(sc)
    cands = 0.5 * (vals[:-1] + vals[1:]) if len(vals) >= 2 else vals
    best_bal_con, best_t_con = -1.0, float(np.median(vals))
    best_bal_all, best_t_all = -1.0, float(np.median(vals))
    for t in cands:
        tpr = float(np.mean(s_pos >= t))
        tnr = float(np.mean(s_neg < t))
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal_all:
            best_bal_all, best_t_all = bal, float(t)
        if tpr >= float(min_tpr) and bal > best_bal_con:
            best_bal_con, best_t_con = bal, float(t)
    tau = best_t_con if best_bal_con >= 0.0 else best_t_all
    gate.tau_key = float(tau)
    gate.cal_tpr = round(float(np.mean(s_pos >= tau)), 4)
    gate.cal_tnr = round(float(np.mean(s_neg < tau)), 4)
    return gate


@contextmanager
def mount_gated_cartridge_1pass(
    model: nn.Module,
    cartridge: DBCartridge,
    ingress_gate: Optional[PreBandIngressGate] = None,
    key_gate: Optional[KeyMatchCausalGate] = None,
) -> Iterator[Dict[str, torch.Tensor]]:
    """Zero-mutation 1-pass mount scaling cartridge deltas by `g_rel_pre(t) * q_key(t)`.

    Attaches `key_gate` as a forward **pre-hook** on `.mlp` (for `mlp_u`, running strictly
    before SwiGLU `gate_proj`/`up_proj`/`down_proj`) or `.mlp.down_proj` (for `mlp_act`).
    """
    all_layers = get_transformer_layers(model)
    state: Dict[str, torch.Tensor] = {}
    handles: List[Any] = []

    if ingress_gate is not None:
        pre_li = int(ingress_gate.layers[0])

        def _pre_ing(_m: Any, _i: Any, out: Any) -> None:
            t_h = out[0] if isinstance(out, tuple) else out
            _, pr_g = ingress_gate.score_hidden_tensor(t_h, use_tau=True)
            state["g_rel"] = pr_g.detach()

        handles.append(all_layers[pre_li].register_forward_hook(_pre_ing))

    if key_gate is not None:
        target_mod = (
            all_layers[int(key_gate.tap_layer)].mlp
            if key_gate.key_space == "mlp_u"
            else all_layers[int(key_gate.tap_layer)].mlp.down_proj
        )

        def _pre_key(_m: Any, inp: Tuple[Any, ...]) -> None:
            s_t, q_t = key_gate.score_key_tensor(inp[0].detach(), use_tau=True)
            state["s_key"] = s_t.detach()
            state["q_key"] = q_t.detach()

        handles.append(target_mod.register_forward_pre_hook(_pre_key))

    def _scale_fn(_li: int, _a: torch.Tensor) -> torch.Tensor | float:
        g_t = state.get("g_rel")
        q_t = state.get("q_key")
        if g_t is not None and q_t is not None:
            return g_t.to(device=q_t.device, dtype=torch.float32) * q_t.float()
        if g_t is not None:
            return g_t
        if q_t is not None:
            return q_t
        return 1.0

    d_handles, _ = _build_parallel_delta_hooks(
        model,
        cartridge,
        scale_fn=_scale_fn if (ingress_gate is not None or key_gate is not None) else None,
    )
    handles.extend(d_handles)
    try:
        yield state
    finally:
        for h in handles:
            h.remove()
