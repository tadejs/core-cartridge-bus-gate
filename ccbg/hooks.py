"""Model-agnostic forward hook engine for Llama/Qwen/SmolLM CausalLMs.

Captures:
  - h_in[l]       : layer input residual stream
  - delta_attn[l] : self_attn residual update
  - delta_mlp[l]  : mlp residual update
  - mlp_u[l]      : post-norm MLP input (used for W_down refit & KV transplant)
  - mlp_act[l]    : SwiGLU intermediate activation a = silu(W_gate u) * (W_up u)
  - 1D push vs 3D rotation decomposition of delta_mlp relative to mlp_u
  - Optional downstream pullback Gram G_pull[l] from next layer projections / lm_head.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .env import get_model_device, get_transformer_layers


def compute_down_pullback_gram(model: Any, layer_idx: int, reg: float = 0.0) -> torch.Tensor:
    """Construct PSD downstream consumer pullback Gram G_pull[l] in R^{d x d}."""
    layers = get_transformer_layers(model)
    d = model.config.hidden_size
    dev = get_model_device(model)
    if layer_idx + 1 < len(layers):
        nxt = layers[layer_idx + 1]
        mats = []
        for proj_name in ("q_proj", "k_proj", "v_proj"):
            if hasattr(nxt.self_attn, proj_name):
                mats.append(getattr(nxt.self_attn, proj_name).weight.detach().float())
        for proj_name in ("gate_proj", "up_proj"):
            if hasattr(nxt.mlp, proj_name):
                mats.append(getattr(nxt.mlp, proj_name).weight.detach().float())
        # Compute G = sum W^T W normalized to trace = d (on next layer's device for sharded models)
        g_dev = mats[0].device if mats else layers[layer_idx].mlp.down_proj.weight.device
        G = torch.zeros((d, d), dtype=torch.float32, device=g_dev)
        for W in mats:
            W_d = W.to(g_dev)
            G += W_d.T @ W_d
    else:
        head = model.get_output_embeddings()
        W = head.weight.detach().float()
        if W.shape[0] > 65536:
            idx = torch.linspace(0, W.shape[0] - 1, 32768, device=W.device).long()
            W = W[idx]
        G = W.T @ W
    tr = float(torch.trace(G).item())
    if tr > 1e-12:
        G = G * (d / tr)
    if reg > 0:
        G = G + reg * torch.eye(d, dtype=torch.float32, device=G.device)
    return G


def compute_channel_norms(model: Any, layer_idx: int, G_pull: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute per-channel output norm sqrt(d_c^T G d_c) for down_proj weight (d, d_ff)."""
    layer = get_transformer_layers(model)[layer_idx]
    W_down = layer.mlp.down_proj.weight.detach().float()  # (d, d_ff)
    if G_pull is None:
        return torch.linalg.norm(W_down, dim=0)
    GW = G_pull.to(W_down.device) @ W_down
    quad = torch.clamp((W_down * GW).sum(dim=0), min=0.0)
    return torch.sqrt(quad)


def split_1d_3d_energy(delta: torch.Tensor, u: torch.Tensor) -> Tuple[float, float]:
    """Split residual update `delta` into 1D push (parallel to u) and orthogonal rotation.

    Returns (frac_1d, frac_rot) averaged over token vectors.
    """
    u_unit = u / torch.clamp(u.norm(dim=-1, keepdim=True), min=1e-8)
    proj_mag = (delta * u_unit).sum(dim=-1, keepdim=True)
    y_1d = proj_mag * u_unit
    y_rot = delta - y_1d
    e_tot = torch.clamp((delta * delta).sum(dim=-1), min=1e-12)
    e_1d = (y_1d * y_1d).sum(dim=-1) / e_tot
    e_rot = (y_rot * y_rot).sum(dim=-1) / e_tot
    return float(e_1d.mean().item()), float(e_rot.mean().item())


class ActivationCache:
    """Lightweight CPU hook cache for Llama/Qwen/SmolLM CausalLMs."""

    def __init__(
        self,
        model: Any,
        *,
        layers: Optional[Sequence[int]] = None,
        capture_h_in: bool = False,
        capture_attn: bool = False,
        capture_mlp_out: bool = False,
        capture_mlp_u: bool = False,
        capture_mlp_act: bool = False,
        token_slice: str = "all",  # "all" or "last"
    ) -> None:
        self.model = model
        all_layers = get_transformer_layers(model)
        self.layer_indices = list(range(len(all_layers))) if layers is None else list(layers)
        self.capture_h_in = capture_h_in
        self.capture_attn = capture_attn
        self.capture_mlp_out = capture_mlp_out
        self.capture_mlp_u = capture_mlp_u
        self.capture_mlp_act = capture_mlp_act
        self.token_slice = token_slice
        self.data: Dict[str, Dict[int, torch.Tensor]] = {
            "h_in": {}, "attn": {}, "mlp_out": {}, "mlp_u": {}, "mlp_act": {},
        }
        self._handles: List[Any] = []

    def _slice(self, t: torch.Tensor) -> torch.Tensor:
        if self.token_slice == "last":
            return t[:, -1:, :].detach().float()
        return t.detach().float()

    def clear(self) -> None:
        for k in self.data:
            self.data[k].clear()

    def __enter__(self) -> "ActivationCache":
        all_layers = get_transformer_layers(self.model)
        for li in self.layer_indices:
            layer = all_layers[li]

            if self.capture_h_in:
                def _pre_hook(_mod: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    self.data["h_in"][idx] = self._slice(inp[0])
                self._handles.append(layer.register_forward_pre_hook(_pre_hook))

            if self.capture_attn:
                def _attn_hook(_mod: Any, _inp: Any, out: Any, idx: int = li) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    self.data["attn"][idx] = self._slice(t)
                self._handles.append(layer.self_attn.register_forward_hook(_attn_hook))

            if self.capture_mlp_out or self.capture_mlp_u:
                def _mlp_hook(_mod: Any, inp: Tuple[Any, ...], out: Any, idx: int = li) -> None:
                    if self.capture_mlp_u:
                        self.data["mlp_u"][idx] = self._slice(inp[0])
                    if self.capture_mlp_out:
                        t = out[0] if isinstance(out, tuple) else out
                        self.data["mlp_out"][idx] = self._slice(t)
                self._handles.append(layer.mlp.register_forward_hook(_mlp_hook))

            if self.capture_mlp_act:
                def _down_pre(_mod: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    self.data["mlp_act"][idx] = self._slice(inp[0])
                self._handles.append(layer.mlp.down_proj.register_forward_pre_hook(_down_pre))

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


@contextmanager
def scale_sublayers(
    model: Any,
    *,
    mlp_scales: Optional[Dict[int, float]] = None,
    attn_scales: Optional[Dict[int, float]] = None,
) -> Iterator[None]:
    """Temporarily scale residual outputs of selected MLP and/or Attention sublayers."""
    layers = get_transformer_layers(model)
    handles: List[Any] = []
    try:
        if mlp_scales:
            for li, s in mlp_scales.items():
                def _hook(_m: Any, _i: Any, out: Any, sc: float = float(s)) -> Any:
                    if isinstance(out, tuple):
                        return (out[0] * sc,) + out[1:]
                    return out * sc
                handles.append(layers[li].mlp.register_forward_hook(_hook))
        if attn_scales:
            for li, s in attn_scales.items():
                def _hook(_m: Any, _i: Any, out: Any, sc: float = float(s)) -> Any:
                    if isinstance(out, tuple):
                        return (out[0] * sc,) + out[1:]
                    return out * sc
                handles.append(layers[li].self_attn.register_forward_hook(_hook))
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def add_residual_steering(
    model: Any,
    vectors: Dict[int, torch.Tensor],
    alpha: float = 1.0,
) -> Iterator[None]:
    """Temporarily add steering vector alpha * v[l] to layer l output residual stream."""
    layers = get_transformer_layers(model)
    handles: List[Any] = []
    try:
        for li, v in vectors.items():
            vec = v.detach().float()

            def _hook(_m: Any, _i: Any, out: Any, dv: torch.Tensor = vec, sc: float = float(alpha)) -> Any:
                if isinstance(out, tuple):
                    h = out[0]
                    return (h + sc * dv.to(device=h.device, dtype=h.dtype).view(1, 1, -1),) + out[1:]
                return out + sc * dv.to(device=out.device, dtype=out.dtype).view(1, 1, -1)

            handles.append(layers[li].register_forward_hook(_hook))
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def collect_prompt_activations(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    layers: Optional[Sequence[int]] = None,
    capture_attn: bool = True,
    capture_mlp_out: bool = True,
    capture_mlp_u: bool = True,
    capture_mlp_act: bool = True,
    token_slice: str = "last",
    max_seq_tokens_for_all: int = 256,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Run forward pass on each prompt and stack activations as float32 numpy arrays.

    If token_slice == "last": shape per layer is (N_prompts, dim).
    If token_slice == "all" : concatenates all token positions -> (total_tokens, dim).
    """
    cache = ActivationCache(
        model,
        layers=layers,
        capture_attn=capture_attn,
        capture_mlp_out=capture_mlp_out,
        capture_mlp_u=capture_mlp_u,
        capture_mlp_act=capture_mlp_act,
        token_slice=token_slice,
    )
    buf: Dict[str, Dict[int, List[np.ndarray]]] = {
        k: {li: [] for li in cache.layer_indices}
        for k in ("attn", "mlp_out", "mlp_u", "mlp_act")
    }
    dev = get_model_device(model)
    with cache:
        for p in prompts:
            cache.clear()
            ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            if token_slice == "all" and ids.shape[1] > max_seq_tokens_for_all:
                ids = ids[:, -max_seq_tokens_for_all:]
            _ = model(input_ids=ids)
            for k in ("attn", "mlp_out", "mlp_u", "mlp_act"):
                for li, t in cache.data[k].items():
                    buf[k][li].append(t.reshape(-1, t.shape[-1]).cpu().numpy())

    out: Dict[str, Dict[int, np.ndarray]] = {}
    for k in ("attn", "mlp_out", "mlp_u", "mlp_act"):
        out[k] = {}
        for li in cache.layer_indices:
            if buf[k][li]:
                out[k][li] = np.concatenate(buf[k][li], axis=0).astype(np.float32)
    return out
