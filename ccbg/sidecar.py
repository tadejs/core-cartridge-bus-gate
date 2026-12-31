"""Rotation-equivariant Parallel SwiGLU Residual Sidecar (`ccbg/sidecar.py`).

Unlike standard MLP LoRA (`gate_proj`/`up_proj`/`down_proj`), which couples into the host
model's axis-aligned, permuted `d_ff` interior, `ParallelSwiGLUSidecar` reads the raw
pre-norm residual stream `h^(l) in R^d` entering `post_attention_layernorm`, runs a
private mini-SwiGLU branch of width `d_cart`, and adds `gamma(t) * delta_h` to the MLP
output residual update:

    u       = in_scale * h^(l)
    delta_h = gamma(t) * out_scale * W_down @ (SiLU(W_gate @ u + b_gate) * (W_up @ u + b_up))

Pure linear scalar buffers (`in_scale`, `out_scale`) keep activations O(1) and AdamW
updates scale-balanced across model widths/depths without inserting an axis-aligned
RMSNorm, preserving exact closed-form affine folding during cross-model transfer.
"""
from __future__ import annotations

import copy
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import get_model_device, get_transformer_layers, safe_kl_div, xla_mark_step


def _to_json_safe_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu()
        elif isinstance(v, dict):
            out[k] = _to_json_safe_dict(v)
        else:
            out[k] = v
    return out


class SidecarLayer(nn.Module):
    """Single-layer parallel residual-to-residual mini-SwiGLU adapter (stored in fp32)."""

    def __init__(
        self,
        d_model: int,
        d_cart: int,
        *,
        in_scale: float = 1.0,
        out_scale: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_cart = int(d_cart)
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            w_g = torch.randn(self.d_cart, self.d_model, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(self.d_model))
            w_u = torch.randn(self.d_cart, self.d_model, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(self.d_model))
        else:
            w_g = torch.randn(self.d_cart, self.d_model, dtype=torch.float32) * (1.0 / math.sqrt(self.d_model))
            w_u = torch.randn(self.d_cart, self.d_model, dtype=torch.float32) * (1.0 / math.sqrt(self.d_model))

        self.W_gate = nn.Parameter(w_g)
        self.b_gate = nn.Parameter(torch.zeros(self.d_cart, dtype=torch.float32))
        self.W_up = nn.Parameter(w_u)
        self.b_up = nn.Parameter(torch.zeros(self.d_cart, dtype=torch.float32))
        self.W_down = nn.Parameter(torch.zeros(self.d_model, self.d_cart, dtype=torch.float32))
        self.register_buffer("in_scale", torch.tensor(float(in_scale), dtype=torch.float32))
        self.register_buffer("out_scale", torch.tensor(float(out_scale), dtype=torch.float32))

    def forward(self, h_pre_norm: torch.Tensor) -> torch.Tensor:
        u = h_pre_norm.to(dtype=torch.float32, device=self.W_gate.device) * self.in_scale
        g = F.silu(F.linear(u, self.W_gate, self.b_gate))
        v = F.linear(u, self.W_up, self.b_up)
        return F.linear(g * v, self.W_down) * self.out_scale

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def effective_weights(self) -> Dict[str, torch.Tensor]:
        """Return conditioning-folded weights operating directly on raw `h_pre_norm`."""
        s_in = float(self.in_scale.item())
        s_out = float(self.out_scale.item())
        return {
            "W_gate": (self.W_gate.detach().float().cpu() * s_in),
            "b_gate": self.b_gate.detach().float().cpu().clone(),
            "W_up": (self.W_up.detach().float().cpu() * s_in),
            "b_up": self.b_up.detach().float().cpu().clone(),
            "W_down": (self.W_down.detach().float().cpu() * s_out),
        }

    def clone_cpu(self) -> "SidecarLayer":
        copy_mod = SidecarLayer(
            self.d_model,
            self.d_cart,
            in_scale=float(self.in_scale.item()),
            out_scale=float(self.out_scale.item()),
        )
        with torch.no_grad():
            copy_mod.W_gate.copy_(self.W_gate.detach().float().cpu())
            copy_mod.b_gate.copy_(self.b_gate.detach().float().cpu())
            copy_mod.W_up.copy_(self.W_up.detach().float().cpu())
            copy_mod.b_up.copy_(self.b_up.detach().float().cpu())
            copy_mod.W_down.copy_(self.W_down.detach().float().cpu())
        return copy_mod


@dataclass
class SidecarCartridge:
    """Portable, rotation-equivariant parallel SwiGLU cartridge."""

    name: str
    layers: List[int]
    d_model: int
    d_cart: int
    layer_modules: Dict[int, SidecarLayer]
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_params(self) -> int:
        return int(sum(self.layer_modules[li].n_params for li in self.layers))

    @property
    def size_bytes_fp16(self) -> int:
        # Parameters plus 2 fp16 scalar buffers per layer
        return int(self.n_params * 2 + len(self.layers) * 4)

    def clone_cpu(self) -> "SidecarCartridge":
        return SidecarCartridge(
            name=self.name,
            layers=list(self.layers),
            d_model=int(self.d_model),
            d_cart=int(self.d_cart),
            layer_modules={li: self.layer_modules[li].clone_cpu() for li in self.layers},
            metadata=copy.deepcopy(self.metadata),
        )

    def state_dict_cpu(self) -> Dict[int, Dict[str, torch.Tensor]]:
        out: Dict[int, Dict[str, torch.Tensor]] = {}
        for li in self.layers:
            mod = self.layer_modules[li]
            out[int(li)] = {k: v.detach().float().cpu().clone() for k, v in mod.state_dict().items()}
        return out

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "ccbg_sidecar_v1",
            "name": self.name,
            "layers": [int(li) for li in self.layers],
            "d_model": int(self.d_model),
            "d_cart": int(self.d_cart),
            "state": self.state_dict_cpu(),
            "metadata": _to_json_safe_dict(self.metadata),
        }
        torch.save(payload, p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SidecarCartridge":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format") != "ccbg_sidecar_v1":
            raise ValueError(f"Unsupported sidecar format in {path}: {payload.get('format')!r}")
        layers = [int(li) for li in payload["layers"]]
        d_model = int(payload["d_model"])
        d_cart = int(payload["d_cart"])
        mods: Dict[int, SidecarLayer] = {}
        for li in layers:
            st = payload["state"][li]
            mod = SidecarLayer(d_model, d_cart)
            mod.load_state_dict(st)
            mods[li] = mod
        return cls(
            name=str(payload.get("name", Path(path).stem)),
            layers=layers,
            d_model=d_model,
            d_cart=d_cart,
            layer_modules=mods,
            metadata=dict(payload.get("metadata", {})),
        )


def _get_pre_norm_hook_module(layer_mod: nn.Module) -> nn.Module:
    for attr in ("post_attention_layernorm", "ln_2"):
        sub = getattr(layer_mod, attr, None)
        if sub is not None:
            return sub
    raise AttributeError(
        f"Decoder layer {type(layer_mod).__name__} missing post_attention_layernorm/ln_2."
    )


def estimate_pre_norm_rms(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    *,
    batch_size: int = 16,
    max_len: int = 128,
) -> Dict[int, float]:
    """Estimate per-layer RMS of raw pre-norm residual `h^(l)` on `texts` (`pos >= 1`)."""
    all_layers = get_transformer_layers(model)
    layers_sorted = sorted({int(li) for li in layers})
    dev = get_model_device(model)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    seqs: List[List[int]] = []
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=True)
        if len(ids) > max_len:
            ids = ids[-max_len:]
        if len(ids) >= 2:
            seqs.append(ids)
    if not seqs:
        return {li: 1.0 for li in layers_sorted}

    sq_sums: Dict[int, float] = {li: 0.0 for li in layers_sorted}
    counts: Dict[int, int] = {li: 0 for li in layers_sorted}
    handles: List[Any] = []
    cur_lens: List[int] = []

    def _make_pre_hook(li_i: int) -> Callable[..., None]:
        def _hk(_m: Any, args: Tuple[Any, ...]) -> None:
            h = args[0].detach().float()  # (B, T, d)
            for bi, ln in enumerate(cur_lens):
                if ln >= 2:
                    # Exclude position 0 attention sink
                    seg = h[bi, 1:ln, :]
                    sq_sums[li_i] += float((seg * seg).mean(dim=-1).sum().item())
                    counts[li_i] += int(seg.shape[0])

        return _hk

    for li in layers_sorted:
        handles.append(_get_pre_norm_hook_module(all_layers[li]).register_forward_pre_hook(_make_pre_hook(li)))

    try:
        with torch.no_grad():
            bs = max(1, int(batch_size))
            for st in range(0, len(seqs), bs):
                batch = seqs[st : st + bs]
                ml = max(len(s) for s in batch)
                in_ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
                amask = torch.zeros((len(batch), ml), dtype=torch.long)
                cur_lens = []
                for bi, s in enumerate(batch):
                    in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    amask[bi, : len(s)] = 1
                    cur_lens.append(len(s))
                try:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                except TypeError:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
    finally:
        for h in handles:
            h.remove()

    return {
        li: max(1e-3, math.sqrt(sq_sums[li] / max(1, counts[li])))
        for li in layers_sorted
    }


def compute_sidecar_scales(rms_by_layer: Dict[int, float]) -> Dict[int, Tuple[float, float]]:
    """Map per-layer pre-norm residual RMS -> `(in_scale, out_scale)` conditioning buffers."""
    out: Dict[int, Tuple[float, float]] = {}
    for li, rms in rms_by_layer.items():
        r = max(1e-3, float(rms))
        out[int(li)] = (1.0 / r, max(0.5, 0.125 * r))
    return out


@contextmanager
def mount_sidecar(
    model: Any,
    cartridge: SidecarCartridge,
    *,
    gamma: Union[float, torch.Tensor] = 1.0,
    gate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    gate_layer: Optional[int] = None,
    gate_tap: str = "pre_norm",
) -> Iterator[None]:
    """Reversibly mount a `SidecarCartridge` via forward hooks (0% base weights modified).

    - Scalar `gamma == 0.0` (with `gate_fn is None`) is an exact no-op (`restore_diff == 0.0`).
    - When `gate_fn` is provided, it receives `h` at `gate_layer` (default `min(layers) - 1`
      if `>= 0` else `min(layers)`) and returns a causal per-token scalar `[B, T]` or
      `[B, T, 1]` multiplier in `[0, 1]`.
    - `gate_tap` selects whether `gate_fn` reads `"pre_norm"` (`post_attention_layernorm`
      input, matching `h_pre[l_pre]` used by `AlignedIngressGate` and `PreBandIngressGate`)
      or `"layer_out"` (post-MLP residual output of `all_layers[gate_layer]`).
    """
    if gate_tap not in ("pre_norm", "layer_out"):
        raise ValueError(f"Unsupported gate_tap={gate_tap!r}; expected 'pre_norm' or 'layer_out'.")
    is_scalar_zero = (gate_fn is None) and isinstance(gamma, (int, float)) and (float(gamma) == 0.0)
    if is_scalar_zero or not cartridge.layers:
        yield
        return

    all_layers = get_transformer_layers(model)
    handles: List[Any] = []
    h_buf: Dict[int, torch.Tensor] = {}
    dyn_gamma: List[Optional[torch.Tensor]] = [None]
    moved_mods: Dict[int, SidecarLayer] = {}
    orig_devices: Dict[int, torch.device] = {}

    layers_sorted = sorted(cartridge.layers)
    try:
        if gate_fn is not None:
            g_li = int(gate_layer) if gate_layer is not None else max(0, layers_sorted[0] - 1)
            use_post_norm_tap = (gate_tap == "pre_norm") or (gate_layer is None and layers_sorted[0] == 0)
            if use_post_norm_tap and g_li > layers_sorted[0]:
                raise ValueError(
                    f"Non-causal gate_layer={g_li} for pre_norm tap with sidecar starting at layer {layers_sorted[0]}."
                )
            if (not use_post_norm_tap) and g_li >= layers_sorted[0]:
                raise ValueError(
                    f"Non-causal gate_layer={g_li} for layer_out tap with sidecar starting at layer {layers_sorted[0]}."
                )

            def _reset_fwd_state(_m: Any, _args: Tuple[Any, ...]) -> None:
                dyn_gamma[0] = None
                h_buf.clear()

            def _gate_pre_hook(_m: Any, args: Tuple[Any, ...]) -> None:
                dyn_gamma[0] = gate_fn(args[0])

            def _gate_out_hook(_m: Any, _inp: Any, out: Any) -> None:
                t = out[0] if isinstance(out, tuple) else out
                dyn_gamma[0] = gate_fn(t)

            handles.append(all_layers[0].register_forward_pre_hook(_reset_fwd_state))
            if use_post_norm_tap:
                handles.append(_get_pre_norm_hook_module(all_layers[g_li]).register_forward_pre_hook(_gate_pre_hook))
            else:
                handles.append(all_layers[g_li].register_forward_hook(_gate_out_hook))

        for li in layers_sorted:
            layer_mod = all_layers[li]
            mlp_mod = layer_mod.mlp
            target_dev = next(mlp_mod.parameters()).device
            sc_mod = cartridge.layer_modules[li]
            orig_devices[li] = sc_mod.W_gate.device
            if sc_mod.W_gate.device != target_dev:
                sc_mod.to(target_dev)
            moved_mods[li] = sc_mod

            def _capture_pre(_m: Any, args: Tuple[Any, ...], li_i: int = li) -> None:
                h_buf[li_i] = args[0]

            def _apply_sidecar(
                _m: Any,
                _inp: Any,
                out: torch.Tensor,
                li_i: int = li,
                mod: SidecarLayer = sc_mod,
            ) -> torch.Tensor:
                h_pre = h_buf.pop(li_i)
                delta = mod(h_pre)
                if gate_fn is not None:
                    g_val = dyn_gamma[0]
                    if g_val is not None:
                        gv = g_val.to(device=delta.device, dtype=torch.float32)
                        while gv.ndim < delta.ndim:
                            gv = gv.unsqueeze(-1)
                        delta = delta * gv
                elif isinstance(gamma, torch.Tensor):
                    gv = gamma.to(device=delta.device, dtype=torch.float32)
                    while gv.ndim < delta.ndim:
                        gv = gv.unsqueeze(-1)
                    delta = delta * gv
                else:
                    delta = delta * float(gamma)
                return out + delta.to(dtype=out.dtype, device=out.device)

            handles.append(_get_pre_norm_hook_module(layer_mod).register_forward_pre_hook(_capture_pre))
            handles.append(mlp_mod.register_forward_hook(_apply_sidecar))

        yield
    finally:
        for h in handles:
            h.remove()
        h_buf.clear()
        dyn_gamma[0] = None
        for li, sc_mod in moved_mods.items():
            if sc_mod.W_gate.device != orig_devices[li]:
                sc_mod.to(orig_devices[li])


def measure_sidecar_restore_diff(
    model: Any,
    tokenizer: Any,
    cartridge: SidecarCartridge,
    prompts: Sequence[str],
) -> Dict[str, float]:
    """Verify exact zero-drift restoration both at `gamma=0.0` and after unmounting."""
    dev = get_model_device(model)
    test_p = list(prompts[:4]) if prompts else ["The capital of France is"]
    base_logits: List[torch.Tensor] = []
    with torch.no_grad():
        for p in test_p:
            ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            out = model(input_ids=ids, use_cache=False).logits[:, -1, :].detach().float().cpu()
            base_logits.append(out)

    max_g0 = 0.0
    with torch.no_grad(), mount_sidecar(model, cartridge, gamma=0.0):
        for i, p in enumerate(test_p):
            ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            out = model(input_ids=ids, use_cache=False).logits[:, -1, :].detach().float().cpu()
            max_g0 = max(max_g0, float((out - base_logits[i]).abs().max().item()))

    # Mount active gamma=1, forward once, then unmount and compare
    with torch.no_grad(), mount_sidecar(model, cartridge, gamma=1.0):
        ids0 = tokenizer.encode(test_p[0], return_tensors="pt", add_special_tokens=True).to(dev)
        _ = model(input_ids=ids0, use_cache=False)

    max_unmount = 0.0
    with torch.no_grad():
        for i, p in enumerate(test_p):
            ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            out = model(input_ids=ids, use_cache=False).logits[:, -1, :].detach().float().cpu()
            max_unmount = max(max_unmount, float((out - base_logits[i]).abs().max().item()))

    return {
        "max_abs_gamma0_diff": max_g0,
        "max_abs_unmount_diff": max_unmount,
        "max_abs_restore_diff": max(max_g0, max_unmount),
    }


def train_sidecar_cartridge(
    model: Any,
    tokenizer: Any,
    atomic_facts: Sequence[Any],
    db_layers: Sequence[int],
    anchor_texts: Sequence[str],
    *,
    d_cart: int = 64,
    name: str = "sidecar_cartridge",
    init_cartridge: Optional[SidecarCartridge] = None,
    freeze_keys: bool = False,
    max_steps: Optional[int] = None,
    rms_by_layer: Optional[Dict[int, float]] = None,
    include_qa_paraphrases: bool = True,
    supervise_stop_token: bool = True,
    stop_token_str: str = "\n",
    anchors_per_step: int = 8,
    max_anchor_tokens: int = 128,
    epochs: int = 24,
    lr: float = 2.5e-3,
    kl_weight: float = 3.5,
    kl_tail_tokens: int = 16,
    weight_decay: float = 0.0,
    batch_size: int = 48,
    micro_batch_size: int = 0,
    min_steps: int = 450,
    cosine_lr: bool = True,
    warmup_frac: float = 0.05,
    lr_min_frac: float = 0.10,
    seed: int = 7,
    ood_silence_prompts: Optional[Sequence[str]] = None,
    ood_silence_entities: Optional[Sequence[str]] = None,
    ood_silence_weight: float = 0.0,
    ood_kl_weight: float = 0.0,
    ood_kl_direction: str = "reverse",
    ood_batch_size: int = 8,
    ood_token_mode: str = "weighted_all",
    ood_warmup_frac: float = 0.10,
    ood_ramp_frac: float = 0.20,
    log_every: int = 0,
) -> SidecarCartridge:
    """Train (or snap `W_down` on) a `SidecarCartridge` using the canonical CCBG Eq. (1) objective.

    When `init_cartridge` is provided, initializes from a clone of it (e.g. a 0-shot
    transferred cartridge). When `freeze_keys=True`, freezes `(W_gate, b_gate, W_up, b_up)`
    and optimizes ONLY `W_down`. When `max_steps` is set, stops after `max_steps` optimizer
    updates (used for Stage 2C fast-snap and matched-step from-scratch controls).
    """
    t0 = time.perf_counter()
    layers_sorted = sorted({int(li) for li in db_layers})
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    d_model = int(model.config.hidden_size)
    _pid = getattr(tokenizer, "pad_token_id", None)
    if _pid is None:
        _pid = getattr(tokenizer, "eos_token_id", None)
    pad_id = int(_pid) if _pid is not None else 0

    # 1. Build or clone sidecar layers (always fp32 for stable AdamW)
    if init_cartridge is not None:
        if sorted(init_cartridge.layers) != layers_sorted:
            raise ValueError(
                f"init_cartridge.layers {init_cartridge.layers} != db_layers {layers_sorted}"
            )
        if init_cartridge.d_model != d_model:
            raise ValueError(
                f"init_cartridge.d_model {init_cartridge.d_model} != model hidden_size {d_model}"
            )
        d_cart = int(init_cartridge.d_cart)
        layer_modules = {li: init_cartridge.layer_modules[li].clone_cpu() for li in layers_sorted}
        rms_used = dict(init_cartridge.metadata.get("rms_by_layer", {}))
    else:
        if rms_by_layer is None:
            est_texts = list(anchor_texts[:64]) if anchor_texts else ["The quick brown fox jumps over the lazy dog."]
            rms_used = estimate_pre_norm_rms(model, tokenizer, est_texts, layers_sorted, batch_size=16)
        else:
            rms_used = {int(li): float(rms_by_layer[int(li)]) for li in layers_sorted}
        scales = compute_sidecar_scales(rms_used)
        layer_modules = {
            li: SidecarLayer(
                d_model,
                int(d_cart),
                in_scale=scales[li][0],
                out_scale=scales[li][1],
                seed=int(seed) + 131 * int(li),
            )
            for li in layers_sorted
        }

    # Move sidecar modules to their host layer devices and collect trainable parameters
    params: List[torch.nn.Parameter] = []
    for li in layers_sorted:
        target_dev = next(all_layers[li].mlp.parameters()).device
        mod = layer_modules[li].to(target_dev)
        if freeze_keys:
            mod.W_gate.requires_grad_(False)
            mod.b_gate.requires_grad_(False)
            mod.W_up.requires_grad_(False)
            mod.b_up.requires_grad_(False)
            mod.W_down.requires_grad_(True)
            params.append(mod.W_down)
        else:
            for p in mod.parameters():
                p.requires_grad_(True)
                params.append(p)

    # 2. Value-masked training examples (strictly `train_qa_prompts` + `paraphrases`, ZERO `eval_prompt`)
    stop_ids: List[int] = []
    if supervise_stop_token and stop_token_str:
        cand_stop = tokenizer.encode(stop_token_str, add_special_tokens=False)
        if cand_stop:
            dec_stop = tokenizer.decode(cand_stop, skip_special_tokens=False)
            if dec_stop == stop_token_str or (stop_token_str in dec_stop) or bool(stop_token_str.strip()):
                stop_ids = [int(t) for t in cand_stop]

    examples: List[Tuple[List[int], List[int]]] = []
    for fact in atomic_facts:
        prompt_pairs: List[Tuple[str, str, bool]] = []
        for sent in fact.paraphrases:
            idx = sent.rfind(fact.value)
            if idx <= 0:
                continue
            is_tail = (idx + len(fact.value) >= len(sent) - 2)
            prompt_pairs.append((sent[:idx].rstrip(), fact.value, is_tail))
        if include_qa_paraphrases:
            train_qas = getattr(fact, "train_qa_prompts", ()) or ()
            if not train_qas:
                raise ValueError(
                    f"AtomicFact ({fact.entity}:{fact.relation}) missing train_qa_prompts; "
                    "refusing to fall back to fact.eval_prompt."
                )
            for tq in train_qas:
                prompt_pairs.append((tq, fact.value, True))

        for prefix, val, use_stop in prompt_pairs:
            p_ids = tokenizer.encode(prefix, add_special_tokens=True)
            f_ids = tokenizer.encode(prefix + " " + val, add_special_tokens=True)
            if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
                c_start = len(p_ids)
                full = list(f_ids)
            else:
                v_ids = tokenizer.encode(" " + val, add_special_tokens=False)
                c_start = len(p_ids)
                full = list(p_ids) + list(v_ids)
            if use_stop and stop_ids:
                full = full + stop_ids
            labels = [-100] * len(full)
            for j in range(c_start, len(full)):
                labels[j] = full[j]
            examples.append((full, labels))

    # 3. Precompute bare-model KL anchor probabilities
    eff_kl_tail = max(1, int(kl_tail_tokens))
    anchors: List[Tuple[List[int], torch.Tensor]] = []
    if anchor_texts and float(kl_weight) > 0.0:
        with torch.no_grad():
            for txt in anchor_texts:
                a_ids = tokenizer.encode(txt, return_tensors="pt", add_special_tokens=True).to(dev)
                if a_ids.shape[1] > max_anchor_tokens:
                    a_ids = a_ids[:, -max_anchor_tokens:]
                kt = min(eff_kl_tail, int(a_ids.shape[1]))
                try:
                    lg_a = model(input_ids=a_ids, use_cache=False, logits_to_keep=kt).logits.float().detach()
                except TypeError:
                    lg_a = model(input_ids=a_ids).logits[:, -kt:, :].float().detach()
                probs_a = F.softmax(lg_a, dim=-1).squeeze(0).cpu()
                anchors.append((a_ids[0].cpu().tolist(), probs_a))

    # 4. Optional OOD-silence / reverse-KL cache
    use_ood = (float(ood_silence_weight) > 0.0) or (float(ood_kl_weight) > 0.0)
    ood_cache: Any = None
    ood_cfg: Any = None
    ood_loss_end = 0.0
    if use_ood:
        if not ood_silence_prompts or not ood_silence_entities:
            raise ValueError("ood_silence_prompts and ood_silence_entities required when OOD weights > 0.")
        from .ood_silence import (
            OODSilenceConfig,
            compute_ood_silence_loss,
            ood_ramp_multiplier,
            precompute_ood_base_cache,
        )

        ood_cfg = OODSilenceConfig(
            weight=float(ood_silence_weight),
            kl_weight=float(ood_kl_weight),
            kl_direction=ood_kl_direction,  # type: ignore[arg-type]
            batch_size=int(ood_batch_size),
            token_mode=ood_token_mode,  # type: ignore[arg-type]
            warmup_frac=float(ood_warmup_frac),
            ramp_frac=float(ood_ramp_frac),
        )
        ood_cache = precompute_ood_base_cache(
            model,
            tokenizer,
            ood_silence_prompts,
            ood_silence_entities,
            layers_sorted,
            capture_last_log_probs=(float(ood_kl_weight) > 0.0),
            max_prompt_len=max(160, int(max_anchor_tokens)),
            batch_size=max(8, int(ood_batch_size) * 2),
            eps=ood_cfg.eps,
        )

    def _pad_left(seqs: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        ml = max(len(s) for s in seqs)
        in_ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        amask = torch.zeros((len(seqs), ml), dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, ml - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, ml - len(s) :] = 1
        return in_ids.to(dev), amask.to(dev)

    def _fwd_tail(in_ids: torch.Tensor, amask: torch.Tensor, keep_tail: int) -> torch.Tensor:
        try:
            out = model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=keep_tail).logits
            return out[:, -keep_tail:, :].float()
        except TypeError:
            return model(input_ids=in_ids, attention_mask=amask).logits[:, -keep_tail:, :].float()

    # 5. Mount live differentiable sidecar hooks
    cart_live = SidecarCartridge(
        name=name,
        layers=layers_sorted,
        d_model=d_model,
        d_cart=int(d_cart),
        layer_modules=layer_modules,
    )

    steps_per_ep = max(1, math.ceil(len(examples) / max(1, batch_size))) if examples else 0
    if max_steps is not None and int(max_steps) > 0:
        total_steps = int(max_steps)
        eff_epochs = max(1, math.ceil(total_steps / max(1, steps_per_ep)))
    else:
        eff_epochs = (
            max(int(epochs), math.ceil(int(min_steps) / max(1, steps_per_ep)))
            if (int(min_steps) > 0 and steps_per_ep > 0)
            else int(epochs)
        )
        total_steps = max(1, eff_epochs * steps_per_ep)

    eff_mb = int(micro_batch_size) if (int(micro_batch_size) > 0 and int(micro_batch_size) < int(batch_size)) else int(batch_size)

    def _lr_at(step_i: int) -> float:
        if not cosine_lr and float(warmup_frac) <= 0.0:
            return float(lr)
        wf = float(warmup_frac) if float(warmup_frac) > 0.0 else (0.05 if cosine_lr else 0.0)
        w_steps = max(1, int(round(wf * total_steps))) if wf > 0.0 else 0
        if max_steps is not None and total_steps <= 15:
            w_steps = min(w_steps, 1)
        if step_i < w_steps:
            return float(lr) * float(step_i + 1) / float(max(1, w_steps))
        if not cosine_lr:
            return float(lr)
        prog = max(0.0, min(1.0, float(step_i - w_steps) / float(max(1, total_steps - w_steps))))
        return float(lr) * (float(lr_min_frac) + (1.0 - float(lr_min_frac)) * 0.5 * (1.0 + math.cos(math.pi * prog)))

    def _clip_grads(ps: Sequence[torch.nn.Parameter], max_norm: float = 1.0) -> None:
        sq = 0.0
        for p in ps:
            if p.grad is not None:
                gn = float(p.grad.detach().float().norm().item())
                sq += gn * gn
        tot = math.sqrt(sq)
        if tot > max_norm and tot > 0.0:
            sc = max_norm / tot
            for p in ps:
                if p.grad is not None:
                    p.grad.mul_(sc)

    step_losses: List[float] = []
    nan_grad_skips = 0
    global_step = 0
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    rng = np.random.default_rng(int(seed))
    ood_rng = np.random.default_rng(int(seed) + 1000) if use_ood else None
    ood_queue: List[int] = []

    def _next_ood(k_n: int) -> List[int]:
        nonlocal ood_queue
        assert ood_cache is not None and ood_rng is not None
        n_tot = len(ood_cache.prompts)
        while len(ood_queue) < k_n:
            ood_queue.extend([int(x) for x in ood_rng.permutation(n_tot)])
        out_idx = ood_queue[:k_n]
        ood_queue = ood_queue[k_n:]
        return out_idx

    with mount_sidecar(model, cart_live, gamma=1.0):
        for _ep in range(eff_epochs):
            order = rng.permutation(len(examples))
            for st in range(0, len(order), batch_size):
                if max_steps is not None and global_step >= int(max_steps):
                    break
                cur_lr = _lr_at(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                batch = [examples[i] for i in order[st : st + batch_size]]
                opt.zero_grad()
                b_n = float(len(batch))
                batch_ce = 0.0
                for mst in range(0, len(batch), eff_mb):
                    mb = batch[mst : mst + eff_mb]
                    max_len = max(len(x[0]) for x in mb)
                    in_ids = torch.full((len(mb), max_len), pad_id, dtype=torch.long)
                    amask = torch.zeros((len(mb), max_len), dtype=torch.long)
                    labs = torch.full((len(mb), max_len), -100, dtype=torch.long)
                    max_val_toks = 1
                    for bi, (s, lb) in enumerate(mb):
                        in_ids[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
                        amask[bi, max_len - len(s) :] = 1
                        labs[bi, max_len - len(lb) :] = torch.tensor(lb, dtype=torch.long)
                        nv = sum(1 for v in lb if v != -100)
                        if nv > max_val_toks:
                            max_val_toks = nv
                    keep_ce = min(max_len - 1, max_val_toks + 1)
                    logits_tail = _fwd_tail(in_ids.to(dev), amask.to(dev), keep_ce + 1)[:, :-1, :]
                    ce_mb = F.cross_entropy(
                        logits_tail.reshape(-1, logits_tail.shape[-1]),
                        labs[:, -keep_ce:].to(logits_tail.device).reshape(-1),
                        ignore_index=-100,
                    )
                    w_mb = float(len(mb)) / max(1.0, b_n)
                    batch_ce += float(ce_mb.item()) * w_mb
                    (ce_mb * w_mb).backward()
                    del logits_tail, ce_mb
                step_losses.append(batch_ce)

                if anchors and float(kl_weight) > 0.0:
                    k_samp = min(max(1, int(anchors_per_step)), len(anchors))
                    a_idxs = rng.choice(len(anchors), size=k_samp, replace=(len(anchors) < k_samp))
                    a_in, a_mask = _pad_left([anchors[int(ai)][0] for ai in a_idxs])
                    max_kt = max(int(anchors[int(ai)][1].shape[0]) for ai in a_idxs)
                    tail_lg = _fwd_tail(a_in, a_mask, max_kt)
                    kl_sum = torch.tensor(0.0, device=tail_lg.device)
                    for bi, ai in enumerate(a_idxs):
                        p_ref = anchors[int(ai)][1].to(tail_lg.device)
                        kt = int(p_ref.shape[0])
                        lp = F.log_softmax(tail_lg[bi, -kt:, :], dim=-1)
                        kl_sum = kl_sum + safe_kl_div(lp, p_ref, reduction="batchmean")
                    kl_loss = float(kl_weight) * (kl_sum / float(max(1, len(a_idxs))))
                    kl_loss.backward()
                    xla_mark_step(tail_lg.device)
                    del tail_lg, kl_loss

                if use_ood and ood_cache is not None and ood_cfg is not None:
                    ramp = (
                        1.0
                        if (max_steps is not None and int(max_steps) <= 30)
                        else ood_ramp_multiplier(
                            global_step,
                            total_steps,
                            warmup_frac=ood_cfg.warmup_frac,
                            ramp_frac=ood_cfg.ramp_frac,
                        )
                    )
                    if ramp > 0.0:
                        k_ood = min(max(1, int(ood_cfg.batch_size)), len(ood_cache.prompts))
                        ood_idxs = _next_ood(k_ood)
                        ood_loss, ood_m = compute_ood_silence_loss(
                            model,
                            ood_cache,
                            ood_idxs,
                            pad_id=pad_id,
                            dev=dev,
                            cfg=ood_cfg,
                        )
                        (float(ramp) * ood_loss).backward()
                        ood_loss_end = float(ood_m["loss_ood_kl"] if float(ood_kl_weight) > 0 else ood_m["loss_sil"])
                        del ood_loss

                grad_ok = True
                for p in params:
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        grad_ok = False
                        break
                if grad_ok:
                    _clip_grads(params, 1.0)
                    opt.step()
                else:
                    nan_grad_skips += 1
                    opt.zero_grad()

                global_step += 1
                if log_every > 0 and (global_step % log_every == 0 or global_step == total_steps):
                    print(f"  [sidecar {name}] step {global_step}/{total_steps} ce={batch_ce:.4f} lr={cur_lr:.2e}")
            if max_steps is not None and global_step >= int(max_steps):
                break

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cpu_mods = {li: layer_modules[li].clone_cpu() for li in layers_sorted}
    wall_s = time.perf_counter() - t0
    params_total = int(sum(cpu_mods[li].n_params for li in layers_sorted))
    params_trainable = int(sum(p.numel() for p in params))

    return SidecarCartridge(
        name=name,
        layers=layers_sorted,
        d_model=d_model,
        d_cart=int(d_cart),
        layer_modules=cpu_mods,
        metadata={
            "model_id": getattr(getattr(model, "config", None), "_name_or_path", "unknown"),
            "d_cart": int(d_cart),
            "freeze_keys": bool(freeze_keys),
            "warm_started": init_cartridge is not None,
            "rms_by_layer": {int(k): float(v) for k, v in rms_used.items()},
            "epochs": int(epochs),
            "eff_epochs": int(eff_epochs),
            "steps_run": int(global_step),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "kl_weight": float(kl_weight),
            "kl_tail_tokens": int(eff_kl_tail),
            "ood_silence_weight": float(ood_silence_weight),
            "ood_kl_weight": float(ood_kl_weight),
            "ood_kl_direction": str(ood_kl_direction),
            "ood_loss_end": round(float(ood_loss_end), 6),
            "seed": int(seed),
            "n_examples": len(examples),
            "n_anchors": len(anchors),
            "ce_start": round(float(step_losses[0]), 4) if step_losses else 0.0,
            "ce_end": round(float(np.mean(step_losses[-max(1, min(10, len(step_losses))) :])), 4) if step_losses else 0.0,
            "nan_grad_skips": int(nan_grad_skips),
            "compile_wall_s": round(float(wall_s), 2),
            "params_total": params_total,
            "params_trainable": params_trainable,
            "size_bytes_fp16": int(params_total * 2 + len(layers_sorted) * 4),
        },
    )


# ---------------------------------------------------------------------------
# Universal Hybrid Semantic + Lexical Final-Norm Sidecar (`exp24` v2)
# ---------------------------------------------------------------------------

def get_final_norm_module(model: Any) -> Tuple[nn.Module, torch.Tensor, float]:
    """Resolve the final RMSNorm/LayerNorm entering `lm_head` -> `(module, weight_fp32, eps)`."""
    for path in (("model", "norm"), ("transformer", "ln_f")):
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, nn.Module) and hasattr(obj, "weight"):
            eps = float(getattr(obj, "variance_epsilon", getattr(obj, "eps", 1e-6)))
            return obj, obj.weight.detach().float(), eps
    raise AttributeError(f"Model {type(model).__name__} missing final norm (model.norm / transformer.ln_f).")


def phi_lex_single(text: str, d_pref: int = 768, d_tail: int = 256) -> np.ndarray:
    """Deterministic, zero-parameter, strictly causal, tokenizer-agnostic lexical fingerprint.

    Concatenates two L2-normalized signed count-sketches computed with `blake2b`:
      - Prefix channel (`d_pref`): lowercased trimmed char 3/4-grams (±1.0) + words len>=2 (±2.5).
      - Tail channel (`d_tail`): raw trailing 12-char window char 2/3/4-grams (±1.0).
    """
    import hashlib

    s = " " + text.lower().strip() + " "
    v_p = np.zeros(int(d_pref), dtype=np.float32)
    dp = int(d_pref)
    if dp > 0:
        for n in (3, 4):
            for i in range(max(0, len(s) - n + 1)):
                g = s[i : i + n]
                h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
                v_p[h % dp] += 1.0 if ((h >> 16) & 1) else -1.0
        for w in s.split():
            if len(w) >= 2:
                h = int.from_bytes(hashlib.blake2b(("W:" + w).encode("utf-8"), digest_size=4).digest(), "little")
                v_p[h % dp] += 2.5 if ((h >> 16) & 1) else -2.5
        n_p = float(np.linalg.norm(v_p))
        if n_p > 1e-8:
            v_p /= n_p

    tail = text[-12:]
    v_t = np.zeros(int(d_tail), dtype=np.float32)
    dt = int(d_tail)
    if dt > 0:
        for n in (2, 3, 4):
            for i in range(max(0, len(tail) - n + 1)):
                g = tail[i : i + n]
                h = int.from_bytes(hashlib.blake2b(("T:" + g).encode("utf-8"), digest_size=4).digest(), "little")
                v_t[h % dt] += 1.0 if ((h >> 16) & 1) else -1.0
        n_t = float(np.linalg.norm(v_t))
        if n_t > 1e-8:
            v_t /= n_t
    return np.concatenate([v_p, v_t], axis=0)


def phi_lex_batch(texts: Sequence[str], d_pref: int = 768, d_tail: int = 256) -> np.ndarray:
    if not texts:
        return np.zeros((0, int(d_pref) + int(d_tail)), dtype=np.float32)
    return np.stack([phi_lex_single(t, d_pref=d_pref, d_tail=d_tail) for t in texts], axis=0)


def phi_lex_for_token_positions(
    tokenizer: Any,
    input_ids_row: Sequence[int],
    positions: Sequence[int],
    d_pref: int = 768,
    d_tail: int = 256,
) -> np.ndarray:
    """Strictly causal lexical fingerprints for prefix slices `input_ids_row[:pos+1]`."""
    out = [
        phi_lex_single(
            tokenizer.decode(list(input_ids_row[: int(pos) + 1]), skip_special_tokens=True),
            d_pref=d_pref,
            d_tail=d_tail,
        )
        for pos in positions
    ]
    return np.stack(out, axis=0) if out else np.zeros((0, int(d_pref) + int(d_tail)), dtype=np.float32)


class UniversalHybridSidecar(nn.Module):
    """Cross-model semantic + lexical SwiGLU sidecar writing directly to final pre-norm residual.

    Reads `[h_sem(l_pre), phi_lex(x_{<=t})]` with L2-balanced scaling and writes `Delta_h`
    directly into the final pre-norm residual entering `model.norm` (0 intervening layers,
    0% attention modified, `max_abs_restore_diff == 0.0`).
    """

    def __init__(
        self,
        d_sem: int,
        d_lex: int,
        d_out: int,
        d_cart: int = 256,
        *,
        l_pre: int = 0,
        d_pref: int = 768,
        d_tail: int = 256,
        in_scale_sem: float = 1.0,
        lex_scale: float = 2.0,
        out_scale: float = 1.0,
        pure_residual: bool = False,
        name: str = "hybrid_sidecar",
        seed: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.name = str(name)
        self.d_sem = int(d_sem)
        self.d_lex = int(d_lex)
        self.d_out = int(d_out)
        self.d_cart = int(d_cart)
        self.l_pre = int(l_pre)
        self.d_pref = int(d_pref)
        self.d_tail = int(d_tail)
        self.pure_residual = bool(pure_residual)
        self.metadata: Dict[str, Any] = dict(metadata or {})

        d_in = self.d_sem + self.d_lex
        if seed is not None:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            w_g = torch.randn(self.d_cart, d_in, generator=gen, dtype=torch.float32) / math.sqrt(self.d_cart)
            w_u = torch.randn(self.d_cart, d_in, generator=gen, dtype=torch.float32) / math.sqrt(self.d_cart)
        else:
            w_g = torch.randn(self.d_cart, d_in, dtype=torch.float32) / math.sqrt(self.d_cart)
            w_u = torch.randn(self.d_cart, d_in, dtype=torch.float32) / math.sqrt(self.d_cart)

        self.W_gate = nn.Parameter(w_g)
        self.b_gate = nn.Parameter(torch.zeros(self.d_cart, dtype=torch.float32))
        self.W_up = nn.Parameter(w_u)
        self.b_up = nn.Parameter(torch.zeros(self.d_cart, dtype=torch.float32))
        self.W_down = nn.Parameter(torch.zeros(self.d_out, self.d_cart, dtype=torch.float32))
        self.register_buffer("in_scale_sem", torch.tensor(float(in_scale_sem), dtype=torch.float32))
        eff_lex_scale = 0.0 if self.pure_residual else float(lex_scale)
        self.register_buffer("lex_scale", torch.tensor(eff_lex_scale, dtype=torch.float32))
        self.register_buffer("out_scale", torch.tensor(float(out_scale), dtype=torch.float32))

    def forward(self, h_sem: torch.Tensor, phi_lex: torch.Tensor) -> torch.Tensor:
        dev = self.W_gate.device
        hs = h_sem.to(dtype=torch.float32, device=dev) * self.in_scale_sem
        if self.pure_residual or float(self.lex_scale.item()) == 0.0:
            pl = torch.zeros((*hs.shape[:-1], self.d_lex), dtype=torch.float32, device=dev)
        else:
            pl = phi_lex.to(dtype=torch.float32, device=dev) * self.lex_scale
        u = torch.cat([hs, pl], dim=-1)
        g = F.silu(F.linear(u, self.W_gate, self.b_gate))
        v = F.linear(u, self.W_up, self.b_up)
        return F.linear(g * v, self.W_down) * self.out_scale

    @property
    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    @property
    def size_bytes_fp16(self) -> int:
        return int(self.n_params * 2 + 12)

    def effective_weights(self) -> Dict[str, torch.Tensor]:
        s_in = float(self.in_scale_sem.item())
        s_lx = float(self.lex_scale.item())
        s_out = float(self.out_scale.item())
        return {
            "W_gate_sem": (self.W_gate[:, : self.d_sem].detach().float().cpu() * s_in),
            "W_gate_lex": (self.W_gate[:, self.d_sem :].detach().float().cpu() * s_lx),
            "b_gate": self.b_gate.detach().float().cpu().clone(),
            "W_up_sem": (self.W_up[:, : self.d_sem].detach().float().cpu() * s_in),
            "W_up_lex": (self.W_up[:, self.d_sem :].detach().float().cpu() * s_lx),
            "b_up": self.b_up.detach().float().cpu().clone(),
            "W_down": (self.W_down.detach().float().cpu() * s_out),
        }

    def clone_cpu(self) -> "UniversalHybridSidecar":
        c = UniversalHybridSidecar(
            d_sem=self.d_sem,
            d_lex=self.d_lex,
            d_out=self.d_out,
            d_cart=self.d_cart,
            l_pre=self.l_pre,
            d_pref=self.d_pref,
            d_tail=self.d_tail,
            in_scale_sem=float(self.in_scale_sem.item()),
            lex_scale=float(self.lex_scale.item()),
            out_scale=float(self.out_scale.item()),
            pure_residual=self.pure_residual,
            name=self.name,
            metadata=copy.deepcopy(self.metadata),
        )
        with torch.no_grad():
            c.load_state_dict({k: v.detach().float().cpu().clone() for k, v in self.state_dict().items()})
        return c

    def save(self, path: Union[str, Path]) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "ccbg_hybrid_sidecar_v1",
            "name": self.name,
            "d_sem": self.d_sem,
            "d_lex": self.d_lex,
            "d_out": self.d_out,
            "d_cart": self.d_cart,
            "l_pre": self.l_pre,
            "d_pref": self.d_pref,
            "d_tail": self.d_tail,
            "pure_residual": self.pure_residual,
            "state": {k: v.detach().float().cpu().clone() for k, v in self.state_dict().items()},
            "metadata": _to_json_safe_dict(self.metadata),
        }
        torch.save(payload, p)
        return p

    @classmethod
    def load(cls, path: Union[str, Path]) -> "UniversalHybridSidecar":
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
        if payload.get("format") != "ccbg_hybrid_sidecar_v1":
            raise ValueError(f"Unsupported hybrid sidecar format in {path}: {payload.get('format')!r}")
        mod = cls(
            d_sem=int(payload["d_sem"]),
            d_lex=int(payload["d_lex"]),
            d_out=int(payload["d_out"]),
            d_cart=int(payload["d_cart"]),
            l_pre=int(payload["l_pre"]),
            d_pref=int(payload.get("d_pref", 768)),
            d_tail=int(payload.get("d_tail", 256)),
            pure_residual=bool(payload.get("pure_residual", False)),
            name=str(payload.get("name", Path(path).stem)),
            metadata=dict(payload.get("metadata", {})),
        )
        mod.load_state_dict(payload["state"])
        return mod


@contextmanager
def mount_hybrid_sidecar(
    model: Any,
    tokenizer: Any,
    cartridge: UniversalHybridSidecar,
    *,
    gamma: Union[float, torch.Tensor] = 1.0,
    gate_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    gate_layer: Optional[int] = None,
    phi_override: Optional[torch.Tensor] = None,
    positions: str = "last",
    mask_pos0: bool = True,
) -> Iterator[None]:
    """Reversibly mount `UniversalHybridSidecar` on final pre-norm residual (0% base weights touched).

    When `mask_pos0=True` (default), `positions="all"` zeroes the injected delta at token
    position `t = 0` to guard against pretrained attention-sink / massive-activation outliers
    (matching `exp21`'s `content_mask`, since no factual query terminates at `t = 0`).
    """
    if positions not in ("last", "all"):
        raise ValueError(f"Unsupported positions={positions!r}; expected 'last' or 'all'.")
    is_scalar_zero = (gate_fn is None) and isinstance(gamma, (int, float)) and (float(gamma) == 0.0)
    if is_scalar_zero:
        yield
        return

    all_layers = get_transformer_layers(model)
    norm_mod, _nw, _eps = get_final_norm_module(model)
    target_dev = next(norm_mod.parameters()).device
    orig_dev = cartridge.W_gate.device
    if orig_dev != target_dev:
        cartridge.to(target_dev)

    sem_buf: List[Optional[torch.Tensor]] = [None]
    dyn_gamma: List[Optional[torch.Tensor]] = [None]
    handles: List[Any] = []

    try:
        def _reset_state(_m: Any, _args: Tuple[Any, ...]) -> None:
            sem_buf[0] = None
            dyn_gamma[0] = None

        def _capture_sem(_m: Any, args: Tuple[Any, ...]) -> None:
            sem_buf[0] = args[0]

        handles.append(all_layers[0].register_forward_pre_hook(_reset_state))
        handles.append(_get_pre_norm_hook_module(all_layers[int(cartridge.l_pre)]).register_forward_pre_hook(_capture_sem))

        if gate_fn is not None:
            gl = int(cartridge.l_pre if gate_layer is None else gate_layer)
            if gl < 0 or gl >= len(all_layers):
                raise ValueError(f"Invalid gate_layer={gl} for model with {len(all_layers)} layers.")

            def _gate_pre_hook(_m: Any, args: Tuple[Any, ...]) -> None:
                dyn_gamma[0] = gate_fn(args[0])

            handles.append(_get_pre_norm_hook_module(all_layers[gl]).register_forward_pre_hook(_gate_pre_hook))

        def _apply_final_norm_pre(_m: Any, args: Tuple[Any, ...]) -> Tuple[Any, ...]:
            h_fin = args[0]
            h_sem = sem_buf[0]
            if h_sem is None:
                return args

            if positions == "last":
                hs = h_sem[:, -1, :]
                if phi_override is not None:
                    pl = phi_override.to(device=target_dev, dtype=torch.float32)
                    if pl.ndim == 3:
                        pl = pl[:, -1, :]
                else:
                    pl = torch.zeros((hs.shape[0], cartridge.d_lex), dtype=torch.float32, device=target_dev)
                delta = cartridge(hs, pl)  # (B, d_out)
                if gate_fn is not None and dyn_gamma[0] is not None:
                    gv = dyn_gamma[0].to(device=target_dev, dtype=torch.float32)
                    if gv.ndim == 3:
                        gv = gv[:, -1, :]
                    elif gv.ndim == 2:
                        gv = gv[:, -1:]
                    while gv.ndim < delta.ndim:
                        gv = gv.unsqueeze(-1)
                    delta = delta * gv
                elif isinstance(gamma, torch.Tensor):
                    gv = gamma.to(device=target_dev, dtype=torch.float32)
                    while gv.ndim < delta.ndim:
                        gv = gv.unsqueeze(-1)
                    delta = delta * gv
                else:
                    delta = delta * float(gamma)
                h_new = h_fin.clone()
                h_new[:, -1, :] = h_new[:, -1, :] + delta.to(dtype=h_fin.dtype, device=h_fin.device)
                return (h_new,) + args[1:]

            # positions == "all" (strictly causal per-token streaming prose!)
            bsz, seq_len, _ = h_fin.shape
            if phi_override is not None:
                pl = phi_override.to(device=target_dev, dtype=torch.float32)
                if pl.ndim == 2:
                    pl = pl.unsqueeze(1).expand(bsz, seq_len, cartridge.d_lex)
            else:
                pl = torch.zeros((bsz, seq_len, cartridge.d_lex), dtype=torch.float32, device=target_dev)
            delta = cartridge(h_sem, pl)  # (B, T, d_out)
            if gate_fn is not None and dyn_gamma[0] is not None:
                gv = dyn_gamma[0].to(device=target_dev, dtype=torch.float32)
                while gv.ndim < delta.ndim:
                    gv = gv.unsqueeze(-1)
                delta = delta * gv
            elif isinstance(gamma, torch.Tensor):
                gv = gamma.to(device=target_dev, dtype=torch.float32)
                while gv.ndim < delta.ndim:
                    gv = gv.unsqueeze(-1)
                delta = delta * gv
            else:
                delta = delta * float(gamma)
            if mask_pos0 and seq_len > 1:
                delta = delta.clone()
                delta[:, 0, :] = 0.0
            return (h_fin + delta.to(dtype=h_fin.dtype, device=h_fin.device),) + args[1:]

        handles.append(norm_mod.register_forward_pre_hook(_apply_final_norm_pre))
        yield
    finally:
        for h in handles:
            h.remove()
        sem_buf[0] = None
        dyn_gamma[0] = None
        if cartridge.W_gate.device != orig_dev:
            cartridge.to(orig_dev)


def measure_hybrid_restore_diff(
    model: Any,
    tokenizer: Any,
    cartridge: UniversalHybridSidecar,
    prompts: Sequence[str],
) -> Dict[str, float]:
    """Verify exact zero-drift restoration at `gamma=0.0` and after unmounting."""
    dev = get_model_device(model)
    test_p = list(prompts[:4]) if prompts else ["The capital of France is"]
    base_logits: List[torch.Tensor] = []
    with torch.no_grad():
        for p in test_p:
            ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            out = model(input_ids=ids, use_cache=False).logits[:, -1, :].detach().float().cpu()
            base_logits.append(out)

    phi_t = torch.from_numpy(phi_lex_batch(test_p, d_pref=cartridge.d_pref, d_tail=cartridge.d_tail))
    max_g0 = 0.0
    with torch.no_grad(), mount_hybrid_sidecar(model, tokenizer, cartridge, gamma=0.0, phi_override=phi_t[:1]):
        for i, p in enumerate(test_p):
            ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            out = model(input_ids=ids, use_cache=False).logits[:, -1, :].detach().float().cpu()
            max_g0 = max(max_g0, float((out - base_logits[i]).abs().max().item()))

    with torch.no_grad(), mount_hybrid_sidecar(model, tokenizer, cartridge, gamma=1.0, phi_override=phi_t[:1], positions="last"):
        ids0 = tokenizer.encode(test_p[0], return_tensors="pt", add_special_tokens=True).to(dev)
        _ = model(input_ids=ids0, use_cache=False)

    max_unmount = 0.0
    with torch.no_grad():
        for i, p in enumerate(test_p):
            ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
            out = model(input_ids=ids, use_cache=False).logits[:, -1, :].detach().float().cpu()
            max_unmount = max(max_unmount, float((out - base_logits[i]).abs().max().item()))

    return {
        "max_abs_gamma0_diff": max_g0,
        "max_abs_unmount_diff": max_unmount,
        "max_abs_restore_diff": max(max_g0, max_unmount),
    }


def cache_hybrid_training_states(
    model: Any,
    tokenizer: Any,
    atomic_facts: Sequence[Any],
    l_cal: Sequence[str],
    l_pre: int,
    *,
    ood_prompts: Optional[Sequence[str]] = None,
    d_pref: int = 768,
    d_tail: int = 256,
    batch_size: int = 32,
    max_anchor_tokens: int = 128,
    kl_tail_tokens: int = 16,
) -> Dict[str, Any]:
    """Single-pass cached extraction of `(H_sem, Phi_lex, H_fin, Y_tok)` for fast training/snap."""
    all_layers = get_transformer_layers(model)
    norm_mod, _nw, _eps = get_final_norm_module(model)
    dev = get_model_device(model)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = int(pad_id) if pad_id is not None else 0

    seqs: List[List[int]] = []
    v_starts: List[int] = []
    for f in atomic_facts:
        val_str = getattr(f, "value", getattr(f, "val", getattr(f, "answer", "")))
        val_ids = tokenizer.encode(" " + str(val_str) + "\n", add_special_tokens=False)
        t_prompts = getattr(f, "train_qa_prompts", None) or [getattr(f, "prompt", "")]
        for pr in t_prompts:
            p_ids = tokenizer.encode(str(pr), add_special_tokens=True)
            seqs.append(p_ids + val_ids)
            v_starts.append(len(p_ids))

    H_sem: List[torch.Tensor] = []
    Phi_l: List[torch.Tensor] = []
    H_fin: List[torch.Tensor] = []
    Y_tok: List[int] = []
    A_sem: List[torch.Tensor] = []
    A_phi: List[torch.Tensor] = []
    A_fin: List[torch.Tensor] = []
    O_sem: List[torch.Tensor] = []
    O_phi: List[torch.Tensor] = []
    O_fin: List[torch.Tensor] = []
    fin_sq_sums = 0.0
    fin_counts = 0

    b_sem: List[Optional[torch.Tensor]] = [None]
    b_fin: List[Optional[torch.Tensor]] = [None]

    def _h_sem(_m: Any, a: Tuple[Any, ...]) -> None:
        b_sem[0] = a[0].detach().float()

    def _h_fin(_m: Any, a: Tuple[Any, ...]) -> None:
        b_fin[0] = a[0].detach().float()

    h1 = _get_pre_norm_hook_module(all_layers[int(l_pre)]).register_forward_pre_hook(_h_sem)
    h2 = norm_mod.register_forward_pre_hook(_h_fin)
    try:
        with torch.no_grad():
            bs = max(1, int(batch_size))
            for st in range(0, len(seqs), bs):
                batch = seqs[st : st + bs]
                vst = v_starts[st : st + bs]
                ml = max(len(s) for s in batch)
                in_ids = torch.full((len(batch), ml), pad_id, dtype=torch.long)
                amask = torch.zeros((len(batch), ml), dtype=torch.long)
                for bi, s in enumerate(batch):
                    in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    amask[bi, : len(s)] = 1
                try:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                except TypeError:
                    _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
                hs, hf = b_sem[0], b_fin[0]
                assert hs is not None and hf is not None
                for bi, (s, vs) in enumerate(zip(batch, vst)):
                    positions = list(range(max(0, vs - 1), len(s) - 1))
                    if not positions:
                        continue
                    phis = phi_lex_for_token_positions(tokenizer, s, positions, d_pref=d_pref, d_tail=d_tail)
                    for j, pos in enumerate(positions):
                        H_sem.append(hs[bi, pos].cpu())
                        Phi_l.append(torch.from_numpy(phis[j]))
                        H_fin.append(hf[bi, pos].cpu())
                        Y_tok.append(int(s[pos + 1]))

            # L_cal prose anchors (also used to compute zero-fact rms_fin_cal!)
            for p in l_cal:
                ids = tokenizer.encode(str(p), add_special_tokens=True)[-int(max_anchor_tokens) :]
                if len(ids) < 2:
                    continue
                in_t = torch.tensor([ids], dtype=torch.long, device=dev)
                try:
                    _ = model(input_ids=in_t, use_cache=False)
                except TypeError:
                    _ = model(input_ids=in_t)
                hs, hf = b_sem[0], b_fin[0]
                assert hs is not None and hf is not None
                seg = hf[0, 1:, :]
                fin_sq_sums += float((seg * seg).mean(dim=-1).sum().item())
                fin_counts += int(seg.shape[0])
                k = min(int(kl_tail_tokens), len(ids) - 1)
                positions = list(range(len(ids) - k, len(ids)))
                phis = phi_lex_for_token_positions(tokenizer, ids, positions, d_pref=d_pref, d_tail=d_tail)
                for j, pos in enumerate(positions):
                    A_sem.append(hs[0, pos].cpu())
                    A_phi.append(torch.from_numpy(phis[j]))
                    A_fin.append(hf[0, pos].cpu())

            # Optional OOD silence prompts (last prompt token, left-padded batches)
            if ood_prompts:
                op_list = [str(x) for x in ood_prompts]
                for st in range(0, len(op_list), bs):
                    batch_p = op_list[st : st + bs]
                    b_seqs = [tokenizer.encode(p, add_special_tokens=True) for p in batch_p]
                    ml = max(len(s) for s in b_seqs)
                    in_ids = torch.full((len(b_seqs), ml), pad_id, dtype=torch.long)
                    amask = torch.zeros((len(b_seqs), ml), dtype=torch.long)
                    for bi, s in enumerate(b_seqs):
                        in_ids[bi, ml - len(s) :] = torch.tensor(s, dtype=torch.long)
                        amask[bi, ml - len(s) :] = 1
                    try:
                        _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                    except TypeError:
                        _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
                    hs, hf = b_sem[0], b_fin[0]
                    assert hs is not None and hf is not None
                    phis = phi_lex_batch(batch_p, d_pref=d_pref, d_tail=d_tail)
                    for bi in range(len(batch_p)):
                        O_sem.append(hs[bi, -1].cpu())
                        O_phi.append(torch.from_numpy(phis[bi]))
                        O_fin.append(hf[bi, -1].cpu())
    finally:
        h1.remove()
        h2.remove()

    rms_fin_cal = max(1e-3, math.sqrt(fin_sq_sums / max(1, fin_counts)))
    d_sem = int(model.config.hidden_size)
    d_lex = int(d_pref) + int(d_tail)
    out: Dict[str, Any] = {
        "H_sem": torch.stack(H_sem, 0) if H_sem else torch.zeros((0, d_sem)),
        "Phi_l": torch.stack(Phi_l, 0) if Phi_l else torch.zeros((0, d_lex)),
        "H_fin": torch.stack(H_fin, 0) if H_fin else torch.zeros((0, d_sem)),
        "Y_tok": torch.tensor(Y_tok, dtype=torch.long),
        "A_sem": torch.stack(A_sem, 0) if A_sem else torch.zeros((0, d_sem)),
        "A_phi": torch.stack(A_phi, 0) if A_phi else torch.zeros((0, d_lex)),
        "A_fin": torch.stack(A_fin, 0) if A_fin else torch.zeros((0, d_sem)),
        "O_sem": torch.stack(O_sem, 0) if O_sem else torch.zeros((0, d_sem)),
        "O_phi": torch.stack(O_phi, 0) if O_phi else torch.zeros((0, d_lex)),
        "O_fin": torch.stack(O_fin, 0) if O_fin else torch.zeros((0, d_sem)),
        "l_pre": int(l_pre),
        "d_pref": int(d_pref),
        "d_tail": int(d_tail),
        "rms_fin_cal": float(rms_fin_cal),
        "mean_l2_sem": float(torch.stack(H_sem, 0).norm(dim=-1).mean().item()) if H_sem else 1.0,
    }
    return out


def train_hybrid_sidecar(
    model: Any,
    cached_states: Dict[str, Any],
    *,
    l_pre: int,
    d_cart: int = 256,
    steps: int = 550,
    batch_size: int = 128,
    anchor_batch_size: int = 32,
    ood_batch_size: int = 32,
    lr: float = 8e-3,
    kl_weight: float = 3.5,
    ood_kl_weight: float = 0.25,
    ood_kl_direction: str = "reverse",
    init_cartridge: Optional[UniversalHybridSidecar] = None,
    freeze_keys: bool = False,
    pure_residual: bool = False,
    name: str = "hybrid_sidecar",
    seed: int = 7,
) -> UniversalHybridSidecar:
    """Train `UniversalHybridSidecar` on cached states using exact frozen `(norm_w, eps, head_w)`."""
    t0 = time.perf_counter()
    dev = get_model_device(model)
    _norm_mod, norm_w_cpu, eps = get_final_norm_module(model)
    norm_w = norm_w_cpu.to(device=dev, dtype=torch.float32)
    head_w = model.get_output_embeddings().weight.detach().to(device=dev, dtype=torch.float32)

    def _to_logits(h: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + eps)
        return F.linear((h / rms) * norm_w, head_w)

    H_sem = cached_states["H_sem"]
    Phi_l = cached_states["Phi_l"]
    H_fin = cached_states["H_fin"]
    Y_tok = cached_states["Y_tok"]
    A_sem = cached_states["A_sem"]
    A_phi = cached_states["A_phi"]
    A_fin = cached_states["A_fin"]
    O_sem = cached_states.get("O_sem", torch.zeros((0, H_sem.shape[1])))
    O_phi = cached_states.get("O_phi", torch.zeros((0, Phi_l.shape[1])))
    O_fin = cached_states.get("O_fin", torch.zeros((0, H_fin.shape[1])))

    d_pref = int(cached_states.get("d_pref", 768))
    d_tail = int(cached_states.get("d_tail", 256))
    l2_s = max(1e-6, float(cached_states.get("mean_l2_sem", H_sem.norm(dim=-1).mean().item() if len(H_sem) else 1.0)))
    rms_f = max(1e-3, float(cached_states.get("rms_fin_cal", torch.sqrt(H_fin.pow(2).mean()).item() if len(H_fin) else 1.0)))

    if init_cartridge is None:
        mod = UniversalHybridSidecar(
            d_sem=int(H_sem.shape[1]),
            d_lex=int(Phi_l.shape[1]),
            d_out=int(H_fin.shape[1]),
            d_cart=int(d_cart),
            l_pre=int(l_pre),
            d_pref=d_pref,
            d_tail=d_tail,
            in_scale_sem=0.6 / l2_s,
            lex_scale=0.0 if pure_residual else 2.0,
            out_scale=max(0.5, 0.25 * rms_f),
            pure_residual=bool(pure_residual),
            name=name,
            seed=int(seed),
        ).to(dev)
    else:
        mod = init_cartridge.clone_cpu().to(dev)
        mod.name = name

    if freeze_keys:
        for nm, p in mod.named_parameters():
            p.requires_grad_(nm == "W_down")
    params = [p for p in mod.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(lr), weight_decay=0.0)

    total_steps = max(1, int(steps))
    warmup_steps = int(round(0.05 * total_steps)) if total_steps >= 40 else 0

    def _lr_at(st: int) -> float:
        if warmup_steps > 0 and st < warmup_steps:
            return float(lr) * float(st + 1) / float(warmup_steps)
        prog = float(st - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    # Precompute base log-probs/probs on GPU (in chunks if large)
    use_anchor = (len(A_sem) > 0) and (float(kl_weight) > 0.0)
    use_ood = (len(O_sem) > 0) and (float(ood_kl_weight) > 0.0)
    A_base_probs: Optional[torch.Tensor] = None
    O_base_lp: Optional[torch.Tensor] = None
    O_base_probs: Optional[torch.Tensor] = None
    with torch.no_grad():
        if use_anchor:
            chunks = []
            for st in range(0, len(A_fin), 128):
                chunks.append(F.softmax(_to_logits(A_fin[st : st + 128].to(dev)), dim=-1).cpu())
            A_base_probs = torch.cat(chunks, dim=0)
        if use_ood:
            lp_chunks = []
            for st in range(0, len(O_fin), 128):
                lp_chunks.append(F.log_softmax(_to_logits(O_fin[st : st + 128].to(dev)), dim=-1).cpu())
            O_base_lp = torch.cat(lp_chunks, dim=0)
            if ood_kl_direction != "reverse":
                O_base_probs = O_base_lp.exp()

    rng = np.random.default_rng(int(seed))
    nx = len(H_sem)
    na = len(A_sem)
    no = len(O_sem)
    ce_hist: List[float] = []
    kl_end = 0.0
    ood_end = 0.0
    nan_skips = 0

    for st in range(total_steps):
        cur_lr = _lr_at(st)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad()
        ix = torch.from_numpy(rng.integers(0, nx, size=min(int(batch_size), nx)))
        dh = mod(H_sem[ix].to(dev), Phi_l[ix].to(dev))
        ce = F.cross_entropy(_to_logits(H_fin[ix].to(dev) + dh), Y_tok[ix].to(dev))
        loss = ce
        ce_hist.append(float(ce.item()))

        if use_anchor and A_base_probs is not None:
            ia = torch.from_numpy(rng.integers(0, na, size=min(int(anchor_batch_size), na)))
            dh_a = mod(A_sem[ia].to(dev), A_phi[ia].to(dev))
            lp_a = F.log_softmax(_to_logits(A_fin[ia].to(dev) + dh_a), dim=-1)
            kl = F.kl_div(lp_a, A_base_probs[ia].to(dev), reduction="batchmean")
            loss = loss + float(kl_weight) * kl
            kl_end = float(kl.item())

        if use_ood and O_base_lp is not None:
            io = torch.from_numpy(rng.integers(0, no, size=min(int(ood_batch_size), no)))
            dh_o = mod(O_sem[io].to(dev), O_phi[io].to(dev))
            lp_o = F.log_softmax(_to_logits(O_fin[io].to(dev) + dh_o), dim=-1)
            if ood_kl_direction == "reverse":
                p_o = lp_o.exp()
                ood_kl = (p_o * (lp_o - O_base_lp[io].to(dev))).sum(dim=-1).mean()
            else:
                assert O_base_probs is not None
                ood_kl = F.kl_div(lp_o, O_base_probs[io].to(dev), reduction="batchmean")
            loss = loss + float(ood_kl_weight) * ood_kl
            ood_end = float(ood_kl.item())

        loss.backward()
        grad_ok = True
        for p in params:
            if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                grad_ok = False
                break
        if grad_ok:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        else:
            nan_skips += 1
            opt.zero_grad()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    out_mod = mod.clone_cpu()
    wall_s = time.perf_counter() - t0
    params_total = int(out_mod.n_params)
    params_trainable = int(sum(p.numel() for p in params))
    out_mod.metadata = {
        "model_id": getattr(getattr(model, "config", None), "_name_or_path", "unknown"),
        "arch": "universal_hybrid_sidecar",
        "l_pre": int(l_pre),
        "d_sem": int(out_mod.d_sem),
        "d_lex": int(out_mod.d_lex),
        "d_out": int(out_mod.d_out),
        "d_cart": int(out_mod.d_cart),
        "pure_residual": bool(pure_residual),
        "freeze_keys": bool(freeze_keys),
        "warm_started": init_cartridge is not None,
        "steps_run": int(total_steps),
        "batch_size": int(batch_size),
        "lr": float(lr),
        "kl_weight": float(kl_weight),
        "ood_kl_weight": float(ood_kl_weight),
        "ood_kl_direction": str(ood_kl_direction),
        "seed": int(seed),
        "n_value_tokens": int(nx),
        "n_anchor_tokens": int(na),
        "n_ood_prompts": int(no),
        "ce_start": round(float(ce_hist[0]), 4) if ce_hist else 0.0,
        "ce_end": round(float(np.mean(ce_hist[-max(1, min(10, len(ce_hist))) :])), 4) if ce_hist else 0.0,
        "kl_end": round(float(kl_end), 6),
        "ood_loss_end": round(float(ood_end), 6),
        "nan_grad_skips": int(nan_skips),
        "compile_wall_s": round(float(wall_s), 2),
        "params_total": params_total,
        "params_trainable": params_trainable,
        "size_bytes_fp16": int(out_mod.size_bytes_fp16),
    }
    return out_mod
