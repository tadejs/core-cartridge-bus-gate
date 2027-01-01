"""Weight-only fake quantization, Gate-Safe Quantization (GSQ) tiers, and FP16 precision accounting.

Designed for Experiment 29 (`exp29`: Precision-Portable Cartridges on Quantized Cores).
All quantization is strictly weight-only (RTN groupwise, `group_size=128`), leaving
embeddings, `lm_head` (including tied embeddings), biases, and norms bit-identical.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import hashlib
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .env import get_transformer_layers
from .operators import DBCartridge

QuantScheme = Literal["asym", "sym", "sym_clip999"]

ATTN_PROJS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP_PROJS: Tuple[str, ...] = ("gate_proj", "up_proj", "down_proj")
ALL_LINEAR_PROJS: Tuple[str, ...] = ATTN_PROJS + MLP_PROJS


# ---------------------------------------------------------------------------
# 1. Exact Groupwise Fake Quantization (MUST_FIX-3)
# ---------------------------------------------------------------------------

def _group_metadata_bits(bits: int, scheme: QuantScheme) -> int:
    if bits >= 16:
        return 0
    if scheme == "asym":
        return 16 + int(bits)  # fp16 scale + unsigned `bits`-bit zero-point
    if scheme in ("sym", "sym_clip999"):
        return 16  # fp16 scale only
    raise ValueError(f"Unknown quantization scheme: {scheme!r}")


def _effective_bits_for_elements(n_elems: int, in_features: int, bits: int, group_size: int, scheme: QuantScheme) -> int:
    """Total storage bits (payload + per-group metadata) for a 2D weight matrix."""
    if bits >= 16:
        return int(n_elems) * 16
    if in_features <= 0 or n_elems <= 0:
        return 0
    out_features = n_elems // in_features
    n_groups_per_row = (in_features + int(group_size) - 1) // int(group_size)
    meta_bits = out_features * n_groups_per_row * _group_metadata_bits(bits, scheme)
    return int(n_elems) * int(bits) + int(meta_bits)


@torch.no_grad()
def fake_quantize_tensor(
    w: torch.Tensor,
    bits: int,
    *,
    group_size: int = 128,
    scheme: QuantScheme = "asym",
    clip_pct: Optional[float] = None,
) -> torch.Tensor:
    """Simulate groupwise RTN weight quantization with FP16 scale roundtrip.

    - `bits >= 16`: exact FP16 roundtrip (`w.to(fp16).to(w.dtype)`).
    - `scheme == "asym"`: expands `[w_min, w_max]` to include `0.0`, FP16 scale roundtrip,
      and guards `scale_fp16 == 0.0` (returns exact `0.0`, zero NaN/Inf).
    - `scheme in ("sym", "sym_clip999")`: uses asymmetric integer range
      `qmin_sym = -2^{b-1}`, `qmax_sym = 2^{b-1}-1` with scale `amax / qmax_sym`
      (no 25% `+amax` clipping at W3!), FP16 scale roundtrip, and `scale == 0` guard.
    - Tail remainder along `dim=1` when `in_features % group_size != 0` is quantized unpadded.
    """
    orig_dtype = w.dtype
    if bits >= 16:
        return w.to(torch.float16).to(orig_dtype)
    if bits < 2 or bits > 8:
        raise ValueError(f"Supported quantized bits are 2..8 or >=16, got {bits}")
    if w.ndim != 2:
        raise ValueError(f"fake_quantize_tensor expects 2D weight matrix, got shape {tuple(w.shape)}")
    if scheme not in ("asym", "sym", "sym_clip999"):
        raise ValueError(f"Unknown quantization scheme: {scheme!r}")

    gs = max(1, int(group_size))
    out_f, in_f = w.shape
    wf = w.detach().float()
    out = torch.empty_like(wf)

    if scheme == "asym":
        qmax = float((1 << int(bits)) - 1)
        for start in range(0, in_f, gs):
            end = min(in_f, start + gs)
            g = wf[:, start:end]
            zeros_col = torch.zeros((out_f, 1), device=g.device, dtype=torch.float32)
            w_min = torch.minimum(g.amin(dim=1, keepdim=True), zeros_col)
            w_max = torch.maximum(g.amax(dim=1, keepdim=True), zeros_col)
            scale = ((w_max - w_min) / qmax).to(torch.float16).to(torch.float32)
            safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
            zp = torch.clamp(torch.round(-w_min / safe_scale), 0.0, qmax)
            q = torch.clamp(torch.round(g / safe_scale) + zp, 0.0, qmax)
            out[:, start:end] = torch.where(scale > 0.0, (q - zp) * safe_scale, torch.zeros_like(g))
    else:
        eff_clip = (
            0.999
            if (scheme == "sym_clip999" and clip_pct is None)
            else (1.0 if clip_pct is None else float(clip_pct))
        )
        if not (0.0 < eff_clip <= 1.0):
            raise ValueError(f"clip_pct must be in (0, 1], got {eff_clip}")
        qmax_sym = float((1 << (int(bits) - 1)) - 1)
        qmin_sym = -float(1 << (int(bits) - 1))
        for start in range(0, in_f, gs):
            end = min(in_f, start + gs)
            g = wf[:, start:end]
            g_abs = g.abs()
            if eff_clip >= 1.0:
                amax = g_abs.amax(dim=1, keepdim=True)
            else:
                amax = torch.quantile(g_abs, eff_clip, dim=1, keepdim=True)
            scale = (amax / qmax_sym).to(torch.float16).to(torch.float32)
            safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
            q = torch.clamp(torch.round(g / safe_scale), qmin_sym, qmax_sym)
            out[:, start:end] = torch.where(scale > 0.0, q * safe_scale, torch.zeros_like(g))

    return out.to(torch.float16).to(orig_dtype)


# ---------------------------------------------------------------------------
# 2. Uniform FP16 Core Grid, Snapshot/Restore, and Protected-Tensor Verification
# ---------------------------------------------------------------------------

def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


@torch.no_grad()
def normalize_model_to_fp16_grid(model: nn.Module) -> Dict[str, Any]:
    """Round every unique parameter tensor once onto the exact FP16 representable grid."""
    seen_ptrs: set[int] = set()
    n_unique = 0
    n_elems = 0
    for name, p in model.named_parameters():
        ptr = int(p.data_ptr())
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        rounded = p.data.to(torch.float16).to(p.dtype)
        if not bool(torch.isfinite(rounded).all().item()):
            raise RuntimeError(f"Non-finite value produced when normalizing {name} to FP16 grid.")
        p.data.copy_(rounded)
        n_unique += 1
        n_elems += int(p.numel())
    return {"n_unique_params": n_unique, "n_unique_elems": n_elems}


def _iter_layer_linear_modules(model: nn.Module) -> List[Tuple[int, str, str, nn.Module]]:
    """Yield `(layer_idx, group ('attn'|'mlp'), proj_name, module)` across all transformer layers."""
    layers = get_transformer_layers(model)
    items: List[Tuple[int, str, str, nn.Module]] = []
    for li, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for pr in ATTN_PROJS:
                mod = getattr(attn, pr, None)
                if mod is not None and hasattr(mod, "weight"):
                    items.append((li, "attn", pr, mod))
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for pr in MLP_PROJS:
                mod = getattr(mlp, pr, None)
                if mod is not None and hasattr(mod, "weight"):
                    items.append((li, "mlp", pr, mod))
    return items


@dataclass
class CoreFP16Snapshot:
    """CPU FP16 snapshot of target linear projections + SHA-256 digests of protected params."""
    num_layers: int
    linear_weights: Dict[Tuple[int, str], torch.Tensor]  # (layer_idx, proj_name) -> CPU tensor
    linear_groups: Dict[Tuple[int, str], str]            # (layer_idx, proj_name) -> 'attn'|'mlp'
    protected_digests: Dict[str, str]
    tie_word_embeddings: bool
    shared_embed_lm_head_ptr: bool
    unique_total_elems: int
    unique_non_linear_elems: int
    unique_linear_elems: int


@torch.no_grad()
def snapshot_core_fp16_weights(model: nn.Module) -> CoreFP16Snapshot:
    """Capture CPU snapshot of target linear weights and digests of all protected tensors."""
    layers = get_transformer_layers(model)
    target_ptrs: set[int] = set()
    linear_weights: Dict[Tuple[int, str], torch.Tensor] = {}
    linear_groups: Dict[Tuple[int, str], str] = {}
    for li, grp, pr, mod in _iter_layer_linear_modules(model):
        key = (int(li), str(pr))
        linear_weights[key] = mod.weight.detach().cpu().clone()
        linear_groups[key] = grp
        target_ptrs.add(int(mod.weight.data_ptr()))

    protected_digests: Dict[str, str] = {}
    seen_all_ptrs: set[int] = set()
    unique_total = 0
    unique_non_linear = 0
    for name, p in model.named_parameters():
        ptr = int(p.data_ptr())
        if ptr not in seen_all_ptrs:
            seen_all_ptrs.add(ptr)
            unique_total += int(p.numel())
            if ptr not in target_ptrs:
                unique_non_linear += int(p.numel())
        if ptr not in target_ptrs:
            protected_digests[name] = _tensor_sha256(p.data)

    # Also compute deduplicated linear elements directly from target pointers
    unique_linear = unique_total - unique_non_linear

    embed_mod = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    lm_head_mod = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    embed_ptr = int(embed_mod.weight.data_ptr()) if (embed_mod is not None and hasattr(embed_mod, "weight")) else -1
    lm_head_ptr = int(lm_head_mod.weight.data_ptr()) if (lm_head_mod is not None and hasattr(lm_head_mod, "weight")) else -2
    tie_cfg = bool(getattr(getattr(model, "config", None), "tie_word_embeddings", False))

    return CoreFP16Snapshot(
        num_layers=len(layers),
        linear_weights=linear_weights,
        linear_groups=linear_groups,
        protected_digests=protected_digests,
        tie_word_embeddings=tie_cfg,
        shared_embed_lm_head_ptr=(embed_ptr == lm_head_ptr and embed_ptr >= 0),
        unique_total_elems=int(unique_total),
        unique_non_linear_elems=int(unique_non_linear),
        unique_linear_elems=int(unique_linear),
    )


@torch.no_grad()
def restore_core_fp16_weights(model: nn.Module, snap: CoreFP16Snapshot) -> None:
    """Restore all target linear projections strictly from CPU FP16 snapshot."""
    for li, _grp, pr, mod in _iter_layer_linear_modules(model):
        key = (int(li), str(pr))
        if key in snap.linear_weights:
            src = snap.linear_weights[key]
            mod.weight.copy_(src.to(device=mod.weight.device, dtype=mod.weight.dtype))


def verify_protected_tensors(
    model: nn.Module,
    snap: CoreFP16Snapshot,
    fp16_protected_keys: Optional[Sequence[Tuple[int, str]]] = None,
) -> bool:
    """Verify bit-exact preservation of all non-target params and any FP16-protected linear weights."""
    for name, p in model.named_parameters():
        exp = snap.protected_digests.get(name)
        if exp is not None and _tensor_sha256(p.data) != exp:
            return False
    if fp16_protected_keys:
        wanted = set(fp16_protected_keys)
        for li, _grp, pr, mod in _iter_layer_linear_modules(model):
            key = (int(li), str(pr))
            if key in wanted:
                src = snap.linear_weights[key]
                cur = mod.weight.detach().cpu()
                if not bool(torch.equal(cur, src.to(dtype=cur.dtype))):
                    return False
    return True


# ---------------------------------------------------------------------------
# 3. 16-Tier Exp29 Quantization Specification (`MUST_FIX-2`)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TierSpec:
    name: str
    default_bits: int
    group_size: int = 128
    scheme: QuantScheme = "asym"
    attn_bits: Optional[int] = None
    mlp_bits: Optional[int] = None
    protect_layers: Tuple[int, ...] = ()
    protect_bits: int = 16
    clip_pct: Optional[float] = None
    description: str = ""

    def bits_for(self, layer_idx: int, group: str) -> int:
        if layer_idx in self.protect_layers:
            return int(self.protect_bits)
        if group == "attn" and self.attn_bits is not None:
            return int(self.attn_bits)
        if group == "mlp" and self.mlp_bits is not None:
            return int(self.mlp_bits)
        return int(self.default_bits)


def build_exp29_tier_specs(
    num_layers: int,
    l_key: int,
    l_rel: int,
    db_layers: Sequence[int],
    *,
    include_sym: bool = True,
) -> List[TierSpec]:
    """Build the canonical 16-tier `exp29` quantization matrix."""
    n_l = int(num_layers)
    n_tap = max(1, min(n_l, max(int(l_key), int(l_rel)) + 1))
    tap_layers = tuple(range(n_tap))
    late_layers = tuple(range(max(0, n_l - n_tap), n_l))
    write_layers = tuple(sorted(set(int(li) for li in db_layers if 0 <= int(li) < n_l)))

    specs: List[TierSpec] = [
        TierSpec(
            name="fp16_base",
            default_bits=16,
            description="Unquantized FP16-grid reference Core.",
        ),
        TierSpec(
            name="uniform_w4",
            default_bits=4,
            scheme="asym",
            description="All linear projections W4 asym g=128.",
        ),
        TierSpec(
            name="uniform_w3",
            default_bits=3,
            scheme="asym",
            description="All linear projections W3 asym g=128.",
        ),
        TierSpec(
            name="gsq_mixed_w4",
            default_bits=4,
            attn_bits=16,
            mlp_bits=4,
            scheme="asym",
            description="GSQ mixed: attn FP16, mlp W4 asym g=128.",
        ),
        TierSpec(
            name="gsq_mixed_w3",
            default_bits=3,
            attn_bits=16,
            mlp_bits=3,
            scheme="asym",
            description="GSQ mixed: attn FP16, mlp W3 asym g=128.",
        ),
        TierSpec(
            name="tap_protect_w4",
            default_bits=4,
            protect_layers=tap_layers,
            protect_bits=16,
            scheme="asym",
            description=f"Blocks {tap_layers[0]}..{tap_layers[-1]} FP16, rest W4 asym g=128.",
        ),
        TierSpec(
            name="tap_protect_w3",
            default_bits=3,
            protect_layers=tap_layers,
            protect_bits=16,
            scheme="asym",
            description=f"Blocks {tap_layers[0]}..{tap_layers[-1]} FP16, rest W3 asym g=128.",
        ),
        TierSpec(
            name="gsq_plus_tap_w3",
            default_bits=3,
            attn_bits=16,
            mlp_bits=3,
            protect_layers=tap_layers,
            protect_bits=16,
            scheme="asym",
            description=f"Blocks {tap_layers[0]}..{tap_layers[-1]} FP16; rest attn FP16 / mlp W3 asym g=128.",
        ),
        TierSpec(
            name="write_band_protect_w3",
            default_bits=3,
            protect_layers=write_layers,
            protect_bits=16,
            scheme="asym",
            description=f"Write-band blocks {list(write_layers)} FP16, rest W3 asym g=128.",
        ),
        TierSpec(
            name="late_protect_w3",
            default_bits=3,
            protect_layers=late_layers,
            protect_bits=16,
            scheme="asym",
            description=f"Exact iso-bpw control: last {n_tap} blocks {late_layers[0]}..{late_layers[-1]} FP16, rest W3 asym g=128.",
        ),
        TierSpec(
            name="gsq_w6_w3",
            default_bits=3,
            attn_bits=6,
            mlp_bits=3,
            scheme="asym",
            description="Sub-4-bit GSQ: attn W6, mlp W3 asym g=128.",
        ),
        TierSpec(
            name="gsq_plus_tap_w6_w3",
            default_bits=3,
            attn_bits=6,
            mlp_bits=3,
            protect_layers=tap_layers,
            protect_bits=6,
            scheme="asym",
            description=f"Sub-4-bit GSQ+tap: blocks {tap_layers[0]}..{tap_layers[-1]} W6; rest attn W6 / mlp W3 asym g=128.",
        ),
    ]
    if include_sym:
        specs.extend([
            TierSpec(
                name="sym_uniform_w4",
                default_bits=4,
                scheme="sym",
                description="All linear projections W4 sym g=128.",
            ),
            TierSpec(
                name="sym_uniform_w3",
                default_bits=3,
                scheme="sym",
                description="All linear projections W3 sym g=128 (no 25% +amax clip).",
            ),
            TierSpec(
                name="sym_gsq_mixed_w3",
                default_bits=3,
                attn_bits=16,
                mlp_bits=3,
                scheme="sym",
                description="GSQ mixed: attn FP16, mlp W3 sym g=128.",
            ),
            TierSpec(
                name="sym_clip999_uniform_w3",
                default_bits=3,
                scheme="sym_clip999",
                clip_pct=0.999,
                description="All linear projections W3 sym g=128 with 99.9th-percentile clipping.",
            ),
        ])
    return specs


@torch.no_grad()
def apply_quantization_tier(
    model: nn.Module,
    snap: CoreFP16Snapshot,
    tier_spec: TierSpec,
) -> Dict[str, Any]:
    """Restore FP16 snapshot, apply `tier_spec`, verify protection, and return exact bpw/SNR stats."""
    restore_core_fp16_weights(model, snap)

    total_lin_bits = 0
    total_lin_elems = 0
    attn_err_sq = 0.0
    attn_ref_sq = 0.0
    mlp_err_sq = 0.0
    mlp_ref_sq = 0.0
    fp16_protected_keys: List[Tuple[int, str]] = []
    n_quantized_tensors = 0

    for li, grp, pr, mod in _iter_layer_linear_modules(model):
        key = (int(li), str(pr))
        w_ref = snap.linear_weights[key]
        bits = tier_spec.bits_for(int(li), grp)
        out_f, in_f = w_ref.shape
        n_el = int(w_ref.numel())
        total_lin_elems += n_el
        total_lin_bits += _effective_bits_for_elements(n_el, in_f, bits, tier_spec.group_size, tier_spec.scheme)

        if bits >= 16:
            fp16_protected_keys.append(key)
            continue

        # Quantize directly on the model's device for speed; fall back safely on CPU tensors
        w_dev = w_ref.to(device=mod.weight.device, dtype=mod.weight.dtype)
        w_q = fake_quantize_tensor(
            w_dev,
            bits,
            group_size=tier_spec.group_size,
            scheme=tier_spec.scheme,
            clip_pct=tier_spec.clip_pct,
        )
        if not bool(torch.isfinite(w_q).all().item()):
            raise RuntimeError(f"Non-finite value produced quantizing layer {li}.{pr} in tier {tier_spec.name}")
        mod.weight.copy_(w_q)
        n_quantized_tensors += 1

        diff = (w_q.float() - w_dev.float())
        err_sq = float(diff.pow(2).sum().item())
        ref_sq = float(w_dev.float().pow(2).sum().item())
        if grp == "attn":
            attn_err_sq += err_sq
            attn_ref_sq += ref_sq
        else:
            mlp_err_sq += err_sq
            mlp_ref_sq += ref_sq

    # Include untouched FP16 projections in denominator for accurate relative L2 error
    for li, grp, pr, _mod in _iter_layer_linear_modules(model):
        key = (int(li), str(pr))
        if tier_spec.bits_for(int(li), grp) >= 16:
            ref_sq = float(snap.linear_weights[key].float().pow(2).sum().item())
            if grp == "attn":
                attn_ref_sq += ref_sq
            else:
                mlp_ref_sq += ref_sq

    protected_ok = verify_protected_tensors(model, snap, fp16_protected_keys=fp16_protected_keys)
    linear_bpw = float(total_lin_bits) / max(1, total_lin_elems)
    total_non_lin_bits = int(snap.unique_non_linear_elems) * 16
    total_model_bpw = float(total_lin_bits + total_non_lin_bits) / max(1, snap.unique_total_elems)

    def _rel_l2(e_sq: float, r_sq: float) -> float:
        return float(np.sqrt(e_sq / max(r_sq, 1e-30))) if e_sq > 0.0 else 0.0

    err_attn = _rel_l2(attn_err_sq, attn_ref_sq)
    err_mlp = _rel_l2(mlp_err_sq, mlp_ref_sq)
    err_all = _rel_l2(attn_err_sq + mlp_err_sq, attn_ref_sq + mlp_ref_sq)
    snr_db = float(-20.0 * np.log10(max(err_all, 1e-12))) if err_all > 0.0 else 999.0

    return {
        "tier": tier_spec.name,
        "scheme": tier_spec.scheme,
        "group_size": int(tier_spec.group_size),
        "linear_bpw": round(linear_bpw, 4),
        "total_model_bpw": round(total_model_bpw, 4),
        "linear_elems": int(total_lin_elems),
        "unique_total_elems": int(snap.unique_total_elems),
        "unique_non_linear_elems": int(snap.unique_non_linear_elems),
        "tie_word_embeddings": bool(snap.tie_word_embeddings),
        "shared_embed_lm_head_ptr": bool(snap.shared_embed_lm_head_ptr),
        "n_quantized_tensors": int(n_quantized_tensors),
        "n_fp16_protected_tensors": int(len(fp16_protected_keys)),
        "protected_tensors_bit_identical": bool(protected_ok),
        "protect_layers": list(tier_spec.protect_layers),
        "weight_rel_l2_err_attn": round(err_attn, 6),
        "weight_rel_l2_err_mlp": round(err_mlp, 6),
        "weight_rel_l2_err_all": round(err_all, 6),
        "weight_snr_db_all": round(min(snr_db, 999.0), 3),
    }


# ---------------------------------------------------------------------------
# 4. Balanced Thin-SVD Low-Rank FP16 Cartridge Storage (`MUST_FIX-4`)
# ---------------------------------------------------------------------------

def factorize_cartridge_fp16(cartridge: DBCartridge, rank: int) -> Dict[str, Any]:
    """Factorize dense cartridge projection deltas into balanced thin-SVD `(B_fp16, A_fp16)`."""
    r_req = max(1, int(rank))
    factors: Dict[int, Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = {}
    eff_ranks: List[float] = []
    total_bytes = 0
    total_params = 0

    for li, pr, delta in cartridge.iter_proj_deltas():
        dw = delta.detach().cpu().float()
        U, S, Vh = torch.linalg.svd(dw, full_matrices=False)
        r_eff = min(r_req, int(S.numel()))
        s_top = S[:r_eff].clamp_min(0.0)
        sqrt_s = torch.sqrt(s_top)
        B = (U[:, :r_eff] * sqrt_s.unsqueeze(0)).to(torch.float16).contiguous()
        A = (sqrt_s.unsqueeze(1) * Vh[:r_eff, :]).to(torch.float16).contiguous()
        factors.setdefault(int(li), {})[str(pr)] = (B, A)
        n_p = int(B.numel() + A.numel())
        total_params += n_p
        total_bytes += n_p * 2

        sv_pos = s_top[s_top > 1e-12]
        if sv_pos.numel() > 0:
            p_sv = sv_pos / sv_pos.sum()
            eff_r = float(torch.exp(-(p_sv * torch.log(p_sv)).sum()).item())
        else:
            eff_r = 0.0
        eff_ranks.append(eff_r)

    eff_rank_mean = float(np.mean(eff_ranks)) if eff_ranks else 0.0
    if eff_rank_mean > float(r_req) + 1e-4:
        raise AssertionError(f"Factorized effective_rank_mean={eff_rank_mean:.5f} exceeds rank={r_req}")

    return {
        "name": cartridge.name,
        "method": cartridge.method,
        "layers": [int(x) for x in cartridge.layers],
        "rank": int(r_req),
        "factors": factors,
        "cartridge_fp16_params": int(total_params),
        "cartridge_fp16_bytes": int(total_bytes),
        "effective_rank_mean": float(eff_rank_mean),
        "metadata": copy.deepcopy(cartridge.metadata),
    }


def reconstruct_cartridge_from_fp16_factors(payload: Dict[str, Any]) -> DBCartridge:
    """Reconstruct a `DBCartridge` strictly from stored `(B_fp16, A_fp16)` factors."""
    proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    deltas: Dict[int, torch.Tensor] = {}
    for li, pmap in sorted(payload["factors"].items()):
        li_i = int(li)
        proj_deltas[li_i] = {}
        for pr, (B_fp16, A_fp16) in pmap.items():
            dw = torch.matmul(B_fp16.float(), A_fp16.float()).contiguous()
            proj_deltas[li_i][str(pr)] = dw
            if str(pr) == "down_proj":
                deltas[li_i] = dw
    meta = copy.deepcopy(payload.get("metadata", {}))
    meta["fp16_factorized"] = True
    meta["cartridge_fp16_bytes"] = int(payload["cartridge_fp16_bytes"])
    meta["effective_rank_mean"] = float(payload["effective_rank_mean"])
    return DBCartridge(
        name=str(payload["name"]),
        method=str(payload["method"]),
        layers=[int(x) for x in payload["layers"]],
        deltas=deltas,
        metadata=meta,
        proj_deltas=proj_deltas,
    )


# ---------------------------------------------------------------------------
# 5. FP16 Gate / ABTT-3 Roundtrip & Byte Accounting (`MUST_FIX-4`)
# ---------------------------------------------------------------------------

def _fp16_roundtrip_np(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is None:
        return None
    return np.asarray(arr, dtype=np.float32).astype(np.float16).astype(np.float32)


def roundtrip_slda_gate_fp16(gate: Any) -> Any:
    """Return a copy of `PreBandIngressGate` with matrix params FP16-roundtripped.

    Keeps `slda_delta_scale`, `slda_alpha_inv_sqrt`, `slda_beta`, `slda_logit_scale`,
    and `tau_g_logit` strictly in `float32` (prevents cancellation error when `alpha` is tiny).
    """
    g = copy.deepcopy(gate)
    g._torch_cache = {}
    if getattr(g, "head_type", None) == "slda_margin":
        g.slda_mu = _fp16_roundtrip_np(g.slda_mu)
        g.slda_vt = _fp16_roundtrip_np(g.slda_vt)
        g.slda_pos_cents = _fp16_roundtrip_np(g.slda_pos_cents)
        g.slda_neg_cents = _fp16_roundtrip_np(g.slda_neg_cents)
        if g.slda_delta_scale is not None:
            g.slda_delta_scale = np.asarray(g.slda_delta_scale, dtype=np.float32).copy()
        g.slda_alpha_inv_sqrt = float(np.float32(g.slda_alpha_inv_sqrt))
        g.slda_beta = float(np.float32(g.slda_beta))
        g.slda_logit_scale = float(np.float32(g.slda_logit_scale))
        g.tau_g_logit = float(np.float32(g.tau_g_logit))
    return g


def roundtrip_key_bank_fp16(bank: Any) -> Any:
    """Return a copy of `StreamingKeyBank` with `ABTT-3` matrices FP16-roundtripped (`tau_key` fp32)."""
    b = copy.deepcopy(bank)
    b._torch_cache = {}
    b.abtt.mu_bg = _fp16_roundtrip_np(b.abtt.mu_bg)
    b.abtt.u_r = _fp16_roundtrip_np(b.abtt.u_r)
    b.tau_key = float(np.float32(b.tau_key))
    return b


def gate_and_router_bytes(gate: Any, bank: Any) -> Dict[str, int]:
    """Compute exact FP16-matrix + FP32-scalar storage accounting for Gate and KeyBank."""
    gate_mat_bytes = 0
    gate_fp32_scalar_bytes = 4  # tau_g_logit
    if getattr(gate, "head_type", None) == "slda_margin":
        for attr in ("slda_mu", "slda_vt", "slda_pos_cents", "slda_neg_cents"):
            arr = getattr(gate, attr, None)
            if arr is not None:
                gate_mat_bytes += int(arr.size) * 2
        ds = getattr(gate, "slda_delta_scale", None)
        if ds is not None:
            gate_fp32_scalar_bytes += int(ds.size) * 4
        gate_fp32_scalar_bytes += 3 * 4  # alpha_inv_sqrt, beta, logit_scale
    gate_slda_bytes_fp16 = int(gate_mat_bytes + gate_fp32_scalar_bytes)

    key_store_bytes = int(bank.k_store.nbytes)
    key_abtt_bytes_fp16 = int((bank.abtt.mu_bg.size + bank.abtt.u_r.size) * 2)
    key_tau_fp32_bytes = 4
    total_bytes = int(gate_slda_bytes_fp16 + key_store_bytes + key_abtt_bytes_fp16 + key_tau_fp32_bytes)

    return {
        "gate_slda_mat_bytes_fp16": int(gate_mat_bytes),
        "gate_slda_fp32_scalar_bytes": int(gate_fp32_scalar_bytes),
        "gate_slda_bytes_fp16": int(gate_slda_bytes_fp16),
        "key_store_bytes": int(key_store_bytes),
        "key_abtt_bytes_fp16": int(key_abtt_bytes_fp16),
        "key_tau_fp32_bytes": int(key_tau_fp32_bytes),
        "total_gate_and_router_bytes": int(total_bytes),
    }
