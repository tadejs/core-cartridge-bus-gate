"""Multi-Cartridge Sharded Routing, Subspace Interference & Single-Fact Revocation.

Provides zero-mutation, forward-hook-based routing across `K` independent `DBCartridge`
shards sharing a single frozen Transformer Core:

  1. Exact compressed compile-time `K_train` encoders (matching `exp10_v2` compression):
       - `pack_1bit_sign`       : 1-bit packed `uint8` sign codes (~32x vs fp32)
       - `make_jl_matrix` /
         `project_jl64`         : Shared deterministic JL-64 `float16` projection
                                  (28x vs fp32 at d=896; 152x vs fp32 at d_ff=4864)
  2. `ShardEntry` & `build_shard_entry`: stores a shard's cartridge, `PreBandIngressGate`,
     `LocalMidBandEgress`, and mean-centered `K_train` indices across `fp32`, `sign_1bit`,
     and `jl64` using the exact same `a_anchor_mean`.
  3. `ShardedCartridgeBank`: caches query `h_pre` and key vectors in ONE bare forward pass
     per batch and supports four routing/mounting modes with guaranteed `restore_diff == 0.0`:
       - `g_rel_disjoint`       : schema-level PreBandIngressGate top-1 routing
       - `additive_sum`         : simultaneous composed `sum_k Delta W_k` (interference probe)
       - `ktrain_top1`          : centered cosine / Hamming top-1 shard mount (`O(1)` inference)
       - `ktrain_top2_fallback` : falls back to top-2 shard if top-1 passes `tau_shard` yet
                                  returns `LocalMidBandEgress` MISS
  4. `revoke_single_fact_in_shard`: deletes 1 fact and recompiles ONLY its owning shard,
     leaving all untouched shards object-identical.
  5. `benchmark_ktrain_index_scaling`: pure-CPU vectorized scaling benchmark up to `N=100K`.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .benchmarks import wrap_qa
from .bus_controller import (
    DEFAULT_CAL_NEG_RELATIONS,
    LocalMidBandEgress,
    PreBandIngressGate,
    _build_parallel_delta_hooks,
    _extract_hidden_states,
    extract_local_egress_features,
    fit_local_midband_egress,
)
from .env import get_model_device, get_transformer_layers
from .operators import DBCartridge, build_value_masked_kl_mlp_db
from .splice import _make_logreg

_POPCOUNT_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
KTRAIN_MODES: Tuple[str, ...] = ("fp32", "sign_1bit", "jl64")
EXTENDED_KTRAIN_MODES: Tuple[str, ...] = ("fp32", "sign_1bit", "jl64", "jl64_1layer", "simhash_1layer_256bit")


# ---------------------------------------------------------------------------
# 1. Exact Compressed K_train Encoders (fp32 / 1-bit packed uint8 / JL-64 fp16)
# ---------------------------------------------------------------------------

def _l2_normalize(mat: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def _last_byte_mask(dim: int) -> int:
    rem = int(dim) % 8
    if rem == 0:
        return 0xFF
    return ((0xFF << (8 - rem)) & 0xFF)


def pack_1bit_sign(mat: np.ndarray) -> np.ndarray:
    """Pack sign bits of `(..., D)` vectors into `uint8` (`ceil(D/8)` bytes/vector).

    Positive / zero entries map to bit 1; negative entries map to bit 0.
    Trailing padding bits (when `D % 8 != 0`) are always 0.
    """
    x = np.asarray(mat, dtype=np.float32)
    bits = (x >= 0.0).astype(np.uint8)
    packed = np.packbits(bits, axis=-1, bitorder="big")
    return np.ascontiguousarray(packed, dtype=np.uint8)


def hamming_cosine_approx(
    q_packed: np.ndarray,
    k_packed: np.ndarray,
    dim: Optional[int] = None,
    *,
    k_chunk_size: int = 32768,
) -> np.ndarray:
    """Vectorized packed-`uint8` XOR + popcount LUT similarity in `[-1, 1]`.

    Returns `1 - 2 * hamming_dist / D`, which equals `mean(sign(q) * sign(k))`.
    Exact even when `dim % 8 != 0` because padded tail bits in both inputs are zero.
    """
    q = np.asarray(q_packed, dtype=np.uint8)
    k = np.asarray(k_packed, dtype=np.uint8)
    squeeze_q = False
    if q.ndim == 1:
        q = q[None, :]
        squeeze_q = True
    if k.ndim == 1:
        k = k[None, :]
    n_q, n_bytes = q.shape
    n_k = k.shape[0]
    if n_q == 0 or n_k == 0 or n_bytes == 0:
        out = np.zeros((n_q, n_k), dtype=np.float32)
        return out[0] if squeeze_q else out

    eff_dim = int(dim) if dim is not None else int(n_bytes * 8)
    inv_dim = 2.0 / float(max(1, eff_dim))
    if dim is not None and (int(dim) % 8 != 0):
        mask = np.uint8(_last_byte_mask(int(dim)))
        if not np.all((q[:, -1] & np.uint8(~mask & 0xFF)) == 0):
            q = q.copy()
            q[:, -1] &= mask
        if not np.all((k[:, -1] & np.uint8(~mask & 0xFF)) == 0):
            k = k.copy()
            k[:, -1] &= mask

    out = np.empty((n_q, n_k), dtype=np.float32)
    lut = _POPCOUNT_LUT
    chunk = max(1, int(k_chunk_size))
    for st in range(0, n_k, chunk):
        ed = min(n_k, st + chunk)
        kb = k[st:ed]  # (C, B)
        for qi in range(n_q):
            xor = np.bitwise_xor(kb, q[qi])
            hd = lut[xor].sum(axis=1, dtype=np.int32)
            out[qi, st:ed] = 1.0 - hd.astype(np.float32) * inv_dim
    return out[0] if squeeze_q else out


def make_jl_matrix(
    key_dim: int,
    proj_dim: int = 64,
    seed: int = 7,
    *,
    kind: str = "gaussian",
) -> np.ndarray:
    """Deterministic shared JL projection matrix `(key_dim, proj_dim)` in `float32`.

    Shared across ALL shards in a bank so projected keys live in the exact same subspace.
    """
    if key_dim <= 0 or proj_dim <= 0:
        raise ValueError(f"key_dim={key_dim} and proj_dim={proj_dim} must be positive.")
    rng = np.random.default_rng(int(seed))
    scale = 1.0 / math.sqrt(float(proj_dim))
    if kind == "gaussian":
        mat = rng.standard_normal((int(key_dim), int(proj_dim))).astype(np.float32) * scale
    elif kind == "rademacher":
        mat = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(int(key_dim), int(proj_dim))) * scale
    else:
        raise ValueError(f"Unknown JL kind {kind!r}; expected 'gaussian' or 'rademacher'.")
    return np.ascontiguousarray(mat, dtype=np.float32)


def project_jl64(mat: np.ndarray, jl_mat: np.ndarray) -> np.ndarray:
    """Project `(..., key_dim)` vectors through `jl_mat`, L2-normalize, and store as `float16`."""
    x = np.asarray(mat, dtype=np.float32)
    p = np.asarray(jl_mat, dtype=np.float32)
    proj = x @ p
    normed = _l2_normalize(proj)
    return np.ascontiguousarray(normed.astype(np.float16))


def make_simhash_matrix(key_dim: int, num_bits: int = 256, seed: int = 7) -> np.ndarray:
    """Deterministic unit-norm Gaussian hyperplanes `(key_dim, num_bits)` in `float32` for SimHash."""
    if key_dim <= 0 or num_bits <= 0:
        raise ValueError(f"key_dim={key_dim} and num_bits={num_bits} must be positive.")
    rng = np.random.default_rng(int(seed))
    mat = rng.standard_normal((int(key_dim), int(num_bits))).astype(np.float32)
    norms = np.linalg.norm(mat, axis=0, keepdims=True)
    return np.ascontiguousarray(mat / np.maximum(norms, 1e-8), dtype=np.float32)


def project_simhash_packed(mat: np.ndarray, hyperplanes: np.ndarray) -> np.ndarray:
    """Project `(..., key_dim)` vectors onto `hyperplanes` and pack sign bits as `uint8`."""
    x = np.asarray(mat, dtype=np.float32)
    hp = np.asarray(hyperplanes, dtype=np.float32)
    return pack_1bit_sign(x @ hp)


def _stratified_item_split(items: Sequence[Any], fit_frac: float = 2.0 / 3.0) -> Tuple[List[Any], List[Any]]:
    """Deterministically split items into `(fit_items, cal_items)` stratified by `subtype` (MUST_FIX-7)."""
    by_sub: Dict[str, List[Any]] = {}
    for it in items:
        sub = str(getattr(it, "subtype", "default") or "default")
        by_sub.setdefault(sub, []).append(it)
    fit_out: List[Any] = []
    cal_out: List[Any] = []
    for sub in sorted(by_sub.keys()):
        grp = by_sub[sub]
        if len(grp) <= 1:
            fit_out.extend(grp)
        else:
            n_fit = max(1, min(len(grp) - 1, int(round(len(grp) * float(fit_frac)))))
            fit_out.extend(grp[:n_fit])
            cal_out.extend(grp[n_fit:])
    return fit_out, cal_out


def compression_ratio_bytes(raw_bytes: int, compressed_bytes: int) -> float:
    """Return exact `raw_bytes / compressed_bytes` compression ratio."""
    if raw_bytes <= 0 or compressed_bytes <= 0:
        return 0.0
    return float(raw_bytes) / float(compressed_bytes)


def cartridge_fp16_kb(cartridge: DBCartridge) -> float:
    """Exact fp16 KB footprint (uses `n_params_lowrank` when available for low-rank cartridges)."""
    n_lr = cartridge.metadata.get("n_params_lowrank")
    if n_lr is not None and int(n_lr) > 0:
        return round(float(int(n_lr) * 2) / 1024.0, 2)
    total_elems = sum(int(t.numel()) for _li, _pr, t in cartridge.iter_proj_deltas())
    return round(float(total_elems * 2) / 1024.0, 2)


# ---------------------------------------------------------------------------
# 2. ShardEntry Dataclass & Builder
# ---------------------------------------------------------------------------

@dataclass
class ShardEntry:
    """Single compiled cartridge shard plus its Ingress/Egress gates & `K_train` indices."""
    shard_id: int
    name: str
    cartridge: DBCartridge
    relations: Tuple[str, ...]
    key_layers: Tuple[int, ...]
    key_space: str  # "mlp_u" for gate_up_down/up_down, "mlp_act" for down_only
    g_rel_pre: Optional[PreBandIngressGate]
    egress: Optional[LocalMidBandEgress]
    k_train_fp32: Dict[int, np.ndarray]   # {li: (N_shard, key_dim) centered L2-norm float32}
    k_train_1bit: Dict[int, np.ndarray]   # {li: (N_shard, ceil(key_dim/8)) uint8}
    k_train_jl64: Dict[int, np.ndarray]   # {li: (N_shard, proj_dim) float16}
    a_anchor_mean: Dict[int, np.ndarray]  # {li: (key_dim,) float32}
    n_facts: int
    compile_sec: float
    fp16_kb: float
    fact_ids: Tuple[str, ...] = ()
    key_dim: int = 0
    key_normalizers: Dict[int, Any] = field(default_factory=dict)
    g_rel_layers: Tuple[int, ...] = ()
    g_rel_tap_space: str = "layer_out"
    g_rel_pool_mode: str = "last"
    k_train_simhash_l0: Optional[np.ndarray] = None  # (N_shard, ceil(simhash_bits/8)) uint8 at min(key_layers)
    simhash_bits: int = 256

    def k_train_nbytes(self, mode: str, *, include_mean: bool = False) -> int:
        if mode == "fp32":
            kb = int(sum(arr.nbytes for arr in self.k_train_fp32.values()))
            mb = int(sum(arr.size * 2 for arr in self.a_anchor_mean.values())) if include_mean else 0
            return kb + mb
        if mode == "sign_1bit":
            kb = int(sum(arr.nbytes for arr in self.k_train_1bit.values()))
            mb = int(sum(arr.size * 2 for arr in self.a_anchor_mean.values())) if include_mean else 0
            return kb + mb
        if mode == "jl64":
            kb = int(sum(arr.nbytes for arr in self.k_train_jl64.values()))
            mb = int(sum(arr.size * 2 for arr in self.a_anchor_mean.values())) if include_mean else 0
            return kb + mb
        if mode == "jl64_1layer":
            if not self.key_layers or self.key_layers[0] not in self.k_train_jl64:
                return 0
            l0 = self.key_layers[0]
            kb = int(self.k_train_jl64[l0].nbytes)
            mb = (int(self.a_anchor_mean[l0].size) * 2) if (include_mean and l0 in self.a_anchor_mean) else 0
            return kb + mb
        if mode == "simhash_1layer_256bit":
            if self.k_train_simhash_l0 is None:
                return 0
            kb = int(self.k_train_simhash_l0.nbytes)
            l0 = self.key_layers[0] if self.key_layers else -1
            mb = (int(self.a_anchor_mean[l0].size) * 2) if (include_mean and l0 in self.a_anchor_mean) else 0
            return kb + mb
        raise ValueError(f"Unknown K_train mode {mode!r}; expected one of {KTRAIN_MODES}")

    def k_train_kb(self, mode: str, *, include_mean: bool = False) -> float:
        return round(float(self.k_train_nbytes(mode, include_mean=include_mean)) / 1024.0, 2)


def _to_numpy_f32(t: Any) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().float().cpu().numpy().astype(np.float32, copy=True)
    return np.asarray(t, dtype=np.float32)


def build_shard_entry(
    shard_id: int,
    name: str,
    cartridge: DBCartridge,
    *,
    relations: Sequence[str],
    key_space: Optional[str] = None,
    g_rel_pre: Optional[PreBandIngressGate] = None,
    egress: Optional[LocalMidBandEgress] = None,
    jl_mat: Optional[np.ndarray] = None,
    n_facts: Optional[int] = None,
    compile_sec: float = 0.0,
    fact_ids: Sequence[str] = (),
    proj_dim: int = 64,
    jl_seed: int = 7,
    simhash_mat: Optional[np.ndarray] = None,
    simhash_bits: int = 256,
    simhash_seed: int = 17,
    k_train_is_col_major: bool = True,
    key_layers: Optional[Sequence[int]] = None,
    k_train_override: Optional[Dict[int, Any]] = None,
    a_anchor_mean_override: Optional[Dict[int, Any]] = None,
    key_normalizers: Optional[Dict[int, Any]] = None,
    g_rel_layers: Optional[Sequence[int]] = None,
    g_rel_tap_space: str = "layer_out",
    g_rel_pool_mode: str = "last",
    allow_index_free: bool = False,
) -> ShardEntry:
    """Build a `ShardEntry` encoding `K_train` across `fp32`, `sign_1bit`, and `jl64`.

    Uses the exact same `a_anchor_mean` centering across all three precisions.
    `build_value_masked_kl_mlp_db` stores `K_train[li]` as `(key_dim, N_shard)` (col-major);
    when `k_train_is_col_major=True` (default), arrays are transposed to `(N_shard, key_dim)`.
    When `key_layers` / `k_train_override` / `key_normalizers` are supplied, supports decoupled
    early-layer ABTT-normalized key indices sharing the exact same subspace across all 3 modes.
    When `allow_index_free=True` and `K_train` is `None`/empty, builds a `0 B` index-free entry.
    """
    eff_key_space = str(key_space or cartridge.metadata.get("key_space") or "mlp_u")
    eff_key_layers = tuple(sorted(int(li) for li in (key_layers if key_layers is not None else cartridge.layers)))
    k_raw_map = k_train_override if k_train_override is not None else cartridge.metadata.get("K_train")
    m_raw_map = (cartridge.metadata.get("a_anchor_mean") or {}) if k_train_override is None else {}
    m_over_map: Dict[int, Any] = dict(a_anchor_mean_override or {})
    norm_map: Dict[int, Any] = dict(key_normalizers or {})

    k_fp32: Dict[int, np.ndarray] = {}
    k_1bit: Dict[int, np.ndarray] = {}
    k_jl64: Dict[int, np.ndarray] = {}
    a_means: Dict[int, np.ndarray] = {}
    k_simhash_l0: Optional[np.ndarray] = None

    detected_dim = 0
    detected_n = 0
    shared_jl = jl_mat
    shared_sh = simhash_mat

    if not k_raw_map:
        if not allow_index_free:
            raise ValueError(
                f"Cartridge {cartridge.name!r} missing K_train; pass allow_index_free=True for 0 KB shards."
            )
    else:
        for li_pos, li in enumerate(eff_key_layers):
            if li not in k_raw_map:
                if allow_index_free:
                    continue
                raise ValueError(f"Cartridge {cartridge.name!r} missing K_train for layer {li}.")
            k_np = _to_numpy_f32(k_raw_map[li])
            if k_np.ndim != 2:
                raise ValueError(f"Expected 2D K_train at layer {li}, got shape {k_np.shape}.")
            if k_train_is_col_major:
                k_np = np.ascontiguousarray(k_np.T)  # (N_shard, key_dim)
            n_rows, k_dim = int(k_np.shape[0]), int(k_np.shape[1])
            if detected_dim == 0:
                detected_dim = k_dim
                detected_n = n_rows
            elif k_dim != detected_dim:
                raise ValueError(f"Inconsistent key_dim across layers: {k_dim} vs {detected_dim}.")

            if li in norm_map and norm_map[li] is not None:
                centered = norm_map[li].transform_np(k_np, normalize=False)
                a_m = np.zeros((k_dim,), dtype=np.float32)
            else:
                if li in m_over_map and m_over_map[li] is not None:
                    a_m = _to_numpy_f32(m_over_map[li]).reshape(-1)
                    if a_m.shape[0] != k_dim:
                        raise ValueError(f"a_anchor_mean_override dim {a_m.shape[0]} != key_dim {k_dim} at layer {li}.")
                elif li in m_raw_map:
                    a_m = _to_numpy_f32(m_raw_map[li]).reshape(-1)
                    if a_m.shape[0] != k_dim:
                        raise ValueError(f"a_anchor_mean dim {a_m.shape[0]} != key_dim {k_dim} at layer {li}.")
                elif k_train_override is not None:
                    a_m = k_np.mean(axis=0).astype(np.float32)
                else:
                    a_m = np.zeros((k_dim,), dtype=np.float32)
                centered = k_np - a_m[None, :]

            if shared_jl is None:
                shared_jl = make_jl_matrix(k_dim, proj_dim=proj_dim, seed=jl_seed)
            elif shared_jl.shape[0] != k_dim:
                raise ValueError(
                    f"jl_mat input dim {shared_jl.shape[0]} != key_dim {k_dim} (key_space={eff_key_space})."
                )

            if li_pos == 0:
                if shared_sh is None:
                    shared_sh = make_simhash_matrix(k_dim, num_bits=simhash_bits, seed=simhash_seed)
                elif shared_sh.shape[0] != k_dim:
                    raise ValueError(
                        f"simhash_mat input dim {shared_sh.shape[0]} != key_dim {k_dim}."
                    )

            centered = np.nan_to_num(centered, nan=0.0, posinf=1e4, neginf=-1e4)
            a_means[li] = np.ascontiguousarray(a_m, dtype=np.float32)
            k_fp32[li] = np.ascontiguousarray(_l2_normalize(centered), dtype=np.float32)
            k_1bit[li] = pack_1bit_sign(centered)
            k_jl64[li] = project_jl64(centered, shared_jl)
            if li_pos == 0 and shared_sh is not None:
                k_simhash_l0 = project_simhash_packed(centered, shared_sh)

    eff_g_rel_layers = (
        tuple(int(x) for x in g_rel_layers)
        if g_rel_layers is not None
        else (tuple(int(x) for x in g_rel_pre.layers) if (g_rel_pre is not None and g_rel_pre.layers) else ())
    )
    eff_n_facts = int(n_facts) if n_facts is not None else (len(fact_ids) if fact_ids else detected_n)
    return ShardEntry(
        shard_id=int(shard_id),
        name=str(name),
        cartridge=cartridge,
        relations=tuple(str(r) for r in relations),
        key_layers=eff_key_layers,
        key_space=eff_key_space,
        g_rel_pre=g_rel_pre,
        egress=egress,
        k_train_fp32=k_fp32,
        k_train_1bit=k_1bit,
        k_train_jl64=k_jl64,
        a_anchor_mean=a_means,
        n_facts=eff_n_facts,
        compile_sec=float(compile_sec),
        fp16_kb=cartridge_fp16_kb(cartridge),
        fact_ids=tuple(str(fid) for fid in fact_ids),
        key_dim=detected_dim,
        key_normalizers=norm_map,
        g_rel_layers=eff_g_rel_layers,
        g_rel_tap_space=str(g_rel_tap_space),
        g_rel_pool_mode=str(g_rel_pool_mode),
        k_train_simhash_l0=k_simhash_l0,
        simhash_bits=int(shared_sh.shape[1]) if shared_sh is not None else int(simhash_bits),
    )


# ---------------------------------------------------------------------------
# 3. Schema-Agnostic Pre-Band Ingress Gate Builder (for Regime 4A)
# ---------------------------------------------------------------------------

def _relation_template_prompts(ent: str, rel: str, split: str = "train") -> List[str]:
    """Strictly 3-way disjoint, word-order-balanced template prompts per split."""
    if split == "train":
        return [
            wrap_qa(f"Identify the {rel} of {ent}."),
            wrap_qa(f"For {ent}, identify the {rel}."),
        ]
    if split == "cal":
        return [
            wrap_qa(f"Under which {rel} is {ent} cataloged?"),
            wrap_qa(f"In {ent}'s record, what is the {rel}?"),
        ]
    if split == "eval":
        return [
            wrap_qa(f"What is the {rel} of {ent}?"),
            wrap_qa(f"Tell me {ent}'s {rel}."),
        ]
    raise ValueError(f"Unknown template split {split!r}; expected 'train', 'cal', or 'eval'.")


@torch.no_grad()
def _extract_mlp_u_rel_features(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layers: Sequence[int],
    *,
    pool_mode: str = "last",
    batch_size: int = 8,
) -> np.ndarray:
    """Extract concatenated `mlp_u` relation features `(N, len(layers)*d)` with left-padding safety."""
    from .tap_gate import build_content_token_mask, get_mlp_u_hook_module

    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else (getattr(tok, "eos_token_id", None) or 0)
    l_list = [int(li) for li in layers]
    seqs = [tok.encode(str(p), add_special_tokens=True) for p in prompts]
    chunks: List[np.ndarray] = []

    for st in range(0, len(seqs), max(1, int(batch_size))):
        batch = seqs[st : st + max(1, int(batch_size))]
        mlen = max(len(s) for s in batch)
        ids = torch.full((len(batch), mlen), int(pad_id), dtype=torch.long)
        am = torch.zeros((len(batch), mlen), dtype=torch.long)
        for bi, s in enumerate(batch):
            ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            am[bi, mlen - len(s) :] = 1
        buf: Dict[int, torch.Tensor] = {}
        handles: List[Any] = []
        for li in l_list:
            def _cap(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                buf[idx] = inp[0].detach().float()
            handles.append(get_mlp_u_hook_module(all_layers[li]).register_forward_pre_hook(_cap))
        try:
            _ = model(input_ids=ids.to(dev), attention_mask=am.to(dev), use_cache=False)
        except TypeError:
            _ = model(input_ids=ids.to(dev), attention_mask=am.to(dev))
        finally:
            for h in handles:
                h.remove()

        cm = build_content_token_mask(tok, ids, am, strip_qa_wrapper=True, clause_window=False).to(dev) if pool_mode != "last" else None
        per_l = []
        for li in l_list:
            u = buf[li]
            if pool_mode == "last":
                per_l.append(u[:, -1, :].cpu().numpy().astype(np.float32))
            elif pool_mode == "mean":
                assert cm is not None
                cf = cm.unsqueeze(-1).float().to(u.device)
                vec = (u * cf).sum(dim=1) / cf.sum(dim=1).clamp_min(1.0)
                per_l.append(vec.cpu().numpy().astype(np.float32))
            else:
                assert cm is not None
                vec = u.masked_fill(~cm.unsqueeze(-1).to(u.device), -1e9).max(dim=1).values
                per_l.append(vec.cpu().numpy().astype(np.float32))
        chunks.append(np.concatenate(per_l, axis=-1))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 0), dtype=np.float32)


def fit_shard_ingress_gate(
    model: nn.Module,
    tok: Any,
    cal_null_entities: Sequence[str],
    mid_band: Sequence[int],
    pos_relations: Sequence[str],
    neg_relations: Sequence[str] = (),
    *,
    cal_pos_prompts_for_tau: Optional[Sequence[str]] = None,
    neg_cal_prompts: Optional[Sequence[str]] = None,
    bench: Optional[Dict[str, Any]] = None,
    include_post_tap: bool = False,
    gate_temp: float = 3.0,
    c_reg: float = 0.25,
    cal_tpr_target: float = 0.98,
    batch_size: int = 8,
    g_rel_layers: Optional[Sequence[int]] = None,
    tap_space: str = "layer_out",
    rel_pool_mode: str = "last",
) -> PreBandIngressGate:
    """Fit a causal `PreBandIngressGate` for arbitrary shard relations strictly on `CAL_NULL` entities.

    Uses symmetric `TRAIN` templates (ZERO `EVAL` leakage!) for both `pos_relations` and
    `neg_relations`, and defensively excludes any `pos_relations` collision from
    `DEFAULT_CAL_NEG_RELATIONS`. Supports custom `g_rel_layers`, `tap_space='mlp_u'`, and
    `rel_pool_mode in {'last', 'mean', 'max'}` for decoupled 1-pass backplanes. Uses
    subtype-stratified `F_cal`/`R_cal` splits (MUST_FIX-7), strict paragraph split on `L_cal`
    (`[:8]` fit / `[8:]` cal), and disjoint `neg_cal_prompts` when provided (or `CAL_FRAMES` +
    `L_cal[8:]` fallback) so `neg_cal` is never 100% in-sample.
    """
    layer_pre = max(0, int(min(mid_band)) - 1)
    layer_mid = int(max(mid_band))
    if g_rel_layers is not None:
        layers = [int(li) for li in g_rel_layers]
    else:
        layers = [layer_pre, layer_mid] if include_post_tap else [layer_pre]

    pos_rel_set = {str(r).lower() for r in pos_relations}
    pos_prompts: List[str] = []
    neg_prompts: List[str] = []
    auto_neg_cal: List[str] = []
    for ent in cal_null_entities:
        for rel in pos_relations:
            pos_prompts.extend(_relation_template_prompts(ent, rel, split="train"))
        for rel in neg_relations:
            neg_prompts.extend(_relation_template_prompts(ent, rel, split="train"))
            auto_neg_cal.extend(_relation_template_prompts(ent, rel, split="cal"))
        for _rel, rf_t, ef_t in DEFAULT_CAL_NEG_RELATIONS:
            if _rel.lower() in pos_rel_set:
                continue
            neg_prompts.append(wrap_qa(rf_t.format(ent=ent)))
            neg_prompts.append(wrap_qa(ef_t.format(ent=ent)))

    if bench is not None:
        if "F_cal" in bench:
            f_fit, f_cal = _stratified_item_split(bench["F_cal"], fit_frac=2.0 / 3.0)
            neg_prompts.extend([it.prompt for it in f_fit])
            auto_neg_cal.extend([it.prompt for it in f_cal])
        if "R_cal" in bench:
            r_fit, r_cal = _stratified_item_split(bench["R_cal"], fit_frac=2.0 / 3.0)
            neg_prompts.extend([it.prompt for it in r_fit])
            auto_neg_cal.extend([it.prompt for it in r_cal])
        if "L_cal" in bench:
            l_all = [str(x) for x in bench["L_cal"]]
            n_l_fit = max(1, min(8, (2 * len(l_all)) // 3)) if len(l_all) >= 2 else len(l_all)
            l_fit = l_all[:n_l_fit]
            l_cal = l_all[n_l_fit:]
            neg_prompts.extend([x[:240] for x in l_fit])
            auto_neg_cal.extend([x[:240] for x in l_cal])

    def _extract_fn(pr_list: Sequence[str]) -> np.ndarray:
        if tap_space == "mlp_u":
            return _extract_mlp_u_rel_features(model, tok, pr_list, layers, pool_mode=rel_pool_mode, batch_size=batch_size)
        arr = _extract_hidden_states(model, tok, pr_list, layers, batch_size=batch_size)
        assert isinstance(arr, np.ndarray)
        return arr

    X_pos = _extract_fn(pos_prompts)
    X_neg = _extract_fn(neg_prompts)
    X_all = np.concatenate([X_pos, X_neg], axis=0)
    y_all = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])

    scaler = StandardScaler().fit(X_all)
    clf = _make_logreg(alpha=1.0 / max(float(c_reg), 1e-6), max_iter=500, class_weight="balanced")
    clf.fit(scaler.transform(X_all), y_all)

    tr_logits = clf.decision_function(scaler.transform(X_all))
    tr_auroc = float(roc_auc_score(y_all, tr_logits)) if len(np.unique(y_all)) >= 2 else 0.5
    pos_cal_logits = tr_logits[: len(X_pos)]
    eff_neg_cal = list(neg_cal_prompts) if neg_cal_prompts is not None else auto_neg_cal
    if eff_neg_cal:
        X_neg_cal = _extract_hidden_states(model, tok, eff_neg_cal, layers, batch_size=batch_size)
        assert isinstance(X_neg_cal, np.ndarray)
        neg_cal_logits = clf.decision_function(scaler.transform(X_neg_cal))
    else:
        neg_cal_logits = tr_logits[len(X_pos) :]
    if cal_pos_prompts_for_tau:
        X_in_cal = _extract_fn(cal_pos_prompts_for_tau)
        pos_cal_logits = clf.decision_function(scaler.transform(X_in_cal))

    q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
    pos_q = float(np.quantile(pos_cal_logits, q_lo)) if len(pos_cal_logits) else 0.0
    pos_q05 = float(np.quantile(pos_cal_logits, 0.05)) if len(pos_cal_logits) else 0.0
    neg_p95 = float(np.quantile(neg_cal_logits, 0.95)) if len(neg_cal_logits) else 0.0
    # MUST_FIX-7: smooth pos_q02 -> pos_q05 backoff before dropping neg_p95
    if pos_q >= neg_p95:
        tau_g_logit = neg_p95 + 0.25 * (pos_q - neg_p95)
    elif pos_q05 >= neg_p95:
        tau_g_logit = neg_p95 + 0.15 * (pos_q05 - neg_p95)
    else:
        tau_g_logit = pos_q05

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
# 4. Zero-Mutation Additive Sum & Single-Shard Mount Context Managers
# ---------------------------------------------------------------------------

@contextmanager
def mount_single_shard(model: nn.Module, shard: ShardEntry, *, scale: float = 1.0) -> Iterator[None]:
    """Mount exactly 1 shard via zero-mutation parallel forward hooks (`restore_diff == 0.0`)."""
    scale_fn = (lambda _li, _a: float(scale)) if float(scale) != 1.0 else None
    handles, _ = _build_parallel_delta_hooks(model, shard.cartridge, scale_fn=scale_fn)
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextmanager
def mount_additive_sum(
    model: nn.Module,
    shards: Sequence[ShardEntry],
    *,
    scale: float = 1.0,
) -> Iterator[Dict[Tuple[int, str], torch.Tensor]]:
    """Mount `sum_{k=1}^K Delta W_k` simultaneously via composed zero-mutation hooks.

    Sums all per-`(layer, proj)` deltas across `shards` before attaching ONE hook per
    `(layer, proj)` so hooks can NEVER overwrite each other (exact additive composition).
    """
    if not shards:
        yield {}
        return
    all_layers = get_transformer_layers(model)
    summed: Dict[Tuple[int, str], torch.Tensor] = {}
    for s in shards:
        for li, pr, delta in s.cartridge.iter_proj_deltas():
            key = (int(li), str(pr))
            d_cpu = delta.detach().float().cpu()
            if key in summed:
                summed[key] = summed[key] + d_cpu
            else:
                summed[key] = d_cpu.clone()

    handles: List[Any] = []
    sc = float(scale)
    try:
        for (li, pr), d_sum in sorted(summed.items()):
            mod = getattr(all_layers[li].mlp, pr)
            D_t = (d_sum * sc).to(device=mod.weight.device, dtype=torch.float32)

            def _hook(_m: nn.Module, inp: Tuple[Any, ...], out: torch.Tensor, D_mat: torch.Tensor = D_t) -> torch.Tensor:
                d_out = inp[0].float() @ D_mat.T
                return out + d_out.to(out.dtype)

            handles.append(mod.register_forward_hook(_hook))
        yield summed
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def measure_restore_diff(model: nn.Module, tok: Any, probe_prompt: str, baseline_logits: torch.Tensor) -> float:
    """Return max absolute logit drift against `baseline_logits` (must be `0.0`)."""
    dev = get_model_device(model)
    ids = tok.encode(probe_prompt, return_tensors="pt", add_special_tokens=True).to(dev)
    try:
        cur = model(input_ids=ids, use_cache=False).logits.detach().float().cpu()
    except TypeError:
        cur = model(input_ids=ids).logits.detach().float().cpu()
    return float((cur - baseline_logits.detach().float().cpu()).abs().max().item())


# ---------------------------------------------------------------------------
# 5. ShardedCartridgeBank — Single-Pass Cached Multi-Shard Router
# ---------------------------------------------------------------------------

def calibrate_tau_shard(
    cal_in_scores: np.ndarray,
    cal_ood_scores: np.ndarray,
    *,
    target_tpr: float = 0.95,
) -> Dict[str, float]:
    """Calibrate `tau_shard` strictly on `CAL` pools (zero `EVAL` leakage)."""
    in_s = np.asarray(cal_in_scores, dtype=np.float64).reshape(-1)
    ood_s = np.asarray(cal_ood_scores, dtype=np.float64).reshape(-1)
    if in_s.size == 0 and ood_s.size == 0:
        return {"tau_shard": 0.0, "cal_tpr": 0.0, "cal_tnr": 0.0, "cal_auroc": 0.5}
    if ood_s.size == 0:
        q = max(0.0, min(1.0, 1.0 - float(target_tpr)))
        tau = float(np.quantile(in_s, q))
        return {"tau_shard": round(tau, 5), "cal_tpr": round(float(np.mean(in_s >= tau)), 4), "cal_tnr": 0.0, "cal_auroc": 0.5}
    if in_s.size == 0:
        tau = float(np.quantile(ood_s, 0.95)) + 1e-4
        return {"tau_shard": round(tau, 5), "cal_tpr": 0.0, "cal_tnr": round(float(np.mean(ood_s < tau)), 4), "cal_auroc": 0.5}

    y = np.concatenate([np.ones(in_s.size), np.zeros(ood_s.size)])
    s = np.concatenate([in_s, ood_s])
    auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) >= 2 and float(np.ptp(s)) > 0 else 0.5

    q_lo = max(0.0, min(1.0, 1.0 - float(target_tpr)))
    in_q = float(np.quantile(in_s, q_lo))
    ood_p95 = float(np.quantile(ood_s, 0.95))
    if in_q >= ood_p95:
        tau = ood_p95 + 0.35 * (in_q - ood_p95)
    else:
        # SHOULD_FIX-5: restrict balanced-accuracy search to candidates honoring >= max(0.0, target_tpr - 0.05)
        tpr_floor = max(0.0, float(target_tpr) - 0.05)
        vals = np.unique(s)
        cands = 0.5 * (vals[:-1] + vals[1:]) if vals.size >= 2 else vals
        best_bal, best_tau = -1.0, in_q
        for t in cands:
            tpr_t = float(np.mean(in_s >= t))
            if tpr_t + 1e-12 < tpr_floor:
                continue
            bal = 0.5 * (tpr_t + float(np.mean(ood_s < t)))
            if bal > best_bal + 1e-12:
                best_bal = bal
                best_tau = float(t)
        tau = best_tau
    return {
        "tau_shard": round(float(tau), 5),
        "cal_tpr": round(float(np.mean(in_s >= tau)), 4),
        "cal_tnr": round(float(np.mean(ood_s < tau)), 4),
        "cal_auroc": round(float(auroc), 4),
    }


@dataclass
class QueryFeatureCache:
    """Single-pass bare forward-pass cache reused across all `K` shards and all 3 precisions."""
    prompts: List[str]
    h_pre: Optional[np.ndarray]                   # (N, d) float32 at pre_layer (last token)
    keys: Dict[int, List[np.ndarray]]             # {li: list of N arrays each (T_i, key_dim) float32}
    key_space: str
    pre_layer: Optional[int]
    extract_sec: float
    content_masks: Optional[List[np.ndarray]] = None
    rel_feats_by_layer: Dict[int, np.ndarray] = field(default_factory=dict)
    mlp_l0_h: Optional[List[np.ndarray]] = None       # list of N (T_i, d) float32 at min(key_layers)
    mlp_l0_g0: Optional[List[np.ndarray]] = None      # list of N (T_i, d_ff) float32 at min(key_layers)
    mlp_l0_u0: Optional[List[np.ndarray]] = None      # list of N (T_i, d_ff) float32 at min(key_layers)
    mlp_l0_y0_norm: Optional[List[np.ndarray]] = None # list of N (T_i,) float32 at min(key_layers)
    mlp_l0_layer: Optional[int] = None


class ShardedCartridgeBank:
    """Bank of `K` independent `ShardEntry` cartridges sharing one frozen Transformer Core."""

    def __init__(
        self,
        shards: Sequence[ShardEntry],
        *,
        jl_mat: Optional[np.ndarray] = None,
        simhash_mat: Optional[np.ndarray] = None,
        tau_shard_by_mode: Optional[Dict[str, float]] = None,
        tau_g: Optional[float] = None,
    ) -> None:
        self.shards: List[ShardEntry] = list(shards)
        self.jl_mat: Optional[np.ndarray] = None if jl_mat is None else np.ascontiguousarray(jl_mat, dtype=np.float32)
        self.simhash_mat: Optional[np.ndarray] = (
            None if simhash_mat is None else np.ascontiguousarray(simhash_mat, dtype=np.float32)
        )
        self.tau_shard_by_mode: Dict[str, float] = dict(tau_shard_by_mode or {})
        self.tau_g: Optional[float] = tau_g

    @property
    def k(self) -> int:
        return len(self.shards)

    @property
    def key_layers(self) -> Tuple[int, ...]:
        if not self.shards:
            return ()
        return self.shards[0].key_layers

    @property
    def key_space(self) -> str:
        if not self.shards:
            return "mlp_u"
        return self.shards[0].key_space

    @property
    def pre_layer(self) -> Optional[int]:
        for s in self.shards:
            if s.g_rel_pre is not None and s.g_rel_pre.layers:
                return int(s.g_rel_pre.layers[0])
        return None

    def total_fp16_kb(self) -> float:
        return round(float(sum(s.fp16_kb for s in self.shards)), 2)

    def total_ktrain_nbytes(self, mode: str, *, include_mean: bool = False) -> int:
        k_bytes = int(sum(s.k_train_nbytes(mode, include_mean=False) for s in self.shards))
        if not include_mean:
            return k_bytes
        seen_means: set = set()
        m_bytes = 0
        for s in self.shards:
            layers_use = s.key_layers[:1] if mode in ("jl64_1layer", "simhash_1layer_256bit") else s.key_layers
            for li in layers_use:
                arr = s.a_anchor_mean.get(li)
                if arr is None:
                    continue
                m_key = (int(li), arr.tobytes())
                if m_key not in seen_means:
                    seen_means.add(m_key)
                    m_bytes += int(arr.size) * 2  # fp16 shared Core mean
        return k_bytes + m_bytes

    def total_ktrain_kb(self, mode: str, *, include_mean: bool = False) -> float:
        return round(float(self.total_ktrain_nbytes(mode, include_mean=include_mean)) / 1024.0, 2)

    def subset(self, k: int) -> "ShardedCartridgeBank":
        return ShardedCartridgeBank(
            self.shards[: int(k)],
            jl_mat=self.jl_mat,
            simhash_mat=self.simhash_mat,
            tau_shard_by_mode=self.tau_shard_by_mode,
            tau_g=self.tau_g,
        )

    @torch.no_grad()
    def extract_query_cache(
        self,
        model: nn.Module,
        tok: Any,
        prompts: Sequence[str],
        *,
        pre_layer: Optional[int] = None,
        key_layers: Optional[Sequence[int]] = None,
        key_space: Optional[str] = None,
        batch_size: int = 16,
        rel_layers: Optional[Sequence[int]] = None,
        rel_tap_space: str = "layer_out",
        rel_pool_mode: str = "last",
        compute_content_masks: bool = False,
        capture_mlp_base: bool = False,
    ) -> QueryFeatureCache:
        """Extract `h_pre`, `rel_feats_by_layer`, `content_masks`, and per-token MLP keys in ONE bare pass.

        When `capture_mlp_base=True`, additionally caches layer-`l0 = min(key_layers)` bare
        SwiGLU tensors (`h`, `g0`, `u0`, `||y0||_2`) for 0 KB index-free shard scoring.
        """
        t0 = time.perf_counter()
        prompt_list = [str(p) for p in prompts]
        eff_pre = self.pre_layer if pre_layer is None else int(pre_layer)
        eff_keys = list(self.key_layers if key_layers is None else sorted(set(int(li) for li in key_layers)))
        eff_rels = sorted(set(int(li) for li in rel_layers)) if rel_layers is not None else []
        eff_space = str(self.key_space if key_space is None else key_space)

        all_layers = get_transformer_layers(model)
        dev = get_model_device(model)
        _pid = getattr(tok, "pad_token_id", None)
        if _pid is None:
            _pid = getattr(tok, "eos_token_id", None)
        pad_id = int(_pid) if _pid is not None else 0

        h_pre_chunks: List[np.ndarray] = []
        rel_chunks: Dict[int, List[np.ndarray]] = {li: [] for li in eff_rels}
        keys_out: Dict[int, List[np.ndarray]] = {li: [] for li in eff_keys}
        cmasks_out: Optional[List[np.ndarray]] = [] if compute_content_masks else None
        do_l0 = bool(capture_mlp_base and eff_keys)
        l0: Optional[int] = int(eff_keys[0]) if do_l0 else None
        l0_h_out: Optional[List[np.ndarray]] = [] if do_l0 else None
        l0_g0_out: Optional[List[np.ndarray]] = [] if do_l0 else None
        l0_u0_out: Optional[List[np.ndarray]] = [] if do_l0 else None
        l0_y0_norm_out: Optional[List[np.ndarray]] = [] if do_l0 else None
        seqs = [tok.encode(p, add_special_tokens=True) for p in prompt_list]

        for st in range(0, len(seqs), max(1, int(batch_size))):
            batch = seqs[st : st + max(1, int(batch_size))]
            mlen = max(len(s) for s in batch)
            in_ids = torch.full((len(batch), mlen), int(pad_id), dtype=torch.long)
            amask = torch.zeros((len(batch), mlen), dtype=torch.long)
            lens: List[int] = []
            for bi, s in enumerate(batch):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1
                lens.append(len(s))

            pre_buf: Dict[str, torch.Tensor] = {}
            r_buf: Dict[int, torch.Tensor] = {}
            k_buf: Dict[int, torch.Tensor] = {}
            l0_buf: Dict[str, torch.Tensor] = {}
            handles: List[Any] = []

            if eff_pre is not None:
                def _cap_pre(_m: Any, _i: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    pre_buf["h"] = t.detach().float()
                handles.append(all_layers[eff_pre].register_forward_hook(_cap_pre))

            for li in eff_rels:
                if rel_tap_space == "mlp_u":
                    def _cap_ru(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                        r_buf[idx] = inp[0].detach().float()
                    handles.append(all_layers[li].mlp.register_forward_pre_hook(_cap_ru))
                else:
                    def _cap_ro(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        r_buf[idx] = t.detach().float()
                    handles.append(all_layers[li].register_forward_hook(_cap_ro))

            for li in eff_keys:
                if eff_space == "mlp_u":
                    def _cap_u_mlp(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                        k_buf[idx] = inp[0].detach().float()
                    handles.append(all_layers[li].mlp.register_forward_pre_hook(_cap_u_mlp))
                elif eff_space == "mlp_act":
                    def _cap_act(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                        k_buf[idx] = inp[0].detach().float()
                    handles.append(all_layers[li].mlp.down_proj.register_forward_pre_hook(_cap_act))
                else:
                    raise ValueError(f"Unknown key_space {eff_space!r}; expected 'mlp_u' or 'mlp_act'.")

            if do_l0 and l0 is not None:
                l0_mlp = all_layers[l0].mlp
                if eff_space != "mlp_u":
                    if hasattr(l0_mlp, "up_proj"):
                        def _cap_l0_h(_m: Any, inp: Tuple[Any, ...]) -> None:
                            l0_buf["h"] = inp[0].detach().float()
                        handles.append(l0_mlp.up_proj.register_forward_pre_hook(_cap_l0_h))
                    else:
                        def _cap_l0_h_mlp(_m: Any, inp: Tuple[Any, ...]) -> None:
                            l0_buf["h"] = inp[0].detach().float()
                        handles.append(l0_mlp.register_forward_pre_hook(_cap_l0_h_mlp))
                if hasattr(l0_mlp, "gate_proj"):
                    def _cap_l0_g(_m: Any, _i: Any, out: torch.Tensor) -> None:
                        l0_buf["g0"] = out.detach().float()
                    handles.append(l0_mlp.gate_proj.register_forward_hook(_cap_l0_g))
                if hasattr(l0_mlp, "up_proj"):
                    def _cap_l0_u(_m: Any, _i: Any, out: torch.Tensor) -> None:
                        l0_buf["u0"] = out.detach().float()
                    handles.append(l0_mlp.up_proj.register_forward_hook(_cap_l0_u))

                def _cap_l0_y(_m: Any, _i: Any, out: Any) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    l0_buf["y0_norm"] = torch.linalg.norm(t.detach().float(), dim=-1)
                handles.append(l0_mlp.register_forward_hook(_cap_l0_y))

            try:
                _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
            except TypeError:
                _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
            finally:
                for h in handles:
                    h.remove()

            cm_batch: Optional[torch.Tensor] = None
            if compute_content_masks or (eff_rels and rel_pool_mode != "last"):
                from .tap_gate import build_content_token_mask
                cm_batch = build_content_token_mask(tok, in_ids, amask, strip_qa_wrapper=True, clause_window=False)
                if cmasks_out is not None:
                    cm_np = cm_batch.cpu().numpy()
                    for bi, slen in enumerate(lens):
                        cmasks_out.append(np.ascontiguousarray(cm_np[bi, :slen], dtype=bool))

            if eff_pre is not None:
                h_t = pre_buf["h"]
                b_idx = torch.arange(len(batch), device=h_t.device)
                t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=h_t.device)
                h_pre_chunks.append(h_t[b_idx, t_idx, :].cpu().numpy().astype(np.float32))

            for li in eff_rels:
                rt = r_buf[li]
                if rel_pool_mode == "last":
                    b_idx = torch.arange(len(batch), device=rt.device)
                    t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=rt.device)
                    rel_chunks[li].append(rt[b_idx, t_idx, :].cpu().numpy().astype(np.float32))
                elif rel_pool_mode == "mean":
                    assert cm_batch is not None
                    cf = cm_batch.unsqueeze(-1).float().to(rt.device)
                    vec = (rt * cf).sum(dim=1) / cf.sum(dim=1).clamp_min(1.0)
                    rel_chunks[li].append(vec.cpu().numpy().astype(np.float32))
                else:
                    assert cm_batch is not None
                    vec = rt.masked_fill(~cm_batch.unsqueeze(-1).to(rt.device), -1e9).max(dim=1).values
                    rel_chunks[li].append(vec.cpu().numpy().astype(np.float32))

            for li in eff_keys:
                kt = k_buf[li].cpu().numpy().astype(np.float32)
                for bi, slen in enumerate(lens):
                    keys_out[li].append(np.ascontiguousarray(kt[bi, :slen, :]))

            if do_l0 and l0 is not None:
                assert l0_h_out is not None and l0_g0_out is not None and l0_u0_out is not None and l0_y0_norm_out is not None
                h_src = k_buf[l0] if eff_space == "mlp_u" else l0_buf["h"]
                h_np = h_src.cpu().numpy().astype(np.float32)
                g_np = l0_buf["g0"].cpu().numpy().astype(np.float32) if "g0" in l0_buf else None
                u_np = l0_buf["u0"].cpu().numpy().astype(np.float32) if "u0" in l0_buf else None
                yn_np = l0_buf["y0_norm"].cpu().numpy().astype(np.float32)
                for bi, slen in enumerate(lens):
                    l0_h_out.append(np.ascontiguousarray(h_np[bi, :slen, :]))
                    if g_np is not None:
                        l0_g0_out.append(np.ascontiguousarray(g_np[bi, :slen, :]))
                    if u_np is not None:
                        l0_u0_out.append(np.ascontiguousarray(u_np[bi, :slen, :]))
                    l0_y0_norm_out.append(np.ascontiguousarray(yn_np[bi, :slen]))

        h_pre = np.concatenate(h_pre_chunks, axis=0) if h_pre_chunks else None
        rel_feats = {li: np.concatenate(v, axis=0) for li, v in rel_chunks.items() if v}
        return QueryFeatureCache(
            prompts=prompt_list,
            h_pre=h_pre,
            keys=keys_out,
            key_space=eff_space,
            pre_layer=eff_pre,
            extract_sec=time.perf_counter() - t0,
            content_masks=cmasks_out,
            rel_feats_by_layer=rel_feats,
            mlp_l0_h=l0_h_out,
            mlp_l0_g0=l0_g0_out if (do_l0 and l0_g0_out) else None,
            mlp_l0_u0=l0_u0_out if (do_l0 and l0_u0_out) else None,
            mlp_l0_y0_norm=l0_y0_norm_out,
            mlp_l0_layer=l0,
        )

    def route_g_rel_disjoint(
        self,
        cache: QueryFeatureCache,
        *,
        tau_g: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Route cached queries via each shard's `PreBandIngressGate` (single forward pass)."""
        if cache.h_pre is None:
            raise ValueError("QueryFeatureCache missing `h_pre`; pass pre_layer to extract_query_cache.")
        n_q = len(cache.prompts)
        k_s = len(self.shards)
        scores = np.full((n_q, k_s), -1e9, dtype=np.float32)
        taus: List[float] = []
        for si, shard in enumerate(self.shards):
            if shard.g_rel_pre is None:
                raise ValueError(f"Shard {shard.name!r} missing `g_rel_pre`.")
            scores[:, si] = shard.g_rel_pre.predict_logits(cache.h_pre)
            taus.append(float(shard.g_rel_pre.tau_g_logit))

        eff_tau = self.tau_g if tau_g is None else float(tau_g)
        taus_arr = np.asarray(taus, dtype=np.float32)
        if eff_tau is None:
            rank_scores = scores - taus_arr[None, :]
        else:
            rank_scores = scores
        order = np.argsort(-rank_scores, axis=1, kind="stable")
        top1_idx = order[:, 0]
        top1_score = scores[np.arange(n_q), top1_idx]
        top1_rank_score = rank_scores[np.arange(n_q), top1_idx]
        if k_s >= 2:
            top2_idx = order[:, 1]
            top2_score = scores[np.arange(n_q), top2_idx]
            top2_rank_score = rank_scores[np.arange(n_q), top2_idx]
        else:
            top2_idx = np.full((n_q,), -1, dtype=np.int64)
            top2_score = np.full((n_q,), -1e9, dtype=np.float32)
            top2_rank_score = top2_score
        margins = top1_rank_score - top2_rank_score

        if eff_tau is not None:
            accepted = top1_score >= float(eff_tau)
        else:
            accepted = top1_rank_score >= 0.0
        routed = np.where(accepted, top1_idx, -1)

        return {
            "scores": scores,
            "adjusted_scores": rank_scores,
            "top1_idx": top1_idx,
            "top2_idx": top2_idx,
            "top1_score": top1_score,
            "top2_score": top2_score,
            "margin": margins,
            "accepted": accepted,
            "routed_idx": routed,
            "per_shard_taus": taus,
            "tau_used": eff_tau,
        }

    def score_shards_ktrain(
        self,
        cache: QueryFeatureCache,
        *,
        mode: str = "fp32",
        tau_shard: Optional[float] = None,
        per_shard_max_mode: str = "max_token",
    ) -> Dict[str, Any]:
        """Score all `K` shards from a single `QueryFeatureCache` using `fp32`, `sign_1bit`, or `jl64`.

        Uses per-layer `max_{t in tokens, j in shard} sim(q_t - mu, k_j - mu)`, averaged across layers.
        Caches encoded query tokens keyed by `(layer, mean_bytes)` so identical `a_anchor_mean`
        vectors across shards are encoded only once.
        """
        if mode not in EXTENDED_KTRAIN_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {EXTENDED_KTRAIN_MODES}.")
        if mode in ("jl64", "jl64_1layer") and self.jl_mat is None:
            raise ValueError(f"ShardedCartridgeBank requires `jl_mat` for mode={mode!r}.")
        if mode == "simhash_1layer_256bit" and self.simhash_mat is None:
            raise ValueError("ShardedCartridgeBank requires `simhash_mat` for mode='simhash_1layer_256bit'.")

        n_q = len(cache.prompts)
        k_s = len(self.shards)
        t0 = time.perf_counter()
        scores = np.zeros((n_q, k_s), dtype=np.float32)

        # Concatenate all prompt tokens once per layer for fast vectorized matmul / scan
        offsets = np.zeros((n_q + 1,), dtype=np.int64)
        for qi in range(n_q):
            offsets[qi + 1] = offsets[qi] + int(cache.keys[self.key_layers[0]][qi].shape[0])
        total_toks = int(offsets[-1])
        concat_by_layer: Dict[int, np.ndarray] = {}
        for li in self.key_layers:
            if total_toks > 0:
                concat_by_layer[li] = np.concatenate(cache.keys[li], axis=0)
            else:
                concat_by_layer[li] = np.zeros((0, self.shards[0].key_dim), dtype=np.float32)

        enc_cache: Dict[Tuple[int, bytes, str], np.ndarray] = {}
        for si, shard in enumerate(self.shards):
            layer_maxes: List[np.ndarray] = []
            layers_use = shard.key_layers[:1] if mode in ("jl64_1layer", "simhash_1layer_256bit") else shard.key_layers
            for li in layers_use:
                a_m = shard.a_anchor_mean[li]
                m_key = (li, a_m.tobytes(), mode)
                if m_key not in enc_cache:
                    q_c = concat_by_layer[li] - a_m[None, :]
                    if mode == "fp32":
                        enc_cache[m_key] = _l2_normalize(q_c)
                    elif mode == "sign_1bit":
                        enc_cache[m_key] = pack_1bit_sign(q_c)
                    elif mode == "simhash_1layer_256bit":
                        assert self.simhash_mat is not None
                        enc_cache[m_key] = project_simhash_packed(q_c, self.simhash_mat)
                    else:
                        assert self.jl_mat is not None
                        enc_cache[m_key] = project_jl64(q_c, self.jl_mat).astype(np.float32)

                q_enc = enc_cache[m_key]
                if total_toks == 0:
                    layer_maxes.append(np.zeros((n_q,), dtype=np.float32))
                    continue

                if mode == "fp32":
                    k_mat = shard.k_train_fp32[li]
                    sim_all = q_enc @ k_mat.T  # (T_tot, N_shard)
                elif mode in ("jl64", "jl64_1layer"):
                    k_mat = shard.k_train_jl64[li].astype(np.float32)
                    sim_all = q_enc @ k_mat.T  # (T_tot, N_shard)
                elif mode == "simhash_1layer_256bit":
                    assert shard.k_train_simhash_l0 is not None
                    sim_all = hamming_cosine_approx(q_enc, shard.k_train_simhash_l0, dim=shard.simhash_bits)
                else:
                    k_mat = shard.k_train_1bit[li]
                    sim_all = hamming_cosine_approx(q_enc, k_mat, dim=shard.key_dim)

                if sim_all.shape[1] == 0:
                    tok_max = np.full((total_toks,), -1.0, dtype=np.float32)
                else:
                    tok_max = sim_all.max(axis=1)

                q_scores = np.empty((n_q,), dtype=np.float32)
                for qi in range(n_q):
                    sl = tok_max[offsets[qi] : offsets[qi + 1]]
                    if sl.size == 0:
                        q_scores[qi] = -1.0
                    elif per_shard_max_mode == "last_token":
                        q_scores[qi] = float(sl[-1])
                    else:
                        q_scores[qi] = float(sl.max())
                layer_maxes.append(q_scores)
            scores[:, si] = np.mean(layer_maxes, axis=0) if layer_maxes else 0.0

        scan_sec = time.perf_counter() - t0
        order = np.argsort(-scores, axis=1, kind="stable")
        top1_idx = order[:, 0]
        top1_score = scores[np.arange(n_q), top1_idx]
        if k_s >= 2:
            top2_idx = order[:, 1]
            top2_score = scores[np.arange(n_q), top2_idx]
        else:
            top2_idx = np.full((n_q,), -1, dtype=np.int64)
            top2_score = np.full((n_q,), -1.0, dtype=np.float32)

        eff_tau = self.tau_shard_by_mode.get(mode) if tau_shard is None else float(tau_shard)
        if eff_tau is not None:
            accepted = top1_score >= float(eff_tau)
        else:
            accepted = np.ones((n_q,), dtype=bool)
        routed = np.where(accepted, top1_idx, -1)

        return {
            "mode": mode,
            "scores": scores,
            "top1_idx": top1_idx,
            "top2_idx": top2_idx,
            "top1_score": top1_score,
            "top2_score": top2_score,
            "margin": top1_score - top2_score,
            "accepted": accepted,
            "routed_idx": routed,
            "tau_used": eff_tau,
            "scan_sec": scan_sec,
            "scan_ms_per_query": (scan_sec * 1000.0) / max(1, n_q),
        }

    def route_decoupled_1pass(
        self,
        cache: QueryFeatureCache,
        *,
        mode: str = "fp32",
        tau_shard: Optional[float] = None,
        tau_g: Optional[float] = None,
        use_content_mask: bool = True,
        use_g_rel_chip_select: bool = True,
        overlapping_schema: bool = False,
        key_normalizers: Optional[Dict[int, Any]] = None,
    ) -> Dict[str, Any]:
        """Strictly 1-pass decoupled routing fusing early `l_key` ABTT+content-masked keys with per-shard `g_rel`.

        - When `overlapping_schema=False` (domain-disjoint shards, e.g. `K=3`): a shard `s` is eligible
          only when its own `g_rel` gate fires (`scores_g_rel[:, s] >= tau_g_s`), then top-1 among
          eligible shards must pass `tau_shard`.
        - When `overlapping_schema=True` (all shards share the schema, e.g. `K=6`): global schema gate
          checks `max_s (scores_g_rel[:, s] - tau_g_s) >= 0`, while early `l_key` `k_train` picks top-1 shard.
        """
        if mode not in KTRAIN_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {KTRAIN_MODES}.")
        if mode == "jl64" and self.jl_mat is None:
            raise ValueError("ShardedCartridgeBank requires `jl_mat` for mode='jl64'.")

        t0 = time.perf_counter()
        n_q = len(cache.prompts)
        k_s = len(self.shards)
        scores_key = np.zeros((n_q, k_s), dtype=np.float32)

        ref_kl = self.key_layers
        offsets = np.zeros((n_q + 1,), dtype=np.int64)
        for qi in range(n_q):
            offsets[qi + 1] = offsets[qi] + int(cache.keys[ref_kl[0]][qi].shape[0])
        total_toks = int(offsets[-1])

        concat_by_layer: Dict[int, np.ndarray] = {}
        for li in ref_kl:
            concat_by_layer[li] = (
                np.concatenate(cache.keys[li], axis=0)
                if total_toks > 0
                else np.zeros((0, self.shards[0].key_dim), dtype=np.float32)
            )
        if use_content_mask and cache.content_masks is not None and total_toks > 0:
            cm_concat = np.concatenate([np.asarray(m, dtype=bool) for m in cache.content_masks], axis=0)
        else:
            cm_concat = np.ones((total_toks,), dtype=bool)

        enc_cache: Dict[Tuple[int, int, str], np.ndarray] = {}
        for si, shard in enumerate(self.shards):
            layer_maxes: List[np.ndarray] = []
            for li in shard.key_layers:
                normer = (key_normalizers or {}).get(li) if key_normalizers is not None else shard.key_normalizers.get(li)
                a_m = shard.a_anchor_mean[li]
                # Key cache by (layer, normer_or_mean identity, mode) so shared early normalizers encode ONCE
                norm_id = id(normer) if normer is not None else hash(a_m.tobytes())
                c_key = (li, norm_id, mode)
                if c_key not in enc_cache:
                    if normer is not None:
                        q_c = normer.transform_np(concat_by_layer[li], normalize=False)
                    else:
                        q_c = concat_by_layer[li] - a_m[None, :]
                    if mode == "fp32":
                        enc_cache[c_key] = _l2_normalize(q_c)
                    elif mode == "sign_1bit":
                        enc_cache[c_key] = pack_1bit_sign(q_c)
                    else:
                        assert self.jl_mat is not None
                        enc_cache[c_key] = project_jl64(q_c, self.jl_mat).astype(np.float32)

                q_enc = enc_cache[c_key]
                if total_toks == 0:
                    layer_maxes.append(np.zeros((n_q,), dtype=np.float32))
                    continue
                if mode == "fp32":
                    sim_all = q_enc @ shard.k_train_fp32[li].T
                elif mode == "jl64":
                    sim_all = q_enc @ shard.k_train_jl64[li].astype(np.float32).T
                else:
                    sim_all = hamming_cosine_approx(q_enc, shard.k_train_1bit[li], dim=shard.key_dim)

                tok_max = sim_all.max(axis=1) if sim_all.shape[1] > 0 else np.full((total_toks,), -1.0, dtype=np.float32)
                q_scores = np.empty((n_q,), dtype=np.float32)
                for qi in range(n_q):
                    st_i, ed_i = int(offsets[qi]), int(offsets[qi + 1])
                    if ed_i <= st_i:
                        q_scores[qi] = -1.0
                        continue
                    sl = tok_max[st_i:ed_i]
                    msl = cm_concat[st_i:ed_i]
                    if np.any(msl):
                        q_scores[qi] = float(np.where(msl, sl, -1e9).max())
                    else:
                        q_scores[qi] = float(sl.max())
                layer_maxes.append(q_scores)
            scores_key[:, si] = np.mean(layer_maxes, axis=0) if layer_maxes else 0.0

        # Per-shard `g_rel` chip-select gating
        scores_g_rel = np.zeros((n_q, k_s), dtype=np.float32)
        taus_g = np.zeros((k_s,), dtype=np.float32)
        has_g_rel = use_g_rel_chip_select and all(s.g_rel_pre is not None for s in self.shards)
        if has_g_rel:
            for si, shard in enumerate(self.shards):
                assert shard.g_rel_pre is not None
                g_ls = shard.g_rel_layers if shard.g_rel_layers else tuple(shard.g_rel_pre.layers)
                if g_ls and all(li in cache.rel_feats_by_layer for li in g_ls):
                    x_g = np.concatenate([cache.rel_feats_by_layer[li] for li in g_ls], axis=-1)
                elif cache.h_pre is not None:
                    x_g = cache.h_pre
                else:
                    raise ValueError(f"Cache missing features for shard {shard.name!r} g_rel layers {g_ls}.")
                scores_g_rel[:, si] = shard.g_rel_pre.predict_logits(x_g)
                taus_g[si] = float(tau_g) if tau_g is not None else float(shard.g_rel_pre.tau_g_logit)

        eff_tau_k = self.tau_shard_by_mode.get(mode) if tau_shard is None else float(tau_shard)
        if has_g_rel:
            rel_margin = scores_g_rel - taus_g[None, :]
            if overlapping_schema:
                accepted_rel = rel_margin.max(axis=1) >= 0.0
                rank_key = scores_key
            else:
                rel_ok = rel_margin >= 0.0
                accepted_rel = rel_ok.any(axis=1)
                rank_key = np.where(rel_ok, scores_key, -1e6)
        else:
            accepted_rel = np.ones((n_q,), dtype=bool)
            rank_key = scores_key

        order = np.argsort(-rank_key, axis=1, kind="stable")
        top1_idx = order[:, 0]
        top1_score = scores_key[np.arange(n_q), top1_idx]
        if k_s >= 2:
            top2_idx = order[:, 1]
            top2_score = scores_key[np.arange(n_q), top2_idx]
        else:
            top2_idx = np.full((n_q,), -1, dtype=np.int64)
            top2_score = np.full((n_q,), -1.0, dtype=np.float32)

        accepted_key = (top1_score >= float(eff_tau_k)) if eff_tau_k is not None else np.ones((n_q,), dtype=bool)
        accepted = accepted_rel & accepted_key
        routed = np.where(accepted, top1_idx, -1)

        scan_sec = time.perf_counter() - t0
        abtt_bytes = 0
        seen_norm: set[int] = set()
        for s in self.shards:
            for li, nm in s.key_normalizers.items():
                if nm is not None and id(nm) not in seen_norm:
                    seen_norm.add(id(nm))
                    abtt_bytes += int(nm.fp16_bytes())
        g_rel_bytes = sum(int(s.g_rel_pre.size_bytes_fp16) for s in self.shards if s.g_rel_pre is not None)
        ktrain_bytes = sum(s.k_train_nbytes(mode) for s in self.shards)

        return {
            "mode": mode,
            "scores_key": scores_key,
            "scores": scores_key,
            "scores_g_rel": scores_g_rel,
            "top1_idx": top1_idx,
            "top2_idx": top2_idx,
            "top1_score": top1_score,
            "top2_score": top2_score,
            "margin": top1_score - top2_score,
            "accepted_rel": accepted_rel,
            "accepted_key": accepted_key,
            "accepted": accepted,
            "routed_idx": routed,
            "tau_used": eff_tau_k,
            "tau_g_per_shard": [float(x) for x in taus_g],
            "scan_sec": scan_sec,
            "scan_ms_per_query": (scan_sec * 1000.0) / max(1, n_q),
            "index_kb": round((ktrain_bytes + abtt_bytes + g_rel_bytes) / 1024.0, 2),
            "ktrain_kb": round(ktrain_bytes / 1024.0, 2),
            "abtt_kb": round(abtt_bytes / 1024.0, 2),
            "g_rel_kb": round(g_rel_bytes / 1024.0, 2),
        }

    @torch.no_grad()
    def score_shards_rel_write(
        self,
        model: nn.Module,
        cache: QueryFeatureCache,
        *,
        mode: str = "first_layer_local",
        tau_shard: Optional[float] = None,
        eps: float = 1e-4,
        tok: Any = None,
    ) -> Dict[str, Any]:
        """Score all `K` shards WITHOUT `K_train` (0 KB) using composed `ΔMLP` / `Δa` relative write.

        Supported modes:
          - `"rel_write_delta_a"`: pure low-rank layer-`l0` `max_t ||Δa_k||_2 / (||a0||_2 + eps)` (0 dense matmuls).
          - `"rel_write_first_layer"` / `"first_layer_local"`: exact layer-`l0` `max_t ||Δy_k||_2 / (||y0||_2 + eps)`.
          - `"rel_write_full_band"`: full-band composed `rel_write_max` (requires `tok`).
        """
        canon_mode = "rel_write_first_layer" if mode == "first_layer_local" else mode
        if canon_mode not in ("rel_write_delta_a", "rel_write_first_layer", "rel_write_full_band"):
            raise ValueError(
                f"Unknown rel_write routing mode {mode!r}; expected 'rel_write_delta_a', "
                "'rel_write_first_layer'/'first_layer_local', or 'rel_write_full_band'."
            )

        n_q = len(cache.prompts)
        k_s = len(self.shards)
        t0 = time.perf_counter()
        scores = np.zeros((n_q, k_s), dtype=np.float32)
        eps_f = float(eps)

        if canon_mode == "rel_write_full_band":
            if tok is None:
                raise ValueError("mode='rel_write_full_band' requires `tok`.")
            from .ood_silence import extract_composed_rel_write

            for si, shard in enumerate(self.shards):
                rw = extract_composed_rel_write(model, tok, shard.cartridge, cache.prompts, eps=eps_f)
                scores[:, si] = rw["rel_write_max"]
        else:
            if (
                cache.mlp_l0_h is None
                or cache.mlp_l0_g0 is None
                or cache.mlp_l0_u0 is None
                or cache.mlp_l0_y0_norm is None
                or cache.mlp_l0_layer is None
            ):
                raise ValueError(
                    "QueryFeatureCache missing layer-l0 base MLP cache; call "
                    "extract_query_cache(..., capture_mlp_base=True)."
                )
            l0 = int(cache.mlp_l0_layer)
            all_layers = get_transformer_layers(model)
            down_mod = all_layers[l0].mlp.down_proj
            w_down_dev = down_mod.weight.device
            w_down_dtype = down_mod.weight.dtype

            for si, shard in enumerate(self.shards):
                pmap = shard.cartridge.proj_deltas.get(l0, {}) if shard.cartridge.proj_deltas else {}
                d_gate = (
                    torch.as_tensor(pmap["gate_proj"], dtype=torch.float32, device=w_down_dev)
                    if "gate_proj" in pmap
                    else None
                )
                d_up = (
                    torch.as_tensor(pmap["up_proj"], dtype=torch.float32, device=w_down_dev)
                    if "up_proj" in pmap
                    else None
                )
                d_down = (
                    torch.as_tensor(shard.cartridge.deltas[l0], dtype=torch.float32, device=w_down_dev)
                    if l0 in shard.cartridge.deltas
                    else None
                )

                for qi in range(n_q):
                    h = torch.from_numpy(cache.mlp_l0_h[qi]).to(device=w_down_dev, dtype=torch.float32)
                    g0 = torch.from_numpy(cache.mlp_l0_g0[qi]).to(device=w_down_dev, dtype=torch.float32)
                    u0 = torch.from_numpy(cache.mlp_l0_u0[qi]).to(device=w_down_dev, dtype=torch.float32)
                    a0 = torch.nn.functional.silu(g0) * u0
                    g_k = g0 + (h @ d_gate.T) if d_gate is not None else g0
                    u_k = u0 + (h @ d_up.T) if d_up is not None else u0
                    a_k = torch.nn.functional.silu(g_k) * u_k
                    da_k = a_k - a0

                    if canon_mode == "rel_write_delta_a":
                        num = torch.linalg.norm(da_k, dim=-1)
                        den = torch.linalg.norm(a0, dim=-1) + eps_f
                        scores[qi, si] = float((num / den).max().item()) if num.numel() > 0 else 0.0
                    else:
                        y0_norm = torch.from_numpy(cache.mlp_l0_y0_norm[qi]).to(device=w_down_dev, dtype=torch.float32)
                        dy_k = torch.zeros((h.shape[0], down_mod.weight.shape[0]), dtype=torch.float32, device=w_down_dev)
                        if d_gate is not None or d_up is not None:
                            dy_k = dy_k + torch.nn.functional.linear(
                                da_k.to(dtype=w_down_dtype), down_mod.weight
                            ).float()
                        if d_down is not None:
                            dy_k = dy_k + (a_k @ d_down.T)
                        num = torch.linalg.norm(dy_k, dim=-1)
                        den = y0_norm + eps_f
                        scores[qi, si] = float((num / den).max().item()) if num.numel() > 0 else 0.0

        scan_sec = time.perf_counter() - t0
        order = np.argsort(-scores, axis=1, kind="stable")
        top1_idx = order[:, 0] if k_s > 0 else np.full((n_q,), -1, dtype=np.int64)
        top1_score = scores[np.arange(n_q), top1_idx] if k_s > 0 else np.zeros((n_q,), dtype=np.float32)
        if k_s >= 2:
            top2_idx = order[:, 1]
            top2_score = scores[np.arange(n_q), top2_idx]
        else:
            top2_idx = np.full((n_q,), -1, dtype=np.int64)
            top2_score = np.zeros((n_q,), dtype=np.float32)

        eff_tau = (
            self.tau_shard_by_mode.get(mode, self.tau_shard_by_mode.get(canon_mode))
            if tau_shard is None
            else float(tau_shard)
        )
        if eff_tau is not None:
            accepted = top1_score >= float(eff_tau)
        else:
            accepted = np.ones((n_q,), dtype=bool)
        routed = np.where(accepted, top1_idx, -1)

        return {
            "mode": mode,
            "scores": scores,
            "top1_idx": top1_idx,
            "top2_idx": top2_idx,
            "top1_score": top1_score,
            "top2_score": top2_score,
            "margin": top1_score - top2_score,
            "accepted": accepted,
            "routed_idx": routed,
            "tau_used": eff_tau,
            "scan_sec": scan_sec,
            "scan_ms_per_query": (scan_sec * 1000.0) / max(1, n_q),
        }

    def run_egress_check(
        self,
        model: nn.Module,
        tok: Any,
        shard: ShardEntry,
        prompts: Sequence[str],
        *,
        special_ids: Optional[Sequence[int]] = None,
        batch_size: int = 8,
        s_key_override: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Run `shard.egress` on `prompts`, returning `c_local`, `p_2a`, `p_2b`, `is_hit`, `top1_id`.

        MUST_FIX-4: Always passes `use_composed_rel_write=True` symmetrically when `proj_deltas` exist,
        and uses `s_key_override` (from the quantized router index) instead of silently reading full
        5-layer fp32 `cartridge.metadata["K_train"]`.
        """
        if not prompts:
            empty_f = np.zeros((0,), dtype=np.float32)
            return {"p_2a": empty_f, "p_2b": empty_f, "c_local": empty_f, "is_hit": np.zeros((0,), dtype=bool), "top1_id": np.zeros((0,), dtype=np.int64)}
        use_comp = True if (
            (shard.egress is not None and shard.egress.index_free)
            or bool(shard.cartridge.proj_deltas)
        ) else None
        feats = extract_local_egress_features(
            model, tok, shard.cartridge, prompts,
            special_ids=special_ids, batch_size=batch_size,
            use_composed_rel_write=use_comp,
        )
        if s_key_override is not None:
            feats["s_key"] = np.asarray(s_key_override, dtype=np.float32).reshape(-1)
        if shard.egress is None:
            ones = np.ones((len(prompts),), dtype=np.float32)
            return {
                "p_2a": ones, "p_2b": ones, "c_local": ones,
                "is_hit": np.ones((len(prompts),), dtype=bool),
                "top1_id": feats["top1_id"],
                "s_key": feats["s_key"],
            }
        if shard.egress.index_free:
            p_2a, p_2b, c_local = shard.egress.predict_from_features(feats)
        else:
            p_2a, p_2b, c_local = shard.egress.predict_components(
                feats["s_key"], feats["rel_write_last"], feats["rel_write_max"],
                feats["vocab_margin"], feats["H_out"],
            )
        is_hit = c_local >= float(shard.egress.tau_c)
        return {
            "p_2a": p_2a,
            "p_2b": p_2b,
            "c_local": c_local,
            "is_hit": is_hit,
            "top1_id": feats["top1_id"],
            "s_key": feats["s_key"],
        }

    def route_with_egress_fallback(
        self,
        model: nn.Module,
        tok: Any,
        cache: QueryFeatureCache,
        *,
        mode: str = "fp32",
        tau_shard: Optional[float] = None,
        allow_top2_fallback: bool = True,
        special_ids: Optional[Sequence[int]] = None,
        batch_size: int = 8,
    ) -> Dict[str, Any]:
        """Run `ktrain_top1`, `ktrain_top2_fallback`, or index-free `rel_write_*` routing + `LocalMidBandEgress`.

        If `allow_top2_fallback=True` and a query passes `tau_shard` on top-1 yet fails
        top-1's `LocalMidBandEgress`, mounts and checks top-2 before returning final `MISS`.
        """
        t0 = time.perf_counter()
        if mode in ("rel_write_delta_a", "rel_write_first_layer", "first_layer_local", "rel_write_full_band"):
            routing = self.score_shards_rel_write(model, cache, mode=mode, tau_shard=tau_shard, tok=tok)
        else:
            routing = self.score_shards_ktrain(cache, mode=mode, tau_shard=tau_shard)
        n_q = len(cache.prompts)
        final_shard = np.full((n_q,), -1, dtype=np.int64)
        final_hit = np.zeros((n_q,), dtype=bool)
        final_c = np.zeros((n_q,), dtype=np.float32)
        final_top1_id = np.full((n_q,), -1, dtype=np.int64)
        n_active_shards = np.zeros((n_q,), dtype=np.int32)
        top2_used = np.zeros((n_q,), dtype=bool)

        # Group accepted queries by top-1 shard for batched egress checks
        by_top1: Dict[int, List[int]] = {}
        for qi in range(n_q):
            if routing["accepted"][qi]:
                si = int(routing["top1_idx"][qi])
                by_top1.setdefault(si, []).append(qi)

        fallback_by_top2: Dict[int, List[int]] = {}
        is_ktrain_mode = mode in EXTENDED_KTRAIN_MODES
        for si, q_idxs in by_top1.items():
            sub_prompts = [cache.prompts[qi] for qi in q_idxs]
            sk_ov = routing["scores"][q_idxs, si] if is_ktrain_mode else None
            eg = self.run_egress_check(
                model, tok, self.shards[si], sub_prompts,
                special_ids=special_ids, batch_size=batch_size,
                s_key_override=sk_ov,
            )
            for local_i, qi in enumerate(q_idxs):
                n_active_shards[qi] = 1
                if eg["is_hit"][local_i]:
                    final_shard[qi] = si
                    final_hit[qi] = True
                    final_c[qi] = float(eg["c_local"][local_i])
                    final_top1_id[qi] = int(eg["top1_id"][local_i])
                elif allow_top2_fallback and int(routing["top2_idx"][qi]) >= 0:
                    s2 = int(routing["top2_idx"][qi])
                    fallback_by_top2.setdefault(s2, []).append(qi)
                else:
                    final_shard[qi] = si
                    final_hit[qi] = False
                    final_c[qi] = float(eg["c_local"][local_i])
                    final_top1_id[qi] = int(eg["top1_id"][local_i])

        for s2, q_idxs in fallback_by_top2.items():
            sub_prompts = [cache.prompts[qi] for qi in q_idxs]
            sk_ov2 = routing["scores"][q_idxs, s2] if is_ktrain_mode else None
            eg2 = self.run_egress_check(
                model, tok, self.shards[s2], sub_prompts,
                special_ids=special_ids, batch_size=batch_size,
                s_key_override=sk_ov2,
            )
            for local_i, qi in enumerate(q_idxs):
                top2_used[qi] = True
                n_active_shards[qi] = 1  # Sequential swap: still O(1) active shard weights!
                final_shard[qi] = s2 if eg2["is_hit"][local_i] else -1
                final_hit[qi] = bool(eg2["is_hit"][local_i])
                final_c[qi] = float(eg2["c_local"][local_i])
                final_top1_id[qi] = int(eg2["top1_id"][local_i])

        total_sec = time.perf_counter() - t0
        return {
            "mode": mode,
            "allow_top2_fallback": bool(allow_top2_fallback),
            "routing": routing,
            "final_shard_idx": final_shard,
            "final_hit": final_hit,
            "final_c_local": final_c,
            "final_top1_id": final_top1_id,
            "n_active_shards": n_active_shards,
            "top2_used": top2_used,
            "total_sec": total_sec,
            "ms_per_query": (total_sec * 1000.0) / max(1, n_q),
        }


# ---------------------------------------------------------------------------
# 6. Single-Fact Revocation (Recompile ONLY Owning Shard)
# ---------------------------------------------------------------------------

def revoke_single_fact_in_shard(
    model: nn.Module,
    tok: Any,
    shard: ShardEntry,
    fact_id_to_remove: str,
    shard_facts: Sequence[Any],
    db_layers: Sequence[int],
    anchor_texts: Sequence[str],
    *,
    null_anchor_texts: Optional[Sequence[str]] = None,
    null_act_weight: float = 0.0,
    arch: str = "gate_up_down",
    rank: int = 6,
    epochs: int = 10,
    lr: float = 2.5e-3,
    kl_weight: float = 2.5,
    weight_decay: float = 0.05,
    batch_size: int = 16,
    jl_mat: Optional[np.ndarray] = None,
    fit_egress: bool = True,
    cal_null_anchors: Sequence[str] = (),
    known_ent_neg_anchors: Sequence[str] = (),
    f_cal_items: Sequence[Any] = (),
    seed: int = 7,
) -> Tuple[ShardEntry, float]:
    """Delete 1 fact from its owning shard and recompile ONLY that shard.

    Matches `fact_id_to_remove` against either `f"{fact.entity}:{fact.relation}"` or `fact.entity`.
    Raises `ValueError` if `fact_id_to_remove` is not found in `shard_facts`.
    Returns `(new_shard, recompile_sec)`.
    """
    remaining: List[Any] = []
    remaining_ids: List[str] = []
    removed = 0
    for f in shard_facts:
        fid_pair = f"{f.entity}:{f.relation}"
        if fact_id_to_remove in (fid_pair, f.entity):
            removed += 1
            continue
        remaining.append(f)
        remaining_ids.append(fid_pair)
    if removed == 0:
        raise ValueError(f"Fact {fact_id_to_remove!r} not found in shard {shard.name!r}.")
    if not remaining:
        raise ValueError(f"Removing {fact_id_to_remove!r} would leave shard {shard.name!r} empty.")

    t0 = time.perf_counter()
    new_cart = build_value_masked_kl_mlp_db(
        model,
        tok,
        remaining,
        db_layers=db_layers,
        anchor_texts=anchor_texts,
        null_anchor_texts=null_anchor_texts,
        null_act_weight=null_act_weight,
        name=f"{shard.name}_revoked",
        arch=arch,
        rank=rank,
        epochs=epochs,
        lr=lr,
        kl_weight=kl_weight,
        weight_decay=weight_decay,
        batch_size=batch_size,
        seed=seed,
    )
    new_egress = shard.egress
    if fit_egress and cal_null_anchors:
        new_egress = fit_local_midband_egress(
            model,
            tok,
            new_cart,
            remaining,
            cal_null_anchors,
            list(known_ent_neg_anchors),
            f_cal_items,
            batch_size=max(1, min(8, batch_size)),
        )
    recompile_sec = time.perf_counter() - t0
    new_shard = build_shard_entry(
        shard_id=shard.shard_id,
        name=shard.name,
        cartridge=new_cart,
        relations=shard.relations,
        key_space=shard.key_space,
        g_rel_pre=shard.g_rel_pre,
        egress=new_egress,
        jl_mat=jl_mat,
        n_facts=len(remaining),
        compile_sec=recompile_sec,
        fact_ids=remaining_ids,
    )
    return new_shard, recompile_sec


# ---------------------------------------------------------------------------
# 7. High-N Pure-CPU K_train Index Scan Scaling Benchmark (N=10K..100K)
# ---------------------------------------------------------------------------

def _measure_collision_rate_cos(mat_norm: np.ndarray, *, max_sample: int = 512, thresh: float = 0.99, seed: int = 7) -> float:
    n = mat_norm.shape[0]
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n, max_sample), replace=False) if n > max_sample else np.arange(n)
    sub = mat_norm[idx].astype(np.float32)
    sim = sub @ sub.T
    np.fill_diagonal(sim, -2.0)
    return float(np.mean(sim.max(axis=1) > thresh))


def _measure_collision_rate_1bit(packed: np.ndarray, dim: int, *, max_sample: int = 512, thresh: float = 0.99, seed: int = 7) -> float:
    n = packed.shape[0]
    if n < 2:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=min(n, max_sample), replace=False) if n > max_sample else np.arange(n)
    sub = packed[idx]
    sim = hamming_cosine_approx(sub, sub, dim=dim)
    np.fill_diagonal(sim, -2.0)
    return float(np.mean(sim.max(axis=1) > thresh))


def benchmark_ktrain_index_scaling(
    n_vectors_list: Sequence[int] = (10_000, 50_000, 100_000),
    key_dim: int = 896,
    n_shards: int = 16,
    n_queries: int = 256,
    *,
    noise_std: Optional[float] = None,
    noise_std_levels: Sequence[float] = (0.35, 0.80),
    proj_dim: int = 64,
    seed: int = 7,
) -> Dict[str, Any]:
    """Pure-CPU vectorized scaling benchmark for `fp32`, `sign_1bit`, and `jl64` `K_train` scans.

    Simulates paraphrase drift via additive isotropic noise (`sigma = noise_std / sqrt(key_dim)`
    gives expected cosine `1 / sqrt(1 + noise_std^2)`) across `noise_std_levels` so `top1_shard_acc`
    and `ood_auroc` test realistic robustness instead of saturating at 1.000.
    """
    eff_levels = (float(noise_std),) if noise_std is not None else tuple(float(x) for x in noise_std_levels)
    if not eff_levels:
        raise ValueError("noise_std_levels must be non-empty.")

    rng = np.random.default_rng(int(seed))
    jl_mat = make_jl_matrix(int(key_dim), proj_dim=int(proj_dim), seed=int(seed))
    results: Dict[str, Any] = {
        "key_dim": int(key_dim),
        "n_shards": int(n_shards),
        "n_queries": int(n_queries),
        "proj_dim": int(proj_dim),
        "noise_std": float(eff_levels[0]),
        "noise_std_levels": [float(x) for x in eff_levels],
        "entries": [],
    }
    for n_vec in n_vectors_list:
        n_v = int(n_vec)
        base_raw = rng.standard_normal((n_v, int(key_dim))).astype(np.float32)
        base_fp32 = _l2_normalize(base_raw)
        shard_ids = np.arange(n_v, dtype=np.int64) % int(n_shards)

        q_idx = rng.integers(0, n_v, size=int(n_queries))
        q_true_shards = shard_ids[q_idx]
        unit_noise = rng.standard_normal((int(n_queries), int(key_dim))).astype(np.float32)
        q_ood_fp32 = _l2_normalize(rng.standard_normal((int(n_queries), int(key_dim))).astype(np.float32))
        y_ood = np.concatenate([np.ones(int(n_queries)), np.zeros(int(n_queries))])

        raw_bytes = int(base_fp32.nbytes)

        # Build each index ONCE per N
        t_b = time.perf_counter()
        idx_fp32 = np.ascontiguousarray(base_fp32, dtype=np.float32)
        build_fp32 = time.perf_counter() - t_b
        coll_fp32 = round(_measure_collision_rate_cos(idx_fp32, seed=seed), 5)

        t_b = time.perf_counter()
        idx_1b = pack_1bit_sign(base_fp32)
        build_1b = time.perf_counter() - t_b
        q_ood_1b = pack_1bit_sign(q_ood_fp32)
        coll_1b = round(_measure_collision_rate_1bit(idx_1b, int(key_dim), seed=seed), 5)

        t_b = time.perf_counter()
        idx_jl = project_jl64(base_fp32, jl_mat)
        build_jl = time.perf_counter() - t_b
        q_ood_jl = project_jl64(q_ood_fp32, jl_mat).astype(np.float32)
        idx_jl_f32_coll = idx_jl.astype(np.float32)
        coll_jl = round(_measure_collision_rate_cos(idx_jl_f32_coll, seed=seed), 5)
        del idx_jl_f32_coll

        # Precompute OOD scores once per index (independent of noise_std)
        max_ood_fp32 = (q_ood_fp32 @ idx_fp32.T).max(axis=1)
        max_ood_1b = hamming_cosine_approx(q_ood_1b, idx_1b, dim=int(key_dim)).max(axis=1)
        max_ood_jl = (q_ood_jl @ idx_jl.astype(np.float32).T).max(axis=1)

        by_noise: Dict[str, Dict[str, Any]] = {}
        for ns in eff_levels:
            scale_noise = float(ns) / math.sqrt(float(key_dim))
            q_in_fp32 = _l2_normalize(base_fp32[q_idx] + unit_noise * scale_noise)

            # fp32
            t_s = time.perf_counter()
            sim_in = q_in_fp32 @ idx_fp32.T
            scan_fp32 = time.perf_counter() - t_s
            top1_vec = np.argmax(sim_in, axis=1)
            max_in = sim_in[np.arange(int(n_queries)), top1_vec]
            m_fp32 = {
                "ram_mb": round(float(idx_fp32.nbytes) / (1024.0 ** 2), 3),
                "ram_bytes": int(idx_fp32.nbytes),
                "compression_vs_fp32": round(compression_ratio_bytes(raw_bytes, idx_fp32.nbytes), 2),
                "build_sec": round(build_fp32, 4),
                "scan_ms_per_query": round((scan_fp32 * 1000.0) / max(1, int(n_queries)), 4),
                "top1_vec_acc": round(float(np.mean(top1_vec == q_idx)), 4),
                "top1_shard_acc": round(float(np.mean(shard_ids[top1_vec] == q_true_shards)), 4),
                "ood_auroc": round(float(roc_auc_score(y_ood, np.concatenate([max_in, max_ood_fp32]))), 4),
                "collision_rate": coll_fp32,
            }
            del sim_in

            # sign_1bit packed uint8 XOR/popcount LUT
            q_in_1b = pack_1bit_sign(q_in_fp32)
            t_s = time.perf_counter()
            sim_in_1b = hamming_cosine_approx(q_in_1b, idx_1b, dim=int(key_dim))
            scan_1b = time.perf_counter() - t_s
            top1_vec_1b = np.argmax(sim_in_1b, axis=1)
            max_in_1b = sim_in_1b[np.arange(int(n_queries)), top1_vec_1b]
            m_1b = {
                "ram_mb": round(float(idx_1b.nbytes) / (1024.0 ** 2), 3),
                "ram_bytes": int(idx_1b.nbytes),
                "compression_vs_fp32": round(compression_ratio_bytes(raw_bytes, idx_1b.nbytes), 2),
                "build_sec": round(build_1b, 4),
                "scan_ms_per_query": round((scan_1b * 1000.0) / max(1, int(n_queries)), 4),
                "top1_vec_acc": round(float(np.mean(top1_vec_1b == q_idx)), 4),
                "top1_shard_acc": round(float(np.mean(shard_ids[top1_vec_1b] == q_true_shards)), 4),
                "ood_auroc": round(float(roc_auc_score(y_ood, np.concatenate([max_in_1b, max_ood_1b]))), 4),
                "collision_rate": coll_1b,
            }
            del sim_in_1b

            # jl64 float16
            q_in_jl = project_jl64(q_in_fp32, jl_mat).astype(np.float32)
            t_s = time.perf_counter()
            idx_jl_f32 = idx_jl.astype(np.float32)
            sim_in_jl = q_in_jl @ idx_jl_f32.T
            scan_jl = time.perf_counter() - t_s
            top1_vec_jl = np.argmax(sim_in_jl, axis=1)
            max_in_jl = sim_in_jl[np.arange(int(n_queries)), top1_vec_jl]
            m_jl = {
                "ram_mb": round(float(idx_jl.nbytes) / (1024.0 ** 2), 3),
                "ram_bytes": int(idx_jl.nbytes),
                "compression_vs_fp32": round(compression_ratio_bytes(raw_bytes, idx_jl.nbytes), 2),
                "build_sec": round(build_jl, 4),
                "scan_ms_per_query": round((scan_jl * 1000.0) / max(1, int(n_queries)), 4),
                "top1_vec_acc": round(float(np.mean(top1_vec_jl == q_idx)), 4),
                "top1_shard_acc": round(float(np.mean(shard_ids[top1_vec_jl] == q_true_shards)), 4),
                "ood_auroc": round(float(roc_auc_score(y_ood, np.concatenate([max_in_jl, max_ood_jl]))), 4),
                "collision_rate": coll_jl,
            }
            del sim_in_jl, idx_jl_f32
            by_noise[f"{ns:.2f}"] = {"fp32": m_fp32, "sign_1bit": m_1b, "jl64": m_jl}

        first_key = f"{eff_levels[0]:.2f}"
        results["entries"].append({
            "n_vectors": n_v,
            "modes": by_noise[first_key],
            "by_noise_std": by_noise,
        })
    return results
