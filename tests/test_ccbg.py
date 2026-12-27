"""Unit tests for ccbg toolkit (zero-overlap, hooks, algebra, subspaces, transplant parity)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.atlas import compute_channel_entropy, effective_rank
from ccbg.benchmarks import audit_zero_overlap, build_all_benchmarks, detect_repetition_loop
from ccbg.hooks import ActivationCache, split_1d_3d_energy
from ccbg.operators import (
    DBCartridge,
    carve_core,
    combine_profiles,
    compute_contrastive_subspace,
    erase_db_subspace,
    restore_mlp_down_weights,
    restore_mlp_weights,
    snapshot_mlp_down_weights,
    snapshot_mlp_weights,
    transplant_db,
)


class _TinyMLP(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(x)


class _TinyLayer(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn = _TinyAttn(d)
        self.mlp = _TinyMLP(d, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(x)
        x = x + self.mlp(x)
        return x


class _TinyModel(nn.Module):
    def __init__(self, n_layers: int = 3, d: int = 16, d_ff: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])
        self.config = type("Cfg", (), {"hidden_size": d, "intermediate_size": d_ff})()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.layers:
            x = layer(x)
        return x


def test_zero_overlap_audit() -> None:
    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)
    for r in ("F", "R", "C_cons", "C_conf"):
        assert audit[r]["entity_overlap"] == [], f"Overlap in {r}: {audit[r]['entity_overlap']}"
    assert audit["L"]["ngram4_overlap"] == 0
    assert audit["W_synth_rule_leaks"] == []


def test_hook_passthrough_exact() -> None:
    torch.manual_seed(0)
    m = _TinyModel()
    x = torch.randn(2, 5, 16)
    y_ref = m(x)
    with ActivationCache(m, capture_h_in=True, capture_attn=True, capture_mlp_out=True, capture_mlp_u=True, capture_mlp_act=True) as cache:
        y_hook = m(x)
    assert torch.max(torch.abs(y_ref - y_hook)).item() == 0.0
    assert len(cache.data["mlp_act"]) == 3
    assert cache.data["mlp_act"][0].shape == (2, 5, 32)


def test_split_1d_3d_conservation() -> None:
    u = torch.randn(8, 16)
    d = torch.randn(8, 16)
    f1d, frot = split_1d_3d_energy(d, u)
    assert abs((f1d + frot) - 1.0) < 1e-5


def test_combine_profiles_algebra() -> None:
    p = {
        "R": {0: np.array([2.0, 2.0, 0.0], dtype=np.float32)},
        "F": {0: np.array([0.0, 1.0, 3.0], dtype=np.float32)},
    }
    combo = combine_profiles(p, {"R": 1.0, "F": -1.0}, norm_mode="l1", clamp_zero=True)
    assert np.allclose(combo[0], np.array([0.5, 0.25, 0.0], dtype=np.float32))


def test_carve_and_restore_parity() -> None:
    torch.manual_seed(1)
    m = _TinyModel(n_layers=2, d=8, d_ff=16)
    snap = snapshot_mlp_down_weights(m)
    prof = {0: np.arange(16, dtype=np.float32), 1: np.arange(16, dtype=np.float32)}
    masks = carve_core(m, prof, keep_ratio=0.5, layers=[0])
    assert int(masks[0].sum()) == 8
    assert torch.all(m.model.layers[0].mlp.down_proj.weight[:, ~masks[0]] == 0.0)
    restore_mlp_down_weights(m, snap)
    assert torch.max(torch.abs(m.model.layers[0].mlp.down_proj.weight - snap[0])).item() == 0.0


def test_subspace_erasure_and_transplant_reversible() -> None:
    torch.manual_seed(2)
    m = _TinyModel(n_layers=2, d=12, d_ff=20)
    rng = np.random.default_rng(0)
    Xt = rng.normal(size=(40, 12))
    Xp = rng.normal(size=(40, 12)) * 0.2
    U = compute_contrastive_subspace(Xt, Xp, rank_k=4, mode="diff")
    assert U.shape == (12, 4)
    assert np.allclose(U.T @ U, np.eye(4), atol=1e-5)

    snap = snapshot_mlp_down_weights(m)
    erase_db_subspace(m, {0: U}, layers=[0], alpha=1.0)
    W_after = m.model.layers[0].mlp.down_proj.weight.detach().numpy()
    assert np.max(np.abs(U.T @ W_after)) < 1e-5
    restore_mlp_down_weights(m, snap)

    # Reversible cartridge attach/detach
    cart = DBCartridge(name="test", method="mock", layers=[1], deltas={1: torch.randn(12, 20) * 0.01}, metadata={})
    w_before = m.model.layers[1].mlp.down_proj.weight.detach().clone()
    with transplant_db(m, cart, scale=1.0):
        assert torch.max(torch.abs(m.model.layers[1].mlp.down_proj.weight - w_before)).item() > 0.0
    assert torch.max(torch.abs(m.model.layers[1].mlp.down_proj.weight - w_before)).item() < 1e-6


def test_entropy_erank_and_loop_detector() -> None:
    narrow = np.zeros((10, 2))
    narrow[0, 0] = 1.0
    narrow[:, 1] = 1.0
    h = compute_channel_entropy(narrow)
    assert h[0] < 0.05 and h[1] > 0.99
    assert effective_rank(np.eye(5)) > 3.5
    assert detect_repetition_loop("the cat sat on the cat sat on the cat sat on")
    assert not detect_repetition_loop("Paris is the capital of France and Lyon is smaller.")


def test_gate_up_down_transplant_exact_restore_and_attn_purity() -> None:
    torch.manual_seed(9)
    m = _TinyModel(n_layers=2, d=12, d_ff=20)
    mlp_before = snapshot_mlp_weights(m)
    attn_before = {li: m.model.layers[li].self_attn.o_proj.weight.detach().cpu().clone() for li in range(2)}
    cart = DBCartridge(
        name="gud_test",
        method="mock",
        layers=[1],
        deltas={1: torch.randn(12, 20) * 0.02},
        proj_deltas={
            1: {
                "gate_proj": torch.randn(20, 12) * 0.02,
                "up_proj": torch.randn(20, 12) * 0.02,
                "down_proj": torch.randn(12, 20) * 0.02,
            }
        },
        metadata={"arch": "gate_up_down"},
    )
    assert cart.target_projs == ("gate_proj", "up_proj", "down_proj")
    with transplant_db(m, cart, scale=1.0):
        for pr in ("gate_proj", "up_proj", "down_proj"):
            w_now = getattr(m.model.layers[1].mlp, pr).weight
            assert torch.max(torch.abs(w_now - mlp_before[1][pr])).item() > 0.0
        for li in range(2):
            assert torch.max(torch.abs(m.model.layers[li].self_attn.o_proj.weight - attn_before[li])).item() == 0.0
    mlp_after = snapshot_mlp_weights(m)
    for li in mlp_before:
        for pr in mlp_before[li]:
            assert torch.max(torch.abs(mlp_after[li][pr] - mlp_before[li][pr])).item() == 0.0
    restore_mlp_weights(m, mlp_before)
