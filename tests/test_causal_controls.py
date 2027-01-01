"""Unit tests for matched-norm orthogonal causal controls and common-mode alignment."""
from __future__ import annotations

import torch
import torch.nn as nn

from ccbg.causal_controls import (
    compute_common_mode_alignment,
    compute_next_token_kl,
    make_matched_norm_orthogonal_delta,
    matched_norm_orthogonal_control,
    sample_orthogonal_subspaces,
)


class _DummyBlock(nn.Module):
    def __init__(self, d: int, target_dir: torch.Tensor):
        super().__init__()
        self.register_buffer("target_dir", target_dir / target_dir.norm())
        self.scale = nn.Parameter(torch.tensor(3.0), requires_grad=False)

    def forward(self, x: torch.Tensor) -> Tuple_or_Tensor:  # type: ignore[name-defined]
        # Amplify signal strictly along target_dir
        proj = (x @ self.target_dir).unsqueeze(-1) * self.target_dir
        return (x + self.scale * proj,)


class _DummyModel(nn.Module):
    """Minimal Transformer-like mock with `.model.layers` and `.lm_head`."""

    def __init__(self, d: int = 32, vocab: int = 16, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.embed = nn.Embedding(vocab, d)
        nn.init.normal_(self.embed.weight, generator=g)
        target_dir = torch.zeros(d)
        target_dir[0] = 1.0
        self.register_buffer("target_dir", target_dir)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyBlock(d, target_dir), _DummyBlock(d, target_dir)])
        # lm_head reads strongly from dim 0 (target_dir) and weakly from others
        w = torch.randn((vocab, d), generator=g) * 0.05
        w[0, 0] = 4.0
        w[1, 0] = -4.0
        self.lm_head = nn.Linear(d, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(w)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        h = self.embed(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        logits = self.lm_head(h)

        class _Out:
            pass

        out = _Out()
        out.logits = logits
        return out


class _DummyTok:
    def encode(self, text: str, return_tensors: str = "pt", add_special_tokens: bool = True):
        ids = [1 + (abs(hash(tok)) % 14) for tok in text.split()] or [1]
        t = torch.tensor([ids], dtype=torch.long)
        return t if return_tensors == "pt" else ids


def test_sample_orthogonal_subspaces_strict_orthogonality():
    torch.manual_seed(0)
    Q, _ = torch.linalg.qr(torch.randn(64, 8), mode="reduced")
    ctrls, max_err = sample_orthogonal_subspaces(Q, n_controls=16, seed=7)
    assert len(ctrls) == 16
    assert max_err < 1e-5
    for c in ctrls:
        assert c.shape == (64, 8)
        assert float((Q.T @ c).abs().max().item()) < 1e-5
        assert float((c.T @ c - torch.eye(8)).abs().max().item()) < 1e-5


def test_make_matched_norm_orthogonal_delta_exact_parity():
    torch.manual_seed(1)
    delta = torch.randn(1, 7, 64)
    delta[0, 2, :] = 0.0  # zero-norm edge case
    Q, _ = torch.linalg.qr(torch.randn(64, 4), mode="reduced")
    gen = torch.Generator().manual_seed(11)
    d_perp, max_cos, max_nerr = make_matched_norm_orthogonal_delta(
        delta, basis_to_avoid=Q, generator=gen
    )
    assert d_perp.shape == delta.shape
    assert max_cos < 1e-5
    assert max_nerr < 1e-5
    assert float(torch.linalg.norm(d_perp[0, 2, :]).item()) == 0.0


def test_compute_next_token_kl_properties():
    logits = torch.tensor([1.0, 2.0, -0.5, 0.2])
    assert compute_next_token_kl(logits, logits) == 0.0
    shifted = torch.tensor([2.5, 0.1, -0.5, 0.2])
    assert compute_next_token_kl(logits, shifted) > 0.1


def test_matched_norm_control_detects_true_causal_direction():
    model = _DummyModel(d=32, vocab=16, seed=0)
    tok = _DummyTok()
    prompts = [f"query item {i} test" for i in range(8)]
    # True causal direction (dim 0) should shatter >= 2x gate
    v_true = torch.zeros(32)
    v_true[0] = 1.0
    res_true = matched_norm_orthogonal_control(
        model, tok, layer_idx=0, Q=v_true, prompts=prompts, mode="knockout", n_controls=16, seed=7
    )
    assert res_true["passes_2x_gate"] is True
    assert res_true["kl_ratio_median"] > 10.0
    assert res_true["max_orth_err"] < 1e-5
    assert res_true["max_norm_rel_err"] < 1e-5

    # Epiphenomenal direction (dim 5) should behave like xi_0004 (< 2x gate or ~1x)
    v_epi = torch.zeros(32)
    v_epi[5] = 1.0
    res_epi = matched_norm_orthogonal_control(
        model, tok, layer_idx=0, Q=v_epi, prompts=prompts, mode="knockout", n_controls=16, seed=7
    )
    assert res_epi["kl_ratio_median"] < res_true["kl_ratio_median"] / 5.0


def test_common_mode_alignment_flags_planted_carrier():
    model = _DummyModel(d=32, vocab=16, seed=0)
    tok = _DummyTok()
    # Bias all embeddings strongly along dim 3 to simulate an always-on machinery carrier
    with torch.no_grad():
        model.embed.weight[:, 3] += 15.0
    prompts = [f"neutral prose sentence {i} with several words" for i in range(6)]
    v_carrier = torch.zeros(32)
    v_carrier[3] = 1.0
    res_car = compute_common_mode_alignment(model, tok, 0, v_carrier, prompts)
    assert res_car["is_machinery_carrier"] is True
    assert res_car["align_pc1_sq"] > 0.60

    v_clean = torch.zeros(32)
    v_clean[7] = 1.0
    res_clean = compute_common_mode_alignment(model, tok, 0, v_clean, prompts)
    assert res_clean["is_machinery_carrier"] is False
    assert res_clean["align_pc1_sq"] < 0.05
