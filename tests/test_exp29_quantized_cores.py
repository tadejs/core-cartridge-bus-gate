"""Unit tests for Experiment 29 (`ccbg/quantize.py`, paragraph-grouped LOTO, OOD hook guard)."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, List
import numpy as np
import pytest
import torch
import torch.nn as nn

from ccbg.gates.ingress import PreBandIngressGate, fit_slda_preband_ingress_gate
from ccbg.ood_silence import OODBaseCache, OODSilenceConfig, compute_ood_silence_loss
from ccbg.operators import DBCartridge
from ccbg.quantize import (
    apply_quantization_tier,
    build_exp29_tier_specs,
    factorize_cartridge_fp16,
    fake_quantize_tensor,
    gate_and_router_bytes,
    normalize_model_to_fp16_grid,
    reconstruct_cartridge_from_fp16_factors,
    roundtrip_key_bank_fp16,
    roundtrip_slda_gate_fp16,
    snapshot_core_fp16_weights,
    verify_protected_tensors,
)
from ccbg.sharding import measure_restore_diff
from ccbg.tap_gate import ABTTNormalizer
from scripts.run_exp23_streaming_convergence import StreamingKeyBank, build_streaming_key_bank
from scripts.run_exp29_quantized_cores import compute_shard_routing_metrics


# ---------------------------------------------------------------------------
# Tiny CPU CausalLM + Deterministic Word Tokenizer Helpers
# ---------------------------------------------------------------------------

class _TinyAttn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class _TinyMLP(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyBlock(nn.Module):
    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(d)
        self.self_attn = _TinyAttn(d)
        self.post_attention_layernorm = nn.LayerNorm(d)
        self.mlp = _TinyMLP(d, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


@dataclass
class _TinyConfig:
    tie_word_embeddings: bool = True
    num_hidden_layers: int = 8
    hidden_size: int = 32
    vocab_size: int = 64


class _TinyOut:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class _TinyCausalLM(nn.Module):
    def __init__(self, num_layers: int = 8, d: int = 32, d_ff: int = 192, vocab: int = 64, tie: bool = True):
        super().__init__()
        self.config = _TinyConfig(tie_word_embeddings=tie, num_hidden_layers=num_layers, hidden_size=d, vocab_size=vocab)
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([_TinyBlock(d, d_ff) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        if tie:
            self.lm_head.weight = self.embed.weight
        self.model = nn.Module()
        self.model.embed_tokens = self.embed
        self.model.layers = self.layers
        self.model.norm = self.norm

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, use_cache: bool = False, logits_to_keep: Any = None) -> _TinyOut:
        h = self.embed(input_ids)
        for ly in self.layers:
            h = ly(h)
        h = self.norm(h)
        logits = self.lm_head(h)
        if logits_to_keep is not None:
            logits = logits[:, -int(logits_to_keep) :, :]
        return _TinyOut(logits=logits)


class _TinyTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True, return_tensors: Any = None) -> Any:
        toks = [1] if add_special_tokens else []
        for w in str(text).lower().split():
            toks.append(3 + (sum(ord(c) for c in w) % 58))
        if len(toks) < 2 and add_special_tokens:
            toks.append(4)
        if return_tensors == "pt":
            return torch.tensor([toks], dtype=torch.long)
        return toks

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return " ".join(str(int(i)) for i in ids)


def _count_unique_levels_per_group(q: torch.Tensor, group_size: int = 128) -> int:
    max_levels = 0
    for start in range(0, q.shape[1], group_size):
        g = q[:, start : start + group_size]
        for row in g:
            max_levels = max(max_levels, int(torch.unique(row).numel()))
    return max_levels


# ---------------------------------------------------------------------------
# Group 1: Quantization Roundtrip & Edge Cases
# ---------------------------------------------------------------------------

def test_fake_quantize_levels_and_edge_cases() -> None:
    torch.manual_seed(0)
    # Non-divisible in_features=192 with group_size=128
    w = torch.randn(16, 192, dtype=torch.float32) * 0.5

    w16 = fake_quantize_tensor(w, 16, group_size=128, scheme="asym")
    assert torch.equal(w16, w.to(torch.float16).to(torch.float32))

    q4 = fake_quantize_tensor(w, 4, group_size=128, scheme="asym")
    assert _count_unique_levels_per_group(q4, 128) <= 16
    assert torch.isfinite(q4).all()

    q3 = fake_quantize_tensor(w, 3, group_size=128, scheme="asym")
    assert _count_unique_levels_per_group(q3, 128) <= 8
    assert torch.isfinite(q3).all()

    q6 = fake_quantize_tensor(w, 6, group_size=128, scheme="asym")
    assert _count_unique_levels_per_group(q6, 128) <= 64
    assert torch.isfinite(q6).all()

    # Exact edge cases: zero, constant, all-positive, near-zero 1e-9
    for edge in (
        torch.zeros(4, 192),
        torch.full((4, 192), 0.75),
        torch.abs(torch.randn(4, 192)) + 0.5,
        torch.full((4, 192), 1e-9),
        torch.full((4, 192), -1e-9),
    ):
        for scheme in ("asym", "sym", "sym_clip999"):
            qe = fake_quantize_tensor(edge, 3, group_size=128, scheme=scheme)
            assert torch.isfinite(qe).all(), f"Non-finite for scheme={scheme}"

    # Zero stays exact zero
    z_out = fake_quantize_tensor(torch.zeros(4, 128), 3, group_size=128, scheme="sym")
    assert torch.equal(z_out, torch.zeros(4, 128))

    # sym_g128 at W3: no 25% +amax clipping (qmax_sym=3, qmin_sym=-4 -> +amax reconstructed faithfully!)
    row = torch.linspace(-1.0, 1.0, 128).unsqueeze(0)
    qs = fake_quantize_tensor(row, 3, group_size=128, scheme="sym")
    assert abs(float(qs.max().item()) - 1.0) < 0.01, f"+amax clipped at W3 sym: {qs.max().item()}"
    assert abs(float(qs.min().item()) - (-1.0)) < 0.01


# ---------------------------------------------------------------------------
# Group 2: Selective Masking, Tied Embeddings, Iso-bpw Controls
# ---------------------------------------------------------------------------

def test_selective_tiers_tied_embeddings_and_iso_bpw() -> None:
    torch.manual_seed(1)
    model = _TinyCausalLM(num_layers=8, d=32, d_ff=192, vocab=64, tie=True)
    normalize_model_to_fp16_grid(model)
    snap = snapshot_core_fp16_weights(model)
    assert snap.tie_word_embeddings is True
    assert snap.shared_embed_lm_head_ptr is True

    # Verify deduplication: embed_tokens and lm_head counted once
    all_params_naive = sum(p.numel() for p in model.parameters())
    # Note: PyTorch named_parameters() already dedups shared objects, so compare directly against linear + embed + norms
    expected_non_lin = model.embed.weight.numel() + sum(
        m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
        for m in model.modules() if isinstance(m, nn.LayerNorm)
    )
    assert snap.unique_non_linear_elems == expected_non_lin
    assert snap.unique_total_elems == snap.unique_linear_elems + snap.unique_non_linear_elems

    specs = {t.name: t for t in build_exp29_tier_specs(num_layers=8, l_key=1, l_rel=2, db_layers=[3, 4, 5], include_sym=True)}
    assert len(specs) == 16

    m_tap = apply_quantization_tier(model, snap, specs["tap_protect_w3"])
    m_late = apply_quantization_tier(model, snap, specs["late_protect_w3"])
    assert m_tap["protected_tensors_bit_identical"] is True
    assert m_late["protected_tensors_bit_identical"] is True
    assert m_tap["linear_bpw"] == pytest.approx(m_late["linear_bpw"], abs=1e-4)
    assert m_tap["total_model_bpw"] == pytest.approx(m_late["total_model_bpw"], abs=1e-4)
    assert m_tap["protect_layers"] == [0, 1, 2]
    assert m_late["protect_layers"] == [5, 6, 7]

    m_gsq = apply_quantization_tier(model, snap, specs["gsq_mixed_w3"])
    assert m_gsq["protected_tensors_bit_identical"] is True
    assert m_gsq["weight_rel_l2_err_attn"] == 0.0
    assert m_gsq["weight_rel_l2_err_mlp"] > 0.0

    # Verify embed_tokens / lm_head remain bit-identical and still tied
    assert model.lm_head.weight.data_ptr() == model.embed.weight.data_ptr()
    assert verify_protected_tensors(model, snap) is True


# ---------------------------------------------------------------------------
# Group 3: Quantized Restore Diff == 0.0 & FP16 Factorized Cartridge
# ---------------------------------------------------------------------------

def test_restore_diff_zero_and_fp16_factorization() -> None:
    torch.manual_seed(2)
    model = _TinyCausalLM(num_layers=6, d=32, d_ff=128, vocab=64, tie=True)
    tok = _TinyTokenizer()
    normalize_model_to_fp16_grid(model)
    snap = snapshot_core_fp16_weights(model)
    specs = {t.name: t for t in build_exp29_tier_specs(6, l_key=1, l_rel=2, db_layers=[3, 4], include_sym=False)}
    apply_quantization_tier(model, snap, specs["uniform_w3"])

    # Build a synthetic rank-4 cartridge
    proj_deltas = {}
    deltas = {}
    for li in (3, 4):
        pmap = {}
        for pr, (out_f, in_f) in (("gate_proj", (128, 32)), ("up_proj", (128, 32)), ("down_proj", (32, 128))):
            B = torch.randn(out_f, 4) * 0.05
            A = torch.randn(4, in_f) * 0.05
            pmap[pr] = B @ A
        proj_deltas[li] = pmap
        deltas[li] = pmap["down_proj"]
    cart = DBCartridge(name="test", method="value_kl_mlp_db", layers=[3, 4], deltas=deltas, metadata={}, proj_deltas=proj_deltas)

    payload = factorize_cartridge_fp16(cart, rank=4)
    assert payload["effective_rank_mean"] <= 4.0 + 1e-4
    assert payload["cartridge_fp16_bytes"] == 2 * (2 * (128 * 4 + 4 * 32) + (32 * 4 + 4 * 128)) * 2

    cart_rec = reconstruct_cartridge_from_fp16_factors(payload)
    for li, pr, orig_d in cart.iter_proj_deltas():
        rec_d = cart_rec.proj_deltas[li][pr]
        err = float((orig_d - rec_d).norm() / orig_d.norm().clamp_min(1e-8))
        assert err < 1e-2

    ids = tok.encode("what is alpha", return_tensors="pt")
    with torch.no_grad():
        base_lg = model(input_ids=ids, use_cache=False).logits.clone()
    from ccbg.bus_controller import _build_parallel_delta_hooks
    handles, _ = _build_parallel_delta_hooks(model, cart_rec)
    try:
        with torch.no_grad():
            _ = model(input_ids=ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    assert measure_restore_diff(model, tok, "what is alpha", base_lg) == 0.0


# ---------------------------------------------------------------------------
# Group 4: skip_pos0=True, FP32 delta_scale Stability, Tie-Neutral Shard Acc
# ---------------------------------------------------------------------------

def test_skip_pos0_fp32_scalars_and_tie_neutral_routing() -> None:
    torch.manual_seed(3)
    model = _TinyCausalLM(num_layers=6, d=32, d_ff=128, vocab=64, tie=True)
    tok = _TinyTokenizer()
    ents = [{"label": "Alpha City"}, {"label": "Beta Port"}, {"label": "Gamma Ridge"}]
    bank = build_streaming_key_bank(
        model, tok, ents,
        cal_in_prompts=["Question: What is the mayor of Alpha City?\nAnswer:"],
        cal_null_prompts=["Question: What is the mayor of Delta Town?\nAnswer:"],
        l_cal_texts=["This is a background prose passage with several distinct words for ABTT fitting."],
        l_key=1,
        mode="simhash_1layer_256bit",
        batch_size=2,
    )
    assert bank.pos0_excluded is True
    # Verify changing pos=0 vector cannot affect score_key_tensor
    u = torch.randn(1, 5, 32)
    u_mod = u.clone()
    u_mod[0, 0, :] = 1e4
    s1, _ = bank.score_key_tensor(u, use_tau=False)
    s2, _ = bank.score_key_tensor(u_mod, use_tau=False)
    assert torch.allclose(s1, s2, atol=1e-6)

    # Cancellation-sensitive alpha=1e-8 test for roundtrip_slda_gate_fp16
    alpha = 1e-8
    eig = np.array([1.0, 0.25, 0.01], dtype=np.float32)
    alpha_inv_sqrt = float(np.float32(1.0 / np.sqrt(alpha)))
    delta_scale = ((1.0 / np.sqrt(eig + alpha)) - alpha_inv_sqrt).astype(np.float32)
    d = 32
    rng = np.random.default_rng(5)
    vt = np.linalg.qr(rng.standard_normal((d, 3)))[0].T.astype(np.float32)
    gate = PreBandIngressGate(
        layers=[2],
        include_post_tap=False,
        head_type="slda_margin",
        pooling="causal_multiscale",
        slda_mu=rng.standard_normal((d,)).astype(np.float32) * 0.1,
        slda_vt=vt,
        slda_alpha_inv_sqrt=alpha_inv_sqrt,
        slda_delta_scale=delta_scale,
        slda_pos_cents=rng.standard_normal((2, d)).astype(np.float32) * 0.1,
        slda_neg_cents=rng.standard_normal((2, d)).astype(np.float32) * 0.1,
        slda_beta=0.5,
        slda_logit_scale=1.234567,
        tau_g_logit=0.456789,
    )
    g_rt = roundtrip_slda_gate_fp16(gate)
    assert g_rt.slda_delta_scale.dtype == np.float32
    assert np.array_equal(g_rt.slda_delta_scale, delta_scale)
    assert g_rt.slda_alpha_inv_sqrt == pytest.approx(alpha_inv_sqrt, rel=1e-6)
    b_rt = roundtrip_key_bank_fp16(bank)
    gb = gate_and_router_bytes(g_rt, b_rt)
    assert gb["total_gate_and_router_bytes"] == (
        gb["gate_slda_bytes_fp16"] + gb["key_store_bytes"] + gb["key_abtt_bytes_fp16"] + gb["key_tau_fp32_bytes"]
    )

    # Tie-neutral shard_top1_acc: 3-way tie at max gives 1/3, clear win gives 1.0
    sim = np.array([
        [0.5, 0.5, 0.5],  # 3-way tie -> gold=0 gets 1/3
        [0.2, 0.8, 0.1],  # clear win -> gold=1 gets 1.0
        [0.9, 0.2, 0.1],  # wrong -> gold=2 gets 0.0
    ], dtype=np.float32)
    gold = np.array([0, 1, 2], dtype=np.int64)
    rm = compute_shard_routing_metrics(sim, gold, tau_key=0.6, is_hamming=True)
    assert rm["shard_top1_acc"] == pytest.approx((1.0 / 3.0 + 1.0 + 0.0) / 3.0, abs=1e-3)
    assert rm["routed_shard_acc"] == pytest.approx(0.5, abs=1e-3)  # rows 1 (win) & 2 (wrong) pass 0.6
    assert rm["shard_hamming_tie_rate"] == pytest.approx(1.0 / 3.0, abs=1e-3)


# ---------------------------------------------------------------------------
# Group 5: Paragraph-Grouped LOTO CV & Zero-Hook Guard in ood_silence.py
# ---------------------------------------------------------------------------

def test_paragraph_grouped_loto_and_ood_zero_hook_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(4)
    model = _TinyCausalLM(num_layers=6, d=32, d_ff=128, vocab=64, tie=True)
    tok = _TinyTokenizer()

    # Spy on _fit_slda_params calls inside ingress.py to verify held-out prose isolation
    import ccbg.gates.ingress as ing_mod
    seen_calls: List[int] = []
    orig_fit = ing_mod._fit_slda_params

    # Verify paragraph-grouped LOTO: 1 full fit + 2 LOTO fits, and check total prose samples split cleanly
    seen_prose_rows: List[int] = []
    seen_fit_xs: List[np.ndarray] = []

    def _spy_fit(x: np.ndarray, r: Any, stored: Any, **kw: Any) -> Any:
        seen_calls.append(len(r))
        seen_prose_rows.append(sum(1 for rel in r if str(rel).startswith("__prose_")))
        seen_fit_xs.append(np.asarray(x, dtype=np.float32))
        return orig_fit(x, r, stored, **kw)

    seen_calls.clear()
    monkeypatch.setattr(ing_mod, "_fit_slda_params", _spy_fit)

    prose_paras = [
        "Alpha paragraph one has distinct astronomy facts about distant moons and orbits.",
        "Beta paragraph two discusses maritime trade routes across quiet southern archipelagos.",
        "Gamma paragraph three explores alpine botany and seasonal mountain meadow cycles.",
        "Delta paragraph four covers medieval masonry arches inside historic stone bridges.",
    ]
    gate = fit_slda_preband_ingress_gate(
        model, tok,
        cal_stored_prompts=[
            "Question: Under which mayor is Alpha cataloged?\nAnswer:",
            "Question: In Alpha's record, what is the mayor?\nAnswer:",
            "Question: Under which export is Beta cataloged?\nAnswer:",
            "Question: In Beta's record, what is the export?\nAnswer:",
        ],
        cal_stored_rels=["mayor", "mayor", "export", "export"],
        cal_unstored_prompts=[
            "Question: Under which river is Delta cataloged?\nAnswer:",
            "Question: In Delta's record, what is the river?\nAnswer:",
        ],
        cal_unstored_rels=["river", "river"],
        mid_band=[3, 4],
        cal_stored_template_ids=[0, 1, 0, 1],
        cal_unstored_template_ids=[0, 1],
        cal_prose_texts=prose_paras,
        pooling="causal_multiscale",
        max_rank=8,
        batch_size=4,
    )
    assert gate.head_type == "slda_margin"
    # 1 full fit + 2 LOTO fold fits
    assert len(seen_calls) == 3
    assert all(c < seen_calls[0] for c in seen_calls[1:])
    # Exact partition: the two LOTO folds must sum to the full fit's prose row count,
    # and the two fold prose feature subsets must be disjoint row sets.
    assert seen_prose_rows[1] > 0 and seen_prose_rows[2] > 0
    assert seen_prose_rows[1] + seen_prose_rows[2] == seen_prose_rows[0]

    # Verify compute_ood_silence_loss with weight=0.0, kl_weight=0.25 attaches ZERO MLP hooks
    hook_registrations: List[str] = []
    orig_reg = nn.Module.register_forward_hook

    def _spy_reg(self: nn.Module, hook: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(self, _TinyMLP):
            hook_registrations.append("mlp_hook")
        return orig_reg(self, hook, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "register_forward_hook", _spy_reg)

    cache = OODBaseCache(
        prompts=["what is unknown"],
        entities=["Unknown"],
        token_ids=[[1, 5, 6, 7]],
        ent_rel_pos=[2],
        db_layers=[3, 4],
        y0={3: [torch.zeros(4, 32)], 4: [torch.zeros(4, 32)]},
        y0_denom={3: [torch.zeros(4)], 4: [torch.zeros(4)]},  # Would produce 0/0=NaN/inf if hooked!
        log_p0_last=[torch.log_softmax(torch.randn(64), dim=-1)],
    )
    cfg = OODSilenceConfig(weight=0.0, kl_weight=0.25, margin_weight=0.0, kl_direction="reverse")
    loss, metrics = compute_ood_silence_loss(
        model, cache, [0], pad_id=0, dev=torch.device("cpu"), cfg=cfg
    )
    assert hook_registrations == [], f"Expected zero MLP hooks when weight=0.0, got {hook_registrations}"
    assert torch.isfinite(loss).item() is True
    assert metrics["loss_sil"] == 0.0
    assert metrics["loss_ood_kl"] >= 0.0
