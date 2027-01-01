"""Fast CPU-only unit tests for Experiment 23 (Streaming Multi-Fact Convergence Suite)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import build_all_benchmarks  # noqa: E402
from ccbg.gates.ingress import PreBandIngressGate, _fit_slda_params  # noqa: E402
from ccbg.operators import DBCartridge  # noqa: E402
from ccbg.sharding import make_jl_matrix, make_simhash_matrix, project_jl64, project_simhash_packed  # noqa: E402
from ccbg.tap_gate import ABTTNormalizer  # noqa: E402
from scripts.run_exp23_streaming_convergence import (  # noqa: E402
    StreamingGatedCartridge,
    StreamingKeyBank,
    _kl_p_core_vs_gated,
    audit_stream_disjointness,
    build_key_valid_mask,
    build_stream_2stored_passages,
    build_stream_mixed_passages,
    build_stream_prose_passages,
    compute_verdicts,
    run_static_bucketed_forward,
)


class _CausalAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.scale = 1.0 / math.sqrt(float(d))

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        causal = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
        if attention_mask is not None:
            # Key-padding mask: prevent attending to pad tokens (never happens causally for right-pad,
            # and keeps pad positions clean)
            km = attention_mask.bool().view(b, 1, t)
            scores = scores.masked_fill(~km, -1e9)
        probs = F.softmax(scores, dim=-1)
        return self.o_proj(torch.matmul(probs, v))


class _CausalMLP(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _CausalLayer(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn = _CausalAttn(d)
        self.mlp = _CausalMLP(d, d_ff)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.self_attn(x, attention_mask=attention_mask)
        x = x + self.mlp(x)
        return x


class _MockCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, n_layers: int = 4, d: int = 16, d_ff: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d)
        self.model.layers = nn.ModuleList([_CausalLayer(d, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.config = SimpleNamespace(
            hidden_size=d,
            intermediate_size=d_ff,
            num_hidden_layers=n_layers,
            vocab_size=vocab_size,
            num_attention_heads=2,
            num_key_value_heads=2,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, attention_mask=attention_mask)
        return SimpleNamespace(logits=self.lm_head(x))


class _SimpleTok:
    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = None


def _make_mock_slda_gate(pre_layer: int, d: int, max_rank: Optional[int] = None, seed: int = 7) -> PreBandIngressGate:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, d)).astype(np.float32)
    rels = ["director", "author"] * 10 + ["birthplace", "__prose_0__"] * 10
    p = _fit_slda_params(X, rels, {"director", "author"}, lam=0.3, max_rank=max_rank)
    sz = int(2 * (p["mu"].size + p["vt"].size + p["delta_scale"].size + p["pos_cents"].size + p["neg_cents"].size + 4))
    return PreBandIngressGate(
        layers=[pre_layer],
        include_post_tap=False,
        gate_temp=3.0,
        tau_g_logit=0.0,
        size_bytes_fp16=sz,
        head_type="slda_margin",
        pooling="causal_multiscale",
        slda_mu=p["mu"],
        slda_vt=p["vt"],
        slda_alpha_inv_sqrt=p["alpha_inv_sqrt"],
        slda_delta_scale=p["delta_scale"],
        slda_pos_cents=p["pos_cents"],
        slda_neg_cents=p["neg_cents"],
        slda_beta=0.5,
        slda_logit_scale=1.0,
        causal_windows=(4, 8),
    )


def test_slda_low_rank_truncation() -> None:
    rng = np.random.default_rng(11)
    n, d = 36, 48
    X = rng.normal(size=(n, d)).astype(np.float32)
    rels = ["director"] * 9 + ["author"] * 9 + ["birthplace"] * 9 + ["__prose_0__"] * 9
    stored = {"director", "author"}

    p_full = _fit_slda_params(X, rels, stored, lam=0.3, max_rank=None)
    # Since n=36 < d=48, rank(R) <= 36; max_rank=40 must match full identically
    p_ge = _fit_slda_params(X, rels, stored, lam=0.3, max_rank=40)
    assert np.allclose(p_full["vt"], p_ge["vt"], atol=1e-6)
    assert np.allclose(p_full["delta_scale"], p_ge["delta_scale"], atol=1e-6)
    assert np.allclose(p_full["pos_cents"], p_ge["pos_cents"], atol=1e-6)

    g_full = _make_mock_slda_gate(pre_layer=1, d=d, max_rank=None)
    g_ge = _make_mock_slda_gate(pre_layer=1, d=d, max_rank=64)
    q = rng.normal(size=(5, d)).astype(np.float32)
    assert np.allclose(g_full.predict_logits(q), g_ge.predict_logits(q), atol=1e-5)

    g_k16 = _make_mock_slda_gate(pre_layer=1, d=d, max_rank=16)
    g_k8 = _make_mock_slda_gate(pre_layer=1, d=d, max_rank=8)
    assert g_k16.slda_vt is not None and g_k16.slda_vt.shape == (16, d)
    assert g_k8.slda_vt is not None and g_k8.slda_vt.shape == (8, d)
    assert g_k8.size_bytes_fp16 < g_k16.size_bytes_fp16 < g_full.size_bytes_fp16
    # Verify linear shrinkage of whitener part
    vt_bytes_k16 = 2 * (16 * d + 16)
    vt_bytes_k8 = 2 * (8 * d + 8)
    assert (g_k16.size_bytes_fp16 - g_k8.size_bytes_fp16) == (vt_bytes_k16 - vt_bytes_k8)

    lg_t, pr_t = g_k8.score_hidden_tensor(torch.from_numpy(q[:, None, :]).repeat(1, 6, 1))
    assert torch.isfinite(lg_t).all() and torch.isfinite(pr_t).all()


def test_pos0_sink_excluded_in_streaming_key_score() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(13)
    d = 32
    bg = rng.normal(size=(40, d)).astype(np.float32)
    abtt = ABTTNormalizer.fit(bg, rank_r=3)
    keys_abtt = abtt.transform_np(rng.normal(size=(6, d)).astype(np.float32), normalize=True)

    sh_mat = make_simhash_matrix(d, num_bits=256, seed=17)
    bank_sh = StreamingKeyBank(
        l_key=1, mode="simhash_1layer_256bit", abtt=abtt,
        proj_mat=sh_mat, k_store=project_simhash_packed(keys_abtt, sh_mat),
        tau_key=0.2, causal_window=12, pos0_excluded=True,
    )
    jl_mat = make_jl_matrix(d, proj_dim=64, seed=7)
    bank_jl = StreamingKeyBank(
        l_key=1, mode="jl64_1layer", abtt=abtt,
        proj_mat=jl_mat, k_store=project_jl64(keys_abtt, jl_mat),
        tau_key=0.2, causal_window=12, pos0_excluded=True,
    )

    u1 = torch.randn(2, 10, d, dtype=torch.float32)
    u2 = u1.clone()
    # Inject massive position-0 attention sink outlier
    u2[:, 0, :] = 1e6
    ids = torch.tensor([[2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [2, 5, 6, 7, 8, 0, 0, 0, 0, 0]], dtype=torch.long)
    am = (ids != 0).long()
    vm = build_key_valid_mask(ids, am, bos_token_id=None)

    for bank in (bank_sh, bank_jl):
        s1, p1 = bank.score_key_tensor(u1, valid_mask=vm, use_tau=True)
        s2, p2 = bank.score_key_tensor(u2, valid_mask=vm, use_tau=True)
        assert torch.all(s1[:, 0] == -1.0) and torch.all(s2[:, 0] == -1.0)
        assert float((s1[:, 1:] - s2[:, 1:]).abs().max().item()) == 0.0
        assert float((p1[:, 1:] - p2[:, 1:]).abs().max().item()) == 0.0


def test_streaming_gate_strict_causality() -> None:
    torch.manual_seed(3)
    d, d_ff = 16, 32
    model = _MockCausalLM(vocab_size=64, n_layers=4, d=d, d_ff=d_ff)
    model.eval()
    write_layers = [2, 3]
    proj_deltas = {
        li: {
            "gate_proj": torch.randn(d_ff, d) * 0.1,
            "up_proj": torch.randn(d_ff, d) * 0.1,
            "down_proj": torch.randn(d, d_ff) * 0.1,
        }
        for li in write_layers
    }
    cart = DBCartridge(
        name="mock_c", method="test", layers=write_layers,
        deltas={li: proj_deltas[li]["down_proj"] for li in write_layers},
        metadata={}, proj_deltas=proj_deltas,
    )
    gate = _make_mock_slda_gate(pre_layer=1, d=d, max_rank=8)

    rng = np.random.default_rng(19)
    abtt = ABTTNormalizer.fit(rng.normal(size=(20, d)).astype(np.float32), rank_r=3)
    sh_mat = make_simhash_matrix(d, num_bits=256, seed=17)
    k_abtt = abtt.transform_np(rng.normal(size=(4, d)).astype(np.float32), normalize=True)
    bank = StreamingKeyBank(
        l_key=1, mode="simhash_1layer_256bit", abtt=abtt,
        proj_mat=sh_mat, k_store=project_simhash_packed(k_abtt, sh_mat),
        tau_key=0.1, causal_window=12, pos0_excluded=True,
    )

    t0 = 4
    seq_a = torch.tensor([[3, 7, 11, 15, 19, 23, 27, 31]], dtype=torch.long)
    seq_b = seq_a.clone()
    seq_b[:, t0 + 1 :] = torch.tensor([[41, 45, 49]], dtype=torch.long)

    runner = StreamingGatedCartridge(model, cart, mode="gated", ingress_gate=gate, key_bank=bank)
    with runner, torch.no_grad():
        runner.clear_state()
        runner.set_batch_inputs(seq_a)
        lg_a = model(seq_a).logits
        gam_a = runner.get_gamma().clone()

        runner.clear_state()
        runner.set_batch_inputs(seq_b)
        lg_b = model(seq_b).logits
        gam_b = runner.get_gamma().clone()

    assert float((gam_a[:, : t0 + 1] - gam_b[:, : t0 + 1]).abs().max().item()) == 0.0
    assert float((lg_a[:, : t0 + 1, :] - lg_b[:, : t0 + 1, :]).abs().max().item()) < 1e-5


def test_fixed_shape_bucket_padding_parity() -> None:
    torch.manual_seed(5)
    d, d_ff = 16, 32
    model = _MockCausalLM(vocab_size=64, n_layers=4, d=d, d_ff=d_ff)
    model.eval()
    tok = _SimpleTok()
    write_layers = [2, 3]
    proj_deltas = {
        li: {"down_proj": torch.randn(d, d_ff) * 0.05}
        for li in write_layers
    }
    cart = DBCartridge(
        name="mock_c", method="test", layers=write_layers,
        deltas={li: proj_deltas[li]["down_proj"] for li in write_layers},
        metadata={}, proj_deltas=proj_deltas,
    )
    gate = _make_mock_slda_gate(pre_layer=1, d=d, max_rank=8)

    seqs = [
        [2, 5, 9, 12, 18],
        [3, 8, 14, 21, 25, 30, 33, 40, 44],
        [4, 10, 15, 22, 28, 35],
    ]

    # Core unpadded vs padded
    core_unpad, _, _ = run_static_bucketed_forward(model, tok, seqs, xla_static=False, batch_size=1)
    core_pad, _, _ = run_static_bucketed_forward(
        model, tok, seqs, xla_static=True, batch_size=4, seq_buckets=(16, 32)
    )
    for cu, cp in zip(core_unpad, core_pad):
        assert cu is not None and cp is not None
        assert float((cu - cp).abs().max().item()) < 1e-5

    # Gated unpadded vs padded
    runner = StreamingGatedCartridge(model, cart, mode="gated", ingress_gate=gate)
    with runner:
        g_unpad, gam_u, _ = run_static_bucketed_forward(model, tok, seqs, runner=runner, xla_static=False, batch_size=1)
        g_pad, gam_p, _ = run_static_bucketed_forward(
            model, tok, seqs, runner=runner, xla_static=True, batch_size=4, seq_buckets=(16, 32)
        )

    for cu, cp, gu, gp, gmu, gmp in zip(core_unpad, core_pad, g_unpad, g_pad, gam_u, gam_p):
        assert gu is not None and gp is not None and gmu is not None and gmp is not None
        assert float((gu - gp).abs().max().item()) < 1e-5
        assert float((gmu - gmp).abs().max().item()) < 1e-5
        kl_u = _kl_p_core_vs_gated(F.log_softmax(cu.float(), dim=-1).half(), gu)
        kl_p = _kl_p_core_vs_gated(F.log_softmax(cp.float(), dim=-1).half(), gp)
        assert abs(kl_u - kl_p) < 1e-5


def test_stream_prompt_disjointness() -> None:
    snap_path = ROOT / "data" / "wikidata_exp17_snapshot.json"
    if not snap_path.is_file():
        snap_path = ROOT / "scripts" / "exp23_data" / "wikidata_exp17_snapshot.json"
    snapshot = json.loads(snap_path.read_text(encoding="utf-8"))
    bench = build_all_benchmarks()
    s2 = build_stream_2stored_passages(snapshot["in_db_entities"], n_passages=48, seed=7)
    sm = build_stream_mixed_passages(
        snapshot["in_db_entities"], snapshot["ood_entities"], snapshot["old_world_popular"],
        n_passages=48, seed=7,
    )
    sp = build_stream_prose_passages(bench["L_eval"], n_neutral=32)
    audit = audit_stream_disjointness(snapshot, bench, s2, sm, sp)
    assert audit["all_clean"] is True
    assert audit["l_cal_4gram_overlap"] == 0
    assert audit["neutral_entity_leaks"] == 0


def test_left_pad_causal_window_pool_parity() -> None:
    torch.manual_seed(21)
    d = 16
    gate = _make_mock_slda_gate(pre_layer=1, d=d, max_rank=8)
    h_short = torch.randn(1, 5, d, dtype=torch.float32)
    lg_u, pr_u = gate.score_hidden_tensor(h_short, use_tau=True, attention_mask=torch.ones(1, 5, dtype=torch.long))

    h_pad = torch.cat([torch.full((1, 4, d), 1e3, dtype=torch.float32), h_short], dim=1)
    am_pad = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1, 1]], dtype=torch.long)
    lg_p, pr_p = gate.score_hidden_tensor(h_pad, use_tau=True, attention_mask=am_pad)

    assert torch.allclose(lg_u, lg_p[:, 4:], atol=1e-5)
    assert torch.allclose(pr_u, pr_p[:, 4:], atol=1e-5)


def test_composed_multilayer_rel_write() -> None:
    torch.manual_seed(29)
    d, d_ff = 16, 32
    model = _MockCausalLM(vocab_size=64, n_layers=4, d=d, d_ff=d_ff)
    model.eval()
    write_layers = [1, 2]
    # gate_proj/up_proj ONLY (no down_proj delta) must still produce non-trivial composed rel_write
    proj_deltas = {
        li: {
            "gate_proj": torch.randn(d_ff, d) * 0.25,
            "up_proj": torch.randn(d_ff, d) * 0.25,
        }
        for li in write_layers
    }
    cart = DBCartridge(
        name="mock_gu", method="test", layers=write_layers,
        deltas={}, metadata={}, proj_deltas=proj_deltas,
    )
    seq = torch.tensor([[3, 7, 11, 15, 19]], dtype=torch.long)
    runner = StreamingGatedCartridge(model, cart, mode="ungated")
    with runner, torch.no_grad():
        runner.clear_state()
        runner.set_batch_inputs(seq)
        _ = model(seq)
        rw = runner.get_rel_write()
    assert rw is not None and rw.shape == (1, 5)
    assert torch.isfinite(rw).all()
    assert float(rw.mean().item()) > math.log(1e-3)


def test_compute_verdicts_zero_fpr_tie_and_v3_filter() -> None:
    base = {
        "status": "ok",
        "fluency_pass": True,
        "pool5_auroc": 0.90,
        "prose_fpr": 0.0,
        "stream_2stored_joint_first_tok_acc": 0.80,
        "stream_mixed_ood_delta_kl": 0.01,
        "stream_mixed_ood_leak_rate": 0.01,
        "order_gap": 0.01,
        "delta_kl_prose": 0.001,
        "ood_auroc": 0.90,
        "band": "early_mid",
    }
    # Missing A2 -> V1 must NOT default to pass=True
    v_no_a2 = compute_verdicts({
        "A3_em_revkl_slda_full": {**base, "arm_id": "A3_em_revkl_slda_full"},
        "A4_em_revkl_slda_k64": {**base, "arm_id": "A4_em_revkl_slda_k64"},
    })
    assert v_no_a2["V1_g_rel"]["slda_k64_beats_linear"] is None
    assert v_no_a2["V1_g_rel"]["pass"] is False

    # Zero-FPR tie with linear -> slda_k64_beats_linear must be False
    v_tie = compute_verdicts({
        "A2_em_revkl_lin": {**base, "arm_id": "A2_em_revkl_lin"},
        "A3_em_revkl_slda_full": {**base, "arm_id": "A3_em_revkl_slda_full"},
        "A4_em_revkl_slda_k64": {**base, "arm_id": "A4_em_revkl_slda_k64"},
    })
    assert v_tie["V1_g_rel"]["slda_k64_beats_linear"] is False
    assert v_tie["V1_g_rel"]["pass"] is False

    # V3 must filter out stream_mixed_ood_delta_kl > 0.05 and prefer early_mid within 0.02
    v_v3 = compute_verdicts({
        "A_bad_ood": {**base, "arm_id": "A_bad_ood", "band": "late_mid", "stream_2stored_joint_first_tok_acc": 0.99, "stream_mixed_ood_delta_kl": 0.20},
        "A_late": {**base, "arm_id": "A_late", "band": "late_mid", "stream_2stored_joint_first_tok_acc": 0.815},
        "A_em": {**base, "arm_id": "A_em", "band": "early_mid", "stream_2stored_joint_first_tok_acc": 0.80},
    })
    assert v_v3["V3_winning_arm"] == "A_em"
    assert v_v3["V3_winning_band"] == "early_mid"


class _TinyHashTok:
    def __init__(self, vocab_size: int = 64) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = None

    def encode(self, text: str, add_special_tokens: bool = True, return_tensors: Optional[str] = None):
        words = text.split()
        ids = [2 + (sum(ord(c) for c in w) % (self.vocab_size - 2)) for w in words]
        if not ids:
            ids = [2]
        if return_tensors == "pt":
            return torch.tensor([ids], dtype=torch.long)
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return " ".join(str(i) for i in ids)


def test_gate_active_last_k_choices_validation_and_masking() -> None:
    import pytest
    from ccbg.benchmarks import AtomicFact
    from ccbg.operators import build_value_masked_kl_mlp_db

    torch.manual_seed(17)
    model = _MockCausalLM(vocab_size=64, n_layers=4, d=16, d_ff=32)
    model.eval()
    tok = _TinyHashTok(vocab_size=64)
    facts = [
        AtomicFact(
            world="A",
            entity="Film Alpha",
            relation="director",
            value="Jane Doe",
            distractors=(),
            paraphrases=(),
            eval_prompt="Who directed Film Alpha?",
            train_qa_prompts=("Film Alpha's director is", "The director of Film Alpha is"),
            cal_qa_prompts=("Catalog director Film Alpha",),
        )
    ]
    anchors = ["Neutral anchor sentence one.", "Neutral anchor sentence two."]
    probe_ids = torch.tensor([[2, 5, 9, 13, 17]], dtype=torch.long)
    with torch.no_grad():
        logits_before = model(probe_ids).logits.clone()

    with pytest.raises(ValueError, match="non-empty"):
        build_value_masked_kl_mlp_db(
            model,
            tok,
            facts,
            db_layers=[2],
            anchor_texts=anchors,
            rank=2,
            epochs=1,
            batch_size=2,
            store_k_train=False,
            gate_active_last_k_choices=(),
        )

    cart_choices = build_value_masked_kl_mlp_db(
        model,
        tok,
        facts,
        db_layers=[2],
        anchor_texts=anchors,
        rank=2,
        epochs=1,
        batch_size=2,
        store_k_train=False,
        gate_active_last_k_choices=(1, 2, None),
        seed=7,
    )
    assert cart_choices.metadata["gate_active_last_k_choices"] == [1, 2, None]
    assert cart_choices.metadata["gate_active_last_k"] is None
    assert cart_choices.metadata["nan_grad_skips"] == 0
    with torch.no_grad():
        logits_after_choices = model(probe_ids).logits.clone()
    assert float((logits_before - logits_after_choices).abs().max().item()) == 0.0

    # Backward-compatible fixed gate_active_last_k path
    cart_fixed = build_value_masked_kl_mlp_db(
        model,
        tok,
        facts,
        db_layers=[2],
        anchor_texts=anchors,
        rank=2,
        epochs=1,
        batch_size=2,
        store_k_train=False,
        gate_active_last_k=2,
        seed=7,
    )
    assert cart_fixed.metadata["gate_active_last_k"] == 2
    assert cart_fixed.metadata["gate_active_last_k_choices"] is None
    with torch.no_grad():
        logits_after_fixed = model(probe_ids).logits.clone()
    assert float((logits_before - logits_after_fixed).abs().max().item()) == 0.0


def test_exp23c_disjointness_and_augmentation() -> None:
    from scripts.run_exp17_wikidata_compression import flatten_facts, normalize_answer
    from scripts.run_exp22_ood_silence import build_domain_to_rels
    from scripts.run_exp23c_streaming_v4_gate import (
        PROSE_CLOZE_FRAMES,
        QA_FRAMES_23C,
        audit_template_disjointness_23c,
        build_augmented_atomic_facts_23c,
        build_mixed_ood_silence_prompts,
        compute_verdicts_23c,
        extract_clean_ood_distractor_facts,
        extract_l_cal_sentences,
        parse_k_choices,
    )

    assert parse_k_choices("1,2,3,5,8") == (1, 2, 3, 5, 8)
    assert parse_k_choices("1, 3, all") == (1, 3, None)

    audit = audit_template_disjointness_23c()
    assert audit["all_clean"] is True
    assert audit["n_qa_frames"] == 4
    assert audit["n_prose_cloze_frames"] == 4

    snap = json.loads((ROOT / "data" / "wikidata_exp17_snapshot.json").read_text(encoding="utf-8"))
    pool = json.loads((ROOT / "data" / "wikidata_exp22_ood_silence_pool.json").read_text(encoding="utf-8"))
    bench = build_all_benchmarks()
    in_facts = flatten_facts(snap["in_db_entities"][:4])
    stored_vals_norm = {normalize_answer(f["value"]) for f in flatten_facts(snap["in_db_entities"]) if normalize_answer(f["value"])}
    l_cal_sents = extract_l_cal_sentences(bench["L_cal"])
    dist_facts = extract_clean_ood_distractor_facts(pool["ood_silence_entities"], stored_vals_norm)
    assert len(l_cal_sents) > 0 and len(dist_facts) > 0

    afacts = build_augmented_atomic_facts_23c(in_facts, l_cal_sents, dist_facts, seed=7)
    assert len(afacts) == len(in_facts)

    # Disallowed entity labels in prefixes (in_db, ood_entities, old_world_popular)
    forbidden = {
        str(e["label"])
        for split_k in ("in_db_entities", "ood_entities", "old_world_popular")
        for e in snap.get(split_k, [])
        if len(str(e["label"])) >= 5
    }
    for af in afacts:
        qs = af.train_qa_prompts
        assert len(qs) == 12
        # 4 wrapped QA frames: 2 '.'-ended, 2 '?'-ended
        qa_part = qs[:4]
        assert all(p.startswith("Question: ") and p.endswith("\nAnswer:") for p in qa_part)
        n_q = sum(1 for p in qa_part if "?\nAnswer:" in p)
        n_d = sum(1 for p in qa_part if ".\nAnswer:" in p)
        assert n_q == 2 and n_d == 2
        # 4 raw unprefixed prose frames
        prose_part = qs[4:8]
        assert all(not p.startswith("Question: ") and not p.endswith("\nAnswer:") for p in prose_part)
        # 4 raw prefixed prose frames (zero forbidden entity leaks in prefix portion)
        aug_part = qs[8:12]
        assert all(not p.startswith("Question: ") and not p.endswith("\nAnswer:") for p in aug_part)
        for j, (raw_c, aug_c) in enumerate(zip(prose_part, aug_part)):
            assert len(aug_c) > len(raw_c)
            pfx_only = aug_c[: -(len(raw_c))]
            for lbl in forbidden:
                if lbl != af.entity:
                    assert lbl not in pfx_only, f"Forbidden entity {lbl!r} leaked into aug prefix j={j}: {pfx_only!r}"

    # Mixed OOD-silence prompts: QA wrapped, prose raw
    d2r = build_domain_to_rels(snap)
    op, oe = build_mixed_ood_silence_prompts(
        pool["ood_silence_entities"][:2], d2r, qa_frames=QA_FRAMES_23C, prose_frames=PROSE_CLOZE_FRAMES
    )
    assert len(op) == len(oe) and len(op) > 0
    n_wrap = sum(1 for p in op if p.startswith("Question: ") and p.endswith("\nAnswer:"))
    n_raw = sum(1 for p in op if not p.startswith("Question: ") and not p.endswith("\nAnswer:"))
    assert n_wrap == n_raw and n_wrap == len(op) // 2

    # Verdicts thresholds
    pass_arm = {
        "status": "ok",
        "fluency_pass": True,
        "stream_2stored_joint_first_tok_acc": 0.72,
        "eval_em": 0.91,
        "prose_fpr": 0.0,
        "stream_mixed_ood_leak_rate": 0.01,
        "stream_mixed_ood_delta_kl": 0.03,
        "order_gap": 0.08,
        "band": "late_mid",
    }
    v_pass = compute_verdicts_23c({"C1_lm_revkl_aug_r4": pass_arm})
    assert v_pass["v4_pass"] is True
    assert v_pass["order_gap_pass"] is True
    assert v_pass["v4_decision"] == "PASS_LOCK_RECIPE"

    v_fail = compute_verdicts_23c({
        "C1_lm_revkl_aug_r4": {**pass_arm, "stream_2stored_joint_first_tok_acc": 0.65, "order_gap": 0.15}
    })
    assert v_fail["v4_pass"] is False
    assert v_fail["order_gap_pass"] is False
    assert v_fail["v4_decision"] == "REFUTED_ON_05B_ESCALATE_BUS"
