"""Unit tests for reformulated CCBG Memory-Bus & Transparent Abstention Controller."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import build_all_benchmarks
from ccbg.bus_controller import (
    BusReadResult,
    PreBandIngressGate,
    _build_parallel_delta_hooks,
    extract_local_egress_features,
    extract_memory_reads,
    fit_abstention_steering_vector,
    fit_local_midband_egress,
    fit_preband_ingress_gate,
    format_bus_context_block,
    run_transparent_turn,
    trace_per_token_ingress,
)
from ccbg.operators import DBCartridge
from ccbg.splice import Axis1Gate, Axis2Gate, PlattCalibrator, SplicedModel
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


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


class _MockCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, n_layers: int = 6, d: int = 16, d_ff: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d)
        self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.config = SimpleNamespace(
            hidden_size=d,
            intermediate_size=d_ff,
            num_hidden_layers=n_layers,
            vocab_size=vocab_size,
            num_attention_heads=4,
            num_key_value_heads=4,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs) -> SimpleNamespace:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 8, **kwargs) -> torch.Tensor:
        # Deterministic echo-safe stub returning a few token IDs
        extra = torch.tensor([[10, 11, 12][:max_new_tokens]], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, extra.repeat(input_ids.shape[0], 1)], dim=1)


class _MockTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 2
        self.bos_token_id = 1
        self.unk_token_id = 3
        self.all_special_ids = [0, 1, 2, 3]
        self.chat_template = None
        self._w2i = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}

    def encode(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = True):
        toks = [1] if add_special_tokens else []
        for w in text.split():
            if w not in self._w2i:
                self._w2i[w] = 4 + (abs(hash(w)) % (self.vocab_size - 4))
            toks.append(self._w2i[w])
        if not toks:
            toks = [1]
        if return_tensors == "pt":
            return torch.tensor([toks], dtype=torch.long)
        return toks

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        return "Boreal unknown 23"

    def get_vocab(self):
        return dict(self._w2i)


def _make_mock_spliced(model: _MockCausalLM, d: int = 16, d_ff: int = 32) -> SplicedModel:
    # Build tiny valid Axis1/Axis2/Platt
    rng = np.random.default_rng(0)
    X1 = rng.normal(size=(12, 2 * 2 * d))
    y1 = np.array([0, 1] * 6)
    sc1 = StandardScaler().fit(X1)
    clf1 = LogisticRegression(max_iter=200).fit(sc1.transform(X1), y1)
    ax1 = Axis1Gate(layers=[1, 3], scaler=sc1, clf=clf1)

    X2a = rng.normal(size=(12, 3))
    sc2a = StandardScaler().fit(X2a)
    clf2a = LogisticRegression(max_iter=200).fit(sc2a.transform(X2a), y1)
    X2b = rng.normal(size=(12, 2))
    sc2b = StandardScaler().fit(X2b)
    clf2b = LogisticRegression(max_iter=200).fit(sc2b.transform(X2b), y1)
    ax2 = Axis2Gate(scaler_2a=sc2a, clf_2a=clf2a, scaler_2b=sc2b, clf_2b=clf2b, g_top1_floor=0.25)

    cart = DBCartridge(
        name="mock_cart",
        method="mock",
        layers=[2, 3],
        deltas={2: torch.randn(d, d_ff) * 0.01, 3: torch.randn(d, d_ff) * 0.01},
        metadata={
            "K_train": {2: torch.randn(d_ff, 4), 3: torch.randn(d_ff, 4)},
            "a_anchor_mean": {2: torch.zeros(d_ff), 3: torch.zeros(d_ff)},
        },
    )
    return SplicedModel(
        core_model=model,
        cartridge=cart,
        axis1_gate=ax1,
        axis2_gate=ax2,
        platt_calibrator=PlattCalibrator(a=0.5, b=0.0),
    )


def test_extract_memory_reads_archetypes() -> None:
    # Pure math -> core_task
    r_math = extract_memory_reads("Question: What is 14 + 9?\nAnswer:")
    assert len(r_math) == 1 and r_math[0].kind == "core_task"

    # Single atomic lookup
    r_atom = extract_memory_reads("Question: Which league does Varia belong to?\nAnswer:")
    assert len(r_atom) == 1 and r_atom[0].kind == "atomic"
    assert r_atom[0].entity == "Varia" and r_atom[0].relation == "league"

    # Multi-hop rule + question
    r_comp = extract_memory_reads(
        "Note: Every city in the Boreal league uses silver coins.\nQuestion: What coins does Varia use?\nAnswer:"
    )
    assert len(r_comp) == 1 and r_comp[0].kind == "compositional"
    assert r_comp[0].entity == "Varia" and r_comp[0].relation == "league"

    # Numbered multi-part mixed prompt
    r_mp = extract_memory_reads(
        "1. What is 14 + 9?\n"
        "2. Which league does Varia belong to?\n"
        "3. Who is the mayor of Varia?"
    )
    assert len(r_mp) == 3
    assert [x.kind for x in r_mp] == ["core_task", "atomic", "atomic"]
    assert r_mp[1].entity == "Varia" and r_mp[1].relation == "league"
    assert r_mp[2].entity == "Varia" and r_mp[2].relation == "mayor"

    # Turn-3 inline rule + math phrasing
    r_t3 = extract_memory_reads(
        "Given Boreal uses silver coins, Austral uses copper coins, and Solstice uses gold coins, "
        "what coins does Varia use? Also what is 12 + 7?"
    )
    assert len(r_t3) == 2
    assert r_t3[0].kind == "compositional" and r_t3[0].entity == "Varia" and r_t3[0].relation == "league"
    assert r_t3[1].kind == "core_task"


def test_preband_ingress_and_local_egress_shapes() -> None:
    torch.manual_seed(0)
    model = _MockCausalLM()
    tok = _MockTokenizer()
    bench = build_all_benchmarks()
    facts = bench["W_synth"]["A"]["facts"][:3]
    cal_ents = bench["CAL_NULL"]["entities"][:3]
    spliced = _make_mock_spliced(model)

    g_pre = fit_preband_ingress_gate(
        model, tok, cal_ents, mid_band=[2, 3], bench=bench, include_post_tap=False, batch_size=4,
    )
    assert g_pre.layers == [1]  # strictly before mid_band=[2, 3]
    assert not g_pre.include_post_tap
    assert g_pre.size_bytes_fp16 == (16 + 1) * 2

    g_dual = fit_preband_ingress_gate(
        model, tok, cal_ents, mid_band=[2, 3], bench=bench, include_post_tap=True, batch_size=4,
    )
    assert g_dual.layers == [1, 3]
    assert g_dual.size_bytes_fp16 == (32 + 1) * 2

    loc = fit_local_midband_egress(
        model, tok, spliced.cartridge, facts,
        bench["CAL_NULL"]["template_anchors"][:4],
        bench["KNOWN_ENT_CAL_NEG_ANCHORS"][:4],
        bench["F_cal"][:4],
        batch_size=4,
    )
    lf = extract_local_egress_features(model, tok, spliced.cartridge, ["Which league is Varia in?"], batch_size=1)
    p2a, p2b, c_loc = loc.predict_components(lf["s_key"], lf["rel_write_last"], lf["rel_write_max"], lf["vocab_margin"], lf["H_out"])
    assert p2a.shape == (1,) and p2b.shape == (1,) and c_loc.shape == (1,)
    assert 0.0 <= float(c_loc[0]) <= 1.0

    # Per-token trace
    tr = trace_per_token_ingress(model, tok, g_pre, "Which league does Varia belong to?")
    assert len(tr["tokens"]) == len(tr["probs"]) == len(tr["logits"])


def test_transparent_modes_never_terminate_and_restore_weights() -> None:
    torch.manual_seed(1)
    model = _MockCausalLM()
    tok = _MockTokenizer()
    bench = build_all_benchmarks()
    spliced = _make_mock_spliced(model)
    w_before = model.model.layers[2].mlp.down_proj.weight.detach().clone()

    g_pre = fit_preband_ingress_gate(model, tok, bench["CAL_NULL"]["entities"][:2], [2, 3], include_post_tap=False, batch_size=4)
    steerer = fit_abstention_steering_vector(
        model, tok,
        cal_answerable_prompts=["Which league is Varia in?"],
        cal_unanswerable_prompts=["Which league is Zelvar in?"],
        steer_layers=[3, 4],
    )
    oracle = [
        BusReadResult(status="BYPASS", query="What is 14 + 9?"),
        BusReadResult(status="HIT", query="Which league is Varia in?", entity="Varia", relation="league", value="Boreal", reason="verified_cartridge"),
        BusReadResult(status="MISS", query="Which league is Zelvar in?", entity="Zelvar", relation="league", reason="unmounted_entity"),
    ]
    block = format_bus_context_block(oracle)
    assert "Boreal (verified)" in block
    assert "UNKNOWN (unmounted_entity" in block

    for mode in ("option_a_bus_hit_miss", "option_b_soft_fallback", "option_c_internal_steer", "option_d_hybrid_trap"):
        res = run_transparent_turn(
            spliced, tok,
            "1. What is 14 + 9?\n2. Which league is Varia in?\n3. Which league is Zelvar in?",
            mode=mode,  # type: ignore[arg-type]
            ingress_gate=g_pre,
            steerer=steerer,
            oracle_reads=oracle,
            use_chat_template=False,
            max_new_tokens=6,
        )
        assert res.terminated_turn is False
        assert len(res.abstained_slots) == 1
        assert len(res.verified_slots) == 1
        assert isinstance(res.output, str) and len(res.output) > 0

    w_after = model.model.layers[2].mlp.down_proj.weight.detach()
    assert torch.max(torch.abs(w_before - w_after)).item() < 1e-6


def test_open_world_vs_closed_world_policy() -> None:
    # Verify BusReadResult contract formatting
    miss = BusReadResult(status="MISS", query="Who is Varia's mayor?", entity="Varia", relation="mayor", reason="unstored_relation")
    bypass = BusReadResult(status="BYPASS", query="What is the capital of Germany?", entity="Germany", relation="capital", reason="off_schema_bypass")
    assert "UNKNOWN (unstored_relation" in format_bus_context_block([miss])
    assert format_bus_context_block([bypass]) == ""


def test_gate_up_down_parallel_hooks_and_local_egress() -> None:
    torch.manual_seed(7)
    d, d_ff = 16, 32
    model = _MockCausalLM(vocab_size=128, n_layers=6, d=d, d_ff=d_ff)
    tok = _MockTokenizer()
    cart = DBCartridge(
        name="gud_bus",
        method="value_kl_mlp_db",
        layers=[2, 3],
        deltas={2: torch.randn(d, d_ff) * 0.02, 3: torch.randn(d, d_ff) * 0.02},
        proj_deltas={
            li: {
                "gate_proj": torch.randn(d_ff, d) * 0.02,
                "up_proj": torch.randn(d_ff, d) * 0.02,
                "down_proj": torch.randn(d, d_ff) * 0.02,
            }
            for li in (2, 3)
        },
        metadata={
            "arch": "gate_up_down",
            "key_space": "mlp_u",
            "K_train": {2: torch.randn(d, 4), 3: torch.randn(d, 4)},
            "a_anchor_mean": {2: torch.zeros(d), 3: torch.zeros(d)},
        },
    )
    w_snap = {
        (li, pr): getattr(model.model.layers[li].mlp, pr).weight.detach().cpu().clone()
        for li in (2, 3)
        for pr in ("gate_proj", "up_proj", "down_proj")
    }
    ids = tok.encode("Which league is Varia in?", return_tensors="pt")
    with torch.no_grad():
        base_logits = model(input_ids=ids).logits
    stats: dict[str, list[float]] = {}
    handles, d_map = _build_parallel_delta_hooks(model, cart, capture_stats=stats)
    try:
        assert len(handles) == 6
        assert set(d_map.keys()) == {2, 3}
        with torch.no_grad():
            hook_logits = model(input_ids=ids).logits
        assert torch.max(torch.abs(hook_logits - base_logits)).item() > 0.0
        assert len(stats.get("rel_norms", [])) == 2
    finally:
        for h in handles:
            h.remove()

    lf = extract_local_egress_features(model, tok, cart, ["Which league is Varia in?"], batch_size=1)
    assert lf["s_key"].shape == (1,) and np.isfinite(lf["s_key"]).all()
    assert lf["rel_write_max"].shape == (1,) and lf["rel_write_max"][0] > 0.0
    for (li, pr), w_orig in w_snap.items():
        w_now = getattr(model.model.layers[li].mlp, pr).weight.detach().cpu()
        assert torch.max(torch.abs(w_now - w_orig)).item() == 0.0
