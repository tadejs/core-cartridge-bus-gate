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


def test_find_content_span_bos_and_bos_free() -> None:
    from ccbg.bus_controller import _find_content_span
    from ccbg.benchmarks import wrap_qa

    class _SimpleTok:
        def __init__(self, bos_id=None):
            self.bos_id = bos_id
            self.vocab = {}
            self.inv = {}

        def _tid(self, w: str) -> int:
            if w not in self.vocab:
                i = len(self.vocab) + 10
                self.vocab[w] = i
                self.inv[i] = w
            return self.vocab[w]

        def encode(self, text: str, add_special_tokens: bool = True):
            parts = text.replace("\n", " \n ").split(" ")
            ids = [self._tid(p) for p in parts if p]
            if add_special_tokens and self.bos_id is not None:
                ids = [self.bos_id] + ids
            return ids

        def decode(self, ids, skip_special_tokens: bool = False):
            return " ".join(self.inv.get(int(i), "") for i in ids)

    prompt = wrap_qa("Which city is Paris near?")
    for bos in (None, 1):
        t = _SimpleTok(bos_id=bos)
        seq = t.encode(prompt, add_special_tokens=True)
        c0, c1 = _find_content_span(t, prompt, seq)
        assert 0 <= c0 < c1 <= len(seq)
        span_txt = t.decode(seq[c0:c1])
        assert "Question:" not in span_txt
        assert "Answer:" not in span_txt
        assert "Paris" in span_txt


def test_slda_preband_gate_1pass_parity_and_egress_hook() -> None:
    from ccbg.bus_controller import _find_content_span, fit_slda_preband_ingress_gate
    from ccbg.benchmarks import wrap_qa

    torch.manual_seed(13)
    d, d_ff = 16, 32
    model = _MockCausalLM(vocab_size=128, n_layers=6, d=d, d_ff=d_ff)
    tok = _MockTokenizer()
    mid_band = [3, 4]
    pos_p = [
        wrap_qa("In what city was Alpha born?"),
        wrap_qa("Identify the birthplace of Beta."),
        wrap_qa("Which city hosted Gamma's birth?"),
        wrap_qa("What sport does Alpha play?"),
        wrap_qa("Identify the sport of Beta."),
        wrap_qa("Which athletic sport defines Gamma?"),
    ]
    pos_r = ["P19", "P19", "P19", "P641", "P641", "P641"]
    pos_t = [0, 1, 2, 0, 1, 2]
    neg_p = [
        wrap_qa("In what location did Alpha die?"),
        wrap_qa("Identify where Beta passed away."),
        wrap_qa("Which place was Gamma's death?"),
        wrap_qa("Who employs Alpha today?"),
        wrap_qa("Identify the employer of Beta."),
        wrap_qa("Which firm employs Gamma?"),
    ]
    neg_r = ["P20", "P20", "P20", "P108", "P108", "P108"]
    neg_t = [0, 1, 2, 0, 1, 2]

    gate = fit_slda_preband_ingress_gate(
        model, tok, pos_p, pos_r, neg_p, neg_r, mid_band,
        cal_stored_template_ids=pos_t, cal_unstored_template_ids=neg_t,
        pooling="mean_content", lam=0.3, beta=0.5, batch_size=2,
    )
    assert gate.head_type == "slda_margin"
    assert max(gate.layers) < min(mid_band)
    assert gate.size_bytes_fp16 > 0

    test_prompts = [pos_p[0], neg_p[1]]
    lg_prompt, pr_prompt = gate.score_prompts(model, tok, test_prompts, batch_size=2, use_tau=True)

    # Compare 1-pass hidden-tensor hook scoring inside extract_local_egress_features
    cart = DBCartridge(
        name="slda_test",
        method="value_kl_mlp_db",
        layers=mid_band,
        deltas={li: torch.randn(d, d_ff) * 0.01 for li in mid_band},
        metadata={
            "K_train": {li: torch.randn(d_ff, 3) for li in mid_band},
            "a_anchor_mean": {li: torch.zeros(d_ff) for li in mid_band},
        },
    )
    lf = extract_local_egress_features(
        model, tok, cart, test_prompts, batch_size=2, ingress_gate=gate, apply_ingress_scale=True
    )
    assert np.max(np.abs(lf["g_rel_logit"] - lg_prompt)) < 1e-4
    assert np.max(np.abs(lf["g_rel"] - pr_prompt)) < 1e-4


def test_causal_window_and_ema_strict_causality_and_1pass_parity() -> None:
    from ccbg.bus_controller import fit_slda_preband_ingress_gate
    from ccbg.benchmarks import wrap_qa

    torch.manual_seed(17)
    d, d_ff = 16, 32
    model = _MockCausalLM(vocab_size=128, n_layers=6, d=d, d_ff=d_ff)
    tok = _MockTokenizer()
    mid_band = [3, 4]
    pos_p = [
        wrap_qa("In what city was Alpha born?"),
        wrap_qa("Identify the birthplace of Beta."),
        wrap_qa("What sport does Alpha play?"),
        wrap_qa("Identify the sport of Beta."),
    ]
    pos_r = ["P19", "P19", "P641", "P641"]
    pos_t = [0, 1, 0, 1]
    neg_p = [
        wrap_qa("In what location did Alpha die?"),
        wrap_qa("Identify where Beta passed away."),
        wrap_qa("Who employs Alpha today?"),
        wrap_qa("Identify the employer of Beta."),
    ]
    neg_r = ["P20", "P20", "P108", "P108"]
    neg_t = [0, 1, 0, 1]

    cart = DBCartridge(
        name="causal_test",
        method="value_kl_mlp_db",
        layers=mid_band,
        deltas={li: torch.randn(d, d_ff) * 0.01 for li in mid_band},
        metadata={
            "K_train": {li: torch.randn(d_ff, 3) for li in mid_band},
            "a_anchor_mean": {li: torch.zeros(d_ff) for li in mid_band},
        },
    )

    test_prompts = [
        "Some unrelated preamble about weather and poetry before asking: In what city was Alpha born?",
        "Another totally unrelated paragraph about sorting algorithms and databases.",
    ]

    for mode in ("causal_window", "causal_ema"):
        gate = fit_slda_preband_ingress_gate(
            model, tok, pos_p, pos_r, neg_p, neg_r, mid_band,
            cal_stored_template_ids=pos_t, cal_unstored_template_ids=neg_t,
            pooling=mode, causal_window=6, causal_ema_alpha=0.25, batch_size=2,
        )
        assert gate.pooling == mode
        lg_p, pr_p = gate.score_prompts(model, tok, test_prompts, batch_size=2, use_tau=True)
        lf = extract_local_egress_features(
            model, tok, cart, test_prompts, batch_size=2, ingress_gate=gate, apply_ingress_scale=True
        )
        assert np.max(np.abs(lf["g_rel_logit"] - lg_p)) < 1e-4
        assert np.max(np.abs(lf["g_rel"] - pr_p)) < 1e-4

        # Strict causal invariance + per-token locality
        h1 = torch.randn(1, 14, d)
        h2 = h1.clone()
        h2[:, 8:, :] += 5.0  # mutate strictly future tokens > t=7
        lg1, pr1 = gate.score_hidden_tensor(h1, use_tau=True)
        lg2, pr2 = gate.score_hidden_tensor(h2, use_tau=True)
        assert lg1.shape == (1, 14) and pr1.shape == (1, 14)
        assert torch.max(torch.abs(lg1[:, :8] - lg2[:, :8])).item() == 0.0
        assert torch.max(torch.abs(pr1[:, :8] - pr2[:, :8])).item() == 0.0
        # Future tokens MUST diverge from prefix tokens (per-token, not broadcast!)
        assert torch.max(torch.abs(lg1[:, :8] - lg1[:, 8:].mean(dim=1, keepdim=True))).item() > 1e-4


def test_causal_multiscale_strict_causality_and_1pass_parity() -> None:
    from ccbg.bus_controller import fit_slda_preband_ingress_gate
    from ccbg.benchmarks import wrap_qa

    torch.manual_seed(23)
    d, d_ff = 16, 32
    model = _MockCausalLM(vocab_size=128, n_layers=6, d=d, d_ff=d_ff)
    tok = _MockTokenizer()
    mid_band = [3, 4]
    pos_p = [
        wrap_qa("In what city was Alpha born?"),
        wrap_qa("Identify the birthplace of Beta."),
        wrap_qa("What sport does Alpha play?"),
        wrap_qa("Identify the sport of Beta."),
    ]
    pos_r = ["P19", "P19", "P641", "P641"]
    pos_t = [0, 1, 0, 1]
    neg_p = [
        wrap_qa("In what location did Alpha die?"),
        wrap_qa("Identify where Beta passed away."),
        wrap_qa("Who employs Alpha today?"),
        wrap_qa("Identify the employer of Beta."),
    ]
    neg_r = ["P20", "P20", "P108", "P108"]
    neg_t = [0, 1, 0, 1]
    prose_texts = [
        "Sorting algorithms organize items efficiently across arrays and linked lists in computer science.",
        "Modern architecture balances daylight, ventilation, and structural durability across public spaces.",
        "Roasted seasonal vegetables with olive oil and thyme pair cleanly with whole grains.",
        "Climate summaries track seasonal temperature anomalies across multiple decades of observation.",
    ]

    cart = DBCartridge(
        name="causal_ms_test",
        method="value_kl_mlp_db",
        layers=mid_band,
        deltas={li: torch.randn(d, d_ff) * 0.01 for li in mid_band},
        metadata={
            "K_train": {li: torch.randn(d_ff, 3) for li in mid_band},
            "a_anchor_mean": {li: torch.zeros(d_ff) for li in mid_band},
        },
    )
    test_prompts = [
        "Some unrelated preamble about weather and poetry before asking: In what city was Alpha born?",
        "Another totally unrelated paragraph about sorting algorithms and databases.",
    ]

    for prose_arg in (prose_texts, None):
        gate = fit_slda_preband_ingress_gate(
            model, tok, pos_p, pos_r, neg_p, neg_r, mid_band,
            cal_stored_template_ids=pos_t,
            cal_unstored_template_ids=neg_t,
            cal_prose_texts=prose_arg,
            pooling="causal_multiscale",
            causal_windows=(8, 12, 16),
            prose_k=4,
            tau_mode="youden",
            batch_size=2,
        )
        assert gate.head_type == "slda_margin"
        assert gate.pooling == "causal_multiscale"
        assert gate.causal_windows == (8, 12, 16)
        assert max(gate.layers) < min(mid_band)
        assert np.isfinite(gate.tau_g_logit)
        assert gate.slda_neg_cents is not None and len(gate.slda_neg_cents) > 0

        # Check 1-pass parity for BOTH use_tau=False and use_tau=True
        for use_tau in (False, True):
            lg_p, pr_p = gate.score_prompts(model, tok, test_prompts, batch_size=2, use_tau=use_tau)
            for i, p in enumerate(test_prompts):
                ids = tok.encode(p, return_tensors="pt", add_special_tokens=True)
                cap = {}
                def _hk(_m, _i, out):
                    t_h = out[0] if isinstance(out, tuple) else out
                    cap["h"] = t_h.detach()
                h = model.model.layers[gate.layers[0]].register_forward_hook(_hk)
                try:
                    _ = model(input_ids=ids, use_cache=False)
                finally:
                    h.remove()
                lg_t, pr_t = gate.score_hidden_tensor(cap["h"], use_tau=use_tau)
                assert abs(float(lg_t[0, -1].item()) - float(lg_p[i])) < 1e-4
                assert abs(float(pr_t[0, -1].item()) - float(pr_p[i])) < 1e-4

        # Check extract_local_egress_features parity (uses use_tau=True)
        lg_p, pr_p = gate.score_prompts(model, tok, test_prompts, batch_size=2, use_tau=True)
        lf = extract_local_egress_features(
            model, tok, cart, test_prompts, batch_size=2, ingress_gate=gate, apply_ingress_scale=True
        )
        assert np.max(np.abs(lf["g_rel_logit"] - lg_p)) < 1e-4
        assert np.max(np.abs(lf["g_rel"] - pr_p)) < 1e-4

        # Strict causal invariance: modifying token t+1 must change [:, :t+1] by EXACTLY 0.0
        h1 = torch.randn(1, 20, d)
        h2 = h1.clone()
        h2[:, 9:, :] += 7.5
        lg1, pr1 = gate.score_hidden_tensor(h1, use_tau=True)
        lg2, pr2 = gate.score_hidden_tensor(h2, use_tau=True)
        assert lg1.shape == (1, 20) and pr1.shape == (1, 20)
        assert torch.max(torch.abs(lg1[:, :9] - lg2[:, :9])).item() == 0.0
        assert torch.max(torch.abs(pr1[:, :9] - pr2[:, :9])).item() == 0.0


def test_key_match_causal_gate_and_pure_cos_egress_1pass() -> None:
    """Verify KeyMatchCausalGate causality, 1-pass mount_gated_cartridge_1pass, and pure-cos egress."""
    from ccbg.benchmarks import wrap_qa
    from ccbg.bus_controller import (
        fit_key_match_causal_gate,
        fit_local_midband_egress,
        mount_gated_cartridge_1pass,
    )

    torch.manual_seed(31)
    d, d_ff = 16, 32
    model = _MockCausalLM(vocab_size=128, n_layers=6, d=d, d_ff=d_ff)
    tok = _MockTokenizer()
    mid_band = [3, 4]

    # Build gate_up_down cartridge with mlp_u keys
    cart = DBCartridge(
        name="gud_key_gate_test",
        method="value_kl_mlp_db",
        layers=mid_band,
        deltas={li: torch.randn(d, d_ff) * 0.01 for li in mid_band},
        proj_deltas={
            li: {
                "gate_proj": torch.randn(d_ff, d) * 0.01,
                "up_proj": torch.randn(d_ff, d) * 0.01,
                "down_proj": torch.randn(d, d_ff) * 0.01,
            }
            for li in mid_band
        },
        metadata={
            "key_space": "mlp_u",
            "K_train": {li: torch.randn(d, 4) for li in mid_band},
            "a_anchor_mean": {li: torch.zeros(d) for li in mid_band},
        },
    )
    pos_p = [wrap_qa("What city is Alpha in?"), wrap_qa("Where does Beta live?")]
    neg_p = [wrap_qa("Unknown entity Gamma city?"), wrap_qa("Random weather note today.")]

    k_gate = fit_key_match_causal_gate(model, tok, cart, pos_p, neg_p, causal_window=8, gate_temp=12.0, batch_size=2)
    assert k_gate.tap_layer == min(mid_band)
    assert k_gate.key_space == "mlp_u"
    assert np.isfinite(k_gate.tau_key)

    # Strict causality: modifying future tokens leaves earlier causal scores bit-exact (0.0 diff)
    u1 = torch.randn(1, 16, d)
    u2 = u1.clone()
    u2[:, 7:, :] += 5.0
    s1, q1 = k_gate.score_key_tensor(u1, use_tau=True)
    s2, q2 = k_gate.score_key_tensor(u2, use_tau=True)
    assert torch.max(torch.abs(s1[:, :7] - s2[:, :7])).item() == 0.0
    assert torch.max(torch.abs(q1[:, :7] - q2[:, :7])).item() == 0.0

    # 1-pass parity between score_prompts and mount_gated_cartridge_1pass pre-hook
    s_p, q_p = k_gate.score_prompts(model, tok, pos_p, batch_size=2, use_tau=True)
    ids0 = tok.encode(pos_p[0], return_tensors="pt", add_special_tokens=True)
    base_logits = model(input_ids=ids0, use_cache=False).logits.detach()
    with mount_gated_cartridge_1pass(model, cart, ingress_gate=None, key_gate=k_gate) as st:
        gated_logits = model(input_ids=ids0, use_cache=False).logits.detach()
        assert "s_key" in st and "q_key" in st
        assert abs(float(st["s_key"][0, -1].item()) - float(s_p[0])) < 1e-4
        assert abs(float(st["q_key"][0, -1].item()) - float(q_p[0])) < 1e-4
    # Exact 0.0 restore after unmount
    restored_logits = model(input_ids=ids0, use_cache=False).logits.detach()
    assert torch.max(torch.abs(base_logits - restored_logits)).item() == 0.0
    assert torch.max(torch.abs(gated_logits - base_logits)).item() > 0.0

    # extract_local_egress_features returns finite s_key_cos_max & pure-cos egress calibrates tau_c
    lf = extract_local_egress_features(model, tok, cart, pos_p + neg_p, batch_size=2)
    assert "s_key_cos_max" in lf and lf["s_key_cos_max"].shape == (4,)
    assert np.all(np.isfinite(lf["s_key_cos_max"]))
    eg = fit_local_midband_egress(
        model, tok, cart, [], [], [], [],
        use_pure_cos=True, calibrate_tau=True, cal_pos_prompts=pos_p, cal_neg_prompts=neg_p, batch_size=2,
    )
    assert eg.use_pure_cos is True
    assert 0.05 <= eg.tau_c <= 0.95
    p2a, p2b, c_arr = eg.predict_from_features(lf)
    assert p2a.shape == p2b.shape == c_arr.shape == (4,)
    assert np.all(np.isfinite(c_arr))


def test_position_zero_attention_sink_excluded() -> None:
    """Verify pos-0 is excluded from KeyMatchCausalGate, s_key_cos_max, and K_train."""
    from ccbg.benchmarks import AtomicFact
    from ccbg.bus_controller import KeyMatchCausalGate
    from ccbg.operators import (
        _canonical_fact_prompt,
        _find_entity_last_pos,
        build_value_masked_kl_mlp_db,
    )

    torch.manual_seed(41)
    d, d_ff = 16, 32

    # 1. KeyMatchCausalGate ignores exact match planted at token position 0
    k0 = torch.zeros(d, dtype=torch.float32)
    k0[0] = 1.0
    k_gate = KeyMatchCausalGate(
        tap_layer=3,
        key_space="mlp_u",
        K_norm=k0.unsqueeze(1).numpy(),
        a_mean=np.zeros((d,), dtype=np.float32),
        tau_key=0.5,
        gate_temp=15.0,
        causal_window=8,
    )
    u = torch.zeros(1, 12, d, dtype=torch.float32)
    u[:, 0, :] = 100.0 * k0  # huge exact-match sink at pos 0
    u[:, 1:, 1] = 1.0  # orthogonal to k0 for all t >= 1
    s_t, q_t = k_gate.score_key_tensor(u, use_tau=True)
    assert float(s_t[0, 0].item()) == -1.0
    assert float(s_t[0, 1:].max().item()) < 0.95
    assert float(q_t[0, 1:].max().item()) < 0.5

    # Strict causality still holds (0.0 diff on [:7] when [7:] changes)
    u2 = u.clone()
    u2[:, 7:, :] += 5.0
    s2, q2 = k_gate.score_key_tensor(u2, use_tau=True)
    assert torch.max(torch.abs(s_t[:, :7] - s2[:, :7])).item() == 0.0
    assert torch.max(torch.abs(q_t[:, :7] - q2[:, :7])).item() == 0.0

    # 2. extract_local_egress_features excludes position 0 from s_key_cos_max when slen > 1
    model = _MockCausalLM(vocab_size=128, n_layers=6, d=d, d_ff=d_ff)
    tok = _MockTokenizer()
    probe_prompt = "Alpha Beta Gamma Delta"
    probe_ids = tok.encode(probe_prompt, return_tensors="pt", add_special_tokens=True)
    assert probe_ids.shape[1] > 1
    cap: dict[str, torch.Tensor] = {}

    def _cap_u(_m, inp):
        cap["u"] = inp[0].detach().float().clone()

    h_u = model.model.layers[3].mlp.register_forward_pre_hook(_cap_u)
    try:
        _ = model(input_ids=probe_ids, use_cache=False)
    finally:
        h_u.remove()
    u_pos0 = cap["u"][0, 0, :]  # exact pos-0 vector
    cart_sink = DBCartridge(
        name="sink_cos_test",
        method="value_kl_mlp_db",
        layers=[3, 4],
        deltas={3: torch.zeros(d, d_ff), 4: torch.zeros(d, d_ff)},
        proj_deltas={
            li: {
                "gate_proj": torch.zeros(d_ff, d),
                "up_proj": torch.zeros(d_ff, d),
                "down_proj": torch.zeros(d, d_ff),
            }
            for li in (3, 4)
        },
        metadata={
            "key_space": "mlp_u",
            "K_train": {3: u_pos0.unsqueeze(1), 4: torch.zeros(d, 1)},
            "a_anchor_mean": {3: torch.zeros(d), 4: torch.zeros(d)},
        },
    )
    lf = extract_local_egress_features(model, tok, cart_sink, [probe_prompt], batch_size=1)
    assert float(lf["s_key_cos_max"][0]) < 0.99

    # 3. build_value_masked_kl_mlp_db prepends "Fact: " when ent_pos == 0 (BOS-free tokenizer)
    class _BosFreeMockTok(_MockTokenizer):
        def __init__(self, vocab_size: int = 128) -> None:
            super().__init__(vocab_size=vocab_size)
            self._i2w = {v: k for k, v in self._w2i.items()}

        def encode(self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None):
            toks = []
            for w in text.split():
                if w not in self._w2i:
                    idx = len(self._w2i)
                    self._w2i[w] = idx
                    self._i2w[idx] = w
                toks.append(self._w2i[w])
            if not toks:
                toks = [1]
            if return_tensors == "pt":
                return torch.tensor([toks], dtype=torch.long)
            return toks

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return " ".join(self._i2w.get(int(i), "<unk>") for i in ids)

    bos_free_tok = _BosFreeMockTok()
    fact = AtomicFact(
        entity="Alpha",
        relation="city",
        value="Paris",
        world="new",
        paraphrases=("Alpha is in Paris",),
        eval_prompt="Name city of Alpha.",
        distractors=("London",),
        train_qa_prompts=("Where is Alpha?",),
        cal_qa_prompts=("Which city is Alpha in?",),
    )
    canon = _canonical_fact_prompt(fact)
    bare_ids = bos_free_tok.encode(canon, add_special_tokens=True)
    assert _find_entity_last_pos(bos_free_tok, bare_ids, fact.entity) == 0
    pref_ids = bos_free_tok.encode(f"Fact: {canon}", add_special_tokens=True)
    pref_pos = _find_entity_last_pos(bos_free_tok, pref_ids, fact.entity)
    assert pref_pos > 0

    seen_canon_seqs: list[list[int]] = []
    orig_forward = model.forward

    def _recording_forward(input_ids: torch.Tensor, attention_mask=None, **kwargs):
        if input_ids.shape[0] == 1 and input_ids.shape[1] in (len(bare_ids), len(pref_ids)):
            seen_canon_seqs.append(input_ids[0].tolist())
        return orig_forward(input_ids, attention_mask=attention_mask, **kwargs)

    # Also verify a_anchor_mean excludes token 0 when seq_len > 1
    model.forward = _recording_forward
    try:
        cart_built = build_value_masked_kl_mlp_db(
            model,
            bos_free_tok,
            [fact],
            db_layers=[3, 4],
            anchor_texts=["Background prose text for anchor mean computation."],
            arch="gate_up_down",
            rank=2,
            epochs=1,
            batch_size=2,
            seed=7,
        )
    finally:
        model.forward = orig_forward

    assert pref_ids in seen_canon_seqs
    assert bare_ids not in seen_canon_seqs
    assert torch.isfinite(cart_built.metadata["K_train"][3][:, 0]).all()
    assert torch.isfinite(cart_built.metadata["a_anchor_mean"][3]).all()
