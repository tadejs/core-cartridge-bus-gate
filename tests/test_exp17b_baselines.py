"""Unit tests for Exp 17b external baselines and 1-pass egress_cos equivalence."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from ccbg.operators import DBCartridge  # noqa: E402
from run_exp17_wikidata_compression import extract_s_key_cos_max  # noqa: E402
from run_exp17b_baselines import (  # noqa: E402
    BM25FactRetriever,
    GenericLoRAPatch,
    _compute_s_key_cos_ood_at_layer,
    _compute_subset_gated_ppl_ratio,
    _right_pad_entity_pos,
    pick_iso_param_rank,
    run_memit_baseline,
    solve_memit_update,
)


def test_bm25_retriever_no_eval_or_value_leakage():
    facts = [
        {
            "entity": "Solaris Archive",
            "relation": "director",
            "value": "UNIQUE_ANSWER_ALPHA",
            "train_qas": ["Question: Who directed Solaris Archive?\nAnswer:"],
            "eval_qas": ["Question: UNIQUE_EVAL_TOKEN Solaris Archive?\nAnswer:"],
        },
        {
            "entity": "Boreal Press",
            "relation": "publisher",
            "value": "UNIQUE_ANSWER_BETA",
            "train_qas": ["Question: Who published Boreal Press?\nAnswer:"],
            "eval_qas": ["Question: UNIQUE_EVAL_OTHER Boreal Press?\nAnswer:"],
        },
    ]
    ret = BM25FactRetriever(facts)
    # Neither eval tokens nor answer values may appear in the BM25 IDF dictionary
    assert "unique_eval_token" not in ret.idf
    assert "unique_answer_alpha" not in ret.idf
    docs, sc = ret.retrieve("Who is the director of Solaris Archive?", k=1)
    assert docs[0]["entity"] == "Solaris Archive"
    assert sc > 0.0
    assert ret.index_size_kb() > 0.0


class _DummyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)


class _DummyMLP(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _DummyLayer(nn.Module):
    def __init__(self, d: int, h: int) -> None:
        super().__init__()
        self.self_attn = _DummyAttn(d)
        self.mlp = _DummyMLP(d, h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _DummyModel(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 8, h: int = 16, vocab: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_DummyLayer(d, h) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.emb

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False):
        x = self.emb(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return type("Out", (), {"logits": self.lm_head(x)})()


class _DummyTok:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [(ord(c) % 29) + 2 for c in text[:10]] or [2]
        return ([1] + ids) if add_special_tokens else ids


def test_generic_lora_patch_iso_rank_and_exact_restore():
    torch.manual_seed(0)
    model = _DummyModel(n_layers=4, d=8, h=16)
    rk = pick_iso_param_rank(model, [0, 1, 2, 3], ("q_proj", "v_proj"), target_params=256)
    patch = GenericLoRAPatch(model, [0, 1, 2, 3], ("q_proj", "v_proj"), rank=rk, seed=7)
    assert rk >= 1
    assert abs(patch.n_params - 256) <= 64
    with torch.no_grad():
        for p in patch.B.values():
            p.fill_(0.5)
    x = torch.randn(2, 3, 8)
    y0 = model.model.layers[1].self_attn.q_proj(x)
    with patch.parallel_hooks(gamma=1.0):
        y1 = model.model.layers[1].self_attn.q_proj(x)
    with patch.parallel_hooks(gamma=0.0):
        y2 = model.model.layers[1].self_attn.q_proj(x)
    assert float((y1 - y0).abs().max().item()) > 1e-3
    assert float((y2 - y0).abs().max().item()) == 0.0


def test_memit_closed_form_normal_equation():
    torch.manual_seed(42)
    d_in, d_out, n = 12, 8, 5
    R = torch.randn(d_out, n)
    K = torch.randn(d_in, n)
    Z = torch.randn(d_in, 30)
    C0 = Z @ Z.T / 30.0
    lam = 0.25
    dW = solve_memit_update(R, K, C0, lambda_cov=lam)
    lhs = dW @ (C0 + K @ K.T + lam * torch.eye(d_in))
    rhs = R @ K.T
    assert dW.shape == (d_out, d_in)
    assert float((lhs - rhs).abs().max().item()) < 1e-4


def test_first_layer_1pass_egress_cos_matches_unmounted_base():
    torch.manual_seed(3)
    model = _DummyModel(n_layers=4, d=8, h=16)
    tok = _DummyTok()
    layers = [1, 2, 3]
    cart = DBCartridge(
        name="t",
        method="lora",
        layers=layers,
        deltas={li: torch.randn(8, 16) * 10.0 for li in layers},
        metadata={
            "key_space": "mlp_u",
            "K_train": {li: torch.randn(8, 5) for li in layers},
            "a_anchor_mean": {li: torch.randn(8) for li in layers},
        },
    )
    prompts = ["alpha beta", "gamma delta"]
    s_base = extract_s_key_cos_max(model, tok, cart, prompts, egress_cos_mode="first_layer_1pass")
    s_band_base = extract_s_key_cos_max(model, tok, cart, prompts, egress_cos_mode="unmounted_band")
    # Perturb layers >= min(layers) violently via hooks: first_layer_1pass MUST be bit-identical!
    handles = []
    for li in layers:
        dw = cart.deltas[li]
        handles.append(
            model.model.layers[li].mlp.down_proj.register_forward_hook(
                lambda _m, inp, out, _dw=dw: out + torch.nn.functional.linear(inp[0], _dw)
            )
        )
    try:
        s_mounted = extract_s_key_cos_max(model, tok, cart, prompts, egress_cos_mode="first_layer_1pass")
    finally:
        for h in handles:
            h.remove()
    assert float((torch.tensor(s_base) - torch.tensor(s_mounted)).abs().max().item()) == 0.0
    # And perturbing layer 1+ changes unmounted_band (confirming the test actually exercises the tap!)
    handles = [
        model.model.layers[li].mlp.down_proj.register_forward_hook(
            lambda _m, inp, out, _dw=cart.deltas[li]: out + torch.nn.functional.linear(inp[0], _dw)
        )
        for li in layers
    ]
    try:
        s_band_mounted = extract_s_key_cos_max(model, tok, cart, prompts, egress_cos_mode="unmounted_band")
    finally:
        for h in handles:
            h.remove()
    assert float((torch.tensor(s_band_base) - torch.tensor(s_band_mounted)).abs().max().item()) > 1e-3


class _WordTok:
    """Deterministic word tokenizer returning BOS + word IDs so entity spans are unambiguous."""

    def __init__(self) -> None:
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.vocab: dict[str, int] = {"<pad>": 0, "<bos>": 1, "<unk>": 2}

    def _id(self, w: str) -> int:
        if w not in self.vocab:
            self.vocab[w] = min(31, len(self.vocab))
        return self.vocab[w]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        toks = [self._id(w) for w in text.strip().split()] or [2]
        return ([1] + toks) if add_special_tokens else toks

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        rev = {v: k for k, v in self.vocab.items()}
        out = []
        for i in ids:
            if skip_special_tokens and i in (0, 1):
                continue
            out.append(rev.get(i, "x"))
        return " ".join(out)

    def __call__(self, texts: list[str], return_tensors: str = "pt", padding: bool = True, add_special_tokens: bool = True):
        seqs = [self.encode(t, add_special_tokens=add_special_tokens) for t in texts]
        mlen = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), mlen), self.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), mlen), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            mask[i, mlen - len(s) :] = 1
        return {"input_ids": ids, "attention_mask": mask}


def test_right_pad_entity_pos_and_s_key_cos_ood_batch_invariant():
    """Variable-length right-padded batches must extract the entity token, NOT `Answer:` colon."""
    torch.manual_seed(11)
    tok = _WordTok()
    model = _DummyModel(n_layers=4, d=8, h=16, vocab=32)
    short_f = {
        "entity": "Alpha",
        "train_qas": ["Director of Alpha ? Answer:"],
    }
    long_f = {
        "entity": "Beta",
        "train_qas": ["Please tell me who was the film director of Beta right now ? Answer:"],
    }
    short_ids = tok.encode(short_f["train_qas"][0], add_special_tokens=True)
    long_ids = tok.encode(long_f["train_qas"][0], add_special_tokens=True)
    assert len(long_ids) > len(short_ids) + 4

    pos_short = _right_pad_entity_pos(tok, short_f["train_qas"][0], "Alpha", len(short_ids))
    assert tok.decode([short_ids[pos_short]]) == "Alpha"
    assert pos_short < len(short_ids) - 1  # NOT clamped onto Answer:

    # AUROC with batch_size=1 vs batch_size=8 (mixed lengths!) MUST match identically
    in_db = [short_f, long_f]
    eval_ps = ["Director of Alpha ? Answer:", "Director of Beta ? Answer:"]
    ood_ps = ["Director of Gamma ? Answer:", "Director of Delta ? Answer:"]
    au_bs1 = _compute_s_key_cos_ood_at_layer(model, tok, 2, in_db, ood_ps, eval_ps, batch_size=1)
    au_bs8 = _compute_s_key_cos_ood_at_layer(model, tok, 2, in_db, ood_ps, eval_ps, batch_size=8)
    assert abs(au_bs1 - au_bs8) < 1e-6


def test_compute_subset_gated_ppl_ratio_same_subset(monkeypatch):
    import run_exp17b_baselines as b17

    # Simulate wildly different PPL on open vs blocked passages: ratio MUST be 1.0 when edit == base!
    def _fake_ppl(_m, _t, texts):
        return 100.0 if "hard" in texts[0] else 10.0

    monkeypatch.setattr(b17, "evaluate_perplexity", _fake_ppl)
    ratio = _compute_subset_gated_ppl_ratio(
        None, None,
        ["hard passage", "easy passage 1", "easy passage 2"],
        [True, False, False],
        lambda ps: _fake_ppl(None, None, ps),
    )
    assert abs(ratio - 1.0) < 1e-8


def test_run_memit_baseline_invariants(monkeypatch):
    """Verify (a) shared entity pos, (b) residual drops across band, (c) C0 ignores pads, (d) relative clamp, (e) restore_diff=0."""
    import run_exp17b_baselines as b17

    torch.manual_seed(7)
    tok = _WordTok()

    class _CausalDummyLayer(_DummyLayer):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Simple causal mean pool so `delta_z` at `ent_pos` affects subsequent target tokens
            pos = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
            x = x + 0.5 * (x.cumsum(dim=1) / pos)
            return x + self.mlp(x)

    model = _DummyModel(n_layers=4, d=8, h=16, vocab=32)
    model.model.layers = nn.ModuleList([_CausalDummyLayer(8, 16) for _ in range(4)])
    # Give pad token a giant embedding to prove C0 strictly masks it out
    with torch.no_grad():
        model.emb.weight[0].fill_(1000.0)

    # Stub heavy eval helpers so test runs fast on CPU while exercising 100% of run_memit_baseline math
    monkeypatch.setattr(b17, "fit_wikidata_preband_ingress_gate", lambda *a, **kw: None)
    monkeypatch.setattr(
        b17,
        "_eval_edited_model_common",
        lambda m, t, hf, hrf, *a, **kw: {
            "eval_em": 0.5, "eval_em_rel_first": 1.0, "eval_em_ent_first": 0.0,
            "alias_em": 0.0, "prose_ppl_ratio_ungated": 1.0, "prose_ppl_ratio_gated": None,
            "R_ret": 1.0, "old_world_retention": 1.0,
            "max_abs_restore_diff": (
                lambda pre: (
                    hrf().__enter__() and None,
                    float((m(torch.tensor([[1, 2, 3]])).logits - pre).abs().max().item()),
                )[1]
            )(m(torch.tensor([[1, 2, 3]])).logits.clone()),
        },
    )

    in_db = [
        {"entity": "Alpha", "relation": "director", "value": "One", "train_qas": ["Director of Alpha ? Answer:", "Alpha director ? Answer:"], "eval_qas": ["Director of Alpha ? Answer:", "Alpha director ? Answer:"]},
        {"entity": "Beta", "relation": "director", "value": "Two", "train_qas": ["Who directed Beta film today ? Answer:", "Beta director ? Answer:"], "eval_qas": ["Who directed Beta film today ? Answer:", "Beta director ? Answer:"]},
    ]
    bench = {"L_cal": ["neutral short", "neutral much longer calibration text here"], "L_eval": ["eval text"], "R_eval": []}
    snap = {"pool5_queries": [], "wiki_alias_items": []}
    base_cache = {"base_ppl": 1.0, "R_eval_acc": 1.0, "old_world_em": 1.0}

    res1 = run_memit_baseline(
        model, tok, [1, 2], snap, in_db, [], bench,
        base_cache=base_cache, v_steps=5, v_lr=0.1, clamp_norm_factor=4.0, cov_scale=10.0, lambda_cov=1.0,
    )
    # (d) Relative norm clamp respected
    assert res1["z_opt_stats"]["z_delta_norm_ratio_mean"] <= 4.0 + 1e-3
    # (b) Residual recomputed at layer 2 MUST be strictly smaller than initial residual at layer 1
    rn = res1["z_opt_stats"]["residual_norm_before_layer"]
    assert rn["2"] < rn["1"], f"Expected residual drop after layer 1 update, got {rn}"
    # (e) Exact zero-mutation restore
    assert res1["max_abs_restore_diff"] == 0.0
    # (c) Changing pad token embedding must NOT alter MEMIT Frobenius norm (strict amask filtering!)
    with torch.no_grad():
        model.emb.weight[0].fill_(0.0)
    res2 = run_memit_baseline(
        model, tok, [1, 2], snap, in_db, [], bench,
        base_cache=base_cache, v_steps=5, v_lr=0.1, clamp_norm_factor=4.0, cov_scale=10.0, lambda_cov=1.0,
    )
    assert abs(res1["delta_rel_fro_norm"] - res2["delta_rel_fro_norm"]) < 1e-5

