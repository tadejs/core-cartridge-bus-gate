"""Unit tests for Battery A (ccbg/library.py) and Battery B (ccbg/splice.py) + extensions."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import (
    AtomicFact,
    MCQItem,
    audit_zero_overlap,
    build_all_benchmarks,
    build_cot_bus_comp_items,
    build_cot_bus_prompt,
    build_partial_world_facts,
)
from ccbg.hooks import scale_sublayers
from ccbg.library import (
    ALL_BOOK_NAMES,
    QA_BOOK_NAMES,
    CircuitLibrary,
    ForwardOnlyModelWrapper,
    ModelAtlas,
    _collect_batched_interior_activations,
    attribute_prompt_circuits,
    build_circuit_library,
    build_diag_items,
    build_model_atlas,
    compute_backbone_sufficiency,
    compute_random_matched_filter_attribution,
    diagnose_model_lesion,
)
from ccbg.operators import (
    DBCartridge,
    EpistemicSensor,
    abstain_or_answer,
    build_value_masked_kl_mlp_db,
    snapshot_mlp_down_weights,
    snapshot_mlp_weights,
)
from ccbg.splice import (
    Axis1Gate,
    Axis2Gate,
    CoreOutputCache,
    PlattCalibrator,
    SplicedModel,
    build_spliced_model,
    cache_core_outputs,
    calibrate_g_top1_floor_on_cal,
    compute_masked_margin_and_entropy,
    compute_splice_features,
    fit_axis1_gate,
    get_special_token_ids,
    parse_compositional_prompt,
    query_with_uncertainty,
)


# ---------------------------------------------------------------------------
# Lightweight Toy CausalLM + Tokenizer for fast CPU unit tests
# ---------------------------------------------------------------------------

class _ToyTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self._word_to_id: Dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self._id_to_word: Dict[int, str] = {0: "<pad>", 1: "<eos>"}
        self.chat_template = "dummy"

    def _tok_id(self, word: str) -> int:
        if word not in self._word_to_id:
            # Deterministic hash into [2, vocab_size - 1]
            idx = 2 + (abs(hash(word)) % (self.vocab_size - 2))
            self._word_to_id[word] = idx
            if idx not in self._id_to_word:
                self._id_to_word[idx] = word
        return self._word_to_id[word]

    def encode(self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None) -> Any:
        toks = [self._tok_id(w) for w in text.strip().split()] or [2]
        if add_special_tokens:
            toks = [1] + toks
        if return_tensors == "pt":
            return torch.tensor([toks], dtype=torch.long)
        return toks

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        words = []
        for tid in ids:
            if skip_special_tokens and tid in (0, 1):
                continue
            words.append(self._id_to_word.get(int(tid), f"t{tid}"))
        return " ".join(words)

    def apply_chat_template(self, msgs: List[Dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        return " ".join(m["content"] for m in msgs)


class _ToyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        # Causal mean-pool mixture so position matters and attention affects output
        b, t, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = (q @ k.transpose(-1, -2)) / np.sqrt(x.shape[-1])
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, -1e9)
        w = torch.softmax(scores, dim=-1)
        return self.o_proj(w @ v)


class _ToyMLP(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyBlock(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn = _ToyAttn(d)
        self.mlp = _ToyMLP(d, d_ff)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.self_attn(x, attention_mask=attention_mask)
        x = x + self.mlp(x)
        return x


class _ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, n_layers: int = 6, d: int = 16, d_ff: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d)
        self.model.layers = nn.ModuleList([_ToyBlock(d, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.config = type(
            "Cfg", (),
            {
                "_name_or_path": "toy-lm",
                "hidden_size": d,
                "intermediate_size": d_ff,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "vocab_size": vocab_size,
            },
        )()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, attention_mask=attention_mask)
        logits = self.lm_head(x)
        return type("Out", (), {"logits": logits})()

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **kwargs: Any) -> torch.Tensor:
        cur = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(cur).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=-1)
        return cur


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_extended_zero_overlap_and_prefix3_audit() -> None:
    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)

    assert len(bench["OOD_SYNTH"]["entities"]) == 12
    assert len(bench["OOD_SYNTH"]["atomic_eval"]) == 24
    assert len(bench["OOD_SYNTH"]["comp_eval"]) == 24
    assert len(bench["CAL_NULL"]["entities"]) == 8
    assert len(bench["CAL_NULL"]["template_anchors"]) == 32
    assert len(bench["CAL_NULL"]["f_nonce_cal"]) == 24
    assert len(bench["F_nonce_cal"]) == 24

    disj = audit["synth_disjointness"]
    assert disj["all_clean"] is True
    assert disj["w_vs_ood"] == []
    assert disj["w_vs_cal_null"] == []
    assert disj["ood_vs_cal_null"] == []
    assert disj["w_vs_ood_prefix3"] == []
    assert disj["w_vs_cal_null_prefix3"] == []
    assert disj["ood_vs_cal_null_prefix3"] == []
    assert disj["w_vs_f_nonce_cal_relations"] == []


def test_cot_bus_and_partial_world_builders() -> None:
    bench = build_all_benchmarks()
    p1 = build_partial_world_facts(bench, world="A", entity_indices=range(6))
    p2 = build_partial_world_facts(bench, world="A", entity_indices=range(6, 12))
    assert len(p1["facts"]) == 12
    assert len(p1["atomic_eval"]) == 12
    assert len(p1["comp_eval"]) == 12
    assert set(p1["entities"]).isdisjoint(set(p2["entities"]))

    cot_gold = build_cot_bus_comp_items(bench["W_synth"]["A"], include_gold_fact=True)
    assert len(cot_gold) == 24
    assert "so it uses" in cot_gold[0].prompt
    assert "so it forges" in cot_gold[1].prompt
    assert "is a city in the" in cot_gold[0].prompt
    assert build_cot_bus_prompt("Varia", "league", "Boreal").endswith("so it uses")


def test_library_atlas_roundtrip_and_sign_convention(tmp_path: Path) -> None:
    torch.manual_seed(0)
    bench = build_all_benchmarks()
    # Small slice of bench for fast unit testing
    mini_bench = {
        "F_cal": bench["F_cal"][:3] + bench["F_cal"][12:15] + bench["F_cal"][24:27],
        "F_eval": bench["F_eval"][:3] + bench["F_eval"][12:15] + bench["F_eval"][24:27],
        "R_cal": (
            [it for it in bench["R_cal"] if it.subtype == "arithmetic"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "syllogism"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "ordering"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "boolean"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "sequence"][:2]
        ),
        "C_conf_cal": bench["C_conf_cal"][:4],
        "L_cal": bench["L_cal"][:4],
    }
    model = _ToyCausalLM(vocab_size=128, n_layers=6, d=16, d_ff=32)
    tok = _ToyTokenizer(vocab_size=128)

    atlas = build_model_atlas(model, tok, mini_bench, split="cal")
    lib = build_circuit_library(model, tok, mini_bench, edit_layers=[2, 3, 4], knockout_frac=0.10, split="cal")

    assert lib.book_names == ALL_BOOK_NAMES
    assert "R_seq" in lib.books
    assert lib.removal_margin.shape == (12, 10)  # 10 books + random + L_only
    assert lib.jaccard_raw.shape == (10, 10)
    assert lib.jaccard_spec.shape == (10, 10)

    # Save/Load round-trip
    atlas_path = atlas.save(tmp_path / "atlas.json")
    lib_path = lib.save(tmp_path / "library.json")
    atlas2 = ModelAtlas.load(atlas_path)
    lib2 = CircuitLibrary.load(lib_path)

    assert np.allclose(atlas.baseline_gain_mlp, atlas2.baseline_gain_mlp)
    assert np.allclose(atlas.baseline_gain_attn, atlas2.baseline_gain_attn)
    assert lib2.book_names == lib.book_names
    assert np.allclose(lib2.removal_margin, lib.removal_margin)
    assert np.allclose(lib2.jaccard_spec, lib.jaccard_spec)
    assert np.array_equal(lib2.books["R_seq"].spec_mask[2], lib.books["R_seq"].spec_mask[2])

    # Positive-is-damage sign convention check:
    # When L perplexity increases after knockout, removal_margin[:, L_col] must be > 0
    l_col = lib.book_names.index("L")
    l_row = lib.row_names.index("L")
    assert np.isclose(lib.removal_margin[l_row, l_col], np.log1p(lib.removal_acc[l_row, l_col]), atol=1e-4)

    # Blind prompt attribution (zero probes!)
    attr = attribute_prompt_circuits(model, tok, lib2, [it.prompt for it in mini_bench["F_eval"][:3]])
    assert attr["A_act"].shape == (3, 10)
    assert attr["A_causal"].shape == (3, 10)
    assert attr["A_causal_random"].shape == (3,)

    # ForwardOnlyWrapper must forbid .parameters() / .state_dict() / .model
    fw = ForwardOnlyModelWrapper(model)
    with pytest.raises(PermissionError):
        fw.parameters()
    with pytest.raises(PermissionError):
        fw.state_dict()
    with pytest.raises(PermissionError):
        _ = fw.model

    diag_items = build_diag_items(mini_bench, split="cal")
    diag_healthy = diagnose_model_lesion(fw, tok, atlas2, lib2, diag_items)
    assert diag_healthy["is_lesioned"] is False


def test_metadata_free_s_key_invariance_and_spliced_restoration() -> None:
    torch.manual_seed(1)
    model = _ToyCausalLM(vocab_size=128, n_layers=6, d=16, d_ff=32)
    tok = _ToyTokenizer(vocab_size=128)
    bench = build_all_benchmarks()
    facts = bench["W_synth"]["A"]["facts"][:3]

    # Include >48 token anchor to exercise tail-preserving truncation fix
    long_anchor = " ".join([f"w{i}" for i in range(60)])
    cart = build_value_masked_kl_mlp_db(
        model, tok, facts, db_layers=[2, 3],
        anchor_texts=[long_anchor] + bench["L_cal"][:2],
        null_anchor_texts=bench["CAL_NULL"]["template_anchors"][:4],
        null_act_weight=0.05,
        include_qa_paraphrases=True,
        anchors_per_step=4,
        rank=4, epochs=2, lr=1e-3,
    )
    assert "K_train" in cart.metadata and "a_anchor_mean" in cart.metadata
    assert cart.metadata["arch"] == "gate_up_down"
    assert cart.metadata["key_space"] == "mlp_u"
    assert set(cart.proj_deltas[2].keys()) == {"gate_proj", "up_proj", "down_proj"}
    assert cart.metadata["K_train"][2].shape == (16, len(facts))
    assert cart.metadata["a_anchor_mean"][2].shape == (16,)

    prompts = ["Question: Which league is Varia in?\nAnswer:", "Question: Which league is Zelvar in?\nAnswer:"]
    cache = cache_core_outputs(model, tok, prompts, axis1_layers=(1, 3, 4))
    feats1 = compute_splice_features(model, tok, cart, prompts, cache, attach_cartridge=True)

    # Metadata-free s_key invariance: stripping non-tensor metadata & renaming cartridge leaves s_key identical
    cart_stripped = DBCartridge(
        name="renamed_opaque",
        method="opaque",
        layers=list(cart.layers),
        deltas={k: v.clone() for k, v in cart.deltas.items()},
        proj_deltas={k: {pr: v.clone() for pr, v in pmap.items()} for k, pmap in cart.proj_deltas.items()},
        metadata={"K_train": cart.metadata["K_train"], "a_anchor_mean": cart.metadata["a_anchor_mean"]},
    )
    feats2 = compute_splice_features(model, tok, cart_stripped, prompts, cache, attach_cartridge=True)
    assert np.allclose(feats1["s_key"], feats2["s_key"], atol=1e-6)
    assert np.all(feats1["s_key"] >= 0.0)

    # Exact weight restoration check (<= 1e-6) across all 3 MLP projections
    snap = snapshot_mlp_weights(model)
    ax1 = Axis1Gate(layers=[1, 3, 4], scaler=StandardScaler().fit(np.random.randn(6, 3 * 32)), clf=LogisticRegression().fit(np.random.randn(6, 3 * 32), [0, 0, 0, 1, 1, 1]))
    sc_2a = StandardScaler().fit([[0, 0, 0], [5, 4, 3]])
    clf_2a = LogisticRegression().fit(sc_2a.transform([[0, 0, 0], [5, 4, 3]]), [0, 1])
    sc_2b = StandardScaler().fit([[0.2, -4.5], [5.0, -0.3]])
    clf_2b = LogisticRegression().fit(sc_2b.transform([[0.2, -4.5], [5.0, -0.3]]), [0, 1])
    ax2 = Axis2Gate(scaler_2a=sc_2a, clf_2a=clf_2a, scaler_2b=sc_2b, clf_2b=clf_2b)
    spliced = SplicedModel(core_model=model, cartridge=cart, axis1_gate=ax1, axis2_gate=ax2, platt_calibrator=PlattCalibrator(1.0, 0.0))

    with spliced.attached(scale=1.0):
        _ = model(input_ids=torch.tensor([[1, 5, 6]]))
    for li, pmap in snap.items():
        for pr, w_orig in pmap.items():
            diff = torch.max(torch.abs(getattr(model.model.layers[li].mlp, pr).weight - w_orig)).item()
            assert diff == 0.0

    # Check query_with_uncertainty + abstain_or_answer chat template support
    res_q = query_with_uncertainty(spliced, tok, prompts[0], cot_bus=False)
    assert "q_DB" in res_q and "c_DB" in res_q and "U" in res_q
    sensor = EpistemicSensor(layers=[1, 3], scaler=StandardScaler().fit(np.random.randn(6, 32)), clf=LogisticRegression().fit(np.random.randn(6, 32), [0, 0, 0, 1, 1, 1]))
    ab = abstain_or_answer(model, tok, prompts[0], sensor, threshold=1.1, max_new_tokens=3, use_chat_template=True)
    assert ab["abstained"] is False


def test_conjunctive_gate2a_2b_rejects_old_world_and_ood_synth() -> None:
    # Fit calibrated Gate 2A & 2B on crisp synthetic IN_DB vs CAL_NULL/OLD_WORLD regimes
    rng = np.random.default_rng(42)
    n = 30
    # IN_DB: high g_top1, high delta_kl, high s_key, high vocab_margin, low H_out
    in_2a = np.column_stack([rng.normal(5.0, 0.5, n), rng.normal(4.0, 0.5, n), rng.normal(3.0, 0.4, n)])
    in_2b = np.column_stack([rng.normal(5.0, 0.5, n), -rng.normal(0.3, 0.1, n)])
    # NULL / OLD_WORLD mix for 2A: near-zero g_top1, delta_kl, s_key
    neg_2a = np.column_stack([rng.normal(0.0, 0.2, n), rng.normal(0.05, 0.05, n), rng.normal(0.05, 0.05, n)])
    # NULL / OOD mix for 2B: low vocab_margin, high H_out
    neg_2b = np.column_stack([rng.normal(0.3, 0.2, n), -rng.normal(4.5, 0.4, n)])

    sc_2a = StandardScaler()
    clf_2a = LogisticRegression(alpha=1.0).fit(sc_2a.fit_transform(np.vstack([in_2a, neg_2a])), [1] * n + [0] * n)
    sc_2b = StandardScaler()
    clf_2b = LogisticRegression(alpha=1.0).fit(sc_2b.fit_transform(np.vstack([in_2b, neg_2b])), [1] * n + [0] * n)
    gate = Axis2Gate(scaler_2a=sc_2a, clf_2a=clf_2a, scaler_2b=sc_2b, clf_2b=clf_2b)

    # Simulated OLD_WORLD: (g_top1=0, delta_kl=0, s_key=0, vocab_margin=10, H_out=0.2)
    # Simulated OOD_SYNTH: (g_top1=0.05, delta_kl=0.05, s_key=0.05, vocab_margin=0.2, H_out=4.5)
    # Simulated IN_DB:     (g_top1=5.0, delta_kl=4.0, s_key=3.0, vocab_margin=5.0, H_out=0.3)
    g2a, g2b, c_db = gate.predict_components(
        g_top1=np.array([0.0, 0.05, 5.0]),
        delta_kl=np.array([0.0, 0.05, 4.0]),
        s_key=np.array([0.0, 0.05, 3.0]),
        vocab_margin=np.array([10.0, 0.2, 5.0]),
        H_out=np.array([0.2, 4.5, 0.3]),
    )
    # OLD_WORLD: Gate2B is high (~1.0), but Gate2A kills it -> c_DB < 0.1
    assert g2b[0] > 0.9 and g2a[0] < 0.1 and c_db[0] < 0.1
    # OOD_SYNTH: Gate2B is low -> c_DB < 0.1
    assert g2b[1] < 0.1 and c_db[1] < 0.1
    # IN_DB: both gates pass -> c_DB > 0.9
    assert g2a[2] > 0.9 and g2b[2] > 0.9 and c_db[2] > 0.9


def test_v3_three_way_template_split_and_pools_5_6() -> None:
    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)

    # 1. Strict 3-way template split + 48 unseen IN_DB eval queries
    tmpl = audit["template_split_disjointness"]
    assert tmpl["all_clean"] is True
    assert tmpl["train_vs_cal"] == []
    assert tmpl["train_vs_eval"] == []
    assert tmpl["cal_vs_eval"] == []
    assert tmpl["eval_in_cal_null_anchors"] == []
    assert tmpl["eval_in_train_sentences"] == []
    assert tmpl["n_in_db_unseen_eval"] == 48

    for wn in ("A", "B"):
        assert len(bench["W_synth"][wn]["atomic_eval_unseen"]) == 48
        assert len(bench["W_synth"][wn]["cal_qa_items"]) == 48
        for f in bench["W_synth"][wn]["facts"]:
            s_tr = set(f.train_qa_prompts)
            s_ca = set(f.cal_qa_prompts)
            s_ev = set(f.eval_qa_prompts)
            assert len(s_tr) == 3 and len(s_ca) == 2 and len(s_ev) == 2
            assert s_tr.isdisjoint(s_ca)
            assert s_tr.isdisjoint(s_ev)
            assert s_ca.isdisjoint(s_ev)
            assert f.eval_prompt in s_ev
            assert f.eval_prompt not in s_tr
    assert len(bench["OOD_SYNTH"]["atomic_eval_unseen"]) == 48

    # 2. Pool 5: KNOWN_ENT_UNSTORED_REL (24 items, relation AFTER entity) + CAL neg anchors (36 items)
    p5 = bench["KNOWN_ENT_UNSTORED_REL"]
    assert len(p5) == 24
    assert {it.subtype for it in p5} == {"export", "mayor"}
    for it in p5:
        ent = it.entities[0]
        assert it.prompt.lower().index(ent.lower()) < it.prompt.lower().index(it.subtype.lower())

    p5_anchors = bench["KNOWN_ENT_CAL_NEG_ANCHORS"]
    assert len(p5_anchors) == 36
    assert p5_anchors == bench["CAL_NULL"]["known_ent_unstored_rel_anchors"]
    for anc in p5_anchors:
        low = anc.lower()
        assert any(rel in low for rel in ("founder", "river", "motto"))
        assert "export" not in low and "mayor" not in low

    p1 = build_partial_world_facts(bench, world="A", entity_indices=range(6))
    assert len(p1["atomic_eval_unseen"]) == 24
    assert len(p1["other_atomic_eval_unseen"]) == 24
    assert len(p1["known_ent_cal_neg_anchors"]) == 18
    assert len(p1["known_ent_unstored_rel_eval"]) == 12

    # 3. Pool 6: ADVERSARIAL_FORMAT_SWAP (16 short Wh- R + 16 verbose 2-sentence Y/N OOD/OLD)
    p6 = bench["ADVERSARIAL_FORMAT_SWAP"]
    assert len(p6["PURE_R_SHORT_WH"]) == 16
    assert len(p6["OOD_VERBOSE_YN"]) == 16
    assert len(p6["all"]) == 32
    for it in p6["OOD_VERBOSE_YN"]:
        assert "Reply yes or no." in it.prompt
        # Must have at least 2 sentences before Answer:
        body = it.prompt.split("Question:", 1)[1].split("\nAnswer:", 1)[0]
        assert body.count(".") >= 2 and "?" in body

    # 4. OLD_WORLD_COMPLETION (24 low-entropy direct completions)
    old_comp = bench["OLD_WORLD_COMPLETION"]
    assert len(old_comp) == 24
    assert all("Question:" not in it.prompt and it.prompt.endswith(" is") for it in old_comp)

    # 5. Format-balanced CAL for Axis1Gate
    ax1_cal = bench["AXIS1_FORMAT_BALANCED_CAL"]
    assert len(ax1_cal["pos_verbose_yn"]) == 24
    assert len(ax1_cal["pos_completions"]) == 12
    assert len(ax1_cal["neg_short_wh"]) == 24
    assert len(ax1_cal["neg_completions"]) == 12
    assert len(ax1_cal["positive"]) == 36
    assert len(ax1_cal["negative"]) == 36
    assert audit["v3_pools_audit"]["all_clean"] is True

    # 6. Negative test: leaking an eval template into train_qa_prompts or CAL_NULL must fail audit_zero_overlap()
    bad_bench = build_all_benchmarks()
    f0 = bad_bench["W_synth"]["A"]["facts"][0]
    bad_bench["W_synth"]["A"]["facts"][0] = AtomicFact(
        entity=f0.entity, relation=f0.relation, value=f0.value, world=f0.world,
        paraphrases=f0.paraphrases, eval_prompt=f0.eval_prompt, distractors=f0.distractors,
        train_qa_prompts=f0.train_qa_prompts + (f0.eval_qa_prompts[0],),
        cal_qa_prompts=f0.cal_qa_prompts, eval_qa_prompts=f0.eval_qa_prompts,
    )
    with pytest.raises(AssertionError, match="train_vs_eval"):
        audit_zero_overlap(bad_bench)

    bad_bench2 = build_all_benchmarks()
    bad_bench2["CAL_NULL"]["template_anchors"].append(
        bad_bench2["W_synth"]["A"]["facts"][0].eval_qa_prompts[0]
    )
    with pytest.raises(AssertionError, match="eval_in_cal_null_anchors"):
        audit_zero_overlap(bad_bench2)


def _build_mini_bench(bench: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "F_cal": bench["F_cal"][:3] + bench["F_cal"][12:15] + bench["F_cal"][24:27],
        "F_eval": bench["F_eval"][:3] + bench["F_eval"][12:15] + bench["F_eval"][24:27],
        "R_cal": (
            [it for it in bench["R_cal"] if it.subtype == "arithmetic"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "syllogism"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "ordering"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "boolean"][:2]
            + [it for it in bench["R_cal"] if it.subtype == "sequence"][:2]
        ),
        "R_eval": (
            [it for it in bench["R_eval"] if it.subtype == "arithmetic"][:2]
            + [it for it in bench["R_eval"] if it.subtype == "syllogism"][:2]
            + [it for it in bench["R_eval"] if it.subtype == "ordering"][:2]
            + [it for it in bench["R_eval"] if it.subtype == "boolean"][:2]
            + [it for it in bench["R_eval"] if it.subtype == "sequence"][:2]
        ),
        "C_conf_cal": bench["C_conf_cal"][:4],
        "C_conf_eval": bench["C_conf_eval"][:4],
        "L_cal": bench["L_cal"][:4],
        "L_eval": bench["L_eval"][:4],
    }


def test_exp06_v2_battery_a_fixes_and_portability(tmp_path: Path) -> None:
    """Verify all Battery A v2 audit fixes in ccbg/library.py & scripts/run_exp06_v2_circuit_library_atlas.py."""
    import subprocess
    from scipy.stats import spearmanr

    torch.manual_seed(7)
    bench = build_all_benchmarks()
    mini_bench = _build_mini_bench(bench)
    model = _ToyCausalLM(vocab_size=128, n_layers=6, d=16, d_ff=32)
    tok = _ToyTokenizer(vocab_size=128)
    edit_layers = [2, 3, 4]

    # 1. Bug 1 fix: 'L' interior prose tokens (excludes BOS & trailing period token)
    prose_a = ["The calm river winds across the valley floor toward the sea .", "Bright lanterns glow softly along the stone harbor wall ."]
    prose_b = ["The calm river winds across the valley floor toward the sea !", "Bright lanterns glow softly along the stone harbor wall ?"]
    int_a = _collect_batched_interior_activations(model, tok, prose_a, layers=edit_layers, skip_start=2, skip_end=1)
    int_b = _collect_batched_interior_activations(model, tok, prose_b, layers=edit_layers, skip_start=2, skip_end=1)
    expected_toks = sum(max(1, len(tok.encode(p, add_special_tokens=True)) - 3) for p in prose_a)
    assert int_a["interior_toks"][2].shape == (expected_toks, 32)
    assert expected_toks > len(prose_a)
    assert int_a["mid_prompt"][2].shape == (len(prose_a), 32)
    # Trailing punctuation change must NOT affect interior prose token activations (causal invariance)
    assert np.allclose(int_a["interior_toks"][2], int_b["interior_toks"][2], atol=1e-6)

    # 2. Bug 2 fix: 'L_only' uses books["L"].raw_mask != books["L"].spec_mask
    atlas = build_model_atlas(model, tok, mini_bench, split="cal")
    lib_pb = build_circuit_library(
        model, tok, mini_bench, edit_layers=edit_layers, knockout_frac=0.15,
        split="cal", scoring_mode="pullback", attn_head_cconf=False,
    )
    lib_ap = build_circuit_library(
        model, tok, mini_bench, edit_layers=edit_layers, knockout_frac=0.15,
        split="cal", scoring_mode="attr_patch", attn_head_cconf=True,
    )
    assert any(
        not np.array_equal(lib_pb.books["L"].raw_mask[li], lib_pb.books["L"].spec_mask[li])
        for li in edit_layers
    ), "L raw_mask and spec_mask must differ"
    idx_l = lib_pb.row_names.index("L")
    idx_l_only = lib_pb.row_names.index("L_only")
    assert not np.allclose(lib_pb.removal_margin[idx_l], lib_pb.removal_margin[idx_l_only], atol=1e-7)
    assert lib_ap.books["C_conf"].attn_head_mask is not None
    # Verify attn_head_mask + baseline_h_in survive save/load round-trip
    atlas_reloaded = ModelAtlas.load(atlas.save(tmp_path / "atlas_v2.json"))
    lib_ap_reloaded = CircuitLibrary.load(lib_ap.save(tmp_path / "lib_ap_v2.json"))
    assert atlas_reloaded.baseline_h_in is not None
    assert atlas_reloaded.baseline_h_in.shape == (len(atlas.probe_prompts), 6, 16)
    assert np.allclose(atlas.baseline_h_in, atlas_reloaded.baseline_h_in)
    assert lib_ap_reloaded.books["C_conf"].attn_head_mask is not None
    for li in edit_layers:
        assert np.array_equal(
            lib_ap.books["C_conf"].attn_head_mask[li],
            lib_ap_reloaded.books["C_conf"].attn_head_mask[li],
        )

    # 3. Bug 3 fix: Non-tautological Healthy Null without oracle EVAL baseline margins
    eval_diag = build_diag_items(mini_bench, split="eval")
    cal_diag = build_diag_items(mini_bench, split="cal")
    assert "tau_gain_drop" in atlas.healthy_cal_stats and "tau_behav_drop" in atlas.healthy_cal_stats
    diag_eval_null = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib_pb, eval_diag)
    # Without EVAL oracle baseline, delta_norm_vec compares EVAL obs_margins vs CAL library.baseline_margins
    expected_f_cap_delta = (
        (lib_pb.baseline_margins["F_capital"] - diag_eval_null["obs_margins"]["F_capital"])
        / max(lib_pb.baseline_margins["F_capital"], 1.5)
    )
    assert np.isclose(diag_eval_null["delta_norm_vec"][0], expected_f_cap_delta, atol=1e-3)
    assert diag_eval_null["max_gain_drop"] < 1e-4

    # 4. Random-10% mask matched-filter control + Spearman(A^act, A^causal)
    eval_prompts: List[str] = []
    eval_true_books: List[str] = []
    for bname in ALL_BOOK_NAMES:
        items = eval_diag[bname]
        ps = list(items) if bname == "L" else [it.prompt for it in items]
        eval_prompts.extend(ps)
        eval_true_books.extend([bname] * len(ps))

    rand_mf = compute_random_matched_filter_attribution(
        model, tok, lib_pb, eval_prompts, eval_true_books, seeds=(0, 1, 2),
    )
    assert len(rand_mf["per_seed"]) == 3
    for k in ("mean_acc_10", "mean_m5_10", "mean_acc_9qa", "mean_m5_9qa"):
        assert 0.0 <= rand_mf[k] <= 1.0

    attr = attribute_prompt_circuits(model, tok, lib_pb, eval_prompts)
    qa_cols = [i for i, b in enumerate(lib_pb.book_names) if b != "L"]
    sp_vals = [
        float(spearmanr(attr["A_act"][i, qa_cols], attr["A_causal"][i, qa_cols]).statistic)
        for i in range(len(eval_prompts))
        if eval_true_books[i] != "L"
    ]
    assert len(sp_vals) > 0 and all(-1.0 - 1e-6 <= v <= 1.0 + 1e-6 for v in sp_vals if not np.isnan(v))

    # 5. Backbone-Conditioned Relative Sufficiency Suff_i(C_i; B, 0.25) + exact weight restoration
    snap = snapshot_mlp_down_weights(model)
    suff = compute_backbone_sufficiency(model, tok, lib_pb, cal_diag, keep_frac=0.25)
    assert suff["keep_frac"] == 0.25
    assert set(suff["per_book"].keys()) == set(QA_BOOK_NAMES)
    assert np.isfinite(suff["mean_suff_rel"])
    for li, w_orig in snap.items():
        assert torch.max(torch.abs(model.model.layers[li].mlp.down_proj.weight - w_orig)).item() == 0.0

    # 6. Simultaneous MLP+Attn ("both") spatial detection & true residual-stream drift baseline
    with scale_sublayers(model, mlp_scales={2: 0.1, 3: 0.1}, attn_scales={2: 0.1, 3: 0.1}):
        diag_both = diagnose_model_lesion(ForwardOnlyModelWrapper(model), tok, atlas, lib_pb, eval_diag)
    assert diag_both["is_lesioned"] is True
    assert diag_both["pred_module"] == "both"
    assert diag_both["pred_layers_gain_drop"] == [2, 3]
    assert len(diag_both["res_drift"]) == 6
    # Pre-lesion residual stream layers 0, 1, 2 input have zero drift; downstream layers 3, 4, 5 drift > 0
    assert diag_both["res_drift"][0] == 0.0
    assert diag_both["res_drift"][1] == 0.0
    assert diag_both["res_drift"][2] == 0.0
    assert diag_both["res_drift"][3] > 0.0 and diag_both["res_drift"][5] > 0.0

    # 7. Multi-machine portability: bfloat16 forward/noise/attr_patch + CLI flags (--dtype, --device)
    model_bf16 = _ToyCausalLM(vocab_size=128, n_layers=6, d=16, d_ff=32).to(dtype=torch.bfloat16)
    atlas_bf16 = build_model_atlas(model_bf16, tok, mini_bench, split="cal")
    assert atlas_bf16.baseline_h_in is not None
    lib_bf16 = build_circuit_library(
        model_bf16, tok, mini_bench, edit_layers=edit_layers, knockout_frac=0.15,
        split="cal", scoring_mode="attr_patch", attn_head_cconf=True,
    )
    assert lib_bf16.removal_margin.shape == (12, 10)

    script_path = ROOT / "scripts" / "run_exp06_v2_circuit_library_atlas.py"
    res_cli = subprocess.run([sys.executable, str(script_path), "--help"], capture_output=True, text=True)
    assert res_cli.returncode == 0
    for flag in ("--dtype", "--device", "--num-threads", "--model", "--tag"):
        assert flag in res_cli.stdout


class _NewlineAndSpecialToyTokenizer(_ToyTokenizer):
    """Toy tokenizer supporting explicit newline stop token and chat special tokens (<|im_end|>, <|endoftext|>)."""

    def __init__(self, vocab_size: int = 128) -> None:
        super().__init__(vocab_size=vocab_size)
        self._word_to_id.update({"\n": 2, "<|im_end|>": 3, "<|endoftext|>": 4})
        self._id_to_word.update({2: "\n", 3: "<|im_end|>", 4: "<|endoftext|>"})
        self.all_special_ids = [0, 1, 3, 4]

    def _tok_id(self, word: str) -> int:
        if word not in self._word_to_id:
            idx = 5 + (abs(hash(word)) % (self.vocab_size - 5))
            self._word_to_id[word] = idx
            if idx not in self._id_to_word:
                self._id_to_word[idx] = word
        return self._word_to_id[word]

    def encode(self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None) -> Any:
        if text == "\n":
            toks = [2]
        else:
            toks = [self._tok_id(w) for w in text.strip().split()] or [5]
        if add_special_tokens:
            toks = [1] + toks
        if return_tensors == "pt":
            return torch.tensor([toks], dtype=torch.long)
        return toks

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if ids == [2] or ids == (2,):
            return "\n"
        words = []
        for tid in ids:
            if skip_special_tokens and tid in (0, 1, 3, 4):
                continue
            words.append(self._id_to_word.get(int(tid), f"t{tid}"))
        return " ".join(words)


def test_v3_eos_masking_and_core_routed_platt() -> None:
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=64)
    sp_ids = get_special_token_ids(tok, vocab_size=64)
    assert set(sp_ids) >= {0, 1, 3, 4}

    # Logits where <|im_end|> (3) and <|endoftext|> (4) dominate with logit 100.0,
    # while top content tokens are id=10 (3.0) and id=11 (2.5)
    logits = torch.zeros(64, dtype=torch.float32)
    logits[0] = 50.0   # pad
    logits[1] = 80.0   # eos
    logits[3] = 100.0  # <|im_end|>
    logits[4] = 95.0   # <|endoftext|>
    logits[10] = 3.0
    logits[11] = 2.5

    margin, h_out, top1 = compute_masked_margin_and_entropy(logits, sp_ids)
    assert top1 == 10
    assert np.isclose(margin, 0.5, atol=1e-5)
    assert h_out > 2.0  # True content entropy (not ~0.0 from <|im_end|> dominance!)

    # Verify M_core EOS-masked margin is used for Core-routed (q_DB < tau_q) Platt p_conf
    torch.manual_seed(11)
    model = _ToyCausalLM(vocab_size=64, n_layers=4, d=12, d_ff=24)
    # Give cartridge a large delta so spliced vocab_margin differs sharply from core_vocab_margin
    cart = DBCartridge(
        name="eos_test_cart", method="mock", layers=[2],
        deltas={2: torch.randn(12, 24) * 3.0},
        metadata={"K_train": {2: torch.randn(24, 2)}, "a_anchor_mean": {2: torch.zeros(24)}},
    )
    prompts = ["Question: Compute 5 + 3.\nAnswer:", "Question: Which league is Varia in?\nAnswer:"]
    cache = cache_core_outputs(model, tok, prompts, axis1_layers=(1, 2))
    assert cache.core_vocab_margin is not None and cache.core_vocab_margin.shape == (2,)

    # Force prompt 0 -> Core-routed (q_DB < 0.5), prompt 1 -> DB-routed (q_DB >= 0.5)
    class _FixedAxis1:
        layers = [1, 2]

        def predict(self, feats: np.ndarray) -> np.ndarray:
            return np.array([0.05, 0.95], dtype=np.float32)

    sc_2a = StandardScaler().fit([[0, 0, 0], [5, 4, 3]])
    clf_2a = LogisticRegression().fit(sc_2a.transform([[0, 0, 0], [5, 4, 3]]), [0, 1])
    sc_2b = StandardScaler().fit([[0.2, -4.5], [5.0, -0.3]])
    clf_2b = LogisticRegression().fit(sc_2b.transform([[0.2, -4.5], [5.0, -0.3]]), [0, 1])
    ax2 = Axis2Gate(scaler_2a=sc_2a, clf_2a=clf_2a, scaler_2b=sc_2b, clf_2b=clf_2b)
    platt = PlattCalibrator(a=1.2, b=-0.3)
    spliced = SplicedModel(
        core_model=model, cartridge=cart, axis1_gate=_FixedAxis1(),  # type: ignore[arg-type]
        axis2_gate=ax2, platt_calibrator=platt,
    )
    sc = spliced.score_prompts(tok, prompts, core_cache=cache)
    expected_p0 = float(platt.predict(np.array([cache.core_vocab_margin[0]]))[0])
    expected_p1 = float(platt.predict(np.array([sc["vocab_margin"][1]]))[0])
    assert np.isclose(sc["eff_vocab_margin"][0], cache.core_vocab_margin[0], atol=1e-5)
    assert np.isclose(sc["eff_vocab_margin"][1], sc["vocab_margin"][1], atol=1e-5)
    assert np.isclose(sc["p_conf"][0], expected_p0, atol=1e-5)
    assert np.isclose(sc["p_conf"][1], expected_p1, atol=1e-5)


def test_v3_stop_token_train_qa_only_g_top1_floor_and_scale0_bare() -> None:
    torch.manual_seed(12)
    model = _ToyCausalLM(vocab_size=128, n_layers=6, d=16, d_ff=32)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=128)
    bench = build_all_benchmarks()
    facts = bench["W_synth"]["A"]["facts"][:4]

    # 1. Stop-token supervision + strict train_qa_prompts training (NEVER eval_prompt)
    cart = build_value_masked_kl_mlp_db(
        model, tok, facts, db_layers=[2, 3],
        anchor_texts=bench["L_cal"][:2],
        null_anchor_texts=bench["CAL_NULL"]["template_anchors"][:4],
        include_qa_paraphrases=True, supervise_stop_token=True,
        anchors_per_step=4, rank=4, epochs=2, lr=1e-3,
    )
    assert cart.metadata["qa_source"] == "train_qa_prompts"
    assert cart.metadata["supervise_stop_token"] is True
    assert cart.metadata["stop_token_ids"] == [2]

    # Refuses to fall back to fact.eval_prompt when train_qa_prompts is empty
    f_no_train = AtomicFact(
        entity="Varia", relation="league", value="Boreal", world="A",
        paraphrases=("The league of Varia is Boreal.",),
        eval_prompt="Question: Which league is Varia in?\nAnswer:",
        distractors=("Austral",), train_qa_prompts=(), cal_qa_prompts=(), eval_qa_prompts=(),
    )
    with pytest.raises(ValueError, match="train_qa_prompts"):
        build_value_masked_kl_mlp_db(
            model, tok, [f_no_train], db_layers=[2], anchor_texts=[], include_qa_paraphrases=True, epochs=1,
        )

    # 2. CAL-calibrated g_top1_floor in Gate 2A
    floor = calibrate_g_top1_floor_on_cal(
        pos_g_top1=np.array([4.0, 5.5, 7.0, 9.0]),
        neg_g_top1=np.array([-0.1, 0.0, 0.4, 1.0]),
    )
    assert 1.0 < floor < 4.0 and np.isclose(floor, 2.5, atol=1e-5)

    # Gate 2A with calibrated floor rejects high-s_key, low-g_top1 (Pool 5 unstored relation)
    X2a_fit = np.vstack([np.tile([0.0, 0.0, 0.0], (10, 1)), np.tile([5.0, 4.0, 3.0], (10, 1))])
    sc_2a = StandardScaler().fit(X2a_fit)
    clf_2a = LogisticRegression().fit(sc_2a.transform(X2a_fit), [0] * 10 + [1] * 10)
    X2b_fit = np.vstack([np.tile([0.2, -4.5], (10, 1)), np.tile([5.0, -0.3], (10, 1))])
    sc_2b = StandardScaler().fit(X2b_fit)
    clf_2b = LogisticRegression().fit(sc_2b.transform(X2b_fit), [0] * 10 + [1] * 10)
    gate_with_floor = Axis2Gate(scaler_2a=sc_2a, clf_2a=clf_2a, scaler_2b=sc_2b, clf_2b=clf_2b, g_top1_floor=floor)
    g2a, _, c_db = gate_with_floor.predict_components(
        g_top1=np.array([0.8, 6.0]),
        delta_kl=np.array([2.0, 5.0]),
        s_key=np.array([4.0, 4.0]),
        vocab_margin=np.array([5.0, 5.0]),
        H_out=np.array([0.3, 0.3]),
    )
    assert g2a[0] <= 0.25 and c_db[0] <= 0.25
    assert g2a[1] > 0.85 and c_db[1] > 0.85

    # 3. Format-balanced Axis1Gate with PCA (min(64, N-1)) + build_spliced_model + real scale=0.0 bare scoring
    mini_bench = {
        "F_cal": bench["F_cal"][:6],
        "F_nonce_cal": bench["F_nonce_cal"][:6],
        "R_cal": bench["R_cal"][:6],
        "C_cons_cal": bench["C_cons_cal"][:6],
        "CAL_NULL": bench["CAL_NULL"],
        "AXIS1_FORMAT_BALANCED_CAL": {
            "positive": bench["AXIS1_FORMAT_BALANCED_CAL"]["positive"][:6],
            "negative": bench["AXIS1_FORMAT_BALANCED_CAL"]["negative"][:6],
        },
    }
    ax1 = fit_axis1_gate(model, tok, mini_bench, axis1_layers=(1, 3, 4), format_balanced=True, use_pca=True, pca_dim=64)
    assert ax1.pca is not None
    # N = 18 pos + 18 neg = 36 -> min(64, 35, 3*2*16=96) = 35
    assert ax1.pca.n_components == 35

    spliced = build_spliced_model(model, tok, cart, mini_bench, facts, axis1_gate=ax1)
    assert spliced.axis2_gate.g_top1_floor is not None

    test_prompts = [facts[0].eval_qa_prompts[0], facts[1].eval_qa_prompts[1]]
    bare_sc = spliced.score_bare(tok, test_prompts)
    # Actual scale=0.0 forward scoring: exact 0.0 g_top1, delta_kl, s_key; c_DB computed by real Axis2Gate (not hardcoded 0.0!)
    assert np.allclose(bare_sc["g_top1"], 0.0, atol=1e-5)
    assert np.allclose(bare_sc["delta_kl"], 0.0, atol=1e-5)
    assert np.allclose(bare_sc["s_key"], 0.0, atol=1e-6)
    assert np.all(bare_sc["c_DB"] > 0.0) and np.all(bare_sc["c_DB"] < 1.0)


def test_v3_zero_oracle_cot_bus_parser_and_routing() -> None:
    bench = build_all_benchmarks()
    wA = bench["W_synth"]["A"]

    # 1. Parser extracts entity & relation strictly from compositional prompts (zero caller metadata!)
    p_league = parse_compositional_prompt(wA["comp_eval"][0].prompt)
    assert p_league is not None
    assert p_league["entity"] == wA["facts"][0].entity
    assert p_league["relation"] == "league"
    assert p_league["entity"] in p_league["atomic_prompt"]

    p_banner = parse_compositional_prompt(wA["comp_eval"][1].prompt)
    assert p_banner is not None
    assert p_banner["entity"] == wA["facts"][1].entity
    assert p_banner["relation"] == "banner"

    p_ood = parse_compositional_prompt(bench["OOD_SYNTH"]["comp_eval"][0].prompt)
    assert p_ood is not None
    assert p_ood["entity"] == bench["OOD_SYNTH"]["entities"][0]
    assert p_ood["relation"] == "league"

    # Must return None for atomic queries, PURE_R, OLD_WORLD, and in-context C_cons/C_conf!
    assert parse_compositional_prompt(wA["atomic_eval_unseen"][0].prompt) is None
    assert parse_compositional_prompt(bench["R_eval"][0].prompt) is None
    assert parse_compositional_prompt(bench["F_eval"][0].prompt) is None
    assert parse_compositional_prompt(bench["C_cons_eval"][0].prompt) is None
    assert parse_compositional_prompt(bench["C_conf_eval"][0].prompt) is None

    # 2. End-to-end Zero-Oracle query_with_uncertainty(..., cot_bus='auto') with zero caller entity/relation/candidates
    torch.manual_seed(13)
    model = _ToyCausalLM(vocab_size=128, n_layers=4, d=12, d_ff=24)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=128)
    cart = DBCartridge(
        name="zo_cart", method="mock", layers=[2],
        deltas={2: torch.zeros(12, 24)},
        metadata={"K_train": {2: torch.zeros(24, 1)}, "a_anchor_mean": {2: torch.zeros(24)}},
    )

    class _AlwaysAnswerAxis1:
        layers = [1, 2]
        def predict(self, feats: np.ndarray) -> np.ndarray:
            return np.ones((feats.shape[0],), dtype=np.float32) * 0.95

    class _ControllableAxis2:
        def __init__(self, c_val: float) -> None:
            self.c_val = c_val
        def predict_components(self, g_top1, delta_kl, s_key, vocab_margin, H_out):
            n = len(g_top1)
            v = np.full((n,), self.c_val, dtype=np.float32)
            return v, np.ones((n,), dtype=np.float32), v

    # When c_DB high -> executes 2-step Zero-Oracle CoT-BUS automatically!
    sp_ans = SplicedModel(
        core_model=model, cartridge=cart,
        axis1_gate=_AlwaysAnswerAxis1(),  # type: ignore[arg-type]
        axis2_gate=_ControllableAxis2(0.92),  # type: ignore[arg-type]
        platt_calibrator=PlattCalibrator(1.0, 0.0),
    )
    res_in = query_with_uncertainty(sp_ans, tok, wA["comp_eval"][0].prompt, cot_bus="auto", max_new_tokens=4)
    assert res_in["cot_bus_mode"] == "auto_zero_oracle"
    assert res_in["parsed_entity"] == wA["facts"][0].entity
    assert res_in["parsed_relation"] == "league"
    assert res_in["abstained"] is False
    assert "bus_prompt" in res_in and wA["facts"][0].entity in res_in["bus_prompt"]

    # Non-compositional atomic prompt routes automatically to direct_1pass
    res_atom = query_with_uncertainty(sp_ans, tok, wA["atomic_eval_unseen"][0].prompt, cot_bus="auto", max_new_tokens=4)
    assert res_atom["cot_bus_mode"] == "direct_1pass"

    # When c_DB low (e.g. OOD_SYNTH) -> abstains cleanly in Step 1 without hallucinating!
    sp_abst = SplicedModel(
        core_model=model, cartridge=cart,
        axis1_gate=_AlwaysAnswerAxis1(),  # type: ignore[arg-type]
        axis2_gate=_ControllableAxis2(0.05),  # type: ignore[arg-type]
        platt_calibrator=PlattCalibrator(1.0, 0.0),
    )
    res_ood = query_with_uncertainty(sp_abst, tok, bench["OOD_SYNTH"]["comp_eval"][0].prompt, cot_bus="auto", max_new_tokens=4)
    assert res_ood["cot_bus_mode"] == "auto_zero_oracle"
    assert res_ood["abstained"] is True
    assert res_ood["retrieved_fact"] is None
    assert "I don't know" in res_ood["output"]

