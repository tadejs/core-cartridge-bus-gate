#!/usr/bin/env python3
"""Unit tests for CCBG Experiment 17 (Wikidata dataset, gate_up_down cartridges, bus_controller integration)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.bus_controller import (  # noqa: E402
    PreBandIngressGate,
    extract_local_egress_features,
    fit_local_midband_egress,
)
from ccbg.operators import DBCartridge  # noqa: E402
from scripts.build_wikidata_dataset import (  # noqa: E402
    CAL_FRAMES,
    CAL_NEG_RELATIONS,
    EVAL_FRAMES,
    EXCLUDED_QIDS,
    POOL5_UNSTORED_RELATIONS,
    STORED_RELATIONS,
    TRAIN_FRAMES,
    _select_high_cardinality_in_db,
    audit_template_disjointness,
    audit_wikidata_zero_overlap,
    build_wiki_mixed_bus,
    derange_cf_facts,
    has_substring_overlap,
    is_clean_entity_record,
    is_clean_label,
    is_clean_object_label,
    make_relation_templates,
    normalize_label,
    pick_preferred_alias,
    rel_surface,
)
from scripts.run_exp17_wikidata_compression import (  # noqa: E402
    MODEL_DEPTH_BANDS,
    MLPCartridgePatch,
    _build_null_prompts,
    apply_2stage_gate,
    build_run_schedule,
    compute_batched_kl_anchor_loss,
    compute_kl_anchor_loss,
    compute_nll_bits,
    extract_s_key_cos_max,
    find_entity_token_pos,
    fit_local_midband_egress_cos,
    flatten_facts,
    k_train_compression_eval,
    normalize_answer,
    prompts_hash,
    resolve_depth_bands,
    token_f1,
)


# ---------------------------------------------------------------------------
# Tiny dummy SwiGLU CausalLM & tokenizer for CPU-only integration tests
# ---------------------------------------------------------------------------

class _TinyMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.mlp = _TinyMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _TinyInnerModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_ff: int, n_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_TinyBlock(d_model, d_ff) for _ in range(n_layers)])


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 16, d_ff: int = 32, n_layers: int = 6) -> None:
        super().__init__()
        self.model = _TinyInnerModel(vocab_size, d_model, d_ff, n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.config = SimpleNamespace(
            vocab_size=vocab_size, hidden_size=d_model, intermediate_size=d_ff,
            num_hidden_layers=n_layers, num_attention_heads=2, num_key_value_heads=2,
        )

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
        **kwargs,
    ) -> SimpleNamespace:
        h = self.model.embed(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        return SimpleNamespace(logits=self.lm_head(h))


class _TinyTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2
        self.unk_token_id = 3
        self.all_special_ids = [0, 1, 2, 3]
        self.padding_side = "left"

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs) -> List[int]:
        toks = [4 + (abs(hash(w)) % (self.vocab_size - 4)) for w in text.split()]
        if not toks:
            toks = [4]
        return ([self.bos_token_id] + toks) if add_special_tokens else toks

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return " ".join(f"t{i}" for i in ids if not (skip_special_tokens and i < 4))


def _make_dummy_snapshot(n_in: int = 120, n_cal_null: int = 12, n_ood: int = 12, n_old: int = 6, n_cf: int = 6) -> Dict:
    def _mk_ents(prefix: str, n: int, start_qid: int) -> List[Dict]:
        doms = ["cinema", "literature", "institutions"]
        rel_pairs = {
            "cinema": ("director", "composer"),
            "literature": ("author", "publisher"),
            "institutions": ("headquarters", "founder"),
        }
        out = []
        for i in range(n):
            d = doms[i % 3]
            r1, r2 = rel_pairs[d]
            out.append({
                "qid": f"Q{start_qid + i}",
                "label": f"{prefix}Entity{i}",
                "label_norm": normalize_label(f"{prefix}Entity{i}"),
                "domain": d,
                "sitelinks": 5,
                "aliases": [f"{prefix}Alt{i}"] if i % 2 == 0 else [],
                "facts": [
                    {"relation": r1, "pid": "P1", "value": f"ValA{i}", "value_norm": f"vala{i}", "value_qid": f"Q{9000 + i}"},
                    {"relation": r2, "pid": "P2", "value": f"ValB{i}", "value_norm": f"valb{i}", "value_qid": f"Q{19000 + i}"},
                ],
            })
        return out

    in_db = _mk_ents("InDb", n_in, 100)
    cal_null = _mk_ents("CalNull", n_cal_null, 2000)
    ood = _mk_ents("Ood", n_ood, 3000)
    old = _mk_ents("Old", n_old, 4000)
    cf = derange_cf_facts(_mk_ents("Cf", n_cf, 5000), seed=17)
    mixed = build_wiki_mixed_bus(in_db, ood, n_items=24)
    return {
        "stored_relations": list(STORED_RELATIONS),
        "cal_neg_relations": list(CAL_NEG_RELATIONS),
        "pool5_unstored_relations": list(POOL5_UNSTORED_RELATIONS),
        "in_db_entities": in_db,
        "cal_null_entities": cal_null,
        "ood_entities": ood,
        "old_world_popular": old,
        "cf_entities": cf,
        "wiki_mixed_bus": mixed,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_label_hygiene() -> None:
    assert is_clean_label("Christopher Nolan")
    assert not is_clean_label("Q12345")
    assert not is_clean_label("Avatar (film)")
    assert not is_clean_label("ab")
    assert not is_clean_label("A" * 50)
    assert not is_clean_label("Café Müller")  # non-ASCII rejected
    assert has_substring_overlap("Star Wars", "Star")
    assert not has_substring_overlap("Blade Runner", "Ridley Scott")


def test_template_disjointness_and_identical_grel_frames() -> None:
    audit = audit_template_disjointness()
    assert audit["all_clean"] is True
    assert audit["train_n"] == 2
    assert audit["cal_n"] == 2
    assert audit["eval_n"] == 2
    assert audit["stored_rels"] == 6
    assert audit["cal_neg_rels"] == 8
    assert audit["pool5_rels"] == 6

    # Identical syntactic frames across stored and CAL_NEG relations (Red-Team Check #12)
    t_stored = make_relation_templates("SampleItem", "director")
    t_neg = make_relation_templates("SampleItem", "official_language")
    for key in ("train_qas", "cal_qas", "eval_qas", "grel_extra_fit_qas"):
        for ps, pn in zip(t_stored[key], t_neg[key]):
            assert ps.replace("director", "{REL}") == pn.replace(rel_surface("official_language"), "{REL}")
            assert ps.endswith("\nAnswer:") and pn.endswith("\nAnswer:")


def test_zero_overlap_and_cardinality_audit() -> None:
    snap = _make_dummy_snapshot(n_in=120)
    res = audit_wikidata_zero_overlap(snap, is_snapshot=True, min_unique_vals_per_rel=35)
    assert res["all_clean"] is True
    assert res["n_wiki_mixed_bus"] == 24
    assert all(v >= 35 for v in res["unique_values_per_stored_rel"].values())

    # Inject QID leak -> must raise AssertionError
    bad_q = _make_dummy_snapshot(n_in=120)
    bad_q["ood_entities"][0]["qid"] = bad_q["in_db_entities"][0]["qid"]
    with pytest.raises(AssertionError, match="Overlap"):
        audit_wikidata_zero_overlap(bad_q, is_snapshot=True, min_unique_vals_per_rel=35)

    # Inject label leak (case/punct variation) -> must raise AssertionError
    bad_l = _make_dummy_snapshot(n_in=120)
    bad_l["cal_null_entities"][0]["label"] = bad_l["in_db_entities"][0]["label"].lower() + "!"
    with pytest.raises(AssertionError, match="Overlap"):
        audit_wikidata_zero_overlap(bad_l, is_snapshot=True, min_unique_vals_per_rel=35)

    # Low cardinality -> must raise AssertionError
    bad_c = _make_dummy_snapshot(n_in=30)
    with pytest.raises(AssertionError, match="Low cardinality"):
        audit_wikidata_zero_overlap(bad_c, is_snapshot=True, min_unique_vals_per_rel=35)

    # Un-deranged CF object -> must raise AssertionError
    bad_cf = _make_dummy_snapshot(n_in=120)
    bad_cf["cf_entities"][0]["facts"][0]["cf_value"] = bad_cf["cf_entities"][0]["facts"][0]["orig_value"]
    with pytest.raises(AssertionError, match="not deranged"):
        audit_wikidata_zero_overlap(bad_cf, is_snapshot=True, min_unique_vals_per_rel=35)


def test_wiki_mixed_bus_structure() -> None:
    snap = _make_dummy_snapshot(n_in=30)
    bus = snap["wiki_mixed_bus"]
    assert len(bus) == 24
    for item in bus:
        assert "1. " in item["prompt"] and "2. " in item["prompt"] and "3. " in item["prompt"]
        assert item["in_db"]["qid"] != item["ood"]["qid"]
        assert item["in_db"]["lookup_prompt"].endswith("\nAnswer:")
        assert item["ood"]["lookup_prompt"].endswith("\nAnswer:")
        assert item["arith"]["answer"].lstrip("-").isdigit()


def test_mlp_cartridge_patch_multi_proj_restore_and_erank() -> None:
    torch.manual_seed(0)
    model = _TinyCausalLM(vocab_size=64, d_model=16, d_ff=32, n_layers=6)
    x = torch.randint(4, 64, (2, 7))

    for arch, expected_projs in (
        ("gate_up_down", ("gate_proj", "up_proj", "down_proj")),
        ("up_down", ("up_proj", "down_proj")),
        ("down_only", ("down_proj",)),
    ):
        patch = MLPCartridgePatch(model, [1, 2, 3], arch=arch, rank=4, seed=7)
        assert patch.projs == expected_projs
        expected_scale = math.sqrt(16.0 / 4.0) / math.sqrt(len(expected_projs))
        assert math.isclose(patch.scale, expected_scale, rel_tol=1e-6)
        assert patch.key_space == ("mlp_u" if arch != "down_only" else "mlp_act")

        # Mutate adapter B non-trivially
        with torch.no_grad():
            for p in patch.B.values():
                p.normal_(0.0, 0.1)

        with torch.no_grad():
            lg_before = model(x).logits.clone()
        w_before = {k: m.weight.detach().clone() for k, m in patch.mods.items()}

        with patch.parallel_hooks(gamma=1.0):
            with torch.no_grad():
                lg_hooked = model(x).logits.clone()
        assert (lg_hooked - lg_before).abs().max().item() > 1e-4

        with torch.no_grad():
            lg_after = model(x).logits.clone()
        assert (lg_after - lg_before).abs().max().item() == 0.0
        for k, m in patch.mods.items():
            assert (m.weight.detach() - w_before[k]).abs().max().item() == 0.0

        stats = patch.delta_stats()
        assert stats["effective_rank_mean"] <= 4.0 + 1e-6
        assert stats["delta_rel_fro_norm"] > 0.0


def test_export_db_cartridge_and_bus_controller_integration() -> None:
    torch.manual_seed(1)
    model = _TinyCausalLM(vocab_size=64, d_model=16, d_ff=32, n_layers=6)
    tok = _TinyTokenizer(vocab_size=64)
    patch = MLPCartridgePatch(model, [2, 3], arch="gate_up_down", rank=2, seed=7)
    with torch.no_grad():
        for p in patch.B.values():
            p.normal_(0.0, 0.05)

    n_ents = 6
    k_train = {2: torch.randn(n_ents, 16), 3: torch.randn(n_ents, 16)}
    cart = patch.export_to_db_cartridge("test_cart", k_train)
    assert isinstance(cart, DBCartridge)
    assert cart.metadata["arch"] == "gate_up_down"
    assert cart.metadata["key_space"] == "mlp_u"
    assert cart.metadata["K_train"][2].shape == (16, n_ents)
    assert set(cart.proj_deltas[2].keys()) == {"gate_proj", "up_proj", "down_proj"}

    # Build minimal fitted PreBandIngressGate at layer 1 (< min([2,3]))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X_g = np.random.default_rng(0).normal(size=(16, 16)).astype(np.float32)
    y_g = np.array([1] * 8 + [0] * 8)
    sc = StandardScaler().fit(X_g)
    clf = LogisticRegression(C=0.5).fit(sc.transform(X_g), y_g)
    pre_gate = PreBandIngressGate(
        layers=[1], include_post_tap=False, scaler=sc, clf=clf, tau_g_logit=0.0, size_bytes_fp16=34
    )

    feats = extract_local_egress_features(
        model, tok, cart, ["Question: What is the director of X?\nAnswer:"],
        ingress_gate=pre_gate, apply_ingress_scale=True,
    )
    for k in ("s_key", "rel_write_last", "rel_write_max", "vocab_margin", "H_out", "g_rel", "g_rel_logit"):
        assert k in feats and feats[k].shape == (1,)

    # Fit LocalMidBandEgress end-to-end with exported gate_up_down DBCartridge
    in_db_ns = [
        SimpleNamespace(entity=f"E{i}", relation="director", value=f"V{i}", cal_qa_prompts=(f"Q E{i}?",))
        for i in range(4)
    ]
    f_cal_ns = [SimpleNamespace(prompt=f"What is capital {i}?") for i in range(4)]
    egress = fit_local_midband_egress(
        model, tok, cart, in_db_ns,
        [f"Null {i}?" for i in range(4)],
        [f"Neg {i}?" for i in range(4)],
        f_cal_ns,
        batch_size=2,
    )
    p2a, p2b, c_loc = egress.predict_components(
        feats["s_key"], feats["rel_write_last"], feats["rel_write_max"], feats["vocab_margin"], feats["H_out"]
    )
    assert p2a.shape == (1,) and p2b.shape == (1,) and c_loc.shape == (1,)
    assert 0.0 <= float(c_loc[0]) <= 1.0


def test_k_train_compression_eval_keys_and_no_self_match() -> None:
    torch.manual_seed(2)
    model = _TinyCausalLM(vocab_size=64, d_model=16, d_ff=32, n_layers=6)
    patch = MLPCartridgePatch(model, [1, 2], arch="gate_up_down", rank=2, seed=7)
    kt = {1: torch.randn(10, 16), 2: torch.randn(10, 16)}
    qe = {1: torch.randn(12, 16), 2: torch.randn(12, 16)}
    qo = {1: torch.randn(8, 16), 2: torch.randn(8, 16)}
    out = k_train_compression_eval(patch, kt, qe, qo, n_facts=20, n_ent=10)
    assert out["key_space"] == "mlp_u"
    assert out["key_dim"] == 16
    assert out["raw_fp16"]["mean_max_cos_in"] < 0.9999
    for k in ("no_K_train", "raw_fp16", "dedup_ent_fp16", "jl_proj_64_fp16", "sign_1bit", "adapter_A_proj_fp16"):
        assert k in out


def test_metrics_kl_norm_and_hash() -> None:
    assert normalize_answer("  Christopher Nolan,\nExtra") == "christopher nolan"
    assert math.isclose(token_f1("Christopher Nolan", "christopher nolan"), 1.0)
    assert math.isclose(token_f1("John Smith", "John Doe"), 0.5)
    assert token_f1("Alpha", "Beta") == 0.0

    # NLL in bits for uniform distribution over V=4 -> log2(4) = 2.0 bits per token
    lg = torch.zeros((3, 4), dtype=torch.float32)
    tg = torch.tensor([0, 1, 2], dtype=torch.long)
    assert math.isclose(compute_nll_bits(lg, tg), 6.0, rel_tol=1e-5)

    # KL 3D normalization invariant to T (Red-Team Check #5)
    torch.manual_seed(3)
    base_1 = F.softmax(torch.randn(2, 1, 10), dim=-1)
    pred_1 = torch.randn(2, 1, 10)
    kl_t1 = compute_kl_anchor_loss(pred_1, base_1).item()
    kl_t16 = compute_kl_anchor_loss(pred_1.repeat(1, 16, 1), base_1.repeat(1, 16, 1)).item()
    assert math.isclose(kl_t1, kl_t16, rel_tol=1e-5)

    # SHA-1 base-cache collision resistance
    assert prompts_hash(["a", "b"]) != prompts_hash(["a", "c"])
    assert prompts_hash(["ab", "c"]) != prompts_hash(["a", "bc"])


def test_exact_matrix_preset_counts() -> None:
    expected = {
        ("Qwen/Qwen2.5-0.5B-Instruct", "qwen05b", 24): 30,
        ("Qwen/Qwen2.5-1.5B-Instruct", "qwen15b", 28): 24,
        ("Qwen/Qwen2.5-3B-Instruct", "qwen3b", 36): 24,
        ("unsloth/Llama-3.2-1B-Instruct", "cross_family", 16): 6,
        ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "cross_family", 24): 6,
    }
    for (mid, preset, n_l), want in expected.items():
        bands = resolve_depth_bands(mid, n_l)
        sched = build_run_schedule(bands, phases=(1, 2, 3), matrix_preset=preset)
        assert len(sched) == want, f"{mid} ({preset}): got {len(sched)} runs, expected {want}"
        assert mid in MODEL_DEPTH_BANDS
        assert "deep_late" in bands


def test_batched_kl_numerical_parity() -> None:
    torch.manual_seed(11)
    model = _TinyCausalLM(vocab_size=64, d_model=16, d_ff=32, n_layers=4)
    model.eval()
    seqs = [
        torch.randint(4, 64, (5,)),
        torch.randint(4, 64, (9,)),
        torch.randint(4, 64, (7,)),
        torch.randint(4, 64, (12,)),
    ]
    batch_items = []
    seq_losses = []
    for s in seqs:
        with torch.no_grad():
            lg_ref = model(input_ids=s.unsqueeze(0)).logits[0, -4:, :].float()
            bp = F.softmax(lg_ref + torch.randn_like(lg_ref) * 0.3, dim=-1)
        batch_items.append((s, bp))
        lg_cur = model(input_ids=s.unsqueeze(0)).logits[:, -4:, :].float()
        seq_losses.append(compute_kl_anchor_loss(lg_cur, bp.unsqueeze(0)))
    seq_kl = torch.stack(seq_losses).mean()
    batched_kl = compute_batched_kl_anchor_loss(model, batch_items, pad_id=0, dev=torch.device("cpu"))
    assert torch.allclose(batched_kl, seq_kl, atol=1e-5, rtol=1e-5), (
        f"Batched KL mismatch: batched={batched_kl.item():.6f} vs seq={seq_kl.item():.6f}"
    )


def test_s_key_cos_max_and_local_egress_cos() -> None:
    torch.manual_seed(13)
    model = _TinyCausalLM(vocab_size=64, d_model=16, d_ff=32, n_layers=6)
    tok = _TinyTokenizer(vocab_size=64)
    patch = MLPCartridgePatch(model, [2, 3], arch="gate_up_down", rank=2, seed=7)
    kt = {2: torch.randn(5, 16), 3: torch.randn(5, 16)}
    cart = patch.export_to_db_cartridge("cos_cart", kt)
    sc = extract_s_key_cos_max(model, tok, cart, ["Question: A?\nAnswer:", "Question: B C?\nAnswer:"], batch_size=2)
    assert sc.shape == (2,)
    assert np.all(np.isfinite(sc))
    assert np.all((sc >= -1.01) & (sc <= 1.01))

    rng = np.random.default_rng(7)
    def _mk(n: int, lo: float, hi: float) -> Dict[str, np.ndarray]:
        return {
            "s_key_cos_max": rng.uniform(lo, hi, size=n).astype(np.float32),
            "rel_write_last": rng.uniform(0.0, 0.2, size=n).astype(np.float32),
            "rel_write_max": rng.uniform(0.0, 0.3, size=n).astype(np.float32),
            "vocab_margin": rng.uniform(0.1, 3.0, size=n).astype(np.float32),
            "H_out": rng.uniform(0.5, 4.0, size=n).astype(np.float32),
        }

    eg_cos = fit_local_midband_egress_cos(
        _mk(8, 0.7, 0.99), _mk(6, 0.1, 0.4), _mk(6, 0.1, 0.45), _mk(6, 0.05, 0.35),
    )
    f_test = _mk(4, 0.8, 0.95)
    p2a, p2b, c_cos = eg_cos.predict_components(
        f_test["s_key_cos_max"], f_test["rel_write_last"], f_test["rel_write_max"], f_test["vocab_margin"], f_test["H_out"],
    )
    assert p2a.shape == (4,) and p2b.shape == (4,) and c_cos.shape == (4,)
    assert np.all((c_cos >= 0.0) & (c_cos <= 1.0))


# ---------------------------------------------------------------------------
# Regression tests for Carbon Pre-Sweep Audit Blockers B1-B5 & Warnings W3-W4
# ---------------------------------------------------------------------------

def test_b1_apply_2stage_gate_uses_tau_g_and_tau_c() -> None:
    logits = np.array([-2.0, -0.5, 0.5, 2.0])
    c_scores = np.array([0.9, 0.9, 0.1, 0.0])

    # Non-zero calibrated tau_g_logit = -1.0 must let -0.5 PASS and block -2.0
    gamma, gated, abstained = apply_2stage_gate(logits, c_scores, tau_g_logit=-1.0, tau_c=0.5)
    assert gamma.tolist() == [False, True, True, True]
    assert gated.tolist() == [0.0, 0.9, 0.1, 0.0]
    assert abstained.tolist() == [True, False, True, True]

    # Symmetric abstention even when tau_c == 0.0: gamma=False item still abstains!
    gamma0, _, abstained0 = apply_2stage_gate(np.array([-3.0, 1.0]), np.array([0.0, 0.0]), tau_g_logit=0.0, tau_c=0.0)
    assert gamma0.tolist() == [False, True]
    assert abstained0.tolist() == [True, False]


def test_b2_null_prompts_use_train_frames_never_eval_frames() -> None:
    snap = _make_dummy_snapshot(n_in=60, n_cal_null=12)
    facts = flatten_facts(snap["in_db_entities"])
    nulls = _build_null_prompts(snap, facts)
    assert len(nulls) > 0
    for p in nulls:
        # Must NEVER contain EVAL_FRAMES text
        assert "What is the " not in p, f"EVAL frame leaked into null_prompts: {p}"
        assert "Tell me " not in p, f"EVAL frame leaked into null_prompts: {p}"
        # Must come from TRAIN_FRAMES
        assert ("Identify the " in p) or ("identify the " in p), f"Non-TRAIN frame in null_prompts: {p}"


def test_b3_hygiene_blocks_lowercase_objects_q48244_and_caps_values_on_real_candidates() -> None:
    import json
    from collections import Counter

    assert "Q48244" in EXCLUDED_QIDS
    assert not is_clean_object_label("composer")
    assert not is_clean_object_label("human")
    assert not is_clean_object_label("various authors")
    assert is_clean_object_label("Christopher Nolan")
    assert is_clean_label("eBay")  # subject brands still allowed

    bad_ent = {
        "qid": "Q48244", "label": "Mein Kampf", "domain": "literature",
        "facts": [
            {"relation": "author", "value": "Hitler", "value_norm": "hitler"},
            {"relation": "publisher", "value": "Franz Eher Nachfolger", "value_norm": "franz eher nachfolger"},
        ],
    }
    assert not is_clean_entity_record(bad_ent)

    bad_obj_ent = {
        "qid": "Q999999", "label": "Test Film", "domain": "cinema",
        "facts": [
            {"relation": "director", "value": "John Doe", "value_norm": "john doe"},
            {"relation": "composer", "value": "composer", "value_norm": "composer"},
        ],
    }
    assert not is_clean_entity_record(bad_obj_ent)

    # W4: pick_preferred_alias prefers non-substring alias
    ent_al = {"label": "Amazon", "aliases": ["Amazon.com, Inc.", "AMZN"]}
    assert pick_preferred_alias(ent_al) == "AMZN"

    # Real candidates check (no GPU, no SPARQL re-fetch)
    cand_path = REPO_ROOT / "data" / "wikidata_exp17_candidates.json"
    if cand_path.exists():
        cands = json.loads(cand_path.read_text(encoding="utf-8"))
        for dom in ("cinema", "literature", "institutions"):
            lt_clean = [e for e in cands["domains"][dom]["long_tail"] if is_clean_entity_record(e)]
            assert len(lt_clean) >= 180, f"{dom}: only {len(lt_clean)} clean LT candidates after B3 filter"
            sel = _select_high_cardinality_in_db(lt_clean, 60, min_unique_per_rel=35, max_per_value=2)
            c1 = Counter(e["facts"][0]["value_norm"] for e in sel)
            c2 = Counter(e["facts"][1]["value_norm"] for e in sel)
            assert max(c1.values()) <= 3 and max(c2.values()) <= 3
            assert len(c1) >= 35 and len(c2) >= 35


def test_b4_find_entity_token_pos_aligns_with_bos() -> None:
    tok = _TinyTokenizer(vocab_size=128)
    prompt = "Question: Tell me Blade Runner's director.\nAnswer:"
    ent = "Blade Runner"
    enc = tok.encode(prompt, add_special_tokens=True)
    max_len = len(enc) + 5  # simulate 5 left-pad tokens
    pos = find_entity_token_pos(tok, prompt, ent, max_len)
    expected_pref = tok.encode(prompt[: prompt.find(ent) + len(ent)], add_special_tokens=True)
    assert pos == (max_len - len(enc)) + (len(expected_pref) - 1)
    assert pos >= (max_len - len(enc)) + 1  # strictly after BOS token


def test_b5_bus_controller_forwards_use_chat_template() -> None:
    import inspect
    from ccbg import bus_controller

    src = inspect.getsource(bus_controller.run_transparent_turn)
    assert "use_chat_template=use_chat_template" in src
    block = src[src.index('if mode == "baseline_hard_abort"'): src.index("# Resolve all extracted")]
    assert "use_chat_template=use_chat_template" in block

