"""CPU unit tests for CCBG Experiment 17c (gated Old Ret, upgraded MEMIT v2, hybrid/dense RAG)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from run_exp17c_fair_baselines import (  # noqa: E402
    DenseModelRetriever,
    HybridEntityBM25Retriever,
    _calibrate_tau_c_for_tpr,
    compute_gated_old_world_metrics,
    dumps_json_strict,
    load_memit_cov_corpus,
    run_memit_v2_baseline,
)
from test_exp17b_baselines import _DummyLayer, _DummyModel, _WordTok  # noqa: E402


def test_gated_old_world_metrics_uses_base_on_abstain_and_flags_zero_base():
    base_preds = ["Paris", "Berlin", "Rome", "Madrid"]
    edit_preds = ["WRONG1", "WRONG2", "Rome", "WRONG4"]
    golds = ["Paris", "Berlin", "Rome", "Madrid"]
    # Abstain on first 2 (use base -> correct!), open on last 2 (use edit -> 1/2 correct!)
    open_mask = [False, False, True, True]
    res = compute_gated_old_world_metrics(base_preds, edit_preds, golds, open_mask, base_old_em=1.0)
    assert res["old_world_popular_em_ungated"] == 0.25
    assert res["old_world_popular_em_gated"] == 0.75
    assert res["old_world_retention_ungated"] == 0.25
    assert res["old_world_retention_gated"] == 0.75
    assert res["old_gate_open_rate"] == 0.5
    assert res["old_gate_abstain_rate"] == 0.5
    assert res["base_old_em_zero_warning"] is False

    # Zero-base sentinel: MUST return None instead of misleading 1.0!
    res0 = compute_gated_old_world_metrics(base_preds, edit_preds, golds, open_mask, base_old_em=0.0)
    assert res0["base_old_em_zero_warning"] is True
    assert res0["old_world_retention_ungated"] is None
    assert res0["old_world_retention_gated"] is None


def test_calibrate_tau_c_for_tpr():
    scores = np.linspace(0.1, 1.0, 10, dtype=np.float32)
    gamma = np.ones(10, dtype=bool)
    tau = _calibrate_tau_c_for_tpr(scores, gamma, target_tpr=0.90)
    assert float(np.mean(scores >= tau)) >= 0.90


def test_dumps_json_strict_blocks_nan_and_logs_warning():
    payload = {"ok": 1.5, "bad_nan": float("nan"), "nested": [float("inf"), -float("inf"), 2.0]}
    raw = dumps_json_strict(payload)
    parsed = json.loads(raw)
    assert parsed["ok"] == 1.5
    assert parsed["bad_nan"] is None
    assert parsed["nested"] == [None, None, 2.0]
    assert parsed["nonfinite_sanitized_count"] == 3
    assert parsed["has_nonfinite_warning"] is True


def test_load_memit_cov_corpus_excludes_eval_labels():
    bench = {"L_cal": ["Fallback neutral sentence about astronomy and telescopes."]}
    texts, src = load_memit_cov_corpus(bench, n_texts=64, source="repo_docs", exclude_labels=["transformer"])
    assert len(texts) >= 16
    assert "repo_docs" in src
    assert all("transformer" not in t.lower() for t in texts)


class _CausalDummyModel(_DummyModel):
    def __init__(self, n_layers: int = 4, d: int = 8, h: int = 16, vocab: int = 32) -> None:
        super().__init__(n_layers=n_layers, d=d, h=h, vocab=vocab)

        class _CL(_DummyLayer):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                pos = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype).view(1, -1, 1)
                x = x + 0.5 * (x.cumsum(dim=1) / pos)
                return x + self.mlp(x)

        self.model.layers = nn.ModuleList([_CL(d, h) for _ in range(n_layers)])


def test_memit_v2_kl_active_cov_logged_and_strict_json(monkeypatch):
    import run_exp17c_fair_baselines as c17

    torch.manual_seed(19)
    tok = _WordTok()
    model = _CausalDummyModel(n_layers=4, d=8, h=16, vocab=32)

    monkeypatch.setattr(c17, "fit_wikidata_preband_ingress_gate", lambda *a, **kw: None)
    monkeypatch.setattr(
        c17,
        "_eval_edited_model_common",
        lambda m, t, hf, hrf, *a, **kw: {
            "eval_em": 0.5, "eval_em_rel_first": 1.0, "eval_em_ent_first": 0.0,
            "alias_em": 0.0, "prose_ppl_ratio_ungated": 1.0, "prose_ppl_ratio_gated": None,
            "R_ret": 1.0, "old_world_retention": 1.0,
            "max_abs_restore_diff": 0.0,
        },
    )

    in_db = [
        {"entity": "Alpha", "relation": "director", "value": "One", "train_qas": ["Director of Alpha ? Answer:", "Alpha director ? Answer:"], "eval_qas": ["Director of Alpha ? Answer:", "Alpha director ? Answer:"]},
        {"entity": "Beta", "relation": "director", "value": "Two", "train_qas": ["Who directed Beta film today ? Answer:", "Beta director ? Answer:"], "eval_qas": ["Who directed Beta film today ? Answer:", "Beta director ? Answer:"]},
    ]
    cov_texts = ["neutral one two three four", "another neutral sample sentence"]
    bench = {"L_cal": cov_texts, "L_eval": cov_texts, "R_eval": []}
    snap = {"pool5_queries": [], "wiki_alias_items": []}
    base_cache = {"base_ppl": 1.0, "R_eval_acc": 1.0, "old_world_em": 1.0}

    r_kl = run_memit_v2_baseline(
        model, tok, [1, 2], snap, in_db, [], bench,
        base_cache=base_cache, cov_texts=cov_texts, cov_source="unit_test",
        v_steps=6, v_lr=0.1, cov_scale=100.0, kl_weight=0.5, memit_dtype="float32",
    )
    assert r_kl["cov_n_tokens"] > 0
    assert r_kl["cov_source"] == "unit_test"
    assert r_kl["nonfinite_skips"] == 0
    assert r_kl["z_opt_stats"]["kl_loss_start"] is not None
    assert r_kl["z_opt_stats"]["kl_loss_end"] > 0.0
    assert r_kl["z_opt_stats"]["residual_norm_before_layer"]["2"] < r_kl["z_opt_stats"]["residual_norm_before_layer"]["1"]
    assert r_kl["max_abs_restore_diff"] == 0.0
    # Strict JSON serialization passes with zero non-finite values
    assert json.loads(dumps_json_strict(r_kl))["has_nonfinite_warning"] is False

    # Verify KL term actually influences the edit (vs kl_weight=0.0)
    r_nokl = run_memit_v2_baseline(
        model, tok, [1, 2], snap, in_db, [], bench,
        base_cache=base_cache, cov_texts=cov_texts, cov_source="unit_test",
        v_steps=6, v_lr=0.1, cov_scale=100.0, kl_weight=0.0, memit_dtype="float32",
    )
    assert abs(r_kl["delta_rel_fro_norm"] - r_nokl["delta_rel_fro_norm"]) > 1e-6


def test_memit_v2_isfinite_guard_handles_nan(monkeypatch):
    import run_exp17c_fair_baselines as c17

    torch.manual_seed(23)
    tok = _WordTok()
    model = _CausalDummyModel(n_layers=4, d=8, h=16, vocab=32)
    orig_fwd = model.forward

    def _nan_fwd(input_ids, attention_mask=None, use_cache=False):
        out = orig_fwd(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache)
        if input_ids.shape[1] > 6:
            return type("Out", (), {"logits": out.logits * float("nan")})()
        return out

    monkeypatch.setattr(model, "forward", _nan_fwd)
    monkeypatch.setattr(c17, "fit_wikidata_preband_ingress_gate", lambda *a, **kw: None)
    monkeypatch.setattr(c17, "_eval_edited_model_common", lambda *a, **kw: {"eval_em": 0.0, "max_abs_restore_diff": 0.0})

    in_db = [
        {"entity": "Alpha", "relation": "director", "value": "One", "train_qas": ["Director of Alpha ? Answer:", "Alpha director ? Answer:"], "eval_qas": ["Director of Alpha ? Answer:", "Alpha director ? Answer:"]},
    ]
    res = run_memit_v2_baseline(
        model, tok, [1, 2], {}, in_db, [], {"L_cal": ["neutral text"], "L_eval": ["neutral"], "R_eval": []},
        base_cache={"base_ppl": 1.0, "R_eval_acc": 1.0, "old_world_em": 1.0},
        cov_texts=["neutral text"], cov_source="nan_test", v_steps=3, memit_dtype="float32",
    )
    assert res["nonfinite_skips"] >= 1
    assert json.loads(dumps_json_strict(res))["has_nonfinite_warning"] is False


def test_hybrid_and_dense_retrievers_no_leakage_and_pool5_separation():
    facts = [
        {
            "entity": "Solaris Archive",
            "relation": "director",
            "value": "SECRET_VAL_ONE",
            "train_qas": ["Question: What is the director of Solaris Archive?\nAnswer:", "Question: Solaris Archive director?\nAnswer:"],
            "eval_qas": ["Question: EVAL_ONLY_TOK Solaris Archive?\nAnswer:", "Question: Solaris Archive EVAL_ONLY_TOK?\nAnswer:"],
        },
        {
            "entity": "Boreal Press",
            "relation": "publisher",
            "value": "SECRET_VAL_TWO",
            "train_qas": ["Question: What is the publisher of Boreal Press?\nAnswer:", "Question: Boreal Press publisher?\nAnswer:"],
            "eval_qas": ["Question: EVAL_OTHER_TOK Boreal Press?\nAnswer:", "Question: Boreal Press EVAL_OTHER_TOK?\nAnswer:"],
        },
    ]
    hyb = HybridEntityBM25Retriever(facts, rel_floor=0.30)
    assert "eval_only_tok" not in hyb.idf
    assert "secret_val_one" not in hyb.idf
    s_stored = float(hyb.score_all("What is the director of Solaris Archive?").max())
    s_pool5 = float(hyb.score_all("What is the genre of Solaris Archive?").max())
    assert s_pool5 < s_stored, f"Expected POOL5 score < stored score, got {s_pool5} vs {s_stored}"

    # DenseModelRetriever with deterministic bag-of-words encoder
    vocab = {"solaris": 0, "archive": 1, "director": 2, "boreal": 3, "press": 4, "publisher": 5, "genre": 6, "unknown": 7}

    def _enc(texts):
        out = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().replace("?", "").replace(":", "").split():
                if w in vocab:
                    out[i, vocab[w]] += 1.0
        return out

    den = DenseModelRetriever(facts, _enc)
    assert den.index_size_kb() > 0.0
    d_in = float(den.score_all("Who is the director of Solaris Archive?").max())
    d_ood = float(den.score_all("unknown unknown").max())
    d_p5 = float(den.score_all("What is the genre of Solaris Archive?").max())
    assert d_in > d_p5 > d_ood


def test_run_ccbg_gated_old_ret_end_to_end_smoke(monkeypatch):
    """Locks down Blockers #1 (extract_key_space_entity_inputs args), #2 (k_train_acts kwarg), #3 (CAL frames)."""
    import run_exp17c_fair_baselines as c17
    from types import SimpleNamespace

    torch.manual_seed(31)
    tok = _WordTok()
    model = _CausalDummyModel(n_layers=4, d=8, h=16, vocab=32)

    # Tiny fake pre_gate & local_egress to stay fast on CPU while executing REAL
    # extract_key_space_entity_inputs, export_to_db_cartridge, extract_s_key_cos_max, and CAL anchor construction
    class _FakePreGate:
        tau_g_logit = 0.0

    class _FakeEgress:
        def predict_components(self, s_key, rwl, rwm, vm, h):
            n = len(s_key)
            z = np.full(n, 0.8, dtype=np.float32)
            return z, z, z

    def _fake_feats(_m, _t, _c, prompts, **kw):
        n = len(prompts)
        return {
            "s_key": np.full(n, 0.7, dtype=np.float32),
            "rel_write_last": np.full(n, 0.1, dtype=np.float32),
            "rel_write_max": np.full(n, 0.1, dtype=np.float32),
            "vocab_margin": np.full(n, 0.5, dtype=np.float32),
            "H_out": np.full(n, 0.5, dtype=np.float32),
            "g_rel_logit": np.full(n, 1.0, dtype=np.float32),
        }

    captured_kn: list[str] = []

    def _spy_feats(_m, _t, _c, prompts, **kw):
        if len(prompts) == 2 and any("birthplace" in p or "capital" in p for p in prompts):
            captured_kn.extend(prompts)
        return _fake_feats(_m, _t, _c, prompts, **kw)

    monkeypatch.setattr(c17, "_train_cartridge", lambda *a, **kw: {"nan_grad_skips": 0, "compile_wall_s": 0.01})
    monkeypatch.setattr(c17, "fit_wikidata_preband_ingress_gate", lambda *a, **kw: _FakePreGate())
    monkeypatch.setattr(c17, "extract_local_egress_features", _spy_feats)
    monkeypatch.setattr(c17, "fit_local_midband_egress_cos", lambda *a, **kw: _FakeEgress())
    monkeypatch.setattr(c17, "_batched_greedy_generate", lambda _m, _t, ps, **kw: ["One" for _ in ps])
    monkeypatch.setattr(c17, "get_special_token_ids", lambda _t: {0, 1})

    fact = {
        "entity": "Alpha",
        "relation": "director",
        "value": "One",
        "train_qas": ["Director of Alpha ? Answer:", "Alpha director ? Answer:"],
        "cal_qas": ["Who directed Alpha ? Answer:", "Alpha directed by ? Answer:"],
        "eval_qas": ["Director of Alpha ? Answer:", "Alpha director ? Answer:"],
    }
    snap = {
        "in_db_entities": [{"qid": "Q1", "domain": "cinema", "label": "Alpha", "facts": [fact]}],
        "ood_entities": [{"qid": "Q2", "domain": "cinema", "label": "Gamma", "facts": [dict(fact, entity="Gamma")]}],
        "cal_null_entities": [{"qid": "Q3", "domain": "cinema", "label": "Beta", "facts": [dict(fact, entity="Beta")]}],
        "cal_neg_relations": ["birthplace"],
    }
    bench = {"F_cal": [SimpleNamespace(prompt="What is 2 + 2?")]}
    rows = c17.run_ccbg_gated_old_ret(
        model, tok, snap, [fact], [fact], bench, [], [],
        base_old_em=1.0, old_base_preds=["One", "One"],
        configs=[("early_mid", 2)], depth_bands={"early_mid": [1, 2]},
        eval_batch_size=2,
    )
    assert len(rows) == 1
    assert rows[0]["max_abs_restore_diff"] == 0.0
    assert rows[0]["old_world_retention_gated"] == 1.0
    # Verify known_ent_neg_anchors used BOTH DEFAULT_CAL_FRAMES (zero eval-frame birthplace leakage!)
    assert len(captured_kn) == 2
    assert "birthplace" in captured_kn[0].lower() and "birthplace" in captured_kn[1].lower()
    assert captured_kn[0] != captured_kn[1]


def test_evaluate_rag_retriever_end_to_end_target_only_ppl(monkeypatch):
    """Locks down Blocker #4: token-weighted target-only PPL + single cached retrieve() per prompt."""
    import run_exp17c_fair_baselines as c17
    from dataclasses import dataclass

    @dataclass
    class _FakeMCQ:
        prompt: str
        options: list[str]
        gold: str

    torch.manual_seed(37)
    tok = _WordTok()
    model = _CausalDummyModel(n_layers=4, d=8, h=16, vocab=32)

    fact = {
        "entity": "Alpha",
        "relation": "director",
        "value": "One",
        "train_qas": ["Question: What is the director of Alpha ? Answer:", "Question: Alpha director ? Answer:"],
        "cal_qas": ["Question: What is the director of Alpha ? Answer:", "Question: Alpha director ? Answer:"],
        "eval_qas": ["Question: What is the director of Alpha ? Answer:", "Question: Alpha director ? Answer:"],
    }
    snap = {
        "ood_entities": [{"qid": "Q2", "domain": "cinema", "label": "Gamma", "facts": [dict(fact, entity="Gamma")]}],
        "pool5_queries": [{"prompt": "Question: What is the genre of Alpha ? Answer:"}],
        "wiki_alias_items": [{"prompt": "Question: What is the director of Alp ? Answer:", "value": "One"}],
    }
    # Long prose passages so skip_first_tokens=2 is exercised cleanly
    prose = ["Alpha director neutral one two three four five six seven eight nine ten"]
    bench = {"L_eval": prose, "R_eval": [_FakeMCQ(prompt="Alpha director choose A or B?", options=["A", "B"], gold="A")]}

    monkeypatch.setattr(c17, "_batched_greedy_generate", lambda _m, _t, ps, **kw: ["One" for _ in ps])
    monkeypatch.setattr(c17, "evaluate_mcq", lambda *a, **kw: {"acc": 1.0})

    hyb = HybridEntityBM25Retriever([fact])
    calls = {"n": 0}
    orig_ret = hyb.retrieve

    def _cnt_ret(q, k=1):
        calls["n"] += 1
        return orig_ret(q, k=k)

    hyb.retrieve = _cnt_ret  # type: ignore[method-assign]
    res = c17.evaluate_rag_retriever(
        model, tok, hyb, "hybrid_bm25_entity", snap, [fact], [fact], bench,
        base_cache={"base_ppl": 30.0, "R_eval_acc": 1.0, "old_world_em": 1.0},
        eval_batch_size=2, ks=(1,),
    )
    k1 = res["by_k"]["k1"]
    assert k1["prose_ppl_ratio_gated_target_only"] > 0.0
    assert np.isfinite(k1["prose_ppl_ratio_gated_target_only"])
    # 2 eval + 1 alias + 2 old + 1 prose + 1 R_eval = 7 calls (not duplicated!)
    assert calls["n"] <= 8

