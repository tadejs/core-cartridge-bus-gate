"""CPU unit tests for Exp 16 credible decoupled baselines (`ccbg/baselines.py` & runner)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.baselines import (
    BM25Index,
    DenseHiddenRetriever,
    FactDocument,
    PurePyTorchLoRA,
    TARGET_PROJ_NAMES,
    collect_key_covariance,
    compute_memit_targets,
    compute_nullspace_projector,
    fit_alphaedit_delta,
    fit_memit_delta,
    fit_rag_counterfactual_gate,
    select_rag_top_k_on_cal,
    train_lora_all_kl,
    train_lora_refusal_sft,
)
from ccbg.benchmarks import MCQItem, audit_zero_overlap, build_all_benchmarks
from scripts.run_exp16_decoupled_baselines import _build_scaled_rag_benchmark, parse_args, run_exp16
from tests.test_library_and_splice import _NewlineAndSpecialToyTokenizer, _ToyCausalLM


def _make_toy(seed: int = 0, vocab_size: int = 128, n_layers: int = 6, d: int = 16, d_ff: int = 32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _ToyCausalLM(vocab_size=vocab_size, n_layers=n_layers, d=d, d_ff=d_ff)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=vocab_size)
    return model, tok


def test_pure_pytorch_lora_hooks_restore_and_grad_isolation() -> None:
    model, tok = _make_toy(seed=1)
    bench = build_all_benchmarks()
    facts = bench["W_synth"]["A"]["facts"][:4]
    prompt = facts[0].train_qa_prompts[0]

    # All-linear (7 proj, all 6 layers, r=4) vs mid-band down_proj (1 proj, 3 layers, r=16)
    lora_all = PurePyTorchLoRA(model, rank=4, alpha=16.0, target_names=TARGET_PROJ_NAMES, seed=7)
    lora_mid = PurePyTorchLoRA(model, rank=16, alpha=16.0, target_names=("mlp.down_proj",), layers=(2, 3, 4), seed=7)
    assert lora_all.n_params > 0
    assert lora_mid.n_params > 0
    assert len(lora_mid.layers) == 3
    assert set(lora_mid.down_key_by_layer.keys()) == {2, 3, 4}
    # Expected param count for mid-band down_proj: 3 * 16 * (16 + 32)
    assert lora_mid.n_params == 3 * 16 * (16 + 32)

    # Snapshot base weights before training
    base_snap = {k: v.detach().clone() for k, v in model.named_parameters()}
    ids = tok.encode(prompt, add_special_tokens=True, return_tensors="pt")
    with torch.no_grad():
        logits_before = model(input_ids=ids).logits.detach().clone()

    # Train 3 steps of KL-anchored LoRA; base weights MUST stay frozen!
    anchors = list(bench["L_cal"][:4]) + [it.prompt for it in bench["R_cal"][:2]]
    trained = train_lora_all_kl(
        model, tok, facts, anchor_texts=anchors,
        rank=4, steps=3, eff_batch=2, micro_batch=1, lambda_kl=1.0, seed=7,
    )
    assert trained.verify_restore_diff(model, tok, prompt) == 0.0
    for k, v in model.named_parameters():
        assert torch.equal(v.detach(), base_snap[k]), f"Base weight {k} mutated!"

    # Verify gradients flowed only into A/B (non-zero B after training)
    assert any(float(p.detach().abs().max().item()) > 0.0 for p in trained.B.values())
    with torch.no_grad():
        logits_after_unmount = model(input_ids=ids).logits.detach()
    assert float((logits_after_unmount - logits_before).abs().max().item()) == 0.0

    # Verify mount(scale=1.0) changes logits
    with trained.mount(model, scale=1.0):
        with torch.no_grad():
            logits_mounted = model(input_ids=ids).logits.detach()
    assert float((logits_mounted - logits_before).abs().max().item()) > 1e-5

    # Smoke-test steel-manned L2 refusal SFT
    l2 = train_lora_refusal_sft(
        model, tok, facts, bench, anchor_texts=anchors,
        rank=4, steps=2, eff_batch=2, micro_batch=1, seed=17,
    )
    assert l2.verify_restore_diff(model, tok, prompt) == 0.0


def test_memit_and_alphaedit_closed_form_and_nullspace_projector() -> None:
    model, tok = _make_toy(seed=2, d=16, d_ff=32)
    bench = build_all_benchmarks()
    facts = bench["W_synth"]["A"]["facts"][:4]
    layers = [2, 3]
    l_cal = list(bench["L_cal"][:6])
    anchors = list(bench["L_cal"][:4])

    c0_map = collect_key_covariance(model, tok, l_cal, layers)
    assert set(c0_map.keys()) == set(layers)
    for li in layers:
        c0 = c0_map[li]
        assert c0.shape == (32, 32)
        assert torch.isfinite(c0).all()

    # Check nullspace projector symmetry (P ≈ P^T) and idempotence (P^2 ≈ P)
    # Build a rank-deficient C0 to test exact nullspace projection cleanly
    rng_mat = torch.randn(32, 8)
    c0_lowrank = rng_mat @ rng_mat.T
    P = compute_nullspace_projector(c0_lowrank, nullspace_thresh=1e-2)
    assert torch.allclose(P, P.T, atol=1e-5)
    assert torch.allclose(P @ P, P, atol=1e-4)
    # Nullspace property: P @ C0 ≈ 0
    assert float((P @ c0_lowrank).abs().max().item()) < 1e-4

    targets = compute_memit_targets(model, tok, facts, top_layer=layers[-1], anchor_texts=anchors, n_steps=3, lr=0.05)
    assert targets.shape == (16, len(facts))
    assert torch.isfinite(targets).all()

    memit = fit_memit_delta(model, tok, facts, layers, c0_map, targets, lambda_c=100.0)
    assert memit.adapter_type == "memit"
    assert memit.layers == layers
    for li in layers:
        assert memit.deltas[li].shape == (16, 32)
        assert torch.isfinite(memit.deltas[li]).all()
    assert memit.verify_restore_diff(model, tok, facts[0].train_qa_prompts[0]) == 0.0

    # AlphaEdit with rank-deficient projectors to verify exact nullspace constraint Delta W (I - P) ≈ 0
    lowrank_c0 = {li: c0_lowrank for li in layers}
    lowrank_P = {li: P for li in layers}
    alpha = fit_alphaedit_delta(
        model, tok, facts, layers, lowrank_c0, targets,
        nullspace_thresh=1e-2, lambda_null=1.0, projectors=lowrank_P,
    )
    assert alpha.adapter_type == "alphaedit"
    for li in layers:
        dw = alpha.deltas[li]
        assert dw.shape == (16, 32)
        assert torch.isfinite(dw).all()
        # Delta W lies in nullspace: Delta W @ (I - P) ≈ 0
        leak = float((dw @ (torch.eye(32) - P)).abs().max().item())
        assert leak < 1e-4, f"AlphaEdit leaked outside nullspace: {leak}"
    assert alpha.verify_restore_diff(model, tok, facts[0].train_qa_prompts[0]) == 0.0


def test_bm25_and_dense_retrievers_and_delete() -> None:
    model, tok = _make_toy(seed=3, d=16, d_ff=32)
    docs = [
        FactDocument("f0", "Varia", "league", "Boreal", "Varia's league is Boreal."),
        FactDocument("f1", "Kelton", "banner", "crimson", "Kelton's banner is crimson."),
        FactDocument("f2", "Dorim", "league", "Solaris", "Dorim's league is Solaris."),
        FactDocument("f3", "Marven", "banner", "cobalt", "Marven's banner is cobalt."),
    ]

    # BM25 exact top-1 hit, OOD miss, and instant delete
    bm25 = BM25Index()
    build_s = bm25.build(docs)
    assert build_s >= 0.0
    assert bm25.memory_bytes > 0
    hits = bm25.query("What is the league of Varia?", top_k=2)
    assert hits and hits[0][0].fact_id == "f0"
    ood_hits = bm25.query("Zylophonia quasar wobble", top_k=2)
    assert ood_hits == []

    del_ms = bm25.delete_fact("f0")
    assert del_ms >= 0.0
    post_hits = bm25.query("What is the league of Varia?", top_k=4)
    assert all(d.fact_id != "f0" for d, _ in post_hits)

    # Restore for top_k calibration helper
    bm25.add_doc(docs[0])
    best_k, k_scores = select_rag_top_k_on_cal(
        bm25,
        [("Varia league", "f0"), ("Kelton banner", "f1")],
        top_k_grid=(1, 3),
    )
    assert best_k == 1
    assert k_scores[1] == 1.0

    # Dense frozen-Core hidden retriever
    dense = DenseHiddenRetriever(model, tok)
    d_build_s = dense.build(docs)
    assert d_build_s >= 0.0
    assert dense.memory_bytes > 0
    d_hits = dense.query("Varia's league is Boreal.", top_k=1)
    assert d_hits and d_hits[0][0].fact_id == "f0"
    d_del_ms = dense.delete_fact("f0")
    assert d_del_ms >= 0.0
    d_post = dense.query("Varia's league is Boreal.", top_k=4)
    assert all(d.fact_id != "f0" for d, _ in d_post)

    # RAG counterfactual gate zero-leakage calibration smoke test
    gate = fit_rag_counterfactual_gate(
        model, tok, bm25,
        pos_cal_prompts=["What is Varia's league?", "What is Kelton's banner?"],
        pos_cal_values=["Boreal", "crimson"],
        neg_cal_prompts=["What is Zylophonia's league?", "Capital of France?"],
        top_k=2,
    )
    assert 0.05 <= gate.tau <= 0.95


def test_exp16_cli_help_and_mini_cpu_e2e(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_exp16_decoupled_baselines.py"), "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--rag-sizes" in proc.stdout
    assert "--part" in proc.stdout

    # Verify strict 3-way disjointness of benchmark splits
    bench = build_all_benchmarks()
    audit = audit_zero_overlap(bench)
    assert audit["synth_disjointness"]["all_clean"] is True
    for f in bench["W_synth"]["A"]["facts"]:
        tr, ca, ev = set(f.train_qa_prompts), set(f.cal_qa_prompts), set(f.eval_qa_prompts)
        assert tr.isdisjoint(ca)
        assert tr.isdisjoint(ev)
        assert ca.isdisjoint(ev)

    # Verify N=5000 scaled RAG generator works cleanly past the 1,795 CVC-prefix cap with disjoint OOD/CAL_NULL
    model, tok = _make_toy(seed=7, vocab_size=128, n_layers=6, d=16, d_ff=32)
    ds5k = _build_scaled_rag_benchmark(tok, 5000, bench, eval_n=12, seed=7)
    assert ds5k["N"] == 5000
    assert len(ds5k["docs"]) == 5000
    in_p3 = {d.entity[:3].lower() for d in ds5k["docs"]}
    ood_p3 = {it.entities[0][:3].lower() for it in ds5k["ood_items"]}
    assert in_p3.isdisjoint(ood_p3)
    in_names = {d.entity.lower() for d in ds5k["docs"]}
    ood_names = {it.entities[0].lower() for it in ds5k["ood_items"]}
    assert in_names.isdisjoint(ood_names)

    # Mini end-to-end CPU run (--part all, rag-sizes=24, skip ablations for speed)
    args = parse_args([
        "--part", "all",
        "--model", "toy-lm",
        "--tag", "cpu_smoke",
        "--max-steps", "2",
        "--eff-batch", "4",
        "--micro-batch", "2",
        "--rank-ccbg", "4",
        "--rank-lora", "2",
        "--edit-target-steps", "2",
        "--skip-ablations",
        "--rag-sizes", "24",
        "--rag-top-k-grid", "1,3",
        "--rag-eval-n", "6",
        "--out-dir", str(tmp_path),
    ])
    main_rep, rag_rep = run_exp16(model, tok, args)
    assert main_rep is not None and rag_rep is not None

    main_path = tmp_path / "exp16_decoupled_baselines_cpu_smoke.json"
    rag_path = tmp_path / "exp16_rag_scaling_cpu_smoke.json"
    assert main_path.exists()
    assert rag_path.exists()

    m_data = json.loads(main_path.read_text(encoding="utf-8"))
    r_data = json.loads(rag_path.read_text(encoding="utf-8"))
    assert m_data["zero_overlap_clean"] is True
    for arm_name in ("CCBG_full", "LoRA_all_KL", "LoRA_L2_refusal", "MEMIT", "AlphaEdit"):
        assert arm_name in m_data["arms"], f"Missing arm {arm_name}"
        arm = m_data["arms"][arm_name]
        assert arm["restore_diff"] == 0.0
        assert "ungated" in arm and "gated_ccbg" in arm and "tau_c_pareto" in arm
        assert arm_name in m_data["partial_db_toggle"]
    assert m_data["arms"]["LoRA_L2_refusal"]["native_refusal"] is not None

    assert len(r_data["results"]) == 3  # BM25, Dense, full_context at N=24
    for row in r_data["results"]:
        assert row["N"] == 24
        assert "rag_prompt_refusal" in row and "rag_counterfactual_gate" in row
        assert "multihop_acc" in row


def test_rag_platt_uses_evaluate_mcq_label_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Platt labels match evaluate_mcq correctness even when greedy top-1 differs."""
    import ccbg.baselines as bl

    model, tok = _make_toy(seed=11)
    docs = [
        FactDocument("f0", "Varia", "league", "Boreal", "Varia's league is Boreal."),
        FactDocument("f1", "Kelton", "banner", "crimson", "Kelton's banner is crimson."),
    ]
    bm25 = BM25Index()
    bm25.build(docs)

    cal_items = [
        MCQItem("c0", "IN_DB", "league", "What is Varia's league?", "Boreal", ("Solaris", "Austral"), ("Varia",)),
        MCQItem("c1", "IN_DB", "banner", "What is Kelton's banner?", "crimson", ("cobalt", "amber"), ("Kelton",)),
    ]

    # Force greedy top-1 token mismatch (token 0, never "Boreal"/"crimson")
    # while evaluate_mcq returns [True, False] (matching global_ece metric).
    fake_margins = [5.0, -5.0]
    call_idx = {"i": 0}

    def _fake_cf_feats(_model, _tok, query, _docs, _s1, _sp_ids):
        i = call_idx["i"]
        call_idx["i"] += 1
        margin = fake_margins[i] if i < len(fake_margins) else 0.0
        return {
            "log_prob_diff": 1.0 if i < 2 else -1.0,
            "delta_kl": 0.5 if i < 2 else 0.0,
            "s_ret": 1.0 if i < 2 else 0.0,
            "vocab_margin": margin,
            "H_out": 0.5 if i < 2 else 2.0,
            "top1_id": 0,  # disagrees with "Boreal"/"crimson"
            "prompt_tokens_overhead": 10.0,
        }

    captured_yc = []
    orig_make_logreg = bl._make_logreg

    def _spy_logreg(*args, **kwargs):
        lr = orig_make_logreg(*args, **kwargs)
        orig_fit = lr.fit

        def _spy_fit(X, y):
            if X.shape[1] == 1:  # Platt scaler fit (1-D vocab_margin)
                captured_yc.append(np.asarray(y, dtype=np.float64).tolist())
            return orig_fit(X, y)

        lr.fit = _spy_fit
        return lr

    monkeypatch.setattr(bl, "compute_rag_counterfactual_features", _fake_cf_feats)
    monkeypatch.setattr(
        bl,
        "evaluate_mcq",
        lambda _m, _t, items: {"acc": 0.5, "items": [{"correct": (idx == 0)} for idx in range(len(items))]},
    )
    monkeypatch.setattr(bl, "_make_logreg", _spy_logreg)

    gate = fit_rag_counterfactual_gate(
        model,
        tok,
        bm25,
        pos_cal_prompts=[it.prompt for it in cal_items],
        pos_cal_values=[it.target for it in cal_items],
        neg_cal_prompts=["What is Zylophonia's league?", "Capital of France?"],
        top_k=1,
        pos_cal_items=cal_items,
    )
    assert captured_yc == [[1.0, 0.0]], f"Expected MCQ-matched Platt labels [1, 0], got {captured_yc}"
    assert gate.platt.a > 0.0


def test_ablation_specs_keep_full_null_anchors_and_shared_key_meta() -> None:
    """Verify MidMLP_no_neg_reg retains full_null_anchors and ablation eval shares key_meta."""
    import ast

    runner_path = ROOT / "scripts" / "run_exp16_decoupled_baselines.py"
    src = runner_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    found_no_neg_reg = False
    found_shared_eval = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "ablation_specs" and isinstance(node.value, ast.List):
                    for elt in node.value.elts:
                        if isinstance(elt, ast.Tuple) and len(elt.elts) == 5:
                            name_node, _ns_node, lam_neg_node, n_anc_node, lam_kl_node = elt.elts
                            if isinstance(name_node, ast.Constant) and name_node.value == "MidMLP_no_neg_reg":
                                found_no_neg_reg = True
                                assert isinstance(lam_neg_node, ast.Constant) and lam_neg_node.value == 0.0
                                assert isinstance(n_anc_node, ast.Name) and n_anc_node.id == "full_null_anchors"
                                assert isinstance(lam_kl_node, ast.Constant) and lam_kl_node.value == 3.5
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "evaluate_adapter_with_ccbg_gate":
                # Match the ablation loop call (adapter arg is `ad_ab`)
                if len(node.args) >= 3 and isinstance(node.args[2], ast.Name) and node.args[2].id == "ad_ab":
                    kw_names = {kw.arg for kw in node.keywords}
                    assert "K_train" in kw_names, "Ablation eval must pass shared K_train"
                    assert "a_anchor_mean" in kw_names, "Ablation eval must pass shared a_anchor_mean"
                    found_shared_eval = True

    assert found_no_neg_reg, "MidMLP_no_neg_reg spec not found in ablation_specs"
    assert found_shared_eval, "Ablation evaluate_adapter_with_ccbg_gate call not found"
