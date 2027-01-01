"""Gate 0 unit tests for Track 6 (`ccbg/tap_gate.py`).

Tests:
  1. `entmax_15` exact sparsity, simplex conservation, and gradient flow.
  2. Cross-family tokenizer-exact content mask (Qwen2.5 no-BOS, SmolLM2 no-BOS, Llama-3.2 BOS,
     left/right padding, wrapper stripping, comma-safe `clause_window`).
  3. Zero-leakage 3-fold `CAL` split audit + `CAL_NULL` real Wikidata self-alias pairs.
  4. `ABTTNormalizer`, `ThinWoodburyZCA`, `score_key_tokens_with_scope`, `DynamicDepthRouterMargin`,
     and `JointTapGate` recovering planted early-key / late-rel synthetic layers.
  5. Post-RoPE GQA single-row `self_attn` pre-hook parity vs `eager` float32 attention under
     left-padding and `attn_implementation="sdpa"` across ALL 3 families
     (Qwen2.5-0.5B-Instruct, Llama-3.2-1B-Instruct, SmolLM2-1.7B-Instruct).
  6. Causal 1-pass invariance (`max |u_mounted - u_bare| == 0.0`, `restore_diff == 0.0`) AND
     KV-cache multi-token latch bit-exact parity (`model.generate(use_cache=True)`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from ccbg.benchmarks import build_all_benchmarks, wrap_qa
from ccbg.operators import DBCartridge
from ccbg.tap_gate import (
    ABTTNormalizer,
    DecoupledTapGate,
    DynamicDepthRouterMargin,
    LastTokenAttnExtractor,
    ThinWoodburyZCA,
    assert_causal_ordering,
    build_cal_dual_entity_prompts,
    build_content_token_mask,
    build_disjoint_cal_folds,
    classify_prompt_token_types,
    classify_regime_verdict,
    clustered_paired_bootstrap_ci,
    entmax_15,
    fit_attn_scope_head_weights,
    fit_joint_tap_gate_key,
    fit_joint_tap_gate_rel,
    fit_joint_tap_gate_rel_multipool,
    fit_layer_rel_probe,
    get_causal_horizon,
    score_key_tokens_with_scope,
    verify_causal_tap_invariance,
)
from ccbg.sharding import (
    QueryFeatureCache,
    ShardedCartridgeBank,
    build_shard_entry,
    make_jl_matrix,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAP_PATH = REPO_ROOT / "data" / "wikidata_exp17_snapshot.json"
HF_HOME_DEFAULT = Path("/mnt/storage/tadej/reasoning-core-cache/hf")


def _have_hf_cache() -> bool:
    hf = Path(os.environ.get("HF_HOME", str(HF_HOME_DEFAULT)))
    return (hf / "hub").exists()


# ---------------------------------------------------------------------------
# 1. Pure Math & Helper Tests
# ---------------------------------------------------------------------------

def test_entmax_15_sparsity_and_grad():
    z = torch.tensor([10.0, 0.0, -5.0], requires_grad=True)
    p = entmax_15(z)
    assert torch.allclose(p.sum(), torch.tensor(1.0), atol=1e-6)
    assert p[0].item() == pytest.approx(1.0, abs=1e-6)
    assert p[1].item() == 0.0
    assert p[2].item() == 0.0

    z2 = torch.tensor([[1.0, 1.0, -4.0], [0.2, 0.1, 0.0]], requires_grad=True)
    p2 = entmax_15(z2, dim=-1)
    assert torch.allclose(p2.sum(dim=-1), torch.ones(2), atol=1e-6)
    assert p2[0, 2].item() == 0.0
    assert p2[0, 0].item() == pytest.approx(0.5, abs=1e-5)
    loss = (p2 * torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])).sum()
    loss.backward()
    assert torch.isfinite(z2.grad).all()
    assert z2.grad[1, 1].item() > 0.0


def test_abtt_and_woodbury_zca_shapes_and_invariance():
    rng = np.random.default_rng(7)
    # Create anisotropic vectors with strong shared PC
    pc = rng.standard_normal((1, 64))
    X = 10.0 * rng.standard_normal((80, 1)) @ pc + rng.standard_normal((80, 64))
    normer = ABTTNormalizer.fit(X, rank_r=3)
    Xn = normer.transform_np(X)
    assert Xn.shape == X.shape
    norms = np.linalg.norm(Xn, axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    # Shared PC energy should drop sharply after ABTT-3
    raw_cos = (X / np.linalg.norm(X, axis=-1, keepdims=True)) @ (X / np.linalg.norm(X, axis=-1, keepdims=True)).T
    abtt_cos = Xn @ Xn.T
    tri = np.triu_indices(len(X), k=1)
    assert np.abs(abtt_cos[tri]).mean() < np.abs(raw_cos[tri]).mean() * 0.4

    # Check torch parity
    Xt = torch.from_numpy(X.astype(np.float32))
    assert torch.allclose(normer.transform_torch(Xt), torch.from_numpy(Xn), atol=1e-5)

    zca = ThinWoodburyZCA.fit(X, shrinkage=0.1)
    Xz = zca.transform_np(X)
    assert Xz.shape == X.shape
    assert np.all(np.isfinite(Xz))


def test_causal_ordering_and_regime_classifier():
    assert get_causal_horizon([18, 19, 20]) == list(range(19))
    assert_causal_ordering([4], [17], [18, 19, 20], attn_scope_layer=16)
    with pytest.raises(ValueError, match="Causal 1-pass violation"):
        assert_causal_ordering([4], [19], [18, 19, 20])
    with pytest.raises(ValueError, match="Causal 1-pass violation"):
        assert_causal_ordering([4], [17], [18, 19, 20], attn_scope_layer=19)

    assert classify_regime_verdict(
        tap_ood_auroc=0.98, tap_pool5_auroc=0.96, tap_prose_block=1.0,
        tap_ood_abs90=0.90, tap_pool5_abs90=0.85, tap_gated_em90=0.80, tap_gated_alias_em90=0.35,
        pin_up_ood_auroc=0.70, pin_up_pool5_auroc=0.95, pin_up_prose_block=1.0,
        pin_up_ood_abs90=0.20, pin_up_pool5_abs90=0.80, pin_up_gated_em90=0.80, pin_up_gated_alias_em90=0.35,
        coup_ood_auroc=0.85, coup_pool5_auroc=0.86, coup_ood_abs90=0.50, coup_pool5_abs90=0.55,
        oracle_min_auroc=0.97, boot_ci_lo_vs_pin=0.10, boot_ci_lo_vs_coup=0.05,
    ) == "DECOUPLED_WIN"
    assert classify_regime_verdict(
        tap_ood_auroc=0.97, tap_pool5_auroc=0.96, tap_prose_block=1.0,
        tap_ood_abs90=0.85, tap_pool5_abs90=0.85, tap_gated_em90=0.80, tap_gated_alias_em90=0.35,
        pin_up_ood_auroc=0.96, pin_up_pool5_auroc=0.95, pin_up_prose_block=0.95,
        pin_up_ood_abs90=0.83, pin_up_pool5_abs90=0.83, pin_up_gated_em90=0.80, pin_up_gated_alias_em90=0.35,
        coup_ood_auroc=0.96, coup_pool5_auroc=0.95, coup_ood_abs90=0.83, coup_pool5_abs90=0.83,
        oracle_min_auroc=0.98, boot_ci_lo_vs_pin=0.0, boot_ci_lo_vs_coup=0.0,
    ) == "FIXED_SUFFICIENT"


def test_joint_tap_gate_recovers_planted_decoupled_layers():
    rng = np.random.default_rng(42)
    n_fit, n_opt, d, n_l = 120, 80, 32, 6
    y_fit = np.array([1] * (n_fit // 2) + [0] * (n_fit // 2), dtype=np.float32)
    y_opt = np.array([1] * (n_opt // 2) + [0] * (n_opt // 2), dtype=np.float32)
    fids = np.array(([0, 1] * (n_fit // 2)), dtype=np.int64)

    # Plant: layer 1 is noisy for rel; layer 4 is clean & template-invariant for rel;
    # layer 0 overfits frame 0 vs frame 1!
    X_fit, X_opt = {}, {}
    w_true = np.zeros(d, dtype=np.float32)
    w_true[0] = 1.0
    for li in range(n_l):
        if li == 4:
            sig_f, sig_o, tmpl_shift = 2.5, 2.5, 0.0
        elif li == 0:
            sig_f, sig_o, tmpl_shift = 3.0, 0.0, 4.0  # overfits templates!
        else:
            sig_f, sig_o, tmpl_shift = 0.2, 0.2, 0.5
        xf = rng.standard_normal((n_fit, d)).astype(np.float32)
        xf[:, 0] += sig_f * (2 * y_fit - 1) + tmpl_shift * (2 * fids - 1)
        xo = rng.standard_normal((n_opt, d)).astype(np.float32)
        xo[:, 0] += sig_o * (2 * y_opt - 1)
        X_fit[li] = xf
        X_opt[li] = xo

    probes, alpha, meta = fit_joint_tap_gate_rel(
        X_fit, y_fit, fids, X_opt, y_opt, layers=list(range(n_l)), steps=250, seed=7
    )
    assert int(np.argmax(alpha)) == 4
    assert alpha[4] > 0.7
    assert meta["entmax_sparsity"] >= 0.5

    # Plant key signal at layer 1 (and alias signal at layer 1, NOT layer 0!)
    S_opt = {li: rng.standard_normal(n_opt).astype(np.float32) * 0.5 for li in range(n_l)}
    S_opt[0] += 2.0 * (2 * y_opt - 1)
    S_opt[1] += 2.5 * (2 * y_opt - 1)
    ap = {li: rng.standard_normal(30).astype(np.float32) * 0.3 for li in range(n_l)}
    an = {li: rng.standard_normal(30).astype(np.float32) * 0.3 for li in range(n_l)}
    ap[0] += 0.0  # raw subword fails on aliases
    an[0] += 0.0
    ap[1] += 3.0  # semantic binding succeeds on aliases
    an[1] -= 0.0
    beta, kmeta = fit_joint_tap_gate_key(
        S_opt, y_opt, layers=list(range(n_l)),
        alias_pos_by_layer=ap, alias_neg_by_layer=an, alias_weight=1.0, steps=250, seed=7
    )
    assert int(np.argmax(beta)) == 1
    assert kmeta["beta_weights"][1] > 0.6


def test_disjoint_cal_folds_zero_leakage():
    snap = json.loads(SNAP_PATH.read_text(encoding="utf-8"))
    bench = build_all_benchmarks()
    folds = build_disjoint_cal_folds(snap, bench, n_folds=3, seed=7)
    assert folds["all_clean"] is True
    assert len(folds["cal_null_folds"]) == 3
    assert [len(f) for f in folds["cal_null_folds"]] == [12, 12, 12]
    assert len(folds["L_cal_folds"]) == 3
    assert [len(f) for f in folds["L_cal_folds"]] == [4, 4, 4]
    # 34/36 cal_null entities carry real Wikidata aliases disjoint from IN_DB
    alias_qids = {p["qid"] for p in folds["cal_null_alias_pairs"]}
    in_qids = {e["qid"] for e in snap["in_db_entities"]}
    assert len(alias_qids) >= 30
    assert alias_qids.isdisjoint(in_qids)


def test_dynamic_router_and_clustered_bootstrap():
    rng = np.random.default_rng(7)
    g_mat = rng.standard_normal((60, 4)).astype(np.float32)
    k_mat = rng.standard_normal((60, 4)).astype(np.float32)
    km = np.abs(rng.standard_normal((60, 4))).astype(np.float32)
    y_r = (g_mat[:, 2] > 0).astype(np.float32)
    y_k = (k_mat[:, 1] > 0).astype(np.float32)
    ent = np.abs(rng.standard_normal(60)).astype(np.float32)
    router = DynamicDepthRouterMargin.fit(g_mat, y_r, k_mat, km, y_k, ent, steps=120)
    assert router.fp16_bytes() < 64
    gs, ks = router.route_and_score(g_mat, k_mat, km, ent)
    assert gs.shape == (60,) and ks.shape == (60,)
    assert np.all(np.isfinite(gs)) and np.all(np.isfinite(ks))

    eids = np.repeat(np.arange(15), 4)
    vals = rng.normal(0.1, 0.05, size=60)
    pt, lo, hi = clustered_paired_bootstrap_ci(lambda idx: float(vals[idx].mean()), eids, n_boot=500, seed=7)
    assert lo <= pt <= hi


def test_score_key_tokens_with_scope():
    cos_t = np.array([0.99, 0.10, 0.80, 0.20, 0.05], dtype=np.float32)
    cmask = np.array([False, True, True, True, False])
    sc, idx = score_key_tokens_with_scope(cos_t, cmask, scope="all_tok_mask")
    assert idx == 2 and sc == pytest.approx(0.80)

    aw = np.array([[0.0, 0.02, 0.08, 0.90, 0.0]], dtype=np.float32)
    sc_m, idx_m = score_key_tokens_with_scope(cos_t, cmask, scope="attn_mean", attn_weights=aw)
    assert idx_m == 3 and sc_m == pytest.approx(0.02 * 0.10 + 0.08 * 0.80 + 0.90 * 0.20, abs=1e-5)

    sc_t, idx_t = score_key_tokens_with_scope(cos_t, cmask, scope="attn_topm", attn_weights=aw, top_m=2)
    assert idx_t == 2 and sc_t == pytest.approx(0.80)


# ---------------------------------------------------------------------------
# 2. Cross-Family Tokenizer Mask & Real Post-RoPE GQA Parity Tests (CPU)
# ---------------------------------------------------------------------------

FAMILY_MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", False),
    ("unsloth/Llama-3.2-1B-Instruct", True),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", False),
]


@pytest.mark.skipif(not _have_hf_cache(), reason="Local HF model cache not available")
@pytest.mark.parametrize("model_id,has_bos", FAMILY_MODELS)
def test_cross_family_token_mask_and_post_rope_attn_parity(model_id: str, has_bos: bool, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(HF_HOME_DEFAULT))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    # A. Token mask correctness (no BOS deletion on Qwen/SmolLM2; BOS stripped on Llama; comma-safe clause_window)
    p_ef = wrap_qa("For The Secret of Bacchus, identify the director.")
    p_multi = "1. What is 14 + 9?\n2. What is the director of The Secret of Bacchus?\n3. Tell me Eighteen in the Sun's composer."
    p_free = "Varia is famous for its silver harbor."

    def _decode_kept(prompt: str, strip_qa: bool, clause_w: bool) -> str:
        ids = tok.encode(prompt, add_special_tokens=True)
        t_ids = torch.tensor([ids], dtype=torch.long)
        mask = build_content_token_mask(tok, t_ids, strip_qa_wrapper=strip_qa, clause_window=clause_w)[0]
        kept = [ids[i] for i in range(len(ids)) if bool(mask[i])]
        return tok.decode(kept, skip_special_tokens=False)

    kept_free = _decode_kept(p_free, True, False)
    assert "Varia" in kept_free, f"{model_id} dropped first token on free prompt: {kept_free!r}"
    if has_bos:
        ids_f = tok.encode(p_free, add_special_tokens=True)
        m_f = build_content_token_mask(tok, torch.tensor([ids_f]), strip_qa_wrapper=True)[0]
        assert not bool(m_f[0]), f"{model_id} should strip BOS token 0"

    kept_ef = _decode_kept(p_ef, True, True)
    assert "Bacchus" in kept_ef and "director" in kept_ef, f"{model_id} clause_window broke ent_first: {kept_ef!r}"
    assert "Question:" not in kept_ef and "Answer:" not in kept_ef

    kept_multi = _decode_kept(p_multi, True, True)
    assert "Eighteen" in kept_multi and "Bacchus" not in kept_multi and "14 + 9" not in kept_multi, (
        f"{model_id} clause_window leaked earlier clause: {kept_multi!r}"
    )

    types = classify_prompt_token_types(tok, tok.encode(p_ef, add_special_tokens=True), "The Secret of Bacchus", "director", p_ef)
    assert "ent_span" in types and "rel_tok" in types

    # B. Exact Post-RoPE GQA single-row attention parity under left-padding & sdpa vs eager float32
    prompts = [p_ef, wrap_qa("What is the composer of Northless?")]
    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    mlen = max(len(s) for s in seqs)
    in_ids = torch.full((2, mlen), int(tok.pad_token_id), dtype=torch.long)
    amask = torch.zeros((2, mlen), dtype=torch.long)
    for bi, s in enumerate(seqs):
        in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
        amask[bi, mlen - len(s) :] = 1

    check_layers = [0, 2]
    m_eager = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="eager", local_files_only=True, low_cpu_mem_usage=True
    )
    m_eager.eval()
    with LastTokenAttnExtractor(m_eager, check_layers, fallback_amask_fn=lambda: amask) as ext_e:
        with torch.no_grad():
            out_e = m_eager(input_ids=in_ids, attention_mask=amask, use_cache=False, output_attentions=True)
    eager_rows = {li: out_e.attentions[li][:, :, -1, :].detach().float() for li in check_layers}
    for li in check_layers:
        diff_e = float((ext_e.attn_rows[li] - eager_rows[li]).abs().max().item())
        # Qwen2.5 L0 has |q_proj| ~ 80; FP32 GEMV (q_last) vs GEMM (full q) yields ~7e-6 q-diff -> ~3.8e-5 softmax diff (mean ~7e-7).
        assert diff_e <= 1e-4, f"{model_id} layer {li}: exact eager hook diff={diff_e:.3e} > 1e-4"
    del out_e, m_eager

    m_sdpa = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True
    )
    m_sdpa.eval()
    with LastTokenAttnExtractor(m_sdpa, check_layers, fallback_amask_fn=lambda: amask) as ext:
        with torch.no_grad():
            _ = m_sdpa(input_ids=in_ids, attention_mask=amask, use_cache=False)
    for li in check_layers:
        assert li in ext.attn_rows, f"{model_id}: missing attn row at layer {li}"
        diff = float((ext.attn_rows[li] - eager_rows[li]).abs().max().item())
        assert diff <= 1e-4, f"{model_id} layer {li}: post-RoPE GQA sdpa diff={diff:.3e} > 1e-4"
    del m_sdpa


# ---------------------------------------------------------------------------
# 3. Causal 1-Pass Invariance & KV-Cache Multi-Token Latch Test (Qwen-0.5B CPU)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _have_hf_cache(), reason="Local HF model cache not available")
def test_causal_invariance_and_kv_cache_multitoken_latch(monkeypatch):
    monkeypatch.setenv("HF_HOME", str(HF_HOME_DEFAULT))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True
    )
    model.eval()

    # Build a synthetic non-zero gate_up_down cartridge at L_write = [10, 11]
    torch.manual_seed(7)
    write_layers = [10, 11]
    deltas, proj_deltas = {}, {}
    for li in write_layers:
        mlp = model.model.layers[li].mlp
        pmap = {}
        for pr in ("gate_proj", "up_proj", "down_proj"):
            w_shape = getattr(mlp, pr).weight.shape
            pmap[pr] = torch.randn(w_shape, dtype=torch.float32) * 0.005
        proj_deltas[li] = pmap
        deltas[li] = pmap["down_proj"]
    cart = DBCartridge(
        name="toy_gud", method="test", layers=write_layers, deltas=deltas, metadata={}, proj_deltas=proj_deltas
    )

    prompts = [
        wrap_qa("What is the director of The Secret of Bacchus?"),
        wrap_qa("Tell me Northless's composer."),
    ]
    # Include l0 = min(L_write) = 10 to test pre-hook ordering before gate_proj!
    inv = verify_causal_tap_invariance(model, tok, cart, [2, 6, 10], prompts)
    assert inv["max_abs_causal_u_diff"] == 0.0
    assert inv["max_abs_restore_diff"] == 0.0

    # Fit dummy probes & key bank on prompt 0 vs 1, forcing gamma=1 on prompt 0 and gamma=0 on prompt 1
    d = model.config.hidden_size
    probe_10 = fit_layer_rel_probe(
        np.vstack([np.ones((8, d)), -np.ones((8, d))]).astype(np.float32),
        np.array([1] * 8 + [0] * 8, dtype=np.float32),
        layer=10,
    )
    # Build two separate gates: one always-ON (tau=-1e6) and one always-OFF (tau=+1e6)
    k_bank = np.ones((4, d), dtype=np.float32) / np.sqrt(d)
    normer = ABTTNormalizer(rank_r=0, mu_bg=np.zeros(d, dtype=np.float32), u_r=np.zeros((d, 0), dtype=np.float32))

    def _make_gate(tau: float) -> DecoupledTapGate:
        return DecoupledTapGate(
            name=f"latch_{tau}",
            write_layers=write_layers,
            rel_layers=[10],
            rel_weights=[1.0],
            rel_probes={10: probe_10},
            key_layers=[3],
            key_weights=[1.0],
            key_banks={3: k_bank},
            key_normalizers={3: normer},
            key_h0_mean={3: 0.0},
            key_h0_std={3: 1.0},
            tau_g=tau,
            tau_k=tau,
            tok=tok,
            key_scope="attn_topm",
            attn_scope_layer=10,
        )

    ids = tok.encode(prompts[0], return_tensors="pt", add_special_tokens=True)
    am = torch.ones_like(ids)

    # Reference 1: bare generation (gamma = 0)
    with torch.no_grad():
        gen_bare = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)

    # Reference 2: unconditionally mounted generation (gamma = 1)
    handles = []
    try:
        for li, pr, dt in cart.iter_proj_deltas():
            mod = getattr(model.model.layers[li].mlp, pr)
            def _hk(_m, inp, out, d_t=dt):
                return out + (inp[0].float() @ d_t.T).to(out.dtype)
            handles.append(mod.register_forward_hook(_hk))
        with torch.no_grad():
            gen_mnt = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    finally:
        for h in handles:
            h.remove()

    # Confirm the perturbation actually changes generated tokens so the latch test is non-vacuous
    assert not torch.equal(gen_bare, gen_mnt), "Synthetic cartridge perturbation did not change output tokens!"

    # Test gate ALWAYS-OFF -> bit-exact match with gen_bare
    g_off = _make_gate(tau=1e6)
    with g_off.attach_1pass(model, cart, attention_mask_fn=lambda: am, input_ids_fn=lambda: ids) as st_off:
        with torch.no_grad():
            gen_off = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    assert torch.equal(gen_off, gen_bare)
    assert st_off["prefill_calls"] == 1 and st_off["decode_calls"] >= 1

    # Test gate ALWAYS-ON -> bit-exact match with gen_mnt across ALL multi-token decode steps!
    g_on = _make_gate(tau=-1e6)
    with g_on.attach_1pass(model, cart, attention_mask_fn=lambda: am, input_ids_fn=lambda: ids) as st_on:
        with torch.no_grad():
            gen_on = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=10, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    assert torch.equal(gen_on, gen_mnt)
    assert st_on["prefill_calls"] == 1 and st_on["decode_calls"] >= 1
    assert st_on["last_gamma_mean"] == 1.0


def test_fit_attn_scope_head_weights_recovers_mover_head():
    rng = np.random.default_rng(7)
    n_p, n_h, t_len = 24, 8, 12
    attn_rows, tgt_ms, dis_ms, cms = [], [], [], []
    for _ in range(n_p):
        cm = np.ones(t_len, dtype=bool)
        cm[0] = False
        cm[-1] = False
        tm = np.zeros(t_len, dtype=bool)
        dm = np.zeros(t_len, dtype=bool)
        t_pos = int(rng.integers(1, 5))
        d_pos = int(rng.integers(6, 10))
        tm[t_pos : t_pos + 2] = True
        dm[d_pos : d_pos + 2] = True
        aw = rng.uniform(0.01, 0.05, size=(n_h, t_len)).astype(np.float32)
        aw[3, tm] = 0.45  # Head 3 = entity mover to target
        aw[5, dm] = 0.45  # Head 5 = distractor mover
        aw = aw / aw.sum(axis=-1, keepdims=True)
        attn_rows.append(aw)
        tgt_ms.append(tm)
        dis_ms.append(dm)
        cms.append(cm)

    omega, meta = fit_attn_scope_head_weights(attn_rows, tgt_ms, dis_ms, cms, steps=250, seed=7)
    assert omega.shape == (n_h,)
    assert abs(float(omega.sum()) - 1.0) < 1e-5
    assert float(omega[3]) > 0.80
    assert float(omega[5]) < 0.05
    assert meta["mean_contrast"] > meta["uniform_mean_contrast"] + 0.50
    assert meta["fp16_bytes"] == 16

    # Also verify CAL dual-entity prompt builder stays strictly inside cal_fold_entities
    snap = json.loads(SNAP_PATH.read_text(encoding="utf-8"))
    bench = build_all_benchmarks()
    folds = build_disjoint_cal_folds(snap, bench, n_folds=3, seed=7)
    dual = build_cal_dual_entity_prompts(snap, folds["cal_null_folds"][0])
    assert len(dual) >= 12
    assert {d["position"] for d in dual} == {"first", "second"}
    in_labels = {e["label"] for e in snap["in_db_entities"]}
    for d in dual:
        assert d["target"] not in in_labels and d["distractor"] not in in_labels


def test_decoupled_tap_gate_per_probe_pool_mode_parity():
    rng = np.random.default_rng(7)
    d = 16
    class _ToyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(d, d, bias=False)
            self.up_proj = nn.Linear(d, d, bias=False)
            self.down_proj = nn.Linear(d, d, bias=False)
        def forward(self, x):
            return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))
    class _ToyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _ToyMLP()
        def forward(self, x):
            return x + self.mlp(x)
    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_ToyLayer() for _ in range(4)])
        def forward(self, x):
            h = x
            for ly in self.model.layers:
                h = ly(h)
            return h

    model = _ToyModel().eval()
    # Provide dummy cartridge at layers [2, 3]
    cart = DBCartridge(
        name="toy", method="test", layers=[2, 3],
        deltas={2: torch.zeros(d, d), 3: torch.zeros(d, d)},
        metadata={},
        proj_deltas={2: {"down_proj": torch.zeros(d, d)}, 3: {"down_proj": torch.zeros(d, d)}},
    )
    X_fit = np.vstack([rng.normal(2.0, 0.3, (12, d)), rng.normal(-2.0, 0.3, (12, d))]).astype(np.float32)
    y_fit = np.array([1] * 12 + [0] * 12, dtype=np.float32)
    p_mean = fit_layer_rel_probe(X_fit, y_fit, layer=1, pool_mode="mean")
    p_last = fit_layer_rel_probe(X_fit, y_fit, layer=2, pool_mode="last")
    k_bank = np.ones((3, d), dtype=np.float32) / np.sqrt(d)
    normer = ABTTNormalizer(rank_r=0, mu_bg=np.zeros(d, dtype=np.float32), u_r=np.zeros((d, 0), dtype=np.float32))
    gate = DecoupledTapGate(
        name="mp", write_layers=[2, 3],
        rel_layers=[1, 2], rel_weights=[0.5, 0.5], rel_probes={1: p_mean, 2: p_last},
        key_layers=[0], key_weights=[1.0], key_banks={0: k_bank}, key_normalizers={0: normer},
        key_h0_mean={0: 0.0}, key_h0_std={0: 1.0}, tau_g=0.0, tau_k=0.0,
    )
    x = torch.randn(2, 6, d)
    # Capture ground-truth mlp_u inputs
    u_cap = {}
    hs = []
    for li in (0, 1, 2):
        def _c(_m, inp, idx=li):
            u_cap[idx] = inp[0].detach().numpy()
        hs.append(model.model.layers[li].mlp.register_forward_pre_hook(_c))
    with torch.no_grad():
        _ = model(x)
    for h in hs:
        h.remove()

    # Check score_cached with tuple keys (li, pool_mode)
    rel_feats = {
        (1, "mean"): u_cap[1].mean(axis=1),
        (2, "last"): u_cap[2][:, -1, :],
    }
    u0_n = u_cap[0] / np.maximum(np.linalg.norm(u_cap[0], axis=-1, keepdims=True), 1e-8)
    k_cos = {0: [(u0_n[bi] @ k_bank.T) for bi in range(2)]}
    cmasks = [np.ones(6, dtype=bool), np.ones(6, dtype=bool)]
    g_c, k_c, _ = gate.score_cached(rel_feats, k_cos, cmasks)

    with gate.attach_1pass(model, cart, attention_mask_fn=lambda: torch.ones(2, 6, dtype=torch.long)) as st:
        with torch.no_grad():
            _ = model(x)
    assert np.allclose(g_c, st["latched_g"].numpy(), atol=1e-5)
    assert np.allclose(k_c, st["latched_k"].numpy(), atol=1e-5)

    # Also smoke-test fit_joint_tap_gate_rel_multipool
    xf_c = {(0, "last"): X_fit, (0, "mean"): X_fit * 1.5, (1, "last"): rng.normal(0, 1, X_fit.shape).astype(np.float32)}
    fids = np.array([0, 1] * 12, dtype=np.int64)
    probes_mp, alpha_mp, cands_mp, meta_mp = fit_joint_tap_gate_rel_multipool(
        xf_c, y_fit, fids, xf_c, y_fit, candidates=[(0, "last"), (0, "mean"), (1, "last")], steps=60
    )
    assert len(cands_mp) == 3 and len(probes_mp) == 3
    assert abs(float(alpha_mp.sum()) - 1.0) < 1e-5
    assert probes_mp[(0, "mean")].pool_mode == "mean"
    assert "alpha_weights" in meta_mp


def test_sharding_decoupled_1pass_routing():
    rng = np.random.default_rng(7)
    d = 32
    jl_mat = make_jl_matrix(d, proj_dim=16, seed=7)
    # Shared strong anisotropic PC across all shards and queries
    pc = rng.standard_normal((1, d)).astype(np.float32)
    pc /= np.linalg.norm(pc)
    bg = 5.0 * rng.standard_normal((40, 1)).astype(np.float32) * pc + rng.standard_normal((40, d)).astype(np.float32) * 0.2
    normer = ABTTNormalizer.fit(bg, rank_r=2)

    # Build K=3 decoupled shards: L_write=[3, 4], key_layers=[1], g_rel_layers=[2]
    shards = []
    centers = []
    for si in range(3):
        c = np.zeros(d, dtype=np.float32)
        c[si * 4 : (si + 1) * 4] = 3.0
        centers.append(c)
        raw_keys = c[None, :] + 0.1 * rng.standard_normal((6, d)).astype(np.float32) + 4.0 * pc
        cart = DBCartridge(
            name=f"s{si}", method="test", layers=[3, 4],
            deltas={3: torch.zeros(d, d), 4: torch.zeros(d, d)},
            metadata={"key_space": "mlp_u"},
            proj_deltas={3: {"down_proj": torch.zeros(d, d)}, 4: {"down_proj": torch.zeros(d, d)}},
        )
        # Minimal g_rel_pre duck-type matching PreBandIngressGate interface
        class _DummyGate:
            def __init__(self, target_s: int):
                self.layers = [2]
                self.tau_g_logit = 0.0
                self.size_bytes_fp16 = d * 2
                self.target_s = target_s
            def predict_logits(self, X: np.ndarray) -> np.ndarray:
                return np.where(X[:, self.target_s] > 0.5, 3.0, -3.0).astype(np.float32)
        se = build_shard_entry(
            shard_id=si, name=f"s{si}", cartridge=cart,
            relations=[f"rel_{si}"], key_space="mlp_u",
            g_rel_pre=_DummyGate(si),  # type: ignore[arg-type]
            jl_mat=jl_mat, key_layers=[1],
            k_train_override={1: raw_keys.T},  # col-major (d, N_shard)
            key_normalizers={1: normer},
            g_rel_layers=[2], g_rel_tap_space="mlp_u", g_rel_pool_mode="last",
        )
        shards.append(se)

    bank = ShardedCartridgeBank(shards, jl_mat=jl_mat, tau_shard_by_mode={"fp32": 0.55, "jl64": 0.55, "sign_1bit": 0.55})
    # Queries: 3 IN_DB (one per shard, plus wrapper sink distractor at token 0!) + 1 OOD
    keys_q = []
    cmasks = []
    rel_f = np.zeros((4, d), dtype=np.float32)
    for si in range(3):
        toks = rng.standard_normal((5, d)).astype(np.float32) * 0.1 + 4.0 * pc
        # Poison wrapper token 0 with shard (si+1)%3!
        toks[0] = centers[(si + 1) % 3] + 4.0 * pc
        # Content token 2 belongs to true shard si
        toks[2] = centers[si] + 4.0 * pc
        keys_q.append(toks)
        cmasks.append(np.array([False, True, True, True, False]))
        rel_f[si, si] = 2.0
    # OOD query
    keys_q.append(rng.standard_normal((5, d)).astype(np.float32) * 0.5 + 4.0 * pc)
    cmasks.append(np.array([False, True, True, True, False]))
    rel_f[3, 0] = 2.0  # rel fires shard 0, key must reject!

    cache = QueryFeatureCache(
        prompts=["p0", "p1", "p2", "ood"], h_pre=None,
        keys={1: keys_q}, key_space="mlp_u", pre_layer=None, extract_sec=0.0,
        content_masks=cmasks, rel_feats_by_layer={2: rel_f},
    )
    for mode in ("fp32", "jl64", "sign_1bit"):
        res = bank.route_decoupled_1pass(cache, mode=mode, use_content_mask=True, use_g_rel_chip_select=True, overlapping_schema=False)
        assert list(res["routed_idx"]) == [0, 1, 2, -1], f"mode={mode}: got {res['routed_idx']}"
        assert res["index_kb"] > 0.0
        # Overlapping schema mode should also route all 3 cleanly and reject OOD
        res_ov = bank.route_decoupled_1pass(cache, mode=mode, use_content_mask=True, use_g_rel_chip_select=True, overlapping_schema=True)
        assert list(res_ov["routed_idx"]) == [0, 1, 2, -1], f"mode={mode} overlap: got {res_ov['routed_idx']}"


def test_abtt_svd_nonconvergence_fallback(monkeypatch):
    rng = np.random.default_rng(13)
    base = rng.standard_normal((12, 24)).astype(np.float32)
    # Create a rank-deficient matrix with duplicated rows
    X = np.vstack([base, base, base[:6]])
    norm_exact = ABTTNormalizer.fit(X, rank_r=3)

    real_svd = np.linalg.svd

    def _fail_svd(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", _fail_svd)
    norm_fb = ABTTNormalizer.fit(X, rank_r=3)
    monkeypatch.setattr(np.linalg, "svd", real_svd)

    assert np.allclose(norm_fb.mu_bg, norm_exact.mu_bg, atol=1e-6)
    # Subspace projection (I - U U^T) is sign-invariant across singular vector flips
    q = rng.standard_normal((5, 24)).astype(np.float32)
    y_exact = norm_exact.transform_np(q, normalize=True)
    y_fb = norm_fb.transform_np(q, normalize=True)
    assert np.allclose(y_fb, y_exact, atol=1e-4)
    assert np.isfinite(y_fb).all()


def test_last_token_attn_extractor_qk_norm_hybrid_layers():
    """Offline test: QK-norm + GQA (4Q/2KV) across sliding_attention and full_attention layers."""
    import torch.nn as nn
    import torch.nn.functional as F
    from types import SimpleNamespace
    from ccbg.tap_gate import LastTokenAttnExtractor

    class _MiniRMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.weight = nn.Parameter(torch.linspace(0.8, 1.2, dim))
            self.eps = eps

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            var = xf.pow(2).mean(-1, keepdim=True)
            return (xf * torch.rsqrt(var + self.eps) * self.weight.float()).to(x.dtype)

    def _rot_half(x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1)

    class _SyntheticHybridAttn(nn.Module):
        def __init__(self, d_model: int = 64, n_q: int = 4, n_kv: int = 2, head_dim: int = 16, layer_type: str = "full_attention"):
            super().__init__()
            self.config = SimpleNamespace(num_attention_heads=n_q)
            self.head_dim = head_dim
            self.num_key_value_groups = n_q // n_kv
            self.scaling = head_dim ** -0.5
            self.layer_type = layer_type
            self.q_proj = nn.Linear(d_model, n_q * head_dim, bias=False)
            self.k_proj = nn.Linear(d_model, n_kv * head_dim, bias=False)
            self.q_norm = _MiniRMSNorm(head_dim)
            self.k_norm = _MiniRMSNorm(head_dim)

        def forward(self, hidden_states, position_embeddings=None, attention_mask=None):
            b, t, _ = hidden_states.shape
            q = self.q_norm(self.q_proj(hidden_states).view(b, t, -1, self.head_dim)).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(b, t, -1, self.head_dim)).transpose(1, 2)
            if position_embeddings is not None:
                cos, sin = position_embeddings
                c, s = cos.unsqueeze(1), sin.unsqueeze(1)
                q = (q * c) + (_rot_half(q) * s)
                k = (k * c) + (_rot_half(k) * s)
            k = k[:, :, None, :, :].expand(b, k.shape[1], self.num_key_value_groups, t, self.head_dim).reshape(b, q.shape[1], t, self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
            if attention_mask is not None:
                scores = scores + attention_mask
            probs = F.softmax(scores, dim=-1)
            return hidden_states, probs

    class _SyntheticLayer(nn.Module):
        def __init__(self, layer_type: str):
            super().__init__()
            self.self_attn = _SyntheticHybridAttn(layer_type=layer_type)

    class _SyntheticHybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = SimpleNamespace(layers=nn.ModuleList([
                _SyntheticLayer("sliding_attention"),
                _SyntheticLayer("full_attention"),
            ]))

        def forward(self, hs, pos_by_type, mask_by_type):
            probs = {}
            for li, lyr in enumerate(self.model.layers):
                lt = lyr.self_attn.layer_type
                _, p = lyr.self_attn(hs, position_embeddings=pos_by_type[lt], attention_mask=mask_by_type[lt])
                probs[li] = p
            return probs

    torch.manual_seed(42)
    m = _SyntheticHybridModel()
    m.eval()
    bsz, seqlen, d_model, head_dim = 2, 10, 64, 16
    hs = torch.randn(bsz, seqlen, d_model)
    am_2d = torch.ones((bsz, seqlen), dtype=torch.long)
    am_2d[0, :3] = 0  # left-padded row

    # Different RoPE freqs + YaRN attention_scaling (1.28) on full_attention layers
    angles_s = torch.randn(1, seqlen, head_dim)
    angles_f = torch.randn(1, seqlen, head_dim) * 0.5
    yarn_scale = 1.28
    pos_by_type = {
        "sliding_attention": (angles_s.cos(), angles_s.sin()),
        "full_attention": (angles_f.cos() * yarn_scale, angles_f.sin() * yarn_scale),
    }
    # Build 4D additive mask: pad masked out; sliding mask also masks old tokens
    full_mask = torch.zeros((bsz, 1, seqlen, seqlen), dtype=torch.float32)
    full_mask[0, :, :, :3] = -1e9
    slide_mask = full_mask.clone()
    slide_mask[:, :, -1, :2] = -1e9  # synthetic window strictly excludes tokens 0,1 on both rows
    mask_by_type = {"sliding_attention": slide_mask, "full_attention": full_mask}

    with torch.no_grad(), LastTokenAttnExtractor(m, [0, 1], fallback_amask_fn=lambda: am_2d) as ext:
        ref_probs = m(hs, pos_by_type, mask_by_type)

    for li in (0, 1):
        got = ext.attn_rows[li]
        ref = ref_probs[li][:, :, -1, :]
        assert got.shape == (bsz, 4, seqlen)
        assert torch.isfinite(got).all()
        assert torch.allclose(got.sum(dim=-1), torch.ones((bsz, 4)), atol=1e-5)
        assert float(got[0, :, :3].abs().max()) < 1e-6
        assert float((got - ref).abs().max()) < 1e-5, f"L{li}: diff={float((got - ref).abs().max()):.3e}"
        if li == 0:
            # Verify sliding window mask actually zeroed out early tokens on row 1 too
            assert float(got[1, :, :2].abs().max()) < 1e-6

    # Also verify float16 parity with YaRN attention_scaling (mirrors real Aion checkpoint dtype)
    m_fp16 = m
    m_fp16.model.layers.half()
    hs_fp16 = hs.half()
    pos_fp16 = {k: (c.half(), s.half()) for k, (c, s) in pos_by_type.items()}
    mask_fp16 = {k: v.clamp(min=-1e4).half() for k, v in mask_by_type.items()}
    with torch.no_grad(), LastTokenAttnExtractor(m_fp16, [0, 1], fallback_amask_fn=lambda: am_2d) as ext16:
        ref_probs16 = m_fp16(hs_fp16, pos_fp16, mask_fp16)
    for li in (0, 1):
        got16 = ext16.attn_rows[li].float()
        ref16 = ref_probs16[li][:, :, -1, :].float()
        assert torch.isfinite(got16).all()
        assert torch.allclose(got16.sum(dim=-1), torch.ones((bsz, 4)), atol=1e-3)
        assert float((got16 - ref16).abs().max()) < 2e-3


def test_dynamic_depth_router_separable_route_rel_key():
    """route_rel and route_key match route_and_score bit-for-bit and support mismatched CAL_THRESH lengths."""
    from ccbg.tap_gate import DynamicDepthRouterMargin

    rng = np.random.default_rng(123)
    router = DynamicDepthRouterMargin(
        w_rel_feat=np.array([0.45, -0.1], dtype=np.float32),
        b_rel_layer=np.array([0.2, -0.1, 0.05, 0.3], dtype=np.float32),
        w_key_feat=np.array([0.6, 0.25, -0.05], dtype=np.float32),
        b_key_layer=np.array([-0.2, 0.15, 0.1, 0.0], dtype=np.float32),
        temp=0.85,
    )
    g_mat = rng.standard_normal((19, 4)).astype(np.float32)
    k_mat = rng.standard_normal((19, 4)).astype(np.float32)
    k_marg = rng.uniform(0.0, 0.5, size=(19, 4)).astype(np.float32)
    ent = np.zeros((19,), dtype=np.float32)
    rw = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    kw = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float32)

    g_joint, k_joint = router.route_and_score(g_mat, k_mat, k_marg, ent, base_rel_w=rw, base_key_w=kw)
    g_sep = router.route_rel(g_mat, ent, base_rel_w=rw)
    k_sep = router.route_key(k_mat, k_marg, ent, base_key_w=kw)
    assert np.array_equal(g_sep, g_joint)
    assert np.array_equal(k_sep, k_joint)

    # Mismatched CAL_THRESH sizes (e.g. n_g=37 != n_k=23)
    g_thr = rng.standard_normal((37, 4)).astype(np.float32)
    k_thr = rng.standard_normal((23, 4)).astype(np.float32)
    k_marg_thr = rng.uniform(0.0, 0.5, size=(23, 4)).astype(np.float32)
    g_out = router.route_rel(g_thr, np.zeros((37,), dtype=np.float32), base_rel_w=rw)
    k_out = router.route_key(k_thr, k_marg_thr, np.zeros((23,), dtype=np.float32), base_key_w=kw)
    assert g_out.shape == (37,) and np.isfinite(g_out).all()
    assert k_out.shape == (23,) and np.isfinite(k_out).all()
    # Dynamic routing must differ from naive static uniform mean
    assert not np.allclose(g_out, (g_thr @ rw), atol=1e-4)
    assert not np.allclose(k_out, (k_thr @ kw), atol=1e-4)


