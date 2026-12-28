"""CPU unit tests for Exp 19 (`ccbg/sharding.py` & `scripts/run_exp19_sharded_multicartridge.py`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import AtomicFact, build_all_benchmarks, wrap_qa
from ccbg.bus_controller import LocalMidBandEgress, PreBandIngressGate
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db
from ccbg.sharding import (
    ShardedCartridgeBank,
    benchmark_ktrain_index_scaling,
    build_shard_entry,
    calibrate_tau_shard,
    compression_ratio_bytes,
    hamming_cosine_approx,
    make_jl_matrix,
    measure_restore_diff,
    mount_additive_sum,
    mount_single_shard,
    pack_1bit_sign,
    project_jl64,
    revoke_single_fact_in_shard,
)
from scripts.run_exp19_sharded_multicartridge import parse_args, run_exp19
from tests.test_library_and_splice import _NewlineAndSpecialToyTokenizer, _ToyCausalLM


def _make_toy(seed: int = 0, vocab_size: int = 128, n_layers: int = 6, d: int = 16, d_ff: int = 32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _ToyCausalLM(vocab_size=vocab_size, n_layers=n_layers, d=d, d_ff=d_ff)
    model.eval()
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=vocab_size)
    return model, tok


def _make_toy_cartridge(
    layer_ids: tuple[int, ...] = (2, 3),
    d: int = 16,
    d_ff: int = 32,
    n_facts: int = 4,
    scale: float = 0.05,
    seed: int = 0,
    key_space: str = "mlp_u",
) -> DBCartridge:
    g = torch.Generator().manual_seed(seed)
    key_dim = d if key_space == "mlp_u" else d_ff
    proj_deltas = {}
    deltas = {}
    k_train = {}
    a_mean = {}
    for li in layer_ids:
        dw_down = torch.randn((d, d_ff), generator=g) * scale
        dw_gate = torch.randn((d_ff, d), generator=g) * scale
        dw_up = torch.randn((d_ff, d), generator=g) * scale
        proj_deltas[li] = {"gate_proj": dw_gate, "up_proj": dw_up, "down_proj": dw_down}
        deltas[li] = dw_down
        k_train[li] = torch.randn((key_dim, n_facts), generator=g)
        a_mean[li] = torch.zeros((key_dim,), dtype=torch.float32)
    return DBCartridge(
        name=f"toy_{seed}",
        method="toy",
        layers=list(layer_ids),
        deltas=deltas,
        proj_deltas=proj_deltas,
        metadata={"key_space": key_space, "K_train": k_train, "a_anchor_mean": a_mean, "n_params_lowrank": 3 * 2 * (d + d_ff) * len(layer_ids)},
    )


def _make_const_egress(layers: tuple[int, ...], *, always_hit: bool) -> LocalMidBandEgress:
    X = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    y = np.array([1, 1] if always_hit else [0, 0], dtype=np.int64)
    # LogisticRegression needs 2 classes; train on opposing labels with extreme intercept
    y_fit = np.array([0, 1], dtype=np.int64)
    sc_2a = StandardScaler().fit(X)
    clf_2a = LogisticRegression(max_iter=200).fit(sc_2a.transform(X), y_fit)
    clf_2a.coef_[:] = 0.0
    clf_2a.intercept_[:] = 10.0 if always_hit else -10.0

    Xb = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    sc_2b = StandardScaler().fit(Xb)
    clf_2b = LogisticRegression(max_iter=200).fit(sc_2b.transform(Xb), y_fit)
    clf_2b.coef_[:] = 0.0
    clf_2b.intercept_[:] = 10.0 if always_hit else -10.0
    return LocalMidBandEgress(layers=list(layers), scaler_2a=sc_2a, clf_2a=clf_2a, scaler_2b=sc_2b, clf_2b=clf_2b, s_key_floor=None, tau_c=0.5)


def _make_linear_ingress(layer_pre: int, target_dir: np.ndarray, tau: float = 0.0) -> PreBandIngressGate:
    d = len(target_dir)
    X = np.vstack([-target_dir[None, :], target_dir[None, :]])
    y = np.array([0, 1], dtype=np.int64)
    sc = StandardScaler().fit(X)
    sc.mean_[:] = 0.0
    sc.scale_[:] = 1.0
    clf = LogisticRegression(max_iter=200).fit(X, y)
    clf.coef_[:] = (target_dir / max(np.linalg.norm(target_dir), 1e-8))[None, :]
    clf.intercept_[:] = 0.0
    return PreBandIngressGate(layers=[layer_pre], include_post_tap=False, scaler=sc, clf=clf, tau_g_logit=tau)


def test_compressed_ktrain_encoders_ratios_determinism_and_fidelity() -> None:
    rng = np.random.default_rng(7)
    # Exact exp10_v2 ratios: d=896 -> 32x (1-bit) and 28x (JL64 fp16); d_ff=4864 -> 152x (JL64 fp16)
    mat_896 = rng.standard_normal((128, 896)).astype(np.float32)
    packed_1b = pack_1bit_sign(mat_896)
    jl_896 = make_jl_matrix(896, proj_dim=64, seed=7)
    proj_896 = project_jl64(mat_896, jl_896)

    assert np.array_equal(jl_896, make_jl_matrix(896, proj_dim=64, seed=7))
    assert packed_1b.dtype == np.uint8 and packed_1b.shape == (128, 112)
    assert proj_896.dtype == np.float16 and proj_896.shape == (128, 64)
    assert np.all(np.isfinite(proj_896.astype(np.float32)))

    assert abs(compression_ratio_bytes(mat_896.nbytes, packed_1b.nbytes) - 32.0) < 1e-6
    assert abs(compression_ratio_bytes(mat_896.nbytes, proj_896.nbytes) - 28.0) < 1e-6

    mat_4864 = rng.standard_normal((16, 4864)).astype(np.float32)
    jl_4864 = make_jl_matrix(4864, proj_dim=64, seed=7)
    proj_4864 = project_jl64(mat_4864, jl_4864)
    assert abs(compression_ratio_bytes(mat_4864.nbytes, proj_4864.nbytes) - 152.0) < 1e-6

    # Verify non-multiple-of-8 dim exactness for Hamming cosine vs explicit sign dot product
    mat_odd = rng.standard_normal((32, 37)).astype(np.float32)
    p_odd = pack_1bit_sign(mat_odd)
    h_sim = hamming_cosine_approx(p_odd[:8], p_odd, dim=37)
    sgn = np.where(mat_odd >= 0.0, 1.0, -1.0).astype(np.float32)
    exact_sim = (sgn[:8] @ sgn.T) / 37.0
    assert np.allclose(h_sim, exact_sim, atol=1e-5)

    # Ranking fidelity on noisy queries
    noise = rng.standard_normal(mat_896.shape).astype(np.float32) * 0.4
    q_noisy = mat_896[:20] + noise[:20]
    sim_1b = hamming_cosine_approx(pack_1bit_sign(q_noisy), packed_1b, dim=896)
    sim_jl = project_jl64(q_noisy, jl_896).astype(np.float32) @ proj_896.astype(np.float32).T
    assert float(np.mean(np.argmax(sim_1b, axis=1) == np.arange(20))) >= 0.95
    assert float(np.mean(np.argmax(sim_jl, axis=1) == np.arange(20))) >= 0.95


def test_additive_sum_composes_deltas_not_last_hook_overwrite() -> None:
    model, tok = _make_toy(seed=3, d=16, d_ff=32)
    c0 = _make_toy_cartridge(layer_ids=(2, 3), d=16, d_ff=32, scale=0.1, seed=10)
    c1 = _make_toy_cartridge(layer_ids=(2, 3), d=16, d_ff=32, scale=0.1, seed=20)
    jl = make_jl_matrix(16, proj_dim=8, seed=7)
    s0 = build_shard_entry(0, "s0", c0, relations=("a", "b"), jl_mat=jl)
    s1 = build_shard_entry(1, "s1", c1, relations=("a", "b"), jl_mat=jl)

    prompt = wrap_qa("What is the emblem of Alpha?")
    ids = tok.encode(prompt, return_tensors="pt", add_special_tokens=True)
    with torch.no_grad():
        base_logits = model(input_ids=ids).logits.detach().clone()
    with mount_single_shard(model, s0):
        with torch.no_grad():
            l0 = model(input_ids=ids).logits.detach().clone()
    with mount_single_shard(model, s1):
        with torch.no_grad():
            l1 = model(input_ids=ids).logits.detach().clone()

    with mount_additive_sum(model, [s0, s1]) as summed:
        assert torch.allclose(summed[(2, "down_proj")], c0.proj_deltas[2]["down_proj"] + c1.proj_deltas[2]["down_proj"], atol=1e-6)
        assert torch.allclose(summed[(3, "gate_proj")], c0.proj_deltas[3]["gate_proj"] + c1.proj_deltas[3]["gate_proj"], atol=1e-6)
        with torch.no_grad():
            l_sum = model(input_ids=ids).logits.detach().clone()

    # Must NOT match s1-only or s0-only overwrite!
    assert float((l_sum - l1).abs().max().item()) > 1e-3
    assert float((l_sum - l0).abs().max().item()) > 1e-3
    # Verify exact single-hook numeric equivalence against manually summed DBCartridge
    merged_proj = {
        li: {pr: c0.proj_deltas[li][pr] + c1.proj_deltas[li][pr] for pr in ("gate_proj", "up_proj", "down_proj")}
        for li in (2, 3)
    }
    c_merged = DBCartridge(name="merged", method="toy", layers=[2, 3], deltas={li: merged_proj[li]["down_proj"] for li in (2, 3)}, proj_deltas=merged_proj, metadata={"K_train": {}, "a_anchor_mean": {}})
    from ccbg.bus_controller import _build_parallel_delta_hooks
    handles, _ = _build_parallel_delta_hooks(model, c_merged)
    try:
        with torch.no_grad():
            l_manual = model(input_ids=ids).logits.detach().clone()
    finally:
        for h in handles:
            h.remove()
    assert float((l_sum - l_manual).abs().max().item()) < 1e-5
    assert measure_restore_diff(model, tok, prompt, base_logits) == 0.0


def test_bank_routing_modes_top2_fallback_and_restore_zero() -> None:
    model, tok = _make_toy(seed=5, d=16, d_ff=32)
    prompts = [wrap_qa("What is the emblem of Alpha?"), wrap_qa("What is the league of Beta?")]
    probe = prompts[0]
    ids = tok.encode(probe, return_tensors="pt", add_special_tokens=True)
    with torch.no_grad():
        base_logits = model(input_ids=ids).logits.detach().clone()

    # Build temporary dummy bank to extract real cached key vectors for deterministic routing
    jl = make_jl_matrix(16, proj_dim=8, seed=7)
    tmp_c0 = _make_toy_cartridge(layer_ids=(2, 3), d=16, d_ff=32, seed=1)
    tmp_s0 = build_shard_entry(0, "s0", tmp_c0, relations=("emblem", "relic"), jl_mat=jl)
    tmp_bank = ShardedCartridgeBank([tmp_s0], jl_mat=jl)
    cache = tmp_bank.extract_query_cache(model, tok, prompts, pre_layer=1, key_layers=(2, 3), key_space="mlp_u")

    # Shard 0 matches prompt 0's exact key vector; Shard 1 matches prompt 1's exact key vector
    c0 = _make_toy_cartridge(layer_ids=(2, 3), d=16, d_ff=32, seed=11)
    c1 = _make_toy_cartridge(layer_ids=(2, 3), d=16, d_ff=32, seed=22)
    for li in (2, 3):
        c0.metadata["K_train"][li] = torch.from_numpy(cache.keys[li][0][-1:, :].T.copy())
        c1.metadata["K_train"][li] = torch.from_numpy(cache.keys[li][1][-1:, :].T.copy())

    g0 = _make_linear_ingress(1, cache.h_pre[0], tau=0.0)
    g1 = _make_linear_ingress(1, cache.h_pre[1], tau=0.0)
    # Force shard 0 egress to MISS and shard 1 egress to HIT to exercise top-2 fallback!
    s0 = build_shard_entry(0, "s0", c0, relations=("emblem", "relic"), g_rel_pre=g0, egress=_make_const_egress((2, 3), always_hit=False), jl_mat=jl)
    s1 = build_shard_entry(1, "s1", c1, relations=("league", "banner"), g_rel_pre=g1, egress=_make_const_egress((2, 3), always_hit=True), jl_mat=jl)
    bank = ShardedCartridgeBank([s0, s1], jl_mat=jl)

    # 1. g_rel_disjoint routes prompt 0 -> shard 0, prompt 1 -> shard 1
    gr = bank.route_g_rel_disjoint(cache, tau_g=-10.0)
    assert gr["top1_idx"].tolist() == [0, 1]

    # 2. ktrain_top1 across all 3 modes mounts ONLY 1 shard
    for kt_mode in ("fp32", "sign_1bit", "jl64"):
        r1 = bank.route_with_egress_fallback(model, tok, cache, mode=kt_mode, tau_shard=-1.0, allow_top2_fallback=False)
        assert r1["routing"]["top1_idx"][0] == 0
        assert r1["routing"]["top1_idx"][1] == 1
        assert np.all(r1["n_active_shards"] == 1)
        assert not bool(r1["final_hit"][0]) and bool(r1["final_hit"][1])
        assert not np.any(r1["top2_used"])

        # 3. ktrain_top2_fallback rescues prompt 0 via shard 1 when shard 0 returns MISS!
        r2 = bank.route_with_egress_fallback(model, tok, cache, mode=kt_mode, tau_shard=-1.0, allow_top2_fallback=True)
        assert bool(r2["top2_used"][0]) and not bool(r2["top2_used"][1])
        assert r2["final_shard_idx"].tolist() == [1, 1]
        assert bool(r2["final_hit"][0]) and bool(r2["final_hit"][1])
        assert np.all(r2["n_active_shards"] == 1)

    assert measure_restore_diff(model, tok, probe, base_logits) == 0.0


def test_revoke_single_fact_updates_only_owning_shard() -> None:
    model, tok = _make_toy(seed=11, d=16, d_ff=32)
    facts_s0 = [
        AtomicFact(
            entity="Balkon", relation="emblem", value="lamp", world="s0",
            paraphrases=("The emblem of Balkon is lamp.",),
            eval_prompt=wrap_qa("What is the emblem of Balkon?"),
            distractors=("drum", "kite"),
            train_qa_prompts=(wrap_qa("Identify the emblem of Balkon."), wrap_qa("For Balkon, identify the emblem.")),
            cal_qa_prompts=(wrap_qa("Under which emblem is Balkon cataloged?"),),
            eval_qa_prompts=(wrap_qa("What is the emblem of Balkon?"),),
        ),
        AtomicFact(
            entity="Melton", relation="emblem", value="drum", world="s0",
            paraphrases=("The emblem of Melton is drum.",),
            eval_prompt=wrap_qa("What is the emblem of Melton?"),
            distractors=("lamp", "kite"),
            train_qa_prompts=(wrap_qa("Identify the emblem of Melton."), wrap_qa("For Melton, identify the emblem.")),
            cal_qa_prompts=(wrap_qa("Under which emblem is Melton cataloged?"),),
            eval_qa_prompts=(wrap_qa("What is the emblem of Melton?"),),
        ),
    ]
    bench = build_all_benchmarks()
    anchors = list(bench["L_cal"][:2])
    jl = make_jl_matrix(16, proj_dim=8, seed=7)
    cart0 = build_value_masked_kl_mlp_db(model, tok, facts_s0, db_layers=[2, 3], anchor_texts=anchors, arch="gate_up_down", rank=2, epochs=1, batch_size=2, seed=1)
    s0 = build_shard_entry(0, "s0", cart0, relations=("emblem",), jl_mat=jl, n_facts=len(facts_s0), fact_ids=[f"{f.entity}:{f.relation}" for f in facts_s0])
    s1 = build_shard_entry(1, "s1", _make_toy_cartridge(layer_ids=(2, 3), d=16, d_ff=32, seed=99), relations=("emblem",), jl_mat=jl, n_facts=2)
    bank = [s0, s1]

    new_s0, dt = revoke_single_fact_in_shard(
        model, tok, s0, "Balkon:emblem", facts_s0, [2, 3], anchors,
        arch="gate_up_down", rank=2, epochs=1, batch_size=2, jl_mat=jl, fit_egress=False, seed=2,
    )
    new_bank = [new_s0, bank[1]]
    assert dt >= 0.0
    assert new_s0.n_facts == 1
    assert new_s0.fact_ids == ("Melton:emblem",)
    assert new_s0.k_train_fp32[2].shape == (1, 16)
    assert new_s0.k_train_1bit[2].shape == (1, 2)
    assert new_s0.k_train_jl64[2].shape == (1, 8)
    assert new_bank[1] is s1  # untouched shard object-identical!

    with pytest.raises(ValueError, match="not found"):
        revoke_single_fact_in_shard(model, tok, s0, "Nonexistent:emblem", facts_s0, [2, 3], anchors, fit_egress=False)


def test_benchmark_ktrain_index_scaling_fast() -> None:
    res = benchmark_ktrain_index_scaling(n_vectors_list=(2000,), key_dim=128, n_shards=8, n_queries=32, seed=7)
    assert res["key_dim"] == 128
    assert len(res["entries"]) == 1
    modes = res["entries"][0]["modes"]
    assert set(modes.keys()) == {"fp32", "sign_1bit", "jl64"}
    assert modes["sign_1bit"]["ram_bytes"] < modes["fp32"]["ram_bytes"]
    assert modes["jl64"]["ram_bytes"] < modes["fp32"]["ram_bytes"]
    assert abs(modes["sign_1bit"]["compression_vs_fp32"] - 32.0) < 0.05
    # At key_dim=128: fp32=512B/vec, 1bit=16B/vec, jl64(fp16)=128B/vec -> 1bit < jl64 < fp32
    assert modes["sign_1bit"]["ram_mb"] < modes["jl64"]["ram_mb"] < modes["fp32"]["ram_mb"]
    for m in modes.values():
        assert m["ood_auroc"] > 0.90
        assert m["top1_shard_acc"] > 0.90


def test_exp19_cli_help_and_end_to_end_smoke(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_exp19_sharded_multicartridge.py"), "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--k-grid" in proc.stdout and "--down-control-k" in proc.stdout and "--smoke" in proc.stdout

    model, tok = _make_toy(seed=7, vocab_size=128, n_layers=6, d=16, d_ff=32)
    args = parse_args(["--tag", "toy_smoke", "--out-dir", str(tmp_path), "--smoke"])
    args._model = model
    args._tok = tok
    report = run_exp19(args)

    out_path = tmp_path / "exp19_sharded_multicartridge_toy_smoke.json"
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["bad_finite"] == 0
    assert loaded["zero_overlap_audit"]["all_clean"] is True
    assert loaded["regime_4b_down_only_control"]["iso_param_check"]["exact_match"] is True
    assert loaded["regime_4c_single_fact_revocation"]["untouched_shards_byte_identical"] is True
    assert loaded["regime_4c_single_fact_revocation"]["restore_diff"] == 0.0
    for row in loaded["regime_4a_disjoint_schema"]:
        assert row["restore_diff"] == 0.0
    for row in loaded["regime_4b_overlapping_schema"]:
        for m in row["modes"].values():
            assert m["restore_diff"] == 0.0
    assert len(loaded["regime_4d_ktrain_index_scaling"]["entries"]) == 2
    assert report["bad_finite"] == 0
