"""Unit tests for exp27 Base->Instruct Cartridge Grafting & Wrapper-Replay Subtraction."""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ccbg.operators import DBCartridge
from ccbg.splice import build_in_db_cal_prompts
from scripts.run_exp17_wikidata_compression import (
    DEFAULT_CAL_FRAMES,
    DEFAULT_EVAL_FRAMES,
    flatten_facts,
    normalize_answer,
)
from scripts.run_exp22_4frame_suite import FOUR_FRAMES
from scripts.run_exp22_ood_silence import build_atomic_facts_from_records
from scripts.run_exp27_base_instruct_grafting import (
    _swiglu_forward_with_deltas,
    build_value_disjoint_replay_facts,
    cartridge_geometry_stats,
    make_random_sign_control,
    make_wrong_layer_control,
    mount_output_branch_subtract,
    subtract_cartridges_weight,
)

ROOT = Path(__file__).resolve().parent.parent


class _ToyMLP(nn.Module):
    def __init__(self, d: int = 8, d_ff: int = 16, seed: int = 0) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)
        self.act_fn = F.silu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _ToyLayer(nn.Module):
    def __init__(self, d: int = 8, d_ff: int = 16, seed: int = 0) -> None:
        super().__init__()
        self.mlp = _ToyMLP(d, d_ff, seed=seed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class _ToyModel(nn.Module):
    def __init__(self, n_layers: int = 4, d: int = 8, d_ff: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_ToyLayer(d, d_ff, seed=i) for i in range(n_layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for lyr in self.model.layers:
            x = lyr(x)
        return x


def _make_toy_cartridge(name: str, layers: list[int], d: int = 8, d_ff: int = 16, seed: int = 1) -> DBCartridge:
    gen = torch.Generator().manual_seed(seed)
    proj_deltas = {}
    deltas = {}
    for li in layers:
        pm = {
            "gate_proj": torch.randn((d_ff, d), generator=gen) * 0.1,
            "up_proj": torch.randn((d_ff, d), generator=gen) * 0.1,
            "down_proj": torch.randn((d, d_ff), generator=gen) * 0.1,
        }
        proj_deltas[li] = pm
        deltas[li] = pm["down_proj"]
    return DBCartridge(name=name, method="value_kl_mlp_db", layers=list(layers), deltas=deltas, proj_deltas=proj_deltas, metadata={})


def test_subtract_cartridges_weight_exact() -> None:
    cf = _make_toy_cartridge("fact", [1, 2], seed=1)
    cr = _make_toy_cartridge("rep", [1, 2], seed=2)

    c0 = subtract_cartridges_weight(cf, cr, 0.0)
    for li, pr, t in cf.iter_proj_deltas():
        assert torch.allclose(c0.proj_deltas[li][pr], t)

    c1_all = subtract_cartridges_weight(cf, cf, 1.0, projs=("gate_proj", "up_proj", "down_proj"))
    for _li, _pr, t in c1_all.iter_proj_deltas():
        assert float(t.abs().max().item()) == 0.0

    c_down = subtract_cartridges_weight(cf, cr, 0.5, projs=("down_proj",))
    for li in (1, 2):
        assert torch.allclose(c_down.proj_deltas[li]["gate_proj"], cf.proj_deltas[li]["gate_proj"])
        assert torch.allclose(c_down.proj_deltas[li]["up_proj"], cf.proj_deltas[li]["up_proj"])
        expected = cf.proj_deltas[li]["down_proj"] - 0.5 * cr.proj_deltas[li]["down_proj"]
        assert torch.allclose(c_down.proj_deltas[li]["down_proj"], expected, atol=1e-6)


def test_output_branch_subtract_exact_and_zero_restore_diff() -> None:
    model = _ToyModel(n_layers=4, d=8, d_ff=16)
    cf = _make_toy_cartridge("fact", [1, 2], seed=3)
    cr = _make_toy_cartridge("rep", [1, 2], seed=4)
    x = torch.randn(3, 5, 8)
    c = 0.6

    with torch.no_grad():
        base_out = model(x)
        # Compute exact layer-by-layer reference
        h_ref = x.clone()
        for li, lyr in enumerate(model.model.layers):
            if li in (1, 2):
                ob = lyr.mlp(h_ref)
                of = _swiglu_forward_with_deltas(lyr.mlp, h_ref, cf.proj_deltas[li])
                orep = _swiglu_forward_with_deltas(lyr.mlp, h_ref, cr.proj_deltas[li])
                h_ref = h_ref + ob + (of - ob) - c * (orep - ob)
            else:
                h_ref = lyr(h_ref)

        with mount_output_branch_subtract(model, cf, cr, c):
            hook_out = model(x)
        rest_out = model(x)

    assert torch.allclose(hook_out, h_ref, atol=1e-5)
    assert float((base_out - rest_out).abs().max().item()) == 0.0


def test_random_sign_and_wrong_layer_controls() -> None:
    cf = _make_toy_cartridge("fact", [0, 1], seed=7)
    cr = make_random_sign_control(cf, seed=99)
    assert cr.metadata["control"] == "random_sign_all_projs"
    for li in cf.layers:
        for pr in ("gate_proj", "up_proj", "down_proj"):
            t_orig = cf.proj_deltas[li][pr]
            t_rand = cr.proj_deltas[li][pr]
            n_orig = float(torch.linalg.norm(t_orig).item())
            n_rand = float(torch.linalg.norm(t_rand).item())
            assert math.isclose(n_orig, n_rand, rel_tol=1e-5, abs_tol=1e-5)
            assert not torch.allclose(t_orig, t_rand)

    cw = make_wrong_layer_control(cf, num_layers=6)
    assert len(cw.layers) == len(cf.layers)
    assert not (set(cw.layers) & set(cf.layers))


def test_in_db_cal_prompts_accepts_atomic_facts() -> None:
    snap_path = ROOT / "data" / "wikidata_exp17_snapshot.json"
    snapshot = json.loads(snap_path.read_text())
    atomic_facts = build_atomic_facts_from_records(
        flatten_facts(snapshot["in_db_entities"][:2]),
        train_frames=FOUR_FRAMES,
    )
    prompts, rels = build_in_db_cal_prompts(atomic_facts, use_cal_qa=True)
    assert len(prompts) > 0 and len(prompts) == len(rels)


def test_cartridge_geometry_stats_cosine_identities() -> None:
    cf = _make_toy_cartridge("fact", [1, 2], seed=5)
    cneg = subtract_cartridges_weight(
        _make_toy_cartridge("zero", [1, 2], seed=5),
        cf,
        2.0,
    )
    s_same = cartridge_geometry_stats(cf, cf)
    assert math.isclose(s_same["total_cosine"], 1.0, abs_tol=1e-6)
    assert math.isclose(s_same["sub_frob_by_c"]["1.00"], 0.0, abs_tol=1e-4)

    s_opp = cartridge_geometry_stats(cf, cneg)
    assert math.isclose(s_opp["total_cosine"], -1.0, abs_tol=1e-6)


def test_build_value_disjoint_replay_facts_zero_leakage() -> None:
    snap_path = ROOT / "data" / "wikidata_exp17_snapshot.json"
    pool_path = ROOT / "data" / "wikidata_exp22_ood_silence_pool.json"
    snapshot = json.loads(snap_path.read_text())
    ood_pool = json.loads(pool_path.read_text())

    recs, atomics, audit = build_value_disjoint_replay_facts(snapshot, ood_pool, train_frames=FOUR_FRAMES)
    assert audit["all_clean"] is True
    assert len(recs) == len(atomics) == 261
    assert audit["entity_overlap_with_in_ood_old"] == 0
    assert audit["value_overlap_with_in_ood_old"] == 0
    assert set(audit["relations_covered"].keys()) == set(snapshot["stored_relations"])

    forbidden_vals = {
        normalize_answer(f["value"])
        for key in ("in_db_entities", "ood_entities", "old_world_popular")
        for f in flatten_facts(snapshot[key])
    }
    for r in recs:
        assert normalize_answer(r["value"]) not in forbidden_vals

    # Template disjointness check
    tr_tmpls = {t.strip().lower() for _, t in FOUR_FRAMES}
    assert not (tr_tmpls & {t.strip().lower() for _, t in DEFAULT_CAL_FRAMES})
    assert not (tr_tmpls & {t.strip().lower() for _, t in DEFAULT_EVAL_FRAMES})
