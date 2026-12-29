"""CPU-only unit tests for Experiment 22: OOD-Silence Regularization & Index-Free Provenance."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ccbg.benchmarks import AtomicFact, MCQItem, wrap_qa
from ccbg.bus_controller import (
    ExtractedSubquery,
    _resolve_bus_read,
    extract_local_egress_features,
    fit_local_midband_egress,
)
from ccbg.ood_silence import (
    DEFAULT_TRAIN_FRAMES,
    OODSilenceConfig,
    audit_ood_silence_zero_overlap,
    build_ood_silence_prompts,
    compute_footprint_accounting,
    compute_ood_kl_loss,
    compute_ood_silence_loss,
    extract_composed_rel_write,
    match_ood_silence_distribution,
    ood_ramp_multiplier,
    precompute_ood_base_cache,
)
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db
from ccbg.sharding import (
    ShardedCartridgeBank,
    build_shard_entry,
    measure_restore_diff,
    mount_additive_sum,
    mount_single_shard,
)
from ccbg.splice import (
    PlattCalibrator,
    SplicedModel,
    cache_core_outputs,
    compute_splice_features,
    fit_axis2_gate,
)
from tests.test_library_and_splice import _NewlineAndSpecialToyTokenizer


# ---------------------------------------------------------------------------
# Mask-aware synthetic CausalLM (strictly respects left-padding & logits_to_keep)
# ---------------------------------------------------------------------------

class _MaskedToyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(float(x.shape[-1]))
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0), -1e9)
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1)  # (B, 1, T)
            # Keep diagonal unmasked to avoid all -inf rows on fully padded tokens
            diag_keep = torch.eye(t, dtype=torch.bool, device=x.device).unsqueeze(0)
            scores = scores.masked_fill(pad_mask & (~diag_keep), -1e9)
        w = torch.softmax(scores, dim=-1)
        return self.o_proj(w @ v)


class _MaskedToyMLP(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _MaskedToyBlock(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn = _MaskedToyAttn(d)
        self.mlp = _MaskedToyMLP(d, d_ff)

    def forward(self, x: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.self_attn(x, attention_mask=attention_mask)
        x = x + self.mlp(x)
        return x


class _MaskedToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, n_layers: int = 6, d: int = 16, d_ff: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d)
        self.model.layers = nn.ModuleList([_MaskedToyBlock(d, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.config = type(
            "Cfg", (),
            {
                "_name_or_path": "masked-toy-lm",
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

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        logits_to_keep: Optional[int] = None,
    ) -> Any:
        _ = use_cache
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, attention_mask=attention_mask)
        if logits_to_keep is not None and logits_to_keep > 0:
            x = x[:, -logits_to_keep:, :]
        logits = self.lm_head(x)
        return type("Out", (), {"logits": logits})()


def _make_toy(seed: int = 0, vocab_size: int = 160, n_layers: int = 6, d: int = 16, d_ff: int = 32):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = _MaskedToyCausalLM(vocab_size=vocab_size, n_layers=n_layers, d=d, d_ff=d_ff)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=vocab_size)
    return model, tok


def _make_facts(prefix: str, values: Tuple[str, ...]) -> List[AtomicFact]:
    facts: List[AtomicFact] = []
    for i, val in enumerate(values):
        ent = f"{prefix}{i}"
        facts.append(
            AtomicFact(
                world="A",
                entity=ent,
                relation="director",
                value=val,
                distractors=("OtherX", "OtherY"),
                paraphrases=(f"The director of {ent} is {val}.",),
                eval_prompt=wrap_qa(f"What is the director of {ent}?"),
                train_qa_prompts=(
                    wrap_qa(f"Identify the director of {ent}."),
                    wrap_qa(f"For {ent}, identify the director."),
                ),
                cal_qa_prompts=(
                    wrap_qa(f"Under which director is {ent} cataloged?"),
                    wrap_qa(f"In {ent}'s record, what is the director?"),
                ),
            )
        )
    return facts


def _snapshot_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _max_state_diff(model: nn.Module, snap: Dict[str, torch.Tensor]) -> float:
    return max(
        float((v.detach().cpu() - snap[k]).abs().max().item())
        for k, v in model.state_dict().items()
    )


def _make_toy_cartridge(
    model: _MaskedToyCausalLM,
    layers: Tuple[int, ...] = (1, 2, 3),
    arch: str = "gate_up_down",
    scale: float = 0.08,
    seed: int = 11,
    index_free: bool = True,
) -> DBCartridge:
    g = torch.Generator().manual_seed(seed)
    d = int(model.config.hidden_size)
    d_ff = int(model.config.intermediate_size)
    projs_map = {
        "gate_up_down": ("gate_proj", "up_proj", "down_proj"),
        "up_down": ("up_proj", "down_proj"),
        "down_only": ("down_proj",),
    }
    projs = projs_map[arch]
    proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    deltas: Dict[int, torch.Tensor] = {}
    for li in layers:
        pm: Dict[str, torch.Tensor] = {}
        if "gate_proj" in projs:
            pm["gate_proj"] = torch.randn((d_ff, d), generator=g) * scale
        if "up_proj" in projs:
            pm["up_proj"] = torch.randn((d_ff, d), generator=g) * scale
        dw_d = torch.randn((d, d_ff), generator=g) * scale
        pm["down_proj"] = dw_d
        proj_deltas[li] = pm
        deltas[li] = dw_d
    return DBCartridge(
        name=f"toy_{arch}_{seed}",
        method="toy",
        layers=list(layers),
        deltas=deltas,
        proj_deltas=proj_deltas,
        metadata={
            "arch": arch,
            "target_projs": list(projs),
            "key_space": "mlp_act" if arch == "down_only" else "mlp_u",
            "K_train": None if index_free else {li: torch.randn((d if arch != "down_only" else d_ff, 3), generator=g) for li in layers},
            "a_anchor_mean": {li: torch.zeros((d if arch != "down_only" else d_ff,)) for li in layers},
            "index_free": index_free,
            "n_params_lowrank": len(layers) * len(projs) * 2 * (d + d_ff),
        },
    )


def _attach_parallel_adapters(
    model: _MaskedToyCausalLM,
    layers: Tuple[int, ...],
    rank: int = 2,
    *,
    freeze_b_down_zero: bool = False,
    seed: int = 3,
):
    torch.manual_seed(seed)
    scale = math.sqrt(16.0 / float(rank)) / math.sqrt(3.0)
    adapters: Dict[Tuple[int, str], Tuple[nn.Parameter, nn.Parameter]] = {}
    handles: List[Any] = []
    for li in layers:
        for pr in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(model.model.layers[li].mlp, pr)
            d_out, d_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            A = nn.Parameter(torch.randn(rank, d_in) * (1.0 / math.sqrt(d_in)))
            B = nn.Parameter(torch.zeros(d_out, rank) if (freeze_b_down_zero and pr == "down_proj") else torch.randn(d_out, rank) * 0.05)
            adapters[(li, pr)] = (A, B)

            def _hook(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor, A_p: nn.Parameter = A, B_p: nn.Parameter = B, sc: float = scale) -> torch.Tensor:
                x = inp[0].float()
                delta = ((x @ A_p.T) @ B_p.T) * sc
                return out + delta.to(out.dtype)

            handles.append(mod.register_forward_hook(_hook))
    return adapters, handles


def _make_clean_snapshot() -> Dict[str, Any]:
    return {
        "in_db_entities": [
            {"qid": "Q1", "label": "Alpha Film", "domain": "cinema", "aliases": ["The Alpha Picture"]},
            {"qid": "Q2", "label": "Beta Novel", "domain": "literature", "aliases": ["Beta Book"]},
            {"qid": "Q3", "label": "Gamma College", "domain": "institutions", "aliases": ["Gamma School"]},
        ],
        "cal_null_entities": [
            {"qid": "Q10", "label": "Delta Cinema", "domain": "cinema", "aliases": ["Delta Flick"]},
        ],
        "ood_entities": [
            {"qid": "Q20", "label": "Epsilon Work", "domain": "literature", "aliases": ["Epsilon Text"]},
        ],
        "old_world_popular": [
            {"qid": "Q30", "label": "Zeta Studio", "domain": "institutions", "aliases": []},
        ],
        "cf_entities": [
            {"qid": "Q40", "label": "Eta Tale", "domain": "literature", "aliases": []},
        ],
        "wiki_alias_items": [
            {"entity": "Alpha Film", "alias": "Secret Bacchus Cut"},
        ],
    }


def _make_clean_ood_silence() -> List[Dict[str, Any]]:
    return [
        {"qid": "Q100", "label": "Kestrel Ridge", "domain": "cinema", "aliases": ["Ridge Vision"]},
        {"qid": "Q101", "label": "Marigold Press", "domain": "literature", "aliases": ["Marigold Folio"]},
        {"qid": "Q102", "label": "Cobalt Harbor", "domain": "institutions", "aliases": ["Harbor Guild"]},
    ]


# ---------------------------------------------------------------------------
# 11 Required Unit Tests (Section 6.3)
# ---------------------------------------------------------------------------

def test_ood_silence_backward_compat_default_zero() -> None:
    model_a, tok_a = _make_toy(seed=1)
    model_b, tok_b = _make_toy(seed=1)
    facts = _make_facts("EntA", ("Vega", "Lyra"))
    anchors = ["The capital of France is", "Two plus two equals"]

    cart_default = build_value_masked_kl_mlp_db(
        model_a, tok_a, facts, db_layers=(2, 3), anchor_texts=anchors,
        rank=2, epochs=2, lr=1e-3, kl_weight=1.0, seed=7,
    )
    cart_explicit = build_value_masked_kl_mlp_db(
        model_b, tok_b, facts, db_layers=(2, 3), anchor_texts=anchors,
        rank=2, epochs=2, lr=1e-3, kl_weight=1.0, seed=7,
        ood_silence_weight=0.0, ood_kl_weight=0.0, store_k_train=True,
    )

    assert cart_default.metadata["K_train"] is not None
    assert cart_default.metadata["index_free"] is False
    assert cart_default.metadata["ood_silence_weight"] == 0.0
    assert cart_default.metadata["ood_kl_weight"] == 0.0
    assert cart_default.metadata["n_ood_silence_prompts"] == 0
    for li in (2, 3):
        assert torch.allclose(cart_default.deltas[li], cart_explicit.deltas[li], atol=0.0)
        assert torch.allclose(cart_default.metadata["K_train"][li], cart_explicit.metadata["K_train"][li], atol=0.0)


def test_composed_swiglu_grad_flow_all_projs_and_attention_purity() -> None:
    model, tok = _make_toy(seed=2)
    layers = (1, 2, 3)
    prompts = [
        wrap_qa("Identify the director of Kestrel Ridge."),
        wrap_qa("For Cobalt Harbor, identify the founder."),
    ]
    entities = ["Kestrel Ridge", "Cobalt Harbor"]
    ood_cache = precompute_ood_base_cache(model, tok, prompts, entities, layers)

    # Freeze B_down = 0 so Exp 17's linear penalty would produce ZERO grad on gate/up!
    adapters, handles = _attach_parallel_adapters(model, layers, rank=2, freeze_b_down_zero=True, seed=5)
    try:
        cfg = OODSilenceConfig(weight=2.0, kl_weight=0.0, token_mode="weighted_all")
        loss, metrics = compute_ood_silence_loss(
            model, ood_cache, [0, 1], pad_id=tok.pad_token_id, dev=torch.device("cpu"), cfg=cfg,
        )
        assert torch.isfinite(loss) and float(loss.item()) > 0.0
        assert metrics["loss_sil"] > 0.0
        loss.backward()

        for (li, pr), (A, B) in adapters.items():
            assert A.grad is not None and torch.isfinite(A.grad).all()
            assert B.grad is not None and torch.isfinite(B.grad).all()
            if pr in ("gate_proj", "up_proj"):
                # Proves W_down @ Δa carries live gradient even when ΔW_down == 0!
                assert float(A.grad.abs().max().item()) > 0.0, f"Zero grad on {(li, pr)}.A"
                assert float(B.grad.abs().max().item()) > 0.0, f"Zero grad on {(li, pr)}.B"
            else:
                # B_down grad is nonzero because Δa != 0 flows into B_down @ (A_down @ a_patch)
                assert float(B.grad.abs().max().item()) > 0.0, f"Zero grad on {(li, pr)}.B"

        # 100% Attention Purity: no base or self_attn param gets grad
        for name, p in model.named_parameters():
            assert p.grad is None, f"Unexpected gradient on base parameter {name}"
            assert not p.requires_grad
    finally:
        for h in handles:
            h.remove()


@pytest.mark.parametrize("arch", ["gate_up_down", "up_down", "down_only"])
def test_factorized_1pass_rel_write_matches_2pass_exact(arch: str) -> None:
    model, tok = _make_toy(seed=3)
    layers = (1, 2, 3)
    l0 = layers[0]
    cart = _make_toy_cartridge(model, layers=layers, arch=arch, scale=0.07, seed=13, index_free=True)
    prompts = [
        wrap_qa("Identify the director of Kestrel Ridge."),
        wrap_qa("For Cobalt Harbor, identify the founder."),
        wrap_qa("Short query"),
    ]
    eps = 1e-4

    rw_1pass = extract_composed_rel_write(model, tok, cart, prompts, batch_size=2, eps=eps)
    assert rw_1pass["rel_write_layer_max"].shape == (len(prompts), len(layers))
    assert rw_1pass["rel_write_layer_last"].shape == (len(prompts), len(layers))

    # Brute-force 2-pass reference at l0 = min(db_layers) where h_patch == h_base identically
    for pi, p in enumerate(prompts):
        ids = torch.tensor([tok.encode(p, add_special_tokens=True)], dtype=torch.long)
        with torch.no_grad():
            y0_buf: Dict[str, torch.Tensor] = {}
            h0 = model.model.layers[l0].mlp.register_forward_hook(lambda _m, _i, o: y0_buf.setdefault("y", o.detach().float()))
            try:
                _ = model(input_ids=ids)
            finally:
                h0.remove()

            yp_buf: Dict[str, torch.Tensor] = {}
            handles: List[Any] = []
            for pr_name, dw in cart.proj_deltas[l0].items():
                mod = getattr(model.model.layers[l0].mlp, pr_name)
                handles.append(
                    mod.register_forward_hook(
                        lambda _m, inp, o, d=dw: o + (inp[0].float() @ d.T).to(o.dtype)
                    )
                )
            handles.append(
                model.model.layers[l0].mlp.register_forward_hook(lambda _m, _i, o: yp_buf.setdefault("y", o.detach().float()))
            )
            try:
                _ = model(input_ids=ids)
            finally:
                for h in handles:
                    h.remove()

        r_ref = torch.linalg.norm(yp_buf["y"][0] - y0_buf["y"][0], dim=-1) / (
            torch.linalg.norm(y0_buf["y"][0], dim=-1) + eps
        )
        assert abs(float(rw_1pass["rel_write_layer_max"][pi, 0]) - float(r_ref.max().item())) < 1e-5
        assert abs(float(rw_1pass["rel_write_layer_last"][pi, 0]) - float(r_ref[-1].item())) < 1e-5


def test_ood_early_stop_matches_full_forward() -> None:
    model, tok = _make_toy(seed=4)
    layers = (1, 2)
    prompts = [
        wrap_qa("Identify the director of Kestrel Ridge."),
        wrap_qa("For Marigold Press, identify the author."),
    ]
    entities = ["Kestrel Ridge", "Marigold Press"]
    ood_cache = precompute_ood_base_cache(model, tok, prompts, entities, layers, capture_last_log_probs=False)

    # Track whether layer 3 (after max(db_layers)=2) executes during early-stop
    tail_called = [0]
    tail_h = model.model.layers[3].register_forward_hook(lambda _m, _i, _o: tail_called.__setitem__(0, tail_called[0] + 1))
    adapters, handles = _attach_parallel_adapters(model, layers, rank=2, seed=9)
    try:
        cfg_stop = OODSilenceConfig(weight=2.0, kl_weight=0.0, margin_weight=0.0, token_mode="weighted_all")
        loss_stop, _ = compute_ood_silence_loss(model, ood_cache, [0, 1], pad_id=tok.pad_token_id, dev=torch.device("cpu"), cfg=cfg_stop)
        assert tail_called[0] == 0, "Early-stop hook must skip layers > max(db_layers)!"
        loss_stop.backward()
        grads_stop = {k: (A.grad.detach().clone(), B.grad.detach().clone()) for k, (A, B) in adapters.items()}

        for A, B in adapters.values():
            A.grad = None
            B.grad = None

        # Compare against full forward pass (using a dummy nonzero margin_weight? No: compute with direct forward hooks)
        in_ids_list = [ood_cache.token_ids[0], ood_cache.token_ids[1]]
        mlen = max(len(s) for s in in_ids_list)
        in_ids = torch.full((2, mlen), tok.pad_token_id, dtype=torch.long)
        amask = torch.zeros((2, mlen), dtype=torch.long)
        pads = []
        for bi, s in enumerate(in_ids_list):
            pad = mlen - len(s)
            in_ids[bi, pad:] = torch.tensor(s, dtype=torch.long)
            amask[bi, pad:] = 1
            pads.append(pad)
        yp_buf: Dict[int, torch.Tensor] = {}
        fh = [model.model.layers[li].mlp.register_forward_hook(lambda _m, _i, o, idx=li: yp_buf.__setitem__(idx, o)) for li in layers]
        try:
            _ = model(input_ids=in_ids, attention_mask=amask)
        finally:
            for h in fh:
                h.remove()
        assert tail_called[0] == 1
        terms = []
        for li in layers:
            for bi in (0, 1):
                yp = yp_buf[li][bi, pads[bi] :, :].float()
                y0 = ood_cache.y0[li][bi].float()
                den = ood_cache.y0_denom[li][bi].float()
                e_tok = (yp - y0).pow(2).sum(dim=-1) / den
                t_ent = ood_cache.ent_rel_pos[bi]
                e_crit = 0.5 * (e_tok[t_ent] + e_tok[-1])
                terms.append(0.5 * e_crit + 0.5 * e_tok.mean())
        loss_full = 2.0 * torch.stack(terms).mean()
        loss_full.backward()

        assert abs(float(loss_stop.item()) - float(loss_full.item())) < 1e-6
        for k, (A, B) in adapters.items():
            assert torch.allclose(A.grad, grads_stop[k][0], atol=1e-6)
            assert torch.allclose(B.grad, grads_stop[k][1], atol=1e-6)
    finally:
        tail_h.remove()
        for h in handles:
            h.remove()


@pytest.mark.parametrize("direction", ["reverse", "forward"])
def test_ood_kl_3d_reduction_no_T_inflation(direction: str) -> None:
    torch.manual_seed(0)
    b, v = 4, 16
    logits_2d = torch.randn(b, v, requires_grad=True)
    probs_base = torch.softmax(torch.randn(b, v), dim=-1)
    # Force exact zeros in p_base to verify zero NaNs
    probs_base[:, 0] = 0.0
    probs_base[:, 1] = 0.0
    probs_base = probs_base / probs_base.sum(dim=-1, keepdim=True)
    log_p_base_2d = torch.where(probs_base > 0, probs_base.log(), torch.full_like(probs_base, float("-inf")))

    logits_3d_1 = logits_2d.detach().unsqueeze(1).clone().requires_grad_(True)
    log_p_base_3d_1 = log_p_base_2d.unsqueeze(1)
    logits_3d_8 = logits_2d.detach().unsqueeze(1).repeat(1, 8, 1).clone().requires_grad_(True)
    log_p_base_3d_8 = log_p_base_2d.unsqueeze(1).repeat(1, 8, 1)

    l_2d = compute_ood_kl_loss(logits_2d, log_p_base_2d, direction=direction)
    l_3d_1 = compute_ood_kl_loss(logits_3d_1, log_p_base_3d_1, direction=direction)
    l_3d_8 = compute_ood_kl_loss(logits_3d_8, log_p_base_3d_8, direction=direction)

    assert torch.isfinite(l_2d) and torch.isfinite(l_3d_1) and torch.isfinite(l_3d_8)
    assert abs(float(l_2d.item()) - float(l_3d_1.item())) < 1e-6
    assert abs(float(l_3d_1.item()) - float(l_3d_8.item())) < 1e-6

    l_2d.backward()
    l_3d_8.backward()
    assert torch.isfinite(logits_2d.grad).all()
    assert torch.isfinite(logits_3d_8.grad).all()


def test_ood_ramp_schedule_cold_start() -> None:
    assert ood_ramp_multiplier(0, 100, warmup_frac=0.10, ramp_frac=0.20) == 0.0
    assert ood_ramp_multiplier(5, 100, warmup_frac=0.10, ramp_frac=0.20) == 0.0
    assert ood_ramp_multiplier(10, 100, warmup_frac=0.10, ramp_frac=0.20) == 0.0
    assert abs(ood_ramp_multiplier(15, 100, warmup_frac=0.10, ramp_frac=0.20) - 0.25) < 1e-9
    assert abs(ood_ramp_multiplier(20, 100, warmup_frac=0.10, ramp_frac=0.20) - 0.50) < 1e-9
    assert abs(ood_ramp_multiplier(25, 100, warmup_frac=0.10, ramp_frac=0.20) - 0.75) < 1e-9
    assert ood_ramp_multiplier(30, 100, warmup_frac=0.10, ramp_frac=0.20) == 1.0
    assert ood_ramp_multiplier(99, 100, warmup_frac=0.10, ramp_frac=0.20) == 1.0
    # Zero ramp step-function edge case
    assert ood_ramp_multiplier(9, 100, warmup_frac=0.10, ramp_frac=0.0) == 0.0
    assert ood_ramp_multiplier(10, 100, warmup_frac=0.10, ramp_frac=0.0) == 1.0


def test_zero_restore_diff_train_and_eval() -> None:
    model, tok = _make_toy(seed=6)
    probe = wrap_qa("Identify the director of EntZ0.")
    with torch.no_grad():
        base_logits = model(input_ids=tok.encode(probe, return_tensors="pt")).logits.detach().cpu()
    snap = _snapshot_state(model)

    facts = _make_facts("EntZ", ("Nova", "Sol"))
    ood_prompts = [wrap_qa("Identify the director of Kestrel Ridge."), wrap_qa("For Kestrel Ridge, identify the director.")]
    ood_ents = ["Kestrel Ridge", "Kestrel Ridge"]
    cart = build_value_masked_kl_mlp_db(
        model, tok, facts, db_layers=(1, 2), anchor_texts=["The sky is"],
        rank=2, epochs=4, lr=2e-3, kl_weight=1.0, seed=7,
        ood_silence_prompts=ood_prompts, ood_silence_entities=ood_ents,
        ood_silence_weight=2.0, ood_kl_weight=0.25, ood_kl_direction="reverse",
        store_k_train=False,
    )
    assert cart.metadata["K_train"] is None
    assert cart.metadata["index_free"] is True
    assert cart.metadata["k_train_kb"] == 0.0
    assert _max_state_diff(model, snap) == 0.0
    assert measure_restore_diff(model, tok, probe, base_logits) == 0.0

    # Eval extractors must also leave weights & logits bit-for-bit unchanged
    _ = extract_composed_rel_write(model, tok, cart, ood_prompts)
    _ = extract_local_egress_features(model, tok, cart, ood_prompts)
    assert _max_state_diff(model, snap) == 0.0
    assert measure_restore_diff(model, tok, probe, base_logits) == 0.0


def test_audit_ood_silence_zero_overlap_all_leakage_modes() -> None:
    snap = _make_clean_snapshot()
    clean = _make_clean_ood_silence()
    res = audit_ood_silence_zero_overlap(snap, clean)
    assert res["all_clean"] is True
    assert res["n_ood_silence"] == 3
    assert res["domains"] == {"cinema": 1, "institutions": 1, "literature": 1}
    assert len(res["sha256"]) == 64

    # (a) QID collision
    bad_a = copy.deepcopy(clean)
    bad_a[0]["qid"] = "Q1"
    with pytest.raises(AssertionError, match="QID"):
        audit_ood_silence_zero_overlap(snap, bad_a)

    # (b) Normalized label collision
    bad_b = copy.deepcopy(clean)
    bad_b[0]["label"] = "alpha film!"
    with pytest.raises(AssertionError, match="label/alias"):
        audit_ood_silence_zero_overlap(snap, bad_b)

    # (c) in_db alias collision
    bad_c = copy.deepcopy(clean)
    bad_c[1]["label"] = "Beta Book"
    with pytest.raises(AssertionError, match="in_db_entities"):
        audit_ood_silence_zero_overlap(snap, bad_c)

    # (d) ood_silence alias colliding with ood_entities
    bad_d = copy.deepcopy(clean)
    bad_d[1]["aliases"] = ["Epsilon Text"]
    with pytest.raises(AssertionError, match="ood_entities"):
        audit_ood_silence_zero_overlap(snap, bad_d)

    # (e) cal_null_entities leakage
    bad_e = copy.deepcopy(clean)
    bad_e[0]["qid"] = "Q10"
    with pytest.raises(AssertionError, match="cal_null_entities"):
        audit_ood_silence_zero_overlap(snap, bad_e)

    # (f) Substring overlap with wiki_alias_items
    bad_f = copy.deepcopy(clean)
    bad_f[0]["label"] = "Secret Bacchus Cut Extended"
    with pytest.raises(AssertionError, match="Substring overlap"):
        audit_ood_silence_zero_overlap(snap, bad_f)

    # (g) Internal duplicate
    bad_g = copy.deepcopy(clean)
    bad_g.append({"qid": "Q103", "label": "kestrel ridge", "domain": "cinema", "aliases": []})
    with pytest.raises(AssertionError, match="Internal duplicate"):
        audit_ood_silence_zero_overlap(snap, bad_g)

    # Rare content-token guard
    bad_r = copy.deepcopy(clean)
    bad_r[0]["label"] = "Ancient Marigold Gamma"
    # "gamma" is rare (df=1) in in_db_entities
    with pytest.raises(AssertionError, match="Rare content-token"):
        audit_ood_silence_zero_overlap(snap, bad_r)


def test_index_free_egress_bus_and_splice_with_k_train_none() -> None:
    model, tok = _make_toy(seed=8)
    facts = _make_facts("EntIF", ("Orion", "Draco"))
    ood_prompts = [
        wrap_qa("Identify the director of Kestrel Ridge."),
        wrap_qa("For Cobalt Harbor, identify the director."),
    ]
    ood_ents = ["Kestrel Ridge", "Cobalt Harbor"]
    cart = build_value_masked_kl_mlp_db(
        model, tok, facts, db_layers=(1, 2), anchor_texts=["The river flows"],
        rank=2, epochs=4, lr=2e-3, kl_weight=1.0, seed=7,
        ood_silence_prompts=ood_prompts, ood_silence_entities=ood_ents,
        ood_silence_weight=2.0, store_k_train=False,
    )
    assert cart.metadata["K_train"] is None

    cal_null = [wrap_qa("Under which director is NullA cataloged?"), wrap_qa("In NullB's record, what is the director?")]
    known_neg = [wrap_qa("Under which publisher is EntIF0 cataloged?"), wrap_qa("In EntIF1's record, what is the publisher?")]
    f_cal = [
        MCQItem(
            item_id="f_cal_0",
            regime="F",
            subtype="art",
            prompt=wrap_qa("Who painted the Mona Lisa?"),
            target="Leonardo",
            distractors=("Michelangelo", "Raphael"),
        )
    ]

    # 1-pass index-free egress
    lf = extract_local_egress_features(model, tok, cart, cal_null)
    assert "rel_write_mean" in lf and "rel_write_layer_max" in lf
    egress = fit_local_midband_egress(
        model, tok, cart, facts, cal_null, known_neg, f_cal,
        index_free=True, use_log_rel_write=True, batch_size=2,
    )
    assert egress.index_free is True
    assert egress.n_layer_feats == 2
    p2a, p2b, c_loc = egress.predict_from_features(lf)
    assert p2a.shape == (len(cal_null),) and np.all((c_loc >= 0.0) & (c_loc <= 1.0))

    # 2-pass index-free splice features & Axis2Gate
    c_cache = cache_core_outputs(model, tok, cal_null)
    sp_feats = compute_splice_features(model, tok, cart, cal_null, c_cache, return_composed_rel_write=True)
    assert "rel_write_last" in sp_feats and "rel_write_max" in sp_feats and "rel_write_mean" in sp_feats
    # Verify exactness of factorized composed rel_write inside transplant_db (compute_splice_features) vs extract_composed_rel_write
    rw_ref = extract_composed_rel_write(model, tok, cart, cal_null, batch_size=len(cal_null))
    assert np.allclose(sp_feats["rel_write_last"], rw_ref["rel_write_last"], atol=1e-5)
    assert np.allclose(sp_feats["rel_write_max"], rw_ref["rel_write_max"], atol=1e-5)

    axis2, info = fit_axis2_gate(
        model, tok, cart, facts, cal_null, f_cal,
        known_ent_neg_anchors=known_neg, index_free=True,
    )
    assert axis2.index_free is True
    assert "rel_write_floor" in info
    p2a_s, p2b_s, c_s = axis2.predict_from_features(sp_feats)
    assert c_s.shape == (len(cal_null),) and np.all(np.isfinite(c_s))

    # Bus read resolution with local_1pass + index_free egress
    spliced = SplicedModel(
        core_model=model,
        cartridge=cart,
        axis1_gate=None,  # type: ignore[arg-type]
        axis2_gate=axis2,
        platt_calibrator=PlattCalibrator(a=1.0, b=0.0),
        tau_q=0.5,
        tau_c=0.5,
    )
    subq = ExtractedSubquery(
        raw_text="What is the director of EntIF0?",
        kind="atomic",
        lookup_prompt=wrap_qa("What is the director of EntIF0?"),
        entity="EntIF0",
        relation="director",
    )
    res = _resolve_bus_read(
        subq, spliced, tok,
        ingress_gate=None, local_egress=egress, verify_mode="local_1pass", policy="open_world",
    )
    assert res.status in ("HIT", "MISS", "BYPASS")


def test_index_free_sharding_routing_and_additive_interference() -> None:
    model, tok = _make_toy(seed=10, d=16, d_ff=32)
    probe = wrap_qa("Identify the director of S0A0.")
    with torch.no_grad():
        base_logits = model(input_ids=tok.encode(probe, return_tensors="pt")).logits.detach().cpu()

    facts_s0 = _make_facts("S0A", ("Alpha", "Beta"))
    facts_s1 = _make_facts("S1B", ("Gamma", "Delta"))
    prompts_s0 = [p for f in facts_s0 for p in f.train_qa_prompts]
    ents_s0 = [f.entity for f in facts_s0 for _ in f.train_qa_prompts]
    prompts_s1 = [p for f in facts_s1 for p in f.train_qa_prompts]
    ents_s1 = [f.entity for f in facts_s1 for _ in f.train_qa_prompts]

    # Build unsilenced vs OOD-silenced shards (disjoint: each shard silenced on the other shard's entities)
    c0_u = build_value_masked_kl_mlp_db(
        model, tok, facts_s0, db_layers=(1, 2), anchor_texts=["The sun rises"],
        rank=2, epochs=8, lr=4e-3, kl_weight=0.5, seed=7, store_k_train=False,
    )
    c1_u = build_value_masked_kl_mlp_db(
        model, tok, facts_s1, db_layers=(1, 2), anchor_texts=["The sun rises"],
        rank=2, epochs=8, lr=4e-3, kl_weight=0.5, seed=11, store_k_train=False,
    )
    c0_s = build_value_masked_kl_mlp_db(
        model, tok, facts_s0, db_layers=(1, 2), anchor_texts=["The sun rises"],
        rank=2, epochs=8, lr=4e-3, kl_weight=0.5, seed=7,
        ood_silence_prompts=prompts_s1, ood_silence_entities=ents_s1,
        ood_silence_weight=10.0, ood_warmup_frac=0.0, ood_ramp_frac=0.0,
        store_k_train=False,
    )
    c1_s = build_value_masked_kl_mlp_db(
        model, tok, facts_s1, db_layers=(1, 2), anchor_texts=["The sun rises"],
        rank=2, epochs=8, lr=4e-3, kl_weight=0.5, seed=11,
        ood_silence_prompts=prompts_s0, ood_silence_entities=ents_s0,
        ood_silence_weight=10.0, ood_warmup_frac=0.0, ood_ramp_frac=0.0,
        store_k_train=False,
    )

    sh0 = build_shard_entry(0, "s0", c0_s, relations=("director",), allow_index_free=True)
    sh1 = build_shard_entry(1, "s1", c1_s, relations=("director",), allow_index_free=True)
    assert sh0.k_train_nbytes("fp32") == 0
    assert sh0.k_train_nbytes("jl64") == 0
    assert sh0.k_train_nbytes("sign_1bit") == 0

    bank = ShardedCartridgeBank([sh0, sh1])
    q_prompts = prompts_s0 + prompts_s1
    cache = bank.extract_query_cache(model, tok, q_prompts, capture_mlp_base=True)
    assert cache.mlp_l0_h is not None and cache.mlp_l0_g0 is not None and cache.mlp_l0_u0 is not None

    r_da = bank.score_shards_rel_write(model, cache, mode="rel_write_delta_a")
    r_l0 = bank.score_shards_rel_write(model, cache, mode="rel_write_first_layer")
    assert r_da["scores"].shape == (len(q_prompts), 2)
    assert r_l0["scores"].shape == (len(q_prompts), 2)
    assert np.all(np.isfinite(r_da["scores"])) and np.all(np.isfinite(r_l0["scores"]))

    fb = bank.route_with_egress_fallback(model, tok, cache, mode="rel_write_first_layer", allow_top2_fallback=True)
    assert fb["final_shard_idx"].shape == (len(q_prompts),)
    assert measure_restore_diff(model, tok, probe, base_logits) == 0.0

    # Cross-shard additive interference: OOD-silenced pair < unsilenced pair
    sh0_u = build_shard_entry(0, "s0_u", c0_u, relations=("director",), allow_index_free=True)
    sh1_u = build_shard_entry(1, "s1_u", c1_u, relations=("director",), allow_index_free=True)

    def _cross_interference(sa: Any, sb: Any) -> float:
        # Mean logit diff between additive sum (sa+sb) and single owning shard on each shard's queries
        diffs = []
        for own, other, qs in ((sa, sb, prompts_s0), (sb, sa, prompts_s1)):
            for p in qs:
                ids = tok.encode(p, return_tensors="pt")
                with torch.no_grad():
                    with mount_single_shard(model, own):
                        l_own = model(input_ids=ids).logits[:, -1, :].float()
                    with mount_additive_sum(model, [own, other]):
                        l_sum = model(input_ids=ids).logits[:, -1, :].float()
                diffs.append(float((l_sum - l_own).abs().mean().item()))
        return float(np.mean(diffs))

    interf_u = _cross_interference(sh0_u, sh1_u)
    interf_s = _cross_interference(sh0, sh1)
    assert interf_s < interf_u, f"Expected silenced interference {interf_s:.5f} < unsilenced {interf_u:.5f}"
    assert measure_restore_diff(model, tok, probe, base_logits) == 0.0


def test_footprint_accounting_exact_bytes() -> None:
    # Qwen-0.5B dimensions from Section 4.5 table: d=896, L=5, P=3, r=2, d_ff=4864, N_ent=180, N_facts=360
    n_params = 5 * 3 * 2 * (896 + 4864)
    acct = compute_footprint_accounting(
        n_params=n_params,
        d_model=896,
        n_db_layers=5,
        n_ent=180,
        n_facts=360,
        pre_gate_bytes=2 * (896 + 1),
        egress_bytes=28,
        proj_dim=64,
        simhash_bits=256,
    )
    assert acct["index_free"]["k_bytes"] == 0.0
    assert acct["index_free"]["index_kb"] == 0.0
    assert abs(acct["index_free"]["weights_kb"] - 337.5) < 1e-6
    assert abs(acct["simhash_1layer_256bit"]["k_kb"] - 5.625) < 1e-6
    assert abs(acct["simhash_1layer_256bit"]["index_kb"] - 7.375) < 1e-6
    assert abs(acct["jl64"]["k_kb"] - 112.5) < 1e-6
    assert abs(acct["jl64"]["index_kb"] - 121.25) < 1e-6
    assert abs(acct["jl64_1layer"]["k_kb"] - 22.5) < 1e-6
    assert abs(acct["jl64_1layer"]["index_kb"] - 24.25) < 1e-6
    assert abs(acct["sign_1bit"]["k_kb"] - 98.4375) < 1e-6
    assert abs(acct["sign_1bit"]["index_kb"] - 107.1875) < 1e-6
    assert abs(acct["dedup_ent_fp16"]["k_kb"] - 1575.0) < 1e-6
    assert abs(acct["dedup_ent_fp16"]["index_kb"] - 1583.75) < 1e-6
    assert abs(acct["raw_fp16"]["k_kb"] - 3150.0) < 1e-6
    assert abs(acct["raw_fp16"]["index_kb"] - 3158.75) < 1e-6


def test_match_distribution_and_build_prompts() -> None:
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=256)
    in_db = [
        {"qid": f"Q{i}", "label": f"The Alpha{i} Story" if i % 3 == 0 else f"Beta{i} Film", "domain": "cinema"}
        for i in range(12)
    ]
    cands = [
        {"qid": f"C{i}", "label": f"The Gamma{i} Tale" if i % 3 == 0 else f"Delta{i} Work", "domain": "cinema"}
        for i in range(30)
    ]
    sel, stats = match_ood_silence_distribution(cands, in_db, tok, target_per_domain=12, seed=7)
    assert len(sel) == 12
    assert stats["per_domain"] == {"cinema": 12}
    assert stats["abs_diff_words"] <= 0.3

    prompts, ents = build_ood_silence_prompts(
        sel[:2],
        {"cinema": ("director", "composer")},
        frames=DEFAULT_TRAIN_FRAMES,
    )
    assert len(prompts) == 2 * 2 * 2
    assert len(ents) == len(prompts)
    assert "director" in prompts[0] and "composer" in prompts[2]


# ---------------------------------------------------------------------------
# Carbon Red-Team Fix Regression Tests (MUST_FIX-1..7, SHOULD_FIX-3,5, NOTE-3)
# ---------------------------------------------------------------------------

def test_carbon_must_fix_1_quantile_matching_preserves_variance_and_the_rate() -> None:
    tok = _NewlineAndSpecialToyTokenizer(vocab_size=512)
    # Bimodal lengths (short 1-word and long 5-word) to catch mean-collapse regression!
    in_db = []
    for i in range(40):
        if i % 2 == 0:
            lbl = f"Alpha{i}" if i % 4 == 0 else f"The Alpha{i}"
        else:
            lbl = f"The Long Entity Name Number {i}" if i % 4 == 1 else f"Very Long Entity Name Number {i}"
        in_db.append({"qid": f"I{i}", "label": lbl, "domain": "cinema"})
    cands = []
    for i in range(160):
        if i % 4 == 0:
            lbl = f"Beta{i}"
        elif i % 4 == 1:
            lbl = f"The Beta{i}"
        elif i % 4 == 2:
            lbl = f"Very Long Candidate Name Number {i}"
        else:
            lbl = f"The Very Long Candidate Name {i}"
        cands.append({"qid": f"C{i}", "label": lbl, "domain": "cinema"})

    sel, stats = match_ood_silence_distribution(cands, in_db, tok, target_per_domain=40, seed=7)
    assert len(sel) == 40
    assert stats["abs_diff_starts_the_frac"] <= 0.03
    assert stats["abs_diff_std_toks"] <= 0.35
    if np.isfinite(stats["tok_ks_pvalue"]):
        assert stats["tok_ks_pvalue"] > 0.10


def test_carbon_must_fix_2_counterfact_ood_silence_zero_leakage() -> None:
    from ccbg.realworld_benchmarks import build_counterfact_ood_silence_prompts

    ds = {
        "stored_rels": ["P17", "P30"],
        "unstored_rels": ["P103"],
        "null_anchor_entities_raw": ["NullOne", "NullTwo", "InDbLeak"],
        "_sets": {
            "in_db_subjects": ["indbleak"],
            "ood_subjects": [],
            "neighborhood_subjects": [],
            "cal_gate_subjects": [],
            "generation_subjects": [],
            "null_anchor_subjects": ["nullone", "nulltwo", "indbleak"],
            "cal_prompts": [wrap_qa("Which nation contains NullOne?")],
            "eval_prompts": [wrap_qa("What country is NullTwo situated in?")],
        },
    }
    prompts, ents = build_counterfact_ood_silence_prompts(ds)
    assert len(prompts) == 4  # 2 clean subjects * (train_cloze + train_qa)
    assert len(ents) == 4
    assert all("InDbLeak" not in p for p in prompts)
    assert all(e in ("NullOne", "NullTwo") for e in ents)
    # Zero unstored relation leakage (P103 = native language / mother tongue)
    assert all("language" not in p.lower() and "mother tongue" not in p.lower() for p in prompts)
    # Exact train frames (never cal_qa)
    assert all(p not in ds["_sets"]["cal_prompts"] for p in prompts)
    assert all(p not in ds["_sets"]["eval_prompts"] for p in prompts)


def test_carbon_must_fix_3_below_floor_clamp_005() -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from ccbg.bus_controller import LocalMidBandEgress
    from ccbg.splice import Axis2Gate

    X = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    y = np.array([0, 0, 1, 1])
    sc_2a = StandardScaler().fit(X)
    clf_2a = LogisticRegression().fit(sc_2a.transform(X), y)
    X2b = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    sc_2b = StandardScaler().fit(X2b)
    clf_2b = LogisticRegression().fit(sc_2b.transform(X2b), y)

    eg = LocalMidBandEgress(
        layers=[1], scaler_2a=sc_2a, clf_2a=clf_2a, scaler_2b=sc_2b, clf_2b=clf_2b,
        index_free=True, rel_write_floor=0.5, use_log_rel_write=False, n_layer_feats=0,
    )
    feats = {
        "rel_write_last": np.array([10.0], dtype=np.float32),
        "rel_write_max": np.array([0.01], dtype=np.float32),  # strictly below floor=0.5
        "rel_write_mean": np.array([10.0], dtype=np.float32),
        "vocab_margin": np.array([10.0], dtype=np.float32),
        "H_out": np.array([0.0], dtype=np.float32),
    }
    p2a, _p2b, _c = eg.predict_from_features(feats)
    assert float(p2a[0]) <= 0.05 + 1e-6

    X4 = np.column_stack([X, np.array([0.0, 1.0, 2.0, 3.0])])
    sc4 = StandardScaler().fit(X4)
    clf4 = LogisticRegression().fit(sc4.transform(X4), y)
    ax2 = Axis2Gate(
        scaler_2a=sc4, clf_2a=clf4, scaler_2b=sc_2b, clf_2b=clf_2b,
        index_free=True, rel_write_floor=0.5, use_log_rel_write=False,
    )
    sp_feats = {
        "g_top1": np.array([10.0], dtype=np.float32),
        "delta_kl": np.array([10.0], dtype=np.float32),
        "rel_write_last": np.array([10.0], dtype=np.float32),
        "rel_write_max": np.array([0.01], dtype=np.float32),
        "vocab_margin": np.array([10.0], dtype=np.float32),
        "H_out": np.array([0.0], dtype=np.float32),
    }
    p2a_s, _, _ = ax2.predict_from_features(sp_feats)
    assert float(p2a_s[0]) <= 0.05 + 1e-6


def test_carbon_must_fix_4_sharding_simhash_and_no_hidden_ktrain() -> None:
    from ccbg.sharding import make_jl_matrix, make_simhash_matrix

    model, tok = _make_toy(seed=15, d=16, d_ff=32)
    facts_0 = _make_facts("ShA", ("Alpha", "Beta"))
    facts_1 = _make_facts("ShB", ("Gamma", "Delta"))
    c0 = build_value_masked_kl_mlp_db(
        model, tok, facts_0, db_layers=(1, 2), anchor_texts=["Sky blue"],
        rank=2, epochs=2, lr=1e-3, kl_weight=0.5, seed=7,
        dedup_k_train_by_entity=True, min_steps=6, cosine_lr=True, kl_tail_tokens=4,
    )
    c1 = build_value_masked_kl_mlp_db(
        model, tok, facts_1, db_layers=(1, 2), anchor_texts=["Sky blue"],
        rank=2, epochs=2, lr=1e-3, kl_weight=0.5, seed=11,
        dedup_k_train_by_entity=True, min_steps=6, cosine_lr=True, kl_tail_tokens=4,
    )
    assert c0.metadata["steps_run"] >= 6
    assert c0.metadata["effective_rank_mean"] <= 2.0 + 1e-3
    assert c0.metadata["K_train"][1].shape[1] == 2  # entity-deduped

    jl = make_jl_matrix(16, proj_dim=8, seed=7)
    sh_mat = make_simhash_matrix(16, num_bits=64, seed=17)
    s0 = build_shard_entry(0, "s0", c0, relations=("director",), jl_mat=jl, simhash_mat=sh_mat, simhash_bits=64)
    s1 = build_shard_entry(1, "s1", c1, relations=("director",), jl_mat=jl, simhash_mat=sh_mat, simhash_bits=64)
    # Strip hidden fp32 K_train from cartridge metadata to prove bank uses ONLY quantized index!
    s0.cartridge.metadata["K_train"] = None
    s1.cartridge.metadata["K_train"] = None
    bank = ShardedCartridgeBank([s0, s1], jl_mat=jl, simhash_mat=sh_mat)
    assert bank.total_ktrain_nbytes("simhash_1layer_256bit", include_mean=True) > bank.total_ktrain_nbytes("simhash_1layer_256bit", include_mean=False)

    qs = [facts_0[0].eval_prompt, facts_1[0].eval_prompt]
    cache = bank.extract_query_cache(model, tok, qs, capture_mlp_base=False)
    r_sh = bank.score_shards_ktrain(cache, mode="simhash_1layer_256bit")
    assert r_sh["scores"].shape == (2, 2) and np.all(np.isfinite(r_sh["scores"]))
    r_jl1 = bank.score_shards_ktrain(cache, mode="jl64_1layer")
    assert r_jl1["scores"].shape == (2, 2) and np.all(np.isfinite(r_jl1["scores"]))
    # Verify quantized override flows cleanly through route_with_egress_fallback
    fb = bank.route_with_egress_fallback(model, tok, cache, mode="simhash_1layer_256bit", allow_top2_fallback=True)
    assert fb["final_shard_idx"].shape == (2,)


def test_carbon_must_fix_5_relations_override_and_should_fix_3_5() -> None:
    from ccbg.sharding import calibrate_tau_shard

    # MUST_FIX-5: relations_override pairs ALL domains with shard's stored relations (no KeyError!)
    ents = [
        {"qid": "Q1", "label": "Film One", "domain": "cinema"},
        {"qid": "Q2", "label": "Book Two", "domain": "literature"},
        {"qid": "Q3", "label": "Inst Three", "domain": "institutions"},
    ]
    prompts, out_ents = build_ood_silence_prompts(
        ents, {"cinema": ("director", "composer")}, relations_override=("director", "composer")
    )
    assert len(prompts) == 3 * 2 * 2
    assert len(out_ents) == 12

    # SHOULD_FIX-3: substring guard now catches overlaps with cal_null_entities too (not just in_db!)
    snap = _make_clean_snapshot()
    bad_cal = _make_clean_ood_silence()
    bad_cal[0]["label"] = "Delta Cinema Extended"
    with pytest.raises(AssertionError, match="Substring overlap"):
        audit_ood_silence_zero_overlap(snap, bad_cal, check_substrings=True, check_rare_tokens=False)

    # SHOULD_FIX-5: calibrate_tau_shard honors >= max(0.0, target_tpr - 0.05) when in_q < ood_p95
    in_s = np.linspace(0.1, 1.0, 100)
    ood_s = np.linspace(0.0, 0.95, 100)
    cal = calibrate_tau_shard(in_s, ood_s, target_tpr=0.95)
    assert cal["cal_tpr"] >= 0.90 - 1e-6


def test_carbon_note_3_find_entity_after_question_marker() -> None:
    from ccbg.ood_silence import _find_entity_rel_pos

    tok = _NewlineAndSpecialToyTokenizer(vocab_size=256)
    p = wrap_qa("Identify the director of Question.")
    ids = tok.encode(p, add_special_tokens=True)
    pos = _find_entity_rel_pos(tok, p, "Question", ids)
    # Must match "Question" AFTER "Question: ", NOT the prefix label at token 0!
    assert pos > 3

