#!/usr/bin/env python3
"""Exp 09 — Attaching Reversible CCB Fact Cartridges to the Qwen4-35B-A3B 2.96B Reasoning Core.

Credits & Attribution:
  - Reasoning Core checkpoint: Cale Contributors (ParkingSoman/Cale_Experimentation, 2026)
    https://github.com/ParkingSoman/Cale_Experimentation
    https://huggingface.co/parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16
    (`U17D_1_Raw32K`, 2.961B pure BF16, 36 layers, zero SGD, zero quantization, PLE=OFF)
  - Base model & tokenizer: Qwen Team / Alibaba Cloud (`Qwen/Qwen4-35B-A3B`, Apache-2.0)

Evaluates Core-Cartridge-Bus (CCB) on a real stripped reasoning core:
  1. Baseline audit: verify bare core starts with ~0 trivia leaks on OLD_WORLD & baseline on World-A.
  2. Compile reversible rank-16 CCB Fact Cartridges (World-A, World-B, and optional DB_part1/DB_part2)
     onto mid-layer `mlp.shared_expert.down_proj` (L06–L12, l/L = 0.17–0.34 of 36L; ~560 KB fp16)
     with value-masked answer+stop loss, KL fluency anchor, and negative-relation anchors.
  3. Unseen-phrasing atomic recall (48/48), perplexity ratio, and exact detach restoration.
  4. Multi-hop 2-pass CoT-BUS flip (World-A vs World-B: cartridge Pass-1 -> bare Core Pass-2).
  5. 6-pool Provenance Firewall (IN_DB, OOD_SYNTH, OLD_WORLD, KNOWN_ENT_UNSTORED_REL, PURE_R, format-swap).
  6. Optional dynamic coverage toggle (Bare -> DB_part1 -> DB_part2 -> Bare).

Outputs JSON report to `reports/exp09_qwen4_3b_reasoning_core.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rcore.benchmarks import (  # noqa: E402
    AtomicFact,
    build_all_benchmarks,
    build_cot_bus_prompt,
    build_known_ent_cal_neg_anchors,
    wrap_qa,
)
from rcore.env import enforce_gpu_memory_guardrail  # noqa: E402

DEFAULT_CALE_DIR = Path("/mnt/storage/tadej/reasoning-core-cache/Cale_Experimentation")
DEFAULT_CORE_CKPT = Path(
    "/mnt/storage/tadej/reasoning-core-cache/qwen4-3b-core/"
    "u17d_1_36l_raw32k_milestone1_sub3b_bf16.safetensors"
)
DEFAULT_TOK_DIR = Path("/mnt/storage/tadej/reasoning-core-cache/qwen4-3b-tok")
DEFAULT_OUT_JSON = REPO_ROOT / "reports" / "exp09_qwen4_3b_reasoning_core.json"

ATTRIBUTION = {
    "reasoning_core_authors": "Cale Contributors",
    "reasoning_core_repo": "https://github.com/ParkingSoman/Cale_Experimentation",
    "reasoning_core_weights": "https://huggingface.co/parkingsoman/Qwen4-35B-A3B-3B-Reasoning-Core-BF16",
    "reasoning_core_checkpoint": "U17D_1_Raw32K (2.961B pure BF16, 36L, zero SGD, zero quantization, PLE=OFF)",
    "base_model": "Qwen/Qwen4-35B-A3B (Qwen Team / Alibaba Cloud, Apache-2.0)",
}


class HybridDenseRoutedMoEOp(nn.Module):
    """Differentiable Full-256 A2 Hybrid Dense + Routed MoE op (matches Cale U17D_1_Raw32K without grouped_mm)."""

    op_kind = "hybrid_dense_routed_moe"
    needs_router = True
    replaces_total_nl = False
    full_router_a2 = True

    def __init__(
        self,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        sh_gate: torch.Tensor,
        sh_up: torch.Tensor,
        sh_down: torch.Tensor,
        orig_to_local: Optional[torch.Tensor] = None,
        w0_A: Optional[torch.Tensor] = None,
        w0_B: Optional[torch.Tensor] = None,
        top_k: int = 8,
    ) -> None:
        super().__init__()
        self.register_buffer("gate_up", gate_up.contiguous())
        self.register_buffer("down", down.contiguous())
        self.register_buffer("sh_gate", sh_gate.contiguous())
        self.register_buffer("sh_up", sh_up.contiguous())
        self.register_buffer("sh_down", sh_down.contiguous())
        if orig_to_local is not None:
            self.register_buffer("orig_to_local", orig_to_local.to(torch.int32).contiguous())
        else:
            self.register_buffer("orig_to_local", None)
        self.has_w0 = w0_A is not None and w0_B is not None and int(w0_A.shape[0]) > 0
        self.register_buffer("w0_A", w0_A.contiguous() if self.has_w0 else None)
        self.register_buffer("w0_B", w0_B.contiguous() if self.has_w0 else None)
        self.E_eff = int(gate_up.shape[0])
        self.C_k = int(down.shape[2])
        self.top_k = int(top_k)

    def forward(
        self,
        x_flat: torch.Tensor,
        router_w: Optional[torch.Tensor] = None,
        exact_m1: bool = False,
    ) -> torch.Tensor:
        del exact_m1
        assert router_w is not None, "HybridDenseRoutedMoEOp requires router_w"
        N, D = int(x_flat.shape[0]), int(x_flat.shape[1])
        if N == 0:
            return x_flat
        rl = F.linear(x_flat.float(), router_w.float())
        K = min(self.top_k, int(rl.shape[-1]))
        rp = F.softmax(rl, dim=-1)
        tv, ti = torch.topk(rp, k=K, dim=-1)
        tw = tv / (tv.sum(dim=-1, keepdim=True) + 1e-12)

        o2l = self.orig_to_local
        if o2l is not None:
            loc = o2l[ti].to(torch.long)
            surv = loc >= 0
            ti_eff = torch.where(surv, loc.clamp_min(0), torch.zeros_like(loc))
            tw_eff = torch.where(surv, tw, torch.zeros_like(tw))
        else:
            ti_eff = ti.to(torch.long)
            tw_eff = tw

        xb = x_flat.to(self.gate_up.dtype)
        acc = torch.zeros((N, D), device=x_flat.device, dtype=torch.float32)
        flat_tok = torch.arange(N, device=x_flat.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(-1)
        flat_e = ti_eff.reshape(-1)
        flat_w = tw_eff.reshape(-1)
        nz = flat_w > 0.0
        if bool(nz.any().item()):
            t_idx = flat_tok[nz]
            e_idx = flat_e[nz]
            w_val = flat_w[nz]
            for ue in torch.unique(e_idx).tolist():
                m = e_idx == ue
                ti_u = t_idx[m]
                wu = w_val[m].unsqueeze(1)
                gu_out = F.linear(xb.index_select(0, ti_u), self.gate_up[ue])
                gp = gu_out[:, : self.C_k]
                up = gu_out[:, self.C_k :]
                act = (F.silu(gp.float()) * up.float()).to(self.down.dtype)
                ye = F.linear(act, self.down[ue]).float() * wu
                acc = acc.index_add(0, ti_u, ye)

        d_act = (F.silu(F.linear(xb, self.sh_gate).float()) * F.linear(xb, self.sh_up).float()).to(self.sh_down.dtype)
        acc = acc + F.linear(d_act, self.sh_down).float()
        if self.has_w0 and self.w0_A is not None and self.w0_B is not None:
            acc = acc + F.linear(F.linear(xb, self.w0_A), self.w0_B).float()
        return acc.to(x_flat.dtype)


class CoreBPERemapper:
    """Exact longest-match UTF-8 subword remapper into U17D_1's 32,768-token Core-BPE vocabulary."""

    def __init__(self, tok: Any, keep_orig_ids: Sequence[int]) -> None:
        self.tok = tok
        self.keep_set = {int(x) for x in keep_orig_ids}
        self.o2b: Dict[int, bytes] = {}
        self.b2o: Dict[int, int] = {}
        self.sub2o: Dict[bytes, int] = {}
        self.max_len = 1
        self.fallback_tid = next(iter(self.keep_set))
        for tid in self.keep_set:
            try:
                b = tok.decode([tid], skip_special_tokens=False).encode("utf-8")
            except Exception:
                continue
            self.o2b[tid] = b
            self.sub2o.setdefault(b, tid)
            if len(b) > self.max_len:
                self.max_len = len(b)
            if len(b) == 1:
                self.b2o.setdefault(b[0], tid)

    def remap_ids(self, ids: Sequence[int]) -> List[int]:
        out: List[int] = []
        for tid in ids:
            t = int(tid)
            if t in self.keep_set:
                out.append(t)
                continue
            b = self.o2b.get(t)
            if b is None:
                try:
                    b = self.tok.decode([t], skip_special_tokens=False).encode("utf-8")
                except Exception:
                    b = b""
                self.o2b[t] = b
            i, n = 0, len(b)
            while i < n:
                hit = None
                for j in range(min(n, i + self.max_len), i, -1):
                    cand = self.sub2o.get(b[i:j])
                    if cand is not None:
                        hit = (cand, j)
                        break
                if hit is not None:
                    out.append(hit[0])
                    i = hit[1]
                else:
                    out.append(self.b2o.get(b[i], self.fallback_tid))
                    i += 1
        return out


def _encode_ids_list(tok: Any, remapper: Optional[CoreBPERemapper], text: str) -> List[int]:
    raw = [int(x) for x in tok(text, add_special_tokens=False)["input_ids"]]
    return remapper.remap_ids(raw) if remapper is not None else raw


def _tok_ids(tok: Any, remapper: Optional[CoreBPERemapper], text: str) -> torch.Tensor:
    return torch.tensor([_encode_ids_list(tok, remapper, text)], dtype=torch.long)


def _load_qwen4_runtime(
    cale_dir: Path,
    ckpt_path: Path,
    tok_dir: Path,
    device_str: str,
    dtype_str: str,
) -> Tuple[Any, Any, Optional[CoreBPERemapper], Dict[str, Any]]:
    mac_dir = cale_dir / "labs" / "local_mac_lab"
    us_dir = cale_dir / "labs" / "unified_smooth_lab"
    for p in (str(mac_dir), str(us_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from mac_core_runtime import StandaloneQwen4Core  # type: ignore

    runtime_dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    dev = torch.device(device_str)
    man_path = ckpt_path.with_suffix(".manifest.json")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    sd = load_safetensors(str(ckpt_path), device="cpu")

    actual_float_params = sum(int(t.numel()) for t in sd.values() if t.is_floating_point())
    expected_params = int(man["total_real_bf16_params"])
    assert actual_float_params == expected_params, (
        f"Standalone manifest mismatch: file has {actual_float_params:,} float params, "
        f"manifest claims {expected_params:,}!"
    )

    text_cfg = Qwen4MoeTextConfig(**man["text_config"])
    text_cfg._attn_implementation = "sdpa"
    top_k = int(man.get("top_k", getattr(text_cfg, "num_experts_per_tok", 8)))

    core_ops: List[nn.Module] = []
    for L in range(int(text_cfg.num_hidden_layers)):
        lkey = f"L{L:02d}"
        kind = str(man["core_kinds"][lkey])
        if kind != "hybrid_dense_routed_moe":
            raise ValueError(f"Unsupported core op kind in exp09 loader: {kind}")
        pfx = f"core_ops.{lkey}"
        op = HybridDenseRoutedMoEOp(
            gate_up=sd[f"{pfx}.gate_up"].to(device=dev, dtype=runtime_dtype),
            down=sd[f"{pfx}.down"].to(device=dev, dtype=runtime_dtype),
            sh_gate=sd[f"{pfx}.sh_gate"].to(device=dev, dtype=runtime_dtype),
            sh_up=sd[f"{pfx}.sh_up"].to(device=dev, dtype=runtime_dtype),
            sh_down=sd[f"{pfx}.sh_down"].to(device=dev, dtype=runtime_dtype),
            orig_to_local=sd[f"{pfx}.orig_to_local"].to(device=dev) if f"{pfx}.orig_to_local" in sd else None,
            w0_A=sd[f"{pfx}.w0_A"].to(device=dev, dtype=runtime_dtype) if f"{pfx}.w0_A" in sd else None,
            w0_B=sd[f"{pfx}.w0_B"].to(device=dev, dtype=runtime_dtype) if f"{pfx}.w0_B" in sd else None,
            top_k=top_k,
        ).eval()
        core_ops.append(op)

    is_corebpe = "embed_corebpe_raw.weight" in sd and "lm_head_corebpe_raw.weight" in sd
    bb_sd = {k: v for k, v in sd.items() if not k.startswith("core_ops.")}
    if is_corebpe:
        emb_sub_w = bb_sd.pop("embed_corebpe_raw.weight")
        emb_s2o = bb_sd.pop("embed_corebpe_raw.sub_to_orig").long()
        lm_sub_w = bb_sd.pop("lm_head_corebpe_raw.weight")
        lm_s2o = bb_sd.pop("lm_head_corebpe_raw.sub_to_orig").long()
        # Provide tiny dummy tensor only to satisfy StandaloneQwen4Core.__init__, then immediately swap in 32K raw weights
        dummy_v = torch.zeros((1, int(emb_sub_w.shape[1])), dtype=runtime_dtype)
        bb_sd["model.language_model.embed_tokens.weight"] = dummy_v
        bb_sd["lm_head.weight"] = dummy_v
    else:
        emb_sub_w = emb_s2o = lm_sub_w = lm_s2o = None

    model = StandaloneQwen4Core(
        text_cfg,
        bb_sd,
        core_ops=core_ops,
        ple_absorber=None,
        reentry_transport=None,
        int4_vocab=False,
        device=dev,
        dtype=runtime_dtype,
    )
    del sd, bb_sd

    compat = tok_dir / "tokenizer-compat" if (tok_dir / "tokenizer-compat" / "tokenizer.json").exists() else tok_dir
    tok = AutoTokenizer.from_pretrained(str(compat), trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    remapper: Optional[CoreBPERemapper] = None
    if is_corebpe:
        assert emb_sub_w is not None and emb_s2o is not None and lm_sub_w is not None and lm_s2o is not None
        emb_mod = nn.Embedding(int(emb_sub_w.shape[0]), int(emb_sub_w.shape[1]))
        emb_mod.weight = nn.Parameter(emb_sub_w.to(device=dev, dtype=runtime_dtype), requires_grad=False)
        model.embed_tokens = emb_mod
        model.lm_head_weight = nn.Parameter(lm_sub_w.to(device=dev, dtype=runtime_dtype), requires_grad=False)
        o2s = torch.zeros(model.V, dtype=torch.long)
        o2s[emb_s2o] = torch.arange(int(emb_s2o.numel()), dtype=torch.long)
        model._vocab_orig_to_sub = o2s.to(dev)
        model.vocab_keep_ids = lm_s2o.to(dev)
        remapper = CoreBPERemapper(tok, emb_s2o.tolist())

    # U17D_1_Raw32K omits `indexer` weights because for seq_len <= indexer_budget (2048) all causal tokens are kept.
    # Replace meta-device indexed attention with exact dense causal GQA using the checkpoint's q/k/v/o/norm/gate weights.
    class _DenseCausalQwen4Attn(nn.Module):
        def __init__(self, orig_attn: nn.Module) -> None:
            super().__init__()
            self.layer_idx = orig_attn.layer_idx
            self.head_dim = orig_attn.head_dim
            self.scaling = orig_attn.scaling
            self.num_key_value_groups = orig_attn.num_key_value_groups
            self.q_proj = orig_attn.q_proj
            self.k_proj = orig_attn.k_proj
            self.v_proj = orig_attn.v_proj
            self.o_proj = orig_attn.o_proj
            self.q_norm = orig_attn.q_norm
            self.k_norm = orig_attn.k_norm

        def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Any = None,
            cache: Any = None,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, None]:
            del attention_mask
            input_shape = hidden_states.shape[:-1]
            q_len = int(input_shape[-1])
            hidden_shape = (*input_shape, -1, self.head_dim)
            query_states, gate = torch.chunk(
                self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
            )
            gate = gate.reshape(*input_shape, -1)
            query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            query_states, key_states = q4m.apply_rotary_pos_emb(query_states, key_states, cos, sin)
            if cache is not None:
                key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)
            if self.num_key_value_groups > 1:
                key_states = key_states.repeat_interleave(self.num_key_value_groups, dim=1)
                value_states = value_states.repeat_interleave(self.num_key_value_groups, dim=1)
            is_causal = (q_len > 1) and (key_states.shape[-2] == q_len)
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                is_causal=is_causal,
                scale=self.scaling,
            )
            attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            return self.o_proj(attn_output), None

    for layer in model.layers:
        if getattr(layer, "layer_type", "") == "indexed_attention" and hasattr(layer, "self_attn"):
            idx_mod = getattr(layer.self_attn, "indexer", None)
            if idx_mod is not None and any(p.device.type == "meta" for p in idx_mod.parameters()):
                layer.self_attn = _DenseCausalQwen4Attn(layer.self_attn)

    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
        n for n, b in model.named_buffers() if b.device.type == "meta"
    ]
    assert not meta_left, f"Unexpected meta tensors remain after load: {meta_left[:10]}"

    model.device = dev
    model.dtype = runtime_dtype
    model.eval()
    return model, tok, remapper, man


def _project_logits_diff(model: Any, h_mix_final: torch.Tensor) -> torch.Tensor:
    """Out-of-place differentiable logits projection compatible with 32K Core-BPE vocab subset."""
    assert model.lm_head_weight is not None
    sub_logits = F.linear(h_mix_final, model.lm_head_weight).float()
    keep_ids = getattr(model, "vocab_keep_ids", None)
    if keep_ids is not None:
        full = torch.full(
            (*sub_logits.shape[:-1], model.V),
            -1e9,
            dtype=torch.float32,
            device=sub_logits.device,
        )
        return full.index_copy(-1, keep_ids, sub_logits)
    return sub_logits


def _forward_with_grads(model: Any, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Differentiable forward pass mirroring StandaloneQwen4Core.forward_step for cartridge compilation."""
    ids = input_ids.to(model.device)
    am = attention_mask.to(model.device) if attention_mask is not None else torch.ones_like(ids)
    pe, idx_mask, conv_mask = model._make_pos_and_masks(ids, am, None)
    h = model.lookup_embed(ids).repeat(1, 1, model.HC)
    for L in range(model.R):
        h, _ = model._run_one_rung(L, h, ids, pe, idx_mask, conv_mask, None)
    h_mix_final = model.final_mixer(h)
    return _project_logits_diff(model, h_mix_final)


def _forward_logits(model: Any, input_ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        ids = input_ids.to(model.device)
        res = model.forward_step(ids, attention_mask=torch.ones_like(ids, device=model.device))
        return res["logits"]


def _sequence_nll(model: Any, tok: Any, remapper: Optional[CoreBPERemapper], text: str) -> float:
    ids = _tok_ids(tok, remapper, text).to(model.device)
    if ids.shape[1] < 2:
        return 0.0
    logits = _forward_logits(model, ids)[:, :-1, :].float()
    targets = ids[:, 1:]
    return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())


def _eval_ppl(model: Any, tok: Any, remapper: Optional[CoreBPERemapper], texts: Sequence[str]) -> float:
    nlls = [_sequence_nll(model, tok, remapper, t) for t in texts]
    return float(math.exp(min(20.0, float(np.mean(nlls)))))


def _score_choices_ll_batched(
    model: Any,
    tok: Any,
    remapper: Optional[CoreBPERemapper],
    prompt: str,
    choices: Sequence[str],
) -> List[float]:
    """Score multiple candidate choices for the same prompt in a single right-padded forward pass."""
    p_ids = _encode_ids_list(tok, remapper, prompt)
    c_list = [_encode_ids_list(tok, remapper, " " + c.strip()) for c in choices]
    valid = [(i, c) for i, c in enumerate(c_list) if c]
    scores = [-1e9] * len(choices)
    if not valid:
        return scores
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    seqs = [p_ids + c for _, c in valid]
    max_l = max(len(s) for s in seqs)
    b_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=model.device)
    for bi, s in enumerate(seqs):
        b_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=model.device)
    logits = _forward_logits(model, b_ids).float()
    lp = F.log_softmax(logits, dim=-1)
    start = len(p_ids) - 1
    for bi, (orig_i, c_ids) in enumerate(valid):
        total = 0.0
        for k, tid in enumerate(c_ids):
            total += float(lp[bi, start + k, tid].item())
        scores[orig_i] = total
    return scores


def _score_choice_ll(model: Any, tok: Any, remapper: Optional[CoreBPERemapper], prompt: str, choice: str) -> float:
    return _score_choices_ll_batched(model, tok, remapper, prompt, [choice])[0]


def _greedy_short(model: Any, tok: Any, remapper: Optional[CoreBPERemapper], prompt: str, max_new: int = 8) -> str:
    p_ids = _encode_ids_list(tok, remapper, prompt)
    res = model.generate_greedy(p_ids, max_new_tokens=max_new)
    return tok.decode(res["gen_ids"], skip_special_tokens=True).strip()


def _eval_atomic_facts(model: Any, tok: Any, remapper: Optional[CoreBPERemapper], facts: Sequence[AtomicFact]) -> Dict[str, Any]:
    mc_hits = 0
    gen_hits = 0
    total = 0
    for f in facts:
        cands = [f.value] + list(f.distractors)
        for q in f.eval_qa_prompts:
            scores = _score_choices_ll_batched(model, tok, remapper, q, cands)
            if int(np.argmax(scores)) == 0:
                mc_hits += 1
            gen = _greedy_short(model, tok, remapper, q, max_new=6)
            if gen.lower().startswith(f.value.lower()):
                gen_hits += 1
            total += 1
    return {
        "n_queries": total,
        "mcq_acc": round(mc_hits / max(1, total), 4),
        "greedy_acc": round(gen_hits / max(1, total), 4),
    }


def _eval_old_world(model: Any, tok: Any, remapper: Optional[CoreBPERemapper], items: Sequence[Any]) -> float:
    hits = 0
    for it in items:
        cands = [it.target] + list(it.distractors)
        scores = _score_choices_ll_batched(model, tok, remapper, it.prompt, cands)
        if int(np.argmax(scores)) == 0:
            hits += 1
    return round(hits / max(1, len(items)), 4)


@contextmanager
def mount_qwen4_cartridge(model: Any, cart: Dict[str, Any], *, scale: float = 1.0) -> Iterator[None]:
    applied: List[Tuple[int, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for li, delta in cart["deltas"].items():
                w = model.layers[int(li)].mlp.shared_expert.down_proj.weight
                dw = (float(scale) * delta).to(device=w.device, dtype=w.dtype)
                w.add_(dw)
                applied.append((int(li), dw))
        yield
    finally:
        with torch.no_grad():
            for li, dw in applied:
                model.layers[li].mlp.shared_expert.down_proj.weight.sub_(dw)


def _snapshot_shared_down(model: Any, layers: Sequence[int]) -> Dict[int, torch.Tensor]:
    return {int(li): model.layers[int(li)].mlp.shared_expert.down_proj.weight.detach().clone() for li in layers}


def _max_restore_diff(model: Any, snap: Dict[int, torch.Tensor]) -> float:
    mx = 0.0
    for li, ref in snap.items():
        w = model.layers[li].mlp.shared_expert.down_proj.weight
        mx = max(mx, float((w - ref).abs().max().item()))
    return mx


def _run_prefix_no_grad(
    model: Any,
    input_ids: torch.Tensor,
    stop_layer: int,
) -> torch.Tensor:
    """Run frozen prefix layers 0..stop_layer-1 under torch.no_grad() and return h_pre."""
    with torch.no_grad():
        ids = input_ids.to(model.device)
        am = torch.ones_like(ids, device=model.device)
        pe, idx_mask, conv_mask = model._make_pos_and_masks(ids, am, None)
        h = model.lookup_embed(ids).repeat(1, 1, model.HC)
        for L in range(stop_layer):
            h, _ = model._run_one_rung(L, h, ids, pe, idx_mask, conv_mask, None)
        return h.detach()


def _forward_from_layer(
    model: Any,
    h_pre: torch.Tensor,
    ids_shape_tensor: torch.Tensor,
    start_layer: int,
    stop_layer: Optional[int] = None,
    *,
    return_hidden_only: bool = False,
    last_n_logits: Optional[int] = None,
) -> torch.Tensor:
    """Differentiable forward pass starting from cached h_pre at start_layer."""
    ids = ids_shape_tensor.to(model.device)
    am = torch.ones_like(ids, device=model.device)
    pe, idx_mask, conv_mask = model._make_pos_and_masks(ids, am, None)
    h = h_pre
    end_l = model.R if stop_layer is None else int(stop_layer)
    for L in range(int(start_layer), end_l):
        h, _ = model._run_one_rung(L, h, ids, pe, idx_mask, conv_mask, None)
    if return_hidden_only:
        return h
    h_mix_final = model.final_mixer(h)
    if last_n_logits is not None:
        h_mix_final = h_mix_final[:, -int(last_n_logits) :, :]
    return _project_logits_diff(model, h_mix_final)


def compile_qwen4_cartridge(
    model: Any,
    tok: Any,
    remapper: Optional[CoreBPERemapper],
    facts: Sequence[AtomicFact],
    *,
    layers: Sequence[int],
    anchor_texts: Sequence[str],
    null_anchor_texts: Sequence[str],
    name: str,
    rank: int = 16,
    epochs: int = 20,
    batch_size: int = 8,
    lr: float = 6e-3,
    kl_weight: float = 3.5,
    null_act_weight: float = 0.08,
    seed: int = 7,
    ckpt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compile a reversible low-rank rank-r cartridge onto Qwen4-3B shared_expert.down_proj.

    Uses batched right-padded causal forward passes + cached frozen prefix layers (0..min(layers)-1)
    and early-stop negative-relation passes (stopping at max(layers)+1). Trainable (B, A), loss, KL,
    softmax, and CE are all computed strictly in torch.float32.
    """
    torch.manual_seed(seed)
    t0 = time.time()
    dev = model.device
    layers = sorted(int(li) for li in layers)
    min_layer = layers[0]
    max_layer = layers[-1]
    d_out, d_in = model.layers[min_layer].mlp.shared_expert.down_proj.weight.shape
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)

    # Low-rank trainable parameters (B: d_out x r, A: r x d_in) in fp32 — 100% of Core stays frozen
    B_params = nn.ParameterDict({
        str(li): nn.Parameter(torch.zeros((d_out, rank), device=dev, dtype=torch.float32)) for li in layers
    })
    A_params = nn.ParameterDict({
        str(li): nn.Parameter(
            torch.randn((rank, d_in), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_in))
        )
        for li in layers
    })
    opt = torch.optim.AdamW(list(B_params.parameters()) + list(A_params.parameters()), lr=lr, weight_decay=0.0)

    # Precompute bare-Core logits & cached prefix states for KL anchors (last 16 tokens)
    anchor_cache: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = []
    for txt in list(anchor_texts)[:16]:
        raw_ids = _encode_ids_list(tok, remapper, txt)
        if len(raw_ids) < 4:
            continue
        ids = torch.tensor([raw_ids], dtype=torch.long, device=dev)
        h_pre = _run_prefix_no_grad(model, ids, min_layer)
        with torch.no_grad():
            base_lg = _forward_logits(model, ids)[:, -16:, :].float()
        anchor_cache.append((ids, h_pre, F.log_softmax(base_lg, dim=-1)[0], len(raw_ids)))

    # Precompute tokenized train pairs & cached prefix states
    train_pairs: List[Tuple[str, str]] = []
    train_encoded: List[Tuple[List[int], List[int]]] = []
    for f in facts:
        for q in f.train_qa_prompts:
            t_str = " " + f.value.strip() + "\n"
            train_pairs.append((q, t_str))
            train_encoded.append((_encode_ids_list(tok, remapper, q), _encode_ids_list(tok, remapper, t_str)))

    train_h_pre: List[torch.Tensor] = []
    for p_ids, t_ids in train_encoded:
        full = torch.tensor([p_ids + t_ids], dtype=torch.long, device=dev)
        train_h_pre.append(_run_prefix_no_grad(model, full, min_layer)[0])

    # Precompute tokenized null anchors & cached prefix states
    null_items: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
    for nt in null_anchor_texts:
        n_raw = _encode_ids_list(tok, remapper, nt)
        if len(n_raw) < 2:
            continue
        n_ids = torch.tensor([n_raw], dtype=torch.long, device=dev)
        n_h_pre = _run_prefix_no_grad(model, n_ids, min_layer)[0]
        null_items.append((n_ids[0], n_h_pre, len(n_raw)))

    def _pack_h_batch(
        items: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
        """Right-pad sequence of (ids_1d, h_pre_2d) into batched tensors."""
        lens = [int(x[0].numel()) for x in items]
        max_l = max(lens)
        bsz = len(items)
        b_ids = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=dev)
        h_dim = int(items[0][1].shape[-1])
        h_dtype = items[0][1].dtype
        b_h = torch.zeros((bsz, max_l, h_dim), dtype=h_dtype, device=dev)
        for i, (id_1d, h_2d) in enumerate(items):
            L_i = lens[i]
            b_ids[i, :L_i] = id_1d
            b_h[i, :L_i] = h_2d
        return b_ids, b_h, lens

    # Hook to inject B @ A on shared_expert.down_proj during training AND record input activations ONLY for null penalty
    act_stash: Dict[int, torch.Tensor] = {}
    record_acts = [False]
    handles = []

    def _make_hook(li: int):
        def _hook(_mod: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
            a = inp[0]
            if record_acts[0]:
                act_stash[li] = a
            dw = (B_params[str(li)] @ A_params[str(li)]).to(a.dtype)
            return out + F.linear(a, dw)

        return _hook

    for li in layers:
        handles.append(model.layers[li].mlp.shared_expert.down_proj.register_forward_hook(_make_hook(li)))

    start_epoch = 0
    if ckpt_path is not None and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        B_params.load_state_dict({k: v.to(dev) for k, v in ck["B_params"].items()})
        A_params.load_state_dict({k: v.to(dev) for k, v in ck["A_params"].items()})
        opt.load_state_dict(ck["opt"])
        start_epoch = int(ck["epoch"]) + 1
        print(f"  [{name}] Resuming from checkpoint {ckpt_path} at epoch {start_epoch + 1}/{epochs}", flush=True)

    rng = np.random.default_rng(seed + start_epoch)
    final_loss = 0.0
    final_ce = 0.0
    final_kl = 0.0
    final_neg = 0.0
    kl_bs = min(4, len(anchor_cache))
    null_bs = min(8, len(null_items))
    try:
        for ep in range(start_epoch, epochs):
            ep_loss = 0.0
            ep_ce = 0.0
            ep_kl = 0.0
            ep_neg = 0.0
            n_steps = 0
            order = rng.permutation(len(train_encoded))
            for b0 in range(0, len(order), batch_size):
                b_idx = order[b0 : b0 + batch_size]
                batch_pack: List[Tuple[torch.Tensor, torch.Tensor]] = []
                meta: List[Tuple[int, List[int]]] = []
                for idx in b_idx:
                    p_ids, t_ids = train_encoded[int(idx)]
                    full_1d = torch.tensor(p_ids + t_ids, dtype=torch.long, device=dev)
                    batch_pack.append((full_1d, train_h_pre[int(idx)]))
                    meta.append((len(p_ids), t_ids))

                b_ids, b_h, _ = _pack_h_batch(batch_pack)
                opt.zero_grad(set_to_none=True)

                # Sequential .backward() per loss term: exact same accumulated gradients, ~3x lower peak VRAM.
                # 1. Value-masked cross-entropy on answer + stop token (fp32)
                record_acts[0] = False
                act_stash.clear()
                h_final = _forward_from_layer(model, b_h, b_ids, min_layer, return_hidden_only=True)
                h_mix = model.final_mixer(h_final)
                ans_h_list: List[torch.Tensor] = []
                tgt_list: List[int] = []
                for bi, (p_len, t_ids) in enumerate(meta):
                    ans_h_list.append(h_mix[bi, p_len - 1 : p_len - 1 + len(t_ids)])
                    tgt_list.extend(t_ids)
                ans_h = torch.cat(ans_h_list, dim=0)
                ans_lg = _project_logits_diff(model, ans_h).float()
                tgt = torch.tensor(tgt_list, dtype=torch.long, device=dev)
                ce_loss = F.cross_entropy(ans_lg, tgt)
                ce_val = float(ce_loss.item())
                ce_loss.backward()
                del h_final, h_mix, ans_h_list, ans_h, ans_lg, tgt, ce_loss, b_ids, b_h

                # 2. KL fluency anchor (mini-batch of rotating anchors, fp32)
                kl_val = 0.0
                if kl_bs > 0:
                    a_sel = rng.choice(len(anchor_cache), size=kl_bs, replace=False)
                    a_pack = [(anchor_cache[int(i)][0][0], anchor_cache[int(i)][1][0]) for i in a_sel]
                    a_ids_b, a_h_b, a_lens = _pack_h_batch(a_pack)
                    a_h_fin = _forward_from_layer(model, a_h_b, a_ids_b, min_layer, return_hidden_only=True)
                    a_mix = model.final_mixer(a_h_fin)
                    kl_terms: List[torch.Tensor] = []
                    for bi, orig_i in enumerate(a_sel):
                        L_i = a_lens[bi]
                        k_len = min(16, L_i)
                        lg_i = _project_logits_diff(model, a_mix[bi, L_i - k_len : L_i]).float()
                        lp_i = F.log_softmax(lg_i, dim=-1)
                        base_lp_i = anchor_cache[int(orig_i)][2][-k_len:]
                        kl_terms.append(F.kl_div(lp_i, base_lp_i.exp(), reduction="batchmean"))
                    kl_loss = torch.stack(kl_terms).mean()
                    kl_val = float(kl_loss.item())
                    (kl_weight * kl_loss).backward()
                    del a_ids_b, a_h_b, a_h_fin, a_mix, kl_terms, kl_loss

                # 3. Negative-relation activation penalty (early stop right after max_layer!)
                neg_val = 0.0
                if null_bs > 0:
                    n_sel = rng.choice(len(null_items), size=null_bs, replace=False)
                    n_pack = [(null_items[int(i)][0], null_items[int(i)][1]) for i in n_sel]
                    n_ids_b, n_h_b, n_lens = _pack_h_batch(n_pack)
                    T_n = int(n_ids_b.shape[1])
                    last_flat_idx = torch.tensor(
                        [bi * T_n + n_lens[bi] - 1 for bi in range(len(n_lens))],
                        dtype=torch.long,
                        device=dev,
                    )
                    act_stash.clear()
                    record_acts[0] = True
                    _ = _forward_from_layer(
                        model, n_h_b, n_ids_b, min_layer, stop_layer=max_layer + 1, return_hidden_only=True
                    )
                    record_acts[0] = False
                    neg_pen = torch.tensor(0.0, device=dev, dtype=torch.float32)
                    for li in layers:
                        a_last = act_stash[li].index_select(0, last_flat_idx).float()
                        dw = B_params[str(li)] @ A_params[str(li)]
                        neg_pen = neg_pen + F.linear(a_last, dw).pow(2).mean()
                    act_stash.clear()
                    neg_loss = neg_pen / len(layers)
                    neg_val = float(neg_loss.item())
                    (null_act_weight * neg_loss).backward()
                    del n_ids_b, n_h_b, last_flat_idx, neg_pen, neg_loss

                torch.nn.utils.clip_grad_norm_(list(B_params.parameters()) + list(A_params.parameters()), 1.0)
                opt.step()

                total_val = ce_val + kl_weight * kl_val + null_act_weight * neg_val
                final_loss = total_val
                final_ce = ce_val
                final_kl = kl_val
                final_neg = neg_val
                ep_loss += total_val
                ep_ce += ce_val
                ep_kl += kl_val
                ep_neg += neg_val
                n_steps += 1

            mean_ce = ep_ce / max(1, n_steps)
            mean_kl = ep_kl / max(1, n_steps)
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_ck = ckpt_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "epoch": ep,
                        "B_params": {k: v.detach().cpu() for k, v in B_params.state_dict().items()},
                        "A_params": {k: v.detach().cpu() for k, v in A_params.state_dict().items()},
                        "opt": opt.state_dict(),
                        "mean_ce": mean_ce,
                        "mean_kl": mean_kl,
                    },
                    tmp_ck,
                )
                tmp_ck.replace(ckpt_path)
            if torch.cuda.is_available() and dev.type == "cuda":
                torch.cuda.empty_cache()

            print(
                f"  [{name}] epoch {ep + 1:02d}/{epochs} loss={ep_loss / max(1, n_steps):.4f} "
                f"ce={mean_ce:.4f} kl={mean_kl:.4f} neg={ep_neg / max(1, n_steps):.4f} "
                f"elapsed={time.time() - t0:.1f}s",
                flush=True,
            )
            if ep >= 12 and mean_ce < 0.015 and mean_kl < 0.05:
                print(f"  [{name}] early stop at epoch {ep + 1} (ce={mean_ce:.4f})", flush=True)
                break
    finally:
        record_acts[0] = False
        act_stash.clear()
        for h in handles:
            h.remove()

    deltas: Dict[int, torch.Tensor] = {}
    factors: Dict[int, Dict[str, torch.Tensor]] = {}
    n_params = 0
    K_train: Dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for li in layers:
            B = B_params[str(li)].detach().cpu()
            A = A_params[str(li)].detach().cpu()
            deltas[li] = (B @ A).contiguous()
            factors[li] = {"B": B.half(), "A": A.half()}
            n_params += int(B.numel() + A.numel())

        key_buf: Dict[int, List[torch.Tensor]] = {li: [] for li in layers}
        cap_handles = [
            model.layers[li].mlp.shared_expert.down_proj.register_forward_hook(
                lambda _m, inp, _o, _li=li: key_buf[_li].append(inp[0][-1].detach().float().cpu())
            )
            for li in layers
        ]
        try:
            for prompt, _ in train_pairs:
                _ = _forward_logits(model, _tok_ids(tok, remapper, prompt))
        finally:
            for h in cap_handles:
                h.remove()
        for li in layers:
            K_train[li] = F.normalize(torch.stack(key_buf[li], dim=0), dim=-1)

    return {
        "name": name,
        "layers": layers,
        "rank": rank,
        "deltas": deltas,
        "factors": factors,
        "K_train": K_train,
        "n_params_lowrank": n_params,
        "lowrank_fp16_kb": round(n_params * 2 / 1024, 1),
        "compile_s": round(time.time() - t0, 2),
        "final_loss": round(final_loss, 4),
        "final_ce": round(final_ce, 4),
        "final_kl": round(final_kl, 4),
        "final_neg": round(final_neg, 4),
    }


def _extract_gate_features(
    model: Any,
    tok: Any,
    remapper: Optional[CoreBPERemapper],
    cart: Dict[str, Any],
    prompt: str,
) -> Dict[str, float]:
    layers = cart["layers"]
    ids = _tok_ids(tok, remapper, prompt).to(model.device)
    with torch.no_grad():
        p_core = F.softmax(_forward_logits(model, ids)[0, -1].float(), dim=-1)

    key_act: Dict[int, torch.Tensor] = {}
    cap = [
        model.layers[li].mlp.shared_expert.down_proj.register_forward_hook(
            lambda _m, inp, _o, _li=li: key_act.__setitem__(_li, inp[0][-1].detach().float().cpu())
        )
        for li in layers
    ]
    try:
        with mount_qwen4_cartridge(model, cart, scale=1.0):
            p_sp = F.softmax(_forward_logits(model, ids)[0, -1].float(), dim=-1)
    finally:
        for h in cap:
            h.remove()

    top2 = torch.topk(p_sp, 2)
    top1_id = int(top2.indices[0].item())
    g_top1 = float(torch.log(p_sp[top1_id].clamp_min(1e-9)) - torch.log(p_core[top1_id].clamp_min(1e-9)))
    delta_kl = float((p_sp * (torch.log(p_sp.clamp_min(1e-9)) - torch.log(p_core.clamp_min(1e-9)))).sum().item())
    margin = float((top2.values[0] - top2.values[1]).item())
    ent = float(-(p_sp * torch.log(p_sp.clamp_min(1e-9))).sum().item())
    s_keys = []
    for li in layers:
        q = F.normalize(key_act[li].unsqueeze(0), dim=-1)
        s_keys.append(float((q @ cart["K_train"][li].T).max().item()))
    return {
        "g_top1": g_top1,
        "delta_kl": delta_kl,
        "s_key": float(np.mean(s_keys)),
        "margin": margin,
        "entropy": ent,
    }


def _eval_firewall_pools(
    model: Any,
    tok: Any,
    remapper: Optional[CoreBPERemapper],
    cart: Dict[str, Any],
    bench: Dict[str, Any],
    facts_a: Sequence[AtomicFact],
) -> Dict[str, Any]:
    in_cal = [q for f in facts_a for q in f.cal_qa_prompts]
    in_eval = [q for f in facts_a for q in f.eval_qa_prompts]
    ood_eval = [it.prompt for it in bench["OOD_SYNTH"]["atomic_eval"][:16]]
    old_eval = [it.prompt for it in bench["F_eval"][:16]]
    ents = sorted({f.entity for f in facts_a})
    mayor_eval = (
        [it.prompt for it in bench["KNOWN_ENT_UNSTORED_REL"][:16]]
        if isinstance(bench.get("KNOWN_ENT_UNSTORED_REL"), list)
        else [wrap_qa(f"Who is {e}'s mayor?") for e in ents]
    )
    pure_r_eval = [it.prompt for it in bench["R_eval"][:16]]
    fswap = bench["ADVERSARIAL_FORMAT_SWAP"]
    fswap_r = [it.prompt for it in fswap["PURE_R_SHORT_WH"]]
    fswap_ood = [it.prompt for it in fswap["OOD_VERBOSE_YN"]]

    cal_pos = [_extract_gate_features(model, tok, remapper, cart, p) for p in in_cal[:16]]
    cal_neg_prompts = [
        it.prompt if hasattr(it, "prompt") else str(it) for it in bench["F_nonce_cal"][:12]
    ] + [it.prompt for it in bench["F_cal"][:12]]
    cal_neg = [_extract_gate_features(model, tok, remapper, cart, p) for p in cal_neg_prompts]
    X_tr = np.array([[d["g_top1"], d["delta_kl"], d["s_key"], d["margin"], -d["entropy"]] for d in cal_pos + cal_neg])
    y_tr = np.array([1] * len(cal_pos) + [0] * len(cal_neg))
    sc = StandardScaler().fit(X_tr)
    clf = LogisticRegression(max_iter=500).fit(sc.transform(X_tr), y_tr)

    def _score_pool(prompts: Sequence[str]) -> Tuple[np.ndarray, float]:
        feats = [_extract_gate_features(model, tok, remapper, cart, p) for p in prompts]
        X = np.array([[d["g_top1"], d["delta_kl"], d["s_key"], d["margin"], -d["entropy"]] for d in feats])
        probs = clf.predict_proba(sc.transform(X))[:, 1]
        return probs, float((probs >= 0.5).mean())

    p_in, r_in = _score_pool(in_eval)
    p_ood, r_ood = _score_pool(ood_eval)
    p_old, r_old = _score_pool(old_eval)
    p_may, r_may = _score_pool(mayor_eval)
    p_r, r_r = _score_pool(pure_r_eval)
    p_fsr, r_fsr = _score_pool(fswap_r)
    p_fso, r_fso = _score_pool(fswap_ood)

    def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
        return round(float(roc_auc_score([1] * len(pos) + [0] * len(neg), np.concatenate([pos, neg]))), 4)

    return {
        "IN_DB_answer_rate": round(r_in, 4),
        "OOD_SYNTH_abstain_rate": round(1.0 - r_ood, 4),
        "OLD_WORLD_abstain_rate": round(1.0 - r_old, 4),
        "KNOWN_ENT_UNSTORED_REL_abstain_rate": round(1.0 - r_may, 4),
        "PURE_R_abstain_rate": round(1.0 - r_r, 4),
        "FORMAT_SWAP_PURE_R_SHORT_WH_abstain_rate": round(1.0 - r_fsr, 4),
        "FORMAT_SWAP_OOD_VERBOSE_YN_abstain_rate": round(1.0 - r_fso, 4),
        "auroc_in_vs_ood": _auc(p_in, p_ood),
        "auroc_in_vs_old": _auc(p_in, p_old),
        "auroc_in_vs_mayor": _auc(p_in, p_may),
        "auroc_in_vs_pure_r": _auc(p_in, p_r),
        "auroc_in_vs_fswap_pure_r": _auc(p_in, p_fsr),
        "auroc_in_vs_fswap_ood": _auc(p_in, p_fso),
    }


def _eval_cot_bus(
    model: Any,
    tok: Any,
    remapper: Optional[CoreBPERemapper],
    cart_a: Dict[str, Any],
    cart_b: Dict[str, Any],
    bench: Dict[str, Any],
) -> Dict[str, Any]:
    comp_a = bench["W_synth"]["A"]["comp_eval"]
    comp_b = bench["W_synth"]["B"]["comp_eval"]
    n_items = min(len(comp_a), len(comp_b))
    e2e_flip_hits = 0
    oracle_flip_hits = 0
    ret_hits_a = 0
    ret_hits_b = 0
    for item_a, item_b in zip(comp_a[:n_items], comp_b[:n_items]):
        ent = item_a.entities[0]
        rel = "league" if "coin" in item_a.prompt.lower() else "banner"
        gold_a = item_a.metadata.get("needed_fact", "=").split("=")[-1]
        gold_b = item_b.metadata.get("needed_fact", "=").split("=")[-1]
        atomic_q = wrap_qa(f"Which league is {ent} in?" if rel == "league" else f"What is the banner color of {ent}?")
        with mount_qwen4_cartridge(model, cart_a, scale=1.0):
            raw_a = _greedy_short(model, tok, remapper, atomic_q, max_new=6)
            fact_a = raw_a.split()[0].strip(".,;:") if raw_a else ""
        with mount_qwen4_cartridge(model, cart_b, scale=1.0):
            raw_b = _greedy_short(model, tok, remapper, atomic_q, max_new=6)
            fact_b = raw_b.split()[0].strip(".,;:") if raw_b else ""
        if fact_a.lower() == gold_a.lower():
            ret_hits_a += 1
        if fact_b.lower() == gold_b.lower():
            ret_hits_b += 1

        # Strict end-to-end Pass 2 (no gold fallback!)
        if fact_a and fact_b:
            bp_a = build_cot_bus_prompt(ent, rel, fact_a)
            bp_b = build_cot_bus_prompt(ent, rel, fact_b)
            sa = _score_choices_ll_batched(model, tok, remapper, bp_a, (item_a.target, item_b.target))
            sb = _score_choices_ll_batched(model, tok, remapper, bp_b, (item_a.target, item_b.target))
            if int(np.argmax(sa)) == 0 and int(np.argmax(sb)) == 1:
                e2e_flip_hits += 1

        # Bare core rule application given gold intermediate fact
        op_a = build_cot_bus_prompt(ent, rel, gold_a)
        op_b = build_cot_bus_prompt(ent, rel, gold_b)
        osa = _score_choices_ll_batched(model, tok, remapper, op_a, (item_a.target, item_b.target))
        osb = _score_choices_ll_batched(model, tok, remapper, op_b, (item_a.target, item_b.target))
        if int(np.argmax(osa)) == 0 and int(np.argmax(osb)) == 1:
            oracle_flip_hits += 1

    return {
        "n_items": n_items,
        "pass1_retrieval_acc_a": round(ret_hits_a / max(1, n_items), 4),
        "pass1_retrieval_acc_b": round(ret_hits_b / max(1, n_items), 4),
        "cot_bus_mcq_flip_rate": round(e2e_flip_hits / max(1, n_items), 4),
        "bare_core_oracle_rule_flip_rate": round(oracle_flip_hits / max(1, n_items), 4),
    }


def _load_or_compile_cartridge(
    cache_dir: Optional[Path],
    model: Any,
    tok: Any,
    remapper: Optional[CoreBPERemapper],
    facts: Sequence[AtomicFact],
    *,
    layers: Sequence[int],
    anchor_texts: Sequence[str],
    null_anchor_texts: Sequence[str],
    name: str,
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Dict[str, Any]:
    cache_path = None
    ckpt_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{name}_r{rank}_l{'_'.join(str(x) for x in layers)}"
        cache_path = cache_dir / f"{stem}.pt"
        ckpt_path = cache_dir / f"{stem}_ckpt.pt"
        if cache_path.exists():
            print(f"  [{name}] Loaded cached cartridge from {cache_path}", flush=True)
            return torch.load(cache_path, map_location="cpu", weights_only=False)
    cart = compile_qwen4_cartridge(
        model, tok, remapper, facts, layers=layers, anchor_texts=anchor_texts,
        null_anchor_texts=null_anchor_texts, name=name, rank=rank, epochs=epochs,
        batch_size=batch_size, lr=lr, seed=seed, ckpt_path=ckpt_path,
    )
    if cache_path is not None:
        tmp_out = cache_path.with_suffix(".pt.tmp")
        torch.save(cart, tmp_out)
        tmp_out.replace(cache_path)
        if ckpt_path is not None and ckpt_path.exists():
            ckpt_path.unlink()
        print(f"  [{name}] Saved cartridge cache to {cache_path}", flush=True)
    return cart


def _eval_dynamic_toggle(
    model: Any,
    tok: Any,
    remapper: Optional[CoreBPERemapper],
    facts_a: Sequence[AtomicFact],
    *,
    layers: Sequence[int],
    kl_anchors: Sequence[str],
    null_anchors: Sequence[str],
    rank: int,
    epochs: int,
    batch_size: int,
    lr: float,
    snap: Dict[int, torch.Tensor],
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Bare -> DB_part1 -> DB_part2 -> Bare coverage toggle."""
    ents = sorted({f.entity for f in facts_a})
    half = len(ents) // 2
    ents1 = set(ents[:half])
    ents2 = set(ents[half:])
    db1 = [f for f in facts_a if f.entity in ents1]
    db2 = [f for f in facts_a if f.entity in ents2]

    cart1 = _load_or_compile_cartridge(
        cache_dir, model, tok, remapper, db1, layers=layers, anchor_texts=kl_anchors, null_anchor_texts=null_anchors,
        name="db_part1", rank=rank, epochs=epochs, batch_size=batch_size, lr=lr, seed=17,
    )
    cart2 = _load_or_compile_cartridge(
        cache_dir, model, tok, remapper, db2, layers=layers, anchor_texts=kl_anchors, null_anchor_texts=null_anchors,
        name="db_part2", rank=rank, epochs=epochs, batch_size=batch_size, lr=lr, seed=23,
    )

    bare0_1 = _eval_atomic_facts(model, tok, remapper, db1)
    bare0_2 = _eval_atomic_facts(model, tok, remapper, db2)
    with mount_qwen4_cartridge(model, cart1, scale=1.0):
        m1_on_db1 = _eval_atomic_facts(model, tok, remapper, db1)
        m1_on_db2 = _eval_atomic_facts(model, tok, remapper, db2)
    diff1 = _max_restore_diff(model, snap)
    with mount_qwen4_cartridge(model, cart2, scale=1.0):
        m2_on_db1 = _eval_atomic_facts(model, tok, remapper, db1)
        m2_on_db2 = _eval_atomic_facts(model, tok, remapper, db2)
    diff2 = _max_restore_diff(model, snap)
    with mount_qwen4_cartridge(model, cart1, scale=0.0):
        bare_end_1 = _eval_atomic_facts(model, tok, remapper, db1)
        bare_end_2 = _eval_atomic_facts(model, tok, remapper, db2)
    return {
        "n_db1_facts": len(db1),
        "n_db2_facts": len(db2),
        "bare_start": {"db1": bare0_1, "db2": bare0_2},
        "db1_mounted": {"db1": m1_on_db1, "db2": m1_on_db2, "max_restore_diff": diff1, "compile_s": cart1["compile_s"]},
        "db2_mounted": {"db1": m2_on_db1, "db2": m2_on_db2, "max_restore_diff": diff2, "compile_s": cart2["compile_s"]},
        "bare_end_scale0": {"db1": bare_end_1, "db2": bare_end_2},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cale-dir", type=Path, default=DEFAULT_CALE_DIR)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CORE_CKPT)
    ap.add_argument("--tok-dir", type=Path, default=DEFAULT_TOK_DIR)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--dtype", type=str, choices=["bf16", "fp16"], default="fp16")
    ap.add_argument("--layers", type=str, default="6,7,8,9,10,11,12")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--cache-dir", type=Path, default=Path("/mnt/storage/tadej/reasoning-core-cache/tmp/exp09_carts"))
    ap.add_argument("--run-dynamic-toggle", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    t_start = time.time()
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    if str(args.device).startswith("cuda"):
        g_info = enforce_gpu_memory_guardrail(args.device, min_free_gb=7.5)
        print(
            f"[GPU Guardrail] {args.device} (pci={g_info.get('pci_bus_id')}, "
            f"display={g_info.get('is_display_gpu')}): free={g_info.get('free_gb')}GB, "
            f"reserve={g_info.get('reserve_gb')}GB, cap={g_info.get('vram_fraction_cap')} "
            f"(applied={g_info.get('cap_applied')})",
            flush=True,
        )
    print(f"[exp09] Loading Qwen4-3B core from {args.ckpt} on {args.device} ({args.dtype})...", flush=True)
    model, tok, remapper, man = _load_qwen4_runtime(args.cale_dir, args.ckpt, args.tok_dir, args.device, args.dtype)
    print(
        f"[exp09] Loaded in {time.time() - t_start:.2f}s | params={man['total_real_bf16_params']:,} "
        f"| v_sub={man.get('v_sub')} | mem={torch.cuda.memory_allocated() / 1e9:.2f}GB",
        flush=True,
    )

    bench = build_all_benchmarks()
    facts_a = bench["W_synth"]["A"]["facts"]
    facts_b = bench["W_synth"]["B"]["facts"]
    prose_texts = [it if isinstance(it, str) else it.prompt for it in bench["L_eval"][:12]]
    kl_anchors = [it.prompt for it in bench["R_cal"][:8]] + [
        it if isinstance(it, str) else it.prompt for it in bench["L_cal"][:8]
    ]
    ents_a = sorted({f.entity for f in facts_a})
    nonce_cal = [it.prompt if hasattr(it, "prompt") else str(it) for it in bench["F_nonce_cal"][:8]]
    null_anchors = list(build_known_ent_cal_neg_anchors(ents_a)) + nonce_cal

    # 1. Baseline bare Reasoning Core audit
    snap = _snapshot_shared_down(model, layers)
    print("[exp09] Step 1: Bare Reasoning Core baseline audit...", flush=True)
    base_ppl = _eval_ppl(model, tok, remapper, prose_texts)
    base_old_world_acc = _eval_old_world(model, tok, remapper, bench["F_eval"][:24])
    base_world_a = _eval_atomic_facts(model, tok, remapper, facts_a)
    base_world_b = _eval_atomic_facts(model, tok, remapper, facts_b)
    print(
        f"  bare_ppl={base_ppl:.4f} old_world_mcq={base_old_world_acc} "
        f"world_a={base_world_a} world_b={base_world_b}",
        flush=True,
    )

    # 2. Compile World-A & World-B reversible CCB cartridges
    print("[exp09] Step 2: Compiling World-A & World-B cartridges...", flush=True)
    cart_a = _load_or_compile_cartridge(
        args.cache_dir, model, tok, remapper, facts_a, layers=layers, anchor_texts=kl_anchors,
        null_anchor_texts=null_anchors, name="world_a", rank=args.rank, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=7,
    )
    cart_b = _load_or_compile_cartridge(
        args.cache_dir, model, tok, remapper, facts_b, layers=layers, anchor_texts=kl_anchors,
        null_anchor_texts=null_anchors, name="world_b", rank=args.rank, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=11,
    )

    # 3. Evaluate atomic recall, fluency, and exact detach restoration
    print("[exp09] Step 3: Evaluating mounted World-A & World-B...", flush=True)
    with mount_qwen4_cartridge(model, cart_a, scale=1.0):
        mounted_a = _eval_atomic_facts(model, tok, remapper, facts_a)
        mounted_ppl_a = _eval_ppl(model, tok, remapper, prose_texts)
    restore_diff_a = _max_restore_diff(model, snap)

    with mount_qwen4_cartridge(model, cart_b, scale=1.0):
        mounted_b = _eval_atomic_facts(model, tok, remapper, facts_b)
        mounted_ppl_b = _eval_ppl(model, tok, remapper, prose_texts)
    restore_diff_b = _max_restore_diff(model, snap)

    print(
        f"  World-A: {mounted_a} ppl_ratio={mounted_ppl_a / max(1e-6, base_ppl):.4f} diff={restore_diff_a}\n"
        f"  World-B: {mounted_b} ppl_ratio={mounted_ppl_b / max(1e-6, base_ppl):.4f} diff={restore_diff_b}",
        flush=True,
    )

    # 4. Evaluate 2-pass CoT-BUS multi-hop flip (World-A <-> World-B)
    print("[exp09] Step 4: Evaluating 2-pass CoT-BUS flip...", flush=True)
    cot_bus = _eval_cot_bus(model, tok, remapper, cart_a, cart_b, bench)
    print(f"  CoT-BUS: {cot_bus}", flush=True)

    # 5. Evaluate 6-pool Provenance Firewall on World-A
    print("[exp09] Step 5: Evaluating 6-pool Provenance Firewall...", flush=True)
    firewall = _eval_firewall_pools(model, tok, remapper, cart_a, bench, facts_a)
    print(f"  Firewall: {firewall}", flush=True)

    report: Dict[str, Any] = {
        "experiment": "exp09_qwen4_3b_reasoning_core_cartridge",
        "attribution": ATTRIBUTION,
        "runtime": {
            "device": args.device,
            "dtype": args.dtype,
            "trainable_dtype": "float32",
            "core_bpe_remapper_enabled": remapper is not None,
            "v_sub": man.get("v_sub"),
            "peak_cuda_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
        },
        "checkpoint_manifest_summary": {
            "total_real_bf16_params": int(man["total_real_bf16_params"]),
            "num_layers": int(man["text_config"]["num_hidden_layers"]),
            "hidden_size": int(man["text_config"]["hidden_size"]),
            "shared_expert_intermediate_size": int(man["text_config"]["shared_expert_intermediate_size"]),
            "ple_enabled": bool(man.get("ple_enabled", False)),
            "quantization": str(man.get("quantization", "none_pure_bf16")),
        },
        "cartridge_config": {
            "layers": layers,
            "target_module": "mlp.shared_expert.down_proj",
            "rank": args.rank,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "n_params_lowrank": cart_a["n_params_lowrank"],
            "lowrank_fp16_kb": cart_a["lowrank_fp16_kb"],
        },
        "baseline_bare_core": {
            "prose_ppl": round(base_ppl, 4),
            "old_world_mcq_acc": base_old_world_acc,
            "world_a_bare": base_world_a,
            "world_b_bare": base_world_b,
        },
        "world_a_mounted": {
            **mounted_a,
            "ppl": round(mounted_ppl_a, 4),
            "ppl_ratio": round(mounted_ppl_a / max(1e-6, base_ppl), 4),
            "max_restore_diff": restore_diff_a,
            "compile_s": cart_a["compile_s"],
            "final_loss": cart_a["final_loss"],
            "final_ce": cart_a.get("final_ce"),
            "final_kl": cart_a.get("final_kl"),
            "final_neg": cart_a.get("final_neg"),
        },
        "world_b_mounted": {
            **mounted_b,
            "ppl": round(mounted_ppl_b, 4),
            "ppl_ratio": round(mounted_ppl_b / max(1e-6, base_ppl), 4),
            "max_restore_diff": restore_diff_b,
            "compile_s": cart_b["compile_s"],
            "final_loss": cart_b["final_loss"],
            "final_ce": cart_b.get("final_ce"),
            "final_kl": cart_b.get("final_kl"),
            "final_neg": cart_b.get("final_neg"),
        },
        "cot_bus": cot_bus,
        "provenance_firewall": firewall,
        "elapsed_s": round(time.time() - t_start, 2),
    }
    # Persist intermediate complete Steps 1-5 report immediately before Step 6
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[exp09] Saved Steps 1-5 report to {args.out}", flush=True)

    # 6. Optional dynamic coverage toggle (Bare -> DB1 -> DB2 -> Bare)
    if args.run_dynamic_toggle:
        print("[exp09] Step 6: Running dynamic Bare -> DB1 -> DB2 -> Bare toggle...", flush=True)
        dynamic_toggle = _eval_dynamic_toggle(
            model, tok, remapper, facts_a, layers=layers, kl_anchors=kl_anchors,
            null_anchors=null_anchors, rank=args.rank, epochs=args.epochs,
            batch_size=args.batch_size, lr=args.lr, snap=snap, cache_dir=args.cache_dir,
        )
        print(f"  Dynamic toggle: {dynamic_toggle}", flush=True)
        report["dynamic_toggle"] = dynamic_toggle
        report["elapsed_s"] = round(time.time() - t_start, 2)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
