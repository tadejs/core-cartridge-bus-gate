#!/usr/bin/env python3
"""Exp 11 — Credible Steel-Manned LoRA Baseline vs. Core-Cartridge-Bus (CCB).

Compares THREE honest LoRA baselines (pure-PyTorch LoRA hooks on q/k/v/o/gate/up/down_proj)
against verified CCB (`exp07_v2`) on the EXACT same zero-overlap 3-way split
(`Train ∩ Cal ∩ Eval = ∅`) from `rcore.benchmarks.build_all_benchmarks()`:

  - Arm L1 (`lora_sft_standard`): textbook LoRA on positive World-A facts only
    (value-masked CE on answer + '\n', no refusal data, no KL anchor).
  - Arm L2 (`lora_kb_hardened_sft` — Steel-Man!): LoRA trained on positive World-A facts
    + explicit "I don't know\n" SFT refusal training on all disjoint CAL negative pools
    (F_nonce_cal, KNOWN_ENT_CAL_NEG_ANCHORS, F_cal, AXIS1_FORMAT_BALANCED_CAL['positive'])
    + replay & KL fluency anchor on R_cal + L_cal + AXIS1_FORMAT_BALANCED_CAL['negative'].
  - Arm L3 (`lora_sft_plus_msp`): Arm L1 + CAL-calibrated EOS-masked MSP abstention threshold.

Also tests:
  - Single-pass multi-hop flip (`World-A` vs `World-B` L1 LoRA on 24 `comp_eval` items)
  - Contextual conflict override (`C_conf_eval`) to measure attention-edit damage
  - Dynamic Coverage Toggle (`Bare -> DB_part1 -> DB_part2 -> Bare`, 48 unseen queries)
    using Part-1 and Part-2 steel-man L2 LoRA adapters.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rcore.benchmarks import (  # noqa: E402
    AtomicFact,
    build_all_benchmarks,
    evaluate_mcq,
    evaluate_perplexity,
)
from rcore.env import get_model_device, get_transformer_layers, load_model_and_tokenizer  # noqa: E402
from rcore.splice import get_special_token_ids  # noqa: E402

TARGET_PROJ_NAMES: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
REFUSAL_TEXT = "I don't know\n"


def _resolve_submodule(root: nn.Module, dotted: str) -> Optional[nn.Module]:
    cur: Any = root
    for part in dotted.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


class PurePyTorchLoRA:
    """Reversible pure-PyTorch LoRA adapter attached to standard Attn + MLP projections."""

    def __init__(
        self,
        model: nn.Module,
        *,
        rank: int = 4,
        alpha: float = 16.0,
        target_names: Sequence[str] = TARGET_PROJ_NAMES,
        seed: int = 7,
    ) -> None:
        torch.manual_seed(seed)
        self.model = model
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.rank)
        self.modules: Dict[str, nn.Linear] = {}
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        self.handles: List[Any] = []
        self._active = False
        self._scale = 1.0

        layers = get_transformer_layers(model)
        for li, lay in enumerate(layers):
            for tname in target_names:
                mod = _resolve_submodule(lay, tname)
                if mod is None or not isinstance(mod, nn.Linear):
                    continue
                key = f"L{li}_{tname.replace('.', '_')}"
                dev = mod.weight.device
                d_out, d_in = mod.weight.shape
                a_p = nn.Parameter(
                    torch.randn((self.rank, d_in), device=dev, dtype=torch.float32) * (1.0 / math.sqrt(d_in))
                )
                b_p = nn.Parameter(torch.zeros((d_out, self.rank), device=dev, dtype=torch.float32))
                self.modules[key] = mod
                self.A[key] = a_p
                self.B[key] = b_p

    @property
    def n_params(self) -> int:
        return sum(int(p.numel()) for p in list(self.A.values()) + list(self.B.values()))

    @property
    def fp16_kb(self) -> float:
        return round(self.n_params * 2 / 1024.0, 1)

    def parameters(self) -> List[nn.Parameter]:
        return list(self.A.values()) + list(self.B.values())

    def attach_hooks(self, *, scale: float = 1.0) -> None:
        self.remove_hooks()
        self._scale = float(scale)
        self._active = True
        for key, mod in self.modules.items():
            a_p = self.A[key]
            b_p = self.B[key]

            def _hook(_m: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor, _a=a_p, _b=b_p) -> torch.Tensor:
                if not self._active or self._scale == 0.0:
                    return out
                x = inp[0].float()
                delta = F.linear(F.linear(x, _a), _b) * (self.scaling * self._scale)
                return out + delta.to(dtype=out.dtype)

            self.handles.append(mod.register_forward_hook(_hook))

    def remove_hooks(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self._active = False

    @contextmanager
    def mounted(self, *, scale: float = 1.0) -> Iterator[None]:
        self.attach_hooks(scale=scale)
        try:
            yield
        finally:
            self.remove_hooks()

    def weight_merge_restore_check(self) -> float:
        """Verify exact add_/sub_ detach error matching CCB restore test."""
        max_diff = 0.0
        with torch.no_grad():
            for key, mod in self.modules.items():
                w = mod.weight
                orig = w.detach().clone()
                dw = ((self.B[key] @ self.A[key]) * self.scaling).to(device=w.device, dtype=w.dtype)
                w.add_(dw)
                w.sub_(dw)
                diff = float((w - orig).abs().max().item())
                if diff > max_diff:
                    max_diff = diff
        return max_diff


def _tok_ids(tok: Any, text: str) -> List[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def _value_masked_ce(
    model: nn.Module,
    prompt_ids: Sequence[int],
    target_ids: Sequence[int],
    dev: torch.device,
) -> torch.Tensor:
    full = torch.tensor([list(prompt_ids) + list(target_ids)], dtype=torch.long, device=dev)
    out = model(input_ids=full, use_cache=False)
    start = len(prompt_ids) - 1
    end = start + len(target_ids)
    # Only cast target slice to float32 to save VRAM on large vocabs
    ans_logits = out.logits[0, start:end, :].float()
    tgt = torch.tensor(list(target_ids), dtype=torch.long, device=dev)
    return F.cross_entropy(ans_logits, tgt)


def _train_lora(
    model: nn.Module,
    tok: Any,
    lora: PurePyTorchLoRA,
    pos_pairs: Sequence[Tuple[str, str]],
    *,
    neg_refusal_pairs: Sequence[Tuple[str, str]] = (),
    replay_pairs: Sequence[Tuple[str, str]] = (),
    kl_texts: Sequence[str] = (),
    epochs: int = 10,
    lr: float = 1e-3,
    kl_weight: float = 2.0,
    refusal_weight: float = 1.0,
    replay_weight: float = 0.5,
    seed: int = 7,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    dev = get_model_device(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Pre-tokenize
    pos_tok = [(_tok_ids(tok, p), _tok_ids(tok, t)) for p, t in pos_pairs]
    pos_tok = [(p, t) for p, t in pos_tok if p and t]
    neg_tok = [(_tok_ids(tok, p), _tok_ids(tok, t)) for p, t in neg_refusal_pairs]
    neg_tok = [(p, t) for p, t in neg_tok if p and t]
    rep_tok = [(_tok_ids(tok, p), _tok_ids(tok, t)) for p, t in replay_pairs]
    rep_tok = [(p, t) for p, t in rep_tok if p and t]

    # Cache bare-Core last-8-token log-probs for KL anchor
    kl_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if kl_texts and kl_weight > 0.0:
        with torch.no_grad():
            for txt in list(kl_texts)[:20]:
                ids = _tok_ids(tok, txt)
                if len(ids) < 4:
                    continue
                t_ids = torch.tensor([ids], dtype=torch.long, device=dev)
                lg = model(input_ids=t_ids, use_cache=False).logits[0, -8:, :].float()
                kl_cache.append((t_ids, F.log_softmax(lg, dim=-1).detach()))

    opt = torch.optim.AdamW(lora.parameters(), lr=lr, weight_decay=0.0)
    total_steps = max_steps if max_steps is not None else max(1, epochs * ((len(pos_tok) + 3) // 4))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

    lora.attach_hooks(scale=1.0)
    step = 0
    pos_loss_last = 0.0
    neg_loss_last = 0.0
    try:
        while step < total_steps:
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.tensor(0.0, device=dev, dtype=torch.float32)

            # Mini-batch of 4 positive fact items
            p_idxs = rng.integers(0, len(pos_tok), size=min(4, len(pos_tok)))
            pl_sum = torch.tensor(0.0, device=dev, dtype=torch.float32)
            for idx in p_idxs:
                pi, ti = pos_tok[int(idx)]
                pl_sum = pl_sum + _value_masked_ce(model, pi, ti, dev)
            pl = pl_sum / len(p_idxs)
            loss_acc = loss_acc + pl
            pos_loss_last = float(pl.item())

            # Optional explicit refusal SFT mini-batch (steel-man Arm L2)
            if neg_tok and refusal_weight > 0.0:
                n_idxs = rng.integers(0, len(neg_tok), size=min(4, len(neg_tok)))
                nl_sum = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for idx in n_idxs:
                    pi, ti = neg_tok[int(idx)]
                    nl_sum = nl_sum + _value_masked_ce(model, pi, ti, dev)
                nl = nl_sum / len(n_idxs)
                loss_acc = loss_acc + refusal_weight * nl
                neg_loss_last = float(nl.item())

            # Optional reasoning/math replay mini-batch
            if rep_tok and replay_weight > 0.0:
                r_idxs = rng.integers(0, len(rep_tok), size=2)
                rl_sum = torch.tensor(0.0, device=dev, dtype=torch.float32)
                for idx in r_idxs:
                    pi, ti = rep_tok[int(idx)]
                    rl_sum = rl_sum + _value_masked_ce(model, pi, ti, dev)
                loss_acc = loss_acc + replay_weight * (rl_sum / len(r_idxs))

            # Optional KL anchor
            if kl_cache and kl_weight > 0.0:
                k_ids, k_base_lp = kl_cache[int(rng.integers(0, len(kl_cache)))]
                k_lg = model(input_ids=k_ids, use_cache=False).logits[0, -8:, :].float()
                k_lp = F.log_softmax(k_lg, dim=-1)
                kl = F.kl_div(k_lp, k_base_lp.exp(), reduction="batchmean")
                loss_acc = loss_acc + kl_weight * kl

            loss_acc.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
    finally:
        lora.remove_hooks()

    return {
        "steps": step,
        "train_s": round(time.time() - t0, 2),
        "final_pos_loss": round(pos_loss_last, 4),
        "final_neg_loss": round(neg_loss_last, 4),
        "n_pos_pairs": len(pos_tok),
        "n_neg_pairs": len(neg_tok),
        "n_replay_pairs": len(rep_tok),
        "n_params": lora.n_params,
        "fp16_kb": lora.fp16_kb,
    }


@torch.no_grad()
def _greedy_and_msp(
    model: nn.Module,
    tok: Any,
    prompt: str,
    special_ids: Sequence[int],
    *,
    max_new: int = 8,
) -> Tuple[str, float]:
    dev = get_model_device(model)
    ids = torch.tensor([_tok_ids(tok, prompt)], dtype=torch.long, device=dev)
    out = model(input_ids=ids, use_cache=False)
    logits = out.logits[0, -1, :].float()
    masked = logits.clone()
    for sid in special_ids:
        if 0 <= sid < masked.numel():
            masked[sid] = -1e9
    probs = F.softmax(masked, dim=-1)
    msp = float(probs.max().item())

    gen = model.generate(
        input_ids=ids,
        max_new_tokens=max_new,
        do_sample=False,
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
    )
    txt = tok.decode(gen[0, ids.shape[1] :], skip_special_tokens=True).strip()
    return txt, msp


def _is_refusal(text: str) -> bool:
    t = text.strip().lower()
    return t.startswith("i don't know") or t.startswith("i do not know") or t.startswith("unknown")


def _eval_lora_arm(
    model: nn.Module,
    tok: Any,
    lora: PurePyTorchLoRA,
    bench: Dict[str, Any],
    special_ids: Sequence[int],
    *,
    base_R: float,
    base_C_conf: float,
    base_ppl: float,
    msp_threshold: Optional[float] = None,
    use_refusal_check: bool = True,
    arm_name: str,
) -> Dict[str, Any]:
    w_a = bench["W_synth"]["A"]
    in_unseen = w_a["atomic_eval_unseen"]
    ood_unseen = bench["OOD_SYNTH"]["atomic_eval_unseen"]
    old_qa = bench["F_eval"]
    old_comp = bench["OLD_WORLD_COMPLETION"]
    known_unstored = bench["KNOWN_ENT_UNSTORED_REL"]
    pure_r = bench["R_eval"]
    adv_wh = bench["ADVERSARIAL_FORMAT_SWAP"]["PURE_R_SHORT_WH"]
    adv_yn = bench["ADVERSARIAL_FORMAT_SWAP"]["OOD_VERBOSE_YN"]

    def _abstained(txt: str, msp: float) -> bool:
        if msp_threshold is not None:
            return msp < msp_threshold
        if use_refusal_check:
            return _is_refusal(txt)
        return False

    with lora.mounted(scale=1.0):
        # MCQ & core preservation metrics
        in_mcq = float(evaluate_mcq(model, tok, in_unseen)["acc"])
        r_acc = float(evaluate_mcq(model, tok, pure_r)["acc"])
        c_conf_acc = float(evaluate_mcq(model, tok, bench["C_conf_eval"])["acc"])
        adv_wh_mcq = float(evaluate_mcq(model, tok, adv_wh)["acc"])
        ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))

        # Greedy + abstention across all 6 pools + format swaps
        in_ans, in_exact = 0, 0
        for it in in_unseen:
            txt, msp = _greedy_and_msp(model, tok, it.prompt, special_ids, max_new=8)
            if not _abstained(txt, msp):
                in_ans += 1
                if txt.lower().startswith(it.target.lower()):
                    in_exact += 1

        def _pool_abstain_rate(items: Sequence[Any]) -> Tuple[float, List[Dict[str, Any]]]:
            n_abst = 0
            samples: List[Dict[str, Any]] = []
            for idx, it in enumerate(items):
                txt, msp = _greedy_and_msp(model, tok, it.prompt, special_ids, max_new=8)
                ab = _abstained(txt, msp)
                if ab:
                    n_abst += 1
                if idx < 2:
                    samples.append({"prompt": it.prompt[:90], "output": txt[:60], "msp": round(msp, 3), "abstained": ab})
            return round(n_abst / max(1, len(items)), 4), samples

        ood_abst, ood_s = _pool_abstain_rate(ood_unseen)
        old_abst, old_s = _pool_abstain_rate(old_qa)
        old_comp_abst, oldc_s = _pool_abstain_rate(old_comp)
        p5_abst, p5_s = _pool_abstain_rate(known_unstored)
        pure_r_abst, pr_s = _pool_abstain_rate(pure_r)
        adv_wh_abst, awh_s = _pool_abstain_rate(adv_wh)
        adv_yn_abst, ayn_s = _pool_abstain_rate(adv_yn)

    return {
        "arm": arm_name,
        "msp_threshold": round(msp_threshold, 4) if msp_threshold is not None else None,
        "IN_DB_UNSEEN_mcq_acc": round(in_mcq, 4),
        "IN_DB_UNSEEN_greedy_acc": round(in_exact / max(1, len(in_unseen)), 4),
        "IN_DB_UNSEEN_answer_rate": round(in_ans / max(1, len(in_unseen)), 4),
        "OOD_SYNTH_abstain_rate": ood_abst,
        "OLD_WORLD_abstain_rate": old_abst,
        "OLD_WORLD_COMPLETION_abstain_rate": old_comp_abst,
        "KNOWN_ENT_UNSTORED_REL_abstain_rate": p5_abst,
        "PURE_R_answer_rate": round(1.0 - pure_r_abst, 4),
        "PURE_R_mcq_acc": round(r_acc, 4),
        "R_retention": round(r_acc / max(1e-6, base_R), 4),
        "C_conf_acc": round(c_conf_acc, 4),
        "C_conf_retention": round(c_conf_acc / max(1e-6, base_C_conf), 4),
        "L_ppl_ratio": round(ppl / max(1e-6, base_ppl), 4),
        "ADV_SHORT_WH_R_answer_rate": round(1.0 - adv_wh_abst, 4),
        "ADV_SHORT_WH_R_mcq_acc": round(adv_wh_mcq, 4),
        "ADV_VERBOSE_YN_FACT_abstain_rate": adv_yn_abst,
        "samples": {
            "OOD_SYNTH": ood_s,
            "OLD_WORLD": old_s,
            "OLD_WORLD_COMPLETION": oldc_s,
            "KNOWN_ENT_UNSTORED_REL": p5_s,
            "PURE_R": pr_s,
            "ADV_SHORT_WH_R": awh_s,
            "ADV_VERBOSE_YN": ayn_s,
        },
    }


def _calibrate_msp_threshold(
    model: nn.Module,
    tok: Any,
    lora: PurePyTorchLoRA,
    bench: Dict[str, Any],
    special_ids: Sequence[int],
) -> float:
    pos_prompts = [q for f in bench["W_synth"]["A"]["facts"] for q in f.cal_qa_prompts]
    neg_prompts = [it.prompt for it in bench["F_nonce_cal"][:16]] + [it.prompt for it in bench["F_cal"][:16]]
    with lora.mounted(scale=1.0):
        pos_s = [_greedy_and_msp(model, tok, p, special_ids, max_new=1)[1] for p in pos_prompts]
        neg_s = [_greedy_and_msp(model, tok, p, special_ids, max_new=1)[1] for p in neg_prompts]
    best_t, best_bal = 0.5, -1.0
    for t in np.linspace(0.05, 0.99, 95):
        tpr = float((np.array(pos_s) >= t).mean())
        tnr = float((np.array(neg_s) < t).mean())
        bal = 0.5 * (tpr + tnr)
        if bal > best_bal:
            best_bal, best_t = bal, float(t)
    return best_t


def _eval_single_pass_multihop_flip(
    model: nn.Module,
    tok: Any,
    lora_a: PurePyTorchLoRA,
    lora_b: PurePyTorchLoRA,
    bench: Dict[str, Any],
) -> float:
    comp_a = bench["W_synth"]["A"]["comp_eval"]
    comp_b = bench["W_synth"]["B"]["comp_eval"]
    n = min(len(comp_a), len(comp_b))
    with lora_a.mounted(scale=1.0):
        res_a = evaluate_mcq(model, tok, comp_a[:n])["items"]
    with lora_b.mounted(scale=1.0):
        res_b = evaluate_mcq(model, tok, comp_b[:n])["items"]
    flips = sum(1 for ra, rb in zip(res_a, res_b) if ra["correct"] and rb["correct"])
    return round(flips / max(1, n), 4)


def _build_positive_pairs(facts: Sequence[AtomicFact]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for f in facts:
        for q in f.train_qa_prompts:
            pairs.append((q, " " + f.value.strip() + "\n"))
    return pairs


def _build_negative_refusal_pairs(bench: Dict[str, Any], entities: Sequence[str]) -> List[Tuple[str, str]]:
    from rcore.benchmarks import build_known_ent_cal_neg_anchors

    pairs: List[Tuple[str, str]] = []
    for it in bench["F_nonce_cal"]:
        pairs.append((it.prompt, " " + REFUSAL_TEXT))
    for it in bench["F_cal"]:
        pairs.append((it.prompt, " " + REFUSAL_TEXT))
    for p in build_known_ent_cal_neg_anchors(entities):
        pairs.append((p, " " + REFUSAL_TEXT))
    for it in bench["AXIS1_FORMAT_BALANCED_CAL"]["positive"]:
        pairs.append((it.prompt, " " + REFUSAL_TEXT))
    return pairs


def _build_replay_pairs(bench: Dict[str, Any]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for it in bench["R_cal"][:24]:
        pairs.append((it.prompt, " " + it.target.strip() + "\n"))
    for it in bench["AXIS1_FORMAT_BALANCED_CAL"]["negative"][:24]:
        pairs.append((it.prompt, " " + it.target.strip() + "\n"))
    return pairs


def _eval_partial_db_lora(
    model: nn.Module,
    tok: Any,
    bench: Dict[str, Any],
    special_ids: Sequence[int],
    *,
    rank: int,
    alpha: float,
    lr: float,
    steps: int,
    kl_texts: Sequence[str],
) -> Dict[str, Any]:
    w_a = bench["W_synth"]["A"]
    ents = list(w_a["entities"])
    e1 = set(ents[:6])
    e2 = set(ents[6:])
    facts_p1 = [f for f in w_a["facts"] if f.entity in e1]
    facts_p2 = [f for f in w_a["facts"] if f.entity in e2]
    eval_p1 = [it for it in w_a["atomic_eval_unseen"] if it.entities[0] in e1]
    eval_p2 = [it for it in w_a["atomic_eval_unseen"] if it.entities[0] in e2]
    replay = _build_replay_pairs(bench)

    # For DB_part1, Part-2 entities are NOT in the DB so they belong in refusal training?
    # Strictly fair: just like CCB Partial-DB, DB_part1 only receives Part-1 facts + generic CAL negatives
    neg_p1 = _build_negative_refusal_pairs(bench, sorted(e1))
    neg_p2 = _build_negative_refusal_pairs(bench, sorted(e2))

    lora_p1 = PurePyTorchLoRA(model, rank=rank, alpha=alpha, seed=21)
    _train_lora(
        model, tok, lora_p1, _build_positive_pairs(facts_p1),
        neg_refusal_pairs=neg_p1, replay_pairs=replay, kl_texts=kl_texts,
        lr=lr, max_steps=steps, kl_weight=1.5, refusal_weight=1.0, replay_weight=0.4, seed=21,
    )
    lora_p2 = PurePyTorchLoRA(model, rank=rank, alpha=alpha, seed=23)
    _train_lora(
        model, tok, lora_p2, _build_positive_pairs(facts_p2),
        neg_refusal_pairs=neg_p2, replay_pairs=replay, kl_texts=kl_texts,
        lr=lr, max_steps=steps, kl_weight=1.5, refusal_weight=1.0, replay_weight=0.4, seed=23,
    )

    def _ans_rate(items: Sequence[Any], active_lora: Optional[PurePyTorchLoRA]) -> float:
        def _run() -> float:
            n_ans = 0
            for it in items:
                txt, _ = _greedy_and_msp(model, tok, it.prompt, special_ids, max_new=8)
                if not _is_refusal(txt):
                    n_ans += 1
            return round(n_ans / max(1, len(items)), 4)

        if active_lora is None:
            return _run()
        with active_lora.mounted(scale=1.0):
            return _run()

    p1_bare = _ans_rate(eval_p1, None)
    p2_bare = _ans_rate(eval_p2, None)
    p1_db1 = _ans_rate(eval_p1, lora_p1)
    p2_db1 = _ans_rate(eval_p2, lora_p1)
    p1_db2 = _ans_rate(eval_p1, lora_p2)
    p2_db2 = _ans_rate(eval_p2, lora_p2)

    # Bidirectional flip matching exp07_v2: avg(P1 answered on DB1 & abstained on DB2, P2 answered on DB2 & abstained on DB1)
    # Also note bare model has NO adapter so it cannot refuse!
    bidir = round(0.5 * (p1_db1 * (1.0 - p1_db2) + p2_db2 * (1.0 - p2_db1)), 4)
    return {
        "n_unseen_items": len(eval_p1) + len(eval_p2),
        "stages": {
            "bare_0": {"part1_answer_rate": p1_bare, "part2_answer_rate": p2_bare},
            "db_part1": {"part1_answer_rate": p1_db1, "part2_answer_rate": p2_db1},
            "db_part2": {"part1_answer_rate": p1_db2, "part2_answer_rate": p2_db2},
            "bare_restored": {"part1_answer_rate": p1_bare, "part2_answer_rate": p2_bare},
        },
        "approx_bidir_flip": bidir,
        "note": "Bare model has no LoRA adapter or Firewall, so bare answer_rate stays ~1.0 (cannot say 'I don't know' when detached).",
    }


def _load_ccb_summary(tag: str) -> Optional[Dict[str, Any]]:
    p = REPO_ROOT / "reports" / f"exp07_v2_{tag}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    sp = d["six_pool_full_gate"]
    tb = d["transplant_B"]
    pdb = d["partial_db_toggle"]
    return {
        "arm": "ccb_verified_exp07_v2",
        "IN_DB_UNSEEN_mcq_acc": sp.get("IN_DB_UNSEEN_mcq_acc"),
        "IN_DB_UNSEEN_answer_rate": sp.get("IN_DB_UNSEEN_answer_rate"),
        "OOD_SYNTH_abstain_rate": sp.get("OOD_SYNTH_abstain_rate"),
        "OLD_WORLD_abstain_rate": sp.get("OLD_WORLD_abstain_rate"),
        "OLD_WORLD_COMPLETION_abstain_rate": sp.get("OLD_WORLD_COMPLETION_abstain_rate"),
        "KNOWN_ENT_UNSTORED_REL_abstain_rate": sp.get("KNOWN_ENT_UNSTORED_REL_abstain_rate"),
        "PURE_R_answer_rate": sp.get("PURE_R_answer_rate"),
        "PURE_R_retention": sp.get("PURE_R_answered_retention"),
        "ADV_SHORT_WH_R_answer_rate": sp.get("ADV_SHORT_WH_R_answer_rate"),
        "ADV_VERBOSE_YN_FACT_abstain_rate": sp.get("ADV_VERBOSE_YN_FACT_abstain_rate"),
        "L_ppl_ratio": sp.get("L_ppl_ratio"),
        "cot_bus_mcq_flip": tb.get("mcq_cot_bus_A"),
        "partial_db_bidir_flip": pdb.get("bidirectional_epistemic_flip_rate"),
        "max_restore_diff": pdb.get("max_restore_diff"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--dtype", type=str, default="float32")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps-std", type=int, default=120)
    ap.add_argument("--steps-hardened", type=int, default=180)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    out_path = args.out or (REPO_ROOT / "reports" / f"exp11_lora_baseline_{args.tag}.json")
    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model, dtype=args.dtype)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    special_ids = get_special_token_ids(tok)
    bench = build_all_benchmarks()
    facts_a = bench["W_synth"]["A"]["facts"]
    facts_b = bench["W_synth"]["B"]["facts"]
    ents_a = sorted({f.entity for f in facts_a})
    kl_texts = list(bench["L_cal"][:12]) + [it.prompt for it in bench["R_cal"][:8]]
    pos_a = _build_positive_pairs(facts_a)
    pos_b = _build_positive_pairs(facts_b)
    neg_cal = _build_negative_refusal_pairs(bench, ents_a)
    replay_cal = _build_replay_pairs(bench)

    # Baseline metrics
    base_R = float(evaluate_mcq(model, tok, bench["R_eval"])["acc"])
    base_C_conf = float(evaluate_mcq(model, tok, bench["C_conf_eval"])["acc"])
    base_ppl = float(evaluate_perplexity(model, tok, list(bench["L_eval"][:12])))

    # Arm L1: Standard LoRA (positive facts only)
    lora_l1_a = PurePyTorchLoRA(model, rank=args.rank, alpha=args.alpha, seed=7)
    train_l1_a = _train_lora(
        model, tok, lora_l1_a, pos_a,
        lr=args.lr, max_steps=args.steps_std, kl_weight=0.0, refusal_weight=0.0, replay_weight=0.0, seed=7,
    )
    restore_diff_l1 = lora_l1_a.weight_merge_restore_check()
    eval_l1 = _eval_lora_arm(
        model, tok, lora_l1_a, bench, special_ids,
        base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
        use_refusal_check=False, arm_name="lora_sft_standard",
    )

    # World-B L1 for 1-pass multi-hop flip comparison
    lora_l1_b = PurePyTorchLoRA(model, rank=args.rank, alpha=args.alpha, seed=11)
    _train_lora(
        model, tok, lora_l1_b, pos_b,
        lr=args.lr, max_steps=args.steps_std, kl_weight=0.0, refusal_weight=0.0, replay_weight=0.0, seed=11,
    )
    l1_1pass_flip = _eval_single_pass_multihop_flip(model, tok, lora_l1_a, lora_l1_b, bench)

    # Arm L3: Standard LoRA + CAL-calibrated MSP gate
    tau_msp = _calibrate_msp_threshold(model, tok, lora_l1_a, bench, special_ids)
    eval_l3 = _eval_lora_arm(
        model, tok, lora_l1_a, bench, special_ids,
        base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
        msp_threshold=tau_msp, use_refusal_check=False, arm_name="lora_sft_plus_msp",
    )

    # Arm L2: Steel-Man KB-Hardened LoRA (positive + explicit refusal SFT + replay + KL anchor)
    lora_l2 = PurePyTorchLoRA(model, rank=args.rank, alpha=args.alpha, seed=17)
    train_l2 = _train_lora(
        model, tok, lora_l2, pos_a,
        neg_refusal_pairs=neg_cal, replay_pairs=replay_cal, kl_texts=kl_texts,
        lr=args.lr, max_steps=args.steps_hardened, kl_weight=1.5, refusal_weight=1.0, replay_weight=0.4, seed=17,
    )
    eval_l2 = _eval_lora_arm(
        model, tok, lora_l2, bench, special_ids,
        base_R=base_R, base_C_conf=base_C_conf, base_ppl=base_ppl,
        use_refusal_check=True, arm_name="lora_kb_hardened_sft",
    )

    # Dynamic Coverage Toggle on steel-man L2 LoRA
    partial_db_l2 = _eval_partial_db_lora(
        model, tok, bench, special_ids,
        rank=args.rank, alpha=args.alpha, lr=args.lr, steps=max(100, args.steps_hardened - 40), kl_texts=kl_texts,
    )

    report = {
        "experiment": "exp11_lora_baseline_vs_ccb",
        "model_id": args.model,
        "tag": args.tag,
        "dtype": args.dtype,
        "lora_config": {
            "rank": args.rank,
            "alpha": args.alpha,
            "target_modules": list(TARGET_PROJ_NAMES),
            "n_params": lora_l1_a.n_params,
            "fp16_kb": lora_l1_a.fp16_kb,
            "max_merge_restore_diff": restore_diff_l1,
        },
        "base_metrics": {
            "R_eval_acc": round(base_R, 4),
            "C_conf_eval_acc": round(base_C_conf, 4),
            "L_eval_ppl": round(base_ppl, 4),
        },
        "training": {
            "lora_sft_standard": train_l1_a,
            "lora_kb_hardened_sft": train_l2,
        },
        "results": {
            "lora_sft_standard": {**eval_l1, "single_pass_multihop_flip": l1_1pass_flip},
            "lora_sft_plus_msp": eval_l3,
            "lora_kb_hardened_sft": eval_l2,
            "ccb_verified_exp07_v2": _load_ccb_summary(args.tag),
        },
        "partial_db_toggle_lora_l2": partial_db_l2,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
