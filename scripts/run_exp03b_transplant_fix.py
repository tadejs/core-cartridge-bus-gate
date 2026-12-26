#!/usr/bin/env python3
"""Experiment 03b: Focused Diagnosis & Fix for Transplant Test B + Mode Steering.

Diagnoses why Exp03's initial T1/T2 failed on Qwen2.5-0.5B-Instruct:
  - T1 (kv_ridge) was too weak (v/9 * 0.5 at last token, not subject-entity token).
  - T2 (mlp_db) had no KL anchor, lr=6e-3 across 9 layers, and trained on full
    template tokens -> pplx=1484x and unigram World-A bias!

Tests three targeted fixes on the EXACT same frozen M_core (F2 l2_b1.2 kr=0.85):
  1. T1b (Subject-Token MEMIT/KV-Ridge, zero-SGD):
       - Keys captured at the SUBJECT ENTITY token (not trailing 'is'!).
       - Dual-layer band comparison: L_mid=[4..8] vs L_late=[14..18].
       - Proper delta scale sweep (scale in {0.8, 1.5}).
  2. T2b (Value-Only Masked + KL-Anchored Low-Rank MLP DB Cartridge):
       - Loss masked STRICTLY to the atomic value token(s) (zero syntax/unigram overfitting!).
       - Strong KL anchor preserving M_core logits on L_cal + R_cal (pplx stays ~1.0–1.5x!).
       - Compares L_mid=[4..8] vs L_late=[14..18] (testing where new facts bind for 0-shot composition!).
       - Strictly ZERO reasoning rules or multi-hop queries in DB training!
  3. T2c (Negative Control): Attach best winning cartridge to Attn-ablated Core!
  4. Mode Steering small-alpha sweep: [-0.12, -0.06, 0.0, +0.06, +0.12] on C_conf (logprob + greedy).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.benchmarks import (
    build_all_benchmarks,
    evaluate_hotswap,
    evaluate_mcq,
    evaluate_perplexity,
    generate_greedy,
    score_choices_logprob,
)
from rcore.env import REPORTS_DIR, get_model_dims, get_transformer_layers, load_model_and_tokenizer
from rcore.hooks import ActivationCache, add_residual_steering, compute_down_pullback_gram, scale_sublayers
from rcore.operators import (
    DBCartridge,
    carve_core,
    combine_profiles,
    compute_mode_steering_vectors,
    restore_mlp_down_weights,
    score_channels,
    snapshot_mlp_down_weights,
    transplant_db,
)


def _find_entity_last_pos(tokenizer: Any, ids: List[int], entity: str) -> int:
    """Locate the final token index of `entity` inside tokenized `ids`."""
    for cand in (f" {entity}", entity):
        e_ids = tokenizer.encode(cand, add_special_tokens=False)
        if not e_ids:
            continue
        m = len(e_ids)
        for i in range(len(ids) - m + 1):
            if ids[i : i + m] == e_ids:
                return i + m - 1
    # Fallback: search decoded tokens
    for i, tid in enumerate(ids):
        if entity.lower()[:4] in tokenizer.decode([tid]).lower():
            return i
    return max(0, len(ids) - 2)


def build_memit_subject_db(
    model: Any,
    tokenizer: Any,
    atomic_facts: Sequence[Any],
    db_layers: Sequence[int],
    *,
    name: str,
    lam: float = 0.5,
    v_steps: int = 22,
    v_lr: float = 0.25,
    core_acts: Dict[int, np.ndarray] | None = None,
    lam_core: float = 1.0,
) -> DBCartridge:
    """Zero-SGD subject-token MEMIT-style ridge write across `db_layers`."""
    layers_sorted = sorted(db_layers)
    last_l = layers_sorted[-1]
    all_layers = get_transformer_layers(model)
    d = model.config.hidden_size

    # Use 24 atomic facts (12 entities x 2 relations), optimizing v_e on the canonical relation prompt
    keys_by_l: Dict[int, List[torch.Tensor]] = {li: [] for li in layers_sorted}
    vals: List[torch.Tensor] = []

    for fact in atomic_facts:
        # Use a clean atomic prompt ("The league of Varia is" / "The banner color of Varia is")
        if fact.relation == "league":
            prefix = f"The league of {fact.entity} is"
            q_alt = f"Records list {fact.entity} under the"
        else:
            prefix = f"The banner color of {fact.entity} is"
            q_alt = f"{fact.entity} flies a"

        p_ids = tokenizer.encode(prefix, add_special_tokens=True)
        ent_pos = _find_entity_last_pos(tokenizer, p_ids, fact.entity)
        v_ids = tokenizer.encode(" " + fact.value, add_special_tokens=False)
        if not v_ids:
            continue
        tgt_tok = v_ids[0]
        ids_t = torch.tensor([p_ids], dtype=torch.long)

        # Capture MLP activation at SUBJECT ENTITY token across db_layers
        cache = ActivationCache(model, layers=layers_sorted, capture_mlp_act=True, token_slice="all")
        with cache:
            _ = model(input_ids=ids_t)
        for li in layers_sorted:
            keys_by_l[li].append(cache.data["mlp_act"][li][0, ent_pos, :].detach().float())

        # Optimize target delta v added at SUBJECT ENTITY token after last_l (so attention routes it!)
        delta_v = torch.zeros((d,), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([delta_v], lr=v_lr)
        alt_ids = tokenizer.encode(q_alt, add_special_tokens=True)
        alt_pos = _find_entity_last_pos(tokenizer, alt_ids, fact.entity)
        alt_t = torch.tensor([alt_ids], dtype=torch.long)

        for _ in range(v_steps):
            opt.zero_grad()

            def _inj_main(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                h2[0, ent_pos, :] = h2[0, ent_pos, :] + delta_v.to(h2.dtype)
                return (h2,) + out[1:] if isinstance(out, tuple) else h2

            def _inj_alt(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                h2[0, alt_pos, :] = h2[0, alt_pos, :] + delta_v.to(h2.dtype)
                return (h2,) + out[1:] if isinstance(out, tuple) else h2

            h1 = all_layers[last_l].register_forward_hook(_inj_main)
            l1 = F.cross_entropy(model(input_ids=ids_t).logits[0, -1:, :].float(), torch.tensor([tgt_tok]))
            h1.remove()
            h2 = all_layers[last_l].register_forward_hook(_inj_alt)
            l2 = F.cross_entropy(model(input_ids=alt_t).logits[0, -1:, :].float(), torch.tensor([tgt_tok]))
            h2.remove()
            loss = 0.5 * (l1 + l2) + 0.01 * (delta_v ** 2).sum()
            loss.backward()
            opt.step()

        vals.append(delta_v.detach())

    V = torch.stack(vals, dim=1)  # (d, N)
    n_l = len(layers_sorted)
    deltas: Dict[int, torch.Tensor] = {}
    for li in layers_sorted:
        K = torch.stack(keys_by_l[li], dim=1)  # (d_ff, N)
        V_l = V / float(n_l)
        if core_acts is not None and li in core_acts:
            c_var = torch.from_numpy(np.mean(core_acts[li].astype(np.float32) ** 2, axis=0) + 1e-4)
            inv_w = 1.0 / (1.0 + float(lam_core) * c_var / c_var.mean())
            Kw = K * inv_w.unsqueeze(1)
            G = K.T @ Kw
            G.diagonal().add_(float(lam) * max(float(torch.trace(G).item()) / max(1, G.shape[0]), 1e-4))
            Z = torch.linalg.solve(G, V_l.T)
            deltas[li] = (Z.T @ Kw.T).detach().float()
        else:
            G = K.T @ K
            G.diagonal().add_(float(lam) * max(float(torch.trace(G).item()) / max(1, G.shape[0]), 1e-4))
            Z = torch.linalg.solve(G, V_l.T)
            deltas[li] = (Z.T @ K.T).detach().float()

    return DBCartridge(name=name, method="memit_subject", layers=layers_sorted, deltas=deltas, metadata={"n_facts": len(vals)})


def build_value_masked_kl_mlp_db(
    model: Any,
    tokenizer: Any,
    atomic_facts: Sequence[Any],
    db_layers: Sequence[int],
    anchor_texts: Sequence[str],
    *,
    name: str,
    rank: int = 16,
    epochs: int = 14,
    lr: float = 2.5e-3,
    kl_weight: float = 2.5,
    batch_size: int = 24,
) -> DBCartridge:
    """Value-only masked, KL-anchored low-rank down_proj DB cartridge on `db_layers`."""
    layers_sorted = sorted(db_layers)
    all_layers = get_transformer_layers(model)
    d = model.config.hidden_size
    d_ff = model.config.intermediate_size
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # Prepare (full_ids, label_ids) masking EVERYTHING except the atomic value token(s)!
    # Strictly atomic declarative sentences ONLY (ZERO reasoning rules!)
    examples: List[Tuple[List[int], List[int]]] = []
    for fact in atomic_facts:
        for sent in fact.paraphrases:
            idx = sent.rfind(fact.value)
            if idx <= 0:
                continue
            prefix = sent[:idx].rstrip()
            p_ids = tokenizer.encode(prefix, add_special_tokens=True)
            f_ids = tokenizer.encode(prefix + " " + fact.value, add_special_tokens=True)
            if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
                c_start = len(p_ids)
                full = f_ids
            else:
                v_ids = tokenizer.encode(" " + fact.value, add_special_tokens=False)
                c_start = len(p_ids)
                full = p_ids + v_ids
            labels = [-100] * len(full)
            for j in range(c_start, len(full)):
                labels[j] = full[j]
            examples.append((full, labels))

    # Precompute KL anchor probs on L_cal + R_cal (preserving fluency + Core!)
    anchors = []
    with torch.no_grad():
        for txt in anchor_texts:
            a_ids = tokenizer.encode(txt, return_tensors="pt", add_special_tokens=True)
            if a_ids.shape[1] > 48:
                a_ids = a_ids[:, :48]
            logits = model(input_ids=a_ids).logits[:, -1, :].float().detach()
            anchors.append((a_ids, F.softmax(logits, dim=-1)))

    # Low-rank trainable adapters B @ A strictly on db_layers down_proj
    params: List[torch.Tensor] = []
    adapters: Dict[int, Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    for li in layers_sorted:
        A = torch.nn.Parameter(torch.randn(rank, d_ff) * (1.0 / np.sqrt(d_ff)))
        B = torch.nn.Parameter(torch.zeros(d, rank))
        adapters[li] = (A, B)
        params.extend([A, B])

    handles = []
    for li in layers_sorted:
        A, B = adapters[li]
        def _hook(_m, inp, out, A_p=A, B_p=B):
            x = inp[0].float()
            return out + ((x @ A_p.T) @ B_p.T).to(out.dtype)
        handles.append(all_layers[li].mlp.down_proj.register_forward_hook(_hook))

    losses = []
    try:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
        rng = np.random.default_rng(7)
        for ep in range(epochs):
            order = rng.permutation(len(examples))
            ep_loss = 0.0
            nb = 0
            for st in range(0, len(order), batch_size):
                batch = [examples[i] for i in order[st : st + batch_size]]
                max_len = max(len(x[0]) for x in batch)
                in_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
                amask = torch.zeros((len(batch), max_len), dtype=torch.long)
                labs = torch.full((len(batch), max_len), -100, dtype=torch.long)
                for bi, (s, lb) in enumerate(batch):
                    in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                    amask[bi, : len(s)] = 1
                    labs[bi, : len(lb)] = torch.tensor(lb, dtype=torch.long)

                opt.zero_grad()
                logits = model(input_ids=in_ids, attention_mask=amask).logits[:, :-1, :].float()
                ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labs[:, 1:].reshape(-1), ignore_index=-100)

                # KL anchor on 2 random anchor prompts per step
                kl_tot = torch.tensor(0.0)
                if anchors and kl_weight > 0:
                    for _ in range(2):
                        ai, ap_probs = anchors[int(rng.integers(0, len(anchors)))]
                        lp = F.log_softmax(model(input_ids=ai).logits[:, -1, :].float(), dim=-1)
                        kl_tot = kl_tot + F.kl_div(lp, ap_probs, reduction="batchmean")
                    kl_tot = kl_tot * 0.5
                loss = ce + float(kl_weight) * kl_tot
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ep_loss += float(ce.item())
                nb += 1
            losses.append(ep_loss / max(1, nb))
    finally:
        for h in handles:
            h.remove()

    deltas = {li: (B.detach().float() @ A.detach().float()) for li, (A, B) in adapters.items()}
    return DBCartridge(
        name=name, method="value_kl_mlp_db", layers=layers_sorted, deltas=deltas,
        metadata={"rank": rank, "epochs": epochs, "lr": lr, "kl_weight": kl_weight, "ce_start": round(losses[0], 3), "ce_end": round(losses[-1], 3)},
    )


def eval_pair(model, tok, bench, cart_a, cart_b, core_ppl, label: str, scale: float = 1.0):
    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]
    out = {}
    with transplant_db(model, cart_a, scale=scale):
        a_at = evaluate_mcq(model, tok, wA["atomic_eval"])
        a_cp = evaluate_mcq(model, tok, wA["comp_eval"])
        a_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
        a_f = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
        a_ppl = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
        ga = generate_greedy(model, tok, wA["comp_eval"][0].prompt, max_new_tokens=14)
    with transplant_db(model, cart_b, scale=scale):
        b_at = evaluate_mcq(model, tok, wB["atomic_eval"])
        b_cp = evaluate_mcq(model, tok, wB["comp_eval"])
        b_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
        b_ppl = evaluate_perplexity(model, tok, bench["L_eval"]) / max(core_ppl, 1e-6)
        gb = generate_greedy(model, tok, wB["comp_eval"][0].prompt, max_new_tokens=14)
    flip = evaluate_hotswap(a_cp, b_cp, wA["comp_eval"])
    res = {
        "label": label, "scale": scale,
        "atomA": round(a_at["acc"], 4), "atomB": round(b_at["acc"], 4),
        "compA": round(a_cp["acc"], 4), "compB": round(b_cp["acc"], 4),
        "compA_sub": {k: round(v, 3) for k, v in a_cp["per_subtype"].items()},
        "compB_sub": {k: round(v, 3) for k, v in b_cp["per_subtype"].items()},
        "hotswap_comp": flip,
        "R_A": round(a_r, 4), "R_B": round(b_r, 4), "F_A": round(a_f, 4),
        "ppl_ratio_A": round(a_ppl, 3), "ppl_ratio_B": round(b_ppl, 3),
        "genA": ga, "genB": gb,
    }
    print(
        f"  [{label:26s}] atom=({res['atomA']:.3f},{res['atomB']:.3f}) "
        f"comp=({res['compA']:.3f},{res['compB']:.3f}) FLIP={flip['clean_flip_rate']:.3f} "
        f"R=({res['R_A']:.3f},{res['R_B']:.3f}) F={res['F_A']:.3f} ppl×=({res['ppl_ratio_A']:.2f},{res['ppl_ratio_B']:.2f})"
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--tag", default="qwen25_05b")
    ap.add_argument("--mid-layers", default="4,5,6,7,8")
    ap.add_argument("--late-layers", default="14,15,16,17,18")
    args = ap.parse_args()

    t0 = time.perf_counter()
    bench = build_all_benchmarks()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    dims = get_model_dims(model)
    L = dims["num_layers"]
    mid_l = [int(x) for x in args.mid_layers.split(",")]
    late_l = [int(x) for x in args.late_layers.split(",")]

    # Mode steering small-alpha test on M_base
    steer_layers = list(range(L // 2, L - 2))
    s_vecs = compute_mode_steering_vectors(
        model, tok, [it.prompt for it in bench["C_conf_cal"]], [it.prompt for it in bench["F_cal"]], layers=steer_layers,
    )
    steer_rows = []
    cf_item = bench["C_conf_eval"][0]
    for a in (-0.12, -0.06, 0.0, 0.06, 0.12):
        with add_residual_steering(model, s_vecs, alpha=a):
            lps = score_choices_logprob(model, tok, cf_item.prompt, [cf_item.target, cf_item.distractors[0]])
            g = generate_greedy(model, tok, cf_item.prompt, max_new_tokens=12)
        steer_rows.append({"alpha": a, "target_lp": round(lps[0], 3), "old_fact_lp": round(lps[1], 3), "margin": round(lps[0] - lps[1], 3), "output": g["output"], "looped": g["looped"]})
    print("Mode steering (small alpha):", steer_rows)

    # Isolate M_core (same F2 l2_b1.2 kr=0.85 on L14..22)
    exp02_path = REPORTS_DIR / f"exp02_formalisms_{args.tag}.json"
    if exp02_path.exists():
        e2 = json.loads(exp02_path.read_text())
        db_core = e2["db_layers"]
        kr = e2["best_core"]["keep_ratio"]
        law_tag = e2["best_core"].get("law", "pullback")
        law = "l2" if law_tag.startswith("l2") else ("loudness" if law_tag.startswith("loud") else "pullback")
    else:
        db_core = late_l
        kr = 0.85
        law = "l2"
    pb_g = {li: compute_down_pullback_gram(model, li) for li in db_core} if law == "pullback" else None
    sf = score_channels(model, tok, [it.prompt for it in bench["F_cal"]], law=law, layers=db_core, token_slice="last", pullback_grams=pb_g)
    sr = score_channels(model, tok, [it.prompt for it in bench["R_cal"]], law=law, layers=db_core, token_slice="last", pullback_grams=pb_g)
    sl = score_channels(model, tok, bench["L_cal"], law=law, layers=db_core, token_slice="last", pullback_grams=pb_g)
    prof = combine_profiles({"F": sf, "R": sr, "L": sl}, {"R": 1.0, "L": 0.4, "F": -1.2})
    carve_core(model, prof, kr, layers=db_core)

    core_ppl = evaluate_perplexity(model, tok, bench["L_eval"])
    core_r = evaluate_mcq(model, tok, bench["R_eval"])["acc"]
    core_f = evaluate_mcq(model, tok, bench["F_eval"])["acc"]
    print(f"=== M_core ({law}, kr={kr}) | F={core_f:.3f} R={core_r:.3f} L_ppl={core_ppl:.2f} ===")

    wA, wB = bench["W_synth"]["A"], bench["W_synth"]["B"]
    anchors = bench["L_cal"] + [it.prompt for it in bench["R_cal"][:12]]
    all_results = []

    # 1. T1b: Subject-token MEMIT (zero-SGD) on mid & late bands
    print("\n--- T1b: Subject-Token MEMIT (zero-SGD) ---")
    for bname, blayers in [("mid", mid_l), ("late", late_l)]:
        cart_a = build_memit_subject_db(model, tok, wA["facts"], blayers, name=f"T1b_{bname}_A", lam=0.3, v_steps=20, v_lr=0.25)
        cart_b = build_memit_subject_db(model, tok, wB["facts"], blayers, name=f"T1b_{bname}_B", lam=0.3, v_steps=20, v_lr=0.25)
        for sc in (1.0, 2.0):
            all_results.append(eval_pair(model, tok, bench, cart_a, cart_b, core_ppl, f"T1b_memit_{bname}", scale=sc))

    # 2. T2b: Value-masked, KL-anchored low-rank MLP DB on mid & late bands
    print("\n--- T2b: Value-Only Masked + KL-Anchored MLP DB Cartridge ---")
    best_t2_pair = None
    best_t2_score = -1.0
    for bname, blayers in [("mid", mid_l), ("late", late_l)]:
        cart_a = build_value_masked_kl_mlp_db(model, tok, wA["facts"], blayers, anchors, name=f"T2b_{bname}_A", rank=16, epochs=14, lr=2.5e-3, kl_weight=2.0)
        cart_b = build_value_masked_kl_mlp_db(model, tok, wB["facts"], blayers, anchors, name=f"T2b_{bname}_B", rank=16, epochs=14, lr=2.5e-3, kl_weight=2.0)
        print(f"    [{bname}] CE_A: {cart_a.metadata['ce_start']}->{cart_a.metadata['ce_end']} | CE_B: {cart_b.metadata['ce_start']}->{cart_b.metadata['ce_end']}")
        res = eval_pair(model, tok, bench, cart_a, cart_b, core_ppl, f"T2b_valKL_{bname}", scale=1.0)
        all_results.append(res)
        sc = 0.5 * (res["compA"] + res["compB"]) + res["hotswap_comp"]["clean_flip_rate"]
        if sc > best_t2_score:
            best_t2_score = sc
            best_t2_pair = (bname, blayers, cart_a, cart_b)

    # Negative control: attach winning T2b cartridge to Attn-ablated model!
    bname, blayers, cart_a, _ = best_t2_pair
    attn_abl = {li: 0.0 for li in range(max(blayers) + 1, L)}
    with transplant_db(model, cart_a, scale=1.0), scale_sublayers(model, attn_scales=attn_abl):
        nc_at = evaluate_mcq(model, tok, wA["atomic_eval"])["acc"]
        nc_cp = evaluate_mcq(model, tok, wA["comp_eval"])["acc"]
    print(f"  [NEG CTRL: Attn-ablated + T2b_{bname}_A] atomic={nc_at:.3f} comp={nc_cp:.3f}")

    elapsed = time.perf_counter() - t0
    out = {
        "model_id": args.model, "tag": args.tag,
        "core": {"law": law, "kr": kr, "F": round(core_f, 4), "R": round(core_r, 4), "L_ppl": round(core_ppl, 2)},
        "mode_steering_small_alpha": steer_rows,
        "results": all_results,
        "neg_ctrl": {"cartridge": f"T2b_{bname}_A", "attn_ablated_layers": list(attn_abl.keys()), "atomic": round(nc_at, 4), "comp": round(nc_cp, 4)},
        "elapsed_s": round(elapsed, 2),
    }
    out_path = REPORTS_DIR / f"exp03b_transplant_fix_{args.tag}.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== EXP03B COMPLETE ({args.tag}) in {elapsed:.1f}s -> {out_path} ===")


if __name__ == "__main__":
    main()
