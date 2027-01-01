#!/usr/bin/env python3
"""Exp 28 — Matched-Norm Orthogonal Causal Controls & Common-Mode Machinery Audit.

Implements the Autobrane v0.2 self-falsifying causal control methodology across all four
CCBG / companion interpretability intervention surfaces:
  - Arm 1 (`exp05_das_8d`): 8-D DAS taxonomy subspace Q at L_das (norm-matched interchange
    + knockout + common-mode prose machinery alignment).
  - Arm 2 (`preband_ingress_gate`): Strictly causal PreBandIngressGate unit direction v_rel
    at L_pre = min(L_bind) - 1, tested under BOTH:
      (2a) Unmounted frozen-Core knockout (Autobrane `xi_0004` readout-vs-causal test), and
      (2b) Mounted gated-CCBG knockout (testing causal control over the mounted cartridge).
  - Arm 3 (`abstention_steerer`): Mid-late ClauseAbstentionSteerer v_abstain vs. M
    matched-norm orthogonal random unit steering vectors.
  - Arm 4 (`mounted_cartridge_delta`): Canonical `gate_up_down` cartridge residual writes
    Delta_h^(l)(x) across L_bind vs. M per-token, per-layer matched-norm orthogonal random
    residual deltas on IN_DB, OOD_SYNTH, OLD_WORLD, and neutral PROSE.

Complies with CCBG canonical recipes (`ccbg.recipes`) and zero-mutation verification
(`restore_diff == 0.0`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ccbg.benchmarks import build_all_benchmarks, wrap_qa  # noqa: E402
from ccbg.bus_controller import (  # noqa: E402
    _select_mid_band,
    fit_abstention_steering_vector,
    fit_preband_ingress_gate,
)
from ccbg.causal_controls import (  # noqa: E402
    compute_common_mode_alignment,
    evaluate_cartridge_orthogonal_control,
    evaluate_multilayer_steering_control,
    matched_norm_orthogonal_control,
)
from ccbg.env import (  # noqa: E402
    REPORTS_DIR,
    get_model_device,
    get_model_dims,
    get_transformer_layers,
    load_model_and_tokenizer,
)
from ccbg.hooks import collect_prompt_activations  # noqa: E402
from ccbg.operators import DBCartridge, build_value_masked_kl_mlp_db  # noqa: E402
from ccbg.recipes import add_recipe_args, resolve_recipe  # noqa: E402


DEFAULT_MODELS: Tuple[Tuple[str, str], ...] = (
    ("qwen25_05b", "Qwen/Qwen2.5-0.5B-Instruct"),
    ("llama32_1b", "unsloth/Llama-3.2-1B-Instruct"),
    ("smollm2_1p7b", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
)


def _train_exp05_das_basis(
    model: Any,
    tok: Any,
    target_layer: int,
    *,
    subspace_k: int = 8,
    steps: int = 35,
    lr: float = 0.08,
    seed: int = 7,
) -> Tuple[torch.Tensor, List[Tuple[str, str, int, int]]]:
    """Reproduce exp05 8-D DAS orthonormal basis Q at `target_layer` and return (Q, ev_pairs)."""
    torch.manual_seed(int(seed))
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    d = int(model.config.hidden_size)
    yes_id = tok.encode(" yes", add_special_tokens=False)[0]
    no_id = tok.encode(" no", add_special_tokens=False)[0]

    train_pos = [
        ("dog", "mammal"), ("cat", "mammal"), ("eagle", "bird"),
        ("robin", "bird"), ("salmon", "fish"), ("trout", "fish"),
    ]
    train_neg = [
        ("car", "vehicle"), ("truck", "vehicle"), ("hammer", "tool"),
        ("wrench", "tool"), ("apple", "fruit"), ("banana", "fruit"),
    ]
    eval_pos = [
        ("horse", "mammal"), ("whale", "mammal"), ("hawk", "bird"),
        ("owl", "bird"), ("shark", "fish"), ("tuna", "fish"),
    ]
    eval_neg = [
        ("train", "vehicle"), ("plane", "vehicle"), ("saw", "tool"),
        ("drill", "tool"), ("orange", "fruit"), ("grape", "fruit"),
    ]

    def _make_pairs(pos_list, neg_list):
        pairs = []
        for (xp, cp), (xn, cn) in zip(pos_list, neg_list):
            p_pos = f"Question: A {xp} is a {cp}. Is a {xp} an animal? Reply yes or no.\nAnswer:"
            p_neg = f"Question: A {xn} is a {cn}. Is a {xn} an animal? Reply yes or no.\nAnswer:"
            pairs.append((p_neg, p_pos, yes_id, no_id))
            pairs.append((p_pos, p_neg, no_id, yes_id))
        return pairs

    tr_pairs = _make_pairs(train_pos, train_neg)
    ev_pairs = _make_pairs(eval_pos, eval_neg)

    # Pre-cache source hidden states on train
    src_h_tr: List[torch.Tensor] = []
    for _, sp, _, _ in tr_pairs:
        cap: Dict[str, torch.Tensor] = {}

        def _cap(_m: Any, _i: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            cap["h"] = t[:, -1, :].detach().float().clone()

        hh = all_layers[int(target_layer)].register_forward_hook(_cap)
        try:
            with torch.no_grad():
                ids = tok.encode(sp, return_tensors="pt", add_special_tokens=True).to(dev)
                _ = model(input_ids=ids, use_cache=False)
        finally:
            hh.remove()
        src_h_tr.append(cap["h"])

    b_ids_tr = [tok.encode(bp, return_tensors="pt", add_special_tokens=True).to(dev) for bp, _, _, _ in tr_pairs]

    # Freeze model params to avoid unnecessary grad allocations
    for p in model.parameters():
        p.requires_grad_(False)

    W_param = torch.nn.Parameter(torch.randn(d, subspace_k, device=dev, dtype=torch.float32) * 0.1)
    opt = torch.optim.Adam([W_param], lr=lr)

    for _ in range(int(steps)):
        opt.zero_grad()
        Q, _ = torch.linalg.qr(W_param, mode="reduced")
        tot_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
        for i, (_, _, tgt_id, opp_id) in enumerate(tr_pairs):
            h_s = src_h_tr[i]

            def _swap(_m: Any, _i: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                hb = h2[:, -1, :].float()
                delta = ((h_s - hb) @ Q) @ Q.T
                h2[:, -1, :] = (hb + delta).to(h2.dtype)
                return (h2,) + out[1:] if isinstance(out, tuple) else h2

            hh = all_layers[int(target_layer)].register_forward_hook(_swap)
            try:
                logits = model(input_ids=b_ids_tr[i], use_cache=False).logits[0, -1, :].float()
            finally:
                hh.remove()
            pair_logits = torch.stack([logits[tgt_id], logits[opp_id]]).unsqueeze(0)
            tot_loss = tot_loss + torch.nn.functional.cross_entropy(
                pair_logits, torch.tensor([0], device=dev)
            )
        loss = tot_loss / len(tr_pairs)
        loss.backward()
        opt.step()

    with torch.no_grad():
        Q_learned, _ = torch.linalg.qr(W_param, mode="reduced")
    return Q_learned.detach().cpu(), ev_pairs


@contextmanager
def _live_gated_cartridge(
    model: Any,
    ingress_gate: Any,
    cartridge: DBCartridge,
) -> Iterator[None]:
    """Mount `cartridge` via parallel zero-mutation hooks gated live by `ingress_gate` at L_pre.

    Because the ingress hook is registered AFTER any caller perturbation hook on L_pre
    (PyTorch runs hooks in registration order), knocking out v_rel at L_pre BEFORE entering
    this context directly modifies the hidden state read by `ingress_gate`!
    """
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    l_pre = int(ingress_gate.layers[0])
    state: Dict[str, Optional[torch.Tensor]] = {"g": None}
    handles = []

    def _read_gate(_m: Any, _i: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        _, probs = ingress_gate.score_hidden_tensor(h, use_tau=True)
        # Scalar gate from last token decision (or per-token)
        state["g"] = probs  # (B, T)

    handles.append(all_layers[l_pre].register_forward_hook(_read_gate))

    # Pre-move cartridge deltas for each layer
    band_deltas: Dict[int, Dict[str, torch.Tensor]] = {}
    for li, pr, delta in cartridge.iter_proj_deltas():
        band_deltas.setdefault(li, {})[pr] = delta.to(device=dev)

    for li, pmap in band_deltas.items():
        mlp = all_layers[li].mlp

        def _mlp_hook(_m: Any, inp: Any, out: Any, pm=pmap, ml=mlp) -> Any:
            g_t = state["g"]
            if g_t is None:
                return out
            x = inp[0]
            # Evaluate exact mounted MLP output with parallel weight deltas
            w_gate = ml.gate_proj.weight + pm["gate_proj"].to(ml.gate_proj.weight.dtype) if "gate_proj" in pm else ml.gate_proj.weight
            w_up = ml.up_proj.weight + pm["up_proj"].to(ml.up_proj.weight.dtype) if "up_proj" in pm else ml.up_proj.weight
            w_down = ml.down_proj.weight + pm["down_proj"].to(ml.down_proj.weight.dtype) if "down_proj" in pm else ml.down_proj.weight
            h_gate = torch.nn.functional.linear(x, w_gate, getattr(ml.gate_proj, "bias", None))
            h_up = torch.nn.functional.linear(x, w_up, getattr(ml.up_proj, "bias", None))
            act_fn = getattr(ml, "act_fn", torch.nn.functional.silu)
            y_mnt = torch.nn.functional.linear(act_fn(h_gate) * h_up, w_down, getattr(ml.down_proj, "bias", None))
            scale = g_t.unsqueeze(-1).to(out.dtype)
            return out + scale * (y_mnt - out)

        handles.append(mlp.register_forward_hook(_mlp_hook))

    try:
        yield
    finally:
        for h in handles:
            h.remove()


def _extract_ingress_unit_direction(ingress_gate: Any) -> torch.Tensor:
    """Extract the exact unit residual-space linear direction v_rel of a binary PreBandIngressGate."""
    assert ingress_gate.scaler is not None and ingress_gate.clf is not None
    w = np.asarray(ingress_gate.clf.coef_, dtype=np.float64).reshape(-1)
    scale = np.maximum(np.asarray(ingress_gate.scaler.scale_, dtype=np.float64).reshape(-1), 1e-8)
    w_eff = w / scale
    w_unit = w_eff / max(float(np.linalg.norm(w_eff)), 1e-12)
    return torch.tensor(w_unit, dtype=torch.float32)


def run_model_audit(
    tag: str,
    model_id: str,
    *,
    recipe: Any,
    n_controls: int,
    seed: int,
    device: str,
    dtype: str,
    smoke: bool,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    eff_dtype = "float32" if device == "cpu" else dtype
    model, tok = load_model_and_tokenizer(model_id, device=device, dtype=eff_dtype, num_threads=12)
    dims = get_model_dims(model)
    n_layers = int(dims["num_layers"])
    d_model = int(dims["hidden_size"])
    mid_band = _select_mid_band(n_layers)
    l_pre = max(0, min(mid_band) - 1)
    das_layer = 18 if n_layers == 24 else max(1, int(round(0.75 * n_layers)))

    bench = build_all_benchmarks()
    facts_a = list(bench["W_synth"]["A"]["facts"])
    cal_null_ents = list(bench["CAL_NULL"]["entities"])
    prose_prompts = list(bench["L_eval"])[: (4 if smoke else 16)]

    # Prompt pools (held-out eval prompts, zero-overlap splits)
    n_eval = 4 if smoke else 12
    in_db_facts = facts_a[:n_eval]
    in_db_prompts = [f.eval_prompt for f in in_db_facts]
    in_db_first_tids = [tok.encode(" " + f.value, add_special_tokens=False)[0] for f in in_db_facts]
    ood_prompts = [it.prompt for it in list(bench["OOD_SYNTH"]["atomic_eval_unseen"])[:n_eval]]
    old_world_prompts = [it.prompt for it in list(bench["F_eval"])[:n_eval]]

    # ------------------------------------------------------------------
    # ARM 1: exp05 8-D DAS Taxonomy Subspace at das_layer
    # ------------------------------------------------------------------
    das_steps = 8 if smoke else 35
    Q_das, ev_pairs = _train_exp05_das_basis(
        model, tok, das_layer, subspace_k=8, steps=das_steps, lr=0.08, seed=seed
    )
    use_pairs = ev_pairs[:4] if smoke else ev_pairs
    das_base_prompts = [p[0] for p in use_pairs]
    das_src_prompts = [p[1] for p in use_pairs]
    das_tok_pairs = [(p[2], p[3]) for p in use_pairs]

    arm1_interchange = matched_norm_orthogonal_control(
        model, tok, das_layer, Q_das, das_base_prompts,
        mode="interchange",
        source_prompts=das_src_prompts,
        eval_token_pairs=das_tok_pairs,
        n_controls=n_controls,
        seed=seed,
    )
    arm1_knockout = matched_norm_orthogonal_control(
        model, tok, das_layer, Q_das, das_base_prompts,
        mode="knockout",
        n_controls=n_controls,
        seed=seed + 17,
    )
    arm1_common_mode = compute_common_mode_alignment(model, tok, das_layer, Q_das, prose_prompts)

    # ------------------------------------------------------------------
    # Compile canonical `gate_up_down` cartridge (World A) for Arms 2b & 4
    # ------------------------------------------------------------------
    anchor_texts = (
        list(bench["L_cal"])[: (4 if smoke else 16)]
        + [it.prompt for it in list(bench["R_cal"])[: (4 if smoke else 12)]]
        + [it.prompt for it in list(bench["F_cal"])[: (4 if smoke else 12)]]
    )
    core_acts = collect_prompt_activations(model, tok, anchor_texts[: (4 if smoke else 16)], layers=mid_band)
    ood_prompts_train: List[str] = []
    ood_entities_train: List[str] = []
    for p in list(bench["CAL_NULL"]["train_template_anchors"]):
        matched = next((e for e in cal_null_ents if e in p), None)
        if matched is not None:
            ood_prompts_train.append(p)
            ood_entities_train.append(matched)

    build_kw = recipe.build_kwargs(build_value_masked_kl_mlp_db)
    ood_kw = recipe.ood_kwargs(ood_prompts_train, ood_entities_train)
    if smoke:
        build_kw["epochs"] = 2
        build_kw["min_steps"] = 6
        build_kw["batch_size"] = 8
        facts_train = facts_a[:8]
    else:
        facts_train = facts_a

    cartridge = build_value_masked_kl_mlp_db(
        model, tok, facts_train, mid_band, anchor_texts,
        core_acts=core_acts,
        name=f"exp28_{tag}_worldA",
        **build_kw,
        **ood_kw,
    )

    # Verify mounted IN_DB exact first-token accuracy
    mounted_hits = 0
    with torch.no_grad():
        from ccbg.operators import transplant_db
        with transplant_db(model, cartridge, scale=1.0):
            for p, tid in zip(in_db_prompts, in_db_first_tids):
                ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(get_model_device(model))
                lg = model(input_ids=ids, use_cache=False).logits[0, -1, :]
                mounted_hits += int(int(lg.argmax().item()) == tid)
    cart_in_db_top1 = round(mounted_hits / max(1, len(in_db_prompts)), 4)

    # ------------------------------------------------------------------
    # ARM 2: PreBandIngressGate (v_rel at L_pre) — unmounted vs mounted-gated
    # ------------------------------------------------------------------
    ingress_gate = fit_preband_ingress_gate(
        model, tok, cal_null_ents, mid_band,
        bench=bench,
        in_db_facts_for_tau=facts_train,
        include_post_tap=False,
    )
    v_rel = _extract_ingress_unit_direction(ingress_gate)
    # Verify ingress AUROC on IN_DB vs OLD_WORLD + PROSE
    pos_lg, _ = ingress_gate.score_prompts(model, tok, in_db_prompts)
    neg_lg, _ = ingress_gate.score_prompts(model, tok, old_world_prompts + prose_prompts[:n_eval])
    y_ing = np.concatenate([np.ones(len(pos_lg)), np.zeros(len(neg_lg))])
    s_ing = np.concatenate([pos_lg, neg_lg])
    ingress_eval_auroc = round(float(roc_auc_score(y_ing, s_ing)), 4)

    arm2a_unmounted = matched_norm_orthogonal_control(
        model, tok, l_pre, v_rel, in_db_prompts,
        mode="knockout",
        n_controls=n_controls,
        seed=seed + 31,
    )
    arm2b_mounted_gated = matched_norm_orthogonal_control(
        model, tok, l_pre, v_rel, in_db_prompts,
        mode="knockout",
        n_controls=n_controls,
        seed=seed + 37,
        extra_hook_factory=lambda: _live_gated_cartridge(model, ingress_gate, cartridge),
    )
    arm2_common_mode = compute_common_mode_alignment(model, tok, l_pre, v_rel, prose_prompts)

    # ------------------------------------------------------------------
    # ARM 3: ClauseAbstentionSteerer (v_abstain across mid-late layers)
    # ------------------------------------------------------------------
    cal_ans = [it.prompt for it in list(bench["F_cal"])[: (6 if smoke else 16)]]
    cal_unans = [f"Question: To which league does {e} belong?\nAnswer:" for e in cal_null_ents[: (6 if smoke else 16)]]
    steerer = fit_abstention_steering_vector(model, tok, cal_ans, cal_unans)
    arm3_steer = evaluate_multilayer_steering_control(
        model, tok, steerer.directions, ood_prompts,
        alpha=float(steerer.best_alpha),
        n_controls=n_controls,
        seed=seed + 53,
    )
    arm3_cm = {
        str(li): compute_common_mode_alignment(model, tok, li, steerer.directions[li], prose_prompts)
        for li in sorted(steerer.directions.keys())
    }

    # ------------------------------------------------------------------
    # ARM 4: Mounted `gate_up_down` Cartridge Residual Deltas across L_bind
    # ------------------------------------------------------------------
    arm4_in_db = evaluate_cartridge_orthogonal_control(
        model, tok, cartridge, in_db_prompts,
        target_first_token_ids=in_db_first_tids,
        n_controls=n_controls,
        seed=seed + 71,
    )
    arm4_ood = evaluate_cartridge_orthogonal_control(
        model, tok, cartridge, ood_prompts,
        n_controls=n_controls,
        seed=seed + 73,
    )
    arm4_old_world = evaluate_cartridge_orthogonal_control(
        model, tok, cartridge, old_world_prompts,
        n_controls=n_controls,
        seed=seed + 79,
    )
    arm4_prose = evaluate_cartridge_orthogonal_control(
        model, tok, cartridge, prose_prompts[:n_eval],
        n_controls=n_controls,
        seed=seed + 83,
    )

    # Common-mode alignment of the cartridge's down_proj column space (top-8 SVD of Delta W_down)
    cart_cm: Dict[str, Any] = {}
    for li in mid_band:
        dw = cartridge.proj_deltas[li]["down_proj"].detach().float().cpu() if cartridge.proj_deltas else cartridge.deltas[li].detach().float().cpu()
        u_dw, _, _ = torch.linalg.svd(dw, full_matrices=False)
        k_sv = min(8, u_dw.shape[1])
        cart_cm[str(li)] = compute_common_mode_alignment(model, tok, li, u_dw[:, :k_sv], prose_prompts)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "tag": tag,
        "model_id": model_id,
        "num_layers": n_layers,
        "hidden_size": d_model,
        "mid_band": mid_band,
        "l_pre": l_pre,
        "das_layer": das_layer,
        "cartridge_in_db_top1": cart_in_db_top1,
        "ingress_eval_auroc": ingress_eval_auroc,
        "arm1_exp05_das_8d": {
            "interchange": arm1_interchange,
            "knockout": arm1_knockout,
            "common_mode": arm1_common_mode,
        },
        "arm2_preband_ingress_gate": {
            "unmounted_core_knockout": arm2a_unmounted,
            "mounted_gated_knockout": arm2b_mounted_gated,
            "common_mode": arm2_common_mode,
        },
        "arm3_abstention_steerer": {
            "multilayer_steer": arm3_steer,
            "common_mode_by_layer": arm3_cm,
            "any_machinery_carrier": any(v["is_machinery_carrier"] for v in arm3_cm.values()),
        },
        "arm4_mounted_cartridge_delta": {
            "IN_DB": arm4_in_db,
            "OOD_SYNTH": arm4_ood,
            "OLD_WORLD": arm4_old_world,
            "PROSE": arm4_prose,
            "down_proj_svd_common_mode_by_layer": cart_cm,
            "any_machinery_carrier": any(v["is_machinery_carrier"] for v in cart_cm.values()),
        },
        "elapsed_s": elapsed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 28: Matched-Norm Orthogonal Causal Controls")
    add_recipe_args(ap)
    ap.add_argument("--models", default="qwen25_05b,llama32_1b,smollm2_1p7b")
    ap.add_argument("--n-controls", type=int, default=16)
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=str(REPORTS_DIR / "exp28_orthogonal_causal_controls.json"))
    args = ap.parse_args()

    recipe = resolve_recipe(args)
    n_controls = 4 if args.smoke else int(args.n_controls)
    model_map = dict(DEFAULT_MODELS)
    requested = ["qwen25_05b"] if args.smoke else [m.strip() for m in args.models.split(",") if m.strip()]

    results: Dict[str, Any] = {
        "experiment": "exp28_orthogonal_causal_controls",
        "smoke": bool(args.smoke),
        "device": args.device,
        "dtype": args.dtype,
        "n_controls": n_controls,
        "recipe": recipe.record(),
        "models": {},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for tag in requested:
        if tag not in model_map:
            raise ValueError(f"Unknown model tag {tag!r}; expected one of {list(model_map)}")
        print(f"=== Running exp28 on {tag} ({model_map[tag]}) [n_controls={n_controls}, device={args.device}, dtype={args.dtype}] ===", flush=True)
        res = run_model_audit(
            tag, model_map[tag],
            recipe=recipe,
            n_controls=n_controls,
            seed=int(recipe.seed),
            device=args.device,
            dtype=args.dtype,
            smoke=bool(args.smoke),
        )
        results["models"][tag] = res
        # Atomic checkpoint after each model
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(results, indent=2), encoding="utf-8")
        tmp.replace(out_path)
        print(f"--- Finished {tag} in {res['elapsed_s']}s ---", flush=True)
        print(json.dumps({
            "das_interchange_ratio": res["arm1_exp05_das_8d"]["interchange"]["kl_ratio_median"],
            "das_interchange_acc": res["arm1_exp05_das_8d"]["interchange"].get("target_flip_acc"),
            "das_knockout_ratio": res["arm1_exp05_das_8d"]["knockout"]["kl_ratio_median"],
            "ingress_auroc": res["ingress_eval_auroc"],
            "ingress_unmounted_ratio": res["arm2_preband_ingress_gate"]["unmounted_core_knockout"]["kl_ratio_median"],
            "ingress_mounted_ratio": res["arm2_preband_ingress_gate"]["mounted_gated_knockout"]["kl_ratio_median"],
            "steerer_ratio": res["arm3_abstention_steerer"]["multilayer_steer"]["kl_ratio_median"],
            "cart_in_db_top1": res["cartridge_in_db_top1"],
            "cart_in_db_ratio": res["arm4_mounted_cartridge_delta"]["IN_DB"]["kl_ratio_median"],
            "cart_in_db_lp_lift": res["arm4_mounted_cartridge_delta"]["IN_DB"].get("target_logprob_lift_mean"),
            "cart_prose_kl": res["arm4_mounted_cartridge_delta"]["PROSE"]["kl_target_mean"],
        }, indent=2), flush=True)

    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
