#!/usr/bin/env python3
"""Experiment 05 (Formalism F6): Ontology-to-Circuit Homomorphism & DAS Rotation Alignment.

Tests three concrete predictions from the user's OpenCyc / ontology homomorphism hypothesis:
  1. Hierarchical Concept Geometry (Park et al., 2024):
     In whitened activation space (h_w = Sigma^{-1/2} h), does a 3-level taxonomy
     (root -> category -> leaf) exhibit higher cosine similarity for same-parent
     categories and near-orthogonal sibling offsets?
  2. Cheap Geometric Correspondence (Graph Distance Correlation, no brute-force search):
     Spearman correlation between ontology tree distance D_O and whitened LLM distance D_LLM
     across all layers (locating the layer most homomorphic to the ontology).
  3. Causal Verification (Low-rank Orthogonal Rotation / DAS Interchange Intervention):
     Compiles a minimal `isA` inheritance decision task (entity -> category -> property)
     and learns a rank-k orthogonal subspace rotation R in O(d) (via matrix-exponential
     skew-symmetric parameterization) such that swapping the aligned subspace from prompt A
     into prompt B flips the model's answer to match the causal graph counterfactual!
     Compares strictly held-out EVAL IIAcc vs random orthogonal rotation baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.env import FIGURES_DIR, REPORTS_DIR, get_model_dims, get_transformer_layers, load_model_and_tokenizer
from rcore.hooks import ActivationCache

# Tiny 3-level semantic taxonomy (OpenCyc-style `isA` tree)
TAXONOMY = {
    "animal": {
        "mammal": ["dog", "cat", "horse", "whale", "lion"],
        "bird": ["eagle", "robin", "hawk", "owl", "duck"],
        "fish": ["salmon", "trout", "shark", "tuna", "carp"],
    },
    "object": {
        "vehicle": ["car", "truck", "train", "plane", "boat"],
        "tool": ["hammer", "wrench", "saw", "drill", "chisel"],
        "fruit": ["apple", "banana", "orange", "grape", "mango"],
    },
}


def flatten_leaves() -> List[Tuple[str, str, str]]:
    out = []
    for root_cat, subdict in TAXONOMY.items():
        for mid_cat, leaves in subdict.items():
            for leaf in leaves:
                out.append((root_cat, mid_cat, leaf))
    return out


def tree_distance(a: Tuple[str, str, str], b: Tuple[str, str, str]) -> int:
    if a[2] == b[2]:
        return 0
    if a[1] == b[1]:
        return 2  # siblings share mid-category
    if a[0] == b[0]:
        return 4  # cousins share root category
    return 6  # different roots


def collect_layer_last_h(model: Any, tok: Any, prompts: List[str], num_layers: int) -> Dict[int, np.ndarray]:
    all_layers = get_transformer_layers(model)
    buf: Dict[int, List[np.ndarray]] = {li: [] for li in range(num_layers)}
    handles = []
    cur: Dict[int, np.ndarray] = {}
    for li in range(num_layers):
        def _h(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
            t = out[0] if isinstance(out, tuple) else out
            cur[idx] = t[:, -1, :].detach().float().numpy()
        handles.append(all_layers[li].register_forward_hook(_h))
    try:
        with torch.no_grad():
            for p in prompts:
                ids = tok.encode(p, return_tensors="pt", add_special_tokens=True)
                _ = model(input_ids=ids)
                for li in range(num_layers):
                    buf[li].append(cur[li])
    finally:
        for h in handles:
            h.remove()
    return {li: np.concatenate(buf[li], axis=0) for li in range(num_layers)}


def analyze_taxonomy_homomorphism(model: Any, tok: Any, num_layers: int) -> Dict[str, Any]:
    leaves = flatten_leaves()
    prompts = [f"The concept of a {leaf} refers to" for (_, _, leaf) in leaves]
    hs = collect_layer_last_h(model, tok, prompts, num_layers)

    n = len(leaves)
    d_ont = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            d_ont[i, j] = tree_distance(leaves[i], leaves[j])
    triu = np.triu_indices(n, k=1)
    ont_vec = d_ont[triu]

    spearman_by_layer = []
    sibling_cos_by_layer = []
    unrelated_cos_by_layer = []
    parent_align_by_layer = []

    for li in range(num_layers):
        H = hs[li].astype(np.float64)
        Hc = H - H.mean(axis=0, keepdims=True)
        # Whitened (Mahalanobis-like) regularized covariance inverse sqrt
        cov = (Hc.T @ Hc) / max(1, n)
        tr = max(float(np.trace(cov)), 1e-12)
        d = cov.shape[0]
        cov_reg = cov + 0.25 * (tr / d) * np.eye(d)
        # Use SVD of Hc for fast ridge whitening in sample span
        U, S, Vt = np.linalg.svd(Hc, full_matrices=False)
        lam = 0.25 * (tr / d)
        scales = 1.0 / np.sqrt((S ** 2) / n + lam)
        Hw = (U * scales) @ Vt  # (n, d) whitened representations
        Hw_u = Hw / np.maximum(np.linalg.norm(Hw, axis=1, keepdims=True), 1e-8)

        # Pairwise cosine distance
        sim = Hw_u @ Hw_u.T
        dist_vec = (1.0 - sim)[triu]
        rho, _ = spearmanr(ont_vec, dist_vec)
        spearman_by_layer.append(float(rho))

        # Mean cosine similarity: same mid-category vs different root
        sib_s = sim[d_ont == 2]
        unr_s = sim[d_ont == 6]
        sibling_cos_by_layer.append(float(np.mean(sib_s)))
        unrelated_cos_by_layer.append(float(np.mean(unr_s)))

        # Hierarchical cone test: centroid of animal - centroid of object vs (mammal - animal)
        idx_anim = [i for i, x in enumerate(leaves) if x[0] == "animal"]
        idx_obj = [i for i, x in enumerate(leaves) if x[0] == "object"]
        c_anim = Hw[idx_anim].mean(axis=0)
        c_obj = Hw[idx_obj].mean(axis=0)
        root_axis = c_anim - c_obj
        root_axis = root_axis / max(float(np.linalg.norm(root_axis)), 1e-8)
        # Projection separation (mean sibling centroid gap along root axis vs norm)
        proj_gap = float(np.mean(Hw[idx_anim] @ root_axis) - np.mean(Hw[idx_obj] @ root_axis))
        parent_align_by_layer.append(proj_gap)

    best_l = int(np.argmax(spearman_by_layer))
    return {
        "best_layer": best_l,
        "peak_spearman": round(max(spearman_by_layer), 4),
        "spearman_by_layer": [round(x, 4) for x in spearman_by_layer],
        "sibling_cos_by_layer": [round(x, 4) for x in sibling_cos_by_layer],
        "unrelated_cos_by_layer": [round(x, 4) for x in unrelated_cos_by_layer],
        "parent_sep_by_layer": [round(x, 4) for x in parent_align_by_layer],
    }


def run_das_interchange(
    model: Any,
    tok: Any,
    target_layer: int,
    *,
    subspace_k: int = 16,
    steps: int = 60,
    lr: float = 0.08,
) -> Dict[str, Any]:
    """Learn low-rank orthogonal rotation R in O(d) (via Cayley/QR subspace) for `isA` causality.

    Task: two disjoint prompt pairs:
      Base prompt  b: "A {x1} is a {cat1}. Is a {x1} an animal? Reply yes or no.\nAnswer:"
      Source prompt s: "A {x2} is a {cat2}. Is a {x2} an animal? Reply yes or no.\nAnswer:"
    When swapping the aligned subspace coordinates at `target_layer` (last token) from `s` into `b`,
    does the model's yes/no logit cleanly flip to match `s`'s category (`animal` -> yes, `object` -> no)?
    """
    all_layers = get_transformer_layers(model)
    d = model.config.hidden_size
    yes_id = tok.encode(" yes", add_special_tokens=False)[0]
    no_id = tok.encode(" no", add_special_tokens=False)[0]

    # Disjoint TRAIN (CAL) and EVAL concept pairs
    train_pos = [("dog", "mammal"), ("cat", "mammal"), ("eagle", "bird"), ("robin", "bird"), ("salmon", "fish"), ("trout", "fish")]
    train_neg = [("car", "vehicle"), ("truck", "vehicle"), ("hammer", "tool"), ("wrench", "tool"), ("apple", "fruit"), ("banana", "fruit")]
    eval_pos = [("horse", "mammal"), ("whale", "mammal"), ("hawk", "bird"), ("owl", "bird"), ("shark", "fish"), ("tuna", "fish")]
    eval_neg = [("train", "vehicle"), ("plane", "vehicle"), ("saw", "tool"), ("drill", "tool"), ("orange", "fruit"), ("grape", "fruit")]

    def _make_pairs(pos_list, neg_list):
        pairs = []
        for (xp, cp), (xn, cn) in zip(pos_list, neg_list):
            p_pos = f"Question: A {xp} is a {cp}. Is a {xp} an animal? Reply yes or no.\nAnswer:"
            p_neg = f"Question: A {xn} is a {cn}. Is a {xn} an animal? Reply yes or no.\nAnswer:"
            # Both directions: (base=neg, src=pos -> expect yes) and (base=pos, src=neg -> expect no)
            pairs.append((p_neg, p_pos, yes_id, no_id))
            pairs.append((p_pos, p_neg, no_id, yes_id))
        return pairs

    tr_pairs = _make_pairs(train_pos, train_neg)
    ev_pairs = _make_pairs(eval_pos, eval_neg)

    # Precompute base & source hidden states at target_layer (last token)
    def _encode_h(prompts):
        cache = {}
        def _cap(_m, _i, out):
            t = out[0] if isinstance(out, tuple) else out
            cache["h"] = t[:, -1, :].detach().float().clone()
        hh = all_layers[target_layer].register_forward_hook(_cap)
        out_list = []
        with torch.no_grad():
            for p in prompts:
                ids = tok.encode(p, return_tensors="pt", add_special_tokens=True)
                _ = model(input_ids=ids)
                out_list.append(cache["h"])
        hh.remove()
        return out_list

    # Base clean accuracy on EVAL
    def _eval_iiacc(Q: torch.Tensor, pairs) -> float:
        hits = 0
        with torch.no_grad():
            for b_p, s_p, tgt_id, opp_id in pairs:
                s_ids = tok.encode(s_p, return_tensors="pt", add_special_tokens=True)
                b_ids = tok.encode(b_p, return_tensors="pt", add_special_tokens=True)
                hs_src = {}
                def _cap_s(_m, _i, out):
                    t = out[0] if isinstance(out, tuple) else out
                    hs_src["h"] = t[:, -1, :].detach().float().clone()
                h1 = all_layers[target_layer].register_forward_hook(_cap_s)
                _ = model(input_ids=s_ids)
                h1.remove()
                h_s = hs_src["h"]

                def _swap(_m, _i, out):
                    h = out[0] if isinstance(out, tuple) else out
                    h2 = h.clone()
                    hb = h2[:, -1, :].float()
                    # Orthogonal subspace interchange: hb' = hb + Q Q^T (h_s - hb)
                    delta = ((h_s - hb) @ Q) @ Q.T
                    h2[:, -1, :] = (hb + delta).to(h2.dtype)
                    return (h2,) + out[1:] if isinstance(out, tuple) else h2

                h2 = all_layers[target_layer].register_forward_hook(_swap)
                logits = model(input_ids=b_ids).logits[0, -1, :].float()
                h2.remove()
                hits += int(logits[tgt_id].item() > logits[opp_id].item())
        return hits / max(1, len(pairs))

    # Random orthogonal subspace baseline
    torch.manual_seed(42)
    Q_rand, _ = torch.linalg.qr(torch.randn(d, subspace_k))
    rand_iiacc = _eval_iiacc(Q_rand, ev_pairs)

    # Full-space swap ceiling (k=d -> replaces entire last-token vector)
    full_iiacc = _eval_iiacc(torch.eye(d), ev_pairs)

    # Learn orthonormal Q (d, k) via unconstrained matrix + QR projection each forward step (DAS!)
    W_param = torch.nn.Parameter(torch.randn(d, subspace_k) * 0.1)
    opt = torch.optim.Adam([W_param], lr=lr)

    # Pre-cache source h vectors on train for speed
    src_h_tr = _encode_h([p[1] for p in tr_pairs])
    b_ids_tr = [tok.encode(p[0], return_tensors="pt", add_special_tokens=True) for p in tr_pairs]

    losses = []
    for st in range(steps):
        opt.zero_grad()
        Q, _ = torch.linalg.qr(W_param)
        tot_loss = torch.tensor(0.0)
        for i, (_, _, tgt_id, opp_id) in enumerate(tr_pairs):
            h_s = src_h_tr[i]
            def _swap_tr(_m, _i, out):
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                hb = h2[:, -1, :].float()
                delta = ((h_s - hb) @ Q) @ Q.T
                h2[:, -1, :] = (hb + delta).to(h2.dtype)
                return (h2,) + out[1:] if isinstance(out, tuple) else h2

            hh = all_layers[target_layer].register_forward_hook(_swap_tr)
            logits = model(input_ids=b_ids_tr[i]).logits[0, -1, :].float()
            hh.remove()
            pair_logits = torch.stack([logits[tgt_id], logits[opp_id]]).unsqueeze(0)
            tot_loss = tot_loss + F.cross_entropy(pair_logits, torch.tensor([0]))
        loss = tot_loss / len(tr_pairs)
        loss.backward()
        opt.step()
        if st in (0, steps // 2, steps - 1):
            losses.append(round(float(loss.item()), 4))

    with torch.no_grad():
        Q_learned, _ = torch.linalg.qr(W_param)
    eval_iiacc = _eval_iiacc(Q_learned, ev_pairs)
    train_iiacc = _eval_iiacc(Q_learned, tr_pairs)

    return {
        "layer": target_layer,
        "subspace_k": subspace_k,
        "hidden_size": d,
        "frac_dims": round(subspace_k / d, 4),
        "losses_start_mid_end": losses,
        "random_eval_iiacc": round(rand_iiacc, 4),
        "full_space_eval_iiacc": round(full_iiacc, 4),
        "train_iiacc": round(train_iiacc, 4),
        "learned_eval_iiacc": round(eval_iiacc, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--das-layer", type=int, default=-1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--steps", type=int, default=35)
    args = ap.parse_args()

    t0 = time.perf_counter()
    model, tok = load_model_and_tokenizer(args.model, dtype="float32", num_threads=12)
    dims = get_model_dims(model)
    L = dims["num_layers"]

    tax = analyze_taxonomy_homomorphism(model, tok, L)
    das_layer = args.das_layer if args.das_layer >= 0 else tax["best_layer"]
    das = run_das_interchange(model, tok, das_layer, subspace_k=args.k, steps=args.steps)
    elapsed = time.perf_counter() - t0

    out = {"model_id": args.model, "tag": args.tag, "taxonomy": tax, "das": das, "elapsed_s": round(elapsed, 2)}
    out_json = REPORTS_DIR / f"exp05_ontology_das_{args.tag}.json"
    out_json.write_text(json.dumps(out, indent=2))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8))
    fig.suptitle(f"Formalism F6: Ontology Homomorphism & DAS Rotation — {args.tag}", fontsize=12.5, fontweight="bold")
    xs = np.arange(L)
    ax = axes[0]
    ax.plot(xs, tax["spearman_by_layer"], "o-", color="#1f77b4", lw=2, label="Tree dist vs Whitened dist (Spearman ρ)")
    ax.plot(xs, tax["sibling_cos_by_layer"], "s--", color="#2ca02c", lw=1.6, label="Sibling cosine sim")
    ax.plot(xs, tax["unrelated_cos_by_layer"], "^:", color="#d62728", lw=1.6, label="Unrelated cosine sim")
    ax.axvline(das_layer, color="black", ls="--", alpha=0.5, label=f"DAS L{das_layer}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Correlation / Cosine Sim")
    ax.set_title(f"Peak Tree-Distance ρ = {tax['peak_spearman']:.3f} at L{tax['best_layer']}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    bars = ["Random\nO(d) k=" + str(args.k), f"Learned DAS\nk={args.k} ({das['frac_dims']*100:.2f}%)", "Full Residual\nSwap (100%)"]
    vals = [das["random_eval_iiacc"], das["learned_eval_iiacc"], das["full_space_eval_iiacc"]]
    ax.bar(bars, vals, color=["#7f7f7f", "#2ca02c", "#1f77b4"])
    ax.set_ylim(0, 1.08)
    ax.axhline(0.5, color="black", ls=":", lw=1, label="Chance (0.50)")
    ax.set_ylabel("Held-Out Interchange Intervention Acc (IIAcc)")
    ax.set_title(f"Causal Rotation Alignment at L{das_layer}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = FIGURES_DIR / f"exp05_ontology_das_{args.tag}.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    print(f"=== EXP05 COMPLETE ({args.tag}) in {elapsed:.1f}s ===")
    print(f"Taxonomy peak Spearman rho = {tax['peak_spearman']:.3f} at L{tax['best_layer']}")
    print("DAS:", json.dumps(das, indent=2))
    print(f"Saved: {out_json} & {out_png}")


if __name__ == "__main__":
    main()
