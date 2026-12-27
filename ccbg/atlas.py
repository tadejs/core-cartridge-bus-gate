"""Activation Atlas diagnostics (Testing Part 1: Core vs DB vs Conflict vs Language).

Computes:
  1. Depth & Block-Type Geometry: ||delta_attn||, ||delta_mlp||, attn/mlp ratio,
     spectral effective rank, and 1D-push vs 3D-rotation fractions across regimes.
  2. Held-out Linear Separability (CAL -> EVAL AUROC) per layer for:
       - R vs F (Core vs DB)
       - C_conf vs F (Contextual vs Parametric)
       - C_conf vs C_cons (Conflict / Arbitration Gate!)
  3. 4-Taxon Channel Analysis & H0 Matched-Frequency Entropy Test:
       - Cross-prompt firing entropy H(c) of F-selective vs R-selective channels
         at matched mean activation frequency.
  4. Causal Sliding-Window Ablation Scan:
       - Systematically damp MLP vs Attn across windows to locate L_DB and L_Core
         and verify the Attention Purity Law.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .benchmarks import evaluate_mcq, evaluate_perplexity
from .env import get_model_dims
from .hooks import collect_prompt_activations, scale_sublayers


def effective_rank(X: np.ndarray) -> float:
    """Threshold-free entropy-based effective rank of matrix X (N, D)."""
    A = np.asarray(X, dtype=np.float64)
    A = A - A.mean(axis=0, keepdims=True)
    if A.shape[0] < 2:
        return 1.0
    s = np.linalg.svd(A, compute_uv=False)
    p = s ** 2
    tot = float(p.sum())
    if tot <= 1e-18:
        return 1.0
    p = p / tot
    p = p[p > 1e-18]
    return float(np.exp(-np.sum(p * np.log(p))))


def compute_1d_fraction_np(delta: np.ndarray, u: np.ndarray) -> Tuple[float, float]:
    """Mean 1D radial energy fraction vs orthogonal rotation fraction."""
    un = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-8)
    proj = np.sum(delta * un, axis=-1, keepdims=True) * un
    e_tot = np.maximum(np.sum(delta * delta, axis=-1), 1e-12)
    e_1d = np.sum(proj * proj, axis=-1) / e_tot
    return float(np.mean(e_1d)), float(np.mean(1.0 - e_1d))


def probe_auroc_heldout(X_cal_pos: np.ndarray, X_cal_neg: np.ndarray, X_eval_pos: np.ndarray, X_eval_neg: np.ndarray) -> float:
    """Fit regularized linear probe strictly on CAL, evaluate AUROC strictly on EVAL."""
    X_tr = np.concatenate([X_cal_pos, X_cal_neg], axis=0)
    y_tr = np.concatenate([np.ones(len(X_cal_pos)), np.zeros(len(X_cal_neg))])
    X_te = np.concatenate([X_eval_pos, X_eval_neg], axis=0)
    y_te = np.concatenate([np.ones(len(X_eval_pos)), np.zeros(len(X_eval_neg))])
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    clf = LogisticRegression(alpha=4.0, max_iter=500)
    clf.fit(X_tr_s, y_tr)
    probs = clf.predict_proba(X_te_s)[:, 1]
    return float(roc_auc_score(y_te, probs))


def compute_channel_entropy(acts: np.ndarray) -> np.ndarray:
    """Normalized cross-prompt firing entropy H(c) in [0, 1] for acts of shape (N, d_ff)."""
    p = np.asarray(acts, dtype=np.float64) ** 2
    denom = p.sum(axis=0, keepdims=True)
    safe = np.where(denom > 1e-18, denom, 1.0)
    pn = np.where(denom > 1e-18, p / safe, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_p = np.where(pn > 1e-18, np.log(pn), 0.0)
    h = -np.sum(pn * log_p, axis=0)
    max_h = np.log(max(2, acts.shape[0]))
    return (h / max_h).astype(np.float32)


def analyze_geometry_and_probes(
    cal_acts: Dict[str, Dict[str, Dict[int, np.ndarray]]],
    eval_acts: Dict[str, Dict[str, Dict[int, np.ndarray]]],
    num_layers: int,
) -> Dict[str, Any]:
    """Compute depth geometry, 1D/3D splits, effective ranks, and held-out probe AUROCs."""
    regimes = list(cal_acts.keys())
    geom: Dict[str, Any] = {r: {"attn_norm": [], "mlp_norm": [], "attn_mlp_ratio": [], "erank_mlp": [], "erank_attn": [], "frac_1d_mlp": []} for r in regimes}
    probes: Dict[str, List[float]] = {
        "R_vs_F_mlp": [], "R_vs_F_attn": [],
        "Cconf_vs_F_mlp": [], "Cconf_vs_Ccons_mlp": [], "Cconf_vs_Ccons_attn": [],
    }

    for li in range(num_layers):
        for r in regimes:
            a = eval_acts[r]["attn"][li]
            m = eval_acts[r]["mlp_out"][li]
            u = eval_acts[r]["mlp_u"][li]
            an = float(np.mean(np.linalg.norm(a, axis=-1)))
            mn = float(np.mean(np.linalg.norm(m, axis=-1)))
            geom[r]["attn_norm"].append(an)
            geom[r]["mlp_norm"].append(mn)
            geom[r]["attn_mlp_ratio"].append(an / max(mn, 1e-8))
            geom[r]["erank_mlp"].append(effective_rank(m))
            geom[r]["erank_attn"].append(effective_rank(a))
            f1d, _ = compute_1d_fraction_np(m, u)
            geom[r]["frac_1d_mlp"].append(f1d)

        probes["R_vs_F_mlp"].append(probe_auroc_heldout(
            cal_acts["R"]["mlp_out"][li], cal_acts["F"]["mlp_out"][li],
            eval_acts["R"]["mlp_out"][li], eval_acts["F"]["mlp_out"][li],
        ))
        probes["R_vs_F_attn"].append(probe_auroc_heldout(
            cal_acts["R"]["attn"][li], cal_acts["F"]["attn"][li],
            eval_acts["R"]["attn"][li], eval_acts["F"]["attn"][li],
        ))
        probes["Cconf_vs_F_mlp"].append(probe_auroc_heldout(
            cal_acts["C_conf"]["mlp_out"][li], cal_acts["F"]["mlp_out"][li],
            eval_acts["C_conf"]["mlp_out"][li], eval_acts["F"]["mlp_out"][li],
        ))
        probes["Cconf_vs_Ccons_mlp"].append(probe_auroc_heldout(
            cal_acts["C_conf"]["mlp_out"][li], cal_acts["C_cons"]["mlp_out"][li],
            eval_acts["C_conf"]["mlp_out"][li], eval_acts["C_cons"]["mlp_out"][li],
        ))
        probes["Cconf_vs_Ccons_attn"].append(probe_auroc_heldout(
            cal_acts["C_conf"]["attn"][li], cal_acts["C_cons"]["attn"][li],
            eval_acts["C_conf"]["attn"][li], eval_acts["C_cons"]["attn"][li],
        ))

    return {"geometry": geom, "probes": probes}


def analyze_channel_entropy_h0(
    eval_acts: Dict[str, Dict[str, Dict[int, np.ndarray]]],
    num_layers: int,
    *,
    top_frac: float = 0.05,
    n_freq_bins: int = 10,
) -> Dict[str, Any]:
    """Test H0 (Squeezed Orange) vs F2 (DB channels have lower entropy at matched frequency).

    For every layer, compares cross-prompt firing entropy H(c) (measured across ALL regimes
    pooled so frequency is regime-independent) between F-selective channels and R-selective
    channels, matched within equal-frequency quantile bins.
    """
    from scipy import stats

    f_ents_all: List[float] = []
    r_ents_all: List[float] = []
    f_ents_matched: List[float] = []
    r_ents_matched: List[float] = []
    per_layer = []

    for li in range(num_layers):
        aF = eval_acts["F"]["mlp_act"][li]
        aR = eval_acts["R"]["mlp_act"][li]
        aL = eval_acts["L"]["mlp_act"][li]
        aC = eval_acts["C_conf"]["mlp_act"][li]

        # Regime RMS energies
        eF = np.sqrt(np.mean(aF ** 2, axis=0))
        eR = np.sqrt(np.mean(aR ** 2, axis=0))
        eL = np.sqrt(np.mean(aL ** 2, axis=0))

        # Overall firing entropy on F+R+L+C_conf (plus within-regime entropies!)
        hF = compute_channel_entropy(aF)
        hR = compute_channel_entropy(aR)
        freq = np.sqrt(np.mean(np.concatenate([aF, aR, aL, aC], axis=0) ** 2, axis=0))

        # Normalized selectivity difference: log((eF+eps)/(eR+eps))
        sel = np.log((eF + 1e-6) / (eR + 1e-6))
        k = max(8, int(len(sel) * top_frac))
        top_f = np.argsort(sel)[-k:]
        top_r = np.argsort(sel)[:k]

        f_ents_all.extend(hF[top_f].tolist())
        r_ents_all.extend(hR[top_r].tolist())

        # Matched-frequency comparison: within each overall-freq decile, compare hF vs hR on selective channels
        qs = np.quantile(freq, np.linspace(0, 1, n_freq_bins + 1))
        sel_f_mask = np.zeros(len(sel), dtype=bool)
        sel_r_mask = np.zeros(len(sel), dtype=bool)
        sel_f_mask[top_f] = True
        sel_r_mask[top_r] = True

        lf, lr = [], []
        for b in range(n_freq_bins):
            in_bin = (freq >= qs[b]) & (freq <= qs[b + 1])
            bf = hF[in_bin & sel_f_mask]
            br = hR[in_bin & sel_r_mask]
            m = min(len(bf), len(br))
            if m >= 1:
                lf.extend(bf[:m].tolist())
                lr.extend(br[:m].tolist())
        f_ents_matched.extend(lf)
        r_ents_matched.extend(lr)
        per_layer.append({
            "layer": li,
            "mean_hF_selective": float(np.mean(hF[top_f])),
            "mean_hR_selective": float(np.mean(hR[top_r])),
            "diff_hR_minus_hF": float(np.mean(hR[top_r]) - np.mean(hF[top_f])),
            "matched_n": len(lf),
            "matched_diff": float(np.mean(lr) - np.mean(lf)) if lf else 0.0,
        })

    t_stat, p_val = stats.ttest_ind(r_ents_matched, f_ents_matched, equal_var=False) if f_ents_matched else (0.0, 1.0)
    return {
        "unmatched_mean_hF": float(np.mean(f_ents_all)),
        "unmatched_mean_hR": float(np.mean(r_ents_all)),
        "matched_mean_hF": float(np.mean(f_ents_matched)) if f_ents_matched else 0.0,
        "matched_mean_hR": float(np.mean(r_ents_matched)) if r_ents_matched else 0.0,
        "matched_n_pairs": len(f_ents_matched),
        "matched_diff_hR_minus_hF": float(np.mean(r_ents_matched) - np.mean(f_ents_matched)) if f_ents_matched else 0.0,
        "ttest_stat": float(t_stat),
        "ttest_p": float(p_val),
        "per_layer": per_layer,
    }


def run_causal_window_scan(
    model: Any,
    tokenizer: Any,
    bench: Dict[str, Any],
    *,
    window: int = 3,
    stride: int = 2,
    damp_scale: float = 0.0,
    split: str = "cal",
) -> Dict[str, Any]:
    """Sliding-window causal ablation comparing MLP damping vs Attention damping."""
    dims = get_model_dims(model)
    L = dims["num_layers"]
    f_items = bench[f"F_{split}"]
    r_items = bench[f"R_{split}"]
    c_items = bench[f"C_conf_{split}"]
    l_pass = bench[f"L_{split}"][:12]

    base_f = evaluate_mcq(model, tokenizer, f_items)["acc"]
    base_r = evaluate_mcq(model, tokenizer, r_items)["acc"]
    base_c = evaluate_mcq(model, tokenizer, c_items)["acc"]
    base_ppl = evaluate_perplexity(model, tokenizer, l_pass)

    windows = []
    start = 0
    while start < L:
        end = min(L, start + window)
        windows.append(list(range(start, end)))
        if end == L:
            break
        start += stride

    rows = []
    for w in windows:
        scales = {li: damp_scale for li in w}
        with scale_sublayers(model, mlp_scales=scales):
            mf = evaluate_mcq(model, tokenizer, f_items)["acc"]
            mr = evaluate_mcq(model, tokenizer, r_items)["acc"]
            mc = evaluate_mcq(model, tokenizer, c_items)["acc"]
            mppl = evaluate_perplexity(model, tokenizer, l_pass)
        with scale_sublayers(model, attn_scales=scales):
            af = evaluate_mcq(model, tokenizer, f_items)["acc"]
            ar = evaluate_mcq(model, tokenizer, r_items)["acc"]
            ac = evaluate_mcq(model, tokenizer, c_items)["acc"]
            appl = evaluate_perplexity(model, tokenizer, l_pass)
        rows.append({
            "layers": w,
            "center_frac": float(np.mean(w) / max(1, L - 1)),
            "mlp_dF": round(mf - base_f, 4),
            "mlp_dR": round(mr - base_r, 4),
            "mlp_dCconf": round(mc - base_c, 4),
            "mlp_ppl_ratio": round(mppl / max(base_ppl, 1e-6), 4),
            "attn_dF": round(af - base_f, 4),
            "attn_dR": round(ar - base_r, 4),
            "attn_dCconf": round(ac - base_c, 4),
            "attn_ppl_ratio": round(appl / max(base_ppl, 1e-6), 4),
            # DB specificity: how much more MLP damping hurts F than R/C_conf
            "mlp_db_spec": round((base_f - mf) - 0.5 * ((base_r - mr) + (base_c - mc)), 4),
        })

    # Choose empirical L_DB as contiguous band covering top ~25-35% DB-specific windows
    best_win = max(rows, key=lambda x: x["mlp_db_spec"])
    top_wins = sorted(rows, key=lambda x: x["mlp_db_spec"], reverse=True)
    db_layer_set = set()
    for tw in top_wins:
        if tw["mlp_db_spec"] > 0 and len(db_layer_set) < max(4, int(round(L * 0.35))):
            db_layer_set.update(tw["layers"])
    if not db_layer_set:
        db_layer_set = set(range(L // 4, (3 * L) // 4))

    return {
        "base": {"F_acc": base_f, "R_acc": base_r, "C_conf_acc": base_c, "L_ppl": base_ppl},
        "window": window,
        "damp_scale": damp_scale,
        "rows": rows,
        "best_window": best_win["layers"],
        "empirical_db_layers": sorted(db_layer_set),
    }


def compute_subtype_overlap_matrix(
    model: Any,
    eval_acts: Dict[str, Dict[str, Dict[int, np.ndarray]]],
    bench: Dict[str, Any],
    num_layers: int,
    *,
    top_frac: float = 0.10,
) -> Dict[str, Any]:
    """Formalism F5 (P5.1): Subtype top-k pullback MLP channel Jaccard overlap matrix.

    Tests whether `R` behaves as one monolithic Core (high within-R overlap, low R-vs-F)
    or a Library of separable Circuits (distinct clusters across R subtypes).
    """
    from .hooks import compute_channel_norms, compute_down_pullback_gram

    # Precompute pullback channel norms per layer
    pb_norms = {}
    for li in range(num_layers):
        G = compute_down_pullback_gram(model, li)
        pb_norms[li] = compute_channel_norms(model, li, G_pull=G).cpu().numpy().astype(np.float64)

    # Slice indices per subtype within EVAL
    def _subtype_idxs(regime: str, subtype: str) -> List[int]:
        return [i for i, it in enumerate(bench[f"{regime}_eval"]) if it.subtype == subtype]

    subtype_specs = [
        ("F_capital", "F", _subtype_idxs("F", "capital")),
        ("F_element", "F", _subtype_idxs("F", "element")),
        ("F_general", "F", _subtype_idxs("F", "general")),
        ("R_arith", "R", _subtype_idxs("R", "arithmetic")),
        ("R_syll", "R", _subtype_idxs("R", "syllogism")),
        ("R_order", "R", _subtype_idxs("R", "ordering")),
        ("R_bool", "R", _subtype_idxs("R", "boolean")),
        ("C_conf", "C_conf", list(range(len(bench["C_conf_eval"])))),
        ("L", "L", list(range(len(bench["L_eval"])))),
    ]

    # Build flat boolean top-k mask per subtype across all layers
    masks: Dict[str, np.ndarray] = {}
    names = [s[0] for s in subtype_specs]
    for name, reg, idxs in subtype_specs:
        if not idxs:
            continue
        layer_masks = []
        for li in range(num_layers):
            a = eval_acts[reg]["mlp_act"][li][idxs]
            rms = np.sqrt(np.mean(a.astype(np.float64) ** 2, axis=0))
            sc = rms * pb_norms[li]
            k = max(1, int(round(len(sc) * top_frac)))
            m = np.zeros(len(sc), dtype=bool)
            m[np.argsort(sc)[-k:]] = True
            layer_masks.append(m)
        masks[name] = np.concatenate(layer_masks, axis=0)

    n = len(names)
    mat = np.zeros((n, n), dtype=np.float64)
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            inter = int(np.sum(masks[ni] & masks[nj]))
            union = int(np.sum(masks[ni] | masks[nj]))
            mat[i, j] = inter / max(1, union)

    # Summary statistics: within-F, within-R, R-vs-F cross
    def _pair_mean(group_a: Sequence[str], group_b: Sequence[str], off_diag: bool = False) -> float:
        vals = []
        for ga in group_a:
            for gb in group_b:
                if off_diag and ga == gb:
                    continue
                vals.append(mat[names.index(ga), names.index(gb)])
        return float(np.mean(vals)) if vals else 0.0

    f_grp = ["F_capital", "F_element", "F_general"]
    r_grp = ["R_arith", "R_syll", "R_order", "R_bool"]
    return {
        "labels": names,
        "top_frac": top_frac,
        "jaccard": np.round(mat, 4).tolist(),
        "mean_within_F": round(_pair_mean(f_grp, f_grp, off_diag=True), 4),
        "mean_within_R": round(_pair_mean(r_grp, r_grp, off_diag=True), 4),
        "mean_R_vs_F": round(_pair_mean(r_grp, f_grp, off_diag=False), 4),
        "mean_R_vs_L": round(_pair_mean(r_grp, ["L"], off_diag=False), 4),
        "mean_F_vs_L": round(_pair_mean(f_grp, ["L"], off_diag=False), 4),
    }


def probe_activation_atlas(model: Any, tokenizer: Any, bench: Dict[str, Any], *, run_causal_scan: bool = True) -> Dict[str, Any]:
    """High-level user operator: run full Part (1) activation & causal atlas."""
    dims = get_model_dims(model)
    L = dims["num_layers"]
    cal_acts: Dict[str, Any] = {}
    eval_acts: Dict[str, Any] = {}
    for r in ("F", "R", "C_cons", "C_conf"):
        cal_acts[r] = collect_prompt_activations(model, tokenizer, [it.prompt for it in bench[f"{r}_cal"]], token_slice="last")
        eval_acts[r] = collect_prompt_activations(model, tokenizer, [it.prompt for it in bench[f"{r}_eval"]], token_slice="last")
    cal_acts["L"] = collect_prompt_activations(model, tokenizer, bench["L_cal"], token_slice="last")
    eval_acts["L"] = collect_prompt_activations(model, tokenizer, bench["L_eval"], token_slice="last")

    gp = analyze_geometry_and_probes(cal_acts, eval_acts, L)
    h0 = analyze_channel_entropy_h0(eval_acts, L)
    overlap = compute_subtype_overlap_matrix(model, eval_acts, bench, L, top_frac=0.10)
    win = max(2, L // 8)
    stride = max(2, L // 10) if L <= 28 else max(3, L // 8)
    causal = run_causal_window_scan(model, tokenizer, bench, window=win, stride=stride, damp_scale=0.0, split="cal") if run_causal_scan else None
    return {
        "dims": dims,
        "geometry": gp["geometry"],
        "probes": gp["probes"],
        "entropy_h0": h0,
        "subtype_overlap": overlap,
        "causal_scan": causal,
    }
