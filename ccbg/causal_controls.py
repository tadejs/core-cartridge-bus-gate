"""Matched-norm orthogonal causal controls and common-mode machinery checks.

Implements the self-falsifying causal verification methodology highlighted in
Autobrane v0.2 (xi_0004 epiphenomenon falsification) and adapted to CCBG's
subspace probes, provenance gates, steering vectors, and mid-layer MLP cartridges:

  1. Matched-Norm Orthogonal Random Control (`matched_norm_orthogonal_control`):
     Compares the next-token output KL divergence KL(p_clean || p_intervened) of a
     target subspace/direction/cartridge intervention against M >= 16 deterministic
     random controls that are strictly orthogonal to the claimed direction/subspace
     (Q^T Q_perp = 0) and matched to the exact per-token L2 perturbation norm
     (||delta_perp||_2 == ||delta_target||_2). Reports KL ratio vs. median control,
     exact Monte Carlo permutation p-value, prompt-level Wilcoxon signed-rank
     p-value, and the >= 2.0x causal necessity gate.

  2. Always-On Common-Mode Machinery Alignment (`compute_common_mode_alignment`):
     Checks whether a claimed subspace/direction aligns with the neutral-prose
     mean residual vector or top-1 uncentered common-mode carrier (excluding pos-0
     BOS attention sinks), flagging >60% alignment as an always-on machinery carrier.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import wilcoxon

from .env import get_model_device, get_transformer_layers
from .operators import DBCartridge, transplant_db


def _as_orthonormal_basis(Q: torch.Tensor) -> torch.Tensor:
    """Convert a 1-D vector (d,) or 2-D matrix (d, k) into a float32 orthonormal basis (d, k)."""
    t = Q.detach().float().cpu()
    if t.ndim == 1:
        t = t.unsqueeze(-1)
    if t.ndim != 2:
        raise ValueError(f"Expected 1-D or 2-D basis tensor, got shape {tuple(t.shape)}")
    d, k = t.shape
    if k <= 0 or k >= d:
        raise ValueError(f"Basis rank k={k} must satisfy 1 <= k < d={d}")
    q_orth, _ = torch.linalg.qr(t, mode="reduced")
    return q_orth


def sample_orthogonal_subspaces(
    Q: torch.Tensor,
    *,
    n_controls: int = 16,
    seed: int = 7,
) -> Tuple[List[torch.Tensor], float]:
    """Sample `n_controls` deterministic orthonormal bases strictly orthogonal to `Q`.

    Uses double Gram-Schmidt projection onto span(Q)^perp followed by reduced QR so
    max |Q^T Q_perp| < 1e-6 even in high dimensions.
    """
    q_base = _as_orthonormal_basis(Q)
    d, k = q_base.shape
    if 2 * k > d:
        raise ValueError(f"Cannot sample orthogonal rank-{k} subspace in R^{d}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    controls: List[torch.Tensor] = []
    max_orth_err = 0.0
    for _ in range(int(n_controls)):
        g = torch.randn((d, k), generator=gen, dtype=torch.float32)
        # Double projection for floating-point stability
        g = g - q_base @ (q_base.T @ g)
        g = g - q_base @ (q_base.T @ g)
        q_perp, _ = torch.linalg.qr(g, mode="reduced")
        # Final polish in case QR introduced tiny drift
        q_perp = q_perp - q_base @ (q_base.T @ q_perp)
        q_perp, _ = torch.linalg.qr(q_perp, mode="reduced")
        err = float((q_base.T @ q_perp).abs().max().item())
        max_orth_err = max(max_orth_err, err)
        controls.append(q_perp)
    return controls, max_orth_err


def make_matched_norm_orthogonal_delta(
    delta: torch.Tensor,
    *,
    basis_to_avoid: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, float, float]:
    """Create a random perturbation strictly orthogonal to `delta` (and `basis_to_avoid`)
    with identical per-token L2 norm along the last dimension.

    Returns (delta_perp, max_orth_cos, max_norm_rel_err).
    """
    d_f = delta.detach().float().cpu()
    orig_shape = d_f.shape
    d_dim = orig_shape[-1]
    flat = d_f.reshape(-1, d_dim)  # (N, d)
    n_tok = flat.shape[0]
    norms = torch.linalg.norm(flat, dim=-1, keepdim=True)  # (N, 1)

    if generator is None:
        generator = torch.Generator(device="cpu").manual_seed(7)
    rand = torch.randn((n_tok, d_dim), generator=generator, dtype=torch.float32)

    q_avoid = _as_orthonormal_basis(basis_to_avoid) if basis_to_avoid is not None else None
    if q_avoid is not None:
        rand = rand - (rand @ q_avoid) @ q_avoid.T
        rand = rand - (rand @ q_avoid) @ q_avoid.T

    # Project out span(Q, unit_d) cleanly: orthogonalize unit_d against Q first so projections commute
    nonzero = (norms.squeeze(-1) > eps)
    unit_d = torch.zeros_like(flat)
    if bool(nonzero.any()):
        unit_d[nonzero] = flat[nonzero] / norms[nonzero]
        if q_avoid is not None:
            # Orthogonal component of unit_d perpendicular to Q
            u_rem = unit_d[nonzero] - (unit_d[nonzero] @ q_avoid) @ q_avoid.T
            u_rem_norm = torch.linalg.norm(u_rem, dim=-1, keepdim=True)
            has_rem = u_rem_norm.squeeze(-1) > 1e-7
            u_orth = torch.zeros_like(u_rem)
            if bool(has_rem.any()):
                u_orth[has_rem] = u_rem[has_rem] / u_rem_norm[has_rem]
            for _ in range(2):
                rand = rand - (rand @ q_avoid) @ q_avoid.T
                r_nz = rand[nonzero]
                dot = (r_nz * u_orth).sum(dim=-1, keepdim=True)
                rand[nonzero] = r_nz - dot * u_orth
        else:
            for _ in range(2):
                dot = (rand * unit_d).sum(dim=-1, keepdim=True)
                rand = rand - dot * unit_d

    r_norms = torch.linalg.norm(rand, dim=-1, keepdim=True).clamp_min(eps)
    out = torch.zeros_like(flat)
    if bool(nonzero.any()):
        out[nonzero] = (rand[nonzero] / r_norms[nonzero]) * norms[nonzero]

    # Diagnostics
    max_orth_cos = 0.0
    max_norm_rel_err = 0.0
    if bool(nonzero.any()):
        out_nz = out[nonzero]
        out_norms = torch.linalg.norm(out_nz, dim=-1, keepdim=True)
        cos_d = ((out_nz / out_norms.clamp_min(eps)) * unit_d[nonzero]).sum(dim=-1).abs().max().item()
        max_orth_cos = max(max_orth_cos, float(cos_d))
        if q_avoid is not None:
            cos_q = ((out_nz / out_norms.clamp_min(eps)) @ q_avoid).abs().max().item()
            max_orth_cos = max(max_orth_cos, float(cos_q))
        rel_err = ((out_norms - norms[nonzero]).abs() / norms[nonzero]).max().item()
        max_norm_rel_err = float(rel_err)

    return out.reshape(orig_shape), max_orth_cos, max_norm_rel_err


def compute_next_token_kl(clean_logits: torch.Tensor, intervened_logits: torch.Tensor) -> float:
    """Compute exact float64 forward KL(p_clean || p_intervened) for 1-D logit vectors."""
    c = clean_logits.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    q = intervened_logits.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
    log_p = F.log_softmax(c, dim=-1)
    log_q = F.log_softmax(q, dim=-1)
    p = torch.exp(log_p)
    kl = float(torch.sum(p * (log_p - log_q)).item())
    return max(0.0, kl)


def _summarize_kl_controls(
    target_kls: Sequence[float],
    ctrl_kls_by_control: Sequence[Sequence[float]],
    *,
    gate_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Summarize target KL vs. M matched-norm orthogonal random controls."""
    t_arr = np.asarray(target_kls, dtype=np.float64)  # (N_prompts,)
    c_mat = np.asarray(ctrl_kls_by_control, dtype=np.float64)  # (M, N_prompts)
    m_ctrls = int(c_mat.shape[0])
    n_prompts = int(t_arr.shape[0])

    t_mean = float(np.mean(t_arr))
    t_median = float(np.median(t_arr))
    ctrl_means = c_mat.mean(axis=1)  # (M,)
    ctrl_median_of_means = float(np.median(ctrl_means))
    ctrl_mean_of_means = float(np.mean(ctrl_means))
    ctrl_std_of_means = float(np.std(ctrl_means))
    ctrl_p95_of_means = float(np.percentile(ctrl_means, 95))

    # Ratio of mean KLs (standard Autobrane ratio) and prompt-wise median ratio
    denom_med = max(ctrl_median_of_means, 1e-12)
    denom_mean = max(ctrl_mean_of_means, 1e-12)
    kl_ratio_median = float(t_mean / denom_med)
    kl_ratio_mean = float(t_mean / denom_mean)

    prompt_ctrl_medians = np.median(c_mat, axis=0)  # (N_prompts,)
    prompt_ratios = t_arr / np.maximum(prompt_ctrl_medians, 1e-12)
    prompt_ratio_median = float(np.median(prompt_ratios))

    # Exact Monte Carlo permutation p-value across M orthogonal controls
    n_ge = int(np.sum(ctrl_means >= t_mean))
    perm_p = float((1 + n_ge) / (m_ctrls + 1))

    # Prompt-level Wilcoxon signed-rank test (target_i vs median_m(ctrl_{m,i}))
    diffs = t_arr - prompt_ctrl_medians
    if n_prompts >= 5 and np.any(np.abs(diffs) > 1e-15):
        try:
            stat = wilcoxon(diffs, alternative="greater")
            wilcoxon_p = float(stat.pvalue)
        except Exception:
            wilcoxon_p = 1.0
    else:
        wilcoxon_p = 1.0

    return {
        "n_prompts": n_prompts,
        "n_controls": m_ctrls,
        "kl_target_mean": round(t_mean, 6),
        "kl_target_median": round(t_median, 6),
        "kl_ctrl_median": round(ctrl_median_of_means, 6),
        "kl_ctrl_mean": round(ctrl_mean_of_means, 6),
        "kl_ctrl_std": round(ctrl_std_of_means, 6),
        "kl_ctrl_p95": round(ctrl_p95_of_means, 6),
        "kl_ratio_median": round(kl_ratio_median, 3),
        "kl_ratio_mean": round(kl_ratio_mean, 3),
        "prompt_ratio_median": round(prompt_ratio_median, 3),
        "perm_p_value": round(perm_p, 6),
        "wilcoxon_p_value": round(wilcoxon_p, 6),
        "passes_2x_gate": bool(kl_ratio_median >= float(gate_threshold)),
    }


def compute_common_mode_alignment(
    model: nn.Module,
    tok: Any,
    layer_idx: int,
    Q: torch.Tensor,
    prose_prompts: Sequence[str],
    *,
    skip_pos0: bool = True,
    machinery_threshold: float = 0.60,
) -> Dict[str, Any]:
    """Check whether subspace `Q` (d, k) aligns with neutral-prose always-on machinery carriers."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    q_orth = _as_orthonormal_basis(Q)  # (d, k)
    d, k = q_orth.shape

    vecs: List[torch.Tensor] = []

    def _cap(_m: Any, _i: Any, out: Any) -> None:
        t = out[0] if isinstance(out, tuple) else out
        h = t[0].detach().float().cpu()  # (T, d)
        if skip_pos0 and h.shape[0] > 1:
            h = h[1:]
        vecs.append(h)

    handle = all_layers[int(layer_idx)].register_forward_hook(_cap)
    try:
        with torch.no_grad():
            for p in prose_prompts:
                ids = tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
                _ = model(input_ids=ids, use_cache=False)
    finally:
        handle.remove()

    H = torch.cat(vecs, dim=0)  # (N_tok, d)
    n_tok = int(H.shape[0])
    mu = H.mean(dim=0)
    mu_hat = mu / torch.linalg.norm(mu).clamp_min(1e-12)

    # Top-1 uncentered right singular vector (dominant always-on carrier)
    _, s_vals, vh = torch.linalg.svd(H, full_matrices=False)
    u1 = vh[0]
    u1_var_frac = float((s_vals[0] ** 2) / (s_vals ** 2).sum().clamp_min(1e-12))

    align_mean_sq = float(torch.sum((q_orth.T @ mu_hat) ** 2).item())
    align_pc1_sq = float(torch.sum((q_orth.T @ u1) ** 2).item())
    align_mean_cos = float(np.sqrt(max(0.0, align_mean_sq)))
    align_pc1_cos = float(np.sqrt(max(0.0, align_pc1_sq)))

    # Per-token energy fraction captured by Q vs isotropic expectation k/d
    proj_e = torch.sum((H @ q_orth) ** 2, dim=-1)
    tot_e = torch.sum(H ** 2, dim=-1).clamp_min(1e-12)
    prose_energy_frac = float((proj_e / tot_e).mean().item())
    iso_expected = float(k / d)
    energy_ratio = float(prose_energy_frac / max(iso_expected, 1e-12))

    return {
        "layer": int(layer_idx),
        "subspace_k": int(k),
        "hidden_size": int(d),
        "n_prose_tokens": n_tok,
        "pc1_energy_frac": round(u1_var_frac, 4),
        "align_mean_sq": round(align_mean_sq, 6),
        "align_mean_cos": round(align_mean_cos, 4),
        "align_pc1_sq": round(align_pc1_sq, 6),
        "align_pc1_cos": round(align_pc1_cos, 4),
        "prose_energy_frac": round(prose_energy_frac, 6),
        "isotropic_expected": round(iso_expected, 6),
        "energy_ratio_vs_isotropic": round(energy_ratio, 3),
        "is_machinery_carrier": bool(max(align_mean_sq, align_pc1_sq) > float(machinery_threshold)),
    }


def _forward_last_logits(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    return out.logits[0, -1, :].detach().float().cpu()


def matched_norm_orthogonal_control(
    model: nn.Module,
    tok: Any,
    layer_idx: int,
    Q: torch.Tensor,
    prompts: Sequence[str],
    *,
    mode: Literal["knockout", "interchange", "steer"] = "knockout",
    source_prompts: Optional[Sequence[str]] = None,
    eval_token_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    alpha: float = 1.0,
    n_controls: int = 16,
    seed: int = 7,
    extra_hook_factory: Optional[Callable[[], Any]] = None,
) -> Dict[str, Any]:
    """Run matched-norm orthogonal random control for a subspace/direction intervention.

    Modes:
      - `knockout`: h_last <- h_last - Q Q^T h_last vs. M norm-matched -Q_perp Q_perp^T h_last.
      - `interchange`: h_b <- h_b + Q Q^T (h_s - h_b) vs. M norm-matched Q_perp Q_perp^T (h_s - h_b).
      - `steer`: h_last <- h_last + alpha * q vs. M norm-matched alpha * q_perp (rank-1).
    """
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    q_orth = _as_orthonormal_basis(Q)
    q_dev = q_orth.to(device=dev, dtype=torch.float32)

    controls, max_orth_err = sample_orthogonal_subspaces(q_orth, n_controls=n_controls, seed=seed)
    ctrl_devs = [c.to(device=dev, dtype=torch.float32) for c in controls]

    encoded = [tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev) for p in prompts]

    # Capture clean logits and source hidden states (if interchange)
    src_hs: List[Optional[torch.Tensor]] = [None] * len(prompts)
    if mode == "interchange":
        if source_prompts is None or len(source_prompts) != len(prompts):
            raise ValueError("interchange mode requires source_prompts matching prompts length")
        for i, sp in enumerate(source_prompts):
            s_ids = tok.encode(sp, return_tensors="pt", add_special_tokens=True).to(dev)
            cap: Dict[str, torch.Tensor] = {}

            def _cap_s(_m: Any, _i: Any, out: Any) -> None:
                t = out[0] if isinstance(out, tuple) else out
                cap["h"] = t[:, -1, :].detach().float().clone()

            h = all_layers[int(layer_idx)].register_forward_hook(_cap_s)
            try:
                _ = _forward_last_logits(model, s_ids)
            finally:
                h.remove()
            src_hs[i] = cap["h"]

    clean_logits: List[torch.Tensor] = []
    for ids in encoded:
        if extra_hook_factory is not None:
            with extra_hook_factory():
                clean_logits.append(_forward_last_logits(model, ids))
        else:
            clean_logits.append(_forward_last_logits(model, ids))

    def _run_one_basis(
        basis_dev: torch.Tensor,
        *,
        norm_targets: Optional[List[float]] = None,
    ) -> Tuple[List[float], List[float], Optional[float], float]:
        kls: List[float] = []
        delta_norms: List[float] = []
        hits = 0
        max_nerr = 0.0
        for i, ids in enumerate(encoded):
            rec: Dict[str, float] = {}

            def _hook(_m: Any, _i: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                hb = h2[:, -1, :].float()
                if mode == "knockout":
                    delta = -((hb @ basis_dev) @ basis_dev.T)
                elif mode == "interchange":
                    hs_i = src_hs[i]
                    assert hs_i is not None
                    delta = ((hs_i - hb) @ basis_dev) @ basis_dev.T
                elif mode == "steer":
                    v = basis_dev[:, 0].unsqueeze(0)
                    delta = float(alpha) * v
                else:
                    raise ValueError(f"Unknown mode={mode!r}")

                d_norm = float(torch.linalg.norm(delta, dim=-1).item())
                if norm_targets is not None:
                    tgt_n = norm_targets[i]
                    if tgt_n <= 1e-12:
                        delta = torch.zeros_like(delta)
                        d_norm = 0.0
                    else:
                        if d_norm <= 1e-12:
                            delta = basis_dev[:, 0].unsqueeze(0) * tgt_n
                        else:
                            delta = delta * (tgt_n / d_norm)
                        d_norm = float(torch.linalg.norm(delta, dim=-1).item())
                        rec["nerr"] = abs(d_norm - tgt_n) / tgt_n
                rec["norm"] = d_norm
                h2[:, -1, :] = (hb + delta).to(h2.dtype)
                return (h2,) + out[1:] if isinstance(out, tuple) else h2

            hh = all_layers[int(layer_idx)].register_forward_hook(_hook)
            try:
                if extra_hook_factory is not None:
                    with extra_hook_factory():
                        lg = _forward_last_logits(model, ids)
                else:
                    lg = _forward_last_logits(model, ids)
            finally:
                hh.remove()

            kls.append(compute_next_token_kl(clean_logits[i], lg))
            delta_norms.append(rec.get("norm", 0.0))
            max_nerr = max(max_nerr, rec.get("nerr", 0.0))
            if eval_token_pairs is not None:
                tgt_id, opp_id = eval_token_pairs[i]
                hits += int(lg[tgt_id].item() > lg[opp_id].item())

        acc = (hits / max(1, len(encoded))) if eval_token_pairs is not None else None
        return kls, delta_norms, acc, max_nerr

    target_kls, target_norms, target_acc, _ = _run_one_basis(q_dev, norm_targets=None)
    ctrl_kls_all: List[List[float]] = []
    ctrl_accs: List[float] = []
    max_norm_rel_err = 0.0
    for c_dev in ctrl_devs:
        ckls, _, cacc, nerr = _run_one_basis(c_dev, norm_targets=target_norms)
        ctrl_kls_all.append(ckls)
        if cacc is not None:
            ctrl_accs.append(cacc)
        max_norm_rel_err = max(max_norm_rel_err, nerr)

    summary = _summarize_kl_controls(target_kls, ctrl_kls_all)
    summary.update({
        "mode": mode,
        "layer": int(layer_idx),
        "subspace_k": int(q_orth.shape[1]),
        "mean_delta_norm": round(float(np.mean(target_norms)), 4),
        "max_orth_err": round(float(max_orth_err), 8),
        "max_norm_rel_err": round(float(max_norm_rel_err), 8),
    })
    if target_acc is not None:
        summary["target_flip_acc"] = round(float(target_acc), 4)
        summary["ctrl_flip_acc_mean"] = round(float(np.mean(ctrl_accs)), 4)
        summary["ctrl_flip_acc_max"] = round(float(np.max(ctrl_accs)), 4)
    return summary


def evaluate_multilayer_steering_control(
    model: nn.Module,
    tok: Any,
    layer_directions: Dict[int, torch.Tensor],
    prompts: Sequence[str],
    *,
    alpha: float = 2.0,
    n_controls: int = 16,
    seed: int = 7,
) -> Dict[str, Any]:
    """Matched-norm orthogonal control for a multi-layer steering vector (e.g. ClauseAbstentionSteerer)."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    layers_sorted = sorted(layer_directions.keys())

    target_vecs: Dict[int, torch.Tensor] = {}
    ctrl_vecs: List[Dict[int, torch.Tensor]] = [{} for _ in range(int(n_controls))]
    max_orth_err = 0.0
    for li in layers_sorted:
        q_i = _as_orthonormal_basis(layer_directions[li])  # (d, 1)
        target_vecs[li] = q_i[:, 0].to(device=dev, dtype=torch.float32)
        ctrls_i, oerr = sample_orthogonal_subspaces(q_i, n_controls=n_controls, seed=seed + 101 * li)
        max_orth_err = max(max_orth_err, oerr)
        for m in range(int(n_controls)):
            ctrl_vecs[m][li] = ctrls_i[m][:, 0].to(device=dev, dtype=torch.float32)

    encoded = [tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev) for p in prompts]
    clean_logits = [_forward_last_logits(model, ids) for ids in encoded]

    def _run_vecs(vmap: Dict[int, torch.Tensor]) -> List[float]:
        kls: List[float] = []
        for i, ids in enumerate(encoded):
            handles = []
            for li in layers_sorted:
                v_t = vmap[li]

                def _sh(_m: Any, _i: Any, out: Any, vec: torch.Tensor = v_t) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    h2 = h.clone()
                    h2[:, -1, :] = h2[:, -1, :] + (float(alpha) * vec).to(h2.dtype)
                    return (h2,) + out[1:] if isinstance(out, tuple) else h2

                handles.append(all_layers[li].register_forward_hook(_sh))
            try:
                lg = _forward_last_logits(model, ids)
            finally:
                for h in handles:
                    h.remove()
            kls.append(compute_next_token_kl(clean_logits[i], lg))
        return kls

    target_kls = _run_vecs(target_vecs)
    ctrl_kls_all = [_run_vecs(ctrl_vecs[m]) for m in range(int(n_controls))]
    summary = _summarize_kl_controls(target_kls, ctrl_kls_all)
    summary.update({
        "mode": "multilayer_steer",
        "layers": layers_sorted,
        "alpha": float(alpha),
        "max_orth_err": round(float(max_orth_err), 8),
        "max_norm_rel_err": 0.0,  # All vectors unit-normalized with identical alpha
    })
    return summary


def evaluate_cartridge_orthogonal_control(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    prompts: Sequence[str],
    *,
    target_first_token_ids: Optional[Sequence[int]] = None,
    n_controls: int = 16,
    seed: int = 7,
) -> Dict[str, Any]:
    """Compare mounted `gate_up_down` cartridge MLP writes against M per-token, per-layer
    matched-norm orthogonal random residual deltas across `cartridge.layers`.

    Verifies exact replay parity (injecting captured Delta_h reproduces mounted logits)
    and zero weight mutation (`restore_diff == 0.0`).
    """
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    band_layers = sorted(int(li) for li in cartridge.layers)

    # Snapshot one weight tensor before/after to assert restore_diff == 0.0
    w_ref_before = all_layers[band_layers[0]].mlp.down_proj.weight.detach().float().cpu().clone()

    encoded = [tok.encode(p, return_tensors="pt", add_special_tokens=True).to(dev) for p in prompts]

    # 1. Clean logits
    clean_logits = [_forward_last_logits(model, ids) for ids in encoded]

    # 2. Mounted pass: capture mounted logits AND exact per-layer MLP delta = mlp_mounted(u) - mlp_base(u)
    # Using inputs to each layer's MLP during the mounted forward pass gives the exact additive
    # write entering the residual stream at each layer.
    mounted_logits: List[torch.Tensor] = []
    mounted_deltas_per_prompt: List[Dict[int, torch.Tensor]] = []
    mounted_u_per_prompt: List[Dict[int, torch.Tensor]] = []
    mounted_mlp_out_per_prompt: List[Dict[int, torch.Tensor]] = []

    with transplant_db(model, cartridge, scale=1.0):
        for ids in encoded:
            u_cap: Dict[int, torch.Tensor] = {}
            y_cap: Dict[int, torch.Tensor] = {}
            handles = []
            for li in band_layers:
                def _cap_mlp(_m: Any, inp: Any, out: Any, idx: int = li) -> None:
                    u_cap[idx] = inp[0].detach().clone()
                    y_cap[idx] = out.detach().float().cpu().clone()
                handles.append(all_layers[li].mlp.register_forward_hook(_cap_mlp))
            try:
                lg = _forward_last_logits(model, ids)
            finally:
                for h in handles:
                    h.remove()
            mounted_logits.append(lg)
            mounted_u_per_prompt.append(u_cap)
            mounted_mlp_out_per_prompt.append(y_cap)

    # Verify zero weight mutation after unmounting
    w_ref_after = all_layers[band_layers[0]].mlp.down_proj.weight.detach().float().cpu()
    restore_diff = float((w_ref_after - w_ref_before).abs().max().item())

    # Compute exact base_mlp(u_mounted) on the restored frozen Core to isolate exact per-layer Delta_h
    max_replay_logit_diff = 0.0
    delta_norms_last: List[float] = []
    for i, ids in enumerate(encoded):
        dmap: Dict[int, torch.Tensor] = {}
        with torch.no_grad():
            for li in band_layers:
                y_base = all_layers[li].mlp(mounted_u_per_prompt[i][li]).detach().float().cpu()
                delta_l = mounted_mlp_out_per_prompt[i][li] - y_base  # (1, T, d)
                dmap[li] = delta_l
        mounted_deltas_per_prompt.append(dmap)
        last_n = float(np.mean([float(torch.linalg.norm(dmap[li][0, -1, :]).item()) for li in band_layers]))
        delta_norms_last.append(last_n)

        # Verify exact replay parity on prompt 0..min(3, N)
        if i < 4:
            handles = []
            for li in band_layers:
                d_dev = dmap[li].to(device=dev)

                def _add_d(_m: Any, _inp: Any, out: Any, d_t: torch.Tensor = d_dev) -> Any:
                    return out + d_t.to(out.dtype)

                handles.append(all_layers[li].mlp.register_forward_hook(_add_d))
            try:
                replay_lg = _forward_last_logits(model, ids)
            finally:
                for h in handles:
                    h.remove()
            max_replay_logit_diff = max(
                max_replay_logit_diff,
                float((replay_lg - mounted_logits[i]).abs().max().item()),
            )

    # 3. Target KLs + target-token log-prob lift
    target_kls = [compute_next_token_kl(clean_logits[i], mounted_logits[i]) for i in range(len(encoded))]
    target_lp_lifts: List[float] = []
    if target_first_token_ids is not None:
        for i, tid in enumerate(target_first_token_ids):
            lp_clean = float(F.log_softmax(clean_logits[i].double(), dim=-1)[tid].item())
            lp_mnt = float(F.log_softmax(mounted_logits[i].double(), dim=-1)[tid].item())
            target_lp_lifts.append(lp_mnt - lp_clean)

    # 4. M matched-norm orthogonal random delta controls across all band layers
    ctrl_kls_all: List[List[float]] = []
    ctrl_lp_lifts_all: List[List[float]] = []
    max_orth_cos = 0.0
    max_norm_rel_err = 0.0
    for m in range(int(n_controls)):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1009 * (m + 1))
        kls_m: List[float] = []
        lps_m: List[float] = []
        for i, ids in enumerate(encoded):
            handles = []
            for li in band_layers:
                d_perp, ocos, nerr = make_matched_norm_orthogonal_delta(
                    mounted_deltas_per_prompt[i][li],
                    generator=gen,
                )
                max_orth_cos = max(max_orth_cos, ocos)
                max_norm_rel_err = max(max_norm_rel_err, nerr)
                d_perp_dev = d_perp.to(device=dev)

                def _add_p(_m: Any, _inp: Any, out: Any, d_t: torch.Tensor = d_perp_dev) -> Any:
                    return out + d_t.to(out.dtype)

                handles.append(all_layers[li].mlp.register_forward_hook(_add_p))
            try:
                lg_m = _forward_last_logits(model, ids)
            finally:
                for h in handles:
                    h.remove()
            kls_m.append(compute_next_token_kl(clean_logits[i], lg_m))
            if target_first_token_ids is not None:
                tid = target_first_token_ids[i]
                lp_clean = float(F.log_softmax(clean_logits[i].double(), dim=-1)[tid].item())
                lp_m = float(F.log_softmax(lg_m.double(), dim=-1)[tid].item())
                lps_m.append(lp_m - lp_clean)
        ctrl_kls_all.append(kls_m)
        if target_first_token_ids is not None:
            ctrl_lp_lifts_all.append(lps_m)

    summary = _summarize_kl_controls(target_kls, ctrl_kls_all)
    summary.update({
        "mode": "cartridge_band_delta",
        "layers": band_layers,
        "mean_last_tok_delta_norm": round(float(np.mean(delta_norms_last)), 4),
        "max_replay_logit_diff": round(float(max_replay_logit_diff), 6),
        "max_orth_cos": round(float(max_orth_cos), 8),
        "max_norm_rel_err": round(float(max_norm_rel_err), 8),
        "restore_diff": round(float(restore_diff), 8),
    })
    if target_first_token_ids is not None:
        summary["target_logprob_lift_mean"] = round(float(np.mean(target_lp_lifts)), 4)
        summary["ctrl_logprob_lift_median"] = round(
            float(np.median([np.mean(x) for x in ctrl_lp_lifts_all])), 4
        )
    return summary
