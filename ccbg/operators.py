"""Reusable Model & Text Manipulation Operators for Reasoning Core + Facts DB.

Model operators:
  - score_channels()         : Loudness / Local-L2 / Pullback channel energy profiles
  - combine_profiles()       : Linear & subtractive neuron algebra
  - carve_core()             : Formalism F2 zero-SGD channel carving (+ optional ridge refit)
  - compute_db_subspace()    : Formalism F3 generalized-eigenvector DB subspace extraction
  - erase_db_subspace()      : Orthogonal DB erasure (I - alpha U U^T) W_down
  - project_keep_subspace()  : Naive Keep-Projection (tests Cale Address-vs-Contents failure)
  - damp_db_layers()         : Formalism F1 layer/module damping operator
  - build_kv_ridge_db()      : Transplant T1 zero-SGD nullspace-protected KV ridge DB cartridge
  - build_mlp_db_cartridge() : Transplant T2 frozen-Core low-rank MLP DB cartridge
  - transplant_db()          : Reversible context-manager attaching/hot-swapping DB cartridges

Text operators:
  - fit_epistemic_sensor()         : Fits calibrated U_DB(x) probe distinguishing DB vs Core
  - epistemic_score()              : Scores arbitrary input text -> U_DB in [0, 1]
  - abstain_or_answer()            : Epistemically honest generation wrapper
  - compute_mode_steering_vectors(): Builds Contextual vs Parametric residual steering vectors
  - steer_generate()               : Text generation steered between Core/Context and DB/Recall
"""
from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .benchmarks import detect_repetition_loop
from .env import get_model_device, get_model_dims, get_transformer_layers
from .hooks import (
    ActivationCache,
    add_residual_steering,
    collect_prompt_activations,
    compute_channel_norms,
    compute_down_pullback_gram,
)


# ---------------------------------------------------------------------------
# Weight snapshot / restore utilities (zero-copy-overhead cloning for sweeps)
# ---------------------------------------------------------------------------

MLP_ARCH_PROJS: Dict[str, Tuple[str, ...]] = {
    "down_only": ("down_proj",),
    "up_down": ("up_proj", "down_proj"),
    "gate_up_down": ("gate_proj", "up_proj", "down_proj"),
}
DEFAULT_CARTRIDGE_ARCH: str = "gate_up_down"


def snapshot_mlp_down_weights(model: Any, layers: Optional[Sequence[int]] = None) -> Dict[int, torch.Tensor]:
    all_layers = get_transformer_layers(model)
    idxs = list(range(len(all_layers))) if layers is None else list(layers)
    return {li: all_layers[li].mlp.down_proj.weight.detach().cpu().clone() for li in idxs}


def restore_mlp_down_weights(model: Any, snap: Dict[int, torch.Tensor]) -> None:
    all_layers = get_transformer_layers(model)
    with torch.no_grad():
        for li, w in snap.items():
            all_layers[li].mlp.down_proj.weight.copy_(w)


def snapshot_mlp_weights(
    model: Any,
    layers: Optional[Sequence[int]] = None,
    projs: Sequence[str] = ("gate_proj", "up_proj", "down_proj"),
) -> Dict[int, Dict[str, torch.Tensor]]:
    all_layers = get_transformer_layers(model)
    idxs = list(range(len(all_layers))) if layers is None else list(layers)
    out: Dict[int, Dict[str, torch.Tensor]] = {}
    for li in idxs:
        mlp = all_layers[li].mlp
        pmap: Dict[str, torch.Tensor] = {}
        for pr in projs:
            mod = getattr(mlp, pr, None)
            if mod is not None and hasattr(mod, "weight"):
                pmap[pr] = mod.weight.detach().cpu().clone()
        out[li] = pmap
    return out


def restore_mlp_weights(model: Any, snap: Dict[int, Dict[str, torch.Tensor]]) -> None:
    all_layers = get_transformer_layers(model)
    with torch.no_grad():
        for li, pmap in snap.items():
            mlp = all_layers[li].mlp
            for pr, w in pmap.items():
                mod = getattr(mlp, pr)
                mod.weight.copy_(w.to(mod.weight.device, dtype=mod.weight.dtype))


# ---------------------------------------------------------------------------
# 1. Channel Scoring & Neuron Algebra (Formalism F2)
# ---------------------------------------------------------------------------

def score_channels(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    law: str = "pullback",  # "loudness" | "l2" | "pullback"
    layers: Optional[Sequence[int]] = None,
    token_slice: str = "all",
    pullback_grams: Optional[Dict[int, torch.Tensor]] = None,
    max_seq_tokens_for_all: int = 128,
) -> Dict[int, np.ndarray]:
    """Compute per-layer channel energy score E(c) = sqrt(mean(a_c^2 * ||d_c||_G^2))."""
    assert law in ("loudness", "l2", "pullback"), f"Unknown law: {law}"
    all_layers = get_transformer_layers(model)
    idxs = list(range(len(all_layers))) if layers is None else list(layers)

    acts = collect_prompt_activations(
        model, tokenizer, prompts,
        layers=idxs,
        capture_attn=False, capture_mlp_out=False, capture_mlp_u=False, capture_mlp_act=True,
        token_slice=token_slice,
        max_seq_tokens_for_all=max_seq_tokens_for_all,
    )["mlp_act"]

    scores: Dict[int, np.ndarray] = {}
    for li in idxs:
        a = acts[li]
        rms = np.sqrt(np.mean(a.astype(np.float64) ** 2, axis=0))
        if law == "loudness":
            mult = np.ones_like(rms)
        elif law == "l2":
            mult = compute_channel_norms(model, li, G_pull=None).cpu().numpy().astype(np.float64)
        else:
            G = pullback_grams[li] if (pullback_grams and li in pullback_grams) else compute_down_pullback_gram(model, li)
            mult = compute_channel_norms(model, li, G_pull=G).cpu().numpy().astype(np.float64)
        scores[li] = (rms * mult).astype(np.float32)
    return scores


def normalize_profile(profile: Dict[int, np.ndarray], mode: str = "l1") -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    for li, arr in profile.items():
        x = np.maximum(np.asarray(arr, dtype=np.float64), 0.0)
        if mode == "l1":
            denom = float(x.sum())
        elif mode == "rms":
            denom = float(np.sqrt(np.mean(x * x)))
        else:
            raise ValueError(f"Unknown norm mode: {mode}")
        out[li] = (x / denom if denom > 1e-18 else np.zeros_like(x)).astype(np.float64)
    return out


def combine_profiles(
    profiles: Dict[str, Dict[int, np.ndarray]],
    weights: Dict[str, float],
    *,
    norm_mode: str = "l1",
    clamp_zero: bool = True,
) -> Dict[int, np.ndarray]:
    """Programmable neuron algebra: max(0, sum_k w_k * norm(profiles[k]))."""
    assert weights, "Need at least one weight term"
    first_prof = next(iter(profiles.values()))
    layers = sorted(first_prof.keys())
    normed = {k: normalize_profile(profiles[k], mode=norm_mode) for k in weights}
    out: Dict[int, np.ndarray] = {}
    for li in layers:
        acc = np.zeros_like(first_prof[li], dtype=np.float64)
        for k, w in weights.items():
            acc += float(w) * normed[k][li]
        if clamp_zero:
            acc = np.maximum(acc, 0.0)
        out[li] = acc.astype(np.float32)
    return out


def carve_core(
    model: Any,
    profile: Dict[int, np.ndarray],
    keep_ratio: float,
    *,
    layers: Optional[Sequence[int]] = None,
    refit_acts: Optional[Dict[int, np.ndarray]] = None,
    ridge_alpha: float = 5.0,
) -> Dict[int, np.ndarray]:
    """Formalism F2 zero-SGD channel carving (in-place on down_proj; attention untouched).

    If `refit_acts` ({layer: (N, d_ff)}) is supplied, performs strongly ridge-regularized
    closed-form W_down refit over kept channels so retained Core output matches the unpruned
    model's output on `R + L` calibration tokens:
        W_kept_new = (W_full A_full^T) A_kept^T (A_kept A_kept^T + alpha * diag_scale * I)^{-1}
    Returns boolean masks {layer: kept_mask}.
    """
    assert 0.0 < keep_ratio <= 1.0
    all_layers = get_transformer_layers(model)
    idxs = sorted(profile.keys()) if layers is None else list(layers)
    masks: Dict[int, np.ndarray] = {}

    with torch.no_grad():
        for li in idxs:
            sc = np.asarray(profile[li], dtype=np.float64)
            d_ff = len(sc)
            k = max(1, int(round(d_ff * keep_ratio)))
            keep_idx = np.argsort(sc)[-k:]
            mask = np.zeros(d_ff, dtype=bool)
            mask[keep_idx] = True
            masks[li] = mask

            W_down = all_layers[li].mlp.down_proj.weight  # (d, d_ff)
            if refit_acts is not None and li in refit_acts and k < d_ff:
                A = refit_acts[li].astype(np.float32)  # (N, d_ff)
                A_t = torch.from_numpy(A).to(W_down.device)  # (N, d_ff)
                W_f = W_down.detach().float()
                A_k = A_t[:, keep_idx]  # (N, k)
                # Y_target = A @ W_f.T  -> (N, d)
                # Normal eq: (A_k^T A_k + lam I) W_k^T = A_k^T Y_target = A_k^T A W_f^T
                G_kk = A_k.T @ A_k
                diag_mean = float(torch.trace(G_kk).item()) / max(1, k)
                lam = float(ridge_alpha) * max(diag_mean, 1e-6) * 0.01
                G_kk.diagonal().add_(lam)
                rhs = (A_k.T @ A_t) @ W_f.T  # (k, d)
                W_k_new_T = torch.linalg.solve(G_kk, rhs)  # (k, d)
                new_W = torch.zeros_like(W_f)
                new_W[:, keep_idx] = W_k_new_T.T
                W_down.copy_(new_W.to(W_down.dtype))
            else:
                m_t = torch.from_numpy(mask).to(W_down.device, dtype=W_down.dtype)
                W_down.mul_(m_t.unsqueeze(0))
    return masks


# ---------------------------------------------------------------------------
# 2. Contrastive Linear Subspaces (Formalism F3 + Address-vs-Contents test)
# ---------------------------------------------------------------------------

def compute_contrastive_subspace(
    X_target: np.ndarray,
    X_protect: np.ndarray,
    rank_k: int,
    *,
    reg_frac: float = 0.05,
    mode: str = "ged",  # "ged" | "diff" | "target_pca"
) -> np.ndarray:
    """Compute orthonormal (D, k) basis capturing target variance orthogonal to protect.

    mode="ged": Generalized eigenvectors of Sigma_target u = lambda (Sigma_protect + reg I) u,
                then QR-orthonormalized in ambient Euclidean space.
    mode="diff": Top eigenvectors of normalized (Sigma_target - Sigma_protect).
    mode="target_pca": Plain PCA of X_target (ablation).
    """
    Xt = np.asarray(X_target, dtype=np.float64)
    Xp = np.asarray(X_protect, dtype=np.float64)
    Xt = Xt - Xt.mean(axis=0, keepdims=True)
    Xp = Xp - Xp.mean(axis=0, keepdims=True)
    d = Xt.shape[1]
    k = min(int(rank_k), d)

    St = (Xt.T @ Xt) / max(1, len(Xt))
    Sp = (Xp.T @ Xp) / max(1, len(Xp))

    if mode == "target_pca":
        w, V = np.linalg.eigh(St)
        return V[:, np.argsort(w)[::-1][:k]].astype(np.float32)
    if mode == "diff":
        tr_t = max(float(np.trace(St)), 1e-12)
        tr_p = max(float(np.trace(Sp)), 1e-12)
        M = (St / tr_t) - (Sp / tr_p)
        M = 0.5 * (M + M.T)
        w, V = np.linalg.eigh(M)
        return V[:, np.argsort(w)[::-1][:k]].astype(np.float32)

    # Regularized generalized eigenvalue problem via whitening of Sp
    tr_p = max(float(np.trace(Sp)), 1e-12)
    lam = reg_frac * (tr_p / d)
    Sp_r = Sp + lam * np.eye(d)
    wp, Up = np.linalg.eigh(Sp_r)
    wp = np.maximum(wp, 1e-12)
    inv_sqrt = (Up * (1.0 / np.sqrt(wp))) @ Up.T
    M = inv_sqrt @ St @ inv_sqrt
    M = 0.5 * (M + M.T)
    w, V = np.linalg.eigh(M)
    top_idx = np.argsort(w)[::-1][:k]
    U_raw = inv_sqrt @ V[:, top_idx]
    Q, _ = np.linalg.qr(U_raw, mode="reduced")
    return Q[:, :k].astype(np.float32)


def erase_db_subspace(
    model: Any,
    subspaces: Dict[int, np.ndarray],
    *,
    layers: Optional[Sequence[int]] = None,
    alpha: float = 1.0,
) -> None:
    """Orthogonal DB erasure: W_down <- (I - alpha * U U^T) W_down."""
    all_layers = get_transformer_layers(model)
    idxs = sorted(subspaces.keys()) if layers is None else list(layers)
    with torch.no_grad():
        for li in idxs:
            W = all_layers[li].mlp.down_proj.weight.detach().float()
            U = torch.from_numpy(subspaces[li]).float().to(W.device)  # (d, k)
            W_new = W - float(alpha) * (U @ (U.T @ W))
            all_layers[li].mlp.down_proj.weight.copy_(W_new.to(all_layers[li].mlp.down_proj.weight.dtype))


def project_keep_subspace(
    model: Any,
    core_subspaces: Dict[int, np.ndarray],
    *,
    layers: Optional[Sequence[int]] = None,
) -> None:
    """Naive Keep-Projection: W_down <- U_core U_core^T W_down (tests Address-vs-Contents failure!)."""
    all_layers = get_transformer_layers(model)
    idxs = sorted(core_subspaces.keys()) if layers is None else list(layers)
    with torch.no_grad():
        for li in idxs:
            W = all_layers[li].mlp.down_proj.weight.detach().float()
            U = torch.from_numpy(core_subspaces[li]).float().to(W.device)  # (d, k)
            W_new = U @ (U.T @ W)
            all_layers[li].mlp.down_proj.weight.copy_(W_new.to(all_layers[li].mlp.down_proj.weight.dtype))


def damp_db_layers(
    model: Any,
    db_layers: Sequence[int],
    *,
    mlp_scale: float = 0.5,
    attn_scale: float = 1.0,
) -> None:
    """Formalism F1 operator: scale MLP (and optionally Attention) weights on L_DB."""
    all_layers = get_transformer_layers(model)
    with torch.no_grad():
        for li in db_layers:
            if mlp_scale != 1.0:
                all_layers[li].mlp.down_proj.weight.mul_(float(mlp_scale))
            if attn_scale != 1.0:
                all_layers[li].self_attn.o_proj.weight.mul_(float(attn_scale))


# ---------------------------------------------------------------------------
# 3. Transplant Operators: Reversible DB Cartridges (T1 kv_ridge, T2 mlp_db)
# ---------------------------------------------------------------------------

@dataclass
class DBCartridge:
    name: str
    method: str
    layers: List[int]
    deltas: Dict[int, torch.Tensor]  # delta W_down per layer (d, d_ff)
    metadata: Dict[str, Any]
    proj_deltas: Dict[int, Dict[str, torch.Tensor]] = field(default_factory=dict)

    def iter_proj_deltas(self) -> Iterator[Tuple[int, str, torch.Tensor]]:
        """Yield (layer_idx, proj_name, delta_tensor) across all modified MLP projections."""
        if self.proj_deltas:
            for li in sorted(self.proj_deltas.keys()):
                pmap = self.proj_deltas[li]
                for pr, delta in pmap.items():
                    yield int(li), str(pr), delta
        else:
            for li in sorted(self.deltas.keys()):
                yield int(li), "down_proj", self.deltas[li]

    @property
    def target_projs(self) -> Tuple[str, ...]:
        if not self.proj_deltas:
            return ("down_proj",)
        seen: List[str] = []
        for li in sorted(self.proj_deltas.keys()):
            for pr in self.proj_deltas[li].keys():
                if pr not in seen:
                    seen.append(str(pr))
        return tuple(seen) if seen else ("down_proj",)


@contextmanager
def transplant_db(model: Any, cartridge: DBCartridge, *, scale: float = 1.0) -> Iterator[None]:
    """Reversible operator attaching a parametric DB cartridge onto a frozen Core."""
    all_layers = get_transformer_layers(model)
    backups: List[Tuple[int, str, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for li, pr, delta in cartridge.iter_proj_deltas():
                w = getattr(all_layers[li].mlp, pr).weight
                orig_cpu = w.detach().cpu().clone()
                backups.append((li, pr, orig_cpu))
                dw = (float(scale) * delta).to(w.device, dtype=w.dtype)
                w.add_(dw)
        yield
    finally:
        with torch.no_grad():
            for li, pr, orig_cpu in backups:
                w = getattr(all_layers[li].mlp, pr).weight
                w.copy_(orig_cpu.to(w.device, dtype=w.dtype))


def _find_token_span(full_ids: List[int], sub_ids: List[int]) -> Optional[Tuple[int, int]]:
    n, m = len(full_ids), len(sub_ids)
    for i in range(n - m + 1):
        if full_ids[i : i + m] == sub_ids:
            return (i, i + m)
    return None


def build_kv_ridge_db(
    model: Any,
    tokenizer: Any,
    atomic_facts: Sequence[Any],
    db_layers: Sequence[int],
    *,
    core_acts: Optional[Dict[int, np.ndarray]] = None,
    name: str = "kv_ridge_db",
    lam: float = 1.0,
    lam_core: float = 2.0,
    step_scale: float = 0.35,
    n_value_steps: int = 25,
    value_lr: float = 0.15,
) -> DBCartridge:
    """Transplant T1 (Zero-SGD closed-form associative write in Core nullspace).

    For each atomic fact paraphrase:
      1. Captures MLP key vector k = a_mlp(entity_last_token) at each DB layer.
      2. Optimizes a tiny residual target vector z* at the last DB layer (via direct
         LM output loss on the atomic value tokens — zero model parameter gradients!)
         to find the residual update v = z* - z0 that makes the frozen upper Core emit
         the new fact.
      3. Solves closed-form nullspace-protected ridge update spread across `db_layers`:
            Delta W_down = (v / |L_DB|) K^T (K K^T + lam_core C_core + lam I)^{-1}
    """
    layers_sorted = sorted(db_layers)
    last_db = layers_sorted[-1]
    all_layers = get_transformer_layers(model)

    # Collect (prompt_prefix, value_str, entity_str) across paraphrases
    # For each paraphrase ending "... {val}." split right before {val}
    examples: List[Tuple[str, str, str]] = []
    for fact in atomic_facts:
        for sent in fact.paraphrases:
            idx = sent.rfind(fact.value)
            if idx <= 0:
                continue
            prefix = sent[:idx].rstrip()
            examples.append((prefix, fact.value, fact.entity))

    # Extract key vectors at all db_layers (last prompt token) and optimize value vector at last_db
    keys_by_layer: Dict[int, List[torch.Tensor]] = {li: [] for li in layers_sorted}
    vals_last: List[torch.Tensor] = []

    for prefix, val_str, _ent in examples:
        p_ids = tokenizer.encode(prefix, add_special_tokens=True)
        v_ids = tokenizer.encode(" " + val_str, add_special_tokens=False)
        if not v_ids:
            continue
        first_v = v_ids[0]
        ids_t = torch.tensor([p_ids], dtype=torch.long)

        # Capture keys and baseline residual at last_db
        cache = ActivationCache(model, layers=layers_sorted, capture_mlp_act=True, token_slice="last")
        captured_out: Dict[str, torch.Tensor] = {}

        def _cap_out(_m: Any, _i: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            captured_out["h"] = t.detach().float().clone()

        h_out = all_layers[last_db].register_forward_hook(_cap_out)
        with cache:
            _ = model(input_ids=ids_t)
        h_out.remove()

        for li in layers_sorted:
            keys_by_layer[li].append(cache.data["mlp_act"][li].reshape(-1).detach().float())

        # Optimize target delta vector v on the last token residual right after last_db
        d = model.config.hidden_size
        delta_v = torch.zeros((1, 1, d), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([delta_v], lr=value_lr)
        for _ in range(n_value_steps):
            opt.zero_grad()

            def _inject(_m: Any, _i: Any, out: Any) -> Any:
                h = out[0] if isinstance(out, tuple) else out
                h2 = h.clone()
                h2[:, -1:, :] = h2[:, -1:, :] + delta_v.to(h2.dtype)
                return (h2,) + out[1:] if isinstance(out, tuple) else h2

            hh = all_layers[last_db].register_forward_hook(_inject)
            logits = model(input_ids=ids_t).logits[0, -1, :].float()
            hh.remove()
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([first_v])) + 0.05 * (delta_v ** 2).sum()
            loss.backward()
            opt.step()
            from ccbg.env import xla_mark_step
            xla_mark_step(loss.device)

        vals_last.append(delta_v.detach().reshape(-1) * float(step_scale))

    V = torch.stack(vals_last, dim=1)  # (d, N)
    n_l = len(layers_sorted)
    deltas: Dict[int, torch.Tensor] = {}
    for li in layers_sorted:
        K = torch.stack(keys_by_layer[li], dim=1)  # (d_ff, N)
        d_ff = K.shape[0]
        # Solve dual ridge cleanly when core_acts is None, or Sherman-Morrison/primal in float32
        V_l = V / float(n_l)
        if core_acts is not None and li in core_acts:
            C_np = core_acts[li].astype(np.float32)  # (M, d_ff)
            # Fast low-rank / diagonal + full covariance approximation
            # Compute primal covariance A = K K^T + lam_core * (C^T C / M) + lam * I
            # When d_ff is large (>4096), use diagonal Core protection for speed on CPU
            if d_ff <= 3072:
                C_t = torch.from_numpy(C_np)
                C_cov = (C_t.T @ C_t) / max(1, C_t.shape[0])
                diag_scale = float(torch.trace(K @ K.T).item()) / max(1, d_ff)
                c_scale = float(torch.trace(C_cov).item()) / max(1, d_ff)
                A = K @ K.T + float(lam_core) * (diag_scale / max(c_scale, 1e-6)) * C_cov
                A.diagonal().add_(float(lam) * max(diag_scale, 1e-4))
                # Delta W = V_l K^T A^{-1} -> solve A X = K V_l^T
                X = torch.linalg.solve(A, K @ V_l.T)
                deltas[li] = X.T.detach().float()
            else:
                # Diagonal core importance weighting (MEMIT-style C_0^{-1} diag) + dual solve
                c_var = torch.from_numpy(np.mean(C_np ** 2, axis=0) + 1e-4)
                inv_w = 1.0 / (1.0 + float(lam_core) * c_var / c_var.mean())
                Kw = K * inv_w.unsqueeze(1)
                G = K.T @ Kw
                G.diagonal().add_(float(lam) * max(float(torch.trace(G).item()) / max(1, G.shape[0]), 1e-4))
                # Delta W = V_l G^{-1} Kw^T
                Z = torch.linalg.solve(G, V_l.T)  # (N, d)
                deltas[li] = (Z.T @ Kw.T).detach().float()
        else:
            G = K.T @ K
            G.diagonal().add_(float(lam) * max(float(torch.trace(G).item()) / max(1, G.shape[0]), 1e-4))
            Z = torch.linalg.solve(G, V_l.T)
            deltas[li] = (Z.T @ K.T).detach().float()

    return DBCartridge(
        name=name,
        method="kv_ridge",
        layers=layers_sorted,
        deltas=deltas,
        metadata={"n_examples": len(vals_last), "lam": lam, "lam_core": lam_core, "step_scale": step_scale},
    )


def build_mlp_db_cartridge(
    model: Any,
    tokenizer: Any,
    atomic_train_sentences: Sequence[str],
    db_layers: Sequence[int],
    *,
    rank: int = 32,
    epochs: int = 12,
    lr: float = 4e-3,
    weight_decay: float = 1e-2,
    name: str = "mlp_db_cartridge",
    batch_size: int = 12,
    core_reg_prompts: Optional[Sequence[str]] = None,
    core_reg_weight: float = 0.0,
) -> DBCartridge:
    """Transplant T2: Low-rank MLP `down_proj` DB cartridge fitted strictly on atomic facts.

    ALL attention layers, ALL non-DB layers, embeddings, lm_head, and Core channels are
    100% frozen. Only low-rank delta = B_l @ A_l on `down_proj` in `db_layers` is trained
    on paraphrased atomic declarative sentences (ZERO reasoning rules or multi-hop queries!).
    """
    layers_sorted = sorted(db_layers)
    all_layers = get_transformer_layers(model)
    d = model.config.hidden_size
    d_ff = model.config.intermediate_size

    # Create trainable low-rank factors B @ A per DB layer
    params: List[torch.Tensor] = []
    adapters: Dict[int, Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    for li in layers_sorted:
        A = torch.nn.Parameter(torch.randn(rank, d_ff) * (1.0 / np.sqrt(d_ff)))
        B = torch.nn.Parameter(torch.zeros(d, rank))
        adapters[li] = (A, B)
        params.extend([A, B])

    # Pre-tokenize atomic sentences
    enc_list = [tokenizer.encode(s, add_special_tokens=True) for s in atomic_train_sentences]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # Optional KL/output anchor on core_reg_prompts (not used if core_reg_weight == 0)
    core_anchor = []
    if core_reg_prompts and core_reg_weight > 0:
        with torch.no_grad():
            for p in core_reg_prompts:
                ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True)
                logits = model(input_ids=ids).logits[:, -1, :].float().detach()
                core_anchor.append((ids, F.softmax(logits, dim=-1)))

    # Attach forward hooks on down_proj adding (x @ A^T) @ B^T
    handles = []
    for li in layers_sorted:
        A, B = adapters[li]

        def _hook(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor, A_p: torch.nn.Parameter = A, B_p: torch.nn.Parameter = B) -> torch.Tensor:
            x = inp[0].float()
            delta = (x @ A_p.T) @ B_p.T
            return out + delta.to(out.dtype)

        handles.append(all_layers[li].mlp.down_proj.register_forward_hook(_hook))

    losses: List[float] = []
    try:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        rng = np.random.default_rng(42)
        for ep in range(epochs):
            order = rng.permutation(len(enc_list))
            ep_loss = 0.0
            n_batches = 0
            for st in range(0, len(order), batch_size):
                batch_ids = [enc_list[i] for i in order[st : st + batch_size]]
                max_len = max(len(s) for s in batch_ids)
                input_ids = torch.full((len(batch_ids), max_len), pad_id, dtype=torch.long)
                attn_mask = torch.zeros((len(batch_ids), max_len), dtype=torch.long)
                labels = torch.full((len(batch_ids), max_len), -100, dtype=torch.long)
                for i, s in enumerate(batch_ids):
                    input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                    attn_mask[i, : len(s)] = 1
                    labels[i, 1 : len(s)] = torch.tensor(s[1:], dtype=torch.long)

                opt.zero_grad()
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits.float()
                loss = F.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
                if core_anchor and core_reg_weight > 0:
                    idx_a = int(rng.integers(0, len(core_anchor)))
                    c_ids, c_probs = core_anchor[idx_a]
                    c_logp = F.log_softmax(model(input_ids=c_ids).logits[:, -1, :].float(), dim=-1)
                    from ccbg.env import safe_kl_div
                    kl = safe_kl_div(c_logp, c_probs, reduction="batchmean")
                    loss = loss + float(core_reg_weight) * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                from ccbg.env import xla_mark_step
                xla_mark_step(loss.device)
                ep_loss += float(loss.item())
                n_batches += 1
            losses.append(ep_loss / max(1, n_batches))
    finally:
        for h in handles:
            h.remove()

    deltas = {li: (B.detach().float() @ A.detach().float()) for li, (A, B) in adapters.items()}
    return DBCartridge(
        name=name,
        method="mlp_db_cartridge",
        layers=layers_sorted,
        deltas=deltas,
        metadata={"rank": rank, "epochs": epochs, "lr": lr, "loss_start": losses[0], "loss_end": losses[-1], "n_sentences": len(atomic_train_sentences)},
    )


def _find_entity_last_pos(tokenizer: Any, ids: Sequence[int], entity: str) -> int:
    """Locate the final token index of `entity` inside tokenized `ids`."""
    ids_list = list(ids)
    for cand in (f" {entity}", entity):
        e_ids = tokenizer.encode(cand, add_special_tokens=False)
        if not e_ids:
            continue
        m = len(e_ids)
        for i in range(len(ids_list) - m + 1):
            if ids_list[i : i + m] == e_ids:
                return i + m - 1
    # Fallback via cumulative decode character offset
    ent_l = entity.lower()
    full_dec = tokenizer.decode(ids_list, skip_special_tokens=False)
    pos_char = full_dec.lower().find(ent_l)
    if pos_char >= 0:
        end_char = pos_char + len(entity)
        for i in range(len(ids_list)):
            if len(tokenizer.decode(ids_list[: i + 1], skip_special_tokens=False)) >= end_char:
                return i
    for i, tid in enumerate(ids_list):
        if ent_l[:4] in tokenizer.decode([tid]).lower():
            return i
    return max(0, len(ids_list) - 2)


def _clip_grad_norm_multi_device(params: Sequence[torch.Tensor], max_norm: float) -> float:
    """Clip global gradient L2 norm across parameters potentially sharded over multiple devices."""
    norms_sq: List[float] = []
    for p in params:
        if p.grad is not None:
            g = p.grad.detach().float()
            norms_sq.append(float((g * g).sum().item()))
    if not norms_sq:
        return 0.0
    total_norm = float(sum(norms_sq) ** 0.5)
    clip_coef = float(max_norm) / (total_norm + 1e-6)
    if clip_coef < 1.0:
        with torch.no_grad():
            for p in params:
                if p.grad is not None:
                    p.grad.mul_(clip_coef)
    return total_norm


def _canonical_fact_prompt(fact: Any) -> str:
    """Canonical atomic prompt placing the entity before the predicate tail."""
    rel = getattr(fact, "relation", "")
    ent = fact.entity
    if rel == "league":
        return f"The league of {ent} is"
    if rel == "banner":
        return f"The banner color of {ent} is"
    if getattr(fact, "paraphrases", None):
        sent = fact.paraphrases[0]
        idx = sent.rfind(fact.value)
        return sent[:idx].rstrip() if idx > 0 else sent
    return str(ent)


def build_value_masked_kl_mlp_db(
    model: Any,
    tokenizer: Any,
    atomic_facts: Sequence[Any],
    db_layers: Sequence[int],
    anchor_texts: Sequence[str],
    *,
    null_anchor_texts: Optional[Sequence[str]] = None,
    null_act_weight: float = 0.0,
    include_qa_paraphrases: bool = True,
    supervise_stop_token: bool = True,
    stop_token_str: str = "\n",
    anchors_per_step: int = 8,
    max_anchor_tokens: int = 128,
    core_acts: Optional[Dict[int, np.ndarray]] = None,
    core_nullspace_proj: bool = False,
    core_nullspace_k: int = 16,
    name: str = "value_kl_mlp_db",
    arch: str = DEFAULT_CARTRIDGE_ARCH,
    rank: int = 16,
    epochs: int = 14,
    lr: float = 2.5e-3,
    kl_weight: float = 2.5,
    kl_tail_tokens: int = 8,
    weight_decay: float = 0.05,
    batch_size: int = 24,
    seed: int = 7,
    ood_silence_prompts: Optional[Sequence[str]] = None,
    ood_silence_entities: Optional[Sequence[str]] = None,
    ood_silence_weight: float = 0.0,
    ood_kl_weight: float = 0.0,
    ood_kl_direction: str = "reverse",
    ood_batch_size: int = 8,
    ood_token_mode: str = "weighted_all",
    ood_warmup_frac: float = 0.10,
    ood_ramp_frac: float = 0.20,
    store_k_train: bool = True,
    dedup_k_train_by_entity: bool = False,
    min_steps: int = 0,
    cosine_lr: bool = False,
    warmup_frac: float = 0.0,
    gate_active_last_k: Optional[int] = None,
    gate_active_last_k_choices: Optional[Sequence[Optional[int]]] = None,
    lr_min_frac: float = 0.10,
    micro_batch_size: int = 0,
) -> DBCartridge:
    """Value-only masked, KL-anchored low-rank MLP DB cartridge on `db_layers`.

    Upgraded BLB v3 + exp15 implementation:
      - Defaults to `arch="gate_up_down"` (`gate_proj + up_proj + down_proj`, 0% attention touched),
        with `"up_down"` and `"down_only"` selectable for ablations and legacy parity.
      - Uses pre-MLP residual `K_train` (`mlp_u`, dim `d`) whenever key projections are adapted
        (`up_down`/`gate_up_down`), and `mlp_act` (dim `d_ff`) for `down_only`.
      - Preserves the final decision token (`a_ids[:, -max_anchor_tokens:]`, fixing the
        48-token left-truncation bug).
      - Anchors KL across `anchor_texts` + `null_anchor_texts` (`anchors_per_step=8` batched).
      - Optional direct L2 penalty `null_act_weight * ||Delta W a(x_null)||_2^2` on
        template-matched `CAL_NULL` and known-entity unstored-relation prompts.
      - Trains QA paraphrases STRICTLY on `fact.train_qa_prompts` (NEVER `fact.eval_prompt`!).
      - Optionally supervises trailing stop token (`\\n`) immediately after `fact.value` so
        greedy generation terminates cleanly without rambling.
      - Stores compile-time training-entity key vectors `K_train[li]` `(key_dim, N_facts)` and
        anchor activation mean `a_anchor_mean[li]` `(key_dim,)` inside `DBCartridge.metadata`.
      - Optional `core_nullspace_proj` orthogonalizes the cartridge against `core_acts`.
    """
    if arch not in MLP_ARCH_PROJS:
        raise ValueError(f"Unknown cartridge arch {arch!r}; expected one of {tuple(MLP_ARCH_PROJS.keys())}")
    projs = MLP_ARCH_PROJS[arch]
    key_space = "mlp_act" if arch == "down_only" else "mlp_u"

    layers_sorted = sorted(db_layers)
    all_layers = get_transformer_layers(model)
    for li in layers_sorted:
        mlp_mod = all_layers[li].mlp
        for pr in projs:
            if not hasattr(mlp_mod, pr):
                raise ValueError(
                    f"Layer {li} MLP ({type(mlp_mod).__name__}) missing projection {pr!r} required by arch={arch!r}."
                )

    k_choices: Optional[Tuple[Optional[int], ...]] = (
        tuple(gate_active_last_k_choices) if gate_active_last_k_choices is not None else None
    )
    if k_choices is not None and len(k_choices) == 0:
        raise ValueError("gate_active_last_k_choices must be non-empty when provided.")

    dev = get_model_device(model)
    d = int(model.config.hidden_size)
    d_ff = int(model.config.intermediate_size)
    key_dim = d_ff if key_space == "mlp_act" else d
    _pid = getattr(tokenizer, "pad_token_id", None)
    if _pid is None:
        _pid = getattr(tokenizer, "eos_token_id", None)
    pad_id = int(_pid) if _pid is not None else 0

    # 1. Capture compile-time K_train[li] (key_dim, N_facts or N_ent) and a_anchor_mean[li] (key_dim,) on M_core
    use_act = key_space == "mlp_act"
    use_u = key_space == "mlp_u"
    K_train: Optional[Dict[int, torch.Tensor]] = None
    with torch.no_grad():
        if store_k_train:
            k_lists: Dict[int, List[torch.Tensor]] = {li: [] for li in layers_sorted}
            seen_k_ents: set = set()
            cache_k = ActivationCache(
                model,
                layers=layers_sorted,
                capture_mlp_act=use_act,
                capture_mlp_u=use_u,
                token_slice="all",
            )
            with cache_k:
                for fact in atomic_facts:
                    if dedup_k_train_by_entity:
                        ent_key = str(fact.entity).strip().lower()
                        if ent_key in seen_k_ents:
                            continue
                        seen_k_ents.add(ent_key)
                    canon = _canonical_fact_prompt(fact)
                    c_ids = tokenizer.encode(canon, add_special_tokens=True)
                    ent_pos = _find_entity_last_pos(tokenizer, c_ids, fact.entity)
                    if ent_pos == 0:
                        canon = f"Fact: {canon}"
                        c_ids = tokenizer.encode(canon, add_special_tokens=True)
                        ent_pos = _find_entity_last_pos(tokenizer, c_ids, fact.entity)
                    cache_k.clear()
                    _ = model(input_ids=torch.tensor([c_ids], dtype=torch.long, device=dev))
                    for li in layers_sorted:
                        k_lists[li].append(cache_k.data[key_space][li][0, ent_pos, :].detach().float().cpu())

            K_train = {
                li: torch.stack(k_lists[li], dim=1) if k_lists[li] else torch.zeros((key_dim, 0), dtype=torch.float32)
                for li in layers_sorted
            }

        all_anchor_prompts = list(anchor_texts) + (list(null_anchor_texts) if null_anchor_texts else [])
        a_sum: Dict[int, torch.Tensor] = {li: torch.zeros((key_dim,), dtype=torch.float64) for li in layers_sorted}
        a_cnt: Dict[int, int] = {li: 0 for li in layers_sorted}
        if all_anchor_prompts:
            cache_a = ActivationCache(
                model,
                layers=layers_sorted,
                capture_mlp_act=use_act,
                capture_mlp_u=use_u,
                token_slice="all",
            )
            with cache_a:
                for txt in all_anchor_prompts:
                    a_ids = tokenizer.encode(txt, return_tensors="pt", add_special_tokens=True).to(dev)
                    if a_ids.shape[1] > max_anchor_tokens:
                        a_ids = a_ids[:, -max_anchor_tokens:]
                    cache_a.clear()
                    _ = model(input_ids=a_ids)
                    for li in layers_sorted:
                        t_raw = cache_a.data[key_space][li]
                        if t_raw.shape[1] > 1:
                            t_raw = t_raw[:, 1:, :]
                        t_act = t_raw.reshape(-1, key_dim).double()
                        a_sum[li] += t_act.sum(dim=0).cpu()
                        a_cnt[li] += int(t_act.shape[0])
        a_anchor_mean: Dict[int, torch.Tensor] = {
            li: (a_sum[li] / max(1, a_cnt[li])).float() for li in layers_sorted
        }

    # 2. Optional core-orthogonal projection basis from core_acts
    core_basis_in: Dict[int, torch.Tensor] = {}
    core_basis_out: Dict[int, torch.Tensor] = {}
    if core_nullspace_proj and core_acts is not None and core_nullspace_k > 0:
        for li in layers_sorted:
            if li not in core_acts:
                continue
            X = torch.from_numpy(core_acts[li].astype(np.float32))
            if X.shape[0] < 2:
                continue
            _, _, vh = torch.linalg.svd(X - X.mean(dim=0, keepdim=True), full_matrices=False)
            k_use = min(int(core_nullspace_k), vh.shape[0])
            layer_dev = all_layers[li].mlp.down_proj.weight.device
            basis = vh[:k_use].T.contiguous().to(layer_dev)  # (dim, k_use)
            if X.shape[1] == d_ff:
                core_basis_in[li] = basis
            elif X.shape[1] == d:
                core_basis_out[li] = basis

    # 3. Prepare value-masked atomic training examples (strictly atomic, zero rules, ZERO eval_prompt!)
    stop_ids: List[int] = []
    if supervise_stop_token and stop_token_str:
        cand_stop = tokenizer.encode(stop_token_str, add_special_tokens=False)
        if cand_stop:
            dec_stop = tokenizer.decode(cand_stop, skip_special_tokens=False)
            if dec_stop == stop_token_str or (stop_token_str in dec_stop) or bool(stop_token_str.strip()):
                stop_ids = [int(t) for t in cand_stop]

    examples: List[Tuple[List[int], List[int]]] = []
    for fact in atomic_facts:
        # (prefix, value, append_stop)
        prompt_pairs: List[Tuple[str, str, bool]] = []
        for sent in fact.paraphrases:
            idx = sent.rfind(fact.value)
            if idx <= 0:
                continue
            # Supervise stop token on sentence-final declarative templates too
            is_tail = (idx + len(fact.value) >= len(sent) - 2)
            prompt_pairs.append((sent[:idx].rstrip(), fact.value, is_tail))
        if include_qa_paraphrases:
            train_qas = getattr(fact, "train_qa_prompts", ()) or ()
            if not train_qas:
                raise ValueError(
                    f"AtomicFact ({fact.entity}:{fact.relation}) missing train_qa_prompts; "
                    "refusing to fall back to fact.eval_prompt (strict 3-way template split)."
                )
            for tq in train_qas:
                prompt_pairs.append((tq, fact.value, True))

        for prefix, val, use_stop in prompt_pairs:
            p_ids = tokenizer.encode(prefix, add_special_tokens=True)
            f_ids = tokenizer.encode(prefix + " " + val, add_special_tokens=True)
            if len(f_ids) > len(p_ids) and f_ids[: len(p_ids)] == p_ids:
                c_start = len(p_ids)
                full = list(f_ids)
            else:
                v_ids = tokenizer.encode(" " + val, add_special_tokens=False)
                c_start = len(p_ids)
                full = list(p_ids) + list(v_ids)
            if use_stop and stop_ids:
                full = full + stop_ids
            labels = [-100] * len(full)
            for j in range(c_start, len(full)):
                labels[j] = full[j]
            examples.append((full, labels))

    # 4. Precompute tail-preserving KL anchor probabilities on M_core
    # Base prose anchors use multi-token tail windows (`kl_tail_tokens`) to constrain full-sequence drift;
    # null_anchor_texts remain single-token (final decision token).
    eff_kl_tail = max(1, int(kl_tail_tokens))
    n_base_anchors = len(anchor_texts)
    anchors: List[Tuple[List[int], torch.Tensor]] = []
    with torch.no_grad():
        for a_i, txt in enumerate(all_anchor_prompts):
            a_ids = tokenizer.encode(txt, return_tensors="pt", add_special_tokens=True).to(dev)
            if a_ids.shape[1] > max_anchor_tokens:
                a_ids = a_ids[:, -max_anchor_tokens:]
            if a_i < n_base_anchors:
                k_tail = min(eff_kl_tail, int(a_ids.shape[1]))
            else:
                k_tail = 1
            try:
                logits_a = model(input_ids=a_ids, use_cache=False, logits_to_keep=k_tail).logits.float().detach()
            except TypeError:
                logits_a = model(input_ids=a_ids).logits[:, -k_tail:, :].float().detach()
            probs_a = F.softmax(logits_a, dim=-1).squeeze(0).cpu()  # (k_tail, V)
            anchors.append((a_ids[0].cpu().tolist(), probs_a))

    # 4b. Optional zero-double-forward OOD-silence base cache (Exp 22)
    use_ood_silence = (float(ood_silence_weight) > 0.0) or (float(ood_kl_weight) > 0.0)
    ood_cache: Any = None
    ood_cfg: Any = None
    ood_silence_loss_end: float = 0.0
    n_ood_silence_prompts: int = 0
    if use_ood_silence:
        if not ood_silence_prompts or not ood_silence_entities:
            raise ValueError(
                "ood_silence_prompts and ood_silence_entities are required when "
                "ood_silence_weight > 0 or ood_kl_weight > 0."
            )
        from .ood_silence import (
            OODSilenceConfig,
            compute_ood_silence_loss,
            ood_ramp_multiplier,
            precompute_ood_base_cache,
        )

        ood_cfg = OODSilenceConfig(
            weight=float(ood_silence_weight),
            kl_weight=float(ood_kl_weight),
            kl_direction=ood_kl_direction,  # type: ignore[arg-type]
            batch_size=int(ood_batch_size),
            token_mode=ood_token_mode,  # type: ignore[arg-type]
            warmup_frac=float(ood_warmup_frac),
            ramp_frac=float(ood_ramp_frac),
        )
        ood_cache = precompute_ood_base_cache(
            model,
            tokenizer,
            ood_silence_prompts,
            ood_silence_entities,
            layers_sorted,
            capture_last_log_probs=(float(ood_kl_weight) > 0.0),
            max_prompt_len=max(160, int(max_anchor_tokens)),
            batch_size=max(8, int(ood_batch_size) * 2),
            eps=ood_cfg.eps,
        )
        n_ood_silence_prompts = len(ood_cache.prompts)

    # 5. Low-rank trainable adapters B @ A strictly on db_layers MLP projections (0% attention touched)
    torch.manual_seed(seed)
    adapter_scale = math.sqrt(16.0 / float(rank)) / math.sqrt(float(len(projs)))
    params: List[torch.Tensor] = []
    adapters: Dict[Tuple[int, str], Tuple[torch.nn.Parameter, torch.nn.Parameter]] = {}
    for li in layers_sorted:
        for pr in projs:
            mod = getattr(all_layers[li].mlp, pr)
            layer_dev = mod.weight.device
            d_out, d_in = int(mod.weight.shape[0]), int(mod.weight.shape[1])
            A = torch.nn.Parameter((torch.randn(rank, d_in) * (1.0 / math.sqrt(d_in))).to(layer_dev))
            B = torch.nn.Parameter(torch.zeros(d_out, rank, device=layer_dev))
            adapters[(li, pr)] = (A, B)
            params.extend([A, B])

    record_null_deltas = False
    active_token_mask: Optional[torch.Tensor] = None
    null_delta_buf: Dict[Tuple[int, str], torch.Tensor] = {}
    handles = []
    for li in layers_sorted:
        for pr in projs:
            mod = getattr(all_layers[li].mlp, pr)
            A, B = adapters[(li, pr)]
            b_in = core_basis_in.get(li) if pr == "down_proj" else None
            b_out = core_basis_out.get(li) if pr == "down_proj" else None
            if pr != "down_proj" and li in core_basis_out and core_basis_out[li].shape[0] == int(mod.weight.shape[1]):
                b_in = core_basis_out[li]

            def _hook(
                _m: Any,
                inp: Tuple[Any, ...],
                out: torch.Tensor,
                key: Tuple[int, str] = (li, pr),
                A_p: torch.nn.Parameter = A,
                B_p: torch.nn.Parameter = B,
                P_in: Optional[torch.Tensor] = b_in,
                P_out: Optional[torch.Tensor] = b_out,
                sc: float = adapter_scale,
            ) -> torch.Tensor:
                x = inp[0].float()
                if P_in is not None:
                    x = x - (x @ P_in) @ P_in.T
                delta = ((x @ A_p.T) @ B_p.T) * sc
                if P_out is not None:
                    delta = delta - (delta @ P_out) @ P_out.T
                if active_token_mask is not None and active_token_mask.shape[:2] == delta.shape[:2]:
                    delta = delta * active_token_mask.to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
                if record_null_deltas:
                    null_delta_buf[key] = delta
                return out + delta.to(out.dtype)

            handles.append(mod.register_forward_hook(_hook))

    def _pad_left(seqs: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        mlen = max(len(s) for s in seqs)
        in_ids = torch.full((len(seqs), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(seqs), mlen), dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, mlen - len(s) :] = torch.tensor(s, dtype=torch.long)
            amask[bi, mlen - len(s) :] = 1
        return in_ids.to(dev), amask.to(dev)

    def _forward_logits_tail(in_ids: torch.Tensor, amask: torch.Tensor, keep_tail: int) -> torch.Tensor:
        try:
            out = model(input_ids=in_ids, attention_mask=amask, use_cache=False, logits_to_keep=keep_tail).logits
            return out[:, -keep_tail:, :].float()
        except TypeError:
            try:
                return model(input_ids=in_ids, attention_mask=amask, use_cache=False).logits[:, -keep_tail:, :].float()
            except TypeError:
                return model(input_ids=in_ids, attention_mask=amask).logits[:, -keep_tail:, :].float()

    losses: List[float] = []
    nan_grad_skips = 0
    global_step = 0
    steps_per_ep = max(1, math.ceil(len(examples) / max(1, batch_size))) if examples else 0
    eff_epochs = max(int(epochs), math.ceil(int(min_steps) / max(1, steps_per_ep))) if (int(min_steps) > 0 and steps_per_ep > 0) else int(epochs)
    total_steps = max(1, eff_epochs * steps_per_ep)
    eff_mb = int(micro_batch_size) if (int(micro_batch_size) > 0 and int(micro_batch_size) < int(batch_size)) else int(batch_size)

    def _lr_at_step(step_i: int) -> float:
        if not cosine_lr and float(warmup_frac) <= 0.0:
            return float(lr)
        wf = float(warmup_frac) if float(warmup_frac) > 0.0 else (0.05 if cosine_lr else 0.0)
        w_steps = max(1, int(round(wf * total_steps))) if wf > 0.0 else 0
        if step_i < w_steps:
            return float(lr) * float(step_i + 1) / float(max(1, w_steps))
        if not cosine_lr:
            return float(lr)
        prog = float(step_i - w_steps) / float(max(1, total_steps - w_steps))
        prog = max(0.0, min(1.0, prog))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * prog))
        return float(lr) * (float(lr_min_frac) + (1.0 - float(lr_min_frac)) * cos_val)

    # SHOULD_FIX-3: Stratified without-replacement epoch iterator for OOD-silence prompts
    ood_strata_groups: List[List[int]] = []
    if use_ood_silence and ood_cache is not None:
        g_map: Dict[str, List[int]] = {}
        for idx_o, pr_o in enumerate(ood_cache.prompts):
            key_o = "ent_first" if ("Question: For " in pr_o or pr_o.startswith("For ")) else "rel_first"
            g_map.setdefault(key_o, []).append(idx_o)
        ood_strata_groups = [v for v in g_map.values() if v]
    ood_epoch_queue: List[int] = []

    def _next_ood_batch(k_ood: int, rgen: np.random.Generator) -> List[int]:
        nonlocal ood_epoch_queue
        if not ood_epoch_queue:
            if len(ood_strata_groups) >= 2:
                shuf = [list(rgen.permutation(grp)) for grp in ood_strata_groups]
                ptrs = [0] * len(shuf)
                inter: List[int] = []
                while any(ptrs[g] < len(shuf[g]) for g in range(len(shuf))):
                    for g in range(len(shuf)):
                        if ptrs[g] < len(shuf[g]):
                            inter.append(int(shuf[g][ptrs[g]]))
                            ptrs[g] += 1
                ood_epoch_queue = inter
            else:
                ood_epoch_queue = [int(x) for x in rgen.permutation(n_ood_silence_prompts)]
        if len(ood_epoch_queue) >= k_ood:
            out_b = ood_epoch_queue[:k_ood]
            ood_epoch_queue = ood_epoch_queue[k_ood:]
            return out_b
        out_b = list(ood_epoch_queue)
        ood_epoch_queue = []
        need = k_ood - len(out_b)
        if need > 0 and n_ood_silence_prompts > 0:
            extra = [int(x) for x in rgen.permutation(n_ood_silence_prompts)]
            out_b.extend(extra[:need])
            ood_epoch_queue = extra[need:]
        return out_b[:k_ood]

    try:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        rng = np.random.default_rng(seed)
        ood_rng = np.random.default_rng(seed + 1000) if use_ood_silence else None
        n_null_pool = len(anchors) - n_base_anchors
        for _ep in range(eff_epochs):
            order = rng.permutation(len(examples))
            ep_loss = 0.0
            nb = 0
            for st in range(0, len(order), batch_size):
                cur_lr = _lr_at_step(global_step)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                batch = [examples[i] for i in order[st : st + batch_size]]
                opt.zero_grad()
                b_n = float(len(batch))
                batch_ce_val = 0.0
                for mst in range(0, len(batch), eff_mb):
                    mb = batch[mst : mst + eff_mb]
                    max_len = max(len(x[0]) for x in mb)
                    in_ids = torch.full((len(mb), max_len), pad_id, dtype=torch.long)
                    amask = torch.zeros((len(mb), max_len), dtype=torch.long)
                    labs = torch.full((len(mb), max_len), -100, dtype=torch.long)
                    max_val_toks = 1
                    for bi, (s, lb) in enumerate(mb):
                        in_ids[bi, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
                        amask[bi, max_len - len(s) :] = 1
                        labs[bi, max_len - len(lb) :] = torch.tensor(lb, dtype=torch.long)
                        n_val = sum(1 for v in lb if v != -100)
                        if n_val > max_val_toks:
                            max_val_toks = n_val

                    if k_choices is not None:
                        am_gate = torch.zeros((len(mb), max_len), dtype=torch.float32)
                        for bi, (s, lb) in enumerate(mb):
                            pad_len = max_len - len(s)
                            n_val = sum(1 for v in lb if v != -100)
                            prompt_end = max(pad_len, max_len - n_val)
                            k_pick = k_choices[int(rng.integers(len(k_choices)))]
                            if k_pick is None:
                                am_gate[bi, pad_len:] = 1.0
                            else:
                                k_tail = max(1, int(k_pick))
                                am_gate[bi, max(pad_len, prompt_end - k_tail) :] = 1.0
                        active_token_mask = am_gate.to(dev)
                    elif gate_active_last_k is not None:
                        am_gate = torch.zeros((len(mb), max_len), dtype=torch.float32)
                        k_tail = max(1, int(gate_active_last_k))
                        for bi, (s, lb) in enumerate(mb):
                            pad_len = max_len - len(s)
                            n_val = sum(1 for v in lb if v != -100)
                            prompt_end = max(pad_len, max_len - n_val)
                            am_gate[bi, max(pad_len, prompt_end - k_tail) :] = 1.0
                        active_token_mask = am_gate.to(dev)
                    else:
                        active_token_mask = None

                    keep_ce = min(max_len - 1, max_val_toks + 1)
                    try:
                        logits_tail = _forward_logits_tail(in_ids.to(dev), amask.to(dev), keep_ce + 1)[:, :-1, :]
                    finally:
                        active_token_mask = None
                    logits_dev = logits_tail.device
                    ce_mb = F.cross_entropy(
                        logits_tail.reshape(-1, logits_tail.shape[-1]),
                        labs[:, -keep_ce:].to(logits_dev).reshape(-1),
                        ignore_index=-100,
                    )
                    w_mb = float(len(mb)) / max(1.0, b_n)
                    batch_ce_val += float(ce_mb.item()) * w_mb
                    (ce_mb * w_mb).backward()
                    del logits_tail, ce_mb
                ep_loss += batch_ce_val

                # Balanced single batched pass over (R_cal + L_cal) + CAL_NULL anchors (left-padded, multi-token tail)
                if anchors and (kl_weight > 0.0 or (null_act_weight > 0.0 and n_null_pool > 0)):
                    if n_null_pool > 0 and n_base_anchors > 0 and anchors_per_step >= 2:
                        k_null = min(max(2, anchors_per_step // 3), n_null_pool)
                        k_base = max(1, anchors_per_step - k_null)
                        b_idxs = rng.choice(n_base_anchors, size=k_base, replace=(n_base_anchors < k_base))
                        n_idxs = n_base_anchors + rng.choice(n_null_pool, size=k_null, replace=(n_null_pool < k_null))
                        a_idxs = np.concatenate([b_idxs, n_idxs])
                    else:
                        k_samp_tot = min(anchors_per_step, len(anchors))
                        a_idxs = rng.choice(len(anchors), size=k_samp_tot, replace=(len(anchors) < k_samp_tot))

                    a_seqs = [anchors[int(ai)][0] for ai in a_idxs]
                    a_in, a_mask = _pad_left(a_seqs)
                    max_k_tail = max(int(anchors[int(ai)][1].shape[0]) for ai in a_idxs)

                    prose_mask_pos = [bi for bi, ai in enumerate(a_idxs) if int(ai) < n_base_anchors]
                    null_mask_pos = [bi for bi, ai in enumerate(a_idxs) if int(ai) >= n_base_anchors]
                    need_null_l2 = bool(null_act_weight > 0.0 and (len(null_mask_pos) > 0 or len(prose_mask_pos) > 0))
                    null_delta_buf.clear()
                    record_null_deltas = need_null_l2
                    tail_logits = _forward_logits_tail(a_in, a_mask, max_k_tail)
                    record_null_deltas = False

                    aux_loss = torch.tensor(0.0, device=tail_logits.device)
                    if kl_weight > 0.0:
                        from ccbg.env import safe_kl_div
                        kl_sum = torch.tensor(0.0, device=tail_logits.device)
                        for bi, ai in enumerate(a_idxs):
                            p_ref = anchors[int(ai)][1].to(tail_logits.device)
                            kt = int(p_ref.shape[0])
                            lp = F.log_softmax(tail_logits[bi, -kt:, :], dim=-1)
                            kl_sum = kl_sum + safe_kl_div(lp, p_ref, reduction="batchmean")
                        kl_tot = kl_sum / float(max(1, len(a_idxs)))
                        aux_loss = aux_loss + float(kl_weight) * kl_tot

                    if need_null_l2:
                        l2_tot = torch.tensor(0.0, device=aux_loss.device)
                        for _key, d_val in null_delta_buf.items():
                            if null_mask_pos:
                                d_last = d_val[null_mask_pos, -1, :]
                                l2_tot = l2_tot + (d_last ** 2).sum(dim=-1).mean().to(aux_loss.device)
                            if prose_mask_pos:
                                k_p = min(max_k_tail, int(d_val.shape[1]))
                                d_prose = d_val[prose_mask_pos, -k_p:, :]
                                l2_tot = l2_tot + 0.5 * (d_prose ** 2).sum(dim=-1).mean().to(aux_loss.device)
                        l2_tot = l2_tot / max(1, len(null_delta_buf))
                        aux_loss = aux_loss + float(null_act_weight) * l2_tot

                    aux_loss.backward()
                    null_delta_buf.clear()
                    from ccbg.env import xla_mark_step
                    xla_mark_step(tail_logits.device)
                    del tail_logits, aux_loss

                if use_ood_silence and ood_cache is not None and ood_cfg is not None and ood_rng is not None:
                    ramp = ood_ramp_multiplier(
                        global_step,
                        total_steps,
                        warmup_frac=ood_cfg.warmup_frac,
                        ramp_frac=ood_cfg.ramp_frac,
                    )
                    if ramp > 0.0:
                        k_ood = min(max(1, int(ood_cfg.batch_size)), n_ood_silence_prompts)
                        ood_idxs = _next_ood_batch(k_ood, ood_rng)
                        ood_loss, ood_metrics = compute_ood_silence_loss(
                            model,
                            ood_cache,
                            ood_idxs,
                            pad_id=pad_id,
                            dev=dev,
                            cfg=ood_cfg,
                        )
                        (float(ramp) * ood_loss).backward()
                        ood_silence_loss_end = float(ood_metrics["loss_sil"])
                        del ood_loss

                grad_ok = True
                for p in params:
                    if p.grad is not None and not bool(torch.isfinite(p.grad).all().item()):
                        grad_ok = False
                        break
                if grad_ok:
                    _clip_grad_norm_multi_device(params, 1.0)
                    opt.step()
                else:
                    nan_grad_skips += 1
                    opt.zero_grad()
                from ccbg.env import xla_mark_step
                xla_mark_step(params[0].device)
                nb += 1
                global_step += 1
            losses.append(ep_loss / max(1, nb))
    finally:
        record_null_deltas = False
        null_delta_buf.clear()
        for h in handles:
            h.remove()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    proj_deltas: Dict[int, Dict[str, torch.Tensor]] = {li: {} for li in layers_sorted}
    eff_ranks: List[float] = []
    for (li, pr), (A, B) in adapters.items():
        A_f = A.detach().float().cpu()
        B_f = B.detach().float().cpu()
        dw = (B_f @ A_f) * adapter_scale
        if pr == "down_proj":
            if li in core_basis_in:
                P_in = core_basis_in[li].cpu()
                dw = dw - (dw @ P_in) @ P_in.T
            if li in core_basis_out:
                P_out = core_basis_out[li].cpu()
                dw = dw - P_out @ (P_out.T @ dw)
        proj_deltas[li][pr] = dw
        # Red-Team Check #11: exact thin-QR SVD effective rank (never hardcoded fallback)
        if pr == "down_proj" and (li in core_basis_in or li in core_basis_out):
            sv = torch.linalg.svdvals(dw)
        else:
            _, rb = torch.linalg.qr(B_f, mode="reduced")
            _, ra = torch.linalg.qr(A_f.T, mode="reduced")
            sv = torch.linalg.svdvals((rb @ ra.T) * adapter_scale)
        sv_pos = sv[sv > 1e-12]
        if sv_pos.numel() > 0:
            p_sv = sv_pos / sv_pos.sum()
            eff_r = float(torch.exp(-(p_sv * torch.log(p_sv)).sum()).item())
        else:
            eff_r = 0.0
        eff_ranks.append(eff_r)
    deltas: Dict[int, torch.Tensor] = {li: proj_deltas[li]["down_proj"] for li in layers_sorted}
    n_params_lowrank = int(sum(A.numel() + B.numel() for A, B in adapters.values()))
    effective_rank_mean = float(np.mean(eff_ranks)) if eff_ranks else 0.0

    return DBCartridge(
        name=name,
        method="value_kl_mlp_db",
        layers=layers_sorted,
        deltas=deltas,
        proj_deltas=proj_deltas,
        metadata={
            "arch": arch,
            "target_projs": list(projs),
            "key_space": key_space,
            "adapter_scale": float(adapter_scale),
            "n_params_lowrank": n_params_lowrank,
            "rank": rank,
            "epochs": epochs,
            "eff_epochs": eff_epochs,
            "steps_run": int(global_step),
            "nan_grad_skips": int(nan_grad_skips),
            "effective_rank_mean": effective_rank_mean,
            "kl_tail_tokens": int(eff_kl_tail),
            "cosine_lr": bool(cosine_lr),
            "weight_decay": float(weight_decay),
            "lr": lr,
            "kl_weight": kl_weight,
            "kl_tail_tokens": int(kl_tail_tokens),
            "null_act_weight": null_act_weight,
            "include_qa_paraphrases": include_qa_paraphrases,
            "qa_source": "train_qa_prompts" if include_qa_paraphrases else "none",
            "supervise_stop_token": bool(supervise_stop_token),
            "stop_token_ids": list(stop_ids),
            "anchors_per_step": anchors_per_step,
            "n_examples": len(examples),
            "n_anchors": len(anchors),
            "ce_start": round(losses[0], 3) if losses else 0.0,
            "ce_end": round(losses[-1], 3) if losses else 0.0,
            "K_train": K_train,
            "dedup_k_train_by_entity": bool(dedup_k_train_by_entity),
            "a_anchor_mean": a_anchor_mean,
            "index_free": not bool(store_k_train),
            "k_train_kb": 0.0 if (not store_k_train or K_train is None) else round(
                float(sum(t.numel() * 2 for t in K_train.values())) / 1024.0, 2
            ),
            "ood_silence_weight": float(ood_silence_weight),
            "ood_kl_weight": float(ood_kl_weight),
            "ood_kl_direction": str(ood_kl_direction),
            "ood_token_mode": str(ood_token_mode),
            "n_ood_silence_prompts": int(n_ood_silence_prompts),
            "ood_silence_loss_end": float(ood_silence_loss_end),
            "gate_active_last_k": gate_active_last_k,
            "gate_active_last_k_choices": list(k_choices) if k_choices is not None else None,
        },
    )


# ---------------------------------------------------------------------------
# 4. Text Operators: Epistemic Sensor (U_DB) & Mode Steering
# ---------------------------------------------------------------------------

@dataclass
class EpistemicSensor:
    layers: List[int]
    scaler: StandardScaler
    clf: LogisticRegression
    stream: str = "mlp_out"
    train_auroc: float = 0.0


def _concat_layer_features(acts: Dict[int, np.ndarray], layers: Sequence[int]) -> np.ndarray:
    return np.concatenate([acts[li] for li in layers], axis=-1)


def fit_epistemic_sensor(
    model: Any,
    tokenizer: Any,
    db_prompts: Sequence[str],
    core_prompts: Sequence[str],
    *,
    layers: Sequence[int],
    stream: str = "mlp_out",
) -> EpistemicSensor:
    """Fit calibrated linear epistemic probe U_DB(x) distinguishing DB-lookup vs Core queries."""
    layers_sorted = sorted(layers)
    cap_attn = (stream == "attn")
    cap_mlp = (stream == "mlp_out")
    a_db = collect_prompt_activations(model, tokenizer, db_prompts, layers=layers_sorted, capture_attn=cap_attn, capture_mlp_out=cap_mlp, capture_mlp_u=False, capture_mlp_act=False, token_slice="last")[stream]
    a_co = collect_prompt_activations(model, tokenizer, core_prompts, layers=layers_sorted, capture_attn=cap_attn, capture_mlp_out=cap_mlp, capture_mlp_u=False, capture_mlp_act=False, token_slice="last")[stream]

    X = np.concatenate([_concat_layer_features(a_db, layers_sorted), _concat_layer_features(a_co, layers_sorted)], axis=0)
    y = np.concatenate([np.ones(len(db_prompts)), np.zeros(len(core_prompts))])
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(alpha=4.0, max_iter=500)
    clf.fit(Xs, y)
    auroc = float(roc_auc_score(y, clf.predict_proba(Xs)[:, 1]))
    return EpistemicSensor(layers=layers_sorted, scaler=scaler, clf=clf, stream=stream, train_auroc=auroc)


def epistemic_score(model: Any, tokenizer: Any, text: str, sensor: EpistemicSensor) -> float:
    """Return U_DB(text) in [0, 1]: high = requires parametric Facts DB, low = Core/context."""
    cap_attn = (sensor.stream == "attn")
    cap_mlp = (sensor.stream == "mlp_out")
    acts = collect_prompt_activations(
        model, tokenizer, [text], layers=sensor.layers,
        capture_attn=cap_attn, capture_mlp_out=cap_mlp, capture_mlp_u=False, capture_mlp_act=False,
        token_slice="last",
    )[sensor.stream]
    x = _concat_layer_features(acts, sensor.layers)
    xs = sensor.scaler.transform(x)
    return float(sensor.clf.predict_proba(xs)[0, 1])


@torch.no_grad()
def abstain_or_answer(
    model: Any,
    tokenizer: Any,
    prompt: str,
    sensor: EpistemicSensor,
    *,
    threshold: float = 0.65,
    max_new_tokens: int = 24,
    use_chat_template: bool = False,
) -> Dict[str, Any]:
    """Epistemically honest text operator: abstains cleanly if DB lookup is flagged."""
    u_db = epistemic_score(model, tokenizer, prompt, sensor)
    if u_db >= threshold:
        return {
            "u_db": round(u_db, 4),
            "abstained": True,
            "output": "I don't know (this requires external factual lookup not stored in the Reasoning Core).",
            "looped": False,
        }
    if use_chat_template and getattr(tokenizer, "chat_template", None):
        clean_q = prompt.removesuffix("\nAnswer:").strip()
        msgs = [
            {"role": "system", "content": "Answer concisely with the exact answer only."},
            {"role": "user", "content": clean_q},
        ]
        rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, return_tensors="pt", add_special_tokens=False)
    else:
        ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
    dev = get_model_device(model)
    ids = ids.to(dev)
    out = model.generate(
        input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )
    txt = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
    return {"u_db": round(u_db, 4), "abstained": False, "output": txt, "looped": detect_repetition_loop(txt)}


def compute_mode_steering_vectors(
    model: Any,
    tokenizer: Any,
    context_prompts: Sequence[str],
    parametric_prompts: Sequence[str],
    *,
    layers: Sequence[int],
) -> Dict[int, torch.Tensor]:
    """Compute normalized residual difference vectors: v_mode[l] = mean(ctx) - mean(param)."""
    layers_sorted = sorted(layers)
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    buf_c: Dict[int, List[np.ndarray]] = {li: [] for li in layers_sorted}
    buf_p: Dict[int, List[np.ndarray]] = {li: [] for li in layers_sorted}

    with torch.no_grad():
        for prompts, buf in ((context_prompts, buf_c), (parametric_prompts, buf_p)):
            for p in prompts:
                out_map: Dict[int, np.ndarray] = {}
                handles = []
                for li in layers_sorted:
                    def _h(_m: Any, _i: Any, out: Any, idx: int = li) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        out_map[idx] = t[:, -1, :].detach().float().cpu().numpy()
                    handles.append(all_layers[li].register_forward_hook(_h))
                try:
                    ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True).to(dev)
                    _ = model(input_ids=ids)
                finally:
                    for h in handles:
                        h.remove()
                for li in layers_sorted:
                    buf[li].append(out_map[li])

    vecs: Dict[int, torch.Tensor] = {}
    for li in layers_sorted:
        mc = np.concatenate(buf_c[li], axis=0).mean(axis=0)
        mp = np.concatenate(buf_p[li], axis=0).mean(axis=0)
        diff = mc - mp
        # Keep natural scale normalized by mean residual norm so alpha ~ 0.5-2.0 is intuitive
        scale = float(np.linalg.norm(diff))
        vecs[li] = torch.from_numpy(diff.astype(np.float32)) if scale > 1e-8 else torch.zeros_like(torch.from_numpy(diff.astype(np.float32)))
    return vecs


@torch.no_grad()
def steer_generate(
    model: Any,
    tokenizer: Any,
    prompt: str,
    steering_vectors: Dict[int, torch.Tensor],
    *,
    alpha: float = 0.0,
    max_new_tokens: int = 24,
) -> Dict[str, Any]:
    """Generate text steered along Context/Core (+alpha) vs Parametric/DB (-alpha)."""
    dev = get_model_device(model)
    ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True).to(dev)
    with add_residual_steering(model, steering_vectors, alpha=alpha):
        out = model.generate(
            input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    txt = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
    return {"prompt": prompt, "alpha": alpha, "output": txt, "looped": detect_repetition_loop(txt)}
