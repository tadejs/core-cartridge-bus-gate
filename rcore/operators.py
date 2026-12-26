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
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .benchmarks import detect_repetition_loop
from .env import get_model_dims, get_transformer_layers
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

def snapshot_mlp_down_weights(model: Any, layers: Optional[Sequence[int]] = None) -> Dict[int, torch.Tensor]:
    all_layers = get_transformer_layers(model)
    idxs = list(range(len(all_layers))) if layers is None else list(layers)
    return {li: all_layers[li].mlp.down_proj.weight.detach().clone() for li in idxs}


def restore_mlp_down_weights(model: Any, snap: Dict[int, torch.Tensor]) -> None:
    all_layers = get_transformer_layers(model)
    with torch.no_grad():
        for li, w in snap.items():
            all_layers[li].mlp.down_proj.weight.copy_(w)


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
            mult = compute_channel_norms(model, li, G_pull=None).numpy().astype(np.float64)
        else:
            G = pullback_grams[li] if (pullback_grams and li in pullback_grams) else compute_down_pullback_gram(model, li)
            mult = compute_channel_norms(model, li, G_pull=G).numpy().astype(np.float64)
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
                # Center? No — preserve exact MLP output y = W_down @ a
                A_t = torch.from_numpy(A)  # (N, d_ff)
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
            U = torch.from_numpy(subspaces[li]).float()  # (d, k)
            W = all_layers[li].mlp.down_proj.weight.detach().float()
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
            U = torch.from_numpy(core_subspaces[li]).float()  # (d, k)
            W = all_layers[li].mlp.down_proj.weight.detach().float()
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


@contextmanager
def transplant_db(model: Any, cartridge: DBCartridge, *, scale: float = 1.0) -> Iterator[None]:
    """Reversible operator attaching a parametric DB cartridge onto a frozen Core."""
    all_layers = get_transformer_layers(model)
    applied: List[Tuple[int, torch.Tensor]] = []
    try:
        with torch.no_grad():
            for li, delta in cartridge.deltas.items():
                w = all_layers[li].mlp.down_proj.weight
                dw = (float(scale) * delta).to(w.device, dtype=w.dtype)
                w.add_(dw)
                applied.append((li, dw))
        yield
    finally:
        with torch.no_grad():
            for li, dw in applied:
                all_layers[li].mlp.down_proj.weight.sub_(dw)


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
                    kl = F.kl_div(c_logp, c_probs, reduction="batchmean")
                    loss = loss + float(core_reg_weight) * kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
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
    ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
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
                        out_map[idx] = t[:, -1, :].detach().float().numpy()
                    handles.append(all_layers[li].register_forward_hook(_h))
                try:
                    ids = tokenizer.encode(p, return_tensors="pt", add_special_tokens=True)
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
    ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=True)
    with add_residual_steering(model, steering_vectors, alpha=alpha):
        out = model.generate(
            input_ids=ids, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    txt = tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
    return {"prompt": prompt, "alpha": alpha, "output": txt, "looped": detect_repetition_loop(txt)}
