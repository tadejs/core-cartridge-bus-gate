"""Pre-band strictly causal Ingress Gate (`g_rel_pre`) for the CCBG Memory-Bus."""
from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .._bus_common import (
    DEFAULT_CAL_NEG_RELATIONS,
    _causal_ema_pool,
    _causal_window_pool,
    _extract_hidden_states,
    _find_content_span,
)
from ..benchmarks import wrap_qa
from ..env import get_model_device, get_transformer_layers
from ..splice import _make_logreg, build_in_db_cal_prompts


# ---------------------------------------------------------------------------
# 3. Pre-Band Strictly Causal Ingress Gate (`g_rel_pre`)
# ---------------------------------------------------------------------------

@dataclass
class PreBandIngressGate:
    """Strictly causal Ingress Gate (chip-select) reading h_{l_pre} before L_bind.

    Supports:
      - `head_type="binary"` (legacy default): StandardScaler + LogisticRegression on `last_token`.
      - `head_type="slda_margin"`: Closed-form thin-SVD Shrinkage-LDA whitened per-relation
        cosine-margin head on `mean_content` / `mean_all` causal span pooling.
    When `include_post_tap=True`, reads [h_{l_pre}; h_{l_mid}] (exp14 dual-tap reference).
    """
    layers: List[int]
    include_post_tap: bool
    scaler: Optional[StandardScaler] = None
    clf: Optional[LogisticRegression] = None
    gate_temp: float = 3.0
    tau_g_logit: float = 0.0
    train_auroc: float = 0.0
    cal_tpr: float = 0.0
    cal_tnr: float = 0.0
    size_bytes_fp16: int = 0
    _torch_cache: Dict[str, Any] = field(default_factory=dict, repr=False)
    head_type: Literal["binary", "slda_margin"] = "binary"
    pooling: Literal["last_token", "mean_all", "mean_content", "causal_window", "causal_ema", "causal_multiscale"] = "last_token"
    slda_mu: Optional[np.ndarray] = None
    slda_vt: Optional[np.ndarray] = None
    slda_alpha_inv_sqrt: float = 1.0
    slda_delta_scale: Optional[np.ndarray] = None
    slda_pos_cents: Optional[np.ndarray] = None
    slda_neg_cents: Optional[np.ndarray] = None
    slda_beta: float = 0.5
    slda_logit_scale: float = 1.0
    causal_window: int = 12
    causal_ema_alpha: float = 0.15
    causal_windows: Tuple[int, ...] = (8, 12, 16)

    def _slda_predict_np(self, x: np.ndarray) -> np.ndarray:
        assert self.slda_mu is not None and self.slda_vt is not None
        assert self.slda_delta_scale is not None and self.slda_pos_cents is not None
        xc = x - self.slda_mu
        proj = xc @ self.slda_vt.T
        xw = self.slda_alpha_inv_sqrt * xc + (proj * self.slda_delta_scale) @ self.slda_vt
        nrm = np.maximum(np.linalg.norm(xw, axis=-1, keepdims=True), 1e-8)
        zw = xw / nrm
        pos_max = (zw @ self.slda_pos_cents.T).max(axis=-1)
        if self.slda_neg_cents is not None and len(self.slda_neg_cents) > 0:
            neg_max = (zw @ self.slda_neg_cents.T).max(axis=-1)
        else:
            neg_max = 0.0
        raw = pos_max - float(self.slda_beta) * neg_max
        return (float(self.slda_logit_scale) * raw).astype(np.float32)

    def predict_logits(self, feats: np.ndarray) -> np.ndarray:
        x = np.asarray(feats, dtype=np.float32)
        if x.ndim == 1:
            x = x[None, :]
        if self.head_type == "slda_margin":
            return self._slda_predict_np(x)
        assert self.scaler is not None and self.clf is not None
        return self.clf.decision_function(self.scaler.transform(x)).astype(np.float32)

    def predict_probs(
        self,
        feats: np.ndarray,
        *,
        temp: Optional[float] = None,
        use_tau: bool = False,
    ) -> np.ndarray:
        logits = self.predict_logits(feats)
        if use_tau:
            logits = logits - float(self.tau_g_logit)
        t = self.gate_temp if temp is None else float(temp)
        return (1.0 / (1.0 + np.exp(-np.clip(t * logits, -30.0, 30.0)))).astype(np.float32)

    def predict_fired(self, feats: np.ndarray) -> np.ndarray:
        return (self.predict_logits(feats) >= float(self.tau_g_logit))

    def _slda_logits_tensor(self, h_in: torch.Tensor) -> torch.Tensor:
        dev_key = f"{self.head_type}:{h_in.device}"
        if dev_key not in self._torch_cache:
            assert self.slda_mu is not None and self.slda_vt is not None
            assert self.slda_delta_scale is not None and self.slda_pos_cents is not None
            mu_t = torch.as_tensor(self.slda_mu, dtype=torch.float32, device=h_in.device)
            vt_t = torch.as_tensor(self.slda_vt, dtype=torch.float32, device=h_in.device)
            ds_t = torch.as_tensor(self.slda_delta_scale, dtype=torch.float32, device=h_in.device)
            pos_t = torch.as_tensor(self.slda_pos_cents, dtype=torch.float32, device=h_in.device)
            neg_t = (
                torch.as_tensor(self.slda_neg_cents, dtype=torch.float32, device=h_in.device)
                if (self.slda_neg_cents is not None and len(self.slda_neg_cents) > 0)
                else None
            )
            self._torch_cache[dev_key] = (mu_t, vt_t, ds_t, pos_t, neg_t)
        mu_t, vt_t, ds_t, pos_t, neg_t = self._torch_cache[dev_key]
        xc = h_in - mu_t
        proj = torch.matmul(xc, vt_t.T)
        xw = float(self.slda_alpha_inv_sqrt) * xc + torch.matmul(proj * ds_t, vt_t)
        zw = xw / torch.linalg.norm(xw, dim=-1, keepdim=True).clamp_min(1e-8)
        pos_max = torch.matmul(zw, pos_t.T).max(dim=-1).values
        neg_max = torch.matmul(zw, neg_t.T).max(dim=-1).values if neg_t is not None else 0.0
        return float(self.slda_logit_scale) * (pos_max - float(self.slda_beta) * neg_max)

    def score_hidden_tensor(
        self,
        h: torch.Tensor,
        *,
        temp: Optional[float] = None,
        use_tau: bool = True,
        content_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Differentiable/GPU-resident scoring of (..., d) hidden tensor -> (logits, probs).

        When `content_mask` (`(B, T)`) is provided and `pooling` is `mean_content`/`mean_all`,
        pools `h` along `dim=1` and broadcasts the resulting `(B,)` decision back to `(B, T)`.
        When `attention_mask` (`(B, T)`) is provided and `pooling` is `causal_window` or
        `causal_multiscale`, left-pad/pad tokens are excluded from the sliding-window average.
        """
        orig_t = h.shape[1] if h.ndim == 3 else None
        h_in = h.float()
        did_pool = False

        if self.pooling == "causal_multiscale" and h_in.ndim == 3 and self.head_type == "slda_margin":
            wins = tuple(int(w) for w in self.causal_windows) if self.causal_windows else (8, 12, 16)
            scale_logits = [
                self._slda_logits_tensor(_causal_window_pool(h_in, window=w, attn_mask=attention_mask))
                for w in wins
            ]
            logits = torch.stack(scale_logits, dim=0).max(dim=0).values
        else:
            if self.pooling == "causal_window" and h_in.ndim == 3:
                h_in = _causal_window_pool(h_in, window=self.causal_window, attn_mask=attention_mask)
            elif self.pooling == "causal_ema" and h_in.ndim == 3:
                h_in = _causal_ema_pool(h_in, alpha=self.causal_ema_alpha)
            elif content_mask is not None and self.pooling in ("mean_content", "mean_all") and h_in.ndim == 3:
                cm = content_mask.to(device=h_in.device, dtype=torch.float32).unsqueeze(-1)
                denom = cm.sum(dim=1).clamp_min(1.0)
                h_in = (h_in * cm).sum(dim=1) / denom  # (B, d)
                did_pool = True

            if self.head_type == "slda_margin":
                logits = self._slda_logits_tensor(h_in)
            else:
                dev_key = f"{self.head_type}:{h_in.device}"
                if dev_key not in self._torch_cache:
                    assert self.scaler is not None and self.clf is not None
                    mean_t = torch.as_tensor(self.scaler.mean_, dtype=torch.float32, device=h_in.device)
                    scale_t = torch.as_tensor(self.scaler.scale_, dtype=torch.float32, device=h_in.device).clamp_min(1e-8)
                    w_t = torch.as_tensor(self.clf.coef_.reshape(-1), dtype=torch.float32, device=h_in.device)
                    b_f = float(self.clf.intercept_.reshape(-1)[0])
                    self._torch_cache[dev_key] = (mean_t, scale_t, w_t, b_f)
                mean_t, scale_t, w_t, b_f = self._torch_cache[dev_key]
                z = (h_in - mean_t) / scale_t
                logits = torch.matmul(z, w_t) + b_f

        shift = logits - float(self.tau_g_logit) if use_tau else logits
        t = self.gate_temp if temp is None else float(temp)
        probs = torch.sigmoid(torch.clamp(t * shift, -30.0, 30.0))
        if did_pool and orig_t is not None:
            logits = logits.unsqueeze(1).expand(-1, orig_t)
            probs = probs.unsqueeze(1).expand(-1, orig_t)
        return logits, probs

    def score_prompts(
        self,
        model: nn.Module,
        tok: Any,
        prompts: Sequence[str],
        *,
        batch_size: int = 8,
        temp: Optional[float] = None,
        use_tau: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not prompts:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        if self.pooling == "causal_multiscale" and self.head_type == "slda_margin":
            layers = get_transformer_layers(model)
            dev = get_model_device(model)
            pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0
            seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
            n_tot = len(seqs)
            order = sorted(range(n_tot), key=lambda i: len(seqs[i]))
            out_lg = np.zeros((n_tot,), dtype=np.float32)
            out_pr = np.zeros((n_tot,), dtype=np.float32)
            pre_li = int(self.layers[0])
            bs = max(1, int(batch_size))
            with torch.no_grad():
                for st in range(0, n_tot, bs):
                    idxs = order[st : st + bs]
                    batch = [seqs[i] for i in idxs]
                    mlen = max(len(s) for s in batch)
                    in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
                    amask = torch.zeros((len(batch), mlen), dtype=torch.long)
                    lens: List[int] = []
                    for bi, s in enumerate(batch):
                        in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                        amask[bi, : len(s)] = 1
                        lens.append(len(s))
                    cap: Dict[str, torch.Tensor] = {}

                    def _hk(_m: Any, _i: Any, out: Any) -> None:
                        t_h = out[0] if isinstance(out, tuple) else out
                        lg_t, pr_t = self.score_hidden_tensor(t_h, temp=temp, use_tau=use_tau)
                        cap["lg"] = lg_t.detach().float().cpu()
                        cap["pr"] = pr_t.detach().float().cpu()

                    h_pre = layers[pre_li].register_forward_hook(_hk)
                    try:
                        _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
                    except TypeError:
                        _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
                    finally:
                        h_pre.remove()

                    lg_cpu = cap["lg"].numpy()
                    pr_cpu = cap["pr"].numpy()
                    for bi, orig_i in enumerate(idxs):
                        t_end = lens[bi] - 1
                        out_lg[orig_i] = float(lg_cpu[bi, t_end])
                        out_pr[orig_i] = float(pr_cpu[bi, t_end])
            return out_lg, out_pr

        X = _extract_hidden_states(
            model,
            tok,
            prompts,
            self.layers,
            batch_size=batch_size,
            pooling=self.pooling,
            causal_window=self.causal_window,
            causal_ema_alpha=self.causal_ema_alpha,
        )
        assert isinstance(X, np.ndarray)
        logits = self.predict_logits(X)
        shift = logits - float(self.tau_g_logit) if use_tau else logits
        t = self.gate_temp if temp is None else float(temp)
        probs = (1.0 / (1.0 + np.exp(-np.clip(t * shift, -30.0, 30.0)))).astype(np.float32)
        return logits, probs


def _fit_slda_params(
    X_tr: np.ndarray,
    rel_tr: Sequence[str],
    stored_rels_set: set[str],
    lam: float = 0.3,
    max_rank: Optional[int] = None,
) -> Dict[str, Any]:
    """Closed-form thin-SVD Shrinkage-LDA whitener + L2-normalized relation centroids."""
    x_f64 = np.asarray(X_tr, dtype=np.float64)
    n, d = x_f64.shape
    mu = x_f64.mean(axis=0, keepdims=True)
    rel_arr = np.asarray(rel_tr)
    classes = sorted(set(rel_tr))
    residuals = np.empty_like(x_f64)
    for c in classes:
        m = rel_arr == c
        residuals[m] = x_f64[m] - x_f64[m].mean(axis=0, keepdims=True)
    R = residuals / np.sqrt(max(1.0, float(n)))
    _, s, vt = np.linalg.svd(R, full_matrices=False)
    trace_sw = float(np.sum(s * s))
    alpha = max(1e-8, float(lam) * (trace_sw / max(1, d)))
    eig_reg = (1.0 - float(lam)) * (s * s) + alpha
    alpha_inv_sqrt = float(alpha ** -0.5)
    delta_scale = ((eig_reg ** -0.5) - alpha_inv_sqrt).astype(np.float32)
    if max_rank is not None:
        k = int(max_rank)
        if k < 0:
            raise ValueError(f"max_rank must be >= 0, got {max_rank}")
        vt = vt[:k]
        delta_scale = delta_scale[:k]
    mu32 = mu.astype(np.float32)
    vt32 = vt.astype(np.float32)

    xc = x_f64.astype(np.float32) - mu32
    xw = alpha_inv_sqrt * xc + ((xc @ vt32.T) * delta_scale) @ vt32
    zw = xw / np.maximum(np.linalg.norm(xw, axis=-1, keepdims=True), 1e-8)

    pos_c, neg_c = [], []
    for c in classes:
        cent = zw[rel_arr == c].mean(axis=0, keepdims=True)
        cent = cent / np.maximum(np.linalg.norm(cent, axis=-1, keepdims=True), 1e-8)
        if c in stored_rels_set:
            pos_c.append(cent[0])
        else:
            neg_c.append(cent[0])
    pos_cents = np.stack(pos_c, axis=0).astype(np.float32)
    neg_cents = np.stack(neg_c, axis=0).astype(np.float32) if neg_c else np.zeros((0, d), dtype=np.float32)
    return {
        "mu": mu32,
        "vt": vt32,
        "alpha_inv_sqrt": alpha_inv_sqrt,
        "delta_scale": delta_scale,
        "pos_cents": pos_cents,
        "neg_cents": neg_cents,
    }


def _slda_raw_margin(params: Dict[str, Any], X: np.ndarray, beta: float) -> np.ndarray:
    xc = np.asarray(X, dtype=np.float32) - params["mu"]
    xw = params["alpha_inv_sqrt"] * xc + ((xc @ params["vt"].T) * params["delta_scale"]) @ params["vt"]
    zw = xw / np.maximum(np.linalg.norm(xw, axis=-1, keepdims=True), 1e-8)
    pos_max = (zw @ params["pos_cents"].T).max(axis=-1)
    if params["neg_cents"].shape[0] > 0:
        neg_max = (zw @ params["neg_cents"].T).max(axis=-1)
    else:
        neg_max = 0.0
    return (pos_max - float(beta) * neg_max).astype(np.float32)


def _strip_qa_wrapper(prompt: str) -> str:
    s = prompt
    if s.startswith("Question:"):
        s = s[len("Question:") :].lstrip()
    if s.endswith("\nAnswer:"):
        s = s[: -len("\nAnswer:")].rstrip()
    return s


def _make_lcal_prefix_snippets(prose_texts: Sequence[str], max_snippets: int = 24) -> List[str]:
    """Build deterministic 12-16 word prefix snippets ending with '. ' from calibration prose."""
    snippets: List[str] = []
    seen: set[str] = set()
    for txt in prose_texts:
        clean = re.sub(r"\s+", " ", str(txt).strip())
        words = clean.split(" ")
        if len(words) < 10:
            continue
        take = min(14, max(12, len(words)))
        cand: Optional[str] = None
        for end_w in range(min(18, len(words)), 9, -1):
            if words[end_w - 1].endswith((".", "!", "?")):
                cand = " ".join(words[:end_w]).strip() + " "
                break
        if cand is None:
            cand = " ".join(words[:take]).rstrip(" ,;:-.") + ". "
        if cand not in seen:
            seen.add(cand)
            snippets.append(cand)
        if len(snippets) >= max_snippets:
            break
    if not snippets:
        snippets = ["Here is a brief note from the background text. "]
    return snippets


def _deterministic_kmeans_labels(X: np.ndarray, k: int, seed: int = 42, n_iter: int = 15) -> np.ndarray:
    """Lightweight deterministic k-means on L2-normalized rows."""
    n = X.shape[0]
    if k <= 1 or n <= k:
        return np.zeros(n, dtype=np.int32)
    xf = np.asarray(X, dtype=np.float32)
    xn = xf / np.maximum(np.linalg.norm(xf, axis=1, keepdims=True), 1e-8)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(0, n))]
    for _ in range(1, k):
        dist = np.maximum(1.0 - (xn @ xn[chosen].T).max(axis=1), 0.0)
        total = float(dist.sum())
        if not np.isfinite(total) or total <= 0.0:
            nxt = int(rng.integers(0, n))
        else:
            nxt = int(rng.choice(n, p=(dist / total)))
        chosen.append(nxt)
    centers = xn[chosen].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(n_iter):
        new_labels = np.argmax(xn @ centers.T, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            mask = labels == ci
            if np.any(mask):
                c = xn[mask].mean(axis=0)
                centers[ci] = c / max(float(np.linalg.norm(c)), 1e-8)
    return labels


def _pool_causal_window_np(H: np.ndarray, w: int) -> np.ndarray:
    """Strictly causal sliding-window mean over `[max(0, t-w+1) .. t]` (matches PyTorch helper)."""
    hf = np.asarray(H, dtype=np.float32)
    t_len = hf.shape[0]
    win = max(1, int(w))
    if win == 1 or t_len <= 1:
        return hf.copy()
    csum = np.cumsum(hf, axis=0, dtype=np.float64)
    if t_len > win:
        shifted = np.zeros_like(csum)
        shifted[win:, :] = csum[:-win, :]
        win_sum = csum - shifted
    else:
        win_sum = csum
    counts = np.minimum(np.arange(1, t_len + 1, dtype=np.float64), float(win))[:, None]
    return (win_sum / counts).astype(np.float32)


def _pool_causal_ema_np(H: np.ndarray, alpha: float) -> np.ndarray:
    """Strictly causal O(1)-state EMA (matches PyTorch helper)."""
    hf = np.asarray(H, dtype=np.float32)
    t_len = hf.shape[0]
    a = float(min(1.0, max(1e-4, alpha)))
    one_m = 1.0 - a
    if t_len <= 1 or a >= 1.0:
        return hf.copy()
    out = np.empty_like(hf, dtype=np.float32)
    m = hf[0].astype(np.float64)
    out[0] = m.astype(np.float32)
    for ti in range(1, t_len):
        m = a * hf[ti].astype(np.float64) + one_m * m
        out[ti] = m.astype(np.float32)
    return out


@torch.no_grad()
def _extract_raw_layer_states_sorted(
    model: nn.Module,
    tok: Any,
    prompts: Sequence[str],
    layer_idx: int,
    *,
    batch_size: int = 16,
) -> Tuple[List[np.ndarray], List[List[int]]]:
    """Single-pass length-sorted extraction of raw (T_i, d) float16 states at `layer_idx`."""
    layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else 0
    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    n_tot = len(seqs)
    order = sorted(range(n_tot), key=lambda i: len(seqs[i]))
    states: List[Optional[np.ndarray]] = [None] * n_tot
    bs = max(1, int(batch_size))
    for st in range(0, n_tot, bs):
        idxs = order[st : st + bs]
        batch = [seqs[i] for i in idxs]
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(batch), mlen), dtype=torch.long)
        lens: List[int] = []
        for bi, s in enumerate(batch):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
            lens.append(len(s))
        cap: Dict[str, torch.Tensor] = {}

        def _hk(_m: Any, _i: Any, out: Any) -> None:
            t_h = out[0] if isinstance(out, tuple) else out
            cap["h"] = t_h.detach()

        h_pre = layers[int(layer_idx)].register_forward_hook(_hk)
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False)
        except TypeError:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
        finally:
            h_pre.remove()

        arr = cap["h"].float().cpu().numpy()
        for bi, orig_i in enumerate(idxs):
            states[orig_i] = arr[bi, : lens[bi], :].astype(np.float16, copy=True)
    return [s for s in states if s is not None], seqs


def _pick_loto_youden_tau(
    op_s: np.ndarray,
    on_rel_s: np.ndarray,
    on_pr_s: Optional[np.ndarray] = None,
    op_is_wrapped: Optional[np.ndarray] = None,
    cal_tpr_target: float = 0.95,
) -> float:
    """Leak-free LOTO Youden threshold sweep (`0.02..0.30` quantile range) with bleed penalty."""
    fallback = float(np.quantile(op_s, max(0.0, min(1.0, 1.0 - float(cal_tpr_target))))) if len(op_s) else 0.0
    if len(op_s) < 5:
        return fallback
    has_wrap = op_is_wrapped is not None and len(op_is_wrapped) == len(op_s) and bool(np.any(op_is_wrapped))
    has_pr = on_pr_s is not None and len(on_pr_s) > 0
    cands = np.unique(np.quantile(op_s, np.linspace(0.02, 0.30, 57)))
    best_score = -1e9
    best_c = fallback
    found = False
    for c in cands:
        tpr_all = float(np.mean(op_s >= c))
        if tpr_all < 0.80:
            continue
        if has_wrap:
            assert op_is_wrapped is not None
            if float(np.mean(op_s[op_is_wrapped] >= c)) < 0.85:
                continue
        fpr_rel = float(np.mean(on_rel_s >= c)) if len(on_rel_s) > 0 else 0.0
        if has_pr:
            assert on_pr_s is not None
            fpr_pr = float(np.mean(on_pr_s >= c))
            score = tpr_all - 1.25 * fpr_rel - 1.25 * fpr_pr
        else:
            score = tpr_all - 1.5 * fpr_rel
        if score > best_score:
            best_score = score
            best_c = float(c)
            found = True
    return best_c if found else fallback


def _score_slda_scales_np(params: Dict[str, Any], scale_mats: List[np.ndarray], beta: float) -> np.ndarray:
    if len(scale_mats) == 1:
        return _slda_raw_margin(params, scale_mats[0], beta=beta)
    return np.stack([_slda_raw_margin(params, m, beta=beta) for m in scale_mats], axis=0).max(axis=0).astype(np.float32)


def fit_slda_preband_ingress_gate(
    model: nn.Module,
    tok: Any,
    cal_stored_prompts: Sequence[str],
    cal_stored_rels: Sequence[str],
    cal_unstored_prompts: Sequence[str],
    cal_unstored_rels: Sequence[str],
    mid_band: Sequence[int],
    *,
    cal_stored_template_ids: Optional[Sequence[int]] = None,
    cal_unstored_template_ids: Optional[Sequence[int]] = None,
    pooling: Literal["last_token", "mean_all", "mean_content", "causal_window", "causal_ema", "causal_multiscale"] = "causal_multiscale",
    causal_window: int = 12,
    causal_ema_alpha: float = 0.15,
    causal_windows: Tuple[int, ...] = (8, 12, 16),
    cal_prose_texts: Optional[Sequence[str]] = None,
    multi_context_cal: Optional[bool] = None,
    prose_k: int = 4,
    tau_mode: Literal["youden", "quantile"] = "youden",
    seed: int = 42,
    lam: float = 0.3,
    beta: float = 0.5,
    gate_temp: float = 3.0,
    cal_tpr_target: float = 0.95,
    batch_size: int = 16,
    max_rank: Optional[int] = None,
) -> PreBandIngressGate:
    """Fit a strictly causal, 1-pass Shrinkage-LDA PreBandIngressGate.

    Supports fluent LLM per-token multi-scale causal pooling (`causal_multiscale`, default)
    with multi-context calibration (wrapped + bare + `cal_prose_texts`-prefixed) and
    background prose negative clustering (`__prose_0__`..`__prose_{k-1}__`).
    """
    if not cal_stored_prompts or not cal_unstored_prompts:
        raise ValueError("Need non-empty CAL stored & unstored prompts for Shrinkage-LDA gate.")
    layer_pre = max(0, int(min(mid_band)) - 1)
    layers = [layer_pre]
    wins = tuple(int(w) for w in causal_windows) if causal_windows else (8, 12, 16)
    is_causal_per_tok = pooling in ("causal_window", "causal_ema", "causal_multiscale")
    use_multi_ctx = bool(multi_context_cal) if multi_context_cal is not None else is_causal_per_tok
    prose_list = [str(t) for t in cal_prose_texts if str(t).strip()] if cal_prose_texts else []
    use_prose = len(prose_list) > 0

    raw_pos_tids = list(cal_stored_template_ids) if cal_stored_template_ids is not None else [0] * len(cal_stored_prompts)
    raw_neg_tids = list(cal_unstored_template_ids) if cal_unstored_template_ids is not None else [0] * len(cal_unstored_prompts)
    uniq_t_init = sorted(set(int(t) for t in raw_pos_tids)) or [0]

    # Paragraph-grouped fold assignment so LOTO CV holds out entire L_cal paragraphs (zero leakage).
    para_fold_by_text: Dict[str, int] = {}
    for txt in prose_list:
        if txt not in para_fold_by_text:
            para_fold_by_text[txt] = uniq_t_init[len(para_fold_by_text) % len(uniq_t_init)]

    snippets: List[str] = []
    snippet_fold_map: Dict[str, int] = {}
    snippets_by_fold: Dict[int, List[str]] = defaultdict(list)
    if use_multi_ctx and use_prose:
        seen_sn: set[str] = set()
        for txt, f_id in para_fold_by_text.items():
            sn_list = _make_lcal_prefix_snippets([txt], max_snippets=1)
            for cand in sn_list:
                if cand == "Here is a brief note from the background text. " and len(prose_list) > 1:
                    continue
                if cand not in seen_sn:
                    seen_sn.add(cand)
                    snippets.append(cand)
                    snippet_fold_map[cand] = f_id
                    snippets_by_fold[f_id].append(cand)
                if len(snippets) >= 24:
                    break
            if len(snippets) >= 24:
                break
        if not snippets:
            snippets = _make_lcal_prefix_snippets(prose_list, max_snippets=24)
            for i_sn, cand in enumerate(snippets):
                f_id = uniq_t_init[i_sn % len(uniq_t_init)]
                snippet_fold_map[cand] = f_id
                snippets_by_fold[f_id].append(cand)

    def _expand_views(
        prompts: Sequence[str], rels: Sequence[str], tids: Sequence[int], seed_off: int
    ) -> Tuple[List[str], List[str], List[int], List[bool], List[Tuple[str, str, int]]]:
        """Return (prompts, rels, tids, is_wrapped, prefixed_meta[(full_p, prefix, para_fold)])."""
        out_p: List[str] = []
        out_r: List[str] = []
        out_t: List[int] = []
        out_w: List[bool] = []
        pref_meta: List[Tuple[str, str, int]] = []
        if not use_multi_ctx:
            for p, r, t in zip(prompts, rels, tids):
                out_p.append(p)
                out_r.append(str(r))
                out_t.append(int(t))
                out_w.append(True)
            return out_p, out_r, out_t, out_w, pref_meta

        groups: Dict[Tuple[str, int], List[int]] = defaultdict(list)
        for i, (r, t) in enumerate(zip(rels, tids)):
            groups[(str(r), int(t))].append(i)
        sn_idx = seed_off
        for key in sorted(groups.keys()):
            idxs = groups[key]
            half = max(1, len(idxs) // 2)
            for pos_i, orig_i in enumerate(idxs):
                p = prompts[orig_i]
                r = str(rels[orig_i])
                tid = int(tids[orig_i])
                out_p.append(p)
                out_r.append(r)
                out_t.append(tid)
                out_w.append(True)
                q = _strip_qa_wrapper(p)
                if pos_i < half or not snippets:
                    out_p.append(q)
                    out_r.append(r)
                    out_t.append(tid)
                    out_w.append(False)
                else:
                    fold_sns = snippets_by_fold.get(tid)
                    if len(uniq_t_init) >= 2 and fold_sns:
                        pref = fold_sns[sn_idx % len(fold_sns)]
                        p_fold = tid
                    else:
                        pref = snippets[sn_idx % len(snippets)]
                        p_fold = int(snippet_fold_map.get(pref, uniq_t_init[0]))
                    sn_idx += 1
                    fp = pref + q
                    out_p.append(fp)
                    out_r.append(r)
                    out_t.append(tid)
                    out_w.append(False)
                    pref_meta.append((fp, pref, p_fold))
        return out_p, out_r, out_t, out_w, pref_meta

    pos_p, pos_rels, pos_tids_l, pos_wrap_l, pos_pref_meta = _expand_views(
        cal_stored_prompts, cal_stored_rels, raw_pos_tids, seed_off=0
    )
    neg_p, neg_rels, neg_tids_l, _neg_wrap_l, neg_pref_meta = _expand_views(
        cal_unstored_prompts, cal_unstored_rels, raw_neg_tids, seed_off=11
    )

    all_cal_prompts = list(pos_p) + list(neg_p) + prose_list
    uniq_p = list(dict.fromkeys(all_cal_prompts))
    p2i = {p: i for i, p in enumerate(uniq_p)}

    raw_states, seqs = _extract_raw_layer_states_sorted(model, tok, uniq_p, layer_pre, batch_size=batch_size)
    n_scales = len(wins) if pooling == "causal_multiscale" else 1
    _seq_pool_cache: Dict[int, List[np.ndarray]] = {}

    def _get_pooled_seq(idx: int) -> List[np.ndarray]:
        if idx in _seq_pool_cache:
            return _seq_pool_cache[idx]
        H = raw_states[idx]
        if pooling == "causal_multiscale":
            res = [_pool_causal_window_np(H, w) for w in wins]
        elif pooling == "causal_window":
            res = [_pool_causal_window_np(H, causal_window)]
        elif pooling == "causal_ema":
            res = [_pool_causal_ema_np(H, causal_ema_alpha)]
        else:
            res = []
        _seq_pool_cache[idx] = res
        return res

    def _vec_at(prompt: str, t_idx: int) -> List[np.ndarray]:
        idx = p2i[prompt]
        H = raw_states[idx]
        if pooling == "last_token":
            t_eff = (H.shape[0] - 1) if t_idx == -1 else max(0, min(t_idx, H.shape[0] - 1))
            return [H[t_eff].astype(np.float32)]
        if pooling == "mean_all":
            if t_idx == -1 or t_idx >= H.shape[0] - 1:
                return [H.astype(np.float32).mean(axis=0)]
            return [H[: max(1, t_idx + 1)].astype(np.float32).mean(axis=0)]
        if pooling == "mean_content":
            if t_idx == -1 or t_idx >= H.shape[0] - 1:
                c0, c1 = _find_content_span(tok, uniq_p[idx], seqs[idx])
                sub = H[c0:c1] if (0 <= c0 < c1 <= H.shape[0]) else H
                return [sub.astype(np.float32).mean(axis=0)]
            return [H[: max(1, t_idx + 1)].astype(np.float32).mean(axis=0)]
        s_list = _get_pooled_seq(idx)
        t_eff = (s_list[0].shape[0] - 1) if t_idx == -1 else max(0, min(t_idx, s_list[0].shape[0] - 1))
        return [arr[t_eff] for arr in s_list]

    def _end_mats(prompts_seq: Sequence[str]) -> List[np.ndarray]:
        buckets: List[List[np.ndarray]] = [[] for _ in range(n_scales)]
        for p in prompts_seq:
            vs = _vec_at(p, -1)
            for si in range(n_scales):
                buckets[si].append(vs[si])
        return [np.stack(b, axis=0).astype(np.float32) for b in buckets]

    pos_mats = _end_mats(pos_p)
    neg_mats = _end_mats(neg_p)

    # Leak-free prose negatives from `cal_prose_texts` and calibration prefix-end tokens
    pr_mats: Optional[List[np.ndarray]] = None
    pr_rels: List[str] = []
    prose_ref_folds: List[int] = []
    if use_prose:
        uniq_lcal: List[Tuple[str, int]] = []
        uniq_lcal_folds: List[int] = []
        seen_pr: set[Tuple[str, int]] = set()
        for txt in prose_list:
            f_id = int(para_fold_by_text[txt])
            t_len = len(seqs[p2i[txt]])
            cands_t = [t for t in (10, 20, 30, t_len - 1) if 6 <= t < t_len]
            if not cands_t and t_len >= 2:
                cands_t = [t_len - 1]
            for tp_i in cands_t:
                pair = (txt, int(tp_i))
                if pair not in seen_pr:
                    seen_pr.add(pair)
                    uniq_lcal.append(pair)
                    uniq_lcal_folds.append(f_id)
        pref_refs: List[Tuple[str, int]] = []
        pref_refs_folds: List[int] = []
        for fp, pref, p_fold in pos_pref_meta + neg_pref_meta:
            f_ids = seqs[p2i[fp]]
            pref_ids = tok.encode(pref.rstrip(), add_special_tokens=True)
            n_pref = max(1, min(len(pref_ids), len(f_ids) - 2))
            t_end = n_pref - 1
            if 6 <= t_end < len(f_ids):
                pair = (fp, int(t_end))
                if pair not in seen_pr:
                    seen_pr.add(pair)
                    pref_refs.append(pair)
                    pref_refs_folds.append(int(p_fold))
        prose_refs = uniq_lcal + pref_refs
        prose_ref_folds = uniq_lcal_folds + pref_refs_folds
        max_prose = 120
        if len(prose_refs) > max_prose:
            rng = np.random.default_rng(seed)
            n_l = min(len(uniq_lcal), (max_prose * 2) // 3)
            n_p = min(len(pref_refs), max_prose - n_l)
            if n_l + n_p < max_prose and len(uniq_lcal) > n_l:
                n_l = min(len(uniq_lcal), max_prose - n_p)
            il = sorted(rng.choice(len(uniq_lcal), size=n_l, replace=False).tolist()) if n_l > 0 else []
            ip = sorted(rng.choice(len(pref_refs), size=n_p, replace=False).tolist()) if n_p > 0 else []
            prose_refs = [uniq_lcal[i] for i in il] + [pref_refs[i] for i in ip]
            prose_ref_folds = [uniq_lcal_folds[i] for i in il] + [pref_refs_folds[i] for i in ip]
        if prose_refs:
            buckets_pr: List[List[np.ndarray]] = [[] for _ in range(n_scales)]
            for p_ref, t_ref in prose_refs:
                vs = _vec_at(p_ref, t_ref)
                for si in range(n_scales):
                    buckets_pr[si].append(vs[si])
            pr_mats = [np.stack(b, axis=0).astype(np.float32) for b in buckets_pr]
            k_eff = min(max(1, int(prose_k)), len(prose_refs))
            if k_eff <= 1:
                pr_rels = ["__prose__"] * len(prose_refs)
            else:
                x_cl = pr_mats[0] if n_scales == 1 else np.mean(np.stack(pr_mats, axis=0), axis=0)
                labs = _deterministic_kmeans_labels(x_cl, k=k_eff, seed=seed, n_iter=15)
                pr_rels = [f"__prose_{int(lb)}__" for lb in labs]

    def _stack(mats: List[np.ndarray], rels_in: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
        if len(mats) == 1:
            return mats[0], list(rels_in)
        return np.concatenate(mats, axis=0), list(rels_in) * len(mats)

    stored_rels_set = set(pos_rels)
    x_pos_f, r_pos_f = _stack(pos_mats, pos_rels)
    x_neg_f, r_neg_f = _stack(neg_mats, neg_rels)
    if pr_mats is not None:
        x_pr_f, r_pr_f = _stack(pr_mats, pr_rels)
        x_full = np.concatenate([x_pos_f, x_neg_f, x_pr_f], axis=0)
        r_full = r_pos_f + r_neg_f + r_pr_f
    else:
        x_full = np.concatenate([x_pos_f, x_neg_f], axis=0)
        r_full = r_pos_f + r_neg_f
    full_params = _fit_slda_params(x_full, r_full, stored_rels_set, lam=lam, max_rank=max_rank)

    # LOTO cross-template CV for out-of-distribution threshold & unit-scale logit calibration
    p_tids = np.asarray(pos_tids_l, dtype=np.int32)
    n_tids = np.asarray(neg_tids_l, dtype=np.int32)
    p_wrap = np.asarray(pos_wrap_l, dtype=bool)
    uniq_t = sorted(set(int(t) for t in p_tids.tolist()))
    pr_tids = (
        np.asarray(prose_ref_folds, dtype=np.int32)
        if (pr_mats is not None and uniq_t and len(prose_ref_folds) == len(pr_rels))
        else None
    )

    oof_pos_raw: List[np.ndarray] = []
    oof_pos_wrap: List[np.ndarray] = []
    oof_neg_raw: List[np.ndarray] = []
    oof_pr_raw: List[np.ndarray] = []
    if len(uniq_t) >= 2:
        for held_t in uniq_t:
            tp, vp = p_tids != held_t, p_tids == held_t
            tn, vn = n_tids != held_t, n_tids == held_t
            if not np.any(tp) or not np.any(vp):
                continue
            xpt, rpt = _stack([m[tp] for m in pos_mats], [pos_rels[i] for i in np.where(tp)[0]])
            parts_x = [xpt]
            parts_r = list(rpt)
            if np.any(tn):
                xnt, rnt = _stack([m[tn] for m in neg_mats], [neg_rels[i] for i in np.where(tn)[0]])
                parts_x.append(xnt)
                parts_r.extend(rnt)
            if pr_mats is not None and pr_tids is not None:
                tpr = pr_tids != held_t
                if np.any(tpr):
                    xprt, rprt = _stack([m[tpr] for m in pr_mats], [pr_rels[i] for i in np.where(tpr)[0]])
                    parts_x.append(xprt)
                    parts_r.extend(rprt)
            p_l = _fit_slda_params(np.concatenate(parts_x, axis=0), parts_r, stored_rels_set, lam=lam, max_rank=max_rank)
            oof_pos_raw.append(_score_slda_scales_np(p_l, [m[vp] for m in pos_mats], beta=beta))
            oof_pos_wrap.append(p_wrap[vp])
            if np.any(vn):
                oof_neg_raw.append(_score_slda_scales_np(p_l, [m[vn] for m in neg_mats], beta=beta))
            if pr_mats is not None and pr_tids is not None:
                vpr = pr_tids == held_t
                if np.any(vpr):
                    oof_pr_raw.append(_score_slda_scales_np(p_l, [m[vpr] for m in pr_mats], beta=beta))

    if oof_pos_raw and oof_neg_raw:
        op = np.concatenate(oof_pos_raw, axis=0)
        op_w = np.concatenate(oof_pos_wrap, axis=0)
        on_rel = np.concatenate(oof_neg_raw, axis=0)
        on_pr = np.concatenate(oof_pr_raw, axis=0) if oof_pr_raw else None
    else:
        op = _score_slda_scales_np(full_params, pos_mats, beta=beta)
        op_w = p_wrap
        on_rel = _score_slda_scales_np(full_params, neg_mats, beta=beta)
        on_pr = _score_slda_scales_np(full_params, pr_mats, beta=beta) if pr_mats is not None else None

    all_oof = [op, on_rel] + ([on_pr] if on_pr is not None and len(on_pr) > 0 else [])
    oof_std = max(float(np.std(np.concatenate(all_oof, axis=0))), 0.05)
    slda_logit_scale = 1.0 / oof_std

    op_scaled = slda_logit_scale * op
    on_rel_scaled = slda_logit_scale * on_rel
    on_pr_scaled = (slda_logit_scale * on_pr) if on_pr is not None else None

    if tau_mode == "youden" and (len(on_rel_scaled) > 0 or (on_pr_scaled is not None and len(on_pr_scaled) > 0)):
        tau_g_logit = _pick_loto_youden_tau(
            op_scaled, on_rel_scaled, on_pr_scaled, op_is_wrapped=op_w, cal_tpr_target=cal_tpr_target
        )
    else:
        q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
        tau_g_logit = float(np.quantile(op_scaled, q_lo)) if len(op_scaled) else 0.0

    cal_tpr = float(np.mean(op_scaled >= tau_g_logit)) if len(op_scaled) else 0.0
    cal_tnr = float(np.mean(on_rel_scaled < tau_g_logit)) if len(on_rel_scaled) else 0.0
    y_oof = np.concatenate([np.ones(len(op_scaled)), np.zeros(len(on_rel_scaled))])
    s_oof = np.concatenate([op_scaled, on_rel_scaled])
    tr_auroc = float(roc_auc_score(y_oof, s_oof)) if len(np.unique(y_oof)) >= 2 else 0.5

    size_bytes_fp16 = int(
        2 * (
            full_params["mu"].size
            + full_params["vt"].size
            + full_params["delta_scale"].size
            + full_params["pos_cents"].size
            + full_params["neg_cents"].size
            + 4
        )
    )
    return PreBandIngressGate(
        layers=layers,
        include_post_tap=False,
        scaler=None,
        clf=None,
        gate_temp=float(gate_temp),
        tau_g_logit=float(tau_g_logit),
        train_auroc=round(tr_auroc, 4),
        cal_tpr=round(cal_tpr, 4),
        cal_tnr=round(cal_tnr, 4),
        size_bytes_fp16=size_bytes_fp16,
        head_type="slda_margin",
        pooling=pooling,
        slda_mu=full_params["mu"],
        slda_vt=full_params["vt"],
        slda_alpha_inv_sqrt=full_params["alpha_inv_sqrt"],
        slda_delta_scale=full_params["delta_scale"],
        slda_pos_cents=full_params["pos_cents"],
        slda_neg_cents=full_params["neg_cents"],
        slda_beta=float(beta),
        slda_logit_scale=float(slda_logit_scale),
        causal_window=int(causal_window),
        causal_ema_alpha=float(causal_ema_alpha),
        causal_windows=wins,
    )


def fit_preband_ingress_gate(
    model: nn.Module,
    tok: Any,
    cal_null_entities: Sequence[str],
    mid_band: Sequence[int],
    *,
    bench: Optional[Dict[str, Any]] = None,
    in_db_facts_for_tau: Optional[Sequence[Any]] = None,
    include_post_tap: bool = False,
    gate_temp: float = 3.0,
    c_reg: float = 0.25,
    cal_tpr_target: float = 0.98,
    batch_size: int = 8,
    include_old_world_neg: bool = True,
) -> PreBandIngressGate:
    """Fit an entity-free Ingress Gate strictly on `CAL_NULL` entities (zero `IN_DB` entities!).

    When `include_post_tap=False` (default), taps ONLY `h_{l_pre}` strictly BEFORE `mid_band`
    so the gate is causally usable inside a single forward pass before cartridge deltas fire.
    """
    layer_pre = max(0, int(min(mid_band)) - 1)
    layer_mid = int(max(mid_band))
    layers = [layer_pre, layer_mid] if include_post_tap else [layer_pre]

    pos_prompts: List[str] = []
    neg_prompts: List[str] = []
    for ent in cal_null_entities:
        # Balanced Relation-First + Entity-First stored schema templates (identical frame family)
        pos_prompts.extend([
            wrap_qa(f"Which league does {ent} belong to?"),
            wrap_qa(f"{ent} belongs to which league?"),
            wrap_qa(f"Which league is {ent} in?"),
            wrap_qa(f"What banner color does {ent} fly?"),
            wrap_qa(f"{ent} flies what banner color?"),
            wrap_qa(f"What is the banner color of {ent}?"),
        ])
        for _rel, rf_t, ef_t in DEFAULT_CAL_NEG_RELATIONS:
            neg_prompts.append(wrap_qa(rf_t.format(ent=ent)))
            neg_prompts.append(wrap_qa(ef_t.format(ent=ent)))

    if bench is not None:
        if include_old_world_neg and "F_cal" in bench:
            neg_prompts.extend([it.prompt for it in bench["F_cal"][:24]])
        if "R_cal" in bench:
            neg_prompts.extend([it.prompt for it in bench["R_cal"][:24]])
        if "L_cal" in bench:
            neg_prompts.extend([str(x)[:180] for x in bench["L_cal"][:12]])
        if "AXIS1_FORMAT_BALANCED_CAL" in bench:
            ax1_cal = bench["AXIS1_FORMAT_BALANCED_CAL"]
            for k in ("neg_short_wh", "neg_completions", "pos_verbose_yn", "pos_completions"):
                neg_prompts.extend([it.prompt for it in ax1_cal.get(k, [])])

    X_pos = _extract_hidden_states(model, tok, pos_prompts, layers, batch_size=batch_size)
    X_neg = _extract_hidden_states(model, tok, neg_prompts, layers, batch_size=batch_size)
    assert isinstance(X_pos, np.ndarray) and isinstance(X_neg, np.ndarray)

    X_all = np.concatenate([X_pos, X_neg], axis=0)
    y_all = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))])

    scaler = StandardScaler().fit(X_all)
    clf = _make_logreg(alpha=1.0 / max(float(c_reg), 1e-6), max_iter=500, class_weight="balanced")
    clf.fit(scaler.transform(X_all), y_all)

    tr_logits = clf.decision_function(scaler.transform(X_all))
    tr_auroc = float(roc_auc_score(y_all, tr_logits)) if len(np.unique(y_all)) >= 2 else 0.5

    # Calibrate tau_g_logit for HIGH sensitivity (avoiding exp10_v2's 84.4% bottleneck!)
    pos_cal_logits = tr_logits[: len(X_pos)]
    neg_cal_logits = tr_logits[len(X_pos) :]
    if in_db_facts_for_tau is not None:
        cal_in_prompts, _ = build_in_db_cal_prompts(in_db_facts_for_tau, use_cal_qa=True)
        if cal_in_prompts:
            X_in_cal = _extract_hidden_states(model, tok, cal_in_prompts, layers, batch_size=batch_size)
            assert isinstance(X_in_cal, np.ndarray)
            pos_cal_logits = clf.decision_function(scaler.transform(X_in_cal))

    q_lo = max(0.0, min(1.0, 1.0 - float(cal_tpr_target)))
    pos_q = float(np.quantile(pos_cal_logits, q_lo)) if len(pos_cal_logits) else 0.0
    neg_p95 = float(np.quantile(neg_cal_logits, 0.95)) if len(neg_cal_logits) else 0.0
    if pos_q >= neg_p95:
        # Clean separation: pick conservative high-sensitivity point between neg_p95 and pos_q
        tau_g_logit = neg_p95 + 0.25 * (pos_q - neg_p95)
    else:
        # Overlap: honor high-sensitivity TPR target so Ingress doesn't starve Egress
        tau_g_logit = pos_q

    cal_tpr = float(np.mean(pos_cal_logits >= tau_g_logit)) if len(pos_cal_logits) else 0.0
    cal_tnr = float(np.mean(neg_cal_logits < tau_g_logit)) if len(neg_cal_logits) else 0.0
    size_bytes_fp16 = int((clf.coef_.size + 1) * 2)

    return PreBandIngressGate(
        layers=layers,
        include_post_tap=bool(include_post_tap),
        scaler=scaler,
        clf=clf,
        gate_temp=float(gate_temp),
        tau_g_logit=float(tau_g_logit),
        train_auroc=round(tr_auroc, 4),
        cal_tpr=round(cal_tpr, 4),
        cal_tnr=round(cal_tnr, 4),
        size_bytes_fp16=size_bytes_fp16,
    )
