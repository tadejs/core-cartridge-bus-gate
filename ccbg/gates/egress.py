"""1-pass local mid-band Egress Gate reading L_bind features and EOS-masked sharpness."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .._bus_common import _find_content_span
from ..env import get_model_device, get_transformer_layers
from ..operators import DBCartridge
from ..splice import (
    _make_logreg,
    build_in_db_cal_prompts,
    compute_masked_margin_and_entropy,
    get_special_token_ids,
)
from .ingress import PreBandIngressGate
from .keymatch import _psi_log_rel_write


@dataclass
class LocalMidBandEgress:
    """1-pass parallel-branch Egress reading ONLY local L_bind features + EOS-masked sharpness.

    Avoids late-layer CAC abstention directions (which sign-flipped on SmolLM2-1.7B in exp13).
    """
    layers: List[int]
    scaler_2a: StandardScaler
    clf_2a: LogisticRegression
    scaler_2b: StandardScaler
    clf_2b: LogisticRegression
    s_key_floor: Optional[float] = None
    tau_c: float = 0.50
    use_pure_cos: bool = False
    index_free: bool = False
    rel_write_floor: Optional[float] = None
    use_log_rel_write: bool = False
    n_layer_feats: int = 0

    def _build_index_free_2a(self, feats: Dict[str, np.ndarray]) -> np.ndarray:
        cols = [
            _psi_log_rel_write(feats["rel_write_last"], use_log=self.use_log_rel_write),
            _psi_log_rel_write(feats["rel_write_max"], use_log=self.use_log_rel_write),
            _psi_log_rel_write(feats["rel_write_mean"], use_log=self.use_log_rel_write),
        ]
        x_2a = np.stack(cols, axis=-1).astype(np.float64)
        if self.n_layer_feats > 0 and "rel_write_layer_max" in feats:
            lmax = np.asarray(feats["rel_write_layer_max"], dtype=np.float64)[:, : self.n_layer_feats]
            lmax = _psi_log_rel_write(lmax, use_log=self.use_log_rel_write)
            x_2a = np.concatenate([x_2a, lmax], axis=-1)
        return x_2a

    def predict_from_features(
        self,
        feats: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.index_free:
            sk = feats["s_key_cos_max"] if (self.use_pure_cos and "s_key_cos_max" in feats) else feats["s_key"]
            return self.predict_components(
                sk,
                feats["rel_write_last"],
                feats["rel_write_max"],
                feats["vocab_margin"],
                feats["H_out"],
            )
        x_2a = self._build_index_free_2a(feats)
        x_2b = np.stack([feats["vocab_margin"], -feats["H_out"]], axis=-1).astype(np.float64)
        p_2a = self.clf_2a.predict_proba(self.scaler_2a.transform(x_2a))[:, 1].astype(np.float32)
        if self.rel_write_floor is not None:
            p_2a = np.where(
                np.asarray(feats["rel_write_max"]) >= float(self.rel_write_floor),
                p_2a,
                np.minimum(p_2a, 0.05),
            )
        p_2b = self.clf_2b.predict_proba(self.scaler_2b.transform(x_2b))[:, 1].astype(np.float32)
        return p_2a, p_2b, (p_2a * p_2b).astype(np.float32)

    def predict_components(
        self,
        s_key: np.ndarray,
        rel_write_last: np.ndarray,
        rel_write_max: np.ndarray,
        vocab_margin: np.ndarray,
        H_out: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_2a = np.stack([s_key, rel_write_last, rel_write_max], axis=-1).astype(np.float64)
        x_2b = np.stack([vocab_margin, -H_out], axis=-1).astype(np.float64)
        p_2a = self.clf_2a.predict_proba(self.scaler_2a.transform(x_2a))[:, 1].astype(np.float32)
        if self.s_key_floor is not None:
            p_2a = np.where(np.asarray(s_key) >= float(self.s_key_floor), p_2a, np.minimum(p_2a, 0.25))
        p_2b = self.clf_2b.predict_proba(self.scaler_2b.transform(x_2b))[:, 1].astype(np.float32)
        return p_2a, p_2b, (p_2a * p_2b).astype(np.float32)


def extract_local_egress_features(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    prompts: Sequence[str],
    *,
    special_ids: Optional[Sequence[int]] = None,
    batch_size: int = 8,
    ingress_gate: Optional[PreBandIngressGate] = None,
    apply_ingress_scale: bool = False,
    use_composed_rel_write: Optional[bool] = None,
    eps: float = 1e-4,
) -> Dict[str, np.ndarray]:
    """Extract 1-pass local L_bind features (`s_key`, `rel_write_last/max`, `vocab_margin`, `H_out`)."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    db_layers = sorted(cartridge.layers)
    pid = getattr(tok, "pad_token_id", None)
    if pid is None:
        pid = getattr(tok, "eos_token_id", None)
    pad_id = int(pid) if pid is not None else 0
    sp_ids = list(special_ids) if special_ids is not None else get_special_token_ids(tok)

    k_raw = cartridge.metadata.get("K_train") or {}
    m_raw = cartridge.metadata.get("a_anchor_mean") or {}
    do_composed = (
        bool(cartridge.metadata.get("index_free") or not k_raw)
        if use_composed_rel_write is None
        else bool(use_composed_rel_write)
    )
    eps_f = float(eps)
    d_map: Dict[int, torch.Tensor] = {}
    k_map: Dict[int, torch.Tensor] = {}
    m_map: Dict[int, torch.Tensor] = {}
    aux_proj_map: Dict[int, Dict[str, torch.Tensor]] = {}
    for li in db_layers:
        ldev = all_layers[li].mlp.down_proj.weight.device
        d_map[li] = torch.as_tensor(cartridge.deltas[li], dtype=torch.float32, device=ldev)
        if li in k_raw:
            k_map[li] = torch.as_tensor(k_raw[li], dtype=torch.float32, device=ldev)
        if li in m_raw:
            m_map[li] = torch.as_tensor(m_raw[li], dtype=torch.float32, device=ldev)
        pmap = cartridge.proj_deltas.get(li, {}) if cartridge.proj_deltas else {}
        for pr in ("gate_proj", "up_proj"):
            if pr in pmap:
                pdev = getattr(all_layers[li].mlp, pr).weight.device
                aux_proj_map.setdefault(li, {})[pr] = torch.as_tensor(pmap[pr], dtype=torch.float32, device=pdev)

    use_mlp_u = False
    if db_layers:
        d_model = int(all_layers[db_layers[0]].mlp.down_proj.weight.shape[0])
        d_ff = int(all_layers[db_layers[0]].mlp.down_proj.weight.shape[1])
        use_mlp_u = (cartridge.metadata.get("key_space") == "mlp_u") or any(
            k_map[li].shape[0] == d_model and d_model != d_ff for li in k_map
        )

    seqs = [tok.encode(p, add_special_tokens=True) for p in prompts]
    need_cspan = (
        ingress_gate is not None
        and not ingress_gate.include_post_tap
        and ingress_gate.pooling == "mean_content"
    )
    all_spans = [_find_content_span(tok, p, s) for p, s in zip(prompts, seqs)] if need_cspan else None
    first_db_layer = db_layers[0] if db_layers else None
    s_key_list: List[float] = []
    s_key_cos_list: List[float] = []
    rw_last_list: List[float] = []
    rw_max_list: List[float] = []
    rw_mean_list: List[float] = []
    rw_layer_max_list: List[List[float]] = []
    rw_layer_last_list: List[List[float]] = []
    margin_list: List[float] = []
    h_out_list: List[float] = []
    top1_list: List[int] = []
    g_rel_list: List[float] = []
    g_rel_logit_list: List[float] = []

    with torch.no_grad():
        for st in range(0, len(seqs), max(1, int(batch_size))):
            batch = seqs[st : st + max(1, int(batch_size))]
            b_spans = all_spans[st : st + max(1, int(batch_size))] if all_spans is not None else None
            mlen = max(len(s) for s in batch)
            in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(batch), mlen), dtype=torch.long)
            lens: List[int] = []
            for bi, s in enumerate(batch):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1
                lens.append(len(s))

            act_buf: Dict[int, torch.Tensor] = {}
            u_buf: Dict[int, torch.Tensor] = {}
            g0_buf: Dict[int, torch.Tensor] = {}
            u0_buf: Dict[int, torch.Tensor] = {}
            base_norm_buf: Dict[int, torch.Tensor] = {}
            composed_rw_buf: Dict[int, torch.Tensor] = {}
            pre_gate_buf: Dict[str, torch.Tensor] = {}
            pre_h_buf: Dict[int, torch.Tensor] = {}
            handles: List[Any] = []

            if ingress_gate is not None and not ingress_gate.include_post_tap:
                pre_layers = list(ingress_gate.layers)
                pre_trigger = max(pre_layers)
                content_mask_t: Optional[torch.Tensor] = None
                if ingress_gate.pooling == "mean_all":
                    content_mask_t = amask.float()
                elif ingress_gate.pooling == "mean_content":
                    cm = torch.zeros((len(batch), mlen), dtype=torch.float32)
                    assert b_spans is not None
                    for bi, slen in enumerate(lens):
                        c0, c1 = b_spans[bi]
                        if 0 <= c0 < c1 <= slen:
                            cm[bi, c0:c1] = 1.0
                        else:
                            cm[bi, :slen] = 1.0
                    content_mask_t = cm

                for pre_li in pre_layers:
                    def _pre_g(_m: Any, _i: Any, out: Any, idx: int = pre_li) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        pre_h_buf[idx] = t.detach()
                        if idx == pre_trigger:
                            h_cat = torch.cat([pre_h_buf[li].to(t.device) for li in pre_layers], dim=-1)
                            _lg, pr = ingress_gate.score_hidden_tensor(
                                h_cat, use_tau=True, content_mask=content_mask_t
                            )
                            pre_gate_buf["logits"] = _lg.detach()
                            pre_gate_buf["probs"] = pr.detach()

                    handles.append(all_layers[pre_li].register_forward_hook(_pre_g))

            for li in db_layers:
                mlp_mod = all_layers[li].mlp
                aux_map = aux_proj_map.get(li, {})
                has_g_or_u = bool(aux_map)
                if use_mlp_u:
                    if hasattr(mlp_mod, "up_proj"):
                        def _pre_u(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                            u_buf[idx] = inp[0].detach().float()
                        handles.append(mlp_mod.up_proj.register_forward_pre_hook(_pre_u))
                    else:
                        def _pre_u_mlp(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                            u_buf[idx] = inp[0].detach().float()
                        handles.append(mlp_mod.register_forward_pre_hook(_pre_u_mlp))

                if do_composed and has_g_or_u:
                    for pr_name in ("gate_proj", "up_proj"):
                        if not hasattr(mlp_mod, pr_name):
                            continue
                        D_aux = aux_map.get(pr_name)
                        target_buf = g0_buf if pr_name == "gate_proj" else u0_buf

                        def _ah_comp(
                            _m: Any,
                            inp: Tuple[Any, ...],
                            out: torch.Tensor,
                            idx: int = li,
                            D_t: Optional[torch.Tensor] = D_aux,
                            t_buf: Dict[int, torch.Tensor] = target_buf,
                        ) -> torch.Tensor:
                            t_buf[idx] = out.detach().float()
                            if D_t is None:
                                return out
                            x = inp[0].detach().float()
                            delta = x @ D_t.T
                            if apply_ingress_scale and "probs" in pre_gate_buf:
                                sc = pre_gate_buf["probs"].to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
                                delta = delta * sc
                            return out + delta.to(out.dtype)

                        handles.append(getattr(mlp_mod, pr_name).register_forward_hook(_ah_comp))
                else:
                    for pr_name, D_aux in aux_map.items():
                        def _ah(_m: Any, inp: Tuple[Any, ...], out: torch.Tensor, D_t: torch.Tensor = D_aux) -> torch.Tensor:
                            x = inp[0].detach().float()
                            delta = x @ D_t.T
                            if apply_ingress_scale and "probs" in pre_gate_buf:
                                sc = pre_gate_buf["probs"].to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
                                delta = delta * sc
                            return out + delta.to(out.dtype)

                        handles.append(getattr(mlp_mod, pr_name).register_forward_hook(_ah))

                D = d_map[li]
                down_mod = mlp_mod.down_proj

                def _dh(
                    _m: Any,
                    inp: Tuple[Any, ...],
                    out: torch.Tensor,
                    idx: int = li,
                    D_t: torch.Tensor = D,
                    dm: nn.Module = down_mod,
                    need_da: bool = (do_composed and has_g_or_u),
                ) -> torch.Tensor:
                    a = inp[0].detach().float()
                    act_buf[idx] = a
                    out_f = out.detach().float()
                    delta = a @ D_t.T
                    if apply_ingress_scale and "probs" in pre_gate_buf:
                        sc = pre_gate_buf["probs"].to(device=delta.device, dtype=delta.dtype).unsqueeze(-1)
                        delta = delta * sc
                    if do_composed:
                        if need_da and idx in g0_buf and idx in u0_buf:
                            a0 = F.silu(g0_buf[idx]) * u0_buf[idx]
                            da = a - a0
                            w_down_da = F.linear(da.to(dtype=dm.weight.dtype), dm.weight).float()
                            dy_local = w_down_da + delta
                            y_base_local = out_f - w_down_da
                        else:
                            dy_local = delta
                            y_base_local = out_f
                        composed_rw_buf[idx] = (
                            torch.linalg.norm(dy_local, dim=-1)
                            / (torch.linalg.norm(y_base_local, dim=-1) + eps_f)
                        ).cpu()
                    else:
                        base_norm_buf[idx] = torch.linalg.norm(out_f, dim=-1).clamp_min(1e-6)
                    return out + delta.to(out.dtype)

                handles.append(down_mod.register_forward_hook(_dh))

            try:
                logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev), use_cache=False).logits
            except TypeError:
                logits = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev)).logits
            finally:
                for h in handles:
                    h.remove()

            for bi, slen in enumerate(lens):
                l_vec = logits[bi, slen - 1, :].float()
                margin, h_out, y1 = compute_masked_margin_and_entropy(l_vec, sp_ids)
                margin_list.append(margin)
                h_out_list.append(h_out)
                top1_list.append(y1)
                if "probs" in pre_gate_buf:
                    g_rel_list.append(float(pre_gate_buf["probs"][bi, slen - 1].item()))
                    g_rel_logit_list.append(float(pre_gate_buf["logits"][bi, slen - 1].item()))
                else:
                    g_rel_list.append(1.0)
                    g_rel_logit_list.append(0.0)

                skey_layers: List[torch.Tensor] = []
                rw_layers: List[torch.Tensor] = []
                skey_cos_first = 0.0
                l_max_vals: List[float] = []
                l_last_vals: List[float] = []
                for li in db_layers:
                    a_t = act_buf[li][bi, :slen, :]  # (T, d_ff)
                    w_norm = torch.linalg.norm(a_t @ d_map[li].T, dim=-1)  # (T,)
                    if do_composed:
                        r_tok = composed_rw_buf[li][bi, :slen]
                        rw_layers.append(r_tok)
                        l_max_vals.append(float(r_tok.max().item()))
                        l_last_vals.append(float(r_tok[-1].item()))
                    else:
                        b_norm = base_norm_buf[li][bi, :slen]
                        rw_layers.append((w_norm / b_norm).cpu())
                    if li in k_map and k_map[li].shape[1] > 0:
                        K_m = k_map[li]
                        if li in u_buf and K_m.shape[0] == u_buf[li].shape[-1]:
                            k_vec = u_buf[li][bi, :slen, :]
                        else:
                            k_vec = a_t
                        a_mean = m_map.get(li)
                        if a_mean is None or a_mean.shape[0] != k_vec.shape[-1]:
                            a_mean = torch.zeros(k_vec.shape[-1], dtype=torch.float32, device=k_vec.device)
                        da = k_vec - a_mean.unsqueeze(0)
                        dK = K_m - a_mean.unsqueeze(1)
                        da_n = da / torch.linalg.norm(da, dim=-1, keepdim=True).clamp_min(1e-8)
                        dK_n = dK / torch.linalg.norm(dK, dim=0, keepdim=True).clamp_min(1e-8)
                        raw_cos = da_n @ dK_n
                        raw_cos_ns = raw_cos[1:, :] if raw_cos.shape[0] > 1 else raw_cos
                        cos_mat = torch.clamp(raw_cos, min=0.0)
                        if cos_mat.shape[0] > 1:
                            cos_mat = cos_mat.clone()
                            cos_mat[0, :] = 0.0
                        max_cos = cos_mat.max(dim=-1).values
                        if li == first_db_layer:
                            skey_cos_first = float(raw_cos_ns.max().item())
                        skey_layers.append((max_cos * w_norm).cpu())

                s_key_cos_list.append(skey_cos_first)

                if rw_layers:
                    rw_mean_pos = torch.stack(rw_layers, dim=0).mean(dim=0)
                    rw_last_list.append(float(rw_mean_pos[-1].item()))
                    rw_max_list.append(float(rw_mean_pos.max().item()))
                    rw_mean_list.append(float(rw_mean_pos.mean().item()))
                else:
                    rw_last_list.append(0.0)
                    rw_max_list.append(0.0)
                    rw_mean_list.append(0.0)
                if do_composed:
                    rw_layer_max_list.append(l_max_vals)
                    rw_layer_last_list.append(l_last_vals)
                if skey_layers:
                    s_key_list.append(float(torch.stack(skey_layers, dim=0).mean(dim=0).max().item()))
                else:
                    s_key_list.append(0.0)

    out_dict: Dict[str, np.ndarray] = {
        "s_key": np.array(s_key_list, dtype=np.float32),
        "s_key_cos_max": np.array(s_key_cos_list, dtype=np.float32),
        "rel_write_last": np.array(rw_last_list, dtype=np.float32),
        "rel_write_max": np.array(rw_max_list, dtype=np.float32),
        "vocab_margin": np.array(margin_list, dtype=np.float32),
        "H_out": np.array(h_out_list, dtype=np.float32),
        "top1_id": np.array(top1_list, dtype=np.int64),
        "g_rel": np.array(g_rel_list, dtype=np.float32),
        "g_rel_logit": np.array(g_rel_logit_list, dtype=np.float32),
    }
    if do_composed:
        n_l = len(db_layers)
        out_dict["rel_write_mean"] = np.array(rw_mean_list, dtype=np.float32)
        out_dict["rel_write_layer_max"] = (
            np.array(rw_layer_max_list, dtype=np.float32)
            if rw_layer_max_list
            else np.zeros((0, n_l), dtype=np.float32)
        )
        out_dict["rel_write_layer_last"] = (
            np.array(rw_layer_last_list, dtype=np.float32)
            if rw_layer_last_list
            else np.zeros((0, n_l), dtype=np.float32)
        )
    return out_dict


def _calibrate_scalar_floor(pos: np.ndarray, neg: np.ndarray, *, min_floor: float = 0.05) -> float:
    pos_a = np.asarray(pos, dtype=np.float64).reshape(-1)
    neg_a = np.asarray(neg, dtype=np.float64).reshape(-1)
    if pos_a.size == 0 or neg_a.size == 0:
        return float(min_floor)
    vals = np.unique(np.concatenate([pos_a, neg_a]))
    if vals.size < 2:
        return float(max(0.0, vals[0]))
    cands = 0.5 * (vals[:-1] + vals[1:])
    best_bal = -1.0
    best_ts: List[float] = []
    for t in cands:
        bal = 0.5 * (float(np.mean(pos_a >= t)) + float(np.mean(neg_a < t)))
        if bal > best_bal + 1e-12:
            best_bal = bal
            best_ts = [float(t)]
        elif abs(bal - best_bal) <= 1e-12:
            best_ts.append(float(t))
    th = 0.5 * (min(best_ts) + max(best_ts))
    return float(max(min_floor, th) if float(np.max(pos_a)) > min_floor else max(0.0, th))


def fit_local_midband_egress(
    model: nn.Module,
    tok: Any,
    cartridge: DBCartridge,
    in_db_facts: Sequence[Any],
    cal_null_anchors: Sequence[str],
    known_ent_neg_anchors: Sequence[str],
    f_cal_items: Sequence[Any],
    *,
    reg_alpha: float = 2.0,
    batch_size: int = 8,
    tau_c: float = 0.50,
    use_pure_cos: bool = False,
    calibrate_tau: bool = False,
    cal_pos_prompts: Optional[Sequence[str]] = None,
    cal_neg_prompts: Optional[Sequence[str]] = None,
    index_free: bool = False,
    use_composed_rel_write: Optional[bool] = None,
    use_log_rel_write: bool = True,
    external_s_key: Optional[np.ndarray] = None,
    s_key_min_floor: float = 0.05,
) -> LocalMidBandEgress:
    """Fit 1-pass LocalMidBandEgress strictly on CAL pools (zero EVAL leakage).

    When `external_s_key` is provided (MUST_FIX-4), uses those exact quantized/centered
    router scores instead of reading `cartridge.metadata['K_train']`.
    """
    if cal_pos_prompts is not None and cal_neg_prompts is not None:
        in_prompts = list(cal_pos_prompts)
        null_prompts = list(cal_neg_prompts)
        kn_prompts: List[str] = []
    else:
        in_prompts, _ = build_in_db_cal_prompts(in_db_facts, use_cal_qa=True)
        null_prompts = list(cal_null_anchors)
        kn_prompts = list(known_ent_neg_anchors)
    f_prompts = [it.prompt for it in f_cal_items]
    all_prompts = in_prompts + null_prompts + kn_prompts + f_prompts

    eff_composed = bool(index_free) if use_composed_rel_write is None else bool(use_composed_rel_write)
    feats = extract_local_egress_features(
        model,
        tok,
        cartridge,
        all_prompts,
        batch_size=batch_size,
        use_composed_rel_write=eff_composed,
    )
    if external_s_key is not None:
        ext_sk = np.asarray(external_s_key, dtype=np.float32).reshape(-1)
        if ext_sk.shape[0] != len(all_prompts):
            raise ValueError(
                f"external_s_key length {ext_sk.shape[0]} != len(all_prompts) {len(all_prompts)}"
            )
        feats["s_key"] = ext_sk
    n_in = len(in_prompts)
    n_null = len(null_prompts)
    n_kn = len(kn_prompts)
    s_key_col = feats["s_key_cos_max"] if (use_pure_cos and "s_key_cos_max" in feats) else feats["s_key"]

    y_2a = np.concatenate([np.ones(n_in), np.zeros(len(all_prompts) - n_in)])
    n_layer_feats = 0
    s_key_floor: Optional[float] = None
    rel_write_floor: Optional[float] = None
    if index_free:
        n_layer_feats = int(feats["rel_write_layer_max"].shape[1]) if "rel_write_layer_max" in feats else 0
        cols = [
            _psi_log_rel_write(feats["rel_write_last"], use_log=use_log_rel_write),
            _psi_log_rel_write(feats["rel_write_max"], use_log=use_log_rel_write),
            _psi_log_rel_write(feats["rel_write_mean"], use_log=use_log_rel_write),
        ]
        X_2a = np.stack(cols, axis=-1).astype(np.float64)
        if n_layer_feats > 0:
            lmax = _psi_log_rel_write(feats["rel_write_layer_max"], use_log=use_log_rel_write)
            X_2a = np.concatenate([X_2a, lmax], axis=-1)
        rel_write_floor = _calibrate_scalar_floor(
            feats["rel_write_max"][:n_in],
            feats["rel_write_max"][n_in : n_in + n_null + n_kn],
            min_floor=1e-3,
        )
    else:
        X_2a = np.stack([s_key_col, feats["rel_write_last"], feats["rel_write_max"]], axis=-1).astype(np.float64)
        s_key_floor = _calibrate_scalar_floor(
            s_key_col[:n_in],
            s_key_col[n_in : n_in + n_null + n_kn],
            min_floor=float(s_key_min_floor),
        )

    sc_2a = StandardScaler()
    clf_2a = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf_2a.fit(sc_2a.fit_transform(X_2a), y_2a)
    idx_2b = list(range(0, n_in + n_null + n_kn))
    X_2b = np.stack([feats["vocab_margin"][idx_2b], -feats["H_out"][idx_2b]], axis=-1).astype(np.float64)
    y_2b = np.concatenate([np.ones(n_in), np.zeros(n_null + n_kn)])
    sc_2b = StandardScaler()
    clf_2b = _make_logreg(alpha=reg_alpha, max_iter=500, class_weight="balanced")
    clf_2b.fit(sc_2b.fit_transform(X_2b), y_2b)

    egress = LocalMidBandEgress(
        layers=sorted(cartridge.layers),
        scaler_2a=sc_2a,
        clf_2a=clf_2a,
        scaler_2b=sc_2b,
        clf_2b=clf_2b,
        s_key_floor=s_key_floor,
        tau_c=float(tau_c),
        use_pure_cos=bool(use_pure_cos),
        index_free=bool(index_free),
        rel_write_floor=rel_write_floor,
        use_log_rel_write=bool(use_log_rel_write) if index_free else False,
        n_layer_feats=n_layer_feats,
    )
    if calibrate_tau and n_in > 0 and (n_null + n_kn) > 0:
        _, _, c_all = egress.predict_from_features(feats)
        pos_c = c_all[:n_in]
        neg_c = c_all[n_in : n_in + n_null + n_kn]
        best_t, best_bal = float(tau_c), -1.0
        for t in np.linspace(0.05, 0.95, 91):
            bal = 0.5 * (float(np.mean(pos_c >= t)) + float(np.mean(neg_c < t)))
            if bal > best_bal:
                best_bal, best_t = bal, float(t)
        egress.tau_c = best_t
    return egress
