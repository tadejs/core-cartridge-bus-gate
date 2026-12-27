"""Battery A — Circuit Library & Model Atlas (BLB Theory v2).

Implements:
  - CircuitBook, CircuitLibrary, ModelAtlas dataclasses with JSON/NPZ save/load round-trip.
  - All 9 QA books (F_capital, F_element, F_general, R_arith, R_syll, R_order, R_bool,
    R_seq, C_conf) + L Backbone, fitted strictly on CAL.
  - Continuous log-prob margin removal-signature matrix (positive-is-damage), Macro-5
    & Fine-9 DDI, chance-normalized Specificity, and pairwise Hydra interactions.
  - Blind prompt attribution (zero trained keyword probes!): CAL-z-scored specialist-mask
    Activation Resonance A_i^act(x) and label-free causal knockout KL A_i^causal(x).
  - ForwardOnlyModelWrapper & blind lesion diagnosis (healthy vs lesioned, WHERE via
    input-normalized sublayer gain drop vs raw residual diff baseline, WHICH via cosine
    and NNLS decomposition).
"""
from __future__ import annotations

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import nnls

from .benchmarks import MCQItem, evaluate_mcq, evaluate_perplexity
from .env import get_model_device, get_model_dims, get_transformer_layers
from .hooks import ActivationCache, compute_channel_norms, compute_down_pullback_gram
from .operators import restore_mlp_down_weights, snapshot_mlp_down_weights


# All 9 QA books + L Backbone (fixes silent R_seq omission!)
BOOK_SPECS: List[Tuple[str, str, Optional[str]]] = [
    ("F_capital", "F", "capital"),
    ("F_element", "F", "element"),
    ("F_general", "F", "general"),
    ("R_arith", "R", "arithmetic"),
    ("R_syll", "R", "syllogism"),
    ("R_order", "R", "ordering"),
    ("R_bool", "R", "boolean"),
    ("R_seq", "R", "sequence"),
    ("C_conf", "C_conf", None),
    ("L", "L", None),
]

QA_BOOK_NAMES: List[str] = [b[0] for b in BOOK_SPECS if b[0] != "L"]
ALL_BOOK_NAMES: List[str] = [b[0] for b in BOOK_SPECS]

MACRO5_GROUPS: Dict[str, List[str]] = {
    "F": ["F_capital", "F_element", "F_general"],
    "R_arith": ["R_arith"],
    "R_logic": ["R_syll", "R_order", "R_bool"],
    "C_conf": ["C_conf"],
    "L": ["L"],
}


def get_book_items(bench: Dict[str, Any], book_name: str, split: str = "cal") -> List[Any]:
    """Return the MCQItems (or prose strings for L) belonging to `book_name` in `split`."""
    spec_map = {b[0]: (b[1], b[2]) for b in BOOK_SPECS}
    if book_name not in spec_map:
        raise ValueError(f"Unknown book: {book_name}")
    regime, subtype = spec_map[book_name]
    raw = bench[f"{regime}_{split}"]
    if subtype is None:
        return list(raw)
    return [it for it in raw if it.subtype == subtype]


def build_diag_items(bench: Dict[str, Any], split: str = "eval") -> Dict[str, List[Any]]:
    """Build per-book diagnostic item dictionary for all 10 books."""
    return {b: get_book_items(bench, b, split=split) for b in ALL_BOOK_NAMES}


@dataclass
class CircuitBook:
    name: str
    regime: str
    subtype: Optional[str]
    edit_layers: List[int]
    knockout_frac: float
    E_pull: Dict[int, np.ndarray]
    layer_weights: np.ndarray  # (num_layers,)
    mu_depth: float
    raw_mask: Dict[int, np.ndarray]
    spec_mask: Dict[int, np.ndarray]
    spec_scores: Dict[int, np.ndarray]
    cal_act_stats: Dict[str, float] = field(default_factory=lambda: {"mean": 0.0, "std": 1.0})
    attn_head_mask: Optional[Dict[int, np.ndarray]] = None  # optional (n_heads,) bool mask per edit layer
    attn_head_scores: Optional[Dict[int, np.ndarray]] = None  # optional (n_heads,) float32 scores per edit layer


@dataclass
class ModelAtlas:
    model_id: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    baseline_gain_mlp: np.ndarray  # (L,)
    baseline_gain_attn: np.ndarray  # (L,)
    baseline_delta_mlp_norm: np.ndarray  # (L,)
    baseline_delta_attn_norm: np.ndarray  # (L,)
    probe_prompts: List[str]
    baseline_h_in: Optional[np.ndarray] = None  # (N_probe, L, d) for true residual-stream drift
    healthy_cal_stats: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix == ".json":
            json_path = p
            npz_path = p.with_suffix(".npz")
        else:
            p.mkdir(parents=True, exist_ok=True)
            json_path = p / "atlas.json"
            npz_path = p / "atlas.npz"
        json_path.parent.mkdir(parents=True, exist_ok=True)

        npz_dict: Dict[str, np.ndarray] = {
            "baseline_gain_mlp": self.baseline_gain_mlp.astype(np.float32),
            "baseline_gain_attn": self.baseline_gain_attn.astype(np.float32),
            "baseline_delta_mlp_norm": self.baseline_delta_mlp_norm.astype(np.float32),
            "baseline_delta_attn_norm": self.baseline_delta_attn_norm.astype(np.float32),
        }
        if self.baseline_h_in is not None:
            npz_dict["baseline_h_in"] = self.baseline_h_in.astype(np.float32)
        np.savez(npz_path, **npz_dict)
        payload = {
            "model_id": self.model_id,
            "num_layers": int(self.num_layers),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "probe_prompts": list(self.probe_prompts),
            "has_baseline_h_in": bool(self.baseline_h_in is not None),
            "healthy_cal_stats": self.healthy_cal_stats,
            "metadata": self.metadata,
            "npz_file": npz_path.name,
        }
        json_path.write_text(json.dumps(payload, indent=2))
        return json_path

    @classmethod
    def load(cls, path: str | Path) -> "ModelAtlas":
        p = Path(path)
        json_path = p if p.suffix == ".json" else (p / "atlas.json")
        payload = json.loads(json_path.read_text())
        npz_path = json_path.parent / payload["npz_file"]
        arrs = np.load(npz_path)
        return cls(
            model_id=payload["model_id"],
            num_layers=int(payload["num_layers"]),
            hidden_size=int(payload["hidden_size"]),
            intermediate_size=int(payload["intermediate_size"]),
            baseline_gain_mlp=arrs["baseline_gain_mlp"].astype(np.float32),
            baseline_gain_attn=arrs["baseline_gain_attn"].astype(np.float32),
            baseline_delta_mlp_norm=arrs["baseline_delta_mlp_norm"].astype(np.float32),
            baseline_delta_attn_norm=arrs["baseline_delta_attn_norm"].astype(np.float32),
            probe_prompts=list(payload["probe_prompts"]),
            baseline_h_in=arrs["baseline_h_in"].astype(np.float32) if "baseline_h_in" in arrs else None,
            healthy_cal_stats=dict(payload.get("healthy_cal_stats", {})),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass
class CircuitLibrary:
    model_id: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    edit_layers: List[int]
    knockout_frac: float
    book_names: List[str]
    row_names: List[str]
    books: Dict[str, CircuitBook]
    jaccard_raw: np.ndarray
    jaccard_spec: np.ndarray
    removal_margin: np.ndarray  # (n_rows, n_books), positive-is-damage
    removal_acc: np.ndarray  # (n_rows, n_books), positive-is-damage (or ppl_ratio-1 for L)
    baseline_margins: Dict[str, float]
    baseline_accs: Dict[str, float]
    chance_margins: Dict[str, float]
    ddi_macro5: Dict[str, float]
    ddi_fine9: Dict[str, float]
    spec_per_book: Dict[str, float]
    mean_spec_fine9: float
    hydra_interactions: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        if p.suffix == ".json":
            json_path = p
            npz_path = p.with_suffix(".npz")
        else:
            p.mkdir(parents=True, exist_ok=True)
            json_path = p / "library.json"
            npz_path = p / "library.npz"
        json_path.parent.mkdir(parents=True, exist_ok=True)

        arrays: Dict[str, np.ndarray] = {
            "jaccard_raw": self.jaccard_raw.astype(np.float32),
            "jaccard_spec": self.jaccard_spec.astype(np.float32),
            "removal_margin": self.removal_margin.astype(np.float32),
            "removal_acc": self.removal_acc.astype(np.float32),
        }
        books_meta: Dict[str, Any] = {}
        for bname, bk in self.books.items():
            arrays[f"book_{bname}_layer_weights"] = bk.layer_weights.astype(np.float32)
            for li in sorted(bk.E_pull.keys()):
                arrays[f"book_{bname}_E_{li}"] = bk.E_pull[li].astype(np.float32)
            for li in sorted(bk.raw_mask.keys()):
                arrays[f"book_{bname}_raw_{li}"] = bk.raw_mask[li].astype(bool)
                arrays[f"book_{bname}_spec_{li}"] = bk.spec_mask[li].astype(bool)
                arrays[f"book_{bname}_sc_{li}"] = bk.spec_scores[li].astype(np.float32)
            has_attn = bk.attn_head_mask is not None
            if has_attn:
                for li in sorted(bk.attn_head_mask.keys()):
                    arrays[f"book_{bname}_attn_mask_{li}"] = bk.attn_head_mask[li].astype(bool)
                    arrays[f"book_{bname}_attn_sc_{li}"] = bk.attn_head_scores[li].astype(np.float32)
            books_meta[bname] = {
                "name": bk.name,
                "regime": bk.regime,
                "subtype": bk.subtype,
                "edit_layers": [int(x) for x in bk.edit_layers],
                "knockout_frac": float(bk.knockout_frac),
                "mu_depth": float(bk.mu_depth),
                "e_layers": sorted(int(x) for x in bk.E_pull.keys()),
                "cal_act_stats": {k: float(v) for k, v in bk.cal_act_stats.items()},
                "has_attn_head_mask": has_attn,
            }

        np.savez(npz_path, **arrays)
        payload = {
            "model_id": self.model_id,
            "num_layers": int(self.num_layers),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "edit_layers": [int(x) for x in self.edit_layers],
            "knockout_frac": float(self.knockout_frac),
            "book_names": list(self.book_names),
            "row_names": list(self.row_names),
            "books": books_meta,
            "baseline_margins": {k: float(v) for k, v in self.baseline_margins.items()},
            "baseline_accs": {k: float(v) for k, v in self.baseline_accs.items()},
            "chance_margins": {k: float(v) for k, v in self.chance_margins.items()},
            "ddi_macro5": {k: float(v) for k, v in self.ddi_macro5.items()},
            "ddi_fine9": {k: float(v) for k, v in self.ddi_fine9.items()},
            "spec_per_book": {k: float(v) for k, v in self.spec_per_book.items()},
            "mean_spec_fine9": float(self.mean_spec_fine9),
            "hydra_interactions": self.hydra_interactions,
            "metadata": self.metadata,
            "npz_file": npz_path.name,
        }
        json_path.write_text(json.dumps(payload, indent=2))
        return json_path

    @classmethod
    def load(cls, path: str | Path) -> "CircuitLibrary":
        p = Path(path)
        json_path = p if p.suffix == ".json" else (p / "library.json")
        payload = json.loads(json_path.read_text())
        npz_path = json_path.parent / payload["npz_file"]
        arrs = np.load(npz_path)

        books: Dict[str, CircuitBook] = {}
        for bname, bm in payload["books"].items():
            ed_layers = [int(x) for x in bm["edit_layers"]]
            e_layers = [int(x) for x in bm["e_layers"]]
            has_attn = bool(bm.get("has_attn_head_mask", False))
            books[bname] = CircuitBook(
                name=bm["name"],
                regime=bm["regime"],
                subtype=bm["subtype"],
                edit_layers=ed_layers,
                knockout_frac=float(bm["knockout_frac"]),
                E_pull={li: arrs[f"book_{bname}_E_{li}"].astype(np.float32) for li in e_layers},
                layer_weights=arrs[f"book_{bname}_layer_weights"].astype(np.float32),
                mu_depth=float(bm["mu_depth"]),
                raw_mask={li: arrs[f"book_{bname}_raw_{li}"].astype(bool) for li in ed_layers},
                spec_mask={li: arrs[f"book_{bname}_spec_{li}"].astype(bool) for li in ed_layers},
                spec_scores={li: arrs[f"book_{bname}_sc_{li}"].astype(np.float32) for li in ed_layers},
                cal_act_stats={k: float(v) for k, v in bm["cal_act_stats"].items()},
                attn_head_mask=(
                    {li: arrs[f"book_{bname}_attn_mask_{li}"].astype(bool) for li in ed_layers}
                    if has_attn else None
                ),
                attn_head_scores=(
                    {li: arrs[f"book_{bname}_attn_sc_{li}"].astype(np.float32) for li in ed_layers}
                    if has_attn else None
                ),
            )

        return cls(
            model_id=payload["model_id"],
            num_layers=int(payload["num_layers"]),
            hidden_size=int(payload["hidden_size"]),
            intermediate_size=int(payload["intermediate_size"]),
            edit_layers=[int(x) for x in payload["edit_layers"]],
            knockout_frac=float(payload["knockout_frac"]),
            book_names=list(payload["book_names"]),
            row_names=list(payload["row_names"]),
            books=books,
            jaccard_raw=arrs["jaccard_raw"].astype(np.float32),
            jaccard_spec=arrs["jaccard_spec"].astype(np.float32),
            removal_margin=arrs["removal_margin"].astype(np.float32),
            removal_acc=arrs["removal_acc"].astype(np.float32),
            baseline_margins={k: float(v) for k, v in payload["baseline_margins"].items()},
            baseline_accs={k: float(v) for k, v in payload["baseline_accs"].items()},
            chance_margins={k: float(v) for k, v in payload["chance_margins"].items()},
            ddi_macro5={k: float(v) for k, v in payload["ddi_macro5"].items()},
            ddi_fine9={k: float(v) for k, v in payload["ddi_fine9"].items()},
            spec_per_book={k: float(v) for k, v in payload["spec_per_book"].items()},
            mean_spec_fine9=float(payload["mean_spec_fine9"]),
            hydra_interactions=dict(payload.get("hydra_interactions", {})),
            metadata=dict(payload.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Helpers: batched activation / forward passes & knockout
# ---------------------------------------------------------------------------

class ForwardOnlyModelWrapper:
    """Strict forward-only wrapper forbidding parameter/weight access for blind diagnosis."""

    def __init__(self, model: Any) -> None:
        object.__setattr__(self, "_model", model)
        dims = get_model_dims(model)
        object.__setattr__(self, "num_layers", dims["num_layers"])
        object.__setattr__(self, "hidden_size", dims["hidden_size"])
        object.__setattr__(self, "intermediate_size", dims["intermediate_size"])
        object.__setattr__(self, "config", model.config)

    def parameters(self, *args: Any, **kwargs: Any) -> Any:
        raise PermissionError("ForwardOnlyModelWrapper forbids accessing .parameters()")

    def named_parameters(self, *args: Any, **kwargs: Any) -> Any:
        raise PermissionError("ForwardOnlyModelWrapper forbids accessing .named_parameters()")

    def state_dict(self, *args: Any, **kwargs: Any) -> Any:
        raise PermissionError("ForwardOnlyModelWrapper forbids accessing .state_dict()")

    def __getattr__(self, name: str) -> Any:
        if name in ("model", "transformer", "lm_head", "get_output_embeddings", "get_input_embeddings"):
            raise PermissionError(f"ForwardOnlyModelWrapper forbids accessing .{name}")
        raise AttributeError(f"ForwardOnlyModelWrapper has no attribute {name!r}")

    @torch.no_grad()
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._model(*args, **kwargs)

    @torch.no_grad()
    def capture_sublayer_stats(
        self,
        tokenizer: Any,
        prompts: Sequence[str],
        *,
        batch_size: int = 16,
    ) -> Dict[str, np.ndarray]:
        """Measure per-layer input-normalized sublayer gain ratios and raw residual norms."""
        all_layers = get_transformer_layers(self._model)
        dev = get_model_device(self._model)
        L = len(all_layers)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        gain_mlp_sum = np.zeros(L, dtype=np.float64)
        gain_attn_sum = np.zeros(L, dtype=np.float64)
        dmlp_sum = np.zeros(L, dtype=np.float64)
        dattn_sum = np.zeros(L, dtype=np.float64)
        h_in_batches: List[np.ndarray] = []
        count = 0

        seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
        for st in range(0, len(seqs), batch_size):
            batch = seqs[st : st + batch_size]
            mlen = max(len(s) for s in batch)
            in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
            amask = torch.zeros((len(batch), mlen), dtype=torch.long)
            lens: List[int] = []
            for bi, s in enumerate(batch):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                amask[bi, : len(s)] = 1
                lens.append(len(s))

            buf_h: Dict[int, torch.Tensor] = {}
            buf_a: Dict[int, torch.Tensor] = {}
            buf_m: Dict[int, torch.Tensor] = {}
            handles = []
            for li in range(L):
                layer = all_layers[li]

                def _pre(_mod: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    buf_h[idx] = inp[0].detach().float()

                def _attn(_mod: Any, _inp: Any, out: Any, idx: int = li) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    buf_a[idx] = t.detach().float()

                def _mlp(_mod: Any, _inp: Any, out: Any, idx: int = li) -> None:
                    t = out[0] if isinstance(out, tuple) else out
                    buf_m[idx] = t.detach().float()

                handles.append(layer.register_forward_pre_hook(_pre))
                handles.append(layer.self_attn.register_forward_hook(_attn))
                handles.append(layer.mlp.register_forward_hook(_mlp))

            try:
                _ = self._model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
            finally:
                for h in handles:
                    h.remove()

            batch_h = []
            for li in range(L):
                h_t = buf_h[li]
                a_t = buf_a[li]
                m_t = buf_m[li]
                bh = torch.arange(len(batch), device=h_t.device)
                th = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=h_t.device)
                h_last = h_t[bh, th, :]
                hn = torch.linalg.norm(h_last, dim=-1).clamp(min=1e-8)
                an = torch.linalg.norm(a_t[bh.to(a_t.device), th.to(a_t.device), :], dim=-1).to(h_t.device)
                mn = torch.linalg.norm(m_t[bh.to(m_t.device), th.to(m_t.device), :], dim=-1).to(h_t.device)
                gain_attn_sum[li] += float((an / hn).sum().item())
                gain_mlp_sum[li] += float((mn / hn).sum().item())
                dattn_sum[li] += float(an.sum().item())
                dmlp_sum[li] += float(mn.sum().item())
                batch_h.append(h_last.cpu().numpy().astype(np.float32))
            h_in_batches.append(np.stack(batch_h, axis=1))  # (B, L, d)
            count += len(batch)

        denom = max(1, count)
        return {
            "gain_mlp": (gain_mlp_sum / denom).astype(np.float32),
            "gain_attn": (gain_attn_sum / denom).astype(np.float32),
            "delta_mlp_norm": (dmlp_sum / denom).astype(np.float32),
            "delta_attn_norm": (dattn_sum / denom).astype(np.float32),
            "h_in": np.concatenate(h_in_batches, axis=0) if h_in_batches else np.zeros((0, L, self.hidden_size), dtype=np.float32),
        }


@contextmanager
def _knockout_channel_masks(
    model: Any,
    masks_to_zero: Dict[int, np.ndarray],
    attn_head_masks: Optional[Dict[int, np.ndarray]] = None,
) -> Iterator[None]:
    """Zero out `down_proj` columns (and optional `o_proj` head slices), then restore exactly."""
    layers = sorted(masks_to_zero.keys())
    snap = snapshot_mlp_down_weights(model, layers=layers)
    all_layers = get_transformer_layers(model)
    attn_snap: Dict[int, torch.Tensor] = {}
    attn_layers = sorted(attn_head_masks.keys()) if attn_head_masks else []
    n_heads = int(getattr(model.config, "num_attention_heads", 1))
    try:
        with torch.no_grad():
            for li in layers:
                w = all_layers[li].mlp.down_proj.weight
                m = torch.from_numpy(masks_to_zero[li].astype(bool)).to(w.device)
                w[:, m] = 0.0
            for li in attn_layers:
                hm = attn_head_masks[li].astype(bool)
                if not np.any(hm):
                    continue
                ow = all_layers[li].self_attn.o_proj.weight
                attn_snap[li] = ow.detach().clone()
                head_dim = ow.shape[1] // max(1, n_heads)
                col_mask = np.repeat(hm, head_dim)
                ow[:, torch.from_numpy(col_mask).to(ow.device)] = 0.0
        yield
    finally:
        restore_mlp_down_weights(model, snap)
        with torch.no_grad():
            for li, orig_ow in attn_snap.items():
                all_layers[li].self_attn.o_proj.weight.copy_(orig_ow)


@torch.no_grad()
def _collect_batched_last_activations_and_logits(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    layers: Sequence[int],
    capture_mlp_act: bool = True,
    capture_logits: bool = False,
    batch_size: int = 24,
) -> Dict[str, Any]:
    """Batched right-padded forward pass extracting last-token `mlp_act` and/or `logits`."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    layer_list = list(layers)
    acts_buf: Dict[int, List[np.ndarray]] = {li: [] for li in layer_list}
    probs_buf: List[np.ndarray] = []

    seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    for st in range(0, len(seqs), batch_size):
        batch = seqs[st : st + batch_size]
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(batch), mlen), dtype=torch.long)
        lens: List[int] = []
        for bi, s in enumerate(batch):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1
            lens.append(len(s))

        step_act: Dict[int, torch.Tensor] = {}
        handles = []
        if capture_mlp_act:
            for li in layer_list:
                def _hook(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    step_act[idx] = inp[0].detach().float()
                handles.append(all_layers[li].mlp.down_proj.register_forward_pre_hook(_hook))
        try:
            out = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
        finally:
            for h in handles:
                h.remove()

        if capture_mlp_act:
            for li in layer_list:
                s_t = step_act[li]
                bs = torch.arange(len(batch), device=s_t.device)
                ts = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=s_t.device)
                acts_buf[li].append(s_t[bs, ts, :].cpu().numpy().astype(np.float32))
        if capture_logits:
            l_all = out.logits
            bl = torch.arange(len(batch), device=l_all.device)
            tl = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=l_all.device)
            last_logits = l_all[bl, tl, :].float()
            probs_buf.append(F.softmax(last_logits, dim=-1).cpu().numpy().astype(np.float32))

    res: Dict[str, Any] = {}
    if capture_mlp_act:
        res["mlp_act"] = {li: np.concatenate(acts_buf[li], axis=0) for li in layer_list}
    if capture_logits:
        res["probs"] = np.concatenate(probs_buf, axis=0)
    return res


@torch.no_grad()
def _collect_batched_interior_activations(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    layers: Sequence[int],
    skip_start: int = 2,
    skip_end: int = 1,
    batch_size: int = 12,
) -> Dict[str, Dict[int, np.ndarray]]:
    """Collect `mlp_act` over interior prose tokens (excluding BOS & trailing `.`), plus 1 mid-token per prompt."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    layer_list = list(layers)
    tok_buf: Dict[int, List[np.ndarray]] = {li: [] for li in layer_list}
    mid_buf: Dict[int, List[np.ndarray]] = {li: [] for li in layer_list}

    seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
    for st in range(0, len(seqs), batch_size):
        batch = seqs[st : st + batch_size]
        mlen = max(len(s) for s in batch)
        in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long)
        amask = torch.zeros((len(batch), mlen), dtype=torch.long)
        for bi, s in enumerate(batch):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
            amask[bi, : len(s)] = 1

        step_act: Dict[int, torch.Tensor] = {}
        handles = []
        for li in layer_list:
            def _hook(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                step_act[idx] = inp[0].detach().float()
            handles.append(all_layers[li].mlp.down_proj.register_forward_pre_hook(_hook))
        try:
            _ = model(input_ids=in_ids.to(dev), attention_mask=amask.to(dev))
        finally:
            for h in handles:
                h.remove()

        for bi, s in enumerate(batch):
            lo = min(skip_start, max(0, len(s) - 2))
            hi = max(lo + 1, len(s) - skip_end)
            mid_pos = (lo + hi) // 2
            for li in layer_list:
                arr = step_act[li][bi, lo:hi, :].cpu().numpy().astype(np.float32)
                tok_buf[li].append(arr)
                mid_buf[li].append(step_act[li][bi, mid_pos : mid_pos + 1, :].cpu().numpy().astype(np.float32))

    return {
        "interior_toks": {li: np.concatenate(tok_buf[li], axis=0) for li in layer_list},
        "mid_prompt": {li: np.concatenate(mid_buf[li], axis=0) for li in layer_list},
    }


def _first_choice_token(tokenizer: Any, choice_text: str) -> int:
    ids = tokenizer.encode(" " + choice_text.strip(), add_special_tokens=False)
    if not ids:
        ids = tokenizer.encode(choice_text.strip(), add_special_tokens=False)
    return int(ids[0])


def score_book_attr_patching(
    model: Any,
    tokenizer: Any,
    items: Sequence[Any],
    *,
    is_prose: bool,
    layers: Sequence[int],
    attn_layers: Sequence[int] = (),
    batch_size: int = 8,
) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """1-backward-pass attribution patching |a_c * d(margin)/d(a_c)| for MLPs and |z_h * d(margin)/d(z_h)| for attn heads."""
    all_layers = get_transformer_layers(model)
    dev = get_model_device(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    layer_list = list(layers)
    attn_list = list(attn_layers)
    n_heads = int(getattr(model.config, "num_attention_heads", 1))
    d_ff = get_model_dims(model)["intermediate_size"]

    mlp_acc = {li: np.zeros(d_ff, dtype=np.float64) for li in layer_list}
    attn_acc = {li: np.zeros(n_heads, dtype=np.float64) for li in attn_list}
    count = 0

    orig_req_grad = [p.requires_grad for p in model.parameters()]
    for p in model.parameters():
        p.requires_grad_(False)

    embed_mod = (
        model.get_input_embeddings()
        if hasattr(model, "get_input_embeddings")
        else model.model.embed_tokens
    )

    try:
        for st in range(0, len(items), batch_size):
            batch = items[st : st + batch_size]
            prompts = list(batch) if is_prose else [it.prompt for it in batch]
            seqs = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]
            mlen = max(len(s) for s in seqs)
            in_ids = torch.full((len(batch), mlen), pad_id, dtype=torch.long, device=dev)
            amask = torch.zeros((len(batch), mlen), dtype=torch.long, device=dev)
            lens: List[int] = []
            for bi, s in enumerate(seqs):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=dev)
                amask[bi, : len(s)] = 1
                lens.append(len(s))

            cap_mlp: Dict[int, torch.Tensor] = {}
            cap_attn: Dict[int, torch.Tensor] = {}
            handles = []

            def _emb_hook(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
                return out if out.requires_grad else out.detach().requires_grad_(True)

            handles.append(embed_mod.register_forward_hook(_emb_hook))
            for li in layer_list:
                def _mhook(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    t = inp[0]
                    if t.requires_grad:
                        t.retain_grad()
                    cap_mlp[idx] = t
                handles.append(all_layers[li].mlp.down_proj.register_forward_pre_hook(_mhook))
            for li in attn_list:
                def _ahook(_m: Any, inp: Tuple[Any, ...], idx: int = li) -> None:
                    t = inp[0]
                    if t.requires_grad:
                        t.retain_grad()
                    cap_attn[idx] = t
                handles.append(all_layers[li].self_attn.o_proj.register_forward_pre_hook(_ahook))

            try:
                out = model(input_ids=in_ids, attention_mask=amask)
                logits = out.logits
                if is_prose:
                    objs = []
                    for bi, ln in enumerate(lens):
                        lo = min(1, max(0, ln - 3))
                        hi = max(lo + 1, ln - 2)
                        sl = logits[bi, lo:hi, :].float()
                        tgt = in_ids[bi, lo + 1 : hi + 1].to(sl.device)
                        objs.append(-F.cross_entropy(sl, tgt, reduction="mean"))
                    obj = torch.stack(objs).sum()
                else:
                    l_dev = logits.device
                    b_idx = torch.arange(len(batch), device=l_dev)
                    t_idx = torch.tensor([ln - 1 for ln in lens], dtype=torch.long, device=l_dev)
                    lp_last = F.log_softmax(logits[b_idx, t_idx, :].float(), dim=-1)
                    objs = []
                    for bi, it in enumerate(batch):
                        t_id = _first_choice_token(tokenizer, it.target)
                        d_ids = [_first_choice_token(tokenizer, d) for d in it.distractors]
                        d_ids = [d for d in d_ids if d != t_id]
                        if d_ids:
                            objs.append(lp_last[bi, t_id] - lp_last[bi, d_ids].mean())
                        else:
                            objs.append(lp_last[bi, t_id])
                    obj = torch.stack(objs).sum()

                obj.backward()
            finally:
                for h in handles:
                    h.remove()

            for bi, ln in enumerate(lens):
                if is_prose:
                    lo = min(2, max(0, ln - 2))
                    hi = max(lo + 1, ln - 1)
                    for li in layer_list:
                        a = cap_mlp[li][bi, lo:hi, :]
                        g = cap_mlp[li].grad[bi, lo:hi, :]
                        attr = (a.float() * g.float()).abs().mean(dim=0)
                        mlp_acc[li] += attr.detach().cpu().numpy().astype(np.float64)
                    for li in attn_list:
                        z = cap_attn[li][bi, lo:hi, :]
                        g = cap_attn[li].grad[bi, lo:hi, :]
                        head_dim = z.shape[-1] // max(1, n_heads)
                        attr = (z.float() * g.float()).abs().mean(dim=0).view(n_heads, head_dim).sum(dim=-1)
                        attn_acc[li] += attr.detach().cpu().numpy().astype(np.float64)
                else:
                    pos = ln - 1
                    for li in layer_list:
                        a = cap_mlp[li][bi, pos, :]
                        g = cap_mlp[li].grad[bi, pos, :]
                        attr = (a.float() * g.float()).abs()
                        mlp_acc[li] += attr.detach().cpu().numpy().astype(np.float64)
                    for li in attn_list:
                        z = cap_attn[li][bi, pos, :]
                        g = cap_attn[li].grad[bi, pos, :]
                        head_dim = z.shape[-1] // max(1, n_heads)
                        attr = (z.float() * g.float()).abs().view(n_heads, head_dim).sum(dim=-1)
                        attn_acc[li] += attr.detach().cpu().numpy().astype(np.float64)
            count += len(batch)
    finally:
        for p, rg in zip(model.parameters(), orig_req_grad):
            p.requires_grad_(rg)

    denom = max(1, count)
    return (
        {li: (mlp_acc[li] / denom).astype(np.float32) for li in layer_list},
        {li: (attn_acc[li] / denom).astype(np.float32) for li in attn_list},
    )


def _evaluate_suite_margins_and_accs(
    model: Any,
    tokenizer: Any,
    diag_items: Dict[str, List[Any]],
    *,
    book_names: Sequence[str] = ALL_BOOK_NAMES,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Evaluate continuous margin (or -log PPL for L) and accuracy (or PPL for L) per book."""
    margins: Dict[str, float] = {}
    accs: Dict[str, float] = {}
    qa_books = [b for b in book_names if b != "L"]
    if qa_books:
        all_qa: List[MCQItem] = []
        slices: Dict[str, slice] = {}
        for bname in qa_books:
            st = len(all_qa)
            all_qa.extend(diag_items[bname])
            slices[bname] = slice(st, len(all_qa))
        ev = evaluate_mcq(model, tokenizer, all_qa, batch_size=32)
        for bname in qa_books:
            sub = ev["items"][slices[bname]]
            n_sub = max(1, len(sub))
            margins[bname] = float(sum(x["margin"] for x in sub) / n_sub)
            accs[bname] = float(sum(1 for x in sub if x["correct"]) / n_sub)
    if "L" in book_names:
        ppl = evaluate_perplexity(model, tokenizer, diag_items["L"], batch_size=12)
        margins["L"] = -math.log(max(ppl, 1e-6))
        accs["L"] = float(ppl)
    return margins, accs


def _compute_ddi_and_spec(
    removal_margin: np.ndarray,
    row_names: Sequence[str],
    book_names: Sequence[str],
    baseline_margins: Dict[str, float],
    chance_margins: Dict[str, float],
    groups: Sequence[Tuple[str, List[str]]],
) -> Tuple[Dict[str, float], Dict[str, float], float]:
    """Compute DDI metrics and chance-normalized Specificity for a group partition."""
    b_idx = {b: i for i, b in enumerate(book_names)}
    r_idx = {r: i for i, r in enumerate(row_names)}

    # Dynamic range for normalization (floor 1.5 prevents amplifying near-chance margin noise)
    dyn = np.array([
        max(baseline_margins[b] - chance_margins.get(b, 0.0), 1.5) if b != "L" else 1.0
        for b in book_names
    ], dtype=np.float64)
    norm_mat = removal_margin[: len(book_names), :] / dyn[None, :]

    K = len(groups)
    grp_mat = np.zeros((K, K), dtype=np.float64)
    for gi, (_, g_rows) in enumerate(groups):
        rows_i = [r_idx[b] for b in g_rows if b in r_idx]
        for gj, (_, g_cols) in enumerate(groups):
            cols_j = [b_idx[b] for b in g_cols if b in b_idx]
            grp_mat[gi, gj] = float(np.mean(norm_mat[np.ix_(rows_i, cols_j)]))

    diag = np.diag(grp_mat)
    top1_hits = sum(1 for i in range(K) if int(np.argmax(grp_mat[i])) == i)
    off_vals = [grp_mat[i, j] for i in range(K) for j in range(K) if i != j]
    mean_diag = float(np.mean(diag))
    mean_off = float(np.mean(off_vals)) if off_vals else 0.0
    ddi_norm = (mean_diag - mean_off) / (abs(mean_diag) + abs(mean_off) + 1e-8)

    spec_map: Dict[str, float] = {}
    for i, (gname, _) in enumerate(groups):
        d_i = max(0.0, float(grp_mat[i, i]))
        off_i = float(np.mean([max(0.0, float(grp_mat[i, j])) for j in range(K) if j != i])) if K > 1 else 0.0
        spec_map[gname] = float(d_i / (d_i + off_i + 1e-8))

    ddi_dict = {
        "ddi_top1": round(top1_hits / max(1, K), 4),
        "ddi_norm": round(ddi_norm, 4),
        "ddi_diff": round(mean_diag - mean_off, 4),
        "mean_diag_norm_damage": round(mean_diag, 4),
        "mean_off_norm_damage": round(mean_off, 4),
        "mean_spec": round(float(np.mean(list(spec_map.values()))), 4),
    }
    return ddi_dict, spec_map, float(np.mean(list(spec_map.values())))


def _select_global_top_mask(scores_by_layer: Dict[int, np.ndarray], frac: float) -> Dict[int, np.ndarray]:
    """Select global top-`frac` channels across all `edit_layers`."""
    layers = sorted(scores_by_layer.keys())
    flat = np.concatenate([scores_by_layer[li].astype(np.float64) for li in layers], axis=0)
    k = max(1, int(round(len(flat) * float(frac))))
    # Prefer strictly positive scores when selecting specialist masks
    thresh_idx = np.argsort(flat)[-k:]
    flat_mask = np.zeros(len(flat), dtype=bool)
    flat_mask[thresh_idx] = True
    # Only keep channels with score > 0 if any positive channels exist
    if np.any(flat > 0):
        flat_mask = flat_mask & (flat > 0)
        if not np.any(flat_mask):
            flat_mask[np.argmax(flat)] = True

    out: Dict[int, np.ndarray] = {}
    offset = 0
    for li in layers:
        n = len(scores_by_layer[li])
        out[li] = flat_mask[offset : offset + n].copy()
        offset += n
    return out


def _flat_mask(mask_by_layer: Dict[int, np.ndarray]) -> np.ndarray:
    return np.concatenate([mask_by_layer[li] for li in sorted(mask_by_layer.keys())], axis=0)


def _compute_book_resonance(
    acts_by_layer: Dict[int, np.ndarray],
    book: CircuitBook,
) -> np.ndarray:
    """Compute unnormalized specialist-mask Activation Resonance r_i(x) for batch (N, d_ff)."""
    num = np.zeros(next(iter(acts_by_layer.values())).shape[0], dtype=np.float64)
    denom = 0.0
    for li in book.edit_layers:
        m = book.spec_mask[li]
        if not np.any(m):
            continue
        w = book.spec_scores[li][m].astype(np.float64)
        a = np.abs(acts_by_layer[li][:, m].astype(np.float64))
        num += a @ w
        denom += float(w.sum())
    return (num / max(denom, 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# Public API: Atlas & Discovery, Blind Prompt Attribution, Blind Diagnosis
# ---------------------------------------------------------------------------

def build_model_atlas(
    model: Any,
    tokenizer: Any,
    bench: Dict[str, Any],
    *,
    split: str = "cal",
    seed: int = 42,
) -> ModelAtlas:
    """Build ModelAtlas with baseline sublayer gain ratios, residual inputs, and CAL-only thresholds."""
    dims = get_model_dims(model)
    probe_prompts: List[str] = []
    for r in ("F", "R", "C_conf"):
        probe_prompts.extend(it.prompt for it in bench[f"{r}_{split}"][:6])
    probe_prompts.extend(bench[f"L_{split}"][:6])

    wrapper = ForwardOnlyModelWrapper(model)
    stats = wrapper.capture_sublayer_stats(tokenizer, probe_prompts)

    # 1. Gain jitter across two regime-stratified disjoint halves of CAL probe_prompts
    s1 = wrapper.capture_sublayer_stats(tokenizer, probe_prompts[0::2])
    s2 = wrapper.capture_sublayer_stats(tokenizer, probe_prompts[1::2])
    split_gain_diff = float(max(
        np.max(np.abs(1.0 - s1["gain_mlp"] / np.maximum(stats["gain_mlp"], 1e-6))),
        np.max(np.abs(1.0 - s2["gain_mlp"] / np.maximum(stats["gain_mlp"], 1e-6))),
        np.max(np.abs(1.0 - s1["gain_attn"] / np.maximum(stats["gain_attn"], 1e-6))),
        np.max(np.abs(1.0 - s2["gain_attn"] / np.maximum(stats["gain_attn"], 1e-6))),
    ))

    # 2. Behavioral CAL-only stratified split & 0.5% benign Gaussian weight-noise calibration
    cal_items = build_diag_items(bench, split=split)
    qa_books = [b for b in ALL_BOOK_NAMES if b != "L"]
    all_qa_cal: List[MCQItem] = []
    slices: Dict[str, slice] = {}
    for bname in qa_books:
        st = len(all_qa_cal)
        all_qa_cal.extend(cal_items[bname])
        slices[bname] = slice(st, len(all_qa_cal))

    ev_base = evaluate_mcq(model, tokenizer, all_qa_cal, batch_size=32)
    per_book_margins: Dict[str, np.ndarray] = {}
    base_cal_m: Dict[str, float] = {}
    for bname in qa_books:
        ms = np.array([float(x["margin"]) for x in ev_base["items"][slices[bname]]], dtype=np.float64)
        per_book_margins[bname] = ms
        base_cal_m[bname] = float(np.mean(ms))

    # L odd/even passage PPL split on CAL
    l_all = cal_items["L"]
    ppl_all = evaluate_perplexity(model, tokenizer, l_all, batch_size=12)
    ppl_odd = evaluate_perplexity(model, tokenizer, l_all[0::2], batch_size=12)
    ppl_even = evaluate_perplexity(model, tokenizer, l_all[1::2], batch_size=12)
    l_split_jitter = abs(math.log(max(ppl_odd, 1e-6)) - math.log(max(ppl_even, 1e-6))) / math.sqrt(2.0)

    # Stratified odd-vs-even CAL margin split (models natural CAL-vs-unseen-EVAL variation)
    dyn_qa = {b: max(base_cal_m[b], 1.5) for b in qa_books}
    qa_split_drops = []
    for bname in qa_books:
        ms = per_book_margins[bname]
        if len(ms) >= 2:
            d = abs(float(np.mean(ms[0::2])) - float(np.mean(ms[1::2]))) / (math.sqrt(2.0) * dyn_qa[bname])
        else:
            d = 0.0
        qa_split_drops.append(d)
    cal_split_behav_max = float(max(max(qa_split_drops), l_split_jitter))
    cal_split_behav_p75 = float(np.percentile(qa_split_drops + [l_split_jitter], 75))

    # 0.5% Gaussian weight noise on all down_proj layers (CAL-only perturbation test)
    snap = snapshot_mlp_down_weights(model)
    all_layers = get_transformer_layers(model)
    g_gen = torch.Generator(device="cpu").manual_seed(seed)
    try:
        with torch.no_grad():
            for li in range(dims["num_layers"]):
                w = all_layers[li].mlp.down_proj.weight
                std = float(w.float().std().item()) * 0.005
                noise = torch.randn(w.shape, generator=g_gen, dtype=torch.float32) * std
                w.add_(noise.to(device=w.device, dtype=w.dtype))
        s_noise = wrapper.capture_sublayer_stats(tokenizer, probe_prompts)
        noise_gain_diff = float(max(
            np.max(np.abs(1.0 - s_noise["gain_mlp"] / np.maximum(stats["gain_mlp"], 1e-6))),
            np.max(np.abs(1.0 - s_noise["gain_attn"] / np.maximum(stats["gain_attn"], 1e-6))),
        ))
        m_noise, _ = _evaluate_suite_margins_and_accs(model, tokenizer, cal_items, book_names=ALL_BOOK_NAMES)
        noise_behav_diff = float(max(
            ((base_cal_m[b] - m_noise[b]) / dyn_qa[b]) if b != "L" else (-math.log(max(ppl_all, 1e-6)) - m_noise["L"])
            for b in ALL_BOOK_NAMES
        ))
    finally:
        restore_mlp_down_weights(model, snap)

    tau_gain = round(max(0.12, split_gain_diff * 1.35, noise_gain_diff * 1.5), 4)
    tau_behav = round(max(0.25, cal_split_behav_p75 * 1.25, l_split_jitter * 1.15, noise_behav_diff * 2.0), 4)

    return ModelAtlas(
        model_id=str(getattr(model.config, "_name_or_path", "unknown")),
        num_layers=dims["num_layers"],
        hidden_size=dims["hidden_size"],
        intermediate_size=dims["intermediate_size"],
        baseline_gain_mlp=stats["gain_mlp"],
        baseline_gain_attn=stats["gain_attn"],
        baseline_delta_mlp_norm=stats["delta_mlp_norm"],
        baseline_delta_attn_norm=stats["delta_attn_norm"],
        probe_prompts=probe_prompts,
        baseline_h_in=stats["h_in"],
        healthy_cal_stats={
            "split_gain_jitter_max": round(split_gain_diff, 4),
            "noise_0p5pct_gain_jitter": round(noise_gain_diff, 4),
            "cal_split_behav_max": round(cal_split_behav_max, 4),
            "cal_split_behav_p75": round(cal_split_behav_p75, 4),
            "l_split_behav_jitter": round(float(l_split_jitter), 4),
            "noise_0p5pct_behav_jitter": round(noise_behav_diff, 4),
            "tau_gain_drop": tau_gain,
            "tau_behav_drop": tau_behav,
        },
        metadata={"split": split, "n_probe_prompts": len(probe_prompts)},
    )


def build_circuit_library(
    model: Any,
    tokenizer: Any,
    bench: Dict[str, Any],
    *,
    edit_layers: Optional[Sequence[int]] = None,
    knockout_frac: float = 0.10,
    lambda_bg: float = 0.7,
    lambda_L: float = 0.4,
    split: str = "cal",
    seed: int = 42,
    scoring_mode: str = "pullback",
    attn_head_cconf: bool = False,
) -> CircuitLibrary:
    """Build Battery A CircuitLibrary over all 9 QA books + L Backbone strictly on `CAL`.

    Args:
      scoring_mode: `"pullback"` (RMS(a) * pullback_norm) or `"attr_patch"` (1-backward |a * grad|).
      attn_head_cconf: If True, also compute per-head `o_proj` attribution mask for `C_conf`
        (respecting the Attention Purity Law!) and use hybrid knockout on `C_conf`.
    """
    if scoring_mode not in ("pullback", "attr_patch"):
        raise ValueError(f"Unknown scoring_mode={scoring_mode!r}; expected 'pullback' or 'attr_patch'")

    dims = get_model_dims(model)
    L = dims["num_layers"]
    d_ff = dims["intermediate_size"]
    if edit_layers is None:
        ed_layers = list(range(max(1, int(round(0.17 * L))), L - 1))
    else:
        ed_layers = sorted(int(x) for x in edit_layers)

    # 1. Precompute pullback channel norms if needed
    pb_norms: Dict[int, np.ndarray] = {}
    if scoring_mode == "pullback":
        for li in range(L):
            G = compute_down_pullback_gram(model, li)
            pb_norms[li] = compute_channel_norms(model, li, G_pull=G).cpu().numpy().astype(np.float64)

    # 2. Collect CAL activations for every book across ALL layers (L over interior prose tokens!)
    cal_items = build_diag_items(bench, split=split)
    book_acts: Dict[str, Dict[int, np.ndarray]] = {}
    book_mid_acts: Dict[str, Dict[int, np.ndarray]] = {}
    for bname in ALL_BOOK_NAMES:
        items = cal_items[bname]
        if bname == "L":
            res_l = _collect_batched_interior_activations(
                model, tokenizer, items, layers=list(range(L)), skip_start=2, skip_end=1,
            )
            book_acts[bname] = res_l["interior_toks"]
            book_mid_acts[bname] = res_l["mid_prompt"]
        else:
            res = _collect_batched_last_activations_and_logits(
                model, tokenizer, [it.prompt for it in items],
                layers=list(range(L)), capture_mlp_act=True, capture_logits=False,
            )
            book_acts[bname] = res["mlp_act"]
            book_mid_acts[bname] = res["mlp_act"]

    # 3. Compute importance score E_pull/E_attr, normalized layer profiles w_l, depth COM mu_i, and E_hat
    E_pull_all: Dict[str, Dict[int, np.ndarray]] = {}
    E_hat_edit: Dict[str, Dict[int, np.ndarray]] = {}
    layer_weights_all: Dict[str, np.ndarray] = {}
    mu_depth_all: Dict[str, float] = {}
    attn_raw_scores: Dict[str, Dict[int, np.ndarray]] = {}

    for bname in ALL_BOOK_NAMES:
        e_map: Dict[int, np.ndarray] = {}
        if scoring_mode == "pullback":
            for li in range(L):
                a = book_acts[bname][li].astype(np.float64)
                rms = np.sqrt(np.mean(a ** 2, axis=0))
                e_map[li] = (rms * pb_norms[li]).astype(np.float32)
            if attn_head_cconf and bname in ("C_conf", "L", "F_capital", "R_arith"):
                _, a_scores = score_book_attr_patching(
                    model, tokenizer, cal_items[bname], is_prose=(bname == "L"),
                    layers=(), attn_layers=ed_layers,
                )
                attn_raw_scores[bname] = a_scores
        else:
            need_attn = ed_layers if attn_head_cconf else ()
            m_scores, a_scores = score_book_attr_patching(
                model, tokenizer, cal_items[bname], is_prose=(bname == "L"),
                layers=list(range(L)), attn_layers=need_attn,
            )
            e_map = m_scores
            if attn_head_cconf:
                attn_raw_scores[bname] = a_scores

        w_l = np.array([float(e_map[li].sum()) for li in range(L)], dtype=np.float64)
        tot_w = max(float(w_l.sum()), 1e-12)
        w_l_norm = (w_l / tot_w).astype(np.float32)
        E_pull_all[bname] = e_map
        layer_weights_all[bname] = w_l_norm
        mu_depth_all[bname] = float(np.sum(np.arange(L, dtype=np.float64) * w_l_norm))

        tot_edit = sum(float(e_map[li].sum()) for li in ed_layers)
        E_hat_edit[bname] = {
            li: (e_map[li].astype(np.float64) / max(tot_edit, 1e-12)) for li in ed_layers
        }

    # Optional C_conf contrastive attention-head o_proj mask (Attention Purity Law test)
    cconf_attn_mask: Optional[Dict[int, np.ndarray]] = None
    cconf_attn_scores: Optional[Dict[int, np.ndarray]] = None
    if attn_head_cconf and "C_conf" in attn_raw_scores:
        bg_keys = [k for k in attn_raw_scores.keys() if k != "C_conf"]
        cc_hat = {}
        tot_cc = sum(float(attn_raw_scores["C_conf"][li].sum()) for li in ed_layers)
        for li in ed_layers:
            cc_hat[li] = attn_raw_scores["C_conf"][li].astype(np.float64) / max(tot_cc, 1e-12)
        bg_hats = []
        for k in bg_keys:
            tk = sum(float(attn_raw_scores[k][li].sum()) for li in ed_layers)
            bg_hats.append({li: attn_raw_scores[k][li].astype(np.float64) / max(tk, 1e-12) for li in ed_layers})
        cconf_attn_scores = {}
        for li in ed_layers:
            if bg_hats:
                bg_m = np.mean([bh[li] for bh in bg_hats], axis=0)
                cconf_attn_scores[li] = np.maximum(0.0, cc_hat[li] - float(lambda_bg) * bg_m).astype(np.float32)
            else:
                cconf_attn_scores[li] = cc_hat[li].astype(np.float32)
        cconf_attn_mask = _select_global_top_mask(cconf_attn_scores, knockout_frac)

    # 4. Build raw top-rho masks and contrastive specialist masks S_i^spec
    books: Dict[str, CircuitBook] = {}
    for bname, regime, subtype in BOOK_SPECS:
        raw_mask = _select_global_top_mask(E_hat_edit[bname], knockout_frac)
        spec_scores: Dict[int, np.ndarray] = {}
        other_qa = [q for q in QA_BOOK_NAMES if q != bname]
        for li in ed_layers:
            bg = np.mean([E_hat_edit[q][li] for q in other_qa], axis=0)
            if bname == "L":
                s_arr = np.maximum(0.0, E_hat_edit["L"][li] - float(lambda_bg) * bg)
            else:
                s_arr = np.maximum(
                    0.0,
                    E_hat_edit[bname][li] - float(lambda_bg) * bg - float(lambda_L) * E_hat_edit["L"][li],
                )
            spec_scores[li] = s_arr.astype(np.float32)

        spec_mask = _select_global_top_mask(spec_scores, knockout_frac)
        books[bname] = CircuitBook(
            name=bname,
            regime=regime,
            subtype=subtype,
            edit_layers=ed_layers,
            knockout_frac=float(knockout_frac),
            E_pull=E_pull_all[bname],
            layer_weights=layer_weights_all[bname],
            mu_depth=mu_depth_all[bname],
            raw_mask=raw_mask,
            spec_mask=spec_mask,
            spec_scores=spec_scores,
            attn_head_mask=cconf_attn_mask if bname == "C_conf" else None,
            attn_head_scores=cconf_attn_scores if bname == "C_conf" else None,
        )

    # Calibrate A_i^act z-score stats across balanced prompt-level CAL activations
    all_cal_acts_edit: Dict[int, np.ndarray] = {
        li: np.concatenate([book_mid_acts[b][li] for b in ALL_BOOK_NAMES], axis=0)
        for li in ed_layers
    }
    for bname, bk in books.items():
        r_vals = _compute_book_resonance(all_cal_acts_edit, bk)
        bk.cal_act_stats = {
            "mean": float(np.mean(r_vals)),
            "std": float(max(np.std(r_vals), 1e-6)),
        }

    # 5. Pairwise Jaccard overlaps (raw & spec)
    n_b = len(ALL_BOOK_NAMES)
    jac_raw = np.zeros((n_b, n_b), dtype=np.float32)
    jac_spec = np.zeros((n_b, n_b), dtype=np.float32)
    flat_raw = {b: _flat_mask(books[b].raw_mask) for b in ALL_BOOK_NAMES}
    flat_spec = {b: _flat_mask(books[b].spec_mask) for b in ALL_BOOK_NAMES}
    for i, bi in enumerate(ALL_BOOK_NAMES):
        for j, bj in enumerate(ALL_BOOK_NAMES):
            jac_raw[i, j] = float(np.sum(flat_raw[bi] & flat_raw[bj])) / max(1, int(np.sum(flat_raw[bi] | flat_raw[bj])))
            jac_spec[i, j] = float(np.sum(flat_spec[bi] & flat_spec[bj])) / max(1, int(np.sum(flat_spec[bi] | flat_spec[bj])))

    # 6. Removal-signature matrix Delta^(margin) & Delta^(acc) + random & L_only controls
    # BUG 2 FIX: `L_only` uses `books["L"].raw_mask` (NOT `books["L"].spec_mask` duplicate!)
    base_margins, base_accs = _evaluate_suite_margins_and_accs(model, tokenizer, cal_items, book_names=ALL_BOOK_NAMES)
    chance_margins = {b: 0.0 for b in ALL_BOOK_NAMES}

    rng = np.random.default_rng(seed)
    rand_scores = {li: rng.random(d_ff).astype(np.float32) for li in ed_layers}
    rand_mask = _select_global_top_mask(rand_scores, knockout_frac)

    row_names = list(ALL_BOOK_NAMES) + ["random", "L_only"]
    row_specs: List[Tuple[Dict[int, np.ndarray], Optional[Dict[int, np.ndarray]]]] = (
        [(books[b].spec_mask, books[b].attn_head_mask) for b in ALL_BOOK_NAMES]
        + [(rand_mask, None), (books["L"].raw_mask, None)]
    )

    rem_margin = np.zeros((len(row_names), n_b), dtype=np.float32)
    rem_acc = np.zeros((len(row_names), n_b), dtype=np.float32)

    for ri, (m_zero, a_zero) in enumerate(row_specs):
        with _knockout_channel_masks(model, m_zero, attn_head_masks=a_zero):
            ko_m, ko_a = _evaluate_suite_margins_and_accs(model, tokenizer, cal_items, book_names=ALL_BOOK_NAMES)
        for ci, bcol in enumerate(ALL_BOOK_NAMES):
            rem_margin[ri, ci] = float(base_margins[bcol] - ko_m[bcol])
            if bcol == "L":
                rem_acc[ri, ci] = float(ko_a["L"] / max(base_accs["L"], 1e-6) - 1.0)
            else:
                rem_acc[ri, ci] = float(base_accs[bcol] - ko_a[bcol])

    # 7. Macro-5 & Fine-9 DDI + Specificity
    macro5_list = [(k, v) for k, v in MACRO5_GROUPS.items()]
    fine9_list = [(b, [b]) for b in QA_BOOK_NAMES]
    ddi_macro5, spec_macro5, _ = _compute_ddi_and_spec(
        rem_margin, row_names, ALL_BOOK_NAMES, base_margins, chance_margins, macro5_list,
    )
    ddi_fine9, spec_fine9, mean_spec_fine9 = _compute_ddi_and_spec(
        rem_margin, row_names, ALL_BOOK_NAMES, base_margins, chance_margins, fine9_list,
    )

    # 8. Pairwise Hydra Interactions: I_t(u, v) = delta_t(u U v) - delta_t(u) - delta_t(v)
    union_syll_bool = {
        li: (books["R_syll"].spec_mask[li] | books["R_bool"].spec_mask[li]) for li in ed_layers
    }
    hydra_tasks = ["R_syll", "R_bool", "R_order", "R_arith", "F_capital", "L"]
    hydra_items = {k: cal_items[k] for k in hydra_tasks}
    with _knockout_channel_masks(model, union_syll_bool):
        u_sb_m, _ = _evaluate_suite_margins_and_accs(model, tokenizer, hydra_items, book_names=hydra_tasks)

    idx_syll = row_names.index("R_syll")
    idx_bool = row_names.index("R_bool")
    hydra_book_pair: Dict[str, Any] = {}
    for t in hydra_tasks:
        c_idx = ALL_BOOK_NAMES.index(t)
        d_u = float(rem_margin[idx_syll, c_idx])
        d_v = float(rem_margin[idx_bool, c_idx])
        d_uv = float(base_margins[t] - u_sb_m[t])
        hydra_book_pair[t] = {
            "delta_u": round(d_u, 4),
            "delta_v": round(d_v, 4),
            "delta_uv": round(d_uv, 4),
            "I_uv": round(d_uv - d_u - d_v, 4),
        }

    from .hooks import scale_sublayers

    band1 = [li for li in range(4, min(9, L))]
    band2 = [li for li in range(14, min(23, L))]
    band_tasks = {
        "F": bench[f"F_{split}"],
        "R": bench[f"R_{split}"],
        "C_conf": bench[f"C_conf_{split}"],
        "L": bench[f"L_{split}"],
    }
    band_base, _ = _evaluate_suite_margins_and_accs(model, tokenizer, band_tasks, book_names=list(band_tasks.keys()))
    with scale_sublayers(model, mlp_scales={li: 0.0 for li in band1}):
        m_b1, _ = _evaluate_suite_margins_and_accs(model, tokenizer, band_tasks, book_names=list(band_tasks.keys()))
    with scale_sublayers(model, mlp_scales={li: 0.0 for li in band2}):
        m_b2, _ = _evaluate_suite_margins_and_accs(model, tokenizer, band_tasks, book_names=list(band_tasks.keys()))
    with scale_sublayers(model, mlp_scales={li: 0.0 for li in sorted(set(band1 + band2))}):
        m_b12, _ = _evaluate_suite_margins_and_accs(model, tokenizer, band_tasks, book_names=list(band_tasks.keys()))

    hydra_band_pair: Dict[str, Any] = {}
    for t in band_tasks:
        d_1 = float(band_base[t] - m_b1[t])
        d_2 = float(band_base[t] - m_b2[t])
        d_12 = float(band_base[t] - m_b12[t])
        hydra_band_pair[t] = {
            "delta_L04_08": round(d_1, 4),
            "delta_L14_22": round(d_2, 4),
            "delta_both": round(d_12, 4),
            "I_band": round(d_12 - d_1 - d_2, 4),
        }

    return CircuitLibrary(
        model_id=str(getattr(model.config, "_name_or_path", "unknown")),
        num_layers=L,
        hidden_size=dims["hidden_size"],
        intermediate_size=d_ff,
        edit_layers=ed_layers,
        knockout_frac=float(knockout_frac),
        book_names=list(ALL_BOOK_NAMES),
        row_names=row_names,
        books=books,
        jaccard_raw=jac_raw,
        jaccard_spec=jac_spec,
        removal_margin=rem_margin,
        removal_acc=rem_acc,
        baseline_margins=base_margins,
        baseline_accs=base_accs,
        chance_margins=chance_margins,
        ddi_macro5=ddi_macro5,
        ddi_fine9=ddi_fine9,
        spec_per_book={**spec_fine9, **{f"macro_{k}": v for k, v in spec_macro5.items()}},
        mean_spec_fine9=mean_spec_fine9,
        hydra_interactions={"R_syll_vs_R_bool": hydra_book_pair, "L04_08_vs_L14_22": hydra_band_pair},
        metadata={
            "lambda_bg": lambda_bg,
            "lambda_L": lambda_L,
            "split": split,
            "scoring_mode": scoring_mode,
            "attn_head_cconf": attn_head_cconf,
        },
    )


def discover_atlas_and_library(
    model: Any,
    tokenizer: Any,
    bench: Dict[str, Any],
    *,
    edit_layers: Optional[Sequence[int]] = None,
    knockout_frac: float = 0.10,
    lambda_bg: float = 0.7,
    lambda_L: float = 0.4,
    split: str = "cal",
    scoring_mode: str = "pullback",
    attn_head_cconf: bool = False,
) -> Tuple[ModelAtlas, CircuitLibrary]:
    """Convenience operator returning (ModelAtlas, CircuitLibrary) fitted strictly on `CAL`."""
    atlas = build_model_atlas(model, tokenizer, bench, split=split)
    lib = build_circuit_library(
        model, tokenizer, bench,
        edit_layers=edit_layers, knockout_frac=knockout_frac,
        lambda_bg=lambda_bg, lambda_L=lambda_L, split=split,
        scoring_mode=scoring_mode, attn_head_cconf=attn_head_cconf,
    )
    return atlas, lib


def compute_backbone_sufficiency(
    model: Any,
    tokenizer: Any,
    library: CircuitLibrary,
    items_by_book: Dict[str, List[Any]],
    *,
    keep_frac: float = 0.25,
) -> Dict[str, Any]:
    """Backbone-Conditioned Relative Sufficiency Suff_i(C_i; B, rho=keep_frac).

    Keeps Backbone B (layers outside edit_layers + L.raw_mask inside edit_layers)
    plus top-`keep_frac` C_i specialist channels in edit_layers, knocking out all other
    edit_layer channels, and measures target recovery vs off-target recovery relative to B-only.
    """
    ed_layers = library.edit_layers
    l_mask = library.books["L"].raw_mask
    zero_b_only = {li: ~l_mask[li] for li in ed_layers}

    with _knockout_channel_masks(model, zero_b_only):
        m_b_only, _ = _evaluate_suite_margins_and_accs(
            model, tokenizer, items_by_book, book_names=library.book_names,
        )

    per_book: Dict[str, Any] = {}
    for bname in QA_BOOK_NAMES:
        ci_keep = _select_global_top_mask(library.books[bname].spec_scores, keep_frac)
        zero_mask = {li: ~(l_mask[li] | ci_keep[li]) for li in ed_layers}
        with _knockout_channel_masks(model, zero_mask):
            m_b_ci, _ = _evaluate_suite_margins_and_accs(
                model, tokenizer, items_by_book, book_names=library.book_names,
            )

        recov: Dict[str, float] = {}
        for col in QA_BOOK_NAMES:
            denom = max(library.baseline_margins[col] - m_b_only[col], 1.5)
            recov[col] = float((m_b_ci[col] - m_b_only[col]) / denom)

        tgt_recov = recov[bname]
        off_recov = float(np.mean([recov[c] for c in QA_BOOK_NAMES if c != bname]))
        suff_rel = (tgt_recov - off_recov) / (abs(tgt_recov) + abs(off_recov) + 1e-8)
        per_book[bname] = {
            "target_recovery": round(tgt_recov, 4),
            "off_target_recovery": round(off_recov, 4),
            "suff_rel": round(float(suff_rel), 4),
            "target_margin_b_only": round(float(m_b_only[bname]), 4),
            "target_margin_b_ci": round(float(m_b_ci[bname]), 4),
            "L_log_ppl_shift_vs_base": round(float(library.baseline_margins["L"] - m_b_ci["L"]), 4),
        }

    return {
        "keep_frac": float(keep_frac),
        "b_only_margins": {k: round(float(v), 4) for k, v in m_b_only.items()},
        "mean_target_recovery": round(float(np.mean([v["target_recovery"] for v in per_book.values()])), 4),
        "mean_off_target_recovery": round(float(np.mean([v["off_target_recovery"] for v in per_book.values()])), 4),
        "mean_suff_rel": round(float(np.mean([v["suff_rel"] for v in per_book.values()])), 4),
        "per_book": per_book,
    }


@torch.no_grad()
def compute_random_matched_filter_attribution(
    model: Any,
    tokenizer: Any,
    library: CircuitLibrary,
    prompts: Sequence[str],
    true_books: Sequence[str],
    *,
    seeds: Sequence[int] = (0, 1, 2),
    batch_size: int = 24,
) -> Dict[str, Any]:
    """Random-rho% Mask Matched Filter control for Test A2 (10-book and 9-QA-book)."""
    res = _collect_batched_last_activations_and_logits(
        model, tokenizer, prompts, layers=library.edit_layers, capture_mlp_act=True, capture_logits=False, batch_size=batch_size,
    )
    acts = res["mlp_act"]
    seed_rows: List[Dict[str, float]] = []
    for sd in seeds:
        rng = np.random.default_rng(sd)
        n_p = len(prompts)
        n_b = len(library.book_names)
        scores = np.zeros((n_p, n_b), dtype=np.float32)
        for bi, bname in enumerate(library.book_names):
            bk = library.books[bname]
            rand_sc = {li: rng.random(library.intermediate_size).astype(np.float32) for li in library.edit_layers}
            rand_m = _select_global_top_mask(rand_sc, library.knockout_frac)
            num = np.zeros(n_p, dtype=np.float64)
            denom = 0.0
            for li in library.edit_layers:
                m = rand_m[li]
                if not np.any(m):
                    continue
                w = bk.spec_scores[li][m].astype(np.float64)
                if float(w.sum()) <= 0:
                    w = np.ones_like(w)
                a = np.abs(acts[li][:, m].astype(np.float64))
                num += a @ w
                denom += float(w.sum())
            raw = (num / max(denom, 1e-8)).astype(np.float32)
            # Standardize within CAL/prompt resonance across prompts using sample mean/std
            scores[:, bi] = (raw - float(np.mean(raw))) / max(float(np.std(raw)), 1e-6)

        preds = [library.book_names[int(i)] for i in np.argmax(scores, axis=1)]
        acc_10 = float(np.mean([p == y for p, y in zip(preds, true_books)]))
        m5_10 = float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(preds, true_books)]))

        qa_idx = [i for i, y in enumerate(true_books) if y != "L"]
        qa_cols = [i for i, b in enumerate(library.book_names) if b != "L"]
        preds_9 = [library.book_names[qa_cols[int(np.argmax(scores[i, qa_cols]))]] for i in qa_idx]
        true_9 = [true_books[i] for i in qa_idx]
        acc_9 = float(np.mean([p == y for p, y in zip(preds_9, true_9)]))
        m5_9 = float(np.mean([_book_to_macro5(p) == _book_to_macro5(y) for p, y in zip(preds_9, true_9)]))
        seed_rows.append({"seed": int(sd), "acc_10": acc_10, "m5_10": m5_10, "acc_9qa": acc_9, "m5_9qa": m5_9})

    return {
        "seeds": list(seeds),
        "per_seed": seed_rows,
        "mean_acc_10": round(float(np.mean([r["acc_10"] for r in seed_rows])), 4),
        "mean_m5_10": round(float(np.mean([r["m5_10"] for r in seed_rows])), 4),
        "mean_acc_9qa": round(float(np.mean([r["acc_9qa"] for r in seed_rows])), 4),
        "mean_m5_9qa": round(float(np.mean([r["m5_9qa"] for r in seed_rows])), 4),
    }


@torch.no_grad()
def attribute_prompt_circuits(
    model: Any,
    tokenizer: Any,
    library: CircuitLibrary,
    prompts: Sequence[str],
    *,
    batch_size: int = 24,
    seed: int = 123,
) -> Dict[str, Any]:
    """Blind prompt-only circuit attribution (ZERO trained keyword probes!).

    Computes for each prompt x and each book i:
      1. A_i^act(x): 1-pass CAL-z-scored specialist-mask Activation Resonance.
      2. A_i^causal(x): Label-free causal knockout KL D_KL(p_M(.|x) || p_{M \\ M_i^spec}(.|x)).
    """
    res_base = _collect_batched_last_activations_and_logits(
        model, tokenizer, prompts,
        layers=library.edit_layers,
        capture_mlp_act=True,
        capture_logits=True,
        batch_size=batch_size,
    )
    acts = res_base["mlp_act"]
    p_base = np.clip(res_base["probs"].astype(np.float64), 1e-12, 1.0)
    log_p_base = np.log(p_base)

    n_p = len(prompts)
    n_b = len(library.book_names)
    A_act = np.zeros((n_p, n_b), dtype=np.float32)
    A_causal = np.zeros((n_p, n_b), dtype=np.float32)

    for bi, bname in enumerate(library.book_names):
        bk = library.books[bname]
        r_raw = _compute_book_resonance(acts, bk)
        A_act[:, bi] = (r_raw - bk.cal_act_stats["mean"]) / max(bk.cal_act_stats["std"], 1e-6)

        with _knockout_channel_masks(model, bk.spec_mask, attn_head_masks=bk.attn_head_mask):
            res_ko = _collect_batched_last_activations_and_logits(
                model, tokenizer, prompts,
                layers=library.edit_layers,
                capture_mlp_act=False,
                capture_logits=True,
                batch_size=batch_size,
            )
        p_ko = np.clip(res_ko["probs"].astype(np.float64), 1e-12, 1.0)
        kl = np.sum(p_base * (log_p_base - np.log(p_ko)), axis=-1)
        A_causal[:, bi] = kl.astype(np.float32)

    # Random knockout baseline for causal KL comparison
    rng = np.random.default_rng(seed)
    rand_scores = {li: rng.random(library.intermediate_size).astype(np.float32) for li in library.edit_layers}
    rand_mask = _select_global_top_mask(rand_scores, library.knockout_frac)
    with _knockout_channel_masks(model, rand_mask):
        res_rnd = _collect_batched_last_activations_and_logits(
            model, tokenizer, prompts,
            layers=library.edit_layers,
            capture_mlp_act=False,
            capture_logits=True,
            batch_size=batch_size,
        )
    p_rnd = np.clip(res_rnd["probs"].astype(np.float64), 1e-12, 1.0)
    A_causal_random = np.sum(p_base * (log_p_base - np.log(p_rnd)), axis=-1).astype(np.float32)

    pred_act = [library.book_names[int(i)] for i in np.argmax(A_act, axis=1)]
    pred_causal = [library.book_names[int(i)] for i in np.argmax(A_causal, axis=1)]

    return {
        "book_names": list(library.book_names),
        "A_act": A_act,
        "A_causal": A_causal,
        "A_causal_random": A_causal_random,
        "pred_act": pred_act,
        "pred_causal": pred_causal,
    }


def _book_to_macro5(book_name: str) -> str:
    for mname, members in MACRO5_GROUPS.items():
        if book_name in members:
            return mname
    if book_name == "R_seq":
        return "R_logic"
    return book_name


def diagnose_model_lesion(
    model_forward_fn_or_wrapped: Any,
    tokenizer: Any,
    atlas: ModelAtlas,
    library: CircuitLibrary,
    diag_items: Dict[str, List[Any]],
    *,
    baseline_margins: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Forward-only blind lesion diagnosis (forbids accessing .parameters() / weights!).

    Returns:
      - is_lesioned: Healthy vs Lesioned classification (calibrated on CAL).
      - WHERE: module_type ("mlp" | "attn" | "none"), layer_window via gain drop rho_mod^(l),
        plus raw residual diff norm baseline for direct comparison.
      - WHICH: single-book cosine match (Fine & Macro-5) and NNLS decomposition for compound lesions.
    """
    wrapper = (
        model_forward_fn_or_wrapped
        if isinstance(model_forward_fn_or_wrapped, ForwardOnlyModelWrapper)
        else ForwardOnlyModelWrapper(model_forward_fn_or_wrapped)
    )

    # 1. WHERE: sublayer gain drop rho_mod^(l) = 1 - g_mod,lesion / g_mod,0 vs raw residual diff baseline
    stats = wrapper.capture_sublayer_stats(tokenizer, atlas.probe_prompts)
    rho_mlp = 1.0 - stats["gain_mlp"] / np.maximum(atlas.baseline_gain_mlp, 1e-6)
    rho_attn = 1.0 - stats["gain_attn"] / np.maximum(atlas.baseline_gain_attn, 1e-6)

    raw_diff_mlp = np.abs(1.0 - stats["delta_mlp_norm"] / np.maximum(atlas.baseline_delta_mlp_norm, 1e-6))
    raw_diff_attn = np.abs(1.0 - stats["delta_attn_norm"] / np.maximum(atlas.baseline_delta_attn_norm, 1e-6))

    max_rho_mlp = float(np.max(rho_mlp))
    max_rho_attn = float(np.max(rho_attn))
    max_gain_drop = max(max_rho_mlp, max_rho_attn)

    # 2. WHICH: behavioral margin-drop vector across library books
    ref_margins = baseline_margins if baseline_margins is not None else library.baseline_margins
    obs_margins, obs_accs = _evaluate_suite_margins_and_accs(wrapper, tokenizer, diag_items, book_names=library.book_names)
    delta_vec = np.array([float(ref_margins[b] - obs_margins[b]) for b in library.book_names], dtype=np.float64)
    dyn = np.array([
        max(ref_margins[b] - library.chance_margins.get(b, 0.0), 1.5) if b != "L" else 1.0
        for b in library.book_names
    ], dtype=np.float64)
    delta_norm = delta_vec / dyn
    max_behav_drop = float(np.max(delta_norm))

    tau_gain = float(atlas.healthy_cal_stats.get("tau_gain_drop", 0.12))
    tau_behav = float(atlas.healthy_cal_stats.get("tau_behav_drop", 0.20))
    is_lesioned = bool((max_gain_drop > tau_gain) or (max_behav_drop > tau_behav))

    # True residual-stream drift ||h_lesion^(l) - h_0^(l)||_2 / ||h_0^(l)||_2
    if atlas.baseline_h_in is not None and stats["h_in"].shape == atlas.baseline_h_in.shape:
        h_diff = np.linalg.norm(stats["h_in"] - atlas.baseline_h_in, axis=-1)
        h_base = np.maximum(np.linalg.norm(atlas.baseline_h_in, axis=-1), 1e-8)
        res_drift = np.mean(h_diff / h_base, axis=0)
    else:
        res_drift = np.maximum(raw_diff_mlp, raw_diff_attn)

    if not is_lesioned:
        pred_module = "none"
        pred_layers_gain: List[int] = []
        pred_layers_raw: List[int] = []
        pred_layers_res_drift: List[int] = []
    else:
        mlp_hit = max_rho_mlp > tau_gain
        attn_hit = max_rho_attn > tau_gain
        if mlp_hit and attn_hit:
            pred_module = "both"
            mlp_ls = {i for i, v in enumerate(rho_mlp) if v >= max(tau_gain * 0.6, 0.5 * max_rho_mlp)}
            attn_ls = {i for i, v in enumerate(rho_attn) if v >= max(tau_gain * 0.6, 0.5 * max_rho_attn)}
            pred_layers_gain = sorted(mlp_ls | attn_ls)
        elif mlp_hit:
            pred_module = "mlp"
            pred_layers_gain = [int(i) for i, v in enumerate(rho_mlp) if v >= max(tau_gain * 0.6, 0.5 * max_rho_mlp)]
        elif attn_hit:
            pred_module = "attn"
            pred_layers_gain = [int(i) for i, v in enumerate(rho_attn) if v >= max(tau_gain * 0.6, 0.5 * max_rho_attn)]
        else:
            pred_module = "none"
            pred_layers_gain = []

        raw_active = raw_diff_mlp if float(np.max(raw_diff_mlp)) >= float(np.max(raw_diff_attn)) else raw_diff_attn
        pk_raw = float(np.max(raw_active))
        pred_layers_raw = [int(i) for i, v in enumerate(raw_active) if v >= max(tau_gain * 0.6, 0.5 * pk_raw)]

        pk_drift = float(np.max(res_drift))
        pred_layers_res_drift = [int(i) for i, v in enumerate(res_drift) if v >= max(0.02, 0.5 * pk_drift)] if pk_drift > 1e-6 else []

    # Common-mode-orthogonal + CAL-vs-EVAL fractional normalization for cosine matching
    n_b = len(library.book_names)
    cal_dyn = np.array([
        max(library.baseline_margins[b] - library.chance_margins.get(b, 0.0), 1.5) if b != "L" else 1.0
        for b in library.book_names
    ], dtype=np.float64)
    sig_frac = library.removal_margin[:n_b, :].astype(np.float64) / cal_dyn[None, :]
    col_scale = np.maximum(np.max(np.abs(sig_frac), axis=0), 0.25)
    sig_scaled = sig_frac / col_scale[None, :]
    delta_scaled = delta_norm / col_scale

    if "random" in library.row_names:
        r_vec = (library.removal_margin[library.row_names.index("random")].astype(np.float64) / cal_dyn) / col_scale
    else:
        r_vec = sig_scaled.mean(axis=0)
    r_u = r_vec / max(float(np.linalg.norm(r_vec)), 1e-8)

    sig_orth = sig_scaled - np.outer(sig_scaled @ r_u, r_u)
    delta_orth = delta_scaled - float(np.dot(delta_scaled, r_u)) * r_u

    d_orth_norm = float(np.linalg.norm(delta_orth))
    cos_scores: Dict[str, float] = {}
    for bi, bname in enumerate(library.book_names):
        s_vec = sig_orth[bi]
        s_norm = float(np.linalg.norm(s_vec))
        if d_orth_norm < 1e-8 or s_norm < 1e-8:
            cos_scores[bname] = 0.0
        else:
            cos_scores[bname] = float(np.dot(delta_orth, s_vec) / (d_orth_norm * s_norm))

    pred_book = max(cos_scores.keys(), key=lambda k: cos_scores[k]) if is_lesioned else "healthy"
    pred_macro5 = _book_to_macro5(pred_book) if is_lesioned else "healthy"

    # NNLS decomposition with nuisance `random` background column absorbing common-mode fragility
    sig_basis = np.vstack([sig_scaled, r_vec[None, :]])  # (n_b + 1, n_b)
    row_norms = np.maximum(np.linalg.norm(sig_basis, axis=1, keepdims=True), 1e-8)
    sig_unit = sig_basis / row_norms
    w_all, _ = nnls(sig_unit.T, delta_scaled)
    w_nnls = w_all[:n_b]
    nnls_pairs = sorted(
        [(library.book_names[i], float(w_nnls[i])) for i in range(n_b)],
        key=lambda x: x[1],
        reverse=True,
    )
    top2_nnls = [p[0] for p in nnls_pairs[:2] if p[1] > 1e-4]

    return {
        "is_lesioned": is_lesioned,
        "max_gain_drop": round(max_gain_drop, 4),
        "max_behav_drop": round(max_behav_drop, 4),
        "pred_module": pred_module,
        "pred_layers_gain_drop": pred_layers_gain,
        "pred_layers_raw_diff": pred_layers_raw,
        "pred_layers_res_drift": pred_layers_res_drift,
        "res_drift": [round(float(x), 4) for x in res_drift],
        "rho_mlp": [round(float(x), 4) for x in rho_mlp],
        "rho_attn": [round(float(x), 4) for x in rho_attn],
        "raw_diff_mlp": [round(float(x), 4) for x in raw_diff_mlp],
        "raw_diff_attn": [round(float(x), 4) for x in raw_diff_attn],
        "pred_book_top1": pred_book,
        "pred_macro5_top1": pred_macro5,
        "cos_scores": {k: round(v, 4) for k, v in cos_scores.items()},
        "nnls_weights": {k: round(v, 4) for k, v in nnls_pairs},
        "nnls_top2": top2_nnls,
        "delta_norm_vec": [round(float(x), 4) for x in delta_norm],
        "obs_margins": {k: round(v, 4) for k, v in obs_margins.items()},
        "obs_accs": {k: round(v, 4) for k, v in obs_accs.items()},
    }
