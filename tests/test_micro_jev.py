"""Unit tests for rcore.micro_jev (zero-overlap audit, donor bias calibration, pruning parity)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rcore.micro_jev import (
    MicroJevItem,
    MicroJevTask,
    apply_micro_jev_pruning,
    audit_micro_jev_overlap,
    build_micro_jev_tasks,
    evaluate_micro_jev_task,
    resolve_label_token_ids,
)
from rcore.operators import restore_mlp_down_weights, snapshot_mlp_down_weights


class _MockTokenizer:
    pad_token_id = 0

    def __init__(self, vocab: Dict[str, int]) -> None:
        self._vocab = vocab

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        if text in self._vocab:
            return [self._vocab[text]]
        # Map any prompt string uniquely by encoding its prefix tag as an integer token
        if text.startswith("SIG:"):
            # Encode class index in token id 100 + cls
            cls_idx = int(text.split(":")[1])
            return [1, 100 + cls_idx]
        return [2, 3]


class _MockBiasedLM(nn.Module):
    """Returns logits = clean signal for true class + large constant bias vector."""

    def __init__(self, vocab_size: int, label_ids: List[int], bias: List[float], signal: float = 2.0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.label_ids = label_ids
        self.bias = torch.tensor(bias, dtype=torch.float32)
        self.signal = float(signal)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        bsz, seqlen = input_ids.shape
        logits = torch.zeros((bsz, seqlen, self.vocab_size), dtype=torch.float32)
        for bi in range(bsz):
            last_tok = int(input_ids[bi, -1].item())
            if attention_mask is not None:
                last_pos = int(attention_mask[bi].sum().item()) - 1
                last_tok = int(input_ids[bi, last_pos].item())
            else:
                last_pos = seqlen - 1
            cls_idx = last_tok - 100
            for k, tid in enumerate(self.label_ids):
                logits[bi, last_pos, tid] = self.bias[k] + (self.signal if k == cls_idx else 0.0)
        return type("Out", (), {"logits": logits})()


class _TinyMLP(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)


class _TinyAttn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.o_proj = nn.Linear(d, d, bias=False)


class _TinyLayer(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn = _TinyAttn(d)
        self.mlp = _TinyMLP(d, d_ff)


class _TinyModel(nn.Module):
    def __init__(self, n_layers: int = 3, d: int = 8, d_ff: int = 16) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyLayer(d, d_ff) for _ in range(n_layers)])


def test_micro_jev_zero_overlap_and_balance() -> None:
    tasks = build_micro_jev_tasks()
    assert set(tasks.keys()) == {"jev_shell", "jev_router", "jev_db_gate", "jev_bug"}
    audit = audit_micro_jev_overlap(tasks)
    assert audit["all_clean"] is True
    for name, task in tasks.items():
        assert len(task.donor) >= 16, f"{name} donor too small"
        assert len(task.eval) >= 40, f"{name} eval too small"
        assert audit[name]["ngram4_overlap"] == 0
        assert audit[name]["key_term_overlap"] == []
        assert audit[name]["leakage_hits"] == []


def test_donor_bias_calibration_invariance() -> None:
    # Binary case: +6.0 bias on class 1 ("No") ruins raw accuracy & Brier, donor calibration restores 1.0
    tok_bin = _MockTokenizer({" Yes": 10, " No": 11})
    assert resolve_label_token_ids(tok_bin, ("Yes", "No")) == [10, 11]
    model_bin = _MockBiasedLM(vocab_size=20, label_ids=[10, 11], bias=[0.0, 6.0], signal=2.0)

    donor_bin = tuple(
        MicroJevItem(f"d_{i}", "bin", f"SIG:{i % 2}", ("Yes", "No")[i % 2], i % 2, f"d {i}", (f"kd{i}",))
        for i in range(6)
    )
    eval_bin = tuple(
        MicroJevItem(f"e_{i}", "bin", f"SIG:{i % 2}", ("Yes", "No")[i % 2], i % 2, f"e {i}", (f"ke{i}",))
        for i in range(10)
    )
    task_bin = MicroJevTask("bin", "mock binary", ("Yes", "No"), donor_bin, eval_bin, is_binary=True)
    res_bin = evaluate_micro_jev_task(model_bin, tok_bin, task_bin, batch_size=4)
    assert res_bin["auroc"] == 1.0
    assert res_bin["raw_acc"] == 0.5
    assert res_bin["cal_acc"] == 1.0
    assert res_bin["cal_brier"] < res_bin["raw_brier"]
    # z_donor = -4.0 for class 0, -8.0 for class 1 -> mean = -6.0
    assert abs(res_bin["donor_bias"] - (-6.0)) < 1e-4

    # 5-way case: large +6.0 bias on class 4 ruins raw acc, donor calibration restores 1.0
    labels_5 = ("A", "B", "C", "D", "E")
    tok_5 = _MockTokenizer({f" {lbl}": 10 + i for i, lbl in enumerate(labels_5)})
    assert resolve_label_token_ids(tok_5, labels_5) == [10, 11, 12, 13, 14]
    model_5 = _MockBiasedLM(vocab_size=20, label_ids=[10, 11, 12, 13, 14], bias=[0.0, 0.0, 0.0, 0.0, 6.0], signal=2.0)

    donor_5 = tuple(
        MicroJevItem(f"d5_{i}", "m5", f"SIG:{i % 5}", labels_5[i % 5], i % 5, f"d5 {i}", (f"kd5_{i}",))
        for i in range(10)
    )
    eval_5 = tuple(
        MicroJevItem(f"e5_{i}", "m5", f"SIG:{i % 5}", labels_5[i % 5], i % 5, f"e5 {i}", (f"ke5_{i}",))
        for i in range(15)
    )
    task_5 = MicroJevTask("m5", "mock 5-way", labels_5, donor_5, eval_5, is_binary=False)
    res_5 = evaluate_micro_jev_task(model_5, tok_5, task_5, batch_size=5)
    assert res_5["auroc"] == 1.0
    assert res_5["raw_acc"] == 0.2
    assert res_5["cal_acc"] == 1.0
    assert res_5["cal_brier"] < res_5["raw_brier"]
    # Expected donor mean per class = bias + signal/5 = [0.4, 0.4, 0.4, 0.4, 6.4]
    assert np.allclose(res_5["donor_bias"], [0.4, 0.4, 0.4, 0.4, 6.4], atol=1e-4)


def test_apply_micro_jev_pruning_and_restore() -> None:
    torch.manual_seed(7)
    m = _TinyModel(n_layers=3, d=8, d_ff=16)
    snap_down = snapshot_mlp_down_weights(m)
    snap_attn = {i: m.model.layers[i].self_attn.o_proj.weight.detach().clone() for i in range(3)}

    # bare_0pct on layers [1, 2]
    masks_0 = apply_micro_jev_pruning(m, profile=None, keep_ratio=0.0, layers=[1, 2])
    assert int(masks_0[1].sum()) == 0 and int(masks_0[2].sum()) == 0
    assert torch.all(m.model.layers[1].mlp.down_proj.weight == 0.0)
    assert torch.all(m.model.layers[2].mlp.down_proj.weight == 0.0)
    assert torch.max(torch.abs(m.model.layers[0].mlp.down_proj.weight - snap_down[0])).item() == 0.0
    for i in range(3):
        assert torch.max(torch.abs(m.model.layers[i].self_attn.o_proj.weight - snap_attn[i])).item() == 0.0

    restore_mlp_down_weights(m, snap_down)
    for i in range(3):
        assert torch.max(torch.abs(m.model.layers[i].mlp.down_proj.weight - snap_down[i])).item() == 0.0

    # keep_ratio = 0.5
    prof = {i: np.arange(16, dtype=np.float32) for i in range(3)}
    masks_half = apply_micro_jev_pruning(m, profile=prof, keep_ratio=0.5, layers=[0, 1, 2])
    assert all(int(masks_half[i].sum()) == 8 for i in range(3))

    # keep_ratio = 1.0 (no-op)
    restore_mlp_down_weights(m, snap_down)
    masks_full = apply_micro_jev_pruning(m, profile=None, keep_ratio=1.0, layers=[0, 1, 2])
    assert all(int(masks_full[i].sum()) == 16 for i in range(3))
    for i in range(3):
        assert torch.max(torch.abs(m.model.layers[i].mlp.down_proj.weight - snap_down[i])).item() == 0.0
        assert torch.max(torch.abs(m.model.layers[i].self_attn.o_proj.weight - snap_attn[i])).item() == 0.0
