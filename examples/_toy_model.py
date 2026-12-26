"""Lightweight self-contained toy CausalLM + Tokenizer for instant CPU `--toy` runs."""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from rcore.env import load_model_and_tokenizer


class ToyTokenizer:
    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id, self.eos_token_id = 0, 1
        self.pad_token, self.eos_token = "<pad>", "<eos>"
        self._w2i: Dict[str, int] = {"<pad>": 0, "<eos>": 1, "\n": 2, "<|im_end|>": 3}
        self._i2w: Dict[int, str] = {v: k for k, v in self._w2i.items()}
        self.all_special_ids = [0, 1, 3]
        self.chat_template = None

    def _tid(self, w: str) -> int:
        if w not in self._w2i:
            h = int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=8).digest(), "little")
            idx = 4 + (h % (self.vocab_size - 4))
            self._w2i[w] = idx
            self._i2w.setdefault(idx, w)
        return self._w2i[w]

    def encode(self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None) -> Any:
        toks = [2] if text == "\n" else ([self._tid(w) for w in text.strip().split()] or [4])
        if add_special_tokens:
            toks = [1] + toks
        return torch.tensor([toks], dtype=torch.long) if return_tensors == "pt" else toks

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        if list(ids) == [2]:
            return "\n"
        return " ".join(self._i2w.get(int(t), f"t{t}") for t in ids if not (skip_special_tokens and t in (0, 1, 3)))


class _Attn(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        t = x.shape[1]
        s = (self.q_proj(x) @ self.k_proj(x).transpose(-1, -2)) / np.sqrt(x.shape[-1])
        s = s.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1), -1e9)
        return self.o_proj(torch.softmax(s, dim=-1) @ self.v_proj(x))


class _MLP(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _Block(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.self_attn, self.mlp = _Attn(d), _MLP(d, d_ff)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return x + self.self_attn(x, attention_mask=attention_mask) + self.mlp(x)


class ToyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 128, n_layers: int = 6, d: int = 16, d_ff: int = 32) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab_size, d)
        self.model.layers = nn.ModuleList([_Block(d, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.config = type("Cfg", (), {
            "_name_or_path": "toy-blb-6L", "hidden_size": d, "intermediate_size": d_ff,
            "num_attention_heads": 2, "num_key_value_heads": 2, "vocab_size": vocab_size,
        })()

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> Any:
        x = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            x = layer(x, attention_mask=attention_mask)
        return type("Out", (), {"logits": self.lm_head(x)})()

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 6, **kwargs: Any) -> torch.Tensor:
        cur = input_ids
        for _ in range(max_new_tokens):
            nxt = torch.argmax(self.forward(cur).logits[:, -1, :], dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=-1)
        return cur


def load_demo_model(model_id: str, *, toy: bool, dtype: str = "float32", device: str = "auto") -> Tuple[Any, Any]:
    """Load either the instant zero-download ToyCausalLM (`--toy`) or a real HuggingFace model."""
    if toy:
        torch.manual_seed(0)
        return ToyCausalLM().eval(), ToyTokenizer()
    return load_model_and_tokenizer(model_id, dtype=dtype, device=device)
