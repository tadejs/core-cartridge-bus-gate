"""Environment configuration and model loading utilities (GPU/ROCm + CPU-safe, storage-aware)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Tuple

CACHE_ROOT = Path("/mnt/storage/tadej/reasoning-core-cache")
HF_HOME = CACHE_ROOT / "hf"
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = WORKSPACE_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def get_model_device(model: Any) -> Any:
    """Return the torch.device hosting `model` (safely handles forward-only wrappers)."""
    import torch

    inner = getattr(model, "_model", model)
    try:
        return next(inner.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def configure_cpu_env(num_threads: int = 12, *, device: str = "auto") -> str:
    """Configure compute environment (uses ROCm/CUDA GPU when available unless RCORE_DEVICE=cpu)."""
    req = os.environ.get("RCORE_DEVICE", device).lower()
    if req == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["ROCR_VISIBLE_DEVICES"] = ""
        os.environ["HIP_VISIBLE_DEVICES"] = ""
    else:
        os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

    os.environ["HF_HOME"] = str(HF_HOME)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    HF_HOME.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    import torch

    torch.set_num_threads(int(num_threads))
    if req == "cpu":
        return "cpu"
    if req.startswith("cuda") and torch.cuda.is_available():
        return req
    if req == "auto" and torch.cuda.is_available():
        return "cuda:0"
    return "cpu"


def load_model_and_tokenizer(
    model_id: str,
    *,
    dtype: str = "float32",
    num_threads: int = 12,
    device: str = "auto",
) -> Tuple[Any, Any]:
    """Load a HuggingFace CausalLM on GPU (when available) or CPU with deterministic eval settings."""
    target_device = configure_cpu_env(num_threads=num_threads, device=device)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }[dtype.lower()]

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch_dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.to(target_device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def get_transformer_layers(model: Any) -> Any:
    """Return the ModuleList of transformer blocks for Llama/Qwen/SmolLM-style CausalLMs."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(f"Unsupported model architecture: {type(model).__name__}")


def get_model_dims(model: Any) -> dict:
    """Return standard architecture dimensions."""
    layers = get_transformer_layers(model)
    cfg = model.config
    return {
        "num_layers": len(layers),
        "hidden_size": int(cfg.hidden_size),
        "intermediate_size": int(cfg.intermediate_size),
        "num_attention_heads": int(cfg.num_attention_heads),
        "num_key_value_heads": int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)),
        "vocab_size": int(cfg.vocab_size),
        "n_params": sum(p.numel() for p in model.parameters()),
    }
