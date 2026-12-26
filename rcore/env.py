"""Environment configuration and model loading utilities (CUDA/ROCm/MPS/CPU, storage-aware)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Tuple

_DEFAULT_LOCAL_STORAGE = Path("/mnt/storage/tadej/reasoning-core-cache")


def resolve_cache_root() -> Path:
    """Resolve cache root from RCORE_CACHE_ROOT, local storage if writable, or ~/.cache."""
    env_root = os.environ.get("RCORE_CACHE_ROOT")
    if env_root:
        return Path(env_root).expanduser()
    if _DEFAULT_LOCAL_STORAGE.exists() or (
        _DEFAULT_LOCAL_STORAGE.parent.exists()
        and os.access(_DEFAULT_LOCAL_STORAGE.parent, os.W_OK)
    ):
        return _DEFAULT_LOCAL_STORAGE
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
    return xdg_cache / "reasoning-core"


def resolve_hf_home(cache_root: Path | None = None) -> Path:
    """Resolve HF_HOME, respecting an explicit HF_HOME environment variable."""
    env_hf = os.environ.get("HF_HOME")
    if env_hf:
        return Path(env_hf).expanduser()
    root = cache_root if cache_root is not None else resolve_cache_root()
    return root / "hf"


CACHE_ROOT = resolve_cache_root()
HF_HOME = resolve_hf_home(CACHE_ROOT)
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
    """Configure compute environment (CUDA, ROCm, Apple MPS, or CPU) and cache directories."""
    req = os.environ.get("RCORE_DEVICE", device).lower()
    if req == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["ROCR_VISIBLE_DEVICES"] = ""
        os.environ["HIP_VISIBLE_DEVICES"] = ""
    elif sys.platform.startswith("linux") and Path("/dev/kfd").exists():
        # ROCm consumer GPUs (e.g. RX 6800 XT / gfx1030) require gfx override unless set.
        os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")

    hf_home = resolve_hf_home()
    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    hf_home.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    import torch

    torch.set_num_threads(int(num_threads))
    mps_available = bool(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    )
    if req == "cpu":
        return "cpu"
    if req.startswith("cuda") and torch.cuda.is_available():
        return req
    if req == "mps" and mps_available:
        return "mps"
    if req == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if mps_available:
            return "mps"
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
