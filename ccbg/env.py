"""Environment configuration and model loading utilities (CUDA/ROCm/MPS/TPU-XLA/CPU, storage-aware)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

_DEFAULT_LOCAL_STORAGE = Path("/mnt/storage/tadej/reasoning-core-cache")
_DRM_ROOT = Path("/sys/class/drm")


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


def is_xla_device(dev: Any) -> bool:
    """Return True if `dev` names a PyTorch/XLA device (e.g. 'xla', 'xla:0', torch.device('xla:0'))."""
    return dev is not None and str(dev).strip().lower().startswith("xla")


def get_xla_device() -> Any:
    """Return the active PyTorch/XLA torch.device (supports torch_xla >=2.5 and legacy xla_model)."""
    import torch_xla

    dev_fn = getattr(torch_xla, "device", None)
    if callable(dev_fn):
        return dev_fn()
    import torch_xla.core.xla_model as xm

    return xm.xla_device()


def _try_get_xla_device() -> Any | None:
    """Return the active torch_xla device if torch_xla is installed and initialized for TPU/XLA."""
    try:
        dev = get_xla_device()
        return dev if is_xla_device(dev) else None
    except Exception:
        return None


def is_xla_available() -> bool:
    """Return True if torch_xla is installed and exposes an active TPU/XLA device."""
    import importlib.util

    if importlib.util.find_spec("torch_xla") is None:
        return False
    return _try_get_xla_device() is not None


def xla_mark_step(device: Any = None) -> None:
    """Flush pending PyTorch/XLA graph; safe no-op on CPU/CUDA/ROCm/MPS or without torch_xla."""
    if device is not None and not is_xla_device(device):
        return
    if "torch_xla" not in sys.modules:
        return
    try:
        import torch_xla

        sync_fn = getattr(torch_xla, "sync", None)
        if callable(sync_fn):
            sync_fn()
            return
    except Exception:
        pass
    try:
        import torch_xla.core.xla_model as xm

        xm.mark_step()
    except Exception:
        pass


def safe_kl_div(log_q: Any, p: Any, *, reduction: str = "batchmean") -> Any:
    """Autograd-safe forward KL(p || q) using primitive ops (avoids XLA aten::kl_div fallback).

    Matches `F.kl_div(log_q, p, reduction=reduction)` for probability tensor `p >= 0`.
    """
    import torch

    p_f = p.to(dtype=log_q.dtype, device=log_q.device)
    log_p = torch.log(p_f.clamp_min(1e-30))
    term = torch.where(p_f > 0, p_f * (log_p - log_q), torch.zeros_like(log_q))
    total = term.sum()
    if reduction == "sum":
        return total
    if reduction == "batchmean":
        denom = max(1, int(log_q.shape[0])) if log_q.ndim >= 2 else 1
        return total / denom
    if reduction == "mean":
        return term.mean()
    raise ValueError(f"Unsupported reduction={reduction!r}")


def get_model_device(model: Any) -> Any:
    """Return the embedding/input torch.device hosting `model` (safe for wrappers & device_map sharding)."""
    import torch

    inner = getattr(model, "_model", model)
    get_emb = getattr(inner, "get_input_embeddings", None)
    if callable(get_emb):
        try:
            emb = get_emb()
            if emb is not None and hasattr(emb, "weight"):
                return emb.weight.device
        except Exception:
            pass
    try:
        return next(inner.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def detect_display_pci_buses(drm_root: Path | None = None) -> Set[int]:
    """Detect PCI bus IDs (int) of GPUs with an actively connected display connector on Linux."""
    root = _DRM_ROOT if drm_root is None else drm_root
    buses: Set[int] = set()
    if not sys.platform.startswith("linux") or not root.exists():
        return buses
    try:
        status_files = sorted(root.glob("card*-*/status"))
    except OSError:
        return buses
    for st_path in status_files:
        try:
            status = st_path.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if status != "connected":
            continue
        card_name = st_path.parent.name.split("-", 1)[0]
        dev_link = root / card_name / "device"
        try:
            pci_slot = dev_link.resolve().name  # e.g. "0000:06:00.0"
        except OSError:
            continue
        parts = pci_slot.split(":")
        if len(parts) >= 3:
            try:
                buses.add(int(parts[1], 16))
            except ValueError:
                continue
    return buses


def _parse_cuda_index(device: str | int) -> int | None:
    if isinstance(device, int):
        return device if device >= 0 else None
    s = str(device).strip().lower()
    if s == "cuda":
        return 0
    if s.startswith("cuda:"):
        try:
            idx = int(s.split(":", 1)[1])
            return idx if idx >= 0 else None
        except ValueError:
            return None
    return None


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return float(default)
    return float(raw.strip())


def inspect_gpu_devices(*, drm_root: Path | None = None) -> List[Dict[str, Any]]:
    """Inspect visible CUDA/ROCm GPUs, their free/total VRAM, and whether each drives a display."""
    import torch

    if not torch.cuda.is_available():
        return []
    display_buses = detect_display_pci_buses(drm_root=drm_root)
    infos: List[Dict[str, Any]] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        pci_bus_id = getattr(props, "pci_bus_id", None)
        is_display = bool(pci_bus_id is not None and int(pci_bus_id) in display_buses)
        free_b, total_b = torch.cuda.mem_get_info(idx)
        infos.append({
            "index": idx,
            "name": str(props.name),
            "pci_bus_id": int(pci_bus_id) if pci_bus_id is not None else None,
            "is_display_gpu": is_display,
            "free_bytes": int(free_b),
            "total_bytes": int(total_b),
            "free_gb": round(free_b / 1e9, 3),
            "total_gb": round(total_b / 1e9, 3),
        })
    return infos


def enforce_gpu_memory_guardrail(
    device: str | int = 0,
    *,
    min_free_gb: float = 1.5,
    display_reserve_gb: float | None = None,
    headless_reserve_gb: float | None = None,
    allow_display_gpu: bool | None = None,
    drm_root: Path | None = None,
) -> Dict[str, Any]:
    """Pre-flight desktop-GPU & VRAM safety guardrail plus per-process allocator cap.

    Prevents accidentally exhausting VRAM on a display-driving GPU (which can crash the
    desktop compositor or wedge the amdgpu driver) or pushing any GPU to 99% VRAM.

    Env vars:
      - RCORE_DISPLAY_RESERVE_GB  (default 3.0): VRAM kept free on display-driving GPUs
      - RCORE_HEADLESS_RESERVE_GB (default 1.5): VRAM kept free on headless compute GPUs
      - RCORE_ALLOW_DISPLAY_GPU   ("0" forbid, "1" allow with reserve; unset = allow only if no headless GPU exists)
      - RCORE_MAX_VRAM_FRAC       (optional float override for hard allocator fraction cap)
      - RCORE_DISABLE_GPU_GUARDRAIL ("1" escape hatch to disable checks)
    """
    if os.environ.get("RCORE_DISABLE_GPU_GUARDRAIL", "").strip() == "1":
        return {"enforced": False, "reason": "disabled_by_env"}

    dev_idx = _parse_cuda_index(device)
    if dev_idx is None:
        return {"enforced": False, "reason": "non_cuda_device"}

    import torch

    if not torch.cuda.is_available():
        return {"enforced": False, "reason": "cuda_unavailable"}

    infos = inspect_gpu_devices(drm_root=drm_root)
    if dev_idx >= len(infos):
        raise RuntimeError(f"Requested cuda:{dev_idx}, but only {len(infos)} GPU(s) are visible.")

    info = infos[dev_idx]
    headless = [g for g in infos if not g["is_display_gpu"]]

    eff_allow_display = allow_display_gpu
    if eff_allow_display is None:
        env_allow = os.environ.get("RCORE_ALLOW_DISPLAY_GPU")
        if env_allow is not None and env_allow.strip() != "":
            eff_allow_display = env_allow.strip().lower() in ("1", "true", "yes")
        else:
            eff_allow_display = len(headless) == 0

    eff_disp_reserve = (
        _env_float("RCORE_DISPLAY_RESERVE_GB", 3.0)
        if display_reserve_gb is None
        else float(display_reserve_gb)
    )
    eff_head_reserve = (
        _env_float("RCORE_HEADLESS_RESERVE_GB", 1.5)
        if headless_reserve_gb is None
        else float(headless_reserve_gb)
    )

    if info["is_display_gpu"] and not eff_allow_display:
        rec = (
            f"Use headless GPU cuda:{headless[0]['index']} "
            f"(pci_bus_id={headless[0]['pci_bus_id']}, {headless[0]['free_gb']:.2f} GB free) "
            f"or set HIP_VISIBLE_DEVICES={headless[0]['index']}."
            if headless
            else "Set RCORE_ALLOW_DISPLAY_GPU=1 only if you intentionally accept display-GPU reserve risk."
        )
        raise RuntimeError(
            f"[GPU Guardrail] Refusing to allocate on display GPU cuda:{dev_idx} "
            f"(pci_bus_id={info['pci_bus_id']}, {info['free_gb']:.2f}/{info['total_gb']:.2f} GB free). {rec}"
        )

    reserve_gb = eff_disp_reserve if info["is_display_gpu"] else eff_head_reserve
    usable_gb = info["free_gb"] - reserve_gb
    if usable_gb < float(min_free_gb):
        kind = "display" if info["is_display_gpu"] else "headless"
        raise RuntimeError(
            f"[GPU Guardrail] Insufficient safe VRAM on {kind} GPU cuda:{dev_idx} "
            f"(pci_bus_id={info['pci_bus_id']}): free={info['free_gb']:.2f} GB, "
            f"reserve={reserve_gb:.2f} GB, usable={usable_gb:.2f} GB < min_free_gb={min_free_gb:.2f} GB. "
            f"Aborting before allocation to avoid OOM / desktop crash."
        )

    max_cap = 0.78 if info["is_display_gpu"] else 0.90
    if os.environ.get("RCORE_MAX_VRAM_FRAC", "").strip():
        max_cap = _env_float("RCORE_MAX_VRAM_FRAC", max_cap)
    raw_frac = (info["free_bytes"] - reserve_gb * 1e9) / max(1, info["total_bytes"])
    frac = max(0.05, min(max_cap, raw_frac))

    cap_applied = False
    cap_error = None
    try:
        torch.cuda.set_per_process_memory_fraction(float(frac), device=dev_idx)
        cap_applied = True
    except Exception as exc:
        cap_error = f"{type(exc).__name__}: {exc}"

    return {
        "enforced": True,
        "device_index": dev_idx,
        "pci_bus_id": info["pci_bus_id"],
        "is_display_gpu": info["is_display_gpu"],
        "free_gb": info["free_gb"],
        "total_gb": info["total_gb"],
        "reserve_gb": round(reserve_gb, 3),
        "usable_gb": round(usable_gb, 3),
        "vram_fraction_cap": round(float(frac), 4),
        "cap_applied": cap_applied,
        "cap_error": cap_error,
    }


def _build_safe_max_memory(
    *,
    display_reserve_gb: float | None = None,
    headless_reserve_gb: float | None = None,
) -> Tuple[Dict[int, str], List[int]]:
    """Build accelerate max_memory dict respecting display and headless VRAM reserves."""
    eff_disp_reserve = (
        _env_float("RCORE_DISPLAY_RESERVE_GB", 3.0)
        if display_reserve_gb is None
        else float(display_reserve_gb)
    )
    eff_head_reserve = (
        _env_float("RCORE_HEADLESS_RESERVE_GB", 1.5)
        if headless_reserve_gb is None
        else float(headless_reserve_gb)
    )
    max_memory: Dict[int, str] = {}
    eligible: List[int] = []
    for info in inspect_gpu_devices():
        res_gb = eff_disp_reserve if info["is_display_gpu"] else eff_head_reserve
        usable_gb = info["free_gb"] - res_gb
        if usable_gb < 1.0:
            max_memory[info["index"]] = "0MiB"
        else:
            max_memory[info["index"]] = f"{int(usable_gb * 1024)}MiB"
            eligible.append(info["index"])
    return max_memory, eligible


def configure_cpu_env(num_threads: int = 12, *, device: str = "auto") -> str:
    """Configure compute environment (CUDA, ROCm, Apple MPS, TPU/XLA, or CPU) and cache directories."""
    req = os.environ.get("RCORE_DEVICE", device).lower()
    if req == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["ROCR_VISIBLE_DEVICES"] = ""
        os.environ["HIP_VISIBLE_DEVICES"] = ""
    elif req.startswith("xla") or req == "tpu":
        os.environ.setdefault("PJRT_DEVICE", "TPU")
    elif sys.platform.startswith("linux") and Path("/dev/kfd").exists():
        # ROCm consumer GPUs (e.g. RX 6800 XT / gfx1030) require gfx override unless set.
        os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "10.3.0")
        os.environ.setdefault("PYTORCH_HIP_ALLOC_CONF", "expandable_segments:True")
    else:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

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
    if req.startswith("xla") or req == "tpu":
        if is_xla_available():
            return "xla"
        raise RuntimeError(
            f"Requested RCORE_DEVICE={req!r}, but torch_xla / XLA device is not available."
        )
    if req.startswith("cuda") and torch.cuda.is_available():
        return req
    if req == "mps" and mps_available:
        return "mps"
    if req == "auto":
        if torch.cuda.is_available():
            infos = inspect_gpu_devices()
            headless = [g for g in infos if not g["is_display_gpu"]]
            pool = headless if headless else infos
            if pool:
                best = max(pool, key=lambda g: g["free_bytes"])
                return f"cuda:{best['index']}"
            return "cuda:0"
        if is_xla_available():
            return "xla"
        if mps_available:
            return "mps"
    return "cpu"


def load_model_and_tokenizer(
    model_id: str,
    *,
    dtype: str = "float32",
    num_threads: int = 12,
    device: str = "auto",
    device_map: str | dict | None = None,
    attn_implementation: str = "eager",
) -> Tuple[Any, Any]:
    """Load a HuggingFace CausalLM on GPU(s) (when available) or CPU with deterministic eval settings.

    When `device_map="auto"` is passed, or when `device="auto"` on a multi-GPU CUDA/ROCm host,
    shards weights across visible GPUs via `accelerate` (`device_map="auto"`).
    """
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

    use_device_map = device_map
    if use_device_map == "auto" and torch.cuda.is_available():
        max_memory, eligible_idxs = _build_safe_max_memory()
        if not eligible_idxs:
            raise RuntimeError(
                f"[GPU Guardrail] No GPU has enough safe free VRAM for device_map='auto': {max_memory}"
            )
        for idx in eligible_idxs:
            enforce_gpu_memory_guardrail(idx, min_free_gb=1.0, allow_display_gpu=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            attn_implementation=str(attn_implementation),
            device_map=use_device_map,
            max_memory=max_memory,
        )
    elif use_device_map is not None and target_device != "xla":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            attn_implementation=str(attn_implementation),
            device_map=use_device_map,
        )
    else:
        if target_device.startswith("cuda"):
            g_info = enforce_gpu_memory_guardrail(target_device, min_free_gb=1.0)
            if g_info.get("enforced"):
                print(
                    f"[GPU Guardrail] {target_device} (pci={g_info['pci_bus_id']}, "
                    f"display={g_info['is_display_gpu']}): free={g_info['free_gb']:.2f}GB, "
                    f"reserve={g_info['reserve_gb']:.2f}GB, cap={g_info['vram_fraction_cap']:.3f} "
                    f"(applied={g_info['cap_applied']})",
                    flush=True,
                )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            attn_implementation=str(attn_implementation),
        )
        if target_device == "xla":
            xla_dev = _try_get_xla_device()
            if xla_dev is None:
                raise RuntimeError("target_device='xla' but torch_xla device is unavailable.")
            model.to(xla_dev)
        else:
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
