#!/usr/bin/env python3
"""Minimal hello-world smoke test for GCP GPU/TPU/CPU runs."""

from __future__ import annotations

import datetime as dt
import json
import os
import platform
import socket
import sys
from pathlib import Path


def detect_hardware() -> dict:
    info: dict = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }

    # Try PyTorch / CUDA
    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_device_count"] = torch.cuda.device_count()
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
            x = torch.randn(1024, 1024, device="cuda")
            info["cuda_matmul_checksum"] = float((x @ x).sum().item())
    except ImportError:
        info["torch_version"] = None

    # Try JAX / TPU
    try:
        import jax

        info["jax_version"] = jax.__version__
        info["jax_devices"] = [str(d) for d in jax.devices()]
        info["jax_default_backend"] = jax.default_backend()
        x = jax.numpy.ones((512, 512))
        info["jax_matmul_checksum"] = float((x @ x).sum().block_until_ready())
    except ImportError:
        info["jax_version"] = None

    # Check TPU env / device nodes directly even without JAX installed
    info["tpu_accel_devices"] = sorted(
        str(p) for p in Path("/dev").glob("accel*")
    ) + sorted(str(p) for p in Path("/dev").glob("vfio/*"))
    return info


def main() -> None:
    print("=== GCP Hello World Experiment ===", flush=True)
    info = detect_hardware()
    print(json.dumps(info, indent=2), flush=True)

    out_dir = Path(os.environ.get("GCP_OUTPUT_DIR", "results"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "hello_world.json"
    out_file.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote result to {out_file}", flush=True)
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()
