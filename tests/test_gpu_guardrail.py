"""Unit tests for desktop-GPU & VRAM safety guardrails in rcore.env."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import rcore.env as env


def _make_fake_drm(tmp_path: Path, connected_cards: dict[str, tuple[str, str]]) -> Path:
    """Create mock /sys/class/drm tree: card_name -> (pci_slot, connector_status)."""
    drm = tmp_path / "drm"
    drm.mkdir()
    pci_root = tmp_path / "pci"
    pci_root.mkdir()
    for card, (pci_slot, status) in connected_cards.items():
        slot_dir = pci_root / pci_slot
        slot_dir.mkdir(exist_ok=True)
        card_dir = drm / card
        card_dir.mkdir()
        (card_dir / "device").symlink_to(slot_dir)
        conn_dir = drm / f"{card}-HDMI-A-1"
        conn_dir.mkdir()
        (conn_dir / "status").write_text(status + "\n", encoding="utf-8")
    return drm


def _mock_cuda(monkeypatch: pytest.MonkeyPatch, gpus: list[dict], recorded_caps: list[tuple[float, int]]) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(gpus))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda i: SimpleNamespace(name=gpus[i]["name"], pci_bus_id=gpus[i]["pci_bus_id"]),
    )
    monkeypatch.setattr(
        torch.cuda,
        "mem_get_info",
        lambda i: (gpus[i]["free_bytes"], gpus[i]["total_bytes"]),
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda frac, device=None: recorded_caps.append((float(frac), int(device))),
    )


def test_detect_display_pci_buses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env.sys, "platform", "linux")
    drm = _make_fake_drm(
        tmp_path,
        {
            "card1": ("0000:06:00.0", "connected"),
            "card2": ("0000:2d:00.0", "disconnected"),
        },
    )
    buses = env.detect_display_pci_buses(drm_root=drm)
    assert buses == {0x06}


def test_guardrail_refuses_display_gpu_when_headless_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RCORE_ALLOW_DISPLAY_GPU", raising=False)
    monkeypatch.delenv("RCORE_DISABLE_GPU_GUARDRAIL", raising=False)
    monkeypatch.setattr(env.sys, "platform", "linux")
    drm = _make_fake_drm(
        tmp_path,
        {
            "card1": ("0000:06:00.0", "connected"),
            "card2": ("0000:2d:00.0", "disconnected"),
        },
    )
    caps: list[tuple[float, int]] = []
    _mock_cuda(
        monkeypatch,
        [
            {"name": "RX 6800 XT", "pci_bus_id": 6, "free_bytes": int(12e9), "total_bytes": int(17.16e9)},
            {"name": "RX 6800 XT", "pci_bus_id": 45, "free_bytes": int(17.14e9), "total_bytes": int(17.16e9)},
        ],
        caps,
    )
    with pytest.raises(RuntimeError, match="display GPU cuda:0"):
        env.enforce_gpu_memory_guardrail(0, min_free_gb=1.0, drm_root=drm)
    assert caps == []


def test_guardrail_refuses_insufficient_free_vram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RCORE_ALLOW_DISPLAY_GPU", "1")
    monkeypatch.delenv("RCORE_DISABLE_GPU_GUARDRAIL", raising=False)
    monkeypatch.setattr(env.sys, "platform", "linux")
    drm = _make_fake_drm(tmp_path, {"card1": ("0000:06:00.0", "connected")})
    caps: list[tuple[float, int]] = []
    # Simulate desktop GPU 0 with llama-server holding ~14.7 GB -> 0.54 GB free
    _mock_cuda(
        monkeypatch,
        [{"name": "RX 6800 XT", "pci_bus_id": 6, "free_bytes": int(0.54e9), "total_bytes": int(17.16e9)}],
        caps,
    )
    with pytest.raises(RuntimeError, match="Insufficient safe VRAM"):
        env.enforce_gpu_memory_guardrail(0, min_free_gb=1.0, drm_root=drm)
    assert caps == []


def test_guardrail_caps_headless_and_display_reserves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RCORE_DISABLE_GPU_GUARDRAIL", raising=False)
    monkeypatch.delenv("RCORE_MAX_VRAM_FRAC", raising=False)
    monkeypatch.setenv("RCORE_ALLOW_DISPLAY_GPU", "1")
    monkeypatch.setattr(env.sys, "platform", "linux")
    drm = _make_fake_drm(
        tmp_path,
        {
            "card1": ("0000:06:00.0", "connected"),
            "card2": ("0000:2d:00.0", "disconnected"),
        },
    )
    caps: list[tuple[float, int]] = []
    _mock_cuda(
        monkeypatch,
        [
            {"name": "RX 6800 XT", "pci_bus_id": 6, "free_bytes": int(16.0e9), "total_bytes": int(17.16e9)},
            {"name": "RX 6800 XT", "pci_bus_id": 45, "free_bytes": int(17.14e9), "total_bytes": int(17.16e9)},
        ],
        caps,
    )
    res_disp = env.enforce_gpu_memory_guardrail(0, min_free_gb=1.0, drm_root=drm)
    assert res_disp["is_display_gpu"] is True
    assert res_disp["reserve_gb"] == 3.0
    assert res_disp["vram_fraction_cap"] == pytest.approx(min(0.78, (16.0 - 3.0) / 17.16), abs=1e-3)
    assert res_disp["cap_applied"] is True

    res_head = env.enforce_gpu_memory_guardrail(1, min_free_gb=1.0, drm_root=drm)
    assert res_head["is_display_gpu"] is False
    assert res_head["reserve_gb"] == 1.5
    assert res_head["vram_fraction_cap"] == pytest.approx(min(0.90, (17.14 - 1.5) / 17.16), abs=1e-3)
    assert res_head["cap_applied"] is True
    assert len(caps) == 2


def test_configure_cpu_env_auto_prefers_headless_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("RCORE_DEVICE", raising=False)
    monkeypatch.setattr(env.sys, "platform", "linux")
    drm = _make_fake_drm(
        tmp_path,
        {
            "card1": ("0000:06:00.0", "connected"),
            "card2": ("0000:2d:00.0", "disconnected"),
        },
    )
    monkeypatch.setattr(env, "_DRM_ROOT", drm)
    _mock_cuda(
        monkeypatch,
        [
            {"name": "RX 6800 XT", "pci_bus_id": 6, "free_bytes": int(16.0e9), "total_bytes": int(17.16e9)},
            {"name": "RX 6800 XT", "pci_bus_id": 45, "free_bytes": int(10.0e9), "total_bytes": int(17.16e9)},
        ],
        [],
    )
    assert env.configure_cpu_env(num_threads=2, device="auto") == "cuda:1"
