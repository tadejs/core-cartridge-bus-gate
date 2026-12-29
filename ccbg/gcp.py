#!/usr/bin/env python3
"""On-demand private Google Cloud spot GPU/TPU experiment launcher.

Design safeguards:
  - No public IP / no SSH ingress: GCE VMs use `--no-address` and TPU VMs use
    `--internal-ips`. Experiment packages (`code.tar.gz` + `job.json`) are staged
    in GCS and executed by a self-contained stdlib Python startup agent over
    Private Google Access (zero dependency on `gcloud`, `gsutil`, or SSH).
  - Auto-shutdown & hard wall-clock TTL: GCE VMs enforce native
    `--max-run-duration` with `--instance-termination-action=DELETE`. All VMs
    enforce an in-guest `timeout`, upload logs/results to GCS, and power off
    automatically when finished or idle. The launcher also deletes VMs in a
    `finally:` block.
  - Spend safeguards for credit-only usage: refuses to launch if worst-case
    run cost exceeds `--max-run-usd` (default $1.00) or cumulative ledger spend
    in `gs://<bucket>/spend_ledger.json` would exceed `--budget-usd` (default
    $10.00).

Examples:
    python3 -m ccbg gcp setup
    python3 -m ccbg gcp quota
    python3 -m ccbg gcp budget
    python3 -m ccbg gcp run --backend tpu --hello-world
    python3 -m ccbg gcp run --backend cpu --hello-world --max-runtime-minutes 10
    python3 -m ccbg gcp list
    python3 -m ccbg gcp logs <run_id>
    python3 -m ccbg gcp pull <run_id>
    python3 -m ccbg gcp clean
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROJECT = os.environ.get("RC_GCP_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT") or ""
DEFAULT_REGION = os.environ.get("RC_GCP_REGION") or "europe-west4"
DEFAULT_ZONES = ("europe-west4-b", "europe-west4-a", "europe-west4-c")
DEFAULT_BUCKET = os.environ.get("RC_GCS_BUCKET") or (f"rc-exp-{DEFAULT_PROJECT}" if DEFAULT_PROJECT else "")
DEFAULT_LOCAL_OUT = REPO_ROOT / "reports" / "gcp_runs"
DEFAULT_TPU_TYPE = "v5litepod-1"
DEFAULT_TPU_VERSION = "v2-tpuv5-litepod"
DEFAULT_CPU_IMAGE_FAMILY = "ubuntu-2204-lts"
DEFAULT_CPU_IMAGE_PROJECT = "ubuntu-os-cloud"
DEFAULT_DLVM_FAMILY = "common-cu124-ubuntu-2204-py310"
DEFAULT_DLVM_PROJECT = "deeplearning-platform-release"

DEFAULT_MAX_RUNTIME_MINUTES = 30
DEFAULT_IDLE_SHUTDOWN_SECONDS = 120
DEFAULT_MAX_RUN_USD = 1.00
DEFAULT_BUDGET_USD = 10.00
PRIVATE_VM_TAG = "rc-private-worker"

# Conservative estimated hourly rates (USD/hr) in europe-west4 for safeguard gating.
# Actual billed amounts come from GCP Billing (and draw from credits first).
EST_HOURLY_USD: dict[str, dict[str, float]] = {
    "spot": {
        "v5litepod-1": 0.65,
        "v5litepod-4": 2.60,
        "v5litepod-8": 5.20,
        "l4": 0.45,
        "t4": 0.20,
        "p100": 0.50,
        "v100": 0.85,
        "a100": 1.30,
        "e2-standard-2": 0.03,
        "n2-standard-4": 0.06,
    },
    "on_demand": {
        "v5litepod-1": 1.35,
        "v5litepod-4": 5.40,
        "v5litepod-8": 10.80,
        "l4": 0.90,
        "t4": 0.45,
        "p100": 1.60,
        "v100": 2.65,
        "a100": 3.90,
        "e2-standard-2": 0.08,
        "n2-standard-4": 0.22,
    },
}

GPU_PRESETS: dict[str, dict[str, str]] = {
    "l4": {"machine_type": "g2-standard-4", "accelerator": "type=nvidia-l4,count=1"},
    "t4": {"machine_type": "n1-standard-4", "accelerator": "type=nvidia-tesla-t4,count=1"},
    "p100": {"machine_type": "n1-standard-4", "accelerator": "type=nvidia-tesla-p100,count=1"},
    "v100": {"machine_type": "n1-standard-8", "accelerator": "type=nvidia-tesla-v100,count=1"},
    "a100": {"machine_type": "a2-highgpu-1g", "accelerator": "type=nvidia-tesla-a100,count=1"},
}

CODE_INCLUDE_DIRS = ("ccbg", "scripts")
CODE_INCLUDE_FILES = ("pyproject.toml",)
EXCLUDED_DIR_NAMES = frozenset({
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".git",
    ".venv",
    ".venv-rocm",
    ".codegraph",
    "node_modules",
})
EXCLUDED_SUFFIXES = (".pyc", ".pyo", ".so")

CAPACITY_ERROR_MARKERS = (
    "ZONE_RESOURCE_POOL_EXHAUSTED",
    "RESOURCE_EXHAUSTED",
    "out of capacity",
    "does not have enough resources",
    "stockout",
    "unavailable",
    "capacity",
)


def _utc_stamp() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d-%H%M%S")


def _slugify(text: str, max_len: int = 24) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:max_len].strip("-") or "exp"


def _run(
    cmd: list[str],
    *,
    check: bool = True,
    capture: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        capture_output=capture,
        timeout=timeout,
    )


def _estimate_hourly_usd(
    backend: str,
    spot: bool,
    *,
    tpu_type: str | None = None,
    gpu_preset: str | None = None,
    machine_type: str | None = None,
) -> float:
    table = EST_HOURLY_USD["spot" if spot else "on_demand"]
    if backend == "tpu":
        key = tpu_type or DEFAULT_TPU_TYPE
        return table.get(key, 1.50 if spot else 3.00)
    if backend == "gpu":
        key = gpu_preset or "l4"
        return table.get(key, 1.00 if spot else 2.50)
    key = machine_type or "e2-standard-2"
    return table.get(key, 0.08 if spot else 0.25)


def _gcs_read_text(uri: str) -> str | None:
    res = _run(["gcloud", "storage", "cat", uri], check=False)
    if res.returncode != 0:
        return None
    return res.stdout


def _gcs_upload_file(local_path: Path, gcs_uri: str) -> None:
    _run(["gcloud", "storage", "cp", "--quiet", str(local_path), gcs_uri])


def _gcs_upload_bytes(data: bytes, gcs_uri: str) -> None:
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        tf.write(data)
        tmp = Path(tf.name)
    try:
        _gcs_upload_file(tmp, gcs_uri)
    finally:
        tmp.unlink(missing_ok=True)


def _ledger_uri(bucket: str) -> str:
    return f"gs://{bucket}/spend_ledger.json"


def _load_ledger(bucket: str, default_budget_usd: float) -> dict[str, Any]:
    raw = _gcs_read_text(_ledger_uri(bucket))
    if not raw:
        return {
            "budget_usd": float(default_budget_usd),
            "total_estimated_usd": 0.0,
            "runs": [],
        }
    try:
        data = json.loads(raw)
        data.setdefault("budget_usd", float(default_budget_usd))
        data.setdefault("total_estimated_usd", 0.0)
        data.setdefault("runs", [])
        return data
    except json.JSONDecodeError:
        return {
            "budget_usd": float(default_budget_usd),
            "total_estimated_usd": 0.0,
            "runs": [],
        }


def _record_ledger_entry(
    bucket: str,
    *,
    run_id: str,
    backend: str,
    spot: bool,
    resource: str,
    elapsed_seconds: float,
    hourly_usd: float,
    budget_usd: float,
    state: str,
) -> float:
    ledger = _load_ledger(bucket, budget_usd)
    est_usd = round((max(elapsed_seconds, 0.0) / 3600.0) * hourly_usd, 6)
    ledger["runs"].append({
        "run_id": run_id,
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "backend": backend,
        "spot": spot,
        "resource": resource,
        "state": state,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "hourly_usd_est": hourly_usd,
        "estimated_usd": est_usd,
    })
    ledger["total_estimated_usd"] = round(
        sum(float(r.get("estimated_usd", 0.0)) for r in ledger["runs"]), 6
    )
    ledger["budget_usd"] = float(budget_usd)
    _gcs_upload_bytes(json.dumps(ledger, indent=2).encode("utf-8"), _ledger_uri(bucket))
    return est_usd


def _ensure_bucket(project: str, region: str, bucket: str) -> None:
    uri = f"gs://{bucket}"
    res = _run(["gcloud", "storage", "buckets", "describe", uri, f"--project={project}"], check=False)
    if res.returncode == 0:
        return
    print(f"[setup] Creating GCS bucket {uri} in {region}...", flush=True)
    _run([
        "gcloud", "storage", "buckets", "create", uri,
        f"--project={project}",
        f"--location={region}",
        "--uniform-bucket-level-access",
    ])
    print(f"[setup] Created {uri}", flush=True)


def _ensure_private_google_access(project: str, region: str, subnet: str = "default") -> bool:
    res = _run([
        "gcloud", "compute", "networks", "subnets", "describe", subnet,
        f"--region={region}",
        f"--project={project}",
        "--format=value(privateIpGoogleAccess)",
    ], check=False)
    if res.returncode != 0:
        return False
    if res.stdout.strip().lower() == "true":
        return True
    print(f"[setup] Enabling Private Google Access on subnet '{subnet}' ({region})...", flush=True)
    upd = _run([
        "gcloud", "compute", "networks", "subnets", "update", subnet,
        f"--region={region}",
        f"--project={project}",
        "--enable-private-ip-google-access",
    ], check=False)
    return upd.returncode == 0


NAT_ROUTER_NAME = "rc-nat-router"
NAT_GW_NAME = "rc-nat-gw"


def _has_active_rc_workers(project: str) -> bool:
    """Return True if any rc-* Compute or TPU VMs are currently present."""
    res = _run([
        "gcloud", "compute", "instances", "list",
        f"--project={project}",
        "--filter=name~'^rc-'",
        "--format=value(name)",
    ], check=False)
    if res.returncode == 0 and (res.stdout or "").strip():
        return True
    for zone in DEFAULT_ZONES:
        res = _run([
            "gcloud", "compute", "tpus", "tpu-vm", "list",
            f"--project={project}",
            f"--zone={zone}",
            "--format=value(name.basename())",
        ], check=False)
        if res.returncode == 0:
            for name in (res.stdout or "").splitlines():
                if name.strip().startswith("rc-"):
                    return True
    return False


def _ensure_cloud_nat(
    project: str,
    region: str,
    *,
    router: str = NAT_ROUTER_NAME,
    nat: str = NAT_GW_NAME,
    network: str = "default",
) -> None:
    """Ensure outbound-only Cloud Router + Cloud NAT exist for private VMs."""
    r_chk = _run([
        "gcloud", "compute", "routers", "describe", router,
        f"--region={region}", f"--project={project}",
    ], check=False)
    if r_chk.returncode != 0:
        print(f"[nat] Creating Cloud Router {router} in {region}...", flush=True)
        _run([
            "gcloud", "compute", "routers", "create", router,
            f"--project={project}",
            f"--region={region}",
            f"--network={network}",
            "--quiet",
        ])

    n_chk = _run([
        "gcloud", "compute", "routers", "nats", "describe", nat,
        f"--router={router}", f"--region={region}", f"--project={project}",
    ], check=False)
    if n_chk.returncode != 0:
        print(f"[nat] Creating outbound-only Cloud NAT {nat} in {region}...", flush=True)
        _run([
            "gcloud", "compute", "routers", "nats", "create", nat,
            f"--project={project}",
            f"--region={region}",
            f"--router={router}",
            "--auto-allocate-nat-external-ips",
            "--nat-all-subnet-ip-ranges",
            "--quiet",
        ])
        print(f"[nat] Cloud NAT {nat} ready.", flush=True)


def _delete_cloud_nat(
    project: str,
    region: str,
    *,
    router: str = NAT_ROUTER_NAME,
    nat: str = NAT_GW_NAME,
    force: bool = False,
) -> None:
    """Delete Cloud NAT and its router when no rc-* workers remain."""
    if not force and _has_active_rc_workers(project):
        print("[nat] Other rc-* workers still active; keeping Cloud NAT up.", flush=True)
        return
    n_chk = _run([
        "gcloud", "compute", "routers", "nats", "describe", nat,
        f"--router={router}", f"--region={region}", f"--project={project}",
    ], check=False)
    if n_chk.returncode == 0:
        print(f"[nat] Deleting Cloud NAT {nat} in {region}...", flush=True)
        _run([
            "gcloud", "compute", "routers", "nats", "delete", nat,
            f"--router={router}", f"--region={region}", f"--project={project}", "--quiet",
        ], check=False)
    r_chk = _run([
        "gcloud", "compute", "routers", "describe", router,
        f"--region={region}", f"--project={project}",
    ], check=False)
    if r_chk.returncode == 0:
        print(f"[nat] Deleting Cloud Router {router} in {region}...", flush=True)
        _run([
            "gcloud", "compute", "routers", "delete", router,
            f"--region={region}", f"--project={project}", "--quiet",
        ], check=False)


def _fetch_quotas(project: str, region: str) -> dict[str, dict[str, float]]:
    proj_raw = _run([
        "gcloud", "compute", "project-info", "describe",
        f"--project={project}",
        "--format=json(quotas)",
    ])
    reg_raw = _run([
        "gcloud", "compute", "regions", "describe", region,
        f"--project={project}",
        "--format=json(quotas)",
    ])
    proj_q = {q["metric"]: q for q in json.loads(proj_raw.stdout).get("quotas", [])}
    reg_q = {q["metric"]: q for q in json.loads(reg_raw.stdout).get("quotas", [])}
    return {"project": proj_q, "region": reg_q}


def _print_quotas(project: str, region: str) -> dict[str, dict[str, float]]:
    data = _fetch_quotas(project, region)
    proj_q, reg_q = data["project"], data["region"]

    print(f"Project: {project} | Region: {region}")
    print("\nProject-level quotas:")
    for key in ("CPUS_ALL_REGIONS", "GPUS_ALL_REGIONS"):
        if key in proj_q:
            q = proj_q[key]
            print(f"  {key:<38} {q['usage']:>6.0f} / {q['limit']:>6.0f}")

    print(f"\nRegion ({region}) quotas:")
    interesting = (
        "CPUS",
        "PREEMPTIBLE_CPUS",
        "PREEMPTIBLE_NVIDIA_L4_GPUS",
        "NVIDIA_L4_GPUS",
        "PREEMPTIBLE_NVIDIA_T4_GPUS",
        "NVIDIA_T4_GPUS",
        "PREEMPTIBLE_NVIDIA_V100_GPUS",
        "NVIDIA_V100_GPUS",
        "PREEMPTIBLE_NVIDIA_A100_GPUS",
        "PREEMPTIBLE_NVIDIA_A100_80GB_GPUS",
        "PREEMPTIBLE_TPU_LITE_PODSLICE_V5",
        "TPU_LITE_PODSLICE_V5",
        "DISKS_TOTAL_GB",
        "SSD_TOTAL_GB",
    )
    for key in interesting:
        if key in reg_q:
            q = reg_q[key]
            print(f"  {key:<38} {q['usage']:>6.0f} / {q['limit']:>6.0f}")

    if proj_q.get("GPUS_ALL_REGIONS", {}).get("limit", 0) == 0:
        print(
            "\nNote: GPUS_ALL_REGIONS is 0 at the project level.\n"
            "  - Spot TPU v5e (v5litepod-1/4/8) IS available right now in europe-west4.\n"
            "  - To unlock spot GPUs (L4/T4/V100), request a quota increase for\n"
            f"    'GPUs (all regions)' at:\n"
            f"    https://console.cloud.google.com/iam-admin/quotas?project={project}"
        )
    return data


def _build_code_tarball(dest: Path) -> int:
    """Create lightweight tar.gz of ccbg/, scripts/, and pyproject.toml."""
    file_count = 0
    with tarfile.open(dest, "w:gz") as tar:
        for rel_file in CODE_INCLUDE_FILES:
            full = REPO_ROOT / rel_file
            if full.is_file():
                tar.add(full, arcname=rel_file)
                file_count += 1
        for rel_dir in CODE_INCLUDE_DIRS:
            root = REPO_ROOT / rel_dir
            if not root.is_dir():
                continue
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIR_NAMES)
                for fn in sorted(filenames):
                    if fn.endswith(EXCLUDED_SUFFIXES):
                        continue
                    fp = Path(dirpath) / fn
                    arc = fp.relative_to(REPO_ROOT)
                    tar.add(fp, arcname=str(arc))
                    file_count += 1
    return file_count


def _gcs_exists(uri: str) -> bool:
    res = _run(["gcloud", "storage", "ls", uri], check=False)
    return res.returncode == 0 and bool((res.stdout or "").strip())


def _env_cache_arch(backend: str, *, tpu_version: str | None = None, image_family: str | None = None) -> str:
    if backend == "tpu":
        return _slugify(f"tpu-{tpu_version or DEFAULT_TPU_VERSION}", max_len=32)
    if backend == "gpu":
        return _slugify(f"gpu-{image_family or DEFAULT_DLVM_FAMILY}", max_len=32)
    return _slugify(f"cpu-{image_family or DEFAULT_CPU_IMAGE_FAMILY}", max_len=32)


def _load_requirements_packages(req_path: str | None) -> list[str]:
    if not req_path:
        return []
    p = Path(req_path)
    if not p.is_file():
        raise FileNotFoundError(f"Requirements file not found: {p}")
    pkgs: list[str] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        pkgs.append(line)
    return pkgs


def _compute_env_cache_key(arch: str, packages: list[str], env_name: str | None = None) -> str:
    if env_name:
        return f"{arch}-{_slugify(env_name, max_len=32)}"
    normalized = sorted({p.strip() for p in packages if p.strip()})
    digest = hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()[:12]
    return f"{arch}-{digest}"


def _hf_model_slug(repo_id: str) -> str:
    return repo_id.strip().replace("/", "--")


def _find_cached_archive(bucket: str, prefix_no_ext: str) -> str | None:
    """Return object path (<prefix>.tar.zst or <prefix>.tar.gz) if cached in GCS."""
    for ext in (".tar.zst", ".tar.gz"):
        obj = f"{prefix_no_ext}{ext}"
        if _gcs_exists(f"gs://{bucket}/{obj}"):
            return obj
    return None


def _build_private_startup_script(
    *,
    bucket: str,
    run_id: str,
    command: str,
    include_code: bool,
    install_pkg: bool,
    pip_packages: list[str],
    output_dir: str,
    env_vars: dict[str, str],
    max_runtime_seconds: int,
    idle_shutdown_seconds: int,
    auto_poweroff: bool = True,
    env_cache_key: str | None = None,
    hf_models: list[str] | None = None,
    use_env_cache: bool = True,
    use_hf_cache: bool = True,
) -> str:
    """Generate a self-contained startup script using Python stdlib + GCS REST API.

    Works on private VMs with NO public IP over Private Google Access, with zero
    dependency on `gcloud`, `gsutil`, `requests`, or SSH.
    Supports GCS caching for Python venvs (`cache/envs/`) and HuggingFace models
    (`cache/hf/models/`).
    """
    config = {
        "bucket": bucket,
        "run_id": run_id,
        "prefix": f"runs/{run_id}",
        "command": command,
        "include_code": include_code,
        "install_pkg": install_pkg,
        "pip_packages": pip_packages,
        "output_dir": output_dir,
        "env_vars": env_vars,
        "max_runtime_seconds": max_runtime_seconds,
        "idle_shutdown_seconds": idle_shutdown_seconds,
        "auto_poweroff": auto_poweroff,
        "env_cache_key": env_cache_key,
        "hf_models": hf_models or [],
        "use_env_cache": use_env_cache,
        "use_hf_cache": use_hf_cache,
    }
    config_json = json.dumps(config)

    agent_py = textwrap.dedent(f"""\
        import datetime as dt
        import json
        import os
        import shlex
        import shutil
        import socket
        import subprocess
        import sys
        import tarfile
        import threading
        import time
        import urllib.error
        import urllib.parse
        import urllib.request
        from pathlib import Path

        CFG = json.loads({config_json!r})
        BUCKET = CFG["bucket"]
        PREFIX = CFG["prefix"]
        WORK_DIR = Path("/tmp/rc_work")
        VENV_DIR = Path("/tmp/rc_venv")
        HF_HOME = Path("/tmp/rc_hf")
        HF_HUB_DIR = HF_HOME / "hub"
        LOG_PATH = Path("/tmp/rc_run.log")
        MARKER = Path("/tmp/rc_done.marker")
        START_TS = dt.datetime.now(dt.timezone.utc).isoformat()
        START_MONO = time.monotonic()

        if MARKER.exists():
            sys.exit(0)

        def get_token():
            req = urllib.request.Request(
                "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                headers={{"Metadata-Flavor": "Google"}},
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))["access_token"]

        def gcs_exists(obj_path):
            token = get_token()
            enc = urllib.parse.quote(obj_path, safe="")
            url = f"https://storage.googleapis.com/storage/v1/b/{{BUCKET}}/o/{{enc}}"
            req = urllib.request.Request(url, headers={{"Authorization": f"Bearer {{token}}"}})
            try:
                with urllib.request.urlopen(req, timeout=15) as resp:
                    resp.read()
                return True
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return False
                raise

        def gcs_download(obj_path, local_path):
            token = get_token()
            enc = urllib.parse.quote(obj_path, safe="")
            url = f"https://storage.googleapis.com/storage/v1/b/{{BUCKET}}/o/{{enc}}?alt=media"
            req = urllib.request.Request(url, headers={{"Authorization": f"Bearer {{token}}"}})
            with urllib.request.urlopen(req, timeout=300) as resp, local_path.open("wb") as out:
                while True:
                    chunk = resp.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)

        def gcs_upload_bytes(obj_path, data, content_type="application/octet-stream"):
            token = get_token()
            enc = urllib.parse.quote(obj_path, safe="")
            url = f"https://storage.googleapis.com/upload/storage/v1/b/{{BUCKET}}/o?uploadType=media&name={{enc}}"
            req = urllib.request.Request(
                url,
                data=data,
                method="POST",
                headers={{
                    "Authorization": f"Bearer {{token}}",
                    "Content-Type": content_type,
                }},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                resp.read()

        def gcs_upload_file(obj_path, local_path, content_type="application/octet-stream"):
            token = get_token()
            enc = urllib.parse.quote(obj_path, safe="")
            url = f"https://storage.googleapis.com/upload/storage/v1/b/{{BUCKET}}/o?uploadType=media&name={{enc}}"
            size = local_path.stat().st_size
            with local_path.open("rb") as fh:
                req = urllib.request.Request(
                    url,
                    data=fh,
                    method="POST",
                    headers={{
                        "Authorization": f"Bearer {{token}}",
                        "Content-Type": content_type,
                        "Content-Length": str(size),
                    }},
                )
                with urllib.request.urlopen(req, timeout=600) as resp:
                    resp.read()

        def has_zstd():
            return shutil.which("zstd") is not None

        def extract_archive(archive_path, dest_dir):
            dest_dir.mkdir(parents=True, exist_ok=True)
            if str(archive_path).endswith(".tar.zst"):
                subprocess.run(
                    ["tar", "--use-compress-program=zstd", "-xf", str(archive_path), "-C", str(dest_dir)],
                    check=True,
                )
            else:
                subprocess.run(["tar", "-xzf", str(archive_path), "-C", str(dest_dir)], check=True)

        def pack_archive(src_parent, target_name, archive_base_no_ext):
            if has_zstd():
                out = Path(f"{{archive_base_no_ext}}.tar.zst")
                subprocess.run(
                    ["tar", "--use-compress-program=zstd -T0 -1", "-cf", str(out), "-C", str(src_parent), target_name],
                    check=True,
                )
                return out, ".tar.zst"
            out = Path(f"{{archive_base_no_ext}}.tar.gz")
            subprocess.run(["tar", "-czf", str(out), "-C", str(src_parent), target_name], check=True)
            return out, ".tar.gz"

        def find_cached_obj(prefix_no_ext):
            for ext in (".tar.zst", ".tar.gz"):
                if ext == ".tar.zst" and not has_zstd():
                    continue
                obj = f"{{prefix_no_ext}}{{ext}}"
                if gcs_exists(obj):
                    return obj
            return None

        def upload_status(state, exit_code):
            elapsed = round(time.monotonic() - START_MONO, 2)
            payload = {{
                "run_id": CFG["run_id"],
                "state": state,
                "exit_code": int(exit_code),
                "hostname": socket.gethostname(),
                "started_at": START_TS,
                "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "elapsed_seconds": elapsed,
            }}
            try:
                gcs_upload_bytes(
                    f"{{PREFIX}}/status.json",
                    (json.dumps(payload, indent=2) + "\\n").encode("utf-8"),
                    "application/json",
                )
            except Exception as exc:
                print(f"[agent] WARNING status upload failed: {{exc}}", flush=True)

        def upload_log():
            if not LOG_PATH.exists():
                return
            try:
                gcs_upload_bytes(
                    f"{{PREFIX}}/run.log",
                    LOG_PATH.read_bytes(),
                    "text/plain; charset=utf-8",
                )
            except Exception:
                pass

        stop_evt = threading.Event()
        def log_sync_loop():
            while not stop_evt.is_set():
                upload_log()
                stop_evt.wait(4.0)

        WORK_DIR.mkdir(parents=True, exist_ok=True)
        out_dir = WORK_DIR / CFG["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)

        syncer = threading.Thread(target=log_sync_loop, daemon=True)
        syncer.start()

        exit_code = 1
        try:
            with LOG_PATH.open("w", encoding="utf-8") as logf:
                def log(msg):
                    logf.write(msg + "\\n")
                    logf.flush()

                log(f"[agent] Started run_id={{CFG['run_id']}} host={{socket.gethostname()}} at {{START_TS}}")
                log(f"[agent] Private mode: no public IP; max_runtime={{CFG['max_runtime_seconds']}}s")
                upload_status("running", 0)

                if CFG["include_code"]:
                    log("[agent] Downloading code.tar.gz from GCS (Private Google Access)...")
                    tar_file = WORK_DIR / "code.tar.gz"
                    gcs_download(f"{{PREFIX}}/code.tar.gz", tar_file)
                    with tarfile.open(tar_file, "r:gz") as tar:
                        tar.extractall(WORK_DIR)
                    tar_file.unlink(missing_ok=True)
                    log("[agent] Unpacked code.tar.gz")

                env = os.environ.copy()
                env["PYTHONUNBUFFERED"] = "1"
                env["RUN_ID"] = CFG["run_id"]
                env["RC_GCS_BUCKET"] = CFG["bucket"]
                env["GCP_OUTPUT_DIR"] = CFG["output_dir"]
                env["HF_HOME"] = str(HF_HOME)
                env.update(CFG["env_vars"])

                py_bin = sys.executable
                pip_pkgs = CFG["pip_packages"]
                env_key = CFG["env_cache_key"]
                use_env_cache = bool(CFG["use_env_cache"] and env_key and pip_pkgs)

                if pip_pkgs or use_env_cache:
                    cache_hit = False
                    if use_env_cache:
                        cached_obj = find_cached_obj(f"cache/envs/{{env_key}}")
                        if cached_obj:
                            t0 = time.monotonic()
                            log(f"[cache] Env cache HIT: gs://{{BUCKET}}/{{cached_obj}}")
                            arc = Path("/tmp/rc_env_archive")
                            gcs_download(cached_obj, arc)
                            if cached_obj.endswith(".tar.zst"):
                                arc_z = Path("/tmp/rc_env_archive.tar.zst")
                                arc.rename(arc_z)
                                arc = arc_z
                            else:
                                arc_g = Path("/tmp/rc_env_archive.tar.gz")
                                arc.rename(arc_g)
                                arc = arc_g
                            if VENV_DIR.exists():
                                shutil.rmtree(VENV_DIR)
                            extract_archive(arc, VENV_DIR.parent)
                            arc.unlink(missing_ok=True)
                            py_bin = str(VENV_DIR / "bin" / "python")
                            env["PATH"] = f"{{VENV_DIR / 'bin'}}:" + env.get("PATH", "")
                            env["VIRTUAL_ENV"] = str(VENV_DIR)
                            log(f"[cache] Env unpacked in {{time.monotonic() - t0:.1f}}s")
                            cache_hit = True
                        else:
                            log(f"[cache] Env cache MISS: {{env_key}}")

                    if not cache_hit:
                        t0 = time.monotonic()
                        if use_env_cache:
                            log(f"[agent] Creating venv ({{VENV_DIR}}, --system-site-packages)...")
                            subprocess.run(
                                [sys.executable, "-m", "venv", "--system-site-packages", str(VENV_DIR)],
                                stdout=logf, stderr=subprocess.STDOUT, check=True,
                            )
                            py_bin = str(VENV_DIR / "bin" / "python")
                            env["PATH"] = f"{{VENV_DIR / 'bin'}}:" + env.get("PATH", "")
                            env["VIRTUAL_ENV"] = str(VENV_DIR)
                        log(f"[agent] Installing packages: {{pip_pkgs}}")
                        uv_bin = shutil.which("uv")
                        if not uv_bin and use_env_cache:
                            subprocess.run(
                                [py_bin, "-m", "pip", "install", "-q", "uv"],
                                env=env, stdout=logf, stderr=subprocess.STDOUT, check=False,
                            )
                            uv_bin = shutil.which("uv", path=env.get("PATH"))
                        if uv_bin:
                            subprocess.run(
                                [uv_bin, "pip", "install", "--python", py_bin, *pip_pkgs],
                                cwd=str(WORK_DIR), env=env, stdout=logf, stderr=subprocess.STDOUT, check=True,
                            )
                        else:
                            subprocess.run(
                                [py_bin, "-m", "pip", "install", "-q", *pip_pkgs],
                                cwd=str(WORK_DIR), env=env, stdout=logf, stderr=subprocess.STDOUT, check=True,
                            )
                        log(f"[agent] Installed packages in {{time.monotonic() - t0:.1f}}s")

                        if use_env_cache:
                            try:
                                t1 = time.monotonic()
                                arc, ext = pack_archive(VENV_DIR.parent, VENV_DIR.name, "/tmp/rc_env_pack")
                                dest_obj = f"cache/envs/{{env_key}}{{ext}}"
                                sz_mb = arc.stat().st_size / (1024 * 1024)
                                log(f"[cache] Uploading env archive ({{sz_mb:.1f}} MB) -> gs://{{BUCKET}}/{{dest_obj}}")
                                gcs_upload_file(dest_obj, arc)
                                arc.unlink(missing_ok=True)
                                log(f"[cache] Env cached in {{time.monotonic() - t1:.1f}}s")
                            except Exception as exc:
                                log(f"[cache] WARNING: failed to upload env cache: {{exc}}")

                if CFG["install_pkg"] and CFG["include_code"]:
                    log("[agent] Installing repo editable (--no-deps)...")
                    subprocess.run(
                        [py_bin, "-m", "pip", "install", "-q", "--no-deps", "-e", str(WORK_DIR)],
                        cwd=str(WORK_DIR), env=env, stdout=logf, stderr=subprocess.STDOUT, check=False,
                    )

                hf_models = CFG["hf_models"]
                if hf_models:
                    HF_HUB_DIR.mkdir(parents=True, exist_ok=True)
                    all_hf_hits = True
                    for repo_id in hf_models:
                        slug = repo_id.strip().replace("/", "--")
                        hub_dir_name = f"models--{{slug}}"
                        cached_obj = find_cached_obj(f"cache/hf/models/{{slug}}") if CFG["use_hf_cache"] else None
                        if cached_obj:
                            t0 = time.monotonic()
                            log(f"[cache] HF cache HIT: {{repo_id}} -> gs://{{BUCKET}}/{{cached_obj}}")
                            ext = ".tar.zst" if cached_obj.endswith(".tar.zst") else ".tar.gz"
                            arc = Path(f"/tmp/rc_hf_{{slug}}{{ext}}")
                            gcs_download(cached_obj, arc)
                            extract_archive(arc, HF_HUB_DIR)
                            arc.unlink(missing_ok=True)
                            log(f"[cache] HF model unpacked in {{time.monotonic() - t0:.1f}}s")
                        else:
                            all_hf_hits = False
                            t0 = time.monotonic()
                            log(f"[cache] HF cache MISS: {{repo_id}}; downloading via huggingface_hub...")
                            dl_code = (
                                "from huggingface_hub import snapshot_download; "
                                f"snapshot_download({{repo_id!r}}, cache_dir={{str(HF_HUB_DIR)!r}})"
                            )
                            dl_res = subprocess.run(
                                [py_bin, "-c", dl_code],
                                env=env, stdout=logf, stderr=subprocess.STDOUT, check=False,
                            )
                            if dl_res.returncode != 0:
                                log(f"[cache] Installing huggingface_hub and retrying {{repo_id}}...")
                                subprocess.run(
                                    [py_bin, "-m", "pip", "install", "-q", "huggingface_hub"],
                                    env=env, stdout=logf, stderr=subprocess.STDOUT, check=True,
                                )
                                subprocess.run(
                                    [py_bin, "-c", dl_code],
                                    env=env, stdout=logf, stderr=subprocess.STDOUT, check=True,
                                )
                            log(f"[cache] Downloaded {{repo_id}} in {{time.monotonic() - t0:.1f}}s")
                            if CFG["use_hf_cache"] and (HF_HUB_DIR / hub_dir_name).exists():
                                try:
                                    t1 = time.monotonic()
                                    arc, ext = pack_archive(HF_HUB_DIR, hub_dir_name, f"/tmp/rc_hf_pack_{{slug}}")
                                    dest_obj = f"cache/hf/models/{{slug}}{{ext}}"
                                    sz_mb = arc.stat().st_size / (1024 * 1024)
                                    log(f"[cache] Uploading HF archive ({{sz_mb:.1f}} MB) -> gs://{{BUCKET}}/{{dest_obj}}")
                                    gcs_upload_file(dest_obj, arc)
                                    arc.unlink(missing_ok=True)
                                    log(f"[cache] HF model cached in {{time.monotonic() - t1:.1f}}s")
                                except Exception as exc:
                                    log(f"[cache] WARNING: failed to upload HF cache for {{repo_id}}: {{exc}}")
                    if all_hf_hits:
                        env["HF_HUB_OFFLINE"] = "1"
                        log("[cache] All HF models served from GCS; HF_HUB_OFFLINE=1")

                log(f"[agent] Executing (timeout {{CFG['max_runtime_seconds']}}s): {{CFG['command']}}")
                try:
                    proc = subprocess.run(
                        ["bash", "-lc", CFG["command"]],
                        cwd=str(WORK_DIR),
                        env=env,
                        stdout=logf,
                        stderr=subprocess.STDOUT,
                        timeout=CFG["max_runtime_seconds"],
                    )
                    exit_code = proc.returncode
                except subprocess.TimeoutExpired:
                    log(f"[agent] ERROR: exceeded max_runtime={{CFG['max_runtime_seconds']}}s")
                    exit_code = 124

                log(f"[agent] Command exited with code {{exit_code}}")

                if out_dir.exists():
                    for fp in sorted(out_dir.rglob("*")):
                        if fp.is_file():
                            rel = fp.relative_to(out_dir).as_posix()
                            gcs_upload_bytes(f"{{PREFIX}}/results/{{rel}}", fp.read_bytes())
                            log(f"[agent] Uploaded results/{{rel}}")

                upload_status("done" if exit_code == 0 else "failed", exit_code)
        except Exception as exc:
            with LOG_PATH.open("a", encoding="utf-8") as logf:
                logf.write(f"[agent] FATAL: {{exc}}\\n")
            upload_status("failed", 1)
        finally:
            MARKER.write_text("done\\n", encoding="utf-8")
            stop_evt.set()
            syncer.join(timeout=5.0)
            upload_log()
            if CFG["auto_poweroff"]:
                # Allow final HTTP flush, then shut down VM so idle compute never bills.
                time.sleep(2.0)
                subprocess.run(["/sbin/poweroff"], check=False)
                subprocess.run(["poweroff"], check=False)
    """)

    return (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "if [ -f /tmp/rc_done.marker ]; then\n"
        "    exit 0\n"
        "fi\n"
        "cat > /tmp/rc_agent.py <<'PYEOF'\n"
        + agent_py
        + "\nPYEOF\n"
        "python3 /tmp/rc_agent.py\n"
    )


def _is_capacity_error(text: str) -> bool:
    low = text.lower()
    return any(m.lower() in low for m in CAPACITY_ERROR_MARKERS)


def _create_tpu_vm(
    *,
    name: str,
    project: str,
    zones: list[str],
    accelerator_type: str,
    version: str,
    spot: bool,
    startup_script_path: Path,
    private_only: bool,
) -> str:
    last_err = ""
    for zone in zones:
        cmd = [
            "gcloud", "compute", "tpus", "tpu-vm", "create", name,
            f"--project={project}",
            f"--zone={zone}",
            f"--accelerator-type={accelerator_type}",
            f"--version={version}",
            "--scopes=https://www.googleapis.com/auth/cloud-platform",
            f"--metadata-from-file=startup-script={startup_script_path}",
            f"--tags={PRIVATE_VM_TAG}",
            "--quiet",
        ]
        if private_only:
            cmd.append("--internal-ips")
        if spot:
            cmd.append("--spot")
        mode = "spot" if spot else "on-demand"
        vis = "private (no public IP)" if private_only else "public"
        print(f"[launch] Creating {mode} {vis} TPU VM {name} ({accelerator_type}, {version}) in {zone}...", flush=True)
        res = _run(cmd, check=False)
        if res.returncode == 0:
            print(f"[launch] TPU VM {name} created in {zone}.", flush=True)
            return zone
        last_err = (res.stderr or res.stdout).strip()
        if _is_capacity_error(last_err):
            print(f"[launch] Zone {zone} out of capacity; trying next zone...", flush=True)
            continue
        raise RuntimeError(f"TPU creation failed in {zone}:\n{last_err}")
    raise RuntimeError(f"All zones {zones} exhausted for TPU {accelerator_type}:\n{last_err}")


def _create_gce_vm(
    *,
    name: str,
    project: str,
    zones: list[str],
    machine_type: str,
    accelerator: str | None,
    spot: bool,
    disk_gb: int,
    image_family: str,
    image_project: str,
    startup_script_path: Path,
    max_runtime_seconds: int,
    private_only: bool,
) -> str:
    last_err = ""
    for zone in zones:
        cmd = [
            "gcloud", "compute", "instances", "create", name,
            f"--project={project}",
            f"--zone={zone}",
            f"--machine-type={machine_type}",
            f"--image-family={image_family}",
            f"--image-project={image_project}",
            f"--boot-disk-size={disk_gb}GB",
            "--scopes=https://www.googleapis.com/auth/cloud-platform",
            f"--metadata-from-file=startup-script={startup_script_path}",
            f"--max-run-duration={max_runtime_seconds}s",
            "--instance-termination-action=DELETE",
            f"--tags={PRIVATE_VM_TAG}",
            "--quiet",
        ]
        if private_only:
            cmd.append("--no-address")
        if accelerator:
            cmd.extend([
                f"--accelerator={accelerator}",
                "--maintenance-policy=TERMINATE",
                "--metadata=install-nvidia-driver=True",
            ])
        if spot:
            cmd.append("--provisioning-model=SPOT")
        mode = "spot" if spot else "on-demand"
        vis = "private (no public IP)" if private_only else "public"
        label = f"{machine_type} + {accelerator}" if accelerator else machine_type
        print(
            f"[launch] Creating {mode} {vis} VM {name} ({label}, hard TTL {max_runtime_seconds}s) in {zone}...",
            flush=True,
        )
        res = _run(cmd, check=False)
        if res.returncode == 0:
            print(f"[launch] VM {name} created in {zone}.", flush=True)
            return zone
        last_err = (res.stderr or res.stdout).strip()
        if _is_capacity_error(last_err):
            print(f"[launch] Zone {zone} out of capacity; trying next zone...", flush=True)
            continue
        raise RuntimeError(f"VM creation failed in {zone}:\n{last_err}")
    raise RuntimeError(f"All zones {zones} exhausted for {machine_type}:\n{last_err}")


def _delete_vm(backend: str, name: str, project: str, zone: str) -> None:
    print(f"[cleanup] Deleting {backend.upper()} VM {name} in {zone}...", flush=True)
    if backend == "tpu":
        cmd = [
            "gcloud", "compute", "tpus", "tpu-vm", "delete", name,
            f"--project={project}",
            f"--zone={zone}",
            "--quiet",
        ]
    else:
        cmd = [
            "gcloud", "compute", "instances", "delete", name,
            f"--project={project}",
            f"--zone={zone}",
            "--quiet",
        ]
    res = _run(cmd, check=False)
    if res.returncode == 0:
        print(f"[cleanup] Deleted {name}.", flush=True)
    else:
        err = (res.stderr or res.stdout).strip()
        if "not found" in err.lower():
            print(f"[cleanup] {name} already deleted.", flush=True)
        else:
            print(f"[cleanup] WARNING: failed to delete {name}: {err}", file=sys.stderr, flush=True)


def _stream_until_done(
    run_gcs: str,
    timeout_sec: int,
    poll_sec: float = 5.0,
    quiet: bool = False,
    quiet_tail_lines: int = 40,
) -> dict[str, Any]:
    """Wait for status.json to reach done/failed.

    quiet=True prints only state transitions plus the last `quiet_tail_lines` of run.log at the end
    (keeps agent contexts small; full log is still pulled to reports/gcp_runs/<run_id>/run.log).
    """
    deadline = time.monotonic() + timeout_sec
    printed_len = 0
    last_state = "booting"
    mode = "state changes only" if quiet else "streaming logs"
    print(f"[wait] Waiting on {run_gcs} ({mode}, timeout {timeout_sec}s)...", flush=True)
    if quiet:
        poll_sec = max(poll_sec, 15.0)

    while time.monotonic() < deadline:
        log_text = None if quiet else _gcs_read_text(f"{run_gcs}/run.log")
        if log_text is not None and len(log_text) > printed_len:
            chunk = log_text[printed_len:]
            sys.stdout.write(chunk)
            if not chunk.endswith("\n"):
                sys.stdout.write("\n")
            sys.stdout.flush()
            printed_len = len(log_text)

        status_text = _gcs_read_text(f"{run_gcs}/status.json")
        if status_text:
            try:
                status = json.loads(status_text)
                state = status.get("state", "unknown")
                if state != last_state:
                    print(f"[status] state={state}", flush=True)
                    last_state = state
                if state in ("done", "failed"):
                    final_log = _gcs_read_text(f"{run_gcs}/run.log")
                    if quiet and final_log:
                        tail = "\n".join(final_log.splitlines()[-quiet_tail_lines:])
                        print(f"--- last {quiet_tail_lines} lines of run.log ---\n{tail}", flush=True)
                    elif final_log is not None and len(final_log) > printed_len:
                        sys.stdout.write(final_log[printed_len:])
                        sys.stdout.flush()
                    return status
            except json.JSONDecodeError:
                pass

        time.sleep(poll_sec)

    raise TimeoutError(f"Timed out after {timeout_sec}s waiting for {run_gcs}/status.json")


def _pull_run(bucket: str, run_id: str, dest_root: Path) -> Path:
    dest = dest_root / run_id
    dest.mkdir(parents=True, exist_ok=True)
    run_gcs = f"gs://{bucket}/runs/{run_id}"
    for fn in ("run.log", "status.json", "job.json"):
        _run(["gcloud", "storage", "cp", "--quiet", f"{run_gcs}/{fn}", str(dest / fn)], check=False)
    results_dir = dest / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    res = _run(["gcloud", "storage", "cp", "--quiet", "-r", f"{run_gcs}/results/*", str(results_dir)], check=False)
    if res.returncode != 0:
        try:
            results_dir.rmdir()
        except OSError:
            pass
    return dest


def cmd_setup(args: argparse.Namespace) -> int:
    _ensure_bucket(args.project, args.region, args.bucket)
    pga_ok = _ensure_private_google_access(args.project, args.region)
    print(f"[setup] Private Google Access (default/{args.region}): {'enabled' if pga_ok else 'unknown'}")
    _print_quotas(args.project, args.region)
    print(
        "\nRecommended account-level credit protection:\n"
        "  Set a GCP Billing Budget alert matching your credit balance at:\n"
        f"  https://console.cloud.google.com/billing/budgets?project={args.project}"
    )
    return 0


def cmd_quota(args: argparse.Namespace) -> int:
    _print_quotas(args.project, args.region)
    return 0


def cmd_budget(args: argparse.Namespace) -> int:
    ledger = _load_ledger(args.bucket, args.budget_usd)
    cap = float(args.budget_usd)
    spent = float(ledger.get("total_estimated_usd", 0.0))
    remaining = max(0.0, cap - spent)
    print(f"Ledger: {_ledger_uri(args.bucket)}")
    print(f"  Credit budget cap:  ${cap:.2f}")
    print(f"  Estimated spent:    ${spent:.4f}")
    print(f"  Remaining buffer:   ${remaining:.4f}")
    runs = ledger.get("runs", [])
    if runs:
        print("\nRecent runs:")
        for r in runs[-10:]:
            print(
                f"  {r['run_id']:<30} {r['backend']}/{r['resource']:<14} "
                f"{'spot' if r.get('spot') else 'on-demand':<9} "
                f"{r.get('elapsed_seconds', 0):>6.1f}s  ~${r.get('estimated_usd', 0):.4f}  ({r.get('state')})"
            )
    else:
        print("\nNo recorded runs yet.")
    print(
        "\nAccount-level billing budgets (to guard actual GCP credits):\n"
        f"  https://console.cloud.google.com/billing/budgets?project={args.project}"
    )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    project = args.project
    region = args.region
    bucket = args.bucket
    zones = [z.strip() for z in args.zones.split(",") if z.strip()] if args.zones else list(DEFAULT_ZONES)
    backend = args.backend
    spot = not args.no_spot
    private_only = True  # Enforce no-public-IP isolation for all experiment workers.
    max_runtime_min = max(1, int(args.max_runtime_minutes))
    max_runtime_sec = max_runtime_min * 60
    idle_shutdown_sec = max(30, int(args.idle_shutdown_seconds))

    if args.hello_world:
        command = "python3 scripts/gcp_hello_world.py"
        label = "hello-world"
    elif args.cmd:
        command = args.cmd
        label = args.name or "exp"
    else:
        print("Error: pass --hello-world or --cmd '<command>'", file=sys.stderr)
        return 2

    # Advisory pre-flight checks (warnings only; never blocks the launch).
    try:
        from .devtools.preflight import gcp_preflight

        warns = gcp_preflight(
            command, backend=backend, max_runtime_minutes=max_runtime_min,
            hf_models=[m.strip() for m in (args.hf_model or []) if m.strip()],
            no_hf_cache=bool(args.no_hf_cache), include_dirs=CODE_INCLUDE_DIRS,
            include_files=CODE_INCLUDE_FILES, no_code=bool(args.no_code), hello_world=bool(args.hello_world),
        )
    except Exception as exc:  # noqa: BLE001 - preflight must never break a launch
        warns = [f"(preflight checks skipped: {exc})"]
    for w in warns:
        print(w if w.startswith("[") else f"[preflight] {w}", flush=True)
    if getattr(args, "preflight_only", False):
        print(f"[preflight] {len(warns)} note(s); --preflight-only set, not launching.")
        return 0

    # Spend safeguard calculation (worst-case = hourly rate * max_runtime)
    resource = args.tpu if backend == "tpu" else (args.gpu if backend == "gpu" else (args.machine_type or "e2-standard-2"))
    hourly_usd = _estimate_hourly_usd(
        backend, spot,
        tpu_type=args.tpu if backend == "tpu" else None,
        gpu_preset=args.gpu if backend == "gpu" else None,
        machine_type=args.machine_type,
    )
    worst_case_usd = round(hourly_usd * (max_runtime_min / 60.0), 4)

    _ensure_bucket(project, region, bucket)
    ledger = _load_ledger(bucket, args.budget_usd)
    spent_usd = float(ledger.get("total_estimated_usd", 0.0))
    budget_usd = float(args.budget_usd)
    max_run_usd = float(args.max_run_usd)

    print(
        "[safeguards]\n"
        f"  Network:            private only (no public IP, no SSH ingress)\n"
        f"  Pricing mode:       {'spot' if spot else 'on-demand'} (~${hourly_usd:.2f}/hr est)\n"
        f"  Auto-shutdown:      poweroff after run; hard TTL {max_runtime_min} min; idle {idle_shutdown_sec}s\n"
        f"  Worst-case run est: ${worst_case_usd:.4f} (cap: ${max_run_usd:.2f})\n"
        f"  Credit ledger est:  ${spent_usd:.4f} / ${budget_usd:.2f} used",
        flush=True,
    )

    if worst_case_usd > max_run_usd:
        print(
            f"Error: worst-case run cost (${worst_case_usd:.4f}) exceeds --max-run-usd (${max_run_usd:.2f}).\n"
            f"Lower --max-runtime-minutes or raise --max-run-usd explicitly.",
            file=sys.stderr,
        )
        return 4

    if spent_usd + worst_case_usd > budget_usd:
        print(
            f"Error: cumulative spend (${spent_usd:.4f}) + worst-case run (${worst_case_usd:.4f}) "
            f"exceeds --budget-usd (${budget_usd:.2f}).\n"
            f"Inspect with `ccbg gcp budget` or raise --budget-usd explicitly.",
            file=sys.stderr,
        )
        return 4

    # Up-front quota check for GPU backend
    if backend == "gpu":
        q = _fetch_quotas(project, region)
        gpu_all = q["project"].get("GPUS_ALL_REGIONS", {}).get("limit", 0)
        if gpu_all <= 0:
            print(
                f"Error: project '{project}' has GPUS_ALL_REGIONS quota = 0.\n"
                f"Request a quota increase here:\n"
                f"  https://console.cloud.google.com/iam-admin/quotas?project={project}\n"
                f"Or run immediately on a spot TPU v5e with: --backend tpu",
                file=sys.stderr,
            )
            return 3

    if not _ensure_private_google_access(project, region):
        print(
            f"[warn] Could not verify Private Google Access on default/{region}. "
            "Private VMs need PGA enabled to reach GCS.",
            file=sys.stderr,
            flush=True,
        )

    # Combine --pip and --requirements packages and check GCS caches before NAT
    req_pkgs = _load_requirements_packages(args.requirements)
    pip_packages = list(args.pip or []) + req_pkgs
    hf_models = [m.strip() for m in (args.hf_model or []) if m.strip()]
    use_env_cache = not args.no_env_cache
    use_hf_cache = not args.no_hf_cache

    env_arch = _env_cache_arch(
        backend,
        tpu_version=args.tpu_version if backend == "tpu" else None,
        image_family=args.image_family or (DEFAULT_DLVM_FAMILY if backend == "gpu" else DEFAULT_CPU_IMAGE_FAMILY),
    )
    env_cache_key = _compute_env_cache_key(env_arch, pip_packages, args.env_name) if pip_packages else None
    env_cache_hit = False
    if env_cache_key and use_env_cache:
        env_hit_obj = _find_cached_archive(bucket, f"cache/envs/{env_cache_key}")
        env_cache_hit = env_hit_obj is not None
        print(
            f"[cache] Env ({env_cache_key}): "
            f"{'HIT -> gs://' + bucket + '/' + env_hit_obj if env_hit_obj else 'MISS (will build & cache)'}",
            flush=True,
        )

    hf_cache_hits: dict[str, bool] = {}
    if hf_models and use_hf_cache:
        for repo_id in hf_models:
            slug = _hf_model_slug(repo_id)
            hit_obj = _find_cached_archive(bucket, f"cache/hf/models/{slug}")
            hf_cache_hits[repo_id] = hit_obj is not None
            print(
                f"[cache] HF ({repo_id}): "
                f"{'HIT -> gs://' + bucket + '/' + hit_obj if hit_obj else 'MISS (will download & cache)'}",
                flush=True,
            )

    needs_internet_for_deps = bool(pip_packages) and not env_cache_hit
    needs_internet_for_hf = any(not hf_cache_hits.get(m, False) for m in hf_models) if hf_models else False
    if args.no_nat:
        use_nat = False
    elif args.nat:
        use_nat = True
    else:
        use_nat = needs_internet_for_deps or needs_internet_for_hf
        if not use_nat:
            print("[nat] Skipping Cloud NAT (no uncached pip packages or HF models needed).", flush=True)
    if use_nat:
        _ensure_cloud_nat(project, region)

    run_id = f"{_utc_stamp()}-{_slugify(label)}"
    vm_name = f"rc-{_slugify(run_id, max_len=36)}"
    run_gcs = f"gs://{bucket}/runs/{run_id}"

    include_code = not args.no_code
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if include_code:
            tar_path = tmp / "code.tar.gz"
            n_files = _build_code_tarball(tar_path)
            size_kb = tar_path.stat().st_size / 1024
            print(f"[pack] Packed {n_files} files ({size_kb:.1f} KB) -> {run_gcs}/code.tar.gz", flush=True)
            _gcs_upload_file(tar_path, f"{run_gcs}/code.tar.gz")

        job_meta = {
            "run_id": run_id,
            "vm_name": vm_name,
            "project": project,
            "region": region,
            "zones": zones,
            "backend": backend,
            "spot": spot,
            "private_only": private_only,
            "max_runtime_minutes": max_runtime_min,
            "idle_shutdown_seconds": idle_shutdown_sec,
            "hourly_usd_est": hourly_usd,
            "command": command,
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "tpu_type": args.tpu if backend == "tpu" else None,
            "tpu_version": args.tpu_version if backend == "tpu" else None,
            "gpu_preset": args.gpu if backend == "gpu" else None,
            "machine_type": args.machine_type if backend in ("gpu", "cpu") else None,
        }
        _gcs_upload_bytes(json.dumps(job_meta, indent=2).encode("utf-8"), f"{run_gcs}/job.json")

        env_vars: dict[str, str] = {}
        for item in args.env or []:
            if "=" not in item:
                print(f"Error: invalid --env '{item}', expected KEY=VALUE", file=sys.stderr)
                return 2
            k, v = item.split("=", 1)
            env_vars[k] = v

        startup_script = _build_private_startup_script(
            bucket=bucket,
            run_id=run_id,
            command=command,
            include_code=include_code,
            install_pkg=args.install_pkg,
            pip_packages=pip_packages,
            output_dir=args.output_dir,
            env_vars=env_vars,
            max_runtime_seconds=max_runtime_sec,
            idle_shutdown_seconds=idle_shutdown_sec,
            auto_poweroff=True,
            env_cache_key=env_cache_key,
            hf_models=hf_models,
            use_env_cache=use_env_cache,
            use_hf_cache=use_hf_cache,
        )
        startup_path = tmp / "startup.sh"
        startup_path.write_text(startup_script, encoding="utf-8")

        created_zone: str | None = None
        t_launch = time.monotonic()
        final_state = "failed"
        exit_code = 1
        try:
            if backend == "tpu":
                created_zone = _create_tpu_vm(
                    name=vm_name,
                    project=project,
                    zones=zones,
                    accelerator_type=args.tpu,
                    version=args.tpu_version,
                    spot=spot,
                    startup_script_path=startup_path,
                    private_only=private_only,
                )
            elif backend == "gpu":
                preset = GPU_PRESETS[args.gpu]
                created_zone = _create_gce_vm(
                    name=vm_name,
                    project=project,
                    zones=zones,
                    machine_type=args.machine_type or preset["machine_type"],
                    accelerator=preset["accelerator"],
                    spot=spot,
                    disk_gb=args.disk_gb,
                    image_family=args.image_family or DEFAULT_DLVM_FAMILY,
                    image_project=args.image_project or DEFAULT_DLVM_PROJECT,
                    startup_script_path=startup_path,
                    max_runtime_seconds=max_runtime_sec,
                    private_only=private_only,
                )
            elif backend == "cpu":
                created_zone = _create_gce_vm(
                    name=vm_name,
                    project=project,
                    zones=zones,
                    machine_type=args.machine_type or "e2-standard-2",
                    accelerator=None,
                    spot=spot,
                    disk_gb=args.disk_gb,
                    image_family=args.image_family or DEFAULT_CPU_IMAGE_FAMILY,
                    image_project=args.image_project or DEFAULT_CPU_IMAGE_PROJECT,
                    startup_script_path=startup_path,
                    max_runtime_seconds=max_runtime_sec,
                    private_only=private_only,
                )
            else:
                raise ValueError(f"Unknown backend: {backend}")

            if args.no_wait:
                print(
                    f"[launch] Detached private run started: run_id={run_id} vm={vm_name} zone={created_zone}\n"
                    f"  VM will auto-shutdown after run or {max_runtime_min} min.\n"
                    f"  Watch:  python3 -m ccbg watch gcp:{run_id} --pull   (one blocking call; no polling)\n"
                    f"  Logs:   python3 -m ccbg gcp logs {run_id}\n"
                    f"  Pull:   python3 -m ccbg gcp pull {run_id}\n"
                    f"  Delete: python3 -m ccbg gcp clean",
                    flush=True,
                )
                final_state = "detached"
                return 0

            wait_timeout = min(int(args.timeout), max_runtime_sec + 300)
            status = _stream_until_done(run_gcs, timeout_sec=wait_timeout, quiet=bool(getattr(args, "quiet", False)))
            final_state = str(status.get("state", "failed"))
            exit_code = int(status.get("exit_code", 1))
            local_dest = _pull_run(bucket, run_id, Path(args.local_out))
            print(
                f"\n[done] run_id={run_id} state={final_state} "
                f"exit_code={exit_code} elapsed={status.get('elapsed_seconds')}s\n"
                f"[done] Local artifacts: {local_dest}",
                flush=True,
            )
        except KeyboardInterrupt:
            print("\n[interrupt] Interrupted by user.", file=sys.stderr, flush=True)
            final_state = "interrupted"
            exit_code = 130
        finally:
            if created_zone and not args.no_wait:
                _delete_vm(backend, vm_name, project, created_zone)
            if use_nat and not args.no_wait:
                _delete_cloud_nat(project, region)
            if created_zone:
                wall_sec = time.monotonic() - t_launch
                est = _record_ledger_entry(
                    bucket,
                    run_id=run_id,
                    backend=backend,
                    spot=spot,
                    resource=resource,
                    elapsed_seconds=wall_sec,
                    hourly_usd=hourly_usd,
                    budget_usd=budget_usd,
                    state=final_state,
                )
                print(f"[ledger] Recorded ~${est:.4f} ({wall_sec:.1f}s wall time) in {_ledger_uri(bucket)}", flush=True)

    return exit_code


def cmd_list(args: argparse.Namespace) -> int:
    print("=== Active Compute VMs ===")
    res = _run([
        "gcloud", "compute", "instances", "list",
        f"--project={args.project}",
        "--filter=name~'^rc-'",
        "--format=table(name,zone.basename(),machineType.basename(),status,scheduling.provisioningModel,networkInterfaces[0].accessConfigs[0].natIP)",
    ], check=False)
    print((res.stdout or "").strip() or "  (none)")

    print("\n=== Active TPU VMs ===")
    found_tpu = False
    for zone in DEFAULT_ZONES:
        res = _run([
            "gcloud", "compute", "tpus", "tpu-vm", "list",
            f"--project={args.project}",
            f"--zone={zone}",
            "--format=table(name.basename(),acceleratorType,state,schedulingConfig.spot,networkConfig.enableExternalIps)",
        ], check=False)
        out = (res.stdout or "").strip()
        if out and "Listed 0 items" not in out:
            print(f"[{zone}]\n{out}")
            found_tpu = True
    if not found_tpu:
        print("  (none)")

    print(f"\n=== Recent Runs in gs://{args.bucket}/runs/ ===")
    res = _run(["gcloud", "storage", "ls", f"gs://{args.bucket}/runs/"], check=False)
    if res.returncode == 0 and res.stdout.strip():
        lines = sorted(res.stdout.strip().splitlines(), reverse=True)[:15]
        for line in lines:
            run_id = line.rstrip("/").split("/")[-1]
            print(f"  {run_id}")
    else:
        print("  (none)")
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    run_gcs = f"gs://{args.bucket}/runs/{args.run_id}"
    status = _gcs_read_text(f"{run_gcs}/status.json")
    if status:
        print(f"=== status.json ===\n{status.strip()}\n")
    log = _gcs_read_text(f"{run_gcs}/run.log")
    if log is None:
        print(f"No run.log found at {run_gcs}/run.log", file=sys.stderr)
        return 1
    print(f"=== run.log ===\n{log}", end="" if log.endswith("\n") else "\n")
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    dest = _pull_run(args.bucket, args.run_id, Path(args.local_out))
    print(f"Pulled {args.run_id} -> {dest}")
    return 0


def cmd_cache(args: argparse.Namespace) -> int:
    base = f"gs://{args.bucket}/cache"
    if args.cache_action == "list":
        for label, sub in (("Environments", "envs"), ("HuggingFace Models", "hf/models")):
            print(f"=== Cached {label} ({base}/{sub}/) ===")
            res = _run(["gcloud", "storage", "ls", "-l", f"{base}/{sub}/"], check=False)
            out = (res.stdout or "").strip()
            if res.returncode == 0 and out:
                for line in out.splitlines():
                    if not line.startswith("TOTAL:"):
                        print(f"  {line}")
            else:
                print("  (none)")
        return 0
    if args.cache_action == "rm":
        target = args.target.strip()
        if not target:
            print("Error: specify a cache target name or prefix.", file=sys.stderr)
            return 2
        candidates = [
            f"{base}/envs/{target}",
            f"{base}/hf/models/{_hf_model_slug(target)}",
        ]
        deleted = 0
        for cand in candidates:
            for ext in ("", ".tar.zst", ".tar.gz"):
                uri = f"{cand}{ext}"
                if _gcs_exists(uri):
                    print(f"[cache] Deleting {uri}...")
                    _run(["gcloud", "storage", "rm", "--quiet", uri], check=False)
                    deleted += 1
        if deleted == 0:
            print(f"No cached entry found matching '{target}'.", file=sys.stderr)
            return 1
        return 0
    print(f"Unknown cache action: {args.cache_action}", file=sys.stderr)
    return 2


def cmd_clean(args: argparse.Namespace) -> int:
    res = _run([
        "gcloud", "compute", "instances", "list",
        f"--project={args.project}",
        "--filter=name~'^rc-'",
        "--format=value(name,zone.basename())",
    ], check=False)
    for line in (res.stdout or "").splitlines():
        parts = line.split()
        if len(parts) == 2:
            _delete_vm("gpu", parts[0], args.project, parts[1])

    for zone in DEFAULT_ZONES:
        res = _run([
            "gcloud", "compute", "tpus", "tpu-vm", "list",
            f"--project={args.project}",
            f"--zone={zone}",
            "--format=value(name.basename())",
        ], check=False)
        for name in (res.stdout or "").splitlines():
            name = name.strip()
            if name.startswith("rc-"):
                _delete_vm("tpu", name, args.project, zone)
    _delete_cloud_nat(args.project, args.region, force=False)
    return 0


def _make_common_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--project",
        default=DEFAULT_PROJECT,
        help="GCP project (default: $RC_GCP_PROJECT, $GOOGLE_CLOUD_PROJECT, or active gcloud project)",
    )
    common.add_argument("--region", default=DEFAULT_REGION, help=f"GCP region (default: {DEFAULT_REGION})")
    common.add_argument(
        "--bucket",
        default=DEFAULT_BUCKET,
        help="GCS bucket name (default: $RC_GCS_BUCKET or rc-exp-<project>)",
    )
    common.add_argument("--local-out", default=str(DEFAULT_LOCAL_OUT), help=f"Local output root (default: {DEFAULT_LOCAL_OUT})")
    common.add_argument("--budget-usd", type=float, default=DEFAULT_BUDGET_USD, help=f"Cumulative credit spend cap in USD (default: {DEFAULT_BUDGET_USD:.2f})")
    return common


def register_gcp_subcommands(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach all GCP spot GPU/TPU subcommands to the given parser."""
    common = _make_common_parser()
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_setup = sub.add_parser("setup", parents=[common], help="Create GCS bucket, enable Private Google Access, show quotas")
    p_setup.set_defaults(func=cmd_setup)

    p_quota = sub.add_parser("quota", parents=[common], help="Show project and region quotas")
    p_quota.set_defaults(func=cmd_quota)

    p_budget = sub.add_parser("budget", parents=[common], help="Show estimated credit spend ledger and budget cap")
    p_budget.set_defaults(func=cmd_budget)

    p_run = sub.add_parser("run", parents=[common], help="Run a private experiment package on a spot TPU/GPU/CPU VM")
    p_run.add_argument("--backend", choices=("tpu", "gpu", "cpu"), default="tpu", help="Compute backend (default: tpu)")
    p_run.add_argument("--tpu", default=DEFAULT_TPU_TYPE, help=f"TPU accelerator type (default: {DEFAULT_TPU_TYPE})")
    p_run.add_argument("--tpu-version", default=DEFAULT_TPU_VERSION, help=f"TPU runtime version (default: {DEFAULT_TPU_VERSION})")
    p_run.add_argument("--gpu", choices=tuple(GPU_PRESETS), default="l4", help="GPU preset (default: l4)")
    p_run.add_argument("--machine-type", default=None, help="Override GCE machine type")
    p_run.add_argument("--image-family", default=None, help="Override GCE image family")
    p_run.add_argument("--image-project", default=None, help="Override GCE image project")
    p_run.add_argument("--disk-gb", type=int, default=100, help="Boot disk size in GB for GPU/CPU VMs (default: 100)")
    p_run.add_argument("--zones", default=",".join(DEFAULT_ZONES), help="Comma-separated zone fallback list")
    p_run.add_argument("--no-spot", action="store_true", help="Use on-demand instead of spot capacity")
    p_run.add_argument("--hello-world", action="store_true", help="Run built-in scripts/gcp_hello_world.py smoke test")
    p_run.add_argument("--cmd", default=None, help="Shell command to execute inside the repo checkout on the VM")
    p_run.add_argument("--name", default=None, help="Short label used in run ID")
    p_run.add_argument("--env", action="append", default=[], help="Extra env var KEY=VALUE (repeatable)")
    p_run.add_argument("--pip", action="append", default=[], help="Extra pip package to install before running (repeatable)")
    p_run.add_argument("--requirements", default=None, help="Path to requirements.txt whose packages are cached on GCS")
    p_run.add_argument("--env-name", default=None, help="Readable name for GCS env cache key (default: hash of packages)")
    p_run.add_argument("--no-env-cache", action="store_true", help="Disable GCS venv caching for this run")
    p_run.add_argument("--hf-model", action="append", default=[], help="HuggingFace repo ID to cache on GCS and load offline (repeatable)")
    p_run.add_argument("--no-hf-cache", action="store_true", help="Disable GCS HuggingFace weight caching for this run")
    p_run.add_argument("--install-pkg", action="store_true", help="Run `pip install --no-deps -e .` before command")
    p_run.add_argument("--output-dir", default="results", help="Relative dir on VM uploaded to GCS results/ (default: results)")
    p_run.add_argument("--no-code", action="store_true", help="Skip packing/uploading repo tarball")
    p_run.add_argument("--nat", action="store_true", help="Force creating outbound Cloud NAT even if caches hit")
    p_run.add_argument("--no-nat", action="store_true", help="Do not create/delete outbound Cloud NAT for this run")
    p_run.add_argument("--no-wait", action="store_true", help="Start VM and exit without waiting/deleting")
    p_run.add_argument("--timeout", type=int, default=1800, help="Wait timeout in seconds (default: 1800)")
    p_run.add_argument(
        "--max-runtime-minutes", type=int, default=DEFAULT_MAX_RUNTIME_MINUTES,
        help=f"Hard VM TTL and in-guest timeout in minutes (default: {DEFAULT_MAX_RUNTIME_MINUTES})",
    )
    p_run.add_argument(
        "--idle-shutdown-seconds", type=int, default=DEFAULT_IDLE_SHUTDOWN_SECONDS,
        help=f"Idle shutdown grace period in seconds (default: {DEFAULT_IDLE_SHUTDOWN_SECONDS})",
    )
    p_run.add_argument(
        "--max-run-usd", type=float, default=DEFAULT_MAX_RUN_USD,
        help=f"Max estimated cost per run in USD (default: {DEFAULT_MAX_RUN_USD:.2f})",
    )
    p_run.add_argument(
        "--quiet", action="store_true",
        help="While waiting, print only state changes + the last 40 log lines (full log is still pulled locally)",
    )
    p_run.add_argument(
        "--preflight-only", action="store_true",
        help="Print advisory pre-flight notes (unpacked files, HF cache, CPU/TPU pitfalls, smoke status) and exit",
    )
    p_run.set_defaults(func=cmd_run)

    p_list = sub.add_parser("list", parents=[common], help="List active rc-* VMs/TPUs and recent runs")
    p_list.set_defaults(func=cmd_list)

    p_logs = sub.add_parser("logs", parents=[common], help="Print run.log and status.json for a run")
    p_logs.add_argument("run_id", help="Run ID to inspect")
    p_logs.set_defaults(func=cmd_logs)

    p_pull = sub.add_parser("pull", parents=[common], help="Download logs and results for a run")
    p_pull.add_argument("run_id", help="Run ID to download")
    p_pull.set_defaults(func=cmd_pull)

    p_cache = sub.add_parser("cache", parents=[common], help="Inspect or delete GCS env and HuggingFace caches")
    p_cache_sub = p_cache.add_subparsers(dest="cache_action", required=True)
    p_cache_list = p_cache_sub.add_parser("list", parents=[common], help="List cached environments and HF models")
    p_cache_list.set_defaults(func=cmd_cache)
    p_cache_rm = p_cache_sub.add_parser("rm", parents=[common], help="Delete a cached env or HF model by name/repo ID")
    p_cache_rm.add_argument("target", help="Cache entry name (e.g. tpu-v2-tpuv5-litepod-<hash> or Qwen/Qwen2.5-0.5B)")
    p_cache_rm.set_defaults(func=cmd_cache)

    p_clean = sub.add_parser("clean", parents=[common], help="Delete any leftover rc-* VMs/TPUs")
    p_clean.set_defaults(func=cmd_clean)

    return parser


def _detect_gcloud_project() -> str:
    try:
        res = subprocess.run(
            ["gcloud", "config", "get-value", "project"],
            text=True,
            capture_output=True,
            check=False,
            timeout=10,
        )
        val = (res.stdout or "").strip()
        if res.returncode == 0 and val and val != "(unset)":
            return val
    except Exception:
        pass
    return ""


def _resolve_project_and_bucket(args: argparse.Namespace) -> None:
    project = (getattr(args, "project", None) or "").strip()
    if not project:
        project = (
            os.environ.get("RC_GCP_PROJECT")
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or _detect_gcloud_project()
        ).strip()
    if not project:
        raise SystemExit(
            "Error: GCP project not set. Pass --project, set RC_GCP_PROJECT / "
            "GOOGLE_CLOUD_PROJECT, or run `gcloud config set project <PROJECT_ID>`."
        )
    args.project = project
    bucket = (getattr(args, "bucket", None) or "").strip()
    if not bucket:
        bucket = (os.environ.get("RC_GCS_BUCKET") or f"rc-exp-{project}").strip()
    args.bucket = bucket


def dispatch_gcp(args: argparse.Namespace) -> int:
    _resolve_project_and_bucket(args)
    return int(args.func(args))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch private, spend-capped spot GPU/TPU experiments on Google Cloud.",
        parents=[_make_common_parser()],
    )
    return register_gcp_subcommands(parser)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return dispatch_gcp(args)


if __name__ == "__main__":
    raise SystemExit(main())
