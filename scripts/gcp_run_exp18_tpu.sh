#!/usr/bin/env bash
# Self-contained TPU v5e runner executed inside a private `ccbg gcp run` VM.
# Installs CPU-only torch + torch_xla[tpu] + minimal CCBG deps (with live output
# and a hard install timeout), pulls CounterFact/MQuAKE datasets from GCS over
# Private Google Access, checks XLA device init, and invokes
# scripts/run_exp18_counterfact_mquake.py with all passed arguments.
set -euo pipefail

BUCKET="${RC_GCS_BUCKET:?Set RC_GCS_BUCKET (automatically injected by ccbg gcp run)}"
DATA_DIR="/tmp/rc_datasets"
mkdir -p "${DATA_DIR}"

echo "[tpu-runner] $(date -u +%H:%M:%S) Python: $(python3 --version)"
df -h / /tmp | tail -n +2 | sed 's/^/[tpu-runner] df: /'

echo "[tpu-runner] $(date -u +%H:%M:%S) Installing CPU torch==2.6.0 (avoiding 3GB+ CUDA wheels)..."
timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
  "torch==2.6.0" \
  --index-url https://download.pytorch.org/whl/cpu

echo "[tpu-runner] $(date -u +%H:%M:%S) Installing torch_xla[tpu]==2.6.0..."
timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
  "torch_xla[tpu]==2.6.0" \
  -f https://storage.googleapis.com/libtpu-releases/index.html

echo "[tpu-runner] $(date -u +%H:%M:%S) Installing transformers & scientific deps..."
timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
  "einops>=0.8.0" \
  "huggingface-hub>=0.25.0" \
  "pyyaml>=6.0" \
  "safetensors>=0.4.5" \
  "scikit-learn>=1.5.0" \
  "scipy>=1.14.0" \
  "tokenizers>=0.20.0" \
  "tqdm>=4.66.0" \
  "transformers>=4.46.0"

echo "[tpu-runner] $(date -u +%H:%M:%S) Downloading datasets from gs://${BUCKET}/datasets/ ..."
python3 - <<PY
import json, urllib.parse, urllib.request
from pathlib import Path

bucket = "${BUCKET}"
out_dir = Path("${DATA_DIR}")
out_dir.mkdir(parents=True, exist_ok=True)

tok_req = urllib.request.Request(
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
    headers={"Metadata-Flavor": "Google"},
)
with urllib.request.urlopen(tok_req, timeout=15) as resp:
    token = json.loads(resp.read().decode("utf-8"))["access_token"]

for name in ("counterfact.json", "MQuAKE-CF-3k-v2.json"):
    dest = out_dir / name
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[tpu-runner] Already present: {dest} ({dest.stat().st_size} bytes)", flush=True)
        continue
    enc = urllib.parse.quote(f"datasets/{name}", safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc}?alt=media"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"[tpu-runner] Downloaded {dest} ({len(data)} bytes)", flush=True)
PY

export PJRT_DEVICE=TPU
export TOKENIZERS_PARALLELISM=false
export HF_HOME="/tmp/hf_cache"
mkdir -p "${HF_HOME}"

echo "[tpu-runner] $(date -u +%H:%M:%S) Verifying TPU/XLA device..."
python3 - <<'PY'
import torch, torch_xla.core.xla_model as xm
dev = xm.xla_device()
x = torch.randn(512, 512, dtype=torch.bfloat16, device=dev)
y = (x @ x).sum()
xm.mark_step()
print(f"[tpu-runner] torch={torch.__version__} xla_device={dev} matmul_sum={float(y.item()):.4f}", flush=True)
PY

echo "[tpu-runner] $(date -u +%H:%M:%S) Launching scripts/run_exp18_counterfact_mquake.py $*"
exec python3 -u scripts/run_exp18_counterfact_mquake.py \
  --counterfact-path "${DATA_DIR}/counterfact.json" \
  --mquake-path "${DATA_DIR}/MQuAKE-CF-3k-v2.json" \
  "$@"
