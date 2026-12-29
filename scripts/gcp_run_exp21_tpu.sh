#!/usr/bin/env bash
# Self-contained TPU v5e runner executed inside a private `ccbg gcp run` VM.
# Installs CPU-only torch==2.6.0 + torch_xla[tpu]==2.6.0 + minimal CCBG deps
# (NEVER passes --pip torch to avoid 3.5GB CUDA wheels!), pulls
# wikidata_exp17_snapshot.json from GCS over Private Google Access, checks XLA
# device init, and invokes the passed python command (e.g. scripts/run_exp21_phase1_atlas.py ...).
set -euo pipefail

BUCKET="${RC_GCS_BUCKET:?Set RC_GCS_BUCKET (automatically injected by ccbg gcp run)}"
DATA_DIR="/tmp/rc_datasets"
mkdir -p "${DATA_DIR}"

echo "[tpu-exp21] $(date -u +%H:%M:%S) Python: $(python3 --version)"
df -h / /tmp | tail -n +2 | sed 's/^/[tpu-exp21] df: /'
free -h | sed 's/^/[tpu-exp21] mem: /'

echo "[tpu-exp21] $(date -u +%H:%M:%S) Checking torch / torch_xla installation..."
if python3 -c "import torch, torch_xla, transformers" >/dev/null 2>&1; then
  echo "[tpu-exp21] torch + torch_xla + transformers already installed (cached venv)."
else
  echo "[tpu-exp21] $(date -u +%H:%M:%S) Installing CPU torch==2.6.0..."
  timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
    "torch==2.6.0" \
    --index-url https://download.pytorch.org/whl/cpu

  echo "[tpu-exp21] $(date -u +%H:%M:%S) Installing torch_xla[tpu]==2.6.0..."
  timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
    "torch_xla[tpu]==2.6.0" \
    -f https://storage.googleapis.com/libtpu-releases/index.html

  echo "[tpu-exp21] $(date -u +%H:%M:%S) Installing transformers & scientific deps..."
  timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
    "einops>=0.8.0" \
    "huggingface-hub>=0.25.0" \
    "matplotlib>=3.8.0" \
    "pyyaml>=6.0" \
    "safetensors>=0.4.5" \
    "scikit-learn>=1.5.0" \
    "scipy>=1.14.0" \
    "tokenizers>=0.20.0" \
    "tqdm>=4.66.0" \
    "transformers>=4.46.0"
fi

echo "[tpu-exp21] $(date -u +%H:%M:%S) Downloading wikidata_exp17_snapshot.json from gs://${BUCKET}/datasets/ ..."
python3 - <<PY
import json, urllib.parse, urllib.request
from pathlib import Path

bucket = "${BUCKET}"
dest = Path("${DATA_DIR}/wikidata_exp17_snapshot.json")
if dest.exists() and dest.stat().st_size > 100_000:
    print(f"[tpu-exp21] Already present: {dest} ({dest.stat().st_size} bytes)", flush=True)
else:
    tok_req = urllib.request.Request(
        "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
        headers={"Metadata-Flavor": "Google"},
    )
    with urllib.request.urlopen(tok_req, timeout=15) as resp:
        token = json.loads(resp.read().decode("utf-8"))["access_token"]
    enc = urllib.parse.quote("datasets/wikidata_exp17_snapshot.json", safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc}?alt=media"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"[tpu-exp21] Downloaded {dest} ({len(data)} bytes)", flush=True)
PY

export PJRT_DEVICE=TPU
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=".:${PYTHONPATH:-}"
# Respect HF_HOME injected by ccbg gcp run cache, else fallback to /tmp/rc_hf
export HF_HOME="${HF_HOME:-/tmp/rc_hf}"
mkdir -p "${HF_HOME}"

echo "[tpu-exp21] $(date -u +%H:%M:%S) Verifying TPU/XLA device..."
python3 - <<'PY'
import torch, transformers
import torch_xla.core.xla_model as xm
dev = xm.xla_device()
x = torch.randn(256, 256, dtype=torch.bfloat16, device=dev)
y = (x @ x).sum()
xm.mark_step()
print(f"[tpu-exp21] torch={torch.__version__} transformers={transformers.__version__} xla_device={dev} sum={float(y.item()):.4f}", flush=True)
PY

# Symlink data/wikidata_exp17_snapshot.json into repo checkout so default paths work
mkdir -p data
ln -sf "${DATA_DIR}/wikidata_exp17_snapshot.json" data/wikidata_exp17_snapshot.json

echo "[tpu-exp21] $(date -u +%H:%M:%S) Launching: $*"
exec "$@"
