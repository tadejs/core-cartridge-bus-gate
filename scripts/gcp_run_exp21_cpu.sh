#!/usr/bin/env bash
# Self-contained CPU runner executed inside a private `ccbg gcp run --backend cpu` VM.
# Installs CPU-only torch==2.6.0 + transformers + scientific deps (zero CUDA wheels),
# pulls wikidata_exp17_snapshot.json from GCS over Private Google Access, configures
# multi-core OpenMP/MKL threads, and executes the passed command.
set -euo pipefail

BUCKET="${RC_GCS_BUCKET:?Set RC_GCS_BUCKET (automatically injected by ccbg gcp run)}"
DATA_DIR="/tmp/rc_datasets"
mkdir -p "${DATA_DIR}"

NCPU="$(nproc)"
echo "[cpu-exp21] $(date -u +%H:%M:%S) Python: $(python3 --version) CPUs: ${NCPU}"
df -h / /tmp | tail -n +2 | sed 's/^/[cpu-exp21] df: /'
free -h | sed 's/^/[cpu-exp21] mem: /'

if python3 -c "import torch, transformers" >/dev/null 2>&1; then
  echo "[cpu-exp21] torch + transformers already installed."
else
  if ! python3 -m pip --version >/dev/null 2>&1; then
    echo "[cpu-exp21] $(date -u +%H:%M:%S) Bootstrapping pip (get-pip.py / apt)..."
    if command -v apt-get >/dev/null 2>&1; then
      apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-pip >/dev/null
    else
      curl -fsSL https://bootstrap.pypa.io/get-pip.py | python3 - --root-user-action=ignore
    fi
  fi
  export PIP_ROOT_USER_ACTION=ignore
  echo "[cpu-exp21] $(date -u +%H:%M:%S) Installing CPU torch==2.6.0..."
  timeout 300 python3 -m pip install --no-cache-dir --progress-bar off \
    "torch==2.6.0" \
    --index-url https://download.pytorch.org/whl/cpu

  echo "[cpu-exp21] $(date -u +%H:%M:%S) Installing transformers & scientific deps..."
  timeout 300 python3 -m pip install --no-cache-dir --progress-bar off \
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

echo "[cpu-exp21] $(date -u +%H:%M:%S) Downloading wikidata_exp17_snapshot.json from gs://${BUCKET}/datasets/ ..."
python3 - <<PY
import json, urllib.parse, urllib.request
from pathlib import Path

bucket = "${BUCKET}"
dest = Path("${DATA_DIR}/wikidata_exp17_snapshot.json")
if dest.exists() and dest.stat().st_size > 100_000:
    print(f"[cpu-exp21] Already present: {dest} ({dest.stat().st_size} bytes)", flush=True)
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
    print(f"[cpu-exp21] Downloaded {dest} ({len(data)} bytes)", flush=True)
PY

export OMP_NUM_THREADS="${NCPU}"
export MKL_NUM_THREADS="${NCPU}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=".:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/tmp/rc_hf}"
mkdir -p "${HF_HOME}"

mkdir -p data
ln -sf "${DATA_DIR}/wikidata_exp17_snapshot.json" data/wikidata_exp17_snapshot.json

echo "[cpu-exp21] $(date -u +%H:%M:%S) Launching: $*"
exec "$@"
