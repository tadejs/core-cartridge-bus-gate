#!/usr/bin/env bash
# Self-contained CPU runner for the g_rel_pre root-cause diagnostic on GCP.
set -euo pipefail

BUCKET="${RC_GCS_BUCKET:?Set RC_GCS_BUCKET}"
DATA_DIR="/tmp/rc_datasets"
mkdir -p "${DATA_DIR}" results

echo "[diag-runner] $(date -u +%H:%M:%S) Python: $(python3 --version) CPUs: $(nproc)"
if python3 -m venv /tmp/diag_venv >/dev/null 2>&1 && [ -f /tmp/diag_venv/bin/activate ]; then
  # Isolate from preinstalled TPU VM packages (e.g. torch_xla)
  source /tmp/diag_venv/bin/activate
  echo "[diag-runner] $(date -u +%H:%M:%S) Using isolated venv /tmp/diag_venv"
else
  echo "[diag-runner] $(date -u +%H:%M:%S) venv unavailable; using system python3"
fi
if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "[diag-runner] $(date -u +%H:%M:%S) Bootstrapping pip..."
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -qq && sudo apt-get install -y -qq python3-pip python3-venv >/dev/null
  else
    python3 - <<'PY'
import urllib.request, pathlib
pathlib.Path("/tmp/get-pip.py").write_bytes(
    urllib.request.urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=60).read()
)
PY
    python3 /tmp/get-pip.py --quiet
  fi
fi
timeout 240 python3 -m pip install --no-cache-dir --progress-bar off \
  "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
timeout 240 python3 -m pip install --no-cache-dir --progress-bar off \
  "einops>=0.8.0" "huggingface-hub>=0.25.0" "pyyaml>=6.0" "safetensors>=0.4.5" \
  "scikit-learn>=1.5.0" "scipy>=1.14.0" "tokenizers>=0.20.0" "tqdm>=4.66.0" "transformers>=4.46.0"

echo "[diag-runner] $(date -u +%H:%M:%S) Downloading counterfact.json from gs://${BUCKET}/datasets/ ..."
python3 - <<PY
import json, urllib.parse, urllib.request
from pathlib import Path

bucket = "${BUCKET}"
dest = Path("${DATA_DIR}/counterfact.json")
tok_req = urllib.request.Request(
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
    headers={"Metadata-Flavor": "Google"},
)
with urllib.request.urlopen(tok_req, timeout=15) as resp:
    token = json.loads(resp.read().decode("utf-8"))["access_token"]
enc = urllib.parse.quote("datasets/counterfact.json", safe="")
url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc}?alt=media"
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
with urllib.request.urlopen(req, timeout=180) as resp:
    data = resp.read()
dest.write_bytes(data)
print(f"[diag-runner] Downloaded {dest} ({len(data)} bytes)", flush=True)
PY

export TOKENIZERS_PARALLELISM=false
export HF_HOME="/tmp/hf_cache"
mkdir -p "${HF_HOME}"

DIAG_SCRIPT="${DIAG_SCRIPT:-scripts/diag_g_rel_root_cause.py}"
DIAG_OUT="${DIAG_OUT:-results/diag_g_rel_root_cause_qwen25_05b.json}"

exec python3 -u "${DIAG_SCRIPT}" \
  --counterfact-path "${DATA_DIR}/counterfact.json" \
  --out "${DIAG_OUT}" \
  "$@"
