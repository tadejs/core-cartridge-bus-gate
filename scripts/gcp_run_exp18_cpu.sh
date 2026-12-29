#!/usr/bin/env bash
# Self-contained CPU runner for exp18 (CounterFact + MQuAKE-CF) on GCP TPU/CPU VMs.
# Isolates Python deps in /tmp/exp18_venv so preinstalled TPU packages (e.g. torch_xla)
# do not interfere, downloads counterfact.json + MQuAKE-CF-3k-v2.json from GCS over
# Private Google Access, preserves any GCS-cached HF_HOME, and runs
# scripts/run_exp18_counterfact_mquake.py with all passed arguments.
set -euo pipefail

BUCKET="${RC_GCS_BUCKET:?Set RC_GCS_BUCKET}"
DATA_DIR="/tmp/rc_datasets"
mkdir -p "${DATA_DIR}" results

echo "[exp18-cpu] $(date -u +%H:%M:%S) Python: $(python3 --version) CPUs: $(nproc)"
if python3 -m venv /tmp/exp18_venv >/dev/null 2>&1 && [ -f /tmp/exp18_venv/bin/activate ]; then
  # Isolate from preinstalled TPU VM packages (e.g. torch_xla)
  source /tmp/exp18_venv/bin/activate
  echo "[exp18-cpu] $(date -u +%H:%M:%S) Using isolated venv /tmp/exp18_venv"
else
  echo "[exp18-cpu] $(date -u +%H:%M:%S) venv unavailable; using system python3"
fi
if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "[exp18-cpu] $(date -u +%H:%M:%S) Bootstrapping pip..."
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

echo "[exp18-cpu] $(date -u +%H:%M:%S) Downloading datasets from gs://${BUCKET}/datasets/ ..."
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
        print(f"[exp18-cpu] Already present: {dest} ({dest.stat().st_size} bytes)", flush=True)
        continue
    enc = urllib.parse.quote(f"datasets/{name}", safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{enc}?alt=media"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"[exp18-cpu] Downloaded {dest} ({len(data)} bytes)", flush=True)
PY

export TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-/tmp/hf_cache}"
mkdir -p "${HF_HOME}"

echo "[exp18-cpu] $(date -u +%H:%M:%S) HF_HOME=${HF_HOME} Launching scripts/run_exp18_counterfact_mquake.py $*"
exec python3 -u scripts/run_exp18_counterfact_mquake.py \
  --counterfact-path "${DATA_DIR}/counterfact.json" \
  --mquake-path "${DATA_DIR}/MQuAKE-CF-3k-v2.json" \
  "$@"
