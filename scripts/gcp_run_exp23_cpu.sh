#!/usr/bin/env bash
# Self-contained CPU runner for exp23 (Streaming Multi-Fact Convergence Suite) on GCP VMs.
set -euo pipefail

mkdir -p reports /tmp/exp23_cache

echo "[exp23-cpu] $(date -u +%H:%M:%S) Python: $(python3 --version) CPUs: $(nproc)"
if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then
  echo "[exp23-cpu] $(date -u +%H:%M:%S) Installing python3-venv and python3-pip..."
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -qq && sudo apt-get install -y -qq python3-pip python3-venv >/dev/null
  fi
fi
if python3 -m venv /tmp/exp23_venv && [ -f /tmp/exp23_venv/bin/activate ]; then
  source /tmp/exp23_venv/bin/activate
  echo "[exp23-cpu] $(date -u +%H:%M:%S) Using isolated venv /tmp/exp23_venv"
else
  echo "[exp23-cpu] $(date -u +%H:%M:%S) venv unavailable; using system python3"
fi
if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "[exp23-cpu] $(date -u +%H:%M:%S) Bootstrapping pip..."
  python3 - <<'PY'
import urllib.request, pathlib
pathlib.Path("/tmp/get-pip.py").write_bytes(
    urllib.request.urlopen("https://bootstrap.pypa.io/get-pip.py", timeout=60).read()
)
PY
  python3 /tmp/get-pip.py --quiet
fi

timeout 120 python3 -m pip install --no-cache-dir --progress-bar off --upgrade pip
timeout 240 python3 -m pip install --no-cache-dir --progress-bar off \
  "torch==2.6.0" --index-url https://download.pytorch.org/whl/cpu
timeout 240 python3 -m pip install --no-cache-dir --progress-bar off \
  "einops>=0.8.0" "huggingface-hub>=0.25.0,<1.0.0" "pyyaml>=6.0" "safetensors>=0.4.5" \
  "scikit-learn>=1.5.0" "scipy>=1.14.0" "tokenizers>=0.20.0" "tqdm>=4.66.0" \
  "transformers>=4.46.0,<5.0.0"

export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=".:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/tmp/hf_cache}"
mkdir -p "${HF_HOME}"

echo "[exp23-cpu] $(date -u +%H:%M:%S) HF_HOME=${HF_HOME} Launching: $*"
exec "$@"
