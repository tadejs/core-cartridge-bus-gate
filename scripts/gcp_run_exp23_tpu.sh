#!/usr/bin/env bash
# Self-contained TPU v5e runner executed inside a private `ccbg gcp run` VM for exp23.
set -euo pipefail

echo "[tpu-exp23] $(date -u +%H:%M:%S) Python: $(python3 --version)"
df -h / /tmp | tail -n +2 | sed 's/^/[tpu-exp23] df: /'
free -h | sed 's/^/[tpu-exp23] mem: /'

echo "[tpu-exp23] $(date -u +%H:%M:%S) Checking torch / torch_xla / transformers..."
if python3 -c "import torch, torch_xla, transformers, sklearn" >/dev/null 2>&1; then
  echo "[tpu-exp23] Dependencies already installed."
else
  echo "[tpu-exp23] $(date -u +%H:%M:%S) Installing CPU torch==2.6.0..."
  timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
    "torch==2.6.0" \
    --index-url https://download.pytorch.org/whl/cpu

  echo "[tpu-exp23] $(date -u +%H:%M:%S) Installing torch_xla[tpu]==2.6.0..."
  timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
    "torch_xla[tpu]==2.6.0" \
    -f https://storage.googleapis.com/libtpu-releases/index.html

  echo "[tpu-exp23] $(date -u +%H:%M:%S) Installing transformers & scientific deps..."
  timeout 300 python3 -m pip install --no-cache-dir --progress-bar off --root-user-action=ignore \
    "einops>=0.8.0" \
    "huggingface-hub>=0.25.0" \
    "pyyaml>=6.0" \
    "safetensors>=0.4.5" \
    "scikit-learn>=1.5.0" \
    "scipy>=1.14.0" \
    "tokenizers>=0.20.0" \
    "tqdm>=4.66.0" \
    "transformers>=4.46.0,<5.0.0"
fi

export PJRT_DEVICE=TPU
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=".:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-/tmp/rc_hf}"
mkdir -p "${HF_HOME}"

echo "[tpu-exp23] $(date -u +%H:%M:%S) Verifying TPU/XLA device..."
python3 - <<'PY'
import torch, transformers
import torch_xla.core.xla_model as xm
dev = xm.xla_device()
x = torch.randn(256, 256, dtype=torch.bfloat16, device=dev)
y = (x @ x).sum()
xm.mark_step()
print(f"[tpu-exp23] torch={torch.__version__} transformers={transformers.__version__} xla_device={dev} sum={float(y.item()):.4f}", flush=True)
PY

echo "[tpu-exp23] $(date -u +%H:%M:%S) Launching: $*"
exec "$@"
