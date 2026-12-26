# Running `reasoning-core` High-Load Experiments on Google Colab

This folder sets up a lightweight Google Drive job queue (`MyDrive/reasoning-core-colab/`) to offload heavy BLB validation experiments (`exp06_v2`, `exp07_v2`, `exp08`, and 3rd-family / larger-scale sweeps such as `SmolLM2-1.7B-Instruct`, `Qwen2.5-3B-Instruct`, `Llama-3.2-1B-Instruct`, and `Gemma-2-2B-it`) to Google Colab L4/A100 GPUs without ever uploading model weights to Google Drive.

It follows the same Drive-queue architecture as `/home/tadej/workspace/refine/colab/README.md`, simplified for `reasoning-core`: only a ~150 KB `rcore/` + `scripts/` code tarball goes to Drive, while Colab downloads HuggingFace weights straight to local VM SSD (`/root/.cache/huggingface`) and syncs finished `reports/*.json` + `reports/figures/*.png` back cleanly.

## Files

| File | Purpose |
|---|---|
| `scripts/colab_sync.py` | Local Drive-queue CLI (`--backend auto\|gdrive\|rclone\|local`): `setup`, `pack`, `push`, `submit`, `status`, `wait`, `pull`, `presets` |
| `colab/run_reasoning_core_colab.ipynb` | Parameter-free headless Colab GPU worker (Burst Drain / Continuous Sprint / Direct Interactive Override) |
| `tests/test_colab_runner.py` | Offline CPU unit & JSON-validity tests covering code packing, job queue lifecycle, artifact validation, and notebook syntax |

## Drive Layout (`MyDrive/reasoning-core-colab/`)

```text
run_reasoning_core_colab.ipynb         # Headless GPU worker notebook
base/code.tar.gz                       # Lightweight rcore/ + scripts/ + pyproject.toml (~150 KB, refreshed on submit)
jobs/pending/<job_id>.json             # Priority queue drained in (priority, created_at, name) order
jobs/backfill/<job_id>.json            # Optional low-priority queue (used when IDLE_WAIT_S > 0)
jobs/running/<job_id>.json             # Claimed by worker (with GPU name, VRAM, started_at)
jobs/done/<job_id>.json                # Completed cleanly (with duration_s & output manifest)
jobs/failed/<job_id>.json              # Failed jobs (with error & full traceback)
runs/<run_name>/
  ├── job.json                         # Snapshot of executed job spec
  ├── status.json                      # Live telemetry (state, elapsed_s, gpu, last_line)
  ├── summary.json                     # Final exit code & pulled file list
  ├── runner.log                       # Streamed stdout/stderr flushed periodically
  └── reports/
      ├── <exp>_<tag>.json             # Verified experiment JSON report
      └── figures/<exp>_<tag>.png      # Experiment plot figure
```

**Why HF weights never touch Drive:** `run_reasoning_core_colab.ipynb` sets `HF_HOME=/root/.cache/huggingface` and `RCORE_CACHE_ROOT=/content/cache` so weights download directly to the Colab VM's fast local SSD over datacenter bandwidth.

## Quickstart Workflow

### 1. One-time Drive check & push notebook

`scripts/colab_sync.py` automatically uses the installed Antigravity `gdrive` CLI shim (falling back to `rclone`, or `--backend local --local-drive-dir /tmp/mock-drive` for offline dry-runs):

```bash
# Verify gdrive connectivity (read-only)
python3 scripts/colab_sync.py setup --check

# Create Drive layout, upload run_reasoning_core_colab.ipynb + base/code.tar.gz, and print clickable Colab link
python3 scripts/colab_sync.py push
```

For **gated HuggingFace models** (`meta-llama/Llama-3.2-1B-Instruct`, `google/gemma-2-2b-it`), open Colab's left sidebar → **Secrets** (key icon), add `HF_TOKEN`, and toggle notebook access for `run_reasoning_core_colab.ipynb`. Ungated models (`Qwen/Qwen2.5-3B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`) work with no token.

### 2. Submit jobs from your local machine

List built-in swarm presets:

```bash
python3 scripts/colab_sync.py presets
```

Submit one or more high-load swarm targets (each `submit` refreshes `base/code.tar.gz` and drops a job JSON into `jobs/pending/`):

```bash
# t6: SmolLM2-1.7B Battery B v2 (6-pool adversarial spliced-DB + uncertainty)
python3 scripts/colab_sync.py submit --preset t6-smollm17b

# t7: 3rd-family / larger-scale Battery A v2 + Battery B v2 sweeps
python3 scripts/colab_sync.py submit --preset t7-qwen3b-exp06
python3 scripts/colab_sync.py submit --preset t7-qwen3b-exp07 --skip-code
python3 scripts/colab_sync.py submit --preset t7-llama32-1b-exp06 --skip-code
python3 scripts/colab_sync.py submit --preset t7-llama32-1b-exp07 --skip-code
python3 scripts/colab_sync.py submit --preset t7-gemma2-2b-exp06 --skip-code
python3 scripts/colab_sync.py submit --preset t7-gemma2-2b-exp07 --skip-code

# t8: SmolLM2-1.7B Micro-Jev extreme-sparsity System-1 suite
python3 scripts/colab_sync.py submit --preset t8-smollm17b --skip-code
```

Or enqueue any custom model/arguments:

```bash
python3 scripts/colab_sync.py submit \
  --experiment exp07_v2 \
  --model Qwen/Qwen2.5-3B-Instruct \
  --tag qwen25_3b \
  --dtype float32 \
  --extra-arg --target-steps --extra-arg 80
```

### 3. Run `run_reasoning_core_colab.ipynb` on Colab

Open the printed Colab link, select **L4 (24 GB)** or **A100 (40 GB)** (T4 16 GB also works for `<= 1.7B` float32 or `3B` bfloat16), and click **Runtime → Run all**:
- **Burst Drain (`IDLE_WAIT_S = 0`, default):** drains all `jobs/pending/` jobs in `(priority, created_at)` order, flushes Drive, and calls `runtime.unassign()` immediately. Zero idle compute burn.
- **Continuous Sprint (`IDLE_WAIT_S = 1800`):** polls every `POLL_S` seconds, executes `jobs/backfill/` work while `pending/` is empty, and disconnects only after `IDLE_WAIT_S` of complete idleness.
- **Direct Interactive Override:** if `jobs/pending/` is empty and you set `DIRECT_EXPERIMENT` (e.g., `'exp07_v2'`) in Cell 2, the notebook executes that single run directly and saves reports under `runs/direct-<exp>-<tag>/reports/`.

### 4. Monitor & pull verified reports back into git

```bash
# Inspect queue state, live status.json, and tail of runner.log
python3 scripts/colab_sync.py status --run exp07_v2-smollm2_1p7b

# Block until completion and automatically pull + validate JSON/PNG reports
python3 scripts/colab_sync.py wait --job-id exp07_v2-smollm2_1p7b --pull

# Or pull a specific finished run (or all finished runs) manually
python3 scripts/colab_sync.py pull --run exp07_v2-smollm2_1p7b
python3 scripts/colab_sync.py pull --all-done
```

`pull` copies `runs/<run>/reports/*.json` into `reports/` and `runs/<run>/reports/figures/*.png` into `reports/figures/`, verifying every JSON file parses cleanly and every PNG has a valid PNG magic header before reporting success.

## GPU Memory & Colab Compute Unit Guide

| Target Model | Recommended GPU | Recommended `dtype` | Typical VRAM (peak) |
|---|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | T4 (16 GB) / L4 (24 GB) | `float32` | ~4–6 GB |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | L4 (24 GB) / A100 (40 GB) | `float32` | ~11–14 GB |
| `meta-llama/Llama-3.2-1B-Instruct` | L4 (24 GB) / T4 (16 GB) | `float32` | ~8–11 GB |
| `google/gemma-2-2b-it` | L4 (24 GB) / A100 (40 GB) | `float32` (or `bfloat16` on L4/T4 if tight) | ~14–18 GB |
| `Qwen/Qwen2.5-3B-Instruct` | A100 (40 GB) / L4 (24 GB) | `float32` on A100, `bfloat16` on L4 | ~16–22 GB |

- Keep `AUTO_DISCONNECT = True` (default) so finished workers flush Google Drive and release the GPU runtime immediately.
- Never upload `.safetensors` / HuggingFace caches to Drive — `scripts/colab_sync.py pack` enforces a strict allowlist (`rcore/`, `scripts/`, `pyproject.toml`).
