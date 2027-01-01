---
name: ccbg-cli-gcp
description: >-
  Use the unified `ccbg` CLI (`python3 -m ccbg`) and its private, spend-capped
  `ccbg gcp` command group to run local CCBG workflows and launch on-demand spot
  TPU/GPU/CPU experiments on Google Cloud (`$RC_GCP_PROJECT` / active `gcloud` project,
  `europe-west4`). Use when launching remote experiments, checking GCP quotas or
  credit spend, inspecting run logs/results, or cleaning up leftover VMs.
---

# Unified `ccbg` CLI & Private GCP Experiment Launcher

Run all project commands through the single `ccbg` entrypoint (`python3 -m ccbg`).

## 1. Python Environment Selection

- **GCP commands (`ccbg gcp ...`)**: Use system `python3` — imports are lazy so PyTorch is not required.
  ```bash
  python3 -m ccbg gcp <subcommand>
  ```
- **ML commands (`atlas`, `diagnose`, `compile-db`, `query`, `swap`)**: Use `.venv/bin/python -m ccbg ...` (the single canonical ROCm venv; currently symlinked to `/mnt/storage/tadej/reasoning-core-cache/venv-rocm` until active/queued `.venv-rocm` jobs finish and it is renamed to `venv`). **Do not run plain `uv sync`**, as `pyproject.toml` lists unpinned `torch>=2.4.0` and `uv sync` would overwrite the ROCm wheel with PyPI CUDA wheels.
- **Compatibility shim**: `python3 scripts/gcp_launch.py <subcommand>` delegates to `ccbg.gcp.main()`.

## 2. Command Tree

```text
python3 -m ccbg
├── atlas | diagnose | compile-db | query | swap   # Local CCBG workflows (see ccbg-transformer-knowledge)
└── gcp
    ├── setup          # Ensure GCS bucket, enable Private Google Access, print quotas
    ├── quota          # Show project and europe-west4 GPU/TPU/CPU quotas
    ├── budget         # Show credit spend ledger (gs://<bucket>/spend_ledger.json) and cap
    ├── run            # Launch private spot TPU/GPU/CPU experiment package
    ├── list           # List active rc-* VMs/TPUs and recent GCS runs
    ├── logs <run_id>  # Print status.json and run.log from GCS
    ├── pull <run_id>  # Download logs and results to reports/gcp_runs/<run_id>/
    ├── cache list|rm  # Inspect or delete cached envs and HF models in GCS
    └── clean          # Force-delete any leftover rc-* Compute/TPU VMs and idle NAT
```

Related devtools (same entrypoint, see the `ccbg-experiment-protocol` skill): `smoke`, `queue`,
`watch`, `results`, `status`, `context-pack`, `lint-bib`, `recipe`.

## 3. Defaults, Quotas & Safeguards

- **Target**: Project `$RC_GCP_PROJECT` (fallback: `$GOOGLE_CLOUD_PROJECT` or active `gcloud config get-value project`), region `$RC_GCP_REGION` (default `europe-west4`, fallback zones `europe-west4-b`, `europe-west4-a`, `europe-west4-c`), bucket `gs://$RC_GCS_BUCKET` (default `gs://rc-exp-<project>`).
- **Quotas (check live with `python3 -m ccbg gcp quota`)**:
  - `PREEMPTIBLE_TPU_LITE_PODSLICE_V5 = 16` — spot `v5litepod-1`, `v5litepod-4`, `v5litepod-8` work immediately.
  - `GPUS_ALL_REGIONS = 0` — spot GPUs (`l4`, `t4`, `v100`) are blocked until the user requests a project quota increase for **GPUs (all regions)**.
- **Privacy (always enforced)**:
  - No public IP (`--no-address` on GCE VMs, `--internal-ips` on TPU VMs) and no SSH ingress.
  - Experiment packages (`code.tar.gz` + `job.json`) run via an embedded stdlib Python startup agent talking to GCS over Private Google Access (enabled on `default` in `europe-west4`).
  - Outbound-only internet (for uncached PyPI and HuggingFace downloads) uses lifecycle-coupled Cloud NAT (`rc-nat-gw` on `rc-nat-router` in `europe-west4`): auto-created only when needed (skipped automatically when all requested `--pip`/`--requirements` and `--hf-model` entries hit the GCS cache) and auto-deleted after the last `rc-*` VM exits or on `ccbg gcp clean`. Override with `--nat` (force on) or `--no-nat` (force off). VMs keep zero public IPs and zero inbound access.
- **Fast GCS caching (enabled by default)**:
  - **Python env cache** (`gs://<bucket>/cache/envs/<arch>-<hash|name>.tar.{zst,gz}`): built with `python3 -m venv --system-site-packages /tmp/rc_venv` (using `uv` when available) so base TPU/GPU libraries are inherited and only extra packages from `--pip`/`--requirements` are cached.
  - **HuggingFace cache** (`gs://<bucket>/cache/hf/models/<org>--<name>.tar.{zst,gz}`): unpacked directly into `/tmp/rc_hf/hub/` (`HF_HOME=/tmp/rc_hf`); sets `HF_HUB_OFFLINE=1` when all `--hf-model` entries hit.
  - Disable per run with `--no-env-cache` / `--no-hf-cache`; inspect/delete with `ccbg gcp cache list|rm`.
- **Spend & auto-shutdown (always enforced)**:
  - Spot pricing is default (`--no-spot` warns and prices against on-demand rates).
  - `--max-runtime-minutes` (default `30`): native GCE `--max-run-duration` (`DELETE`) + in-guest `timeout` + `poweroff` after completion.
  - `--max-run-usd` (default `1.00`): refuses launch if `hourly_est * (max_runtime_minutes / 60) > max_run_usd`.
  - `--budget-usd` (default `10.00`): cumulative credit cap tracked in `gs://<bucket>/spend_ledger.json`.
  - **Reporting preference**: Do **not** mention per-run costs or running ledger totals in user updates while cumulative spend is below the `$10.00` cap — only report spend when it approaches/reaches the cap or when the user explicitly asks.
  - Attached runs always attempt VM deletion in `finally:` and record estimated spend.

## 4. Pre-flight, backend choice & waiting (read before every launch)

1. **Dry-run the launch first:** add `--preflight-only` to the exact `ccbg gcp run ...` command. It
   prints advisory notes and exits without touching GCP:
   - files in `--cmd` that are **not uploaded** (only `ccbg/`, `scripts/`, `pyproject.toml` go into
     `code.tar.gz`; the exp17c Colab/GCP failure was a missing `data/*.json` snapshot),
   - absolute local paths, `--model X` without `--hf-model X`,
   - long CPU training (TTL timeouts with zero JSON in exp17c/exp21), TPU/XLA with variable-shape
     hook code (exp18/exp21 recompilation OOMs), scripts without resume/checkpoint logic,
   - whether the referenced script passed `ccbg smoke` at its current content hash.
   The notes are warnings only; nothing is refused.
2. **Backend decision rule:** GPU (L4) for training, hook-heavy eval and anything with variable
   sequence lengths; CPU VMs only for short CPU-bound jobs (< 45 min, no training); TPU only for
   fixed-shape code that has been smoke-tested on TPU. Local GPUs via `pq gpu` (global `compute-pueue`
   skill) are free and usually the best choice when the queue is short.
3. **Launch detached and wait with one blocking call:**
   ```bash
   python3 -m ccbg gcp run ... --no-wait            # prints run_id
   python3 -m ccbg watch gcp:<run_id> --pull        # state changes only, then log tail + result summary
   ```
   or attach with `--quiet` (state changes + last 40 log lines instead of streaming the whole log).
   Never poll `ccbg gcp logs` on timers from an agent.

## 5. Common Recipes

```bash
# Check quotas, credit budget, and active VMs
python3 -m ccbg gcp quota
python3 -m ccbg gcp budget
python3 -m ccbg gcp list

# Low-cost private smoke test on spot CPU (~$0.03/hr)
python3 -m ccbg gcp run --backend cpu --hello-world --max-runtime-minutes 10

# Spot TPU v5e run (default backend)
python3 -m ccbg gcp run --backend tpu --tpu v5litepod-1 \
  --max-runtime-minutes 20 --max-run-usd 0.50 \
  --cmd "python3 scripts/gcp_hello_world.py"

# Spot L4 GPU run (once GPUS_ALL_REGIONS > 0)
python3 -m ccbg gcp run --backend gpu --gpu l4 \
  --max-runtime-minutes 30 --max-run-usd 0.50 \
  --install-pkg --cmd "python3 scripts/run_exp01_atlas.py --help"

# Cached env + HF model run (1st run caches to GCS; subsequent runs skip NAT & pip/HF downloads)
python3 -m ccbg gcp run --backend tpu --tpu v5litepod-1 \
  --pip transformers --pip accelerate --env-name hf-base \
  --hf-model Qwen/Qwen2.5-0.5B \
  --cmd "python3 -c 'from transformers import AutoConfig; print(AutoConfig.from_pretrained(\"Qwen/Qwen2.5-0.5B\").model_type)'"

# Inspect / remove cached envs and HF models
python3 -m ccbg gcp cache list
python3 -m ccbg gcp cache rm Qwen/Qwen2.5-0.5B

# Inspect / recover past runs or clean up lingering VMs
python3 -m ccbg gcp logs <run_id>
python3 -m ccbg gcp pull <run_id>
python3 -m ccbg gcp clean
```

## 6. Verification Checklist

After any `ccbg gcp run`:
1. Confirm `exit_code=0` and local artifacts under `reports/gcp_runs/<run_id>/` (`run.log`, `status.json`, `results/`).
2. Run `python3 -m ccbg gcp list` and verify **zero** active Compute or TPU VMs remain.
3. Run `python3 -m ccbg gcp budget` to confirm the run was recorded in the spend ledger.
