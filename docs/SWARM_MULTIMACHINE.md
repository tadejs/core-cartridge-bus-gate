# Multi-Machine Swarm Worker Onboarding Guide (`reasoning-core-blb-v3`)

This guide explains how to join **remote machines**—Linux NVIDIA CUDA, Linux AMD ROCm, macOS Apple Silicon (MPS), or CPU-only hosts running **Antigravity (`agy`)** or **Hermes Agent (`hermes`)**—to the live blackboard swarm coordinated by `swarmd` over Tailscale.

---

## 1. Architecture & Coordinator Endpoints

| Service | Address / Path | Purpose |
|---|---|---|
| **Blackboard MCP Gateway (`swarmd`)** | `http://100.125.221.19:8787` | Streamable HTTP MCP (`/mcp` & `/mcp/t/<token>`) + SQLite WAL blackboard |
| **Live Web Dashboard** | `http://100.125.221.19:8787/swarms/reasoning-core-blb-v3` | Real-time subtask DAG, agent liveness, leases, notes, and landed commits |
| **Health Endpoint** | `http://100.125.221.19:8787/health` | Unauthenticated liveness probe (`{"status":"ok","service":"swarmd"}`) |
| **Coordinator Git Repo (SSH, primary)** | `ssh://tadej@ropot-1/home/tadej/workspace/reasoning-core` *(Tailscale IP fallback: `ssh://tadej@100.125.221.19/home/tadej/workspace/reasoning-core`)* | Direct SSH push target on `ropot-1` for remote worker branches & `integration` sync |
| **Integration Branch** | `swarm/reasoning-core-blb-v3/integration` | Verifier-gated branch managed exclusively by `swarmctl merge-loop` |
| **Worker Branch Convention** | `swarm/reasoning-core-blb-v3/<agent_id>` | Per-worker branch pushed via SSH prior to calling `subtask_submit` |

> **Why remote pushes land cleanly without a bare repo:**
> `swarmctl merge-loop` runs inside the coordinator repo (`/home/tadej/workspace/reasoning-core`) and merges each submitted `commit_sha` / `branch` into a detached merger worktree (`_merger`), then fast-forwards `swarm/reasoning-core-blb-v3/integration` after the CPU verifier (`pytest tests/ -q`) passes. Because the coordinator does **not** check out `swarm/reasoning-core-blb-v3/<agent_id>`, pushing `HEAD:refs/heads/swarm/reasoning-core-blb-v3/<agent_id>` over SSH succeeds without triggering `receive.denyCurrentBranch`.

---

## 2. One-Command Quickstart (`scripts/join_swarm_worker.sh`)

First clone the repo directly from **`ropot-1`** over Tailscale SSH (or use the Tailscale IP fallback `ssh://tadej@100.125.221.19/home/tadej/workspace/reasoning-core`):

```bash
git clone ssh://tadej@ropot-1/home/tadej/workspace/reasoning-core
cd reasoning-core
git fetch origin swarm/reasoning-core-blb-v3/integration
git checkout -b swarm/reasoning-core-blb-v3/bootstrap origin/swarm/reasoning-core-blb-v3/integration
```

Then run [`scripts/join_swarm_worker.sh`](../scripts/join_swarm_worker.sh) for your machine:

### Linux NVIDIA CUDA + Antigravity (`agy`)
```bash
./scripts/join_swarm_worker.sh \
  --harness agy \
  --backend cuda \
  --cache-dir /data/reasoning-core-cache \
  --launch
```

### Linux AMD ROCm + Antigravity (`agy`)
```bash
./scripts/join_swarm_worker.sh \
  --harness agy \
  --backend rocm \
  --rocm-index https://download.pytorch.org/whl/rocm6.2.4 \
  --launch
```
*(For RX 6800 XT / RDNA2 `gfx1030`, the script automatically exports `HSA_OVERRIDE_GFX_VERSION=10.3.0`.)*

### macOS Apple Silicon (MPS) + Hermes Agent (`hermes`)
```bash
./scripts/join_swarm_worker.sh \
  --harness hermes \
  --backend mps \
  --cache-dir "$HOME/.cache/reasoning-core" \
  --launch
```

### Dry-Run Preview (no changes made)
```bash
./scripts/join_swarm_worker.sh --harness agy --backend auto --dry-run
```

What `join_swarm_worker.sh` automates:
1. Probes `http://100.125.221.19:8787/health` over Tailscale.
2. Clones/fetches `swarm/reasoning-core-blb-v3/integration` and creates `swarm/reasoning-core-blb-v3/<agent_id>`.
3. Sets `RCORE_CACHE_ROOT`, `HF_HOME`, and `UV_CACHE_DIR` and warns if free disk space is under 15 GB.
4. Bootstraps `.venv` via `uv` using [`pyproject.toml`](../pyproject.toml), installing the right PyTorch wheel for CUDA/ROCm/MPS/CPU, and runs the CPU `pytest tests/ -q` smoke check.
5. Registers the worker via `agent_register` (or verifies a pre-minted `--token`), yielding a scoped `/mcp/t/<token>` endpoint.
6. Configures `agy` or `hermes` MCP client and writes a `chmod 600` (gitignored) `.swarm-worker.<agent_id>.env` file.

---

## 3. Authentication: `agent_register` & `/mcp/t/<token>`

`swarmd`'s `SwarmAuthMiddleware` rejects unauthenticated requests from non-loopback IPs (including Tailscale peers) with `401 Authentication required for /mcp`. Every remote worker needs a scoped worker token (`swm_...`), which can be used either:

- **Path token (recommended for MCP clients):**
  `http://100.125.221.19:8787/mcp/t/<SWARM_TOKEN>`
- **Bearer header:**
  `http://100.125.221.19:8787/mcp` with header `Authorization: Bearer <SWARM_TOKEN>`

### Three ways to mint a scoped worker token

#### Option A: SSH loopback `agent_register` (default when `swarmd` runs with `--allow-local-anon`)
Because `swarmd` permits loopback (`127.0.0.1`) admin calls, any host with SSH access to `tadej@ropot-1` (or `tadej@100.125.221.19`) can mint a scoped worker token in one command (this is what `join_swarm_worker.sh` uses automatically when neither `--token` nor `--admin-token` is passed):

```bash
AGENT_ID="cuda-rtx4090-01"
ssh tadej@ropot-1 \
  "curl -fsS -X POST http://127.0.0.1:8787/mcp \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' \
    -d '{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"agent_register\",\"arguments\":{\"swarm_id\":\"reasoning-core-blb-v3\",\"agent_id\":\"${AGENT_ID}\",\"harness\":\"antigravity\",\"role\":\"worker\",\"branch\":\"swarm/reasoning-core-blb-v3/${AGENT_ID}\"}}}'"
```

Extract the `"token": "swm_..."` field from the JSON response.

#### Option B: Direct remote `agent_register` (when `swarmd` runs with `--admin-token <SECRET>`)
If the coordinator started `swarmd --host 0.0.0.0 --port 8787 --admin-token "$SWARM_ADMIN_TOKEN"`, remote hosts can register directly over HTTP without SSH:

```bash
export SWARM_ADMIN_TOKEN="<secret>"
./scripts/join_swarm_worker.sh --harness agy --admin-token "$SWARM_ADMIN_TOKEN"
```

Or via raw `curl`:
```bash
curl -fsS -X POST http://100.125.221.19:8787/mcp \
  -H "Authorization: Bearer ${SWARM_ADMIN_TOKEN}" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {
      "name": "agent_register",
      "arguments": {
        "swarm_id": "reasoning-core-blb-v3",
        "agent_id": "mac-m3max-01",
        "harness": "hermes",
        "role": "worker",
        "branch": "swarm/reasoning-core-blb-v3/mac-m3max-01"
      }
    }
  }'
```

#### Option C: Pre-minted token handed to the worker
If the coordinator operator runs Option A on the coordinator machine and hands you `SWARM_TOKEN`, pass it directly:

```bash
./scripts/join_swarm_worker.sh --agent-id mac-m3max-01 --token "swm_..." --harness agy
```

### Verify your scoped token over Tailscale
```bash
curl -fsS -X POST "http://100.125.221.19:8787/mcp/t/${SWARM_TOKEN}" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"blackboard_brief","arguments":{"swarm_id":"reasoning-core-blb-v3"}}}'
```

---

## 4. Harness Configuration (Antigravity & Hermes)

### Antigravity (`agy`)
Register the token-scoped Streamable HTTP MCP server:
```bash
agy mcp add swarm-coordinator "http://100.125.221.19:8787/mcp/t/${SWARM_TOKEN}"
```
*(Alternatively, use a bearer header: `agy mcp add --header "Authorization: Bearer ${SWARM_TOKEN}" swarm-coordinator http://100.125.221.19:8787/mcp`.)*

If you use the local `swarm-coordinator` plugin (`~/.gemini/config/plugins/swarm-coordinator/mcp_config.json`), update its URL or override it with `agy mcp add`:
```json
{
  "mcpServers": {
    "swarm-coordinator": {
      "url": "http://100.125.221.19:8787/mcp/t/swm_YOUR_TOKEN"
    }
  }
}
```

Launch a headless worker:
```bash
source .swarm-worker.<agent_id>.env
agy -p "You are remote swarm worker '$SWARM_AGENT_ID' in swarm 'reasoning-core-blb-v3' on branch '$SWARM_BRANCH'. Follow the swarm-worker loop: blackboard_brief -> git fetch & rebase origin/swarm/reasoning-core-blb-v3/integration -> subtask_claim -> lease_acquire -> implement & run pytest -> git commit -> git push origin HEAD:refs/heads/$SWARM_BRANCH -> subtask_submit." \
  --mode accept-edits --output-format stream-json
```

### Hermes Agent (`hermes`)
Configure via CLI:
```bash
hermes mcp add swarm_coordinator "http://100.125.221.19:8787/mcp/t/${SWARM_TOKEN}"
hermes mcp test swarm_coordinator
```

Or add to `~/.hermes/config.yaml` (then run `/reload-mcp` or restart Hermes):
```yaml
mcp_servers:
  swarm_coordinator:
    url: "http://100.125.221.19:8787/mcp"
    headers:
      Authorization: "Bearer ${SWARM_TOKEN}"
```

Launch a Hermes worker:
```bash
source .swarm-worker.<agent_id>.env
hermes chat -q "You are remote swarm worker '$SWARM_AGENT_ID' in swarm 'reasoning-core-blb-v3' on branch '$SWARM_BRANCH'. Follow the swarm-worker loop and push your branch via 'git push origin HEAD:refs/heads/$SWARM_BRANCH' before calling subtask_submit." \
  --oneshot --format stream-json --yolo -s swarm-worker --in "$SWARM_WORKTREE"
```

---

## 5. Git SSH & Remote Branch Push Protocol

Remote workers **must** follow this exact Git sequence for every subtask so `swarmctl merge-loop` can resolve `commit_sha` and `branch` on the coordinator:

1. **Before starting a subtask — sync with latest landed work:**
   ```bash
   git fetch origin swarm/reasoning-core-blb-v3/integration
   git checkout -B "swarm/reasoning-core-blb-v3/${SWARM_AGENT_ID}" origin/swarm/reasoning-core-blb-v3/integration
   ```

2. **Claim, lease, implement, and verify locally:**
   ```bash
   # Fast CPU verifier (matches coordinator merge-loop verifier_cmd)
   CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" \
     .venv/bin/python -m pytest tests/ -q
   ```

3. **Commit and push BEFORE calling `subtask_submit`:**
   ```bash
   git add <files>
   git commit -m "<subtask_id>: <concise summary>"
   git push origin "HEAD:refs/heads/swarm/reasoning-core-blb-v3/${SWARM_AGENT_ID}"
   COMMIT_SHA="$(git rev-parse HEAD)"
   ```
   Then call:
   ```text
   subtask_submit(
     swarm_id="reasoning-core-blb-v3",
     subtask_id="<subtask_id>",
     branch="swarm/reasoning-core-blb-v3/<agent_id>",
     commit_sha="<COMMIT_SHA>",
     summary="..."
   )
   ```

4. **If the merger rejects due to a merge conflict:**
   ```bash
   git fetch origin swarm/reasoning-core-blb-v3/integration
   git rebase origin/swarm/reasoning-core-blb-v3/integration
   # resolve conflicts, re-run pytest tests/ -q
   git push --force-with-lease origin "HEAD:refs/heads/swarm/reasoning-core-blb-v3/${SWARM_AGENT_ID}"
   ```
   Then re-claim (if reopened) and re-submit with the new `commit_sha`.

> **Alternative shared remote:** If SSH into `100.125.221.19` is unavailable for a remote machine, push `swarm/reasoning-core-blb-v3/<agent_id>` to a shared GitHub/Git remote and have the coordinator fetch (`git fetch <remote> 'refs/heads/swarm/reasoning-core-blb-v3/*:refs/heads/swarm/reasoning-core-blb-v3/*'`) before `merge-loop` drains the queue.

---

## 6. `uv` Environment Bootstrap & Hardware Matrix

[`pyproject.toml`](../pyproject.toml) declares all Python dependencies (`numpy`, `scipy`, `scikit-learn`, `matplotlib`, `networkx`, `einops`, `transformers`, `safetensors`, `tokenizers`, `huggingface-hub`, `torch`, `tqdm`, `pyyaml`, plus `[dev]` `pytest`).

Install `uv` if needed:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Platform-specific manual bootstrap

| Platform | PyTorch Wheel Install | Recommended Experiment Flags |
|---|---|---|
| **Linux NVIDIA CUDA** | `uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cu124` | `--device cuda:0 --dtype bfloat16` (or `float32` for exact parity) |
| **Linux AMD ROCm** | `uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/rocm6.2.4` | `HSA_OVERRIDE_GFX_VERSION=10.3.0 --device cuda:0 --dtype float32` |
| **macOS Apple Silicon (MPS)** | `uv pip install --python .venv/bin/python torch` *(default PyPI)* | `--device mps --dtype float32` (or `bfloat16` on macOS 14+ / PyTorch 2.4+) |
| **CPU-only (code & tests)** | `uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu` | `RCORE_DEVICE=cpu` (`pytest tests/ -q` runs in ~2.5s) |

Followed on every platform by:
```bash
uv venv --python 3.12 .venv
# (run platform torch install from table above)
uv pip install --python .venv/bin/python -e ".[dev]"
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest tests/ -q
```

---

## 7. `HF_HOME` & Disk Cache Hygiene

[`rcore/env.py`](../rcore/env.py) resolves cache directories cleanly across heterogeneous hosts:

1. If `HF_HOME` is explicitly exported in the environment, `rcore/env.py` respects it verbatim (it will **not** overwrite it).
2. Otherwise, `rcore/env.py` derives `HF_HOME = <RCORE_CACHE_ROOT>/hf`, where `RCORE_CACHE_ROOT` checks:
   - `os.environ["RCORE_CACHE_ROOT"]` if set,
   - `/mnt/storage/tadej/reasoning-core-cache` if present/writable (coordinator workstation, where `/` has `< 8 GB` free),
   - `${XDG_CACHE_HOME:-$HOME/.cache}/reasoning-core` on all other Linux/macOS hosts.

Recommended exports on remote machines (automatically written into `.swarm-worker.<agent_id>.env`):
```bash
export RCORE_CACHE_ROOT="/path/to/large-disk/reasoning-core-cache"
export HF_HOME="${RCORE_CACHE_ROOT}/hf"
export UV_CACHE_DIR="${RCORE_CACHE_ROOT}/uv"
```

For gated third-family models (e.g., `google/gemma-2-2b-it`, `meta-llama/Llama-3.2-1B-Instruct` in task `t7-third-family-scale`), also export:
```bash
export HF_TOKEN="hf_..."
```

---

## 8. GPU Safety & Troubleshooting

- **Shared GPU host safety:** Before launching GPU scripts (`run_exp06_v2`, `run_exp07_v2`, `run_exp08`), always inspect active processes (`nvidia-smi` or `rocm-smi` and `ps aux | grep run_exp`) so you do not OOM a running experiment. Send `agent_heartbeat(swarm_id)` before long GPU runs (claim leases expire after 10 minutes without a heartbeat).
- **`401 Authentication required for /mcp`:** Non-loopback requests require either `/mcp/t/<SWARM_TOKEN>` or `Authorization: Bearer <SWARM_TOKEN>`. Re-run `join_swarm_worker.sh` or verify `SWARM_TOKEN` matches a registered agent.
- **Merger says `Merge failed for <sha>`:** You called `subtask_submit` before pushing to the coordinator repo. Run `git push origin HEAD:refs/heads/swarm/reasoning-core-blb-v3/<agent_id>` and re-submit.
- **Tailscale connection timeout:** Verify `tailscale status` shows `100.125.221.19` online and test `curl -v http://100.125.221.19:8787/health`.
- **macOS MPS float64 error:** PyTorch MPS does not support `float64`; `rcore` uses `float32`/`bfloat16` tensors on device and `numpy` on CPU. If a third-party op lacks MPS kernels, set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
