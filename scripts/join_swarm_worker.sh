#!/usr/bin/env bash
# One-command onboarding script for remote swarm workers (Linux CUDA/ROCm/CPU, macOS MPS).
# Supports Antigravity (agy), Hermes Agent (hermes), and manual/headless workers.
set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults (override via CLI flags or environment variables)
# ---------------------------------------------------------------------------
SWARM_ID="${SWARM_ID:-reasoning-core-blb-v3}"
SWARM_URL="${SWARM_URL:-http://100.125.221.19:8787}"
GIT_REMOTE="${GIT_REMOTE:-ssh://tadej@ropot-1/home/tadej/workspace/reasoning-core}"
SSH_COORD="${SSH_COORD:-tadej@ropot-1}"
HARNESS="${HARNESS:-agy}"            # agy | hermes | manual
BACKEND="${BACKEND:-auto}"           # auto | cuda | rocm | mps | cpu
AGENT_ID="${AGENT_ID:-}"
WORKDIR="${WORKDIR:-}"
CACHE_DIR="${RCORE_CACHE_ROOT:-}"
SWARM_TOKEN="${SWARM_TOKEN:-}"
SWARM_ADMIN_TOKEN="${SWARM_ADMIN_TOKEN:-}"
MODEL_NAME="${MODEL_NAME:-}"
CUDA_INDEX="${CUDA_INDEX:-https://download.pytorch.org/whl/cu124}"
ROCM_INDEX="${ROCM_INDEX:-https://download.pytorch.org/whl/rocm6.2.4}"
CPU_INDEX="${CPU_INDEX:-https://download.pytorch.org/whl/cpu}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
SKIP_ENV=0
SKIP_MCP=0
SKIP_GIT=0
SKIP_TESTS=0
LAUNCH=0
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: scripts/join_swarm_worker.sh [OPTIONS]

Onboard a remote (or local) machine as a worker in the blackboard swarm:
  1) Verifies Tailscale/HTTP reachability to swarmd (/health)
  2) Clones or syncs the repo via SSH and checks out swarm/<swarm_id>/<agent_id>
  3) Configures HF_HOME, RCORE_CACHE_ROOT, UV_CACHE_DIR (storage-safe)
  4) Bootstraps a uv Python virtualenv from pyproject.toml for CUDA/ROCm/MPS/CPU
  5) Registers the worker via agent_register (admin token, loopback, or SSH loopback)
     or validates an existing --token, producing /mcp/t/<token>
  6) Configures Antigravity (agy) or Hermes (hermes) MCP client & writes .swarm-worker.<id>.env
  7) Optionally launches the worker immediately (--launch)

Options:
  --swarm-id ID          Swarm ID (default: reasoning-core-blb-v3)
  --swarm-url URL        Coordinator swarmd URL (default: http://100.125.221.19:8787)
  --agent-id ID          Worker agent ID (default: <harness>-<host>-<rand4>)
  --harness NAME         Worker harness: agy | hermes | manual (default: agy)
  --backend TYPE         Compute backend: auto | cuda | rocm | mps | cpu (default: auto)
  --git-remote URL       Git SSH/HTTPS URL for coordinator repo on ropot-1
                         (default: ssh://tadej@ropot-1/home/tadej/workspace/reasoning-core;
                          Tailscale IP fallback: ssh://tadej@100.125.221.19/home/tadej/workspace/reasoning-core)
  --ssh-coord USER@HOST  Coordinator SSH target for loopback token minting
                         (default: tadej@ropot-1)
  --workdir PATH         Local repo checkout directory (default: current repo or ./reasoning-core)
  --cache-dir PATH       Cache root for HF_HOME & UV_CACHE_DIR
                         (default: /mnt/storage/tadej/reasoning-core-cache if writable, else ~/.cache/reasoning-core)
  --token TOKEN          Pre-minted scoped worker token (swm_...) [env: SWARM_TOKEN]
  --admin-token SECRET   swarmd admin bearer token for remote agent_register [env: SWARM_ADMIN_TOKEN]
  --model NAME           Optional model hint passed to agent_register / harness
  --python VERSION       Python version for uv venv (default: 3.12)
  --cuda-index URL       PyTorch CUDA wheel index (default: https://download.pytorch.org/whl/cu124)
  --rocm-index URL       PyTorch ROCm wheel index (default: https://download.pytorch.org/whl/rocm6.2.4)
  --skip-git             Skip git clone/fetch/branch checkout
  --skip-env             Skip uv virtualenv creation and package install
  --skip-tests           Skip CPU pytest smoke test after env bootstrap
  --skip-mcp             Skip modifying agy/hermes MCP configuration
  --launch               Start the worker loop immediately after onboarding
  --dry-run              Print planned actions without making changes
  -h, --help             Show this help message

Examples:
  # Linux NVIDIA CUDA machine with Antigravity (mints token over SSH loopback):
  ./scripts/join_swarm_worker.sh --harness agy --backend cuda --launch

  # macOS Apple Silicon (MPS) machine with Hermes Agent and pre-minted token:
  ./scripts/join_swarm_worker.sh --harness hermes --backend mps --token swm_xxx

  # Linux AMD ROCm machine using swarmd admin token:
  SWARM_ADMIN_TOKEN=... ./scripts/join_swarm_worker.sh --harness agy --backend rocm
EOF
}

log() { printf '[swarm-join] %s\n' "$*"; }
warn() { printf '[swarm-join] WARN: %s\n' "$*" >&2; }
die() { printf '[swarm-join] ERROR: %s\n' "$*" >&2; exit 1; }

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] '
    printf '%q ' "$@"
    printf '\n'
    return 0
  fi
  "$@"
}

# ---------------------------------------------------------------------------
# Parse CLI arguments
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    --swarm-id)     SWARM_ID="$2"; shift 2 ;;
    --swarm-url)    SWARM_URL="$2"; shift 2 ;;
    --agent-id)     AGENT_ID="$2"; shift 2 ;;
    --harness)      HARNESS="$2"; shift 2 ;;
    --backend)      BACKEND="$2"; shift 2 ;;
    --git-remote)   GIT_REMOTE="$2"; shift 2 ;;
    --ssh-coord)    SSH_COORD="$2"; shift 2 ;;
    --workdir)      WORKDIR="$2"; shift 2 ;;
    --cache-dir)    CACHE_DIR="$2"; shift 2 ;;
    --token)        SWARM_TOKEN="$2"; shift 2 ;;
    --admin-token)  SWARM_ADMIN_TOKEN="$2"; shift 2 ;;
    --model)        MODEL_NAME="$2"; shift 2 ;;
    --python)       PYTHON_VERSION="$2"; shift 2 ;;
    --cuda-index)   CUDA_INDEX="$2"; shift 2 ;;
    --rocm-index)   ROCM_INDEX="$2"; shift 2 ;;
    --skip-git)     SKIP_GIT=1; shift ;;
    --skip-env)     SKIP_ENV=1; shift ;;
    --skip-tests)   SKIP_TESTS=1; shift ;;
    --skip-mcp)     SKIP_MCP=1; shift ;;
    --launch)       LAUNCH=1; shift ;;
    --dry-run)      DRY_RUN=1; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              die "Unknown argument: $1 (use --help)" ;;
  esac
done

SWARM_URL="${SWARM_URL%/}"

case "$HARNESS" in
  agy|hermes|manual) ;;
  *) die "Unsupported --harness '$HARNESS' (expected: agy, hermes, manual)" ;;
esac

case "$BACKEND" in
  auto|cuda|rocm|mps|cpu) ;;
  *) die "Unsupported --backend '$BACKEND' (expected: auto, cuda, rocm, mps, cpu)" ;;
esac

# ---------------------------------------------------------------------------
# Auto-detect backend, hostname, agent_id, workdir, cache_dir
# ---------------------------------------------------------------------------
detect_backend() {
  local os arch
  os="$(uname -s)"
  arch="$(uname -m)"
  if [[ "$os" == "Darwin" ]]; then
    if [[ "$arch" == "arm64" ]]; then
      echo "mps"
    else
      echo "cpu"
    fi
    return
  fi
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    echo "cuda"
    return
  fi
  if [[ -e /dev/kfd ]] || command -v rocm-smi >/dev/null 2>&1; then
    echo "rocm"
    return
  fi
  echo "cpu"
}

if [[ "$BACKEND" == "auto" ]]; then
  BACKEND="$(detect_backend)"
fi

SHORT_HOST="$(hostname -s 2>/dev/null || hostname | cut -d. -f1)"
SHORT_HOST="$(printf '%s' "$SHORT_HOST" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9-' | cut -c1-12)"
[[ -n "$SHORT_HOST" ]] || SHORT_HOST="host"

if [[ -z "$AGENT_ID" ]]; then
  RAND_HEX="$(python3 -c 'import secrets; print(secrets.token_hex(2))' 2>/dev/null || printf '%04x' "$((RANDOM % 65536))")"
  AGENT_ID="${HARNESS}-${SHORT_HOST}-${RAND_HEX}"
fi

BRANCH="swarm/${SWARM_ID}/${AGENT_ID}"
INTEGRATION_BRANCH="swarm/${SWARM_ID}/integration"

if [[ -z "$WORKDIR" ]]; then
  if [[ -f "./pyproject.toml" && -d "./rcore" ]]; then
    WORKDIR="$(pwd)"
  else
    WORKDIR="$(pwd)/reasoning-core"
  fi
fi

if [[ -z "$CACHE_DIR" ]]; then
  if [[ -d "/mnt/storage/tadej/reasoning-core-cache" ]] || { [[ -d "/mnt/storage/tadej" ]] && [[ -w "/mnt/storage/tadej" ]]; }; then
    CACHE_DIR="/mnt/storage/tadej/reasoning-core-cache"
  else
    CACHE_DIR="${XDG_CACHE_HOME:-$HOME/.cache}/reasoning-core"
  fi
fi

HF_HOME_DIR="${HF_HOME:-${CACHE_DIR}/hf}"
UV_CACHE_DIR_PATH="${UV_CACHE_DIR:-${CACHE_DIR}/uv}"

case "$BACKEND" in
  cuda|rocm) RCORE_DEVICE_DEFAULT="cuda:0" ;;
  mps)       RCORE_DEVICE_DEFAULT="mps" ;;
  cpu)       RCORE_DEVICE_DEFAULT="cpu" ;;
esac

log "Swarm:      $SWARM_ID"
log "swarmd URL: $SWARM_URL"
log "Agent ID:   $AGENT_ID (harness=$HARNESS, backend=$BACKEND, device=$RCORE_DEVICE_DEFAULT)"
log "Branch:     $BRANCH"
log "Workdir:    $WORKDIR"
log "Cache root: $CACHE_DIR (HF_HOME=$HF_HOME_DIR)"

# ---------------------------------------------------------------------------
# Step 1: Preflight checks & swarmd reachability
# ---------------------------------------------------------------------------
for bin in git curl python3; do
  command -v "$bin" >/dev/null 2>&1 || die "Required command '$bin' not found on PATH."
done

if [[ "$DRY_RUN" -eq 0 ]]; then
  log "Checking swarmd health at ${SWARM_URL}/health ..."
  HEALTH_JSON="$(curl -fsS --max-time 8 "${SWARM_URL}/health")" || \
    die "Cannot reach ${SWARM_URL}/health. Check Tailscale ('tailscale status') and swarmd."
  log "swarmd healthy: ${HEALTH_JSON}"
else
  log "[dry-run] Would check ${SWARM_URL}/health"
fi

# Disk space hygiene check
if [[ "$DRY_RUN" -eq 0 ]]; then
  mkdir -p "$HF_HOME_DIR" "$UV_CACHE_DIR_PATH"
  AVAIL_KB="$(df -Pk "$CACHE_DIR" | awk 'NR==2 {print $4}')"
  AVAIL_GB="$((AVAIL_KB / 1024 / 1024))"
  if [[ "$AVAIL_GB" -lt 15 ]]; then
    warn "Cache partition ($CACHE_DIR) has only ~${AVAIL_GB} GB free. Point --cache-dir to a larger volume before downloading 2B+ models."
  fi
fi

# ---------------------------------------------------------------------------
# Step 2: Git clone / fetch & create isolated worker branch
# ---------------------------------------------------------------------------
if [[ "$SKIP_GIT" -eq 0 ]]; then
  if [[ ! -d "${WORKDIR}/.git" && ! -f "${WORKDIR}/.git" ]]; then
    log "Cloning ${GIT_REMOTE} -> ${WORKDIR} ..."
    run_cmd git clone "$GIT_REMOTE" "$WORKDIR"
  else
    log "Using existing git repo at ${WORKDIR}"
    if [[ "$DRY_RUN" -eq 0 ]]; then
      if ! git -C "$WORKDIR" remote get-url origin >/dev/null 2>&1; then
        git -C "$WORKDIR" remote add origin "$GIT_REMOTE"
      fi
    fi
  fi

  log "Fetching integration branch (${INTEGRATION_BRANCH}) and checking out ${BRANCH} ..."
  if [[ "$DRY_RUN" -eq 0 ]]; then
    git -C "$WORKDIR" fetch origin "$INTEGRATION_BRANCH" 2>/dev/null || git -C "$WORKDIR" fetch origin main
    if git -C "$WORKDIR" rev-parse --verify --quiet "origin/${INTEGRATION_BRANCH}" >/dev/null; then
      BASE_REF="origin/${INTEGRATION_BRANCH}"
    else
      BASE_REF="origin/main"
    fi
    if git -C "$WORKDIR" rev-parse --verify --quiet "refs/heads/${BRANCH}" >/dev/null; then
      git -C "$WORKDIR" checkout "$BRANCH"
      git -C "$WORKDIR" rebase "$BASE_REF" || warn "Rebase onto ${BASE_REF} had conflicts; resolve manually."
    else
      git -C "$WORKDIR" checkout -b "$BRANCH" "$BASE_REF"
    fi
  else
    log "[dry-run] git -C $WORKDIR fetch origin $INTEGRATION_BRANCH && git -C $WORKDIR checkout -B $BRANCH origin/$INTEGRATION_BRANCH"
  fi
fi

# ---------------------------------------------------------------------------
# Step 3: uv Python environment bootstrap (pyproject.toml check)
# ---------------------------------------------------------------------------
VENV_DIR="${WORKDIR}/.venv"
if [[ "$BACKEND" == "rocm" && -d "${WORKDIR}/.venv-rocm" ]]; then
  VENV_DIR="${WORKDIR}/.venv-rocm"
fi

if [[ "$SKIP_ENV" -eq 0 ]]; then
  if [[ "$DRY_RUN" -eq 0 && ! -f "${WORKDIR}/pyproject.toml" ]]; then
    die "pyproject.toml not found in ${WORKDIR}. Make sure you synced the latest integration branch."
  fi

  if ! command -v uv >/dev/null 2>&1; then
    warn "'uv' not found on PATH. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
    if [[ "$DRY_RUN" -eq 0 ]]; then
      die "Please install uv and re-run (or pass --skip-env to use an existing virtualenv)."
    fi
  fi

  export UV_CACHE_DIR="$UV_CACHE_DIR_PATH"
  export HF_HOME="$HF_HOME_DIR"
  export RCORE_CACHE_ROOT="$CACHE_DIR"

  if [[ ! -d "$VENV_DIR" ]]; then
    log "Creating uv virtualenv at ${VENV_DIR} (Python ${PYTHON_VERSION}) ..."
    run_cmd uv venv --python "$PYTHON_VERSION" "$VENV_DIR"
  else
    log "Reusing existing virtualenv at ${VENV_DIR}"
  fi

  VENV_PY="${VENV_DIR}/bin/python"
  log "Installing PyTorch for backend=${BACKEND} ..."
  case "$BACKEND" in
    cuda)
      run_cmd uv pip install --python "$VENV_PY" torch --index-url "$CUDA_INDEX"
      ;;
    rocm)
      run_cmd uv pip install --python "$VENV_PY" torch --index-url "$ROCM_INDEX"
      ;;
    mps)
      # macOS Apple Silicon MPS wheels are published on default PyPI
      run_cmd uv pip install --python "$VENV_PY" torch
      ;;
    cpu)
      run_cmd uv pip install --python "$VENV_PY" torch --index-url "$CPU_INDEX"
      ;;
  esac

  log "Installing reasoning-core + dev requirements from pyproject.toml ..."
  run_cmd uv pip install --python "$VENV_PY" -e "${WORKDIR}[dev]"

  if [[ "$DRY_RUN" -eq 0 ]]; then
    log "Verifying PyTorch / backend availability ..."
    "$VENV_PY" -c "
import torch, transformers
print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(),
      'mps:', hasattr(torch.backends, 'mps') and torch.backends.mps.is_available(),
      'transformers:', transformers.__version__)
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}:', torch.cuda.get_device_name(i))
"
    if [[ "$SKIP_TESTS" -eq 0 ]]; then
      log "Running CPU unit test smoke check (pytest tests/ -q) ..."
      (cd "$WORKDIR" && CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" "$VENV_PY" -m pytest tests/ -q)
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Step 4: Register worker (agent_register) & obtain scoped SWARM_TOKEN
# ---------------------------------------------------------------------------
HARNESS_REG="antigravity"
if [[ "$HARNESS" == "hermes" ]]; then
  HARNESS_REG="hermes"
elif [[ "$HARNESS" == "manual" ]]; then
  HARNESS_REG="custom"
fi

register_payload() {
  python3 - "$SWARM_ID" "$AGENT_ID" "$HARNESS_REG" "$WORKDIR" "$BRANCH" "$MODEL_NAME" <<'PY'
import json, sys
swarm_id, agent_id, harness, workdir, branch, model = sys.argv[1:7]
args = {
    "swarm_id": swarm_id,
    "agent_id": agent_id,
    "harness": harness,
    "role": "worker",
    "worktree_path": workdir,
    "branch": branch,
}
if model:
    args["model"] = model
print(json.dumps({
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "agent_register", "arguments": args},
}))
PY
}

extract_token_from_mcp() {
  python3 -c '
import json, sys
raw = sys.stdin.read()
resp = json.loads(raw)
if "error" in resp:
    raise SystemExit(f"MCP error: {resp[\"error\"]}")
result = resp.get("result", {})
if result.get("isError"):
    raise SystemExit(f"Tool error: {result}")
text = result["content"][0]["text"]
data = json.loads(text)
tok = data.get("token")
if not tok:
    raise SystemExit(f"No token in agent_register response: {data}")
print(tok)
'
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  if [[ -z "$SWARM_TOKEN" ]]; then
    PAYLOAD="$(register_payload)"
    log "[dry-run] Would call agent_register with payload: ${PAYLOAD}"
  else
    log "[dry-run] Would validate provided SWARM_TOKEN against ${SWARM_URL}/mcp/t/<token>"
  fi
  SWARM_TOKEN="swm_DRY_RUN_TOKEN"
elif [[ -z "$SWARM_TOKEN" ]]; then
  PAYLOAD="$(register_payload)"
  if [[ -n "$SWARM_ADMIN_TOKEN" ]]; then
    log "Registering '${AGENT_ID}' via ${SWARM_URL}/mcp (admin bearer token) ..."
    MCP_RESP="$(curl -fsS -X POST "${SWARM_URL}/mcp" \
      -H "Authorization: Bearer ${SWARM_ADMIN_TOKEN}" \
      -H "Content-Type: application/json" \
      -H "Accept: application/json, text/event-stream" \
      -d "$PAYLOAD")"
    SWARM_TOKEN="$(printf '%s' "$MCP_RESP" | extract_token_from_mcp)"
  elif [[ "$SWARM_URL" == http://127.0.0.1:* || "$SWARM_URL" == http://localhost:* ]]; then
    log "Registering '${AGENT_ID}' via local loopback ${SWARM_URL}/mcp ..."
    MCP_RESP="$(curl -fsS -X POST "${SWARM_URL}/mcp" \
      -H "Content-Type: application/json" \
      -H "Accept: application/json, text/event-stream" \
      -d "$PAYLOAD")"
    SWARM_TOKEN="$(printf '%s' "$MCP_RESP" | extract_token_from_mcp)"
  else
    log "Minting scoped worker token via coordinator SSH loopback (${SSH_COORD} -> 127.0.0.1:8787/mcp) ..."
    MCP_RESP="$(printf '%s' "$PAYLOAD" | ssh -o BatchMode=yes -o ConnectTimeout=10 "$SSH_COORD" \
      'curl -fsS -X POST http://127.0.0.1:8787/mcp -H "Content-Type: application/json" -H "Accept: application/json, text/event-stream" --data-binary @-')" || \
      die "Failed to mint token via SSH (${SSH_COORD}). Either pass --token <swm_...>, pass --admin-token <secret>, or verify SSH key auth to ${SSH_COORD}."
    SWARM_TOKEN="$(printf '%s' "$MCP_RESP" | extract_token_from_mcp)"
  fi
fi

SWARM_MCP_URL="${SWARM_URL}/mcp/t/${SWARM_TOKEN}"

if [[ "$DRY_RUN" -eq 0 ]]; then
  log "Verifying scoped token against ${SWARM_URL}/mcp/t/<token> ..."
  BRIEF_CHECK="$(curl -fsS -X POST "$SWARM_MCP_URL" \
    -H "Content-Type: application/json" \
    -H "Accept: application/json, text/event-stream" \
    -d "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"blackboard_brief\",\"arguments\":{\"swarm_id\":\"${SWARM_ID}\"}}}")" || \
    die "Scoped token verification failed against ${SWARM_URL}/mcp/t/<token>."
  printf '%s' "$BRIEF_CHECK" | python3 -c '
import json, sys
resp = json.loads(sys.stdin.read())
res = resp.get("result", {})
if res.get("isError"):
    raise SystemExit(f"blackboard_brief error: {res}")
data = json.loads(res["content"][0]["text"])
print("[swarm-join] Token verified! Ready subtasks:", len(data.get("ready_subtasks", [])), "Counts:", data.get("subtask_counts"))
'
fi

# ---------------------------------------------------------------------------
# Step 5: Persist worker env file (chmod 600, gitignored)
# ---------------------------------------------------------------------------
ENV_FILE="${WORKDIR}/.swarm-worker.${AGENT_ID}.env"
if [[ "$DRY_RUN" -eq 0 ]]; then
  umask 077
  cat > "$ENV_FILE" <<EOF
# Generated by scripts/join_swarm_worker.sh — DO NOT COMMIT (gitignored)
export SWARM_ID="${SWARM_ID}"
export SWARM_URL="${SWARM_URL}"
export SWARM_AGENT_ID="${AGENT_ID}"
export SWARM_TOKEN="${SWARM_TOKEN}"
export SWARM_MCP_URL="${SWARM_MCP_URL}"
export SWARM_BRANCH="${BRANCH}"
export SWARM_WORKTREE="${WORKDIR}"
export RCORE_CACHE_ROOT="${CACHE_DIR}"
export HF_HOME="${HF_HOME_DIR}"
export UV_CACHE_DIR="${UV_CACHE_DIR_PATH}"
export RCORE_DEVICE="${RCORE_DEVICE_DEFAULT}"
EOF
  if [[ "$BACKEND" == "rocm" ]]; then
    echo 'export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-10.3.0}"' >> "$ENV_FILE"
  fi
  chmod 600 "$ENV_FILE"
  log "Saved worker environment (0600) to ${ENV_FILE}"
else
  log "[dry-run] Would write ${ENV_FILE} (chmod 600)"
fi

# ---------------------------------------------------------------------------
# Step 6: Configure Antigravity (agy) or Hermes (hermes) MCP server
# ---------------------------------------------------------------------------
if [[ "$SKIP_MCP" -eq 0 ]]; then
  if [[ "$HARNESS" == "agy" ]]; then
    if command -v agy >/dev/null 2>&1; then
      log "Configuring Antigravity MCP server 'swarm-coordinator' -> /mcp/t/<token> ..."
      run_cmd agy mcp add swarm-coordinator "$SWARM_MCP_URL"
    else
      warn "'agy' CLI not found on PATH. Once installed, run:"
      echo "  agy mcp add swarm-coordinator \"${SWARM_MCP_URL}\""
    fi
  elif [[ "$HARNESS" == "hermes" ]]; then
    if command -v hermes >/dev/null 2>&1; then
      log "Configuring Hermes MCP server 'swarm_coordinator' -> /mcp/t/<token> ..."
      run_cmd hermes mcp add swarm_coordinator "$SWARM_MCP_URL"
      if [[ "$DRY_RUN" -eq 0 ]]; then
        hermes mcp test swarm_coordinator || warn "hermes mcp test returned non-zero; check ~/.hermes/config.yaml"
      fi
    else
      warn "'hermes' CLI not found on PATH. Add to ~/.hermes/config.yaml:"
      cat <<EOF
mcp_servers:
  swarm_coordinator:
    url: "${SWARM_MCP_URL}"
EOF
    fi
  fi
fi

# ---------------------------------------------------------------------------
# Step 7: Worker prompt & optional immediate launch
# ---------------------------------------------------------------------------
WORKER_PROMPT="You are remote swarm worker '${AGENT_ID}' in swarm '${SWARM_ID}' (backend=${BACKEND}, device=${RCORE_DEVICE_DEFAULT}). Working tree: ${WORKDIR} (branch: ${BRANCH}). Follow the swarm-worker skill loop using the blackboard MCP tools: 1) Call blackboard_brief('${SWARM_ID}') to inspect announcements, assignments, and ready subtasks. 2) Before starting each task, sync your branch with 'git fetch origin ${INTEGRATION_BRANCH} && git rebase origin/${INTEGRATION_BRANCH}'. 3) Call subtask_claim('${SWARM_ID}') to atomically claim one ready task (stop cleanly if none). 4) Acquire leases with lease_acquire before editing shared files. 5) Implement/run the task using ${VENV_DIR}/bin/python (respecting HF_HOME=${HF_HOME_DIR}) and run local CPU tests (CUDA_VISIBLE_DEVICES='' ${VENV_DIR}/bin/python -m pytest tests/ -q). 6) Commit cleanly on ${BRANCH}, PUSH to coordinator via 'git push origin HEAD:refs/heads/${BRANCH}' BEFORE submitting, then call subtask_submit('${SWARM_ID}', subtask_id, branch='${BRANCH}', commit_sha=\$(git rev-parse HEAD), summary=...). 7) Post progress/blocker notes with note_post, send agent_heartbeat before long GPU runs, and repeat until no ready subtasks remain."

if [[ "$LAUNCH" -eq 1 ]]; then
  if [[ "$DRY_RUN" -eq 0 ]]; then
    # shellcheck disable=SC1090
    source "$ENV_FILE"
  fi
  if [[ "$HARNESS" == "agy" ]]; then
    command -v agy >/dev/null 2>&1 || die "--launch requested for agy, but 'agy' is not on PATH."
    ARGS=(agy -p "$WORKER_PROMPT" --mode accept-edits --output-format stream-json)
    [[ -n "$MODEL_NAME" ]] && ARGS+=(--model "$MODEL_NAME")
    log "Launching Antigravity worker in ${WORKDIR} ..."
    if [[ "$DRY_RUN" -eq 0 ]]; then
      cd "$WORKDIR"
      exec "${ARGS[@]}"
    else
      run_cmd "${ARGS[@]}"
    fi
  elif [[ "$HARNESS" == "hermes" ]]; then
    command -v hermes >/dev/null 2>&1 || die "--launch requested for hermes, but 'hermes' is not on PATH."
    ARGS=(hermes chat -q "$WORKER_PROMPT" --oneshot --format stream-json --yolo -s swarm-worker --in "$WORKDIR")
    [[ -n "$MODEL_NAME" ]] && ARGS+=(-m "$MODEL_NAME")
    log "Launching Hermes worker in ${WORKDIR} ..."
    if [[ "$DRY_RUN" -eq 0 ]]; then
      exec "${ARGS[@]}"
    else
      run_cmd "${ARGS[@]}"
    fi
  else
    log "--launch ignored for --harness manual."
  fi
fi

cat <<EOF

===============================================================================
Onboarding complete for remote worker '${AGENT_ID}'!
===============================================================================
  Env file:   ${ENV_FILE}
  Branch:     ${BRANCH}
  Virtualenv: ${VENV_DIR}
  Dashboard:  ${SWARM_URL}/swarms/${SWARM_ID}

Load environment in your shell:
  source "${ENV_FILE}"

Remember to push your branch BEFORE calling subtask_submit:
  git push origin HEAD:refs/heads/${BRANCH}

To launch this worker now:
EOF

if [[ "$HARNESS" == "agy" ]]; then
  echo "  cd \"${WORKDIR}\" && source \"${ENV_FILE}\" && agy -p \"${WORKER_PROMPT}\" --mode accept-edits"
elif [[ "$HARNESS" == "hermes" ]]; then
  echo "  source \"${ENV_FILE}\" && hermes chat -q \"${WORKER_PROMPT}\" --oneshot --yolo -s swarm-worker --in \"${WORKDIR}\""
else
  echo "  cd \"${WORKDIR}\" && source \"${ENV_FILE}\""
fi
