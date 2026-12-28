#!/usr/bin/env bash
# Reusable GPU[1] Pueue wrapper with pre-flight idle guard.
# Usage:
#   bash scripts/gpu1_pueue_run.sh <cmd> [args...]
#   bash scripts/gpu1_pueue_run.sh --dry-check
set -euo pipefail

export HF_HOME=/mnt/storage/tadej/reasoning-core-cache/hf
export TMPDIR=/mnt/storage/tadej/reasoning-core-cache/tmp
export HIP_VISIBLE_DEVICES=1

VRAM_THRESHOLD_BYTES=1610612736 # 1.5 GiB
UTIL_THRESHOLD_PCT=10
POLL_INTERVAL_SEC=30
LOG_EVERY_LOOPS=10 # 10 * 30s = 5 min

probe_gpu1() {
    local smi_out
    smi_out="$(rocm-smi --showuse --showmeminfo vram 2>/dev/null || true)"
    VRAM_USED_BYTES="$(printf '%s\n' "$smi_out" | awk -F: '/^GPU\[1\].*VRAM Total Used Memory \(B\)/ {gsub(/[^0-9]/, "", $NF); print $NF; exit}')"
    GPU1_USE="$(printf '%s\n' "$smi_out" | awk -F: '/^GPU\[1\].*GPU use \(%\)/ {gsub(/[^0-9]/, "", $NF); print $NF; exit}')"
    # Exclude self ($$) and parent ($PPID) from pgrep matches.
    EXP17_PIDS="$(pgrep -f '[r]un_exp17_wikidata_compression|[b]uild_wikidata_dataset' 2>/dev/null | grep -vxE "$$|${PPID}" | tr '\n' ' ' | sed 's/[[:space:]]*$//' || true)"

    if [[ -z "${VRAM_USED_BYTES}" || -z "${GPU1_USE}" ]]; then
        PARSE_OK=0
        IS_BUSY=1
        return
    fi
    PARSE_OK=1
    if (( VRAM_USED_BYTES > VRAM_THRESHOLD_BYTES || GPU1_USE > UTIL_THRESHOLD_PCT )) || [[ -n "${EXP17_PIDS}" ]]; then
        IS_BUSY=1
    else
        IS_BUSY=0
    fi
}

if [[ "${1:-}" == "--dry-check" ]]; then
    probe_gpu1
    status="free"
    if (( IS_BUSY != 0 )); then
        status="busy"
    fi
    echo "[gpu1_pueue_run] dry-check: parse_ok=${PARSE_OK} vram_used_bytes=${VRAM_USED_BYTES:-NA} gpu1_use_pct=${GPU1_USE:-NA} exp17_pids='${EXP17_PIDS}' status=${status}"
    exit 0
fi

if [[ $# -eq 0 ]]; then
    echo "Usage: bash scripts/gpu1_pueue_run.sh [--dry-check | <cmd> [args...]]" >&2
    exit 2
fi

loop=0
while true; do
    probe_gpu1
    if (( IS_BUSY == 0 )); then
        echo "[$(date -Is)] [gpu1_pueue_run] GPU[1] free — launching: $*"
        exec "$@"
    fi
    if (( loop % LOG_EVERY_LOOPS == 0 )); then
        echo "[$(date -Is)] [gpu1_pueue_run] waiting for GPU[1] (parse_ok=${PARSE_OK}, vram_used_bytes=${VRAM_USED_BYTES:-NA}, gpu1_use_pct=${GPU1_USE:-NA}, exp17_pids='${EXP17_PIDS}')"
    fi
    loop=$((loop + 1))
    sleep "${POLL_INTERVAL_SEC}"
done
