#!/usr/bin/env bash
# Inkling-2-Mini-Q3 on Apple M4 Mac mini 16 GB (131K context in 1.56 GiB KV via --kv-int4 + --ssd-cache).
#
# Download weights:
#   hf download cglab-org/Inkling-2-Mini-Q3-warpgrid --local-dir ./Inkling-2-Mini-Q3
#   hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2
#
# Optional macOS wired-memory tuning (recommended on 16 GB Macs):
#   sudo sysctl -w iogpu.wired_limit_mb=14336
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Inkling-2-Mini-Q3}"
DFLASH2_DIR="${DFLASH2_DIR:-./Inkling-2-Mini-DFlash2}"
DRAFT_K="${DRAFT_K:-7}"
SSD_CACHE_DIR="${SSD_CACHE_DIR:-${HOME}/.cache/warpgrid-ssd}"
SSD_CACHE_GB="${SSD_CACHE_GB:-12}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-1}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-1.0}"
DEFAULT_MIN_P="${DEFAULT_MIN_P:-0.0}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
MAX_CHUNK="${MAX_CHUNK:-512}"

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Inkling-2-Mini}"
    --port "${PORT}"
    --dashboard
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
    --default-min-p "${DEFAULT_MIN_P}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
    --max-chunk "${MAX_CHUNK}"
    --kv-int4
    --low-mem
    --no-hybrid
    --no-vision
    --ssd-cache "${SSD_CACHE_DIR}"
    --ssd-cache-gb "${SSD_CACHE_GB}"
)

if [[ -n "${DFLASH2_DIR}" && -d "${DFLASH2_DIR}" ]]; then
    ARGS+=(--dflash2 "${DFLASH2_DIR}" --draft-k "${DRAFT_K}")
fi

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
