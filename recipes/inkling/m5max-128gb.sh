#!/usr/bin/env bash
# Inkling-2-Mini on Apple M5 Max 128 GB (Metal 4, 100% resident in unified RAM).
#
# Build:
#   make -j
#
# Modes (set MODE=...):
#   MODE=lossless  (default) 100% resident official NVFP4/MXFP8 MoE + FP8 global KV
#   MODE=fast-fp8  Opt-in lossy speed tier (NVFP4 dense/head)
#   MODE=kv-int4   Opt-in lossy 4-bit SealKV (--kv-int4) for ultra-long / high-concurrency serving
#
# Safe DRY guarantee: DRY is OFF (0.0) by default — DRY penalizes repeated variable names in
# long code generation (e.g. turning `paths` into `paths17`). Only opt in for prose workloads.
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Inkling-2-Mini}"
DFLASH2_DIR="${DFLASH2_DIR:-./Inkling-2-Mini-DFlash2}"
DRAFT_K="${DRAFT_K:-7}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-4}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-1.0}"
DEFAULT_MIN_P="${DEFAULT_MIN_P:-0.0}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
MAX_CHUNK="${MAX_CHUNK:-4096}"
MODE="${MODE:-lossless}"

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
)

if [[ -n "${DFLASH2_DIR}" && -d "${DFLASH2_DIR}" ]]; then
    ARGS+=(--dflash2 "${DFLASH2_DIR}" --draft-k "${DRAFT_K}")
fi

case "${MODE}" in
    lossless) ;;
    fast-fp8) ARGS+=(--fast-fp8) ;;
    kv-int4) ARGS+=(--kv-int4) ;;
    *)
        echo "Error: unknown MODE='${MODE}' (expected: lossless | fast-fp8 | kv-int4)" >&2
        exit 1
        ;;
esac

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
