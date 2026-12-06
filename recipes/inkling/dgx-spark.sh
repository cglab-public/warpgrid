#!/usr/bin/env bash
# Inkling-2-Mini on 1x NVIDIA DGX Spark (GB10, sm_121a, 128 GB unified memory).
#
# Build:
#   make -j ARCH=sm_121a
#
# Usage:
#   ./recipes/inkling/dgx-spark.sh
#   MODE=fast-fp8 ./recipes/inkling/dgx-spark.sh
#
# Speed tiers (set MODE=...):
#   MODE=lossless  (default) Official NVFP4/MXFP8 MoE + BF16/FP8 dense & head
#   MODE=fast-fp8  Opt-in lossy: NVFP4 dense/head/drafter/MoE-L20..23 + FP8 KV
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Inkling-2-Mini}"
DFLASH2_DIR="${DFLASH2_DIR:-./Inkling-2-Mini-DFlash2}"
DRAFT_K="${DRAFT_K:-7}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-8}"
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
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
    --default-min-p "${DEFAULT_MIN_P}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
    --max-chunk "${MAX_CHUNK}"
    --port "${PORT}"
    --dashboard
)

if [[ -n "${DFLASH2_DIR}" && -d "${DFLASH2_DIR}" ]]; then
    ARGS+=(--dflash2 "${DFLASH2_DIR}" --draft-k "${DRAFT_K}")
fi

case "${MODE}" in
    lossless) ;;
    fast-fp8) ARGS+=(--fast-fp8) ;;
    *)
        echo "Error: unknown MODE='${MODE}' (expected: lossless | fast-fp8)" >&2
        exit 1
        ;;
esac

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
