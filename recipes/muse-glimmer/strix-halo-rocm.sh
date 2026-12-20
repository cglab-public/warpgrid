#!/usr/bin/env bash
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Muse-Glimmer-1.5-30B-NVFP4}"
DFLASH2_DIR="${DFLASH2_DIR:-./Muse-Glimmer-1.5-30B-NVFP4-assistant}"
DRAFT_K="${DRAFT_K:-3}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-4}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"
DEFAULT_TEMP="${DEFAULT_TEMP:-0.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-1.0}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
MAX_CHUNK="${MAX_CHUNK:-2048}"
MODE="${MODE:-lossless}"

if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
    export HSA_OVERRIDE_GFX_VERSION
fi

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Muse-Glimmer-1.5}"
    --port "${PORT}"
    --dashboard
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
    --max-chunk "${MAX_CHUNK}"
)

if [[ -n "${DFLASH2_DIR}" && -d "${DFLASH2_DIR}" ]]; then
    ARGS+=(--dflash2 "${DFLASH2_DIR}" --draft-k "${DRAFT_K}")
fi

case "${MODE}" in
    lossless) ;;
    *)
        echo "Error: unknown MODE='${MODE}' (expected: lossless)" >&2
        exit 1
        ;;
esac

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
