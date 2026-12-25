#!/usr/bin/env bash
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Hy4.1-flash-FITQ2-3.05bpw}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-4}"
MAX_SEQ="${MAX_SEQ:-${MAX_SEQ_LEN:-262144}}"
MAX_CHUNK="${MAX_CHUNK:-1024}"
KV_DTYPE="${KV_DTYPE:-fp8}"
DRAFT_K="${DRAFT_K:-4}"
RESERVE_ANSWER_TOKENS="${RESERVE_ANSWER_TOKENS:-128}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Hy4.1-flash-FITQ2}"
    --host "${HOST}"
    --port "${PORT}"
    --dashboard
    --max-slots "${MAX_SLOTS}"
    --max-seq "${MAX_SEQ}"
    --max-chunk "${MAX_CHUNK}"
    --kv-dtype "${KV_DTYPE}"
    --draft-k "${DRAFT_K}"
    --reserve-answer-tokens "${RESERVE_ANSWER_TOKENS}"
    --dry-multiplier "${DRY_MULTIPLIER}"
)

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
