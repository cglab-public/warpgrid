#!/usr/bin/env bash
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Hy4.1-flash-FITQ2-3.05bpw}"

exec "${WARPGRID_BIN}" \
    --model "${MODEL_DIR}" \
    --served-model-name "${SERVED_MODEL_NAME:-Hy4.1-flash-FITQ2}" \
    --host "${HOST:-0.0.0.0}" \
    --port "${PORT:-8888}" \
    --max-slots "${MAX_SLOTS:-4}" \
    --max-seq "${MAX_SEQ:-262144}" \
    --max-chunk "${MAX_CHUNK:-2048}" \
    --kv-dtype "${KV_DTYPE:-fp8}" \
    --draft-k "${DRAFT_K:-3}" \
    --reserve-answer-tokens "${RESERVE_ANSWER_TOKENS:-128}" \
    "$@"
