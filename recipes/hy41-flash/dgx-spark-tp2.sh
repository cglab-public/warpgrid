#!/usr/bin/env bash
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Hy4.1-flash-INT4}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.10:29500}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-4}"
MAX_SEQ="${MAX_SEQ:-${MAX_SEQ_LEN:-262144}}"
MAX_CHUNK="${MAX_CHUNK:-1024}"
KV_DTYPE="${KV_DTYPE:-fp8}"
DRAFT_K="${DRAFT_K:-5}"
RESERVE_ANSWER_TOKENS="${RESERVE_ANSWER_TOKENS:-128}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
RANK_CACHE_DIR="${RANK_CACHE_DIR:-}"

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0,rocep1s0f1}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
if [[ -n "${WARPGRID_NCCL_LIB:-}" ]]; then
    export WARPGRID_NCCL_LIB
fi

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Hy4.1-flash-INT4}"
    --tp-size 2
    --tp-rank "${TP_RANK}"
    --tp-master "${TP_MASTER}"
    --max-slots "${MAX_SLOTS}"
    --max-seq "${MAX_SEQ}"
    --max-chunk "${MAX_CHUNK}"
    --kv-dtype "${KV_DTYPE}"
    --draft-k "${DRAFT_K}"
    --reserve-answer-tokens "${RESERVE_ANSWER_TOKENS}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
)

if [[ -n "${RANK_CACHE_DIR}" ]]; then
    mkdir -p "${RANK_CACHE_DIR}"
    ARGS+=(--rank-cache "${RANK_CACHE_DIR}")
fi

if [[ "${TP_RANK}" == "0" ]]; then
    ARGS+=(
        --host "${HOST}"
        --port "${PORT}"
        --dashboard
    )
fi

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
