#!/usr/bin/env bash
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Muse-Glimmer-1.5-30B-NVFP4}"
DFLASH2_DIR="${DFLASH2_DIR:-./Muse-Glimmer-1.5-30B-NVFP4-assistant}"
DRAFT_K="${DRAFT_K:-15}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.59:29500}"
PORT="${PORT:-8888}"
CTX_PROFILE="${CTX_PROFILE:-quarter}"

case "${CTX_PROFILE}" in
    quarter|262k|262144)
        DEFAULT_SEQ_LEN=262144
        DEFAULT_SLOTS=16
        ;;
    half|524k|524288)
        DEFAULT_SEQ_LEN=524288
        DEFAULT_SLOTS=8
        ;;
    full|1m|1048576)
        DEFAULT_SEQ_LEN=1048576
        DEFAULT_SLOTS=8
        ;;
    *)
        echo "Error: unknown CTX_PROFILE='${CTX_PROFILE}' (expected: quarter|262k | half|524k | full|1m)" >&2
        exit 1
        ;;
esac

MAX_SLOTS="${MAX_SLOTS:-${DEFAULT_SLOTS}}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-${MAX_SEQ:-${DEFAULT_SEQ_LEN}}}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-0.95}"
DEFAULT_TOP_K="${DEFAULT_TOP_K:-64}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
MAX_CHUNK="${MAX_CHUNK:-2048}"
MODE="${MODE:-lossless}"

export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
if [[ -n "${WARPGRID_NCCL_LIB:-}" ]]; then
    export WARPGRID_NCCL_LIB
fi

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Muse-Glimmer-1.5}"
    --tp-size 2
    --tp-rank "${TP_RANK}"
    --tp-master "${TP_MASTER}"
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
    --default-top-k "${DEFAULT_TOP_K}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
    --max-chunk "${MAX_CHUNK}"
)

if [[ "${DRAFT_K}" == "0" ]]; then
    ARGS+=(--draft-k 0)
elif [[ "${DRAFT_K}" -gt 0 && -n "${DFLASH2_DIR}" && -d "${DFLASH2_DIR}" ]]; then
    ARGS+=(--dflash2 "${DFLASH2_DIR}" --draft-k "${DRAFT_K}")
fi

if [[ "${TP_RANK}" == "0" ]]; then
    ARGS+=(--port "${PORT}" --dashboard)
fi

case "${MODE}" in
    lossless) ;;
    *)
        echo "Error: unknown MODE='${MODE}' (expected: lossless)" >&2
        exit 1
        ;;
esac

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
