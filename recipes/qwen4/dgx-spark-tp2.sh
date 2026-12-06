#!/usr/bin/env bash
# Qwen4-35B-A3B on 2x NVIDIA DGX Spark (GB10, sm_121a) with TP=2 over 200GbE RoCE RDMA.
#
# Build (on both nodes):
#   make -j ARCH=sm_121a
#
# Usage:
#   # On Worker (Rank 1):
#   TP_RANK=1 TP_MASTER=192.168.100.59:29500 ./recipes/qwen4/dgx-spark-tp2.sh
#
#   # On Master (Rank 0, serves OpenAI API on :8888):
#   TP_RANK=0 TP_MASTER=192.168.100.59:29500 ./recipes/qwen4/dgx-spark-tp2.sh
#
# Speed tiers (set MODE=...):
#   MODE=lossless     (default) Lossless checkpoint weights + BF16 dense/head/KV
#   MODE=draft-nvfp4  Opt-in: NVFP4 DFlash2 drafter + draft LM head (target stays lossless)
#   MODE=fast-fp8     Opt-in lossy: NVFP4 dense/HC/shared/LM-head + drafter + FP8 KV
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Qwen4-35B-A3B-NVFP4}"
DFLASH2_DIR="${DFLASH2_DIR:-./Qwen4-35B-A3B-Dflash2}"
DRAFT_K="${DRAFT_K:-7}"
TP_RANK="${TP_RANK:-0}"
TP_MASTER="${TP_MASTER:-192.168.100.59:29500}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-4}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-0.95}"
DEFAULT_TOP_K="${DEFAULT_TOP_K:-20}"
DEFAULT_MIN_P="${DEFAULT_MIN_P:-0.0}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
MAX_CHUNK="${MAX_CHUNK:-4096}"
MODE="${MODE:-lossless}"

# RoCE / NCCL transport (adjust interface/HCA names to match `ip -br a` and `ibv_devinfo`)
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-enp1s0f0np0}"
export NCCL_IB_HCA="${NCCL_IB_HCA:-rocep1s0f0}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
# If libnccl.so.2 is not on default linker paths, point WARPGRID_NCCL_LIB directly at it:
# export WARPGRID_NCCL_LIB=/usr/lib/aarch64-linux-gnu/libnccl.so.2
if [[ -n "${WARPGRID_NCCL_LIB:-}" ]]; then
    export WARPGRID_NCCL_LIB
fi

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
    --tp-size 2
    --tp-rank "${TP_RANK}"
    --tp-master "${TP_MASTER}"
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
    --default-top-k "${DEFAULT_TOP_K}"
    --default-min-p "${DEFAULT_MIN_P}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
    --max-chunk "${MAX_CHUNK}"
)

if [[ -n "${DFLASH2_DIR}" && -d "${DFLASH2_DIR}" ]]; then
    ARGS+=(--dflash2 "${DFLASH2_DIR}" --draft-k "${DRAFT_K}")
fi

if [[ "${TP_RANK}" == "0" ]]; then
    ARGS+=(--port "${PORT}" --dashboard)
fi

case "${MODE}" in
    lossless) ;;
    draft-nvfp4) ARGS+=(--draft-nvfp4) ;;
    fast-fp8) ARGS+=(--fast-fp8) ;;
    *)
        echo "Error: unknown MODE='${MODE}' (expected: lossless | draft-nvfp4 | fast-fp8)" >&2
        exit 1
        ;;
esac

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
