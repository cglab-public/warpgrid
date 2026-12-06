#!/usr/bin/env bash
# Qwen4-35B-A3B on NVIDIA RTX PRO 6000 Blackwell (96 GiB GDDR7, sm_120a, e.g. AWS g7e.4xlarge).
#
# Build:
#   make -j ARCH=sm_120a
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
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-8}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"
MAX_CHUNK="${MAX_CHUNK:-2048}"
MODE="${MODE:-lossless}"

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
    --port "${PORT}"
    --dashboard
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --max-chunk "${MAX_CHUNK}"
)

if [[ -n "${DFLASH2_DIR}" && -d "${DFLASH2_DIR}" ]]; then
    ARGS+=(--dflash2 "${DFLASH2_DIR}" --draft-k "${DRAFT_K}")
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
