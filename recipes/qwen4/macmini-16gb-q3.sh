#!/usr/bin/env bash
# Qwen4-35B-A3B (Q3_G32_SYM_FP8, 3.25 bpw) on 16 GB Apple Silicon Macs (M4 Mac mini / M3-M5 MacBooks).
#
# Recommended 16 GB recipe: cos=0.986 vs NVFP4, 5/5 XML tool-call gate PASS (zero dropped tool calls),
# 131K context (2.64 GiB KV) with 5,218/10,240 experts (6.21 GiB) hot in wired Metal LRU pool, ~1.2 s cold load,
# 85.1 tok/s Depth-First lossless prefill (8.6x faster than --no-hybrid swap), and 14-17+ tok/s warm decode.
# Set MAX_SEQ_LEN=16384 for 7,113/10,240 experts (8.47 GiB, 69.5% resident) if you don't need 131K context.
#
# Build:
#   make -j
#
# Prepare weights (download pre-quantized checkpoint OR quantize locally):
#   hf download cglab-org/Qwen4-35B-A3B-Q3-warpgrid --local-dir ./Qwen4-35B-A3B-Q3
#   # OR locally from NVFP4:
#   uv run --with numpy python3 scripts/qwen4/quantize_q3.py --src ./Qwen4-35B-A3B-NVFP4 --dst ./Qwen4-35B-A3B-Q3
#
# Usage:
#   MODEL_DIR=./Qwen4-35B-A3B-Q3 ./recipes/qwen4/macmini-16gb-q3.sh
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Qwen4-35B-A3B-Q3}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-1}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-131072}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-0.95}"
DEFAULT_TOP_K="${DEFAULT_TOP_K:-20}"
DEFAULT_MIN_P="${DEFAULT_MIN_P:-0.0}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
MODE="${MODE:-lossless}" # lossless | fast-fp8
SSD_CACHE_DIR="${SSD_CACHE_DIR-${HOME}/.cache/warpgrid-ssd}"
SSD_CACHE_GB="${SSD_CACHE_GB:-4}"

ARGS=(
    --model "${MODEL_DIR}"
    --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B}"
    --max-slots "${MAX_SLOTS}"
    --max-seq-len "${MAX_SEQ_LEN}"
    --default-temp "${DEFAULT_TEMP}"
    --default-top-p "${DEFAULT_TOP_P}"
    --default-top-k "${DEFAULT_TOP_K}"
    --default-min-p "${DEFAULT_MIN_P}"
    --dry-multiplier "${DRY_MULTIPLIER}"
    --loop-action "${LOOP_ACTION}"
    --port "${PORT}"
    --dashboard
)

if [[ "${MODE}" == "fast-fp8" ]]; then
    ARGS+=(--fast-fp8)
fi

if [[ -n "${SSD_CACHE_DIR}" ]]; then
    mkdir -p "${SSD_CACHE_DIR}"
    ARGS+=(--ssd-cache "${SSD_CACHE_DIR}" --ssd-cache-gb "${SSD_CACHE_GB}")
fi

exec "${WARPGRID_BIN}" "${ARGS[@]}" "$@"
