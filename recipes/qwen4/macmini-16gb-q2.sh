#!/usr/bin/env bash
# Qwen4-35B-A3B-Q2 (100%-RAM-Resident Q2_G32_SYM_FP8 + NVFP4 dense) on Apple M4 Mac mini 16 GB.
#
# Memory layout (10.43 GiB total wired footprint, cold_moe=0, nvme_ple=1):
#   - 1.52 GiB NVFP4 dense weights (embed, lm_head, attention, DeltaNet, shared experts)
#   - 8.44 GiB Q2_G32_SYM_FP8 routed MoE experts (all 40 layers, 10,240 experts in RAM)
#   - ~0.47 GiB KV cache + scratch
#   - 19.07 GiB FP8 PLE n-gram shards stay on NVMe (symlinked, streamed via pread())
#
# Step 1 (one-time offline quantization from RadixArk/Qwen4-35B-A3B-NVFP4):
#   QUANTIZE=1 SRC_MODEL_DIR=./Qwen4-35B-A3B-NVFP4 ./recipes/qwen4/macmini-16gb-q2.sh
#   # Or run directly:
#   uv run --with numpy python3 scripts/qwen4/quantize_q2.py \
#     --src ./Qwen4-35B-A3B-NVFP4 \
#     --dst ./Qwen4-35B-A3B-Q2
#
# 256 GB Mac mini disk-saving tip:
#   Pass `--copy-ple` to quantize_qwen4_q2.py (or keep only the 5 FP8 PLE shards + the ~10 GiB
#   Q2 shards and delete the remaining ~24 GiB of native NVFP4 MoE/dense shards) to shrink total
#   disk usage from ~44 GiB to ~29-30 GiB (saving ~13.5 GiB).
#
# Step 2 (serve 100%-RAM-resident):
#   sudo sysctl -w iogpu.wired_limit_mb=14336   # optional, recommended on 16 GB Macs
#   ./recipes/qwen4/macmini-16gb-q2.sh
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
SRC_MODEL_DIR="${SRC_MODEL_DIR:-./Qwen4-35B-A3B-NVFP4}"
MODEL_DIR="${MODEL_DIR:-./Qwen4-35B-A3B-Q2}"
QUANTIZE="${QUANTIZE:-0}"
COPY_PLE="${COPY_PLE:-0}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-1}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-16384}"
DEFAULT_TEMP="${DEFAULT_TEMP:-1.0}"
DEFAULT_TOP_P="${DEFAULT_TOP_P:-0.95}"
DEFAULT_TOP_K="${DEFAULT_TOP_K:-20}"
DEFAULT_MIN_P="${DEFAULT_MIN_P:-0.0}"
DRY_MULTIPLIER="${DRY_MULTIPLIER:-0.0}"
LOOP_ACTION="${LOOP_ACTION:-compact-hint}"
MAX_CHUNK="${MAX_CHUNK:-512}"

if [[ "${QUANTIZE}" == "1" ]]; then
    Q_ARGS=(--src "${SRC_MODEL_DIR}" --dst "${MODEL_DIR}")
    if [[ "${COPY_PLE}" == "1" ]]; then
        Q_ARGS+=(--copy-ple)
    fi
    if command -v uv >/dev/null 2>&1; then
        uv run --with numpy python3 scripts/qwen4/quantize_q2.py "${Q_ARGS[@]}"
    else
        python3 scripts/qwen4/quantize_q2.py "${Q_ARGS[@]}"
    fi
fi

if [[ ! -f "${MODEL_DIR}/warpgrid_quant.json" ]]; then
    echo "Error: Q2 checkpoint not found at '${MODEL_DIR}'." >&2
    echo "Run offline quantization first:" >&2
    echo "  QUANTIZE=1 SRC_MODEL_DIR=${SRC_MODEL_DIR} MODEL_DIR=${MODEL_DIR} $0" >&2
    exit 1
fi

exec "${WARPGRID_BIN}" \
    --model "${MODEL_DIR}" \
    --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B}" \
    --port "${PORT}" \
    --dashboard \
    --max-slots "${MAX_SLOTS}" \
    --max-seq-len "${MAX_SEQ_LEN}" \
    --default-temp "${DEFAULT_TEMP}" \
    --default-top-p "${DEFAULT_TOP_P}" \
    --default-top-k "${DEFAULT_TOP_K}" \
    --default-min-p "${DEFAULT_MIN_P}" \
    --dry-multiplier "${DRY_MULTIPLIER}" \
    --loop-action "${LOOP_ACTION}" \
    --max-chunk "${MAX_CHUNK}" \
    --low-mem \
    --no-vision \
    "$@"
