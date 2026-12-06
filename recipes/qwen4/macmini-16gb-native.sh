#!/usr/bin/env bash
# Qwen4-35B-A3B (Native NVFP4) on Apple M4 Mac mini 16 GB (Metal).
#
# Automatically activates nvme_ple=1 (19.07 GiB FP8 PLE shards streamed via pread)
# and cold_moe=1 (NVMe-backed cold MoE expert layers) within the capped 66% RAM wired budget.
#
# Build:
#   make -j
#
# Optional macOS wired-memory tuning (recommended on 16 GB Macs):
#   sudo sysctl -w iogpu.wired_limit_mb=14336
#
# For 100%-RAM-resident decode (cold_moe=0, no MoE disk reads), see:
#   ./recipes/qwen4/macmini-16gb-q2.sh
set -euo pipefail

WARPGRID_BIN="${WARPGRID_BIN:-./warpgrid}"
MODEL_DIR="${MODEL_DIR:-./Qwen4-35B-A3B-NVFP4}"
PORT="${PORT:-8888}"
MAX_SLOTS="${MAX_SLOTS:-1}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-16384}"
MAX_CHUNK="${MAX_CHUNK:-512}"

exec "${WARPGRID_BIN}" \
    --model "${MODEL_DIR}" \
    --served-model-name "${SERVED_MODEL_NAME:-Qwen4-35B-A3B}" \
    --port "${PORT}" \
    --dashboard \
    --max-slots "${MAX_SLOTS}" \
    --max-seq-len "${MAX_SEQ_LEN}" \
    --max-chunk "${MAX_CHUNK}" \
    --low-mem \
    --no-vision \
    "$@"
