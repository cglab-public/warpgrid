# Qwen4-35B-A3B-NVFP4 Implementation & Optimization Plan (`spark-e068`)

## Targets & Constraints
- **Machine:** 1× NVIDIA DGX Spark (`10.1.1.59`, GB10 `sm_121a`, 121.69 GiB unified RAM, 222.3 GB/s, 95.7 TFLOPS BF16).
- **Model:** `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`.
- **Worktree:** `/Users/daniel/warpgrid-qwen4` (branch `feat/qwen4-35b-a3b-cuda`).
- **Constraints:** `c=1` & `c=8` decode, 128K–256K stable context, ≤ 105 GiB memory cap, lossless parity first, then opt-in `--fast-fp8`.

## Milestones
1. **Architecture Bring-up (Lossless w.r.t. NVFP4 checkpoint)**
   - Port `ModelBackend` interface so `OpenAIServer` & `main.cpp` dispatch cleanly between `Inkling2Model` and `Qwen4Model`.
   - Implement `Qwen4Config` (`src/qwen4_config.hpp`) and ChatML + Qwen `<think>` / `<tool_call>` support in `src/tokenizer.hpp`.
   - Implement `Qwen4Model` CUDA backend (`src/qwen4_model.hpp`, `src/qwen4_model.cu`, `src/qwen4_kernels.cu`):
     - `Qwen4MoeTextRMSNorm` (`1 + w`, grouped `group_size=2048` and ungrouped) & `Qwen4MoeTextRMSNormGated` (`sigmoid`).
     - Hyper-Connections (`Qwen4MoeTextGatedResidual`, `hc_count=4, hc_lowrank=256`).
     - PLE N-gram Embedding (128-shard FP8 lookup + `key_proj`/`value_proj` + dilated `conv1d` `k=4, d=3`).
     - Gated DeltaNet (`linear_attention`, 30 layers: `conv1d k=4`, L2-norm Q/K, FP32 recurrent state update + chunked prefill).
     - Full Attention + QSA Indexer (`full_attention`, 10 layers: `q_proj` + sigmoid gate, Q/K norm, partial RoPE `dim=64`, QSA `compress_ratio=4, budget=2048`).
     - 256-expert NVFP4 MoE (`group_size=16`, top-8, `norm_topk_prob=true`) + gated shared expert (`inter=512`).
   - Verify greedy output parity on `spark-e068` (sanity + math canary + multi-turn chat + tool call).
2. **Baseline Measurement**
   - Record `c=1` decode (median of ≥6 runs), `4K`/`32K` prefill, TTFT, cold startup, memory residency in `ledger-qwen4.jsonl`.
3. **Hill-Climbing Loop (One Change per Experiment, Control-Candidate-Control)**
   - Lever 1: CUDA Graphs for `c=1` decode & fused HC / GatedDeltaNet decode kernels.
   - Lever 2: Native MTP (1-layer speculative decoding) &/or `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`, pruned draft vocab).
   - Lever 3: Opt-in `--fast-fp8` (NVFP4 dense/HC/LM-head + FP8 KV + FP8 QSA indexer K) — theoretical 2.67× raw decode ceiling jump!
   - Lever 4: Batched `c=8` decode, prefix caching (with DeltaNet + conv1d + QSA tail snapshots), 128K–256K Needle-in-a-Haystack qualification.

## Experiment Log
*(Timestamped entries added as experiments run.)*
