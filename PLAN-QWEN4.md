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

| Date (UTC) | Config / Lever | Decode `c=1` (`tok/s`) | Step / Detail | Prefill (`tok/s`) | Status |
|---|---|---:|---|---:|---|
| 2026-12-04 | `00_baseline` (lossless BF16 dense + NVFP4 MoE, `--no-graph`) | 25.85 | `38.68 ms/tok`, 12.31s cold load, `17*19 = 323` exact | 332.9 (4K, 12.30s) | Baseline |
| 2026-12-04 | `01_cuda_graph` (CUDA Graph `c=1` decode) | 28.86 | `34.65 ms/tok` (+11.6%), 5.70s load, bit-identical | — | Kept |
| 2026-12-04 | `02_fast_fp8` (opt-in NVFP4 dense/HC/shared/LM-head + Graph) | 68.33 | `14.63 ms/tok` (2.64×) | — | Kept |
| 2026-12-04 | Lever 3: Vectorized `uint2`/`uint4` NVFP4 MoE + tiny-N BF16 GEMV | 71.22 | `14.04 ms/tok` raw (`16.32 ms` profiled) | — | Kept |
| 2026-12-04 | Lever 4: `RadixArk/Qwen4-35B-A3B-Dflash2` (`TAP_MODE=1`, `k=7`) | 99.40 | `mean_a=4.00`, `draft=2.67 + verify=37.11 ms` | — | Kept |
| 2026-12-04 | Lever 4b: `draft_k` sweep (`k=4` eager verify) | 125.35 | `mean_a=4.10`, `verify=30.45 ms` | — | Kept |
| 2026-12-04 | Lever 5: Naive grouped MoE (`qwen4_moe_nvfp4_grouped`, `L=8`) | — | Regressed verify `+1.37 ms` (`37.11 → 38.48 ms`, `wg_f[16]` spill + `atomicAdd`) | — | **Reverted & Removed** |
| 2026-12-04 | Lever 6: CUDA Graph Verify (`L=2..8`) + BF16 DeltaNet snaps (`k=5`) | 149.61 | `mean_a=4.74`, `accept=77.1%`, `draft=2.24 + verify=29.09 ms` | — | Kept |
| 2026-12-04 | Lever 7: Grouped WMMA BF16 TC NVFP4 MoE prefill (`T >= 16`) | — | `17*19 = 323` exact | 664.8 (4K, 6.16s, 2.00×) | Kept |
| 2026-12-04 | Lever 8: 128-block zero-spill DeltaNet (`s_reg[32]`) + WMMA FA2 prefill + `BM=32` MoE + Sampled DFlash2 verify | **156.06** (6-sample median) | `6.41 ms/tok`, `accept=77.1%`, `mean_a=4.74`, `draft=2.24 + verify=27.80 ms`; HTTP greedy `144.2 tok/s`, sampled `T=0.7` `90.1 tok/s` | **1,281.9** (2K, 1.60s) / **948.7** (4K, 4.32s, 2.85×) | **Qualified Winner** |
| 2026-12-04 | Lever 9: True Batched `B`-slot decode + hybrid policy (`c=1` DFlash2, `c>=2` batched raw; `WARPGRID_Q4_BATCH_SPEC=1` opt-in) | **156.06** (`c=1`) / **118.8** (`c=4`) / **160.6** (`c=8` agg) / **151.9** (`c=16` agg) | 2.29× faster at `c=8` vs sequential (`70 → 160.6 tok/s`, +19.9% vs vLLM `134 tok/s`); `M<=64` NVFP4 W4A16 tested & reverted (`108` vs `120` at `c=8`) | — | **Kept** |
| 2026-12-04 | Lever 10: Dual-Spark `TP=2` over 200GbE GPU-driven RoCE RDMA (`rocep1s0f0`, 128 local experts/rank, CUDA Graphs, `k=7`) | **172.70** (`c=1` CLI) / **130.0** (`c=1` HTTP) / **163.4** (`c=4`) / **232.3** (`c=8` agg) | `5.79 ms/tok`, `verify=24.78 ms` (`-33%` vs 1× Spark `L=8`), `c=8` `+44.6%` vs 1× Spark (`232.3` vs `160.6 tok/s`) | — | **Qualified Winner** |

### Reference Comparison (`1× DGX Spark GB10`, `c=1`)
- **vLLM** (`Qwen4-35B-A3B-FP8` + MTP): `32.2 tok/s`
- **SGLang** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`): `104.1 tok/s`
- **Warpgrid (`--fast-fp8` + `DFlash2`, `k=5`)**: **`156.06 tok/s`** (**+49.9% vs SGLang**, **4.85× vs vLLM**)

### Future v1.1 Hill-Climbing Opportunities
- Tensor Core / zero-spill grouped MoE for `L=5..8` verify (`~175–210 tok/s`).
- DFlash2 draft CUDA Graph + NVFP4 `conv_proj` (`draft 2.24 ms → ~1.5 ms`).
- Fused Hyper-Connections + stacked `qkv+z` / `shared_gate+up`.
- Batched `c=8` decode/verify + FP8 KV cache + `TP=2` across both Sparks (`~230–280+ tok/s`).
