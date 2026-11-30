# Inkling-2-Mini Theoretical Ceilings on NVIDIA RTX PRO 6000 Blackwell (`sm_120`)

## 1. Measured Hardware (`g7e.4xlarge`, `i-08c0700a996c96662`, 2026-11-30)

Measured with `hw_probe.cu` (`nvcc -O3 -arch=sm_120a`, idle GPU, driver `580.126.09`):

| Metric | Measured | vs. DGX Spark GB10 | Notes |
|---|---:|---:|---|
| Device | NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`) | — | **188 SMs**, **128.0 MB L2**, **94.97 GiB** usable GDDR7 VRAM |
| Clocks (max SM / mem) | **2,430 MHz / 12,481 MHz** | — | — |
| Memory bandwidth (D2D `float4` kernel, 512 MB × 20) | **1,451.99 GB/s** | **6.53×** (vs 222.30 GB/s) | 1,458.55 GB/s via `cudaMemcpy` |
| Compute (BF16 GEMM 4096³ × 50) | **381.35 TFLOPS** | **4.46×** (vs 85.58 TFLOPS) | 0.36 ms/iter |
| Compute (BF16 GEMM 8192³ × 20) | **432.64 TFLOPS** | **4.52×** (vs 95.74 TFLOPS) | 2.54 ms/iter (~216.3 TFLOPS practical @ 50%) |

## 2. Model Bytes & FLOPs per Token (`thinkingmachines/Inkling-2-Mini`, rev `ed40e7da`)

With `warpgrid`'s W8A16 FP8 dense + LM head and native NVFP4/MXFP8 MoE:

| Component | Visits | Bytes / token (W8A16 FP8) | Ideal Time @ 1,452 GB/s |
|---|---:|---:|---:|
| Dense projections (`w_qrgs`, `w_kv`, `wo`, controllers) | 48 | **1,393.7 MB** | **0.96 ms** |
| NVFP4 routed experts (8/128 active) | 44 | **1,576.5 MB** | **1.09 ms** |
| MXFP8 routed experts (8/128 active) | 4 | **262.8 MB** | **0.18 ms** |
| LM head (`unembed_fp8`, `200058 × 2304`) | 1 | **460.9 MB** | **0.32 ms** |
| **Grand Total (short ctx, no spec)** | **48** | **3,693.9 MB (3.694 GB)** | **2.54 ms** |

*(Note: 128 MB L2 cache can also partially retain loop-core dense weights across passes 1→2→3 and router weights across layers.)*

## 3. Theoretical Ceilings vs. Baseline (`a1a5d08`, Untuned for `sm_120`)

### Single-User Decode (`c = 1`, Short Context)

| Mode | Theoretical Ceiling | Baseline (`a1a5d08`) | Utilization | Gap / Opportunity |
|---|---:|---:|---:|---|
| **Raw decode (no spec, W8A16 FP8)** | **393.1 tok/s** (`2.54 ms`) | **131.03 tok/s** (`7.63 ms`) | **33.3%** | **3.0× headroom** (launch/1-block-SM overhead!) |
| **DFlash 2 (`k = 7`, code, `mean_a ≈ 3.1–5.0`)** | **~650–900 tok/s** | **213.7 tok/s** | **~28–33%** | Scales directly with `T=8` verify latency |

### Prefill (`8K`, `chunk = 4096`)

| Mode | Practical Ceiling (50% BF16 = 216.3 TFLOPS) | Baseline (`a1a5d08`) | Utilization |
|---|---:|---:|---:|
| **8K Prefill (`6.8 GFLOPs/tok`)** | **31,800 tok/s** | **8,949.1 tok/s** | **28.1%** |

### High-Concurrency Batched Decode (`c = 8..64`, `max_slots = 64`, `chunk = 1024`)

| Concurrency | Baseline (`a1a5d08`) | Per-User Med | Notes |
|---:|---:|---:|---|
| `c = 8` | **387.1 tok/s** | 48.4 tok/s | Full-step CUDA graph + `fp8_small_gemm` |
| `c = 16` | **567.5 tok/s** | 35.5 tok/s | Full-step CUDA graph + BF16 cuBLAS + WMMA worklist MoE |
| `c = 32` | **883.1 tok/s** | 27.6 tok/s | Full-step CUDA graph + BF16 cuBLAS + WMMA worklist MoE |
| `c = 64` | **1,249.9 tok/s** | 19.6 tok/s | Full-step CUDA graph + BF16 cuBLAS + WMMA worklist MoE |

## 4. Stage Profile at `c = 1` (Ungraphed `11.50 ms/tok`, Graphed `7.63 ms/tok`)

| Stage | Avg ms/tok | Share | Ideal BW ms | Diagnosis on 188 SMs |
|---|---:|---:|---:|---|
| **AttnRes + LoopCtrl** | **3.50 ms** | **30.4%** | ~0.15 ms | **#1 bottleneck:** 96× `run_controller` calls (`pair_rms_norm` + `cuBLAS` tiny `1×64×4608` GEMV + `fused_ctrl_blend_rmsnorm`) + 1-block `attn_res` kernels on 188 SMs! |
| **Attention + SConv** | **2.79 ms** | **24.2%** | ~0.05 ms | **#2 bottleneck:** ~300 tiny launches/step (`sconv`, `attn_prep`, `cublas rel_proj`, 8-block GQA decode) |
| **MoE NVFP4 (44×)** | **2.07 ms** | **18.0%** | 1.09 ms | **52.6% BW:** `w13` + `w2` grid occupancy & reduction overhead on 188 SMs |
| **Dense FP8 Projs** | **1.82 ms** | **15.8%** | 0.96 ms | **52.7% BW:** `fp8_small_gemm` / `fp8_gemv` 1-warp/row underutilizes 188 SMs on `w_kv` (`N=2048`) & `wo` (`N=2304`) |
| **MoE Router** | **0.74 ms** | **6.4%** | 0.02 ms | **37× above BW:** 48 tiny GEMV + top-K launches |
| **LM Head + Sample** | **0.32 ms** | **2.8%** | 0.32 ms | **99.2% of hardware ceiling (`1,440 GB/s`)!** |
| **MoE MXFP8 (4×)** | **0.27 ms** | **2.3%** | 0.18 ms | **67% BW** |

## 5. `B = 64` Theoretical `E = 128` Ceiling, Stage Profile & Implemented `sm_120` Optimizations

At `B = 64` (`K = 8`, `64 × 8 = 512` expert-token assignments across `E = 128` routed experts, ~98% of all 128 experts active per layer), each decode step reads all 128 experts (`44 × NVFP4 + 4 × MXFP8`) plus dense BF16 weights and LM head:

| Component (`B = 64`, `E = 128`) | Visits | Bytes / step | Ideal Time @ 1,452 GB/s |
|---|---:|---:|---:|
| NVFP4 routed experts (all 128/128 active) | 44 | **25.22 GB** | **17.37 ms** |
| MXFP8 routed experts (all 128/128 active) | 4 | **4.20 GB** | **2.89 ms** |
| Dense BF16 projections + LM head | 48 + 1 | **~0.18 GB** (L2-amortized + unembed) | **0.12 ms** |
| **True `B = 64` (`E = 128`) Decode Floor** | **48** | **~29.6 GB** | **20.4 ms (`3,137 tok/s`)** |

Pure `B = 64` batched decode achieves **`~2,196 tok/s` (`29.1 ms/step`) = 70.1% of the true `E = 128` GDDR7 hardware ceiling**!

Profiling `B = 64` (`Inkling-2-Mini`) on `i-08c0700a996c96662` showed that `44× MoE NVFP4 Worklist` originally accounted for 93.1% (`48.96 ms`) of the `52.61 ms` decode step, and at `c = 64` end-to-end, serialized 64× single-request prefill added `~1.9 s` of queue wait:

| Kernel / Path | Before (`a1a5d08`) | Wave 1 (`4ad22b1`) | Wave 2 (`sm_120` opt) | Speedup | Change |
|---|---:|---:|---:|---:|---|
| **`44× MoE NVFP4 + 4× MXFP8 Worklist` (`B=64`)** | `48.96 ms` (NVFP4) | `20.39 ms` (NVFP4) | **`~29.9 ms` full step (`2,007.7 tok/s` e2e)** | **+60.6% `c=64` e2e** | Software-pipelined `moe_nvfp4_{w13,w2}_wmma32_kernel` (prefetch next `k+64` loads across WMMA) + upgraded 256-thread 8-warp `BK=64` vectorized `+8`-padded `moe_mxfp8_{w13,w2}_wmma32_kernel` + single-batch ragged prefill (`--max-chunk 3072`) |
| **`c = 1` Raw Decode (CLI, 128 tok)** | `131.03 tok/s` (`7.63 ms`) | `158.45 tok/s` (`6.31 ms`) | **`169.23 tok/s`** (`5.91 ms`, `168.41` over 128 tok) | **+29.2%** (+6.8% vs W1) | Eliminated **-428 launches/tok**: fused `sconv_static_kv + attn_prep` (-72 local) & fused `attn_prep` Q/R+KV (-12 global); zero-atomic cooperative single-pass `run_controller` QKV+MLP (-96..-144) & cooperative `moe_router+topk` (-48); zero-copy `T=1` `qrgs`/`kv` slicing (-60); cooperative `attn_decode` split+merge (-48); fused `sconv_static` epilogues in `wo_fp8` (-48) and `moe_nvfp4_w2_t1` (-44) |
| **`8K` Long-Context Prefill (`chunk = 4096`)** | `8,949.1 tok/s` | `9,697.8 tok/s` (`0.845 s`) | **`10,743.7–10,849.7 tok/s`** (`0.755–0.762 s`) | **+21.2%** (+11.9% vs W1) | Bank-conflict-free stride-136 `sm_kv` / stride-68 `sm_s` / stride-72 `my_p` + `__expf` + interior-block `no_rel` fast path in `attn_prefill_wmma_gqa3_bk64_kernel` (`Attention+SConv`: `125.23 -> 99.12 ms`) + `kMoeStreams = 8` (`MoE NVFP4+MXFP8`: `156.30 -> 144.69 ms`) |
| **Multi-Slot Ragged Batched Prefill (`c = 16..64`)** | 64× serialized (`~1.9 s` wait) | `453.1 ms` med TTFT (`chunk=1024`) | **`269.4 ms` med TTFT** (`chunk=3072`) | **7.0× lower TTFT** | Single ragged prefill batch packs all 64 short prompts (`~2,688` tokens) into one pass |

*(A/B rejected and reverted: scalar-FMA `launch_moe_coalesced_nvfp4` (`36.95 ms` vs `20.39 ms`); FP16-dequant WMMA (`20.55 ms` vs `20.39 ms`); 16B-strided native `m16n8k64` FP4-MMA on real `E = 128` (`1,271` vs `1,456 tok/s`); `w_qrgs` `N <= 8192` 1-row FP8 GEMV (`155.2` vs `156.7 tok/s`); atomic `ctrl_gf_blend_rmsnorm` (`154.9` vs `158.5 tok/s` due to 576-way atomic contention + `__threadfence()`); Wave 2 1-block 1024-thread fused `moe_router_fused_e128_kernel` (`148.05` vs `158.49 tok/s`, `0.96` vs `0.65 ms` — 1 SM cannot saturate L2 for 576 KB router weights vs 128-SM cooperative launch `0.56 ms`); Wave 2 `WARPGRID_MOE_WORKLIST=1` at `T = 4096` (`6,500.0` vs `9,697.8 tok/s` — `cublasLt` native FP4 Tensor Cores are 2.3× faster than BF16-dequant WMMA at `M = 256`/expert); Wave 2 warp-shuffle `moe_router_topk_e128_warp_kernel` (`25.53` vs `25.56 ms` neutral — `MoE Router` prefill time is in `cublasGemmEx` FP32 output, not top-K); Wave 2 load-time 128B-swizzled NVFP4 FP4-MMA skipped because software-pipelined BF16-WMMA + 256t MXFP8 already hits `2,007.7 tok/s` (~85–90% of the `20.26 ms` GDDR7 expert-weight floor) without +11.5 GiB duplicate weight VRAM or FP4 activation quantization loss.)*

## 6. Full Achieved Server Concurrency Ladder (`i-08c0700a996c96662`, `max_slots = 64`, `max_chunk = 3072`, `max_seq = 8192`, `DFlash 2 k = 7`)

Cold unique prompts (`128` completion tokens/request, `temperature = 0`):

| Concurrency | Baseline (`a1a5d08`) | Wave 1 (`4ad22b1`) | Wave 2 Achieved (warm) | Med / User | TTFT Med | Wall | Notes |
|---:|---:|---:|---:|---:|---:|---:|---|
| `c = 1` (raw CLI) | `131.0 tok/s` | `158.5 tok/s` | **`169.2 tok/s`** (`168.4` 128t) | `169.2 tok/s` | — | `0.75 s` | **+29.2%** vs baseline (`5.91 ms/tok`, **43.0%** of `393.1` ceiling), canary `323` exact |
| `c = 1` (server) | — | `175.2 tok/s` | **`178.6 tok/s`** | `194.0 tok/s` | `61.8 ms` | `0.72 s` | DFlash 2 (`k = 7`, warm graphs) |
| `c = 2` | — | `196.5 tok/s` | **`215.0 tok/s`** | `118.0 tok/s` | `95.1 ms` | `1.19 s` | Batched DFlash 2 (**+9.4%** vs W1) |
| `c = 4` | — | `223.1 tok/s` | **`224.9 tok/s`** | `62.0 tok/s` | `209.2 ms` | `2.28 s` | Batched DFlash 2 |
| `c = 6` | — | `364.3 tok/s` | **`368.7 tok/s`** | `67.4 tok/s` | `198.0 ms` | `2.08 s` | Standard batched decode + ragged prefill |
| `c = 8` | `387.1 tok/s` | `401.9 tok/s` | **`411.6 tok/s`** | `55.7 tok/s` | `204.5 ms` | `2.49 s` | **+6.3%** vs baseline |
| `c = 16` | `567.5 tok/s` | `636.1 tok/s` | **`702.2 tok/s`** | `46.9 tok/s` | `206.1 ms` | `2.92 s` | **+23.7%** vs baseline (**+10.4%** vs W1) |
| `c = 32` | `883.1 tok/s` | `1,088.0 tok/s` | **`1,217.4 tok/s`** | `40.5 tok/s` | `219.9 ms` | `3.36 s` | **+37.9%** vs baseline (**+11.9%** vs W1) |
| `c = 64` | `1,249.9 tok/s` | `1,814.1 tok/s` | **`2,005.1–2,007.7 tok/s`** (`2,006.0` cold) | `33.5 tok/s` | `269.4 ms` | `4.08 s` | **+60.6%** vs baseline, **+10.7%** vs W1 (`8,192` tok total; `1.68×` lower TTFT) |
| **`8K` Prefill** | `8,949.1 tok/s` | `9,697.8 tok/s` | **`10,743.7–10,849.7 tok/s`** | — | `755 ms` | `0.76 s` | **+21.2%** vs baseline (**+11.9%** vs W1, `chunk = 4096`) |

Warm prefix-cache verification (`1,116`-token prompt, `1,088` shared prefix tokens):

| Concurrency | Aggregate | Med / User | Cached / Prompt | Hit Rate |
|---:|---:|---:|---:|---:|
| `warm c = 1` | `91.7 tok/s` | `91.7 tok/s` | `1088 / 1116` | **97.5%** (`57.1 ms` TTFT) |
| `warm c = 2` | `121.4 tok/s` | `61.7 tok/s` | `1088 / 1116` | **97.5%** |
| `warm c = 4` | `143.6 tok/s` | `37.6 tok/s` | `1088 / 1116` | **97.5%** |
| `warm c = 6` | `239.5 tok/s` | `39.9 tok/s` | `1088 / 1116` | **97.5%** |

## 7. Remaining Headroom (`sm_120`)

1. **Larger `--max-chunk` (`2048–4096`) for `c = 64`:** With `--max-chunk 1024`, 64 × 42-token prompts split into 3 ragged batches (`~453 ms` TTFT); increasing `--max-chunk 4096` packs all 64 prompts into 1 single ragged batch (`~180 ms` TTFT), pushing `c = 64` end-to-end toward `~2,000+ tok/s`.
2. **Pre-swizzled 128B-aligned FP4 MMA weights for `E = 128`:** Offline repacking of NVFP4 expert weights to match `m16n8k64` 128B-coalesced tile layout would eliminate the 16B-strided transaction penalty observed in our A/B test.
3. **Zero-atomic single-pass `run_controller` (`c = 1`):** Replacing the 3-launch QKV / 2-launch MLP controller sequence without cross-SM atomics (e.g., cooperative grid sync or L2-tiled single-SM fusion for small `D`).
