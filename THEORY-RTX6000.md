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

## 5. `B = 64` Stage Profile & Implemented `sm_120` Optimizations

Profiling `B = 64` (`Inkling-2-Mini`, `E = 64` active experts, `K = 8`) on `i-08c0700a996c96662` showed that **`44× MoE NVFP4 Worklist` accounted for 93.1% (`48.96 ms`) of the `52.61 ms` decode step** (vs `2.96 ms` Dense BF16 cuBLAS and `0.69 ms` LM Head BF16):

| Kernel / Path | Before (`a1a5d08`) | After (`sm_120` opt) | Speedup | Change |
|---|---:|---:|---:|---|
| **`44× MoE NVFP4 Worklist` (`B=64`)** | `48.96 ms` | **`20.39 ms`** | **2.40×** | 256-thread 8-warp single-pass coalesced `BK=64` (32B GDDR7 sectors), vectorized `uint4` smem stores, `+8` BF16 stride-72 padding (zero bank conflicts), `active_w` half-WMMA skip when `m_len <= 16` |
| **`c = 1` Raw Decode (CLI, 128 tok)** | `131.03 tok/s` (`7.63 ms`) | **`156.74 tok/s`** (`6.38 ms`) | **+19.6%** | 1-row/block wide router & BF16/FP8 GEMV (`moe_router_logits_1row`, `bf16_gemv_1row`, `fp8_gemv_1row`), fused single-pass `pair_rms_ctrl_down` + batched Q/K/V controller (`AttnRes+LoopCtrl` `3.50 → 2.03 ms`), custom `rel_proj_small_t`, 8-warp parallel `moe_nvfp4_w2_t1` (`MoE NVFP4` `2.07 → 1.80 ms`) |
| **Short NVFP4 Prefill (`T <= 64`)** | Host-synced `cublasLt` loop | **Zero-sync GPU worklist** | **~2× lower TTFT** | Routed `!lw.is_mxfp8 && T <= 64` in `run_moe_grouped_prefill` to `launch_moe_worklist_nvfp4` |

*(A/B rejected: scalar-FMA `launch_moe_coalesced_nvfp4` measured `36.95 ms` vs `20.39 ms` for Tensor Core `worklist_nvfp4`; FP16-dequant WMMA measured `20.55 ms` vs `20.39 ms` BF16 WMMA and was reverted to preserve BF16 dynamic range.)*

## 6. Full Achieved Server Concurrency Ladder (`i-08c0700a996c96662`, `max_slots = 64`, `DFlash 2 k = 7`)

Cold unique prompts (`128` completion tokens/request, `temperature = 0`):

| Concurrency | Baseline (`a1a5d08`) | Achieved (`sm_120` opt) | Med / User | Wall | Notes |
|---:|---:|---:|---:|---:|---|
| `c = 1` (raw CLI) | `131.0 tok/s` | **`156.7 tok/s`** | `156.7 tok/s` | `0.81 s` | **+19.6%** (`6.38 ms/tok`, **39.9%** of `393.1` ceiling), canary `323` exact |
| `c = 1` (server) | — | **`127.3 tok/s`** | `127.4 tok/s` | `1.01 s` | Raft prompt `mean_a = 2.54` (`213+` on code prompts) |
| `c = 2` | — | **`173.9 tok/s`** | `87.5 tok/s` | `1.47 s` | Batched DFlash 2 |
| `c = 4` | — | **`188.2 tok/s`** | `49.2 tok/s` | `2.72 s` | Batched DFlash 2 |
| `c = 6` | — | **`363.8 tok/s`** | `60.7 tok/s` | `2.11 s` | Standard batched decode |
| `c = 8` | `387.1 tok/s` | **`395.1 tok/s`** | `49.4 tok/s` | `2.59 s` | **+2.1%** |
| `c = 16` | `567.5 tok/s` | **`610.2 tok/s`** | `38.2 tok/s` | `3.36 s` | **+7.5%** |
| `c = 32` | `883.1 tok/s` | **`982.9–1,047.5 tok/s`** | `30.8–32.8 tok/s` | `3.91–4.17 s` | **+11.3–18.6%** |
| `c = 64` | `1,249.9 tok/s` | **`1,431.3–1,456.3 tok/s`** | `22.4–22.8 tok/s` | `5.63–5.72 s` | **+14.5–16.5%** (`8,192` tok total) |

Warm prefix-cache verification (`1,116`-token prompt, `1,088` shared prefix tokens):

| Concurrency | Aggregate | Med / User | Cached / Prompt | Hit Rate |
|---:|---:|---:|---:|---:|
| `warm c = 1` | `91.7 tok/s` | `91.7 tok/s` | `1088 / 1116` | **97.5%** (`57.1 ms` TTFT) |
| `warm c = 2` | `121.4 tok/s` | `61.7 tok/s` | `1088 / 1116` | **97.5%** |
| `warm c = 4` | `143.6 tok/s` | `37.6 tok/s` | `1088 / 1116` | **97.5%** |
| `warm c = 6` | `239.5 tok/s` | `39.9 tok/s` | `1088 / 1116` | **97.5%** |

## 7. Next Headroom Opportunities (`sm_120`)

1. **Batched prefill admission (`c = 16..64`):** At `c = 64`, 64 simultaneous requests still prefill sequentially (~`1.5–2.0 s` of the `5.74 s` wall time). Packing pending short prefills into a single batched prefill pass would push `c = 64` end-to-end throughput past `~2,000+ tok/s`.
2. **Native Blackwell FP4 Tensor Core MMA (`mma.sync.aligned.m16n8k64.kind::mxf4nvf4.block_scale`):** Eliminates the software `e2m1x2 → f16x2 → f32x2 → bf16x2` dequant loop inside `moe_nvfp4_{w13,w2}_wmma32_kernel`, targeting the `7.72 ms` GDDR7 bandwidth floor (`11.21 GB / 1,452 GB/s`).
3. **Fused `run_controller` (`c = 1`):** Replacing the 96× `pair_rms_norm → bf16_gemv → fused_ctrl_blend_rmsnorm` launches per token with a single fused kernel targets `~180–210 tok/s` raw `c = 1` decode.
