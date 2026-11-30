# Inkling-2-Mini Theoretical Ceilings on NVIDIA GB10 (spark-e068)

## 1. Measured Hardware (spark-e068, 2026-11-23)

Measured with `bench_hw/hw_probe.cu` (`nvcc -O3 -arch=sm_121`, idle GPU, 43°C, 113 GiB MemAvailable):

| Metric | Measured | Notes |
|---|---:|---|
| Device | NVIDIA GB10 (`sm_121`) | 48 SMs, 24.0 MB L2, 121.69 GiB unified memory |
| Memory bandwidth (D2D `float4` kernel, 512 MB × 20) | **222.30 GB/s** | 218.31 GB/s via `cudaMemcpy` |
| Compute (BF16 GEMM 4096³ × 50) | **85.58 TFLOPS** | 1.61 ms/iter |
| Compute (BF16 GEMM 8192³ × 10) | **95.74 TFLOPS** | 11.48 ms/iter (~47.9 TFLOPS practical @ 50%) |

## 2. Exact Model Footprint (`thinkingmachines/Inkling-2-Mini`, rev `ed40e7da`)

- **Architecture:** `Inkling2LoopForConditionalGeneration` (24 stored layers; loop core layers 6–17 run 3 passes → **48 effective layers** per token).
- **Attention:** 20 local SWA layers (`W = 1024`, 24 Q heads, 8 KV heads, `head_dim = 128`, `d_rel = 16`, static `k=4` sconv on K/V) + 4 global layers (L5, L11, L17, L23; dynamic `k=4` sconv on K/V, log-scaling `tau` with `n_floor = 8192, alpha = 0.1`). Across 3 loop passes: **40 local visits + 8 global visits**.
- **MoE:** 128 routed experts, top-8 (`hidden = 2304`, `intermediate = 1152`, interleaved gate/up, softcaps 4.0 / 25.0, `route_scale = 8.0`).
  - L00–L19: **NVFP4** (`U8` packed e2m1 + `F8_E4M3` per-16 scales + per-expert `amax` / `outer_scale_denominator`).
  - L20–L23: **MXFP8** (`F8_E4M3` + `U8` ue8m0 per-32 scales).
- **Dense weights:** BF16 (`wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `gate_attn`, `wr_du`, `attn_sink_proj`, `controllers`, `embed`, `unembed`).

### Bytes Read per Emitted Token (Short Context, No Speculation)

| Component | Per stored layer | Effective visits | Bytes / token |
|---|---:|---:|---:|
| Prelude dense (L00–L05) | 54.48–54.78 MB | 6 | 327.18 MB |
| Loop core dense (L06–L17, incl. controllers) | 59.20–59.50 MB | 36 (12 × 3) | 2,133.00 MB |
| Coda dense (L18–L23) | 54.48–54.78 MB | 6 | 327.18 MB |
| **Subtotal dense** | | **48** | **2,787.36 MB (2.787 GB)** |
| NVFP4 routed experts (L00–L19, 8/128 active) | 35.83 MB active | 44 (6 + 36 + 2) | 1,576.52 MB |
| MXFP8 routed experts (L20–L23, 8/128 active) | 65.69 MB active | 4 | 262.76 MB |
| **Subtotal active experts** | | **48** | **1,839.28 MB (1.839 GB)** |
| LM head (`unembed`, BF16 `201024 × 2304`) | — | 1 | **926.32 MB (0.926 GB)** |
| **Grand Total (short ctx, no spec)** | | | **5,552.96 MB (5.553 GB)** |

## 3. Theoretical Ceilings (1× GB10 @ 222.3 GB/s, 95.7 TFLOPS BF16)

### Single-User Decode (c1, Short Context)

| Mode | Bytes / emitted token | Ceiling (at 222.3 GB/s) | Notes |
|---|---:|---:|---|
| **Lossless, no speculation** | 5.553 GB | **40.0 tok/s** | 50.2% dense BF16, 33.1% MoE, 16.7% LM head |
| **Lossless + DSpark (k=3, a=2.5, 50% routing locality)** | ~3.45 GB | **~64.4 tok/s** | Dense + LM head amortized across 4 verify tokens |
| **Lossless + DSpark (k=5, a=3.8, code locality)** | ~2.75 GB | **~80.8 tok/s** | Upper bound on high-acceptance code |
| **vLLM baseline (observed, DSpark k=7)** | — | **33.2 prose / 59.8 code** | Target to beat |

### Prefill (Compute Bound, Practical = 50% of 95.74 TFLOPS = 47.9 TFLOPS)

- Active linear params per token ≈ 3.4B → `2 × 3.4e9 = 6.8 GFLOPs/token` (plus attention `4 × 8 × 24 × 128 × L/2` on 8 global passes).
- **4K prefill practical ceiling:** `47,900 / 6.8` ≈ **7,040 tok/s** (vLLM baseline: 1,526 tok/s).
- **64K prefill practical ceiling:** attention adds `~3.1 GFLOPs/tok` → `47,900 / 9.9` ≈ **4,840 tok/s** (vLLM baseline: 2,356 tok/s @ 77.9K).

### KV Cache Capacity (Memory Cap ≤ 100 GiB on 121.7 GiB Unified RAM)

- Model weights (text + DSpark, excluding vision): **~19.2 GiB**
- Global KV cache: **8 effective global passes** × 2 (K,V) × 8 kv_heads × 128 head_dim × 2 B (BF16) = **32,768 B/token (32 KiB/token)**.
- Local SWA KV cache: 40 local passes × 1,024 window × 2 × 8 × 128 × 2 B = **160 MiB per active stream** (constant!).
- At **262,144 tokens**: `32 KiB × 262,144 = 8.0 GiB` per full-length stream → up to **9–10 full 262K streams** fit in BF16 KV under a 100 GiB cap.

## 4. `sm_121a` Optimization Pass (2026-11-30, `TP=1` & `TP=2` RoCE RDMA)

Measured on `spark-e068` (`10.1.1.59`) + `spark-e020` (`10.1.1.53`), `Inkling-2-Mini` (`ed40e7da`) + `DFlash 2` (`k=7`):

| Optimization | Scope | Before | After | Verdict |
|---|---|---:|---:|---|
| **Hot-64K DFlash 2 Draft Head** (`tokenizer.json` ASCII+digits+`Ġ`+merges+specials = 65,536, plus `gather_bf16` `blockIdx.x` fix for `M >= 65536`) | `TP=1` & `TP=2` (lossless) | `draft=5.58–5.74 ms`; Canary `91.64`, Code `61.68`, Prose `42.67 tok/s` | `draft=3.56–3.76 ms` (**-35%**); Canary **`94.92`** (`101.69` graph), Code **`64.49`** (+4.6%), Prose **`43.63 tok/s`** (+2.2%) | **KEPT** (zero accept drop, -302 MB RAM) |
| **Vocab-Parallel LM Head on `TP=2`** (`unembed_fp8`/`unembed_w_local` sharded 100,029 rows/rank, `batched_argmax_val` + 64B argmax merge, `tp_gather_logits` for `temp > 0`) | `TP=2` | `LM Head=1.98 ms`, `step_ms=45.39 ms` (`48.17` profiled) | **`LM Head=1.00 ms`** (**2.0×**), `step_ms=42.84 ms` (`45.04` profiled), Canary **`133.95 tok/s`** | **KEPT** (-230 MB/rank, exact `323`, `temp=0.0` & `0.6` verified) |
| **In-Kernel `rel_bias` FA2 + Worklist MXFP8 Prefill** (eliminates 19.33 GB `d_rel_logits` DRAM traffic/4K chunk + uses 256t `BK=64` worklist WMMA on MXFP8) | `TP=1` & `TP=2` prefill | 4K: `2,347.3 tok/s`, 8K: `2,446.5 tok/s` (`Attn=388.9`, `MXFP8=113.1 ms`) | 4K: **`2,384.6 tok/s`**, 8K: **`2,505.0 tok/s`** (`Attn=372.7`, `MXFP8=83.4 ms`, -26.3%) | **KEPT** |
| **Single-Pass Multi-Query `attn_res_singlepass_kernel`** (`uint4 cached[8]` register cache) | Prefill | `AttnRes+Ctrl=245.6 ms` | `288.9 ms` (+43.3 ms register spill) | **REVERTED** |
