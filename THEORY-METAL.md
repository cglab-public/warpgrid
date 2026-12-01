# Inkling-2-Mini Theoretical Ceilings on Apple M5 Max (128 GiB Unified Memory)

## 1. Measured Hardware (Apple M5 Max, 2026-11-24)

Measured with [`bench_hw/hw_probe_metal.mm`](file:///Users/daniel/warpgrid/bench_hw/hw_probe_metal.mm) (`clang++ -O3 -std=c++20`, AC power, Metal 4 / MSL 3.1+, Apple9 family):

| Metric | Measured (Median) | Peak | Notes |
|---|---:|---:|---|
| Device | **Apple M5 Max** | — | 40 GPU cores, 18 CPU cores (6P + 12E), 128 GiB unified RAM |
| Recommended Max Working Set | **107.52 GiB** | — | Max single buffer: 80.64 GiB; max threads/TG: 1024 |
| Memory bandwidth (D2D `float4` copy, 512 MiB × 20) | **477.17 GB/s** | 494.31 GB/s | **2.15×** NVIDIA GB10 (222.30 GB/s) |
| Memory bandwidth (Read-only `float4` stream, 512 MiB × 20) | **465.69 GB/s** | 505.92 GB/s | Closest to weight-streaming decode |
| Compute (`MPSMatrixMultiplication` FP16 `4096³` × 30) | **58.44 TFLOPS** | 60.09 TFLOPS | 2.35 ms/iter |
| Compute (`MPSMatrixMultiplication` FP16 `8192³` × 10) | **59.68 TFLOPS** | 60.15 TFLOPS | 18.42 ms/iter (~29.8 TFLOPS practical @ 50%) |
| Compute (naive untiled `simdgroup_matrix<bfloat,8,8>` `4096³` × 15) | **12.82 TFLOPS** | 12.97 TFLOPS | Proves native BF16 hardware MMA; TG-tiled target ~45–55 TFLOPS |

> **API Note:** `MPSMatrixMultiplication` does not support `MPSDataTypeBFloat16` (asserts on macOS). Prefill GEMMs will use TG-tiled `simdgroup_matrix<bfloat, 8, 8>` (lossless BF16) or FP16 MPS where range-safe.

## 2. Exact Model Footprint (`thinkingmachines/Inkling-2-Mini`)

Weights on disk: `/Users/daniel/models/other engines/Youssofal--Inkling-2-Mini-other engines-Optimized-Quality/` (`model-00001-of-00001.safetensors` 18 GiB + `mtp.safetensors` 606 MiB).

| Component | Per stored layer | Effective visits | BF16 Bytes/tok | W8A16 FP8 Bytes/tok |
|---|---:|---:|---:|---:|
| Prelude dense (L00–L05) | 54.48–54.78 MB | 6 | 327.18 MB | 163.59 MB |
| Loop core dense (L06–L17, incl. controllers) | 59.20–59.50 MB | 36 (12 × 3) | 2,133.00 MB | 1,066.50 MB |
| Coda dense (L18–L23) | 54.48–54.78 MB | 6 | 327.18 MB | 163.59 MB |
| **Subtotal dense** | | **48** | **2,787.36 MB** | **1,393.68 MB** |
| NVFP4 routed experts (L00–L19, 8/128 active) | 35.83 MB active | 44 | 1,576.52 MB | 1,576.52 MB |
| MXFP8 routed experts (L20–L23, 8/128 active) | 65.69 MB active | 4 | 262.76 MB | 262.76 MB |
| **Subtotal active experts** | | **48** | **1,839.28 MB** | **1,839.28 MB** |
| LM head (`unembed`, `200058 × 2304`) | — | 1 | **921.87 MB** | **460.93 MB** |
| **Grand Total (short ctx, no spec)** | | | **5,548.51 MB (5.55 GB)** | **3,693.89 MB (3.69 GB)** |

## 3. Theoretical Ceilings (Apple M5 Max @ 477.17 GB/s, 59.68 TFLOPS FP16)

### Single-User Decode (`c=1`, Short Context)

| Mode | Bytes / emitted token | Ceiling (@ 477.17 GB/s) | Notes |
|---|---:|---:|---|
| **Lossless BF16 dense, no spec** | 5.55 GB | **86.0 tok/s** | 50.2% dense BF16, 33.1% MoE, 16.6% LM head |
| **W8A16 FP8 dense + LM head, no spec** | 3.69 GB | **129.2 tok/s** | 2× lower dense + LM head traffic |
| **Lossless + DSpark (`k=5`, `a=3.8`, code)** | ~2.75 GB | **~173.5 tok/s** | Dense + LM head amortized across 6 verify tokens |
| **W8A16 + DSpark (`k=5`, `a=3.8`, code)** | ~2.05 GB | **~232.8 tok/s** | Practical target ceiling on high-accept code |

### Local M5 Max Baselines to Beat

| Engine | c1 Code | c1 Prose | Prefill (~4K / ~18K / ~71K) |
|---|---:|---:|---|
| `other engines` PR #32694 (`IQ4_NL`, no MTP) | 41.0 tok/s | 41.0 tok/s | 605 / 467 tok/s (3.3K / 25.5K) |
| `other engines` (`oQ4e`, quiet, no MTP) | 59.5 tok/s | 57.2 tok/s | 1,807 / 1,783 / 1,349 tok/s |
| `other engines` (Optimized Quality, MTP) | **83.3 tok/s** | **57.0 tok/s** | **1,981 / 2,295 / 1,936 tok/s** |
| `other engines` (Optimized Speed, MTP) | **89.7 tok/s** | **63.7 tok/s** | 1,366 / 2,227 / 1,991 tok/s |

### Prefill (Compute Bound, Practical = 50% of 59.68 TFLOPS = 29.84 TFLOPS)

- Active linear params per token ≈ 3.4B → `6.8 GFLOPs/token` (+ ~3.1 GFLOPs/tok attention at 64K).
- **4K prefill practical ceiling:** `29,840 / 6.8` ≈ **4,388 tok/s**.
- **64K prefill practical ceiling:** `29,840 / 9.9` ≈ **3,014 tok/s**.

### KV Cache & Memory Cap (≤ 100 GiB on 128 GiB Unified RAM; Max WS 107.52 GiB)

- Text weights + DSpark: **~19.2 GiB** (+ ~2.0 GiB W8A16 FP8 copies if BF16 retained, or **~17.0 GiB** if BF16 dense freed).
- Global KV cache (FP8 E4M3): **16.25 KiB/token** (vs 32 KiB/tok BF16) → **2.21 GiB per 139K stream**.
- Local SWA KV cache (BF16): **160 MiB per active stream** (constant).
- **8 concurrent slots × 139,264 tokens (1.11M live KV tokens):** ~17.7 GiB global KV + 1.25 GiB local SWA + ~21 GiB weights ≈ **~40 GiB total**, well under the 100 GiB cap (~88 GiB headroom).
- **M4 Mac mini (16 GB) note:** Official `Inkling-2-Mini` text weights alone (~18.9 GiB) exceed a 16 GB Mac's ~10.7–12 GiB wired GPU limit; however, the Metal backend + `make test` suite targets Apple9+ (MSL 3.1) cleanly for M4/M5 parity and future ≤ 10 GB models.

---

## Apple M4 Mac mini (16 GB) Measured Hardware Ceilings (`ssh mini`, Story 7)

Measured natively on `Daniels-Mac-mini.local` (**Apple M4**, 10 CPU cores, 16 GiB unified RAM, Apple clang 21.0.0, **no `xcrun metal` toolchain** — exercising the embedded runtime MSL source fallback):

| Metric | Apple M4 (16 GB) | Apple M5 Max (128 GB) | Ratio (M4 / M5 Max) |
|---|---:|---:|---:|
| Recommended Max GPU Working Set | **11.84 GiB** | 107.52 GiB | 11.0% |
| Max Single Buffer Length | **8.88 GiB** | 80.64 GiB | 11.0% |
| Apple9 / Metal 3 / Max TG Threads | YES / YES / 1024 | YES / YES / 1024 | Identical ISA |
| Memory Copy BW (`512 MiB`, med / peak) | **87.43 / 93.94 GB/s** | 477.17 / 494.82 GB/s | 18.3% |
| Read-Only BW (`512 MiB`, med / peak) | **99.22 / 101.30 GB/s** | 465.69 / 471.63 GB/s | 21.3% |
| MPS FP16 GEMM (`8192³`) | **3.48 TFLOPS** | 59.68 TFLOPS | 5.8% |
| Custom MSL `simdgroup_matrix` BF16 (`4096³`) | **2.02 TFLOPS** | 12.82 TFLOPS | 15.8% |
| `make test` (5 host + 9 Metal kernels) | **14/14 PASS** | **14/14 PASS** | 100% parity |

- **Capacity Constraint:** With `recommendedMaxWorkingSetSize = 11.84 GiB`, `Inkling-2-Mini`'s 18.0 GiB official NVFP4/MXFP8 safetensors (~21.2 GiB with W8A16 FP8 dense copies) physically exceeds 16 GB unified RAM. Startup GPU-shape detection sets `low_mem = 1` and automatically clamps KV/slots (`1 slot × 2048`) to prevent KV over-allocation; full Inkling-2-Mini serving requires ≥ 32 GB unified RAM (M4 Pro/Max 36–128 GB), while smaller ≤ 10 GB models will run natively on 16 GB M4 at up to `99.22 GB/s` bandwidth.
- **Portability Bug Caught on M4:** Live-testing the runtime MSL fallback without `xcrun metal` caught that macOS 15+ `MTLMathModeSafe` alone still leaves `tanh(large)` on fast transcendentals (`inf/inf = NaN`). Fixed via `safe_tanh(x) = tanh(clamp(x, -20.0f, 20.0f))` in `src/metal/kernels.metal` + `MTLMathFloatingPointFunctionsPrecise` in both `model_metal.mm` and `test_metal_kernels.mm`.

---

## Apple M5 Max Metal 4 Prefill & Decode Optimization (`feat/metal-m5-opt`, 2026-11-30)

### Measured A/B Results on Apple M5 Max (40 GPU cores, 128 GiB, AC power)

| Workload | Before (`97ed742`) | After (`feat/metal-m5-opt`) | Delta | Notes |
|---|---:|---:|---:|---|
| 4K Prefill (`chunk=512`) | `1,463.3 tok/s` (`2.799 s`) | **`1,845.1 tok/s`** (`2.220 s`) | **+26.1%** | MoE `t64k128` + `rel_logits` `d_rel=16` MPP + `BQ=64` FlashAttn |
| 4K Prefill (`chunk=2048`) | `1,754.3 tok/s` (`2.335 s`) | **`2,244.3 tok/s`** (`1.825 s`) | **+27.9%** | 51.1% of 4,388 practical ceiling; beats other engines `1,981` (+13.3%) |
| 8K Prefill (`chunk=2048`) | `1,718.8 tok/s` (`4.766 s`) | **`2,283.7 tok/s`** (`3.587 s`) | **+32.9%** | `MoE NVFP4` `-25.9%` (`575.6 -> 426.7 ms`), `Attn+SConv` `-37.0%` (`249.0 -> 157.0 ms`) |
| Canary DFlash 2 `k=7` (`323`) | `144.66 tok/s` (`step=38.51 ms`) | **`153.40 tok/s`** (`step=36.32 ms`) | **+6.0%** | `draft 4.06 -> 2.65 ms` (-34.7%), `verify 33.78 -> 32.95 ms`, `33/49` exact |
| Code DFlash 2 `k=7` (128 tok) | `step=40.74 ms` (`draft=4.16 + verify=35.95`) | **`step=38.68 ms`** (`draft=2.74 + verify=35.32`) | **-5.1% step** | Bit-exact full 200K vocab split-V top-16 + fused local SConv+KV prep |
| Raw Decode (`T=1`, no spec) | `51.56 tok/s` (`19.40 ms/tok`) | **`55.33 tok/s`** (`18.07 ms/tok`) | **+7.3%** | `pair_rms_ctrl_down_t1` + `sconv_static_kv_attn_prep` + `float4` `fp32_rmsnorm` |

### Accepted Levers
- **MoE Prefill `t64k128` + `moe_gather_half_kernel` + `kE2M1PairHalf[256]`:** Pre-gathers `x` once into `b_moe_w2_out` (reused as `half[T*K, D]`, zero extra VRAM), feeds `tA` directly from `device half` to Metal 4 `matmul2d(64, 64, 128)`, doubles K per barrier (`36 -> 18` for `w13`, `24 -> 12` for `w2`), and halves NVFP4 nibble-unpack instructions via a 256-entry `half2` LUT. Cut `MoE NVFP4` `575.63 -> 426.71 ms` (-25.9%) and `MoE MXFP8` `56.52 -> 43.18 ms` (-23.6%).
- **`rel_logits_matmul_tiled_kernel` `d_rel=16` Fix + `64x64` MPP Tile:** `Inkling-2-Mini` uses `d_rel=16` (not `32`), so `rel_logits` was falling back to the scalar kernel on all 48 visits; enabling Metal 4 `64x64` `matmul2d` cut `Attention + SConv` by `-71.1 ms`.
- **`BQ=64` FlashAttention (`attention_local_prefill64_kernel`, `attention_fp8_prefill64_kernel`):** Aliases `sP` and `sAlpha` inside `sS` (`32 KB` exact), keeps `m_cur`/`l_cur` in registers, and halves K/V cache traffic (`Attention + SConv` `-21.3 ms`).
- **Split-V Parallel `dflash2_topk16_split_kernel` + `dflash2_topk16_merge_kernel`:** Replaces 7-TG 16-pass full-vocab scan with 32-split (`224`-TG) L1-resident parallel top-16 + 512-entry merge; bit-exact full 200K vocab, cut DFlash 2 draft `4.06 -> 2.65 ms` (-34.7%).
- **Decode Fusions (`sconv_static_kv_attn_prep_kernel`, `pair_rms_ctrl_down_t1_kernel`, vectorized `fp32_rmsnorm_to_bf16_kernel`):** Fuses local K/V static SConv + L2-clip + V-RMSNorm + KV cache write (72 fewer dispatches/step, `Attention + SConv` `6.04 -> 5.38 ms`) and fuses `pair_rms_norm + ctrl_down` at `T=1` (+7.3% raw decode).

### Rejected Experiments (Reverted & Recorded)
- **`M=128` MoE Prefill (`t128k128`):** Spilled `cT` accumulator registers with 4 simdgroups (`MoE NVFP4` `426.7 -> 486.8 ms`).
- **8-Simdgroup (`256`-thread) `t64k128` MoE Prefill:** Halved TG concurrency per core (`MoE NVFP4` `433.3 -> 555.2 ms`).
- **`T=2..8` `pair_rms_ctrl_down_small_t` & `moe_router_logits_small_t`:** `ctrl_down` and `gate_weight` (`590 KB` each) are 100% resident in M5 Max's L2 cache, so `grid=(64, T)` / `grid=(128, T)` saturates all 40 cores better than `grid=(64, 1)` / `grid=(128, 1)` (`AttnRes+LoopCtrl` `4.90 -> 6.50 ms`, `Router` `0.57 -> 0.65 ms`).
- **Naive Prefix-64K Hot Vocab (`[0..65471] + tail64`):** Inkling-2-Mini's 200K BPE vocab is prefix/alphabetically ordered (`Ġthe` = `149876`, `Ġuser` = `150409`), so naive prefix-64K collapsed acceptance `67.3% -> 11.2%`.
- **Full-200K Q4_G64 DFlash 2 Draft Head:** Preserved exact acceptance (`67.3%` canary, `48.7%` code), but once `dflash2_topk16_split` removed the top-K bottleneck, Q4 only saved `0.06 ms` over FP8 (`2.88 vs 2.94 ms`) for `245 MB` extra RAM — reverted in favor of bit-exact FP8.

---

## Apple M5 Max Metal 4 Next-Wave Push (`feat/metal-m5-next-wave`, 2026-12-01)

### Measured A/B Results on Apple M5 Max (40 GPU cores, 128 GiB, AC power)

| Workload | Before (`v0.4.1` `204afb4`) | After (`feat/metal-m5-next-wave`) | Delta | Notes |
|---|---:|---:|---:|---|
| 4K Prefill (`chunk=2048`) | `2,427.6 tok/s` (`1.687 s`) | **`2,719.2 tok/s`** (`1.506 s`) | **+12.0%** | `Attention+SConv` `157.84 -> 98.48 ms` (-37.6%), `AttnRes+LoopCtrl` `63.54 -> 53.94 ms` (-15.1%), `MoE NVFP4` `422.85 -> 413.67 ms` |
| 8K Prefill (`chunk=2048`) | `2,400.8 tok/s` (`3.412 s`) | **`2,707.0 tok/s`** (`3.026 s`) | **+12.8%** | `BK=64` FlashAttention-2 + `ctrl_gf_blend_prefill64` + pipelined MoE prefetch |
| 32K Prefill (`chunk=2048`) | `1,696.4 tok/s` (`19.317 s`) | **`2,091.5 tok/s`** (`15.667 s`) | **+23.3%** | 32K Needle-in-a-Haystack (`32,048` tok) **EXACT PASS** (`AZURE-FALCON-7492`) |
| 128K Prefill (`chunk=2048`) | `823.8 tok/s` (`159.109 s`) | **`1,368.8 tok/s`** (`95.753 s`) | **+66.2%** | **5.86×** vs `m04` `233.6 tok/s`; `BK=64` bulk interior fast-path + single `block_table` lookup/page |
| Raw Decode (`T=1`, no spec) | `64.29 tok/s` (`15.55 ms/tok`) | **`66.20 tok/s`** (`15.11 ms/tok`) | **+3.0%** | Vectorized `attn_res_kernel` pass-2 (`bfloat4`/`float4`, zero local array spill) |
| Canary DFlash 2 `k=7` (`323`) | `152.69 tok/s` (`step=36.49 ms`) | **`160.69 tok/s`** (`step=34.67 ms`) | **+5.2%** | `draft 2.59 -> 2.17 ms` (-16.2%, Hot-64K), `verify 33.21 -> 31.81 ms`, exact `33/49 (67.3%)` |
| Sampled DFlash 2 (`temp=0.60, top_p=0.95`) | `68.1 tok/s` (`v0.4.1`) | **`109.9 tok/s`** (`256 tok / 2.33 s`) | **+61.4%** | Combined PR #26 Block Verification + Hot-64K + Wave-4 verify kernels |

### Accepted Levers
- **`q_transpose_half_kernel` + `BK=64` FlashAttention-2 (`attention_fp8_prefill64_bk64_kernel`, `attention_local_prefill64_bk64_kernel`):** Transposes `Q` into contiguous `[H, T, 128]` `half` reusing `b_moe_w2_out` (zero extra VRAM), feeding `device half` `tQ` directly to Metal 4 `matmul2d` so the full `32 KB` TG holds `sKV[64*128]` + `sS[64*64]`. Doubles `BK` (`32 -> 64`), halves loop iterations and barriers, uses one `block_table[kp0 >> 6]` lookup per 64-token page, adds a bulk interior fast-path skipping causal + `rel_logits` checks, uses native `exp2()`, and skips `cO` rescaling via per-simdgroup `sNeed` flags.
- **Vectorized `attn_res_kernel` Pass 2:** Eliminates dynamic-indexed `float acc_reg[12]` stack spill in favor of 3 explicit `float4` registers and coalesced `bfloat4`/`float4` loads and stores (`AttnRes+LoopCtrl` `-15.1%` prefill, `+3.0%` raw decode).
- **`ctrl_gf_blend_prefill64_kernel`:** `64×64×64` Metal 4 MPP tile (2× M reuse of `gain_w`/`forget_w`) with coalesced `float4` TG epilogue.
- **Software-Pipelined MoE NVFP4 Prefill (`moe_nvfp4_w13_t64k128_kernel`, `moe_nvfp4_w2_t64k128_kernel`):** Prefetches next `k0 + 128` weight & scale registers before `op.run` to overlap DRAM/L2 loads with Neural Accelerator MMA (`MoE NVFP4` `422.85 -> 413.67 ms`).
- **Single-Pass `n=5..8` `moe_nvfp4_w2_dedup_active_kernel` + `kE2M1PairHalf` LUT:** Eliminates double `w2` weight reads on experts hit by 5–8 tokens during `T=8` verify (`verify 32.64 -> 31.81 ms`).
- **Frequency/Merge-Ranked ASCII Hot-64K DFlash 2 Draft Head (`WARPGRID_DFLASH2_HOT_VOCAB`, default `65536`):** Cuts draft LM head and `dflash2_topk16_split` scan by `3.05×` (`draft 2.59 -> 2.17 ms`) with bit-exact `33/49 (67.3%)` canary acceptance.

---

## Apple M5 Max Metal 4 4K Prefill #1 Push (`feat/metal-m5-4k-prefill`, 2026-12-01)

### Measured A/B Results on Apple M5 Max (40 GPU cores, 128 GiB, AC power)

| Workload | Before (`v0.4.7` `a050693`) | After (`feat/metal-m5-4k-prefill`) | Delta | Notes |
|---|---:|---:|---:|---|
| 4K Prefill (`chunk=4096`, cold median of 3) | `2,813.1 tok/s` (`1.456 s`) | **`3,124.9 tok/s`** (`1.311 s`, peak **`3,132.7`**) | **+11.1%** | Beats `other engines` `3,011.0 tok/s` (+3.8%); **`+14.9%`** vs `v0.4.7` `2,719.2`; `gpu_total 1,349.2 -> 1,203.3 ms` (`3,404 tok/s` pure GPU) |
| 4K Prefill (`chunk=2048`, cold median of 3) | `2,736.0 tok/s` (`1.497 s`) | **`2,991.1 tok/s`** (`1.369 s`, peak **`2,997.1`**) | **+9.3%** | `+10.0%` vs `v0.4.7` `2,719.2` |
| 8K Prefill (`chunk=4096`) | `2,707.0 tok/s` (`3.026 s`) | **`3,154.3 tok/s`** (`2.597 s`) | **+16.5%** | `MoE NVFP4 776.8 -> 657.0 ms` (-15.4%), `MoE MXFP8 80.3 -> 68.0 ms` (-15.3%) |
| 32K Prefill (`chunk=4096`) | `2,091.5 tok/s` (`15.667 s`) | **`2,571.0 tok/s`** (`12.745 s`) | **+22.9%** | Zero regression |
| 128K Prefill (`chunk=4096`) | `1,368.8 tok/s` (`95.753 s`) | **`1,462.5 tok/s`** (`89.622 s`) | **+6.8%** | **6.26×** vs `m04` `233.6 tok/s` |
| Raw Decode (`T=1`, Canary `323`) | `87.5 tok/s` | **`87.32 tok/s`** (`11.45 ms/tok`) | **parity** | Exact `323` PASS; decode path untouched |
| Canary DFlash 2 `k=7` (`323`) | `160.7 tok/s` (`step=34.67 ms`) | **`164.34 tok/s`** (`step=33.90 ms`) | **+2.3%** | `draft 2.22 + verify 31.00 ms`, exact `33/49 (67.3%)` |

### Accepted Levers
- **3-Pass Parallel Multi-TG MoE Token Grouping (`moe_group_hist_kernel`, `moe_group_scan_kernel`, `moe_group_scatter_kernel`) + Vectorized `moe_reduce_k_vec4_kernel`:** Replaced the 1-TG 65,536-iteration serial `topk_ids` scan (`moe_group_tokens_kernel`) with 32-partition parallel histogram + exclusive prefix scan + TG-cached deterministic scatter (preserving bit-exact `sorted_tk` order) plus `bfloat4` `moe_reduce_k_vec4`. Cut `MoE NVFP4` `776.8 -> 657.0 ms` (-119.8 ms) and `MoE MXFP8` `80.3 -> 68.0 ms` (-12.3 ms).
- **Fused `attn_prep_q_r_transpose_half_kernel` + `rel_logits_matmul_tiled128x64_kernel`:** Fuses Q L2-clip/log-scaling directly into transposed `[H, T, 128]` `half4` output (eliminating `b_Q` write + `q_transpose_half` dispatch, `-2.42 GB` DRAM traffic per 4K prefill) and halves `rel_logits` threadgroups via `128×64` Metal 4 MPP tiling (`Attention + SConv 194.0 -> 186.4 ms`).
- **Metal 4 `bf16_gemm_tiled128x64_kernel` + Vectorized `split_qrgs_vec4_kernel` / `split_kv_vec4_kernel`:** `128×64` MPP tile for `M >= 128` dense BF16 projections plus `bfloat4` splits (`Dense Projs 183.7 -> 178.7 ms`).
- **Sliding-Window `bfloat4` `sconv_static_prefill_vec4_kernel` / `sconv_dynamic_prefill_vec4_kernel` + Fused `attn_res_nq3_kernel`:** Cuts SConv input DRAM reads 4× via a 16-token register sliding window and streams `stack[0..num_stack]` once instead of 3× on global-layer `nq=3` AttnRes (`AttnRes + LoopCtrl 110.1 -> 108.7 ms`).
- **Software-Pipelined `uint4` MXFP8 MoE Prefill + Clamped `fast::tanh` / `fast::exp`:** Overlaps MXFP8 `w13`/`w2` E4M3 weight loads with `op.run` and uses clamped hardware SFU `fast::tanh` / `fast::exp` in `safe_tanh` and MoE `w13` SwiGLU epilogues (`-13 ms`, exact canary parity).
- **Startup GPU Scratch Buffer Pre-Wiring (`MTLBlitCommandEncoder` in `load()`):** Eliminates the ~140 ms first-request macOS page-fault stall on untouched `MTLResourceStorageModeShared` scratch buffers so even cold first-pass 4K prefill hits `3,125–3,133 tok/s`.

### Rejected Experiments (Reverted & Recorded)
- **`M=128, N=32, K=256` Hybrid-Worklist MoE Prefill:** Non-native `N=32` MMA tile on Apple M5 Max Neural Accelerators regressed `MoE NVFP4` `662.7 -> 1,086.7 ms` (`inter=1152` also required `% 128 == 0` tail handling).
- **`M=128, N=64, K=128` 8-Simdgroup (`32 KB` TG) MoE Prefill:** Halving TG concurrency from 2 to 1 TG/core regressed `MoE NVFP4` `662.7 -> 674.0 ms`.
- **`MTLResourceStorageModePrivate` Scratch Buffers:** Regressed 4K prefill `3,103.6 -> 3,014.6 tok/s` (`MoE NVFP4 662.7 -> 677.0 ms`) on Apple unified memory.
- **On-the-Fly Scalar `rel_logits` in `attention_*_prefill64_bk64`:** Computing 16-dim `R @ rel_proj_t` dot products in scalar ALU inside the inner `kp0` loop added register/ALU pressure (`chunk=4096 3,103.6 -> 3,063.3 tok/s`) compared to keeping `rel_logits_matmul_tiled128x64` on the Neural Accelerator.
