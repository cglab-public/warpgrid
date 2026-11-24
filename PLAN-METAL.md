# Inkling-2-Mini Apple Metal Backend — Experiment Plan & Log

## Targets & Constraints
- **Target hardware:** Apple **M5 Max** (40 GPU cores, 18 CPU cores, **477.17 GB/s** measured copy / **465.69 GB/s** read-only, **59.68 TFLOPS** FP16 MPS, 128 GiB unified RAM, 107.52 GiB recommended max WS).
- **ISA portability:** MSL 3.1+ (Apple9+ — compatible with M3/M4/M5).
- **Model:** `thinkingmachines/Inkling-2-Mini` official weights (`/Users/daniel/models/other engines/Youssofal--Inkling-2-Mini-other engines-Optimized-Quality/`, NVFP4 L00–L19 + MXFP8 L20–L23 + DSpark `mtp.safetensors`).
- **Local M5 Max baselines:**
  - `other engines` PR #32694 (`IQ4_NL`): 41.0 tok/s decode, 605 / 467 tok/s prefill.
  - `other engines` (`oQ4e`, quiet): 59.5 code / 57.2 prose, 1,807 / 1,783 / 1,349 tok/s prefill.
  - `other engines` (Optimized Quality, MTP): 83.3 code / 57.0 prose, 1,981 / 2,295 / 1,936 tok/s prefill.
- **Constraints:** Zero Python / PyTorch / MLX runtime dependencies; single `./warpgrid` binary via `Makefile`; preserve CUDA backend (`src/model.cu`, `src/kernels.cu`, `src/dspark.cu`) untouched; memory cap ≤ 100 GiB; noise-controlled A/B/A (`control → candidate → control`).

## Hill-Climb Ledger (`ledger-metal.jsonl`)

| Run | Story / Lever | Measured Result | % of Ceiling | Verdict |
|---|---|---|---:|---|
| `m00-hw-probe` | Story 1: M5 Max hardware probe (`bench_hw/hw_probe_metal.mm`) | 477.17 GB/s copy, 465.69 GB/s read, 59.68 TFLOPS FP16, 12.82 TFLOPS untiled BF16 | — | **Locked** |
| `m01-baseline` | Story 3: Metal v1 full 48-visit forward (`MTLResourceStorageModeShared`, `-fno-fast-math`) | Load 1.35 s; Canary `323` PASS; Tool `get_weather` PASS; SSE **33.17** code / **33.31** prose tok/s (TTFT 211 ms) | 38.7% (BF16) | **Baseline** |
| `m02-story4` | Story 4: W8A16 FP8 dense+LM head, vectorized NVFP4 MoE, multi-core loop ctrl, parallel `simd_max` router, single compute encoder, FP8 global KV, tiled BF16 GEMM | Load 1.25 s; Canary `323` PASS; Tool PASS; 14.5K Needle **3/3 exact PASS**; CLI **55.62 tok/s**; SSE **48.75** code / **48.87** prose (+47%, beats `other engines` 41.0) | 43.1% (W8A16) | **Accepted** |
| `m03-sb-moe` | Story 5 (rejected lever): Array-indexed `moe_small_batch_nvfp4` | Verify regressed 48.36 → 51.01 ms (`55.17 → 51.66 tok/s`, −6.4%) due to MSL thread-local register spilling | — | **Rejected** |
| `m03-story5-dspark` | Story 5: Metal `DSpark` (`mtp.safetensors`, FP8 W8A16) + zero-spill scalar-register `fp8_small_gemm` + exact `sconv` rollback (`--draft-k 5`) | Load 1.51 s; Canary `323` PASS; Tool PASS; 14.5K Needle **3/3 exact** (`decode 7.34 → 25.74 tok/s`, **3.5×**); SSE **70.38** code (peak **74.47**) / **46.23** prose (**+18.3%** vs `other engines`) | 30.2% (W8A16+DS) | **Accepted** |
| `m04-story6-qualify` | Story 6: Startup GPU-shape KV/slot budgeting, Split-K FP8 global decode attention, true batched `B=2..8` decode, grouped `simdgroup_matrix` NVFP4/MXFP8 MoE prefill, `simdgroup_matrix` FlashAttention-2 FP8 prefill | Load **1.21 s** (+0.31 s DSpark); SSE **72.72** code (peak **75.10**, **+22.2%** vs `other engines`) / **48.71** prose; 14.5K **3/3 exact** (**387.1** prefill / **53.06** decode); 4.1K prefix warm **358.2 ms** (**27.5×**); Ladder `c=1..8` up to **74.92 agg tok/s**; **132K 3/3 exact PASS** (**233.6** prefill / **18.8** decode / **860.9 ms** warm hit **656.9×**, RSS **18.5 GiB** ≤ 100 GiB) | 31.2% (W8A16+DS) | **Qualified** |
| `m05-story7-m4-mini` | Story 7: Native Apple M4 Mac mini (16 GB, no `xcrun metal`) build, `hw_probe_metal`, `make test` + `safe_tanh()` / `MTLMathFloatingPointFunctionsPrecise` fix | **99.22 GB/s** read BW, **3.48 TFLOPS** FP16, **2.02 TFLOPS** BF16 `simdgroup_matrix`, **11.84 GiB** GPU WS; **14/14 unit tests PASS** with 0 warnings on runtime MSL fallback; confirmed 18 GiB weights capacity-bound on 16 GB RAM | — | **Verified** |
| `m06-story8-dflash2` | Story 8: Native Metal **DFlash 2** (`incoai/Inkling-2-Mini-DFlash2`, 5-layer W8A16 FP8 SWA=2048 + top-16 path selector, `--dflash2`), `kE4M3Lut[256]`, branch-free `M=7/8` FP8 GEMM, deduplicated `T=2..8` NVFP4 MoE *(measured on battery)* | Load **1.18 s** (+**0.09 s** DFlash2); Canary `323` PASS; Tool PASS; SSE **80.16** code (peak **107.91**, **+34.7% med / +81.4% peak** vs `other engines`) / **55.60** prose (**+14.1%** vs DSpark); 14.5K **3/3 exact** (**427.4** prefill / **45.04** decode); `mean_a=4.70`, `draft=4.53 ms` | 34.4% (W8A16+DF2) | **Accepted** |
