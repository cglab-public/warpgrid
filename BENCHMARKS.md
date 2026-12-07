# `warpgrid` Benchmarks & Performance Metrics

All performance figures in this document are measured directly on real hardware with explicit **commit**, **checkpoint/quant**, **precision flags**, **prompt/output lengths**, **sampling settings**, and **measurement method** so every cross-platform comparison is apples-to-apples.

## Measurement Methodology

Three distinct metrics appear in the tables below — they are **never mixed**:

1. **CLI `c=1` (`--bench --bench-tokens 128`):** Single-request decode speed (`tok/s` and `ms/tok`), `temp=0`, prefix cache OFF (`cached=0`).
2. **HTTP SSE Wall & Pure Decode (`c=1 / 8 / 32 / 64`):** `n=c` simultaneous streaming `POST /v1/chat/completions` requests with unique per-request prefix salts (`cached=0`), `temp=0`, `enable_thinking=false` (where supported), `128` output tokens per request:
   - **SSE Wall (`tok/s`):** `total_output_tokens / total_wall_time` (includes all `c` cold prefills, queueing/TTFT, ramp-up/drain, and HTTP SSE framing).
   - **Pure Decode (`tok/s`):** `total_output_tokens / (total_wall_time - median_TTFT)`.
3. **Steady-State GPU Batch Decode (`c / step_ms`):** In-flight saturated GPU decode step rate once all `c` slots are active (excludes prefill/TTFT and HTTP framing; noted explicitly wherever reported).

---

## 1. Apple M5 Max (128 GiB Unified Memory, Metal 4 — `141566b`)

Measured hardware (`bench_hw/hw_probe_metal.mm`): **40 GPU cores**, **477.17 GB/s** D2D memory bandwidth (`465.69 GB/s` read-only stream), **59.68 TFLOPS** FP16 compute.

### `Qwen4-35B-A3B-NVFP4` — Metal 4 Wave-2 + Wave-3 Hill-Climb (`v0.7.5` → `141566b`)

Checkpoint: `RadixArk/Qwen4-35B-A3B-NVFP4` (`+ RadixArk/Qwen4-35B-A3B-Dflash2` where noted).
Method (prose): HTTP SSE `86 in / 128 out`, `temp=0`, `cached=0`, `enable_thinking=false`, `--max-slots 64 --max-seq-len 2048`.
CLI `c=1` (`61 in / 127 out`, `temp=0`): **`78.69 tok/s`** lossless (`96.99` w/ DF2 `k=7`), **`106.22 tok/s`** `--fast-fp8` (`123.35` w/ DF2 `k=7`).

| Mode | Concurrency | Baseline (`v0.7.5`) SSE / Pure | Wave-2 (`f40f766`) SSE / Pure | **Wave-3 (`141566b`) SSE / Pure** | Wave-3 Med TTFT | Gain vs Baseline (SSE / Pure) |
|---|---:|---:|---:|---:|---:|---:|
| **Lossless** (no spec) | `c=1` | 66.9 / 80.3 | 67.0 / 80.0 | **57.8 / 80.3** | 621.0 ms | 1.00× |
| **Lossless** (no spec) | `c=8` | 66.7 / 75.8 | 181.9 / 264.6 | **282.2 / 331.2** | 535.8 ms | **4.23× / 4.37×** |
| **Lossless** (no spec) | `c=32` | 64.1 / 71.7 | 211.5 / 318.7 | **383.2 / 436.2** | 1,299.2 ms | **5.98× / 6.08×** |
| **Lossless** (no spec) | `c=64` | 59.8 / 67.3 | 241.0 / 403.9 | **520.8 / 600.9** | **2,098.4 ms** *(6.53×↓)* | **8.71× / 8.93×** |
| **`--fast-fp8`** (no spec) | `c=1` | 87.6 / 104.1 | 90.8 / 107.3 | **87.6 / 107.8** | 274.4 ms | 1.04× |
| **`--fast-fp8`** (no spec) | `c=8` | 81.6 / 92.0 | 239.7 / 349.6 | **344.9 / 416.3** | 509.0 ms | **4.23× / 4.53×** |
| **`--fast-fp8`** (no spec) | `c=32` | 77.4 / 87.0 | 237.3 / 339.0 | **337.6–353.0 / 402.1–403.3** | 1,415.9–1,976.4 ms | **4.36×–4.56× / 4.62×** |
| **`--fast-fp8`** (no spec) | `c=64` | 78.3 / 88.1 | 276.9 / 432.5 | **454.3–470.2 / 523.6–534.6** | **2,099.8–2,388.3 ms** *(4.44×–5.07×↓)* | **5.80×–6.01× / 5.94×–6.07×** |
| **`--fast-fp8` + `WARPGRID_Q4_NVFP4_HEAD=1`** | `c=1 / 8 / 64` | — | — | **90.9 / 112.0** (`c=1`)<br>**343.5 / 413.1** (`c=8`)<br>**437.0 / 505.7** (`c=64`) | 264.8 ms / 501.9 ms / 2,548.7 ms | **+3.9%** (`c=1`), **+24%** (`c=64` via MPP) |
| **`WARPGRID_Q4_NVFP4_DENSE=1`** *(opt-in)* | `c=1 / 32 / 64` | — | — | **90.5 / 121.3** (`c=1`)<br>**378.7 / 437.5** (`c=32`)<br>**506.7 / 581.4** (`c=64`) | 360.2 ms / 1,453.3 ms / **2,077.7 ms** | **+51.1%** (`c=1`), **3.24×** (`c=64` via MPP) |

### `Qwen4-35B-A3B` & `Inkling-2-Mini` — C++20 Code Generation + `DFlash 2 k=7` (`141566b` / `f40f766`)

Method: HTTP SSE `127 in / 256 out` (C++20 lock-free SPSC ring buffer), `temp=0`, `cached=0`, `enable_thinking=false`, `--dflash2 ... --draft-k 7`, `--max-slots 16 --max-seq-len 2048`.

| Model & Mode | `c=1` SSE / Pure | `c=4` SSE / Pure | `c=8` SSE / Pure | Wave-3 vs Wave-2 (`c=8`) |
|---|---:|---:|---:|---:|
| **Qwen4 Lossless + DF2 `k=7`** *(no-spec `c=1`: 76.2 / 80.5)* | **138.8 / 153.8** *(1.91× vs no-spec)* | **142.5 / 148.6** | **180.2 / 193.5** | **+54.8% SSE / +55.0% Pure** |
| **Qwen4 `--fast-fp8` + DF2 `k=7`** *(no-spec `c=1`: 98.8 / 107.1)* | **159.4 / 182.0** *(1.70× vs no-spec)* | **128.3 / 135.4** | **191.8 / 207.0** | **+48.9% SSE / +47.0% Pure** |
| **Inkling-2-Mini Lossless + DF2 `k=7`** | **115.2 / 132.3** | **119.4 / 134.0** | **154.8 / 187.2** | Batched MPP verify (`f40f766`) |

> **Note 1 (Apple M5 Max mode selection — `--fast-fp8` is NOT always faster):** On M5 Max Metal 4 (`141566b` / `d36dced`), `--fast-fp8` wins at low concurrency (`c=1..8`, memory-bandwidth bound: `107.8` vs `80.3` pure at `c=1`, `344.9 / 416.3` vs `282.2 / 331.2` at `c=8`), whereas **100% Lossless is faster at `c=32..64`** (`383.2 / 436.2` vs `337.6–353.0 / 402.1–403.3` at `c=32`; **`520.8 / 600.9`** vs `454.3–470.2 / 523.6–534.6` at `c=64`). This gap is real and reproducible: at large `M`, `encode_linear_bf16` feeds BF16 directly into a `128×64` hardware tiled matmul (`pso_bf16_gemm_tiled128x64`) with zero dequantization ALU, while `encode_linear_fp8` uses a smaller `32×64` tile (`pso_fp8_gemm_mpp64`) plus per-element `kE4M3Lut` dequantization and row-scale epilogue. For single-user `c=1` no-spec, opt-in `WARPGRID_Q4_NVFP4_DENSE=1` reaches **`121.3–124.2 tok/s`** pure decode; for `c=1` code generation, `--fast-fp8 --dflash2 --draft-k 7` reaches **`182.0 tok/s`** pure decode.
>
> **Note 2 (Cross-platform Spark comparison):** On **lossless end-to-end SSE wall at `c=64`**, Apple M5 Max (`520.8 tok/s`, `2.10 s` TTFT) beats 1× DGX Spark (`346.6 tok/s`) and 2× DGX Spark `TP=2` lossless (`497.6 tok/s`). However, 2× DGX Spark `TP=2` wins with `--fast-fp8` (`572.0 tok/s` SSE wall) and on pure decode (`808.5 tok/s` lossless, `961.9 tok/s` `--fast-fp8`).

### `Inkling-2-Mini` — Metal 4 Concurrent Hill-Climb (`v0.7.5` → `f40f766`)

Checkpoint: `thinkingmachines/Inkling-2-Mini` (`+ incoai/Inkling-2-Mini-DFlash2` where noted).
Method: HTTP SSE `74 in / 128 out`, `temp=0`, `cached=0`, `--max-slots 64 --max-seq-len 2048`.

| Mode | Concurrency | Baseline (`v0.7.5`) SSE / Pure | **`f40f766` SSE / Pure** | Median TTFT | Gain vs Baseline (Pure) |
|---|---:|---:|---:|---:|---:|
| **Lossless** (no spec) | `c=1` | 72.9 / 82.8 | **73.4 / 83.4** | 208.3 ms | 1.01× |
| **Lossless** (no spec) | `c=8` | 149.7 / 193.9 | **183.4 / 253.3** | 1,540.3 ms | **1.31× (+30.6%)** |
| **Lossless** (no spec) | `c=32` | 166.5 / 222.5 | **198.9 / 283.6** | 6,151.6 ms | **1.27× (+27.5%)** |
| **Lossless** (no spec) | `c=64` | 167.8 / 226.4 | **206.0 / 301.1** | 12,552.0 ms | **1.33× (+33.0%)** |
| **Lossless + DFlash 2 `k=7`** *(prose)* | `c=1 / 8 / 32 / 64` | — | **45.9 / 140.8 / 178.7 / 193.6** SSE<br>**49.7 / 197.1 / 260.7 / 287.1** Pure | 0.21s / 2.08s / 7.21s / 13.77s | Batched MPP verify scales to `287.1` at `c=64` |

**Key `f40f766` + `141566b` Metal 4 optimizations:**
- **Qwen4 Wave-2 (`f40f766`):** True single-CB batched decode (`forward_batch_decode_greedy` / `forward_batch_decode_logits`), `MTLDispatchTypeConcurrent` for all 30 GDN layers + 10 Full Attention layers (`T >= 8`), raised `dedup` active-expert indirect MoE threshold from `T < 16` to `T <= 64`.
- **Qwen4 Wave-3 (`141566b` + MPP NVFP4 GEMM):** Unified multi-segment `encode_forward_hidden` powering **Ragged Batched Prefill** (`forward_ragged_prefill_greedy` + `qwen4_gather_rows_bf16_kernel`, packing up to `2,048` prompt tokens per CB), **Batched `DFlash 2` Verify** (`forward_batch_verify_greedy` / `forward_batch_verify_sampled` in 1 CB), opt-in streaming GPU BF16→NVFP4 head/dense quantization (`WARPGRID_Q4_NVFP4_HEAD=1` / `WARPGRID_Q4_NVFP4_DENSE=1`), **Metal 4 MPP `32×64×64` tiled NVFP4 GEMM** (`qwen4_linear_nvfp4_mpp64_kernel` for `M >= 4`), and NVFP4 `stack_linears` QKVZ/QKV+Idx fusion.
- **Inkling Wave-2 (`f40f766`):** Extended batched MPP split-K attention (`did_batched_mpp_attn`) from `n_seq <= 8` verify-only to `n_seq <= 64, t_seq == 1` (`6,144 → 48` dispatches/step), plus bit-exact `sconv_static_batched_t1_kernel` (`6,144 → 96` dispatches/step).

---

## 2. Cross-Platform `Qwen4-35B-A3B-NVFP4` Like-for-Like Comparison (`v0.7.5` / `f40f766`)

All HTTP SSE rows below use `temp=0`, `cached=0`, `enable_thinking=false`, `128` output tokens (`~60–86` input tokens), no speculative decoding:

| Platform | Commit | Mode | CLI `c=1` | SSE `c=8` (Wall / Pure) | SSE `c=32` (Wall / Pure) | SSE `c=64` (Wall / Pure) | `c=64` Med TTFT |
|---|---|---|---:|---:|---:|---:|---:|
| **AMD MI350X (288 GB, `gfx950`)** | `05121b8` / `v0.7.5` | Lossless | **230.4** | **1,126.6 / 1,301.1** | **2,505.9 / 3,335.5** | **3,089.7 / 4,554.6** | 709.3 ms |
| **AMD MI350X (288 GB, `gfx950`)** | `05121b8` / `v0.7.5` | `--fast-fp8` | **251.3** | **1,221.1 / 1,410.4** | **2,525.7 / 3,480.7** | **3,151.7 / 4,767.9** | 675.7 ms |
| **RTX PRO 6000 (96 GB, `sm_120a`)** | `v0.7.5` | Lossless | **189.5** | — | — | **1,806.1 / 2,144.6** | — |
| **RTX PRO 6000 (96 GB, `sm_120a`)** | `v0.7.5` | `--fast-fp8` | **278.1** *(DF2: 302.3)* | — | — | **2,076.9 / 2,505.8** | — |
| **2× DGX Spark `TP=2` (`sm_121a`)** | `v0.7.5` | Lossless | *(SSE `c=1`: 54.3 / 57.0)* | **234.2 / 289.3** | **409.0 / 612.9** | **497.6 / 808.5** | 6,330.4 ms |
| **2× DGX Spark `TP=2` (`sm_121a`)** | `v0.7.5` | `--fast-fp8` | *(SSE `c=1`: 103.8 / 112.9)* | **329.7 / 430.1** | **505.7 / 779.4** | **572.0 / 961.9** | 5,805.8 ms |
| **1× DGX Spark (`sm_121a`)** | `v0.7.5` | Lossless | **40.6** *(DF2: 51.7)* | **162.7 / 196.7** | **284.9 / 405.1** | **346.6 / 529.7** | 8,169.4 ms |
| **1× DGX Spark (`sm_121a`)** | `v0.7.5` | `--fast-fp8` | **94.4** *(DF2: 84.3)* | **233.7 / 298.1** | **343.7 / 492.6** | **409.6 / 638.7** | 7,174.5 ms |
| **Apple M5 Max (128 GB, Metal 4)** | `141566b` | Lossless | **78.7** *(DF2: 97.0)* | **282.2 / 331.2** | **383.2 / 436.2** | **520.8 / 600.9** | **2,098.4 ms** |
| **Apple M5 Max (128 GB, Metal 4)** | `141566b` / `d36dced` | `--fast-fp8` | **106.2** *(DF2: 123.4; NVFP4 dense: 121.3)* | **344.9 / 416.3** | **337.6–353.0 / 402.1–403.3** | **454.3–470.2 / 523.6–534.6** | **2,099.8–2,388.3 ms** |

### Steady-State Saturated GPU Batch Decode (`MI350X`, `~1,030 in / 256 out`, `temp=0`, `cached=0`)

Measured as `c / step_ms` once all `c` slots are saturated (`v0.7.3` `aedb222`; `src/models/qwen4/rocm/` is unchanged through `f40f766`):

| Mode | `c=1` | `c=8` | `c=32` | `c=64` | `c=64` Step Time |
|---|---:|---:|---:|---:|---:|
| **Lossless** | **233.2 tok/s** | **1,473.1 tok/s** | **4,712.4 tok/s** | **7,214.0 tok/s** | `8.87 ms` |
| **`--fast-fp8`** | **249.8 tok/s** | **1,632.2 tok/s** | **5,035.8 tok/s** | **7,863.6 tok/s** | `8.14 ms` |

---

## 3. Small-Box Footnote — Apple M4 Mac mini (16 GB) & QSA Sparse KV NVMe Offload

- **`Qwen4-35B-A3B-Q3` (`Q3_G32_SYM_FP8`, `3.25 bpw`, `cos=0.986`, wired LRU + `MTLIOCommandQueue` + `--ssd-cache`, zero swap):** **`13.5 tok/s`** HTTP / **`15.8 tok/s`** pure decode at **131K context**, **5/5 tool-call PASS** (`30.3 tok/s` on `Q2_G32` 100% RAM).
- **`Qwen4-35B-A3B-Q3` Extended-Context Capacity (`QSA Sparse KV NVMe Offload`, `--fast-fp8 --max-slots 1`, auto-enabled when `--max-seq-len > 131,072` exceeds KV RAM budget):**
  - `--max-seq-len 524288` (38-token `--bench` prompt, not filled-context throughput): `idx_comp_k=0.31 GiB` (est KV `0.43 GiB`), expands Cold-MoE pool from `5,218` → **`7,071` hot experts (`8.42 GiB`)**, `9.37 tok/s` cold-start decode (`17*19=323` PASS).
  - `--max-seq-len 1048576` (38-token `--bench` prompt, not filled-context throughput): `idx_comp_k=0.63 GiB` (est KV `0.74 GiB`), **`6,808` hot experts (`8.10 GiB`)**, `11.25 tok/s` decode (`17*19=323` PASS).
  - **M4 Mac mini (16 GB) NIAH** (`--max-seq-len 524288`, offload **auto-enabled by `--max-seq-len 524288`**; prompts below 131K): **2/2 PASS** — `6,045 tok` @ 15% depth (`TG-49281`, `58.9 s` wall) and `18,190 tok` @ 35% depth (`Pistachio gelato`, `154.2 s` wall).
  - **M4 Mac mini (16 GB) Filled-Context >131K NIAH** (`Qwen4-35B-A3B-Q3` `Q3_G32 + --fast-fp8 + Cold-MoE`, `--max-seq-len 262144 --max-slots 1`, `temp=0`, `thinking=off`, offload **auto-enabled**, `idx_comp_k=0.16 GiB`, `7,202` hot experts / `8.57 GiB`): **`153,781` filled prompt tokens** (needle @ 25% depth / ~38.4K tok) — **PASS** (`TG-49281`, `Halifax`, `Dr. Elena Vance`, exact surrounding sections `0750`–`0751`), cold one-shot prefill/TTFT **`1,936.27 s`** (`79.4 tok/s`), **decode @ 153.8K depth: `7.59 tok/s`** (`131.8 ms/tok`, `gen=63`), logical KV `pread()` `42.0 MB/tok` (`0.32 GB/s`), physical `disk0` SSD I/O during decode **`1,516.8 MB` (`185.8 MB/s`, ~57% physical SSD / ~43% page cache)**, peak RSS **`8.77 GiB`**, **zero swap growth** (`796.6 MB → 788.6 MB`). *(Note: cold 154K one-shot prefill is a worst-case synthetic NIAH test; real coding sessions grow to 150K+ incrementally across turns/tool calls, so decode tok/s at depth is the interactive metric.)*
  - **M4 Mac mini (16 GB) Incremental Multi-Turn Coding Session (`25.8K → 153.4K` tokens, 10 turns):** Same config (`Qwen4-35B-A3B-Q3`, `Q3_G32 + --fast-fp8 + Cold-MoE MTLIOCommandQueue`, `--max-seq-len 262144 --max-slots 1`, `temp=0`, `thinking=off`, `idx_comp_k=0.16 GiB`, `7,202` hot experts / `8.57 GiB`). Appends exact assistant replies + `~9K–19K` token real C++/Metal source tool-output chunks per turn on slot 0. **In-place slot-0 prefix cache hit 100% on Turns 2–10** (`cached > 0` every turn). Because `--max-seq-len 262144 > 131,072` exceeds the KV RAM budget, `kv_nvme_active` (QSA Sparse KV NVMe offload) is **auto-enabled at startup from Turn 1 across all turns** (dense attention for `pos <= 2,048`, sparse QSA NVMe gather for `pos > 2,048`). Peak RSS **`8.77 GiB`**, **zero swap growth** (`788.6 MB → 775.8 MB`). Turn-10 recall of the Turn-1 needle (`RETRY_BACKOFF_SEED = 0x7A4F` in `src/retry_policy.cpp`) at `153,406` tokens: **PASS** (`"RETRY_BACKOFF_SEED is 0x7A4F, defined in src/retry_policy.cpp."`).

    | Turn | Total Context | Cached Prefix | New Tokens | Turn TTFT | Prefill (new) | Decode (gen) | Peak RSS | Swap Used | Offload Status |
    |---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
    | 1 | 25,800 | 0 | 25,800 | 340.01 s | 75.9 tok/s | 12.02 tok/s (64) | 8.67 GiB | 783.8 MB | QSA NVMe active (`pos > 2048`) |
    | 2 | 34,854 | 25,863 | 8,991 | 170.81 s | 52.6 tok/s | 11.59 tok/s (64) | 8.66 GiB | 783.8 MB | QSA NVMe active (`pos > 2048`) |
    | 3 | 48,303 | 34,917 | 13,386 | 248.81 s | 53.8 tok/s | 11.05 tok/s (64) | 8.69 GiB | 775.8 MB | QSA NVMe active (`pos > 2048`) |
    | 4 | 61,756 | 48,366 | 13,390 | 288.48 s | 46.4 tok/s | 11.44 tok/s (64) | 8.69 GiB | 775.8 MB | QSA NVMe active (`pos > 2048`) |
    | 5 | 77,619 | 61,819 | 15,800 | 296.64 s | 53.3 tok/s | 9.51 tok/s (64) | 8.71 GiB | 775.8 MB | QSA NVMe active (`pos > 2048`) |
    | 6 | 93,801 | 77,682 | 16,119 | 292.52 s | 55.1 tok/s | 8.84 tok/s (64) | 8.73 GiB | 775.8 MB | QSA NVMe active (`pos > 2048`) |
    | 7 | 112,815 | 93,864 | 18,951 | 347.66 s | 54.5 tok/s | 9.36 tok/s (64) | 8.74 GiB | 775.8 MB | QSA NVMe active (`pos > 2048`) |
    | 8 | 126,440 | 112,878 | 13,562 | 257.98 s | 52.6 tok/s | 9.31 tok/s (64) | 8.77 GiB | 775.8 MB | QSA NVMe active (`pos > 2048`) |
    | 9 | 141,842 | 126,503 | 15,339 | 309.38 s | 49.6 tok/s | 8.13 tok/s (64) | 8.76 GiB | 775.8 MB | QSA NVMe active (`pos > 2048`) |
    | 10 | 153,406 | 141,905 | 11,501 | 277.65 s | 41.4 tok/s | 6.44 tok/s (24) | 8.76 GiB | 775.8 MB | QSA NVMe active (`pos > 2048`) |

  - **M4 Mac mini (16 GB) 100K+ Incremental Prefill Optimization (Depth-First Mega-Batch + Sorted/Coalesced KV Gather, commit `54ae5fd`):** Profiling a 3-turn real C++/Metal session (`0 → 116.2K → 129.9K → 134.7K`) showed **80.6%** of baseline incremental chunk time (`T=256`, `4,719 ms/chunk`) sat in three phases: `moe_gpu` (`1,667 ms`, 35.3% — ungrouped Q3 MoE), `kv_pr` (`1,321 ms`, 28.0% — ~174K uncoalesced 4 KiB `pread`s/chunk after breadth-first Cold-MoE evicted the 10-layer KV files from page cache), and `moe_io` (`817 ms`, 17.3% — sync Cold-MoE LRU misses), because `cold_depth_first_ready()` disabled `forward_depth_first_mega` whenever `kv_nvme_active == true`. Enabling `forward_depth_first_mega` (`mega_T=4096`, `df_min_T=512`) with sorted contiguous-run NVMe KV gather (`<= 512 KiB/run`) delivered **`2.76×–3.87×`** prefill speedup (bit-exact, zero swap growth, peak RSS `8.70–8.73 GiB`, `gen=32`, `temp=0`):

    | Turn | Total Context | Cached Prefix | New Tokens | Baseline TTFT / Prefill | Optimized TTFT / Prefill | Speedup | Decode (Before → After) | Peak RSS | Swap Used |
    |---|---:|---:|---:|---|---|---:|---|---:|---:|
    | **Turn 1 (Cold Fill)** | 116,182 | 0 | 116,182 | 1,922.71 s (`60.4 tok/s`) | **497.34 s (`233.6 tok/s`)** | **`3.87×`** | 7.64 → 6.95 tok/s | 8.73 GiB | 820.9 MB |
    | **Turn 2 (~13.7K @ 116K)** | 129,907 | 116,213 | 13,694 | 261.15 s (`52.4 tok/s`) | **72.81 s (`188.1 tok/s`)** | **`3.59×`** | 8.67 → 6.96 tok/s | 8.70 GiB | 821.8 MB |
    | **Turn 3 (~4.8K @ 130K)** | 134,724 | 129,938 | 4,786 | 84.83 s (`56.4 tok/s`) | **30.70 s (`155.9 tok/s`)** | **`2.76×`** | 8.20 → 6.33 tok/s | 8.71 GiB | 822.1 MB |
- **Filled-Context >131K NIAH — Apple M5 Max (128 GB, `Qwen4-35B-A3B-NVFP4`, `--max-seq-len 262144 --max-slots 1`, `temp=0`, `thinking=off`, offload forced via `WARPGRID_Q4_KV_NVME=1`):**
  - **`164,131` filled prompt tokens** (needle @ 25% depth / ~41K tok): **PASS** (exact `TG-49281`, `Halifax`, and exact surrounding section numbers), prefill/TTFT **`155.13 s`** (`1,058 tok/s`), decode **`15.72 tok/s`** (`63.6 ms/tok`, `gen=64`), KV `pread()` volume **`42.0 MB/tok` (`0.66 GB/s` sustained over step; warm in macOS unified page cache on 128 GB RAM)**.
  - **M5 Max 4,896-tok NIAH depth sweep** (5%, 25%, 50%, 75%, 90%): **5/5 PASS resident** and **5/5 PASS with offload forced (`WARPGRID_Q4_KV_NVME=1`)**.
- **`Inkling-2-Mini-Q3` (`Q3Core/Q2Outer`, `--kv-int4` + `--ssd-cache`):** **`15.5 tok/s`** @ 16K (`131,072` ctx in `1.56 GiB` KV), **`585–850 ms`** 15K NVMe prefix restore.

---

## 4. Additional Architecture & Theory Docs

- [THEORY-METAL.md](THEORY-METAL.md) — Apple M5 Max measured bandwidth, FLOPS, and theoretical ceilings
- [THEORY-QWEN4.md](THEORY-QWEN4.md) — Qwen4-35B-A3B roofline analysis
- [THEORY-RTX6000.md](THEORY-RTX6000.md) — RTX PRO 6000 Blackwell (`sm_120a`) roofline analysis
- [RECIPES.md](RECIPES.md) — Ready-to-run launch scripts for all platforms
