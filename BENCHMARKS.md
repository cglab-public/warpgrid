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

## 1. Apple M5 Max (128 GiB Unified Memory, Metal 4 — `f40f766`)

Measured hardware (`bench_hw/hw_probe_metal.mm`): **40 GPU cores**, **477.17 GB/s** D2D memory bandwidth (`465.69 GB/s` read-only stream), **59.68 TFLOPS** FP16 compute.

### `Qwen4-35B-A3B-NVFP4` — Metal 4 Concurrent Hill-Climb (`v0.7.5` → `f40f766`)

Checkpoint: `RadixArk/Qwen4-35B-A3B-NVFP4` (`+ RadixArk/Qwen4-35B-A3B-Dflash2` where noted).
Method: HTTP SSE `86 in / 128 out`, `temp=0`, `cached=0`, `enable_thinking=false`, `--max-slots 64 --max-seq-len 2048`.
CLI `c=1` (`61 in / 127 out`, `temp=0`): **`78.69 tok/s`** lossless (`96.99` w/ DF2 `k=7`), **`106.22 tok/s`** `--fast-fp8` (`123.35` w/ DF2 `k=7`).

| Mode | Concurrency | Baseline (`v0.7.5`) SSE / Pure | **`f40f766` SSE / Pure** | Median TTFT | Gain vs Baseline (Pure) |
|---|---:|---:|---:|---:|---:|
| **Lossless** (no spec) | `c=1` | 66.9 / 80.3 | **67.0 / 80.0** | 308.9 ms | 1.00× |
| **Lossless** (no spec) | `c=8` | 66.7 / 75.8 | **181.9 / 264.6** | 1,758.2 ms | **3.49× (+249%)** |
| **Lossless** (no spec) | `c=32` | 64.1 / 71.7 | **211.5 / 318.7** | 6,516.6 ms | **4.44× (+344%)** |
| **Lossless** (no spec) | `c=64` | 59.8 / 67.3 | **241.0 / 403.9** | 13,704.2 ms | **6.00× (+500%)** |
| **`--fast-fp8`** (no spec) | `c=1` | 87.6 / 104.1 | **90.8 / 107.3** | 218.0 ms | 1.03× |
| **`--fast-fp8`** (no spec) | `c=8` | 81.6 / 92.0 | **239.7 / 349.6** | 1,342.6 ms | **3.80× (+280%)** |
| **`--fast-fp8`** (no spec) | `c=32` | 77.4 / 87.0 | **237.3 / 339.0** | 5,175.5 ms | **3.90× (+290%)** |
| **`--fast-fp8`** (no spec) | `c=64` | 78.3 / 88.1 | **276.9 / 432.5** | 10,645.0 ms | **4.91× (+391%)** |
| **Lossless + DFlash 2 `k=7`** *(prose)* | `c=1 / 8 / 32 / 64` | — | **65.1 / 67.1 / 72.5 / 47.9** SSE<br>**77.7 / 76.5 / 82.6 / 52.2** Pure | 0.32s / 1.87s / 6.91s / 14.27s | *(note 1)* |
| **`--fast-fp8` + DFlash 2 `k=7`** *(prose)* | `c=1 / 8 / 32 / 64` | — | **61.5 / 62.4 / 75.1 / 58.6** SSE<br>**68.7 / 70.0 / 84.0 / 64.1** Pure | 0.22s / 1.77s / 5.78s / 11.98s | *(note 1)* |

> **Note 1 (DFlash 2 on Qwen4 Metal):** On `f40f766`, `forward_batch_decode_greedy` / `forward_batch_decode_logits` (no-spec) runs single-CB batched dense/HC/MoE/LM-head + `MTLDispatchTypeConcurrent` GDN & Full Attention + `dedup` MoE (`T<=64`), whereas `forward_batch_verify_greedy` (DFlash 2) still loops per-slot sequentially. For high-concurrency Qwen4 serving on Apple Silicon (`c >= 8`), omit `--dflash2` until batched Metal verify lands; for `c=1` code/structured prompts, `--dflash2 --draft-k 7` hits up to **`123.35 tok/s`** CLI (`--fast-fp8`).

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

**Key `f40f766` Metal 4 optimizations:**
- **Qwen4:** True single-CB batched decode (`forward_batch_decode_greedy` / `forward_batch_decode_logits`), `MTLDispatchTypeConcurrent` for all 30 GDN layers + 10 Full Attention layers (`T >= 8`), raised `dedup` active-expert indirect MoE threshold from `T < 16` to `T <= 64`.
- **Inkling:** Extended batched MPP split-K attention (`did_batched_mpp_attn`) from `n_seq <= 8` verify-only to `n_seq <= 64, t_seq == 1` (`6,144 → 48` dispatches/step), plus bit-exact `sconv_static_batched_t1_kernel` (`6,144 → 96` dispatches/step).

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
| **Apple M5 Max (128 GB, Metal 4)** | `f40f766` | Lossless | **78.7** *(DF2: 97.0)* | **181.9 / 264.6** | **211.5 / 318.7** | **241.0 / 403.9** | 13,704.2 ms |
| **Apple M5 Max (128 GB, Metal 4)** | `f40f766` | `--fast-fp8` | **106.2** *(DF2: 123.4)* | **239.7 / 349.6** | **237.3 / 339.0** | **276.9 / 432.5** | 10,645.0 ms |

### Steady-State Saturated GPU Batch Decode (`MI350X`, `~1,030 in / 256 out`, `temp=0`, `cached=0`)

Measured as `c / step_ms` once all `c` slots are saturated (`v0.7.3` `aedb222`; `src/models/qwen4/rocm/` is unchanged through `f40f766`):

| Mode | `c=1` | `c=8` | `c=32` | `c=64` | `c=64` Step Time |
|---|---:|---:|---:|---:|---:|
| **Lossless** | **233.2 tok/s** | **1,473.1 tok/s** | **4,712.4 tok/s** | **7,214.0 tok/s** | `8.87 ms` |
| **`--fast-fp8`** | **249.8 tok/s** | **1,632.2 tok/s** | **5,035.8 tok/s** | **7,863.6 tok/s** | `8.14 ms` |

---

## 3. Small-Box Footnote — Apple M4 Mac mini (16 GB)

- **`Qwen4-35B-A3B-Q3` (`Q3_G32_SYM_FP8`, `3.25 bpw`, `cos=0.986`, wired LRU + `--ssd-cache`, zero swap):** **`13.5 tok/s`** HTTP / **`15.8 tok/s`** pure decode, **131K context**, **5/5 tool-call PASS** (`30.3 tok/s` on `Q2_G32` 100% RAM).
- **`Inkling-2-Mini-Q3` (`Q3Core/Q2Outer`, `--kv-int4` + `--ssd-cache`):** **`15.5 tok/s`** @ 16K (`131,072` ctx in `1.56 GiB` KV), **`585–850 ms`** 15K NVMe prefix restore.

---

## 4. Additional Architecture & Theory Docs

- [THEORY-METAL.md](THEORY-METAL.md) — Apple M5 Max measured bandwidth, FLOPS, and theoretical ceilings
- [THEORY-QWEN4.md](THEORY-QWEN4.md) — Qwen4-35B-A3B roofline analysis
- [THEORY-RTX6000.md](THEORY-RTX6000.md) — RTX PRO 6000 Blackwell (`sm_120a`) roofline analysis
- [RECIPES.md](RECIPES.md) — Ready-to-run launch scripts for all platforms
