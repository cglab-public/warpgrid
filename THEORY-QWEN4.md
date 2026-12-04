# Qwen4-35B-A3B-NVFP4 Theoretical Ceilings on NVIDIA GB10 (`spark-e068`)

## 1. Targets & Constraints

- **Target machine:** 1× NVIDIA DGX Spark (`spark-e068`, `10.1.1.59`), GB10 (`sm_121a`), 121.69 GiB unified LPDDR5X.
- **Checkpoint:** `RadixArk/Qwen4-35B-A3B-NVFP4` (46.92 GB; NVFP4 `group_size=16` on all 40 layers' 256 routed experts, FP8 on 128-shard PLE n-gram table, BF16 dense/attn/HC/shared/head) + `RadixArk/Qwen4-35B-A3B-Dflash2` (5-layer DFlash2 drafter, `block_size=8`).
- **Metrics:** `c=1` and `c=8` decode tok/s, prefill tok/s (4K/32K/128K), TTFT, cold startup.
- **Memory cap:** ≤ 105 GiB on 121.69 GiB unified RAM.
- **Context stability:** 128K–256K stable context (exact Needle-in-a-Haystack).
- **Quality policy:** Lossless w.r.t. `RadixArk/Qwen4-35B-A3B-NVFP4` first (greedy token parity against reference), then opt-in labelled lossy tier (`--fast-fp8`: NVFP4 dense/HC/head + FP8 KV).

## 2. Measured Hardware (`spark-e068`, GB10 `sm_121`)

From `bench_hw/hw_probe.cu` (idle GPU, 43°C, 113 GiB MemAvailable):

| Metric | Measured | Notes |
|---|---:|---|
| Device | NVIDIA GB10 (`sm_121`) | 48 SMs, 24.0 MB L2, 121.69 GiB unified RAM |
| Memory bandwidth (D2D `float4`, 512 MB × 20) | **222.30 GB/s** | 218.31 GB/s via `cudaMemcpy` |
| Compute (BF16 GEMM 4096³) | **85.58 TFLOPS** | 1.61 ms/iter |
| Compute (BF16 GEMM 8192³) | **95.74 TFLOPS** | ~47.9 TFLOPS practical @ 50% |

## 3. Exact Model Footprint (`Qwen4MoeForConditionalGeneration`)

- **Layers:** 40 total (`30× linear_attention` Gated DeltaNet + `10× full_attention` QSA every 4th layer: L3, 7, 11, 15, 19, 23, 27, 31, 35, 39).
- **Hyper-Connections (`Qwen4MoeTextGatedResidual`):** `hc_count = 4`, `hc_lowrank = 256`, `D = 2048` (`hc_D = 8192`), 2 blocks/layer + 1 final mixer.
- **PLE N-gram (`ple_layer_ids = [2]` → L1):** `ngram_size = 3`, `heads_per_ngram = 8` (16 heads × 128 dim = 2048), ~160M rows FP8 (~20.48 GB stored, only 2 KB read per decode token!), dilated `conv1d` (`k=4, d=3`).
- **Linear Attention (30 layers):** 16 K heads × 128, 32 V heads × 128, `conv1d` (`k=4`), FP32 recurrent state `S [32, 128, 128]` = 2.0 MiB/layer/slot.
- **Full Attention + QSA (10 layers):** 16 Q heads, 2 KV heads, `head_dim = 256`, sigmoid output gate, partial M-RoPE (`rotary_dim = 64`, `theta = 1e7`), QSA indexer (`n_heads=4, kv_heads=1, head_dim=128, compress_ratio=4, budget=2048`).
- **MoE (40 layers):** 256 routed experts (top-8, `inter=512`, NVFP4 `group_size=16`, `norm_topk_prob=true`) + 1 gated shared expert (`inter=512`, BF16).
- **LM Head:** `248,320 × 2,048` BF16 (untied).
- **Speculative heads:** 1× native MTP layer (`full_attention`) + external 5-layer `RadixArk/Qwen4-35B-A3B-Dflash2` (`block_size=8`, target layers `[19, 23, 27, 31, 35]`).

### Bytes Read per Emitted Token (`c=1`, Short Context, No Speculation)

| Component | Precision (Lossless) | Bytes / tok (Lossless) | Share | Bytes / tok (`--fast-fp8` NVFP4 dense+head) |
|---|---|---:|---:|---:|
| Hyper-Connections (80 blocks + final mixer) | BF16 | 686.0 MB | 12.9% | 192.9 MB |
| Linear Attention projections (30 layers) | BF16 | 2,023.2 MB | 38.0% | 569.0 MB |
| Full Attention + QSA projections (10 layers) | BF16 | 571.5 MB | 10.7% | 160.7 MB |
| PLE projections (L1 `key_proj` + `value_proj`) | BF16 | 41.9 MB | 0.8% | 11.8 MB |
| MoE Router + Shared Expert (40 layers) | BF16 | 293.7 MB | 5.5% | 82.6 MB |
| NVFP4 Routed Experts (40 layers × 8/256) | NVFP4 (`g=16`) | 566.2 MB | 10.6% | 566.2 MB |
| Gated DeltaNet Recurrent State R/W (30 layers) | FP32 | 125.8 MB | 2.4% | 125.8 MB |
| LM Head (`248,320 × 2,048`) | BF16 | 1,017.1 MB | 19.1% | 286.1 MB |
| **Grand Total** | | **5,325.4 MB (5.325 GB)** | **100%** | **1,995.1 MB (1.995 GB)** |

## 4. Theoretical Ceilings (1× GB10 @ 222.3 GB/s, 95.7 TFLOPS BF16)

### Single-User Decode (`c=1`, Short Context)

| Mode | Bytes / emitted token | Ceiling (@ 222.3 GB/s) | Notes |
|---|---:|---:|---|
| **Lossless, no speculation** | 5.325 GB | **41.7 tok/s** | 87.0% is BF16 dense + LM head |
| **Lossless + Native MTP (`k=1`, `a≈0.75`)** | ~3.45 GB | **~64.4 tok/s** | 1 full-attn MTP layer + 2-tok verify |
| **`--fast-fp8`, no speculation** | 1.995 GB | **111.4 tok/s** | NVFP4 dense/HC/head; 2.67× lossless ceiling |
| **`--fast-fp8` + DFlash2 (`k=7`, `a≈4.0`)** | ~1.0–1.2 GB | **~185–220 tok/s** | Dense + head amortized across 8 verify tokens |
| **SGLang reference (`RadixArk` NVFP4 + DFlash2, `cc=1`)** | — | **104.1 tok/s** *(measured)* | Target to beat on 1× DGX Spark |

### Long-Context Decode (`256K` Context)

Because QSA caps full attention to `budget = 2048` (+ up to 3 tail tokens = 2,051 KV tokens) across only 10 layers (`2 KV heads × 256 head_dim`):
- **QSA Indexer scan @ 256K:** `65,536 compressed groups × 128 × 2 B × 10 layers` = **167.8 MB** (BF16) or **83.9 MB** (FP8).
- **Sparse KV read @ 256K:** `2,051 tokens × 2 (K,V) × 2 heads × 256 × 2 B × 10 layers` = **42.0 MB** (BF16) or **21.0 MB** (FP8).
- Total attention overhead at 256K is only **~210 MB** (BF16) / **~105 MB** (FP8) — < 1 ms on GB10!

### Prefill (Compute Bound, Practical = 47.9 TFLOPS)

- Active linear params per token ≈ 3.1B → `~6.2 GFLOPs/token`
- **4K prefill practical ceiling:** `47,900 / 6.2` ≈ **7,700 tok/s** (BF16 dense)

### KV Cache & Memory Budget (≤ 105 GiB Cap on 121.69 GiB Unified RAM)

- **Weights (`RadixArk/Qwen4-35B-A3B-NVFP4`):** ~43.7 GiB (includes ~19.1 GiB FP8 n-gram table; vision dropped for text-only saves ~0.9 GiB).
- **Headroom under 105 GiB cap:** ~61 GiB.
- **Per-slot state:**
  - Gated DeltaNet recurrent state: `30 × 32 × 128 × 128 × 4 B` = **60.0 MiB/slot** (+ ~1.5 MiB conv1d).
  - Full-attention KV (`10 layers × 2 KV heads × 256 dim`): **20 KiB/tok** (BF16) or **10 KiB/tok** (FP8).
  - QSA compressed indexer K (`10 layers × 128 dim / 4`): **640 B/tok** (BF16).
- **Capacity:**
  - `8 slots × 256K context`: **41.8 GiB** (BF16 KV) or **21.8 GiB** (FP8 KV) → fits comfortably under 105 GiB!
  - `1 slot × 1M context`: **20.6 GiB** (BF16 KV) → fits easily!
