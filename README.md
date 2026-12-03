<p align="center">
  <img src="assets/warpgrid-logo.svg" alt="warpgrid" width="680" />
</p>

<h3 align="center">
  Bare-metal C++20/GPU LLM inference engine for unified-memory workstations &amp; local accelerators.
</h3>

<p align="center">
  <strong>Native NVIDIA CUDA · AMD ROCm/HIP · Apple Metal 4 · Multimodal Vision · GPU-Driven Multi-Node TP=2 RoCE RDMA · 3-Tier VRAM+RAM+NVMe Hybrid MoE · Persistent SSD Prefix Cache · 64-Slot Batched DFlash 2 · GPU-Native DRY · 262K Context</strong>
</p>

---

## Why `warpgrid`?

Modern LLM serving frameworks like vLLM are extraordinary pieces of software — engineered for datacenter fleets of H100/B200 GPUs with 3–8 TB/s of HBM bandwidth and hundreds of supported model architectures.

**Unified-memory workstations and local GPUs play by completely different physics:**

1. **Memory bandwidth is the entire game.** Machines like NVIDIA DGX Spark (GB10, `222 GB/s` LPDDR5X, `121 GiB` unified RAM) and Apple Silicon workstations pair huge unified memory pools with modest bandwidth compared to datacenter HBM. Every redundant DRAM read, extra kernel launch, or unquantized BF16 weight matrix directly caps `tok/s`.
2. **Novel architectures outrun generic frameworks.** Next-generation models like Thinking Machines' `Inkling-2-Mini` — with 4× looped transformer layers, Attention Residuals (`AttnRes`), dynamic short-convolutions (`sconv`), 128-expert NVFP4 MoE, and `DSpark` Markov speculative drafting — pay a steep tax in Python dispatch and generic fallback kernels.
3. **Single-binary simplicity.** Sometimes you don't want a 15 GB container, a 60-second Python boot, or a dependency tree of 200 packages just to serve a team of 8 developers from a single workstation.

**`warpgrid`** is a 100% from-scratch standalone **C++20/GPU** inference engine with native **NVIDIA CUDA (`sm_86`/`sm_89`/`sm_120a`/`sm_121a`)**, **AMD ROCm/HIP (`gfx950` CDNA 4 + portable `gfx1151` RDNA 3.5)**, and **Apple Silicon Metal 4** backends sharing a single portable C++20 host/HTTP/tokenizer/scheduler stack — engineered from first principles around GPU memory hierarchies, where every **warp** / **wavefront** / **SIMDgroup** and every GPU **grid** launch is hand-tuned to push close to the hardware bandwidth ceiling.

---

## Reference Benchmarks (NVIDIA DGX Spark — GB10, `sm_121a`)

Measured end-to-end on **`warpgrid v0.4.8`** serving official `thinkingmachines/Inkling-2-Mini` (`ed40e7da`) + `incoai/Inkling-2-Mini-DFlash2` (`4f9088ea`) with **GPU-native DRY ON by default**, **24–48 concurrent slots × 262,144 max context**, and **30/30 Quality Guard PASS** on a standard multi-workload HTTP/SSE benchmark harness:

### 1× &amp; 2× DGX Spark Leaderboard (`v0.4.8`, `--fast-fp8`)

| Workload | `warpgrid v0.4.8` (1× GB10) | `warpgrid v0.4.8` (`TP=2`, 2× GB10) | Nearest Published Competitor | Standing |
|---|---:|---:|---:|---|
| **Speedbench `ALL-73 c=1` (73 prompts)** | **89.9 geo / 90.5 med tok/s** | — | 86.9 (other engines) / 85.3 (other engines) | **#1** |
| **Thinking `c=1` (`3×2048`, `T=0.8`)** | **109.5 agg / 115.9 med tok/s** | — | 81.7 agg / 85.8 med (other engines) | **#1 (+35%)** |
| **Thinking `c=8` (`16×4096`, `T=0.8`)** | **289.5 agg / 40.5 med tok/s** | — | 268.3 agg (other engines) / 197.2 (other engines) | **#1 (+7.9%)** |
| **Thinking `c=24` (`48×4096`, `T=0.8`)** | **554.7 agg / 27.3 med tok/s** | — | 547.5 / 538 (other engines) / 394 (other engines) | **#1** |
| **Thinking `c=48` (`48×1024`, 0 failed)** | **631.2 agg tok/s** | — | `26.5 GiB` `MemAvailable` headroom | **48 slots** |
| **Decode Table `code c=1` / `prose ALL-73`** | **121.0 / 81.8 tok/s** | **178.6 med / 190.6 peak** (`T=0.7`) | 101.3 / 80.4 (1×) · 163–170.7 (2× TP=2) | **#1 Both** |
| **Prefill `4K / 8K / 32K / 128K` (CLI)** | **7,064 / 7,203 / 6,516 / 4,706 tok/s** | — | 6,667 (8K) / 6,206 (32K) (other engines) | **#1 (4K–128K)** |
| **Long-Context Decode `32K / 128K`** | **up to 83.0 / 71.6 tok/s** *(33.2 / 41.4 ms/step)* | — | 81.6 / 58.8 (other engines) | **#1 Both** |
| **Cached Prefix TTFT `32K / 128K`** | **0.335 s / 0.387 s** *(99.85% hit)* | — | 8.00 s (other engines) | **#1 (24× faster)** |
| **Needle-in-a-Haystack `128K / 240K`** | **PASS (29.6 s / 72.4 s)** | **3/3 exact PASS** | — | **#1 Fastest** |
| **Cold Server Startup / Quality Guard** | **7.6 s / 30/30 PASS** *(91.93 geo)* | **~6.5 s / 30/30 PASS** | — | **#1 (17× faster)** |

> **Precision & Methodology Disclosure:** `--fast-fp8` is an opt-in **lossy** tier (FP8 E4M3 global & local SWA KV cache + NVFP4 dense projections, 200K LM head, DFlash 2 drafter, and MoE layers 20–23; official NVFP4 MoE layers 0–19 unchanged). Without `--fast-fp8`, `warpgrid` serves the official NVFP4/MXFP8 MoE weights and BF16x/FP8 dense & head (still `30/30` Quality Guard PASS). Decode rows above come from a multi-workload HTTP/SSE benchmark harness with explicit workload shapes (`ALL-73`, `16×4096` / `48×4096` at `T=0.8`); CLI prefill (`7,203` 8K / `6,516` 32K) is measured via `--bench-prefill` while cold HTTP API prefill on `cmpbench.sh` measures `5,673` (8K) / `6,012` (32K) / `4,295` (128K) tok/s.

---

## Reference Benchmarks (Apple Silicon Metal 4 — M5 Max, 128 GiB Unified RAM)

Measured end-to-end on **`warpgrid v0.4.8`** (standalone `786 KB` macOS binary — zero Python/PyTorch/MLX dependencies — serving official `thinkingmachines/Inkling-2-Mini` NVFP4/MXFP8 + `DFlash 2`):

| Workload | `other engines` | `other engines` | `other engines` | **`warpgrid v0.4.8` (Metal 4)** | Standing |
|---|---:|---:|---:|---:|---|
| **Cold Server Load** | — | — | — | **1.18 s** (+0.07 s DFlash 2) | Direct unified-memory load |
| **4K Prefill (`chunk=4096`)** | 350–800 tok/s | 3,011.0 tok/s | ~1,981 tok/s | **3,124.9 tok/s** *(peak 3,132.7)* | **#1 (+3.8% vs other engines)** |
| **8K / 32K Prefill (`chunk=4096`)** | — | — | — | **3,154.3 / 2,571.0 tok/s** | Metal 4 MPP + FA2 |
| **128K Prefill (`chunk=4096`)** | — | ~1,100+ tok/s | — | **1,462.5 tok/s** | **#1 (+33% vs other engines)** |
| **Raw `T=1` Decode (no spec)** | 30–45 tok/s | 81.7 tok/s *(8-bit)* | — | **87.5 tok/s** | **#1 (+7.1% vs other engines)** |
| **Sampled DFlash 2 (official weights)** | — | — | 103.8 tok/s *(T=1.0)* | **109.9+ tok/s** *(T=0.60)* | **#1 Official Weights** |
| **Canary DFlash 2 `k=7`** | — | — | 128.8 peak *(4-bit)* | **164.34 tok/s** *(step 33.9 ms)* | **#1 (+27.6% vs peak)** |
| **Apple M4 Mac mini (16 GB, [`Q3`](https://huggingface.co/cglab-org/Inkling-2-Mini-Q3-warpgrid))** | 16.1 tok/s (`IQ2_XXS`) | — | — | **20.64** raw / **25.45** DFlash 2 (32K) · **29.2** warm / **65,536** ctx (`Q3Core/Q2Outer` + SSD cache) | **+58% vs `other engines`**, **90.0% HumanEval**, **<0.5s SSD reload** |

---

## Reference Benchmarks (AMD ROCm/HIP — Instinct MI350X, `gfx950` CDNA 4, 288 GiB HBM3E)

Measured end-to-end on **`warpgrid v0.5.0`** (`make ROCM=1` / auto-detected via `hipcc` + `rocminfo`, ROCm 7.2.0) serving official `thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2` with `--fast-fp8`, GPU-native DRY, HIP Graphs, and CDNA 4 FP8 MFMA (`16x16x128_f8f6f4`):

| Workload | `warpgrid v0.5.0` (1× MI350X `gfx950`) | Notes |
|---|---:|---|
| **4K Prefill (`chunk=4096`)** | **29,196 tok/s** *(peak 30,998, `0.140 s`)* | Double-buffered FP8 MFMA MoE + bank-conflict-free FA2 |
| **8K / 32K Prefill (`chunk=4096`)** | **25,982 / 22,210 tok/s** | `0.315 s` / `1.475 s` |
| **Raw `c=1` Decode (no spec)** | **120.9 tok/s** (`8.27 ms/tok`) | Fused triple-GEMV + `wo+sconv` + `moe_w2+sconv` + HIP Graphs |
| **DFlash 2 `k=7` `c=1` (`T=0` / `T=0.6+DRY`)** | **291.7 / 278.3 tok/s** (`draft=2.01 ms`) | GPU-side sampled verify + GPU sparse DRY (near-zero DRY tax) |
| **Concurrent `c=64` HTTP/SSE DFlash 2** | **4,081 tok/s** greedy / **3,363 tok/s** `T=0.6+DRY` | `63.8` / `52.5 tok/s/req`, `64/64 ok`, `batch_verify_graphs[65][9]` |
| **Live Agentic Coding (`omp`, 15K–49.5K ctx)** | **182–203 tok/s** (18K) · **102 tok/s** (49.5K) | `12/12` tool calls PASS, exact Metal token-for-token parity |
| **RDNA 3.5 Portability (`gfx1151` / AI Max+ 395)** | Compiles cleanly (`hipcc --offload-arch=gfx1151`) | Runtime `has_gfx950()` + `has_wave64()` guards with `wave32` fallbacks |

---

## Small-Box 3-Tier Hybrid MoE & Persistent NVMe Prefix Cache (`v0.5.0`)

`warpgrid v0.5.0` unlocks **64K+ context** on small-memory consumer GPUs and 16 GB Apple Silicon Macs while keeping high-RAM workstations 100% untouched:

- **6 GiB NVIDIA RTX 4050 Laptop (`sm_89`, `--hybrid --ssd-cache`):** Runs 12.9 GiB Q3 and 20.2 GB 5-shard NVFP4+MXFP8 checkpoints (`3.6×` larger than VRAM) at **16K–64K context** with 3-tier **VRAM + Host RAM + NVMe `mmap`** MoE + concurrent AVX2 CPU overlap (`18.1 tok/s` at 16K, `12.0–14.3 tok/s` at 50K, **3.22 s** 50K NVMe prefix reload across restarts).
- **16 GB Apple M4 Mac mini (`65,536` context, `iogpu.wired_limit_mb=14336`, `--low-mem --no-vision --ssd-cache`):**
  - **Memory profile (100%-resident `Q3Core/Q2Outer`, `hybrid=0`):** `11.54 GiB` weights (`L6..L17` looped core in `Q3_G64`, `L0..L5` & `L18..L23` outer layers in `Q2_G64`, vision dropped) + `1.50 GiB` 64K FP8 KV (`1 slot × 65,536`) + DFlash 2 (`W8A16 FP8`, `65K` draft vocab) = **`~12–14 GiB` total process footprint** (`~1.9 GiB` unused RAM immediately after load on a clean 16 GB host, `~13 GiB` wired under active generation, **zero active swap-in/swap-out churn**).
  - **Real multi-turn agentic coding session (live HTTP/SSE, `0` errors, `81.0%` prefix cache hit ratio):**

| Workload (16 GB Apple M4 Mac mini, `65,536` ctx) | `100% Resident` (`Q3Core/Q2Outer`, `hybrid=0`) | `Hybrid NVMe` (`All-Q3`, `10/12` outer tiered) |
|---|---:|---:|
| **Cross-Restart SSD Prefix Rehydration** | **405 ms** (`1,664 tok` / 26 blocks) | **483 ms** (`5,056 tok` / 79 blocks) |
| **Warm Short Canary (`30 tok`, DFlash 2)** | **29.18 tok/s** (`577 ms` TTFT) | **10.09 tok/s** (`1,545 ms` TTFT) |
| **Cached Follow-Up (`1.75K` ctx, `1.66K` cached)** | **19.86 tok/s** (`2.04 s` TTFT, `tool_calls`) | **6.69 tok/s** (`8.61 s` TTFT, `tool_calls`) |
| **Mid-Context Agentic Turns (`4.8K–8.9K` ctx)** | **19.40–19.60 tok/s** *(raw, `tool_calls`)* | **6.84–6.90 tok/s** *(DFlash 2)* |
| **10.2K Context Turn (`8.8K` cached, `572` gen)** | **18.52 tok/s** (`14.3 s` TTFT) | **6.84 tok/s** |
| **16K Prefill / Steady Chunk (`chunk=1024`)** | **102.1 tok/s** | **66.9 / 82.4 tok/s** *(double-buffered `F_NOCACHE`)* |
| **Memory & Swap Stability** | **~13–14 GiB** active (`~1.9 GiB` free at boot, `0` swap churn) | **10.99 GiB** peak wired (`11.8 GiB` budget, `0` OOM) |

---

## Architecture & Key Optimizations

- **Native AMD ROCm/HIP Backend (`src/rocm/`, `v0.5.0`):** CDNA 4 `gfx950` double-buffered FP8 MFMA (`16x16x128_f8f6f4`) grouped MoE, bank-conflict-free FA2 prefill, HIP Graph capture up to `B=64` slots, GPU-side sampled verify + GPU sparse DRY, fused triple-GEMV & `sconv` epilogues, and portable `wave32` (`gfx1151`) guards — reaching **29,196 tok/s** 4K prefill, **291.7 tok/s** `c=1` DFlash 2, and **4,081 tok/s** `c=64` live HTTP/SSE on 1× MI350X.
- **Pre-Blackwell CUDA (`sm_86`/`sm_89`), 3-Tier Hybrid MoE & Persistent NVMe Prefix Cache (`v0.5.0`):** Runtime compute-capability dispatch for Ampere/Ada GPUs, CUDA `Q3_G64`/`Q2_G64` + AVX2 CPU MoE executor, 3-tier VRAM+RAM+NVMe MoE engine (`--hybrid`), crash-safe SHA-256-fingerprinted NVMe `RadixPrefixCache` (`--ssd-cache`) across CUDA & Apple Metal, and multi-shard `model.safetensors.index.json` `mmap` loader.
- **Custom Blackwell NVFP4 & MXFP8 Tensor Core Kernels (`sm_121a` / `sm_120a`):** XOR-swizzled `K_STEP=256, BN=64` NVFP4 MoE TC kernels (`w13+SwiGLU+quant` and `w2`), single-pass pre-quantized NVFP4 W4A4 TC GEMM for dense projections & 200K LM head, and fused Blackwell FA2 FP8-KV prefill — delivering **7,203 tok/s** 8K prefill, **554.7 tok/s** `c=24`, and **289.5 tok/s** `c=8` on 1× DGX Spark.
- **Zero-Copy GPU-Driven Multi-Node `TP=2` Direct RoCE RDMA (`src/tp_comm.hpp`):** System-scope `st.release.sys` / `ld.acquire.sys` GPU-driven RDMA AllReduce with a dedicated poller thread (**14.6 µs median per AllReduce**, **8.2× faster**), full `TP=2` CUDA graph capture (`T=1..8`), rank-0-only DFlash 2, and `dlopen("libnccl.so.2")` / `dlopen("libibverbs.so.1")` zero hard dependencies — reaching **178.6 med / 190.6 peak tok/s** on 2× DGX Spark.
- **Inline `rel_logits` Blackwell FP8-KV Split-K TC Decode/Verify Attention:** Computes relative-position logits inline inside `m16n8k32` FP8 Tensor Core GQA-3 attention for both local SWA (default FP8 KV) and global paged KV (zero-spill `M_TILES=1`, wave-aligned split-K, **225.4 GB/s** at 149K = 82.6% peak LPDDR5X).
- **Exact Sampled Block Verification & 48-Slot Batched DFlash 2 (`CUDA` & `Metal 4`):** Sun et al. (ICLR 2025) Algorithm 1 on GPU with keyed-noise coupling, 65K hot-vocab MXFP8/NVFP4 batch DFlash 2 LM head, GQA-4 shared-KV TC draft attention, dynamic paged KV pool budgeting (`--kv-budget-gb`, 48 slots in 121 GiB), and opt-in `--fast-fp8` (`--head-nvfp4 --dense-nvfp4 --moe-nvfp4 --draft-nvfp4`).
- **GPU-Native Lazy DRY Loop Prevention & `min_p` Sampling (`<5 µs`):** Canonical `O(N)` reverse Z-algorithm DRY sampler with 7 code-safe sequence breakers (`\n`, `:`, `"`, `*`, `{`, `}`, `;`), exponent overflow clamp, zero-cost lazy gate (**0.0% overhead** on normal turns), and `<5 µs` sparse GPU logit application across CUDA & Metal, plus `min_p` and OpenAI `context_length_exceeded` 400 error JSON.
- **Apple Silicon Metal 4 MPP & 3-Pass Parallel MoE (`src/metal/`):** 3-pass 32-TG parallel MoE token grouping, fused Q-prep + transpose, `128×64` Metal 4 MPP tiling, sliding-window `bfloat4` SConv, software-pipelined MXFP8 MoE prefill, and runtime Metal 3.1 fallback — **#1 across every Apple M5 Max metric** (`3,125` 4K prefill, `1,463` 128K prefill, `87.5` raw decode, `164.3` canary).
- **Compact `Q3_G64` / `Q2_G64` Native MoE Quantizer (`scripts/quantize_q2.py`):** Activation-`imatrix` Lloyd-Max bit-split 3-bit/2-bit MoE weights delivering **90.0% HumanEval Pass@1** and **25.45 tok/s** coding on a **16 GB Apple M4 Mac mini**.
- **Paged Radix Prefix Cache & Native Multimodal Vision:** Block-size 64 paged FP8 global KV with tail-backoff checkpoints (`99.85%` 32K cached hit, `0.335s` TTFT), 63-bit image-hashed prefix caching, and zero-dependency 23-layer ViT (`Inkling2VisionModel`, CUDA `TP=1/TP=2` & Metal).

---

## Quick Start

### 1. Install (Prebuilt Binary or Build from Source)

**Option A — Download a prebuilt binary** from [GitHub Releases (`v0.5.0`)](https://github.com/cglab-public/warpgrid/releases/tag/v0.5.0):

```bash
# macOS Apple Silicon (arm64, macOS 15+, Metal)
curl -fL https://github.com/cglab-public/warpgrid/releases/download/v0.5.0/warpgrid-v0.5.0-macos-arm64.tar.gz | tar -xz

# NVIDIA DGX Spark (Linux aarch64, GB10 sm_121a, CUDA 13.0)
curl -fL https://github.com/cglab-public/warpgrid/releases/download/v0.5.0/warpgrid-v0.5.0-linux-aarch64-dgx-spark-cuda13.tar.gz | tar -xz
```

*(Checksums are included in `SHA256SUMS.txt` on the [release page](https://github.com/cglab-public/warpgrid/releases/tag/v0.5.0).)*

**Option B — Build from source** (auto-detects macOS/Metal, Linux/CUDA, or Linux/ROCm):
- **macOS (Apple Silicon M3/M4/M5):** Requires Xcode Command Line Tools (`clang++`, Metal framework; optional `xcrun metal` toolchain for precompiled `.metallib` embedding).
- **Linux (NVIDIA CUDA):** Requires CUDA Toolkit (12.8+ for `sm_121a`; pass `ARCH=sm_89` or `ARCH=sm_86` for Ada/Ampere) and `g++` (C++20).
- **Linux (AMD ROCm/HIP):** Requires ROCm 6.4+ / 7.x (`hipcc`, `rocminfo`, `hipBLAS`); `Makefile` auto-detects the GPU arch (`gfx950`, `gfx1151`, etc.) or pass `ROCM=1 ROCM_ARCH=gfx950`.

```bash
make -j
make test
```

This builds a single standalone binary: `./warpgrid` (and runs the portable C++20 host + GPU kernel unit test suite).

### 2. Serve (OpenAI-Compatible API)

```bash
# Download official weights + DFlash 2 drafter and serve (CUDA & Apple Metal)
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2
./warpgrid \
  --model ./Inkling-2-Mini \
  --dflash2 ./Inkling-2-Mini-DFlash2 \
  --draft-k 6 \
  --port 8888 \
  --max-slots 8 \
  --max-seq-len 139264 \
  --max-chunk 4096

# Multi-node CUDA Tensor Parallelism (TP=2 across 2x NVIDIA DGX Spark over 200GbE RoCE):
# Worker (Rank 1):
NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0 NCCL_IB_GID_INDEX=3 \
  ./warpgrid --model ./Inkling-2-Mini --dflash2 ./Inkling-2-Mini-DFlash2 --draft-k 7 \
  --tp-size 2 --tp-rank 1 --tp-master 192.168.100.59:29500
# Master (Rank 0, serves OpenAI HTTP/SSE on :8888):
NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0 NCCL_IB_GID_INDEX=3 \
  ./warpgrid --model ./Inkling-2-Mini --dflash2 ./Inkling-2-Mini-DFlash2 --draft-k 7 \
  --tp-size 2 --tp-rank 0 --tp-master 192.168.100.59:29500 --port 8888 --max-chunk 4096

# 16 GB Apple Silicon Macs (e.g., M4 Mac mini): pull the pre-quantized Q3 hybrid checkpoint (90% HumanEval)
hf download cglab-org/Inkling-2-Mini-Q3-warpgrid --local-dir ./Inkling-2-Mini-Q3
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2
./warpgrid \
  --model ./Inkling-2-Mini-Q3 \
  --dflash2 ./Inkling-2-Mini-DFlash2 \
  --draft-k 6 \
  --max-slots 1 \
  --max-chunk 256 \
  --max-seq-len 16384 \
  --port 8888
# (Tip: on 16 GB Macs, `sudo sysctl -w iogpu.wired_limit_mb=14336` unlocks `--max-seq-len 32768` at 0.71 GiB KV / 23.1 tok/s!)

# Or quantize your own Q3/Q2 checkpoint from official weights:
uv run --with numpy python3 scripts/quantize_q2.py \
  --src ./Inkling-2-Mini \
  --dst ./Inkling-2-Mini-Q3 \
  --keep-nvfp4-layers "" \
  --q3-layers 0,1,2,3,4,5,6,11,12,15,16,17,18,19,20,21,22,23 \
  --imatrix ./imatrix.bin \
  --drop-vision
```

Endpoints (see [OBSERVABILITY.md](OBSERVABILITY.md) for Prometheus, Datadog, and OpenTelemetry setup):
- `GET /health` *(always unauthenticated for liveness probes)*
- `GET /status` (live JSON snapshot: active/pending requests, per-slot KV occupancy, prefix-cache hit ratio, decode `tok/s`, DFlash 2 `mean_a`)
- `GET /metrics` (Prometheus / Datadog OpenMetrics text format)
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE & non-streaming, tool calls, `reasoning_content`, `cached_tokens` usage stats)

Optional authentication: pass `--api-key <key>` or set `WARPGRID_API_KEY=<key>` to require `Authorization: Bearer <key>` (or `X-API-Key: <key>`) on all endpoints except `GET /health`.

### 3. CLI Options

| Flag | Default | Description |
|---|---:|---|
| `--model <dir>` | *(required)* | Hugging Face model snapshot directory (NVFP4/MXFP8 or `Q2_G64`) |
| `--served-model-name <name>` | `Inkling-2-Mini` | Advertised model ID |
| `--port <int>` | `8888` | HTTP listen port |
| `--api-key <key>` | *(off)* | Optional auth key (also read from `WARPGRID_API_KEY`); requires `Authorization: Bearer <key>` or `X-API-Key: <key>` |
| `--max-slots <int>` | `8` | Max concurrent continuous-batching slots (`1..8`) |
| `--max-seq-len <int>` | `32768` | Max context length per slot (`139264` for ~136K/slot) |
| `--max-chunk <int>` | `512` | Max prefill chunk size (`4096` recommended) |
| `--dflash2 <dir>` | *(empty)* | Enable native DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2`) |
| `--draft-k <int>` | `0` | Max speculative draft tokens (`1..7`; `6` on Metal, `7` on CUDA) |
| `--draft-vocab-file <path>` | *(empty)* | Optional pruned frequency-ranked draft vocab binary (DSpark & CUDA DFlash 2) |
| `--otlp-endpoint <url>` | *(off)* | Optional OTLP/HTTP JSON trace exporter (e.g. `http://127.0.0.1:4318` for Datadog / OTel Collector) |
| `--moe-group-thresh <int>` | `64` | Token threshold `T` for grouped `cuBLASLt` NVFP4 MoE |
| `--tp-size <int>` | `1` | Tensor parallel world size (CUDA only; `1` or `2+` dividing KV heads & `inter`) |
| `--tp-rank <int>` | `0` | Tensor parallel rank (`0` = HTTP master, `1..tp_size-1` = workers) |
| `--tp-master <host:port>` | *(empty)* | TCP control bootstrap address for Rank 0 / workers (e.g. `192.168.100.59:29500`) |
| `--bench` / `--bench-tokens <N>` | `false` / `128` | Run standalone single-request decode benchmark |
| `--prompt <text>` | *(math canary)* | Custom prompt for `--bench` mode |
| `--bench-prefill <N>` | `0` | Run synthetic `N`-token prefill benchmark |
| `--profile` / `--no-graph` | `false` | Per-stage GPU timing breakdown |

---

## Roadmap

- ~~**Apple Metal Backend:**~~ Shipped (`src/metal/`, zero-Python/zero-MLX, M3/M4/M5 + 16 GB `Q2_G64`).
- ~~**DFlash 2 Block-Diffusion Speculative Drafting:**~~ Shipped on both Apple Metal and NVIDIA Blackwell CUDA.
- ~~**Paged Radix Prefix Cache & Chunked Prefill Interleaving:**~~ Shipped (`src/prefix_cache.hpp`, block-size 64 paged FP8 global KV on CUDA & Metal, leader/follower concurrent prefix sharing, chunked prefill interleaving).
- ~~**Multi-Node CUDA Tensor Parallelism (`TP > 1`) & Direct RoCE RDMA:**~~ Shipped (`src/tp_comm.hpp`, dynamic NCCL + TCP bootstrap + Direct `libibverbs` RoCE RDMA AllReduce).
- ~~**Native AMD ROCm/HIP Backend:**~~ Shipped (`src/rocm/`, CDNA 4 `gfx950` FP8 MFMA + portable RDNA 3.5 `gfx1151`).
- ~~**Small-Box 3-Tier Hybrid MoE & Persistent NVMe Prefix Cache:**~~ Shipped across CUDA & Apple Metal (`--hybrid`, `--low-mem`, `--ssd-cache`).
- **Multi-Model Support:** Generalize beyond `Inkling-2-Mini` to additional NVFP4 / MoE / dense Transformer families.

---

## License

MIT
