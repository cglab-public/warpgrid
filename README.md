<p align="center">
  <img src="assets/warpgrid-logo.svg" alt="warpgrid" width="680" />
</p>

<h3 align="center">
  Bare-metal C++20/GPU LLM inference engine for unified-memory workstations &amp; local accelerators.
</h3>

<p align="center">
  <strong>Native NVIDIA CUDA · AMD ROCm/HIP · Apple Metal 4 · Mistral 5 NemoChonk (Nano 95B &amp; Flash 422B) · Meta Muse-Glimmer-1.5 + DFlash2 · Native Qwen4-FP8 · DeepSeek-V4.1-Flash TP=2 EXL3 · Adaptive-Looped Qwen4 · Multimodal Vision · GPU-Driven Multi-Node TP=2 RoCE RDMA · 3-Tier VRAM+RAM+NVMe Hybrid MoE · Persistent SSD Prefix Cache · 64-Slot Batched DFlash 2 · 2-Tier Loop Defense · Daemon Lifecycle CLI · 300K Context</strong>
</p>

---

## Why `warpgrid`?

Modern LLM serving frameworks like vLLM are extraordinary pieces of software — engineered for datacenter fleets of H100/B200 GPUs with 3–8 TB/s of HBM bandwidth and hundreds of supported model architectures.

**Unified-memory workstations and local GPUs play by completely different physics:**

1. **Memory bandwidth is the entire game.** Machines like NVIDIA DGX Spark (GB10, `222 GB/s` sustained STREAM LPDDR5X / `235 GB/s` peak empirical GEMV decode, `121 GiB` unified RAM) and Apple Silicon workstations pair huge unified memory pools with modest bandwidth compared to datacenter HBM. Every redundant DRAM read, extra kernel launch, or unquantized BF16 weight matrix directly caps `tok/s`.
2. **Novel architectures outrun generic frameworks.** Next-generation models like Thinking Machines' `Inkling-2-Mini` — with 4× looped transformer layers, Attention Residuals (`AttnRes`), dynamic short-convolutions (`sconv`), 128-expert NVFP4 MoE, and `DSpark` Markov speculative drafting — pay a steep tax in Python dispatch and generic fallback kernels.
3. **Single-binary simplicity.** Sometimes you don't want a 15 GB container, a 60-second Python boot, or a dependency tree of 200 packages just to serve a team of 8 developers from a single workstation.

**`warpgrid`** is a 100% from-scratch standalone **C++20/GPU** inference engine with native **NVIDIA CUDA (`sm_86`/`sm_89`/`sm_120a`/`sm_121a`)**, **AMD ROCm/HIP (`gfx950` CDNA 4 + portable `gfx1151` RDNA 3.5)**, and **Apple Silicon Metal 4** backends sharing a single portable C++20 host/HTTP/tokenizer/scheduler stack — engineered from first principles around GPU memory hierarchies, where every **warp** / **wavefront** / **SIMDgroup** and every GPU **grid** launch is hand-tuned to push close to the hardware bandwidth ceiling.

---

## Benchmarks &amp; Recipes

> **Single Source of Truth:** All platform/model benchmark tables, concurrency ladders, quality evals (`gbench` &amp; TEB), and measurement methodology live in **[BENCHMARKS.md](BENCHMARKS.md)**. Ready-to-run launch scripts, `v1.0.0` flags, and client configs live in **[RECIPES.md](RECIPES.md)**. See **[GitHub Releases (latest)](https://github.com/cglab-public/warpgrid/releases/latest)** for prebuilt binaries and release notes.

### `v1.0.0` Headline Summary

- **Metal 4.0 (Apple M5 Max 128 GB):** `Muse-Glimmer-1.5-30B-NVFP4` hits **`103.6 tok/s`** at `c=16` 20K ctx and **`39.2 tok/s`** at `c=4` 20K ctx (`26.5 → 39.2 tok/s`, `+47.9%` with packed batched DFlash2; vs `v0.10.0` short-ctx `k=0` `50.2–56+ tok/s`), with `--kv-int2` (PinForge-NoLU) cutting `16×262K` KV **`58.09 → 13.00 GiB`** (20K NIAH PASS); `Inkling` `--kv-int2` (`2.06×` smaller than INT4, `1.87×` faster 131K attn, `100%` NIAH); `KVQSA` (`2.12×` 52L attn at 64K, `100%` needle at `3.4%` KV); `NemoChonk` Rank-256 PCA draft `lm_head` (`6.79×`/`9.33×`) &amp; TreeStack (`360 → 90 MiB/slot`); `Qwen4` TreeStack (`480 → 120 MiB/slot`, `0-ULP`); `Dory2` `+16.7%` prefill.
- **CUDA (`1×` &amp; `2×` NVIDIA DGX Spark `sm_121a` `TP=2`):** `Muse-Glimmer-1.5-30B-NVFP4` `TP=2` reaches `k=0` **`25.8 tok/s`** (`1.78×`), `--dflash2` **`59.9 tok/s`** code, and at `20K` ctx **`105.74 tok/s`** (`c=8`), **`133.89 tok/s`** (`c=12`, `--kv-int2`), and **`147.41`** (BF16 KV) / **`156.93 tok/s`** (`c=16`, `--kv-int2`, `4.47×` smaller KV `29.05 → 6.50 GiB/rank`, 20K NIAH PASS); Gumbo `#1176` `--gumbo-tree` adds `+3.5%` tok/s / `+5.3%` `mean_a` at `temp=1.0`.
- **ROCm (AMD Strix Halo `gfx1151` 128 GB):** `Muse-Glimmer-1.5-30B-NVFP4` reaches **`110.82 tok/s`** at `c=16` 19K ctx (`+40.8%`, `41/41` NIAH PASS) with WMMA GQA Split-K (`6.0×` SWA), Shared-Prefix Cascade (`4.05×` Global), and `--kv-int2` (`58.26 → 13.02 GiB`); `pi`-shaped staggered sessions (`bench/bench_muse_sessions.py`) sustain **`20.5 tok/s`** (`c=4`) / **`24.3 tok/s`** (`c=8`) user median (`81.5%–88.9%` cache); `NemoChonk` `--prefill-mode fast` hits `370.3 tok/s` 16K (`-6.73 GB` VRAM); `PAP-ACE` on `Qwen4` gives `+5.0 pts` Exact Acc (`95%`) with `-26.3%` tokens.
- **Measured Staggered Multi-Session Throughput (`Muse-Glimmer-1.5-30B-NVFP4`, [`bench/bench_muse_sessions.py`](bench/bench_muse_sessions.py), `20K` shared prefix, 6 turns, 4s stagger):** `2× DGX Spark TP=2` sustains `c=4` **`30.7 tok/s`** (`14.2s` warm turn, `0.72s` TTFT), `c=8` **`42.8 tok/s`** (`16.1s` warm turn, `0.71s` TTFT), and `c=16` **`55.4 tok/s`** (`23.0s` warm turn, `1.01s` TTFT); `1× Strix Halo` sustains `c=4` **`13.5 tok/s`** agg / **`20.5 tok/s`** user median (`23.4s` warm turn, `81.5%` cache) and `c=8` **`20.6 tok/s`** agg / **`24.3 tok/s`** user median (`31.6s` warm turn, `88.9%` cache).

For full cross-platform tables (`Qwen4-35B-A3B`, `NemoChonk`, `Muse-Glimmer-1.5`, `DeepSeek-V4.1-Flash`, `Inkling-2-Mini`, `Hy4.1-flash`, `Dory2`, and 16 GB / 6 GB small boxes), see **[BENCHMARKS.md](BENCHMARKS.md)**, **[docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md)**, and **[bench/README.md](bench/README.md)**.

---

## Architecture & Key Optimizations

- **Native AMD ROCm/HIP Backend (`src/rocm/`):** CDNA 4 `gfx950` double-buffered FP8 MFMA (`16x16x128_f8f6f4`) grouped MoE, CDNA 4 BF16 MFMA (`16x16x32_bf16`) batched verify FlashAttention, 16-wave FP8-KV decode, parallel 128-expert MoE tile builder, HIP Graph capture up to `B=64` slots, GPU-side sampled verify + GPU sparse DRY, fused global prep & `sconv` epilogues, and portable `wave32` (`gfx1151`) guards — reaching **29,196 tok/s** 4K prefill, **167.33 tok/s** raw `c=1`, **450.61 tok/s** `c=1` DFlash 2, and **5,291–5,376 tok/s** `c=64` live HTTP/SSE on 1× MI350X.
- **Pre-Blackwell CUDA (`sm_86`/`sm_89`), 3-Tier Hybrid MoE & Persistent NVMe Prefix Cache (`v0.5.0`):** Runtime compute-capability dispatch for Ampere/Ada GPUs, CUDA `Q3_G64`/`Q2_G64` + AVX2 CPU MoE executor, 3-tier VRAM+RAM+NVMe MoE engine (`--hybrid`), crash-safe SHA-256-fingerprinted NVMe `RadixPrefixCache` (`--ssd-cache`) across CUDA & Apple Metal, and multi-shard `model.safetensors.index.json` `mmap` loader.
- **Custom Blackwell NVFP4 & MXFP8 Tensor Core Kernels (`sm_121a` / `sm_120a`):** XOR-swizzled `K_STEP=256, BN=64` NVFP4 MoE TC kernels (`w13+SwiGLU+quant` and `w2`), single-pass pre-quantized NVFP4 W4A4 TC GEMM for dense projections & 200K LM head, and fused Blackwell FA2 FP8-KV prefill — delivering **7,203 tok/s** 8K prefill, **554.7 tok/s** `c=24`, and **289.5 tok/s** `c=8` on 1× DGX Spark.
- **Zero-Copy GPU-Driven Multi-Node `TP=2` Direct RoCE RDMA (`src/tp_comm.hpp`):** System-scope `st.release.sys` / `ld.acquire.sys` GPU-driven RDMA AllReduce with a dedicated poller thread (**14.6 µs median per AllReduce**, **8.2× faster**), full `TP=2` CUDA graph capture (`T=1..8`), rank-0-only DFlash 2, and `dlopen("libnccl.so.2")` / `dlopen("libibverbs.so.1")` zero hard dependencies — reaching **178.6 med / 190.6 peak tok/s** on 2× DGX Spark.
- **Inline `rel_logits` Blackwell FP8-KV Split-K TC Decode/Verify Attention:** Computes relative-position logits inline inside `m16n8k32` FP8 Tensor Core GQA-3 attention for both local SWA (default FP8 KV) and global paged KV (zero-spill `M_TILES=1`, wave-aligned split-K, **225.4 GB/s** at 149K = 82.6% peak LPDDR5X).
- **Exact Sampled Block Verification & 48-Slot Batched DFlash 2 (`CUDA` & `Metal 4`):** Sun et al. (ICLR 2025) Algorithm 1 on GPU with keyed-noise coupling, 65K hot-vocab MXFP8/NVFP4 batch DFlash 2 LM head, GQA-4 shared-KV TC draft attention, dynamic paged KV pool budgeting (`--kv-budget-gb`, 48 slots in 121 GiB), and opt-in `--fast-fp8` (`--head-nvfp4 --dense-nvfp4 --moe-nvfp4 --draft-nvfp4`).
- **GPU-Native Lazy DRY Loop Prevention & `min_p` Sampling (`<5 µs`):** Canonical `O(N)` reverse Z-algorithm DRY sampler with 7 code-safe sequence breakers (`\n`, `:`, `"`, `*`, `{`, `}`, `;`), exponent overflow clamp, zero-cost lazy gate (**0.0% overhead** on normal turns), and `<5 µs` sparse GPU logit application across CUDA & Metal, plus `min_p` and OpenAI `context_length_exceeded` 400 error JSON.
- **Apple Silicon Metal 4 MPP, Batched Verify Attention & Opt-In `--kv-int4` (`src/metal/`, `v0.5.2`):** 3-pass 32-TG parallel MoE token grouping, fused Q-prep + transpose, `128×64` Metal 4 MPP prefill tiling, batched `grid.z=n_seq` Metal 4 `matmul2d` (`32×32×128`) verify attention (`1.93×` @ 10.3K, `2.13×` @ 41.2K, `1.71×` `c=4`), Metal 4 `matmul2d` (`32×64×64`) FP8 dense GEMM, opt-in `--kv-int4` (inspired by [*SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference*](https://arxiv.org/abs/2612.02036), Yang et al., 2026 — 16-token BMS paged global KV, `1.88×` smaller, with Metal 4 `matmul2d` + Metal 3.1 `simdgroup_matrix` FlashAttention prefill & native `--ssd-cache` persistence), and runtime Metal 3.1 fallback.
- **Compact `Q3_G64` / `Q2_G64` Native MoE Quantizer (`scripts/inkling/quantize_q2.py`):** Activation-`imatrix` Lloyd-Max bit-split 3-bit/2-bit MoE weights delivering **90.0% HumanEval Pass@1 (50/164 subset)** and **25.45 tok/s** coding on a **16 GB Apple M4 Mac mini**.
- **Paged Radix Prefix Cache & Native Multimodal Vision:** Block-size 64 paged FP8 global KV with tail-backoff checkpoints (`99.85%` 32K cached hit, `0.335s` TTFT), 63-bit image-hashed prefix caching, and zero-dependency 23-layer ViT (`Inkling2VisionModel`, CUDA `TP=1/TP=2` & Metal).

---

## Quick Start

### 1. Install (Prebuilt Binary or Build from Source)

**Option A — Download the latest release** from [GitHub Releases (latest)](https://github.com/cglab-public/warpgrid/releases/latest) (`darwin-arm64`, `linux-aarch64-sm121a-cuda13.0`, `linux-aarch64-sm121a-cuda13.5`, `linux-x86_64-gfx1151-rocm7.2`, `linux-x86_64-gfx950-rocm7.2`, `linux-x86_64-gfx1100-rocm7.2` + `SHA256SUMS`) or [GitLab Releases](https://gitlab.com/opensource_cglab/warpgrid/-/releases). Prebuilt binaries from earlier releases are archived on GitHub Releases.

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

For Qwen4 NVFP4 on a Radeon RX 7900 XT, see [ROCm prefill and streamed KV on gfx1100](docs/QWEN4_RDNA3_PREFILL.md).

> **Looking for per-platform & per-model launch scripts?** See **[RECIPES.md](RECIPES.md)** and [`recipes/`](recipes/) for ready-to-run `DeepSeek-V4.1-Flash`, `Qwen4-35B-A3B`, and `Inkling-2-Mini` launchers across **2× DGX Spark (`TP=2`)**, **RTX PRO 6000 Blackwell**, **AMD MI350X (ROCm)**, **Apple M5 Max 128 GB**, and **Apple M4 Mac mini 16 GB** (including the 100%-RAM-resident `Qwen4-35B-A3B-Q2` recipe and `omp` / `pi.dev` client configs).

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

# 16 GB Apple Silicon Macs (e.g., M4 Mac mini): 128K context in 1.56 GiB RAM with Q3 + --kv-int4 + --ssd-cache
hf download cglab-org/Inkling-2-Mini-Q3-warpgrid --local-dir ./Inkling-2-Mini-Q3
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2
./warpgrid \
  --model ./Inkling-2-Mini-Q3 \
  --dflash2 ./Inkling-2-Mini-DFlash2 \
  --draft-k 7 \
  --max-slots 1 \
  --max-chunk 512 \
  --max-seq-len 131072 \
  --kv-int4 \
  --low-mem \
  --no-hybrid \
  --no-vision \
  --ssd-cache ~/.cache/warpgrid-ssd \
  --ssd-cache-gb 12 \
  --port 8888
# (Tip: on 16 GB Macs, `sudo sysctl -w iogpu.wired_limit_mb=14336` gives 14 GiB GPU working set — 128K ctx fits in 1.56 GiB KV with ~585 ms 15K NVMe prefix rehydration!)

# Or quantize your own Q3/Q2 checkpoint from official weights:
uv run --with numpy python3 scripts/inkling/quantize_q2.py \
  --src ./Inkling-2-Mini \
  --dst ./Inkling-2-Mini-Q3 \
  --keep-nvfp4-layers "" \
  --q3-layers 0,1,2,3,4,5,6,11,12,15,16,17,18,19,20,21,22,23 \
  --imatrix ./imatrix.bin \
  --drop-vision
```

```bash
# Background daemon lifecycle management (v0.7.5+):
./warpgrid --version
./warpgrid start   --instance my-model --model ./Inkling-2-Mini --dflash2 ./Inkling-2-Mini-DFlash2 --draft-k 7 --port 8888 --dashboard --start-timeout-ms 120000
./warpgrid list    # (or: ./warpgrid ps) list all instances in ~/.warpgrid
./warpgrid status  # [--instance my-model | --all]
./warpgrid logs    --instance my-model --tail 50 -f
./warpgrid restart --instance my-model [--api-key <key>]
./warpgrid stop    --instance my-model
```

Endpoints (see [OBSERVABILITY.md](OBSERVABILITY.md) for Prometheus, Datadog, and OpenTelemetry setup):
- `GET /health` *(always unauthenticated for liveness probes; returns `{"status":"ok","version":"..."}`)*
- `GET /status` (live JSON snapshot: active/pending requests, per-slot KV occupancy, prefix-cache hit ratio, decode `tok/s`, DFlash 2 `mean_a`)
- `GET /metrics` (Prometheus / Datadog OpenMetrics text format)
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE & non-streaming, tool calls, `reasoning_content`, `cached_tokens` usage stats)
- `POST /v1/messages` &amp; `POST /v1/messages/count_tokens` (Anthropic Messages API, streaming SSE &amp; non-streaming, tool calls; see [RECIPES.md](RECIPES.md#anthropic-v1messages-api-curl--pi))

Optional authentication: pass `--api-key <key>` or set `WARPGRID_API_KEY=<key>` to require `Authorization: Bearer <key>` (or `X-API-Key: <key>`) on all endpoints except `GET /health`.

### 3. CLI Options

> **Full CLI & Environment Variable Reference:** See **[docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md)** for every CLI switch, daemon lifecycle subcommand, and environment variable supported by `warpgrid`.

| Flag | Default | Description |
|---|---:|---|
| `--model <dir>` | *(required)* | Hugging Face model snapshot directory (NVFP4/MXFP8 or `Q2_G64`) |
| `--served-model-name <name>` | `Inkling-2-Mini` | Advertised model ID |
| `--port <int>` | `8888` | HTTP listen port |
| `--api-key <key>` | *(off)* | Optional auth key (also read from `WARPGRID_API_KEY`); requires `Authorization: Bearer <key>` or `X-API-Key: <key>` |
| `--max-slots <int>` | `8` | Max concurrent continuous-batching slots (`1..8`) |
| `--max-seq-len <int>` | `32768` | Max context length per slot (`139264` for ~136K/slot) |
| `--max-chunk <int>` | `512` | Max prefill chunk size (`4096` recommended on M5 Max / CUDA; `512` on 16 GB Macs) |
| `--kv-int4` | `false` | Opt-in [SealKV](https://arxiv.org/abs/2612.02036)-style `INT4 + BMS` (16-token Block-Mean Subtraction) paged global KV cache on Apple Metal and NVIDIA CUDA (`1.88×` smaller KV, native `--ssd-cache` support; ROCm falls back to FP8) |
| `--ssd-cache <dir>[,<dir2>,...]` | *(off)* | Persistent NVMe `RadixPrefixCache` directory (supports FP8 and `--kv-int4` on Metal and CUDA). A comma-separated list (e.g. `/mnt/nvme0/wg,/mnt/nvme1/wg`) stripes entries ≥ 1 MiB across all dirs with parallel `pread`/`pwrite` and per-stripe checksums |
| `--ssd-cache-gb <float>` | `16` | Max disk quota in GiB for `--ssd-cache` (total across all stripe dirs) |
| `--dflash2 <dir>` | *(empty)* | Enable native DFlash 2 drafter (`incoai/Inkling-2-Mini-DFlash2` or `RadixArk/Qwen4-35B-A3B-Dflash2`) |
| `--draft-k <int>` | `0` | Max speculative draft tokens (`1..7`; `6` on Metal, `7` on CUDA) |
| `--draft-nvfp4` | `false` | Opt-in (CUDA Qwen4): quantize DFlash2 drafter + draft LM head to NVFP4 while keeping the target model lossless |
| `--loop-sidecar <path>` | *(empty)* | Load Adaptive-Looped Qwen4 sidecar (`--loop-mode auto\|t1\|t2\|t3`; Metal 4 &amp; CUDA) |
| `--engram <dir>` | *(empty)* | Optional Engram embedding directory for DeepSeek-V4.1-Flash |
| `--router-top-p <float>` | `1.0` | Opt-in DeepSeek MoE router top-p pruning (pair with `--router-min-k`, e.g. `0.85` / `3`) |
| `--fast-fp8` | `false` | Opt-in lossy speed tier: quantize dense/HC/shared/LM-head + drafter to NVFP4 + FP8 KV |
| `--dry-multiplier <float>` | `0.0` | Opt-in DRY repetition penalty (`0.0` = off by default for all models; auto-disabled at `temperature=0.0` unless set per-request; for creative prose only, pair with `--dry-allowed-length 8`) |
| `--default-temp <float>` | model default | Default sampling temperature (`1.0` for Qwen4, Inkling & DeepSeek-V4.1; `0.6` otherwise) |
| `--default-top-p <float>` | model default | Default nucleus sampling `top_p` (`0.95` for Qwen4, `1.0` for Inkling) |
| `--default-top-k <int>` | model default | Default `top_k` (`20` for Qwen4, `0` = disabled for Inkling) |
| `--default-min-p <float>` | `0.0` | Default `min_p` threshold |
| `--default-thinking-budget <int>` | `0` | Soft token cap on `<think>` / reasoning blocks (`0` = unlimited; supports both Inkling & Qwen4 `</think>`) |
| `--loop-action <mode>` | `stop` | 2-tier loop defense action: `stop` (clean halt + metadata), `compact-hint`, or `context-error` (HTTP 400 `context_length_exceeded`); disable with `--no-loop-guard` |
| `--loop-nudge` | `false` | Opt-in Stage-1 soft sampling nudge before halting on detected loops |
| `--dashboard` | `false` | Serve built-in live telemetry UI at `GET /dashboard` (and `GET /`) |
| `--version` / `-V` | — | Print `warpgrid` version and exit |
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

For long Muse-Glimmer sessions on a single CUDA GPU, set
`WARPGRID_MG_SWA_REWIND_16K=1` before startup to retain 16,384 tokens of
sliding-window history beyond the active window (normally 8,192). The ring
still covers at least one prefill chunk and is capped at the context length.
This leaves `--max-chunk` unchanged. It requires dense BF16 KV, no speculative
decoding and no TP or PP. Other modes retain the existing sizing.
For the 30B model at 98,304 context and chunk 4,096 this costs 312 MiB per
slot, which can reduce resident projections. Reuse still requires a matching
prefix in the same slot. Measure both append and rewind latency.

---

## Roadmap

- ~~**Apple Metal Backend:**~~ Shipped (`src/metal/`, zero-Python/zero-MLX, M3/M4/M5 + 16 GB `Q2_G64`).
- ~~**DFlash 2 Block-Diffusion Speculative Drafting:**~~ Shipped on both Apple Metal and NVIDIA Blackwell CUDA.
- ~~**Paged Radix Prefix Cache & Chunked Prefill Interleaving:**~~ Shipped (`src/prefix_cache.hpp`, block-size 64 paged FP8 global KV on CUDA & Metal, leader/follower concurrent prefix sharing, chunked prefill interleaving).
- ~~**Multi-Node CUDA Tensor Parallelism (`TP > 1`) & Direct RoCE RDMA:**~~ Shipped (`src/tp_comm.hpp`, dynamic NCCL + TCP bootstrap + Direct `libibverbs` RoCE RDMA AllReduce).
- ~~**Native AMD ROCm/HIP Backend:**~~ Shipped (`src/rocm/`, CDNA 4 `gfx950` FP8 MFMA + portable RDNA 3.5 `gfx1151`).
- ~~**Small-Box 3-Tier Hybrid MoE & Persistent NVMe Prefix Cache:**~~ Shipped across CUDA & Apple Metal (`--hybrid`, `--low-mem`, `--ssd-cache`).
- ~~**Multi-Model Support:**~~ Shipped (`Mistral 5 NemoChonk Nano 95B & Flash 422B`, `Meta Muse-Glimmer-1.5-30B-NVFP4`, `Qwen4-35B-A3B` NVFP4 & native `FP8_B128`, `DeepSeek-V4.1-Flash` EXL3, `Inkling-2-Mini` across CUDA/ROCm/Metal, and portable GGUF CPU/Vulkan engine for Gemma 4, Qwen2/3, DeepSeek-R1/V2/V3 MLA, Llama 3, SmolLM3).
- ~~**Daemon Lifecycle & 2-Tier Loop Defense:**~~ Shipped (`start`/`stop`/`restart`/`status`/`list`/`logs`, `--version`, intra-gen 24-tok n-gram + stateless session loop analyzer).

---

## Contributing &amp; License

Contributions are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for build/test instructions and PR guidelines.

Apache License 2.0 — see [LICENSE](LICENSE).


## Community Benchmarks

See [docs/COMMUNITY_BENCHMARKS.md](docs/COMMUNITY_BENCHMARKS.md) for verified consumer GPU (6 GB NVIDIA), integrated GPU (Intel ANV Vulkan), and CPU 128K benchmarks and submission guidelines.

## Standard Benchmark Suite

`BENCHMARKS.md` and the measured-results block of `docs/COMMUNITY_BENCHMARKS.md` are generated from committed result files. See [bench/README.md](bench/README.md) for how to run the standard prose + code suite on a box between releases and regenerate both documents.

