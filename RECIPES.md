# `warpgrid` Platform & Model Recipes

Ready-to-run launch recipes for **`Hy4.1-flash`** (`cglab-org/Hy4.1-flash-FITQ2-3.05bpw` single-box 128 GB & `tencent/Hy4.1-flash-INT4` `2× DGX Spark`, both with built-in DFly2.1 + Vision), **`GLM-5.4`** (`EXL3-2.25bpw`), **`NemoChonk` (`Nano-95B` & `Flash-422B` `EXL3` / `FITQ2`)**, **`Muse-Glimmer-1.5-30B-NVFP4`**, **`Qwen4-35B-A3B` (`NVFP4`, native `FP8` & `FITQ2`)**, **`DeepSeek-V4.1-Flash`** (`cglab-org/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw`), and **`Inkling-2-Mini`** (`thinkingmachines/Inkling-2-Mini` + `incoai/Inkling-2-Mini-DFlash2`) across all 6 supported platforms.

Every script in [`recipes/`](recipes/) is executable, defaults to **lossless checkpoint weights** and **safe sampling defaults**, and accepts environment overrides (`WARPGRID_BIN`, `MODEL_DIR`, `DFLASH2_DIR`, `PORT`, `MAX_SLOTS`, `MAX_SEQ` / `MAX_SEQ_LEN`, `MAX_CHUNK`, `MODE`, plus extra CLI args via `"$@"`).

---

## Table of Contents

- [Quick Matrix](#quick-matrix)
- [Lossless Defaults vs Opt-In Speed & Sampling Flags](#lossless-defaults-vs-opt-in-speed--sampling-flags)
- [Model Downloads](#model-downloads)
- [1. CUDA — NVIDIA DGX Spark (`TP=1` & `2× TP=2`, `sm_121a`)](#1-cuda--nvidia-dgx-spark-tp1--2-tp2-sm_121a)
  - [Single DGX Spark (`TP=1`, 128 GB Unified Memory)](#single-dgx-spark-tp1-128-gb-unified-memory)
    - [`Hy4.1-flash-FITQ2` (`1× DGX Spark`, DFly2.1 `k=3`)](#hy41-flash-fitq2-1-dgx-spark-dfly21-k3)
    - [`Qwen4-35B-A3B` (`1× DGX Spark`)](#qwen4-35b-a3b-1-dgx-spark)
    - [`Qwen4-35B-A3B-FP8` (`1× DGX Spark`)](#qwen4-35b-a3b-fp8-1-dgx-spark)
    - [`Qwen4-35B-A3B-FITQ2` (`1× DGX Spark`)](#qwen4-35b-a3b-fitq2-1-dgx-spark)
    - [`NemoChonk-Nano-95B` (`1× DGX Spark`)](#nemochonk-nano-95b-1-dgx-spark)
    - [`Muse-Glimmer-1.5-30B-NVFP4` (`1× DGX Spark`)](#muse-glimmer-15-30b-nvfp4-1-dgx-spark)
    - [`Inkling-2-Mini` (`1× DGX Spark`)](#inkling-2-mini-1-dgx-spark)
  - [2× DGX Spark (`TP=2` over 200GbE / Dual-Rail RoCE RDMA)](#2-dgx-spark-tp2-over-200gbe--dual-rail-roce-rdma)
    - [`Hy4.1-flash-INT4` (`2× DGX Spark`, DFly2.1 `k=5`)](#hy41-flash-int4-2-dgx-spark-dfly21-k5)
    - [`GLM-5.4` EXL3 2.25 bpw (`2× DGX Spark`, `262K`)](#glm-54-exl3-225-bpw-2-dgx-spark-262k)
    - [`NemoChonk-Flash-422B` EXL3 3.0 bpw (`2× DGX Spark`, 100% Resident)](#nemochonk-flash-422b-exl3-30-bpw-2-dgx-spark-100-resident)
    - [`NemoChonk-Flash-422B` FITQ2 3.5 bpw (`2× DGX Spark`, `262K`)](#nemochonk-flash-422b-fitq2-35-bpw-2-dgx-spark-262k)
    - [`DeepSeek-V4.1-Flash` (`2× DGX Spark`)](#deepseek-v41-flash-2-dgx-spark)
    - [`Muse-Glimmer-1.5-30B-NVFP4` (`2× DGX Spark`, `TP=2`)](#muse-glimmer-15-30b-nvfp4-2-dgx-spark-tp2)
    - [`Qwen4-35B-A3B` (`2× DGX Spark`)](#qwen4-35b-a3b-2-dgx-spark)
    - [`Inkling-2-Mini` (`2× DGX Spark`)](#inkling-2-mini-2-dgx-spark)
- [2. CUDA — NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, AWS `g7e.4xlarge`)](#2-cuda--nvidia-rtx-pro-6000-blackwell-sm_120a-aws-g7e4xlarge)
  - [`Qwen4-35B-A3B` (`RTX PRO 6000`)](#qwen4-35b-a3b-rtx-pro-6000)
  - [`Inkling-2-Mini` (`RTX PRO 6000`)](#inkling-2-mini-rtx-pro-6000)
- [3. ROCm — AMD Strix Halo (`gfx1151`, ROCm 7.2, 96–128 GB Unified Memory)](#3-rocm--amd-strix-halo-gfx1151-rocm-72-96128-gb-unified-memory)
  - [`Hy4.1-flash-FITQ2` (`Strix Halo`, DFly2.1 `k=4`)](#hy41-flash-fitq2-strix-halo-dfly21-k4)
  - [`Qwen4-35B-A3B-NVFP4` (`Strix Halo`)](#qwen4-35b-a3b-nvfp4-strix-halo)
  - [`Qwen4-35B-A3B-FP8` (`Strix Halo`)](#qwen4-35b-a3b-fp8-strix-halo)
  - [`Qwen4-35B-A3B-FITQ2` (`Strix Halo`)](#qwen4-35b-a3b-fitq2-strix-halo)
  - [`NemoChonk-Nano-95B` (`Strix Halo` — MXFP4 + DFlash2 & EXL3 3.12 bpw)](#nemochonk-nano-95b-strix-halo--mxfp4--dflash2--exl3-312-bpw)
  - [`NemoChonk-Flash-422B` (`Strix Halo`, Zero-Spill `io_uring` Cold-MoE)](#nemochonk-flash-422b-strix-halo-zero-spill-io_uring-cold-moe)
  - [`Muse-Glimmer-1.5-30B-NVFP4` (`Strix Halo`)](#muse-glimmer-15-30b-nvfp4-strix-halo)
- [4. ROCm — AMD Instinct MI350X (`ROCM=1`, 288 GiB HBM3E)](#4-rocm--amd-instinct-mi350x-rocm1-288-gib-hbm3e)
  - [`Qwen4-35B-A3B` (`MI350X`)](#qwen4-35b-a3b-mi350x)
  - [`Inkling-2-Mini` (`MI350X`)](#inkling-2-mini-mi350x)
- [5. Metal — Apple M5 Max 128 GB (Metal 4.0)](#5-metal--apple-m5-max-128-gb-metal-40)
  - [`Hy4.1-flash-FITQ2` (`M5 Max 128 GB`, DFly2.1 `k=3`)](#hy41-flash-fitq2-m5-max-128-gb-dfly21-k3)
  - [`Qwen4-35B-A3B` (`M5 Max 128 GB`)](#qwen4-35b-a3b-m5-max-128-gb)
  - [`Qwen4-35B-A3B-FP8` (`M5 Max 128 GB`)](#qwen4-35b-a3b-fp8-m5-max-128-gb)
  - [`Qwen4-35B-A3B-FITQ2` (`M5 Max 128 GB`)](#qwen4-35b-a3b-fitq2-m5-max-128-gb)
  - [`NemoChonk-Nano-95B` (`M5 Max 128 GB`)](#nemochonk-nano-95b-m5-max-128-gb)
  - [`NemoChonk-Flash-422B` (`M5 Max 128 GB`, Zero-Spill Cold-MoE)](#nemochonk-flash-422b-m5-max-128-gb-zero-spill-cold-moe)
  - [`Muse-Glimmer-1.5-30B-NVFP4` (`M5 Max 128 GB`)](#muse-glimmer-15-30b-nvfp4-m5-max-128-gb)
  - [`Inkling-2-Mini` (`M5 Max 128 GB`)](#inkling-2-mini-m5-max-128-gb)
- [6. Metal — Apple M4 Mac mini 16 GB](#6-metal--apple-m4-mac-mini-16-gb)
  - [Option A (Recommended): `Qwen4-35B-A3B-Q3` (`Q3_G32_SYM_FP8`, 3.25 bpw, 131K Context)](#option-a-recommended-qwen4-35b-a3b-q3-q3_g32_sym_fp8-325-bpw-131k-context)
  - [Option B: `Qwen4-35B-A3B-Q2` (100% RAM-Resident, `30.3 tok/s`, chat/prose)](#option-b-qwen4-35b-a3b-q2-100-ram-resident-303-toks-chatprose)
  - [Option C: `Qwen4-35B-A3B` — Native NVFP4 (Auto `nvme_ple=1` + `cold_moe=1`)](#option-c-qwen4-35b-a3b--native-nvfp4-auto-nvme_ple1--cold_moe1)
  - [Option D: `Inkling-2-Mini-Q3` — 131K Context (`--kv-int4` + `--ssd-cache`)](#option-d-inkling-2-mini-q3--131k-context---kv-int4----ssd-cache)
- [6. Mobile LAN (`0.0.0.0`) — Android (Pixel 11 Pro XL / ARM64) & iOS (Gemma 3/4/5)](#6-mobile-lan-0000--android-pixel-11-pro-xl--arm64--ios-gemma-345)
  - [Android (`mobile/android/` — Pixel 11 Pro XL / ARM64 Vulkan + NEON + Opt-in LiteRT NPU)](#android-mobileandroid--pixel-11-pro-xl--arm64-vulkan--neon--opt-in-litert-npu)
  - [iOS / iPadOS (`mobile/ios/` — `libwarpgrid.xcframework` + SwiftUI LAN App)](#ios--ipados-mobileios--libwarpgridxcframework--swiftui-lan-app)
  - [Remote `omp` & `pi.dev` Client Configuration (`http://<phone-lan-ip>:8000/v1`)](#remote-omp--pidev-client-configuration-httpphone-lan-ip8000v1)
- [7. Dory2.0-4B (NVIDIA Nemotron-Labs Looped Hybrid Transformer)](#7-dory20-4b-nvidia-nemotron-labs-looped-hybrid-transformer)
  - [Apple Silicon High-Memory (M5 Max / M3–M4 Max/Ultra, >=48 GB)](#apple-silicon-high-memory-m5-max--m3m4-maxultra-48-gb)
  - [Apple Silicon 16 GB (M4 Mac mini — Dogfooded Recipe)](#apple-silicon-16-gb-m4-mac-mini--dogfooded-recipe)
  - [NVIDIA CUDA (DGX Spark GB10 / Blackwell)](#nvidia-cuda-dgx-spark-gb10--blackwell)
  - [AMD ROCm (Strix Halo `gfx1151` / Instinct)](#amd-rocm-strix-halo-gfx1151--instinct)
- [Coding Agent Client Configuration (`omp` & `pi.dev`)](#coding-agent-client-configuration-omp--pidev)
  - [`omp` (`~/.omp/agent/models.yml`)](#omp-ompagentmodelsyml)
  - [`pi.dev` (`~/.pi/agent/models.json`)](#pidev-piagentmodelsjson)
  - [Anthropic `/v1/messages` API (`curl` & `pi`)](#anthropic-v1messages-api-curl--pi)
- [Persistent NVMe Prefix Cache (`--ssd-cache`)](#persistent-nvme-prefix-cache---ssd-cache)

---

## Quick Matrix

| Platform | Backend / Build | `Qwen4-35B-A3B` (`NVFP4` / `FP8` / `FITQ2`) | `NemoChonk` (`Nano 95B` / `Flash 422B`) | `Muse-Glimmer-1.5` | `Inkling-2-Mini` | `DeepSeek-V4.1-Flash` | `Hy4.1-flash` / `GLM-5.4` |
|---|---|---|---|---|---|---|---|
| **1× NVIDIA DGX Spark (`TP=1`)** | CUDA `sm_121a` (`make -j ARCH=sm_121a`) | [`recipes/qwen4/dgx-spark.sh`](recipes/qwen4/dgx-spark.sh) (`NVFP4`)<br>[`recipes/qwen4/fp8-dgx-spark.sh`](recipes/qwen4/fp8-dgx-spark.sh) (`FP8`)<br>[`recipes/qwen4/fitq2-dgx-spark.sh`](recipes/qwen4/fitq2-dgx-spark.sh) (`FITQ2-2.75bpw`, `262K`) | [`recipes/nemochonk/nano-dgx-spark.sh`](recipes/nemochonk/nano-dgx-spark.sh) (`Nano 95B`) | [`recipes/muse-glimmer/dgx-spark.sh`](recipes/muse-glimmer/dgx-spark.sh) | [`recipes/inkling/dgx-spark.sh`](recipes/inkling/dgx-spark.sh) | — | [`recipes/hy41-flash/dgx-spark-fitq2.sh`](recipes/hy41-flash/dgx-spark-fitq2.sh) (`Hy4.1-flash-FITQ2-3.05bpw`, `DFly2.1 k=3`, `4×262K` + Vision) |
| **2× NVIDIA DGX Spark (`TP=2`)** | CUDA `sm_121a` (`make -j ARCH=sm_121a`) | [`recipes/qwen4/dgx-spark-tp2.sh`](recipes/qwen4/dgx-spark-tp2.sh) | [`recipes/nemochonk/flash-422b-exl3-dgx-spark-tp2.sh`](recipes/nemochonk/flash-422b-exl3-dgx-spark-tp2.sh) (`Flash 422B EXL3`, 100% resident)<br>[`recipes/nemochonk/flash-422b-fitq2-dgx-spark-tp2.sh`](recipes/nemochonk/flash-422b-fitq2-dgx-spark-tp2.sh) (`Flash 422B FITQ2-3.5bpw`, `262K`) | [`recipes/muse-glimmer/dgx-spark-tp2.sh`](recipes/muse-glimmer/dgx-spark-tp2.sh) (`16×262K` / `8×524K` / `8×1M`, opt-in `--kv-int2`) | [`recipes/inkling/dgx-spark-tp2.sh`](recipes/inkling/dgx-spark-tp2.sh) | [`recipes/deepseek/dgx-spark-tp2.sh`](recipes/deepseek/dgx-spark-tp2.sh) (`1017`)<br>[`recipes/deepseek/dgx-spark-1214-tp2.sh`](recipes/deepseek/dgx-spark-1214-tp2.sh) (`1214`, `COLD_MOE_PCT=0` + Paged CSA2 `8×262K`) | [`recipes/hy41-flash/dgx-spark-tp2.sh`](recipes/hy41-flash/dgx-spark-tp2.sh) (`Hy4.1-flash-INT4`, `DFly2.1 k=5`, `4×262K` SWA-ring + FP8 KV)<br>[`recipes/glm54/dgx-spark-tp2.sh`](recipes/glm54/dgx-spark-tp2.sh) (`GLM-5.4 EXL3-2.25bpw`, `262K`) |
| **NVIDIA RTX PRO 6000 Blackwell** | CUDA `sm_120a` (`make -j ARCH=sm_120a`) | [`recipes/qwen4/rtx-pro-6000.sh`](recipes/qwen4/rtx-pro-6000.sh) | — | — | [`recipes/inkling/rtx-pro-6000.sh`](recipes/inkling/rtx-pro-6000.sh) | — | — |
| **AMD Strix Halo (`gfx1151`)** | ROCm 7.2 (`make -j ROCM=1 ROCM_ARCH=gfx1151`) | [`recipes/qwen4/nvfp4-strix-halo-rocm.sh`](recipes/qwen4/nvfp4-strix-halo-rocm.sh) (`NVFP4`, `262K`)<br>[`recipes/qwen4/fp8-strix-halo-rocm.sh`](recipes/qwen4/fp8-strix-halo-rocm.sh) (`FP8`, `263K`)<br>[`recipes/qwen4/fitq2-strix-halo-rocm.sh`](recipes/qwen4/fitq2-strix-halo-rocm.sh) (`FITQ2-3bpw`, `262K`) | [`recipes/nemochonk/nano-strix-halo-rocm.sh`](recipes/nemochonk/nano-strix-halo-rocm.sh) (`Nano 95B` / `EXL3`)<br>[`recipes/nemochonk/flash-422b-strix-halo-cold-moe.sh`](recipes/nemochonk/flash-422b-strix-halo-cold-moe.sh) (`Flash 422B` Cold-MoE) | [`recipes/muse-glimmer/strix-halo-rocm.sh`](recipes/muse-glimmer/strix-halo-rocm.sh) | — | — | [`recipes/hy41-flash/fitq2-strix-halo-rocm.sh`](recipes/hy41-flash/fitq2-strix-halo-rocm.sh) (`Hy4.1-flash-FITQ2-3.05bpw`, `DFly2.1 k=4`, `4×262K` + Vision) |
| **AMD Instinct MI350X** | ROCm/HIP (`make -j ROCM=1 ROCM_ARCH=gfx950`) | [`recipes/qwen4/mi350x-rocm.sh`](recipes/qwen4/mi350x-rocm.sh) | — | — | [`recipes/inkling/mi350x-rocm.sh`](recipes/inkling/mi350x-rocm.sh) | — | — |
| **Apple M5 Max 128 GB** | Metal 4 (`make -j`) | [`recipes/qwen4/m5max-128gb.sh`](recipes/qwen4/m5max-128gb.sh) (`NVFP4`)<br>[`recipes/qwen4/fp8-m5max-128gb.sh`](recipes/qwen4/fp8-m5max-128gb.sh) (`FP8`)<br>[`recipes/qwen4/fitq2-m5max-128gb.sh`](recipes/qwen4/fitq2-m5max-128gb.sh) (`FITQ2-3bpw`, `262K`) | [`recipes/nemochonk/nano-m5max-128gb.sh`](recipes/nemochonk/nano-m5max-128gb.sh) (`Nano 95B`)<br>[`recipes/nemochonk/flash-422b-m5max-cold-moe.sh`](recipes/nemochonk/flash-422b-m5max-cold-moe.sh) (`Flash 422B` Cold-MoE) | [`recipes/muse-glimmer/m5max-128gb.sh`](recipes/muse-glimmer/m5max-128gb.sh) | [`recipes/inkling/m5max-128gb.sh`](recipes/inkling/m5max-128gb.sh) | — | [`recipes/hy41-flash/fitq2-m5max-128gb.sh`](recipes/hy41-flash/fitq2-m5max-128gb.sh) (`Hy4.1-flash-FITQ2-3.05bpw`, `DFly2.1 k=3`, `4×262K` + Vision) |
| **Apple M4 Mac mini 16 GB** | Metal (`make -j`) | [`recipes/qwen4/macmini-16gb-q3.sh`](recipes/qwen4/macmini-16gb-q3.sh) (**recommended `Q3_G32`**)<br>[`recipes/qwen4/macmini-16gb-native.sh`](recipes/qwen4/macmini-16gb-native.sh) (native NVFP4)<br>[`recipes/qwen4/macmini-16gb-q2.sh`](recipes/qwen4/macmini-16gb-q2.sh) (100% RAM Q2) | — | — | [`recipes/inkling/macmini-16gb-q3.sh`](recipes/inkling/macmini-16gb-q3.sh) (`Q3` + `--kv-int4`) | — | — |

To benchmark a recipe with the standard suite (it launches these scripts with `MODE`, `PORT`, `MAX_SLOTS` and `MAX_SEQ_LEN` set per run), see [bench/README.md](bench/README.md).

---

## Lossless Defaults vs Opt-In Speed & Sampling Flags

`warpgrid` separates **lossless defaults** from **opt-in speed/prose flags** so coding agents, tool calls, and deterministic benchmarks are never silently degraded:

| Tier | Flags | What It Does | When to Use |
|---|---|---|---|
| **Lossless Default** | *(none)* | Exact checkpoint weights (NVFP4/MXFP8 MoE + BF16 dense/head/KV), **DRY OFF (`--dry-multiplier 0.0`)** | Default for coding agents, tool calling, evaluations, and deterministic `temp=0` runs |
| **Opt-in Adaptive Loop** *(Qwen4 Metal 4 & CUDA)* | `--loop-sidecar <dir> --loop-mode auto\|t1\|t2\|t3` | Loads the `23.9 MB` Apache-2.0 Adaptive-Looped Qwen4 sidecar (`1.00×` KV/GDN footprint) for higher reasoning/coding accuracy (`+12.5 pp` LCB, `+10.0 pp` IFEval) | Pair with **lossless NVFP4 only** (do not pair with `--fast-fp8`); add `--low-mem` on `< 46 GiB` CUDA GPUs (e.g., 32 GB RTX 5090) |
| **Opt-in Draft NVFP4** *(CUDA Qwen4)* | `--draft-nvfp4` (`MODE=draft-nvfp4`) | Quantizes only the DFlash2 drafter + draft LM head to NVFP4; **target model stays 100% lossless** | Faster speculative decode on CUDA with exact target distribution parity |
| **Opt-in Dense NVFP4** *(Lossy, NemoChonk)* | `--dense-nvfp4` (`MODE=dense-nvfp4`) | Quantizes NemoChonk dense/attention/head weights for higher decode throughput while keeping routed MoE weights intact | Opt-in speed tier for NemoChonk across Metal 4.0, CUDA, and ROCm when minor quantization drift is acceptable |
| **Opt-in Fast FP8** *(Lossy)* | `--fast-fp8` (`MODE=fast-fp8`) | Quantizes dense/HC/shared/LM-head + drafter to NVFP4 and enables FP8 KV cache | Maximum throughput when minor quantization drift is acceptable |
| **Opt-in Prefill Mode** *(Metal & ROCm)* | `--prefill-mode exact\|fast\|turbo` | `exact` (default, lossless); `fast` (near-lossless top-4 MoE on non-tail prompt tokens); `turbo` (`fast` + lossy Prefill Scout chunk pruning) | `fast` for faster long prefill (`370.3 tok/s` 16K & `-6.73 GB` VRAM on ROCm NemoChonk); `turbo` for long prose/RAG only (**not dense code**) |
| **Opt-in 2-Bit KV (`v1.0.0`)** *(PinForge-NoLU)* | `--kv-int2` | PinForge-NoLU 2-bit KV cache (`4.47×` smaller vs BF16 on Muse-Glimmer: `58.09 → 13.00 GiB` for `16×262K` on M5 Max, `29.05 → 6.50 GiB/rank` on `TP=2` Spark, `58.26 → 13.02 GiB` on Strix Halo; `2.06×` smaller than INT4 on Metal Inkling with `1.87×` faster 131K attention) | High-concurrency (`c=8..16`) long-context (`262K`) serving with verified 20K–131K NIAH recall |
| **Opt-in KVQSA (`v1.0.0`)** | `--kvqsa-dir <dir>` | Loads KVQSA sparse attention index/calibration data (`2.12×` 52L attention at 64K, `+9.8%` decode, `100%` needle at `3.4%` KV) | Long-context Metal workloads where sparse KV selection reduces attention bandwidth |
| **Opt-in PAP-ACE (`v1.0.0`)** | `--pap-ace` *(plus `--pap-ace-interval`, `--pap-ace-threshold`, `--pap-ace-max-probe-tokens`)* | Reasoning early stopping via periodic answer-confidence probing (`+5.0 pts` Exact Acc `95%`, `-26.3%` tokens on ROCm Qwen4) | Thinking/reasoning workloads where shorter, higher-accuracy chains are desired |
| **Opt-in Gumbo Tree Spec (`v1.0.0`)** | `--gumbo-tree` | Enables Gumbo `#1176` `temp=1.0` tree speculative decoding (`+3.5%` tok/s, `+5.3%` `mean_a` on CUDA) | Sampled (`temp=1.0`) speculative decoding on CUDA |
| **Opt-in PCA Draft Head (`v1.0.0`)** | `--draft-pca-head <path>` | Loads a Rank-`r` PCA draft `lm_head` (`.safetensors` / `.wgpca`) for NemoChonk CUDA/Metal (`6.79×` `M=1` / `9.33×` `M=8` at Rank-256) | Accelerating DFlash2/MTP draft `lm_head` projection on NemoChonk |
| **Opt-in Adaptive Spec (`v1.0.0`)** | `--adaptive-spec` | Enables the cost-aware `SpecCostGovernor` (`tok/ms` adaptive bypass and periodic probing) | Mixed-concurrency or low-acceptance workloads where speculative drafting should auto-bypass when net-negative |
| **Custom Chat Template (`v1.0.0`)** | `--chat-template-file <path>` | Loads an explicit Jinja2 chat template (`.jinja`) file instead of the checkpoint's embedded template | Custom tool-calling/system-prompt templates or checkpoints missing `chat_template` |
| **Config File (`v1.0.0`)** | `--config <path>` *(validate with `--print-config` / `--config-check`)* | Loads default CLI options from a JSON or `key=value`/TOML config file; explicit CLI flags always override | Reproducible, version-controlled server deployments without long shell command lines |
| **Opt-in Prose DRY** | `--dry-multiplier 0.8 --dry-allowed-length 8` | Suppresses long repetitive prose loops (`dry_allowed_length=8` avoids short identifier collisions) | Long-form creative writing only — **do not enable for coding/CLI workloads** |

Example `--config` (`server.toml`) + `--chat-template-file` + `--kv-int2` + `--adaptive-spec`:

```toml
model = "./Muse-Glimmer-1.5-30B-NVFP4"
dflash2 = "./Muse-Glimmer-1.5-30B-NVFP4-assistant"
draft-k = 15
max-slots = 16
max-seq-len = 262144
kv-int2 = true
chat-template-file = "./templates/custom.jinja"
port = 8888
```

```bash
# Validate resolved config as JSON and exit 0:
./warpgrid --config ./server.toml --print-config

# Launch with CLI overrides (including CLI-only flags like --adaptive-spec):
./warpgrid --config ./server.toml --adaptive-spec --port 8899
```

> **Safe DRY Guarantee:** DRY is disabled by default (`0.0`) for **all models** (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `NemoChonk`, and `Muse-Glimmer-1.5`). Even if a server is started with `--dry-multiplier <val>`, greedy requests (`temperature: 0.0`) automatically bypass server-default DRY unless the caller explicitly passes `dry_multiplier` in the request JSON.
>
> **Opt-In Thermal & Unified-Memory Stress Guard:** Disabled by default (zero background thread, zero hot-path overhead). On fanless/compact unified-memory boxes or sustained high-wattage loads, pass `--max-temp <C>` (e.g. `--max-temp 82`, `-5°C` release hysteresis, `--thermal-cooldown-ms 50` inter-chunk cooldown) and/or `--min-free-mem-gb <GB>` (e.g. `--min-free-mem-gb 8`, `+0.5 GiB` release hysteresis — pauses new slot admission when slots are active, evicts idle cold prefix-cache slots, and steps down prefill chunk size). Throttling state and counters are surfaced in `/metrics` (`warpgrid_stress_*`) and as a `THROTTLED` badge in `--dashboard`.
>
> **Speculative vs No-Spec Toggle (`DRAFT_K=0`) & Official Sampling Defaults:** All `v0.10.x` recipes enable speculative drafting by default whenever `DFLASH2_DIR` is present and `DRAFT_K > 0`. To run pure no-spec decoding (disabling both `--dflash2` and any built-in MTP head), pass `DRAFT_K=0` (e.g., `DRAFT_K=0 ./recipes/nemochonk/nano-m5max-128gb.sh`), which explicitly forwards `--draft-k 0`. Each family defaults to its official recommended live sampling parameters and `263K` context (`MAX_SEQ_LEN=263000`):
> - **Mistral 5 NemoChonk (`Nano-95B` & `Flash-422B`):** `DEFAULT_TEMP=1.0`, `DEFAULT_TOP_P=1.0`, `DEFAULT_MIN_P=0.005`
> - **Meta Muse-Glimmer-1.5:** `DEFAULT_TEMP=1.0`, `DEFAULT_TOP_P=0.95`, `DEFAULT_TOP_K=64` (`DRAFT_K=15` default on Metal & CUDA, `DRAFT_K=7` on ROCm)
> - **Qwen4-35B-A3B (`NVFP4` & `FP8`):** `DEFAULT_TEMP=1.0`, `DEFAULT_TOP_P=0.95`, `DEFAULT_TOP_K=20`, `DEFAULT_MIN_P=0.0`

---

## Model Downloads

```bash
# Hy4.1-flash FITQ 2.0 3.05 bpw (83.58 GiB — 100% resident on single 128 GB DGX Spark, Strix Halo, or M5 Max; built-in DFly2.1 + Vision)
hf download cglab-org/Hy4.1-flash-FITQ2-3.05bpw --local-dir ./Hy4.1-flash-FITQ2-3.05bpw

# NemoChonk-Flash-422B (EXL3 3.0 bpw, 155 GiB — 100% resident on 2x DGX Spark TP=2)
hf download Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw --local-dir ./NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw

# NemoChonk-Nano-95B DFlash2 drafter (1.84 GB, 5L BF16 — works on Metal 4.0, CUDA, and ROCm)
hf download TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 --local-dir ./NemoChonk-Nano-95B-A7B-DFlash2

# Native Qwen4-35B-A3B-FP8 (FP8_B128 block-FP8, ~56-57 GiB — 100% resident on 96-128 GB)
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ./Qwen4-35B-A3B-FP8

# DeepSeek-V4.1-Flash (EXL3 3.07 bpw, 207.7 GiB — recommended for 2x DGX Spark TP=2)
hf download cglab-org/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw --local-dir ./DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw

# Qwen4-35B-A3B + DFlash2 drafter (+ optional Adaptive-Looped sidecar, v0.8.0+)
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B-Dflash2
hf download rapid-mlx/Adaptive-Looped-Qwen4-35B-A3B --local-dir ./Adaptive-Looped-Qwen4-35B-A3B

# Qwen4-35B-A3B Q3 (recommended for 16 GB Apple Silicon Macs)
hf download cglab-org/Qwen4-35B-A3B-Q3-warpgrid --local-dir ./Qwen4-35B-A3B-Q3

# Inkling-2-Mini + DFlash2 drafter
hf download thinkingmachines/Inkling-2-Mini --local-dir ./Inkling-2-Mini
hf download incoai/Inkling-2-Mini-DFlash2 --local-dir ./Inkling-2-Mini-DFlash2

# Inkling-2-Mini Q3 (for 16 GB Apple Silicon Macs)
hf download cglab-org/Inkling-2-Mini-Q3-warpgrid --local-dir ./Inkling-2-Mini-Q3
```

---

## 1. CUDA — NVIDIA DGX Spark (`TP=1` & `2× TP=2`, `sm_121a`)

Build on each node:
```bash
make -j ARCH=sm_121a
```

### Single DGX Spark (`TP=1`, 128 GB Unified Memory)

#### `Hy4.1-flash-FITQ2` (`1× DGX Spark`, DFly2.1 `k=3`)

Serves [`cglab-org/Hy4.1-flash-FITQ2-3.05bpw`](https://huggingface.co/cglab-org/Hy4.1-flash-FITQ2-3.05bpw) (`83.58 GiB`, INT4 Engram 100% resident, zero disk offload, built-in DFly2.1 + Vision) on a **single 128 GB DGX Spark** with `4 × 262K` SWA-ring + FP8 KV (`--max-slots 4 --max-seq 262144 --max-chunk 2048 --kv-dtype fp8 --draft-k 3 --reserve-answer-tokens 128`; pass `DRAFT_K=0` for undrafted decode):

```bash
MODEL_DIR=./Hy4.1-flash-FITQ2-3.05bpw ./recipes/hy41-flash/dgx-spark-fitq2.sh
```

| Mode (`1× DGX Spark`, `sm_121a`, `4 × 262K`, `chunk=2048`, Vision ON) | `c=1` Mean / Code | `c=2` Total | `c=4` Total | Prefill |
|---|---:|---:|---:|---|
| **Undrafted `k=0` (`DRAFT_K=0`)** | `24.10 tok/s` | `37.48 tok/s` | `54.02 tok/s` | **`1,058 tok/s`** (`6K`) · **`901 tok/s`** (`16K`) |
| **Built-in DFly2.1 (`--draft-k 3`, default)** | **`32.12 tok/s`** mean · **`50.36 tok/s`** Python code | **`38.45 tok/s`** | **`54.46 tok/s`** | — |

**Verified `Hy4.1-flash-FITQ2-3.05bpw` Quality (`v0.12.0`, `4 × 262K`, Vision ON, DFly2.1 ON):** **E2E Hardening Suite `54/54`**, **TEB Hardmode `91/100`** (`TC-45` PASS `2/2`), **LiveCodeBench 150 `132/150` (`88.0%` combined; `66.0%` `code_generation`, `100.0%` `code_execution`, `98.0%` `test_output_prediction`)**, **CRUXEval `49/50` (`98.0%`)**, **IFEval `46/50` (`92.0%`)**, **MMLU-Pro `39/50` (`78.0%`)**.

#### `Qwen4-35B-A3B` (`1× DGX Spark`)

```bash
# Lossless default (DFlash2 k=7, chunk=4096; or MODE=draft-nvfp4 / MODE=fast-fp8)
./recipes/qwen4/dgx-spark.sh
MODE=fast-fp8 ./recipes/qwen4/dgx-spark.sh

# Adaptive-Looped Qwen4-35B-A3B (lossless NVFP4 only — do not pair with --fast-fp8)
./recipes/qwen4/dgx-spark.sh --loop-sidecar ./Adaptive-Looped-Qwen4-35B-A3B --loop-mode auto
```

**Measured (`--fast-fp8`, DFlash2 `k=7`, `sm_121a`):** **`6,243 tok/s`** (`chunk=4096`) / **`6,300.1 tok/s`** (`chunk=8192`) 15.3K cold prefill; **`96.91 tok/s`** Rust (`temp=0`), **`123.82 tok/s`** JSON (`temp=0`); prose concurrency (`temp=0.7`, thinking ON, 256 tok): **`88.3 tok/s`** (`c=1`), **`121.1 tok/s`** (`c=2`), **`160.8 tok/s`** decode / **`156.1 tok/s`** wall (`c=4`), **`203.1 tok/s`** decode / **`196.6 tok/s`** wall (`c=8`).

#### `Qwen4-35B-A3B-FP8` (`1× DGX Spark`)

```bash
# Lossless FP8_B128 default (DFlash2 k=7, 263K ctx); opt-in MODE=draft-nvfp4 or MODE=fast-fp8
./recipes/qwen4/fp8-dgx-spark.sh
MODE=fast-fp8 ./recipes/qwen4/fp8-dgx-spark.sh
```

| Mode & Exact Flags (`sm_121a`, `--max-seq-len 263000`) | `c=1` Decode | Batched / Live Context | Prefill (`1024`-tok) |
|---|---:|---|---:|
| **Lossless `k=0` (no spec)** | **`39.59–40.05 tok/s`** | `c=2` **`65.12`** / `c=4` **`100.94 tok/s`** | **`2,458.2 tok/s`** |
| **Lossless `--dflash2`** | **`72.73 tok/s`** code · **`104.54 tok/s`** math | Live `21K` ctx **`64–69 tok/s`** (`3,706 tok/s` 17K prefill) | `2,458.2 tok/s` |
| **Opt-in `--fast-fp8`** *(lossy)* | **`83.39 tok/s`** (`k=0`) / **`85.96 tok/s`** (`--dflash2`) | `c=4` **`159.06 tok/s`** | **`2,556.0 tok/s`** |

#### `Qwen4-35B-A3B-FITQ2` (`1× DGX Spark`)

```bash
# Lossless FITQ2-2.75bpw + DFlash2 (DRAFT_K=7, 4x262K ctx default); opt-in MODE=draft-nvfp4 or MODE=fast-fp8
./recipes/qwen4/fitq2-dgx-spark.sh
```

| Mode & Exact Flags (`1× DGX Spark`, `sm_121a`, `--max-slots 4 --max-seq 262144`) | `c=1` Greedy (`code` / `math` / `prose`) | `c=1` Sampled (`temp=1.0`) | `c=4` Concurrent | Prefill (`4K`-tok) |
|---|---|---|---|---:|
| **Lossless `k=0` (no spec)** | `52.26` / `52.85` / `51.85` (mean **`52.32 tok/s`**) | mean **`40.13 tok/s`** *(pre-MMA)* | **`78.43 tok/s`** | `243.5 tok/s` *(pre-grouped)* |
| **Lossless `--dflash2 --draft-k 7`** *(default)* | **`76.75`** / **`101.96`** / **`61.48`** (mean wall **`80.06 tok/s`**) | math **`106.81`** (mean **`73.29 tok/s`**) | **`113.49 tok/s`** | **`718.0 tok/s`** |
| **Opt-in `MODE=draft-nvfp4`** (`--draft-nvfp4 --draft-k 7`) | **`81.36`** / **`112.12`** / **`64.20`** (mean wall **`81.45 tok/s`**) | math **`100.20`** (mean **`73.62 tok/s`**) | **`135.26 tok/s`** | **`718.0 tok/s`** |
| **Opt-in `MODE=fast-fp8`** (`--fast-fp8 --draft-k 7`) | **`82.17`** / **`113.56`** / **`68.18`** (mean wall **`83.34 tok/s`**) | math **`98.07`** (mean **`73.87 tok/s`**) | **`141.90 tok/s`** | **`718.0 tok/s`** |

#### `NemoChonk-Nano-95B` (`1× DGX Spark`)

```bash
# Lossless default + TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (--draft-k 3, 263K ctx)
./recipes/nemochonk/nano-dgx-spark.sh
# Opt-in lossy speed tier (--dense-nvfp4):
MODE=dense-nvfp4 ./recipes/nemochonk/nano-dgx-spark.sh
```

| Mode & Exact Flags (`sm_121a`, `256 tok`, `temp=0.0`) | Code | Math | Prose |
|---|---:|---:|---:|
| **Lossless `k=0` (no spec)** | `24.04–24.11 tok/s` | `24.04–24.11 tok/s` | `24.04–24.11 tok/s` |
| **Lossless `--dflash2 --draft-k 3`** | **`33.59 tok/s`** (`+39.7%`) | **`35.71 tok/s`** (`+48.4%`) | **`22.17 tok/s`** |
| **Opt-in `--dense-nvfp4 --dflash2 --draft-k 3`** *(lossy)* | **`45.98 tok/s`** | **`49.61 tok/s`** | **`32.17 tok/s`** |

#### `Muse-Glimmer-1.5-30B-NVFP4` (`1× DGX Spark`)

```bash
# Lossless NVFP4 Blackwell cublasLt TC prefill + DFlash2 verify CUDA graphs (L=2..16, default --draft-k 15)
./recipes/muse-glimmer/dgx-spark.sh
```

| Mode & Exact Flags (`v0.12.2`, `sm_121a`, `4×263K`) | `c=1` Decode | Live / Concurrent | Prefill (`NVFP4 TC`) |
|---|---:|---|---:|
| **Lossless `k=0` (no spec)** | **`14.6–14.8 tok/s`** | `c=4` **`32.4 tok/s`** (sampled) | **`3,248.9 tok/s`** (`1K` NVFP4 TC) |
| **Lossless `--dflash2 --draft-k 15`** *(default)* | **`46.2–66.6 tok/s`** (`mean_a` `4.6–5.9` coding, `88.9 ms/round` = `89%` DRAM ceiling) | `c=4` **`63.2 tok/s`** greedy / **`43.1 tok/s`** sampled (`3.7×` over baseline) | — |

#### `Inkling-2-Mini` (`1× DGX Spark`)

```bash
# Lossless default (DFlash2 k=7, chunk=4096; or MODE=fast-fp8)
./recipes/inkling/dgx-spark.sh
MODE=fast-fp8 ./recipes/inkling/dgx-spark.sh
```

### 2× DGX Spark (`TP=2` over 200GbE / Dual-Rail RoCE RDMA)

Set your RoCE interface and HCA names (`ip -br a`, `ibv_devinfo`). Always start **Rank 0 first** so it binds `TP_MASTER` before Rank 1 connects. If `libnccl.so.2` is not in the default dynamic linker path, set `WARPGRID_NCCL_LIB=/path/to/libnccl.so.2`.

#### `Hy4.1-flash-INT4` (`2× DGX Spark`, DFly2.1 `k=5`)

Serves `tencent/Hy4.1-flash-INT4` across `2× DGX Spark TP=2` over Dual-Rail 200GbE ibverbs RDMA with the built-in 5-layer **DFly2.1** speculative drafter (`--draft-k 5`, `--max-seq 262144`, `--max-slots 4`, `--max-chunk 1024`, `--kv-dtype fp8`, `--reserve-answer-tokens 128` — SWA ring-buffered 30 local layers + split-scaled FP8 E4M3 full-attention MLA KV + ring-buffered IndexPool token-K = **`7.80 GiB` total KV for `4 × 262K`** vs `51.00 GiB` linear BF16, using `~90 GiB/Spark` with `≥28 GiB` free per Spark; use `DRAFT_K=0` for pure `k=0`, `KV_DTYPE=bf16 MAX_SLOTS=1 MAX_SEQ=262144` for lossless BF16 KV at `3.62 GiB`, or `MAX_SLOTS=8 MAX_SEQ=131072` for 8-way concurrency):

```bash
# 1. Master (Rank 0, serves OpenAI API + /dashboard on :8888):
TP_RANK=0 TP_MASTER=192.168.100.10:29500 \
  MODEL_DIR=./Hy4.1-flash-INT4 \
  ./recipes/hy41-flash/dgx-spark-tp2.sh

# 2. Worker (Rank 1):
TP_RANK=1 TP_MASTER=192.168.100.10:29500 \
  MODEL_DIR=./Hy4.1-flash-INT4 \
  ./recipes/hy41-flash/dgx-spark-tp2.sh
```

| Mode (`2× DGX Spark`, `sm_121a`, `TP=2`, live-verified) | `c=1` | `c=2` | `c=4` | `c=8` | Prefill |
|---|---:|---:|---:|---:|---|
| **Lossless `k=0` (`DRAFT_K=0`)** | **`31.40 tok/s`** | **`52.95 tok/s`** | **`83.55 tok/s`** | **`124.89 tok/s`** | **`739.4 tok/s`** (`618` tok) · **`363.9 tok/s`** (`4K` tok) |
| **Built-in DFly2.1 (`--draft-k 5`)** | **`53.1–59.9 tok/s`** | **`84.56 tok/s`** | **`100.56 tok/s`** | **`134.29 tok/s`** | — |

#### `GLM-5.4` EXL3 2.25 bpw (`2× DGX Spark`, `262K`)

```bash
# 1. Master (Rank 0):
TP_RANK=0 TP_MASTER=192.168.100.10:29500 \
  MODEL_DIR=./GLM-5.4-EXL3-2.25bpw \
  ./recipes/glm54/dgx-spark-tp2.sh

# 2. Worker (Rank 1):
TP_RANK=1 TP_MASTER=192.168.100.10:29500 \
  MODEL_DIR=./GLM-5.4-EXL3-2.25bpw \
  ./recipes/glm54/dgx-spark-tp2.sh
```

**Measured (`2× DGX Spark`, `sm_121a`, `TP=2`, `--max-seq 262144`):** **`12.98 tok/s`** decode / **`332.0 tok/s`** prefill (`112/111 GiB` per node).

#### `NemoChonk-Flash-422B` EXL3 3.0 bpw (`2× DGX Spark`, 100% Resident)

Serves `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw` (`155 GiB`) **100% resident across `2× DGX Spark TP=2` (`0%` Cold-MoE spill)** over Dual-Rail RoCE RDMA (`NCCL_IB_HCA=rocep1s0f0,rocep1s0f1`), with optional external MTP or DFlash2 speculative sidecar via `DFLASH2_DIR`:

```bash
# 1. Master (Rank 0, serves OpenAI API + /dashboard on :8888):
TP_RANK=0 TP_MASTER=192.168.100.1:29500 \
  NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0,rocep1s0f1 \
  MODEL_DIR=./NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw \
  DFLASH2_DIR=./NemoChonk-Flash-422B-MTP-Sidecar \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/nemochonk/flash-422b-exl3-dgx-spark-tp2.sh

# 2. Worker (Rank 1 — pass the same DFLASH2_DIR when using an external MTP sidecar):
TP_RANK=1 TP_MASTER=192.168.100.1:29500 \
  NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0,rocep1s0f1 \
  MODEL_DIR=./NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw \
  DFLASH2_DIR=./NemoChonk-Flash-422B-MTP-Sidecar \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/nemochonk/flash-422b-exl3-dgx-spark-tp2.sh
```

| Mode & Exact Flags (`TP=2`, `--max-seq-len 263000 --max-slots 4`) | Workload | Measured Throughput |
|---|---|---:|
| **Lossless `k=0` (no spec)** | `c=1` / `c=2` / `c=4`, `temp=0.0` | **`25.40`** / **`42.78`** / **`69.97 tok/s`** |
| **Lossless + MTP sidecar** (`--dflash2 <MTP-sidecar> --draft-k 3`) | `c=1`, 192 tok, `temp=0.0` | **`34.12`** prose / **`34.17`** code / **`44.78 tok/s`** QA |
| **Prefill (`k=0`, grouped FP8 MoE)** | `519` / `1,025` / `2,045` / `4,085` tok | **`939.9`** / **`1,293.4`** / **`1,505.4`** / **`1,320.0 tok/s`** |
| **Live multi-turn session** | Configured `263K`, active `16.7K–20.2K` | `922.5 tok/s` 16.7K prefill · **`29.9–30.3 tok/s`** sustained (`MTP k=3`) |

#### `NemoChonk-Flash-422B` FITQ2 3.5 bpw (`2× DGX Spark`, `262K`)

```bash
# 1. Master (Rank 0):
TP_RANK=0 TP_MASTER=192.168.100.10:29500 \
  MODEL_DIR=./NemoChonk-Flash-422B-FITQ2-3.5bpw \
  ./recipes/nemochonk/flash-422b-fitq2-dgx-spark-tp2.sh

# 2. Worker (Rank 1):
TP_RANK=1 TP_MASTER=192.168.100.10:29500 \
  MODEL_DIR=./NemoChonk-Flash-422B-FITQ2-3.5bpw \
  ./recipes/nemochonk/flash-422b-fitq2-dgx-spark-tp2.sh
```

**Measured (`2× DGX Spark`, `sm_121a`, `TP=2`, `FITQ2-3.5bpw`, `--max-seq 262144`):** **`22.34 tok/s`** decode (`287.1 GB/s`, **`-9.16 GB`** VRAM/Spark vs EXL3).

#### `DeepSeek-V4.1-Flash` (`2× DGX Spark`)

```bash
# EXL3 3.07 bpw, 8x 300K KV slots + 64 GiB SSD spill + 10% Profiled Cold-MoE + DSpark k=5
# 1. Master (Rank 0, serves OpenAI API + /dashboard on :8000):
TP_RANK=0 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  MODEL_DIR=./DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw \
  ENGRAM_DIR=/path/to/engram \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/deepseek/dgx-spark-tp2.sh

# 2. Worker (Rank 1):
TP_RANK=1 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/deepseek/dgx-spark-tp2.sh

# DeepSeek-V4.1-Flash-1214 (100% VRAM-resident COLD_MOE_PCT=0 + Shared Paged CSA2 8x262K + 64 GiB SSD spill):
TP_RANK=0 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  MODEL_DIR=./DeepSeek-V4.1-Flash-1214-EXL3-3.07bpw \
  ENGRAM_DIR=/path/to/engram \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/deepseek/dgx-spark-1214-tp2.sh

TP_RANK=1 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  RANK_CACHE_DIR=/path/to/nvme-cache \
  ./recipes/deepseek/dgx-spark-1214-tp2.sh
```

> **Lossless Routing Default (`ROUTER_TOP_P=1.0`):** DeepSeek recipes default to 100% lossless MoE routing (`ROUTER_TOP_P=1.0`). For extra decode throughput you can opt in to `ROUTER_TOP_P=0.85 ROUTER_MIN_K=3`, noting the observed `114K` long-context exact-recall trade-off so you choose knowingly.
>
> **Self-Tuning Cold-MoE (`COLD_MOE_PCT=10` default):** On first run, Rank 0 exports live expert routing hits to `EXPERT_PROFILE` (`${MOE_NVME_DIR}/expert-profile.txt`). Subsequent restarts automatically load that profile via `--hot-experts`, keeping the hottest 90% of routed experts in unified RAM and offloading the coldest 10% (`~9.5 GiB/rank`) to NVMe (`0.003%` cold-miss share). Set `RANK_CACHE_DIR` on an NVMe mount on both nodes for fast warm boots, `REFRESH_EXPERT_PROFILE=1` to re-collect, or `COLD_MOE_PCT=0` to keep 100% of routed experts in RAM.

**Measured `DeepSeek-V4.1-Flash` (`cglab-org/DeepSeek-V4.1-Flash-1017-EXL3-3.07bpw`, `--max-slots 8 --max-seq-len 300000 --draft-k 5 --router-top-p 0.85 --router-min-k 3 --ssd-cache-gb 64 --cold-moe-pct 10` + `--hot-experts`) on 2× DGX Spark (`R620 / CUDA 13.5`):**
- **Single-user decode (`c=1`):** **`79.3–104.4 tok/s`** (`TTFT 259–316 ms`, DSpark `mean_a 4.50–5.09`); live coding-agent sessions at `43K–52K` cached context sustain **`25–34 tok/s`** (`TTFT 1.36s` @ `51.8K` cached).
- **8-dev Pi-shaped stress + 9th-dev SSD spill (`1 / 2 / 4 / 6 / 8` devs, `48` requests, `0` errors, `0` OOMs):** **`60.17 tok/s`** aggregate at `c=8`, **`0.003%`** cold-expert miss share, minimum OS `MemAvailable` **`8.18 GiB`** (Rank 0) / **`7.94 GiB`** (Rank 1), max swap **`44 KiB`**.
- **Quality (`gbench` on WarpGrid, `6` suites):** `IFEval avg@3` (`8192` tok) **`98.0%`**, `CRUXEval` **`98.0%`**, `HumanEval` **`94.5%`**, `HumanEval+` **`91.5%`**, `AMC/AIME avg@3` **`73.3%`**, `LiveCodeBench (N=20)` **`71.4%`** (Engram-ON exact `KL(BF16 ‖ Q)` = **`0.04115`**, Top-1 **`94.86%`**).

#### `Muse-Glimmer-1.5-30B-NVFP4` (`2× DGX Spark`, `TP=2`)

Serves `Muse-Glimmer-1.5-30B-NVFP4` across `2× DGX Spark TP=2` over RoCE RDMA with `CTX_PROFILE=quarter` (`16 × 262K`, default), `half` (`8 × 524K`), or `full` (`8 × 1M`), plus opt-in `--kv-int2` (PinForge-NoLU 2-bit KV) to cut `16 × 262K` KV from `29.05 → 6.50 GiB/rank` (`4.47×` smaller) and lift `c=16` 20K ctx throughput to **`156.93 tok/s`**:

```bash
# 1. Master (Rank 0, serves OpenAI + Anthropic /v1/messages API + /dashboard on :8888):
TP_RANK=0 TP_MASTER=<rank0-ip>:29500 \
  MODEL_DIR=./Muse-Glimmer-1.5-30B-NVFP4 \
  DFLASH2_DIR=./Muse-Glimmer-1.5-30B-NVFP4-assistant \
  ./recipes/muse-glimmer/dgx-spark-tp2.sh --kv-int2

# 2. Worker (Rank 1 — pass the same extra flags on both ranks):
TP_RANK=1 TP_MASTER=<rank0-ip>:29500 \
  MODEL_DIR=./Muse-Glimmer-1.5-30B-NVFP4 \
  DFLASH2_DIR=./Muse-Glimmer-1.5-30B-NVFP4-assistant \
  ./recipes/muse-glimmer/dgx-spark-tp2.sh --kv-int2
```

**Measured (`v1.0.0`, `2× DGX Spark TP=2`, `sm_121a`, `16 × 262K`):** `k=0` **`25.8 tok/s`** (`1.78×`), `--dflash2` **`59.9 tok/s`** code; `20K` ctx `c=8` **`105.74 tok/s`**, `c=12` **`133.89 tok/s`** (`--kv-int2`), `c=16` **`147.41 tok/s`** (BF16 KV) / **`156.93 tok/s`** (`--kv-int2`, 20K NIAH PASS).

#### `Qwen4-35B-A3B` (`2× DGX Spark`)

```bash
# Lossless default, DFlash2 k=7
# 1. Master (Rank 0, serves HTTP/SSE on :8888):
TP_RANK=0 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  ./recipes/qwen4/dgx-spark-tp2.sh
# 2. Worker (Rank 1):
TP_RANK=1 TP_MASTER=192.168.100.1:29500 NCCL_SOCKET_IFNAME=enp1s0f0np0 \
  ./recipes/qwen4/dgx-spark-tp2.sh

# Opt-in speed tiers (pass the same MODE on both ranks):
#   MODE=draft-nvfp4  -> NVFP4 DFlash2 drafter, lossless target
#   MODE=fast-fp8     -> NVFP4 dense/head/drafter + FP8 KV
MODE=draft-nvfp4 TP_RANK=0 TP_MASTER=192.168.100.1:29500 ./recipes/qwen4/dgx-spark-tp2.sh
```

**Measured (`--fast-fp8`, DFlash2 `k=7`, `sm_121a`):** **`7,781.5 tok/s`** ~30K–35K cold prefill; **`155.0–166.6 tok/s`** Rust decode (`step_ms=17.93 ms/step`), **`226.7–267.3 tok/s`** JSON decode.

#### `Inkling-2-Mini` (`2× DGX Spark`)

```bash
# Lossless default, DFlash2 k=7; or MODE=fast-fp8
TP_RANK=0 TP_MASTER=192.168.100.1:29500 ./recipes/inkling/dgx-spark-tp2.sh
TP_RANK=1 TP_MASTER=192.168.100.1:29500 ./recipes/inkling/dgx-spark-tp2.sh
```

---

## 2. CUDA — NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, AWS `g7e.4xlarge`)

Single-GPU 96 GiB GDDR7 workstation/cloud node for high-concurrency serving.

Build:
```bash
make -j ARCH=sm_120a
```

### `Qwen4-35B-A3B` (`RTX PRO 6000`)

```bash
# 8 slots x 131K ctx; MODE=lossless | draft-nvfp4 | fast-fp8
./recipes/qwen4/rtx-pro-6000.sh
MODE=fast-fp8 MAX_SLOTS=16 ./recipes/qwen4/rtx-pro-6000.sh

# Adaptive-Looped Qwen4 on 32 GB RTX 5090 (CUDA pinned host-mapped PLE):
./recipes/qwen4/rtx-pro-6000.sh --low-mem --loop-sidecar ./Adaptive-Looped-Qwen4-35B-A3B --loop-mode auto
```

### `Inkling-2-Mini` (`RTX PRO 6000`)

```bash
# 16 slots x 139K ctx; MODE=lossless | fast-fp8
./recipes/inkling/rtx-pro-6000.sh
MODE=fast-fp8 MAX_SLOTS=24 ./recipes/inkling/rtx-pro-6000.sh
```

---

## 3. ROCm — AMD Strix Halo (`gfx1151`, ROCm 7.2, 96–128 GB Unified Memory)

Build:
```bash
make -j ROCM=1 ROCM_ARCH=gfx1151
```

### `Qwen4-35B-A3B-NVFP4` (`Strix Halo`)

```bash
# Lossless NVFP4 default + DFlash2 (--draft-k 3, 4x262K ctx); opt-in MODE=draft-nvfp4 (lossless target) | MODE=fast-fp8
./recipes/qwen4/nvfp4-strix-halo-rocm.sh
MODE=draft-nvfp4 ./recipes/qwen4/nvfp4-strix-halo-rocm.sh
MODE=fast-fp8 ./recipes/qwen4/nvfp4-strix-halo-rocm.sh
```

| Mode & Exact Flags (`gfx1151`, ROCm 7.2, `4 × 262K`) | `c=1` Greedy Avg (`code` / `math` / `prose`) | `c=1` Sampled Avg | `c=4` Aggregate |
|---|---|---|---|
| **Lossless `k=0` (no spec)** | **`35.06 tok/s`** (`35.1` / `35.1` / `35.0`) | `35.66 tok/s` | **`88.95 tok/s`** |
| **Lossless `--dflash2 --draft-k 3` / `5`** | **`60.48–61.37 tok/s`** (`57.2` / `80.0` / `52.0`) | `62.48–63.28 tok/s` | `65.68–69.92 tok/s` |
| **Opt-in `--fast-fp8 --dflash2`** (`k=3` / `5` / `7`, lossy) | **`74.13 tok/s`** (`66.2` / `94.3` / `64.1`, `99.04` math `--bench`) | **`72.88–80.17 tok/s`** | `66.36–68.37 tok/s` |

### `Qwen4-35B-A3B-FP8` (`Strix Halo`)

```bash
# Lossless FP8_B128 default + DFlash2 (--draft-k 3, 4x263K ctx); opt-in MODE=draft-nvfp4 (lossless target) | MODE=fast-fp8
./recipes/qwen4/fp8-strix-halo-rocm.sh
MODE=draft-nvfp4 ./recipes/qwen4/fp8-strix-halo-rocm.sh
MODE=fast-fp8 ./recipes/qwen4/fp8-strix-halo-rocm.sh
```

| Mode & Exact Flags (`gfx1151`, ROCm 7.2, `4 × 263K`) | `c=1` Decode (code / math / prose avg) | `c=1` Sampled Avg | `c=4` Aggregate |
|---|---|---|---|
| **Lossless `k=0` (no spec)** | **`33.62–36.19 tok/s`** | `34.23 tok/s` | **`75.45 tok/s`** |
| **Lossless `--dflash2 --draft-k 3`** (+ `--draft-nvfp4`) | **`50.02–51.22 tok/s`** (`44.7` / `67.8` / `41.2`, up to `76.99` `--bench`) | **`53.14–56.47 tok/s`** | **`59.43–60.14 tok/s`** (dedup `+14%`) |
| **Opt-in `--fast-fp8 --dflash2`** (`k=3` / `5`, lossy) | **`62.96–64.92 tok/s`** (`62.0` / `84.0` / `53.1`, `98.16` `k=7` math `--bench`) | **`61.15–63.52 tok/s`** | **`56.87–57.13 tok/s`** |

### `Qwen4-35B-A3B-FITQ2` (`Strix Halo`)

```bash
# FITQ2-3bpw, 4x262K context default (--max-seq 262144) + DFlash2 (--draft-k 5); opt-in MODE=draft-nvfp4 | MODE=fast-fp8
./recipes/qwen4/fitq2-strix-halo-rocm.sh
MODE=draft-nvfp4 ./recipes/qwen4/fitq2-strix-halo-rocm.sh
```

**Measured (`AMD Strix Halo 128 GB`, ROCm `gfx1151`, `FITQ2-3bpw`, `4 × 262K`):** **`43.31–45.10 tok/s`** `k=0` (`c=4` **`49.43 tok/s`**), **`44.45–45.78 tok/s`** avg with `--dflash2 --draft-k 5..7` (**`55.14–59.62 tok/s`** math, exact greedy parity vs `k=0`) / **`1,166 tok/s`** prefill.

### `Hy4.1-flash-FITQ2` (`Strix Halo`, DFly2.1 `k=4`)

Serves [`cglab-org/Hy4.1-flash-FITQ2-3.05bpw`](https://huggingface.co/cglab-org/Hy4.1-flash-FITQ2-3.05bpw) (`83.58 GiB`, INT4 Engram 100% resident, built-in DFly2.1 + Vision) on **AMD Strix Halo 128 GB (`gfx1151`)** with `4 × 262K` FP8 KV (`--draft-k 4 --max-chunk 2048 --reserve-answer-tokens 128`; pass `DRAFT_K=0` for undrafted decode):

```bash
MODEL_DIR=./Hy4.1-flash-FITQ2-3.05bpw ./recipes/hy41-flash/fitq2-strix-halo-rocm.sh
```

| Mode (`Strix Halo 128 GB`, ROCm `gfx1151`, `4 × 262K`, Vision ON) | `c=1` Decode | `c=4` Total | Prefill (`chunk=2048`) |
|---|---:|---:|---|
| **Undrafted `k=0` (`DRAFT_K=0`)** | **`22.7 tok/s`** (graphed `23.3`) | **`55.9 tok/s`** mixed · **`73.5 tok/s`** 4× story | **`858 tok/s`** (`1K`) · **`844 tok/s`** (`4K`) · **`830 tok/s`** (`6K`) |
| **Built-in DFly2.1 (`--draft-k 4`, default)** | **`27.0 tok/s`** thinking · **`28.9`** 4K prose · **`34.5`** code · **`41.6–46.7`** (`8.6K–12K` ctx) | **`62.4 tok/s`** mixed · **`89.1`** 4× prose · **`119.3`** 4× code | — |

### `NemoChonk-Nano-95B` (`Strix Halo` — MXFP4 + DFlash2 & EXL3 3.12 / 2.12 bpw)

```bash
# Native MXFP4/BF16 + TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (--draft-k 3, MXFP4 draft weights, 4 × 263K ctx):
./recipes/nemochonk/nano-strix-halo-rocm.sh
# Opt-in lossy speed tier (--dense-nvfp4 + MXFP4 DFlash2, multi-T weight-reusing MXFP4 linear):
MODE=dense-nvfp4 ./recipes/nemochonk/nano-strix-halo-rocm.sh

# Native EXL3 3.12 bpw + built-in MTP (--draft-k 5, 4 × 263K ctx — fastest high-precision tier):
MODEL_DIR=./NemoChonk-Nano-95B-A7B-Preview-exl3-3.12bpw DFLASH2_DIR="" DRAFT_K=5 ./recipes/nemochonk/nano-strix-halo-rocm.sh

# Native EXL3 2.12 bpw (26 GB on disk, 42.35 c=1 / 78.86 c=4 tok/s undrafted):
MODEL_DIR=./NemoChonk-Nano-95B-Warp2-EXL3 DFLASH2_DIR="" DRAFT_K=0 ./recipes/nemochonk/nano-strix-halo-rocm.sh
```

| Checkpoint & Mode (`gfx1151`, ROCm 7.2, `4 × 263K`, `temp=0.0`) | `c=1` Greedy (avg / math) | `c=1` Sampled | `c=4` Concurrent |
|---|---:|---:|---:|
| **MXFP4/BF16** (`k=0` lossless) | `22.23 tok/s` | `22.04 tok/s` | `60.45 tok/s` |
| **MXFP4/BF16** (`--dense-nvfp4`, `k=0`) | `33.65 tok/s` | `33.11 tok/s` | **`76.22 tok/s`** |
| **MXFP4/BF16** (`--dense-nvfp4 --dflash2 --draft-k 3`, MXFP4 DF2) | **`34.09 tok/s`** (`37.09` math) | `33.29 tok/s` | `74.66 tok/s` |
| **EXL3 `3.12 bpw`** (`k=0`) | `37.39 tok/s` | `36.28 tok/s` | `74.13 tok/s` |
| **EXL3 `3.12 bpw`** (`--dflash2 --draft-k 5`, MXFP4 DF2) | `36.20 tok/s` (`38.03` math) | `33.68 tok/s` | `72.58 tok/s` |
| **EXL3 `3.12 bpw`** (built-in MTP `--draft-k 5`) | **`40.49 tok/s`** (**`46.02`** math) | `35.53 tok/s` | **`73.82 tok/s`** |
| **EXL3 `2.12 bpw`** (`k=0`) | **`42.35 tok/s`** (`42.50` math) | **`40.88 tok/s`** | **`78.86 tok/s`** |

**EXL3 `3.12 bpw` Wave32 WMMA Prefill & Context Decode (`v0.10.4`, `gfx1151`, ROCm 7.2):** `pp512` **`592.9 tok/s`**, `pp2048` **`690.8 tok/s`**, `pp16k` **`471.5 tok/s`**; decode **`27.4`** / **`21.3`** / **`18.0 tok/s`** (`512` / `2K` / `16K` ctx).

### `NemoChonk-Flash-422B` (`Strix Halo` — 100% Resident EXL3 `1.99 bpw` & Zero-Spill `io_uring` Cold-MoE)

Serves **`NemoChonk-Flash-422B-Warp-EXL3-1.99bpw`** (`89.0 GiB`, variable-`I_e` mixed `1.5/2.0/2.5 bpw` routed experts + `3.5 bpw` dense + `6 bpw` LM head) **100% resident in 128 GB unified memory (`hot=512, cold=0`, `95.0 GB` VRAM, `4 × 262K` ctx)**:

```bash
# 100% resident 422B EXL3 1.99 bpw (4 × 262K ctx, HIP-graphed EXL3 + fused w1->w2_xh WMMA64 MoE + BF16 hipBLAS prefill + WMMA16 verify):
./warpgrid \
  --model ./NemoChonk-Flash-422B-Warp2-EXL3 \
  --port 8080 --max-seq-len 262144 --max-slots 4 --max-chunk 2048 \
  --default-temp 1.0 --default-top-p 1.0 --default-min-p 0.005 \
  --draft-k 0

# Optional 100% resident DFlash2 speculative decode (MXFP4 drafter, ~1.5 GiB extra, auto B>1 UMA gating):
./warpgrid \
  --model ./NemoChonk-Flash-422B-Warp2-EXL3 \
  --dflash2 ./NemoChonk-Flash-422B-A24B-Preview-DFlash2 --draft-nvfp4 \
  --port 8080 --max-seq-len 262144 --max-slots 4 --max-chunk 2048 \
  --default-temp 1.0 --default-top-p 1.0 --default-min-p 0.005 \
  --draft-k 5
```

| Checkpoint & Mode (`gfx1151`, ROCm 7.2, `4 × 262K`, `temp=0.0`) | `c=1` Decode | `c=4` Concurrent | `2K` Prefill | `4K` Prefill |
|---|---:|---:|---:|---:|
| **EXL3 `1.99 bpw`** (`100%` resident, `k=0`, `8.98 GB` active/tok) | **`16.56 tok/s`** (`15.92` wall, `61.9%` MBU) | **`32.16 tok/s`** (`8.04`/slot) | **`290.3 tok/s`** | **`312.1 tok/s`** (`306.2` @ 6K) |
| **EXL3 `1.99 bpw`** (`--dflash2 --draft-nvfp4 --draft-k 5`) | **`20.5–23.8 tok/s`** code/math (`17.05` med, `34.4` peak) | **`31.89 tok/s`** (`7.97`/slot) | **`290.3 tok/s`** | **`312.1 tok/s`** |
| **MXFP4/BF16** (Zero-spill `io_uring` Cold-MoE, `k=0`) | `5.02 tok/s` | — | — | — |
| **MXFP4/BF16** (Zero-spill Cold-MoE, `MODE=fast-fp8`) | `6.06 tok/s` | — | — | — |

For native MXFP4/BF16 checkpoints (>128 GB), WarpGrid streams cold experts from NVMe via `io_uring` with zero experts dropped (mathematically identical to resident execution) and automatic hot-pool sizing for 96–128 GB unified memory:

```bash
# Lossless zero-spill Cold-MoE (5.02 tok/s warm c=1, 36s load); opt-in MODE=fast-fp8 (6.06 tok/s):
./recipes/nemochonk/flash-422b-strix-halo-cold-moe.sh
MODE=fast-fp8 ./recipes/nemochonk/flash-422b-strix-halo-cold-moe.sh
```

### `Muse-Glimmer-1.5-30B-NVFP4` (`Strix Halo`)

```bash
# Lossless NVFP4 + wave32 WMMA prefill (622.6 tok/s) + M=2..16 WMMA DFlash2 (default --draft-k 7 on ROCm):
./recipes/muse-glimmer/strix-halo-rocm.sh
```

**Measured (`gfx1151`, ROCm 7.2, `4 × 263K`):** **`13.0–13.3 tok/s`** lossless `k=0`, **`18.1–34.9 tok/s`** lossless `--dflash2 --draft-k 7` (`20.85` code / `19.89` prose / `33.95` math-think / `34.9` `--bench`), **`31.7–34.5 tok/s`** (`c=4` batched WMMA), **`622.6 tok/s`** prefill.

---

## 4. ROCm — AMD Instinct MI350X (`ROCM=1`, 288 GiB HBM3E)

Build:
```bash
# ROCm 7.x (native CDNA 4 gfx950):
make -j ROCM=1 ROCM_ARCH=gfx950

# ROCm 6.4.4 compatibility note:
# ROCm 6.4.4 lacks native gfx950 ISA codegen; compile for gfx942 and override at runtime:
#   make -j ROCM=1 ROCM_ARCH=gfx942
#   HSA_OVERRIDE_GFX_VERSION=9.4.2 ./recipes/qwen4/mi350x-rocm.sh
```

### `Qwen4-35B-A3B` (`MI350X`)

```bash
# Lossless default + HIP-Graph DFlash2 k=7; or MODE=fast-fp8
./recipes/qwen4/mi350x-rocm.sh
```

### `Inkling-2-Mini` (`MI350X`)

```bash
# 16 slots default, scales up to MAX_SLOTS=64; or MODE=fast-fp8
./recipes/inkling/mi350x-rocm.sh
```

---

## 5. Metal — Apple M5 Max 128 GB (Metal 4.0)

Build:
```bash
make -j
```

### `Qwen4-35B-A3B` (`M5 Max 128 GB`)

```bash
# 100% resident lossless default; or MODE=fast-fp8
./recipes/qwen4/m5max-128gb.sh
MODE=fast-fp8 ./recipes/qwen4/m5max-128gb.sh

# Adaptive-Looped Qwen4-35B-A3B (lossless NVFP4 only — do not pair with --fast-fp8)
./recipes/qwen4/m5max-128gb.sh --loop-sidecar ./Adaptive-Looped-Qwen4-35B-A3B --loop-mode auto
```

### `Qwen4-35B-A3B-FP8` (`M5 Max 128 GB`)

```bash
# 100% resident lossless FP8_B128 + DFlash2 (--draft-k 5, 263K ctx); opt-in MODE=fast-fp8
./recipes/qwen4/fp8-m5max-128gb.sh
MODE=fast-fp8 ./recipes/qwen4/fp8-m5max-128gb.sh
```

**Measured (`M5 Max 128 GB`, Metal 4.0, `--max-seq-len 263000`):** **`70.8 tok/s`** lossless `k=0`, **`182.0 tok/s`** lossless `--dflash2` (code), **`98.8 tok/s`** opt-in `--fast-fp8` (`c=1` no-spec), **`200+ tok/s`** (`c=4`), **`1,735.8 tok/s`** prefill.

### `Qwen4-35B-A3B-FITQ2` (`M5 Max 128 GB`)

```bash
# FITQ2-3bpw, 262K context default (--max-seq 262144); opt-in MODE=fast-fp8
./recipes/qwen4/fitq2-m5max-128gb.sh
```

**Measured (`Apple M5 Max 128 GB`, Metal 4.0, `FITQ2-3bpw`, `--max-seq 262144`):** **`76.57–85.18 tok/s`** decode / **`1,367–1,536 tok/s`** prefill.

### `NemoChonk-Nano-95B` (`M5 Max 128 GB`)

```bash
# Lossless default + TensorFold/NemoChonk-Nano-95B-A7B-DFlash2 (--draft-k 3, 263K ctx):
./recipes/nemochonk/nano-m5max-128gb.sh
# Opt-in lossy speed tier (--dense-nvfp4):
MODE=dense-nvfp4 ./recipes/nemochonk/nano-m5max-128gb.sh
```

| Mode & Exact Flags (`M5 Max 128 GB`, Metal 4.0, `256 tok`, `temp=0.0`) | Code | Math | Prose |
|---|---:|---:|---:|
| **Lossless `k=0` (no spec)** | `45.7–46.0 tok/s` | `45.7–46.0 tok/s` | `45.7–46.0 tok/s` |
| **Lossless `--dflash2 --draft-k 3`** | **`69.23 tok/s`** | **`71.04 tok/s`** | **`47.71 tok/s`** |
| **Opt-in `--dense-nvfp4 --dflash2 --draft-k 3`** *(lossy)* | **`80.75 tok/s`** | **`89.53 tok/s`** | **`54.23 tok/s`** |

### `NemoChonk-Flash-422B` (`M5 Max 128 GB`, Zero-Spill Cold-MoE)

Streams cold experts from NVMe via `F_NOCACHE` `pread` + `MTLResidencySet` with zero experts dropped and `~11 s` cold load:

```bash
# Lossless zero-spill Cold-MoE (7.91 tok/s warm c=1); opt-in MODE=fast-fp8 (10.59 tok/s, 11.24 tok/s c=2):
./recipes/nemochonk/flash-422b-m5max-cold-moe.sh
MODE=fast-fp8 ./recipes/nemochonk/flash-422b-m5max-cold-moe.sh
```

### `Muse-Glimmer-1.5-30B-NVFP4` (`M5 Max 128 GB`)

```bash
# 100% resident lossless NVFP4 + DFlash2 (default --draft-k 15 on Metal):
./recipes/muse-glimmer/m5max-128gb.sh
```

**Measured (`v0.10.4`, `M5 Max 128 GB`, Metal 4.0):** **`33.1 tok/s`** lossless `k=0` (**`21.7 tok/s`** at `16K` ctx), **`68.4 tok/s`** lossless `--dflash2 --draft-k 3`, **`79.7 tok/s`** lossless `--dflash2 --draft-k 15` (default), **`1,008.7 tok/s`** `pp2048` prefill.

### `Inkling-2-Mini` (`M5 Max 128 GB`)

```bash
# 100% resident lossless default, DFlash2 k=6; or MODE=kv-int4 for 4-bit global KV
./recipes/inkling/m5max-128gb.sh
MODE=kv-int4 ./recipes/inkling/m5max-128gb.sh
```

### `Hy4.1-flash-FITQ2` (`M5 Max 128 GB`, DFly2.1 `k=3`)

Serves [`cglab-org/Hy4.1-flash-FITQ2-3.05bpw`](https://huggingface.co/cglab-org/Hy4.1-flash-FITQ2-3.05bpw) (`83.58 GiB`, INT4 Engram 100% resident, built-in DFly2.1 + Vision) on **Apple M5 Max 128 GB (Metal 4.0)** with `4 × 262K` FP8 KV (`--draft-k 3 --max-chunk 2048 --reserve-answer-tokens 128`; pass `DRAFT_K=0` for undrafted decode):

```bash
MODEL_DIR=./Hy4.1-flash-FITQ2-3.05bpw ./recipes/hy41-flash/fitq2-m5max-128gb.sh
```

| Mode (`M5 Max 128 GB`, Metal 4.0, `4 × 262K`, Vision ON) | `c=1` Decode | `c=4` Total | Prefill (`chunk=2048`) |
|---|---:|---:|---|
| **Undrafted `k=0` (`DRAFT_K=0`)** | **`26.7 tok/s`** live (`31.17 tok/s` engine) | **`39.4 tok/s`** live (`63.30 tok/s` engine) | **`593`** (`1K`) · **`852`** (`3K`) · **`922`** (`6K`) · **`797 tok/s`** (`16K`) |
| **Built-in DFly2.1 (`--draft-k 3`, default)** | **`33.65 tok/s`** (`33.4–33.9`) | **`43.0 tok/s`** (`42.1–43.9`) | — |

---

## 6. Metal — Apple M4 Mac mini 16 GB

On 16 GB Macs, raising the Metal wired-memory limit before launching avoids unnecessary eviction:
```bash
sudo sysctl -w iogpu.wired_limit_mb=14336
```

### Option A (Recommended): `Qwen4-35B-A3B-Q3` (`Q3_G32_SYM_FP8`, 3.25 bpw, 131K Context)

Best balance of quality, context length, and speed for 16 GB Apple Silicon Macs: `cos = 0.9850–0.9865` vs NVFP4, **5/5 PASS** on math, coding, and strict XML `<tool_call>` gates (zero dropped tool calls), **131K context (`2.64 GiB` KV)** alongside **5,218 / 10,240 experts (`6.21 GiB`)** hot in the wired Metal LRU pool (or `7,113` experts / `69.5%` at `MAX_SEQ_LEN=16384`), **`~1.2 s`** cold load, **`85.1 tok/s`** Depth-First lossless prefill, and **`14–17+ tok/s`** warm decode with zero swap thrashing:

| Mode on M4 Mac mini 16 GB | Context | Load | 1K Prefill | Decode |
|---|---:|---:|---:|---:|
| **`Qwen4-Q3` Cold-MoE Offloading (default)** | **`131,072`** | **`1.2 s`** | **`85.1 tok/s`** | **`10.1` cold → `14–17+` warm** |
| **`Qwen4-Q3` Cold-MoE Offloading (`16K`)** | `16,384` | **`1.9 s`** | **`84.4 tok/s`** | **`10.1` cold → `14–17+` warm** |
| `Qwen4-Q3` Full GPU Resident (`--no-hybrid`, swap) | `2,048` | `38.9 s` | `9.9 tok/s` | `31.9 tok/s` *(unusable swap stalls)* |
| **`Inkling-2-Mini-Q3` Cold-MoE (`--hybrid --kv-int4`)** | **`131,072`** | fast | **`46.3 tok/s`** | **`18.6 tok/s`** |
| `Inkling-2-Mini-Q3` Full GPU Resident (`--no-hybrid`) | `16,384` | slower | `28.4 tok/s` | `23.2 tok/s` |

```bash
# Download pre-quantized checkpoint OR quantize locally from NVFP4:
hf download cglab-org/Qwen4-35B-A3B-Q3-warpgrid --local-dir ./Qwen4-35B-A3B-Q3
# OR: uv run --with numpy python3 scripts/qwen4/quantize_q3.py --src ./Qwen4-35B-A3B-NVFP4 --dst ./Qwen4-35B-A3B-Q3

# Serve at 131K context (zero swap thrashing; pass MAX_SEQ_LEN=16384 for 7,113 hot experts,
# or MAX_SEQ_LEN=524288 / 1048576 to auto-enable QSA Sparse KV NVMe offload)
./recipes/qwen4/macmini-16gb-q3.sh
```

> **Faster Startup & Initial Context Prefill (`pi`):** On 16 GB Macs where initial prefill scales with system prompt size, launching `pi` with fewer auto-loaded extensions/context files keeps turn-1 TTFT snappy:
> ```bash
> pi -ne --no-mcp --no-skills --no-context-files
> ```
> Adjust the flags depending on which MCP servers, skills, or project context files you actually need for the session.

### Option B: `Qwen4-35B-A3B-Q2` (100% RAM-Resident, `30.3 tok/s`, chat/prose)

Quantizes all 40 routed MoE layers to `Q2_G32_SYM_FP8` (`2.25 bpw`) + dense layers to NVFP4 (`10.43 GiB` total wired). Fastest option on 16 GB Macs (`30.3 tok/s`), though `Q3` above is strongly recommended for strict XML tool calling:

```bash
# Step 1: One-time offline quantization (~2-4 min on Apple Silicon)
uv run --with numpy python3 scripts/qwen4/quantize_q2.py \
  --src ./Qwen4-35B-A3B-NVFP4 \
  --dst ./Qwen4-35B-A3B-Q2

# Step 2: Serve 100% RAM-resident at 16K context
./recipes/qwen4/macmini-16gb-q2.sh

# Or run quantize + serve in one command:
QUANTIZE=1 SRC_MODEL_DIR=./Qwen4-35B-A3B-NVFP4 ./recipes/qwen4/macmini-16gb-q2.sh
```

> **256 GB Mac mini Disk-Saving Tip:** By default, `scripts/qwen4/quantize_q2.py` symlinks the 5 FP8 PLE shards from `--src`. If your SSD is tight, pass `--copy-ple` (or `COPY_PLE=1 QUANTIZE=1 ./recipes/qwen4/macmini-16gb-q2.sh`) and then delete the original `./Qwen4-35B-A3B-NVFP4` directory — keeping only the 5 FP8 PLE shards (`19.07 GiB`) + the `~10 GiB` Q2/dense shards cuts disk usage from `~44 GiB` down to `~29.5 GiB` (**saving ~13.5 GiB**).

### Option C: `Qwen4-35B-A3B` — Native NVFP4 (Auto `nvme_ple=1` + `cold_moe=1`)

Runs the unmodified `RadixArk/Qwen4-35B-A3B-NVFP4` checkpoint at 16K context with automatic NVMe PLE + Cold-MoE tiering inside the 66% RAM wired budget:

```bash
./recipes/qwen4/macmini-16gb-native.sh
```

### Option D: `Inkling-2-Mini-Q3` — 131K Context (`--kv-int4` + `--ssd-cache`)

Fits 131,072 context in `1.56 GiB` KV with persistent NVMe prefix rehydration (`~585–850 ms` for 15K prompt):

```bash
./recipes/inkling/macmini-16gb-q3.sh
```

---

## 6. Mobile LAN (`0.0.0.0`) — Android (Pixel 11 Pro XL / ARM64) & iOS (Gemma 3/4/5)

Turn an Android flagship (e.g., Pixel 11 Pro XL, Snapdragon 8 Elite, Dimensity 9400+) or iPhone/iPad into a local OpenAI-compatible LAN inference server (`0.0.0.0:8000/v1`) for **Gemma 3 / 4 / 5** and other GGUF models.

> **Mandatory LAN Auth:** Binding any non-loopback address (`0.0.0.0`, `::`, or LAN IP) in `wg_mobile_server_start()` **requires** a non-empty bearer token (`api_key`). Requests without `Authorization: Bearer <token>` are rejected with `401 Unauthorized`.

### Android (`mobile/android/` — Pixel 11 Pro XL / ARM64 Vulkan + NEON + Opt-in LiteRT NPU)

1. **Build & install the APK (`arm64-v8a`, Vulkan + NEON `dotprod`/`fp16`/`i8mm`, requires Android SDK 35 + NDK + Gradle 8.x):**
   ```bash
   cd mobile/android
   gradle assembleDebug
   adb install -r app/build/outputs/apk/debug/app-debug.apk
   ```
   Or cross-compile only the JNI library / standalone Android CLI directly via `Makefile`:
   ```bash
   # JNI shared library (libwarpgrid_android.so)
   make ANDROID=1 ANDROID_JNI=1 VULKAN=1 ANDROID_ARM64_MARCH="-march=armv8.2-a+dotprod+fp16+i8mm"
   # Standalone Android CLI (warpgrid-android-arm64)
   make ANDROID=1 VULKAN=1 ANDROID_ARM64_MARCH="-march=armv8.2-a+dotprod+fp16+i8mm"
   ```
2. **Push a Gemma 3 / 4 / 5 GGUF model to app-scoped storage (or use the in-app **Import GGUF Model...** picker):**
   ```bash
   adb shell mkdir -p /sdcard/Android/data/com.warpgrid.android/files/models
   adb push ./gemma-3-4b-it-q4_k_m.gguf /sdcard/Android/data/com.warpgrid.android/files/models/gemma-3-4b-it-q4_k_m.gguf
   ```
3. **Launch `WarpGrid LAN` on the phone** and tap **Start LAN Server (`0.0.0.0`)**:
   - Runs inside `WarpGridLanService` (`FOREGROUND_SERVICE_DATA_SYNC`) with `PARTIAL_WAKE_LOCK`, Wi-Fi low-latency lock, and Android 15 `onTimeout` graceful shutdown.
   - Advertises `_openai._tcp` over mDNS/NSD on the local Wi-Fi network.
   - Automatically forwards Android `onTrimMemory()` and `PowerManager` thermal status changes to WarpGrid's LMK memory-budget guard, server KV trimmer, and live thermal prefill chunker.
   - Includes opt-in `dlopen` LiteRT NPU/TPU runtime probing (`src/android/litert_npu_plugin.hpp` / `wg_mobile_probe_litert_npu`, probing `libLiteRtRuntimeCApi.so` + Pixel Tensor G5/G6 TPU, Qualcomm QNN, or MediaTek NeuroPilot dispatch libraries + `AHardwareBuffer` handle hooks) with automatic graceful fallback to Vulkan/NEON when absent.

### iOS / iPadOS (`mobile/ios/` — `libwarpgrid.xcframework` + SwiftUI LAN App)

1. **Build `libwarpgrid.xcframework` (`iphoneos` `arm64` + `iphonesimulator`):**
   ```bash
   ./mobile/ios/build_xcframework.sh
   ```
2. **Embed in your Xcode iOS app target:**
   - Link `mobile/ios/build/libwarpgrid.xcframework`.
   - Copy `mobile/ios/Info.plist` keys (`NSLocalNetworkUsageDescription` and `NSBonjourServices` containing `_openai._tcp`).
   - Use `mobile/ios/WarpGridLanApp.swift` as your SwiftUI entry point: keeps the screen awake (`isIdleTimerDisabled = true`), binds `0.0.0.0:8000` with a generated `wg-*` bearer token, advertises `_openai._tcp.` via Bonjour, and forwards `didReceiveMemoryWarningNotification` / `thermalStateDidChangeNotification` to `wg_mobile_on_ios_memory_warning()` and `wg_mobile_set_thermal_state()`.

### Remote `omp` & `pi.dev` Client Configuration (`http://<phone-lan-ip>:8000/v1`)

Copy the LAN URL and generated API key shown on your phone screen into your laptop's coding agent config:

**`omp` (`~/.omp/agent/models.yml`):**
```yaml
providers:
  warpgrid-mobile:
    baseUrl: http://<phone-lan-ip>:8000/v1
    api: openai-completions
    apiKey: wg-<paste-api-key-from-phone>
    models:
      - id: gemma-3-4b-it-q4_k_m.gguf
        name: Gemma 3 4B (Phone LAN)
        input: [text]
        contextWindow: 4096
        maxTokens: 1024
        compat:
          supportsDeveloperRole: false
          supportsReasoningEffort: false
```

**`pi.dev` (`~/.pi/agent/models.json`):**
```json
{
  "providers": {
    "warpgrid-mobile": {
      "baseUrl": "http://<phone-lan-ip>:8000/v1",
      "api": "openai-completions",
      "apiKey": "wg-<paste-api-key-from-phone>",
      "models": [
        {
          "id": "gemma-3-4b-it-q4_k_m.gguf",
          "name": "Gemma 3 4B (Phone LAN)",
          "input": ["text"],
          "contextWindow": 4096,
          "maxTokens": 1024
        }
      ]
    }
  }
}
```

Verify from your laptop with `curl`:
```bash
curl -s http://<phone-lan-ip>:8000/v1/models \
  -H "Authorization: Bearer wg-<paste-api-key-from-phone>"
```

---

## 7. Dory2.0-4B (NVIDIA Nemotron-Labs Looped Hybrid Transformer)

`Dory2.0-4B` is a 52-layer (`14` input + `24` recurrent + `14` output) looped hybrid transformer combining Gated Delta Product (GDP) linear attention, full GQA attention, and ReLU² MLPs with per-tensor `NVFP4+MXFP8` (or `BF16`) weights and built-in **self-speculative decoding** (`--self-spec`, drafting with `K=1` loop and verifying with the target loop count).

> **Loop Depth (`--num-loops 1..4`) & Per-Request Override:** Set the server default loop count with `--num-loops <1..4>` (default `4` for maximum reasoning/coding quality; `3` trades minimal quality for higher decode speed on memory-constrained hardware). Any OpenAI chat request can override the loop depth per call via top-level `"num_loops": 1..4` (or `"vllm_xargs": {"num_loops": 1..4}`).
>
> **Coding-Agent Sweet Spot (`pi.dev` / `omp`):** `--self-spec --draft-k 2 --default-temp 1.0 --default-top-p 0.95` is the recommended configuration for interactive coding agents. At `--draft-k 2`, self-speculative verification achieves high acceptance (`mean_a = 2.61–2.89`) without inflating per-step verify latency, while `--default-temp 1.0 --default-top-p 0.95` matches the model's recommended live sampling distribution for tool-calling and multi-turn code generation.

### Apple Silicon High-Memory (M5 Max / M3–M4 Max/Ultra, >=48 GB)

Full `4 × 262K` context with `last_loop` shared KV (`24.0 GiB` BF16 KV), `4` recurrent loops, and `K=1 -> K=4` self-speculative decoding:

```bash
./warpgrid --model ./Dory2.0-4B --serve --port 8888 \
  --max-seq 262144 --max-slots 4 --max-chunk 2048 \
  --kv-cache-mode last_loop --num-loops 4 \
  --self-spec --draft-k 2 \
  --default-temp 1.0 --default-top-p 0.95
```

- **Opt-in FP8 KV (`--kv-dtype fp8`):** Cuts KV RAM by **`-49.2%`** (`24.0 GiB` -> `12.2 GiB` at `4 × 262K`, `~1.94x` compression vs BF16) and speeds up long-context attention (**`37.7 tok/s`** at `62K` context vs `32.6 tok/s` with BF16 KV).

### Apple Silicon 16 GB (M4 Mac mini — Dogfooded Recipe)

**16 GB RAM Budget Math:** `Dory2.0-4B` `NVFP4+MXFP8` weights take **`3.3 GiB`**, and each `262K` `last_loop` FP8 KV slot takes **`3.05 GiB`** (`6.0 GiB` in BF16; `4 × 262K` FP8 would require `15.5 GiB` for weights + KV alone, exceeding 16 GB unified memory). Using `--max-slots 1` with `--kv-dtype fp8` keeps active RSS at **`~4.9 GiB`** with **`0 MB` swap** while preserving the full `262,144`-token context window:

```bash
./warpgrid --model ./Dory2.0-4B --serve --port 8888 \
  --max-seq 262144 --max-slots 1 --max-chunk 2048 \
  --kv-cache-mode last_loop --kv-dtype fp8 --num-loops 3 \
  --self-spec --draft-k 2 \
  --default-temp 1.0 --default-top-p 0.95 --dashboard
```

| Metric (16 GB M4 Mac mini, `262K` FP8 `last_loop`, `--num-loops 3 --self-spec --draft-k 2`) | Measured |
|---|---|
| **Prefill** | **`220–226 tok/s`** |
| **Decode (short context)** | **`19.0–19.8 tok/s`** (`mean_a = 2.61–2.89`) |
| **Decode (`10K–14K` context)** | **`16.3–16.8 tok/s`** |
| **Active RSS / Swap** | **`4.87 GiB` RSS · `0 MB` swap** |

### NVIDIA CUDA (DGX Spark GB10 / Blackwell)

Build with `make -j ARCH=sm_121a` (DGX Spark) or `make -j ARCH=sm_120a` (RTX PRO 6000 / Blackwell):

```bash
./warpgrid --model ./Dory2.0-4B --serve --port 8888 \
  --max-seq 262144 --max-slots 4 --max-chunk 2048 \
  --kv-cache-mode last_loop --num-loops 4 \
  --self-spec --draft-k 2 \
  --default-temp 1.0 --default-top-p 0.95
```

- **Opt-in FP8 KV (`--kv-dtype fp8`):** Cuts KV VRAM by **`-49.2%`** (**`-11.6 GiB` RSS** at `4 × 262K`, `last_loop` KV).

| Metric (`Dory2.0-4B-NVFP4`, DGX Spark GB10 `sm_121a`, `chunk=2048`) | Measured |
|---|---|
| **`1K` Prefill (`K=4` / `K=1`)** | **`4,917 tok/s`** (`K=4`) / **`11,830 tok/s`** (`K=1`) |
| **`4K` Prefill (`K=4`)** | **`4,627 tok/s`** |
| **`62K` Prefill (`K=4`)** | **`2,616 tok/s`** (BF16 KV, `23.7s`) / **`2,630 tok/s`** (FP8 KV, `23.6s`) |
| **`62K` Decode (`--kv-dtype fp8 --self-spec --draft-k 2`)** | **`29.94 tok/s`** |

### AMD ROCm (Strix Halo `gfx1151` / Instinct)

Build with `make -j ROCM=1 ROCM_ARCH=gfx1151` (Strix Halo) or `make -j ROCM=1 ROCM_ARCH=gfx950` (Instinct MI350X). The ROCm backend has **full feature parity** with Metal 4.0 and CUDA: `hipblasGemmEx` + vectorized `NVFP4`/`MXFP8` prefill, HIP graphs, 32 prefix-cache boundary snapshots, lossless `--self-spec`, Shared-KV Split-K attention, and `--kv-dtype fp8`:

```bash
./warpgrid --model ./Dory2.0-4B --serve --port 8888 \
  --max-seq 262144 --max-slots 4 --max-chunk 2048 \
  --kv-cache-mode last_loop --num-loops 4 \
  --self-spec --draft-k 2 \
  --default-temp 1.0 --default-top-p 0.95
```

- **Opt-in FP8 KV (`--kv-dtype fp8`):** Cuts KV VRAM by **`-48.4%`** at `4 × 262K` (`last_loop` KV).

| Metric (`Dory2.0-4B-NVFP4`, AMD Strix Halo `gfx1151`, `chunk=2048`) | Measured |
|---|---|
| **`1K` Prefill (`K=4` / `K=1`)** | **`507 tok/s`** (`K=4`) / **`1,168 tok/s`** (`K=1`) |
| **`4K` Prefill (`K=4` / `K=1`)** | **`659 tok/s`** (`K=4`) / **`1,551 tok/s`** (`K=1`) |
| **Short Decode (`K=4 --self-spec --draft-k 2` / `K=1`)** | **`31.1 tok/s`** (BF16 KV, `mean_a=2.78`; `31.0` with FP8 KV) / **`53.4 tok/s`** (`K=1`) |
| **`16K` Context Decode & Prefill** | **`27.1 tok/s`** decode (BF16 KV; `26.5` with FP8 KV; `463 tok/s` prefill) |
| **Multi-Turn Prefix Cache** | **`97.5%`** hit (**`11.7×`** TTFT speedup) |

---

## Coding Agent Client Configuration (`omp` & `pi.dev`)

> **Important `contextWindow` / `maxTokens` / `compaction` Rule:** Always set `contextWindow` to match your server's `--max-seq-len` (e.g., `131072` across all platforms including 16 GB Mac mini Q3 single-slot, or `16384` if you cap `MAX_SEQ_LEN=16384`) and set `maxTokens` strictly smaller than `contextWindow` (e.g., `8192` or `16384`). In `pi.dev`, if using a `<= 32K` `contextWindow`, also add a `compaction.modelOverrides` entry in `~/.pi/agent/settings.json` (e.g. `reserveTokens: 5120`, `keepRecentTokens: 4096`) because `pi.dev`'s default `keepRecentTokens: 20000` disables auto-compaction on `16K` models.

### `omp` (`~/.omp/agent/models.yml`)

```yaml
providers:
  warpgrid:
    baseUrl: http://127.0.0.1:8888/v1
    api: openai-completions
    apiKey: local-dummy-key
    models:
      - id: Qwen4-35B-A3B
        name: Qwen4-35B-A3B (warpgrid)
        reasoning: true
        input: [text]
        contextWindow: 131072   # set to 16384 when serving on 16 GB Mac mini
        maxTokens: 16384        # set to 4096 when contextWindow is 16384
        compat:
          supportsDeveloperRole: false
          supportsReasoningEffort: false
      - id: Inkling-2-Mini
        name: Inkling-2-Mini (warpgrid)
        reasoning: true
        input: [text, image]
        contextWindow: 131072
        maxTokens: 16384
        compat:
          supportsDeveloperRole: false
          supportsReasoningEffort: false
```

### `pi.dev` (`~/.pi/agent/models.json`)

```json
{
  "providers": {
    "warpgrid": {
      "baseUrl": "http://127.0.0.1:8888/v1",
      "api": "openai-completions",
      "apiKey": "local-dummy-key",
      "models": [
        {
          "id": "Qwen4-35B-A3B",
          "name": "Qwen4-35B-A3B (warpgrid)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 131072,
          "maxTokens": 16384
        },
        {
          "id": "Inkling-2-Mini",
          "name": "Inkling-2-Mini (warpgrid)",
          "reasoning": true,
          "input": ["text", "image"],
          "contextWindow": 131072,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

### Anthropic `/v1/messages` API (`curl` & `pi`)

`warpgrid` natively serves the Anthropic Messages API (`POST /v1/messages` — both streaming SSE and non-streaming, including tool calling — and `POST /v1/messages/count_tokens`) alongside OpenAI `/v1/chat/completions`.

**`curl` non-streaming request:**
```bash
curl -s http://127.0.0.1:8888/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: local-dummy-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Muse-Glimmer-1.5",
    "max_tokens": 256,
    "messages": [
      {"role": "user", "content": "Explain how RadixPrefixCache avoids redundant prefill."}
    ]
  }'
```

**`curl` streaming SSE request & token counting:**
```bash
curl -N http://127.0.0.1:8888/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: local-dummy-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Muse-Glimmer-1.5",
    "max_tokens": 256,
    "stream": true,
    "messages": [
      {"role": "user", "content": "Write a minimal C++20 ring buffer."}
    ]
  }'

curl -s http://127.0.0.1:8888/v1/messages/count_tokens \
  -H "Content-Type: application/json" \
  -H "x-api-key: local-dummy-key" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Muse-Glimmer-1.5",
    "messages": [
      {"role": "user", "content": "Count the tokens in this prompt."}
    ]
  }'
```

**`pi` (`~/.pi/agent/models.json`) using `"api": "anthropic-messages"`:**
```json
{
  "providers": {
    "warpgrid-anthropic": {
      "baseUrl": "http://127.0.0.1:8888",
      "api": "anthropic-messages",
      "apiKey": "local-dummy-key",
      "models": [
        {
          "id": "Muse-Glimmer-1.5",
          "name": "Muse-Glimmer-1.5 (warpgrid Anthropic API)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 262144,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```

---

## Persistent NVMe Prefix Cache (`--ssd-cache`)

Strictly opt-in (**off by default**, zero overhead when omitted). Passing `--ssd-cache <dir> [--ssd-cache-gb N]` persists GPU-layout KV caches and boundary snapshots to local NVMe so long coding-agent contexts (`pi.dev`, `omp`, OpenAI/Anthropic clients) survive `warpgrid` restarts and model swaps with sub-second NVMe reload instead of full cold prefill.

Every cached entry carries a SHA-256 **model fingerprint** (checkpoint shards + architecture/quant/KV format) and a 64-bit payload checksum: mismatched checkpoints or corrupted files are cleanly ignored and fall back to cold prefill.

| Model Family | Backends | Persisted State | Typical 32K Snapshot Size |
|---|---|---|---|
| **`Muse-Glimmer-1.5`** | CUDA, ROCm, Metal | Full-attention KV + SWA ring tail (BF16 / PinForge-INT2 / KVQSA) | ~450 MiB (BF16) / ~65 MiB (PinForge-INT2) |
| **`NemoChonk`** (`Nano` & `Flash`) | CUDA, ROCm, Metal | DSA paged KV blocks + GDP conv/SSM boundary snapshots + MTP state | ~180–400 MiB |
| **`Hy4.1-flash`** | CUDA, ROCm, Metal | MLA KV (FP8 / BF16) + SWA ring tail + IndexPool + Engram token history | ~220–450 MiB |
| **`DeepSeek-V4.1-Flash`** | CUDA, Metal | SWA ring + CSA2 compressed KV + token history | ~300–600 MiB |
| **`Qwen4-35B-A3B`** | CUDA, ROCm, Metal | Full-attention paged KV + linear conv/SSM + PLE boundary snapshots | ~250–500 MiB |

### Usage

Append `--ssd-cache <dir> --ssd-cache-gb <GiB>` to any recipe script or `warpgrid` command:

```bash
# Muse-Glimmer-1.5 (works identically with any recipe in recipes/)
./recipes/muse-glimmer/strix-halo-rocm.sh --ssd-cache ~/.cache/warpgrid-ssd --ssd-cache-gb 32

# NemoChonk / Hy4.1-flash / Qwen4-35B-A3B / DeepSeek-V4.1-Flash
./recipes/nemochonk/nano-m5max-128gb.sh --ssd-cache ~/.cache/warpgrid-ssd --ssd-cache-gb 32
./recipes/hy41-flash/fitq2-m5max-128gb.sh --ssd-cache ~/.cache/warpgrid-ssd --ssd-cache-gb 32
./recipes/qwen4/m5max-128gb.sh --ssd-cache ~/.cache/warpgrid-ssd --ssd-cache-gb 32

# Multi-NVMe striping (parallel pread/pwrite across comma-separated mounts)
warpgrid /path/to/model --serve --max-slots 4 --max-seq-len 262144 \
  --ssd-cache /mnt/nvme0/wg-cache,/mnt/nvme1/wg-cache --ssd-cache-gb 64
```

### NVMe Sizing Guidance

- **Default quota**: `--ssd-cache-gb 8` (LRU eviction keeps total disk usage within budget).
- **Recommended for active coding-agent sessions (`--max-slots 4`, `32K–262K` contexts)**: `32–64 GiB` on a fast local NVMe SSD (`0700` owner-only permissions are applied automatically to the cache directory).
- **Model-safe sharing**: Multiple models can safely share the same `--ssd-cache` directory; each model only loads entries matching its own 64-bit model fingerprint.

