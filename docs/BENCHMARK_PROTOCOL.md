# WarpGrid Heavy Benchmark Protocol & Community Submission Standard

> **Goal:** Produce reproducible, apples-to-apples, stress-tested hardware benchmarks across desktops, workstations, laptops, AMD/Intel/NVIDIA GPUs, NPUs, and ARM/mobile devices — **zero superficial toy tests, zero cherry-picking**.
>
> Every WarpGrid user who runs a model is invited to execute this protocol and submit their verified report to [`docs/COMMUNITY_BENCHMARKS.md`](COMMUNITY_BENCHMARKS.md) via Pull Request or GitHub Issue!

---

## 1. Non-Negotiable Rules

1. **Flagship Models Only (no legacy toy models for primary rankings):**
   Every official submission MUST test at least one (ideally all three) of WarpGrid's current flagship models:
   - **`Qwen4-35B-A3B`** (e.g. `RadixArk/Qwen4-35B-A3B-NVFP4`, `cglab-org/Qwen4-35B-A3B-Q3-warpgrid`, or GGUF equivalent + optional `DFlash 2`)
   - **`Inkling-2-Mini`** (e.g. `thinkingmachines/Inkling-2-Mini`, `cglab-org/Inkling-2-Mini-Q3-warpgrid` + optional `incoai/Inkling-2-Mini-DFlash2`)
   - **`DeepSeek-V4.1-Flash-1017`** (e.g. `unsloth/DeepSeek-V4.1-Flash-1017-GGUF` `UD-IQ1_S`/`UD-IQ2_XXS`, or abliterated `huihui-ai/Huihui-DeepSeek-V4.1-Flash-1017-abliterated-GGUF` `UD-IQ1_S`)
   - **`MiniMax-M3.1-Flash` / `MiniMax-M3`** (e.g. `orcarouter/MiniMax-M3.1-Flash-abliterated-GGUF` or `unsloth/MiniMax-M3.1-Flash-GGUF` + optional `dspark-MiniMax-M3.1-Flash`)
   - **`MopMonk`** (when public open weights are available)
   - *(Devices with `< 16 GiB` physical RAM such as phones/SBCs must clearly tag submissions as `tier: "small-device"` if none of the flagship checkpoints fit even with NVMe/NAND streaming.)*

2. **Mandatory Same-Machine Baseline (`WarpGrid` vs `llama.cpp` or `vLLM`):**
   - Never publish WarpGrid numbers in isolation when a baseline engine can run the same model on that hardware.
   - Run **`WarpGrid` vs `llama.cpp` (`llama-bench` / `llama-server`) and/or `vLLM`** on the **exact same physical machine**, same OS, same power/thermal profile, identical prompt lengths, identical output lengths, and matching quantization/quality tier.
   - On Windows hosts with WSL2 installed, **run natively in Windows PowerShell with WSL shut down (`wsl --shutdown`)** so the host does not split RAM with `vmmemWSL` — enable the *Ultimate Performance* power plan (falling back to *High performance* if OEM/policy restricts Ultimate Performance, and `--turbo-max` where supported) and restore power settings on exit.
   - Python helper scripts (`scripts/collect_hw_telemetry.py`, `scripts/run_3d_game_bench.py`) require **Python >= 3.10** (invoke with `python3` on Linux/macOS, or `py -3` / `python` on Windows PowerShell).

3. **Zero Silent Degradation / Zero Superficial Short Prompts:**
   - Toy 20-token prompts and 32-token decodes hide thermal throttling, KV cache growth, paging stalls, and reasoning loops.
   - Every submission MUST execute the **8 Heavy Stress Stages** below (S1–S7 mandatory; S8 standardized 3D game generation + math/functional quality benchmark strongly recommended for end-to-end quality × speed scoring).

---

## 2. The 8 Heavy Stress Stages

| Stage | Name | Exact Workload | Metrics Recorded |
|---|---|---|---|
| **S1** | **Cold Load & Full-Weight Residency Stress** | Cold process start (dropped OS page cache / post-reboot where possible) vs pre-warmed mmap (`--prewarm-mmap` where supported) | Cold load time (s), major page faults, peak RSS & VRAM (GiB), layers resident (`L/N + lm_head`) |
| **S2** | **Long-Context Prefill Ladder** | Sustained prefill sweep at **`T = 128, 512, 2048, 8192, 32768`** (and **`131072`** where memory/KV permits) | TTFT (ms), prefill `tok/s` at every `T`, thermal/clock drift from `T=128` to `T=32K+` |
| **S3** | **Sustained Long Decode Under Context Pressure** | Generate **`N >= 512`** (target **`1024`**) tokens at **`4K`**, **`32K`**, and **`131K`** context (`B = 1`) | Decode `tok/s`, `ms/tok` (p50/p95/p99), effective memory bandwidth (`GB/s` & `%` of measured DDR/VRAM roof), voluntary context switches/tok |
| **S4** | **Concurrency & Continuous Batching Ladder** | HTTP `/v1/chat/completions` streaming at **`c = 1, 4, 8, 16, 32, 64`** concurrent clients (up to hardware slot limit) | Aggregate SSE `tok/s`, per-user `tok/s`, TTFT p50/p95, queue wait, zero dropped requests |
| **S5** | **Persistent NVMe Prefix Cache Across Full Restart** | Long static prefix (**`>= 2,048` to `32,768` tokens**) with `--ssd-cache`: Run 1 cold → **full process restart** → Run 2 warm | Cold TTFT (ms) vs warm TTFT (ms), speedup (`×`), `cached_tokens`, `.wgkv` bytes on disk, **byte-exact output parity** |
| **S6** | **Heavy Quality, Reasoning & Numerical Parity Gate** | 1) Automated backend vs CPU FP32 logit check (`max_err`), 2) multi-step math/reasoning (`>= 256` tok past `</think>`), 3) C++/Python code refactor, 4) structured JSON tool-calling | `max_err` vs CPU FP32, exact pass/fail on reasoning, coding, and tool-call JSON validity (zero repetition loops or gibberish) |
| **S7** | **Full Hardware, Driver & Platform Telemetry** | Run `python3 scripts/collect_hw_telemetry.py -o hardware_telemetry.json` (stdlib-only, Linux/Windows/macOS, privacy-safe — **zero core binary overhead**) capturing OS/kernel/THP/HugePages/Large Pages, motherboard vendor/model & BIOS version/date, CPU P/E/NUMA topology & ISA flags, RAM/DIMMs (Windows), GPU PCIe IDs & drivers, Vulkan (`VK_KHR_cooperative_matrix`, subgroups, `dma_buf`), ROCm/CUDA/Metal GPU summary, NPU drivers/DLLs (`ze_loader.dll`, `DirectML.dll`, `/dev/accel`), and NVMe models; supplement with measured DDR `GB/s`, ReBAR `BAR0`, and BIOS tuning profile (XMP/EXPO/Gigabyte High Bandwidth/MSI High-Efficiency/ASRock BFB) in `BENCHMARK-REPORT.md` | `hardware_telemetry.json` + raw command logs |
| **S8** | **Standardized 3D Game Generation & Math/Functional Oracle (`WarpRunner 3D`)** | Run `python3 scripts/run_3d_game_bench.py --endpoint http://127.0.0.1:8888 --engine warpgrid --model <model> --out-dir ./bench_3d` using the compact skill [`docs/BENCHMARK_3D_GAME_SKILL.md`](BENCHMARK_3D_GAME_SKILL.md) so any model generates the same zero-CDN 3D game exposing `window.WG3D` | `decode tok/s`, TTFT, total time, ITL p50/p95/p99, 0–100 composite score (structural/non-functional 20 + 3D projection/AABB math oracles 30 + functional gameplay 30 + runtime quality 20), error count, and **Quality-Adjusted Throughput = `tok/s × (score / 100)`** |

---

## 3. Exact Submission Report Format

Every submission package (PR or GitHub Issue attachment) MUST contain:
1. **`BENCHMARK-REPORT.md`** — concise technical report with the exact tables below.
2. **`bench-submission-v1.json`** — machine-readable metrics matching the schema below.
3. **`hardware_telemetry.json`** — generated by `python3 scripts/collect_hw_telemetry.py -o hardware_telemetry.json` (privacy-safe: never captures usernames, serial numbers, IP/MAC, env vars, or API keys).
4. **Raw logs** (`00_hardware.log`, `warpgrid_*.log`, `baseline_*.log`) so every number is auditable.

### 3.1 Required Markdown Structure (`BENCHMARK-REPORT.md`)
1. **Executive Summary** (Hardware, commit SHA, flagship model(s), headline speedup vs `llama.cpp`/`vLLM`, anomalies found).
2. **Hardware & Platform Table** (OS, CPU, RAM + measured DDR GB/s, GPU(s) + driver + ReBAR + `VK_KHR_cooperative_matrix`, NVMe, NPU, BIOS/power mode).
3. **Head-to-Head Table (`WarpGrid` vs `llama.cpp` / `vLLM`)**:
   ```markdown
   | Model | Engine & Flags | Quant / KV | Prefill T=2048 (tok/s) | Prefill T=32K (tok/s) | Decode N=512 (tok/s) | Peak RAM / VRAM | Quality Gate |
   |---|---|---|---|---|---|---|---|
   ```
4. **Concurrency Ladder (`c = 1..64`) & `--ssd-cache` Restart Table**.
5. **Bottlenecks, Anomalies & Actionable Engineering Findings** (context switches, thermal caps, bandwidth %, failures).

### 3.2 Required JSON Schema (`bench-submission-v1.json`)
```json
{
  "schema_version": "warpgrid-bench-submission-v1",
  "timestamp_iso": "2026-12-07T19:45:00-03:00",
  "warpgrid_commit": "<short-sha>",
  "tier": "primary",
  "hardware": {
    "machine": "<vendor model / motherboard>",
    "os": "<OS + kernel/build>",
    "cpu": "<CPU model, physical/logical P+E cores>",
    "ram_gib": 32,
    "ddr_measured_gbps": 53.8,
    "gpus": [
      {
        "name": "<GPU name>",
        "backend": "vulkan|rocm|cuda|metal",
        "driver": "<driver version>",
        "vram_gib": 20,
        "uma": false,
        "rebar": true,
        "coopmat": { "fp16": true, "bf16": true, "fp8": true }
      }
    ],
    "npu": "<none | Intel AI Boost | AMD XDNA | Qualcomm Hexagon | ANE>",
    "nvme": "<SSD model & link>",
    "bios_power_profile": "<Ultimate Performance / Turbo Max / EXPO / High Bandwidth>"
  },
  "runs": [
    {
      "model_family": "qwen4|inkling|deepseek-v4.1-flash-1017",
      "model_id": "<HF repo or checkpoint name>",
      "engine": "warpgrid|llama.cpp|vllm",
      "engine_version": "<sha or release>",
      "command": "<exact command line>",
      "cold_load_s": 0.0,
      "prefill_tok_s": { "128": 0.0, "512": 0.0, "2048": 0.0, "8192": 0.0, "32768": 0.0 },
      "decode_tok_s": { "ctx_4k": 0.0, "ctx_32k": 0.0, "ctx_131k": null },
      "concurrency_sse_tok_s": { "c1": 0.0, "c4": 0.0, "c8": 0.0, "c16": 0.0 },
      "ssd_cache": { "prompt_tokens": 0, "cold_ttft_ms": 0.0, "warm_ttft_ms": 0.0, "byte_exact_parity": true },
      "peak_ram_gib": 0.0,
      "peak_vram_gib": 0.0,
      "vol_csw_per_tok": 0,
      "quality_gate_pass": true
    }
  ]
}
```

---

## 4. How to Submit Your Results

1. Run your heavy benchmark suite (or use WarpGrid's official `bench/run.py` suite when targeting server ladders).
2. Open a Pull Request adding your verified row to [`docs/COMMUNITY_BENCHMARKS.md`](COMMUNITY_BENCHMARKS.md) along with your `BENCHMARK-REPORT.md` + `bench-submission-v1.json`, **or** open a GitHub Issue at `https://github.com/cglab-public/warpgrid/issues/new` titled:
   `[Benchmark] <Hardware> — <Qwen4 / Inkling / DeepSeek-V4.1-Flash>`
3. To suppress the 1-line startup benchmark invite in CI or automated scripts, set `WARPGRID_NO_INVITE=1`.
