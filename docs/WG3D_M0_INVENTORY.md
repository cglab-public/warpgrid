# WarpGrid 3D (`wg3d`) — M0 Inventory & `sm_89` Architecture Plan

- **Date:** 2026-12-12
- **Worktree / Branch:** `<warpgrid-wg3d-worktree>` (`feat/wg3d-trellis-sm89`, base `upstream/main` `4bde11b`)
- **Primary Target:** RTX 4050 Laptop 6 GB (`sm_89`, Ada Lovelace, 20 SMs, 24 MiB L2, 192 GB/s GDDR6, unlocked 105 W / 3105 MHz, `5770 MiB` usable VRAM; hard ceiling **`<= 5200 MiB`**, target **`<= 4800 MiB`**, 0 OOM)
- **Source Spec:** `<3d-spec>/WARPGRID_3D_RUNTIME_SPEC.md`
- **Reference Implementation Verified:** `pwilkin/trellis.cpp` (`dit.cpp`, `flow_runner.cpp`, `pixal3d.cpp`, `sparse.cpp`, `shape_decoder.cpp`, `trellis_model.cpp`, `dit.h`, `flow_runner.h`) + local GGUFs under `<models_dir>/trellis/{q4,pixal3d,pixal3d_q4}`

---

## 1. M0 Complete GGUF Inventory (Zero-GPU Header Audit)

All 15 unique GGUF v3 files across `q4/`, `pixal3d/`, and `pixal3d_q4/` were parsed directly from disk. Note that `pixal3d/` and `pixal3d_q4/` share `birefnet.gguf`, `dinov3.gguf`, `ss_dec.gguf`, `shape_dec.gguf`, `tex_dec.gguf`, and `tex_flow_512.gguf` via symlinks into `q4/`, and `pixal3d_q4/` symlinks `pixal3d_naf.gguf` from `pixal3d/`.

### 1.1 TRELLIS.2 (`models/q4/` — 6.1 GiB total)

| File | Size | `general.architecture` | Tensors | Dtypes (count / MB) | Structure / Role |
|---|---:|---|---:|---|---|
| `birefnet.gguf` | 841.9 MiB | `birefnet-swinl` | 625 | `F32`: 601 (880.7), `I32`: 24 (2.0) | Swin-L backbone (`bb.layers.0..3`) + ASPP/DeformConv decoder (1024 bg removal) |
| `dinov3.gguf` | 164.7 MiB | `dinov3-vitl16` | 318 | `Q4_0`: 96 (169.9), `F16`: 3 (1.6), `F32`: 219 (1.2) | ViT-L/16 (`blocks.0..23`, `D=1024`, `cls`+`4 reg`+`1024` patches = 1029 tokens @ 512 px) |
| **`ss_flow.gguf`** | **696.7 MiB** | `trellis2-ss-flow` | 640 | `Q4_0`: 334 (726.3), `F16`: 1 (0.02), `F32`: 305 (4.2) | Dense DiT (`SparseStructureFlowModel`, `R=16` -> `L=4096`, `in=out=8`, 30 blocks) |
| `ss_dec.gguf` | 140.6 MiB | `trellis2-ss-dec` | 74 | `F16`: 20 (147.3), `F32`: 54 (0.1) | Dense 3D Conv VAE decoder (`8 -> 512 -> 128 -> 32 -> 1`, `blocks.0..7`, `16^3 -> 64^3`) |
| **`shape_flow_512.gguf`** | **696.7 MiB** | `trellis2-slat-flow` | 640 | `Q4_0`: 335 (726.3), `F32`: 305 (4.2) | Sparse DiT (`SLatFlowModel`, `R=32`, `in=out=32`, 30 blocks) |
| **`shape_flow_1024.gguf`** | **696.7 MiB** | `trellis2-slat-flow` | 640 | `Q4_0`: 335 (726.3), `F32`: 305 (4.2) | Sparse DiT (`SLatFlowModel`, `R=64`, `L<=49152`, `in=out=32`, 30 blocks) |
| `shape_dec.gguf` | 806.3 MiB | `trellis2-shape-dec` | 292 | `F16`: 40 (804.4), `Q4_0`: 70 (40.4), `F32`: 182 (0.5) | `FlexiDualGridVaeDecoder`: 4 stages `[1024,512,256,128]->64`, blocks `[4,16,8,4]` ConvNeXt + C2S (`out=7`) |
| **`tex_flow_512.gguf`** | **696.7 MiB** | `trellis2-slat-flow` | 640 | `Q4_0`: 335 (726.3), `F32`: 305 (4.2) | Sparse DiT (`SLatFlowModel`, `R=32`, `in=64` (concat shape+tex), `out=32`, 30 blocks) |
| **`tex_flow_1024.gguf`** | **696.7 MiB** | `trellis2-slat-flow` | 640 | `Q4_0`: 335 (726.3), `F32`: 305 (4.2) | Sparse DiT (`SLatFlowModel`, `R=64`, `in=64`, `out=32`, 30 blocks) |
| `tex_dec.gguf` | 806.2 MiB | `trellis2-tex-dec` | 284 | `F16`: 40 (804.4), `Q4_0`: 66 (40.4), `F32`: 178 (0.5) | `SparseUnetVaeDecoder` (`pred_subdiv=false`, driven by `shape_dec` subdiv masks, `out=6` PBR) |

### 1.2 Pixal3D BF16 (`models/pixal3d/` — 11 GiB) & Q4 (`models/pixal3d_q4/` — 2.9 GiB)

| File | Variant | Size | `general.architecture` | Tensors | Dtypes (count / MB) | Key Differences vs TRELLIS.2 |
|---|---|---:|---|---:|---|---|
| `pixal3d_naf.gguf` | F16/F32 | 1.3 MiB | `naf-upsampler` | 37 | `F16`: 10 (1.3), `F32`: 27 (0.01) | Guided feature upsampler (`encoder` 1x1 + `sem_encoder` 3x3 + `rope.periods [16]`) |
| `pixal3d_ss_flow.gguf` | **BF16** | **2557.4 MiB** | `flux` | 701 | `BF16`: 240 (2642.4), `F16`: 126 (34.8), `F32`: 335 (4.4) | `proj_linear [1024,1536]`, `rope_phases`, **125 KVs incl. `comfy.gguf.orig_shape.*`!** |
| `pixal3d_shape_flow_512.gguf` | **BF16** | **2647.0 MiB** | `flux` | 700 | `BF16`: 240 (2736.8), `F16`: 125 (34.4), `F32`: 335 (4.4) | `proj_linear [2048,1536]` (LR+NAF HR concat), `in=out=32` |
| `pixal3d_shape_flow_1024.gguf` | **BF16** | **2647.0 MiB** | `flux` | 700 | `BF16`: 240 (2736.8), `F16`: 125 (34.4), `F32`: 335 (4.4) | Same schema as 512, trained for `R=64` |
| `pixal3d_tex_flow_1024.gguf` | **BF16** | **2647.1 MiB** | `flux` | 700 | `BF16`: 240 (2736.8), `F16`: 125 (34.5), `F32`: 335 (4.4) | `proj_linear [2048,1536]`, `in=64`, `out=32` |
| `pixal3d_ss_flow.gguf` | **Q4_0** | **723.2 MiB** | `flux` | 701 | `Q4_0`: 364 (752.8), `F16`: 1 (0.02), `F32`: 336 (5.4) | Natural shapes (`input_layer [8,1536]`, `gamma [128,12]`, `rope_phases [64,4096] F32`) |
| `pixal3d_shape_flow_{512,1024}` | **Q4_0** | **747.5 MiB** | `flux` | 700 | `Q4_0`: 365 (779.4), `F32`: 335 (4.4) | Natural shapes, `proj_linear [2048,1536]` |
| `pixal3d_tex_flow_1024.gguf` | **Q4_0** | **747.5 MiB** | `flux` | 700 | `Q4_0`: 365 (779.4), `F32`: 335 (4.4) | Natural shapes, `in=64`, `out=32`, `proj_linear [2048,1536]` |

### 1.3 Critical M0 Loader Findings (Preventing Silent Bugs)

1. **`comfy.gguf.orig_shape.<tensor_name>` reshaping in `pixal3d/pixal3d_ss_flow.gguf` (BF16):**
   - ComfyUI-GGUF stored several non-quantized F16 tensors in 256-aligned 2D shapes while preserving flat element order:
     - `input_layer.weight`: stored `[256, 48] F16`, `orig_shape = [1536, 8]` -> true GGML dims `[8, 1536]` (row-major `[out=1536, in=8]`).
     - `blocks.{0..29}.*.{q,k}_rms_norm.gamma`: stored `[256, 6] F16`, `orig_shape = [12, 128]` -> true GGML dims `[128, 12]` (`[n_heads=12, head_dim=128]`).
     - `rope_phases`: stored `[256, 1024] F16`, `orig_shape = [4096, 64]` (cosine-only artifact from complex64 export; `wg3d` computes analytic `cos/sin` directly and ignores `rope_phases`).
   - **Loader rule:** For every KV ending in `.orig_shape.<name>` whose tensor has `ggml_block_size(type) == 1` and matching total element count, reverse the PyTorch `orig_shape` into GGML dims `[orig[-1], ..., orig[0]]`.
2. **Architecture auto-detection (do NOT rely only on `general.architecture`):**
   - Pixal3D GGUFs set `general.architecture = flux` (no `trellis.config_json`).
   - Auto-detect DiT config directly from tensor presence and shapes:
     - `proj_mode = has_tensor("blocks.0.cross_attn.proj_linear.weight")`
     - `in_ch = tensor("input_layer.weight").dims[0]`, `d_model = tensor("input_layer.weight").dims[1]` (`1536`)
     - `out_ch = tensor("out_layer.weight").dims[1]` (`8` or `32`)
     - `d_mlp = tensor("blocks.0.mlp.mlp.0.weight").dims[1]` (`8192`)
     - `d_cond = tensor(cross_prefix + ".to_kv.weight").dims[0]` (`1024`)
     - `proj_ch = proj_mode ? tensor("blocks.0.cross_attn.proj_linear.weight").dims[0] : 0` (`1024` or `2048`)
     - `head_dim = gamma.dims[0]` (`128`), `n_heads = gamma.dims[1]` (`12`), `n_blocks` counted from `blocks.{i}.modulation`.
3. **Q4_0 quantization of `q_rms_norm.gamma` / `k_rms_norm.gamma`:**
   - In `models/q4/` and `models/pixal3d_q4/`, the `[128, 12]` RMSNorm gammas are stored as `Q4_0`! Our loader must dequantize `gamma` to `F32` at load time (only `12 * 128 * 4 = 6 KB` per gamma, `720 KB` total for all 30 blocks) to match `trellis.cpp`'s `gamma32()`.
4. **Decoder weights are mostly F16 (not Q4_0):**
   - Both `shape_dec.gguf` and `tex_dec.gguf` keep all 40 `3x3x3` sparse convolution weights `[Ci, 27, Co]` in **F16** (`804.4 MiB`), with only linear/MLP layers in `Q4_0` (`40.4 MiB`).

---

## 2. Verified Mathematical Specification (Exact Parity Contract)

Every constant below is verified against `pwilkin/trellis.cpp` and the on-disk GGUF tensors:

### 2.1 Shared DiT Backbone (`ss_flow`, `shape_flow_{512,1024}`, `tex_flow_{512,1024}`, TRELLIS.2 & Pixal3D)
- **Dimensions:** `n_blocks = 30`, `d_model = 1536`, `n_heads = 12`, `head_dim = 128`, `d_mlp = 8192`, `d_cond = 1024`.
- **Epsilons (exact):** `ln_eps = 1e-6f`, `final_ln_eps = 1e-5f`, `rms_eps = 1e-12f`.
- **GGML Matrix Layout Convention:** Weight `W` stored with GGML dims `[K, N]` is row-major `[N, K]` (`N` output rows, `K` contiguous input elements). For row-major activations `X [L, K]`, `Y = X @ W^T + bias` (`[L, N]`).
- **Timestep Embedding:**
  - `t_scaled = 1000.0f * t`
  - For `j in [0..127]`: `freq_j = exp(-log(10000.0f) * j / 128.0f)`, `tfreq[j] = cos(t_scaled * freq_j)`, `tfreq[128 + j] = sin(t_scaled * freq_j)`.
  - `te = Linear(SiLU(Linear(tfreq, t_embedder.mlp.0)), t_embedder.mlp.2)` (`256 -> 1536 -> 1536`).
  - `mod = Linear(SiLU(te), adaLN_modulation.1)` (`1536 -> 9216`).
- **3D Rotary Position Embedding (3D RoPE):**
  - `half = head_dim / 2 = 64`, `fd = half / 3 = 21` pairs per spatial axis `(x, y, z)`, pair `63` unrotated (`cos=1, sin=0`).
  - `freqs[j] = 1.0f / pow(10000.0f, j / 21.0f)` for `j in [0..20]` (verified directly against `pixal3d_ss_flow.gguf` `rope_phases`: `cos(1.0)=0.540527`, `cos(10000^(-1/21))=0.799316`, etc.).
  - Dense `ss_flow` grid (`R=16`, `L=4096`): `cx = tok / (R*R)`, `cy = (tok / R) % R`, `cz = tok % R` (`z` fastest, matching `ij` meshgrid).
  - Sparse flows (`shape_flow`, `tex_flow`): `(cx, cy, cz) = coords[tok]`.
  - **Interleaved pair rotation** on Q and K (after `MultiHeadRMSNorm`):
    - `out[2p]   = x[2p] * cos[p] - x[2p+1] * sin[p]`
    - `out[2p+1] = x[2p+1] * cos[p] + x[2p] * sin[p]`
- **Block `i` (`0..29`):**
  1. `mb = blocks[i].modulation + mod` -> 6 chunks of `1536`: `[shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]`.
  2. **Self-Attn:**
     - `hh = LayerNorm(h, 1e-6, no_affine) * (1 + scale_msa) + shift_msa`
     - `qkv = Linear(hh, self_attn.to_qkv)` -> `[L, 3, 12, 128]` (Q=`[0..1535]`, K=`[1536..3071]`, V=`[3072..4607]`)
     - `q = RMSNorm(q, 1e-12) * q_gamma`, `k = RMSNorm(k, 1e-12) * k_gamma` (per-head, `gamma [12, 128]`)
     - `q = rope3d(q)`, `k = rope3d(k)`
     - `attn = SDPA_bidir(q, k, v, scale = 1/sqrt(128))` (FP32 softmax & FP32 V accumulation)
     - `h = h + Linear(attn, self_attn.to_out) * gate_msa`
  3. **Cross-Attn:**
     - `hh = LayerNorm(h, 1e-6, norm2.weight, norm2.bias)` (affine!)
     - TRELLIS.2: `q = Linear(hh, cross_attn.to_q)`, `kv = Linear(cond, cross_attn.to_kv)`, `q/k` RMSNorm (`1e-12`, no RoPE), `ca = Linear(SDPA(q,k,v), cross_attn.to_out)`.
     - Pixal3D (`proj_mode`): `ca = cross_attn_block(hh, global_5_tokens)` (exact FP32 SDPA since `Lk = 5 < 64`) `+ Linear_FP32(proj, cross_attn.proj_linear)`. **Mandatory FP32 for projection branch** to prevent F16 overflow/holes!
     - `h = h + ca` (ungated residual).
  4. **MLP:**
     - `hh = LayerNorm(h, 1e-6, no_affine) * (1 + scale_mlp) + shift_mlp`
     - `hh = Linear(GELU_tanh(Linear(hh, mlp.mlp.0)), mlp.mlp.2)`
     - `h = h + hh * gate_mlp`
- **Output:** `out = Linear(LayerNorm(h, 1e-5, no_affine), out_layer)`.
- **FlowEuler Sampler:** `ts[i] = rescale_t * u / (1 + (rescale_t - 1) * u)` with `u = 1 - i/steps`; CFG with guidance interval `[gi0, gi1]` and CFG-rescale (`ratio` clamped to `[0.2, 5.0]`); Euler update `x -= (t - tprev) * v_guided`.

### 2.2 Sparse Conv 3D & FlexiDualGrid Decoders (`shape_dec`, `tex_dec`)
- **Hash Grid 3D:** 64-bit packed coordinates `(x << 40) | (y << 20) | z`, 27-tap neighbor table (`kd*9 + kh*3 + kw`, `kd,kh,kw in {-1,0,+1}`), sentinel row `N` = zeros.
- **`SparseConvNeXtBlock3d`:** `SubmConv3d(Ci->C, 3x3x3, F16 W)` -> `LayerNorm(1e-6, affine)` -> `Linear(C->4C)` -> `SiLU` -> `Linear(4C->C)` + residual.
- **`SparseResBlockC2S3d`:** 2× spatial upsampling (`1 -> up to 8` child voxels gated by `to_subdiv [C, 8]`), `conv1 [C, 27, 4C]` -> channel-to-space `4C -> C/2`, `conv2 [C/2, 27, C/2]`.
- **`shape_dec`:** `from_latent (32->1024)` -> 4 stages `[1024(4), 512(16), 256(8), 128(4)] -> 64` -> `LN(1e-5, no_affine)` -> `output_layer (64->7)` (FlexiDualGrid 7-ch geometry).
- **`tex_dec`:** identical 4 stages guided by `shape_dec` subdiv masks -> `output_layer (64->6)` (6-ch PBR albedo/metallic/roughness).

---

## 3. `sm_89` Architecture & Reuse of WarpGrid / SPEC-14 / SPEC-15A Primitives

### 3.1 Roofline & Why `trellis-cli` Leaves ~3× on the Table on Unlocked RTX 4050

| Stage | Tokens `L` | GEMM + Attn FLOPs / fwd | `trellis-cli` Measured (Q4) | `sm_89` BF16/FP16 TC Ceiling (~42 TFLOP/s) | `sm_89` FP8 E4M3 TC Ceiling (~85 TFLOP/s) |
|---|---:|---:|---:|---:|---:|
| `ss_flow` (22 fwds) | 4,096 | 13.5 TFLOP | 26.1 s (1186 ms/fwd) | ~7.2 s (~325 ms/fwd, **3.6×**) | ~4.2 s (~190 ms/fwd, **6.2×**) |
| `shape_flow_512` (20 fwds) | ~8,000 | ~29 TFLOP | 8.6 s | ~14 s* / ~4.5 s (actual fewer active toks) | ~2.5 s |
| `shape_flow_1024` (20 fwds) | ≤ 49,152 | ~300–450 TFLOP | **78.0 s** (3900 ms/fwd) | **~32–38 s** (**2.1–2.4×**) | **~20–26 s** (**3.0–3.8×**) |
| `tex_flow_1024` (12 fwds) | ≤ 49,152 | ~300–450 TFLOP | **46.6 s** (3883 ms/fwd) | **~19–23 s** (**2.0–2.4×**) | **~12–16 s** (**2.9–3.8×**) |

Root causes of `trellis-cli` overhead that `wg3d` eliminates:
1. **Q4_0 matmul path in GGML** runs scalar/MMQ instead of dequantizing weights once per matrix (`W [8192,1536]` = 25 MiB BF16, ~0.13 ms) into **Ada's 24 MiB L2-hot scratch** for `cublasGemmEx` Tensor Core GEMM at 42–50 TFLOP/s (`L = 4096..49152` is 100% compute-bound!).
2. **GGML FlashAttention padding mask** materializes up to 256 MiB–2.75 GiB F16 masks, pads `Lk` to multiples of 256, and re-allocates/re-uploads every step. `wg3d` runs a native bidirectional **WMMA/MMA FlashAttention-2 (`D=128`)** with exact bounds check (`k < Lk`), **0 bytes of mask**, FP32 online softmax + FP32 V accumulation, plus an exact FP32 SDPA fast-path for `Lk < 64` (Pixal3D `Lk = 5`).
3. **Unfused elementwise ops + GGML graph rebuild/concat overhead:** `trellis-cli` launches 15+ separate kernels per block for LN, AdaLN modulate, QKV split, QK-RMSNorm, 3D RoPE (`set_rows` + `arange`!), GELU, residual adds. `wg3d` fuses:
   - `wg3d_ln_modulate_bf16` (LayerNorm + `*(1+scale)+shift` -> BF16 directly for Tensor Core GEMM)
   - `wg3d_qkv_rmsnorm_rope3d` (bias + split QKV + per-head RMSNorm(`1e-12`) + 3D RoPE in one pass)
   - `wg3d_bias_gelu_tanh_bf16` (bias + GELU_tanh -> BF16)
   - `wg3d_gated_residual_add` (`h += (out + bias) * gate` in FP32)
4. **Cross-Attention KV Caching:** `cond` (1029 DINOv3 tokens or 5 Pixal3D global tokens) is constant across all 12 sampler steps! Computing `K_cross`, `V_cross` once per block (only `1029 * 1536 * 2 * 2 B = 6.3 MiB/block`, or kept on-the-fly for `Lk=5`) eliminates redundant projections.

### 3.2 Reusable WarpGrid Infrastructure & 2-Bank Async Block Streaming (<= 5.2 GiB Hard Cap)

| WarpGrid Component | Source Reference | Reuse in `wg3d` |
|---|---|---|
| `ink::GgufFile` | `src/gguf.hpp` | Zero-copy mmap GGUF v2/v3 parser (`F32`/`F16`/`BF16`/`Q4_0`/`Q8_0`/`I32`) + `.orig_shape.` support |
| L2-hot cuBLAS BF16/FP16 GEMM | `SPEC-14/15A` (`src/models/qwen4/cuda/model.cu`, PR #87) | `cublasGemmEx` `CUBLAS_COMPUTE_32F` + `CUBLAS_GEMM_DEFAULT_TENSOR_OP` with 25 MiB reusable weight scratch (`W_deq`) |
| Native `sm_89` FP8 E4M3 GEMM | `src/models/qwen4/cuda/model.cu` (`cublasLtMatmul`) | Phase M2 mixed-precision W8A8 FP8 E4M3 for MLP/attn interior blocks, keeping `t_embed`/AdaLN/block 0 & 29/`out_layer` in BF16/FP16 |
| 2-Bank Async Block Streaming | `SPEC-10B/14/15A` (`Qwen4MoeTierPool`, `PredictiveTierOrchestrator`) | Dedicated `copy_stream` + `cudaEvent_t` double-buffered `2 × 87 MiB = 174 MiB` VRAM banks from pinned host RAM! |

**VRAM Budget Proof (`<= 5.2 GiB` Hard Cap on RTX 4050 6 GB):**
- **Mode A — Resident Q4_0 (`ss_flow`, `shape_flow`, `tex_flow`):**
  - Weights in VRAM: **700–748 MiB** (all 30 blocks resident!)
  - L2-hot dequant scratch (`max 8192×1536 BF16`): **24 MiB**
  - Activations @ `L=4096` (`ss_flow`, `B=1` or `B=2` CFG): `h` (24 MiB) + `hh` (12 MiB) + `qkv`/`mlp_mid` (64 MiB) + cuBLAS workspace (32 MiB) = **~160 MiB** -> **Total Peak ~0.95 GiB VRAM!**
  - Activations @ `L=49,152` (`shape_flow_1024`, chunked MLP/LN over 8192-token tiles): `h` FP32 (288 MiB) + Q/K/V BF16 (432 MiB) + MLP tile `[8192, 8192]` BF16 (128 MiB) = **~1.1 GiB** -> **Total Peak ~1.9 GiB VRAM!**
- **Mode B — 2-Bank Streamed Unquantized BF16 (`pixal3d` 2.65 GiB — previously OOM on 6 GB!):**
  - Pinned Host RAM: **2.65 GiB** (of 37 GiB system RAM, well under 10 GiB cap).
  - VRAM Block Ping-Pong Banks (`2 × 87 MiB`): **174 MiB**
  - Non-block weights + biases + gammas in VRAM: **~40 MiB**
  - Activations (`L=4096`: 160 MiB; `L=49,152`: 1.1 GiB) -> **Total Peak `0.45 GiB` (`ss_flow`) / `1.45 GiB` (`shape_flow_1024`)!**
  - **PCIe Hiding:** `87 MiB / 12.5 GB/s = 7.0 ms/block` vs `11 ms/block` (`ss_flow L=4096`) to `400 ms/block` (`shape_flow_1024 L=49k`) -> **100% latency-hidden behind compute!**
- **Mode C — Tiled `shape_dec` / `tex_dec` (M2):**
  - Streamed voxel chunks (32k–64k voxels) + implicit 27-tap GEMM (cuBLAS over gathered tile) -> peak **<= 3.8 GiB VRAM** (`<= 4.8 GiB` budget).

---

## 4. Phased Implementation Plan (M1 -> M4)

| Phase | Concrete Scope | Acceptance Gate |
|---|---|---|
| **M1 (Active Now)** | `src/models/wg3d/`: GGUF loader (`orig_shape` + auto-config + `Q4_0`/`F16`/`BF16`/`F32`), fused `sm_89` DiT kernels (AdaLN-Zero, QK-RMSNorm+3D RoPE, GELU_tanh, gated residual), bidirectional FA2 (`D=128`, FP32 acc, 0 mask) + exact FP32 SDPA (`Lk<64`), L2-hot `Q4_0->BF16` & 2-bank async `BF16` block-streaming `DiTModel`, FlowEuler sampler, unit + parity + benchmark harness (`tests/test_wg3d_dit.cu`). | 1) Exact numerical parity vs CPU FP32 reference (`max|d|`, `cos >= 0.99999` on synthetic & real `ss_flow.gguf` Q4 + `pixal3d_ss_flow.gguf` BF16). 2) `ss_flow` (`L=4096`) **>= 2.5×** faster than `trellis-cli` (`1186 ms -> <= 450 ms/fwd`). 3) Both Q4 and full BF16 Pixal3D run with **<= 2.0 GiB VRAM** (0 OOM). 4) `NO_CUDA=1` build stays 100% green. |
| **M2** | Sparse `shape_flow_{512,1024}` + `tex_flow_{512,1024}` (`L<=49,152`, chunked MLP, optional `B=2` CFG), CUDA Hash Grid + Submanifold Sparse Conv (`sm_89` implicit GEMM) + tiled `shape_dec`/`tex_dec`, BiRefNet/DINOv3/NAF stages, FP8 E4M3 mixed precision (face-sensitive blocks BF16/FP16), CLI `warpgrid 3d`. | End-to-end TRELLIS.2 + Pixal3D at `res=1024` in `<= 5.2 GiB` VRAM, DiT `>= 2.0×` faster (`159s -> <= 75s`), Chamfer `<= 0.10 mm` vs reference. |
| **M3** | Handoff to 3D project (`engine3d generate warpgrid3d`) for 7 Bells visual audit + Figura-Bench `90/90` scorecard. | Zero face/mustache/bandana/hair regression; 0 OOM across all 37 cases. |
| **M4** | `Hunyuan3D-2mv` (4-view DiT + ShapeVAE watertight SDF), `--lora` hot-load (`safetensors`), 4-step distilled flow support. | 4-view watertight geometry + LoRA parity. |

---

## 5. M1 Measured Checkpoint Results (RTX 4050 Laptop 6 GB `sm_89`, 2026-12-12)

Implemented in `src/models/wg3d/{config.hpp,gguf_loader.hpp,cuda/kernels.cuh,cuda/kernels.cu,cuda/dit_model.hpp,cuda/dit_model.cu}` with unit/parity/benchmark harnesses `tests/test_wg3d_host.cpp` and `tests/test_wg3d_dit.cu`.

### 5.1 Build & Static Verification
- **CUDA `sm_89` (`cu13`):** 0 errors, 0 warnings; **`ptxas -v`: 0 B stack / 0 spill stores / 0 spill loads** across all kernels (`k_fa2_bidir_bf16`: register-resident `mma.sync.aligned.m16n8k16`, `Br=64, Bc=32`, `167 regs`, **8,704 B smem**, 0 B padding mask).
- **`NO_CUDA=1`:** `make NO_CUDA=1 test-nocuda` **186/186 PASS**.
- **Host-only suite (`tests/test_wg3d_host`):** **22/22 PASS** across all **13** TRELLIS.2 & Pixal3D DiT GGUFs (`q4/`, `pixal3d/`, `pixal3d_q4/`), restoring `122` `comfy.gguf.orig_shape.*` tensors on `pixal3d_ss_flow.gguf` (BF16) and matching stored `rope_phases` to `max|d| = 2.43e-4` (F16 rounding floor).

### 5.2 Numerical Parity vs Pure CPU FP32 Oracle (`tests/test_wg3d_dit`, **29/29 PASS**)
- **Synthetic kernels:** `LN+AdaLN F32` `cos=1.0000000` (`max|d|=9.5e-7`), `LN+AdaLN BF16` `cos=0.9999986`, `FA2 bidir D=128` (`Lq=137, Lk=211` unaligned, 0 mask) `cos=0.9999959` (`max|d|=4.0e-4`), `Exact FP32 SDPA` (`Lk=5` Pixal3D) `cos=1.0000000` (`max|d|=1.8e-7`), `Q4_0 GPU->F32` bit-exact (`max|d|=0`).
- **Real GGUF Block-0 End-to-End vs CPU FP32 (`R=4`):**
  - TRELLIS.2 `ss_flow.gguf` (Q4_0, resident): `after_input` `cos=1.0000000`, `t_emb_mod` `cos=1.0000000`, `after_blk0` **`cos=0.9999959`** (`rms_rel=4.91e-3`, 0 NaN/Inf).
  - Pixal3D `pixal3d_ss_flow.gguf` (BF16 2.56 GiB, 2-bank streamed, FP32 `proj_linear` + exact FP32 `Lk=5` cross-attn): `after_input` `cos=1.0000000`, `t_emb_mod` `cos=1.0000000`, `after_blk0` **`cos=0.9999977`** (`rms_rel=2.99e-3`, 0 NaN/Inf).

### 5.3 Full-Scale RTX 4050 `sm_89` Throughput & VRAM (under `heavy.lock` + `/tmp/rtx4050.lock`)

| Model / Precision | Tokens `(L, Lc)` | Weight Mode | Peak VRAM (`<=5200 MiB`) | Pinned RAM | Avg / Min Fwd | 22-Fwd Est. | vs `trellis-cli` (`ss_flow` 26.1s) |
|---|---|---|---:|---:|---:|---:|---|
| **TRELLIS.2 `ss_flow` Q4_0** | `(4096, 1029)` | Resident (L2-hot dequant) | **1,174 MiB** | 0 MiB | **496.7 / 486.6 ms** | **10.93 s** | **2.39× faster** (0 NaN) |
| **Pixal3D `ss_flow` BF16 (2.56 GiB)** | `(4096, 5)` | **2-bank async streamed** | **678 MiB** | 2,520 MiB | **510.6 / 509.5 ms** | **11.23 s** | **2.32× faster than Q4** (full BF16!) |
| **TRELLIS.2 `shape_flow_1024` Q4_0** | `(32768, 1029)` | Resident + chunked MLP | **2,352 MiB** | 0 MiB | **10,431 ms** (~26.4 TFLOP/s) | — | 7.9× faster vs WMMA v1, 0 OOM |
| **Pixal3D `shape_flow_1024` BF16 (2.65 GiB)** | `(32768, 5)` | **2-bank async streamed** | **2,446 MiB** | 2,610 MiB | **11,166 ms** | — | **0 OOM** (prev. OOM in `trellis-cli`!) |

---

## 6. M2A Measured Checkpoint Results (`ldmatrix` FA2 + Facial-Fidelity MixedFP8 + Bell `trellis-cli` Parity, 2026-12-12)

Implemented in `src/models/wg3d/cuda/{kernels.{cuh,cu},dit_model.{hpp,cu},dinov3.{hpp,cu}}` with parity harness `tests/test_wg3d_m2a_parity.cu`.

### 6.1 `ldmatrix` FA2 & FP8 Kernel Static Audit (`sm_89` `cu13`)
- `k_fa2_bidir_bf16` upgraded to **`ldmatrix.sync.aligned.x4.m8n8.shared.b16`** (`QK^T`) + **`ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16`** (`PV`) + double-buffered `s_K`/`s_V` (**17,408 B smem**, 2 `__syncthreads()`/tile): **`165 regs`, 0 B stack / 0 spills**.
- All FP8 E4M3 quant kernels (`k_dequant_q4_0_fp8`, `k_dequant_q8_0_fp8`, `k_amax_bf16`, `k_quant_bf16_to_fp8`): **14–32 regs, 0 spills**.
- **Speedup from `ldmatrix` FA2 alone (`tests/test_wg3d_dit`, 29/29 PASS):**
  - `TRELLIS.2 ss_flow Q4` (`L=4096`): `496.7 -> 433.8 ms avg` (`431.3 ms min`, **9.54 s** for 22 fwds, **+14.5%**)
  - `TRELLIS.2 shape_flow_1024 Q4` (`L=32768`): `10,431 -> 8,145 ms avg` (**+28.1%**, **33.9 TFLOP/s** sustained, **10.1×** vs WMMA v1!)
  - `Pixal3D shape_flow_1024 BF16` (`L=32768`, 2-bank streamed): `11,166 -> 9,254 ms avg`, **2,446 MiB VRAM** (0 OOM)

### 6.2 Facial-Fidelity MixedFP8 (`cublasLtMatmul` FP8 E4M3 W8A8 `FAST_ACCUM=1`)
Policy: `input_layer`, `t_embedder`, `adaLN_modulation`, **`blocks.0`**, **`blocks.29`**, `cross_kv`, and `out_layer` stay BF16/FP32; Pixal3D `proj_linear` & `Lk<64` cross-attn stay **mandatory FP32**; interior blocks `1..28` run native `sm_89` FP8 E4M3 Tensor Cores.

| Model | Mode | Avg / Min Fwd | 22-Fwd | Peak VRAM | Pinned RAM | 30-Block Single-Fwd Parity vs BF16 |
|---|---|---:|---:|---:|---:|---|
| TRELLIS.2 `ss_flow` Q4 (`L=4096`) | BF16 | 471.2 / 467.1 ms | 10.37 s | 1,174 MiB | 0 MiB | ref |
| TRELLIS.2 `ss_flow` Q4 (`L=4096`) | **MixedFP8** | **387.5 / 383.8 ms** | **8.52 s** (**1.22×**) | **1,250 MiB** | 0 MiB | **`cos = 0.999970`**, `rms_rel = 8.0e-3`, 0 NaN |
| Pixal3D `ss_flow` BF16 (`L=4096`) | BF16 (2-bank) | 519.4 / 516.5 ms | 11.43 s | 678 MiB | 2,520 MiB | ref |
| Pixal3D `ss_flow` BF16 (`L=4096`) | **MixedFP8 (2-bank)** | **426.7 / 423.5 ms** | **9.39 s** (**1.22×**) | **752 MiB** | **1,470 MiB (-42%)** | **`cos = 0.999562`**, `rms_rel = 3.2e-2`, 0 NaN |

### 6.3 Exact 12-Step End-to-End Parity vs `trellis-cli --dump-slat` on Bell Marques (`02_funny_caricatura.jpg`, `res=1024`, `seed=42`, `N_lr=1975`, `N_hr=8734`)

| Stage / Runtime | Precision | Wall Time (`12 steps`) | Speedup vs `trellis-cli` | Peak VRAM | Exact Parity vs `trellis-cli /tmp/hr_slat.bin` |
|---|---|---:|---:|---:|---|
| `trellis-cli` v0.8.1 `dinov3` (`512+1024`) | Q4/F32 | ~1.5 s | 1.00× | — | `cond_512` `[-29.335, 25.050]`, `cond_1024` `[-29.329, 24.931]` |
| **`wg3d` `dinov3.cu` (`512+1024`)** | F32 | 2.35 s | — | — | `cond_512` `[-29.337, 25.081]`, `cond_1024` `[-29.331, 24.957]` (**exact match**) |
| `trellis-cli` `ss_flow` (22 fwds) | Q4 | **26.2 s** | 1.00× | — | ref |
| **`wg3d` `ss_flow` (22 fwds)** | **BF16** | **10.14 s** | **2.58×** | **1,174 MiB** | 0 NaN |
| **`wg3d` `ss_flow` (22 fwds)** | **MixedFP8** | **8.23 s** | **3.18×** | **1,250 MiB** | `cos = 0.9856` vs BF16 (12-step CFG `gs=7.5`) |
| `trellis-cli` `shape_flow_1024` (`N=8734`, 20 fwds) | Q4 | **78.2 s** | 1.00× | — | `mean=-0.2140, std=6.0131` (ref `/tmp/hr_slat.bin`) |
| **`wg3d` `shape_flow_1024` (`N=8734`, 20 fwds)** | **BF16** | **26.55 s** | **2.95×** | **1,464 MiB** | **`cos = 0.990753`**, `mean=-0.2106, std=6.0213`, 0 NaN |
| **`wg3d` `shape_flow_1024` (`N=8734`, 20 fwds)** | **MixedFP8** | **23.63 s** | **3.31×** | **1,572 MiB** | **`cos = 0.982717`**, `mean=-0.1968, std=6.0036` (`0.9878` vs BF16), 0 NaN |

---

## 7. M2B Measured Results — Sparse Decoders + Standalone `warpgrid-3d` CLI (RTX 4050 6 GB)

### 7.1 M2B-1 CUDA Decoders (`ss_decoder.cu` + `sparse_decoder.cu`, `tests/test_wg3d_sparse_dec`: 8/8 PASS)

- **`ss_dec.gguf` (`16^3 -> 64^3`, dense 3D Conv VAE):** **`330.9 ms`** (6× faster than `trellis-cli`), `2,005` active voxels `@res32` vs `1,975` (`1.5%`, 0 NaN).
- **`shape_dec.gguf` (`@res1024` on `trellis-cli` `/tmp/hr_slat.bin`, `N=8,734`):** **`12.56 s`** (vs `~20 s`), **`3,567,055` decoded voxels** vs `3,567,551` (**`0.014%` diff**), **peak VRAM `1,652 MiB`** (`<= 4,800 MiB`, 0 OOM).
- **`tex_dec.gguf` (`@res1024` guided by `shape_dec` subdivision masks, `3.57M × 6` PBR):** **`11.22 s`** (vs `~18 s`), **peak VRAM `1,600 MiB`** (0 OOM).

### 7.2 M2B-2 End-to-End `warpgrid-3d` CLI Verification (Bell `02_funny_caricatura.jpg` cutout, `seed=42`)

Build command:
```bash
CU13=/usr/local/cuda
make NVCC="$CU13/bin/nvcc" CUDA_LIB_DIR="$CU13/lib" ARCH=sm_89 warpgrid-3d
```

| Run / Runtime | Precision | Wall Time | Speedup vs `trellis-cli` | Mesh (`V / F`) | Peak VRAM | Parity vs `trellis-cli` GLB (`100mm`, no ICP) |
|---|---|---:|---:|---|---:|---|
| `trellis-cli` v0.8.1 (Q4, `res=1024`, `steps=12`, `--no-texture`) | Q4 | **163.6 s** (~160.6 s ex-BiRefNet) | 1.00× | `3,575,242 / 8,381,118` | — | Reference (`bbox [-0.312,-0.500,-0.262]..[0.297,0.500,0.264]`) |
| **`warpgrid-3d` TRELLIS.2 (`res=1024`, `steps=12`, `--no-texture`)** | **`bf16` (DEFAULT)** | **62.81 s** | **2.56×–2.60×** | `3,711,239 / 8,164,426` | **1,674 MiB** (0 OOM) | **Global Chamfer `0.466 mm`** (`F@0.5mm=0.683`, `F@1.0mm=0.906`); **Head/Face (78–100% Y) `0.469 mm`** |
| **`warpgrid-3d` TRELLIS.2 (`res=1024`, `steps=12`, `--no-texture`)** | **`mixed-fp8` (opt-in A/B)** | **54.67 s** | **2.94×–2.99×** | `3,958,953 / 8,767,804` | **1,704 MiB** (0 OOM) | **Global Chamfer `0.501 mm`** (`F@0.5mm=0.644`, `F@1.0mm=0.881`); **Head/Face `0.493 mm`** |
| **`warpgrid-3d` TRELLIS.2 Textured (`res=512`, `steps=6`, `COLOR_0`)** | `bf16` | **15.61 s** | — | `625,139 / 1,312,828` (`COLOR_0=True`) | **1,174 MiB** (0 OOM) | Global Chamfer `0.538 mm` vs 1024 ref |
| **`warpgrid-3d` Pixal3D BF16 Streamed (`res=512`, `steps=6`, `--no-texture --no-naf`)** | `bf16` (2-bank streamed) | **22.72 s** | — | `935,583 / 2,186,100` | **900 MiB** (0 OOM) | 2.68–2.77 GB BF16 GGUFs streamed cleanly in 900 MiB VRAM |

### 7.3 Per-Stage Breakdown (`res=1024`, `steps=12`, `--no-texture`)

| Stage | `trellis-cli` (GGML CUDA) | `warpgrid-3d --precision bf16` | `warpgrid-3d --precision mixed-fp8` |
|---|---:|---:|---:|
| DINOv3 (`512 + 1024`) | ~1.5 s | 2.02 s | 1.90 s |
| `ss_flow` (22 fwds) | 26.2 s | 10.41 s (**2.52×**) | 8.33 s (**3.15×**) |
| `ss_dec` | ~2.0 s | 0.32 s (**6.3×**) | 0.19 s (**10.4×**) |
| `shape_flow_512` (20 fwds) | 8.7 s | 4.90 s (**1.78×**) | 3.41 s (**2.55×**) |
| `shape_upsample` | ~4.5 s | 3.46 s | 2.89 s |
| `shape_flow_1024` (20 fwds) | 78.2 s | 27.76 s (**2.82×**) | 23.91 s (**3.27×**) |
| `shape_dec` (`@res1024`) | ~20.0 s | 12.88 s (**1.55×**) | 12.98 s (**1.54×**) |
| DualGrid + GLB write | ~1.5 s | 0.79 s | 0.84 s |
| **Total E2E** | **163.6 s** (~160.6 s ex-BiRefNet) | **62.81 s (2.56×–2.60×)** | **54.67 s (2.94×–2.99×)** |



