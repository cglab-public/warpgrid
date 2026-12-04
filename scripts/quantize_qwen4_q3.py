#!/usr/bin/env python3
"""Offline quantizer: Qwen4-35B-A3B-NVFP4 -> Q3_G32_SYM_FP8 MoE + NVFP4 dense.

Quantizes routed MoE experts (40 layers x 256 experts, 32.2B params) to 3.25-bpw
Q3_G32_SYM_FP8 (8-level symmetric Lloyd-Max Gaussian LUT, group_size=32, FP8 E4M3 scale,
F32 global scale) -> ~12.19 GiB total MoE (1.38x smaller than NVFP4, cos ~0.985-0.986).

By default:
  - Keeps lm_head.weight in BF16 (auto-quantized to FP8 E4M3 on low-mem Metal, cos=0.9999)
  - Keeps embed_tokens.weight in BF16 (auto-offloaded via NVMe pread() on low-mem Metal)
  - Quantizes other large 2D dense projections to NVFP4 (cos ~0.9956)
  - Symlinks the 5 FP8 PLE n-gram shards untouched
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import struct
import time
from collections import defaultdict

import numpy as np

# ---------------------------------------------------------------------------
# Lookup tables (bit-exact match with src/metal/qwen4_kernels.metal)
# ---------------------------------------------------------------------------
E2M1_LUT = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
], dtype=np.float32)

E2M1_MID = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

# Symmetric 3-bit Lloyd-Max Gaussian optimal reconstruction levels (Max 1960)
Q3_LM_LUT = np.array([
    -2.151946, -1.343909, -0.756005, -0.245094,
     0.245094,  0.756005,  1.343909,  2.151946,
], dtype=np.float32)
Q3_LM_BNDS = 0.5 * (Q3_LM_LUT[:-1] + Q3_LM_LUT[1:])
Q3_LM_MAX = float(Q3_LM_LUT[-1])


def _make_e4m3_lut() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            val = (m / 8.0) * (2.0 ** -6)
        elif e == 15 and m == 7:
            val = 0.0
        else:
            val = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[b] = s * val
    return lut


E4M3_LUT = _make_e4m3_lut()
E4M3_POS = E4M3_LUT[:127]  # positive finite codes 0..126 (0.0 .. 448.0)


def encode_e4m3_pos(vals: np.ndarray) -> np.ndarray:
    v = np.clip(vals, 0.0, 448.0)
    idx = np.clip(np.searchsorted(E4M3_POS, v), 0, 126)
    prev = np.maximum(idx - 1, 0)
    choose_prev = np.abs(v - E4M3_POS[prev]) < np.abs(E4M3_POS[idx] - v)
    return np.where(choose_prev, prev, idx).astype(np.uint8)


def bf16_bytes_to_f32(raw: bytes, shape) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def dequant_nvfp4(w_u8: np.ndarray, sc_u8: np.ndarray, gscale: float) -> np.ndarray:
    R, half_K = w_u8.shape
    K = half_K * 2
    w = np.empty((R, K), dtype=np.float32)
    w[:, 0::2] = E2M1_LUT[w_u8 & 0xF]
    w[:, 1::2] = E2M1_LUT[(w_u8 >> 4) & 0xF]
    sc = E4M3_LUT[sc_u8] * np.float32(gscale)
    w *= np.repeat(sc, 16, axis=1)
    return w


def quantize_nvfp4(w_f32: np.ndarray):
    """Quantize FP32 [R, K] (K % 16 == 0) to ModelOpt NVFP4 (U8, F8_E4M3, F32)."""
    R, K = w_f32.shape
    assert K % 16 == 0, f"NVFP4 requires K % 16 == 0, got {K}"
    amax = float(np.max(np.abs(w_f32)))
    gscale = np.float32(max(amax / (6.0 * 448.0), 1e-12))
    wb = w_f32.reshape(R, K // 16, 16)
    blk_max = np.max(np.abs(wb), axis=2)
    sc_u8 = encode_e4m3_pos(blk_max / (6.0 * gscale))
    eff_sc = np.maximum(E4M3_LUT[sc_u8] * gscale, 1e-12)
    scaled = wb / eff_sc[:, :, None]
    sign = (scaled < 0).astype(np.uint8) << 3
    code = np.searchsorted(E2M1_MID, np.abs(scaled)).astype(np.uint8)
    nib = (sign | code).reshape(R, K // 2, 2)
    packed = (nib[:, :, 0] | (nib[:, :, 1] << 4)).astype(np.uint8)
    return packed, sc_u8, gscale


def pack_q3_codes(q: np.ndarray) -> np.ndarray:
    """Pack [R, K] uint8 codes in [0..7] (K % 8 == 0) into [R, 3*K//8] uint8.

    Every 8 weights (24 bits) are packed little-endian into 3 bytes:
      v = sum_{i=0..7} (q[i] << (3*i))
      byte0 = v & 0xFF, byte1 = (v >> 8) & 0xFF, byte2 = (v >> 16) & 0xFF.
    32 weights = 12 bytes = 3 x uint32 (4-byte aligned per group).
    """
    R, K = q.shape
    assert K % 8 == 0, f"pack_q3_codes requires K % 8 == 0, got {K}"
    q8 = q.reshape(R, K // 8, 8).astype(np.uint32)
    v = (
        q8[:, :, 0]
        | (q8[:, :, 1] << 3)
        | (q8[:, :, 2] << 6)
        | (q8[:, :, 3] << 9)
        | (q8[:, :, 4] << 12)
        | (q8[:, :, 5] << 15)
        | (q8[:, :, 6] << 18)
        | (q8[:, :, 7] << 21)
    )
    out = np.empty((R, K // 8, 3), dtype=np.uint8)
    out[:, :, 0] = (v & 0xFF).astype(np.uint8)
    out[:, :, 1] = ((v >> 8) & 0xFF).astype(np.uint8)
    out[:, :, 2] = ((v >> 16) & 0xFF).astype(np.uint8)
    return out.reshape(R, (K // 8) * 3)


def dequant_q3_g32_sym_fp8(packed: np.ndarray, sc_u8: np.ndarray, gscale: float) -> np.ndarray:
    R, p_K = packed.shape
    assert p_K % 3 == 0
    n8 = p_K // 3
    K = n8 * 8
    p3 = packed.reshape(R, n8, 3).astype(np.uint32)
    v = p3[:, :, 0] | (p3[:, :, 1] << 8) | (p3[:, :, 2] << 16)
    q = np.empty((R, n8, 8), dtype=np.uint8)
    for i in range(8):
        q[:, :, i] = ((v >> (3 * i)) & 7).astype(np.uint8)
    w = Q3_LM_LUT[q.reshape(R, K)]
    sc = E4M3_LUT[sc_u8] * np.float32(gscale)
    w *= np.repeat(sc, 32, axis=1)
    return w


def quantize_q3_g32_sym_fp8(w_f32: np.ndarray):
    """Quantize FP32 [R, K] (K % 32 == 0) to 3.25-bpw Q3_G32_SYM_FP8.

    Layout matches qwen4_moe_q3_gate_up_kernel / qwen4_moe_q3_down_kernel:
      - weight_q3:         U8      [R, 3*K/8] (8 x 3-bit codes per 3 bytes, little-endian)
      - weight_q3_scale:   F8_E4M3 [R, K/32]  (positive E4M3 per-group scale)
      - weight_q3_scale_2: F32     []         (per-matrix global scale)
    """
    R, K = w_f32.shape
    assert K % 32 == 0, f"Q3_G32 requires K % 32 == 0, got {K}"
    G = K // 32
    wg = w_f32.reshape(R, G, 32)

    wmax = np.maximum(np.max(np.abs(wg), axis=2, keepdims=True), 1e-8)
    best_err = np.full((R, G), np.inf, dtype=np.float32)
    best_sc = np.zeros((R, G), dtype=np.float32)
    best_q = np.zeros((R, G, 32), dtype=np.uint8)

    for shrink in (1.00, 0.88, 0.76, 0.64):
        sc = (shrink * wmax) / Q3_LM_MAX
        xn = wg / sc
        q = np.searchsorted(Q3_LM_BNDS, xn).astype(np.uint8)
        err = np.sum((wg - Q3_LM_LUT[q] * sc) ** 2, axis=2)
        m = err < best_err
        best_err = np.where(m, err, best_err)
        best_sc = np.where(m, sc[:, :, 0], best_sc)
        best_q = np.where(m[:, :, None], q, best_q)

    # 2 alternating least-squares refinement steps
    for _ in range(2):
        lv = Q3_LM_LUT[best_q]
        denom = np.maximum(np.sum(lv * lv, axis=2), 1e-10)
        nsc = np.maximum(np.sum(lv * wg, axis=2) / denom, 1e-8)
        xn = wg / nsc[:, :, None]
        nq = np.searchsorted(Q3_LM_BNDS, xn).astype(np.uint8)
        err = np.sum((wg - Q3_LM_LUT[nq] * nsc[:, :, None]) ** 2, axis=2)
        m = err < best_err
        best_err = np.where(m, err, best_err)
        best_sc = np.where(m, nsc, best_sc)
        best_q = np.where(m[:, :, None], nq, best_q)

    gscale = np.float32(max(float(np.max(best_sc)) / 448.0, 1e-12))
    sc_u8 = encode_e4m3_pos(best_sc / gscale)

    # Final code snap against actual quantized E4M3 scale
    eff_sc = np.maximum(E4M3_LUT[sc_u8] * gscale, 1e-12)
    best_q = np.searchsorted(Q3_LM_BNDS, wg / eff_sc[:, :, None]).astype(np.uint8)

    packed = pack_q3_codes(best_q.reshape(R, K))
    return packed, sc_u8, gscale


def metrics(ref: np.ndarray, rec: np.ndarray):
    cos = float(np.sum(ref * rec) / (np.linalg.norm(ref) * np.linalg.norm(rec) + 1e-12))
    rel = float(np.linalg.norm(ref - rec) / (np.linalg.norm(ref) + 1e-12))
    return cos, rel


# ---------------------------------------------------------------------------
# Streaming sharded safetensors reader & writer
# ---------------------------------------------------------------------------
class ShardedSafetensorsReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r") as f:
                idx = json.load(f)
            self.weight_map = idx["weight_map"]
            self.shards = sorted(set(self.weight_map.values()))
        else:
            single = "model.safetensors"
            if not os.path.exists(os.path.join(model_dir, single)):
                single = "model-00001-of-00001.safetensors"
            self.shards = [single]
            self.weight_map = {}

        self.headers = {}
        self.data_offsets = {}
        for sh in self.shards:
            path = os.path.join(model_dir, sh)
            with open(path, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen).decode("utf-8"))
            self.headers[sh] = hdr
            self.data_offsets[sh] = 8 + hlen
            if not self.weight_map:
                for k in hdr:
                    if k != "__metadata__":
                        self.weight_map[k] = sh

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def info(self, name: str) -> dict:
        sh = self.weight_map[name]
        return self.headers[sh][name]

    def read_raw(self, name: str) -> bytes:
        sh = self.weight_map[name]
        meta = self.headers[sh][name]
        o0, o1 = meta["data_offsets"]
        path = os.path.join(self.model_dir, sh)
        with open(path, "rb") as f:
            f.seek(self.data_offsets[sh] + o0)
            return f.read(o1 - o0)

    def read_array(self, name: str) -> np.ndarray:
        meta = self.info(name)
        raw = self.read_raw(name)
        dt = meta["dtype"]
        shape = meta["shape"]
        if dt == "U8" or dt == "F8_E4M3":
            return np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        if dt == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape)
        if dt == "BF16":
            return bf16_bytes_to_f32(raw, shape)
        raise ValueError(f"Unsupported dtype {dt} for {name}")


def write_safetensors_shard(path: str, entries: list):
    """Write list of (name, dtype_str, shape_list, raw_bytes) to a safetensors file."""
    header = {}
    cur = 0
    for name, dtype_str, shape, raw in entries:
        n = len(raw)
        header[name] = {
            "dtype": dtype_str,
            "shape": list(shape),
            "data_offsets": [cur, cur + n],
        }
        cur += n
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, raw in entries:
            f.write(raw)
    return cur


def should_quantize_dense_nvfp4(name: str, meta: dict) -> bool:
    if meta["dtype"] != "BF16":
        return False
    shape = meta["shape"]
    if len(shape) != 2:
        return False
    R, K = shape
    if K % 16 != 0:
        return False
    # Keep router gate weights in BF16 for exact routing fidelity (~40 MiB total)
    if name.endswith(".mlp.gate.weight"):
        return False
    if name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        return True
    return R >= 256 and K >= 256


def main():
    ap = argparse.ArgumentParser(
        description="Quantize Qwen4-35B-A3B-NVFP4 to Q3_G32_SYM_FP8 MoE + NVFP4 dense"
    )
    ap.add_argument("--src", required=True, help="Source Qwen4-35B-A3B-NVFP4 directory")
    ap.add_argument("--dst", required=True, help="Output Q3 model directory")
    ap.add_argument("--keep-dense-bf16", action="store_true",
                    help="Keep all dense projections in BF16 (~5.3 GiB dense instead of ~1.47 GiB)")
    ap.add_argument("--quantize-lm-head-nvfp4", action="store_true",
                    help="Quantize lm_head.weight to NVFP4 instead of keeping BF16 (default keeps BF16 -> auto-FP8)")
    ap.add_argument("--quantize-embed-nvfp4", action="store_true",
                    help="Quantize embed_tokens.weight to NVFP4 instead of keeping BF16 (default keeps BF16 -> auto-NVMe)")
    ap.add_argument("--nvfp4-layers", default="",
                    help="Comma-separated layer indices or ranges to keep in native NVFP4 (e.g. '0,39')")
    ap.add_argument("--keep-vision", action="store_true",
                    help="Copy model.visual.* and mtp.* tensors instead of dropping them")
    ap.add_argument("--copy-ple", action="store_true",
                    help="Copy PLE FP8 shards instead of symlinking them")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4),
                    help="Worker threads for parallel Q3/NVFP4 quantization")
    ap.add_argument("--layers-per-shard", type=int, default=8,
                    help="Number of MoE layers per output Q3 safetensors shard")
    args = ap.parse_args()

    keep_bf16_lm_head = not args.quantize_lm_head_nvfp4
    keep_bf16_embed = not args.quantize_embed_nvfp4

    t_start = time.time()
    os.makedirs(args.dst, exist_ok=True)
    reader = ShardedSafetensorsReader(args.src)

    # Copy config, tokenizer, and auxiliary metadata files/subdirectories
    for fn in sorted(os.listdir(args.src)):
        sp = os.path.join(args.src, fn)
        dp = os.path.join(args.dst, fn)
        if os.path.isdir(sp):
            if fn.startswith("."):
                continue
            shutil.copytree(sp, dp, dirs_exist_ok=True)
            continue
        if not os.path.isfile(sp):
            continue
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
            continue
        shutil.copy2(sp, dp)

    # Classify shards & tensors
    ple_shards = []
    out_weight_map = {}
    dense_names = []
    expert_triplets = defaultdict(list)  # layer_idx -> list of (expert_id, proj_name, prefix)
    expert_re = re.compile(
        r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
    )

    for sh in reader.shards:
        keys = [k for k in reader.headers[sh] if k != "__metadata__"]
        if keys and all(".ple_embedding.ngram_embedding.shard_" in k for k in keys):
            ple_shards.append(sh)
            dst_sh = os.path.join(args.dst, sh)
            if os.path.lexists(dst_sh):
                os.unlink(dst_sh)
            if args.copy_ple:
                shutil.copy2(os.path.join(args.src, sh), dst_sh)
            else:
                os.symlink(os.path.abspath(os.path.join(args.src, sh)), dst_sh)
            for k in keys:
                out_weight_map[k] = sh

    ple_shard_set = set(ple_shards)
    for k, sh in reader.weight_map.items():
        if sh in ple_shard_set:
            continue
        if not args.keep_vision and (k.startswith("model.visual.") or k.startswith("mtp.")):
            continue
        if ".mlp.experts." in k:
            m = expert_re.match(k)
            if m:
                layer_idx = int(m.group(1))
                exp_id = int(m.group(2))
                proj = m.group(3)
                expert_triplets[layer_idx].append((exp_id, proj, k[:-len(".weight")]))
            continue
        dense_names.append(k)

    nvfp4_layers = set()
    if args.nvfp4_layers.strip():
        for tok in args.nvfp4_layers.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "-" in tok:
                a, b = tok.split("-", 1)
                nvfp4_layers.update(range(int(a), int(b) + 1))
            else:
                nvfp4_layers.add(int(tok))

    print(f"[quantize_qwen4_q3] Source: {args.src}")
    print(f"[quantize_qwen4_q3] Output: {args.dst}")
    print(f"[quantize_qwen4_q3] PLE shards ({'copied' if args.copy_ple else 'symlinked'}): {len(ple_shards)}")
    print(f"[quantize_qwen4_q3] Dense tensors: {len(dense_names)} (quantize_nvfp4={not args.keep_dense_bf16}, keep_bf16_lm_head={keep_bf16_lm_head}, keep_bf16_embed={keep_bf16_embed})")
    print(f"[quantize_qwen4_q3] MoE layers: {len(expert_triplets)} (nvfp4_layers={sorted(nvfp4_layers)}), workers={args.workers}")

    # 1. Process dense tensors -> model-dense.safetensors
    dense_entries = []
    dense_quant_count = 0
    dense_bytes = 0
    dense_sample_metrics = []

    def process_dense(name: str):
        meta = reader.info(name)
        skip_nvfp4 = (
            args.keep_dense_bf16
            or (keep_bf16_lm_head and name == "lm_head.weight")
            or (keep_bf16_embed and name == "model.language_model.embed_tokens.weight")
        )
        if not skip_nvfp4 and should_quantize_dense_nvfp4(name, meta):
            w_f32 = reader.read_array(name)
            packed, sc_u8, gscale = quantize_nvfp4(w_f32)
            sample = None
            if name in (
                "lm_head.weight",
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
                "model.language_model.layers.3.self_attn.q_proj.weight",
            ):
                rec = dequant_nvfp4(packed, sc_u8, float(gscale))
                sample = (name, *metrics(w_f32, rec))
            return True, [
                (name, "U8", packed.shape, packed.tobytes()),
                (name + "_scale", "F8_E4M3", sc_u8.shape, sc_u8.tobytes()),
                (name + "_scale_2", "F32", [], struct.pack("<f", float(gscale))),
            ], sample
        raw = reader.read_raw(name)
        return False, [(name, meta["dtype"], meta["shape"], raw)], None

    t_dense = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for was_q, items, sample in pool.map(process_dense, sorted(dense_names)):
            if was_q:
                dense_quant_count += 1
            if sample:
                dense_sample_metrics.append(sample)
            for it in items:
                dense_entries.append(it)
                dense_bytes += len(it[3])

    dense_shard_name = "model-dense.safetensors"
    write_safetensors_shard(os.path.join(args.dst, dense_shard_name), dense_entries)
    for it in dense_entries:
        out_weight_map[it[0]] = dense_shard_name
    print(
        f"[quantize_qwen4_q3] Wrote {dense_shard_name}: {dense_bytes / 1024**3:.3f} GiB "
        f"({dense_quant_count} NVFP4 dense matrices) in {time.time() - t_dense:.1f}s"
    )
    for name, cos, rel in dense_sample_metrics:
        print(f"  [dense NVFP4] {name}: cos={cos:.6f} rel_L2={rel:.5f}")
    del dense_entries

    # 2. Process routed MoE experts layer-by-layer -> Q3_G32_SYM_FP8 shards
    sorted_layers = sorted(expert_triplets.keys())
    num_moe_shards = max(1, (len(sorted_layers) + args.layers_per_shard - 1) // args.layers_per_shard)
    total_moe_bytes = 0
    total_experts_done = 0
    sample_q3_metrics = []

    def process_expert_matrix(item):
        layer_idx, exp_id, proj, prefix = item
        if layer_idx in nvfp4_layers:
            return [
                (prefix + ".weight", "U8", reader.info(prefix + ".weight")["shape"], reader.read_raw(prefix + ".weight")),
                (prefix + ".weight_scale", "F8_E4M3", reader.info(prefix + ".weight_scale")["shape"], reader.read_raw(prefix + ".weight_scale")),
                (prefix + ".weight_scale_2", "F32", reader.info(prefix + ".weight_scale_2")["shape"], reader.read_raw(prefix + ".weight_scale_2")),
            ], None
        w_u8 = reader.read_array(prefix + ".weight")
        sc_u8 = reader.read_array(prefix + ".weight_scale")
        gs = float(reader.read_array(prefix + ".weight_scale_2"))
        w_f32 = dequant_nvfp4(w_u8, sc_u8, gs)
        q3_w, q3_sc, q3_gs = quantize_q3_g32_sym_fp8(w_f32)
        sample = None
        if exp_id == 0 and layer_idx in (0, 19, 39):
            rec = dequant_q3_g32_sym_fp8(q3_w, q3_sc, float(q3_gs))
            sample = (f"L{layer_idx}.E{exp_id}.{proj}", *metrics(w_f32, rec))
        return [
            (prefix + ".weight_q3", "U8", q3_w.shape, q3_w.tobytes()),
            (prefix + ".weight_q3_scale", "F8_E4M3", q3_sc.shape, q3_sc.tobytes()),
            (prefix + ".weight_q3_scale_2", "F32", [], struct.pack("<f", float(q3_gs))),
        ], sample

    t_moe = time.time()
    for sh_i in range(num_moe_shards):
        l_start = sh_i * args.layers_per_shard
        l_batch = sorted_layers[l_start : l_start + args.layers_per_shard]
        work_items = []
        for l_idx in l_batch:
            for exp_id, proj, prefix in sorted(expert_triplets[l_idx]):
                work_items.append((l_idx, exp_id, proj, prefix))

        shard_entries = []
        shard_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for items, sample in pool.map(process_expert_matrix, work_items):
                if sample:
                    sample_q3_metrics.append(sample)
                for it in items:
                    shard_entries.append(it)
                    shard_bytes += len(it[3])

        sh_name = f"model-moe-q3-{sh_i + 1:05d}-of-{num_moe_shards:05d}.safetensors"
        write_safetensors_shard(os.path.join(args.dst, sh_name), shard_entries)
        for it in shard_entries:
            out_weight_map[it[0]] = sh_name
        total_moe_bytes += shard_bytes
        total_experts_done += len(work_items) // 3
        print(
            f"[quantize_qwen4_q3] Wrote {sh_name} (layers {l_batch[0]}..{l_batch[-1]}): "
            f"{shard_bytes / 1024**3:.3f} GiB (elapsed {time.time() - t_moe:.1f}s)"
        )
        del shard_entries

    for label, cos, rel in sample_q3_metrics:
        print(f"  [expert Q3_G32] {label}: cos={cos:.6f} rel_L2={rel:.5f}")

    # 3. Write model.safetensors.index.json & warpgrid_quant metadata
    total_size = dense_bytes + total_moe_bytes
    for sh in ple_shards:
        total_size += os.path.getsize(os.path.join(args.src, sh))

    index_obj = {
        "metadata": {
            "total_size": total_size,
            "warpgrid_quant": "qwen4_moe_q3_g32_sym_fp8",
        },
        "weight_map": out_weight_map,
    }
    with open(os.path.join(args.dst, "model.safetensors.index.json"), "w") as f:
        json.dump(index_obj, f, indent=2)

    quant_meta = {
        "format": "qwen4_moe_q3_g32_sym_fp8",
        "moe_quant": {
            "scheme": "Q3_G32_SYM_FP8",
            "bits_per_weight": 3.25,
            "group_size": 32,
            "levels": Q3_LM_LUT.tolist(),
            "scale_dtype": "F8_E4M3",
            "global_scale_dtype": "F32",
            "total_experts": total_experts_done,
            "total_gib": round(total_moe_bytes / 1024**3, 4),
        },
        "dense_quant": {
            "scheme": "BF16" if args.keep_dense_bf16 else "NVFP4_MIXED",
            "keep_bf16_lm_head": keep_bf16_lm_head,
            "keep_bf16_embed": keep_bf16_embed,
            "quantized_matrices": dense_quant_count,
            "total_gib": round(dense_bytes / 1024**3, 4),
        },
        "ple_mode": "nvme_fp8_untouched",
        "resident_weights_gib": round((dense_bytes + total_moe_bytes) / 1024**3, 4),
    }
    with open(os.path.join(args.dst, "warpgrid_quant.json"), "w") as f:
        json.dump(quant_meta, f, indent=2)

    cfg_path = os.path.join(args.dst, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            cfg = json.load(f)
        cfg["warpgrid_quant"] = quant_meta
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)

    print(
        f"[quantize_qwen4_q3] DONE in {time.time() - t_start:.1f}s! "
        f"dense={dense_bytes / 1024**3:.3f} GiB + moe={total_moe_bytes / 1024**3:.3f} GiB "
        f"= {(dense_bytes + total_moe_bytes) / 1024**3:.3f} GiB total weights (+ NVMe PLE)"
    )


if __name__ == "__main__":
    main()
