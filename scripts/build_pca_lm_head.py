#!/usr/bin/env python3
"""Build a truncated rank-r PCA/SVD draft lm_head (u_proj [H, r], v_proj [V, r])."""

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np


def _read_safetensors_header(path: Path) -> Tuple[dict, int]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return hdr, 8 + hdr_len


def _locate_lm_head(model_path: Path, tensor_name: str) -> Tuple[Path, str, dict, int]:
    candidates = [tensor_name] if tensor_name else ["output.weight", "lm_head.weight", "model.lm_head.weight"]
    if model_path.is_file():
        hdr, data_off = _read_safetensors_header(model_path)
        for name in candidates:
            if name in hdr:
                return model_path, name, hdr[name], data_off
        raise KeyError(f"None of {candidates} found in {model_path}")

    for idx_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        idx_file = model_path / idx_name
        if idx_file.is_file():
            wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
            for name in candidates:
                if name in wmap:
                    shard = model_path / wmap[name]
                    hdr, data_off = _read_safetensors_header(shard)
                    return shard, name, hdr[name], data_off

    for sf in sorted(model_path.glob("*.safetensors")):
        hdr, data_off = _read_safetensors_header(sf)
        for name in candidates:
            if name in hdr:
                return sf, name, hdr[name], data_off
    raise FileNotFoundError(f"Could not find lm_head tensor ({candidates}) in {model_path}")


def _decode_chunk_f32(raw: bytes, dtype: str, rows: int, cols: int) -> np.ndarray:
    if dtype == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32)
    if dtype == "F16":
        return np.frombuffer(raw, dtype=np.float16).reshape(rows, cols).astype(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(rows, cols).copy()
    raise ValueError(f"Unsupported lm_head dtype: {dtype}")


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding = ((u32 >> 16) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((u32 + rounding) >> 16).astype(np.uint16)


def _write_safetensors(out_path: Path, u_arr: np.ndarray, v_arr: np.ndarray, dtype_tag: str, meta: dict) -> None:
    u_bytes = np.ascontiguousarray(u_arr).tobytes()
    v_bytes = np.ascontiguousarray(v_arr).tobytes()
    header = {
        "__metadata__": {k: str(v) for k, v in meta.items()},
        "u_proj": {"dtype": dtype_tag, "shape": list(u_arr.shape), "data_offsets": [0, len(u_bytes)]},
        "v_proj": {
            "dtype": dtype_tag,
            "shape": list(v_arr.shape),
            "data_offsets": [len(u_bytes), len(u_bytes) + len(v_bytes)],
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(u_bytes)
        f.write(v_bytes)


def _write_wgpca_binary(out_path: Path, u_arr: np.ndarray, v_arr: np.ndarray, dtype_tag: str) -> None:
    h, r = u_arr.shape
    v, _ = v_arr.shape
    dtype_id = 0 if dtype_tag == "BF16" else 1
    with open(out_path, "wb") as f:
        f.write(b"WGPCA001")
        f.write(struct.pack("<5I", 1, h, v, r, dtype_id))
        f.write(np.ascontiguousarray(u_arr).tobytes())
        f.write(np.ascontiguousarray(v_arr).tobytes())


def build_pca_lm_head(
    model_path: Path,
    out_path: Path,
    rank: int,
    dtype_tag: str,
    fmt: str,
    tensor_name: str,
    chunk_rows: int,
) -> None:
    t0 = time.monotonic()
    shard, name, info, data_off = _locate_lm_head(model_path, tensor_name)
    src_dtype = info["dtype"]
    shape = info["shape"]
    if len(shape) != 2:
        raise ValueError(f"Expected 2D lm_head tensor, got shape {shape}")
    V, H = int(shape[0]), int(shape[1])
    if rank <= 0 or rank > H:
        raise ValueError(f"Invalid rank {rank} for hidden_size={H}")
    elem_bytes = 4 if src_dtype == "F32" else 2
    t_off = data_off + int(info["data_offsets"][0])

    print(f"[pca] Reading {name} [{V}, {H}] ({src_dtype}) from {shard}", file=sys.stderr)
    gram = np.zeros((H, H), dtype=np.float64)
    with open(shard, "rb") as f:
        f.seek(t_off)
        for r0 in range(0, V, chunk_rows):
            n = min(chunk_rows, V - r0)
            raw = f.read(n * H * elem_bytes)
            chunk = _decode_chunk_f32(raw, src_dtype, n, H)
            gram += chunk.T @ chunk

    eigvals, eigvecs = np.linalg.eigh(gram)
    total_energy = float(np.sum(np.maximum(eigvals, 0.0)))
    top_vals = np.maximum(eigvals[-rank:][::-1], 0.0)
    u_f32 = np.ascontiguousarray(eigvecs[:, -rank:][:, ::-1], dtype=np.float32)
    explained = (float(np.sum(top_vals)) / total_energy) if total_energy > 0.0 else 1.0

    v_f32 = np.empty((V, rank), dtype=np.float32)
    with open(shard, "rb") as f:
        f.seek(t_off)
        for r0 in range(0, V, chunk_rows):
            n = min(chunk_rows, V - r0)
            raw = f.read(n * H * elem_bytes)
            chunk = _decode_chunk_f32(raw, src_dtype, n, H)
            v_f32[r0 : r0 + n] = chunk @ u_f32

    if dtype_tag == "BF16":
        u_out = _f32_to_bf16_u16(u_f32)
        v_out = _f32_to_bf16_u16(v_f32)
    else:
        u_out = np.ascontiguousarray(u_f32, dtype=np.float16)
        v_out = np.ascontiguousarray(v_f32, dtype=np.float16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "binary":
        _write_wgpca_binary(out_path, u_out, v_out, dtype_tag)
    else:
        meta = {
            "source_tensor": name,
            "hidden_size": H,
            "vocab_size": V,
            "rank": rank,
            "variance_explained": f"{explained:.6f}",
        }
        _write_safetensors(out_path, u_out, v_out, dtype_tag, meta)

    dt = time.monotonic() - t0
    sz_mib = os.path.getsize(out_path) / (1024.0 * 1024.0)
    print(
        f"[pca] Wrote {out_path} ({sz_mib:.2f} MiB, rank={rank}, dtype={dtype_tag}, "
        f"variance_explained={100.0 * explained:.2f}%, elapsed={dt:.1f}s)",
        file=sys.stderr,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Build rank-r PCA draft lm_head for WarpGrid.")
    ap.add_argument("--model", required=True, type=Path, help="Checkpoint directory or .safetensors file")
    ap.add_argument("--output", required=True, type=Path, help="Output path (.safetensors or .wgpca)")
    ap.add_argument("--rank", type=int, default=256, help="SVD/PCA truncation rank (default: 256)")
    ap.add_argument("--dtype", choices=("BF16", "F16"), default="BF16", help="Output tensor dtype (default: BF16)")
    ap.add_argument("--format", choices=("safetensors", "binary"), default="safetensors", help="Output format")
    ap.add_argument("--tensor-name", default="", help="Override lm_head tensor name")
    ap.add_argument("--chunk-rows", type=int, default=16384, help="Rows per chunk during Gram/projection")
    args = ap.parse_args()
    build_pca_lm_head(args.model, args.output, args.rank, args.dtype, args.format, args.tensor_name, args.chunk_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
