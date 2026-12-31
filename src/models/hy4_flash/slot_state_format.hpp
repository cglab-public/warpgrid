#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

inline constexpr uint32_t kHy4SlotStateVersion = 1u;

struct Hy4SlotStateHeader {
    char magic[8] = {'H', 'Y', 'S', 'L', 'O', 'T', '0', '1'};
    uint32_t version = kHy4SlotStateVersion;
    uint32_t valid_len = 0;
    uint32_t num_layers = 0;
    uint32_t kv_stride = 0;
    uint32_t sliding_window = 0;
    uint32_t idx_dim = 0;
    uint32_t idx_compress_ratio = 0;
    uint32_t idx_token_cap = 0;
    uint64_t fp8_layer_mask = 0;
};

struct Hy4SlotStateLayout {
    int num_layers = 0;
    int kv_stride = 0;
    int sliding_window = 0;
    int max_seq_len = 0;
    int idx_dim = 0;
    int idx_compress_ratio = 4;
    int idx_token_cap = 0;
    int idx_pool_cap = 0;
    std::vector<bool> layer_is_swa;
    std::vector<bool> layer_is_fp8;
    std::vector<int> layer_kv_cap;
};

struct Hy4SlotLayerHostView {
    uint16_t* kv_bf16 = nullptr;
    uint8_t* kv_fp8 = nullptr;
    float* kv_scale = nullptr;
    uint16_t* idx_token_k = nullptr;
    uint16_t* idx_pool_k = nullptr;
};

inline void hy4_slot_window(int window_size, int cap, int valid_len,
                            uint32_t& out_start, uint32_t& out_rows) {
    if (valid_len <= 0 || cap <= 0) {
        out_start = 0u;
        out_rows = 0u;
        return;
    }
    if (window_size > 0 && valid_len > window_size) {
        out_start = static_cast<uint32_t>(valid_len - window_size);
    } else {
        out_start = 0u;
    }
    const size_t span = static_cast<size_t>(valid_len) - static_cast<size_t>(out_start);
    out_rows = static_cast<uint32_t>(std::min(span, static_cast<size_t>(cap)));
}

inline uint64_t hy4_fp8_layer_mask(const Hy4SlotStateLayout& lay) {
    uint64_t mask = 0ull;
    const int n = std::min(lay.num_layers, 64);
    for (int l = 0; l < n; ++l) {
        if (l < (int)lay.layer_is_fp8.size() && lay.layer_is_fp8[(size_t)l]) {
            mask |= (1ull << (unsigned)l);
        }
    }
    return mask;
}

inline void hy4_copy_ring_host_out(uint8_t* dst, const uint8_t* base,
                                   size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
    if (count == 0 || row_bytes == 0 || cap == 0) return;
    const size_t r0 = start_pos % cap;
    const size_t first = std::min(count, cap - r0);
    std::memcpy(dst, base + r0 * row_bytes, first * row_bytes);
    if (first < count) {
        std::memcpy(dst + first * row_bytes, base, (count - first) * row_bytes);
    }
}

inline void hy4_copy_ring_host_in(uint8_t* base, const uint8_t* src,
                                  size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
    if (count == 0 || row_bytes == 0 || cap == 0) return;
    const size_t r0 = start_pos % cap;
    const size_t first = std::min(count, cap - r0);
    std::memcpy(base + r0 * row_bytes, src, first * row_bytes);
    if (first < count) {
        std::memcpy(base, src + first * row_bytes, (count - first) * row_bytes);
    }
}

inline size_t hy4_slot_state_compute_bytes(const Hy4SlotStateLayout& lay, int valid_len) {
    if (valid_len <= 0 || valid_len > lay.max_seq_len || lay.num_layers <= 0 ||
        lay.kv_stride <= 0 || lay.idx_dim <= 0 || lay.idx_compress_ratio <= 0) {
        return 0;
    }
    if ((int)lay.layer_is_swa.size() != lay.num_layers ||
        (int)lay.layer_is_fp8.size() != lay.num_layers ||
        (int)lay.layer_kv_cap.size() != lay.num_layers) {
        return 0;
    }
    size_t total = sizeof(Hy4SlotStateHeader) + (size_t)valid_len * sizeof(int32_t);
    const size_t bf16_row = (size_t)lay.kv_stride * sizeof(uint16_t);
    const size_t fp8_row = (size_t)lay.kv_stride * sizeof(uint8_t);
    const size_t sc_row = 2u * sizeof(float);
    const size_t idx_row = (size_t)lay.idx_dim * sizeof(uint16_t);
    const size_t tok_rows = (lay.idx_token_cap > 0) ? (size_t)std::min(valid_len, lay.idx_token_cap) : 0u;
    const size_t n_pools = std::min((size_t)lay.idx_pool_cap, (size_t)(valid_len / lay.idx_compress_ratio));

    for (int l = 0; l < lay.num_layers; ++l) {
        const int cap = lay.layer_kv_cap[(size_t)l];
        if (cap <= 0) return 0;
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_swa[(size_t)l]) {
            hy4_slot_window(lay.sliding_window, cap, valid_len, start, rows);
        } else if (valid_len > cap) {
            return 0;
        }
        if (lay.layer_is_fp8[(size_t)l]) {
            total += (size_t)rows * (fp8_row + sc_row);
        } else {
            total += (size_t)rows * bf16_row;
        }
        if (!lay.layer_is_swa[(size_t)l]) {
            total += tok_rows * idx_row;
            total += n_pools * idx_row;
        }
    }
    return total;
}

inline bool hy4_validate_slot_state(const Hy4SlotStateLayout& lay, int valid_len,
                                    const std::vector<uint8_t>& in) {
    if (in.size() < sizeof(Hy4SlotStateHeader)) return false;
    Hy4SlotStateHeader hdr{};
    std::memcpy(&hdr, in.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "HYSLOT01", 8) != 0) return false;
    if (hdr.version != kHy4SlotStateVersion) return false;
    if (hdr.valid_len != (uint32_t)valid_len) return false;
    if (hdr.num_layers != (uint32_t)lay.num_layers) return false;
    if (hdr.kv_stride != (uint32_t)lay.kv_stride) return false;
    if (hdr.sliding_window != (uint32_t)lay.sliding_window) return false;
    if (hdr.idx_dim != (uint32_t)lay.idx_dim) return false;
    if (hdr.idx_compress_ratio != (uint32_t)lay.idx_compress_ratio) return false;
    if (hdr.idx_token_cap != (uint32_t)lay.idx_token_cap) return false;
    if (hdr.fp8_layer_mask != hy4_fp8_layer_mask(lay)) return false;
    const size_t expected = hy4_slot_state_compute_bytes(lay, valid_len);
    return expected > 0 && in.size() == expected;
}

inline bool hy4_export_slot_state_host(const Hy4SlotStateLayout& lay,
                                       const std::vector<Hy4SlotLayerHostView>& layers,
                                       const std::vector<int32_t>& token_history,
                                       int valid_len, std::vector<uint8_t>& out) {
    if ((int)layers.size() != lay.num_layers) return false;
    const size_t total = hy4_slot_state_compute_bytes(lay, valid_len);
    if (total == 0) return false;

    Hy4SlotStateHeader hdr{};
    hdr.valid_len = (uint32_t)valid_len;
    hdr.num_layers = (uint32_t)lay.num_layers;
    hdr.kv_stride = (uint32_t)lay.kv_stride;
    hdr.sliding_window = (uint32_t)lay.sliding_window;
    hdr.idx_dim = (uint32_t)lay.idx_dim;
    hdr.idx_compress_ratio = (uint32_t)lay.idx_compress_ratio;
    hdr.idx_token_cap = (uint32_t)lay.idx_token_cap;
    hdr.fp8_layer_mask = hy4_fp8_layer_mask(lay);

    out.resize(total);
    size_t off = 0;
    std::memcpy(out.data() + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);

    const size_t copy_toks = std::min(token_history.size(), (size_t)valid_len);
    if (copy_toks > 0) {
        std::memcpy(out.data() + off, token_history.data(), copy_toks * sizeof(int32_t));
    }
    if (copy_toks < (size_t)valid_len) {
        std::memset(out.data() + off + copy_toks * sizeof(int32_t), 0,
                    ((size_t)valid_len - copy_toks) * sizeof(int32_t));
    }
    off += (size_t)valid_len * sizeof(int32_t);

    const size_t bf16_row = (size_t)lay.kv_stride * sizeof(uint16_t);
    const size_t fp8_row = (size_t)lay.kv_stride * sizeof(uint8_t);
    const size_t sc_row = 2u * sizeof(float);
    const size_t idx_row = (size_t)lay.idx_dim * sizeof(uint16_t);
    const size_t tok_rows = (lay.idx_token_cap > 0) ? (size_t)std::min(valid_len, lay.idx_token_cap) : 0u;
    const size_t tok_start = (size_t)valid_len - tok_rows;
    const size_t n_pools = std::min((size_t)lay.idx_pool_cap, (size_t)(valid_len / lay.idx_compress_ratio));

    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& lv = layers[(size_t)l];
        const size_t cap = (size_t)lay.layer_kv_cap[(size_t)l];
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_swa[(size_t)l]) {
            hy4_slot_window(lay.sliding_window, lay.layer_kv_cap[(size_t)l], valid_len, start, rows);
        }
        if (lay.layer_is_fp8[(size_t)l]) {
            if (!lv.kv_fp8 || !lv.kv_scale) return false;
            hy4_copy_ring_host_out(out.data() + off, lv.kv_fp8, start, rows, cap, fp8_row);
            off += (size_t)rows * fp8_row;
            hy4_copy_ring_host_out(out.data() + off, reinterpret_cast<const uint8_t*>(lv.kv_scale), start, rows, cap, sc_row);
            off += (size_t)rows * sc_row;
        } else {
            if (!lv.kv_bf16) return false;
            hy4_copy_ring_host_out(out.data() + off, reinterpret_cast<const uint8_t*>(lv.kv_bf16), start, rows, cap, bf16_row);
            off += (size_t)rows * bf16_row;
        }
        if (!lay.layer_is_swa[(size_t)l]) {
            if (tok_rows > 0) {
                if (!lv.idx_token_k) return false;
                hy4_copy_ring_host_out(out.data() + off, reinterpret_cast<const uint8_t*>(lv.idx_token_k),
                                       tok_start, tok_rows, (size_t)lay.idx_token_cap, idx_row);
                off += tok_rows * idx_row;
            }
            if (n_pools > 0) {
                if (!lv.idx_pool_k) return false;
                std::memcpy(out.data() + off, lv.idx_pool_k, n_pools * idx_row);
                off += n_pools * idx_row;
            }
        }
    }
    return off == total;
}

inline bool hy4_import_slot_state_host(const Hy4SlotStateLayout& lay,
                                       const std::vector<Hy4SlotLayerHostView>& layers,
                                       std::vector<int32_t>& token_history,
                                       int valid_len, const std::vector<uint8_t>& in) {
    if ((int)layers.size() != lay.num_layers) return false;
    if (!hy4_validate_slot_state(lay, valid_len, in)) return false;

    size_t off = sizeof(Hy4SlotStateHeader);
    token_history.resize((size_t)valid_len);
    std::memcpy(token_history.data(), in.data() + off, (size_t)valid_len * sizeof(int32_t));
    off += (size_t)valid_len * sizeof(int32_t);

    const size_t bf16_row = (size_t)lay.kv_stride * sizeof(uint16_t);
    const size_t fp8_row = (size_t)lay.kv_stride * sizeof(uint8_t);
    const size_t sc_row = 2u * sizeof(float);
    const size_t idx_row = (size_t)lay.idx_dim * sizeof(uint16_t);
    const size_t tok_rows = (lay.idx_token_cap > 0) ? (size_t)std::min(valid_len, lay.idx_token_cap) : 0u;
    const size_t tok_start = (size_t)valid_len - tok_rows;
    const size_t n_pools = std::min((size_t)lay.idx_pool_cap, (size_t)(valid_len / lay.idx_compress_ratio));

    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& lv = layers[(size_t)l];
        const size_t cap = (size_t)lay.layer_kv_cap[(size_t)l];
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_swa[(size_t)l]) {
            hy4_slot_window(lay.sliding_window, lay.layer_kv_cap[(size_t)l], valid_len, start, rows);
        }
        if (lay.layer_is_fp8[(size_t)l]) {
            if (!lv.kv_fp8 || !lv.kv_scale) return false;
            hy4_copy_ring_host_in(lv.kv_fp8, in.data() + off, start, rows, cap, fp8_row);
            off += (size_t)rows * fp8_row;
            hy4_copy_ring_host_in(reinterpret_cast<uint8_t*>(lv.kv_scale), in.data() + off, start, rows, cap, sc_row);
            off += (size_t)rows * sc_row;
        } else {
            if (!lv.kv_bf16) return false;
            hy4_copy_ring_host_in(reinterpret_cast<uint8_t*>(lv.kv_bf16), in.data() + off, start, rows, cap, bf16_row);
            off += (size_t)rows * bf16_row;
        }
        if (!lay.layer_is_swa[(size_t)l]) {
            if (tok_rows > 0) {
                if (!lv.idx_token_k) return false;
                hy4_copy_ring_host_in(reinterpret_cast<uint8_t*>(lv.idx_token_k), in.data() + off,
                                      tok_start, tok_rows, (size_t)lay.idx_token_cap, idx_row);
                off += tok_rows * idx_row;
            }
            if (n_pools > 0) {
                if (!lv.idx_pool_k) return false;
                std::memcpy(lv.idx_pool_k, in.data() + off, n_pools * idx_row);
                off += n_pools * idx_row;
            }
        }
    }
    return off == in.size();
}

}
