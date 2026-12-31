#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

inline constexpr uint32_t kMgSlotStateVersion = 1u;
inline constexpr uint32_t kMgSlotFlagKvInt2 = 1u << 0;
inline constexpr uint32_t kMgSlotFlagKvqsa = 1u << 1;

struct MuseGlimmerSlotStateHeader {
    char magic[8] = {'M', 'G', 'S', 'L', 'O', 'T', '0', '1'};
    uint32_t version = kMgSlotStateVersion;
    uint32_t valid_len = 0;
    uint32_t num_layers = 0;
    uint32_t kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t sliding_window = 0;
    uint32_t kvqsa_ratio = 0;
    uint32_t kvqsa_idx_dim = 0;
    uint32_t flags = 0;
};

struct MuseGlimmerSlotStateLayout {
    int num_layers = 0;
    int kv_heads = 0;
    int head_dim = 0;
    int sliding_window = 0;
    int max_seq_len = 0;
    bool kv_int2 = false;
    bool kvqsa_enabled = false;
    int kvqsa_ratio = 0;
    int kvqsa_idx_dim = 0;
    int kvqsa_max_blocks = 0;
    std::vector<bool> layer_is_sliding;
    std::vector<int> layer_kv_cap;
    std::vector<bool> layer_has_kvqsa;
    std::vector<bool> layer_uses_pinforge;
};

struct MuseGlimmerSlotLayerHostView {
    uint16_t* k_bf16 = nullptr;
    uint16_t* v_bf16 = nullptr;
    uint8_t* k_i2 = nullptr;
    uint8_t* v_i2 = nullptr;
    uint16_t* k_sc = nullptr;
    uint16_t* v_sc = nullptr;
    uint16_t* mu_k = nullptr;
    uint16_t* kvqsa_k_tail = nullptr;
    uint16_t* kvqsa_blk_cache = nullptr;
};

inline void mg_slot_swa_window(int sliding_window, int kv_cap, int valid_len,
                               uint32_t& out_start, uint32_t& out_rows) {
    if (valid_len <= 0 || kv_cap <= 0) {
        out_start = 0u;
        out_rows = 0u;
        return;
    }
    if (sliding_window > 0 && valid_len > sliding_window) {
        out_start = static_cast<uint32_t>(valid_len - sliding_window);
    } else {
        out_start = 0u;
    }
    const size_t span = static_cast<size_t>(valid_len) - static_cast<size_t>(out_start);
    out_rows = static_cast<uint32_t>(std::min(span, static_cast<size_t>(kv_cap)));
}

inline void mg_copy_ring_host_out(uint8_t* dst, const uint8_t* base,
                                  size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
    if (count == 0 || row_bytes == 0 || cap == 0) return;
    const size_t r0 = start_pos % cap;
    const size_t first = std::min(count, cap - r0);
    std::memcpy(dst, base + r0 * row_bytes, first * row_bytes);
    if (first < count) {
        std::memcpy(dst + first * row_bytes, base, (count - first) * row_bytes);
    }
}

inline void mg_copy_ring_host_in(uint8_t* base, const uint8_t* src,
                                 size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
    if (count == 0 || row_bytes == 0 || cap == 0) return;
    const size_t r0 = start_pos % cap;
    const size_t first = std::min(count, cap - r0);
    std::memcpy(base + r0 * row_bytes, src, first * row_bytes);
    if (first < count) {
        std::memcpy(base, src + first * row_bytes, (count - first) * row_bytes);
    }
}

inline size_t mg_slot_state_compute_bytes(const MuseGlimmerSlotStateLayout& lay, int valid_len) {
    if (valid_len <= 0 || valid_len > lay.max_seq_len || lay.num_layers <= 0 ||
        lay.kv_heads <= 0 || lay.head_dim <= 0) {
        return 0;
    }
    if ((int)lay.layer_is_sliding.size() != lay.num_layers ||
        (int)lay.layer_kv_cap.size() != lay.num_layers ||
        (int)lay.layer_has_kvqsa.size() != lay.num_layers ||
        (int)lay.layer_uses_pinforge.size() != lay.num_layers) {
        return 0;
    }
    size_t total = sizeof(MuseGlimmerSlotStateHeader);
    const size_t kv_row_bytes = (size_t)lay.kv_heads * (size_t)lay.head_dim * sizeof(uint16_t);
    const size_t i2_row_bytes = (size_t)lay.kv_heads * 32u;
    const size_t sc_row_bytes = (size_t)lay.kv_heads * sizeof(uint16_t);
    const size_t mu_bytes = (size_t)lay.kv_heads * (size_t)lay.head_dim * sizeof(uint16_t);

    for (int l = 0; l < lay.num_layers; ++l) {
        const int cap = lay.layer_kv_cap[(size_t)l];
        if (cap <= 0) return 0;
        const bool is_swa = lay.layer_is_sliding[(size_t)l];
        uint32_t start = 0u, rows = 0u;
        if (is_swa) {
            mg_slot_swa_window(lay.sliding_window, cap, valid_len, start, rows);
        } else {
            if (valid_len > cap) return 0;
            rows = (uint32_t)valid_len;
        }
        if (lay.layer_uses_pinforge[(size_t)l]) {
            total += (size_t)rows * i2_row_bytes * 2u;
            total += (size_t)rows * sc_row_bytes * 2u;
            total += mu_bytes;
        } else {
            total += (size_t)rows * kv_row_bytes * 2u;
            if (lay.kvqsa_enabled && lay.layer_has_kvqsa[(size_t)l]) {
                if (lay.kvqsa_ratio <= 0 || lay.kvqsa_idx_dim <= 0) return 0;
                const size_t n_blks = std::min((size_t)lay.kvqsa_max_blocks, (size_t)(valid_len / lay.kvqsa_ratio));
                total += (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                total += n_blks * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
            }
        }
    }
    return total;
}

inline bool mg_validate_slot_state(const MuseGlimmerSlotStateLayout& lay, int valid_len,
                                   const std::vector<uint8_t>& in) {
    if (in.size() < sizeof(MuseGlimmerSlotStateHeader)) return false;
    MuseGlimmerSlotStateHeader hdr{};
    std::memcpy(&hdr, in.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "MGSLOT01", 8) != 0) return false;
    if (hdr.version != kMgSlotStateVersion) return false;
    if (hdr.valid_len != (uint32_t)valid_len) return false;
    if (hdr.num_layers != (uint32_t)lay.num_layers) return false;
    if (hdr.kv_heads != (uint32_t)lay.kv_heads) return false;
    if (hdr.head_dim != (uint32_t)lay.head_dim) return false;
    if (hdr.sliding_window != (uint32_t)lay.sliding_window) return false;
    const uint32_t expected_flags =
        (lay.kv_int2 ? kMgSlotFlagKvInt2 : 0u) | (lay.kvqsa_enabled ? kMgSlotFlagKvqsa : 0u);
    if (hdr.flags != expected_flags) return false;
    if (lay.kvqsa_enabled) {
        if (hdr.kvqsa_ratio != (uint32_t)lay.kvqsa_ratio ||
            hdr.kvqsa_idx_dim != (uint32_t)lay.kvqsa_idx_dim) {
            return false;
        }
    }
    const size_t expected = mg_slot_state_compute_bytes(lay, valid_len);
    return expected > 0 && in.size() == expected;
}

inline bool mg_export_slot_state_host(const MuseGlimmerSlotStateLayout& lay,
                                      const std::vector<MuseGlimmerSlotLayerHostView>& layers,
                                      int valid_len, std::vector<uint8_t>& out) {
    if ((int)layers.size() != lay.num_layers) return false;
    const size_t total = mg_slot_state_compute_bytes(lay, valid_len);
    if (total == 0) return false;

    MuseGlimmerSlotStateHeader hdr{};
    hdr.valid_len = (uint32_t)valid_len;
    hdr.num_layers = (uint32_t)lay.num_layers;
    hdr.kv_heads = (uint32_t)lay.kv_heads;
    hdr.head_dim = (uint32_t)lay.head_dim;
    hdr.sliding_window = (uint32_t)lay.sliding_window;
    hdr.kvqsa_ratio = lay.kvqsa_enabled ? (uint32_t)lay.kvqsa_ratio : 0u;
    hdr.kvqsa_idx_dim = lay.kvqsa_enabled ? (uint32_t)lay.kvqsa_idx_dim : 0u;
    hdr.flags = (lay.kv_int2 ? kMgSlotFlagKvInt2 : 0u) | (lay.kvqsa_enabled ? kMgSlotFlagKvqsa : 0u);

    out.resize(total);
    size_t off = 0;
    std::memcpy(out.data() + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);

    const size_t kv_row_bytes = (size_t)lay.kv_heads * (size_t)lay.head_dim * sizeof(uint16_t);
    const size_t i2_row_bytes = (size_t)lay.kv_heads * 32u;
    const size_t sc_row_bytes = (size_t)lay.kv_heads * sizeof(uint16_t);
    const size_t mu_bytes = (size_t)lay.kv_heads * (size_t)lay.head_dim * sizeof(uint16_t);

    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& lv = layers[(size_t)l];
        const size_t cap = (size_t)lay.layer_kv_cap[(size_t)l];
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_sliding[(size_t)l]) {
            mg_slot_swa_window(lay.sliding_window, lay.layer_kv_cap[(size_t)l], valid_len, start, rows);
        }
        if (lay.layer_uses_pinforge[(size_t)l]) {
            if (!lv.k_i2 || !lv.v_i2 || !lv.k_sc || !lv.v_sc || !lv.mu_k) return false;
            mg_copy_ring_host_out(out.data() + off, lv.k_i2, start, rows, cap, i2_row_bytes);
            off += (size_t)rows * i2_row_bytes;
            mg_copy_ring_host_out(out.data() + off, lv.v_i2, start, rows, cap, i2_row_bytes);
            off += (size_t)rows * i2_row_bytes;
            mg_copy_ring_host_out(out.data() + off, reinterpret_cast<const uint8_t*>(lv.k_sc), start, rows, cap, sc_row_bytes);
            off += (size_t)rows * sc_row_bytes;
            mg_copy_ring_host_out(out.data() + off, reinterpret_cast<const uint8_t*>(lv.v_sc), start, rows, cap, sc_row_bytes);
            off += (size_t)rows * sc_row_bytes;
            std::memcpy(out.data() + off, lv.mu_k, mu_bytes);
            off += mu_bytes;
        } else {
            if (!lv.k_bf16 || !lv.v_bf16) return false;
            mg_copy_ring_host_out(out.data() + off, reinterpret_cast<const uint8_t*>(lv.k_bf16), start, rows, cap, kv_row_bytes);
            off += (size_t)rows * kv_row_bytes;
            mg_copy_ring_host_out(out.data() + off, reinterpret_cast<const uint8_t*>(lv.v_bf16), start, rows, cap, kv_row_bytes);
            off += (size_t)rows * kv_row_bytes;
            if (lay.kvqsa_enabled && lay.layer_has_kvqsa[(size_t)l]) {
                if (!lv.kvqsa_k_tail || !lv.kvqsa_blk_cache) return false;
                const size_t tb = (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                const size_t n_blks = std::min((size_t)lay.kvqsa_max_blocks, (size_t)(valid_len / lay.kvqsa_ratio));
                const size_t bb = n_blks * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                std::memcpy(out.data() + off, lv.kvqsa_k_tail, tb);
                off += tb;
                if (bb > 0) {
                    std::memcpy(out.data() + off, lv.kvqsa_blk_cache, bb);
                    off += bb;
                }
            }
        }
    }
    return off == total;
}

inline bool mg_import_slot_state_host(const MuseGlimmerSlotStateLayout& lay,
                                      const std::vector<MuseGlimmerSlotLayerHostView>& layers,
                                      int valid_len, const std::vector<uint8_t>& in) {
    if ((int)layers.size() != lay.num_layers) return false;
    if (!mg_validate_slot_state(lay, valid_len, in)) return false;

    size_t off = sizeof(MuseGlimmerSlotStateHeader);
    const size_t kv_row_bytes = (size_t)lay.kv_heads * (size_t)lay.head_dim * sizeof(uint16_t);
    const size_t i2_row_bytes = (size_t)lay.kv_heads * 32u;
    const size_t sc_row_bytes = (size_t)lay.kv_heads * sizeof(uint16_t);
    const size_t mu_bytes = (size_t)lay.kv_heads * (size_t)lay.head_dim * sizeof(uint16_t);

    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& lv = layers[(size_t)l];
        const size_t cap = (size_t)lay.layer_kv_cap[(size_t)l];
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_sliding[(size_t)l]) {
            mg_slot_swa_window(lay.sliding_window, lay.layer_kv_cap[(size_t)l], valid_len, start, rows);
        }
        if (lay.layer_uses_pinforge[(size_t)l]) {
            if (!lv.k_i2 || !lv.v_i2 || !lv.k_sc || !lv.v_sc || !lv.mu_k) return false;
            mg_copy_ring_host_in(lv.k_i2, in.data() + off, start, rows, cap, i2_row_bytes);
            off += (size_t)rows * i2_row_bytes;
            mg_copy_ring_host_in(lv.v_i2, in.data() + off, start, rows, cap, i2_row_bytes);
            off += (size_t)rows * i2_row_bytes;
            mg_copy_ring_host_in(reinterpret_cast<uint8_t*>(lv.k_sc), in.data() + off, start, rows, cap, sc_row_bytes);
            off += (size_t)rows * sc_row_bytes;
            mg_copy_ring_host_in(reinterpret_cast<uint8_t*>(lv.v_sc), in.data() + off, start, rows, cap, sc_row_bytes);
            off += (size_t)rows * sc_row_bytes;
            std::memcpy(lv.mu_k, in.data() + off, mu_bytes);
            off += mu_bytes;
        } else {
            if (!lv.k_bf16 || !lv.v_bf16) return false;
            mg_copy_ring_host_in(reinterpret_cast<uint8_t*>(lv.k_bf16), in.data() + off, start, rows, cap, kv_row_bytes);
            off += (size_t)rows * kv_row_bytes;
            mg_copy_ring_host_in(reinterpret_cast<uint8_t*>(lv.v_bf16), in.data() + off, start, rows, cap, kv_row_bytes);
            off += (size_t)rows * kv_row_bytes;
            if (lay.kvqsa_enabled && lay.layer_has_kvqsa[(size_t)l]) {
                if (!lv.kvqsa_k_tail || !lv.kvqsa_blk_cache) return false;
                const size_t tb = (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                const size_t n_blks = std::min((size_t)lay.kvqsa_max_blocks, (size_t)(valid_len / lay.kvqsa_ratio));
                const size_t bb = n_blks * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                std::memcpy(lv.kvqsa_k_tail, in.data() + off, tb);
                off += tb;
                if (bb > 0) {
                    std::memcpy(lv.kvqsa_blk_cache, in.data() + off, bb);
                    off += bb;
                }
            }
        }
    }
    return off == in.size();
}

}
