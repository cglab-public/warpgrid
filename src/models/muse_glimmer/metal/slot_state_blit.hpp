#pragma once
#import <Metal/Metal.h>
#include "../slot_state_format.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

struct MuseGlimmerSlotLayerMetalView {
    id<MTLBuffer> k_bf16 = nil;
    id<MTLBuffer> v_bf16 = nil;
    size_t kv_slot_offset = 0;

    id<MTLBuffer> k_i2 = nil;
    id<MTLBuffer> v_i2 = nil;
    size_t i2_slot_offset = 0;
    id<MTLBuffer> k_sc = nil;
    id<MTLBuffer> v_sc = nil;
    size_t sc_slot_offset = 0;
    id<MTLBuffer> mu_k = nil;
    size_t mu_slot_offset = 0;

    id<MTLBuffer> kvqsa_k_tail = nil;
    size_t kvqsa_tail_offset = 0;
    id<MTLBuffer> kvqsa_blk_cache = nil;
    size_t kvqsa_blk_offset = 0;
};

struct MuseGlimmerMetalBlitSlice {
    id<MTLBuffer> buf = nil;
    size_t buf_offset = 0;
    size_t stage_offset = 0;
    size_t bytes = 0;
};

inline bool mg_plan_slot_state_metal_slices(const MuseGlimmerSlotStateLayout& lay,
                                            const std::vector<MuseGlimmerSlotLayerMetalView>& layers,
                                            int valid_len,
                                            size_t& out_total_bytes,
                                            size_t& out_payload_bytes,
                                            std::vector<MuseGlimmerMetalBlitSlice>& out_slices) {
    if ((int)layers.size() != lay.num_layers) return false;
    const size_t total = mg_slot_state_compute_bytes(lay, valid_len);
    if (total < sizeof(MuseGlimmerSlotStateHeader)) return false;

    const size_t payload_bytes = total - sizeof(MuseGlimmerSlotStateHeader);
    out_slices.clear();
    out_slices.reserve((size_t)lay.num_layers * 6u);

    size_t stage_off = 0;
    auto add_slice = [&](id<MTLBuffer> buf, size_t buf_offset, size_t bytes) -> bool {
        if (buf == nil) return false;
        const size_t len = (size_t)buf.length;
        if (buf_offset > len || bytes > len - buf_offset) return false;
        if (bytes > 0) {
            out_slices.push_back(MuseGlimmerMetalBlitSlice{buf, buf_offset, stage_off, bytes});
            stage_off += bytes;
        }
        return true;
    };

    auto add_ring = [&](id<MTLBuffer> buf, size_t slot_offset,
                        size_t start_pos, size_t count, size_t cap, size_t row_bytes) -> bool {
        if (buf == nil) return false;
        if (count == 0 || row_bytes == 0 || cap == 0) return true;
        const size_t r0 = start_pos % cap;
        const size_t first = std::min(count, cap - r0);
        if (!add_slice(buf, slot_offset + r0 * row_bytes, first * row_bytes)) return false;
        if (first < count) {
            if (!add_slice(buf, slot_offset, (count - first) * row_bytes)) return false;
        }
        return true;
    };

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
            if (!add_ring(lv.k_i2, lv.i2_slot_offset, start, rows, cap, i2_row_bytes)) return false;
            if (!add_ring(lv.v_i2, lv.i2_slot_offset, start, rows, cap, i2_row_bytes)) return false;
            if (!add_ring(lv.k_sc, lv.sc_slot_offset, start, rows, cap, sc_row_bytes)) return false;
            if (!add_ring(lv.v_sc, lv.sc_slot_offset, start, rows, cap, sc_row_bytes)) return false;
            if (!add_slice(lv.mu_k, lv.mu_slot_offset, mu_bytes)) return false;
        } else {
            if (!add_ring(lv.k_bf16, lv.kv_slot_offset, start, rows, cap, kv_row_bytes)) return false;
            if (!add_ring(lv.v_bf16, lv.kv_slot_offset, start, rows, cap, kv_row_bytes)) return false;
            if (lay.kvqsa_enabled && lay.layer_has_kvqsa[(size_t)l]) {
                const size_t tb = (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                const size_t n_blks = std::min((size_t)lay.kvqsa_max_blocks, (size_t)(valid_len / lay.kvqsa_ratio));
                const size_t bb = n_blks * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                if (!add_slice(lv.kvqsa_k_tail, lv.kvqsa_tail_offset, tb)) return false;
                if (!add_slice(lv.kvqsa_blk_cache, lv.kvqsa_blk_offset, bb)) return false;
            }
        }
    }

    if (stage_off != payload_bytes) return false;
    out_total_bytes = total;
    out_payload_bytes = payload_bytes;
    return true;
}

inline size_t mg_resolve_staging_chunk_bytes(id<MTLDevice> dev, size_t payload_bytes, size_t max_staging_bytes) {
    constexpr size_t kDefaultMaxStagingBytes = 256u * 1024u * 1024u;
    const size_t dev_limit = (size_t)dev.maxBufferLength;
    if (dev_limit == 0) return 0;
    size_t cap = std::min(dev_limit, kDefaultMaxStagingBytes);
    if (max_staging_bytes > 0) cap = std::min(cap, max_staging_bytes);
    return std::min(payload_bytes, cap);
}

inline bool mg_export_slot_state_metal(id<MTLDevice> dev,
                                       id<MTLCommandQueue> queue,
                                       const MuseGlimmerSlotStateLayout& lay,
                                       const std::vector<MuseGlimmerSlotLayerMetalView>& layers,
                                       int valid_len,
                                       std::vector<uint8_t>& out,
                                       size_t max_staging_bytes = 0) {
    if (dev == nil || queue == nil) return false;

    size_t total = 0;
    size_t payload_bytes = 0;
    std::vector<MuseGlimmerMetalBlitSlice> slices;
    if (!mg_plan_slot_state_metal_slices(lay, layers, valid_len, total, payload_bytes, slices)) {
        return false;
    }

    MuseGlimmerSlotStateHeader hdr{};
    hdr.valid_len = (uint32_t)valid_len;
    hdr.num_layers = (uint32_t)lay.num_layers;
    hdr.kv_heads = (uint32_t)lay.kv_heads;
    hdr.head_dim = (uint32_t)lay.head_dim;
    hdr.sliding_window = (uint32_t)lay.sliding_window;
    hdr.kvqsa_ratio = lay.kvqsa_enabled ? (uint32_t)lay.kvqsa_ratio : 0u;
    hdr.kvqsa_idx_dim = lay.kvqsa_enabled ? (uint32_t)lay.kvqsa_idx_dim : 0u;
    hdr.flags = (lay.kv_int2 ? kMgSlotFlagKvInt2 : 0u) | (lay.kvqsa_enabled ? kMgSlotFlagKvqsa : 0u);

    std::vector<uint8_t> tmp(total);
    std::memcpy(tmp.data(), &hdr, sizeof(hdr));
    uint8_t* dst_payload = tmp.data() + sizeof(hdr);

    @autoreleasepool {
        if (payload_bytes > 0) {
            const size_t chunk_cap = mg_resolve_staging_chunk_bytes(dev, payload_bytes, max_staging_bytes);
            if (chunk_cap == 0) return false;
            id<MTLBuffer> staging = [dev newBufferWithLength:chunk_cap options:MTLResourceStorageModeShared];
            if (staging == nil || staging.contents == nil) return false;

            size_t slice_idx = 0;
            size_t slice_pos = 0;
            while (slice_idx < slices.size()) {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (cb == nil) return false;
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                if (bl == nil) return false;

                const size_t chunk_out_start = slices[slice_idx].stage_offset + slice_pos;
                size_t chunk_used = 0;
                while (slice_idx < slices.size() && chunk_used < chunk_cap) {
                    const auto& s = slices[slice_idx];
                    const size_t avail = s.bytes - slice_pos;
                    const size_t take = std::min(avail, chunk_cap - chunk_used);
                    [bl copyFromBuffer:s.buf
                          sourceOffset:s.buf_offset + slice_pos
                              toBuffer:staging
                     destinationOffset:chunk_used
                                  size:take];
                    chunk_used += take;
                    slice_pos += take;
                    if (slice_pos == s.bytes) {
                        ++slice_idx;
                        slice_pos = 0;
                    }
                }
                [bl endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return false;
                std::memcpy(dst_payload + chunk_out_start, staging.contents, chunk_used);
            }
        }
    }
    out.swap(tmp);
    return true;
}

inline bool mg_import_slot_state_metal(id<MTLDevice> dev,
                                       id<MTLCommandQueue> queue,
                                       const MuseGlimmerSlotStateLayout& lay,
                                       const std::vector<MuseGlimmerSlotLayerMetalView>& layers,
                                       int valid_len,
                                       const std::vector<uint8_t>& in,
                                       size_t max_staging_bytes = 0) {
    if (dev == nil || queue == nil) return false;
    if (!mg_validate_slot_state(lay, valid_len, in)) return false;

    size_t total = 0;
    size_t payload_bytes = 0;
    std::vector<MuseGlimmerMetalBlitSlice> slices;
    if (!mg_plan_slot_state_metal_slices(lay, layers, valid_len, total, payload_bytes, slices)) {
        return false;
    }
    if (in.size() != total) return false;

    const uint8_t* src_payload = in.data() + sizeof(MuseGlimmerSlotStateHeader);

    @autoreleasepool {
        if (payload_bytes > 0) {
            const size_t chunk_cap = mg_resolve_staging_chunk_bytes(dev, payload_bytes, max_staging_bytes);
            if (chunk_cap == 0) return false;
            id<MTLBuffer> staging = [dev newBufferWithLength:chunk_cap options:MTLResourceStorageModeShared];
            if (staging == nil || staging.contents == nil) return false;

            size_t slice_idx = 0;
            size_t slice_pos = 0;
            while (slice_idx < slices.size()) {
                const size_t chunk_in_start = slices[slice_idx].stage_offset + slice_pos;
                const size_t chunk_bytes = std::min(chunk_cap, payload_bytes - chunk_in_start);
                std::memcpy(staging.contents, src_payload + chunk_in_start, chunk_bytes);

                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (cb == nil) return false;
                id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
                if (bl == nil) return false;

                size_t chunk_used = 0;
                while (slice_idx < slices.size() && chunk_used < chunk_bytes) {
                    const auto& s = slices[slice_idx];
                    const size_t avail = s.bytes - slice_pos;
                    const size_t take = std::min(avail, chunk_bytes - chunk_used);
                    [bl copyFromBuffer:staging
                          sourceOffset:chunk_used
                              toBuffer:s.buf
                     destinationOffset:s.buf_offset + slice_pos
                                  size:take];
                    chunk_used += take;
                    slice_pos += take;
                    if (slice_pos == s.bytes) {
                        ++slice_idx;
                        slice_pos = 0;
                    }
                }
                [bl endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) return false;
            }
        }
    }
    return true;
}

}
