#pragma once
#include "ssd_prefix_cache.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

inline constexpr uint32_t kNcSsdMtpFlag = 1u << 8;

struct NemoChonkSsdLayout {
    int num_dsa_indexers = 0;
    int num_dsa_blocks = 0;
    int num_gdp_blocks = 0;
    bool has_mtp = false;
    int max_seq_len = 0;
    int dim = 0;
    size_t blk_idx_bytes = 0;
    size_t blk_kv_bytes = 0;
    size_t gdp_q_conv_bytes = 0;
    size_t gdp_k_conv_bytes = 0;
    size_t gdp_v_conv_bytes = 0;
    size_t gdp_ssm_bytes = 0;

    uint32_t expected_flags() const {
        return kSsdKvFlagNemoChonk | (has_mtp ? kNcSsdMtpFlag : 0u);
    }

    size_t expected_global_bytes(int num_blocks) const {
        if (num_blocks <= 0 || num_dsa_indexers < 0 || num_dsa_blocks <= 0 ||
            blk_idx_bytes == 0 || blk_kv_bytes == 0) {
            return 0;
        }
        size_t per_block = (size_t)num_dsa_indexers * blk_idx_bytes +
                           (size_t)num_dsa_blocks * blk_kv_bytes;
        if (has_mtp) {
            per_block += blk_idx_bytes + blk_kv_bytes;
        }
        return (size_t)num_blocks * per_block;
    }

    size_t expected_local_bytes() const {
        if (num_gdp_blocks < 0 || dim <= 0) return 0;
        const size_t one_gdp = gdp_q_conv_bytes + gdp_k_conv_bytes + gdp_v_conv_bytes + gdp_ssm_bytes;
        size_t total = sizeof(int32_t) + sizeof(uint8_t) + (size_t)num_gdp_blocks * one_gdp;
        if (has_mtp) {
            total += (size_t)dim * 2u;
        }
        return total;
    }
};

struct NemoChonkHostPoolView {
    std::vector<uint8_t*> kv_dsa_idx;
    std::vector<uint8_t*> kv_dsa_kv;
    uint8_t* kv_mtp_idx = nullptr;
    uint8_t* kv_mtp_kv = nullptr;
    std::vector<uint8_t*> snap_gdp_q_conv;
    std::vector<uint8_t*> snap_gdp_k_conv;
    std::vector<uint8_t*> snap_gdp_v_conv;
    std::vector<uint8_t*> snap_gdp_ssm;
    uint8_t* snap_mtp_last_hidden = nullptr;
    int snap_pos = 0;
    bool snap_mtp_valid = false;
};

inline bool nemochonk_validate_ssd_payload(const NemoChonkSsdLayout& lay,
                                           const SsdKvPayload& payload,
                                           int& out_num_blocks) {
    out_num_blocks = 0;
    const auto& h = payload.hdr;
    if (h.kv_block_size != (uint32_t)kKvBlockSize) return false;
    if (h.flags != lay.expected_flags()) return false;
    if (h.num_blocks == 0u) return false;
    const int nb = static_cast<int>(h.num_blocks);
    if (nb * kKvBlockSize > lay.max_seq_len) return false;
    if (h.num_global_visits != (uint32_t)lay.num_dsa_blocks) return false;
    if (h.num_local_visits != (uint32_t)lay.num_gdp_blocks) return false;
    if (h.kv_dim != (uint32_t)lay.num_dsa_indexers) return false;
    if (h.hidden_size != (uint32_t)lay.dim) return false;
    if (payload.tokens.size() != (size_t)nb * (size_t)kKvBlockSize) return false;
    const size_t g_bytes = lay.expected_global_bytes(nb);
    const size_t l_bytes = lay.expected_local_bytes();
    if (g_bytes == 0 || l_bytes == 0) return false;
    if (payload.global_kv_raw.size() != g_bytes || payload.local_snap_raw.size() != l_bytes) return false;
    int32_t sn_pos = 0;
    std::memcpy(&sn_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (sn_pos != nb * kKvBlockSize) return false;
    out_num_blocks = nb;
    return true;
}

inline bool nemochonk_pack_ssd_payload_from_host(const NemoChonkSsdLayout& lay,
                                                 const NemoChonkHostPoolView& view,
                                                 const std::vector<int64_t>& tokens,
                                                 int num_blocks, int num_kv_blocks,
                                                 const std::vector<int32_t>& phys_blocks,
                                                 SsdKvPayload& out_payload) {
    if (num_blocks <= 0 || num_kv_blocks <= 0) return false;
    if ((int)phys_blocks.size() < num_blocks) return false;
    if ((int)tokens.size() < num_blocks * kKvBlockSize) return false;
    if (view.snap_pos != num_blocks * kKvBlockSize) return false;
    if ((int)view.kv_dsa_idx.size() != lay.num_dsa_indexers ||
        (int)view.kv_dsa_kv.size() != lay.num_dsa_blocks ||
        (int)view.snap_gdp_q_conv.size() != lay.num_gdp_blocks ||
        (int)view.snap_gdp_k_conv.size() != lay.num_gdp_blocks ||
        (int)view.snap_gdp_v_conv.size() != lay.num_gdp_blocks ||
        (int)view.snap_gdp_ssm.size() != lay.num_gdp_blocks) {
        return false;
    }
    if (lay.has_mtp && (!view.kv_mtp_idx || !view.kv_mtp_kv || !view.snap_mtp_last_hidden)) {
        return false;
    }
    const size_t g_bytes = lay.expected_global_bytes(num_blocks);
    const size_t l_bytes = lay.expected_local_bytes();
    if (g_bytes == 0 || l_bytes == 0) return false;

    out_payload.hdr = SsdKvEntryHeader{};
    out_payload.hdr.num_blocks = (uint32_t)num_blocks;
    out_payload.hdr.num_global_visits = (uint32_t)lay.num_dsa_blocks;
    out_payload.hdr.num_local_visits = (uint32_t)lay.num_gdp_blocks;
    out_payload.hdr.kv_dim = (uint32_t)lay.num_dsa_indexers;
    out_payload.hdr.hidden_size = (uint32_t)lay.dim;
    out_payload.hdr.flags = lay.expected_flags();
    out_payload.tokens.assign(tokens.begin(), tokens.begin() + (size_t)num_blocks * (size_t)kKvBlockSize);

    out_payload.global_kv_raw.resize(g_bytes);
    size_t g_off = 0;
    for (int b = 0; b < num_blocks; ++b) {
        const int32_t pb = phys_blocks[(size_t)b];
        if (pb < 0 || pb >= num_kv_blocks) return false;
        const size_t phys = (size_t)pb;
        for (int ix = 0; ix < lay.num_dsa_indexers; ++ix) {
            if (!view.kv_dsa_idx[(size_t)ix]) return false;
            std::memcpy(out_payload.global_kv_raw.data() + g_off,
                        view.kv_dsa_idx[(size_t)ix] + phys * lay.blk_idx_bytes, lay.blk_idx_bytes);
            g_off += lay.blk_idx_bytes;
        }
        for (int d = 0; d < lay.num_dsa_blocks; ++d) {
            if (!view.kv_dsa_kv[(size_t)d]) return false;
            std::memcpy(out_payload.global_kv_raw.data() + g_off,
                        view.kv_dsa_kv[(size_t)d] + phys * lay.blk_kv_bytes, lay.blk_kv_bytes);
            g_off += lay.blk_kv_bytes;
        }
        if (lay.has_mtp) {
            std::memcpy(out_payload.global_kv_raw.data() + g_off,
                        view.kv_mtp_idx + phys * lay.blk_idx_bytes, lay.blk_idx_bytes);
            g_off += lay.blk_idx_bytes;
            std::memcpy(out_payload.global_kv_raw.data() + g_off,
                        view.kv_mtp_kv + phys * lay.blk_kv_bytes, lay.blk_kv_bytes);
            g_off += lay.blk_kv_bytes;
        }
    }

    out_payload.local_snap_raw.resize(l_bytes);
    size_t l_off = 0;
    const int32_t sn_pos = view.snap_pos;
    const uint8_t mtp_v = view.snap_mtp_valid ? 1u : 0u;
    std::memcpy(out_payload.local_snap_raw.data() + l_off, &sn_pos, sizeof(int32_t));
    l_off += sizeof(int32_t);
    out_payload.local_snap_raw[l_off++] = mtp_v;
    for (int g = 0; g < lay.num_gdp_blocks; ++g) {
        if ((lay.gdp_q_conv_bytes > 0 && !view.snap_gdp_q_conv[(size_t)g]) ||
            (lay.gdp_k_conv_bytes > 0 && !view.snap_gdp_k_conv[(size_t)g]) ||
            (lay.gdp_v_conv_bytes > 0 && !view.snap_gdp_v_conv[(size_t)g]) ||
            (lay.gdp_ssm_bytes > 0 && !view.snap_gdp_ssm[(size_t)g])) {
            return false;
        }
        if (lay.gdp_q_conv_bytes > 0) {
            std::memcpy(out_payload.local_snap_raw.data() + l_off, view.snap_gdp_q_conv[(size_t)g], lay.gdp_q_conv_bytes);
            l_off += lay.gdp_q_conv_bytes;
        }
        if (lay.gdp_k_conv_bytes > 0) {
            std::memcpy(out_payload.local_snap_raw.data() + l_off, view.snap_gdp_k_conv[(size_t)g], lay.gdp_k_conv_bytes);
            l_off += lay.gdp_k_conv_bytes;
        }
        if (lay.gdp_v_conv_bytes > 0) {
            std::memcpy(out_payload.local_snap_raw.data() + l_off, view.snap_gdp_v_conv[(size_t)g], lay.gdp_v_conv_bytes);
            l_off += lay.gdp_v_conv_bytes;
        }
        if (lay.gdp_ssm_bytes > 0) {
            std::memcpy(out_payload.local_snap_raw.data() + l_off, view.snap_gdp_ssm[(size_t)g], lay.gdp_ssm_bytes);
            l_off += lay.gdp_ssm_bytes;
        }
    }
    if (lay.has_mtp) {
        std::memcpy(out_payload.local_snap_raw.data() + l_off, view.snap_mtp_last_hidden, (size_t)lay.dim * 2u);
        l_off += (size_t)lay.dim * 2u;
    }
    return g_off == g_bytes && l_off == l_bytes;
}

inline bool nemochonk_unpack_ssd_payload_to_host(const NemoChonkSsdLayout& lay,
                                                 const SsdKvPayload& payload,
                                                 const std::vector<int32_t>& phys_blocks,
                                                 int num_kv_blocks,
                                                 NemoChonkHostPoolView& view) {
    int num_blocks = 0;
    if (!nemochonk_validate_ssd_payload(lay, payload, num_blocks)) return false;
    if ((int)phys_blocks.size() < num_blocks || num_kv_blocks <= 0) return false;
    if ((int)view.kv_dsa_idx.size() != lay.num_dsa_indexers ||
        (int)view.kv_dsa_kv.size() != lay.num_dsa_blocks ||
        (int)view.snap_gdp_q_conv.size() != lay.num_gdp_blocks ||
        (int)view.snap_gdp_k_conv.size() != lay.num_gdp_blocks ||
        (int)view.snap_gdp_v_conv.size() != lay.num_gdp_blocks ||
        (int)view.snap_gdp_ssm.size() != lay.num_gdp_blocks) {
        return false;
    }
    if (lay.has_mtp && (!view.kv_mtp_idx || !view.kv_mtp_kv || !view.snap_mtp_last_hidden)) {
        return false;
    }

    size_t g_off = 0;
    for (int b = 0; b < num_blocks; ++b) {
        const int32_t pb = phys_blocks[(size_t)b];
        if (pb < 0 || pb >= num_kv_blocks) return false;
        const size_t phys = (size_t)pb;
        for (int ix = 0; ix < lay.num_dsa_indexers; ++ix) {
            if (!view.kv_dsa_idx[(size_t)ix]) return false;
            std::memcpy(view.kv_dsa_idx[(size_t)ix] + phys * lay.blk_idx_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_idx_bytes);
            g_off += lay.blk_idx_bytes;
        }
        for (int d = 0; d < lay.num_dsa_blocks; ++d) {
            if (!view.kv_dsa_kv[(size_t)d]) return false;
            std::memcpy(view.kv_dsa_kv[(size_t)d] + phys * lay.blk_kv_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes);
            g_off += lay.blk_kv_bytes;
        }
        if (lay.has_mtp) {
            std::memcpy(view.kv_mtp_idx + phys * lay.blk_idx_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_idx_bytes);
            g_off += lay.blk_idx_bytes;
            std::memcpy(view.kv_mtp_kv + phys * lay.blk_kv_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes);
            g_off += lay.blk_kv_bytes;
        }
    }

    size_t l_off = 0;
    int32_t sn_pos = 0;
    std::memcpy(&sn_pos, payload.local_snap_raw.data() + l_off, sizeof(int32_t));
    l_off += sizeof(int32_t);
    view.snap_pos = sn_pos;
    view.snap_mtp_valid = (payload.local_snap_raw[l_off++] != 0u);
    for (int g = 0; g < lay.num_gdp_blocks; ++g) {
        if ((lay.gdp_q_conv_bytes > 0 && !view.snap_gdp_q_conv[(size_t)g]) ||
            (lay.gdp_k_conv_bytes > 0 && !view.snap_gdp_k_conv[(size_t)g]) ||
            (lay.gdp_v_conv_bytes > 0 && !view.snap_gdp_v_conv[(size_t)g]) ||
            (lay.gdp_ssm_bytes > 0 && !view.snap_gdp_ssm[(size_t)g])) {
            return false;
        }
        if (lay.gdp_q_conv_bytes > 0) {
            std::memcpy(view.snap_gdp_q_conv[(size_t)g], payload.local_snap_raw.data() + l_off, lay.gdp_q_conv_bytes);
            l_off += lay.gdp_q_conv_bytes;
        }
        if (lay.gdp_k_conv_bytes > 0) {
            std::memcpy(view.snap_gdp_k_conv[(size_t)g], payload.local_snap_raw.data() + l_off, lay.gdp_k_conv_bytes);
            l_off += lay.gdp_k_conv_bytes;
        }
        if (lay.gdp_v_conv_bytes > 0) {
            std::memcpy(view.snap_gdp_v_conv[(size_t)g], payload.local_snap_raw.data() + l_off, lay.gdp_v_conv_bytes);
            l_off += lay.gdp_v_conv_bytes;
        }
        if (lay.gdp_ssm_bytes > 0) {
            std::memcpy(view.snap_gdp_ssm[(size_t)g], payload.local_snap_raw.data() + l_off, lay.gdp_ssm_bytes);
            l_off += lay.gdp_ssm_bytes;
        }
    }
    if (lay.has_mtp) {
        std::memcpy(view.snap_mtp_last_hidden, payload.local_snap_raw.data() + l_off, (size_t)lay.dim * 2u);
        l_off += (size_t)lay.dim * 2u;
    }
    return g_off == payload.global_kv_raw.size() && l_off == payload.local_snap_raw.size();
}

inline constexpr uint32_t kNcSlotStateVersion = 1u;

struct NemoChonkSlotStateHeader {
    char magic[8] = {'N', 'C', 'S', 'L', 'O', 'T', '0', '1'};
    uint32_t version = kNcSlotStateVersion;
    uint32_t valid_len = 0;
    uint32_t num_dsa_indexers = 0;
    uint32_t num_dsa_blocks = 0;
    uint32_t num_gdp_blocks = 0;
    uint32_t dim = 0;
    uint32_t idx_row_bytes = 0;
    uint32_t kv_row_bytes = 0;
    uint32_t qkv_conv_bytes = 0;
    uint32_t ssm_bytes = 0;
    uint32_t flags = 0;
};

}
