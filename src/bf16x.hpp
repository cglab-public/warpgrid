#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ink {

struct Bf16xBuffer {
    int N = 0;
    int K = 0;
    int N8 = 0;
    int KT = 0;
    size_t num_tiles = 0;
    size_t num_raw_tiles = 0;
    std::vector<uint8_t> data;
};

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr size_t bf16x_raw_offset(size_t num_tiles) {
    return (num_tiles * 388u + 255u) & ~static_cast<size_t>(255u);
}

inline int bf16x_lane_row(int lane) {
    return lane >> 2;
}

inline int bf16x_lane_col(int lane, int j) {
    return 16 * (j >> 2) + 2 * (lane & 3) + (j & 1) + 8 * ((j >> 1) & 1);
}

inline Bf16xBuffer bf16x_encode_host(const uint16_t* src_bf16, int N, int K) {
    Bf16xBuffer out;
    out.N = N;
    out.K = K;
    out.N8 = (N + 7) / 8;
    out.KT = K / 32;
    out.num_tiles = static_cast<size_t>(out.N8) * static_cast<size_t>(out.KT);

    std::vector<uint8_t> is_raw(out.num_tiles, 0);
    std::vector<uint8_t> min_exps(out.num_tiles, 0);
    size_t raw_count = 0;

    for (int n8 = 0; n8 < out.N8; ++n8) {
        for (int p = 0; p < out.KT; ++p) {
            uint8_t lo = 255;
            uint8_t hi = 0;
            for (int r = 0; r < 8; ++r) {
                int row = n8 * 8 + r;
                if (row >= N) {
                    if (0 < lo) lo = 0;
                    continue;
                }
                const uint16_t* row_ptr = src_bf16 + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(p) * 32u;
                for (int c = 0; c < 32; ++c) {
                    uint8_t e = static_cast<uint8_t>((row_ptr[c] >> 7) & 0xFFu);
                    if (e < lo) lo = e;
                    if (e > hi) hi = e;
                }
            }
            size_t tid = static_cast<size_t>(n8) * static_cast<size_t>(out.KT) + static_cast<size_t>(p);
            if (static_cast<int>(hi) - static_cast<int>(lo) > 15) {
                is_raw[tid] = 1;
                ++raw_count;
            } else {
                min_exps[tid] = lo;
            }
        }
    }

    out.num_raw_tiles = raw_count;
    size_t raw_off = bf16x_raw_offset(out.num_tiles);
    out.data.assign(raw_off + raw_count * 512u, 0);

    uint8_t* sm_base = out.data.data();
    uint8_t* exp_base = out.data.data() + out.num_tiles * 256u;
    uint32_t* hdr_base = reinterpret_cast<uint32_t*>(out.data.data() + out.num_tiles * 384u);
    uint8_t* raw_base = out.data.data() + raw_off;

    uint32_t raw_cursor = 0;
    for (int n8 = 0; n8 < out.N8; ++n8) {
        for (int p = 0; p < out.KT; ++p) {
            size_t tid = static_cast<size_t>(n8) * static_cast<size_t>(out.KT) + static_cast<size_t>(p);
            if (is_raw[tid]) {
                hdr_base[tid] = 0x80000000u | raw_cursor;
                uint16_t* dst_raw = reinterpret_cast<uint16_t*>(raw_base + static_cast<size_t>(raw_cursor) * 512u);
                for (int l = 0; l < 32; ++l) {
                    int row = n8 * 8 + bf16x_lane_row(l);
                    for (int j = 0; j < 8; ++j) {
                        int col = p * 32 + bf16x_lane_col(l, j);
                        uint16_t v = (row < N) ? src_bf16[static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(col)] : 0u;
                        dst_raw[l * 8 + j] = v;
                    }
                }
                ++raw_cursor;
            } else {
                uint32_t b = static_cast<uint32_t>(min_exps[tid]);
                hdr_base[tid] = (b << 23) | (b << 7);
                uint8_t* dst_sm = sm_base + tid * 256u;
                uint32_t* dst_exp = reinterpret_cast<uint32_t*>(exp_base + tid * 128u);
                for (int l = 0; l < 32; ++l) {
                    int row = n8 * 8 + bf16x_lane_row(l);
                    uint32_t e_word = 0u;
                    for (int j = 0; j < 8; ++j) {
                        int col = p * 32 + bf16x_lane_col(l, j);
                        uint16_t v = (row < N) ? src_bf16[static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(col)] : 0u;
                        dst_sm[l * 8 + j] = static_cast<uint8_t>(((v >> 8) & 0x80u) | (v & 0x7Fu));
                        uint32_t off = ((static_cast<uint32_t>(v) >> 7) & 0xFFu) - b;
                        int nib = (j >> 1) + ((j & 1) ? 4 : 0);
                        e_word |= (off & 0xFu) << (nib * 4);
                    }
                    dst_exp[l] = e_word;
                }
            }
        }
    }
    return out;
}

inline void bf16x_decode_host(const Bf16xBuffer& buf, uint16_t* dst_bf16) {
    const uint8_t* sm_base = buf.data.data();
    const uint8_t* exp_base = buf.data.data() + buf.num_tiles * 256u;
    const uint32_t* hdr_base = reinterpret_cast<const uint32_t*>(buf.data.data() + buf.num_tiles * 384u);
    const uint8_t* raw_base = buf.data.data() + bf16x_raw_offset(buf.num_tiles);

    for (int n8 = 0; n8 < buf.N8; ++n8) {
        for (int p = 0; p < buf.KT; ++p) {
            size_t tid = static_cast<size_t>(n8) * static_cast<size_t>(buf.KT) + static_cast<size_t>(p);
            uint32_t h = hdr_base[tid];
            if ((h & 0x80000000u) != 0u) {
                uint32_t r = h & 0x7FFFFFFFu;
                const uint16_t* src_raw = reinterpret_cast<const uint16_t*>(raw_base + static_cast<size_t>(r) * 512u);
                for (int l = 0; l < 32; ++l) {
                    int row = n8 * 8 + bf16x_lane_row(l);
                    if (row >= buf.N) continue;
                    for (int j = 0; j < 8; ++j) {
                        int col = p * 32 + bf16x_lane_col(l, j);
                        dst_bf16[static_cast<size_t>(row) * static_cast<size_t>(buf.K) + static_cast<size_t>(col)] = src_raw[l * 8 + j];
                    }
                }
            } else {
                uint32_t b = (h >> 7) & 0xFFu;
                const uint8_t* src_sm = sm_base + tid * 256u;
                const uint32_t* src_exp = reinterpret_cast<const uint32_t*>(exp_base + tid * 128u);
                for (int l = 0; l < 32; ++l) {
                    int row = n8 * 8 + bf16x_lane_row(l);
                    if (row >= buf.N) continue;
                    uint32_t e_word = src_exp[l];
                    for (int j = 0; j < 8; ++j) {
                        int col = p * 32 + bf16x_lane_col(l, j);
                        uint8_t sm = src_sm[l * 8 + j];
                        int nib = (j >> 1) + ((j & 1) ? 4 : 0);
                        uint32_t exp_val = b + ((e_word >> (nib * 4)) & 0xFu);
                        uint16_t sign = static_cast<uint16_t>(sm & 0x80u) << 8;
                        uint16_t mant = static_cast<uint16_t>(sm & 0x7Fu);
                        dst_bf16[static_cast<size_t>(row) * static_cast<size_t>(buf.K) + static_cast<size_t>(col)] =
                            static_cast<uint16_t>(sign | (exp_val << 7) | mant);
                    }
                }
            }
        }
    }
}

}
