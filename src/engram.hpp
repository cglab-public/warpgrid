#pragma once
#include "gguf.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__linux__) && defined(WARPGRID_USE_IO_URING)
#include <cerrno>
#include <liburing.h>
#define WARPGRID_HAS_IO_URING 1
#endif

namespace ink {

inline float ggml_fp16_to_fp32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline float ggml_bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

inline void dequant_row_fp32(GgmlType type, const uint8_t* src, float* dst, size_t n) {
    static constexpr int8_t kIq4NlValues[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };

    if (type == GgmlType::F32) {
        std::memcpy(dst, src, n * sizeof(float));
        return;
    }
    if (type == GgmlType::F16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = ggml_fp16_to_fp32(p[i]);
        return;
    }
    if (type == GgmlType::BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < n; ++i) dst[i] = ggml_bf16_to_fp32(p[i]);
        return;
    }
    if (type == GgmlType::Q8_0) {
        size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 34;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int i = 0; i < 32; ++i) {
                dst[b * 32 + i] = d * (float)qs[i];
            }
        }
        return;
    }
    if (type == GgmlType::IQ4_NL) {
        size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 18;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            const uint8_t* qs = blk + 2;
            for (int i = 0; i < 16; ++i) {
                dst[b * 32 + i] = d * (float)kIq4NlValues[qs[i] & 0x0Fu];
                dst[b * 32 + 16 + i] = d * (float)kIq4NlValues[qs[i] >> 4];
            }
        }
        return;
    }
    if (type == GgmlType::MXFP4) {
        static constexpr float kE2M1[16] = {
            0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        size_t nb = n / 32;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 17;
            uint8_t e = blk[0];
            float sc = 5.877471754111438e-39f;
            if (e != 0) {
                uint32_t bits = (uint32_t)e << 23;
                std::memcpy(&sc, &bits, 4);
            }
            const uint8_t* qs = blk + 1;
            for (int i = 0; i < 16; ++i) {
                dst[b * 32 + i] = sc * kE2M1[qs[i] & 0x0Fu];
                dst[b * 32 + 16 + i] = sc * kE2M1[qs[i] >> 4];
            }
        }
        return;
    }
    if (type == GgmlType::Q4_K) {
        size_t nb = n / 256;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 144;
            uint16_t d_bits = 0, dmin_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            std::memcpy(&dmin_bits, blk + 2, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            float dmin = ggml_fp16_to_fp32(dmin_bits);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            float* y = dst + b * 256;
            auto get_sm = [&](int j, uint8_t& sc_out, uint8_t& m_out) {
                if (j < 4) {
                    sc_out = scales[j] & 63u;
                    m_out = scales[j + 4] & 63u;
                } else {
                    sc_out = (scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4);
                    m_out = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
                }
            };
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_sm(is + 0, sc0, m0);
                get_sm(is + 1, sc1, m1);
                float d1 = d * (float)sc0, min1 = dmin * (float)m0;
                float d2 = d * (float)sc1, min2 = dmin * (float)m1;
                for (int l = 0; l < 32; ++l) {
                    y[j + l] = d1 * (float)(qs[l] & 0x0Fu) - min1;
                    y[j + 32 + l] = d2 * (float)(qs[l] >> 4) - min2;
                }
                qs += 32;
                is += 2;
            }
        }
        return;
    }
    if (type == GgmlType::Q2_K) {
        size_t nb = n / 256;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 84;
            const uint8_t* scales = blk;
            const uint8_t* q = blk + 16;
            uint16_t d_bits = 0, dmin_bits = 0;
            std::memcpy(&d_bits, blk + 80, 2);
            std::memcpy(&dmin_bits, blk + 82, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            float dmin = ggml_fp16_to_fp32(dmin_bits);
            float* y = dst + b * 256;
            int is = 0;
            for (int n128 = 0; n128 < 256; n128 += 128) {
                int shift = 0;
                for (int j = 0; j < 4; ++j) {
                    uint8_t sc = scales[is++];
                    float dl = d * (float)(sc & 0x0Fu);
                    float ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l] >> shift) & 3u) - ml;
                    sc = scales[is++];
                    dl = d * (float)(sc & 0x0Fu);
                    ml = dmin * (float)(sc >> 4);
                    for (int l = 0; l < 16; ++l) *y++ = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
                    shift += 2;
                }
                q += 32;
            }
        }
        return;
    }
    if (type == GgmlType::Q6_K) {
        size_t nb = n / 256;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 210;
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, blk + 208, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            float* y = dst + b * 256;
            for (int n128 = 0; n128 < 256; n128 += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((ql[l + 0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    int8_t q2 = (int8_t)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    y[l + 0] = d * (float)sc[is + 0] * (float)q1;
                    y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                    y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                    y[l + 96] = d * (float)sc[is + 6] * (float)q4;
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    if (type == GgmlType::Q5_K) {
        size_t nb = n / 256;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* blk = src + b * 176;
            uint16_t d_bits = 0, dmin_bits = 0;
            std::memcpy(&d_bits, blk, 2);
            std::memcpy(&dmin_bits, blk + 2, 2);
            float d = ggml_fp16_to_fp32(d_bits);
            float dmin = ggml_fp16_to_fp32(dmin_bits);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48;
            float* y = dst + b * 256;

            auto get_scale_min = [&](int j, uint8_t& sc_out, uint8_t& m_out) {
                if (j < 4) {
                    sc_out = scales[j] & 63u;
                    m_out = scales[j + 4] & 63u;
                } else {
                    sc_out = (scales[j + 4] & 0xFu) | ((scales[j - 4] >> 6) << 4);
                    m_out = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
                }
            };

            uint8_t u1 = 1, u2 = 2;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
                get_scale_min(is + 0, sc0, m0);
                get_scale_min(is + 1, sc1, m1);
                float d1 = d * (float)sc0;
                float min1 = dmin * (float)m0;
                float d2 = d * (float)sc1;
                float min2 = dmin * (float)m1;
                for (int l = 0; l < 32; ++l) {
                    uint8_t qlo = (ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16u : 0u);
                    y[j + l] = d1 * (float)qlo - min1;
                }
                for (int l = 0; l < 32; ++l) {
                    uint8_t qhi = (ql[l] >> 4) + ((qh[l] & u2) ? 16u : 0u);
                    y[j + 32 + l] = d2 * (float)qhi - min2;
                }
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        return;
    }
    throw std::runtime_error("Unsupported Engram row quantization type: " + std::to_string((uint32_t)type));
}

inline uint64_t engram_hash_row(const int32_t* tok_ids, int n, uint64_t seed, uint64_t table_rows) {
    if (table_rows == 0) return 0;
    uint64_t h = 0x9E3779B97F4A7C15ULL ^ seed;
    for (int i = 0; i < n; ++i) {
        uint64_t k = (uint64_t)(uint32_t)tok_ids[i] + 0x9E3779B97F4A7C15ULL;
        k ^= (k >> 30);
        k *= 0xBF58476D1CE4E5B9ULL;
        k ^= (k >> 27);
        k *= 0x94D049BB133111EBULL;
        k ^= (k >> 31);
        h ^= k;
        h = (h << 27) | (h >> 37);
        h = h * 5ULL + 0x52DCE729ULL;
    }
    h ^= (h >> 33);
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= (h >> 33);
    h *= 0xC4CEB9FE1A85EC53ULL;
    h ^= (h >> 33);
    return h % table_rows;
}

inline const float* fp8_e4m3_lut() {
    static const float* kLut = []() {
        static float t[256];
        for (int i = 0; i < 256; ++i) {
            int s = (i >> 7) & 1;
            int e = (i >> 3) & 0xF;
            int m = i & 0x7;
            float v = 0.0f;
            if (e == 0) {
                v = std::ldexp((float)m / 8.0f, -6);
            } else if (e == 15 && m == 7) {
                v = 0.0f;
            } else {
                v = std::ldexp(1.0f + (float)m / 8.0f, e - 7);
            }
            t[i] = s ? -v : v;
        }
        return t;
    }();
    return kLut;
}

inline void dequant_fp8_e4m3_ue8m0_row(const uint8_t* w_fp8, const uint8_t* sc_ue8m0, float* dst, size_t n) {
    const float* lut = fp8_e4m3_lut();
    size_t nblk = n / 32;
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t eb = sc_ue8m0[b];
        float sc = 5.877471754111438e-39f;
        if (eb != 0) {
            uint32_t bits = (uint32_t)eb << 23;
            std::memcpy(&sc, &bits, 4);
        }
        const uint8_t* wp = w_fp8 + b * 32;
        float* dp = dst + b * 32;
        for (int i = 0; i < 32; ++i) {
            dp[i] = sc * lut[wp[i]];
        }
    }
}

inline void dequant_fp8_e4m3_ue8m0_row_bf16(const uint8_t* w_fp8, const uint8_t* sc_ue8m0, uint16_t* dst, size_t n) {
    const float* lut = fp8_e4m3_lut();
    size_t nblk = n / 32;
    for (size_t b = 0; b < nblk; ++b) {
        uint8_t eb = sc_ue8m0[b];
        float sc = 5.877471754111438e-39f;
        if (eb != 0) {
            uint32_t bits = (uint32_t)eb << 23;
            std::memcpy(&sc, &bits, 4);
        }
        const uint8_t* wp = w_fp8 + b * 32;
        uint16_t* dp = dst + b * 32;
        for (int i = 0; i < 32; ++i) {
            float v = sc * lut[wp[i]];
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            dp[i] = static_cast<uint16_t>(u >> 16);
        }
    }
}

inline void dequant_fp8_e4m3_ue8m0_row_t(const uint8_t* w_fp8, const uint8_t* sc_ue8m0, float* dst, size_t n) {
    dequant_fp8_e4m3_ue8m0_row(w_fp8, sc_ue8m0, dst, n);
}

inline void dequant_fp8_e4m3_ue8m0_row_t(const uint8_t* w_fp8, const uint8_t* sc_ue8m0, uint16_t* dst, size_t n) {
    dequant_fp8_e4m3_ue8m0_row_bf16(w_fp8, sc_ue8m0, dst, n);
}

class EngramTable {
    struct CacheKey {
        std::string tensor_name;
        uint64_t row_idx = 0;
        bool operator==(const CacheKey& o) const {
            return row_idx == o.row_idx && tensor_name == o.tensor_name;
        }
    };

    struct CacheKeyHash {
        size_t operator()(const CacheKey& k) const {
            size_t h1 = std::hash<std::string>{}(k.tensor_name);
            size_t h2 = std::hash<uint64_t>{}(k.row_idx);
            return h1 ^ (h2 + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    struct CacheEntry {
        CacheKey key;
        std::vector<float> values;
    };

    struct StLayerTable {
        const SafetensorsFile* w_shard = nullptr;
        const SafetensorsFile* s_shard = nullptr;
        std::string w_name;
        std::string s_name;
        uint64_t nrows = 0;
        size_t row_elems = 0;
        size_t scale_elems = 0;
        size_t w_abs_off = 0;
        size_t s_abs_off = 0;
    };

    struct PackedLayerTable {
        int fd = -1;
        bool is_direct = false;
        uint64_t lo = 0;
        uint64_t hi = 0;
        uint64_t total = 0;
        size_t data_off = 0;
        size_t row_bytes = 0;
        size_t row_elems = 0;
        size_t scale_elems = 0;
    };

    struct StFlatCache {
        static constexpr uint32_t kNil = 0xFFFFFFFFu;
        static constexpr uint32_t kTomb = 0xFFFFFFFEu;
        size_t cap = 0;
        size_t row_elems = 0;
        size_t scale_elems = 0;
        size_t stride = 0;
        size_t size = 0;
        uint32_t head = kNil;
        uint32_t tail = kNil;
        size_t ht_mask = 0;
        size_t ht_tombs = 0;
        std::vector<uint64_t> keys;
        std::vector<uint32_t> prev;
        std::vector<uint32_t> next;
        std::vector<uint32_t> ht;
        std::vector<uint8_t> slab;

        static uint64_t mix_key(uint64_t k) {
            k ^= k >> 33;
            k *= 0xFF51AFD7ED558CCDULL;
            k ^= k >> 33;
            k *= 0xC4CEB9FE1A85EC53ULL;
            k ^= k >> 33;
            return k;
        }

        void clear() {
            size = 0;
            head = kNil;
            tail = kNil;
            ht_tombs = 0;
            std::fill(ht.begin(), ht.end(), kNil);
        }

        void ensure(size_t max_rows, size_t re, size_t se) {
            if (max_rows == 0) {
                cap = 0;
                clear();
                return;
            }
            if (cap == max_rows && row_elems == re && scale_elems == se && !slab.empty()) return;
            cap = max_rows;
            row_elems = re;
            scale_elems = se;
            stride = re + se;
            size = 0;
            head = kNil;
            tail = kNil;
            ht_tombs = 0;
            size_t ht_sz = 16;
            while (ht_sz < cap * 2) ht_sz <<= 1;
            ht_mask = ht_sz - 1;
            keys.assign(cap, 0u);
            prev.assign(cap, kNil);
            next.assign(cap, kNil);
            ht.assign(ht_sz, kNil);
            slab.resize(cap * stride);
        }

        void move_to_front(uint32_t s) {
            if (s == head) return;
            uint32_t p = prev[s];
            uint32_t n = next[s];
            if (p != kNil) next[p] = n;
            if (n != kNil) prev[n] = p;
            if (s == tail) tail = p;
            prev[s] = kNil;
            next[s] = head;
            if (head != kNil) prev[head] = s;
            head = s;
            if (tail == kNil) tail = s;
        }

        void ht_rebuild() {
            std::fill(ht.begin(), ht.end(), kNil);
            ht_tombs = 0;
            for (uint32_t s = head; s != kNil; s = next[s]) {
                size_t b = (size_t)mix_key(keys[s]) & ht_mask;
                while (ht[b] != kNil) b = (b + 1u) & ht_mask;
                ht[b] = s;
            }
        }

        void ht_erase(uint64_t key, uint32_t slot) {
            size_t b = (size_t)mix_key(key) & ht_mask;
            while (ht[b] != kNil) {
                if (ht[b] == slot) {
                    ht[b] = kTomb;
                    ++ht_tombs;
                    if (ht_tombs * 4u > ht_mask) ht_rebuild();
                    return;
                }
                b = (b + 1u) & ht_mask;
            }
        }

        void ht_insert(uint64_t key, uint32_t slot) {
            size_t b = (size_t)mix_key(key) & ht_mask;
            size_t first_tomb = SIZE_MAX;
            while (ht[b] != kNil) {
                if (ht[b] == kTomb) {
                    if (first_tomb == SIZE_MAX) first_tomb = b;
                } else if (keys[ht[b]] == key) {
                    ht[b] = slot;
                    return;
                }
                b = (b + 1u) & ht_mask;
            }
            if (first_tomb != SIZE_MAX) {
                ht[first_tomb] = slot;
                --ht_tombs;
            } else {
                ht[b] = slot;
            }
        }

        const uint8_t* find(uint64_t key) {
            if (size == 0) return nullptr;
            size_t b = (size_t)mix_key(key) & ht_mask;
            while (ht[b] != kNil) {
                uint32_t s = ht[b];
                if (s != kTomb && keys[s] == key) {
                    move_to_front(s);
                    return slab.data() + (size_t)s * stride;
                }
                b = (b + 1u) & ht_mask;
            }
            return nullptr;
        }

        void put(uint64_t key, const uint8_t* wp, const uint8_t* sp) {
            if (cap == 0) return;
            size_t b = (size_t)mix_key(key) & ht_mask;
            while (ht[b] != kNil) {
                uint32_t s = ht[b];
                if (s != kTomb && keys[s] == key) {
                    uint8_t* dst = slab.data() + (size_t)s * stride;
                    std::memcpy(dst, wp, row_elems);
                    std::memcpy(dst + row_elems, sp, scale_elems);
                    move_to_front(s);
                    return;
                }
                b = (b + 1u) & ht_mask;
            }
            uint32_t slot = 0;
            if (size < cap) {
                slot = static_cast<uint32_t>(size++);
                prev[slot] = kNil;
                next[slot] = head;
                if (head != kNil) prev[head] = slot;
                head = slot;
                if (tail == kNil) tail = slot;
            } else {
                slot = tail;
                ht_erase(keys[slot], slot);
                move_to_front(slot);
            }
            keys[slot] = key;
            uint8_t* dst = slab.data() + (size_t)slot * stride;
            std::memcpy(dst, wp, row_elems);
            std::memcpy(dst + row_elems, sp, scale_elems);
            ht_insert(key, slot);
        }
    };

    struct StPool {
        std::vector<std::thread> threads;
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::function<void(size_t, size_t)> fn;
        size_t total_items = 0;
        size_t active_workers = 0;
        uint64_t gen = 0;
        bool stop = false;

        void ensure(size_t n) {
            if (!threads.empty()) return;
            threads.reserve(n);
            for (size_t id = 0; id < n; ++id) {
                threads.emplace_back([this, id, n]() {
                    uint64_t my_gen = 0;
                    while (true) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        size_t tot = total_items;
                        auto work = fn;
                        lk.unlock();
                        size_t b = id * tot / n;
                        size_t e = (id + 1) * tot / n;
                        if (b < e) work(b, e);
                        lk.lock();
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                });
            }
        }

        void run(size_t items, std::function<void(size_t, size_t)> f) {
            ensure(64);
            std::unique_lock<std::mutex> lk(mu);
            fn = std::move(f);
            total_items = items;
            active_workers = threads.size();
            ++gen;
            cv_work.notify_all();
            cv_done.wait(lk, [&]() { return active_workers == 0; });
        }

        ~StPool() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& t : threads) {
                if (t.joinable()) t.join();
            }
        }
    };

    GgufFile file_;
    bool is_safetensors_ = false;
    bool is_packed_ = false;
    bool is_sharded_ = false;
    std::vector<std::unique_ptr<SafetensorsFile>> st_shards_;
    std::unordered_map<int, StLayerTable> st_layers_;
    std::unordered_map<int, PackedLayerTable> packed_layers_;
    size_t max_cached_rows_ = 4096;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    std::list<CacheEntry> lru_;
    std::unordered_map<CacheKey, std::list<CacheEntry>::iterator, CacheKeyHash> index_;
    StFlatCache st_cache_;
    std::vector<uint8_t> raw_stage_;
    std::vector<size_t> scratch_uniq_first_;
    std::vector<std::pair<size_t, size_t>> scratch_dup_copies_;
    std::vector<size_t> scratch_order_;
    std::vector<size_t> scratch_sorted_idxs_;
    std::vector<uint64_t> scratch_seen_keys_;
    std::vector<uint32_t> scratch_seen_vals_;
    std::vector<uint32_t> scratch_seen_gen_;
    uint32_t scratch_gen_ = 0u;
    std::unique_ptr<StPool> pool_;
    std::thread prefetch_worker_;
    std::mutex prefetch_mu_;
    std::condition_variable prefetch_cv_work_;
    std::condition_variable prefetch_cv_done_;
    std::function<void()> prefetch_fn_;
    bool prefetch_busy_ = false;
    bool prefetch_stop_ = false;
    std::exception_ptr async_err_;
#ifdef WARPGRID_HAS_IO_URING
    struct io_uring ring_{};
    bool ring_ok_ = false;
    bool ring_inited_ = false;
    uint8_t* uring_slab_ = nullptr;
    static constexpr size_t kUringBatch = 128;
    static constexpr size_t kUringSlotBytes = 8192;

    static bool init_uring_fast(unsigned entries, struct io_uring* r) {
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_COOP_TASKRUN)
        struct io_uring_params p{};
        p.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN;
        if (::io_uring_queue_init_params(entries, r, &p) == 0) return true;
#endif
        return (::io_uring_queue_init(entries, r, 0) == 0);
    }

    struct UringWorkerPool {
        static constexpr size_t kWorkers = 8;
        static constexpr size_t kWorkerSlots = 64;
        std::vector<std::thread> threads;
        std::mutex mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::function<bool(size_t, struct io_uring*, uint8_t*, int&)> fn;
        size_t active_workers = 0;
        uint64_t gen = 0;
        bool stop = false;

        void ensure() {
            if (!threads.empty()) return;
            threads.reserve(kWorkers);
            for (size_t id = 0; id < kWorkers; ++id) {
                threads.emplace_back([this, id]() {
                    struct io_uring r{};
                    uint8_t* slab = nullptr;
                    int reg_fd = -1;
                    bool r_ok = init_uring_fast((unsigned)(kWorkerSlots * 2), &r);
                    if (r_ok) {
                        if (::posix_memalign(reinterpret_cast<void**>(&slab), 4096, kWorkerSlots * 2 * kUringSlotBytes) != 0) {
                            ::io_uring_queue_exit(&r);
                            r_ok = false;
                            slab = nullptr;
                        }
                    }
                    uint64_t my_gen = 0;
                    while (true) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) break;
                        my_gen = gen;
                        auto work = fn;
                        lk.unlock();
                        bool ok = work(id, r_ok ? &r : nullptr, slab, reg_fd);
                        if (!ok && r_ok) {
                            if (reg_fd >= 0) {
                                ::io_uring_unregister_files(&r);
                                reg_fd = -1;
                            }
                            ::io_uring_queue_exit(&r);
                            r_ok = false;
                        }
                        lk.lock();
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                    if (r_ok) {
                        if (reg_fd >= 0) ::io_uring_unregister_files(&r);
                        ::io_uring_queue_exit(&r);
                    }
                    if (slab) std::free(slab);
                });
            }
        }

        void run(std::function<bool(size_t, struct io_uring*, uint8_t*, int&)> f) {
            ensure();
            std::unique_lock<std::mutex> lk(mu);
            fn = std::move(f);
            active_workers = threads.size();
            ++gen;
            cv_work.notify_all();
            cv_done.wait(lk, [&]() { return active_workers == 0; });
        }

        ~UringWorkerPool() {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& t : threads) {
                if (t.joinable()) t.join();
            }
        }
    };
    std::unique_ptr<UringWorkerPool> uring_pool_;

    bool ensure_uring() {
        if (!ring_inited_) {
            ring_inited_ = true;
            if (::io_uring_queue_init((unsigned)(kUringBatch * 2), &ring_, 0) == 0) {
                if (::posix_memalign(reinterpret_cast<void**>(&uring_slab_), 4096, kUringBatch * 2 * kUringSlotBytes) == 0) {
                    ring_ok_ = true;
                } else {
                    ::io_uring_queue_exit(&ring_);
                    uring_slab_ = nullptr;
                }
            }
        }
        return ring_ok_;
    }

    struct StMissReq {
        const StLayerTable* tbl;
        uint64_t ridx;
        float* dst;
        uint8_t* raw_dst;
    };

    bool read_st_misses_uring(const std::vector<StMissReq>& reqs, size_t row_elems) {
        if (!ensure_uring() || reqs.empty()) return false;
        if (row_elems > 4096u) return false;
        size_t w_rel[kUringBatch];
        size_t s_rel[kUringBatch];
        bool ok_flag[kUringBatch * 2];

        auto teardown_ring = [&]() {
            if (ring_ok_) {
                ::io_uring_queue_exit(&ring_);
                ring_ok_ = false;
            }
        };

        for (size_t base = 0; base < reqs.size(); base += kUringBatch) {
            size_t cnt = std::min(kUringBatch, reqs.size() - base);
            size_t n_ops = cnt * 2;
            for (size_t j = 0; j < cnt; ++j) {
                const auto& rq = reqs[base + j];
                const auto& tbl = *rq.tbl;
                if (tbl.row_elems != row_elems || tbl.scale_elems > 4096u) {
                    teardown_ring();
                    return false;
                }
                int w_fd = tbl.w_shard->direct_fd() >= 0 ? tbl.w_shard->direct_fd() : tbl.w_shard->raw_fd();
                int s_fd = tbl.s_shard->direct_fd() >= 0 ? tbl.s_shard->direct_fd() : tbl.s_shard->raw_fd();
                bool w_dir = tbl.w_shard->direct_fd() >= 0;
                bool s_dir = tbl.s_shard->direct_fd() >= 0;
                if (w_fd < 0 || s_fd < 0) {
                    teardown_ring();
                    return false;
                }
                if (rq.ridx >= tbl.nrows) {
                    throw std::runtime_error("Engram safetensors row index out of bounds for " + tbl.w_name);
                }
                size_t w_abs = tbl.w_abs_off + (size_t)rq.ridx * row_elems;
                size_t s_abs = tbl.s_abs_off + (size_t)rq.ridx * tbl.scale_elems;
                size_t w_off = w_dir ? (w_abs & ~4095ull) : w_abs;
                size_t s_off = s_dir ? (s_abs & ~4095ull) : s_abs;
                w_rel[j] = w_abs - w_off;
                s_rel[j] = s_abs - s_off;
                size_t w_len = w_dir ? ((w_rel[j] + row_elems + 4095ull) & ~4095ull) : row_elems;
                size_t s_len = s_dir ? ((s_rel[j] + tbl.scale_elems + 4095ull) & ~4095ull) : tbl.scale_elems;
                uint8_t* wb = uring_slab_ + (j * 2) * kUringSlotBytes;
                uint8_t* sb = uring_slab_ + (j * 2 + 1) * kUringSlotBytes;

                struct io_uring_sqe* sqe0 = ::io_uring_get_sqe(&ring_);
                struct io_uring_sqe* sqe1 = ::io_uring_get_sqe(&ring_);
                if (!sqe0 || !sqe1) {
                    teardown_ring();
                    return false;
                }
                ::io_uring_prep_read(sqe0, w_fd, wb, (unsigned)w_len, (uint64_t)w_off);
                ::io_uring_sqe_set_data64(sqe0, (uint64_t)(j * 2));
                ::io_uring_prep_read(sqe1, s_fd, sb, (unsigned)s_len, (uint64_t)s_off);
                ::io_uring_sqe_set_data64(sqe1, (uint64_t)(j * 2 + 1));
                ok_flag[j * 2] = false;
                ok_flag[j * 2 + 1] = false;
            }
            size_t submitted = 0;
            while (submitted < n_ops) {
                int sub = ::io_uring_submit(&ring_);
                if (sub == -EINTR) continue;
                if (sub <= 0) {
                    teardown_ring();
                    return false;
                }
                submitted += (size_t)sub;
            }
            size_t done = 0;
            while (done < n_ops) {
                struct io_uring_cqe* cqe = nullptr;
                int rc = ::io_uring_wait_cqe(&ring_, &cqe);
                if (rc == -EINTR) continue;
                if (rc < 0 || !cqe) {
                    teardown_ring();
                    return false;
                }
                uint64_t tag = ::io_uring_cqe_get_data64(cqe);
                int res = cqe->res;
                ::io_uring_cqe_seen(&ring_, cqe);
                if (tag < n_ops) {
                    size_t j = (size_t)(tag >> 1);
                    const auto& tbl = *reqs[base + j].tbl;
                    size_t need = (tag & 1u) ? (s_rel[j] + tbl.scale_elems) : (w_rel[j] + row_elems);
                    ok_flag[tag] = (res >= (int)need);
                }
                ++done;
            }
            for (size_t j = 0; j < cnt; ++j) {
                const auto& rq = reqs[base + j];
                if (ok_flag[j * 2] && ok_flag[j * 2 + 1]) {
                    const uint8_t* wp = uring_slab_ + (j * 2) * kUringSlotBytes + w_rel[j];
                    const uint8_t* sp = uring_slab_ + (j * 2 + 1) * kUringSlotBytes + s_rel[j];
                    if (rq.raw_dst) {
                        std::memcpy(rq.raw_dst, wp, row_elems);
                        std::memcpy(rq.raw_dst + row_elems, sp, rq.tbl->scale_elems);
                    }
                    dequant_fp8_e4m3_ue8m0_row(wp, sp, rq.dst, row_elems);
                } else {
                    read_st_row_uncached_t(*rq.tbl, rq.ridx, rq.dst, row_elems, rq.raw_dst);
                }
            }
        }
        return true;
    }

    template <typename OutT>
    static bool read_st_slice_uring_t(struct io_uring* ring, uint8_t* slab, size_t max_slots,
                                      const StLayerTable& tbl, const uint64_t* row_ids,
                                      const size_t* idxs, const size_t* stage_idxs, size_t count,
                                      OutT* out_buf, uint8_t* raw_stage, size_t raw_stride, size_t row_elems,
                                      int w_fd, int s_fd, bool w_dir, bool s_dir) {
        if (count == 0) return true;
        std::vector<size_t> w_rel(max_slots, 0), s_rel(max_slots, 0);
        std::vector<size_t> slot_idx(max_slots, 0);
        std::vector<size_t> slot_stage(max_slots, 0);
        std::vector<uint8_t> slot_done_mask(max_slots, 0);
        std::vector<uint8_t> slot_ok_mask(max_slots, 0);
        std::vector<size_t> free_slots(max_slots);
        for (size_t i = 0; i < max_slots; ++i) free_slots[i] = max_slots - 1 - i;
        size_t free_top = max_slots;

        size_t next_i = 0;
        size_t inflight_ops = 0;
        struct io_uring_cqe* cqes[64];

        auto issue_one = [&](size_t slot, size_t idx, size_t st_idx) -> bool {
            uint64_t ridx = row_ids[idx];
            if (ridx >= tbl.nrows) {
                throw std::runtime_error("Engram safetensors row index out of bounds for " + tbl.w_name);
            }
            size_t w_abs = tbl.w_abs_off + (size_t)ridx * row_elems;
            size_t s_abs = tbl.s_abs_off + (size_t)ridx * tbl.scale_elems;
            size_t w_off = w_dir ? (w_abs & ~4095ull) : w_abs;
            size_t s_off = s_dir ? (s_abs & ~4095ull) : s_abs;
            w_rel[slot] = w_abs - w_off;
            s_rel[slot] = s_abs - s_off;
            size_t w_len = w_dir ? ((w_rel[slot] + row_elems + 4095ull) & ~4095ull) : row_elems;
            size_t s_len = s_dir ? ((s_rel[slot] + tbl.scale_elems + 4095ull) & ~4095ull) : tbl.scale_elems;
            uint8_t* wb = slab + (slot * 2) * kUringSlotBytes;
            uint8_t* sb = slab + (slot * 2 + 1) * kUringSlotBytes;

            struct io_uring_sqe* sqe0 = ::io_uring_get_sqe(ring);
            struct io_uring_sqe* sqe1 = ::io_uring_get_sqe(ring);
            if (!sqe0 || !sqe1) return false;
            ::io_uring_prep_read(sqe0, w_fd, wb, (unsigned)w_len, (uint64_t)w_off);
            ::io_uring_sqe_set_data64(sqe0, (uint64_t)(slot * 2));
            ::io_uring_prep_read(sqe1, s_fd, sb, (unsigned)s_len, (uint64_t)s_off);
            ::io_uring_sqe_set_data64(sqe1, (uint64_t)(slot * 2 + 1));
            slot_idx[slot] = idx;
            slot_stage[slot] = st_idx;
            slot_done_mask[slot] = 0;
            slot_ok_mask[slot] = 0;
            inflight_ops += 2;
            return true;
        };

        while (next_i < count || inflight_ops > 0) {
            while (next_i < count && free_top > 0) {
                size_t slot = free_slots[--free_top];
                if (!issue_one(slot, idxs[next_i], stage_idxs ? stage_idxs[next_i] : next_i)) {
                    free_slots[free_top++] = slot;
                    break;
                }
                ++next_i;
            }
            while (::io_uring_sq_ready(ring) > 0u) {
                int sub = ::io_uring_submit(ring);
                if (sub == -EINTR) continue;
                if (sub <= 0) return false;
            }
            if (inflight_ops == 0) break;
            unsigned n_got = ::io_uring_peek_batch_cqe(ring, cqes, 64);
            if (n_got == 0) {
                struct io_uring_cqe* cqe = nullptr;
                int rc = ::io_uring_wait_cqe(ring, &cqe);
                if (rc == -EINTR) continue;
                if (rc < 0 || !cqe) return false;
                cqes[0] = cqe;
                n_got = 1;
            }
            for (unsigned c = 0; c < n_got; ++c) {
                uint64_t tag = ::io_uring_cqe_get_data64(cqes[c]);
                int res = cqes[c]->res;
                ::io_uring_cqe_seen(ring, cqes[c]);
                --inflight_ops;
                size_t slot = (size_t)(tag >> 1);
                uint8_t bit = (uint8_t)(1u << (tag & 1u));
                if (slot < max_slots) {
                    size_t need = (tag & 1u) ? (s_rel[slot] + tbl.scale_elems) : (w_rel[slot] + row_elems);
                    slot_done_mask[slot] |= bit;
                    if (res >= (int)need) slot_ok_mask[slot] |= bit;
                    if (slot_done_mask[slot] == 3u) {
                        size_t idx = slot_idx[slot];
                        if (slot_ok_mask[slot] == 3u) {
                            const uint8_t* wp = slab + (slot * 2) * kUringSlotBytes + w_rel[slot];
                            const uint8_t* sp = slab + (slot * 2 + 1) * kUringSlotBytes + s_rel[slot];
                            if (raw_stage) {
                                uint8_t* rd = raw_stage + slot_stage[slot] * raw_stride;
                                std::memcpy(rd, wp, row_elems);
                                std::memcpy(rd + row_elems, sp, tbl.scale_elems);
                            }
                            dequant_fp8_e4m3_ue8m0_row_t(wp, sp, out_buf + idx * row_elems, row_elems);
                        } else {
                            return false;
                        }
                        free_slots[free_top++] = slot;
                    }
                }
            }
        }
        return true;
    }

    template <typename OutT>
    bool read_st_rows_uring_t(const StLayerTable& tbl, const uint64_t* row_ids,
                              const std::vector<size_t>& uniq_first, OutT* out_buf,
                              uint8_t* raw_stage, size_t raw_stride, size_t row_elems) {
        if (tbl.row_elems != row_elems || row_elems > 4096u || tbl.scale_elems > 4096u) return false;
        int w_fd = tbl.w_shard->direct_fd() >= 0 ? tbl.w_shard->direct_fd() : tbl.w_shard->raw_fd();
        int s_fd = tbl.s_shard->direct_fd() >= 0 ? tbl.s_shard->direct_fd() : tbl.s_shard->raw_fd();
        bool w_dir = tbl.w_shard->direct_fd() >= 0;
        bool s_dir = tbl.s_shard->direct_fd() >= 0;
        if (w_fd < 0 || s_fd < 0) return false;

        if (uniq_first.size() >= 512u) {
            std::vector<size_t> order(uniq_first.size());
            for (size_t i = 0; i < uniq_first.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return row_ids[uniq_first[a]] < row_ids[uniq_first[b]];
            });
            std::vector<size_t> sorted_idxs(uniq_first.size());
            for (size_t i = 0; i < uniq_first.size(); ++i) sorted_idxs[i] = uniq_first[order[i]];
            if (!uring_pool_) uring_pool_ = std::make_unique<UringWorkerPool>();
            std::atomic<bool> all_ok{true};
            std::mutex err_mu;
            std::exception_ptr first_err;
            uring_pool_->run([&](size_t w, struct io_uring* r, uint8_t* slab, int&) -> bool {
                if (!r || !slab) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return false;
                }
                size_t b = w * sorted_idxs.size() / UringWorkerPool::kWorkers;
                size_t e = (w + 1) * sorted_idxs.size() / UringWorkerPool::kWorkers;
                try {
                    bool ok = read_st_slice_uring_t(r, slab, UringWorkerPool::kWorkerSlots, tbl, row_ids,
                                                    sorted_idxs.data() + b, order.data() + b, e - b,
                                                    out_buf, raw_stage, raw_stride, row_elems,
                                                    w_fd, s_fd, w_dir, s_dir);
                    if (!ok) all_ok.store(false, std::memory_order_relaxed);
                    return ok;
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                    all_ok.store(false, std::memory_order_relaxed);
                    return false;
                }
            });
            if (first_err) std::rethrow_exception(first_err);
            return all_ok.load();
        }

        if (!ensure_uring()) return false;
        auto teardown_ring = [&]() {
            if (ring_ok_) {
                ::io_uring_queue_exit(&ring_);
                ring_ok_ = false;
            }
        };
        if (!read_st_slice_uring_t(&ring_, uring_slab_, kUringBatch, tbl, row_ids,
                                   uniq_first.data(), nullptr, uniq_first.size(),
                                   out_buf, raw_stage, raw_stride, row_elems,
                                   w_fd, s_fd, w_dir, s_dir)) {
            teardown_ring();
            return false;
        }
        return true;
    }

    template <typename OutT>
    static bool read_packed_slice_uring_t(struct io_uring* ring, uint8_t* slab, size_t max_slots,
                                          const PackedLayerTable& tbl, const uint64_t* row_ids,
                                          const size_t* idxs, const size_t* stage_idxs, size_t count,
                                          OutT* out_buf, uint8_t* raw_stage, size_t raw_stride, size_t row_elems,
                                          bool use_fixed_fd = false) {
        if (count == 0) return true;
        std::vector<size_t> rel(max_slots, 0);
        std::vector<size_t> slot_idx(max_slots, 0);
        std::vector<size_t> slot_stage(max_slots, 0);
        std::vector<size_t> free_slots(max_slots);
        for (size_t i = 0; i < max_slots; ++i) free_slots[i] = max_slots - 1 - i;
        size_t free_top = max_slots;

        size_t next_i = 0;
        size_t inflight = 0;
        struct io_uring_cqe* cqes[64];

        auto issue_one = [&](size_t slot, size_t idx, size_t st_idx) -> bool {
            uint64_t ridx = row_ids[idx];
            if (ridx < tbl.lo || ridx >= tbl.hi) return false;
            size_t abs_off = tbl.data_off + (size_t)(ridx - tbl.lo) * tbl.row_bytes;
            size_t off = tbl.is_direct ? (abs_off & ~4095ull) : abs_off;
            rel[slot] = abs_off - off;
            size_t len = tbl.is_direct ? ((rel[slot] + tbl.row_bytes + 4095ull) & ~4095ull) : tbl.row_bytes;
            if (len > kUringSlotBytes) return false;
            uint8_t* buf = slab + slot * kUringSlotBytes;
            struct io_uring_sqe* sqe = ::io_uring_get_sqe(ring);
            if (!sqe) return false;
            ::io_uring_prep_read(sqe, use_fixed_fd ? 0 : tbl.fd, buf, (unsigned)len, (uint64_t)off);
            if (use_fixed_fd) sqe->flags |= IOSQE_FIXED_FILE;
            ::io_uring_sqe_set_data64(sqe, (uint64_t)slot);
            slot_idx[slot] = idx;
            slot_stage[slot] = st_idx;
            ++inflight;
            return true;
        };

        while (next_i < count || inflight > 0) {
            while (next_i < count && free_top > 0) {
                size_t slot = free_slots[--free_top];
                if (!issue_one(slot, idxs[next_i], stage_idxs ? stage_idxs[next_i] : next_i)) {
                    free_slots[free_top++] = slot;
                    break;
                }
                ++next_i;
            }
            if (::io_uring_sq_ready(ring) > 0u) {
                unsigned wait_nr = (inflight > 0 && ::io_uring_cq_ready(ring) == 0u) ? 1u : 0u;
                while (::io_uring_sq_ready(ring) > 0u) {
                    int sub = wait_nr > 0u
                        ? ::io_uring_submit_and_wait(ring, wait_nr)
                        : ::io_uring_submit(ring);
                    if (sub == -EINTR) continue;
                    if (sub < 0) return false;
                    wait_nr = 0u;
                }
            }
            if (inflight == 0) break;
            unsigned n_got = ::io_uring_peek_batch_cqe(ring, cqes, 64);
            if (n_got == 0) {
                struct io_uring_cqe* cqe = nullptr;
                int rc = ::io_uring_wait_cqe(ring, &cqe);
                if (rc == -EINTR) continue;
                if (rc < 0 || !cqe) return false;
                cqes[0] = cqe;
                n_got = 1;
            }
            for (unsigned c = 0; c < n_got; ++c) {
                size_t slot = (size_t)::io_uring_cqe_get_data64(cqes[c]);
                int res = cqes[c]->res;
                ::io_uring_cqe_seen(ring, cqes[c]);
                --inflight;
                if (slot < max_slots) {
                    size_t need = rel[slot] + tbl.row_bytes;
                    if (res < (int)need) return false;
                    size_t idx = slot_idx[slot];
                    const uint8_t* rp = slab + slot * kUringSlotBytes + rel[slot];
                    if (raw_stage) {
                        std::memcpy(raw_stage + slot_stage[slot] * raw_stride, rp, tbl.row_bytes);
                    }
                    dequant_fp8_e4m3_ue8m0_row_t(rp, rp + row_elems, out_buf + idx * row_elems, row_elems);
                    free_slots[free_top++] = slot;
                }
            }
        }
        return true;
    }

    template <typename OutT>
    bool read_packed_rows_uring_t(const PackedLayerTable& tbl, const uint64_t* row_ids,
                                  const std::vector<size_t>& uniq_first, OutT* out_buf,
                                  uint8_t* raw_stage, size_t raw_stride, size_t row_elems) {
        if (tbl.fd < 0 || tbl.row_elems != row_elems || tbl.row_bytes > 4096u) return false;
        if (uniq_first.size() >= 512u) {
            scratch_order_.resize(uniq_first.size());
            for (size_t i = 0; i < uniq_first.size(); ++i) scratch_order_[i] = i;
            std::sort(scratch_order_.begin(), scratch_order_.end(), [&](size_t a, size_t b) {
                return row_ids[uniq_first[a]] < row_ids[uniq_first[b]];
            });
            scratch_sorted_idxs_.resize(uniq_first.size());
            for (size_t i = 0; i < uniq_first.size(); ++i) scratch_sorted_idxs_[i] = uniq_first[scratch_order_[i]];
            if (!uring_pool_) uring_pool_ = std::make_unique<UringWorkerPool>();
            std::atomic<bool> all_ok{true};
            std::mutex err_mu;
            std::exception_ptr first_err;
            uring_pool_->run([&](size_t w, struct io_uring* r, uint8_t* slab, int& reg_fd) -> bool {
                if (!r || !slab) {
                    all_ok.store(false, std::memory_order_relaxed);
                    return false;
                }
                if (reg_fd != tbl.fd) {
                    if (reg_fd >= 0) {
                        ::io_uring_unregister_files(r);
                        reg_fd = -1;
                    }
                    int fds[1] = { tbl.fd };
                    if (::io_uring_register_files(r, fds, 1) == 0) {
                        reg_fd = tbl.fd;
                    }
                }
                bool use_fixed = (reg_fd == tbl.fd && reg_fd >= 0);
                size_t b = w * scratch_sorted_idxs_.size() / UringWorkerPool::kWorkers;
                size_t e = (w + 1) * scratch_sorted_idxs_.size() / UringWorkerPool::kWorkers;
                try {
                    bool ok = read_packed_slice_uring_t(r, slab, UringWorkerPool::kWorkerSlots * 2u, tbl, row_ids,
                                                        scratch_sorted_idxs_.data() + b, scratch_order_.data() + b, e - b,
                                                        out_buf, raw_stage, raw_stride, row_elems, use_fixed);
                    if (!ok) all_ok.store(false, std::memory_order_relaxed);
                    return ok;
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                    all_ok.store(false, std::memory_order_relaxed);
                    return false;
                }
            });
            if (first_err) std::rethrow_exception(first_err);
            return all_ok.load();
        }
        if (!ensure_uring()) return false;
        auto teardown_ring = [&]() {
            if (ring_ok_) {
                ::io_uring_queue_exit(&ring_);
                ring_ok_ = false;
            }
        };
        if (!read_packed_slice_uring_t(&ring_, uring_slab_, kUringBatch * 2u, tbl, row_ids,
                                       uniq_first.data(), nullptr, uniq_first.size(),
                                       out_buf, raw_stage, raw_stride, row_elems)) {
            teardown_ring();
            return false;
        }
        return true;
    }
#endif

    static uint64_t pack_st_key(int layer_id, uint64_t row_idx) {
        return ((uint64_t)(uint16_t)layer_id << 48) | (row_idx & 0x0000FFFFFFFFFFFFULL);
    }

    template <typename OutT>
    void read_st_row_uncached_t(const StLayerTable& tbl, uint64_t row_idx, OutT* out_buf,
                                size_t row_elems, uint8_t* raw_dst = nullptr) const {
        if (tbl.row_elems != row_elems) {
            throw std::runtime_error("Engram safetensors row width mismatch for " + tbl.w_name);
        }
        if (row_idx >= tbl.nrows) {
            throw std::runtime_error("Engram safetensors row index out of bounds for " + tbl.w_name);
        }
        uint8_t wbuf[512];
        uint8_t sbuf[32];
        std::vector<uint8_t> wvec, svec;
        uint8_t* wp = raw_dst ? raw_dst : wbuf;
        uint8_t* sp = raw_dst ? (raw_dst + row_elems) : sbuf;
        if (!raw_dst) {
            if (row_elems > sizeof(wbuf)) { wvec.resize(row_elems); wp = wvec.data(); }
            if (tbl.scale_elems > sizeof(sbuf)) { svec.resize(tbl.scale_elems); sp = svec.data(); }
        }
        tbl.w_shard->read_abs_slice(tbl.w_abs_off + (size_t)row_idx * row_elems, wp, row_elems);
        tbl.s_shard->read_abs_slice(tbl.s_abs_off + (size_t)row_idx * tbl.scale_elems, sp, tbl.scale_elems);
        dequant_fp8_e4m3_ue8m0_row_t(wp, sp, out_buf, row_elems);
    }

    void close_packed() noexcept {
#ifdef WARPGRID_HAS_IO_URING
        uring_pool_.reset();
#endif
#ifndef _WIN32
        for (auto& kv : packed_layers_) {
            if (kv.second.fd >= 0) {
                ::close(kv.second.fd);
                kv.second.fd = -1;
            }
        }
#endif
        packed_layers_.clear();
        is_packed_ = false;
        is_sharded_ = false;
    }

    template <typename OutT>
    void read_packed_row_uncached_t(const PackedLayerTable& tbl, uint64_t row_idx, OutT* out_buf,
                                    size_t row_elems, uint8_t* raw_dst = nullptr) const {
        if (tbl.row_elems != row_elems) {
            throw std::runtime_error("Engram packed row width mismatch");
        }
        if (row_idx < tbl.lo || row_idx >= tbl.hi) {
            std::memset(out_buf, 0, row_elems * sizeof(OutT));
            return;
        }
        size_t abs_off = tbl.data_off + (size_t)(row_idx - tbl.lo) * tbl.row_bytes;
        uint8_t rbuf[544] = {};
        std::vector<uint8_t> rvec;
        uint8_t* rp = raw_dst ? raw_dst : rbuf;
        if (!raw_dst && tbl.row_bytes > sizeof(rbuf)) {
            rvec.resize(tbl.row_bytes);
            rp = rvec.data();
        }
#ifndef _WIN32
        if (tbl.is_direct && tbl.row_bytes <= 4096u) {
            size_t aligned_off = abs_off & ~4095ull;
            size_t rel = abs_off - aligned_off;
            size_t aligned_len = (rel + tbl.row_bytes + 4095ull) & ~4095ull;
            alignas(4096) uint8_t dbuf[8192];
            if (aligned_len <= sizeof(dbuf)) {
                ssize_t r = ::pread(tbl.fd, dbuf, aligned_len, static_cast<off_t>(aligned_off));
                if (r >= (ssize_t)(rel + tbl.row_bytes)) {
                    std::memcpy(rp, dbuf + rel, tbl.row_bytes);
                    dequant_fp8_e4m3_ue8m0_row_t(rp, rp + row_elems, out_buf, row_elems);
                    return;
                }
            }
        }
        size_t got = 0;
        while (got < tbl.row_bytes) {
            ssize_t r = ::pread(tbl.fd, rp + got, tbl.row_bytes - got, static_cast<off_t>(abs_off + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error("Engram packed pread failed");
            got += (size_t)r;
        }
        dequant_fp8_e4m3_ue8m0_row_t(rp, rp + row_elems, out_buf, row_elems);
#else
        (void)abs_off;
        throw std::runtime_error("Packed Engram tables are not supported on Windows");
#endif
    }

    template <typename OutT>
    void lookup_layer_rows_parallel_packed_t(int layer_id, const uint64_t* row_ids, size_t count,
                                             OutT* out_buf, size_t row_elems) {
        auto lit = packed_layers_.find(layer_id);
        if (lit == packed_layers_.end()) {
            throw std::runtime_error("Missing packed Engram table for layer " + std::to_string(layer_id));
        }
        const auto& tbl = lit->second;
        if (tbl.row_elems != row_elems) {
            throw std::runtime_error("Engram packed row width mismatch for layer " + std::to_string(layer_id));
        }
        if (max_cached_rows_ > 0) {
            st_cache_.ensure(max_cached_rows_, row_elems, tbl.scale_elems);
        }
        scratch_uniq_first_.clear();
        scratch_dup_copies_.clear();
        if (scratch_uniq_first_.capacity() < count) scratch_uniq_first_.reserve(count);
        size_t ht_need = 16u;
        while (ht_need < count * 2u) ht_need <<= 1;
        if (scratch_seen_gen_.size() < ht_need) {
            scratch_seen_keys_.assign(ht_need, 0u);
            scratch_seen_vals_.assign(ht_need, 0u);
            scratch_seen_gen_.assign(ht_need, 0u);
            scratch_gen_ = 0u;
        }
        if (++scratch_gen_ == 0u) {
            std::fill(scratch_seen_gen_.begin(), scratch_seen_gen_.end(), 0u);
            scratch_gen_ = 1u;
        }
        const size_t ht_mask = scratch_seen_gen_.size() - 1u;
        const uint32_t cur_gen = scratch_gen_;
        for (size_t i = 0; i < count; ++i) {
            uint64_t ridx = row_ids[i];
            if (ridx >= tbl.total) {
                throw std::runtime_error("Engram packed row index out of bounds for layer " + std::to_string(layer_id));
            }
            if (ridx < tbl.lo || ridx >= tbl.hi) {
                std::memset(out_buf + i * row_elems, 0, row_elems * sizeof(OutT));
                continue;
            }
            uint64_t key = pack_st_key(layer_id, ridx);
            const uint8_t* entry = (max_cached_rows_ > 0) ? st_cache_.find(key) : nullptr;
            if (entry) {
                ++hits_;
                dequant_fp8_e4m3_ue8m0_row_t(entry, entry + row_elems, out_buf + i * row_elems, row_elems);
            } else {
                size_t b = static_cast<size_t>(StFlatCache::mix_key(ridx)) & ht_mask;
                bool found = false;
                uint32_t first_idx = 0u;
                while (scratch_seen_gen_[b] == cur_gen) {
                    if (scratch_seen_keys_[b] == ridx) {
                        found = true;
                        first_idx = scratch_seen_vals_[b];
                        break;
                    }
                    b = (b + 1u) & ht_mask;
                }
                if (!found) {
                    scratch_seen_gen_[b] = cur_gen;
                    scratch_seen_keys_[b] = ridx;
                    scratch_seen_vals_[b] = static_cast<uint32_t>(i);
                    scratch_uniq_first_.push_back(i);
                } else {
                    scratch_dup_copies_.emplace_back(i, static_cast<size_t>(first_idx));
                }
            }
        }
        auto& uniq_first = scratch_uniq_first_;
        auto& dup_copies = scratch_dup_copies_;
        if (uniq_first.empty()) return;
        misses_ += uniq_first.size();
        const bool want_cache = (max_cached_rows_ > 0 && uniq_first.size() <= max_cached_rows_);
        const size_t raw_stride = tbl.row_bytes;
        uint8_t* raw_ptr = nullptr;
        if (want_cache) {
            size_t need = uniq_first.size() * raw_stride;
            if (raw_stage_.size() < need) raw_stage_.resize(need);
            raw_ptr = raw_stage_.data();
        }
        bool done_uring = false;
#ifdef WARPGRID_HAS_IO_URING
        done_uring = read_packed_rows_uring_t(tbl, row_ids, uniq_first, out_buf, raw_ptr, raw_stride, row_elems);
#endif
        if (!done_uring) {
            if (!pool_) pool_ = std::make_unique<StPool>();
            std::mutex err_mu;
            std::exception_ptr first_err;
            pool_->run(uniq_first.size(), [&](size_t begin, size_t end) {
                try {
                    for (size_t k = begin; k < end; ++k) {
                        size_t idx = uniq_first[k];
                        uint8_t* rd = raw_ptr ? (raw_ptr + k * raw_stride) : nullptr;
                        read_packed_row_uncached_t(tbl, row_ids[idx], out_buf + idx * row_elems, row_elems, rd);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
            if (first_err) std::rethrow_exception(first_err);
        }
        for (const auto& dc : dup_copies) {
            std::memcpy(out_buf + dc.first * row_elems, out_buf + dc.second * row_elems, row_elems * sizeof(OutT));
        }
        if (want_cache) {
            for (size_t k = 0; k < uniq_first.size(); ++k) {
                uint64_t key = pack_st_key(layer_id, row_ids[uniq_first[k]]);
                const uint8_t* rd = raw_ptr + k * raw_stride;
                st_cache_.put(key, rd, rd + row_elems);
            }
        }
    }

public:
    void open(const std::string& path, size_t max_cached_rows = 4096) {
        clear_cache();
        max_cached_rows_ = max_cached_rows;
        st_shards_.clear();
        st_layers_.clear();
        is_safetensors_ = false;
        close_packed();
        std::error_code ec;
        if (std::filesystem::is_directory(path, ec)) {
            namespace fs = std::filesystem;
            const fs::path dir_path(path);
            const fs::path manifest_path = dir_path / "engram-manifest.json";
            if (fs::is_regular_file(manifest_path, ec)) {
#ifdef _WIN32
                throw std::runtime_error("Packed Engram tables are not supported on Windows");
#else
                std::ifstream mf(manifest_path);
                if (!mf) {
                    throw std::runtime_error("Failed to open Engram manifest: " + manifest_path.string());
                }
                std::string mtext((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
                auto root = json::parse(mtext);
                if (!root.is_object() ||
                    !root.contains("format") || root["format"].as_str() != "dsv41-engram-manifest" ||
                    !root.contains("version") || root["version"].as_i64(0) != 1 ||
                    !root.contains("tables") || !root["tables"].is_array()) {
                    throw std::runtime_error("Invalid engram-manifest.json in " + path);
                }
                int64_t values_i = root.contains("values") ? root["values"].as_i64(0) : 0;
                int64_t row_bytes_i = root.contains("row_bytes") ? root["row_bytes"].as_i64(0) : 0;
                if (values_i <= 0 || (values_i % 32) != 0 || row_bytes_i != values_i + values_i / 32) {
                    throw std::runtime_error("Invalid row geometry in engram-manifest.json: " + path);
                }
                const size_t row_elems = static_cast<size_t>(values_i);
                const size_t scale_elems = row_elems / 32u;
                const size_t row_bytes = static_cast<size_t>(row_bytes_i);
                const fs::path canon_dir = fs::weakly_canonical(dir_path, ec);
                if (ec) {
                    throw std::runtime_error("Failed to canonicalize Engram directory: " + path);
                }
                bool any_sharded = false;
                try {
                    for (const auto& entry : root["tables"].arr) {
                        if (!entry.is_object() || !entry.contains("layer") || !entry.contains("file") ||
                            !entry.contains("lo") || !entry.contains("hi") || !entry.contains("total")) {
                            throw std::runtime_error("Malformed table entry in engram-manifest.json: " + path);
                        }
                        int lid = static_cast<int>(entry["layer"].as_i64(-1));
                        std::string rel = entry["file"].as_str();
                        int64_t lo_i = entry["lo"].as_i64(-1);
                        int64_t hi_i = entry["hi"].as_i64(-1);
                        int64_t total_i = entry["total"].as_i64(-1);
                        if (lid < 0 || rel.empty() || lo_i < 0 || hi_i < lo_i || total_i <= 0 || hi_i > total_i) {
                            throw std::runtime_error("Invalid table range in engram-manifest.json: " + path);
                        }
                        fs::path rel_p(rel);
                        if (rel_p.is_absolute()) {
                            throw std::runtime_error("Absolute shard path rejected in Engram manifest: " + rel);
                        }
                        for (const auto& part : rel_p) {
                            if (part == "..") {
                                throw std::runtime_error("Path traversal rejected in Engram manifest: " + rel);
                            }
                        }
                        fs::path sp = dir_path / rel_p;
                        fs::path canon_sp = fs::weakly_canonical(sp, ec);
                        if (ec) {
                            throw std::runtime_error("Failed to canonicalize Engram packed file: " + rel);
                        }
                        auto dir_it = canon_dir.begin();
                        auto sp_it = canon_sp.begin();
                        bool inside = true;
                        for (; dir_it != canon_dir.end(); ++dir_it, ++sp_it) {
                            if (sp_it == canon_sp.end() || *dir_it != *sp_it) {
                                inside = false;
                                break;
                            }
                        }
                        if (!inside) {
                            throw std::runtime_error("Escaping shard path rejected in Engram manifest: " + rel);
                        }
                        bool is_dir = false;
                        int fd = -1;
#ifdef __linux__
                        fd = ::open(canon_sp.c_str(), O_RDONLY | O_DIRECT);
                        if (fd >= 0) {
                            is_dir = true;
                        } else {
                            fd = ::open(canon_sp.c_str(), O_RDONLY);
                            if (fd >= 0) ::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
                        }
#else
                        fd = ::open(canon_sp.c_str(), O_RDONLY);
#endif
                        if (fd < 0) {
                            throw std::runtime_error("Failed to open packed Engram file: " + canon_sp.string());
                        }
                        struct stat st_buf{};
                        uint64_t need_bytes = static_cast<uint64_t>(hi_i - lo_i) * static_cast<uint64_t>(row_bytes);
                        if (::fstat(fd, &st_buf) != 0 || !S_ISREG(st_buf.st_mode)) {
                            ::close(fd);
                            throw std::runtime_error("Packed Engram file invalid: " + canon_sp.string());
                        }
                        size_t data_off = 0u;
                        if (static_cast<uint64_t>(st_buf.st_size) >= 4096ull) {
                            alignas(4096) uint8_t hdr_buf[4096];
                            ssize_t hr = ::pread(fd, hdr_buf, sizeof(hdr_buf), 0);
                            if (hr >= 8 && std::memcmp(hdr_buf, "DSV1EN41", 8) == 0) {
                                data_off = 4096u;
                            }
                        }
                        if (static_cast<uint64_t>(st_buf.st_size) < static_cast<uint64_t>(data_off) + need_bytes) {
                            ::close(fd);
                            throw std::runtime_error("Packed Engram file truncated or invalid: " + canon_sp.string());
                        }
                        PackedLayerTable pt{};
                        pt.fd = fd;
                        pt.is_direct = is_dir;
                        pt.lo = static_cast<uint64_t>(lo_i);
                        pt.hi = static_cast<uint64_t>(hi_i);
                        pt.total = static_cast<uint64_t>(total_i);
                        pt.data_off = data_off;
                        pt.row_bytes = row_bytes;
                        pt.row_elems = row_elems;
                        pt.scale_elems = scale_elems;
                        if (pt.lo > 0u || pt.hi < pt.total) any_sharded = true;
                        auto prev = packed_layers_.find(lid);
                        if (prev != packed_layers_.end() && prev->second.fd >= 0) {
                            ::close(prev->second.fd);
                        }
                        packed_layers_[lid] = pt;
                    }
                    if (packed_layers_.empty()) {
                        throw std::runtime_error("No packed Engram tables in " + path);
                    }
                } catch (...) {
                    close_packed();
                    throw;
                }
                is_packed_ = true;
                is_sharded_ = any_sharded;
                return;
#endif
            }
            const fs::path index_path = dir_path / "model.safetensors.index.json";
            const std::string suffix = ".engram.embed.weight";
            const std::string scale_suffix = ".engram.embed.scale";
            std::unordered_map<std::string, const SafetensorsFile*> all_tensors;

            if (fs::is_regular_file(index_path, ec)) {
                std::ifstream idx_f(index_path);
                if (!idx_f) {
                    throw std::runtime_error("Failed to open Engram safetensors index: " + index_path.string());
                }
                std::string idx_text((std::istreambuf_iterator<char>(idx_f)), std::istreambuf_iterator<char>());
                auto root = json::parse(idx_text);
                if (!root.is_object() || !root.contains("weight_map") || !root["weight_map"].is_object()) {
                    throw std::runtime_error("Invalid model.safetensors.index.json in " + path);
                }
                const auto& wmap = root["weight_map"].obj;
                const fs::path canon_dir = fs::weakly_canonical(dir_path, ec);
                if (ec) {
                    throw std::runtime_error("Failed to canonicalize Engram directory: " + path);
                }
                std::unordered_map<std::string, const SafetensorsFile*> opened_shards;
                for (const auto& kv : wmap) {
                    const std::string& tname = kv.first;
                    bool is_w = tname.size() > suffix.size() &&
                                tname.compare(tname.size() - suffix.size(), suffix.size(), suffix) == 0;
                    bool is_s = tname.size() > scale_suffix.size() &&
                                tname.compare(tname.size() - scale_suffix.size(), scale_suffix.size(), scale_suffix) == 0;
                    if (!is_w && !is_s) continue;
                    std::string rel = kv.second.as_str();
                    if (rel.empty()) continue;
                    fs::path rel_p(rel);
                    if (rel_p.is_absolute()) {
                        throw std::runtime_error("Absolute shard path rejected in Engram index: " + rel);
                    }
                    for (const auto& part : rel_p) {
                        if (part == "..") {
                            throw std::runtime_error("Path traversal rejected in Engram shard path: " + rel);
                        }
                    }
                    fs::path sp = dir_path / rel_p;
                    fs::path canon_sp = fs::weakly_canonical(sp, ec);
                    if (ec) {
                        throw std::runtime_error("Failed to canonicalize Engram shard path: " + rel);
                    }
                    auto dir_it = canon_dir.begin();
                    auto sp_it = canon_sp.begin();
                    bool inside = true;
                    for (; dir_it != canon_dir.end(); ++dir_it, ++sp_it) {
                        if (sp_it == canon_sp.end() || *dir_it != *sp_it) {
                            inside = false;
                            break;
                        }
                    }
                    if (!inside) {
                        throw std::runtime_error("Escaping shard path rejected in Engram index: " + rel);
                    }
                    auto sit = opened_shards.find(rel);
                    const SafetensorsFile* raw = nullptr;
                    if (sit == opened_shards.end()) {
                        auto sf = std::make_unique<SafetensorsFile>();
                        sf->open(canon_sp.string());
                        sf->enable_random_direct_io(canon_sp.string());
                        raw = sf.get();
                        opened_shards[rel] = raw;
                        st_shards_.push_back(std::move(sf));
                    } else {
                        raw = sit->second;
                    }
                    if (raw->has(tname)) {
                        all_tensors[tname] = raw;
                    }
                }
            } else {
                std::vector<std::string> files;
                for (const auto& ent : fs::directory_iterator(path, ec)) {
                    if (!ent.is_regular_file()) continue;
                    auto fn = ent.path().filename().string();
                    if (fn.size() > 12 && fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                        files.push_back(ent.path().string());
                    }
                }
                std::sort(files.begin(), files.end());
                for (const auto& f : files) {
                    auto sf = std::make_unique<SafetensorsFile>();
                    sf->open(f);
                    sf->enable_random_direct_io(f);
                    const SafetensorsFile* raw = sf.get();
                    for (const auto& kv : raw->all_meta()) {
                        all_tensors[kv.first] = raw;
                    }
                    st_shards_.push_back(std::move(sf));
                }
            }
            for (const auto& kv : all_tensors) {
                const std::string& name = kv.first;
                if (name.size() <= suffix.size() ||
                    name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) {
                    continue;
                }
                std::string prefix = name.substr(0, name.size() - suffix.size());
                size_t dot = prefix.rfind('.');
                if (dot == std::string::npos) continue;
                int lid = std::stoi(prefix.substr(dot + 1));
                std::string s_name = prefix + ".engram.embed.scale";
                auto sit = all_tensors.find(s_name);
                if (sit == all_tensors.end()) continue;
                const SafetensorsFile* w_sf = kv.second;
                const SafetensorsFile* s_sf = sit->second;
                const auto& wm = w_sf->info(name);
                const auto& sm = s_sf->info(s_name);
                if (wm.shape.size() != 2 || sm.shape.size() != 2) continue;
                StLayerTable tbl;
                tbl.w_shard = w_sf;
                tbl.s_shard = s_sf;
                tbl.w_name = name;
                tbl.s_name = s_name;
                tbl.nrows = (uint64_t)wm.shape[0];
                tbl.row_elems = (size_t)wm.shape[1];
                tbl.scale_elems = (size_t)sm.shape[1];
                tbl.w_abs_off = w_sf->tensor_abs_offset(name);
                tbl.s_abs_off = s_sf->tensor_abs_offset(s_name);
                st_layers_[lid] = std::move(tbl);
            }
            if (st_layers_.empty()) {
                throw std::runtime_error("No *.engram.embed.weight safetensors found in " + path);
            }
            is_safetensors_ = true;
            return;
        }
        file_.open(path, true);
    }

    bool is_open() const { return is_packed_ ? !packed_layers_.empty() : (is_safetensors_ ? !st_layers_.empty() : (file_.num_shards() > 0)); }
    bool is_safetensors() const { return is_safetensors_; }
    bool is_packed() const { return is_packed_; }
    bool is_sharded() const { return is_sharded_; }
    const GgufFile& gguf() const { return file_; }
    bool has_tensor(const std::string& name) const { return !is_safetensors_ && !is_packed_ && file_.has_tensor(name); }
    bool has_layer_table(int layer_id) const { return is_packed_ ? (packed_layers_.count(layer_id) > 0) : (st_layers_.count(layer_id) > 0); }
    const GgufTensorInfo& tensor_info(const std::string& name) const { return file_.tensor(name); }
    uint64_t cache_hits() const { return hits_; }
    uint64_t cache_misses() const { return misses_; }

    void clear_cache() {
        lru_.clear();
        index_.clear();
        st_cache_.clear();
        hits_ = 0;
        misses_ = 0;
    }

    void lookup_row(const std::string& tensor_name, uint64_t row_idx, float* out_fp32, size_t row_elems) {
        const auto& ti = file_.tensor(tensor_name);
        if (ti.dims.empty() || ti.dims[0] != row_elems) {
            throw std::runtime_error("Engram row width mismatch for " + tensor_name);
        }
        uint64_t nrows = ti.num_rows();
        if (row_idx >= nrows) {
            throw std::runtime_error("Engram row index out of bounds for " + tensor_name);
        }

        CacheKey key{tensor_name, row_idx};
        if (max_cached_rows_ > 0) {
            auto it = index_.find(key);
            if (it != index_.end()) {
                ++hits_;
                lru_.splice(lru_.begin(), lru_, it->second);
                std::memcpy(out_fp32, it->second->values.data(), row_elems * sizeof(float));
                return;
            }
        }

        ++misses_;
        size_t row_stride = ggml_row_nbytes(ti.type, ti.dims[0]);
        const uint8_t* base = file_.tensor_data(tensor_name);
        const uint8_t* row_ptr = base + (size_t)row_idx * row_stride;
        dequant_row_fp32(ti.type, row_ptr, out_fp32, row_elems);

        if (max_cached_rows_ > 0) {
            if (lru_.size() >= max_cached_rows_) {
                index_.erase(lru_.back().key);
                lru_.pop_back();
            }
            CacheEntry entry;
            entry.key = key;
            entry.values.assign(out_fp32, out_fp32 + row_elems);
            lru_.push_front(std::move(entry));
            index_[key] = lru_.begin();
        }
    }

    template <typename OutT>
    void lookup_layer_row_st_t(int layer_id, uint64_t row_idx, OutT* out_buf, size_t row_elems) {
        auto lit = st_layers_.find(layer_id);
        if (lit == st_layers_.end()) {
            throw std::runtime_error("Missing safetensors Engram table for layer " + std::to_string(layer_id));
        }
        const auto& tbl = lit->second;
        uint64_t key = pack_st_key(layer_id, row_idx);
        if (max_cached_rows_ > 0) {
            st_cache_.ensure(max_cached_rows_, row_elems, tbl.scale_elems);
            if (const uint8_t* entry = st_cache_.find(key)) {
                ++hits_;
                dequant_fp8_e4m3_ue8m0_row_t(entry, entry + row_elems, out_buf, row_elems);
                return;
            }
        }
        ++misses_;
        uint8_t raw_buf[544];
        std::vector<uint8_t> raw_vec;
        size_t stride = row_elems + tbl.scale_elems;
        uint8_t* rp = raw_buf;
        if (stride > sizeof(raw_buf)) { raw_vec.resize(stride); rp = raw_vec.data(); }
        read_st_row_uncached_t(tbl, row_idx, out_buf, row_elems, max_cached_rows_ > 0 ? rp : nullptr);
        if (max_cached_rows_ > 0) {
            st_cache_.put(key, rp, rp + row_elems);
        }
    }

    void lookup_layer_row(int layer_id, uint64_t row_idx, float* out_fp32, size_t row_elems) {
        if (is_packed_) {
            lookup_layer_rows_parallel_packed_t(layer_id, &row_idx, 1, out_fp32, row_elems);
            return;
        }
        if (!is_safetensors_) {
            lookup_row("per_layer_token_embd.weight", row_idx, out_fp32, row_elems);
            return;
        }
        lookup_layer_row_st_t(layer_id, row_idx, out_fp32, row_elems);
    }

    template <typename OutT>
    void lookup_layer_rows_parallel_st_t(int layer_id, const uint64_t* row_ids, size_t count,
                                         OutT* out_buf, size_t row_elems) {
        if (count < 4) {
            for (size_t i = 0; i < count; ++i) {
                lookup_layer_row_st_t(layer_id, row_ids[i], out_buf + i * row_elems, row_elems);
            }
            return;
        }
        auto lit = st_layers_.find(layer_id);
        if (lit == st_layers_.end()) {
            throw std::runtime_error("Missing safetensors Engram table for layer " + std::to_string(layer_id));
        }
        const auto& tbl = lit->second;
        if (max_cached_rows_ > 0) {
            st_cache_.ensure(max_cached_rows_, row_elems, tbl.scale_elems);
        }
        std::vector<size_t> uniq_first;
        std::vector<std::pair<size_t, size_t>> dup_copies;
        std::unordered_map<uint64_t, size_t> seen_miss;
        uniq_first.reserve(count);
        seen_miss.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            uint64_t key = pack_st_key(layer_id, row_ids[i]);
            const uint8_t* entry = (max_cached_rows_ > 0) ? st_cache_.find(key) : nullptr;
            if (entry) {
                ++hits_;
                dequant_fp8_e4m3_ue8m0_row_t(entry, entry + row_elems, out_buf + i * row_elems, row_elems);
            } else {
                auto [sit, inserted] = seen_miss.emplace(row_ids[i], i);
                if (inserted) {
                    uniq_first.push_back(i);
                } else {
                    dup_copies.emplace_back(i, sit->second);
                }
            }
        }
        if (uniq_first.empty()) return;
        misses_ += uniq_first.size();
        const bool want_cache = (max_cached_rows_ > 0 && uniq_first.size() <= max_cached_rows_);
        const size_t raw_stride = row_elems + tbl.scale_elems;
        uint8_t* raw_ptr = nullptr;
        if (want_cache) {
            size_t need = uniq_first.size() * raw_stride;
            if (raw_stage_.size() < need) raw_stage_.resize(need);
            raw_ptr = raw_stage_.data();
        }
        bool done_uring = false;
#ifdef WARPGRID_HAS_IO_URING
        done_uring = read_st_rows_uring_t(tbl, row_ids, uniq_first, out_buf, raw_ptr, raw_stride, row_elems);
#endif
        if (!done_uring) {
            if (!pool_) pool_ = std::make_unique<StPool>();
            std::mutex err_mu;
            std::exception_ptr first_err;
            pool_->run(uniq_first.size(), [&](size_t begin, size_t end) {
                try {
                    for (size_t k = begin; k < end; ++k) {
                        size_t idx = uniq_first[k];
                        uint8_t* rd = raw_ptr ? (raw_ptr + k * raw_stride) : nullptr;
                        read_st_row_uncached_t(tbl, row_ids[idx], out_buf + idx * row_elems, row_elems, rd);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
            if (first_err) std::rethrow_exception(first_err);
        }
        for (const auto& dc : dup_copies) {
            std::memcpy(out_buf + dc.first * row_elems, out_buf + dc.second * row_elems, row_elems * sizeof(OutT));
        }
        if (want_cache) {
            for (size_t k = 0; k < uniq_first.size(); ++k) {
                uint64_t key = pack_st_key(layer_id, row_ids[uniq_first[k]]);
                const uint8_t* rd = raw_ptr + k * raw_stride;
                st_cache_.put(key, rd, rd + row_elems);
            }
        }
    }

    void lookup_layer_rows_parallel(int layer_id, const uint64_t* row_ids, size_t count,
                                    float* out_fp32, size_t row_elems) {
        if (is_packed_) {
            lookup_layer_rows_parallel_packed_t(layer_id, row_ids, count, out_fp32, row_elems);
            return;
        }
        if (!is_safetensors_) {
            for (size_t i = 0; i < count; ++i) {
                lookup_layer_row(layer_id, row_ids[i], out_fp32 + i * row_elems, row_elems);
            }
            return;
        }
        lookup_layer_rows_parallel_st_t(layer_id, row_ids, count, out_fp32, row_elems);
    }

    void lookup_layer_rows_parallel_bf16(int layer_id, const uint64_t* row_ids, size_t count,
                                         uint16_t* out_bf16, size_t row_elems) {
        if (is_packed_) {
            lookup_layer_rows_parallel_packed_t(layer_id, row_ids, count, out_bf16, row_elems);
            return;
        }
        if (!is_safetensors_) {
            std::vector<float> tmp(row_elems);
            for (size_t i = 0; i < count; ++i) {
                lookup_layer_row(layer_id, row_ids[i], tmp.data(), row_elems);
                uint16_t* dp = out_bf16 + i * row_elems;
                for (size_t c = 0; c < row_elems; ++c) {
                    uint32_t u = 0;
                    std::memcpy(&u, &tmp[c], 4);
                    dp[c] = static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                }
            }
            return;
        }
        lookup_layer_rows_parallel_st_t(layer_id, row_ids, count, out_bf16, row_elems);
    }

    void lookup_two_layers_parallel(int layer0, const uint64_t* rows0, float* out0,
                                    int layer1, const uint64_t* rows1, float* out1,
                                    size_t count, size_t row_elems) {
        if (!is_safetensors_ || count < 2) {
            lookup_layer_rows_parallel(layer0, rows0, count, out0, row_elems);
            lookup_layer_rows_parallel(layer1, rows1, count, out1, row_elems);
            return;
        }
        auto l0 = st_layers_.find(layer0);
        auto l1 = st_layers_.find(layer1);
        if (l0 == st_layers_.end() || l1 == st_layers_.end()) {
            lookup_layer_rows_parallel(layer0, rows0, count, out0, row_elems);
            lookup_layer_rows_parallel(layer1, rows1, count, out1, row_elems);
            return;
        }
        const StLayerTable* tbls[2] = {&l0->second, &l1->second};
        int lids[2] = {layer0, layer1};
        const uint64_t* rids[2] = {rows0, rows1};
        float* outs[2] = {out0, out1};
        if (max_cached_rows_ > 0) {
            st_cache_.ensure(max_cached_rows_, row_elems, tbls[0]->scale_elems);
        }

        std::vector<size_t> uniq_first[2];
        std::vector<std::pair<size_t, size_t>> dup_copies[2];
        for (int s = 0; s < 2; ++s) {
            std::unordered_map<uint64_t, size_t> seen_miss;
            uniq_first[s].reserve(count);
            seen_miss.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                uint64_t key = pack_st_key(lids[s], rids[s][i]);
                const uint8_t* entry = (max_cached_rows_ > 0) ? st_cache_.find(key) : nullptr;
                if (entry) {
                    ++hits_;
                    dequant_fp8_e4m3_ue8m0_row(entry, entry + row_elems, outs[s] + i * row_elems, row_elems);
                } else {
                    auto [sit, inserted] = seen_miss.emplace(rids[s][i], i);
                    if (inserted) {
                        uniq_first[s].push_back(i);
                    } else {
                        dup_copies[s].emplace_back(i, sit->second);
                    }
                }
            }
        }
        size_t n0 = uniq_first[0].size();
        size_t total_misses = n0 + uniq_first[1].size();
        if (total_misses == 0) return;
        misses_ += total_misses;
        const bool want_cache = (max_cached_rows_ > 0 && total_misses <= max_cached_rows_);
        const size_t raw_stride = row_elems + tbls[0]->scale_elems;
        uint8_t* raw_ptr = nullptr;
        if (want_cache) {
            size_t need = total_misses * raw_stride;
            if (raw_stage_.size() < need) raw_stage_.resize(need);
            raw_ptr = raw_stage_.data();
        }
        bool done_uring = false;
#ifdef WARPGRID_HAS_IO_URING
        std::vector<StMissReq> all_reqs;
        all_reqs.reserve(total_misses);
        for (size_t k = 0; k < total_misses; ++k) {
            int s = (k < n0) ? 0 : 1;
            size_t idx = uniq_first[s][s == 0 ? k : (k - n0)];
            uint8_t* rd = raw_ptr ? (raw_ptr + k * raw_stride) : nullptr;
            all_reqs.push_back(StMissReq{tbls[s], rids[s][idx], outs[s] + idx * row_elems, rd});
        }
        done_uring = read_st_misses_uring(all_reqs, row_elems);
#endif
        if (!done_uring) {
            if (!pool_) pool_ = std::make_unique<StPool>();
            std::mutex err_mu;
            std::exception_ptr first_err;
            pool_->run(total_misses, [&](size_t begin, size_t end) {
                try {
                    for (size_t k = begin; k < end; ++k) {
                        int s = (k < n0) ? 0 : 1;
                        size_t idx = uniq_first[s][s == 0 ? k : (k - n0)];
                        uint8_t* rd = raw_ptr ? (raw_ptr + k * raw_stride) : nullptr;
                        read_st_row_uncached_t(*tbls[s], rids[s][idx], outs[s] + idx * row_elems, row_elems, rd);
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!first_err) first_err = std::current_exception();
                }
            });
            if (first_err) std::rethrow_exception(first_err);
        }
        for (int s = 0; s < 2; ++s) {
            for (const auto& dc : dup_copies[s]) {
                std::memcpy(outs[s] + dc.first * row_elems, outs[s] + dc.second * row_elems, row_elems * sizeof(float));
            }
        }
        if (want_cache) {
            for (size_t k = 0; k < total_misses; ++k) {
                int s = (k < n0) ? 0 : 1;
                size_t idx = uniq_first[s][s == 0 ? k : (k - n0)];
                uint64_t key = pack_st_key(lids[s], rids[s][idx]);
                const uint8_t* rd = raw_ptr + k * raw_stride;
                st_cache_.put(key, rd, rd + row_elems);
            }
        }
    }

    void run_prefetch_async(std::function<void()> fn) {
        wait_prefetch();
        if (!prefetch_worker_.joinable()) {
            prefetch_stop_ = false;
            prefetch_worker_ = std::thread([this]() {
                while (true) {
                    std::function<void()> task;
                    {
                        std::unique_lock<std::mutex> lk(prefetch_mu_);
                        prefetch_cv_work_.wait(lk, [&]() { return prefetch_stop_ || prefetch_busy_; });
                        if (prefetch_stop_ && !prefetch_busy_) return;
                        task = std::move(prefetch_fn_);
                    }
                    try {
                        if (task) task();
                    } catch (...) {
                        std::lock_guard<std::mutex> lk(prefetch_mu_);
                        async_err_ = std::current_exception();
                    }
                    {
                        std::lock_guard<std::mutex> lk(prefetch_mu_);
                        prefetch_busy_ = false;
                    }
                    prefetch_cv_done_.notify_one();
                }
            });
        }
        {
            std::lock_guard<std::mutex> lk(prefetch_mu_);
            async_err_ = nullptr;
            prefetch_fn_ = std::move(fn);
            prefetch_busy_ = true;
        }
        prefetch_cv_work_.notify_one();
    }

    void prefetch_layer_rows_async(int layer_id, std::vector<uint64_t> row_ids,
                                   float* out_fp32, size_t row_elems) {
        run_prefetch_async([this, layer_id, rows = std::move(row_ids), out_fp32, row_elems]() {
            lookup_layer_rows_parallel(layer_id, rows.data(), rows.size(), out_fp32, row_elems);
        });
    }

    void prefetch_layer_rows_async_bf16(int layer_id, std::vector<uint64_t> row_ids,
                                        uint16_t* out_bf16, size_t row_elems) {
        run_prefetch_async([this, layer_id, rows = std::move(row_ids), out_bf16, row_elems]() {
            lookup_layer_rows_parallel_bf16(layer_id, rows.data(), rows.size(), out_bf16, row_elems);
        });
    }

    void wait_prefetch() {
        std::unique_lock<std::mutex> lk(prefetch_mu_);
        prefetch_cv_done_.wait(lk, [&]() { return !prefetch_busy_; });
        if (async_err_) {
            auto e = async_err_;
            async_err_ = nullptr;
            lk.unlock();
            std::rethrow_exception(e);
        }
    }

    ~EngramTable() {
        if (prefetch_worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(prefetch_mu_);
                prefetch_stop_ = true;
            }
            prefetch_cv_work_.notify_one();
            prefetch_worker_.join();
        }
        close_packed();
#ifdef WARPGRID_HAS_IO_URING
        if (ring_ok_) {
            ::io_uring_queue_exit(&ring_);
            ring_ok_ = false;
        }
        if (uring_slab_) {
            std::free(uring_slab_);
            uring_slab_ = nullptr;
        }
#endif
    }
};

}
