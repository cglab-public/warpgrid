#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace ink::cuda_exl3 {

struct Exl3MoeDownDetPlan {
    bool use_det_partial = false;
    bool direct_store = false;
    uint32_t stride_rows = 0u;
    uint32_t total_rows = 0u;
    size_t elem_bytes = 0u;
    size_t need_bytes = 0u;
};

inline Exl3MoeDownDetPlan plan_exl3_moe_down_det(
    uint32_t T, uint32_t top_k, uint32_t N, uint32_t split_k,
    bool has_shexp, bool out_bf16, bool unreduced_slots,
    size_t max_prefill_bytes) noexcept {
    Exl3MoeDownDetPlan p{};
    if (T == 0u || top_k == 0u || N == 0u || split_k == 0u) return p;
    if (unreduced_slots && split_k == 1u) return p;
    const bool is_decode = (T <= 32u);
    const uint32_t slots = T * top_k;
    const uint32_t stride_rows = (is_decode && has_shexp && !unreduced_slots) ? (slots + T) : slots;
    const uint32_t total_rows = split_k * stride_rows;
    const size_t elem_bytes = (!is_decode && out_bf16) ? sizeof(uint16_t) : sizeof(float);
    const size_t need_bytes = (size_t)total_rows * (size_t)N * elem_bytes;
    p.stride_rows = stride_rows;
    p.total_rows = total_rows;
    p.elem_bytes = elem_bytes;
    p.need_bytes = need_bytes;
    if (is_decode || need_bytes <= max_prefill_bytes) {
        p.use_det_partial = true;
        p.direct_store = true;
    }
    return p;
}

inline void exl3_moe_down_reduce_f32_ref(
    const float* partial, const int32_t* topk_ids, float* out_hidden,
    uint32_t T, uint32_t top_k, uint32_t N,
    uint32_t e_start, uint32_t e_count,
    uint32_t split_k, uint32_t stride_rows, bool has_shexp) noexcept {
    const uint32_t routed_slots = T * top_k;
    for (uint32_t tok = 0u; tok < T; ++tok) {
        float* dst = out_hidden + (size_t)tok * N;
        for (uint32_t c = 0u; c < N; ++c) {
            float acc = dst[c];
            if (has_shexp) {
                uint32_t s_row = routed_slots + tok;
                for (uint32_t s = 0u; s < split_k; ++s) {
                    acc += partial[((size_t)s * stride_rows + s_row) * N + c];
                }
            }
            for (uint32_t k = 0u; k < top_k; ++k) {
                uint32_t sl = tok * top_k + k;
                int32_t e = topk_ids[sl];
                if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
                    for (uint32_t s = 0u; s < split_k; ++s) {
                        acc += partial[((size_t)s * stride_rows + sl) * N + c];
                    }
                }
            }
            dst[c] = acc;
        }
    }
}

inline void exl3_moe_down_reduce_bf16_ref(
    const uint16_t* partial, const int32_t* topk_ids, uint16_t* out_hidden,
    uint32_t T, uint32_t top_k, uint32_t N,
    uint32_t e_start, uint32_t e_count) noexcept {
    auto bf16_to_f32 = [](uint16_t h) -> float {
        uint32_t b = (uint32_t)h << 16;
        float f = 0.0f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    };
    auto f32_to_bf16 = [](float f) -> uint16_t {
        uint32_t x = 0u;
        std::memcpy(&x, &f, sizeof(x));
        if ((x & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((x >> 16) | 0x40u);
        return (uint16_t)((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16);
    };
    for (uint32_t tok = 0u; tok < T; ++tok) {
        uint16_t* dst = out_hidden + (size_t)tok * N;
        for (uint32_t c = 0u; c < N; ++c) {
            float acc = bf16_to_f32(dst[c]);
            for (uint32_t k = 0u; k < top_k; ++k) {
                uint32_t sl = tok * top_k + k;
                int32_t e = topk_ids[sl];
                if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
                    acc += bf16_to_f32(partial[(size_t)sl * N + c]);
                }
            }
            dst[c] = f32_to_bf16(acc);
        }
    }
}

}
