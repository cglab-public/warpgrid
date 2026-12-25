#pragma once
#include <cstddef>
#include <cuda_bf16.h>

namespace ink::hy4_cuda {

/** Work buffers of `shared_attention`: `cells` scores, two BF16 weights for each of them, and queries and results of `rows` tokens. */
struct SharedAttentionBuffers {
    __nv_bfloat16* queries = nullptr;
    __nv_bfloat16* kv = nullptr;
    float* row_scale = nullptr;
    float* scores = nullptr;
    __nv_bfloat16* high = nullptr;
    __nv_bfloat16* low = nullptr;
    float* result = nullptr;
    size_t cells = 0;
    int rows = 0;
};

}
