#pragma once
#include <cstddef>
#include <cuda_bf16.h>

namespace ink::hy4_cuda {

/** Step of the number of KV rows in a matrix product. cuBLAS needs up to four times as long for other sizes. */
inline constexpr int kSharedColumnStep = 32;

/** Work buffers of `shared_attention`: `cells` scores, two BF16 weights for each of them,
 * `kv_rows` KV rows, and queries and results of `rows` tokens. */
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
    int kv_rows = 0;
};

}
