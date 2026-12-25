#pragma once
#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/cuda/shared_attention.hpp"
#include <algorithm>
#include <cublas_v2.h>
#include <stdexcept>
#include <string>

namespace ink::hy4_cuda {

/** Sizes of an attention whose heads share one compressed KV row per position: `rank` value channels, then `rope` ones. */
struct SharedAttentionShape {
    int heads = 0;
    int rank = 0;
    int rope = 0;

    /** Channels of one row of the shared matrices, which hold the rotary part twice to keep its low bits. */
    __host__ __device__ constexpr int stride() const { return rank + 2 * rope; }
};

/** The KV rows of one slot and layer. Exactly one of `fp8` and `bf16` is set; `scale` belongs to `fp8`. */
struct SharedKvSource {
    const uint8_t* fp8 = nullptr;
    const float* scale = nullptr;
    const __nv_bfloat16* bf16 = nullptr;
    int capacity = 0;
};

/** Rounds a number of KV rows up to the step at which the matrix products of cuBLAS are fast. */
__host__ __device__ constexpr int padded_columns(int columns) {
    return (columns + kSharedColumnStep - 1) / kSharedColumnStep * kSharedColumnStep;
}

/** Splits `v` into two BF16 numbers whose sum is closer to `v` than one BF16 number. */
__device__ __forceinline__ void split_bf16(float v, __nv_bfloat16& high, __nv_bfloat16& low) {
    high = __float2bfloat16(v);
    low = __float2bfloat16(v - __bfloat162float(high));
}

/**
 * Copies one KV row per block to `out` and its factor to `out_scale`. Row `i` is position `list[i]`, or `first + i`
 * without a list. FP8 values stay exact, because the factor is applied later in FP32. The rotary part has a factor of
 * its own; it is stored relative to the factor of the row, as a high and a low BF16 part. Rows from `count` on are zero.
 */
__global__ void shared_kv_rows_kernel(
    SharedKvSource kv, const int32_t* __restrict__ list, int first, int count, __nv_bfloat16* __restrict__ out,
    float* __restrict__ out_scale, SharedAttentionShape shape) {
    const int i = blockIdx.x;
    if (i >= count) {
        for (int d = threadIdx.x; d < shape.stride(); d += blockDim.x) {
            out[static_cast<size_t>(i) * shape.stride() + d] = __float2bfloat16(0.0f);
        }
        if (threadIdx.x == 0) out_scale[i] = 1.0f;
        return;
    }
    const size_t phys = static_cast<size_t>(hy4_ring_slot(list != nullptr ? list[i] : first + i, kv.capacity));
    const size_t source = phys * static_cast<size_t>(shape.rank + shape.rope);
    __nv_bfloat16* dst = out + static_cast<size_t>(i) * shape.stride();
    const float value_scale = kv.fp8 != nullptr ? kv.scale[phys * 2u] : 1.0f;
    const float rope_scale = kv.fp8 != nullptr ? kv.scale[phys * 2u + 1u] : 1.0f;
    const float row_scale = value_scale != 0.0f ? value_scale : 1.0f;
    if (threadIdx.x == 0) out_scale[i] = row_scale;
    const auto load = [&](int d) {
        return kv.fp8 != nullptr ? hy4_fp8_e4m3_to_f32(kv.fp8[source + d]) : __bfloat162float(kv.bf16[source + d]);
    };
    for (int d = threadIdx.x; d < shape.rank; d += blockDim.x) {
        dst[d] = __float2bfloat16(value_scale != 0.0f ? load(d) : 0.0f);
    }
    const float ratio = rope_scale / row_scale;
    for (int d = threadIdx.x; d < shape.rope; d += blockDim.x) {
        split_bf16(load(shape.rank + d) * ratio, dst[shape.rank + d], dst[shape.rank + shape.rope + d]);
    }
}

/** Copies `columns` KV rows and the zero rows after them to `b`. See `shared_kv_rows_kernel`. */
inline void launch_shared_kv_rows(
    const SharedKvSource& kv, const int32_t* list, int first, int columns, const SharedAttentionBuffers& b,
    SharedAttentionShape shape, cudaStream_t stream) {
    shared_kv_rows_kernel<<<padded_columns(columns), 128, 0, stream>>>(kv, list, first, columns, b.kv, b.row_scale, shape);
}

/** Copies the queries `[rows, rank + rope]` to `[rows, stride]` with the rotary part twice. */
__global__ void shared_queries_kernel(
    const __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ out, SharedAttentionShape shape) {
    const int stride = shape.stride();
    const __nv_bfloat16* src = q + static_cast<size_t>(blockIdx.x) * (shape.rank + shape.rope);
    __nv_bfloat16* dst = out + static_cast<size_t>(blockIdx.x) * stride;
    for (int d = threadIdx.x; d < stride; d += blockDim.x) dst[d] = src[d < shape.rank + shape.rope ? d : d - shape.rope];
}

/** Which of the shared KV rows a token may read: the rows of its bit mask, or the last `window` rows up to its own. */
struct SharedColumns {
    const uint32_t* mask = nullptr;
    int mask_words = 0;
    int first_position = 0;
    int first_column = 0;
    int window = 0;
};

/**
 * FP32 softmax for token `blockIdx.x` and head `blockIdx.y` over the scores `[tokens, heads, columns]`. The learnable
 * sink takes part in the sum and has no value. Writes each weight times the factor of its KV row as two BF16 parts.
 */
__global__ void shared_softmax_kernel(
    const float* __restrict__ scores, const float* __restrict__ row_scale, const float* __restrict__ sink,
    __nv_bfloat16* __restrict__ high, __nv_bfloat16* __restrict__ low, SharedColumns shared, int columns, int heads,
    float softmax_scale) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const size_t offset = (static_cast<size_t>(t) * heads + h) * columns;
    const float* row = scores + offset;
    const uint32_t* bits = shared.mask != nullptr ? shared.mask + static_cast<size_t>(t) * shared.mask_words : nullptr;
    const int own = shared.first_position + t - shared.first_column;
    const int oldest = shared.window > 0 ? own + 1 - shared.window : 0;
    const auto allowed = [&](int c) {
        return bits != nullptr ? ((bits[c >> 5] >> (c & 31)) & 1u) != 0u : (c >= oldest && c <= own);
    };
    const auto score = [&](int c) { return row[c] * row_scale[c] * softmax_scale; };
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    __shared__ float s_buf[32];

    float peak = sink != nullptr ? sink[h] : -CUDART_INF_F;
    for (int c = threadIdx.x; c < columns; c += blockDim.x) {
        if (allowed(c)) peak = fmaxf(peak, score(c));
    }
    for (int m = 16; m > 0; m >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xFFFFFFFFu, peak, m));
    if (lane == 0) s_buf[warp] = peak;
    __syncthreads();
    for (int w = 0; w < warps; ++w) peak = fmaxf(peak, s_buf[w]);
    __syncthreads();

    float sum = (threadIdx.x == 0 && sink != nullptr) ? expf(sink[h] - peak) : 0.0f;
    for (int c = threadIdx.x; c < columns; c += blockDim.x) {
        if (allowed(c)) sum += expf(score(c) - peak);
    }
    for (int m = 16; m > 0; m >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, m);
    if (lane == 0) s_buf[warp] = sum;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < warps; ++w) total += s_buf[w];
    const float inv = total > 0.0f ? 1.0f / total : 0.0f;
    for (int c = threadIdx.x; c < columns; c += blockDim.x) {
        const float p = allowed(c) ? expf(score(c) - peak) * inv * row_scale[c] : 0.0f;
        split_bf16(p, high[offset + c], low[offset + c]);
    }
}

/** Sizes of the tables that list the KV rows of each block of `block_rows` tokens. */
struct SharedRowTables {
    int block_rows = 0;
    int words = 0;
    int max_columns = 0;

    __host__ __device__ constexpr int mask_words() const { return (max_columns + 31) / 32; }
};

/** Sets a bit for every position that a token of the block selected in `topk[tokens, selected]`. Negative entries are empty. */
__global__ void shared_mark_kernel(
    const int32_t* __restrict__ topk, uint32_t* __restrict__ marks, int selected, SharedRowTables tables) {
    const int t = blockIdx.x;
    uint32_t* bits = marks + static_cast<size_t>(t / tables.block_rows) * tables.words;
    for (int k = threadIdx.x; k < selected; k += blockDim.x) {
        const int p = topk[static_cast<size_t>(t) * selected + k];
        if (p >= 0) atomicOr(&bits[p >> 5], 1u << (p & 31));
    }
}

/**
 * Lists the marked positions of token block `blockIdx.x` in rising order and counts them. `before[w]` receives the
 * number of marked positions in the words before `w`. Positions after the first `max_columns` are counted, not listed.
 */
__global__ void shared_list_kernel(
    const uint32_t* __restrict__ marks, int32_t* __restrict__ before, int32_t* __restrict__ list,
    int32_t* __restrict__ count, SharedRowTables tables) {
    const size_t block = blockIdx.x;
    const uint32_t* bits = marks + block * tables.words;
    const int part = (tables.words + blockDim.x - 1) / blockDim.x;
    const int first = min(static_cast<int>(threadIdx.x) * part, tables.words);
    const int last = min(first + part, tables.words);
    __shared__ int s_sum[256];
    int sum = 0;
    for (int w = first; w < last; ++w) sum += __popc(bits[w]);
    s_sum[threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int total = 0;
        for (unsigned i = 0; i < blockDim.x; ++i) {
            const int n = s_sum[i];
            s_sum[i] = total;
            total += n;
        }
        count[block] = total;
    }
    __syncthreads();
    int next = s_sum[threadIdx.x];
    for (int w = first; w < last; ++w) {
        before[block * tables.words + w] = next;
        for (uint32_t rest = bits[w]; rest != 0u; rest &= rest - 1u, ++next) {
            if (next < tables.max_columns) list[block * tables.max_columns + next] = w * 32 + __ffs(rest) - 1;
        }
    }
}

/** Sets the bits of the listed columns that each token selected. `mask` must be zero. */
__global__ void shared_mask_kernel(
    const int32_t* __restrict__ topk, const uint32_t* __restrict__ marks, const int32_t* __restrict__ before,
    uint32_t* __restrict__ mask, int selected, SharedRowTables tables) {
    const size_t t = blockIdx.x;
    const size_t base = t / tables.block_rows * tables.words;
    for (int k = threadIdx.x; k < selected; k += blockDim.x) {
        const int p = topk[t * selected + k];
        if (p < 0) continue;
        const int c = before[base + (p >> 5)] + __popc(marks[base + (p >> 5)] & ((1u << (p & 31)) - 1u));
        if (c < tables.max_columns) atomicOr(&mask[t * tables.mask_words() + (c >> 5)], 1u << (c & 31));
    }
}

/** Rounds `n` FP32 numbers to BF16. */
__global__ void shared_round_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ out, size_t n) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        out[i] = __float2bfloat16(x[i]);
    }
}

/** Returns how many of `tokens` rows the buffers can hold at once for `columns` KV rows, or 0 if not even one fits. */
inline int shared_attention_rows(
    const SharedAttentionBuffers& b, SharedAttentionShape shape, int window, int tokens, int columns) {
    const auto fits = [&](int rows) {
        const int most = window > 0 ? std::min(columns, window + rows + kSharedColumnStep) : columns;
        return static_cast<size_t>(rows) * static_cast<size_t>(shape.heads) * static_cast<size_t>(padded_columns(most)) <= b.cells;
    };
    if (columns > b.kv_rows) return 0;
    int rows = std::min(tokens, b.rows);
    while (rows > 0 && !fits(rows)) rows /= 2;
    return rows;
}

/**
 * Attention of `tokens` rows of queries `[tokens, heads, rank + rope]` over the `columns` KV rows in `b.kv` as matrix
 * products of all heads at once. `launch_shared_kv_rows` fills `b.kv`. Works on blocks of tokens that fit in the buffers. Writes
 * `[tokens, heads, rank]` to `out`. Throws when one token does not fit.
 */
inline void shared_attention(
    cublasHandle_t blas, cudaStream_t stream, const __nv_bfloat16* q, __nv_bfloat16* out, const float* sink,
    SharedAttentionShape shape, SharedColumns shared, const SharedAttentionBuffers& b, int tokens, int columns, float softmax_scale) {
    const int step = shared_attention_rows(b, shape, shared.window, tokens, columns);
    if (step < 1) throw std::runtime_error("shared_attention: one token does not fit in the buffers");
    const auto check = [](cublasStatus_t s) {
        if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("shared_attention: cuBLAS error " + std::to_string(static_cast<int>(s)));
    };
    const float one = 1.0f;
    const float zero = 0.0f;
    const int stride = shape.stride();
    for (int t = 0; t < tokens; t += step) {
        const int rows = std::min(step, tokens - t);
        const int before = shared.window > 0 ? std::max(0, shared.first_position + t + 1 - shared.window - shared.first_column) : 0;
        const int skip = before / kSharedColumnStep * kSharedColumnStep;
        const int used = padded_columns(
            shared.mask != nullptr ? columns : shared.first_position + t + rows - shared.first_column - skip);
        SharedColumns part = shared;
        part.first_position += t;
        part.first_column += skip;
        if (part.mask != nullptr) part.mask += static_cast<size_t>(t) * shared.mask_words;
        const __nv_bfloat16* kv = b.kv + static_cast<size_t>(skip) * stride;
        const size_t first = static_cast<size_t>(t) * shape.heads;
        shared_queries_kernel<<<rows * shape.heads, 128, 0, stream>>>(q + first * (shape.rank + shape.rope), b.queries, shape);
        check(cublasGemmEx(
            blas, CUBLAS_OP_T, CUBLAS_OP_N, used, rows * shape.heads, stride, &one, kv, CUDA_R_16BF, stride,
            b.queries, CUDA_R_16BF, stride, &zero, b.scores, CUDA_R_32F, used,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        shared_softmax_kernel<<<dim3(rows, shape.heads), 256, 0, stream>>>(
            b.scores, b.row_scale + skip, sink, b.high, b.low, part, used, shape.heads, softmax_scale);
        for (const __nv_bfloat16* weights : {b.high, b.low}) {
            check(cublasGemmEx(
                blas, CUBLAS_OP_N, CUBLAS_OP_N, shape.rank, rows * shape.heads, used, &one, kv, CUDA_R_16BF, stride,
                weights, CUDA_R_16BF, used, weights == b.high ? &zero : &one, b.result, CUDA_R_32F, shape.rank,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        const size_t n = static_cast<size_t>(rows) * shape.heads * shape.rank;
        shared_round_kernel<<<static_cast<unsigned>(std::min<size_t>((n + 255u) / 256u, 65535u)), 256, 0, stream>>>(
            b.result, out + first * shape.rank, n);
    }
}

}
