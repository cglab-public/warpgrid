#include "models/hy4_flash/rocm/kernels.hpp"
#include "models/hy4_flash/rocm/wmma.hpp"
#include <algorithm>
#include <stdexcept>

namespace ink {
namespace hy4_rocm {

namespace {

using Bf16 = __hip_bfloat16;

/** Rows of one head that one score or value group handles. */
constexpr uint32_t kRunRows = 64u;

/** Heads that read one tile of keys or values together, one wave each. */
constexpr uint32_t kRunHeads = 4u;

/** Keys of a run, unpacked without their scales: `keys[n, stride]`, `values[d, n]`, the latent scales, and the factors that finish a score. */
struct RunKeys {
    Bf16* keys;
    Bf16* values;
    float* latent;
    float* ratio;
    float* scale;
    uint32_t n;
};

/** Unpacks the stored key at position `first + n` for every column `n` of `out`; columns at or beyond `count` become zero. */
__global__ __launch_bounds__(32) void run_unpack_kernel(
    const Hy4KvView* view_at, const RunKeys out, uint32_t first, uint32_t count, uint32_t kv_rank, uint32_t rope_dim) {
    const uint32_t stride = kv_rank + rope_dim;
    const uint32_t n = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const Hy4KvView view = *view_at;
    const uint32_t pos = first + n;
    const size_t at = static_cast<size_t>(view.cap > 0 ? pos % static_cast<uint32_t>(view.cap) : pos);
    const bool present = n < count;
    float latent = 1.0f;
    float rope = 1.0f;
    if (present && view.fp8 != nullptr) {
        latent = view.scale[2u * at];
        rope = view.scale[2u * at + 1u];
    }
    const float finish = rope > 0.0f ? rope : 1.0f;
    if (lane == 0u) {
        out.scale[n] = finish;
        out.ratio[n] = latent / finish;
        out.latent[n] = latent;
    }
    uint16_t* keys = reinterpret_cast<uint16_t*>(out.keys) + static_cast<size_t>(n) * stride;
    uint16_t* values = reinterpret_cast<uint16_t*>(out.values) + n;
    for (uint32_t d = lane; d < stride; d += 32u) {
        float v = 0.0f;
        if (present) v = view.fp8 != nullptr ? fp8_e4m3_value(view.fp8[at * stride + d]) : bf16_at(view.bf16 + at * stride + d);
        keys[d] = static_cast<uint16_t>(bf16_bits(v));
        if (d < kv_rank) values[static_cast<size_t>(d) * out.n] = keys[d];
    }
}

/** Arguments of one group of rows `[first_row, first_row + rows)` of a run of `T` rows; its scores and weights are `[heads, rows, ld_keys]`. */
struct RunArgs {
    const Bf16* q;
    RunKeys k;
    float* scores;
    Bf16* weights;
    Bf16* out;
    const float* sink;
    uint32_t T, heads, kv_rank, rope_dim, ld_out, first_row, rows, first_key, n_keys, ld_keys;
    int32_t run_pos, key_pos, window;
    float softmax_scale;
};

/** Scores up to 64 rows of `kRunHeads` heads against 64 keys. */
__global__ __launch_bounds__(kRunHeads * 32) void run_score_kernel(const RunArgs a) {
    constexpr uint32_t kBlocks = kRunRows / 16u;
    constexpr uint32_t kColumns = 4u;
    __shared__ uint4 s_w[2][kRunHeads][kColumns][16][2];
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = (threadIdx.x >> 4u) & 1u;
    const uint32_t stride = a.kv_rank + a.rope_dim;
    const uint32_t h = blockIdx.y * kRunHeads + (threadIdx.x >> 5u);
    const uint32_t n0 = blockIdx.x * 16u * kColumns;
    const bool active = h < a.heads;
    const Bf16* q = a.q + (static_cast<size_t>(h) * a.T + a.first_row) * stride;
    const Bf16* keys = a.k.keys + static_cast<size_t>(a.first_key + n0) * stride;
    uint32_t row_at[kBlocks];
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) row_at[i] = min(16u * i + row, a.rows - 1u) * stride * 2u;
    F32x8 acc[kBlocks][kColumns] = {};
    shared_weights_product<false>(s_w, keys, stride, a.n_keys - n0, stride / 16u, q, row_at, acc, active, [&](uint32_t step) {
        if (16u * step != a.kv_rank) return;
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const uint32_t n = n0 + 16u * j + row;
            const float ratio = n < a.n_keys ? a.k.ratio[a.first_key + n] : 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < kBlocks; ++i) acc[i][j] *= ratio;
        }
    });
    if (!active) return;
#pragma unroll
    for (uint32_t j = 0u; j < kColumns; ++j) {
        const uint32_t n = n0 + 16u * j + row;
        if (n >= a.n_keys) continue;
        const float scale = a.k.scale[a.first_key + n];
#pragma unroll
        for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t r = 16u * i + 2u * e + half;
                if (r < a.rows) a.scores[(static_cast<size_t>(h) * a.rows + r) * a.ld_keys + n] = acc[i][j][e] * scale;
            }
        }
    }
}

/** Turns the scores of the keys that a row may see into BF16 softmax weights times the latent scale and zeroes the others. */
__global__ __launch_bounds__(32) void run_softmax_kernel(const RunArgs a) {
    const uint32_t lane = threadIdx.x;
    const uint32_t h = blockIdx.y;
    const uint32_t r = blockIdx.x;
    const int32_t pos = a.run_pos + static_cast<int32_t>(a.first_row + r);
    const uint32_t end = static_cast<uint32_t>(pos + 1 - a.key_pos);
    const uint32_t begin = static_cast<uint32_t>(max(a.window > 0 ? pos + 1 - a.window : 0, 0) - a.key_pos);
    const size_t at = (static_cast<size_t>(h) * a.rows + r) * a.ld_keys;
    const float* p = a.scores + at;
    uint16_t* w = reinterpret_cast<uint16_t*>(a.weights + at);
    const float base = a.sink != nullptr ? a.sink[h] : -INFINITY;
    const uint32_t first = (lane - static_cast<uint32_t>(a.key_pos)) & 31u;
    float peak = base;
    for (uint32_t i = first; i < end; i += 32u) {
        if (i >= begin) peak = fmaxf(peak, p[i] * a.softmax_scale);
    }
    peak = wave_max(peak);
    uint64_t sum = 0u;
    for (uint32_t i = first; i < end; i += 32u) {
        if (i >= begin) sum += softmax_fixed(softmax_term(p[i], a.softmax_scale, peak));
    }
    const float inv = 1.0f / softmax_total(wave_sum_fixed<16>(sum), a.sink != nullptr ? expf(base - peak) : 0.0f);
    const float* latent = a.k.latent + a.first_key;
    for (uint32_t i = first; i < a.n_keys; i += 32u) {
        w[i] = i >= begin && i < end ? static_cast<uint16_t>(bf16_bits(softmax_term(p[i], a.softmax_scale, peak) * inv * latent[i])) : uint16_t{0};
    }
}

/** Sums 64 latent channels of the values for up to 64 rows of `kRunHeads` heads. */
__global__ __launch_bounds__(kRunHeads * 32) void run_value_kernel(const RunArgs a) {
    constexpr uint32_t kBlocks = kRunRows / 16u;
    constexpr uint32_t kColumns = 4u;
    __shared__ uint4 s_w[2][kRunHeads][kColumns][16][2];
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = (threadIdx.x >> 4u) & 1u;
    const uint32_t h = blockIdx.y * kRunHeads + (threadIdx.x >> 5u);
    const uint32_t d0 = blockIdx.x * 16u * kColumns;
    const bool active = h < a.heads;
    const Bf16* weights = a.weights + static_cast<size_t>(h) * a.rows * a.ld_keys;
    const Bf16* values = a.k.values + static_cast<size_t>(d0) * a.k.n + a.first_key;
    uint32_t row_at[kBlocks];
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) row_at[i] = min(16u * i + row, a.rows - 1u) * a.ld_keys * 2u;
    F32x8 acc[kBlocks][kColumns] = {};
    shared_weights_product<false>(s_w, values, a.k.n, a.kv_rank - d0, a.n_keys / 16u, weights, row_at, acc, active, [](uint32_t) {});
    if (!active) return;
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = 16u * i + 2u * e + half;
            if (r >= a.rows) break;
            Bf16* y = a.out + static_cast<size_t>(a.first_row + r) * a.ld_out + h * a.kv_rank + d0 + row;
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) store_bf16(y + 16u * j, acc[i][j][e]);
        }
    }
}

/** Rows, waves and tiles of 16 keys per wave of `run_window_kernel`, and the most keys and value channels that fit in one group. */
constexpr uint32_t kWindowRows = 32u;
constexpr uint32_t kWindowWaves = 8u;
constexpr uint32_t kWindowKeyTiles = 5u;
constexpr uint32_t kWindowKeys = 16u * kWindowKeyTiles * kWindowWaves;
constexpr uint32_t kWindowChannels = 64u * kWindowWaves;

/**
 * Does the work of the three kernels above for up to 32 rows of one head and gives the same bits. The scores stay in registers and the
 * weights in shared memory, so the rows of a group may see at most `kWindowKeys` keys together.
 */
__global__ __launch_bounds__(kWindowWaves * 32) void run_window_kernel(const RunArgs a) {
    constexpr uint32_t kBlocks = kWindowRows / 16u;
    constexpr uint32_t kColumns = 4u;
    __shared__ uint4 s_weights[kWindowRows][kWindowKeys / 8u];
    __shared__ uint64_t s_sum[kWindowWaves][kWindowRows];
    float (*s_peak)[kWindowRows] = reinterpret_cast<float (*)[kWindowRows]>(s_sum);
    const uint32_t row = threadIdx.x & 15u;
    const uint32_t half = (threadIdx.x >> 4u) & 1u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t h = blockIdx.x;
    const uint32_t r0 = blockIdx.y * kWindowRows;
    const uint32_t rows = min(kWindowRows, a.T - r0);
    const uint32_t stride = a.kv_rank + a.rope_dim;
    const int32_t pos = a.run_pos + static_cast<int32_t>(r0);
    const int32_t key_pos = max(0, pos + 1 - a.window) & ~15;
    const uint32_t first_key = static_cast<uint32_t>(key_pos - a.key_pos);
    const uint32_t n_keys = (static_cast<uint32_t>(pos - key_pos) + rows + 15u) & ~15u;
    const uint32_t n0 = wave * 16u * kWindowKeyTiles;
    const auto visible = [&](uint32_t r, uint32_t n) {
        const int32_t at = key_pos + static_cast<int32_t>(n);
        return r < rows && at <= pos + static_cast<int32_t>(r) && at > pos + static_cast<int32_t>(r) - a.window;
    };
    const Bf16* q = a.q + (static_cast<size_t>(h) * a.T + r0) * stride;
    const Bf16* keys = a.k.keys + static_cast<size_t>(first_key) * stride;
    uint32_t row_at[kBlocks];
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) row_at[i] = min(16u * i + row, rows - 1u) * stride * 2u;
    F32x8 score[kBlocks][kWindowKeyTiles] = {};
    for (uint32_t d = 0u; d < stride; d += 16u) {
        if (d == a.kv_rank) {
#pragma unroll
            for (uint32_t j = 0u; j < kWindowKeyTiles; ++j) {
                const uint32_t n = n0 + 16u * j + row;
                const float ratio = n < n_keys ? a.k.ratio[first_key + n] : 0.0f;
#pragma unroll
                for (uint32_t i = 0u; i < kBlocks; ++i) score[i][j] *= ratio;
            }
        }
        Bf16x16 x[kBlocks];
#pragma unroll
        for (uint32_t i = 0u; i < kBlocks; ++i) x[i] = load_row16<Bf16x16>(q + d, row_at[i]);
#pragma unroll
        for (uint32_t j = 0u; j < kWindowKeyTiles; ++j) {
            const uint32_t n = n0 + 16u * j;
            if (n >= n_keys) break;
            const Bf16x16 w = load_row16<Bf16x16>(keys + d, (n + row) * stride * 2u);
#pragma unroll
            for (uint32_t i = 0u; i < kBlocks; ++i) score[i][j] = wmma16(x[i], w, score[i][j]);
        }
    }
#pragma unroll
    for (uint32_t j = 0u; j < kWindowKeyTiles; ++j) {
        const uint32_t n = n0 + 16u * j + row;
        const float scale = n < n_keys ? a.k.scale[first_key + n] : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < kBlocks; ++i) score[i][j] *= scale;
    }
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = 16u * i + 2u * e + half;
            float peak = -INFINITY;
#pragma unroll
            for (uint32_t j = 0u; j < kWindowKeyTiles; ++j) {
                if (visible(r, n0 + 16u * j + row)) peak = fmaxf(peak, score[i][j][e] * a.softmax_scale);
            }
            peak = half_wave_max(peak);
            if (row == 0u) s_peak[wave][r] = peak;
        }
    }
    __syncthreads();
    const float base = a.sink != nullptr ? a.sink[h] : -INFINITY;
    float peak[kBlocks][8];
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            peak[i][e] = fmaxf(base, half_wave_max(row < kWindowWaves ? s_peak[row][16u * i + 2u * e + half] : -INFINITY));
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = 16u * i + 2u * e + half;
            uint64_t sum = 0u;
#pragma unroll
            for (uint32_t j = 0u; j < kWindowKeyTiles; ++j) {
                score[i][j][e] = visible(r, n0 + 16u * j + row) ? softmax_term(score[i][j][e], a.softmax_scale, peak[i][e]) : 0.0f;
                sum += softmax_fixed(score[i][j][e]);
            }
            sum = wave_sum_fixed<8>(sum);
            if (row == 0u) s_sum[wave][r] = sum;
        }
    }
    __syncthreads();
    float latent[kWindowKeyTiles];
#pragma unroll
    for (uint32_t j = 0u; j < kWindowKeyTiles; ++j) {
        const uint32_t n = n0 + 16u * j + row;
        latent[j] = n < n_keys ? a.k.latent[first_key + n] : 0.0f;
    }
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = 16u * i + 2u * e + half;
            const uint64_t sum = wave_sum_fixed<8>(row < kWindowWaves ? s_sum[row][r] : uint64_t{0});
            const float inv = 1.0f / softmax_total(sum, a.sink != nullptr ? expf(base - peak[i][e]) : 0.0f);
            uint16_t* weights = reinterpret_cast<uint16_t*>(s_weights[r]);
#pragma unroll
            for (uint32_t j = 0u; j < kWindowKeyTiles; ++j) {
                weights[n0 + 16u * j + row] = static_cast<uint16_t>(bf16_bits(score[i][j][e] * inv * latent[j]));
            }
        }
    }
    __syncthreads();
    const uint32_t d0 = wave * 16u * kColumns;
    if (d0 >= a.kv_rank) return;
    const Bf16* values = a.k.values + static_cast<size_t>(d0) * a.k.n + first_key;
    F32x8 acc[kBlocks][kColumns] = {};
    for (uint32_t n = 0u; n < n_keys; n += 16u) {
        Bf16x16 x[kBlocks];
#pragma unroll
        for (uint32_t i = 0u; i < kBlocks; ++i) {
            const uint4* from = s_weights[16u * i + row] + n / 8u;
            x[i] = __builtin_bit_cast(Bf16x16, (RowWords{from[0], from[1]}));
        }
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const Bf16x16 w = load_row16<Bf16x16>(values + n, (16u * j + row) * a.k.n * 2u);
#pragma unroll
            for (uint32_t i = 0u; i < kBlocks; ++i) acc[i][j] = wmma16(x[i], w, acc[i][j]);
        }
    }
#pragma unroll
    for (uint32_t i = 0u; i < kBlocks; ++i) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = 16u * i + 2u * e + half;
            if (r >= rows) break;
            Bf16* y = a.out + static_cast<size_t>(r0 + r) * a.ld_out + h * a.kv_rank + d0 + row;
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) store_bf16(y + 16u * j, acc[i][j][e]);
        }
    }
}

}

namespace {

size_t run_key_bytes(size_t columns, const Hy4MlaDims& dims) {
    return columns * (static_cast<size_t>(2 * dims.kv_rank + dims.rope_dim) * sizeof(Bf16) + 3u * sizeof(float));
}

}

size_t hy4_run_scratch_bytes(int max_keys, const Hy4MlaDims& dims) {
    return run_key_bytes((static_cast<size_t>(max_keys) + 30u) & ~size_t{15}, dims);
}

void launch_hy4_mla_attn_run(
    const Bf16* q_mla, const Hy4KvView* d_view, const float* sink, void* scratch, size_t scratch_bytes, float* scores,
    size_t scores_floats, Bf16* attn_lat, int run_pos, int T, const Hy4MlaDims& dims, int sliding_window, float softmax_scale,
    hipStream_t stream, Hy4StageHook stage) {
    if (T <= 0) return;
    if (dims.kv_rank % 64 != 0 || dims.rope_dim % 16 != 0) throw std::invalid_argument("Hy4Flash ROCm: unsupported MLA attention shape");
    const auto first_key_of = [&](int pos) { return (sliding_window > 0 ? std::max(0, pos + 1 - sliding_window) : 0) & ~15; };
    const int key0 = first_key_of(run_pos);
    const int count = run_pos + T - key0;
    const size_t columns = (static_cast<size_t>(count) + 15u) & ~size_t{15};
    if (run_key_bytes(columns, dims) > scratch_bytes) throw std::invalid_argument("Hy4Flash ROCm: attention key scratch is too small");
    const uint32_t stride = static_cast<uint32_t>(dims.kv_rank + dims.rope_dim);
    RunArgs a{};
    a.k.n = static_cast<uint32_t>(columns);
    a.k.latent = static_cast<float*>(scratch);
    a.k.ratio = a.k.latent + a.k.n;
    a.k.scale = a.k.ratio + a.k.n;
    a.k.keys = reinterpret_cast<Bf16*>(a.k.scale + a.k.n);
    a.k.values = a.k.keys + static_cast<size_t>(a.k.n) * stride;
    a.q = q_mla;
    a.scores = scores;
    a.out = attn_lat;
    a.sink = sink;
    a.T = static_cast<uint32_t>(T);
    a.heads = static_cast<uint32_t>(dims.heads);
    a.kv_rank = static_cast<uint32_t>(dims.kv_rank);
    a.rope_dim = static_cast<uint32_t>(dims.rope_dim);
    a.ld_out = dims.ld_lat > 0u ? dims.ld_lat : a.heads * a.kv_rank;
    a.run_pos = run_pos;
    a.window = sliding_window;
    a.softmax_scale = softmax_scale;
    hipLaunchKernelGGL(
        run_unpack_kernel, dim3(a.k.n), 32, 0, stream, d_view, a.k, static_cast<uint32_t>(key0), static_cast<uint32_t>(count),
        a.kv_rank, a.rope_dim);
    stage("attn_unpack");
    if (sliding_window > 0 && static_cast<uint32_t>(sliding_window) + kWindowRows + 14u <= kWindowKeys && a.kv_rank <= kWindowChannels) {
        a.key_pos = key0;
        hipLaunchKernelGGL(
            run_window_kernel, dim3(a.heads, (a.T + kWindowRows - 1u) / kWindowRows), kWindowWaves * 32u, 0, stream, a);
        stage("run_window");
        return;
    }
    for (uint32_t r = 0u; r < a.T; r += a.rows) {
        a.first_row = r;
        a.key_pos = first_key_of(run_pos + static_cast<int>(r));
        a.first_key = static_cast<uint32_t>(a.key_pos - key0);
        size_t floats = 0u;
        for (a.rows = std::min(kRunRows, a.T - r); a.rows > 0u; a.rows /= 2u) {
            a.n_keys = (static_cast<uint32_t>(run_pos + static_cast<int>(r + a.rows) - a.key_pos) + 15u) & ~15u;
            a.ld_keys = a.n_keys % 64u == 0u ? a.n_keys + 16u : a.n_keys;
            floats = static_cast<size_t>(a.heads) * a.rows * a.ld_keys;
            if (floats + floats / 2u <= scores_floats) break;
        }
        if (a.rows == 0u) throw std::invalid_argument("Hy4Flash ROCm: attention score scratch is too small");
        a.weights = reinterpret_cast<Bf16*>(scores + floats);
        const uint32_t groups = (a.heads + kRunHeads - 1u) / kRunHeads;
        hipLaunchKernelGGL(run_score_kernel, dim3((a.n_keys + 63u) / 64u, groups), kRunHeads * 32u, 0, stream, a);
        stage("run_score");
        hipLaunchKernelGGL(run_softmax_kernel, dim3(a.rows, a.heads), 32, 0, stream, a);
        stage("run_softmax");
        hipLaunchKernelGGL(run_value_kernel, dim3(a.kv_rank / 64u, groups), kRunHeads * 32u, 0, stream, a);
        stage("run_value");
    }
}

void launch_hy4_mla_absorb_and_attn(
    const Bf16* q_b, const Bf16* kv_b, Bf16* q_mla, const Hy4KvView* d_views, const float* sink, const int32_t* sparse_topk,
    void* key_scratch, size_t key_scratch_bytes, float* scores, size_t scores_floats, Bf16* attn_lat, Hy4Rows rows, int run_slot,
    int run_pos, const Hy4MlaDims& dims, int sliding_window, int sparse_k, int max_keys, float softmax_scale, hipStream_t stream,
    Hy4StageHook stage) {
    const int visible = sparse_topk == nullptr ? rows.T : std::clamp(sparse_k - run_pos, 0, rows.T);
    const int lead = run_slot >= 0 && visible > 16 ? visible : 0;
    const size_t skip = static_cast<size_t>(lead);
    const size_t heads = static_cast<size_t>(dims.heads);
    const size_t ld_q = dims.ld_q > 0u ? dims.ld_q : heads * static_cast<size_t>(dims.qk_nope + dims.rope_dim);
    const size_t ld_lat = dims.ld_lat > 0u ? dims.ld_lat : heads * static_cast<size_t>(dims.kv_rank);
    const Hy4Rows first{rows.d_pos, rows.d_slot, lead, rows.d_rope_thw};
    const Hy4Rows rest{
        rows.d_pos + skip, rows.d_slot + skip, rows.T - lead, rows.d_rope_thw != nullptr ? rows.d_rope_thw + 3u * skip : nullptr};
    Bf16* const rest_q = q_mla + skip * heads * static_cast<size_t>(dims.kv_rank + dims.rope_dim);
    launch_hy4_mla_absorb_q(q_b, kv_b, q_mla, first, dims, stream, true);
    launch_hy4_mla_absorb_q(q_b + skip * ld_q, kv_b, rest_q, rest, dims, stream);
    stage("attn_absorb");
    if (lead > 0) {
        launch_hy4_mla_attn_run(
            q_mla, d_views + run_slot, sink, key_scratch, key_scratch_bytes, scores, scores_floats, attn_lat, run_pos, lead, dims,
            sliding_window, softmax_scale, stream, stage);
    }
    launch_hy4_mla_attn(
        rest_q, d_views, sink, sparse_topk != nullptr ? sparse_topk + skip * static_cast<size_t>(sparse_k) : nullptr, scores, scores_floats,
        attn_lat + skip * ld_lat, rest, dims, sliding_window, sparse_topk != nullptr ? sparse_k : 0, max_keys, softmax_scale, stream, stage);
}

}
}
