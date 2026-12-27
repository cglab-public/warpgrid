#include <metal_stdlib>
#include "../../../metal/kernel_primitives.metal"
#include "quant_skeleton.metal"
using namespace metal;

constant uint kHy4Fitq2Code [[function_constant(21)]];
constant uint kHy4AnyCode = 0xFFFFFFFFu;
constant uint kHy4GroupCode = is_function_constant_defined(kHy4Fitq2Code) ? kHy4Fitq2Code : kHy4AnyCode;
constant uint kHy4RowsSet [[function_constant(23)]];
constant uint kHy4Rows = is_function_constant_defined(kHy4RowsSet) ? kHy4RowsSet : 0u;
constant uint kHy4KvFormat [[function_constant(22)]];
constant bool kHy4KvBf16 = is_function_constant_defined(kHy4KvFormat) && kHy4KvFormat == 1u;
constant constexpr uint kHy4MaxHc = 4u;
constant constexpr uint kHy4KvRank = 512u;
constant constexpr uint kHy4KvStride = 576u;
constant constexpr uint kHy4IdxDim = 128u;

struct Hy4IhcParams { uint T; uint hc; uint H; float magnitude; float hc_eps; float norm_eps; };
struct Hy4EmbedParams { uint T; uint hc; uint H; uint vocab; };
struct Hy4EngramNormParams { uint T; uint heads; uint D; float eps; };
struct Hy4EngramGateParams { uint T; uint hc; uint H; uint heads; float eps; };
struct Hy4KvPrepParams { uint T; uint kv_rank; uint rope_dim; uint kv_cap; uint rope_interleaved; float eps; };
struct Hy4AbsorbParams { uint T; uint heads; uint qk_nope; uint rope_dim; uint v_dim; uint kv_rank; uint rope_interleaved; };
struct Hy4SwaAttnParams { uint T; uint heads; uint kv_rank; uint rope_dim; uint kv_cap; uint window; float softmax_scale; };
struct Hy4SparseAttnParams { uint T; uint heads; uint kv_rank; uint rope_dim; uint kv_cap; uint sparse_k; float softmax_scale; };
struct Hy4UnabsorbParams { uint T; uint heads; uint qk_nope; uint v_dim; uint kv_rank; uint gated; };
struct Hy4IdxTokenParams { uint T; uint D; uint token_cap; float eps; };
struct Hy4IdxPoolParams { uint T; uint R; uint D; uint rope_dim; uint token_cap; uint max_groups; float eps; };
struct Hy4IdxScoreParams { uint T; uint heads; uint D; uint R; uint max_groups; };
struct Hy4IdxRopeParams { uint T; uint heads; uint D; uint rope_dim; };
struct Hy4IdxTopkParams { uint T; uint R; uint candidate_topk; uint max_groups; };
struct Hy4RouteParams { uint T; uint E; uint K; uint norm_topk; float scale; };
struct Hy4MoeGuParams { uint T; uint K_top; uint D; uint inter; uint dn_rot_in; float swiglu_limit; };
struct Hy4MoeMidParams { uint slots; uint inter; uint dn_rot_in; float swiglu_limit; };
struct Hy4MoeReduceParams { uint T; uint K_top; uint D; };
struct Hy4SwigluParams { uint n; float limit; };
struct Hy4FusionPrepParams { uint G; uint Q; uint H; float eps; };
struct Hy4FusionAddParams { uint G; uint Q; uint H; uint fuse012; };
struct Hy4ReuseIndexParams { uint Q; uint topk_len; uint local_window; int anchor_pos; };
struct Hy4ReuseAttnParams { uint Q; uint heads; uint kv_rank; uint rope_dim; int anchor_pos; uint reuse_k; float softmax_scale; };
struct Hy4LcPrepParams { uint G; uint H; uint vocab; float eps; };
struct Hy4LcOutParams { uint G; uint rank; uint vocab; float lc_scale; };
struct Hy4ConfidenceParams { uint G; uint H; uint rank; uint with_lc; float bias; float lc_scale; };
struct Hy4VitEmbedParams { uint rows; uint cols; uint patch_dim; uint H; uint edge; };
struct Hy4VitNormParams { uint n; uint H; float eps; };
struct Hy4VitLinearParams { uint n; uint in; uint out; };
struct Hy4VitAttnParams { uint n; uint heads; uint head_dim; uint first_query; };
struct Hy4VitSizeParams { uint n; };
struct Hy4VitGatherParams { uint rows; uint cols; uint H; uint merge; float eps; };
struct Hy4VitRowsParams { uint rows; uint cols; uint H; };
struct Hy4SpliceParams { uint T; uint hc; uint H; };
struct Hy4LinearParams { uint M; uint N; uint K; float unit; float centre; uint out_fp32; };
struct Hy4NormParams { uint T; uint H; float eps; };

/** Descriptor of one routed expert, laid out as `ink::Qwen4FitqExpertDesc`. */
struct Hy4ExpertDesc {
    ulong gu_streams_off;
    ulong gu_srow_off;
    ulong gu_osigns_off;
    uint gu_code_id;
    uint gu_W;
    float gu_unit;
    float gu_centre;
    ulong dn_streams_off;
    ulong dn_srow_off;
    ulong dn_osigns_off;
    ulong dn_isigns_off;
    uint dn_code_id;
    uint dn_W;
    float dn_unit;
    float dn_centre;
};

inline float4 hy4_load4(device const bfloat* p, uint i4) {
    return float4(reinterpret_cast<device const bfloat4*>(p)[i4]);
}

inline void hy4_store4(device bfloat* p, uint i4, float4 v) {
    reinterpret_cast<device bfloat4*>(p)[i4] = bfloat4(v);
}

/** Sums one value per thread over the threadgroup. `s` needs one slot per simdgroup and is free to reuse afterwards. */
inline float hy4_tg_sum(float v, threadgroup float* s, uint sg, uint n_sg) {
    s[sg] = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < n_sg; ++i) total += s[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float hy4_tg_max(float v, threadgroup float* s, uint sg, uint n_sg) {
    s[sg] = simd_max(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = s[0];
    for (uint i = 1u; i < n_sg; ++i) top = max(top, s[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return top;
}

/** Sum of squares of `n` BF16 values, shared by all threads of the group. `n` is a multiple of 4. */
inline float hy4_sq_sum(device const bfloat* x, uint n, uint tid, uint tpg, threadgroup float* s, uint sg, uint n_sg) {
    float sq = 0.0f;
    for (uint i = tid; i < (n >> 2u); i += tpg) {
        const float4 v = hy4_load4(x, i);
        sq += dot(v, v);
    }
    return hy4_tg_sum(sq, s, sg, n_sg);
}

inline float hy4_sigmoid(float x) { return wg_sigmoid(x); }
inline float4 hy4_silu(float4 x) { return wg_silu(x); }

inline float4 hy4_clamped_swiglu(float4 g, float4 u, float limit) {
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return hy4_silu(g) * u;
}

/** Rotates one pair by the angle of its axis. */
inline float2 hy4_rope_pair(float2 v, uint i, device const float* inv_freq, device const uchar* axes, device const int* thw) {
    const float ang = float(thw[axes[i]]) * inv_freq[i];
    float c;
    const float s = sincos(ang, c);
    return float2(v.x * c - v.y * s, v.y * c + v.x * s);
}

/** Decodes FP8 E4M3 bytes to values that are 256 times too small, which the caller folds into the scale. */
inline float4 hy4_e4m3_div256(uchar4 b) {
    const ushort4 w = ushort4(b);
    return float4(as_type<half4>(ushort4(((w & 0x80u) << 8u) | ((w & 0x7Fu) << 7u))));
}

/** Encodes finite values to the nearest FP8 E4M3 bytes, ties to even, saturating at 448. */
inline uchar4 hy4_to_e4m3(float4 v) {
    const float4 a = min(fabs(v), 448.0f);
    const uint4 bits = as_type<uint4>(a);
    const uint4 normal = ((bits + 0x7FFFFu + ((bits >> 20u) & 1u)) >> 20u) - 960u;
    const uint4 tiny = uint4(rint(a * 512.0f));
    const uint4 sign = select(uint4(0u), uint4(0x80u), v < 0.0f);
    return uchar4(sign | select(normal, tiny, a < 0.015625f));
}

/** Repeats each token embedding over the hyper-connection lanes. */
kernel void hy4_embed_ihc_bf16(
    device const int* tokens [[buffer(0)]],
    device const bfloat* embed [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Hy4EmbedParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    const uint id = min(uint(max(tokens[t], 0)), p.vocab - 1u);
    device const bfloat* src = embed + ulong(id) * p.H;
    device bfloat* dst = out + ulong(t) * p.hc * p.H;
    for (uint i = tid; i < (p.H >> 2u); i += tpg) {
        const bfloat4 v = reinterpret_cast<device const bfloat4*>(src)[i];
        for (uint c = 0u; c < p.hc; ++c) reinterpret_cast<device bfloat4*>(dst + c * p.H)[i] = v;
    }
}

/** Overwrites all lanes of image rows with their projected image embedding. Rows with a negative index are kept. */
kernel void hy4_splice_image_rows_bf16(
    device const int* image_rows [[buffer(0)]],
    device const bfloat* embeds [[buffer(1)]],
    device bfloat* residual [[buffer(2)]],
    constant Hy4SpliceParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    if (tg.y >= p.T || tg.x >= p.hc || image_rows[tg.y] < 0) return;
    const uint tpg = tptg.x * tptg.y;
    device const bfloat4* src = reinterpret_cast<device const bfloat4*>(embeds + ulong(image_rows[tg.y]) * p.H);
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(residual + (ulong(tg.y) * p.hc + tg.x) * p.H);
    for (uint i = tid; i < (p.H >> 2u); i += tpg) dst[i] = src[i];
}

/** Scales `sum(gates[c] * x[c])` to unit RMS times `norm` and writes BF16. */
inline void hy4_ihc_merge_norm(
    device const bfloat* x, thread const float* gates, device const bfloat* norm, device bfloat* out, uint hc, uint H, float eps,
    threadgroup float4* merged, threadgroup float* s, uint tid, uint tpg, uint sg, uint n_sg)
{
    float sq = 0.0f;
    for (uint i = tid; i < (H >> 2u); i += tpg) {
        float4 y = float4(0.0f);
        for (uint c = 0u; c < hc; ++c) y += gates[c] * hy4_load4(x + c * H, i);
        merged[i] = y;
        sq += dot(y, y);
    }
    const float inv = rsqrt(hy4_tg_sum(sq, s, sg, n_sg) / float(H) + eps);
    for (uint i = tid; i < (H >> 2u); i += tpg) hy4_store4(out, i, merged[i] * inv * hy4_load4(norm, i));
}

/** Projects the unit-RMS lanes of one row on `rows` FP32 mixing vectors. */
inline void hy4_ihc_mix(
    device const bfloat* x, device const float* fn, uint rows, uint flat, float eps, thread float* mixed,
    threadgroup float* s, uint tid, uint tpg, uint sg, uint n_sg)
{
    float sq = 0.0f;
    float acc[2u * kHy4MaxHc] = {0.0f};
    for (uint i = tid; i < (flat >> 2u); i += tpg) {
        const float4 v = hy4_load4(x, i);
        sq += dot(v, v);
        for (uint m = 0u; m < rows; ++m) acc[m] += dot(v, reinterpret_cast<device const float4*>(fn + ulong(m) * flat)[i]);
    }
    const float inv = rsqrt(hy4_tg_sum(sq, s, sg, n_sg) / float(flat) + eps);
    for (uint m = 0u; m < rows; ++m) s[m * n_sg + sg] = simd_sum(acc[m]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = 0u; m < rows; ++m) {
        float total = 0.0f;
        for (uint i = 0u; i < n_sg; ++i) total += s[m * n_sg + i];
        mixed[m] = total * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Merges the lanes of each row into the normalized sublayer input and stores the gates for the sublayer output. */
kernel void hy4_ihc_pre_norm_bf16(
    device const bfloat* residual [[buffer(0)]],
    device const float* hc_fn [[buffer(1)]],
    device const float* hc_scale [[buffer(2)]],
    device const float* hc_base [[buffer(3)]],
    device const bfloat* norm [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device float* post [[buffer(6)]],
    constant Hy4IhcParams& p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[2u * kHy4MaxHc * 32u];
    threadgroup float4 merged[1024];
    if (t >= p.T || p.hc > kHy4MaxHc) return;
    const uint flat = p.hc * p.H;
    device const bfloat* x = residual + ulong(t) * flat;
    float mixed[2u * kHy4MaxHc];
    hy4_ihc_mix(x, hc_fn, 2u * p.hc, flat, p.norm_eps, mixed, s, tid, tpg, sg, n_sg);
    float pre[kHy4MaxHc];
    for (uint c = 0u; c < p.hc; ++c) pre[c] = hy4_sigmoid(mixed[c] * hc_scale[0] + hc_base[c]) + p.hc_eps;
    if (tid < p.hc) post[t * p.hc + tid] = p.magnitude * hy4_sigmoid(mixed[p.hc + tid] * hc_scale[1] + hc_base[p.hc + tid]) + p.hc_eps;
    hy4_ihc_merge_norm(x, pre, norm, out + ulong(t) * p.H, p.hc, p.H, p.norm_eps, merged, s, tid, tpg, sg, n_sg);
}

/** Merges the lanes of each row with the head gates and applies the final norm. */
kernel void hy4_ihc_head_norm_bf16(
    device const bfloat* residual [[buffer(0)]],
    device const float* fn [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device const float* base [[buffer(3)]],
    device const bfloat* norm [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Hy4IhcParams& p [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[2u * kHy4MaxHc * 32u];
    threadgroup float4 merged[1024];
    if (t >= p.T || p.hc > kHy4MaxHc) return;
    const uint flat = p.hc * p.H;
    device const bfloat* x = residual + ulong(t) * flat;
    float mixed[2u * kHy4MaxHc];
    hy4_ihc_mix(x, fn, p.hc, flat, p.norm_eps, mixed, s, tid, tpg, sg, n_sg);
    float pre[kHy4MaxHc];
    for (uint c = 0u; c < p.hc; ++c) pre[c] = hy4_sigmoid(mixed[c] * scale[0] + base[c]) + p.hc_eps;
    hy4_ihc_merge_norm(x, pre, norm, out + ulong(t) * p.H, p.hc, p.H, p.norm_eps, merged, s, tid, tpg, sg, n_sg);
}

/** Normalizes a sublayer output and adds it to every lane with the stored gates. */
kernel void hy4_rmsnorm_ihc_post_bf16(
    device const bfloat* sub_out [[buffer(0)]],
    device const bfloat* norm [[buffer(1)]],
    device const float* post [[buffer(2)]],
    device bfloat* residual [[buffer(3)]],
    constant Hy4IhcParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (t >= p.T) return;
    device const bfloat* x = sub_out + ulong(t) * p.H;
    const float inv = rsqrt(hy4_sq_sum(x, p.H, tid, tpg, s, sg, n_sg) / float(p.H) + p.norm_eps);
    for (uint i = tid; i < (p.H >> 2u); i += tpg) {
        const float4 y = hy4_load4(x, i) * inv * hy4_load4(norm, i);
        for (uint c = 0u; c < p.hc; ++c) {
            device bfloat* r = residual + (ulong(t) * p.hc + c) * p.H;
            hy4_store4(r, i, hy4_load4(r, i) + post[t * p.hc + c] * y);
        }
    }
}

/** Normalizes a sublayer output, updates residual lanes, and fuses the next sublayer's IHC pre-norm without a global barrier. */
kernel void hy4_ihc_post_pre_norm_bf16(
    device const bfloat* sub_out [[buffer(0)]],
    device const bfloat* post_norm [[buffer(1)]],
    device float* post [[buffer(2)]],
    device bfloat* residual [[buffer(3)]],
    device const float* hc_fn [[buffer(4)]],
    device const float* hc_scale [[buffer(5)]],
    device const float* hc_base [[buffer(6)]],
    device const bfloat* pre_norm [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    constant Hy4IhcParams& p [[buffer(9)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[2u * kHy4MaxHc * 32u];
    threadgroup float4 merged[1024];
    if (t >= p.T || p.hc > kHy4MaxHc) return;
    device const bfloat* sx = sub_out + ulong(t) * p.H;
    const float inv = rsqrt(hy4_sq_sum(sx, p.H, tid, tpg, s, sg, n_sg) / float(p.H) + p.norm_eps);
    float old_post[kHy4MaxHc];
    for (uint c = 0u; c < p.hc; ++c) old_post[c] = post[t * p.hc + c];
    for (uint i = tid; i < (p.H >> 2u); i += tpg) {
        const float4 y = hy4_load4(sx, i) * inv * hy4_load4(post_norm, i);
        for (uint c = 0u; c < p.hc; ++c) {
            device bfloat* r = residual + (ulong(t) * p.hc + c) * p.H;
            hy4_store4(r, i, hy4_load4(r, i) + old_post[c] * y);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    const uint flat = p.hc * p.H;
    device const bfloat* x = residual + ulong(t) * flat;
    float mixed[2u * kHy4MaxHc];
    hy4_ihc_mix(x, hc_fn, 2u * p.hc, flat, p.norm_eps, mixed, s, tid, tpg, sg, n_sg);
    float pre[kHy4MaxHc];
    for (uint c = 0u; c < p.hc; ++c) pre[c] = hy4_sigmoid(mixed[c] * hc_scale[0] + hc_base[c]) + p.hc_eps;
    if (tid < p.hc) post[t * p.hc + tid] = p.magnitude * hy4_sigmoid(mixed[p.hc + tid] * hc_scale[1] + hc_base[p.hc + tid]) + p.hc_eps;
    hy4_ihc_merge_norm(x, pre, pre_norm, out + ulong(t) * p.H, p.hc, p.H, p.norm_eps, merged, s, tid, tpg, sg, n_sg);
}

/** Applies RMSNorm with a weight to each BF16 row. Input and output may be the same buffer. */
kernel void hy4_rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* norm [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Hy4NormParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (t >= p.T) return;
    device const bfloat* row = x + ulong(t) * p.H;
    const float inv = rsqrt(hy4_sq_sum(row, p.H, tid, tpg, s, sg, n_sg) / float(p.H) + p.eps);
    for (uint i = tid; i < (p.H >> 2u); i += tpg) hy4_store4(out + ulong(t) * p.H, i, hy4_load4(row, i) * inv * hy4_load4(norm, i));
}

/** Applies RMSNorm with a weight to each BF16 row and adds the result to `residual`. */
kernel void hy4_rmsnorm_add_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* norm [[buffer(1)]],
    device bfloat* residual [[buffer(2)]],
    constant Hy4NormParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (t >= p.T) return;
    device const bfloat* row = x + ulong(t) * p.H;
    device bfloat* r = residual + ulong(t) * p.H;
    const float inv = rsqrt(hy4_sq_sum(row, p.H, tid, tpg, s, sg, n_sg) / float(p.H) + p.eps);
    for (uint i = tid; i < (p.H >> 2u); i += tpg) hy4_store4(r, i, hy4_load4(r, i) + hy4_load4(row, i) * inv * hy4_load4(norm, i));
}

/** Adds two BF16 vectors element by element into the first. */
kernel void hy4_add_bf16(
    device bfloat4* x [[buffer(0)]],
    device const bfloat4* y [[buffer(1)]],
    constant Hy4VitSizeParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < (p.n >> 2u)) x[i] = bfloat4(float4(x[i]) + float4(y[i]));
}

/** Rounds FP32 values to BF16. */
kernel void hy4_f32_to_bf16(
    device const float4* x [[buffer(0)]],
    device bfloat4* y [[buffer(1)]],
    constant Hy4VitSizeParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < (p.n >> 2u)) y[i] = bfloat4(x[i]);
}

/** Copies BF16 rows selected by `rows` into consecutive output rows. Negative rows are skipped. */
kernel void hy4_gather_rows_bf16(
    device const int* rows [[buffer(0)]],
    device const bfloat* x [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Hy4NormParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (t >= p.T || rows[t] < 0) return;
    device const bfloat4* src = reinterpret_cast<device const bfloat4*>(x + ulong(rows[t]) * p.H);
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(out + ulong(t) * p.H);
    for (uint i = tid; i < (p.H >> 2u); i += tpg) dst[i] = src[i];
}

/** Applies each hash head's RMSNorm to its embedding row. */
kernel void hy4_engram_norm_rows_bf16(
    device const bfloat* rows [[buffer(0)]],
    device const bfloat* norms [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Hy4EngramNormParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (tg.x >= p.heads || tg.y >= p.T) return;
    const uint tpg = tptg.x * tptg.y;
    const ulong off = (ulong(tg.y) * p.heads + tg.x) * p.D;
    const float inv = rsqrt(hy4_sq_sum(rows + off, p.D, tid, tpg, s, sg, n_sg) / float(p.D) + p.eps);
    for (uint i = tid; i < (p.D >> 2u); i += tpg) hy4_store4(out + off, i, hy4_load4(rows + off, i) * inv * hy4_load4(norms + tg.x * p.D, i));
}

/**
 * Adds the gated Engram value to every lane. `proj` holds the lane keys followed by the value of each row.
 * Rows without any hash bucket keep their residual.
 */
kernel void hy4_engram_gate_add_bf16(
    device const bfloat* proj [[buffer(0)]],
    device const bfloat* bias [[buffer(1)]],
    device const bfloat* key_norm [[buffer(2)]],
    device const bfloat* query_norm [[buffer(3)]],
    device const bfloat* pre_gamma [[buffer(4)]],
    device const bfloat* hc_scales [[buffer(5)]],
    device const int* hashes [[buffer(6)]],
    device bfloat* residual [[buffer(7)]],
    constant Hy4EngramGateParams& p [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (t >= p.T) return;
    bool live = false;
    for (uint h = 0u; h < p.heads; ++h) live = live || hashes[ulong(t) * p.heads + h] >= 0;
    if (!live) return;
    const uint H4 = p.H >> 2u;
    const float inv_h = 1.0f / float(p.H);
    device const bfloat* row = proj + ulong(t) * (p.hc + 1u) * p.H;
    device const bfloat* value = row + p.hc * p.H;
    device const bfloat* value_bias = bias + p.hc * p.H;
    float vv = 0.0f;
    for (uint i = tid; i < H4; i += tpg) {
        const float4 v = hy4_load4(value, i) + hy4_load4(value_bias, i);
        vv += dot(v, v);
    }
    const float v_inv = rsqrt(hy4_tg_sum(vv, s, sg, n_sg) * inv_h + p.eps);
    for (uint c = 0u; c < p.hc; ++c) {
        const uint o = c * p.H;
        device bfloat* r = residual + ulong(t) * p.hc * p.H + o;
        float kk = 0.0f, qq = 0.0f, kq = 0.0f;
        for (uint i = tid; i < H4; i += tpg) {
            const float4 k = hy4_load4(row + o, i) + hy4_load4(bias + o, i);
            const float4 q = hy4_load4(r, i);
            kk += dot(k, k);
            qq += dot(q, q);
            kq += dot(k * hy4_load4(key_norm + o, i), q * hy4_load4(query_norm + o, i));
        }
        kk = hy4_tg_sum(kk, s, sg, n_sg);
        qq = hy4_tg_sum(qq, s, sg, n_sg);
        kq = hy4_tg_sum(kq, s, sg, n_sg);
        const float score = kq * rsqrt(kk * inv_h + p.eps) * rsqrt(qq * inv_h + p.eps) * sqrt(inv_h);
        const float gate = hy4_sigmoid(copysign(sqrt(max(fabs(score), 1e-6f)), score));
        for (uint i = tid; i < H4; i += tpg) {
            const float4 v = (hy4_load4(value, i) + hy4_load4(value_bias, i)) * v_inv * hy4_load4(pre_gamma, i);
            hy4_store4(r, i, hy4_load4(r, i) + (gate + hy4_load4(hc_scales + o, i)) * v);
        }
    }
}

/** Normalizes the latent part of one KV row and rotates its positional part into `y`, one `float4` per slot. */
inline void hy4_kv_row(
    device const bfloat* x, device const bfloat* norm, device const float* inv_freq, device const uchar* axes, device const int* thw,
    constant Hy4KvPrepParams& p, threadgroup float4* y, threadgroup float* s, uint tid, uint tpg, uint sg, uint n_sg)
{
    const uint r4 = p.kv_rank >> 2u;
    const float inv = rsqrt(hy4_sq_sum(x, p.kv_rank, tid, tpg, s, sg, n_sg) / float(p.kv_rank) + p.eps);
    for (uint i = tid; i < r4; i += tpg) y[i] = hy4_load4(x, i) * inv * hy4_load4(norm, i);
    device const bfloat* pe = x + p.kv_rank;
    if (p.rope_interleaved != 0u) {
        for (uint i = tid; i < (p.rope_dim >> 2u); i += tpg) {
            const float4 v = hy4_load4(pe, i);
            y[r4 + i] = float4(hy4_rope_pair(v.xy, 2u * i, inv_freq, axes, thw), hy4_rope_pair(v.zw, 2u * i + 1u, inv_freq, axes, thw));
        }
    } else {
        threadgroup float* yf = reinterpret_cast<threadgroup float*>(y + r4);
        const uint half_dim = p.rope_dim >> 1u;
        for (uint i = tid; i < half_dim; i += tpg) {
            const float2 v = hy4_rope_pair(float2(float(pe[i]), float(pe[half_dim + i])), i, inv_freq, axes, thw);
            yf[i] = v.x;
            yf[half_dim + i] = v.y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/** Writes BF16 KV rows at `pos % kv_cap` of their slot. */
kernel void hy4_mla_prep_kv_rope_bf16(
    device const bfloat* kv_a [[buffer(0)]],
    device const bfloat* norm [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const uchar* axes [[buffer(3)]],
    device const int* thw [[buffer(4)]],
    device const int* pos [[buffer(5)]],
    device const int* slot [[buffer(6)]],
    device bfloat* kv [[buffer(7)]],
    constant Hy4KvPrepParams& p [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    threadgroup float4 y[kHy4KvStride / 4u];
    const uint stride = p.kv_rank + p.rope_dim;
    if (t >= p.T || stride > kHy4KvStride) return;
    hy4_kv_row(kv_a + ulong(t) * stride, norm, inv_freq, axes, thw + 3u * t, p, y, s, tid, tpg, sg, n_sg);
    device bfloat* dst = kv + (ulong(slot[t]) * p.kv_cap + uint(pos[t]) % p.kv_cap) * stride;
    for (uint i = tid; i < (stride >> 2u); i += tpg) hy4_store4(dst, i, y[i]);
}

/** Writes FP8 KV rows with one scale for the latent part and one for the positional part. */
kernel void hy4_mla_prep_kv_rope_fp8(
    device const bfloat* kv_a [[buffer(0)]],
    device const bfloat* norm [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const uchar* axes [[buffer(3)]],
    device const int* thw [[buffer(4)]],
    device const int* pos [[buffer(5)]],
    device const int* slot [[buffer(6)]],
    device uchar4* kv [[buffer(7)]],
    device float* scales [[buffer(8)]],
    constant Hy4KvPrepParams& p [[buffer(9)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    threadgroup float4 y[kHy4KvStride / 4u];
    const uint stride4 = (p.kv_rank + p.rope_dim) >> 2u;
    if (t >= p.T || stride4 > kHy4KvStride / 4u) return;
    const uint r4 = p.kv_rank >> 2u;
    hy4_kv_row(kv_a + ulong(t) * stride4 * 4u, norm, inv_freq, axes, thw + 3u * t, p, y, s, tid, tpg, sg, n_sg);
    float top_c = 0.0f, top_pe = 0.0f;
    for (uint i = tid; i < stride4; i += tpg) {
        const float4 a = fabs(y[i]);
        const float m = max(max(a.x, a.y), max(a.z, a.w));
        if (i < r4) top_c = max(top_c, m);
        else top_pe = max(top_pe, m);
    }
    const float sc = hy4_tg_max(top_c, s, sg, n_sg) / 448.0f;
    const float sp = hy4_tg_max(top_pe, s, sg, n_sg) / 448.0f;
    const ulong row = ulong(slot[t]) * p.kv_cap + uint(pos[t]) % p.kv_cap;
    if (tid == 0u) {
        scales[row * 2u] = sc;
        scales[row * 2u + 1u] = sp;
    }
    const float inv_c = sc > 0.0f ? 1.0f / sc : 0.0f;
    const float inv_p = sp > 0.0f ? 1.0f / sp : 0.0f;
    for (uint i = tid; i < stride4; i += tpg) kv[row * stride4 + i] = hy4_to_e4m3(y[i] * (i < r4 ? inv_c : inv_p));
}

/** Maps query heads into the KV latent space with the key half of `kv_b_proj` and rotates their positional part. */
kernel void hy4_mla_absorb_q_rope_bf16(
    device const bfloat* q_b [[buffer(0)]],
    device const bfloat* kv_b [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const uchar* axes [[buffer(3)]],
    device const int* thw [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Hy4AbsorbParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    if (tg.x >= p.heads || tg.y >= p.T) return;
    const uint tpg = tptg.x * tptg.y;
    const ulong th = ulong(tg.y) * p.heads + tg.x;
    device const bfloat* q = q_b + th * (p.qk_nope + p.rope_dim);
    device const bfloat* w = kv_b + ulong(tg.x) * (p.qk_nope + p.v_dim) * p.kv_rank;
    device bfloat* dst = out + th * (p.kv_rank + p.rope_dim);
    for (uint r = tid; r < (p.kv_rank >> 2u); r += tpg) {
        float4 acc = float4(0.0f);
        for (uint d = 0u; d < p.qk_nope; d += 4u) {
            const float4 qv = hy4_load4(q, d >> 2u);
            device const bfloat* wd = w + ulong(d) * p.kv_rank;
            acc += qv.x * hy4_load4(wd, r) + qv.y * hy4_load4(wd + p.kv_rank, r) + qv.z * hy4_load4(wd + 2u * p.kv_rank, r) +
                   qv.w * hy4_load4(wd + 3u * p.kv_rank, r);
        }
        hy4_store4(dst, r, acc);
    }
    const uint half_dim = p.rope_dim >> 1u;
    device const bfloat* pe = q + p.qk_nope;
    device bfloat* dst_pe = dst + p.kv_rank;
    for (uint i = tid; i < half_dim; i += tpg) {
        const uint a = p.rope_interleaved != 0u ? 2u * i : i;
        const uint b = p.rope_interleaved != 0u ? 2u * i + 1u : half_dim + i;
        const float2 v = hy4_rope_pair(float2(float(pe[a]), float(pe[b])), i, inv_freq, axes, thw + 3u * tg.y);
        dst_pe[a] = bfloat(v.x);
        dst_pe[b] = bfloat(v.y);
    }
}

/** Maps attention latents to value heads with the value half of `kv_b_proj` and applies the output gate. */
kernel void hy4_mla_unabsorb_v_gate_bf16(
    device const bfloat* lat [[buffer(0)]],
    device const bfloat* kv_b [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Hy4UnabsorbParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    if (tg.x >= p.heads || tg.y >= p.T || p.kv_rank != kHy4KvRank) return;
    const ulong th = ulong(tg.y) * p.heads + tg.x;
    device const bfloat* w = kv_b + (ulong(tg.x) * (p.qk_nope + p.v_dim) + p.qk_nope) * p.kv_rank;
    float4 x[4];
    for (uint i = 0u; i < 4u; ++i) x[i] = hy4_load4(lat + th * p.kv_rank, i * 32u + lane);
    for (uint v = sg; v < p.v_dim; v += n_sg) {
        float acc = 0.0f;
        for (uint i = 0u; i < 4u; ++i) acc += dot(x[i], hy4_load4(w + ulong(v) * p.kv_rank, i * 32u + lane));
        acc = simd_sum(acc);
        if (lane == 0u) {
            if (p.gated != 0u) acc *= hy4_sigmoid(float(gate[th * p.v_dim + v]));
            out[th * p.v_dim + v] = bfloat(acc);
        }
    }
}

/** One lane's share of a 576-wide KV row or query: sixteen latent values and two positional ones. */
struct Hy4KvLane {
    float4 c[4];
    float2 pe;
};

inline Hy4KvLane hy4_kv_lane_bf16(device const bfloat* row, uint lane) {
    Hy4KvLane k;
    for (uint i = 0u; i < 4u; ++i) k.c[i] = hy4_load4(row, i * 32u + lane);
    k.pe = float2(reinterpret_cast<device const bfloat2*>(row + kHy4KvRank)[lane]);
    return k;
}

inline Hy4KvLane hy4_kv_lane_fp8(device const uchar* row, float2 scale, uint lane) {
    Hy4KvLane k;
    const float2 sc = scale * 256.0f;
    for (uint i = 0u; i < 4u; ++i) k.c[i] = hy4_e4m3_div256(reinterpret_cast<device const uchar4*>(row)[i * 32u + lane]) * sc.x;
    const uchar2 pe = reinterpret_cast<device const uchar2*>(row + kHy4KvRank)[lane];
    k.pe = hy4_e4m3_div256(uchar4(pe, 0u, 0u)).xy * sc.y;
    return k;
}

/** Loads row `at` of a full-attention cache: FP8 with two scales per row, or BF16 when function constant 22 is 1. */
inline Hy4KvLane hy4_kv_lane_full(device const uchar* kv, device const float2* scales, ulong at, uint lane) {
    if (kHy4KvBf16) return hy4_kv_lane_bf16(reinterpret_cast<device const bfloat*>(kv) + at * kHy4KvStride, lane);
    return hy4_kv_lane_fp8(kv + at * kHy4KvStride, scales[at], lane);
}

/** Softmax-weighted running average over the KV rows visited by one simdgroup. */
struct Hy4AttnState {
    float4 acc[4];
    float top;
    float sum;
};

inline Hy4AttnState hy4_attn_start() {
    Hy4AttnState a;
    for (uint i = 0u; i < 4u; ++i) a.acc[i] = float4(0.0f);
    a.top = -INFINITY;
    a.sum = 0.0f;
    return a;
}

inline void hy4_attn_add(thread Hy4AttnState& a, thread const Hy4KvLane& q, thread const Hy4KvLane& kv, float scale) {
    float d = dot(q.pe, kv.pe);
    for (uint i = 0u; i < 4u; ++i) d += dot(q.c[i], kv.c[i]);
    d = simd_sum(d) * scale;
    float w = 1.0f;
    if (d > a.top) {
        const float keep = a.sum > 0.0f ? exp(a.top - d) : 0.0f;
        for (uint i = 0u; i < 4u; ++i) a.acc[i] *= keep;
        a.sum *= keep;
        a.top = d;
    } else {
        w = exp(d - a.top);
    }
    for (uint i = 0u; i < 4u; ++i) a.acc[i] += w * kv.c[i];
    a.sum += w;
}

/** Combines the simdgroup averages with the sink, which takes weight but adds no value, and writes the latent. */
inline void hy4_attn_finish(
    thread const Hy4AttnState& a, float sink, device bfloat* out, threadgroup float4* sa, threadgroup float2* sw,
    uint lane, uint sg, uint n_sg)
{
    for (uint i = 0u; i < 4u; ++i) sa[sg * 128u + i * 32u + lane] = a.acc[i];
    if (lane == 0u) sw[sg] = float2(a.top, a.sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = sink;
    for (uint g = 0u; g < n_sg; ++g) m = max(m, sw[g].x);
    float z = exp(sink - m);
    for (uint g = 0u; g < n_sg; ++g) z += sw[g].y > 0.0f ? sw[g].y * exp(sw[g].x - m) : 0.0f;
    for (uint j = sg; j < 4u; j += n_sg) {
        float4 v = float4(0.0f);
        for (uint g = 0u; g < n_sg; ++g) {
            if (sw[g].y > 0.0f) v += exp(sw[g].x - m) * sa[g * 128u + j * 32u + lane];
        }
        hy4_store4(out, j * 32u + lane, v / z);
    }
}

/** Sliding-window attention of one head over a BF16 ring of KV rows. */
kernel void hy4_mla_attn_swa_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* ring [[buffer(1)]],
    device const float* sink [[buffer(2)]],
    device const int* pos [[buffer(3)]],
    device const int* slot [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Hy4SwaAttnParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float4 sa[8u * 128u];
    threadgroup float2 sw[8];
    if (tg.x >= p.heads || tg.y >= p.T || n_sg > 8u) return;
    const ulong th = ulong(tg.y) * p.heads + tg.x;
    const Hy4KvLane ql = hy4_kv_lane_bf16(q + th * kHy4KvStride, lane);
    device const bfloat* base = ring + ulong(slot[tg.y]) * p.kv_cap * kHy4KvStride;
    const uint end = uint(pos[tg.y]) + 1u;
    const uint begin = end > p.window ? end - p.window : 0u;
    Hy4AttnState a = hy4_attn_start();
    for (uint j = begin + sg; j < end; j += n_sg) {
        const Hy4KvLane row = hy4_kv_lane_bf16(base + ulong(j % p.kv_cap) * kHy4KvStride, lane);
        hy4_attn_add(a, ql, row, p.softmax_scale);
    }
    hy4_attn_finish(a, sink[tg.x], out + th * kHy4KvRank, sa, sw, lane, sg, n_sg);
}

/** Attention of one head over FP8 KV rows: the listed rows, or all rows while the history fits in `sparse_k`. */
kernel void hy4_mla_attn_sparse_fp8(
    device const bfloat* q [[buffer(0)]],
    device const uchar* kv [[buffer(1)]],
    device const float2* scales [[buffer(2)]],
    device const float* sink [[buffer(3)]],
    device const int* topk [[buffer(4)]],
    device const int* pos [[buffer(5)]],
    device const int* slot [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant Hy4SparseAttnParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float4 sa[8u * 128u];
    threadgroup float2 sw[8];
    if (tg.x >= p.heads || tg.y >= p.T || n_sg > 8u) return;
    const ulong th = ulong(tg.y) * p.heads + tg.x;
    const Hy4KvLane ql = hy4_kv_lane_bf16(q + th * kHy4KvStride, lane);
    const ulong first = ulong(slot[tg.y]) * p.kv_cap;
    const uint len = uint(pos[tg.y]) + 1u;
    const bool dense = len <= p.sparse_k;
    const uint n = dense ? len : p.sparse_k;
    device const int* ids = topk + ulong(tg.y) * p.sparse_k;
    Hy4AttnState a = hy4_attn_start();
    for (uint i = sg; i < n; i += n_sg) {
        const int j = dense ? int(i) : ids[i];
        if (j < 0) continue;
        const ulong at = first + ulong(j);
        const Hy4KvLane row = hy4_kv_lane_full(kv, scales, at, lane);
        hy4_attn_add(a, ql, row, p.softmax_scale);
    }
    hy4_attn_finish(a, sink[tg.x], out + th * kHy4KvRank, sa, sw, lane, sg, n_sg);
}

/** Draft attention over the target's FP8 rows before the anchor and the BF16 rows of the draft block from it on. */
kernel void hy4_dfly_mla_attn_reuse_fp8(
    device const bfloat* q [[buffer(0)]],
    device const uchar* kv [[buffer(1)]],
    device const float2* scales [[buffer(2)]],
    device const bfloat* draft_kv [[buffer(3)]],
    device const float* sink [[buffer(4)]],
    device const int* reuse [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant Hy4ReuseAttnParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float4 sa[8u * 128u];
    threadgroup float2 sw[8];
    if (tg.x >= p.heads || tg.y >= p.Q || n_sg > 8u) return;
    const ulong th = ulong(tg.y) * p.heads + tg.x;
    const Hy4KvLane ql = hy4_kv_lane_bf16(q + th * kHy4KvStride, lane);
    const int cur = p.anchor_pos + int(tg.y);
    const uint n = p.reuse_k > 0u ? p.reuse_k : uint(cur) + 1u;
    device const int* ids = reuse + ulong(tg.y) * p.reuse_k;
    Hy4AttnState a = hy4_attn_start();
    for (uint i = sg; i < n; i += n_sg) {
        const int j = p.reuse_k > 0u ? ids[i] : int(i);
        if (j < 0 || j > cur) continue;
        Hy4KvLane row;
        if (j < p.anchor_pos) row = hy4_kv_lane_full(kv, scales, ulong(j), lane);
        else row = hy4_kv_lane_bf16(draft_kv + ulong(j - p.anchor_pos) * kHy4KvStride, lane);
        hy4_attn_add(a, ql, row, p.softmax_scale);
    }
    hy4_attn_finish(a, sink[tg.x], out + th * kHy4KvRank, sa, sw, lane, sg, n_sg);
}

/** Writes a single simdgroup's softmax attention state combined with its sink directly to `out`. */
inline void hy4_attn_finish_single(thread const Hy4AttnState& a, float sink, device bfloat* out, uint lane) {
    const float m = max(a.top, sink);
    const float keep = a.sum > 0.0f ? exp(a.top - m) : 0.0f;
    const float z = exp(sink - m) + a.sum * keep;
    const float inv_z = keep / z;
    for (uint i = 0u; i < 4u; ++i) hy4_store4(out, i * 32u + lane, a.acc[i] * inv_z);
}

/** Loads one lane's KV slice from a BF16 threadgroup row. */
inline Hy4KvLane hy4_kv_lane_tg_bf16(threadgroup const bfloat* row, uint lane) {
    Hy4KvLane k;
    for (uint i = 0u; i < 4u; ++i) k.c[i] = float4(reinterpret_cast<threadgroup const bfloat4*>(row)[i * 32u + lane]);
    k.pe = float2(reinterpret_cast<threadgroup const bfloat2*>(row + kHy4KvRank)[lane]);
    return k;
}

/** Loads one lane's KV slice from an FP32 threadgroup row. */
inline Hy4KvLane hy4_kv_lane_tg_f32(threadgroup const float* row, uint lane) {
    Hy4KvLane k;
    for (uint i = 0u; i < 4u; ++i) k.c[i] = reinterpret_cast<threadgroup const float4*>(row)[i * 32u + lane];
    k.pe = reinterpret_cast<threadgroup const float2*>(row + kHy4KvRank)[lane];
    return k;
}

/** Sliding-window attention sharing each loaded BF16 KV row across up to eight heads in one threadgroup. */
kernel void hy4_mla_attn_swa_shared_bf16(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* ring [[buffer(1)]],
    device const float* sink [[buffer(2)]],
    device const int* pos [[buffer(3)]],
    device const int* slot [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Hy4SwaAttnParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup bfloat s_kv[8u * kHy4KvStride];
    if (tg.y >= p.T || n_sg != 8u) return;
    const uint h = tg.x * 8u + sg;
    const bool active = h < p.heads;
    const ulong th = ulong(tg.y) * p.heads + h;
    Hy4KvLane ql;
    if (active) ql = hy4_kv_lane_bf16(q + th * kHy4KvStride, lane);
    device const bfloat* base = ring + ulong(slot[tg.y]) * p.kv_cap * kHy4KvStride;
    const uint end = uint(pos[tg.y]) + 1u;
    const uint begin = end > p.window ? end - p.window : 0u;
    Hy4AttnState a = hy4_attn_start();
    for (uint j0 = begin; j0 < end; j0 += 8u) {
        const uint batch = min(8u, end - j0);
        if (sg < batch) {
            device const bfloat* src = base + ulong((j0 + sg) % p.kv_cap) * kHy4KvStride;
            threadgroup bfloat* dst = s_kv + sg * kHy4KvStride;
            for (uint i = 0u; i < 4u; ++i) {
                reinterpret_cast<threadgroup bfloat4*>(dst)[i * 32u + lane] =
                    reinterpret_cast<device const bfloat4*>(src)[i * 32u + lane];
            }
            reinterpret_cast<threadgroup bfloat2*>(dst + kHy4KvRank)[lane] =
                reinterpret_cast<device const bfloat2*>(src + kHy4KvRank)[lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint r = 0u; r < batch; ++r) {
                const Hy4KvLane row = hy4_kv_lane_tg_bf16(s_kv + r * kHy4KvStride, lane);
                hy4_attn_add(a, ql, row, p.softmax_scale);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) hy4_attn_finish_single(a, sink[h], out + th * kHy4KvRank, lane);
}

/** Sparse or dense full-cache attention sharing each dequantized KV row across up to eight heads in one threadgroup. */
kernel void hy4_mla_attn_sparse_shared_fp8(
    device const bfloat* q [[buffer(0)]],
    device const uchar* kv [[buffer(1)]],
    device const float2* scales [[buffer(2)]],
    device const float* sink [[buffer(3)]],
    device const int* topk [[buffer(4)]],
    device const int* pos [[buffer(5)]],
    device const int* slot [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    constant Hy4SparseAttnParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s_kv[8u * kHy4KvStride];
    threadgroup uchar s_valid[8];
    if (tg.y >= p.T || n_sg != 8u) return;
    const uint h = tg.x * 8u + sg;
    const bool active = h < p.heads;
    const ulong th = ulong(tg.y) * p.heads + h;
    Hy4KvLane ql;
    if (active) ql = hy4_kv_lane_bf16(q + th * kHy4KvStride, lane);
    const ulong first = ulong(slot[tg.y]) * p.kv_cap;
    const uint len = uint(pos[tg.y]) + 1u;
    const bool dense = len <= p.sparse_k;
    const uint n = dense ? len : p.sparse_k;
    device const int* ids = topk + ulong(tg.y) * p.sparse_k;
    Hy4AttnState a = hy4_attn_start();
    for (uint i0 = 0u; i0 < n; i0 += 8u) {
        const uint batch = min(8u, n - i0);
        if (sg < batch) {
            const int j = dense ? int(i0 + sg) : ids[i0 + sg];
            if (lane == 0u) s_valid[sg] = j >= 0 ? 1u : 0u;
            if (j >= 0) {
                const Hy4KvLane row = hy4_kv_lane_full(kv, scales, first + ulong(j), lane);
                threadgroup float* dst = s_kv + sg * kHy4KvStride;
                for (uint i = 0u; i < 4u; ++i) reinterpret_cast<threadgroup float4*>(dst)[i * 32u + lane] = row.c[i];
                reinterpret_cast<threadgroup float2*>(dst + kHy4KvRank)[lane] = row.pe;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint r = 0u; r < batch; ++r) {
                if (s_valid[r] == 0u) continue;
                const Hy4KvLane row = hy4_kv_lane_tg_f32(s_kv + r * kHy4KvStride, lane);
                hy4_attn_add(a, ql, row, p.softmax_scale);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) hy4_attn_finish_single(a, sink[h], out + th * kHy4KvRank, lane);
}

/** Writes normalized token keys into the IndexPool ring. */
kernel void hy4_indexpool_token_k_bf16(
    device const bfloat* raw [[buffer(0)]],
    device const bfloat* norm [[buffer(1)]],
    device const int* pos [[buffer(2)]],
    device const int* slot [[buffer(3)]],
    device bfloat* ring [[buffer(4)]],
    constant Hy4IdxTokenParams& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (t >= p.T) return;
    device const bfloat* x = raw + ulong(t) * p.D;
    device bfloat* dst = ring + (ulong(slot[t]) * p.token_cap + uint(pos[t]) % p.token_cap) * p.D;
    const float inv = rsqrt(hy4_sq_sum(x, p.D, tid, tpg, s, sg, n_sg) / float(p.D) + p.eps);
    for (uint i = tid; i < (p.D >> 2u); i += tpg) hy4_store4(dst, i, hy4_load4(x, i) * inv * hy4_load4(norm, i));
}

/** Pools the group completed by a row into one key and rotates its last values at the position of the group's first token. */
kernel void hy4_indexpool_gated_pool_bf16(
    device const bfloat* ring [[buffer(0)]],
    device const float* value_w [[buffer(1)]],
    device const float* gate_w [[buffer(2)]],
    device const float* ape [[buffer(3)]],
    device const float* key_norm [[buffer(4)]],
    device const float* inv_freq [[buffer(5)]],
    device const uchar* axes [[buffer(6)]],
    device const int* group_thw [[buffer(7)]],
    device const int* pos [[buffer(8)]],
    device const int* slot [[buffer(9)]],
    device bfloat* pool [[buffer(10)]],
    constant Hy4IdxPoolParams& p [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    threadgroup float key[kHy4IdxDim];
    if (t >= p.T || (uint(pos[t]) + 1u) % p.R != 0u || p.R > 16u || p.D > kHy4IdxDim) return;
    const uint group = uint(pos[t]) / p.R;
    device const bfloat* tokens = ring + ulong(slot[t]) * p.token_cap * p.D;
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += tpg) {
        float value[16];
        float gate[16];
        float top = -INFINITY;
        for (uint r = 0u; r < p.R; ++r) {
            device const bfloat* tk = tokens + ulong((group * p.R + r) % p.token_cap) * p.D;
            float v = 0.0f, g = 0.0f;
            for (uint j = 0u; j < (p.D >> 2u); ++j) {
                const float4 x = hy4_load4(tk, j);
                v += dot(x, reinterpret_cast<device const float4*>(value_w + d * p.D)[j]);
                g += dot(x, reinterpret_cast<device const float4*>(gate_w + d * p.D)[j]);
            }
            value[r] = v;
            gate[r] = g + ape[r * p.D + d];
            top = max(top, gate[r]);
        }
        float total = 0.0f, acc = 0.0f;
        for (uint r = 0u; r < p.R; ++r) {
            const float w = exp(gate[r] - top);
            total += w;
            acc += w * value[r];
        }
        const float k = acc / total;
        key[d] = k;
        sq += k * k;
    }
    const float inv = rsqrt(hy4_tg_sum(sq, s, sg, n_sg) / float(p.D) + p.eps);
    device bfloat* dst = pool + (ulong(slot[t]) * p.max_groups + group) * p.D;
    const uint nope = p.D - p.rope_dim;
    for (uint d = tid; d < nope; d += tpg) dst[d] = bfloat(key[d] * inv * key_norm[d]);
    for (uint i = tid; i < (p.rope_dim >> 1u); i += tpg) {
        const uint a = nope + 2u * i;
        const float2 v = float2(key[a] * key_norm[a], key[a + 1u] * key_norm[a + 1u]) * inv;
        const float2 r = hy4_rope_pair(v, i, inv_freq, axes, group_thw + 3u * t);
        dst[a] = bfloat(r.x);
        dst[a + 1u] = bfloat(r.y);
    }
}

/** Rotates the last values of each IndexPool query head in place. */
kernel void hy4_indexpool_q_rope_bf16(
    device bfloat* q [[buffer(0)]],
    device const float* inv_freq [[buffer(1)]],
    device const uchar* axes [[buffer(2)]],
    device const int* thw [[buffer(3)]],
    constant Hy4IdxRopeParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    if (tg.x >= p.heads || tg.y >= p.T) return;
    const uint tpg = tptg.x * tptg.y;
    device bfloat2* pe = reinterpret_cast<device bfloat2*>(q + (ulong(tg.y) * p.heads + tg.x) * p.D + p.D - p.rope_dim);
    for (uint i = tid; i < (p.rope_dim >> 1u); i += tpg) pe[i] = bfloat2(hy4_rope_pair(float2(pe[i]), i, inv_freq, axes, thw + 3u * tg.y));
}

/** Scores every complete group before the query's own group: `sum_h weight_h * relu(q_h . key)`. */
kernel void hy4_indexpool_score_f32(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* head_w [[buffer(1)]],
    device const bfloat* pool [[buffer(2)]],
    device const int* pos [[buffer(3)]],
    device const int* slot [[buffer(4)]],
    device float* scores [[buffer(5)]],
    constant Hy4IdxScoreParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    threadgroup float4 sq[16u * kHy4IdxDim / 4u];
    threadgroup float sw[16];
    if (tg.y >= p.T || p.heads > 16u || p.D > kHy4IdxDim) return;
    const uint tpg = tptg.x * tptg.y;
    const uint n_groups = uint(pos[tg.y]) / p.R;
    const uint first = tg.x * tpg;
    if (first >= n_groups) return;
    const uint d4 = p.D >> 2u;
    for (uint i = tid; i < p.heads * d4; i += tpg) sq[i] = hy4_load4(q + ulong(tg.y) * p.heads * p.D, i);
    if (tid < p.heads) sw[tid] = float(head_w[tg.y * p.heads + tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint g = first + tid;
    if (g >= n_groups) return;
    device const bfloat* key = pool + (ulong(slot[tg.y]) * p.max_groups + g) * p.D;
    float acc[16] = {0.0f};
    for (uint i = 0u; i < d4; ++i) {
        const float4 k = hy4_load4(key, i);
        for (uint h = 0u; h < p.heads; ++h) acc[h] += dot(k, sq[h * d4 + i]);
    }
    float total = 0.0f;
    for (uint h = 0u; h < p.heads; ++h) total += sw[h] * max(acc[h], 0.0f);
    scores[ulong(tg.y) * p.max_groups + g] = total;
}

/** Maps a score to an unsigned key with the same order, so that both zeros are equal. */
inline uint hy4_order_key(float v) {
    const uint b = as_type<uint>(v == 0.0f ? 0.0f : v);
    return (b & 0x80000000u) != 0u ? ~b : (b | 0x80000000u);
}

/**
 * Lists the candidate rows of each query: its own group up to the query, then the best earlier groups, ties to the
 * lowest index. A radix search finds the lowest selected score, and each thread then emits a contiguous index range.
 */
kernel void hy4_indexpool_topk_select(
    device const float* scores [[buffer(0)]],
    device const int* pos [[buffer(1)]],
    device int* out [[buffer(2)]],
    constant Hy4IdxTopkParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    threadgroup atomic_uint bins[256];
    threadgroup uint above[1024];
    threadgroup uint equal[1024];
    threadgroup uint found[2];
    if (t >= p.T || tpg > 1024u) return;
    device const float* s = scores + ulong(t) * p.max_groups;
    device int* dst = out + ulong(t) * p.candidate_topk;
    const uint n = uint(pos[t]) / p.R;
    const uint want = min(n, p.candidate_topk / p.R - 1u);
    const uint own = uint(pos[t]) - n * p.R + 1u;
    const uint span = (n + tpg - 1u) / tpg;
    const uint begin = min(tid * span, n);
    const uint end = min(begin + span, n);
    const bool all = want == n;

    uint prefix = 0u;
    uint need = want;
    for (uint pass = 0u; pass < 4u && !all; ++pass) {
        const uint shift = 24u - 8u * pass;
        for (uint b = tid; b < 256u; b += tpg) atomic_store_explicit(&bins[b], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = begin; g < end; ++g) {
            const uint key = hy4_order_key(s[g]);
            if (pass != 0u && (key >> (shift + 8u)) != prefix) continue;
            atomic_fetch_add_explicit(&bins[(key >> shift) & 255u], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint left = need;
            uint b = 255u;
            for (;; --b) {
                const uint c = atomic_load_explicit(&bins[b], memory_order_relaxed);
                if (c >= left || b == 0u) break;
                left -= c;
            }
            found[0] = b;
            found[1] = left;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = (prefix << 8u) | found[0];
        need = found[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint n_above = 0u, n_equal = 0u;
    for (uint g = begin; g < end; ++g) {
        const uint key = hy4_order_key(s[g]);
        n_above += uint(all || key > prefix);
        n_equal += uint(!all && key == prefix);
    }
    above[tid] = n_above;
    equal[tid] = n_equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint a = 0u, e = 0u;
        for (uint i = 0u; i < tpg; ++i) {
            const uint ca = above[i];
            const uint ce = equal[i];
            above[i] = a;
            equal[i] = e;
            a += ca;
            e += ce;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint at_above = above[tid];
    uint at_equal = equal[tid];
    const uint equal_base = want - need;
    for (uint g = begin; g < end; ++g) {
        const uint key = hy4_order_key(s[g]);
        uint k = want;
        if (all || key > prefix) k = at_above++;
        else if (key == prefix && at_equal < need) k = equal_base + at_equal++;
        if (k >= want) continue;
        for (uint r = 0u; r < p.R; ++r) dst[own + k * p.R + r] = int(g * p.R + r);
    }
    for (uint i = tid; i < own; i += tpg) dst[i] = int(n * p.R + i);
    for (uint i = own + want * p.R + tid; i < p.candidate_topk; i += tpg) dst[i] = -1;
}

/** Selects the experts of each row by `sigmoid(logit) + bias`, ties to the lowest index, and scales their weights. */
kernel void hy4_latent_moe_route_f32(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device int* ids [[buffer(2)]],
    device float* weights [[buffer(3)]],
    constant Hy4RouteParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (t >= p.T || sg != 0u || p.E > 1024u || p.K > 32u) return;
    const uint n = (p.E + 31u) >> 5u;
    float prob[32];
    float score[32];
    for (uint i = 0u; i < n; ++i) {
        const uint e = i * 32u + lane;
        prob[i] = e < p.E ? hy4_sigmoid(logits[ulong(t) * p.E + e]) : 0.0f;
        score[i] = e < p.E ? prob[i] + bias[e] : -INFINITY;
    }
    float picked = 0.0f;
    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint best = 0u;
        for (uint i = 1u; i < n; ++i) best = score[i] > score[best] ? i : best;
        const float top = simd_max(score[best]);
        const uint own = score[best] == top ? best * 32u + lane : 0xFFFFFFFFu;
        const uint e = simd_min(own);
        const float w = simd_max(own == e ? prob[best] : 0.0f);
        if (own == e) score[best] = -INFINITY;
        if (lane == k) picked = w;
        if (lane == 0u) ids[t * p.K + k] = int(e);
        total += w;
    }
    const float denom = p.norm_topk != 0u && total > 1e-20f ? total : 1.0f;
    if (lane < p.K) weights[t * p.K + lane] = picked / denom * p.scale;
}

/** Rotates one signed block of 128 values, four per lane, and stores it. */
inline void hy4_rot_store(float4 a, device const uint* signs, device float* dst, uint at, uint lane) {
    a = qs_apply_sign4(a, signs, at);
    float v0 = a.x, v1 = a.y, v2 = a.z, v3 = a.w;
    qs_fwht128_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device float4*>(dst + at) = float4(v0, v1, v2, v3);
}

/** Gate and up projection of one expert, clamped SwiGLU, and the input rotation of its down projection. */
kernel void hy4_fitq2_moe_fused_gu_clamped_swiglu_rot_f32(
    device const float* x_rot [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const Hy4ExpertDesc* descs [[buffer(2)]],
    device const uint* streams [[buffer(3)]],
    device const half* srow [[buffer(4)]],
    device const uint* dn_signs [[buffer(5)]],
    device float* act_rot [[buffer(6)]],
    constant Hy4MoeGuParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 y[64];
    if (tg.y >= p.T * p.K_top || tg.x * 128u >= p.inter || p.dn_rot_in != 128u || ids[tg.y] < 0) return;
    const Hy4ExpertDesc d = descs[ids[tg.y]];
    device const float* x = x_rot + ulong(tg.y / p.K_top) * p.D;
    const uint nt_n = p.inter >> 3u;
    threadgroup float* yf = reinterpret_cast<threadgroup float*>(y);
    for (uint part = 0u; part < 2u; ++part) {
        const uint ti = (part * p.inter + tg.x * 128u) / 16u + sg;
        const float acc = Fitq2DynamicTrellisDecoder::gemv_tile16_acc_ti_dyn(
            x, streams + d.gu_streams_off, ti, nt_n, p.D >> 4u, d.gu_code_id, d.gu_centre, lane);
        if ((lane & 1u) == 0u) {
            const uint row = ti * 16u + (lane >> 1u);
            yf[part * 128u + sg * 16u + (lane >> 1u)] = acc * d.gu_unit * float(srow[d.gu_srow_off + row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    hy4_rot_store(hy4_clamped_swiglu(y[lane], y[32u + lane], p.swiglu_limit), dn_signs + d.dn_isigns_off,
                  act_rot + ulong(tg.y) * p.inter, tg.x * 128u + lane * 4u, lane);
}

/** Clamped SwiGLU of stored gate and up rows, and the input rotation of the down projection. */
kernel void hy4_moe_mid_clamped_swiglu_rot_f32(
    device const float* gate_up [[buffer(0)]],
    device const uint* dn_signs [[buffer(1)]],
    device float* act_rot [[buffer(2)]],
    constant Hy4MoeMidParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= p.slots || tg.x * 128u >= p.inter || p.dn_rot_in != 128u || sg != 0u) return;
    const uint at = tg.x * 128u + lane * 4u;
    device const float* row = gate_up + ulong(tg.y) * 2u * p.inter + at;
    const float4 g = *reinterpret_cast<device const float4*>(row);
    const float4 u = *reinterpret_cast<device const float4*>(row + p.inter);
    hy4_rot_store(hy4_clamped_swiglu(g, u, p.swiglu_limit), dn_signs, act_rot + ulong(tg.y) * p.inter, at, lane);
}

/** Clamped SwiGLU of stored gate and up rows, and per-expert input rotation of the down projection. */
kernel void hy4_moe_mid_clamped_swiglu_rot_desc_f32(
    device const float* gate_up [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const Hy4ExpertDesc* descs [[buffer(2)]],
    device const uint* dn_signs [[buffer(3)]],
    device float* act_rot [[buffer(4)]],
    constant Hy4MoeMidParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tg.y >= p.slots || tg.x * 128u >= p.inter || p.dn_rot_in != 128u || sg != 0u) return;
    const int eid = ids[tg.y];
    if (eid < 0) return;
    const uint at = tg.x * 128u + lane * 4u;
    device const float* row = gate_up + ulong(tg.y) * 2u * p.inter + at;
    const float4 g = *reinterpret_cast<device const float4*>(row);
    const float4 u = *reinterpret_cast<device const float4*>(row + p.inter);
    hy4_rot_store(hy4_clamped_swiglu(g, u, p.swiglu_limit), dn_signs + descs[uint(eid)].dn_isigns_off,
                  act_rot + ulong(tg.y) * p.inter, at, lane);
}

/** Sums the weighted expert outputs of each row. */
kernel void hy4_moe_reduce_bf16(
    device const float* expert_out [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Hy4MoeReduceParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    for (uint i = tid; i < (p.D >> 2u); i += tpg) {
        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.K_top; ++k) {
            const ulong slot = ulong(t) * p.K_top + k;
            acc += weights[slot] * reinterpret_cast<device const float4*>(expert_out + slot * p.D)[i];
        }
        hy4_store4(out + ulong(t) * p.D, i, acc);
    }
}

/** SwiGLU of BF16 gate and up vectors. A positive limit clamps the gate from above and the up part on both sides. */
kernel void hy4_swiglu_bf16(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Hy4SwigluParams& p [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i < p.n) out[i] = bfloat(hy4_clamped_swiglu(float4(float(gate[i])), float4(float(up[i])), p.limit).x);
}

/** Normalizes one row of `H` values. */
inline void hy4_norm_row(
    device const bfloat* x, device const bfloat* norm, device bfloat* out, uint H, float eps, threadgroup float* s,
    uint tid, uint tpg, uint sg, uint n_sg)
{
    const float inv = rsqrt(hy4_sq_sum(x, H, tid, tpg, s, sg, n_sg) / float(H) + eps);
    for (uint i = tid; i < (H >> 2u); i += tpg) hy4_store4(out, i, hy4_load4(x, i) * inv * hy4_load4(norm, i));
}

/** Concatenates the normalized anchor embedding and target hidden state of each draft block. */
kernel void hy4_dfly_mtp_fusion_prep_bf16(
    device const bfloat* blocks [[buffer(0)]],
    device const bfloat* hidden [[buffer(1)]],
    device const bfloat* embed_norm [[buffer(2)]],
    device const bfloat* hidden_norm [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant Hy4FusionPrepParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (tg.x >= 2u || tg.y >= p.G) return;
    device const bfloat* x = tg.x == 0u ? blocks + ulong(tg.y) * p.Q * p.H : hidden + ulong(tg.y) * p.H;
    hy4_norm_row(x, tg.x == 0u ? embed_norm : hidden_norm, out + (ulong(tg.y) * 2u + tg.x) * p.H, p.H, p.eps, s,
                 tid, tptg.x * tptg.y, sg, n_sg);
}

/** Adds the gated fused state to the first row of each draft block, or to its first three rows. */
kernel void hy4_dfly_mtp_fusion_add_bf16(
    device bfloat* blocks [[buffer(0)]],
    device const bfloat* fused [[buffer(1)]],
    device const bfloat* gate0 [[buffer(2)]],
    device const bfloat* gate1 [[buffer(3)]],
    device const bfloat* gate2 [[buffer(4)]],
    constant Hy4FusionAddParams& p [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (g >= p.G) return;
    device bfloat* b = blocks + ulong(g) * p.Q * p.H;
    const uint rows = min(p.fuse012 != 0u ? 3u : 1u, p.Q);
    for (uint i = tid; i < (p.H >> 2u); i += tpg) {
        const float4 f = hy4_load4(fused + ulong(g) * p.H, i);
        for (uint r = 0u; r < rows; ++r) {
            device const bfloat* gate = r == 0u ? gate0 : (r == 1u ? gate1 : gate2);
            hy4_store4(b + r * p.H, i, hy4_load4(b + r * p.H, i) + hy4_load4(gate, i) * f);
        }
    }
}

/** Lists the KV rows visible to each draft query: target top-k before the local window, the window, and the block. */
kernel void hy4_dfly_build_reuse_indices(
    device const int* topk [[buffer(0)]],
    device int* out [[buffer(1)]],
    constant Hy4ReuseIndexParams& p [[buffer(2)]],
    uint q [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (q >= p.Q) return;
    const uint width = p.topk_len + p.local_window + p.Q;
    const int window_start = p.anchor_pos - int(p.local_window);
    device int* dst = out + ulong(q) * width;
    for (uint i = tid; i < width; i += tpg) {
        int v;
        if (i < p.topk_len) v = topk[i] < window_start ? topk[i] : -1;
        else if (i < p.topk_len + p.local_window) v = max(window_start + int(i - p.topk_len), -1);
        else v = i - p.topk_len - p.local_window <= q ? p.anchor_pos + int(i - p.topk_len - p.local_window) : -1;
        dst[i] = v;
    }
}

/** Normalizes the previous-token embeddings for DFly2.1 logit correction. */
kernel void hy4_dfly_lc_embed_norm_bf16(
    device const bfloat* embed [[buffer(0)]],
    device const int* prev [[buffer(1)]],
    device const bfloat* embed_norm [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Hy4LcPrepParams& p [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (g >= p.G) return;
    const uint id = min(uint(max(prev[g], 0)), p.vocab - 1u);
    hy4_norm_row(embed + ulong(id) * p.H, embed_norm, out + ulong(g) * p.H, p.H, p.eps, s, tid, tpg, sg, n_sg);
}

struct Hy4StridedLinearParams { uint M; uint N; uint K; uint ldw; uint w_off; };

/** Multiplies `M` BF16 rows by a strided slice `[N, K]` starting at column `w_off` of a `[N, ldw]` BF16 matrix. */
kernel void hy4_bf16_linear_strided_t(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant Hy4StridedLinearParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = tgid * 4u + sg;
    if (n >= p.N) return;
    device const bfloat* w_row = w + ulong(n) * p.ldw + p.w_off;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w_row);
    const uint k4 = p.K >> 2u;
    for (uint m0 = 0u; m0 < p.M; m0 += 4u) {
        const uint rem = min(4u, p.M - m0);
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + ulong(m0) * p.K);
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + ulong(m0 + (rem > 1u ? 1u : 0u)) * p.K);
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + ulong(m0 + (rem > 2u ? 2u : 0u)) * p.K);
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + ulong(m0 + (rem > 3u ? 3u : 0u)) * p.K);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            const float4 wv = float4(w4[i]);
            a0 += dot(float4(x0[i]), wv);
            if (rem > 1u) a1 += dot(float4(x1[i]), wv);
            if (rem > 2u) a2 += dot(float4(x2[i]), wv);
            if (rem > 3u) a3 += dot(float4(x3[i]), wv);
        }
        a0 = simd_sum(a0);
        if (rem > 1u) a1 = simd_sum(a1);
        if (rem > 2u) a2 = simd_sum(a2);
        if (rem > 3u) a3 = simd_sum(a3);
        if (lane == 0u) {
            y[ulong(m0) * p.N + n] = bfloat(a0);
            if (rem > 1u) y[ulong(m0 + 1u) * p.N + n] = bfloat(a1);
            if (rem > 2u) y[ulong(m0 + 2u) * p.N + n] = bfloat(a2);
            if (rem > 3u) y[ulong(m0 + 3u) * p.N + n] = bfloat(a3);
        }
    }
}

/** Computes `silu(gate_e + gate_h) * (up_e + up_h)` in BF16 for split DFly2.1 logit correction. */
kernel void hy4_dfly_swiglu_add_bf16(
    device const bfloat* gate_e [[buffer(0)]],
    device const bfloat* up_e [[buffer(1)]],
    device const bfloat* gate_h [[buffer(2)]],
    device const bfloat* up_h [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant Hy4SwigluParams& p [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= p.n) return;
    const float g = float(gate_e[i]) + float(gate_h[i]);
    const float u = float(up_e[i]) + float(up_h[i]);
    out[i] = bfloat((g / (1.0f + exp(-g))) * u);
}

/** Concatenates the normalized draft hidden state and the embedding of the previous token. */
kernel void hy4_dfly_lc_prep_bf16(
    device const bfloat* hidden [[buffer(0)]],
    device const bfloat* embed [[buffer(1)]],
    device const int* prev [[buffer(2)]],
    device const bfloat* hidden_norm [[buffer(3)]],
    device const bfloat* embed_norm [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Hy4LcPrepParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (tg.x >= 2u || tg.y >= p.G) return;
    const uint id = min(uint(max(prev[tg.y], 0)), p.vocab - 1u);
    device const bfloat* x = tg.x == 0u ? hidden + ulong(tg.y) * p.H : embed + ulong(id) * p.H;
    hy4_norm_row(x, tg.x == 0u ? hidden_norm : embed_norm, out + (ulong(tg.y) * 2u + tg.x) * p.H, p.H, p.eps, s,
                 tid, tptg.x * tptg.y, sg, n_sg);
}

/** Adds the scaled low-rank logit correction to each row of draft logits. */
kernel void hy4_dfly_lc_out_add_f32(
    device const bfloat* low [[buffer(0)]],
    device const bfloat* out_w [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant Hy4LcOutParams& p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint v = tg * n_sg + sg;
    if (v >= p.vocab) return;
    for (uint g = 0u; g < p.G; ++g) {
        float acc = 0.0f;
        for (uint i = lane; i < (p.rank >> 2u); i += 32u) acc += dot(hy4_load4(out_w + ulong(v) * p.rank, i), hy4_load4(low + g * p.rank, i));
        acc = simd_sum(acc) * p.lc_scale;
        if (lane == 0u) logits[ulong(g) * p.vocab + v] += acc;
    }
}

/** Probability that a draft token is accepted, from its hidden state and optionally the logit-correction state. */
kernel void hy4_dfly_confidence_head_f32(
    device const bfloat* hidden [[buffer(0)]],
    device const bfloat* low [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Hy4ConfidenceParams& p [[buffer(4)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (g >= p.G) return;
    float acc = 0.0f;
    for (uint i = tid; i < (p.H >> 2u); i += tpg) acc += dot(hy4_load4(hidden + ulong(g) * p.H, i), hy4_load4(w, i));
    if (p.with_lc != 0u) {
        for (uint i = tid; i < (p.rank >> 2u); i += tpg) acc += p.lc_scale * dot(hy4_load4(low + g * p.rank, i), hy4_load4(w + p.H, i));
    }
    const float total = hy4_tg_sum(acc, s, sg, n_sg) + p.bias;
    if (tid == 0u) out[g] = hy4_sigmoid(total);
}

/** Coordinate of a patch in the position table: the two cells around it and the weight of the second. */
struct Hy4GridSample {
    uint lo;
    uint hi;
    float w;
};

inline Hy4GridSample hy4_grid_sample(uint i, uint size, uint edge, bool stored) {
    Hy4GridSample g;
    g.lo = i;
    g.hi = i;
    g.w = 0.0f;
    if (stored) return g;
    const float at = clamp((float(i) + 0.5f) * (float(edge) / (float(size) + 0.1f)) - 0.5f, 0.0f, float(edge - 1u));
    g.lo = uint(at);
    g.hi = min(g.lo + 1u, edge - 1u);
    g.w = at - float(g.lo);
    return g;
}

/** Projects image patches and adds the resampled position table, whose first row is unused. */
kernel void hy4_vit_embed_f32(
    device const float* patches [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    device const bfloat* table [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Hy4VitEmbedParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    const uint d = tg.x * tptg.x * tptg.y + tid;
    if (d >= p.H || tg.y >= p.rows * p.cols) return;
    device const float* x = patches + ulong(tg.y) * p.patch_dim;
    device const bfloat* wd = w + ulong(d) * p.patch_dim;
    float acc = float(b[d]);
    for (uint k = 0u; k < p.patch_dim; ++k) acc = fma(float(wd[k]), x[k], acc);
    const bool stored = p.rows == p.edge && p.cols == p.edge;
    const Hy4GridSample r = hy4_grid_sample(tg.y / p.cols, p.rows, p.edge, stored);
    const Hy4GridSample c = hy4_grid_sample(tg.y % p.cols, p.cols, p.edge, stored);
    device const bfloat* cells = table + p.H + d;
    const float top = mix(float(cells[ulong(r.lo * p.edge + c.lo) * p.H]), float(cells[ulong(r.lo * p.edge + c.hi) * p.H]), c.w);
    const float low = mix(float(cells[ulong(r.hi * p.edge + c.lo) * p.H]), float(cells[ulong(r.hi * p.edge + c.hi) * p.H]), c.w);
    out[ulong(tg.y) * p.H + d] = acc + mix(top, low, r.w);
}

/** LayerNorm with weight and bias. */
kernel void hy4_vit_layernorm_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Hy4VitNormParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (t >= p.n) return;
    device const float* row = x + ulong(t) * p.H;
    float mean = 0.0f, var = 0.0f;
    for (uint d = tid; d < p.H; d += tpg) mean += row[d];
    mean = hy4_tg_sum(mean, s, sg, n_sg) / float(p.H);
    for (uint d = tid; d < p.H; d += tpg) var += (row[d] - mean) * (row[d] - mean);
    const float inv = rsqrt(hy4_tg_sum(var, s, sg, n_sg) / float(p.H) + p.eps);
    for (uint d = tid; d < p.H; d += tpg) out[ulong(t) * p.H + d] = fma((row[d] - mean) * inv, float(w[d]), float(b[d]));
}

/** Linear layer with bias. Each threadgroup computes 8 rows of 32 outputs, one value per thread. */
kernel void hy4_vit_linear_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Hy4VitLinearParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint o = tg.x * 32u + (tid & 31u);
    const uint r = tg.y * 8u + (tid >> 5u);
    if (o >= p.out || r >= p.n) return;
    device const float* xr = x + ulong(r) * p.in;
    device const bfloat* wo = w + ulong(o) * p.in;
    float4 acc = float4(0.0f);
    const uint in4 = p.in >> 2u;
    for (uint k = 0u; k < in4; ++k) acc = fma(hy4_load4(wo, k), reinterpret_cast<device const float4*>(xr)[k], acc);
    float v = float(b[o]) + acc.x + acc.y + acc.z + acc.w;
    for (uint k = in4 << 2u; k < p.in; ++k) v = fma(float(wo[k]), xr[k], v);
    y[ulong(r) * p.out + o] = v;
}

/** Full attention of one query and head. Every lane visits its own keys and keeps its own softmax average. */
kernel void hy4_vit_attn_f32(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Hy4VitAttnParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint row = p.first_query + tg.y;
    const uint d4 = p.head_dim >> 2u;
    if (tg.x >= p.heads || row >= p.n || d4 > 18u || sg != 0u) return;
    const uint H = p.heads * p.head_dim;
    const uint o = tg.x * p.head_dim;
    const float scale = rsqrt(float(p.head_dim));
    float4 ql[18];
    float4 acc[18];
    device const float4* q4 = reinterpret_cast<device const float4*>(q + ulong(row) * H + o);
    for (uint d = 0u; d < d4; ++d) {
        ql[d] = q4[d] * scale;
        acc[d] = float4(0.0f);
    }
    float top = -INFINITY;
    float sum = 0.0f;
    for (uint j = lane; j < p.n; j += 32u) {
        device const float4* kj = reinterpret_cast<device const float4*>(k + ulong(j) * H + o);
        device const float4* vj = reinterpret_cast<device const float4*>(v + ulong(j) * H + o);
        float s = 0.0f;
        for (uint d = 0u; d < d4; ++d) s += dot(ql[d], kj[d]);
        const float next = max(top, s);
        const float keep = sum > 0.0f ? exp(top - next) : 0.0f;
        const float weight = exp(s - next);
        for (uint d = 0u; d < d4; ++d) acc[d] = acc[d] * keep + weight * vj[d];
        sum = sum * keep + weight;
        top = next;
    }
    const float best = simd_max(top);
    const float share = sum > 0.0f ? exp(top - best) : 0.0f;
    const float inv = 1.0f / simd_sum(sum * share);
    device float4* dst = reinterpret_cast<device float4*>(out + ulong(row) * H + o);
    for (uint d = 0u; d < d4; ++d) {
        const float4 total = simd_sum(acc[d] * share) * inv;
        if (lane == 0u) dst[d] = total;
    }
}

/** Complementary error function with a relative error below 1.2e-7. */
inline float hy4_erfc(float x) {
    const float z = fabs(x);
    const float t = 1.0f / (1.0f + 0.5f * z);
    const float poly = t * (1.00002368f + t * (0.37409196f + t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f +
                       t * (-1.13520398f + t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f))))))));
    const float r = t * exp(-z * z - 1.26551223f + poly);
    return x >= 0.0f ? r : 2.0f - r;
}

/** GELU without the tanh approximation, in place. */
kernel void hy4_vit_gelu_f32(
    device float* x [[buffer(0)]],
    constant Hy4VitSizeParams& p [[buffer(1)]],
    uint i [[thread_position_in_grid]])
{
    if (i < p.n) x[i] = 0.5f * x[i] * hy4_erfc(-x[i] * M_SQRT1_2_F);
}

/** Adds `y` to `x` in place. */
kernel void hy4_vit_add_f32(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    constant Hy4VitSizeParams& p [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i < p.n) x[i] += y[i];
}

/** RMSNorms each patch and stores every `merge x merge` cell as `[H, merge, merge]`. */
kernel void hy4_vit_merge_gather_f32(
    device const float* x [[buffer(0)]],
    device const bfloat* norm [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Hy4VitGatherParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    threadgroup float s[32];
    if (t >= p.rows * p.cols) return;
    device const float* row = x + ulong(t) * p.H;
    float sq = 0.0f;
    for (uint d = tid; d < p.H; d += tpg) sq += row[d] * row[d];
    const float inv = rsqrt(hy4_tg_sum(sq, s, sg, n_sg) / float(p.H) + p.eps);
    const uint r = t / p.cols;
    const uint c = t % p.cols;
    const uint area = p.merge * p.merge;
    device float* cell = out + ulong(r / p.merge * (p.cols / p.merge) + c / p.merge) * p.H * area + (r % p.merge) * p.merge + c % p.merge;
    for (uint d = tid; d < p.H; d += tpg) cell[d * area] = row[d] * inv * float(norm[d]);
}

/** Writes merged cells as BF16 and ends every row of cells with the newline embedding. */
kernel void hy4_vit_write_rows_bf16(
    device const float* x [[buffer(0)]],
    device const bfloat* newline [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Hy4VitRowsParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    if (tg.x > p.cols || tg.y >= p.rows) return;
    device bfloat* dst = out + (ulong(tg.y) * (p.cols + 1u) + tg.x) * p.H;
    device const float* src = x + (ulong(tg.y) * p.cols + tg.x) * p.H;
    for (uint d = tid; d < p.H; d += tptg.x * tptg.y) dst[d] = tg.x == p.cols ? newline[d] : bfloat(src[d]);
}

struct Hy4GroupSortParams { uint T; uint K; uint E; };

/** Lists the `(row, rank)` slots of each expert as a contiguous range. Handles up to 1024 experts with 1024 threads. */
kernel void hy4_moe_group_sort(
    device const int* ids [[buffer(0)]],
    device uint* offsets [[buffer(1)]],
    device uint* counts [[buffer(2)]],
    device int* sorted [[buffer(3)]],
    constant Hy4GroupSortParams& p [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    threadgroup atomic_uint bins[1024];
    threadgroup uint start[1024];
    if (p.E > 1024u) return;
    for (uint e = tid; e < p.E; e += tpg) atomic_store_explicit(&bins[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = p.T * p.K;
    for (uint i = tid; i < n; i += tpg) {
        if (ids[i] >= 0) atomic_fetch_add_explicit(&bins[ids[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint at = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            const uint c = atomic_load_explicit(&bins[e], memory_order_relaxed);
            start[e] = at;
            offsets[e] = at;
            counts[e] = c;
            at += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.E; e += tpg) atomic_store_explicit(&bins[e], start[e], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += tpg) {
        if (ids[i] >= 0) sorted[atomic_fetch_add_explicit(&bins[ids[i]], 1u, memory_order_relaxed)] = int(i);
    }
}

struct Hy4GroupSortActiveParams { uint T; uint K; uint E; uint gu_bx; uint dn_bx; };

/** Groups routed expert slots by expert id and emits a compact active-expert list with indirect dispatch grids. */
kernel void hy4_moe_group_sort_active(
    device const int* ids [[buffer(0)]],
    device uint* offsets [[buffer(1)]],
    device uint* counts [[buffer(2)]],
    device int* sorted [[buffer(3)]],
    device uint* active [[buffer(4)]],
    device uint* grids [[buffer(5)]],
    constant Hy4GroupSortActiveParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    threadgroup atomic_uint bins[1024];
    threadgroup uint start[1024];
    if (p.E > 1024u) return;
    for (uint e = tid; e < p.E; e += tpg) atomic_store_explicit(&bins[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = p.T * p.K;
    for (uint i = tid; i < n; i += tpg) {
        if (ids[i] >= 0) atomic_fetch_add_explicit(&bins[ids[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint at = 0u;
        uint na = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            const uint c = atomic_load_explicit(&bins[e], memory_order_relaxed);
            start[e] = at;
            offsets[e] = at;
            counts[e] = c;
            at += c;
            if (c > 0u) active[na++] = e;
        }
        grids[0] = p.gu_bx;
        grids[1] = na;
        grids[2] = 1u;
        grids[3] = p.dn_bx;
        grids[4] = na;
        grids[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < p.E; e += tpg) atomic_store_explicit(&bins[e], start[e], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n; i += tpg) {
        if (ids[i] >= 0) sorted[atomic_fetch_add_explicit(&bins[ids[i]], 1u, memory_order_relaxed)] = int(i);
    }
}

struct Hy4SplitKLinearParams { uint M; uint N; uint K; uint S; float unit; float centre; uint out_fp32; };

/** Accumulates one 16-row tile with software-pipelined strided Split-K and compile-time row specialization. */
template <uint Code, uint MaxR>
inline void hy4_linear_4ti_sk_acc(
    device const float* x, device const uint* streams, constant Hy4SplitKLinearParams& p,
    uint ti, uint ks, uint stride_k, uint lane, uint rows, thread float* acc)
{
    const uint nt_n = p.N >> 4u;
    const uint nt_k = p.K >> 4u;
    if (ks >= nt_k) return;
    const uint at = (lane & 1u) * 8u;
    const float4 centre = float4(p.centre);
    const typename Fitq2TrellisDecoder<Code>::LaneCtx ctx = Fitq2TrellisDecoder<Code>::make_ctx(lane);
    const ulong wstride = ulong(stride_k) * ulong(nt_n) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    device const uint* tw = streams + (ulong(ks) * ulong(nt_n) + ulong(ti)) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    typename Fitq2TrellisDecoder<Code>::Regs cur_regs;
    Fitq2TrellisDecoder<Code>::load_regs(tw, lane, cur_regs);
    if (rows == 1u) {
        float a = 0.0f;
        for (uint tj = ks; tj + stride_k < nt_k; tj += stride_k) {
            tw += wstride;
            typename Fitq2TrellisDecoder<Code>::Regs next_regs;
            Fitq2TrellisDecoder<Code>::load_regs(tw, lane, next_regs);
            uint r0, r1;
            Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
            const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
            const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
            device const float4* v = reinterpret_cast<device const float4*>(x + tj * 16u + at);
            a += dot(v[0], w0) + dot(v[1], w1);
            cur_regs = next_regs;
        }
        const uint last_tj = ks + ((nt_k - 1u - ks) / stride_k) * stride_k;
        uint r0, r1;
        Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
        const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
        const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
        device const float4* v = reinterpret_cast<device const float4*>(x + last_tj * 16u + at);
        a += dot(v[0], w0) + dot(v[1], w1);
        acc[0] = a;
        return;
    }
    for (uint tj = ks; tj + stride_k < nt_k; tj += stride_k) {
        tw += wstride;
        typename Fitq2TrellisDecoder<Code>::Regs next_regs;
        Fitq2TrellisDecoder<Code>::load_regs(tw, lane, next_regs);
        uint r0, r1;
        Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
        const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
        const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
        for (uint m = 0u; m < rows; ++m) {
            device const float4* v = reinterpret_cast<device const float4*>(x + ulong(m) * p.K + tj * 16u + at);
            acc[m] += dot(v[0], w0) + dot(v[1], w1);
        }
        cur_regs = next_regs;
    }
    const uint last_tj = ks + ((nt_k - 1u - ks) / stride_k) * stride_k;
    uint r0, r1;
    Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
    const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
    const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
    for (uint m = 0u; m < rows; ++m) {
        device const float4* v = reinterpret_cast<device const float4*>(x + ulong(m) * p.K + last_tj * 16u + at);
        acc[m] += dot(v[0], w0) + dot(v[1], w1);
    }
}

template <uint MaxR>
inline void hy4_linear_splitk_dispatch(
    device const float* x_rot, device const uint* streams, device float* partial,
    constant Hy4SplitKLinearParams& p, uint2 tg, uint sg, uint lane, uint rows, threadgroup float* buf)
{
    const uint ti_loc = sg & 3u;
    const uint ks_loc = sg >> 2u;
    const uint ti = tg.x * 4u + ti_loc;
    const uint ks = tg.y * 2u + ks_loc;
    const uint stride_k = p.S * 2u;
    float acc[MaxR] = {0.0f};
    switch (kHy4Fitq2Code) {
        case 0u: hy4_linear_4ti_sk_acc<0u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 1u: hy4_linear_4ti_sk_acc<1u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 2u: hy4_linear_4ti_sk_acc<2u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 3u: hy4_linear_4ti_sk_acc<3u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 4u: hy4_linear_4ti_sk_acc<4u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 5u: hy4_linear_4ti_sk_acc<5u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 6u: hy4_linear_4ti_sk_acc<6u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 7u: hy4_linear_4ti_sk_acc<7u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 8u: hy4_linear_4ti_sk_acc<8u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 9u: hy4_linear_4ti_sk_acc<9u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 10u: hy4_linear_4ti_sk_acc<10u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 11u: hy4_linear_4ti_sk_acc<11u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 12u: hy4_linear_4ti_sk_acc<12u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        case 13u: hy4_linear_4ti_sk_acc<13u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
        default: hy4_linear_4ti_sk_acc<14u, MaxR>(x_rot, streams, p, ti, ks, stride_k, lane, rows, acc); break;
    }
    const uint r = lane >> 1u;
    const uint row = ti * 16u + r;
    for (uint m0 = 0u; m0 < rows; m0 += 8u) {
        const uint cm = min(8u, rows - m0);
        for (uint j = 0u; j < cm; ++j) {
            const float v = acc[m0 + j] + simd_shuffle_xor(acc[m0 + j], ushort(1));
            if ((lane & 1u) == 0u && ks_loc == 1u) buf[(j * 4u + ti_loc) * 16u + r] = v;
            acc[m0 + j] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_loc == 0u && (lane & 1u) == 0u) {
            for (uint j = 0u; j < cm; ++j) {
                partial[(ulong(m0 + j) * p.S + tg.y) * p.N + row] = acc[m0 + j] + buf[(j * 4u + ti_loc) * 16u + r];
            }
        }
        if (m0 + 8u < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/** Grid Split-K packed linear processing four contiguous 16-row tiles per threadgroup for up to 32 rows. */
kernel void hy4_fitq2_linear_small_splitk_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant Hy4SplitKLinearParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[8u * 4u * 16u];
    const uint rows = kHy4Rows != 0u ? kHy4Rows : p.M;
    const uint ti = tg.x * 4u + (sg & 3u);
    if (ti * 16u >= p.N || rows > 32u) return;
    if (rows <= 8u) hy4_linear_splitk_dispatch<8u>(x_rot, streams, partial, p, tg, sg, lane, rows, buf);
    else if (rows <= 16u) hy4_linear_splitk_dispatch<16u>(x_rot, streams, partial, p, tg, sg, lane, rows, buf);
    else if (rows <= 24u) hy4_linear_splitk_dispatch<24u>(x_rot, streams, partial, p, tg, sg, lane, rows, buf);
    else hy4_linear_splitk_dispatch<32u>(x_rot, streams, partial, p, tg, sg, lane, rows, buf);
}

/** Reduces Split-K partial sums, applies row scale, and writes BF16 or FP32 outputs. */
kernel void hy4_fitq2_linear_splitk_reduce(
    device const float* partial [[buffer(0)]],
    device const half* srow [[buffer(1)]],
    device bfloat* y_bf [[buffer(2)]],
    device float* y_f32 [[buffer(3)]],
    constant Hy4SplitKLinearParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.x;
    const uint m = gid.y;
    if (row >= p.N || m >= p.M) return;
    float tot = 0.0f;
    for (uint s = 0u; s < p.S; ++s) tot += partial[(ulong(m) * p.S + s) * p.N + row];
    const float v = tot * p.unit * float(srow[row]);
    if (p.out_fp32 != 0u) y_f32[ulong(m) * p.N + row] = v;
    else y_bf[ulong(m) * p.N + row] = bfloat(v);
}

/** Accumulates one tile row range for `M` input rows with software-pipelined tile loads, hoisted decoder context, and scalar M=1 fast path. */
template <uint Code>
inline void hy4_linear_small_acc(
    device const float* x, device const uint* streams, constant Hy4LinearParams& p, uint ti, uint sg, uint n_sg, uint lane,
    thread float* acc)
{
    const uint rows = kHy4Rows != 0u ? kHy4Rows : p.M;
    const uint nt_n = p.N >> 4u;
    const uint nt_k = p.K >> 4u;
    if (sg >= nt_k) return;
    const uint at = (lane & 1u) * 8u;
    const float4 centre = float4(p.centre);
    const typename Fitq2TrellisDecoder<Code>::LaneCtx ctx = Fitq2TrellisDecoder<Code>::make_ctx(lane);
    const ulong wstride = ulong(n_sg) * ulong(nt_n) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    device const uint* tw = streams + (ulong(sg) * ulong(nt_n) + ulong(ti)) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    typename Fitq2TrellisDecoder<Code>::Regs cur_regs;
    Fitq2TrellisDecoder<Code>::load_regs(tw, lane, cur_regs);
    if (rows == 1u) {
        float a = 0.0f;
        for (uint tj = sg; tj + n_sg < nt_k; tj += n_sg) {
            tw += wstride;
            typename Fitq2TrellisDecoder<Code>::Regs next_regs;
            Fitq2TrellisDecoder<Code>::load_regs(tw, lane, next_regs);
            uint r0, r1;
            Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
            const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
            const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
            device const float4* v = reinterpret_cast<device const float4*>(x + tj * 16u + at);
            a += dot(v[0], w0) + dot(v[1], w1);
            cur_regs = next_regs;
        }
        const uint last_tj = sg + ((nt_k - 1u - sg) / n_sg) * n_sg;
        uint r0, r1;
        Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
        const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
        const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
        device const float4* v = reinterpret_cast<device const float4*>(x + last_tj * 16u + at);
        a += dot(v[0], w0) + dot(v[1], w1);
        acc[0] = a;
        return;
    }
    for (uint tj = sg; tj + n_sg < nt_k; tj += n_sg) {
        tw += wstride;
        typename Fitq2TrellisDecoder<Code>::Regs next_regs;
        Fitq2TrellisDecoder<Code>::load_regs(tw, lane, next_regs);
        uint r0, r1;
        Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
        const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
        const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
        const uint off = tj * 16u + at;
        for (uint m = 0u; m < rows; ++m) {
            device const float4* v = reinterpret_cast<device const float4*>(x + ulong(m) * p.K + off);
            acc[m] += dot(v[0], w0) + dot(v[1], w1);
        }
        cur_regs = next_regs;
    }
    const uint last_tj = sg + ((nt_k - 1u - sg) / n_sg) * n_sg;
    uint r0, r1;
    Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
    const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
    const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
    const uint off = last_tj * 16u + at;
    for (uint m = 0u; m < rows; ++m) {
        device const float4* v = reinterpret_cast<device const float4*>(x + ulong(m) * p.K + off);
        acc[m] += dot(v[0], w0) + dot(v[1], w1);
    }
}

struct Hy4MoeGroupedDecodeGuParams { uint T; uint K_top; uint E; uint D; uint inter; uint dn_rot_in; float swiglu_limit; };
struct Hy4MoeGroupedDecodeDnParams { uint T; uint K_top; uint E; uint D; uint inter; };

/** Accumulates one 16-row expert gate or up tile across up to eight routed tokens sharing that expert. */
template <uint Code>
inline void hy4_moe_gu_grouped_acc(
    device const float* x_rot, device const uint* streams, uint ti, uint nt_n, uint nt_k, uint D, float centre_s,
    const thread uint* tok_idx, uint cm, uint lane, thread float* acc)
{
    const uint at = (lane & 1u) * 8u;
    const float4 centre = float4(centre_s);
    const typename Fitq2TrellisDecoder<Code>::LaneCtx ctx = Fitq2TrellisDecoder<Code>::make_ctx(lane);
    for (uint tj = 0u; tj < nt_k; ++tj) {
        device const uint* tw = streams + (ulong(tj) * nt_n + ti) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
        typename Fitq2TrellisDecoder<Code>::Regs regs;
        Fitq2TrellisDecoder<Code>::load_regs(tw, lane, regs);
        uint r0, r1;
        Fitq2TrellisDecoder<Code>::decode_pair(regs, ctx, r0, r1);
        const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
        const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
        for (uint m = 0u; m < cm; ++m) {
            device const float4* v = reinterpret_cast<device const float4*>(x_rot + ulong(tok_idx[m]) * D + tj * 16u + at);
            acc[m] += dot(v[0], w0) + dot(v[1], w1);
        }
    }
}

/** Specialized expert-grouped gate/up projection with clamped SwiGLU and input rotation for up to 16 decode rows. */
kernel void hy4_fitq2_moe_gu_grouped_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const int* sorted [[buffer(3)]],
    device const Hy4ExpertDesc* descs [[buffer(4)]],
    device const uint* streams [[buffer(5)]],
    device const half* srow [[buffer(6)]],
    device const uint* dn_signs [[buffer(7)]],
    device float* act_rot [[buffer(8)]],
    constant Hy4MoeGroupedDecodeGuParams& p [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float4 y[8u * 64u];
    const uint e = tg.y;
    if (e >= p.E || tg.x * 128u >= p.inter || p.dn_rot_in != 128u) return;
    const uint n = counts[e];
    if (n == 0u) return;
    const uint base = offsets[e];
    const Hy4ExpertDesc d = descs[e];
    const uint nt_n = p.inter >> 3u;
    const uint nt_k = p.D >> 4u;
    const uint blk128 = tg.x * 128u;
    threadgroup float* yf = reinterpret_cast<threadgroup float*>(y);
    device const uint* estreams = streams + d.gu_streams_off;
    for (uint c0 = 0u; c0 < n; c0 += 8u) {
        const uint cm = min(8u, n - c0);
        uint slot_idx[8];
        uint tok_idx[8];
        for (uint m = 0u; m < cm; ++m) {
            const uint s = uint(sorted[base + c0 + m]);
            slot_idx[m] = s;
            tok_idx[m] = s / p.K_top;
        }
        for (uint part = 0u; part < 2u; ++part) {
            const uint ti = (part * p.inter + blk128) / 16u + sg;
            float acc[8] = {0.0f};
            switch (kHy4Fitq2Code) {
                case 0u: hy4_moe_gu_grouped_acc<0u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 1u: hy4_moe_gu_grouped_acc<1u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 2u: hy4_moe_gu_grouped_acc<2u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 3u: hy4_moe_gu_grouped_acc<3u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 4u: hy4_moe_gu_grouped_acc<4u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 5u: hy4_moe_gu_grouped_acc<5u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 6u: hy4_moe_gu_grouped_acc<6u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 7u: hy4_moe_gu_grouped_acc<7u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 8u: hy4_moe_gu_grouped_acc<8u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 9u: hy4_moe_gu_grouped_acc<9u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 10u: hy4_moe_gu_grouped_acc<10u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 11u: hy4_moe_gu_grouped_acc<11u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 12u: hy4_moe_gu_grouped_acc<12u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                case 13u: hy4_moe_gu_grouped_acc<13u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
                default: hy4_moe_gu_grouped_acc<14u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, cm, lane, acc); break;
            }
            const uint row = ti * 16u + (lane >> 1u);
            const float scale = d.gu_unit * float(srow[d.gu_srow_off + row]);
            for (uint m = 0u; m < cm; ++m) {
                const float v = acc[m] + simd_shuffle_xor(acc[m], ushort(1));
                if ((lane & 1u) == 0u) yf[(m * 2u + part) * 128u + sg * 16u + (lane >> 1u)] = v * scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < cm) {
            const float4 gv = y[(sg * 2u) * 32u + lane];
            const float4 uv = y[(sg * 2u + 1u) * 32u + lane];
            hy4_rot_store(hy4_clamped_swiglu(gv, uv, p.swiglu_limit), dn_signs + d.dn_isigns_off,
                          act_rot + ulong(slot_idx[sg]) * p.inter, blk128 + lane * 4u, lane);
        }
        if (c0 + 8u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/** Software-pipelined Split-K accumulation with compile-time row count `Cm` to keep accumulators in scalar registers. */
template <uint Code, uint Cm>
inline void hy4_moe_dn_grouped_acc_cm(
    device const float* act_rot, device const uint* streams, uint ti, uint nt_n, uint nt_k, uint inter, float centre_s,
    const thread uint* slot_idx, uint sg, uint n_sg, uint lane, thread float* acc)
{
    if (sg >= nt_k) return;
    const uint at = (lane & 1u) * 8u;
    const float4 centre = float4(centre_s);
    const typename Fitq2TrellisDecoder<Code>::LaneCtx ctx = Fitq2TrellisDecoder<Code>::make_ctx(lane);
    const ulong wstride = ulong(n_sg) * ulong(nt_n) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    device const uint* tw = streams + (ulong(sg) * ulong(nt_n) + ulong(ti)) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    typename Fitq2TrellisDecoder<Code>::Regs cur_regs;
    Fitq2TrellisDecoder<Code>::load_regs(tw, lane, cur_regs);
    float a[Cm];
    for (uint m = 0u; m < Cm; ++m) a[m] = 0.0f;
    device const float* base[Cm];
    for (uint m = 0u; m < Cm; ++m) base[m] = act_rot + ulong(slot_idx[m]) * inter + at;
    for (uint tj = sg; tj + n_sg < nt_k; tj += n_sg) {
        tw += wstride;
        typename Fitq2TrellisDecoder<Code>::Regs next_regs;
        Fitq2TrellisDecoder<Code>::load_regs(tw, lane, next_regs);
        uint r0, r1;
        Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
        const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
        const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
        const uint off = tj * 16u;
        for (uint m = 0u; m < Cm; ++m) {
            device const float4* v = reinterpret_cast<device const float4*>(base[m] + off);
            a[m] += dot(v[0], w0) + dot(v[1], w1);
        }
        cur_regs = next_regs;
    }
    const uint last_tj = sg + ((nt_k - 1u - sg) / n_sg) * n_sg;
    uint r0, r1;
    Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
    const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
    const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
    const uint off = last_tj * 16u;
    for (uint m = 0u; m < Cm; ++m) {
        device const float4* v = reinterpret_cast<device const float4*>(base[m] + off);
        a[m] += dot(v[0], w0) + dot(v[1], w1);
    }
    for (uint m = 0u; m < Cm; ++m) acc[m] = a[m];
}

template <uint Cm>
inline void hy4_moe_dn_grouped_code_dispatch(
    device const float* act_rot, device const uint* streams, uint ti, uint nt_n, uint nt_k, uint inter, float centre_s,
    const thread uint* slot_idx, uint sg, uint n_sg, uint lane, thread float* acc)
{
    switch (kHy4Fitq2Code) {
        case 0u: hy4_moe_dn_grouped_acc_cm<0u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 1u: hy4_moe_dn_grouped_acc_cm<1u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 2u: hy4_moe_dn_grouped_acc_cm<2u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 3u: hy4_moe_dn_grouped_acc_cm<3u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 4u: hy4_moe_dn_grouped_acc_cm<4u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 5u: hy4_moe_dn_grouped_acc_cm<5u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 6u: hy4_moe_dn_grouped_acc_cm<6u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 7u: hy4_moe_dn_grouped_acc_cm<7u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 8u: hy4_moe_dn_grouped_acc_cm<8u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 9u: hy4_moe_dn_grouped_acc_cm<9u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 10u: hy4_moe_dn_grouped_acc_cm<10u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 11u: hy4_moe_dn_grouped_acc_cm<11u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 12u: hy4_moe_dn_grouped_acc_cm<12u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        case 13u: hy4_moe_dn_grouped_acc_cm<13u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
        default: hy4_moe_dn_grouped_acc_cm<14u, Cm>(act_rot, streams, ti, nt_n, nt_k, inter, centre_s, slot_idx, sg, n_sg, lane, acc); break;
    }
}

/** Software-pipelined Split-K accumulation of one 16-row expert tile across up to four routed slots sharing that expert. */
template <uint Code>
inline void hy4_moe_dn_grouped_acc(
    device const float* act_rot, device const uint* streams, uint ti, uint nt_n, uint nt_k, uint inter, float centre_s,
    const thread uint* slot_idx, uint cm, uint sg, uint n_sg, uint lane, thread float* acc)
{
    if (sg >= nt_k) return;
    const uint at = (lane & 1u) * 8u;
    const float4 centre = float4(centre_s);
    const typename Fitq2TrellisDecoder<Code>::LaneCtx ctx = Fitq2TrellisDecoder<Code>::make_ctx(lane);
    const ulong wstride = ulong(n_sg) * ulong(nt_n) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    device const uint* tw = streams + (ulong(sg) * ulong(nt_n) + ulong(ti)) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    typename Fitq2TrellisDecoder<Code>::Regs cur_regs;
    Fitq2TrellisDecoder<Code>::load_regs(tw, lane, cur_regs);
    for (uint tj = sg; tj + n_sg < nt_k; tj += n_sg) {
        tw += wstride;
        typename Fitq2TrellisDecoder<Code>::Regs next_regs;
        Fitq2TrellisDecoder<Code>::load_regs(tw, lane, next_regs);
        uint r0, r1;
        Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
        const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
        const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
        for (uint m = 0u; m < cm; ++m) {
            device const float4* v = reinterpret_cast<device const float4*>(act_rot + ulong(slot_idx[m]) * inter + tj * 16u + at);
            acc[m] += dot(v[0], w0) + dot(v[1], w1);
        }
        cur_regs = next_regs;
    }
    const uint last_tj = sg + ((nt_k - 1u - sg) / n_sg) * n_sg;
    uint r0, r1;
    Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
    const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
    const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
    for (uint m = 0u; m < cm; ++m) {
        device const float4* v = reinterpret_cast<device const float4*>(act_rot + ulong(slot_idx[m]) * inter + last_tj * 16u + at);
        acc[m] += dot(v[0], w0) + dot(v[1], w1);
    }
}

/** Specialized Split-K expert-grouped weighted down projection for up to 16 decode rows. */
kernel void hy4_fitq2_moe_dn_grouped_sc(
    device const float* act_rot [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    device const uint* offsets [[buffer(3)]],
    device const uint* counts [[buffer(4)]],
    device const int* sorted [[buffer(5)]],
    device const Hy4ExpertDesc* descs [[buffer(6)]],
    device const uint* streams [[buffer(7)]],
    device const half* srow [[buffer(8)]],
    device float* dn_out [[buffer(9)]],
    constant Hy4MoeGroupedDecodeDnParams& p [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    (void)ids;
    threadgroup float part[8u * 8u * 16u];
    const uint ti = tg.x;
    const uint e = tg.y;
    if (e >= p.E || ti * 16u >= p.D || n_sg > 8u) return;
    const uint n = counts[e];
    if (n == 0u) return;
    const uint base = offsets[e];
    const Hy4ExpertDesc d = descs[e];
    const uint nt_n = p.D >> 4u;
    const uint nt_k = p.inter >> 4u;
    device const uint* estreams = streams + d.dn_streams_off;
    const uint r = lane >> 1u;
    for (uint c0 = 0u; c0 < n; c0 += 8u) {
        const uint cm = min(8u, n - c0);
        uint slot_idx[8];
        for (uint m = 0u; m < cm; ++m) slot_idx[m] = uint(sorted[base + c0 + m]);
        float acc[8] = {0.0f};
        switch (kHy4Fitq2Code) {
            case 0u: hy4_moe_dn_grouped_acc<0u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 1u: hy4_moe_dn_grouped_acc<1u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 2u: hy4_moe_dn_grouped_acc<2u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 3u: hy4_moe_dn_grouped_acc<3u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 4u: hy4_moe_dn_grouped_acc<4u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 5u: hy4_moe_dn_grouped_acc<5u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 6u: hy4_moe_dn_grouped_acc<6u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 7u: hy4_moe_dn_grouped_acc<7u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 8u: hy4_moe_dn_grouped_acc<8u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 9u: hy4_moe_dn_grouped_acc<9u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 10u: hy4_moe_dn_grouped_acc<10u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 11u: hy4_moe_dn_grouped_acc<11u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 12u: hy4_moe_dn_grouped_acc<12u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            case 13u: hy4_moe_dn_grouped_acc<13u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
            default: hy4_moe_dn_grouped_acc<14u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, cm, sg, n_sg, lane, acc); break;
        }
        for (uint m = 0u; m < cm; ++m) {
            const float v = acc[m] + simd_shuffle_xor(acc[m], ushort(1));
            if ((lane & 1u) == 0u) part[(m * 8u + sg) * 16u + r] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 16u) {
            const uint row = ti * 16u + lane;
            const float row_scale = d.dn_unit * float(srow[d.dn_srow_off + row]);
            for (uint m = 0u; m < cm; ++m) {
                float total = 0.0f;
                for (uint i = 0u; i < n_sg; ++i) total += part[(m * 8u + i) * 16u + lane];
                const uint s = slot_idx[m];
                dn_out[ulong(s) * p.D + row] = total * row_scale * weights[s];
            }
        }
        if (c0 + 8u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/** Software-pipelined Split-K accumulation of one 16-row expert tile for a single row with scalar accumulator. */
template <uint Code>
inline float hy4_moe_dn_single_acc(
    device const float* act_slot, device const uint* streams, uint ti, uint nt_n, uint nt_k, float centre_s,
    uint sg, uint n_sg, uint lane)
{
    if (sg >= nt_k) return 0.0f;
    const uint at = (lane & 1u) * 8u;
    const float4 centre = float4(centre_s);
    const typename Fitq2TrellisDecoder<Code>::LaneCtx ctx = Fitq2TrellisDecoder<Code>::make_ctx(lane);
    const ulong wstride = ulong(n_sg) * ulong(nt_n) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    device const uint* tw = streams + (ulong(sg) * ulong(nt_n) + ulong(ti)) * ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    typename Fitq2TrellisDecoder<Code>::Regs cur_regs;
    Fitq2TrellisDecoder<Code>::load_regs(tw, lane, cur_regs);
    float acc = 0.0f;
    for (uint tj = sg; tj + n_sg < nt_k; tj += n_sg) {
        tw += wstride;
        typename Fitq2TrellisDecoder<Code>::Regs next_regs;
        Fitq2TrellisDecoder<Code>::load_regs(tw, lane, next_regs);
        uint r0, r1;
        Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
        const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
        const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
        device const float4* v = reinterpret_cast<device const float4*>(act_slot + tj * 16u + at);
        acc += dot(v[0], w0) + dot(v[1], w1);
        cur_regs = next_regs;
    }
    const uint last_tj = sg + ((nt_k - 1u - sg) / n_sg) * n_sg;
    uint r0, r1;
    Fitq2TrellisDecoder<Code>::decode_pair(cur_regs, ctx, r0, r1);
    const float4 w0 = float4(as_type<uchar4>(r0)) - centre;
    const float4 w1 = float4(as_type<uchar4>(r1)) - centre;
    device const float4* v = reinterpret_cast<device const float4*>(act_slot + last_tj * 16u + at);
    acc += dot(v[0], w0) + dot(v[1], w1);
    return acc + simd_shuffle_xor(acc, ushort(1));
}

struct Hy4MoeGuSkParams { uint T; uint K_top; uint E; uint D; uint inter2; };

/** Specialized T=1 Split-K gate/up projection writing FP32 `[T*K_top, 2*inter]` for `hy4_moe_mid_clamped_swiglu_rot_f32`. */
kernel void hy4_fitq2_moe_gu_sk_t1_sc(
    device const float* x_rot [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const Hy4ExpertDesc* descs [[buffer(2)]],
    device const uint* streams [[buffer(3)]],
    device const half* srow [[buffer(4)]],
    device float* y_tilde [[buffer(5)]],
    constant Hy4MoeGuSkParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8u * 16u];
    const uint ti = tg.x;
    const uint slot = tg.y;
    if (slot >= p.T * p.K_top || ti * 16u >= p.inter2 || n_sg > 8u) return;
    const int eid = ids[slot];
    if (eid < 0) return;
    const Hy4ExpertDesc d = descs[uint(eid)];
    device const float* x = x_rot + ulong(slot / p.K_top) * p.D;
    device const uint* estreams = streams + d.gu_streams_off;
    const uint nt_n = p.inter2 >> 4u;
    const uint nt_k = p.D >> 4u;
    float v = 0.0f;
    switch (kHy4Fitq2Code) {
        case 0u: v = hy4_moe_dn_single_acc<0u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 1u: v = hy4_moe_dn_single_acc<1u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 2u: v = hy4_moe_dn_single_acc<2u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 3u: v = hy4_moe_dn_single_acc<3u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 4u: v = hy4_moe_dn_single_acc<4u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 5u: v = hy4_moe_dn_single_acc<5u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 6u: v = hy4_moe_dn_single_acc<6u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 7u: v = hy4_moe_dn_single_acc<7u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 8u: v = hy4_moe_dn_single_acc<8u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 9u: v = hy4_moe_dn_single_acc<9u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 10u: v = hy4_moe_dn_single_acc<10u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 11u: v = hy4_moe_dn_single_acc<11u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 12u: v = hy4_moe_dn_single_acc<12u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        case 13u: v = hy4_moe_dn_single_acc<13u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        default: v = hy4_moe_dn_single_acc<14u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
    }
    if ((lane & 1u) == 0u) part[sg * 16u + (lane >> 1u)] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 16u) {
        const uint row = ti * 16u + lane;
        float tot = 0.0f;
        for (uint i = 0u; i < n_sg; ++i) tot += part[i * 16u + lane];
        y_tilde[ulong(slot) * p.inter2 + row] = tot * d.gu_unit * float(srow[d.gu_srow_off + row]);
    }
}

/** Specialized compact active-expert Split-K gate/up projection with scalar n==1 fast path and 4-row chunking. */
kernel void hy4_fitq2_moe_gu_sk_active_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const int* sorted [[buffer(3)]],
    device const uint* active [[buffer(4)]],
    device const Hy4ExpertDesc* descs [[buffer(5)]],
    device const uint* streams [[buffer(6)]],
    device const half* srow [[buffer(7)]],
    device float* y_tilde [[buffer(8)]],
    constant Hy4MoeGuSkParams& p [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[4u * 8u * 16u];
    const uint ti = tg.x;
    const uint e = active[tg.y];
    if (e >= p.E || ti * 16u >= p.inter2 || n_sg > 8u) return;
    const uint n = counts[e];
    if (n == 0u) return;
    const uint base = offsets[e];
    const Hy4ExpertDesc d = descs[e];
    const uint nt_n = p.inter2 >> 4u;
    const uint nt_k = p.D >> 4u;
    device const uint* estreams = streams + d.gu_streams_off;
    const uint r = lane >> 1u;
    if (n == 1u) {
        const uint s = uint(sorted[base]);
        device const float* x = x_rot + ulong(s / p.K_top) * p.D;
        float v = 0.0f;
        switch (kHy4Fitq2Code) {
            case 0u: v = hy4_moe_dn_single_acc<0u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 1u: v = hy4_moe_dn_single_acc<1u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 2u: v = hy4_moe_dn_single_acc<2u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 3u: v = hy4_moe_dn_single_acc<3u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 4u: v = hy4_moe_dn_single_acc<4u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 5u: v = hy4_moe_dn_single_acc<5u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 6u: v = hy4_moe_dn_single_acc<6u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 7u: v = hy4_moe_dn_single_acc<7u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 8u: v = hy4_moe_dn_single_acc<8u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 9u: v = hy4_moe_dn_single_acc<9u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 10u: v = hy4_moe_dn_single_acc<10u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 11u: v = hy4_moe_dn_single_acc<11u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 12u: v = hy4_moe_dn_single_acc<12u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            case 13u: v = hy4_moe_dn_single_acc<13u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
            default: v = hy4_moe_dn_single_acc<14u>(x, estreams, ti, nt_n, nt_k, d.gu_centre, sg, n_sg, lane); break;
        }
        if ((lane & 1u) == 0u) part[sg * 16u + r] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 16u) {
            const uint row = ti * 16u + lane;
            float tot = 0.0f;
            for (uint i = 0u; i < n_sg; ++i) tot += part[i * 16u + lane];
            y_tilde[ulong(s) * p.inter2 + row] = tot * d.gu_unit * float(srow[d.gu_srow_off + row]);
        }
        return;
    }
    for (uint c0 = 0u; c0 < n; c0 += 8u) {
        const uint cm = min(8u, n - c0);
        uint slot_idx[8];
        uint tok_idx[8];
        for (uint m = 0u; m < cm; ++m) {
            const uint s = uint(sorted[base + c0 + m]);
            slot_idx[m] = s;
            tok_idx[m] = s / p.K_top;
        }
        for (uint m = cm; m < 8u; ++m) {
            slot_idx[m] = slot_idx[0];
            tok_idx[m] = tok_idx[0];
        }
        float acc[8] = {0.0f};
        if (cm == 1u) hy4_moe_dn_grouped_code_dispatch<1u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, sg, n_sg, lane, acc);
        else if (cm == 2u) hy4_moe_dn_grouped_code_dispatch<2u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, sg, n_sg, lane, acc);
        else if (cm == 3u) hy4_moe_dn_grouped_code_dispatch<3u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, sg, n_sg, lane, acc);
        else if (cm == 4u) hy4_moe_dn_grouped_code_dispatch<4u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, sg, n_sg, lane, acc);
        else hy4_moe_dn_grouped_code_dispatch<8u>(x_rot, estreams, ti, nt_n, nt_k, p.D, d.gu_centre, tok_idx, sg, n_sg, lane, acc);
        for (uint m0 = 0u; m0 < cm; m0 += 4u) {
            const uint sub = min(4u, cm - m0);
            for (uint j = 0u; j < sub; ++j) {
                const float v = acc[m0 + j] + simd_shuffle_xor(acc[m0 + j], ushort(1));
                if ((lane & 1u) == 0u) part[(j * 8u + sg) * 16u + r] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane < 16u) {
                const uint row = ti * 16u + lane;
                const float sr = float(srow[d.gu_srow_off + row]);
                for (uint j = 0u; j < sub; ++j) {
                    float total = 0.0f;
                    for (uint i = 0u; i < n_sg; ++i) total += part[(j * 8u + i) * 16u + lane];
                    y_tilde[ulong(slot_idx[m0 + j]) * p.inter2 + row] = total * d.gu_unit * sr;
                }
            }
            if (m0 + 4u < cm || c0 + 8u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/** Specialized T=1 4-contiguous-tile Split-K2 weighted down projection aligned to 128-byte cache lines. */
kernel void hy4_fitq2_moe_dn_t1_sc(
    device const float* act_rot [[buffer(0)]],
    device const int* ids [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const Hy4ExpertDesc* descs [[buffer(3)]],
    device const uint* streams [[buffer(4)]],
    device const half* srow [[buffer(5)]],
    device float* dn_out [[buffer(6)]],
    constant Hy4MoeGroupedDecodeDnParams& p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[4u * 16u];
    const uint ti_loc = sg & 3u;
    const uint ks_loc = sg >> 2u;
    const uint ti = tg.x * 4u + ti_loc;
    const uint slot = tg.y;
    if (slot >= p.T * p.K_top || ti * 16u >= p.D) return;
    const int eid = ids[slot];
    if (eid < 0) {
        if (ks_loc == 0u && (lane & 1u) == 0u) dn_out[ulong(slot) * p.D + ti * 16u + (lane >> 1u)] = 0.0f;
        return;
    }
    const Hy4ExpertDesc d = descs[uint(eid)];
    const uint nt_n = p.D >> 4u;
    const uint nt_k = p.inter >> 4u;
    device const float* act_slot = act_rot + ulong(slot) * p.inter;
    device const uint* estreams = streams + d.dn_streams_off;
    float v = 0.0f;
    switch (kHy4Fitq2Code) {
        case 0u: v = hy4_moe_dn_single_acc<0u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 1u: v = hy4_moe_dn_single_acc<1u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 2u: v = hy4_moe_dn_single_acc<2u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 3u: v = hy4_moe_dn_single_acc<3u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 4u: v = hy4_moe_dn_single_acc<4u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 5u: v = hy4_moe_dn_single_acc<5u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 6u: v = hy4_moe_dn_single_acc<6u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 7u: v = hy4_moe_dn_single_acc<7u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 8u: v = hy4_moe_dn_single_acc<8u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 9u: v = hy4_moe_dn_single_acc<9u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 10u: v = hy4_moe_dn_single_acc<10u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 11u: v = hy4_moe_dn_single_acc<11u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 12u: v = hy4_moe_dn_single_acc<12u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        case 13u: v = hy4_moe_dn_single_acc<13u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        default: v = hy4_moe_dn_single_acc<14u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
    }
    const uint r = lane >> 1u;
    if ((lane & 1u) == 0u && ks_loc == 1u) buf[ti_loc * 16u + r] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks_loc == 0u && (lane & 1u) == 0u) {
        const uint row = ti * 16u + r;
        dn_out[ulong(slot) * p.D + row] = (v + buf[ti_loc * 16u + r]) * d.dn_unit * float(srow[d.dn_srow_off + row]) * weights[slot];
    }
}

/** Specialized compact active-expert 4-contiguous-tile Split-K2 weighted down projection aligned to 128-byte cache lines. */
kernel void hy4_fitq2_moe_dn_active_sc(
    device const float* act_rot [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const uint* offsets [[buffer(2)]],
    device const uint* counts [[buffer(3)]],
    device const int* sorted [[buffer(4)]],
    device const uint* active [[buffer(5)]],
    device const Hy4ExpertDesc* descs [[buffer(6)]],
    device const uint* streams [[buffer(7)]],
    device const half* srow [[buffer(8)]],
    device float* dn_out [[buffer(9)]],
    constant Hy4MoeGroupedDecodeDnParams& p [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float buf[4u * 4u * 16u];
    const uint ti_loc = sg & 3u;
    const uint ks_loc = sg >> 2u;
    const uint ti = tg.x * 4u + ti_loc;
    const uint e = active[tg.y];
    if (e >= p.E || ti * 16u >= p.D) return;
    const uint n = counts[e];
    if (n == 0u) return;
    const uint base = offsets[e];
    const Hy4ExpertDesc d = descs[e];
    const uint nt_n = p.D >> 4u;
    const uint nt_k = p.inter >> 4u;
    device const uint* estreams = streams + d.dn_streams_off;
    const uint r = lane >> 1u;
    if (n == 1u) {
        const uint s = uint(sorted[base]);
        device const float* act_slot = act_rot + ulong(s) * p.inter;
        float v = 0.0f;
        switch (kHy4Fitq2Code) {
            case 0u: v = hy4_moe_dn_single_acc<0u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 1u: v = hy4_moe_dn_single_acc<1u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 2u: v = hy4_moe_dn_single_acc<2u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 3u: v = hy4_moe_dn_single_acc<3u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 4u: v = hy4_moe_dn_single_acc<4u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 5u: v = hy4_moe_dn_single_acc<5u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 6u: v = hy4_moe_dn_single_acc<6u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 7u: v = hy4_moe_dn_single_acc<7u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 8u: v = hy4_moe_dn_single_acc<8u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 9u: v = hy4_moe_dn_single_acc<9u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 10u: v = hy4_moe_dn_single_acc<10u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 11u: v = hy4_moe_dn_single_acc<11u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 12u: v = hy4_moe_dn_single_acc<12u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            case 13u: v = hy4_moe_dn_single_acc<13u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
            default: v = hy4_moe_dn_single_acc<14u>(act_slot, estreams, ti, nt_n, nt_k, d.dn_centre, ks_loc, 2u, lane); break;
        }
        if ((lane & 1u) == 0u && ks_loc == 1u) buf[ti_loc * 16u + r] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks_loc == 0u && (lane & 1u) == 0u) {
            const uint row = ti * 16u + r;
            dn_out[ulong(s) * p.D + row] = (v + buf[ti_loc * 16u + r]) * d.dn_unit * float(srow[d.dn_srow_off + row]) * weights[s];
        }
        return;
    }
    for (uint c0 = 0u; c0 < n; c0 += 8u) {
        const uint cm = min(8u, n - c0);
        uint slot_idx[8];
        for (uint m = 0u; m < cm; ++m) slot_idx[m] = uint(sorted[base + c0 + m]);
        for (uint m = cm; m < 8u; ++m) slot_idx[m] = slot_idx[0];
        float acc[8] = {0.0f};
        if (cm == 1u) hy4_moe_dn_grouped_code_dispatch<1u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, ks_loc, 2u, lane, acc);
        else if (cm == 2u) hy4_moe_dn_grouped_code_dispatch<2u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, ks_loc, 2u, lane, acc);
        else if (cm == 3u) hy4_moe_dn_grouped_code_dispatch<3u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, ks_loc, 2u, lane, acc);
        else if (cm == 4u) hy4_moe_dn_grouped_code_dispatch<4u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, ks_loc, 2u, lane, acc);
        else hy4_moe_dn_grouped_code_dispatch<8u>(act_rot, estreams, ti, nt_n, nt_k, p.inter, d.dn_centre, slot_idx, ks_loc, 2u, lane, acc);
        for (uint m0 = 0u; m0 < cm; m0 += 4u) {
            const uint sub = min(4u, cm - m0);
            for (uint j = 0u; j < sub; ++j) {
                const float v = acc[m0 + j] + simd_shuffle_xor(acc[m0 + j], ushort(1));
                if ((lane & 1u) == 0u && ks_loc == 1u) buf[(j * 4u + ti_loc) * 16u + r] = v;
                acc[m0 + j] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (ks_loc == 0u && (lane & 1u) == 0u) {
                const uint row = ti * 16u + r;
                const float sr = float(srow[d.dn_srow_off + row]);
                for (uint j = 0u; j < sub; ++j) {
                    const uint s = slot_idx[m0 + j];
                    dn_out[ulong(s) * p.D + row] = (acc[m0 + j] + buf[(j * 4u + ti_loc) * 16u + r]) * d.dn_unit * sr * weights[s];
                }
            }
            if (m0 + 4u < cm || c0 + 8u < n) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <uint MaxR>
inline void hy4_linear_small_dispatch(
    device const float* x_rot, device const uint* streams, device const half* srow,
    device bfloat* y_bf, device float* y_f32, constant Hy4LinearParams& p,
    uint ti, uint sg, uint n_sg, uint lane, uint rows, threadgroup float* part)
{
    float acc[MaxR] = {0.0f};
    switch (kHy4Fitq2Code) {
        case 0u: hy4_linear_small_acc<0u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 1u: hy4_linear_small_acc<1u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 2u: hy4_linear_small_acc<2u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 3u: hy4_linear_small_acc<3u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 4u: hy4_linear_small_acc<4u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 5u: hy4_linear_small_acc<5u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 6u: hy4_linear_small_acc<6u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 7u: hy4_linear_small_acc<7u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 8u: hy4_linear_small_acc<8u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 9u: hy4_linear_small_acc<9u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 10u: hy4_linear_small_acc<10u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 11u: hy4_linear_small_acc<11u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 12u: hy4_linear_small_acc<12u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        case 13u: hy4_linear_small_acc<13u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
        default: hy4_linear_small_acc<14u>(x_rot, streams, p, ti, sg, n_sg, lane, acc); break;
    }
    const uint r = lane >> 1u;
    const uint row = ti * 16u + lane;
    const float scale = (sg == 0u && lane < 16u) ? p.unit * float(srow[row]) : 0.0f;
    for (uint m0 = 0u; m0 < rows; m0 += 8u) {
        const uint cm = min(8u, rows - m0);
        for (uint j = 0u; j < cm; ++j) {
            const float v = acc[m0 + j] + simd_shuffle_xor(acc[m0 + j], ushort(1));
            if ((lane & 1u) == 0u) part[(j * 8u + sg) * 16u + r] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 16u) {
            for (uint j = 0u; j < cm; ++j) {
                float total = 0.0f;
                for (uint i = 0u; i < n_sg; ++i) total += part[(j * 8u + i) * 16u + lane];
                if (p.out_fp32 != 0u) y_f32[ulong(m0 + j) * p.N + row] = total * scale;
                else y_bf[ulong(m0 + j) * p.N + row] = bfloat(total * scale);
            }
        }
        if (m0 + 8u < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/** Multiplies up to 32 rotated rows by a packed matrix, decoding every tile once. Writes BF16 or FP32
 * rows. Function constant 23 fixes the row count. */
kernel void hy4_fitq2_linear_small_sc(
    device const float* x_rot [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* srow [[buffer(2)]],
    device bfloat* y_bf [[buffer(3)]],
    device float* y_f32 [[buffer(4)]],
    constant Hy4LinearParams& p [[buffer(5)]],
    uint ti [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float part[8u * 8u * 16u];
    const uint rows = kHy4Rows != 0u ? kHy4Rows : p.M;
    if (ti * 16u >= p.N || rows > 32u || n_sg > 8u) return;
    if (rows <= 8u) hy4_linear_small_dispatch<8u>(x_rot, streams, srow, y_bf, y_f32, p, ti, sg, n_sg, lane, rows, part);
    else if (rows <= 16u) hy4_linear_small_dispatch<16u>(x_rot, streams, srow, y_bf, y_f32, p, ti, sg, n_sg, lane, rows, part);
    else if (rows <= 24u) hy4_linear_small_dispatch<24u>(x_rot, streams, srow, y_bf, y_f32, p, ti, sg, n_sg, lane, rows, part);
    else hy4_linear_small_dispatch<32u>(x_rot, streams, srow, y_bf, y_f32, p, ti, sg, n_sg, lane, rows, part);
}

#if __METAL_VERSION__ >= 400
/** Views `rows` strided rows of `Width` values as a matrix. */
template <typename V, int Width, int Rows>
inline tensor<device V, extents<int32_t, Width, Rows>, tensor_inline> hy4_rows(device const V* x, uint stride) {
    const array<int32_t, 2> strides = {1, int32_t(stride)};
    return tensor<device V, extents<int32_t, Width, Rows>, tensor_inline>(const_cast<device V*>(x), extents<int32_t, Width, Rows>(), strides);
}

template <typename C>
inline void hy4_clear(thread C& c) {
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) c[i] = 0.0f;
    }
}

struct Hy4GroupedParams { uint T; uint K_top; uint E; uint K_in; uint N_out; };

/** Rotates every block of 128 values of BF16 rows and stores FP16. */
kernel void hy4_rotate_half(
    device const bfloat* x [[buffer(0)]],
    device const uint* signs [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint2& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint at = tg.x * 128u + lane * 4u;
    if (tg.y >= p.x || at >= p.y) return;
    const ulong row = ulong(tg.y) * p.y + at;
    float4 v = qs_apply_sign4(float4(*reinterpret_cast<device const bfloat4*>(x + row)), signs, at);
    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
    qs_fwht128_unscaled_f4(v0, v1, v2, v3, lane);
    *reinterpret_cast<device half4*>(out + row) = half4(float4(v0, v1, v2, v3) * rsqrt(128.0f));
}

struct Hy4PackedGemmParams { uint M; uint N; uint K; uint n0; uint n; float unit; uint out_fp32; };

/** Decodes one 32x128 FITQ2 strip into threadgroup FP16 memory with batched register loads. */
template <uint Code>
inline void hy4_decode_strip32x128(
    device const uint* streams, uint nt_n, uint ti, uint k0, half centre, uint n_loc, uint k_loc, uint lane, threadgroup half* b)
{
    const typename Fitq2TrellisDecoder<Code>::LaneCtx ctx = Fitq2TrellisDecoder<Code>::make_ctx(lane);
    const ulong base_tile = ulong((k0 >> 4u) + k_loc * 4u) * ulong(nt_n) + ulong(ti);
    const ulong tile_words = ulong(Fitq2TrellisDecoder<Code>::kTileWords);
    const ulong step_words = ulong(nt_n) * tile_words;
    device const uint* tw0 = streams + base_tile * tile_words;
    typename Fitq2TrellisDecoder<Code>::Regs reg0, reg1, reg2, reg3;
    Fitq2TrellisDecoder<Code>::load_regs(tw0, lane, reg0);
    Fitq2TrellisDecoder<Code>::load_regs(tw0 + step_words, lane, reg1);
    Fitq2TrellisDecoder<Code>::load_regs(tw0 + 2u * step_words, lane, reg2);
    Fitq2TrellisDecoder<Code>::load_regs(tw0 + 3u * step_words, lane, reg3);
    threadgroup half* dst = b + (n_loc * 16u + (lane >> 1u)) * 128u + k_loc * 64u + (lane & 1u) * 8u;
    uint r0, r1;
    Fitq2TrellisDecoder<Code>::decode_pair(reg0, ctx, r0, r1);
    reinterpret_cast<threadgroup half4*>(dst)[0] = half4(as_type<uchar4>(r0)) - centre;
    reinterpret_cast<threadgroup half4*>(dst)[1] = half4(as_type<uchar4>(r1)) - centre;
    Fitq2TrellisDecoder<Code>::decode_pair(reg1, ctx, r0, r1);
    reinterpret_cast<threadgroup half4*>(dst + 16u)[0] = half4(as_type<uchar4>(r0)) - centre;
    reinterpret_cast<threadgroup half4*>(dst + 16u)[1] = half4(as_type<uchar4>(r1)) - centre;
    Fitq2TrellisDecoder<Code>::decode_pair(reg2, ctx, r0, r1);
    reinterpret_cast<threadgroup half4*>(dst + 32u)[0] = half4(as_type<uchar4>(r0)) - centre;
    reinterpret_cast<threadgroup half4*>(dst + 32u)[1] = half4(as_type<uchar4>(r1)) - centre;
    Fitq2TrellisDecoder<Code>::decode_pair(reg3, ctx, r0, r1);
    reinterpret_cast<threadgroup half4*>(dst + 48u)[0] = half4(as_type<uchar4>(r0)) - centre;
    reinterpret_cast<threadgroup half4*>(dst + 48u)[1] = half4(as_type<uchar4>(r1)) - centre;
}

inline void hy4_decode_strip32x128_code(
    device const uint* streams, uint nt_n, uint ti, uint k0, half centre, uint n_loc, uint k_loc, uint lane, threadgroup half* b)
{
    if (ti >= nt_n) {
        threadgroup half* dst = b + (n_loc * 16u + (lane >> 1u)) * 128u + k_loc * 64u + (lane & 1u) * 8u;
        for (uint i = 0u; i < 4u; ++i) {
            reinterpret_cast<threadgroup half4*>(dst + i * 16u)[0] = half4(0.0h);
            reinterpret_cast<threadgroup half4*>(dst + i * 16u)[1] = half4(0.0h);
        }
        return;
    }
    switch (kHy4Fitq2Code) {
        case 0u: hy4_decode_strip32x128<0u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 1u: hy4_decode_strip32x128<1u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 2u: hy4_decode_strip32x128<2u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 3u: hy4_decode_strip32x128<3u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 4u: hy4_decode_strip32x128<4u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 5u: hy4_decode_strip32x128<5u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 6u: hy4_decode_strip32x128<6u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 7u: hy4_decode_strip32x128<7u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 8u: hy4_decode_strip32x128<8u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 9u: hy4_decode_strip32x128<9u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 10u: hy4_decode_strip32x128<10u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 11u: hy4_decode_strip32x128<11u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 12u: hy4_decode_strip32x128<12u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        case 13u: hy4_decode_strip32x128<13u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
        default: hy4_decode_strip32x128<14u>(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b); break;
    }
}

template <int Rows>
inline void hy4_fitq2_linear_mpp_run(
    device const half* x, device const uint* streams, device const half* srow,
    device bfloat* y_bf, device float* y_f32, constant Hy4LinearParams& p,
    uint n0, uint sg, uint lane, threadgroup half* b)
{
    auto tb = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(b, extents<int32_t, 128, 32>());
    constexpr auto shape = matmul2d_descriptor(Rows, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<
        tensor<device half, extents<int32_t, 128, Rows>, tensor_inline>, decltype(tb), float>();
    hy4_clear(c);
    const uint nt_n = p.N >> 4u;
    const uint n_loc = sg & 1u;
    const uint k_loc = sg >> 1u;
    const uint ti = (n0 >> 4u) + n_loc;
    const half centre = half(p.centre);
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        hy4_decode_strip32x128_code(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ta = hy4_rows<half, 128, Rows>(x + k0, p.K);
        op.run(ta, tb, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto at = c.get_multidimensional_index(i);
        const uint n = n0 + uint(at[0]), m = uint(at[1]);
        if (m >= p.M || n >= p.N) continue;
        const float v = c[i] * p.unit * float(srow[n]);
        if (p.out_fp32 != 0u) y_f32[ulong(m) * p.N + n] = v;
        else y_bf[ulong(m) * p.N + n] = bfloat(v);
    }
}

/** Fused FITQ2 trellis decode into threadgroup FP16 and Metal 4 matmul2d for up to 32 rows. */
kernel void hy4_fitq2_linear_mpp_sc(
    device const half* x [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device const half* srow [[buffer(2)]],
    device bfloat* y_bf [[buffer(3)]],
    device float* y_f32 [[buffer(4)]],
    constant Hy4LinearParams& p [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half b[32 * 128];
    const uint n0 = tg * 32u;
    if (n0 >= p.N) return;
    if (p.M <= 8u) hy4_fitq2_linear_mpp_run<8>(x, streams, srow, y_bf, y_f32, p, n0, sg, lane, b);
    else if (p.M <= 16u) hy4_fitq2_linear_mpp_run<16>(x, streams, srow, y_bf, y_f32, p, n0, sg, lane, b);
    else hy4_fitq2_linear_mpp_run<32>(x, streams, srow, y_bf, y_f32, p, n0, sg, lane, b);
}

template <int Rows>
inline void hy4_fitq2_linear_mpp_splitk_run(
    device const half* x, device const uint* streams, device float* partial,
    constant Hy4SplitKLinearParams& p, uint2 tg, uint sg, uint lane, threadgroup half* b)
{
    const uint n0 = tg.x * 32u;
    auto tb = tensor<threadgroup half, extents<int32_t, 128, 32>, tensor_inline>(b, extents<int32_t, 128, 32>());
    constexpr auto shape = matmul2d_descriptor(Rows, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<
        tensor<device half, extents<int32_t, 128, Rows>, tensor_inline>, decltype(tb), float>();
    hy4_clear(c);
    const uint nt_n = p.N >> 4u;
    const uint n_loc = sg & 1u;
    const uint k_loc = sg >> 1u;
    const uint ti = (n0 >> 4u) + n_loc;
    const half centre = half(p.centre);
    const uint stride_k = p.S * 128u;
    for (uint k0 = tg.y * 128u; k0 < p.K; k0 += stride_k) {
        hy4_decode_strip32x128_code(streams, nt_n, ti, k0, centre, n_loc, k_loc, lane, b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ta = hy4_rows<half, 128, Rows>(x + k0, p.K);
        op.run(ta, tb, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto at = c.get_multidimensional_index(i);
        const uint n = n0 + uint(at[0]), m = uint(at[1]);
        if (m >= p.M || n >= p.N) continue;
        partial[(ulong(m) * p.S + tg.y) * p.N + n] = c[i];
    }
}

/** Grid Split-K fused FITQ2 trellis decode and Metal 4 matmul2d for up to 32 rows. */
kernel void hy4_fitq2_linear_mpp_splitk_sc(
    device const half* x [[buffer(0)]],
    device const uint* streams [[buffer(1)]],
    device float* partial [[buffer(2)]],
    constant Hy4SplitKLinearParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half b[32 * 128];
    if (tg.x * 32u >= p.N) return;
    if (p.M <= 8u) hy4_fitq2_linear_mpp_splitk_run<8>(x, streams, partial, p, tg, sg, lane, b);
    else if (p.M <= 16u) hy4_fitq2_linear_mpp_splitk_run<16>(x, streams, partial, p, tg, sg, lane, b);
    else hy4_fitq2_linear_mpp_splitk_run<32>(x, streams, partial, p, tg, sg, lane, b);
}

/** Multiplies up to `Rows` FP16 rows by 64 rows of a decoded matrix, `Depth` columns per step, and scales the result. */
template <int Rows, int Depth>
inline void hy4_packed_gemm(
    device const half* x, device const half* w, device const half* srow, device bfloat* out, device float* wide,
    constant Hy4PackedGemmParams& p, uint m0, uint at_n)
{
    constexpr auto shape = matmul2d_descriptor(Rows, 64, Depth, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<
        tensor<device half, extents<int32_t, Depth, Rows>, tensor_inline>, tensor<device half, extents<int32_t, Depth, 64>, tensor_inline>, float>();
    hy4_clear(c);
    for (uint k = 0u; k < p.K; k += uint(Depth)) {
        auto a = hy4_rows<half, Depth, Rows>(x + ulong(m0) * p.K + k, p.K);
        auto b = hy4_rows<half, Depth, 64>(w + ulong(at_n) * p.K + k, p.K);
        op.run(a, b, c);
    }
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto at = c.get_multidimensional_index(i);
        const uint part = at_n + uint(at[0]), n = p.n0 + part, m = m0 + uint(at[1]);
        if (m >= p.M || part >= p.n || n >= p.N) continue;
        const float v = c[i] * p.unit * float(srow[n]);
        if (p.out_fp32 != 0u) wide[ulong(m) * p.N + n] = v;
        else out[ulong(m) * p.N + n] = bfloat(v);
    }
}

/**
 * Multiplies rotated FP16 rows by decoded rows `n0` to `n0 + n` of a packed matrix. `K` is a multiple of 64. The input
 * and the decoded rows must be readable up to the next multiple of 128 and 64 rows.
 */
kernel void hy4_packed_gemm_half(
    device const half* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const half* srow [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device float* wide [[buffer(4)]],
    constant Hy4PackedGemmParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]])
{
    const uint m0 = tg.y * 128u, n0 = tg.x * 64u;
    if (m0 >= p.M || n0 >= p.n) return;
    const bool deep = (p.K & 511u) == 0u;
    if (p.M - m0 > 64u) {
        if (deep) hy4_packed_gemm<128, 512>(x, w, srow, out, wide, p, m0, n0);
        else hy4_packed_gemm<128, 64>(x, w, srow, out, wide, p, m0, n0);
    } else {
        if (deep) hy4_packed_gemm<64, 512>(x, w, srow, out, wide, p, m0, n0);
        else hy4_packed_gemm<64, 64>(x, w, srow, out, wide, p, m0, n0);
    }
}

/** Copies the input rows of every expert into one contiguous FP16 range per expert. `per_row` slots share one input row. */
template <typename V>
kernel void hy4_moe_gather_rows(
    device const V* x [[buffer(0)]],
    device const int* sorted [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant uint2& p [[buffer(3)]],
    uint i [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    const uint width = p.x, per_row = p.y;
    device const vec<V, 4>* from = reinterpret_cast<device const vec<V, 4>*>(x + ulong(uint(sorted[i]) / per_row) * width);
    device half4* to = reinterpret_cast<device half4*>(out + ulong(i) * width);
    for (uint d = tid; d < (width >> 2u); d += tpg) to[d] = half4(from[d]);
}

template [[host_name("hy4_moe_gather_rows_half")]] kernel void hy4_moe_gather_rows<float>(
    device const float*, device const int*, device half*, constant uint2&, uint, uint, uint);
template [[host_name("hy4_moe_gather_half_rows")]] kernel void hy4_moe_gather_rows<half>(
    device const half*, device const int*, device half*, constant uint2&, uint, uint, uint);

/** Multiplies up to `Rows` rows of one expert by 64 of its output rows, and decodes that strip of the matrix once. */
template <uint Rows>
inline void hy4_moe_grouped_block(
    device const half* x, device const int* slots, device const uint* streams, device const half* srow, device float* out,
    constant Hy4GroupedParams& p, uint count, uint n0, uint code, half centre, float unit, uint sg, uint lane, threadgroup half* b)
{
    auto tb = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(b, extents<int32_t, 64, 64>());
    constexpr auto shape = matmul2d_descriptor(Rows, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<tensor<device half, extents<int32_t, 64, Rows>, tensor_inline>, decltype(tb), float>();
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (c.is_valid_element(i)) c[i] = 0.0f;
    }
    const uint nt_n = p.N_out >> 4u;
    const uint ti = (n0 >> 4u) + sg;
    for (uint k0 = 0u; k0 < p.K_in; k0 += 64u) {
        for (uint i = 0u; i < 4u; ++i) {
            uint r0, r1;
            Fitq2DynamicTrellisDecoder::decode_pair_tile_dyn(streams, ulong((k0 >> 4u) + i) * nt_n + ti, code, lane, r0, r1);
            threadgroup half4* to = reinterpret_cast<threadgroup half4*>(b + (sg * 16u + (lane >> 1u)) * 64u + i * 16u + (lane & 1u) * 8u);
            to[0] = half4(as_type<uchar4>(r0)) - centre;
            to[1] = half4(as_type<uchar4>(r1)) - centre;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto ta = hy4_rows<half, 64, Rows>(x + k0, p.K_in);
        op.run(ta, tb, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto at = c.get_multidimensional_index(i);
        const uint n = n0 + uint(at[0]), r = uint(at[1]);
        if (r < count) out[ulong(slots[r]) * p.N_out + n] = c[i] * unit * float(srow[n]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

/**
 * Runs one expert matrix over all rows that chose the expert, in blocks of 128 rows and a smaller last block. The trellis
 * code comes from the pipeline when all experts of the layer share it, and from the expert otherwise.
 */
template <bool GateUp>
inline void hy4_moe_grouped(
    device const half* x, device const uint* offsets, device const uint* counts, device const int* sorted,
    device const Hy4ExpertDesc* descs, device const uint* streams, device const half* srow, device float* out,
    constant Hy4GroupedParams& p, uint2 tg, uint sg, uint lane, threadgroup half* b)
{
    if (tg.x >= p.E || tg.y * 64u >= p.N_out) return;
    const uint count = counts[tg.x];
    if (count == 0u) return;
    const Hy4ExpertDesc d = descs[tg.x];
    const uint code = kHy4GroupCode != kHy4AnyCode ? kHy4GroupCode : (GateUp ? d.gu_code_id : d.dn_code_id);
    const half centre = half(GateUp ? d.gu_centre : d.dn_centre);
    const float unit = GateUp ? d.gu_unit : d.dn_unit;
    device const uint* tiles = streams + (GateUp ? d.gu_streams_off : d.dn_streams_off);
    device const half* scale = srow + (GateUp ? d.gu_srow_off : d.dn_srow_off);
    device const int* slots = sorted + offsets[tg.x];
    device const half* rows = x + ulong(offsets[tg.x]) * p.K_in;
    for (uint at = 0u; at < count;) {
        const uint left = count - at;
        if (left > 64u) {
            hy4_moe_grouped_block<128u>(rows + ulong(at) * p.K_in, slots + at, tiles, scale, out, p, min(left, 128u), tg.y * 64u, code, centre, unit, sg, lane, b);
            at += 128u;
        } else if (left > 32u) {
            hy4_moe_grouped_block<64u>(rows + ulong(at) * p.K_in, slots + at, tiles, scale, out, p, left, tg.y * 64u, code, centre, unit, sg, lane, b);
            at += 64u;
        } else if (left > 16u) {
            hy4_moe_grouped_block<32u>(rows + ulong(at) * p.K_in, slots + at, tiles, scale, out, p, left, tg.y * 64u, code, centre, unit, sg, lane, b);
            at += 32u;
        } else {
            hy4_moe_grouped_block<16u>(rows + ulong(at) * p.K_in, slots + at, tiles, scale, out, p, left, tg.y * 64u, code, centre, unit, sg, lane, b);
            at += 16u;
        }
    }
}

/** Gate and up projections of the routed experts for passes of many rows. */
kernel void hy4_moe_grouped_gu_f32(
    device const half* x [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const int* sorted [[buffer(3)]],
    device const Hy4ExpertDesc* descs [[buffer(4)]],
    device const uint* streams [[buffer(5)]],
    device const half* srow [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant Hy4GroupedParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half b[64 * 64];
    hy4_moe_grouped<true>(x, offsets, counts, sorted, descs, streams, srow, out, p, tg, sg, lane, b);
}

/** Down projection of the routed experts for passes of many rows. */
kernel void hy4_moe_grouped_dn_f32(
    device const half* x [[buffer(0)]],
    device const uint* offsets [[buffer(1)]],
    device const uint* counts [[buffer(2)]],
    device const int* sorted [[buffer(3)]],
    device const Hy4ExpertDesc* descs [[buffer(4)]],
    device const uint* streams [[buffer(5)]],
    device const half* srow [[buffer(6)]],
    device float* out [[buffer(7)]],
    constant Hy4GroupedParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup half b[64 * 64];
    hy4_moe_grouped<false>(x, offsets, counts, sorted, descs, streams, srow, out, p, tg, sg, lane, b);
}

struct Hy4AttnParams {
    uint rows; uint heads; uint rank; uint stride; uint kv_cap; uint window; uint first_pos; uint masked; uint mask_words; uint group; uint span;
    float softmax_scale;
};
constant constexpr uint kHy4TileRows = 32u;
constant constexpr float kHy4NoScore = -1.0e30f;

/** First key of the weights that a group of rows stores, a multiple of 64. */
inline uint hy4_attn_first_key(constant Hy4AttnParams& p, uint row) {
    const uint first = p.first_pos + row / p.group * p.group;
    return (first + 1u > p.window ? first + 1u - p.window : 0u) & ~63u;
}

/** `masked` of rows that attend to a list of keys per group instead of consecutive keys. */
constant constexpr uint kHy4KeyLists = 2u;

/**
 * Attention weights of one head for up to `Rows` consecutive rows of one slot. Row `r` stores `span` FP16 weights from
 * the first key of its group, scaled so that the largest one is 1, and `share` holds the factor that turns them into the
 * softmax with the sink. `peaks` is scratch: the running maximum after every block of 64 keys. `seen` limits the keys of
 * each row when `masked` is set. With `kHy4KeyLists`, group `g` attends to the `listed[g]` rows of `keys` from `g * span`
 * on, and is skipped when that is more than `span`.
 */
template <uint Rows, uint Stride, typename V>
inline void hy4_attn_weights(
    device const bfloat* q, device const V* keys, device const float* sink, device const uint* seen, device half* weights,
    device float* peaks, device float* share, device const uint* listed, constant Hy4AttnParams& p, uint2 tg, uint lane, uint sg, threadgroup float* score)
{
    constexpr uint Own = Rows / 4u;
    const uint r0 = tg.y * Rows;
    if (tg.x >= p.heads || r0 >= p.rows) return;
    const bool lists = p.masked == kHy4KeyLists;
    const uint group = r0 / p.group, found = lists ? listed[group] : 0u;
    if (found > p.span) return;
    const uint count = min(Rows, p.rows - r0), first = p.first_pos + r0, base = lists ? 0u : hy4_attn_first_key(p, r0);
    const uint blocks = lists ? (found + 63u) / 64u : min(p.span, first + count - base + 63u) / 64u, stored = p.span / 64u;
    const uint filled = lists ? blocks : stored;
    auto queries = hy4_rows<bfloat, int(Stride), int(Rows)>(q + (ulong(r0) * p.heads + tg.x) * Stride, p.heads * Stride);
    constexpr auto shape = matmul2d_descriptor(int(Rows), 64, int(Stride), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroups<4>> op;
    float top[Own], sum[Own];
    for (uint i = 0u; i < Own; ++i) {
        top[i] = kHy4NoScore;
        sum[i] = 0.0f;
    }
    const ulong row0 = ulong(tg.x) * p.rows + r0 + sg * Own;
    for (uint b = 0u; b < blocks; ++b) {
        const uint k0 = base + b * 64u;
        auto keyed = hy4_rows<V, int(Stride), 64>(keys + (lists ? ulong(group) * p.span + k0 : ulong(k0 % p.kv_cap)) * Stride, Stride);
        auto c = op.template get_destination_cooperative_tensor<decltype(queries), decltype(keyed), float>();
        op.run(queries, keyed, c);
        for (uint i = 0u; i < c.get_capacity(); ++i) {
            if (!c.is_valid_element(i)) continue;
            const auto at = c.get_multidimensional_index(i);
            score[uint(at[1]) * 64u + uint(at[0])] = c[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint2 key = uint2(k0 + lane, k0 + 32u + lane);
        for (uint i = 0u; i < Own && sg * Own + i < count; ++i) {
            const uint r = sg * Own + i, at = first + r;
            bool2 visible = lists || (key <= at && key + p.window > at);
            if (p.masked != 0u) {
                device const uint* bits = seen + ulong(r0 + r) * p.mask_words + (k0 >> 5u);
                visible = visible && bool2((bits[0] >> lane) & 1u, (bits[1] >> lane) & 1u);
            }
            const float2 d = select(float2(kHy4NoScore), float2(score[r * 64u + lane], score[r * 64u + 32u + lane]) * p.softmax_scale, visible);
            const float best = max(top[i], simd_max(max(d.x, d.y)));
            const float keep = sum[i] > 0.0f ? exp(top[i] - best) : 0.0f;
            const float2 w = select(float2(0.0f), exp(d - best), visible);
            sum[i] = sum[i] * keep + simd_sum(w.x + w.y);
            top[i] = best;
            device half* to = weights + (row0 + i) * p.span + b * 64u + lane;
            to[0] = half(w.x);
            to[32] = half(w.y);
            if (lane == 0u) peaks[(row0 + i) * stored + b] = best;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_barrier(mem_flags::mem_device);
    for (uint i = 0u; i < Own && sg * Own + i < count; ++i) {
        device half2* row = reinterpret_cast<device half2*>(weights + (row0 + i) * p.span);
        for (uint b = 0u; b < filled; ++b) {
            const float peak = b < blocks ? peaks[(row0 + i) * stored + b] : kHy4NoScore;
            if (b < blocks && peak == top[i]) continue;
            row[b * 32u + lane] = b < blocks ? half2(float2(row[b * 32u + lane]) * exp(peak - top[i])) : half2(0.0h);
        }
        if (lane != 0u) continue;
        const float m = max(sink[tg.x], top[i]), part = sum[i] > 0.0f ? exp(top[i] - m) : 0.0f;
        share[row0 + i] = part / (exp(sink[tg.x] - m) + sum[i] * part);
    }
}

template <uint Stride, typename V>
kernel void hy4_attn_weights_tile(
    device const bfloat* q [[buffer(0)]],
    device const V* keys [[buffer(1)]],
    device const float* sink [[buffer(2)]],
    device const uint* seen [[buffer(3)]],
    device half* weights [[buffer(4)]],
    device float* peaks [[buffer(5)]],
    device float* share [[buffer(6)]],
    device const uint* listed [[buffer(7)]],
    constant Hy4AttnParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup float score[64 * 64];
    if (p.stride == Stride) hy4_attn_weights<64u, Stride, V>(q, keys, sink, seen, weights, peaks, share, listed, p, tg, lane, sg, score);
}

template [[host_name("hy4_attn_weights_576_bf16")]] kernel void hy4_attn_weights_tile<576u, bfloat>(
    device const bfloat*, device const bfloat*, device const float*, device const uint*, device half*, device float*, device float*,
    device const uint*, constant Hy4AttnParams&, uint2, uint, uint);
template [[host_name("hy4_attn_weights_576_half")]] kernel void hy4_attn_weights_tile<576u, half>(
    device const bfloat*, device const half*, device const float*, device const uint*, device half*, device float*, device float*,
    device const uint*, constant Hy4AttnParams&, uint2, uint, uint);

template [[host_name("hy4_attn_weights_320_half")]] kernel void hy4_attn_weights_tile<320u, half>(
    device const bfloat*, device const half*, device const float*, device const uint*, device half*, device float*, device float*,
    device const uint*, constant Hy4AttnParams&, uint2, uint, uint);

/** Sums the values of one head under stored weights: 128 rows by 64 channels per threadgroup, with `rank` a multiple of 64. */
template <typename V>
kernel void hy4_attn_values(
    device const half* weights [[buffer(0)]],
    device const V* keys [[buffer(1)]],
    device const float* share [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device const uint* listed [[buffer(4)]],
    constant Hy4AttnParams& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint n0 = tg.x * 64u, r0 = tg.y * 128u;
    if (n0 >= p.rank || r0 >= p.rows || tg.z >= p.heads) return;
    const bool lists = p.masked == kHy4KeyLists;
    const uint group = r0 / p.group, found = lists ? listed[group] : 0u;
    if (found > p.span) return;
    const uint base = lists ? 0u : hy4_attn_first_key(p, r0), end = lists ? found : p.first_pos + min(p.rows, r0 + 128u);
    constexpr auto shape = matmul2d_descriptor(128, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroups<4>> op;
    auto c = op.template get_destination_cooperative_tensor<
        tensor<device half, extents<int32_t, 64, 128>, tensor_inline>, tensor<device V, extents<int32_t, 64, 64>, tensor_inline>, float>();
    hy4_clear(c);
    const ulong row0 = ulong(tg.z) * p.rows + r0;
    for (uint k = 0u; k < p.span && base + k < end; k += 64u) {
        auto w = hy4_rows<half, 64, 128>(weights + row0 * p.span + k, p.span);
        auto v = hy4_rows<V, 64, 64>(keys + (lists ? ulong(group) * p.span + k : ulong((base + k) % p.kv_cap)) * p.stride + n0, p.stride);
        op.run(w, v, c);
    }
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto at = c.get_multidimensional_index(i);
        const uint r = uint(at[1]);
        if (r0 + r < p.rows) out[(ulong(r0 + r) * p.heads + tg.z) * p.rank + n0 + uint(at[0])] = bfloat(c[i] * share[row0 + r]);
    }
}

template [[host_name("hy4_attn_values_bf16")]] kernel void hy4_attn_values<bfloat>(
    device const half*, device const bfloat*, device const float*, device bfloat*, device const uint*, constant Hy4AttnParams&, uint3);
template [[host_name("hy4_attn_values_half")]] kernel void hy4_attn_values<half>(
    device const half*, device const half*, device const float*, device bfloat*, device const uint*, constant Hy4AttnParams&, uint3);

struct Hy4KvUnpackParams { uint rows; };

/** Unpacks the first rows of one slot of a full cache to FP16. */
kernel void hy4_kv_unpack_half(
    device const uchar* kv [[buffer(0)]],
    device const float2* scales [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant Hy4KvUnpackParams& p [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) return;
    const Hy4KvLane row = hy4_kv_lane_full(kv, scales, r, lane);
    device half* dst = out + ulong(r) * kHy4KvStride;
    for (uint i = 0u; i < 4u; ++i) reinterpret_cast<device half4*>(dst)[i * 32u + lane] = half4(row.c[i]);
    reinterpret_cast<device half2*>(dst + kHy4KvRank)[lane] = half2(row.pe);
}

struct Hy4KeyMaskParams { uint rows; uint sparse_k; uint words; uint first_pos; };

/** Turns the selected keys of each row into a bit mask. A row whose history fits in `sparse_k` sees every key. */
kernel void hy4_selected_key_mask(
    device const int* topk [[buffer(0)]],
    device atomic_uint* seen [[buffer(1)]],
    constant Hy4KeyMaskParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (t >= p.rows) return;
    device atomic_uint* bits = seen + ulong(t) * p.words;
    const bool all = p.first_pos + t + 1u <= p.sparse_k;
    for (uint i = tid; i < p.words; i += tpg) atomic_store_explicit(bits + i, all ? ~0u : 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    if (all) return;
    for (uint i = tid; i < p.sparse_k; i += tpg) {
        const int j = topk[ulong(t) * p.sparse_k + i];
        if (j >= 0 && uint(j) < p.words * 32u) atomic_fetch_or_explicit(bits + (uint(j) >> 5u), 1u << (uint(j) & 31u), memory_order_relaxed);
    }
}

struct Hy4KeyListParams { uint rows; uint group; uint sparse_k; uint words; uint limit; uint heads; uint mask_words; };

/**
 * Lists the keys that the rows of a group selected, in order of position, without repeats. `bits` and `before` hold one
 * word per 32 positions: the selected keys and how many of them come earlier. `found` is the full count, also when it is
 * more than the `limit` entries of a list; `single` then holds the threadgroups that attend the rows one by one.
 */
kernel void hy4_key_lists(
    device const int* topk [[buffer(0)]],
    device atomic_uint* bits [[buffer(1)]],
    device uint* before [[buffer(2)]],
    device uint* list [[buffer(3)]],
    device uint* found [[buffer(4)]],
    device packed_uint3* single [[buffer(5)]],
    constant Hy4KeyListParams& p [[buffer(6)]],
    uint g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    threadgroup uint part[256];
    const uint r0 = g * p.group;
    if (r0 >= p.rows || tpg > 256u) return;
    const uint rows = min(p.group, p.rows - r0);
    device atomic_uint* own = bits + ulong(g) * p.words;
    device uint* rank = before + ulong(g) * p.words;
    device uint* out = list + ulong(g) * p.limit;
    for (uint i = tid; i < p.words; i += tpg) atomic_store_explicit(own + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    device const int* chosen = topk + ulong(r0) * p.sparse_k;
    for (uint i = tid; i < rows * p.sparse_k; i += tpg) {
        const int j = chosen[i];
        if (j >= 0 && uint(j) < p.words * 32u) atomic_fetch_or_explicit(own + (uint(j) >> 5u), 1u << (uint(j) & 31u), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_device);
    const uint width = (p.words + tpg - 1u) / tpg, first = min(tid * width, p.words), last = min(first + width, p.words);
    uint n = 0u;
    for (uint i = first; i < last; ++i) n += popcount(atomic_load_explicit(own + i, memory_order_relaxed));
    part[tid] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint at = 0u;
    for (uint i = 0u; i < tid; ++i) at += part[i];
    for (uint i = first; i < last; ++i) {
        rank[i] = at;
        for (uint v = atomic_load_explicit(own + i, memory_order_relaxed); v != 0u; v &= v - 1u, ++at) {
            if (at < p.limit) out[at] = i * 32u + ctz(v);
        }
    }
    if (tid != tpg - 1u) return;
    found[g] = at;
    single[g] = packed_uint3(at > p.limit ? p.heads : 0u, rows, 1u);
}

/** Marks the entries of its group's key list that each row selected. */
kernel void hy4_listed_key_mask(
    device const int* topk [[buffer(0)]],
    device const uint* bits [[buffer(1)]],
    device const uint* before [[buffer(2)]],
    device atomic_uint* seen [[buffer(3)]],
    constant Hy4KeyListParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]])
{
    if (t >= p.rows) return;
    device atomic_uint* own = seen + ulong(t) * p.mask_words;
    for (uint i = tid; i < p.mask_words; i += tpg) atomic_store_explicit(own + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    const ulong words = ulong(t / p.group) * p.words;
    for (uint i = tid; i < p.sparse_k; i += tpg) {
        const int j = topk[ulong(t) * p.sparse_k + i];
        if (j < 0 || uint(j) >= p.words * 32u) continue;
        const ulong word = words + (uint(j) >> 5u);
        const uint at = before[word] + popcount(bits[word] & ((1u << (uint(j) & 31u)) - 1u));
        if (at < p.limit) atomic_fetch_or_explicit(own + (at >> 5u), 1u << (at & 31u), memory_order_relaxed);
    }
}

/** Unpacks the listed rows of one slot of a full cache to FP16 and clears the rest of the last block of 64. */
kernel void hy4_kv_unpack_listed(
    device const uchar* kv [[buffer(0)]],
    device const float2* scales [[buffer(1)]],
    device const uint* list [[buffer(2)]],
    device const uint* found [[buffer(3)]],
    device half* out [[buffer(4)]],
    constant Hy4KeyListParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n = found[tg.y];
    if (n > p.limit || tg.x >= ((n + 63u) & ~63u)) return;
    const ulong at = ulong(tg.y) * p.limit + tg.x;
    device half* dst = out + at * kHy4KvStride;
    if (tg.x >= n) {
        for (uint i = lane; i < kHy4KvStride; i += 32u) dst[i] = 0.0h;
        return;
    }
    const Hy4KvLane row = hy4_kv_lane_full(kv, scales, list[at], lane);
    for (uint i = 0u; i < 4u; ++i) reinterpret_cast<device half4*>(dst)[i * 32u + lane] = half4(row.c[i]);
    reinterpret_cast<device half2*>(dst + kHy4KvRank)[lane] = half2(row.pe);
}

/** Maps 32 rows of one query head into the KV latent space at once and rotates their positional part. */
kernel void hy4_mla_absorb_tile_bf16(
    device const bfloat* q_b [[buffer(0)]],
    device const bfloat* kv_b [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const uchar* axes [[buffer(3)]],
    device const int* thw [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Hy4AbsorbParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tptg [[threads_per_threadgroup]])
{
    const uint tpg = tptg.x * tptg.y;
    const uint r0 = tg.y * kHy4TileRows;
    if (tg.x >= p.heads || r0 >= p.T || p.kv_rank != kHy4KvRank) return;
    const uint count = min(kHy4TileRows, p.T - r0), width = p.qk_nope + p.rope_dim;
    device const bfloat* q = q_b + (ulong(r0) * p.heads + tg.x) * width;
    device const bfloat* w = kv_b + ulong(tg.x) * (p.qk_nope + p.v_dim) * kHy4KvRank;
    device bfloat* dst = out + (ulong(r0) * p.heads + tg.x) * kHy4KvStride;
    constexpr auto shape = matmul2d_descriptor(32, 512, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroups<4>> op;
    using Left = tensor<device bfloat, extents<int32_t, 64, 32>, tensor_inline>;
    using Right = tensor<device bfloat, extents<int32_t, 512, 64>, tensor_inline>;
    auto c = op.get_destination_cooperative_tensor<Left, Right, float>();
    hy4_clear(c);
    for (uint k0 = 0u; k0 + 64u <= p.qk_nope; k0 += 64u) {
        Left left = hy4_rows<bfloat, 64, 32>(q + k0, p.heads * width);
        Right right = hy4_rows<bfloat, 512, 64>(w + ulong(k0) * kHy4KvRank, kHy4KvRank);
        op.run(left, right, c);
    }
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto at = c.get_multidimensional_index(i);
        if (uint(at[1]) < count) dst[ulong(uint(at[1])) * p.heads * kHy4KvStride + uint(at[0])] = bfloat(c[i]);
    }
    const uint half_dim = p.rope_dim >> 1u;
    for (uint n = tid; n < count * half_dim; n += tpg) {
        const uint r = n / half_dim, i = n % half_dim;
        const uint a = p.rope_interleaved != 0u ? 2u * i : i;
        const uint b = p.rope_interleaved != 0u ? 2u * i + 1u : half_dim + i;
        device const bfloat* pe = q + ulong(r) * p.heads * width + p.qk_nope;
        device bfloat* to = dst + ulong(r) * p.heads * kHy4KvStride + kHy4KvRank;
        const float2 v = hy4_rope_pair(float2(float(pe[a]), float(pe[b])), i, inv_freq, axes, thw + 3u * (r0 + r));
        to[a] = bfloat(v.x);
        to[b] = bfloat(v.y);
    }
}

/** Maps 32 rows of attention latents to 64 values of one head at once and applies the output gate. */
kernel void hy4_mla_unabsorb_tile_bf16(
    device const bfloat* lat [[buffer(0)]],
    device const bfloat* kv_b [[buffer(1)]],
    device const bfloat* gate [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant Hy4UnabsorbParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]])
{
    const uint r0 = tg.y * kHy4TileRows, v0 = tg.z * 64u;
    if (tg.x >= p.heads || r0 >= p.T || v0 + 64u > p.v_dim || p.kv_rank != kHy4KvRank) return;
    const uint count = min(kHy4TileRows, p.T - r0);
    const ulong row = ulong(r0) * p.heads + tg.x;
    device const bfloat* w = kv_b + (ulong(tg.x) * (p.qk_nope + p.v_dim) + p.qk_nope + v0) * kHy4KvRank;
    constexpr auto shape = matmul2d_descriptor(32, 64, 512, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroups<4>> op;
    using Left = tensor<device bfloat, extents<int32_t, 512, 32>, tensor_inline>;
    using Right = tensor<device bfloat, extents<int32_t, 512, 64>, tensor_inline>;
    auto c = op.get_destination_cooperative_tensor<Left, Right, float>();
    Left left = hy4_rows<bfloat, 512, 32>(lat + row * kHy4KvRank, p.heads * kHy4KvRank);
    Right right = hy4_rows<bfloat, 512, 64>(w, kHy4KvRank);
    op.run(left, right, c);
    for (uint i = 0u; i < c.get_capacity(); ++i) {
        if (!c.is_valid_element(i)) continue;
        const auto at = c.get_multidimensional_index(i);
        const uint r = uint(at[1]);
        if (r >= count) continue;
        const ulong to = (row + ulong(r) * p.heads) * p.v_dim + v0 + uint(at[0]);
        out[to] = bfloat(p.gated != 0u ? c[i] * hy4_sigmoid(float(gate[to])) : c[i]);
    }
}
#endif
