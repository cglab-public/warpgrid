#include "models/nemochonk/cuda/vision.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#define CHECK_CUDA_V(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { \
    fprintf(stderr, "CUDA nemochonk vision error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    throw std::runtime_error("CUDA nemochonk vision error"); } } while(0)
#define CHECK_CUBLAS_V(x) do { cublasStatus_t _s = (x); if (_s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS nemochonk vision error %s:%d: %d\n", __FILE__, __LINE__, (int)_s); \
    throw std::runtime_error("cuBLAS nemochonk vision error"); } } while(0)

namespace ink {

__global__ void nemochonk_vision_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

// RMSNorm over the last dim D (one block per row).
__global__ void nemochonk_vision_rmsnorm(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int S, int D, float eps)
{
    __shared__ float smem[32];
    int row = blockIdx.x;
    if (row >= S) return;
    const __nv_bfloat16* xp = x + (int64_t)row * D;
    __nv_bfloat16* yp = out + (int64_t)row * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xp[d]);
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    float total = 0.0f;
    for (int i = 0; i < nw; ++i) total += smem[i];
    float scale = rsqrtf(total / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        yp[d] = __float2bfloat16(__bfloat162float(xp[d]) * scale * __bfloat162float(w[d]));
    }
}

// 2D RoPE for Pixtral-style vision attention. Split-half pairs (pair, pair + head_dim/2)
// are rotated (matching Pixtral apply_rotary_pos_emb); first head_dim/4 pairs carry the
// height frequency, remaining pairs carry the width frequency with the odd-index offset
// of Pixtral's freqs[::2] / freqs[1::2] split.
__global__ void nemochonk_vision_rope_qk(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    int S, int wp, int n_heads, int head_dim, float rope_theta)
{
    int s = blockIdx.y;
    int h = blockIdx.x;
    int pair = threadIdx.x;
    int half = head_dim >> 1;
    if (s >= S || h >= n_heads || pair >= half) return;
    int D = n_heads * head_dim;
    int c0 = h * head_dim + pair;
    int c1 = c0 + half;
    int64_t idx0 = (int64_t)s * D + c0;
    int64_t idx1 = (int64_t)s * D + c1;
    int quarter = head_dim >> 2;
    int py = s / wp;
    int px = s - py * wp;
    int exponent = (pair < quarter) ? (4 * pair) : (4 * (pair - quarter) + 2);
    float pos = (pair < quarter) ? (float)py : (float)px;
    float ang = pos * powf(rope_theta, -((float)exponent) / (float)head_dim);
    float c = cosf(ang), sn = sinf(ang);
    float q0 = __bfloat162float(Q[idx0]);
    float q1 = __bfloat162float(Q[idx1]);
    float k0 = __bfloat162float(K[idx0]);
    float k1 = __bfloat162float(K[idx1]);
    Q[idx0] = __float2bfloat16(q0 * c - q1 * sn);
    Q[idx1] = __float2bfloat16(q1 * c + q0 * sn);
    K[idx0] = __float2bfloat16(k0 * c - k1 * sn);
    K[idx1] = __float2bfloat16(k1 * c + k0 * sn);
}

__global__ void nemochonk_vision_bidir_attn(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ out,
    int S, int n_heads, int head_dim)
{
    int h = blockIdx.x;
    int qi = blockIdx.y;
    int d = threadIdx.x;
    if (h >= n_heads || qi >= S) return;
    int D = n_heads * head_dim;
    float qv = (d < head_dim) ? __bfloat162float(Q[(int64_t)qi * D + h * head_dim + d]) : 0.0f;
    float scale = rsqrtf((float)head_dim);
    float m_val = -1e30f;
    float l_val = 0.0f;
    float acc = 0.0f;
    __shared__ float sm_w[32];
    int lane = d & 31;
    int wid = d >> 5;
    int n_warps = (head_dim + 31) >> 5;
    for (int ki = 0; ki < S; ++ki) {
        float kv = (d < head_dim) ? __bfloat162float(K[(int64_t)ki * D + h * head_dim + d]) : 0.0f;
        float prod = qv * kv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffff, prod, off);
        if (lane == 0) sm_w[wid] = prod;
        __syncthreads();
        float dot = 0.0f;
        for (int w = 0; w < n_warps; ++w) dot += sm_w[w];
        dot *= scale;
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        float vv = (d < head_dim) ? __bfloat162float(V[(int64_t)ki * D + h * head_dim + d]) : 0.0f;
        acc = acc * alpha + p * vv;
        l_val = l_val * alpha + p;
        m_val = m_new;
        __syncthreads();
    }
    if (d < head_dim) out[(int64_t)qi * D + h * head_dim + d] = __float2bfloat16(acc / l_val);
}

__global__ void nemochonk_vision_residual_add(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ proj,
    int S, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)S * D;
    if (idx >= total) return;
    hidden[idx] = __float2bfloat16(__bfloat162float(hidden[idx]) + __bfloat162float(proj[idx]));
}

__global__ void nemochonk_vision_silu_mul(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    size_t N)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = __bfloat162float(gate[i]);
    out[i] = __float2bfloat16((g / (1.0f + expf(-g))) * __bfloat162float(up[i]));
}

__global__ void nemochonk_vision_gelu_tanh(
    __nv_bfloat16* __restrict__ x,
    size_t N)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float v = __bfloat162float(x[i]);
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    x[i] = __float2bfloat16(0.5f * v * (1.0f + tanhf(inner)));
}

// Channel-major patch merge matching Mistral3PatchMerger: unfold on [D, h, w]
// gives index c * merge^2 + dy * merge + dx for each merged token.
__global__ void nemochonk_vision_patch_merge(
    const __nv_bfloat16* __restrict__ hidden,
    __nv_bfloat16* __restrict__ merged,
    int gh, int gw, int D, int merge)
{
    int mt = blockIdx.x;
    int total = gh * gw;
    if (mt >= total) return;
    int mh = mt / gw;
    int mw = mt - mh * gw;
    int wp = gw * merge;
    for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < D; c += gridDim.y * blockDim.x) {
        for (int sub = 0; sub < merge * merge; ++sub) {
            int dy = sub / merge;
            int dx = sub - dy * merge;
            int src_row = (mh * merge + dy) * wp + (mw * merge + dx);
            merged[(int64_t)mt * (D * merge * merge) + (int64_t)c * (merge * merge) + sub] =
                hidden[(int64_t)src_row * D + c];
        }
    }
}

__global__ void nemochonk_vision_scatter_streams(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ vis_embeds,
    const int32_t* __restrict__ vis_positions,
    int n_vis, int start_pos, int T, int dim, int R,
    const int32_t* __restrict__ d_pos)
{
    int k = blockIdx.x;
    if (k >= n_vis) return;
    int base_pos = d_pos ? d_pos[0] : start_pos;
    int pos = vis_positions[k];
    if (pos < base_pos || pos >= base_pos + T) return;
    int t = pos - base_pos;
    const __nv_bfloat16* src = vis_embeds + (int64_t)k * dim;
    __nv_bfloat16* base = streams + (int64_t)t * R * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        __nv_bfloat16 v = src[d];
        for (int s = 0; s < R; ++s) base[(int64_t)s * dim + d] = v;
    }
}

void launch_nemochonk_vision_scatter(
    __nv_bfloat16* streams,
    const __nv_bfloat16* vis_embeds,
    const int32_t* vis_positions,
    int n_vis, int start_pos, int T, int dim, int num_residuals, cudaStream_t stream,
    const int32_t* d_pos)
{
    if (n_vis <= 0) return;
    nemochonk_vision_scatter_streams<<<n_vis, 256, 0, stream>>>(
        streams, vis_embeds, vis_positions, n_vis, start_pos, T, dim, num_residuals, d_pos);
}

size_t NemoChonkVisionCuda::scratch_bytes_for(int patch_tokens, int merged_tokens) const {
    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~(size_t)255u; };
    const size_t feat = (size_t)patch_size * (size_t)patch_size * (size_t)in_channels;
    const size_t m_d = (size_t)merge_size * (size_t)merge_size * (size_t)hidden_size;
    const size_t n = (size_t)std::max(0, patch_tokens);
    const size_t m = (size_t)std::max(0, merged_tokens);
    return align256(n * feat * sizeof(float)) + align256(n * feat * sizeof(__nv_bfloat16)) +
           5u * align256(n * (size_t)hidden_size * sizeof(__nv_bfloat16)) +
           2u * align256(n * (size_t)inter_size * sizeof(__nv_bfloat16)) +
           2u * align256(m * m_d * sizeof(__nv_bfloat16));
}

NemoChonkVisionCuda::~NemoChonkVisionCuda() {
    for (void* p : allocs) cudaFree(p);
    if (image_scratch) { cudaFree(image_scratch); image_scratch = nullptr; }
    image_scratch_bytes = 0;
}

uint8_t* NemoChonkVisionCuda::ensure_image_scratch(size_t nbytes) {
    if (nbytes > image_scratch_bytes) {
        if (image_scratch) { cudaFree(image_scratch); image_scratch = nullptr; }
        image_scratch_bytes = 0;
        void* p = nullptr;
        CHECK_CUDA_V(cudaMalloc(&p, nbytes));
        image_scratch = static_cast<uint8_t*>(p);
        image_scratch_bytes = nbytes;
    }
    return image_scratch;
}

bool NemoChonkVisionCuda::try_load(SafetensorsFile& st, const NemoChonkConfig& cfg, std::vector<uint8_t>& scratch) {
    if (!cfg.vision.enabled) { loaded = false; return false; }
    const auto& vc = cfg.vision;
    const bool native_keys = st.has("vision_encoder.ln_pre.weight");
    const bool hf_keys = !native_keys && st.has("model.vision_tower.ln_pre.weight");
    if (!native_keys && !hf_keys) { loaded = false; return false; }
    if (vc.adapter_bias) {
        throw std::runtime_error("NemoChonk vision: adapter_bias=true is not supported");
    }
    const std::string v_pfx = native_keys ? "vision_encoder." : "model.vision_tower.";
    const std::string pre_mm_key = native_keys ? "pre_mm_projector_norm.weight"
                                               : "model.multi_modal_projector.norm.weight";
    const std::string merger_key = native_keys ? "patch_merger.merging_layer.weight"
                                               : "model.multi_modal_projector.patch_merger.merging_layer.weight";
    const std::string adapter_in_key = native_keys ? "vision_language_adapter.w_in.weight"
                                                   : "model.multi_modal_projector.linear_1.weight";
    const std::string adapter_out_key = native_keys ? "vision_language_adapter.w_out.weight"
                                                    : "model.multi_modal_projector.linear_2.weight";
    hidden_size = vc.hidden_size;
    num_layers = vc.num_hidden_layers;
    num_heads = vc.num_attention_heads;
    head_dim = vc.head_dim;
    inter_size = vc.intermediate_size;
    patch_size = vc.patch_size;
    merge_size = vc.spatial_merge_size;
    in_channels = vc.num_channels;
    text_hidden = cfg.dim;
    max_edge_features = vc.max_edge_features();
    rms_eps = vc.rms_norm_eps;
    rope_theta = vc.rope_theta;
    has_pre_mm_norm = vc.add_pre_mm_projector_layer_norm && st.has(pre_mm_key);

    if (hidden_size <= 0 || hidden_size > 65536 || text_hidden <= 0 || text_hidden > 65536 ||
        num_layers <= 0 || num_layers > 256 || num_heads <= 0 || num_heads > 128 ||
        head_dim <= 0 || head_dim > 1024 || (head_dim % 4) != 0 ||
        num_heads * head_dim != hidden_size || inter_size <= 0 || inter_size > 262144 ||
        patch_size < 1 || patch_size > 128 || merge_size < 1 || merge_size > 8 ||
        in_channels != 3 ||
        text_hidden > hidden_size * merge_size * merge_size) {
        throw std::runtime_error("NemoChonk vision: unsupported vision config dimensions");
    }
    auto ld = [&](const std::string& name) -> __nv_bfloat16* {
        const auto& m = st.info(name);
        if (m.dtype != "BF16") {
            throw std::runtime_error("NemoChonk vision: tensor " + name + " is not BF16");
        }
        void* p = nullptr;
        CHECK_CUDA_V(cudaMalloc(&p, m.nbytes));
        allocs.push_back(p);
        alloc_bytes.push_back(m.nbytes);
        if (m.nbytes > 0) {
            if (scratch.size() < m.nbytes) scratch.resize(m.nbytes);
            st.pread_slice(name, 0, scratch.data(), m.nbytes);
            CHECK_CUDA_V(cudaMemcpy(p, scratch.data(), m.nbytes, cudaMemcpyHostToDevice));
        }
        return reinterpret_cast<__nv_bfloat16*>(p);
    };
    auto expect_bf16 = [&](const std::string& name, size_t elems) {
        const auto& m = st.info(name);
        if (m.dtype != "BF16" || m.nbytes != elems * 2u) {
            throw std::runtime_error("NemoChonk vision: tensor " + name + " shape/dtype mismatch");
        }
    };
    const size_t h_elems = (size_t)hidden_size;
    const size_t hh_elems = h_elems * h_elems;
    const size_t hi_elems = h_elems * (size_t)inter_size;
    const size_t m_elems = (size_t)merge_size * (size_t)merge_size;
    expect_bf16(v_pfx + "patch_conv.weight",
                h_elems * (size_t)in_channels * (size_t)patch_size * (size_t)patch_size);
    expect_bf16(v_pfx + "ln_pre.weight", h_elems);
    for (int i = 0; i < num_layers; ++i) {
        const std::string pfx = v_pfx + "transformer.layers." + std::to_string(i) + ".";
        expect_bf16(pfx + "attention_norm.weight", h_elems);
        expect_bf16(pfx + "ffn_norm.weight", h_elems);
        expect_bf16(pfx + (native_keys ? "attention.wq.weight" : "attention.q_proj.weight"), hh_elems);
        expect_bf16(pfx + (native_keys ? "attention.wk.weight" : "attention.k_proj.weight"), hh_elems);
        expect_bf16(pfx + (native_keys ? "attention.wv.weight" : "attention.v_proj.weight"), hh_elems);
        expect_bf16(pfx + (native_keys ? "attention.wo.weight" : "attention.o_proj.weight"), hh_elems);
        expect_bf16(pfx + (native_keys ? "feed_forward.w1.weight" : "feed_forward.gate_proj.weight"), hi_elems);
        expect_bf16(pfx + (native_keys ? "feed_forward.w2.weight" : "feed_forward.down_proj.weight"), hi_elems);
        expect_bf16(pfx + (native_keys ? "feed_forward.w3.weight" : "feed_forward.up_proj.weight"), hi_elems);
    }
    if (has_pre_mm_norm) expect_bf16(pre_mm_key, h_elems);
    expect_bf16(merger_key, h_elems * h_elems * m_elems);
    expect_bf16(adapter_in_key, (size_t)text_hidden * h_elems);
    expect_bf16(adapter_out_key, (size_t)text_hidden * (size_t)text_hidden);

    patch_conv_w = ld(v_pfx + "patch_conv.weight");
    ln_pre_w = ld(v_pfx + "ln_pre.weight");
    layers.resize(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        std::string p = v_pfx + "transformer.layers." + std::to_string(i) + ".";
        auto& l = layers[(size_t)i];
        l.attn_norm_w = ld(p + "attention_norm.weight");
        l.ffn_norm_w = ld(p + "ffn_norm.weight");
        l.wq = ld(p + (native_keys ? "attention.wq.weight" : "attention.q_proj.weight"));
        l.wk = ld(p + (native_keys ? "attention.wk.weight" : "attention.k_proj.weight"));
        l.wv = ld(p + (native_keys ? "attention.wv.weight" : "attention.v_proj.weight"));
        l.wo = ld(p + (native_keys ? "attention.wo.weight" : "attention.o_proj.weight"));
        l.w1 = ld(p + (native_keys ? "feed_forward.w1.weight" : "feed_forward.gate_proj.weight"));
        l.w2 = ld(p + (native_keys ? "feed_forward.w2.weight" : "feed_forward.down_proj.weight"));
        l.w3 = ld(p + (native_keys ? "feed_forward.w3.weight" : "feed_forward.up_proj.weight"));
    }
    if (has_pre_mm_norm) pre_mm_norm_w = ld(pre_mm_key);
    merger_w = ld(merger_key);
    adapter_in_w = ld(adapter_in_key);
    adapter_out_w = ld(adapter_out_key);
    {
        const int side = patch_size * merge_size;
        const int cfg_edge = std::max(1, std::max(vc.max_image_size > 0 ? vc.max_image_size : vc.image_size, 1));
        if (cfg_edge > 16384) {
            throw std::runtime_error("NemoChonk vision: max_image_size exceeds 16384");
        }
        const int max_edge = std::max(side, (cfg_edge / side) * side);
        const int hp_max = max_edge / patch_size;
        const int wp_max = hp_max;
        const int tokens_max = (hp_max / merge_size) * (wp_max / merge_size);
        const size_t need = scratch_bytes_for(hp_max * wp_max, tokens_max);
        ensure_image_scratch(need);
        CHECK_CUDA_V(cudaMemset(image_scratch, 0, need));
        CHECK_CUDA_V(cudaDeviceSynchronize());
    }
    loaded = true;
    fprintf(stderr, "[warpgrid-nemochonk] Loaded Vision Tower (%d layers, D=%d -> %d, %d heads, head_dim=%d, patch=%d, merge=%d, BF16)\n",
            num_layers, hidden_size, text_hidden, num_heads, head_dim, patch_size, merge_size);
    return true;
}

void NemoChonkVisionCuda::stream_weights_to_peer(const std::function<void(const void*, size_t)>& send_fn) const {
    int32_t pre_mm_flag = has_pre_mm_norm ? 1 : 0;
    send_fn(&pre_mm_flag, sizeof(pre_mm_flag));
    std::vector<uint8_t> buf;
    for (size_t i = 0; i < allocs.size(); ++i) {
        const size_t nb = alloc_bytes[i];
        if (buf.size() < nb) buf.resize(nb);
        if (nb > 0) {
            CHECK_CUDA_V(cudaMemcpy(buf.data(), allocs[i], nb, cudaMemcpyDeviceToHost));
            send_fn(buf.data(), nb);
        }
    }
}

bool NemoChonkVisionCuda::try_load_from_peer(const NemoChonkConfig& cfg, const std::function<void(void*, size_t)>& recv_fn) {
    const auto& vc = cfg.vision;
    hidden_size = vc.hidden_size;
    num_layers = vc.num_hidden_layers;
    num_heads = vc.num_attention_heads;
    head_dim = vc.head_dim;
    inter_size = vc.intermediate_size;
    patch_size = vc.patch_size;
    merge_size = vc.spatial_merge_size;
    in_channels = vc.num_channels;
    text_hidden = cfg.dim;
    max_edge_features = vc.max_edge_features();
    rms_eps = vc.rms_norm_eps;
    rope_theta = vc.rope_theta;
    int32_t pre_mm_flag = 0;
    recv_fn(&pre_mm_flag, sizeof(pre_mm_flag));
    has_pre_mm_norm = (pre_mm_flag != 0);

    if (hidden_size <= 0 || hidden_size > 65536 || text_hidden <= 0 || text_hidden > 65536 ||
        num_layers <= 0 || num_layers > 256 || num_heads <= 0 || num_heads > 128 ||
        head_dim <= 0 || head_dim > 1024 || (head_dim % 4) != 0 ||
        num_heads * head_dim != hidden_size || inter_size <= 0 || inter_size > 262144 ||
        patch_size < 1 || patch_size > 128 || merge_size < 1 || merge_size > 8 ||
        in_channels != 3 ||
        text_hidden > hidden_size * merge_size * merge_size) {
        throw std::runtime_error("NemoChonk vision: unsupported vision config dimensions");
    }
    std::vector<uint8_t> buf;
    auto rx = [&](size_t elems) -> __nv_bfloat16* {
        const size_t nb = elems * sizeof(__nv_bfloat16);
        void* p = nullptr;
        CHECK_CUDA_V(cudaMalloc(&p, nb));
        allocs.push_back(p);
        alloc_bytes.push_back(nb);
        if (nb > 0) {
            if (buf.size() < nb) buf.resize(nb);
            recv_fn(buf.data(), nb);
            CHECK_CUDA_V(cudaMemcpy(p, buf.data(), nb, cudaMemcpyHostToDevice));
        }
        return reinterpret_cast<__nv_bfloat16*>(p);
    };
    const size_t h_elems = (size_t)hidden_size;
    const size_t hh_elems = h_elems * h_elems;
    const size_t hi_elems = h_elems * (size_t)inter_size;
    const size_t m_elems = (size_t)merge_size * (size_t)merge_size;
    patch_conv_w = rx(h_elems * (size_t)in_channels * (size_t)patch_size * (size_t)patch_size);
    ln_pre_w = rx(h_elems);
    layers.resize(num_layers);
    for (int i = 0; i < num_layers; ++i) {
        auto& l = layers[(size_t)i];
        l.attn_norm_w = rx(h_elems);
        l.ffn_norm_w = rx(h_elems);
        l.wq = rx(hh_elems);
        l.wk = rx(hh_elems);
        l.wv = rx(hh_elems);
        l.wo = rx(hh_elems);
        l.w1 = rx(hi_elems);
        l.w2 = rx(hi_elems);
        l.w3 = rx(hi_elems);
    }
    if (has_pre_mm_norm) pre_mm_norm_w = rx(h_elems);
    merger_w = rx(h_elems * h_elems * m_elems);
    adapter_in_w = rx((size_t)text_hidden * h_elems);
    adapter_out_w = rx((size_t)text_hidden * (size_t)text_hidden);
    {
        const int side = patch_size * merge_size;
        const int cfg_edge = std::max(1, std::max(vc.max_image_size > 0 ? vc.max_image_size : vc.image_size, 1));
        if (cfg_edge > 16384) {
            throw std::runtime_error("NemoChonk vision: max_image_size exceeds 16384");
        }
        const int max_edge = std::max(side, (cfg_edge / side) * side);
        const int hp_max = max_edge / patch_size;
        const int wp_max = hp_max;
        const int tokens_max = (hp_max / merge_size) * (wp_max / merge_size);
        const size_t need = scratch_bytes_for(hp_max * wp_max, tokens_max);
        ensure_image_scratch(need);
        CHECK_CUDA_V(cudaMemset(image_scratch, 0, need));
        CHECK_CUDA_V(cudaDeviceSynchronize());
    }
    loaded = true;
    return true;
}

void NemoChonkVisionCuda::encode_image(
    const PreprocessedImage& img,
    __nv_bfloat16* d_out_embeds,
    cublasHandle_t cublas,
    cudaStream_t stream)
{
    if (!loaded) throw std::runtime_error("NemoChonk vision encoder not loaded");
    const int gh = img.grid_h;
    const int gw = img.grid_w;
    const int hp = gh * merge_size;
    const int wp = gw * merge_size;
    const int N = hp * wp;
    const int M_tok = gh * gw;
    const int feat = patch_size * patch_size * in_channels;
    const int D = hidden_size;
    const int M_D = (merge_size * merge_size) * D;

    if (gh <= 0 || gw <= 0 || patch_size <= 0 || merge_size <= 0 || in_channels != 3 ||
        D <= 0 || inter_size <= 0 || text_hidden <= 0 || N <= 0 || N > 65535 ||
        (int64_t)gh * (int64_t)gw > 1048576) {
        throw std::runtime_error("NemoChonk vision: invalid image/config dimensions");
    }
    const int64_t expected_patches = (int64_t)N * (int64_t)feat;
    if (expected_patches <= 0 || (int64_t)img.patches_f32.size() != expected_patches) {
        throw std::runtime_error("NemoChonk vision: patch count does not match image grid");
    }
    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~(size_t)255u; };
    const size_t need = scratch_bytes_for(N, M_tok);
    if (!image_scratch || need > image_scratch_bytes) {
        throw std::runtime_error("NemoChonk vision: image exceeds preallocated scratch");
    }
    const size_t sz_patches_f32 = img.patches_f32.size() * sizeof(float);
    const size_t sz_feat = (size_t)N * (size_t)feat * sizeof(__nv_bfloat16);
    const size_t sz_n_d = (size_t)N * (size_t)D * sizeof(__nv_bfloat16);
    const size_t sz_inter = (size_t)N * (size_t)inter_size * sizeof(__nv_bfloat16);
    const size_t sz_merged = (size_t)M_tok * (size_t)M_D * sizeof(__nv_bfloat16);
    uint8_t* ws = image_scratch;
    size_t ws_off = 0;
    auto carve = [&](size_t sz) -> uint8_t* { uint8_t* p = ws + ws_off; ws_off += align256(sz); return p; };

    float* d_patches_f32 = reinterpret_cast<float*>(carve(sz_patches_f32));
    __nv_bfloat16* d_patches = reinterpret_cast<__nv_bfloat16*>(carve(sz_feat));
    __nv_bfloat16* d_hidden = reinterpret_cast<__nv_bfloat16*>(carve(sz_n_d));
    __nv_bfloat16* d_norm = reinterpret_cast<__nv_bfloat16*>(carve(sz_n_d));
    __nv_bfloat16* d_q = reinterpret_cast<__nv_bfloat16*>(carve(sz_n_d));
    __nv_bfloat16* d_k = reinterpret_cast<__nv_bfloat16*>(carve(sz_n_d));
    __nv_bfloat16* d_v = reinterpret_cast<__nv_bfloat16*>(carve(sz_n_d));
    __nv_bfloat16* d_gate = reinterpret_cast<__nv_bfloat16*>(carve(sz_inter));
    __nv_bfloat16* d_up = reinterpret_cast<__nv_bfloat16*>(carve(sz_inter));
    __nv_bfloat16* d_merged = reinterpret_cast<__nv_bfloat16*>(carve(sz_merged));
    __nv_bfloat16* d_proj_h = reinterpret_cast<__nv_bfloat16*>(carve(sz_merged));
    // Aliased scratch (stream-ordered reuse): patch_out shares v (unused until qkv, and again
    // free after the layer loop for the merger output); attn shares norm (free once qkv are
    // computed); proj shares q (free once attention has consumed it); mlp output reuses gate
    // in-place in the elementwise silu-mul kernel.
    __nv_bfloat16* d_patch_out = d_v;
    __nv_bfloat16* d_attn = d_norm;
    __nv_bfloat16* d_proj = d_q;
    __nv_bfloat16* d_mlp = d_gate;

    CHECK_CUBLAS_V(cublasSetStream(cublas, stream));
    auto gemm = [&](const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N_out, int K,
                    const char* stage) {
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N_out, M, K, &alpha,
            W, CUDA_R_16BF, K,
            X, CUDA_R_16BF, K, &beta,
            Y, CUDA_R_16BF, N_out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            fprintf(stderr, "[nemochonk-vision] gemm failed stage=%s M=%d N=%d K=%d status=%d\n",
                    stage, M, N_out, K, (int)st);
        }
        CHECK_CUBLAS_V(st);
    };

    CHECK_CUDA_V(cudaMemcpyAsync(d_patches_f32, img.patches_f32.data(),
                                 img.patches_f32.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    nemochonk_vision_f32_to_bf16<<<((size_t)img.patches_f32.size() + 255) / 256, 256, 0, stream>>>(
        d_patches_f32, d_patches, img.patches_f32.size());
    gemm(d_patches, patch_conv_w, d_patch_out, N, D, feat, "patch_conv");
    nemochonk_vision_rmsnorm<<<N, 256, 0, stream>>>(
        d_patch_out, ln_pre_w, d_hidden, N, D, rms_eps);

    for (int i = 0; i < num_layers; ++i) {
        const auto& l = layers[(size_t)i];
        nemochonk_vision_rmsnorm<<<N, 256, 0, stream>>>(
            d_hidden, l.attn_norm_w, d_norm, N, D, rms_eps);
        gemm(d_norm, l.wq, d_q, N, D, D, "layer_wq");
        gemm(d_norm, l.wk, d_k, N, D, D, "layer_wk");
        gemm(d_norm, l.wv, d_v, N, D, D, "layer_wv");
        nemochonk_vision_rope_qk<<<dim3(num_heads, N), head_dim >> 1, 0, stream>>>(
            d_q, d_k, N, wp, num_heads, head_dim, rope_theta);
        nemochonk_vision_bidir_attn<<<dim3(num_heads, N), ((head_dim + 31) / 32) * 32, 0, stream>>>(
            d_q, d_k, d_v, d_attn, N, num_heads, head_dim);
        gemm(d_attn, l.wo, d_proj, N, D, D, "layer_wo");
        nemochonk_vision_residual_add<<<((size_t)N * D + 255) / 256, 256, 0, stream>>>(
            d_hidden, d_proj, N, D);

        nemochonk_vision_rmsnorm<<<N, 256, 0, stream>>>(
            d_hidden, l.ffn_norm_w, d_norm, N, D, rms_eps);
        gemm(d_norm, l.w1, d_gate, N, inter_size, D, "layer_w1");
        gemm(d_norm, l.w3, d_up, N, inter_size, D, "layer_w3");
        nemochonk_vision_silu_mul<<<((size_t)N * inter_size + 255) / 256, 256, 0, stream>>>(
            d_gate, d_up, d_mlp, (size_t)N * inter_size);
        gemm(d_mlp, l.w2, d_proj, N, D, inter_size, "layer_w2");
        nemochonk_vision_residual_add<<<((size_t)N * D + 255) / 256, 256, 0, stream>>>(
            d_hidden, d_proj, N, D);
    }

    if (has_pre_mm_norm) {
        nemochonk_vision_rmsnorm<<<N, 256, 0, stream>>>(
            d_hidden, pre_mm_norm_w, d_norm, N, D, rms_eps);
    } else {
        CHECK_CUDA_V(cudaMemcpyAsync(d_norm, d_hidden, (size_t)N * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    nemochonk_vision_patch_merge<<<dim3(gh * gw, (D + 255) / 256), 256, 0, stream>>>(
        d_norm, d_merged, gh, gw, D, merge_size);
    gemm(d_merged, merger_w, d_patch_out, M_tok, D, M_D, "merger");
    gemm(d_patch_out, adapter_in_w, d_proj_h, M_tok, text_hidden, D, "adapter_in");
    nemochonk_vision_gelu_tanh<<<((size_t)M_tok * text_hidden + 255) / 256, 256, 0, stream>>>(
        d_proj_h, (size_t)M_tok * text_hidden);
    gemm(d_proj_h, adapter_out_w, d_out_embeds, M_tok, text_hidden, text_hidden, "adapter_out");
    CHECK_CUDA_V(cudaStreamSynchronize(stream));
}

}
