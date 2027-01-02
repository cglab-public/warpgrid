#include "rocm/deepseek_v41_rocm.hpp"
#include "rocm/deepseek_v41_kernels.hpp"
#include "rocm/deepseek_v41_vision.hiph"
#include "rocm/kernels_exl3.hpp"
#include "ds_tp_comm.hpp"
#include "exl3_math.hpp"
#include "safetensors.hpp"
#include "sampling.hpp"
#include "telemetry.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

namespace {

static inline void hip_check(hipError_t e, const char* ctx) {
    if (e != hipSuccess) {
        throw std::runtime_error(std::string("HIP error in ") + ctx + ": " + hipGetErrorString(e));
    }
}

static inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline float fp8_e4m3_to_f32_host(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float v = (exp == 0) ? std::ldexp((float)mant, -9) : std::ldexp(1.0f + (float)mant / 8.0f, exp - 7);
    return sign ? -v : v;
}

static void st_to_f32_host(const std::string& dtype, const uint8_t* raw, float* out, size_t n, float scale = 1.0f) {
    if (dtype == "F32") {
        std::memcpy(out, raw, n * sizeof(float));
    } else if (dtype == "BF16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)p[i] << 16;
            std::memcpy(&out[i], &u, sizeof(float));
        }
    } else if (dtype == "F16") {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < n; ++i) out[i] = exl3_f16_bits_to_f32(p[i]);
    } else if (dtype == "F8_E4M3" || dtype == "F8_E4M3FN") {
        for (size_t i = 0; i < n; ++i) out[i] = fp8_e4m3_to_f32_host(raw[i]) * scale;
    } else {
        throw std::runtime_error("Unsupported safetensors dtype in ROCm DeepSeek loader: " + dtype);
    }
}

struct RocmWeightBuf {
    const uint8_t* ptr = nullptr;
    const uint16_t* exl3_suh = nullptr;
    const uint16_t* exl3_svh = nullptr;
    uint32_t rows = 0u;
    uint32_t cols = 0u;
    uint32_t exl3_bits_x2 = 0u;
    uint32_t groups = 1u;
    uint32_t group_stride_bytes = 0u;
    uint32_t e_start = 0u;
    uint32_t e_count = 0u;
    bool is_exl3 = false;
    bool exl3_n_major = false;
    bool owned = false;

    bool valid() const { return ptr != nullptr && rows > 0u && cols > 0u; }
};

struct RocmLayerWeights {
    RocmWeightBuf hc_attn_fn;
    float* hc_attn_scale = nullptr;
    float* hc_attn_base = nullptr;
    float* attn_norm = nullptr;
    RocmWeightBuf wq_a;
    float* q_norm = nullptr;
    RocmWeightBuf wq_b;
    RocmWeightBuf wkv;
    float* kv_norm = nullptr;
    float* attn_sinks = nullptr;
    RocmWeightBuf wo_a;
    RocmWeightBuf wo_b;

    RocmWeightBuf comp_wkv;
    RocmWeightBuf comp_wgate;
    float* comp_norm = nullptr;

    RocmWeightBuf idx_q_b;
    RocmWeightBuf idx_k;
    RocmWeightBuf idx_proj;
    float* idx_k_norm = nullptr;

    RocmWeightBuf engram_kv;
    float* engram_gate = nullptr;

    RocmWeightBuf hc_ffn_fn;
    float* hc_ffn_scale = nullptr;
    float* hc_ffn_base = nullptr;
    float* ffn_norm = nullptr;

    RocmWeightBuf ffn_gate_dense;
    RocmWeightBuf ffn_up_dense;
    RocmWeightBuf ffn_down_dense;

    RocmWeightBuf router_w;
    float* router_bias = nullptr;
    float* router_bias_vl = nullptr;
    RocmWeightBuf ffn_gate_exps;
    RocmWeightBuf ffn_up_exps;
    RocmWeightBuf ffn_down_exps;
    RocmWeightBuf shexp_gate;
    RocmWeightBuf shexp_up;
    RocmWeightBuf shexp_down;
};

struct RocmSlotCache {
    std::vector<uint16_t*> kv_f16;
    std::vector<uint16_t*> comp_kv_f16;
    std::vector<uint16_t*> comp_ik_f16;
    std::vector<float*> raw_comp_kv;
    std::vector<float*> raw_comp_score;
    std::vector<int32_t*> topk_sel;
    std::vector<int32_t> token_hist;
    float* d_taps = nullptr;
    int last_taps_start_pos = 0;
    int last_taps_len = 0;
    int valid_len = 0;
};

}

struct DeepSeekV41Model::Impl {
    hipStream_t stream = nullptr;
    DsTpNcclComm comm;
    DeepSeekRocmEpPlan ep_plan{};
    std::vector<void*> owned_allocs;

    int max_seq = 32768;
    int kv_ring_cap = 32768;
    int raw_ring_cap = 32768;
    int max_chunk = 512;
    int n_slots = 1;
    int comp_stop_layer = 0;
    bool has_engram = false;
    bool prefill_encoder_only = false;
    int prefill_suffix_origin = 0;
    uint64_t fingerprint = 0ull;
    std::string loaded_path;
    double model_load_s = 0.0;
    std::string gpu_name;
    double vram_total_mib = 0.0;
    bool unified_memory = false;

    RocmWeightBuf tok_embd;
    float* output_norm = nullptr;
    RocmWeightBuf lm_head;
    std::vector<RocmLayerWeights> layers;

    bool has_dspark = false;
    int dspark_n_taps = 0;
    int dspark_swa = 128;
    int dspark_n_experts = 128;
    int dspark_top_k = 3;
    int dspark_block_size = 5;
    int32_t dspark_mask_tok = 128799;
    int dspark_markov_rank = 0;
    RocmWeightBuf dspark_main_proj;
    float* dspark_enc_norm = nullptr;
    float* dspark_output_norm = nullptr;
    RocmWeightBuf dspark_markov_w1;
    RocmWeightBuf dspark_markov_w2;
    std::vector<RocmLayerWeights> dspark_layers;
    std::vector<float*> dspark_kv_rings;
    std::vector<int> dspark_tap_layers;
    float* d_dspark_inp_g = nullptr;
    float* d_dspark_logits_blk = nullptr;
    float* d_dspark_markov_logits = nullptr;
    int32_t* d_dspark_markov_toks = nullptr;

    std::vector<RocmSlotCache> slots;

    struct RocmVisionBlock {
        float* norm1_w = nullptr;
        bool split_qkv = false;
        RocmWeightBuf q_proj;
        RocmWeightBuf k_proj;
        RocmWeightBuf v_proj;
        float* q_bias = nullptr;
        float* k_bias = nullptr;
        float* v_bias = nullptr;
        RocmWeightBuf wqkv;
        float* wqkv_bias = nullptr;
        RocmWeightBuf wo;
        float* wo_bias = nullptr;
        float* norm2_w = nullptr;
        bool split_mlp = false;
        RocmWeightBuf gate_proj;
        RocmWeightBuf up_proj;
        RocmWeightBuf w1;
        RocmWeightBuf w2;
    };
    struct RocmVisionWeights {
        bool loaded = false;
        int num_layers = 0;
        int hidden_size = 1024;
        int num_heads = 16;
        int head_dim = 64;
        int inter_size = 2816;
        int patch_size = 14;
        int downsample_ratio = 3;
        float rope_theta = 10000.0f;
        int text_hidden = 5120;
        RocmWeightBuf patch_embed_w;
        float* patch_embed_b = nullptr;
        std::vector<RocmVisionBlock> blocks;
        float* norm_w = nullptr;
        RocmWeightBuf aligner_w1;
        float* aligner_b1 = nullptr;
        RocmWeightBuf aligner_w2;
        float* aligner_b2 = nullptr;
        float* image_start = nullptr;
        float* image_newline = nullptr;
        float* image_end = nullptr;
    } vision;

    struct SlotVisionState {
        uint16_t* d_embeds_bf16 = nullptr;
        int32_t* d_positions = nullptr;
        std::vector<int32_t> h_positions;
        int n_tokens = 0;
        int cap_tokens = 0;
        void release() {
            if (d_embeds_bf16) { (void)hipFree(d_embeds_bf16); d_embeds_bf16 = nullptr; }
            if (d_positions) { (void)hipFree(d_positions); d_positions = nullptr; }
            h_positions.clear();
            n_tokens = 0;
            cap_tokens = 0;
        }
    };
    std::vector<SlotVisionState> slot_vision;

    struct RocmVisionScratch {
        float* d_patches = nullptr;
        float* d_x = nullptr;
        float* d_norm = nullptr;
        float* d_q = nullptr;
        float* d_k = nullptr;
        float* d_v = nullptr;
        float* d_qkv = nullptr;
        float* d_attn = nullptr;
        float* d_proj = nullptr;
        float* d_gate = nullptr;
        float* d_up = nullptr;
        float* d_w1 = nullptr;
        float* d_act = nullptr;
        float* d_unfold = nullptr;
        float* d_al1 = nullptr;
        float* d_al2 = nullptr;
        float* d_xh = nullptr;
        size_t cap_patches = 0;
        size_t cap_sd = 0;
        size_t cap_qkv = 0;
        size_t cap_si = 0;
        size_t cap_w1 = 0;
        size_t cap_unfold = 0;
        size_t cap_al = 0;
        size_t cap_xh = 0;

        static void ensure_buf(float*& ptr, size_t& cap, size_t need) {
            if (need <= cap) return;
            if (ptr) { (void)hipFree(ptr); ptr = nullptr; cap = 0; }
            hip_check(hipMalloc(&ptr, need * sizeof(float)), "ds_vision_scratch");
            cap = need;
        }

        void ensure(int S, int M_llm, int D, int inter, int text_D, int feat, int unfold_dim,
                    size_t xh_elems, bool need_qkv, bool need_w1) {
            const size_t sd = (size_t)S * (size_t)D;
            const size_t si = (size_t)S * (size_t)inter;
            const size_t al = (size_t)M_llm * (size_t)text_D;
            ensure_buf(d_patches, cap_patches, (size_t)S * (size_t)feat);
            if (sd > cap_sd) {
                cap_sd = 0;
                auto realloc_sd = [&](float*& p) {
                    if (p) { (void)hipFree(p); p = nullptr; }
                    hip_check(hipMalloc(&p, sd * sizeof(float)), "ds_vision_scratch_sd");
                };
                realloc_sd(d_x);
                realloc_sd(d_norm);
                realloc_sd(d_q);
                realloc_sd(d_k);
                realloc_sd(d_v);
                realloc_sd(d_attn);
                realloc_sd(d_proj);
                cap_sd = sd;
            }
            if (si > cap_si) {
                cap_si = 0;
                auto realloc_si = [&](float*& p) {
                    if (p) { (void)hipFree(p); p = nullptr; }
                    hip_check(hipMalloc(&p, si * sizeof(float)), "ds_vision_scratch_si");
                };
                realloc_si(d_gate);
                realloc_si(d_up);
                realloc_si(d_act);
                cap_si = si;
            }
            ensure_buf(d_unfold, cap_unfold, (size_t)M_llm * (size_t)unfold_dim);
            if (al > cap_al) {
                cap_al = 0;
                auto realloc_al = [&](float*& p) {
                    if (p) { (void)hipFree(p); p = nullptr; }
                    hip_check(hipMalloc(&p, al * sizeof(float)), "ds_vision_scratch_al");
                };
                realloc_al(d_al1);
                realloc_al(d_al2);
                cap_al = al;
            }
            ensure_buf(d_xh, cap_xh, xh_elems);
            if (need_qkv) ensure_buf(d_qkv, cap_qkv, (size_t)S * (size_t)(3 * D));
            if (need_w1) ensure_buf(d_w1, cap_w1, (size_t)S * (size_t)(2 * inter));
        }

        void release() {
            auto f = [](float*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
            f(d_patches); f(d_x); f(d_norm); f(d_q); f(d_k); f(d_v); f(d_qkv);
            f(d_attn); f(d_proj); f(d_gate); f(d_up); f(d_w1); f(d_act);
            f(d_unfold); f(d_al1); f(d_al2); f(d_xh);
            cap_patches = cap_sd = cap_qkv = cap_si = cap_w1 = cap_unfold = cap_al = cap_xh = 0;
        }
    };
    RocmVisionScratch vision_scratch;

    void clear_slot_vision_local(int slot_id) {
        if (slot_id >= 0 && (size_t)slot_id < slot_vision.size()) {
            slot_vision[(size_t)slot_id].n_tokens = 0;
            slot_vision[(size_t)slot_id].h_positions.clear();
        }
    }

    void set_slot_vision_local(int slot_id, const int32_t* h_positions, const uint16_t* h_or_d_embeds_bf16,
                               int n_toks, int text_D, bool embeds_on_device) {
        if (slot_id < 0 || (size_t)slot_id >= slot_vision.size()) {
            throw std::runtime_error("prepare_slot_vision: invalid slot_id");
        }
        auto& sv = slot_vision[(size_t)slot_id];
        if (n_toks <= 0) {
            sv.n_tokens = 0;
            sv.h_positions.clear();
            return;
        }
        if (n_toks > sv.cap_tokens) {
            sv.release();
            hip_check(hipMalloc(&sv.d_embeds_bf16, (size_t)n_toks * (size_t)text_D * sizeof(uint16_t)), "slot_vision_embeds");
            hip_check(hipMalloc(&sv.d_positions, (size_t)n_toks * sizeof(int32_t)), "slot_vision_pos");
            sv.cap_tokens = n_toks;
        }
        sv.h_positions.assign(h_positions, h_positions + n_toks);
        hip_check(hipMemcpyAsync(sv.d_positions, h_positions, (size_t)n_toks * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream), "slot_vision_pos_h2d");
        hip_check(hipMemcpyAsync(sv.d_embeds_bf16, h_or_d_embeds_bf16,
                                 (size_t)n_toks * (size_t)text_D * sizeof(uint16_t),
                                 embeds_on_device ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice, stream),
                  "slot_vision_embeds_copy");
        sv.n_tokens = n_toks;
    }

    bool slot_has_vision_in_range(int slot_id, int start_pos, int T) const {
        if (slot_id < 0 || (size_t)slot_id >= slot_vision.size() || T <= 0) return false;
        const auto& sv = slot_vision[(size_t)slot_id];
        if (sv.n_tokens <= 0 || sv.h_positions.empty()) return false;
        const int end_pos = start_pos + T;
        for (int32_t p : sv.h_positions) {
            if (p >= start_pos && p < end_pos) return true;
        }
        return false;
    }

    bool prepare_chunk_image_mask(int slot_id, int start_pos, int T, std::vector<uint8_t>& h_mask) {
        h_mask.clear();
        if (slot_id < 0 || (size_t)slot_id >= slot_vision.size() || T <= 0 || !d_image_mask) return false;
        const auto& sv = slot_vision[(size_t)slot_id];
        if (sv.n_tokens <= 0 || sv.h_positions.empty()) return false;
        h_mask.assign((size_t)T, 0u);
        bool any = false;
        for (int32_t p : sv.h_positions) {
            if (p >= start_pos && p < start_pos + T) {
                h_mask[(size_t)(p - start_pos)] = 1u;
                any = true;
            }
        }
        if (!any) {
            h_mask.clear();
            return false;
        }
        hip_check(hipMemcpyAsync(d_image_mask, h_mask.data(), (size_t)T * sizeof(uint8_t),
                                 hipMemcpyHostToDevice, stream), "chunk_image_mask_h2d");
        return true;
    }

    void scatter_slot_vision(int slot_id, int start_pos, int T, int text_D) {
        if (slot_id < 0 || (size_t)slot_id >= slot_vision.size()) return;
        const auto& sv = slot_vision[(size_t)slot_id];
        if (sv.n_tokens <= 0 || !sv.d_embeds_bf16 || !sv.d_positions) return;
        rocm_ds_vision::ds_vision_scatter_bf16_to_f32_kernel<<<sv.n_tokens, 256, 0, stream>>>(
            d_embed, sv.d_embeds_bf16, sv.d_positions, sv.n_tokens, start_pos, T, text_D);
    }

    void encode_vision_image(const PreprocessedImage& img, uint16_t* d_out_bf16) {
        if (!vision.loaded) throw std::runtime_error("DeepSeek vision encoder not loaded");
        const int n_vit_h = img.vit_grid_h > 0 ? img.vit_grid_h : (img.grid_h * vision.downsample_ratio);
        const int n_vit_w = img.vit_grid_w > 0 ? img.vit_grid_w : (img.grid_w * vision.downsample_ratio);
        const int n_llm_h = img.grid_h;
        const int n_llm_w = img.grid_w;
        const int S = n_vit_h * n_vit_w;
        const int M_llm = n_llm_h * n_llm_w;
        const int D = vision.hidden_size;
        const int inter = vision.inter_size;
        const int text_D = vision.text_hidden;
        const int r = vision.downsample_ratio;
        const int feat = 3 * vision.patch_size * vision.patch_size;
        const int unfold_dim = D * r * r;
        const size_t xh_elems = std::max<size_t>({
            (size_t)S * (size_t)D,
            (size_t)S * (size_t)inter,
            (size_t)M_llm * (size_t)unfold_dim,
            (size_t)M_llm * (size_t)text_D
        });

        bool need_qkv = false, need_w1 = false;
        for (const auto& blk : vision.blocks) {
            if (!blk.split_qkv) need_qkv = true;
            if (!blk.split_mlp) need_w1 = true;
        }
        vision_scratch.ensure(S, M_llm, D, inter, text_D, feat, unfold_dim, xh_elems, need_qkv, need_w1);
        auto& vs = vision_scratch;

        auto vis_linear = [&](const RocmWeightBuf& w, const float* x, float* y, uint32_t M) {
            if (!w.valid() || M == 0u) return;
            if (w.is_exl3) {
                rocm_exl3::launch_exl3_gemv(x, w.ptr, w.exl3_suh, w.exl3_svh, vs.d_xh, y,
                                            M, w.rows, w.cols, w.exl3_bits_x2, stream, w.exl3_n_major);
            } else {
                rocm_ds41::launch_bf16_linear_f32(x, reinterpret_cast<const uint16_t*>(w.ptr), y,
                                                  M, w.rows, w.cols, stream);
            }
        };
        auto add_bias = [&](float* x, const float* b, int M, int N) {
            if (!b) return;
            int64_t total = (int64_t)M * N;
            int blocks = (int)((total + 255) / 256);
            rocm_ds_vision::ds_vision_add_bias_kernel<<<blocks, 256, 0, stream>>>(x, b, M, N);
        };

        hip_check(hipMemcpyAsync(vs.d_patches, img.patches_f32.data(),
                                 (size_t)S * (size_t)feat * sizeof(float),
                                 hipMemcpyHostToDevice, stream), "ds_vision_patches_h2d");
        vis_linear(vision.patch_embed_w, vs.d_patches, vs.d_x, (uint32_t)S);
        add_bias(vs.d_x, vision.patch_embed_b, S, D);

        const int sd_blocks = (int)(((int64_t)S * D + 255) / 256);
        const int si_blocks = (int)(((int64_t)S * inter + 255) / 256);
        for (int i = 0; i < vision.num_layers; ++i) {
            const auto& blk = vision.blocks[(size_t)i];
            rocm_ds_vision::ds_vision_rmsnorm_kernel<<<S, 256, 0, stream>>>(
                vs.d_x, blk.norm1_w, vs.d_norm, S, D, 1e-6f);
            if (blk.split_qkv) {
                vis_linear(blk.q_proj, vs.d_norm, vs.d_q, (uint32_t)S);
                vis_linear(blk.k_proj, vs.d_norm, vs.d_k, (uint32_t)S);
                vis_linear(blk.v_proj, vs.d_norm, vs.d_v, (uint32_t)S);
                add_bias(vs.d_q, blk.q_bias, S, D);
                add_bias(vs.d_k, blk.k_bias, S, D);
                add_bias(vs.d_v, blk.v_bias, S, D);
            } else {
                vis_linear(blk.wqkv, vs.d_norm, vs.d_qkv, (uint32_t)S);
                rocm_ds_vision::ds_vision_split_qkv_add_bias_kernel<<<sd_blocks, 256, 0, stream>>>(
                    vs.d_qkv, blk.wqkv_bias, vs.d_q, vs.d_k, vs.d_v, S, D);
            }
            rocm_ds_vision::ds_vision_2d_rope_kernel<<<dim3(vision.num_heads, S), vision.head_dim >> 1, 0, stream>>>(
                vs.d_q, vs.d_k, n_vit_h, n_vit_w, vision.num_heads, vision.head_dim, vision.rope_theta);
            rocm_ds_vision::launch_ds_vision_bidir_attn(
                vs.d_q, vs.d_k, vs.d_v, vs.d_attn, S, vision.num_heads, vision.head_dim, stream);
            vis_linear(blk.wo, vs.d_attn, vs.d_proj, (uint32_t)S);
            rocm_ds_vision::ds_vision_add_bias_residual_kernel<<<sd_blocks, 256, 0, stream>>>(
                vs.d_x, vs.d_proj, blk.wo_bias, S, D);

            rocm_ds_vision::ds_vision_rmsnorm_kernel<<<S, 256, 0, stream>>>(
                vs.d_x, blk.norm2_w, vs.d_norm, S, D, 1e-6f);
            if (blk.split_mlp) {
                vis_linear(blk.gate_proj, vs.d_norm, vs.d_gate, (uint32_t)S);
                vis_linear(blk.up_proj, vs.d_norm, vs.d_up, (uint32_t)S);
                rocm_ds_vision::ds_vision_swiglu_kernel<<<si_blocks, 256, 0, stream>>>(
                    vs.d_gate, vs.d_up, vs.d_act, (int64_t)S * inter);
            } else {
                vis_linear(blk.w1, vs.d_norm, vs.d_w1, (uint32_t)S);
                rocm_ds_vision::ds_vision_fused_swiglu_kernel<<<si_blocks, 256, 0, stream>>>(
                    vs.d_w1, vs.d_act, S, inter);
            }
            vis_linear(blk.w2, vs.d_act, vs.d_proj, (uint32_t)S);
            rocm_ds_vision::ds_vision_add_bias_residual_kernel<<<sd_blocks, 256, 0, stream>>>(
                vs.d_x, vs.d_proj, nullptr, S, D);
        }

        rocm_ds_vision::ds_vision_rmsnorm_kernel<<<S, 256, 0, stream>>>(
            vs.d_x, vision.norm_w, vs.d_norm, S, D, 1e-6f);
        rocm_ds_vision::ds_vision_aligner_unfold_kernel<<<M_llm, 256, 0, stream>>>(
            vs.d_norm, vs.d_unfold, n_vit_h, n_vit_w, n_llm_h, n_llm_w, r, D);
        vis_linear(vision.aligner_w1, vs.d_unfold, vs.d_al1, (uint32_t)M_llm);
        int al_blocks = (int)(((int64_t)M_llm * text_D + 255) / 256);
        rocm_ds_vision::ds_vision_bias_gelu_kernel<<<al_blocks, 256, 0, stream>>>(
            vs.d_al1, vision.aligner_b1, M_llm, text_D);
        vis_linear(vision.aligner_w2, vs.d_al1, vs.d_al2, (uint32_t)M_llm);
        add_bias(vs.d_al2, vision.aligner_b2, M_llm, text_D);

        int span_rows = deepseek_num_image_tokens(n_llm_h, n_llm_w);
        rocm_ds_vision::ds_vision_assemble_span_bf16_kernel<<<span_rows, 256, 0, stream>>>(
            vs.d_al2, vision.image_start, vision.image_newline, vision.image_end,
            d_out_bf16, n_llm_h, n_llm_w, text_D);
    }

    void load_vision(const ShardedSafetensors& st, const DeepSeekConfig& cfg, bool disable_vision,
                     int tp_size, int tp_rank) {
        if (!cfg.has_vision || disable_vision || (tp_size > 1 && tp_rank != 0)) return;
        if (!st.has("vision.patch_embed.proj.weight") || !st.has("vision.norm.weight")) return;
        auto& vis = vision;
        vis.num_layers = cfg.vision_num_hidden_layers;
        vis.hidden_size = cfg.vision_hidden_size;
        vis.num_heads = cfg.vision_num_attention_heads;
        vis.head_dim = vis.hidden_size / std::max(1, vis.num_heads);
        vis.inter_size = cfg.vision_intermediate_size;
        vis.patch_size = cfg.vision_patch_size;
        vis.downsample_ratio = cfg.vision_downsample_ratio;
        vis.rope_theta = cfg.vision_rope_theta;
        vis.text_hidden = cfg.hidden_size;

        auto ld_opt_f32 = [&](const std::string& name) -> float* {
            return st.has(name) ? load_st_f32(st, name) : nullptr;
        };
        auto ld_lin = [&](const std::string& prefix) -> RocmWeightBuf {
            return load_st_exl3_or_dense(st, prefix);
        };

        vis.patch_embed_w = load_st_dense(st, "vision.patch_embed.proj.weight");
        vis.patch_embed_b = ld_opt_f32("vision.patch_embed.proj.bias");
        vis.blocks.resize((size_t)vis.num_layers);
        for (int i = 0; i < vis.num_layers; ++i) {
            std::string p = "vision.blocks." + std::to_string(i) + ".";
            auto& b = vis.blocks[(size_t)i];
            b.norm1_w = load_st_f32(st, p + "norm1.weight");
            bool has_split_qkv = (st.has(p + "attn.q_proj.trellis") || st.has(p + "attn.q_proj.weight")) &&
                                 (st.has(p + "attn.k_proj.trellis") || st.has(p + "attn.k_proj.weight")) &&
                                 (st.has(p + "attn.v_proj.trellis") || st.has(p + "attn.v_proj.weight"));
            if (has_split_qkv) {
                b.split_qkv = true;
                b.q_proj = ld_lin(p + "attn.q_proj");
                b.k_proj = ld_lin(p + "attn.k_proj");
                b.v_proj = ld_lin(p + "attn.v_proj");
                b.q_bias = ld_opt_f32(p + "attn.q_proj.bias");
                b.k_bias = ld_opt_f32(p + "attn.k_proj.bias");
                b.v_bias = ld_opt_f32(p + "attn.v_proj.bias");
            } else {
                b.split_qkv = false;
                b.wqkv = ld_lin(p + "attn.wqkv");
                b.wqkv_bias = ld_opt_f32(p + "attn.wqkv.bias");
            }
            b.wo = ld_lin(p + "attn.wo");
            b.wo_bias = ld_opt_f32(p + "attn.wo.bias");
            b.norm2_w = load_st_f32(st, p + "norm2.weight");
            bool has_split_mlp = (st.has(p + "mlp.gate_proj.trellis") || st.has(p + "mlp.gate_proj.weight")) &&
                                 (st.has(p + "mlp.up_proj.trellis") || st.has(p + "mlp.up_proj.weight"));
            if (has_split_mlp) {
                b.split_mlp = true;
                b.gate_proj = ld_lin(p + "mlp.gate_proj");
                b.up_proj = ld_lin(p + "mlp.up_proj");
            } else {
                b.split_mlp = false;
                b.w1 = ld_lin(p + "mlp.w1");
            }
            b.w2 = ld_lin(p + "mlp.w2");
        }
        vis.norm_w = load_st_f32(st, "vision.norm.weight");
        vis.aligner_w1 = ld_lin("aligner.w1");
        vis.aligner_b1 = ld_opt_f32("aligner.w1.bias");
        vis.aligner_w2 = ld_lin("aligner.w2");
        vis.aligner_b2 = ld_opt_f32("aligner.w2.bias");
        vis.image_start = load_st_f32(st, "image_start");
        vis.image_newline = load_st_f32(st, "image_newline");
        vis.image_end = load_st_f32(st, "image_end");
        vis.loaded = true;
        fprintf(stderr, "[warpgrid] Loaded DeepSeek-V4.1 Vision ROCm (%d layers, d=%d, %d heads, patch=%d, ds=%d, %s)\n",
                vis.num_layers, vis.hidden_size, vis.num_heads, vis.patch_size, vis.downsample_ratio,
                (!vis.blocks.empty() && vis.blocks[0].wo.is_exl3) ? "EXL3" : "dense");
    }

    int32_t* d_tokens = nullptr;
    int32_t* d_pos = nullptr;
    uint8_t* d_image_mask = nullptr;
    int32_t* d_batch_slots = nullptr;
    int32_t* d_batch_pos = nullptr;
    int32_t* d_batch_tap_rows = nullptr;
    std::vector<uint16_t**> d_kv_ptrs;
    std::vector<uint16_t**> d_comp_kv_ptrs;
    std::vector<uint16_t**> d_comp_ik_ptrs;
    std::vector<float**> d_raw_comp_kv_ptrs;
    std::vector<float**> d_raw_comp_score_ptrs;
    std::vector<int32_t*> d_batch_topk_sel;
    float** d_taps_ptrs = nullptr;
    std::unordered_map<int, hipGraphExec_t> decode_graphs;
    ExpertPoolClient* expert_pool = nullptr;
    int expert_pool_deadline_ms = kExpertPoolDefaultDeadlineMs;
    std::mutex expert_pool_eval_mu;
    std::vector<float> h_pool_f32;
    std::vector<uint16_t> h_pool_act_in;
    std::vector<int32_t> h_pool_ids;
    std::vector<float> h_pool_wts;
    std::vector<uint16_t> h_pool_out;

    static inline uint16_t ds_f32_to_bf16(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        uint32_t lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        return static_cast<uint16_t>(bits >> 16);
    }

    static inline float ds_bf16_to_f32(uint16_t h) {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float v = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    std::unordered_map<int, int> decode_graph_warmup;
    std::unordered_map<int, hipGraphExec_t> batch_graphs;
    std::unordered_map<int, int> batch_graph_warmup;
    std::unordered_map<int, hipGraphExec_t> dspark_graphs;
    std::unordered_map<int, int> dspark_graph_warmup;
    std::unordered_map<int, hipGraphExec_t> dspark_batch_graphs;
    std::unordered_map<int, int> dspark_batch_graph_warmup;
    int32_t* d_dspark_batch_slots = nullptr;
    int32_t* d_dspark_batch_anchor_pos = nullptr;
    int dspark_batch_cap = 0;
    uint64_t decode_graph_exl3_gen = 0ull;
    uint64_t decode_graph_ds41_gen = 0ull;
    float* d_embed = nullptr;
    uint16_t* d_streams = nullptr;
    uint16_t* d_streams_alt = nullptr;
    float* d_inv_rms = nullptr;
    float* d_hc_raw = nullptr;
    float* d_hc_pre_attn = nullptr;
    float* d_hc_pre_ffn = nullptr;
    float* d_hc_post = nullptr;
    float* d_hc_comb = nullptr;
    float* d_hidden = nullptr;
    float* d_norm = nullptr;
    float* d_qa = nullptr;
    float* d_q = nullptr;
    float* d_kv = nullptr;
    float* d_comp_tmp_kv = nullptr;
    float* d_comp_tmp_score = nullptr;
    float* d_idx_k_tmp = nullptr;
    float* d_attn_out = nullptr;
    float* d_wo_mid = nullptr;
    float* d_sub = nullptr;
    float* d_xh = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_w = nullptr;
    float* d_moe_act = nullptr;
    float* d_moe_gtmp = nullptr;
    float* d_moe_utmp = nullptr;
    float* d_shexp_g = nullptr;
    float* d_shexp_u = nullptr;
    float* d_shexp_act = nullptr;
    float* d_shexp_out = nullptr;
    float* d_engram_in = nullptr;
    float* d_engram_kv = nullptr;
    float* d_idx_q = nullptr;
    float* d_idx_w = nullptr;
    float* d_idx_scores = nullptr;
    float* d_logits = nullptr;
    int32_t* d_argmax = nullptr;
    float* d_taps = nullptr;

    uint64_t cold_moe_hits = 0ull;
    uint64_t cold_moe_misses = 0ull;
    double prof_total_ms = 0.0;
    double prof_hc_ms = 0.0;
    double prof_attn_proj_ms = 0.0;
    double prof_attn_core_ms = 0.0;
    double prof_moe_ms = 0.0;
    double prof_shexp_ms = 0.0;
    double prof_lm_head_ms = 0.0;
    uint64_t prof_calls = 0ull;

    template <typename T>
    T* alloc_dev(size_t count) {
        if (count == 0) return nullptr;
        T* p = nullptr;
        hip_check(hipMalloc(&p, count * sizeof(T)), "alloc_dev");
        owned_allocs.push_back(p);
        return p;
    }

    ~Impl() {
        for (auto& kv : decode_graphs) {
            if (kv.second) (void)hipGraphExecDestroy(kv.second);
        }
        decode_graphs.clear();
        for (auto& kv : batch_graphs) {
            if (kv.second) (void)hipGraphExecDestroy(kv.second);
        }
        batch_graphs.clear();
        for (auto& kv : dspark_graphs) {
            if (kv.second) (void)hipGraphExecDestroy(kv.second);
        }
        dspark_graphs.clear();
        for (auto& kv : dspark_batch_graphs) {
            if (kv.second) (void)hipGraphExecDestroy(kv.second);
        }
        dspark_batch_graphs.clear();
        vision_scratch.release();
        for (auto& sv : slot_vision) sv.release();
        slot_vision.clear();
        rocm_exl3::release_exl3_rocm_scratch();
        rocm_ds41::release_ds41_rocm_scratch();
        for (void* p : owned_allocs) {
            if (p) (void)hipFree(p);
        }
        owned_allocs.clear();
        if (stream) {
            (void)hipStreamDestroy(stream);
            stream = nullptr;
        }
        comm.shutdown();
    }

    float* load_st_f32(const ShardedSafetensors& st, const std::string& name) {
        const auto& m = st.info(name);
        size_t n = 1;
        for (int64_t d : m.shape) n *= (size_t)d;
        std::vector<uint8_t> raw(m.nbytes);
        st.read_into(name, raw.data(), raw.size());
        float scale = 1.0f;
        if (deepseek_v41_should_apply_fp8_scale(m.dtype, st.has(name + ".scale"))) {
            const auto& sm = st.info(name + ".scale");
            std::vector<uint8_t> sraw(sm.nbytes);
            st.read_into(name + ".scale", sraw.data(), sraw.size());
            st_to_f32_host(sm.dtype, sraw.data(), &scale, 1);
        }
        std::vector<float> tmp(n);
        st_to_f32_host(m.dtype, raw.data(), tmp.data(), n, scale);
        float* d = alloc_dev<float>(n);
        if (n > 0) hip_check(hipMemcpy(d, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice), "load_st_f32");
        return d;
    }

    float* load_st_engram_gate(const ShardedSafetensors& st, const std::string& k_name, const std::string& q_name) {
        const auto& mk = st.info(k_name);
        const auto& mq = st.info(q_name);
        size_t n = 1;
        for (int64_t d : mk.shape) n *= (size_t)d;
        std::vector<uint8_t> rk(mk.nbytes), rq(mq.nbytes);
        st.read_into(k_name, rk.data(), rk.size());
        st.read_into(q_name, rq.data(), rq.size());
        std::vector<float> fk(n), fq(n), prod(n);
        st_to_f32_host(mk.dtype, rk.data(), fk.data(), n);
        st_to_f32_host(mq.dtype, rq.data(), fq.data(), n);
        for (size_t i = 0; i < n; ++i) prod[i] = fk[i] * fq[i];
        float* d = alloc_dev<float>(n);
        if (n > 0) hip_check(hipMemcpy(d, prod.data(), n * sizeof(float), hipMemcpyHostToDevice), "load_st_engram_gate");
        return d;
    }

    RocmWeightBuf load_st_dense(const ShardedSafetensors& st, const std::string& name) {
        const auto& m = st.info(name);
        uint32_t rows = 0u;
        uint32_t cols = 0u;
        if (m.shape.size() == 2) {
            rows = (uint32_t)m.shape[0];
            cols = (uint32_t)m.shape[1];
        } else if (m.shape.size() == 4) {
            rows = (uint32_t)m.shape[0];
            cols = (uint32_t)(m.shape[1] * m.shape[2] * m.shape[3]);
        } else {
            throw std::runtime_error("Expected 2D or 4D dense tensor: " + name);
        }
        size_t total = (size_t)rows * cols;
        std::vector<uint16_t> bf(total);
        if (m.dtype == "BF16") {
            st.read_into(name, bf.data(), total * sizeof(uint16_t));
        } else {
            std::vector<uint8_t> raw(m.nbytes);
            st.read_into(name, raw.data(), raw.size());
            float scale = 1.0f;
            if (deepseek_v41_should_apply_fp8_scale(m.dtype, st.has(name + ".scale"))) {
                const auto& sm = st.info(name + ".scale");
                std::vector<uint8_t> sraw(sm.nbytes);
                st.read_into(name + ".scale", sraw.data(), sraw.size());
                st_to_f32_host(sm.dtype, sraw.data(), &scale, 1);
            }
            std::vector<float> f32(total);
            st_to_f32_host(m.dtype, raw.data(), f32.data(), total, scale);
            for (size_t i = 0; i < total; ++i) bf[i] = f32_to_bf16_host(f32[i]);
        }
        uint16_t* d = alloc_dev<uint16_t>(total);
        if (total > 0) hip_check(hipMemcpy(d, bf.data(), total * sizeof(uint16_t), hipMemcpyHostToDevice), "load_st_dense");
        RocmWeightBuf wb;
        wb.ptr = reinterpret_cast<const uint8_t*>(d);
        wb.rows = rows;
        wb.cols = cols;
        wb.is_exl3 = false;
        wb.owned = true;
        return wb;
    }

    RocmWeightBuf load_st_exl3(const ShardedSafetensors& st, const std::string& prefix) {
        const auto& mt = st.info(prefix + ".trellis");
        if (mt.shape.size() != 3) throw std::runtime_error("Expected 3D EXL3 trellis: " + prefix);
        uint32_t K = (uint32_t)(mt.shape[0] * 16);
        uint32_t N = (uint32_t)(mt.shape[1] * 16);
        uint32_t bits_x2 = exl3_bits_x2_from_trellis_shape(mt.shape[2]);
        if (bits_x2 == 0u) {
            throw std::runtime_error("Unsupported EXL3 trellis shape[2]=" + std::to_string(mt.shape[2]) + " in " + prefix);
        }
        size_t t_bytes = exl3_trellis_bytes(K, N, bits_x2);
        std::vector<uint8_t> h_t(t_bytes);
        std::vector<uint16_t> h_suh(K), h_svh(N);
        st.read_into(prefix + ".trellis", h_t.data(), h_t.size());
        st.read_into(prefix + ".suh", h_suh.data(), h_suh.size() * sizeof(uint16_t));
        st.read_into(prefix + ".svh", h_svh.data(), h_svh.size() * sizeof(uint16_t));

        bool use_n_major = ((N & 127u) == 0u);
        if (use_n_major) {
            exl3_repack_trellis_n_major(h_t, K / 16u, N / 16u, bits_x2);
        }

        uint8_t* d_t = alloc_dev<uint8_t>(t_bytes);
        uint16_t* d_suh = alloc_dev<uint16_t>(K);
        uint16_t* d_svh = alloc_dev<uint16_t>(N);
        hip_check(hipMemcpy(d_t, h_t.data(), t_bytes, hipMemcpyHostToDevice), "exl3_t");
        hip_check(hipMemcpy(d_suh, h_suh.data(), (size_t)K * sizeof(uint16_t), hipMemcpyHostToDevice), "exl3_suh");
        hip_check(hipMemcpy(d_svh, h_svh.data(), (size_t)N * sizeof(uint16_t), hipMemcpyHostToDevice), "exl3_svh");

        RocmWeightBuf wb;
        wb.ptr = d_t;
        wb.exl3_suh = d_suh;
        wb.exl3_svh = d_svh;
        wb.rows = N;
        wb.cols = K;
        wb.exl3_bits_x2 = bits_x2;
        wb.is_exl3 = true;
        wb.exl3_n_major = use_n_major;
        wb.owned = true;
        return wb;
    }

    RocmWeightBuf load_st_exl3_or_dense(const ShardedSafetensors& st, const std::string& prefix) {
        if (st.has(prefix + ".trellis")) return load_st_exl3(st, prefix);
        if (st.has(prefix + ".weight")) return load_st_dense(st, prefix + ".weight");
        return {};
    }

    RocmWeightBuf load_st_exl3_groups(const ShardedSafetensors& st, const std::string& prefix,
                                      const std::string& suffix, uint32_t total_groups,
                                      uint32_t g_start, uint32_t g_count) {
        std::string p0 = prefix + std::to_string(g_start) + suffix;
        const auto& mt0 = st.info(p0 + ".trellis");
        uint32_t K = (uint32_t)(mt0.shape[0] * 16);
        uint32_t N = (uint32_t)(mt0.shape[1] * 16);
        uint32_t bits_x2 = exl3_bits_x2_from_trellis_shape(mt0.shape[2]);
        if (bits_x2 == 0u) throw std::runtime_error("Unsupported grouped EXL3 bits_x2 in " + p0);
        size_t one_t = exl3_trellis_bytes(K, N, bits_x2);

        bool use_n_major = ((N & 127u) == 0u);
        uint8_t* d_t = alloc_dev<uint8_t>(one_t * g_count);
        struct TempDevBuf {
            uint8_t* p = nullptr;
            ~TempDevBuf() { if (p) (void)hipFree(p); }
        } d_tmp;
        if (use_n_major) {
            hip_check(hipMalloc(&d_tmp.p, one_t), "exl3_gt_tmp");
        }
        uint16_t* d_suh = alloc_dev<uint16_t>((size_t)g_count * K);
        uint16_t* d_svh = alloc_dev<uint16_t>((size_t)g_count * N);
        std::vector<uint8_t> h_t(one_t);
        std::vector<uint16_t> h_suh_all((size_t)g_count * K);
        std::vector<uint16_t> h_svh_all((size_t)g_count * N);
        for (uint32_t i = 0; i < g_count; ++i) {
            uint32_t g = g_start + i;
            if (g >= total_groups) break;
            std::string pg = prefix + std::to_string(g) + suffix;
            st.read_into(pg + ".trellis", h_t.data(), one_t);
            st.read_into(pg + ".suh", h_suh_all.data() + (size_t)i * K, (size_t)K * sizeof(uint16_t));
            st.read_into(pg + ".svh", h_svh_all.data() + (size_t)i * N, (size_t)N * sizeof(uint16_t));
            if (use_n_major) {
                hip_check(hipMemcpyAsync(d_tmp.p, h_t.data(), one_t, hipMemcpyHostToDevice, stream), "exl3_gt");
                rocm_exl3::launch_exl3_repack_n_major(d_tmp.p, d_t + (size_t)i * one_t, K, N, bits_x2, stream);
                hip_check(hipStreamSynchronize(stream), "exl3_gt_repack_step");
            } else {
                hip_check(hipMemcpyAsync(d_t + (size_t)i * one_t, h_t.data(), one_t, hipMemcpyHostToDevice, stream), "exl3_gt");
                hip_check(hipStreamSynchronize(stream), "exl3_gt_copy_step");
            }
        }
        hip_check(hipMemcpyAsync(d_suh, h_suh_all.data(), h_suh_all.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream), "exl3_gsu");
        hip_check(hipMemcpyAsync(d_svh, h_svh_all.data(), h_svh_all.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream), "exl3_gsv");
        hip_check(hipStreamSynchronize(stream), "exl3_gt_repack_sync");
        RocmWeightBuf wb;
        wb.ptr = d_t;
        wb.exl3_suh = d_suh;
        wb.exl3_svh = d_svh;
        wb.rows = N;
        wb.cols = K;
        wb.exl3_bits_x2 = bits_x2;
        wb.groups = g_count;
        wb.group_stride_bytes = (uint32_t)one_t;
        wb.e_start = g_start;
        wb.e_count = g_count;
        wb.is_exl3 = true;
        wb.exl3_n_major = use_n_major;
        wb.owned = true;
        return wb;
    }

    void run_linear(const RocmWeightBuf& w, const float* x, float* y, uint32_t M) {
        if (!w.valid() || M == 0u) return;
        if (w.is_exl3) {
            rocm_exl3::launch_exl3_gemv(x, w.ptr, w.exl3_suh, w.exl3_svh, d_xh, y,
                                        M, w.rows, w.cols, w.exl3_bits_x2, stream, w.exl3_n_major);
        } else {
            rocm_ds41::launch_bf16_linear_f32(x, reinterpret_cast<const uint16_t*>(w.ptr), y,
                                              M, w.rows, w.cols, stream);
        }
    }

    void update_layer_compressor(const DeepSeekConfig& cfg, RocmSlotCache& sc,
                                 const RocmLayerWeights& lw, int l, int T, int start_pos,
                                 int ratio, float freq_base) {
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t n_rot = (uint32_t)cfg.n_rot;
        const uint32_t n_nope = HD - n_rot;
        run_linear(lw.comp_wkv, d_norm, d_comp_tmp_kv, (uint32_t)T);
        rocm_ds41::launch_copy_to_ring_f32(d_comp_tmp_kv, sc.raw_comp_kv[(size_t)l],
                                           (uint32_t)T, (uint32_t)start_pos, HD, (uint32_t)raw_ring_cap, stream);
        if (ratio > 1 && lw.comp_wgate.valid() && sc.raw_comp_score[(size_t)l]) {
            run_linear(lw.comp_wgate, d_norm, d_comp_tmp_score, (uint32_t)T);
            rocm_ds41::launch_copy_to_ring_f32(d_comp_tmp_score, sc.raw_comp_score[(size_t)l],
                                               (uint32_t)T, (uint32_t)start_pos, HD, (uint32_t)raw_ring_cap, stream);
        }
        uint32_t total_comp = (uint32_t)((start_pos + T) / ratio);
        uint32_t first_blk = (uint32_t)(start_pos / ratio);
        if (total_comp > first_blk) {
            uint32_t n_new = total_comp - first_blk;
            rocm_ds41::launch_comp_group_reduce(
                sc.raw_comp_kv[(size_t)l],
                (ratio > 1) ? sc.raw_comp_score[(size_t)l] : nullptr,
                lw.comp_norm,
                sc.comp_kv_f16[(size_t)l],
                n_new, first_blk, (uint32_t)ratio, HD, cfg.rms_norm_eps, stream,
                first_blk * (uint32_t)ratio, (uint32_t)raw_ring_cap);
            rocm_ds41::launch_f16_to_f32(
                sc.comp_kv_f16[(size_t)l] + (size_t)first_blk * HD, d_comp_tmp_kv, (size_t)n_new * HD, stream);
            if (lw.idx_k.valid() && sc.comp_ik_f16[(size_t)l]) {
                run_linear(lw.idx_k, d_comp_tmp_kv, d_idx_k_tmp, n_new);
                if (lw.idx_k_norm) {
                    rocm_ds41::launch_rmsnorm(d_idx_k_tmp, lw.idx_k_norm, d_idx_k_tmp, n_new,
                                              (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, stream);
                }
                if (n_rot >= 2u) {
                    uint32_t ik_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                    rocm_ds41::launch_rope_partial(d_idx_k_tmp, n_new, first_blk * (uint32_t)ratio, (uint32_t)ratio,
                                                   1u, (uint32_t)cfg.index_head_dim, ik_nope, n_rot, 0u, freq_base, stream);
                }
                rocm_ds41::launch_kv_write_f16(d_idx_k_tmp, sc.comp_ik_f16[(size_t)l], n_new,
                                               first_blk, (uint32_t)cfg.index_head_dim, stream);
            }
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial(d_comp_tmp_kv, n_new, first_blk * (uint32_t)ratio, (uint32_t)ratio,
                                               1u, HD, n_nope, n_rot, 0u, freq_base, stream);
                rocm_ds41::launch_kv_write_f16(d_comp_tmp_kv, sc.comp_kv_f16[(size_t)l], n_new,
                                               first_blk, HD, stream);
            }
        }
    }

    void run_forward_rows(const DeepSeekConfig& cfg, EngramTable& engram,
                          const int32_t* h_tokens, int T, int start_pos, int slot_id,
                          float router_top_p, int router_min_k, bool compute_logits,
                          bool encoder_only, int suffix_origin, bool do_profile = false) {
        if (T <= 0) return;
        auto t0 = std::chrono::steady_clock::now();
        auto pmark = [&](double& acc, std::chrono::steady_clock::time_point& tp) {
            if (!do_profile) return;
            (void)hipStreamSynchronize(stream);
            auto now = std::chrono::steady_clock::now();
            acc += std::chrono::duration<double, std::milli>(now - tp).count();
            tp = now;
        };
        auto tp = t0;
        auto& sc = slots[(size_t)slot_id];
        if ((int)sc.token_hist.size() < start_pos + T) sc.token_hist.resize((size_t)(start_pos + T), 0);
        for (int i = 0; i < T; ++i) sc.token_hist[(size_t)(start_pos + i)] = h_tokens[i];
        sc.valid_len = std::max(sc.valid_len, start_pos + T);

        hip_check(hipMemcpyAsync(d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, stream), "tok_h2d");
        std::vector<uint8_t> h_img_mask;
        const bool chunk_has_img = prepare_chunk_image_mask(slot_id, start_pos, T, h_img_mask);
        rocm_ds41::launch_embed_lookup_bf16(reinterpret_cast<const uint16_t*>(tok_embd.ptr), d_tokens, d_embed,
                                            (uint32_t)T, (uint32_t)cfg.hidden_size, (uint32_t)cfg.vocab_size, stream);
        scatter_slot_vision(slot_id, start_pos, T, cfg.hidden_size);
        rocm_ds41::launch_mhc_expand_bf16(d_embed, d_streams, (uint32_t)T, (uint32_t)cfg.hidden_size, (uint32_t)cfg.hc_mult, stream);

        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t hc = (uint32_t)cfg.hc_mult;
        const uint32_t H = (uint32_t)cfg.num_attention_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t n_rot = (uint32_t)cfg.n_rot;
        const uint32_t n_nope = HD - n_rot;
        const float attn_scale = 1.0f / std::sqrt((float)HD);
        uint32_t tap_cursor = 0u;
        if (has_dspark && sc.d_taps) {
            sc.last_taps_start_pos = start_pos;
            sc.last_taps_len = T;
        }

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[(size_t)l];

            int e_idx = cfg.engram_index(l);
            if (has_engram && e_idx >= 0 && lw.engram_kv.valid() && lw.engram_gate) {
                int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
                std::vector<int32_t> row_ids((size_t)T * (size_t)cfg.ple_n_heads, 0);
                for (int t = 0; t < T; ++t) {
                    cfg.engram_hash_token(e_idx, sc.token_hist, start_pos + t,
                                          row_ids.data() + (size_t)t * (size_t)cfg.ple_n_heads);
                }
                std::vector<uint64_t> row_ids_u64(row_ids.size());
                for (size_t i = 0; i < row_ids.size(); ++i) row_ids_u64[i] = (uint64_t)std::max(0, row_ids[i]);
                std::vector<float> h_ple((size_t)T * (size_t)ple_dim, 0.0f);
                engram.lookup_layer_rows_parallel(l, row_ids_u64.data(), row_ids_u64.size(),
                                                  h_ple.data(), (size_t)cfg.ple_head_dim);
                if (chunk_has_img) {
                    for (int t = 0; t < T; ++t) {
                        if (h_img_mask[(size_t)t]) {
                            std::memset(h_ple.data() + (size_t)t * (size_t)ple_dim, 0, (size_t)ple_dim * sizeof(float));
                        }
                    }
                }
                hip_check(hipMemcpyAsync(d_engram_in, h_ple.data(), h_ple.size() * sizeof(float), hipMemcpyHostToDevice, stream), "engram_h2d");
                run_linear(lw.engram_kv, d_engram_in, d_engram_kv, (uint32_t)T);
                rocm_ds41::launch_engram_apply_bf16(d_streams, d_engram_kv, lw.engram_gate,
                                                    (uint32_t)T, D, hc, cfg.rms_norm_eps, stream);
            }

            if (encoder_only && comp_stop_layer > 0 && l == comp_stop_layer) {
                int ratio_c = cfg.compress_ratio_for(l);
                if (ratio_c > 0 && l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] == l && lw.comp_wkv.valid()) {
                    rocm_ds41::launch_hc_pre_bf16(d_streams, d_hc_pre_ffn, d_hidden, (uint32_t)T, D, hc, stream);
                    rocm_ds41::launch_rmsnorm(d_hidden, lw.attn_norm, d_norm, (uint32_t)T, D, cfg.rms_norm_eps, stream);
            pmark(prof_hc_ms, tp);
                    update_layer_compressor(cfg, sc, lw, l, T, start_pos, ratio_c, cfg.compress_rope_freq_base);
                }
                break;
            }

            if (has_dspark && sc.d_taps && tap_cursor < (uint32_t)dspark_tap_layers.size() && dspark_tap_layers[tap_cursor] == l) {
                rocm_ds41::launch_hc_mean_to_tap_bf16(d_streams, sc.d_taps, (uint32_t)T, D, hc,
                                                      (uint32_t)dspark_n_taps, tap_cursor, stream);
                ++tap_cursor;
            }

            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                d_streams, reinterpret_cast<const uint16_t*>(lw.hc_attn_fn.ptr),
                lw.hc_attn_scale, lw.hc_attn_base,
                d_hc_pre_attn, d_hc_post, d_hc_comb, d_hc_raw, d_inv_rms,
                (uint32_t)T, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, stream);
            if (l > 0) {
                rocm_ds41::launch_hc_pre_rmsnorm_bf16(d_streams, d_hc_pre_ffn, lw.attn_norm, d_norm,
                                                      (uint32_t)T, D, hc, cfg.rms_norm_eps, stream);
            } else {
                rocm_ds41::launch_bf16_stream0_to_f32(d_streams, d_hidden, (uint32_t)T, D, hc, stream);
                rocm_ds41::launch_rmsnorm(d_hidden, lw.attn_norm, d_norm, (uint32_t)T, D, cfg.rms_norm_eps, stream);
            }
            pmark(prof_hc_ms, tp);

            int comp_ratio = cfg.compress_ratio_for(l);
            float freq_base_l = (comp_ratio > 0) ? cfg.compress_rope_freq_base : cfg.rope_freq_base;

            run_linear(lw.wq_a, d_norm, d_qa, (uint32_t)T);
            rocm_ds41::launch_rmsnorm(d_qa, lw.q_norm, d_qa, (uint32_t)T, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, stream);
            run_linear(lw.wq_b, d_qa, d_q, (uint32_t)T);
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial(d_q, (uint32_t)T, (uint32_t)start_pos, 1u, H, HD,
                                               n_nope, n_rot, 0u, freq_base_l, stream);
            }

            run_linear(lw.wkv, d_norm, d_kv, (uint32_t)T);
            rocm_ds41::launch_rmsnorm(d_kv, lw.kv_norm, d_kv, (uint32_t)T, HD, cfg.rms_norm_eps, stream);
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial(d_kv, (uint32_t)T, (uint32_t)start_pos, 1u, 1u, HD,
                                               n_nope, n_rot, 0u, freq_base_l, stream);
            }
            rocm_ds41::launch_kv_write_f16(d_kv, sc.kv_f16[(size_t)l], (uint32_t)T, (uint32_t)start_pos, HD, stream, (uint32_t)kv_ring_cap);
            pmark(prof_attn_proj_ms, tp);

            int src_kv_l = (l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] >= 0) ? cfg.kv_src[(size_t)l] : l;
            if (comp_ratio > 0 && src_kv_l == l && lw.comp_wkv.valid() &&
                sc.raw_comp_kv[(size_t)l] && sc.comp_kv_f16[(size_t)l]) {
                update_layer_compressor(cfg, sc, lw, l, T, start_pos, comp_ratio, freq_base_l);
            }

            int topk_layer = (l < (int)cfg.topk_src.size() && cfg.topk_src[(size_t)l] >= 0) ? cfg.topk_src[(size_t)l] : l;
            uint32_t total_comp_blocks = (comp_ratio > 0) ? (uint32_t)((start_pos + T) / comp_ratio) : 0u;
            uint32_t swa_min = (comp_stop_layer > 0 && l >= comp_stop_layer && suffix_origin > 0) ? (uint32_t)suffix_origin : 0u;

            if (comp_ratio > 0 && total_comp_blocks > 0u && sc.comp_kv_f16[(size_t)src_kv_l] && sc.topk_sel[(size_t)topk_layer]) {
                uint32_t max_comp = (uint32_t)((max_seq + comp_ratio - 1) / comp_ratio);
                if (topk_layer == l && lw.idx_q_b.valid() && lw.idx_proj.valid()) {
                    run_linear(lw.idx_q_b, d_qa, d_idx_q, (uint32_t)T);
                    if (n_rot >= 2u) {
                        uint32_t iq_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        rocm_ds41::launch_rope_partial(d_idx_q, (uint32_t)T, (uint32_t)start_pos, 1u,
                                                       (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                                                       iq_nope, n_rot, 0u, freq_base_l, stream);
                    }
                    run_linear(lw.idx_proj, d_norm, d_idx_w, (uint32_t)T);
                    rocm_ds41::launch_indexer_score_topk(
                        d_idx_q, sc.comp_ik_f16[(size_t)src_kv_l], d_idx_w, d_idx_scores, sc.topk_sel[(size_t)l],
                        (uint32_t)T, (uint32_t)start_pos, total_comp_blocks, max_comp,
                        (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                        (uint32_t)comp_ratio, (uint32_t)cfg.sliding_window, (uint32_t)cfg.index_topk,
                        1.0f / std::sqrt((float)(cfg.index_head_dim * cfg.index_head_count)), stream);
                }
                rocm_ds41::launch_mqa_sink_comp_attn(
                    d_q, sc.kv_f16[(size_t)l], sc.comp_kv_f16[(size_t)src_kv_l], sc.topk_sel[(size_t)topk_layer],
                    lw.attn_sinks, d_attn_out, (uint32_t)T, (uint32_t)start_pos, H, HD,
                    (uint32_t)cfg.sliding_window, (uint32_t)cfg.index_topk, attn_scale, stream,
                    (uint32_t)kv_ring_cap, swa_min);
            } else {
                rocm_ds41::launch_mqa_sink_attn(
                    d_q, sc.kv_f16[(size_t)l], lw.attn_sinks, d_attn_out,
                    (uint32_t)T, (uint32_t)start_pos, H, HD, (uint32_t)cfg.sliding_window,
                    attn_scale, stream, (uint32_t)kv_ring_cap, swa_min);
            }

            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial(d_attn_out, (uint32_t)T, (uint32_t)start_pos, 1u, H, HD,
                                               n_nope, n_rot, 1u, freq_base_l, stream);
            }
            pmark(prof_attn_core_ms, tp);

            if (lw.wo_a.valid() && lw.wo_b.valid()) {
                if (lw.wo_a.groups > 1u && lw.wo_a.is_exl3) {
                    rocm_exl3::launch_exl3_grouped_gemv(
                        d_attn_out, lw.wo_a.ptr, lw.wo_a.exl3_suh, lw.wo_a.exl3_svh, d_xh, d_wo_mid,
                        (uint32_t)T, lw.wo_a.groups, lw.wo_a.rows, lw.wo_a.cols,
                        lw.wo_a.exl3_bits_x2, lw.wo_a.group_stride_bytes, stream, lw.wo_a.exl3_n_major);
                } else {
                    run_linear(lw.wo_a, d_attn_out, d_wo_mid, (uint32_t)T);
                }
                run_linear(lw.wo_b, d_wo_mid, d_sub, (uint32_t)T);
            } else {
                run_linear(lw.wo_b, d_attn_out, d_sub, (uint32_t)T);
            }
            pmark(prof_attn_proj_ms, tp);
            rocm_ds41::launch_hc_post_bf16(d_sub, d_streams, d_hc_post, d_hc_comb, d_streams_alt, (uint32_t)T, D, hc, stream);
            std::swap(d_streams, d_streams_alt);

            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                d_streams, reinterpret_cast<const uint16_t*>(lw.hc_ffn_fn.ptr),
                lw.hc_ffn_scale, lw.hc_ffn_base,
                d_hc_pre_ffn, d_hc_post, d_hc_comb, d_hc_raw, d_inv_rms,
                (uint32_t)T, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, stream);
            rocm_ds41::launch_hc_pre_rmsnorm_bf16(d_streams, d_hc_pre_attn, lw.ffn_norm, d_norm,
                                                  (uint32_t)T, D, hc, cfg.rms_norm_eps, stream);
            pmark(prof_hc_ms, tp);

            if (lw.ffn_gate_dense.valid()) {
                rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                    d_norm,
                    lw.ffn_gate_dense.ptr, lw.ffn_gate_dense.exl3_suh, lw.ffn_gate_dense.exl3_svh, lw.ffn_gate_dense.exl3_bits_x2,
                    lw.ffn_up_dense.ptr, lw.ffn_up_dense.exl3_suh, lw.ffn_up_dense.exl3_svh, lw.ffn_up_dense.exl3_bits_x2,
                    d_xh, d_shexp_g, d_shexp_u, d_shexp_act,
                    (uint32_t)T, lw.ffn_gate_dense.rows, D, cfg.swiglu_clamp_shexp, stream,
                    lw.ffn_gate_dense.exl3_n_major);
                run_linear(lw.ffn_down_dense, d_shexp_act, d_sub, (uint32_t)T);
            } else {
                run_linear(lw.router_w, d_norm, d_router_logits, (uint32_t)T);
                const bool use_vl_bias = chunk_has_img && lw.router_bias_vl != nullptr;
                rocm_ds41::launch_router_sqrtsoftplus_topk(
                    d_router_logits, lw.router_bias, d_topk_ids, d_topk_w,
                    (uint32_t)T, (uint32_t)cfg.n_routed_experts, (uint32_t)cfg.num_experts_per_tok,
                    lw.router_bias ? 1u : 0u, cfg.route_scale, stream, router_top_p, (uint32_t)router_min_k,
                    use_vl_bias ? d_image_mask : nullptr,
                    use_vl_bias ? lw.router_bias_vl : nullptr);
                const bool use_expert_pool = (expert_pool != nullptr && comm.tp_size == 1 && expert_pool->has_peer_for_layer(l));
                bool remote_moe_ok = false;
                bool pool_shexp_done = false;
                if (use_expert_pool) {
                    const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
                    const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(cfg.num_experts_per_tok);
                    h_pool_f32.resize(act_elems);
                    h_pool_act_in.resize(act_elems);
                    h_pool_ids.resize(route_elems);
                    h_pool_wts.resize(route_elems);
                    h_pool_out.resize(act_elems);
                    hip_check(hipMemcpyAsync(h_pool_f32.data(), d_norm, act_elems * sizeof(float), hipMemcpyDeviceToHost, stream), "ep_d2h_norm");
                    hip_check(hipMemcpyAsync(h_pool_ids.data(), d_topk_ids, route_elems * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "ep_d2h_ids");
                    hip_check(hipMemcpyAsync(h_pool_wts.data(), d_topk_w, route_elems * sizeof(float), hipMemcpyDeviceToHost, stream), "ep_d2h_wts");
                    hip_check(hipStreamSynchronize(stream), "ep_sync_router");
                    for (size_t i = 0; i < act_elems; ++i) {
                        h_pool_act_in[i] = ds_f32_to_bf16(h_pool_f32[i]);
                    }
                    uint64_t pool_seq = expert_pool->submit_async(
                        l, T, cfg.num_experts_per_tok,
                        h_pool_act_in.data(), h_pool_ids.data(), h_pool_wts.data());
                    if (lw.shexp_gate.valid() && lw.shexp_up.valid() && lw.shexp_down.valid()) {
                        rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                            d_norm,
                            lw.shexp_gate.ptr, lw.shexp_gate.exl3_suh, lw.shexp_gate.exl3_svh, lw.shexp_gate.exl3_bits_x2,
                            lw.shexp_up.ptr, lw.shexp_up.exl3_suh, lw.shexp_up.exl3_svh, lw.shexp_up.exl3_bits_x2,
                            d_xh, d_shexp_g, d_shexp_u, d_shexp_act,
                            (uint32_t)T, lw.shexp_gate.rows, D, cfg.swiglu_clamp_shexp, stream,
                            lw.shexp_gate.exl3_n_major);
                        run_linear(lw.shexp_down, d_shexp_act, d_shexp_out, (uint32_t)T);
                        pool_shexp_done = true;
                    }
                    remote_moe_ok = expert_pool->await_or_fallback(pool_seq, h_pool_out.data(), expert_pool_deadline_ms);
                    if (remote_moe_ok) {
                        for (size_t i = 0; i < act_elems; ++i) {
                            h_pool_f32[i] = ds_bf16_to_f32(h_pool_out[i]);
                        }
                        hip_check(hipMemcpyAsync(d_sub, h_pool_f32.data(), act_elems * sizeof(float), hipMemcpyHostToDevice, stream), "ep_h2d_sub");
                    }
                }
                if (!remote_moe_ok) {
                    rocm_exl3::launch_exl3_moe_gate_up_swiglu(
                        d_norm,
                        lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.exl3_suh, lw.ffn_gate_exps.exl3_svh,
                        lw.ffn_gate_exps.exl3_bits_x2, lw.ffn_gate_exps.group_stride_bytes,
                        lw.ffn_up_exps.ptr, lw.ffn_up_exps.exl3_suh, lw.ffn_up_exps.exl3_svh,
                        lw.ffn_up_exps.exl3_bits_x2, lw.ffn_up_exps.group_stride_bytes,
                        d_topk_ids, d_xh, d_moe_act,
                        (uint32_t)T, (uint32_t)cfg.num_experts_per_tok, lw.ffn_gate_exps.rows, D,
                        lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, cfg.swiglu_clamp_exp, stream,
                        d_moe_gtmp, d_moe_utmp, lw.ffn_gate_exps.exl3_n_major);
                    rocm_exl3::launch_exl3_moe_down_accum(
                        d_moe_act,
                        lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
                        lw.ffn_down_exps.exl3_bits_x2, lw.ffn_down_exps.group_stride_bytes,
                        d_topk_ids, d_topk_w, d_xh, d_sub,
                        (uint32_t)T, (uint32_t)cfg.num_experts_per_tok, D, lw.ffn_down_exps.cols,
                        lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, stream,
                        lw.ffn_down_exps.exl3_n_major, true);
                    if (comm.tp_size > 1) {
                        comm.allreduce_sum_f32(d_sub, (size_t)T * D, stream);
                    }
                }
                pmark(prof_moe_ms, tp);
                if (pool_shexp_done) {
                    rocm_ds41::launch_add_f32(d_sub, d_shexp_out, (uint32_t)T * D, stream);
                } else if (lw.shexp_gate.valid() && lw.shexp_up.valid() && lw.shexp_down.valid()) {
                    rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                        d_norm,
                        lw.shexp_gate.ptr, lw.shexp_gate.exl3_suh, lw.shexp_gate.exl3_svh, lw.shexp_gate.exl3_bits_x2,
                        lw.shexp_up.ptr, lw.shexp_up.exl3_suh, lw.shexp_up.exl3_svh, lw.shexp_up.exl3_bits_x2,
                        d_xh, d_shexp_g, d_shexp_u, d_shexp_act,
                        (uint32_t)T, lw.shexp_gate.rows, D, cfg.swiglu_clamp_shexp, stream,
                        lw.shexp_gate.exl3_n_major);
                    if (lw.shexp_down.is_exl3) {
                        uint16_t* xh_sh = reinterpret_cast<uint16_t*>(d_xh);
                        rocm_exl3::launch_hadamard128_pre_f16(d_shexp_act, lw.shexp_down.exl3_suh, xh_sh, (uint32_t)T, lw.shexp_down.cols, stream);
                        rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_sh, lw.shexp_down.ptr, lw.shexp_down.exl3_svh, d_sub,
                                                                (uint32_t)T, lw.shexp_down.rows, lw.shexp_down.cols, lw.shexp_down.exl3_bits_x2,
                                                                stream, lw.shexp_down.exl3_n_major, true);
                    } else {
                        run_linear(lw.shexp_down, d_shexp_act, d_shexp_out, (uint32_t)T);
                        rocm_ds41::launch_add_f32(d_sub, d_shexp_out, (uint32_t)T * D, stream);
                    }
                }
                pmark(prof_shexp_ms, tp);
            }
            rocm_ds41::launch_hc_post_bf16(d_sub, d_streams, d_hc_post, d_hc_comb, d_streams_alt, (uint32_t)T, D, hc, stream);
            std::swap(d_streams, d_streams_alt);
            pmark(prof_hc_ms, tp);
        }

        if (compute_logits && !encoder_only) {
            rocm_ds41::launch_hc_pre_rmsnorm_bf16(d_streams, d_hc_pre_ffn, output_norm, d_norm,
                                                  (uint32_t)T, D, hc, cfg.rms_norm_eps, stream);
            run_linear(lm_head, d_norm, d_logits, (uint32_t)T);
            pmark(prof_lm_head_ms, tp);
        }

        hip_check(hipStreamSynchronize(stream), "forward_sync");
        auto t1 = std::chrono::steady_clock::now();
        prof_total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ++prof_calls;
    }

    void run_decode_t1_body(const DeepSeekConfig& cfg, int slot_id, float router_top_p, int router_min_k) {
        auto& sc = slots[(size_t)slot_id];
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t hc = (uint32_t)cfg.hc_mult;
        const uint32_t H = (uint32_t)cfg.num_attention_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t n_rot = (uint32_t)cfg.n_rot;
        const uint32_t n_nope = HD - n_rot;
        const float attn_scale = 1.0f / std::sqrt((float)HD);

        rocm_ds41::launch_embed_lookup_bf16(reinterpret_cast<const uint16_t*>(tok_embd.ptr), d_tokens, d_embed,
                                            1u, D, (uint32_t)cfg.vocab_size, stream);
        rocm_ds41::launch_mhc_expand_bf16(d_embed, d_streams, 1u, D, hc, stream);

        uint32_t tap_cursor = 0u;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            if (has_dspark && sc.d_taps && tap_cursor < (uint32_t)dspark_tap_layers.size() && dspark_tap_layers[tap_cursor] == l) {
                rocm_ds41::launch_hc_mean_to_tap_bf16(d_streams, sc.d_taps, 1u, D, hc,
                                                      (uint32_t)dspark_n_taps, tap_cursor, stream);
                ++tap_cursor;
            }
            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                d_streams, reinterpret_cast<const uint16_t*>(lw.hc_attn_fn.ptr),
                lw.hc_attn_scale, lw.hc_attn_base,
                d_hc_pre_attn, d_hc_post, d_hc_comb, d_hc_raw, d_inv_rms,
                1u, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, stream);
            if (l > 0) {
                rocm_ds41::launch_hc_pre_bf16(d_streams, d_hc_pre_ffn, d_hidden, 1u, D, hc, stream);
            } else {
                rocm_ds41::launch_bf16_stream0_to_f32(d_streams, d_hidden, 1u, D, hc, stream);
            }

            int comp_ratio = cfg.compress_ratio_for(l);
            float freq_base_l = (comp_ratio > 0) ? cfg.compress_rope_freq_base : cfg.rope_freq_base;

            if (lw.wq_a.is_exl3 && lw.wkv.is_exl3) {
                uint16_t* xh_a = reinterpret_cast<uint16_t*>(d_xh);
                uint16_t* xh_b = xh_a + D;
                rocm_exl3::launch_rmsnorm_hadamard128_pre_dual_f16(
                    d_hidden, lw.attn_norm, lw.wq_a.exl3_suh, lw.wkv.exl3_suh,
                    xh_a, xh_b, d_norm, 1u, D, cfg.rms_norm_eps, stream);
                rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_a, lw.wq_a.ptr, lw.wq_a.exl3_svh, d_qa,
                                                        1u, lw.wq_a.rows, lw.wq_a.cols, lw.wq_a.exl3_bits_x2, stream, lw.wq_a.exl3_n_major);
                rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_b, lw.wkv.ptr, lw.wkv.exl3_svh, d_kv,
                                                        1u, lw.wkv.rows, lw.wkv.cols, lw.wkv.exl3_bits_x2, stream, lw.wkv.exl3_n_major);
            } else {
                rocm_ds41::launch_rmsnorm(d_hidden, lw.attn_norm, d_norm, 1u, D, cfg.rms_norm_eps, stream);
                run_linear(lw.wq_a, d_norm, d_qa, 1u);
                run_linear(lw.wkv, d_norm, d_kv, 1u);
            }
            if (lw.wq_b.is_exl3) {
                uint16_t* xh_qb = reinterpret_cast<uint16_t*>(d_xh);
                rocm_exl3::launch_rmsnorm_hadamard128_pre_f16(
                    d_qa, lw.q_norm, lw.wq_b.exl3_suh, xh_qb, d_qa, 1u, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, stream);
                rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_qb, lw.wq_b.ptr, lw.wq_b.exl3_svh, d_q,
                                                        1u, lw.wq_b.rows, lw.wq_b.cols, lw.wq_b.exl3_bits_x2, stream, lw.wq_b.exl3_n_major);
            } else {
                rocm_ds41::launch_rmsnorm(d_qa, lw.q_norm, d_qa, 1u, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, stream);
                run_linear(lw.wq_b, d_qa, d_q, 1u);
            }
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_dpos(d_q, d_pos, H, HD, n_nope, n_rot, 0u, freq_base_l, stream);
            }

            rocm_ds41::launch_kv_norm_rope_write_f16_dpos(
                d_kv, lw.kv_norm, sc.kv_f16[(size_t)l], d_pos, HD, n_nope, n_rot,
                freq_base_l, cfg.rms_norm_eps, (uint32_t)kv_ring_cap, stream);

            int src_kv_l = (l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] >= 0) ? cfg.kv_src[(size_t)l] : l;
            if (comp_ratio > 0 && src_kv_l == l && lw.comp_wkv.valid() &&
                sc.raw_comp_kv[(size_t)l] && sc.comp_kv_f16[(size_t)l]) {
                run_linear(lw.comp_wkv, d_norm, d_comp_tmp_kv, 1u);
                rocm_ds41::launch_copy_to_ring_f32_dpos(d_comp_tmp_kv, sc.raw_comp_kv[(size_t)l],
                                                        d_pos, HD, (uint32_t)raw_ring_cap, stream);
                if (comp_ratio > 1 && lw.comp_wgate.valid() && sc.raw_comp_score[(size_t)l]) {
                    run_linear(lw.comp_wgate, d_norm, d_comp_tmp_score, 1u);
                    rocm_ds41::launch_copy_to_ring_f32_dpos(d_comp_tmp_score, sc.raw_comp_score[(size_t)l],
                                                            d_pos, HD, (uint32_t)raw_ring_cap, stream);
                }
                rocm_ds41::launch_comp_group_reduce_dpos(
                    sc.raw_comp_kv[(size_t)l],
                    (comp_ratio > 1) ? sc.raw_comp_score[(size_t)l] : nullptr,
                    lw.comp_norm, sc.comp_kv_f16[(size_t)l], d_comp_tmp_kv, d_pos,
                    (uint32_t)comp_ratio, HD, cfg.rms_norm_eps, (uint32_t)raw_ring_cap, stream);
                if (lw.idx_k.valid() && sc.comp_ik_f16[(size_t)l]) {
                    run_linear(lw.idx_k, d_comp_tmp_kv, d_idx_k_tmp, 1u);
                    if (lw.idx_k_norm) {
                        rocm_ds41::launch_rmsnorm(d_idx_k_tmp, lw.idx_k_norm, d_idx_k_tmp, 1u,
                                                  (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, stream);
                    }
                }
                rocm_ds41::launch_comp_finish_dpos(
                    d_comp_tmp_kv, lw.idx_k.valid() ? d_idx_k_tmp : nullptr,
                    sc.comp_kv_f16[(size_t)l], sc.comp_ik_f16[(size_t)l],
                    d_pos, (uint32_t)comp_ratio, HD, (uint32_t)cfg.index_head_dim, n_rot, freq_base_l, stream);
            }

            int topk_layer = (l < (int)cfg.topk_src.size() && cfg.topk_src[(size_t)l] >= 0) ? cfg.topk_src[(size_t)l] : l;
            if (comp_ratio > 0 && sc.comp_kv_f16[(size_t)src_kv_l] && sc.topk_sel[(size_t)topk_layer]) {
                uint32_t max_comp = (uint32_t)((max_seq + comp_ratio - 1) / comp_ratio);
                if (topk_layer == l && lw.idx_q_b.valid() && lw.idx_proj.valid()) {
                    run_linear(lw.idx_q_b, d_qa, d_idx_q, 1u);
                    if (n_rot >= 2u) {
                        uint32_t iq_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        rocm_ds41::launch_rope_partial_dpos(d_idx_q, d_pos, (uint32_t)cfg.index_head_count,
                                                            (uint32_t)cfg.index_head_dim, iq_nope, n_rot, 0u, freq_base_l, stream);
                    }
                    run_linear(lw.idx_proj, d_norm, d_idx_w, 1u);
                    rocm_ds41::launch_indexer_score_topk_dpos(
                        d_idx_q, sc.comp_ik_f16[(size_t)src_kv_l], d_idx_w, d_idx_scores, sc.topk_sel[(size_t)l],
                        d_pos, max_comp, (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                        (uint32_t)comp_ratio, (uint32_t)cfg.sliding_window, (uint32_t)cfg.index_topk,
                        1.0f / std::sqrt((float)(cfg.index_head_dim * cfg.index_head_count)), stream);
                }
                rocm_ds41::launch_mqa_sink_comp_attn_dpos(
                    d_q, sc.kv_f16[(size_t)l], sc.comp_kv_f16[(size_t)src_kv_l], sc.topk_sel[(size_t)topk_layer],
                    lw.attn_sinks, d_attn_out, d_pos, H, HD,
                    (uint32_t)cfg.sliding_window, (uint32_t)cfg.index_topk, attn_scale, stream, (uint32_t)kv_ring_cap);
            } else {
                rocm_ds41::launch_mqa_sink_attn_dpos(
                    d_q, sc.kv_f16[(size_t)l], lw.attn_sinks, d_attn_out,
                    d_pos, H, HD, (uint32_t)cfg.sliding_window, attn_scale, stream, (uint32_t)kv_ring_cap);
            }

            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_dpos(d_attn_out, d_pos, H, HD, n_nope, n_rot, 1u, freq_base_l, stream);
            }

            if (lw.wo_a.valid() && lw.wo_b.valid()) {
                if (lw.wo_a.groups > 1u && lw.wo_a.is_exl3) {
                    rocm_exl3::launch_exl3_grouped_gemv(
                        d_attn_out, lw.wo_a.ptr, lw.wo_a.exl3_suh, lw.wo_a.exl3_svh, d_xh, d_wo_mid,
                        1u, lw.wo_a.groups, lw.wo_a.rows, lw.wo_a.cols,
                        lw.wo_a.exl3_bits_x2, lw.wo_a.group_stride_bytes, stream, lw.wo_a.exl3_n_major);
                } else {
                    run_linear(lw.wo_a, d_attn_out, d_wo_mid, 1u);
                }
                run_linear(lw.wo_b, d_wo_mid, d_sub, 1u);
            } else {
                run_linear(lw.wo_b, d_attn_out, d_sub, 1u);
            }
            rocm_ds41::launch_hc_post_bf16(d_sub, d_streams, d_hc_post, d_hc_comb, d_streams_alt, 1u, D, hc, stream);
            std::swap(d_streams, d_streams_alt);

            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                d_streams, reinterpret_cast<const uint16_t*>(lw.hc_ffn_fn.ptr),
                lw.hc_ffn_scale, lw.hc_ffn_base,
                d_hc_pre_ffn, d_hc_post, d_hc_comb, d_hc_raw, d_inv_rms,
                1u, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, stream);
            rocm_ds41::launch_hc_pre_rmsnorm_bf16(d_streams, d_hc_pre_attn, lw.ffn_norm, d_norm,
                                                  1u, D, hc, cfg.rms_norm_eps, stream);

            if (lw.ffn_gate_dense.valid()) {
                rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                    d_norm,
                    lw.ffn_gate_dense.ptr, lw.ffn_gate_dense.exl3_suh, lw.ffn_gate_dense.exl3_svh, lw.ffn_gate_dense.exl3_bits_x2,
                    lw.ffn_up_dense.ptr, lw.ffn_up_dense.exl3_suh, lw.ffn_up_dense.exl3_svh, lw.ffn_up_dense.exl3_bits_x2,
                    d_xh, d_shexp_g, d_shexp_u, d_shexp_act,
                    1u, lw.ffn_gate_dense.rows, D, cfg.swiglu_clamp_shexp, stream,
                    lw.ffn_gate_dense.exl3_n_major);
                run_linear(lw.ffn_down_dense, d_shexp_act, d_sub, 1u);
            } else {
                run_linear(lw.router_w, d_norm, d_router_logits, 1u);
                rocm_ds41::launch_router_sqrtsoftplus_topk(
                    d_router_logits, lw.router_bias, d_topk_ids, d_topk_w,
                    1u, (uint32_t)cfg.n_routed_experts, (uint32_t)cfg.num_experts_per_tok,
                    lw.router_bias ? 1u : 0u, cfg.route_scale, stream, router_top_p, (uint32_t)router_min_k);
                rocm_exl3::launch_exl3_moe_gate_up_swiglu(
                    d_norm,
                    lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.exl3_suh, lw.ffn_gate_exps.exl3_svh,
                    lw.ffn_gate_exps.exl3_bits_x2, lw.ffn_gate_exps.group_stride_bytes,
                    lw.ffn_up_exps.ptr, lw.ffn_up_exps.exl3_suh, lw.ffn_up_exps.exl3_svh,
                    lw.ffn_up_exps.exl3_bits_x2, lw.ffn_up_exps.group_stride_bytes,
                    d_topk_ids, d_xh, d_moe_act,
                    1u, (uint32_t)cfg.num_experts_per_tok, lw.ffn_gate_exps.rows, D,
                    lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, cfg.swiglu_clamp_exp, stream,
                    d_moe_gtmp, d_moe_utmp, lw.ffn_gate_exps.exl3_n_major);
                rocm_exl3::launch_exl3_moe_down_accum(
                    d_moe_act,
                    lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
                    lw.ffn_down_exps.exl3_bits_x2, lw.ffn_down_exps.group_stride_bytes,
                    d_topk_ids, d_topk_w, d_xh, d_sub,
                    1u, (uint32_t)cfg.num_experts_per_tok, D, lw.ffn_down_exps.cols,
                    lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, stream,
                    lw.ffn_down_exps.exl3_n_major, true);
                if (lw.shexp_gate.valid() && lw.shexp_up.valid() && lw.shexp_down.valid()) {
                    rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                        d_norm,
                        lw.shexp_gate.ptr, lw.shexp_gate.exl3_suh, lw.shexp_gate.exl3_svh, lw.shexp_gate.exl3_bits_x2,
                        lw.shexp_up.ptr, lw.shexp_up.exl3_suh, lw.shexp_up.exl3_svh, lw.shexp_up.exl3_bits_x2,
                        d_xh, d_shexp_g, d_shexp_u, d_shexp_act,
                        1u, lw.shexp_gate.rows, D, cfg.swiglu_clamp_shexp, stream,
                        lw.shexp_gate.exl3_n_major);
                    if (lw.shexp_down.is_exl3) {
                        uint16_t* xh_sh = reinterpret_cast<uint16_t*>(d_xh);
                        rocm_exl3::launch_hadamard128_pre_f16(d_shexp_act, lw.shexp_down.exl3_suh, xh_sh, 1u, lw.shexp_down.cols, stream);
                        rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_sh, lw.shexp_down.ptr, lw.shexp_down.exl3_svh, d_sub,
                                                                1u, lw.shexp_down.rows, lw.shexp_down.cols, lw.shexp_down.exl3_bits_x2,
                                                                stream, lw.shexp_down.exl3_n_major, true);
                    } else {
                        run_linear(lw.shexp_down, d_shexp_act, d_shexp_out, 1u);
                        rocm_ds41::launch_add_f32(d_sub, d_shexp_out, D, stream);
                    }
                }
            }
            rocm_ds41::launch_hc_post_bf16(d_sub, d_streams, d_hc_post, d_hc_comb, d_streams_alt, 1u, D, hc, stream);
            std::swap(d_streams, d_streams_alt);
        }

        rocm_ds41::launch_hc_pre_rmsnorm_bf16(d_streams, d_hc_pre_ffn, output_norm, d_norm,
                                              1u, D, hc, cfg.rms_norm_eps, stream);
        run_linear(lm_head, d_norm, d_logits, 1u);
        rocm_ds41::launch_argmax_batch(d_logits, d_argmax, 1u, (uint32_t)cfg.vocab_size, stream);
    }

    void invalidate_graphs_if_scratch_changed() {
        uint64_t eg = rocm_exl3::get_exl3_rocm_scratch_generation();
        uint64_t dg = rocm_ds41::get_ds41_rocm_scratch_generation();
        if (eg != decode_graph_exl3_gen || dg != decode_graph_ds41_gen) {
            for (auto& kv : decode_graphs) {
                if (kv.second) (void)hipGraphExecDestroy(kv.second);
            }
            decode_graphs.clear();
            decode_graph_warmup.clear();
            for (auto& kv : batch_graphs) {
                if (kv.second) (void)hipGraphExecDestroy(kv.second);
            }
            batch_graphs.clear();
            batch_graph_warmup.clear();
            for (auto& kv : dspark_graphs) {
                if (kv.second) (void)hipGraphExecDestroy(kv.second);
            }
            dspark_graphs.clear();
            dspark_graph_warmup.clear();
            for (auto& kv : dspark_batch_graphs) {
                if (kv.second) (void)hipGraphExecDestroy(kv.second);
            }
            dspark_batch_graphs.clear();
            dspark_batch_graph_warmup.clear();
            decode_graph_exl3_gen = eg;
            decode_graph_ds41_gen = dg;
        }
    }

    void run_batched_forward_body(const DeepSeekConfig& cfg, uint32_t N_tot, float router_top_p, int router_min_k) {
        const uint32_t D = (uint32_t)cfg.hidden_size;
        const uint32_t hc = (uint32_t)cfg.hc_mult;
        const uint32_t H = (uint32_t)cfg.num_attention_heads;
        const uint32_t HD = (uint32_t)cfg.head_dim;
        const uint32_t n_rot = (uint32_t)cfg.n_rot;
        const uint32_t n_nope = HD - n_rot;
        const float attn_scale = 1.0f / std::sqrt((float)HD);

        uint16_t* sa = d_streams;
        uint16_t* sb = d_streams_alt;

        rocm_ds41::launch_embed_lookup_bf16(reinterpret_cast<const uint16_t*>(tok_embd.ptr), d_tokens, d_embed,
                                            N_tot, D, (uint32_t)cfg.vocab_size, stream);
        rocm_ds41::launch_mhc_expand_bf16(d_embed, sa, N_tot, D, hc, stream);

        uint32_t tap_cursor = 0u;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            if (has_dspark && d_taps_ptrs && tap_cursor < (uint32_t)dspark_tap_layers.size() && dspark_tap_layers[tap_cursor] == l) {
                rocm_ds41::launch_hc_mean_to_tap_bf16_batched(sa, d_taps_ptrs, d_batch_slots, d_batch_tap_rows,
                                                              N_tot, D, hc, (uint32_t)dspark_n_taps, tap_cursor, stream);
                ++tap_cursor;
            }
            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                sa, reinterpret_cast<const uint16_t*>(lw.hc_attn_fn.ptr),
                lw.hc_attn_scale, lw.hc_attn_base,
                d_hc_pre_attn, d_hc_post, d_hc_comb, d_hc_raw, d_inv_rms,
                N_tot, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, stream);
            if (l > 0) {
                rocm_ds41::launch_hc_pre_bf16(sa, d_hc_pre_ffn, d_hidden, N_tot, D, hc, stream);
            } else {
                rocm_ds41::launch_bf16_stream0_to_f32(sa, d_hidden, N_tot, D, hc, stream);
            }

            int comp_ratio = cfg.compress_ratio_for(l);
            float freq_base_l = (comp_ratio > 0) ? cfg.compress_rope_freq_base : cfg.rope_freq_base;

            if (lw.wq_a.is_exl3 && lw.wkv.is_exl3) {
                uint16_t* xh_a = reinterpret_cast<uint16_t*>(d_xh);
                uint16_t* xh_b = xh_a + (size_t)N_tot * D;
                rocm_exl3::launch_rmsnorm_hadamard128_pre_dual_f16(
                    d_hidden, lw.attn_norm, lw.wq_a.exl3_suh, lw.wkv.exl3_suh,
                    xh_a, xh_b, d_norm, N_tot, D, cfg.rms_norm_eps, stream);
                rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_a, lw.wq_a.ptr, lw.wq_a.exl3_svh, d_qa,
                                                        N_tot, lw.wq_a.rows, lw.wq_a.cols, lw.wq_a.exl3_bits_x2, stream, lw.wq_a.exl3_n_major);
                rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_b, lw.wkv.ptr, lw.wkv.exl3_svh, d_kv,
                                                        N_tot, lw.wkv.rows, lw.wkv.cols, lw.wkv.exl3_bits_x2, stream, lw.wkv.exl3_n_major);
            } else {
                rocm_ds41::launch_rmsnorm(d_hidden, lw.attn_norm, d_norm, N_tot, D, cfg.rms_norm_eps, stream);
                run_linear(lw.wq_a, d_norm, d_qa, N_tot);
                run_linear(lw.wkv, d_norm, d_kv, N_tot);
            }
            rocm_ds41::launch_rmsnorm(d_qa, lw.q_norm, d_qa, N_tot, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, stream);
            run_linear(lw.wq_b, d_qa, d_q, N_tot);
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_batched(d_q, d_batch_pos, N_tot, H, HD, n_nope, n_rot, 0u, freq_base_l, stream);
            }

            rocm_ds41::launch_rmsnorm(d_kv, lw.kv_norm, d_kv, N_tot, HD, cfg.rms_norm_eps, stream);
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_batched(d_kv, d_batch_pos, N_tot, 1u, HD, n_nope, n_rot, 0u, freq_base_l, stream);
            }
            rocm_ds41::launch_kv_write_f16_batched(d_kv, d_kv_ptrs[(size_t)l], d_batch_slots, d_batch_pos,
                                                   N_tot, HD, (uint32_t)kv_ring_cap, stream);

            int src_kv_l = (l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] >= 0) ? cfg.kv_src[(size_t)l] : l;
            if (comp_ratio > 0 && src_kv_l == l && lw.comp_wkv.valid() &&
                d_raw_comp_kv_ptrs[(size_t)l] && d_comp_kv_ptrs[(size_t)l]) {
                run_linear(lw.comp_wkv, d_norm, d_comp_tmp_kv, N_tot);
                rocm_ds41::launch_copy_to_ring_f32_batched(d_comp_tmp_kv, d_raw_comp_kv_ptrs[(size_t)l],
                                                           d_batch_slots, d_batch_pos, N_tot, HD, (uint32_t)raw_ring_cap, stream);
                if (comp_ratio > 1 && lw.comp_wgate.valid() && d_raw_comp_score_ptrs[(size_t)l]) {
                    run_linear(lw.comp_wgate, d_norm, d_comp_tmp_score, N_tot);
                    rocm_ds41::launch_copy_to_ring_f32_batched(d_comp_tmp_score, d_raw_comp_score_ptrs[(size_t)l],
                                                               d_batch_slots, d_batch_pos, N_tot, HD, (uint32_t)raw_ring_cap, stream);
                }
                rocm_ds41::launch_comp_group_reduce_batched(
                    d_raw_comp_kv_ptrs[(size_t)l],
                    (comp_ratio > 1) ? d_raw_comp_score_ptrs[(size_t)l] : nullptr,
                    lw.comp_norm, d_comp_kv_ptrs[(size_t)l], d_comp_tmp_kv,
                    d_batch_slots, d_batch_pos, N_tot, (uint32_t)comp_ratio, HD, cfg.rms_norm_eps, (uint32_t)raw_ring_cap, stream);
                if (lw.idx_k.valid() && d_comp_ik_ptrs[(size_t)l]) {
                    run_linear(lw.idx_k, d_comp_tmp_kv, d_idx_k_tmp, N_tot);
                    if (lw.idx_k_norm) {
                        rocm_ds41::launch_rmsnorm(d_idx_k_tmp, lw.idx_k_norm, d_idx_k_tmp, N_tot,
                                                  (uint32_t)cfg.index_head_dim, cfg.rms_norm_eps, stream);
                    }
                }
                rocm_ds41::launch_comp_finish_batched(
                    d_comp_tmp_kv, lw.idx_k.valid() ? d_idx_k_tmp : nullptr,
                    d_comp_kv_ptrs[(size_t)l], d_comp_ik_ptrs[(size_t)l],
                    d_batch_slots, d_batch_pos, N_tot, (uint32_t)comp_ratio, HD,
                    (uint32_t)cfg.index_head_dim, n_rot, freq_base_l, stream);
            }

            int topk_layer = (l < (int)cfg.topk_src.size() && cfg.topk_src[(size_t)l] >= 0) ? cfg.topk_src[(size_t)l] : l;
            if (comp_ratio > 0 && d_comp_kv_ptrs[(size_t)src_kv_l] && d_batch_topk_sel[(size_t)topk_layer]) {
                uint32_t max_comp = (uint32_t)((max_seq + comp_ratio - 1) / comp_ratio);
                if (topk_layer == l && lw.idx_q_b.valid() && lw.idx_proj.valid()) {
                    run_linear(lw.idx_q_b, d_qa, d_idx_q, N_tot);
                    if (n_rot >= 2u) {
                        uint32_t iq_nope = (uint32_t)std::max(0, cfg.index_head_dim - cfg.n_rot);
                        rocm_ds41::launch_rope_partial_batched(d_idx_q, d_batch_pos, N_tot,
                                                               (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                                                               iq_nope, n_rot, 0u, freq_base_l, stream);
                    }
                    run_linear(lw.idx_proj, d_norm, d_idx_w, N_tot);
                    rocm_ds41::launch_indexer_score_topk_batched(
                        d_idx_q, d_comp_ik_ptrs[(size_t)src_kv_l], d_idx_w, d_idx_scores, d_batch_topk_sel[(size_t)l],
                        d_batch_slots, d_batch_pos, N_tot, max_comp,
                        (uint32_t)cfg.index_head_count, (uint32_t)cfg.index_head_dim,
                        (uint32_t)comp_ratio, (uint32_t)cfg.index_topk,
                        1.0f / std::sqrt((float)(cfg.index_head_dim * cfg.index_head_count)), stream);
                }
                rocm_ds41::launch_mqa_sink_attn_batched(
                    d_q, d_kv_ptrs[(size_t)l], d_comp_kv_ptrs[(size_t)src_kv_l], d_batch_topk_sel[(size_t)topk_layer],
                    lw.attn_sinks, d_attn_out, d_batch_slots, d_batch_pos, N_tot, H, HD,
                    (uint32_t)cfg.sliding_window, (uint32_t)cfg.index_topk, attn_scale, (uint32_t)kv_ring_cap, stream);
            } else {
                rocm_ds41::launch_mqa_sink_attn_batched(
                    d_q, d_kv_ptrs[(size_t)l], nullptr, nullptr,
                    lw.attn_sinks, d_attn_out, d_batch_slots, d_batch_pos, N_tot, H, HD,
                    (uint32_t)cfg.sliding_window, 0u, attn_scale, (uint32_t)kv_ring_cap, stream);
            }

            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_batched(d_attn_out, d_batch_pos, N_tot, H, HD, n_nope, n_rot, 1u, freq_base_l, stream);
            }

            if (lw.wo_a.valid() && lw.wo_b.valid()) {
                if (lw.wo_a.groups > 1u && lw.wo_a.is_exl3) {
                    rocm_exl3::launch_exl3_grouped_gemv(
                        d_attn_out, lw.wo_a.ptr, lw.wo_a.exl3_suh, lw.wo_a.exl3_svh, d_xh, d_wo_mid,
                        N_tot, lw.wo_a.groups, lw.wo_a.rows, lw.wo_a.cols,
                        lw.wo_a.exl3_bits_x2, lw.wo_a.group_stride_bytes, stream, lw.wo_a.exl3_n_major);
                } else {
                    run_linear(lw.wo_a, d_attn_out, d_wo_mid, N_tot);
                }
                run_linear(lw.wo_b, d_wo_mid, d_sub, N_tot);
            } else {
                run_linear(lw.wo_b, d_attn_out, d_sub, N_tot);
            }
            rocm_ds41::launch_hc_post_bf16(d_sub, sa, d_hc_post, d_hc_comb, sb, N_tot, D, hc, stream);
            std::swap(sa, sb);

            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                sa, reinterpret_cast<const uint16_t*>(lw.hc_ffn_fn.ptr),
                lw.hc_ffn_scale, lw.hc_ffn_base,
                d_hc_pre_ffn, d_hc_post, d_hc_comb, d_hc_raw, d_inv_rms,
                N_tot, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, stream);
            rocm_ds41::launch_hc_pre_rmsnorm_bf16(sa, d_hc_pre_attn, lw.ffn_norm, d_norm,
                                                  N_tot, D, hc, cfg.rms_norm_eps, stream);

            if (lw.ffn_gate_dense.valid()) {
                rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                    d_norm,
                    lw.ffn_gate_dense.ptr, lw.ffn_gate_dense.exl3_suh, lw.ffn_gate_dense.exl3_svh, lw.ffn_gate_dense.exl3_bits_x2,
                    lw.ffn_up_dense.ptr, lw.ffn_up_dense.exl3_suh, lw.ffn_up_dense.exl3_svh, lw.ffn_up_dense.exl3_bits_x2,
                    d_xh, d_shexp_g, d_shexp_u, d_shexp_act,
                    N_tot, lw.ffn_gate_dense.rows, D, cfg.swiglu_clamp_shexp, stream,
                    lw.ffn_gate_dense.exl3_n_major);
                run_linear(lw.ffn_down_dense, d_shexp_act, d_sub, N_tot);
            } else {
                run_linear(lw.router_w, d_norm, d_router_logits, N_tot);
                rocm_ds41::launch_router_sqrtsoftplus_topk(
                    d_router_logits, lw.router_bias, d_topk_ids, d_topk_w,
                    N_tot, (uint32_t)cfg.n_routed_experts, (uint32_t)cfg.num_experts_per_tok,
                    lw.router_bias ? 1u : 0u, cfg.route_scale, stream, router_top_p, (uint32_t)router_min_k);
                rocm_exl3::launch_exl3_moe_gate_up_swiglu(
                    d_norm,
                    lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.exl3_suh, lw.ffn_gate_exps.exl3_svh,
                    lw.ffn_gate_exps.exl3_bits_x2, lw.ffn_gate_exps.group_stride_bytes,
                    lw.ffn_up_exps.ptr, lw.ffn_up_exps.exl3_suh, lw.ffn_up_exps.exl3_svh,
                    lw.ffn_up_exps.exl3_bits_x2, lw.ffn_up_exps.group_stride_bytes,
                    d_topk_ids, d_xh, d_moe_act,
                    N_tot, (uint32_t)cfg.num_experts_per_tok, lw.ffn_gate_exps.rows, D,
                    lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, cfg.swiglu_clamp_exp, stream,
                    d_moe_gtmp, d_moe_utmp, lw.ffn_gate_exps.exl3_n_major);
                rocm_exl3::launch_exl3_moe_down_accum(
                    d_moe_act,
                    lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
                    lw.ffn_down_exps.exl3_bits_x2, lw.ffn_down_exps.group_stride_bytes,
                    d_topk_ids, d_topk_w, d_xh, d_sub,
                    N_tot, (uint32_t)cfg.num_experts_per_tok, D, lw.ffn_down_exps.cols,
                    lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, stream,
                    lw.ffn_down_exps.exl3_n_major, true);
                if (lw.shexp_gate.valid() && lw.shexp_up.valid() && lw.shexp_down.valid()) {
                    rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                        d_norm,
                        lw.shexp_gate.ptr, lw.shexp_gate.exl3_suh, lw.shexp_gate.exl3_svh, lw.shexp_gate.exl3_bits_x2,
                        lw.shexp_up.ptr, lw.shexp_up.exl3_suh, lw.shexp_up.exl3_svh, lw.shexp_up.exl3_bits_x2,
                        d_xh, d_shexp_g, d_shexp_u, d_shexp_act,
                        N_tot, lw.shexp_gate.rows, D, cfg.swiglu_clamp_shexp, stream,
                        lw.shexp_gate.exl3_n_major);
                    run_linear(lw.shexp_down, d_shexp_act, d_shexp_out, N_tot);
                    rocm_ds41::launch_add_f32(d_sub, d_shexp_out, N_tot * D, stream);
                }
            }
            rocm_ds41::launch_hc_post_bf16(d_sub, sa, d_hc_post, d_hc_comb, sb, N_tot, D, hc, stream);
            std::swap(sa, sb);
        }

        rocm_ds41::launch_hc_pre_bf16(sa, d_hc_pre_ffn, d_hidden, N_tot, D, hc, stream);
        rocm_ds41::launch_rmsnorm(d_hidden, output_norm, d_norm, N_tot, D, cfg.rms_norm_eps, stream);
        run_linear(lm_head, d_norm, d_logits, N_tot);
        rocm_ds41::launch_argmax_batch(d_logits, d_argmax, N_tot, (uint32_t)cfg.vocab_size, stream);
    }

    bool can_capture_batched_graph(uint32_t N_tot) const {
        if (N_tot > 96u) return false;
        if (N_tot < 64u) return true;
        for (const auto& lw : layers) {
            if (lw.ffn_gate_dense.valid()) continue;
            if (lw.ffn_gate_exps.exl3_bits_x2 != lw.ffn_up_exps.exl3_bits_x2 ||
                lw.ffn_gate_exps.e_count > 512u ||
                (lw.ffn_gate_exps.rows & 127u) != 0u || (lw.ffn_gate_exps.cols & 127u) != 0u ||
                (lw.ffn_down_exps.rows & 127u) != 0u || (lw.ffn_down_exps.cols & 127u) != 0u) {
                return false;
            }
        }
        return true;
    }

    bool can_capture_dspark_batch_graph(uint32_t N_tot) const {
        if (N_tot > 96u) return false;
        if (N_tot < 64u) return true;
        for (const auto& dl : dspark_layers) {
            if (dl.ffn_gate_exps.exl3_bits_x2 != dl.ffn_up_exps.exl3_bits_x2 ||
                dl.ffn_gate_exps.e_count > 512u ||
                (dl.ffn_gate_exps.rows & 127u) != 0u || (dl.ffn_gate_exps.cols & 127u) != 0u ||
                (dl.ffn_down_exps.rows & 127u) != 0u || (dl.ffn_down_exps.cols & 127u) != 0u) {
                return false;
            }
        }
        return true;
    }

    void run_batched_forward(const DeepSeekConfig& cfg,
                             const int32_t* h_toks, const int32_t* h_slots,
                             const int32_t* h_pos, const int32_t* h_tap_rows,
                             uint32_t N_tot, float router_top_p, int router_min_k,
                             bool allow_graph) {
        invalidate_graphs_if_scratch_changed();
        hip_check(hipMemcpyAsync(d_tokens, h_toks, (size_t)N_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream), "bg_tok");
        hip_check(hipMemcpyAsync(d_batch_slots, h_slots, (size_t)N_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream), "bg_slot");
        hip_check(hipMemcpyAsync(d_batch_pos, h_pos, (size_t)N_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream), "bg_pos");
        hip_check(hipMemcpyAsync(d_batch_tap_rows, h_tap_rows, (size_t)N_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream), "bg_trow");

        if (allow_graph && can_capture_batched_graph(N_tot)) {
            int key = (int)N_tot;
            auto it = batch_graphs.find(key);
            if (it != batch_graphs.end() && it->second) {
                hip_check(hipGraphLaunch(it->second, stream), "batch_hipGraphLaunch");
                return;
            }
            if (batch_graph_warmup[key] == 0) {
                run_batched_forward_body(cfg, N_tot, router_top_p, router_min_k);
                invalidate_graphs_if_scratch_changed();
                batch_graph_warmup[key] = 1;
                return;
            }
            hipGraph_t graph = nullptr;
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "batch_beginCapture");
            run_batched_forward_body(cfg, N_tot, router_top_p, router_min_k);
            hip_check(hipStreamEndCapture(stream, &graph), "batch_endCapture");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "batch_instantiate");
            (void)hipGraphDestroy(graph);
            batch_graphs[key] = exec;
            decode_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            decode_graph_ds41_gen = rocm_ds41::get_ds41_rocm_scratch_generation();
            hip_check(hipGraphLaunch(exec, stream), "batch_hipGraphLaunch_first");
            return;
        }
        run_batched_forward_body(cfg, N_tot, router_top_p, router_min_k);
    }

    void dispatch_forward_rows(const DeepSeekConfig& cfg, EngramTable& engram,
                               const int32_t* h_tokens, int T, int start_pos, int slot_id,
                               float router_top_p, int router_min_k, bool compute_logits,
                               bool encoder_only, int suffix_origin, bool do_profile = false) {
        if (comm.tp_size > 1 && comm.tp_rank == 0) {
            int32_t hdr[6] = {T, start_pos, slot_id, compute_logits ? 1 : 0, encoder_only ? 1 : 0, suffix_origin};
            comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
            comm.ctrl.broadcast_bytes(h_tokens, (size_t)T * sizeof(int32_t));
        }
        run_forward_rows(cfg, engram, h_tokens, T, start_pos, slot_id, router_top_p, router_min_k,
                         compute_logits, encoder_only, suffix_origin, do_profile);
    }
};

DeepSeekV41Model::DeepSeekV41Model() : impl_(std::make_unique<Impl>()) {}
DeepSeekV41Model::~DeepSeekV41Model() = default;

void DeepSeekV41Model::load_tokenizer(Tokenizer& tok) const {
    if (!impl_->loaded_path.empty()) {
        tok.load(impl_->loaded_path + "/tokenizer.json");
        tok.configure_deepseek_format();
    }
}

void DeepSeekV41Model::load(const std::string& model_path, int max_seq, int max_chunk, int n_slots) {
    const auto load_t0 = std::chrono::steady_clock::now();
    namespace fs = std::filesystem;
    if (!fs::is_directory(model_path)) {
        throw std::runtime_error("ROCm DeepSeek-V4.1 backend requires an EXL3 safetensors directory: " + model_path);
    }
    impl_->loaded_path = model_path;
    impl_->max_seq = max_seq;
    impl_->max_chunk = max_chunk;
    impl_->n_slots = std::max(1, n_slots);
    max_slots = impl_->n_slots;
    max_batch_tokens = max_chunk;
    max_seq_len = max_seq;
    max_blocks_per_seq = (max_seq + 15) / 16;
    num_kv_blocks = max_slots * max_blocks_per_seq;

    {
        std::ifstream cf(fs::path(model_path) / "config.json");
        if (!cf) throw std::runtime_error("Missing config.json in " + model_path);
        std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
        cfg = DeepSeekConfig::from_hf_json(json::parse(text));
    }
    if (!deepseek_v41_rocm_validate_config(cfg)) {
        throw std::runtime_error("Invalid DeepSeek-V4.1 config for ROCm backend");
    }
    impl_->kv_ring_cap = deepseek_v41_rocm_kv_ring_cap(cfg.sliding_window, max_chunk, max_seq);
    int max_comp_ratio = 1;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        max_comp_ratio = std::max(max_comp_ratio, cfg.compress_ratio_for(l));
    }
    int raw_need = max_chunk + max_comp_ratio + 64;
    int raw_aligned = ((raw_need + max_comp_ratio - 1) / max_comp_ratio) * max_comp_ratio;
    impl_->raw_ring_cap = std::min(max_seq, std::max(raw_aligned, max_comp_ratio));
    impl_->comp_stop_layer = deepseek_v41_comp_stop_layer(cfg);

    if (tp_size > 1) {
        hip_check(hipSetDevice(tp_rank), "hipSetDevice");
        impl_->comm.init(tp_size, tp_rank, tp_master);
    }
    hip_check(hipStreamCreate(&impl_->stream), "hipStreamCreate");
    impl_->ep_plan = deepseek_v41_rocm_ep_plan(cfg.n_routed_experts, tp_size, tp_rank);

    ShardedSafetensors st;
    st.open_dir(model_path);

    if (!engram_path.empty()) {
        engram.open(engram_path, 131072);
        if (engram.is_safetensors()) {
            cfg.load_engram_meta_from_dir(engram_path, model_path);
        } else {
            cfg.load_engram_meta_from_gguf(engram.gguf());
        }
        impl_->has_engram = true;
    }

    impl_->tok_embd = impl_->load_st_dense(st, "embed.weight");
    impl_->output_norm = impl_->load_st_f32(st, "norm.weight");
    impl_->lm_head = impl_->load_st_exl3_or_dense(st, "head");

    impl_->layers.resize((size_t)cfg.num_hidden_layers);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = impl_->layers[(size_t)l];
        std::string p = "layers." + std::to_string(l) + ".";
        lw.attn_norm = impl_->load_st_f32(st, p + "attn_norm.weight");
        if (st.has(p + "attn.attn_sink")) lw.attn_sinks = impl_->load_st_f32(st, p + "attn.attn_sink");
        lw.wq_a = impl_->load_st_exl3_or_dense(st, p + "attn.wq_a");
        lw.q_norm = impl_->load_st_f32(st, p + "attn.q_norm.weight");
        lw.wq_b = impl_->load_st_exl3_or_dense(st, p + "attn.wq_b");
        lw.wkv = impl_->load_st_exl3_or_dense(st, p + "attn.wkv");
        lw.kv_norm = impl_->load_st_f32(st, p + "attn.kv_norm.weight");
        if (st.has(p + "attn.wo_a.slice.0.trellis")) {
            lw.wo_a = impl_->load_st_exl3_groups(st, p + "attn.wo_a.slice.", "",
                                                 (uint32_t)std::max(1, cfg.o_group_count),
                                                 0u, (uint32_t)std::max(1, cfg.o_group_count));
        } else {
            lw.wo_a = impl_->load_st_exl3_or_dense(st, p + "attn.wo_a");
        }
        lw.wo_b = impl_->load_st_exl3_or_dense(st, p + "attn.wo_b");

        lw.hc_attn_fn = impl_->load_st_dense(st, p + "hc_attn_fn");
        lw.hc_attn_base = impl_->load_st_f32(st, p + "hc_attn_base");
        lw.hc_attn_scale = impl_->load_st_f32(st, p + "hc_attn_scale");
        lw.hc_ffn_fn = impl_->load_st_dense(st, p + "hc_ffn_fn");
        lw.hc_ffn_base = impl_->load_st_f32(st, p + "hc_ffn_base");
        lw.hc_ffn_scale = impl_->load_st_f32(st, p + "hc_ffn_scale");

        int ratio = cfg.compress_ratio_for(l);
        if (ratio > 0 && l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] == l) {
            lw.comp_wkv = impl_->load_st_exl3_or_dense(st, p + "attn.compressor.wkv");
            lw.comp_norm = impl_->load_st_f32(st, p + "attn.compressor.norm.weight");
            if (ratio > 1) lw.comp_wgate = impl_->load_st_exl3_or_dense(st, p + "attn.compressor.wgate");
            lw.idx_k = impl_->load_st_exl3_or_dense(st, p + "attn.indexer.wk");
            lw.idx_k_norm = impl_->load_st_f32(st, p + "attn.indexer.k_norm.weight");
        }
        if (ratio > 0 && l < (int)cfg.topk_src.size() && cfg.topk_src[(size_t)l] == l) {
            lw.idx_q_b = impl_->load_st_exl3_or_dense(st, p + "attn.indexer.wq_b");
            lw.idx_proj = impl_->load_st_dense(st, p + "attn.indexer.weights_proj.weight");
        }

        if (impl_->has_engram && cfg.engram_index(l) >= 0) {
            lw.engram_kv = impl_->load_st_exl3_or_dense(st, p + "engram.wkv");
            lw.engram_gate = impl_->load_st_engram_gate(st, p + "engram.k_weight", p + "engram.q_weight");
        }

        lw.ffn_norm = impl_->load_st_f32(st, p + "ffn_norm.weight");
        if (st.has(p + "ffn.w1.trellis")) {
            lw.ffn_gate_dense = impl_->load_st_exl3(st, p + "ffn.w1");
            lw.ffn_up_dense = impl_->load_st_exl3(st, p + "ffn.w3");
            lw.ffn_down_dense = impl_->load_st_exl3(st, p + "ffn.w2");
        } else {
            lw.router_w = impl_->load_st_dense(st, p + "ffn.gate.weight");
            if (st.has(p + "ffn.gate.bias")) {
                lw.router_bias = impl_->load_st_f32(st, p + "ffn.gate.bias");
            }
            if (cfg.has_vision && !disable_vision && st.has(p + "ffn.gate.bias_vl")) {
                lw.router_bias_vl = impl_->load_st_f32(st, p + "ffn.gate.bias_vl");
            }
            lw.ffn_gate_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w1",
                                                          (uint32_t)cfg.n_routed_experts,
                                                          (uint32_t)impl_->ep_plan.e_start,
                                                          (uint32_t)impl_->ep_plan.e_count);
            lw.ffn_up_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w3",
                                                        (uint32_t)cfg.n_routed_experts,
                                                        (uint32_t)impl_->ep_plan.e_start,
                                                        (uint32_t)impl_->ep_plan.e_count);
            lw.ffn_down_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w2",
                                                          (uint32_t)cfg.n_routed_experts,
                                                          (uint32_t)impl_->ep_plan.e_start,
                                                          (uint32_t)impl_->ep_plan.e_count);
            if (st.has(p + "ffn.shared_experts.w1.trellis")) {
                lw.shexp_gate = impl_->load_st_exl3(st, p + "ffn.shared_experts.w1");
                lw.shexp_up = impl_->load_st_exl3(st, p + "ffn.shared_experts.w3");
                lw.shexp_down = impl_->load_st_exl3(st, p + "ffn.shared_experts.w2");
            }
        }
    }

    if (!dspine2_dir.empty()) {
        dspine2_cfg = DSpine2Config::load_from_dir(dspine2_dir);
        std::string ds_err;
        if (!dspine2_cfg.validate(ds_err)) {
            throw std::runtime_error(ds_err);
        }
        dspine2_loaded = true;
        fprintf(stderr, "[warpgrid] DeepSeek-V4.1 ROCm DSpine2 checkpoint config validated (stages=%d block=%d gamma=%d zero_draft_kv=%d global_kv=%d qsp_hops=%zu); GPU kernel runtime execution not yet enabled, falling back to target decode\n",
                dspine2_cfg.num_layers, dspine2_cfg.block_size, dspine2_cfg.num_proposals,
                dspine2_cfg.zero_draft_kv ? 1 : 0, dspine2_cfg.global_kv_layer,
                dspine2_cfg.qsp_hop_layers.size());
        draft_k = 0;
    }

    if (dspine2_dir.empty() && draft_k > 0 && st.has("mtp.0.main_proj.trellis")) {
        impl_->has_dspark = true;
        impl_->dspark_swa = cfg.sliding_window;
        impl_->dspark_n_experts = 128;
        impl_->dspark_top_k = 3;
        impl_->dspark_block_size = 5;
        impl_->dspark_mask_tok = 128799;
        impl_->dspark_main_proj = impl_->load_st_exl3(st, "mtp.0.main_proj");
        impl_->dspark_n_taps = 3;
        impl_->dspark_tap_layers = {
            std::max(0, cfg.num_hidden_layers - 3),
            std::max(0, cfg.num_hidden_layers - 2),
            std::max(0, cfg.num_hidden_layers - 1)
        };
        impl_->dspark_enc_norm = impl_->load_st_f32(st, "mtp.0.main_norm.weight");
        impl_->dspark_output_norm = impl_->load_st_f32(st, "mtp.2.norm.weight");
        const char* mw1 = st.has("mtp.2.markov_head.embed.weight")
            ? "mtp.2.markov_head.embed.weight"
            : "mtp.2.markov_head.markov_w1.weight";
        const char* mw2 = st.has("mtp.2.markov_head.head.weight")
            ? "mtp.2.markov_head.head.weight"
            : "mtp.2.markov_head.markov_w2.weight";
        if (st.has(mw1) && st.has(mw2)) {
            impl_->dspark_markov_w1 = impl_->load_st_dense(st, mw1);
            impl_->dspark_markov_w2 = impl_->load_st_dense(st, mw2);
            impl_->dspark_markov_rank = (int)impl_->dspark_markov_w1.cols;
        }
        impl_->dspark_layers.resize(3);
        impl_->dspark_kv_rings.resize(3, nullptr);
        for (int il = 0; il < 3; ++il) {
            std::string p = "mtp." + std::to_string(il) + ".";
            auto& dl = impl_->dspark_layers[(size_t)il];
            dl.attn_norm = impl_->load_st_f32(st, p + "attn_norm.weight");
            dl.attn_sinks = impl_->load_st_f32(st, p + "attn.attn_sink");
            dl.wq_a = impl_->load_st_exl3_or_dense(st, p + "attn.wq_a");
            dl.q_norm = impl_->load_st_f32(st, p + "attn.q_norm.weight");
            dl.wq_b = impl_->load_st_exl3_or_dense(st, p + "attn.wq_b");
            dl.wkv = impl_->load_st_exl3_or_dense(st, p + "attn.wkv");
            dl.kv_norm = impl_->load_st_f32(st, p + "attn.kv_norm.weight");
            if (cfg.o_group_count > 1 && st.has(p + "attn.wo_a.slice.0.trellis")) {
                dl.wo_a = impl_->load_st_exl3_groups(st, p + "attn.wo_a.slice.", "",
                                                     (uint32_t)cfg.o_group_count, 0u, (uint32_t)cfg.o_group_count);
            } else {
                dl.wo_a = impl_->load_st_exl3_or_dense(st, p + "attn.wo_a");
            }
            dl.wo_b = impl_->load_st_exl3_or_dense(st, p + "attn.wo_b");
            dl.hc_attn_fn = impl_->load_st_dense(st, p + "hc_attn_fn");
            dl.hc_attn_base = impl_->load_st_f32(st, p + "hc_attn_base");
            dl.hc_attn_scale = impl_->load_st_f32(st, p + "hc_attn_scale");
            dl.hc_ffn_fn = impl_->load_st_dense(st, p + "hc_ffn_fn");
            dl.hc_ffn_base = impl_->load_st_f32(st, p + "hc_ffn_base");
            dl.hc_ffn_scale = impl_->load_st_f32(st, p + "hc_ffn_scale");
            dl.ffn_norm = impl_->load_st_f32(st, p + "ffn_norm.weight");
            dl.router_w = impl_->load_st_dense(st, p + "ffn.gate.weight");
            dl.router_bias = impl_->load_st_f32(st, p + "ffn.gate.bias");
            dl.ffn_gate_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w1",
                                                          (uint32_t)impl_->dspark_n_experts, 0u,
                                                          (uint32_t)impl_->dspark_n_experts);
            dl.ffn_up_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w3",
                                                        (uint32_t)impl_->dspark_n_experts, 0u,
                                                        (uint32_t)impl_->dspark_n_experts);
            dl.ffn_down_exps = impl_->load_st_exl3_groups(st, p + "ffn.experts.", ".w2",
                                                          (uint32_t)impl_->dspark_n_experts, 0u,
                                                          (uint32_t)impl_->dspark_n_experts);
            if (st.has(p + "ffn.shared_experts.w1.trellis")) {
                dl.shexp_gate = impl_->load_st_exl3(st, p + "ffn.shared_experts.w1");
                dl.shexp_up = impl_->load_st_exl3(st, p + "ffn.shared_experts.w3");
                dl.shexp_down = impl_->load_st_exl3(st, p + "ffn.shared_experts.w2");
            }
        }
    }

    const size_t Tmax = (size_t)std::max(1, max_chunk);
    const size_t D = (size_t)cfg.hidden_size;
    const size_t hc = (size_t)cfg.hc_mult;
    const size_t H = (size_t)cfg.num_attention_heads;
    const size_t HD = (size_t)cfg.head_dim;
    const size_t E = (size_t)cfg.n_routed_experts;
    const size_t Ktop = (size_t)cfg.num_experts_per_tok;
    const size_t Ie = (size_t)cfg.expert_intermediate_size;
    const size_t Ish = (size_t)std::max(cfg.ffn_intermediate_size, cfg.expert_intermediate_size);

    impl_->d_tokens = impl_->alloc_dev<int32_t>(Tmax);
    impl_->d_pos = impl_->alloc_dev<int32_t>(1);
    impl_->d_image_mask = impl_->alloc_dev<uint8_t>(Tmax);
    impl_->d_batch_slots = impl_->alloc_dev<int32_t>(Tmax);
    impl_->d_batch_pos = impl_->alloc_dev<int32_t>(Tmax);
    impl_->d_batch_tap_rows = impl_->alloc_dev<int32_t>(Tmax);
    impl_->d_embed = impl_->alloc_dev<float>(Tmax * D);
    impl_->d_streams = impl_->alloc_dev<uint16_t>(Tmax * hc * D);
    impl_->d_streams_alt = impl_->alloc_dev<uint16_t>(Tmax * hc * D);
    impl_->d_inv_rms = impl_->alloc_dev<float>(Tmax);
    impl_->d_hc_raw = impl_->alloc_dev<float>(Tmax * (2u * hc + hc * hc));
    impl_->d_hc_pre_attn = impl_->alloc_dev<float>(Tmax * hc);
    impl_->d_hc_pre_ffn = impl_->alloc_dev<float>(Tmax * hc);
    impl_->d_hc_post = impl_->alloc_dev<float>(Tmax * hc);
    impl_->d_hc_comb = impl_->alloc_dev<float>(Tmax * hc * hc);
    impl_->d_hidden = impl_->alloc_dev<float>(Tmax * D);
    impl_->d_norm = impl_->alloc_dev<float>(Tmax * D);
    impl_->d_qa = impl_->alloc_dev<float>(Tmax * (size_t)cfg.q_lora_rank);
    impl_->d_q = impl_->alloc_dev<float>(Tmax * H * HD);
    impl_->d_kv = impl_->alloc_dev<float>(Tmax * HD);
    impl_->d_comp_tmp_kv = impl_->alloc_dev<float>(Tmax * HD);
    impl_->d_comp_tmp_score = impl_->alloc_dev<float>(Tmax * HD);
    impl_->d_idx_k_tmp = impl_->alloc_dev<float>(Tmax * (size_t)cfg.index_head_dim);
    impl_->d_attn_out = impl_->alloc_dev<float>(Tmax * H * HD);
    impl_->d_wo_mid = impl_->alloc_dev<float>(Tmax * (size_t)cfg.o_group_count * (size_t)cfg.o_lora_rank);
    impl_->d_sub = impl_->alloc_dev<float>(Tmax * D);
    impl_->d_xh = impl_->alloc_dev<float>(Tmax * std::max({D, H * HD, Ktop * std::max(D, Ie), Ish}));
    impl_->d_router_logits = impl_->alloc_dev<float>(Tmax * E);
    impl_->d_topk_ids = impl_->alloc_dev<int32_t>(Tmax * Ktop);
    impl_->d_topk_w = impl_->alloc_dev<float>(Tmax * Ktop);
    impl_->d_moe_act = impl_->alloc_dev<float>(Tmax * Ktop * Ie);
    impl_->d_moe_gtmp = impl_->alloc_dev<float>(Tmax * Ktop * Ie);
    impl_->d_moe_utmp = impl_->alloc_dev<float>(Tmax * Ktop * Ie);
    impl_->d_shexp_g = impl_->alloc_dev<float>(Tmax * Ish);
    impl_->d_shexp_u = impl_->alloc_dev<float>(Tmax * Ish);
    impl_->d_shexp_act = impl_->alloc_dev<float>(Tmax * Ish);
    impl_->d_shexp_out = impl_->alloc_dev<float>(Tmax * D);
    if (impl_->has_engram) {
        size_t ple_dim = (size_t)std::max(1, cfg.ple_n_heads * cfg.ple_head_dim);
        impl_->d_engram_in = impl_->alloc_dev<float>(Tmax * ple_dim);
        impl_->d_engram_kv = impl_->alloc_dev<float>(Tmax * (hc + 1u) * D);
    }
    impl_->d_idx_q = impl_->alloc_dev<float>(Tmax * (size_t)cfg.index_head_count * (size_t)cfg.index_head_dim);
    impl_->d_idx_w = impl_->alloc_dev<float>(Tmax * (size_t)cfg.index_head_count);
    impl_->d_idx_scores = impl_->alloc_dev<float>(Tmax * (size_t)max_seq);
    impl_->d_logits = impl_->alloc_dev<float>(Tmax * (size_t)cfg.vocab_size);
    impl_->d_argmax = impl_->alloc_dev<int32_t>(Tmax);
    if (impl_->has_dspark) {
        int ds_bcap = std::max(1, std::min(impl_->n_slots, 32));
        impl_->dspark_batch_cap = ds_bcap;
        impl_->d_taps = impl_->alloc_dev<float>(Tmax * (size_t)impl_->dspark_n_taps * D);
        impl_->d_dspark_inp_g = impl_->alloc_dev<float>(Tmax * D);
        impl_->d_dspark_logits_blk = impl_->alloc_dev<float>(8u * (size_t)cfg.vocab_size);
        impl_->d_dspark_markov_logits = impl_->alloc_dev<float>((size_t)ds_bcap * (size_t)cfg.vocab_size);
        impl_->d_dspark_markov_toks = impl_->alloc_dev<int32_t>((size_t)ds_bcap * 8u);
        impl_->d_dspark_batch_slots = impl_->alloc_dev<int32_t>((size_t)ds_bcap);
        impl_->d_dspark_batch_anchor_pos = impl_->alloc_dev<int32_t>((size_t)ds_bcap);
        size_t ring_elems = (size_t)impl_->n_slots * (size_t)impl_->dspark_swa * HD;
        for (int il = 0; il < (int)impl_->dspark_kv_rings.size(); ++il) {
            impl_->dspark_kv_rings[(size_t)il] = impl_->alloc_dev<float>(ring_elems);
        }
    }

    impl_->slots.resize((size_t)impl_->n_slots);
    for (int s = 0; s < impl_->n_slots; ++s) {
        auto& sc = impl_->slots[(size_t)s];
        sc.kv_f16.assign((size_t)cfg.num_hidden_layers, nullptr);
        sc.comp_kv_f16.assign((size_t)cfg.num_hidden_layers, nullptr);
        sc.comp_ik_f16.assign((size_t)cfg.num_hidden_layers, nullptr);
        sc.raw_comp_kv.assign((size_t)cfg.num_hidden_layers, nullptr);
        sc.raw_comp_score.assign((size_t)cfg.num_hidden_layers, nullptr);
        sc.topk_sel.assign((size_t)cfg.num_hidden_layers, nullptr);
        if (impl_->has_dspark) {
            sc.d_taps = impl_->alloc_dev<float>(Tmax * (size_t)impl_->dspark_n_taps * D);
        }
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            sc.kv_f16[(size_t)l] = impl_->alloc_dev<uint16_t>((size_t)impl_->kv_ring_cap * HD);
            int r = cfg.compress_ratio_for(l);
            int src_kv_l = (l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] >= 0) ? cfg.kv_src[(size_t)l] : l;
            if (r > 0 && src_kv_l == l) {
                size_t n_comp = (size_t)((max_seq + r - 1) / r);
                sc.comp_kv_f16[(size_t)l] = impl_->alloc_dev<uint16_t>(n_comp * HD);
                sc.comp_ik_f16[(size_t)l] = impl_->alloc_dev<uint16_t>(n_comp * (size_t)cfg.index_head_dim);
                sc.raw_comp_kv[(size_t)l] = impl_->alloc_dev<float>((size_t)impl_->raw_ring_cap * HD);
                if (r > 1) sc.raw_comp_score[(size_t)l] = impl_->alloc_dev<float>((size_t)impl_->raw_ring_cap * HD);
            }
            int topk_l = (l < (int)cfg.topk_src.size() && cfg.topk_src[(size_t)l] >= 0) ? cfg.topk_src[(size_t)l] : l;
            if (r > 0 && topk_l == l) {
                sc.topk_sel[(size_t)l] = impl_->alloc_dev<int32_t>(Tmax * (size_t)cfg.index_topk);
            }
        }
    }

    impl_->d_kv_ptrs.assign((size_t)cfg.num_hidden_layers, nullptr);
    impl_->d_comp_kv_ptrs.assign((size_t)cfg.num_hidden_layers, nullptr);
    impl_->d_comp_ik_ptrs.assign((size_t)cfg.num_hidden_layers, nullptr);
    impl_->d_raw_comp_kv_ptrs.assign((size_t)cfg.num_hidden_layers, nullptr);
    impl_->d_raw_comp_score_ptrs.assign((size_t)cfg.num_hidden_layers, nullptr);
    impl_->d_batch_topk_sel.assign((size_t)cfg.num_hidden_layers, nullptr);
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        std::vector<uint16_t*> h_kv((size_t)impl_->n_slots);
        for (int s = 0; s < impl_->n_slots; ++s) h_kv[(size_t)s] = impl_->slots[(size_t)s].kv_f16[(size_t)l];
        impl_->d_kv_ptrs[(size_t)l] = impl_->alloc_dev<uint16_t*>((size_t)impl_->n_slots);
        hip_check(hipMemcpy(impl_->d_kv_ptrs[(size_t)l], h_kv.data(), (size_t)impl_->n_slots * sizeof(uint16_t*), hipMemcpyHostToDevice), "kv_ptrs");

        int r = cfg.compress_ratio_for(l);
        int src_kv_l = (l < (int)cfg.kv_src.size() && cfg.kv_src[(size_t)l] >= 0) ? cfg.kv_src[(size_t)l] : l;
        if (r > 0 && src_kv_l == l) {
            std::vector<uint16_t*> h_ckv((size_t)impl_->n_slots), h_cik((size_t)impl_->n_slots);
            std::vector<float*> h_rkv((size_t)impl_->n_slots), h_rsc((size_t)impl_->n_slots);
            for (int s = 0; s < impl_->n_slots; ++s) {
                h_ckv[(size_t)s] = impl_->slots[(size_t)s].comp_kv_f16[(size_t)l];
                h_cik[(size_t)s] = impl_->slots[(size_t)s].comp_ik_f16[(size_t)l];
                h_rkv[(size_t)s] = impl_->slots[(size_t)s].raw_comp_kv[(size_t)l];
                h_rsc[(size_t)s] = impl_->slots[(size_t)s].raw_comp_score[(size_t)l];
            }
            impl_->d_comp_kv_ptrs[(size_t)l] = impl_->alloc_dev<uint16_t*>((size_t)impl_->n_slots);
            impl_->d_comp_ik_ptrs[(size_t)l] = impl_->alloc_dev<uint16_t*>((size_t)impl_->n_slots);
            impl_->d_raw_comp_kv_ptrs[(size_t)l] = impl_->alloc_dev<float*>((size_t)impl_->n_slots);
            hip_check(hipMemcpy(impl_->d_comp_kv_ptrs[(size_t)l], h_ckv.data(), (size_t)impl_->n_slots * sizeof(uint16_t*), hipMemcpyHostToDevice), "ckv_ptrs");
            hip_check(hipMemcpy(impl_->d_comp_ik_ptrs[(size_t)l], h_cik.data(), (size_t)impl_->n_slots * sizeof(uint16_t*), hipMemcpyHostToDevice), "cik_ptrs");
            hip_check(hipMemcpy(impl_->d_raw_comp_kv_ptrs[(size_t)l], h_rkv.data(), (size_t)impl_->n_slots * sizeof(float*), hipMemcpyHostToDevice), "rkv_ptrs");
            if (r > 1) {
                impl_->d_raw_comp_score_ptrs[(size_t)l] = impl_->alloc_dev<float*>((size_t)impl_->n_slots);
                hip_check(hipMemcpy(impl_->d_raw_comp_score_ptrs[(size_t)l], h_rsc.data(), (size_t)impl_->n_slots * sizeof(float*), hipMemcpyHostToDevice), "rsc_ptrs");
            }
        }
        int topk_l = (l < (int)cfg.topk_src.size() && cfg.topk_src[(size_t)l] >= 0) ? cfg.topk_src[(size_t)l] : l;
        if (r > 0 && topk_l == l) {
            impl_->d_batch_topk_sel[(size_t)l] = impl_->alloc_dev<int32_t>(Tmax * (size_t)cfg.index_topk);
        }
    }
    if (impl_->has_dspark) {
        std::vector<float*> h_tp((size_t)impl_->n_slots);
        for (int s = 0; s < impl_->n_slots; ++s) h_tp[(size_t)s] = impl_->slots[(size_t)s].d_taps;
        impl_->d_taps_ptrs = impl_->alloc_dev<float*>((size_t)impl_->n_slots);
        hip_check(hipMemcpy(impl_->d_taps_ptrs, h_tp.data(), (size_t)impl_->n_slots * sizeof(float*), hipMemcpyHostToDevice), "taps_ptrs");
    }

    impl_->slot_vision.resize((size_t)impl_->n_slots);
    impl_->load_vision(st, cfg, disable_vision, tp_size, tp_rank);

    uint64_t fp = 0xcbf29ce484222325ULL;
    auto mix = [&](uint64_t v) { fp ^= v; fp *= 0x100000001b3ULL; };
    mix((uint64_t)cfg.num_hidden_layers);
    mix((uint64_t)cfg.n_routed_experts);
    mix((uint64_t)cfg.hidden_size);
    mix((uint64_t)cfg.vocab_size);
    impl_->fingerprint = fp;
    impl_->model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count();
    int dev_idx = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev_idx) == hipSuccess && hipGetDeviceProperties(&prop, dev_idx) == hipSuccess) {
        impl_->gpu_name = prop.name;
        impl_->vram_total_mib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
        int is_int = 0;
        (void)hipDeviceGetAttribute(&is_int, hipDeviceAttributeIntegrated, dev_idx);
        impl_->unified_memory = (is_int != 0);
    }
}

void DeepSeekV41Model::run_tp_worker() {
    while (true) {
        int32_t hdr[6] = {0, 0, 0, 0, 0, 0};
        impl_->comm.ctrl.recv_bytes(hdr, sizeof(hdr));
        if (hdr[0] == 0) break;
        if (hdr[0] == -1) {
            impl_->clear_slot_vision_local(hdr[2]);
            continue;
        }
        if (hdr[0] == -2) {
            int n_toks = hdr[1];
            int slot_id = hdr[2];
            std::vector<int32_t> positions((size_t)n_toks);
            std::vector<uint16_t> h_embeds((size_t)n_toks * (size_t)cfg.hidden_size);
            if (n_toks > 0) {
                impl_->comm.ctrl.recv_bytes(positions.data(), (size_t)n_toks * sizeof(int32_t));
                impl_->comm.ctrl.recv_bytes(h_embeds.data(), h_embeds.size() * sizeof(uint16_t));
            }
            impl_->set_slot_vision_local(slot_id, positions.data(), h_embeds.data(), n_toks, cfg.hidden_size, false);
            continue;
        }
        if (hdr[0] < 0) break;
        int T = hdr[0], start_pos = hdr[1], slot_id = hdr[2];
        bool compute_logits = hdr[3] != 0;
        bool encoder_only = hdr[4] != 0;
        int suffix_origin = hdr[5];
        std::vector<int32_t> toks((size_t)T);
        impl_->comm.ctrl.recv_bytes(toks.data(), (size_t)T * sizeof(int32_t));
        impl_->run_forward_rows(cfg, engram, toks.data(), T, start_pos, slot_id, router_top_p, router_min_k,
                                compute_logits, encoder_only, suffix_origin);
    }
}

void DeepSeekV41Model::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)impl_->slots.size()) return;
    auto& sc = impl_->slots[(size_t)slot_id];
    sc.token_hist.clear();
    sc.valid_len = 0;
    sc.last_taps_start_pos = 0;
    sc.last_taps_len = 0;
    clear_slot_vision(slot_id);
    reset_dspark_cache(slot_id);
}

void DeepSeekV41Model::set_slot_block_table(int, const int32_t*, int) {}
void DeepSeekV41Model::save_boundary_snapshot(int, int) {}
void DeepSeekV41Model::restore_boundary_snapshot(int, int) {}
bool DeepSeekV41Model::has_vision() const {
    return impl_ && impl_->vision.loaded;
}

DeepSeekVisionPreprocessSpec DeepSeekV41Model::vision_preprocess_spec() const {
    DeepSeekVisionPreprocessSpec spec{};
    spec.patch_size = cfg.vision_patch_size;
    spec.downsample_ratio = cfg.vision_downsample_ratio;
    spec.max_image_tokens = cfg.vision_max_image_tokens;
    spec.min_pixels = cfg.vision_min_pixels;
    spec.max_wh_ratio = cfg.vision_max_wh_ratio;
    return spec;
}

void DeepSeekV41Model::clear_slot_vision(int slot_id) {
    if (!impl_) return;
    if (tp_size > 1 && tp_rank == 0) {
        int32_t hdr[6] = {-1, 0, slot_id, 0, 0, 0};
        impl_->comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
    }
    impl_->clear_slot_vision_local(slot_id);
}

void DeepSeekV41Model::prepare_slot_vision(
    int slot_id,
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    if (!impl_ || !impl_->vision.loaded) {
        throw std::runtime_error("prepare_slot_vision: vision encoder not loaded");
    }
    if (slot_id < 0 || slot_id >= max_slots) {
        throw std::runtime_error("prepare_slot_vision: invalid slot_id");
    }
    if (images.empty()) {
        clear_slot_vision(slot_id);
        return;
    }

    int total_tokens = 0;
    for (const auto& img : images) total_tokens += img.num_tokens();
    std::vector<int32_t> positions;
    positions.reserve((size_t)total_tokens);
    for (size_t p = 0; p < prompt_ids.size(); ++p) {
        if (prompt_ids[p] == image_token_id) {
            positions.push_back((int32_t)p);
        }
    }
    if ((int)positions.size() != total_tokens) {
        throw std::runtime_error("prepare_slot_vision: image token count mismatch");
    }

    const int text_D = cfg.hidden_size;
    auto& sv = impl_->slot_vision[(size_t)slot_id];
    if (total_tokens > sv.cap_tokens) {
        sv.release();
        hip_check(hipMalloc(&sv.d_embeds_bf16, (size_t)total_tokens * (size_t)text_D * sizeof(uint16_t)), "slot_vision_embeds");
        hip_check(hipMalloc(&sv.d_positions, (size_t)total_tokens * sizeof(int32_t)), "slot_vision_pos");
        sv.cap_tokens = total_tokens;
    }
    sv.h_positions = positions;
    hip_check(hipMemcpyAsync(sv.d_positions, positions.data(), (size_t)total_tokens * sizeof(int32_t),
                             hipMemcpyHostToDevice, impl_->stream), "slot_vision_pos_h2d");

    int tok_off = 0;
    for (const auto& img : images) {
        impl_->encode_vision_image(img, sv.d_embeds_bf16 + (size_t)tok_off * (size_t)text_D);
        tok_off += img.num_tokens();
    }
    sv.n_tokens = total_tokens;

    if (tp_size > 1 && tp_rank == 0) {
        std::vector<uint16_t> h_embeds((size_t)total_tokens * (size_t)text_D);
        hip_check(hipMemcpyAsync(h_embeds.data(), sv.d_embeds_bf16,
                                 h_embeds.size() * sizeof(uint16_t), hipMemcpyDeviceToHost, impl_->stream), "slot_vision_d2h");
        hip_check(hipStreamSynchronize(impl_->stream), "slot_vision_d2h_sync");
        int32_t hdr[6] = {-2, total_tokens, slot_id, 0, 0, 0};
        impl_->comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
        impl_->comm.ctrl.broadcast_bytes(positions.data(), (size_t)total_tokens * sizeof(int32_t));
        impl_->comm.ctrl.broadcast_bytes(h_embeds.data(), h_embeds.size() * sizeof(uint16_t));
    }
}

void DeepSeekV41Model::reset_dspark_cache(int slot_id) {
    if (!impl_ || slot_id < 0 || slot_id >= impl_->n_slots) return;
    auto& sc = impl_->slots[(size_t)slot_id];
    sc.last_taps_start_pos = 0;
    sc.last_taps_len = 0;
    if (impl_->has_dspark && impl_->dspark_swa > 0) {
        size_t ds_slot_elems = (size_t)impl_->dspark_swa * (size_t)cfg.head_dim;
        for (float* r : impl_->dspark_kv_rings) {
            if (r) {
                hip_check(hipMemsetAsync(r + (size_t)slot_id * ds_slot_elems, 0,
                                         ds_slot_elems * sizeof(float), impl_->stream), "reset_dspark_kv");
            }
        }
        hip_check(hipStreamSynchronize(impl_->stream), "reset_dspark_sync");
    }
}

ModelBackend::SlotPrefixCacheInfo DeepSeekV41Model::slot_prefix_cache_info() const {
    return deepseek_v41_rocm_slot_prefix_cache_info(
        cfg, num_snapshots, impl_->kv_ring_cap, impl_->has_dspark, impl_->dspark_swa);
}

bool DeepSeekV41Model::supports_slot_state_spill() const { return false; }
uint64_t DeepSeekV41Model::slot_state_fingerprint() const { return impl_->fingerprint; }

void DeepSeekV41Model::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    cm.available = true;
    cm.active = cold_moe.enabled();
    cm.vram_hits = impl_->cold_moe_hits;
    cm.ram_lru_misses = impl_->cold_moe_misses;
}

void DeepSeekV41Model::fill_cache_storage_metrics(CacheStorageMetrics&) const {}

RuntimeProfile DeepSeekV41Model::runtime_profile() const {
    RuntimeProfile rp;
    const size_t hd = static_cast<size_t>(cfg.head_dim);
    const size_t kv_row_bytes = hd * sizeof(uint16_t);
    const size_t n_slots = static_cast<size_t>(std::max(1, max_slots));
    const size_t seq = static_cast<size_t>(std::max(1, impl_->max_seq));
    const size_t kv_cap = static_cast<size_t>(std::max(1, impl_->kv_ring_cap));
    const size_t raw_cap = static_cast<size_t>(std::max(1, impl_->raw_ring_cap));
    size_t per_slot_bytes = static_cast<size_t>(cfg.num_hidden_layers) * kv_cap * kv_row_bytes;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        int ratio = cfg.compress_ratio_for(l);
        int src_kv_l = (l < static_cast<int>(cfg.kv_src.size()) && cfg.kv_src[static_cast<size_t>(l)] >= 0)
            ? cfg.kv_src[static_cast<size_t>(l)] : l;
        if (ratio > 0 && src_kv_l == l) {
            size_t n_comp = (seq + static_cast<size_t>(ratio) - 1u) / static_cast<size_t>(ratio);
            size_t block_bytes = kv_row_bytes + static_cast<size_t>(cfg.index_head_dim) * sizeof(uint16_t);
            per_slot_bytes += n_comp * block_bytes;
            per_slot_bytes += raw_cap * hd * sizeof(float) * (ratio > 1 ? 2u : 1u);
        }
    }
    const size_t kv_total_bytes = per_slot_bytes * n_slots;
    const double bytes_per_tok = static_cast<double>(per_slot_bytes) / static_cast<double>(seq);
    const double fp16_baseline_bpt = static_cast<double>(static_cast<size_t>(cfg.num_hidden_layers) * kv_row_bytes);
    rp.kv_format = "FP16-SWA+CSA2";
    rp.kv_bytes_per_token = bytes_per_tok;
    rp.kv_compression_ratio = (bytes_per_tok > 0.0) ? (fp16_baseline_bpt / bytes_per_tok) : 1.0;
    rp.kv_total_mib = static_cast<double>(kv_total_bytes) / (1024.0 * 1024.0);
    rp.weight_format = tp_size > 1 ? ("EXL3 (TP=" + std::to_string(tp_size) + ")") : "EXL3";
    rp.model_load_s = impl_->model_load_s;
    rp.gpu_name = impl_->gpu_name;
    rp.vram_total_mib = impl_->vram_total_mib;
    rp.unified_memory = impl_->unified_memory;
    rp.total_experts = cfg.n_routed_experts;
    rp.vram_expert_slots = impl_->ep_plan.e_count;
    return rp;
}

bool DeepSeekV41Model::export_slot_state(int, int, std::vector<uint8_t>&) { return false; }
bool DeepSeekV41Model::import_slot_state(int, int, const std::vector<uint8_t>&) { return false; }

int DeepSeekV41Model::exact_decoder_suffix_min_rows() const {
    return deepseek_v41_exact_decoder_suffix_min_rows(cfg.sliding_window, cfg.num_hidden_layers, impl_->comp_stop_layer);
}

void DeepSeekV41Model::set_prefill_decoder_suffix(bool encoder_only, int suffix_origin) {
    impl_->prefill_encoder_only = encoder_only;
    impl_->prefill_suffix_origin = std::max(0, suffix_origin);
}

void DeepSeekV41Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    const bool req_encoder_only = impl_->prefill_encoder_only;
    const int req_suffix_origin = impl_->prefill_suffix_origin;
    impl_->prefill_encoder_only = false;
    impl_->prefill_suffix_origin = 0;

    int pos = start_pos;
    int off = 0;
    while (off < T) {
        int chunk = std::min(impl_->max_chunk, T - off);
        bool last = (off + chunk == T);
        impl_->dispatch_forward_rows(cfg, engram, h_tokens + off, chunk, pos, slot_id,
                                     router_top_p, router_min_k, last, req_encoder_only, req_suffix_origin);
        if (last && !req_encoder_only) {
            h_logits.resize((size_t)cfg.vocab_size);
            hip_check(hipMemcpy(h_logits.data(), impl_->d_logits + (size_t)(chunk - 1) * (size_t)cfg.vocab_size,
                                (size_t)cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost), "logits_d2h");
        }
        off += chunk;
        pos += chunk;
    }
}

int32_t DeepSeekV41Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    const bool req_encoder_only = impl_->prefill_encoder_only;
    const int req_suffix_origin = impl_->prefill_suffix_origin;
    impl_->prefill_encoder_only = false;
    impl_->prefill_suffix_origin = 0;

    if (T == 1 && !req_encoder_only && !impl_->has_engram && tp_size <= 1 && use_cuda_graph && !profile_stages && impl_->expert_pool == nullptr && !impl_->slot_has_vision_in_range(slot_id, start_pos, T)) {
        auto& sc = impl_->slots[(size_t)slot_id];
        if ((int)sc.token_hist.size() < start_pos + 1) sc.token_hist.resize((size_t)(start_pos + 1), 0);
        sc.token_hist[(size_t)start_pos] = h_tokens[0];
        sc.valid_len = std::max(sc.valid_len, start_pos + 1);
        if (impl_->has_dspark && sc.d_taps) {
            sc.last_taps_start_pos = start_pos;
            sc.last_taps_len = 1;
        }

        impl_->invalidate_graphs_if_scratch_changed();

        int32_t pos_i32 = start_pos;
        hip_check(hipMemcpyAsync(impl_->d_tokens, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "g_tok");
        hip_check(hipMemcpyAsync(impl_->d_pos, &pos_i32, sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "g_pos");

        auto it = impl_->decode_graphs.find(slot_id);
        if (it != impl_->decode_graphs.end() && it->second) {
            hip_check(hipGraphLaunch(it->second, impl_->stream), "hipGraphLaunch");
        } else if (impl_->decode_graph_warmup[slot_id] == 0) {
            impl_->run_decode_t1_body(cfg, slot_id, router_top_p, router_min_k);
            impl_->invalidate_graphs_if_scratch_changed();
            impl_->decode_graph_warmup[slot_id] = 1;
        } else {
            hipGraph_t graph = nullptr;
            hip_check(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal), "hipStreamBeginCapture");
            impl_->run_decode_t1_body(cfg, slot_id, router_top_p, router_min_k);
            hip_check(hipStreamEndCapture(impl_->stream, &graph), "hipStreamEndCapture");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "hipGraphInstantiate");
            (void)hipGraphDestroy(graph);
            impl_->decode_graphs[slot_id] = exec;
            impl_->decode_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            impl_->decode_graph_ds41_gen = rocm_ds41::get_ds41_rocm_scratch_generation();
            hip_check(hipGraphLaunch(exec, impl_->stream), "hipGraphLaunch_first");
        }

        int32_t next_tok = 0;
        hip_check(hipMemcpyAsync(&next_tok, impl_->d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream), "g_arg");
        hip_check(hipStreamSynchronize(impl_->stream), "g_sync");
        return next_tok;
    }

    int pos = start_pos;
    int off = 0;
    int32_t next_tok = 0;
    while (off < T) {
        int chunk = std::min(impl_->max_chunk, T - off);
        bool last = (off + chunk == T);
        impl_->dispatch_forward_rows(cfg, engram, h_tokens + off, chunk, pos, slot_id,
                                     router_top_p, router_min_k, last, req_encoder_only, req_suffix_origin, profile_stages);
        if (last && !req_encoder_only) {
            rocm_ds41::launch_argmax_batch(impl_->d_logits + (size_t)(chunk - 1) * (size_t)cfg.vocab_size,
                                           impl_->d_argmax, 1u, (uint32_t)cfg.vocab_size, impl_->stream);
            hip_check(hipStreamSynchronize(impl_->stream), "argmax_sync");
            hip_check(hipMemcpy(&next_tok, impl_->d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost), "argmax_d2h");
        }
        off += chunk;
        pos += chunk;
    }
    return next_tok;
}

void DeepSeekV41Model::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    impl_->prefill_encoder_only = false;
    impl_->prefill_suffix_origin = 0;
    if (!impl_->has_engram && tp_size <= 1 && T > 0 && T <= impl_->max_chunk && !profile_stages) {
        auto& sc = impl_->slots[0];
        if ((int)sc.token_hist.size() < start_pos + T) sc.token_hist.resize((size_t)(start_pos + T), 0);
        std::vector<int32_t> h_slots((size_t)T, 0);
        std::vector<int32_t> h_pos((size_t)T);
        std::vector<int32_t> h_trows((size_t)T);
        for (int i = 0; i < T; ++i) {
            sc.token_hist[(size_t)(start_pos + i)] = h_tokens[i];
            h_pos[(size_t)i] = start_pos + i;
            h_trows[(size_t)i] = i;
        }
        sc.valid_len = std::max(sc.valid_len, start_pos + T);
        if (impl_->has_dspark && sc.d_taps) {
            sc.last_taps_start_pos = start_pos;
            sc.last_taps_len = T;
        }
        impl_->run_batched_forward(cfg, h_tokens, h_slots.data(), h_pos.data(), h_trows.data(),
                                   (uint32_t)T, router_top_p, router_min_k, use_cuda_graph);
        hip_check(hipMemcpyAsync(h_out_tokens, impl_->d_argmax, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream), "verify_d2h");
        hip_check(hipStreamSynchronize(impl_->stream), "verify_argmax_sync");
        return;
    }
    impl_->dispatch_forward_rows(cfg, engram, h_tokens, T, start_pos, 0, router_top_p, router_min_k, true, false, 0);
    rocm_ds41::launch_argmax_batch(impl_->d_logits, impl_->d_argmax, (uint32_t)T, (uint32_t)cfg.vocab_size, impl_->stream);
    hip_check(hipStreamSynchronize(impl_->stream), "verify_argmax_sync");
    hip_check(hipMemcpy(h_out_tokens, impl_->d_argmax, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost), "verify_d2h");
}

void DeepSeekV41Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    impl_->prefill_encoder_only = false;
    impl_->prefill_suffix_origin = 0;
    int N_tot = B * L;
    if (!impl_->has_engram && tp_size <= 1 && N_tot > 0 && N_tot <= impl_->max_chunk && !profile_stages) {
        std::vector<int32_t> flat_slots((size_t)N_tot);
        std::vector<int32_t> flat_pos((size_t)N_tot);
        std::vector<int32_t> flat_trows((size_t)N_tot);
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            int p0 = h_positions[b];
            auto& sc = impl_->slots[(size_t)sid];
            if ((int)sc.token_hist.size() < p0 + L) sc.token_hist.resize((size_t)(p0 + L), 0);
            for (int j = 0; j < L; ++j) {
                size_t idx = (size_t)b * (size_t)L + (size_t)j;
                sc.token_hist[(size_t)(p0 + j)] = h_tokens[idx];
                flat_slots[idx] = sid;
                flat_pos[idx] = p0 + j;
                flat_trows[idx] = j;
            }
            sc.valid_len = std::max(sc.valid_len, p0 + L);
            if (impl_->has_dspark && sc.d_taps) {
                sc.last_taps_start_pos = p0;
                sc.last_taps_len = L;
            }
        }
        impl_->run_batched_forward(cfg, h_tokens, flat_slots.data(), flat_pos.data(), flat_trows.data(),
                                   (uint32_t)N_tot, router_top_p, router_min_k, use_cuda_graph);
        hip_check(hipMemcpyAsync(h_out_tokens, impl_->d_argmax, (size_t)N_tot * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream), "bverify_d2h");
        hip_check(hipStreamSynchronize(impl_->stream), "bverify_sync");
        return;
    }
    for (int b = 0; b < B; ++b) {
        impl_->dispatch_forward_rows(cfg, engram, h_tokens + (size_t)b * L, L, h_positions[b], h_slots[b],
                                     router_top_p, router_min_k, true, false, 0);
        rocm_ds41::launch_argmax_batch(impl_->d_logits, impl_->d_argmax, (uint32_t)L, (uint32_t)cfg.vocab_size, impl_->stream);
        hip_check(hipStreamSynchronize(impl_->stream), "bverify_sync");
        hip_check(hipMemcpy(h_out_tokens + (size_t)b * L, impl_->d_argmax, (size_t)L * sizeof(int32_t), hipMemcpyDeviceToHost), "bverify_d2h");
    }
}

void DeepSeekV41Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(&h_tokens[0], 1, h_positions[0], h_slots[0]);
        return;
    }
    if (!impl_->has_engram && tp_size <= 1 && B <= impl_->max_chunk && !profile_stages && impl_->expert_pool == nullptr) {
        std::vector<int32_t> flat_trows((size_t)B, 0);
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            int p0 = h_positions[b];
            auto& sc = impl_->slots[(size_t)sid];
            if ((int)sc.token_hist.size() < p0 + 1) sc.token_hist.resize((size_t)(p0 + 1), 0);
            sc.token_hist[(size_t)p0] = h_tokens[b];
            sc.valid_len = std::max(sc.valid_len, p0 + 1);
            if (impl_->has_dspark && sc.d_taps) {
                sc.last_taps_start_pos = p0;
                sc.last_taps_len = 1;
            }
        }
        impl_->run_batched_forward(cfg, h_tokens, h_slots, h_positions, flat_trows.data(),
                                   (uint32_t)B, router_top_p, router_min_k, use_cuda_graph);
        hip_check(hipMemcpyAsync(h_out_tokens, impl_->d_argmax, (size_t)B * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream), "bdec_d2h");
        hip_check(hipStreamSynchronize(impl_->stream), "bdec_sync");
        return;
    }
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
    }
}

bool DeepSeekV41Model::forward_batch_prefill_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int n_reqs, int32_t* h_out_tokens) {
    int off = 0;
    for (int r = 0; r < n_reqs; ++r) {
        h_out_tokens[r] = forward_and_greedy(h_tokens + off, h_lens[r], h_positions[r], h_slots[r]);
        off += h_lens[r];
    }
    return true;
}

void DeepSeekV41Model::commit_dspark_context(int count, int start_pos, int slot_id, int) {
    if (!impl_->has_dspark || count <= 0 || slot_id < 0 || slot_id >= impl_->n_slots) return;
    auto& sc = impl_->slots[(size_t)slot_id];
    if (!sc.d_taps || sc.last_taps_len <= 0) return;
    int taps_beg = sc.last_taps_start_pos;
    int taps_end = taps_beg + sc.last_taps_len;
    if (start_pos < taps_beg) {
        int skip = taps_beg - start_pos;
        if (skip >= count) return;
        start_pos += skip;
        count -= skip;
    }
    if (start_pos + count > taps_end) {
        count = taps_end - start_pos;
        if (count <= 0) return;
    }
    if (impl_->dspark_swa > 0 && count > impl_->dspark_swa) {
        int skip = count - impl_->dspark_swa;
        start_pos += skip;
        count = impl_->dspark_swa;
    }
    int local_off = start_pos - taps_beg;
    if (local_off < 0 || local_off + count > sc.last_taps_len) return;
    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t HD = (uint32_t)cfg.head_dim;
    const uint32_t n_rot = (uint32_t)cfg.n_rot;
    const uint32_t n_nope = HD - n_rot;
    const float* tap_ptr = sc.d_taps + (size_t)local_off * (size_t)impl_->dspark_n_taps * D;
    size_t slot_ring_off = (size_t)slot_id * (size_t)impl_->dspark_swa * HD;

    impl_->run_linear(impl_->dspark_main_proj, tap_ptr, impl_->d_dspark_inp_g, (uint32_t)count);
    rocm_ds41::launch_rmsnorm(impl_->d_dspark_inp_g, impl_->dspark_enc_norm, impl_->d_dspark_inp_g,
                              (uint32_t)count, D, cfg.rms_norm_eps, impl_->stream);
    for (int il = 0; il < (int)impl_->dspark_layers.size(); ++il) {
        const auto& dl = impl_->dspark_layers[(size_t)il];
        impl_->run_linear(dl.wkv, impl_->d_dspark_inp_g, impl_->d_kv, (uint32_t)count);
        rocm_ds41::launch_rmsnorm(impl_->d_kv, dl.kv_norm, impl_->d_kv, (uint32_t)count, HD, cfg.rms_norm_eps, impl_->stream);
        if (n_rot >= 2u) {
            rocm_ds41::launch_rope_partial(impl_->d_kv, (uint32_t)count, (uint32_t)start_pos, 1u,
                                           1u, HD, n_nope, n_rot, 0u, cfg.rope_freq_base, impl_->stream);
        }
        rocm_ds41::launch_dspark_kv_ring_write(impl_->d_kv, impl_->dspark_kv_rings[(size_t)il] + slot_ring_off,
                                               (uint32_t)count, (uint32_t)start_pos, (uint32_t)impl_->dspark_swa,
                                               HD, impl_->stream);
    }
}

void DeepSeekV41Model::commit_dspark_context_batch(const int32_t* h_counts, const int32_t* h_start_pos,
                                                   const int32_t* h_slots, const int32_t* h_aux_off, int B) {
    for (int b = 0; b < B; ++b) {
        commit_dspark_context(h_counts[b], h_start_pos[b], h_slots[b], h_aux_off ? h_aux_off[b] : 0);
    }
}

void DeepSeekV41Model::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    std::vector<float> probs((size_t)std::max(1, num_draft), 0.5f);
    draft_tokens_with_conf(anchor_tok, anchor_pos, num_draft, h_out_drafts, probs.data(), slot_id);
}

void DeepSeekV41Model::draft_tokens_with_conf(int32_t anchor_tok, int anchor_pos, int num_draft,
                                              int32_t* h_out_drafts, float* h_out_probs, int slot_id) {
    if (!impl_->has_dspark || num_draft <= 0 || slot_id < 0 || slot_id >= impl_->n_slots) {
        for (int i = 0; i < num_draft; ++i) {
            h_out_drafts[i] = anchor_tok;
            if (h_out_probs) h_out_probs[i] = 0.0f;
        }
        return;
    }
    int B = std::clamp(num_draft, 1, impl_->dspark_block_size);
    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t hc = (uint32_t)cfg.hc_mult;
    const uint32_t H = (uint32_t)cfg.num_attention_heads;
    const uint32_t HD = (uint32_t)cfg.head_dim;
    const uint32_t n_rot = (uint32_t)cfg.n_rot;
    const uint32_t n_nope = HD - n_rot;
    const float attn_scale = 1.0f / std::sqrt((float)HD);
    const uint32_t V = (uint32_t)cfg.vocab_size;
    size_t slot_ring_off = (size_t)slot_id * (size_t)impl_->dspark_swa * HD;

    int32_t blk_toks[8];
    blk_toks[0] = anchor_tok;
    for (int i = 1; i < B; ++i) blk_toks[i] = impl_->dspark_mask_tok;
    int32_t pos_i32 = anchor_pos;
    hip_check(hipMemcpyAsync(impl_->d_tokens, blk_toks, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "ds_tok");
    hip_check(hipMemcpyAsync(impl_->d_dspark_markov_toks, &anchor_tok, sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "ds_mtok");
    hip_check(hipMemcpyAsync(impl_->d_pos, &pos_i32, sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "ds_pos");

    auto run_dspark_body = [&]() {
        uint16_t* sa = impl_->d_streams;
        uint16_t* sb = impl_->d_streams_alt;
        rocm_ds41::launch_embed_lookup_bf16(reinterpret_cast<const uint16_t*>(impl_->tok_embd.ptr), impl_->d_tokens, impl_->d_embed,
                                            (uint32_t)B, D, V, impl_->stream);
        rocm_ds41::launch_mhc_expand_bf16(impl_->d_embed, sa, (uint32_t)B, D, hc, impl_->stream);

        for (int il = 0; il < (int)impl_->dspark_layers.size(); ++il) {
            const auto& dl = impl_->dspark_layers[(size_t)il];
            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                sa, reinterpret_cast<const uint16_t*>(dl.hc_attn_fn.ptr),
                dl.hc_attn_scale, dl.hc_attn_base,
                impl_->d_hc_pre_attn, impl_->d_hc_post, impl_->d_hc_comb, impl_->d_hc_raw, impl_->d_inv_rms,
                (uint32_t)B, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, impl_->stream);
            if (il > 0) {
                rocm_ds41::launch_hc_pre_rmsnorm_bf16(sa, impl_->d_hc_pre_ffn, dl.attn_norm, impl_->d_norm,
                                                      (uint32_t)B, D, hc, cfg.rms_norm_eps, impl_->stream);
            } else {
                rocm_ds41::launch_bf16_stream0_to_f32(sa, impl_->d_hidden, (uint32_t)B, D, hc, impl_->stream);
                rocm_ds41::launch_rmsnorm(impl_->d_hidden, dl.attn_norm, impl_->d_norm, (uint32_t)B, D, cfg.rms_norm_eps, impl_->stream);
            }

            impl_->run_linear(dl.wq_a, impl_->d_norm, impl_->d_qa, (uint32_t)B);
            rocm_ds41::launch_rmsnorm(impl_->d_qa, dl.q_norm, impl_->d_qa, (uint32_t)B, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, impl_->stream);
            impl_->run_linear(dl.wq_b, impl_->d_qa, impl_->d_q, (uint32_t)B);

            impl_->run_linear(dl.wkv, impl_->d_norm, impl_->d_kv, (uint32_t)B);
            rocm_ds41::launch_rmsnorm(impl_->d_kv, dl.kv_norm, impl_->d_kv, (uint32_t)B, HD, cfg.rms_norm_eps, impl_->stream);
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_dpos_seq(impl_->d_q, (uint32_t)B, impl_->d_pos, H, HD,
                                                        n_nope, n_rot, 0u, cfg.rope_freq_base, impl_->stream);
                rocm_ds41::launch_rope_partial_dpos_seq(impl_->d_kv, (uint32_t)B, impl_->d_pos, 1u, HD,
                                                        n_nope, n_rot, 0u, cfg.rope_freq_base, impl_->stream);
            }
            rocm_ds41::launch_dspark_mqa_sink_attn_dpos(impl_->d_q, impl_->dspark_kv_rings[(size_t)il] + slot_ring_off,
                                                        impl_->d_kv, dl.attn_sinks, impl_->d_attn_out, (uint32_t)B, H, HD,
                                                        impl_->d_pos, (uint32_t)impl_->dspark_swa, attn_scale, impl_->stream);
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_dpos_seq(impl_->d_attn_out, (uint32_t)B, impl_->d_pos, H, HD,
                                                        n_nope, n_rot, 1u, cfg.rope_freq_base, impl_->stream);
            }
            if (dl.wo_a.groups > 1u && dl.wo_a.is_exl3) {
                rocm_exl3::launch_exl3_grouped_gemv(
                    impl_->d_attn_out, dl.wo_a.ptr, dl.wo_a.exl3_suh, dl.wo_a.exl3_svh, impl_->d_xh, impl_->d_wo_mid,
                    (uint32_t)B, dl.wo_a.groups, dl.wo_a.rows, dl.wo_a.cols,
                    dl.wo_a.exl3_bits_x2, dl.wo_a.group_stride_bytes, impl_->stream, dl.wo_a.exl3_n_major);
            } else {
                impl_->run_linear(dl.wo_a, impl_->d_attn_out, impl_->d_wo_mid, (uint32_t)B);
            }
            impl_->run_linear(dl.wo_b, impl_->d_wo_mid, impl_->d_sub, (uint32_t)B);
            rocm_ds41::launch_hc_post_bf16(impl_->d_sub, sa, impl_->d_hc_post, impl_->d_hc_comb,
                                           sb, (uint32_t)B, D, hc, impl_->stream);
            std::swap(sa, sb);

            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                sa, reinterpret_cast<const uint16_t*>(dl.hc_ffn_fn.ptr),
                dl.hc_ffn_scale, dl.hc_ffn_base,
                impl_->d_hc_pre_ffn, impl_->d_hc_post, impl_->d_hc_comb, impl_->d_hc_raw, impl_->d_inv_rms,
                (uint32_t)B, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, impl_->stream);
            rocm_ds41::launch_hc_pre_rmsnorm_bf16(sa, impl_->d_hc_pre_attn, dl.ffn_norm, impl_->d_norm,
                                                  (uint32_t)B, D, hc, cfg.rms_norm_eps, impl_->stream);

            impl_->run_linear(dl.router_w, impl_->d_norm, impl_->d_router_logits, (uint32_t)B);
            rocm_ds41::launch_router_sqrtsoftplus_topk(
                impl_->d_router_logits, dl.router_bias, impl_->d_topk_ids, impl_->d_topk_w,
                (uint32_t)B, (uint32_t)impl_->dspark_n_experts, (uint32_t)impl_->dspark_top_k,
                dl.router_bias ? 1u : 0u, cfg.route_scale, impl_->stream, 1.0f, 1u);
            rocm_exl3::launch_exl3_moe_gate_up_swiglu(
                impl_->d_norm,
                dl.ffn_gate_exps.ptr, dl.ffn_gate_exps.exl3_suh, dl.ffn_gate_exps.exl3_svh,
                dl.ffn_gate_exps.exl3_bits_x2, dl.ffn_gate_exps.group_stride_bytes,
                dl.ffn_up_exps.ptr, dl.ffn_up_exps.exl3_suh, dl.ffn_up_exps.exl3_svh,
                dl.ffn_up_exps.exl3_bits_x2, dl.ffn_up_exps.group_stride_bytes,
                impl_->d_topk_ids, impl_->d_xh, impl_->d_moe_act,
                (uint32_t)B, (uint32_t)impl_->dspark_top_k, dl.ffn_gate_exps.rows, D,
                0u, (uint32_t)impl_->dspark_n_experts, cfg.swiglu_clamp_exp, impl_->stream,
                impl_->d_moe_gtmp, impl_->d_moe_utmp, dl.ffn_gate_exps.exl3_n_major);
            rocm_exl3::launch_exl3_moe_down_accum(
                impl_->d_moe_act,
                dl.ffn_down_exps.ptr, dl.ffn_down_exps.exl3_suh, dl.ffn_down_exps.exl3_svh,
                dl.ffn_down_exps.exl3_bits_x2, dl.ffn_down_exps.group_stride_bytes,
                impl_->d_topk_ids, impl_->d_topk_w, impl_->d_xh, impl_->d_sub,
                (uint32_t)B, (uint32_t)impl_->dspark_top_k, D, dl.ffn_down_exps.cols,
                0u, (uint32_t)impl_->dspark_n_experts, impl_->stream, dl.ffn_down_exps.exl3_n_major, true);
            if (dl.shexp_gate.valid() && dl.shexp_up.valid() && dl.shexp_down.valid()) {
                rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                    impl_->d_norm,
                    dl.shexp_gate.ptr, dl.shexp_gate.exl3_suh, dl.shexp_gate.exl3_svh, dl.shexp_gate.exl3_bits_x2,
                    dl.shexp_up.ptr, dl.shexp_up.exl3_suh, dl.shexp_up.exl3_svh, dl.shexp_up.exl3_bits_x2,
                    impl_->d_xh, impl_->d_shexp_g, impl_->d_shexp_u, impl_->d_shexp_act,
                    (uint32_t)B, dl.shexp_gate.rows, D, cfg.swiglu_clamp_shexp, impl_->stream,
                    dl.shexp_gate.exl3_n_major);
                if (dl.shexp_down.is_exl3) {
                    uint16_t* xh_sh = reinterpret_cast<uint16_t*>(impl_->d_xh);
                    rocm_exl3::launch_hadamard128_pre_f16(impl_->d_shexp_act, dl.shexp_down.exl3_suh, xh_sh, (uint32_t)B, dl.shexp_down.cols, impl_->stream);
                    rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_sh, dl.shexp_down.ptr, dl.shexp_down.exl3_svh, impl_->d_sub,
                                                            (uint32_t)B, dl.shexp_down.rows, dl.shexp_down.cols, dl.shexp_down.exl3_bits_x2,
                                                            impl_->stream, dl.shexp_down.exl3_n_major, true);
                } else {
                    impl_->run_linear(dl.shexp_down, impl_->d_shexp_act, impl_->d_shexp_out, (uint32_t)B);
                    rocm_ds41::launch_add_f32(impl_->d_sub, impl_->d_shexp_out, (uint32_t)B * D, impl_->stream);
                }
            }
            rocm_ds41::launch_hc_post_bf16(impl_->d_sub, sa, impl_->d_hc_post, impl_->d_hc_comb,
                                           sb, (uint32_t)B, D, hc, impl_->stream);
            std::swap(sa, sb);
        }

        rocm_ds41::launch_hc_pre_rmsnorm_bf16(sa, impl_->d_hc_pre_ffn, impl_->dspark_output_norm, impl_->d_norm,
                                              (uint32_t)B, D, hc, cfg.rms_norm_eps, impl_->stream);
        impl_->run_linear(impl_->lm_head, impl_->d_norm, impl_->d_dspark_logits_blk, (uint32_t)B);

        if (impl_->dspark_markov_w1.valid() && impl_->dspark_markov_w2.valid() && impl_->dspark_markov_rank > 0) {
            const uint16_t* w1 = reinterpret_cast<const uint16_t*>(impl_->dspark_markov_w1.ptr);
            const uint16_t* w2 = reinterpret_cast<const uint16_t*>(impl_->dspark_markov_w2.ptr);
            for (int i = 0; i < B; ++i) {
                rocm_ds41::launch_markov_bias_add_bf16(
                    impl_->d_dspark_logits_blk + (size_t)i * V, w1, w2,
                    impl_->d_dspark_markov_toks + i, impl_->d_dspark_markov_logits,
                    V, (uint32_t)impl_->dspark_markov_rank, impl_->dspark_markov_w1.rows, impl_->stream);
                rocm_ds41::launch_argmax_batch(impl_->d_dspark_markov_logits, impl_->d_dspark_markov_toks + i + 1, 1u, V, impl_->stream);
            }
        } else {
            rocm_ds41::launch_argmax_batch(impl_->d_dspark_logits_blk, impl_->d_dspark_markov_toks + 1, (uint32_t)B, V, impl_->stream);
        }
    };

    if (use_cuda_graph && HD == 512u && tp_size <= 1) {
        impl_->invalidate_graphs_if_scratch_changed();
        int gkey = (slot_id << 8) | B;
        auto it = impl_->dspark_graphs.find(gkey);
        if (it != impl_->dspark_graphs.end() && it->second) {
            hip_check(hipGraphLaunch(it->second, impl_->stream), "ds_graph_launch");
        } else if (impl_->dspark_graph_warmup[gkey] == 0) {
            run_dspark_body();
            impl_->invalidate_graphs_if_scratch_changed();
            impl_->dspark_graph_warmup[gkey] = 1;
        } else {
            hipGraph_t graph = nullptr;
            hip_check(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal), "ds_cap_beg");
            run_dspark_body();
            hip_check(hipStreamEndCapture(impl_->stream, &graph), "ds_cap_end");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "ds_graph_inst");
            (void)hipGraphDestroy(graph);
            impl_->dspark_graphs[gkey] = exec;
            impl_->decode_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            impl_->decode_graph_ds41_gen = rocm_ds41::get_ds41_rocm_scratch_generation();
            hip_check(hipGraphLaunch(exec, impl_->stream), "ds_graph_launch_first");
        }
    } else {
        run_dspark_body();
    }

    hip_check(hipMemcpyAsync(h_out_drafts, impl_->d_dspark_markov_toks + 1, (size_t)B * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream), "ds_draft_d2h");
    hip_check(hipStreamSynchronize(impl_->stream), "ds_draft_sync");
    for (int i = B; i < num_draft; ++i) h_out_drafts[i] = h_out_drafts[B - 1];
    if (h_out_probs) {
        for (int i = 0; i < num_draft; ++i) h_out_probs[i] = 0.8f;
    }
}

int DeepSeekV41Model::draft_tokens_adaptive(int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* h_out_drafts, int slot_id) {
    if (!impl_->has_dspark || max_draft <= 0) return 0;
    draft_tokens(anchor_tok, anchor_pos, max_draft, h_out_drafts, slot_id);
    return max_draft;
}

int DeepSeekV41Model::select_draft_k_from_probs(const float*, int B, int, int) { return impl_->has_dspark ? B : 0; }

bool DeepSeekV41Model::forward_verify_commit_draft(const int32_t*, int, int, int,
                                                   int32_t*, int32_t*, float*, int) {
    return false;
}

bool DeepSeekV41Model::supports_dspark_tree() const { return false; }
void DeepSeekV41Model::draft_tokens_tree_candidates(int32_t, int, int, int32_t*, float*, int32_t[3][3], float[5], int) {}

ModelBackend::DraftTreePlan DeepSeekV41Model::select_draft_tree(
    int32_t, int, const int32_t*, const float*, int, const int32_t[3][3], const float[5], int, int) {
    return {};
}

bool DeepSeekV41Model::forward_verify_tree_commit_draft(
    const DraftTreePlan&, int, int, int32_t*, int32_t*, float*, int32_t[3][3], float[5], int) {
    return false;
}

void DeepSeekV41Model::compact_tree_kv_and_commit_dspark(int, int, int, int, int) {}
float DeepSeekV41Model::calibrate_dspark_prob(int, float raw_p) const { return raw_p; }
void DeepSeekV41Model::record_dspark_feedback(const float*, int, int, int, double, int, int, int, bool) {}
double DeepSeekV41Model::estimate_dspark_round_ms(int, int, int, double prior_ms) const { return prior_ms; }

void DeepSeekV41Model::draft_tokens_batch(const int32_t* anchor_toks, const int32_t* anchor_pos,
                                          const int32_t* slots, int S, int num_draft, int32_t* h_out_drafts) {
    for (int s = 0; s < S; ++s) {
        draft_tokens(anchor_toks[s], anchor_pos[s], num_draft, h_out_drafts + (size_t)s * num_draft, slots[s]);
    }
}

void DeepSeekV41Model::draft_tokens_batch_with_conf(const int32_t* anchor_toks, const int32_t* anchor_pos,
                                                    const int32_t* slots, int S, int num_draft,
                                                    int32_t* h_out_drafts, float* h_out_probs) {
    bool slots_valid = (slots != nullptr);
    for (int s = 0; slots_valid && s < S; ++s) {
        if (slots[s] < 0 || slots[s] >= impl_->n_slots) slots_valid = false;
    }
    if (S <= 1 || !slots_valid || !impl_->has_dspark || num_draft <= 0 || tp_size > 1 || cfg.head_dim != 512 ||
        S > impl_->dspark_batch_cap ||
        (impl_->dspark_markov_w1.valid() && ((impl_->dspark_markov_rank & 7) != 0 || impl_->dspark_markov_rank > 512))) {
        for (int s = 0; s < S; ++s) {
            draft_tokens_with_conf(anchor_toks[s], anchor_pos[s], num_draft,
                                   h_out_drafts + (size_t)s * num_draft,
                                   h_out_probs ? (h_out_probs + (size_t)s * num_draft) : nullptr,
                                   slots[s]);
        }
        return;
    }
    int B = std::clamp(num_draft, 1, impl_->dspark_block_size);
    uint32_t N_tot = (uint32_t)(S * B);
    if ((int)N_tot > impl_->max_chunk) {
        for (int s = 0; s < S; ++s) {
            draft_tokens_with_conf(anchor_toks[s], anchor_pos[s], num_draft,
                                   h_out_drafts + (size_t)s * num_draft,
                                   h_out_probs ? (h_out_probs + (size_t)s * num_draft) : nullptr,
                                   slots[s]);
        }
        return;
    }
    const uint32_t D = (uint32_t)cfg.hidden_size;
    const uint32_t hc = (uint32_t)cfg.hc_mult;
    const uint32_t H = (uint32_t)cfg.num_attention_heads;
    const uint32_t HD = (uint32_t)cfg.head_dim;
    const uint32_t n_rot = (uint32_t)cfg.n_rot;
    const uint32_t n_nope = HD - n_rot;
    const float attn_scale = 1.0f / std::sqrt((float)HD);
    const uint32_t V = (uint32_t)cfg.vocab_size;

    std::vector<int32_t> h_toks((size_t)N_tot);
    std::vector<int32_t> h_pos((size_t)N_tot);
    std::vector<int32_t> h_mtoks((size_t)S * 8u, 0);
    for (int s = 0; s < S; ++s) {
        h_mtoks[(size_t)s * 8u] = anchor_toks[s];
        for (int b = 0; b < B; ++b) {
            h_toks[(size_t)(s * B + b)] = (b == 0) ? anchor_toks[s] : impl_->dspark_mask_tok;
            h_pos[(size_t)(s * B + b)] = anchor_pos[s] + b;
        }
    }
    hip_check(hipMemcpyAsync(impl_->d_tokens, h_toks.data(), (size_t)N_tot * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "dsb_tok");
    hip_check(hipMemcpyAsync(impl_->d_batch_pos, h_pos.data(), (size_t)N_tot * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "dsb_pos");
    hip_check(hipMemcpyAsync(impl_->d_dspark_batch_slots, slots, (size_t)S * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "dsb_slots");
    hip_check(hipMemcpyAsync(impl_->d_dspark_batch_anchor_pos, anchor_pos, (size_t)S * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "dsb_apos");
    hip_check(hipMemcpyAsync(impl_->d_dspark_markov_toks, h_mtoks.data(), (size_t)S * 8u * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "dsb_mtok");

    auto run_dspark_batch_body = [&]() {
        uint16_t* sa = impl_->d_streams;
        uint16_t* sb = impl_->d_streams_alt;
        rocm_ds41::launch_embed_lookup_bf16(reinterpret_cast<const uint16_t*>(impl_->tok_embd.ptr), impl_->d_tokens, impl_->d_embed,
                                            N_tot, D, V, impl_->stream);
        rocm_ds41::launch_mhc_expand_bf16(impl_->d_embed, sa, N_tot, D, hc, impl_->stream);

        for (int il = 0; il < (int)impl_->dspark_layers.size(); ++il) {
            const auto& dl = impl_->dspark_layers[(size_t)il];
            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                sa, reinterpret_cast<const uint16_t*>(dl.hc_attn_fn.ptr),
                dl.hc_attn_scale, dl.hc_attn_base,
                impl_->d_hc_pre_attn, impl_->d_hc_post, impl_->d_hc_comb, impl_->d_hc_raw, impl_->d_inv_rms,
                N_tot, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, impl_->stream);
            if (il > 0) {
                rocm_ds41::launch_hc_pre_rmsnorm_bf16(sa, impl_->d_hc_pre_ffn, dl.attn_norm, impl_->d_norm,
                                                      N_tot, D, hc, cfg.rms_norm_eps, impl_->stream);
            } else {
                rocm_ds41::launch_bf16_stream0_to_f32(sa, impl_->d_hidden, N_tot, D, hc, impl_->stream);
                rocm_ds41::launch_rmsnorm(impl_->d_hidden, dl.attn_norm, impl_->d_norm, N_tot, D, cfg.rms_norm_eps, impl_->stream);
            }

            impl_->run_linear(dl.wq_a, impl_->d_norm, impl_->d_qa, N_tot);
            rocm_ds41::launch_rmsnorm(impl_->d_qa, dl.q_norm, impl_->d_qa, N_tot, (uint32_t)cfg.q_lora_rank, cfg.rms_norm_eps, impl_->stream);
            impl_->run_linear(dl.wq_b, impl_->d_qa, impl_->d_q, N_tot);

            impl_->run_linear(dl.wkv, impl_->d_norm, impl_->d_kv, N_tot);
            rocm_ds41::launch_rmsnorm(impl_->d_kv, dl.kv_norm, impl_->d_kv, N_tot, HD, cfg.rms_norm_eps, impl_->stream);
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_batched(impl_->d_q, impl_->d_batch_pos, N_tot, H, HD,
                                                       n_nope, n_rot, 0u, cfg.rope_freq_base, impl_->stream);
                rocm_ds41::launch_rope_partial_batched(impl_->d_kv, impl_->d_batch_pos, N_tot, 1u, HD,
                                                       n_nope, n_rot, 0u, cfg.rope_freq_base, impl_->stream);
            }
            rocm_ds41::launch_dspark_mqa_sink_attn_batched(
                impl_->d_q, impl_->dspark_kv_rings[(size_t)il], impl_->d_kv, dl.attn_sinks, impl_->d_attn_out,
                (uint32_t)S, (uint32_t)B, H, HD, impl_->d_dspark_batch_slots, impl_->d_dspark_batch_anchor_pos,
                (uint32_t)impl_->dspark_swa, attn_scale, impl_->stream);
            if (n_rot >= 2u) {
                rocm_ds41::launch_rope_partial_batched(impl_->d_attn_out, impl_->d_batch_pos, N_tot, H, HD,
                                                       n_nope, n_rot, 1u, cfg.rope_freq_base, impl_->stream);
            }
            if (dl.wo_a.groups > 1u && dl.wo_a.is_exl3) {
                rocm_exl3::launch_exl3_grouped_gemv(
                    impl_->d_attn_out, dl.wo_a.ptr, dl.wo_a.exl3_suh, dl.wo_a.exl3_svh, impl_->d_xh, impl_->d_wo_mid,
                    N_tot, dl.wo_a.groups, dl.wo_a.rows, dl.wo_a.cols,
                    dl.wo_a.exl3_bits_x2, dl.wo_a.group_stride_bytes, impl_->stream, dl.wo_a.exl3_n_major);
            } else {
                impl_->run_linear(dl.wo_a, impl_->d_attn_out, impl_->d_wo_mid, N_tot);
            }
            impl_->run_linear(dl.wo_b, impl_->d_wo_mid, impl_->d_sub, N_tot);
            rocm_ds41::launch_hc_post_bf16(impl_->d_sub, sa, impl_->d_hc_post, impl_->d_hc_comb,
                                           sb, N_tot, D, hc, impl_->stream);
            std::swap(sa, sb);

            rocm_ds41::launch_hc_fn_rmsnorm_mixes_bf16(
                sa, reinterpret_cast<const uint16_t*>(dl.hc_ffn_fn.ptr),
                dl.hc_ffn_scale, dl.hc_ffn_base,
                impl_->d_hc_pre_ffn, impl_->d_hc_post, impl_->d_hc_comb, impl_->d_hc_raw, impl_->d_inv_rms,
                N_tot, D, hc, (uint32_t)cfg.hc_sinkhorn_iters, cfg.hc_eps, cfg.rms_norm_eps, impl_->stream);
            rocm_ds41::launch_hc_pre_rmsnorm_bf16(sa, impl_->d_hc_pre_attn, dl.ffn_norm, impl_->d_norm,
                                                  N_tot, D, hc, cfg.rms_norm_eps, impl_->stream);

            impl_->run_linear(dl.router_w, impl_->d_norm, impl_->d_router_logits, N_tot);
            rocm_ds41::launch_router_sqrtsoftplus_topk(
                impl_->d_router_logits, dl.router_bias, impl_->d_topk_ids, impl_->d_topk_w,
                N_tot, (uint32_t)impl_->dspark_n_experts, (uint32_t)impl_->dspark_top_k,
                dl.router_bias ? 1u : 0u, cfg.route_scale, impl_->stream, 1.0f, 1u);
            rocm_exl3::launch_exl3_moe_gate_up_swiglu(
                impl_->d_norm,
                dl.ffn_gate_exps.ptr, dl.ffn_gate_exps.exl3_suh, dl.ffn_gate_exps.exl3_svh,
                dl.ffn_gate_exps.exl3_bits_x2, dl.ffn_gate_exps.group_stride_bytes,
                dl.ffn_up_exps.ptr, dl.ffn_up_exps.exl3_suh, dl.ffn_up_exps.exl3_svh,
                dl.ffn_up_exps.exl3_bits_x2, dl.ffn_up_exps.group_stride_bytes,
                impl_->d_topk_ids, impl_->d_xh, impl_->d_moe_act,
                N_tot, (uint32_t)impl_->dspark_top_k, dl.ffn_gate_exps.rows, D,
                0u, (uint32_t)impl_->dspark_n_experts, cfg.swiglu_clamp_exp, impl_->stream,
                impl_->d_moe_gtmp, impl_->d_moe_utmp, dl.ffn_gate_exps.exl3_n_major);
            rocm_exl3::launch_exl3_moe_down_accum(
                impl_->d_moe_act,
                dl.ffn_down_exps.ptr, dl.ffn_down_exps.exl3_suh, dl.ffn_down_exps.exl3_svh,
                dl.ffn_down_exps.exl3_bits_x2, dl.ffn_down_exps.group_stride_bytes,
                impl_->d_topk_ids, impl_->d_topk_w, impl_->d_xh, impl_->d_sub,
                N_tot, (uint32_t)impl_->dspark_top_k, D, dl.ffn_down_exps.cols,
                0u, (uint32_t)impl_->dspark_n_experts, impl_->stream, dl.ffn_down_exps.exl3_n_major, true);
            if (dl.shexp_gate.valid() && dl.shexp_up.valid() && dl.shexp_down.valid()) {
                rocm_exl3::launch_exl3_dense_gate_up_swiglu(
                    impl_->d_norm,
                    dl.shexp_gate.ptr, dl.shexp_gate.exl3_suh, dl.shexp_gate.exl3_svh, dl.shexp_gate.exl3_bits_x2,
                    dl.shexp_up.ptr, dl.shexp_up.exl3_suh, dl.shexp_up.exl3_svh, dl.shexp_up.exl3_bits_x2,
                    impl_->d_xh, impl_->d_shexp_g, impl_->d_shexp_u, impl_->d_shexp_act,
                    N_tot, dl.shexp_gate.rows, D, cfg.swiglu_clamp_shexp, impl_->stream,
                    dl.shexp_gate.exl3_n_major);
                if (dl.shexp_down.is_exl3) {
                    uint16_t* xh_sh = reinterpret_cast<uint16_t*>(impl_->d_xh);
                    rocm_exl3::launch_hadamard128_pre_f16(impl_->d_shexp_act, dl.shexp_down.exl3_suh, xh_sh, N_tot, dl.shexp_down.cols, impl_->stream);
                    rocm_exl3::launch_exl3_gemv_from_xh_f16(xh_sh, dl.shexp_down.ptr, dl.shexp_down.exl3_svh, impl_->d_sub,
                                                            N_tot, dl.shexp_down.rows, dl.shexp_down.cols, dl.shexp_down.exl3_bits_x2,
                                                            impl_->stream, dl.shexp_down.exl3_n_major, true);
                } else {
                    impl_->run_linear(dl.shexp_down, impl_->d_shexp_act, impl_->d_shexp_out, N_tot);
                    rocm_ds41::launch_add_f32(impl_->d_sub, impl_->d_shexp_out, N_tot * D, impl_->stream);
                }
            }
            rocm_ds41::launch_hc_post_bf16(impl_->d_sub, sa, impl_->d_hc_post, impl_->d_hc_comb,
                                           sb, N_tot, D, hc, impl_->stream);
            std::swap(sa, sb);
        }

        rocm_ds41::launch_hc_pre_rmsnorm_bf16(sa, impl_->d_hc_pre_ffn, impl_->dspark_output_norm, impl_->d_norm,
                                              N_tot, D, hc, cfg.rms_norm_eps, impl_->stream);
        impl_->run_linear(impl_->lm_head, impl_->d_norm, impl_->d_logits, N_tot);

        if (impl_->dspark_markov_w1.valid() && impl_->dspark_markov_w2.valid() && impl_->dspark_markov_rank > 0) {
            const uint16_t* w1 = reinterpret_cast<const uint16_t*>(impl_->dspark_markov_w1.ptr);
            const uint16_t* w2 = reinterpret_cast<const uint16_t*>(impl_->dspark_markov_w2.ptr);
            for (int i = 0; i < B; ++i) {
                rocm_ds41::launch_markov_bias_add_bf16_batched(
                    impl_->d_logits, w1, w2, impl_->d_dspark_markov_toks, impl_->d_dspark_markov_logits,
                    (uint32_t)S, (uint32_t)B, (uint32_t)i, 8u, V, (uint32_t)impl_->dspark_markov_rank,
                    impl_->dspark_markov_w1.rows, impl_->stream);
                rocm_ds41::launch_argmax_batch_strided(
                    impl_->d_dspark_markov_logits, impl_->d_dspark_markov_toks,
                    (uint32_t)S, V, 8u, (uint32_t)(i + 1), impl_->stream);
            }
        } else {
            for (int i = 0; i < B; ++i) {
                for (int s = 0; s < S; ++s) {
                    rocm_ds41::launch_argmax_batch(
                        impl_->d_logits + (size_t)(s * B + i) * V,
                        impl_->d_dspark_markov_toks + (size_t)s * 8u + (size_t)(i + 1), 1u, V, impl_->stream);
                }
            }
        }
    };

    if (use_cuda_graph && impl_->can_capture_dspark_batch_graph(N_tot)) {
        impl_->invalidate_graphs_if_scratch_changed();
        int gkey = (S << 8) | B;
        auto it = impl_->dspark_batch_graphs.find(gkey);
        if (it != impl_->dspark_batch_graphs.end() && it->second) {
            hip_check(hipGraphLaunch(it->second, impl_->stream), "dsb_graph_launch");
        } else if (impl_->dspark_batch_graph_warmup[gkey] == 0) {
            run_dspark_batch_body();
            impl_->invalidate_graphs_if_scratch_changed();
            impl_->dspark_batch_graph_warmup[gkey] = 1;
        } else {
            hipGraph_t graph = nullptr;
            hip_check(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal), "dsb_cap_beg");
            run_dspark_batch_body();
            hip_check(hipStreamEndCapture(impl_->stream, &graph), "dsb_cap_end");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "dsb_graph_inst");
            (void)hipGraphDestroy(graph);
            impl_->dspark_batch_graphs[gkey] = exec;
            impl_->decode_graph_exl3_gen = rocm_exl3::get_exl3_rocm_scratch_generation();
            impl_->decode_graph_ds41_gen = rocm_ds41::get_ds41_rocm_scratch_generation();
            hip_check(hipGraphLaunch(exec, impl_->stream), "dsb_graph_launch_first");
        }
    } else {
        run_dspark_batch_body();
    }

    hip_check(hipMemcpyAsync(h_mtoks.data(), impl_->d_dspark_markov_toks, (size_t)S * 8u * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream), "dsb_d2h");
    hip_check(hipStreamSynchronize(impl_->stream), "dsb_sync");
    for (int s = 0; s < S; ++s) {
        int32_t* dst = h_out_drafts + (size_t)s * num_draft;
        for (int i = 0; i < B; ++i) dst[i] = h_mtoks[(size_t)s * 8u + (size_t)(i + 1)];
        for (int i = B; i < num_draft; ++i) dst[i] = dst[B - 1];
        if (h_out_probs) {
            float* pdst = h_out_probs + (size_t)s * num_draft;
            for (int i = 0; i < num_draft; ++i) pdst[i] = 0.8f;
        }
    }
}

void DeepSeekV41Model::forward_batch_verify_ragged_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_lens, int B, int32_t* h_out_tokens) {
    impl_->prefill_encoder_only = false;
    impl_->prefill_suffix_origin = 0;
    int N_tot = 0;
    for (int b = 0; b < B; ++b) N_tot += h_lens[b];
    if (!impl_->has_engram && tp_size <= 1 && N_tot > 0 && N_tot <= impl_->max_chunk && !profile_stages) {
        std::vector<int32_t> flat_slots((size_t)N_tot);
        std::vector<int32_t> flat_pos((size_t)N_tot);
        std::vector<int32_t> flat_trows((size_t)N_tot);
        int off = 0;
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            int p0 = h_positions[b];
            int lb = h_lens[b];
            auto& sc = impl_->slots[(size_t)sid];
            if ((int)sc.token_hist.size() < p0 + lb) sc.token_hist.resize((size_t)(p0 + lb), 0);
            for (int j = 0; j < lb; ++j) {
                size_t idx = (size_t)(off + j);
                sc.token_hist[(size_t)(p0 + j)] = h_tokens[idx];
                flat_slots[idx] = sid;
                flat_pos[idx] = p0 + j;
                flat_trows[idx] = j;
            }
            sc.valid_len = std::max(sc.valid_len, p0 + lb);
            if (impl_->has_dspark && sc.d_taps) {
                sc.last_taps_start_pos = p0;
                sc.last_taps_len = lb;
            }
            off += lb;
        }
        impl_->run_batched_forward(cfg, h_tokens, flat_slots.data(), flat_pos.data(), flat_trows.data(),
                                   (uint32_t)N_tot, router_top_p, router_min_k, use_cuda_graph);
        hip_check(hipMemcpyAsync(h_out_tokens, impl_->d_argmax, (size_t)N_tot * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream), "ragged_verify_d2h");
        hip_check(hipStreamSynchronize(impl_->stream), "ragged_verify_sync");
        return;
    }
    int off = 0;
    for (int b = 0; b < B; ++b) {
        impl_->dispatch_forward_rows(cfg, engram, h_tokens + off, h_lens[b], h_positions[b], h_slots[b],
                                     router_top_p, router_min_k, true, false, 0);
        rocm_ds41::launch_argmax_batch(impl_->d_logits, impl_->d_argmax, (uint32_t)h_lens[b], (uint32_t)cfg.vocab_size, impl_->stream);
        hip_check(hipStreamSynchronize(impl_->stream), "ragged_verify_sync");
        hip_check(hipMemcpy(h_out_tokens + off, impl_->d_argmax, (size_t)h_lens[b] * sizeof(int32_t), hipMemcpyDeviceToHost), "ragged_verify_d2h");
        off += h_lens[b];
    }
}

bool DeepSeekV41Model::forward_batch_verify_ragged_commit_draft(
    const int32_t*, const int32_t*, const int32_t*, const int32_t*, int, int,
    int32_t*, int32_t*, float*) {
    return false;
}

void DeepSeekV41Model::draft_tokens_sampled(
    int32_t anchor_tok, int anchor_pos, int num_draft,
    float, float, std::mt19937&, int32_t* h_out_drafts, DraftTokenDist*,
    float* h_out_probs, int slot_id, int) {
    draft_tokens_with_conf(anchor_tok, anchor_pos, num_draft, h_out_drafts, h_out_probs, slot_id);
}

void DeepSeekV41Model::draft_tokens_batch_sampled(
    const int32_t* anchor_toks, const int32_t* anchor_pos,
    const int32_t* slots, int S, int num_draft,
    const float*, const float*, std::mt19937* const*,
    int32_t* h_out_drafts, DraftTokenDist*, float* h_out_probs, const int*) {
    draft_tokens_batch_with_conf(anchor_toks, anchor_pos, slots, S, num_draft, h_out_drafts, h_out_probs);
}

SpecVerifyResult DeepSeekV41Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const std::vector<std::vector<std::pair<double, int32_t>>>*, int slot_id, int top_k) {
    SpecVerifyResult res;
    impl_->prefill_encoder_only = false;
    impl_->prefill_suffix_origin = 0;
    impl_->dispatch_forward_rows(cfg, engram, h_tokens, T, start_pos, slot_id, router_top_p, router_min_k, true, false, 0);
    std::vector<float> logits((size_t)T * (size_t)cfg.vocab_size);
    hip_check(hipMemcpy(logits.data(), impl_->d_logits, logits.size() * sizeof(float), hipMemcpyDeviceToHost), "vsamp_d2h");
    int acc = 0;
    for (int i = 0; i < T - 1; ++i) {
        const float* row = logits.data() + (size_t)i * (size_t)cfg.vocab_size;
        int32_t sampled = (temp > 0.0f) ? sample_token(row, cfg.vocab_size, temp, top_p, rng, 0.0f, -1, 0.0f, top_k)
                                        : argmax_token(row, cfg.vocab_size);
        if (sampled == h_tokens[i + 1]) {
            ++acc;
        } else {
            res.accepted = acc;
            res.next_token = sampled;
            return res;
        }
    }
    const float* last_row = logits.data() + (size_t)(T - 1) * (size_t)cfg.vocab_size;
    res.accepted = acc;
    res.next_token = (temp > 0.0f) ? sample_token(last_row, cfg.vocab_size, temp, top_p, rng, 0.0f, -1, 0.0f, top_k)
                                   : argmax_token(last_row, cfg.vocab_size);
    return res;
}

void DeepSeekV41Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    SpecVerifyResult* h_out_results, const int* top_ks) {
    int N_tot = B * L;
    if (!impl_->has_engram && tp_size <= 1 && N_tot > 0 && N_tot <= impl_->max_chunk && !profile_stages) {
        std::vector<int32_t> flat_slots((size_t)N_tot);
        std::vector<int32_t> flat_pos((size_t)N_tot);
        std::vector<int32_t> flat_trows((size_t)N_tot);
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            int p0 = h_positions[b];
            auto& sc = impl_->slots[(size_t)sid];
            if ((int)sc.token_hist.size() < p0 + L) sc.token_hist.resize((size_t)(p0 + L), 0);
            for (int j = 0; j < L; ++j) {
                size_t idx = (size_t)b * (size_t)L + (size_t)j;
                sc.token_hist[(size_t)(p0 + j)] = h_tokens[idx];
                flat_slots[idx] = sid;
                flat_pos[idx] = p0 + j;
                flat_trows[idx] = j;
            }
            sc.valid_len = std::max(sc.valid_len, p0 + L);
            if (impl_->has_dspark && sc.d_taps) {
                sc.last_taps_start_pos = p0;
                sc.last_taps_len = L;
            }
        }
        impl_->run_batched_forward(cfg, h_tokens, flat_slots.data(), flat_pos.data(), flat_trows.data(),
                                   (uint32_t)N_tot, router_top_p, router_min_k, use_cuda_graph);
        std::vector<float> logits((size_t)N_tot * (size_t)cfg.vocab_size);
        hip_check(hipMemcpyAsync(logits.data(), impl_->d_logits, logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream), "bvsamp_d2h");
        hip_check(hipStreamSynchronize(impl_->stream), "bvsamp_sync");
        for (int b = 0; b < B; ++b) {
            SpecVerifyResult res{};
            const int32_t* bt = h_tokens + (size_t)b * (size_t)L;
            int k = top_ks ? top_ks[b] : 0;
            int acc = 0;
            bool stopped = false;
            for (int i = 0; i < L - 1; ++i) {
                const float* row = logits.data() + ((size_t)b * (size_t)L + (size_t)i) * (size_t)cfg.vocab_size;
                int32_t sampled = (temps[b] > 0.0f) ? sample_token(row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b], 0.0f, -1, 0.0f, k)
                                                    : argmax_token(row, cfg.vocab_size);
                if (sampled == bt[i + 1]) {
                    ++acc;
                } else {
                    res.accepted = acc;
                    res.next_token = sampled;
                    stopped = true;
                    break;
                }
            }
            if (!stopped) {
                const float* last_row = logits.data() + ((size_t)b * (size_t)L + (size_t)(L - 1)) * (size_t)cfg.vocab_size;
                res.accepted = acc;
                res.next_token = (temps[b] > 0.0f) ? sample_token(last_row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b], 0.0f, -1, 0.0f, k)
                                                   : argmax_token(last_row, cfg.vocab_size);
            }
            h_out_results[b] = res;
        }
        return;
    }
    for (int b = 0; b < B; ++b) {
        h_out_results[b] = forward_verify_sampled(
            h_tokens + (size_t)b * L, L, h_positions[b], temps[b], top_ps[b], *rngs[b],
            draft_dists ? draft_dists[b] : nullptr, h_slots[b], top_ks ? top_ks[b] : 0);
    }
}

void DeepSeekV41Model::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, const float* temps, const float* top_ps, std::mt19937* const* rngs,
    int32_t* h_out_tokens, const int* top_ks) {
    if (!impl_->has_engram && tp_size <= 1 && B > 0 && B <= impl_->max_chunk && !profile_stages) {
        std::vector<int32_t> flat_trows((size_t)B, 0);
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            int p0 = h_positions[b];
            auto& sc = impl_->slots[(size_t)sid];
            if ((int)sc.token_hist.size() < p0 + 1) sc.token_hist.resize((size_t)(p0 + 1), 0);
            sc.token_hist[(size_t)p0] = h_tokens[b];
            sc.valid_len = std::max(sc.valid_len, p0 + 1);
            if (impl_->has_dspark && sc.d_taps) {
                sc.last_taps_start_pos = p0;
                sc.last_taps_len = 1;
            }
        }
        impl_->run_batched_forward(cfg, h_tokens, h_slots, h_positions, flat_trows.data(),
                                   (uint32_t)B, router_top_p, router_min_k, use_cuda_graph);
        std::vector<float> logits((size_t)B * (size_t)cfg.vocab_size);
        hip_check(hipMemcpyAsync(logits.data(), impl_->d_logits, logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream), "bdsamp_d2h");
        hip_check(hipStreamSynchronize(impl_->stream), "bdsamp_sync");
        for (int b = 0; b < B; ++b) {
            const float* row = logits.data() + (size_t)b * (size_t)cfg.vocab_size;
            int k = top_ks ? top_ks[b] : 0;
            h_out_tokens[b] = (temps[b] > 0.0f)
                ? sample_token(row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b], 0.0f, -1, 0.0f, k)
                : argmax_token(row, cfg.vocab_size);
        }
        return;
    }
    std::vector<float> logits;
    for (int b = 0; b < B; ++b) {
        forward_logits(&h_tokens[b], 1, h_positions[b], logits, h_slots[b]);
        int k = top_ks ? top_ks[b] : 0;
        h_out_tokens[b] = (temps[b] > 0.0f)
            ? sample_token(logits.data(), cfg.vocab_size, temps[b], top_ps[b], *rngs[b], 0.0f, -1, 0.0f, k)
            : argmax_token(logits.data(), cfg.vocab_size);
    }
}

int DeepSeekV41Model::max_dspark_slots() const { return impl_->n_slots; }
bool DeepSeekV41Model::has_dspark_confidence() const { return false; }

void DeepSeekV41Model::reset_profile() {
    impl_->prof_total_ms = 0.0;
    impl_->prof_hc_ms = 0.0;
    impl_->prof_attn_proj_ms = 0.0;
    impl_->prof_attn_core_ms = 0.0;
    impl_->prof_moe_ms = 0.0;
    impl_->prof_shexp_ms = 0.0;
    impl_->prof_lm_head_ms = 0.0;
    impl_->prof_calls = 0ull;
}

void DeepSeekV41Model::print_profile() const {
    if (impl_->prof_calls > 0ull) {
        double n = (double)impl_->prof_calls;
        std::fprintf(stderr,
                     "[deepseek-rocm] calls=%llu avg=%.2fms (hc=%.2f attn_proj=%.2f attn_core=%.2f moe=%.2f shexp=%.2f lm_head=%.2f)\n",
                     (unsigned long long)impl_->prof_calls, impl_->prof_total_ms / n,
                     impl_->prof_hc_ms / n, impl_->prof_attn_proj_ms / n, impl_->prof_attn_core_ms / n,
                     impl_->prof_moe_ms / n, impl_->prof_shexp_ms / n, impl_->prof_lm_head_ms / n);
    }
}

void DeepSeekV41Model::enable_imatrix_capture(bool) {}
void DeepSeekV41Model::save_imatrix(const std::string&) const {}

void DeepSeekV41Model::set_expert_pool(ExpertPoolClient* pool, int deadline_ms) {
    impl_->expert_pool = pool;
    impl_->expert_pool_deadline_ms = (deadline_ms > 0) ? deadline_ms : kExpertPoolDefaultDeadlineMs;
}

std::string DeepSeekV41Model::expert_pool_quant_format() const {
    return "exl3";
}

bool DeepSeekV41Model::eval_routed_experts(
    int layer_idx, int T, int K,
    const uint16_t* act_bf16, const int32_t* ids, const float* weights,
    uint16_t* out_bf16) {
    if (!impl_ || !act_bf16 || !ids || !weights || !out_bf16) return false;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(impl_->layers.size())) return false;
    if (T <= 0 || T > impl_->max_chunk || K <= 0 || K != cfg.num_experts_per_tok) return false;
    if (impl_->comm.tp_size > 1) return false;
    const auto& lw = impl_->layers[static_cast<size_t>(layer_idx)];
    if (!lw.ffn_gate_exps.valid() || !lw.ffn_up_exps.valid() || !lw.ffn_down_exps.valid()) return false;
    std::lock_guard<std::mutex> lk(impl_->expert_pool_eval_mu);
    const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
    const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
    impl_->h_pool_f32.resize(act_elems);
    for (size_t i = 0; i < act_elems; ++i) {
        impl_->h_pool_f32[i] = Impl::ds_bf16_to_f32(act_bf16[i]);
    }
    hip_check(hipMemcpyAsync(impl_->d_norm, impl_->h_pool_f32.data(), act_elems * sizeof(float), hipMemcpyHostToDevice, impl_->stream), "ep_eval_h2d_norm");
    hip_check(hipMemcpyAsync(impl_->d_topk_ids, ids, route_elems * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream), "ep_eval_h2d_ids");
    hip_check(hipMemcpyAsync(impl_->d_topk_w, weights, route_elems * sizeof(float), hipMemcpyHostToDevice, impl_->stream), "ep_eval_h2d_wts");
    rocm_exl3::launch_exl3_moe_gate_up_swiglu(
        impl_->d_norm,
        lw.ffn_gate_exps.ptr, lw.ffn_gate_exps.exl3_suh, lw.ffn_gate_exps.exl3_svh,
        lw.ffn_gate_exps.exl3_bits_x2, lw.ffn_gate_exps.group_stride_bytes,
        lw.ffn_up_exps.ptr, lw.ffn_up_exps.exl3_suh, lw.ffn_up_exps.exl3_svh,
        lw.ffn_up_exps.exl3_bits_x2, lw.ffn_up_exps.group_stride_bytes,
        impl_->d_topk_ids, impl_->d_xh, impl_->d_moe_act,
        static_cast<uint32_t>(T), static_cast<uint32_t>(K), lw.ffn_gate_exps.rows, D,
        lw.ffn_gate_exps.e_start, lw.ffn_gate_exps.e_count, cfg.swiglu_clamp_exp, impl_->stream,
        impl_->d_moe_gtmp, impl_->d_moe_utmp, lw.ffn_gate_exps.exl3_n_major);
    rocm_exl3::launch_exl3_moe_down_accum(
        impl_->d_moe_act,
        lw.ffn_down_exps.ptr, lw.ffn_down_exps.exl3_suh, lw.ffn_down_exps.exl3_svh,
        lw.ffn_down_exps.exl3_bits_x2, lw.ffn_down_exps.group_stride_bytes,
        impl_->d_topk_ids, impl_->d_topk_w, impl_->d_xh, impl_->d_sub,
        static_cast<uint32_t>(T), static_cast<uint32_t>(K), D, lw.ffn_down_exps.cols,
        lw.ffn_down_exps.e_start, lw.ffn_down_exps.e_count, impl_->stream,
        lw.ffn_down_exps.exl3_n_major, true);
    hip_check(hipMemcpyAsync(impl_->h_pool_f32.data(), impl_->d_sub, act_elems * sizeof(float), hipMemcpyDeviceToHost, impl_->stream), "ep_eval_d2h_sub");
    hip_check(hipStreamSynchronize(impl_->stream), "ep_eval_sync");
    for (size_t i = 0; i < act_elems; ++i) {
        out_bf16[i] = Impl::ds_f32_to_bf16(impl_->h_pool_f32[i]);
    }
    return true;
}

}
