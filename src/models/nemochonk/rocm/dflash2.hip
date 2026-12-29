#include "models/nemochonk/rocm/dflash2.hpp"
#include "rocm/kernels_exl3.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace ink {

namespace {

void decode_tensor_to_bf16(const SafetensorsFile& st, const std::string& name, std::vector<__hip_bfloat16>& out) {
    const auto& m = st.info(name);
    size_t n_elems = 1u;
    for (auto d : m.shape) n_elems *= (size_t)d;
    out.resize(n_elems);
    if (m.dtype == "BF16") {
        st.read_into(name, out.data(), n_elems * sizeof(__hip_bfloat16));
        return;
    }
    if (m.dtype == "F16") {
        std::vector<__half> tmp(n_elems);
        st.read_into(name, tmp.data(), n_elems * sizeof(__half));
        for (size_t i = 0; i < n_elems; ++i) {
            out[i] = __float2bfloat16(__half2float(tmp[i]));
        }
        return;
    }
    if (m.dtype == "F32") {
        std::vector<float> tmp(n_elems);
        st.read_into(name, tmp.data(), n_elems * sizeof(float));
        for (size_t i = 0; i < n_elems; ++i) {
            out[i] = __float2bfloat16(tmp[i]);
        }
        return;
    }
    throw std::runtime_error("PCA draft lm_head: unsupported dtype " + m.dtype + " for " + name);
}

std::string find_pca_tensor_name(const SafetensorsFile& st, const char* const* candidates, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (st.has(candidates[i])) return candidates[i];
    }
    return "";
}

}

bool nemochonk_rocm_load_pca_lm_head_host(
    const std::string& pca_path,
    int expected_hidden,
    int max_vocab,
    std::vector<__hip_bfloat16>& h_u_t,
    std::vector<__hip_bfloat16>& h_v,
    int& out_rank,
    int& out_vocab) {
    if (pca_path.empty()) return false;
    namespace fs = std::filesystem;
    if (!fs::exists(pca_path)) {
        throw std::runtime_error("PCA draft lm_head path does not exist: " + pca_path);
    }
    SafetensorsFile st;
    if (fs::is_directory(pca_path)) {
        const fs::path direct = fs::path(pca_path) / "pca_lm_head.safetensors";
        if (fs::exists(direct)) {
            st.open(direct.string());
        } else {
            st.open_dir(pca_path);
        }
    } else {
        st.open(pca_path);
    }

    static constexpr const char* kUCands[] = {"U_r", "u_r", "pca_u", "lm_head_u", "lm_head.u_r", "U"};
    static constexpr const char* kVCands[] = {"V_r", "v_r", "pca_v", "lm_head_v", "lm_head.v_r", "V"};
    const std::string u_name = find_pca_tensor_name(st, kUCands, sizeof(kUCands) / sizeof(kUCands[0]));
    const std::string v_name = find_pca_tensor_name(st, kVCands, sizeof(kVCands) / sizeof(kVCands[0]));
    if (u_name.empty() || v_name.empty()) {
        throw std::runtime_error("PCA draft lm_head missing U_r / V_r tensors in " + pca_path);
    }

    const auto& um = st.info(u_name);
    const auto& vm = st.info(v_name);
    if (um.shape.size() != 2u || vm.shape.size() != 2u) {
        throw std::runtime_error("PCA draft lm_head U_r / V_r must be 2D tensors");
    }

    const int u0 = (int)um.shape[0];
    const int u1 = (int)um.shape[1];
    const int v0 = (int)vm.shape[0];
    const int v1 = (int)vm.shape[1];

    bool u_needs_transpose = false;
    int rank = 0;
    if (u0 == expected_hidden && u1 > 0 && u1 == v1) {
        u_needs_transpose = true;
        rank = u1;
    } else if (u1 == expected_hidden && u0 > 0 && u0 == v1) {
        u_needs_transpose = false;
        rank = u0;
    } else {
        throw std::runtime_error(
            "PCA draft lm_head shape mismatch: U=" + std::to_string(u0) + "x" + std::to_string(u1) +
            " V=" + std::to_string(v0) + "x" + std::to_string(v1) +
            " expected_hidden=" + std::to_string(expected_hidden));
    }

    const int vocab_use = (max_vocab > 0) ? std::min(v0, max_vocab) : v0;
    if (vocab_use <= 0 || rank <= 0) {
        throw std::runtime_error("PCA draft lm_head invalid vocab or rank");
    }

    std::vector<__hip_bfloat16> u_raw;
    decode_tensor_to_bf16(st, u_name, u_raw);
    h_u_t.resize((size_t)rank * (size_t)expected_hidden);
    if (u_needs_transpose) {
        for (int h = 0; h < expected_hidden; ++h) {
            for (int r = 0; r < rank; ++r) {
                h_u_t[(size_t)r * expected_hidden + h] = u_raw[(size_t)h * rank + r];
            }
        }
    } else {
        h_u_t = std::move(u_raw);
    }

    std::vector<__hip_bfloat16> v_raw;
    decode_tensor_to_bf16(st, v_name, v_raw);
    h_v.resize((size_t)vocab_use * (size_t)rank);
    std::memcpy(h_v.data(), v_raw.data(), h_v.size() * sizeof(__hip_bfloat16));

    out_rank = rank;
    out_vocab = vocab_use;
    return true;
}

void NemoChonkDFlash2Rocm::lm_head_f32(const __hip_bfloat16* X, float* Y, int M, hipStream_t st) {
    const int D = cfg.hidden_size;
    if (use_pca_lm_head && pca_u_t_bf16 && pca_v_bf16 && d_pca_tmp_bf16 && pca_rank > 0) {
        launch_nemochonk_pca_lm_head_f32(
            X, pca_u_t_bf16, pca_v_bf16, d_pca_tmp_bf16, Y,
            M, hot_vocab, D, pca_rank, hipblas, st);
        return;
    }
    if (target_lm_exl3_trellis && target_lm_exl3_bits_x2 > 0u) {
        if (!d_lm_exl3_xh) {
            d_lm_exl3_xh = reinterpret_cast<uint16_t*>(engine.gpu_alloc((size_t)cfg.block_size * (size_t)D * sizeof(uint16_t)));
        }
        rocm_exl3::launch_hadamard128_pre_bf16_to_f16(
            reinterpret_cast<const uint16_t*>(X), target_lm_exl3_suh, d_lm_exl3_xh,
            (uint32_t)M, (uint32_t)D, st);
        rocm_exl3::launch_exl3_gemv_from_xh_f16(
            d_lm_exl3_xh, target_lm_exl3_trellis, target_lm_exl3_svh, Y,
            (uint32_t)M, (uint32_t)hot_vocab, (uint32_t)D, target_lm_exl3_bits_x2, st, false, false);
        return;
    }
    if (target_lm_fp8 && (target_lm_scale_f32 || target_lm_scale_u8)) {
        launch_nemochonk_mxfp8_linear_f32(
            X, target_lm_fp8, target_lm_scale_f32, target_lm_scale_u8,
            Y, M, hot_vocab, D, st);
        return;
    }
    if (!target_lm_bf16) {
        throw std::runtime_error("NemoChonk DFlash2 ROCm: target lm_head has no supported weight pointer");
    }
    if (M >= 1 && M <= 8) {
        launch_nemochonk_bf16_linear_f32(X, target_lm_bf16, Y, M, hot_vocab, D, st);
        return;
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    hipblasStatus_t s = hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        hot_vocab, M, D,
        &alpha,
        target_lm_bf16, HIP_R_16BF, D,
        X, HIP_R_16BF, D,
        &beta,
        Y, HIP_R_32F, hot_vocab,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    if (s != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("NemoChonkDF2 hipBLAS error: " + std::to_string((int)s));
    }
}

void NemoChonkDFlash2Rocm::load(
    const std::string& df2_dir,
    const __hip_bfloat16* embed_bf16,
    const __hip_bfloat16* lm_bf16,
    const uint8_t* lm_fp8,
    const float* lm_scale_f32,
    const uint8_t* lm_scale_u8,
    int vocab_size,
    int target_dim,
    int max_seq_len,
    hipblasHandle_t shared_hipblas,
    hipStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots,
    const std::string& pca_head_path) {
    target_lm_bf16 = lm_bf16;
    target_lm_fp8 = lm_fp8;
    target_lm_scale_f32 = lm_scale_f32;
    target_lm_scale_u8 = lm_scale_u8;
    target_vocab_size = vocab_size;
    hipblas = shared_hipblas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);

    const char* hot_env = std::getenv("WARPGRID_DF2_HOT_VOCAB");
    int req_hot = hot_env ? std::atoi(hot_env) : 65536;
    hot_vocab = nemochonk_dflash2_hot_vocab_size(vocab_size, req_hot);

    std::string eff_pca_path = pca_head_path;
    if (eff_pca_path.empty()) {
        if (const char* ev = std::getenv("WARPGRID_DRAFT_PCA_HEAD"); ev && ev[0] != '\0') {
            eff_pca_path = ev;
        }
    }
    std::vector<__hip_bfloat16> h_pca_ut;
    std::vector<__hip_bfloat16> h_pca_v;
    int loaded_pca_rank = 0;
    int loaded_pca_vocab = 0;
    if (!eff_pca_path.empty()) {
        const int max_pca_v = hot_env ? hot_vocab : vocab_size;
        if (nemochonk_rocm_load_pca_lm_head_host(
                eff_pca_path, target_dim, max_pca_v, h_pca_ut, h_pca_v, loaded_pca_rank, loaded_pca_vocab)) {
            pca_rank = loaded_pca_rank;
            pca_vocab = loaded_pca_vocab;
            hot_vocab = hot_env ? std::min(hot_vocab, pca_vocab) : pca_vocab;
            use_pca_lm_head = true;
        }
    }

    use_mxfp4_weights = nemochonk_rocm_df2_use_mxfp4_weights(std::getenv("WARPGRID_DF2_QUANT"));

    DFlash2RocmLoadOptions opts;
    opts.df2_dir = df2_dir;
    opts.defaults = DFlash2Config::nemochonk_defaults();
    opts.expected_hidden_size = target_dim;
    opts.target_vocab_size = vocab_size;
    opts.max_seq_len = max_seq_len;
    opts.hipblas = shared_hipblas;
    opts.stream = shared_stream;
    opts.max_ctx_chunk = max_ctx_chunk;
    opts.ctx_cap_limit = 256;
    opts.n_slots = n_slots;
    opts.use_bf16_default_weights = !use_mxfp4_weights;
    opts.target_embed_bf16 = embed_bf16;
    opts.max_graph_block = 16;

    DFlash2RocmTargetHooks hooks;
    if (use_mxfp4_weights) {
        hooks.load_weights = [this](SafetensorsFile& st, const DFlash2Config& c) {
            auto quant_bf16 = [&](const std::string& name, int N, int K) -> NemoChonkDf2Mxfp4Weight {
                const auto& info = st.info(name);
                if (info.dtype != "BF16") {
                    throw std::runtime_error("NemoChonkDFlash2Rocm: expected BF16 for " + name + ", got " + info.dtype);
                }
                std::vector<uint8_t> hbuf(info.nbytes);
                st.read_into(name, hbuf.data(), hbuf.size());
                __hip_bfloat16* d_tmp = nullptr;
                hipError_t e = hipMalloc(&d_tmp, hbuf.size());
                if (e != hipSuccess) {
                    throw std::runtime_error(std::string("NemoChonkDF2 tmp hipMalloc: ") + hipGetErrorString(e));
                }
                e = hipMemcpy(d_tmp, hbuf.data(), hbuf.size(), hipMemcpyHostToDevice);
                if (e != hipSuccess) {
                    (void)hipFree(d_tmp);
                    throw std::runtime_error(std::string("NemoChonkDF2 tmp hipMemcpy: ") + hipGetErrorString(e));
                }
                NemoChonkDf2Mxfp4Weight w;
                w.N = N;
                w.K = K;
                w.data = reinterpret_cast<uint8_t*>(engine.gpu_alloc((size_t)N * (size_t)(K >> 1)));
                w.scale = reinterpret_cast<uint8_t*>(engine.gpu_alloc((size_t)N * (size_t)(K >> 5)));
                launch_nemochonk_quantize_bf16_to_mxfp4(d_tmp, w.data, w.scale, N, K, stream);
                (void)hipStreamSynchronize(stream);
                (void)hipFree(d_tmp);
                return w;
            };
            const int n_taps = (int)c.target_layer_ids.size();
            const int D = c.hidden_size;
            const int q_dim = c.num_heads * c.head_dim;
            const int kv_dim = c.num_kv_heads * c.head_dim;
            df2_fc_q = quant_bf16("fc.weight", D, n_taps * D);
            if (c.has_candidate_selector) {
                df2_sel_hproj_bf16 = engine.load_bf16("candidate_selector.hidden_projection.weight");
            }
            q_layers.resize((size_t)c.num_layers);
            for (int l = 0; l < c.num_layers; ++l) {
                auto& lw = q_layers[(size_t)l];
                const std::string p = "layers." + std::to_string(l) + ".";
                if (c.has_dynamic_conv) {
                    lw.attn_conv_proj = engine.load_bf16(p + "attention_conv.kernel_projection.weight");
                    lw.mlp_conv_proj = engine.load_bf16(p + "mlp_conv.kernel_projection.weight");
                }
                lw.q_proj = quant_bf16(p + "self_attn.q_proj.weight", q_dim, D);
                lw.k_proj = quant_bf16(p + "self_attn.k_proj.weight", kv_dim, D);
                lw.v_proj = quant_bf16(p + "self_attn.v_proj.weight", kv_dim, D);
                lw.o_proj = quant_bf16(p + "self_attn.o_proj.weight", D, q_dim);
                lw.gate_proj = quant_bf16(p + "mlp.gate_proj.weight", c.intermediate_size, D);
                lw.up_proj = quant_bf16(p + "mlp.up_proj.weight", c.intermediate_size, D);
                lw.down_proj = quant_bf16(p + "mlp.down_proj.weight", D, c.intermediate_size);
            }
        };
        hooks.fc_proj = [this](const __hip_bfloat16* X, __hip_bfloat16* Y, int M, hipStream_t st) {
            launch_nemochonk_mxfp4_linear(X, df2_fc_q.data, df2_fc_q.scale, Y, M, df2_fc_q.N, df2_fc_q.K, st, false, 0.0f);
        };
        hooks.attn_conv_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Y, int M, hipStream_t) {
            engine.bf16_linear(X, q_layers[(size_t)l].attn_conv_proj, Y, M, engine.cfg.dyn_conv_dim(), engine.cfg.hidden_size);
        };
        hooks.mlp_conv_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Y, int M, hipStream_t) {
            engine.bf16_linear(X, q_layers[(size_t)l].mlp_conv_proj, Y, M, engine.cfg.dyn_conv_dim(), engine.cfg.hidden_size);
        };
        hooks.qkv_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Q, __hip_bfloat16* K, __hip_bfloat16* V, int M, hipStream_t st) {
            const auto& lw = q_layers[(size_t)l];
            launch_nemochonk_mxfp4_linear(X, lw.q_proj.data, lw.q_proj.scale, Q, M, lw.q_proj.N, lw.q_proj.K, st, false, 0.0f);
            launch_nemochonk_mxfp4_linear(X, lw.k_proj.data, lw.k_proj.scale, K, M, lw.k_proj.N, lw.k_proj.K, st, false, 0.0f);
            launch_nemochonk_mxfp4_linear(X, lw.v_proj.data, lw.v_proj.scale, V, M, lw.v_proj.N, lw.v_proj.K, st, false, 0.0f);
        };
        hooks.kv_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* K, __hip_bfloat16* V, int M, hipStream_t st) {
            const auto& lw = q_layers[(size_t)l];
            launch_nemochonk_mxfp4_linear(X, lw.k_proj.data, lw.k_proj.scale, K, M, lw.k_proj.N, lw.k_proj.K, st, false, 0.0f);
            launch_nemochonk_mxfp4_linear(X, lw.v_proj.data, lw.v_proj.scale, V, M, lw.v_proj.N, lw.v_proj.K, st, false, 0.0f);
        };
        hooks.o_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Y, int M, hipStream_t st) {
            const auto& lw = q_layers[(size_t)l];
            launch_nemochonk_mxfp4_linear(X, lw.o_proj.data, lw.o_proj.scale, Y, M, lw.o_proj.N, lw.o_proj.K, st, false, 0.0f);
        };
        hooks.mlp_forward = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Y, int B, hipStream_t st) {
            const auto& lw = q_layers[(size_t)l];
            launch_nemochonk_mxfp4_linear(X, lw.gate_proj.data, lw.gate_proj.scale, engine.d_mlp_g, B, lw.gate_proj.N, lw.gate_proj.K, st, false, 0.0f);
            launch_nemochonk_mxfp4_linear(X, lw.up_proj.data, lw.up_proj.scale, engine.d_mlp_u, B, lw.up_proj.N, lw.up_proj.K, st, false, 0.0f);
            dflash2_rocm::launch_swiglu_inplace(engine.d_mlp_g, engine.d_mlp_u, B * engine.cfg.intermediate_size, st);
            launch_nemochonk_mxfp4_linear(engine.d_mlp_g, lw.down_proj.data, lw.down_proj.scale, Y, B, lw.down_proj.N, lw.down_proj.K, st, false, 0.0f);
        };
        hooks.sel_hproj = [this](const __hip_bfloat16* d_x, __hip_bfloat16* d_h_sel, int nd, hipStream_t) {
            engine.bf16_linear(d_x, df2_sel_hproj_bf16, d_h_sel, nd, engine.cfg.selector_rank, engine.cfg.hidden_size);
        };
    }
    hooks.lm_head_and_topk = [this](const __hip_bfloat16* d_x, int nd, float* d_top_v, int32_t* d_top_i, hipStream_t st) {
        lm_head_f32(d_x, d_logits_f32, nd, st);
        dflash2_rocm::launch_topk_f32(d_logits_f32, d_top_v, d_top_i, nullptr, nd, hot_vocab, cfg.selector_top_k, st);
    };

    engine.use_hip_graph = use_hip_graph;
    engine.load(opts, std::move(hooks));
    cfg = engine.cfg;
    swa_window = engine.swa_window;
    max_kv_cap = engine.max_kv_cap;
    use_hip_graph = engine.use_hip_graph;

    d_logits_f32 = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)cfg.block_size * (size_t)hot_vocab));
    if (use_pca_lm_head) {
        pca_u_t_bf16 = reinterpret_cast<__hip_bfloat16*>(engine.gpu_alloc(h_pca_ut.size() * sizeof(__hip_bfloat16)));
        pca_v_bf16 = reinterpret_cast<__hip_bfloat16*>(engine.gpu_alloc(h_pca_v.size() * sizeof(__hip_bfloat16)));
        d_pca_tmp_bf16 = reinterpret_cast<__hip_bfloat16*>(engine.gpu_alloc(sizeof(__hip_bfloat16) * (size_t)cfg.block_size * (size_t)pca_rank));
        hipError_t e1 = hipMemcpy(pca_u_t_bf16, h_pca_ut.data(), h_pca_ut.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice);
        hipError_t e2 = hipMemcpy(pca_v_bf16, h_pca_v.data(), h_pca_v.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice);
        if (e1 != hipSuccess || e2 != hipSuccess) {
            throw std::runtime_error("NemoChonkDFlash2Rocm: PCA lm_head hipMemcpy failed");
        }
    }

    loaded = true;
    fprintf(stderr,
            "[warpgrid] NemoChonk DFlash2 ROCm loaded (%d layers, block=%d, mask=%d, conv_k=%d, top_k=%d, hot_vocab=%d, swa_srv=%d, mxfp4=%d, pca_rank=%d)\n",
            cfg.num_layers, cfg.block_size, cfg.mask_token_id, cfg.conv_kernel_size, cfg.selector_top_k, hot_vocab, swa_window, use_mxfp4_weights ? 1 : 0, use_pca_lm_head ? pca_rank : 0);
}

void NemoChonkDFlash2Rocm::reset_slot(int slot_id) {
    engine.reset_slot(slot_id);
}

void NemoChonkDFlash2Rocm::preallocate_exl3_lm_head_scratch() {
    if (!loaded || !target_lm_exl3_trellis || target_lm_exl3_bits_x2 == 0u) return;
    if (!d_lm_exl3_xh) {
        d_lm_exl3_xh = reinterpret_cast<uint16_t*>(engine.gpu_alloc((size_t)cfg.block_size * (size_t)cfg.hidden_size * sizeof(uint16_t)));
    }
    const uint32_t max_nd = (uint32_t)std::max(1, cfg.block_size - 1);
    rocm_exl3::preallocate_exl3_gemv_scratch(max_nd, (uint32_t)hot_vocab, (uint32_t)cfg.hidden_size);
}

void NemoChonkDFlash2Rocm::store_context_kv(
    const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    engine.store_context_kv(aux_taps, aux_stride, T, start_pos, slot_id);
}

int NemoChonkDFlash2Rocm::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    engine.use_hip_graph = use_hip_graph;
    return engine.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

void NemoChonkDFlash2Rocm::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B_seq, int num_draft, int32_t* h_out_drafts_flat,
    const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q_flat) {
    engine.use_hip_graph = use_hip_graph;
    engine.draft_tokens_batch(h_anchors, h_pos, h_slots, B_seq, num_draft, h_out_drafts_flat, h_sel_params, h_out_q_flat);
}

}
