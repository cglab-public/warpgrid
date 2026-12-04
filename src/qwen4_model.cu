#include "qwen4_model.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ink {

#define Q4_CUDA_CHECK(call)                                                                          \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +                \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(_e));      \
        }                                                                                            \
    } while (0)

#define Q4_CUBLAS_CHECK(call)                                                                        \
    do {                                                                                             \
        cublasStatus_t _s = (call);                                                                  \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                           \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" +              \
                                     std::to_string(__LINE__) + ": code " + std::to_string((int)_s));\
        }                                                                                            \
    } while (0)

__global__ static void qwen4_bf16_add_inplace_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

Qwen4Model::~Qwen4Model() {
    for (void* p : owned_allocs) {
        if (p) cudaFree(p);
    }
    owned_allocs.clear();
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
}

void* Qwen4Model::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    Q4_CUDA_CHECK(cudaMalloc(&p, bytes));
    owned_allocs.push_back(p);
    return p;
}

void Qwen4Model::gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C) {
    float alpha = 1.0f, beta = 0.0f;
    Q4_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Qwen4Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = Qwen4Config::load(model_dir + "/config.json");
    max_seq_len = max_seq;
    max_batch_tokens = max_chunk;
    max_slots = std::max(1, n_slots);

    fprintf(stderr, "[warpgrid-qwen4] Loading %s (layers=%d: %d linear + %d full, E=%d top-%d, hc=%d, max_seq=%d, slots=%d)\n",
            model_dir.c_str(), cfg.num_hidden_layers, cfg.num_linear_layers(), cfg.num_full_layers(),
            cfg.num_experts, cfg.num_experts_per_tok, cfg.hc_count, max_seq_len, max_slots);

    Q4_CUDA_CHECK(cudaStreamCreate(&stream));
    Q4_CUBLAS_CHECK(cublasCreate(&cublas));
    Q4_CUBLAS_CHECK(cublasSetStream(cublas, stream));

    st.open(model_dir);

    std::vector<uint8_t> scratch;
    auto load_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(st.load_to_gpu(name, scratch));
    };

    embed_w = load_bf16("model.language_model.embed_tokens.weight");
    lm_head_w = cfg.tie_word_embeddings ? embed_w : load_bf16("lm_head.weight");

    auto load_hc = [&](const std::string& prefix, bool with_inject) -> Qwen4HCWeights {
        Qwen4HCWeights hc;
        hc.hc_norm = load_bf16(prefix + ".hc_norm.weight");
        hc.input_mix_weight_down = load_bf16(prefix + ".input_mix_weight_down.weight");
        hc.input_mix_weight_up = load_bf16(prefix + ".input_mix_weight_up.weight");
        if (with_inject) {
            hc.block_inject_weight = load_bf16(prefix + ".block_inject_weight.weight");
        }
        return hc;
    };

    final_hc = load_hc("model.language_model.hyper_connection_mixer", false);

    int lin_counter = 0;
    int full_counter = 0;
    layers.resize(cfg.num_hidden_layers);

    const int E = cfg.num_experts;
    const int D = cfg.hidden_size;
    const int inter = cfg.moe_intermediate_size;
    const size_t gate_w_one = (size_t)inter * (D / 2);
    const size_t gate_sc_one = (size_t)inter * (D / 16);
    const size_t down_w_one = (size_t)D * (inter / 2);
    const size_t down_sc_one = (size_t)D * (inter / 16);

    std::vector<uint8_t> h_wg((size_t)E * gate_w_one);
    std::vector<uint8_t> h_wg_sc((size_t)E * gate_sc_one);
    std::vector<float>   h_wg_gs(E);
    std::vector<uint8_t> h_wu((size_t)E * gate_w_one);
    std::vector<uint8_t> h_wu_sc((size_t)E * gate_sc_one);
    std::vector<float>   h_wu_gs(E);
    std::vector<uint8_t> h_wd((size_t)E * down_w_one);
    std::vector<uint8_t> h_wd_sc((size_t)E * down_sc_one);
    std::vector<float>   h_wd_gs(E);

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[l];
        std::string lp = "model.language_model.layers." + std::to_string(l);
        lw.is_linear = cfg.is_linear(l);
        if (lw.is_linear) lw.linear_idx = lin_counter++;
        else lw.full_idx = full_counter++;

        lw.attn_hc = load_hc(lp + ".attn_hyper_connection", true);
        lw.mlp_hc = load_hc(lp + ".mlp_hyper_connection", true);

        // PLE (layer 1 when ple_layer_ids = [2])
        int ple_idx = cfg.ple_index_for_layer(l);
        if (ple_idx >= 0) {
            lw.ple.present = true;
            lw.ple.ple_index = ple_idx;
            std::string pp = lp + ".ple";
            lw.ple.conv1d_w = load_bf16(pp + ".conv1d.weight");
            lw.ple.key_proj = load_bf16(pp + ".key_proj.weight");
            lw.ple.value_proj = load_bf16(pp + ".value_proj.weight");
            lw.ple.norm_conv = load_bf16(pp + ".norm_conv.weight");
            lw.ple.norm_key = load_bf16(pp + ".norm_key.weight");
            lw.ple.norm_query = load_bf16(pp + ".norm_query.weight");

            std::string ep = pp + ".ple_embedding";
            lw.ple.d_layer_multipliers = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".layer_multipliers", scratch));
            lw.ple.d_head_vocab_sizes = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".ngram_heads_vocab_sizes", scratch));
            lw.ple.d_head_offsets = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".ngram_heads_offsets", scratch));

            if (st.has(ep + ".ngram_embedding.weight_scale")) {
                st.read_into(ep + ".ngram_embedding.weight_scale", &lw.ple.ngram_weight_scale, sizeof(float));
            }
            fprintf(stderr, "[warpgrid-qwen4] Loading %d FP8 PLE n-gram shards (scale=%.6f)...\n",
                    cfg.split_ngram_parts, lw.ple.ngram_weight_scale);
            lw.ple.h_shard_ptrs.resize(cfg.split_ngram_parts);
            for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                if (s == 0) {
                    const auto& m = st.info(sname);
                    lw.ple.rows_per_shard = m.shape[0];
                }
                lw.ple.h_shard_ptrs[s] = reinterpret_cast<uint8_t*>(st.load_to_gpu(sname, scratch));
            }
            lw.ple.d_shard_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(sizeof(uint8_t*) * cfg.split_ngram_parts));
            Q4_CUDA_CHECK(cudaMemcpy(lw.ple.d_shard_ptrs, lw.ple.h_shard_ptrs.data(),
                                     sizeof(uint8_t*) * cfg.split_ngram_parts, cudaMemcpyHostToDevice));
        }

        if (lw.is_linear) {
            std::string ap = lp + ".linear_attn";
            lw.lin_A_log = load_bf16(ap + ".A_log");
            lw.lin_dt_bias = load_bf16(ap + ".dt_bias");
            lw.lin_conv1d_w = load_bf16(ap + ".conv1d.weight");
            lw.lin_in_proj_qkv = load_bf16(ap + ".in_proj_qkv.weight");
            lw.lin_in_proj_z = load_bf16(ap + ".in_proj_z.weight");
            lw.lin_in_proj_a = load_bf16(ap + ".in_proj_a.weight");
            lw.lin_in_proj_b = load_bf16(ap + ".in_proj_b.weight");
            lw.lin_norm_w = load_bf16(ap + ".norm.weight");
            lw.lin_out_proj = load_bf16(ap + ".out_proj.weight");
        } else {
            std::string ap = lp + ".self_attn";
            lw.attn_q_proj = load_bf16(ap + ".q_proj.weight");
            lw.attn_k_proj = load_bf16(ap + ".k_proj.weight");
            lw.attn_v_proj = load_bf16(ap + ".v_proj.weight");
            lw.attn_o_proj = load_bf16(ap + ".o_proj.weight");
            lw.attn_q_norm = load_bf16(ap + ".q_norm.weight");
            lw.attn_k_norm = load_bf16(ap + ".k_norm.weight");
            lw.idx_qk_proj = load_bf16(ap + ".indexer.index_qk_proj.weight");
            lw.idx_q_norm = load_bf16(ap + ".indexer.q_layernorm.weight");
            lw.idx_k_norm = load_bf16(ap + ".indexer.k_layernorm.weight");
        }

        // MoE router + shared expert
        std::string mp = lp + ".mlp";
        lw.moe_gate = load_bf16(mp + ".gate.weight");
        lw.shared_gate_proj = load_bf16(mp + ".shared_expert.gate_proj.weight");
        lw.shared_up_proj = load_bf16(mp + ".shared_expert.up_proj.weight");
        lw.shared_down_proj = load_bf16(mp + ".shared_expert.down_proj.weight");
        lw.shared_expert_gate = load_bf16(mp + ".shared_expert_gate.weight");

        // Pack 256 NVFP4 experts contiguously
        for (int e = 0; e < E; ++e) {
            std::string ep = mp + ".experts." + std::to_string(e);
            st.read_into(ep + ".gate_proj.weight", h_wg.data() + (size_t)e * gate_w_one, gate_w_one);
            st.read_into(ep + ".gate_proj.weight_scale", h_wg_sc.data() + (size_t)e * gate_sc_one, gate_sc_one);
            st.read_into(ep + ".gate_proj.weight_scale_2", &h_wg_gs[e], sizeof(float));

            st.read_into(ep + ".up_proj.weight", h_wu.data() + (size_t)e * gate_w_one, gate_w_one);
            st.read_into(ep + ".up_proj.weight_scale", h_wu_sc.data() + (size_t)e * gate_sc_one, gate_sc_one);
            st.read_into(ep + ".up_proj.weight_scale_2", &h_wu_gs[e], sizeof(float));

            st.read_into(ep + ".down_proj.weight", h_wd.data() + (size_t)e * down_w_one, down_w_one);
            st.read_into(ep + ".down_proj.weight_scale", h_wd_sc.data() + (size_t)e * down_sc_one, down_sc_one);
            st.read_into(ep + ".down_proj.weight_scale_2", &h_wd_gs[e], sizeof(float));
        }

        lw.w_gate    = reinterpret_cast<uint8_t*>(gpu_alloc(h_wg.size()));
        lw.w_gate_sc = reinterpret_cast<uint8_t*>(gpu_alloc(h_wg_sc.size()));
        lw.w_gate_gs = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * E));
        lw.w_up      = reinterpret_cast<uint8_t*>(gpu_alloc(h_wu.size()));
        lw.w_up_sc   = reinterpret_cast<uint8_t*>(gpu_alloc(h_wu_sc.size()));
        lw.w_up_gs   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * E));
        lw.w_down    = reinterpret_cast<uint8_t*>(gpu_alloc(h_wd.size()));
        lw.w_down_sc = reinterpret_cast<uint8_t*>(gpu_alloc(h_wd_sc.size()));
        lw.w_down_gs = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * E));

        Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate,    h_wg.data(),    h_wg.size(),    cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate_sc, h_wg_sc.data(), h_wg_sc.size(), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate_gs, h_wg_gs.data(), sizeof(float) * E, cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_up,      h_wu.data(),    h_wu.size(),    cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_up_sc,   h_wu_sc.data(), h_wu_sc.size(), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_up_gs,   h_wu_gs.data(), sizeof(float) * E, cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_down,    h_wd.data(),    h_wd.size(),    cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_down_sc, h_wd_sc.data(), h_wd_sc.size(), cudaMemcpyHostToDevice));
        Q4_CUDA_CHECK(cudaMemcpy(lw.w_down_gs, h_wd_gs.data(), sizeof(float) * E, cudaMemcpyHostToDevice));
    }

    // Allocate per-slot state
    int n_lin = cfg.num_linear_layers();
    int n_full = cfg.num_full_layers();
    int max_groups = max_seq_len / cfg.indexer_compress_ratio + 2;
    int lin_conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
                       cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    int hc_D = cfg.hc_count * D;
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;

    slots.resize(max_slots);
    for (int s = 0; s < max_slots; ++s) {
        auto& sl = slots[s];
        sl.lin_conv_state.resize(n_lin);
        sl.lin_ssm_state.resize(n_lin);
        for (int i = 0; i < n_lin; ++i) {
            sl.lin_conv_state[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim));
            sl.lin_ssm_state[i] = reinterpret_cast<float*>(
                gpu_alloc(sizeof(float) * cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim));
        }
        sl.k_cache.resize(n_full);
        sl.v_cache.resize(n_full);
        sl.idx_k_tail.resize(n_full);
        sl.idx_comp_k.resize(n_full);
        for (int i = 0; i < n_full; ++i) {
            size_t kv_bytes = sizeof(__nv_bfloat16) * (size_t)max_seq_len * cfg.num_key_value_heads * cfg.head_dim;
            sl.k_cache[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
            sl.v_cache[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
            sl.idx_k_tail[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim));
            sl.idx_comp_k[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_groups * cfg.indexer_head_dim));
        }
        sl.ple_tok_hist = reinterpret_cast<int64_t*>(gpu_alloc(sizeof(int64_t) * (cfg.ngram_size - 1)));
        sl.ple_conv_state = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * ple_conv_state_len * hc_D));
        reset_cache(s);
    }

    // Allocate scratch buffers
    size_t T = (size_t)max_batch_tokens;
    d_tokens       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T));
    d_argmax       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_embed        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_hyper        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hyper_norm   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hc_down      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.hc_lowrank));
    d_hc_up        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hc_inj       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.hc_count));
    d_mixed        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_sub_out      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));

    d_ple_emb      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.ple_embed_dim));
    d_ple_key      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_val      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_ple_qnorm    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_gv       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_gv_norm  = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));

    d_lin_qkv      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * lin_conv_dim));
    d_lin_qkv_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * lin_conv_dim));
    d_lin_z        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads * cfg.linear_value_head_dim));
    d_lin_a        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads));
    d_lin_b        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads));
    d_lin_out      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads * cfg.linear_value_head_dim));

    int q_dim = cfg.num_attention_heads * cfg.head_dim;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    int idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
    int grp_budget = cfg.indexer_budget / cfg.indexer_compress_ratio;

    d_attn_qproj   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim * 2));
    d_attn_q       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_attn_gate    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_attn_k       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * kv_dim));
    d_attn_v       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * kv_dim));
    d_attn_out     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_idx_qk       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * idx_qk_dim));
    d_idx_q        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * idx_q_dim));
    d_qsa_scores   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * T * max_groups));
    d_qsa_sel      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * grp_budget));

    d_router_logits = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * E));
    d_topk_ids      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_topk_weights  = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * T * cfg.num_experts_per_tok));
    d_moe_act       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.num_experts_per_tok * inter));
    d_shared_gate   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.shared_expert_intermediate_size));
    d_shared_up     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.shared_expert_intermediate_size));
    d_shared_out    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_shared_glogit = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T));

    d_logits        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * cfg.vocab_size));

    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid-qwen4] Loaded in %.2f s\n", load_s);
}

void Qwen4Model::reset_cache(int slot_id) {
    auto& sl = slots[slot_id];
    int lin_conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
                       cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    size_t conv_bytes = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
    size_t ssm_bytes = sizeof(float) * cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (size_t i = 0; i < sl.lin_conv_state.size(); ++i) {
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_conv_state[i], 0, conv_bytes, stream));
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_ssm_state[i], 0, ssm_bytes, stream));
    }
    size_t tail_bytes = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (size_t i = 0; i < sl.idx_k_tail.size(); ++i) {
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.idx_k_tail[i], 0, tail_bytes, stream));
    }
    int64_t init_hist[2] = { cfg.eos_token_id, cfg.eos_token_id };
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, init_hist, sizeof(init_hist), cudaMemcpyHostToDevice, stream));
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Q4_CUDA_CHECK(cudaMemsetAsync(sl.ple_conv_state, 0,
                                  sizeof(__nv_bfloat16) * ple_conv_state_len * cfg.hc_count * cfg.hidden_size, stream));
}

void Qwen4Model::forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = cfg.shared_expert_intermediate_size;
    const int lin_conv_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim * 2 +
                             cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    const int val_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
    const int q_dim = cfg.num_attention_heads * cfg.head_dim;
    const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, cudaMemcpyHostToDevice, stream));
    launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
    launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject) {
        launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        gemm_bf16(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, d_hc_down);
        launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
        gemm_bf16(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, d_hc_up);
        launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
        if (compute_inject) {
            gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
        }
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];

        // 1. Optional PLE N-gram injection (layer 1)
        if (lw.ple.present) {
            launch_qwen4_ple_ngram_lookup(
                d_tokens, T, cfg.eos_token_id, sl.ple_tok_hist,
                lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                d_ple_emb, stream);
            gemm_bf16(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            gemm_bf16(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            // d_hyper += d_ple_gv + dilated_conv1d_silu(d_ple_gv_norm)
            int n_hc = T * hc_D;
            qwen4_bf16_add_inplace_kernel<<<(n_hc + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, n_hc);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream);
        }

        // 2. Attention Hyper-Connection pre-mix
        run_hc_pre(lw.attn_hc, true);

        // 3. Linear Attention (Gated DeltaNet) or Full Attention (QSA)
        if (lw.is_linear) {
            gemm_bf16(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, d_lin_qkv);
            gemm_bf16(T, val_dim, D, d_mixed, lw.lin_in_proj_z, d_lin_z);
            gemm_bf16(T, cfg.linear_num_value_heads, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
            gemm_bf16(T, cfg.linear_num_value_heads, D, d_mixed, lw.lin_in_proj_b, d_lin_b);

            launch_qwen4_causal_conv1d_silu(
                d_lin_qkv, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], d_lin_qkv_conv,
                T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream);

            launch_qwen4_gated_delta_rule(
                d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                T, cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_value_head_dim, stream);

            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, d_lin_z, lw.lin_norm_w, d_lin_out,
                T * cfg.linear_num_value_heads, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);

            gemm_bf16(T, D, val_dim, d_lin_out, lw.lin_out_proj, d_sub_out);
        } else {
            gemm_bf16(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, d_attn_qproj);
            gemm_bf16(T, kv_dim, D, d_mixed, lw.attn_k_proj, d_attn_k);
            gemm_bf16(T, kv_dim, D, d_mixed, lw.attn_v_proj, d_attn_v);
            gemm_bf16(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, d_idx_qk);

            launch_qwen4_attn_qk_prep_and_cache(
                d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                T, start_pos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);

            launch_qwen4_qsa_prep_and_compress(
                d_idx_qk, lw.idx_q_norm, lw.idx_k_norm,
                d_idx_q, sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                T, start_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream);

            launch_qwen4_sparse_attn(
                d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                T, start_pos, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                stream);

            gemm_bf16(T, D, q_dim, d_attn_out, lw.attn_o_proj, d_sub_out);
        }

        // 4. Attention Hyper-Connection inject
        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);

        // 5. MLP Hyper-Connection pre-mix
        run_hc_pre(lw.mlp_hc, true);

        // 6. Sparse MoE (256 NVFP4 experts, top-8) + Gated Shared Expert
        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        launch_qwen4_moe_nvfp4(
            d_mixed, d_topk_ids, d_topk_weights,
            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
            lw.w_down, lw.w_down_sc, lw.w_down_gs,
            d_moe_act, d_sub_out, T, D, inter, K, stream);

        gemm_bf16(T, sh_inter, D, d_mixed, lw.shared_gate_proj, d_shared_gate);
        gemm_bf16(T, sh_inter, D, d_mixed, lw.shared_up_proj, d_shared_up);
        launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
        gemm_bf16(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, d_shared_out);
        gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
        launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);

        // 7. MLP Hyper-Connection inject
        launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
    }

    // Final Hyper-Connection mixer -> d_mixed [T, D]
    run_hc_pre(final_hc, false);
}

int32_t Qwen4Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    forward_hidden(h_tokens, T, start_pos, slot_id);
    const __nv_bfloat16* last_h = d_mixed + (size_t)(T - 1) * cfg.hidden_size;
    gemm_bf16(1, cfg.vocab_size, cfg.hidden_size, last_h, lm_head_w, d_logits);
    launch_qwen4_argmax(d_logits, cfg.vocab_size, d_argmax, stream);
    int32_t tok = 0;
    Q4_CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    return tok;
}

void Qwen4Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    forward_hidden(h_tokens, T, start_pos, slot_id);
    const __nv_bfloat16* last_h = d_mixed + (size_t)(T - 1) * cfg.hidden_size;
    gemm_bf16(1, cfg.vocab_size, cfg.hidden_size, last_h, lm_head_w, d_logits);
    h_logits.resize(cfg.vocab_size);
    std::vector<__nv_bfloat16> h_bf16(cfg.vocab_size);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_bf16.data(), d_logits, sizeof(__nv_bfloat16) * cfg.vocab_size, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < cfg.vocab_size; ++i) {
        h_logits[i] = __bfloat162float(h_bf16[i]);
    }
}

void Qwen4Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
    }
}

void Qwen4Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    h_logits_flat.resize((size_t)B * cfg.vocab_size);
    std::vector<float> tmp;
    for (int b = 0; b < B; ++b) {
        forward_logits(&h_tokens[b], 1, h_positions[b], tmp, h_slots[b]);
        std::memcpy(h_logits_flat.data() + (size_t)b * cfg.vocab_size, tmp.data(), sizeof(float) * cfg.vocab_size);
    }
}

} // namespace ink
