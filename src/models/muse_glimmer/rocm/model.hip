#include "models/muse_glimmer/rocm/model.hpp"
#include "models/muse_glimmer/slot_state_format.hpp"
#include "hicache_policy.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ink {

#define MG_CHECK_HIP(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(_e)); \
    } \
} while (0)

#define MG_CHECK_HIPBLAS(call) do { \
    hipblasStatus_t _s = (call); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("hipBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

MuseGlimmerModel::~MuseGlimmerModel() {
    shutdown_tp_workers();
    destroy_graphs();
    free_vision_runtime_rocm();
    if (h_sampled_sums_pin) {
        (void)hipHostFree(h_sampled_sums_pin);
        h_sampled_sums_pin = nullptr;
    }
    if (h_sampled_cands_pin) {
        (void)hipHostFree(h_sampled_cands_pin);
        h_sampled_cands_pin = nullptr;
    }
    for (void* p : owned_allocs) {
        if (p) (void)hipFree(p);
    }
    owned_allocs.clear();
    if (hipblas) {
        (void)hipblasDestroy(hipblas);
        hipblas = nullptr;
    }
    if (stream) {
        (void)hipStreamDestroy(stream);
        stream = nullptr;
    }
}

void MuseGlimmerModel::destroy_graphs() {
    for (auto& g : decode_graphs) {
        if (g) {
            (void)hipGraphExecDestroy(g);
            g = nullptr;
        }
    }
    decode_graphs.clear();
    for (auto& arr : verify_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    verify_graphs.clear();
    for (auto& arr : verify_logits_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)hipGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    verify_logits_graphs.clear();
    for (auto& g : batch_decode_graphs) {
        if (g) {
            (void)hipGraphExecDestroy(g);
            g = nullptr;
        }
    }
    batch_decode_graphs.clear();
    for (auto& g : batch_cascade_graphs) {
        if (g) {
            (void)hipGraphExecDestroy(g);
            g = nullptr;
        }
    }
    batch_cascade_graphs.clear();
    batch_cascade_prefix_lens.clear();
}

void* MuseGlimmerModel::gpu_alloc(size_t bytes) {
    const size_t alloc_b = std::max<size_t>(bytes, 16u);
    void* p = nullptr;
    int dev = 0;
    int integrated = 0;
    const bool is_integrated = unified_memory_ ||
        (hipGetDevice(&dev) == hipSuccess &&
         hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, dev) == hipSuccess &&
         integrated != 0);
    if (is_integrated) {
        size_t free_b = 0u, total_b = 0u;
        if (hipMemGetInfo(&free_b, &total_b) == hipSuccess &&
            muse_glimmer_rocm_uma_should_spill_managed(true, free_b, alloc_b)) {
            if (hipMallocManaged(&p, alloc_b) == hipSuccess) {
                owned_allocs.push_back(p);
                return p;
            }
            p = nullptr;
        }
    }
    hipError_t err = hipMalloc(&p, alloc_b);
    if (err != hipSuccess && is_integrated) {
        err = hipMallocManaged(&p, alloc_b);
    }
    MG_CHECK_HIP(err);
    owned_allocs.push_back(p);
    return p;
}

void MuseGlimmerModel::gpu_free(void* ptr) {
    if (!ptr) return;
    auto it = std::find(owned_allocs.begin(), owned_allocs.end(), ptr);
    if (it != owned_allocs.end()) {
        *it = owned_allocs.back();
        owned_allocs.pop_back();
    }
    (void)hipFree(ptr);
}

void MuseGlimmerModel::release_nvfp4_weight(MuseGlimmerNvfp4Weight& w) {
    if (!w.borrowed) {
        gpu_free(w.fp4);
        gpu_free(w.sc);
    }
    w = MuseGlimmerNvfp4Weight{};
}

__hip_bfloat16* MuseGlimmerModel::load_bf16_tensor(const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("Expected BF16 tensor for " + name + ", got " + info.dtype);
    }
    std::vector<uint8_t> h_buf(info.nbytes);
    st.read_into(name, h_buf.data(), h_buf.size());
    auto* d_ptr = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(h_buf.size()));
    MG_CHECK_HIP(hipMemcpy(d_ptr, h_buf.data(), h_buf.size(), hipMemcpyHostToDevice));
    weight_bytes_total_ += h_buf.size();
    return d_ptr;
}

MuseGlimmerNvfp4Weight MuseGlimmerModel::load_nvfp4_tensor(const std::string& prefix, int N, int K) {
    return load_nvfp4_tensor_sharded(prefix, N, K, 0, N, 0, K);
}

MuseGlimmerNvfp4Weight MuseGlimmerModel::load_nvfp4_tensor_sharded(
    const std::string& prefix, int full_N, int full_K,
    int row_start, int local_N, int col_start, int local_K) {
    const std::string w_name = prefix + ".weight";
    const std::string sc_name = prefix + ".weight_scale";
    const std::string gs_name = prefix + ".weight_scale_2";
    if (!st.has(w_name) || !st.has(sc_name) || !st.has(gs_name)) {
        throw std::runtime_error("Missing NVFP4 tensor components for " + prefix);
    }
    const auto& wi = st.info(w_name);
    const auto& sci = st.info(sc_name);
    const auto& gsi = st.info(gs_name);
    if (wi.dtype != "U8") {
        throw std::runtime_error("Expected U8 NVFP4 weight for " + w_name + ", got " + wi.dtype);
    }
    if ((col_start & 15) != 0 || (local_K & 15) != 0) {
        throw std::runtime_error("NVFP4 sharded K must be 16-aligned for " + prefix);
    }
    MuseGlimmerNvfp4Weight w;
    w.N = local_N;
    w.K = local_K;

    std::vector<uint8_t> h_w_full(wi.nbytes);
    st.read_into(w_name, h_w_full.data(), h_w_full.size());
    std::vector<uint8_t> h_sc_full(sci.nbytes);
    st.read_into(sc_name, h_sc_full.data(), h_sc_full.size());

    const size_t full_w_row = static_cast<size_t>(full_K) >> 1;
    const size_t full_sc_row = static_cast<size_t>(full_K) >> 4;
    const size_t loc_w_row = static_cast<size_t>(local_K) >> 1;
    const size_t loc_sc_row = static_cast<size_t>(local_K) >> 4;
    const size_t col_w_off = static_cast<size_t>(col_start) >> 1;
    const size_t col_sc_off = static_cast<size_t>(col_start) >> 4;

    const uint8_t* w_src = h_w_full.data();
    const uint8_t* sc_src = h_sc_full.data();
    size_t w_bytes = h_w_full.size();
    size_t sc_bytes = h_sc_full.size();
    std::vector<uint8_t> h_w_shard;
    std::vector<uint8_t> h_sc_shard;
    if (row_start != 0 || local_N != full_N || col_start != 0 || local_K != full_K) {
        w_bytes = static_cast<size_t>(local_N) * loc_w_row;
        sc_bytes = static_cast<size_t>(local_N) * loc_sc_row;
        if (col_start == 0 && local_K == full_K) {
            w_src = h_w_full.data() + static_cast<size_t>(row_start) * full_w_row;
            sc_src = h_sc_full.data() + static_cast<size_t>(row_start) * full_sc_row;
        } else {
            h_w_shard.resize(w_bytes);
            h_sc_shard.resize(sc_bytes);
            for (int r = 0; r < local_N; ++r) {
                const size_t sr = static_cast<size_t>(row_start + r);
                std::memcpy(h_w_shard.data() + static_cast<size_t>(r) * loc_w_row,
                            h_w_full.data() + sr * full_w_row + col_w_off, loc_w_row);
                std::memcpy(h_sc_shard.data() + static_cast<size_t>(r) * loc_sc_row,
                            h_sc_full.data() + sr * full_sc_row + col_sc_off, loc_sc_row);
            }
            w_src = h_w_shard.data();
            sc_src = h_sc_shard.data();
        }
    }

    w.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(w_bytes));
    MG_CHECK_HIP(hipMemcpy(w.fp4, w_src, w_bytes, hipMemcpyHostToDevice));

    w.sc = reinterpret_cast<uint8_t*>(gpu_alloc(sc_bytes));
    MG_CHECK_HIP(hipMemcpy(w.sc, sc_src, sc_bytes, hipMemcpyHostToDevice));

    if (gsi.dtype == "F32") {
        st.read_into(gs_name, &w.global_scale, sizeof(float));
    } else if (gsi.dtype == "BF16") {
        uint16_t u16 = 0;
        st.read_into(gs_name, &u16, sizeof(uint16_t));
        uint32_t bits = (uint32_t)u16 << 16;
        std::memcpy(&w.global_scale, &bits, sizeof(float));
    } else {
        throw std::runtime_error("Unsupported weight_scale_2 dtype " + gsi.dtype + " for " + gs_name);
    }
    weight_bytes_total_ += w_bytes + sc_bytes;
    return w;
}

void MuseGlimmerModel::load_nvfp4_qkvg_fused_sharded(
    const std::string& layer_prefix, int full_Qdim, int full_KVdim, int D,
    int q_row_start, int Qdim, int kv_row_start, int KVdim,
    MuseGlimmerLayerWeightsRocm& lw) {
    const MuseGlimmerFusedQkvgLayout layout = muse_glimmer_fused_qkvg_layout(Qdim, KVdim, D);
    if (layout.N_total <= 0) {
        throw std::runtime_error("Invalid dimensions for fused QKVG NVFP4 weight");
    }
    MuseGlimmerNvfp4Weight qkvg{};
    qkvg.N = layout.N_total;
    qkvg.K = D;
    qkvg.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_fp4_bytes));
    qkvg.sc = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_sc_bytes));
    qkvg.borrowed = false;
    weight_bytes_total_ += layout.total_fp4_bytes + layout.total_sc_bytes;

    const size_t w_row = static_cast<size_t>(D >> 1);
    const size_t sc_row = static_cast<size_t>(D >> 4);
    auto copy_part = [&](const std::string& suffix, int full_N, int row_start, int local_N,
                         size_t fp4_off, size_t sc_off, MuseGlimmerNvfp4Weight& dst) {
        const std::string prefix = layer_prefix + suffix;
        const std::string w_name = prefix + ".weight";
        const std::string sc_name = prefix + ".weight_scale";
        const std::string gs_name = prefix + ".weight_scale_2";
        if (!st.has(w_name) || !st.has(sc_name) || !st.has(gs_name)) {
            throw std::runtime_error("Missing NVFP4 tensor components for " + prefix);
        }
        const auto& wi = st.info(w_name);
        const auto& sci = st.info(sc_name);
        const auto& gsi = st.info(gs_name);
        if (wi.dtype != "U8") {
            throw std::runtime_error("Expected U8 NVFP4 weight for " + w_name + ", got " + wi.dtype);
        }
        std::vector<uint8_t> h_w(wi.nbytes);
        st.read_into(w_name, h_w.data(), h_w.size());
        std::vector<uint8_t> h_sc(sci.nbytes);
        st.read_into(sc_name, h_sc.data(), h_sc.size());

        const size_t w_bytes = static_cast<size_t>(local_N) * w_row;
        const size_t sc_bytes = static_cast<size_t>(local_N) * sc_row;
        const uint8_t* w_src = h_w.data() + static_cast<size_t>(row_start) * w_row;
        const uint8_t* sc_src = h_sc.data() + static_cast<size_t>(row_start) * sc_row;
        (void)full_N;
        MG_CHECK_HIP(hipMemcpy(qkvg.fp4 + fp4_off, w_src, w_bytes, hipMemcpyHostToDevice));
        MG_CHECK_HIP(hipMemcpy(qkvg.sc + sc_off, sc_src, sc_bytes, hipMemcpyHostToDevice));

        dst = MuseGlimmerNvfp4Weight{};
        dst.fp4 = qkvg.fp4 + fp4_off;
        dst.sc = qkvg.sc + sc_off;
        dst.N = local_N;
        dst.K = D;
        dst.borrowed = true;
        if (gsi.dtype == "F32") {
            st.read_into(gs_name, &dst.global_scale, sizeof(float));
        } else if (gsi.dtype == "BF16") {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            uint32_t bits = (uint32_t)u16 << 16;
            std::memcpy(&dst.global_scale, &bits, sizeof(float));
        } else {
            throw std::runtime_error("Unsupported weight_scale_2 dtype " + gsi.dtype + " for " + gs_name);
        }
    };

    copy_part(".self_attn.q_proj", full_Qdim, q_row_start, Qdim, layout.q_fp4_off, layout.q_sc_off, lw.q_proj);
    copy_part(".self_attn.k_proj", full_KVdim, kv_row_start, KVdim, layout.k_fp4_off, layout.k_sc_off, lw.k_proj);
    copy_part(".self_attn.v_proj", full_KVdim, kv_row_start, KVdim, layout.v_fp4_off, layout.v_sc_off, lw.v_proj);
    copy_part(".self_attn.gate_proj", full_Qdim, q_row_start, Qdim, layout.g_fp4_off, layout.g_sc_off, lw.gate_proj);
    qkvg.global_scale = lw.q_proj.global_scale;
    lw.qkvg_proj = qkvg;
}

void MuseGlimmerModel::load_nvfp4_gate_up_fused_sharded(
    const std::string& layer_prefix, int full_I, int D,
    int inter_start, int I,
    MuseGlimmerLayerWeightsRocm& lw) {
    const MuseGlimmerFusedGateUpLayout layout = muse_glimmer_fused_gate_up_layout(I, D);
    if (layout.N_total <= 0) {
        throw std::runtime_error("Invalid dimensions for fused gate_up NVFP4 weight");
    }
    MuseGlimmerNvfp4Weight gu{};
    gu.N = layout.N_total;
    gu.K = D;
    gu.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_fp4_bytes));
    gu.sc = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_sc_bytes));
    gu.borrowed = false;
    weight_bytes_total_ += layout.total_fp4_bytes + layout.total_sc_bytes;

    const size_t w_row = static_cast<size_t>(D >> 1);
    const size_t sc_row = static_cast<size_t>(D >> 4);
    auto copy_part = [&](const std::string& suffix, size_t fp4_off, size_t sc_off, MuseGlimmerNvfp4Weight& dst) {
        const std::string prefix = layer_prefix + suffix;
        const std::string w_name = prefix + ".weight";
        const std::string sc_name = prefix + ".weight_scale";
        const std::string gs_name = prefix + ".weight_scale_2";
        if (!st.has(w_name) || !st.has(sc_name) || !st.has(gs_name)) {
            throw std::runtime_error("Missing NVFP4 tensor components for " + prefix);
        }
        const auto& wi = st.info(w_name);
        const auto& sci = st.info(sc_name);
        const auto& gsi = st.info(gs_name);
        if (wi.dtype != "U8") {
            throw std::runtime_error("Expected U8 NVFP4 weight for " + w_name + ", got " + wi.dtype);
        }
        std::vector<uint8_t> h_w(wi.nbytes);
        st.read_into(w_name, h_w.data(), h_w.size());
        std::vector<uint8_t> h_sc(sci.nbytes);
        st.read_into(sc_name, h_sc.data(), h_sc.size());

        const size_t w_bytes = static_cast<size_t>(I) * w_row;
        const size_t sc_bytes = static_cast<size_t>(I) * sc_row;
        const uint8_t* w_src = h_w.data() + static_cast<size_t>(inter_start) * w_row;
        const uint8_t* sc_src = h_sc.data() + static_cast<size_t>(inter_start) * sc_row;
        (void)full_I;
        MG_CHECK_HIP(hipMemcpy(gu.fp4 + fp4_off, w_src, w_bytes, hipMemcpyHostToDevice));
        MG_CHECK_HIP(hipMemcpy(gu.sc + sc_off, sc_src, sc_bytes, hipMemcpyHostToDevice));

        dst = MuseGlimmerNvfp4Weight{};
        dst.fp4 = gu.fp4 + fp4_off;
        dst.sc = gu.sc + sc_off;
        dst.N = I;
        dst.K = D;
        dst.borrowed = true;
        if (gsi.dtype == "F32") {
            st.read_into(gs_name, &dst.global_scale, sizeof(float));
        } else if (gsi.dtype == "BF16") {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            uint32_t bits = (uint32_t)u16 << 16;
            std::memcpy(&dst.global_scale, &bits, sizeof(float));
        } else {
            throw std::runtime_error("Unsupported weight_scale_2 dtype " + gsi.dtype + " for " + gs_name);
        }
    };

    copy_part(".mlp.gate_proj", layout.gate_fp4_off, layout.gate_sc_off, lw.mlp_gate_proj);
    copy_part(".mlp.up_proj", layout.up_fp4_off, layout.up_sc_off, lw.mlp_up_proj);
    gu.global_scale = lw.mlp_gate_proj.global_scale;
    lw.mlp_gate_up_proj = gu;
}

void MuseGlimmerModel::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    model_dir_ = model_dir;
    cfg = MuseGlimmerConfig::load(model_dir + "/config.json");
    logit_softcap_ = cfg.final_logit_softcapping;
    cfg.final_logit_softcapping = 0.0f;
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    max_batch_tokens = std::max(1, max_chunk);
    max_slots = std::max(1, n_slots);
    num_snapshots = 0;
    num_kv_blocks = std::max(1, ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize) * max_slots);

    int dev = 0;
    MG_CHECK_HIP(hipGetDevice(&dev));
    hipDeviceProp_t prop{};
    MG_CHECK_HIP(hipGetDeviceProperties(&prop, dev));
    const bool is_cdna_large_vram =
        std::strncmp(prop.gcnArchName, "gfx950", 6) == 0 ||
        std::strncmp(prop.gcnArchName, "gfx942", 6) == 0;
    max_batch_tokens = muse_glimmer_rocm_default_max_chunk(
        max_batch_tokens, max_chunk_explicit, is_cdna_large_vram, prop.totalGlobalMem);
    gpu_name_ = prop.name;
    vram_total_mib_ = (double)prop.totalGlobalMem / (1024.0 * 1024.0);
    unified_memory_ = (prop.integrated != 0);
    cu_count_ = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 40;
    rocm_prefill_opts_ = muse_glimmer_rocm_prefill_opts_from_env();
    prefill_cpu_topk64_ = rocm_prefill_opts_.prefill_cpu_topk64;

    MG_CHECK_HIP(hipStreamCreate(&stream));
    MG_CHECK_HIPBLAS(hipblasCreate(&hipblas));
    MG_CHECK_HIPBLAS(hipblasSetStream(hipblas, stream));

    st.open(model_dir);

    const std::string lm_prefix = st.has("model.language_model.embed_tokens.weight")
                                      ? "model.language_model"
                                      : "model";

    if (tp_size < 1) throw std::runtime_error("tp_size must be >= 1");
    if (tp_rank < 0 || tp_rank >= tp_size) throw std::runtime_error("tp_rank out of range");
    if (cfg.num_attention_heads % tp_size != 0) {
        throw std::runtime_error("MuseGlimmer num_attention_heads not divisible by tp_size");
    }
    if (cfg.intermediate_size % tp_size != 0 || ((cfg.intermediate_size / tp_size) & 15) != 0) {
        throw std::runtime_error("MuseGlimmer intermediate_size must be divisible by tp_size with 16-aligned shard");
    }
    tp_q_heads_ = cfg.num_attention_heads / tp_size;
    tp_q_head_start_ = tp_rank * tp_q_heads_;
    if (cfg.num_key_value_heads >= tp_size && (cfg.num_key_value_heads % tp_size) == 0) {
        tp_kv_heads_ = cfg.num_key_value_heads / tp_size;
        tp_kv_head_start_ = tp_rank * tp_kv_heads_;
    } else if (tp_size % cfg.num_key_value_heads == 0) {
        tp_kv_heads_ = 1;
        tp_kv_head_start_ = (tp_rank * cfg.num_key_value_heads) / tp_size;
    } else {
        tp_kv_heads_ = cfg.num_key_value_heads;
        tp_kv_head_start_ = 0;
    }
    tp_inter_local_ = cfg.intermediate_size / tp_size;
    tp_inter_start_ = tp_rank * tp_inter_local_;
    if (tp_size > 1) {
        if (!dflash2_dir.empty() || spec_ngram || draft_k > 0) {
            throw std::runtime_error("MuseGlimmer TP > 1 does not yet support speculative decoding (--dflash2 / --spec-ngram / --draft-k)");
        }
        use_hip_graph = false;
        tp_comm.init(tp_size, tp_rank, tp_master);
    }

    const int D = cfg.hidden_size;
    const int full_I = cfg.intermediate_size;
    const int full_Qdim = cfg.num_attention_heads * cfg.head_dim;
    const int full_KVdim = cfg.num_key_value_heads * cfg.head_dim;
    const int I = tp_inter_local_;
    const int Qdim = tp_q_heads_ * cfg.head_dim;
    const int KVdim = tp_kv_heads_ * cfg.head_dim;

    const int sliding_kv_cap = cfg.sliding_kv_cap_for(max_seq_len, max_batch_tokens);
    inplace_max_trunc_ = cfg.inplace_max_truncate_for(max_seq_len, max_batch_tokens);

    pp_layer_start = 0;
    pp_layer_end = cfg.num_hidden_layers - 1;
    tp_failed_over_ = false;
    lm_prefix_ = lm_prefix;
    sliding_kv_cap_ = sliding_kv_cap;
    {
        const uint64_t w_elems = 3ull * (uint64_t)full_Qdim * (uint64_t)D +
                                 2ull * (uint64_t)full_KVdim * (uint64_t)D +
                                 3ull * (uint64_t)full_I * (uint64_t)D;
        const uint64_t w_bytes = (w_elems * 9ull) / 16ull;
        const uint64_t avg_kv_cap = (uint64_t)(
            (uint64_t)cfg.num_sliding_layers() * (uint64_t)sliding_kv_cap +
            (uint64_t)cfg.num_full_layers() * (uint64_t)max_seq_len) /
            (uint64_t)std::max(1, cfg.num_hidden_layers);
        const uint64_t kv_per_layer = 4ull * (uint64_t)max_slots * avg_kv_cap * (uint64_t)full_KVdim;
        pp_bytes_per_layer_ = std::max<uint64_t>(1ull, w_bytes + kv_per_layer);
    }

    auto load_local_layers = [&](int ls, int le, uint64_t& out_used, uint64_t& out_total) -> bool {
        return load_pp_layer_range(ls, le, pp_cfg.role == PpRole::Tail, out_used, out_total);
    };

    auto load_stage_with_tp = [&](int ls, int le, uint64_t& agg_used, uint64_t& agg_total) -> bool {
        if (tp_size > 1 && tp_rank == 0) {
            int32_t rng[2] = {ls, le};
            tp_comm.ctrl.broadcast_bytes(rng, sizeof(rng));
        }
        uint64_t my_used = 0, my_total = 0;
        bool ok = load_local_layers(ls, le, my_used, my_total);
        agg_used = my_used;
        agg_total = my_total;
        if (tp_size > 1 && tp_rank == 0) {
            for (int r = 1; r < tp_size; ++r) {
                uint64_t peer_mem[2] = {0, 0};
                tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), peer_mem, sizeof(peer_mem));
                agg_used += peer_mem[0];
                agg_total += peer_mem[1];
            }
        }
        return ok;
    };

    if (kvqsa_cfg.enabled() && block_sparse_cfg.enabled) {
        fprintf(stderr, "[warpgrid] Note: --kvqsa-dir takes precedence over --block-sparse; disabling --block-sparse\n");
        block_sparse_cfg.enabled = false;
    }
    if (kv_int2 && (kvqsa_cfg.enabled() || block_sparse_cfg.enabled)) {
        fprintf(stderr, "[warpgrid] Note: --kv-int2 cannot be combined with sparse attention; using BF16 KV\n");
        kv_int2 = false;
    }
    if (kv_dtype != GqaKvDtype::BF16 && (kvqsa_cfg.enabled() || block_sparse_cfg.enabled)) {
        fprintf(stderr, "[warpgrid] Note: --kv-dtype %s cannot be combined with sparse attention; using BF16 KV\n",
                gqa_kv_dtype_name(kv_dtype));
        kv_dtype = GqaKvDtype::BF16;
    }
    if (kv_dtype != GqaKvDtype::BF16 && !gqa_kv_layer_eligible(kv_dtype, false, cfg.head_dim)) {
        fprintf(stderr, "[warpgrid] Note: --kv-dtype %s unsupported for head_dim=%d; using BF16 KV\n",
                gqa_kv_dtype_name(kv_dtype), cfg.head_dim);
        kv_dtype = GqaKvDtype::BF16;
    }
    if (kv_dtype != GqaKvDtype::BF16) {
        kv_int2 = false;
    }

    max_batch_rows_ = pp_cfg.enabled()
        ? std::min(kPpMaxBatchSize, std::max(max_slots * 16, 64))
        : std::max(max_slots, 16);

    if (pp_cfg.enabled()) {
        if (pp_cfg.role != PpRole::Head) {
            dflash2_dir.clear();
            if (spec_ngram || draft_k > 0) {
                spec_ngram = false;
                draft_k = 0;
            }
        } else if (!dflash2_dir.empty() && !pp_wan_cfg.spec_batch_explicit) {
            pp_wan_cfg.spec_batch_enabled = true;
        }
        use_hip_graph = false;
        if (!pp_cfg.auto_layers) {
            if (pp_cfg.layer_start < 0 || pp_cfg.layer_end < pp_cfg.layer_start || pp_cfg.layer_end >= cfg.num_hidden_layers) {
                throw std::runtime_error("Invalid --pp-layers range for MuseGlimmer");
            }
            if (pp_cfg.role == PpRole::Head && pp_cfg.layer_start != 0) {
                throw std::runtime_error("PP head stage must start at layer 0");
            }
            if (pp_cfg.role == PpRole::Tail && pp_cfg.layer_end != cfg.num_hidden_layers - 1) {
                throw std::runtime_error("PP tail stage must end at last layer");
            }
        }

        size_t local_free_b = 0, local_total_b = 0;
        (void)hipMemGetInfo(&local_free_b, &local_total_b);
        const int est_max_L = max_batch_rows_;
        const int est_max_T = std::max(max_batch_tokens, est_max_L);
        const bool est_load_all = (pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
        const uint64_t embed_b = (pp_cfg.role == PpRole::Head)
            ? (((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) : 0ull;
        const uint64_t lm_b = (pp_cfg.role == PpRole::Tail || pp_cfg.role == PpRole::Worker || est_load_all ||
                               (pp_cfg.role == PpRole::Head && !dflash2_dir.empty()))
            ? ((((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) + (uint64_t)D * 2ull) : 0ull;
        const uint64_t act_b = (uint64_t)est_max_T *
            (uint64_t)(3 * D + 3 * Qdim + 2 * KVdim + 3 * I) * sizeof(__hip_bfloat16);
        const uint64_t deq_elems = std::max(
            (uint64_t)std::max(I, D) * (uint64_t)std::max(I, D),
            std::max((uint64_t)(2 * Qdim + 2 * KVdim) * (uint64_t)D, (uint64_t)(2 * I) * (uint64_t)D));
        const uint64_t deq_b = deq_elems * sizeof(__hip_bfloat16);
        const uint64_t log_b = (uint64_t)est_max_L * (uint64_t)cfg.vocab_size * sizeof(float);
        const uint64_t df2_b = (pp_cfg.role == PpRole::Head && !dflash2_dir.empty())
            ? ((5ull * (3ull * (uint64_t)Qdim * (uint64_t)D + 2ull * (uint64_t)KVdim * (uint64_t)D +
                        3ull * (uint64_t)I * (uint64_t)D) * 9ull) / 16ull +
               (5ull * (uint64_t)D * (uint64_t)D * 9ull) / 16ull +
               5ull * (uint64_t)max_slots * 2048ull * (uint64_t)KVdim * 4ull +
               5ull * (uint64_t)est_max_T * (uint64_t)D * sizeof(__hip_bfloat16))
            : 0ull;
        const uint64_t fixed_reserve = embed_b + lm_b + act_b + deq_b + log_b + df2_b;
        const uint64_t usable_free_b = (local_free_b > fixed_reserve)
            ? (static_cast<uint64_t>(local_free_b) - fixed_reserve) : 0ull;
        struct RankCapWire {
            uint64_t free_b;
            uint64_t total_b;
            double bw_gbps;
        };
        if (tp_size > 1 && tp_rank > 0) {
            RankCapWire mine{usable_free_b, static_cast<uint64_t>(local_total_b),
                             static_cast<double>(pp_cfg.bw_gbps)};
            tp_comm.ctrl.send_to_master(&mine, sizeof(mine));
            int32_t rng[2] = {0, -1};
            tp_comm.ctrl.recv_bytes(rng, sizeof(rng));
            uint64_t my_used = 0, my_total = 0;
            if (!load_local_layers(rng[0], rng[1], my_used, my_total)) {
                throw std::runtime_error("Invalid assigned PP layer range on TP worker");
            }
            uint64_t my_mem[2] = {my_used, my_total};
            tp_comm.ctrl.send_to_master(my_mem, sizeof(my_mem));
            pp_cfg.layer_start = rng[0];
            pp_cfg.layer_end = rng[1];
        } else {
            std::vector<PpNodeCapacity> rank_caps;
            rank_caps.push_back({usable_free_b, static_cast<double>(pp_cfg.bw_gbps)});
            uint64_t agg_total_b = static_cast<uint64_t>(local_total_b);
            for (int r = 1; r < tp_size; ++r) {
                RankCapWire peer{};
                tp_comm.ctrl.recv_from_peer(static_cast<size_t>(r - 1), &peer, sizeof(peer));
                rank_caps.push_back({peer.free_b, peer.bw_gbps});
                agg_total_b += peer.total_b;
            }
            const PpNodeCapacity stage_cap = aggregate_tp_stage_capacity(rank_caps);
            pp_cfg.free_mem_bytes = stage_cap.free_mem_bytes;
            pp_cfg.total_mem_bytes = agg_total_b;
            pp_cfg.bw_gbps = static_cast<float>(stage_cap.bw_gbps);
            pp_cfg.tp_size = stage_cap.tp_size;
            pp_comm = std::make_unique<PpComm>(pp_cfg);
            PpHandshakeInfo hs{};
            hs.stage_rank = (pp_cfg.role == PpRole::Head) ? 0u : ((pp_cfg.role == PpRole::Worker) ? 1u : 2u);
            hs.world_size = (pp_cfg.role == PpRole::Worker) ? 3u : 2u;
            hs.model_digest_u64 = compute_pp_model_digest(
                "muse_glimmer", cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size,
                cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
            hs.hidden_dim = (uint32_t)cfg.hidden_size;
            hs.num_streams = 1u;
            hs.layer_start = pp_cfg.auto_layers ? 0 : pp_cfg.layer_start;
            hs.layer_end = pp_cfg.auto_layers ? -1 : pp_cfg.layer_end;
            hs.num_hidden_layers = cfg.num_hidden_layers;
            hs.vocab_size = (uint32_t)cfg.vocab_size;
            hs.free_mem_bytes = pp_cfg.free_mem_bytes;
            hs.bw_gbps = pp_cfg.bw_gbps;
            hs.flags = pp_encode_handshake_flags(
                PpBackendId::Rocm, pp_cfg.auto_layers, pp_cfg.tp_size, pp_cfg.total_mem_bytes);
            if (pp_cfg.role == PpRole::Head) {
                pp_comm->connect_downstream(hs);
            } else if (pp_cfg.role == PpRole::Worker) {
                (void)pp_comm->bind_listener();
                pp_comm->connect_downstream(hs);
                pp_comm->accept_upstream(hs);
            } else if (pp_cfg.role == PpRole::Tail) {
                (void)pp_comm->bind_listener();
                pp_comm->accept_upstream(hs);
            }
            if (pp_comm->has_standby_stage()) {
                const uint64_t bytes_per_layer = pp_bytes_per_layer_;
                PpAssignLayersHeader assigned{};
                bool ok = false;
                if (pp_cfg.role == PpRole::Head) {
                    ok = pp_comm->negotiate_auto_layer_assignment(bytes_per_layer, assigned, load_stage_with_tp);
                } else {
                    ok = pp_comm->wait_and_apply_layer_assignment(assigned, load_stage_with_tp);
                }
                if (!ok) {
                    throw std::runtime_error("PP auto layer assignment failed");
                }
                pp_cfg.layer_start = assigned.layer_start;
                pp_cfg.layer_end = assigned.layer_end;
            } else {
                uint64_t mu = 0, mt = 0;
                if (!load_stage_with_tp(pp_cfg.layer_start, pp_cfg.layer_end, mu, mt)) {
                    throw std::runtime_error("Invalid --pp-layers range for MuseGlimmer");
                }
                if (mt > 0u) pp_comm->set_local_gpu_mem(mu, mt);
                if (!pp_comm->sync_ready_barrier()) {
                    throw std::runtime_error("PP post-load readiness barrier failed");
                }
            }
        }
        pp_slot_history.assign(max_slots, {});
        pp_slot_needs_replay.assign(max_slots, false);
    } else {
        uint64_t mu = 0, mt = 0;
        (void)load_local_layers(0, cfg.num_hidden_layers - 1, mu, mt);
    }

    const int max_L = max_batch_rows_;
    const int max_T = std::max(max_batch_tokens, max_L);
    d_tokens = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_T * sizeof(int32_t)));
    d_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_out_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_L * sizeof(int32_t)));
    d_hidden = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__hip_bfloat16)));
    d_norm = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__hip_bfloat16)));
    d_q = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__hip_bfloat16)));
    d_k = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)KVdim * sizeof(__hip_bfloat16)));
    d_v = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)KVdim * sizeof(__hip_bfloat16)));
    d_gate = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__hip_bfloat16)));
    d_attn_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__hip_bfloat16)));
    d_sub_out = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__hip_bfloat16)));
    d_mlp_gate_up = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)(2 * I) * sizeof(__hip_bfloat16)));
    d_mlp_gate = d_mlp_gate_up;
    d_mlp_up = d_mlp_gate_up + (size_t)max_T * (size_t)I;
    d_mlp_act = reinterpret_cast<__hip_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)I * sizeof(__hip_bfloat16)));

    const size_t max_w_elems = std::max(
        (size_t)std::max(I, D) * (size_t)std::max(I, D),
        std::max((size_t)(2 * Qdim + 2 * KVdim) * (size_t)D, (size_t)(2 * I) * (size_t)D));
    d_dequant_scratch = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(max_w_elems * sizeof(__hip_bfloat16)));
    if (hipblas && d_dequant_scratch && d_norm && d_mlp_gate) {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        (void)hipblasGemmEx(
            hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            16, 16, 16,
            &alpha,
            d_dequant_scratch, HIP_R_16BF, 16,
            d_norm, HIP_R_16BF, 16,
            &beta,
            d_mlp_gate, HIP_R_16BF, 16,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    }
    const size_t min_sk_mult = unified_memory_ ? 64u : 256u;
    const size_t slot_sk_mult = (size_t)std::max(1, max_slots) * 16u;
    splitk_scratch_floats = std::max(min_sk_mult, slot_sk_mult) * (size_t)std::max(I, D);
    d_splitk_scratch = reinterpret_cast<float*>(gpu_alloc(splitk_scratch_floats * sizeof(float)));
    attn_splitk.max_T = std::max(kMgAttnSplitkMaxT, max_slots);
    attn_splitk.max_Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    attn_splitk.max_splits = kMgAttnRocmMaxSplits;
    const size_t attn_ml_elems = (size_t)attn_splitk.max_T * (size_t)attn_splitk.max_Hq * (size_t)attn_splitk.max_splits;
    attn_splitk.m = reinterpret_cast<float*>(gpu_alloc(attn_ml_elems * sizeof(float)));
    attn_splitk.l = reinterpret_cast<float*>(gpu_alloc(attn_ml_elems * sizeof(float)));
    attn_splitk.o = reinterpret_cast<float*>(gpu_alloc(attn_ml_elems * (size_t)cfg.head_dim * sizeof(float)));
    d_logits_f32 = reinterpret_cast<float*>(gpu_alloc((size_t)max_L * (size_t)cfg.vocab_size * sizeof(float)));
    d_sampled_summaries = reinterpret_cast<SampledRowSummary*>(
        gpu_alloc(sizeof(SampledRowSummary) * (size_t)kSampledVerifyMaxRows));
    d_sampled_cands = reinterpret_cast<SampledCand*>(
        gpu_alloc(sizeof(SampledCand) * (size_t)kSampledVerifyMaxRows * (size_t)kSampledVerifyMaxCand));
    d_dry_entries = reinterpret_cast<SparseDryEntry*>(
        gpu_alloc(sizeof(SparseDryEntry) * (size_t)kMaxGpuDryTotal));
    d_dry_offsets = reinterpret_cast<int32_t*>(
        gpu_alloc(sizeof(int32_t) * (size_t)(kSampledVerifyMaxRows + 1)));
    MG_CHECK_HIP(hipHostMalloc(&h_sampled_sums_pin, sizeof(SampledRowSummary) * (size_t)kSampledVerifyMaxRows));
    MG_CHECK_HIP(hipHostMalloc(&h_sampled_cands_pin,
                               sizeof(SampledCand) * (size_t)kSampledVerifyMaxRows * (size_t)kSampledVerifyMaxCand));

    d_batch_positions = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_L * sizeof(int32_t)));
    d_batch_k_ptrs = reinterpret_cast<__hip_bfloat16**>(
        gpu_alloc((size_t)cfg.num_hidden_layers * (size_t)max_L * sizeof(__hip_bfloat16*)));
    d_batch_v_ptrs = reinterpret_cast<__hip_bfloat16**>(
        gpu_alloc((size_t)cfg.num_hidden_layers * (size_t)max_L * sizeof(__hip_bfloat16*)));
    h_batch_k_ptrs.resize((size_t)cfg.num_hidden_layers * (size_t)max_L);
    h_batch_v_ptrs.resize((size_t)cfg.num_hidden_layers * (size_t)max_L);
    if (kv_int2) {
        const size_t pf_n = (size_t)cfg.num_hidden_layers * (size_t)max_L;
        d_batch_pf_mu_ptrs = reinterpret_cast<uint16_t**>(gpu_alloc(pf_n * sizeof(uint16_t*)));
        d_batch_pf_k_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(pf_n * sizeof(uint8_t*)));
        d_batch_pf_v_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(pf_n * sizeof(uint8_t*)));
        d_batch_pf_ksc_ptrs = reinterpret_cast<uint16_t**>(gpu_alloc(pf_n * sizeof(uint16_t*)));
        d_batch_pf_vsc_ptrs = reinterpret_cast<uint16_t**>(gpu_alloc(pf_n * sizeof(uint16_t*)));
        h_batch_pf_mu_ptrs.resize(pf_n, nullptr);
        h_batch_pf_k_ptrs.resize(pf_n, nullptr);
        h_batch_pf_v_ptrs.resize(pf_n, nullptr);
        h_batch_pf_ksc_ptrs.resize(pf_n, nullptr);
        h_batch_pf_vsc_ptrs.resize(pf_n, nullptr);
    }
    if (kv_dtype == GqaKvDtype::FP8) {
        const size_t n = (size_t)cfg.num_hidden_layers * (size_t)max_L;
        d_batch_fp8_slots = reinterpret_cast<GqaFp8KvSlotRocm*>(gpu_alloc(n * sizeof(GqaFp8KvSlotRocm)));
        h_batch_fp8_slots.resize(n);
    } else if (kv_dtype == GqaKvDtype::INT4_BMS) {
        const size_t n = (size_t)cfg.num_hidden_layers * (size_t)max_L;
        d_batch_sealkv_slots = reinterpret_cast<GqaSealKvSlotRocm*>(gpu_alloc(n * sizeof(GqaSealKvSlotRocm)));
        h_batch_sealkv_slots.resize(n);
    }
    if (kv_dtype != GqaKvDtype::BF16) {
        const int Hq_loc = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
        const int sk_max = 16;
        const int mr = std::max((max_batch_tokens + sk_max - 1) / sk_max, std::max(max_L, 16));
        const size_t total_slots = (size_t)mr * (size_t)sk_max;
        gqa_attn_scratch.max_rows = mr;
        gqa_attn_scratch.max_hq = Hq_loc;
        gqa_attn_scratch.max_hd = cfg.head_dim;
        gqa_attn_scratch.max_splits = sk_max;
        gqa_attn_scratch.part_m = reinterpret_cast<float*>(gpu_alloc(total_slots * (size_t)Hq_loc * sizeof(float)));
        gqa_attn_scratch.part_l = reinterpret_cast<float*>(gpu_alloc(total_slots * (size_t)Hq_loc * sizeof(float)));
        gqa_attn_scratch.part_o = reinterpret_cast<float*>(gpu_alloc(total_slots * (size_t)Hq_loc * (size_t)cfg.head_dim * sizeof(float)));
    }

    decode_graphs.assign(max_slots, nullptr);
    verify_graphs.assign(max_slots, {});
    verify_logits_graphs.assign(max_slots, {});
    batch_decode_graphs.assign(max_slots + 1, nullptr);
    batch_cascade_graphs.assign(max_slots + 1, nullptr);
    batch_cascade_prefix_lens.assign(max_slots + 1, 0);
    slot_tok_history.assign(max_slots, {});
    slot_tok_history_valid.assign(max_slots, true);
    slot_has_cached_vision.assign(max_slots, false);
    slot_ngram_hist.assign(max_slots, {});
    slot_ngram_gate.assign(max_slots, {});
    slot_ngram_pre_verify_len.assign(max_slots, 0);
    slot_edit_copy.clear();
    if (!dflash2_dir.empty() || spec_ngram) {
        slot_edit_copy.resize((size_t)max_slots);
        for (auto& ec : slot_edit_copy) {
            ec.set_vocab_size(cfg.unpadded_vocab_size);
        }
    }
    if (const char* ev = std::getenv("WARPGRID_DISABLE_HIP_GRAPH"); ev && std::atoi(ev) != 0) {
        use_hip_graph = false;
    }

    if (kvqsa_cfg.enabled()) {
        use_hip_graph = false;
        auto qsa_layers = load_kvqsa_weights(kvqsa_cfg.dir, cfg, kvqsa_cfg);
        const int r = kvqsa_cfg.effective_ratio();
        const int max_blocks = (max_seq_len + r - 1) / r;
        const int idx_heads = kvqsa_cfg.idx_heads;
        const int idx_dim = kvqsa_cfg.idx_dim;
        kvqsa_max_blocks_ = max_blocks;
        kvqsa_snap_valid_.assign((size_t)max_slots, false);
        d_kvqsa_q = reinterpret_cast<__hip_bfloat16*>(
            gpu_alloc(16ull * (size_t)(idx_heads * idx_dim) * sizeof(__hip_bfloat16)));
        d_kvqsa_k = reinterpret_cast<__hip_bfloat16*>(
            gpu_alloc((size_t)max_T * (size_t)idx_dim * sizeof(__hip_bfloat16)));
        d_kvqsa_scores = reinterpret_cast<float*>(
            gpu_alloc(16ull * (size_t)max_blocks * sizeof(float)));
        d_kvqsa_sel = reinterpret_cast<int32_t*>(
            gpu_alloc(16ull * (size_t)kvqsa_cfg.n_sel_blocks() * sizeof(int32_t)));
        for (int s = 0; s < max_slots; ++s) {
            slots[s].kvqsa_k_tails.assign((size_t)cfg.num_hidden_layers, nullptr);
            slots[s].kvqsa_blk_caches.assign((size_t)cfg.num_hidden_layers, nullptr);
            slots[s].kvqsa_tail_snaps.assign((size_t)cfg.num_hidden_layers, nullptr);
        }
        for (const auto& qlw : qsa_layers) {
            auto& lw = layers[(size_t)qlw.layer_idx];
            if (!lw.input_layernorm) continue;
            const size_t qb = qlw.q_proj_bf16.size() * sizeof(__hip_bfloat16);
            const size_t kb = qlw.k_proj_bf16.size() * sizeof(__hip_bfloat16);
            const size_t nb = qlw.q_norm_bf16.size() * sizeof(__hip_bfloat16);
            lw.kvqsa_q_proj = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(qb));
            lw.kvqsa_k_proj = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(kb));
            lw.kvqsa_q_norm = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(nb));
            lw.kvqsa_k_norm = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(nb));
            MG_CHECK_HIP(hipMemcpy(lw.kvqsa_q_proj, qlw.q_proj_bf16.data(), qb, hipMemcpyHostToDevice));
            MG_CHECK_HIP(hipMemcpy(lw.kvqsa_k_proj, qlw.k_proj_bf16.data(), kb, hipMemcpyHostToDevice));
            MG_CHECK_HIP(hipMemcpy(lw.kvqsa_q_norm, qlw.q_norm_bf16.data(), nb, hipMemcpyHostToDevice));
            MG_CHECK_HIP(hipMemcpy(lw.kvqsa_k_norm, qlw.k_norm_bf16.data(), nb, hipMemcpyHostToDevice));
            weight_bytes_total_ += qb + kb + 2u * nb;
            const size_t tail_b = (size_t)r * (size_t)idx_dim * sizeof(__hip_bfloat16);
            const size_t blk_b = (size_t)max_blocks * (size_t)idx_dim * sizeof(__hip_bfloat16);
            const size_t snap_b = 16ull * tail_b;
            for (int s = 0; s < max_slots; ++s) {
                slots[s].kvqsa_k_tails[(size_t)qlw.layer_idx] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(tail_b));
                slots[s].kvqsa_blk_caches[(size_t)qlw.layer_idx] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(blk_b));
                slots[s].kvqsa_tail_snaps[(size_t)qlw.layer_idx] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(snap_b));
                MG_CHECK_HIP(hipMemset(slots[s].kvqsa_k_tails[(size_t)qlw.layer_idx], 0, tail_b));
                MG_CHECK_HIP(hipMemset(slots[s].kvqsa_blk_caches[(size_t)qlw.layer_idx], 0, blk_b));
                kv_bytes_total_ += tail_b + blk_b;
            }
            lw.has_kvqsa = true;
        }
        kvqsa_loaded_ = true;
    } else if (block_sparse_cfg.enabled) {
        use_hip_graph = false;
        const int bs = block_sparse_cfg.effective_block_size();
        const int max_blocks = (max_seq_len + bs - 1) / bs;
        bsa_max_blocks_ = max_blocks;
        d_bsa_scores = reinterpret_cast<float*>(
            gpu_alloc(16ull * (size_t)max_blocks * sizeof(float)));
        d_bsa_sel = reinterpret_cast<int32_t*>(
            gpu_alloc(16ull * (size_t)block_sparse_cfg.n_sel_blocks() * sizeof(int32_t)));
        for (int s = 0; s < max_slots; ++s) {
            slots[s].bsa_blk_k.assign((size_t)cfg.num_hidden_layers, nullptr);
        }
        size_t n_bsa_layers = 0;
        const size_t blk_b = (size_t)max_blocks * (size_t)tp_kv_heads_ * (size_t)cfg.head_dim * sizeof(__hip_bfloat16);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_sliding(l) || !cfg.is_nope(l)) continue;
            auto& lw = layers[(size_t)l];
            if (!lw.input_layernorm) continue;
            for (int s = 0; s < max_slots; ++s) {
                slots[s].bsa_blk_k[(size_t)l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(blk_b));
                MG_CHECK_HIP(hipMemset(slots[s].bsa_blk_k[(size_t)l], 0, blk_b));
                kv_bytes_total_ += blk_b;
            }
            lw.has_bsa = true;
            ++n_bsa_layers;
        }
        bsa_loaded_ = (n_bsa_layers > 0);
        fprintf(stderr, "[MuseGlimmer-ROCm] Training-free block-sparse attention enabled: %zu global NoPE layers, block_size=%d, topk=%d, sink=%d, local=%d\n",
                n_bsa_layers, bs, block_sparse_cfg.effective_top_k_blocks(),
                block_sparse_cfg.effective_sink_blocks(), block_sparse_cfg.effective_local_blocks());
    }

    if (!dflash2_dir.empty()) {
        df2.use_hip_graph = use_hip_graph;
        df2.load(
            dflash2_dir,
            embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
            lm_head.fp4, lm_head.sc, lm_head.global_scale,
            cfg.vocab_size, cfg.output_multiplier, logit_softcap_, cfg.rms_norm_eps,
            hipblas, stream, max_T, max_slots, max_seq_len);
        aux_taps_stride = max_T;
        const size_t n_taps = df2.target_layer_ids.size();
        d_aux_taps = reinterpret_cast<__hip_bfloat16*>(
            gpu_alloc(n_taps * (size_t)aux_taps_stride * (size_t)D * sizeof(__hip_bfloat16)));
        df2_tap_layers_0based.clear();
        for (int lid_1b : df2.target_layer_ids) {
            const int idx0 = muse_glimmer_dflash2_tap_layer_index(lid_1b);
            if (idx0 >= 0) df2_tap_layers_0based.push_back(static_cast<uint16_t>(idx0));
        }
        df2_precommitted_len.assign((size_t)max_slots, 0);
        if (draft_k > df2.block_size - 1) draft_k = df2.block_size - 1;
    }

    load_vision_rocm(model_dir);

    MG_CHECK_HIP(hipStreamSynchronize(stream));
    if (pp_cfg.enabled()) {
        pp_act_buf.resize((size_t)max_T * (size_t)D);
    }
    model_load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr,
            "[warpgrid] MuseGlimmer ROCm loaded on %s: %d layers (%d sliding/%d full), D=%d, I=%d, "
            "vision=%s, weights=%.2f GiB, KV=%.2f GiB [%s] (%d slots, max_seq=%d), load=%.2fs, hip_graph=%s\n",
            gpu_name_.c_str(), cfg.num_hidden_layers, cfg.num_sliding_layers(), cfg.num_full_layers(),
            D, I, vis.loaded ? "on" : "off", (double)weight_bytes_total_ / (1024.0 * 1024.0 * 1024.0),
            (double)kv_bytes_total_ / (1024.0 * 1024.0 * 1024.0),
            kv_int2 ? "PinForge-INT2" : gqa_kv_dtype_label(kv_dtype),
            max_slots, max_seq_len, model_load_s_, use_hip_graph ? "ON" : "OFF");
}

void MuseGlimmerModel::fill_runtime_profile(RuntimeProfile& p) const {
    const int Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    if (kv_dtype != GqaKvDtype::BF16) {
        p.kv_format = gqa_kv_dtype_label(kv_dtype);
        p.kv_compression_ratio = gqa_kv_compression_ratio(kv_dtype, cfg.head_dim);
        p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)Hkv *
                               ((double)cfg.head_dim * 4.0 / p.kv_compression_ratio);
        p.kv_total_mib = (double)kv_bytes_total_ / (1024.0 * 1024.0);
        p.weight_format = "NVFP4";
        p.model_load_s = model_load_s_;
        p.gpu_name = gpu_name_;
        p.vram_total_mib = vram_total_mib_;
        p.unified_memory = unified_memory_;
        p.prefix_snapshots = num_snapshots;
        return;
    }
    int pf_full = 0;
    int bf16_full = 0;
    for (int l = 0; l < (int)layers.size(); ++l) {
        if (layers[l].is_sliding) continue;
        if (muse_glimmer_rocm_pinforge_global_kv_eligible(kv_int2, false, layers[l].rope_theta, cfg.head_dim, Hq, Hkv)) {
            ++pf_full;
        } else {
            ++bf16_full;
        }
    }
    const double bf16_bpt = (double)(pf_full + bf16_full) * (double)Hkv * (double)cfg.head_dim * 2.0 * 2.0;
    const double actual_bpt = (double)pf_full * (double)Hkv * 68.0 +
                              (double)bf16_full * (double)Hkv * (double)cfg.head_dim * 2.0 * 2.0;
    p.kv_format = (pf_full > 0 && bf16_full == 0) ? "PinForge-INT2"
                : (pf_full > 0) ? "PinForge-INT2+BF16"
                : (kvqsa_loaded_ ? "BF16+KVQSA" : (bsa_loaded_ ? "BF16+BSA" : "BF16"));
    p.kv_compression_ratio = (actual_bpt > 0.0) ? (bf16_bpt / actual_bpt) : 1.0;
    p.kv_bytes_per_token = actual_bpt;
    p.kv_total_mib = (double)kv_bytes_total_ / (1024.0 * 1024.0);
    p.weight_format = "NVFP4";
    p.model_load_s = model_load_s_;
    p.gpu_name = gpu_name_;
    p.vram_total_mib = vram_total_mib_;
    p.unified_memory = unified_memory_;
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache_enabled();
}

bool MuseGlimmerModel::supports_slot_state_spill() const {
    return tp_size == 1 && !pp_cfg.enabled() && !layers.empty() && !slots.empty() && kv_dtype == GqaKvDtype::BF16;
}

uint64_t MuseGlimmerModel::slot_state_fingerprint() const {
    Sha256Hasher sha;
    const char* tag = "muse_glimmer_rocm_slot_v1";
    sha.update(tag, std::strlen(tag));
    if (!model_dir_.empty()) hicache_hash_checkpoint_files(sha, model_dir_);
    if (kvqsa_loaded_ && !kvqsa_cfg.dir.empty()) {
        hicache_hash_checkpoint_files(sha, kvqsa_cfg.dir);
    }
    const uint64_t meta[] = {
        (uint64_t)cfg.vocab_size,
        (uint64_t)cfg.hidden_size,
        (uint64_t)cfg.num_hidden_layers,
        (uint64_t)cfg.num_attention_heads,
        (uint64_t)cfg.num_key_value_heads,
        (uint64_t)cfg.head_dim,
        (uint64_t)cfg.sliding_window,
        (uint64_t)(kv_int2 ? 1u : 0u),
        (uint64_t)(kvqsa_loaded_ ? 1u : 0u),
        (uint64_t)kvqsa_cfg.effective_ratio(),
        (uint64_t)kvqsa_cfg.idx_dim,
        (uint64_t)kvqsa_cfg.idx_heads,
        (uint64_t)kvqsa_cfg.top_k,
        (uint64_t)kvqsa_cfg.pin_recent,
    };
    sha.update(meta, sizeof(meta));
    if (bsa_loaded_) {
        const char* bsa_tag = "bsa_v1";
        sha.update(bsa_tag, std::strlen(bsa_tag));
        const uint64_t bsa_meta[] = {
            (uint64_t)block_sparse_cfg.effective_block_size(),
            (uint64_t)block_sparse_cfg.effective_top_k_blocks(),
            (uint64_t)block_sparse_cfg.effective_sink_blocks(),
            (uint64_t)block_sparse_cfg.effective_local_blocks(),
        };
        sha.update(bsa_meta, sizeof(bsa_meta));
    }
    return sha.finalize_u64();
}

bool MuseGlimmerModel::export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) {
    if (!supports_slot_state_spill() || slot_id < 0 || slot_id >= max_slots ||
        valid_len <= 0 || valid_len > max_seq_len) {
        return false;
    }
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    MuseGlimmerSlotStateLayout lay{};
    lay.num_layers = (int)layers.size();
    lay.kv_heads = Hkv;
    lay.head_dim = cfg.head_dim;
    lay.sliding_window = cfg.sliding_window;
    lay.max_seq_len = max_seq_len;
    lay.kv_int2 = kv_int2;
    lay.kvqsa_enabled = kvqsa_loaded_;
    lay.kvqsa_ratio = kvqsa_cfg.effective_ratio();
    lay.kvqsa_idx_dim = kvqsa_cfg.idx_dim;
    lay.kvqsa_max_blocks = kvqsa_max_blocks_;
    lay.layer_is_sliding.resize((size_t)lay.num_layers);
    lay.layer_kv_cap.resize((size_t)lay.num_layers);
    lay.layer_has_kvqsa.resize((size_t)lay.num_layers);
    lay.layer_uses_pinforge.resize((size_t)lay.num_layers);
    const auto& sl = slots[(size_t)slot_id];
    for (int l = 0; l < lay.num_layers; ++l) {
        lay.layer_is_sliding[(size_t)l] = layers[(size_t)l].is_sliding;
        lay.layer_kv_cap[(size_t)l] = layers[(size_t)l].kv_cap;
        lay.layer_has_kvqsa[(size_t)l] = layers[(size_t)l].has_kvqsa;
        lay.layer_uses_pinforge[(size_t)l] = ((size_t)l < sl.k_caches_i2.size() && sl.k_caches_i2[(size_t)l] != nullptr);
    }
    const size_t total = mg_slot_state_compute_bytes(lay, valid_len);
    if (total == 0) return false;

    MG_CHECK_HIP(hipStreamSynchronize(stream));
    MuseGlimmerSlotStateHeader hdr{};
    hdr.valid_len = (uint32_t)valid_len;
    hdr.num_layers = (uint32_t)lay.num_layers;
    hdr.kv_heads = (uint32_t)lay.kv_heads;
    hdr.head_dim = (uint32_t)lay.head_dim;
    hdr.sliding_window = (uint32_t)lay.sliding_window;
    hdr.kvqsa_ratio = lay.kvqsa_enabled ? (uint32_t)lay.kvqsa_ratio : 0u;
    hdr.kvqsa_idx_dim = lay.kvqsa_enabled ? (uint32_t)lay.kvqsa_idx_dim : 0u;
    hdr.flags = (lay.kv_int2 ? kMgSlotFlagKvInt2 : 0u) | (lay.kvqsa_enabled ? kMgSlotFlagKvqsa : 0u);

    out.resize(total);
    size_t off = 0;
    std::memcpy(out.data() + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);

    auto copy_ring_d2h = [&](const void* dev_base, size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
        if (count == 0 || row_bytes == 0 || cap == 0) return;
        const uint8_t* p = reinterpret_cast<const uint8_t*>(dev_base);
        const size_t r0 = start_pos % cap;
        const size_t first = std::min(count, cap - r0);
        MG_CHECK_HIP(hipMemcpy(out.data() + off, p + r0 * row_bytes, first * row_bytes, hipMemcpyDeviceToHost));
        off += first * row_bytes;
        if (first < count) {
            const size_t rem = count - first;
            MG_CHECK_HIP(hipMemcpy(out.data() + off, p, rem * row_bytes, hipMemcpyDeviceToHost));
            off += rem * row_bytes;
        }
    };

    const size_t kv_row_bytes = (size_t)Hkv * (size_t)cfg.head_dim * sizeof(uint16_t);
    const size_t i2_row_bytes = (size_t)Hkv * 32u;
    const size_t sc_row_bytes = (size_t)Hkv * sizeof(uint16_t);
    const size_t mu_bytes = (size_t)Hkv * (size_t)cfg.head_dim * sizeof(uint16_t);

    for (int l = 0; l < lay.num_layers; ++l) {
        const size_t cap = (size_t)lay.layer_kv_cap[(size_t)l];
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_sliding[(size_t)l]) {
            mg_slot_swa_window(lay.sliding_window, lay.layer_kv_cap[(size_t)l], valid_len, start, rows);
        }
        if (lay.layer_uses_pinforge[(size_t)l]) {
            copy_ring_d2h(sl.k_caches_i2[(size_t)l], start, rows, cap, i2_row_bytes);
            copy_ring_d2h(sl.v_caches_i2[(size_t)l], start, rows, cap, i2_row_bytes);
            copy_ring_d2h(sl.k_scales_i2[(size_t)l], start, rows, cap, sc_row_bytes);
            copy_ring_d2h(sl.v_scales_i2[(size_t)l], start, rows, cap, sc_row_bytes);
            MG_CHECK_HIP(hipMemcpy(out.data() + off, sl.mu_k_i2[(size_t)l], mu_bytes, hipMemcpyDeviceToHost));
            off += mu_bytes;
        } else {
            if (!sl.k_caches[(size_t)l] || !sl.v_caches[(size_t)l]) return false;
            copy_ring_d2h(sl.k_caches[(size_t)l], start, rows, cap, kv_row_bytes);
            copy_ring_d2h(sl.v_caches[(size_t)l], start, rows, cap, kv_row_bytes);
            if (lay.kvqsa_enabled && lay.layer_has_kvqsa[(size_t)l]) {
                const size_t tb = (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                const size_t n_blks = std::min((size_t)lay.kvqsa_max_blocks, (size_t)(valid_len / lay.kvqsa_ratio));
                const size_t bb = n_blks * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                MG_CHECK_HIP(hipMemcpy(out.data() + off, sl.kvqsa_k_tails[(size_t)l], tb, hipMemcpyDeviceToHost));
                off += tb;
                if (bb > 0) {
                    MG_CHECK_HIP(hipMemcpy(out.data() + off, sl.kvqsa_blk_caches[(size_t)l], bb, hipMemcpyDeviceToHost));
                    off += bb;
                }
            }
        }
    }
    return off == total;
}

bool MuseGlimmerModel::import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) {
    if (!supports_slot_state_spill() || slot_id < 0 || slot_id >= max_slots ||
        valid_len <= 0 || valid_len > max_seq_len) {
        return false;
    }
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    MuseGlimmerSlotStateLayout lay{};
    lay.num_layers = (int)layers.size();
    lay.kv_heads = Hkv;
    lay.head_dim = cfg.head_dim;
    lay.sliding_window = cfg.sliding_window;
    lay.max_seq_len = max_seq_len;
    lay.kv_int2 = kv_int2;
    lay.kvqsa_enabled = kvqsa_loaded_;
    lay.kvqsa_ratio = kvqsa_cfg.effective_ratio();
    lay.kvqsa_idx_dim = kvqsa_cfg.idx_dim;
    lay.kvqsa_max_blocks = kvqsa_max_blocks_;
    lay.layer_is_sliding.resize((size_t)lay.num_layers);
    lay.layer_kv_cap.resize((size_t)lay.num_layers);
    lay.layer_has_kvqsa.resize((size_t)lay.num_layers);
    lay.layer_uses_pinforge.resize((size_t)lay.num_layers);
    auto& sl = slots[(size_t)slot_id];
    for (int l = 0; l < lay.num_layers; ++l) {
        lay.layer_is_sliding[(size_t)l] = layers[(size_t)l].is_sliding;
        lay.layer_kv_cap[(size_t)l] = layers[(size_t)l].kv_cap;
        lay.layer_has_kvqsa[(size_t)l] = layers[(size_t)l].has_kvqsa;
        lay.layer_uses_pinforge[(size_t)l] = ((size_t)l < sl.k_caches_i2.size() && sl.k_caches_i2[(size_t)l] != nullptr);
    }
    if (!mg_validate_slot_state(lay, valid_len, in)) return false;

    MG_CHECK_HIP(hipStreamSynchronize(stream));
    size_t off = sizeof(MuseGlimmerSlotStateHeader);

    auto copy_ring_h2d = [&](void* dev_base, size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
        if (count == 0 || row_bytes == 0 || cap == 0) return;
        uint8_t* p = reinterpret_cast<uint8_t*>(dev_base);
        const size_t r0 = start_pos % cap;
        const size_t first = std::min(count, cap - r0);
        MG_CHECK_HIP(hipMemcpyAsync(p + r0 * row_bytes, in.data() + off, first * row_bytes, hipMemcpyHostToDevice, stream));
        off += first * row_bytes;
        if (first < count) {
            const size_t rem = count - first;
            MG_CHECK_HIP(hipMemcpyAsync(p, in.data() + off, rem * row_bytes, hipMemcpyHostToDevice, stream));
            off += rem * row_bytes;
        }
    };

    const size_t kv_row_bytes = (size_t)Hkv * (size_t)cfg.head_dim * sizeof(uint16_t);
    const size_t i2_row_bytes = (size_t)Hkv * 32u;
    const size_t sc_row_bytes = (size_t)Hkv * sizeof(uint16_t);
    const size_t mu_bytes = (size_t)Hkv * (size_t)cfg.head_dim * sizeof(uint16_t);

    for (int l = 0; l < lay.num_layers; ++l) {
        const size_t cap = (size_t)lay.layer_kv_cap[(size_t)l];
        uint32_t start = 0u, rows = (uint32_t)valid_len;
        if (lay.layer_is_sliding[(size_t)l]) {
            mg_slot_swa_window(lay.sliding_window, lay.layer_kv_cap[(size_t)l], valid_len, start, rows);
        }
        if (lay.layer_uses_pinforge[(size_t)l]) {
            copy_ring_h2d(sl.k_caches_i2[(size_t)l], start, rows, cap, i2_row_bytes);
            copy_ring_h2d(sl.v_caches_i2[(size_t)l], start, rows, cap, i2_row_bytes);
            copy_ring_h2d(sl.k_scales_i2[(size_t)l], start, rows, cap, sc_row_bytes);
            copy_ring_h2d(sl.v_scales_i2[(size_t)l], start, rows, cap, sc_row_bytes);
            MG_CHECK_HIP(hipMemcpyAsync(sl.mu_k_i2[(size_t)l], in.data() + off, mu_bytes, hipMemcpyHostToDevice, stream));
            off += mu_bytes;
            sl.pf_bf16_prefix_valid = false;
            sl.pf_mu_k_tokens = 0;
        } else {
            if (!sl.k_caches[(size_t)l] || !sl.v_caches[(size_t)l]) return false;
            copy_ring_h2d(sl.k_caches[(size_t)l], start, rows, cap, kv_row_bytes);
            copy_ring_h2d(sl.v_caches[(size_t)l], start, rows, cap, kv_row_bytes);
            if (lay.kvqsa_enabled && lay.layer_has_kvqsa[(size_t)l]) {
                const size_t tb = (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                const size_t n_blks = std::min((size_t)lay.kvqsa_max_blocks, (size_t)(valid_len / lay.kvqsa_ratio));
                const size_t bb = n_blks * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                MG_CHECK_HIP(hipMemcpyAsync(sl.kvqsa_k_tails[(size_t)l], in.data() + off, tb, hipMemcpyHostToDevice, stream));
                off += tb;
                if (bb > 0) {
                    MG_CHECK_HIP(hipMemcpyAsync(sl.kvqsa_blk_caches[(size_t)l], in.data() + off, bb, hipMemcpyHostToDevice, stream));
                    off += bb;
                }
            }
        }
    }
    if (bsa_loaded_ && valid_len > 0) {
        const int bs = block_sparse_cfg.effective_block_size();
        const int n_blks = std::min(bsa_max_blocks_, valid_len / bs);
        if (n_blks > 0) {
            for (int l = 0; l < lay.num_layers; ++l) {
                if (!layers[(size_t)l].has_bsa || !sl.k_caches[(size_t)l] ||
                    (size_t)l >= sl.bsa_blk_k.size() || !sl.bsa_blk_k[(size_t)l]) continue;
                launch_mg_bsa_update_k_summary(
                    sl.k_caches[(size_t)l], sl.bsa_blk_k[(size_t)l],
                    0, n_blks, Hkv, cfg.head_dim, bs, bsa_max_blocks_, stream);
            }
        }
    }
    MG_CHECK_HIP(hipStreamSynchronize(stream));
    clear_slot_vision(slot_id);
    if (slot_id < (int)slot_tok_history.size()) slot_tok_history[(size_t)slot_id].clear();
    if (slot_id < (int)slot_tok_history_valid.size()) slot_tok_history_valid[(size_t)slot_id] = false;
    if (slot_id < (int)slot_has_cached_vision.size()) slot_has_cached_vision[(size_t)slot_id] = false;
    if (slot_id < (int)slot_ngram_hist.size()) slot_ngram_hist[(size_t)slot_id].clear();
    if (slot_id < (int)slot_ngram_gate.size()) slot_ngram_gate[(size_t)slot_id] = NgramGateState{};
    if (slot_id < (int)df2_precommitted_len.size()) df2_precommitted_len[(size_t)slot_id] = 0;
    if (slot_id < (int)kvqsa_snap_valid_.size()) kvqsa_snap_valid_[(size_t)slot_id] = false;
    return off == in.size();
}

bool MuseGlimmerModel::load_pp_layer_range(
    int ls, int le, bool need_tail_head, uint64_t& out_used, uint64_t& out_total) {
    pp_layer_start = ls;
    pp_layer_end = le;
    if (pp_layer_start < 0 || pp_layer_end < pp_layer_start || pp_layer_end >= cfg.num_hidden_layers) {
        return false;
    }
    if (pp_cfg.enabled()) {
        if (pp_cfg.role == PpRole::Head && pp_layer_start != 0) return false;
        if (pp_cfg.role == PpRole::Tail && pp_layer_end != cfg.num_hidden_layers - 1) return false;
    }
    const int D = cfg.hidden_size;
    const int full_I = cfg.intermediate_size;
    const int full_Qdim = cfg.num_attention_heads * cfg.head_dim;
    const int full_KVdim = cfg.num_key_value_heads * cfg.head_dim;
    const int I = tp_inter_local_ > 0 ? tp_inter_local_ : full_I;
    const int Qdim = (tp_q_heads_ > 0 ? tp_q_heads_ : cfg.num_attention_heads) * cfg.head_dim;
    const int KVdim = (tp_kv_heads_ > 0 ? tp_kv_heads_ : cfg.num_key_value_heads) * cfg.head_dim;

    const bool load_all_local = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
    const bool need_embed = (!pp_cfg.enabled()) || (pp_cfg.role == PpRole::Head);
    const bool need_lm_head = (!pp_cfg.enabled()) || (pp_cfg.role == PpRole::Tail) || load_all_local || need_tail_head ||
                              (pp_cfg.role == PpRole::Head && !dflash2_dir.empty());
    const int load_start = (!pp_cfg.enabled() || load_all_local) ? 0 : pp_layer_start;
    const int load_end = (!pp_cfg.enabled() || load_all_local) ? (cfg.num_hidden_layers - 1) : pp_layer_end;

    if (need_embed && !embed_tokens.fp4) {
        embed_tokens = load_nvfp4_tensor(lm_prefix_ + ".embed_tokens", cfg.vocab_size, cfg.hidden_size);
    }
    if (need_lm_head && !lm_head.fp4) {
        lm_head = load_nvfp4_tensor("lm_head", cfg.vocab_size, cfg.hidden_size);
        final_norm = load_bf16_tensor(lm_prefix_ + ".norm.weight");
    }

    if ((int)layers.size() < cfg.num_hidden_layers) {
        layers.resize(cfg.num_hidden_layers);
    }
    if ((int)slots.size() < max_slots) {
        slots.resize(max_slots);
    }
    MG_CHECK_HIP(hipStreamSynchronize(stream));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l >= load_start && l <= load_end) continue;
        auto& lw = layers[l];
        if (lw.input_layernorm) {
            gpu_free(lw.input_layernorm);
            gpu_free(lw.post_attention_layernorm);
            gpu_free(lw.pre_feedforward_layernorm);
            gpu_free(lw.post_feedforward_layernorm);
            lw.input_layernorm = nullptr;
            lw.post_attention_layernorm = nullptr;
            lw.pre_feedforward_layernorm = nullptr;
            lw.post_feedforward_layernorm = nullptr;
            release_nvfp4_weight(lw.q_proj);
            release_nvfp4_weight(lw.k_proj);
            release_nvfp4_weight(lw.v_proj);
            release_nvfp4_weight(lw.gate_proj);
            release_nvfp4_weight(lw.qkvg_proj);
            release_nvfp4_weight(lw.o_proj);
            release_nvfp4_weight(lw.mlp_gate_proj);
            release_nvfp4_weight(lw.mlp_up_proj);
            release_nvfp4_weight(lw.mlp_gate_up_proj);
            release_nvfp4_weight(lw.mlp_down_proj);
        }
        for (int s = 0; s < max_slots; ++s) {
            if (l < (int)slots[s].k_caches.size() && (slots[s].k_caches[l] || slots[s].v_caches[l])) {
                const size_t bf16_cap = (l < (int)slots[s].k_caches_i2.size() && slots[s].k_caches_i2[l])
                    ? (size_t)std::min(lw.kv_cap, kMgPinForgeBf16PrefixCap)
                    : (size_t)lw.kv_cap;
                const size_t bytes = bf16_cap * (size_t)KVdim * sizeof(__hip_bfloat16);
                gpu_free(slots[s].k_caches[l]);
                gpu_free(slots[s].v_caches[l]);
                slots[s].k_caches[l] = nullptr;
                slots[s].v_caches[l] = nullptr;
                if (kv_bytes_total_ >= bytes * 2u) kv_bytes_total_ -= bytes * 2u;
                else kv_bytes_total_ = 0;
            }
            if (l < (int)slots[s].k_caches_i2.size() && slots[s].k_caches_i2[l]) {
                const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
                const size_t pk_b = (size_t)lw.kv_cap * (size_t)Hkv * 32u;
                const size_t sc_b = (size_t)lw.kv_cap * (size_t)Hkv * sizeof(uint16_t);
                const size_t mu_b = (size_t)Hkv * (size_t)cfg.head_dim * sizeof(uint16_t);
                const size_t tot_b = pk_b * 2u + sc_b * 2u + mu_b;
                gpu_free(slots[s].k_caches_i2[l]);
                gpu_free(slots[s].v_caches_i2[l]);
                gpu_free(slots[s].k_scales_i2[l]);
                gpu_free(slots[s].v_scales_i2[l]);
                gpu_free(slots[s].mu_k_i2[l]);
                slots[s].k_caches_i2[l] = nullptr;
                slots[s].v_caches_i2[l] = nullptr;
                slots[s].k_scales_i2[l] = nullptr;
                slots[s].v_scales_i2[l] = nullptr;
                slots[s].mu_k_i2[l] = nullptr;
                if (kv_bytes_total_ >= tot_b) kv_bytes_total_ -= tot_b;
                else kv_bytes_total_ = 0;
            }
            if (l < (int)slots[s].fp8_slots.size() && slots[s].fp8_slots[l].active()) {
                const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
                const size_t qbytes = gqa_kv_bytes_per_slot(GqaKvDtype::FP8, lw.kv_cap, Hkv, cfg.head_dim);
                auto& fs = slots[s].fp8_slots[l];
                gpu_free(fs.k_fp8);
                gpu_free(fs.v_fp8);
                gpu_free(fs.k_scale);
                gpu_free(fs.v_scale);
                fs = GqaFp8KvSlotRocm{};
                if (kv_bytes_total_ >= qbytes) kv_bytes_total_ -= qbytes;
                else kv_bytes_total_ = 0;
            }
            if (l < (int)slots[s].sealkv_slots.size() && slots[s].sealkv_slots[l].active()) {
                const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
                const size_t qbytes = gqa_kv_bytes_per_slot(GqaKvDtype::INT4_BMS, lw.kv_cap, Hkv, cfg.head_dim);
                auto& ss = slots[s].sealkv_slots[l];
                gpu_free(ss.k_i4);
                gpu_free(ss.v_i4);
                gpu_free(ss.k_scale);
                gpu_free(ss.v_scale);
                gpu_free(ss.k_mu);
                gpu_free(ss.v_mu);
                gpu_free(ss.k_mu_scale);
                gpu_free(ss.v_mu_scale);
                ss = GqaSealKvSlotRocm{};
                if (kv_bytes_total_ >= qbytes) kv_bytes_total_ -= qbytes;
                else kv_bytes_total_ = 0;
            }
        }
    }
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[l];
        lw.is_sliding = cfg.is_sliding(l);
        lw.rope_theta = cfg.rope_theta_for_layer(l);
        lw.kv_cap = lw.is_sliding ? sliding_kv_cap_ : max_seq_len;
        if (l < load_start || l > load_end) continue;
        if (lw.input_layernorm) continue;

        const std::string lp = lm_prefix_ + ".layers." + std::to_string(l);
        lw.input_layernorm = load_bf16_tensor(lp + ".input_layernorm.weight");
        lw.post_attention_layernorm = load_bf16_tensor(lp + ".post_attention_layernorm.weight");
        lw.pre_feedforward_layernorm = load_bf16_tensor(lp + ".pre_feedforward_layernorm.weight");
        lw.post_feedforward_layernorm = load_bf16_tensor(lp + ".post_feedforward_layernorm.weight");

        if (rocm_prefill_opts_.fused_qkvg && muse_glimmer_rocm_fused_qkvg_load_eligible(Qdim, KVdim, D)) {
            load_nvfp4_qkvg_fused_sharded(
                lp, full_Qdim, full_KVdim, D,
                tp_q_head_start_ * cfg.head_dim, Qdim,
                tp_kv_head_start_ * cfg.head_dim, KVdim, lw);
        } else {
            lw.q_proj = load_nvfp4_tensor_sharded(
                lp + ".self_attn.q_proj", full_Qdim, D, tp_q_head_start_ * cfg.head_dim, Qdim, 0, D);
            lw.k_proj = load_nvfp4_tensor_sharded(
                lp + ".self_attn.k_proj", full_KVdim, D, tp_kv_head_start_ * cfg.head_dim, KVdim, 0, D);
            lw.v_proj = load_nvfp4_tensor_sharded(
                lp + ".self_attn.v_proj", full_KVdim, D, tp_kv_head_start_ * cfg.head_dim, KVdim, 0, D);
            lw.gate_proj = load_nvfp4_tensor_sharded(
                lp + ".self_attn.gate_proj", full_Qdim, D, tp_q_head_start_ * cfg.head_dim, Qdim, 0, D);
        }
        lw.o_proj = load_nvfp4_tensor_sharded(
            lp + ".self_attn.o_proj", D, full_Qdim, 0, D, tp_q_head_start_ * cfg.head_dim, Qdim);

        if (rocm_prefill_opts_.fused_gate_up && muse_glimmer_rocm_fused_gate_up_load_eligible(I, D)) {
            load_nvfp4_gate_up_fused_sharded(lp, full_I, D, tp_inter_start_, I, lw);
        } else {
            lw.mlp_gate_proj = load_nvfp4_tensor_sharded(
                lp + ".mlp.gate_proj", full_I, D, tp_inter_start_, I, 0, D);
            lw.mlp_up_proj = load_nvfp4_tensor_sharded(
                lp + ".mlp.up_proj", full_I, D, tp_inter_start_, I, 0, D);
        }
        lw.mlp_down_proj = load_nvfp4_tensor_sharded(
            lp + ".mlp.down_proj", D, full_I, 0, D, tp_inter_start_, I);
    }

    if ((int)slots.size() < max_slots) {
        slots.resize(max_slots);
    }
    for (int s = 0; s < max_slots; ++s) {
        if ((int)slots[s].k_caches.size() < cfg.num_hidden_layers) {
            slots[s].k_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].v_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].k_caches_i2.resize(cfg.num_hidden_layers, nullptr);
            slots[s].v_caches_i2.resize(cfg.num_hidden_layers, nullptr);
            slots[s].k_scales_i2.resize(cfg.num_hidden_layers, nullptr);
            slots[s].v_scales_i2.resize(cfg.num_hidden_layers, nullptr);
            slots[s].mu_k_i2.resize(cfg.num_hidden_layers, nullptr);
            slots[s].fp8_slots.resize(cfg.num_hidden_layers);
            slots[s].sealkv_slots.resize(cfg.num_hidden_layers);
        }
        const int Hq_l = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
        const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
        for (int l = load_start; l <= load_end; ++l) {
            if (kv_dtype == GqaKvDtype::FP8 && !layers[l].is_sliding && cfg.is_nope(l) &&
                gqa_kv_layer_eligible(kv_dtype, layers[l].is_sliding, cfg.head_dim)) {
                if (slots[s].fp8_slots[l].active()) continue;
                const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv;
                const size_t dbytes = tok_heads * (size_t)cfg.head_dim;
                const size_t sbytes = tok_heads * sizeof(float);
                auto& fs = slots[s].fp8_slots[l];
                fs.k_fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(dbytes));
                fs.v_fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(dbytes));
                fs.k_scale = reinterpret_cast<float*>(gpu_alloc(sbytes));
                fs.v_scale = reinterpret_cast<float*>(gpu_alloc(sbytes));
                MG_CHECK_HIP(hipMemsetAsync(fs.k_fp8, 0, dbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(fs.v_fp8, 0, dbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(fs.k_scale, 0, sbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(fs.v_scale, 0, sbytes, stream));
                kv_bytes_total_ += 2u * (dbytes + sbytes);
                continue;
            }
            if (kv_dtype == GqaKvDtype::INT4_BMS && !layers[l].is_sliding && cfg.is_nope(l) &&
                gqa_kv_layer_eligible(kv_dtype, layers[l].is_sliding, cfg.head_dim)) {
                if (slots[s].sealkv_slots[l].active()) continue;
                const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv;
                const size_t sb_heads = gqa_kv_subblocks(layers[l].kv_cap) * (size_t)Hkv;
                const size_t half_hd = (size_t)(cfg.head_dim / 2);
                const size_t rbytes = tok_heads * half_hd;
                const size_t rsbytes = tok_heads * sizeof(uint16_t);
                const size_t mbytes = sb_heads * half_hd;
                const size_t msbytes = sb_heads * sizeof(uint16_t);
                auto& ss = slots[s].sealkv_slots[l];
                ss.k_i4 = reinterpret_cast<uint8_t*>(gpu_alloc(rbytes));
                ss.v_i4 = reinterpret_cast<uint8_t*>(gpu_alloc(rbytes));
                ss.k_scale = reinterpret_cast<uint16_t*>(gpu_alloc(rsbytes));
                ss.v_scale = reinterpret_cast<uint16_t*>(gpu_alloc(rsbytes));
                ss.k_mu = reinterpret_cast<uint8_t*>(gpu_alloc(mbytes));
                ss.v_mu = reinterpret_cast<uint8_t*>(gpu_alloc(mbytes));
                ss.k_mu_scale = reinterpret_cast<uint16_t*>(gpu_alloc(msbytes));
                ss.v_mu_scale = reinterpret_cast<uint16_t*>(gpu_alloc(msbytes));
                MG_CHECK_HIP(hipMemsetAsync(ss.k_i4, 0x88, rbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(ss.v_i4, 0x88, rbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(ss.k_scale, 0, rsbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(ss.v_scale, 0, rsbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(ss.k_mu, 0x88, mbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(ss.v_mu, 0x88, mbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(ss.k_mu_scale, 0, msbytes, stream));
                MG_CHECK_HIP(hipMemsetAsync(ss.v_mu_scale, 0, msbytes, stream));
                kv_bytes_total_ += 2u * (rbytes + rsbytes + mbytes + msbytes);
                continue;
            }
            if (muse_glimmer_rocm_pinforge_global_kv_eligible(
                    kv_int2, layers[l].is_sliding, layers[l].rope_theta, cfg.head_dim, Hq_l, Hkv)) {
                if (slots[s].k_caches_i2[l]) continue;
                const size_t pk_b = (size_t)layers[l].kv_cap * (size_t)Hkv * 32u;
                const size_t sc_b = (size_t)layers[l].kv_cap * (size_t)Hkv * sizeof(uint16_t);
                const size_t mu_b = (size_t)Hkv * (size_t)cfg.head_dim * sizeof(uint16_t);
                const size_t pf_bf16_cap = (size_t)std::min(layers[l].kv_cap, kMgPinForgeBf16PrefixCap);
                const size_t pf_bf16_b = pf_bf16_cap * (size_t)KVdim * sizeof(__hip_bfloat16);
                slots[s].k_caches_i2[l] = reinterpret_cast<uint8_t*>(gpu_alloc(pk_b));
                slots[s].v_caches_i2[l] = reinterpret_cast<uint8_t*>(gpu_alloc(pk_b));
                slots[s].k_scales_i2[l] = reinterpret_cast<uint16_t*>(gpu_alloc(sc_b));
                slots[s].v_scales_i2[l] = reinterpret_cast<uint16_t*>(gpu_alloc(sc_b));
                slots[s].mu_k_i2[l] = reinterpret_cast<uint16_t*>(gpu_alloc(mu_b));
                slots[s].k_caches[l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(pf_bf16_b));
                slots[s].v_caches[l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(pf_bf16_b));
                MG_CHECK_HIP(hipMemsetAsync(slots[s].k_caches_i2[l], 0, pk_b, stream));
                MG_CHECK_HIP(hipMemsetAsync(slots[s].v_caches_i2[l], 0, pk_b, stream));
                MG_CHECK_HIP(hipMemsetAsync(slots[s].k_scales_i2[l], 0, sc_b, stream));
                MG_CHECK_HIP(hipMemsetAsync(slots[s].v_scales_i2[l], 0, sc_b, stream));
                MG_CHECK_HIP(hipMemsetAsync(slots[s].mu_k_i2[l], 0, mu_b, stream));
                MG_CHECK_HIP(hipMemsetAsync(slots[s].k_caches[l], 0, pf_bf16_b, stream));
                MG_CHECK_HIP(hipMemsetAsync(slots[s].v_caches[l], 0, pf_bf16_b, stream));
                kv_bytes_total_ += pk_b * 2u + sc_b * 2u + mu_b + pf_bf16_b * 2u;
                continue;
            }
            if (slots[s].k_caches[l] && slots[s].v_caches[l]) continue;
            const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__hip_bfloat16);
            slots[s].k_caches[l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(bytes));
            slots[s].v_caches[l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(bytes));
            MG_CHECK_HIP(hipMemsetAsync(slots[s].k_caches[l], 0, bytes, stream));
            MG_CHECK_HIP(hipMemsetAsync(slots[s].v_caches[l], 0, bytes, stream));
            kv_bytes_total_ += bytes * 2u;
        }
    }
    MG_CHECK_HIP(hipStreamSynchronize(stream));
    size_t fb = 0, tb = 0;
    (void)hipMemGetInfo(&fb, &tb);
    out_used = (tb > fb) ? (uint64_t)(tb - fb) : 0ull;
    out_total = (uint64_t)tb;
    return true;
}

void MuseGlimmerModel::reset_cache_kv_only(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    slots[slot_id].pf_bf16_prefix_valid = true;
    slots[slot_id].pf_mu_k_tokens = 0;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int KVdim = Hkv * cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l < (int)slots[slot_id].k_caches_i2.size() && slots[slot_id].k_caches_i2[l]) {
            const size_t pk_b = (size_t)layers[l].kv_cap * (size_t)Hkv * 32u;
            const size_t sc_b = (size_t)layers[l].kv_cap * (size_t)Hkv * sizeof(uint16_t);
            const size_t mu_b = (size_t)Hkv * (size_t)cfg.head_dim * sizeof(uint16_t);
            MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].k_caches_i2[l], 0, pk_b, stream));
            MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].v_caches_i2[l], 0, pk_b, stream));
            MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].k_scales_i2[l], 0, sc_b, stream));
            MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].v_scales_i2[l], 0, sc_b, stream));
            MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].mu_k_i2[l], 0, mu_b, stream));
            if (l < (int)slots[slot_id].k_caches.size() && slots[slot_id].k_caches[l] && slots[slot_id].v_caches[l]) {
                const size_t pf_bf16_b = (size_t)std::min(layers[l].kv_cap, kMgPinForgeBf16PrefixCap) * (size_t)KVdim * sizeof(__hip_bfloat16);
                MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].k_caches[l], 0, pf_bf16_b, stream));
                MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].v_caches[l], 0, pf_bf16_b, stream));
            }
            continue;
        }
        if (l < (int)slots[slot_id].fp8_slots.size() && slots[slot_id].fp8_slots[l].active()) {
            const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv;
            const auto& fs = slots[slot_id].fp8_slots[l];
            MG_CHECK_HIP(hipMemsetAsync(fs.k_fp8, 0, tok_heads * (size_t)cfg.head_dim, stream));
            MG_CHECK_HIP(hipMemsetAsync(fs.v_fp8, 0, tok_heads * (size_t)cfg.head_dim, stream));
            MG_CHECK_HIP(hipMemsetAsync(fs.k_scale, 0, tok_heads * sizeof(float), stream));
            MG_CHECK_HIP(hipMemsetAsync(fs.v_scale, 0, tok_heads * sizeof(float), stream));
            continue;
        }
        if (l < (int)slots[slot_id].sealkv_slots.size() && slots[slot_id].sealkv_slots[l].active()) {
            const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv;
            const size_t sb_heads = gqa_kv_subblocks(layers[l].kv_cap) * (size_t)Hkv;
            const size_t half_hd = (size_t)(cfg.head_dim / 2);
            const auto& ss = slots[slot_id].sealkv_slots[l];
            MG_CHECK_HIP(hipMemsetAsync(ss.k_i4, 0x88, tok_heads * half_hd, stream));
            MG_CHECK_HIP(hipMemsetAsync(ss.v_i4, 0x88, tok_heads * half_hd, stream));
            MG_CHECK_HIP(hipMemsetAsync(ss.k_scale, 0, tok_heads * sizeof(uint16_t), stream));
            MG_CHECK_HIP(hipMemsetAsync(ss.v_scale, 0, tok_heads * sizeof(uint16_t), stream));
            MG_CHECK_HIP(hipMemsetAsync(ss.k_mu, 0x88, sb_heads * half_hd, stream));
            MG_CHECK_HIP(hipMemsetAsync(ss.v_mu, 0x88, sb_heads * half_hd, stream));
            MG_CHECK_HIP(hipMemsetAsync(ss.k_mu_scale, 0, sb_heads * sizeof(uint16_t), stream));
            MG_CHECK_HIP(hipMemsetAsync(ss.v_mu_scale, 0, sb_heads * sizeof(uint16_t), stream));
            continue;
        }
        if (!slots[slot_id].k_caches[l] || !slots[slot_id].v_caches[l]) continue;
        const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__hip_bfloat16);
        MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].k_caches[l], 0, bytes, stream));
        MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].v_caches[l], 0, bytes, stream));
        if (kvqsa_loaded_ && layers[l].has_kvqsa &&
            l < (int)slots[slot_id].kvqsa_k_tails.size() && slots[slot_id].kvqsa_k_tails[l]) {
            const size_t tb = (size_t)kvqsa_cfg.effective_ratio() * (size_t)kvqsa_cfg.idx_dim * sizeof(__hip_bfloat16);
            const size_t bb = (size_t)kvqsa_max_blocks_ * (size_t)kvqsa_cfg.idx_dim * sizeof(__hip_bfloat16);
            MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].kvqsa_k_tails[l], 0, tb, stream));
            MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].kvqsa_blk_caches[l], 0, bb, stream));
        }
        if (bsa_loaded_ && layers[l].has_bsa &&
            l < (int)slots[slot_id].bsa_blk_k.size() && slots[slot_id].bsa_blk_k[l]) {
            const size_t bb = (size_t)bsa_max_blocks_ * (size_t)tp_kv_heads_ * (size_t)cfg.head_dim * sizeof(__hip_bfloat16);
            MG_CHECK_HIP(hipMemsetAsync(slots[slot_id].bsa_blk_k[l], 0, bb, stream));
        }
    }
    MG_CHECK_HIP(hipStreamSynchronize(stream));
}

void MuseGlimmerModel::pp_record_slot_tokens(int slot_id, int start_pos, const int32_t* toks, int n) {
    if (!toks || n <= 0 || slot_id < 0) return;
    if (slot_id < (int)slot_tok_history.size()) {
        auto& sh = slot_tok_history[slot_id];
        if (start_pos == 0) {
            sh.clear();
            if (slot_id < (int)slot_tok_history_valid.size()) slot_tok_history_valid[slot_id] = true;
        }
        const bool valid = (slot_id >= (int)slot_tok_history_valid.size()) || slot_tok_history_valid[slot_id];
        if (valid && (int)sh.size() >= start_pos) {
            if ((int)sh.size() > start_pos) sh.resize((size_t)start_pos);
            const int avail = std::max(0, max_seq_len - (int)sh.size());
            const int take = std::min(n, avail);
            if (take > 0) sh.insert(sh.end(), toks, toks + take);
        } else {
            sh.clear();
            if (slot_id < (int)slot_tok_history_valid.size()) slot_tok_history_valid[slot_id] = false;
        }
    }
    if (slot_id >= (int)pp_slot_history.size()) return;
    const bool track = pp_cfg.local_fallback || (tp_rank > 0) || (pp_comm && pp_comm->max_world_size() > 2u);
    if (!track) return;
    auto& hist = pp_slot_history[slot_id];
    if (start_pos == 0) hist.clear();
    if ((int)hist.size() > start_pos) hist.resize((size_t)start_pos);
    const int avail = std::max(0, max_seq_len - (int)hist.size());
    const int take = std::min(n, avail);
    if (take > 0) hist.insert(hist.end(), toks, toks + take);
}

void MuseGlimmerModel::pp_rollback_slot_state(int slot_id, int new_pos) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (new_pos < 0) new_pos = 0;
    if (slot_id < (int)slot_tok_history.size() && (int)slot_tok_history[slot_id].size() > new_pos) {
        slot_tok_history[slot_id].resize((size_t)new_pos);
    }
    if (slot_id < (int)pp_slot_history.size() && (int)pp_slot_history[slot_id].size() > new_pos) {
        pp_slot_history[slot_id].resize((size_t)new_pos);
    }
}

void MuseGlimmerModel::record_ngram_tokens(int slot_id, int start_pos, const int32_t* toks, int n) {
    if (!toks || n <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    if (slot_id < (int)slot_tok_history.size()) {
        auto& sh = slot_tok_history[slot_id];
        if (start_pos == 0) {
            sh.clear();
            if (slot_id < (int)slot_tok_history_valid.size()) slot_tok_history_valid[slot_id] = true;
        }
        const bool valid = (slot_id >= (int)slot_tok_history_valid.size()) || slot_tok_history_valid[slot_id];
        if (valid && (int)sh.size() >= start_pos) {
            if ((int)sh.size() > start_pos) sh.resize((size_t)start_pos);
            const int avail = std::max(0, max_seq_len - (int)sh.size());
            const int take = std::min(n, avail);
            if (take > 0) sh.insert(sh.end(), toks, toks + take);
        } else {
            sh.clear();
            if (slot_id < (int)slot_tok_history_valid.size()) slot_tok_history_valid[slot_id] = false;
        }
    }
    if (slot_id < (int)slot_edit_copy.size()) {
        slot_edit_copy[(size_t)slot_id].observe(start_pos, toks, n);
    }
    if (!spec_ngram) return;
    if (start_pos == 0) {
        slot_ngram_hist[slot_id].clear();
        slot_ngram_gate[slot_id] = NgramGateState{};
    }
    slot_ngram_hist[slot_id].insert(slot_ngram_hist[slot_id].end(), toks, toks + n);
}

void MuseGlimmerModel::pp_apply_rebalanced_range(int new_ls, int new_le, bool promoted_to_tail) {
    if (promoted_to_tail) pp_cfg.role = PpRole::Tail;
    pp_cfg.layer_start = new_ls;
    pp_cfg.layer_end = new_le;
    uint64_t mu = 0, mt = 0;
    if (!load_pp_layer_range(new_ls, new_le, promoted_to_tail || pp_cfg.role == PpRole::Tail, mu, mt)) {
        throw std::runtime_error("PP dynamic layer reload failed");
    }
    if (mt > 0u && pp_comm) pp_comm->set_local_gpu_mem(mu, mt);
    for (int s = 0; s < max_slots; ++s) {
        reset_cache_kv_only(s);
        if (s < (int)pp_slot_history.size() && !pp_slot_history[s].empty()) {
            pp_slot_needs_replay[s] = true;
        }
    }
}

void MuseGlimmerModel::pp_enter_local_fallback_after_replay_failure(int active_slot_id) {
    int new_ls = 0, new_le = cfg.num_hidden_layers - 1;
    if (tp_rank == 0) {
        if (pp_comm) {
            (void)pp_comm->try_local_fallback_after_replay_failure(cfg.num_hidden_layers, new_ls, new_le);
        }
        fprintf(stderr, "[warpgrid-pp] downstream peer failed during post-rebalance replay; switching head to local fallback\n");
    } else {
        tp_failed_over_ = true;
    }
    pp_layer_start = new_ls;
    pp_layer_end = new_le;
    pp_cfg.layer_start = new_ls;
    pp_cfg.layer_end = new_le;
    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
        if (s != active_slot_id && !pp_slot_history[s].empty()) {
            pp_slot_needs_replay[s] = true;
        }
    }
}

void MuseGlimmerModel::pp_replay_slot_if_needed(int slot_id, int target_pos) {
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    if (!is_pp_head || slot_id < 0 || slot_id >= (int)pp_slot_needs_replay.size() || !pp_slot_needs_replay[slot_id]) {
        return;
    }
    pp_slot_needs_replay[slot_id] = false;
    if (target_pos <= 0 || pp_slot_history[slot_id].empty()) return;
    if ((int)pp_slot_history[slot_id].size() > target_pos) {
        pp_slot_history[slot_id].resize((size_t)target_pos);
    }
    const bool is_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_failed_over) {
        pp_local_failover_replay(nullptr, 0, target_pos, slot_id, false, true);
        return;
    }
    reset_cache_kv_only(slot_id);
    if (tp_rank == 0 && pp_comm) (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    const auto& saved = pp_slot_history[slot_id];
    int rpos = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            PpTokenReturnMsg tr{};
            if (!pp_comm || !pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, pp_act_buf.data()) ||
                !pp_comm->recv_token_return(tr)) {
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            }
            if (tp_size > 1) tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
        } else {
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&status, sizeof(status));
        }
        if (status == 1u) {
            pp_enter_local_fallback_after_replay_failure(slot_id);
            pp_local_failover_replay(nullptr, 0, target_pos, slot_id, false, true);
            return;
        }
        if (status != 0u) {
            throw std::runtime_error("PP slot KV replay failed after rebalance");
        }
        rpos += rn;
    }
}

int32_t MuseGlimmerModel::pp_replay_slot_pipeline_greedy(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return 0;
    pp_slot_needs_replay[slot_id] = false;
    const auto& saved = pp_slot_history[slot_id];
    auto replay_local_greedy = [&]() -> int32_t {
        pp_local_failover_replay(nullptr, 0, (int)saved.size(), slot_id, false, true);
        if (saved.empty()) return 0;
        int32_t ltok = 0;
        launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
        MG_CHECK_HIP(hipMemcpyAsync(&ltok, d_out_ids, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        MG_CHECK_HIP(hipStreamSynchronize(stream));
        return ltok;
    };
    const bool already_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (already_failed_over) {
        return replay_local_greedy();
    }
    reset_cache_kv_only(slot_id);
    if (tp_rank == 0 && pp_comm) (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    int32_t tok = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            PpTokenReturnMsg tr{};
            if (!pp_comm || !pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, pp_act_buf.data()) ||
                !pp_comm->recv_token_return(tr)) {
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            } else {
                tok = tr.token_id;
            }
            if (tp_size > 1) {
                tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
                if (status == 0u) tp_comm.ctrl.broadcast_bytes(&tok, sizeof(tok));
            }
        } else {
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&status, sizeof(status));
            if (status == 0u) tp_comm.ctrl.recv_bytes(&tok, sizeof(tok));
        }
        if (status == 1u) {
            pp_enter_local_fallback_after_replay_failure(slot_id);
            return replay_local_greedy();
        }
        if (status != 0u) {
            throw std::runtime_error("PP slot greedy replay failed after rebalance");
        }
        rpos += rn;
    }
    return tok;
}

void MuseGlimmerModel::pp_replay_slot_pipeline_logits(int slot_id, std::vector<float>& h_logits) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return;
    pp_slot_needs_replay[slot_id] = false;
    const auto& saved = pp_slot_history[slot_id];
    auto replay_local_logits = [&]() {
        pp_local_failover_replay(nullptr, 0, (int)saved.size(), slot_id, false, true);
        if (tp_rank == 0) {
            h_logits.resize(cfg.vocab_size);
            MG_CHECK_HIP(hipMemcpyAsync(
                h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream));
        }
        MG_CHECK_HIP(hipStreamSynchronize(stream));
    };
    const bool already_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (already_failed_over) {
        replay_local_logits();
        return;
    }
    reset_cache_kv_only(slot_id);
    if (tp_rank == 0 && pp_comm) (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        const bool is_last = (rpos + rn >= (int)saved.size());
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
            bool ok = pp_comm && pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, pp_act_buf.data());
            if (ok) {
                if (is_last) {
                    PpLogitsReturnHeader lh{};
                    ok = pp_comm->recv_logits_return(lh, h_logits);
                } else {
                    PpTokenReturnMsg tr{};
                    ok = pp_comm->recv_token_return(tr);
                }
            }
            if (!ok) {
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            }
            if (tp_size > 1) tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
        } else {
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&status, sizeof(status));
        }
        if (status == 1u) {
            pp_enter_local_fallback_after_replay_failure(slot_id);
            replay_local_logits();
            return;
        }
        if (status != 0u) {
            throw std::runtime_error("PP slot logits replay failed after rebalance");
        }
        rpos += rn;
    }
}

int32_t MuseGlimmerModel::pp_replay_slot_pipeline_sampled(int slot_id, const PpSamplingParams& sp) {
    if (slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return 0;
    pp_slot_needs_replay[slot_id] = false;
    const auto& saved = pp_slot_history[slot_id];
    auto replay_local_sampled = [&]() -> int32_t {
        pp_local_failover_replay(nullptr, 0, (int)saved.size(), slot_id, false, true);
        if (saved.empty()) return 0;
        if (tp_rank == 0) {
            std::vector<float> h_logits((size_t)cfg.vocab_size);
            MG_CHECK_HIP(hipMemcpyAsync(
                h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
        }
        MG_CHECK_HIP(hipStreamSynchronize(stream));
        return 0;
    };
    const bool already_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (already_failed_over) {
        return replay_local_sampled();
    }
    reset_cache_kv_only(slot_id);
    if (tp_rank == 0 && pp_comm) (void)pp_comm->send_reset_slot(slot_id, ++pp_req_seq);
    int rpos = 0;
    int32_t tok = 0;
    while (rpos < (int)saved.size()) {
        const int rn = std::min(max_batch_tokens, (int)saved.size() - rpos);
        const bool is_last = (rpos + rn >= (int)saved.size());
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
            PpTokenReturnMsg tr{};
            if (!pp_comm ||
                !pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, flags, pp_act_buf.data(), is_last ? &sp : nullptr) ||
                !pp_comm->recv_token_return(tr)) {
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            } else {
                tok = tr.token_id;
            }
            if (tp_size > 1) {
                tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
                if (status == 0u) tp_comm.ctrl.broadcast_bytes(&tok, sizeof(tok));
            }
        } else {
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&status, sizeof(status));
            if (status == 0u) tp_comm.ctrl.recv_bytes(&tok, sizeof(tok));
        }
        if (status == 1u) {
            pp_enter_local_fallback_after_replay_failure(slot_id);
            return replay_local_sampled();
        }
        if (status != 0u) {
            throw std::runtime_error("PP slot sampled replay failed after rebalance");
        }
        rpos += rn;
    }
    return tok;
}

void MuseGlimmerModel::reset_cache_local(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (slot_id < (int)kvqsa_snap_valid_.size()) kvqsa_snap_valid_[(size_t)slot_id] = false;
    if (slot_id < (int)slot_ngram_hist.size()) {
        slot_ngram_hist[slot_id].clear();
        slot_ngram_gate[slot_id] = NgramGateState{};
    }
    if (slot_id < (int)slot_edit_copy.size()) {
        slot_edit_copy[(size_t)slot_id].reset();
    }
    if (slot_id < (int)slot_tok_history.size()) slot_tok_history[slot_id].clear();
    if (slot_id < (int)slot_tok_history_valid.size()) slot_tok_history_valid[slot_id] = true;
    if (slot_id < (int)slot_has_cached_vision.size()) slot_has_cached_vision[slot_id] = false;
    if (slot_id < (int)pp_slot_history.size()) pp_slot_history[slot_id].clear();
    if (slot_id < (int)pp_slot_needs_replay.size()) pp_slot_needs_replay[slot_id] = false;
    pp_spec_gate.reset_slot(slot_id);
    if (df2.loaded) df2.reset_slot(slot_id);
    reset_cache_kv_only(slot_id);
}

void MuseGlimmerModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    clear_slot_vision(slot_id);
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ResetCache;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
    }
    reset_cache_local(slot_id);
    if (pp_cfg.enabled() && pp_cfg.role == PpRole::Head) {
        uint8_t fo = 0u;
        if (tp_rank == 0) {
            if (pp_comm && !pp_comm->is_failed_over()) {
                if (!pp_comm->send_reset_slot(slot_id, ++pp_req_seq) && pp_cfg.local_fallback) {
                    pp_comm->mark_failed_over();
                    for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                        if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                    }
                }
            }
            fo = (pp_comm && pp_comm->is_failed_over()) ? 1u : 0u;
            if (tp_size > 1) tp_comm.ctrl.broadcast_bytes(&fo, sizeof(fo));
        } else if (tp_size > 1) {
            tp_comm.ctrl.recv_bytes(&fo, sizeof(fo));
            if (fo != 0u && !tp_failed_over_) {
                tp_failed_over_ = true;
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
            }
        }
    }
}

void MuseGlimmerModel::linear_proj(
    int M, const __hip_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __hip_bfloat16* C) {
    if (muse_glimmer_rocm_use_fused_nvfp4_gemv(M)) {
        launch_mg_nvfp4_gemv(A, W.fp4, W.sc, W.global_scale, C, M, W.N, W.K, stream,
                             d_splitk_scratch, splitk_scratch_floats);
        return;
    }
    launch_mg_dequant_nvfp4_to_bf16(W.fp4, W.sc, W.global_scale, d_dequant_scratch, W.N, W.K, stream);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    MG_CHECK_HIPBLAS(hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        d_dequant_scratch, HIP_R_16BF, W.K,
        A, HIP_R_16BF, W.K,
        &beta,
        C, HIP_R_16BF, W.N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

void MuseGlimmerModel::ensure_pp_taps_buffer(size_t need_bytes) {
    if (need_bytes == 0u || (d_pp_taps && d_pp_taps_bytes >= need_bytes)) return;
    if (d_pp_taps) {
        gpu_free(d_pp_taps);
        d_pp_taps = nullptr;
        d_pp_taps_bytes = 0;
    }
    d_pp_taps = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(need_bytes));
    d_pp_taps_bytes = need_bytes;
}

void MuseGlimmerModel::scatter_remote_taps(const PpTapBundle& remote, int row_offset) {
    if (!df2.loaded || !d_aux_taps || remote.empty() || remote.hidden_dim != (uint32_t)cfg.hidden_size) return;
    if (row_offset < 0 || row_offset + (int)remote.num_rows > aux_taps_stride) return;
    const size_t D = (size_t)cfg.hidden_size;
    const size_t rows_elems = (size_t)remote.num_rows * D;
    for (size_t ri = 0; ri < remote.layer_ids.size(); ++ri) {
        const uint16_t lid = remote.layer_ids[ri];
        for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
            if (muse_glimmer_dflash2_tap_layer_index(df2.target_layer_ids[ti]) == (int)lid) {
                __hip_bfloat16* dst = d_aux_taps + (ti * (size_t)aux_taps_stride + (size_t)row_offset) * D;
                const uint16_t* src = remote.data.data() + ri * rows_elems;
                MG_CHECK_HIP(hipMemcpyAsync(dst, src, rows_elems * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
            }
        }
    }
    MG_CHECK_HIP(hipStreamSynchronize(stream));
}

void MuseGlimmerModel::collect_local_pp_taps(const std::vector<uint16_t>& local_taps, int num_rows, PpTapBundle& out) {
    out.clear();
    if (local_taps.empty() || !d_pp_taps || num_rows <= 0) return;
    const size_t D = (size_t)cfg.hidden_size;
    const size_t total_elems = local_taps.size() * (size_t)num_rows * D;
    std::vector<uint16_t> host_buf(total_elems);
    MG_CHECK_HIP(hipMemcpyAsync(host_buf.data(), d_pp_taps, total_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
    MG_CHECK_HIP(hipStreamSynchronize(stream));
    const size_t rows_elems = (size_t)num_rows * D;
    for (size_t i = 0; i < local_taps.size(); ++i) {
        out.append_layer(local_taps[i], (uint32_t)num_rows, (uint32_t)D, false, host_buf.data() + i * rows_elems);
    }
}

void MuseGlimmerModel::refresh_pinforge_mu_k_if_needed(int slot_id, int start_pos, int T, bool force_int2) {
    if (!kv_int2 || slot_id < 0 || slot_id >= max_slots) return;
    auto& sl = slots[slot_id];
    if (!muse_glimmer_pinforge_needs_mu_k_refresh(
            true, !sl.k_caches.empty(), sl.pf_bf16_prefix_valid, sl.pf_mu_k_tokens, start_pos, T, force_int2)) {
        return;
    }
    const int Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int HD = cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];
        if (!muse_glimmer_rocm_pinforge_global_kv_eligible(kv_int2, lw.is_sliding, lw.rope_theta, HD, Hq, Hkv)) continue;
        if (l >= (int)sl.k_caches_i2.size() || !sl.k_caches_i2[l]) continue;
        if (l >= (int)sl.k_caches.size() || !sl.k_caches[l]) continue;
        const int prefix_len = std::min(start_pos, std::min(lw.kv_cap, kMgPinForgeBf16PrefixCap));
        if (prefix_len <= 0) continue;
        launch_mg_pinforge_refresh_k_from_bf16(
            sl.k_caches[l], sl.mu_k_i2[l], sl.k_caches_i2[l], sl.k_scales_i2[l],
            prefix_len, Hkv, HD, lw.kv_cap, stream);
    }
    sl.pf_mu_k_tokens = std::min(start_pos, kMgPinForgeBf16PrefixCap);
    sl.pf_bf16_prefix_valid = false;
}

void MuseGlimmerModel::forward_tokens_gpu(
    int T, int start_pos, int slot_id, bool graph_t1, bool all_logits,
    int layer_begin, int layer_end, bool run_embed, bool run_lm_head, int aux_tok_offset,
    const std::vector<uint16_t>* pp_tap_layers) {
    const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1) : layer_end;
    const int D = cfg.hidden_size;
    const int I = (tp_inter_local_ > 0) ? tp_inter_local_ : cfg.intermediate_size;
    const int Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int HD = cfg.head_dim;
    const int Qdim = Hq * HD;
    const int KVdim = Hkv * HD;
    const int32_t* pos_ptr = graph_t1 ? d_pos : nullptr;
    const bool do_prof = profile_stages && !graph_t1;
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    if (do_prof) {
        MG_CHECK_HIP(hipEventCreate(&ev0));
        MG_CHECK_HIP(hipEventCreate(&ev1));
    }
    auto prof_start = [&]() {
        if (do_prof) MG_CHECK_HIP(hipEventRecord(ev0, stream));
    };
    auto prof_stop = [&](double& acc) {
        if (do_prof) {
            MG_CHECK_HIP(hipEventRecord(ev1, stream));
            MG_CHECK_HIP(hipEventSynchronize(ev1));
            float ms = 0.0f;
            MG_CHECK_HIP(hipEventElapsedTime(&ms, ev0, ev1));
            acc += (double)ms;
        }
    };

    if (run_embed) {
        prof_start();
        launch_mg_embed_norm_nvfp4(
            d_tokens, embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
            d_hidden, T, D, cfg.vocab_size, cfg.rms_norm_eps, stream);
        if (!graph_t1) {
            splice_vision_rows_rocm(slot_id, start_pos, T, D);
        }
        prof_stop(prof.embed_ms);
    }

    prof_start();
    launch_mg_rmsnorm(d_hidden, layers[layer_begin].input_layernorm, d_norm, T, D, cfg.rms_norm_eps, true, stream);
    prof_stop(prof.norm_ms);

    if (!graph_t1 && kv_int2 && slot_id >= 0 && slot_id < max_slots) {
        if (start_pos == 0) {
            slots[slot_id].pf_bf16_prefix_valid = true;
            slots[slot_id].pf_mu_k_tokens = std::min(T, kMgPinForgeBf16PrefixCap);
        } else {
            refresh_pinforge_mu_k_if_needed(slot_id, start_pos, T);
        }
    }

    const int N_qkvg = 2 * Qdim + 2 * KVdim;
    const bool l5_last_layer_m1 = muse_glimmer_prefill_last_layer_m1_eligible(
        rocm_prefill_opts_.last_layer_m1, eff_end, eff_end, cfg.num_hidden_layers, T,
        run_lm_head, all_logits, df2.loaded,
        pp_tap_layers != nullptr && !pp_tap_layers->empty(),
        graph_t1, false, kv_int2 || (kv_dtype != GqaKvDtype::BF16), kvqsa_loaded_ || bsa_loaded_, tp_size, pp_cfg.enabled());

    for (int l = layer_begin; l <= eff_end; ++l) {
        const auto& lw = layers[l];

        if (l5_last_layer_m1 && l == eff_end) {
            const size_t last_d_off = (size_t)(T - 1) * (size_t)D;
            const __hip_bfloat16* d_norm_last = d_norm + last_d_off;
            __hip_bfloat16* d_hidden_last = d_hidden + last_d_off;
            const int last_pos = start_pos + T - 1;
            const bool use_fused_kv =
                !muse_glimmer_rocm_use_fused_nvfp4_gemv(T) &&
                lw.qkvg_proj.fp4 != nullptr && (2 * KVdim) <= I && HD == 128;

            prof_start();
            if (use_fused_kv) {
                launch_mg_dequant_nvfp4_pair_to_bf16(
                    lw.k_proj.fp4, lw.k_proj.sc,
                    KVdim, lw.k_proj.global_scale,
                    KVdim, lw.v_proj.global_scale,
                    d_dequant_scratch, D, stream);
                const float alpha = 1.0f;
                const float beta = 0.0f;
                MG_CHECK_HIPBLAS(hipblasGemmEx(
                    hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    2 * KVdim, T, D,
                    &alpha,
                    d_dequant_scratch, HIP_R_16BF, D,
                    d_norm, HIP_R_16BF, D,
                    &beta,
                    d_mlp_gate, HIP_R_16BF, 2 * KVdim,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            } else {
                linear_proj(T, d_norm, lw.k_proj, d_k);
                linear_proj(T, d_norm, lw.v_proj, d_v);
            }
            linear_proj(1, d_norm_last, lw.q_proj, d_q);
            linear_proj(1, d_norm_last, lw.gate_proj, d_gate);
            prof_stop(prof.qkvg_ms);

            prof_start();
            if (use_fused_kv) {
                launch_mg_qk_norm_rope_kv_write_kv_fused(
                    d_mlp_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    nullptr, start_pos, T, Hkv, HD, lw.kv_cap, lw.rope_theta,
                    cfg.rms_norm_eps, stream);
            } else {
                launch_mg_qk_norm_rope_kv_write(
                    nullptr, d_k, d_v, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    nullptr, start_pos, T, 0, Hkv, HD, lw.kv_cap, lw.rope_theta,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            }
            launch_mg_qk_norm_rope_kv_write(
                d_q, nullptr, nullptr, nullptr, nullptr,
                nullptr, last_pos, 1, Hq, 0, HD, lw.kv_cap, lw.rope_theta,
                cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            launch_mg_attn_gated(
                d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                d_attn_out, nullptr, last_pos, 1, Hq, Hkv, HD, lw.kv_cap,
                lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                0, 0, rocm_prefill_opts_.t1_high_splitk);
            prof_stop(prof.attn_ms);

            prof_start();
            linear_proj(1, d_attn_out, lw.o_proj, d_sub_out);
            prof_stop(prof.oproj_ms);

            prof_start();
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_attention_layernorm, d_hidden_last,
                lw.pre_feedforward_layernorm, d_norm,
                1, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);
            prof_stop(prof.norm_ms);

            prof_start();
            launch_mg_nvfp4_gate_up_swiglu(
                d_norm,
                lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
                lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
                d_mlp_act, 1, I, D, stream);
            prof_stop(prof.mlp_gu_ms);

            prof_start();
            linear_proj(1, d_mlp_act, lw.mlp_down_proj, d_sub_out);
            prof_stop(prof.mlp_dn_ms);

            prof_start();
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden_last,
                final_norm, d_norm,
                1, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream);
            prof_stop(prof.norm_ms);
            break;
        }

        const bool use_fp8 = (kv_dtype == GqaKvDtype::FP8) &&
            l < (int)slots[slot_id].fp8_slots.size() && slots[slot_id].fp8_slots[l].active();
        const bool use_skv = (kv_dtype == GqaKvDtype::INT4_BMS) &&
            l < (int)slots[slot_id].sealkv_slots.size() && slots[slot_id].sealkv_slots[l].active();
        const bool use_pf = muse_glimmer_rocm_pinforge_global_kv_eligible(
            kv_int2, lw.is_sliding, lw.rope_theta, HD, Hq, Hkv) &&
            l < (int)slots[slot_id].k_caches_i2.size() && slots[slot_id].k_caches_i2[l];
        const bool use_fused_qkvg_prefill =
            !muse_glimmer_rocm_use_fused_nvfp4_gemv(T) &&
            rocm_prefill_opts_.fused_qkvg &&
            lw.qkvg_proj.fp4 != nullptr &&
            N_qkvg <= I && HD == 128 && !use_pf && !use_fp8 && !use_skv &&
            !(kvqsa_loaded_ && lw.has_kvqsa) && !(bsa_loaded_ && lw.has_bsa && T <= 16);

        prof_start();
        if (muse_glimmer_rocm_use_fused_nvfp4_gemv(T)) {
            launch_mg_nvfp4_gemv_qkvg(
                d_norm,
                lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, Qdim, d_q,
                lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, KVdim, d_k,
                lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, KVdim, d_v,
                lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale, Qdim, d_gate,
                T, D, stream, d_splitk_scratch, splitk_scratch_floats);
        } else if (use_fused_qkvg_prefill) {
            launch_mg_dequant_nvfp4_qkvg_to_bf16(
                lw.qkvg_proj.fp4, lw.qkvg_proj.sc,
                Qdim, lw.q_proj.global_scale,
                KVdim, lw.k_proj.global_scale,
                KVdim, lw.v_proj.global_scale,
                Qdim, lw.gate_proj.global_scale,
                d_dequant_scratch, D, stream);
            const float alpha = 1.0f;
            const float beta = 0.0f;
            MG_CHECK_HIPBLAS(hipblasGemmEx(
                hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                N_qkvg, T, D,
                &alpha,
                d_dequant_scratch, HIP_R_16BF, D,
                d_norm, HIP_R_16BF, D,
                &beta,
                d_mlp_gate, HIP_R_16BF, N_qkvg,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        } else {
            linear_proj(T, d_norm, lw.q_proj, d_q);
            linear_proj(T, d_norm, lw.k_proj, d_k);
            linear_proj(T, d_norm, lw.v_proj, d_v);
            linear_proj(T, d_norm, lw.gate_proj, d_gate);
        }
        prof_stop(prof.qkvg_ms);

        prof_start();
        if (use_fp8) {
            launch_mg_qk_norm_inplace(d_q, d_k, T, Hq, Hkv, HD, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            launch_gqa_kv_fp8_write_rocm(d_k, d_v, slots[slot_id].fp8_slots[l], T, start_pos, pos_ptr, Hkv, HD, stream);
            launch_gqa_attn_fp8_rocm(d_q, d_gate, slots[slot_id].fp8_slots[l], d_attn_out, gqa_attn_scratch, T, start_pos, pos_ptr, Hq, Hkv, HD, stream);
        } else if (use_skv) {
            launch_mg_qk_norm_inplace(d_q, d_k, T, Hq, Hkv, HD, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            launch_gqa_kv_sealkv_write_rocm(d_k, d_v, slots[slot_id].sealkv_slots[l], T, start_pos, pos_ptr, Hkv, HD, stream);
            launch_gqa_attn_sealkv_rocm(d_q, d_gate, slots[slot_id].sealkv_slots[l], d_attn_out, gqa_attn_scratch, T, start_pos, pos_ptr, Hq, Hkv, HD, stream);
        } else if (use_pf) {
            if (!graph_t1 && start_pos == 0) {
                slots[slot_id].pf_bf16_prefix_valid = true;
                launch_mg_pinforge_compute_mu_k(
                    d_k, slots[slot_id].mu_k_i2[l], T, Hkv, HD, cfg.rms_norm_eps, stream);
            }
            const int pf_bf16_cap = std::min(lw.kv_cap, kMgPinForgeBf16PrefixCap);
            const bool has_pf_bf16 =
                l < (int)slots[slot_id].k_caches.size() &&
                slots[slot_id].k_caches[l] != nullptr &&
                slots[slot_id].v_caches[l] != nullptr;
            const bool use_pf_bf16 = muse_glimmer_pinforge_use_bf16_prefix(
                true, has_pf_bf16, slots[slot_id].pf_bf16_prefix_valid, start_pos + T, graph_t1);
            if (use_pf_bf16) {
                launch_mg_qk_norm_pinforge_kv_write(
                    nullptr, d_k, d_v, slots[slot_id].mu_k_i2[l],
                    slots[slot_id].k_caches_i2[l], slots[slot_id].v_caches_i2[l],
                    slots[slot_id].k_scales_i2[l], slots[slot_id].v_scales_i2[l],
                    pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_mg_qk_norm_rope_kv_write(
                    d_q, d_k, d_v, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    pos_ptr, start_pos, T, Hq, Hkv, HD, pf_bf16_cap, lw.rope_theta,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_mg_attn_gated(
                    d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    d_attn_out, pos_ptr, start_pos, T, Hq, Hkv, HD, pf_bf16_cap,
                    0, stream, &attn_splitk, 0, 0, rocm_prefill_opts_.t1_high_splitk);
            } else {
                if (!graph_t1) slots[slot_id].pf_bf16_prefix_valid = false;
                launch_mg_qk_norm_pinforge_kv_write(
                    d_q, d_k, d_v, slots[slot_id].mu_k_i2[l],
                    slots[slot_id].k_caches_i2[l], slots[slot_id].v_caches_i2[l],
                    slots[slot_id].k_scales_i2[l], slots[slot_id].v_scales_i2[l],
                    pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_mg_pinforge_attn_gated(
                    d_q, d_gate, slots[slot_id].mu_k_i2[l],
                    slots[slot_id].k_caches_i2[l], slots[slot_id].v_caches_i2[l],
                    slots[slot_id].k_scales_i2[l], slots[slot_id].v_scales_i2[l],
                    d_attn_out, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap, stream, &attn_splitk);
            }
        } else if (use_fused_qkvg_prefill) {
            launch_mg_qk_norm_rope_kv_write_qkvg(
                d_mlp_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta,
                cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            if (bsa_loaded_ && lw.has_bsa &&
                l < (int)slots[slot_id].bsa_blk_k.size() && slots[slot_id].bsa_blk_k[l]) {
                const int bs = block_sparse_cfg.effective_block_size();
                int b0 = 0, b1 = 0;
                block_sparse_cfg.completed_block_range(start_pos, T, b0, b1);
                if (b0 < b1) {
                    launch_mg_bsa_update_k_summary(
                        slots[slot_id].k_caches[l], slots[slot_id].bsa_blk_k[l],
                        b0, b1, Hkv, HD, bs, bsa_max_blocks_, stream);
                }
            }
            launch_mg_attn_gated(
                d_mlp_gate, d_mlp_gate + (Qdim + 2 * KVdim),
                slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                d_attn_out, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                N_qkvg, N_qkvg, rocm_prefill_opts_.t1_high_splitk);
        } else {
        launch_mg_qk_norm_rope_kv_write(
            d_q, d_k, d_v, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
            pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta,
            cfg.rms_norm_eps, cfg.qk_scale_factor, stream);

        if (bsa_loaded_ && lw.has_bsa &&
            l < (int)slots[slot_id].bsa_blk_k.size() && slots[slot_id].bsa_blk_k[l]) {
            const int bs = block_sparse_cfg.effective_block_size();
            int b0 = 0, b1 = 0;
            block_sparse_cfg.completed_block_range(start_pos, T, b0, b1);
            if (b0 < b1) {
                launch_mg_bsa_update_k_summary(
                    slots[slot_id].k_caches[l], slots[slot_id].bsa_blk_k[l],
                    b0, b1, Hkv, HD, bs, bsa_max_blocks_, stream);
            }
            if (T <= 16 && HD == 128 && block_sparse_cfg.should_use_sparse(start_pos)) {
                const int n_sink = block_sparse_cfg.effective_sink_blocks();
                const int n_topk = block_sparse_cfg.effective_top_k_blocks();
                const int n_sel = n_sink + n_topk;
                const int n_loc = block_sparse_cfg.effective_local_blocks();
                const int max_pin0 = block_sparse_cfg.pin0_for_pos(start_pos + T - 1);
                launch_mg_bsa_score_blocks(
                    d_q, slots[slot_id].bsa_blk_k[l], d_bsa_scores,
                    T, start_pos, max_pin0, Hq, Hkv, HD, bs, n_sink, n_loc, stream);
                launch_mg_bsa_topk_blocks(
                    d_bsa_scores, d_bsa_sel, T, start_pos, max_pin0, bs, n_sink, n_topk, n_loc, stream);
                launch_mg_attn_gated_sparse(
                    d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    d_bsa_sel, d_attn_out, T, start_pos, Hq, Hkv, HD, bs, n_sel, n_loc, stream, &attn_splitk);
            } else {
                launch_mg_attn_gated(
                    d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    d_attn_out, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                    lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                    0, 0, rocm_prefill_opts_.t1_high_splitk);
            }
        } else if (kvqsa_loaded_ && lw.has_kvqsa &&
            l < (int)slots[slot_id].kvqsa_k_tails.size() && slots[slot_id].kvqsa_k_tails[l]) {
            const int r = kvqsa_cfg.effective_ratio();
            const int idx_heads = kvqsa_cfg.idx_heads;
            const int idx_dim = kvqsa_cfg.idx_dim;
            const float alpha1 = 1.0f;
            const float beta0 = 0.0f;
            MG_CHECK_HIPBLAS(hipblasGemmEx(
                hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                idx_dim, T, D,
                &alpha1,
                lw.kvqsa_k_proj, HIP_R_16BF, D,
                d_norm, HIP_R_16BF, D,
                &beta0,
                d_kvqsa_k, HIP_R_16BF, idx_dim,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            const bool capture_snaps = (T > 1 && T <= 16);
            if (slot_id >= 0 && slot_id < (int)kvqsa_snap_valid_.size()) {
                kvqsa_snap_valid_[(size_t)slot_id] = capture_snaps;
            }
            launch_mg_kvqsa_k_compress(
                d_kvqsa_k, lw.kvqsa_k_norm,
                slots[slot_id].kvqsa_k_tails[l],
                slots[slot_id].kvqsa_blk_caches[l],
                slots[slot_id].kvqsa_tail_snaps[l],
                T, start_pos, idx_dim, r, kvqsa_max_blocks_, cfg.rms_norm_eps,
                capture_snaps, stream);
            if (T <= 16 && HD == 128 && kvqsa_cfg.should_use_sparse(start_pos)) {
                const int n_sel = kvqsa_cfg.n_sel_blocks();
                const int n_pin = kvqsa_cfg.n_pin_blocks();
                const int max_pin0 = kvqsa_cfg.pin0_for_pos(start_pos + T - 1);
                MG_CHECK_HIPBLAS(hipblasGemmEx(
                    hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    idx_heads * idx_dim, T, D,
                    &alpha1,
                    lw.kvqsa_q_proj, HIP_R_16BF, D,
                    d_norm, HIP_R_16BF, D,
                    &beta0,
                    d_kvqsa_q, HIP_R_16BF, idx_heads * idx_dim,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                launch_mg_kvqsa_q_norm(d_kvqsa_q, lw.kvqsa_q_norm, T, idx_heads, idx_dim, cfg.rms_norm_eps, stream);
                launch_mg_kvqsa_score_blocks(
                    d_kvqsa_q, slots[slot_id].kvqsa_blk_caches[l], d_kvqsa_scores,
                    T, start_pos, max_pin0, idx_heads, idx_dim, r, n_pin, stream);
                launch_mg_kvqsa_topk_blocks(
                    d_kvqsa_scores, d_kvqsa_sel, T, start_pos, max_pin0, r, n_sel, n_pin, stream);
                launch_mg_attn_gated_sparse(
                    d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    d_kvqsa_sel, d_attn_out, T, start_pos, Hq, Hkv, HD, r, n_sel, n_pin, stream, &attn_splitk);
            } else {
                launch_mg_attn_gated(
                    d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    d_attn_out, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                    lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                    0, 0, rocm_prefill_opts_.t1_high_splitk);
            }
        } else {
            launch_mg_attn_gated(
                d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                d_attn_out, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                0, 0, rocm_prefill_opts_.t1_high_splitk);
        }
        }
        prof_stop(prof.attn_ms);

        prof_start();
        linear_proj(T, d_attn_out, lw.o_proj, d_sub_out);
        if (tp_size > 1) {
            tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(d_sub_out), (size_t)T * (size_t)D, stream);
        }
        prof_stop(prof.oproj_ms);

        prof_start();
        launch_mg_post_norm_res_pre_norm(
            d_sub_out, lw.post_attention_layernorm, d_hidden,
            lw.pre_feedforward_layernorm, d_norm,
            T, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);
        prof_stop(prof.norm_ms);

        prof_start();
        if (muse_glimmer_rocm_use_fused_nvfp4_gemv(T)) {
            launch_mg_nvfp4_gate_up_swiglu(
                d_norm,
                lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
                lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
                d_mlp_act, T, I, D, stream, d_splitk_scratch, splitk_scratch_floats);
        } else if (rocm_prefill_opts_.fused_gate_up && lw.mlp_gate_up_proj.fp4 != nullptr) {
            launch_mg_dequant_nvfp4_pair_to_bf16(
                lw.mlp_gate_up_proj.fp4, lw.mlp_gate_up_proj.sc,
                I, lw.mlp_gate_proj.global_scale,
                I, lw.mlp_up_proj.global_scale,
                d_dequant_scratch, D, stream);
            const float alpha = 1.0f;
            const float beta = 0.0f;
            MG_CHECK_HIPBLAS(hipblasGemmEx(
                hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                2 * I, T, D,
                &alpha,
                d_dequant_scratch, HIP_R_16BF, D,
                d_norm, HIP_R_16BF, D,
                &beta,
                d_mlp_gate_up, HIP_R_16BF, 2 * I,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
            launch_mg_swiglu_interleaved(d_mlp_gate_up, d_mlp_act, T, I, stream);
        } else {
            linear_proj(T, d_norm, lw.mlp_gate_proj, d_mlp_gate);
            linear_proj(T, d_norm, lw.mlp_up_proj, d_mlp_up);
            launch_mg_swiglu(d_mlp_gate, d_mlp_up, d_mlp_act, T * I, stream);
        }
        prof_stop(prof.mlp_gu_ms);

        prof_start();
        linear_proj(T, d_mlp_act, lw.mlp_down_proj, d_sub_out);
        if (tp_size > 1) {
            tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(d_sub_out), (size_t)T * (size_t)D, stream);
        }
        prof_stop(prof.mlp_dn_ms);

        prof_start();
        if (l < eff_end) {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                layers[l + 1].input_layernorm, d_norm,
                T, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);
        } else if (!run_lm_head) {
            launch_mg_centered_rmsnorm_residual_add(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden, T, D, cfg.post_norm_eps, stream);
        } else if (all_logits) {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                final_norm, d_norm,
                T, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream);
        } else {
            launch_mg_centered_rmsnorm_residual_add(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden, T, D, cfg.post_norm_eps, stream);
            const __hip_bfloat16* last_h = d_hidden + (size_t)(T - 1) * (size_t)D;
            launch_mg_rmsnorm(last_h, final_norm, d_norm, 1, D, cfg.rms_norm_eps, false, stream);
        }
        prof_stop(prof.norm_ms);

        if (df2.loaded && d_aux_taps) {
            const size_t aux_off = (size_t)std::max(0, aux_tok_offset);
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (muse_glimmer_dflash2_tap_layer_index(df2.target_layer_ids[ti]) == l) {
                    __hip_bfloat16* dst_tap = d_aux_taps + (ti * (size_t)aux_taps_stride + aux_off) * (size_t)D;
                    MG_CHECK_HIP(hipMemcpyAsync(
                        dst_tap, d_hidden, (size_t)T * (size_t)D * sizeof(__hip_bfloat16),
                        hipMemcpyDeviceToDevice, stream));
                    break;
                }
            }
        }
        if (pp_tap_layers != nullptr && !pp_tap_layers->empty() && d_pp_taps) {
            for (size_t ti = 0; ti < pp_tap_layers->size(); ++ti) {
                if ((int)(*pp_tap_layers)[ti] == l) {
                    __hip_bfloat16* dst_tap = d_pp_taps + ti * (size_t)T * (size_t)D;
                    MG_CHECK_HIP(hipMemcpyAsync(
                        dst_tap, d_hidden, (size_t)T * (size_t)D * sizeof(__hip_bfloat16),
                        hipMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    if (run_lm_head) {
        prof_start();
        const int n_logits = all_logits ? T : 1;
        launch_mg_nvfp4_lm_head_softcap(
            d_norm, lm_head.fp4, lm_head.sc, lm_head.global_scale,
            cfg.output_multiplier, logit_softcap_,
            d_logits_f32, n_logits, cfg.vocab_size, D, stream);
        prof_stop(prof.lm_head_ms);
    }

    if (do_prof) {
        ++prof.steps;
        (void)hipEventDestroy(ev0);
        (void)hipEventDestroy(ev1);
    }
}

void MuseGlimmerModel::pp_local_failover_replay(
    const int32_t* h_tokens, int T, int start_pos, int slot_id, bool all_logits, bool force_full_replay) {
    if (!force_full_replay && start_pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
        forward_tokens_gpu(T, 0, slot_id, false, all_logits, pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
        return;
    }
    reset_cache_kv_only(slot_id);
    const auto& hist = pp_slot_history[slot_id];
    int pos = 0;
    while (pos < (int)hist.size()) {
        const int n = std::min(max_batch_tokens, (int)hist.size() - pos);
        const bool is_last = (pos + n >= (int)hist.size());
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, hist.data() + pos, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        forward_tokens_gpu(n, pos, slot_id, false, is_last && all_logits);
        pos += n;
    }
    (void)h_tokens;
    (void)T;
}

int32_t MuseGlimmerModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardGreedy;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)T * sizeof(int32_t));
    }
    return forward_and_greedy_impl(h_tokens, T, start_pos, slot_id);
}

int32_t MuseGlimmerModel::forward_and_greedy_impl(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    record_ngram_tokens(slot_id, start_pos, h_tokens, T);
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    pp_replay_slot_if_needed(slot_id, start_pos);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        if (df2.loaded && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
            df2_precommitted_len[slot_id] = 0;
        }
        int pos = start_pos;
        int offset = 0;
        int32_t tok = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
                PpTokenReturnMsg tr{};
                PpTapBundle remote_taps{};
                if (!pp_comm || !pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, 0u, pp_act_buf.data(), nullptr, tap_req) ||
                    !pp_comm->recv_token_return(tr, nullptr, tap_req ? &remote_taps : nullptr)) {
                    PpDownstreamFailedHeader df{};
                    const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                    const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                    const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                    if (pp_comm && pp_comm->rebalance_surviving_stages(
                            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                            rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                        pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                    } else {
                        pp_status = pp_cfg.local_fallback ? 1u : 2u;
                    }
                } else {
                    if (tap_req) {
                        scatter_remote_taps(remote_taps, 0);
                        if (!is_last && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
                            commit_dspark_context(n, pos, slot_id, 0);
                            df2_precommitted_len[slot_id] += n;
                        }
                    }
                    tok = tr.token_id;
                }
                if (tp_size > 1) {
                    tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                    if (pp_status == 0u) tp_comm.ctrl.broadcast_bytes(&tok, sizeof(tok));
                    else if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
                }
            } else {
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 0u) tp_comm.ctrl.recv_bytes(&tok, sizeof(tok));
                else if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
            }
            if (pp_status == 3u) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
                tok = pp_replay_slot_pipeline_greedy(slot_id);
                pos += n;
                offset += n;
                const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
                if (now_failed_over) {
                    if (offset < T) {
                        while (offset < T) {
                            const int rn = std::min(max_batch_tokens, T - offset);
                            MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                            forward_tokens_gpu(rn, pos, slot_id, false, false);
                            pos += rn;
                            offset += rn;
                        }
                        launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                        MG_CHECK_HIP(hipMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                        MG_CHECK_HIP(hipStreamSynchronize(stream));
                    }
                    return tok;
                }
                continue;
            }
            if (pp_status == 1u) {
                if (tp_rank == 0) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    if (pp_comm) pp_comm->mark_failed_over();
                } else {
                    tp_failed_over_ = true;
                }
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
                pp_local_failover_replay(h_tokens + offset, n, pos, slot_id, false);
                pos += n;
                offset += n;
                while (offset < T) {
                    const int rn = std::min(max_batch_tokens, T - offset);
                    MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                MG_CHECK_HIP(hipMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                return tok;
            }
            if (pp_status != 0u) {
                throw std::runtime_error("PP downstream activation handoff failed");
            }
            pos += n;
            offset += n;
        }
        return tok;
    }
    const bool allow_t1_graph =
        !kv_int2 || slot_id < 0 || slot_id >= max_slots ||
        !slots[slot_id].pf_bf16_prefix_valid ||
        (start_pos + 1) > kMgPinForgeBf16PrefixCap;
    if (T == 1 && use_hip_graph && allow_t1_graph && !profile_stages && slot_id >= 0 && slot_id < max_slots &&
        !slot_vision_overlaps_rocm(slot_id, start_pos, 1)) {
        if (kv_int2) {
            refresh_pinforge_mu_k_if_needed(slot_id, start_pos, 1);
            slots[slot_id].pf_bf16_prefix_valid = false;
        }
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        MG_CHECK_HIP(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!decode_graphs[slot_id]) {
            hipGraph_t graph = nullptr;
            MG_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            forward_tokens_gpu(1, start_pos, slot_id, true);
            launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_HIP(hipStreamEndCapture(stream, &graph));
            MG_CHECK_HIP(hipGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
            MG_CHECK_HIP(hipGraphDestroy(graph));
        }
        MG_CHECK_HIP(hipGraphLaunch(decode_graphs[slot_id], stream));
        int32_t tok = 0;
        MG_CHECK_HIP(hipMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        MG_CHECK_HIP(hipStreamSynchronize(stream));
        return tok;
    }

    if (T == 1 && use_hip_graph && allow_t1_graph && !profile_stages && slot_id >= 0 && slot_id < max_slots &&
        !slot_vision_overlaps_rocm(slot_id, start_pos, 1)) {
        if (kv_int2) {
            refresh_pinforge_mu_k_if_needed(slot_id, start_pos, 1);
            slots[slot_id].pf_bf16_prefix_valid = false;
        }
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        MG_CHECK_HIP(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!decode_graphs[slot_id]) {
            hipGraph_t graph = nullptr;
            MG_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            forward_tokens_gpu(1, start_pos, slot_id, true);
            launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_HIP(hipStreamEndCapture(stream, &graph));
            MG_CHECK_HIP(hipGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
            MG_CHECK_HIP(hipGraphDestroy(graph));
        }
        MG_CHECK_HIP(hipGraphLaunch(decode_graphs[slot_id], stream));
    } else {
        int pos = start_pos;
        int offset = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false);
            pos += n;
            offset += n;
        }
    }
    launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
    int32_t tok = 0;
    MG_CHECK_HIP(hipMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
    MG_CHECK_HIP(hipStreamSynchronize(stream));
    return tok;
}

int32_t MuseGlimmerModel::forward_and_sample(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, int top_k, float min_p,
    std::mt19937& rng, int slot_id) {
    PpSamplingParams sp{};
    sp.temp = temp;
    sp.top_p = top_p;
    sp.min_p = min_p;
    sp.top_k = top_k;
    sp.seed = draw_pp_step_seed(rng);
    return forward_and_sample_with_params(h_tokens, T, start_pos, sp, slot_id);
}

int32_t MuseGlimmerModel::forward_and_sample_with_params(
    const int32_t* h_tokens, int T, int start_pos,
    const PpSamplingParams& sp, int slot_id) {
    if (T <= 0) return 0;
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardSampled;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)T * sizeof(int32_t));
    }
    return forward_and_sample_impl(h_tokens, T, start_pos, sp, slot_id);
}

int32_t MuseGlimmerModel::forward_and_sample_impl(
    const int32_t* h_tokens, int T, int start_pos, const PpSamplingParams& sp, int slot_id) {
    if (T <= 0) return 0;
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    pp_replay_slot_if_needed(slot_id, start_pos);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        record_ngram_tokens(slot_id, start_pos, h_tokens, T);
        if (df2.loaded && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
            df2_precommitted_len[slot_id] = 0;
        }
        int pos = start_pos;
        int offset = 0;
        int32_t tok = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
                const uint32_t flags = is_last ? kPpActFlagTailSample : 0u;
                PpTokenReturnMsg tr{};
                PpTapBundle remote_taps{};
                if (!pp_comm ||
                    !pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, pp_act_buf.data(), is_last ? &sp : nullptr, tap_req) ||
                    !pp_comm->recv_token_return(tr, nullptr, tap_req ? &remote_taps : nullptr)) {
                    PpDownstreamFailedHeader df{};
                    const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                    const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                    const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                    if (pp_comm && pp_comm->rebalance_surviving_stages(
                            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                            rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                        pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                    } else {
                        pp_status = pp_cfg.local_fallback ? 1u : 2u;
                    }
                } else {
                    if (tap_req) {
                        scatter_remote_taps(remote_taps, 0);
                        if (!is_last && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
                            commit_dspark_context(n, pos, slot_id, 0);
                            df2_precommitted_len[slot_id] += n;
                        }
                    }
                    tok = tr.token_id;
                }
                if (tp_size > 1) {
                    tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                    if (pp_status == 0u) tp_comm.ctrl.broadcast_bytes(&tok, sizeof(tok));
                    else if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
                }
            } else {
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 0u) tp_comm.ctrl.recv_bytes(&tok, sizeof(tok));
                else if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
            }
            if (pp_status == 3u) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
                if (is_last) {
                    return pp_replay_slot_pipeline_sampled(slot_id, sp);
                }
                (void)pp_replay_slot_pipeline_greedy(slot_id);
                pos += n;
                offset += n;
                const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
                if (now_failed_over) {
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                        forward_tokens_gpu(rn, pos, slot_id, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    if (tp_rank == 0) {
                        std::vector<float> h_logits((size_t)cfg.vocab_size);
                        MG_CHECK_HIP(hipMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                        MG_CHECK_HIP(hipStreamSynchronize(stream));
                        return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    }
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    return 0;
                }
                continue;
            }
            if (pp_status == 1u) {
                if (tp_rank == 0) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    if (pp_comm) pp_comm->mark_failed_over();
                } else {
                    tp_failed_over_ = true;
                }
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
                pp_local_failover_replay(h_tokens + offset, n, pos, slot_id, false);
                pos += n;
                offset += n;
                while (offset < T) {
                    const int rn = std::min(max_batch_tokens, T - offset);
                    MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                if (tp_rank == 0) {
                    std::vector<float> h_logits((size_t)cfg.vocab_size);
                    MG_CHECK_HIP(hipMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                }
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                return 0;
            }
            if (pp_status != 0u) {
                throw std::runtime_error("PP downstream tail-sample handoff failed");
            }
            pos += n;
            offset += n;
        }
        return tok;
    }
    std::vector<float> logits;
    forward_logits_impl(h_tokens, T, start_pos, logits, slot_id);
    if (tp_rank == 0 && !logits.empty()) {
        return pp_sample_token(logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
    }
    return 0;
}

void MuseGlimmerModel::forward_logits(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) return;
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardLogits;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)T * sizeof(int32_t));
    }
    forward_logits_impl(h_tokens, T, start_pos, h_logits, slot_id);
}

void MuseGlimmerModel::forward_logits_impl(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (T <= 0) return;
    record_ngram_tokens(slot_id, start_pos, h_tokens, T);
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    pp_replay_slot_if_needed(slot_id, start_pos);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        if (df2.loaded && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
            df2_precommitted_len[slot_id] = 0;
        }
        int pos = start_pos;
        int offset = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            const bool is_last = (offset + n >= T);
            pp_record_slot_tokens(slot_id, pos, h_tokens + offset, n);
            MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
                const uint32_t flags = is_last ? kPpActFlagWantLogits : 0u;
                PpTapBundle remote_taps{};
                bool ok = pp_comm && pp_comm->send_activations(++pp_req_seq, slot_id, pos, n, flags, pp_act_buf.data(), nullptr, tap_req);
                if (ok) {
                    if (is_last) {
                        PpLogitsReturnHeader lh{};
                        ok = pp_comm->recv_logits_return(lh, h_logits, tap_req ? &remote_taps : nullptr);
                    } else {
                        PpTokenReturnMsg tr{};
                        ok = pp_comm->recv_token_return(tr, nullptr, tap_req ? &remote_taps : nullptr);
                    }
                }
                if (ok && tap_req) {
                    scatter_remote_taps(remote_taps, 0);
                    if (!is_last && slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
                        commit_dspark_context(n, pos, slot_id, 0);
                        df2_precommitted_len[slot_id] += n;
                    }
                }
                if (!ok) {
                    PpDownstreamFailedHeader df{};
                    const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                    const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                    const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                    if (pp_comm && pp_comm->rebalance_surviving_stages(
                            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                            rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                        pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                    } else {
                        pp_status = pp_cfg.local_fallback ? 1u : 2u;
                    }
                }
                if (tp_size > 1) {
                    tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                    if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
                }
            } else {
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
            }
            if (pp_status == 3u) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
                if (is_last) {
                    pp_replay_slot_pipeline_logits(slot_id, h_logits);
                    return;
                }
                (void)pp_replay_slot_pipeline_greedy(slot_id);
                pos += n;
                offset += n;
                const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
                if (now_failed_over) {
                    while (offset < T) {
                        const int rn = std::min(max_batch_tokens, T - offset);
                        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                        forward_tokens_gpu(rn, pos, slot_id, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    if (tp_rank == 0) {
                        h_logits.resize(cfg.vocab_size);
                        MG_CHECK_HIP(hipMemcpyAsync(
                            h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream));
                    }
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    return;
                }
                continue;
            }
            if (pp_status == 1u) {
                if (tp_rank == 0) {
                    fprintf(stderr, "[warpgrid-pp] downstream peer failed; switching head to local fallback\n");
                    if (pp_comm) pp_comm->mark_failed_over();
                } else {
                    tp_failed_over_ = true;
                }
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
                pp_local_failover_replay(h_tokens + offset, n, pos, slot_id, false);
                pos += n;
                offset += n;
                while (offset < T) {
                    const int rn = std::min(max_batch_tokens, T - offset);
                    MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                if (tp_rank == 0) {
                    h_logits.resize(cfg.vocab_size);
                    MG_CHECK_HIP(hipMemcpyAsync(
                        h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream));
                }
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                return;
            }
            if (pp_status != 0u) {
                throw std::runtime_error("PP downstream logits handoff failed");
            }
            pos += n;
            offset += n;
        }
        return;
    }
    const bool allow_t1_graph =
        !kv_int2 || slot_id < 0 || slot_id >= max_slots ||
        !slots[slot_id].pf_bf16_prefix_valid ||
        (start_pos + 1) > kMgPinForgeBf16PrefixCap;
    if (T == 1 && use_hip_graph && allow_t1_graph && !profile_stages && slot_id >= 0 && slot_id < max_slots &&
        !slot_vision_overlaps_rocm(slot_id, start_pos, 1)) {
        if (kv_int2) {
            refresh_pinforge_mu_k_if_needed(slot_id, start_pos, 1);
            slots[slot_id].pf_bf16_prefix_valid = false;
        }
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        MG_CHECK_HIP(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!decode_graphs[slot_id]) {
            hipGraph_t graph = nullptr;
            MG_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            forward_tokens_gpu(1, start_pos, slot_id, true);
            launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_HIP(hipStreamEndCapture(stream, &graph));
            MG_CHECK_HIP(hipGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
            MG_CHECK_HIP(hipGraphDestroy(graph));
        }
        MG_CHECK_HIP(hipGraphLaunch(decode_graphs[slot_id], stream));
    } else {
        int pos = start_pos;
        int offset = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false);
            pos += n;
            offset += n;
        }
    }
    h_logits.resize(cfg.vocab_size);
    MG_CHECK_HIP(hipMemcpyAsync(
        h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream));
    MG_CHECK_HIP(hipStreamSynchronize(stream));
}

void MuseGlimmerModel::forward_batch_decode_kernels_gpu(
    int B, int layer_begin, int layer_end, bool run_embed, bool run_lm_head,
    int aux_tok_offset, const std::vector<uint16_t>* pp_tap_layers, int common_prefix_len,
    bool batch_use_pf_bf16) {
    const int D = cfg.hidden_size;
    const int I = (tp_inter_local_ > 0) ? tp_inter_local_ : cfg.intermediate_size;
    const int Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int HD = cfg.head_dim;
    const int Qdim = Hq * HD;
    const int KVdim = Hkv * HD;
    const int eff_begin = std::max(0, layer_begin);
    const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1)
                                        : std::min(layer_end, cfg.num_hidden_layers - 1);

    if (run_embed) {
        launch_mg_embed_norm_nvfp4(
            d_tokens, embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
            d_hidden, B, D, cfg.vocab_size, cfg.rms_norm_eps, stream);
    }
    if (eff_begin <= eff_end) {
        launch_mg_rmsnorm(d_hidden, layers[eff_begin].input_layernorm, d_norm, B, D, cfg.rms_norm_eps, true, stream);
    }

    for (int l = eff_begin; l <= eff_end; ++l) {
        const auto& lw = layers[l];
        const size_t ptr_off = (size_t)l * (size_t)B;
        __hip_bfloat16** k_ptrs_l = d_batch_k_ptrs + ptr_off;
        __hip_bfloat16** v_ptrs_l = d_batch_v_ptrs + ptr_off;

        launch_mg_nvfp4_gemv_qkvg(
            d_norm,
            lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, Qdim, d_q,
            lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, KVdim, d_k,
            lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, KVdim, d_v,
            lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale, Qdim, d_gate,
            B, D, stream, d_splitk_scratch, splitk_scratch_floats);

        const bool use_fp8 = (kv_dtype == GqaKvDtype::FP8) && !lw.is_sliding && cfg.is_nope(l) && d_batch_fp8_slots != nullptr;
        const bool use_skv = (kv_dtype == GqaKvDtype::INT4_BMS) && !lw.is_sliding && cfg.is_nope(l) && d_batch_sealkv_slots != nullptr;
        const bool use_pf = muse_glimmer_rocm_pinforge_global_kv_eligible(
            kv_int2, lw.is_sliding, lw.rope_theta, HD, Hq, Hkv) && d_batch_pf_k_ptrs != nullptr;
        if (use_fp8) {
            const GqaFp8KvSlotRocm* fp8_l = d_batch_fp8_slots + ptr_off;
            launch_mg_qk_norm_inplace(d_q, d_k, B, Hq, Hkv, HD, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            launch_gqa_kv_fp8_write_batch_rocm(d_k, d_v, fp8_l, d_batch_positions, B, Hkv, HD, stream);
            launch_gqa_attn_fp8_batch_rocm(d_q, d_gate, fp8_l, d_batch_positions, d_attn_out, gqa_attn_scratch, B, Hq, Hkv, HD, stream);
        } else if (use_skv) {
            const GqaSealKvSlotRocm* skv_l = d_batch_sealkv_slots + ptr_off;
            launch_mg_qk_norm_inplace(d_q, d_k, B, Hq, Hkv, HD, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            launch_gqa_kv_sealkv_write_batch_rocm(d_k, d_v, skv_l, d_batch_positions, B, Hkv, HD, stream);
            launch_gqa_attn_sealkv_batch_rocm(d_q, d_gate, skv_l, d_batch_positions, d_attn_out, gqa_attn_scratch, B, Hq, Hkv, HD, stream);
        } else if (use_pf) {
            if (batch_use_pf_bf16) {
                const int pf_bf16_cap = std::min(lw.kv_cap, kMgPinForgeBf16PrefixCap);
                launch_mg_qk_norm_pinforge_kv_write_batch(
                    nullptr, d_k, d_v,
                    d_batch_pf_mu_ptrs + ptr_off, d_batch_pf_k_ptrs + ptr_off, d_batch_pf_v_ptrs + ptr_off,
                    d_batch_pf_ksc_ptrs + ptr_off, d_batch_pf_vsc_ptrs + ptr_off,
                    d_batch_positions, B, Hq, Hkv, HD, lw.kv_cap, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_mg_qk_norm_rope_kv_write_batch(
                    d_q, d_k, d_v, k_ptrs_l, v_ptrs_l, d_batch_positions,
                    B, Hq, Hkv, HD, pf_bf16_cap, lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_mg_attn_gated_batch(
                    d_q, d_gate, k_ptrs_l, v_ptrs_l, d_attn_out, d_batch_positions,
                    B, Hq, Hkv, HD, pf_bf16_cap, 0, stream, &attn_splitk, 0);
            } else {
                launch_mg_qk_norm_pinforge_kv_write_batch(
                    d_q, d_k, d_v,
                    d_batch_pf_mu_ptrs + ptr_off, d_batch_pf_k_ptrs + ptr_off, d_batch_pf_v_ptrs + ptr_off,
                    d_batch_pf_ksc_ptrs + ptr_off, d_batch_pf_vsc_ptrs + ptr_off,
                    d_batch_positions, B, Hq, Hkv, HD, lw.kv_cap, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_mg_pinforge_attn_gated_batch(
                    d_q, d_gate,
                    d_batch_pf_mu_ptrs + ptr_off, d_batch_pf_k_ptrs + ptr_off, d_batch_pf_v_ptrs + ptr_off,
                    d_batch_pf_ksc_ptrs + ptr_off, d_batch_pf_vsc_ptrs + ptr_off,
                    d_attn_out, d_batch_positions, B, Hq, Hkv, HD, lw.kv_cap, stream, &attn_splitk);
            }
        } else {
            launch_mg_qk_norm_rope_kv_write_batch(
                d_q, d_k, d_v, k_ptrs_l, v_ptrs_l, d_batch_positions,
                B, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);

            launch_mg_attn_gated_batch(
                d_q, d_gate, k_ptrs_l, v_ptrs_l, d_attn_out, d_batch_positions,
                B, Hq, Hkv, HD, lw.kv_cap, lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                lw.is_sliding ? 0 : common_prefix_len);
        }

        linear_proj(B, d_attn_out, lw.o_proj, d_sub_out);
        if (tp_size > 1) {
            tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(d_sub_out), (size_t)B * (size_t)D, stream);
        }
        launch_mg_post_norm_res_pre_norm(
            d_sub_out, lw.post_attention_layernorm, d_hidden,
            lw.pre_feedforward_layernorm, d_norm,
            B, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);

        launch_mg_nvfp4_gate_up_swiglu(
            d_norm,
            lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
            lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
            d_mlp_act, B, I, D, stream, d_splitk_scratch, splitk_scratch_floats);
        linear_proj(B, d_mlp_act, lw.mlp_down_proj, d_sub_out);
        if (tp_size > 1) {
            tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(d_sub_out), (size_t)B * (size_t)D, stream);
        }
        if (l < eff_end) {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                layers[l + 1].input_layernorm, d_norm,
                B, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);
        } else if (!run_lm_head) {
            launch_mg_centered_rmsnorm_residual_add(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden, B, D, cfg.post_norm_eps, stream);
        } else {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                final_norm, d_norm,
                B, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream);
        }
        if (df2.loaded && d_aux_taps) {
            const size_t aux_off = (size_t)std::max(0, aux_tok_offset);
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (muse_glimmer_dflash2_tap_layer_index(df2.target_layer_ids[ti]) == l) {
                    __hip_bfloat16* dst_tap = d_aux_taps + (ti * (size_t)aux_taps_stride + aux_off) * (size_t)D;
                    MG_CHECK_HIP(hipMemcpyAsync(
                        dst_tap, d_hidden, (size_t)B * (size_t)D * sizeof(__hip_bfloat16),
                        hipMemcpyDeviceToDevice, stream));
                    break;
                }
            }
        }
        if (pp_tap_layers != nullptr && !pp_tap_layers->empty() && d_pp_taps) {
            for (size_t ti = 0; ti < pp_tap_layers->size(); ++ti) {
                if ((int)(*pp_tap_layers)[ti] == l) {
                    __hip_bfloat16* dst_tap = d_pp_taps + ti * (size_t)B * (size_t)D;
                    MG_CHECK_HIP(hipMemcpyAsync(
                        dst_tap, d_hidden, (size_t)B * (size_t)D * sizeof(__hip_bfloat16),
                        hipMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    if (run_lm_head) {
        launch_mg_nvfp4_lm_head_softcap(
            d_norm, lm_head.fp4, lm_head.sc, lm_head.global_scale,
            cfg.output_multiplier, logit_softcap_,
            d_logits_f32, B, cfg.vocab_size, D, stream);
    }
}

void MuseGlimmerModel::forward_batch_decode_gpu(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, bool do_argmax, int layer_begin, int layer_end, bool run_embed, bool run_lm_head,
    bool record_ngram, int aux_tok_offset, const std::vector<uint16_t>* pp_tap_layers) {
    const int eff_begin = std::max(0, layer_begin);
    const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1)
                                        : std::min(layer_end, cfg.num_hidden_layers - 1);
    const bool full_local = run_embed && run_lm_head &&
                            eff_begin == 0 && eff_end == cfg.num_hidden_layers - 1;
    if (run_embed && h_tokens) {
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            if (sid >= 0 && sid < (int)slot_tok_history.size()) {
                auto& sh = slot_tok_history[(size_t)sid];
                const int p = h_positions[b];
                if (p == 0) {
                    sh.clear();
                    if (sid < (int)slot_tok_history_valid.size()) slot_tok_history_valid[(size_t)sid] = true;
                }
                const bool valid = (sid >= (int)slot_tok_history_valid.size()) || slot_tok_history_valid[(size_t)sid];
                if (valid && (int)sh.size() >= p) {
                    if ((int)sh.size() > p) sh.resize((size_t)p);
                    if ((int)sh.size() < max_seq_len) sh.push_back(h_tokens[b]);
                } else {
                    sh.clear();
                    if (sid < (int)slot_tok_history_valid.size()) slot_tok_history_valid[(size_t)sid] = false;
                }
            }
        }
    }
    if (record_ngram && run_embed && h_tokens) {
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (sid < (int)slot_edit_copy.size()) {
                    slot_edit_copy[(size_t)sid].observe(h_positions[b], h_tokens + b, 1);
                }
                if (spec_ngram) {
                    if (h_positions[b] == 0) {
                        slot_ngram_hist[sid].clear();
                        slot_ngram_gate[sid] = NgramGateState{};
                    }
                    slot_ngram_hist[sid].push_back(h_tokens[b]);
                }
            }
        }
    }
    if (run_embed && h_tokens) {
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    }
    MG_CHECK_HIP(hipMemcpyAsync(d_batch_positions, h_positions, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream));

    if (eff_begin <= eff_end) {
        for (int l = eff_begin; l <= eff_end; ++l) {
            for (int b = 0; b < B; ++b) {
                h_batch_k_ptrs[(size_t)l * (size_t)B + (size_t)b] = slots[h_slots[b]].k_caches[l];
                h_batch_v_ptrs[(size_t)l * (size_t)B + (size_t)b] = slots[h_slots[b]].v_caches[l];
                if (kv_int2 && d_batch_pf_k_ptrs) {
                    const size_t idx = (size_t)l * (size_t)B + (size_t)b;
                    h_batch_pf_mu_ptrs[idx] = slots[h_slots[b]].mu_k_i2[l];
                    h_batch_pf_k_ptrs[idx] = slots[h_slots[b]].k_caches_i2[l];
                    h_batch_pf_v_ptrs[idx] = slots[h_slots[b]].v_caches_i2[l];
                    h_batch_pf_ksc_ptrs[idx] = slots[h_slots[b]].k_scales_i2[l];
                    h_batch_pf_vsc_ptrs[idx] = slots[h_slots[b]].v_scales_i2[l];
                }
                if (kv_dtype == GqaKvDtype::FP8 && d_batch_fp8_slots) {
                    h_batch_fp8_slots[(size_t)l * (size_t)B + (size_t)b] = slots[h_slots[b]].fp8_slots[l];
                } else if (kv_dtype == GqaKvDtype::INT4_BMS && d_batch_sealkv_slots) {
                    h_batch_sealkv_slots[(size_t)l * (size_t)B + (size_t)b] = slots[h_slots[b]].sealkv_slots[l];
                }
            }
        }
        const size_t ptr_off = (size_t)eff_begin * (size_t)B;
        const size_t ptr_cnt = (size_t)(eff_end - eff_begin + 1) * (size_t)B;
        const size_t ptr_bytes = ptr_cnt * sizeof(__hip_bfloat16*);
        MG_CHECK_HIP(hipMemcpyAsync(d_batch_k_ptrs + ptr_off, h_batch_k_ptrs.data() + ptr_off, ptr_bytes, hipMemcpyHostToDevice, stream));
        MG_CHECK_HIP(hipMemcpyAsync(d_batch_v_ptrs + ptr_off, h_batch_v_ptrs.data() + ptr_off, ptr_bytes, hipMemcpyHostToDevice, stream));
        if (kv_int2 && d_batch_pf_k_ptrs) {
            MG_CHECK_HIP(hipMemcpyAsync(d_batch_pf_mu_ptrs + ptr_off, h_batch_pf_mu_ptrs.data() + ptr_off, ptr_cnt * sizeof(uint16_t*), hipMemcpyHostToDevice, stream));
            MG_CHECK_HIP(hipMemcpyAsync(d_batch_pf_k_ptrs + ptr_off, h_batch_pf_k_ptrs.data() + ptr_off, ptr_cnt * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
            MG_CHECK_HIP(hipMemcpyAsync(d_batch_pf_v_ptrs + ptr_off, h_batch_pf_v_ptrs.data() + ptr_off, ptr_cnt * sizeof(uint8_t*), hipMemcpyHostToDevice, stream));
            MG_CHECK_HIP(hipMemcpyAsync(d_batch_pf_ksc_ptrs + ptr_off, h_batch_pf_ksc_ptrs.data() + ptr_off, ptr_cnt * sizeof(uint16_t*), hipMemcpyHostToDevice, stream));
            MG_CHECK_HIP(hipMemcpyAsync(d_batch_pf_vsc_ptrs + ptr_off, h_batch_pf_vsc_ptrs.data() + ptr_off, ptr_cnt * sizeof(uint16_t*), hipMemcpyHostToDevice, stream));
        }
        if (kv_dtype == GqaKvDtype::FP8 && d_batch_fp8_slots) {
            MG_CHECK_HIP(hipMemcpyAsync(d_batch_fp8_slots + ptr_off, h_batch_fp8_slots.data() + ptr_off, ptr_cnt * sizeof(GqaFp8KvSlotRocm), hipMemcpyHostToDevice, stream));
        } else if (kv_dtype == GqaKvDtype::INT4_BMS && d_batch_sealkv_slots) {
            MG_CHECK_HIP(hipMemcpyAsync(d_batch_sealkv_slots + ptr_off, h_batch_sealkv_slots.data() + ptr_off, ptr_cnt * sizeof(GqaSealKvSlotRocm), hipMemcpyHostToDevice, stream));
        }
    }

    int common_prefix_len = 0;
    if (!kv_int2 && kv_dtype == GqaKvDtype::BF16 && B >= 2 && B <= max_slots && !slot_tok_history.empty()) {
        std::vector<const std::vector<int32_t>*> seq_ptrs((size_t)B, nullptr);
        bool ok = true;
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            if (sid < 0 || sid >= (int)slot_tok_history.size()) {
                ok = false;
                break;
            }
            if (sid < (int)slot_tok_history_valid.size() && !slot_tok_history_valid[(size_t)sid]) {
                ok = false;
                break;
            }
            if (sid < (int)slot_has_cached_vision.size() && slot_has_cached_vision[(size_t)sid]) {
                ok = false;
                break;
            }
            if (vis.loaded && sid < (int)vis.slots.size() && !vis.slots[(size_t)sid].spans.empty()) {
                ok = false;
                break;
            }
            seq_ptrs[(size_t)b] = &slot_tok_history[(size_t)sid];
        }
        if (ok) {
            int max_pos = 0;
            for (int b = 0; b < B; ++b) {
                if (h_positions[b] > max_pos) max_pos = h_positions[b];
            }
            const int cand = muse_glimmer_common_prefix_len(seq_ptrs.data(), h_positions, B);
            if (cand >= 512 && cand * 2 >= max_pos) {
                common_prefix_len = cand;
            }
        }
    }

    bool batch_use_pf_bf16 = kv_int2 && d_batch_pf_k_ptrs != nullptr;
    if (batch_use_pf_bf16) {
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            if (sid < 0 || sid >= max_slots ||
                !slots[sid].pf_bf16_prefix_valid ||
                (h_positions[b] + 1) > kMgPinForgeBf16PrefixCap) {
                batch_use_pf_bf16 = false;
                break;
            }
        }
        if (!batch_use_pf_bf16) {
            for (int b = 0; b < B; ++b) {
                const int sid = h_slots[b];
                if (sid >= 0 && sid < max_slots) {
                    refresh_pinforge_mu_k_if_needed(sid, h_positions[b], 1, true);
                    slots[sid].pf_bf16_prefix_valid = false;
                }
            }
        }
    }

    if (full_local && use_hip_graph && !batch_use_pf_bf16 && B >= 2 && B <= max_slots && !profile_stages) {
        if (!kv_int2 && common_prefix_len >= 512) {
            const int prev_plen = batch_cascade_prefix_lens[B];
            const bool reuse_graph = (batch_cascade_graphs[B] != nullptr) &&
                                     (prev_plen >= 512) &&
                                     (prev_plen <= common_prefix_len) &&
                                     ((common_prefix_len - prev_plen) < 512);
            if (batch_cascade_graphs[B] && !reuse_graph) {
                (void)hipGraphExecDestroy(batch_cascade_graphs[B]);
                batch_cascade_graphs[B] = nullptr;
                batch_cascade_prefix_lens[B] = 0;
            }
            if (!batch_cascade_graphs[B]) {
                hipGraph_t graph = nullptr;
                MG_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
                forward_batch_decode_kernels_gpu(B, 0, -1, true, true, 0, nullptr, common_prefix_len);
                launch_mg_argmax_f32(d_logits_f32, B, cfg.vocab_size, d_out_ids, stream);
                MG_CHECK_HIP(hipStreamEndCapture(stream, &graph));
                MG_CHECK_HIP(hipGraphInstantiate(&batch_cascade_graphs[B], graph, nullptr, nullptr, 0));
                MG_CHECK_HIP(hipGraphDestroy(graph));
                batch_cascade_prefix_lens[B] = common_prefix_len;
            }
            MG_CHECK_HIP(hipGraphLaunch(batch_cascade_graphs[B], stream));
            return;
        }
        if (!batch_decode_graphs[B]) {
            hipGraph_t graph = nullptr;
            MG_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            forward_batch_decode_kernels_gpu(B);
            launch_mg_argmax_f32(d_logits_f32, B, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_HIP(hipStreamEndCapture(stream, &graph));
            MG_CHECK_HIP(hipGraphInstantiate(&batch_decode_graphs[B], graph, nullptr, nullptr, 0));
            MG_CHECK_HIP(hipGraphDestroy(graph));
        }
        MG_CHECK_HIP(hipGraphLaunch(batch_decode_graphs[B], stream));
        return;
    }

    forward_batch_decode_kernels_gpu(B, eff_begin, eff_end, run_embed, run_lm_head, aux_tok_offset, pp_tap_layers, common_prefix_len, batch_use_pf_bf16);
    if (run_lm_head && do_argmax) {
        launch_mg_argmax_f32(d_logits_f32, B, cfg.vocab_size, d_out_ids, stream);
    }
}

void MuseGlimmerModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1 || kvqsa_loaded_ || bsa_loaded_) {
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
        }
        return;
    }
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over && (B > max_slots || B > kPpMaxBatchSize)) {
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
        }
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardBatchDecodeGreedy;
        cmd.T = B;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)B * sizeof(int32_t));
        tp_comm.ctrl.broadcast_bytes(h_slots, (size_t)B * sizeof(int32_t));
        tp_comm.ctrl.broadcast_bytes(h_positions, (size_t)B * sizeof(int32_t));
    }
    forward_batch_decode_greedy_impl(h_tokens, h_slots, h_positions, B, h_out_tokens);
}

void MuseGlimmerModel::forward_batch_decode_greedy_impl(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && is_failed_over) {
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            if (sid >= 0 && sid < (int)pp_slot_needs_replay.size() && pp_slot_needs_replay[sid]) {
                pp_slot_needs_replay[sid] = false;
                if (h_positions[b] > 0 && !pp_slot_history[sid].empty()) {
                    if ((int)pp_slot_history[sid].size() > h_positions[b]) {
                        pp_slot_history[sid].resize((size_t)h_positions[b]);
                    }
                    pp_local_failover_replay(nullptr, 0, h_positions[b], sid, false);
                }
            }
        }
    }
    if (is_pp_head && !is_failed_over) {
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        is_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        if (is_failed_over) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    if (is_pp_head && !is_failed_over) {
        for (int b = 0; b < B; ++b) {
            pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
        const int req_mb = pp_wan_cfg.effective_microbatches(B, true, is_failed_over);
        const auto mb_plan = plan_pp_microbatches(B, req_mb, tp_size == 1);
        uint8_t pp_status = 0u;
        int32_t rebal_rng[2] = {0, -1};
        if (mb_plan.num_microbatches == 2 && tp_rank == 0) {
            std::vector<uint16_t> mb_act[2];
            uint64_t mb_seq[2] = {0, 0};
            bool ok = pp_comm && execute_pp_microbatch_pipeline(
                mb_plan,
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    forward_batch_decode_gpu(
                        h_tokens + sl.offset, h_slots + sl.offset, h_positions + sl.offset,
                        sl.count, false, pp_layer_start, pp_layer_end, true, false, true, sl.offset);
                    const size_t elems = (size_t)sl.count * (size_t)cfg.hidden_size;
                    mb_act[mb_idx].resize(elems);
                    MG_CHECK_HIP(hipMemcpyAsync(mb_act[mb_idx].data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    return true;
                },
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    mb_seq[mb_idx] = ++pp_req_seq;
                    return pp_comm->send_batch_activations(
                        mb_seq[mb_idx], sl.count, h_slots + sl.offset, h_positions + sl.offset,
                        0u, mb_act[mb_idx].data(), nullptr, tap_req);
                },
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    PpBatchTokenReturnHeader th{};
                    std::vector<int32_t> toks;
                    PpTapBundle remote_taps{};
                    if (!pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) ||
                        th.req_seq != mb_seq[mb_idx] || th.batch_size != sl.count ||
                        (int)toks.size() != sl.count) {
                        return false;
                    }
                    if (tap_req) scatter_remote_taps(remote_taps, sl.offset);
                    if (h_out_tokens) {
                        std::memcpy(h_out_tokens + sl.offset, toks.data(), (size_t)sl.count * sizeof(int32_t));
                    }
                    return true;
                },
                &pp_wan_telemetry);
            if (!ok) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (pp_comm && pp_comm->rebalance_surviving_stages(
                        cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                        rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                    pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                } else {
                    pp_status = pp_cfg.local_fallback ? 1u : 2u;
                }
            }
        } else {
            forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false, pp_layer_start, pp_layer_end, true, false);
            if (tp_rank == 0) {
                const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                PpBatchTokenReturnHeader th{};
                std::vector<int32_t> toks;
                PpTapBundle remote_taps{};
                bool ok = pp_comm &&
                          pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, 0u, pp_act_buf.data(), nullptr, tap_req) &&
                          pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) &&
                          th.batch_size == B && (int)toks.size() == B;
                if (ok) {
                    if (tap_req) scatter_remote_taps(remote_taps, 0);
                    if (h_out_tokens) std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
                } else {
                    PpDownstreamFailedHeader df{};
                    const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                    const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                    const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                    if (pp_comm && pp_comm->rebalance_surviving_stages(
                            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                            rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                        pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                    } else {
                        pp_status = pp_cfg.local_fallback ? 1u : 2u;
                    }
                }
                if (tp_size > 1) {
                    tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                    if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
                }
            } else {
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
            }
        }
        if (pp_status == 0u) return;
        if (pp_status == 3u) {
            pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
            for (int b = 0; b < B; ++b) {
                const int32_t t = pp_replay_slot_pipeline_greedy(h_slots[b]);
                if (h_out_tokens) h_out_tokens[b] = t;
            }
            return;
        }
        if (pp_status == 1u) {
            if (tp_rank == 0) {
                fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
                if (pp_comm) pp_comm->mark_failed_over();
            } else {
                tp_failed_over_ = true;
            }
            std::vector<bool> in_batch(pp_slot_history.size(), false);
            bool all_pos_zero = (mb_plan.num_microbatches == 1) && (pp_layer_end + 1 < cfg.num_hidden_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                pp_slot_needs_replay[s] = (!in_batch[s] && !pp_slot_history[s].empty());
            }
            if (all_pos_zero) {
                forward_batch_decode_gpu(nullptr, h_slots, h_positions, B, true,
                                         pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                if (h_out_tokens) {
                    MG_CHECK_HIP(hipMemcpyAsync(h_out_tokens, d_out_ids, (size_t)B * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                }
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_local_failover_replay(h_tokens + b, 1, h_positions[b], h_slots[b], false, true);
                launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                if (h_out_tokens) {
                    MG_CHECK_HIP(hipMemcpyAsync(h_out_tokens + b, d_out_ids, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                }
            }
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            return;
        }
        throw std::runtime_error("PP downstream batched activation handoff failed");
    }
    forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, true);
    if (h_out_tokens) {
        MG_CHECK_HIP(hipMemcpyAsync(h_out_tokens, d_out_ids, (size_t)B * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
    }
    MG_CHECK_HIP(hipStreamSynchronize(stream));
}

void MuseGlimmerModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    if (B == 1) {
        forward_logits(h_tokens, 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    if (kvqsa_loaded_ || bsa_loaded_) {
        const size_t V = (size_t)cfg.vocab_size;
        h_logits_flat.resize((size_t)B * V);
        std::vector<float> single_logits;
        for (int b = 0; b < B; ++b) {
            forward_logits(&h_tokens[b], 1, h_positions[b], single_logits, h_slots[b]);
            std::memcpy(h_logits_flat.data() + (size_t)b * V, single_logits.data(), V * sizeof(float));
        }
        return;
    }
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over && (B > max_slots || B > kPpMaxBatchSize)) {
        h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
        std::vector<float> row;
        for (int b = 0; b < B; ++b) {
            forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
            std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                        row.data(), (size_t)cfg.vocab_size * sizeof(float));
        }
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardBatchDecodeLogits;
        cmd.T = B;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)B * sizeof(int32_t));
        tp_comm.ctrl.broadcast_bytes(h_slots, (size_t)B * sizeof(int32_t));
        tp_comm.ctrl.broadcast_bytes(h_positions, (size_t)B * sizeof(int32_t));
    }
    forward_batch_decode_logits_impl(h_tokens, h_slots, h_positions, B, h_logits_flat);
}

void MuseGlimmerModel::forward_batch_decode_logits_impl(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && is_failed_over) {
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            if (sid >= 0 && sid < (int)pp_slot_needs_replay.size() && pp_slot_needs_replay[sid]) {
                pp_slot_needs_replay[sid] = false;
                if (h_positions[b] > 0 && !pp_slot_history[sid].empty()) {
                    if ((int)pp_slot_history[sid].size() > h_positions[b]) {
                        pp_slot_history[sid].resize((size_t)h_positions[b]);
                    }
                    pp_local_failover_replay(nullptr, 0, h_positions[b], sid, false);
                }
            }
        }
    }
    if (is_pp_head && !is_failed_over) {
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        is_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        if (is_failed_over) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    if (is_pp_head && !is_failed_over) {
        for (int b = 0; b < B; ++b) {
            pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
        }
        const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
        const int req_mb = pp_wan_cfg.effective_microbatches(B, true, is_failed_over);
        const auto mb_plan = plan_pp_microbatches(B, req_mb, tp_size == 1);
        uint8_t pp_status = 0u;
        int32_t rebal_rng[2] = {0, -1};
        if (mb_plan.num_microbatches == 2 && tp_rank == 0) {
            h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            std::vector<uint16_t> mb_act[2];
            uint64_t mb_seq[2] = {0, 0};
            bool ok = pp_comm && execute_pp_microbatch_pipeline(
                mb_plan,
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    forward_batch_decode_gpu(
                        h_tokens + sl.offset, h_slots + sl.offset, h_positions + sl.offset,
                        sl.count, false, pp_layer_start, pp_layer_end, true, false, true, sl.offset);
                    const size_t elems = (size_t)sl.count * (size_t)cfg.hidden_size;
                    mb_act[mb_idx].resize(elems);
                    MG_CHECK_HIP(hipMemcpyAsync(mb_act[mb_idx].data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    return true;
                },
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    mb_seq[mb_idx] = ++pp_req_seq;
                    return pp_comm->send_batch_activations(
                        mb_seq[mb_idx], sl.count, h_slots + sl.offset, h_positions + sl.offset,
                        kPpActFlagWantLogits, mb_act[mb_idx].data(), nullptr, tap_req);
                },
                [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                    PpBatchLogitsReturnHeader lh{};
                    std::vector<float> slice_logits;
                    PpTapBundle remote_taps{};
                    if (!pp_comm->recv_batch_logits_return(lh, slice_logits, tap_req ? &remote_taps : nullptr) ||
                        lh.req_seq != mb_seq[mb_idx] || lh.batch_size != sl.count ||
                        lh.vocab_size != (uint32_t)cfg.vocab_size ||
                        slice_logits.size() != (size_t)sl.count * (size_t)cfg.vocab_size) {
                        return false;
                    }
                    if (tap_req) scatter_remote_taps(remote_taps, sl.offset);
                    std::memcpy(h_logits_flat.data() + (size_t)sl.offset * (size_t)cfg.vocab_size,
                                slice_logits.data(), slice_logits.size() * sizeof(float));
                    return true;
                },
                &pp_wan_telemetry);
            if (!ok) {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (pp_comm && pp_comm->rebalance_surviving_stages(
                        cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                        rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                    pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                } else {
                    pp_status = pp_cfg.local_fallback ? 1u : 2u;
                }
            }
        } else {
            forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false, pp_layer_start, pp_layer_end, true, false);
            if (tp_rank == 0) {
                const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                PpBatchLogitsReturnHeader lh{};
                PpTapBundle remote_taps{};
                bool ok = pp_comm &&
                          pp_comm->send_batch_activations(++pp_req_seq, B, h_slots, h_positions, kPpActFlagWantLogits, pp_act_buf.data(), nullptr, tap_req) &&
                          pp_comm->recv_batch_logits_return(lh, h_logits_flat, tap_req ? &remote_taps : nullptr) &&
                          lh.batch_size == B && lh.vocab_size == (uint32_t)cfg.vocab_size &&
                          h_logits_flat.size() == (size_t)B * (size_t)cfg.vocab_size;
                if (ok && tap_req) {
                    scatter_remote_taps(remote_taps, 0);
                }
                if (!ok) {
                    PpDownstreamFailedHeader df{};
                    const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                    const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                    const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                    if (pp_comm && pp_comm->rebalance_surviving_stages(
                            cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                            rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                        pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                    } else {
                        pp_status = pp_cfg.local_fallback ? 1u : 2u;
                    }
                }
                if (tp_size > 1) {
                    tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                    if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
                }
            } else {
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
            }
        }
        if (pp_status == 0u) return;
        if (pp_status == 3u) {
            pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
            if (tp_rank == 0) h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            std::vector<float> row;
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_pipeline_logits(h_slots[b], row);
                if (tp_rank == 0) {
                    std::memcpy(h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                                row.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
            }
            return;
        }
        if (pp_status == 1u) {
            if (tp_rank == 0) {
                fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
                if (pp_comm) pp_comm->mark_failed_over();
            } else {
                tp_failed_over_ = true;
            }
            std::vector<bool> in_batch(pp_slot_history.size(), false);
            bool all_pos_zero = (mb_plan.num_microbatches == 1) && (pp_layer_end + 1 < cfg.num_hidden_layers);
            for (int b = 0; b < B; ++b) {
                if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[h_slots[b]] = true;
                if (h_positions[b] != 0) all_pos_zero = false;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                pp_slot_needs_replay[s] = (!in_batch[s] && !pp_slot_history[s].empty());
            }
            if (tp_rank == 0) h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
            if (all_pos_zero) {
                forward_batch_decode_gpu(nullptr, h_slots, h_positions, B, false,
                                         pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
                if (tp_rank == 0) {
                    MG_CHECK_HIP(hipMemcpyAsync(
                        h_logits_flat.data(), d_logits_f32, h_logits_flat.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                }
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_local_failover_replay(h_tokens + b, 1, h_positions[b], h_slots[b], false, true);
                if (tp_rank == 0) {
                    MG_CHECK_HIP(hipMemcpyAsync(
                        h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                        d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream));
                }
            }
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            return;
        }
        throw std::runtime_error("PP downstream batched logits handoff failed");
    }
    forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false);
    if (tp_rank == 0) {
        h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
        MG_CHECK_HIP(hipMemcpyAsync(
            h_logits_flat.data(), d_logits_f32, h_logits_flat.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    }
    MG_CHECK_HIP(hipStreamSynchronize(stream));
}

void MuseGlimmerModel::commit_dspark_context(int accepted_len, int start_pos, int slot_id, int aux_tok_offset) {
    if (slot_id >= 0 && slot_id < (int)slot_edit_copy.size() && accepted_len >= 0) {
        slot_edit_copy[(size_t)slot_id].on_commit(start_pos, accepted_len);
    }
    if (!df2.loaded || !d_aux_taps || accepted_len <= 0) return;
    if (slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
        int& pre = df2_precommitted_len[slot_id];
        if (pre > 0 && aux_tok_offset == 0 && accepted_len > pre) {
            start_pos += pre;
            accepted_len -= pre;
            pre = 0;
        }
    }
    if (accepted_len <= 0) return;
    const __hip_bfloat16* base = d_aux_taps + (size_t)aux_tok_offset * (size_t)cfg.hidden_size;
    df2.store_context_kv(base, aux_taps_stride, accepted_len, start_pos, slot_id);
}

bool MuseGlimmerModel::spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset) {
    if (slot_id < 0 || slot_id >= max_slots) return false;
    if (slot_id < (int)slot_edit_copy.size()) {
        slot_edit_copy[(size_t)slot_id].seed(toks, n);
    }
    if (df2.loaded) return false;
    auto& h = slot_ngram_hist[slot_id];
    if (reset) {
        h.clear();
        slot_ngram_gate[slot_id] = NgramGateState{};
    }
    if (toks && n > 0) {
        h.insert(h.end(), toks, toks + n);
    }
    return !df2.loaded && spec_ngram && draft_k > 0;
}

int MuseGlimmerModel::try_draft_edit_copy(
    int32_t anchor_tok, int anchor_pos, int max_k, int32_t* h_out_drafts, int slot_id) {
    if (!h_out_drafts || max_k <= 0 || slot_id < 0 || slot_id >= (int)slot_edit_copy.size()) return 0;
    const int lim = muse_glimmer_rocm_edit_copy_max_k(max_batch_rows_, max_seq_len, anchor_pos, max_k + 1);
    const int eff_k = std::min(max_k, lim);
    if (eff_k <= 0) return 0;
    return slot_edit_copy[(size_t)slot_id].try_draft(anchor_tok, anchor_pos, eff_k, h_out_drafts, 6, false);
}

int MuseGlimmerModel::try_draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    if (pp_cfg.enabled() && pp_cfg.role == PpRole::Head && tp_size == 1 &&
        pp_comm && !pp_comm->is_failed_over() && pp_wan_cfg.effective_spec_batch(true, true)) {
        num_draft = pp_spec_gate.effective_draft_k(slot_id, num_draft);
        if (num_draft <= 0) return 0;
    }
    if (df2.loaded) {
        return df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, nullptr, nullptr);
    }
    if (!spec_ngram || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    if (slot_id < (int)slot_edit_copy.size()) {
        const int lim = muse_glimmer_rocm_edit_copy_max_k(max_batch_rows_, max_seq_len, anchor_pos, num_draft + 1);
        const int eff_k = std::min(num_draft, lim);
        if (eff_k > 0) {
            return slot_edit_copy[(size_t)slot_id].try_draft(anchor_tok, anchor_pos, eff_k, h_out_drafts, 5, false);
        }
        return 0;
    }
    const int capped = std::min(num_draft, 7);
    auto& ng = slot_ngram_gate[slot_id];
    const int budget = std::min(ngram_gate_budget(ng, anchor_tok, capped, -1, -1), 7);
    if (budget <= 0) return 0;
    const auto& hist = slot_ngram_hist[slot_id];
    const int avail = ngram_lookup(hist, anchor_tok, budget, capped, h_out_drafts);
    ng.last_drafted = avail;
    return avail;
}

void MuseGlimmerModel::forward_verify_greedy(
    const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id, int aux_tok_offset) {
    if (L <= 0 || !h_tokens || !h_out_tokens) return;
    if (slot_id >= 0 && slot_id < (int)slot_edit_copy.size()) {
        slot_edit_copy[(size_t)slot_id].observe(start_pos, h_tokens, L);
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        slot_ngram_pre_verify_len[slot_id] = slot_ngram_hist[slot_id].size();
        slot_ngram_hist[slot_id].insert(slot_ngram_hist[slot_id].end(), h_tokens, h_tokens + L);
    }
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    if (is_pp_head) {
        pp_replay_slot_if_needed(slot_id, start_pos);
    }
    const bool is_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over && tp_size == 1) {
        const int draft_k_in = L - 1;
        const bool use_spec_batch =
            pp_wan_cfg.effective_spec_batch(true, true) && L <= max_batch_rows_ && L <= kPpMaxBatchSize;
        if (!use_spec_batch) {
            const size_t saved_ng = (spec_ngram && slot_id >= 0 && slot_id < max_slots)
                ? slot_ngram_hist[slot_id].size() : 0u;
            const size_t n_taps = (df2.loaded && d_aux_taps) ? df2.target_layer_ids.size() : 0u;
            const size_t D = (size_t)cfg.hidden_size;
            std::vector<uint16_t> seq_taps(n_taps * (size_t)L * D);
            for (int t = 0; t < L; ++t) {
                h_out_tokens[t] = forward_and_greedy(h_tokens + t, 1, start_pos + t, slot_id);
                if (n_taps > 0u) {
                    for (size_t ti = 0; ti < n_taps; ++ti) {
                        MG_CHECK_HIP(hipMemcpyAsync(
                            seq_taps.data() + (ti * (size_t)L + (size_t)t) * D,
                            d_aux_taps + ti * (size_t)aux_taps_stride * D,
                            D * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                    }
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                }
            }
            if (n_taps > 0u) {
                const size_t dst_off = (size_t)std::max(0, aux_tok_offset);
                for (size_t ti = 0; ti < n_taps; ++ti) {
                    MG_CHECK_HIP(hipMemcpyAsync(
                        d_aux_taps + (ti * (size_t)aux_taps_stride + dst_off) * D,
                        seq_taps.data() + ti * (size_t)L * D,
                        (size_t)L * D * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
                }
                MG_CHECK_HIP(hipStreamSynchronize(stream));
            }
            if (spec_ngram && slot_id >= 0 && slot_id < max_slots && slot_ngram_hist[slot_id].size() > saved_ng) {
                slot_ngram_hist[slot_id].resize(saved_ng);
            }
            const auto outcome = verify_pp_spec_greedy(start_pos, h_tokens + 1, draft_k_in, h_out_tokens);
            if (outcome.needs_rollback) {
                pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
            }
            return;
        }
        const auto pack = pack_pp_spec_batch(slot_id, start_pos, h_tokens[0], h_tokens + 1, draft_k_in);
        pp_record_slot_tokens(slot_id, start_pos, pack.tokens.data(), L);
        MG_CHECK_HIP(hipMemcpyAsync(d_tokens, pack.tokens.data(), (size_t)L * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        forward_tokens_gpu(L, start_pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false, aux_tok_offset);
        const size_t elems = (size_t)L * (size_t)cfg.hidden_size;
        if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
        MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
        MG_CHECK_HIP(hipStreamSynchronize(stream));
        const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
        PpBatchTokenReturnHeader th{};
        std::vector<int32_t> toks;
        PpTapBundle remote_taps{};
        const uint64_t seq = ++pp_req_seq;
        const bool ok =
            pp_comm->send_batch_activations(seq, L, pack.slot_ids.data(), pack.positions.data(), 0u, pp_act_buf.data(), nullptr, tap_req) &&
            pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) &&
            th.req_seq == seq && th.batch_size == L && (int)toks.size() == L;
        if (ok) {
            if (tap_req) scatter_remote_taps(remote_taps, aux_tok_offset);
            std::memcpy(h_out_tokens, toks.data(), (size_t)L * sizeof(int32_t));
            const auto outcome = verify_pp_spec_greedy(start_pos, h_tokens + 1, draft_k_in, h_out_tokens);
            pp_wan_telemetry.record_spec_round(draft_k_in, outcome.accepted, outcome.needs_rollback);
            pp_spec_gate.record_round(slot_id, draft_k_in, outcome.accepted);
            if (outcome.needs_rollback) {
                pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
            }
            return;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        int32_t rebal_rng[2] = {0, -1};
        if (pp_comm->rebalance_surviving_stages(
                cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                rebal_rng[0], rebal_rng[1], truncate_beyond)) {
            pp_rollback_slot_state(slot_id, start_pos);
            if (!pp_comm->is_failed_over()) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
                pp_replay_slot_if_needed(slot_id, start_pos);
                const size_t saved_ng = (spec_ngram && slot_id >= 0 && slot_id < max_slots)
                    ? slot_ngram_hist[slot_id].size() : 0u;
                for (int t = 0; t < L; ++t) {
                    h_out_tokens[t] = forward_and_greedy(h_tokens + t, 1, start_pos + t, slot_id);
                }
                if (spec_ngram && slot_id >= 0 && slot_id < max_slots && slot_ngram_hist[slot_id].size() > saved_ng) {
                    slot_ngram_hist[slot_id].resize(saved_ng);
                }
                const auto outcome = verify_pp_spec_greedy(start_pos, h_tokens + 1, draft_k_in, h_out_tokens);
                if (outcome.needs_rollback) {
                    pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                    (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
                }
                return;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
            }
            pp_slot_needs_replay[slot_id] = (start_pos > 0);
            pp_replay_slot_if_needed(slot_id, start_pos);
        } else if (pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
            }
            pp_rollback_slot_state(slot_id, start_pos);
            pp_slot_needs_replay[slot_id] = (start_pos > 0);
            pp_replay_slot_if_needed(slot_id, start_pos);
        } else {
            throw std::runtime_error("PP downstream speculative greedy verify handoff failed");
        }
    }
    MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, (size_t)L * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    const bool allow_verify_graph =
        !kv_int2 || slot_id < 0 || slot_id >= max_slots ||
        !slots[slot_id].pf_bf16_prefix_valid ||
        (start_pos + L) > kMgPinForgeBf16PrefixCap;
    if (aux_tok_offset == 0 && allow_verify_graph && muse_glimmer_rocm_verify_graph_eligible(use_hip_graph, profile_stages, L, slot_id, max_slots)) {
        if (kv_int2) {
            refresh_pinforge_mu_k_if_needed(slot_id, start_pos, L);
            slots[slot_id].pf_bf16_prefix_valid = false;
        }
        MG_CHECK_HIP(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!verify_graphs[slot_id][L]) {
            hipGraph_t graph = nullptr;
            MG_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            forward_tokens_gpu(L, start_pos, slot_id, true, true);
            launch_mg_argmax_f32(d_logits_f32, L, cfg.vocab_size, d_out_ids, stream);
            MG_CHECK_HIP(hipStreamEndCapture(stream, &graph));
            MG_CHECK_HIP(hipGraphInstantiate(&verify_graphs[slot_id][L], graph, nullptr, nullptr, 0));
            MG_CHECK_HIP(hipGraphDestroy(graph));
        }
        MG_CHECK_HIP(hipGraphLaunch(verify_graphs[slot_id][L], stream));
    } else {
        forward_tokens_gpu(L, start_pos, slot_id, false, true, 0, -1, true, true, aux_tok_offset);
        launch_mg_argmax_f32(d_logits_f32, L, cfg.vocab_size, d_out_ids, stream);
    }
    MG_CHECK_HIP(hipMemcpyAsync(h_out_tokens, d_out_ids, (size_t)L * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
    MG_CHECK_HIP(hipStreamSynchronize(stream));
}

void MuseGlimmerModel::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    if (B <= 0 || L <= 0 || !h_tokens || !h_out_tokens) return;
    if (kvqsa_loaded_ || bsa_loaded_) {
        for (int b = 0; b < B; ++b) {
            forward_verify_greedy(
                h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                h_out_tokens + (size_t)b * (size_t)L, h_slots[b]);
        }
        return;
    }
    const int total = B * L;
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    if (is_pp_head) {
        const bool was_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        if (!was_failed_over && now_failed_over) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    const bool is_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over && tp_size == 1) {
        const bool use_spec_batch =
            pp_wan_cfg.effective_spec_batch(true, true) && total <= max_batch_rows_ && total <= kPpMaxBatchSize;
        if (!use_spec_batch) {
            for (int b = 0; b < B; ++b) {
                forward_verify_greedy(h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                                      h_out_tokens + (size_t)b * (size_t)L, h_slots[b], b * L);
            }
            return;
        }
        const auto pack = pack_pp_spec_multi_slot_batch(h_tokens, h_slots, h_positions, B, L);
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
            if (sid >= 0 && sid < (int)slot_edit_copy.size()) {
                slot_edit_copy[(size_t)sid].observe(h_positions[b], seq_toks, L);
            }
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                slot_ngram_pre_verify_len[sid] = slot_ngram_hist[sid].size();
                slot_ngram_hist[sid].insert(slot_ngram_hist[sid].end(), seq_toks, seq_toks + L);
            }
            pp_record_slot_tokens(sid, h_positions[b], seq_toks, L);
        }
        forward_batch_decode_gpu(pack.tokens.data(), pack.slot_ids.data(), pack.positions.data(),
                                 total, false, pp_layer_start, pp_layer_end, true, false, false);
        const size_t elems = (size_t)total * (size_t)cfg.hidden_size;
        if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
        MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
        MG_CHECK_HIP(hipStreamSynchronize(stream));
        const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
        PpBatchTokenReturnHeader th{};
        std::vector<int32_t> toks;
        PpTapBundle remote_taps{};
        const uint64_t seq = ++pp_req_seq;
        const bool ok =
            pp_comm->send_batch_activations(seq, total, pack.slot_ids.data(), pack.positions.data(), 0u, pp_act_buf.data(), nullptr, tap_req) &&
            pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) &&
            th.req_seq == seq && th.batch_size == total && (int)toks.size() == total;
        if (ok) {
            if (tap_req) scatter_remote_taps(remote_taps, 0);
            std::memcpy(h_out_tokens, toks.data(), (size_t)total * sizeof(int32_t));
            for (int b = 0; b < B; ++b) {
                const auto outcome = verify_pp_spec_greedy(
                    h_positions[b], h_tokens + (size_t)b * (size_t)L + 1, L - 1,
                    h_out_tokens + (size_t)b * (size_t)L);
                pp_wan_telemetry.record_spec_round(L - 1, outcome.accepted, outcome.needs_rollback);
                pp_spec_gate.record_round(h_slots[b], L - 1, outcome.accepted);
                if (outcome.needs_rollback) {
                    pp_rollback_slot_state(h_slots[b], outcome.rollback_pos);
                    (void)pp_comm->send_rollback_slot(h_slots[b], outcome.rollback_pos, ++pp_req_seq);
                }
            }
            return;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        int32_t rebal_rng[2] = {0, -1};
        if (pp_comm->rebalance_surviving_stages(
                cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                rebal_rng[0], rebal_rng[1], truncate_beyond)) {
            if (!pp_comm->is_failed_over()) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
            } else {
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (!pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
            }
            for (int b = 0; b < B; ++b) {
                pp_rollback_slot_state(h_slots[b], h_positions[b]);
                if (spec_ngram && h_slots[b] >= 0 && h_slots[b] < max_slots) {
                    slot_ngram_hist[h_slots[b]].resize(slot_ngram_pre_verify_len[h_slots[b]]);
                }
            }
            for (int b = 0; b < B; ++b) {
                forward_verify_greedy(h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                                      h_out_tokens + (size_t)b * (size_t)L, h_slots[b], b * L);
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (!pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
            }
            for (int b = 0; b < B; ++b) {
                pp_rollback_slot_state(h_slots[b], h_positions[b]);
                if (spec_ngram && h_slots[b] >= 0 && h_slots[b] < max_slots) {
                    slot_ngram_hist[h_slots[b]].resize(slot_ngram_pre_verify_len[h_slots[b]]);
                }
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        } else {
            throw std::runtime_error("PP downstream batched speculative greedy verify handoff failed");
        }
    }
    for (int b = 0; b < B; ++b) {
        forward_verify_greedy(h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                              h_out_tokens + (size_t)b * (size_t)L, h_slots[b], b * L);
    }
}

void MuseGlimmerModel::rollback_conv_states(int accepted_len, int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (tp_size > 1 && tp_rank == 0 && kvqsa_loaded_) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::RollbackConv;
        cmd.T = accepted_len;
        cmd.slot_id = slot_id;
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
    }
    const bool snap_ok =
        kvqsa_loaded_ &&
        slot_id < (int)kvqsa_snap_valid_.size() &&
        kvqsa_snap_valid_[(size_t)slot_id];
    if (slot_id < (int)kvqsa_snap_valid_.size()) {
        kvqsa_snap_valid_[(size_t)slot_id] = false;
    }
    if (snap_ok && accepted_len > 0 && accepted_len <= 16) {
        const size_t tb = (size_t)kvqsa_cfg.effective_ratio() * (size_t)kvqsa_cfg.idx_dim * sizeof(__hip_bfloat16);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (!layers[l].has_kvqsa || l >= (int)slots[slot_id].kvqsa_k_tails.size()) continue;
            if (!slots[slot_id].kvqsa_k_tails[l] || !slots[slot_id].kvqsa_tail_snaps[l]) continue;
            const __hip_bfloat16* src =
                slots[slot_id].kvqsa_tail_snaps[l] + (size_t)(accepted_len - 1) * (tb / sizeof(__hip_bfloat16));
            MG_CHECK_HIP(hipMemcpyAsync(
                slots[slot_id].kvqsa_k_tails[l], src, tb, hipMemcpyDeviceToDevice, stream));
        }
    }
    if (!spec_ngram) return;
    const int committed = std::max(0, accepted_len);
    const size_t keep = slot_ngram_pre_verify_len[slot_id] + (size_t)committed;
    if (slot_ngram_hist[slot_id].size() > keep) {
        slot_ngram_hist[slot_id].resize(keep);
    }
    auto& ng = slot_ngram_gate[slot_id];
    if (ng.last_drafted > 0) {
        ngram_gate_record_commit(ng, committed);
    }
}

SpecVerifyResult MuseGlimmerModel::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id,
    int aux_tok_offset) {
    SpecVerifyResult res{};
    if (L <= 0 || !h_tokens) return res;
    if (slot_id >= 0 && slot_id < (int)slot_edit_copy.size()) {
        slot_edit_copy[(size_t)slot_id].observe(start_pos, h_tokens, L);
    }
    if (spec_ngram && slot_id >= 0 && slot_id < max_slots) {
        slot_ngram_pre_verify_len[slot_id] = slot_ngram_hist[slot_id].size();
        slot_ngram_hist[slot_id].insert(slot_ngram_hist[slot_id].end(), h_tokens, h_tokens + L);
    }
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    if (is_pp_head) {
        pp_replay_slot_if_needed(slot_id, start_pos);
    }
    const bool is_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over && tp_size == 1) {
        const int draft_k_in = L - 1;
        const bool use_spec_batch =
            pp_wan_cfg.effective_spec_batch(true, true) && L <= max_batch_rows_ && L <= kPpMaxBatchSize;
        std::vector<float> pp_logits;
        bool ok = false;
        const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
        if (use_spec_batch) {
            const auto pack = pack_pp_spec_batch(slot_id, start_pos, h_tokens[0], h_tokens + 1, draft_k_in);
            pp_record_slot_tokens(slot_id, start_pos, pack.tokens.data(), L);
            MG_CHECK_HIP(hipMemcpyAsync(d_tokens, pack.tokens.data(), (size_t)L * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            forward_tokens_gpu(L, start_pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false, aux_tok_offset);
            const size_t elems = (size_t)L * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            PpBatchLogitsReturnHeader lh{};
            PpTapBundle remote_taps{};
            const uint64_t seq = ++pp_req_seq;
            ok = pp_comm->send_batch_activations(
                     seq, L, pack.slot_ids.data(), pack.positions.data(), kPpActFlagWantLogits, pp_act_buf.data(), nullptr, tap_req) &&
                 pp_comm->recv_batch_logits_return(lh, pp_logits, tap_req ? &remote_taps : nullptr) &&
                 lh.req_seq == seq && lh.batch_size == L && lh.vocab_size == (uint32_t)cfg.vocab_size &&
                 pp_logits.size() == (size_t)L * (size_t)cfg.vocab_size;
            if (ok && tap_req) scatter_remote_taps(remote_taps, aux_tok_offset);
        } else {
            const size_t saved_ng = (spec_ngram && slot_id >= 0 && slot_id < max_slots)
                ? slot_ngram_hist[slot_id].size() : 0u;
            const size_t n_taps = (df2.loaded && d_aux_taps) ? df2.target_layer_ids.size() : 0u;
            const size_t D = (size_t)cfg.hidden_size;
            std::vector<uint16_t> seq_taps(n_taps * (size_t)L * D);
            pp_logits.resize((size_t)L * (size_t)cfg.vocab_size);
            std::vector<float> row;
            for (int t = 0; t < L; ++t) {
                forward_logits(h_tokens + t, 1, start_pos + t, row, slot_id);
                std::memcpy(pp_logits.data() + (size_t)t * (size_t)cfg.vocab_size,
                            row.data(), (size_t)cfg.vocab_size * sizeof(float));
                if (n_taps > 0u) {
                    for (size_t ti = 0; ti < n_taps; ++ti) {
                        MG_CHECK_HIP(hipMemcpyAsync(
                            seq_taps.data() + (ti * (size_t)L + (size_t)t) * D,
                            d_aux_taps + ti * (size_t)aux_taps_stride * D,
                            D * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                    }
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                }
            }
            if (n_taps > 0u) {
                const size_t dst_off = (size_t)std::max(0, aux_tok_offset);
                for (size_t ti = 0; ti < n_taps; ++ti) {
                    MG_CHECK_HIP(hipMemcpyAsync(
                        d_aux_taps + (ti * (size_t)aux_taps_stride + dst_off) * D,
                        seq_taps.data() + ti * (size_t)L * D,
                        (size_t)L * D * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
                }
                MG_CHECK_HIP(hipStreamSynchronize(stream));
            }
            if (spec_ngram && slot_id >= 0 && slot_id < max_slots && slot_ngram_hist[slot_id].size() > saved_ng) {
                slot_ngram_hist[slot_id].resize(saved_ng);
            }
            ok = true;
        }
        if (ok) {
            const auto outcome = verify_pp_spec_sampled(
                start_pos, h_tokens + 1, draft_k_in, pp_logits.data(), cfg.vocab_size,
                temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
            if (use_spec_batch) {
                pp_wan_telemetry.record_spec_round(draft_k_in, outcome.accepted, outcome.needs_rollback);
                pp_spec_gate.record_round(slot_id, draft_k_in, outcome.accepted);
            }
            if (outcome.needs_rollback) {
                pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
            }
            res.accepted = outcome.accepted;
            res.next_token = outcome.next_token;
            return res;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        int32_t rebal_rng[2] = {0, -1};
        if (pp_comm->rebalance_surviving_stages(
                cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                rebal_rng[0], rebal_rng[1], truncate_beyond)) {
            pp_rollback_slot_state(slot_id, start_pos);
            if (!pp_comm->is_failed_over()) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
                pp_replay_slot_if_needed(slot_id, start_pos);
                const size_t saved_ng = (spec_ngram && slot_id >= 0 && slot_id < max_slots)
                    ? slot_ngram_hist[slot_id].size() : 0u;
                pp_logits.resize((size_t)L * (size_t)cfg.vocab_size);
                std::vector<float> row;
                for (int t = 0; t < L; ++t) {
                    forward_logits(h_tokens + t, 1, start_pos + t, row, slot_id);
                    std::memcpy(pp_logits.data() + (size_t)t * (size_t)cfg.vocab_size,
                                row.data(), (size_t)cfg.vocab_size * sizeof(float));
                }
                if (spec_ngram && slot_id >= 0 && slot_id < max_slots && slot_ngram_hist[slot_id].size() > saved_ng) {
                    slot_ngram_hist[slot_id].resize(saved_ng);
                }
                const auto outcome = verify_pp_spec_sampled(
                    start_pos, h_tokens + 1, draft_k_in, pp_logits.data(), cfg.vocab_size,
                    temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
                if (outcome.needs_rollback) {
                    pp_rollback_slot_state(slot_id, outcome.rollback_pos);
                    (void)pp_comm->send_rollback_slot(slot_id, outcome.rollback_pos, ++pp_req_seq);
                }
                res.accepted = outcome.accepted;
                res.next_token = outcome.next_token;
                return res;
            }
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
            }
            pp_slot_needs_replay[slot_id] = (start_pos > 0);
            pp_replay_slot_if_needed(slot_id, start_pos);
        } else if (pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (s != slot_id && !pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
            }
            pp_rollback_slot_state(slot_id, start_pos);
            pp_slot_needs_replay[slot_id] = (start_pos > 0);
            pp_replay_slot_if_needed(slot_id, start_pos);
        } else {
            throw std::runtime_error("PP downstream speculative sampled verify handoff failed");
        }
    }
    MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, (size_t)L * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    const bool allow_verify_logits_graph =
        !kv_int2 || slot_id < 0 || slot_id >= max_slots ||
        !slots[slot_id].pf_bf16_prefix_valid ||
        (start_pos + L) > kMgPinForgeBf16PrefixCap;
    if (aux_tok_offset == 0 && allow_verify_logits_graph && muse_glimmer_rocm_verify_graph_eligible(use_hip_graph, profile_stages, L, slot_id, max_slots)) {
        if (kv_int2) {
            refresh_pinforge_mu_k_if_needed(slot_id, start_pos, L);
            slots[slot_id].pf_bf16_prefix_valid = false;
        }
        MG_CHECK_HIP(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!verify_logits_graphs[slot_id][L]) {
            hipGraph_t graph = nullptr;
            MG_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
            forward_tokens_gpu(L, start_pos, slot_id, true, true);
            MG_CHECK_HIP(hipStreamEndCapture(stream, &graph));
            MG_CHECK_HIP(hipGraphInstantiate(&verify_logits_graphs[slot_id][L], graph, nullptr, nullptr, 0));
            MG_CHECK_HIP(hipGraphDestroy(graph));
        }
        MG_CHECK_HIP(hipGraphLaunch(verify_logits_graphs[slot_id][L], stream));
    } else {
        forward_tokens_gpu(L, start_pos, slot_id, false, true, 0, -1, true, true, aux_tok_offset);
    }
    if (muse_glimmer_rocm_sampled_verify_gpu_eligible(L, min_p)) {
        SampledVerifyExtractArgs args{};
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
        fill_verify_row_args(args, 0, L - 1, h_tokens + 1, temp, top_p, think_tracker, top_k);
        const bool dry_ok = pack_sparse_dry_block(
            dry_tracker, h_tokens + 1, L - 1, 0, h_dry_offsets, h_dry_entries);
        if (dry_ok) {
            const SparseDryEntry* dry_ent_ptr = nullptr;
            const int32_t* dry_off_ptr = nullptr;
            if (!h_dry_entries.empty()) {
                MG_CHECK_HIP(hipMemcpyAsync(
                    d_dry_entries, h_dry_entries.data(),
                    h_dry_entries.size() * sizeof(SparseDryEntry),
                    hipMemcpyHostToDevice, stream));
                MG_CHECK_HIP(hipMemcpyAsync(
                    d_dry_offsets, h_dry_offsets,
                    (size_t)(L + 1) * sizeof(int32_t),
                    hipMemcpyHostToDevice, stream));
                dry_ent_ptr = d_dry_entries;
                dry_off_ptr = d_dry_offsets;
            }
            launch_sampled_verify_extract(
                d_logits_f32, d_sampled_summaries, d_sampled_cands,
                L, 0, cfg.vocab_size, 0, cfg.vocab_size,
                0.0f, args, stream, dry_ent_ptr, dry_off_ptr);
            MG_CHECK_HIP(hipMemcpyAsync(
                h_sampled_sums_pin, d_sampled_summaries,
                (size_t)L * sizeof(SampledRowSummary), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipMemcpyAsync(
                h_sampled_cands_pin, d_sampled_cands,
                (size_t)L * (size_t)kSampledVerifyMaxCand * sizeof(SampledCand),
                hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            SpecVerifyResult gpu_res{};
            if (speculative_verify_from_shards(
                    h_sampled_sums_pin, h_sampled_cands_pin, 1, L, 0, L - 1,
                    cfg.vocab_size, h_tokens + 1, temp, top_p, rng, gpu_res, top_k, draft_dists)) {
                return gpu_res;
            }
        }
    }
    std::vector<float> h_logits((size_t)L * (size_t)cfg.vocab_size);
    MG_CHECK_HIP(hipMemcpyAsync(
        h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
    MG_CHECK_HIP(hipStreamSynchronize(stream));
    return speculative_verify_sequence(
        h_logits.data(), L - 1, cfg.vocab_size, h_tokens + 1,
        temp, top_p, rng, 0.0f, draft_dists,
        think_tracker, top_k, min_p, dry_tracker);
}

void MuseGlimmerModel::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0 || L <= 0 || !h_tokens || !h_out_results) return;
    if (kvqsa_loaded_ || bsa_loaded_) {
        for (int b = 0; b < B; ++b) {
            h_out_results[b] = forward_verify_sampled(
                h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                temps[b], top_ps[b], *rngs[b],
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0,
                draft_dists ? draft_dists[b] : nullptr,
                min_ps ? min_ps[b] : 0.0f,
                dry_trackers ? dry_trackers[b] : nullptr,
                h_slots[b]);
        }
        return;
    }
    const int total = B * L;
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    if (is_pp_head) {
        const bool was_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
        if (!was_failed_over && now_failed_over) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
    }
    const bool is_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over && tp_size == 1) {
        const bool use_spec_batch =
            pp_wan_cfg.effective_spec_batch(true, true) && total <= max_batch_rows_ && total <= kPpMaxBatchSize;
        if (!use_spec_batch) {
            for (int b = 0; b < B; ++b) {
                h_out_results[b] = forward_verify_sampled(
                    h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                    temps[b], top_ps[b], *rngs[b],
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0,
                    draft_dists ? draft_dists[b] : nullptr,
                    min_ps ? min_ps[b] : 0.0f,
                    dry_trackers ? dry_trackers[b] : nullptr,
                    h_slots[b], b * L);
            }
            return;
        }
        const auto pack = pack_pp_spec_multi_slot_batch(h_tokens, h_slots, h_positions, B, L);
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
            if (sid >= 0 && sid < (int)slot_edit_copy.size()) {
                slot_edit_copy[(size_t)sid].observe(h_positions[b], seq_toks, L);
            }
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                slot_ngram_pre_verify_len[sid] = slot_ngram_hist[sid].size();
                slot_ngram_hist[sid].insert(slot_ngram_hist[sid].end(), seq_toks, seq_toks + L);
            }
            pp_record_slot_tokens(sid, h_positions[b], seq_toks, L);
        }
        forward_batch_decode_gpu(pack.tokens.data(), pack.slot_ids.data(), pack.positions.data(),
                                 total, false, pp_layer_start, pp_layer_end, true, false, false);
        const size_t elems = (size_t)total * (size_t)cfg.hidden_size;
        if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
        MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
        MG_CHECK_HIP(hipStreamSynchronize(stream));
        const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
        PpBatchLogitsReturnHeader lh{};
        std::vector<float> pp_logits;
        PpTapBundle remote_taps{};
        const uint64_t seq = ++pp_req_seq;
        const bool ok =
            pp_comm->send_batch_activations(
                seq, total, pack.slot_ids.data(), pack.positions.data(), kPpActFlagWantLogits, pp_act_buf.data(), nullptr, tap_req) &&
            pp_comm->recv_batch_logits_return(lh, pp_logits, tap_req ? &remote_taps : nullptr) &&
            lh.req_seq == seq && lh.batch_size == total && lh.vocab_size == (uint32_t)cfg.vocab_size &&
            pp_logits.size() == (size_t)total * (size_t)cfg.vocab_size;
        if (ok) {
            if (tap_req) scatter_remote_taps(remote_taps, 0);
            for (int b = 0; b < B; ++b) {
                const float* slot_logits = pp_logits.data() + (size_t)b * (size_t)L * (size_t)cfg.vocab_size;
                const auto outcome = verify_pp_spec_sampled(
                    h_positions[b], h_tokens + (size_t)b * (size_t)L + 1, L - 1,
                    slot_logits, cfg.vocab_size,
                    temps[b], top_ps[b], *rngs[b], 0.0f,
                    draft_dists ? draft_dists[b] : nullptr,
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0,
                    min_ps ? min_ps[b] : 0.0f,
                    dry_trackers ? dry_trackers[b] : nullptr);
                pp_wan_telemetry.record_spec_round(L - 1, outcome.accepted, outcome.needs_rollback);
                pp_spec_gate.record_round(h_slots[b], L - 1, outcome.accepted);
                if (outcome.needs_rollback) {
                    pp_rollback_slot_state(h_slots[b], outcome.rollback_pos);
                    (void)pp_comm->send_rollback_slot(h_slots[b], outcome.rollback_pos, ++pp_req_seq);
                }
                h_out_results[b].accepted = outcome.accepted;
                h_out_results[b].next_token = outcome.next_token;
            }
            return;
        }
        PpDownstreamFailedHeader df{};
        const bool got_df = pp_comm->wait_for_downstream_failed(df);
        const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
        const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
        int32_t rebal_rng[2] = {0, -1};
        if (pp_comm->rebalance_surviving_stages(
                cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                rebal_rng[0], rebal_rng[1], truncate_beyond)) {
            if (!pp_comm->is_failed_over()) {
                pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
            } else {
                for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                    if (!pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
                }
            }
            for (int b = 0; b < B; ++b) {
                pp_rollback_slot_state(h_slots[b], h_positions[b]);
                if (spec_ngram && h_slots[b] >= 0 && h_slots[b] < max_slots) {
                    slot_ngram_hist[h_slots[b]].resize(slot_ngram_pre_verify_len[h_slots[b]]);
                }
            }
            for (int b = 0; b < B; ++b) {
                h_out_results[b] = forward_verify_sampled(
                    h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
                    temps[b], top_ps[b], *rngs[b],
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0,
                    draft_dists ? draft_dists[b] : nullptr,
                    min_ps ? min_ps[b] : 0.0f,
                    dry_trackers ? dry_trackers[b] : nullptr,
                    h_slots[b], b * L);
            }
            return;
        }
        if (pp_cfg.local_fallback) {
            pp_comm->mark_failed_over();
            for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
                if (!pp_slot_history[s].empty()) pp_slot_needs_replay[s] = true;
            }
            for (int b = 0; b < B; ++b) {
                pp_rollback_slot_state(h_slots[b], h_positions[b]);
                if (spec_ngram && h_slots[b] >= 0 && h_slots[b] < max_slots) {
                    slot_ngram_hist[h_slots[b]].resize(slot_ngram_pre_verify_len[h_slots[b]]);
                }
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        } else {
            throw std::runtime_error("PP downstream batched speculative sampled verify handoff failed");
        }
    }
    for (int b = 0; b < B; ++b) {
        h_out_results[b] = forward_verify_sampled(
            h_tokens + (size_t)b * (size_t)L, L, h_positions[b],
            temps[b], top_ps[b], *rngs[b],
            think_trackers ? think_trackers[b] : nullptr,
            top_ks ? top_ks[b] : 0,
            draft_dists ? draft_dists[b] : nullptr,
            min_ps ? min_ps[b] : 0.0f,
            dry_trackers ? dry_trackers[b] : nullptr,
            h_slots[b], b * L);
    }
}

void MuseGlimmerModel::forward_batch_decode_tail_sampled_impl(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, const PpSamplingParams* sp, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
    }
    const bool now_failed_over = (tp_rank == 0) ? (!pp_comm || pp_comm->is_failed_over()) : tp_failed_over_;
    if (now_failed_over) {
        for (int b = 0; b < B; ++b) {
            pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
        }
        forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false);
        if (tp_rank == 0 && h_out_tokens && sp) {
            std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
            MG_CHECK_HIP(hipMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            for (int b = 0; b < B; ++b) {
                h_out_tokens[b] = pp_sample_token(
                    h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
            }
        } else {
            MG_CHECK_HIP(hipStreamSynchronize(stream));
        }
        return;
    }
    for (int b = 0; b < B; ++b) {
        pp_record_slot_tokens(h_slots[b], h_positions[b], h_tokens + b, 1);
    }
    const std::vector<uint16_t>* tap_req = df2.loaded ? &df2_tap_layers_0based : nullptr;
    const int req_mb = pp_wan_cfg.effective_microbatches(B, true, now_failed_over);
    const auto mb_plan = plan_pp_microbatches(B, req_mb, tp_size == 1);
    uint8_t pp_status = 0u;
    int32_t rebal_rng[2] = {0, -1};
    if (mb_plan.num_microbatches == 2 && tp_rank == 0) {
        std::vector<uint16_t> mb_act[2];
        uint64_t mb_seq[2] = {0, 0};
        bool ok = pp_comm && sp && execute_pp_microbatch_pipeline(
            mb_plan,
            [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                forward_batch_decode_gpu(
                    h_tokens + sl.offset, h_slots + sl.offset, h_positions + sl.offset,
                    sl.count, false, pp_layer_start, pp_layer_end, true, false, true, sl.offset);
                const size_t elems = (size_t)sl.count * (size_t)cfg.hidden_size;
                mb_act[mb_idx].resize(elems);
                MG_CHECK_HIP(hipMemcpyAsync(mb_act[mb_idx].data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                return true;
            },
            [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                mb_seq[mb_idx] = ++pp_req_seq;
                return pp_comm->send_batch_activations(
                    mb_seq[mb_idx], sl.count, h_slots + sl.offset, h_positions + sl.offset,
                    kPpActFlagTailSample, mb_act[mb_idx].data(), sp + sl.offset, tap_req);
            },
            [&](int mb_idx, const PpMicrobatchSlice& sl) -> bool {
                PpBatchTokenReturnHeader th{};
                std::vector<int32_t> toks;
                PpTapBundle remote_taps{};
                if (!pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) ||
                    th.req_seq != mb_seq[mb_idx] || th.batch_size != sl.count ||
                    (int)toks.size() != sl.count) {
                    return false;
                }
                if (tap_req) scatter_remote_taps(remote_taps, sl.offset);
                if (h_out_tokens) {
                    std::memcpy(h_out_tokens + sl.offset, toks.data(), (size_t)sl.count * sizeof(int32_t));
                }
                return true;
            },
            &pp_wan_telemetry);
        if (!ok) {
            PpDownstreamFailedHeader df{};
            const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
            const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
            const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
            if (pp_comm && pp_comm->rebalance_surviving_stages(
                    cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                    rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                pp_status = pp_comm->is_failed_over() ? 1u : 3u;
            } else {
                pp_status = pp_cfg.local_fallback ? 1u : 2u;
            }
        }
    } else {
        forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false, pp_layer_start, pp_layer_end, true, false);
        if (tp_rank == 0) {
            const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            PpBatchTokenReturnHeader th{};
            std::vector<int32_t> toks;
            PpTapBundle remote_taps{};
            bool ok = pp_comm && sp &&
                      pp_comm->send_batch_activations(
                          ++pp_req_seq, B, h_slots, h_positions, kPpActFlagTailSample, pp_act_buf.data(), sp, tap_req) &&
                      pp_comm->recv_batch_token_return(th, toks, tap_req ? &remote_taps : nullptr) &&
                      th.batch_size == B && (int)toks.size() == B;
            if (ok) {
                if (tap_req) scatter_remote_taps(remote_taps, 0);
                if (h_out_tokens) std::memcpy(h_out_tokens, toks.data(), (size_t)B * sizeof(int32_t));
            } else {
                PpDownstreamFailedHeader df{};
                const bool got_df = pp_comm && pp_comm->wait_for_downstream_failed(df);
                const uint32_t dead_rank = got_df ? df.failed_stage_rank : 1u;
                const bool truncate_beyond = got_df && (df.surviving_stages <= df.failed_stage_rank);
                if (pp_comm && pp_comm->rebalance_surviving_stages(
                        cfg.num_hidden_layers, pp_bytes_per_layer_, (int)dead_rank,
                        rebal_rng[0], rebal_rng[1], truncate_beyond)) {
                    pp_status = pp_comm->is_failed_over() ? 1u : 3u;
                } else {
                    pp_status = pp_cfg.local_fallback ? 1u : 2u;
                }
            }
            if (tp_size > 1) {
                tp_comm.ctrl.broadcast_bytes(&pp_status, sizeof(pp_status));
                if (pp_status == 3u) tp_comm.ctrl.broadcast_bytes(rebal_rng, sizeof(rebal_rng));
            }
        } else {
            MG_CHECK_HIP(hipStreamSynchronize(stream));
            tp_comm.ctrl.recv_bytes(&pp_status, sizeof(pp_status));
            if (pp_status == 3u) tp_comm.ctrl.recv_bytes(rebal_rng, sizeof(rebal_rng));
        }
    }
    if (pp_status == 0u) return;
    if (pp_status == 3u) {
        pp_apply_rebalanced_range(rebal_rng[0], rebal_rng[1], false);
        PpSamplingParams dummy_sp{};
        for (int b = 0; b < B; ++b) {
            const int32_t t = pp_replay_slot_pipeline_sampled(h_slots[b], sp ? sp[b] : dummy_sp);
            if (h_out_tokens) h_out_tokens[b] = t;
        }
        return;
    }
    if (pp_status == 1u) {
        if (tp_rank == 0) {
            fprintf(stderr, "[warpgrid-pp] downstream peer failed during batched decode; switching head to local fallback\n");
            if (pp_comm) pp_comm->mark_failed_over();
        } else {
            tp_failed_over_ = true;
        }
        std::vector<bool> in_batch(pp_slot_history.size(), false);
        bool all_pos_zero = (mb_plan.num_microbatches == 1) && (pp_layer_end + 1 < cfg.num_hidden_layers);
        for (int b = 0; b < B; ++b) {
            if (h_slots[b] >= 0 && h_slots[b] < (int)in_batch.size()) in_batch[h_slots[b]] = true;
            if (h_positions[b] != 0) all_pos_zero = false;
        }
        for (int s = 0; s < (int)pp_slot_history.size(); ++s) {
            pp_slot_needs_replay[s] = (!in_batch[s] && !pp_slot_history[s].empty());
        }
        if (all_pos_zero) {
            forward_batch_decode_gpu(nullptr, h_slots, h_positions, B, false,
                                     pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
            if (tp_rank == 0 && h_out_tokens && sp) {
                std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
                MG_CHECK_HIP(hipMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = pp_sample_token(
                        h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
                }
            } else {
                MG_CHECK_HIP(hipStreamSynchronize(stream));
            }
            return;
        }
        std::vector<float> row_logits((size_t)cfg.vocab_size);
        for (int b = 0; b < B; ++b) {
            pp_local_failover_replay(nullptr, 0, h_positions[b] + 1, h_slots[b], false);
            if (tp_rank == 0 && h_out_tokens && sp) {
                MG_CHECK_HIP(hipMemcpyAsync(row_logits.data(), d_logits_f32, row_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                h_out_tokens[b] = pp_sample_token(row_logits.data(), cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
            } else {
                MG_CHECK_HIP(hipStreamSynchronize(stream));
            }
        }
        return;
    }
    throw std::runtime_error("PP downstream batched tail-sample handoff failed");
}

void MuseGlimmerModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    if (kvqsa_loaded_ || bsa_loaded_) {
        std::vector<float> logits_flat;
        forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, logits_flat);
        const size_t V = (size_t)cfg.vocab_size;
        std::vector<std::pair<int32_t, float>> dry_pens;
        for (int b = 0; b < B; ++b) {
            const float* row = logits_flat.data() + (size_t)b * V;
            float tb = 0.0f;
            int32_t btok = -1;
            if (think_trackers && think_trackers[b]) {
                tb = think_trackers[b]->end_message_bias();
                if (tb > 0.0f) btok = think_trackers[b]->end_message_id;
            }
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                dry_pens.clear();
                dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            h_out_tokens[b] = sample_token(
                row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b],
                0.0f, btok, tb, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
        }
        return;
    }
    const bool is_pp_head = (pp_cfg.enabled() && pp_cfg.role == PpRole::Head);
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
    if (is_pp_head && !is_failed_over) {
        bool can_tail_sample = true;
        for (int b = 0; b < B; ++b) {
            if (think_trackers && think_trackers[b] && think_trackers[b]->end_message_bias() > 0.0f) {
                can_tail_sample = false;
                break;
            }
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                can_tail_sample = false;
                break;
            }
        }
        if (can_tail_sample) {
            std::vector<PpSamplingParams> sp((size_t)B);
            for (int b = 0; b < B; ++b) {
                sp[(size_t)b].temp = temps ? temps[b] : 0.0f;
                sp[(size_t)b].top_p = top_ps ? top_ps[b] : 1.0f;
                sp[(size_t)b].min_p = min_ps ? min_ps[b] : 0.0f;
                sp[(size_t)b].top_k = top_ks ? top_ks[b] : 0;
                sp[(size_t)b].seed = (rngs && rngs[b]) ? draw_pp_step_seed(*rngs[b]) : 0ull;
            }
            if (B == 1 || B > max_slots || B > kPpMaxBatchSize) {
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = forward_and_sample_with_params(
                        h_tokens + b, 1, h_positions[b], sp[(size_t)b], h_slots[b]);
                }
                return;
            }
            if (tp_size > 1 && tp_rank == 0) {
                MgTpCmd cmd{};
                cmd.op = MgTpOp::ForwardBatchDecodeSampled;
                cmd.T = B;
                tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
                tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(h_slots, (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(h_positions, (size_t)B * sizeof(int32_t));
            }
            forward_batch_decode_tail_sampled_impl(h_tokens, h_slots, h_positions, B, sp.data(), h_out_tokens);
            return;
        }
    }
    if ((!is_pp_head || is_failed_over) && tp_size == 1 && B <= kSampledVerifyMaxRows) {
        if (is_pp_head && is_failed_over) {
            for (int b = 0; b < B; ++b) {
                pp_replay_slot_if_needed(h_slots[b], h_positions[b]);
            }
        }
        if (B == 1) {
            const int sid = h_slots[0];
            const int pos = h_positions[0];
            record_ngram_tokens(sid, pos, h_tokens, 1);
            MG_CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, stream));
            const bool allow_v1_graph =
                !kv_int2 || !slots[sid].pf_bf16_prefix_valid ||
                (pos + 1) > kMgPinForgeBf16PrefixCap;
            if (use_hip_graph && allow_v1_graph && !profile_stages && sid >= 0 && sid < max_slots) {
                if (kv_int2) {
                    refresh_pinforge_mu_k_if_needed(sid, pos, 1);
                    slots[sid].pf_bf16_prefix_valid = false;
                }
                MG_CHECK_HIP(hipMemcpyAsync(d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
                if (!verify_logits_graphs[sid][1]) {
                    hipGraph_t graph = nullptr;
                    MG_CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
                    forward_tokens_gpu(1, pos, sid, true, false);
                    MG_CHECK_HIP(hipStreamEndCapture(stream, &graph));
                    MG_CHECK_HIP(hipGraphInstantiate(&verify_logits_graphs[sid][1], graph, nullptr, nullptr, 0));
                    MG_CHECK_HIP(hipGraphDestroy(graph));
                }
                MG_CHECK_HIP(hipGraphLaunch(verify_logits_graphs[sid][1], stream));
            } else {
                forward_tokens_gpu(1, pos, sid, false, false);
            }
        } else {
            forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false);
        }
        bool seq_force_cpu[kSampledVerifyMaxRows] = {};
        bool seq_ok[kSampledVerifyMaxRows] = {};
        bool any_fallback = false;
        SampledVerifyExtractArgs args{};
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
        for (int b = 0; b < B; ++b) {
            fill_verify_row_args(
                args, b, 0, nullptr,
                temps[b], top_ps[b],
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0);
            const float mp = min_ps ? min_ps[b] : 0.0f;
            const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
            const bool dry_ok = pack_sparse_dry_block(dt, nullptr, 0, b, h_dry_offsets, h_dry_entries);
            seq_force_cpu[b] = (mp > 0.0f) || !dry_ok;
        }
        const SparseDryEntry* dry_ent_ptr = nullptr;
        const int32_t* dry_off_ptr = nullptr;
        if (!h_dry_entries.empty()) {
            MG_CHECK_HIP(hipMemcpyAsync(
                d_dry_entries, h_dry_entries.data(),
                h_dry_entries.size() * sizeof(SparseDryEntry),
                hipMemcpyHostToDevice, stream));
            MG_CHECK_HIP(hipMemcpyAsync(
                d_dry_offsets, h_dry_offsets,
                (size_t)(B + 1) * sizeof(int32_t),
                hipMemcpyHostToDevice, stream));
            dry_ent_ptr = d_dry_entries;
            dry_off_ptr = d_dry_offsets;
        }
        launch_sampled_verify_extract(
            d_logits_f32, d_sampled_summaries, d_sampled_cands,
            B, 0, cfg.vocab_size, 0, cfg.vocab_size,
            0.0f, args, stream, dry_ent_ptr, dry_off_ptr);
        MG_CHECK_HIP(hipMemcpyAsync(
            h_sampled_sums_pin, d_sampled_summaries,
            (size_t)B * sizeof(SampledRowSummary), hipMemcpyDeviceToHost, stream));
        MG_CHECK_HIP(hipMemcpyAsync(
            h_sampled_cands_pin, d_sampled_cands,
            (size_t)B * (size_t)kSampledVerifyMaxCand * sizeof(SampledCand),
            hipMemcpyDeviceToHost, stream));
        MG_CHECK_HIP(hipStreamSynchronize(stream));
        for (int b = 0; b < B; ++b) {
            if (!seq_force_cpu[b]) {
                SpecVerifyResult sr{};
                seq_ok[b] = speculative_verify_from_shards(
                    h_sampled_sums_pin, h_sampled_cands_pin, 1, B, b, 0,
                    cfg.vocab_size, nullptr,
                    temps[b], top_ps[b], *rngs[b], sr,
                    top_ks ? top_ks[b] : 0, nullptr);
                if (seq_ok[b]) h_out_tokens[b] = sr.next_token;
            }
            if (!seq_ok[b]) any_fallback = true;
        }
        if (!any_fallback) return;
        std::vector<float> logits_flat((size_t)B * (size_t)cfg.vocab_size);
        MG_CHECK_HIP(hipMemcpyAsync(
            logits_flat.data(), d_logits_f32, logits_flat.size() * sizeof(float),
            hipMemcpyDeviceToHost, stream));
        MG_CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<std::pair<int32_t, float>> dry_pens;
        for (int b = 0; b < B; ++b) {
            if (seq_ok[b]) continue;
            const float* row = logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size;
            float tb = 0.0f;
            int32_t btok = -1;
            if (think_trackers && think_trackers[b]) {
                tb = think_trackers[b]->end_message_bias();
                if (tb > 0.0f) btok = think_trackers[b]->end_message_id;
            }
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                dry_pens.clear();
                dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            h_out_tokens[b] = sample_token(
                row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b],
                0.0f, btok, tb, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
        }
        return;
    }
    std::vector<float> logits_flat;
    forward_batch_decode_logits(h_tokens, h_slots, h_positions, B, logits_flat);
    std::vector<std::pair<int32_t, float>> dry_pens;
    for (int b = 0; b < B; ++b) {
        const float* row = logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size;
        float tb = 0.0f;
        int32_t btok = -1;
        if (think_trackers && think_trackers[b]) {
            tb = think_trackers[b]->end_message_bias();
            if (tb > 0.0f) btok = think_trackers[b]->end_message_id;
        }
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        h_out_tokens[b] = sample_token(
            row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b],
            0.0f, btok, tb, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
    }
}

void MuseGlimmerModel::run_pp_worker_loop() {
    if (!pp_comm || (pp_cfg.role != PpRole::Worker && pp_cfg.role != PpRole::Tail)) return;
    fprintf(stderr, "[warpgrid-pp] MuseGlimmer ROCm %s ready on layers %d-%d\n",
            pp_role_name(pp_cfg.role), pp_layer_start, pp_layer_end);
    auto reconnect_upstream = [&]() -> bool {
        fprintf(stderr, "[warpgrid-pp] upstream connection lost on %s; waiting for bypassed upstream reconnection...\n",
                pp_role_name(pp_cfg.role));
        if (!pp_comm->accept_upstream_reconnection()) return false;
        fprintf(stderr, "[warpgrid-pp] accepted bypassed upstream reconnection on %s\n",
                pp_role_name(pp_cfg.role));
        return true;
    };
    auto handle_downstream_failure = [&](uint64_t failed_req_seq) -> bool {
        PpDownstreamFailedHeader df{};
        if (pp_comm->consume_downstream_failed(df)) {
            return pp_comm->send_downstream_failed(df.req_seq, df.failed_stage_rank, df.surviving_stages);
        }
        const uint32_t dead_rank = pp_comm->downstream_stage_rank();
        if (pp_comm->bypass_direct_downstream_on_failure()) {
            const uint32_t surviving = pp_comm->local_info().stage_rank + pp_comm->active_stage_count();
            return pp_comm->send_downstream_failed(failed_req_seq, dead_rank, surviving);
        }
        return pp_comm->send_downstream_failed(failed_req_seq, dead_rank, dead_rank);
    };
    for (;;) {
        PpMsgType mt{};
        PpActivationHeader ah{};
        std::vector<uint16_t> act;
        PpResetSlotMsg rst{};
        PpRollbackSlotMsg rb{};
        PpHeartbeatMsg hb{};
        PpBatchActivationMsg batch{};
        PpSamplingParams sp{};
        std::vector<PpAssignLayersHeader> assign_chain;
        std::vector<uint16_t> rx_taps;
        if (!pp_comm->recv_next_upstream_message(mt, &ah, &act, &rst, &rb, &hb, &batch, -1, &sp, &assign_chain, &rx_taps)) {
            if (!reconnect_upstream()) break;
            continue;
        }
        if (mt == PpMsgType::PP_MSG_SHUTDOWN) {
            if (pp_cfg.role == PpRole::Worker) (void)pp_comm->send_shutdown();
            break;
        }
        if (mt == PpMsgType::PP_MSG_ASSIGN_LAYERS) {
            PpAssignLayersHeader assigned{};
            const bool ok = pp_comm->apply_rebalance_assignment(
                assign_chain, assigned,
                [&](int ls, int le, bool promoted_to_tail, uint64_t& mu, uint64_t& mt_bytes) -> bool {
                    if (tp_size > 1 && tp_rank == 0) {
                        MgTpCmd cmd{};
                        cmd.op = MgTpOp::PpRebalance;
                        cmd.start_pos = ls;
                        cmd.slot_id = le;
                        cmd.flags = promoted_to_tail ? 1u : 0u;
                        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
                    }
                    if (promoted_to_tail) pp_cfg.role = PpRole::Tail;
                    pp_cfg.layer_start = ls;
                    pp_cfg.layer_end = le;
                    if (!load_pp_layer_range(ls, le, pp_cfg.role == PpRole::Tail, mu, mt_bytes)) {
                        return false;
                    }
                    for (int s = 0; s < max_slots; ++s) {
                        reset_cache_kv_only(s);
                    }
                    return true;
                });
            if (!ok) break;
            fprintf(stderr, "[warpgrid-pp] MuseGlimmer ROCm rebalanced to %s on layers %d-%d\n",
                    pp_role_name(pp_cfg.role), pp_layer_start, pp_layer_end);
            continue;
        }
        if (mt == PpMsgType::PP_MSG_HEARTBEAT) {
            (void)pp_comm->send_heartbeat_ack(hb.seq);
            continue;
        }
        if (mt == PpMsgType::PP_MSG_RESET_SLOT) {
            reset_cache(rst.slot_id);
            if (pp_cfg.role == PpRole::Worker) (void)pp_comm->send_reset_slot(rst.slot_id, rst.req_seq);
            continue;
        }
        if (mt == PpMsgType::PP_MSG_ROLLBACK_SLOT) {
            if (pp_cfg.role == PpRole::Worker) {
                (void)pp_comm->send_rollback_slot(rb.slot_id, rb.new_pos, rb.req_seq);
            }
            continue;
        }
        if (mt == PpMsgType::PP_MSG_ACTIVATIONS) {
            const bool is_tail = (pp_cfg.role == PpRole::Tail);
            const bool want_logits = (ah.flags & kPpActFlagWantLogits) != 0u;
            const bool tail_sample = (ah.flags & kPpActFlagTailSample) != 0u;
            const bool all_logits = (ah.flags & kPpActFlagAllLogits) != 0u;
            const int max_L = max_batch_rows_;
            const int max_T_cap = std::max(max_batch_tokens, max_L);
            if (ah.T <= 0 || ah.T > max_T_cap || ah.num_streams != 1u ||
                ah.hidden_dim != (uint32_t)cfg.hidden_size ||
                ah.slot_id < 0 || ah.slot_id >= max_slots ||
                ah.pos < 0 || ah.pos + ah.T > max_seq_len ||
                (is_tail && all_logits && ah.T > max_L) ||
                act.size() != (size_t)ah.T * (size_t)cfg.hidden_size) {
                fprintf(stderr, "[warpgrid-pp] invalid activation shape/slot (T=%d pos=%d slot=%d)\n",
                        ah.T, ah.pos, ah.slot_id);
                break;
            }
            if (tp_size > 1 && tp_rank == 0) {
                MgTpCmd cmd{};
                cmd.op = MgTpOp::PpForwardAct;
                cmd.T = ah.T;
                cmd.start_pos = ah.pos;
                cmd.slot_id = ah.slot_id;
                cmd.flags = ah.flags;
                tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
                tp_comm.ctrl.broadcast_bytes(act.data(), act.size() * sizeof(uint16_t));
            }
            std::vector<uint16_t> local_taps;
            for (uint16_t lid : rx_taps) {
                if ((int)lid >= pp_layer_start && (int)lid <= pp_layer_end) {
                    local_taps.push_back(lid);
                }
            }
            if (!local_taps.empty()) {
                ensure_pp_taps_buffer(local_taps.size() * (size_t)ah.T * (size_t)cfg.hidden_size * sizeof(__hip_bfloat16));
            }
            MG_CHECK_HIP(hipMemcpyAsync(d_hidden, act.data(), act.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
            forward_tokens_gpu(ah.T, ah.pos, ah.slot_id, false, all_logits, pp_layer_start, pp_layer_end, false, is_tail,
                               0, local_taps.empty() ? nullptr : &local_taps);
            PpTapBundle local_bundle{};
            if (!local_taps.empty()) {
                collect_local_pp_taps(local_taps, ah.T, local_bundle);
            }
            if (is_tail) {
                const int n_rows = all_logits ? ah.T : 1;
                const PpTapBundle* tap_out = local_bundle.empty() ? nullptr : &local_bundle;
                bool sent_ok = false;
                if (want_logits) {
                    std::vector<float> h_logits((size_t)n_rows * (size_t)cfg.vocab_size);
                    MG_CHECK_HIP(hipMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    sent_ok = pp_comm->send_logits_return(ah.req_seq, ah.slot_id, n_rows, (uint32_t)cfg.vocab_size, h_logits.data(), tap_out);
                } else if (tail_sample) {
                    std::vector<float> h_logits((size_t)cfg.vocab_size);
                    MG_CHECK_HIP(hipMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    const int32_t tok = pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, tok, ah.T, nullptr, 1, tap_out);
                } else {
                    launch_mg_argmax_f32(d_logits_f32, n_rows, cfg.vocab_size, d_out_ids, stream);
                    std::vector<int32_t> toks((size_t)n_rows);
                    MG_CHECK_HIP(hipMemcpyAsync(toks.data(), d_out_ids, toks.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, toks[0], ah.T,
                                                         n_rows > 1 ? toks.data() : nullptr, n_rows, tap_out);
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const size_t elems = (size_t)ah.T * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                if (!pp_comm->send_activations(ah.req_seq, ah.slot_id, ah.pos, ah.T, ah.flags, pp_act_buf.data(),
                                               tail_sample ? &sp : nullptr, rx_taps.empty() ? nullptr : &rx_taps)) {
                    if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                    continue;
                }
                PpTapBundle merged_taps{};
                if (want_logits) {
                    PpLogitsReturnHeader lh{};
                    std::vector<float> h_logits;
                    if (!pp_comm->recv_logits_return(lh, h_logits, &merged_taps)) {
                        if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    merged_taps.append_bundle(local_bundle);
                    if (!pp_comm->send_logits_return(lh.req_seq, lh.slot_id, lh.num_rows, lh.vocab_size, h_logits.data(),
                                                     merged_taps.empty() ? nullptr : &merged_taps)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                } else {
                    PpTokenReturnMsg tr{};
                    std::vector<int32_t> extra;
                    if (!pp_comm->recv_token_return(tr, &extra, &merged_taps)) {
                        if (!handle_downstream_failure(ah.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    merged_taps.append_bundle(local_bundle);
                    if (!pp_comm->send_token_return(tr.req_seq, tr.slot_id, tr.token_id, tr.accepted_len,
                                                    extra.empty() ? nullptr : extra.data(), tr.num_tokens,
                                                    merged_taps.empty() ? nullptr : &merged_taps)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                }
            }
        } else if (mt == PpMsgType::PP_MSG_BATCH_ACTIVATIONS) {
            const bool is_tail = (pp_cfg.role == PpRole::Tail);
            const bool want_logits = (batch.hdr.flags & kPpActFlagWantLogits) != 0u;
            const bool tail_sample = (batch.hdr.flags & kPpActFlagTailSample) != 0u;
            const int B = batch.hdr.batch_size;
            bool valid = (B >= 1 && B <= max_batch_rows_ && B <= kPpMaxBatchSize &&
                          batch.hdr.num_streams == 1u &&
                          batch.hdr.hidden_dim == (uint32_t)cfg.hidden_size &&
                          (int)batch.slot_ids.size() == B &&
                          (int)batch.positions.size() == B &&
                          (!tail_sample || (int)batch.sample_params.size() == B) &&
                          batch.data.size() == (size_t)B * (size_t)cfg.hidden_size);
            if (valid) {
                for (int b = 0; b < B; ++b) {
                    if (batch.slot_ids[(size_t)b] < 0 || batch.slot_ids[(size_t)b] >= max_slots ||
                        batch.positions[(size_t)b] < 0 || batch.positions[(size_t)b] >= max_seq_len) {
                        valid = false;
                        break;
                    }
                }
            }
            if (!valid) {
                fprintf(stderr, "[warpgrid-pp] invalid batch activation shape/slot (B=%d)\n", B);
                break;
            }
            if (tp_size > 1 && tp_rank == 0) {
                MgTpCmd cmd{};
                cmd.op = MgTpOp::PpForwardBatchAct;
                cmd.T = B;
                cmd.flags = batch.hdr.flags;
                tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
                tp_comm.ctrl.broadcast_bytes(batch.slot_ids.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(batch.positions.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.broadcast_bytes(batch.data.data(), batch.data.size() * sizeof(uint16_t));
            }
            std::vector<uint16_t> local_taps;
            for (uint16_t lid : batch.tap_layer_ids) {
                if ((int)lid >= pp_layer_start && (int)lid <= pp_layer_end) {
                    local_taps.push_back(lid);
                }
            }
            if (!local_taps.empty()) {
                ensure_pp_taps_buffer(local_taps.size() * (size_t)B * (size_t)cfg.hidden_size * sizeof(__hip_bfloat16));
            }
            MG_CHECK_HIP(hipMemcpyAsync(d_hidden, batch.data.data(), batch.data.size() * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
            forward_batch_decode_gpu(nullptr, batch.slot_ids.data(), batch.positions.data(), B,
                                     is_tail && !want_logits && !tail_sample, pp_layer_start, pp_layer_end, false, is_tail,
                                     true, 0, local_taps.empty() ? nullptr : &local_taps);
            PpTapBundle local_bundle{};
            if (!local_taps.empty()) {
                collect_local_pp_taps(local_taps, B, local_bundle);
            }
            if (is_tail) {
                const PpTapBundle* tap_out = local_bundle.empty() ? nullptr : &local_bundle;
                bool sent_ok = false;
                if (want_logits) {
                    std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
                    MG_CHECK_HIP(hipMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    sent_ok = pp_comm->send_batch_logits_return(batch.hdr.req_seq, B, (uint32_t)cfg.vocab_size, h_logits.data(), tap_out);
                } else if (tail_sample) {
                    std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
                    MG_CHECK_HIP(hipMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    std::vector<int32_t> toks((size_t)B);
                    for (int b = 0; b < B; ++b) {
                        toks[(size_t)b] = pp_sample_token(
                            h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size,
                            batch.sample_params[(size_t)b], cfg.final_logit_softcapping);
                    }
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, toks.data(), tap_out);
                } else {
                    std::vector<int32_t> toks((size_t)B);
                    MG_CHECK_HIP(hipMemcpyAsync(toks.data(), d_out_ids, toks.size() * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                    MG_CHECK_HIP(hipStreamSynchronize(stream));
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, toks.data(), tap_out);
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_HIP(hipMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
                MG_CHECK_HIP(hipStreamSynchronize(stream));
                if (!pp_comm->send_batch_activations(batch.hdr.req_seq, B, batch.slot_ids.data(),
                                                     batch.positions.data(), batch.hdr.flags, pp_act_buf.data(),
                                                     tail_sample ? batch.sample_params.data() : nullptr,
                                                     batch.tap_layer_ids.empty() ? nullptr : &batch.tap_layer_ids)) {
                    if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                    continue;
                }
                PpTapBundle merged_taps{};
                if (want_logits) {
                    PpBatchLogitsReturnHeader lh{};
                    std::vector<float> h_logits;
                    if (!pp_comm->recv_batch_logits_return(lh, h_logits, &merged_taps)) {
                        if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    merged_taps.append_bundle(local_bundle);
                    if (!pp_comm->send_batch_logits_return(lh.req_seq, lh.batch_size, lh.vocab_size, h_logits.data(),
                                                           merged_taps.empty() ? nullptr : &merged_taps)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                } else {
                    PpBatchTokenReturnHeader th{};
                    std::vector<int32_t> toks;
                    if (!pp_comm->recv_batch_token_return(th, toks, &merged_taps)) {
                        if (!handle_downstream_failure(batch.hdr.req_seq) && !reconnect_upstream()) break;
                        continue;
                    }
                    merged_taps.append_bundle(local_bundle);
                    if (!pp_comm->send_batch_token_return(th.req_seq, th.batch_size, toks.data(),
                                                          merged_taps.empty() ? nullptr : &merged_taps)) {
                        if (!reconnect_upstream()) break;
                        continue;
                    }
                }
            }
        }
    }
}

void MuseGlimmerModel::shutdown_tp_workers() {
    if (tp_size <= 1 || tp_workers_shutdown_) return;
    tp_workers_shutdown_ = true;
    if (tp_rank == 0) {
        try {
            MgTpCmd cmd{};
            cmd.op = MgTpOp::Shutdown;
            tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        } catch (...) {
        }
    }
    tp_comm.shutdown();
}

void MuseGlimmerModel::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    fprintf(stderr, "[warpgrid-tp] MuseGlimmer ROCm TP worker rank %d/%d ready (layers %d-%d)\n",
            tp_rank, tp_size, pp_layer_start, pp_layer_end);
    std::vector<int32_t> tok_buf;
    std::vector<int32_t> slot_buf;
    std::vector<int32_t> pos_buf;
    std::vector<uint16_t> act_buf;
    std::vector<float> dummy_logits;
    for (;;) {
        MgTpCmd cmd{};
        try {
            tp_comm.ctrl.recv_bytes(&cmd, sizeof(cmd));
        } catch (...) {
            break;
        }
        if (cmd.op == MgTpOp::Shutdown) break;
        if (cmd.op == MgTpOp::ResetCache) {
            reset_cache(cmd.slot_id);
        } else if (cmd.op == MgTpOp::RollbackConv) {
            rollback_conv_states(cmd.T, cmd.slot_id);
        } else if (cmd.op == MgTpOp::ForwardGreedy) {
            tok_buf.resize(static_cast<size_t>(std::max(0, cmd.T)));
            if (!tok_buf.empty()) tp_comm.ctrl.recv_bytes(tok_buf.data(), tok_buf.size() * sizeof(int32_t));
            (void)forward_and_greedy_impl(tok_buf.data(), cmd.T, cmd.start_pos, cmd.slot_id);
        } else if (cmd.op == MgTpOp::ForwardLogits) {
            tok_buf.resize(static_cast<size_t>(std::max(0, cmd.T)));
            if (!tok_buf.empty()) tp_comm.ctrl.recv_bytes(tok_buf.data(), tok_buf.size() * sizeof(int32_t));
            forward_logits_impl(tok_buf.data(), cmd.T, cmd.start_pos, dummy_logits, cmd.slot_id);
        } else if (cmd.op == MgTpOp::ForwardSampled) {
            tok_buf.resize(static_cast<size_t>(std::max(0, cmd.T)));
            if (!tok_buf.empty()) tp_comm.ctrl.recv_bytes(tok_buf.data(), tok_buf.size() * sizeof(int32_t));
            PpSamplingParams dummy_sp{};
            (void)forward_and_sample_impl(tok_buf.data(), cmd.T, cmd.start_pos, dummy_sp, cmd.slot_id);
        } else if (cmd.op == MgTpOp::ForwardBatchDecodeGreedy || cmd.op == MgTpOp::ForwardBatchDecodeLogits ||
                   cmd.op == MgTpOp::ForwardBatchDecodeSampled) {
            const int B = std::max(0, cmd.T);
            tok_buf.resize(static_cast<size_t>(B));
            slot_buf.resize(static_cast<size_t>(B));
            pos_buf.resize(static_cast<size_t>(B));
            if (B > 0) {
                tp_comm.ctrl.recv_bytes(tok_buf.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(slot_buf.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(pos_buf.data(), (size_t)B * sizeof(int32_t));
                if (cmd.op == MgTpOp::ForwardBatchDecodeGreedy) {
                    forward_batch_decode_greedy_impl(tok_buf.data(), slot_buf.data(), pos_buf.data(), B, nullptr);
                } else if (cmd.op == MgTpOp::ForwardBatchDecodeSampled) {
                    forward_batch_decode_tail_sampled_impl(tok_buf.data(), slot_buf.data(), pos_buf.data(), B, nullptr, nullptr);
                } else {
                    forward_batch_decode_logits_impl(tok_buf.data(), slot_buf.data(), pos_buf.data(), B, dummy_logits);
                }
            }
        } else if (cmd.op == MgTpOp::PpForwardAct) {
            const bool is_tail = (pp_cfg.role == PpRole::Tail);
            const bool all_logits = (cmd.flags & kPpActFlagAllLogits) != 0u;
            const size_t elems = static_cast<size_t>(std::max(0, cmd.T)) * static_cast<size_t>(cfg.hidden_size);
            act_buf.resize(elems);
            if (elems > 0) tp_comm.ctrl.recv_bytes(act_buf.data(), elems * sizeof(uint16_t));
            MG_CHECK_HIP(hipMemcpyAsync(d_hidden, act_buf.data(), elems * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
            forward_tokens_gpu(cmd.T, cmd.start_pos, cmd.slot_id, false, all_logits,
                               pp_layer_start, pp_layer_end, false, is_tail);
            MG_CHECK_HIP(hipStreamSynchronize(stream));
        } else if (cmd.op == MgTpOp::PpForwardBatchAct) {
            const bool is_tail = (pp_cfg.role == PpRole::Tail);
            const bool want_logits = (cmd.flags & kPpActFlagWantLogits) != 0u;
            const bool tail_sample = (cmd.flags & kPpActFlagTailSample) != 0u;
            const int B = std::max(0, cmd.T);
            slot_buf.resize(static_cast<size_t>(B));
            pos_buf.resize(static_cast<size_t>(B));
            const size_t elems = static_cast<size_t>(B) * static_cast<size_t>(cfg.hidden_size);
            act_buf.resize(elems);
            if (B > 0) {
                tp_comm.ctrl.recv_bytes(slot_buf.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(pos_buf.data(), (size_t)B * sizeof(int32_t));
                tp_comm.ctrl.recv_bytes(act_buf.data(), elems * sizeof(uint16_t));
                MG_CHECK_HIP(hipMemcpyAsync(d_hidden, act_buf.data(), elems * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
                forward_batch_decode_gpu(nullptr, slot_buf.data(), pos_buf.data(), B,
                                         is_tail && !want_logits && !tail_sample, pp_layer_start, pp_layer_end, false, is_tail);
                MG_CHECK_HIP(hipStreamSynchronize(stream));
            }
        } else if (cmd.op == MgTpOp::PpRebalance) {
            pp_apply_rebalanced_range(cmd.start_pos, cmd.slot_id, (cmd.flags & 1u) != 0u);
        }
    }
    shutdown_tp_workers();
}

void MuseGlimmerModel::reset_profile() {
    prof = StageProfile{};
}

void MuseGlimmerModel::print_profile() const {
    if (prof.steps <= 0) return;
    const double n = (double)prof.steps;
    const double tot = prof.embed_ms + prof.norm_ms + prof.qkvg_ms + prof.attn_ms +
                       prof.oproj_ms + prof.mlp_gu_ms + prof.mlp_dn_ms + prof.lm_head_ms;
    printf("[profile] MuseGlimmer ROCm (%d steps, avg %.2f ms/step):\n"
           "  embed=%.2f ms (%.1f%%)  norm=%.2f ms (%.1f%%)  qkvg=%.2f ms (%.1f%%)  attn=%.2f ms (%.1f%%)\n"
           "  oproj=%.2f ms (%.1f%%)  mlp_gu=%.2f ms (%.1f%%)  mlp_dn=%.2f ms (%.1f%%)  lm_head=%.2f ms (%.1f%%)\n",
           prof.steps, tot / n,
           prof.embed_ms / n, 100.0 * prof.embed_ms / std::max(tot, 1e-9),
           prof.norm_ms / n, 100.0 * prof.norm_ms / std::max(tot, 1e-9),
           prof.qkvg_ms / n, 100.0 * prof.qkvg_ms / std::max(tot, 1e-9),
           prof.attn_ms / n, 100.0 * prof.attn_ms / std::max(tot, 1e-9),
           prof.oproj_ms / n, 100.0 * prof.oproj_ms / std::max(tot, 1e-9),
           prof.mlp_gu_ms / n, 100.0 * prof.mlp_gu_ms / std::max(tot, 1e-9),
           prof.mlp_dn_ms / n, 100.0 * prof.mlp_dn_ms / std::max(tot, 1e-9),
           prof.lm_head_ms / n, 100.0 * prof.lm_head_ms / std::max(tot, 1e-9));
}

}
#include "models/muse_glimmer/rocm/vision.hpp"
