#include "models/muse_glimmer/cpu_topk64.hpp"
#include "models/muse_glimmer/cuda/model.hpp"
#include "models/muse_glimmer/slot_state_format.hpp"
#include "hicache_policy.hpp"
#include "cuda/kernels_gguf.cuh"
#include "models/inkling/cuda/kernels.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace ink {

#define MG_CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(_e)); \
    } \
} while (0)

#define MG_CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("cuBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

namespace {

template <typename Body>
bool mg_capture_graph_or_eager(cudaStream_t stream, cudaGraphExec_t* exec_out, Body&& body) {
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    try {
        body();
    } catch (...) {
        cudaGraph_t tmp = nullptr;
        cudaStreamEndCapture(stream, &tmp);
        if (tmp) cudaGraphDestroy(tmp);
        cudaGetLastError();
        return false;
    }
    cudaGraph_t g = nullptr;
    if (cudaStreamEndCapture(stream, &g) != cudaSuccess) {
        if (g) cudaGraphDestroy(g);
        cudaGetLastError();
        return false;
    }
    cudaGraphExec_t e = nullptr;
    if (cudaGraphInstantiate(&e, g, nullptr, nullptr, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaGraphDestroy(g);
        return false;
    }
    cudaGraphDestroy(g);
    *exec_out = e;
    return true;
}

}

MuseGlimmerModel::~MuseGlimmerModel() {
    if (use_batch_prefill) {
        fprintf(stderr,
                "[warpgrid] MuseGlimmer batch_prefill summary: calls=%llu seqs=%llu tokens=%llu packed_projections=%llu nvfp4_layers=%llu\n",
                (unsigned long long)batch_prefill_calls,
                (unsigned long long)batch_prefill_seqs,
                (unsigned long long)batch_prefill_tokens,
                (unsigned long long)packed_prefill_projections,
                (unsigned long long)nvfp4_prefill_layers);
    }
    if (sampler_stats) {
        fprintf(stderr, "[warpgrid] Muse sampler rows=%llu radix=%llu host_fallback=%llu\n",
                (unsigned long long)sampled_rows, (unsigned long long)radix_rows,
                (unsigned long long)host_fallback_rows);
    }
    shutdown_tp_workers();
    destroy_graphs();
    free_vision_runtime_cuda();
    for (auto& kv : fp4_lt_plans) {
        if (kv.second.layoutA) (void)cublasLtMatrixLayoutDestroy(kv.second.layoutA);
        if (kv.second.layoutB) (void)cublasLtMatrixLayoutDestroy(kv.second.layoutB);
        if (kv.second.layoutD) (void)cublasLtMatrixLayoutDestroy(kv.second.layoutD);
    }
    fp4_lt_plans.clear();
    if (fp4_lt_desc) {
        (void)cublasLtMatmulDescDestroy(fp4_lt_desc);
        fp4_lt_desc = nullptr;
    }
    if (cublas_lt) {
        (void)cublasLtDestroy(cublas_lt);
        cublas_lt = nullptr;
    }
    for (void* p : owned_allocs) {
        if (p) (void)cudaFree(p);
    }
    owned_allocs.clear();
    for (void* p : owned_pinned_allocs) {
        if (p) (void)cudaFreeHost(p);
    }
    owned_pinned_allocs.clear();
    if (cublas) {
        (void)cublasDestroy(cublas);
        cublas = nullptr;
    }
    if (stream) {
        (void)cudaStreamDestroy(stream);
        stream = nullptr;
    }
}

void MuseGlimmerModel::destroy_graphs() {
    for (auto& g : decode_graphs) {
        if (g) {
            (void)cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    decode_graphs.clear();
    for (auto& g : batch_decode_graphs) {
        if (g) {
            (void)cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    batch_decode_graphs.clear();
    for (auto& g : batch_decode_logits_graphs) {
        if (g) {
            (void)cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    batch_decode_logits_graphs.clear();
    for (auto& g : batch_decode_cascade_graphs) {
        if (g) {
            (void)cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    batch_decode_cascade_graphs.clear();
    for (auto& g : batch_decode_cascade_logits_graphs) {
        if (g) {
            (void)cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    batch_decode_cascade_logits_graphs.clear();
    for (auto& arr : verify_greedy_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    verify_greedy_graphs.clear();
    for (auto& arr : verify_logits_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    verify_logits_graphs.clear();
    for (auto& arr : prefill_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    prefill_graphs.clear();
    prefill_graph_failed_.clear();
}

void* MuseGlimmerModel::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    MG_CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 16)));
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
    (void)cudaFree(ptr);
}

void MuseGlimmerModel::release_nvfp4_weight(MuseGlimmerNvfp4Weight& w) {
    if (!w.resident_borrowed) gpu_free(w.resident);
    if (!w.nvfp4_borrowed) {
        gpu_free(w.fp4);
        gpu_free(w.sc);
        gpu_free(w.sc_swiz);
    }
    w = MuseGlimmerNvfp4Weight{};
}

void* MuseGlimmerModel::host_pinned_alloc(size_t bytes) {
    void* p = nullptr;
    MG_CHECK_CUDA(cudaMallocHost(&p, std::max<size_t>(bytes, 16)));
    owned_pinned_allocs.push_back(p);
    return p;
}

void MuseGlimmerModel::host_pinned_free(void* ptr) {
    if (!ptr) return;
    auto it = std::find(owned_pinned_allocs.begin(), owned_pinned_allocs.end(), ptr);
    if (it != owned_pinned_allocs.end()) {
        *it = owned_pinned_allocs.back();
        owned_pinned_allocs.pop_back();
    }
    (void)cudaFreeHost(ptr);
}

__nv_bfloat16* MuseGlimmerModel::load_bf16_tensor(const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("Expected BF16 tensor for " + name + ", got " + info.dtype);
    }
    std::vector<uint8_t> h_buf(info.nbytes);
    st.read_into(name, h_buf.data(), h_buf.size());
    auto* d_ptr = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(h_buf.size()));
    MG_CHECK_CUDA(cudaMemcpy(d_ptr, h_buf.data(), h_buf.size(), cudaMemcpyHostToDevice));
    weight_bytes_total_ += h_buf.size();
    return d_ptr;
}

MuseGlimmerNvfp4Weight MuseGlimmerModel::load_nvfp4_tensor(
    const std::string& prefix, int N, int K, bool need_swiz, bool pad_n_128) {
    return load_nvfp4_tensor_sharded(prefix, N, K, 0, N, 0, K, need_swiz, pad_n_128);
}

MuseGlimmerNvfp4Weight MuseGlimmerModel::load_nvfp4_tensor_sharded(
    const std::string& prefix, int full_N, int full_K,
    int row_start, int local_N, int col_start, int local_K, bool need_swiz, bool pad_n_128) {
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
    if (row_start < 0 || local_N <= 0 || row_start + local_N > full_N ||
        col_start < 0 || local_K <= 0 || col_start + local_K > full_K) {
        throw std::runtime_error("NVFP4 shard bounds out of range for " + prefix);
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
    if (h_w_full.size() < static_cast<size_t>(full_N) * full_w_row ||
        h_sc_full.size() < static_cast<size_t>(full_N) * full_sc_row) {
        throw std::runtime_error("NVFP4 tensor size smaller than expected for " + prefix);
    }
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

    const bool do_pad = pad_n_128 && need_swiz && use_nvfp4_tc_prefill && ((local_K % 64) == 0);
    const int eff_N = do_pad ? muse_glimmer_pad_n_128(local_N) : local_N;
    w.N_pad = eff_N;
    const size_t alloc_w_bytes = static_cast<size_t>(eff_N) * loc_w_row;
    const size_t alloc_sc_bytes = static_cast<size_t>(eff_N) * loc_sc_row;

    w.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(alloc_w_bytes));
    if (alloc_w_bytes > w_bytes) {
        MG_CHECK_CUDA(cudaMemset(w.fp4 + w_bytes, 0, alloc_w_bytes - w_bytes));
    }
    MG_CHECK_CUDA(cudaMemcpy(w.fp4, w_src, w_bytes, cudaMemcpyHostToDevice));

    w.sc = reinterpret_cast<uint8_t*>(gpu_alloc(alloc_sc_bytes));
    if (alloc_sc_bytes > sc_bytes) {
        MG_CHECK_CUDA(cudaMemset(w.sc + sc_bytes, 0, alloc_sc_bytes - sc_bytes));
    }
    MG_CHECK_CUDA(cudaMemcpy(w.sc, sc_src, sc_bytes, cudaMemcpyHostToDevice));

    if (need_swiz && use_nvfp4_tc_prefill && (eff_N % 128) == 0 && (local_K % 64) == 0) {
        w.sc_swiz = reinterpret_cast<uint8_t*>(gpu_alloc(alloc_sc_bytes));
        launch_mg_swizzle_nvfp4_scales(w.sc, w.sc_swiz, eff_N, local_K >> 4, stream);
    }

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
    const std::string is_name = prefix + ".input_scale";
    if (st.has(is_name)) {
        const auto& isi = st.info(is_name);
        if (isi.dtype == "F32" && isi.nbytes >= sizeof(float)) {
            st.read_into(is_name, &w.input_scale, sizeof(float));
        } else if (isi.dtype == "BF16" && isi.nbytes >= sizeof(uint16_t)) {
            uint16_t u16 = 0;
            st.read_into(is_name, &u16, sizeof(uint16_t));
            uint32_t bits = (uint32_t)u16 << 16;
            std::memcpy(&w.input_scale, &bits, sizeof(float));
        } else if (isi.dtype == "F16" && isi.nbytes >= sizeof(uint16_t)) {
            uint16_t u16 = 0;
            st.read_into(is_name, &u16, sizeof(uint16_t));
            __half h;
            std::memcpy(&h, &u16, sizeof(uint16_t));
            w.input_scale = __half2float(h);
        }
        if (!(w.input_scale > 0.0f) || !std::isfinite(w.input_scale)) {
            w.input_scale = 0.0f;
        } else {
            w4a4_input_scale_count_++;
        }
    }
    weight_bytes_total_ += w_bytes + sc_bytes;
    return w;
}

void MuseGlimmerModel::load_nvfp4_qkvg_fused_sharded(
    const std::string& lp, int full_Qdim, int full_KVdim, int D,
    int q_row_start, int Qdim, int kv_row_start, int KVdim,
    MuseGlimmerLayerWeightsCuda& lw) {
    const MuseGlimmerFusedQkvgLayout layout = muse_glimmer_fused_qkvg_layout(Qdim, KVdim, D);
    if (layout.N_total <= 0) {
        throw std::runtime_error("Invalid dimensions for fused QKVG NVFP4 weight");
    }
    MuseGlimmerNvfp4Weight qkvg{};
    qkvg.N = layout.N_total;
    qkvg.N_pad = layout.N_total;
    qkvg.K = D;
    qkvg.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_fp4_bytes));
    qkvg.sc = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_sc_bytes));
    qkvg.sc_swiz = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_sc_bytes));
    qkvg.nvfp4_borrowed = false;

    const size_t w_row = static_cast<size_t>(D) >> 1;
    const size_t sc_row = static_cast<size_t>(D) >> 4;
    auto load_slice = [&](const std::string& prefix, int full_N, int row_start, int local_N,
                          size_t fp4_off, size_t sc_off, MuseGlimmerNvfp4Weight& dst) {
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
        if (row_start < 0 || local_N <= 0 || row_start + local_N > full_N) {
            throw std::runtime_error("NVFP4 fused QKVG shard bounds out of range for " + prefix);
        }
        std::vector<uint8_t> h_w_full(wi.nbytes);
        st.read_into(w_name, h_w_full.data(), h_w_full.size());
        std::vector<uint8_t> h_sc_full(sci.nbytes);
        st.read_into(sc_name, h_sc_full.data(), h_sc_full.size());
        if (h_w_full.size() < static_cast<size_t>(full_N) * w_row ||
            h_sc_full.size() < static_cast<size_t>(full_N) * sc_row) {
            throw std::runtime_error("NVFP4 tensor size smaller than expected for " + prefix);
        }
        const size_t w_bytes = static_cast<size_t>(local_N) * w_row;
        const size_t sc_bytes = static_cast<size_t>(local_N) * sc_row;
        const uint8_t* w_src = h_w_full.data() + static_cast<size_t>(row_start) * w_row;
        const uint8_t* sc_src = h_sc_full.data() + static_cast<size_t>(row_start) * sc_row;

        MG_CHECK_CUDA(cudaMemcpy(qkvg.fp4 + fp4_off, w_src, w_bytes, cudaMemcpyHostToDevice));
        MG_CHECK_CUDA(cudaMemcpy(qkvg.sc + sc_off, sc_src, sc_bytes, cudaMemcpyHostToDevice));

        dst = MuseGlimmerNvfp4Weight{};
        dst.fp4 = qkvg.fp4 + fp4_off;
        dst.sc = qkvg.sc + sc_off;
        dst.sc_swiz = qkvg.sc_swiz + sc_off;
        dst.N = local_N;
        dst.N_pad = local_N;
        dst.K = D;
        dst.nvfp4_borrowed = true;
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
        const std::string is_name = prefix + ".input_scale";
        if (st.has(is_name)) {
            const auto& isi = st.info(is_name);
            if (isi.dtype == "F32" && isi.nbytes >= sizeof(float)) {
                st.read_into(is_name, &dst.input_scale, sizeof(float));
            } else if (isi.dtype == "BF16" && isi.nbytes >= sizeof(uint16_t)) {
                uint16_t u16 = 0;
                st.read_into(is_name, &u16, sizeof(uint16_t));
                uint32_t bits = (uint32_t)u16 << 16;
                std::memcpy(&dst.input_scale, &bits, sizeof(float));
            } else if (isi.dtype == "F16" && isi.nbytes >= sizeof(uint16_t)) {
                uint16_t u16 = 0;
                st.read_into(is_name, &u16, sizeof(uint16_t));
                __half h;
                std::memcpy(&h, &u16, sizeof(uint16_t));
                dst.input_scale = __half2float(h);
            }
            if (!(dst.input_scale > 0.0f) || !std::isfinite(dst.input_scale)) {
                dst.input_scale = 0.0f;
            } else {
                w4a4_input_scale_count_++;
            }
        }
        weight_bytes_total_ += w_bytes + sc_bytes;
    };

    load_slice(lp + ".self_attn.q_proj", full_Qdim, q_row_start, Qdim,
               layout.q_fp4_off, layout.q_sc_off, lw.q_proj);
    load_slice(lp + ".self_attn.k_proj", full_KVdim, kv_row_start, KVdim,
               layout.k_fp4_off, layout.k_sc_off, lw.k_proj);
    load_slice(lp + ".self_attn.v_proj", full_KVdim, kv_row_start, KVdim,
               layout.v_fp4_off, layout.v_sc_off, lw.v_proj);
    load_slice(lp + ".self_attn.gate_proj", full_Qdim, q_row_start, Qdim,
               layout.g_fp4_off, layout.g_sc_off, lw.gate_proj);

    launch_mg_swizzle_nvfp4_scales(qkvg.sc, qkvg.sc_swiz, layout.N_total, D >> 4, stream);
    qkvg.global_scale = muse_glimmer_fused_qkvg_alpha_ref(
        lw.q_proj.global_scale, lw.k_proj.global_scale,
        lw.v_proj.global_scale, lw.gate_proj.global_scale);
    qkvg.input_scale = std::max(
        std::max(lw.q_proj.input_scale, lw.k_proj.input_scale),
        std::max(lw.v_proj.input_scale, lw.gate_proj.input_scale));
    lw.qkvg_proj = qkvg;
}

void MuseGlimmerModel::load_nvfp4_gate_up_fused_sharded(
    const std::string& lp, int full_I, int D, int inter_row_start, int I,
    MuseGlimmerLayerWeightsCuda& lw) {
    const MuseGlimmerFusedGateUpLayout layout = muse_glimmer_fused_gate_up_layout(I, D);
    if (layout.N_total <= 0) {
        throw std::runtime_error("Invalid dimensions for fused gate_up NVFP4 weight");
    }
    MuseGlimmerNvfp4Weight gu{};
    gu.N = layout.N_total;
    gu.N_pad = layout.N_total;
    gu.K = D;
    gu.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_fp4_bytes));
    gu.sc = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_sc_bytes));
    gu.sc_swiz = reinterpret_cast<uint8_t*>(gpu_alloc(layout.total_sc_bytes));
    gu.nvfp4_borrowed = false;

    const size_t w_row = static_cast<size_t>(D) >> 1;
    const size_t sc_row = static_cast<size_t>(D) >> 4;
    auto load_slice = [&](const std::string& prefix, size_t fp4_off, size_t sc_off, MuseGlimmerNvfp4Weight& dst) {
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
        if (inter_row_start < 0 || I <= 0 || inter_row_start + I > full_I) {
            throw std::runtime_error("NVFP4 fused gate_up shard bounds out of range for " + prefix);
        }
        std::vector<uint8_t> h_w_full(wi.nbytes);
        st.read_into(w_name, h_w_full.data(), h_w_full.size());
        std::vector<uint8_t> h_sc_full(sci.nbytes);
        st.read_into(sc_name, h_sc_full.data(), h_sc_full.size());
        if (h_w_full.size() < static_cast<size_t>(full_I) * w_row ||
            h_sc_full.size() < static_cast<size_t>(full_I) * sc_row) {
            throw std::runtime_error("NVFP4 tensor size smaller than expected for " + prefix);
        }
        const size_t w_bytes = static_cast<size_t>(I) * w_row;
        const size_t sc_bytes = static_cast<size_t>(I) * sc_row;
        const uint8_t* w_src = h_w_full.data() + static_cast<size_t>(inter_row_start) * w_row;
        const uint8_t* sc_src = h_sc_full.data() + static_cast<size_t>(inter_row_start) * sc_row;

        MG_CHECK_CUDA(cudaMemcpy(gu.fp4 + fp4_off, w_src, w_bytes, cudaMemcpyHostToDevice));
        MG_CHECK_CUDA(cudaMemcpy(gu.sc + sc_off, sc_src, sc_bytes, cudaMemcpyHostToDevice));

        dst = MuseGlimmerNvfp4Weight{};
        dst.fp4 = gu.fp4 + fp4_off;
        dst.sc = gu.sc + sc_off;
        dst.sc_swiz = gu.sc_swiz + sc_off;
        dst.N = I;
        dst.N_pad = I;
        dst.K = D;
        dst.nvfp4_borrowed = true;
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
        const std::string is_name = prefix + ".input_scale";
        if (st.has(is_name)) {
            const auto& isi = st.info(is_name);
            if (isi.dtype == "F32" && isi.nbytes >= sizeof(float)) {
                st.read_into(is_name, &dst.input_scale, sizeof(float));
            } else if (isi.dtype == "BF16" && isi.nbytes >= sizeof(uint16_t)) {
                uint16_t u16 = 0;
                st.read_into(is_name, &u16, sizeof(uint16_t));
                uint32_t bits = (uint32_t)u16 << 16;
                std::memcpy(&dst.input_scale, &bits, sizeof(float));
            } else if (isi.dtype == "F16" && isi.nbytes >= sizeof(uint16_t)) {
                uint16_t u16 = 0;
                st.read_into(is_name, &u16, sizeof(uint16_t));
                __half h;
                std::memcpy(&h, &u16, sizeof(uint16_t));
                dst.input_scale = __half2float(h);
            }
            if (!(dst.input_scale > 0.0f) || !std::isfinite(dst.input_scale)) {
                dst.input_scale = 0.0f;
            } else {
                w4a4_input_scale_count_++;
            }
        }
        weight_bytes_total_ += w_bytes + sc_bytes;
    };

    load_slice(lp + ".mlp.gate_proj", layout.gate_fp4_off, layout.gate_sc_off, lw.mlp_gate_proj);
    load_slice(lp + ".mlp.up_proj", layout.up_fp4_off, layout.up_sc_off, lw.mlp_up_proj);

    launch_mg_swizzle_nvfp4_scales(gu.sc, gu.sc_swiz, layout.N_total, D >> 4, stream);
    gu.global_scale = muse_glimmer_fused_pair_alpha_ref(
        lw.mlp_gate_proj.global_scale, lw.mlp_up_proj.global_scale);
    gu.input_scale = std::max(lw.mlp_gate_proj.input_scale, lw.mlp_up_proj.input_scale);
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
    MG_CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    MG_CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    gpu_name_ = prop.name;
    vram_total_mib_ = (double)prop.totalGlobalMem / (1024.0 * 1024.0);
    unified_memory_ = (prop.integrated != 0);
    sm_count_ = (prop.multiProcessorCount > 0) ? prop.multiProcessorCount : 188;
    has_blackwell_tc = (prop.major >= 10);
    has_sm120_tc = (prop.major >= 12);
    use_nvfp4_tc_prefill = has_blackwell_tc;
    use_nvfp4_tc_attn = has_blackwell_tc;
    if (const char* ev = std::getenv("WARPGRID_MG_NVFP4_TC_PREFILL"); ev) {
        use_nvfp4_tc_prefill = has_blackwell_tc && (std::atoi(ev) != 0);
    }
    if (const char* ev = std::getenv("WARPGRID_MG_NVFP4_TC_ATTN"); ev) {
        use_nvfp4_tc_attn = use_nvfp4_tc_prefill && (std::atoi(ev) != 0);
    } else {
        use_nvfp4_tc_attn = use_nvfp4_tc_prefill;
    }
    decode_lt_min_b = 8;
    decode_lt_down = use_nvfp4_tc_prefill;
    decode_lt_o = use_nvfp4_tc_attn;
    decode_lt_gateup = use_nvfp4_tc_prefill;
    decode_lt_qkvg_min_b = 16;
    decode_lt_lm_head_min_b = 4;
    const char* radix = std::getenv("WARPGRID_MG_RADIX_SAMPLER");
    const char* stats = std::getenv("WARPGRID_MG_SAMPLER_STATS");
    radix_sampler = radix && std::strcmp(radix, "1") == 0;
    radix_splitv = radix_sampler && muse_glimmer_parse_radix_splitv(std::getenv("WARPGRID_MG_RADIX_SPLITV"));
    sampler_stats = stats && std::strcmp(stats, "1") == 0;
    sampled_rows = radix_rows = host_fallback_rows = 0;
    use_cascade_prefix = true;
    if (const char* ev = std::getenv("WARPGRID_MG_DECODE_LT_MIN_B"); ev) {
        decode_lt_min_b = std::atoi(ev);
    }
    if (const char* ev = std::getenv("WARPGRID_MG_DECODE_LT_DOWN"); ev) {
        decode_lt_down = use_nvfp4_tc_prefill && (std::atoi(ev) != 0);
    }
    if (const char* ev = std::getenv("WARPGRID_MG_DECODE_LT_O"); ev) {
        decode_lt_o = use_nvfp4_tc_attn && (std::atoi(ev) != 0);
    }
    if (const char* ev = std::getenv("WARPGRID_MG_DECODE_LT_GATEUP"); ev) {
        decode_lt_gateup = use_nvfp4_tc_prefill && (std::atoi(ev) != 0);
    }
    if (const char* ev = std::getenv("WARPGRID_MG_DECODE_LT_QKVG_MIN_B"); ev) {
        decode_lt_qkvg_min_b = std::atoi(ev);
    }
    use_batch_prefill = false;
    batch_prefill_mode = MgBatchPrefillMode::Off;
    batch_prefill_calls = 0;
    packed_prefill_projections = 0;
    nvfp4_prefill_layers = 0;
    const char* cold = std::getenv("WARPGRID_MG_COLD_SLOTS");
    cold_slots = cold && std::strcmp(cold, "1") == 0;
    const char* pack = std::getenv("WARPGRID_MG_PREFILL_BF16_PACK");
    pack_bf16_prefill = pack && std::strcmp(pack, "1") == 0;
    batch_prefill_seqs = 0;
    batch_prefill_tokens = 0;
    batch_prefill_mode = mg_parse_batch_prefill_mode(std::getenv("WARPGRID_MG_BATCH_PREFILL"));
    use_batch_prefill = (batch_prefill_mode != MgBatchPrefillMode::Off);
    use_prefill_ragged = use_batch_prefill &&
                         muse_glimmer_parse_prefill_ragged(std::getenv("WARPGRID_MG_PREFILL_RAGGED"));
    decode_lt_lm_head_min_b = muse_glimmer_parse_decode_lt_lm_head_min_b(
        std::getenv("WARPGRID_MG_DECODE_LT_LM_HEAD_MIN_B"), 4);
    if (const char* ev = std::getenv("WARPGRID_MG_CASCADE_PREFIX"); ev) {
        use_cascade_prefix = (std::atoi(ev) != 0);
    }
    if (const char* ev = std::getenv("WARPGRID_MG_KV_INT2"); ev) {
        kv_int2 = (std::atoi(ev) != 0);
    }
    if (kv_int2 && cfg.head_dim != 128) {
        kv_int2 = false;
    }
    coal256_pipe_mode = muse_glimmer_parse_coal256_pipe_mode(std::getenv("WARPGRID_MG_COAL256_PIPE"));
    use_coal256_v2 = muse_glimmer_parse_coal256_v2(std::getenv("WARPGRID_MG_COAL256_V2"));
    use_coal256_v3 = muse_glimmer_parse_coal256_v3(std::getenv("WARPGRID_MG_COAL256_V3"));
    use_gate_up_sk2 = muse_glimmer_parse_gate_up_sk2(std::getenv("WARPGRID_MG_GATE_UP_SK2"));
    ffn_w4a4_tc_mode = has_sm120_tc ? muse_glimmer_parse_ffn_w4a4_tc_mode(std::getenv("WARPGRID_MG_FFN_W4A4_TC")) : 0;
    use_ffn_w4a4_tc = (ffn_w4a4_tc_mode > 0);
    w4a4_act_scale_mode = muse_glimmer_parse_w4a4_act_scale_mode(std::getenv("WARPGRID_MG_W4A4_ACT_SCALE"));
    batch_decode_fast_mode = muse_glimmer_parse_batch_decode_fast(std::getenv("WARPGRID_MG_BATCH_DECODE_FAST"));
    batch_attn_fast_mode = muse_glimmer_parse_batch_attn_fast_mode(std::getenv("WARPGRID_MG_BATCH_ATTN_FAST"));
    verify_fast_epilogue_mode = muse_glimmer_parse_verify_fast_epilogue_mode(
        std::getenv("WARPGRID_MG_VERIFY_FAST_EPILOGUE"));
    use_vcap_dense_prior = muse_glimmer_parse_vcap_dense_prior(
        std::getenv("WARPGRID_MG_VCAP_DENSE_PRIOR"));
    verify_splitk_tc_splits = muse_glimmer_parse_verify_splitk_tc_splits(
        std::getenv("WARPGRID_MG_VERIFY_SPLITK_TC"));
    use_verify_argmax_par = muse_glimmer_parse_verify_argmax_par(
        std::getenv("WARPGRID_MG_VERIFY_ARGMAX_PAR"));
    use_df2_fast_commit = muse_glimmer_parse_df2_fast_commit(
        std::getenv("WARPGRID_MG_DF2_FAST_COMMIT"));
    t1_exact = muse_glimmer_t1_exact_from_env();
    prefill_fast_mode = muse_glimmer_parse_prefill_fast_mode(std::getenv("WARPGRID_MG_PREFILL_FAST"));
    long_prefill_opts_ = muse_glimmer_long_prefill_opts_from_env(prefill_fast_mode);
    prefill_cpu_topk64_ = long_prefill_opts_.prefill_cpu_topk64;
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
    if (kv_dtype != GqaKvDtype::BF16 && pp_cfg.enabled()) {
        fprintf(stderr, "[warpgrid] Note: --kv-dtype %s is not enabled with CUDA pipeline parallelism; using BF16 KV\n",
                gqa_kv_dtype_name(kv_dtype));
        kv_dtype = GqaKvDtype::BF16;
    }
    if (kv_dtype != GqaKvDtype::BF16) {
        kv_int2 = false;
        use_cascade_prefix = false;
    }

    MG_CHECK_CUDA(cudaStreamCreate(&stream));
    MG_CHECK_CUBLAS(cublasCreate(&cublas));
    MG_CHECK_CUBLAS(cublasSetStream(cublas, stream));
    if (use_nvfp4_tc_prefill) {
        MG_CHECK_CUBLAS(cublasLtCreate(&cublas_lt));
        MG_CHECK_CUBLAS(cublasLtMatmulDescCreate(&fp4_lt_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_lt_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_lt_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_lt_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)));
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(fp4_lt_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)));
        lt_workspace_bytes_ = long_prefill_opts_.lt_autotune ? kLtAutotuneWorkspaceBytes : kLtWorkspaceBytes;
        d_lt_workspace = gpu_alloc(lt_workspace_bytes_);
    }

    st.open(model_dir);

    const std::string lm_prefix = st.has("model.language_model.embed_tokens.weight")
                                      ? "model.language_model"
                                      : "model";

    const MuseGlimmerTpPlan tp_plan = MuseGlimmerTpPlan::make(cfg, tp_size, tp_rank);
    tp_q_heads_ = tp_plan.q_heads;
    tp_q_head_start_ = tp_plan.q_head_start;
    tp_kv_heads_ = tp_plan.kv_heads;
    tp_kv_head_start_ = tp_plan.kv_head_start;
    tp_inter_local_ = tp_plan.inter_local;
    tp_inter_start_ = tp_plan.inter_start;
    if (kv_int2 && (pp_cfg.enabled() || !muse_glimmer_use_gqa_splitk_attn(1, tp_q_heads_, tp_kv_heads_, cfg.head_dim))) {
        kv_int2 = false;
    }
    const bool has_spec = (!dflash2_dir.empty() || spec_ngram || draft_k > 0);
    if (tp_size > 1) {
        if (pp_cfg.enabled() && has_spec) {
            throw std::runtime_error("MuseGlimmer PP + TP > 1 does not support speculative decoding (--dflash2 / --spec-ngram / --draft-k)");
        }
        tp_comm.init(tp_size, tp_rank, tp_master);
        bool rdma_graph_ok = false;
#ifdef WARPGRID_USE_IBVERBS
        rdma_graph_ok = (tp_size == 2 && !pp_cfg.enabled() && tp_comm.rdma.active());
#endif
        if (!rdma_graph_ok) {
            use_cuda_graph = false;
        }
        if (tp_rank > 0) {
            dflash2_dir.clear();
            spec_ngram = false;
            draft_k = 0;
        }
    }

    const int D = cfg.hidden_size;
    const int full_I = cfg.intermediate_size;
    const int full_Qdim = cfg.num_attention_heads * cfg.head_dim;
    const int full_KVdim = cfg.num_key_value_heads * cfg.head_dim;
    const int I = tp_inter_local_;
    const int Qdim = tp_q_heads_ * cfg.head_dim;
    const int KVdim = tp_kv_heads_ * cfg.head_dim;

    const int swa_slack = 8192;
    const int sliding_kv_cap = std::min(max_seq_len, cfg.sliding_window + std::max(max_batch_tokens, swa_slack));
    inplace_max_trunc_ = (sliding_kv_cap >= max_seq_len) ? max_seq_len : std::max(0, sliding_kv_cap - cfg.sliding_window);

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

    max_batch_rows_ = pp_cfg.enabled()
        ? std::min(kPpMaxBatchSize, std::max(max_slots * 16, 64))
        : (has_spec ? std::max(max_slots, std::min(kPpMaxBatchSize, std::max(max_slots * 16, 64)))
                    : std::max(max_slots, 16));
    if (tp_size > 1) {
        int32_t synced_batch_rows = max_batch_rows_;
        if (tp_rank == 0) {
            tp_comm.ctrl.broadcast_bytes(&synced_batch_rows, sizeof(synced_batch_rows));
        } else {
            tp_comm.ctrl.recv_bytes(&synced_batch_rows, sizeof(synced_batch_rows));
            if (synced_batch_rows >= max_slots) {
                max_batch_rows_ = synced_batch_rows;
            }
        }
    }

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
        use_cuda_graph = false;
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
        (void)cudaMemGetInfo(&local_free_b, &local_total_b);
        const int est_max_L = max_batch_rows_;
        const int est_max_T = ((std::max(max_batch_tokens, est_max_L) + 15) / 16) * 16;
        const bool est_load_all = (pp_cfg.role == PpRole::Head && pp_cfg.local_fallback);
        const uint64_t embed_b = (pp_cfg.role == PpRole::Head)
            ? (((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) : 0ull;
        const uint64_t lm_b = (pp_cfg.role == PpRole::Tail || pp_cfg.role == PpRole::Worker || est_load_all ||
                               (pp_cfg.role == PpRole::Head && !dflash2_dir.empty()))
            ? ((((uint64_t)cfg.vocab_size * (uint64_t)D * 9ull) / 16ull) + (uint64_t)D * 2ull) : 0ull;
        const uint64_t act_b = (uint64_t)est_max_T *
            (uint64_t)(3 * D + 3 * Qdim + 2 * KVdim + 3 * I) * sizeof(__nv_bfloat16);
        const uint64_t deq_b = (uint64_t)std::max(I, D) * (uint64_t)std::max(I, D) * sizeof(__nv_bfloat16);
        const uint64_t log_b = (uint64_t)est_max_L * (uint64_t)cfg.vocab_size * sizeof(float);
        const uint64_t df2_b = (pp_cfg.role == PpRole::Head && !dflash2_dir.empty())
            ? ((5ull * (3ull * (uint64_t)Qdim * (uint64_t)D + 2ull * (uint64_t)KVdim * (uint64_t)D +
                        3ull * (uint64_t)I * (uint64_t)D) * 9ull) / 16ull +
               (5ull * (uint64_t)D * (uint64_t)D * 9ull) / 16ull +
               5ull * (uint64_t)max_slots * 2048ull * (uint64_t)KVdim * 4ull +
               5ull * (uint64_t)est_max_T * (uint64_t)D * sizeof(__nv_bfloat16))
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
                PpBackendId::Cuda, pp_cfg.auto_layers, pp_cfg.tp_size, pp_cfg.total_mem_bytes);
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
    const int max_T = ((std::max(max_batch_tokens, max_L) + 15) / 16) * 16;
    aux_stride = max_T;
    d_tokens = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_T * sizeof(int32_t)));
    d_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_real_T = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_out_ids = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_L * sizeof(int32_t)));
    d_hidden = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__nv_bfloat16)));
    d_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__nv_bfloat16)));
    d_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__nv_bfloat16)));
    d_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)KVdim * sizeof(__nv_bfloat16)));
    d_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)KVdim * sizeof(__nv_bfloat16)));
    d_gate = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__nv_bfloat16)));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)Qdim * sizeof(__nv_bfloat16)));
    d_sub_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)D * sizeof(__nv_bfloat16)));
    d_mlp_gate_up = reinterpret_cast<__nv_bfloat16*>(
        gpu_alloc((size_t)2 * (size_t)max_T * (size_t)I * sizeof(__nv_bfloat16)));
    d_mlp_gate = d_mlp_gate_up;
    d_mlp_up = d_mlp_gate_up + (size_t)max_T * (size_t)I;
    d_mlp_act = reinterpret_cast<__nv_bfloat16*>(gpu_alloc((size_t)max_T * (size_t)I * sizeof(__nv_bfloat16)));

    const size_t max_w_elems = (size_t)std::max(I, D) * (size_t)std::max(I, D);
    d_dequant_scratch = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(max_w_elems * sizeof(__nv_bfloat16)));
    if (use_nvfp4_tc_prefill) {
        const int max_T_s = ((max_T + 127) / 128) * 128;
        const int max_K = std::max(I, std::max(D, Qdim));
        d_act_fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_T * (size_t)(max_K >> 1)));
        d_act_sc_swiz = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)max_T_s * (size_t)(max_K >> 4)));
        if (lm_head.sc_swiz && lm_head.N_pad > 0) {
            lm_head_bf16_max_m_ = ((std::max(16, max_slots) + 15) / 16) * 16;
            d_lm_head_bf16 = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc((size_t)lm_head_bf16_max_m_ * (size_t)lm_head.N_pad * sizeof(__nv_bfloat16)));
        }
    }
    d_logits_f32 = reinterpret_cast<float*>(gpu_alloc((size_t)max_L * (size_t)cfg.vocab_size * sizeof(float)));

    d_batch_positions = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_L * sizeof(int32_t)));
    if (!pp_cfg.enabled()) {
        d_batch_slots = reinterpret_cast<int32_t*>(gpu_alloc((size_t)max_L * sizeof(int32_t)));
        d_common_prefix_len = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        h_common_prefix_len_pinned = reinterpret_cast<int32_t*>(host_pinned_alloc(sizeof(int32_t)));
        *h_common_prefix_len_pinned = 0;
        MG_CHECK_CUDA(cudaMemsetAsync(d_common_prefix_len, 0, sizeof(int32_t), stream));
        const size_t total_slot_layer_ptrs = (size_t)max_slots * (size_t)cfg.num_hidden_layers;
        d_slot_k_ptrs = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(total_slot_layer_ptrs * sizeof(__nv_bfloat16*)));
        d_slot_v_ptrs = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(total_slot_layer_ptrs * sizeof(__nv_bfloat16*)));
        {
            std::vector<__nv_bfloat16*> h_sk(total_slot_layer_ptrs, nullptr);
            std::vector<__nv_bfloat16*> h_sv(total_slot_layer_ptrs, nullptr);
            for (int s = 0; s < max_slots; ++s) {
                for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                    const size_t idx = (size_t)s * (size_t)cfg.num_hidden_layers + (size_t)l;
                    if (s < (int)slots.size() && l < (int)slots[s].k_caches.size()) {
                        h_sk[idx] = slots[s].k_caches[l];
                        h_sv[idx] = slots[s].v_caches[l];
                    }
                }
            }
            MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_k_ptrs, h_sk.data(), total_slot_layer_ptrs * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_v_ptrs, h_sv.data(), total_slot_layer_ptrs * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice, stream));
            if (kv_int2) {
                d_slot_k_i2_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(total_slot_layer_ptrs * sizeof(uint8_t*)));
                d_slot_v_i2_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(total_slot_layer_ptrs * sizeof(uint8_t*)));
                d_slot_k_sc_ptrs = reinterpret_cast<__half**>(gpu_alloc(total_slot_layer_ptrs * sizeof(__half*)));
                d_slot_v_sc_ptrs = reinterpret_cast<__half**>(gpu_alloc(total_slot_layer_ptrs * sizeof(__half*)));
                d_slot_mu_k_ptrs = reinterpret_cast<__half**>(gpu_alloc(total_slot_layer_ptrs * sizeof(__half*)));
                std::vector<uint8_t*> h_ki2(total_slot_layer_ptrs, nullptr);
                std::vector<uint8_t*> h_vi2(total_slot_layer_ptrs, nullptr);
                std::vector<__half*> h_ksc(total_slot_layer_ptrs, nullptr);
                std::vector<__half*> h_vsc(total_slot_layer_ptrs, nullptr);
                std::vector<__half*> h_muk(total_slot_layer_ptrs, nullptr);
                for (int s = 0; s < max_slots; ++s) {
                    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                        const size_t idx = (size_t)s * (size_t)cfg.num_hidden_layers + (size_t)l;
                        if (s < (int)slots.size() && l < (int)slots[s].k_i2_caches.size()) {
                            h_ki2[idx] = slots[s].k_i2_caches[l];
                            h_vi2[idx] = slots[s].v_i2_caches[l];
                            h_ksc[idx] = slots[s].k_sc_caches[l];
                            h_vsc[idx] = slots[s].v_sc_caches[l];
                            h_muk[idx] = slots[s].mu_k_caches[l];
                        }
                    }
                }
                MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_k_i2_ptrs, h_ki2.data(), total_slot_layer_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_v_i2_ptrs, h_vi2.data(), total_slot_layer_ptrs * sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));
                MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_k_sc_ptrs, h_ksc.data(), total_slot_layer_ptrs * sizeof(__half*), cudaMemcpyHostToDevice, stream));
                MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_v_sc_ptrs, h_vsc.data(), total_slot_layer_ptrs * sizeof(__half*), cudaMemcpyHostToDevice, stream));
                MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_mu_k_ptrs, h_muk.data(), total_slot_layer_ptrs * sizeof(__half*), cudaMemcpyHostToDevice, stream));
                const size_t batch_ptrs = (size_t)cfg.num_hidden_layers * (size_t)max_L;
                d_batch_k_i2_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(batch_ptrs * sizeof(uint8_t*)));
                d_batch_v_i2_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(batch_ptrs * sizeof(uint8_t*)));
                d_batch_k_sc_ptrs = reinterpret_cast<__half**>(gpu_alloc(batch_ptrs * sizeof(__half*)));
                d_batch_v_sc_ptrs = reinterpret_cast<__half**>(gpu_alloc(batch_ptrs * sizeof(__half*)));
                d_batch_mu_k_ptrs = reinterpret_cast<__half**>(gpu_alloc(batch_ptrs * sizeof(__half*)));
            }
            if (kv_dtype == GqaKvDtype::FP8) {
                d_slot_fp8_slots = reinterpret_cast<GqaFp8KvSlot*>(gpu_alloc(total_slot_layer_ptrs * sizeof(GqaFp8KvSlot)));
                std::vector<GqaFp8KvSlot> h_sfp8(total_slot_layer_ptrs);
                for (int s = 0; s < max_slots; ++s) {
                    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                        const size_t idx = (size_t)s * (size_t)cfg.num_hidden_layers + (size_t)l;
                        if (s < (int)slots.size() && l < (int)slots[s].fp8_slots.size()) {
                            h_sfp8[idx] = slots[s].fp8_slots[l];
                        }
                    }
                }
                MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_fp8_slots, h_sfp8.data(), total_slot_layer_ptrs * sizeof(GqaFp8KvSlot), cudaMemcpyHostToDevice, stream));
                const size_t batch_ptrs = (size_t)cfg.num_hidden_layers * (size_t)max_L;
                d_batch_fp8_slots = reinterpret_cast<GqaFp8KvSlot*>(gpu_alloc(batch_ptrs * sizeof(GqaFp8KvSlot)));
            } else if (kv_dtype == GqaKvDtype::INT4_BMS) {
                d_slot_sealkv_slots = reinterpret_cast<GqaSealKvSlot*>(gpu_alloc(total_slot_layer_ptrs * sizeof(GqaSealKvSlot)));
                std::vector<GqaSealKvSlot> h_sskv(total_slot_layer_ptrs);
                for (int s = 0; s < max_slots; ++s) {
                    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
                        const size_t idx = (size_t)s * (size_t)cfg.num_hidden_layers + (size_t)l;
                        if (s < (int)slots.size() && l < (int)slots[s].sealkv_slots.size()) {
                            h_sskv[idx] = slots[s].sealkv_slots[l];
                        }
                    }
                }
                MG_CHECK_CUDA(cudaMemcpyAsync(d_slot_sealkv_slots, h_sskv.data(), total_slot_layer_ptrs * sizeof(GqaSealKvSlot), cudaMemcpyHostToDevice, stream));
                const size_t batch_ptrs = (size_t)cfg.num_hidden_layers * (size_t)max_L;
                d_batch_sealkv_slots = reinterpret_cast<GqaSealKvSlot*>(gpu_alloc(batch_ptrs * sizeof(GqaSealKvSlot)));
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
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        }
    }
    d_batch_k_ptrs = reinterpret_cast<__nv_bfloat16**>(
        gpu_alloc((size_t)cfg.num_hidden_layers * (size_t)max_L * sizeof(__nv_bfloat16*)));
    d_batch_v_ptrs = reinterpret_cast<__nv_bfloat16**>(
        gpu_alloc((size_t)cfg.num_hidden_layers * (size_t)max_L * sizeof(__nv_bfloat16*)));
    h_batch_k_ptrs.resize((size_t)cfg.num_hidden_layers * (size_t)max_L);
    h_batch_v_ptrs.resize((size_t)cfg.num_hidden_layers * (size_t)max_L);

    if (!pp_cfg.enabled()) {
        d_sample_params = reinterpret_cast<MgSampleRowParams*>(gpu_alloc((size_t)max_slots * sizeof(MgSampleRowParams)));
        dry_buf_cap_ = (size_t)std::max(max_slots * 32, 1024);
        d_dry_toks = reinterpret_cast<int32_t*>(gpu_alloc(dry_buf_cap_ * sizeof(int32_t)));
        d_dry_vals = reinterpret_cast<float*>(gpu_alloc(dry_buf_cap_ * sizeof(float)));

        h_tokens_pinned = reinterpret_cast<int32_t*>(host_pinned_alloc((size_t)max_L * sizeof(int32_t)));
        h_slots_pinned = reinterpret_cast<int32_t*>(host_pinned_alloc((size_t)max_L * sizeof(int32_t)));
        h_positions_pinned = reinterpret_cast<int32_t*>(host_pinned_alloc((size_t)max_L * sizeof(int32_t)));
        h_out_ids_pinned = reinterpret_cast<int32_t*>(host_pinned_alloc((size_t)max_slots * sizeof(int32_t)));
        if (use_df2_fast_commit) {
            h_verify_out_pinned = reinterpret_cast<int32_t*>(host_pinned_alloc((size_t)max_L * sizeof(int32_t)));
        }
        if (spec_pend) {
            d_pend_scalars = reinterpret_cast<PendVerifyScalar*>(gpu_alloc(kPendPinnedBufferBytes));
            h_pend_scalars_pinned = reinterpret_cast<PendVerifyScalar*>(host_pinned_alloc(kPendPinnedBufferBytes));
        }
        h_sample_params_pinned = reinterpret_cast<MgSampleRowParams*>(host_pinned_alloc((size_t)max_slots * sizeof(MgSampleRowParams)));
        h_dry_toks_pinned = reinterpret_cast<int32_t*>(host_pinned_alloc(dry_buf_cap_ * sizeof(int32_t)));
        h_dry_vals_pinned = reinterpret_cast<float*>(host_pinned_alloc(dry_buf_cap_ * sizeof(float)));
    }
    if (use_coal256_v2 || use_coal256_v3 || use_ffn_w4a4_tc || batch_decode_fast_mode > 0) {
        const size_t max_sk_n = (size_t)std::max(8192, std::max(D, 2 * Qdim + 2 * KVdim));
        tc_splitk_scratch_floats_ = 4u * 16u * max_sk_n;
    } else {
        tc_splitk_scratch_floats_ = 2u * 16u * 8192u;
    }
    d_tc_splitk_scratch = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * tc_splitk_scratch_floats_));
    if (use_coal256_v2 || use_coal256_v3 || batch_decode_fast_mode > 0) {
        d_a_half_scaled = reinterpret_cast<__half*>(
            gpu_alloc(sizeof(__half) * 16u * (size_t)std::max(D, Qdim)));
        d_mlp_half_scaled = reinterpret_cast<__half*>(
            gpu_alloc(sizeof(__half) * 16u * (size_t)I));
    }
    if (use_ffn_w4a4_tc) {
        d_ffn_x_fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(16u * (size_t)(D >> 1)));
        d_ffn_x_sc = reinterpret_cast<uint8_t*>(gpu_alloc(16u * (size_t)(D >> 4)));
        d_ffn_act_fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(16u * (size_t)(I >> 1)));
        d_ffn_act_sc = reinterpret_cast<uint8_t*>(gpu_alloc(16u * (size_t)(I >> 4)));
        d_w4a4_row_inv_alpha_a = reinterpret_cast<float*>(gpu_alloc(16u * sizeof(float)));
        d_w4a4_row_inv_alpha_b = reinterpret_cast<float*>(gpu_alloc(16u * sizeof(float)));
    }
    if ((use_gate_up_sk2 && (use_coal256_v2 || use_coal256_v3 || use_ffn_w4a4_tc)) || batch_decode_fast_mode > 0) {
        gate_up_splitk_floats_ = 4u * 16u * (size_t)I;
        d_gate_up_splitk = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * gate_up_splitk_floats_));
    }
    if (verify_fast_epilogue_mode > 0 || batch_decode_fast_mode > 0 || use_prefill_ragged ||
        prefill_fast_mode > 0 || long_prefill_opts_.any_enabled()) {
        if (cfg.head_dim == 128 && cfg.rope_theta > 0.0f) {
            const int half = cfg.head_dim >> 1;
            std::vector<float> h_inv((size_t)half);
            for (int d = 0; d < half; ++d) {
                h_inv[(size_t)d] = static_cast<float>(
                    1.0 / std::pow((double)cfg.rope_theta, (double)(2 * d) / (double)cfg.head_dim));
            }
            d_rope_inv_freq = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)half));
            MG_CHECK_CUDA(cudaMemcpy(
                d_rope_inv_freq, h_inv.data(), sizeof(float) * (size_t)half, cudaMemcpyHostToDevice));
            rope_inv_freq_theta_ = cfg.rope_theta;
        }
    }
    if (verify_fast_epilogue_mode > 0 || batch_decode_fast_mode > 0) {
        const size_t lm_blocks_v = (size_t)((cfg.vocab_size + 47) / 48);
        d_lm_argmax_part_v = reinterpret_cast<float*>(gpu_alloc(16u * lm_blocks_v * sizeof(float)));
        d_lm_argmax_part_i = reinterpret_cast<int32_t*>(gpu_alloc(16u * lm_blocks_v * sizeof(int32_t)));
    }
    if (batch_decode_fast_mode >= 3 || use_prefill_ragged || use_coal256_v3 ||
        prefill_fast_mode > 0 || long_prefill_opts_.prefill_attn_fused_quant ||
        long_prefill_opts_.prefill_fa2_v2_mode > 0) {
        launch_mg_init_v3_carveout();
    }
    if (radix_splitv && !pp_cfg.enabled()) {
        const int sv_rows = std::max(16, max_slots);
        sample_splitv_scratch_.max_B = sv_rows;
        const size_t cand_elems = (size_t)sv_rows *
                                  (size_t)MgSampleSplitvScratch::kSplits *
                                  (size_t)MgSampleSplitvScratch::kPerSplitK;
        sample_splitv_scratch_.cand_v = reinterpret_cast<float*>(gpu_alloc(cand_elems * sizeof(float)));
        sample_splitv_scratch_.cand_i = reinterpret_cast<int32_t*>(gpu_alloc(cand_elems * sizeof(int32_t)));
        sample_splitv_scratch_.meta = reinterpret_cast<MgSampleSplitvMeta*>(
            gpu_alloc((size_t)sv_rows * (size_t)MgSampleSplitvScratch::kSplits * sizeof(MgSampleSplitvMeta)));
    }
    if (use_prefill_ragged && !pp_cfg.enabled()) {
        const int pf_max_k = std::max(16, max_slots);
        d_pf_tok_off = reinterpret_cast<int32_t*>(gpu_alloc((size_t)(3 * pf_max_k) * sizeof(int32_t)));
        d_pf_lens = d_pf_tok_off + pf_max_k;
        d_pf_start_pos = d_pf_tok_off + 2 * pf_max_k;
        h_pf_meta_pinned = reinterpret_cast<int32_t*>(host_pinned_alloc((size_t)(3 * pf_max_k) * sizeof(int32_t)));
        pf_tile_meta_cap_ = ((max_T + 63) / 64) + pf_max_k;
        d_pf_tile_meta = reinterpret_cast<int2*>(gpu_alloc((size_t)pf_tile_meta_cap_ * sizeof(int2)));
        h_pf_tile_meta_pinned = reinterpret_cast<int2*>(host_pinned_alloc((size_t)pf_tile_meta_cap_ * sizeof(int2)));
    }
    if (t1_exact.argmax_par) {
        d_t1_argmax_v = reinterpret_cast<float*>(gpu_alloc((size_t)kMgT1ArgmaxSplits * sizeof(float)));
        d_t1_argmax_i = reinterpret_cast<int32_t*>(gpu_alloc((size_t)kMgT1ArgmaxSplits * sizeof(int32_t)));
    }
    if (use_verify_argmax_par) {
        verify_argmax_max_rows = std::max(16, max_L);
        const size_t n_part = (size_t)verify_argmax_max_rows * (size_t)kMgVerifyArgmaxSplits;
        d_verify_argmax_v = reinterpret_cast<float*>(gpu_alloc(n_part * sizeof(float)));
        d_verify_argmax_i = reinterpret_cast<int32_t*>(gpu_alloc(n_part * sizeof(int32_t)));
    }
    attn_splitk.max_rows = std::max(kMgAttnSplitkMaxT, max_slots);
    attn_splitk.max_Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    attn_splitk.max_splits = muse_glimmer_cuda_attn_splitk_max_splits(t1_exact.attn_fast);
    const size_t attn_ml_elems = (size_t)attn_splitk.max_rows * (size_t)attn_splitk.max_Hq * (size_t)attn_splitk.max_splits;
    attn_splitk.m = reinterpret_cast<float*>(gpu_alloc(attn_ml_elems * sizeof(float)));
    attn_splitk.l = reinterpret_cast<float*>(gpu_alloc(attn_ml_elems * sizeof(float)));
    attn_splitk.o = reinterpret_cast<float*>(gpu_alloc(attn_ml_elems * (size_t)cfg.head_dim * sizeof(float)));
    d_sampled_summaries = reinterpret_cast<SampledRowSummary*>(
        gpu_alloc((size_t)kSampledVerifyMaxRows * sizeof(SampledRowSummary)));
    d_sampled_cands = reinterpret_cast<SampledCand*>(
        gpu_alloc((size_t)kSampledVerifyMaxRows * (size_t)kSampledVerifyMaxCand * sizeof(SampledCand)));
    h_sampled_sums_pin = reinterpret_cast<SampledRowSummary*>(
        host_pinned_alloc((size_t)kSampledVerifyMaxRows * sizeof(SampledRowSummary)));
    h_sampled_cands_pin = reinterpret_cast<SampledCand*>(
        host_pinned_alloc((size_t)kSampledVerifyMaxRows * (size_t)kSampledVerifyMaxCand * sizeof(SampledCand)));
    d_sampled_dry_entries = reinterpret_cast<SparseDryEntry*>(
        gpu_alloc((size_t)kSampledVerifyMaxRows * 256u * sizeof(SparseDryEntry)));
    d_sampled_dry_offsets = reinterpret_cast<int32_t*>(
        gpu_alloc((size_t)(kSampledVerifyMaxRows + 1) * sizeof(int32_t)));
    decode_graphs.assign(max_slots, nullptr);
    batch_decode_graphs.assign(max_slots + 1, nullptr);
    batch_decode_logits_graphs.assign(max_slots + 1, nullptr);
    batch_decode_cascade_graphs.assign(max_slots + 1, nullptr);
    batch_decode_cascade_logits_graphs.assign(max_slots + 1, nullptr);
    verify_greedy_graphs.assign(max_slots, {});
    verify_logits_graphs.assign(max_slots, {});
    prefill_graphs.assign(max_slots, {});
    prefill_graph_failed_.assign(max_slots, {false, false, false});
    slot_ngram_hist.assign(max_slots, {});
    slot_ngram_gate.assign(max_slots, {});
    slot_ngram_pre_verify_len.assign(max_slots, 0);
    if (const char* ev = std::getenv("WARPGRID_DISABLE_CUDA_GRAPH"); ev && std::atoi(ev) != 0) {
        use_cuda_graph = false;
    }

    if (kvqsa_cfg.enabled()) {
        use_cuda_graph = false;
        auto qsa_layers = load_kvqsa_weights(kvqsa_cfg.dir, cfg, kvqsa_cfg);
        const int r = kvqsa_cfg.effective_ratio();
        const int max_blocks = (max_seq_len + r - 1) / r;
        const int idx_heads = kvqsa_cfg.idx_heads;
        const int idx_dim = kvqsa_cfg.idx_dim;
        kvqsa_max_blocks_ = max_blocks;
        kvqsa_snap_valid_.assign((size_t)max_slots, false);
        d_kvqsa_q = reinterpret_cast<__nv_bfloat16*>(
            gpu_alloc(16ull * (size_t)(idx_heads * idx_dim) * sizeof(__nv_bfloat16)));
        d_kvqsa_k = reinterpret_cast<__nv_bfloat16*>(
            gpu_alloc((size_t)max_T * (size_t)idx_dim * sizeof(__nv_bfloat16)));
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
            const size_t qb = qlw.q_proj_bf16.size() * sizeof(__nv_bfloat16);
            const size_t kb = qlw.k_proj_bf16.size() * sizeof(__nv_bfloat16);
            const size_t nb = qlw.q_norm_bf16.size() * sizeof(__nv_bfloat16);
            lw.kvqsa_q_proj = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(qb));
            lw.kvqsa_k_proj = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kb));
            lw.kvqsa_q_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(nb));
            lw.kvqsa_k_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(nb));
            MG_CHECK_CUDA(cudaMemcpy(lw.kvqsa_q_proj, qlw.q_proj_bf16.data(), qb, cudaMemcpyHostToDevice));
            MG_CHECK_CUDA(cudaMemcpy(lw.kvqsa_k_proj, qlw.k_proj_bf16.data(), kb, cudaMemcpyHostToDevice));
            MG_CHECK_CUDA(cudaMemcpy(lw.kvqsa_q_norm, qlw.q_norm_bf16.data(), nb, cudaMemcpyHostToDevice));
            MG_CHECK_CUDA(cudaMemcpy(lw.kvqsa_k_norm, qlw.k_norm_bf16.data(), nb, cudaMemcpyHostToDevice));
            weight_bytes_total_ += qb + kb + 2u * nb;
            const size_t tail_b = (size_t)r * (size_t)idx_dim * sizeof(__nv_bfloat16);
            const size_t blk_b = (size_t)max_blocks * (size_t)idx_dim * sizeof(__nv_bfloat16);
            const size_t snap_b = 16ull * tail_b;
            for (int s = 0; s < max_slots; ++s) {
                slots[s].kvqsa_k_tails[(size_t)qlw.layer_idx] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(tail_b));
                slots[s].kvqsa_blk_caches[(size_t)qlw.layer_idx] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(blk_b));
                slots[s].kvqsa_tail_snaps[(size_t)qlw.layer_idx] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(snap_b));
                MG_CHECK_CUDA(cudaMemset(slots[s].kvqsa_k_tails[(size_t)qlw.layer_idx], 0, tail_b));
                MG_CHECK_CUDA(cudaMemset(slots[s].kvqsa_blk_caches[(size_t)qlw.layer_idx], 0, blk_b));
                kv_bytes_total_ += tail_b + blk_b;
            }
            lw.has_kvqsa = true;
        }
        kvqsa_loaded_ = true;
    } else if (block_sparse_cfg.enabled) {
        use_cuda_graph = false;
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
        const size_t blk_b = (size_t)max_blocks * (size_t)tp_kv_heads_ * (size_t)cfg.head_dim * sizeof(__nv_bfloat16);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (cfg.is_sliding(l) || !cfg.is_nope(l)) continue;
            auto& lw = layers[(size_t)l];
            if (!lw.input_layernorm) continue;
            for (int s = 0; s < max_slots; ++s) {
                slots[s].bsa_blk_k[(size_t)l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(blk_b));
                MG_CHECK_CUDA(cudaMemset(slots[s].bsa_blk_k[(size_t)l], 0, blk_b));
                kv_bytes_total_ += blk_b;
            }
            lw.has_bsa = true;
            ++n_bsa_layers;
        }
        bsa_loaded_ = (n_bsa_layers > 0);
        fprintf(stderr, "[MuseGlimmer-CUDA] Training-free block-sparse attention enabled: %zu global NoPE layers, block_size=%d, topk=%d, sink=%d, local=%d\n",
                n_bsa_layers, bs, block_sparse_cfg.effective_top_k_blocks(),
                block_sparse_cfg.effective_sink_blocks(), block_sparse_cfg.effective_local_blocks());
    }

    if (!dflash2_dir.empty()) {
        df2.load(
            dflash2_dir,
            embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
            lm_head.fp4, lm_head.sc, lm_head.global_scale,
            cfg.vocab_size, cfg.output_multiplier, logit_softcap_, cfg.rms_norm_eps,
            cublas, stream, max_batch_tokens, max_slots, model_dir + "/tokenizer.json", max_seq_len);
        df2.use_cuda_graph = use_cuda_graph;
        const int n_taps = (int)df2.target_layer_ids.size();
        d_aux_taps = reinterpret_cast<__nv_bfloat16*>(
            gpu_alloc(sizeof(__nv_bfloat16) * (size_t)n_taps * (size_t)aux_stride * (size_t)D));
        df2_tap_layers_0based.clear();
        for (int lid_1b : df2.target_layer_ids) {
            const int idx0 = muse_glimmer_dflash2_tap_layer_idx(lid_1b);
            if (idx0 >= 0) df2_tap_layers_0based.push_back(static_cast<uint16_t>(idx0));
        }
        df2_precommitted_len.assign((size_t)max_slots, 0);
        draft_k = muse_glimmer_default_draft_k(draft_k, df2.block_size);
    }

    load_vision_cuda(model_dir);

    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    if (pp_cfg.enabled()) {
        pp_act_buf.resize((size_t)max_T * (size_t)D);
    }
    // Expand the same unscaled weights as the BF16 scratch path, once.
    // Each allocation is independently releasable with its NVFP4 weight.
    const char* resident_mib = std::getenv("WARPGRID_MG_PREFILL_RESIDENT_MIB");
    if (resident_mib && tp_size == 1 && !pp_cfg.enabled() && !df2.loaded &&
        mg_prefill_cache_supported(kv_int2, kvqsa_loaded_ || bsa_loaded_)) {
        size_t available = 0, total = 0;
        MG_CHECK_CUDA(cudaMemGetInfo(&available, &total));
        const size_t budget = mg_resident_bytes(resident_mib, available);
        resident_budget_bytes = budget;
        size_t used = 0;
        int count = 0;
        auto alloc_resident = [&](MuseGlimmerNvfp4Weight* w) {
            if (!w->fp4 || !w->sc || w->resident || w->N <= 0 || w->K <= 0) return;
            const size_t bytes = size_t(w->N) * w->K * sizeof(__nv_bfloat16);
            if (bytes > budget - used) return;
            w->resident = static_cast<__nv_bfloat16*>(gpu_alloc(bytes));
            launch_mg_dequant_nvfp4_to_bf16(w->fp4, w->sc, 1.0f, w->resident, w->N, w->K, stream);
            used += bytes;
            ++count;
        };
        if (batch_prefill_mode == MgBatchPrefillMode::Nvfp4Ffn) {
            // Hybrid FFN-only NVFP4 prefill: prioritize attention projections across all layers
            // (~8.25 GiB across 52 layers); concatenate [q; k; v; gate] into ONE contiguous
            // resident BF16 matrix (ZERO extra VRAM) for single-GEMM QKVG prefill!
            for (auto& layer : layers) {
                auto& wq = layer.q_proj;
                auto& wk = layer.k_proj;
                auto& wv = layer.v_proj;
                auto& wg = layer.gate_proj;
                const bool can_fuse_qkvg =
                    wq.fp4 && wq.sc && !wq.resident &&
                    wk.fp4 && wk.sc && !wk.resident &&
                    wv.fp4 && wv.sc && !wv.resident &&
                    wg.fp4 && wg.sc && !wg.resident &&
                    wq.K == D && wk.K == D && wv.K == D && wg.K == D &&
                    (wq.N & 7) == 0 && (wk.N & 7) == 0 && (wv.N & 7) == 0 && (wg.N & 7) == 0;
                const size_t qkvg_N = (size_t)wq.N + (size_t)wk.N + (size_t)wv.N + (size_t)wg.N;
                const size_t qkvg_bytes = qkvg_N * (size_t)D * sizeof(__nv_bfloat16);
                if (can_fuse_qkvg && qkvg_bytes <= budget - used) {
                    __nv_bfloat16* buf = static_cast<__nv_bfloat16*>(gpu_alloc(qkvg_bytes));
                    layer.qkvg_resident = buf;
                    size_t row_off = 0;
                    for (auto* w : {&wq, &wk, &wv, &wg}) {
                        w->resident = buf + row_off * (size_t)D;
                        w->resident_borrowed = true;
                        launch_mg_dequant_nvfp4_to_bf16(w->fp4, w->sc, 1.0f, w->resident, w->N, w->K, stream);
                        row_off += (size_t)w->N;
                    }
                    used += qkvg_bytes;
                    count += 4;
                } else {
                    for (auto* w : {&wq, &wk, &wv, &wg}) {
                        alloc_resident(w);
                    }
                }
                alloc_resident(&layer.o_proj);
            }
        } else {
            for (auto& layer : layers) {
                for (auto* w : {&layer.mlp_gate_proj, &layer.mlp_up_proj, &layer.mlp_down_proj,
                                &layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.gate_proj, &layer.o_proj}) {
                    alloc_resident(w);
                }
            }
        }
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        weight_bytes_total_ += used;
        fprintf(stderr, "[warpgrid] Muse resident BF16 projections=%d bytes=%zu budget=%zu\n",
                count, used, budget);
    }
    model_load_s_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    bool rdma_on = false;
#ifdef WARPGRID_USE_IBVERBS
    rdma_on = (tp_size == 2 && tp_comm.rdma.active());
#endif
    fprintf(stderr,
            "[warpgrid] MuseGlimmer CUDA loaded on %s (tp=%d/%d, rdma=%s): %d layers (%d sliding/%d full), D=%d, I=%d, "
            "vision=%s, weights=%.2f GiB, KV=%.2f GiB [%s] (%d slots, max_seq=%d), load=%.2fs, cuda_graph=%s, nvfp4_tc=%s, batch_prefill=%s\n",
            gpu_name_.c_str(), tp_rank, tp_size, rdma_on ? "ON" : "OFF",
            cfg.num_hidden_layers, cfg.num_sliding_layers(), cfg.num_full_layers(),
            D, I, vis.loaded ? "on" : "off", (double)weight_bytes_total_ / (1024.0 * 1024.0 * 1024.0),
            (double)kv_bytes_total_ / (1024.0 * 1024.0 * 1024.0),
            kv_int2 ? "PinForge-INT2" : gqa_kv_dtype_label(kv_dtype),
            max_slots, max_seq_len, model_load_s_, use_cuda_graph ? "ON" : "OFF",
            use_nvfp4_tc_prefill ? (use_nvfp4_tc_attn ? "ALL" : "MLP") : "OFF",
            batch_prefill_enabled()
                ? (batch_prefill_mode == MgBatchPrefillMode::Nvfp4Ffn ? "ON(NVFP4_FFN)" :
                   batch_prefill_mode == MgBatchPrefillMode::PackedNvfp4 ? "ON(NVFP4)" :
                   pack_bf16_prefill ? "ON(EXACT+BF16_PACK)" : "ON(EXACT)")
                : "OFF");
    if (prefill_fast_mode > 0 && tp_rank == 0) {
        h_logits_pinned_ = reinterpret_cast<float*>(
            host_pinned_alloc((size_t)cfg.vocab_size * sizeof(float)));
    }
    if (prefill_fast_mode >= 3 && !pp_cfg.enabled()) {
        h_prefill_tokens_pinned_ = reinterpret_cast<int32_t*>(
            host_pinned_alloc(256u * sizeof(int32_t)));
        h_prefill_meta_pinned_ = reinterpret_cast<int32_t*>(
            host_pinned_alloc(2u * sizeof(int32_t)));
    }
    if (coal256_pipe_mode > 0 || use_coal256_v2 || use_coal256_v3 || use_gate_up_sk2 || use_ffn_w4a4_tc ||
        batch_decode_fast_mode > 0 || batch_attn_fast_mode > 0 ||
        radix_splitv || use_prefill_ragged ||
        verify_fast_epilogue_mode > 0 || use_vcap_dense_prior ||
        verify_splitk_tc_splits > 0 ||
        use_verify_argmax_par || use_df2_fast_commit || t1_exact.any_enabled() ||
        prefill_cpu_topk64_ || prefill_fast_mode > 0 || long_prefill_opts_.any_enabled() ||
        decode_lt_lm_head_min_b != 4) {
        fprintf(stderr,
                "[warpgrid] MuseGlimmer C1 opt-in stack (SMs=%d): coal256_pipe=%d, coal256_v2=%d, coal256_v3=%d, "
                "gate_up_sk2=%d, ffn_w4a4_tc=%d(act_scale=%d,loaded_is=%d), batch_decode_fast=%d, batch_attn_fast=%d, "
                "radix_splitv=%d, prefill_ragged=%d, "
                "verify_fast_epilogue=%d, vcap_dense_prior=%d, verify_splitk_tc=%d, "
                "verify_argmax_par=%d, df2_fast_commit=%d, decode_lt_lm_head_min_b=%d, "
                "t1_attn_fast=%d, t1_gemv_fast=%d, t1_argmax_par=%d, prefill_cpu_topk64=%d, prefill_gpu_sample=%d, prefill_fast=%d, "
                "swiz_fast=%d, mlp_slice=%d, fused_qkvg=%d, last_layer_m1=%d, attn_fused_quant=%d, fa2_v2=%d, "
                "lt_autotune=%d, qkvg_zero_copy_g=%d, fused_gate_up=%d, qkvg_inplace_q=%d\n",
                sm_count_, coal256_pipe_mode, use_coal256_v2 ? 1 : 0, use_coal256_v3 ? 1 : 0,
                use_gate_up_sk2 ? 1 : 0, ffn_w4a4_tc_mode, w4a4_act_scale_mode, w4a4_input_scale_count_,
                batch_decode_fast_mode, batch_attn_fast_mode,
                radix_splitv ? 1 : 0, use_prefill_ragged ? 1 : 0,
                verify_fast_epilogue_mode, use_vcap_dense_prior ? 1 : 0,
                verify_splitk_tc_splits,
                use_verify_argmax_par ? 1 : 0, use_df2_fast_commit ? 1 : 0, decode_lt_lm_head_min_b,
                t1_exact.attn_fast, t1_exact.gemv_fast, t1_exact.argmax_par ? 1 : 0,
                prefill_cpu_topk64_ ? 1 : 0, long_prefill_opts_.prefill_gpu_sample ? 1 : 0, prefill_fast_mode,
                long_prefill_opts_.swiz_fast ? 1 : 0, long_prefill_opts_.mlp_slice,
                long_prefill_opts_.fused_qkvg ? 1 : 0, long_prefill_opts_.last_layer_m1 ? 1 : 0,
                long_prefill_opts_.prefill_attn_fused_quant ? 1 : 0,
                long_prefill_opts_.prefill_fa2_v2_mode,
                long_prefill_opts_.lt_autotune_level,
                long_prefill_opts_.qkvg_zero_copy_g ? 1 : 0,
                long_prefill_opts_.fused_gate_up ? 1 : 0,
                long_prefill_opts_.qkvg_inplace_q ? 1 : 0);
    }
}

void MuseGlimmerModel::fill_runtime_profile(RuntimeProfile& p) const {
    if (kv_int2) {
        p.kv_format = "PinForge-INT2";
        p.kv_compression_ratio = 512.0 / 68.0;
        p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads * 68.0;
    } else if (kv_dtype != GqaKvDtype::BF16) {
        p.kv_format = gqa_kv_dtype_label(kv_dtype);
        p.kv_compression_ratio = gqa_kv_compression_ratio(kv_dtype, cfg.head_dim);
        p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads *
                               ((double)cfg.head_dim * 4.0 / p.kv_compression_ratio);
    } else {
        p.kv_format = kvqsa_loaded_ ? "BF16+KVQSA" : (bsa_loaded_ ? "BF16+BSA" : "BF16");
        p.kv_compression_ratio = 1.0;
        p.kv_bytes_per_token = (double)cfg.num_full_layers() * (double)cfg.num_key_value_heads *
                               (double)cfg.head_dim * 2.0 * 2.0;
    }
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
    const char* tag = "muse_glimmer_cuda_slot_v1";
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
        lay.layer_uses_pinforge[(size_t)l] = ((size_t)l < sl.k_i2_caches.size() && sl.k_i2_caches[(size_t)l] != nullptr);
    }
    const size_t total = mg_slot_state_compute_bytes(lay, valid_len);
    if (total == 0) return false;

    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
        MG_CHECK_CUDA(cudaMemcpy(out.data() + off, p + r0 * row_bytes, first * row_bytes, cudaMemcpyDeviceToHost));
        off += first * row_bytes;
        if (first < count) {
            const size_t rem = count - first;
            MG_CHECK_CUDA(cudaMemcpy(out.data() + off, p, rem * row_bytes, cudaMemcpyDeviceToHost));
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
            copy_ring_d2h(sl.k_i2_caches[(size_t)l], start, rows, cap, i2_row_bytes);
            copy_ring_d2h(sl.v_i2_caches[(size_t)l], start, rows, cap, i2_row_bytes);
            copy_ring_d2h(sl.k_sc_caches[(size_t)l], start, rows, cap, sc_row_bytes);
            copy_ring_d2h(sl.v_sc_caches[(size_t)l], start, rows, cap, sc_row_bytes);
            MG_CHECK_CUDA(cudaMemcpy(out.data() + off, sl.mu_k_caches[(size_t)l], mu_bytes, cudaMemcpyDeviceToHost));
            off += mu_bytes;
        } else {
            if (!sl.k_caches[(size_t)l] || !sl.v_caches[(size_t)l]) return false;
            copy_ring_d2h(sl.k_caches[(size_t)l], start, rows, cap, kv_row_bytes);
            copy_ring_d2h(sl.v_caches[(size_t)l], start, rows, cap, kv_row_bytes);
            if (lay.kvqsa_enabled && lay.layer_has_kvqsa[(size_t)l]) {
                const size_t tb = (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                const size_t n_blks = std::min((size_t)lay.kvqsa_max_blocks, (size_t)(valid_len / lay.kvqsa_ratio));
                const size_t bb = n_blks * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                MG_CHECK_CUDA(cudaMemcpy(out.data() + off, sl.kvqsa_k_tails[(size_t)l], tb, cudaMemcpyDeviceToHost));
                off += tb;
                if (bb > 0) {
                    MG_CHECK_CUDA(cudaMemcpy(out.data() + off, sl.kvqsa_blk_caches[(size_t)l], bb, cudaMemcpyDeviceToHost));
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
        lay.layer_uses_pinforge[(size_t)l] = ((size_t)l < sl.k_i2_caches.size() && sl.k_i2_caches[(size_t)l] != nullptr);
    }
    if (!mg_validate_slot_state(lay, valid_len, in)) return false;

    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    size_t off = sizeof(MuseGlimmerSlotStateHeader);

    auto copy_ring_h2d = [&](void* dev_base, size_t start_pos, size_t count, size_t cap, size_t row_bytes) {
        if (count == 0 || row_bytes == 0 || cap == 0) return;
        uint8_t* p = reinterpret_cast<uint8_t*>(dev_base);
        const size_t r0 = start_pos % cap;
        const size_t first = std::min(count, cap - r0);
        MG_CHECK_CUDA(cudaMemcpyAsync(p + r0 * row_bytes, in.data() + off, first * row_bytes, cudaMemcpyHostToDevice, stream));
        off += first * row_bytes;
        if (first < count) {
            const size_t rem = count - first;
            MG_CHECK_CUDA(cudaMemcpyAsync(p, in.data() + off, rem * row_bytes, cudaMemcpyHostToDevice, stream));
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
            copy_ring_h2d(sl.k_i2_caches[(size_t)l], start, rows, cap, i2_row_bytes);
            copy_ring_h2d(sl.v_i2_caches[(size_t)l], start, rows, cap, i2_row_bytes);
            copy_ring_h2d(sl.k_sc_caches[(size_t)l], start, rows, cap, sc_row_bytes);
            copy_ring_h2d(sl.v_sc_caches[(size_t)l], start, rows, cap, sc_row_bytes);
            MG_CHECK_CUDA(cudaMemcpyAsync(sl.mu_k_caches[(size_t)l], in.data() + off, mu_bytes, cudaMemcpyHostToDevice, stream));
            off += mu_bytes;
        } else {
            if (!sl.k_caches[(size_t)l] || !sl.v_caches[(size_t)l]) return false;
            copy_ring_h2d(sl.k_caches[(size_t)l], start, rows, cap, kv_row_bytes);
            copy_ring_h2d(sl.v_caches[(size_t)l], start, rows, cap, kv_row_bytes);
            if (lay.kvqsa_enabled && lay.layer_has_kvqsa[(size_t)l]) {
                const size_t tb = (size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                const size_t n_blks = std::min((size_t)lay.kvqsa_max_blocks, (size_t)(valid_len / lay.kvqsa_ratio));
                const size_t bb = n_blks * (size_t)lay.kvqsa_idx_dim * sizeof(uint16_t);
                MG_CHECK_CUDA(cudaMemcpyAsync(sl.kvqsa_k_tails[(size_t)l], in.data() + off, tb, cudaMemcpyHostToDevice, stream));
                off += tb;
                if (bb > 0) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(sl.kvqsa_blk_caches[(size_t)l], in.data() + off, bb, cudaMemcpyHostToDevice, stream));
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
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    clear_slot_vision(slot_id);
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
        lm_head = load_nvfp4_tensor("lm_head", cfg.vocab_size, cfg.hidden_size, use_nvfp4_tc_prefill, use_nvfp4_tc_prefill);
        final_norm = load_bf16_tensor(lm_prefix_ + ".norm.weight");
    }

    if ((int)layers.size() < cfg.num_hidden_layers) {
        layers.resize(cfg.num_hidden_layers);
    }
    if ((int)slots.size() < max_slots) {
        slots.resize(max_slots);
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            gpu_free(lw.qkvg_resident);
            lw.qkvg_resident = nullptr;
            release_nvfp4_weight(lw.o_proj);
            release_nvfp4_weight(lw.mlp_gate_proj);
            release_nvfp4_weight(lw.mlp_up_proj);
            release_nvfp4_weight(lw.mlp_gate_up_proj);
            release_nvfp4_weight(lw.mlp_down_proj);
        }
        for (int s = 0; s < max_slots; ++s) {
            if (l < (int)slots[s].k_caches.size() && (slots[s].k_caches[l] || slots[s].v_caches[l])) {
                const size_t bytes = (size_t)lw.kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
                gpu_free(slots[s].k_caches[l]);
                gpu_free(slots[s].v_caches[l]);
                slots[s].k_caches[l] = nullptr;
                slots[s].v_caches[l] = nullptr;
                if (kv_bytes_total_ >= bytes * 2u) kv_bytes_total_ -= bytes * 2u;
                else kv_bytes_total_ = 0;
            }
            if (l < (int)slots[s].fp8_slots.size() && slots[s].fp8_slots[l].active()) {
                const int Hkv_loc = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
                const size_t qbytes = gqa_kv_bytes_per_slot(GqaKvDtype::FP8, lw.kv_cap, Hkv_loc, cfg.head_dim);
                auto& fs = slots[s].fp8_slots[l];
                gpu_free(fs.k_fp8);
                gpu_free(fs.v_fp8);
                gpu_free(fs.k_scale);
                gpu_free(fs.v_scale);
                fs = GqaFp8KvSlot{};
                if (kv_bytes_total_ >= qbytes) kv_bytes_total_ -= qbytes;
                else kv_bytes_total_ = 0;
            }
            if (l < (int)slots[s].sealkv_slots.size() && slots[s].sealkv_slots[l].active()) {
                const int Hkv_loc = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
                const size_t qbytes = gqa_kv_bytes_per_slot(GqaKvDtype::INT4_BMS, lw.kv_cap, Hkv_loc, cfg.head_dim);
                auto& ss = slots[s].sealkv_slots[l];
                gpu_free(ss.k_i4);
                gpu_free(ss.v_i4);
                gpu_free(ss.k_scale);
                gpu_free(ss.v_scale);
                gpu_free(ss.k_mu);
                gpu_free(ss.v_mu);
                gpu_free(ss.k_mu_scale);
                gpu_free(ss.v_mu_scale);
                ss = GqaSealKvSlot{};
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

        if (muse_glimmer_fused_qkvg_load_eligible(
                long_prefill_opts_.fused_qkvg, use_nvfp4_tc_prefill, use_nvfp4_tc_attn,
                Qdim, KVdim, D)) {
            load_nvfp4_qkvg_fused_sharded(
                lp, full_Qdim, full_KVdim, D,
                tp_q_head_start_ * cfg.head_dim, Qdim,
                tp_kv_head_start_ * cfg.head_dim, KVdim, lw);
        } else {
            lw.q_proj = load_nvfp4_tensor_sharded(
                lp + ".self_attn.q_proj", full_Qdim, D, tp_q_head_start_ * cfg.head_dim, Qdim, 0, D, use_nvfp4_tc_attn);
            lw.k_proj = load_nvfp4_tensor_sharded(
                lp + ".self_attn.k_proj", full_KVdim, D, tp_kv_head_start_ * cfg.head_dim, KVdim, 0, D, use_nvfp4_tc_attn);
            lw.v_proj = load_nvfp4_tensor_sharded(
                lp + ".self_attn.v_proj", full_KVdim, D, tp_kv_head_start_ * cfg.head_dim, KVdim, 0, D, use_nvfp4_tc_attn);
            lw.gate_proj = load_nvfp4_tensor_sharded(
                lp + ".self_attn.gate_proj", full_Qdim, D, tp_q_head_start_ * cfg.head_dim, Qdim, 0, D, use_nvfp4_tc_attn);
        }
        lw.o_proj = load_nvfp4_tensor_sharded(
            lp + ".self_attn.o_proj", D, full_Qdim, 0, D, tp_q_head_start_ * cfg.head_dim, Qdim, use_nvfp4_tc_attn);

        if (muse_glimmer_fused_gate_up_load_eligible(
                long_prefill_opts_.fused_gate_up, use_nvfp4_tc_prefill, I, D)) {
            load_nvfp4_gate_up_fused_sharded(lp, full_I, D, tp_inter_start_, I, lw);
        } else {
            lw.mlp_gate_proj = load_nvfp4_tensor_sharded(
                lp + ".mlp.gate_proj", full_I, D, tp_inter_start_, I, 0, D, use_nvfp4_tc_prefill);
            lw.mlp_up_proj = load_nvfp4_tensor_sharded(
                lp + ".mlp.up_proj", full_I, D, tp_inter_start_, I, 0, D, use_nvfp4_tc_prefill);
        }
        lw.mlp_down_proj = load_nvfp4_tensor_sharded(
            lp + ".mlp.down_proj", D, full_I, 0, D, tp_inter_start_, I, use_nvfp4_tc_prefill);
    }

    if ((int)slots.size() < max_slots) {
        slots.resize(max_slots);
    }
    for (int s = 0; s < max_slots; ++s) {
        if ((int)slots[s].k_caches.size() < cfg.num_hidden_layers) {
            slots[s].k_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].v_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].k_i2_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].v_i2_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].k_sc_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].v_sc_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].mu_k_caches.resize(cfg.num_hidden_layers, nullptr);
            slots[s].fp8_slots.resize(cfg.num_hidden_layers);
            slots[s].sealkv_slots.resize(cfg.num_hidden_layers);
        }
        const int Hkv_loc = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
        for (int l = load_start; l <= load_end; ++l) {
            if (kv_dtype == GqaKvDtype::FP8 && !layers[l].is_sliding && cfg.is_nope(l) &&
                gqa_kv_layer_eligible(kv_dtype, layers[l].is_sliding, cfg.head_dim)) {
                if (slots[s].fp8_slots[l].active()) continue;
                const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
                const size_t dbytes = tok_heads * (size_t)cfg.head_dim;
                const size_t sbytes = tok_heads * sizeof(float);
                auto& fs = slots[s].fp8_slots[l];
                fs.k_fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(dbytes));
                fs.v_fp8 = reinterpret_cast<uint8_t*>(gpu_alloc(dbytes));
                fs.k_scale = reinterpret_cast<float*>(gpu_alloc(sbytes));
                fs.v_scale = reinterpret_cast<float*>(gpu_alloc(sbytes));
                MG_CHECK_CUDA(cudaMemsetAsync(fs.k_fp8, 0, dbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(fs.v_fp8, 0, dbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(fs.k_scale, 0, sbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(fs.v_scale, 0, sbytes, stream));
                kv_bytes_total_ += 2u * (dbytes + sbytes);
                continue;
            }
            if (kv_dtype == GqaKvDtype::INT4_BMS && !layers[l].is_sliding && cfg.is_nope(l) &&
                gqa_kv_layer_eligible(kv_dtype, layers[l].is_sliding, cfg.head_dim)) {
                if (slots[s].sealkv_slots[l].active()) continue;
                const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
                const size_t sb_heads = gqa_kv_subblocks(layers[l].kv_cap) * (size_t)Hkv_loc;
                const size_t half_hd = (size_t)(cfg.head_dim / 2);
                const size_t rbytes = tok_heads * half_hd;
                const size_t rsbytes = tok_heads * sizeof(__half);
                const size_t mbytes = sb_heads * half_hd;
                const size_t msbytes = sb_heads * sizeof(__half);
                auto& ss = slots[s].sealkv_slots[l];
                ss.k_i4 = reinterpret_cast<uint8_t*>(gpu_alloc(rbytes));
                ss.v_i4 = reinterpret_cast<uint8_t*>(gpu_alloc(rbytes));
                ss.k_scale = reinterpret_cast<__half*>(gpu_alloc(rsbytes));
                ss.v_scale = reinterpret_cast<__half*>(gpu_alloc(rsbytes));
                ss.k_mu = reinterpret_cast<uint8_t*>(gpu_alloc(mbytes));
                ss.v_mu = reinterpret_cast<uint8_t*>(gpu_alloc(mbytes));
                ss.k_mu_scale = reinterpret_cast<__half*>(gpu_alloc(msbytes));
                ss.v_mu_scale = reinterpret_cast<__half*>(gpu_alloc(msbytes));
                MG_CHECK_CUDA(cudaMemsetAsync(ss.k_i4, 0x88, rbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(ss.v_i4, 0x88, rbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(ss.k_scale, 0, rsbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(ss.v_scale, 0, rsbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(ss.k_mu, 0x88, mbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(ss.v_mu, 0x88, mbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(ss.k_mu_scale, 0, msbytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(ss.v_mu_scale, 0, msbytes, stream));
                kv_bytes_total_ += 2u * (rbytes + rsbytes + mbytes + msbytes);
                continue;
            }
            if (muse_glimmer_kv_int2_eligible(kv_int2, layers[l].is_sliding, cfg.head_dim, cfg.is_nope(l))) {
                if (slots[s].k_i2_caches[l] && slots[s].v_i2_caches[l]) continue;
                const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
                const size_t pk_bytes = tok_heads * 32u;
                const size_t sc_bytes = tok_heads * sizeof(__half);
                const size_t mu_bytes = (size_t)Hkv_loc * 128u * sizeof(__half);
                slots[s].k_i2_caches[l] = reinterpret_cast<uint8_t*>(gpu_alloc(pk_bytes));
                slots[s].v_i2_caches[l] = reinterpret_cast<uint8_t*>(gpu_alloc(pk_bytes));
                slots[s].k_sc_caches[l] = reinterpret_cast<__half*>(gpu_alloc(sc_bytes));
                slots[s].v_sc_caches[l] = reinterpret_cast<__half*>(gpu_alloc(sc_bytes));
                slots[s].mu_k_caches[l] = reinterpret_cast<__half*>(gpu_alloc(mu_bytes));
                MG_CHECK_CUDA(cudaMemsetAsync(slots[s].k_i2_caches[l], 0, pk_bytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(slots[s].v_i2_caches[l], 0, pk_bytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(slots[s].k_sc_caches[l], 0, sc_bytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(slots[s].v_sc_caches[l], 0, sc_bytes, stream));
                MG_CHECK_CUDA(cudaMemsetAsync(slots[s].mu_k_caches[l], 0, mu_bytes, stream));
                kv_bytes_total_ += 2u * (pk_bytes + sc_bytes) + mu_bytes;
                continue;
            }
            if (slots[s].k_caches[l] && slots[s].v_caches[l]) continue;
            const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
            slots[s].k_caches[l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
            slots[s].v_caches[l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[s].k_caches[l], 0, bytes, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[s].v_caches[l], 0, bytes, stream));
            kv_bytes_total_ += bytes * 2u;
        }
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    size_t fb = 0, tb = 0;
    (void)cudaMemGetInfo(&fb, &tb);
    out_used = (tb > fb) ? (uint64_t)(tb - fb) : 0ull;
    out_total = (uint64_t)tb;
    return true;
}

void MuseGlimmerModel::reset_cache_kv_only(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    const int Hkv_loc = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int KVdim = Hkv_loc * cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l < (int)slots[slot_id].k_i2_caches.size() && slots[slot_id].k_i2_caches[l]) {
            const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_i2_caches[l], 0, tok_heads * 32u, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_i2_caches[l], 0, tok_heads * 32u, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_sc_caches[l], 0, tok_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_sc_caches[l], 0, tok_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].mu_k_caches[l], 0, (size_t)Hkv_loc * 128u * sizeof(__half), stream));
        }
        if (l < (int)slots[slot_id].fp8_slots.size() && slots[slot_id].fp8_slots[l].active()) {
            const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
            const auto& fs = slots[slot_id].fp8_slots[l];
            MG_CHECK_CUDA(cudaMemsetAsync(fs.k_fp8, 0, tok_heads * (size_t)cfg.head_dim, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(fs.v_fp8, 0, tok_heads * (size_t)cfg.head_dim, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(fs.k_scale, 0, tok_heads * sizeof(float), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(fs.v_scale, 0, tok_heads * sizeof(float), stream));
            continue;
        }
        if (l < (int)slots[slot_id].sealkv_slots.size() && slots[slot_id].sealkv_slots[l].active()) {
            const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
            const size_t sb_heads = gqa_kv_subblocks(layers[l].kv_cap) * (size_t)Hkv_loc;
            const size_t half_hd = (size_t)(cfg.head_dim / 2);
            const auto& ss = slots[slot_id].sealkv_slots[l];
            MG_CHECK_CUDA(cudaMemsetAsync(ss.k_i4, 0x88, tok_heads * half_hd, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.v_i4, 0x88, tok_heads * half_hd, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.k_scale, 0, tok_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.v_scale, 0, tok_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.k_mu, 0x88, sb_heads * half_hd, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.v_mu, 0x88, sb_heads * half_hd, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.k_mu_scale, 0, sb_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.v_mu_scale, 0, sb_heads * sizeof(__half), stream));
            continue;
        }
        if (!slots[slot_id].k_caches[l] || !slots[slot_id].v_caches[l]) continue;
        const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_caches[l], 0, bytes, stream));
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_caches[l], 0, bytes, stream));
        if (kvqsa_loaded_ && layers[l].has_kvqsa &&
            l < (int)slots[slot_id].kvqsa_k_tails.size() && slots[slot_id].kvqsa_k_tails[l]) {
            const size_t tb = (size_t)kvqsa_cfg.effective_ratio() * (size_t)kvqsa_cfg.idx_dim * sizeof(__nv_bfloat16);
            const size_t bb = (size_t)kvqsa_max_blocks_ * (size_t)kvqsa_cfg.idx_dim * sizeof(__nv_bfloat16);
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].kvqsa_k_tails[l], 0, tb, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].kvqsa_blk_caches[l], 0, bb, stream));
        }
        if (bsa_loaded_ && layers[l].has_bsa &&
            l < (int)slots[slot_id].bsa_blk_k.size() && slots[slot_id].bsa_blk_k[l]) {
            const size_t bb = (size_t)bsa_max_blocks_ * (size_t)tp_kv_heads_ * (size_t)cfg.head_dim * sizeof(__nv_bfloat16);
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].bsa_blk_k[l], 0, bb, stream));
        }
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::pp_record_slot_tokens(int slot_id, int start_pos, const int32_t* toks, int n) {
    if (!toks || n <= 0 || slot_id < 0 || slot_id >= (int)pp_slot_history.size()) return;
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
    if (slot_id < (int)pp_slot_history.size() && (int)pp_slot_history[slot_id].size() > new_pos) {
        pp_slot_history[slot_id].resize((size_t)new_pos);
    }
}

void MuseGlimmerModel::record_ngram_tokens(int slot_id, int start_pos, const int32_t* toks, int n) {
    if (!spec_ngram || !toks || n <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    if (start_pos == 0) {
        if (slot_id < (int)kvqsa_snap_valid_.size()) kvqsa_snap_valid_[(size_t)slot_id] = false;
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
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            PpTokenReturnMsg tr{};
            if (!pp_comm || !pp_comm->send_activations(++pp_req_seq, slot_id, rpos, rn, 0u, pp_act_buf.data()) ||
                !pp_comm->recv_token_return(tr)) {
                status = (pp_comm && pp_comm->local_fallback_enabled()) ? 1u : 2u;
            }
            if (tp_size > 1) tp_comm.ctrl.broadcast_bytes(&status, sizeof(status));
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
        MG_CHECK_CUDA(cudaMemcpyAsync(&ltok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
        }
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, saved.data() + rpos, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(rn, rpos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
        uint8_t status = 0u;
        if (tp_rank == 0) {
            const size_t elems = (size_t)rn * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
    clear_slot_vision_local(slot_id);
    const int Hkv_loc = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int KVdim = Hkv_loc * cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (l < (int)slots[slot_id].k_i2_caches.size() && slots[slot_id].k_i2_caches[l]) {
            const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_i2_caches[l], 0, tok_heads * 32u, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_i2_caches[l], 0, tok_heads * 32u, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_sc_caches[l], 0, tok_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_sc_caches[l], 0, tok_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].mu_k_caches[l], 0, (size_t)Hkv_loc * 128u * sizeof(__half), stream));
        }
        if (l < (int)slots[slot_id].fp8_slots.size() && slots[slot_id].fp8_slots[l].active()) {
            const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
            const auto& fs = slots[slot_id].fp8_slots[l];
            MG_CHECK_CUDA(cudaMemsetAsync(fs.k_fp8, 0, tok_heads * (size_t)cfg.head_dim, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(fs.v_fp8, 0, tok_heads * (size_t)cfg.head_dim, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(fs.k_scale, 0, tok_heads * sizeof(float), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(fs.v_scale, 0, tok_heads * sizeof(float), stream));
            continue;
        }
        if (l < (int)slots[slot_id].sealkv_slots.size() && slots[slot_id].sealkv_slots[l].active()) {
            const size_t tok_heads = (size_t)layers[l].kv_cap * (size_t)Hkv_loc;
            const size_t sb_heads = gqa_kv_subblocks(layers[l].kv_cap) * (size_t)Hkv_loc;
            const size_t half_hd = (size_t)(cfg.head_dim / 2);
            const auto& ss = slots[slot_id].sealkv_slots[l];
            MG_CHECK_CUDA(cudaMemsetAsync(ss.k_i4, 0x88, tok_heads * half_hd, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.v_i4, 0x88, tok_heads * half_hd, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.k_scale, 0, tok_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.v_scale, 0, tok_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.k_mu, 0x88, sb_heads * half_hd, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.v_mu, 0x88, sb_heads * half_hd, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.k_mu_scale, 0, sb_heads * sizeof(__half), stream));
            MG_CHECK_CUDA(cudaMemsetAsync(ss.v_mu_scale, 0, sb_heads * sizeof(__half), stream));
            continue;
        }
        if (!slots[slot_id].k_caches[l] || !slots[slot_id].v_caches[l]) continue;
        if (prefill_fast_mode == 0) {
            const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_caches[l], 0, bytes, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_caches[l], 0, bytes, stream));
        }
        if (kvqsa_loaded_ && layers[l].has_kvqsa &&
            l < (int)slots[slot_id].kvqsa_k_tails.size() && slots[slot_id].kvqsa_k_tails[l]) {
            const size_t tb = (size_t)kvqsa_cfg.effective_ratio() * (size_t)kvqsa_cfg.idx_dim * sizeof(__nv_bfloat16);
            const size_t bb = (size_t)kvqsa_max_blocks_ * (size_t)kvqsa_cfg.idx_dim * sizeof(__nv_bfloat16);
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].kvqsa_k_tails[l], 0, tb, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].kvqsa_blk_caches[l], 0, bb, stream));
        }
        if (bsa_loaded_ && layers[l].has_bsa &&
            l < (int)slots[slot_id].bsa_blk_k.size() && slots[slot_id].bsa_blk_k[l]) {
            const size_t bb = (size_t)bsa_max_blocks_ * (size_t)tp_kv_heads_ * (size_t)cfg.head_dim * sizeof(__nv_bfloat16);
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].bsa_blk_k[l], 0, bb, stream));
        }
    }
    if (slot_id < (int)kvqsa_snap_valid_.size()) kvqsa_snap_valid_[(size_t)slot_id] = false;
    slot_ngram_hist[slot_id].clear();
    slot_ngram_gate[slot_id] = NgramGateState{};
    slot_ngram_pre_verify_len[slot_id] = 0;
    if (slot_id < (int)pp_slot_history.size()) pp_slot_history[slot_id].clear();
    if (slot_id < (int)pp_slot_needs_replay.size()) pp_slot_needs_replay[slot_id] = false;
    pp_spec_gate.reset_slot(slot_id);
    df2.reset_slot(slot_id);
    if (prefill_fast_mode == 0 || tp_size > 1) {
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    }
}

void MuseGlimmerModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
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

const MuseGlimmerModel::Fp4LtPlan& MuseGlimmerModel::ensure_fp4_lt_plan(
    int M_pad, int N, int K, const uint8_t* a_scale_ptr, const uint8_t* b_scale_ptr,
    const void* a_ptr_opt, const void* b_ptr_opt, void* d_ptr_opt) {
    const uint64_t key = ((uint64_t)M_pad << 42) | ((uint64_t)N << 20) | (uint64_t)K;
    const uint8_t* eff_b_sc = b_scale_ptr ? b_scale_ptr : d_act_sc_swiz;
    const bool has_ptrs = (a_ptr_opt != nullptr && b_ptr_opt != nullptr && d_ptr_opt != nullptr &&
                           a_scale_ptr != nullptr && eff_b_sc != nullptr);
    auto it = fp4_lt_plans.find(key);
    if (it != fp4_lt_plans.end() &&
        (it->second.autotuned || !long_prefill_opts_.lt_autotune || M_pad < 128 || !has_ptrs)) {
        return it->second;
    }

    bool capturing = false;
    if (long_prefill_opts_.lt_autotune && M_pad >= 128 && has_ptrs) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_status) != cudaSuccess ||
            cap_status != cudaStreamCaptureStatusNone) {
            capturing = true;
            (void)cudaGetLastError();
        }
    }
    const bool do_autotune = muse_glimmer_lt_autotune_eligible(
        long_prefill_opts_.lt_autotune, M_pad, has_ptrs, capturing);
    if (it != fp4_lt_plans.end() && !do_autotune) {
        return it->second;
    }

    if (a_scale_ptr) {
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
            fp4_lt_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr)));
    }
    if (eff_b_sc) {
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
            fp4_lt_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &eff_b_sc, sizeof(eff_b_sc)));
        last_b_scale_ptr_ = eff_b_sc;
    }

    const bool is_new = (it == fp4_lt_plans.end());
    Fp4LtPlan plan{};
    if (is_new) {
        MG_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutA, CUDA_R_4F_E2M1, K, N, K));
        MG_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutB, CUDA_R_4F_E2M1, K, M_pad, K));
        MG_CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&plan.layoutD, CUDA_R_16BF, N, M_pad, N));
    } else {
        plan = it->second;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    MG_CHECK_CUBLAS(cublasLtMatmulPreferenceCreate(&pref));
    size_t ws_bytes = lt_workspace_bytes_;
    MG_CHECK_CUBLAS(cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
    constexpr int kMaxHeur = 32;
    cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
    const int req_heur = do_autotune ? kMaxHeur : 1;
    int returned = 0;
    MG_CHECK_CUBLAS(cublasLtMatmulAlgoGetHeuristic(
        cublas_lt, fp4_lt_desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD,
        pref, req_heur, heurs, &returned));
    (void)cublasLtMatmulPreferenceDestroy(pref);
    if (returned == 0) {
        if (is_new) {
            (void)cublasLtMatrixLayoutDestroy(plan.layoutA);
            (void)cublasLtMatrixLayoutDestroy(plan.layoutB);
            (void)cublasLtMatrixLayoutDestroy(plan.layoutD);
            throw std::runtime_error("cuBLASLt MuseGlimmer NVFP4: no heuristic found");
        }
        it->second.autotuned = true;
        return it->second;
    }
    if (is_new) {
        plan.algo = heurs[0].algo;
    }

    if (do_autotune) {
        plan.autotuned = true;
        struct LtCand {
            cublasLtMatmulAlgo_t algo{};
            int algo_id = -1;
            int tile_id = 0;
            int stages_id = 0;
            int swiz = 0;
            int splitk = 1;
            bool is_heur0 = false;
        };
        constexpr size_t kMaxCands = 96;
        std::vector<LtCand> cands;
        cands.reserve(kMaxCands);

        auto try_add_cand = [&](const cublasLtMatmulAlgo_t& cand_algo, bool is_h0) {
            if (cands.size() >= kMaxCands) return;
            for (const auto& existing : cands) {
                if (std::memcmp(existing.algo.data, cand_algo.data, sizeof(cand_algo.data)) == 0) {
                    return;
                }
            }
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(
                    cublas_lt, fp4_lt_desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD,
                    &cand_algo, &chk) != CUBLAS_STATUS_SUCCESS ||
                chk.state != CUBLAS_STATUS_SUCCESS ||
                chk.workspaceSize > lt_workspace_bytes_) {
                return;
            }
            LtCand c{};
            c.algo = cand_algo;
            c.is_heur0 = is_h0;
            size_t sz = 0;
            int32_t id32 = -1;
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &cand_algo, CUBLASLT_ALGO_CONFIG_ID, &id32, sizeof(id32), &sz) == CUBLAS_STATUS_SUCCESS) {
                c.algo_id = id32;
            }
            uint32_t tile32 = 0u;
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &cand_algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile32, sizeof(tile32), &sz) == CUBLAS_STATUS_SUCCESS) {
                c.tile_id = static_cast<int>(tile32);
            }
            uint32_t stg32 = 0u;
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &cand_algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stg32, sizeof(stg32), &sz) == CUBLAS_STATUS_SUCCESS) {
                c.stages_id = static_cast<int>(stg32);
            }
            uint32_t sw32 = 0u;
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &cand_algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw32, sizeof(sw32), &sz) == CUBLAS_STATUS_SUCCESS) {
                c.swiz = static_cast<int>(sw32);
            }
            int32_t sk32 = 1;
            if (cublasLtMatmulAlgoConfigGetAttribute(
                    &cand_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk32, sizeof(sk32), &sz) == CUBLAS_STATUS_SUCCESS &&
                sk32 > 0) {
                c.splitk = sk32;
            }
            cands.push_back(c);
        };

        // Keep all valid heuristic candidates first so they are never dropped.
        for (int i = 0; i < returned; ++i) {
            if (heurs[i].state == CUBLAS_STATUS_SUCCESS &&
                heurs[i].workspaceSize <= lt_workspace_bytes_) {
                try_add_cand(heurs[i].algo, i == 0);
            }
        }

        size_t tier1_count = cands.size();
        if (long_prefill_opts_.lt_autotune_level >= 2) {
            // Tier 1 clones: CTA_SWIZZLING + SPLITK on heuristic winners.
            const size_t n_heur = cands.size();
            for (size_t hi = 0; hi < n_heur && cands.size() < kMaxCands; ++hi) {
                const cublasLtMatmulAlgo_t base_algo = cands[hi].algo;
                const int base_swiz = cands[hi].swiz;
                size_t sz = 0;
                uint32_t swiz_sup = 0u;
                (void)cublasLtMatmulAlgoCapGetAttribute(
                    &base_algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swiz_sup, sizeof(swiz_sup), &sz);
                if (swiz_sup > 0u) {
                    cublasLtMatmulAlgo_t clone = base_algo;
                    uint32_t sw = (base_swiz == 0) ? 1u : 0u;
                    if (cublasLtMatmulAlgoConfigSetAttribute(
                            &clone, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw)) == CUBLAS_STATUS_SUCCESS) {
                        try_add_cand(clone, false);
                    }
                }
                int32_t sk_sup = 0;
                (void)cublasLtMatmulAlgoCapGetAttribute(
                    &base_algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &sk_sup, sizeof(sk_sup), &sz);
                if (sk_sup > 0 && K >= 4096) {
                    uint32_t red_mask = 0u;
                    (void)cublasLtMatmulAlgoCapGetAttribute(
                        &base_algo, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask), &sz);
                    // Only use FP32 workspace reduction (COMPUTE_TYPE), never BF16 INPLACE rounding.
                    if ((red_mask & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE) != 0u) {
                        const uint32_t red = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                        for (int sk : {2, 4}) {
                            if (cands.size() >= kMaxCands) break;
                            cublasLtMatmulAlgo_t clone = base_algo;
                            int32_t sk32 = sk;
                            if (cublasLtMatmulAlgoConfigSetAttribute(
                                    &clone, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk32, sizeof(sk32)) == CUBLAS_STATUS_SUCCESS &&
                                cublasLtMatmulAlgoConfigSetAttribute(
                                    &clone, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)) == CUBLAS_STATUS_SUCCESS) {
                                try_add_cand(clone, false);
                                if (swiz_sup > 0u && hi < 4u) {
                                    uint32_t sw = 1u;
                                    if (cublasLtMatmulAlgoConfigSetAttribute(
                                            &clone, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw)) == CUBLAS_STATUS_SUCCESS) {
                                        try_add_cand(clone, false);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Tier 2: cublasLtMatmulAlgoGetIds enumeration of valid (tile, stages, custom_opt, swiz).
            // Gate to 256-aligned M_pad buckets so odd remainder tails stay fast (Tier 1 only).
            tier1_count = cands.size();
            constexpr int kMaxAlgoIds = 64;
            int algo_ids[kMaxAlgoIds]{};
            int num_ids = 0;
            if ((M_pad & 255) == 0 && cands.size() < kMaxCands &&
                cublasLtMatmulAlgoGetIds(
                    cublas_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                    CUDA_R_4F_E2M1, CUDA_R_4F_E2M1, CUDA_R_16BF, CUDA_R_16BF,
                    kMaxAlgoIds, algo_ids, &num_ids) == CUBLAS_STATUS_SUCCESS &&
                num_ids > 0) {
                struct AlgoCapInfo {
                    cublasLtMatmulAlgo_t init_algo{};
                    std::vector<uint32_t> tiles;
                    std::vector<uint32_t> stages;
                    uint32_t swiz_sup = 0u;
                    int32_t custom_max = 0;
                };
                constexpr uint32_t kKeepDefault = 0xFFFFFFFFu;
                std::vector<AlgoCapInfo> infos;
                infos.reserve(static_cast<size_t>(num_ids));
                for (int ai = 0; ai < num_ids; ++ai) {
                    AlgoCapInfo info{};
                    if (cublasLtMatmulAlgoInit(
                            cublas_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                            CUDA_R_4F_E2M1, CUDA_R_4F_E2M1, CUDA_R_16BF, CUDA_R_16BF,
                            algo_ids[ai], &info.init_algo) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    size_t sz = 0;
                    if (cublasLtMatmulAlgoCapGetAttribute(
                            &info.init_algo, CUBLASLT_ALGO_CAP_TILE_IDS, nullptr, 0, &sz) == CUBLAS_STATUS_SUCCESS &&
                        sz >= sizeof(uint32_t)) {
                        info.tiles.resize(sz / sizeof(uint32_t));
                        size_t sz2 = 0;
                        if (cublasLtMatmulAlgoCapGetAttribute(
                                &info.init_algo, CUBLASLT_ALGO_CAP_TILE_IDS,
                                info.tiles.data(), info.tiles.size() * sizeof(uint32_t), &sz2) != CUBLAS_STATUS_SUCCESS) {
                            info.tiles.clear();
                        }
                    }
                    if (info.tiles.empty()) info.tiles.push_back(kKeepDefault);

                    sz = 0;
                    if (cublasLtMatmulAlgoCapGetAttribute(
                            &info.init_algo, CUBLASLT_ALGO_CAP_STAGES_IDS, nullptr, 0, &sz) == CUBLAS_STATUS_SUCCESS &&
                        sz >= sizeof(uint32_t)) {
                        info.stages.resize(sz / sizeof(uint32_t));
                        size_t sz2 = 0;
                        if (cublasLtMatmulAlgoCapGetAttribute(
                                &info.init_algo, CUBLASLT_ALGO_CAP_STAGES_IDS,
                                info.stages.data(), info.stages.size() * sizeof(uint32_t), &sz2) != CUBLAS_STATUS_SUCCESS) {
                            info.stages.clear();
                        }
                    }
                    if (info.stages.empty()) info.stages.push_back(kKeepDefault);

                    (void)cublasLtMatmulAlgoCapGetAttribute(
                        &info.init_algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT,
                        &info.swiz_sup, sizeof(info.swiz_sup), &sz);
                    (void)cublasLtMatmulAlgoCapGetAttribute(
                        &info.init_algo, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX,
                        &info.custom_max, sizeof(info.custom_max), &sz);
                    infos.push_back(std::move(info));
                }

                auto add_combo = [&](const AlgoCapInfo& info, uint32_t tile, uint32_t stg,
                                     uint32_t custom_opt, uint32_t swiz) {
                    if (cands.size() >= kMaxCands) return;
                    cublasLtMatmulAlgo_t a = info.init_algo;
                    if (tile != kKeepDefault &&
                        cublasLtMatmulAlgoConfigSetAttribute(
                            &a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)) != CUBLAS_STATUS_SUCCESS) {
                        return;
                    }
                    if (stg != kKeepDefault &&
                        cublasLtMatmulAlgoConfigSetAttribute(
                            &a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stg, sizeof(stg)) != CUBLAS_STATUS_SUCCESS) {
                        return;
                    }
                    if (custom_opt > 0u &&
                        cublasLtMatmulAlgoConfigSetAttribute(
                            &a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &custom_opt, sizeof(custom_opt)) != CUBLAS_STATUS_SUCCESS) {
                        return;
                    }
                    if (swiz > 0u &&
                        cublasLtMatmulAlgoConfigSetAttribute(
                            &a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swiz, sizeof(swiz)) != CUBLAS_STATUS_SUCCESS) {
                        return;
                    }
                    try_add_cand(a, false);
                };

                // Priority Wave A: default custom_opt=0, swiz=0 across all (algo, tile, stage)
                for (const auto& info : infos) {
                    for (uint32_t tile : info.tiles) {
                        for (uint32_t stg : info.stages) {
                            if (cands.size() >= kMaxCands) break;
                            add_combo(info, tile, stg, 0u, 0u);
                        }
                        if (cands.size() >= kMaxCands) break;
                    }
                    if (cands.size() >= kMaxCands) break;
                }
                // Priority Wave B: swiz=1 across all swizzle-capable (algo, tile, stage)
                for (const auto& info : infos) {
                    if (info.swiz_sup == 0u || cands.size() >= kMaxCands) continue;
                    for (uint32_t tile : info.tiles) {
                        for (uint32_t stg : info.stages) {
                            if (cands.size() >= kMaxCands) break;
                            add_combo(info, tile, stg, 0u, 1u);
                        }
                        if (cands.size() >= kMaxCands) break;
                    }
                }
                // Priority Wave C: custom_opt in 1..min(custom_max, 3)
                for (const auto& info : infos) {
                    if (info.custom_max <= 0 || cands.size() >= kMaxCands) continue;
                    const uint32_t cmax = std::min<uint32_t>(static_cast<uint32_t>(info.custom_max), 3u);
                    for (uint32_t co = 1u; co <= cmax && cands.size() < kMaxCands; ++co) {
                        for (uint32_t tile : info.tiles) {
                            for (uint32_t stg : info.stages) {
                                if (cands.size() >= kMaxCands) break;
                                add_combo(info, tile, stg, co, 0u);
                                if (info.swiz_sup > 0u) add_combo(info, tile, stg, co, 1u);
                            }
                            if (cands.size() >= kMaxCands) break;
                        }
                    }
                }
            }
        }

        if (cands.size() > 1) {
            constexpr int kSpinupRuns = 4;
            constexpr int kWarmupRuns = 2;
            constexpr int kTuneReps = 5;
            cudaEvent_t evs[kTuneReps + 1]{};
            bool ev_ok = true;
            for (int e = 0; e <= kTuneReps; ++e) {
                if (cudaEventCreate(&evs[e]) != cudaSuccess) {
                    ev_ok = false;
                    (void)cudaGetLastError();
                    break;
                }
            }
            if (ev_ok) {
                const float alpha = 1.0f;
                const float beta = 0.0f;
                // GPU clock-spinup: 4 untimed launches of first valid candidate + stream sync
                // so boost clocks settle before timing candidate 0 on cold shapes.
                for (int s = 0; s < kSpinupRuns; ++s) {
                    if (cublasLtMatmul(
                            cublas_lt, fp4_lt_desc, &alpha,
                            a_ptr_opt, plan.layoutA, b_ptr_opt, plan.layoutB,
                            &beta, d_ptr_opt, plan.layoutD, d_ptr_opt, plan.layoutD,
                            &cands[0].algo, d_lt_workspace, lt_workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                        (void)cudaGetLastError();
                        break;
                    }
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) {
                    (void)cudaGetLastError();
                }

                // 2-stage tournament: if >10 candidates, Stage 1 screens all with 1 warmup + 1 timed rep
                // (bounded by 200ms cumulative GPU time after Tier 1) and advances Top 8 (+ heur[0]) to Stage 2.
                std::vector<size_t> finalists;
                if (cands.size() > 10) {
                    std::vector<std::pair<float, size_t>> s1_scores;
                    s1_scores.reserve(cands.size());
                    float s1_elapsed_ms = 0.0f;
                    constexpr float kStage1BudgetMs = 200.0f;
                    for (size_t i = 0; i < cands.size(); ++i) {
                        if (i >= tier1_count && s1_elapsed_ms >= kStage1BudgetMs) break;
                        bool ok = (cublasLtMatmul(
                                       cublas_lt, fp4_lt_desc, &alpha,
                                       a_ptr_opt, plan.layoutA, b_ptr_opt, plan.layoutB,
                                       &beta, d_ptr_opt, plan.layoutD, d_ptr_opt, plan.layoutD,
                                       &cands[i].algo, d_lt_workspace, lt_workspace_bytes_, stream) == CUBLAS_STATUS_SUCCESS);
                        if (!ok || cudaEventRecord(evs[0], stream) != cudaSuccess) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        if (cublasLtMatmul(
                                cublas_lt, fp4_lt_desc, &alpha,
                                a_ptr_opt, plan.layoutA, b_ptr_opt, plan.layoutB,
                                &beta, d_ptr_opt, plan.layoutD, d_ptr_opt, plan.layoutD,
                                &cands[i].algo, d_lt_workspace, lt_workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS ||
                            cudaEventRecord(evs[1], stream) != cudaSuccess) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        if (cudaEventSynchronize(evs[1]) != cudaSuccess) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        float t0 = 0.0f;
                        if (cudaEventElapsedTime(&t0, evs[0], evs[1]) != cudaSuccess) {
                            (void)cudaGetLastError();
                            continue;
                        }
                        s1_elapsed_ms += 2.0f * t0;
                        s1_scores.push_back({t0, i});
                    }
                    std::sort(s1_scores.begin(), s1_scores.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
                    constexpr size_t kTopFinalists = 8;
                    const size_t n_take = std::min(kTopFinalists, s1_scores.size());
                    bool has_heur0 = false;
                    finalists.reserve(n_take + 1);
                    for (size_t k = 0; k < n_take; ++k) {
                        const size_t ci = s1_scores[k].second;
                        if (cands[ci].is_heur0) has_heur0 = true;
                        finalists.push_back(ci);
                    }
                    if (!has_heur0 && !cands.empty() && cands[0].is_heur0) {
                        finalists.push_back(0);
                    }
                } else {
                    finalists.resize(cands.size());
                    for (size_t i = 0; i < cands.size(); ++i) finalists[i] = i;
                }

                size_t best_idx = 0;
                float best_ms = std::numeric_limits<float>::max();
                float heur0_ms = -1.0f;
                int tested = 0;
                for (size_t ci : finalists) {
                    bool ok = true;
                    // 2 warmup launches
                    for (int w = 0; w < kWarmupRuns; ++w) {
                        if (cublasLtMatmul(
                                cublas_lt, fp4_lt_desc, &alpha,
                                a_ptr_opt, plan.layoutA, b_ptr_opt, plan.layoutB,
                                &beta, d_ptr_opt, plan.layoutD, d_ptr_opt, plan.layoutD,
                                &cands[ci].algo, d_lt_workspace, lt_workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok || cudaEventRecord(evs[0], stream) != cudaSuccess) {
                        (void)cudaGetLastError();
                        continue;
                    }
                    // 5 timed launches with back-to-back events (single sync after all 5 -> true median)
                    for (int r = 0; r < kTuneReps; ++r) {
                        if (cublasLtMatmul(
                                cublas_lt, fp4_lt_desc, &alpha,
                                a_ptr_opt, plan.layoutA, b_ptr_opt, plan.layoutB,
                                &beta, d_ptr_opt, plan.layoutD, d_ptr_opt, plan.layoutD,
                                &cands[ci].algo, d_lt_workspace, lt_workspace_bytes_, stream) != CUBLAS_STATUS_SUCCESS ||
                            cudaEventRecord(evs[r + 1], stream) != cudaSuccess) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok || cudaEventSynchronize(evs[kTuneReps]) != cudaSuccess) {
                        (void)cudaGetLastError();
                        continue;
                    }
                    float reps[kTuneReps]{};
                    for (int r = 0; r < kTuneReps; ++r) {
                        if (cudaEventElapsedTime(&reps[r], evs[r], evs[r + 1]) != cudaSuccess) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) {
                        (void)cudaGetLastError();
                        continue;
                    }
                    std::sort(reps, reps + kTuneReps);
                    const float med_ms = reps[kTuneReps / 2];
                    if (cands[ci].is_heur0) heur0_ms = med_ms;
                    ++tested;
                    if (med_ms < best_ms) {
                        best_ms = med_ms;
                        best_idx = ci;
                    }
                }
                if (tested > 0) {
                    plan.algo = cands[best_idx].algo;
                    fprintf(stderr,
                            "[warpgrid] cuBLASLt autotune (M=%d N=%d K=%d): picked cand[%zu]/%zu "
                            "(id=%d tile=%d stage=%d swiz=%d splitk=%d) %.3fms vs heur[0] %.3fms\n",
                            M_pad, N, K, best_idx, cands.size(),
                            cands[best_idx].algo_id, cands[best_idx].tile_id, cands[best_idx].stages_id,
                            cands[best_idx].swiz, cands[best_idx].splitk,
                            best_ms, (heur0_ms >= 0.0f) ? heur0_ms : best_ms);
                }
            }
            for (int e = 0; e <= kTuneReps; ++e) {
                if (evs[e]) (void)cudaEventDestroy(evs[e]);
            }
        }
    }

    if (is_new) {
        return fp4_lt_plans.emplace(key, plan).first->second;
    }
    it->second = plan;
    return it->second;
}

void MuseGlimmerModel::prewarm_decode_lt_plans(int B) {
    if (!use_nvfp4_tc_prefill || B <= 0 || decode_lt_min_b <= 0 || !d_act_sc_swiz) return;
    const MuseGlimmerLayerWeightsCuda* ref_lw = nullptr;
    for (const auto& lw : layers) {
        if (lw.mlp_down_proj.sc_swiz || lw.o_proj.sc_swiz) {
            ref_lw = &lw;
            break;
        }
    }
    if (!ref_lw) return;

    const int D = cfg.hidden_size;
    const int I = (tp_inter_local_ > 0) ? tp_inter_local_ : cfg.intermediate_size;
    const int Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int Qdim = Hq * cfg.head_dim;
    const int KVdim = Hkv * cfg.head_dim;
    const int M_pad = ((B + 15) / 16) * 16;

    if (use_nvfp4_tc_attn && decode_lt_qkvg_min_b > 0 && B >= decode_lt_qkvg_min_b) {
        if (ref_lw->q_proj.sc_swiz) (void)ensure_fp4_lt_plan(M_pad, Qdim, D, ref_lw->q_proj.sc_swiz);
        if (ref_lw->k_proj.sc_swiz) (void)ensure_fp4_lt_plan(M_pad, KVdim, D, ref_lw->k_proj.sc_swiz);
    }
    if (use_nvfp4_tc_attn && decode_lt_o && B >= decode_lt_min_b && ref_lw->o_proj.sc_swiz) {
        (void)ensure_fp4_lt_plan(M_pad, D, Qdim, ref_lw->o_proj.sc_swiz);
    }
    if (decode_lt_gateup && B >= decode_lt_min_b && ref_lw->mlp_gate_proj.sc_swiz) {
        (void)ensure_fp4_lt_plan(M_pad, I, D, ref_lw->mlp_gate_proj.sc_swiz);
    }
    if (decode_lt_down && B >= decode_lt_min_b && ref_lw->mlp_down_proj.sc_swiz) {
        (void)ensure_fp4_lt_plan(M_pad, D, I, ref_lw->mlp_down_proj.sc_swiz);
    }
    if (decode_lt_lm_head_min_b > 0 && B >= decode_lt_lm_head_min_b && B <= lm_head_bf16_max_m_ &&
        lm_head.sc_swiz && lm_head.N_pad > 0) {
        (void)ensure_fp4_lt_plan(M_pad, lm_head.N_pad, D, lm_head.sc_swiz);
    }
}

void MuseGlimmerModel::prewarm_prefill_lt_plans(int T_bucket) {
    if (!use_nvfp4_tc_prefill || !use_nvfp4_tc_attn || T_bucket <= 0 || !d_act_sc_swiz || layers.empty()) return;
    const auto& lw = layers[0];
    const int M_pad = ((T_bucket + 15) / 16) * 16;
    const int M_s_pad = ((M_pad + 127) / 128) * 128;
    const int max_T = ((std::max(max_batch_tokens, max_batch_rows_) + 15) / 16) * 16;
    const int D = cfg.hidden_size;
    const int I = (tp_inter_local_ > 0) ? tp_inter_local_ : cfg.intermediate_size;
    const int Qdim = (tp_q_heads_ > 0 ? tp_q_heads_ : cfg.num_attention_heads) * cfg.head_dim;
    const int KVdim = (tp_kv_heads_ > 0 ? tp_kv_heads_ : cfg.num_key_value_heads) * cfg.head_dim;
    const int max_K = std::max(I, std::max(D, Qdim));
    const size_t gate_up_bf16_cap = (size_t)2 * (size_t)max_T * (size_t)I;

    if (long_prefill_opts_.lt_autotune && M_pad >= 128 && M_pad <= max_T && d_act_fp4 && d_act_sc_swiz) {
        // Fill E4M3 activation scales with 0x38 (1.0f) so prewarm autotuning uses clean finite values.
        MG_CHECK_CUDA(cudaMemsetAsync(
            d_act_sc_swiz, 0x38, (size_t)M_s_pad * (size_t)(max_K >> 4), stream));
    }

    auto prewarm_w = [&](const MuseGlimmerNvfp4Weight& W) {
        if (!W.sc_swiz) return;
        const int eff_N = (W.N_pad > 0) ? W.N_pad : W.N;
        const bool scratch_ok =
            W.fp4 != nullptr && d_act_fp4 != nullptr && d_mlp_gate_up != nullptr &&
            M_pad <= max_T && W.K <= max_K &&
            (size_t)M_pad * (size_t)eff_N <= gate_up_bf16_cap;
        (void)ensure_fp4_lt_plan(
            M_pad, eff_N, W.K, W.sc_swiz, d_act_sc_swiz,
            scratch_ok ? static_cast<const void*>(W.fp4) : nullptr,
            scratch_ok ? static_cast<const void*>(d_act_fp4) : nullptr,
            scratch_ok ? static_cast<void*>(d_mlp_gate_up) : nullptr);
    };
    const int N_qkvg = Qdim * 2 + KVdim * 2;
    if (long_prefill_opts_.fused_qkvg && lw.qkvg_proj.sc_swiz &&
        N_qkvg <= I && cfg.head_dim == 128) {
        prewarm_w(lw.qkvg_proj);
        if (long_prefill_opts_.last_layer_m1 && lw.k_proj.fp4 && lw.k_proj.sc_swiz &&
            (2 * KVdim) <= I) {
            MuseGlimmerNvfp4Weight kv_view{};
            kv_view.fp4 = lw.k_proj.fp4;
            kv_view.sc_swiz = lw.k_proj.sc_swiz;
            kv_view.N = 2 * KVdim;
            kv_view.N_pad = 2 * KVdim;
            kv_view.K = D;
            prewarm_w(kv_view);
        }
    } else {
        prewarm_w(lw.q_proj);
        prewarm_w(lw.k_proj);
        prewarm_w(lw.v_proj);
        prewarm_w(lw.gate_proj);
    }
    prewarm_w(lw.o_proj);
    if (long_prefill_opts_.fused_gate_up && lw.mlp_gate_up_proj.sc_swiz) {
        prewarm_w(lw.mlp_gate_up_proj);
    } else {
        prewarm_w(lw.mlp_gate_proj);
        prewarm_w(lw.mlp_up_proj);
    }
    prewarm_w(lw.mlp_down_proj);
    if (decode_lt_lm_head_min_b == 1 && lm_head.sc_swiz && d_lm_head_bf16 && lm_head.N_pad > 0) {
        (void)ensure_fp4_lt_plan(16, lm_head.N_pad, cfg.hidden_size, lm_head.sc_swiz);
    }
    MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        fp4_lt_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_act_sc_swiz, sizeof(d_act_sc_swiz)));
    last_b_scale_ptr_ = d_act_sc_swiz;
}

bool MuseGlimmerModel::try_launch_short_prefill_graph(
    const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (!muse_glimmer_prefill_graph_eligible(
            prefill_fast_mode, use_cuda_graph, profile_stages,
            T, start_pos, slot_id, max_slots, max_batch_tokens,
            tp_size, pp_cfg.enabled(), df2.loaded, kvqsa_loaded_ || bsa_loaded_, kv_int2,
            use_nvfp4_tc_prefill, use_nvfp4_tc_attn,
            slot_vision_overlaps_cuda(slot_id, start_pos, T), cfg.head_dim)) {
        return false;
    }
    if (!d_real_T || !d_pos || !d_act_fp4 || !d_act_sc_swiz || layers.empty() ||
        slot_id >= (int)prefill_graphs.size()) {
        return false;
    }
    const int T_bucket = muse_glimmer_prefill_graph_bucket(T, max_batch_tokens);
    const int bidx = muse_glimmer_prefill_graph_bucket_idx(T_bucket);
    if (bidx < 0 || bidx >= 3) return false;
    const int attn_min_t = muse_glimmer_prefill_attn_min_t_effective(
        mg_prefill_attn_nvfp4_min_t(batch_prefill_mode), prefill_fast_mode);
    const int mlp_min_t = muse_glimmer_prefill_mlp_min_t_effective(
        mg_prefill_mlp_nvfp4_min_t(batch_prefill_mode), prefill_fast_mode);
    if (T_bucket < attn_min_t || T_bucket < mlp_min_t) return false;
    if (slot_id < (int)prefill_graph_failed_.size() && prefill_graph_failed_[slot_id][bidx]) {
        return false;
    }

    cudaGraphExec_t& graph = prefill_graphs[slot_id][bidx];
    if (!graph) {
        for (const auto& lw : layers) {
            if (!lw.q_proj.sc_swiz || !lw.k_proj.sc_swiz || !lw.v_proj.sc_swiz ||
                !lw.gate_proj.sc_swiz || !lw.o_proj.sc_swiz ||
                !lw.mlp_gate_proj.sc_swiz || !lw.mlp_up_proj.sc_swiz || !lw.mlp_down_proj.sc_swiz) {
                if (slot_id < (int)prefill_graph_failed_.size()) {
                    prefill_graph_failed_[slot_id][bidx] = true;
                }
                return false;
            }
        }
        prewarm_prefill_lt_plans(T_bucket);
    }

    if (h_prefill_tokens_pinned_ && h_prefill_meta_pinned_) {
        std::memcpy(h_prefill_tokens_pinned_, h_tokens, (size_t)T * sizeof(int32_t));
        h_prefill_meta_pinned_[0] = start_pos;
        h_prefill_meta_pinned_[1] = T;
        MG_CHECK_CUDA(cudaMemcpyAsync(
            d_tokens, h_prefill_tokens_pinned_, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        MG_CHECK_CUDA(cudaMemcpyAsync(
            d_pos, &h_prefill_meta_pinned_[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        MG_CHECK_CUDA(cudaMemcpyAsync(
            d_real_T, &h_prefill_meta_pinned_[1], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else {
        MG_CHECK_CUDA(cudaMemcpyAsync(
            d_tokens, h_tokens, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        MG_CHECK_CUDA(cudaMemcpyAsync(
            d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        MG_CHECK_CUDA(cudaMemcpyAsync(
            d_real_T, &T, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    if (!graph) {
        mg_capture_graph_or_eager(stream, &graph, [&]() {
            forward_tokens_gpu(
                T_bucket, start_pos, slot_id, false, false,
                0, -1, true, true, 0, nullptr, false,
                d_real_T, d_pos);
        });
    }
    if (!graph) {
        if (slot_id < (int)prefill_graph_failed_.size()) {
            prefill_graph_failed_[slot_id][bidx] = true;
        }
        return false;
    }
    MG_CHECK_CUDA(cudaGraphLaunch(graph, stream));
    return true;
}

void MuseGlimmerModel::prewarm_verify_lm_head_lt_plan(int L) {
    if (!use_nvfp4_tc_prefill || L < 2 || L > 16 || !d_act_sc_swiz ||
        tp_size != 1 || pp_cfg.enabled()) {
        return;
    }
    if (decode_lt_lm_head_min_b > 0 &&
        L >= decode_lt_lm_head_min_b && L <= lm_head_bf16_max_m_ &&
        lm_head.sc_swiz && lm_head.N_pad > 0) {
        const int M_pad = ((L + 15) / 16) * 16;
        (void)ensure_fp4_lt_plan(M_pad, lm_head.N_pad, cfg.hidden_size, lm_head.sc_swiz);
    }
}

void MuseGlimmerModel::launch_t1_argmax_f32() {
    if (muse_glimmer_t1_argmax_par_eligible(t1_exact.argmax_par, cfg.vocab_size) &&
        d_t1_argmax_v && d_t1_argmax_i) {
        launch_mg_argmax_f32_t1_par(
            d_logits_f32, cfg.vocab_size, d_t1_argmax_v, d_t1_argmax_i, d_out_ids, stream);
    } else {
        launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
    }
}

void MuseGlimmerModel::launch_verify_argmax_f32(int rows) {
    if (muse_glimmer_verify_argmax_par_eligible(
            use_verify_argmax_par, rows, verify_argmax_max_rows, cfg.vocab_size) &&
        d_verify_argmax_v && d_verify_argmax_i) {
        launch_mg_argmax_f32_batch_par(
            d_logits_f32, rows, cfg.vocab_size, d_verify_argmax_v, d_verify_argmax_i, d_out_ids, stream);
    } else {
        launch_mg_argmax_f32(d_logits_f32, rows, cfg.vocab_size, d_out_ids, stream);
    }
}

void MuseGlimmerModel::linear_proj_nvfp4_lt(
    int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C,
    bool reuse_quant_x, const int32_t* d_real_M,
    const uint8_t* b_fp4_override, const uint8_t* b_sc_swiz_override) {
    const int M_pad = ((M + 15) / 16) * 16;
    const int M_s_pad = ((M_pad + 127) / 128) * 128;
    const int eff_N = (W.N_pad > 0) ? W.N_pad : W.N;
    const uint8_t* b_fp4 = b_fp4_override ? b_fp4_override : d_act_fp4;
    const uint8_t* b_sc = b_sc_swiz_override ? b_sc_swiz_override : d_act_sc_swiz;
    if (!reuse_quant_x) {
        launch_mg_quant_bf16_to_nvfp4_swiz(
            A, d_act_fp4, d_act_sc_swiz, M, M_pad, M_s_pad, W.K, stream, d_real_M, long_prefill_opts_.swiz_fast);
    }
    MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
        fp4_lt_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W.sc_swiz, sizeof(W.sc_swiz)));
    if (prefill_fast_mode == 0 || last_b_scale_ptr_ != b_sc) {
        MG_CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
            fp4_lt_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc)));
        last_b_scale_ptr_ = b_sc;
    }

    // On multi-slot serving (max_slots > 1), dynamic batch_prefill T_total varies continuously;
    // avoid live synchronous cuBLASLt autotune stalls on arbitrary unseen M_pad shapes.
    const bool allow_live_autotune = (max_slots == 1);
    const Fp4LtPlan& plan = ensure_fp4_lt_plan(
        M_pad, eff_N, W.K, W.sc_swiz, b_sc,
        allow_live_autotune ? static_cast<const void*>(W.fp4) : nullptr,
        allow_live_autotune ? static_cast<const void*>(b_fp4) : nullptr,
        allow_live_autotune ? static_cast<void*>(C) : nullptr);
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    MG_CHECK_CUBLAS(cublasLtMatmul(
        cublas_lt, fp4_lt_desc, &alpha,
        W.fp4, plan.layoutA, b_fp4, plan.layoutB,
        &beta, C, plan.layoutD, C, plan.layoutD,
        &plan.algo, d_lt_workspace, lt_workspace_bytes_, stream));
}

void MuseGlimmerModel::linear_proj(
    int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C,
    const __half* pre_scaled_x, bool force_coal256_v2, int max_split_k,
    bool force_coal256_v3, int* out_unreduced_sk) {
    if (out_unreduced_sk) *out_unreduced_sk = 0;
    if (M <= 1 || (M <= 16 && (W.K & 127) != 0)) {
        launch_mg_nvfp4_gemv(A, W.fp4, W.sc, W.global_scale, C, M, W.N, W.K, stream,
                             (M == 1) ? t1_exact.gemv_fast : 0, sm_count_);
        return;
    }
    if (M <= 16) {
        const int max_aq_k = std::max(cfg.hidden_size, tp_q_heads_ * cfg.head_dim);
        const bool v2 = (use_coal256_v2 || force_coal256_v2 || force_coal256_v3) && ((W.K & 255) == 0) &&
                        (pre_scaled_x != nullptr ||
                         (d_a_half_scaled != nullptr && W.K <= max_aq_k) ||
                         (d_mlp_half_scaled != nullptr && W.K <= tp_inter_local_));
        const __half* x_half = nullptr;
        if (v2) {
            if (pre_scaled_x) {
                x_half = pre_scaled_x;
            } else {
                __half* dst = (d_a_half_scaled && W.K <= max_aq_k) ? d_a_half_scaled : d_mlp_half_scaled;
                launch_mg_bf16_to_scaled_half(A, dst, M, W.K, stream);
                x_half = dst;
            }
        }
        launch_mg_nvfp4_bf16_tc_gemm(
            A, W.fp4, W.sc, W.global_scale, C, M, W.N, W.K, stream,
            d_tc_splitk_scratch, coal256_pipe_mode, tc_splitk_scratch_floats_, x_half, v2, max_split_k,
            force_coal256_v3 && v2, out_unreduced_sk);
        return;
    }
    if (!W.resident) {
        launch_mg_dequant_nvfp4_to_bf16(W.fp4, W.sc, 1.0f, d_dequant_scratch, W.N, W.K, stream);
    }
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    MG_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        W.resident ? W.resident : d_dequant_scratch, CUDA_R_16BF, W.K,
        A, CUDA_R_16BF, W.K,
        &beta,
        C, CUDA_R_16BF, W.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void MuseGlimmerModel::ensure_pp_taps_buffer(size_t need_bytes) {
    if (need_bytes == 0u || (d_pp_taps && d_pp_taps_bytes >= need_bytes)) return;
    if (d_pp_taps) {
        gpu_free(d_pp_taps);
        d_pp_taps = nullptr;
        d_pp_taps_bytes = 0;
    }
    d_pp_taps = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(need_bytes));
    d_pp_taps_bytes = need_bytes;
}

void MuseGlimmerModel::scatter_remote_taps(const PpTapBundle& remote, int row_offset) {
    if (!df2.loaded || !d_aux_taps || remote.empty() || remote.hidden_dim != (uint32_t)cfg.hidden_size) return;
    if (row_offset < 0 || row_offset + (int)remote.num_rows > aux_stride) return;
    const size_t D = (size_t)cfg.hidden_size;
    const size_t rows_elems = (size_t)remote.num_rows * D;
    for (size_t ri = 0; ri < remote.layer_ids.size(); ++ri) {
        const uint16_t lid = remote.layer_ids[ri];
        for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
            if (muse_glimmer_dflash2_tap_layer_idx(df2.target_layer_ids[ti]) == (int)lid) {
                __nv_bfloat16* dst = d_aux_taps + (ti * (size_t)aux_stride + (size_t)row_offset) * D;
                const uint16_t* src = remote.data.data() + ri * rows_elems;
                MG_CHECK_CUDA(cudaMemcpyAsync(dst, src, rows_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            }
        }
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::collect_local_pp_taps(const std::vector<uint16_t>& local_taps, int num_rows, PpTapBundle& out) {
    out.clear();
    if (local_taps.empty() || !d_pp_taps || num_rows <= 0) return;
    const size_t D = (size_t)cfg.hidden_size;
    const size_t total_elems = local_taps.size() * (size_t)num_rows * D;
    std::vector<uint16_t> host_buf(total_elems);
    MG_CHECK_CUDA(cudaMemcpyAsync(host_buf.data(), d_pp_taps, total_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    const size_t rows_elems = (size_t)num_rows * D;
    for (size_t i = 0; i < local_taps.size(); ++i) {
        out.append_layer(local_taps[i], (uint32_t)num_rows, (uint32_t)D, false, host_buf.data() + i * rows_elems);
    }
}

void MuseGlimmerModel::check_rdma_ok() const {
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size == 2 && tp_comm.rdma.active() &&
        (tp_comm.rdma.faulted() || tp_comm.rdma.aborted())) {
        throw std::runtime_error("Direct ibverbs RDMA AllReduce transport fault or abort");
    }
#endif
}

void MuseGlimmerModel::allreduce_sub_out_bf16(__nv_bfloat16* buf, size_t elems) {
    if (tp_size <= 1 || elems == 0u) return;
#ifdef WARPGRID_USE_IBVERBS
    if (tp_size == 2 && tp_comm.rdma.active() &&
        elems <= static_cast<size_t>(DsTpRdmaAllReduce::kSlotElems) * 4u) {
        check_rdma_ok();
        const size_t max_chunk = static_cast<size_t>(tp_comm.rdma.max_elems());
        size_t off = 0u;
        while (off < elems) {
            const uint32_t chunk = static_cast<uint32_t>(std::min(max_chunk, elems - off));
            launch_mg_rdma_pack_bf16_signal(
                buf + off, tp_comm.rdma.send_dev(), chunk,
                DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_elems_dev(),
                tp_comm.rdma.ctrl_doorbell_dev(), stream);
            launch_mg_rdma_wait_add_bf16(
                tp_comm.rdma.send_dev(), tp_comm.rdma.recv_dev(), buf + off, chunk,
                DsTpRdmaAllReduce::kSlotElems, DsTpRdmaAllReduce::kSlotMask,
                tp_comm.rdma.seq_dev(), tp_comm.rdma.ctrl_done_dev(),
                tp_comm.rdma.ctrl_abort_dev(), stream);
            off += chunk;
        }
        return;
    }
    if (tp_size == 2 && tp_comm.rdma.big_active() &&
        elems > static_cast<size_t>(DsTpRdmaAllReduce::kSlotElems) * 4u &&
        elems <= static_cast<size_t>(tp_comm.rdma.big_max_elems())) {
        check_rdma_ok();
        const int buf_idx = rdma_big_buf_;
        rdma_big_buf_ ^= 1;
        uint16_t* send_b = tp_comm.rdma.big_send_dev(buf_idx);
        uint16_t* recv_b = tp_comm.rdma.big_recv_dev(buf_idx);
        const uint32_t off_b = tp_comm.rdma.big_buf_byte_off(buf_idx);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            send_b, buf, elems * sizeof(uint16_t), cudaMemcpyDeviceToDevice, stream));
        cuda_gguf::launch_rdma_big_signal(
            off_b, static_cast<uint32_t>(elems * sizeof(uint16_t)), DsTpRdmaAllReduce::kBigJobMask,
            tp_comm.rdma.big_seq_dev(), tp_comm.rdma.ctrl_big_jobs_dev(),
            tp_comm.rdma.ctrl_big_doorbell_dev(), stream);
        cuda_gguf::launch_rdma_big_wait(
            0u, tp_comm.rdma.big_seq_dev(), tp_comm.rdma.ctrl_big_done_dev(),
            tp_comm.rdma.ctrl_abort_dev(), stream);
        cuda_gguf::launch_add_bf16_inplace(
            reinterpret_cast<uint16_t*>(buf), recv_b, elems, stream);
        return;
    }
#endif
    tp_comm.allreduce_sum_bf16(reinterpret_cast<uint16_t*>(buf), elems, stream);
}

void MuseGlimmerModel::forward_tokens_gpu(
    int T, int start_pos, int slot_id, bool graph_t1, bool all_logits,
    int layer_begin, int layer_end, bool run_embed, bool run_lm_head, int aux_tok_offset,
    const std::vector<uint16_t>* pp_tap_layers, bool fused_greedy_argmax,
    const int32_t* d_real_T, const int32_t* d_pos_override) {
    const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1) : layer_end;
    const int D = cfg.hidden_size;
    const int I = (tp_inter_local_ > 0) ? tp_inter_local_ : cfg.intermediate_size;
    const int Hq = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int HD = cfg.head_dim;
    const int Qdim = Hq * HD;
    const int KVdim = Hkv * HD;
    const int32_t* pos_ptr = d_pos_override ? d_pos_override : (graph_t1 ? d_pos : nullptr);
    const bool do_prof = profile_stages && !graph_t1 && (d_real_T == nullptr);
    const int M_pad_T = ((T + 15) / 16) * 16;
    const int M_s_pad_T = ((M_pad_T + 127) / 128) * 128;
    const bool pad_fits_T = (M_pad_T <= max_batch_tokens);
    const bool fused_norm_swiz_D =
        muse_glimmer_prefill_fused_norm_swiz_eligible(prefill_fast_mode, D) &&
        d_act_fp4 != nullptr && d_act_sc_swiz != nullptr;
    const int attn_lt_min_t_eff = muse_glimmer_prefill_attn_min_t_effective(
        mg_prefill_attn_nvfp4_min_t(batch_prefill_mode), prefill_fast_mode);
    const bool swiz_fast = long_prefill_opts_.swiz_fast;
    const int mlp_num_slices = muse_glimmer_prefill_mlp_num_slices(long_prefill_opts_.mlp_slice, T, I);
    const int N_qkvg = Qdim + KVdim + KVdim + Qdim;
    const bool l5_last_layer_m1 = muse_glimmer_prefill_last_layer_m1_eligible(
        long_prefill_opts_.last_layer_m1, eff_end, eff_end, cfg.num_hidden_layers, T,
        run_lm_head, all_logits, df2.loaded,
        (pp_tap_layers != nullptr && !pp_tap_layers->empty()),
        graph_t1, (d_real_T != nullptr || d_pos_override != nullptr), kv_int2, kvqsa_loaded_ || bsa_loaded_, tp_size, pp_cfg.enabled());

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (do_prof) {
        MG_CHECK_CUDA(cudaEventCreate(&ev0));
        MG_CHECK_CUDA(cudaEventCreate(&ev1));
    }
    auto timed = [&](double& acc_ms, auto&& fn) {
        if (!do_prof) {
            fn();
            return;
        }
        MG_CHECK_CUDA(cudaEventRecord(ev0, stream));
        fn();
        MG_CHECK_CUDA(cudaEventRecord(ev1, stream));
        MG_CHECK_CUDA(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        MG_CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
        acc_ms += (double)ms;
    };

    if (run_embed) {
        timed(prof.embed_ms, [&]() {
            launch_mg_embed_norm_nvfp4(
                d_tokens, embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
                d_hidden, T, D, cfg.vocab_size, cfg.rms_norm_eps, stream, d_real_T);
            if (!graph_t1 && d_real_T == nullptr) {
                splice_vision_rows_cuda(slot_id, start_pos, T, D);
            }
        });
    }

    const bool use_v2_T = ((use_coal256_v2 || use_coal256_v3) && T >= 2 && T <= 16 && (D & 255) == 0 &&
                           d_a_half_scaled != nullptr && d_mlp_half_scaled != nullptr);
    const bool use_v3_T = use_v2_T && use_coal256_v3;

    bool qkvg_quant_ready = false;
    timed(prof.norm_ms, [&]() {
        const auto& lw0 = layers[layer_begin];
        const bool l0_qkvg_lt =
            (T >= attn_lt_min_t_eff && pad_fits_T && !all_logits && use_nvfp4_tc_attn &&
             lw0.q_proj.sc_swiz && lw0.k_proj.sc_swiz && lw0.v_proj.sc_swiz && lw0.gate_proj.sc_swiz);
        const bool l0_needs_norm_bf16 =
            (kvqsa_loaded_ && lw0.has_kvqsa) || (l5_last_layer_m1 && layer_begin == eff_end);
        const bool l0_fuse_swiz = fused_norm_swiz_D && l0_qkvg_lt && !use_v2_T;
        launch_mg_rmsnorm(
            d_hidden, lw0.input_layernorm, (l0_fuse_swiz && !l0_needs_norm_bf16) ? nullptr : d_norm,
            T, D, cfg.rms_norm_eps, true, stream,
            use_v2_T ? d_a_half_scaled : nullptr,
            l0_fuse_swiz ? d_act_fp4 : nullptr,
            l0_fuse_swiz ? d_act_sc_swiz : nullptr,
            M_pad_T, M_s_pad_T, d_real_T, swiz_fast);
        qkvg_quant_ready = l0_fuse_swiz;
    });

    const bool verify_splitk_tc_ok = (verify_splitk_tc_splits > 0 &&
        muse_glimmer_verify_splitk_tc_eligible(
            verify_splitk_tc_splits, T, Hq, Hkv, HD,
            attn_splitk.max_rows, attn_splitk.max_Hq, attn_splitk.max_splits) &&
        attn_splitk.m && attn_splitk.l && attn_splitk.o);

    for (int l = layer_begin; l <= eff_end; ++l) {
        const auto& lw = layers[l];

        if (l5_last_layer_m1 && l == eff_end) {
            // L5 (LAST_LAYER_M1): 0-ULP exact final-layer short-circuit.
            // Populates full KV cache for all T tokens [start_pos .. start_pos+T-1],
            // then runs Q/G/Attention/O/PostNorm+PreNorm/MLP/FinalNorm ONLY for row T-1 (M=1).
            const size_t last_d_off = (size_t)(T - 1) * (size_t)D;
            const __nv_bfloat16* d_norm_last = d_norm + last_d_off;
            __nv_bfloat16* d_hidden_last = d_hidden + last_d_off;
            const int last_pos = start_pos + T - 1;
            const bool l5_kv_lt = (T >= attn_lt_min_t_eff && pad_fits_T && use_nvfp4_tc_attn &&
                                   lw.k_proj.sc_swiz && lw.v_proj.sc_swiz);
            bool l5_used_fused_kv = false;
            float l5_kv_alpha = 1.0f;

            timed(prof.qkvg_ms, [&]() {
                if (l5_kv_lt && lw.qkvg_proj.sc_swiz && (2 * KVdim) <= I && HD == 128) {
                    MuseGlimmerNvfp4Weight kv_view{};
                    kv_view.fp4 = lw.k_proj.fp4;
                    kv_view.sc_swiz = lw.k_proj.sc_swiz;
                    kv_view.N = 2 * KVdim;
                    kv_view.N_pad = 2 * KVdim;
                    kv_view.K = D;
                    l5_kv_alpha = muse_glimmer_fused_kv_alpha_ref(
                        lw.k_proj.global_scale, lw.v_proj.global_scale);
                    kv_view.global_scale = l5_kv_alpha;
                    linear_proj_nvfp4_lt(T, d_norm, kv_view, d_mlp_gate, qkvg_quant_ready, nullptr);
                    l5_used_fused_kv = true;
                } else if (l5_kv_lt) {
                    linear_proj_nvfp4_lt(T, d_norm, lw.k_proj, d_k, qkvg_quant_ready, nullptr);
                    linear_proj_nvfp4_lt(T, d_norm, lw.v_proj, d_v, true, nullptr);
                } else {
                    linear_proj(T, d_norm, lw.k_proj, d_k);
                    linear_proj(T, d_norm, lw.v_proj, d_v);
                }
                linear_proj(1, d_norm_last, lw.q_proj, d_q);
                linear_proj(1, d_norm_last, lw.gate_proj, d_gate);
                qkvg_quant_ready = false;
            });

            timed(prof.attn_ms, [&]() {
                const float* rope_lut =
                    ((verify_fast_epilogue_mode > 0 || prefill_fast_mode > 0 || long_prefill_opts_.any_enabled()) &&
                     d_rope_inv_freq && HD == 128 && lw.rope_theta > 0.0f &&
                     lw.rope_theta == rope_inv_freq_theta_)
                        ? d_rope_inv_freq
                        : nullptr;
                const bool fast_qkn = (prefill_fast_mode > 0 || long_prefill_opts_.any_enabled());
                if (l5_used_fused_kv) {
                    launch_mg_qk_norm_rope_kv_write_qkvg(
                        d_mlp_gate, 1.0f,
                        lw.k_proj.global_scale / l5_kv_alpha,
                        lw.v_proj.global_scale / l5_kv_alpha,
                        1.0f,
                        nullptr, nullptr,
                        slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                        nullptr, start_pos, T, 0, Hkv, HD, lw.kv_cap, lw.rope_theta,
                        cfg.rms_norm_eps, cfg.qk_scale_factor, stream, rope_lut, nullptr);
                } else {
                    launch_mg_qk_norm_rope_kv_write(
                        nullptr, d_k, d_v, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                        nullptr, start_pos, T, 0, Hkv, HD, lw.kv_cap, lw.rope_theta,
                        cfg.rms_norm_eps, cfg.qk_scale_factor, stream, rope_lut, fast_qkn, nullptr);
                }
                launch_mg_qk_norm_rope_kv_write(
                    d_q, nullptr, nullptr, nullptr, nullptr,
                    nullptr, last_pos, 1, Hq, 0, HD, lw.kv_cap, lw.rope_theta,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream, rope_lut, fast_qkn, nullptr);
                launch_mg_attn_gated(
                    d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    d_attn_out, nullptr, last_pos, 1, Hq, Hkv, HD, lw.kv_cap,
                    lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                    t1_exact.attn_fast, false, nullptr);
            });

            timed(prof.oproj_ms, [&]() {
                linear_proj(1, d_attn_out, lw.o_proj, d_sub_out);
            });

            timed(prof.norm_ms, [&]() {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_attention_layernorm, d_hidden_last,
                    lw.pre_feedforward_layernorm, d_norm,
                    1, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                    nullptr, nullptr, prefill_fast_mode > 0 || swiz_fast,
                    nullptr, nullptr, 0, 0, nullptr, false, swiz_fast);
            });

            timed(prof.mlp_gu_ms, [&]() {
                launch_mg_nvfp4_gate_up_swiglu(
                    d_norm,
                    lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
                    lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
                    d_mlp_act, 1, I, D, stream, coal256_pipe_mode, t1_exact.gemv_fast, sm_count_);
            });

            timed(prof.mlp_dn_ms, [&]() {
                linear_proj(1, d_mlp_act, lw.mlp_down_proj, d_sub_out);
            });

            timed(prof.norm_ms, [&]() {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden_last,
                    final_norm, d_norm,
                    1, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream,
                    nullptr, nullptr, prefill_fast_mode > 0 || swiz_fast,
                    nullptr, nullptr, 0, 0, nullptr, false, swiz_fast);
            });
            break;
        }

        const bool kv_gqa_quant_layer =
            (kv_dtype == GqaKvDtype::FP8 &&
             l < (int)slots[slot_id].fp8_slots.size() && slots[slot_id].fp8_slots[l].active()) ||
            (kv_dtype == GqaKvDtype::INT4_BMS &&
             l < (int)slots[slot_id].sealkv_slots.size() && slots[slot_id].sealkv_slots[l].active());
        const bool kv_int2_layer =
            muse_glimmer_kv_int2_eligible(kv_int2, lw.is_sliding, HD, cfg.is_nope(l)) &&
            l < (int)slots[slot_id].k_i2_caches.size() && slots[slot_id].k_i2_caches[l];
        const bool use_fused_qkvg_lt =
            long_prefill_opts_.fused_qkvg && T >= attn_lt_min_t_eff && pad_fits_T && !all_logits &&
            use_nvfp4_tc_attn && lw.qkvg_proj.sc_swiz != nullptr && N_qkvg <= I && HD == 128 &&
            !kv_int2_layer && !kv_gqa_quant_layer;

        timed(prof.qkvg_ms, [&]() {
            if (use_fused_qkvg_lt) {
                linear_proj_nvfp4_lt(T, d_norm, lw.qkvg_proj, d_mlp_gate, qkvg_quant_ready, d_real_T);
            } else if (T >= attn_lt_min_t_eff && pad_fits_T && !all_logits && use_nvfp4_tc_attn && lw.q_proj.sc_swiz &&
                lw.k_proj.sc_swiz && lw.v_proj.sc_swiz && lw.gate_proj.sc_swiz) {
                linear_proj_nvfp4_lt(T, d_norm, lw.q_proj, d_q, qkvg_quant_ready, d_real_T);
                linear_proj_nvfp4_lt(T, d_norm, lw.k_proj, d_k, true, d_real_T);
                linear_proj_nvfp4_lt(T, d_norm, lw.v_proj, d_v, true, d_real_T);
                linear_proj_nvfp4_lt(T, d_norm, lw.gate_proj, d_gate, true, d_real_T);
            } else if (T <= 16) {
                launch_mg_nvfp4_gemv_qkvg(
                    d_norm,
                    lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, Qdim, d_q,
                    lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, KVdim, d_k,
                    lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, KVdim, d_v,
                    lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale, Qdim, d_gate,
                    T, D, stream, coal256_pipe_mode, (T == 1) ? t1_exact.gemv_fast : 0, sm_count_,
                    d_tc_splitk_scratch, tc_splitk_scratch_floats_,
                    use_v2_T ? d_a_half_scaled : nullptr, use_v2_T, use_v3_T);
            } else if (lw.qkvg_resident != nullptr && I >= N_qkvg && (Qdim & 7) == 0 && (KVdim & 7) == 0) {
                const float alpha1 = 1.0f;
                const float beta0 = 0.0f;
                MG_CHECK_CUBLAS(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N_qkvg, T, D,
                    &alpha1,
                    lw.qkvg_resident, CUDA_R_16BF, D,
                    d_norm, CUDA_R_16BF, D,
                    &beta0,
                    d_mlp_gate, CUDA_R_16BF, N_qkvg,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                launch_mg_split_qkvg_scale_bf16(
                    d_mlp_gate,
                    d_q, lw.q_proj.global_scale, Qdim,
                    d_k, lw.k_proj.global_scale, KVdim,
                    d_v, lw.v_proj.global_scale, KVdim,
                    d_gate, lw.gate_proj.global_scale, Qdim,
                    T, stream);
            } else {
                linear_proj(T, d_norm, lw.q_proj, d_q);
                linear_proj(T, d_norm, lw.k_proj, d_k);
                linear_proj(T, d_norm, lw.v_proj, d_v);
                linear_proj(T, d_norm, lw.gate_proj, d_gate);
            }
            qkvg_quant_ready = false;
        });

        const bool use_o_lt_layer = (T >= attn_lt_min_t_eff && pad_fits_T && !all_logits &&
                                     use_nvfp4_tc_attn && lw.o_proj.sc_swiz);
        const bool fuse_verify_attn_half = use_v3_T && !use_o_lt_layer && ((Qdim & 255) == 0);
        const bool fuse_attn_nvfp4 =
            !kv_int2_layer && !kv_gqa_quant_layer &&
            muse_glimmer_prefill_attn_fused_quant_eligible(
                long_prefill_opts_.prefill_attn_fused_quant,
                use_o_lt_layer, T, HD, Qdim, verify_splitk_tc_ok,
                kvqsa_loaded_ || bsa_loaded_, lw.has_kvqsa || lw.has_bsa,
                d_act_fp4 != nullptr && d_act_sc_swiz != nullptr);
        const bool will_use_fast_or_v2_attn =
            (prefill_fast_mode > 0) || fuse_attn_nvfp4 ||
            (long_prefill_opts_.prefill_fa2_v2_mode > 0 && T > 384);
        const bool use_qkvg_zero_copy_g = muse_glimmer_qkvg_zero_copy_g_eligible(
            long_prefill_opts_.qkvg_zero_copy_g,
            use_fused_qkvg_lt,
            T, HD, kv_int2_layer, verify_splitk_tc_ok,
            kvqsa_loaded_ || bsa_loaded_, lw.has_kvqsa || lw.has_bsa,
            will_use_fast_or_v2_attn);
        const bool use_qkvg_inplace_q = muse_glimmer_qkvg_inplace_q_eligible(
            long_prefill_opts_.qkvg_inplace_q,
            use_fused_qkvg_lt,
            T, HD, kv_int2_layer, verify_splitk_tc_ok,
            kvqsa_loaded_ || bsa_loaded_, lw.has_kvqsa || lw.has_bsa,
            will_use_fast_or_v2_attn);
        bool attn_wrote_half_scaled = false;
        bool attn_wrote_nvfp4_swiz = false;

        timed(prof.attn_ms, [&]() {
            if (kv_dtype == GqaKvDtype::FP8 &&
                l < (int)slots[slot_id].fp8_slots.size() && slots[slot_id].fp8_slots[l].active()) {
                launch_mg_qk_norm_inplace(d_q, d_k, T, Hq, Hkv, HD, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_gqa_kv_fp8_write(d_k, d_v, slots[slot_id].fp8_slots[l], T, start_pos, pos_ptr, Hkv, HD, stream);
                launch_gqa_attn_fp8(d_q, d_gate, slots[slot_id].fp8_slots[l], d_attn_out, gqa_attn_scratch, T, start_pos, pos_ptr, Hq, Hkv, HD, stream);
                return;
            }
            if (kv_dtype == GqaKvDtype::INT4_BMS &&
                l < (int)slots[slot_id].sealkv_slots.size() && slots[slot_id].sealkv_slots[l].active()) {
                launch_mg_qk_norm_inplace(d_q, d_k, T, Hq, Hkv, HD, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_gqa_kv_sealkv_write(d_k, d_v, slots[slot_id].sealkv_slots[l], T, start_pos, pos_ptr, Hkv, HD, stream);
                launch_gqa_attn_sealkv(d_q, d_gate, slots[slot_id].sealkv_slots[l], d_attn_out, gqa_attn_scratch, T, start_pos, pos_ptr, Hq, Hkv, HD, stream);
                return;
            }
            if (kv_int2_layer) {
                launch_mg_pinforge_qk_norm_encode_kv(
                    d_q, d_k, d_v,
                    slots[slot_id].k_i2_caches[l], slots[slot_id].v_i2_caches[l],
                    slots[slot_id].k_sc_caches[l], slots[slot_id].v_sc_caches[l],
                    slots[slot_id].mu_k_caches[l],
                    pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_mg_pinforge_attn_gated(
                    d_q, d_gate,
                    slots[slot_id].k_i2_caches[l], slots[slot_id].v_i2_caches[l],
                    slots[slot_id].k_sc_caches[l], slots[slot_id].v_sc_caches[l],
                    slots[slot_id].mu_k_caches[l],
                    d_attn_out, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                    stream, &attn_splitk);
                return;
            }
            const float* rope_lut =
                ((verify_fast_epilogue_mode > 0 || prefill_fast_mode > 0 || long_prefill_opts_.any_enabled()) &&
                 d_rope_inv_freq && HD == 128 && lw.rope_theta > 0.0f && lw.rope_theta == rope_inv_freq_theta_)
                    ? d_rope_inv_freq
                    : nullptr;
            if (use_fused_qkvg_lt) {
                const float alpha_ref = lw.qkvg_proj.global_scale;
                launch_mg_qk_norm_rope_kv_write_qkvg(
                    d_mlp_gate,
                    lw.q_proj.global_scale / alpha_ref,
                    lw.k_proj.global_scale / alpha_ref,
                    lw.v_proj.global_scale / alpha_ref,
                    lw.gate_proj.global_scale / alpha_ref,
                    use_qkvg_inplace_q ? d_mlp_gate : d_q,
                    use_qkvg_zero_copy_g ? nullptr : d_gate,
                    slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream, rope_lut, d_real_T,
                    use_qkvg_inplace_q ? N_qkvg : 0);
            } else {
                launch_mg_qk_norm_rope_kv_write(
                    d_q, d_k, d_v, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream, rope_lut, prefill_fast_mode > 0, d_real_T);
            }

            const __nv_bfloat16* attn_q_ptr = use_qkvg_inplace_q ? d_mlp_gate : d_q;
            const int attn_q_stride = use_qkvg_inplace_q ? N_qkvg : 0;
            const __nv_bfloat16* attn_gate_ptr =
                use_qkvg_zero_copy_g ? (d_mlp_gate + (size_t)(Qdim + 2 * KVdim)) : d_gate;
            const int attn_gate_stride = use_qkvg_zero_copy_g ? N_qkvg : 0;
            const float attn_gate_scale =
                use_qkvg_zero_copy_g ? (lw.gate_proj.global_scale / lw.qkvg_proj.global_scale) : 1.0f;

            const bool fast_epilogue = (verify_fast_epilogue_mode > 0);
            const int layer_verify_splits = muse_glimmer_verify_splitk_tc_layer_splits(
                verify_splitk_tc_splits, lw.is_sliding, verify_fast_epilogue_mode == 1);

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
                        d_bsa_sel, d_attn_out, T, start_pos, Hq, Hkv, HD, bs, n_sel, n_loc, stream);
                } else if (verify_splitk_tc_ok) {
                    launch_mg_attn_gated_verify_splitk_tc(
                        d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                        d_attn_out, &attn_splitk, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                        lw.is_sliding ? cfg.sliding_window : 0, layer_verify_splits, stream,
                        fast_epilogue, fuse_verify_attn_half ? d_a_half_scaled : nullptr);
                    attn_wrote_half_scaled = fuse_verify_attn_half;
                } else {
                    launch_mg_attn_gated(
                        attn_q_ptr, attn_gate_ptr, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                        fuse_attn_nvfp4 ? nullptr : d_attn_out,
                        pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                        lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                        (T == 1) ? t1_exact.attn_fast : 0, prefill_fast_mode > 0, d_real_T,
                        fuse_attn_nvfp4 ? d_act_fp4 : nullptr,
                        fuse_attn_nvfp4 ? d_act_sc_swiz : nullptr,
                        M_pad_T, M_s_pad_T,
                        long_prefill_opts_.prefill_fa2_v2_mode,
                        attn_gate_stride, attn_gate_scale, attn_q_stride);
                    attn_wrote_nvfp4_swiz = fuse_attn_nvfp4;
                }
            } else if (kvqsa_loaded_ && lw.has_kvqsa &&
                l < (int)slots[slot_id].kvqsa_k_tails.size() && slots[slot_id].kvqsa_k_tails[l]) {
                const int r = kvqsa_cfg.effective_ratio();
                const int idx_heads = kvqsa_cfg.idx_heads;
                const int idx_dim = kvqsa_cfg.idx_dim;
                const float alpha1 = 1.0f;
                const float beta0 = 0.0f;
                MG_CHECK_CUBLAS(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    idx_dim, T, D,
                    &alpha1,
                    lw.kvqsa_k_proj, CUDA_R_16BF, D,
                    d_norm, CUDA_R_16BF, D,
                    &beta0,
                    d_kvqsa_k, CUDA_R_16BF, idx_dim,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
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
                    MG_CHECK_CUBLAS(cublasGemmEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        idx_heads * idx_dim, T, D,
                        &alpha1,
                        lw.kvqsa_q_proj, CUDA_R_16BF, D,
                        d_norm, CUDA_R_16BF, D,
                        &beta0,
                        d_kvqsa_q, CUDA_R_16BF, idx_heads * idx_dim,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    launch_mg_kvqsa_q_norm(d_kvqsa_q, lw.kvqsa_q_norm, T, idx_heads, idx_dim, cfg.rms_norm_eps, stream);
                    launch_mg_kvqsa_score_blocks(
                        d_kvqsa_q, slots[slot_id].kvqsa_blk_caches[l], d_kvqsa_scores,
                        T, start_pos, max_pin0, idx_heads, idx_dim, r, n_pin, stream);
                    launch_mg_kvqsa_topk_blocks(
                        d_kvqsa_scores, d_kvqsa_sel, T, start_pos, max_pin0, r, n_sel, n_pin, stream);
                    launch_mg_attn_gated_sparse(
                        d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                        d_kvqsa_sel, d_attn_out, T, start_pos, Hq, Hkv, HD, r, n_sel, n_pin, stream);
                } else if (verify_splitk_tc_ok) {
                    launch_mg_attn_gated_verify_splitk_tc(
                        d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                        d_attn_out, &attn_splitk, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                        lw.is_sliding ? cfg.sliding_window : 0, layer_verify_splits, stream,
                        fast_epilogue, fuse_verify_attn_half ? d_a_half_scaled : nullptr);
                    attn_wrote_half_scaled = fuse_verify_attn_half;
                } else {
                    launch_mg_attn_gated(
                        attn_q_ptr, attn_gate_ptr, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                        fuse_attn_nvfp4 ? nullptr : d_attn_out,
                        pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                        lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                        (T == 1) ? t1_exact.attn_fast : 0, prefill_fast_mode > 0, d_real_T,
                        fuse_attn_nvfp4 ? d_act_fp4 : nullptr,
                        fuse_attn_nvfp4 ? d_act_sc_swiz : nullptr,
                        M_pad_T, M_s_pad_T,
                        long_prefill_opts_.prefill_fa2_v2_mode,
                        attn_gate_stride, attn_gate_scale, attn_q_stride);
                    attn_wrote_nvfp4_swiz = fuse_attn_nvfp4;
                }
            } else if (verify_splitk_tc_ok) {
                launch_mg_attn_gated_verify_splitk_tc(
                    d_q, d_gate, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    d_attn_out, &attn_splitk, pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                    lw.is_sliding ? cfg.sliding_window : 0, layer_verify_splits, stream,
                    fast_epilogue, fuse_verify_attn_half ? d_a_half_scaled : nullptr);
                attn_wrote_half_scaled = fuse_verify_attn_half;
            } else {
                launch_mg_attn_gated(
                    attn_q_ptr, attn_gate_ptr, slots[slot_id].k_caches[l], slots[slot_id].v_caches[l],
                    fuse_attn_nvfp4 ? nullptr : d_attn_out,
                    pos_ptr, start_pos, T, Hq, Hkv, HD, lw.kv_cap,
                    lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                    (T == 1) ? t1_exact.attn_fast : 0, prefill_fast_mode > 0, d_real_T,
                    fuse_attn_nvfp4 ? d_act_fp4 : nullptr,
                    fuse_attn_nvfp4 ? d_act_sc_swiz : nullptr,
                    M_pad_T, M_s_pad_T,
                    long_prefill_opts_.prefill_fa2_v2_mode,
                    attn_gate_stride, attn_gate_scale, attn_q_stride);
                attn_wrote_nvfp4_swiz = fuse_attn_nvfp4;
            }
        });

        int o_unreduced_sk = 0;
        timed(prof.oproj_ms, [&]() {
            if (use_o_lt_layer) {
                linear_proj_nvfp4_lt(T, attn_wrote_nvfp4_swiz ? nullptr : d_attn_out, lw.o_proj, d_sub_out,
                                     attn_wrote_nvfp4_swiz, d_real_T);
            } else {
                const bool fuse_o_splitk = use_v3_T && (tp_size == 1) && ((D & 7) == 0);
                linear_proj(T, d_attn_out, lw.o_proj, d_sub_out,
                            attn_wrote_half_scaled ? d_a_half_scaled : nullptr,
                            use_v2_T,
                            muse_glimmer_c1_verify_o_proj_max_splitk(use_v3_T),
                            use_v3_T,
                            fuse_o_splitk ? &o_unreduced_sk : nullptr);
            }
            if (tp_size > 1) {
                allreduce_sub_out_bf16(d_sub_out, (size_t)T * (size_t)D);
            }
        });

        const int mlp_lt_min_t = muse_glimmer_prefill_mlp_min_t_effective(
            mg_prefill_mlp_nvfp4_min_t(batch_prefill_mode), prefill_fast_mode);
        const bool use_mlp_nvfp4 = (T >= mlp_lt_min_t && (((T + 15) / 16) * 16 <= max_batch_tokens) &&
                                    !all_logits && use_nvfp4_tc_prefill &&
                                    lw.mlp_gate_proj.sc_swiz && lw.mlp_up_proj.sc_swiz && lw.mlp_down_proj.sc_swiz);
        const bool use_ffn_w4a4_layer =
            !use_mlp_nvfp4 && !all_logits &&
            muse_glimmer_ffn_w4a4_tc_eligible(use_ffn_w4a4_tc, has_sm120_tc, T, D, I) &&
            d_ffn_x_fp4 != nullptr && d_ffn_x_sc != nullptr &&
            d_ffn_act_fp4 != nullptr && d_ffn_act_sc != nullptr;

        const bool pre_mlp_fuse_swiz =
            fused_norm_swiz_D && use_mlp_nvfp4 && !use_v2_T && !use_ffn_w4a4_layer && (o_unreduced_sk <= 1);
        timed(prof.norm_ms, [&]() {
            const bool skip_norm_pre_mlp = (use_v3_T && !use_ffn_w4a4_layer && !use_mlp_nvfp4) || pre_mlp_fuse_swiz;
            if (o_unreduced_sk > 1) {
                launch_mg_post_norm_res_pre_norm_splitk(
                    d_tc_splitk_scratch, o_unreduced_sk, lw.o_proj.global_scale * 16.0f,
                    lw.post_attention_layernorm, d_hidden,
                    lw.pre_feedforward_layernorm, skip_norm_pre_mlp ? nullptr : d_norm,
                    T, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                    nullptr, (use_v2_T && !use_ffn_w4a4_layer) ? d_a_half_scaled : nullptr);
            } else {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_attention_layernorm, d_hidden,
                    lw.pre_feedforward_layernorm, skip_norm_pre_mlp ? nullptr : d_norm,
                    T, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                    nullptr, (use_v2_T && !use_ffn_w4a4_layer) ? d_a_half_scaled : nullptr,
                    (prefill_fast_mode > 0 || swiz_fast) && T > 1,
                    pre_mlp_fuse_swiz ? d_act_fp4 : nullptr,
                    pre_mlp_fuse_swiz ? d_act_sc_swiz : nullptr,
                    M_pad_T, M_s_pad_T, d_real_T, false, swiz_fast);
            }
        });

        size_t down_in_sc_off = 0u;
        const bool use_mlp_sliced =
            use_mlp_nvfp4 && mlp_num_slices > 1 && ((D & 63) == 0) &&
            muse_glimmer_prefill_down_in_fits_mlp_act(M_pad_T, M_s_pad_T, max_batch_tokens, I, down_in_sc_off);
        uint8_t* down_in_fp4 = use_mlp_sliced ? reinterpret_cast<uint8_t*>(d_mlp_act) : d_act_fp4;
        uint8_t* down_in_sc = use_mlp_sliced
                                  ? (reinterpret_cast<uint8_t*>(d_mlp_act) + down_in_sc_off)
                                  : d_act_sc_swiz;

        timed(prof.mlp_gu_ms, [&]() {
            if (use_ffn_w4a4_layer) {
                const bool gu_use_dyn = (w4a4_act_scale_mode == 2) && (d_w4a4_row_inv_alpha_b != nullptr);
                const float gu_alpha = gu_use_dyn ? 1.0f : muse_glimmer_w4a4_act_pre_scale(
                    w4a4_act_scale_mode == 1,
                    std::max(lw.mlp_gate_proj.input_scale, lw.mlp_up_proj.input_scale),
                    16.0f);
                const float dn_alpha = muse_glimmer_w4a4_act_pre_scale(
                    w4a4_act_scale_mode == 1, lw.mlp_down_proj.input_scale, 16.0f);
                launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
                    d_norm, d_ffn_x_fp4, d_ffn_x_sc,
                    lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale / gu_alpha,
                    lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale / gu_alpha,
                    d_ffn_act_fp4, d_ffn_act_sc, nullptr,
                    T, I, D, stream,
                    use_gate_up_sk2 ? d_gate_up_splitk : nullptr,
                    use_gate_up_sk2 ? gate_up_splitk_floats_ : 0u,
                    gu_alpha, dn_alpha,
                    gu_use_dyn ? d_w4a4_row_inv_alpha_b : nullptr);
            } else if (T <= 16 && !use_mlp_nvfp4) {
                const bool use_gu_sk2 = use_v2_T && use_gate_up_sk2 && d_gate_up_splitk != nullptr;
                const bool skip_mlp_bf16 = use_v3_T && ((I & 255) == 0);
                launch_mg_nvfp4_gate_up_swiglu(
                    d_norm,
                    lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
                    lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
                    skip_mlp_bf16 ? nullptr : d_mlp_act, T, I, D, stream, coal256_pipe_mode, (T == 1) ? t1_exact.gemv_fast : 0, sm_count_,
                    use_v2_T ? d_a_half_scaled : nullptr,
                    use_v2_T ? d_mlp_half_scaled : nullptr,
                    use_v2_T,
                    use_gu_sk2 ? d_gate_up_splitk : nullptr,
                    use_gu_sk2 ? gate_up_splitk_floats_ : 0u,
                    use_v3_T);
            } else if (use_mlp_sliced) {
                const int I_slice = I / mlp_num_slices;
                bool x_quant_ready = pre_mlp_fuse_swiz;
                for (int s = 0; s < mlp_num_slices; ++s) {
                    const int row_start = s * I_slice;
                    size_t w_fp4_off = 0u, w_sc_off = 0u;
                    (void)muse_glimmer_prefill_mlp_slice_offsets(row_start, I_slice, I, D, w_fp4_off, w_sc_off);
                    MuseGlimmerNvfp4Weight wg_s{};
                    wg_s.fp4 = lw.mlp_gate_proj.fp4 + w_fp4_off;
                    wg_s.sc_swiz = lw.mlp_gate_proj.sc_swiz + w_sc_off;
                    wg_s.N = I_slice;
                    wg_s.N_pad = I_slice;
                    wg_s.K = D;
                    wg_s.global_scale = lw.mlp_gate_proj.global_scale;

                    MuseGlimmerNvfp4Weight wu_s{};
                    wu_s.fp4 = lw.mlp_up_proj.fp4 + w_fp4_off;
                    wu_s.sc_swiz = lw.mlp_up_proj.sc_swiz + w_sc_off;
                    wu_s.N = I_slice;
                    wu_s.N_pad = I_slice;
                    wu_s.K = D;
                    wu_s.global_scale = lw.mlp_up_proj.global_scale;

                    linear_proj_nvfp4_lt(T, d_norm, wg_s, d_mlp_gate, x_quant_ready, d_real_T);
                    x_quant_ready = true;
                    linear_proj_nvfp4_lt(T, d_norm, wu_s, d_mlp_up, true, d_real_T);
                    launch_mg_swiglu_quant_nvfp4_swiz_slice(
                        d_mlp_gate, d_mlp_up, down_in_fp4, down_in_sc,
                        T, M_pad_T, M_s_pad_T, I_slice, I, row_start, stream, d_real_T);
                }
            } else if (use_mlp_nvfp4 && long_prefill_opts_.fused_gate_up &&
                       lw.mlp_gate_up_proj.sc_swiz != nullptr && d_mlp_gate_up != nullptr) {
                linear_proj_nvfp4_lt(T, d_norm, lw.mlp_gate_up_proj, d_mlp_gate_up, pre_mlp_fuse_swiz, d_real_T);
                const float gu_alpha = lw.mlp_gate_up_proj.global_scale;
                launch_mg_swiglu_quant_nvfp4_swiz(
                    d_mlp_gate_up, d_mlp_gate_up + (size_t)I, d_act_fp4, d_act_sc_swiz,
                    T, M_pad_T, M_s_pad_T, I, stream, d_real_T, true,
                    2 * I,
                    lw.mlp_gate_proj.global_scale / gu_alpha,
                    lw.mlp_up_proj.global_scale / gu_alpha);
            } else if (use_mlp_nvfp4) {
                linear_proj_nvfp4_lt(T, d_norm, lw.mlp_gate_proj, d_mlp_gate, pre_mlp_fuse_swiz, d_real_T);
                linear_proj_nvfp4_lt(T, d_norm, lw.mlp_up_proj, d_mlp_up, true, d_real_T);
                launch_mg_swiglu_quant_nvfp4_swiz(
                    d_mlp_gate, d_mlp_up, d_act_fp4, d_act_sc_swiz, T, M_pad_T, M_s_pad_T, I, stream, d_real_T,
                    swiz_fast || long_prefill_opts_.mlp_slice > 0);
            } else {
                linear_proj(T, d_norm, lw.mlp_gate_proj, d_mlp_gate);
                linear_proj(T, d_norm, lw.mlp_up_proj, d_mlp_up);
                launch_mg_swiglu(d_mlp_gate, d_mlp_up, d_mlp_act, T * I, stream);
            }
        });

        int dn_unreduced_sk = 0;
        const bool fuse_dn_splitk = use_v3_T && (tp_size == 1) && ((D & 7) == 0) &&
                                    (l < eff_end || (run_lm_head && all_logits));
        timed(prof.mlp_dn_ms, [&]() {
            if (use_ffn_w4a4_layer) {
                const float dn_alpha = muse_glimmer_w4a4_act_pre_scale(
                    w4a4_act_scale_mode == 1, lw.mlp_down_proj.input_scale, 16.0f);
                launch_mg_nvfp4_w4a4_tc_gemm(
                    d_ffn_act_fp4, d_ffn_act_sc,
                    lw.mlp_down_proj.fp4, lw.mlp_down_proj.sc, lw.mlp_down_proj.global_scale / dn_alpha,
                    d_sub_out, d_tc_splitk_scratch, tc_splitk_scratch_floats_,
                    T, D, I, stream);
            } else if (use_mlp_nvfp4) {
                linear_proj_nvfp4_lt(T, nullptr, lw.mlp_down_proj, d_sub_out, true, d_real_T,
                                     use_mlp_sliced ? down_in_fp4 : nullptr,
                                     use_mlp_sliced ? down_in_sc : nullptr);
            } else {
                linear_proj(T, d_mlp_act, lw.mlp_down_proj, d_sub_out,
                            (use_v2_T && (I & 255) == 0) ? d_mlp_half_scaled : nullptr,
                            use_v2_T,
                            muse_glimmer_c1_verify_down_proj_max_splitk(use_v3_T),
                            use_v3_T,
                            fuse_dn_splitk ? &dn_unreduced_sk : nullptr);
            }
            if (tp_size > 1) {
                allreduce_sub_out_bf16(d_sub_out, (size_t)T * (size_t)D);
            }
        });

        int inline_tap_ti = -1;
        __nv_bfloat16* inline_tap_dst = nullptr;
        if (verify_fast_epilogue_mode > 0 && df2.loaded && d_aux_taps) {
            const size_t aux_off = (size_t)std::max(0, aux_tok_offset);
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (muse_glimmer_dflash2_tap_layer_idx(df2.target_layer_ids[ti]) == l) {
                    inline_tap_ti = (int)ti;
                    inline_tap_dst = d_aux_taps + (ti * (size_t)aux_stride + aux_off) * (size_t)D;
                    break;
                }
            }
        }

        timed(prof.norm_ms, [&]() {
            if (l < eff_end) {
                const auto& lwn = layers[l + 1];
                const bool next_qkvg_lt =
                    (T >= attn_lt_min_t_eff && pad_fits_T && !all_logits && use_nvfp4_tc_attn &&
                     lwn.q_proj.sc_swiz && lwn.k_proj.sc_swiz && lwn.v_proj.sc_swiz && lwn.gate_proj.sc_swiz);
                const bool next_needs_norm_bf16 =
                    (kvqsa_loaded_ && lwn.has_kvqsa) || (l5_last_layer_m1 && (l + 1 == eff_end));
                const bool next_fuse_swiz = fused_norm_swiz_D && next_qkvg_lt && !use_v2_T && (dn_unreduced_sk <= 1);
                const bool next_reads_norm =
                    next_needs_norm_bf16 ||
                    (T >= attn_lt_min_t_eff && pad_fits_T && !all_logits && use_nvfp4_tc_attn);
                const bool skip_norm_next =
                    (use_v3_T && !next_reads_norm) || (next_fuse_swiz && !next_needs_norm_bf16);
                if (dn_unreduced_sk > 1) {
                    launch_mg_post_norm_res_pre_norm_splitk(
                        d_tc_splitk_scratch, dn_unreduced_sk, lw.mlp_down_proj.global_scale * 16.0f,
                        lw.post_feedforward_layernorm, d_hidden,
                        lwn.input_layernorm, skip_norm_next ? nullptr : d_norm,
                        T, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                        inline_tap_dst, use_v2_T ? d_a_half_scaled : nullptr);
                    qkvg_quant_ready = false;
                } else {
                    launch_mg_post_norm_res_pre_norm(
                        d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                        lwn.input_layernorm, skip_norm_next ? nullptr : d_norm,
                        T, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                        inline_tap_dst, use_v2_T ? d_a_half_scaled : nullptr,
                        (prefill_fast_mode > 0 || swiz_fast) && T > 1,
                        next_fuse_swiz ? d_act_fp4 : nullptr,
                        next_fuse_swiz ? d_act_sc_swiz : nullptr,
                        M_pad_T, M_s_pad_T, d_real_T, false, swiz_fast);
                    qkvg_quant_ready = next_fuse_swiz;
                }
            } else if (!run_lm_head) {
                inline_tap_ti = -1;
                launch_mg_centered_rmsnorm_residual_add(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden, T, D, cfg.post_norm_eps, stream);
            } else if (all_logits) {
                const bool lm_reads_norm =
                    (use_nvfp4_tc_prefill && decode_lt_lm_head_min_b > 0 &&
                     T >= decode_lt_lm_head_min_b && T <= lm_head_bf16_max_m_ &&
                     lm_head.sc_swiz && d_lm_head_bf16) ||
                    (T == 1);
                const bool skip_norm_lm = use_v3_T && !lm_reads_norm;
                if (dn_unreduced_sk > 1) {
                    launch_mg_post_norm_res_pre_norm_splitk(
                        d_tc_splitk_scratch, dn_unreduced_sk, lw.mlp_down_proj.global_scale * 16.0f,
                        lw.post_feedforward_layernorm, d_hidden,
                        final_norm, skip_norm_lm ? nullptr : d_norm,
                        T, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream,
                        inline_tap_dst, use_v2_T ? d_a_half_scaled : nullptr);
                } else {
                    launch_mg_post_norm_res_pre_norm(
                        d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                        final_norm, skip_norm_lm ? nullptr : d_norm,
                        T, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream,
                        inline_tap_dst, use_v2_T ? d_a_half_scaled : nullptr);
                }
            } else if (T == 1) {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                    final_norm, d_norm,
                    1, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream,
                    inline_tap_dst, nullptr);
            } else if (prefill_fast_mode > 0 && !df2.loaded &&
                       (pp_tap_layers == nullptr || pp_tap_layers->empty())) {
                inline_tap_ti = -1;
                if (d_real_T != nullptr) {
                    launch_mg_post_norm_res_pre_norm(
                        d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                        final_norm, d_norm,
                        T, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream,
                        nullptr, nullptr, true, nullptr, nullptr, 0, 0, d_real_T, true, swiz_fast);
                } else {
                    const size_t last_off = (size_t)(T - 1) * (size_t)D;
                    launch_mg_post_norm_res_pre_norm(
                        d_sub_out + last_off, lw.post_feedforward_layernorm, d_hidden + last_off,
                        final_norm, d_norm,
                        1, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream,
                        nullptr, nullptr, true, nullptr, nullptr, 0, 0, nullptr, false, swiz_fast);
                }
            } else {
                inline_tap_ti = -1;
                launch_mg_centered_rmsnorm_residual_add(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden, T, D, cfg.post_norm_eps, stream);
                const __nv_bfloat16* last_h = d_hidden + (size_t)(T - 1) * (size_t)D;
                launch_mg_rmsnorm(last_h, final_norm, d_norm, 1, D, cfg.rms_norm_eps, false, stream);
            }
        });

        if (df2.loaded && d_aux_taps) {
            const size_t aux_off = (size_t)std::max(0, aux_tok_offset);
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if ((int)ti == inline_tap_ti) continue;
                if (muse_glimmer_dflash2_tap_layer_idx(df2.target_layer_ids[ti]) == l) {
                    __nv_bfloat16* dst = d_aux_taps + (ti * (size_t)aux_stride + aux_off) * (size_t)D;
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        dst, d_hidden, sizeof(__nv_bfloat16) * (size_t)T * (size_t)D,
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        if (pp_tap_layers != nullptr && !pp_tap_layers->empty() && d_pp_taps) {
            for (size_t ti = 0; ti < pp_tap_layers->size(); ++ti) {
                if ((int)(*pp_tap_layers)[ti] == l) {
                    __nv_bfloat16* dst = d_pp_taps + ti * (size_t)T * (size_t)D;
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        dst, d_hidden, sizeof(__nv_bfloat16) * (size_t)T * (size_t)D,
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    if (run_lm_head) {
        timed(prof.lm_head_ms, [&]() {
            const int M_logits = all_logits ? T : 1;
            const bool do_fused_argmax =
                fused_greedy_argmax && all_logits &&
                muse_glimmer_fused_lm_head_argmax_eligible(
                    verify_fast_epilogue_mode > 0, decode_lt_lm_head_min_b, M_logits, cfg.vocab_size, D,
                    lm_head.global_scale, cfg.output_multiplier) &&
                d_lm_argmax_part_v != nullptr && d_lm_argmax_part_i != nullptr;
            if (do_fused_argmax) {
                launch_mg_nvfp4_lm_head_argmax(
                    d_norm, use_v2_T ? d_a_half_scaled : nullptr,
                    lm_head.fp4, lm_head.sc,
                    d_lm_argmax_part_v, d_lm_argmax_part_i, d_out_ids,
                    M_logits, cfg.vocab_size, D, stream, use_v3_T);
            } else if (use_nvfp4_tc_prefill && decode_lt_lm_head_min_b > 0 &&
                M_logits >= decode_lt_lm_head_min_b && M_logits <= lm_head_bf16_max_m_ &&
                lm_head.sc_swiz && d_lm_head_bf16) {
                linear_proj_nvfp4_lt(M_logits, d_norm, lm_head, d_lm_head_bf16, false);
                launch_mg_bf16_logits_to_f32_softcap(
                    d_lm_head_bf16, d_logits_f32, M_logits, cfg.vocab_size, lm_head.N_pad,
                    cfg.output_multiplier, logit_softcap_, stream);
            } else {
                const bool use_v2_lm = use_v2_T && (M_logits >= 2);
                const bool use_v3_lm = use_v3_T && (M_logits >= 2);
                const int lm_t1_gemv_fast =
                    (M_logits == 1)
                        ? ((prefill_fast_mode >= 3 && T > 1 && t1_exact.gemv_fast == 0) ? 1 : t1_exact.gemv_fast)
                        : 0;
                launch_mg_nvfp4_lm_head_softcap(
                    d_norm, lm_head.fp4, lm_head.sc, lm_head.global_scale,
                    cfg.output_multiplier, logit_softcap_,
                    d_logits_f32, M_logits, cfg.vocab_size, D, stream,
                    coal256_pipe_mode, lm_t1_gemv_fast, sm_count_,
                    use_v2_lm ? d_a_half_scaled : nullptr, use_v2_lm, use_v3_lm);
            }
        });
    }

    if (do_prof) {
        prof.steps++;
        MG_CHECK_CUDA(cudaEventDestroy(ev0));
        MG_CHECK_CUDA(cudaEventDestroy(ev1));
    }
}

void MuseGlimmerModel::linear_proj_batch_reuse_dequant(
    const int* h_offsets, const int* h_lens, int K,
    const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C,
    bool allow_nvfp4_ge256) {
    bool any_dequant = false;
    for (int i = 0; i < K; ++i) {
        const int ti = h_lens[i];
        const bool use_lt = allow_nvfp4_ge256 && ti >= 256 && W.sc_swiz != nullptr;
        if (ti > 16 && !use_lt) {
            any_dequant = true;
            break;
        }
    }
    if (any_dequant && !W.resident) {
        launch_mg_dequant_nvfp4_to_bf16(W.fp4, W.sc, 1.0f, d_dequant_scratch, W.N, W.K, stream);
    }
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    for (int i = 0; i < K; ++i) {
        const int ti = h_lens[i];
        const size_t off = (size_t)h_offsets[i];
        const __nv_bfloat16* Ai = A + off * (size_t)W.K;
        __nv_bfloat16* Ci = C + off * (size_t)W.N;
        if (ti <= 16) {
            linear_proj(ti, Ai, W, Ci);
        } else if (allow_nvfp4_ge256 && ti >= 256 && W.sc_swiz != nullptr) {
            linear_proj_nvfp4_lt(ti, Ai, W, Ci, false);
        } else {
            MG_CHECK_CUBLAS(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                W.N, ti, W.K,
                &alpha,
                W.resident ? W.resident : d_dequant_scratch, CUDA_R_16BF, W.K,
                Ai, CUDA_R_16BF, W.K,
                &beta,
                Ci, CUDA_R_16BF, W.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

void MuseGlimmerModel::linear_proj_packed_bf16(
    int M, const __nv_bfloat16* A, const MuseGlimmerNvfp4Weight& W, __nv_bfloat16* C) {
    if (!W.resident) {
        if (M <= 16) {
            linear_proj(M, A, W, C);
            return;
        }
        launch_mg_dequant_nvfp4_to_bf16(W.fp4, W.sc, 1.0f, d_dequant_scratch, W.N, W.K, stream);
    }
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    MG_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        W.resident ? W.resident : d_dequant_scratch, CUDA_R_16BF, W.K,
        A, CUDA_R_16BF, W.K,
        &beta,
        C, CUDA_R_16BF, W.N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void MuseGlimmerModel::forward_batch_prefill_gpu(
    const int32_t* h_tokens, const int* h_offsets, const int* h_lens,
    const int* h_slots, const int* h_start_pos, int K, int T_total) {
    if (K <= 0 || T_total <= 0) return;
    if (!batch_prefill_enabled()) {
        throw std::runtime_error("forward_batch_prefill_gpu: unsupported configuration or disabled");
    }
    if (K > batch_prefill_max_seqs() || T_total > max_batch_tokens) {
        throw std::runtime_error("forward_batch_prefill_gpu: K or T_total exceeds allocated capacity");
    }
    for (int i = 0; i < K; ++i) {
        if (h_slots[i] < 0 || h_slots[i] >= max_slots ||
            std::find(h_slots, h_slots + i, h_slots[i]) != h_slots + i ||
            !batch_prefill_slice_supported(h_lens[i]) || h_offsets[i] < 0 ||
            h_offsets[i] > T_total - h_lens[i] ||
            h_offsets[i] != (i ? h_offsets[i - 1] + h_lens[i - 1] : 0) ||
            (i == K - 1 && h_offsets[i] + h_lens[i] != T_total) ||
            h_start_pos[i] < 0 || h_start_pos[i] > max_seq_len - h_lens[i] ||
            slot_vision_overlaps_cuda(h_slots[i], h_start_pos[i], h_lens[i])) {
            throw std::runtime_error("forward_batch_prefill_gpu: invalid sequence slice or slot");
        }
    }
    for (int i = 0; i < K; ++i) {
        record_ngram_tokens(h_slots[i], h_start_pos[i], h_tokens + h_offsets[i], h_lens[i]);
    }

    const int D = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int Hq = cfg.num_attention_heads;
    const int Hkv = cfg.num_key_value_heads;
    const int HD = cfg.head_dim;
    const int Qdim = Hq * HD;
    const int KVdim = Hkv * HD;
    const int last_layer = cfg.num_hidden_layers - 1;

    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)T_total * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_mg_embed_norm_nvfp4(
        d_tokens, embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
        d_hidden, T_total, D, cfg.vocab_size, cfg.rms_norm_eps, stream);
    launch_mg_rmsnorm(d_hidden, layers[0].input_layernorm, d_norm, T_total, D, cfg.rms_norm_eps, true, stream);

    // Quantizing activations is a separate, approximate experiment.
    const bool nvfp4 = mg_can_pack_nvfp4(batch_prefill_mode == MgBatchPrefillMode::PackedNvfp4,
                                         use_nvfp4_tc_attn, use_nvfp4_tc_prefill,
                                         h_offsets, h_lens, K, T_total);
    const bool nvfp4_ffn = mg_can_pack_nvfp4_ffn(batch_prefill_mode == MgBatchPrefillMode::Nvfp4Ffn,
                                                 use_nvfp4_tc_prefill,
                                                 h_offsets, h_lens, K, T_total);
    const bool packed = pack_bf16_prefill && batch_prefill_mode == MgBatchPrefillMode::Exact &&
                        mg_can_pack_bf16(h_offsets, h_lens, K, T_total);

    // Unified V3 Pillar 2: Pre-upload tiny ragged prefill metadata ONCE before the 52-layer loop!
    int pf_total_q_tiles = 0;
    bool use_ragged_pf = false;
    if (use_prefill_ragged && HD == 128 && d_pf_tok_off && d_pf_tile_meta &&
        h_pf_meta_pinned && h_pf_tile_meta_pinned && h_slots_pinned &&
        d_batch_slots && d_slot_k_ptrs && d_batch_k_ptrs) {
        int q_tiles = 0;
        for (int i = 0; i < K; ++i) {
            q_tiles += (h_lens[i] + 63) / 64;
        }
        if (q_tiles > 0 && q_tiles <= pf_tile_meta_cap_) {
            const int pf_stride = std::max(16, max_slots);
            for (int i = 0; i < K; ++i) {
                h_slots_pinned[i] = h_slots[i];
                h_pf_meta_pinned[i] = h_offsets[i];
                h_pf_meta_pinned[pf_stride + i] = h_lens[i];
                h_pf_meta_pinned[2 * pf_stride + i] = h_start_pos[i];
            }
            int tidx = 0;
            for (int i = 0; i < K; ++i) {
                for (int qb = 0; qb < h_lens[i]; qb += 64) {
                    h_pf_tile_meta_pinned[tidx++] = make_int2(i, qb);
                }
            }
            pf_total_q_tiles = q_tiles;
            MG_CHECK_CUDA(cudaMemcpyAsync(
                d_batch_slots, h_slots_pinned, (size_t)K * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(
                d_pf_tok_off, h_pf_meta_pinned, (size_t)(3 * pf_stride) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(
                d_pf_tile_meta, h_pf_tile_meta_pinned, (size_t)pf_total_q_tiles * sizeof(int2), cudaMemcpyHostToDevice, stream));
            launch_mg_gather_kv_ptrs(
                d_batch_slots, d_slot_k_ptrs, d_slot_v_ptrs,
                d_batch_k_ptrs, d_batch_v_ptrs,
                K, 0, last_layer, cfg.num_hidden_layers, stream);
            use_ragged_pf = true;
        }
    }

    for (int l = 0; l <= last_layer; ++l) {
        const auto& lw = layers[l];

        const bool allow_qkvg_lt = use_nvfp4_tc_attn && lw.q_proj.sc_swiz &&
                                   lw.k_proj.sc_swiz && lw.v_proj.sc_swiz && lw.gate_proj.sc_swiz;
        bool all_gt16 = true;
        for (int i = 0; i < K; ++i) {
            if (h_lens[i] <= 16) { all_gt16 = false; break; }
        }
        const bool packed_lt = nvfp4 && allow_qkvg_lt && lw.o_proj.sc_swiz &&
                               lw.mlp_gate_proj.sc_swiz && lw.mlp_up_proj.sc_swiz && lw.mlp_down_proj.sc_swiz;
        const int N_qkvg = Qdim + KVdim + KVdim + Qdim;
        if (packed_lt) {
            linear_proj_nvfp4_lt(T_total, d_norm, lw.q_proj, d_q, false);
            linear_proj_nvfp4_lt(T_total, d_norm, lw.k_proj, d_k, true);
            linear_proj_nvfp4_lt(T_total, d_norm, lw.v_proj, d_v, true);
            linear_proj_nvfp4_lt(T_total, d_norm, lw.gate_proj, d_gate, true);
        } else if (nvfp4_ffn) {
            if (lw.qkvg_resident != nullptr && I >= N_qkvg && (Qdim & 7) == 0 && (KVdim & 7) == 0) {
                const float alpha1 = 1.0f;
                const float beta0 = 0.0f;
                MG_CHECK_CUBLAS(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    N_qkvg, T_total, D,
                    &alpha1,
                    lw.qkvg_resident, CUDA_R_16BF, D,
                    d_norm, CUDA_R_16BF, D,
                    &beta0,
                    d_mlp_gate, CUDA_R_16BF, N_qkvg,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                launch_mg_split_qkvg_scale_bf16(
                    d_mlp_gate,
                    d_q, lw.q_proj.global_scale, Qdim,
                    d_k, lw.k_proj.global_scale, KVdim,
                    d_v, lw.v_proj.global_scale, KVdim,
                    d_gate, lw.gate_proj.global_scale, Qdim,
                    T_total, stream);
            } else {
                linear_proj_packed_bf16(T_total, d_norm, lw.q_proj, d_q);
                linear_proj_packed_bf16(T_total, d_norm, lw.k_proj, d_k);
                linear_proj_packed_bf16(T_total, d_norm, lw.v_proj, d_v);
                linear_proj_packed_bf16(T_total, d_norm, lw.gate_proj, d_gate);
            }
            packed_prefill_projections += 4;
        } else if (all_gt16) {
            linear_proj_batch_reuse_dequant(h_offsets, h_lens, K, d_norm, lw.q_proj, d_q, allow_qkvg_lt);
            linear_proj_batch_reuse_dequant(h_offsets, h_lens, K, d_norm, lw.k_proj, d_k, allow_qkvg_lt);
            linear_proj_batch_reuse_dequant(h_offsets, h_lens, K, d_norm, lw.v_proj, d_v, allow_qkvg_lt);
            linear_proj_batch_reuse_dequant(h_offsets, h_lens, K, d_norm, lw.gate_proj, d_gate, allow_qkvg_lt);
        } else {
            for (int i = 0; i < K; ++i) {
                const int ti = h_lens[i];
                const size_t off = (size_t)h_offsets[i];
                const __nv_bfloat16* x_i = d_norm + off * (size_t)D;
                if (ti <= 16) {
                    launch_mg_nvfp4_gemv_qkvg(
                        x_i,
                        lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, Qdim, d_q + off * (size_t)Qdim,
                        lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, KVdim, d_k + off * (size_t)KVdim,
                        lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, KVdim, d_v + off * (size_t)KVdim,
                        lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale, Qdim, d_gate + off * (size_t)Qdim,
                        ti, D, stream);
                } else if (ti >= 256 && allow_qkvg_lt) {
                    linear_proj_nvfp4_lt(ti, x_i, lw.q_proj, d_q + off * (size_t)Qdim, false);
                    linear_proj_nvfp4_lt(ti, x_i, lw.k_proj, d_k + off * (size_t)KVdim, true);
                    linear_proj_nvfp4_lt(ti, x_i, lw.v_proj, d_v + off * (size_t)KVdim, true);
                    linear_proj_nvfp4_lt(ti, x_i, lw.gate_proj, d_gate + off * (size_t)Qdim, true);
                } else {
                    linear_proj(ti, x_i, lw.q_proj, d_q + off * (size_t)Qdim);
                    linear_proj(ti, x_i, lw.k_proj, d_k + off * (size_t)KVdim);
                    linear_proj(ti, x_i, lw.v_proj, d_v + off * (size_t)KVdim);
                    linear_proj(ti, x_i, lw.gate_proj, d_gate + off * (size_t)Qdim);
                }
            }
        }

        const int sw = lw.is_sliding ? cfg.sliding_window : 0;
        if (use_ragged_pf) {
            __nv_bfloat16** k_ptrs_l = d_batch_k_ptrs + (size_t)l * (size_t)K;
            __nv_bfloat16** v_ptrs_l = d_batch_v_ptrs + (size_t)l * (size_t)K;
            const float* rope_lut = (d_rope_inv_freq && HD == 128 &&
                                     lw.rope_theta > 0.0f && lw.rope_theta == rope_inv_freq_theta_)
                                        ? d_rope_inv_freq
                                        : nullptr;
            launch_mg_qk_norm_rope_kv_write_ragged(
                d_q, d_k, d_v, k_ptrs_l, v_ptrs_l,
                d_pf_tok_off, d_pf_lens, d_pf_start_pos,
                K, T_total, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta,
                cfg.rms_norm_eps, cfg.qk_scale_factor, stream, rope_lut);
            launch_mg_attn_gated_prefill_tc_ragged(
                d_q, d_gate, k_ptrs_l, v_ptrs_l, d_attn_out,
                d_pf_tok_off, d_pf_lens, d_pf_start_pos, d_pf_tile_meta,
                pf_total_q_tiles, Hq, Hkv, lw.kv_cap, sw, stream);
        } else {
            for (int i = 0; i < K; ++i) {
                const size_t off = (size_t)h_offsets[i];
                const int ti = h_lens[i];
                const int sid = h_slots[i];
                const int spos = h_start_pos[i];
                launch_mg_qk_norm_rope_kv_write(
                    d_q + off * (size_t)Qdim,
                    d_k + off * (size_t)KVdim,
                    d_v + off * (size_t)KVdim,
                    slots[sid].k_caches[l], slots[sid].v_caches[l],
                    nullptr, spos, ti, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta,
                    cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
                launch_mg_attn_gated(
                    d_q + off * (size_t)Qdim,
                    d_gate + off * (size_t)Qdim,
                    slots[sid].k_caches[l], slots[sid].v_caches[l],
                    d_attn_out + off * (size_t)Qdim,
                    nullptr, spos, ti, Hq, Hkv, HD, lw.kv_cap, sw, stream, &attn_splitk);
            }
        }

        if (packed_lt) {
            linear_proj_nvfp4_lt(T_total, d_attn_out, lw.o_proj, d_sub_out, false);
        } else if (nvfp4_ffn) {
            linear_proj_packed_bf16(T_total, d_attn_out, lw.o_proj, d_sub_out);
            ++packed_prefill_projections;
        } else {
            linear_proj_batch_reuse_dequant(
                h_offsets, h_lens, K, d_attn_out, lw.o_proj, d_sub_out, use_nvfp4_tc_attn);
        }

        launch_mg_post_norm_res_pre_norm(
            d_sub_out, lw.post_attention_layernorm, d_hidden,
            lw.pre_feedforward_layernorm, d_norm,
            T_total, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);

        const bool allow_mlp_lt = use_nvfp4_tc_prefill &&
                                  lw.mlp_gate_proj.sc_swiz && lw.mlp_up_proj.sc_swiz && lw.mlp_down_proj.sc_swiz;
        bool all_w4a16_gt16 = true;
        for (int i = 0; i < K; ++i) {
            if (h_lens[i] <= 16 || (allow_mlp_lt && h_lens[i] >= 256)) {
                all_w4a16_gt16 = false;
                break;
            }
        }
        if (packed_lt || (nvfp4_ffn && allow_mlp_lt)) {
            linear_proj_nvfp4_lt(T_total, d_norm, lw.mlp_gate_proj, d_mlp_gate, false);
            linear_proj_nvfp4_lt(T_total, d_norm, lw.mlp_up_proj, d_mlp_up, true);
            const int padded = ((T_total + 15) / 16) * 16;
            launch_mg_swiglu_quant_nvfp4_swiz(
                d_mlp_gate, d_mlp_up, d_act_fp4, d_act_sc_swiz,
                T_total, padded, ((padded + 127) / 128) * 128, I, stream);
            linear_proj_nvfp4_lt(T_total, nullptr, lw.mlp_down_proj, d_sub_out, true);
            ++nvfp4_prefill_layers;
        } else if (nvfp4_ffn) {
            linear_proj_packed_bf16(T_total, d_norm, lw.mlp_gate_proj, d_mlp_gate);
            linear_proj_packed_bf16(T_total, d_norm, lw.mlp_up_proj, d_mlp_up);
            launch_mg_swiglu(d_mlp_gate, d_mlp_up, d_mlp_act, T_total * I, stream);
            linear_proj_packed_bf16(T_total, d_mlp_act, lw.mlp_down_proj, d_sub_out);
        } else if (all_w4a16_gt16) {
            const int* rows = packed ? &T_total : h_lens;
            const int groups = packed ? 1 : K;
            linear_proj_batch_reuse_dequant(h_offsets, rows, groups, d_norm, lw.mlp_gate_proj, d_mlp_gate, false);
            linear_proj_batch_reuse_dequant(h_offsets, rows, groups, d_norm, lw.mlp_up_proj, d_mlp_up, false);
            if (packed) packed_prefill_projections += 2;
            launch_mg_swiglu(d_mlp_gate, d_mlp_up, d_mlp_act, T_total * I, stream);
            linear_proj_batch_reuse_dequant(h_offsets, h_lens, K, d_mlp_act, lw.mlp_down_proj, d_sub_out, false);
        } else {
            for (int i = 0; i < K; ++i) {
                const int ti = h_lens[i];
                const size_t off = (size_t)h_offsets[i];
                const __nv_bfloat16* x_i = d_norm + off * (size_t)D;
                __nv_bfloat16* out_i = d_sub_out + off * (size_t)D;
                if (ti <= 16) {
                    launch_mg_nvfp4_gate_up_swiglu(
                        x_i,
                        lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
                        lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
                        d_mlp_act + off * (size_t)I, ti, I, D, stream);
                    linear_proj(ti, d_mlp_act + off * (size_t)I, lw.mlp_down_proj, out_i);
                } else if (ti >= 256 && allow_mlp_lt) {
                    linear_proj_nvfp4_lt(ti, x_i, lw.mlp_gate_proj, d_mlp_gate + off * (size_t)I, false);
                    linear_proj_nvfp4_lt(ti, x_i, lw.mlp_up_proj, d_mlp_up + off * (size_t)I, true);
                    const int M_pad = ((ti + 15) / 16) * 16;
                    const int M_s_pad = ((M_pad + 127) / 128) * 128;
                    launch_mg_swiglu_quant_nvfp4_swiz(
                        d_mlp_gate + off * (size_t)I, d_mlp_up + off * (size_t)I,
                        d_act_fp4, d_act_sc_swiz, ti, M_pad, M_s_pad, I, stream);
                    linear_proj_nvfp4_lt(ti, nullptr, lw.mlp_down_proj, out_i, true);
                } else {
                    linear_proj(ti, x_i, lw.mlp_gate_proj, d_mlp_gate + off * (size_t)I);
                    linear_proj(ti, x_i, lw.mlp_up_proj, d_mlp_up + off * (size_t)I);
                    launch_mg_swiglu(d_mlp_gate + off * (size_t)I, d_mlp_up + off * (size_t)I,
                                     d_mlp_act + off * (size_t)I, ti * I, stream);
                    linear_proj(ti, d_mlp_act + off * (size_t)I, lw.mlp_down_proj, out_i);
                }
            }
        }

        if (l < last_layer) {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                layers[l + 1].input_layernorm, d_norm,
                T_total, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream);
        } else {
            launch_mg_centered_rmsnorm_residual_add(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden, T_total, D, cfg.post_norm_eps, stream);
            for (int i = 0; i < K; ++i) {
                const __nv_bfloat16* last_h = d_hidden + (size_t)(h_offsets[i] + h_lens[i] - 1) * (size_t)D;
                launch_mg_rmsnorm(last_h, final_norm, d_norm + (size_t)i * (size_t)D, 1, D, cfg.rms_norm_eps, false, stream);
            }
        }
    }

    const bool batched_lm_head =
        K >= 2 && K <= 16 && K <= max_batch_rows_ &&
        (batch_decode_fast_mode > 0 ||
         batch_prefill_mode == MgBatchPrefillMode::Nvfp4Ffn ||
         batch_prefill_mode == MgBatchPrefillMode::PackedNvfp4);
    if (batched_lm_head) {
        const bool use_v2_lm = (batch_decode_fast_mode > 0) && d_a_half_scaled != nullptr && ((D & 255) == 0);
        const bool use_v3_lm = use_v2_lm && (batch_decode_fast_mode >= 3);
        if (use_v2_lm) {
            launch_mg_bf16_to_scaled_half(d_norm, d_a_half_scaled, K, D, stream);
        }
        launch_mg_nvfp4_lm_head_softcap(
            d_norm, lm_head.fp4, lm_head.sc, lm_head.global_scale,
            cfg.output_multiplier, logit_softcap_,
            d_logits_f32, K, cfg.vocab_size, D, stream,
            coal256_pipe_mode, 0, sm_count_,
            use_v2_lm ? d_a_half_scaled : nullptr, use_v2_lm, use_v3_lm);
    } else {
        for (int i = 0; i < K; ++i) {
            launch_mg_nvfp4_lm_head_softcap(
                d_norm + (size_t)i * (size_t)D, lm_head.fp4, lm_head.sc, lm_head.global_scale,
                cfg.output_multiplier, logit_softcap_,
                d_logits_f32 + (size_t)i * (size_t)cfg.vocab_size, 1, cfg.vocab_size, D, stream);
        }
    }
    ++batch_prefill_calls;
    batch_prefill_seqs += (uint64_t)K;
    batch_prefill_tokens += (uint64_t)T_total;
}

void MuseGlimmerModel::forward_batch_prefill_greedy(
    const int32_t* h_tokens, const int* h_offsets, const int* h_lens,
    const int* h_slots, const int* h_start_pos, int K, int T_total, int32_t* h_out_tokens) {
    if (K <= 0 || T_total <= 0) return;
    if (K == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens + h_offsets[0], h_lens[0], h_start_pos[0], h_slots[0]);
        return;
    }
    forward_batch_prefill_gpu(h_tokens, h_offsets, h_lens, h_slots, h_start_pos, K, T_total);
    launch_mg_argmax_f32(d_logits_f32, K, cfg.vocab_size, d_out_ids, stream);
    MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_ids, (size_t)K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

void MuseGlimmerModel::forward_batch_prefill_logits(
    const int32_t* h_tokens, const int* h_offsets, const int* h_lens,
    const int* h_slots, const int* h_start_pos, int K, int T_total, std::vector<float>& h_logits_flat) {
    if (K <= 0 || T_total <= 0) return;
    if (K == 1) {
        forward_logits(h_tokens + h_offsets[0], h_lens[0], h_start_pos[0], h_logits_flat, h_slots[0]);
        return;
    }
    forward_batch_prefill_gpu(h_tokens, h_offsets, h_lens, h_slots, h_start_pos, K, T_total);
    h_logits_flat.resize((size_t)K * (size_t)cfg.vocab_size);
    MG_CHECK_CUDA(cudaMemcpyAsync(
        h_logits_flat.data(), d_logits_f32,
        (size_t)K * (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
}

bool MuseGlimmerModel::forward_batch_prefill_sampled(
    const int32_t* h_tokens, const int* h_offsets, const int* h_lens,
    const int* h_slots, const int* h_start_pos, int K, int T_total,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps) {
    if (K <= 0 || T_total <= 0) return false;
    if (!batch_prefill_sampled_enabled() ||
        cfg.unpadded_vocab_size != cfg.vocab_size ||
        !mg_can_gpu_batch_prefill_sample(radix_sampler, K, max_batch_rows_, max_slots, tp_size, pp_cfg.enabled()) ||
        !temps || !top_ps || !rngs || !h_out_tokens) {
        return false;
    }
    for (int b = 0; b < K; ++b) {
        if (temps[b] > 0.0f && !rngs[b]) return false;
    }

    forward_batch_prefill_gpu(h_tokens, h_offsets, h_lens, h_slots, h_start_pos, K, T_total);

    std::uniform_real_distribution<double> udist(0.0, 1.0);
    for (int b = 0; b < K; ++b) {
        MgSampleRowParams rp{};
        rp.temp = temps[b];
        rp.top_p = top_ps[b];
        rp.min_p = min_ps ? min_ps[b] : 0.0f;
        rp.top_k = top_ks ? top_ks[b] : 0;
        rp.bias_tok = -1;
        rp.bias_val = 0.0f;
        rp.dry_offset = 0;
        rp.dry_count = 0;
        rp.uniform_u = (rngs[b] && mg_sample_consumes_draw(
            rp.temp, rp.dry_count, rp.bias_tok, rp.bias_val, cfg.vocab_size)) ? udist(*rngs[b]) : 0.0;
        h_sample_params_pinned[b] = rp;
    }

    MG_CHECK_CUDA(cudaMemcpyAsync(
        d_sample_params, h_sample_params_pinned,
        (size_t)K * sizeof(MgSampleRowParams), cudaMemcpyHostToDevice, stream));
    launch_mg_sample_f32_batch(
        d_logits_f32, K, cfg.vocab_size,
        d_sample_params, d_dry_toks, d_dry_vals, d_out_ids, stream, true,
        radix_splitv ? &sample_splitv_scratch_ : nullptr);
    MG_CHECK_CUDA(cudaMemcpyAsync(
        h_out_ids_pinned, d_out_ids, (size_t)K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));

    bool any_fallback = false;
    for (int b = 0; b < K; ++b) {
        h_out_tokens[b] = h_out_ids_pinned[b];
        if (h_out_tokens[b] < 0) any_fallback = true;
        if (sampler_stats && h_sample_params_pinned[b].temp > 0.0f) {
            ++sampled_rows;
            ++radix_rows;
            if (h_out_tokens[b] < 0) ++host_fallback_rows;
        }
    }
    if (any_fallback) {
        std::vector<float> row_logits((size_t)cfg.vocab_size);
        for (int b = 0; b < K; ++b) {
            if (h_out_tokens[b] >= 0) continue;
            const MgSampleRowParams& rp = h_sample_params_pinned[b];
            MG_CHECK_CUDA(cudaMemcpyAsync(
                row_logits.data(),
                d_logits_f32 + (size_t)b * (size_t)cfg.vocab_size,
                (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            auto dist = build_filtered_distribution(
                row_logits.data(), cfg.vocab_size, rp.temp, rp.top_p,
                0.0f, rp.bias_tok, rp.bias_val, rp.top_k, rp.min_p, nullptr);
            int32_t out_tok = dist.empty() ? 0 : dist.back().second;
            double acc = 0.0;
            for (const auto& kv : dist) {
                acc += kv.first;
                if (rp.uniform_u < acc) {
                    out_tok = kv.second;
                    break;
                }
            }
            h_out_tokens[b] = out_tok;
        }
    }
    return true;
}

void MuseGlimmerModel::pp_local_failover_replay(
    const int32_t* h_tokens, int T, int start_pos, int slot_id, bool all_logits, bool force_full_replay) {
    if (!force_full_replay && start_pos == 0 && pp_layer_end + 1 < cfg.num_hidden_layers) {
        forward_tokens_gpu(T, 0, slot_id, false, all_logits, pp_layer_end + 1, cfg.num_hidden_layers - 1, false, true);
        return;
    }
    const int KVdim = (tp_kv_heads_ > 0 ? tp_kv_heads_ : cfg.num_key_value_heads) * cfg.head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!slots[slot_id].k_caches[l] || !slots[slot_id].v_caches[l]) continue;
        const size_t bytes = (size_t)layers[l].kv_cap * (size_t)KVdim * sizeof(__nv_bfloat16);
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].k_caches[l], 0, bytes, stream));
        MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].v_caches[l], 0, bytes, stream));
        if (kvqsa_loaded_ && layers[l].has_kvqsa &&
            l < (int)slots[slot_id].kvqsa_k_tails.size() && slots[slot_id].kvqsa_k_tails[l]) {
            const size_t tb = (size_t)kvqsa_cfg.effective_ratio() * (size_t)kvqsa_cfg.idx_dim * sizeof(__nv_bfloat16);
            const size_t bb = (size_t)kvqsa_max_blocks_ * (size_t)kvqsa_cfg.idx_dim * sizeof(__nv_bfloat16);
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].kvqsa_k_tails[l], 0, tb, stream));
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].kvqsa_blk_caches[l], 0, bb, stream));
        }
        if (bsa_loaded_ && layers[l].has_bsa &&
            l < (int)slots[slot_id].bsa_blk_k.size() && slots[slot_id].bsa_blk_k[l]) {
            const size_t bb = (size_t)bsa_max_blocks_ * (size_t)tp_kv_heads_ * (size_t)cfg.head_dim * sizeof(__nv_bfloat16);
            MG_CHECK_CUDA(cudaMemsetAsync(slots[slot_id].bsa_blk_k[l], 0, bb, stream));
        }
    }
    const auto& hist = pp_slot_history[slot_id];
    int pos = 0;
    while (pos < (int)hist.size()) {
        const int n = std::min(max_batch_tokens, (int)hist.size() - pos);
        const bool is_last = (pos + n >= (int)hist.size());
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, hist.data() + pos, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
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
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                            forward_tokens_gpu(rn, pos, slot_id, false, false);
                            pos += rn;
                            offset += rn;
                        }
                        launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                        MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
    if (T == 1 && use_cuda_graph && !profile_stages && slot_id >= 0 && slot_id < max_slots &&
        !slot_vision_overlaps_cuda(slot_id, start_pos, 1)) {
        if (t1_exact.argmax_par && !pp_cfg.enabled() && h_tokens_pinned && h_positions_pinned) {
            h_tokens_pinned[0] = h_tokens[0];
            h_positions_pinned[0] = start_pos;
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, h_positions_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        } else {
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        if (!decode_graphs[slot_id]) {
            mg_capture_graph_or_eager(stream, &decode_graphs[slot_id], [&]() {
                forward_tokens_gpu(1, start_pos, slot_id, true);
                launch_t1_argmax_f32();
            });
        }
        if (decode_graphs[slot_id]) {
            MG_CHECK_CUDA(cudaGraphLaunch(decode_graphs[slot_id], stream));
            int32_t tok = 0;
            if (t1_exact.argmax_par && !pp_cfg.enabled() && h_out_ids_pinned) {
                MG_CHECK_CUDA(cudaMemcpyAsync(h_out_ids_pinned, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                tok = h_out_ids_pinned[0];
            } else {
                MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            }
            check_rdma_ok();
            return tok;
        }
    }
    if (try_launch_short_prefill_graph(h_tokens, T, start_pos, slot_id)) {
        launch_t1_argmax_f32();
        int32_t tok = 0;
        if (h_out_ids_pinned && !pp_cfg.enabled()) {
            MG_CHECK_CUDA(cudaMemcpyAsync(h_out_ids_pinned, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            tok = h_out_ids_pinned[0];
        } else {
            MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        }
        check_rdma_ok();
        return tok;
    }

    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(n, pos, slot_id, false);
        pos += n;
        offset += n;
    }
    launch_t1_argmax_f32();
    int32_t tok = 0;
    if (t1_exact.argmax_par && !pp_cfg.enabled() && h_out_ids_pinned) {
        MG_CHECK_CUDA(cudaMemcpyAsync(h_out_ids_pinned, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        tok = h_out_ids_pinned[0];
    } else {
        MG_CHECK_CUDA(cudaMemcpyAsync(&tok, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    check_rdma_ok();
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
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        forward_tokens_gpu(rn, pos, slot_id, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    if (tp_rank == 0) {
                        std::vector<float> h_logits((size_t)cfg.vocab_size);
                        MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                        return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    }
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                if (tp_rank == 0) {
                    std::vector<float> h_logits((size_t)cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    return pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false);
            uint8_t pp_status = 0u;
            int32_t rebal_rng[2] = {0, -1};
            if (tp_rank == 0) {
                const size_t elems = (size_t)n * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                        forward_tokens_gpu(rn, pos, slot_id, false, false);
                        pos += rn;
                        offset += rn;
                    }
                    if (tp_rank == 0) {
                        h_logits.resize(cfg.vocab_size);
                        MG_CHECK_CUDA(cudaMemcpyAsync(
                            h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    }
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)rn * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                    forward_tokens_gpu(rn, pos, slot_id, false, false);
                    pos += rn;
                    offset += rn;
                }
                if (tp_rank == 0) {
                    h_logits.resize(cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        h_logits.data(), d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
    if (T == 1 && use_cuda_graph && !profile_stages && slot_id >= 0 && slot_id < max_slots &&
        !slot_vision_overlaps_cuda(slot_id, start_pos, 1)) {
        if (t1_exact.argmax_par && !pp_cfg.enabled() && h_tokens_pinned && h_positions_pinned) {
            h_tokens_pinned[0] = h_tokens[0];
            h_positions_pinned[0] = start_pos;
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, h_positions_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        } else {
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        if (!decode_graphs[slot_id]) {
            mg_capture_graph_or_eager(stream, &decode_graphs[slot_id], [&]() {
                forward_tokens_gpu(1, start_pos, slot_id, true);
                launch_t1_argmax_f32();
            });
        }
        if (decode_graphs[slot_id]) {
            MG_CHECK_CUDA(cudaGraphLaunch(decode_graphs[slot_id], stream));
            if (tp_rank == 0) {
                h_logits.resize(cfg.vocab_size);
                const size_t logit_bytes = (size_t)cfg.vocab_size * sizeof(float);
                if (h_logits_pinned_ != nullptr) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        h_logits_pinned_, d_logits_f32, logit_bytes, cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    std::memcpy(h_logits.data(), h_logits_pinned_, logit_bytes);
                    check_rdma_ok();
                    return;
                }
                MG_CHECK_CUDA(cudaMemcpyAsync(
                    h_logits.data(), d_logits_f32, logit_bytes, cudaMemcpyDeviceToHost, stream));
            }
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            check_rdma_ok();
            return;
        }
    }
    if (try_launch_short_prefill_graph(h_tokens, T, start_pos, slot_id)) {
        if (tp_rank == 0) {
            h_logits.resize(cfg.vocab_size);
            const size_t logit_bytes = (size_t)cfg.vocab_size * sizeof(float);
            if (h_logits_pinned_ != nullptr) {
                MG_CHECK_CUDA(cudaMemcpyAsync(
                    h_logits_pinned_, d_logits_f32, logit_bytes, cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                std::memcpy(h_logits.data(), h_logits_pinned_, logit_bytes);
                check_rdma_ok();
                return;
            }
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_logits.data(), d_logits_f32, logit_bytes, cudaMemcpyDeviceToHost, stream));
        }
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        check_rdma_ok();
        return;
    }

    int pos = start_pos;
    int offset = 0;
    while (offset < T) {
        const int n = std::min(max_batch_tokens, T - offset);
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(n, pos, slot_id, false);
        pos += n;
        offset += n;
    }
    if (tp_rank == 0) {
        h_logits.resize(cfg.vocab_size);
        const size_t logit_bytes = (size_t)cfg.vocab_size * sizeof(float);
        if (h_logits_pinned_ != nullptr) {
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_logits_pinned_, d_logits_f32, logit_bytes, cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            std::memcpy(h_logits.data(), h_logits_pinned_, logit_bytes);
            check_rdma_ok();
            return;
        }
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_logits.data(), d_logits_f32, logit_bytes, cudaMemcpyDeviceToHost, stream));
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    check_rdma_ok();
}

bool MuseGlimmerModel::forward_prefill_sample_solo(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, int top_k, float min_p,
    std::mt19937& rng, int slot_id, int32_t& out_tok) {
    if (T <= 0 || !supports_solo_prefill_gpu_sample()) return false;
    record_ngram_tokens(slot_id, start_pos, h_tokens, T);

    bool ran_forward = false;
    if (T == 1 && use_cuda_graph && !profile_stages && slot_id >= 0 && slot_id < max_slots &&
        !slot_vision_overlaps_cuda(slot_id, start_pos, 1)) {
        if (t1_exact.argmax_par && !pp_cfg.enabled() && h_tokens_pinned && h_positions_pinned) {
            h_tokens_pinned[0] = h_tokens[0];
            h_positions_pinned[0] = start_pos;
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, h_positions_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        } else {
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        if (!decode_graphs[slot_id]) {
            mg_capture_graph_or_eager(stream, &decode_graphs[slot_id], [&]() {
                forward_tokens_gpu(1, start_pos, slot_id, true);
                launch_t1_argmax_f32();
            });
        }
        if (decode_graphs[slot_id]) {
            MG_CHECK_CUDA(cudaGraphLaunch(decode_graphs[slot_id], stream));
            ran_forward = true;
        }
    }
    if (!ran_forward && try_launch_short_prefill_graph(h_tokens, T, start_pos, slot_id)) {
        ran_forward = true;
    }
    if (!ran_forward) {
        int pos = start_pos;
        int offset = 0;
        while (offset < T) {
            const int n = std::min(max_batch_tokens, T - offset);
            MG_CHECK_CUDA(cudaMemcpyAsync(
                d_tokens, h_tokens + offset, (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(n, pos, slot_id, false);
            pos += n;
            offset += n;
        }
    }

    MgSampleRowParams rp{};
    rp.temp = temp;
    rp.top_p = top_p;
    rp.min_p = min_p;
    rp.top_k = top_k;
    rp.bias_tok = -1;
    rp.bias_val = 0.0f;
    rp.dry_offset = 0;
    rp.dry_count = 0;
    std::uniform_real_distribution<double> udist(0.0, 1.0);
    rp.uniform_u = mg_sample_consumes_draw(rp.temp, 0, -1, 0.0f, cfg.vocab_size) ? udist(rng) : 0.0;
    h_sample_params_pinned[0] = rp;

    MG_CHECK_CUDA(cudaMemcpyAsync(
        d_sample_params, h_sample_params_pinned,
        sizeof(MgSampleRowParams), cudaMemcpyHostToDevice, stream));
    launch_mg_sample_f32_batch(
        d_logits_f32, 1, cfg.vocab_size,
        d_sample_params, d_dry_toks, d_dry_vals, d_out_ids, stream, true,
        radix_splitv ? &sample_splitv_scratch_ : nullptr);
    MG_CHECK_CUDA(cudaMemcpyAsync(
        h_out_ids_pinned, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));

    int32_t sampled = h_out_ids_pinned[0];
    if (sampler_stats && rp.temp > 0.0f) {
        ++sampled_rows;
        ++radix_rows;
        if (sampled < 0) ++host_fallback_rows;
    }
    if (sampled < 0) {
        // Exact host replay using the same uniform_u draw (0 RNG drift, 0 extra forward).
        const size_t logit_bytes = (size_t)cfg.vocab_size * sizeof(float);
        const float* h_row = nullptr;
        std::vector<float> tmp_logits;
        if (h_logits_pinned_ != nullptr) {
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_logits_pinned_, d_logits_f32, logit_bytes, cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            h_row = h_logits_pinned_;
        } else {
            tmp_logits.resize((size_t)cfg.vocab_size);
            MG_CHECK_CUDA(cudaMemcpyAsync(
                tmp_logits.data(), d_logits_f32, logit_bytes, cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            h_row = tmp_logits.data();
        }
        auto dist = mg_try_topk64(
            h_row, cfg.vocab_size, rp.temp, rp.top_p, rp.top_k, rp.min_p, 0.0f, nullptr);
        if (dist.empty()) {
            dist = build_filtered_distribution(
                h_row, cfg.vocab_size, rp.temp, rp.top_p,
                0.0f, rp.bias_tok, rp.bias_val, rp.top_k, rp.min_p, nullptr);
        }
        int32_t fallback_tok = dist.empty() ? 0 : dist.back().second;
        double acc = 0.0;
        for (const auto& kv : dist) {
            acc += kv.first;
            if (rp.uniform_u < acc) {
                fallback_tok = kv.second;
                break;
            }
        }
        sampled = fallback_tok;
    }
    out_tok = sampled;
    return true;
}

void MuseGlimmerModel::forward_batch_decode_kernels_gpu(
    int B, int layer_begin, int layer_end, bool run_embed, bool run_lm_head,
    int aux_tok_offset, const std::vector<uint16_t>* pp_tap_layers, bool allow_lt, bool use_cascade,
    bool fused_greedy_argmax) {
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
    const bool use_v2_B = (batch_decode_fast_mode > 0 && eff_begin <= eff_end && B >= 2 && B <= 16 && (D & 255) == 0 &&
                           d_a_half_scaled != nullptr && d_mlp_half_scaled != nullptr);
    const bool use_v3_B = use_v2_B && (batch_decode_fast_mode >= 3);

    if (run_embed) {
        launch_mg_embed_norm_nvfp4(
            d_tokens, embed_tokens.fp4, embed_tokens.sc, embed_tokens.global_scale,
            d_hidden, B, D, cfg.vocab_size, cfg.rms_norm_eps, stream);
    }

    if (eff_begin <= eff_end) {
        if (!pp_cfg.enabled()) {
            launch_mg_gather_kv_ptrs(
                d_batch_slots, d_slot_k_ptrs, d_slot_v_ptrs,
                d_batch_k_ptrs, d_batch_v_ptrs,
                B, eff_begin, eff_end, cfg.num_hidden_layers, stream);
            if (kv_int2 && d_slot_k_i2_ptrs && d_batch_k_i2_ptrs) {
                launch_mg_gather_pinforge_ptrs(
                    d_batch_slots,
                    d_slot_k_i2_ptrs, d_slot_v_i2_ptrs, d_slot_k_sc_ptrs, d_slot_v_sc_ptrs, d_slot_mu_k_ptrs,
                    d_batch_k_i2_ptrs, d_batch_v_i2_ptrs, d_batch_k_sc_ptrs, d_batch_v_sc_ptrs, d_batch_mu_k_ptrs,
                    B, eff_begin, eff_end, cfg.num_hidden_layers, stream);
            }
            if (kv_dtype == GqaKvDtype::FP8 && d_slot_fp8_slots && d_batch_fp8_slots) {
                launch_mg_gather_gqa_fp8_slots(
                    d_batch_slots, d_slot_fp8_slots, d_batch_fp8_slots,
                    B, eff_begin, eff_end, cfg.num_hidden_layers, stream);
            } else if (kv_dtype == GqaKvDtype::INT4_BMS && d_slot_sealkv_slots && d_batch_sealkv_slots) {
                launch_mg_gather_gqa_sealkv_slots(
                    d_batch_slots, d_slot_sealkv_slots, d_batch_sealkv_slots,
                    B, eff_begin, eff_end, cfg.num_hidden_layers, stream);
            }
        }
        launch_mg_rmsnorm(d_hidden, layers[eff_begin].input_layernorm, d_norm, B, D, cfg.rms_norm_eps, true, stream,
                          use_v2_B ? d_a_half_scaled : nullptr);
    }

    const bool use_lt_base = (allow_lt && !pp_cfg.enabled() && decode_lt_min_b > 0 && B >= decode_lt_min_b);
    const bool use_lt_qkvg = (allow_lt && !pp_cfg.enabled() && decode_lt_min_b > 0 && use_nvfp4_tc_attn && decode_lt_qkvg_min_b > 0 && B >= decode_lt_qkvg_min_b);
    const bool use_lt_o = (use_lt_base && use_nvfp4_tc_attn && decode_lt_o);
    const bool use_lt_gateup = (use_lt_base && use_nvfp4_tc_prefill && decode_lt_gateup);
    const bool use_lt_down = (use_lt_base && use_nvfp4_tc_prefill && decode_lt_down);
    const bool use_lt_lm_head = (allow_lt && !pp_cfg.enabled() && use_nvfp4_tc_prefill &&
                                 decode_lt_lm_head_min_b > 0 && B >= decode_lt_lm_head_min_b &&
                                 B <= lm_head_bf16_max_m_ && lm_head.sc_swiz && d_lm_head_bf16);
    const int cascade_prefix_splits = use_cascade
        ? muse_glimmer_cascade_prefix_splits(B, Hkv, 8192, attn_splitk.max_splits)
        : 0;

    const bool qkvg_w4a4_B =
        muse_glimmer_qkvg_w4a4_tc_eligible(ffn_w4a4_tc_mode, has_sm120_tc, B, D, Qdim, KVdim) &&
        d_ffn_x_fp4 != nullptr && d_ffn_x_sc != nullptr;
    const bool o_w4a4_B =
        muse_glimmer_o_w4a4_tc_eligible(ffn_w4a4_tc_mode, has_sm120_tc, B, D, Qdim) &&
        d_ffn_x_fp4 != nullptr && d_ffn_x_sc != nullptr;
    const bool ffn_w4a4_B =
        muse_glimmer_ffn_w4a4_tc_eligible(use_ffn_w4a4_tc, has_sm120_tc, B, D, I) &&
        d_ffn_x_fp4 != nullptr && d_ffn_x_sc != nullptr &&
        d_ffn_act_fp4 != nullptr && d_ffn_act_sc != nullptr;
    const bool lm_head_w4a4_B =
        muse_glimmer_lm_head_w4a4_tc_eligible(ffn_w4a4_tc_mode, has_sm120_tc, B, cfg.vocab_size, D) &&
        !use_lt_lm_head && d_ffn_x_fp4 != nullptr && d_ffn_x_sc != nullptr;

    const bool use_dyn_row_scale =
        (w4a4_act_scale_mode == 2) && (d_w4a4_row_inv_alpha_a != nullptr) && (d_w4a4_row_inv_alpha_b != nullptr);
    const bool use_static_act_scale = (w4a4_act_scale_mode == 1);
    auto qkvg_act_alpha = [&](const MuseGlimmerLayerWeightsCuda& layer_w) -> float {
        if (use_dyn_row_scale) return 1.0f;
        const float is_max = std::max(
            std::max(layer_w.q_proj.input_scale, layer_w.k_proj.input_scale),
            std::max(layer_w.v_proj.input_scale, layer_w.gate_proj.input_scale));
        return muse_glimmer_w4a4_act_pre_scale(use_static_act_scale, is_max, 16.0f);
    };
    auto o_act_alpha = [&](const MuseGlimmerLayerWeightsCuda& layer_w) -> float {
        if (use_dyn_row_scale) return 1.0f;
        return muse_glimmer_w4a4_act_pre_scale(use_static_act_scale, layer_w.o_proj.input_scale, 64.0f);
    };
    auto gu_act_alpha = [&](const MuseGlimmerLayerWeightsCuda& layer_w) -> float {
        if (use_dyn_row_scale) return 1.0f;
        const float is_max = std::max(layer_w.mlp_gate_proj.input_scale, layer_w.mlp_up_proj.input_scale);
        return muse_glimmer_w4a4_act_pre_scale(use_static_act_scale, is_max, 16.0f);
    };
    auto dn_act_alpha = [&](const MuseGlimmerLayerWeightsCuda& layer_w) -> float {
        return muse_glimmer_w4a4_act_pre_scale(use_static_act_scale, layer_w.mlp_down_proj.input_scale, 16.0f);
    };
    const float lm_alpha = use_dyn_row_scale
        ? 1.0f
        : muse_glimmer_w4a4_act_pre_scale(use_static_act_scale, lm_head.input_scale, 16.0f);

    bool prev_layer_wrote_qkvg_fp4 = false;
    for (int l = eff_begin; l <= eff_end; ++l) {
        const auto& lw = layers[l];
        __nv_bfloat16** k_ptrs_l = d_batch_k_ptrs + (size_t)l * (size_t)B;
        __nv_bfloat16** v_ptrs_l = d_batch_v_ptrs + (size_t)l * (size_t)B;

        const bool layer_lt_qkvg =
            use_lt_qkvg && lw.q_proj.sc_swiz && lw.k_proj.sc_swiz && lw.v_proj.sc_swiz && lw.gate_proj.sc_swiz;
        if (layer_lt_qkvg) {
            linear_proj_nvfp4_lt(B, d_norm, lw.q_proj, d_q, false);
            linear_proj_nvfp4_lt(B, d_norm, lw.k_proj, d_k, true);
            linear_proj_nvfp4_lt(B, d_norm, lw.v_proj, d_v, true);
            linear_proj_nvfp4_lt(B, d_norm, lw.gate_proj, d_gate, true);
        } else if (qkvg_w4a4_B) {
            const float qkvg_alpha = qkvg_act_alpha(lw);
            if (!prev_layer_wrote_qkvg_fp4) {
                launch_mg_quant_bf16_to_nvfp4_rowwise(
                    d_norm, d_ffn_x_fp4, d_ffn_x_sc, B, D, stream, qkvg_alpha,
                    use_dyn_row_scale ? d_w4a4_row_inv_alpha_a : nullptr);
            }
            launch_mg_nvfp4_qkvg_w4a4_tc(
                d_ffn_x_fp4, d_ffn_x_sc,
                lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale / qkvg_alpha, Qdim, d_q,
                lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale / qkvg_alpha, KVdim, d_k,
                lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale / qkvg_alpha, KVdim, d_v,
                lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale / qkvg_alpha, Qdim, d_gate,
                d_tc_splitk_scratch, tc_splitk_scratch_floats_, B, D, stream,
                use_dyn_row_scale ? d_w4a4_row_inv_alpha_a : nullptr);
        } else {
            launch_mg_nvfp4_gemv_qkvg(
                d_norm,
                lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, Qdim, d_q,
                lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, KVdim, d_k,
                lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, KVdim, d_v,
                lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale, Qdim, d_gate,
                B, D, stream, coal256_pipe_mode, 0, sm_count_,
                use_v2_B ? d_tc_splitk_scratch : nullptr,
                use_v2_B ? tc_splitk_scratch_floats_ : 0u,
                use_v2_B ? d_a_half_scaled : nullptr,
                use_v2_B,
                use_v3_B);
        }

        prev_layer_wrote_qkvg_fp4 = false;

        const bool layer_o_w4a4 = !(use_lt_o && lw.o_proj.sc_swiz) && o_w4a4_B;
        const bool o_use_dyn = layer_o_w4a4 && use_dyn_row_scale;
        const bool fuse_attn_fp4 = layer_o_w4a4 && !o_use_dyn;
        const float o_alpha = layer_o_w4a4 ? o_act_alpha(lw) : 1.0f;
        const bool fuse_attn_half_scaled =
            (batch_decode_fast_mode >= 2) && use_v2_B && ((Qdim & 255) == 0) &&
            !(use_lt_o && lw.o_proj.sc_swiz) && !layer_o_w4a4;
        bool attn_wrote_half_scaled = false;
        bool attn_wrote_fp4 = false;
        if (kv_dtype == GqaKvDtype::FP8 && !lw.is_sliding && cfg.is_nope(l) && d_batch_fp8_slots) {
            const GqaFp8KvSlot* fp8_l = d_batch_fp8_slots + (size_t)l * (size_t)B;
            launch_mg_qk_norm_inplace(d_q, d_k, B, Hq, Hkv, HD, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            launch_gqa_kv_fp8_write_batch(d_k, d_v, fp8_l, d_batch_positions, B, Hkv, HD, stream);
            launch_gqa_attn_fp8_batch(d_q, d_gate, fp8_l, d_batch_positions, d_attn_out, gqa_attn_scratch, B, Hq, Hkv, HD, stream);
        } else if (kv_dtype == GqaKvDtype::INT4_BMS && !lw.is_sliding && cfg.is_nope(l) && d_batch_sealkv_slots) {
            const GqaSealKvSlot* skv_l = d_batch_sealkv_slots + (size_t)l * (size_t)B;
            launch_mg_qk_norm_inplace(d_q, d_k, B, Hq, Hkv, HD, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            launch_gqa_kv_sealkv_write_batch(d_k, d_v, skv_l, d_batch_positions, B, Hkv, HD, stream);
            launch_gqa_attn_sealkv_batch(d_q, d_gate, skv_l, d_batch_positions, d_attn_out, gqa_attn_scratch, B, Hq, Hkv, HD, stream);
        } else if (muse_glimmer_kv_int2_eligible(kv_int2, lw.is_sliding, HD, cfg.is_nope(l)) && d_batch_k_i2_ptrs) {
            uint8_t** k_i2_l = d_batch_k_i2_ptrs + (size_t)l * (size_t)B;
            uint8_t** v_i2_l = d_batch_v_i2_ptrs + (size_t)l * (size_t)B;
            __half** k_sc_l = d_batch_k_sc_ptrs + (size_t)l * (size_t)B;
            __half** v_sc_l = d_batch_v_sc_ptrs + (size_t)l * (size_t)B;
            __half** mu_k_l = d_batch_mu_k_ptrs + (size_t)l * (size_t)B;
            launch_mg_pinforge_qk_norm_encode_kv_batch(
                d_q, d_k, d_v, k_i2_l, v_i2_l, k_sc_l, v_sc_l, mu_k_l, d_batch_positions,
                B, Hq, Hkv, HD, lw.kv_cap, cfg.rms_norm_eps, cfg.qk_scale_factor, stream);
            launch_mg_pinforge_attn_gated_batch(
                d_q, d_gate, k_i2_l, v_i2_l, k_sc_l, v_sc_l, mu_k_l, d_attn_out,
                d_batch_positions, use_cascade ? d_common_prefix_len : nullptr,
                B, Hq, Hkv, HD, lw.kv_cap, cascade_prefix_splits, stream, &attn_splitk);
        } else {
            const float* rope_lut = ((verify_fast_epilogue_mode > 0 || use_v2_B) && d_rope_inv_freq && HD == 128 &&
                                     lw.rope_theta > 0.0f && lw.rope_theta == rope_inv_freq_theta_)
                                        ? d_rope_inv_freq
                                        : nullptr;
            launch_mg_qk_norm_rope_kv_write_batch(
                d_q, d_k, d_v, k_ptrs_l, v_ptrs_l, d_batch_positions,
                B, Hq, Hkv, HD, lw.kv_cap, lw.rope_theta, cfg.rms_norm_eps, cfg.qk_scale_factor, stream, rope_lut);

            if (use_cascade && !lw.is_sliding && cascade_prefix_splits > 0 && d_common_prefix_len) {
                launch_mg_attn_gated_cascade_batch(
                    d_q, d_gate, k_ptrs_l, v_ptrs_l, d_attn_out, d_batch_positions,
                    d_common_prefix_len, B, Hq, Hkv, HD, lw.kv_cap, cascade_prefix_splits, stream, &attn_splitk,
                    fuse_attn_half_scaled ? d_a_half_scaled : nullptr);
                attn_wrote_half_scaled = fuse_attn_half_scaled;
            } else {
                launch_mg_attn_gated_batch(
                    d_q, d_gate, k_ptrs_l, v_ptrs_l, d_attn_out, d_batch_positions,
                    B, Hq, Hkv, HD, lw.kv_cap, lw.is_sliding ? cfg.sliding_window : 0, stream, &attn_splitk,
                    batch_attn_fast_mode, sm_count_,
                    fuse_attn_half_scaled ? d_a_half_scaled : nullptr,
                    fuse_attn_fp4 ? d_ffn_x_fp4 : nullptr,
                    fuse_attn_fp4 ? d_ffn_x_sc : nullptr,
                    fuse_attn_fp4 ? &attn_wrote_fp4 : nullptr,
                    o_alpha);
                attn_wrote_half_scaled = fuse_attn_half_scaled;
            }
        }

        const bool layer_lt_gu = use_lt_gateup && lw.mlp_gate_proj.sc_swiz && lw.mlp_up_proj.sc_swiz;
        const bool layer_lt_dn = use_lt_down && lw.mlp_down_proj.sc_swiz;
        const bool layer_ffn_w4a4 = !layer_lt_gu && !layer_lt_dn && ffn_w4a4_B;
        const float gu_alpha = layer_ffn_w4a4 ? gu_act_alpha(lw) : 1.0f;
        const float dn_alpha = layer_ffn_w4a4 ? dn_act_alpha(lw) : 1.0f;

        int o_unreduced_sk = 0;
        if (use_lt_o && lw.o_proj.sc_swiz) {
            linear_proj_nvfp4_lt(B, d_attn_out, lw.o_proj, d_sub_out, false);
        } else if (layer_o_w4a4) {
            const bool fuse_o_splitk = use_v3_B && (tp_size == 1) && ((D & 7) == 0);
            if (!attn_wrote_fp4) {
                launch_mg_quant_bf16_to_nvfp4_rowwise(
                    d_attn_out, d_ffn_x_fp4, d_ffn_x_sc, B, Qdim, stream, o_alpha,
                    o_use_dyn ? d_w4a4_row_inv_alpha_a : nullptr);
            }
            launch_mg_nvfp4_w4a4_tc_gemm(
                d_ffn_x_fp4, d_ffn_x_sc, lw.o_proj.fp4, lw.o_proj.sc, lw.o_proj.global_scale / o_alpha,
                d_sub_out, d_tc_splitk_scratch, tc_splitk_scratch_floats_, B, D, Qdim, stream,
                fuse_o_splitk ? &o_unreduced_sk : nullptr,
                o_use_dyn ? d_w4a4_row_inv_alpha_a : nullptr);
        } else {
            const bool fuse_o_splitk = use_v3_B && (tp_size == 1) && ((D & 7) == 0);
            linear_proj(B, d_attn_out, lw.o_proj, d_sub_out,
                        attn_wrote_half_scaled ? d_a_half_scaled : nullptr,
                        use_v2_B,
                        muse_glimmer_o_proj_max_splitk(batch_decode_fast_mode),
                        use_v3_B,
                        fuse_o_splitk ? &o_unreduced_sk : nullptr);
        }
        if (tp_size > 1) {
            allreduce_sub_out_bf16(d_sub_out, (size_t)B * (size_t)D);
        }
        const bool fuse_pre_mlp_fp4 = layer_ffn_w4a4 && ((D & 15) == 0);
        const bool gu_use_dyn = layer_ffn_w4a4 && use_dyn_row_scale;
        const bool skip_norm_pre_mlp = (use_v3_B && !layer_lt_gu && !layer_ffn_w4a4) || fuse_pre_mlp_fp4;
        const float o_sk_scale = layer_o_w4a4 ? (lw.o_proj.global_scale / o_alpha) : (lw.o_proj.global_scale * 16.0f);
        if (o_unreduced_sk > 1) {
            launch_mg_post_norm_res_pre_norm_splitk(
                d_tc_splitk_scratch, o_unreduced_sk, o_sk_scale,
                lw.post_attention_layernorm, d_hidden,
                lw.pre_feedforward_layernorm, skip_norm_pre_mlp ? nullptr : d_norm,
                B, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                nullptr, (use_v2_B && !layer_ffn_w4a4) ? d_a_half_scaled : nullptr,
                fuse_pre_mlp_fp4 ? d_ffn_x_fp4 : nullptr,
                fuse_pre_mlp_fp4 ? d_ffn_x_sc : nullptr,
                gu_alpha,
                o_use_dyn ? d_w4a4_row_inv_alpha_a : nullptr,
                (fuse_pre_mlp_fp4 && gu_use_dyn) ? d_w4a4_row_inv_alpha_b : nullptr);
        } else {
            launch_mg_post_norm_res_pre_norm(
                d_sub_out, lw.post_attention_layernorm, d_hidden,
                lw.pre_feedforward_layernorm, skip_norm_pre_mlp ? nullptr : d_norm,
                B, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                nullptr, (use_v2_B && !layer_ffn_w4a4) ? d_a_half_scaled : nullptr,
                false, nullptr, nullptr, 0, 0, nullptr, false, false,
                fuse_pre_mlp_fp4 ? d_ffn_x_fp4 : nullptr,
                fuse_pre_mlp_fp4 ? d_ffn_x_sc : nullptr,
                gu_alpha,
                (fuse_pre_mlp_fp4 && gu_use_dyn) ? d_w4a4_row_inv_alpha_b : nullptr);
        }

        int dn_unreduced_sk = 0;
        const bool fuse_dn_splitk = use_v3_B && (tp_size == 1) && ((D & 7) == 0) && (l < eff_end || run_lm_head);
        if (layer_ffn_w4a4) {
            const bool use_gu_sk2 =
                use_v2_B && d_gate_up_splitk != nullptr &&
                muse_glimmer_batch_decode_use_gate_up_sk2(batch_decode_fast_mode, use_gate_up_sk2);
            launch_mg_nvfp4_gate_up_swiglu_w4a4_tc(
                fuse_pre_mlp_fp4 ? nullptr : d_norm, d_ffn_x_fp4, d_ffn_x_sc,
                lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale / gu_alpha,
                lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale / gu_alpha,
                d_ffn_act_fp4, d_ffn_act_sc, nullptr,
                B, I, D, stream,
                use_gu_sk2 ? d_gate_up_splitk : nullptr,
                use_gu_sk2 ? gate_up_splitk_floats_ : 0u,
                gu_alpha, dn_alpha,
                gu_use_dyn ? d_w4a4_row_inv_alpha_b : nullptr);
            launch_mg_nvfp4_w4a4_tc_gemm(
                d_ffn_act_fp4, d_ffn_act_sc,
                lw.mlp_down_proj.fp4, lw.mlp_down_proj.sc, lw.mlp_down_proj.global_scale / dn_alpha,
                d_sub_out, d_tc_splitk_scratch, tc_splitk_scratch_floats_,
                B, D, I, stream,
                fuse_dn_splitk ? &dn_unreduced_sk : nullptr);
        } else if (layer_lt_gu && layer_lt_dn) {
            linear_proj_nvfp4_lt(B, d_norm, lw.mlp_gate_proj, d_mlp_gate, false);
            linear_proj_nvfp4_lt(B, d_norm, lw.mlp_up_proj, d_mlp_up, true);
            const int M_pad = ((B + 15) / 16) * 16;
            const int M_s_pad = ((M_pad + 127) / 128) * 128;
            launch_mg_swiglu_quant_nvfp4_swiz(d_mlp_gate, d_mlp_up, d_act_fp4, d_act_sc_swiz, B, M_pad, M_s_pad, I, stream);
            linear_proj_nvfp4_lt(B, nullptr, lw.mlp_down_proj, d_sub_out, true);
        } else if (layer_lt_gu) {
            linear_proj_nvfp4_lt(B, d_norm, lw.mlp_gate_proj, d_mlp_gate, false);
            linear_proj_nvfp4_lt(B, d_norm, lw.mlp_up_proj, d_mlp_up, true);
            launch_mg_swiglu(d_mlp_gate, d_mlp_up, d_mlp_act, B * I, stream);
            linear_proj(B, d_mlp_act, lw.mlp_down_proj, d_sub_out, nullptr, use_v2_B,
                        muse_glimmer_down_proj_max_splitk(batch_decode_fast_mode),
                        use_v3_B, fuse_dn_splitk ? &dn_unreduced_sk : nullptr);
        } else if (layer_lt_dn && use_v2_B && d_gate_up_splitk != nullptr &&
                   gate_up_splitk_floats_ >= 4u * (size_t)B * (size_t)I && D >= 512 &&
                   (I & 63) == 0 && d_act_fp4 != nullptr && d_act_sc_swiz != nullptr) {
            const int M_pad = ((B + 15) / 16) * 16;
            const int M_s_pad = ((M_pad + 127) / 128) * 128;
            launch_mg_nvfp4_gate_up_swiglu_quant_nvfp4_swiz(
                d_a_half_scaled,
                lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
                lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
                d_gate_up_splitk, gate_up_splitk_floats_,
                d_act_fp4, d_act_sc_swiz,
                B, M_pad, M_s_pad, I, D, stream);
            linear_proj_nvfp4_lt(B, nullptr, lw.mlp_down_proj, d_sub_out, true);
        } else {
            const bool use_gu_sk2 =
                use_v2_B && d_gate_up_splitk != nullptr &&
                muse_glimmer_batch_decode_use_gate_up_sk2(batch_decode_fast_mode, use_gate_up_sk2);
            const bool skip_mlp_bf16 = use_v3_B && !layer_lt_dn && ((I & 255) == 0);
            launch_mg_nvfp4_gate_up_swiglu(
                d_norm,
                lw.mlp_gate_proj.fp4, lw.mlp_gate_proj.sc, lw.mlp_gate_proj.global_scale,
                lw.mlp_up_proj.fp4, lw.mlp_up_proj.sc, lw.mlp_up_proj.global_scale,
                skip_mlp_bf16 ? nullptr : d_mlp_act, B, I, D, stream, coal256_pipe_mode, 0, sm_count_,
                use_v2_B ? d_a_half_scaled : nullptr,
                (use_v2_B && !layer_lt_dn) ? d_mlp_half_scaled : nullptr,
                use_v2_B,
                use_gu_sk2 ? d_gate_up_splitk : nullptr,
                use_gu_sk2 ? gate_up_splitk_floats_ : 0u,
                use_v3_B);
            if (layer_lt_dn) {
                linear_proj_nvfp4_lt(B, d_mlp_act, lw.mlp_down_proj, d_sub_out, false);
            } else {
                linear_proj(B, d_mlp_act, lw.mlp_down_proj, d_sub_out,
                            (use_v2_B && (I & 255) == 0) ? d_mlp_half_scaled : nullptr,
                            use_v2_B,
                            muse_glimmer_down_proj_max_splitk(batch_decode_fast_mode),
                            use_v3_B,
                            fuse_dn_splitk ? &dn_unreduced_sk : nullptr);
            }
        }
        if (tp_size > 1) {
            allreduce_sub_out_bf16(d_sub_out, (size_t)B * (size_t)D);
        }
        const float dn_sk_scale = layer_ffn_w4a4 ? (lw.mlp_down_proj.global_scale / dn_alpha) : (lw.mlp_down_proj.global_scale * 16.0f);
        if (l < eff_end) {
            const auto& nl = layers[l + 1];
            const bool next_lt_qkvg = use_lt_qkvg && nl.q_proj.sc_swiz && nl.k_proj.sc_swiz &&
                                      nl.v_proj.sc_swiz && nl.gate_proj.sc_swiz;
            const bool fuse_next_qkvg_fp4 = qkvg_w4a4_B && !next_lt_qkvg && ((D & 15) == 0);
            const float next_qkvg_alpha = fuse_next_qkvg_fp4 ? qkvg_act_alpha(nl) : 1.0f;
            const bool skip_norm_next = (use_v3_B && !next_lt_qkvg && !qkvg_w4a4_B) || fuse_next_qkvg_fp4;
            if (dn_unreduced_sk > 1) {
                launch_mg_post_norm_res_pre_norm_splitk(
                    d_tc_splitk_scratch, dn_unreduced_sk, dn_sk_scale,
                    lw.post_feedforward_layernorm, d_hidden,
                    layers[l + 1].input_layernorm, skip_norm_next ? nullptr : d_norm,
                    B, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                    nullptr, (use_v2_B && !qkvg_w4a4_B) ? d_a_half_scaled : nullptr,
                    fuse_next_qkvg_fp4 ? d_ffn_x_fp4 : nullptr,
                    fuse_next_qkvg_fp4 ? d_ffn_x_sc : nullptr,
                    next_qkvg_alpha,
                    nullptr,
                    (fuse_next_qkvg_fp4 && use_dyn_row_scale) ? d_w4a4_row_inv_alpha_a : nullptr);
            } else {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                    layers[l + 1].input_layernorm, skip_norm_next ? nullptr : d_norm,
                    B, D, cfg.post_norm_eps, cfg.rms_norm_eps, true, stream,
                    nullptr, (use_v2_B && !qkvg_w4a4_B) ? d_a_half_scaled : nullptr,
                    false, nullptr, nullptr, 0, 0, nullptr, false, false,
                    fuse_next_qkvg_fp4 ? d_ffn_x_fp4 : nullptr,
                    fuse_next_qkvg_fp4 ? d_ffn_x_sc : nullptr,
                    next_qkvg_alpha,
                    (fuse_next_qkvg_fp4 && use_dyn_row_scale) ? d_w4a4_row_inv_alpha_a : nullptr);
            }
            prev_layer_wrote_qkvg_fp4 = fuse_next_qkvg_fp4;
        } else if (!run_lm_head) {
            launch_mg_centered_rmsnorm_residual_add(
                d_sub_out, lw.post_feedforward_layernorm, d_hidden, B, D, cfg.post_norm_eps, stream);
        } else {
            const bool fuse_lm_fp4 = lm_head_w4a4_B && ((D & 15) == 0);
            const bool skip_norm_lm = (use_v3_B && !use_lt_lm_head && !lm_head_w4a4_B) || fuse_lm_fp4;
            if (dn_unreduced_sk > 1) {
                launch_mg_post_norm_res_pre_norm_splitk(
                    d_tc_splitk_scratch, dn_unreduced_sk, dn_sk_scale,
                    lw.post_feedforward_layernorm, d_hidden,
                    final_norm, skip_norm_lm ? nullptr : d_norm,
                    B, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream,
                    nullptr, (use_v2_B && !lm_head_w4a4_B) ? d_a_half_scaled : nullptr,
                    fuse_lm_fp4 ? d_ffn_x_fp4 : nullptr,
                    fuse_lm_fp4 ? d_ffn_x_sc : nullptr,
                    lm_alpha,
                    nullptr,
                    (fuse_lm_fp4 && use_dyn_row_scale) ? d_w4a4_row_inv_alpha_a : nullptr);
            } else {
                launch_mg_post_norm_res_pre_norm(
                    d_sub_out, lw.post_feedforward_layernorm, d_hidden,
                    final_norm, skip_norm_lm ? nullptr : d_norm,
                    B, D, cfg.post_norm_eps, cfg.rms_norm_eps, false, stream,
                    nullptr, (use_v2_B && !lm_head_w4a4_B) ? d_a_half_scaled : nullptr,
                    false, nullptr, nullptr, 0, 0, nullptr, false, false,
                    fuse_lm_fp4 ? d_ffn_x_fp4 : nullptr,
                    fuse_lm_fp4 ? d_ffn_x_sc : nullptr,
                    lm_alpha,
                    (fuse_lm_fp4 && use_dyn_row_scale) ? d_w4a4_row_inv_alpha_a : nullptr);
            }
        }
        if (df2.loaded && d_aux_taps) {
            const size_t aux_off = (size_t)std::max(0, aux_tok_offset);
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (muse_glimmer_dflash2_tap_layer_idx(df2.target_layer_ids[ti]) == l) {
                    __nv_bfloat16* dst = d_aux_taps + (ti * (size_t)aux_stride + aux_off) * (size_t)D;
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        dst, d_hidden, sizeof(__nv_bfloat16) * (size_t)B * (size_t)D,
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        if (pp_tap_layers != nullptr && !pp_tap_layers->empty() && d_pp_taps) {
            for (size_t ti = 0; ti < pp_tap_layers->size(); ++ti) {
                if ((int)(*pp_tap_layers)[ti] == l) {
                    __nv_bfloat16* dst = d_pp_taps + ti * (size_t)B * (size_t)D;
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        dst, d_hidden, sizeof(__nv_bfloat16) * (size_t)B * (size_t)D,
                        cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    if (run_lm_head) {
        const bool do_fused_argmax =
            fused_greedy_argmax && !use_lt_lm_head && !lm_head_w4a4_B && use_v2_B &&
            lm_head.global_scale > 0.0f && cfg.output_multiplier > 0.0f &&
            d_lm_argmax_part_v != nullptr && d_lm_argmax_part_i != nullptr;
        if (do_fused_argmax) {
            launch_mg_nvfp4_lm_head_argmax(
                d_norm, d_a_half_scaled,
                lm_head.fp4, lm_head.sc,
                d_lm_argmax_part_v, d_lm_argmax_part_i, d_out_ids,
                B, cfg.vocab_size, D, stream, use_v3_B);
        } else if (use_lt_lm_head) {
            linear_proj_nvfp4_lt(B, d_norm, lm_head, d_lm_head_bf16, false);
            launch_mg_bf16_logits_to_f32_softcap(
                d_lm_head_bf16, d_logits_f32, B, cfg.vocab_size, lm_head.N_pad,
                cfg.output_multiplier, logit_softcap_, stream);
        } else if (lm_head_w4a4_B) {
            if (!(eff_begin <= eff_end && ((D & 15) == 0))) {
                launch_mg_quant_bf16_to_nvfp4_rowwise(
                    d_norm, d_ffn_x_fp4, d_ffn_x_sc, B, D, stream, lm_alpha,
                    use_dyn_row_scale ? d_w4a4_row_inv_alpha_a : nullptr);
            }
            launch_mg_nvfp4_lm_head_softcap_w4a4_tc(
                d_ffn_x_fp4, d_ffn_x_sc,
                lm_head.fp4, lm_head.sc, lm_head.global_scale / lm_alpha,
                cfg.output_multiplier, logit_softcap_,
                d_logits_f32, B, cfg.vocab_size, D, stream,
                use_dyn_row_scale ? d_w4a4_row_inv_alpha_a : nullptr);
        } else {
            launch_mg_nvfp4_lm_head_softcap(
                d_norm, lm_head.fp4, lm_head.sc, lm_head.global_scale,
                cfg.output_multiplier, logit_softcap_,
                d_logits_f32, B, cfg.vocab_size, D, stream,
                coal256_pipe_mode, 0, sm_count_,
                use_v2_B ? d_a_half_scaled : nullptr, use_v2_B, use_v3_B);
        }
    }
}

void MuseGlimmerModel::forward_batch_decode_gpu(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, bool do_argmax, int layer_begin, int layer_end, bool run_embed, bool run_lm_head,
    bool record_ngram, int aux_tok_offset, const std::vector<uint16_t>* pp_tap_layers, bool allow_lt) {
    if (B <= 0) return;
    if (B > max_batch_rows_) {
        throw std::runtime_error("forward_batch_decode_gpu: batch size exceeds max_batch_rows_");
    }
    const int eff_begin = std::max(0, layer_begin);
    const int eff_end = (layer_end < 0) ? (cfg.num_hidden_layers - 1)
                                        : std::min(layer_end, cfg.num_hidden_layers - 1);
    if (eff_begin <= eff_end) {
        if (!h_slots) {
            throw std::runtime_error("forward_batch_decode_gpu: null h_slots");
        }
        for (int b = 0; b < B; ++b) {
            if (h_slots[b] < 0 || h_slots[b] >= max_slots) {
                throw std::runtime_error("forward_batch_decode_gpu: slot id out of range");
            }
        }
    }
    const bool full_local = run_embed && run_lm_head &&
                            eff_begin == 0 && eff_end == cfg.num_hidden_layers - 1;
    if (record_ngram && run_embed && spec_ngram && h_tokens) {
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            if (sid >= 0 && sid < max_slots) {
                if (h_positions[b] == 0) {
                    slot_ngram_hist[sid].clear();
                    slot_ngram_gate[sid] = NgramGateState{};
                }
                slot_ngram_hist[sid].push_back(h_tokens[b]);
            }
        }
    }
    const bool local_decode = !pp_cfg.enabled();
    if (!local_decode) {
        if (run_embed && h_tokens) {
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        MG_CHECK_CUDA(cudaMemcpyAsync(d_batch_positions, h_positions, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        if (eff_begin <= eff_end) {
            for (int l = eff_begin; l <= eff_end; ++l) {
                for (int b = 0; b < B; ++b) {
                    h_batch_k_ptrs[(size_t)l * (size_t)B + (size_t)b] = slots[h_slots[b]].k_caches[l];
                    h_batch_v_ptrs[(size_t)l * (size_t)B + (size_t)b] = slots[h_slots[b]].v_caches[l];
                }
            }
            const size_t ptr_off = (size_t)eff_begin * (size_t)B;
            const size_t ptr_bytes = (size_t)(eff_end - eff_begin + 1) * (size_t)B * sizeof(__nv_bfloat16*);
            MG_CHECK_CUDA(cudaMemcpyAsync(d_batch_k_ptrs + ptr_off, h_batch_k_ptrs.data() + ptr_off, ptr_bytes, cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_batch_v_ptrs + ptr_off, h_batch_v_ptrs.data() + ptr_off, ptr_bytes, cudaMemcpyHostToDevice, stream));
        }
    } else {
        if (run_embed && h_tokens) {
            std::memcpy(h_tokens_pinned, h_tokens, (size_t)B * sizeof(int32_t));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens_pinned, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        std::memcpy(h_positions_pinned, h_positions, (size_t)B * sizeof(int32_t));
        MG_CHECK_CUDA(cudaMemcpyAsync(d_batch_positions, h_positions_pinned, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        if (eff_begin <= eff_end) {
            std::memcpy(h_slots_pinned, h_slots, (size_t)B * sizeof(int32_t));
            MG_CHECK_CUDA(cudaMemcpyAsync(d_batch_slots, h_slots_pinned, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }

    const int Hq_loc = (tp_q_heads_ > 0) ? tp_q_heads_ : cfg.num_attention_heads;
    const int Hkv_loc = (tp_kv_heads_ > 0) ? tp_kv_heads_ : cfg.num_key_value_heads;
    const int prefix_len_tok = common_prefix_pages * kKvBlockSize;
    const bool use_cascade = allow_lt && local_decode && use_cascade_prefix && d_common_prefix_len != nullptr &&
                             muse_glimmer_use_cascade_prefix_attn(B, prefix_len_tok, 0, Hq_loc, Hkv_loc, cfg.head_dim);
    if (use_cascade && h_common_prefix_len_pinned) {
        *h_common_prefix_len_pinned = prefix_len_tok;
        MG_CHECK_CUDA(cudaMemcpyAsync(d_common_prefix_len, h_common_prefix_len_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    bool rdma_active = false;
    size_t rdma_slot_elems = 0u;
#ifdef WARPGRID_USE_IBVERBS
    rdma_active = tp_comm.rdma.active();
    rdma_slot_elems = static_cast<size_t>(DsTpRdmaAllReduce::kSlotElems);
#endif
    const bool use_lt_lm_head_cur =
        (allow_lt && !pp_cfg.enabled() && use_nvfp4_tc_prefill &&
         decode_lt_lm_head_min_b > 0 && B >= decode_lt_lm_head_min_b &&
         B <= lm_head_bf16_max_m_ && lm_head.sc_swiz && d_lm_head_bf16);
    const bool lm_head_w4a4_cur =
        muse_glimmer_lm_head_w4a4_tc_eligible(ffn_w4a4_tc_mode, has_sm120_tc, B, cfg.vocab_size, cfg.hidden_size) &&
        !use_lt_lm_head_cur && d_ffn_x_fp4 != nullptr && d_ffn_x_sc != nullptr;
    const bool do_fused_lm_argmax =
        do_argmax && run_lm_head && !use_lt_lm_head_cur && !lm_head_w4a4_cur &&
        batch_decode_fast_mode > 0 && eff_begin <= eff_end && B >= 2 && B <= 16 && (cfg.hidden_size & 255) == 0 &&
        lm_head.global_scale > 0.0f && cfg.output_multiplier > 0.0f &&
        d_a_half_scaled != nullptr && d_mlp_half_scaled != nullptr &&
        d_lm_argmax_part_v != nullptr && d_lm_argmax_part_i != nullptr;

    const bool tp_graph_fits = muse_glimmer_tp_graph_fits(
        tp_size, rdma_active, B, cfg.hidden_size, rdma_slot_elems);
    if (full_local && allow_lt && local_decode && tp_graph_fits && use_cuda_graph && B >= 1 && B <= max_slots && !profile_stages) {
        auto& graph_vec = use_cascade
            ? (do_argmax ? batch_decode_cascade_graphs : batch_decode_cascade_logits_graphs)
            : (do_argmax ? batch_decode_graphs : batch_decode_logits_graphs);
        if (!graph_vec[B]) {
            prewarm_decode_lt_plans(B);
            mg_capture_graph_or_eager(stream, &graph_vec[B], [&]() {
                forward_batch_decode_kernels_gpu(B, 0, -1, true, true, 0, nullptr, true, use_cascade, do_fused_lm_argmax);
                if (do_argmax && !do_fused_lm_argmax) {
                    launch_mg_argmax_f32(d_logits_f32, B, cfg.vocab_size, d_out_ids, stream);
                }
            });
        }
        if (graph_vec[B]) {
            MG_CHECK_CUDA(cudaGraphLaunch(graph_vec[B], stream));
            return;
        }
    }

    forward_batch_decode_kernels_gpu(B, eff_begin, eff_end, run_embed, run_lm_head, aux_tok_offset, pp_tap_layers, allow_lt, use_cascade, do_fused_lm_argmax);
    if (run_lm_head && do_argmax && !do_fused_lm_argmax) {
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
        cmd.start_pos = common_prefix_pages;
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
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(mb_act[mb_idx].data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_local_failover_replay(h_tokens + b, 1, h_positions[b], h_slots[b], false, true);
                launch_mg_argmax_f32(d_logits_f32, 1, cfg.vocab_size, d_out_ids, stream);
                if (h_out_tokens) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens + b, d_out_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                }
            }
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            return;
        }
        throw std::runtime_error("PP downstream batched activation handoff failed");
    }
    forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, true);
    if (h_out_tokens) {
        MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    check_rdma_ok();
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
        cmd.start_pos = common_prefix_pages;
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
    const bool is_failed_over = (tp_rank == 0) ? (pp_comm && pp_comm->is_failed_over()) : tp_failed_over_;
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(mb_act[mb_idx].data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        h_logits_flat.data(), d_logits_f32, h_logits_flat.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                return;
            }
            for (int b = 0; b < B; ++b) {
                pp_local_failover_replay(h_tokens + b, 1, h_positions[b], h_slots[b], false, true);
                if (tp_rank == 0) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size,
                        d_logits_f32, (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                }
            }
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            return;
        }
        throw std::runtime_error("PP downstream batched logits handoff failed");
    }
    forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false);
    if (tp_rank == 0) {
        h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_logits_flat.data(), d_logits_f32, h_logits_flat.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    check_rdma_ok();
}

void MuseGlimmerModel::commit_dspark_context(int accepted_len, int start_pos, int slot_id, int aux_tok_offset) {
    if (df2.loaded && d_aux_taps && accepted_len > 0) {
        if (slot_id >= 0 && slot_id < (int)df2_precommitted_len.size()) {
            int& pre = df2_precommitted_len[slot_id];
            if (pre > 0 && aux_tok_offset == 0 && accepted_len > pre) {
                start_pos += pre;
                accepted_len -= pre;
                pre = 0;
            }
        }
        if (accepted_len <= 0) return;
        const __nv_bfloat16* src = d_aux_taps + (size_t)std::max(0, aux_tok_offset) * (size_t)cfg.hidden_size;
        df2.store_context_kv(src, aux_stride, accepted_len, start_pos, slot_id);
    }
}

bool MuseGlimmerModel::spec_seed_history(int slot_id, const int32_t* toks, int n, bool reset) {
    if (slot_id < 0 || slot_id >= max_slots) return false;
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
    (void)anchor_pos;
    if (!spec_ngram || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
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
                        MG_CHECK_CUDA(cudaMemcpyAsync(
                            seq_taps.data() + (ti * (size_t)L + (size_t)t) * D,
                            d_aux_taps + ti * (size_t)aux_stride * D,
                            D * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                    }
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                }
            }
            if (n_taps > 0u) {
                const size_t dst_off = (size_t)std::max(0, aux_tok_offset);
                for (size_t ti = 0; ti < n_taps; ++ti) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        d_aux_taps + (ti * (size_t)aux_stride + dst_off) * D,
                        seq_taps.data() + ti * (size_t)L * D,
                        (size_t)L * D * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, pack.tokens.data(), (size_t)L * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        forward_tokens_gpu(L, start_pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false, aux_tok_offset);
        const size_t elems = (size_t)L * (size_t)cfg.hidden_size;
        if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
        MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardVerifyGreedy;
        cmd.T = L;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.flags = static_cast<uint32_t>(std::max(0, aux_tok_offset));
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)L * sizeof(int32_t));
    }
    forward_verify_greedy_impl(h_tokens, L, start_pos, h_out_tokens, slot_id, aux_tok_offset);
}

void MuseGlimmerModel::forward_verify_greedy_impl(
    const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id, int aux_tok_offset) {
    const bool use_pinned_h2d = use_df2_fast_commit && h_tokens_pinned && L <= max_batch_rows_;
    if (use_pinned_h2d) {
        std::memcpy(h_tokens_pinned, h_tokens, (size_t)L * sizeof(int32_t));
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens_pinned, (size_t)L * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else {
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)L * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    const bool use_pend_scalars =
        spec_pend && L <= kPendMaxVerifyPositions && d_pend_scalars != nullptr && h_pend_scalars_pinned != nullptr;
    const bool use_fused_lm_argmax =
        !use_pend_scalars &&
        muse_glimmer_fused_lm_head_argmax_eligible(
            verify_fast_epilogue_mode > 0, decode_lt_lm_head_min_b, L, cfg.vocab_size, cfg.hidden_size,
            lm_head.global_scale, cfg.output_multiplier) &&
        d_lm_argmax_part_v != nullptr && d_lm_argmax_part_i != nullptr;
    bool launched_graph = false;
    if (!use_pend_scalars && aux_tok_offset == 0 && use_cuda_graph && !profile_stages && L >= 2 && L <= 16 && slot_id >= 0 && slot_id < max_slots) {
        if (use_df2_fast_commit && h_positions_pinned) {
            h_positions_pinned[0] = start_pos;
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, h_positions_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        } else {
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        if (!verify_greedy_graphs[slot_id][L]) {
            prewarm_verify_lm_head_lt_plan(L);
            mg_capture_graph_or_eager(stream, &verify_greedy_graphs[slot_id][L], [&]() {
                forward_tokens_gpu(L, start_pos, slot_id, true, true, 0, -1, true, true, 0, nullptr, use_fused_lm_argmax);
                if (!use_fused_lm_argmax) {
                    launch_verify_argmax_f32(L);
                }
            });
        }
        if (verify_greedy_graphs[slot_id][L]) {
            MG_CHECK_CUDA(cudaGraphLaunch(verify_greedy_graphs[slot_id][L], stream));
            launched_graph = true;
        }
    }
    if (!launched_graph) {
        forward_tokens_gpu(L, start_pos, slot_id, false, true, 0, -1, true, true, aux_tok_offset, nullptr, use_fused_lm_argmax);
        if (use_pend_scalars) {
            launch_mg_pend_verify_scalars_f32(
                d_logits_f32, d_tokens, L, cfg.vocab_size, d_out_ids, d_pend_scalars, stream);
        } else if (!use_fused_lm_argmax) {
            launch_verify_argmax_f32(L);
        }
    }
    const bool use_pinned_d2h = h_out_tokens && use_df2_fast_commit && h_verify_out_pinned && L <= max_batch_rows_;
    if (h_out_tokens) {
        if (use_pinned_d2h) {
            MG_CHECK_CUDA(cudaMemcpyAsync(h_verify_out_pinned, d_out_ids, (size_t)L * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        } else {
            MG_CHECK_CUDA(cudaMemcpyAsync(h_out_tokens, d_out_ids, (size_t)L * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
    }
    if (use_pend_scalars) {
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_pend_scalars_pinned, d_pend_scalars, (size_t)L * sizeof(PendVerifyScalar), cudaMemcpyDeviceToHost, stream));
    }
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    last_pend_scalars_len = use_pend_scalars ? L : 0;
    if (use_pinned_d2h) {
        std::memcpy(h_out_tokens, h_verify_out_pinned, (size_t)L * sizeof(int32_t));
    }
    check_rdma_ok();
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
        MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
    if (!pp_cfg.enabled() && B >= 2 && total <= max_batch_rows_) {
        const auto pack = pack_pp_spec_multi_slot_batch(h_tokens, h_slots, h_positions, B, L);
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                slot_ngram_pre_verify_len[sid] = slot_ngram_hist[sid].size();
                slot_ngram_hist[sid].insert(slot_ngram_hist[sid].end(), seq_toks, seq_toks + L);
            }
        }
        if (tp_size > 1 && tp_rank == 0) {
            MgTpCmd cmd{};
            cmd.op = MgTpOp::ForwardBatchVerifyGreedy;
            cmd.T = total;
            tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
            tp_comm.ctrl.broadcast_bytes(pack.tokens.data(), (size_t)total * sizeof(int32_t));
            tp_comm.ctrl.broadcast_bytes(pack.slot_ids.data(), (size_t)total * sizeof(int32_t));
            tp_comm.ctrl.broadcast_bytes(pack.positions.data(), (size_t)total * sizeof(int32_t));
        }
        forward_batch_decode_gpu(
            pack.tokens.data(), pack.slot_ids.data(), pack.positions.data(),
            total, true, 0, -1, true, true, false, 0, nullptr, false);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_out_tokens, d_out_ids, (size_t)total * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        check_rdma_ok();
        return;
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
        const size_t tb = (size_t)kvqsa_cfg.effective_ratio() * (size_t)kvqsa_cfg.idx_dim * sizeof(__nv_bfloat16);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            if (!layers[l].has_kvqsa || l >= (int)slots[slot_id].kvqsa_k_tails.size()) continue;
            if (!slots[slot_id].kvqsa_k_tails[l] || !slots[slot_id].kvqsa_tail_snaps[l]) continue;
            const __nv_bfloat16* src =
                slots[slot_id].kvqsa_tail_snaps[l] + (size_t)(accepted_len - 1) * (tb / sizeof(__nv_bfloat16));
            MG_CHECK_CUDA(cudaMemcpyAsync(
                slots[slot_id].kvqsa_k_tails[l], src, tb, cudaMemcpyDeviceToDevice, stream));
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

void MuseGlimmerModel::forward_verify_logits_gpu_only(
    const int32_t* h_tokens, int L, int start_pos, int slot_id, int aux_tok_offset) {
    if (use_df2_fast_commit && h_tokens_pinned && L <= max_batch_rows_) {
        std::memcpy(h_tokens_pinned, h_tokens, (size_t)L * sizeof(int32_t));
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens_pinned, (size_t)L * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else {
        MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, h_tokens, (size_t)L * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    bool launched_graph = false;
    if (aux_tok_offset == 0 && use_cuda_graph && !profile_stages && L >= 2 && L <= 16 && slot_id >= 0 && slot_id < max_slots) {
        if (use_df2_fast_commit && h_positions_pinned) {
            h_positions_pinned[0] = start_pos;
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, h_positions_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        } else {
            MG_CHECK_CUDA(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        if (!verify_logits_graphs[slot_id][L]) {
            prewarm_verify_lm_head_lt_plan(L);
            mg_capture_graph_or_eager(stream, &verify_logits_graphs[slot_id][L], [&]() {
                forward_tokens_gpu(L, start_pos, slot_id, true, true);
            });
        }
        if (verify_logits_graphs[slot_id][L]) {
            MG_CHECK_CUDA(cudaGraphLaunch(verify_logits_graphs[slot_id][L], stream));
            launched_graph = true;
        }
    }
    if (!launched_graph) {
        forward_tokens_gpu(L, start_pos, slot_id, false, true, 0, -1, true, true, aux_tok_offset);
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
            MG_CHECK_CUDA(cudaMemcpyAsync(d_tokens, pack.tokens.data(), (size_t)L * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            forward_tokens_gpu(L, start_pos, slot_id, false, false, pp_layer_start, pp_layer_end, true, false, aux_tok_offset);
            const size_t elems = (size_t)L * (size_t)cfg.hidden_size;
            if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                        MG_CHECK_CUDA(cudaMemcpyAsync(
                            seq_taps.data() + (ti * (size_t)L + (size_t)t) * D,
                            d_aux_taps + ti * (size_t)aux_stride * D,
                            D * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                    }
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                }
            }
            if (n_taps > 0u) {
                const size_t dst_off = (size_t)std::max(0, aux_tok_offset);
                for (size_t ti = 0; ti < n_taps; ++ti) {
                    MG_CHECK_CUDA(cudaMemcpyAsync(
                        d_aux_taps + (ti * (size_t)aux_stride + dst_off) * D,
                        seq_taps.data() + ti * (size_t)L * D,
                        (size_t)L * D * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                }
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
    if (tp_size > 1 && tp_rank == 0) {
        MgTpCmd cmd{};
        cmd.op = MgTpOp::ForwardVerifySampled;
        cmd.T = L;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.flags = static_cast<uint32_t>(std::max(0, aux_tok_offset));
        tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)L * sizeof(int32_t));
    }
    forward_verify_logits_gpu_only(h_tokens, L, start_pos, slot_id, aux_tok_offset);
    int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
    std::vector<SparseDryEntry> h_dry_entries;
    const bool dry_packed = (L <= kSampledVerifyMaxRows)
        ? pack_sparse_dry_block(dry_tracker, h_tokens + 1, L - 1, 0, h_dry_offsets, h_dry_entries)
        : false;
    const bool use_gpu_extract = (min_p <= 0.0f) && dry_packed && (L <= kSampledVerifyMaxRows) &&
                                 d_sampled_summaries && d_sampled_cands &&
                                 h_sampled_sums_pin && h_sampled_cands_pin &&
                                 h_dry_entries.size() <= (size_t)kSampledVerifyMaxRows * 256u;
    if (use_gpu_extract) {
        SampledVerifyExtractArgs args{};
        fill_verify_row_args(args, 0, L - 1, h_tokens + 1, temp, top_p, think_tracker, top_k);
        const SparseDryEntry* dry_ent_ptr = nullptr;
        const int32_t* dry_off_ptr = nullptr;
        if (!h_dry_entries.empty()) {
            MG_CHECK_CUDA(cudaMemcpyAsync(
                d_sampled_dry_entries, h_dry_entries.data(),
                h_dry_entries.size() * sizeof(SparseDryEntry), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(
                d_sampled_dry_offsets, h_dry_offsets,
                (size_t)(L + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            dry_ent_ptr = d_sampled_dry_entries;
            dry_off_ptr = d_sampled_dry_offsets;
        }
        launch_sampled_verify_extract(
            d_logits_f32, d_sampled_summaries, d_sampled_cands,
            L, 0, cfg.vocab_size, 0, cfg.vocab_size,
            0.0f, args, stream, dry_ent_ptr, dry_off_ptr);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_sampled_sums_pin, d_sampled_summaries,
            (size_t)L * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_sampled_cands_pin, d_sampled_cands,
            (size_t)L * (size_t)kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        check_rdma_ok();

        SpecVerifyResult gpu_res{};
        if (speculative_verify_from_shards(
                h_sampled_sums_pin, h_sampled_cands_pin, 1, L, 0, L - 1,
                cfg.vocab_size, h_tokens + 1, temp, top_p, rng, gpu_res, top_k, draft_dists)) {
            return gpu_res;
        }
    }

    std::vector<float> h_logits((size_t)L * (size_t)cfg.vocab_size);
    MG_CHECK_CUDA(cudaMemcpyAsync(
        h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
    check_rdma_ok();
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
        MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
    if (!pp_cfg.enabled() && B >= 2 && total <= max_batch_rows_) {
        const auto pack = pack_pp_spec_multi_slot_batch(h_tokens, h_slots, h_positions, B, L);
        for (int b = 0; b < B; ++b) {
            const int sid = h_slots[b];
            const int32_t* seq_toks = h_tokens + (size_t)b * (size_t)L;
            if (spec_ngram && sid >= 0 && sid < max_slots) {
                slot_ngram_pre_verify_len[sid] = slot_ngram_hist[sid].size();
                slot_ngram_hist[sid].insert(slot_ngram_hist[sid].end(), seq_toks, seq_toks + L);
            }
        }
        if (tp_size > 1 && tp_rank == 0) {
            MgTpCmd cmd{};
            cmd.op = MgTpOp::ForwardBatchVerifySampled;
            cmd.T = total;
            tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
            tp_comm.ctrl.broadcast_bytes(pack.tokens.data(), (size_t)total * sizeof(int32_t));
            tp_comm.ctrl.broadcast_bytes(pack.slot_ids.data(), (size_t)total * sizeof(int32_t));
            tp_comm.ctrl.broadcast_bytes(pack.positions.data(), (size_t)total * sizeof(int32_t));
        }
        forward_batch_decode_gpu(
            pack.tokens.data(), pack.slot_ids.data(), pack.positions.data(),
            total, false, 0, -1, true, true, false, 0, nullptr, false);

        bool all_min_p_zero = true;
        for (int b = 0; b < B; ++b) {
            if (min_ps && min_ps[b] > 0.0f) { all_min_p_zero = false; break; }
        }
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
        bool dry_packed = (total <= kSampledVerifyMaxRows);
        if (dry_packed) {
            for (int b = 0; b < B; ++b) {
                const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
                if (!pack_sparse_dry_block(dt, h_tokens + (size_t)b * (size_t)L + 1, L - 1, b * L, h_dry_offsets, h_dry_entries)) {
                    dry_packed = false;
                    break;
                }
            }
        }
        if (all_min_p_zero && dry_packed && total <= kSampledVerifyMaxRows &&
            d_sampled_summaries && d_sampled_cands && h_sampled_sums_pin && h_sampled_cands_pin &&
            h_dry_entries.size() <= (size_t)kSampledVerifyMaxRows * 256u) {
            SampledVerifyExtractArgs args{};
            for (int b = 0; b < B; ++b) {
                fill_verify_row_args(
                    args, b * L, L - 1, h_tokens + (size_t)b * (size_t)L + 1,
                    temps[b], top_ps[b],
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0);
            }
            const SparseDryEntry* dry_ent_ptr = nullptr;
            const int32_t* dry_off_ptr = nullptr;
            if (!h_dry_entries.empty()) {
                MG_CHECK_CUDA(cudaMemcpyAsync(
                    d_sampled_dry_entries, h_dry_entries.data(),
                    h_dry_entries.size() * sizeof(SparseDryEntry), cudaMemcpyHostToDevice, stream));
                MG_CHECK_CUDA(cudaMemcpyAsync(
                    d_sampled_dry_offsets, h_dry_offsets,
                    (size_t)(total + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                dry_ent_ptr = d_sampled_dry_entries;
                dry_off_ptr = d_sampled_dry_offsets;
            }
            launch_sampled_verify_extract(
                d_logits_f32, d_sampled_summaries, d_sampled_cands,
                total, 0, cfg.vocab_size, 0, cfg.vocab_size,
                0.0f, args, stream, dry_ent_ptr, dry_off_ptr);
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_sampled_sums_pin, d_sampled_summaries,
                (size_t)total * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_sampled_cands_pin, d_sampled_cands,
                (size_t)total * (size_t)kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            check_rdma_ok();

            bool all_ok = true;
            std::vector<bool> slot_ok((size_t)B, false);
            for (int b = 0; b < B; ++b) {
                SpecVerifyResult gpu_res{};
                if (speculative_verify_from_shards(
                        h_sampled_sums_pin, h_sampled_cands_pin, 1, total, b * L, L - 1,
                        cfg.vocab_size, h_tokens + (size_t)b * (size_t)L + 1,
                        temps[b], top_ps[b], *rngs[b], gpu_res,
                        top_ks ? top_ks[b] : 0,
                        draft_dists ? draft_dists[b] : nullptr)) {
                    h_out_results[b] = gpu_res;
                    slot_ok[(size_t)b] = true;
                } else {
                    all_ok = false;
                }
            }
            if (all_ok) return;
            std::vector<float> h_logits((size_t)total * (size_t)cfg.vocab_size);
            MG_CHECK_CUDA(cudaMemcpyAsync(
                h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int b = 0; b < B; ++b) {
                if (slot_ok[(size_t)b]) continue;
                h_out_results[b] = speculative_verify_sequence(
                    h_logits.data() + (size_t)(b * L) * (size_t)cfg.vocab_size, L - 1, cfg.vocab_size,
                    h_tokens + (size_t)b * (size_t)L + 1, temps[b], top_ps[b], *rngs[b], 0.0f,
                    draft_dists ? draft_dists[b] : nullptr,
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0,
                    min_ps ? min_ps[b] : 0.0f,
                    dry_trackers ? dry_trackers[b] : nullptr);
            }
            return;
        }
        std::vector<float> h_logits((size_t)total * (size_t)cfg.vocab_size);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        check_rdma_ok();
        for (int b = 0; b < B; ++b) {
            h_out_results[b] = speculative_verify_sequence(
                h_logits.data() + (size_t)(b * L) * (size_t)cfg.vocab_size, L - 1, cfg.vocab_size,
                h_tokens + (size_t)b * (size_t)L + 1, temps[b], top_ps[b], *rngs[b], 0.0f,
                draft_dists ? draft_dists[b] : nullptr,
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0,
                min_ps ? min_ps[b] : 0.0f,
                dry_trackers ? dry_trackers[b] : nullptr);
        }
        return;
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
            MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            for (int b = 0; b < B; ++b) {
                h_out_tokens[b] = pp_sample_token(
                    h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
            }
        } else {
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaMemcpyAsync(mb_act[mb_idx].data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
            MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                for (int b = 0; b < B; ++b) {
                    h_out_tokens[b] = pp_sample_token(
                        h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
                }
            } else {
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
            }
            return;
        }
        std::vector<float> row_logits((size_t)cfg.vocab_size);
        for (int b = 0; b < B; ++b) {
            pp_local_failover_replay(nullptr, 0, h_positions[b] + 1, h_slots[b], false);
            if (tp_rank == 0 && h_out_tokens && sp) {
                MG_CHECK_CUDA(cudaMemcpyAsync(row_logits.data(), d_logits_f32, row_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                h_out_tokens[b] = pp_sample_token(row_logits.data(), cfg.vocab_size, sp[b], cfg.final_logit_softcapping);
            } else {
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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

    const float temp0 = temps ? temps[0] : 0.0f;
    const bool can_gpu_sample = mg_should_use_gpu_batch_sampler(
        B, tp_size, pp_cfg.enabled(), max_slots, temp0);

    if (can_gpu_sample) {
        if (tp_size > 1 && tp_rank == 0) {
            MgTpCmd cmd{};
            cmd.op = MgTpOp::ForwardBatchDecodeLogitsGpuOnly;
            cmd.T = B;
            cmd.start_pos = common_prefix_pages;
            tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
            tp_comm.ctrl.broadcast_bytes(h_tokens, (size_t)B * sizeof(int32_t));
            tp_comm.ctrl.broadcast_bytes(h_slots, (size_t)B * sizeof(int32_t));
            tp_comm.ctrl.broadcast_bytes(h_positions, (size_t)B * sizeof(int32_t));
        }
        forward_batch_decode_gpu(h_tokens, h_slots, h_positions, B, false);

        std::vector<std::pair<int32_t, float>> dry_pens;
        int32_t total_dry = 0;
        std::uniform_real_distribution<double> udist(0.0, 1.0);
        for (int b = 0; b < B; ++b) {
            MgSampleRowParams rp{};
            rp.temp = temps ? temps[b] : 0.0f;
            rp.top_p = top_ps ? top_ps[b] : 1.0f;
            rp.min_p = min_ps ? min_ps[b] : 0.0f;
            rp.top_k = top_ks ? top_ks[b] : 0;
            rp.bias_tok = -1;
            rp.bias_val = 0.0f;
            if (think_trackers && think_trackers[b]) {
                const float tb = think_trackers[b]->end_message_bias();
                if (tb > 0.0f) {
                    rp.bias_tok = think_trackers[b]->end_message_id;
                    rp.bias_val = tb;
                }
            }
            rp.dry_offset = total_dry;
            rp.dry_count = 0;
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
                if (!dry_pens.empty()) {
                    const size_t need = (size_t)total_dry + dry_pens.size();
                    if (need > dry_buf_cap_) {
                        const size_t new_cap = std::max(need, dry_buf_cap_ * 2u);
                        int32_t* new_h_toks = reinterpret_cast<int32_t*>(host_pinned_alloc(new_cap * sizeof(int32_t)));
                        float* new_h_vals = reinterpret_cast<float*>(host_pinned_alloc(new_cap * sizeof(float)));
                        if (total_dry > 0) {
                            std::memcpy(new_h_toks, h_dry_toks_pinned, (size_t)total_dry * sizeof(int32_t));
                            std::memcpy(new_h_vals, h_dry_vals_pinned, (size_t)total_dry * sizeof(float));
                        }
                        int32_t* new_d_toks = reinterpret_cast<int32_t*>(gpu_alloc(new_cap * sizeof(int32_t)));
                        float* new_d_vals = reinterpret_cast<float*>(gpu_alloc(new_cap * sizeof(float)));
                        host_pinned_free(h_dry_toks_pinned);
                        host_pinned_free(h_dry_vals_pinned);
                        gpu_free(d_dry_toks);
                        gpu_free(d_dry_vals);
                        h_dry_toks_pinned = new_h_toks;
                        h_dry_vals_pinned = new_h_vals;
                        d_dry_toks = new_d_toks;
                        d_dry_vals = new_d_vals;
                        dry_buf_cap_ = new_cap;
                    }
                    for (const auto& kv : dry_pens) {
                        h_dry_toks_pinned[total_dry] = kv.first;
                        h_dry_vals_pinned[total_dry] = kv.second;
                        ++total_dry;
                    }
                    rp.dry_count = (int32_t)dry_pens.size();
                }
            }
            rp.uniform_u = (rngs && rngs[b] && mg_sample_consumes_draw(
                rp.temp, rp.dry_count, rp.bias_tok, rp.bias_val, cfg.vocab_size)) ? udist(*rngs[b]) : 0.0;
            h_sample_params_pinned[b] = rp;
        }

        MG_CHECK_CUDA(cudaMemcpyAsync(
            d_sample_params, h_sample_params_pinned,
            (size_t)B * sizeof(MgSampleRowParams), cudaMemcpyHostToDevice, stream));
        if (total_dry > 0) {
            MG_CHECK_CUDA(cudaMemcpyAsync(
                d_dry_toks, h_dry_toks_pinned, (size_t)total_dry * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            MG_CHECK_CUDA(cudaMemcpyAsync(
                d_dry_vals, h_dry_vals_pinned, (size_t)total_dry * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        const bool use_radix = mg_use_radix_batch(radix_sampler, B, tp_size, pp_cfg.enabled());
        launch_mg_sample_f32_batch(
            d_logits_f32, B, cfg.vocab_size,
            d_sample_params, d_dry_toks, d_dry_vals, d_out_ids, stream, use_radix,
            (use_radix && radix_splitv) ? &sample_splitv_scratch_ : nullptr);
        MG_CHECK_CUDA(cudaMemcpyAsync(
            h_out_ids_pinned, d_out_ids, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
        check_rdma_ok();

        bool any_fallback = false;
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = h_out_ids_pinned[b];
            if (h_out_tokens[b] < 0) any_fallback = true;
            if (sampler_stats && h_sample_params_pinned[b].temp > 0.0f) {
                ++sampled_rows;
                if (use_radix) ++radix_rows;
                if (h_out_tokens[b] < 0) ++host_fallback_rows;
            }
        }
        if (any_fallback) {
            // Use the CPU reference when candidate collection or ordering is ambiguous.
            std::vector<float> row_logits((size_t)cfg.vocab_size);
            for (int b = 0; b < B; ++b) {
                if (h_out_tokens[b] >= 0) continue;
                const MgSampleRowParams& rp = h_sample_params_pinned[b];
                MG_CHECK_CUDA(cudaMemcpyAsync(
                    row_logits.data(),
                    d_logits_f32 + (size_t)b * (size_t)cfg.vocab_size,
                    (size_t)cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                const std::vector<std::pair<int32_t, float>>* dp = nullptr;
                if (rp.dry_count > 0) {
                    dry_pens.clear();
                    dry_pens.reserve((size_t)rp.dry_count);
                    for (int j = 0; j < rp.dry_count; ++j) {
                        dry_pens.emplace_back(
                            h_dry_toks_pinned[rp.dry_offset + j],
                            h_dry_vals_pinned[rp.dry_offset + j]);
                    }
                    dp = &dry_pens;
                }
                auto dist = build_filtered_distribution(
                    row_logits.data(), cfg.vocab_size, rp.temp, rp.top_p,
                    0.0f, rp.bias_tok, rp.bias_val, rp.top_k, rp.min_p, dp);
                int32_t out_tok = dist.empty() ? 0 : dist.back().second;
                double acc = 0.0;
                for (const auto& kv : dist) {
                    acc += kv.first;
                    if (rp.uniform_u < acc) {
                        out_tok = kv.second;
                        break;
                    }
                }
                h_out_tokens[b] = out_tok;
            }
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
        if (B == 1 && temps[b] > 0.f) {
            static const bool enabled = mg_cpu_topk64_enabled(std::getenv("WARPGRID_MG_CPU_TOPK64"));
            if (mg_cpu_topk64_allowed(B, max_slots, tp_size, pp_cfg.enabled(), enabled)) {
                const auto dist = mg_try_topk64(row, cfg.vocab_size, temps[b], top_ps[b],
                                               top_ks ? top_ks[b] : 0,
                                               min_ps ? min_ps[b] : 0.f, tb, dp);
                if (!dist.empty()) {
                    h_out_tokens[b] = sample_from_distribution(dist, *rngs[b]);
                    continue;
                }
            }
        }
        h_out_tokens[b] = sample_token(
            row, cfg.vocab_size, temps[b], top_ps[b], *rngs[b],
            0.0f, btok, tb, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
    }
}

void MuseGlimmerModel::run_pp_worker_loop() {
    if (!pp_comm || (pp_cfg.role != PpRole::Worker && pp_cfg.role != PpRole::Tail)) return;
    fprintf(stderr, "[warpgrid-pp] MuseGlimmer CUDA %s ready on layers %d-%d\n",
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
            fprintf(stderr, "[warpgrid-pp] MuseGlimmer CUDA rebalanced to %s on layers %d-%d\n",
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
            const int max_T_cap = ((std::max(max_batch_tokens, max_L) + 15) / 16) * 16;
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
                ensure_pp_taps_buffer(local_taps.size() * (size_t)ah.T * (size_t)cfg.hidden_size * sizeof(__nv_bfloat16));
            }
            MG_CHECK_CUDA(cudaMemcpyAsync(d_hidden, act.data(), act.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    sent_ok = pp_comm->send_logits_return(ah.req_seq, ah.slot_id, n_rows, (uint32_t)cfg.vocab_size, h_logits.data(), tap_out);
                } else if (tail_sample) {
                    std::vector<float> h_logits((size_t)cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    const int32_t tok = pp_sample_token(h_logits.data(), cfg.vocab_size, sp, cfg.final_logit_softcapping);
                    sent_ok = pp_comm->send_token_return(ah.req_seq, ah.slot_id, tok, ah.T, nullptr, 1, tap_out);
                } else {
                    launch_mg_argmax_f32(d_logits_f32, n_rows, cfg.vocab_size, d_out_ids, stream);
                    std::vector<int32_t> toks((size_t)n_rows);
                    MG_CHECK_CUDA(cudaMemcpyAsync(toks.data(), d_out_ids, toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                ensure_pp_taps_buffer(local_taps.size() * (size_t)B * (size_t)cfg.hidden_size * sizeof(__nv_bfloat16));
            }
            MG_CHECK_CUDA(cudaMemcpyAsync(d_hidden, batch.data.data(), batch.data.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    sent_ok = pp_comm->send_batch_logits_return(batch.hdr.req_seq, B, (uint32_t)cfg.vocab_size, h_logits.data(), tap_out);
                } else if (tail_sample) {
                    std::vector<float> h_logits((size_t)B * (size_t)cfg.vocab_size);
                    MG_CHECK_CUDA(cudaMemcpyAsync(h_logits.data(), d_logits_f32, h_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    std::vector<int32_t> toks((size_t)B);
                    for (int b = 0; b < B; ++b) {
                        toks[(size_t)b] = pp_sample_token(
                            h_logits.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size,
                            batch.sample_params[(size_t)b], cfg.final_logit_softcapping);
                    }
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, toks.data(), tap_out);
                } else {
                    std::vector<int32_t> toks((size_t)B);
                    MG_CHECK_CUDA(cudaMemcpyAsync(toks.data(), d_out_ids, toks.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    sent_ok = pp_comm->send_batch_token_return(batch.hdr.req_seq, B, toks.data(), tap_out);
                }
                if (!sent_ok) {
                    if (!reconnect_upstream()) break;
                    continue;
                }
            } else {
                const size_t elems = (size_t)B * (size_t)cfg.hidden_size;
                if (pp_act_buf.size() < elems) pp_act_buf.resize(elems);
                MG_CHECK_CUDA(cudaMemcpyAsync(pp_act_buf.data(), d_hidden, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
    teardown_tp_resources(
        tp_rank == 0,
        tp_comm.is_faulted(),
        [&]() {
            MgTpCmd cmd{};
            cmd.op = MgTpOp::Shutdown;
            tp_comm.ctrl.broadcast_bytes(&cmd, sizeof(cmd));
        },
        [&]() { tp_comm.signal_abort(); },
        [&]() {
            if (stream) (void)cudaStreamSynchronize(stream);
        },
        [&]() { destroy_graphs(); },
        [&]() { tp_comm.shutdown(); },
        [&]() { tp_comm.abort(); });
}

void MuseGlimmerModel::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    fprintf(stderr, "[warpgrid-tp] MuseGlimmer CUDA TP worker rank %d/%d ready (layers %d-%d)\n",
            tp_rank, tp_size, pp_layer_start, pp_layer_end);
    std::vector<int32_t> tok_buf;
    std::vector<int32_t> slot_buf;
    std::vector<int32_t> pos_buf;
    std::vector<uint16_t> act_buf;
    std::vector<muse_glimmer_vision::ImageSpan> vis_spans;
    std::vector<float> dummy_logits;
    for (;;) {
        MgTpCmd cmd{};
        try {
            tp_comm.ctrl.recv_bytes(&cmd, sizeof(cmd));
        } catch (...) {
            break;
        }
        if (cmd.op == MgTpOp::Shutdown) break;
        try {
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
                       cmd.op == MgTpOp::ForwardBatchDecodeSampled || cmd.op == MgTpOp::ForwardBatchDecodeLogitsGpuOnly) {
                const int B = std::max(0, cmd.T);
                common_prefix_pages = (use_cascade_prefix && cmd.start_pos >= 8) ? cmd.start_pos : 0;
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
                    } else if (cmd.op == MgTpOp::ForwardBatchDecodeLogitsGpuOnly) {
                        forward_batch_decode_gpu(tok_buf.data(), slot_buf.data(), pos_buf.data(), B, false);
                        MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                        check_rdma_ok();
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
                MG_CHECK_CUDA(cudaMemcpyAsync(d_hidden, act_buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                forward_tokens_gpu(cmd.T, cmd.start_pos, cmd.slot_id, false, all_logits,
                                   pp_layer_start, pp_layer_end, false, is_tail);
                MG_CHECK_CUDA(cudaStreamSynchronize(stream));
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
                    MG_CHECK_CUDA(cudaMemcpyAsync(d_hidden, act_buf.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                    forward_batch_decode_gpu(nullptr, slot_buf.data(), pos_buf.data(), B,
                                             is_tail && !want_logits && !tail_sample, pp_layer_start, pp_layer_end, false, is_tail);
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                }
            } else if (cmd.op == MgTpOp::ForwardVerifyGreedy) {
                const int L = std::max(0, cmd.T);
                tok_buf.resize(static_cast<size_t>(L));
                if (L > 0) {
                    tp_comm.ctrl.recv_bytes(tok_buf.data(), static_cast<size_t>(L) * sizeof(int32_t));
                    forward_verify_greedy_impl(
                        tok_buf.data(), L, cmd.start_pos, nullptr, cmd.slot_id, static_cast<int>(cmd.flags));
                }
            } else if (cmd.op == MgTpOp::ForwardBatchVerifyGreedy || cmd.op == MgTpOp::ForwardBatchVerifySampled) {
                const int total = std::max(0, cmd.T);
                common_prefix_pages = 0;
                tok_buf.resize(static_cast<size_t>(total));
                slot_buf.resize(static_cast<size_t>(total));
                pos_buf.resize(static_cast<size_t>(total));
                if (total > 0) {
                    tp_comm.ctrl.recv_bytes(tok_buf.data(), static_cast<size_t>(total) * sizeof(int32_t));
                    tp_comm.ctrl.recv_bytes(slot_buf.data(), static_cast<size_t>(total) * sizeof(int32_t));
                    tp_comm.ctrl.recv_bytes(pos_buf.data(), static_cast<size_t>(total) * sizeof(int32_t));
                    const bool do_argmax = (cmd.op == MgTpOp::ForwardBatchVerifyGreedy);
                    forward_batch_decode_gpu(
                        tok_buf.data(), slot_buf.data(), pos_buf.data(),
                        total, do_argmax, 0, -1, true, true, false, 0, nullptr, false);
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    check_rdma_ok();
                }
            } else if (cmd.op == MgTpOp::ForwardVerifySampled) {
                const int L = std::max(0, cmd.T);
                tok_buf.resize(static_cast<size_t>(L));
                if (L > 0) {
                    tp_comm.ctrl.recv_bytes(tok_buf.data(), static_cast<size_t>(L) * sizeof(int32_t));
                    forward_verify_logits_gpu_only(
                        tok_buf.data(), L, cmd.start_pos, cmd.slot_id, static_cast<int>(cmd.flags));
                    MG_CHECK_CUDA(cudaStreamSynchronize(stream));
                    check_rdma_ok();
                }
            } else if (cmd.op == MgTpOp::SetSlotVision) {
                const size_t total_rows = static_cast<size_t>(std::max(0, cmd.T));
                const size_t n_spans = static_cast<size_t>(std::max(0, cmd.start_pos));
                vis_spans.resize(n_spans);
                if (n_spans > 0u) {
                    tp_comm.ctrl.recv_bytes(
                        vis_spans.data(), n_spans * sizeof(muse_glimmer_vision::ImageSpan));
                }
                const size_t elems = total_rows * static_cast<size_t>(cfg.hidden_size);
                act_buf.resize(elems);
                if (elems > 0u) {
                    tp_comm.ctrl.recv_bytes(act_buf.data(), elems * sizeof(uint16_t));
                }
                set_slot_vision_local(cmd.slot_id, vis_spans, act_buf.data(), total_rows);
            } else if (cmd.op == MgTpOp::ClearSlotVision) {
                clear_slot_vision_local(cmd.slot_id);
            } else if (cmd.op == MgTpOp::PpRebalance) {
                pp_apply_rebalanced_range(cmd.start_pos, cmd.slot_id, (cmd.flags & 1u) != 0u);
            }
        } catch (const std::exception& e) {
            fprintf(stderr, "[warpgrid-tp] MuseGlimmer rank=%d op=%d failed: %s; aborting\n",
                    tp_rank, static_cast<int>(cmd.op), e.what());
            tp_comm.signal_abort();
            break;
        } catch (...) {
            fprintf(stderr, "[warpgrid-tp] MuseGlimmer rank=%d op=%d failed with unknown exception; aborting\n",
                    tp_rank, static_cast<int>(cmd.op));
            tp_comm.signal_abort();
            break;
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
    const double total = (prof.embed_ms + prof.norm_ms + prof.qkvg_ms + prof.attn_ms +
                          prof.oproj_ms + prof.mlp_gu_ms + prof.mlp_dn_ms + prof.lm_head_ms) / n;
    fprintf(stderr,
            "[warpgrid-prof] MuseGlimmer CUDA (%d steps, avg %.2f ms/step = %.2f tok/s):\n"
            "  embed=%.2f ms  norm=%.2f ms  qkvg=%.2f ms  attn=%.2f ms\n"
            "  o_proj=%.2f ms  mlp_gu=%.2f ms  mlp_dn=%.2f ms  lm_head=%.2f ms\n",
            prof.steps, total, total > 0.0 ? (1000.0 / total) : 0.0,
            prof.embed_ms / n, prof.norm_ms / n, prof.qkvg_ms / n, prof.attn_ms / n,
            prof.oproj_ms / n, prof.mlp_gu_ms / n, prof.mlp_dn_ms / n, prof.lm_head_ms / n);
}

}
#include "models/muse_glimmer/cuda/vision.cuh"
