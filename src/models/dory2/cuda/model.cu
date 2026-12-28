#include "models/dory2/cuda/model.hpp"
#include "models/dory2/cuda/kernels.cuh"
#include "models/dory2/reference.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ink {

namespace {

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline void cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cublas error " + std::to_string(static_cast<int>(st)));
    }
}

struct DeviceArena {
    std::vector<void*> ptrs;
    ~DeviceArena() {
        for (void* p : ptrs) cudaFree(p);
    }
    void* alloc_uninit(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 16);
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, sz), "cudaMalloc");
        ptrs.push_back(p);
        return p;
    }
    void* alloc(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 16);
        void* p = alloc_uninit(sz);
        cuda_check(cudaMemset(p, 0, sz), "cudaMemset");
        return p;
    }
    void* upload(const void* data, size_t bytes) {
        void* p = alloc(bytes);
        if (bytes > 0) cuda_check(cudaMemcpy(p, data, bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
        return p;
    }
};

struct CudaLinear {
    Dory2WeightFormat fmt = Dory2WeightFormat::Bf16;
    void* weight = nullptr;
    uint8_t* scale = nullptr;
    uint8_t* scale_swiz = nullptr;
    __nv_bfloat16* bias = nullptr;
    float scale2 = 1.0f;
    int rows = 0;
    int cols = 0;
};

struct CudaLayer {
    Dory2LayerType kind = Dory2LayerType::Mlp;
    __nv_bfloat16* norm_w = nullptr;

    CudaLinear q_proj;
    CudaLinear k_proj;
    CudaLinear v_proj;
    CudaLinear o_proj;

    CudaLinear z_proj;
    CudaLinear b_proj;
    CudaLinear a_proj;
    CudaLinear out_proj;
    __nv_bfloat16* conv1d_w = nullptr;
    float* A_log = nullptr;
    float* dt_bias = nullptr;
    __nv_bfloat16* gdp_norm_w = nullptr;

    CudaLinear up_proj;
    CudaLinear down_proj;

    bool has_cond = false;
    CudaLinear adapter_down;
    CudaLinear adapter_up;
    std::vector<__nv_bfloat16*> cond_scale;
    std::vector<__nv_bfloat16*> cond_shift;
    std::vector<__nv_bfloat16*> cond_gate;
    std::vector<__nv_bfloat16*> cond_adapter_gate;
};

struct CudaSlotCache {
    int num_loops = 4;
    int32_t* block_table = nullptr;
    std::vector<__nv_bfloat16*> conv_state;
    std::vector<float*> ssm_state;
};

struct CudaSnapshot {
    bool valid = false;
    std::vector<std::vector<uint8_t>> conv_bytes;
    std::vector<std::vector<uint8_t>> ssm_bytes;
};

size_t tensor_numel(const TensorMeta& meta) {
    size_t n = 1;
    for (int64_t d : meta.shape) n *= static_cast<size_t>(d);
    return n;
}

std::vector<float> read_tensor_f32(const SafetensorsFile& loader, const std::string& name) {
    if (!loader.has(name)) throw std::runtime_error("Missing Dory2 tensor: " + name);
    const TensorMeta& info = loader.info(name);
    size_t n = tensor_numel(info);
    std::vector<float> out(n);
    if (info.dtype == "F32") {
        loader.read_into(name, out.data(), n * sizeof(float));
    } else if (info.dtype == "BF16") {
        std::vector<uint16_t> tmp(n);
        loader.read_into(name, tmp.data(), n * sizeof(uint16_t));
        for (size_t i = 0; i < n; ++i) out[i] = dory2_bf16_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("Unsupported float tensor dtype " + info.dtype + " for " + name);
    }
    return out;
}

std::vector<uint16_t> read_tensor_bf16(const SafetensorsFile& loader, const std::string& name) {
    if (!loader.has(name)) throw std::runtime_error("Missing Dory2 tensor: " + name);
    const TensorMeta& info = loader.info(name);
    size_t n = tensor_numel(info);
    std::vector<uint16_t> out(n);
    if (info.dtype == "BF16") {
        loader.read_into(name, out.data(), n * sizeof(uint16_t));
    } else if (info.dtype == "F32") {
        std::vector<float> tmp(n);
        loader.read_into(name, tmp.data(), n * sizeof(float));
        for (size_t i = 0; i < n; ++i) out[i] = dory2_f32_to_bf16(tmp[i]);
    } else {
        throw std::runtime_error("Unsupported bf16 tensor dtype " + info.dtype + " for " + name);
    }
    return out;
}

std::vector<float> read_linear_weight_f32(
    const SafetensorsFile& loader, const Dory2Config& cfg,
    const std::string& weight_name, int rows, int cols) {
    Dory2WeightFormat fmt = cfg.weight_format_for(weight_name);
    if (fmt == Dory2WeightFormat::Bf16) return read_tensor_f32(loader, weight_name);
    const std::string stem = weight_name.substr(0, weight_name.size() - 7);
    std::vector<float> out(static_cast<size_t>(rows) * cols);
    if (fmt == Dory2WeightFormat::MxFp8) {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * cols);
        std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 32));
        loader.read_into(weight_name, w.data(), w.size());
        loader.read_into(stem + ".weight_scale", sc.data(), sc.size());
        dory2_dequant_mxfp8(w.data(), sc.data(), out.data(), rows, cols);
        return out;
    }
    std::vector<uint8_t> w(static_cast<size_t>(rows) * (cols / 2));
    std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 16));
    float sc2 = 1.0f;
    loader.read_into(weight_name, w.data(), w.size());
    loader.read_into(stem + ".weight_scale", sc.data(), sc.size());
    loader.read_into(stem + ".weight_scale_2", &sc2, sizeof(float));
    dory2_dequant_nvfp4(w.data(), sc.data(), sc2, out.data(), rows, cols);
    return out;
}

std::vector<float> cpu_linear_vec(
    const std::vector<float>& x, const std::vector<float>& w,
    const std::vector<float>* bias, int rows, int cols) {
    std::vector<float> y(static_cast<size_t>(rows), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* wr = w.data() + static_cast<size_t>(r) * cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += wr[c] * x[static_cast<size_t>(c)];
        if (bias) acc += (*bias)[static_cast<size_t>(r)];
        y[static_cast<size_t>(r)] = acc;
    }
    return y;
}

CudaLinear load_cuda_linear(
    DeviceArena& arena, const SafetensorsFile& loader, const Dory2Config& cfg,
    const std::string& prefix, int rows, int cols, bool with_bias = false,
    bool swizzle_tc = false, cudaStream_t stream = nullptr) {
    CudaLinear cl;
    cl.rows = rows;
    cl.cols = cols;
    const std::string wname = prefix + ".weight";
    cl.fmt = cfg.weight_format_for(wname);
    if (cl.fmt == Dory2WeightFormat::Bf16) {
        auto v = read_tensor_bf16(loader, wname);
        cl.weight = arena.upload(v.data(), v.size() * sizeof(uint16_t));
    } else if (cl.fmt == Dory2WeightFormat::MxFp8) {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * cols);
        std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 32));
        loader.read_into(wname, w.data(), w.size());
        loader.read_into(prefix + ".weight_scale", sc.data(), sc.size());
        cl.weight = arena.upload(w.data(), w.size());
        cl.scale = static_cast<uint8_t*>(arena.upload(sc.data(), sc.size()));
        if (swizzle_tc && (rows % 128) == 0 && (cols % 128) == 0) {
            cl.scale_swiz = static_cast<uint8_t*>(arena.alloc_uninit(sc.size()));
            dory2_cuda::swizzle_block_scales(cl.scale, cl.scale_swiz, rows, cols / 32, stream);
        }
    } else {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * (cols / 2));
        std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 16));
        float sc2 = 1.0f;
        loader.read_into(wname, w.data(), w.size());
        loader.read_into(prefix + ".weight_scale", sc.data(), sc.size());
        loader.read_into(prefix + ".weight_scale_2", &sc2, sizeof(float));
        cl.weight = arena.upload(w.data(), w.size());
        cl.scale = static_cast<uint8_t*>(arena.upload(sc.data(), sc.size()));
        cl.scale2 = sc2;
        if (swizzle_tc && (rows % 128) == 0 && (cols % 128) == 0) {
            cl.scale_swiz = static_cast<uint8_t*>(arena.alloc_uninit(sc.size()));
            dory2_cuda::swizzle_block_scales(cl.scale, cl.scale_swiz, rows, cols / 16, stream);
        }
    }
    if (with_bias) {
        auto b = read_tensor_bf16(loader, prefix + ".bias");
        cl.bias = static_cast<__nv_bfloat16*>(arena.upload(b.data(), b.size() * sizeof(uint16_t)));
    }
    return cl;
}

__nv_bfloat16* upload_bf16_vec(DeviceArena& arena, const std::vector<float>& v, float add_prior = 0.0f) {
    std::vector<uint16_t> bf(v.size());
    for (size_t i = 0; i < v.size(); ++i) bf[i] = dory2_f32_to_bf16(v[i] + add_prior);
    return static_cast<__nv_bfloat16*>(arena.upload(bf.data(), bf.size() * sizeof(uint16_t)));
}

}

struct Dory2Model::Impl {
    static constexpr int kMaxSelfSpecDraft = 7;
    static constexpr size_t kLtWorkspaceBytes = 32u * 1024u * 1024u;

    struct LtPlan {
        cublasLtMatrixLayout_t layoutA = nullptr;
        cublasLtMatrixLayout_t layoutB = nullptr;
        cublasLtMatrixLayout_t layoutD = nullptr;
        cublasLtMatmulAlgo_t algo{};
    };

    DeviceArena arena;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t cublas_lt = nullptr;
    cublasLtMatmulDesc_t fp4_lt_desc = nullptr;
    cublasLtMatmulDesc_t fp8_lt_desc = nullptr;
    bool has_blackwell_tc = false;
    void* lt_workspace = nullptr;
    uint8_t* act_fp4_buf = nullptr;
    uint8_t* act_fp4_sc_buf = nullptr;
    uint8_t* act_fp8_buf = nullptr;
    uint8_t* act_fp8_sc_buf = nullptr;
    std::map<std::tuple<int, int, int, int, int>, LtPlan> lt_plans;

    __nv_bfloat16* embed_w = nullptr;
    __nv_bfloat16* norm_f_w = nullptr;
    CudaLinear lm_head;

    __nv_bfloat16* seam_entry_norm_w = nullptr;
    CudaLinear state_update_proj;
    float* state_update_alpha = nullptr;
    std::vector<__nv_bfloat16*> seam_entry_scale;
    std::vector<__nv_bfloat16*> seam_entry_shift;
    std::vector<__nv_bfloat16*> seam_input_mix;
    std::vector<__nv_bfloat16*> seam_exit_gate;

    std::vector<CudaLayer> layers;
    bool kv_fp8 = false;
    std::vector<__nv_bfloat16*> k_pool;
    std::vector<__nv_bfloat16*> v_pool;
    std::vector<uint8_t*> k_pool_fp8;
    std::vector<uint8_t*> v_pool_fp8;
    std::vector<float*> k_scale_pool;
    std::vector<float*> v_scale_pool;
    std::vector<CudaSlotCache> slots;
    std::vector<CudaSnapshot> snapshots;
    size_t conv_state_bytes = 0;
    size_t ssm_state_bytes = 0;
    size_t kv_bytes_total = 0;
    std::string gpu_name;
    double vram_total_mib = 0.0;
    bool unified_memory = false;

    std::vector<__nv_bfloat16*> draft_backup_conv;
    std::vector<float*> draft_backup_ssm;
    std::vector<__nv_bfloat16*> verify_conv_ckpt;
    std::vector<float*> verify_ssm_ckpt;
    float* verify_logits_buf = nullptr;
    int32_t* verify_out_ids_buf = nullptr;
    int last_verify_T = 0;
    int last_verify_K = 0;

    int32_t* ids_buf = nullptr;
    int32_t* d_pos_buf = nullptr;
    int32_t* out_id_buf = nullptr;
    __nv_bfloat16* dequant_w_buf = nullptr;
    __nv_bfloat16* gemm_tmp_buf = nullptr;
    size_t dequant_w_elems = 0;
    __nv_bfloat16* h_buf = nullptr;
    __nv_bfloat16* input_h_buf = nullptr;
    __nv_bfloat16* state_buf = nullptr;
    __nv_bfloat16* loop_in_buf = nullptr;
    __nv_bfloat16* norm_buf = nullptr;
    __nv_bfloat16* adapter_buf = nullptr;
    __nv_bfloat16* branch_buf = nullptr;
    __nv_bfloat16* mlp_up_buf = nullptr;
    __nv_bfloat16* attn_q_buf = nullptr;
    __nv_bfloat16* attn_k_buf = nullptr;
    __nv_bfloat16* attn_v_buf = nullptr;
    static constexpr int kMaxAttnSplits = 64;
    static constexpr int kMaxSplitKT = 16;
    __nv_bfloat16* attn_o_buf = nullptr;
    float* attn_split_o_buf = nullptr;
    float* attn_split_ml_buf = nullptr;
    __nv_bfloat16* gdp_z_buf = nullptr;
    __nv_bfloat16* gdp_b_buf = nullptr;
    __nv_bfloat16* gdp_a_buf = nullptr;
    __nv_bfloat16* gdp_mixed_buf = nullptr;
    __nv_bfloat16* gdp_conv_buf = nullptr;
    __nv_bfloat16* gdp_core_buf = nullptr;
    __nv_bfloat16* gdp_norm_buf = nullptr;
    dory2_cuda::GdpWyScratch gdp_wy;
    float* logits_buf = nullptr;

    std::map<std::tuple<int, int, int>, cudaGraphExec_t> t1_graphs;

    ~Impl() {
        for (auto& kv : t1_graphs) {
            if (kv.second) cudaGraphExecDestroy(kv.second);
        }
        for (auto& kv : lt_plans) {
            if (kv.second.layoutA) cublasLtMatrixLayoutDestroy(kv.second.layoutA);
            if (kv.second.layoutB) cublasLtMatrixLayoutDestroy(kv.second.layoutB);
            if (kv.second.layoutD) cublasLtMatrixLayoutDestroy(kv.second.layoutD);
        }
        if (fp4_lt_desc) cublasLtMatmulDescDestroy(fp4_lt_desc);
        if (fp8_lt_desc) cublasLtMatmulDescDestroy(fp8_lt_desc);
        if (cublas_lt) cublasLtDestroy(cublas_lt);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    const LtPlan* ensure_lt_plan(bool is_fp4, int M_pad, int N, int K, int ldc,
                                 const void* a_dat, const uint8_t* a_scale,
                                 const void* b_dat, const uint8_t* b_scale) {
        auto key = std::make_tuple(is_fp4 ? 1 : 0, M_pad, N, K, ldc);
        auto it = lt_plans.find(key);
        if (it != lt_plans.end()) return &it->second;
        cublasLtMatmulDesc_t desc = is_fp4 ? fp4_lt_desc : fp8_lt_desc;
        cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale, sizeof(a_scale)), "lt A scale");
        cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale, sizeof(b_scale)), "lt B scale");
        cudaDataType_t ab_type = is_fp4 ? CUDA_R_4F_E2M1 : CUDA_R_8F_E4M3;
        LtPlan plan;
        cublas_check(cublasLtMatrixLayoutCreate(&plan.layoutA, ab_type, K, N, K), "lt layoutA");
        cublas_check(cublasLtMatrixLayoutCreate(&plan.layoutB, ab_type, K, M_pad, K), "lt layoutB");
        cublas_check(cublasLtMatrixLayoutCreate(&plan.layoutD, CUDA_R_16BF, N, M_pad, ldc), "lt layoutD");
        cublasLtMatmulPreference_t pref = nullptr;
        cublas_check(cublasLtMatmulPreferenceCreate(&pref), "lt pref");
        size_t ws = kLtWorkspaceBytes;
        cublas_check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)), "lt ws");
        cublasLtMatmulHeuristicResult_t heurs[8]{};
        int returned = 0;
        cublas_check(cublasLtMatmulAlgoGetHeuristic(cublas_lt, desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD, pref, 8, heurs, &returned), "lt heur");
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.layoutA);
            cublasLtMatrixLayoutDestroy(plan.layoutB);
            cublasLtMatrixLayoutDestroy(plan.layoutD);
            return nullptr;
        }
        int best_idx = 0;
        if (returned > 1 && static_cast<int64_t>(M_pad) * N * K >= 1000000000LL) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            cudaEventCreate(&ev0);
            cudaEventCreate(&ev1);
            float best_ms = 1e30f;
            const float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < returned; ++h) {
                if (heurs[h].state != CUBLAS_STATUS_SUCCESS) continue;
                cublasStatus_t st = cublasLtMatmul(cublas_lt, desc, &alpha, a_dat, plan.layoutA,
                                                   b_dat, plan.layoutB, &beta, gemm_tmp_buf, plan.layoutD, gemm_tmp_buf, plan.layoutD,
                                                   &heurs[h].algo, lt_workspace, kLtWorkspaceBytes, stream);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                cudaEventRecord(ev0, stream);
                st = cublasLtMatmul(cublas_lt, desc, &alpha, a_dat, plan.layoutA,
                                    b_dat, plan.layoutB, &beta, gemm_tmp_buf, plan.layoutD, gemm_tmp_buf, plan.layoutD,
                                    &heurs[h].algo, lt_workspace, kLtWorkspaceBytes, stream);
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                if (st != CUBLAS_STATUS_SUCCESS) continue;
                float ms = 1e30f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                if (ms < best_ms) {
                    best_ms = ms;
                    best_idx = h;
                }
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
        }
        plan.algo = heurs[best_idx].algo;
        return &lt_plans.emplace(key, plan).first->second;
    }

    void run_linear(const __nv_bfloat16* x, const CudaLinear& w, __nv_bfloat16* y_bf, float* y_f32,
                    int T, bool apply_relu2 = false, bool out_fp32 = false,
                    int out_stride = 0, int out_col_off = 0,
                    const __nv_bfloat16* gate = nullptr, bool add_residual = false,
                    bool* x_fp4_ready = nullptr, bool* x_fp8_ready = nullptr) {
        const bool can_lt = has_blackwell_tc && cublas_lt != nullptr && (T >= 16) && !out_fp32 &&
                            w.scale_swiz != nullptr &&
                            (w.fmt == Dory2WeightFormat::NvFp4 || w.fmt == Dory2WeightFormat::MxFp8);
        if (can_lt) {
            const bool is_fp4 = (w.fmt == Dory2WeightFormat::NvFp4);
            const int M_pad = ((T + 15) / 16) * 16;
            const int M_s_pad = ((M_pad + 127) / 128) * 128;
            if (is_fp4) {
                if (!x_fp4_ready || !(*x_fp4_ready)) {
                    dory2_cuda::quant_bf16_to_nvfp4_swiz(x, act_fp4_buf, act_fp4_sc_buf, T, M_pad, M_s_pad, w.cols, stream);
                    if (x_fp4_ready) *x_fp4_ready = true;
                }
            } else {
                if (!x_fp8_ready || !(*x_fp8_ready)) {
                    dory2_cuda::quant_bf16_to_mxfp8_swiz(x, act_fp8_buf, act_fp8_sc_buf, T, M_pad, M_s_pad, w.cols, stream);
                    if (x_fp8_ready) *x_fp8_ready = true;
                }
            }
            const bool direct_out = (w.bias == nullptr) && !apply_relu2 && (gate == nullptr) && (M_pad == T);
            const int ldc = direct_out ? ((out_stride > 0) ? out_stride : w.rows) : w.rows;
            __nv_bfloat16* dst = direct_out ? (y_bf + out_col_off) : gemm_tmp_buf;
            const uint8_t* b_sc = is_fp4 ? act_fp4_sc_buf : act_fp8_sc_buf;
            const void* b_dat = is_fp4 ? static_cast<const void*>(act_fp4_buf) : static_cast<const void*>(act_fp8_buf);
            const LtPlan* plan = ensure_lt_plan(is_fp4, M_pad, w.rows, w.cols, ldc, w.weight, w.scale_swiz, b_dat, b_sc);
            if (plan != nullptr) {
                cublasLtMatmulDesc_t desc = is_fp4 ? fp4_lt_desc : fp8_lt_desc;
                cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w.scale_swiz, sizeof(w.scale_swiz)), "lt A sc");
                cublas_check(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sc, sizeof(b_sc)), "lt B sc");
                const float alpha = is_fp4 ? w.scale2 : 1.0f;
                const float beta = (direct_out && add_residual) ? 1.0f : 0.0f;
                cublas_check(cublasLtMatmul(cublas_lt, desc, &alpha, w.weight, plan->layoutA,
                                            b_dat, plan->layoutB, &beta, dst, plan->layoutD, dst, plan->layoutD,
                                            &plan->algo, lt_workspace, kLtWorkspaceBytes, stream), "cublasLtMatmul");
                if (!direct_out) {
                    dory2_cuda::linear_epilogue_bf16(gemm_tmp_buf, w.bias, gate, y_bf, y_f32,
                                                     T, w.rows, out_stride, out_col_off,
                                                     apply_relu2, out_fp32, add_residual, stream);
                }
                return;
            }
        }
        const size_t w_elems = static_cast<size_t>(w.rows) * w.cols;
        const bool can_cublas = (T >= 16) && !out_fp32 && cublas != nullptr &&
                                (w.fmt == Dory2WeightFormat::Bf16 || w_elems <= dequant_w_elems);
        if (can_cublas) {
            const __nv_bfloat16* w_bf = nullptr;
            if (w.fmt == Dory2WeightFormat::Bf16) {
                w_bf = static_cast<const __nv_bfloat16*>(w.weight);
            } else if (w.fmt == Dory2WeightFormat::MxFp8) {
                dory2_cuda::dequant_mxfp8_to_bf16(static_cast<const uint8_t*>(w.weight), w.scale,
                                                  dequant_w_buf, w.rows, w.cols, stream);
                w_bf = dequant_w_buf;
            } else {
                dory2_cuda::dequant_nvfp4_to_bf16(static_cast<const uint8_t*>(w.weight), w.scale, w.scale2,
                                                  dequant_w_buf, w.rows, w.cols, stream);
                w_bf = dequant_w_buf;
            }
            const bool direct_out = (w.bias == nullptr) && !apply_relu2 && (gate == nullptr);
            const int ldc = direct_out ? ((out_stride > 0) ? out_stride : w.rows) : w.rows;
            __nv_bfloat16* gemm_out = direct_out ? (y_bf + out_col_off) : gemm_tmp_buf;
            const float alpha = 1.0f;
            const float beta = (direct_out && add_residual) ? 1.0f : 0.0f;
            cublas_check(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                w.rows, T, w.cols,
                &alpha,
                w_bf, CUDA_R_16BF, w.cols,
                x, CUDA_R_16BF, w.cols,
                &beta,
                gemm_out, CUDA_R_16BF, ldc,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmEx");
            if (!direct_out) {
                dory2_cuda::linear_epilogue_bf16(gemm_tmp_buf, w.bias, gate, y_bf, y_f32,
                                                 T, w.rows, out_stride, out_col_off,
                                                 apply_relu2, out_fp32, add_residual, stream);
            }
            return;
        }
        if (w.fmt == Dory2WeightFormat::Bf16) {
            dory2_cuda::bf16_linear(x, static_cast<const __nv_bfloat16*>(w.weight), w.bias, gate, y_bf, y_f32,
                                    T, w.rows, w.cols, out_stride, out_col_off, apply_relu2, out_fp32, add_residual, stream);
        } else if (w.fmt == Dory2WeightFormat::MxFp8) {
            dory2_cuda::mxfp8_linear(x, static_cast<const uint8_t*>(w.weight), w.scale, w.bias, gate, y_bf, y_f32,
                                     T, w.rows, w.cols, out_stride, out_col_off, apply_relu2, out_fp32, add_residual, stream);
        } else {
            dory2_cuda::nvfp4_linear(x, static_cast<const uint8_t*>(w.weight), w.scale, w.scale2, w.bias, gate, y_bf, y_f32,
                                     T, w.rows, w.cols, out_stride, out_col_off, apply_relu2, out_fp32, add_residual, stream);
        }
    }

    void run_layer(const Dory2Config& cfg, int layer_idx, int loop_idx, int cond_row,
                   __nv_bfloat16* x_buf, int T, int start_pos, const int32_t* d_pos,
                   int slot_id, bool save_ckpt) {
        const CudaLayer& ly = layers[static_cast<size_t>(layer_idx)];
        const int H = cfg.hidden_size;
        if (ly.has_cond && cond_row >= 0) {
            dory2_cuda::rmsnorm_film_bf16(x_buf, ly.norm_w, ly.cond_scale[static_cast<size_t>(cond_row)],
                                          ly.cond_shift[static_cast<size_t>(cond_row)], norm_buf, T, H, cfg.rms_norm_eps, stream);
            if (cfg.loop_adapter_rank > 0) {
                run_linear(norm_buf, ly.adapter_down, adapter_buf, nullptr, T, false, false,
                           0, 0, ly.cond_adapter_gate[static_cast<size_t>(cond_row)], false);
                run_linear(adapter_buf, ly.adapter_up, norm_buf, nullptr, T, false, false,
                           0, 0, nullptr, true);
            }
        } else {
            dory2_cuda::rmsnorm_bf16(x_buf, ly.norm_w, norm_buf, T, H, cfg.rms_norm_eps, stream);
        }

        const __nv_bfloat16* res_gate = (ly.has_cond && cond_row >= 0) ? ly.cond_gate[static_cast<size_t>(cond_row)] : nullptr;

        if (ly.kind == Dory2LayerType::Mlp) {
            run_linear(norm_buf, ly.up_proj, mlp_up_buf, nullptr, T, true, false);
            run_linear(mlp_up_buf, ly.down_proj, x_buf, nullptr, T, false, false, 0, 0, res_gate, true);
        } else if (ly.kind == Dory2LayerType::FullAttention) {
            bool x_fp4 = false, x_fp8 = false;
            run_linear(norm_buf, ly.q_proj, attn_q_buf, nullptr, T, false, false, 0, 0, nullptr, false, &x_fp4, &x_fp8);
            run_linear(norm_buf, ly.k_proj, attn_k_buf, nullptr, T, false, false, 0, 0, nullptr, false, &x_fp4, &x_fp8);
            run_linear(norm_buf, ly.v_proj, attn_v_buf, nullptr, T, false, false, 0, 0, nullptr, false, &x_fp4, &x_fp8);
            const int cidx = cfg.attn_cache_index(layer_idx, loop_idx);
            const int32_t* bt = slots[static_cast<size_t>(slot_id)].block_table;
            if (kv_fp8) {
                uint8_t* kc = k_pool_fp8[static_cast<size_t>(cidx)];
                uint8_t* vc = v_pool_fp8[static_cast<size_t>(cidx)];
                float* ks = k_scale_pool[static_cast<size_t>(cidx)];
                float* vs = v_scale_pool[static_cast<size_t>(cidx)];
                dory2_cuda::kv_cache_write_fp8(attn_k_buf, attn_v_buf, kc, vc, ks, vs, bt, d_pos, T,
                                               cfg.num_key_value_heads, cfg.head_dim, start_pos, stream);
                dory2_cuda::gqa_attn_fp8(attn_q_buf, kc, vc, ks, vs, attn_o_buf, bt, d_pos,
                                         attn_split_o_buf, attn_split_ml_buf, Impl::kMaxAttnSplits,
                                         T, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                         start_pos, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), stream);
            } else {
                __nv_bfloat16* kc = k_pool[static_cast<size_t>(cidx)];
                __nv_bfloat16* vc = v_pool[static_cast<size_t>(cidx)];
                dory2_cuda::kv_cache_write(attn_k_buf, attn_v_buf, kc, vc, bt, d_pos, T,
                                           cfg.num_key_value_heads, cfg.head_dim, start_pos, stream);
                dory2_cuda::gqa_attn(attn_q_buf, kc, vc, attn_o_buf, bt, d_pos,
                                     attn_split_o_buf, attn_split_ml_buf, Impl::kMaxAttnSplits,
                                     T, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                     start_pos, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), stream);
            }
            run_linear(attn_o_buf, ly.o_proj, x_buf, nullptr, T, false, false, 0, 0, res_gate, true);
        } else {
            const int m = cfg.linear_num_householder;
            const int v_dim = m * cfg.value_dim();
            const int k_dim = m * cfg.key_dim();
            const int c_dim = cfg.conv_dim();
            bool x_fp4 = false, x_fp8 = false;
            run_linear(norm_buf, ly.z_proj, gdp_z_buf, nullptr, T, false, false, 0, 0, nullptr, false, &x_fp4, &x_fp8);
            run_linear(norm_buf, ly.v_proj, gdp_mixed_buf, nullptr, T, false, false, c_dim, 0, nullptr, false, &x_fp4, &x_fp8);
            run_linear(norm_buf, ly.k_proj, gdp_mixed_buf, nullptr, T, false, false, c_dim, v_dim, nullptr, false, &x_fp4, &x_fp8);
            run_linear(norm_buf, ly.q_proj, gdp_mixed_buf, nullptr, T, false, false, c_dim, v_dim + k_dim, nullptr, false, &x_fp4, &x_fp8);
            run_linear(norm_buf, ly.b_proj, gdp_b_buf, nullptr, T, false, false, 0, 0, nullptr, false, &x_fp4, &x_fp8);
            run_linear(norm_buf, ly.a_proj, gdp_a_buf, nullptr, T, false, false, 0, 0, nullptr, false, &x_fp4, &x_fp8);
            const int cidx = cfg.linear_cache_index(layer_idx, loop_idx);
            __nv_bfloat16* c_ckpt = (save_ckpt && T > 1) ? verify_conv_ckpt[static_cast<size_t>(cidx)] : nullptr;
            float* s_ckpt = (save_ckpt && T > 1) ? verify_ssm_ckpt[static_cast<size_t>(cidx)] : nullptr;
            dory2_cuda::gdp_conv1d_silu(gdp_mixed_buf, ly.conv1d_w,
                                        slots[static_cast<size_t>(slot_id)].conv_state[static_cast<size_t>(cidx)],
                                        gdp_conv_buf, c_ckpt, T, c_dim, cfg.linear_conv_kernel_dim, stream);
            dory2_cuda::gdp_recurrence(gdp_conv_buf, gdp_b_buf, gdp_a_buf, ly.A_log, ly.dt_bias,
                                       slots[static_cast<size_t>(slot_id)].ssm_state[static_cast<size_t>(cidx)],
                                       gdp_core_buf, s_ckpt, T, m, cfg.linear_num_key_heads, cfg.linear_num_value_heads,
                                       cfg.linear_key_head_dim, cfg.linear_value_head_dim, stream, &gdp_wy);
            dory2_cuda::gdp_gated_group_rmsnorm(gdp_core_buf, gdp_z_buf, ly.gdp_norm_w, gdp_norm_buf,
                                                T, cfg.value_dim(), cfg.gated_norm_group_size(), cfg.rms_norm_eps, stream);
            run_linear(gdp_norm_buf, ly.out_proj, x_buf, nullptr, T, false, false, 0, 0, res_gate, true);
        }
    }

    void encode_forward_pass(const Dory2Config& cfg, const int32_t* d_ids, int T, int start_pos,
                             const int32_t* d_pos, int slot_id, int K_loops,
                             bool compute_logits, bool compute_argmax, bool all_rows, bool save_ckpt,
                             float* logits_dst, int32_t* argmax_dst) {
        const int H = cfg.hidden_size;
        dory2_cuda::embed_rows(d_ids, embed_w, h_buf, T, H, stream);
        for (int i = 0; i < cfg.n_input_layers; ++i) {
            run_layer(cfg, i, 0, -1, h_buf, T, start_pos, d_pos, slot_id, save_ckpt);
        }
        dory2_cuda::copy2_bf16(h_buf, input_h_buf, state_buf, T, H, stream);

        const int K = std::clamp(K_loops, 1, cfg.n_recurrent_loops);
        for (int loop = 0; loop < K; ++loop) {
            const int row = dory2_loop_table_row(K, loop);
            if (loop == 0) {
                dory2_cuda::add_copy_bf16(state_buf, input_h_buf, loop_in_buf, h_buf, T, H, stream);
            } else {
                dory2_cuda::add_bf16(state_buf, input_h_buf, loop_in_buf, T, H, stream);
                dory2_cuda::seam_entry_bf16(loop_in_buf, input_h_buf, seam_entry_norm_w,
                                            seam_entry_scale[static_cast<size_t>(row)],
                                            seam_entry_shift[static_cast<size_t>(row)],
                                            seam_input_mix[static_cast<size_t>(row)],
                                            h_buf, T, H, cfg.rms_norm_eps, stream);
            }
            for (int i = cfg.n_input_layers; i < cfg.n_input_layers + cfg.n_recurrent_layers; ++i) {
                run_layer(cfg, i, loop, row, h_buf, T, start_pos, d_pos, slot_id, save_ckpt);
            }
            run_linear(loop_in_buf, state_update_proj, branch_buf, nullptr, T);
            dory2_cuda::state_update_exit_bf16(state_buf, h_buf, branch_buf, state_update_alpha,
                                               seam_exit_gate[static_cast<size_t>(row)], T, H, stream);
        }

        const int out_row = dory2_loop_table_row(K, K);
        for (int i = cfg.n_input_layers + cfg.n_recurrent_layers; i < cfg.num_hidden_layers; ++i) {
            run_layer(cfg, i, 0, out_row, state_buf, T, start_pos, d_pos, slot_id, save_ckpt);
        }
        if (compute_logits || compute_argmax) {
            const int n_out = all_rows ? T : 1;
            const __nv_bfloat16* st_in = all_rows ? state_buf : (state_buf + static_cast<size_t>(T - 1) * H);
            dory2_cuda::rmsnorm_bf16(st_in, norm_f_w, norm_buf, n_out, H, cfg.rms_norm_eps, stream);
            run_linear(norm_buf, lm_head, nullptr, logits_dst, n_out, false, true);
            if (compute_argmax) dory2_cuda::argmax_f32(logits_dst, argmax_dst, n_out, cfg.vocab_size, stream);
        }
    }

    void run_t1_graphed(const Dory2Config& cfg, int32_t token, int pos, int slot_id, int K_loops,
                        bool compute_logits, bool compute_argmax) {
        const int mode = (compute_argmax ? 1 : 0) | (compute_logits ? 2 : 0);
        auto key = std::make_tuple(slot_id, K_loops, mode);
        cuda_check(cudaMemcpyAsync(ids_buf, &token, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "id H2D");
        cuda_check(cudaMemcpyAsync(d_pos_buf, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream), "pos H2D");
        auto it = t1_graphs.find(key);
        if (it == t1_graphs.end()) {
            cudaGraph_t graph = nullptr;
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "graph begin");
            encode_forward_pass(cfg, ids_buf, 1, 0, d_pos_buf, slot_id, K_loops,
                                compute_logits, compute_argmax, false, false, logits_buf, out_id_buf);
            cuda_check(cudaStreamEndCapture(stream, &graph), "graph end");
            cudaGraphExec_t exec = nullptr;
            cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph instantiate");
            cudaGraphDestroy(graph);
            t1_graphs[key] = exec;
            it = t1_graphs.find(key);
        }
        cuda_check(cudaGraphLaunch(it->second, stream), "graph launch");
        cuda_check(cudaStreamSynchronize(stream), "graph sync");
    }

    void run_forward_chunk(const Dory2Config& cfg, const int32_t* h_tokens, int T, int start_pos,
                           int slot_id, bool compute_logits, bool compute_argmax) {
        const int K = std::clamp(slots[static_cast<size_t>(slot_id)].num_loops, 1, cfg.n_recurrent_loops);
        if (T == 1) {
            run_t1_graphed(cfg, h_tokens[0], start_pos, slot_id, K, compute_logits, compute_argmax);
            return;
        }
        cuda_check(cudaMemcpyAsync(ids_buf, h_tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "ids H2D");
        encode_forward_pass(cfg, ids_buf, T, start_pos, nullptr, slot_id, K,
                            compute_logits, compute_argmax, false, false, logits_buf, out_id_buf);
        cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    }
};

Dory2Model::Dory2Model() : impl(std::make_unique<Impl>()) {}
Dory2Model::~Dory2Model() = default;

void Dory2Model::set_slot_num_loops(int slot_id, int num_loops) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    impl->slots[static_cast<size_t>(slot_id)].num_loops = std::clamp(num_loops, 1, cfg.n_recurrent_loops);
}

void Dory2Model::load(const std::string& model_path, int max_seq, int chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    cfg = Dory2Config::load_from_dir(model_path);
    if (kv_mode_override == 0) cfg.kv_cache_mode = Dory2KvCacheMode::PerLoop;
    else if (kv_mode_override == 1) cfg.kv_cache_mode = Dory2KvCacheMode::LastLoop;
    max_seq_len = std::min(max_seq, cfg.max_position_embeddings);
    max_chunk = std::max(1, chunk);
    max_slots = std::max(1, n_slots);
    max_batch_tokens = max_chunk;
    max_blocks_per_seq = (max_seq_len + 63) / 64;
    num_kv_blocks = max_slots * max_blocks_per_seq;
    num_snapshots = 32;

    cuda_check(cudaStreamCreate(&impl->stream), "cudaStreamCreate");
    cublas_check(cublasCreate(&impl->cublas), "cublasCreate");
    cublas_check(cublasSetStream(impl->cublas, impl->stream), "cublasSetStream");
    {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            impl->gpu_name = prop.name;
            impl->vram_total_mib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
            impl->unified_memory = (prop.integrated != 0);
        }
    }
    int dev = 0, cc_major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    const char* no_w4a4 = std::getenv("WARPGRID_NO_NVFP4_W4A4");
    impl->has_blackwell_tc = (cc_major >= 10) && !(no_w4a4 && std::strcmp(no_w4a4, "1") == 0);
    if (impl->has_blackwell_tc) {
        cublas_check(cublasLtCreate(&impl->cublas_lt), "cublasLtCreate");
        cublasOperation_t transA = CUBLAS_OP_T;
        cublasOperation_t transB = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t sm4 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulMatrixScale_t sm8 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublas_check(cublasLtMatmulDescCreate(&impl->fp4_lt_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "fp4 desc");
        cublas_check(cublasLtMatmulDescSetAttribute(impl->fp4_lt_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)), "fp4 tA");
        cublas_check(cublasLtMatmulDescSetAttribute(impl->fp4_lt_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)), "fp4 tB");
        cublas_check(cublasLtMatmulDescSetAttribute(impl->fp4_lt_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm4, sizeof(sm4)), "fp4 smA");
        cublas_check(cublasLtMatmulDescSetAttribute(impl->fp4_lt_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm4, sizeof(sm4)), "fp4 smB");
        cublas_check(cublasLtMatmulDescCreate(&impl->fp8_lt_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "fp8 desc");
        cublas_check(cublasLtMatmulDescSetAttribute(impl->fp8_lt_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)), "fp8 tA");
        cublas_check(cublasLtMatmulDescSetAttribute(impl->fp8_lt_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)), "fp8 tB");
        cublas_check(cublasLtMatmulDescSetAttribute(impl->fp8_lt_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm8, sizeof(sm8)), "fp8 smA");
        cublas_check(cublasLtMatmulDescSetAttribute(impl->fp8_lt_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm8, sizeof(sm8)), "fp8 smB");
        impl->lt_workspace = impl->arena.alloc_uninit(Impl::kLtWorkspaceBytes);
    }

    SafetensorsFile loader;
    loader.open_dir(model_path);

    const int H = cfg.hidden_size;
    const int C = cfg.loop_conditioning_hidden_size;
    const int R = cfg.loop_adapter_rank;
    const int total_rows = dory2_total_loop_table_rows(cfg.n_recurrent_loops);

    auto emb = read_tensor_bf16(loader, "model.embed_tokens.weight");
    impl->embed_w = static_cast<__nv_bfloat16*>(impl->arena.upload(emb.data(), emb.size() * sizeof(uint16_t)));
    auto nf = read_tensor_bf16(loader, "model.norm_f.weight");
    impl->norm_f_w = static_cast<__nv_bfloat16*>(impl->arena.upload(nf.data(), nf.size() * sizeof(uint16_t)));
    impl->lm_head = load_cuda_linear(impl->arena, loader, cfg, "lm_head", cfg.vocab_size, H, false);

    auto mlp0_w = read_linear_weight_f32(loader, cfg, "model.loop_conditioner.mlp.0.weight", C, 2 * C);
    auto mlp0_b = read_tensor_f32(loader, "model.loop_conditioner.mlp.0.bias");
    auto mlp2_w = read_linear_weight_f32(loader, cfg, "model.loop_conditioner.mlp.2.weight", C, C);
    auto mlp2_b = read_tensor_f32(loader, "model.loop_conditioner.mlp.2.bias");

    std::vector<std::vector<float>> cond_vecs(static_cast<size_t>(total_rows));
    std::vector<int> cond_steps(static_cast<size_t>(total_rows), 0);
    for (int k = 1; k <= cfg.n_recurrent_loops; ++k) {
        const float budget = static_cast<float>(std::min(k, cfg.loop_conditioning_max_loops)) /
                             static_cast<float>(cfg.loop_conditioning_max_loops);
        for (int t = 0; t <= k; ++t) {
            const float progress = (t < k) ? (static_cast<float>(t + 1) / static_cast<float>(k)) : 1.0f;
            std::vector<float> e_p, e_b;
            dory2_sinusoidal_embedding(progress, C, e_p);
            dory2_sinusoidal_embedding(budget, C, e_b);
            std::vector<float> inp(static_cast<size_t>(2 * C));
            for (int j = 0; j < C; ++j) {
                inp[static_cast<size_t>(j)] = dory2_bf16_to_f32(dory2_f32_to_bf16(e_p[static_cast<size_t>(j)]));
                inp[static_cast<size_t>(C + j)] = dory2_bf16_to_f32(dory2_f32_to_bf16(e_b[static_cast<size_t>(j)]));
            }
            auto h0 = cpu_linear_vec(inp, mlp0_w, &mlp0_b, C, 2 * C);
            for (float& v : h0) {
                float bv = dory2_bf16_to_f32(dory2_f32_to_bf16(v));
                v = dory2_bf16_to_f32(dory2_f32_to_bf16(bv / (1.0f + std::exp(-bv))));
            }
            const int row = dory2_loop_table_row(k, t);
            auto cvec = cpu_linear_vec(h0, mlp2_w, &mlp2_b, C, C);
            for (float& v : cvec) v = dory2_bf16_to_f32(dory2_f32_to_bf16(v));
            cond_vecs[static_cast<size_t>(row)] = std::move(cvec);
            cond_steps[static_cast<size_t>(row)] = t;
        }
    }

    auto enw = read_tensor_bf16(loader, "model.loop_seam.entry_norm.weight");
    impl->seam_entry_norm_w = static_cast<__nv_bfloat16*>(impl->arena.upload(enw.data(), enw.size() * sizeof(uint16_t)));
    impl->state_update_proj = load_cuda_linear(impl->arena, loader, cfg, "model.state_update.proj", H, H, true);
    auto alpha_raw = read_tensor_f32(loader, "model.state_update.base_alpha_raw");
    std::vector<float> alpha(alpha_raw.size());
    for (size_t i = 0; i < alpha_raw.size(); ++i) {
        float x = alpha_raw[i];
        alpha[i] = (x <= 20.0f) ? std::log1p(std::exp(x)) : x;
    }
    impl->state_update_alpha = static_cast<float*>(impl->arena.upload(alpha.data(), alpha.size() * sizeof(float)));

    auto eg_w = read_linear_weight_f32(loader, cfg, "model.loop_seam.entry_gamma.weight", H, C);
    auto eg_b = read_tensor_f32(loader, "model.loop_seam.entry_gamma.bias");
    auto eb_w = read_linear_weight_f32(loader, cfg, "model.loop_seam.entry_beta.weight", H, C);
    auto eb_b = read_tensor_f32(loader, "model.loop_seam.entry_beta.bias");
    auto xg_w = read_linear_weight_f32(loader, cfg, "model.loop_seam.exit_gate.weight", H, C);
    auto xg_b = read_tensor_f32(loader, "model.loop_seam.exit_gate.bias");
    std::vector<float> im_w, im_b;
    if (cfg.loop_input_mixing) {
        im_w = read_linear_weight_f32(loader, cfg, "model.loop_seam.input_mix.weight", H, C);
        im_b = read_tensor_f32(loader, "model.loop_seam.input_mix.bias");
    }
    impl->seam_entry_scale.resize(static_cast<size_t>(total_rows));
    impl->seam_entry_shift.resize(static_cast<size_t>(total_rows));
    impl->seam_input_mix.resize(static_cast<size_t>(total_rows));
    impl->seam_exit_gate.resize(static_cast<size_t>(total_rows));
    std::vector<float> zeros_h(static_cast<size_t>(H), 0.0f);
    for (int row = 0; row < total_rows; ++row) {
        const auto& cv = cond_vecs[static_cast<size_t>(row)];
        impl->seam_entry_scale[static_cast<size_t>(row)] = upload_bf16_vec(impl->arena, cpu_linear_vec(cv, eg_w, &eg_b, H, C), 1.0f);
        impl->seam_entry_shift[static_cast<size_t>(row)] = upload_bf16_vec(impl->arena, cpu_linear_vec(cv, eb_w, &eb_b, H, C), 0.0f);
        impl->seam_input_mix[static_cast<size_t>(row)] = cfg.loop_input_mixing
            ? upload_bf16_vec(impl->arena, cpu_linear_vec(cv, im_w, &im_b, H, C), 0.0f)
            : upload_bf16_vec(impl->arena, zeros_h, 0.0f);
        const float prior = (cond_steps[static_cast<size_t>(row)] == 0) ? 1.0f : 0.0f;
        impl->seam_exit_gate[static_cast<size_t>(row)] = upload_bf16_vec(impl->arena, cpu_linear_vec(cv, xg_w, &xg_b, H, C), prior);
    }

    impl->layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        CudaLayer& ly = impl->layers[static_cast<size_t>(i)];
        ly.kind = cfg.layer_types[static_cast<size_t>(i)];
        const std::string p = "model.layers." + std::to_string(i);
        auto nw = read_tensor_bf16(loader, p + ".norm.weight");
        ly.norm_w = static_cast<__nv_bfloat16*>(impl->arena.upload(nw.data(), nw.size() * sizeof(uint16_t)));

        if (ly.kind == Dory2LayerType::Mlp) {
            ly.up_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.up_proj", cfg.intermediate_size, H, false, impl->has_blackwell_tc, impl->stream);
            ly.down_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.down_proj", H, cfg.intermediate_size, false, impl->has_blackwell_tc, impl->stream);
        } else if (ly.kind == Dory2LayerType::FullAttention) {
            const int q_dim = cfg.num_attention_heads * cfg.head_dim;
            const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            ly.q_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.q_proj", q_dim, H, false, impl->has_blackwell_tc, impl->stream);
            ly.k_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.k_proj", kv_dim, H, false, impl->has_blackwell_tc, impl->stream);
            ly.v_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.v_proj", kv_dim, H, false, impl->has_blackwell_tc, impl->stream);
            ly.o_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.o_proj", H, q_dim, false, impl->has_blackwell_tc, impl->stream);
        } else {
            const int m = cfg.linear_num_householder;
            ly.z_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.z_proj", cfg.value_dim(), H, false, impl->has_blackwell_tc, impl->stream);
            ly.v_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.v_proj", m * cfg.value_dim(), H, false, impl->has_blackwell_tc, impl->stream);
            ly.k_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.k_proj", m * cfg.key_dim(), H, false, impl->has_blackwell_tc, impl->stream);
            ly.q_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.q_proj", cfg.key_dim(), H, false, impl->has_blackwell_tc, impl->stream);
            ly.b_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.b_proj", m * cfg.linear_num_value_heads, H, false, impl->has_blackwell_tc, impl->stream);
            ly.a_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.a_proj", cfg.linear_num_value_heads, H, false, impl->has_blackwell_tc, impl->stream);
            ly.out_proj = load_cuda_linear(impl->arena, loader, cfg, p + ".mixer.out_proj", H, cfg.value_dim(), false, impl->has_blackwell_tc, impl->stream);
            auto cw = read_tensor_bf16(loader, p + ".mixer.conv1d.weight");
            ly.conv1d_w = static_cast<__nv_bfloat16*>(impl->arena.upload(cw.data(), cw.size() * sizeof(uint16_t)));
            auto alog = read_tensor_f32(loader, p + ".mixer.A_log");
            ly.A_log = static_cast<float*>(impl->arena.upload(alog.data(), alog.size() * sizeof(float)));
            auto dtb = read_tensor_f32(loader, p + ".mixer.dt_bias");
            ly.dt_bias = static_cast<float*>(impl->arena.upload(dtb.data(), dtb.size() * sizeof(float)));
            auto gnw = read_tensor_bf16(loader, p + ".mixer.norm.weight");
            ly.gdp_norm_w = static_cast<__nv_bfloat16*>(impl->arena.upload(gnw.data(), gnw.size() * sizeof(uint16_t)));
        }

        if (cfg.is_conditioned_layer(i)) {
            ly.has_cond = true;
            const std::string lc = p + ".loop_conditioning";
            auto gw = read_linear_weight_f32(loader, cfg, lc + ".gamma_head.weight", H, C);
            auto gb = read_tensor_f32(loader, lc + ".gamma_head.bias");
            auto bw = read_linear_weight_f32(loader, cfg, lc + ".beta_head.weight", H, C);
            auto bb = read_tensor_f32(loader, lc + ".beta_head.bias");
            auto tw = read_linear_weight_f32(loader, cfg, lc + ".gate_head.weight", H, C);
            auto tb = read_tensor_f32(loader, lc + ".gate_head.bias");
            std::vector<float> agw, agb;
            if (R > 0) {
                ly.adapter_down = load_cuda_linear(impl->arena, loader, cfg, lc + ".down_proj", R, H, false, impl->has_blackwell_tc, impl->stream);
                ly.adapter_up = load_cuda_linear(impl->arena, loader, cfg, lc + ".up_proj", H, R, false, impl->has_blackwell_tc, impl->stream);
                agw = read_linear_weight_f32(loader, cfg, lc + ".adapter_gate.weight", R, C);
                agb = read_tensor_f32(loader, lc + ".adapter_gate.bias");
            }
            ly.cond_scale.resize(static_cast<size_t>(total_rows));
            ly.cond_shift.resize(static_cast<size_t>(total_rows));
            ly.cond_gate.resize(static_cast<size_t>(total_rows));
            ly.cond_adapter_gate.resize(static_cast<size_t>(total_rows));
            for (int row = 0; row < total_rows; ++row) {
                const auto& cv = cond_vecs[static_cast<size_t>(row)];
                ly.cond_scale[static_cast<size_t>(row)] = upload_bf16_vec(impl->arena, cpu_linear_vec(cv, gw, &gb, H, C), 1.0f);
                ly.cond_shift[static_cast<size_t>(row)] = upload_bf16_vec(impl->arena, cpu_linear_vec(cv, bw, &bb, H, C), 0.0f);
                ly.cond_gate[static_cast<size_t>(row)] = upload_bf16_vec(impl->arena, cpu_linear_vec(cv, tw, &tb, H, C), 1.0f);
                if (R > 0) ly.cond_adapter_gate[static_cast<size_t>(row)] = upload_bf16_vec(impl->arena, cpu_linear_vec(cv, agw, &agb, R, C), 0.0f);
            }
        }
    }

    impl->kv_fp8 = kv_fp8;
    const int n_attn_c = cfg.num_full_attn_caches();
    const int n_lin_c = cfg.num_linear_attn_caches();
    impl->conv_state_bytes = static_cast<size_t>(cfg.conv_dim()) * (cfg.linear_conv_kernel_dim - 1) * sizeof(__nv_bfloat16);
    impl->ssm_state_bytes = static_cast<size_t>(cfg.linear_num_value_heads) * cfg.linear_value_head_dim * cfg.linear_key_head_dim * sizeof(float);

    if (kv_fp8) {
        const size_t pool_kv_bytes = static_cast<size_t>(num_kv_blocks) * 64u * cfg.num_key_value_heads * cfg.head_dim * sizeof(uint8_t);
        const size_t pool_scale_bytes = static_cast<size_t>(num_kv_blocks) * 64u * cfg.num_key_value_heads * sizeof(float);
        impl->kv_bytes_total = static_cast<size_t>(n_attn_c) * 2u * (pool_kv_bytes + pool_scale_bytes);
        impl->k_pool_fp8.resize(static_cast<size_t>(n_attn_c));
        impl->v_pool_fp8.resize(static_cast<size_t>(n_attn_c));
        impl->k_scale_pool.resize(static_cast<size_t>(n_attn_c));
        impl->v_scale_pool.resize(static_cast<size_t>(n_attn_c));
        for (int c = 0; c < n_attn_c; ++c) {
            impl->k_pool_fp8[static_cast<size_t>(c)] = static_cast<uint8_t*>(impl->arena.alloc_uninit(pool_kv_bytes));
            impl->v_pool_fp8[static_cast<size_t>(c)] = static_cast<uint8_t*>(impl->arena.alloc_uninit(pool_kv_bytes));
            impl->k_scale_pool[static_cast<size_t>(c)] = static_cast<float*>(impl->arena.alloc_uninit(pool_scale_bytes));
            impl->v_scale_pool[static_cast<size_t>(c)] = static_cast<float*>(impl->arena.alloc_uninit(pool_scale_bytes));
        }
    } else {
        const size_t pool_kv_bytes = static_cast<size_t>(num_kv_blocks) * 64u * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16);
        impl->kv_bytes_total = static_cast<size_t>(n_attn_c) * 2u * pool_kv_bytes;
        impl->k_pool.resize(static_cast<size_t>(n_attn_c));
        impl->v_pool.resize(static_cast<size_t>(n_attn_c));
        for (int c = 0; c < n_attn_c; ++c) {
            impl->k_pool[static_cast<size_t>(c)] = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(pool_kv_bytes));
            impl->v_pool[static_cast<size_t>(c)] = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(pool_kv_bytes));
        }
    }

    impl->slots.resize(static_cast<size_t>(max_slots));
    std::vector<int32_t> bt_init(static_cast<size_t>(max_blocks_per_seq));
    for (int s = 0; s < max_slots; ++s) {
        CudaSlotCache& sc = impl->slots[static_cast<size_t>(s)];
        sc.num_loops = default_num_loops();
        for (int b = 0; b < max_blocks_per_seq; ++b) bt_init[static_cast<size_t>(b)] = s * max_blocks_per_seq + b;
        sc.block_table = static_cast<int32_t*>(impl->arena.upload(bt_init.data(), bt_init.size() * sizeof(int32_t)));
        sc.conv_state.resize(static_cast<size_t>(n_lin_c));
        sc.ssm_state.resize(static_cast<size_t>(n_lin_c));
        for (int c = 0; c < n_lin_c; ++c) {
            sc.conv_state[static_cast<size_t>(c)] = static_cast<__nv_bfloat16*>(impl->arena.alloc(impl->conv_state_bytes));
            sc.ssm_state[static_cast<size_t>(c)] = static_cast<float*>(impl->arena.alloc(impl->ssm_state_bytes));
        }
    }

    if (self_spec) {
        impl->draft_backup_conv.resize(static_cast<size_t>(n_lin_c), nullptr);
        impl->draft_backup_ssm.resize(static_cast<size_t>(n_lin_c), nullptr);
        impl->verify_conv_ckpt.resize(static_cast<size_t>(n_lin_c), nullptr);
        impl->verify_ssm_ckpt.resize(static_cast<size_t>(n_lin_c), nullptr);
        for (int c = 0; c < n_lin_c; ++c) {
            impl->draft_backup_conv[static_cast<size_t>(c)] = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(impl->conv_state_bytes));
            impl->draft_backup_ssm[static_cast<size_t>(c)] = static_cast<float*>(impl->arena.alloc_uninit(impl->ssm_state_bytes));
            impl->verify_conv_ckpt[static_cast<size_t>(c)] = static_cast<__nv_bfloat16*>(
                impl->arena.alloc_uninit(static_cast<size_t>(Impl::kMaxSelfSpecDraft) * impl->conv_state_bytes));
            impl->verify_ssm_ckpt[static_cast<size_t>(c)] = static_cast<float*>(
                impl->arena.alloc_uninit(static_cast<size_t>(Impl::kMaxSelfSpecDraft) * impl->ssm_state_bytes));
        }
        impl->verify_logits_buf = static_cast<float*>(
            impl->arena.alloc_uninit(static_cast<size_t>(Impl::kMaxSelfSpecDraft + 1) * cfg.vocab_size * sizeof(float)));
        impl->verify_out_ids_buf = static_cast<int32_t*>(
            impl->arena.alloc(static_cast<size_t>(Impl::kMaxSelfSpecDraft + 1) * sizeof(int32_t)));
    }

    const size_t Tmax = static_cast<size_t>(max_chunk);
    const size_t Tmax_pad = ((Tmax + 15u) / 16u) * 16u;
    const size_t Tmax_s_pad = ((Tmax_pad + 127u) / 128u) * 128u;
    const size_t max_out_dim = static_cast<size_t>(std::max({cfg.intermediate_size, cfg.conv_dim(), H}));
    const size_t max_k_dim = static_cast<size_t>(std::max({cfg.intermediate_size, cfg.value_dim(), cfg.num_attention_heads * cfg.head_dim, H}));
    impl->dequant_w_elems = static_cast<size_t>(std::max(cfg.intermediate_size, cfg.linear_num_householder * cfg.value_dim())) * H;
    impl->dequant_w_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(impl->dequant_w_elems * sizeof(__nv_bfloat16)));
    impl->gemm_tmp_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(Tmax_pad * max_out_dim * sizeof(__nv_bfloat16)));
    if (impl->has_blackwell_tc) {
        impl->act_fp4_buf = static_cast<uint8_t*>(impl->arena.alloc_uninit(Tmax_pad * (max_k_dim / 2u)));
        impl->act_fp4_sc_buf = static_cast<uint8_t*>(impl->arena.alloc_uninit(Tmax_s_pad * (max_k_dim / 16u)));
        impl->act_fp8_buf = static_cast<uint8_t*>(impl->arena.alloc_uninit(Tmax_pad * max_k_dim));
        impl->act_fp8_sc_buf = static_cast<uint8_t*>(impl->arena.alloc_uninit(Tmax_s_pad * (max_k_dim / 32u)));
    }

    impl->ids_buf = static_cast<int32_t*>(impl->arena.alloc(Tmax * sizeof(int32_t)));
    impl->d_pos_buf = static_cast<int32_t*>(impl->arena.alloc(sizeof(int32_t)));
    impl->out_id_buf = static_cast<int32_t*>(impl->arena.alloc(sizeof(int32_t)));
    impl->h_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(__nv_bfloat16)));
    impl->input_h_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(__nv_bfloat16)));
    impl->state_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(__nv_bfloat16)));
    impl->loop_in_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(__nv_bfloat16)));
    impl->norm_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(__nv_bfloat16)));
    impl->adapter_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * std::max(1, R) * sizeof(__nv_bfloat16)));
    impl->branch_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(__nv_bfloat16)));
    impl->mlp_up_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.intermediate_size * sizeof(__nv_bfloat16)));
    impl->attn_q_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.num_attention_heads * cfg.head_dim * sizeof(__nv_bfloat16)));
    impl->attn_k_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16)));
    impl->attn_v_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.num_key_value_heads * cfg.head_dim * sizeof(__nv_bfloat16)));
    impl->attn_o_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.num_attention_heads * cfg.head_dim * sizeof(__nv_bfloat16)));
    impl->attn_split_o_buf = static_cast<float*>(impl->arena.alloc_uninit(
        static_cast<size_t>(Impl::kMaxSplitKT) * cfg.num_attention_heads * Impl::kMaxAttnSplits * cfg.head_dim * sizeof(float)));
    impl->attn_split_ml_buf = static_cast<float*>(impl->arena.alloc_uninit(
        static_cast<size_t>(Impl::kMaxSplitKT) * cfg.num_attention_heads * Impl::kMaxAttnSplits * 2u * sizeof(float)));
    impl->gdp_z_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.value_dim() * sizeof(__nv_bfloat16)));
    impl->gdp_b_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.linear_num_householder * cfg.linear_num_value_heads * sizeof(__nv_bfloat16)));
    impl->gdp_a_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.linear_num_value_heads * sizeof(__nv_bfloat16)));
    impl->gdp_mixed_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.conv_dim() * sizeof(__nv_bfloat16)));
    impl->gdp_conv_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.conv_dim() * sizeof(__nv_bfloat16)));
    impl->gdp_core_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.value_dim() * sizeof(__nv_bfloat16)));
    impl->gdp_norm_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc(Tmax * cfg.value_dim() * sizeof(__nv_bfloat16)));
    if (max_chunk >= 32 && cfg.linear_num_householder == 3 &&
        cfg.linear_key_head_dim == 64 && cfg.linear_value_head_dim == 32) {
        const int mc = (max_chunk + 15) / 16;
        const size_t hv = static_cast<size_t>(cfg.linear_num_value_heads);
        const size_t hk = static_cast<size_t>(cfg.linear_num_key_heads);
        impl->gdp_wy.max_chunks = mc;
        impl->gdp_wy.u_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(static_cast<size_t>(mc) * hv * 48u * 32u * sizeof(__nv_bfloat16)));
        impl->gdp_wy.w_buf = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(static_cast<size_t>(mc) * hv * 48u * 64u * sizeof(__nv_bfloat16)));
        impl->gdp_wy.s_hist = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(static_cast<size_t>(mc) * hv * 32u * 64u * sizeof(__nv_bfloat16)));
        impl->gdp_wy.k_norm = static_cast<__nv_bfloat16*>(impl->arena.alloc_uninit(static_cast<size_t>(mc) * hk * 48u * 64u * sizeof(__nv_bfloat16)));
        impl->gdp_wy.g_buf = static_cast<float*>(impl->arena.alloc_uninit(static_cast<size_t>(mc) * hv * 16u * sizeof(float)));
    }
    impl->logits_buf = static_cast<float*>(impl->arena.alloc(static_cast<size_t>(cfg.vocab_size) * sizeof(float)));

    model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid] Loaded Dory2.0-4B (CUDA) in %.2fs: layers=%d (%d+%d+%d) loops=%d kv_mode=%s kv_dtype=%s caches=(attn:%d,gdp:%d) slots=%d max_seq=%d quant=%s self_spec=%s\n",
            model_load_s, cfg.num_hidden_layers, cfg.n_input_layers, cfg.n_recurrent_layers, cfg.n_output_layers,
            default_num_loops(),
            cfg.kv_cache_mode == Dory2KvCacheMode::PerLoop ? "per_loop" : "last_loop",
            kv_fp8 ? "fp8" : "bf16",
            cfg.num_full_attn_caches(), cfg.num_linear_attn_caches(),
            max_slots, max_seq_len,
            cfg.has_per_tensor_quantization ? "nvfp4+mxfp8" : "bf16",
            self_spec ? "on" : "off");
}

void Dory2Model::fill_runtime_profile(RuntimeProfile& p) const {
    if (!impl) return;
    cfg.fill_runtime_profile(
        p, impl->kv_bytes_total, model_load_s,
        impl->gpu_name, impl->vram_total_mib, impl->unified_memory,
        num_snapshots, impl->kv_fp8);
}

void Dory2Model::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    CudaSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    for (auto* p : sc.conv_state) cuda_check(cudaMemsetAsync(p, 0, impl->conv_state_bytes, impl->stream), "reset conv");
    for (auto* p : sc.ssm_state) cuda_check(cudaMemsetAsync(p, 0, impl->ssm_state_bytes, impl->stream), "reset ssm");
    cuda_check(cudaStreamSynchronize(impl->stream), "reset sync");
}

void Dory2Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size()) || !blocks || num_blocks <= 0) return;
    int n = std::min(num_blocks, max_blocks_per_seq);
    cuda_check(cudaMemcpyAsync(impl->slots[static_cast<size_t>(slot_id)].block_table, blocks,
                               static_cast<size_t>(n) * sizeof(int32_t), cudaMemcpyHostToDevice, impl->stream), "bt H2D");
}

void Dory2Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size()) || snap_id < 0) return;
    if (snap_id >= static_cast<int>(impl->snapshots.size())) impl->snapshots.resize(static_cast<size_t>(snap_id + 1));
    const CudaSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    CudaSnapshot& dst = impl->snapshots[static_cast<size_t>(snap_id)];
    dst.conv_bytes.resize(sc.conv_state.size());
    dst.ssm_bytes.resize(sc.ssm_state.size());
    cuda_check(cudaStreamSynchronize(impl->stream), "save snap sync");
    for (size_t i = 0; i < sc.conv_state.size(); ++i) {
        dst.conv_bytes[i].resize(impl->conv_state_bytes);
        cuda_check(cudaMemcpy(dst.conv_bytes[i].data(), sc.conv_state[i], impl->conv_state_bytes, cudaMemcpyDeviceToHost), "save conv");
    }
    for (size_t i = 0; i < sc.ssm_state.size(); ++i) {
        dst.ssm_bytes[i].resize(impl->ssm_state_bytes);
        cuda_check(cudaMemcpy(dst.ssm_bytes[i].data(), sc.ssm_state[i], impl->ssm_state_bytes, cudaMemcpyDeviceToHost), "save ssm");
    }
    dst.valid = true;
}

void Dory2Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    if (snap_id < 0 || snap_id >= static_cast<int>(impl->snapshots.size())) return;
    const CudaSnapshot& src = impl->snapshots[static_cast<size_t>(snap_id)];
    if (!src.valid) return;
    CudaSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    for (size_t i = 0; i < sc.conv_state.size() && i < src.conv_bytes.size(); ++i) {
        cuda_check(cudaMemcpyAsync(sc.conv_state[i], src.conv_bytes[i].data(), src.conv_bytes[i].size(), cudaMemcpyHostToDevice, impl->stream), "restore conv");
    }
    for (size_t i = 0; i < sc.ssm_state.size() && i < src.ssm_bytes.size(); ++i) {
        cuda_check(cudaMemcpyAsync(sc.ssm_state[i], src.ssm_bytes[i].data(), src.ssm_bytes[i].size(), cudaMemcpyHostToDevice, impl->stream), "restore ssm");
    }
    cuda_check(cudaStreamSynchronize(impl->stream), "restore snap sync");
}

void Dory2Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (!self_spec || slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    if (accepted_len <= 0 || accepted_len >= impl->last_verify_T) return;
    const int ck_idx = accepted_len - 1;
    CudaSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    const int K = std::clamp(impl->last_verify_K, 1, cfg.n_recurrent_loops);
    const size_t c_elems = impl->conv_state_bytes / sizeof(__nv_bfloat16);
    const size_t s_elems = impl->ssm_state_bytes / sizeof(float);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
        const int loops = (i >= cfg.n_input_layers && i < cfg.n_input_layers + cfg.n_recurrent_layers) ? K : 1;
        for (int lp = 0; lp < loops; ++lp) {
            const int cidx = cfg.linear_cache_index(i, lp);
            cuda_check(cudaMemcpyAsync(sc.conv_state[static_cast<size_t>(cidx)],
                                       impl->verify_conv_ckpt[static_cast<size_t>(cidx)] + static_cast<size_t>(ck_idx) * c_elems,
                                       impl->conv_state_bytes, cudaMemcpyDeviceToDevice, impl->stream), "rollback conv");
            cuda_check(cudaMemcpyAsync(sc.ssm_state[static_cast<size_t>(cidx)],
                                       impl->verify_ssm_ckpt[static_cast<size_t>(cidx)] + static_cast<size_t>(ck_idx) * s_elems,
                                       impl->ssm_state_bytes, cudaMemcpyDeviceToDevice, impl->stream), "rollback ssm");
        }
    }
    cuda_check(cudaStreamSynchronize(impl->stream), "rollback sync");
}

int Dory2Model::draft_tokens_adaptive(
    int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* h_out_drafts, int slot_id) {
    if (!self_spec || !h_out_drafts || max_draft <= 0) return 0;
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return 0;
    CudaSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    if (sc.num_loops <= 1) return 0;
    const int k = std::min(max_draft, Impl::kMaxSelfSpecDraft);
    if (anchor_pos + k >= max_seq_len) return 0;

    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
        const int cidx = cfg.linear_cache_index(i, 0);
        cuda_check(cudaMemcpyAsync(impl->draft_backup_conv[static_cast<size_t>(cidx)], sc.conv_state[static_cast<size_t>(cidx)],
                                   impl->conv_state_bytes, cudaMemcpyDeviceToDevice, impl->stream), "draft save conv");
        cuda_check(cudaMemcpyAsync(impl->draft_backup_ssm[static_cast<size_t>(cidx)], sc.ssm_state[static_cast<size_t>(cidx)],
                                   impl->ssm_state_bytes, cudaMemcpyDeviceToDevice, impl->stream), "draft save ssm");
    }

    int32_t cur = anchor_tok;
    for (int j = 0; j < k; ++j) {
        impl->run_t1_graphed(cfg, cur, anchor_pos + j, slot_id, 1, false, true);
        cuda_check(cudaMemcpy(&cur, impl->out_id_buf, sizeof(int32_t), cudaMemcpyDeviceToHost), "draft D2H");
        h_out_drafts[j] = cur;
    }

    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
        const int cidx = cfg.linear_cache_index(i, 0);
        cuda_check(cudaMemcpyAsync(sc.conv_state[static_cast<size_t>(cidx)], impl->draft_backup_conv[static_cast<size_t>(cidx)],
                                   impl->conv_state_bytes, cudaMemcpyDeviceToDevice, impl->stream), "draft restore conv");
        cuda_check(cudaMemcpyAsync(sc.ssm_state[static_cast<size_t>(cidx)], impl->draft_backup_ssm[static_cast<size_t>(cidx)],
                                   impl->ssm_state_bytes, cudaMemcpyDeviceToDevice, impl->stream), "draft restore ssm");
    }
    cuda_check(cudaStreamSynchronize(impl->stream), "draft restore sync");
    return k;
}

void Dory2Model::forward_verify_greedy(
    const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (T <= 0 || !h_tokens || !h_out_tokens) return;
    if (T == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, start_pos, slot_id);
        impl->last_verify_T = 1;
        impl->last_verify_K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
        return;
    }
    const int K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
    impl->last_verify_T = T;
    impl->last_verify_K = K;
    cuda_check(cudaMemcpyAsync(impl->ids_buf, h_tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, impl->stream), "vids H2D");
    impl->encode_forward_pass(cfg, impl->ids_buf, T, start_pos, nullptr, slot_id, K,
                              false, true, true, true, impl->verify_logits_buf, impl->verify_out_ids_buf);
    cuda_check(cudaMemcpyAsync(h_out_tokens, impl->verify_out_ids_buf, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyDeviceToHost, impl->stream), "vout D2H");
    cuda_check(cudaStreamSynchronize(impl->stream), "verify sync");
}

SpecVerifyResult Dory2Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temperature, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker, int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_q,
    float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    (void)draft_q;
    SpecVerifyResult res{};
    if (T <= 0 || !h_tokens) return res;
    const int K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
    impl->last_verify_T = T;
    impl->last_verify_K = K;
    const int V = cfg.vocab_size;
    std::vector<float> all_logits(static_cast<size_t>(T) * V);
    cuda_check(cudaMemcpyAsync(impl->ids_buf, h_tokens, static_cast<size_t>(T) * sizeof(int32_t), cudaMemcpyHostToDevice, impl->stream), "svids H2D");
    impl->encode_forward_pass(cfg, impl->ids_buf, T, start_pos, nullptr, slot_id, K,
                              true, false, true, true, impl->verify_logits_buf, impl->verify_out_ids_buf);
    cuda_check(cudaMemcpyAsync(all_logits.data(), impl->verify_logits_buf, all_logits.size() * sizeof(float), cudaMemcpyDeviceToHost, impl->stream), "svlog D2H");
    cuda_check(cudaStreamSynchronize(impl->stream), "sverify sync");

    std::vector<float> row(static_cast<size_t>(V));
    ThinkingBudgetTracker local_think;
    const bool use_think = (think_tracker != nullptr);
    if (use_think) local_think = *think_tracker;
    int acc = 0;
    for (int i = 0; i < T - 1; ++i) {
        std::memcpy(row.data(), all_logits.data() + static_cast<size_t>(i) * V, static_cast<size_t>(V) * sizeof(float));
        int32_t bias_tok = -1;
        float bias = 0.0f;
        if (use_think) {
            bias_tok = local_think.end_message_id;
            bias = local_think.end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> penalties;
        if (dry_tracker && dry_tracker->enabled()) {
            dry_tracker->compute_penalties(h_tokens + 1, i, penalties);
        }
        const int32_t sampled = (temperature > 0.0f || bias_tok >= 0 || !penalties.empty())
            ? sample_token(row.data(), V, temperature, top_p, rng, 0.0f, bias_tok, bias, top_k, min_p,
                           penalties.empty() ? nullptr : &penalties)
            : argmax_token(row.data(), V);
        if (sampled == h_tokens[i + 1]) {
            acc++;
            if (use_think) local_think.on_token(sampled);
        } else {
            res.accepted = acc;
            res.next_token = sampled;
            return res;
        }
    }
    std::memcpy(row.data(), all_logits.data() + static_cast<size_t>(T - 1) * V, static_cast<size_t>(V) * sizeof(float));
    int32_t bias_tok = -1;
    float bias = 0.0f;
    if (use_think) {
        bias_tok = local_think.end_message_id;
        bias = local_think.end_message_bias();
    }
    std::vector<std::pair<int32_t, float>> penalties;
    if (dry_tracker && dry_tracker->enabled()) {
        dry_tracker->compute_penalties(h_tokens + 1, T - 1, penalties);
    }
    res.accepted = acc;
    res.next_token = (temperature > 0.0f || bias_tok >= 0 || !penalties.empty())
        ? sample_token(row.data(), V, temperature, top_p, rng, 0.0f, bias_tok, bias, top_k, min_p,
                       penalties.empty() ? nullptr : &penalties)
        : argmax_token(row.data(), V);
    return res;
}

int32_t Dory2Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (T <= 0) return 0;
    int pos = start_pos;
    int off = 0;
    while (off < T) {
        const int n = std::min(max_chunk, T - off);
        impl->run_forward_chunk(cfg, h_tokens + off, n, pos, slot_id, false, off + n == T);
        off += n;
        pos += n;
    }
    int32_t out_id = 0;
    cuda_check(cudaMemcpy(&out_id, impl->out_id_buf, sizeof(int32_t), cudaMemcpyDeviceToHost), "argmax D2H");
    return out_id;
}

void Dory2Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    h_logits.resize(static_cast<size_t>(cfg.vocab_size));
    if (T <= 0) {
        std::fill(h_logits.begin(), h_logits.end(), 0.0f);
        return;
    }
    int pos = start_pos;
    int off = 0;
    while (off < T) {
        const int n = std::min(max_chunk, T - off);
        impl->run_forward_chunk(cfg, h_tokens + off, n, pos, slot_id, off + n == T, false);
        off += n;
        pos += n;
    }
    cuda_check(cudaMemcpy(h_logits.data(), impl->logits_buf, static_cast<size_t>(cfg.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost), "logits D2H");
}

void Dory2Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    for (int b = 0; b < B; ++b) {
        h_out_tokens[b] = forward_and_greedy(h_tokens + b, 1, h_positions[b], h_slots[b]);
    }
}

void Dory2Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    h_logits_flat.resize(static_cast<size_t>(B) * cfg.vocab_size);
    std::vector<float> row;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], row, h_slots[b]);
        std::memcpy(h_logits_flat.data() + static_cast<size_t>(b) * cfg.vocab_size,
                    row.data(), static_cast<size_t>(cfg.vocab_size) * sizeof(float));
    }
}

void Dory2Model::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    std::vector<float> logits;
    for (int b = 0; b < B; ++b) {
        forward_logits(h_tokens + b, 1, h_positions[b], logits, h_slots[b]);
        int32_t bias_tok = -1;
        float bias = 0.0f;
        if (think_trackers && think_trackers[b]) {
            bias_tok = think_trackers[b]->end_message_id;
            bias = think_trackers[b]->end_message_bias();
        }
        std::vector<std::pair<int32_t, float>> penalties;
        if (dry_trackers && dry_trackers[b] && dry_trackers[b]->enabled()) {
            dry_trackers[b]->compute_penalties(nullptr, 0, penalties);
        }
        const float temp = temps ? temps[b] : 0.0f;
        const float tp = top_ps ? top_ps[b] : 1.0f;
        const int tk = top_ks ? top_ks[b] : 0;
        const float mp = min_ps ? min_ps[b] : 0.0f;
        h_out_tokens[b] = ((temp > 0.0f || bias_tok >= 0 || !penalties.empty()) && rngs && rngs[b])
            ? sample_token(logits.data(), cfg.vocab_size, temp, tp, *rngs[b], 0.0f, bias_tok, bias, tk, mp,
                           penalties.empty() ? nullptr : &penalties)
            : argmax_token(logits.data(), static_cast<int>(logits.size()));
    }
}

}
