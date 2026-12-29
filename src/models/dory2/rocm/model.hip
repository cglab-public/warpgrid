#include "models/dory2/rocm/model.hpp"
#include "models/dory2/rocm/kernels.hpp"
#include "models/dory2/reference.hpp"
#include "safetensors.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ink {

namespace {

inline void hip_check(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(err));
    }
}

inline void hipblas_check(hipblasStatus_t st, const char* what) {
    if (st != HIPBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": hipblas error " + std::to_string(static_cast<int>(st)));
    }
}

struct HipArena {
    std::vector<void*> ptrs;
    ~HipArena() {
        for (void* p : ptrs) (void)hipFree(p);
    }
    void* alloc_uninit(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 16);
        void* p = nullptr;
        hip_check(hipMalloc(&p, sz), "hipMalloc");
        ptrs.push_back(p);
        return p;
    }
    void* alloc(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 16);
        void* p = alloc_uninit(sz);
        hip_check(hipMemset(p, 0, sz), "hipMemset");
        return p;
    }
    void* upload(const void* data, size_t bytes) {
        void* p = alloc(bytes);
        if (bytes > 0) hip_check(hipMemcpy(p, data, bytes, hipMemcpyHostToDevice), "hipMemcpy H2D");
        return p;
    }
};

struct HipLinear {
    Dory2WeightFormat fmt = Dory2WeightFormat::Bf16;
    void* weight = nullptr;
    uint8_t* scale = nullptr;
    hip_bfloat16* bias = nullptr;
    float scale2 = 1.0f;
    int rows = 0;
    int cols = 0;
};

struct HipLayer {
    Dory2LayerType kind = Dory2LayerType::Mlp;
    hip_bfloat16* norm_w = nullptr;

    HipLinear q_proj;
    HipLinear k_proj;
    HipLinear v_proj;
    HipLinear o_proj;

    HipLinear z_proj;
    HipLinear b_proj;
    HipLinear a_proj;
    HipLinear out_proj;
    hip_bfloat16* conv1d_w = nullptr;
    float* A_log = nullptr;
    float* dt_bias = nullptr;
    hip_bfloat16* gdp_norm_w = nullptr;

    HipLinear up_proj;
    HipLinear down_proj;

    bool has_cond = false;
    HipLinear adapter_down;
    HipLinear adapter_up;
    std::vector<hip_bfloat16*> cond_scale;
    std::vector<hip_bfloat16*> cond_shift;
    std::vector<hip_bfloat16*> cond_gate;
    std::vector<hip_bfloat16*> cond_adapter_gate;
};

struct HipSlotCache {
    int num_loops = 4;
    int32_t* block_table = nullptr;
    std::vector<hip_bfloat16*> conv_state;
    std::vector<float*> ssm_state;
};

struct HipSnapshot {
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

HipLinear load_hip_linear(
    HipArena& arena, const SafetensorsFile& loader, const Dory2Config& cfg,
    const std::string& prefix, int rows, int cols, bool with_bias = false) {
    HipLinear hl;
    hl.rows = rows;
    hl.cols = cols;
    const std::string wname = prefix + ".weight";
    hl.fmt = cfg.weight_format_for(wname);
    if (hl.fmt == Dory2WeightFormat::Bf16) {
        auto v = read_tensor_bf16(loader, wname);
        hl.weight = arena.upload(v.data(), v.size() * sizeof(uint16_t));
    } else if (hl.fmt == Dory2WeightFormat::MxFp8) {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * cols);
        std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 32));
        loader.read_into(wname, w.data(), w.size());
        loader.read_into(prefix + ".weight_scale", sc.data(), sc.size());
        hl.weight = arena.upload(w.data(), w.size());
        hl.scale = static_cast<uint8_t*>(arena.upload(sc.data(), sc.size()));
    } else {
        std::vector<uint8_t> w(static_cast<size_t>(rows) * (cols / 2));
        std::vector<uint8_t> sc(static_cast<size_t>(rows) * (cols / 16));
        float sc2 = 1.0f;
        loader.read_into(wname, w.data(), w.size());
        loader.read_into(prefix + ".weight_scale", sc.data(), sc.size());
        loader.read_into(prefix + ".weight_scale_2", &sc2, sizeof(float));
        hl.weight = arena.upload(w.data(), w.size());
        hl.scale = static_cast<uint8_t*>(arena.upload(sc.data(), sc.size()));
        hl.scale2 = sc2;
    }
    if (with_bias) {
        auto b = read_tensor_bf16(loader, prefix + ".bias");
        hl.bias = static_cast<hip_bfloat16*>(arena.upload(b.data(), b.size() * sizeof(uint16_t)));
    }
    return hl;
}

hip_bfloat16* upload_bf16_vec(HipArena& arena, const std::vector<float>& v, float add_prior = 0.0f) {
    std::vector<uint16_t> bf(v.size());
    for (size_t i = 0; i < v.size(); ++i) bf[i] = dory2_f32_to_bf16(v[i] + add_prior);
    return static_cast<hip_bfloat16*>(arena.upload(bf.data(), bf.size() * sizeof(uint16_t)));
}

}

struct Dory2Model::Impl {
    static constexpr int kMaxSelfSpecDraft = 7;

    HipArena arena;
    hipStream_t stream = nullptr;
    hipblasHandle_t hipblas = nullptr;

    hip_bfloat16* embed_w = nullptr;
    hip_bfloat16* norm_f_w = nullptr;
    HipLinear lm_head;

    hip_bfloat16* seam_entry_norm_w = nullptr;
    HipLinear state_update_proj;
    float* state_update_alpha = nullptr;
    std::vector<hip_bfloat16*> seam_entry_scale;
    std::vector<hip_bfloat16*> seam_entry_shift;
    std::vector<hip_bfloat16*> seam_input_mix;
    std::vector<hip_bfloat16*> seam_exit_gate;

    std::vector<HipLayer> layers;
    bool kv_fp8 = false;
    std::vector<hip_bfloat16*> k_pool;
    std::vector<hip_bfloat16*> v_pool;
    std::vector<uint8_t*> k_pool_fp8;
    std::vector<uint8_t*> v_pool_fp8;
    std::vector<float*> k_scale_pool;
    std::vector<float*> v_scale_pool;
    std::vector<HipSlotCache> slots;
    std::vector<HipSnapshot> snapshots;
    size_t conv_state_bytes = 0;
    size_t ssm_state_bytes = 0;
    size_t kv_bytes_total = 0;
    std::string gpu_name;
    double vram_total_mib = 0.0;
    bool unified_memory = false;

    std::vector<hip_bfloat16*> draft_backup_conv;
    std::vector<float*> draft_backup_ssm;
    std::vector<hip_bfloat16*> verify_conv_ckpt;
    std::vector<float*> verify_ssm_ckpt;
    float* verify_logits_buf = nullptr;
    int32_t* verify_out_ids_buf = nullptr;
    int last_verify_T = 0;
    int last_verify_K = 0;

    int32_t* ids_buf = nullptr;
    int32_t* d_pos_buf = nullptr;
    int32_t* out_id_buf = nullptr;
    hip_bfloat16* dequant_w_buf = nullptr;
    hip_bfloat16* gemm_tmp_buf = nullptr;
    size_t dequant_w_elems = 0;
    hip_bfloat16* h_buf = nullptr;
    hip_bfloat16* input_h_buf = nullptr;
    hip_bfloat16* state_buf = nullptr;
    hip_bfloat16* loop_in_buf = nullptr;
    hip_bfloat16* norm_buf = nullptr;
    hip_bfloat16* adapter_buf = nullptr;
    hip_bfloat16* branch_buf = nullptr;
    hip_bfloat16* mlp_up_buf = nullptr;
    hip_bfloat16* attn_q_buf = nullptr;
    hip_bfloat16* attn_k_buf = nullptr;
    hip_bfloat16* attn_v_buf = nullptr;
    static constexpr int kMaxAttnSplits = 64;
    static constexpr int kMaxSplitKT = 16;
    hip_bfloat16* attn_o_buf = nullptr;
    float* attn_split_o_buf = nullptr;
    float* attn_split_ml_buf = nullptr;
    hip_bfloat16* gdp_z_buf = nullptr;
    hip_bfloat16* gdp_b_buf = nullptr;
    hip_bfloat16* gdp_a_buf = nullptr;
    hip_bfloat16* gdp_mixed_buf = nullptr;
    hip_bfloat16* gdp_conv_buf = nullptr;
    hip_bfloat16* gdp_core_buf = nullptr;
    dory2_rocm::GdpWyScratch gdp_wy{};
    hip_bfloat16* gdp_norm_buf = nullptr;
    float* logits_buf = nullptr;

    std::map<std::tuple<int, int, int>, hipGraphExec_t> t1_graphs;
    std::map<std::tuple<int, int, int, int>, hipGraphExec_t> verify_graphs;

    ~Impl() {
        for (auto& kv : t1_graphs) {
            if (kv.second) (void)hipGraphExecDestroy(kv.second);
        }
        for (auto& kv : verify_graphs) {
            if (kv.second) (void)hipGraphExecDestroy(kv.second);
        }
        if (hipblas) (void)hipblasDestroy(hipblas);
        if (stream) (void)hipStreamDestroy(stream);
    }

    void run_linear(const hip_bfloat16* x, const HipLinear& w, hip_bfloat16* y_bf, float* y_f32,
                    int T, bool apply_relu2 = false, bool out_fp32 = false,
                    int out_stride = 0, int out_col_off = 0,
                    const hip_bfloat16* gate = nullptr, bool add_residual = false) {
        const size_t w_elems = static_cast<size_t>(w.rows) * w.cols;
        const bool can_hipblas = (T >= 16) && !out_fp32 && hipblas != nullptr &&
                                 (w.fmt == Dory2WeightFormat::Bf16 || w_elems <= dequant_w_elems);
        if (can_hipblas) {
            const hip_bfloat16* w_bf = nullptr;
            if (w.fmt == Dory2WeightFormat::Bf16) {
                w_bf = static_cast<const hip_bfloat16*>(w.weight);
            } else if (w.fmt == Dory2WeightFormat::MxFp8) {
                dory2_rocm::dequant_mxfp8_to_bf16(static_cast<const uint8_t*>(w.weight), w.scale,
                                                  dequant_w_buf, w.rows, w.cols, stream);
                w_bf = dequant_w_buf;
            } else {
                dory2_rocm::dequant_nvfp4_to_bf16(static_cast<const uint8_t*>(w.weight), w.scale, w.scale2,
                                                  dequant_w_buf, w.rows, w.cols, stream);
                w_bf = dequant_w_buf;
            }
            const bool need_epilogue = (w.bias != nullptr) || apply_relu2 || (gate != nullptr) ||
                                       add_residual || (out_stride > 0 && out_stride != w.rows) || (out_col_off != 0);
            hip_bfloat16* gemm_out = need_epilogue ? gemm_tmp_buf : y_bf;
            const float alpha = 1.0f;
            const float beta = 0.0f;
            hipblas_check(hipblasGemmEx(
                hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                w.rows, T, w.cols,
                &alpha,
                w_bf, HIP_R_16BF, w.cols,
                x, HIP_R_16BF, w.cols,
                &beta,
                gemm_out, HIP_R_16BF, w.rows,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT), "hipblasGemmEx");
            if (need_epilogue) {
                dory2_rocm::linear_epilogue_bf16(gemm_tmp_buf, w.bias, gate, y_bf, y_f32,
                                                 T, w.rows, out_stride, out_col_off,
                                                 apply_relu2, out_fp32, add_residual, stream);
            }
            return;
        }
        if (w.fmt == Dory2WeightFormat::Bf16) {
            dory2_rocm::bf16_linear(x, static_cast<const hip_bfloat16*>(w.weight), w.bias, gate, y_bf, y_f32,
                                    T, w.rows, w.cols, out_stride, out_col_off, apply_relu2, out_fp32, add_residual, stream);
        } else if (w.fmt == Dory2WeightFormat::MxFp8) {
            dory2_rocm::mxfp8_linear(x, static_cast<const uint8_t*>(w.weight), w.scale, w.bias, gate, y_bf, y_f32,
                                     T, w.rows, w.cols, out_stride, out_col_off, apply_relu2, out_fp32, add_residual, stream);
        } else {
            dory2_rocm::nvfp4_linear(x, static_cast<const uint8_t*>(w.weight), w.scale, w.scale2, w.bias, gate, y_bf, y_f32,
                                     T, w.rows, w.cols, out_stride, out_col_off, apply_relu2, out_fp32, add_residual, stream);
        }
    }

    void run_layer(const Dory2Config& cfg, int layer_idx, int loop_idx, int cond_row,
                   hip_bfloat16* x_buf, int T, int start_pos, const int32_t* d_pos,
                   int slot_id, bool save_ckpt) {
        const HipLayer& ly = layers[static_cast<size_t>(layer_idx)];
        const int H = cfg.hidden_size;
        if (ly.has_cond && cond_row >= 0) {
            dory2_rocm::rmsnorm_film_bf16(x_buf, ly.norm_w, ly.cond_scale[static_cast<size_t>(cond_row)],
                                          ly.cond_shift[static_cast<size_t>(cond_row)], norm_buf, T, H, cfg.rms_norm_eps, stream);
            if (cfg.loop_adapter_rank > 0) {
                run_linear(norm_buf, ly.adapter_down, adapter_buf, nullptr, T, false, false,
                           0, 0, ly.cond_adapter_gate[static_cast<size_t>(cond_row)], false);
                run_linear(adapter_buf, ly.adapter_up, norm_buf, nullptr, T, false, false,
                           0, 0, nullptr, true);
            }
        } else {
            dory2_rocm::rmsnorm_bf16(x_buf, ly.norm_w, norm_buf, T, H, cfg.rms_norm_eps, stream);
        }

        const hip_bfloat16* res_gate = (ly.has_cond && cond_row >= 0) ? ly.cond_gate[static_cast<size_t>(cond_row)] : nullptr;

        if (ly.kind == Dory2LayerType::Mlp) {
            run_linear(norm_buf, ly.up_proj, mlp_up_buf, nullptr, T, true, false);
            run_linear(mlp_up_buf, ly.down_proj, x_buf, nullptr, T, false, false, 0, 0, res_gate, true);
        } else if (ly.kind == Dory2LayerType::FullAttention) {
            run_linear(norm_buf, ly.q_proj, attn_q_buf, nullptr, T);
            run_linear(norm_buf, ly.k_proj, attn_k_buf, nullptr, T);
            run_linear(norm_buf, ly.v_proj, attn_v_buf, nullptr, T);
            const int cidx = cfg.attn_cache_index(layer_idx, loop_idx);
            const int32_t* bt = slots[static_cast<size_t>(slot_id)].block_table;
            if (kv_fp8) {
                uint8_t* kc = k_pool_fp8[static_cast<size_t>(cidx)];
                uint8_t* vc = v_pool_fp8[static_cast<size_t>(cidx)];
                float* ks = k_scale_pool[static_cast<size_t>(cidx)];
                float* vs = v_scale_pool[static_cast<size_t>(cidx)];
                dory2_rocm::kv_cache_write_fp8(attn_k_buf, attn_v_buf, kc, vc, ks, vs, bt, d_pos, T,
                                               cfg.num_key_value_heads, cfg.head_dim, start_pos, stream);
                dory2_rocm::gqa_attn_fp8(attn_q_buf, kc, vc, ks, vs, attn_o_buf, bt, d_pos,
                                         attn_split_o_buf, attn_split_ml_buf, Impl::kMaxAttnSplits,
                                         T, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim,
                                         start_pos, 1.0f / std::sqrt(static_cast<float>(cfg.head_dim)), stream);
            } else {
                hip_bfloat16* kc = k_pool[static_cast<size_t>(cidx)];
                hip_bfloat16* vc = v_pool[static_cast<size_t>(cidx)];
                dory2_rocm::kv_cache_write(attn_k_buf, attn_v_buf, kc, vc, bt, d_pos, T,
                                           cfg.num_key_value_heads, cfg.head_dim, start_pos, stream);
                dory2_rocm::gqa_attn(attn_q_buf, kc, vc, attn_o_buf, bt, d_pos,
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
            run_linear(norm_buf, ly.z_proj, gdp_z_buf, nullptr, T);
            run_linear(norm_buf, ly.v_proj, gdp_mixed_buf, nullptr, T, false, false, c_dim, 0);
            run_linear(norm_buf, ly.k_proj, gdp_mixed_buf, nullptr, T, false, false, c_dim, v_dim);
            run_linear(norm_buf, ly.q_proj, gdp_mixed_buf, nullptr, T, false, false, c_dim, v_dim + k_dim);
            run_linear(norm_buf, ly.b_proj, gdp_b_buf, nullptr, T);
            run_linear(norm_buf, ly.a_proj, gdp_a_buf, nullptr, T);
            const int cidx = cfg.linear_cache_index(layer_idx, loop_idx);
            hip_bfloat16* c_ckpt = (save_ckpt && T > 1) ? verify_conv_ckpt[static_cast<size_t>(cidx)] : nullptr;
            float* s_ckpt = (save_ckpt && T > 1) ? verify_ssm_ckpt[static_cast<size_t>(cidx)] : nullptr;
            dory2_rocm::gdp_conv1d_silu(gdp_mixed_buf, ly.conv1d_w,
                                        slots[static_cast<size_t>(slot_id)].conv_state[static_cast<size_t>(cidx)],
                                        gdp_conv_buf, c_ckpt, T, c_dim, cfg.linear_conv_kernel_dim, stream);
            dory2_rocm::gdp_recurrence(gdp_conv_buf, gdp_b_buf, gdp_a_buf, ly.A_log, ly.dt_bias,
                                       slots[static_cast<size_t>(slot_id)].ssm_state[static_cast<size_t>(cidx)],
                                       gdp_core_buf, s_ckpt, T, m, cfg.linear_num_key_heads, cfg.linear_num_value_heads,
                                       cfg.linear_key_head_dim, cfg.linear_value_head_dim, stream,
                                       (s_ckpt == nullptr) ? &gdp_wy : nullptr);
            dory2_rocm::gdp_gated_group_rmsnorm(gdp_core_buf, gdp_z_buf, ly.gdp_norm_w, gdp_norm_buf,
                                                T, cfg.value_dim(), cfg.gated_norm_group_size(), cfg.rms_norm_eps, stream);
            run_linear(gdp_norm_buf, ly.out_proj, x_buf, nullptr, T, false, false, 0, 0, res_gate, true);
        }
    }

    void encode_forward_pass(const Dory2Config& cfg, const int32_t* d_ids, int T, int start_pos,
                             const int32_t* d_pos, int slot_id, int K_loops,
                             bool compute_logits, bool compute_argmax, bool all_rows, bool save_ckpt,
                             float* logits_dst, int32_t* argmax_dst) {
        const int H = cfg.hidden_size;
        dory2_rocm::embed_rows(d_ids, embed_w, h_buf, T, H, stream);
        for (int i = 0; i < cfg.n_input_layers; ++i) {
            run_layer(cfg, i, 0, -1, h_buf, T, start_pos, d_pos, slot_id, save_ckpt);
        }
        dory2_rocm::copy2_bf16(h_buf, input_h_buf, state_buf, T, H, stream);

        const int K = std::clamp(K_loops, 1, cfg.n_recurrent_loops);
        for (int loop = 0; loop < K; ++loop) {
            const int row = dory2_loop_table_row(K, loop);
            if (loop == 0) {
                dory2_rocm::add_copy_bf16(state_buf, input_h_buf, loop_in_buf, h_buf, T, H, stream);
            } else {
                dory2_rocm::add_bf16(state_buf, input_h_buf, loop_in_buf, T, H, stream);
                dory2_rocm::seam_entry_bf16(loop_in_buf, input_h_buf, seam_entry_norm_w,
                                            seam_entry_scale[static_cast<size_t>(row)],
                                            seam_entry_shift[static_cast<size_t>(row)],
                                            seam_input_mix[static_cast<size_t>(row)],
                                            h_buf, T, H, cfg.rms_norm_eps, stream);
            }
            for (int i = cfg.n_input_layers; i < cfg.n_input_layers + cfg.n_recurrent_layers; ++i) {
                run_layer(cfg, i, loop, row, h_buf, T, start_pos, d_pos, slot_id, save_ckpt);
            }
            run_linear(loop_in_buf, state_update_proj, branch_buf, nullptr, T);
            dory2_rocm::state_update_exit_bf16(state_buf, h_buf, branch_buf, state_update_alpha,
                                               seam_exit_gate[static_cast<size_t>(row)], T, H, stream);
        }

        const int out_row = dory2_loop_table_row(K, K);
        for (int i = cfg.n_input_layers + cfg.n_recurrent_layers; i < cfg.num_hidden_layers; ++i) {
            run_layer(cfg, i, 0, out_row, state_buf, T, start_pos, d_pos, slot_id, save_ckpt);
        }
        if (compute_logits || compute_argmax) {
            const int n_out = all_rows ? T : 1;
            const hip_bfloat16* st_in = all_rows ? state_buf : (state_buf + static_cast<size_t>(T - 1) * H);
            dory2_rocm::rmsnorm_bf16(st_in, norm_f_w, norm_buf, n_out, H, cfg.rms_norm_eps, stream);
            run_linear(norm_buf, lm_head, nullptr, logits_dst, n_out, false, true);
            if (compute_argmax) dory2_rocm::argmax_f32(logits_dst, argmax_dst, n_out, cfg.vocab_size, stream);
        }
    }

    void run_t1_graphed(const Dory2Config& cfg, int32_t token, int pos, int slot_id, int K_loops,
                        bool compute_logits, bool compute_argmax) {
        const int mode = (compute_argmax ? 1 : 0) | (compute_logits ? 2 : 0);
        auto key = std::make_tuple(slot_id, K_loops, mode);
        hip_check(hipMemcpyAsync(ids_buf, &token, sizeof(int32_t), hipMemcpyHostToDevice, stream), "id H2D");
        hip_check(hipMemcpyAsync(d_pos_buf, &pos, sizeof(int32_t), hipMemcpyHostToDevice, stream), "pos H2D");
        auto it = t1_graphs.find(key);
        if (it == t1_graphs.end()) {
            hipGraph_t graph = nullptr;
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed), "graph begin");
            encode_forward_pass(cfg, ids_buf, 1, 0, d_pos_buf, slot_id, K_loops,
                                compute_logits, compute_argmax, false, false, logits_buf, out_id_buf);
            hip_check(hipStreamEndCapture(stream, &graph), "graph end");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "graph instantiate");
            (void)hipGraphDestroy(graph);
            t1_graphs[key] = exec;
            it = t1_graphs.find(key);
        }
        hip_check(hipGraphLaunch(it->second, stream), "graph launch");
        hip_check(hipStreamSynchronize(stream), "graph sync");
    }

    void run_verify_graphed(const Dory2Config& cfg, const int32_t* h_tokens, int T, int start_pos,
                            int slot_id, int K_loops, bool compute_logits, bool compute_argmax) {
        const int mode = (compute_argmax ? 1 : 0) | (compute_logits ? 2 : 0);
        auto key = std::make_tuple(slot_id, K_loops, T, mode);
        hip_check(hipMemcpyAsync(ids_buf, h_tokens, static_cast<size_t>(T) * sizeof(int32_t), hipMemcpyHostToDevice, stream), "vids H2D");
        hip_check(hipMemcpyAsync(d_pos_buf, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream), "vpos H2D");
        auto it = verify_graphs.find(key);
        if (it == verify_graphs.end()) {
            hipGraph_t graph = nullptr;
            hip_check(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed), "vgraph begin");
            encode_forward_pass(cfg, ids_buf, T, 0, d_pos_buf, slot_id, K_loops,
                                compute_logits, compute_argmax, true, true, verify_logits_buf, verify_out_ids_buf);
            hip_check(hipStreamEndCapture(stream, &graph), "vgraph end");
            hipGraphExec_t exec = nullptr;
            hip_check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "vgraph instantiate");
            (void)hipGraphDestroy(graph);
            verify_graphs[key] = exec;
            it = verify_graphs.find(key);
        }
        hip_check(hipGraphLaunch(it->second, stream), "vgraph launch");
    }

    void run_forward_chunk(const Dory2Config& cfg, const int32_t* h_tokens, int T, int start_pos,
                           int slot_id, bool compute_logits, bool compute_argmax) {
        const int K = std::clamp(slots[static_cast<size_t>(slot_id)].num_loops, 1, cfg.n_recurrent_loops);
        if (T == 1) {
            run_t1_graphed(cfg, h_tokens[0], start_pos, slot_id, K, compute_logits, compute_argmax);
            return;
        }
        hip_check(hipMemcpyAsync(ids_buf, h_tokens, static_cast<size_t>(T) * sizeof(int32_t), hipMemcpyHostToDevice, stream), "ids H2D");
        encode_forward_pass(cfg, ids_buf, T, start_pos, nullptr, slot_id, K,
                            compute_logits, compute_argmax, false, false, logits_buf, out_id_buf);
        hip_check(hipStreamSynchronize(stream), "hipStreamSynchronize");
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

    hip_check(hipStreamCreate(&impl->stream), "hipStreamCreate");
    hipblas_check(hipblasCreate(&impl->hipblas), "hipblasCreate");
    hipblas_check(hipblasSetStream(impl->hipblas, impl->stream), "hipblasSetStream");
    {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            impl->gpu_name = prop.name;
            impl->vram_total_mib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
            impl->unified_memory = (prop.integrated != 0);
        }
    }
    SafetensorsFile loader;
    loader.open_dir(model_path);

    const int H = cfg.hidden_size;
    const int C = cfg.loop_conditioning_hidden_size;
    const int R = cfg.loop_adapter_rank;
    const int total_rows = dory2_total_loop_table_rows(cfg.n_recurrent_loops);

    auto emb = read_tensor_bf16(loader, "model.embed_tokens.weight");
    impl->embed_w = static_cast<hip_bfloat16*>(impl->arena.upload(emb.data(), emb.size() * sizeof(uint16_t)));
    auto nf = read_tensor_bf16(loader, "model.norm_f.weight");
    impl->norm_f_w = static_cast<hip_bfloat16*>(impl->arena.upload(nf.data(), nf.size() * sizeof(uint16_t)));
    impl->lm_head = load_hip_linear(impl->arena, loader, cfg, "lm_head", cfg.vocab_size, H, false);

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
    impl->seam_entry_norm_w = static_cast<hip_bfloat16*>(impl->arena.upload(enw.data(), enw.size() * sizeof(uint16_t)));
    impl->state_update_proj = load_hip_linear(impl->arena, loader, cfg, "model.state_update.proj", H, H, true);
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
        HipLayer& ly = impl->layers[static_cast<size_t>(i)];
        ly.kind = cfg.layer_types[static_cast<size_t>(i)];
        const std::string p = "model.layers." + std::to_string(i);
        auto nw = read_tensor_bf16(loader, p + ".norm.weight");
        ly.norm_w = static_cast<hip_bfloat16*>(impl->arena.upload(nw.data(), nw.size() * sizeof(uint16_t)));

        if (ly.kind == Dory2LayerType::Mlp) {
            ly.up_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.up_proj", cfg.intermediate_size, H);
            ly.down_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.down_proj", H, cfg.intermediate_size);
        } else if (ly.kind == Dory2LayerType::FullAttention) {
            const int q_dim = cfg.num_attention_heads * cfg.head_dim;
            const int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            ly.q_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.q_proj", q_dim, H);
            ly.k_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.k_proj", kv_dim, H);
            ly.v_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.v_proj", kv_dim, H);
            ly.o_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.o_proj", H, q_dim);
        } else {
            const int m = cfg.linear_num_householder;
            ly.z_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.z_proj", cfg.value_dim(), H);
            ly.v_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.v_proj", m * cfg.value_dim(), H);
            ly.k_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.k_proj", m * cfg.key_dim(), H);
            ly.q_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.q_proj", cfg.key_dim(), H);
            ly.b_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.b_proj", m * cfg.linear_num_value_heads, H);
            ly.a_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.a_proj", cfg.linear_num_value_heads, H);
            ly.out_proj = load_hip_linear(impl->arena, loader, cfg, p + ".mixer.out_proj", H, cfg.value_dim());
            auto cw = read_tensor_bf16(loader, p + ".mixer.conv1d.weight");
            ly.conv1d_w = static_cast<hip_bfloat16*>(impl->arena.upload(cw.data(), cw.size() * sizeof(uint16_t)));
            auto alog = read_tensor_f32(loader, p + ".mixer.A_log");
            ly.A_log = static_cast<float*>(impl->arena.upload(alog.data(), alog.size() * sizeof(float)));
            auto dtb = read_tensor_f32(loader, p + ".mixer.dt_bias");
            ly.dt_bias = static_cast<float*>(impl->arena.upload(dtb.data(), dtb.size() * sizeof(float)));
            auto gnw = read_tensor_bf16(loader, p + ".mixer.norm.weight");
            ly.gdp_norm_w = static_cast<hip_bfloat16*>(impl->arena.upload(gnw.data(), gnw.size() * sizeof(uint16_t)));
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
                ly.adapter_down = load_hip_linear(impl->arena, loader, cfg, lc + ".down_proj", R, H);
                ly.adapter_up = load_hip_linear(impl->arena, loader, cfg, lc + ".up_proj", H, R);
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
    impl->conv_state_bytes = static_cast<size_t>(cfg.conv_dim()) * (cfg.linear_conv_kernel_dim - 1) * sizeof(hip_bfloat16);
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
        const size_t pool_kv_bytes = static_cast<size_t>(num_kv_blocks) * 64u * cfg.num_key_value_heads * cfg.head_dim * sizeof(hip_bfloat16);
        impl->kv_bytes_total = static_cast<size_t>(n_attn_c) * 2u * pool_kv_bytes;
        impl->k_pool.resize(static_cast<size_t>(n_attn_c));
        impl->v_pool.resize(static_cast<size_t>(n_attn_c));
        for (int c = 0; c < n_attn_c; ++c) {
            impl->k_pool[static_cast<size_t>(c)] = static_cast<hip_bfloat16*>(impl->arena.alloc_uninit(pool_kv_bytes));
            impl->v_pool[static_cast<size_t>(c)] = static_cast<hip_bfloat16*>(impl->arena.alloc_uninit(pool_kv_bytes));
        }
    }

    impl->slots.resize(static_cast<size_t>(max_slots));
    std::vector<int32_t> bt_init(static_cast<size_t>(max_blocks_per_seq));
    for (int s = 0; s < max_slots; ++s) {
        HipSlotCache& sc = impl->slots[static_cast<size_t>(s)];
        sc.num_loops = default_num_loops();
        for (int b = 0; b < max_blocks_per_seq; ++b) bt_init[static_cast<size_t>(b)] = s * max_blocks_per_seq + b;
        sc.block_table = static_cast<int32_t*>(impl->arena.upload(bt_init.data(), bt_init.size() * sizeof(int32_t)));
        sc.conv_state.resize(static_cast<size_t>(n_lin_c));
        sc.ssm_state.resize(static_cast<size_t>(n_lin_c));
        for (int c = 0; c < n_lin_c; ++c) {
            sc.conv_state[static_cast<size_t>(c)] = static_cast<hip_bfloat16*>(impl->arena.alloc(impl->conv_state_bytes));
            sc.ssm_state[static_cast<size_t>(c)] = static_cast<float*>(impl->arena.alloc(impl->ssm_state_bytes));
        }
    }

    if (self_spec) {
        impl->draft_backup_conv.resize(static_cast<size_t>(n_lin_c), nullptr);
        impl->draft_backup_ssm.resize(static_cast<size_t>(n_lin_c), nullptr);
        impl->verify_conv_ckpt.resize(static_cast<size_t>(n_lin_c), nullptr);
        impl->verify_ssm_ckpt.resize(static_cast<size_t>(n_lin_c), nullptr);
        for (int c = 0; c < n_lin_c; ++c) {
            impl->draft_backup_conv[static_cast<size_t>(c)] = static_cast<hip_bfloat16*>(impl->arena.alloc_uninit(impl->conv_state_bytes));
            impl->draft_backup_ssm[static_cast<size_t>(c)] = static_cast<float*>(impl->arena.alloc_uninit(impl->ssm_state_bytes));
            impl->verify_conv_ckpt[static_cast<size_t>(c)] = static_cast<hip_bfloat16*>(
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
    const size_t max_out_dim = static_cast<size_t>(std::max({cfg.intermediate_size, cfg.conv_dim(), H}));
    impl->dequant_w_elems = static_cast<size_t>(std::max(cfg.intermediate_size, cfg.linear_num_householder * cfg.value_dim())) * H;
    impl->dequant_w_buf = static_cast<hip_bfloat16*>(impl->arena.alloc_uninit(impl->dequant_w_elems * sizeof(hip_bfloat16)));
    impl->gemm_tmp_buf = static_cast<hip_bfloat16*>(impl->arena.alloc_uninit(Tmax * max_out_dim * sizeof(hip_bfloat16)));

    impl->ids_buf = static_cast<int32_t*>(impl->arena.alloc(Tmax * sizeof(int32_t)));
    impl->d_pos_buf = static_cast<int32_t*>(impl->arena.alloc(sizeof(int32_t)));
    impl->out_id_buf = static_cast<int32_t*>(impl->arena.alloc(sizeof(int32_t)));
    impl->h_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(hip_bfloat16)));
    impl->input_h_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(hip_bfloat16)));
    impl->state_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(hip_bfloat16)));
    impl->loop_in_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(hip_bfloat16)));
    impl->norm_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(hip_bfloat16)));
    impl->adapter_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * std::max(1, R) * sizeof(hip_bfloat16)));
    impl->branch_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * H * sizeof(hip_bfloat16)));
    impl->mlp_up_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.intermediate_size * sizeof(hip_bfloat16)));
    impl->attn_q_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.num_attention_heads * cfg.head_dim * sizeof(hip_bfloat16)));
    impl->attn_k_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.num_key_value_heads * cfg.head_dim * sizeof(hip_bfloat16)));
    impl->attn_v_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.num_key_value_heads * cfg.head_dim * sizeof(hip_bfloat16)));
    impl->attn_o_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.num_attention_heads * cfg.head_dim * sizeof(hip_bfloat16)));
    impl->attn_split_o_buf = static_cast<float*>(impl->arena.alloc_uninit(
        static_cast<size_t>(Impl::kMaxSplitKT) * cfg.num_attention_heads * Impl::kMaxAttnSplits * cfg.head_dim * sizeof(float)));
    impl->attn_split_ml_buf = static_cast<float*>(impl->arena.alloc_uninit(
        static_cast<size_t>(Impl::kMaxSplitKT) * cfg.num_attention_heads * Impl::kMaxAttnSplits * 2u * sizeof(float)));
    impl->gdp_z_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.value_dim() * sizeof(hip_bfloat16)));
    impl->gdp_b_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.linear_num_householder * cfg.linear_num_value_heads * sizeof(hip_bfloat16)));
    impl->gdp_a_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.linear_num_value_heads * sizeof(hip_bfloat16)));
    impl->gdp_mixed_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.conv_dim() * sizeof(hip_bfloat16)));
    impl->gdp_conv_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.conv_dim() * sizeof(hip_bfloat16)));
    impl->gdp_core_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.value_dim() * sizeof(hip_bfloat16)));
    if (cfg.linear_num_householder == 3 && cfg.linear_key_head_dim == 64 && cfg.linear_value_head_dim == 32) {
        int dev = 0;
        hipDeviceProp_t prop{};
        bool use_wy = (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess)
            ? (prop.integrated == 0) : false;
        if (const char* ev = std::getenv("WARPGRID_GDP_WY"); ev && ev[0] != '\0') {
            use_wy = (ev[0] != '0');
        }
        if (use_wy) {
            const size_t n_chunks = (Tmax + 15u) / 16u;
            const size_t HV = static_cast<size_t>(cfg.linear_num_value_heads);
            const size_t H = static_cast<size_t>(cfg.linear_num_key_heads);
            impl->gdp_wy.max_chunks = static_cast<int>(n_chunks);
            impl->gdp_wy.u_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(n_chunks * HV * 48u * 32u * sizeof(hip_bfloat16)));
            impl->gdp_wy.w_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(n_chunks * HV * 48u * 64u * sizeof(hip_bfloat16)));
            impl->gdp_wy.k_norm = static_cast<hip_bfloat16*>(impl->arena.alloc(n_chunks * H * 48u * 64u * sizeof(hip_bfloat16)));
            impl->gdp_wy.s_hist = static_cast<hip_bfloat16*>(impl->arena.alloc(n_chunks * HV * 32u * 64u * sizeof(hip_bfloat16)));
            impl->gdp_wy.g_buf = static_cast<float*>(impl->arena.alloc(n_chunks * HV * 16u * sizeof(float)));
        }
    }
    impl->gdp_norm_buf = static_cast<hip_bfloat16*>(impl->arena.alloc(Tmax * cfg.value_dim() * sizeof(hip_bfloat16)));
    impl->logits_buf = static_cast<float*>(impl->arena.alloc(static_cast<size_t>(cfg.vocab_size) * sizeof(float)));

    model_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid] Loaded Dory2.0-4B (ROCm) in %.2fs: layers=%d (%d+%d+%d) loops=%d kv_mode=%s kv_dtype=%s caches=(attn:%d,gdp:%d) slots=%d max_seq=%d quant=%s self_spec=%s\n",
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
    HipSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    for (auto* p : sc.conv_state) hip_check(hipMemsetAsync(p, 0, impl->conv_state_bytes, impl->stream), "reset conv");
    for (auto* p : sc.ssm_state) hip_check(hipMemsetAsync(p, 0, impl->ssm_state_bytes, impl->stream), "reset ssm");
    hip_check(hipStreamSynchronize(impl->stream), "reset sync");
}

void Dory2Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size()) || !blocks || num_blocks <= 0) return;
    int n = std::min(num_blocks, max_blocks_per_seq);
    hip_check(hipMemcpyAsync(impl->slots[static_cast<size_t>(slot_id)].block_table, blocks,
                             static_cast<size_t>(n) * sizeof(int32_t), hipMemcpyHostToDevice, impl->stream), "bt H2D");
}

void Dory2Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size()) || snap_id < 0) return;
    if (snap_id >= static_cast<int>(impl->snapshots.size())) impl->snapshots.resize(static_cast<size_t>(snap_id + 1));
    const HipSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    HipSnapshot& dst = impl->snapshots[static_cast<size_t>(snap_id)];
    dst.conv_bytes.resize(sc.conv_state.size());
    dst.ssm_bytes.resize(sc.ssm_state.size());
    hip_check(hipStreamSynchronize(impl->stream), "save snap sync");
    for (size_t i = 0; i < sc.conv_state.size(); ++i) {
        dst.conv_bytes[i].resize(impl->conv_state_bytes);
        hip_check(hipMemcpy(dst.conv_bytes[i].data(), sc.conv_state[i], impl->conv_state_bytes, hipMemcpyDeviceToHost), "save conv");
    }
    for (size_t i = 0; i < sc.ssm_state.size(); ++i) {
        dst.ssm_bytes[i].resize(impl->ssm_state_bytes);
        hip_check(hipMemcpy(dst.ssm_bytes[i].data(), sc.ssm_state[i], impl->ssm_state_bytes, hipMemcpyDeviceToHost), "save ssm");
    }
    dst.valid = true;
}

void Dory2Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    if (snap_id < 0 || snap_id >= static_cast<int>(impl->snapshots.size())) return;
    const HipSnapshot& src = impl->snapshots[static_cast<size_t>(snap_id)];
    if (!src.valid) return;
    HipSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    for (size_t i = 0; i < sc.conv_state.size() && i < src.conv_bytes.size(); ++i) {
        hip_check(hipMemcpyAsync(sc.conv_state[i], src.conv_bytes[i].data(), src.conv_bytes[i].size(), hipMemcpyHostToDevice, impl->stream), "restore conv");
    }
    for (size_t i = 0; i < sc.ssm_state.size() && i < src.ssm_bytes.size(); ++i) {
        hip_check(hipMemcpyAsync(sc.ssm_state[i], src.ssm_bytes[i].data(), src.ssm_bytes[i].size(), hipMemcpyHostToDevice, impl->stream), "restore ssm");
    }
    hip_check(hipStreamSynchronize(impl->stream), "restore snap sync");
}

void Dory2Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (!self_spec || slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return;
    if (accepted_len <= 0 || accepted_len >= impl->last_verify_T) return;
    const int ck_idx = accepted_len - 1;
    HipSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    const int K = std::clamp(impl->last_verify_K, 1, cfg.n_recurrent_loops);
    const size_t c_elems = impl->conv_state_bytes / sizeof(hip_bfloat16);
    const size_t s_elems = impl->ssm_state_bytes / sizeof(float);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
        const int loops = (i >= cfg.n_input_layers && i < cfg.n_input_layers + cfg.n_recurrent_layers) ? K : 1;
        for (int lp = 0; lp < loops; ++lp) {
            const int cidx = cfg.linear_cache_index(i, lp);
            hip_check(hipMemcpyAsync(sc.conv_state[static_cast<size_t>(cidx)],
                                     impl->verify_conv_ckpt[static_cast<size_t>(cidx)] + static_cast<size_t>(ck_idx) * c_elems,
                                     impl->conv_state_bytes, hipMemcpyDeviceToDevice, impl->stream), "rollback conv");
            hip_check(hipMemcpyAsync(sc.ssm_state[static_cast<size_t>(cidx)],
                                     impl->verify_ssm_ckpt[static_cast<size_t>(cidx)] + static_cast<size_t>(ck_idx) * s_elems,
                                     impl->ssm_state_bytes, hipMemcpyDeviceToDevice, impl->stream), "rollback ssm");
        }
    }
    hip_check(hipStreamSynchronize(impl->stream), "rollback sync");
}

int Dory2Model::draft_tokens_adaptive(
    int32_t anchor_tok, int anchor_pos, int max_draft, int32_t* h_out_drafts, int slot_id) {
    if (!self_spec || !h_out_drafts || max_draft <= 0) return 0;
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) return 0;
    HipSlotCache& sc = impl->slots[static_cast<size_t>(slot_id)];
    if (sc.num_loops <= 1) return 0;
    const int k = std::min(max_draft, Impl::kMaxSelfSpecDraft);
    if (anchor_pos + k >= max_seq_len) return 0;

    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
        const int cidx = cfg.linear_cache_index(i, 0);
        hip_check(hipMemcpyAsync(impl->draft_backup_conv[static_cast<size_t>(cidx)], sc.conv_state[static_cast<size_t>(cidx)],
                                 impl->conv_state_bytes, hipMemcpyDeviceToDevice, impl->stream), "draft save conv");
        hip_check(hipMemcpyAsync(impl->draft_backup_ssm[static_cast<size_t>(cidx)], sc.ssm_state[static_cast<size_t>(cidx)],
                                 impl->ssm_state_bytes, hipMemcpyDeviceToDevice, impl->stream), "draft save ssm");
    }

    int32_t cur = anchor_tok;
    for (int j = 0; j < k; ++j) {
        impl->run_t1_graphed(cfg, cur, anchor_pos + j, slot_id, 1, false, true);
        hip_check(hipMemcpy(&cur, impl->out_id_buf, sizeof(int32_t), hipMemcpyDeviceToHost), "draft D2H");
        h_out_drafts[j] = cur;
    }

    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        if (cfg.layer_types[static_cast<size_t>(i)] != Dory2LayerType::LinearAttention) continue;
        const int cidx = cfg.linear_cache_index(i, 0);
        hip_check(hipMemcpyAsync(sc.conv_state[static_cast<size_t>(cidx)], impl->draft_backup_conv[static_cast<size_t>(cidx)],
                                 impl->conv_state_bytes, hipMemcpyDeviceToDevice, impl->stream), "draft restore conv");
        hip_check(hipMemcpyAsync(sc.ssm_state[static_cast<size_t>(cidx)], impl->draft_backup_ssm[static_cast<size_t>(cidx)],
                                 impl->ssm_state_bytes, hipMemcpyDeviceToDevice, impl->stream), "draft restore ssm");
    }
    hip_check(hipStreamSynchronize(impl->stream), "draft restore sync");
    return k;
}

void Dory2Model::forward_verify_greedy(
    const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (T <= 0 || !h_tokens || !h_out_tokens) return;
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) {
        throw std::invalid_argument("forward_verify_greedy: invalid slot_id");
    }
    if (T == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, start_pos, slot_id);
        impl->last_verify_T = 1;
        impl->last_verify_K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
        return;
    }
    if (!self_spec || !impl->verify_logits_buf || !impl->verify_out_ids_buf) {
        throw std::runtime_error("forward_verify_greedy requires self_spec mode");
    }
    if (T > Impl::kMaxSelfSpecDraft + 1 || T > max_chunk) {
        throw std::invalid_argument("forward_verify_greedy: T exceeds verify scratch capacity");
    }
    const int K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
    impl->last_verify_T = T;
    impl->last_verify_K = K;
    impl->run_verify_graphed(cfg, h_tokens, T, start_pos, slot_id, K, false, true);
    hip_check(hipMemcpyAsync(h_out_tokens, impl->verify_out_ids_buf, static_cast<size_t>(T) * sizeof(int32_t), hipMemcpyDeviceToHost, impl->stream), "vout D2H");
    hip_check(hipStreamSynchronize(impl->stream), "verify sync");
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
    if (slot_id < 0 || slot_id >= static_cast<int>(impl->slots.size())) {
        throw std::invalid_argument("forward_verify_sampled: invalid slot_id");
    }
    if (!self_spec || !impl->verify_logits_buf || !impl->verify_out_ids_buf) {
        throw std::runtime_error("forward_verify_sampled requires self_spec mode");
    }
    if (T > Impl::kMaxSelfSpecDraft + 1 || T > max_chunk) {
        throw std::invalid_argument("forward_verify_sampled: T exceeds verify scratch capacity");
    }
    const int K = impl->slots[static_cast<size_t>(slot_id)].num_loops;
    impl->last_verify_T = T;
    impl->last_verify_K = K;
    const int V = cfg.vocab_size;
    std::vector<float> all_logits(static_cast<size_t>(T) * V);
    impl->run_verify_graphed(cfg, h_tokens, T, start_pos, slot_id, K, true, false);
    hip_check(hipMemcpyAsync(all_logits.data(), impl->verify_logits_buf, all_logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl->stream), "svlog D2H");
    hip_check(hipStreamSynchronize(impl->stream), "sverify sync");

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
    hip_check(hipMemcpy(&out_id, impl->out_id_buf, sizeof(int32_t), hipMemcpyDeviceToHost), "argmax D2H");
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
    hip_check(hipMemcpy(h_logits.data(), impl->logits_buf, static_cast<size_t>(cfg.vocab_size) * sizeof(float), hipMemcpyDeviceToHost), "logits D2H");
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
