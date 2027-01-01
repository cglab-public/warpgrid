#pragma once
#include "models/hy4_flash/cuda/fitq2_kernels.cuh"
#include "models/hy4_flash/cuda/limits.hpp"
#include "models/hy4_flash/cuda/model.hpp"
#include "models/hy4_flash/cuda/vision_kernels.cuh"
#include "models/hy4_flash/fitq2_layout.hpp"
#include "ct_int4_format.hpp"
#include "fitq2_loader.hpp"
#include "prefix_cache.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ink {

namespace {

/** Throws a runtime error if a CUDA API call failed. */
inline void hy4_cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("Hy4Flash CUDA error (") + what + "): " + cudaGetErrorString(err));
    }
}

/** Throws a runtime error if a cuBLAS API call failed. */
inline void hy4_cublas_check(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("Hy4Flash cuBLAS error (") + what + "): code " + std::to_string(static_cast<int>(st)));
    }
}

/** Returns the open files of `archive`, or nothing without an archive. */
inline std::vector<const SafetensorsFile*> hy4_archive_files(const fitq2::Fitq2ModelArchive* archive) {
    std::set<const SafetensorsFile*> files;
    if (archive != nullptr) {
        for (const auto& [name, record] : archive->manifest().tensors) files.insert(&archive->shard_for(record));
    }
    return {files.begin(), files.end()};
}

/** Converts a BF16 bit pattern to FP32 on the host. */
inline float hy4_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

/** Converts an FP32 value to BF16 bit pattern on the host. */
inline uint16_t hy4_f32_to_bf16_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

/** Resolves a tensor name trying `canonical`, its FITQ 2.0 `.data` part and the `language_model.` prefix variants. */
inline std::string hy4_resolve_name(const SafetensorsFile& st, const std::string& canonical) {
    if (st.has(canonical)) return canonical;
    if (st.has(canonical + ".data")) return canonical + ".data";
    const std::string alt = "language_model." + canonical;
    if (st.has(alt)) return alt;
    if (canonical.rfind("model.", 0u) == 0u) {
        const std::string alt2 = "model.language_model." + canonical.substr(6u);
        if (st.has(alt2)) return alt2;
    }
    return std::string();
}

/** Memory that stays free for the operating system and small allocations when a FITQ 2.0 checkpoint is loaded. */
inline constexpr size_t kHy4LoadReserveBytes = size_t{4} << 30u;

/** Bytes of the weight arena beyond the payloads, for alignment and small tables. */
inline constexpr size_t kHy4ArenaExtraBytes = size_t{64} << 20u;

/** Returns the `MemAvailable` value of /proc/meminfo in bytes, or 0 when it cannot be read. */
inline size_t hy4_host_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    size_t kib = 0u;
    while (in >> key >> kib) {
        if (key == "MemAvailable:") return kib * 1024u;
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    }
    return 0u;
}

/** Returns the largest number of patches of one image. */
inline int hy4_vision_max_patches(const hy4_vision::VisionConfig& cfg) {
    return static_cast<int>(cfg.max_pixels / (static_cast<int64_t>(cfg.patch) * cfg.patch));
}

/** Throws unless the current device can run the kernels of this build. */
inline void hy4_check_device() {
    int device = 0;
    cudaDeviceProp prop{};
    hy4_cuda_check(cudaGetDevice(&device), "device");
    hy4_cuda_check(cudaGetDeviceProperties(&prop, device), "device_properties");
    cudaFuncAttributes attributes{};
    const cudaError_t err = cudaFuncGetAttributes(&attributes, hy4_cuda::hy4_embed_ihc_kernel);
    if (err != cudaSuccess) {
        throw std::runtime_error(
            std::string("Hy4Flash: this build has no kernels for ") + prop.name + " (compute capability " +
            std::to_string(prop.major) + "." + std::to_string(prop.minor) + "): " + cudaGetErrorString(err));
    }
}

}

Hy4FlashModel::~Hy4FlashModel() { release(); }

void Hy4FlashModel::release() noexcept {
    for (cudaGraphExec_t g : decode_graphs) {
        if (g != nullptr) cudaGraphExecDestroy(g);
    }
    for (cudaGraphExec_t g : row_graphs) {
        if (g != nullptr) cudaGraphExecDestroy(g);
    }
    for (cudaGraphExec_t g : draft_graphs) {
        if (g != nullptr) cudaGraphExecDestroy(g);
    }
    for (auto& lw : layers) hy4_cuda::free_fitq2_moe_layer(lw.fitq2_moe);
    if (cublas != nullptr) cublasDestroy(cublas);
    if (stream != nullptr) cudaStreamDestroy(stream);
    for (void* p : gpu_allocs) {
        if (p != nullptr) cudaFree(p);
    }
    for (void* p : host_pinned_allocs) {
        if (p != nullptr) cudaFreeHost(p);
    }
    cublas = nullptr;
    stream = nullptr;
    vision_tower.reset();
    weight_arena.reset();
    image_cache.clear();
    decode_graphs.clear();
    decode_graph_warmed.clear();
    row_graphs.clear();
    row_graph_warmed.clear();
    draft_graphs.clear();
    draft_graph_warmed.clear();
    layers.clear();
    slots.clear();
    fitq2_sign_tables.clear();
    engram_token_map.clear();
    gpu_allocs.clear();
    host_pinned_allocs.clear();
    dfly.loaded = false;
    vision_enabled = false;
}

size_t Hy4FlashModel::check_fitq2_memory(bool runtime_allocated) const {
    const auto& manifest = fitq2_archive->manifest();
    auto weights = hy4_fitq2::count_weight_bytes(manifest, cfg.num_hidden_layers);
    if (std::getenv("WARPGRID_HY4_ENGRAM_OFF") != nullptr) weights.engram_tables = 0u;
    hy4_fitq2::MemoryRequest request;
    request.slots = max_slots;
    request.load_dfly = draft_k > 0;
    request.load_vision = vision_enabled;
    if (!runtime_allocated) request.kv_bytes_per_slot = cfg.kv_cache_bytes_per_slot(max_seq_len, max_chunk, kv_fp8);
    for (const auto& [name, record] : manifest.tensors) {
        if (record.kind != fitq2::Fitq2Kind::Packed || name.find(".self_attn.kv_b_proj.") == std::string::npos) continue;
        const bool draft = name.rfind("model.dfly_layers.", 0u) == 0u;
        if (draft ? !request.load_dfly : record.layer >= cfg.num_hidden_layers) continue;
        const size_t wide = static_cast<size_t>(record.shape.at(0)) * static_cast<size_t>(record.shape.at(1)) * sizeof(uint16_t);
        request.widened_bytes += wide - std::min(wide, hy4_fitq2::record_payload_bytes(record));
    }
    if (request.load_vision) {
        hy4_cuda::VisionTower tower;
        tower.cfg = vision_cfg;
        tower.blocks.resize(static_cast<size_t>(vision_cfg.layers));
        request.scratch_bytes = hy4_cuda::plan_vision_scratch(tower, hy4_vision_max_patches(vision_cfg));
    }
    request.load_staging_bytes = weights.experts / static_cast<size_t>(std::max(1, cfg.num_hidden_layers - cfg.first_k_dense_replace));
    int device = 0;
    cudaDeviceProp prop{};
    size_t free_bytes = 0u, total = 0u;
    hy4_cuda_check(cudaGetDevice(&device), "device");
    hy4_cuda_check(cudaGetDeviceProperties(&prop, device), "device_properties");
    hy4_cuda_check(cudaMemGetInfo(&free_bytes, &total), "memory_info");
    const size_t host_bytes = hy4_host_available_bytes();
    auto device_weights = weights;
    if (prop.integrated == 0) {
        if (weights.engram_tables + request.load_staging_bytes + kHy4LoadReserveBytes > host_bytes) {
            throw std::runtime_error("Hy4Flash: not enough free host memory for the Engram tables");
        }
        device_weights.engram_tables = 0u;
        request.load_staging_bytes = 0u;
    } else if (host_bytes > 0u) {
        free_bytes = host_bytes;
    }
    request.usable_bytes = free_bytes - std::min(free_bytes, kHy4LoadReserveBytes);
    const auto plan = hy4_fitq2::plan_memory(device_weights, request);
    char text[320];
    const auto gib = [](size_t bytes) { return static_cast<double>(bytes) / static_cast<double>(size_t{1} << 30u); };
    std::snprintf(
        text, sizeof(text),
        "weights %.2f + KV %.2f (%d slots of %d tokens%s) + vision scratch %.2f + load copy %.2f = %.2f GiB, "
        "free %.2f GiB, of which %.0f GiB stay reserved",
        gib(plan.weights), gib(plan.kv), max_slots, max_seq_len, runtime_allocated ? ", already allocated" : "",
        gib(plan.scratch), gib(request.load_staging_bytes), gib(plan.load_peak), gib(free_bytes), gib(kHy4LoadReserveBytes));
    fprintf(stderr, "[hy4_flash rank=%d] memory plan: %s\n", tp_rank, text);
    if (!plan.fits()) {
        throw std::runtime_error(
            std::string("Hy4Flash: the checkpoint does not fit in memory; lower --max-seq, --max-slots or --max-chunk: ") + text);
    }
    return plan.weights - device_weights.engram_tables + plan.scratch;
}

void Hy4FlashModel::check_fitq2_payloads(const SafetensorsFile& st) const {
    const auto& manifest = fitq2_archive->manifest();
    for (const auto& spec : hy4_fitq2::required_tensors(cfg, draft_k > 0 ? dfly.cfg : Hy4FlashDFlyConfig{})) {
        if (spec.form == hy4_fitq2::TensorForm::Packed) continue;
        const auto& record = hy4_fitq2::require_record(manifest, spec.name);
        const std::string stored = hy4_resolve_name(st, spec.name);
        if (stored.empty()) throw std::runtime_error("Hy4Flash FITQ 2.0: missing shard data for tensor " + spec.name);
        hy4_fitq2::check_exact_payload(record, st.info(stored));
        const bool engram_float = spec.form == hy4_fitq2::TensorForm::ExactFloat &&
                                  spec.name.find(".engram_layer.") != std::string::npos &&
                                  spec.name.find(".multi_head_embedding.") == std::string::npos;
        if (engram_float && record.dtype != fitq2::Fitq2Dtype::BF16) {
            throw std::runtime_error("Hy4Flash FITQ 2.0: Engram weights must be BF16: " + spec.name);
        }
    }
    if (!vision_enabled) return;
    for (const auto& [name, record] : manifest.tensors) {
        if (name.rfind("vit.", 0u) != 0u) continue;
        const std::string stored = hy4_resolve_name(st, name);
        if (stored.empty()) throw std::runtime_error("Hy4Flash FITQ 2.0: missing shard data for tensor " + name);
        hy4_fitq2::check_exact_payload(record, st.info(stored));
    }
}

void* Hy4FlashModel::gpu_alloc(size_t bytes) {
    if (bytes == 0u) return nullptr;
    void* ptr = nullptr;
    hy4_cuda_check(weight_arena.allocate(&ptr, bytes), "cudaMalloc");
    if (!weight_arena.owns(ptr)) gpu_allocs.push_back(ptr);
    return ptr;
}

void* Hy4FlashModel::host_pinned_alloc(size_t bytes, void** out_dev_ptr) {
    if (bytes == 0u) {
        if (out_dev_ptr != nullptr) *out_dev_ptr = nullptr;
        return nullptr;
    }
    void* host_ptr = nullptr;
    hy4_cuda_check(cudaHostAlloc(&host_ptr, bytes, cudaHostAllocMapped), "cudaHostAlloc");
    host_pinned_allocs.push_back(host_ptr);
    if (out_dev_ptr != nullptr) {
        hy4_cuda_check(cudaHostGetDevicePointer(out_dev_ptr, host_ptr, 0), "cudaHostGetDevicePointer");
    }
    return host_ptr;
}

__nv_bfloat16* Hy4FlashModel::upload_bf16(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count,
    int row_cols) {
    if (fitq2_archive != nullptr && hy4_fitq2::require_record(fitq2_archive->manifest(), name).kind == fitq2::Fitq2Kind::Packed) {
        std::vector<uint16_t> values;
        hy4_fitq2::read_tensor_as_bf16(*fitq2_archive, name, values);
        if (row_count >= 0 && static_cast<size_t>(row_count) * static_cast<size_t>(row_cols) != values.size()) {
            throw std::runtime_error("Hy4Flash: FITQ 2.0 tensors cannot be split across ranks: " + name);
        }
        auto* dst = static_cast<__nv_bfloat16*>(gpu_alloc(values.size() * sizeof(uint16_t)));
        hy4_cuda_check(cudaMemcpy(dst, values.data(), values.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload_fitq2_bf16");
        return dst;
    }
    const std::string resolved = hy4_resolve_name(st, name);
    if (resolved.empty()) {
        throw std::runtime_error("Hy4Flash missing BF16 tensor: " + name);
    }
    const TensorMeta& m = st.info(resolved);
    size_t total_elems = 1u;
    for (int64_t d : m.shape) total_elems *= static_cast<size_t>(d);
    size_t start_elem = 0u;
    size_t count_elems = total_elems;
    if (row_count >= 0) {
        const size_t cols = (row_cols > 0) ? static_cast<size_t>(row_cols)
                                           : (m.shape.size() >= 2 ? static_cast<size_t>(m.shape[1]) : 1u);
        start_elem = static_cast<size_t>(row_start) * cols;
        count_elems = static_cast<size_t>(row_count) * cols;
    }
    std::vector<uint16_t> h_bf16(count_elems);
    if (m.dtype == "BF16") {
        st.pread_nocache_slice(resolved, start_elem * 2u, h_bf16.data(), count_elems * 2u);
    } else if (m.dtype == "F32") {
        std::vector<float> tmp(count_elems);
        st.pread_nocache_slice(resolved, start_elem * 4u, tmp.data(), count_elems * 4u);
        for (size_t i = 0; i < count_elems; ++i) h_bf16[i] = hy4_f32_to_bf16_bits(tmp[i]);
    } else {
        throw std::runtime_error("Hy4Flash unsupported dtype for BF16 upload (" + resolved + "): " + m.dtype);
    }
    auto* d_ptr = static_cast<__nv_bfloat16*>(gpu_alloc(count_elems * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(d_ptr, h_bf16.data(), count_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_bf16");
    return d_ptr;
}

float* Hy4FlashModel::upload_f32(
    const SafetensorsFile& st,
    const std::string& name,
    int row_start,
    int row_count) {
    const std::string resolved = hy4_resolve_name(st, name);
    if (resolved.empty()) {
        throw std::runtime_error("Hy4Flash missing F32 tensor: " + name);
    }
    const TensorMeta& m = st.info(resolved);
    size_t total_elems = 1u;
    for (int64_t d : m.shape) total_elems *= static_cast<size_t>(d);
    size_t start_elem = 0u;
    size_t count_elems = total_elems;
    if (row_count >= 0) {
        const size_t stride = (m.shape.size() >= 2) ? static_cast<size_t>(m.shape[1]) : 1u;
        start_elem = static_cast<size_t>(row_start) * stride;
        count_elems = static_cast<size_t>(row_count) * stride;
    }
    std::vector<float> h_f32(count_elems);
    if (m.dtype == "F32") {
        st.pread_nocache_slice(resolved, start_elem * 4u, h_f32.data(), count_elems * 4u);
    } else if (m.dtype == "BF16") {
        std::vector<uint16_t> tmp(count_elems);
        st.pread_nocache_slice(resolved, start_elem * 2u, tmp.data(), count_elems * 2u);
        for (size_t i = 0; i < count_elems; ++i) h_f32[i] = hy4_bf16_bits_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("Hy4Flash unsupported dtype for F32 upload (" + resolved + "): " + m.dtype);
    }
    auto* d_ptr = static_cast<float*>(gpu_alloc(count_elems * sizeof(float)));
    hy4_cuda_check(cudaMemcpy(d_ptr, h_f32.data(), count_elems * sizeof(float), cudaMemcpyHostToDevice), "upload_f32");
    return d_ptr;
}

Hy4FlashLinearWeight Hy4FlashModel::upload_fitq2_linear(const std::string& name, int rows, int cols) {
    const auto& rec = hy4_fitq2::require_record(fitq2_archive->manifest(), name);
    const std::vector<int64_t> shape = {rows, cols};
    if (rec.shape != shape || rec.rot_out != 1u) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: unexpected geometry for tensor " + name);
    }
    const uint32_t code = fitq2::code_idx_from_id(rec.code_id);
    const auto& desc = fitq2::FITQ2_CODE_TABLE[code];
    std::vector<uint32_t> streams(fitq2::packed_stream_bytes(desc, static_cast<size_t>(rows), static_cast<size_t>(cols)) / 4u);
    if (fitq2_archive->part_bytes(name, "streams") != streams.size() * 4u) {
        throw std::runtime_error("Hy4Flash FITQ 2.0: unexpected stream size for tensor " + name);
    }
    fitq2_archive->read_part(name, "streams", streams.data(), streams.size() * 4u);
    std::vector<uint16_t> scales(static_cast<size_t>(rows));
    fitq2_archive->read_srow_as_f16(name, scales.data(), scales.size());
    const auto upload = [this](const auto& src) {
        const size_t bytes = src.size() * sizeof(src[0]);
        void* dst = gpu_alloc(bytes);
        hy4_cuda_check(cudaMemcpy(dst, src.data(), bytes, cudaMemcpyHostToDevice), "upload_fitq2_linear");
        return dst;
    };
    Hy4FlashLinearWeight out;
    out.rows = rows;
    out.cols = cols;
    out.fitq2_streams = static_cast<uint32_t*>(upload(streams));
    out.fitq2_srow = static_cast<uint16_t*>(upload(scales));
    out.fitq2_code_idx = code;
    out.fitq2_rot_in = rec.rot_in;
    out.fitq2_unit = fitq2::effective_unit(rec, desc);
    out.fitq2_centre = desc.centre;
    if (rec.rot_in > 1u) {
        uint32_t*& table = fitq2_sign_tables[rec.sign_in];
        if (table == nullptr) {
            std::vector<uint32_t> bits(static_cast<size_t>(cols) / 32u);
            fitq2_archive->read_part(rec.sign_in, "bits", bits.data(), bits.size() * 4u);
            table = static_cast<uint32_t*>(upload(bits));
        }
        out.fitq2_in_signs = table;
    }
    return out;
}

Hy4FlashLinearWeight Hy4FlashModel::upload_linear(
    const SafetensorsFile& st,
    const std::string& base_name,
    int total_rows,
    int total_cols,
    int row_start,
    int local_rows,
    int col_start,
    int local_cols) {
    if (fitq2_archive != nullptr &&
        hy4_fitq2::require_record(fitq2_archive->manifest(), base_name + ".weight").kind == fitq2::Fitq2Kind::Packed) {
        if (local_rows != total_rows || local_cols != total_cols) {
            throw std::runtime_error("Hy4Flash: FITQ 2.0 tensors cannot be split across ranks: " + base_name);
        }
        return upload_fitq2_linear(base_name + ".weight", total_rows, total_cols);
    }
    Hy4FlashLinearWeight out;
    out.rows = local_rows;
    out.cols = local_cols;
    const std::string w_name = hy4_resolve_name(st, base_name + ".weight");
    if (w_name.empty()) {
        throw std::runtime_error("Hy4Flash missing linear weight: " + base_name + ".weight");
    }
    const TensorMeta& wm = st.info(w_name);
    if (wm.dtype == "F8_E4M3") {
        const std::string s_name = hy4_resolve_name(st, base_name + ".weight_scale");
        if (s_name.empty()) {
            throw std::runtime_error("Hy4Flash missing FP8 weight_scale: " + base_name + ".weight_scale");
        }
        out.fp8_block_r = cfg.ct_fp8_block_rows;
        out.fp8_block_c = cfg.ct_fp8_block_cols;
        const size_t n_w = static_cast<size_t>(local_rows) * static_cast<size_t>(local_cols);
        std::vector<uint8_t> h_w(n_w);
        if (col_start == 0 && local_cols == total_cols) {
            st.pread_nocache_slice(w_name, static_cast<size_t>(row_start) * total_cols, h_w.data(), n_w);
        } else {
            for (int r = 0; r < local_rows; ++r) {
                const size_t off = static_cast<size_t>(row_start + r) * total_cols + static_cast<size_t>(col_start);
                st.pread_nocache_slice(w_name, off, h_w.data() + static_cast<size_t>(r) * local_cols, static_cast<size_t>(local_cols));
            }
        }
        out.fp8_w = static_cast<uint8_t*>(gpu_alloc(n_w));
        hy4_cuda_check(cudaMemcpy(out.fp8_w, h_w.data(), n_w, cudaMemcpyHostToDevice), "upload_fp8_w");

        const int total_sr = (total_rows + out.fp8_block_r - 1) / out.fp8_block_r;
        const int total_sc = (total_cols + out.fp8_block_c - 1) / out.fp8_block_c;
        const int sr_start = row_start / out.fp8_block_r;
        const int sc_start = col_start / out.fp8_block_c;
        const int local_sr = (local_rows + out.fp8_block_r - 1) / out.fp8_block_r;
        const int local_sc = (local_cols + out.fp8_block_c - 1) / out.fp8_block_c;
        const TensorMeta& sm = st.info(s_name);
        std::vector<uint16_t> h_s(static_cast<size_t>(local_sr) * static_cast<size_t>(local_sc));
        if (sm.dtype == "BF16") {
            for (int sr = 0; sr < local_sr; ++sr) {
                const size_t off = (static_cast<size_t>(sr_start + sr) * total_sc + static_cast<size_t>(sc_start)) * 2u;
                st.pread_nocache_slice(s_name, off, h_s.data() + static_cast<size_t>(sr) * local_sc, static_cast<size_t>(local_sc) * 2u);
            }
        } else if (sm.dtype == "F32") {
            std::vector<float> tmp(static_cast<size_t>(local_sc));
            for (int sr = 0; sr < local_sr; ++sr) {
                const size_t off = (static_cast<size_t>(sr_start + sr) * total_sc + static_cast<size_t>(sc_start)) * 4u;
                st.pread_nocache_slice(s_name, off, tmp.data(), static_cast<size_t>(local_sc) * 4u);
                for (int sc = 0; sc < local_sc; ++sc) {
                    h_s[static_cast<size_t>(sr) * local_sc + sc] = hy4_f32_to_bf16_bits(tmp[static_cast<size_t>(sc)]);
                }
            }
        } else {
            throw std::runtime_error("Hy4Flash unsupported FP8 scale dtype: " + sm.dtype);
        }
        (void)total_sr;
        out.fp8_scale = static_cast<__nv_bfloat16*>(gpu_alloc(h_s.size() * sizeof(__nv_bfloat16)));
        hy4_cuda_check(cudaMemcpy(out.fp8_scale, h_s.data(), h_s.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_fp8_s");
        return out;
    }

    const size_t n_elems = static_cast<size_t>(local_rows) * static_cast<size_t>(local_cols);
    std::vector<uint16_t> h_bf16(n_elems);
    if (wm.dtype == "BF16") {
        if (col_start == 0 && local_cols == total_cols) {
            st.pread_nocache_slice(w_name, static_cast<size_t>(row_start) * total_cols * 2u, h_bf16.data(), n_elems * 2u);
        } else {
            for (int r = 0; r < local_rows; ++r) {
                const size_t off = (static_cast<size_t>(row_start + r) * total_cols + static_cast<size_t>(col_start)) * 2u;
                st.pread_nocache_slice(w_name, off, h_bf16.data() + static_cast<size_t>(r) * local_cols, static_cast<size_t>(local_cols) * 2u);
            }
        }
    } else if (wm.dtype == "F32") {
        std::vector<float> tmp(static_cast<size_t>(local_cols));
        for (int r = 0; r < local_rows; ++r) {
            const size_t off = (static_cast<size_t>(row_start + r) * total_cols + static_cast<size_t>(col_start)) * 4u;
            st.pread_nocache_slice(w_name, off, tmp.data(), static_cast<size_t>(local_cols) * 4u);
            for (int c = 0; c < local_cols; ++c) {
                h_bf16[static_cast<size_t>(r) * local_cols + c] = hy4_f32_to_bf16_bits(tmp[static_cast<size_t>(c)]);
            }
        }
    } else {
        throw std::runtime_error("Hy4Flash unsupported linear dtype (" + w_name + "): " + wm.dtype);
    }
    out.bf16 = static_cast<__nv_bfloat16*>(gpu_alloc(n_elems * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(out.bf16, h_bf16.data(), n_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload_linear_bf16");
    return out;
}

void Hy4FlashModel::load_engram_int4_table(const SafetensorsFile& st, int layer_idx) {
    auto& eg = layers[static_cast<size_t>(layer_idx)].engram;
    const auto table = hy4_fitq2::engram_table(fitq2_archive->manifest(), cfg, layer_idx);
    const auto map_part = [&](const std::string& name, size_t bytes) {
        const std::string part = hy4_resolve_name(st, name);
        if (part.empty() || st.info(part).nbytes != bytes) {
            throw std::runtime_error("Hy4Flash FITQ 2.0: unexpected payload size for tensor " + name);
        }
        void* device = nullptr;
        auto* host = static_cast<uint8_t*>(host_pinned_alloc(bytes, &device));
        const size_t chunk = 64ULL << 20;
        for (size_t done = 0; done < bytes; done += chunk) {
            st.pread_nocache_slice(part, done, host + done, std::min(chunk, bytes - done));
        }
        return device;
    };
    const size_t rows = static_cast<size_t>(table.rows);
    eg.host_mapped = true;
    eg.int4_rows = static_cast<const uint8_t*>(map_part(table.qweight, rows * table.row_bytes));
    eg.int4_scales = static_cast<const uint16_t*>(map_part(table.scales, rows * sizeof(uint16_t)));
}

void Hy4FlashModel::load_engram_layer(const SafetensorsFile& st, int layer_idx, int engram_idx) {
    (void)engram_idx;
    if (std::getenv("WARPGRID_HY4_ENGRAM_OFF") != nullptr) return;
    const std::string pfx = "model.layers." + std::to_string(layer_idx) + ".engram_layer.";
    const std::string emb_name = hy4_resolve_name(st, pfx + "multi_head_embedding.embedding.weight");
    if (emb_name.empty() && fitq2_archive == nullptr) return;

    auto& eg = layers[static_cast<size_t>(layer_idx)].engram;
    eg.present = true;
    eg.layer_id_one_based = layer_idx + 1;
    eg.head_dim = cfg.engram_head_dim();
    const int total_heads = cfg.engram_total_heads();
    const int hc = cfg.hc_mult;
    const int H = cfg.hidden_size;

    const std::string lut_name = hy4_resolve_name(st, pfx + "lookup_table");
    if (!lut_name.empty() && engram_token_map.empty()) {
        const TensorMeta& lm = st.info(lut_name);
        const size_t n_tok = static_cast<size_t>(lm.nbytes / sizeof(int32_t));
        engram_token_map.resize(n_tok);
        st.pread_nocache_slice(lut_name, 0u, engram_token_map.data(), lm.nbytes);
        engram_pad_mapped = hy4_flash_ref::complete_engram_token_map(engram_token_map, cfg.engram_pad_id, cfg.vocab_size);
    }

    auto it = cfg.engram_layer_head_vocab_sizes.find(eg.layer_id_one_based);
    if (it == cfg.engram_layer_head_vocab_sizes.end()) {
        throw std::runtime_error("Hy4Flash missing engram_layer_head_vocab_sizes for layer " + std::to_string(eg.layer_id_one_based));
    }
    eg.primes.clear();
    eg.offsets.clear();
    int64_t running_off = 0;
    for (const auto& order_vec : it->second) {
        for (int64_t p : order_vec) {
            eg.primes.push_back(p);
            eg.offsets.push_back(running_off);
            running_off += p;
        }
    }
    if (static_cast<int>(eg.primes.size()) != total_heads) {
        throw std::runtime_error("Hy4Flash engram prime count mismatch");
    }
    eg.multipliers = hy4_flash_ref::engram_multipliers_for_map(
        cfg.engram_seed, eg.layer_id_one_based, cfg.engram_max_ngram_size, engram_token_map, cfg.vocab_size);

    auto hr = hy4_flash_ref::engram_head_range(eg.primes, tp_size, tp_rank);
    eg.head_start = hr.first;
    eg.head_end = hr.second;
    eg.local_heads = eg.head_end - eg.head_start;
    eg.vocab_start = eg.offsets[static_cast<size_t>(eg.head_start)];
    eg.vocab_end = (eg.head_end < total_heads) ? eg.offsets[static_cast<size_t>(eg.head_end)] : running_off;

    const bool int4_rows = fitq2_archive != nullptr;
    const std::string emb_dtype = int4_rows ? "I4" : st.info(emb_name).dtype;
    const char* env_bf16 = std::getenv("WARPGRID_HY4_ENGRAM_BF16");
    const bool keep_bf16 = (env_bf16 != nullptr && std::strcmp(env_bf16, "1") == 0);
    const bool quantize_bf16_to_fp8 = (emb_dtype == "BF16") && !keep_bf16;
    const size_t local_rows = static_cast<size_t>(eg.vocab_end - eg.vocab_start);
    eg.host_mapped = true;

    if (int4_rows) {
        load_engram_int4_table(st, layer_idx);
    } else if (quantize_bf16_to_fp8) {
        eg.fp8_table = true;
        const size_t fp8_bytes = local_rows * static_cast<size_t>(eg.head_dim);
        const size_t scale_bytes = local_rows * sizeof(uint16_t);
        eg.table_ptr = host_pinned_alloc(fp8_bytes, &eg.table_dev_ptr);
        void* scale_dev_raw = nullptr;
        eg.table_scale_host = host_pinned_alloc(scale_bytes, &scale_dev_raw);
        eg.table_scale_dev = static_cast<__nv_bfloat16*>(scale_dev_raw);

        const size_t row_bf16_bytes = static_cast<size_t>(eg.head_dim) * sizeof(uint16_t);
        const size_t target_chunk_bytes = 64ULL << 20;
        const size_t chunk_rows = std::max<size_t>(1u, target_chunk_bytes / row_bf16_bytes);
        const size_t buf_rows = std::min(local_rows, chunk_rows);
        std::vector<uint16_t> h_bf16_chunk(buf_rows * static_cast<size_t>(eg.head_dim));

        const unsigned hw = std::thread::hardware_concurrency();
        const size_t n_threads = std::min<size_t>(8u, std::max<size_t>(1u, hw > 0u ? hw : 4u));
        const size_t base_byte_off = static_cast<size_t>(eg.vocab_start) * row_bf16_bytes;
        auto* dst_fp8_base = static_cast<uint8_t*>(eg.table_ptr);
        auto* dst_scale_base = static_cast<uint16_t*>(eg.table_scale_host);

        for (size_t row_done = 0u; row_done < local_rows; row_done += buf_rows) {
            const size_t cur_rows = std::min(buf_rows, local_rows - row_done);
            st.pread_nocache_slice(
                emb_name, base_byte_off + row_done * row_bf16_bytes,
                h_bf16_chunk.data(), cur_rows * row_bf16_bytes);
            uint8_t* chunk_fp8 = dst_fp8_base + row_done * static_cast<size_t>(eg.head_dim);
            uint16_t* chunk_sc = dst_scale_base + row_done;
            if (n_threads <= 1u || cur_rows < 4096u) {
                hy4_flash_ref::engram_quantize_bf16_rows_to_fp8(
                    h_bf16_chunk.data(), cur_rows, eg.head_dim, chunk_fp8, chunk_sc);
            } else {
                const size_t workers = std::min(n_threads, cur_rows);
                std::vector<std::thread> pool;
                pool.reserve(workers - 1u);
                auto run_slice = [&](size_t t) {
                    const size_t r0 = (cur_rows * t) / workers;
                    const size_t r1 = (cur_rows * (t + 1u)) / workers;
                    hy4_flash_ref::engram_quantize_bf16_rows_to_fp8(
                        h_bf16_chunk.data() + r0 * static_cast<size_t>(eg.head_dim),
                        r1 - r0, eg.head_dim,
                        chunk_fp8 + r0 * static_cast<size_t>(eg.head_dim),
                        chunk_sc + r0);
                };
                for (size_t t = 1u; t < workers; ++t) pool.emplace_back(run_slice, t);
                run_slice(0u);
                for (auto& th : pool) th.join();
            }
        }
    } else {
        eg.fp8_table = (emb_dtype == "F8_E4M3");
        eg.table_scale_host = nullptr;
        eg.table_scale_dev = nullptr;
        const size_t elem_bytes = eg.fp8_table ? 1u : 2u;
        const size_t local_bytes = local_rows * static_cast<size_t>(eg.head_dim) * elem_bytes;
        eg.table_ptr = host_pinned_alloc(local_bytes, &eg.table_dev_ptr);

        const size_t base_byte_off = static_cast<size_t>(eg.vocab_start) * static_cast<size_t>(eg.head_dim) * elem_bytes;
        const size_t chunk_bytes = 64ULL << 20;
        for (size_t done = 0u; done < local_bytes; done += chunk_bytes) {
            const size_t cur = std::min(chunk_bytes, local_bytes - done);
            st.pread_nocache_slice(emb_name, base_byte_off + done, static_cast<uint8_t*>(eg.table_ptr) + done, cur);
        }

        if (eg.fp8_table) {
            const std::string scale_name = hy4_flash_ref::engram_resolve_fp8_scale_name(
                [&](const std::string& candidate) { return hy4_resolve_name(st, candidate); },
                pfx + "multi_head_embedding.embedding.weight");
            if (!scale_name.empty()) {
                const TensorMeta& sm = st.info(scale_name);
                (void)hy4_flash_ref::engram_fp8_scale_desc(
                    scale_name, sm.dtype, sm.shape, sm.nbytes, eg.vocab_start, eg.vocab_end);
                const size_t scale_bytes = local_rows * sizeof(uint16_t);
                void* scale_dev_raw = nullptr;
                eg.table_scale_host = host_pinned_alloc(scale_bytes, &scale_dev_raw);
                eg.table_scale_dev = static_cast<__nv_bfloat16*>(scale_dev_raw);
                hy4_flash_ref::engram_load_fp8_scales(
                    scale_name, sm.dtype, sm.shape, sm.nbytes, eg.vocab_start, eg.vocab_end,
                    static_cast<uint16_t*>(eg.table_scale_host),
                    [&](size_t off, void* dst, size_t n) { st.pread_nocache_slice(scale_name, off, dst, n); });
            }
        }
    }

    const int local_cols = eg.local_heads * eg.head_dim;
    const int total_cols = total_heads * eg.head_dim;
    const int col_start = eg.head_start * eg.head_dim;

    std::vector<uint16_t> h_ln(static_cast<size_t>(local_cols));
    for (int lh = 0; lh < eg.local_heads; ++lh) {
        const std::string n = hy4_resolve_name(st, pfx + "lookup_per_head_norms." + std::to_string(eg.head_start + lh) + ".weight");
        st.pread_nocache_slice(n, 0u, h_ln.data() + static_cast<size_t>(lh) * eg.head_dim, static_cast<size_t>(eg.head_dim) * 2u);
    }
    eg.lookup_norm_w = static_cast<__nv_bfloat16*>(gpu_alloc(h_ln.size() * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(eg.lookup_norm_w, h_ln.data(), h_ln.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_ln");

    const int n_proj = hc + 1;
    std::vector<uint16_t> h_pw(static_cast<size_t>(n_proj) * H * local_cols);
    std::vector<uint16_t> h_pb(static_cast<size_t>(n_proj) * H);
    for (int p = 0; p < n_proj; ++p) {
        const std::string wname = (p < hc)
            ? hy4_resolve_name(st, pfx + "key_projs." + std::to_string(p) + ".weight")
            : hy4_resolve_name(st, pfx + "value_proj.weight");
        const std::string bname = (p < hc)
            ? hy4_resolve_name(st, pfx + "key_projs." + std::to_string(p) + ".bias")
            : hy4_resolve_name(st, pfx + "value_proj.bias");
        for (int r = 0; r < H; ++r) {
            const size_t off = (static_cast<size_t>(r) * total_cols + static_cast<size_t>(col_start)) * 2u;
            st.pread_nocache_slice(
                wname, off,
                h_pw.data() + (static_cast<size_t>(p) * H + r) * local_cols,
                static_cast<size_t>(local_cols) * 2u);
        }
        st.pread_nocache_slice(bname, 0u, h_pb.data() + static_cast<size_t>(p) * H, static_cast<size_t>(H) * 2u);
    }
    eg.proj_w = static_cast<__nv_bfloat16*>(gpu_alloc(h_pw.size() * sizeof(__nv_bfloat16)));
    eg.proj_b = static_cast<__nv_bfloat16*>(gpu_alloc(h_pb.size() * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(eg.proj_w, h_pw.data(), h_pw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_pw");
    hy4_cuda_check(cudaMemcpy(eg.proj_b, h_pb.data(), h_pb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_pb");

    std::vector<uint16_t> h_kn(static_cast<size_t>(hc) * H);
    std::vector<uint16_t> h_qn(static_cast<size_t>(hc) * H);
    std::vector<uint16_t> h_sc(static_cast<size_t>(hc) * H);
    for (int c = 0; c < hc; ++c) {
        st.pread_nocache_slice(hy4_resolve_name(st, pfx + "norm_key." + std::to_string(c) + ".weight"), 0u, h_kn.data() + static_cast<size_t>(c) * H, static_cast<size_t>(H) * 2u);
        st.pread_nocache_slice(hy4_resolve_name(st, pfx + "norm_query." + std::to_string(c) + ".weight"), 0u, h_qn.data() + static_cast<size_t>(c) * H, static_cast<size_t>(H) * 2u);
        st.pread_nocache_slice(hy4_resolve_name(st, pfx + "unified_per_hc_scales." + std::to_string(c)), 0u, h_sc.data() + static_cast<size_t>(c) * H, static_cast<size_t>(H) * 2u);
    }
    eg.key_norm_w = static_cast<__nv_bfloat16*>(gpu_alloc(h_kn.size() * sizeof(__nv_bfloat16)));
    eg.query_norm_w = static_cast<__nv_bfloat16*>(gpu_alloc(h_qn.size() * sizeof(__nv_bfloat16)));
    eg.hc_scales = static_cast<__nv_bfloat16*>(gpu_alloc(h_sc.size() * sizeof(__nv_bfloat16)));
    hy4_cuda_check(cudaMemcpy(eg.key_norm_w, h_kn.data(), h_kn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_kn");
    hy4_cuda_check(cudaMemcpy(eg.query_norm_w, h_qn.data(), h_qn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_qn");
    hy4_cuda_check(cudaMemcpy(eg.hc_scales, h_sc.data(), h_sc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "eg_sc");
    eg.unified_pre_gamma = upload_bf16(st, pfx + "unified_pre_gamma");
    engram_enabled = true;
}

void Hy4FlashModel::allocate_runtime_buffers() {
    const int T = std::max(max_chunk, hy4_cuda::kHy4CudaPackedRows);
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_mult;
    const int max_local_heads = std::max(cfg.num_attention_heads, cfg.swa_num_attention_heads) / tp_size;
    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    const int max_inter_loc = std::max({cfg.intermediate_size, cfg.moe_intermediate_size, draft_k > 0 ? dfly.cfg.intermediate_size : 0}) / tp_size;
    const int max_groups = (max_seq_len + cfg.compressed_indexer_compress_ratio - 1) / cfg.compressed_indexer_compress_ratio;

    d_tokens = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * sizeof(int32_t)));
    d_pos = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_engram_hashes = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * cfg.engram_total_heads() * sizeof(int32_t)));
    const size_t R = static_cast<size_t>(hy4_cuda::kHy4CudaPackedRows);
    const size_t n_eg_layers = std::max<size_t>(1u, cfg.engram_layer_ids.size());
    d_engram_hashes_all = static_cast<int32_t*>(gpu_alloc(n_eg_layers * R * cfg.engram_total_heads() * sizeof(int32_t)));
    h_pinned_tok_pos = static_cast<int32_t*>(host_pinned_alloc(4u * sizeof(int32_t), nullptr));
    h_pinned_eg_hashes = static_cast<int32_t*>(host_pinned_alloc(n_eg_layers * R * cfg.engram_total_heads() * sizeof(int32_t), nullptr));
    h_pinned_argmax_val = static_cast<float*>(host_pinned_alloc(sizeof(float), nullptr));
    h_pinned_argmax_idx = static_cast<int32_t*>(host_pinned_alloc(sizeof(int32_t), nullptr));
    h_pinned_rdma_abort = static_cast<uint32_t*>(host_pinned_alloc(sizeof(uint32_t), nullptr));
    *h_pinned_rdma_abort = 0u;
    decode_graphs.assign(static_cast<size_t>(max_slots), nullptr);
    decode_graph_warmed.assign(static_cast<size_t>(max_slots), false);
    d_hc_res = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * hc * H * sizeof(__nv_bfloat16)));
    d_hc_post = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * hc * sizeof(float)));
    const size_t ihc_partial_blocks = std::max<size_t>(64u, static_cast<size_t>((((hc * H) >> 3) + 31) / 32));
    d_ihc_partial = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * ihc_partial_blocks * 16u * sizeof(float)));
    hy4_cuda_check(cudaMemset(d_ihc_partial, 0, static_cast<size_t>(T) * ihc_partial_blocks * 16u * sizeof(float)), "ihc_partial_zero");
    d_moe_uniq_n = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_moe_uniq_e = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(kHy4MoeDedupPairs) * sizeof(int32_t)));
    d_moe_uniq_cnt = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(kHy4MoeDedupPairs) * sizeof(int32_t)));
    d_moe_uniq_tk = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(kHy4MoeDedupPairs) * hy4_cuda::kHy4MaxShareRows * sizeof(int32_t)));
    d_h = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_norm = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_engram_x = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.engram_total_heads() * cfg.engram_head_dim() * sizeof(__nv_bfloat16)));
    d_engram_proj = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * (hc + 1) * H * sizeof(__nv_bfloat16)));

    d_q_a = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.q_lora_rank * sizeof(__nv_bfloat16)));
    d_q_a_norm = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.q_lora_rank * sizeof(__nv_bfloat16)));
    d_q_b = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * qk_dim * sizeof(__nv_bfloat16)));
    d_kv_a = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * kv_stride * sizeof(__nv_bfloat16)));
    d_q_mla = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * kv_stride * sizeof(__nv_bfloat16)));
    d_attn_lat = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * cfg.kv_lora_rank * sizeof(__nv_bfloat16)));
    d_attn_v = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * cfg.v_head_dim * sizeof(__nv_bfloat16)));
    d_attn_gate = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_local_heads * cfg.v_head_dim * sizeof(__nv_bfloat16)));
    d_attn_out = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));

    d_idx_q = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.compressed_indexer_num_attention_heads * cfg.compressed_indexer_head_dim * sizeof(__nv_bfloat16)));
    d_idx_k = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.compressed_indexer_head_dim * sizeof(__nv_bfloat16)));
    d_idx_w = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.compressed_indexer_num_attention_heads * sizeof(__nv_bfloat16)));
    d_idx_scores = static_cast<float*>(gpu_alloc(static_cast<size_t>(hy4_cuda::kIndexScoreRows) * std::max(1, max_groups) * sizeof(float)));
    d_idx_topk = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * cfg.compressed_indexer_candidate_topk * sizeof(int32_t)));

    d_mlp_gate = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter_loc * sizeof(__nv_bfloat16)));
    d_mlp_up = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter_loc * sizeof(__nv_bfloat16)));
    d_mlp_act = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * max_inter_loc * sizeof(__nv_bfloat16)));
    d_mlp_out = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    d_router_logits = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * cfg.n_routed_experts * sizeof(float)));
    d_moe_ids = static_cast<int32_t*>(gpu_alloc(static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(int32_t)));
    d_moe_wts = static_cast<float*>(gpu_alloc(static_cast<size_t>(T) * cfg.num_experts_per_tok * sizeof(float)));
    d_lat_in = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.routed_expert_hidden_size * sizeof(__nv_bfloat16)));
    d_lat_accum = static_cast<long long*>(gpu_alloc(static_cast<size_t>(T) * cfg.routed_expert_hidden_size * sizeof(long long)));
    d_lat_out = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.routed_expert_hidden_size * sizeof(__nv_bfloat16)));
    if (is_fitq2_model) allocate_fitq2_buffers();
    d_exp_act = is_fitq2_model ? nullptr : static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.num_experts_per_tok * cfg.moe_intermediate_size * sizeof(__nv_bfloat16)));
    d_shared_out = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16)));
    fp8_deq_elems = std::max(
        static_cast<size_t>(max_local_heads) * std::max(cfg.v_head_dim, qk_dim) * H, 2u * hy4_cuda::kSharedAttentionCells);
    d_fp8_deq = static_cast<__nv_bfloat16*>(gpu_alloc(fp8_deq_elems * sizeof(__nv_bfloat16)));
    if (!is_fitq2_model) {
        const size_t max_pairs = static_cast<size_t>(T) * cfg.num_experts_per_tok;
        d_moe_perm_tok = static_cast<int32_t*>(gpu_alloc(max_pairs * sizeof(int32_t)));
        d_moe_perm_wt = static_cast<float*>(gpu_alloc(max_pairs * sizeof(float)));
        d_moe_x_grouped = static_cast<__nv_bfloat16*>(gpu_alloc(max_pairs * cfg.routed_expert_hidden_size * sizeof(__nv_bfloat16)));
        d_moe_gu_scratch = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * 2 * cfg.moe_intermediate_size * sizeof(__nv_bfloat16)));
        d_moe_act_scratch = static_cast<__nv_bfloat16*>(gpu_alloc(static_cast<size_t>(T) * cfg.moe_intermediate_size * sizeof(__nv_bfloat16)));
        d_moe_y_grouped = static_cast<__nv_bfloat16*>(gpu_alloc(max_pairs * cfg.routed_expert_hidden_size * sizeof(__nv_bfloat16)));
    }

    d_logits_local = static_cast<float*>(gpu_alloc(static_cast<size_t>(vocab_count_loc) * sizeof(float)));
    d_logits = static_cast<float*>(gpu_alloc(static_cast<size_t>(cfg.vocab_size) * sizeof(float)));
    d_argmax = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));

    layer_kv_cap.resize(static_cast<size_t>(cfg.num_hidden_layers), max_seq_len);
    int max_swa_cap = 0;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        layer_kv_cap[static_cast<size_t>(l)] = cfg.kv_cache_capacity(l, max_seq_len, max_chunk);
        if (cfg.is_swa_layer(l)) max_swa_cap = std::max(max_swa_cap, layer_kv_cap[static_cast<size_t>(l)]);
    }
    idx_token_k_cap = cfg.idx_token_k_capacity(max_seq_len, max_chunk);
    const hy4_cuda::SharedAttentionShape shared{max_local_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim};
    const size_t shared_rows = static_cast<size_t>(hy4_cuda::padded_columns(
        std::max({max_swa_cap, cfg.compressed_indexer_candidate_topk + max_chunk, hy4_cuda::kMaxSharedColumns})));
    const size_t head_rows = static_cast<size_t>(hy4_cuda::kSharedAttentionRows) * static_cast<size_t>(max_local_heads);
    shared_buffers.queries = static_cast<__nv_bfloat16*>(gpu_alloc(head_rows * shared.stride() * sizeof(__nv_bfloat16)));
    shared_buffers.kv = static_cast<__nv_bfloat16*>(gpu_alloc(shared_rows * shared.stride() * sizeof(__nv_bfloat16)));
    shared_buffers.row_scale = static_cast<float*>(gpu_alloc(shared_rows * sizeof(float)));
    shared_buffers.scores = static_cast<float*>(gpu_alloc(hy4_cuda::kSharedAttentionCells * sizeof(float)));
    shared_buffers.high = d_fp8_deq;
    shared_buffers.low = d_fp8_deq + hy4_cuda::kSharedAttentionCells;
    shared_buffers.result = static_cast<float*>(gpu_alloc(head_rows * shared.rank * sizeof(float)));
    shared_buffers.cells = hy4_cuda::kSharedAttentionCells;
    shared_buffers.rows = hy4_cuda::kSharedAttentionRows;
    shared_buffers.kv_rows = static_cast<int>(shared_rows);

    if (cfg.use_compressed_indexer) {
        const hy4_cuda::SharedRowTables tables{hy4_cuda::kSharedBlockRows, (max_seq_len + 31) / 32, hy4_cuda::kMaxSharedColumns};
        const size_t blocks = (static_cast<size_t>(T) + tables.block_rows - 1u) / tables.block_rows;
        d_shared_marks = static_cast<uint32_t*>(gpu_alloc(blocks * tables.words * sizeof(uint32_t)));
        d_shared_before = static_cast<int32_t*>(gpu_alloc(blocks * tables.words * sizeof(int32_t)));
        d_shared_list = static_cast<int32_t*>(gpu_alloc(blocks * tables.max_columns * sizeof(int32_t)));
        d_shared_count = static_cast<int32_t*>(gpu_alloc(blocks * sizeof(int32_t)));
        d_shared_mask = static_cast<uint32_t*>(gpu_alloc(static_cast<size_t>(T) * tables.mask_words() * sizeof(uint32_t)));
        h_shared_count.resize(blocks);
    }

    slots.resize(static_cast<size_t>(max_slots));
    for (int s = 0; s < max_slots; ++s) {
        auto& sl = slots[static_cast<size_t>(s)];
        sl.kv_cache.resize(static_cast<size_t>(cfg.num_hidden_layers), nullptr);
        sl.kv_cache_fp8.resize(static_cast<size_t>(cfg.num_hidden_layers), nullptr);
        sl.kv_scale.resize(static_cast<size_t>(cfg.num_hidden_layers), nullptr);
        sl.idx_token_k_cache.resize(static_cast<size_t>(cfg.num_hidden_layers), nullptr);
        sl.idx_pool_k_cache.resize(static_cast<size_t>(cfg.num_hidden_layers), nullptr);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const size_t cap = static_cast<size_t>(layer_kv_cap[static_cast<size_t>(l)]);
            if (layer_uses_fp8_kv(l)) {
                sl.kv_cache_fp8[static_cast<size_t>(l)] = static_cast<uint8_t*>(
                    gpu_alloc(cap * kv_stride * sizeof(uint8_t)));
                sl.kv_scale[static_cast<size_t>(l)] = static_cast<float*>(
                    gpu_alloc(cap * 2u * sizeof(float)));
            } else {
                sl.kv_cache[static_cast<size_t>(l)] = static_cast<__nv_bfloat16*>(
                    gpu_alloc(cap * kv_stride * sizeof(__nv_bfloat16)));
            }
            if (!cfg.is_swa_layer(l)) {
                sl.idx_token_k_cache[static_cast<size_t>(l)] = static_cast<__nv_bfloat16*>(
                    gpu_alloc(static_cast<size_t>(idx_token_k_cap) * cfg.compressed_indexer_head_dim * sizeof(__nv_bfloat16)));
                sl.idx_pool_k_cache[static_cast<size_t>(l)] = static_cast<__nv_bfloat16*>(
                    gpu_alloc(static_cast<size_t>(std::max(1, max_groups)) * cfg.compressed_indexer_head_dim * sizeof(__nv_bfloat16)));
            }
        }
        sl.token_history.clear();
        sl.seq_len = 0;
    }

    static_assert(hy4_flash_batch::kMaxRows == hy4_cuda::kHy4MaxShareRows);
    auto upload_table = [&](auto member) {
        using VecT = std::remove_reference_t<decltype(slots[0].*member)>;
        using PtrT = typename VecT::value_type;
        std::vector<PtrT> table;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            for (const auto& sl : slots) table.push_back((sl.*member)[static_cast<size_t>(l)]);
        }
        const size_t bytes = table.size() * sizeof(PtrT);
        auto* dev = static_cast<PtrT*>(gpu_alloc(bytes));
        hy4_cuda_check(cudaMemcpy(dev, table.data(), bytes, cudaMemcpyHostToDevice), "slot_table_h2d");
        return dev;
    };
    d_kv_by_slot = upload_table(&Hy4FlashSlotState::kv_cache);
    d_kv_fp8_by_slot = upload_table(&Hy4FlashSlotState::kv_cache_fp8);
    d_kv_scale_by_slot = upload_table(&Hy4FlashSlotState::kv_scale);
    d_idx_token_k_by_slot = upload_table(&Hy4FlashSlotState::idx_token_k_cache);
    d_idx_pool_k_by_slot = upload_table(&Hy4FlashSlotState::idx_pool_k_cache);
    d_row_pos = static_cast<int32_t*>(gpu_alloc(R * sizeof(int32_t)));
    d_row_slot = static_cast<int32_t*>(gpu_alloc(R * sizeof(int32_t)));
    d_row_logits_local = static_cast<float*>(gpu_alloc(R * static_cast<size_t>(vocab_count_loc) * sizeof(float)));
    if (tp_size > 1) d_row_logits_all = static_cast<float*>(gpu_alloc(R * static_cast<size_t>(cfg.vocab_size) * sizeof(float)));
    d_row_max_vals = static_cast<float*>(gpu_alloc(R * sizeof(float)));
    d_row_argmax = static_cast<int32_t*>(gpu_alloc(R * sizeof(int32_t)));
    h_pinned_rows = static_cast<int32_t*>(host_pinned_alloc(3u * R * sizeof(int32_t), nullptr));
    h_pinned_row_vals = static_cast<float*>(host_pinned_alloc(R * sizeof(float), nullptr));
    h_pinned_row_idxs = static_cast<int32_t*>(host_pinned_alloc(R * sizeof(int32_t), nullptr));
    row_graphs.assign(R + 1u, nullptr);
    row_graph_warmed.assign(R + 1u, false);
    const size_t draft_graph_count = static_cast<size_t>(max_slots + 1) * 16u;
    draft_graphs.assign(draft_graph_count, nullptr);
    draft_graph_warmed.assign(draft_graph_count, false);
}

void Hy4FlashModel::allocate_fitq2_buffers() {
    const size_t T = static_cast<size_t>(std::max(max_chunk, hy4_cuda::kHy4CudaPackedRows));
    const size_t heads = static_cast<size_t>(std::max(cfg.num_attention_heads, cfg.swa_num_attention_heads));
    const size_t mla = heads * static_cast<size_t>(std::max(cfg.v_head_dim, cfg.qk_nope_head_dim + cfg.qk_rope_head_dim));
    const size_t inner = static_cast<size_t>(std::max(cfg.intermediate_size, dfly.cfg.intermediate_size));
    const size_t index = static_cast<size_t>(cfg.compressed_indexer_num_attention_heads) * static_cast<size_t>(cfg.compressed_indexer_head_dim);
    const size_t width = std::max({mla, inner, index, static_cast<size_t>(cfg.hidden_size), static_cast<size_t>(cfg.q_lora_rank),
                                   static_cast<size_t>(cfg.routed_expert_hidden_size), static_cast<size_t>(cfg.moe_intermediate_size)});
    d_fitq_x_rot = static_cast<float*>(gpu_alloc(T * width * sizeof(float)));
    d_fitq_y_tilde = static_cast<float*>(gpu_alloc(T * width * sizeof(float)));
    const size_t pairs = T * static_cast<size_t>(cfg.num_experts_per_tok);
    const size_t latent = static_cast<size_t>(cfg.routed_expert_hidden_size);
    const size_t inter = static_cast<size_t>(cfg.moe_intermediate_size);
    fitq2_moe_scratch.x_rot = static_cast<float*>(gpu_alloc(T * latent * sizeof(float)));
    const size_t tiled_pairs = std::min<size_t>(T, hy4_cuda::kFitq2MoeSmallRows) * static_cast<size_t>(cfg.num_experts_per_tok);
    fitq2_moe_scratch.gate_up = static_cast<float*>(gpu_alloc(tiled_pairs * 2u * inter * sizeof(float)));
    fitq2_moe_scratch.act_rot = static_cast<float*>(gpu_alloc(pairs * inter * sizeof(float)));
    fitq2_moe_scratch.down = static_cast<float*>(gpu_alloc(pairs * latent * sizeof(float)));
}

void Hy4FlashModel::load_weights(const std::string& model_path) {
    SafetensorsFile st;
    st.open_dir(model_path);
    if (fitq2_archive != nullptr) check_fitq2_payloads(st);

    const std::vector<const SafetensorsFile*> archive_files = hy4_archive_files(fitq2_archive);
    const auto release_pages = [&] {
        for (const SafetensorsFile* file : archive_files) file->evict_pages();
        st.evict_pages();
    };

    embed_w = upload_bf16(st, "model.embed_tokens.weight");
    hc_head_fn = upload_f32(st, "model.hc_head.hc_head_fn");
    hc_head_scale = upload_f32(st, "model.hc_head.hc_head_scale");
    hc_head_base = upload_f32(st, "model.hc_head.hc_head_base");
    final_norm_w = upload_bf16(st, "model.norm.weight");
    lm_head_w = upload_linear(st, "lm_head", cfg.vocab_size, cfg.hidden_size, vocab_start_loc, vocab_count_loc, 0, cfg.hidden_size);

    layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    const int H = cfg.hidden_size;
    const int qk_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim;
    const int kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    const int kv_b_per_head = cfg.qk_nope_head_dim + cfg.v_head_dim;

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[static_cast<size_t>(l)];
        const std::string pfx = "model.layers." + std::to_string(l) + ".";
        lw.is_swa = cfg.is_swa_layer(l);
        lw.is_dense = cfg.is_dense_layer(l);
        lw.num_heads = cfg.heads_for_layer(l);
        lw.local_heads = lw.num_heads / tp_size;
        lw.head_start = tp_rank * lw.local_heads;

        lw.hc_attn.hc_fn = upload_f32(st, pfx + "hc_attn_layer.hc_pre.hc_fn");
        lw.hc_attn.hc_scale = upload_f32(st, pfx + "hc_attn_layer.hc_pre.hc_scale");
        lw.hc_attn.hc_base = upload_f32(st, pfx + "hc_attn_layer.hc_pre.hc_base");
        lw.hc_mlp.hc_fn = upload_f32(st, pfx + "hc_mlp_layer.hc_pre.hc_fn");
        lw.hc_mlp.hc_scale = upload_f32(st, pfx + "hc_mlp_layer.hc_pre.hc_scale");
        lw.hc_mlp.hc_base = upload_f32(st, pfx + "hc_mlp_layer.hc_pre.hc_base");

        lw.input_layernorm = upload_bf16(st, pfx + "input_layernorm.weight");
        lw.post_attention_layernorm = upload_bf16(st, pfx + "post_attention_layernorm.weight");

        lw.q_a_proj = upload_linear(st, pfx + "self_attn.q_a_proj", cfg.q_lora_rank, H, 0, cfg.q_lora_rank, 0, H);
        lw.q_a_layernorm = upload_bf16(st, pfx + "self_attn.q_a_layernorm.weight");
        lw.q_b_proj = upload_linear(
            st, pfx + "self_attn.q_b_proj",
            lw.num_heads * qk_dim, cfg.q_lora_rank,
            lw.head_start * qk_dim, lw.local_heads * qk_dim, 0, cfg.q_lora_rank);
        lw.kv_a_proj_with_mqa = upload_linear(st, pfx + "self_attn.kv_a_proj_with_mqa", kv_stride, H, 0, kv_stride, 0, H);
        lw.kv_a_layernorm = upload_bf16(st, pfx + "self_attn.kv_a_layernorm.weight");
        lw.kv_b_proj = upload_bf16(
            st, pfx + "self_attn.kv_b_proj.weight",
            lw.head_start * kv_b_per_head, lw.local_heads * kv_b_per_head, cfg.kv_lora_rank);
        if (cfg.gated_mla) {
            lw.linear_gate = upload_linear(
                st, pfx + "self_attn.linear_gate",
                lw.num_heads * cfg.v_head_dim, H,
                lw.head_start * cfg.v_head_dim, lw.local_heads * cfg.v_head_dim, 0, H);
        }
        lw.o_proj = upload_linear(
            st, pfx + "self_attn.o_proj",
            H, lw.num_heads * cfg.v_head_dim,
            0, H, lw.head_start * cfg.v_head_dim, lw.local_heads * cfg.v_head_dim);
        if (cfg.sandwich_norm && !cfg.dsa_skip_attn_post_norm) {
            lw.post_proj_norm = upload_bf16(st, pfx + "self_attn.post_proj_norm.weight");
        }
        if (cfg.learnable_sink) {
            lw.learnable_sink = upload_f32(st, pfx + "self_attn.learnable_sink_param", lw.head_start, lw.local_heads);
        }

        if (!lw.is_swa && cfg.use_compressed_indexer) {
            const std::string ipfx = pfx + "self_attn.compressed_indexer.";
            lw.idx_q_proj = upload_linear(st, ipfx + "query_projection", cfg.compressed_indexer_num_attention_heads * cfg.compressed_indexer_head_dim, cfg.q_lora_rank, 0, cfg.compressed_indexer_num_attention_heads * cfg.compressed_indexer_head_dim, 0, cfg.q_lora_rank);
            lw.idx_head_w_proj = upload_linear(st, ipfx + "head_weight_projection", cfg.compressed_indexer_num_attention_heads, H, 0, cfg.compressed_indexer_num_attention_heads, 0, H);
            lw.idx_token_k_proj = upload_linear(st, ipfx + "token_key_projection", cfg.compressed_indexer_head_dim, H, 0, cfg.compressed_indexer_head_dim, 0, H);
            lw.idx_token_k_norm = upload_bf16(st, ipfx + "token_key_norm.weight");
            lw.idx_kv_proj = upload_f32(st, ipfx + "key_value_projection.weight");
            lw.idx_kg_proj = upload_f32(st, ipfx + "key_gate_projection.weight");
            lw.idx_ape = upload_f32(st, ipfx + "intra_group_ape");
            lw.idx_key_norm = upload_f32(st, ipfx + "key_norm.weight");
        }

        if (lw.is_dense) {
            const int inter_loc = cfg.intermediate_size / tp_size;
            const int inter_start = tp_rank * inter_loc;
            lw.dense_gate_proj = upload_linear(st, pfx + "mlp.gate_proj", cfg.intermediate_size, H, inter_start, inter_loc, 0, H);
            lw.dense_up_proj = upload_linear(st, pfx + "mlp.up_proj", cfg.intermediate_size, H, inter_start, inter_loc, 0, H);
            lw.dense_down_proj = upload_linear(st, pfx + "mlp.down_proj", H, cfg.intermediate_size, 0, H, inter_start, inter_loc);
            lw.post_fc2_norm = upload_bf16(st, pfx + "mlp.post_fc2_norm.weight");
        } else {
            lw.moe_gate_w = upload_bf16(st, pfx + "mlp.gate.weight");
            if (cfg.moe_router_enable_expert_bias) {
                lw.moe_e_score_bias = upload_f32(st, pfx + "mlp.gate.e_score_correction_bias");
            }
            lw.routed_down_proj = upload_linear(st, pfx + "mlp.routed_expert_down_proj", cfg.routed_expert_hidden_size, H, 0, cfg.routed_expert_hidden_size, 0, H);
            lw.routed_up_proj = upload_linear(st, pfx + "mlp.routed_expert_up_proj", H, cfg.routed_expert_hidden_size, 0, H, 0, cfg.routed_expert_hidden_size);
            const int sh_loc = cfg.moe_intermediate_size / tp_size;
            const int sh_start = tp_rank * sh_loc;
            lw.shared_gate_proj = upload_linear(st, pfx + "mlp.shared_experts.gate_proj", cfg.moe_intermediate_size, H, sh_start, sh_loc, 0, H);
            lw.shared_up_proj = upload_linear(st, pfx + "mlp.shared_experts.up_proj", cfg.moe_intermediate_size, H, sh_start, sh_loc, 0, H);
            lw.shared_down_proj = upload_linear(st, pfx + "mlp.shared_experts.down_proj", H, cfg.moe_intermediate_size, 0, H, sh_start, sh_loc);
            lw.combine_output_norm = upload_bf16(st, pfx + "mlp.combine_output_norm.weight");

            const std::string gu_p = hy4_resolve_name(st, pfx + "mlp.experts.gate_up_proj_packed");
            if (fitq2_archive != nullptr) {
                hy4_cuda::load_fitq2_moe_layer(*fitq2_archive, cfg, l, lw.fitq2_moe, &weight_arena);
            } else if (!gu_p.empty()) {
                const std::string gu_s = hy4_resolve_name(st, pfx + "mlp.experts.gate_up_proj_scale");
                const std::string dn_p = hy4_resolve_name(st, pfx + "mlp.experts.down_proj_packed");
                const std::string dn_s = hy4_resolve_name(st, pfx + "mlp.experts.down_proj_scale");
                const auto gu_bank = ct_int4::CtInt4ExpertBankDesc::from_shapes(
                    st.info(gu_p).shape, st.info(gu_s).shape, cfg.ct_int4_group_size);
                const auto dn_bank = ct_int4::CtInt4ExpertBankDesc::from_shapes(
                    st.info(dn_p).shape, st.info(dn_s).shape, cfg.ct_int4_group_size);
                const size_t gu_w_per_e = gu_bank.per_expert.packed_bytes();
                const size_t gu_s_per_e = gu_bank.per_expert.scale_bf16_bytes();
                const size_t dn_w_per_e = dn_bank.per_expert.packed_bytes();
                const size_t dn_s_per_e = dn_bank.per_expert.scale_bf16_bytes();

                std::vector<uint8_t> buf;
                buf.resize(static_cast<size_t>(e_count) * gu_w_per_e);
                st.pread_nocache_slice(gu_p, static_cast<size_t>(e_start) * gu_w_per_e, buf.data(), buf.size());
                lw.ct_gate_up_packed = static_cast<uint32_t*>(gpu_alloc(buf.size()));
                hy4_cuda_check(cudaMemcpy(lw.ct_gate_up_packed, buf.data(), buf.size(), cudaMemcpyHostToDevice), "ct_gu_p");

                buf.resize(static_cast<size_t>(e_count) * gu_s_per_e);
                st.pread_nocache_slice(gu_s, static_cast<size_t>(e_start) * gu_s_per_e, buf.data(), buf.size());
                lw.ct_gate_up_scale = static_cast<__nv_bfloat16*>(gpu_alloc(buf.size()));
                hy4_cuda_check(cudaMemcpy(lw.ct_gate_up_scale, buf.data(), buf.size(), cudaMemcpyHostToDevice), "ct_gu_s");

                buf.resize(static_cast<size_t>(e_count) * dn_w_per_e);
                st.pread_nocache_slice(dn_p, static_cast<size_t>(e_start) * dn_w_per_e, buf.data(), buf.size());
                lw.ct_down_packed = static_cast<uint32_t*>(gpu_alloc(buf.size()));
                hy4_cuda_check(cudaMemcpy(lw.ct_down_packed, buf.data(), buf.size(), cudaMemcpyHostToDevice), "ct_dn_p");

                buf.resize(static_cast<size_t>(e_count) * dn_s_per_e);
                st.pread_nocache_slice(dn_s, static_cast<size_t>(e_start) * dn_s_per_e, buf.data(), buf.size());
                lw.ct_down_scale = static_cast<__nv_bfloat16*>(gpu_alloc(buf.size()));
                hy4_cuda_check(cudaMemcpy(lw.ct_down_scale, buf.data(), buf.size(), cudaMemcpyHostToDevice), "ct_dn_s");
                lw.has_packed_ct_int4_experts = true;
            } else {
                throw std::runtime_error("Hy4Flash: missing compressed-tensors INT4 packed experts in layer " + std::to_string(l));
            }
        }

        const int eg_idx = cfg.engram_index_for_layer(l);
        if (eg_idx >= 0) {
            load_engram_layer(st, l, eg_idx);
        }
        release_pages();
        if ((l + 1) % 7 == 0 || l + 1 == cfg.num_hidden_layers) {
            fprintf(stderr, "[hy4_flash rank=%d] loaded layer %d/%d\n", tp_rank, l + 1, cfg.num_hidden_layers);
        }
    }
}

void Hy4FlashModel::load(const std::string& model_path, int max_seq, int max_chunk_in, int n_slots) {
    if (std::exchange(load_started, true)) throw std::runtime_error("Hy4Flash: a model object loads only once");
    try {
        load_checkpoint(model_path, max_seq, max_chunk_in, n_slots);
    } catch (...) {
        release();
        throw;
    }
}

void Hy4FlashModel::load_checkpoint(const std::string& model_path, int max_seq, int max_chunk_in, int n_slots) {
    hy4_check_device();
    model_dir = model_path;
    cfg = Hy4FlashConfig::load(model_path);
    is_fitq2_model = cfg.quant_method == Hy4FlashQuantMethod::Fitq2;
    if (is_fitq2_model && tp_size != 1) {
        throw std::runtime_error("Hy4Flash: FITQ 2.0 checkpoints run on one rank; tensor parallelism is not supported");
    }
    hy4_cuda::check_model_limits(cfg);
    max_seq_len = max_seq;
    max_chunk = std::max(1, max_chunk_in);
    if (draft_k > 0) {
        dfly.cfg = Hy4FlashDFlyConfig::load(model_path, cfg);
        if (dfly.cfg.enabled()) {
            const int max_k = dfly.cfg.max_speculative_tokens();
            if (draft_k > max_k) draft_k = max_k;
            const int min_spec_rows = std::max(dfly.cfg.query_width(draft_k), draft_k + 1);
            max_chunk = std::max(max_chunk, min_spec_rows);
        } else {
            fprintf(stderr, "[hy4_flash rank=%d] checkpoint has no DFly2.1 config; disabling --draft-k\n", tp_rank);
            draft_k = 0;
        }
    }
    max_batch_tokens = max_chunk;
    max_slots = std::max(1, n_slots);
    num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
    num_snapshots = 0;

    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
    }
    const DsEpPlan ep = DsEpPlan::make(cfg.n_routed_experts, tp_size, tp_rank);
    e_start = static_cast<int>(ep.e_start);
    e_count = static_cast<int>(ep.e_count);
    const DsEpPlan vp = DsEpPlan::make(cfg.vocab_size, tp_size, tp_rank);
    vocab_start_loc = static_cast<int>(vp.e_start);
    vocab_count_loc = static_cast<int>(vp.e_count);

    hy4_cuda_check(cudaStreamCreate(&stream), "stream_create");
    hy4_cublas_check(cublasCreate(&cublas), "cublas_create");
    hy4_cublas_check(cublasSetStream(cublas, stream), "cublas_set_stream");

    fitq2::Fitq2ModelArchive archive;
    if (is_fitq2_model) {
        archive.open(model_path);
        hy4_fitq2::validate_layout(archive.manifest(), cfg, draft_k > 0 ? dfly.cfg : Hy4FlashDFlyConfig{});
        fitq2_archive = &archive;
        quant_format = "fitq2";
    }
    struct ArchiveScope {
        const fitq2::Fitq2ModelArchive*& ref;
        ~ArchiveScope() { ref = nullptr; }
    } archive_scope{fitq2_archive};

    load_vision_config(model_path);
    if (is_fitq2_model) check_fitq2_memory(false);
    allocate_runtime_buffers();
    if (draft_k > 0 && dfly.cfg.enabled()) allocate_dfly_buffers();
    if (is_fitq2_model) {
        hy4_cuda_check(weight_arena.reserve(check_fitq2_memory(true) + kHy4ArenaExtraBytes), "weight_arena");
    }
    load_weights(model_path);
    load_vision();

    if (draft_k > 0 && dfly.cfg.enabled()) {
        load_dfly_weights(model_path);
    }

    if (tp_size > 1) {
        (void)tp_comm.ctrl.allreduce_and_u8(1u, tp_rank);
    }
    const double kv_total_gib =
        static_cast<double>(cfg.kv_cache_bytes_per_slot(max_seq_len, max_chunk, kv_fp8) * static_cast<size_t>(max_slots)) /
        (1024.0 * 1024.0 * 1024.0);
    int swa_cap = max_seq_len;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (cfg.is_swa_layer(l)) {
            swa_cap = layer_kv_cap[static_cast<size_t>(l)];
            break;
        }
    }
    fprintf(stderr,
            "[hy4_flash rank=%d/%d] ready: layers=%d hidden=%d experts=%d(local=%d) engram=%s kv=%s(swa_ring=%d idx_ring=%d slots=%d seq=%d total=%.2fGiB)\n",
            tp_rank, tp_size, cfg.num_hidden_layers, cfg.hidden_size, cfg.n_routed_experts, e_count,
            engram_enabled ? "on" : "off", kv_fp8 ? "fp8" : "bf16", swa_cap, idx_token_k_cap,
            max_slots, max_seq_len, kv_total_gib);
}

}
