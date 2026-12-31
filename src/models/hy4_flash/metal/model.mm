#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "fitq2_loader.hpp"
#include "models/hy4_flash/dfly_reference.hpp"
#include "models/hy4_flash/fitq2_layout.hpp"
#include "models/hy4_flash/metal/load_checks.hpp"
#include "models/hy4_flash/metal/model.hpp"
#include "models/hy4_flash/slot_state_format.hpp"
#include "hicache_policy.hpp"
#include "models/hy4_flash/reference.hpp"
#include "models/hy4_flash/vision.hpp"
#include "prefix_cache.hpp"
#include "sampling.hpp"
#ifdef WARPGRID_METAL_PRECOMPILED
#include "metal/kernels_metallib_embed.hpp"
#else
#include "metal/kernels_source_embed.hpp"
#endif
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace ink {

namespace {

constexpr int kMaxRows = hy4_metal::kMaxPackedRows;

constexpr int kKvStride = 576;
constexpr int kKvRank = 512;
constexpr int kSmallRows = 8;
constexpr int kGroupedMinRows = kMaxRows + 1;
constexpr int kTileRows = 32;
constexpr int kTileKeys = 64;
constexpr int kAttnRows = 64;
constexpr int kTileMaxKeys = 8192;
constexpr int kListKeys = 16384;
constexpr int kListGroups = 2;
constexpr uint32_t kKeyLists = 2;
constexpr int kScoreRows = 128;
constexpr int kGemmRows = 128;
constexpr size_t kHalfScratchElems = 32u << 20;
constexpr size_t kImageCacheEntries = 32;
constexpr float kEngramNormEps = 1.1920928955078125e-7f;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

struct RotParams { uint32_t M, D, block, has_signs, is_inv; };
struct DequantParams { uint32_t n0, chunk_n, N, K, code_id; float unit, centre; };
struct PackedGemmParams { uint32_t M, N, K, n0, n; float unit; uint32_t out_fp32; };
struct SmallLinearParams { uint32_t M, N, K; float unit, centre; uint32_t out_fp32; };
struct NcLinearParams { uint32_t M, N, K, out_fp32, use_f32_scale; float clamp_relu2_scale; };
struct NcArgmaxParams { uint32_t T, V; };
struct SizeParams { uint32_t n; };
struct NormParams { uint32_t T, H; float eps; };
struct EmbedParams { uint32_t T, hc, H, vocab; };
struct SpliceParams { uint32_t T, hc, H; };
struct IhcParams { uint32_t T, hc, H; float magnitude, hc_eps, norm_eps; };
struct EngramNormParams { uint32_t T, heads, D; float eps; };
struct EngramGateParams { uint32_t T, hc, H, heads; float eps; };
struct KvPrepParams { uint32_t T, kv_rank, rope_dim, kv_cap, rope_interleaved; float eps; };
struct AbsorbParams { uint32_t T, heads, qk_nope, rope_dim, v_dim, kv_rank, rope_interleaved; };
struct UnabsorbParams { uint32_t T, heads, qk_nope, v_dim, kv_rank, gated; };
struct SwaAttnParams { uint32_t T, heads, kv_rank, rope_dim, kv_cap, window; float softmax_scale; };
struct SparseAttnParams { uint32_t T, heads, kv_rank, rope_dim, kv_cap, sparse_k; float softmax_scale; };
struct AttnParams { uint32_t rows, heads, rank, stride, kv_cap, window, first_pos, masked, mask_words, group, span; float softmax_scale; };
struct KeyMaskParams { uint32_t rows, sparse_k, words, first_pos; };
struct KeyListParams { uint32_t rows, group, sparse_k, words, limit, heads, mask_words; };
struct IdxTokenParams { uint32_t T, D, token_cap; float eps; };
struct IdxPoolParams { uint32_t T, R, D, rope_dim, token_cap, max_groups; float eps; };
struct IdxRopeParams { uint32_t T, heads, D, rope_dim; };
struct IdxScoreParams { uint32_t T, heads, D, R, max_groups; };
struct IdxTopkParams { uint32_t T, R, candidate_topk, max_groups; };
struct RouteParams { uint32_t T, E, K, norm_topk; float scale; };
struct GroupSortParams { uint32_t T, K, E; };
struct MoeGuParams { uint32_t T, K_top, D, inter, dn_rot_in; float limit; };
struct MoeMidParams { uint32_t slots, inter, dn_rot_in; float limit; };
struct MoeFusedDnParams { uint32_t T, K_top, D, inter, dn_rot_out; };
struct GatherParams { uint32_t width, per_row; };
struct MoeGroupedParams { uint32_t T, K_top, E, K_in, N_out; };
struct MoeReduceParams { uint32_t T, K_top, D; };
struct MoeSumParams { uint32_t T, K_top, D, dn_rot_out; };
struct SwigluParams { uint32_t n; float limit; };
struct FusionPrepParams { uint32_t G, Q, H; float eps; };
struct FusionAddParams { uint32_t G, Q, H, fuse012; };
struct ReuseIndexParams { uint32_t Q, topk_len, local_window; int32_t anchor_pos; };
struct ReuseAttnParams { uint32_t Q, heads, kv_rank, rope_dim; int32_t anchor_pos; uint32_t reuse_k; float softmax_scale; };
struct LcPrepParams { uint32_t G, H, vocab; float eps; };
struct LcOutParams { uint32_t G, rank, vocab; float lc_scale; };
struct ConfidenceParams { uint32_t G, H, rank, with_lc; float bias, lc_scale; };
struct VitEmbedParams { uint32_t rows, cols, patch_dim, H, edge; };
struct VitNormParams { uint32_t n, H; float eps; };
struct VitLinearParams { uint32_t n, in, out; };
struct VitAttnParams { uint32_t n, heads, head_dim, first_query; };
struct VitGatherParams { uint32_t rows, cols, H, merge; float eps; };
struct VitRowsParams { uint32_t rows, cols, H; };

/** A Metal buffer with a byte offset. */
struct Buf {
    __unsafe_unretained id<MTLBuffer> b = nil;
    size_t off = 0;
    Buf(id<MTLBuffer> buffer, size_t offset = 0) : b(buffer), off(offset) {}
};

/** One packed FITQ 2.0 matrix `[N, K]` and the sign table of its rotated input. */
struct PackedLinear {
    id<MTLBuffer> streams = nil;
    id<MTLBuffer> srow = nil;
    id<MTLBuffer> signs = nil;
    uint32_t code = 0;
    float unit = 0.0f;
    float centre = 0.0f;
    int N = 0;
    int K = 0;
};

/** Gates of one hyper-connection site. */
struct HcWeights {
    id<MTLBuffer> fn = nil;
    id<MTLBuffer> scale = nil;
    id<MTLBuffer> base = nil;
};

/** Attention weights shared by decoder and draft layers. */
struct AttentionWeights {
    int heads = 0;
    id<MTLBuffer> input_norm = nil;
    id<MTLBuffer> mlp_norm = nil;
    PackedLinear q_a, q_b, kv_a, gate, o;
    id<MTLBuffer> q_a_norm = nil;
    id<MTLBuffer> kv_a_norm = nil;
    id<MTLBuffer> kv_b = nil;
    id<MTLBuffer> post_norm = nil;
    id<MTLBuffer> sink = nil;
};

/** Gate, up and down projections of one SwiGLU block. */
struct MlpWeights {
    PackedLinear gate, up, down;
};

/** Weights and memory-mapped hash table of one Engram layer. */
struct EngramWeights {
    bool present = false;
    int order = 0;
    const uint8_t* rows = nullptr;
    const uint8_t* scales = nullptr;
    int64_t row_count = 0;
    id<MTLBuffer> lookup_norm = nil;
    id<MTLBuffer> proj_w = nil;
    id<MTLBuffer> proj_b = nil;
    id<MTLBuffer> key_norm = nil;
    id<MTLBuffer> query_norm = nil;
    id<MTLBuffer> pre_gamma = nil;
    id<MTLBuffer> hc_scales = nil;
    std::vector<int64_t> primes;
    std::vector<int64_t> offsets;
    std::vector<int64_t> multipliers;
};

/** Weights and KV caches of one decoder layer. Caches hold all slots back to back. */
struct LayerWeights {
    bool swa = false;
    bool dense = false;
    int kv_cap = 0;
    int dfly_index = -1;
    HcWeights hc_attn, hc_mlp;
    AttentionWeights attn;
    EngramWeights engram;
    id<MTLBuffer> idx_q = nil, idx_head_w = nil, idx_token_k = nil, idx_token_norm = nil;
    id<MTLBuffer> idx_value = nil, idx_gate = nil, idx_ape = nil, idx_key_norm = nil;
    MlpWeights mlp;
    id<MTLBuffer> mlp_out_norm = nil;
    id<MTLBuffer> router = nil, router_bias = nil;
    PackedLinear routed_down, routed_up;
    id<MTLBuffer> expert_signs = nil, expert_descs = nil;
    id<MTLBuffer> gu_streams = nil, gu_srow = nil, dn_streams = nil, dn_srow = nil, dn_signs = nil;
    int gu_code = -1, dn_code = -1;
    id<MTLBuffer> kv = nil, kv_scale = nil, idx_ring = nil, idx_pool = nil;
};

/** Weights of the DFly2.1 drafter. */
struct DflyWeights {
    std::vector<AttentionWeights> attn;
    std::vector<MlpWeights> mlp;
    id<MTLBuffer> final_norm = nil;
    id<MTLBuffer> enorm = nil, hnorm = nil, eh_proj = nil, gate0 = nil, gate1 = nil, gate2 = nil;
    id<MTLBuffer> lc_gate = nil, lc_up = nil, lc_down = nil, lc_out = nil, lc_hidden_norm = nil, lc_embed_norm = nil;
    std::vector<float> lc_scale;
    id<MTLBuffer> conf_w = nil;
    float conf_bias = 0.0f;
};

/** BF16 weight and bias of one vision layer. */
struct Affine {
    id<MTLBuffer> w = nil;
    id<MTLBuffer> b = nil;
};

struct VitBlock {
    Affine norm1, norm2, q, k, v, o, fc1, fc2;
};

struct VitWeights {
    Affine patch, proj0, proj2;
    id<MTLBuffer> position = nil, norm = nil, newline = nil;
    std::vector<VitBlock> blocks;
};

/** Token history, draft context and image state of one slot. */
struct SlotState {
    std::vector<int32_t> history;
    int target_topk_len = 0;
    uint64_t run_id = 0;
    int run_row = 0;
    int run_head_row = 0;
    int run_len = 0;
    int run_pos = 0;
    std::vector<hy4_vision::ImageSpan> spans;
    hy4_vision::RopePositions rope;
    id<MTLBuffer> image_embeds = nil;
};

/** Consecutive rows of one slot in a forward pass. */
struct Segment {
    int slot = 0;
    int pos = 0;
    int len = 0;
    int row = 0;
};

}

struct Hy4FlashModel::Impl {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;
    id<MTLCommandBuffer> cb = nil;
    id<MTLComputeCommandEncoder> enc = nil;
    id residency = nil;
    std::vector<id<MTLCommandBuffer>> in_flight;
    std::vector<id<MTLBuffer>> resident;
    std::mutex alloc_mu;
    std::map<std::string, id<MTLComputePipelineState>> psos;
    std::map<std::string, id<MTLBuffer>> sign_tables;
    size_t allocated = 0;
    bool serial = false;
    bool profile = false;
    std::map<std::string, std::pair<double, int>> stage_ms;

    fitq2::Fitq2ModelArchive archive;
    Hy4FlashConfig cfg;
    Hy4FlashDFlyConfig dcfg;
    hy4_vision::VisionConfig vcfg;
    int max_seq = 0;
    int max_rows = 0;
    const std::vector<Segment>* pass = nullptr;
    int max_groups = 0;
    int token_cap = 0;
    int n_slots = 0;
    bool kv_fp8 = true;
    bool in_draft = false;
    bool dfly_loaded = false;
    bool vit_loaded = false;

    id<MTLBuffer> embed = nil, hc_head_fn = nil, hc_head_scale = nil, hc_head_base = nil, final_norm = nil;
    PackedLinear lm_head;
    std::vector<LayerWeights> layers;
    DflyWeights dfly;
    VitWeights vit;
    std::vector<int32_t> token_map;
    int32_t pad_mapped = 0;
    int engram_layers = 0;
    std::vector<SlotState> slots;
    std::deque<std::pair<uint64_t, id<MTLBuffer>>> image_cache;

    id<MTLBuffer> freq_sparse = nil, freq_swa = nil, axes = nil;
    id<MTLBuffer> b_tok = nil, b_pos = nil, b_slot = nil, b_thw = nil, b_group_thw = nil, b_image_rows = nil;
    id<MTLBuffer> b_hash = nil, b_eg_rows = nil, b_eg_norm = nil, b_eg_proj = nil;
    id<MTLBuffer> b_res = nil, b_post = nil, b_norm = nil, xr = nil, xr2 = nil;
    id<MTLBuffer> b_qa = nil, b_qan = nil, b_qb = nil, b_kva = nil, b_q = nil, b_lat = nil, b_gate = nil, b_v = nil;
    id<MTLBuffer> b_expert_in = nil;
    id<MTLBuffer> b_kv_rows = nil, b_key_mask = nil, b_key_bits = nil, b_key_rank = nil, b_key_list = nil, b_key_found = nil, b_key_single = nil;
    id<MTLBuffer> b_out = nil, b_idx_q = nil, b_idx_w = nil, b_idx_k = nil, b_scores = nil, b_topk = nil;
    id<MTLBuffer> b_mg = nil, b_mu = nil, b_ma = nil, b_shared = nil, b_router = nil, b_ids = nil, b_wts = nil;
    id<MTLBuffer> b_lat_in = nil, b_lat_out = nil, b_act_rot = nil, b_tilde = nil, b_dn_tilde = nil;
    id<MTLBuffer> b_off = nil, b_cnt = nil, b_sorted = nil, b_active = nil, b_moe_grids = nil, b_sk_part = nil, b_half = nil;
    size_t sk_slot = 0;
    id<MTLBuffer> b_final = nil, b_logits = nil, b_argmax = nil;
    std::vector<id<MTLBuffer>> b_dfly_topk, b_slot_topk;
    id<MTLBuffer> b_slot_hidden = nil;
    id<MTLBuffer> d_tok = nil, d_pos = nil, d_slot = nil, d_thw = nil, d_rows = nil, d_h = nil, d_norm = nil, d_comb = nil;
    id<MTLBuffer> d_fused = nil, d_kv = nil, d_reuse = nil, d_step = nil, d_prev = nil, d_low = nil, d_conf = nil, d_lc_gate_h = nil, d_lc_up_h = nil;
    uint64_t run_id = 0;
    int run_max_end = 0;
    std::vector<int32_t> hash_scratch;
    LayerSink layer_sink;

    ~Impl() {
        try {
            finish();
        } catch (const std::exception& e) {
            fprintf(stderr, "[hy4_flash metal] pending work failed at shutdown: %s\n", e.what());
        }
        if (@available(macOS 15.0, *)) {
            if (residency != nil) {
                id<MTLResidencySet> set = (id<MTLResidencySet>)residency;
                [queue removeResidencySet:set];
                [set endResidency];
            }
        }
    }

    void init_device() {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) throw std::runtime_error("Hy4Flash: no Metal device found");
        queue = [dev newCommandQueue];
        NSError* err = nil;
#ifdef WARPGRID_METAL_PRECOMPILED
        dispatch_data_t data = ink::metal::create_metallib_dispatch_data(
            kMetalLibZlibBytes, kMetalLibZlibLen, kMetalLibRawLen);
        lib = [dev newLibraryWithData:data error:&err];
#else
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) opts.languageVersion = MTLLanguageVersion4_0;
#endif
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        NSString* src = [[NSString alloc] initWithBytes:kMetalSourceBytes length:kMetalSourceLen encoding:NSUTF8StringEncoding];
        lib = [dev newLibraryWithSource:src options:opts error:&err];
#endif
        if (lib == nil) {
            throw std::runtime_error(std::string("Hy4Flash: failed to load the Metal library: ") +
                                     (err != nil ? err.localizedDescription.UTF8String : "unknown"));
        }
        serial = std::getenv("WARPGRID_HY4_SERIAL") != nullptr;
    }

    /** Returns a pipeline of an attention kernel over the full-attention KV cache, for the cache's number format. */
    id<MTLComputePipelineState> kv_pso(const char* name) { return pso(name, 0, kv_fp8 ? 0u : 1u); }

    /** Returns a pipeline. `code` selects a trellis code and `option` a KV format or a row count, as function constants. */
    id<MTLComputePipelineState> pso(const char* name, int code = -1, uint32_t option = 0) {
        const std::string key = code < 0 ? std::string(name) : std::string(name) + "#" + std::to_string(code) + "#" + std::to_string(option);
        const auto it = psos.find(key);
        if (it != psos.end()) return it->second;
        NSError* err = nil;
        NSString* ns = [NSString stringWithUTF8String:name];
        MTLFunctionConstantValues* values = [[MTLFunctionConstantValues alloc] init];
        if (code >= 0) {
            const uint32_t v = static_cast<uint32_t>(code);
            [values setConstantValue:&v type:MTLDataTypeUInt atIndex:20];
            [values setConstantValue:&v type:MTLDataTypeUInt atIndex:21];
            [values setConstantValue:&option type:MTLDataTypeUInt atIndex:22];
            [values setConstantValue:&option type:MTLDataTypeUInt atIndex:23];
        }
        id<MTLFunction> fn = [lib newFunctionWithName:ns constantValues:values error:&err];
        id<MTLComputePipelineState> p = fn != nil ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (p == nil) {
            throw std::runtime_error("Hy4Flash: cannot build Metal kernel " + key + ": " +
                                     (err != nil ? err.localizedDescription.UTF8String : "missing function"));
        }
        psos.emplace(key, p);
        return p;
    }

    id<MTLBuffer> alloc(size_t bytes, bool weight = false, bool keep_resident = true) {
        const size_t size = std::max<size_t>(bytes, 16u);
        const MTLResourceOptions options =
            MTLResourceStorageModeShared | (weight ? MTLResourceHazardTrackingModeUntracked : 0);
        id<MTLBuffer> b = [dev newBufferWithLength:size options:options];
        if (b == nil) throw std::runtime_error("Hy4Flash: Metal allocation of " + std::to_string(size) + " bytes failed");
        std::lock_guard<std::mutex> lock(alloc_mu);
        allocated += size;
        if (keep_resident) resident.push_back(b);
        return b;
    }

    template <typename V>
    id<MTLBuffer> upload(const std::vector<V>& v) {
        id<MTLBuffer> b = alloc(v.size() * sizeof(V), true);
        std::memcpy(b.contents, v.data(), v.size() * sizeof(V));
        return b;
    }

    void commit_residency() {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* d = [[MTLResidencySetDescriptor alloc] init];
            d.initialCapacity = resident.size();
            NSError* err = nil;
            id<MTLResidencySet> set = [dev newResidencySetWithDescriptor:d error:&err];
            if (set == nil) return;
            for (id<MTLBuffer> b : resident) [set addAllocation:b];
            [set commit];
            [set requestResidency];
            [queue addResidencySet:set];
            residency = set;
        }
    }

    void begin() {
        if (enc != nil) return;
        cb = [queue commandBufferWithUnretainedReferences];
        enc = [cb computeCommandEncoderWithDispatchType:serial ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent];
        [enc setThreadgroupMemoryLength:128u * sizeof(float) atIndex:0];
    }

    void commit() {
        if (enc == nil) return;
        [enc endEncoding];
        [cb commit];
        in_flight.push_back(cb);
        enc = nil;
        cb = nil;
    }

    void finish() {
        commit();
        std::string error;
        for (id<MTLCommandBuffer> c : in_flight) {
            [c waitUntilCompleted];
            if (c.status != MTLCommandBufferStatusCompleted && error.empty()) {
                error = c.error != nil ? c.error.localizedDescription.UTF8String : "unknown error";
            }
        }
        in_flight.clear();
        if (!error.empty()) throw std::runtime_error("Hy4Flash: Metal command buffer failed: " + error);
    }

    /** Drops commands that were not committed and waits for the others, so that a failed pass leaves no work behind. */
    void abandon() {
        if (enc != nil) [enc endEncoding];
        enc = nil;
        cb = nil;
        for (id<MTLCommandBuffer> c : in_flight) [c waitUntilCompleted];
        in_flight.clear();
    }

    void bar() {
        if (!serial) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    /** Ends a profiled stage. Without profiling it only orders the work before it against the work after it. */
    void stage(const char* name) {
        if (!profile) {
            bar();
            return;
        }
        id<MTLCommandBuffer> c = cb;
        finish();
        auto& s = stage_ms[name];
        s.first += (c.GPUEndTime - c.GPUStartTime) * 1e3;
        ++s.second;
        begin();
    }

    template <typename P>
    void run(id<MTLComputePipelineState> p, std::initializer_list<Buf> bufs, const P& params, MTLSize groups, size_t threads) {
        bind(p, bufs, params);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    /** Runs a kernel over the threadgroup counts that the GPU wrote to `groups`. */
    template <typename P>
    void run_indirect(id<MTLComputePipelineState> p, std::initializer_list<Buf> bufs, const P& params, Buf groups, size_t threads) {
        bind(p, bufs, params);
        [enc dispatchThreadgroupsWithIndirectBuffer:groups.b indirectBufferOffset:groups.off threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    }

    template <typename P>
    void bind(id<MTLComputePipelineState> p, std::initializer_list<Buf> bufs, const P& params) {
        [enc setComputePipelineState:p];
        NSUInteger i = 0;
        for (const Buf& b : bufs) [enc setBuffer:b.b offset:b.off atIndex:i++];
        [enc setBytes:&params length:sizeof(P) atIndex:i];
    }

    static MTLSize g(size_t x, size_t y = 1) { return MTLSizeMake(x, y, 1); }
    static uint32_t u(int v) { return static_cast<uint32_t>(v); }

    bool use_mpp_packed(int M) const noexcept {
        return in_draft && M > kSmallRows;
    }

    /** Rotates the input of a packed matrix to FP16 for prefill and matmul2d paths, or FP32 for small/MoE decode paths. */
    void rotate(id<MTLBuffer> signs, int M, int K, Buf x, id<MTLBuffer> out, bool force_f32 = false) {
        if (M > kMaxRows || (!force_f32 && use_mpp_packed(M))) {
            struct { uint32_t M, K; } size{u(M), u(K)};
            run(pso("hy4_rotate_half"), {x, signs, out}, size, g(K / 128, M), 32);
            return;
        }
        run(pso("fitq_fwht_rot_bf16_to_f32"), {x, signs, out}, RotParams{u(M), u(K), 128u, 1u, 0u}, g(K / 128, M), 32);
    }

    /** Multiplies `M` rotated rows by a packed matrix and writes BF16 or FP32 rows. Large batches add their own barriers. */
    void packed(const PackedLinear& w, int M, Buf x, Buf y, bool f32 = false) {
        const int code = static_cast<int>(w.code);
        const size_t N = static_cast<size_t>(w.N), K = static_cast<size_t>(w.K);
        if (M <= kMaxRows) {
            if (use_mpp_packed(M)) {
                const uint32_t S = (w.N <= 3072 && w.K >= 8192) ? 4u : 1u;
                if (S > 1u) {
                    const size_t slice = static_cast<size_t>(kMaxRows) * 8u * 3072u * sizeof(float);
                    const Buf part(b_sk_part, (sk_slot++ & 3u) * slice);
                    struct { uint32_t M, N, K, S; float unit, centre; uint32_t out_fp32; } sp{
                        u(M), u(w.N), u(w.K), S, w.unit, w.centre, f32 ? 1u : 0u};
                    run(pso("hy4_fitq2_linear_mpp_splitk_sc", code), {x, w.streams, part}, sp, g((N + 31u) / 32u, S), 128);
                    bar();
                    bind(pso("hy4_fitq2_linear_splitk_reduce"), {part, w.srow, y, y}, sp);
                    [enc dispatchThreads:MTLSizeMake(N, static_cast<size_t>(M), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    return;
                }
                run(pso("hy4_fitq2_linear_mpp_sc", code), {x, w.streams, w.srow, y, y},
                    SmallLinearParams{u(M), u(w.N), u(w.K), w.unit, w.centre, f32 ? 1u : 0u}, g((N + 31u) / 32u), 128);
                return;
            }
            const size_t elem = f32 ? sizeof(float) : sizeof(uint16_t);
            const bool use_sk = w.N % 64 == 0 && w.K >= 8192 && w.K > w.N * 2 && w.N <= 3072;
            for (int m = 0; m < M; m += kSmallRows) {
                const int rows = std::min(kSmallRows, M - m);
                const Buf out(y.b, y.off + static_cast<size_t>(m) * N * elem);
                if (use_sk) {
                    const uint32_t S = 8u;
                    const size_t slice = static_cast<size_t>(kMaxRows) * S * 3072u * sizeof(float);
                    const Buf part(b_sk_part, (sk_slot++ & 3u) * slice);
                    struct { uint32_t M, N, K, S; float unit, centre; uint32_t out_fp32; } sp{
                        u(rows), u(w.N), u(w.K), S, w.unit, w.centre, f32 ? 1u : 0u};
                    run(pso("hy4_fitq2_linear_small_splitk_sc", code, u(rows)),
                        {Buf(x.b, x.off + static_cast<size_t>(m) * K * sizeof(float)), w.streams, part}, sp,
                        g(N / 64u, S), 256);
                    bar();
                    bind(pso("hy4_fitq2_linear_splitk_reduce"), {part, w.srow, out, out}, sp);
                    [enc dispatchThreads:MTLSizeMake(N, static_cast<size_t>(rows), 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    continue;
                }
                run(pso("hy4_fitq2_linear_small_sc", code, u(rows)),
                    {Buf(x.b, x.off + static_cast<size_t>(m) * K * sizeof(float)), w.streams, w.srow, out, out},
                    SmallLinearParams{u(rows), u(w.N), u(w.K), w.unit, w.centre, f32 ? 1u : 0u}, g(N / 16), 256);
            }
            return;
        }
        const size_t step = std::min(N, std::max<size_t>(64u, (kHalfScratchElems / K) & ~static_cast<size_t>(63u)));
        for (size_t n0 = 0; n0 < N; n0 += step) {
            const uint32_t n = static_cast<uint32_t>(std::min(step, N - n0));
            bar();
            run(pso("fitq2_dequant_half_sc", code), {w.streams, w.srow, b_half},
                DequantParams{static_cast<uint32_t>(n0), n, u(w.N), u(w.K), w.code, w.unit, w.centre}, g(n / 16u, K / 16u), 32);
            bar();
            run(pso("hy4_packed_gemm_half"), {x, b_half, w.srow, y, y},
                PackedGemmParams{u(M), u(w.N), u(w.K), static_cast<uint32_t>(n0), n, w.unit, f32 ? 1u : 0u},
                g((n + 63u) / 64u, static_cast<size_t>((M + kGemmRows - 1) / kGemmRows)), 128);
        }
    }

    /** Multiplies `M` BF16 rows by a BF16 matrix `[N, K]`. Up to `kMaxRows` rows, a row gets the same bits for every `M`. */
    void dense(id<MTLBuffer> w, int M, int N, int K, Buf x, Buf y, bool f32 = false) {
        const NcLinearParams p{u(M), u(N), u(K), f32 ? 1u : 0u, 0u, 0.0f};
        if (M <= kMaxRows) {
            const size_t elem = f32 ? sizeof(float) : sizeof(uint16_t);
            for (int m = 0; m < M; m += kSmallRows) {
                const Buf in(x.b, x.off + static_cast<size_t>(m) * static_cast<size_t>(K) * 2u);
                const Buf out(y.b, y.off + static_cast<size_t>(m) * static_cast<size_t>(N) * elem);
                run(pso("nc_bf16_linear_small_t"), {in, w, out, out},
                    NcLinearParams{u(std::min(kSmallRows, M - m)), u(N), u(K), f32 ? 1u : 0u, 0u, 0.0f}, g((static_cast<size_t>(N) + 3u) / 4u), 128);
            }
        } else {
            run(pso("nc_bf16_gemm_mpp64"), {x, w, y, y}, p,
                g((static_cast<size_t>(N) + 63u) / 64u, (static_cast<size_t>(M) + 31u) / 32u), 128);
        }
    }

    void rmsnorm(int T, int D, float eps, Buf x, id<MTLBuffer> w, Buf y) {
        run(pso("hy4_rmsnorm_bf16"), {x, w, y}, NormParams{u(T), u(D), eps}, g(T), 256);
    }

    void swiglu(size_t n, id<MTLBuffer> gate, id<MTLBuffer> up, id<MTLBuffer> out) {
        run(pso("hy4_swiglu_bf16"), {gate, up, out}, SwigluParams{static_cast<uint32_t>(n), 0.0f}, g((n + 255u) / 256u), 256);
    }

    bool has(const std::string& name) const { return archive.has(name); }

    id<MTLBuffer> load_bf16(const std::string& name) {
        std::vector<uint16_t> v;
        hy4_fitq2::read_tensor_as_bf16(archive, name, v);
        return upload(v);
    }

    id<MTLBuffer> load_f32(const std::string& name) {
        std::vector<float> v;
        archive.read_exact_as_f32(name, v);
        return upload(v);
    }

    id<MTLBuffer> load_bf16_stack(const std::vector<std::string>& names) {
        std::vector<uint16_t> all, v;
        for (const auto& name : names) {
            archive.read_exact_as_bf16(name, v);
            all.insert(all.end(), v.begin(), v.end());
        }
        return upload(all);
    }

    PackedLinear load_packed(const std::string& name) {
        const auto& r = archive.require(name);
        PackedLinear w;
        w.N = static_cast<int>(r.shape.at(0));
        w.K = static_cast<int>(r.shape.at(1));
        if (r.rot_in != 128u) throw std::runtime_error("Hy4Flash: unsupported input rotation for tensor " + name);
        if (w.N % 16 != 0 || w.K % 128 != 0) throw std::runtime_error("Hy4Flash: unsupported shape of packed tensor " + name);
        w.code = fitq2::code_idx_from_id(r.code_id);
        const auto& code = fitq2::FITQ2_CODE_TABLE[w.code];
        w.unit = fitq2::effective_unit(r, code);
        w.centre = code.centre;
        const size_t bytes = archive.part_bytes(name, "streams");
        w.streams = alloc(bytes, true);
        archive.read_part(name, "streams", w.streams.contents, bytes);
        w.srow = alloc(static_cast<size_t>(w.N) * sizeof(uint16_t), true);
        archive.read_srow_as_f16(name, static_cast<uint16_t*>(w.srow.contents), static_cast<size_t>(w.N));
        w.signs = sign_tables.at(r.sign_in);
        return w;
    }

    AttentionWeights load_attention(const std::string& p, int heads) {
        const std::string a = p + "self_attn.";
        AttentionWeights w;
        w.heads = heads;
        w.input_norm = load_bf16(p + "input_layernorm.weight");
        w.mlp_norm = load_bf16(p + "post_attention_layernorm.weight");
        w.q_a = load_packed(a + "q_a_proj.weight");
        w.q_b = load_packed(a + "q_b_proj.weight");
        w.kv_a = load_packed(a + "kv_a_proj_with_mqa.weight");
        w.gate = load_packed(a + "linear_gate.weight");
        w.o = load_packed(a + "o_proj.weight");
        w.q_a_norm = load_bf16(a + "q_a_layernorm.weight");
        w.kv_a_norm = load_bf16(a + "kv_a_layernorm.weight");
        w.kv_b = load_bf16(a + "kv_b_proj.weight");
        w.post_norm = load_bf16(a + "post_proj_norm.weight");
        w.sink = load_f32(a + "learnable_sink_param");
        return w;
    }

    MlpWeights load_mlp(const std::string& p) {
        return {load_packed(p + "gate_proj.weight"), load_packed(p + "up_proj.weight"), load_packed(p + "down_proj.weight")};
    }

    HcWeights load_hc(const std::string& p) {
        return {load_f32(p + "hc_fn"), load_f32(p + "hc_scale"), load_f32(p + "hc_base")};
    }

    void load_engram(int layer, EngramWeights& e) {
        const auto table = hy4_fitq2::engram_table(archive.manifest(), cfg, layer);
        e.present = true;
        e.row_count = table.rows;
        e.rows = archive.part_ptr(table.qweight, "data");
        e.scales = archive.part_ptr(table.scales, "data");
        if (e.rows == nullptr || e.scales == nullptr) {
            throw std::runtime_error("Hy4Flash: the Engram tables must be memory mapped");
        }
        const std::string p = "model.layers." + std::to_string(layer) + ".engram_layer.";
        std::vector<std::string> norms, weights, biases, keys, queries, scales;
        for (int h = 0; h < cfg.engram_total_heads(); ++h) norms.push_back(p + "lookup_per_head_norms." + std::to_string(h) + ".weight");
        for (int c = 0; c < cfg.hc_mult; ++c) {
            const std::string s = std::to_string(c);
            weights.push_back(p + "key_projs." + s + ".weight");
            biases.push_back(p + "key_projs." + s + ".bias");
            keys.push_back(p + "norm_key." + s + ".weight");
            queries.push_back(p + "norm_query." + s + ".weight");
            scales.push_back(p + "unified_per_hc_scales." + s);
        }
        weights.push_back(p + "value_proj.weight");
        biases.push_back(p + "value_proj.bias");
        e.lookup_norm = load_bf16_stack(norms);
        e.proj_w = load_bf16_stack(weights);
        e.proj_b = load_bf16_stack(biases);
        e.key_norm = load_bf16_stack(keys);
        e.query_norm = load_bf16_stack(queries);
        e.hc_scales = load_bf16_stack(scales);
        e.pre_gamma = load_bf16(p + "unified_pre_gamma");
        int64_t at = 0;
        for (const auto& order : cfg.engram_layer_head_vocab_sizes.at(layer + 1)) {
            for (const int64_t size : order) {
                e.primes.push_back(size);
                e.offsets.push_back(at);
                at += size;
            }
        }
        e.multipliers = hy4_flash_ref::engram_multipliers_for_map(
            cfg.engram_seed, layer + 1, cfg.engram_max_ngram_size, token_map, cfg.vocab_size);
    }

    /** Returns the trellis code that all experts share, or -1. */
    static int common_code(const std::vector<Qwen4FitqExpertDesc>& descs, uint32_t Qwen4FitqExpertDesc::*code) {
        for (const auto& d : descs) {
            if (d.*code != descs.front().*code) return -1;
        }
        return descs.empty() ? -1 : static_cast<int>(descs.front().*code);
    }

    void load_experts(int layer, LayerWeights& w) {
        Qwen4FitqPackedLayerExperts x;
        hy4_fitq2::pack_moe_layer(archive, cfg, layer, x);
        if (x.gu_rot_in != 128u || x.dn_rot_in != 128u) throw std::runtime_error("Hy4Flash: unsupported expert rotation");
        w.expert_signs = upload(x.gu_in_signs);
        w.expert_descs = upload(x.descs);
        w.gu_code = common_code(x.descs, &Qwen4FitqExpertDesc::gu_code_id);
        w.dn_code = common_code(x.descs, &Qwen4FitqExpertDesc::dn_code_id);
        w.gu_streams = upload(x.gu_streams);
        w.gu_srow = upload(x.gu_srow);
        w.dn_streams = upload(x.dn_streams);
        w.dn_srow = upload(x.dn_srow);
        w.dn_signs = upload(x.dn_in_signs);
    }

    void load_layer(int l) {
        LayerWeights& w = layers[static_cast<size_t>(l)];
        const std::string p = "model.layers." + std::to_string(l) + ".";
        w.hc_attn = load_hc(p + "hc_attn_layer.hc_pre.");
        w.hc_mlp = load_hc(p + "hc_mlp_layer.hc_pre.");
        w.attn = load_attention(p, cfg.heads_for_layer(l));
        if (!w.swa) {
            const std::string i = p + "self_attn.compressed_indexer.";
            w.idx_q = load_bf16(i + "query_projection.weight");
            w.idx_head_w = load_bf16(i + "head_weight_projection.weight");
            w.idx_token_k = load_bf16(i + "token_key_projection.weight");
            w.idx_token_norm = load_bf16(i + "token_key_norm.weight");
            w.idx_value = load_f32(i + "key_value_projection.weight");
            w.idx_gate = load_f32(i + "key_gate_projection.weight");
            w.idx_ape = load_f32(i + "intra_group_ape");
            w.idx_key_norm = load_f32(i + "key_norm.weight");
        }
        if (w.dense) {
            w.mlp = load_mlp(p + "mlp.");
            w.mlp_out_norm = load_bf16(p + "mlp.post_fc2_norm.weight");
        } else {
            w.mlp = load_mlp(p + "mlp.shared_experts.");
            w.mlp_out_norm = load_bf16(p + "mlp.combine_output_norm.weight");
            w.router = load_bf16(p + "mlp.gate.weight");
            w.router_bias = load_f32(p + "mlp.gate.e_score_correction_bias");
            w.routed_down = load_packed(p + "mlp.routed_expert_down_proj.weight");
            w.routed_up = load_packed(p + "mlp.routed_expert_up_proj.weight");
            load_experts(l, w);
        }
        if (w.engram.present) load_engram(l, w.engram);
    }

    void load_dfly() {
        const std::string d = "model.dfly_layers.";
        dfly.attn.resize(static_cast<size_t>(dcfg.num_hidden_layers));
        dfly.mlp.resize(static_cast<size_t>(dcfg.num_hidden_layers));
        for (size_t i = 0; i < dfly.attn.size(); ++i) {
            const std::string p = d + std::to_string(i) + ".";
            dfly.attn[i] = load_attention(p, cfg.num_attention_heads);
            dfly.mlp[i] = load_mlp(p + "mlp.");
        }
        dfly.final_norm = load_bf16(d + "final_norm.weight");
        dfly.enorm = load_bf16(d + "mtp_fusion.enorm.weight");
        dfly.hnorm = load_bf16(d + "mtp_fusion.hnorm.weight");
        dfly.eh_proj = load_bf16(d + "mtp_fusion.eh_proj.weight");
        dfly.gate0 = load_bf16(d + "mtp_fusion.gate");
        dfly.gate1 = dcfg.is_fuse012() ? load_bf16(d + "mtp_fusion.gate1") : dfly.gate0;
        dfly.gate2 = dcfg.is_fuse012() ? load_bf16(d + "mtp_fusion.gate2") : dfly.gate0;
        if (dcfg.enable_logit_correction) {
            const std::string c = d + "logit_correction.";
            dfly.lc_gate = load_bf16(c + "gate_proj.weight");
            dfly.lc_up = load_bf16(c + "up_proj.weight");
            dfly.lc_down = load_bf16(c + "down_proj.weight");
            dfly.lc_out = load_bf16(c + "out_proj.weight");
            dfly.lc_hidden_norm = load_bf16(c + "hidden_norm.weight");
            dfly.lc_embed_norm = load_bf16(c + "embed_norm.weight");
            archive.read_exact_as_f32(c + "slot_scale", dfly.lc_scale);
        }
        if (dcfg.enable_confidence_head) {
            dfly.conf_w = load_bf16(d + "confidence_head.proj.weight");
            std::vector<float> bias;
            archive.read_exact_as_f32(d + "confidence_head.proj.bias", bias);
            dfly.conf_bias = bias.at(0);
        }
        dfly_loaded = true;
    }

    Affine load_affine(const std::string& name) { return {load_bf16(name + ".weight"), load_bf16(name + ".bias")}; }

    void load_vit() {
        for (const auto& spec : hy4_vision::required_tensors(vcfg)) {
            const auto& r = archive.require(spec.name);
            if (r.shape != spec.shape) throw std::runtime_error("Hy4Flash: unexpected shape for tensor " + spec.name);
        }
        vit.patch = load_affine("vit.embeddings.patch_embedding");
        vit.position = load_bf16("vit.embeddings.position_embedding.weight");
        for (int l = 0; l < vcfg.layers; ++l) {
            const std::string p = "vit.layers." + std::to_string(l) + ".";
            VitBlock b;
            b.norm1 = load_affine(p + "input_layernorm");
            b.norm2 = load_affine(p + "post_attention_layernorm");
            b.q = load_affine(p + "self_attn.q_proj");
            b.k = load_affine(p + "self_attn.k_proj");
            b.v = load_affine(p + "self_attn.v_proj");
            b.o = load_affine(p + "self_attn.o_proj");
            b.fc1 = load_affine(p + "mlp.dense_h_to_4h");
            b.fc2 = load_affine(p + "mlp.dense_4h_to_h");
            vit.blocks.push_back(b);
        }
        vit.norm = load_bf16("vit.perceive.norm.weight");
        vit.proj0 = load_affine("vit.perceive.proj.0");
        vit.proj2 = load_affine("vit.perceive.proj.2");
        vit.newline = load_bf16("vit.perceive.image_newline");
        vit_loaded = true;
    }

    static std::vector<float> inverse_frequencies(float theta, int dim) {
        std::vector<float> f(static_cast<size_t>(dim / 2));
        for (size_t i = 0; i < f.size(); ++i) {
            f[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta), 2.0 * static_cast<double>(i) / dim));
        }
        return f;
    }

    /** Throws when the weights, caches and scratch of this configuration exceed the working set of the GPU. */
    void check_memory(size_t scratch, bool load_dfly) const {
        auto weights = hy4_fitq2::count_weight_bytes(archive.manifest());
        weights.engram_tables = 0u;
        hy4_fitq2::MemoryRequest rq;
        rq.kv_bytes_per_slot = cfg.kv_cache_bytes_per_slot(max_seq, max_rows, kv_fp8);
        rq.slots = n_slots;
        rq.scratch_bytes = scratch;
        rq.usable_bytes = static_cast<size_t>(dev.recommendedMaxWorkingSetSize);
        rq.load_dfly = load_dfly;
        const auto plan = hy4_fitq2::plan_memory(weights, rq);
        fprintf(stderr, "[hy4_flash metal] memory plan: weights=%.2f kv=%.2f scratch=%.2f resident=%.2f of %.2f GiB (Engram tables stay mapped)\n",
                plan.weights / kGiB, plan.kv / kGiB, plan.scratch / kGiB, plan.resident / kGiB, plan.usable / kGiB);
        if (!plan.fits()) throw std::runtime_error("Hy4Flash: this configuration does not fit in the GPU working set; lower --max-seq or --max-slots");
    }

    /**
     * Allocates every scratch buffer, or with `dry` only returns their total size. Attention and the feed-forward part of a
     * layer never run at the same time, so their large buffers share memory in pairs.
     */
    size_t allocate_scratch(bool dry) {
        size_t total = 0;
        const auto make = [&](id<MTLBuffer> __strong & b, size_t bytes) {
            total += bytes;
            if (!dry) b = alloc(bytes);
        };
        const auto make_shared = [&](id<MTLBuffer> __strong & a, id<MTLBuffer> __strong & b, size_t a_bytes, size_t b_bytes) {
            make(a, std::max(a_bytes, b_bytes));
            b = a;
        };
        const size_t T = static_cast<size_t>(max_rows), H = static_cast<size_t>(cfg.hidden_size), hc = static_cast<size_t>(cfg.hc_mult);
        const size_t heads = static_cast<size_t>(std::max(cfg.num_attention_heads, cfg.swa_num_attention_heads));
        const size_t v = heads * static_cast<size_t>(cfg.v_head_dim);
        const size_t v_max = std::max(v, static_cast<size_t>(cfg.intermediate_size));
        const size_t inter = static_cast<size_t>(cfg.intermediate_size), latent = static_cast<size_t>(cfg.routed_expert_hidden_size);
        const size_t moe = static_cast<size_t>(cfg.moe_intermediate_size), K = static_cast<size_t>(cfg.num_experts_per_tok);
        const size_t eg = static_cast<size_t>(cfg.engram_total_heads()), V = static_cast<size_t>(cfg.vocab_size), R = kMaxRows;
        const size_t topk = static_cast<size_t>(cfg.compressed_indexer_candidate_topk);
        const size_t idx = static_cast<size_t>(cfg.compressed_indexer_num_attention_heads) * static_cast<size_t>(cfg.compressed_indexer_head_dim);
        make(b_tok, T * 4);
        make(b_pos, T * 4);
        make(b_slot, T * 4);
        make(b_thw, T * 12);
        make(b_group_thw, T * 12);
        make(b_image_rows, T * 4);
        make(b_hash, T * eg * 4 * 4);
        make(b_eg_rows, T * eg * 96 * 2 * 4);
        make(b_eg_norm, T * eg * 96 * 2);
        make(b_eg_proj, T * (hc + 1) * H * 2);
        make(b_res, T * hc * H * 2);
        make(b_post, T * hc * 4);
        make(b_norm, T * H * 2);
        const bool large = max_rows > kMaxRows;
        const size_t rotated = std::max(large ? (T + kGemmRows - 1) / kGemmRows * kGemmRows * 2u : 0u, std::min(T, R) * 4u) * v_max;
        make(xr, rotated);
        make(xr2, rotated);
        make(b_qa, T * static_cast<size_t>(cfg.q_lora_rank) * 2);
        make(b_qan, T * static_cast<size_t>(cfg.q_lora_rank) * 2);
        make(b_kva, T * kKvStride * 2);
        const bool lists = large && max_seq > kTileMaxKeys;
        const size_t row_groups = lists ? (T + kGemmRows - 1) / kGemmRows + static_cast<size_t>(n_slots) : 0u;
        make(b_kv_rows, static_cast<size_t>((lists ? kListGroups * kListKeys : tile_key_limit()) + kTileKeys) * kKvStride * 2);
        make(b_key_mask, T * static_cast<size_t>((lists ? kListKeys : tile_key_limit()) / 32) * 4);
        make(b_key_bits, row_groups * static_cast<size_t>((max_seq + 31) / 32) * 4);
        make(b_key_rank, row_groups * static_cast<size_t>((max_seq + 31) / 32) * 4);
        make(b_key_list, row_groups * static_cast<size_t>(kListKeys) * 4);
        make(b_key_found, row_groups * 4);
        make(b_key_single, row_groups * 12);
        make(b_out, T * H * 2);
        make(b_idx_q, T * idx * 2);
        make(b_idx_w, T * static_cast<size_t>(cfg.compressed_indexer_num_attention_heads) * 2);
        make(b_idx_k, T * static_cast<size_t>(cfg.compressed_indexer_head_dim) * 2);
        make(b_scores, std::min<size_t>(T, kScoreRows) * static_cast<size_t>(max_groups) * 4);
        make(b_topk, T * topk * 4);
        make(b_shared, T * H * 2);
        make(b_router, T * static_cast<size_t>(cfg.n_routed_experts) * 4);
        make(b_ids, T * K * 4);
        make(b_wts, T * K * 4);
        make(b_lat_in, T * latent * 2);
        make(b_lat_out, T * latent * 2);
        const int step = static_cast<int>(std::min<size_t>(T, kGemmRows));
        const size_t weights = large ? std::max(attn_scratch_bytes(cfg.swa_num_attention_heads, step, attn_window_span(cfg.sliding_window)),
                                                attn_scratch_bytes(cfg.num_attention_heads, lists ? kListGroups * step : step,
                                                                   lists ? kListKeys : tile_key_limit())) : 0u;
        make_shared(b_tilde, b_dn_tilde, std::max(T * std::max(K * 2 * moe, v_max) * 4, weights), T * K * latent * 4);
        make_shared(b_q, b_act_rot, (T + kAttnRows) * heads * kKvStride * 2, T * K * moe * 4);
        make_shared(b_lat, b_expert_in, (T + kTileRows) * heads * kKvRank * 2, (T * K + 128) * std::max(latent, moe) * 2);
        make_shared(b_qb, b_mg, (T + kTileRows) * heads * static_cast<size_t>(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim) * 2, T * inter * 2);
        make_shared(b_v, b_mu, T * v * 2, T * inter * 2);
        make_shared(b_gate, b_ma, T * v * 2, T * inter * 2);
        make(b_off, static_cast<size_t>(cfg.n_routed_experts) * 4);
        make(b_cnt, static_cast<size_t>(cfg.n_routed_experts) * 4);
        make(b_sorted, T * K * 4);
        make(b_active, static_cast<size_t>(cfg.n_routed_experts) * 4);
        make(b_moe_grids, 6u * 4u);
        make(b_sk_part, 4u * static_cast<size_t>(kMaxRows) * 8u * 3072u * sizeof(float));
        make(b_half, large ? kHalfScratchElems * 2 : 0);
        make(b_final, R * H * 2);
        make(b_logits, R * V * 4);
        make(b_argmax, R * 4);
        const size_t n_dfly = static_cast<size_t>(dcfg.num_hidden_layers);
        const size_t S = static_cast<size_t>(n_slots);
        b_dfly_topk.assign(n_dfly, nil);
        b_slot_topk.assign(n_dfly, nil);
        for (size_t i = 0; i < n_dfly; ++i) {
            make(b_dfly_topk[i], T * topk * 4);
            make(b_slot_topk[i], S * topk * 4);
        }
        make(b_slot_hidden, S * H * 2);
        make(d_tok, R * 4);
        make(d_pos, R * 4);
        make(d_slot, R * 4);
        make(d_thw, R * 12);
        make(d_rows, R * 4);
        make(d_h, R * H * 2);
        make(d_norm, R * H * 2);
        make(d_comb, R * 2 * H * 2);
        make(d_fused, R * H * 2);
        make(d_kv, R * kKvStride * 2);
        make(d_reuse, R * (topk + static_cast<size_t>(dcfg.context_local_window) + R) * 4);
        make(d_step, R * H * 2);
        make(d_prev, (R + 1) * R * 4);
        make(d_low, R * static_cast<size_t>(std::max(1, dcfg.logit_correction_rank)) * 2);
        make(d_conf, R * R * 4);
        make(d_lc_gate_h, R * static_cast<size_t>(std::max(1, dcfg.logit_correction_intermediate_size)) * 2);
        make(d_lc_up_h, R * static_cast<size_t>(std::max(1, dcfg.logit_correction_intermediate_size)) * 2);
        return total;
    }

    void allocate_caches() {
        const size_t S = static_cast<size_t>(n_slots), D = static_cast<size_t>(cfg.compressed_indexer_head_dim);
        for (auto& w : layers) {
            const size_t rows = S * static_cast<size_t>(w.kv_cap);
            w.kv = alloc((rows + (w.swa ? kTileKeys : 0u)) * kKvStride * (w.swa || !kv_fp8 ? 2u : 1u));
            if (w.swa) continue;
            w.kv_scale = alloc(rows * 2u * sizeof(float));
            w.idx_ring = alloc(S * static_cast<size_t>(token_cap) * D * 2u);
            w.idx_pool = alloc(S * static_cast<size_t>(max_groups) * D * 2u);
        }
    }

    /** Runs `job(i)` for `i` in `[0, n)` on up to `workers` threads and rethrows the first error. */
    static void parallel(int n, int workers, const std::function<void(int)>& job) {
        std::atomic<int> next{0};
        std::exception_ptr error;
        std::mutex mu;
        const auto work = [&]() {
            for (int i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
                @autoreleasepool {
                    try {
                        job(i);
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(mu);
                        if (!error) error = std::current_exception();
                        next.store(n);
                    }
                }
            }
        };
        std::vector<std::thread> pool;
        for (int t = 1; t < std::min(n, workers); ++t) pool.emplace_back(work);
        work();
        for (auto& t : pool) t.join();
        if (error) std::rethrow_exception(error);
    }

    void load_weights(bool with_dfly) {
        for (const auto& [name, r] : archive.manifest().tensors) {
            if (r.kind != fitq2::Fitq2Kind::Signs) continue;
            std::vector<uint32_t> bits(archive.part_bytes(name, "bits") / sizeof(uint32_t));
            archive.read_part(name, "bits", bits.data(), bits.size() * sizeof(uint32_t));
            sign_tables[name] = upload(bits);
        }
        layers.assign(static_cast<size_t>(cfg.num_hidden_layers), {});
        engram_layers = 0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            LayerWeights& w = layers[static_cast<size_t>(l)];
            w.swa = cfg.is_swa_layer(l);
            w.dense = cfg.is_dense_layer(l);
            w.kv_cap = cfg.kv_cache_capacity(l, max_seq, max_rows);
            if (cfg.engram_index_for_layer(l) >= 0) {
                w.engram.present = true;
                w.engram.order = engram_layers++;
                if (token_map.empty()) {
                    const std::string name = hy4_fitq2::engram_table(archive.manifest(), cfg, l).token_map;
                    token_map.resize(archive.part_bytes(name, "data") / sizeof(int32_t));
                    archive.read_part(name, "data", token_map.data(), token_map.size() * sizeof(int32_t));
                    pad_mapped = hy4_flash_ref::complete_engram_token_map(token_map, cfg.engram_pad_id, cfg.vocab_size);
                }
            }
            for (int i = 0; with_dfly && i < dcfg.num_hidden_layers; ++i) {
                if (dcfg.target_index_layers[static_cast<size_t>(i)] == l) w.dfly_index = i;
            }
        }
        if (engram_layers > 4) throw std::runtime_error("Hy4Flash: more than four Engram layers");
        embed = load_bf16("model.embed_tokens.weight");
        final_norm = load_bf16("model.norm.weight");
        hc_head_fn = load_f32("model.hc_head.hc_head_fn");
        hc_head_scale = load_f32("model.hc_head.hc_head_scale");
        hc_head_base = load_f32("model.hc_head.hc_head_base");
        lm_head = load_packed("lm_head.weight");
        parallel(cfg.num_hidden_layers, 4, [this](int l) { load_layer(l); });
        if (with_dfly) load_dfly();
        load_vit();
        release_mapped_weights();
    }

    /** Lets the system reclaim the mapped pages of shards that hold no Engram table. */
    void release_mapped_weights() {
        std::set<int> all, keep;
        const auto& tensors = archive.manifest().tensors;
        for (const auto& [name, r] : tensors) {
            all.insert(r.shard);
            if (name.find(".multi_head_embedding.") != std::string::npos) keep.insert(r.shard);
        }
        for (const auto& [name, r] : tensors) {
            if (keep.count(r.shard) == 0 && all.erase(r.shard) != 0) archive.shard_for(r).advise_dontneed();
        }
    }

    /** Returns the time, height and width positions of one token of a slot. */
    std::array<int32_t, 3> position(int slot, int pos) const {
        const auto& rope = slots[static_cast<size_t>(slot)].rope;
        const size_t at = static_cast<size_t>(pos) * 3u;
        if (at + 2u < rope.thw.size()) return {rope.thw[at], rope.thw[at + 1u], rope.thw[at + 2u]};
        const int32_t p = pos + rope.delta;
        return {p, p, p};
    }

    /** Hashes the n-grams of every row for all Engram tables. Image rows get no buckets. */
    void hash_engrams(const std::vector<Segment>& segments, int T) {
        const int heads = cfg.engram_total_heads();
        int32_t* hashes = static_cast<int32_t*>(b_hash.contents);
        const int32_t* tokens = static_cast<const int32_t*>(b_tok.contents);
        for (const auto& w : layers) {
            if (!w.engram.present) continue;
            const EngramWeights& e = w.engram;
            hy4_flash_batch::EngramHashSpec spec;
            spec.token_map = token_map.data();
            spec.vocab_size = static_cast<int>(token_map.size());
            spec.pad_mapped_id = pad_mapped;
            spec.pad_id = cfg.engram_pad_id;
            spec.multipliers = e.multipliers.data();
            spec.primes = e.primes.data();
            spec.offsets = e.offsets.data();
            spec.max_ngram = cfg.engram_max_ngram_size;
            spec.heads_per_ngram = cfg.engram_n_head_per_ngram;
            int32_t* dst = hashes + static_cast<size_t>(e.order) * static_cast<size_t>(T) * static_cast<size_t>(heads);
            for (const auto& s : segments) {
                hy4_flash_batch::engram_row_hashes(
                    slots[static_cast<size_t>(s.slot)].history, s.pos, s.len, spec, hash_scratch,
                    dst + static_cast<ptrdiff_t>(s.row) * heads);
            }
            hy4_vision::mask_engram_buckets(tokens, T, heads, vcfg, dst);
        }
    }

    /** Decodes the hashed rows of Engram tables to BF16. Rows that are not in memory are read from the checkpoint. */
    void read_engram_rows(const std::vector<const EngramWeights*>& tables, int T) {
        const size_t dim = static_cast<size_t>(cfg.engram_head_dim()), block = 32u;
        const size_t per_table = static_cast<size_t>(T) * static_cast<size_t>(cfg.engram_total_heads()), total = per_table * tables.size();
        const int32_t* hashes = static_cast<const int32_t*>(b_hash.contents);
        uint16_t* out = static_cast<uint16_t*>(b_eg_rows.contents);
        const EngramWeights* const* table = tables.data();
        dispatch_apply((total + block - 1u) / block, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
            for (size_t i = b * block; i < std::min(total, (b + 1u) * block); ++i) {
                const EngramWeights& e = *table[i / per_table];
                const size_t at = static_cast<size_t>(e.order) * per_table + i % per_table;
                uint16_t* row = out + at * dim;
                const int32_t h = hashes[at];
                if (h < 0) {
                    std::memset(row, 0, dim * sizeof(uint16_t));
                    continue;
                }
                const float scale = fitq2::f16_to_f32(fitq2::load_u16_unaligned(e.scales, static_cast<size_t>(h)));
                uint16_t values[16];
                for (int v = 0; v < 16; ++v) values[v] = fitq2::f32_to_bf16_rn(static_cast<float>(v - 8) * scale);
                const uint8_t* q = e.rows + static_cast<size_t>(h) * (dim / 2u);
                for (size_t d = 0; d < dim / 2u; ++d) {
                    row[2u * d] = values[q[d] & 15u];
                    row[2u * d + 1u] = values[q[d] >> 4u];
                }
            }
        });
    }

    void encode_engram(const EngramWeights& e, int T) {
        const int heads = cfg.engram_total_heads(), dim = cfg.engram_head_dim(), H = cfg.hidden_size, hc = cfg.hc_mult;
        const size_t rows = static_cast<size_t>(e.order) * static_cast<size_t>(T) * static_cast<size_t>(heads);
        run(pso("hy4_engram_norm_rows_bf16"), {Buf(b_eg_rows, rows * static_cast<size_t>(dim) * 2u), e.lookup_norm, b_eg_norm},
            EngramNormParams{u(T), u(heads), u(dim), kEngramNormEps}, g(heads, T), 32);
        bar();
        dense(e.proj_w, T, (hc + 1) * H, heads * dim, b_eg_norm, b_eg_proj);
        bar();
        run(pso("hy4_engram_gate_add_bf16"),
            {b_eg_proj, e.proj_b, e.key_norm, e.query_norm, e.pre_gamma, e.hc_scales, Buf(b_hash, rows * 4u), b_res},
            EngramGateParams{u(T), u(hc), u(H), u(heads), kEngramNormEps}, g(T), 256);
        stage("engram");
    }

    IhcParams ihc(int T) const {
        return {u(T), u(cfg.hc_mult), u(cfg.hidden_size), cfg.hc_magnitude, cfg.hc_eps, cfg.rms_norm_eps};
    }

    void encode_ihc_pre(const HcWeights& h, id<MTLBuffer> norm, int T) {
        run(pso("hy4_ihc_pre_norm_bf16"), {b_res, h.fn, h.scale, h.base, norm, b_norm, b_post}, ihc(T), g(T), 256);
    }

    void encode_ihc_post(id<MTLBuffer> out, id<MTLBuffer> norm, int T) {
        run(pso("hy4_rmsnorm_ihc_post_bf16"), {out, norm, b_post, b_res}, ihc(T), g(T), 256);
    }

    void encode_ihc_post_pre(id<MTLBuffer> out, id<MTLBuffer> post_norm, const HcWeights& h, id<MTLBuffer> pre_norm, int T) {
        run(pso("hy4_ihc_post_pre_norm_bf16"), {out, post_norm, b_post, b_res, h.fn, h.scale, h.base, pre_norm, b_norm}, ihc(T), g(T), 256);
    }

    int tile_key_limit() const { return std::min(kTileMaxKeys, (max_seq + kTileKeys - 1) / kTileKeys * kTileKeys); }

    /** Keys that the weights of a group of rows span in a sliding window, a multiple of 64. */
    static int attn_window_span(int window) { return (window + kGemmRows + 2 * kTileKeys - 2) / kTileKeys * kTileKeys; }

    /** Bytes of the weights, running maxima and row factors of one attention step, with room for a full group of rows. */
    static size_t attn_scratch_bytes(int heads, int rows, int span) {
        const size_t n = static_cast<size_t>(heads) * static_cast<size_t>(rows), keys = static_cast<size_t>(span);
        return (n + static_cast<size_t>(kGemmRows)) * keys * 2u + n * (keys / 16u + 4u) + 512u;
    }

    /**
     * Attends consecutive rows of one slot in two steps, softmax weights and then their product with the values. The weights
     * live in `b_tilde`, which sets how many rows go into one step. `p` holds everything but the rows of a step.
     */
    void encode_attention_steps(AttnParams p, size_t first_row, Buf keys, id<MTLBuffer> sink, id<MTLBuffer> seen, bool half_keys) {
        const int total = static_cast<int>(p.rows), first_pos = static_cast<int>(p.first_pos);
        const size_t heads = p.heads, scratch = b_tilde.length;
        const bool window = p.window < p.kv_cap;
        for (int at = 0, n = 0; at < total; at += n) {
            const auto span = [&](int rows) {
                return window ? attn_window_span(static_cast<int>(p.window)) : (first_pos + at + rows + kTileKeys - 1) / kTileKeys * kTileKeys;
            };
            const auto bytes = [&](int rows) { return attn_scratch_bytes(static_cast<int>(heads), rows, span(rows)); };
            for (n = total - at; n > kGemmRows && bytes(n) > scratch;) n = (n - 1) / kGemmRows * kGemmRows;
            if (bytes(n) > scratch) throw std::runtime_error("Hy4Flash: attention weights do not fit in the scratch buffer");
            p.rows = u(n);
            p.first_pos = u(first_pos + at);
            p.span = static_cast<uint32_t>(span(n));
            encode_attention_step(p, first_row + static_cast<size_t>(at), keys, sink, seen, b_key_found, half_keys);
        }
    }

    /** Encodes the weights and the values of the `p.rows` rows from pass row `row` on. */
    void encode_attention_step(const AttnParams& p, size_t row, Buf keys, id<MTLBuffer> sink, id<MTLBuffer> seen, Buf listed, bool half_keys) {
        const std::string weights = "hy4_attn_weights_" + std::to_string(p.stride) + (half_keys ? "_half" : "_bf16");
        const size_t heads = p.heads, rows = heads * p.rows;
        const Buf peaks(b_tilde, ((rows + kGemmRows) * p.span * 2u + 255u) / 256u * 256u), share(b_tilde, (peaks.off + rows * p.span / 16u + 255u) / 256u * 256u);
        bar();
        run(pso(weights.c_str()),
            {Buf(b_q, row * heads * p.stride * 2u), keys, sink, Buf(seen, row * p.mask_words * 4u), b_tilde, peaks, share, listed}, p,
            g(heads, (p.rows + kAttnRows - 1u) / kAttnRows), 128);
        bar();
        run(pso(half_keys ? "hy4_attn_values_half" : "hy4_attn_values_bf16"), {b_tilde, keys, share, Buf(b_lat, row * heads * p.rank * 2u), listed}, p,
            MTLSizeMake(p.rank / 64u, (p.rows + kGemmRows - 1u) / kGemmRows, heads), 128);
    }

    /**
     * Attends the rows of a segment to the keys that groups of rows selected. A group that selected more than `kListKeys`
     * different keys is attended row by row, so the result of a row depends on its own group alone.
     */
    void encode_listed_attention(const LayerWeights& w, const Segment& s, id<MTLBuffer> selected, float scale, AttnParams p) {
        const size_t slot_row = static_cast<size_t>(s.slot) * static_cast<size_t>(w.kv_cap), row = static_cast<size_t>(s.row), heads = p.heads;
        const int topk = cfg.compressed_indexer_candidate_topk, groups = (s.len + kGemmRows - 1) / kGemmRows;
        const int limit = std::min(kListKeys, (s.pos + s.len + kTileKeys - 1) / kTileKeys * kTileKeys);
        const KeyListParams lp{u(s.len), kGemmRows, u(topk), u((s.pos + s.len + 31) / 32), u(limit), p.heads, u(limit / 32)};
        const Buf own(selected, row * static_cast<size_t>(topk) * 4u), kv(w.kv, slot_row * kKvStride * (kv_fp8 ? 1u : 2u)), scales(w.kv_scale, slot_row * 8u);
        bar();
        run(pso("hy4_key_lists"), {own, b_key_bits, b_key_rank, b_key_list, b_key_found, b_key_single}, lp, g(static_cast<size_t>(groups)), 256);
        bar();
        run(pso("hy4_listed_key_mask"), {own, b_key_bits, b_key_rank, Buf(b_key_mask, row * lp.mask_words * 4u)}, lp, g(static_cast<size_t>(s.len)), 256);
        for (int i = 0; i < groups; ++i) {
            const size_t at = row + static_cast<size_t>(i) * kGemmRows;
            run_indirect(kv_pso("hy4_mla_attn_sparse_fp8"),
                         {Buf(b_q, at * heads * kKvStride * 2u), w.kv, w.kv_scale, w.attn.sink, Buf(selected, at * static_cast<size_t>(topk) * 4u),
                          Buf(b_pos, at * 4u), Buf(b_slot, at * 4u), Buf(b_lat, at * heads * kKvRank * 2u)},
                         SparseAttnParams{kGemmRows, p.heads, kKvRank, u(cfg.qk_rope_head_dim), u(w.kv_cap), u(topk), scale},
                         Buf(b_key_single, static_cast<size_t>(i) * 12u), 256);
        }
        p.masked = kKeyLists;
        p.mask_words = lp.mask_words;
        p.span = u(limit);
        const int per_step = kListGroups * kListKeys / limit;
        for (int first = 0, n = 0; first < groups; first += n) {
            const auto rows = [&](int count) { return std::min(count * kGemmRows, s.len - first * kGemmRows); };
            n = std::min(per_step, groups - first);
            while (n > 1 && attn_scratch_bytes(static_cast<int>(heads), rows(n), limit) > b_tilde.length) --n;
            if (attn_scratch_bytes(static_cast<int>(heads), rows(n), limit) > b_tilde.length) throw std::runtime_error("Hy4Flash: attention weights do not fit in the scratch buffer");
            const size_t group = static_cast<size_t>(first);
            const Buf listed(b_key_found, group * 4u);
            p.rows = u(rows(n));
            bar();
            run(kv_pso("hy4_kv_unpack_listed"), {kv, scales, Buf(b_key_list, group * lp.limit * 4u), listed, b_kv_rows}, lp,
                g(static_cast<size_t>(limit), static_cast<size_t>(n)), 32);
            encode_attention_step(p, row + group * kGemmRows, b_kv_rows, w.attn.sink, b_key_mask, listed, true);
        }
    }

    /** Attends the rows of one segment in blocks. Returns false when it needs the kernels for single rows. */
    bool encode_attention_tiles(const LayerWeights& w, const Segment& s, bool sparse, id<MTLBuffer> selected, float scale) {
        const AttentionWeights& a = w.attn;
        const int end = s.pos + s.len;
        const size_t slot_row = static_cast<size_t>(s.slot) * static_cast<size_t>(w.kv_cap), row = static_cast<size_t>(s.row);
        if (s.len < kGroupedMinRows) return false;
        AttnParams p{u(s.len), u(a.heads), kKvRank, kKvStride, u(w.kv_cap), u(cfg.sliding_window), u(s.pos), 0u, 0u, kGemmRows, 0u, scale};
        if (w.swa) {
            if (w.kv_cap % kTileKeys != 0 && w.kv_cap < max_seq) return false;
            encode_attention_steps(p, row, Buf(w.kv, slot_row * kKvStride * 2u), a.sink, b_key_mask, false);
            return true;
        }
        const int topk = cfg.compressed_indexer_candidate_topk, words = tile_key_limit() / 32;
        if (end > tile_key_limit()) {
            if (s.pos < topk) return false;
            encode_listed_attention(w, s, selected, scale, p);
            return true;
        }
        bar();
        run(kv_pso("hy4_kv_unpack_half"), {Buf(w.kv, slot_row * kKvStride * (kv_fp8 ? 1u : 2u)), Buf(w.kv_scale, slot_row * 8u), b_kv_rows},
            SizeParams{u(end)}, g(end), 32);
        if (sparse) {
            run(pso("hy4_selected_key_mask"), {Buf(selected, row * static_cast<size_t>(topk) * 4u), Buf(b_key_mask, row * static_cast<size_t>(words) * 4u)},
                KeyMaskParams{u(s.len), u(topk), u(words), u(s.pos)}, g(s.len), 256);
        }
        p.kv_cap = p.window = u(tile_key_limit());
        p.masked = sparse ? 1u : 0u;
        p.mask_words = u(words);
        encode_attention_steps(p, row, b_kv_rows, a.sink, b_key_mask, true);
        return true;
    }

    /** Attends the `n` rows from pass row `first` on one by one. */
    void encode_attention_rows(const LayerWeights& w, size_t first, int n, id<MTLBuffer> selected, float scale) {
        const AttentionWeights& a = w.attn;
        const size_t th = first * static_cast<size_t>(a.heads);
        const Buf q(b_q, th * kKvStride * 2u), pos(b_pos, first * 4u), slot(b_slot, first * 4u), out(b_lat, th * kKvRank * 2u);
        if (w.swa) {
            run(pso("hy4_mla_attn_swa_bf16"), {q, w.kv, a.sink, pos, slot, out},
                SwaAttnParams{u(n), u(a.heads), kKvRank, u(cfg.qk_rope_head_dim), u(w.kv_cap), u(cfg.sliding_window), scale},
                g(a.heads, n), 256);
            return;
        }
        const int topk = cfg.compressed_indexer_candidate_topk;
        run(kv_pso("hy4_mla_attn_sparse_fp8"),
            {q, w.kv, w.kv_scale, a.sink, Buf(selected, first * static_cast<size_t>(topk) * 4u), pos, slot, out},
            SparseAttnParams{u(n), u(a.heads), kKvRank, u(cfg.qk_rope_head_dim), u(w.kv_cap), u(topk), scale},
            g(a.heads, n), 256);
    }

    void encode_absorb(const AttentionWeights& a, int T, id<MTLBuffer> freq, id<MTLBuffer> thw) {
        const bool tiles = T >= kGroupedMinRows;
        run(pso(tiles ? "hy4_mla_absorb_tile_bf16" : "hy4_mla_absorb_q_rope_bf16"), {b_qb, a.kv_b, freq, axes, thw, b_q},
            AbsorbParams{u(T), u(a.heads), u(cfg.qk_nope_head_dim), u(cfg.qk_rope_head_dim), u(cfg.v_head_dim), kKvRank,
                         cfg.mrope_interleaved ? 1u : 0u},
            g(a.heads, tiles ? (T + kTileRows - 1) / kTileRows : T), 128);
    }

    void encode_unabsorb(const AttentionWeights& a, int T) {
        const UnabsorbParams p{u(T), u(a.heads), u(cfg.qk_nope_head_dim), u(cfg.v_head_dim), kKvRank, 1u};
        if (T >= kGroupedMinRows) {
            run(pso("hy4_mla_unabsorb_tile_bf16"), {b_lat, a.kv_b, b_gate, b_v}, p,
                MTLSizeMake(static_cast<NSUInteger>(a.heads), static_cast<NSUInteger>((T + kTileRows - 1) / kTileRows), static_cast<NSUInteger>(cfg.v_head_dim / 64)), 128);
        } else {
            run(pso("hy4_mla_unabsorb_v_gate_bf16"), {b_lat, a.kv_b, b_gate, b_v}, p, g(a.heads, T), 256);
        }
    }

    KvPrepParams kv_params(int T, int cap, float eps) const {
        return {u(T), kKvRank, u(cfg.qk_rope_head_dim), u(cap), cfg.mrope_interleaved ? 1u : 0u, eps};
    }

    void encode_attention(const LayerWeights& w, int T, int max_end) {
        const AttentionWeights& a = w.attn;
        const int H = cfg.hidden_size, D = cfg.compressed_indexer_head_dim, R = cfg.compressed_indexer_compress_ratio;
        const int idx_heads = cfg.compressed_indexer_num_attention_heads, topk = cfg.compressed_indexer_candidate_topk;
        const bool sparse = !w.swa && max_end > topk;
        const float eps = cfg.rms_norm_eps;
        id<MTLBuffer> freq = w.swa ? freq_swa : freq_sparse;
        id<MTLBuffer> selected = w.dfly_index >= 0 ? b_dfly_topk[static_cast<size_t>(w.dfly_index)] : b_topk;

        rotate(a.q_a.signs, T, H, b_norm, xr);
        if (!w.swa) {
            dense(w.idx_token_k, T, D, H, b_norm, b_idx_k);
            if (sparse) dense(w.idx_head_w, T, idx_heads, H, b_norm, b_idx_w);
        }
        bar();
        packed(a.q_a, T, xr, b_qa);
        packed(a.kv_a, T, xr, b_kva);
        packed(a.gate, T, xr, b_gate);
        if (!w.swa) {
            run(pso("hy4_indexpool_token_k_bf16"), {b_idx_k, w.idx_token_norm, b_pos, b_slot, w.idx_ring},
                IdxTokenParams{u(T), u(D), u(token_cap), eps}, g(T), 32);
        }
        stage("attn.in");
        rmsnorm(T, cfg.q_lora_rank, eps, b_qa, a.q_a_norm, b_qan);
        if (w.swa || !kv_fp8) {
            run(pso("hy4_mla_prep_kv_rope_bf16"), {b_kva, a.kv_a_norm, freq, axes, b_thw, b_pos, b_slot, w.kv},
                kv_params(T, w.kv_cap, eps), g(T), 128);
        } else {
            run(pso("hy4_mla_prep_kv_rope_fp8"), {b_kva, a.kv_a_norm, freq, axes, b_thw, b_pos, b_slot, w.kv, w.kv_scale},
                kv_params(T, w.kv_cap, eps), g(T), 128);
        }
        if (!w.swa) {
            run(pso("hy4_indexpool_gated_pool_bf16"),
                {w.idx_ring, w.idx_value, w.idx_gate, w.idx_ape, w.idx_key_norm, freq, axes, b_group_thw, b_pos, b_slot, w.idx_pool},
                IdxPoolParams{u(T), u(R), u(D), u(cfg.qk_rope_head_dim), u(token_cap), u(max_groups), eps}, g(T), 128);
        }
        bar();
        rotate(a.q_b.signs, T, cfg.q_lora_rank, b_qan, xr2);
        if (sparse) dense(w.idx_q, T, idx_heads * D, cfg.q_lora_rank, b_qan, b_idx_q);
        bar();
        packed(a.q_b, T, xr2, b_qb);
        if (sparse) {
            run(pso("hy4_indexpool_q_rope_bf16"), {b_idx_q, freq, axes, b_thw},
                IdxRopeParams{u(T), u(idx_heads), u(D), u(cfg.qk_rope_head_dim)}, g(idx_heads, T), 32);
        }
        bar();
        stage("attn.q");
        encode_absorb(a, T, freq, b_thw);
        stage("attn.absorb");
        if (sparse) {
            const size_t groups = static_cast<size_t>(max_end / R + 1);
            auto select = pso("hy4_indexpool_topk_select");
            for (int t = 0; t < T; t += kScoreRows) {
                const int n = std::min(kScoreRows, T - t);
                const size_t at = static_cast<size_t>(t);
                run(pso("hy4_indexpool_score_f32"),
                    {Buf(b_idx_q, at * static_cast<size_t>(idx_heads * D) * 2u), Buf(b_idx_w, at * static_cast<size_t>(idx_heads) * 2u),
                     w.idx_pool, Buf(b_pos, at * 4u), Buf(b_slot, at * 4u), b_scores},
                    IdxScoreParams{u(n), u(idx_heads), u(D), u(R), u(max_groups)}, g((groups + 255u) / 256u, n), 256);
                bar();
                run(select, {b_scores, Buf(b_pos, at * 4u), Buf(selected, at * static_cast<size_t>(topk) * 4u)},
                    IdxTopkParams{u(n), u(R), u(topk), u(max_groups)}, g(n), select.maxTotalThreadsPerThreadgroup);
                bar();
            }
            stage("attn.index");
        }
        const float scale = cfg.attention_softmax_scale(0);
        const bool blocks = std::any_of(pass->begin(), pass->end(), [](const Segment& s) { return s.len >= kGroupedMinRows; });
        if (!blocks) encode_attention_rows(w, 0u, T, selected, scale);
        for (const Segment& s : *pass) {
            if (blocks && !encode_attention_tiles(w, s, sparse, selected, scale)) encode_attention_rows(w, static_cast<size_t>(s.row), s.len, selected, scale);
        }
        stage(w.swa ? "attn.swa" : "attn.sparse");
        encode_attention_out(a, T);
    }

    /** Projects attention latents to the hidden size. The output is in `b_out`. */
    void encode_attention_out(const AttentionWeights& a, int T) {
        encode_unabsorb(a, T);
        stage("attn.unabsorb");
        rotate(a.o.signs, T, a.o.K, b_v, xr2);
        bar();
        packed(a.o, T, xr2, b_out);
        stage("attn.out");
    }

    /** Applies a SwiGLU block to the rows rotated in `xr`. */
    void encode_mlp(const MlpWeights& m, int T, id<MTLBuffer> out) {
        packed(m.gate, T, xr, b_mg);
        packed(m.up, T, xr, b_mu);
        bar();
        swiglu(static_cast<size_t>(T) * static_cast<size_t>(m.gate.N), b_mg, b_mu, b_ma);
        bar();
        rotate(m.down.signs, T, m.down.K, b_ma, xr);
        bar();
        packed(m.down, T, xr, out);
    }

    void encode_experts(const LayerWeights& w, int T) {
        const int K = cfg.num_experts_per_tok, D = cfg.routed_expert_hidden_size, inter = cfg.moe_intermediate_size, E = cfg.n_routed_experts;
        const float limit = cfg.swiglu_limit;
        if (T == 1) {
            struct { uint32_t T, K_top, E, D, inter2; } gp{1u, u(K), u(E), u(D), u(2 * inter)};
            run(pso("hy4_fitq2_moe_gu_sk_t1_sc", w.gu_code),
                {xr2, b_ids, w.expert_descs, w.gu_streams, w.gu_srow, b_tilde},
                gp, g(2 * inter / 16, K), 256);
            bar();
            run(pso("hy4_moe_mid_clamped_swiglu_rot_desc_f32"), {b_tilde, b_ids, w.expert_descs, w.dn_signs, b_act_rot},
                MoeMidParams{u(K), u(inter), 128u, limit}, g(inter / 128, K), 32);
            return;
        }
        if (T < kGroupedMinRows) {
            struct { uint32_t T, K, E, gu_bx, dn_bx; } sp{u(T), u(K), u(E), u(2 * inter / 16), u(D / 64)};
            run(pso("hy4_moe_group_sort_active"), {b_ids, b_off, b_cnt, b_sorted, b_active, b_moe_grids}, sp, g(1), 256);
            bar();
            struct { uint32_t T, K_top, E, D, inter2; } gp{u(T), u(K), u(E), u(D), u(2 * inter)};
            run_indirect(pso("hy4_fitq2_moe_gu_sk_active_sc", w.gu_code),
                         {xr2, b_off, b_cnt, b_sorted, b_active, w.expert_descs, w.gu_streams, w.gu_srow, b_tilde},
                         gp, Buf(b_moe_grids, 0u), 256);
            bar();
            run(pso("hy4_moe_mid_clamped_swiglu_rot_desc_f32"), {b_tilde, b_ids, w.expert_descs, w.dn_signs, b_act_rot},
                MoeMidParams{u(T * K), u(inter), 128u, limit}, g(inter / 128, T * K), 32);
            return;
        }
        run(pso("hy4_moe_group_sort"), {b_ids, b_off, b_cnt, b_sorted}, GroupSortParams{u(T), u(K), u(E)}, g(1), 256);
        bar();
        run(pso("hy4_moe_gather_half_rows"), {xr2, b_sorted, b_expert_in}, GatherParams{u(D), u(K)}, g(T * K), 128);
        bar();
        run(pso("hy4_moe_grouped_gu_f32", w.gu_code),
            {b_expert_in, b_off, b_cnt, b_sorted, w.expert_descs, w.gu_streams, w.gu_srow, b_tilde},
            MoeGroupedParams{u(T), u(K), u(E), u(D), u(2 * inter)}, g(E, (2 * inter + 63) / 64), 128);
        bar();
        run(pso("hy4_moe_mid_clamped_swiglu_rot_f32"), {b_tilde, w.dn_signs, b_act_rot},
            MoeMidParams{u(T * K), u(inter), 128u, limit}, g(inter / 128, T * K), 32);
    }

    void encode_expert_down(const LayerWeights& w, int T) {
        const int K = cfg.num_experts_per_tok, D = cfg.routed_expert_hidden_size, inter = cfg.moe_intermediate_size, E = cfg.n_routed_experts;
        if (T == 1) {
            struct { uint32_t T, K_top, E, D, inter; } dp{1u, u(K), u(E), u(D), u(inter)};
            run(pso("hy4_fitq2_moe_dn_t1_sc", w.dn_code),
                {b_act_rot, b_ids, b_wts, w.expert_descs, w.dn_streams, w.dn_srow, b_dn_tilde},
                dp, g(D / 64, K), 256);
            bar();
            run(pso("fitq_qwen4_moe_reduce_only_bf16"), {b_dn_tilde, b_lat_out}, MoeSumParams{1u, u(K), u(D), 0u},
                g((D / 4 + 127) / 128, 1), 128);
            return;
        }
        if (T < kGroupedMinRows) {
            struct { uint32_t T, K_top, E, D, inter; } dp{u(T), u(K), u(E), u(D), u(inter)};
            run_indirect(pso("hy4_fitq2_moe_dn_active_sc", w.dn_code),
                         {b_act_rot, b_wts, b_off, b_cnt, b_sorted, b_active, w.expert_descs, w.dn_streams, w.dn_srow, b_dn_tilde},
                         dp, Buf(b_moe_grids, 12u), 256);
            bar();
            run(pso("fitq_qwen4_moe_reduce_only_bf16"), {b_dn_tilde, b_lat_out}, MoeSumParams{u(T), u(K), u(D), 0u},
                g((D / 4 + 127) / 128, T), 128);
            return;
        }
        run(pso("hy4_moe_gather_rows_half"), {b_act_rot, b_sorted, b_expert_in}, GatherParams{u(inter), 1u}, g(T * K), 128);
        bar();
        run(pso("hy4_moe_grouped_dn_f32", w.dn_code),
            {b_expert_in, b_off, b_cnt, b_sorted, w.expert_descs, w.dn_streams, w.dn_srow, b_dn_tilde},
            MoeGroupedParams{u(T), u(K), u(E), u(inter), u(D)}, g(E, (D + 63) / 64), 128);
        bar();
        run(pso("hy4_moe_reduce_bf16"), {b_dn_tilde, b_wts, b_lat_out}, MoeReduceParams{u(T), u(K), u(D)}, g(T), 256);
    }

    void encode_moe(const LayerWeights& w, int T) {
        const int H = cfg.hidden_size;
        const size_t shared = static_cast<size_t>(T) * static_cast<size_t>(w.mlp.gate.N);
        rotate(w.routed_down.signs, T, H, b_norm, xr);
        dense(w.router, T, cfg.n_routed_experts, H, b_norm, b_router, true);
        bar();
        run(pso("hy4_latent_moe_route_f32"), {b_router, w.router_bias, b_ids, b_wts},
            RouteParams{u(T), u(cfg.n_routed_experts), u(cfg.num_experts_per_tok), cfg.norm_topk_prob ? 1u : 0u, cfg.routed_scaling_factor},
            g(T), 256);
        packed(w.routed_down, T, xr, b_lat_in);
        packed(w.mlp.gate, T, xr, b_mg);
        packed(w.mlp.up, T, xr, b_mu);
        bar();
        rotate(w.expert_signs, T, cfg.routed_expert_hidden_size, b_lat_in, xr2, true);
        swiglu(shared, b_mg, b_mu, b_ma);
        stage("moe.in");
        encode_experts(w, T);
        rotate(w.mlp.down.signs, T, w.mlp.down.K, b_ma, xr);
        stage("moe.gate_up");
        encode_expert_down(w, T);
        stage("moe.down");
        packed(w.mlp.down, T, xr, b_shared);
        rotate(w.routed_up.signs, T, cfg.routed_expert_hidden_size, b_lat_out, xr2);
        bar();
        packed(w.routed_up, T, xr2, b_out);
        bar();
        const size_t n = static_cast<size_t>(T) * static_cast<size_t>(H);
        run(pso("hy4_add_bf16"), {b_out, b_shared}, SizeParams{static_cast<uint32_t>(n)}, g((n / 4u + 255u) / 256u), 256);
        bar();
    }

    /**
     * Runs the decoder over packed rows. The last `head_rows` rows give final hidden states and FP32 logits, and with
     * `argmax` also greedy tokens; 0 rows only fill the caches. The caller has set tokens, and histories hold them.
     */
    void forward(const std::vector<Segment>& segments, const int32_t* tokens, int T, int head_rows, bool argmax) {
        if (T < 1 || T > max_rows || head_rows > kMaxRows) throw std::runtime_error("Hy4Flash: row count out of range");
        int32_t* pos = static_cast<int32_t*>(b_pos.contents);
        int32_t* slot = static_cast<int32_t*>(b_slot.contents);
        int32_t* thw = static_cast<int32_t*>(b_thw.contents);
        int32_t* group_thw = static_cast<int32_t*>(b_group_thw.contents);
        int32_t* image_rows = static_cast<int32_t*>(b_image_rows.contents);
        std::memcpy(b_tok.contents, tokens, static_cast<size_t>(T) * sizeof(int32_t));
        const int R = cfg.compressed_indexer_compress_ratio;
        ++run_id;
        pass = &segments;
        run_max_end = 0;
        for (const auto& s : segments) {
            SlotState& st = slots[static_cast<size_t>(s.slot)];
            hy4_flash_batch::record_tokens(st.history, tokens + s.row, s.len, s.pos, cfg.engram_pad_id);
            hy4_vision::chunk_image_rows(st.spans, s.pos, s.len, image_rows + s.row);
            for (int t = 0; t < s.len; ++t) {
                const int row = s.row + t, p = s.pos + t;
                pos[row] = p;
                slot[row] = s.slot;
                const auto own = position(s.slot, p), first = position(s.slot, p / R * R);
                std::copy(own.begin(), own.end(), thw + 3 * row);
                std::copy(first.begin(), first.end(), group_thw + 3 * row);
            }
            run_max_end = std::max(run_max_end, s.pos + s.len);
            st.run_id = run_id;
            st.run_row = s.row;
            st.run_head_row = s.row - (T - head_rows);
            st.run_len = s.len;
            st.run_pos = s.pos;
        }
        hash_engrams(segments, T);
        const bool ahead = T > kMaxRows;
        if (!ahead) {
            std::vector<const EngramWeights*> tables;
            for (const auto& w : layers) {
                if (w.engram.present) tables.push_back(&w.engram);
            }
            read_engram_rows(tables, T);
        }

        struct Unwind {
            Impl& m;
            bool done = false;
            ~Unwind() {
                if (!done) m.abandon();
            }
        } unwind{*this};
        const int H = cfg.hidden_size, hc = cfg.hc_mult;
        begin();
        run(pso("hy4_embed_ihc_bf16"), {b_tok, embed, b_res}, EmbedParams{u(T), u(hc), u(H), u(cfg.vocab_size)}, g(T), 256);
        bar();
        for (const auto& s : segments) {
            const SlotState& st = slots[static_cast<size_t>(s.slot)];
            const bool images = std::any_of(image_rows + s.row, image_rows + s.row + s.len, [](int32_t r) { return r >= 0; });
            if (!images) continue;
            if (st.image_embeds == nil) throw std::runtime_error("Hy4Flash: image tokens without image embeddings");
            const size_t at = static_cast<size_t>(s.row);
            run(pso("hy4_splice_image_rows_bf16"),
                {Buf(b_image_rows, at * 4u), st.image_embeds, Buf(b_res, at * static_cast<size_t>(hc * H) * 2u)},
                SpliceParams{u(s.len), u(hc), u(H)}, g(hc, s.len), 128);
        }
        stage("embed");
        bool pre_done = false;
        for (size_t l = 0; l < layers.size(); ++l) {
            const LayerWeights& w = layers[l];
            if (w.engram.present && ahead) {
                commit();
                read_engram_rows({&w.engram}, T);
                begin();
            }
            if (w.engram.present) encode_engram(w.engram, T);
            if (!pre_done) {
                encode_ihc_pre(w.hc_attn, w.attn.input_norm, T);
                bar();
            }
            pre_done = false;
            encode_attention(w, T, run_max_end);
            encode_ihc_post_pre(b_out, w.attn.post_norm, w.hc_mlp, w.attn.mlp_norm, T);
            stage("ihc");
            if (w.dense) {
                rotate(w.mlp.gate.signs, T, H, b_norm, xr);
                bar();
                encode_mlp(w.mlp, T, b_out);
                bar();
            } else {
                encode_moe(w, T);
            }
            const bool fuse_next = !layer_sink && l + 1u < layers.size() && !layers[l + 1u].engram.present &&
                                   !(T > kMaxRows && l % 4u == 3u);
            if (fuse_next) {
                const LayerWeights& next = layers[l + 1u];
                encode_ihc_post_pre(b_out, w.mlp_out_norm, next.hc_attn, next.attn.input_norm, T);
                pre_done = true;
            } else {
                encode_ihc_post(b_out, w.mlp_out_norm, T);
            }
            stage("mlp.out");
            if (layer_sink) {
                finish();
                layer_sink(static_cast<int>(l), T, static_cast<const uint16_t*>(b_res.contents));
                begin();
            }
            if (T > kMaxRows && l % 4u == 3u) {
                commit();
                begin();
            }
        }
        if (head_rows > 0) {
            const size_t first = static_cast<size_t>(T - head_rows);
            run(pso("hy4_ihc_head_norm_bf16"),
                {Buf(b_res, first * static_cast<size_t>(hc * H) * 2u), hc_head_fn, hc_head_scale, hc_head_base, final_norm, b_final},
                ihc(head_rows), g(head_rows), 256);
            bar();
            rotate(lm_head.signs, head_rows, H, b_final, xr);
            bar();
            packed(lm_head, head_rows, xr, b_logits, true);
            bar();
            if (argmax) {
                run(pso("nc_argmax_f32_batch"), {b_logits, b_argmax}, NcArgmaxParams{u(head_rows), u(cfg.vocab_size)}, g(head_rows), 1024);
            }
            stage("head");
        }
        finish();
        unwind.done = true;
    }

    /** Keeps `accepted + 1` rows of the last pass over a slot and saves the draft context of its last kept row. */
    void commit_rows(int slot_id, int committed, int accepted) {
        SlotState& s = slots[static_cast<size_t>(slot_id)];
        if (static_cast<int>(s.history.size()) > committed) s.history.resize(static_cast<size_t>(std::max(0, committed)));
        if (!dfly_loaded || accepted < 0 || s.run_id != run_id || accepted >= s.run_len) return;
        const size_t H = static_cast<size_t>(cfg.hidden_size), topk = static_cast<size_t>(cfg.compressed_indexer_candidate_topk);
        const size_t slot_at = static_cast<size_t>(slot_id);
        const int head_row = s.run_head_row + accepted;
        if (head_row < 0) return;
        std::memcpy(static_cast<uint16_t*>(b_slot_hidden.contents) + slot_at * H,
                    static_cast<const uint16_t*>(b_final.contents) + static_cast<size_t>(head_row) * H, H * 2u);
        s.target_topk_len = s.run_pos + accepted + 1 > static_cast<int>(topk) ? static_cast<int>(topk) : 0;
        for (size_t i = 0; s.target_topk_len > 0 && i < b_slot_topk.size(); ++i) {
            const LayerWeights& w = layers[static_cast<size_t>(dcfg.target_index_layers[i])];
            std::memcpy(static_cast<int32_t*>(b_slot_topk[i].contents) + slot_at * topk,
                        static_cast<const int32_t*>(b_dfly_topk[static_cast<size_t>(w.dfly_index)].contents) +
                            static_cast<size_t>(s.run_row + accepted) * topk,
                        topk * 4u);
        }
    }

    /** One slot to draft for. */
    struct DraftJob {
        int slot = 0;
        int32_t anchor = 0;
        int pos = 0;
    };

    void encode_draft_layer(size_t i, const std::vector<DraftJob>& jobs, int Q) {
        const AttentionWeights& a = dfly.attn[i];
        const LayerWeights& target = layers[static_cast<size_t>(dcfg.target_kv_layers[i])];
        const int H = cfg.hidden_size, N = static_cast<int>(jobs.size()) * Q, topk = dcfg.target_index_topk;
        const float eps = dcfg.rms_norm_eps;
        rmsnorm(N, H, eps, d_h, a.input_norm, d_norm);
        bar();
        rotate(a.q_a.signs, N, H, d_norm, xr);
        bar();
        packed(a.q_a, N, xr, b_qa);
        packed(a.kv_a, N, xr, b_kva);
        packed(a.gate, N, xr, b_gate);
        bar();
        rmsnorm(N, cfg.q_lora_rank, eps, b_qa, a.q_a_norm, b_qan);
        run(pso("hy4_mla_prep_kv_rope_bf16"), {b_kva, a.kv_a_norm, freq_sparse, axes, d_thw, d_pos, d_slot, d_kv},
            kv_params(N, Q, eps), g(N), 128);
        bar();
        rotate(a.q_b.signs, N, cfg.q_lora_rank, b_qan, xr2);
        bar();
        packed(a.q_b, N, xr2, b_qb);
        const size_t width = static_cast<size_t>(topk + dcfg.context_local_window + Q);
        std::vector<bool> reuse;
        for (size_t j = 0; j < jobs.size(); ++j) {
            const DraftJob& job = jobs[j];
            const int len = slots[static_cast<size_t>(job.slot)].target_topk_len;
            reuse.push_back(len > 0 && job.pos > topk + dcfg.context_local_window);
            if (!reuse.back()) continue;
            run(pso("hy4_dfly_build_reuse_indices"),
                {Buf(b_slot_topk[i], static_cast<size_t>(job.slot) * static_cast<size_t>(topk) * 4u),
                 Buf(d_reuse, j * static_cast<size_t>(Q) * width * 4u)},
                ReuseIndexParams{u(Q), u(topk), u(dcfg.context_local_window), job.pos}, g(Q), 64);
        }
        bar();
        encode_absorb(a, N, freq_sparse, d_thw);
        bar();
        for (size_t j = 0; j < jobs.size(); ++j) {
            const DraftJob& job = jobs[j];
            const size_t row = j * static_cast<size_t>(Q) * static_cast<size_t>(a.heads);
            const size_t kv = static_cast<size_t>(job.slot) * static_cast<size_t>(target.kv_cap);
            run(kv_pso("hy4_dfly_mla_attn_reuse_fp8"),
                {Buf(b_q, row * kKvStride * 2u), Buf(target.kv, kv * kKvStride * (kv_fp8 ? 1u : 2u)), Buf(target.kv_scale, kv * 8u),
                 Buf(d_kv, j * static_cast<size_t>(Q) * kKvStride * 2u), a.sink, Buf(d_reuse, j * static_cast<size_t>(Q) * width * 4u),
                 Buf(b_lat, row * kKvRank * 2u)},
                ReuseAttnParams{u(Q), u(a.heads), kKvRank, u(cfg.qk_rope_head_dim), job.pos,
                                reuse[j] ? static_cast<uint32_t>(width) : 0u, cfg.attention_softmax_scale(0)},
                g(a.heads, Q), 256);
        }
        bar();
        encode_attention_out(a, N);
        run(pso("hy4_rmsnorm_add_bf16"), {b_out, a.post_norm, d_h}, NormParams{u(N), u(H), eps}, g(N), 256);
        bar();
        rmsnorm(N, H, eps, d_h, a.mlp_norm, d_norm);
        bar();
        rotate(dfly.mlp[i].gate.signs, N, H, d_norm, xr);
        bar();
        encode_mlp(dfly.mlp[i], N, b_out);
        bar();
        const size_t n = static_cast<size_t>(N) * static_cast<size_t>(H);
        run(pso("hy4_add_bf16"), {d_h, b_out}, SizeParams{static_cast<uint32_t>(n)}, g((n / 4u + 255u) / 256u), 256);
        bar();
    }

    /** Drafts `k` tokens for each job in one submission. Results are `[k, jobs]` in `d_prev` (after its first row) and `d_conf`. */
    void draft(const std::vector<DraftJob>& jobs, int k) {
        const int G = static_cast<int>(jobs.size()), Q = dcfg.query_width(k), N = G * Q, H = cfg.hidden_size, V = cfg.vocab_size;
        const float eps = dcfg.rms_norm_eps;
        int32_t* tok = static_cast<int32_t*>(d_tok.contents);
        int32_t* pos = static_cast<int32_t*>(d_pos.contents);
        int32_t* block = static_cast<int32_t*>(d_slot.contents);
        int32_t* thw = static_cast<int32_t*>(d_thw.contents);
        int32_t* rows = static_cast<int32_t*>(d_rows.contents);
        int32_t* prev = static_cast<int32_t*>(d_prev.contents);
        uint16_t* hidden = static_cast<uint16_t*>(d_fused.contents);
        for (int j = 0; j < G; ++j) {
            const DraftJob& job = jobs[static_cast<size_t>(j)];
            std::vector<int32_t> ids;
            std::vector<int> positions;
            hy4_flash_dfly_ref::build_query_block(job.anchor, job.pos, k, dcfg, ids, positions);
            for (int q = 0; q < Q; ++q) {
                const int row = j * Q + q;
                tok[row] = ids[static_cast<size_t>(q)];
                pos[row] = q;
                block[row] = j;
                const auto p = position(job.slot, job.pos + q);
                std::copy(p.begin(), p.end(), thw + 3 * row);
            }
            for (int step = 0; step < k; ++step) rows[step * G + j] = j * Q + dcfg.slot_offset() + step;
            prev[j] = job.anchor;
            std::memcpy(hidden + static_cast<ptrdiff_t>(j) * H,
                        static_cast<const uint16_t*>(b_slot_hidden.contents) + static_cast<ptrdiff_t>(job.slot) * H,
                        static_cast<size_t>(H) * 2u);
        }
        struct DraftScope {
            bool& flag;
            DraftScope(bool& f) : flag(f) { flag = true; }
            ~DraftScope() { flag = false; }
        } draft_scope{in_draft};
        begin();
        run(pso("hy4_embed_ihc_bf16"), {d_tok, embed, d_h}, EmbedParams{u(N), 1u, u(H), u(V)}, g(N), 256);
        bar();
        run(pso("hy4_dfly_mtp_fusion_prep_bf16"), {d_h, d_fused, dfly.enorm, dfly.hnorm, d_comb},
            FusionPrepParams{u(G), u(Q), u(H), eps}, g(2, G), 128);
        bar();
        dense(dfly.eh_proj, G, H, 2 * H, d_comb, d_fused);
        bar();
        run(pso("hy4_dfly_mtp_fusion_add_bf16"), {d_h, d_fused, dfly.gate0, dfly.gate1, dfly.gate2},
            FusionAddParams{u(G), u(Q), u(H), dcfg.is_fuse012() ? 1u : 0u}, g(G), 128);
        bar();
        for (size_t i = 0; i < dfly.attn.size(); ++i) encode_draft_layer(i, jobs, Q);
        rmsnorm(N, H, eps, d_h, dfly.final_norm, d_norm);
        bar();
        run(pso("hy4_gather_rows_bf16"), {d_rows, d_norm, d_step}, NormParams{u(k * G), u(H), 0.0f}, g(k * G), 256);
        bar();
        rotate(lm_head.signs, k * G, H, d_step, xr);
        bar();
        packed(lm_head, k * G, xr, b_logits, true);
        stage("draft.head");
        const int inter = dcfg.logit_correction_intermediate_size, rank = dcfg.logit_correction_rank;
        const bool correct = dcfg.enable_logit_correction;
        struct StridedParams { uint32_t M, N, K, ldw, w_off; };
        if (correct) {
            const int total_steps = k * G;
            rmsnorm(total_steps, H, eps, d_step, dfly.lc_hidden_norm, d_norm);
            bar();
            run(pso("hy4_bf16_linear_strided_t"), {d_norm, dfly.lc_gate, d_lc_gate_h},
                StridedParams{u(total_steps), u(inter), u(H), u(2 * H), 0u}, g((static_cast<size_t>(inter) + 3u) / 4u), 128);
            run(pso("hy4_bf16_linear_strided_t"), {d_norm, dfly.lc_up, d_lc_up_h},
                StridedParams{u(total_steps), u(inter), u(H), u(2 * H), 0u}, g((static_cast<size_t>(inter) + 3u) / 4u), 128);
            bar();
        }
        for (int step = 0; step < k; ++step) {
            const size_t at = static_cast<size_t>(step) * static_cast<size_t>(G);
            const Buf hidden_rows(d_step, at * static_cast<size_t>(H) * 2u), logits(b_logits, at * static_cast<size_t>(V) * 4u);
            const float scale = correct && !dfly.lc_scale.empty() ? dfly.lc_scale.at(static_cast<size_t>(step)) : 1.0f;
            if (correct) {
                run(pso("hy4_dfly_lc_embed_norm_bf16"), {embed, Buf(d_prev, at * 4u), dfly.lc_embed_norm, d_comb},
                    LcPrepParams{u(G), u(H), u(V), eps}, g(G), 128);
                bar();
                run(pso("hy4_bf16_linear_strided_t"), {d_comb, dfly.lc_gate, b_mg},
                    StridedParams{u(G), u(inter), u(H), u(2 * H), u(H)}, g((static_cast<size_t>(inter) + 3u) / 4u), 128);
                run(pso("hy4_bf16_linear_strided_t"), {d_comb, dfly.lc_up, b_mu},
                    StridedParams{u(G), u(inter), u(H), u(2 * H), u(H)}, g((static_cast<size_t>(inter) + 3u) / 4u), 128);
                bar();
                const size_t n_lc = static_cast<size_t>(G) * static_cast<size_t>(inter);
                run(pso("hy4_dfly_swiglu_add_bf16"),
                    {b_mg, b_mu, Buf(d_lc_gate_h, at * static_cast<size_t>(inter) * 2u), Buf(d_lc_up_h, at * static_cast<size_t>(inter) * 2u), b_ma},
                    SwigluParams{static_cast<uint32_t>(n_lc), 0.0f}, g((n_lc + 255u) / 256u), 256);
                bar();
                dense(dfly.lc_down, G, rank, inter, b_ma, d_low);
                bar();
                run(pso("hy4_dfly_lc_out_add_f32"), {d_low, dfly.lc_out, logits}, LcOutParams{u(G), u(rank), u(V), scale},
                    g((static_cast<size_t>(V) + 3u) / 4u), 128);
            }
            if (dfly.conf_w != nil) {
                run(pso("hy4_dfly_confidence_head_f32"), {hidden_rows, d_low, dfly.conf_w, Buf(d_conf, at * 4u)},
                    ConfidenceParams{u(G), u(H), u(rank), correct && dcfg.confidence_head_with_lc ? 1u : 0u, dfly.conf_bias, scale}, g(G), 128);
            }
            bar();
            run(pso("nc_argmax_f32_batch"), {logits, Buf(d_prev, (at + static_cast<size_t>(G)) * 4u)}, NcArgmaxParams{u(G), u(V)}, g(G), 1024);
            bar();
        }
        stage("draft.steps");
        finish();
    }

    void vit_linear(const Affine& w, size_t n, int in, int out, id<MTLBuffer> x, id<MTLBuffer> y) {
        run(pso("hy4_vit_linear_f32"), {x, w.w, w.b, y}, VitLinearParams{static_cast<uint32_t>(n), u(in), u(out)},
            g((static_cast<size_t>(out) + 31u) / 32u, (n + 7u) / 8u), 256);
    }

    /** Runs the vision tower and projector on one image and returns `[tokens, hidden]` BF16 rows. */
    id<MTLBuffer> encode_image(const PreprocessedImage& image) {
        const int rows = image.vit_grid_h, cols = image.vit_grid_w, H = vcfg.hidden, F = vcfg.intermediate, m = vcfg.merge;
        const size_t n = static_cast<size_t>(rows) * static_cast<size_t>(cols), uh = static_cast<size_t>(H);
        const size_t cells = n / static_cast<size_t>(m * m), merged = static_cast<size_t>(vcfg.merged_hidden());
        const size_t O = static_cast<size_t>(vcfg.out_hidden), P = static_cast<size_t>(vcfg.patch_dim());
        if (rows < 1 || cols < 1 || rows % m != 0 || cols % m != 0 || image.patches_f32.size() != n * P) {
            throw std::runtime_error("Hy4Flash: malformed image patches");
        }
        const auto temp = [&](size_t bytes) { return alloc(bytes, false, false); };
        id<MTLBuffer> patches = temp(n * P * 4u), x = temp(n * uh * 4u), normed = temp(n * uh * 4u), q = temp(n * uh * 4u);
        id<MTLBuffer> k = temp(n * uh * 4u), v = temp(n * uh * 4u), a = temp(n * uh * 4u), f = temp(n * static_cast<size_t>(F) * 4u);
        id<MTLBuffer> out = temp(static_cast<size_t>(image.num_tokens()) * O * 2u);
        if (static_cast<size_t>(image.num_tokens()) != cells + static_cast<size_t>(rows / m)) {
            throw std::runtime_error("Hy4Flash: image token count does not match its grid");
        }
        std::memcpy(patches.contents, image.patches_f32.data(), n * P * 4u);
        const uint32_t un = static_cast<uint32_t>(n);
        const SizeParams all{static_cast<uint32_t>(n * uh)};
        const MTLSize all_groups = g((n * uh + 255u) / 256u);
        const VitNormParams norm{un, u(H), vcfg.norm_eps};
        begin();
        run(pso("hy4_vit_embed_f32"), {patches, vit.patch.w, vit.patch.b, vit.position, x},
            VitEmbedParams{u(rows), u(cols), static_cast<uint32_t>(P), u(H), u(vcfg.position_edge)}, g((uh + 31u) / 32u, n), 32);
        bar();
        for (const VitBlock& b : vit.blocks) {
            run(pso("hy4_vit_layernorm_f32"), {x, b.norm1.w, b.norm1.b, normed}, norm, g(n), 128);
            bar();
            vit_linear(b.q, n, H, H, normed, q);
            vit_linear(b.k, n, H, H, normed, k);
            vit_linear(b.v, n, H, H, normed, v);
            bar();
            for (size_t at = 0; at < n; at += 512u) {
                run(pso("hy4_vit_attn_f32"), {q, k, v, a}, VitAttnParams{un, u(vcfg.heads), u(vcfg.head_dim()), static_cast<uint32_t>(at)},
                    g(vcfg.heads, std::min<size_t>(512u, n - at)), 32);
            }
            bar();
            vit_linear(b.o, n, H, H, a, q);
            bar();
            run(pso("hy4_vit_add_f32"), {x, q}, all, all_groups, 256);
            bar();
            run(pso("hy4_vit_layernorm_f32"), {x, b.norm2.w, b.norm2.b, normed}, norm, g(n), 128);
            bar();
            vit_linear(b.fc1, n, H, F, normed, f);
            bar();
            run(pso("hy4_vit_gelu_f32"), {f}, SizeParams{static_cast<uint32_t>(n * static_cast<size_t>(F))},
                g((n * static_cast<size_t>(F) + 255u) / 256u), 256);
            bar();
            vit_linear(b.fc2, n, F, H, f, q);
            bar();
            run(pso("hy4_vit_add_f32"), {x, q}, all, all_groups, 256);
            commit();
            begin();
        }
        run(pso("hy4_vit_merge_gather_f32"), {x, vit.norm, normed}, VitGatherParams{u(rows), u(cols), u(H), u(m), vcfg.norm_eps}, g(n), 128);
        bar();
        vit_linear(vit.proj0, cells, vcfg.merged_hidden(), vcfg.merged_hidden(), normed, q);
        bar();
        run(pso("hy4_vit_gelu_f32"), {q}, SizeParams{static_cast<uint32_t>(cells * merged)}, g((cells * merged + 255u) / 256u), 256);
        bar();
        vit_linear(vit.proj2, cells, vcfg.merged_hidden(), vcfg.out_hidden, q, k);
        bar();
        run(pso("hy4_vit_write_rows_bf16"), {k, vit.newline, out}, VitRowsParams{u(rows / m), u(cols / m), u(vcfg.out_hidden)},
            g(cols / m + 1, rows / m), 128);
        finish();
        return out;
    }

    id<MTLBuffer> image_embeddings(const PreprocessedImage& image) {
        for (const auto& [hash, rows] : image_cache) {
            if (hash == image.content_hash && hash != 0u) return rows;
        }
        id<MTLBuffer> rows = encode_image(image);
        image_cache.emplace_back(image.content_hash, rows);
        if (image_cache.size() > kImageCacheEntries) image_cache.pop_front();
        return rows;
    }
};

Hy4FlashModel::Hy4FlashModel() : impl(std::make_unique<Impl>()) {}
Hy4FlashModel::~Hy4FlashModel() = default;

bool Hy4FlashModel::dfly_active() const noexcept { return draft_k > 0 && impl->dfly_loaded; }
bool Hy4FlashModel::has_vision() const { return impl->vit_loaded; }

void Hy4FlashModel::load(const std::string& model_path, int max_seq, int max_chunk_in, int n_slots) {
    @autoreleasepool {
        const auto t0 = std::chrono::steady_clock::now();
        model_dir_ = model_path;
        if (tp_size != 1) throw std::runtime_error("Hy4Flash Metal runs on a single device");
        cfg = Hy4FlashConfig::load(model_path);
        dfly_cfg = Hy4FlashDFlyConfig::load(model_path, cfg);
        max_seq_len = max_seq;
        max_chunk = std::max(max_chunk_in, kMaxRows);
        max_batch_tokens = max_chunk;
        max_slots = std::max(1, n_slots);
        num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
        num_snapshots = 0;
        if (draft_k > 0 && !dfly_cfg.enabled()) draft_k = 0;
        if (draft_k > 0) draft_k = std::min(draft_k, dfly_cfg.max_speculative_tokens());

        Impl& m = *impl;
        m.cfg = cfg;
        m.dcfg = dfly_cfg;
        m.kv_fp8 = kv_fp8;
        m.max_seq = max_seq_len;
        m.max_rows = max_chunk;
        m.n_slots = max_slots;
        m.max_groups = (max_seq_len + cfg.compressed_indexer_compress_ratio - 1) / cfg.compressed_indexer_compress_ratio;
        m.token_cap = cfg.idx_token_k_capacity(max_seq_len, max_chunk);
        m.archive.open(model_path);
        hy4_fitq2::validate_layout(m.archive.manifest(), cfg, dfly_cfg);
        const auto read_json = [&](const char* file) {
            std::ifstream f(std::filesystem::path(model_path) / file, std::ios::binary);
            std::ostringstream text;
            text << f.rdbuf();
            return f ? json::parse(text.str()) : json::Value();
        };
        m.vcfg = hy4_vision::parse_config(read_json("config.json"), read_json("processor_config.json"));
        hy4_metal::check_text_geometry(cfg, dfly_cfg);
        hy4_metal::check_vision_geometry(m.vcfg, cfg.hidden_size);
        m.init_device();
        m.profile = profile_stages;
        const size_t scratch = m.allocate_scratch(true);
        m.check_memory(scratch, draft_k > 0);
        m.load_weights(draft_k > 0);
        m.allocate_scratch(false);
        m.allocate_caches();
        m.freq_sparse = m.upload(Impl::inverse_frequencies(cfg.rope_theta_sparse, cfg.qk_rope_head_dim));
        m.freq_swa = m.upload(Impl::inverse_frequencies(cfg.rope_theta_swa, cfg.swa_qk_rope_head_dim));
        if (cfg.mrope_section.size() != 3u) throw std::runtime_error("Hy4Flash: mrope_section must have three entries");
        m.axes = m.upload(hy4_vision::rope_axes({cfg.mrope_section[0], cfg.mrope_section[1], cfg.mrope_section[2]}));
        m.slots.assign(static_cast<size_t>(max_slots), {});
        m.commit_residency();
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[hy4_flash metal] ready in %.1f s: %.2f GiB on the GPU, seq=%d slots=%d chunk=%d dfly_k=%d vision=on kv=%s %.2f GiB\n",
                seconds, m.allocated / kGiB, max_seq_len, max_slots, max_chunk, draft_k, kv_fp8 ? "fp8" : "bf16",
                static_cast<double>(cfg.kv_cache_bytes_per_slot(max_seq_len, max_chunk, kv_fp8)) * max_slots / kGiB);
    }
}

void Hy4FlashModel::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    SlotState& s = impl->slots[static_cast<size_t>(slot_id)];
    s.history.clear();
    s.target_topk_len = 0;
}

void Hy4FlashModel::fill_runtime_profile(RuntimeProfile& p) const {
    p.kv_format = kv_fp8 ? "FP8" : "BF16";
    p.weight_format = "FITQ2";
    p.unified_memory = true;
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache_enabled();
}

bool Hy4FlashModel::supports_slot_state_spill() const {
    return tp_size == 1 && impl && !impl->layers.empty() && !impl->slots.empty();
}

uint64_t Hy4FlashModel::slot_state_fingerprint() const {
    Sha256Hasher sha;
    const char* tag = "hy4_flash_metal_slot_v1";
    sha.update(tag, std::strlen(tag));
    if (!model_dir_.empty()) hicache_hash_checkpoint_files(sha, model_dir_);
    const uint64_t meta[] = {
        (uint64_t)cfg.vocab_size,
        (uint64_t)cfg.hidden_size,
        (uint64_t)cfg.num_hidden_layers,
        (uint64_t)cfg.kv_lora_rank,
        (uint64_t)cfg.qk_rope_head_dim,
        (uint64_t)cfg.sliding_window,
        (uint64_t)cfg.compressed_indexer_head_dim,
        (uint64_t)cfg.compressed_indexer_compress_ratio,
        (uint64_t)(kv_fp8 ? 1u : 0u),
    };
    sha.update(meta, sizeof(meta));
    return sha.finalize_u64();
}

bool Hy4FlashModel::export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) {
    if (!supports_slot_state_spill() || slot_id < 0 || slot_id >= max_slots ||
        valid_len <= 0 || valid_len > max_seq_len) {
        return false;
    }
    const Impl& m = *impl;
    Hy4SlotStateLayout lay{};
    lay.num_layers = (int)m.layers.size();
    lay.kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    lay.sliding_window = cfg.sliding_window;
    lay.max_seq_len = max_seq_len;
    lay.idx_dim = cfg.compressed_indexer_head_dim;
    lay.idx_compress_ratio = cfg.compressed_indexer_compress_ratio;
    lay.idx_token_cap = m.token_cap;
    lay.idx_pool_cap = m.max_groups;
    lay.layer_is_swa.resize((size_t)lay.num_layers);
    lay.layer_is_fp8.resize((size_t)lay.num_layers);
    lay.layer_kv_cap.resize((size_t)lay.num_layers);

    std::vector<Hy4SlotLayerHostView> views((size_t)lay.num_layers);
    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& w = m.layers[(size_t)l];
        const bool is_fp8 = !w.swa && m.kv_fp8;
        lay.layer_is_swa[(size_t)l] = w.swa;
        lay.layer_is_fp8[(size_t)l] = is_fp8;
        lay.layer_kv_cap[(size_t)l] = w.kv_cap;
        auto& v = views[(size_t)l];
        const size_t kv_elem = is_fp8 ? 1u : 2u;
        const size_t kv_slot_bytes = (size_t)w.kv_cap * (size_t)lay.kv_stride * kv_elem;
        uint8_t* kv_ptr = reinterpret_cast<uint8_t*>(w.kv.contents) + (size_t)slot_id * kv_slot_bytes;
        if (is_fp8) {
            v.kv_fp8 = kv_ptr;
            v.kv_scale = reinterpret_cast<float*>(
                reinterpret_cast<uint8_t*>(w.kv_scale.contents) + (size_t)slot_id * (size_t)w.kv_cap * 2u * sizeof(float));
        } else {
            v.kv_bf16 = reinterpret_cast<uint16_t*>(kv_ptr);
        }
        if (!w.swa) {
            v.idx_token_k = reinterpret_cast<uint16_t*>(
                reinterpret_cast<uint8_t*>(w.idx_ring.contents) + (size_t)slot_id * (size_t)m.token_cap * (size_t)lay.idx_dim * 2u);
            v.idx_pool_k = reinterpret_cast<uint16_t*>(
                reinterpret_cast<uint8_t*>(w.idx_pool.contents) + (size_t)slot_id * (size_t)m.max_groups * (size_t)lay.idx_dim * 2u);
        }
    }
    return hy4_export_slot_state_host(lay, views, m.slots[(size_t)slot_id].history, valid_len, out);
}

bool Hy4FlashModel::import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) {
    if (!supports_slot_state_spill() || slot_id < 0 || slot_id >= max_slots ||
        valid_len <= 0 || valid_len > max_seq_len) {
        return false;
    }
    Impl& m = *impl;
    Hy4SlotStateLayout lay{};
    lay.num_layers = (int)m.layers.size();
    lay.kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    lay.sliding_window = cfg.sliding_window;
    lay.max_seq_len = max_seq_len;
    lay.idx_dim = cfg.compressed_indexer_head_dim;
    lay.idx_compress_ratio = cfg.compressed_indexer_compress_ratio;
    lay.idx_token_cap = m.token_cap;
    lay.idx_pool_cap = m.max_groups;
    lay.layer_is_swa.resize((size_t)lay.num_layers);
    lay.layer_is_fp8.resize((size_t)lay.num_layers);
    lay.layer_kv_cap.resize((size_t)lay.num_layers);

    std::vector<Hy4SlotLayerHostView> views((size_t)lay.num_layers);
    for (int l = 0; l < lay.num_layers; ++l) {
        const auto& w = m.layers[(size_t)l];
        const bool is_fp8 = !w.swa && m.kv_fp8;
        lay.layer_is_swa[(size_t)l] = w.swa;
        lay.layer_is_fp8[(size_t)l] = is_fp8;
        lay.layer_kv_cap[(size_t)l] = w.kv_cap;
        auto& v = views[(size_t)l];
        const size_t kv_elem = is_fp8 ? 1u : 2u;
        const size_t kv_slot_bytes = (size_t)w.kv_cap * (size_t)lay.kv_stride * kv_elem;
        uint8_t* kv_ptr = reinterpret_cast<uint8_t*>(w.kv.contents) + (size_t)slot_id * kv_slot_bytes;
        if (is_fp8) {
            v.kv_fp8 = kv_ptr;
            v.kv_scale = reinterpret_cast<float*>(
                reinterpret_cast<uint8_t*>(w.kv_scale.contents) + (size_t)slot_id * (size_t)w.kv_cap * 2u * sizeof(float));
        } else {
            v.kv_bf16 = reinterpret_cast<uint16_t*>(kv_ptr);
        }
        if (!w.swa) {
            v.idx_token_k = reinterpret_cast<uint16_t*>(
                reinterpret_cast<uint8_t*>(w.idx_ring.contents) + (size_t)slot_id * (size_t)m.token_cap * (size_t)lay.idx_dim * 2u);
            v.idx_pool_k = reinterpret_cast<uint16_t*>(
                reinterpret_cast<uint8_t*>(w.idx_pool.contents) + (size_t)slot_id * (size_t)m.max_groups * (size_t)lay.idx_dim * 2u);
        }
    }
    auto& sl = m.slots[(size_t)slot_id];
    if (!hy4_import_slot_state_host(lay, views, sl.history, valid_len, in)) return false;
    sl.target_topk_len = 0;
    clear_slot_vision(slot_id);
    return true;
}

bool Hy4FlashModel::preprocess_images(const json::Value& request, std::vector<PreprocessedImage>& images) const {
    return hy4_vision::preprocess_request(request, impl->vcfg, images);
}

void Hy4FlashModel::prepare_slot_mrope(
    int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids, int32_t image_token_id) {
    if (image_token_id != impl->vcfg.image_token_id) throw std::runtime_error("Hy4Flash: unexpected image token id");
    SlotState& s = impl->slots.at(static_cast<size_t>(slot_id));
    const auto spans = hy4_vision::find_spans(prompt_ids, images, impl->vcfg);
    s.rope = hy4_vision::build_rope_positions(static_cast<int>(prompt_ids.size()), spans, images);
}

void Hy4FlashModel::prepare_slot_vision(
    int slot_id, const std::vector<PreprocessedImage>& images, const std::vector<int32_t>& prompt_ids, int32_t image_token_id) {
    @autoreleasepool {
        prepare_slot_mrope(slot_id, images, prompt_ids, image_token_id);
        SlotState& s = impl->slots.at(static_cast<size_t>(slot_id));
        s.spans = hy4_vision::find_spans(prompt_ids, images, impl->vcfg);
        const size_t row = static_cast<size_t>(cfg.hidden_size) * sizeof(uint16_t);
        size_t rows = 0;
        for (const auto& image : images) rows += static_cast<size_t>(image.num_tokens());
        id<MTLBuffer> all = impl->alloc(rows * row, false, false);
        for (const auto& span : s.spans) {
            const auto& image = images.at(static_cast<size_t>(span.image));
            id<MTLBuffer> one = impl->image_embeddings(image);
            std::memcpy(static_cast<uint8_t*>(all.contents) + static_cast<size_t>(span.first_row) * row, one.contents,
                        static_cast<size_t>(span.tokens) * row);
        }
        s.image_embeds = all;
    }
}

void Hy4FlashModel::clear_slot_vision(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    SlotState& s = impl->slots[static_cast<size_t>(slot_id)];
    s.spans.clear();
    s.rope = {};
    s.image_embeds = nil;
}

std::vector<uint16_t> Hy4FlashModel::encode_image(const PreprocessedImage& image) {
    @autoreleasepool {
        id<MTLBuffer> rows = impl->encode_image(image);
        const uint16_t* p = static_cast<const uint16_t*>(rows.contents);
        return std::vector<uint16_t>(p, p + static_cast<size_t>(image.num_tokens()) * static_cast<size_t>(cfg.hidden_size));
    }
}

void Hy4FlashModel::prefill(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) throw std::runtime_error("Hy4Flash: slot out of range");
    if (T < 1 || start_pos < 0 || start_pos > max_seq_len - T) throw std::runtime_error("Hy4Flash: sequence exceeds max_seq_len");
    for (int off = 0; off < T; off += max_chunk) {
        @autoreleasepool {
            const int n = std::min(max_chunk, T - off);
            const bool last = off + n == T;
            impl->forward({Segment{slot_id, start_pos + off, n, 0}}, h_tokens + off, n, last ? 1 : 0, true);
        }
    }
    impl->commit_rows(slot_id, start_pos + T, impl->slots[static_cast<size_t>(slot_id)].run_len - 1);
}

int32_t Hy4FlashModel::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    prefill(h_tokens, T, start_pos, slot_id);
    return static_cast<const int32_t*>(impl->b_argmax.contents)[0];
}

void Hy4FlashModel::forward_logits(
    const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    prefill(h_tokens, T, start_pos, slot_id);
    const float* p = static_cast<const float*>(impl->b_logits.contents);
    h_logits.assign(p, p + cfg.vocab_size);
}

template <typename F>
void Hy4FlashModel::for_each_row_group(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B, F&& f) {
    int off = 0;
    for (const auto& [first, last] : hy4_flash_batch::partition_rows(h_lens, B, kMaxRows)) {
        @autoreleasepool {
            const hy4_flash_batch::RowPlan plan = hy4_flash_batch::make_row_plan(
                h_tokens + off, h_slots + first, h_positions + first,
                h_lens != nullptr ? h_lens + first : nullptr, last - first, max_slots, max_seq_len);
            std::vector<Segment> segments;
            for (size_t s = 0; s < static_cast<size_t>(plan.n_seqs); ++s) {
                segments.push_back({plan.seq_slot[s], plan.seq_pos[s], plan.seq_len[s], plan.seq_off[s]});
            }
            impl->forward(segments, plan.tokens.data(), plan.n_rows, plan.n_rows, true);
            f(plan, first, off);
            off += plan.n_rows;
        }
    }
}

void Hy4FlashModel::check_batch_args(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B) const {
    const auto plan = hy4_flash_batch::make_row_plan(h_tokens, h_slots, h_positions, h_lens, B, max_slots, max_seq_len);
    for (const int32_t len : plan.seq_len) {
        if (len > kMaxRows) throw std::runtime_error("Hy4Flash batch: verify length exceeds the packed row limit");
    }
}

void Hy4FlashModel::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    check_batch_args(h_tokens, h_slots, h_positions, nullptr, B);
    for_each_row_group(h_tokens, h_slots, h_positions, nullptr, B, [&](const auto& plan, int first, int) {
        const int32_t* next = static_cast<const int32_t*>(impl->b_argmax.contents);
        std::copy(next, next + plan.n_rows, h_out_tokens + first);
        for (size_t s = 0; s < static_cast<size_t>(plan.n_seqs); ++s) impl->commit_rows(plan.seq_slot[s], plan.seq_pos[s] + 1, 0);
    });
}

void Hy4FlashModel::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    check_batch_args(h_tokens, h_slots, h_positions, nullptr, B);
    const size_t V = static_cast<size_t>(cfg.vocab_size);
    h_logits_flat.resize(static_cast<size_t>(B) * V);
    for_each_row_group(h_tokens, h_slots, h_positions, nullptr, B, [&](const auto& plan, int first, int) {
        std::memcpy(h_logits_flat.data() + static_cast<size_t>(first) * V, impl->b_logits.contents,
                    static_cast<size_t>(plan.n_rows) * V * sizeof(float));
        for (size_t s = 0; s < static_cast<size_t>(plan.n_seqs); ++s) impl->commit_rows(plan.seq_slot[s], plan.seq_pos[s] + 1, 0);
    });
}

void Hy4FlashModel::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps, const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    bool greedy = true;
    for (int b = 0; b < B && greedy; ++b) {
        const bool budget = think_trackers != nullptr && think_trackers[b] != nullptr && think_trackers[b]->budget > 0;
        const bool dry = dry_trackers != nullptr && dry_trackers[b] != nullptr && dry_trackers[b]->enabled();
        greedy = !(budget || dry || (temps != nullptr && temps[b] > 0.0f));
    }
    if (greedy) {
        forward_batch_decode_greedy(h_tokens, h_slots, h_positions, B, h_out_tokens);
        return;
    }
    check_batch_args(h_tokens, h_slots, h_positions, nullptr, B);
    const size_t V = static_cast<size_t>(cfg.vocab_size);
    for_each_row_group(h_tokens, h_slots, h_positions, nullptr, B, [&](const auto& plan, int first, int) {
        const float* logits = static_cast<const float*>(impl->b_logits.contents);
        for (int i = 0; i < plan.n_seqs; ++i) {
            const int b = first + i;
            int32_t bias_tok = -1;
            float bias = 0.0f;
            if (think_trackers != nullptr && think_trackers[b] != nullptr) {
                bias_tok = think_trackers[b]->end_message_id;
                bias = think_trackers[b]->end_message_bias();
            }
            std::vector<std::pair<int32_t, float>> penalties;
            if (dry_trackers != nullptr && dry_trackers[b] != nullptr && dry_trackers[b]->enabled()) {
                dry_trackers[b]->compute_penalties(nullptr, 0, penalties);
            }
            h_out_tokens[b] = sample_token(
                logits + static_cast<size_t>(i) * V, cfg.vocab_size, temps != nullptr ? temps[b] : 0.0f,
                top_ps != nullptr ? top_ps[b] : 1.0f, *rngs[b], 0.0f, bias_tok, bias, top_ks != nullptr ? top_ks[b] : 0,
                min_ps != nullptr ? min_ps[b] : 0.0f, penalties.empty() ? nullptr : &penalties);
            impl->commit_rows(plan.seq_slot[static_cast<size_t>(i)], plan.seq_pos[static_cast<size_t>(i)] + 1, 0);
        }
    });
}

void Hy4FlashModel::forward_batch_verify_ragged_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, const int32_t* h_lens, int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    check_batch_args(h_tokens, h_slots, h_positions, h_lens, B);
    for_each_row_group(h_tokens, h_slots, h_positions, h_lens, B, [&](const auto& plan, int, int off) {
        const int32_t* next = static_cast<const int32_t*>(impl->b_argmax.contents);
        for (size_t s = 0; s < static_cast<size_t>(plan.n_seqs); ++s) {
            const int32_t o = plan.seq_off[s];
            const int accepted = hy4_flash_batch::accepted_prefix(plan.tokens.data() + o, next + o, plan.seq_len[s]);
            impl->commit_rows(plan.seq_slot[s], plan.seq_pos[s] + accepted + 1, accepted);
        }
        std::copy(next, next + plan.n_rows, h_out_tokens + off);
    });
}

void Hy4FlashModel::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L, int32_t* h_out_tokens) {
    const std::vector<int32_t> lens(static_cast<size_t>(std::max(0, B)), L);
    forward_batch_verify_ragged_greedy(h_tokens, h_slots, h_positions, lens.data(), B, h_out_tokens);
}

void Hy4FlashModel::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B, int L,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, SpecVerifyResult* h_out_results, const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* q_dists,
    const float* min_ps, const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0 || L <= 0) return;
    std::vector<Hy4FlashRowSampler> samplers(static_cast<size_t>(B));
    bool greedy = true;
    for (int b = 0; b < B; ++b) {
        Hy4FlashRowSampler& p = samplers[static_cast<size_t>(b)];
        if (temps != nullptr) p.temperature = temps[b];
        if (top_ps != nullptr) p.top_p = top_ps[b];
        if (top_ks != nullptr) p.top_k = top_ks[b];
        if (min_ps != nullptr) p.min_p = min_ps[b];
        if (q_dists != nullptr) p.q_dists = q_dists[b];
        if (think_trackers != nullptr) p.think_tracker = think_trackers[b];
        if (dry_trackers != nullptr) p.dry_tracker = dry_trackers[b];
        p.rng = rngs[b];
        greedy = greedy && p.temperature <= 0.0f && p.think_tracker == nullptr && p.dry_tracker == nullptr;
    }
    const std::vector<int32_t> lens(static_cast<size_t>(B), L);
    if (greedy) {
        std::vector<int32_t> out(static_cast<size_t>(B) * static_cast<size_t>(L));
        forward_batch_verify_ragged_greedy(h_tokens, h_slots, h_positions, lens.data(), B, out.data());
        for (int b = 0; b < B; ++b) {
            const size_t o = static_cast<size_t>(b) * static_cast<size_t>(L);
            h_out_results[b] = SpecVerifyResult{};
            h_out_results[b].accepted = hy4_flash_batch::accepted_prefix(h_tokens + o, out.data() + o, L);
            h_out_results[b].next_token = out[o + static_cast<size_t>(h_out_results[b].accepted)];
        }
        return;
    }
    check_batch_args(h_tokens, h_slots, h_positions, lens.data(), B);
    const size_t V = static_cast<size_t>(cfg.vocab_size);
    for_each_row_group(h_tokens, h_slots, h_positions, lens.data(), B, [&](const auto& plan, int first, int) {
        const float* logits = static_cast<const float*>(impl->b_logits.contents);
        for (size_t s = 0; s < static_cast<size_t>(plan.n_seqs); ++s) {
            const Hy4FlashRowSampler& p = samplers[static_cast<size_t>(first) + s];
            const int32_t o = plan.seq_off[s];
            const SpecVerifyResult r = speculative_verify_sequence(
                logits + static_cast<size_t>(o) * V, plan.seq_len[s] - 1, cfg.vocab_size, plan.tokens.data() + o + 1,
                p.temperature, p.top_p, *p.rng, 0.0f, p.q_dists, p.think_tracker, p.top_k, p.min_p, p.dry_tracker);
            impl->commit_rows(plan.seq_slot[s], plan.seq_pos[s] + r.accepted + 1, r.accepted);
            h_out_results[static_cast<size_t>(first) + s] = r;
        }
    });
}

void Hy4FlashModel::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    forward_verify_greedy(h_tokens, T, start_pos, h_out_tokens, 0);
}

void Hy4FlashModel::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (T > 0) forward_batch_verify_greedy(h_tokens, &slot_id, &start_pos, 1, T, h_out_tokens);
}

SpecVerifyResult Hy4FlashModel::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos, float temperature, float top_p,
    std::mt19937& rng, const ThinkingBudgetTracker* think_tracker,
    int top_k, const std::vector<std::vector<std::pair<double, int32_t>>>* q_dists,
    float min_p, const DryRepetitionTracker* dry_tracker, int slot_id) {
    SpecVerifyResult res{};
    std::mt19937* rng_ptr = &rng;
    forward_batch_verify_sampled(
        h_tokens, &slot_id, &start_pos, 1, T, &temperature, &top_p, &rng_ptr, &think_tracker, &res,
        &top_k, &q_dists, &min_p, &dry_tracker);
    return res;
}

void Hy4FlashModel::rollback_kv_cache(int committed_seq_len, int accepted_idx, int slot_id) {
    if (slot_id >= 0 && slot_id < max_slots) impl->commit_rows(slot_id, committed_seq_len, accepted_idx);
}

void Hy4FlashModel::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_positions, const int32_t* h_slots,
    int B, int k, int32_t* h_out_drafts, const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    (void)sel_params;
    if (B <= 0 || k <= 0) return;
    for (int i = 0; i < B * k; ++i) {
        if (h_out_drafts != nullptr) h_out_drafts[i] = h_anchors[i / k];
        if (h_out_q != nullptr) h_out_q[i] = DraftTokenDist{};
    }
    if (!dfly_active()) return;
    check_batch_args(h_anchors, h_slots, h_positions, nullptr, B);
    const int k_eff = std::min(k, dfly_cfg.max_speculative_tokens()), Q = dfly_cfg.query_width(k_eff);
    const size_t group_cap = static_cast<size_t>(std::max(1, kMaxRows / Q));
    std::vector<int> group;
    const auto flush = [&]() {
        if (group.empty()) return;
        @autoreleasepool {
            std::vector<Impl::DraftJob> jobs;
            for (const int b : group) jobs.push_back({h_slots[b], h_anchors[b], h_positions[b]});
            impl->draft(jobs, k_eff);
        }
        const size_t G = group.size();
        const int32_t* tokens = static_cast<const int32_t*>(impl->d_prev.contents) + G;
        const float* conf = static_cast<const float*>(impl->d_conf.contents);
        for (size_t j = 0; j < G; ++j) {
            for (int step = 0; step < k; ++step) {
                const size_t at = static_cast<size_t>(std::min(step, k_eff - 1)) * G + j;
                const size_t dst = static_cast<size_t>(group[j]) * static_cast<size_t>(k) + static_cast<size_t>(step);
                if (h_out_drafts != nullptr) h_out_drafts[dst] = tokens[at];
                if (h_out_q == nullptr || step >= k_eff) continue;
                h_out_q[dst].ids[0] = tokens[at];
                h_out_q[dst].probs[0] = 1.0f;
                h_out_q[dst].count = 1;
                h_out_q[dst].pre_conf = dfly_cfg.enable_confidence_head ? conf[at] : 1.0f;
            }
        }
        group.clear();
    };
    for (int b = 0; b < B; ++b) {
        if (h_positions[b] + Q <= max_seq_len) group.push_back(b);
        if (group.size() == group_cap) flush();
    }
    flush();
}

void Hy4FlashModel::draft_tokens(int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id) {
    draft_tokens(anchor_tok, anchor_pos, k, h_out_drafts, slot_id, nullptr, nullptr);
}

void Hy4FlashModel::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int k, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    draft_tokens_batch(&anchor_tok, &anchor_pos, &slot_id, 1, k, h_out_drafts, sel_params, h_out_q);
}

std::vector<int32_t> Hy4FlashModel::routed_experts(int rows) const {
    const int32_t* ids = static_cast<const int32_t*>(impl->b_ids.contents);
    return {ids, ids + static_cast<ptrdiff_t>(rows) * cfg.num_experts_per_tok};
}

void Hy4FlashModel::set_layer_sink(LayerSink sink) { impl->layer_sink = std::move(sink); }

void Hy4FlashModel::reset_profile() {
    impl->profile = profile_stages;
    impl->stage_ms.clear();
}

void Hy4FlashModel::print_profile() const {
    double total = 0.0;
    for (const auto& [name, s] : impl->stage_ms) total += s.first;
    for (const auto& [name, s] : impl->stage_ms) {
        fprintf(stderr, "[hy4_flash profile] %-12s %9.2f ms %5.1f%% (%d)\n", name.c_str(), s.first, 100.0 * s.first / std::max(total, 1e-9), s.second);
    }
}

}
