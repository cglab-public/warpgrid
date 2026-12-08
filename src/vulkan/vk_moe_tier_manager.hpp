#pragma once
// Portable Vulkan 3-Tier Hybrid MoE Expert Manager (Intel iGPU/Arc, AMD RDNA, NVIDIA, MoltenVK):
//   Tier 1: Pre-allocated Slab-Backed VRAM Hot Expert Pool (LFU + LRU with periodic halving decay).
//           Supports all native GGUF formats (F32, Q4_0, Q4_1, Q8_0, Q4_K, Q5_K, Q6_K) AND Qwen4 /
//           Inkling Q3_G32_SYM_FP8. Runs fused gate + up -> silu_mul -> down in 1 VkBatch submit.
//   Tier 2: Host RAM / CPU fallback for cold experts below promotion threshold (zero VRAM thrashing).
//   Tier 3: NVMe/mmap backing (read on demand only when promoted or executed on CPU).
//
// Slab allocation packs many expert slots into a small number of device-local VkBufs (<= 256 MiB and
// <= maxStorageBufferRange) aligned to minStorageBufferOffsetAlignment, keeping VkDeviceMemory count
// tiny even when caching thousands of experts on high-RAM UMA machines.
#include "vulkan_kernels.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace warpgrid::vulkan {

struct VkMoeTierStats {
    uint64_t total_expert_calls = 0;
    uint64_t vram_hits = 0;
    uint64_t vram_misses = 0;
    uint64_t vram_promotions = 0;
    uint64_t vram_evictions = 0;
    uint64_t cpu_fallbacks = 0;
    uint64_t lfu_decays = 0;
    uint64_t fused_layer_submits = 0;
    uint64_t crossover_cpu_skips = 0;
    uint32_t slots_capacity = 0;
    uint32_t slots_used = 0;
    uint64_t slot_bytes = 0;
    uint64_t vram_pool_bytes = 0;

    double hit_rate() const {
        return total_expert_calls > 0 ? static_cast<double>(vram_hits) / static_cast<double>(total_expert_calls) : 0.0;
    }
};

enum class VkMoeExpertKind : uint8_t {
    GGUF = 0,
    Q3_G32_FP8 = 1,
};

struct VkMoeGgufExpertView {
    const void* gate_data = nullptr;
    uint64_t gate_bytes = 0;
    bool gate_f32 = false;
    GgufFmt gate_fmt = GgufFmt::Q4_0;

    const void* up_data = nullptr;
    uint64_t up_bytes = 0;
    bool up_f32 = false;
    GgufFmt up_fmt = GgufFmt::Q4_0;

    const void* down_data = nullptr;
    uint64_t down_bytes = 0;
    bool down_f32 = false;
    GgufFmt down_fmt = GgufFmt::Q4_0;
};

struct VkMoeQ3ExpertView {
    const uint8_t* gate_w = nullptr;
    const uint8_t* gate_s = nullptr;
    float gate_gs = 1.0f;

    const uint8_t* up_w = nullptr;
    const uint8_t* up_s = nullptr;
    float up_gs = 1.0f;

    const uint8_t* down_w = nullptr;
    const uint8_t* down_s = nullptr;
    float down_gs = 1.0f;
};

struct VkMoeGgufBatchItem {
    uint32_t expert = 0;
    VkMoeGgufExpertView view{};
    const float* x = nullptr;   // [T, D]
    uint32_t T = 0;
    float* out = nullptr;       // [T, D]
    bool executed_on_gpu = false;
};

struct VkMoeQ3BatchItem {
    uint32_t expert = 0;
    VkMoeQ3ExpertView view{};
    const float* x = nullptr;   // [T, D]
    uint32_t T = 0;
    float* out = nullptr;       // [T, D]
    bool executed_on_gpu = false;
};

class VkMoeTierManager {
public:
    VkMoeTierManager() = default;
    VkMoeTierManager(const VkMoeTierManager&) = delete;
    VkMoeTierManager& operator=(const VkMoeTierManager&) = delete;

    // Initializes the Tier-1 VRAM slab pool for GGUF routed experts.
    // max_gate_bytes, max_up_bytes, max_down_bytes: maximum raw byte size of each projection across experts.
    bool init_gguf(VkContext& ctx, const VkKernels& k, uint64_t vram_budget_bytes,
                   uint32_t num_layers, uint32_t num_experts, uint32_t hidden_dim, uint32_t expert_inter,
                   uint64_t max_gate_bytes, uint64_t max_up_bytes, uint64_t max_down_bytes,
                   uint32_t promote_threshold = 2, uint32_t decay_interval = 4096) {
        std::lock_guard<std::mutex> lk(mu_);
        reset_unlocked();
        if (num_layers == 0 || num_experts == 0 || hidden_dim == 0 || expert_inter == 0) return false;
        if (max_gate_bytes == 0 || max_up_bytes == 0 || max_down_bytes == 0) return false;

        ctx_ = &ctx;
        k_ = &k;
        kind_ = VkMoeExpertKind::GGUF;
        num_layers_ = num_layers;
        num_experts_ = num_experts;
        D_ = hidden_dim;
        inter_ = expert_inter;
        promote_threshold_ = std::max<uint32_t>(1u, promote_threshold);
        decay_interval_ = std::max<uint32_t>(64u, decay_interval);

        const uint64_t align = std::max<uint64_t>(256u, ctx.info().min_storage_offset_align);
        auto align_up = [&](uint64_t v) { return (v + align - 1u) & ~(align - 1u); };

        off_gate_w_ = 0;
        cap_gate_w_ = pad4(max_gate_bytes);
        off_up_w_ = align_up(off_gate_w_ + cap_gate_w_);
        cap_up_w_ = pad4(max_up_bytes);
        off_down_w_ = align_up(off_up_w_ + cap_up_w_);
        cap_down_w_ = pad4(max_down_bytes);
        slot_stride_ = align_up(off_down_w_ + cap_down_w_);

        return allocate_pool_unlocked(vram_budget_bytes);
    }

    // Initializes the Tier-1 VRAM slab pool for Qwen4 / Inkling Q3_G32_SYM_FP8 routed experts.
    bool init_q3_g32(VkContext& ctx, const VkKernels& k, uint64_t vram_budget_bytes,
                     uint32_t num_layers, uint32_t num_experts, uint32_t hidden_dim, uint32_t expert_inter,
                     uint32_t promote_threshold = 2, uint32_t decay_interval = 4096) {
        std::lock_guard<std::mutex> lk(mu_);
        reset_unlocked();
        if (num_layers == 0 || num_experts == 0 || hidden_dim == 0 || expert_inter == 0) return false;
        if (hidden_dim % 32u != 0 || expert_inter % 32u != 0) return false;

        ctx_ = &ctx;
        k_ = &k;
        kind_ = VkMoeExpertKind::Q3_G32_FP8;
        num_layers_ = num_layers;
        num_experts_ = num_experts;
        D_ = hidden_dim;
        inter_ = expert_inter;
        promote_threshold_ = std::max<uint32_t>(1u, promote_threshold);
        decay_interval_ = std::max<uint32_t>(64u, decay_interval);

        const uint64_t align = std::max<uint64_t>(256u, ctx.info().min_storage_offset_align);
        auto align_up = [&](uint64_t v) { return (v + align - 1u) & ~(align - 1u); };

        cap_gate_w_ = pad4(q3_g32_weight_bytes(inter_, D_));
        cap_gate_s_ = pad4(q3_g32_scale_bytes(inter_, D_));
        cap_up_w_   = cap_gate_w_;
        cap_up_s_   = cap_gate_s_;
        cap_down_w_ = pad4(q3_g32_weight_bytes(D_, inter_));
        cap_down_s_ = pad4(q3_g32_scale_bytes(D_, inter_));

        uint64_t cur = 0;
        off_gate_w_ = cur; cur = align_up(cur + cap_gate_w_);
        off_gate_s_ = cur; cur = align_up(cur + cap_gate_s_);
        off_up_w_   = cur; cur = align_up(cur + cap_up_w_);
        off_up_s_   = cur; cur = align_up(cur + cap_up_s_);
        off_down_w_ = cur; cur = align_up(cur + cap_down_w_);
        off_down_s_ = cur; cur = align_up(cur + cap_down_s_);
        slot_stride_ = cur;

        return allocate_pool_unlocked(vram_budget_bytes);
    }

    bool ready() const { return ctx_ != nullptr && slots_capacity_ > 0; }
    uint32_t slots_capacity() const { return slots_capacity_; }
    uint64_t vram_pool_bytes() const { return stats_.vram_pool_bytes; }

    // Adaptive CPU-vs-GPU crossover: tiny L3-resident experts on T=1 decode can run faster on
    // AVX2/AVX-VNNI CPU than paying Vulkan fence-sync latency. Enabled with conservative defaults
    // (skip GPU only when single-expert slot < min_gpu_slot_bytes AND batch total tokens < min_batch_tokens).
    void set_adaptive_crossover(bool enabled, uint64_t min_gpu_slot_bytes = 3ull << 20, uint32_t min_batch_tokens = 4) {
        std::lock_guard<std::mutex> lk(mu_);
        crossover_enabled_ = enabled;
        crossover_min_slot_bytes_ = min_gpu_slot_bytes;
        crossover_min_batch_tokens_ = min_batch_tokens;
    }

    VkMoeTierStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        VkMoeTierStats s = stats_;
        s.slots_capacity = slots_capacity_;
        s.slots_used = slots_used_;
        s.slot_bytes = slot_stride_;
        return s;
    }

    void reset_stats() {
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t pool = stats_.vram_pool_bytes;
        stats_ = VkMoeTierStats{};
        stats_.slots_capacity = slots_capacity_;
        stats_.slots_used = slots_used_;
        stats_.slot_bytes = slot_stride_;
        stats_.vram_pool_bytes = pool;
    }

    // Fused single-submit execution of ALL active GGUF experts in a MoE layer:
    //   - Runs all Tier-1 resident/promoted experts in ONE VkBatch (parallel gate+up -> 1 barrier ->
    //     1 unified silu_mul -> 1 barrier -> parallel down -> 1 fence wait), eliminating (K-1) fence waits.
    //   - Respects adaptive CPU-vs-GPU crossover for tiny L3-resident single-token experts.
    // Returns the number of items executed on Vulkan GPU (items[i].executed_on_gpu marks each one).
    uint32_t exec_gguf_layer_batch(uint32_t layer, std::vector<VkMoeGgufBatchItem>& items) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& it : items) it.executed_on_gpu = false;
        if (!ready() || kind_ != VkMoeExpertKind::GGUF || layer >= num_layers_ || items.empty()) return 0;

        uint32_t total_req_tokens = 0;
        for (const auto& it : items) total_req_tokens += it.T;
        if (total_req_tokens == 0) return 0;

        if (crossover_enabled_ && slot_stride_ < crossover_min_slot_bytes_ &&
            total_req_tokens < crossover_min_batch_tokens_) {
            stats_.crossover_cpu_skips += items.size();
            return 0;
        }

        struct ReadyJob {
            size_t item_idx;
            uint32_t slot;
            uint64_t x_off;
            uint64_t h_off;
            uint32_t T;
        };
        const DeviceInfo& di = ctx_->info();
        const uint64_t align = std::max<uint64_t>(256u, di.min_storage_offset_align);
        auto aup = [&](uint64_t v) { return (v + align - 1u) & ~(align - 1u); };

        std::vector<ReadyJob> jobs;
        jobs.reserve(items.size());
        uint64_t cur_x = 0, cur_h = 0;
        uint32_t gpu_tokens = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            if (it.T == 0 || it.expert >= num_experts_ || !it.x || !it.out) continue;
            if (!it.view.gate_data || !it.view.up_data || !it.view.down_data) continue;
            if (pad4(it.view.gate_bytes) > cap_gate_w_ || pad4(it.view.up_bytes) > cap_up_w_ ||
                pad4(it.view.down_bytes) > cap_down_w_)
                continue;
            const uint32_t eid = layer * num_experts_ + it.expert;
            const int32_t slot = acquire_slot_unlocked(eid, [&](uint32_t s) { upload_gguf_slot_unlocked(s, it.view); });
            if (slot < 0) continue;
            jobs.push_back(ReadyJob{i, static_cast<uint32_t>(slot), cur_x, cur_h, it.T});
            cur_x = aup(cur_x + uint64_t(it.T) * D_ * 4u);
            cur_h = aup(cur_h + uint64_t(it.T) * inter_ * 4u);
            gpu_tokens += it.T;
        }
        if (jobs.empty()) return 0;

        const uint64_t total_xb = cur_x;
        const uint64_t total_hb = cur_h;
        // Fall back to per-item exec if combined scratch would exceed maxStorageBufferRange.
        if (total_xb > di.max_storage_buffer_range || total_hb > di.max_storage_buffer_range) {
            for (const auto& j : jobs) {
                exec_slot_unlocked(j.slot, items[j.item_idx].x, j.T, items[j.item_idx].out);
                items[j.item_idx].executed_on_gpu = true;
            }
            return static_cast<uint32_t>(jobs.size());
        }

        ensure_scratch_unlocked(dx_, total_xb, false);
        ensure_scratch_unlocked(dg_, total_hb, false);
        ensure_scratch_unlocked(du_, total_hb, false);
        ensure_scratch_unlocked(dout_, total_xb, false);
        const bool x_direct = dx_.host_mapped();
        const bool o_direct = dout_.host_mapped();
        if (!x_direct) ensure_scratch_unlocked(sx_, total_xb, true);
        if (!o_direct) ensure_scratch_unlocked(sout_, total_xb, true);

        uint8_t* x_dst = static_cast<uint8_t*>(x_direct ? dx_.mapped() : sx_.mapped());
        for (const auto& j : jobs) {
            std::memcpy(x_dst + j.x_off, items[j.item_idx].x, size_t(j.T) * D_ * 4u);
        }

        const bool contiguous_h = (total_hb == uint64_t(gpu_tokens) * inter_ * 4u);
        const uint32_t need_dispatches = static_cast<uint32_t>(jobs.size() * (contiguous_h ? 3u : 4u) + 4u);
        ensure_batch_unlocked(need_dispatches);

        batch_->begin();
        if (!x_direct) batch_->copy(sx_, dx_, total_xb);

        // Phase 1: all active experts' gate + up projections in parallel before 1 barrier
        for (const auto& j : jobs) {
            const SlotMeta& sm = slots_[j.slot];
            const VkBuf& slab = slabs_[sm.slab_idx];
            const BufView xv(dx_, j.x_off, uint64_t(j.T) * D_ * 4u);
            const BufView gv(dg_, j.h_off, uint64_t(j.T) * inter_ * 4u);
            const BufView uv(du_, j.h_off, uint64_t(j.T) * inter_ * 4u);
            const BufView wg(slab, sm.slab_offset + off_gate_w_, sm.gate_bytes);
            const BufView wu(slab, sm.slab_offset + off_up_w_, sm.up_bytes);
            if (sm.gate_f32) k_->gemv_f32(*batch_, wg, xv, gv, inter_, D_, false, j.T);
            else k_->gemv_gguf(*batch_, sm.gate_fmt, wg, xv, gv, inter_, D_, false, j.T);
            if (sm.up_f32) k_->gemv_f32(*batch_, wu, xv, uv, inter_, D_, false, j.T);
            else k_->gemv_gguf(*batch_, sm.up_fmt, wu, xv, uv, inter_, D_, false, j.T);
        }
        batch_->barrier();

        // Phase 2: fused silu_mul (1 unified dispatch when aligned-contiguous, else per-job in same batch)
        if (contiguous_h) {
            k_->silu_mul(*batch_, BufView(dg_, 0, total_hb), BufView(du_, 0, total_hb),
                         BufView(dg_, 0, total_hb), gpu_tokens * inter_);
        } else {
            for (const auto& j : jobs) {
                const uint64_t hb = uint64_t(j.T) * inter_ * 4u;
                k_->silu_mul(*batch_, BufView(dg_, j.h_off, hb), BufView(du_, j.h_off, hb),
                             BufView(dg_, j.h_off, hb), j.T * inter_);
            }
        }
        batch_->barrier();

        // Phase 3: all active experts' down projections in parallel
        for (const auto& j : jobs) {
            const SlotMeta& sm = slots_[j.slot];
            const VkBuf& slab = slabs_[sm.slab_idx];
            const BufView gv(dg_, j.h_off, uint64_t(j.T) * inter_ * 4u);
            const BufView ov(dout_, j.x_off, uint64_t(j.T) * D_ * 4u);
            const BufView wd(slab, sm.slab_offset + off_down_w_, sm.down_bytes);
            if (sm.down_f32) k_->gemv_f32(*batch_, wd, gv, ov, D_, inter_, false, j.T);
            else k_->gemv_gguf(*batch_, sm.down_fmt, wd, gv, ov, D_, inter_, false, j.T);
        }
        if (!o_direct) batch_->copy(dout_, sout_, total_xb);
        batch_->end();
        batch_->submit_wait();
        ++stats_.fused_layer_submits;

        const uint8_t* o_src = static_cast<const uint8_t*>(o_direct ? dout_.mapped() : sout_.mapped());
        for (const auto& j : jobs) {
            std::memcpy(items[j.item_idx].out, o_src + j.x_off, size_t(j.T) * D_ * 4u);
            items[j.item_idx].executed_on_gpu = true;
        }
        return static_cast<uint32_t>(jobs.size());
    }

    // Fused single-submit execution of ALL active Q3_G32_SYM_FP8 experts in a MoE layer.
    uint32_t exec_q3_layer_batch(uint32_t layer, std::vector<VkMoeQ3BatchItem>& items) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& it : items) it.executed_on_gpu = false;
        if (!ready() || kind_ != VkMoeExpertKind::Q3_G32_FP8 || layer >= num_layers_ || items.empty()) return 0;

        uint32_t total_req_tokens = 0;
        for (const auto& it : items) total_req_tokens += it.T;
        if (total_req_tokens == 0) return 0;

        if (crossover_enabled_ && slot_stride_ < crossover_min_slot_bytes_ &&
            total_req_tokens < crossover_min_batch_tokens_) {
            stats_.crossover_cpu_skips += items.size();
            return 0;
        }

        struct ReadyJob {
            size_t item_idx;
            uint32_t slot;
            uint64_t x_off;
            uint64_t h_off;
            uint32_t T;
        };
        const DeviceInfo& di = ctx_->info();
        const uint64_t align = std::max<uint64_t>(256u, di.min_storage_offset_align);
        auto aup = [&](uint64_t v) { return (v + align - 1u) & ~(align - 1u); };

        std::vector<ReadyJob> jobs;
        jobs.reserve(items.size());
        uint64_t cur_x = 0, cur_h = 0;
        uint32_t gpu_tokens = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            if (it.T == 0 || it.expert >= num_experts_ || !it.x || !it.out) continue;
            if (!it.view.gate_w || !it.view.gate_s || !it.view.up_w || !it.view.up_s ||
                !it.view.down_w || !it.view.down_s)
                continue;
            const uint32_t eid = layer * num_experts_ + it.expert;
            const int32_t slot = acquire_slot_unlocked(eid, [&](uint32_t s) { upload_q3_slot_unlocked(s, it.view); });
            if (slot < 0) continue;
            jobs.push_back(ReadyJob{i, static_cast<uint32_t>(slot), cur_x, cur_h, it.T});
            cur_x = aup(cur_x + uint64_t(it.T) * D_ * 4u);
            cur_h = aup(cur_h + uint64_t(it.T) * inter_ * 4u);
            gpu_tokens += it.T;
        }
        if (jobs.empty()) return 0;

        const uint64_t total_xb = cur_x;
        const uint64_t total_hb = cur_h;
        if (total_xb > di.max_storage_buffer_range || total_hb > di.max_storage_buffer_range) {
            for (const auto& j : jobs) {
                exec_slot_unlocked(j.slot, items[j.item_idx].x, j.T, items[j.item_idx].out);
                items[j.item_idx].executed_on_gpu = true;
            }
            return static_cast<uint32_t>(jobs.size());
        }

        ensure_scratch_unlocked(dx_, total_xb, false);
        ensure_scratch_unlocked(dg_, total_hb, false);
        ensure_scratch_unlocked(du_, total_hb, false);
        ensure_scratch_unlocked(dout_, total_xb, false);
        const bool x_direct = dx_.host_mapped();
        const bool o_direct = dout_.host_mapped();
        if (!x_direct) ensure_scratch_unlocked(sx_, total_xb, true);
        if (!o_direct) ensure_scratch_unlocked(sout_, total_xb, true);

        uint8_t* x_dst = static_cast<uint8_t*>(x_direct ? dx_.mapped() : sx_.mapped());
        for (const auto& j : jobs) {
            std::memcpy(x_dst + j.x_off, items[j.item_idx].x, size_t(j.T) * D_ * 4u);
        }

        const bool contiguous_h = (total_hb == uint64_t(gpu_tokens) * inter_ * 4u);
        const uint32_t need_dispatches = static_cast<uint32_t>(jobs.size() * (contiguous_h ? 3u : 4u) + 4u);
        ensure_batch_unlocked(need_dispatches);

        batch_->begin();
        if (!x_direct) batch_->copy(sx_, dx_, total_xb);

        for (const auto& j : jobs) {
            const SlotMeta& sm = slots_[j.slot];
            const VkBuf& slab = slabs_[sm.slab_idx];
            const BufView xv(dx_, j.x_off, uint64_t(j.T) * D_ * 4u);
            const BufView gv(dg_, j.h_off, uint64_t(j.T) * inter_ * 4u);
            const BufView uv(du_, j.h_off, uint64_t(j.T) * inter_ * 4u);
            const BufView wgw(slab, sm.slab_offset + off_gate_w_, cap_gate_w_);
            const BufView wgs(slab, sm.slab_offset + off_gate_s_, cap_gate_s_);
            const BufView wuw(slab, sm.slab_offset + off_up_w_, cap_up_w_);
            const BufView wus(slab, sm.slab_offset + off_up_s_, cap_up_s_);
            k_->gemv_q3_g32_fp8(*batch_, wgw, wgs, xv, gv, inter_, D_, sm.gate_gs, false, j.T);
            k_->gemv_q3_g32_fp8(*batch_, wuw, wus, xv, uv, inter_, D_, sm.up_gs, false, j.T);
        }
        batch_->barrier();

        if (contiguous_h) {
            k_->silu_mul(*batch_, BufView(dg_, 0, total_hb), BufView(du_, 0, total_hb),
                         BufView(dg_, 0, total_hb), gpu_tokens * inter_);
        } else {
            for (const auto& j : jobs) {
                const uint64_t hb = uint64_t(j.T) * inter_ * 4u;
                k_->silu_mul(*batch_, BufView(dg_, j.h_off, hb), BufView(du_, j.h_off, hb),
                             BufView(dg_, j.h_off, hb), j.T * inter_);
            }
        }
        batch_->barrier();

        for (const auto& j : jobs) {
            const SlotMeta& sm = slots_[j.slot];
            const VkBuf& slab = slabs_[sm.slab_idx];
            const BufView gv(dg_, j.h_off, uint64_t(j.T) * inter_ * 4u);
            const BufView ov(dout_, j.x_off, uint64_t(j.T) * D_ * 4u);
            const BufView wdw(slab, sm.slab_offset + off_down_w_, cap_down_w_);
            const BufView wds(slab, sm.slab_offset + off_down_s_, cap_down_s_);
            k_->gemv_q3_g32_fp8(*batch_, wdw, wds, gv, ov, D_, inter_, sm.down_gs, false, j.T);
        }
        if (!o_direct) batch_->copy(dout_, sout_, total_xb);
        batch_->end();
        batch_->submit_wait();
        ++stats_.fused_layer_submits;

        const uint8_t* o_src = static_cast<const uint8_t*>(o_direct ? dout_.mapped() : sout_.mapped());
        for (const auto& j : jobs) {
            std::memcpy(items[j.item_idx].out, o_src + j.x_off, size_t(j.T) * D_ * 4u);
            items[j.item_idx].executed_on_gpu = true;
        }
        return static_cast<uint32_t>(jobs.size());
    }

    // Attempts Tier-1 GPU execution of a GGUF routed expert:
    //   out[t, D] = Down(SiLU(Gate(x[t])) * Up(x[t])) for t in 0..T-1.
    // Returns true if executed on Vulkan GPU (Tier-1 hit or promoted miss), false for Tier-2 CPU fallback.
    bool try_exec_gguf_expert(uint32_t layer, uint32_t expert, const VkMoeGgufExpertView& view,
                              const float* x, uint32_t T, float* out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready() || kind_ != VkMoeExpertKind::GGUF || T == 0) return false;
        if (layer >= num_layers_ || expert >= num_experts_) return false;
        if (!view.gate_data || !view.up_data || !view.down_data) return false;
        if (pad4(view.gate_bytes) > cap_gate_w_ || pad4(view.up_bytes) > cap_up_w_ || pad4(view.down_bytes) > cap_down_w_)
            return false;

        const uint32_t eid = layer * num_experts_ + expert;
        const int32_t slot = acquire_slot_unlocked(eid, [&](uint32_t s) { upload_gguf_slot_unlocked(s, view); });
        if (slot < 0) return false;
        exec_slot_unlocked(static_cast<uint32_t>(slot), x, T, out);
        return true;
    }

    // Attempts Tier-1 GPU execution of a Q3_G32_SYM_FP8 routed expert:
    //   out[t, D] = Down(SiLU(Gate(x[t])) * Up(x[t])) for t in 0..T-1.
    // Returns true if executed on Vulkan GPU (Tier-1 hit or promoted miss), false for Tier-2 CPU fallback.
    bool try_exec_q3_expert(uint32_t layer, uint32_t expert, const VkMoeQ3ExpertView& view,
                            const float* x, uint32_t T, float* out) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!ready() || kind_ != VkMoeExpertKind::Q3_G32_FP8 || T == 0) return false;
        if (layer >= num_layers_ || expert >= num_experts_) return false;
        if (!view.gate_w || !view.gate_s || !view.up_w || !view.up_s || !view.down_w || !view.down_s) return false;

        const uint32_t eid = layer * num_experts_ + expert;
        const int32_t slot = acquire_slot_unlocked(eid, [&](uint32_t s) { upload_q3_slot_unlocked(s, view); });
        if (slot < 0) return false;
        exec_slot_unlocked(static_cast<uint32_t>(slot), x, T, out);
        return true;
    }

private:
    struct SlotMeta {
        uint32_t slab_idx = 0;
        uint64_t slab_offset = 0;
        int32_t owner_eid = -1;
        uint64_t last_tick = 0;
        // GGUF per-slot format metadata
        bool gate_f32 = false, up_f32 = false, down_f32 = false;
        GgufFmt gate_fmt = GgufFmt::Q4_0, up_fmt = GgufFmt::Q4_0, down_fmt = GgufFmt::Q4_0;
        uint64_t gate_bytes = 0, up_bytes = 0, down_bytes = 0;
        // Q3_G32 per-slot tensor scales
        float gate_gs = 1.0f, up_gs = 1.0f, down_gs = 1.0f;
    };

    void reset_unlocked() {
        batch_.reset();
        batch_cap_ = 0;
        dx_ = {}; sx_ = {}; dg_ = {}; du_ = {}; dout_ = {}; sout_ = {};
        slabs_.clear();
        slots_.clear();
        expert_to_slot_.clear();
        freq_.clear();
        slots_capacity_ = 0;
        slots_used_ = 0;
        slot_stride_ = 0;
        tick_ = 0;
        stats_ = VkMoeTierStats{};
        ctx_ = nullptr;
        k_ = nullptr;
    }

    bool allocate_pool_unlocked(uint64_t vram_budget_bytes) {
        if (slot_stride_ == 0 || vram_budget_bytes < slot_stride_) return false;
        const uint64_t total_experts = static_cast<uint64_t>(num_layers_) * static_cast<uint64_t>(num_experts_);
        const uint64_t max_range = ctx_->info().max_storage_buffer_range;
        if (slot_stride_ > max_range) return false;

        const uint64_t target_slots = std::min<uint64_t>(total_experts, vram_budget_bytes / slot_stride_);
        if (target_slots == 0) return false;

        const uint64_t slab_cap = std::min<uint64_t>(256ull << 20, max_range);
        const uint64_t slots_per_slab = std::max<uint64_t>(1u, slab_cap / slot_stride_);

        uint64_t remaining = target_slots;
        uint64_t allocated_bytes = 0;
        try {
            while (remaining > 0) {
                const uint64_t take = std::min<uint64_t>(remaining, slots_per_slab);
                const uint64_t bytes = take * slot_stride_;
                const uint32_t slab_idx = static_cast<uint32_t>(slabs_.size());
                slabs_.emplace_back(*ctx_, bytes, /*host_visible=*/false);
                allocated_bytes += bytes;
                for (uint64_t j = 0; j < take; ++j) {
                    SlotMeta sm{};
                    sm.slab_idx = slab_idx;
                    sm.slab_offset = j * slot_stride_;
                    slots_.push_back(sm);
                }
                remaining -= take;
            }
            batch_cap_ = 32;
            batch_ = std::make_unique<VkBatch>(*ctx_, batch_cap_);
        } catch (const std::exception&) {
            // Partial allocation failure: keep any already-allocated slabs if at least 1 slot succeeded
            if (slots_.empty()) {
                reset_unlocked();
                return false;
            }
            if (!batch_) {
                batch_cap_ = 32;
                batch_ = std::make_unique<VkBatch>(*ctx_, batch_cap_);
            }
        }

        slots_capacity_ = static_cast<uint32_t>(slots_.size());
        slots_used_ = 0;
        expert_to_slot_.assign(static_cast<size_t>(total_experts), -1);
        freq_.assign(static_cast<size_t>(total_experts), 0);
        stats_.slots_capacity = slots_capacity_;
        stats_.slot_bytes = slot_stride_;
        stats_.vram_pool_bytes = allocated_bytes;
        return slots_capacity_ > 0;
    }

    template <class UploadFn>
    int32_t acquire_slot_unlocked(uint32_t eid, UploadFn&& upload_fn) {
        ++stats_.total_expert_calls;
        ++tick_;
        if (stats_.total_expert_calls % decay_interval_ == 0) {
            for (uint32_t& f : freq_) f >>= 1u;
            ++stats_.lfu_decays;
        }
        if (freq_[eid] < 65535u) ++freq_[eid];

        const int32_t cur = expert_to_slot_[eid];
        if (cur >= 0) {
            ++stats_.vram_hits;
            slots_[static_cast<size_t>(cur)].last_tick = tick_;
            return cur;
        }

        ++stats_.vram_misses;
        // 1) Free slot available -> populate immediately
        if (slots_used_ < slots_capacity_) {
            const uint32_t s = slots_used_++;
            upload_fn(s);
            slots_[s].owner_eid = static_cast<int32_t>(eid);
            slots_[s].last_tick = tick_;
            expert_to_slot_[eid] = static_cast<int32_t>(s);
            ++stats_.vram_promotions;
            return static_cast<int32_t>(s);
        }

        // 2) Pool full -> LFU + LRU victim selection when hotness reaches promote_threshold_
        const uint32_t my_freq = freq_[eid];
        if (my_freq < promote_threshold_) {
            ++stats_.cpu_fallbacks;
            return -1;
        }
        uint32_t victim = 0;
        uint32_t victim_freq = std::numeric_limits<uint32_t>::max();
        uint64_t victim_tick = std::numeric_limits<uint64_t>::max();
        for (uint32_t s = 0; s < slots_capacity_; ++s) {
            const int32_t owner = slots_[s].owner_eid;
            const uint32_t f = owner >= 0 ? freq_[static_cast<size_t>(owner)] : 0u;
            const uint64_t t = slots_[s].last_tick;
            if (f < victim_freq || (f == victim_freq && t < victim_tick)) {
                victim = s;
                victim_freq = f;
                victim_tick = t;
            }
        }
        const bool replace = (my_freq > victim_freq) ||
                             (my_freq == victim_freq && (tick_ - victim_tick) >= static_cast<uint64_t>(slots_capacity_));
        if (!replace) {
            ++stats_.cpu_fallbacks;
            return -1;
        }

        const int32_t old_owner = slots_[victim].owner_eid;
        if (old_owner >= 0) {
            expert_to_slot_[static_cast<size_t>(old_owner)] = -1;
            ++stats_.vram_evictions;
        }
        upload_fn(victim);
        slots_[victim].owner_eid = static_cast<int32_t>(eid);
        slots_[victim].last_tick = tick_;
        expert_to_slot_[eid] = static_cast<int32_t>(victim);
        ++stats_.vram_promotions;
        return static_cast<int32_t>(victim);
    }

    void upload_gguf_slot_unlocked(uint32_t s, const VkMoeGgufExpertView& v) {
        SlotMeta& sm = slots_[s];
        VkBuf& slab = slabs_[sm.slab_idx];
        slab.upload(v.gate_data, v.gate_bytes, sm.slab_offset + off_gate_w_);
        slab.upload(v.up_data,   v.up_bytes,   sm.slab_offset + off_up_w_);
        slab.upload(v.down_data, v.down_bytes, sm.slab_offset + off_down_w_);
        sm.gate_f32 = v.gate_f32; sm.gate_fmt = v.gate_fmt; sm.gate_bytes = pad4(v.gate_bytes);
        sm.up_f32   = v.up_f32;   sm.up_fmt   = v.up_fmt;   sm.up_bytes   = pad4(v.up_bytes);
        sm.down_f32 = v.down_f32; sm.down_fmt = v.down_fmt; sm.down_bytes = pad4(v.down_bytes);
    }

    void upload_q3_slot_unlocked(uint32_t s, const VkMoeQ3ExpertView& v) {
        SlotMeta& sm = slots_[s];
        VkBuf& slab = slabs_[sm.slab_idx];
        const uint64_t gw_b = q3_g32_weight_bytes(inter_, D_);
        const uint64_t gs_b = q3_g32_scale_bytes(inter_, D_);
        const uint64_t dw_b = q3_g32_weight_bytes(D_, inter_);
        const uint64_t ds_b = q3_g32_scale_bytes(D_, inter_);
        slab.upload(v.gate_w, gw_b, sm.slab_offset + off_gate_w_);
        slab.upload(v.gate_s, gs_b, sm.slab_offset + off_gate_s_);
        slab.upload(v.up_w,   gw_b, sm.slab_offset + off_up_w_);
        slab.upload(v.up_s,   gs_b, sm.slab_offset + off_up_s_);
        slab.upload(v.down_w, dw_b, sm.slab_offset + off_down_w_);
        slab.upload(v.down_s, ds_b, sm.slab_offset + off_down_s_);
        sm.gate_gs = v.gate_gs;
        sm.up_gs   = v.up_gs;
        sm.down_gs = v.down_gs;
    }

    void ensure_batch_unlocked(uint32_t need_dispatches) {
        if (batch_ && batch_cap_ >= need_dispatches) return;
        uint32_t cap = std::max<uint32_t>(32u, batch_cap_);
        while (cap < need_dispatches) cap *= 2u;
        batch_ = std::make_unique<VkBatch>(*ctx_, cap);
        batch_cap_ = cap;
    }

    void ensure_scratch_unlocked(VkBuf& b, uint64_t bytes, bool host_visible) {
        if (b.handle() && b.size() >= bytes) return;
        uint64_t sz = 16ull << 10;
        while (sz < bytes) sz <<= 1u;
        b = VkBuf(*ctx_, sz, host_visible);
    }

    void exec_slot_unlocked(uint32_t s, const float* x, uint32_t T, float* out) {
        const SlotMeta& sm = slots_[s];
        const VkBuf& slab = slabs_[sm.slab_idx];
        const DeviceInfo& di = ctx_->info();
        const uint64_t per_tok = std::max<uint64_t>(uint64_t(D_) * 4u, uint64_t(inter_) * 4u);
        const uint32_t tmax = static_cast<uint32_t>(std::max<uint64_t>(
            1u, std::min<uint64_t>({uint64_t(di.max_wg_count[2]), di.max_storage_buffer_range / per_tok, 1024u})));

        for (uint32_t t0 = 0; t0 < T; t0 += tmax) {
            const uint32_t tc = std::min(tmax, T - t0);
            const uint64_t xb = uint64_t(tc) * D_ * 4u;
            const uint64_t hb = uint64_t(tc) * inter_ * 4u;
            ensure_scratch_unlocked(dx_, xb, false);
            ensure_scratch_unlocked(dg_, hb, false);
            ensure_scratch_unlocked(du_, hb, false);
            ensure_scratch_unlocked(dout_, xb, false);
            const bool x_direct = dx_.host_mapped();
            const bool o_direct = dout_.host_mapped();
            if (x_direct) {
                std::memcpy(dx_.mapped(), x + size_t(t0) * D_, xb);
            } else {
                ensure_scratch_unlocked(sx_, xb, true);
                std::memcpy(sx_.mapped(), x + size_t(t0) * D_, xb);
            }
            if (!o_direct) ensure_scratch_unlocked(sout_, xb, true);

            const BufView xv(dx_, 0, xb), gv(dg_, 0, hb), uv(du_, 0, hb), ov(dout_, 0, xb);
            batch_->begin();
            if (!x_direct) batch_->copy(sx_, dx_, xb);

            if (kind_ == VkMoeExpertKind::GGUF) {
                const BufView wg(slab, sm.slab_offset + off_gate_w_, sm.gate_bytes);
                const BufView wu(slab, sm.slab_offset + off_up_w_, sm.up_bytes);
                const BufView wd(slab, sm.slab_offset + off_down_w_, sm.down_bytes);
                if (sm.gate_f32) k_->gemv_f32(*batch_, wg, xv, gv, inter_, D_, false, tc);
                else k_->gemv_gguf(*batch_, sm.gate_fmt, wg, xv, gv, inter_, D_, false, tc);
                if (sm.up_f32) k_->gemv_f32(*batch_, wu, xv, uv, inter_, D_, false, tc);
                else k_->gemv_gguf(*batch_, sm.up_fmt, wu, xv, uv, inter_, D_, false, tc);
                batch_->barrier();
                k_->silu_mul(*batch_, gv, uv, gv, tc * inter_);
                batch_->barrier();
                if (sm.down_f32) k_->gemv_f32(*batch_, wd, gv, ov, D_, inter_, false, tc);
                else k_->gemv_gguf(*batch_, sm.down_fmt, wd, gv, ov, D_, inter_, false, tc);
            } else {
                const BufView wgw(slab, sm.slab_offset + off_gate_w_, cap_gate_w_);
                const BufView wgs(slab, sm.slab_offset + off_gate_s_, cap_gate_s_);
                const BufView wuw(slab, sm.slab_offset + off_up_w_,   cap_up_w_);
                const BufView wus(slab, sm.slab_offset + off_up_s_,   cap_up_s_);
                const BufView wdw(slab, sm.slab_offset + off_down_w_, cap_down_w_);
                const BufView wds(slab, sm.slab_offset + off_down_s_, cap_down_s_);
                k_->gemv_q3_g32_fp8(*batch_, wgw, wgs, xv, gv, inter_, D_, sm.gate_gs, false, tc);
                k_->gemv_q3_g32_fp8(*batch_, wuw, wus, xv, uv, inter_, D_, sm.up_gs, false, tc);
                batch_->barrier();
                k_->silu_mul(*batch_, gv, uv, gv, tc * inter_);
                batch_->barrier();
                k_->gemv_q3_g32_fp8(*batch_, wdw, wds, gv, ov, D_, inter_, sm.down_gs, false, tc);
            }

            if (!o_direct) batch_->copy(dout_, sout_, xb);
            batch_->end();
            batch_->submit_wait();

            const float* src = static_cast<const float*>(o_direct ? dout_.mapped() : sout_.mapped());
            std::memcpy(out + size_t(t0) * D_, src, xb);
        }
    }

    VkContext* ctx_ = nullptr;
    const VkKernels* k_ = nullptr;
    VkMoeExpertKind kind_ = VkMoeExpertKind::GGUF;
    uint32_t num_layers_ = 0, num_experts_ = 0, D_ = 0, inter_ = 0;
    uint32_t promote_threshold_ = 2, decay_interval_ = 4096;

    uint64_t off_gate_w_ = 0, cap_gate_w_ = 0, off_gate_s_ = 0, cap_gate_s_ = 0;
    uint64_t off_up_w_ = 0, cap_up_w_ = 0, off_up_s_ = 0, cap_up_s_ = 0;
    uint64_t off_down_w_ = 0, cap_down_w_ = 0, off_down_s_ = 0, cap_down_s_ = 0;
    uint64_t slot_stride_ = 0;

    std::vector<VkBuf> slabs_;
    std::vector<SlotMeta> slots_;
    std::vector<int32_t> expert_to_slot_;
    std::vector<uint32_t> freq_;
    uint32_t slots_capacity_ = 0, slots_used_ = 0;
    uint64_t tick_ = 0;

    std::unique_ptr<VkBatch> batch_;
    uint32_t batch_cap_ = 0;
    bool crossover_enabled_ = false;
    uint64_t crossover_min_slot_bytes_ = 3ull << 20;
    uint32_t crossover_min_batch_tokens_ = 4;
    VkBuf dx_, sx_, dg_, du_, dout_, sout_;
    VkMoeTierStats stats_{};
    mutable std::mutex mu_;
};

}  // namespace warpgrid::vulkan
