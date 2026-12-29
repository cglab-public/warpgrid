// Deterministic Hardware-Physics Optimizer, Dynamic HiCache Page-Cache Protection,
// and Offload Prefill Checkpoint Wave-Guard Tests
static void test_hicache_page_cache_reserve_for_nvme_ple() {
    ink::HiCacheBudgetRequest req{};
    req.low_mem = true;
    req.unified_memory = false;
    req.vram_total_gib = 6.0;
    req.host_mem_avail_gib = 18.0;
    req.host_mem_known = true;
    req.requested_ram_gb = -1.0;
    req.os_headroom_gb = 4.0;
    req.max_slots = 1;
    req.max_seq_len = 65536;
    req.bytes_per_block = 696320;
    req.bytes_per_snapshot = 64u * 1024u * 1024u;

    // Without NVMe offload tables: 14 GiB safe_avail -> min(7.0, 4.0) = 4.0 GiB
    auto plan_no_nvme = ink::compute_hicache_plan(req);
    EXPECT_TRUE(plan_no_nvme.enabled && plan_no_nvme.host_backed);
    EXPECT_TRUE(std::fabs(plan_no_nvme.page_cache_reserve_gib) < 1e-6);
    EXPECT_TRUE(std::fabs(plan_no_nvme.budget_gib - 4.0) < 1e-6);

    // With 19.3 GiB NVMe PLE offload on HMB/DRAM-less SSD and tighter RAM (12 GiB avail):
    // safe_avail = 8.0 GiB, reserve = min(19.3 * 0.30, 8.0 * 0.45) = 3.6 GiB -> eff_safe = 4.4 -> budget = 2.2 GiB
    req.host_mem_avail_gib = 12.0;
    req.nvme_offload_gib = 19.3;
    req.nvme_hmb_suspected = true;
    auto plan_hmb = ink::compute_hicache_plan(req);
    EXPECT_TRUE(plan_hmb.enabled && plan_hmb.host_backed);
    EXPECT_TRUE(plan_hmb.page_cache_reserve_gib > 3.5 && plan_hmb.page_cache_reserve_gib < 3.7);
    EXPECT_TRUE(plan_hmb.budget_gib > 2.1 && plan_hmb.budget_gib < 2.3);
}

static void test_offload_prefill_checkpoints_and_reuse_tracker() {
    // Resident mode (offload_mode=false): keeps speculative cp_wide & cp_prev
    auto cps_res = ink::plan_prefill_checkpoints(1990, 1990, 0, 0, false, 16, 0, false);
    EXPECT_EQ(cps_res.size(), 3u);

    // Hybrid/3-tier offload mode (offload_mode=true): drops speculative cp_wide & cp_prev -> only cp_end!
    auto cps_off = ink::plan_prefill_checkpoints(1990, 1990, 0, 0, false, 16, 0, true);
    EXPECT_EQ(cps_off.size(), 1u);
    EXPECT_EQ(cps_off[0], 1984);

    // With an explicit shared boundary in offload mode: keeps shared + cp_end (no speculative splits)
    auto cps_shared = ink::plan_prefill_checkpoints(1990, 1990, 0, 512, false, 16, 0, true);
    EXPECT_EQ(cps_shared.size(), 2u);
    EXPECT_EQ(cps_shared[0], 512);
    EXPECT_EQ(cps_shared[1], 1984);

    // PrefixReuseTracker: unseen independent prompt -> false; repeated prefix -> true!
    ink::PrefixReuseTracker tracker;
    std::vector<int64_t> p1(192);
    for (int i = 0; i < 192; ++i) p1[i] = 1000 + i;
    EXPECT_TRUE(!tracker.observe_and_check_reuse(p1, false, 0));

    // Different prompt (independent eval): still false!
    std::vector<int64_t> p2(192);
    for (int i = 0; i < 192; ++i) p2[i] = 5000 + i;
    EXPECT_TRUE(!tracker.observe_and_check_reuse(p2, false, 0));

    // Follow-up sharing the first 64-token block with p1: immediately detected as reuse!
    std::vector<int64_t> p1_followup = p1;
    p1_followup.push_back(9999);
    p1_followup[100] = 7777;
    EXPECT_TRUE(tracker.observe_and_check_reuse(p1_followup, false, 0));
}

static void test_auto_opt_rtx4050_smallbox_qwen4() {
    ink::auto_opt::HardwareProfile hw;
    hw.backend = "cuda";
    hw.gpu_count = 1;
    hw.gpu_name = "NVIDIA GeForce RTX 4050 Laptop GPU";
    hw.gpu_vram_bytes = 6ull * ink::auto_opt::kGiB;
    hw.unified_memory = false;
    hw.os_total_ram_bytes = 38ull * ink::auto_opt::kGiB;
    hw.os_avail_ram_bytes = 24ull * ink::auto_opt::kGiB;
    hw.nvme_free_bytes = 100ull * ink::auto_opt::kGiB;
    hw.cpu_threads = 16;
    hw.cpu_isa = "avx_vnni";

    ink::auto_opt::ModelProfile model;
    model.model_path = "/models/Qwen4-35B-A3B-Q3-warpgrid";
    model.arch = ink::auto_opt::ModelArch::Qwen4;
    model.weight_bytes = 15ull * ink::auto_opt::kGiB;
    model.native_context_len = 262144;
    model.is_moe = true;

    ink::auto_opt::AutoConfig cur;
    auto res = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
    EXPECT_EQ(res.config.max_slots, 1);
    EXPECT_EQ(res.config.max_seq_len, 65536);
    EXPECT_EQ(res.config.max_chunk, 2048);
    EXPECT_TRUE(res.config.low_mem);
    EXPECT_TRUE(res.config.disable_vision);
    EXPECT_EQ(res.config.kv_dtype, std::string("fp8"));
    EXPECT_TRUE(res.config.head_screen_offload);
    EXPECT_TRUE(res.config.hybrid_cpu_miss);
    EXPECT_TRUE(res.config.spec_ngram);
}
