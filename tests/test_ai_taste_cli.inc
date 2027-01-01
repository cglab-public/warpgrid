#include "../src/auto_optimize.hpp"
#include "../src/diagnostics.hpp"
#include "../src/recipes.hpp"
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace ai_taste_cli_tests {

static void test_platform_classification() {
    ink::auto_opt::HardwareProfile spark;
    spark.backend = "cuda";
    spark.gpu_count = 2;
    spark.gpu_name = "NVIDIA GB10";
    spark.gpu_arch = "sm_121a";
    spark.unified_memory = true;
    EXPECT_EQ(ink::auto_opt::classify_hardware_platform(spark), ink::auto_opt::HardwarePlatform::DgxSpark);
    EXPECT_EQ(std::string(ink::auto_opt::hardware_platform_name(ink::auto_opt::HardwarePlatform::DgxSpark)), std::string("dgx-spark"));

    ink::auto_opt::HardwareProfile strix;
    strix.backend = "rocm";
    strix.gpu_count = 1;
    strix.gpu_name = "AMD Radeon 8060S Graphics";
    strix.gpu_arch = "gfx1151";
    strix.unified_memory = true;
    EXPECT_EQ(ink::auto_opt::classify_hardware_platform(strix), ink::auto_opt::HardwarePlatform::StrixHalo);
    EXPECT_EQ(std::string(ink::auto_opt::hardware_platform_name(ink::auto_opt::HardwarePlatform::StrixHalo)), std::string("strix-halo"));

    ink::auto_opt::HardwareProfile m5;
    m5.backend = "metal";
    m5.gpu_count = 1;
    m5.gpu_name = "Apple M5 Max";
    m5.gpu_arch = "metal4";
    m5.unified_memory = true;
    EXPECT_EQ(ink::auto_opt::classify_hardware_platform(m5), ink::auto_opt::HardwarePlatform::AppleM5Max);
    EXPECT_EQ(std::string(ink::auto_opt::hardware_platform_name(ink::auto_opt::HardwarePlatform::AppleM5Max)), std::string("m5-max"));

    ink::auto_opt::HardwareProfile discrete;
    discrete.backend = "cuda";
    discrete.gpu_count = 1;
    discrete.gpu_name = "NVIDIA RTX PRO 6000";
    discrete.unified_memory = false;
    EXPECT_EQ(ink::auto_opt::classify_hardware_platform(discrete), ink::auto_opt::HardwarePlatform::DiscreteCuda);

    ink::auto_opt::HardwareProfile cpu;
    cpu.backend = "cpu";
    cpu.gpu_count = 0;
    EXPECT_EQ(ink::auto_opt::classify_hardware_platform(cpu), ink::auto_opt::HardwarePlatform::CpuOnly);
}

static void test_dgx_spark_auto_flags() {
    ink::auto_opt::HardwareProfile hw;
    hw.backend = "cuda";
    hw.gpu_count = 1;
    hw.gpu_name = "NVIDIA GB10";
    hw.gpu_arch = "sm_121a";
    hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.unified_memory = true;
    hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.os_avail_ram_bytes = 118ull * ink::auto_opt::kGiB;
    hw.nvme_free_bytes = 400ull * ink::auto_opt::kGiB;
    hw.graph_capture_supported = true;

    ink::auto_opt::ModelProfile qwen;
    qwen.model_path = "/models/Qwen4-35B-A3B-NVFP4";
    qwen.arch = ink::auto_opt::ModelArch::Qwen4;
    qwen.quant_method = "nvfp4";
    qwen.is_nvfp4 = true;
    qwen.weight_bytes = 22ull * ink::auto_opt::kGiB;
    qwen.native_context_len = 262144;
    qwen.is_moe = true;
    qwen.drafter_kind = ink::auto_opt::DrafterKind::SiblingDFlash2;
    qwen.detected_dflash2_dir = "/models/Qwen4-35B-A3B-Dflash2";

    ink::auto_opt::AutoConfig cur;
    auto res = ink::auto_opt::resolve_policy(hw, qwen, 0ull, cur);
    EXPECT_TRUE(res.config.draft_nvfp4);
    EXPECT_TRUE(!res.config.mtp_tree);
    EXPECT_TRUE(!res.config.no_graph);
    std::string eq = ink::auto_opt::format_equivalent_cli("./warpgrid", qwen.model_path, res.config);
    EXPECT_TRUE(eq.find("--draft-nvfp4") != std::string::npos);

    ink::auto_opt::ModelProfile mtp_model;
    mtp_model.model_path = "/models/Inkling-2-Mini-NVFP4";
    mtp_model.arch = ink::auto_opt::ModelArch::Inkling2;
    mtp_model.quant_method = "nvfp4";
    mtp_model.is_nvfp4 = true;
    mtp_model.weight_bytes = 18ull * ink::auto_opt::kGiB;
    mtp_model.native_context_len = 131072;
    mtp_model.is_moe = true;
    mtp_model.has_native_mtp = true;
    mtp_model.mtp_layers = 1;
    mtp_model.drafter_kind = ink::auto_opt::DrafterKind::Mtp;

    auto mtp_res = ink::auto_opt::resolve_policy(hw, mtp_model, 0ull, cur);
    EXPECT_TRUE(mtp_res.config.mtp_tree);
    EXPECT_TRUE(mtp_res.config.draft_nvfp4);
    std::string mtp_eq = ink::auto_opt::format_equivalent_cli("./warpgrid", mtp_model.model_path, mtp_res.config);
    EXPECT_TRUE(mtp_eq.find("--mtp-tree") != std::string::npos);

    ink::auto_opt::HardwareProfile hw2 = hw;
    hw2.gpu_count = 2;
    hw2.graph_capture_supported = false;
    ink::auto_opt::ModelProfile big_ds;
    big_ds.model_path = "/models/DeepSeek-V4.1-EXL3";
    big_ds.arch = ink::auto_opt::ModelArch::DeepSeekV41Exl3;
    big_ds.quant_method = "exl3";
    big_ds.is_exl3 = true;
    big_ds.weight_bytes = 208ull * ink::auto_opt::kGiB;
    big_ds.native_context_len = 300000;
    big_ds.is_moe = true;
    big_ds.drafter_kind = ink::auto_opt::DrafterKind::EmbeddedDSpark;

    auto tp2_res = ink::auto_opt::resolve_policy(hw2, big_ds, 0ull, cur);
    EXPECT_EQ(tp2_res.config.tp_size, 1);
    EXPECT_TRUE(tp2_res.config.no_graph);
    bool saw_tp_warn = false;
    for (const auto& w : tp2_res.warnings) {
        if (w.find("--tp-size 2") != std::string::npos) saw_tp_warn = true;
    }
    EXPECT_TRUE(saw_tp_warn);
    std::string tp2_eq = ink::auto_opt::format_equivalent_cli("./warpgrid", big_ds.model_path, tp2_res.config);
    EXPECT_TRUE(tp2_eq.find("--no-graph") != std::string::npos);
}

static void test_strix_halo_rocm_uma_auto_flags() {
    ink::auto_opt::HardwareProfile hw;
    hw.backend = "rocm";
    hw.gpu_count = 1;
    hw.gpu_name = "AMD Radeon 8060S Graphics";
    hw.gpu_arch = "gfx1151";
    hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.unified_memory = true;
    hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.os_avail_ram_bytes = 112ull * ink::auto_opt::kGiB;
    hw.rocm_gtt_total_bytes = 96ull * ink::auto_opt::kGiB;
    hw.nvme_free_bytes = 300ull * ink::auto_opt::kGiB;

    ink::auto_opt::ModelProfile model;
    model.model_path = "/models/Inkling-2-Mini-MXFP8";
    model.arch = ink::auto_opt::ModelArch::Inkling2;
    model.quant_method = "mxfp8";
    model.is_mxfp8 = true;
    model.weight_bytes = 84ull * ink::auto_opt::kGiB;
    model.native_context_len = 131072;
    model.is_moe = true;
    model.has_native_mtp = true;
    model.mtp_layers = 1;
    model.drafter_kind = ink::auto_opt::DrafterKind::Mtp;

    ink::auto_opt::AutoConfig cur;
    auto res = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
    EXPECT_TRUE(!res.config.draft_nvfp4);
    EXPECT_TRUE(res.config.mtp_tree);
    EXPECT_EQ(res.config.kv_dtype, std::string("fp8"));
    std::string eq = ink::auto_opt::format_equivalent_cli("./warpgrid", model.model_path, res.config);
    EXPECT_TRUE(eq.find("--mtp-tree") != std::string::npos);
    EXPECT_TRUE(eq.find("--kv-dtype fp8") != std::string::npos);
    EXPECT_TRUE(eq.find("--draft-nvfp4") == std::string::npos);
}

static void test_m5_max_metal4_auto_flags() {
    ink::auto_opt::HardwareProfile hw;
    hw.backend = "metal";
    hw.gpu_count = 1;
    hw.gpu_name = "Apple M5 Max";
    hw.gpu_arch = "metal4";
    hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.unified_memory = true;
    hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.os_avail_ram_bytes = 110ull * ink::auto_opt::kGiB;
    hw.nvme_free_bytes = 300ull * ink::auto_opt::kGiB;

    ink::auto_opt::ModelProfile model;
    model.model_path = "/models/Inkling-2-Mini";
    model.arch = ink::auto_opt::ModelArch::Inkling2;
    model.weight_bytes = 22ull * ink::auto_opt::kGiB;
    model.native_context_len = 262144;
    model.is_moe = true;
    model.has_native_mtp = true;
    model.mtp_layers = 1;
    model.drafter_kind = ink::auto_opt::DrafterKind::Mtp;

    ink::auto_opt::AutoConfig cur;
    auto res = ink::auto_opt::resolve_policy(hw, model, 0ull, cur);
    EXPECT_TRUE(!res.config.draft_nvfp4);
    EXPECT_TRUE(res.config.mtp_tree);
    EXPECT_EQ(res.config.draft_k, 5);
}

static void test_explicit_override_precedence_ai_taste() {
    ink::auto_opt::HardwareProfile hw;
    hw.backend = "cuda";
    hw.gpu_count = 2;
    hw.gpu_name = "NVIDIA GB10";
    hw.gpu_arch = "sm_121a";
    hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.unified_memory = true;
    hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.os_avail_ram_bytes = 118ull * ink::auto_opt::kGiB;
    hw.nvme_free_bytes = 400ull * ink::auto_opt::kGiB;
    hw.graph_capture_supported = false;

    ink::auto_opt::ModelProfile model;
    model.arch = ink::auto_opt::ModelArch::Inkling2;
    model.weight_bytes = 200ull * ink::auto_opt::kGiB;
    model.native_context_len = 131072;
    model.is_moe = true;
    model.has_native_mtp = true;
    model.drafter_kind = ink::auto_opt::DrafterKind::Mtp;

    ink::auto_opt::AutoConfig cur;
    cur.tp_size = 1;
    cur.draft_nvfp4 = false;
    cur.mtp_tree = false;
    cur.no_graph = false;
    cur.kv_dtype = "bf16";
    cur.draft_k = 0;

    uint64_t mask = 0;
    ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::TpSize);
    ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::DraftNvfp4);
    ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::MtpTree);
    ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::NoGraph);
    ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::KvDtype);
    ink::auto_opt::set_flag(mask, ink::auto_opt::ExplicitFlag::DraftK);

    auto res = ink::auto_opt::resolve_policy(hw, model, mask, cur);
    EXPECT_EQ(res.config.tp_size, 1);
    EXPECT_TRUE(!res.config.draft_nvfp4);
    EXPECT_TRUE(!res.config.mtp_tree);
    EXPECT_TRUE(!res.config.no_graph);
    EXPECT_EQ(res.config.kv_dtype, std::string("bf16"));
    EXPECT_EQ(res.config.draft_k, 0);

    bool saw_overridden_graph = false;
    for (const auto& d : res.decisions) {
        if (d.flag == "--no-graph" && d.user_overridden) saw_overridden_graph = true;
    }
    EXPECT_TRUE(saw_overridden_graph);
}

static void test_diag_macos_wired_limit() {
    ink::auto_opt::HardwareProfile hw;
    hw.backend = "metal";
    hw.gpu_count = 1;
    hw.gpu_name = "Apple M5 Max";
    hw.gpu_arch = "metal4";
    hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.unified_memory = true;
    hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.os_avail_ram_bytes = 112ull * ink::auto_opt::kGiB;
    hw.macos_wired_limit_mb = 65536;

    ink::auto_opt::ModelProfile model;
    model.arch = ink::auto_opt::ModelArch::DeepSeekV41Exl3;
    model.weight_bytes = 92ull * ink::auto_opt::kGiB;
    model.num_layers = 61;

    ink::auto_opt::AutoConfig cfg;
    cfg.max_slots = 2;
    cfg.max_seq_len = 32768;

    auto report = ink::diag::run_preflight_diagnostics(hw, model, cfg);
    std::string text = ink::diag::format_diagnostic_report(report);
    EXPECT_TRUE(report.has_errors() || report.has_warnings());
    EXPECT_TRUE(text.find("iogpu.wired_limit_mb") != std::string::npos);
    EXPECT_TRUE(text.find("sudo sysctl iogpu.wired_limit_mb=") != std::string::npos);

    hw.macos_wired_limit_mb = 114688;
    auto ok_report = ink::diag::run_preflight_diagnostics(hw, model, cfg);
    bool wired_ok = false;
    for (const auto& f : ok_report.findings) {
        if (f.code == "MACOS_WIRED_LIMIT" && f.severity == ink::diag::Severity::Ok) wired_ok = true;
    }
    EXPECT_TRUE(wired_ok);
}

static void test_diag_rocm_uma_gtt() {
    ink::auto_opt::HardwareProfile hw;
    hw.backend = "rocm";
    hw.gpu_count = 1;
    hw.gpu_name = "AMD Radeon 8060S Graphics";
    hw.gpu_arch = "gfx1151";
    hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.unified_memory = true;
    hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.os_avail_ram_bytes = 110ull * ink::auto_opt::kGiB;
    hw.rocm_gtt_total_bytes = 64ull * ink::auto_opt::kGiB;
    hw.rocm_gtt_used_bytes = 4ull * ink::auto_opt::kGiB;

    ink::auto_opt::ModelProfile model;
    model.arch = ink::auto_opt::ModelArch::Qwen4;
    model.weight_bytes = 72ull * ink::auto_opt::kGiB;
    model.num_layers = 40;

    ink::auto_opt::AutoConfig cfg;
    cfg.max_slots = 2;
    cfg.max_seq_len = 32768;

    auto report = ink::diag::run_preflight_diagnostics(hw, model, cfg);
    std::string text = ink::diag::format_diagnostic_report(report);
    EXPECT_TRUE(report.has_errors() || report.has_warnings());
    EXPECT_TRUE(text.find("hipMallocManaged") != std::string::npos);
    EXPECT_TRUE(text.find("amdgpu.gttsize") != std::string::npos);
}

static void test_diag_driver_graph_and_oom() {
    ink::auto_opt::HardwareProfile hw;
    hw.backend = "cuda";
    hw.gpu_count = 1;
    hw.gpu_name = "NVIDIA GB10";
    hw.gpu_arch = "sm_121a";
    hw.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.unified_memory = true;
    hw.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
    hw.os_avail_ram_bytes = 118ull * ink::auto_opt::kGiB;
    hw.graph_capture_supported = false;

    ink::auto_opt::ModelProfile model;
    model.arch = ink::auto_opt::ModelArch::DeepSeekV41Exl3;
    model.weight_bytes = 208ull * ink::auto_opt::kGiB;

    ink::auto_opt::AutoConfig cfg;
    cfg.tp_size = 1;
    cfg.max_slots = 4;
    cfg.max_seq_len = 262144;

    auto report = ink::diag::run_preflight_diagnostics(hw, model, cfg);
    EXPECT_TRUE(report.has_errors());
    std::string text = ink::diag::format_diagnostic_report(report);
    EXPECT_TRUE(text.find("--no-graph") != std::string::npos);
    EXPECT_TRUE(text.find("MEMORY_OOM_RISK") != std::string::npos);
    EXPECT_TRUE(text.find("--tp-size") != std::string::npos);

    ink::auto_opt::AutoConfig low_mem_cfg = cfg;
    low_mem_cfg.low_mem = true;
    auto low_mem_report = ink::diag::run_preflight_diagnostics(hw, model, low_mem_cfg);
    EXPECT_TRUE(!low_mem_report.has_errors());
    EXPECT_TRUE(low_mem_report.has_warnings());

    ink::auto_opt::ModelProfile qwen40;
    qwen40.arch = ink::auto_opt::ModelArch::Qwen4;
    qwen40.num_layers = 40;
    ink::auto_opt::AutoConfig q4_cfg;
    q4_cfg.max_slots = 4;
    q4_cfg.max_seq_len = 262144;
    const uint64_t q4_kv = ink::diag::estimate_kv_cache_bytes(qwen40, q4_cfg);
    EXPECT_TRUE(q4_kv <= 22ull * ink::auto_opt::kGiB);

    std::string hint_oom = ink::diag::format_remediation_hint("cudaErrorMemoryAllocation: out of memory", hw, model);
    EXPECT_TRUE(hint_oom.find("Memory budget") != std::string::npos);

    ink::auto_opt::HardwareProfile mac;
    mac.backend = "metal";
    mac.unified_memory = true;
    mac.os_total_ram_bytes = 128ull * ink::auto_opt::kGiB;
    mac.gpu_vram_bytes = 128ull * ink::auto_opt::kGiB;
    std::string hint_metal = ink::diag::format_remediation_hint("MTLBuffer allocation failed (kIOGPU wired limit)", mac, model);
    EXPECT_TRUE(hint_metal.find("sudo sysctl iogpu.wired_limit_mb=") != std::string::npos);

    std::string hint_mtp = ink::diag::format_remediation_hint("missing mtp head weights in safetensors", hw, model);
    EXPECT_TRUE(hint_mtp.find("MTP") != std::string::npos);

    std::string hint_graph = ink::diag::format_remediation_hint("cudaGraphCapture failed with error 901", hw, model);
    EXPECT_TRUE(hint_graph.find("--no-graph") != std::string::npos);
}

static void test_recipes_and_ledger_loading() {
    auto all = ink::recipes::builtin_recipes();
    EXPECT_TRUE(all.size() >= 6u);

    auto r1 = ink::recipes::find_recipe("dgx-spark/qwen4-35b");
    EXPECT_TRUE(r1.has_value());
    EXPECT_EQ(r1->version, std::string("v1"));
    EXPECT_EQ(r1->platform, std::string("dgx-spark"));

    auto r1v = ink::recipes::find_recipe("dgx-spark/qwen4-35b@v1");
    EXPECT_TRUE(r1v.has_value());
    EXPECT_EQ(r1v->name, r1->name);

    EXPECT_TRUE(!ink::recipes::find_recipe("nonexistent/recipe").has_value());

    ink::auto_opt::HardwareProfile strix;
    strix.backend = "rocm";
    strix.gpu_count = 1;
    strix.gpu_name = "AMD Radeon 8060S Graphics";
    strix.gpu_arch = "gfx1151";
    strix.unified_memory = true;
    ink::auto_opt::ModelProfile qwen;
    qwen.arch = ink::auto_opt::ModelArch::Qwen4;
    auto rec_strix = ink::recipes::recommend_recipe(strix, qwen);
    EXPECT_TRUE(rec_strix.has_value());
    EXPECT_EQ(rec_strix->name, std::string("strix-halo/qwen4-35b"));

    ink::auto_opt::HardwareProfile m5;
    m5.backend = "metal";
    m5.gpu_count = 1;
    m5.gpu_name = "Apple M5 Max";
    m5.gpu_arch = "metal4";
    m5.unified_memory = true;
    auto rec_m5 = ink::recipes::recommend_recipe(m5, qwen);
    EXPECT_TRUE(rec_m5.has_value());
    EXPECT_EQ(rec_m5->name, std::string("m5-max/qwen4-35b"));

    const std::string tmp_ledger = "/tmp/warpgrid_test_ledger_" +
        std::to_string(static_cast<unsigned long long>(::getpid())) + ".jsonl";
    {
        std::ofstream ofs(tmp_ledger);
        ofs << "{\"run\":\"r05-lever4-dspark-v1\",\"decode_c1_tok_s\":45.66,\"prefill_tok_s\":1539.7,\"mean_a\":6.04}\n"
            << "not valid json\n"
            << "{\"run\":\"dgx-spark/qwen4-35b\",\"decode_c1_tok_s\":142.5,\"prefill_tok_s\":4200.0,\"mean_a\":5.4}\n";
    }
    auto entries = ink::recipes::load_ledger_baselines(tmp_ledger);
    EXPECT_EQ(entries.size(), 2u);
    EXPECT_EQ(entries[1].ledger_run, std::string("dgx-spark/qwen4-35b"));
    EXPECT_TRUE(entries[1].decode_tok_s > 140.0);

    auto enriched = ink::recipes::enrich_recipes_from_ledger(all, tmp_ledger);
    bool found_enriched = false;
    for (const auto& r : enriched) {
        if (r.name == "dgx-spark/qwen4-35b") {
            found_enriched = (r.baseline.decode_tok_s > 140.0 && r.baseline.mean_a > 5.0);
        }
    }
    EXPECT_TRUE(found_enriched);
    EXPECT_EQ(ink::recipes::load_ledger_baselines("../etc/passwd").size(), 0u);
    std::remove(tmp_ledger.c_str());

    std::vector<std::string> user_argv = {
        "warpgrid", "--recipe", "dgx-spark/qwen4-35b", "--model", "/models/qwen4",
        "--max-slots", "2", "--draft-k", "0"
    };
    auto expanded = ink::recipes::expand_recipe_into_argv(*r1, user_argv);
    int max_slots_count = 0;
    std::string max_slots_val;
    int draft_k_count = 0;
    std::string draft_k_val;
    bool has_draft_nvfp4 = false;
    for (size_t i = 0; i < expanded.size(); ++i) {
        if (expanded[i] == "--max-slots" && i + 1 < expanded.size()) {
            ++max_slots_count;
            max_slots_val = expanded[i + 1];
        }
        if (expanded[i] == "--draft-k" && i + 1 < expanded.size()) {
            ++draft_k_count;
            draft_k_val = expanded[i + 1];
        }
        if (expanded[i] == "--draft-nvfp4") has_draft_nvfp4 = true;
    }
    EXPECT_EQ(max_slots_count, 1);
    EXPECT_EQ(max_slots_val, std::string("2"));
    EXPECT_EQ(draft_k_count, 1);
    EXPECT_EQ(draft_k_val, std::string("0"));
    EXPECT_TRUE(has_draft_nvfp4);
}

}
