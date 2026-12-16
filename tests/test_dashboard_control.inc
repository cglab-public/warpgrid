// Dashboard Control Plane v2 tests (included from test_host.cpp).
// Tests security (P1.1-P1.4), correctness (P2.1-P2.4), and model scanning.

#include "dashboard_control.hpp"
#include "auth.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>

static void test_control_host_origin_dns_rebinding_guards() {
    // Valid loopback hosts
    EXPECT_TRUE(ink::is_loopback_host_header("localhost:38471"));
    EXPECT_TRUE(ink::is_loopback_host_header("127.0.0.1:8888"));
    EXPECT_TRUE(ink::is_loopback_host_header("[::1]:8888"));
    EXPECT_TRUE(ink::is_loopback_host_header("LOCALHOST"));

    // DNS rebinding & prefix-match spoofing must be rejected
    EXPECT_TRUE(!ink::is_loopback_host_header("localhost.attacker.com:8888"));
    EXPECT_TRUE(!ink::is_loopback_host_header("127.0.0.1.evil.com:8888"));
    EXPECT_TRUE(!ink::is_loopback_host_header("192.168.1.50:8888"));
    EXPECT_TRUE(!ink::is_loopback_host_header("localhost:99999"));
    EXPECT_TRUE(!ink::is_loopback_host_header("localhost:0"));
    EXPECT_TRUE(!ink::is_loopback_host_header("user@localhost:8888"));
    EXPECT_TRUE(!ink::is_loopback_host_header("localhost/evil"));
    EXPECT_TRUE(!ink::is_loopback_host_header(""));

    // Origin matching
    EXPECT_TRUE(ink::origin_matches_host_header("http://127.0.0.1:38471", "127.0.0.1:38471"));
    EXPECT_TRUE(ink::origin_matches_host_header("http://localhost:8888", "LOCALHOST:8888"));
    EXPECT_TRUE(ink::origin_matches_host_header("http://[::1]:8888", "[::1]:8888"));
    EXPECT_TRUE(ink::origin_matches_host_header("http://localhost", "localhost:80"));
    EXPECT_TRUE(!ink::origin_matches_host_header("http://localhost:8889", "localhost:8888"));
    EXPECT_TRUE(!ink::origin_matches_host_header("http://evil.com:8888", "localhost:8888"));
    EXPECT_TRUE(!ink::origin_matches_host_header("javascript://localhost:8888", "localhost:8888"));

    // CORS preflight public path allows OPTIONS on control plane endpoints, NOT GET/POST
    EXPECT_TRUE(ink::is_dashboard_public_path("OPTIONS", "/api/models/local", true));
    EXPECT_TRUE(ink::is_dashboard_public_path("OPTIONS", "/api/control/launch", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("GET", "/api/models/local", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("POST", "/api/control/launch", true));
    EXPECT_TRUE(!ink::is_dashboard_public_path("OPTIONS", "/api/control/launch", false));
}

static void test_control_multi_root_scanner_and_symlink_safety() {
    namespace fs = std::filesystem;
    const fs::path root = fs::temp_directory_path() / "warpgrid_ctrl_scan_test";
    std::error_code ec;
    fs::remove_all(root, ec);

    auto write_bytes = [](const fs::path& p, const std::string& data) {
        fs::create_directories(p.parent_path());
        std::ofstream f(p, std::ios::binary);
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
    };

    const fs::path root_st = root / "models_st";
    const fs::path root_gguf = root / "models_gguf";
    const fs::path outside = root / "outside_secret";

    write_bytes(root_st / "Qwen4-35B-A3B-Q3" / "config.json",
                "{\"model_type\":\"qwen4\",\"vision_config\":{\"depth\":24},\"num_hidden_layers\":40}");
    write_bytes(root_st / "Qwen4-35B-A3B-Q3" / "warpgrid_quant.json", "{\"method\":\"Q3_G32_SYM\"}");
    write_bytes(root_st / "Qwen4-35B-A3B-Q3" / "model-00001-of-00002.safetensors", std::string(1024, 'a'));
    write_bytes(root_st / "Qwen4-35B-A3B-Q3" / "model-00002-of-00002.safetensors", std::string(2048, 'b'));

    write_bytes(root_st / "DFlash2-Draft" / "config.json", "{\"architectures\":[\"DFlash2DraftModel\"]}");
    write_bytes(root_st / "DFlash2-Draft" / "model.safetensors", std::string(512, 'd'));

    write_bytes(root_gguf / "Qwen4-UD" / "UD-Q3_K_XL" / "Qwen4-UD-Q3_K_XL-00001-of-00002.gguf", std::string(3000, 'x'));
    write_bytes(root_gguf / "Qwen4-UD" / "UD-Q3_K_XL" / "Qwen4-UD-Q3_K_XL-00002-of-00002.gguf", std::string(4000, 'y'));
    write_bytes(root_gguf / "Qwen4-UD" / "mmproj-Qwen4-BF16.gguf", std::string(900, 'm'));

    write_bytes(outside / "secret.gguf", std::string(1234, 'z'));
#ifndef _WIN32
    fs::create_symlink(outside / "secret.gguf", root_gguf / "escape.gguf", ec);
#endif

    const std::vector<std::string> roots = { root_st.string(), root_gguf.string() };
    const std::string active = (root_st / "Qwen4-35B-A3B-Q3").string();
    auto models = ink::scan_local_models(roots, active);

    EXPECT_EQ(models.size(), (size_t)2);
    EXPECT_TRUE(models[0].active);
    EXPECT_EQ(models[0].name, std::string("Qwen4-35B-A3B-Q3"));
    EXPECT_EQ(models[0].format, std::string("safetensors"));
    EXPECT_EQ(models[0].family_guess, std::string("Qwen4"));
    EXPECT_EQ(models[0].quant_hint, std::string("Q3_G32_SYM"));
    EXPECT_TRUE(models[0].has_vision);
    EXPECT_EQ(models[0].size_bytes, (uint64_t)3072);

    EXPECT_TRUE(!models[1].active);
    EXPECT_EQ(models[1].format, std::string("gguf"));
    EXPECT_EQ(models[1].size_bytes, (uint64_t)7000);
    EXPECT_TRUE(models[1].name.find("(2 shards)") != std::string::npos);

    std::string canon, err;
    EXPECT_TRUE(ink::validate_model_path_in_roots(models[0].path, roots, active, canon, err));
    EXPECT_TRUE(ink::validate_model_path_in_roots(models[1].path, roots, active, canon, err));
    EXPECT_TRUE(!ink::validate_model_path_in_roots((outside / "secret.gguf").string(), roots, active, canon, err));
    EXPECT_TRUE(!ink::validate_model_path_in_roots((root_gguf / ".." / "outside_secret" / "secret.gguf").string(), roots, active, canon, err));
#ifndef _WIN32
    EXPECT_TRUE(!ink::validate_model_path_in_roots((root_gguf / "escape.gguf").string(), roots, active, canon, err));
#endif

    std::string valid_ssd;
    const fs::path startup_ssd = root / "startup_ssd";
    fs::create_directories(startup_ssd);
    EXPECT_TRUE(ink::validate_ssd_cache_spec(startup_ssd.string(), startup_ssd.string(), roots, valid_ssd, err));
    const fs::path inner_ssd = root_st / ".warpgrid-ssd-cache" / "q4";
    EXPECT_TRUE(ink::validate_ssd_cache_spec(inner_ssd.string(), "", roots, valid_ssd, err));
    EXPECT_TRUE(!ink::validate_ssd_cache_spec("/etc/passwd", startup_ssd.string(), roots, valid_ssd, err));
    EXPECT_TRUE(!ink::validate_ssd_cache_spec((root_st / ".warpgrid-ssd-cache" / ".." / "escape").string(), "", roots, valid_ssd, err));

#ifndef _WIN32
    {
        const fs::path evil_root = root / "evil_models";
        fs::create_directories(evil_root);
        fs::create_symlink(outside, evil_root / ".warpgrid-ssd-cache", ec);
        std::vector<std::string> evil_roots = { evil_root.string() };
        EXPECT_TRUE(!ink::validate_ssd_cache_spec((outside / "child").string(), "", evil_roots, valid_ssd, err));
        EXPECT_TRUE(!ink::validate_ssd_cache_spec((evil_root / ".warpgrid-ssd-cache" / "child").string(), "", evil_roots, valid_ssd, err));
    }
    {
        const fs::path bad_st = root_st / "Escaping-ST";
        fs::create_directories(bad_st);
        write_bytes(outside / "outside_cfg.json", "{\"model_type\":\"qwen4\"}");
        write_bytes(bad_st / "model.safetensors", std::string(64, 'w'));
        fs::create_symlink(outside / "outside_cfg.json", bad_st / "config.json", ec);
        EXPECT_TRUE(!ink::validate_model_path_in_roots(bad_st.string(), roots, active, canon, err));

        fs::remove(bad_st / "config.json", ec);
        write_bytes(bad_st / "config.json", "{\"model_type\":\"qwen4\"}");
        write_bytes(outside / "outside_w.safetensors", std::string(64, 'x'));
        fs::create_symlink(outside / "outside_w.safetensors", bad_st / "escape.safetensors", ec);
        EXPECT_TRUE(!ink::validate_model_path_in_roots(bad_st.string(), roots, active, canon, err));
    }
#endif

    fs::remove_all(root, ec);
}

static void test_control_strict_json_parsing_and_argv_builder() {
    std::string model_path, err;
    ink::ControlConfig cfg;

    // Reject invalid allowlist values and injection attempts
    EXPECT_TRUE(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"kv_dtype\":\"int2\"}", model_path, cfg, err));
    EXPECT_TRUE(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"prefill_mode\":\"hack\"}", model_path, cfg, err));
    EXPECT_TRUE(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"head_screen_bits\":5}", model_path, cfg, err));
    EXPECT_TRUE(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"vulkan_device\":\"-inject\"}", model_path, cfg, err));
    EXPECT_TRUE(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"vulkan_device\":\"0; rm -rf /\"}", model_path, cfg, err));
    EXPECT_TRUE(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"loop_action\":\"truncate\"}", model_path, cfg, err));
    EXPECT_TRUE(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"ssd_cache_dir\":\"/tmp/../etc\"}", model_path, cfg, err));

    // Valid full Expert payload
    const std::string expert_json = R"({
        "model_path": "/models/Qwen4-35B-A3B",
        "mode": "expert",
        "max_seq_len": 131072,
        "max_slots": 2,
        "max_chunk": 2048,
        "kv_dtype": "fp8",
        "hicache_ram_gb": 6.5,
        "ssd_cache_dir": "/models/.warpgrid-ssd-cache/q4",
        "ssd_cache_gb": 24,
        "low_mem": true,
        "disable_vision": true,
        "prefill_mode": "fast",
        "tc_dtype": "fp16",
        "moe_tc_dtype": "bf16",
        "moe_tc_thresh": 12,
        "head_screen": "offload",
        "head_screen_bits": 6,
        "hybrid_cpu_miss": true,
        "spec_ngram": true,
        "draft_k": 5,
        "cpu_threads": 8,
        "decode_threads": 4,
        "cpu_pin": false,
        "cpu_isa": "avx2",
        "default_temp": 0.6,
        "default_top_p": 0.9,
        "default_top_k": 40,
        "default_min_p": 0.05,
        "dry_multiplier": 0.8,
        "dry_base": 1.75,
        "dry_allowed_length": 4,
        "dry_penalty_last_n": 1024,
        "default_thinking_budget": 2048,
        "reserve_answer_tokens": 512,
        "loop_stop": true,
        "loop_action": "compact-hint",
        "loop_nudge": true,
        "loop_tool_threshold": 5
    })";
    cfg = ink::ControlConfig{};
    EXPECT_TRUE(ink::parse_control_request_json(expert_json, model_path, cfg, err));
    EXPECT_EQ(model_path, std::string("/models/Qwen4-35B-A3B"));
    EXPECT_EQ(cfg.mode, std::string("expert"));
    EXPECT_EQ(cfg.max_seq_len, 131072);
    EXPECT_EQ(cfg.kv_dtype, std::string("fp8"));
    EXPECT_TRUE(std::fabs(cfg.hicache_ram_gb - 6.5) < 1e-6);
    EXPECT_EQ(cfg.head_screen, std::string("offload"));
    EXPECT_EQ(cfg.head_screen_bits, 6);
    EXPECT_EQ(cfg.loop_action, std::string("compact-hint"));
    EXPECT_TRUE(cfg.loop_nudge);
    EXPECT_EQ(cfg.loop_tool_threshold, 5);

    ink::ControlLaunchPreserveOpts preserve;
    preserve.served_name = "Qwen4-Custom";
    auto argv = ink::build_launch_argv("/usr/local/bin/warpgrid", model_path, cfg, 38471, true, {"/models"}, preserve);
    auto preview = ink::format_argv_preview(argv);

    auto has_arg = [&](const std::string& flag) {
        return std::find(argv.begin(), argv.end(), flag) != argv.end();
    };
    EXPECT_TRUE(has_arg("--model"));
    EXPECT_TRUE(has_arg("--dashboard"));
    EXPECT_TRUE(has_arg("--models-dir"));
    EXPECT_TRUE(has_arg("--control-mode"));
    EXPECT_TRUE(!has_arg("--auto"));
    EXPECT_TRUE(has_arg("--max-seq-len"));
    EXPECT_TRUE(has_arg("--kv-dtype"));
    EXPECT_TRUE(has_arg("--hicache-ram-gb"));
    EXPECT_TRUE(has_arg("--head-screen-offload"));
    EXPECT_TRUE(has_arg("--head-screen-bits"));
    EXPECT_TRUE(has_arg("--hybrid-cpu-miss"));
    EXPECT_TRUE(has_arg("--spec-ngram"));
    EXPECT_TRUE(has_arg("--no-cpu-pin"));
    EXPECT_TRUE(has_arg("--no-vision"));
    EXPECT_TRUE(has_arg("--dry-multiplier"));
    EXPECT_TRUE(has_arg("--reserve-answer-tokens"));
    EXPECT_TRUE(has_arg("--loop-action"));
    EXPECT_TRUE(has_arg("--loop-nudge"));
    EXPECT_TRUE(!has_arg("--api-key"));
    EXPECT_TRUE(preview.find("--api-key") == std::string::npos);

    // Huge double values must clamp safely
    cfg = ink::ControlConfig{};
    EXPECT_TRUE(ink::parse_control_request_json(
        "{\"model_path\":\"/m\",\"default_temp\":1e300,\"max_seq_len\":1e300,\"router_top_p\":-1e300}",
        model_path, cfg, err));
    EXPECT_TRUE(std::fabs(cfg.default_temp - 5.0f) < 1e-6f);
    EXPECT_EQ(cfg.max_seq_len, 1048576);
    EXPECT_TRUE(std::fabs(cfg.router_top_p - 0.01f) < 1e-6f);

    // Auto mode: resolve_effective_launch_config produces --auto in argv
    ink::ControlConfig auto_req;
    auto_req.mode = "auto";
    auto_req.kv_dtype = "q4";
    auto_req.ssd_cache_gb = 16.0;
    auto eff_auto = ink::resolve_effective_launch_config(auto_req, "/models/.warpgrid-ssd-cache");
    auto auto_argv = ink::build_launch_argv("/usr/local/bin/warpgrid", model_path, eff_auto, 38471, true, {"/models"}, preserve);
    EXPECT_TRUE(std::find(auto_argv.begin(), auto_argv.end(), "--auto") != auto_argv.end());
    EXPECT_TRUE(std::find(auto_argv.begin(), auto_argv.end(), "--ssd-cache") != auto_argv.end());
    EXPECT_TRUE(std::find(auto_argv.begin(), auto_argv.end(), "--kv-q8") == auto_argv.end());
    EXPECT_TRUE(std::find(auto_argv.begin(), auto_argv.end(), "--kv-int4") == auto_argv.end());

    // Win32 quoting
    EXPECT_EQ(ink::quote_win32_arg_utf8("C:\\models\\a.gguf"), std::string("C:\\models\\a.gguf"));
    EXPECT_EQ(ink::quote_win32_arg_utf8("C:\\my models\\a.gguf"), std::string("\"C:\\my models\\a.gguf\""));
    EXPECT_EQ(ink::quote_win32_arg_utf8("C:\\my models\\"), std::string("\"C:\\my models\\\\\""));
}

// P1.4: extract_http_header_ci must reject duplicate Host or Origin headers (RFC 9112 §3.2)
static void test_control_duplicate_header_rejection() {
    // Single Host header -> returns value
    EXPECT_EQ(ink::extract_http_header_ci("GET / HTTP/1.1\r\nHost: localhost:8888\r\n\r\n", "Host", true),
              std::string("localhost:8888"));

    // Duplicate Host -> returns empty when reject_duplicates=true
    EXPECT_EQ(ink::extract_http_header_ci(
        "GET / HTTP/1.1\r\nHost: localhost:8888\r\nHost: evil.com\r\n\r\n", "Host", true),
              std::string(""));

    // Duplicate Host with reject_duplicates=false -> returns first
    EXPECT_EQ(ink::extract_http_header_ci(
        "GET / HTTP/1.1\r\nHost: localhost:8888\r\nHost: evil.com\r\n\r\n", "Host", false),
              std::string("localhost:8888"));

    // Case-insensitive matching
    EXPECT_EQ(ink::extract_http_header_ci("GET / HTTP/1.1\r\nhOST: 127.0.0.1:9999\r\n\r\n", "Host", true),
              std::string("127.0.0.1:9999"));

    // Duplicate Origin -> empty with reject_duplicates=true
    EXPECT_EQ(ink::extract_http_header_ci(
        "GET / HTTP/1.1\r\nOrigin: http://localhost:8888\r\nOrigin: http://evil.com\r\n\r\n", "Origin", true),
              std::string(""));

    // Bare \n line endings (no \r)
    EXPECT_EQ(ink::extract_http_header_ci("GET / HTTP/1.1\nHost: localhost:7777\n\n", "Host", true),
              std::string("localhost:7777"));

    // Bare \n with duplicate -> rejected
    EXPECT_EQ(ink::extract_http_header_ci(
        "GET / HTTP/1.1\nHost: localhost:7777\nHost: evil.com\n\n", "Host", true),
              std::string(""));

    // OWS trimming
    EXPECT_EQ(ink::extract_http_header_ci("GET / HTTP/1.1\r\nHost:  \tlocalhost:8888 \t\r\n\r\n", "Host", true),
              std::string("localhost:8888"));
}

// P2.1: resolve_effective_launch_config auto mode must NOT wipe vulkan fields
static void test_control_resolve_auto_preserves_vulkan() {
    ink::ControlConfig req;
    req.mode = "auto";
    req.use_vulkan = true;
    req.vulkan_device = "0";
    req.vulkan_devices = "0,1";
    req.kv_dtype = "q4";
    req.ssd_cache_gb = 8.0;

    auto eff = ink::resolve_effective_launch_config(req, "/ssd");
    EXPECT_EQ(eff.mode, std::string("auto"));
    EXPECT_TRUE(eff.use_vulkan);
    EXPECT_EQ(eff.vulkan_device, std::string("0"));
    EXPECT_EQ(eff.vulkan_devices, std::string("0,1"));
    EXPECT_EQ(eff.ssd_cache_dir, std::string("/ssd"));
    EXPECT_TRUE(std::fabs(eff.ssd_cache_gb - 8.0) < 1e-6);
    // Auto mode must NOT carry over expert-only fields like kv_dtype
    EXPECT_EQ(eff.kv_dtype, std::string(""));
}

// P2.2: normalize_cpu_isa_for_control maps compound ISA strings to allowlist values
static void test_control_normalize_cpu_isa() {
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("arm64+dotprod+i8mm+bf16"), std::string("i8mm"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("arm64+dotprod"), std::string("sdot"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("avx512vnni"), std::string("avx512"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("avx2+fma"), std::string("avx2"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("rvv1.0"), std::string("rvv"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("sme2+sve2"), std::string("sme2"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("sve2"), std::string("sve2"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("vnni"), std::string("vnni"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("auto"), std::string("auto"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("scalar"), std::string("scalar"));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control(""), std::string(""));
    EXPECT_EQ(ink::normalize_cpu_isa_for_control("unknown_arch"), std::string("auto"));
}

// P2.3: Expert mode must allow emitting --default-top-k 0
static void test_control_expert_top_k_zero() {
    ink::ControlConfig cfg;
    cfg.mode = "expert";
    cfg.default_top_k = 0;

    ink::ControlLaunchPreserveOpts preserve;
    auto argv = ink::build_launch_argv("./warpgrid", "/m", cfg, 8888, false, {}, preserve);
    auto it = std::find(argv.begin(), argv.end(), "--default-top-k");
    EXPECT_TRUE(it != argv.end());
    ++it;
    EXPECT_TRUE(it != argv.end());
    EXPECT_EQ(*it, std::string("0"));

    // Non-expert with top_k=0 should NOT emit --default-top-k
    cfg.mode = "auto";
    argv = ink::build_launch_argv("./warpgrid", "/m", cfg, 8888, false, {}, preserve);
    EXPECT_TRUE(std::find(argv.begin(), argv.end(), "--default-top-k") == argv.end());
}

// P2.4: build_launch_argv must emit --host, --api-key-file, --plugin, --plugin-config,
// --rank-cache-max-gb, --moe-nvme-max-gb from preserve opts
static void test_control_preserve_opts_in_argv() {
    ink::ControlConfig cfg;
    cfg.mode = "expert";

    ink::ControlLaunchPreserveOpts preserve;
    preserve.bind_host = "0.0.0.0";
    preserve.api_key_file = "/etc/warpgrid/api.key";
    preserve.plugin_path = "/plugins/my_plugin.so";
    preserve.plugin_config = "/plugins/my_plugin.json";
    preserve.rank_cache_max_gb = 4.0;
    preserve.moe_nvme_max_gb = 32.0;
    preserve.rank_cache_dir = "/cache/rank";
    preserve.cold_moe_pct = 25;
    preserve.moe_nvme_dir = "/nvme/moe";

    auto argv = ink::build_launch_argv("./warpgrid", "/m", cfg, 8888, false, {}, preserve);
    auto has_arg = [&](const std::string& flag) {
        return std::find(argv.begin(), argv.end(), flag) != argv.end();
    };
    auto arg_val = [&](const std::string& flag) -> std::string {
        auto it = std::find(argv.begin(), argv.end(), flag);
        if (it == argv.end() || ++it == argv.end()) return "";
        return *it;
    };

    EXPECT_TRUE(has_arg("--host"));
    EXPECT_EQ(arg_val("--host"), std::string("0.0.0.0"));
    EXPECT_TRUE(has_arg("--api-key-file"));
    EXPECT_EQ(arg_val("--api-key-file"), std::string("/etc/warpgrid/api.key"));
    EXPECT_TRUE(has_arg("--plugin"));
    EXPECT_EQ(arg_val("--plugin"), std::string("/plugins/my_plugin.so"));
    EXPECT_TRUE(has_arg("--plugin-config"));
    EXPECT_EQ(arg_val("--plugin-config"), std::string("/plugins/my_plugin.json"));
    EXPECT_TRUE(has_arg("--rank-cache-max-gb"));
    EXPECT_TRUE(has_arg("--moe-nvme-max-gb"));
    EXPECT_TRUE(has_arg("--rank-cache"));
    EXPECT_TRUE(has_arg("--cold-moe-pct"));
    EXPECT_TRUE(has_arg("--moe-nvme-dir"));

    // Default host (127.0.0.1) must NOT emit --host
    preserve.bind_host = "127.0.0.1";
    argv = ink::build_launch_argv("./warpgrid", "/m", cfg, 8888, false, {}, preserve);
    EXPECT_TRUE(std::find(argv.begin(), argv.end(), "--host") == argv.end());

    // --api-key must NEVER appear in argv (secrets must not be in process list)
    EXPECT_TRUE(std::find(argv.begin(), argv.end(), "--api-key") == argv.end());
}
