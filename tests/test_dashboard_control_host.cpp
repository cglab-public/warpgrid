// Host + ASan/UBSan test suite for WarpGrid Dashboard Control Plane v2 & Expert Lab.
#include "dashboard_control.hpp"
#include "auth.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int g_pass = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static int test_host_origin_dns_rebinding_guards() {
    // Valid loopback hosts
    CHECK(ink::is_loopback_host_header("localhost:38471"));
    CHECK(ink::is_loopback_host_header("127.0.0.1:8888"));
    CHECK(ink::is_loopback_host_header("[::1]:8888"));
    CHECK(ink::is_loopback_host_header("LOCALHOST"));

    // DNS rebinding & prefix-match spoofing must be rejected
    CHECK(!ink::is_loopback_host_header("localhost.attacker.com:8888"));
    CHECK(!ink::is_loopback_host_header("127.0.0.1.evil.com:8888"));
    CHECK(!ink::is_loopback_host_header("192.168.1.50:8888"));
    CHECK(!ink::is_loopback_host_header("localhost:99999"));
    CHECK(!ink::is_loopback_host_header("localhost:0"));
    CHECK(!ink::is_loopback_host_header("user@localhost:8888"));
    CHECK(!ink::is_loopback_host_header("localhost/evil"));
    CHECK(!ink::is_loopback_host_header(""));

    // Origin matching
    CHECK(ink::origin_matches_host_header("http://127.0.0.1:38471", "127.0.0.1:38471"));
    CHECK(ink::origin_matches_host_header("http://localhost:8888", "LOCALHOST:8888"));
    CHECK(ink::origin_matches_host_header("http://[::1]:8888", "[::1]:8888"));
    CHECK(ink::origin_matches_host_header("http://localhost", "localhost:80"));
    CHECK(!ink::origin_matches_host_header("http://localhost:8889", "localhost:8888"));
    CHECK(!ink::origin_matches_host_header("http://evil.com:8888", "localhost:8888"));
    CHECK(!ink::origin_matches_host_header("javascript://localhost:8888", "localhost:8888"));

    // CORS preflight public path allows OPTIONS on control plane endpoints, NOT GET/POST
    CHECK(ink::is_dashboard_public_path("OPTIONS", "/api/models/local", true));
    CHECK(ink::is_dashboard_public_path("OPTIONS", "/api/control/launch", true));
    CHECK(!ink::is_dashboard_public_path("GET", "/api/models/local", true));
    CHECK(!ink::is_dashboard_public_path("POST", "/api/control/launch", true));
    CHECK(!ink::is_dashboard_public_path("OPTIONS", "/api/control/launch", false));

    ++g_pass;
    std::printf("[PASS] test_host_origin_dns_rebinding_guards\n");
    return 0;
}

static int test_multi_root_scanner_and_symlink_safety() {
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

    // 1. Valid Qwen4 SafeTensors with vision_config + warpgrid_quant.json
    write_bytes(root_st / "Qwen4-35B-A3B-Q3" / "config.json",
                "{\"model_type\":\"qwen4\",\"vision_config\":{\"depth\":24},\"num_hidden_layers\":40}");
    write_bytes(root_st / "Qwen4-35B-A3B-Q3" / "warpgrid_quant.json", "{\"method\":\"Q3_G32_SYM\"}");
    write_bytes(root_st / "Qwen4-35B-A3B-Q3" / "model-00001-of-00002.safetensors", std::string(1024, 'a'));
    write_bytes(root_st / "Qwen4-35B-A3B-Q3" / "model-00002-of-00002.safetensors", std::string(2048, 'b'));

    // 2. Draft-only DFlash2 checkpoint -> must be skipped by standalone selector
    write_bytes(root_st / "DFlash2-Draft" / "config.json", "{\"architectures\":[\"DFlash2DraftModel\"]}");
    write_bytes(root_st / "DFlash2-Draft" / "model.safetensors", std::string(512, 'd'));

    // 3. Nested depth-2 multi-shard GGUF + mmproj sidecar (mmproj must be skipped)
    write_bytes(root_gguf / "Qwen4-UD" / "UD-Q3_K_XL" / "Qwen4-UD-Q3_K_XL-00001-of-00002.gguf", std::string(3000, 'x'));
    write_bytes(root_gguf / "Qwen4-UD" / "UD-Q3_K_XL" / "Qwen4-UD-Q3_K_XL-00002-of-00002.gguf", std::string(4000, 'y'));
    write_bytes(root_gguf / "Qwen4-UD" / "mmproj-Qwen4-BF16.gguf", std::string(900, 'm'));

    // 4. Outside model + symlink inside root_gguf pointing outside -> must be rejected!
    write_bytes(outside / "secret.gguf", std::string(1234, 'z'));
#ifndef _WIN32
    fs::create_symlink(outside / "secret.gguf", root_gguf / "escape.gguf", ec);
#endif

    const std::vector<std::string> roots = { root_st.string(), root_gguf.string() };
    const std::string active = (root_st / "Qwen4-35B-A3B-Q3").string();
    auto models = ink::scan_local_models(roots, active);

    CHECK(models.size() == 2);
    CHECK(models[0].active);
    CHECK(models[0].name == "Qwen4-35B-A3B-Q3");
    CHECK(models[0].format == "safetensors");
    CHECK(models[0].family_guess == "Qwen4");
    CHECK(models[0].quant_hint == "Q3_G32_SYM");
    CHECK(models[0].has_vision);
    CHECK(models[0].size_bytes == 3072);

    CHECK(!models[1].active);
    CHECK(models[1].format == "gguf");
    CHECK(models[1].size_bytes == 7000);
    CHECK(models[1].name.find("(2 shards)") != std::string::npos);

    // Path validation checks
    std::string canon, err;
    CHECK(ink::validate_model_path_in_roots(models[0].path, roots, active, canon, err));
    CHECK(ink::validate_model_path_in_roots(models[1].path, roots, active, canon, err));
    CHECK(!ink::validate_model_path_in_roots((outside / "secret.gguf").string(), roots, active, canon, err));
    CHECK(!ink::validate_model_path_in_roots((root_gguf / ".." / "outside_secret" / "secret.gguf").string(), roots, active, canon, err));
#ifndef _WIN32
    CHECK(!ink::validate_model_path_in_roots((root_gguf / "escape.gguf").string(), roots, active, canon, err));
#endif

    // SSD cache validation: allow startup dir OR <models_dir>/.warpgrid-ssd-cache/*, reject arbitrary paths
    std::string valid_ssd;
    const fs::path startup_ssd = root / "startup_ssd";
    fs::create_directories(startup_ssd);
    CHECK(ink::validate_ssd_cache_spec(startup_ssd.string(), startup_ssd.string(), roots, valid_ssd, err));
    const fs::path inner_ssd = root_st / ".warpgrid-ssd-cache" / "q4";
    CHECK(ink::validate_ssd_cache_spec(inner_ssd.string(), "", roots, valid_ssd, err));
    CHECK(!ink::validate_ssd_cache_spec("/etc/passwd", startup_ssd.string(), roots, valid_ssd, err));
    CHECK(!ink::validate_ssd_cache_spec((root_st / ".warpgrid-ssd-cache" / ".." / "escape").string(), "", roots, valid_ssd, err));

#ifndef _WIN32
    // Regression: symlinked <models_dir>/.warpgrid-ssd-cache -> /outside must NOT authorize /outside/child!
    {
        const fs::path evil_root = root / "evil_models";
        fs::create_directories(evil_root);
        fs::create_symlink(outside, evil_root / ".warpgrid-ssd-cache", ec);
        std::vector<std::string> evil_roots = { evil_root.string() };
        CHECK(!ink::validate_ssd_cache_spec((outside / "child").string(), "", evil_roots, valid_ssd, err));
        CHECK(!ink::validate_ssd_cache_spec((evil_root / ".warpgrid-ssd-cache" / "child").string(), "", evil_roots, valid_ssd, err));
    }

    // Regression: SafeTensors directory inside root with config.json or .safetensors symlink escaping root must fail!
    {
        const fs::path bad_st = root_st / "Escaping-ST";
        fs::create_directories(bad_st);
        write_bytes(outside / "outside_cfg.json", "{\"model_type\":\"qwen4\"}");
        write_bytes(bad_st / "model.safetensors", std::string(64, 'w'));
        fs::create_symlink(outside / "outside_cfg.json", bad_st / "config.json", ec);
        CHECK(!ink::validate_model_path_in_roots(bad_st.string(), roots, active, canon, err));

        // Confined config.json, but escaping .safetensors shard -> must fail!
        fs::remove(bad_st / "config.json", ec);
        write_bytes(bad_st / "config.json", "{\"model_type\":\"qwen4\"}");
        write_bytes(outside / "outside_w.safetensors", std::string(64, 'x'));
        fs::create_symlink(outside / "outside_w.safetensors", bad_st / "escape.safetensors", ec);
        CHECK(!ink::validate_model_path_in_roots(bad_st.string(), roots, active, canon, err));
    }
#endif

    fs::remove_all(root, ec);
    ++g_pass;
    std::printf("[PASS] test_multi_root_scanner_and_symlink_safety\n");
    return 0;
}

static int test_strict_json_parsing_and_argv_builder() {
    std::string model_path, err;
    ink::ControlConfig cfg;

    // Reject invalid allowlist values and injection attempts
    CHECK(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"kv_dtype\":\"int2\"}", model_path, cfg, err));
    CHECK(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"prefill_mode\":\"hack\"}", model_path, cfg, err));
    CHECK(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"head_screen_bits\":5}", model_path, cfg, err));
    CHECK(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"vulkan_device\":\"-inject\"}", model_path, cfg, err));
    CHECK(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"vulkan_device\":\"0; rm -rf /\"}", model_path, cfg, err));
    CHECK(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"loop_action\":\"truncate\"}", model_path, cfg, err));
    CHECK(!ink::parse_control_request_json("{\"model_path\":\"/m\",\"ssd_cache_dir\":\"/tmp/../etc\"}", model_path, cfg, err));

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
    CHECK(ink::parse_control_request_json(expert_json, model_path, cfg, err));
    CHECK(model_path == "/models/Qwen4-35B-A3B");
    CHECK(cfg.mode == "expert");
    CHECK(cfg.max_seq_len == 131072);
    CHECK(cfg.kv_dtype == "fp8");
    CHECK(std::fabs(cfg.hicache_ram_gb - 6.5) < 1e-6);
    CHECK(cfg.head_screen == "offload" && cfg.head_screen_bits == 6);
    CHECK(cfg.loop_action == "compact-hint" && cfg.loop_nudge && cfg.loop_tool_threshold == 5);

    ink::ControlLaunchPreserveOpts preserve;
    preserve.served_name = "Qwen4-Custom";
    auto argv = ink::build_launch_argv("/usr/local/bin/warpgrid", model_path, cfg, 38471, true, {"/models"}, preserve);
    auto preview = ink::format_argv_preview(argv);

    auto has_arg = [&](const std::string& flag) {
        return std::find(argv.begin(), argv.end(), flag) != argv.end();
    };
    CHECK(has_arg("--model"));
    CHECK(has_arg("--dashboard"));
    CHECK(has_arg("--models-dir"));
    CHECK(has_arg("--control-mode"));
    CHECK(!has_arg("--auto")); // expert mode does not pass --auto
    CHECK(has_arg("--max-seq-len"));
    CHECK(has_arg("--kv-dtype"));
    CHECK(has_arg("--hicache-ram-gb"));
    CHECK(has_arg("--head-screen-offload"));
    CHECK(has_arg("--head-screen-bits"));
    CHECK(has_arg("--hybrid-cpu-miss"));
    CHECK(has_arg("--spec-ngram"));
    CHECK(has_arg("--no-cpu-pin"));
    CHECK(has_arg("--no-vision"));
    CHECK(has_arg("--dry-multiplier"));
    CHECK(has_arg("--reserve-answer-tokens"));
    CHECK(has_arg("--loop-action"));
    CHECK(has_arg("--loop-nudge"));
    CHECK(!has_arg("--api-key")); // secrets must NEVER enter argv!
    CHECK(preview.find("--api-key") == std::string::npos);

    // Huge double values (e.g. 1e300) must clamp safely in double domain before float/int cast (no UB)
    cfg = ink::ControlConfig{};
    CHECK(ink::parse_control_request_json(
        "{\"model_path\":\"/m\",\"default_temp\":1e300,\"max_seq_len\":1e300,\"router_top_p\":-1e300}",
        model_path, cfg, err));
    CHECK(std::fabs(cfg.default_temp - 5.0f) < 1e-6f);
    CHECK(cfg.max_seq_len == 1048576);
    CHECK(std::fabs(cfg.router_top_p - 0.01f) < 1e-6f);

    // Automatic mode: resolve_effective_launch_config produces identical argv for preview & launch
    ink::ControlConfig auto_req;
    auto_req.mode = "auto";
    auto_req.kv_dtype = "q4"; // must be ignored in auto mode!
    auto_req.ssd_cache_gb = 16.0;
    auto eff_auto = ink::resolve_effective_launch_config(auto_req, "/models/.warpgrid-ssd-cache");
    auto auto_argv = ink::build_launch_argv("/usr/local/bin/warpgrid", model_path, eff_auto, 38471, true, {"/models"}, preserve);
    CHECK(std::find(auto_argv.begin(), auto_argv.end(), "--auto") != auto_argv.end());
    CHECK(std::find(auto_argv.begin(), auto_argv.end(), "--ssd-cache") != auto_argv.end());
    CHECK(std::find(auto_argv.begin(), auto_argv.end(), "--kv-q8") == auto_argv.end());
    CHECK(std::find(auto_argv.begin(), auto_argv.end(), "--kv-int4") == auto_argv.end());

    // Win32 quoting: ordinary backslashes untouched, trailing backslash before quote doubled
    CHECK(ink::quote_win32_arg_utf8("C:\\models\\a.gguf") == "C:\\models\\a.gguf");
    CHECK(ink::quote_win32_arg_utf8("C:\\my models\\a.gguf") == "\"C:\\my models\\a.gguf\"");
    CHECK(ink::quote_win32_arg_utf8("C:\\my models\\") == "\"C:\\my models\\\\\"");

    ++g_pass;
    std::printf("[PASS] test_strict_json_parsing_and_argv_builder\n");
    return 0;
}

int main() {
    if (test_host_origin_dns_rebinding_guards() != 0) return 1;
    if (test_multi_root_scanner_and_symlink_safety() != 0) return 1;
    if (test_strict_json_parsing_and_argv_builder() != 0) return 1;
    std::printf("Dashboard Control Plane v2 host tests: %d passed, 0 failed\n", g_pass);
    return 0;
}
