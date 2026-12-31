#include "../src/cli_options.hpp"
#include "../src/config_file.hpp"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace cli_options_parity_tests {

static std::string read_main_cpp_source() {
    std::vector<std::filesystem::path> candidates = {
        std::filesystem::path(__FILE__).parent_path().parent_path() / "src" / "main.cpp",
        std::filesystem::path("src") / "main.cpp",
    };
    for (const auto& p : candidates) {
        std::ifstream ifs(p);
        if (ifs.is_open()) {
            std::ostringstream oss;
            oss << ifs.rdbuf();
            return oss.str();
        }
    }
    return {};
}

static std::set<std::string> extract_main_cpp_server_flags(const std::string& src) {
    std::set<std::string> flags;
    const std::string loop_marker = "for (int i = 1; i < argc; ++i) {";
    size_t start = src.find(loop_marker);
    if (start == std::string::npos) return flags;

    size_t brace_pos = src.find('{', start);
    int depth = 0;
    size_t end = src.size();
    bool in_str = false;
    bool in_char = false;
    bool in_line_comment = false;
    bool in_block_comment = false;
    for (size_t pos = brace_pos; pos < src.size(); ++pos) {
        char c = src[pos];
        char next = (pos + 1 < src.size()) ? src[pos + 1] : '\0';
        if (in_line_comment) {
            if (c == '\n') in_line_comment = false;
            continue;
        }
        if (in_block_comment) {
            if (c == '*' && next == '/') {
                in_block_comment = false;
                ++pos;
            }
            continue;
        }
        if (in_str) {
            if (c == '\\') ++pos;
            else if (c == '"') in_str = false;
            continue;
        }
        if (in_char) {
            if (c == '\\') ++pos;
            else if (c == '\'') in_char = false;
            continue;
        }
        if (c == '/' && next == '/') {
            in_line_comment = true;
            ++pos;
            continue;
        }
        if (c == '/' && next == '*') {
            in_block_comment = true;
            ++pos;
            continue;
        }
        if (c == '"') {
            in_str = true;
            continue;
        }
        if (c == '\'') {
            in_char = true;
            continue;
        }
        if (c == '{') ++depth;
        else if (c == '}') {
            --depth;
            if (depth == 0) {
                end = pos + 1;
                break;
            }
        }
    }

    std::string loop_body = src.substr(start, end - start);
    const std::string help_marker = "else if (a == \"--help\"";
    size_t help_pos = loop_body.find(help_marker);
    if (help_pos != std::string::npos) {
        size_t help_ret = loop_body.find("return 0;", help_pos);
        if (help_ret != std::string::npos) {
            loop_body.erase(help_pos + help_marker.size(), help_ret - (help_pos + help_marker.size()));
        }
    }

    const std::string pat = "a == \"--";
    size_t pos = 0;
    while ((pos = loop_body.find(pat, pos)) != std::string::npos) {
        size_t name_start = pos + pat.size();
        size_t name_end = loop_body.find('"', name_start);
        if (name_end == std::string::npos) break;
        std::string name = loop_body.substr(name_start, name_end - name_start);
        if (!name.empty()) flags.insert(name);
        pos = name_end + 1;
    }
    return flags;
}

static void test_cli_options_registry_integrity() {
    auto opts = ink::cli_option_descriptors();
    EXPECT_TRUE(opts.size() >= 170u);

    std::set<std::string_view> seen;
    for (const auto& opt : opts) {
        EXPECT_TRUE(!opt.name.empty());
        EXPECT_TRUE(opt.kind != ink::CliOptionKind::Unknown);
        EXPECT_TRUE(seen.insert(opt.name).second);
        EXPECT_TRUE(opt.name.rfind("--", 0) != 0);
        for (char c : opt.name) {
            const bool valid = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-';
            EXPECT_TRUE(valid);
        }
        EXPECT_EQ(ink::find_cli_option(opt.name), &opt);
        EXPECT_EQ(ink::find_cli_option(std::string("--") + std::string(opt.name)), &opt);
        if (!opt.short_flag.empty()) {
            EXPECT_EQ(ink::find_cli_option(opt.short_flag), &opt);
        }
        if (!opt.canonical_name.empty()) {
            const auto* canon = ink::find_cli_option(opt.canonical_name);
            EXPECT_TRUE(canon != nullptr);
            EXPECT_EQ(canon->kind, opt.kind);
            EXPECT_TRUE(canon->canonical_name.empty());
        }
        if (!opt.negated_pair.empty()) {
            EXPECT_EQ(opt.kind, ink::CliOptionKind::Bool);
            const auto* pair = ink::find_cli_option(opt.negated_pair);
            EXPECT_TRUE(pair != nullptr);
            EXPECT_EQ(pair->kind, ink::CliOptionKind::Bool);
            EXPECT_EQ(pair->negated_pair, opt.name);
        }
    }

    const char* meta_flags[] = {"config", "print-config", "config-check", "help", "version"};
    for (const char* mf : meta_flags) {
        const auto* d = ink::find_cli_option(mf);
        EXPECT_TRUE(d != nullptr);
        EXPECT_TRUE(!d->allow_in_toml);
        EXPECT_TRUE(ink::find_toml_option(mf) == nullptr);
        std::vector<std::string> out_argv;
        std::string err;
        std::string line = (d->kind == ink::CliOptionKind::Bool)
            ? (std::string(mf) + " = true\n")
            : (std::string(mf) + " = \"/tmp/x\"\n");
        EXPECT_TRUE(!ink::parse_toml_config_to_argv(line, out_argv, err));
        EXPECT_TRUE(!err.empty());
    }
}

static void test_cli_options_100pct_main_cpp_parity() {
    const std::string src = read_main_cpp_source();
    EXPECT_TRUE(!src.empty());

    const std::set<std::string> main_flags = extract_main_cpp_server_flags(src);
    EXPECT_TRUE(main_flags.size() >= 170u);

    for (const auto& flag : main_flags) {
        const auto* d = ink::find_cli_option(flag);
        if (!d) {
            fprintf(stderr, "Unregistered CLI flag in src/main.cpp: --%s\n", flag.c_str());
        }
        EXPECT_TRUE(d != nullptr);
    }

    for (const auto& opt : ink::cli_option_descriptors()) {
        if (!opt.allow_in_toml) continue;
        if (main_flags.count(std::string(opt.name)) == 0) {
            fprintf(stderr, "Registered TOML option missing from src/main.cpp: --%.*s\n",
                    static_cast<int>(opt.name.size()), opt.name.data());
        }
        EXPECT_TRUE(main_flags.count(std::string(opt.name)) > 0);

        std::string toml_line;
        if (opt.kind == ink::CliOptionKind::Bool) {
            toml_line = std::string(opt.name) + " = true\n";
        } else if (opt.kind == ink::CliOptionKind::RepeatableValue) {
            toml_line = std::string(opt.name) + " = [\"a\", \"b\"]\n";
        } else {
            toml_line = std::string(opt.name) + " = \"sample\"\n";
        }
        std::vector<std::string> argv_out;
        std::string err;
        if (!ink::parse_toml_config_to_argv(toml_line, argv_out, err)) {
            fprintf(stderr, "TOML rejected registered option '%.*s': %s\n",
                    static_cast<int>(opt.name.size()), opt.name.data(), err.c_str());
        }
        EXPECT_TRUE(err.empty());
        const std::string expected_flag = "--" + std::string(opt.canonical_name.empty() ? opt.name : opt.canonical_name);
        if (opt.kind == ink::CliOptionKind::Bool) {
            EXPECT_EQ(argv_out.size(), 1u);
            EXPECT_EQ(argv_out[0], expected_flag);
        } else if (opt.kind == ink::CliOptionKind::RepeatableValue) {
            EXPECT_EQ(argv_out.size(), 4u);
            EXPECT_EQ(argv_out[0], expected_flag);
            EXPECT_EQ(argv_out[1], std::string("a"));
            EXPECT_EQ(argv_out[2], expected_flag);
            EXPECT_EQ(argv_out[3], std::string("b"));
        } else {
            EXPECT_EQ(argv_out.size(), 2u);
            EXPECT_EQ(argv_out[0], expected_flag);
            EXPECT_EQ(argv_out[1], std::string("sample"));
        }
    }

    const char* missing_val_argv[] = {"warpgrid", "--ssd-cache"};
    std::string arity_err;
    EXPECT_TRUE(!ink::validate_cli_option_arity(2, missing_val_argv, 1, arity_err));
    EXPECT_TRUE(arity_err.find("--ssd-cache") != std::string::npos);

    const char* ok_val_argv[] = {"warpgrid", "--ssd-cache", "/mnt/nvme"};
    EXPECT_TRUE(ink::validate_cli_option_arity(3, ok_val_argv, 1, arity_err));

    const char* ok_bool_argv[] = {"warpgrid", "--dashboard"};
    EXPECT_TRUE(ink::validate_cli_option_arity(2, ok_bool_argv, 1, arity_err));
}

static void test_toml_config_to_argv_roundtrip_new_and_repeatable_flags() {
    const std::string toml =
        "[server]\n"
        "ssd_cache = \"/mnt/nvme/warpgrid\"\n"
        "ssd_cache_gb = 32\n"
        "dashboard = true\n"
        "kv_dtype = \"fp8\"\n"
        "hicache_ram_gb = 16\n"
        "max_seq = 262144\n"
        "max_slots = 4\n"
        "expert_peer = [\"10.0.0.1:9100\", \"10.0.0.2:9100\"]\n";

    std::vector<std::string> out_argv;
    std::string err;
    EXPECT_TRUE(ink::parse_toml_config_to_argv(toml, out_argv, err));
    EXPECT_TRUE(err.empty());

    const std::vector<std::string> expected = {
        "--ssd-cache", "/mnt/nvme/warpgrid",
        "--ssd-cache-gb", "32",
        "--dashboard",
        "--kv-dtype", "fp8",
        "--hicache-ram-gb", "16",
        "--max-seq-len", "262144",
        "--max-slots", "4",
        "--expert-peer", "10.0.0.1:9100",
        "--expert-peer", "10.0.0.2:9100",
    };
    EXPECT_EQ(out_argv.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(out_argv[i], expected[i]);
    }

    const std::string tmp_toml = "/tmp/warpgrid_test_unified_cli_" +
        std::to_string(static_cast<unsigned long long>(::getpid())) + ".toml";
    {
        std::ofstream ofs(tmp_toml);
        ofs << "dashboard = true\n"
            << "local_kv_fp8 = false\n"
            << "cpu_pin = false\n"
            << "ssd_cache = \"/from/toml\"\n";
    }

    std::vector<std::string> raw = {
        "warpgrid", "--config", tmp_toml,
        "--no-dashboard", "--local-kv-fp8", "--ssd-cache", "/from/cli"
    };
    std::vector<char*> ptrs;
    for (auto& s : raw) ptrs.push_back(s.data());

    std::vector<std::string> expanded;
    std::string cfg_path;
    bool print_cfg = false;
    EXPECT_TRUE(ink::expand_config_argv(static_cast<int>(ptrs.size()), ptrs.data(),
                                        expanded, cfg_path, print_cfg, err));

    auto has_tok = [&](const std::string& t) {
        return std::find(expanded.begin(), expanded.end(), t) != expanded.end();
    };
    EXPECT_TRUE(!has_tok("--dashboard"));
    EXPECT_TRUE(has_tok("--no-dashboard"));
    EXPECT_TRUE(!has_tok("--no-local-kv-fp8"));
    EXPECT_TRUE(has_tok("--local-kv-fp8"));
    EXPECT_TRUE(has_tok("--no-cpu-pin"));
    EXPECT_TRUE(!has_tok("/from/toml"));
    EXPECT_TRUE(has_tok("/from/cli"));

    std::remove(tmp_toml.c_str());
}

}
