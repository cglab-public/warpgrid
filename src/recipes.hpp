#pragma once

#include "auto_optimize.hpp"
#include "cli_options.hpp"
#include "json.hpp"
#include "model_config_loader.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace ink::recipes {

struct RecipeBaseline {
    std::string ledger_run;
    double decode_tok_s = 0.0;
    double prefill_tok_s = 0.0;
    double mean_a = 0.0;
};

struct HardwareRecipe {
    std::string name;
    std::string version;
    std::string platform;
    std::string model_family;
    std::string description;
    std::vector<std::string> flags;
    RecipeBaseline baseline;
};

inline std::vector<HardwareRecipe> builtin_recipes() {
    return {
        {
            "dgx-spark/qwen4-35b",
            "v1",
            "dgx-spark",
            "qwen4",
            "DGX Spark GB10 CUDA NVFP4 drafter + 262K context",
            {"--draft-nvfp4", "--max-slots", "4", "--max-seq-len", "262144", "--max-chunk", "4096", "--draft-k", "7"},
            {"dgx-spark/qwen4-35b", 0.0, 0.0, 0.0},
        },
        {
            "dgx-spark-tp2/deepseek-v41",
            "v1",
            "dgx-spark",
            "deepseek_v41",
            "2x DGX Spark TP=2 DeepSeek-V4.1 EXL3 with DSpark drafter",
            {"--tp-size", "2", "--max-slots", "8", "--max-seq-len", "262144", "--max-chunk", "2048", "--draft-k", "5"},
            {"dgx-spark-tp2/deepseek-v41", 0.0, 0.0, 0.0},
        },
        {
            "dgx-spark/inkling2",
            "v1",
            "dgx-spark",
            "inkling2",
            "DGX Spark GB10 Inkling-2-Mini NVFP4 + native MTP tree",
            {"--draft-nvfp4", "--mtp-tree", "--max-slots", "4", "--max-seq-len", "262144", "--max-chunk", "2048"},
            {"dgx-spark/inkling2", 0.0, 0.0, 0.0},
        },
        {
            "strix-halo/qwen4-35b",
            "v1",
            "strix-halo",
            "qwen4",
            "Strix Halo gfx1151 ROCm UMA Qwen4-35B with FP8 KV for GTT headroom",
            {"--kv-dtype", "fp8", "--max-slots", "4", "--max-seq-len", "262144", "--max-chunk", "2048"},
            {"strix-halo/qwen4-35b", 0.0, 0.0, 0.0},
        },
        {
            "strix-halo/inkling2",
            "v1",
            "strix-halo",
            "inkling2",
            "Strix Halo gfx1151 ROCm UMA Inkling-2-Mini with FP8 KV (pass --dflash2 <dir> to enable drafting)",
            {"--kv-dtype", "fp8", "--max-slots", "4", "--max-seq-len", "262144", "--max-chunk", "2048"},
            {"strix-halo/inkling2", 0.0, 0.0, 0.0},
        },
        {
            "m5-max/qwen4-35b",
            "v1",
            "m5-max",
            "qwen4",
            "Apple M5 Max Metal 4.0 Qwen4-35B 262K resident context",
            {"--max-slots", "4", "--max-seq-len", "262144", "--max-chunk", "2048"},
            {"m5-max/qwen4-35b", 0.0, 0.0, 0.0},
        },
        {
            "m5-max/inkling2",
            "v1",
            "m5-max",
            "inkling2",
            "Apple M5 Max Metal 4.0 Inkling-2-Mini with native MTP tree",
            {"--mtp-tree", "--max-slots", "4", "--max-seq-len", "262144", "--max-chunk", "2048"},
            {"m5-max/inkling2", 0.0, 0.0, 0.0},
        },
    };
}

inline std::optional<HardwareRecipe> find_recipe(const std::string& query) {
    std::string norm = ink::auto_opt::detail::to_lower_ascii(query);
    std::string req_version;
    size_t at_pos = norm.find('@');
    if (at_pos != std::string::npos) {
        req_version = norm.substr(at_pos + 1);
        norm = norm.substr(0, at_pos);
    }
    for (const auto& r : builtin_recipes()) {
        if (ink::auto_opt::detail::to_lower_ascii(r.name) == norm) {
            if (!req_version.empty() && ink::auto_opt::detail::to_lower_ascii(r.version) != req_version) {
                continue;
            }
            return r;
        }
    }
    return std::nullopt;
}

inline std::optional<HardwareRecipe> recommend_recipe(const ink::auto_opt::HardwareProfile& hw,
                                                      const ink::auto_opt::ModelProfile& model) {
    const auto plat = ink::auto_opt::classify_hardware_platform(hw);
    std::string plat_str = ink::auto_opt::hardware_platform_name(plat);
    std::string fam;
    switch (model.arch) {
        case ink::auto_opt::ModelArch::Qwen4: fam = "qwen4"; break;
        case ink::auto_opt::ModelArch::Inkling2: fam = "inkling2"; break;
        case ink::auto_opt::ModelArch::DeepSeekV41Exl3:
        case ink::auto_opt::ModelArch::DeepSeekV41Gguf: fam = "deepseek_v41"; break;
        default: break;
    }
    if (fam.empty()) return std::nullopt;
    for (const auto& r : builtin_recipes()) {
        if (r.platform == plat_str && r.model_family == fam) {
            return r;
        }
    }
    return std::nullopt;
}

inline std::vector<RecipeBaseline> load_ledger_baselines(const std::string& ledger_path) {
    std::vector<RecipeBaseline> out;
    std::filesystem::path safe_path;
    if (!ink::cfg::resolve_safe_json_file_path(ledger_path, safe_path)) return out;
    std::ifstream ifs(safe_path);
    if (!ifs) return out;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        try {
            auto j = json::parse(line);
            if (!j.is_object()) continue;
            RecipeBaseline b;
            if (j.contains("run") && j["run"].is_string()) b.ledger_run = j["run"].as_str();
            if (b.ledger_run.empty()) continue;
            if (j.contains("decode_c1_tok_s") && j["decode_c1_tok_s"].is_number()) {
                b.decode_tok_s = j["decode_c1_tok_s"].as_double(0.0);
            } else if (j.contains("decode_code_tok_s") && j["decode_code_tok_s"].is_number()) {
                b.decode_tok_s = j["decode_code_tok_s"].as_double(0.0);
            }
            if (j.contains("prefill_tok_s") && j["prefill_tok_s"].is_number()) {
                b.prefill_tok_s = j["prefill_tok_s"].as_double(0.0);
            } else if (j.contains("prefill_4k_tok_s") && j["prefill_4k_tok_s"].is_number()) {
                b.prefill_tok_s = j["prefill_4k_tok_s"].as_double(0.0);
            }
            if (j.contains("mean_a") && j["mean_a"].is_number()) {
                b.mean_a = j["mean_a"].as_double(0.0);
            }
            out.push_back(std::move(b));
        } catch (...) {}
    }
    return out;
}

inline std::vector<HardwareRecipe> enrich_recipes_from_ledger(const std::vector<HardwareRecipe>& recipes,
                                                              const std::string& ledger_path) {
    auto out = recipes;
    auto entries = load_ledger_baselines(ledger_path);
    for (auto& r : out) {
        for (const auto& e : entries) {
            if (e.ledger_run == r.name || e.ledger_run == r.baseline.ledger_run) {
                r.baseline = e;
            }
        }
    }
    return out;
}

inline std::vector<std::string> expand_recipe_into_argv(const HardwareRecipe& recipe,
                                                        const std::vector<std::string>& user_argv) {
    std::set<std::string> user_flags;
    for (size_t i = 1; i < user_argv.size(); ++i) {
        const auto* opt = ink::find_cli_option(user_argv[i]);
        if (!opt) continue;
        std::string canon = std::string(opt->canonical_name.empty() ? opt->name : opt->canonical_name);
        user_flags.insert(canon);
        if (!opt->negated_pair.empty()) {
            user_flags.insert(std::string(opt->negated_pair));
        }
        if ((opt->kind == ink::CliOptionKind::Value || opt->kind == ink::CliOptionKind::RepeatableValue) &&
            i + 1 < user_argv.size()) {
            ++i;
        }
    }

    std::vector<std::string> out;
    if (!user_argv.empty()) out.push_back(user_argv[0]);

    for (size_t i = 0; i < recipe.flags.size(); ++i) {
        const std::string& tok = recipe.flags[i];
        const auto* opt = ink::find_cli_option(tok);
        const bool takes_val = opt && (opt->kind == ink::CliOptionKind::Value ||
                                       opt->kind == ink::CliOptionKind::RepeatableValue);
        std::string canon = opt
            ? std::string(opt->canonical_name.empty() ? opt->name : opt->canonical_name)
            : tok;
        const bool overridden = user_flags.count(canon) > 0;
        if (!overridden) {
            out.push_back(tok);
            if (takes_val && i + 1 < recipe.flags.size()) {
                out.push_back(recipe.flags[i + 1]);
            }
        }
        if (takes_val && i + 1 < recipe.flags.size()) {
            ++i;
        }
    }

    for (size_t i = 1; i < user_argv.size(); ++i) {
        out.push_back(user_argv[i]);
    }
    return out;
}

inline std::string format_recipes_list(const std::vector<HardwareRecipe>& recipes) {
    std::ostringstream oss;
    oss << "Available WarpGrid recipes:\n";
    for (const auto& r : recipes) {
        oss << "  " << r.name << "@" << r.version << " [" << r.platform << "] - " << r.description;
        if (r.baseline.decode_tok_s > 0.0) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), " (baseline: %.1f tok/s)", r.baseline.decode_tok_s);
            oss << buf;
        }
        oss << "\n    flags:";
        for (const auto& f : r.flags) oss << " " << f;
        oss << "\n";
    }
    return oss.str();
}

}
