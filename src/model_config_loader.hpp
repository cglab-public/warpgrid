#pragma once
#include "json.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink::cfg {

inline bool resolve_safe_json_file_path(const std::string& path, std::filesystem::path& out) {
    if (path.empty() || path.find('\0') != std::string::npos) {
        return false;
    }
    const std::filesystem::path raw(path);
    for (const auto& part : raw) {
        if (part == "..") return false;
    }
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::canonical(raw, ec);
    if (ec || canon.empty()) return false;
    for (const auto& part : canon) {
        if (part == "..") return false;
    }
    if (!std::filesystem::is_regular_file(canon, ec) || ec) return false;
    out = canon;
    return true;
}

inline bool resolve_safe_child_json_path(
    const std::string& model_dir, const char* filename, std::filesystem::path& out) {
    if (model_dir.empty() || filename == nullptr || filename[0] == '\0') return false;
    if (model_dir.find('\0') != std::string::npos) {
        return false;
    }
    const std::filesystem::path raw_dir(model_dir);
    for (const auto& part : raw_dir) {
        if (part == "..") return false;
    }
    const std::string fn(filename);
    if (fn == "." || fn == ".." || fn.find('/') != std::string::npos ||
        fn.find('\\') != std::string::npos || fn.find('\0') != std::string::npos) {
        return false;
    }
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::weakly_canonical(raw_dir, ec);
    if (ec || base.empty() || !std::filesystem::is_directory(base, ec) || ec) return false;
    const std::filesystem::path candidate = base / fn;
    if (candidate.parent_path() != base) return false;
    const std::string base_s = base.string();
    const std::string cand_s = candidate.string();
    if (cand_s.size() <= base_s.size() || cand_s.compare(0, base_s.size(), base_s) != 0) return false;
    const std::filesystem::path canon = std::filesystem::canonical(candidate, ec);
    if (ec || canon.empty() || !std::filesystem::is_regular_file(canon, ec) || ec) return false;
    out = canon;
    return true;
}

inline bool try_parse_json_file(const std::string& path, json::Value& out) {
    std::filesystem::path safe_path;
    if (!resolve_safe_json_file_path(path, safe_path)) return false;
    std::ifstream f(safe_path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    try {
        out = json::parse(ss.str());
        return true;
    } catch (...) {
        return false;
    }
}

inline bool try_parse_dir_config_json(const std::string& model_dir, json::Value& out) {
    std::filesystem::path safe_path;
    if (!resolve_safe_child_json_path(model_dir, "config.json", safe_path)) return false;
    std::ifstream f(safe_path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    try {
        out = json::parse(ss.str());
        return true;
    } catch (...) {
        return false;
    }
}

inline json::Value load_json_file(const std::string& path, const std::string& open_error_prefix) {
    std::filesystem::path safe_path;
    if (!resolve_safe_json_file_path(path, safe_path)) {
        throw std::runtime_error(open_error_prefix + path);
    }
    std::ifstream f(safe_path, std::ios::binary);
    if (!f) throw std::runtime_error(open_error_prefix + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return json::parse(ss.str());
}

inline json::Value load_dir_config_json(const std::string& model_dir, const std::string& open_error_prefix) {
    const std::filesystem::path raw_p = std::filesystem::path(model_dir) / "config.json";
    std::filesystem::path safe_path;
    if (!resolve_safe_child_json_path(model_dir, "config.json", safe_path)) {
        throw std::runtime_error(open_error_prefix + raw_p.string());
    }
    std::ifstream f(safe_path, std::ios::binary);
    if (!f) throw std::runtime_error(open_error_prefix + raw_p.string());
    std::ostringstream ss;
    ss << f.rdbuf();
    return json::parse(ss.str());
}

inline const json::Value& unwrap_text_config(const json::Value& root) {
    for (const char* key : {"text_config", "llm_config", "language_config"}) {
        if (root.contains(key) && root[key].is_object()) {
            return root[key];
        }
    }
    return root;
}

inline const json::Value* get_object(const json::Value& obj, const char* key) {
    if (obj.contains(key) && obj[key].is_object()) return &obj[key];
    return nullptr;
}

inline const json::Value* get_object_fallback(
    const json::Value& primary, const json::Value& fallback, const char* key) {
    if (const json::Value* p = get_object(primary, key)) return p;
    return get_object(fallback, key);
}

inline const json::Value* find_key_fallback(
    const json::Value& primary, const json::Value& fallback, const char* key) {
    if (primary.contains(key)) return &primary[key];
    if (fallback.contains(key)) return &fallback[key];
    return nullptr;
}

inline bool matches_model_type(const json::Value& obj, std::initializer_list<const char*> types) {
    if (!obj.is_object() || !obj.contains("model_type") || !obj["model_type"].is_string()) {
        return false;
    }
    const std::string& mt = obj["model_type"].as_str();
    for (const char* t : types) {
        if (mt == t) return true;
    }
    return false;
}

inline bool matches_architecture_exact(const json::Value& obj, std::initializer_list<const char*> archs) {
    if (!obj.is_object() || !obj.contains("architectures") || !obj["architectures"].is_array()) {
        return false;
    }
    for (const auto& a : obj["architectures"].arr) {
        if (!a.is_string()) continue;
        const std::string& s = a.as_str();
        for (const char* target : archs) {
            if (s == target) return true;
        }
    }
    return false;
}

inline bool matches_architecture_substr(const json::Value& obj, std::initializer_list<const char*> substrs) {
    if (!obj.is_object() || !obj.contains("architectures") || !obj["architectures"].is_array()) {
        return false;
    }
    for (const auto& a : obj["architectures"].arr) {
        if (!a.is_string()) continue;
        const std::string& s = a.as_str();
        for (const char* sub : substrs) {
            if (s.find(sub) != std::string::npos) return true;
        }
    }
    return false;
}

inline bool matches_config_identity(
    const json::Value& root,
    std::initializer_list<const char*> model_types,
    std::initializer_list<const char*> arch_exact,
    std::initializer_list<const char*> arch_substr = {},
    bool check_text_config = true) {
    if (!root.is_object()) return false;
    auto check_one = [&](const json::Value& obj) -> bool {
        if (matches_model_type(obj, model_types)) return true;
        if (matches_architecture_exact(obj, arch_exact)) return true;
        if (matches_architecture_substr(obj, arch_substr)) return true;
        return false;
    };
    if (check_one(root)) return true;
    if (check_text_config) {
        const json::Value& tc = unwrap_text_config(root);
        if (&tc != &root && check_one(tc)) return true;
    }
    return false;
}

inline bool is_model_dir_matching(
    const std::string& model_dir,
    std::initializer_list<const char*> model_types,
    std::initializer_list<const char*> arch_exact,
    std::initializer_list<const char*> arch_substr = {},
    bool check_text_config = true) {
    json::Value root;
    if (!try_parse_dir_config_json(model_dir, root)) return false;
    return matches_config_identity(root, model_types, arch_exact, arch_substr, check_text_config);
}

inline int get_int(const json::Value& obj, const char* key, int def) {
    return (obj.contains(key) && obj[key].is_number()) ? obj[key].as_int(def) : def;
}

inline int64_t get_i64(const json::Value& obj, const char* key, int64_t def) {
    return (obj.contains(key) && obj[key].is_number()) ? obj[key].as_i64(def) : def;
}

inline float get_float(const json::Value& obj, const char* key, float def) {
    return (obj.contains(key) && obj[key].is_number()) ? static_cast<float>(obj[key].as_double(def)) : def;
}

inline double get_double(const json::Value& obj, const char* key, double def) {
    return (obj.contains(key) && obj[key].is_number()) ? obj[key].as_double(def) : def;
}

inline bool get_bool(const json::Value& obj, const char* key, bool def) {
    return (obj.contains(key) && obj[key].is_bool()) ? obj[key].as_bool(def) : def;
}

inline std::string get_str(const json::Value& obj, const char* key, const std::string& def) {
    return (obj.contains(key) && obj[key].is_string()) ? obj[key].as_str() : def;
}

inline int get_int_any(const json::Value& obj, std::initializer_list<const char*> keys, int def) {
    for (const char* k : keys) {
        if (obj.contains(k) && obj[k].is_number()) return obj[k].as_int(def);
    }
    return def;
}

inline int64_t get_i64_any(const json::Value& obj, std::initializer_list<const char*> keys, int64_t def) {
    for (const char* k : keys) {
        if (obj.contains(k) && obj[k].is_number()) return obj[k].as_i64(def);
    }
    return def;
}

inline float get_float_any(const json::Value& obj, std::initializer_list<const char*> keys, float def) {
    for (const char* k : keys) {
        if (obj.contains(k) && obj[k].is_number()) return static_cast<float>(obj[k].as_double(def));
    }
    return def;
}

inline double get_double_any(const json::Value& obj, std::initializer_list<const char*> keys, double def) {
    for (const char* k : keys) {
        if (obj.contains(k) && obj[k].is_number()) return obj[k].as_double(def);
    }
    return def;
}

inline bool get_bool_any(const json::Value& obj, std::initializer_list<const char*> keys, bool def) {
    for (const char* k : keys) {
        if (obj.contains(k) && obj[k].is_bool()) return obj[k].as_bool(def);
    }
    return def;
}

inline std::string get_str_any(
    const json::Value& obj, std::initializer_list<const char*> keys, const std::string& def) {
    for (const char* k : keys) {
        if (obj.contains(k) && obj[k].is_string()) return obj[k].as_str();
    }
    return def;
}

inline void read_int(const json::Value& primary, const json::Value& fallback, const char* key, int& dst) {
    if (primary.contains(key) && primary[key].is_number()) {
        dst = primary[key].as_int(dst);
    } else if (fallback.contains(key) && fallback[key].is_number()) {
        dst = fallback[key].as_int(dst);
    }
}

inline void read_float(const json::Value& primary, const json::Value& fallback, const char* key, float& dst) {
    if (primary.contains(key) && primary[key].is_number()) {
        dst = static_cast<float>(primary[key].as_double(dst));
    } else if (fallback.contains(key) && fallback[key].is_number()) {
        dst = static_cast<float>(fallback[key].as_double(dst));
    }
}

inline void read_bool(const json::Value& primary, const json::Value& fallback, const char* key, bool& dst) {
    if (primary.contains(key) && primary[key].is_bool()) {
        dst = primary[key].as_bool(dst);
    } else if (fallback.contains(key) && fallback[key].is_bool()) {
        dst = fallback[key].as_bool(dst);
    }
}

inline void read_str(const json::Value& primary, const json::Value& fallback, const char* key, std::string& dst) {
    if (primary.contains(key) && primary[key].is_string()) {
        dst = primary[key].as_str();
    } else if (fallback.contains(key) && fallback[key].is_string()) {
        dst = fallback[key].as_str();
    }
}

inline bool read_int_array(const json::Value& obj, const char* key, std::vector<int>& out) {
    if (!obj.contains(key) || !obj[key].is_array()) return false;
    out.clear();
    for (const auto& v : obj[key].arr) {
        if (v.is_number()) out.push_back(v.as_int());
    }
    return true;
}

inline bool read_float_array(const json::Value& obj, const char* key, std::vector<float>& out) {
    if (!obj.contains(key) || !obj[key].is_array()) return false;
    out.clear();
    for (const auto& v : obj[key].arr) {
        if (v.is_number()) out.push_back(static_cast<float>(v.as_double()));
    }
    return true;
}

inline bool read_str_array(const json::Value& obj, const char* key, std::vector<std::string>& out) {
    if (!obj.contains(key) || !obj[key].is_array()) return false;
    out.clear();
    for (const auto& v : obj[key].arr) {
        if (v.is_string()) out.push_back(v.as_str());
    }
    return true;
}

inline bool read_int_set(const json::Value& obj, const char* key, std::set<int>& out) {
    if (!obj.contains(key) || !obj[key].is_array()) return false;
    out.clear();
    for (const auto& v : obj[key].arr) {
        if (v.is_number()) out.insert(v.as_int());
    }
    return true;
}

inline int get_eos_token_id(const json::Value& obj, const char* key, int def) {
    if (!obj.contains(key)) return def;
    const auto& v = obj[key];
    if (v.is_array()) {
        if (!v.arr.empty() && v.arr[0].is_number()) return v.arr[0].as_int(def);
        return def;
    }
    if (v.is_number()) return v.as_int(def);
    return def;
}

inline bool read_eos_token_ids(const json::Value& obj, const char* key, std::vector<int>& out) {
    if (!obj.contains(key)) return false;
    const auto& v = obj[key];
    out.clear();
    if (v.is_array()) {
        for (const auto& e : v.arr) {
            if (e.is_number()) out.push_back(e.as_int());
        }
    } else if (v.is_number()) {
        out.push_back(v.as_int());
    }
    return !out.empty();
}

inline bool read_eos_token_ids_fallback(
    const json::Value& primary, const json::Value& fallback, const char* key, std::vector<int>& out) {
    const json::Value* src = find_key_fallback(primary, fallback, key);
    if (src == nullptr) return false;
    out.clear();
    if (src->is_array()) {
        for (const auto& e : src->arr) {
            if (e.is_number()) out.push_back(e.as_int());
        }
    } else if (src->is_number()) {
        out.push_back(src->as_int());
    }
    return !out.empty();
}

inline void read_rope_params(
    const json::Value& obj,
    float& rope_theta,
    float* partial_rotary_factor = nullptr,
    std::vector<int>* mrope_section = nullptr) {
    rope_theta = get_float(obj, "rope_theta", rope_theta);
    if (partial_rotary_factor != nullptr) {
        *partial_rotary_factor = get_float(obj, "partial_rotary_factor", *partial_rotary_factor);
    }
    if (const json::Value* rp = get_object(obj, "rope_parameters")) {
        rope_theta = get_float(*rp, "rope_theta", rope_theta);
        if (partial_rotary_factor != nullptr) {
            *partial_rotary_factor = get_float(*rp, "partial_rotary_factor", *partial_rotary_factor);
        }
        if (mrope_section != nullptr) {
            read_int_array(*rp, "mrope_section", *mrope_section);
        }
    }
}

template <typename FallbackFn>
inline std::vector<bool> parse_layer_type_mask(
    const json::Value& obj,
    const char* key,
    int num_layers,
    const char* match_type,
    FallbackFn&& fallback_fn) {
    const int n = std::max(0, num_layers);
    std::vector<bool> mask(static_cast<size_t>(n), false);
    if (obj.contains(key) && obj[key].is_array()) {
        const auto& arr = obj[key].arr;
        for (int i = 0; i < n && i < static_cast<int>(arr.size()); ++i) {
            mask[static_cast<size_t>(i)] = (arr[static_cast<size_t>(i)].as_str() == match_type);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            mask[static_cast<size_t>(i)] = fallback_fn(i);
        }
    }
    return mask;
}

}
