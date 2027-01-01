#pragma once
#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ink {

inline constexpr int64_t kMeshPrefixDefaultTtlMs = 60000;
inline constexpr int64_t kMeshPrefixMinTtlMs = 100;
inline constexpr int64_t kMeshPrefixMaxTtlMs = 3600000;
inline constexpr size_t kMeshPrefixDefaultMaxEntries = 8192u;
inline constexpr size_t kMeshPrefixDefaultBlockBytes = 256u;
inline constexpr size_t kMeshPrefixDefaultMaxBlocks = 64u;

enum class MeshPrefixTier : uint8_t {
    Vram = 1,
    Ram = 2,
    Nvme = 3,
};

enum class MeshNodeRole : uint8_t {
    Unified = 0,
    Prefill = 1,
    Decode = 2,
    Drafter = 3,
};

namespace mesh_prefix_detail {

inline std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) out.push_back(static_cast<char>(std::tolower(c)));
    return out;
}

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

inline bool is_control_free(std::string_view sv, size_t max_len) {
    if (sv.size() > max_len) return false;
    for (unsigned char c : sv) {
        if (c < 0x20 || c == 0x7f) return false;
    }
    return true;
}

inline bool is_valid_host_port(std::string_view spec) {
    if (spec.empty() || !is_control_free(spec, 265)) return false;
    std::string_view host;
    std::string_view port;
    if (spec.front() == '[') {
        size_t rb = spec.find(']');
        if (rb == std::string_view::npos || rb + 2 > spec.size() || spec[rb + 1] != ':') return false;
        host = spec.substr(1, rb - 1);
        port = spec.substr(rb + 2);
    } else {
        size_t colon = spec.rfind(':');
        if (colon == std::string_view::npos || colon == 0 || colon + 1 >= spec.size()) return false;
        if (spec.find(':') != colon) return false;
        host = spec.substr(0, colon);
        port = spec.substr(colon + 1);
    }
    if (host.empty() || port.empty() || port.size() > 5) return false;
    for (char c : port) {
        if (c < '0' || c > '9') return false;
    }
    int pv = std::atoi(std::string(port).c_str());
    return pv >= 1 && pv <= 65535;
}

inline uint64_t fnv1a_update(uint64_t h, std::string_view data) {
    for (unsigned char c : data) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t non_zero_hash(uint64_t h) {
    return h == 0 ? 1ULL : h;
}

}

inline int64_t mesh_prefix_now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

inline const char* mesh_prefix_tier_name(MeshPrefixTier t) {
    switch (t) {
        case MeshPrefixTier::Vram: return "vram";
        case MeshPrefixTier::Ram: return "ram";
        case MeshPrefixTier::Nvme: return "nvme";
    }
    return "vram";
}

inline int mesh_prefix_tier_rank(MeshPrefixTier t) {
    switch (t) {
        case MeshPrefixTier::Vram: return 3;
        case MeshPrefixTier::Ram: return 2;
        case MeshPrefixTier::Nvme: return 1;
    }
    return 0;
}

inline bool parse_mesh_prefix_tier(std::string_view s, MeshPrefixTier& out) {
    std::string low = mesh_prefix_detail::to_lower_ascii(s);
    if (low == "vram" || low == "tier1" || low == "tier-1" || low == "1") {
        out = MeshPrefixTier::Vram;
        return true;
    }
    if (low == "ram" || low == "hicache" || low == "tier2" || low == "tier-2" || low == "2") {
        out = MeshPrefixTier::Ram;
        return true;
    }
    if (low == "nvme" || low == "ssd" || low == "tier3" || low == "tier-3" || low == "3") {
        out = MeshPrefixTier::Nvme;
        return true;
    }
    return false;
}

inline const char* mesh_node_role_name(MeshNodeRole r) {
    switch (r) {
        case MeshNodeRole::Unified: return "unified";
        case MeshNodeRole::Prefill: return "prefill";
        case MeshNodeRole::Decode: return "decode";
        case MeshNodeRole::Drafter: return "drafter";
    }
    return "unified";
}

inline bool parse_mesh_node_role(std::string_view s, MeshNodeRole& out) {
    std::string low = mesh_prefix_detail::to_lower_ascii(s);
    if (low.empty() || low == "unified" || low == "head" || low == "all") {
        out = MeshNodeRole::Unified;
        return true;
    }
    if (low == "prefill") {
        out = MeshNodeRole::Prefill;
        return true;
    }
    if (low == "decode") {
        out = MeshNodeRole::Decode;
        return true;
    }
    if (low == "drafter" || low == "draft" || low == "spec") {
        out = MeshNodeRole::Drafter;
        return true;
    }
    return false;
}

inline std::string format_mesh_prefix_hash_hex(uint64_t hash) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(hash));
    return std::string(buf);
}

inline bool parse_mesh_prefix_hash_hex(std::string_view s, uint64_t& out) {
    if (s.empty()) return false;
    size_t pos = 0;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        pos = 2;
    }
    if (pos >= s.size() || (s.size() - pos) > 16) return false;
    uint64_t acc = 0;
    for (size_t i = pos; i < s.size(); ++i) {
        int nib = mesh_prefix_detail::hex_nibble(s[i]);
        if (nib < 0) return false;
        acc = (acc << 4) | static_cast<uint64_t>(nib);
    }
    out = acc;
    return true;
}

struct MeshPrefixEntry {
    uint64_t prefix_hash = 0;
    std::string node_id;
    std::string address;
    MeshPrefixTier tier = MeshPrefixTier::Vram;
    MeshNodeRole role = MeshNodeRole::Unified;
    uint32_t prefix_tokens = 0;
    uint64_t model_digest = 0;
    int64_t last_seen_ms = 0;
    int64_t ttl_ms = kMeshPrefixDefaultTtlMs;
};

struct MeshPrefixMatch {
    uint64_t prefix_hash = 0;
    std::string node_id;
    std::string address;
    MeshPrefixTier tier = MeshPrefixTier::Vram;
    MeshNodeRole role = MeshNodeRole::Unified;
    uint32_t prefix_tokens = 0;
    uint64_t model_digest = 0;
    int64_t last_seen_ms = 0;
};

struct MeshPrefixDirectoryConfig {
    size_t max_entries = kMeshPrefixDefaultMaxEntries;
    int64_t default_ttl_ms = kMeshPrefixDefaultTtlMs;
    int64_t max_ttl_ms = kMeshPrefixMaxTtlMs;
};

struct MeshPrefixDirectoryStats {
    uint64_t registrations = 0;
    uint64_t evictions_ttl = 0;
    uint64_t evictions_capacity = 0;
    uint64_t lookups = 0;
    uint64_t hits = 0;
    size_t entries = 0;
};

inline std::string serialize_mesh_prefix_entry_json(const MeshPrefixEntry& e) {
    std::string out;
    out.reserve(320);
    out += "{";
    out += "\"prefix_hash\":" + json::escape_str(format_mesh_prefix_hash_hex(e.prefix_hash)) + ",";
    out += "\"node_id\":" + json::escape_str(e.node_id) + ",";
    out += "\"address\":" + json::escape_str(e.address) + ",";
    out += "\"tier\":" + json::escape_str(mesh_prefix_tier_name(e.tier)) + ",";
    out += "\"role\":" + json::escape_str(mesh_node_role_name(e.role)) + ",";
    out += "\"prefix_tokens\":" + std::to_string(e.prefix_tokens) + ",";
    out += "\"model_digest\":" + json::escape_str(format_mesh_prefix_hash_hex(e.model_digest)) + ",";
    out += "\"last_seen_ms\":" + std::to_string(e.last_seen_ms) + ",";
    out += "\"ttl_ms\":" + std::to_string(e.ttl_ms);
    out += "}";
    return out;
}

inline std::string serialize_mesh_prefix_match_json(const MeshPrefixMatch& m) {
    MeshPrefixEntry e;
    e.prefix_hash = m.prefix_hash;
    e.node_id = m.node_id;
    e.address = m.address;
    e.tier = m.tier;
    e.role = m.role;
    e.prefix_tokens = m.prefix_tokens;
    e.model_digest = m.model_digest;
    e.last_seen_ms = m.last_seen_ms;
    return serialize_mesh_prefix_entry_json(e);
}

inline bool parse_mesh_prefix_entry_value(
    const json::Value& v,
    MeshPrefixEntry& out,
    int64_t default_ttl_ms = kMeshPrefixDefaultTtlMs) {
    if (!v.is_object()) return false;
    MeshPrefixEntry parsed;

    const auto& ph = v["prefix_hash"];
    if (ph.is_string()) {
        if (!parse_mesh_prefix_hash_hex(ph.str, parsed.prefix_hash)) return false;
    } else if (ph.is_number() && ph.num >= 0.0 && ph.num < 18446744073709551616.0) {
        parsed.prefix_hash = static_cast<uint64_t>(ph.num);
    } else {
        return false;
    }
    if (parsed.prefix_hash == 0) return false;

    const auto& addr = v["address"];
    if (!addr.is_string() || !mesh_prefix_detail::is_valid_host_port(addr.str)) return false;
    parsed.address = addr.str;

    if (v["node_id"].is_string() && mesh_prefix_detail::is_control_free(v["node_id"].str, 128)) {
        parsed.node_id = v["node_id"].str;
    }
    if (v["tier"].is_string()) {
        if (!parse_mesh_prefix_tier(v["tier"].str, parsed.tier)) return false;
    }
    if (v["role"].is_string()) {
        if (!parse_mesh_node_role(v["role"].str, parsed.role)) return false;
    }
    if (v["prefix_tokens"].is_number() && v["prefix_tokens"].num >= 0.0) {
        parsed.prefix_tokens = static_cast<uint32_t>(
            std::min<double>(v["prefix_tokens"].num, static_cast<double>(UINT32_MAX)));
    }
    const auto& md = v["model_digest"];
    if (md.is_string() && !md.str.empty()) {
        if (!parse_mesh_prefix_hash_hex(md.str, parsed.model_digest)) return false;
    } else if (md.is_number() && md.num >= 0.0 && md.num < 18446744073709551616.0) {
        parsed.model_digest = static_cast<uint64_t>(md.num);
    }
    parsed.last_seen_ms = v["last_seen_ms"].as_i64(0);
    const int64_t fallback_ttl = default_ttl_ms > 0 ? default_ttl_ms : kMeshPrefixDefaultTtlMs;
    int64_t ttl = v["ttl_ms"].as_i64(fallback_ttl);
    if (ttl <= 0) ttl = fallback_ttl;
    parsed.ttl_ms = std::clamp(ttl, kMeshPrefixMinTtlMs, kMeshPrefixMaxTtlMs);

    out = std::move(parsed);
    return true;
}

inline bool parse_mesh_prefix_entry_json(
    const std::string& body,
    MeshPrefixEntry& out,
    int64_t default_ttl_ms = kMeshPrefixDefaultTtlMs) {
    if (body.empty() || body.size() > 65536u) return false;
    try {
        json::Value v = json::parse(body);
        return parse_mesh_prefix_entry_value(v, out, default_ttl_ms);
    } catch (...) {
        return false;
    }
}

inline std::vector<std::pair<uint64_t, uint32_t>> compute_text_prefix_hashes(
    std::string_view text,
    size_t block_bytes = kMeshPrefixDefaultBlockBytes,
    size_t max_blocks = kMeshPrefixDefaultMaxBlocks) {
    std::vector<std::pair<uint64_t, uint32_t>> out;
    if (text.empty()) return out;
    const size_t blk = std::max<size_t>(16u, block_bytes);
    const size_t cap = std::max<size_t>(1u, max_blocks);
    uint64_t h = 14695981039346656037ULL;
    size_t full_blocks = std::min(text.size() / blk, cap);
    for (size_t b = 0; b < full_blocks; ++b) {
        h = mesh_prefix_detail::fnv1a_update(h, text.substr(b * blk, blk));
        uint32_t est_tokens = static_cast<uint32_t>(std::max<size_t>(1u, ((b + 1u) * blk) / 4u));
        out.emplace_back(mesh_prefix_detail::non_zero_hash(h), est_tokens);
    }
    if (out.empty()) {
        h = mesh_prefix_detail::fnv1a_update(h, text);
        uint32_t est_tokens = static_cast<uint32_t>(std::max<size_t>(1u, text.size() / 4u));
        out.emplace_back(mesh_prefix_detail::non_zero_hash(h), est_tokens);
    }
    std::reverse(out.begin(), out.end());
    return out;
}

inline std::vector<std::pair<uint64_t, uint32_t>> extract_chat_prefix_hashes(
    const std::string& req_body_json,
    size_t max_hashes = kMeshPrefixDefaultMaxBlocks) {
    std::vector<std::pair<uint64_t, uint32_t>> out;
    if (req_body_json.empty()) return out;
    try {
        json::Value j = json::parse(req_body_json);
        if (!j.is_object()) return out;
        if (j.contains("messages") && j["messages"].is_array() && !j["messages"].arr.empty()) {
            uint64_t h = 14695981039346656037ULL;
            if (j.contains("model") && j["model"].is_string() && !j["model"].str.empty()) {
                h = mesh_prefix_detail::fnv1a_update(h, j["model"].str);
                h = mesh_prefix_detail::fnv1a_update(h, "\x1d");
            }
            if (j.contains("tools") && !j["tools"].is_null()) {
                h = mesh_prefix_detail::fnv1a_update(h, json::dump(j["tools"]));
                h = mesh_prefix_detail::fnv1a_update(h, "\x1d");
            }
            if (j.contains("tool_choice") && !j["tool_choice"].is_null()) {
                h = mesh_prefix_detail::fnv1a_update(h, json::dump(j["tool_choice"]));
                h = mesh_prefix_detail::fnv1a_update(h, "\x1d");
            }
            size_t total_bytes = 0;
            const auto& msgs = j["messages"].arr;
            const size_t limit = std::min(msgs.size(), std::max<size_t>(1u, max_hashes));
            for (size_t i = 0; i < limit; ++i) {
                const auto& m = msgs[i];
                if (!m.is_object()) continue;
                std::string role = m["role"].is_string() ? m["role"].str : "";
                std::string name = m["name"].is_string() ? m["name"].str : "";
                std::string tool_call_id = m["tool_call_id"].is_string() ? m["tool_call_id"].str : "";
                std::string content;
                if (m["content"].is_string()) {
                    content = m["content"].str;
                } else if (!m["content"].is_null()) {
                    content = json::dump(m["content"]);
                }
                std::string tool_calls;
                if (m.contains("tool_calls") && !m["tool_calls"].is_null()) {
                    tool_calls = json::dump(m["tool_calls"]);
                }
                h = mesh_prefix_detail::fnv1a_update(h, role);
                h = mesh_prefix_detail::fnv1a_update(h, "\x1f");
                h = mesh_prefix_detail::fnv1a_update(h, name);
                h = mesh_prefix_detail::fnv1a_update(h, "\x1f");
                h = mesh_prefix_detail::fnv1a_update(h, tool_call_id);
                h = mesh_prefix_detail::fnv1a_update(h, "\x1f");
                h = mesh_prefix_detail::fnv1a_update(h, content);
                h = mesh_prefix_detail::fnv1a_update(h, "\x1f");
                h = mesh_prefix_detail::fnv1a_update(h, tool_calls);
                h = mesh_prefix_detail::fnv1a_update(h, "\x1e");
                total_bytes += role.size() + name.size() + tool_call_id.size() + content.size() + tool_calls.size() + 5u;
                uint32_t est_tokens = static_cast<uint32_t>(std::max<size_t>(1u, total_bytes / 4u));
                out.emplace_back(mesh_prefix_detail::non_zero_hash(h), est_tokens);
            }
            std::reverse(out.begin(), out.end());
            return out;
        }
        if (j.contains("prompt") && j["prompt"].is_string() && !j["prompt"].str.empty()) {
            return compute_text_prefix_hashes(j["prompt"].str, kMeshPrefixDefaultBlockBytes, max_hashes);
        }
    } catch (...) {
    }
    return out;
}

class MeshPrefixDirectory {
public:
    explicit MeshPrefixDirectory(MeshPrefixDirectoryConfig cfg = {}) : cfg_(cfg) {
        if (cfg_.max_entries == 0) cfg_.max_entries = kMeshPrefixDefaultMaxEntries;
        if (cfg_.default_ttl_ms <= 0) cfg_.default_ttl_ms = kMeshPrefixDefaultTtlMs;
        if (cfg_.max_ttl_ms < kMeshPrefixMinTtlMs) cfg_.max_ttl_ms = kMeshPrefixMaxTtlMs;
    }

    bool register_prefix(MeshPrefixEntry entry, int64_t now_ms = 0) {
        if (entry.prefix_hash == 0 || !mesh_prefix_detail::is_valid_host_port(entry.address)) {
            return false;
        }
        const int64_t ts = now_ms > 0 ? now_ms : mesh_prefix_now_ms();
        const int64_t ttl = entry.ttl_ms > 0 ? entry.ttl_ms : cfg_.default_ttl_ms;
        entry.ttl_ms = std::clamp(ttl, kMeshPrefixMinTtlMs, cfg_.max_ttl_ms);
        entry.last_seen_ms = ts;

        std::lock_guard<std::mutex> lk(mu_);
        evict_expired_locked(ts);

        const std::string key = make_key(entry.prefix_hash, entry.address);
        auto it = entries_.find(key);
        if (it != entries_.end()) {
            if (entry.model_digest == 0 && it->second.model_digest != 0) {
                entry.model_digest = it->second.model_digest;
            }
            if (entry.node_id.empty() && !it->second.node_id.empty()) {
                entry.node_id = it->second.node_id;
            }
        } else if (entries_.size() >= cfg_.max_entries) {
            evict_one_capacity_locked();
        }
        entries_[key] = std::move(entry);
        ++registrations_;
        return true;
    }

    size_t remove_node(const std::string& address_or_node_id) {
        if (address_or_node_id.empty()) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        size_t removed = 0;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->second.address == address_or_node_id ||
                (!it->second.node_id.empty() && it->second.node_id == address_or_node_id)) {
                it = entries_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

    size_t evict_expired(int64_t now_ms = 0) {
        const int64_t ts = now_ms > 0 ? now_ms : mesh_prefix_now_ms();
        std::lock_guard<std::mutex> lk(mu_);
        return evict_expired_locked(ts);
    }

    std::vector<MeshPrefixMatch> lookup(
        const std::vector<uint64_t>& prefix_hashes,
        uint64_t model_digest = 0,
        int64_t now_ms = 0) const {
        const int64_t ts = now_ms > 0 ? now_ms : mesh_prefix_now_ms();
        std::vector<MeshPrefixMatch> out;
        if (prefix_hashes.empty()) return out;

        std::unordered_set<uint64_t> hash_set(prefix_hashes.begin(), prefix_hashes.end());
        std::lock_guard<std::mutex> lk(mu_);
        ++lookups_;
        for (const auto& kv : entries_) {
            const auto& e = kv.second;
            if (is_expired(e, ts)) continue;
            if (hash_set.find(e.prefix_hash) == hash_set.end()) continue;
            if (model_digest != 0 && e.model_digest != model_digest) continue;
            out.push_back(MeshPrefixMatch{
                e.prefix_hash,
                e.node_id,
                e.address,
                e.tier,
                e.role,
                e.prefix_tokens,
                e.model_digest,
                e.last_seen_ms,
            });
        }
        std::sort(out.begin(), out.end(), [](const MeshPrefixMatch& a, const MeshPrefixMatch& b) {
            if (a.prefix_tokens != b.prefix_tokens) return a.prefix_tokens > b.prefix_tokens;
            const int ra = mesh_prefix_tier_rank(a.tier);
            const int rb = mesh_prefix_tier_rank(b.tier);
            if (ra != rb) return ra > rb;
            if (a.last_seen_ms != b.last_seen_ms) return a.last_seen_ms > b.last_seen_ms;
            if (a.address != b.address) return a.address < b.address;
            return a.node_id < b.node_id;
        });
        if (!out.empty()) ++hits_;
        return out;
    }

    bool lookup_best(
        const std::vector<uint64_t>& prefix_hashes,
        MeshPrefixMatch& out,
        uint64_t model_digest = 0,
        const std::unordered_set<std::string>* allowed_addresses = nullptr,
        int64_t now_ms = 0) const {
        auto matches = lookup(prefix_hashes, model_digest, now_ms);
        for (const auto& m : matches) {
            if (allowed_addresses && allowed_addresses->find(m.address) == allowed_addresses->end()) {
                continue;
            }
            out = m;
            return true;
        }
        return false;
    }

    size_t size(int64_t now_ms = 0) const {
        const int64_t ts = now_ms > 0 ? now_ms : mesh_prefix_now_ms();
        std::lock_guard<std::mutex> lk(mu_);
        size_t live = 0;
        for (const auto& kv : entries_) {
            if (!is_expired(kv.second, ts)) ++live;
        }
        return live;
    }

    MeshPrefixDirectoryStats stats(int64_t now_ms = 0) const {
        const int64_t ts = now_ms > 0 ? now_ms : mesh_prefix_now_ms();
        std::lock_guard<std::mutex> lk(mu_);
        size_t live = 0;
        for (const auto& kv : entries_) {
            if (!is_expired(kv.second, ts)) ++live;
        }
        return MeshPrefixDirectoryStats{
            registrations_,
            evictions_ttl_,
            evictions_capacity_,
            lookups_,
            hits_,
            live,
        };
    }

private:
    static bool is_expired(const MeshPrefixEntry& e, int64_t now_ms) {
        return e.ttl_ms <= 0 || (now_ms > e.last_seen_ms && (now_ms - e.last_seen_ms) > e.ttl_ms);
    }

    static std::string make_key(uint64_t hash, const std::string& addr) {
        return format_mesh_prefix_hash_hex(hash) + "|" + addr;
    }

    size_t evict_expired_locked(int64_t now_ms) {
        size_t removed = 0;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (is_expired(it->second, now_ms)) {
                it = entries_.erase(it);
                ++removed;
                ++evictions_ttl_;
            } else {
                ++it;
            }
        }
        return removed;
    }

    void evict_one_capacity_locked() {
        if (entries_.empty()) return;
        auto victim = entries_.begin();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            const auto& a = it->second;
            const auto& b = victim->second;
            if (a.last_seen_ms != b.last_seen_ms) {
                if (a.last_seen_ms < b.last_seen_ms) victim = it;
            } else if (mesh_prefix_tier_rank(a.tier) != mesh_prefix_tier_rank(b.tier)) {
                if (mesh_prefix_tier_rank(a.tier) < mesh_prefix_tier_rank(b.tier)) victim = it;
            } else if (a.prefix_tokens < b.prefix_tokens) {
                victim = it;
            }
        }
        entries_.erase(victim);
        ++evictions_capacity_;
    }

    MeshPrefixDirectoryConfig cfg_;
    mutable std::mutex mu_;
    std::unordered_map<std::string, MeshPrefixEntry> entries_;
    uint64_t registrations_ = 0;
    uint64_t evictions_ttl_ = 0;
    uint64_t evictions_capacity_ = 0;
    mutable uint64_t lookups_ = 0;
    mutable uint64_t hits_ = 0;
};

}
