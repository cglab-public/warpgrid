#pragma once
#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace ink {

enum class LoopAction {
    Stop,
    CompactHint,
    ContextError,
};

inline bool parse_loop_action(const std::string& s, LoopAction& out) {
    if (s == "stop") { out = LoopAction::Stop; return true; }
    if (s == "compact-hint" || s == "compact_hint") { out = LoopAction::CompactHint; return true; }
    if (s == "context-error" || s == "context_error") { out = LoopAction::ContextError; return true; }
    return false;
}

inline const char* loop_action_name(LoopAction a) {
    switch (a) {
        case LoopAction::Stop: return "stop";
        case LoopAction::CompactHint: return "compact-hint";
        case LoopAction::ContextError: return "context-error";
    }
    return "stop";
}

struct SessionLoopResult {
    bool triggered = false;
    bool warn = false;
    std::string tier;
    int repeats = 0;
    std::string detail;
};

class SessionLoopAnalyzer {
    static constexpr size_t kMaxTrailingAssistantTurns = 16;

    static uint64_t fnv1a_64(const std::string& s) {
        uint64_t h = 14695981039346656037ULL;
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        return h;
    }

    static std::string extract_text(const json::Value& content) {
        if (content.is_string()) return content.as_str();
        if (content.is_array()) {
            std::string out;
            for (const auto& part : content.arr) {
                if (part.is_string()) {
                    if (!out.empty()) out += '\n';
                    out += part.as_str();
                } else if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                    if (!out.empty()) out += '\n';
                    out += part["text"].as_str();
                }
            }
            return out;
        }
        return {};
    }

    static std::string normalize_for_shingles(const std::string& s, bool strip_digits = true) {
        std::string out;
        out.reserve(s.size());
        bool prev_space = false;
        for (unsigned char c : s) {
            if (strip_digits && std::isdigit(c)) {
                out.push_back('#');
                prev_space = false;
            } else if (std::isspace(c)) {
                if (!prev_space) out.push_back(' ');
                prev_space = true;
            } else {
                out.push_back(static_cast<char>(std::tolower(c)));
                prev_space = false;
            }
        }
        return out;
    }

    static std::unordered_set<uint64_t> char_4grams(const std::string& raw, bool strip_digits = true) {
        std::string norm = normalize_for_shingles(raw, strip_digits);
        std::unordered_set<uint64_t> out;
        if (norm.size() < 4) {
            if (!norm.empty()) out.insert(fnv1a_64(norm));
            return out;
        }
        out.reserve(std::min<size_t>(norm.size(), 1024));
        for (size_t i = 0; i + 4 <= norm.size(); ++i) {
            uint64_t g = (static_cast<uint64_t>(static_cast<unsigned char>(norm[i])) << 24)
                       | (static_cast<uint64_t>(static_cast<unsigned char>(norm[i + 1])) << 16)
                       | (static_cast<uint64_t>(static_cast<unsigned char>(norm[i + 2])) << 8)
                       | static_cast<uint64_t>(static_cast<unsigned char>(norm[i + 3]));
            out.insert(g);
        }
        return out;
    }

    static double jaccard(const std::unordered_set<uint64_t>& a, const std::unordered_set<uint64_t>& b) {
        if (a.empty() && b.empty()) return 1.0;
        if (a.empty() || b.empty()) return 0.0;
        const auto& small = (a.size() <= b.size()) ? a : b;
        const auto& large = (a.size() <= b.size()) ? b : a;
        size_t inter = 0;
        for (uint64_t v : small) {
            if (large.find(v) != large.end()) ++inter;
        }
        size_t uni = a.size() + b.size() - inter;
        return uni > 0 ? static_cast<double>(inter) / static_cast<double>(uni) : 0.0;
    }

    static bool is_read_only_bash_cmd(const std::string& cmd) {
        std::string lc;
        lc.reserve(cmd.size());
        for (unsigned char c : cmd) lc.push_back(static_cast<char>(std::tolower(c)));
        // Any redirection or in-place mutation disqualifies read-only classification
        if (lc.find('>') != std::string::npos ||
            lc.find("sed -i") != std::string::npos ||
            lc.find("rm ") != std::string::npos ||
            lc.find("mv ") != std::string::npos ||
            lc.find("cp ") != std::string::npos ||
            lc.find("mkdir ") != std::string::npos ||
            lc.find("touch ") != std::string::npos ||
            lc.find("chmod ") != std::string::npos ||
            lc.find("tee ") != std::string::npos ||
            lc.find("git commit") != std::string::npos ||
            lc.find("git checkout") != std::string::npos ||
            lc.find("git add") != std::string::npos ||
            lc.find("git reset") != std::string::npos ||
            lc.find("make") != std::string::npos ||
            lc.find("clang") != std::string::npos ||
            lc.find("python3 -") != std::string::npos) {
            return false;
        }
        size_t start = lc.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return false;
        static const char* kReadOnlyPrefixes[] = {
            "grep ", "egrep ", "fgrep ", "rg ", "sed -n", "head ", "tail ", "cat ",
            "ls", "wc ", "find ", "git status", "git diff", "git log", "git show",
            "git branch", "nl ", "awk "
        };
        for (const char* p : kReadOnlyPrefixes) {
            size_t plen = std::char_traits<char>::length(p);
            if (lc.compare(start, plen, p) == 0) return true;
        }
        return false;
    }

    static bool is_read_only_tool(const std::string& name, const std::string& args_raw) {
        std::string lc;
        lc.reserve(name.size());
        for (unsigned char c : name) lc.push_back(static_cast<char>(std::tolower(c)));
        if (lc == "read" || lc == "read_file" || lc == "grep" || lc == "glob" ||
            lc == "find" || lc == "ls" || lc == "list_dir" || lc == "search") {
            return true;
        }
        if (lc == "bash" || lc == "shell" || lc == "run_command") {
            try {
                auto parsed = json::parse(args_raw);
                if (parsed.is_object()) {
                    if (parsed.contains("command") && parsed["command"].is_string()) {
                        return is_read_only_bash_cmd(parsed["command"].as_str());
                    }
                    if (parsed.contains("cmd") && parsed["cmd"].is_string()) {
                        return is_read_only_bash_cmd(parsed["cmd"].as_str());
                    }
                }
            } catch (...) {}
            return is_read_only_bash_cmd(args_raw);
        }
        return false;
    }

    struct TurnInfo {
        bool has_tools = false;
        bool read_only_tools = false;
        std::string primary_tool;
        std::string canonical_sig;
        std::string args_concat;
        std::string text;
        std::string result_text;
        uint64_t result_hash = 0;
        bool has_result = false;
    };

public:
    static SessionLoopResult analyze(const json::Value& messages, int tool_threshold = 3) {
        SessionLoopResult res;
        if (!messages.is_array() || messages.arr.empty()) return res;
        int thresh = std::max(2, tool_threshold);

        std::vector<TurnInfo> turns;
        const auto& arr = messages.arr;
        for (size_t i = 0; i < arr.size(); ++i) {
            const auto& m = arr[i];
            if (!m.is_object() || !m.contains("role") || !m["role"].is_string()) continue;
            const std::string& role = m["role"].as_str();
            if (role == "user") {
                // Scope loop detection to the current autonomous agent exchange; a new user turn resets history.
                turns.clear();
                continue;
            }
            if (role == "assistant") {
                TurnInfo ti;
                if (m.contains("content")) ti.text = extract_text(m["content"]);
                if (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].arr.empty()) {
                    ti.has_tools = true;
                    ti.read_only_tools = true;
                    for (const auto& tc : m["tool_calls"].arr) {
                        const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                        std::string fname = (fn.contains("name") && fn["name"].is_string()) ? fn["name"].as_str() : "";
                        if (ti.primary_tool.empty()) ti.primary_tool = fname;
                        std::string args_canon = "{}";
                        if (fn.contains("arguments")) {
                            const auto& a = fn["arguments"];
                            if (a.is_object()) {
                                args_canon = json::dump(a);
                            } else if (a.is_string()) {
                                try {
                                    auto parsed = json::parse(a.as_str());
                                    if (parsed.is_object()) args_canon = json::dump(parsed);
                                    else args_canon = a.as_str();
                                } catch (...) {
                                    args_canon = a.as_str();
                                }
                            }
                        }
                        if (!ti.canonical_sig.empty()) ti.canonical_sig += " || ";
                        ti.canonical_sig += fname + ":" + args_canon;
                        if (!ti.args_concat.empty()) ti.args_concat += " ";
                        ti.args_concat += args_canon;
                        if (!is_read_only_tool(fname, args_canon)) {
                            ti.read_only_tools = false;
                        }
                    }
                }
                // Collect immediately following tool results
                std::string tool_res_concat;
                for (size_t j = i + 1; j < arr.size(); ++j) {
                    const auto& nm = arr[j];
                    if (!nm.is_object() || !nm.contains("role") || !nm["role"].is_string()) break;
                    if (nm["role"].as_str() != "tool") break;
                    ti.has_result = true;
                    if (nm.contains("content")) {
                        tool_res_concat += extract_text(nm["content"]);
                        tool_res_concat += '\n';
                    }
                }
                if (ti.has_result) {
                    ti.result_hash = fnv1a_64(tool_res_concat);
                    // Cap stored result snippet at 4096 bytes for fast O(1) shingle overlap check
                    ti.result_text = tool_res_concat.size() > 4096
                        ? tool_res_concat.substr(0, 4096)
                        : std::move(tool_res_concat);
                }
                turns.push_back(std::move(ti));
            }
        }

        if (turns.empty()) return res;
        if (turns.size() > kMaxTrailingAssistantTurns) {
            turns.erase(turns.begin(), turns.end() - kMaxTrailingAssistantTurns);
        }

        const size_t n = turns.size();
        const TurnInfo& last = turns.back();

        // 1. Signal 2A: Exact cross-turn tool-call repeat (with tool-result diff guard)
        if (last.has_tools && !last.canonical_sig.empty()) {
            size_t win = std::min<size_t>(n, static_cast<size_t>(thresh + 1));
            int exact_total = 0;
            int exact_same_res = 0;
            for (size_t k = 0; k < win; ++k) {
                const auto& t = turns[n - 1 - k];
                if (t.has_tools && t.canonical_sig == last.canonical_sig) {
                    ++exact_total;
                    if (!last.has_result || !t.has_result || t.result_hash == last.result_hash) {
                        ++exact_same_res;
                    }
                }
            }
            // Also check wider window (last 8 turns) for thresh+1 repeats
            size_t wide_win = std::min<size_t>(n, 8);
            int wide_same_res = 0;
            for (size_t k = 0; k < wide_win; ++k) {
                const auto& t = turns[n - 1 - k];
                if (t.has_tools && t.canonical_sig == last.canonical_sig) {
                    if (!last.has_result || !t.has_result || t.result_hash == last.result_hash) {
                        ++wide_same_res;
                    }
                }
            }
            if (exact_same_res >= thresh || wide_same_res >= thresh + 1 || exact_total >= thresh + 2) {
                res.triggered = true;
                res.tier = "session_tool_repeat";
                res.repeats = std::max({exact_same_res, wide_same_res, exact_total});
                res.detail = last.primary_tool + " repeated x" + std::to_string(res.repeats);
                return res;
            }
            if (exact_same_res == thresh - 1) {
                res.warn = true;
                res.tier = "session_tool_repeat";
                res.repeats = exact_same_res;
                res.detail = last.primary_tool + " repeated x" + std::to_string(exact_same_res);
            }
        }

        // 2. Signal 2A-cycle: 2-step tool-call cycle (A, B, A, B, A, B)
        if (n >= 6 && turns[n - 1].has_tools && turns[n - 2].has_tools) {
            const auto& a = turns[n - 1];
            const auto& b = turns[n - 2];
            if (a.canonical_sig != b.canonical_sig &&
                turns[n - 3].canonical_sig == a.canonical_sig &&
                turns[n - 5].canonical_sig == a.canonical_sig &&
                turns[n - 4].canonical_sig == b.canonical_sig &&
                turns[n - 6].canonical_sig == b.canonical_sig) {
                bool a_res_same = (!a.has_result || (turns[n - 3].result_hash == a.result_hash && turns[n - 5].result_hash == a.result_hash));
                bool b_res_same = (!b.has_result || (turns[n - 4].result_hash == b.result_hash && turns[n - 6].result_hash == b.result_hash));
                if (a_res_same && b_res_same) {
                    res.triggered = true;
                    res.warn = false;
                    res.tier = "session_tool_cycle";
                    res.repeats = 3;
                    res.detail = a.primary_tool + "/" + b.primary_tool + " 2-step cycle x3";
                    return res;
                }
            }
        }

        // 3. Signal 2B: Near-duplicate read-only tool-call churning (reset at any mutating turn)
        if (last.has_tools && last.read_only_tools && !last.primary_tool.empty()) {
            // Collect contiguous trailing read-only turns (max 6)
            std::vector<const TurnInfo*> ro_turns;
            for (size_t k = 0; k < n && ro_turns.size() < 6; ++k) {
                const auto& t = turns[n - 1 - k];
                if (!t.has_tools || !t.read_only_tools) break;
                ro_turns.push_back(&t);
            }
            if (ro_turns.size() >= 4) {
                auto ref_shingles = char_4grams(last.args_concat, true);
                auto ref_res_shingles = last.has_result ? char_4grams(last.result_text, false) : std::unordered_set<uint64_t>{};
                int near_dups = 0;
                int redundant_results = 0;
                for (const TurnInfo* tp : ro_turns) {
                    if (tp->primary_tool != last.primary_tool) continue;
                    double sim = jaccard(ref_shingles, char_4grams(tp->args_concat, true));
                    if (sim >= 0.70) {
                        ++near_dups;
                        if (!last.has_result || !tp->has_result ||
                            tp->result_hash == last.result_hash ||
                            jaccard(ref_res_shingles, char_4grams(tp->result_text, false)) >= 0.55) {
                            ++redundant_results;
                        }
                    }
                }
                // Require both near-duplicate calls AND redundant/overlapping tool results
                // so sequential paginated file reads (sed -n 1,200p -> 201,400p -> ...) never false-positive.
                if (near_dups >= 5 && redundant_results >= 3) {
                    res.triggered = true;
                    res.warn = false;
                    res.tier = "session_near_dup";
                    res.repeats = near_dups;
                    res.detail = last.primary_tool + " near-duplicate read-only churn x" + std::to_string(near_dups);
                    return res;
                }
                if (near_dups >= 4 && redundant_results >= 2 && !res.warn) {
                    res.warn = true;
                    res.tier = "session_near_dup";
                    res.repeats = near_dups;
                    res.detail = last.primary_tool + " near-duplicate read-only churn x" + std::to_string(near_dups);
                }
            }
        }

        // 4. Signal 2C: Near-duplicate assistant text turns (non-tool)
        if (n >= 3 && !last.has_tools && last.text.size() >= 40) {
            const auto& t1 = turns[n - 2];
            const auto& t2 = turns[n - 3];
            if (!t1.has_tools && !t2.has_tools && t1.text.size() >= 40 && t2.text.size() >= 40) {
                auto g0 = char_4grams(last.text);
                double s1 = jaccard(g0, char_4grams(t1.text));
                double s2 = jaccard(g0, char_4grams(t2.text));
                if (s1 >= 0.80 && s2 >= 0.80) {
                    res.triggered = true;
                    res.warn = false;
                    res.tier = "session_text_repeat";
                    res.repeats = 3;
                    res.detail = "assistant text repeated x3";
                    return res;
                }
            }
        }

        return res;
    }

    static std::string format_header_value(const std::string& tier, int repeats, const std::string& action) {
        return tier + "; repeats=" + std::to_string(repeats) + "; action=" + action;
    }

    static json::Value make_loop_json(const std::string& tier, int repeats, const std::string& action,
                                      const std::string& detail = "") {
        json::Value v;
        v["detected"] = json::Value{json::Value::Bool, true, 0, ""};
        v["tier"] = json::Value{json::Value::String, false, 0, tier};
        v["repeats"] = json::Value{json::Value::Number, false, static_cast<double>(repeats), ""};
        v["action"] = json::Value{json::Value::String, false, 0, action};
        if (!detail.empty()) {
            v["detail"] = json::Value{json::Value::String, false, 0, detail};
        }
        return v;
    }

    static std::string format_context_error_json(const std::string& tier, int repeats, const std::string& detail) {
        std::string msg = "WarpGrid loop detector triggered compaction (" + tier
            + ", repeats=" + std::to_string(repeats)
            + (detail.empty() ? "" : ", " + detail) + ").";
        return "{\"error\":{\"message\":" + json::escape_str(msg)
            + ",\"type\":\"invalid_request_error\",\"code\":\"context_length_exceeded\"}}";
    }
};

} // namespace ink
