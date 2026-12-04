#pragma once
#include "json.hpp"
#include "unicode_tables.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

// Native C++ Byte-Level BPE Tokenizer + Inkling Chat Template + Reasoning/Tool Parser
class Tokenizer {
    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> merges_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::unordered_map<int32_t, std::string> special_id_to_str_;
    bool ignore_merges_ = false;

    // GPT-2 ByteLevel mapping: byte [0..255] <-> UTF-8 string
    std::string byte_to_u8_[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte_;

    void init_byte_table() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            int cp = cs[i];
            std::string u8;
            if (cp < 0x80) u8.push_back((char)cp);
            else {
                u8.push_back((char)(0xC0 | (cp >> 6)));
                u8.push_back((char)(0x80 | (cp & 0x3F)));
            }
            byte_to_u8_[bs[i]] = u8;
            u8_to_byte_[u8] = (uint8_t)bs[i];
        }
    }

    std::string bytes_to_bpe_str(const std::string& raw) const {
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char c : raw) out += byte_to_u8_[c];
        return out;
    }

    std::string bpe_str_to_bytes(const std::string& s) const {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i];
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > s.size()) len = 1;
            std::string ch = s.substr(i, len);
            auto it = u8_to_byte_.find(ch);
            if (it != u8_to_byte_.end()) out.push_back((char)it->second);
            else out += ch;
            i += len;
        }
        return out;
    }

    void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
        if (piece.empty()) return;
        std::string bpe = bytes_to_bpe_str(piece);
        if (ignore_merges_) {
            auto whole = vocab_.find(bpe);
            if (whole != vocab_.end()) {
                out.push_back(whole->second);
                return;
            }
        }
        // Split into UTF-8 symbols
        std::vector<std::string> syms;
        for (size_t i = 0; i < bpe.size(); ) {
            unsigned char c = (unsigned char)bpe[i];
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > bpe.size()) len = 1;
            syms.push_back(bpe.substr(i, len));
            i += len;
        }
        if (syms.size() == 1) {
            auto it = vocab_.find(syms[0]);
            if (it != vocab_.end()) out.push_back(it->second);
            return;
        }
        while (syms.size() > 1) {
            int32_t best_rank = INT32_MAX;
            size_t best_idx = SIZE_MAX;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string pair = syms[i] + " " + syms[i + 1];
                auto it = merges_.find(pair);
                if (it != merges_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == SIZE_MAX) break;
            std::string merged = syms[best_idx] + syms[best_idx + 1];
            syms[best_idx] = std::move(merged);
            syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
        }
        for (const auto& s : syms) {
            auto it = vocab_.find(s);
            if (it != vocab_.end()) out.push_back(it->second);
        }
    }

    // Qwen4 / Qwen3.5 exact tiktoken pre-tokenizer:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static uint32_t decode_utf8_cp(const std::string& s, size_t i, size_t& clen) {
        size_t n = s.size();
        unsigned char c0 = (unsigned char)s[i];
        if (c0 < 0x80) { clen = 1; return c0; }
        if ((c0 & 0xE0) == 0xC0 && i + 1 < n && ((unsigned char)s[i + 1] & 0xC0) == 0x80) {
            clen = 2;
            return ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)((unsigned char)s[i + 1] & 0x3F);
        }
        if ((c0 & 0xF0) == 0xE0 && i + 2 < n &&
            ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80) {
            clen = 3;
            return ((uint32_t)(c0 & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                   (uint32_t)((unsigned char)s[i + 2] & 0x3F);
        }
        if ((c0 & 0xF8) == 0xF0 && i + 3 < n &&
            ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80 &&
            ((unsigned char)s[i + 3] & 0xC0) == 0x80) {
            clen = 4;
            return ((uint32_t)(c0 & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                   ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | (uint32_t)((unsigned char)s[i + 3] & 0x3F);
        }
        clen = 1;
        return c0;
    }

    static bool u_is_ws(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
               cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 ||
               (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
               cp == 0x202F || cp == 0x205F || cp == 0x3000;
    }

    static bool u_is_number(uint32_t cp) { return unicode_is_number(cp); }
    static bool u_is_mark(uint32_t cp)   { return unicode_is_mark(cp); }
    static bool u_is_letter(uint32_t cp) { return unicode_is_letter(cp); }

public:
    static void pretokenize_qwen4(const std::string& text, std::vector<std::string>& pieces) {
        size_t i = 0, n = text.size();
        auto ascii_lower = [](char ch) -> char {
            return (ch >= 'A' && ch <= 'Z') ? (char)(ch + ('a' - 'A')) : ch;
        };
        auto is_lm = [](uint32_t cp) { return u_is_letter(cp) || u_is_mark(cp); };
        auto is_punct = [](uint32_t cp) { return !u_is_ws(cp) && !u_is_letter(cp) && !u_is_mark(cp) && !u_is_number(cp); };

        while (i < n) {
            // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (text[i] == '\'' && i + 1 < n) {
                char c1 = ascii_lower(text[i + 1]);
                if (i + 2 < n) {
                    char c2 = ascii_lower(text[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pieces.push_back(text.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pieces.push_back(text.substr(i, 2));
                    i += 2;
                    continue;
                }
            }

            size_t clen = 0;
            uint32_t cp = decode_utf8_cp(text, i, clen);

            // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (is_lm(cp)) {
                size_t j = i + clen;
                while (j < n) {
                    size_t nlen = 0;
                    uint32_t ncp = decode_utf8_cp(text, j, nlen);
                    if (!is_lm(ncp)) break;
                    j += nlen;
                }
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (cp != '\r' && cp != '\n' && !u_is_number(cp) && i + clen < n) {
                size_t nlen = 0;
                uint32_t ncp = decode_utf8_cp(text, i + clen, nlen);
                if (is_lm(ncp)) {
                    size_t j = i + clen + nlen;
                    while (j < n) {
                        size_t mlen = 0;
                        uint32_t mcp = decode_utf8_cp(text, j, mlen);
                        if (!is_lm(mcp)) break;
                        j += mlen;
                    }
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            // 3. \p{N} (single digit)
            if (u_is_number(cp)) {
                pieces.push_back(text.substr(i, clen));
                i += clen;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (cp == ' ' && i + 1 < n) {
                size_t nlen = 0;
                uint32_t ncp = decode_utf8_cp(text, i + 1, nlen);
                if (is_punct(ncp)) {
                    size_t j = i + 1 + nlen;
                    while (j < n) {
                        size_t mlen = 0;
                        uint32_t mcp = decode_utf8_cp(text, j, mlen);
                        if (!is_punct(mcp)) break;
                        j += mlen;
                    }
                    while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
            if (is_punct(cp)) {
                size_t j = i + clen;
                while (j < n) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!is_punct(mcp)) break;
                    j += mlen;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }

            // 5. \s*[\r\n]+   6. \s+(?!\S)   7. \s+
            if (u_is_ws(cp)) {
                size_t j = i;
                size_t last_nl_end = i;
                size_t last_ws_start = i;
                while (j < n) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!u_is_ws(mcp)) break;
                    last_ws_start = j;
                    j += mlen;
                    if (mcp == '\r' || mcp == '\n') last_nl_end = j;
                }
                if (last_nl_end > i) {
                    pieces.push_back(text.substr(i, last_nl_end - i));
                    i = last_nl_end;
                } else if (j == n) {
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                } else if (last_ws_start > i) {
                    pieces.push_back(text.substr(i, last_ws_start - i));
                    i = last_ws_start;
                } else {
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                }
                continue;
            }

            // Fallback (unreachable)
            pieces.push_back(text.substr(i, clen));
            i += clen;
        }
    }

    // Inkling-2-Mini / OpenAI o200k_base exact pre-tokenizer:
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static void pretokenize_o200k(const std::string& text, std::vector<std::string>& pieces) {
        size_t i = 0, n = text.size();
        auto ascii_lower = [](char ch) -> char {
            return (ch >= 'A' && ch <= 'Z') ? (char)(ch + ('a' - 'A')) : ch;
        };
        auto is_lm = [](uint32_t cp) { return unicode_is_letter(cp) || unicode_is_mark(cp); };
        auto is_upper_cls = [&](uint32_t cp) { return is_lm(cp) && !unicode_is_lower(cp); };
        auto is_lower_cls = [&](uint32_t cp) { return is_lm(cp) && !unicode_is_upper_title(cp); };
        auto is_punct_o200k = [](uint32_t cp) { return !u_is_ws(cp) && !unicode_is_letter(cp) && !unicode_is_number(cp); };

        auto match_contraction = [&](size_t pos) -> size_t {
            if (pos < n && text[pos] == '\'' && pos + 1 < n) {
                char c1 = ascii_lower(text[pos + 1]);
                if (pos + 2 < n) {
                    char c2 = ascii_lower(text[pos + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        return pos + 3;
                    }
                }
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    return pos + 2;
                }
            }
            return pos;
        };

        auto try_branch1 = [&](size_t p) -> size_t {
            size_t j = p;
            size_t last_l_end = 0;
            while (j < n) {
                size_t mlen = 0;
                uint32_t mcp = decode_utf8_cp(text, j, mlen);
                if (!is_upper_cls(mcp)) break;
                j += mlen;
                if (is_lower_cls(mcp)) last_l_end = j;
            }
            size_t u_end = j;
            while (j < n) {
                size_t mlen = 0;
                uint32_t mcp = decode_utf8_cp(text, j, mlen);
                if (!is_lower_cls(mcp)) break;
                j += mlen;
            }
            if (j > u_end) return match_contraction(j);
            if (last_l_end > p) return match_contraction(last_l_end);
            return 0;
        };

        auto try_branch2 = [&](size_t p) -> size_t {
            size_t j = p;
            while (j < n) {
                size_t mlen = 0;
                uint32_t mcp = decode_utf8_cp(text, j, mlen);
                if (!is_upper_cls(mcp)) break;
                j += mlen;
            }
            if (j == p) return 0;
            while (j < n) {
                size_t mlen = 0;
                uint32_t mcp = decode_utf8_cp(text, j, mlen);
                if (!is_lower_cls(mcp)) break;
                j += mlen;
            }
            return match_contraction(j);
        };

        while (i < n) {
            size_t clen = 0;
            uint32_t cp = decode_utf8_cp(text, i, clen);
            bool can_prefix = (cp != '\r' && cp != '\n' && !unicode_is_letter(cp) && !unicode_is_number(cp));

            // 1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
            size_t end = 0;
            if (can_prefix && i + clen < n) end = try_branch1(i + clen);
            if (!end) end = try_branch1(i);
            if (end) {
                pieces.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }

            // 2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
            if (can_prefix && i + clen < n) end = try_branch2(i + clen);
            if (!end) end = try_branch2(i);
            if (end) {
                pieces.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }

            // 3. \p{N}{1,3}
            if (unicode_is_number(cp)) {
                size_t j = i + clen;
                int cnt = 1;
                while (j < n && cnt < 3) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!unicode_is_number(mcp)) break;
                    j += mlen;
                    ++cnt;
                }
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (cp == ' ' && i + 1 < n) {
                size_t nlen = 0;
                uint32_t ncp = decode_utf8_cp(text, i + 1, nlen);
                if (is_punct_o200k(ncp)) {
                    size_t j = i + 1 + nlen;
                    while (j < n) {
                        size_t mlen = 0;
                        uint32_t mcp = decode_utf8_cp(text, j, mlen);
                        if (!is_punct_o200k(mcp)) break;
                        j += mlen;
                    }
                    while (j < n && (text[j] == '\r' || text[j] == '\n' || text[j] == '/')) ++j;
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
            if (is_punct_o200k(cp)) {
                size_t j = i + clen;
                while (j < n) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!is_punct_o200k(mcp)) break;
                    j += mlen;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n' || text[j] == '/')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }

            // 5. \s*[\r\n]+   6. \s+(?!\S)   7. \s+
            if (u_is_ws(cp)) {
                size_t j = i;
                size_t last_nl_end = i;
                size_t last_ws_start = i;
                while (j < n) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!u_is_ws(mcp)) break;
                    last_ws_start = j;
                    j += mlen;
                    if (mcp == '\r' || mcp == '\n') last_nl_end = j;
                }
                if (last_nl_end > i) {
                    pieces.push_back(text.substr(i, last_nl_end - i));
                    i = last_nl_end;
                } else if (j == n) {
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                } else if (last_ws_start > i) {
                    pieces.push_back(text.substr(i, last_ws_start - i));
                    i = last_ws_start;
                } else {
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                }
                continue;
            }

            pieces.push_back(text.substr(i, clen));
            i += clen;
        }
    }

private:
    // Simple GPT-4o / cl100k-style pre-tokenizer splitting ASCII words, numbers, punctuation, whitespace
    static void pretokenize_plain(const std::string& text, std::vector<std::string>& pieces) {
        size_t i = 0, n = text.size();
        auto is_letter = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; };
        auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
        auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };

        while (i < n) {
            unsigned char c = (unsigned char)text[i];
            if (c == '\r' || c == '\n') {
                size_t j = i;
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (c == ' ' && i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                size_t j = i + 1;
                while (j < n && is_letter((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_letter(c)) {
                size_t j = i + 1;
                while (j < n && is_letter((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_digit(c)) {
                size_t j = i + 1;
                while (j < n && is_digit((unsigned char)text[j]) && (j - i) < 3) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_ws(c)) {
                size_t j = i + 1;
                while (j < n && text[j] == c && !(j + 1 < n && !is_ws((unsigned char)text[j + 1]))) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else {
                size_t j = i + 1;
                while (j < n && !is_letter((unsigned char)text[j]) && !is_digit((unsigned char)text[j]) && !is_ws((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            }
        }
    }

public:
    enum class ChatTemplate { Inkling, Qwen4 };
    ChatTemplate chat_template = ChatTemplate::Inkling;

    int32_t eos_id = 200006;         // <|content_model_end_sampling|> (or <|im_end|> for Qwen4)
    int32_t eos_alt_id = -1;         // <|endoftext|> for Qwen4
    int32_t end_message_id = 200008; // <|end_message|> (or <|im_end|> for Qwen4)
    int32_t thinking_id = 200007;    // <|content_thinking|> (or <think> for Qwen4)
    int32_t thinking_end_id = -1;    // </think> for Qwen4
    int32_t content_text_id = 200004;// <|content_text|>
    int32_t invoke_tool_id = 200012; // <|content_invoke_tool_json|>
    int32_t message_model_id = 200001;// <|message_model|>
    int32_t tool_call_end_id = -1;    // </tool_call> (Qwen4)
    int32_t image_token_id = 200054;

    bool is_stop_token(int32_t id) const {
        return id == eos_id || (eos_alt_id >= 0 && id == eos_alt_id);
    }

    void set_chat_template(ChatTemplate tpl) {
        chat_template = tpl;
        if (tpl == ChatTemplate::Qwen4) {
            auto find_sp = [&](const std::string& s, int32_t fallback) -> int32_t {
                for (const auto& sp : special_tokens_) {
                    if (sp.first == s) return sp.second;
                }
                auto it = vocab_.find(s);
                if (it != vocab_.end()) return it->second;
                return fallback;
            };
            eos_id = find_sp("<|im_end|>", 248046);
            eos_alt_id = find_sp("<|endoftext|>", 248044);
            end_message_id = eos_id;
            thinking_id = find_sp("<think>", -1);
            thinking_end_id = find_sp("</think>", -1);
            content_text_id = -1;
            invoke_tool_id = find_sp("<tool_call>", -1);
            tool_call_end_id = find_sp("</tool_call>", -1);
            message_model_id = -1;
        }
    }

    void load(const std::string& path) {
        init_byte_table();
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open tokenizer.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        auto root = json::parse(ss.str());

        const auto& model_obj = root["model"];
        ignore_merges_ = model_obj.contains("ignore_merges") && model_obj["ignore_merges"].is_bool() &&
                         model_obj["ignore_merges"].as_bool();
        const auto& vocab = model_obj["vocab"];
        int32_t max_id = 0;
        for (const auto& kv : vocab.obj) {
            int32_t id = kv.second.as_int();
            vocab_[kv.first] = id;
            if (id > max_id) max_id = id;
        }
        const auto& added = root["added_tokens"];
        for (const auto& tok : added.arr) {
            int32_t id = tok["id"].as_int();
            std::string content = tok["content"].as_str();
            special_tokens_.push_back({content, id});
            special_id_to_str_[id] = content;
            if (id > max_id) max_id = id;
            if (content == "<|content_model_end_sampling|>") eos_id = id;
            else if (content == "<|end_message|>") end_message_id = id;
            else if (content == "<|content_thinking|>") thinking_id = id;
            else if (content == "<|content_text|>") content_text_id = id;
            else if (content == "<|content_invoke_tool_json|>") invoke_tool_id = id;
            else if (content == "<|message_model|>") message_model_id = id;
            else if (content == "<|unused_200054|>") image_token_id = id;
        }
        // Sort special tokens longest-first for greedy matching
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        id_to_token_.resize((size_t)max_id + 1);
        for (const auto& kv : vocab_) id_to_token_[kv.second] = kv.first;
        for (const auto& kv : special_id_to_str_) id_to_token_[kv.first] = kv.second;

        const auto& merges = root["model"]["merges"];
        merges_.reserve(merges.arr.size() * 2);
        for (size_t i = 0; i < merges.arr.size(); ++i) {
            if (merges.arr[i].is_string()) {
                merges_[merges.arr[i].as_str()] = (int32_t)i;
            } else if (merges.arr[i].is_array() && merges.arr[i].arr.size() == 2) {
                merges_[merges.arr[i].arr[0].as_str() + " " + merges.arr[i].arr[1].as_str()] = (int32_t)i;
            }
        }
        fprintf(stderr, "[warpgrid] Loaded tokenizer: %zu vocab, %zu merges, %zu special tokens\n",
                vocab_.size(), merges_.size(), special_tokens_.size());
    }

    void encode_into(const std::string& text, std::vector<int32_t>& ids, bool allow_special = true) const {
        if (text.empty()) return;
        if (!allow_special) {
            std::vector<std::string> pieces;
            if (chat_template == ChatTemplate::Qwen4) pretokenize_qwen4(text, pieces);
            else pretokenize_o200k(text, pieces);
            for (const auto& pc : pieces) bpe_encode_piece(pc, ids);
            return;
        }
        size_t pos = 0;
        while (pos < text.size()) {
            size_t next_pos = std::string::npos;
            int32_t next_id = -1;
            size_t next_len = 0;
            for (const auto& sp : special_tokens_) {
                size_t p = text.find(sp.first, pos);
                if (p != std::string::npos && (p < next_pos || (p == next_pos && sp.first.size() > next_len))) {
                    next_pos = p;
                    next_id = sp.second;
                    next_len = sp.first.size();
                }
            }
            std::string chunk = (next_pos == std::string::npos) ? text.substr(pos) : text.substr(pos, next_pos - pos);
            if (!chunk.empty()) {
                std::vector<std::string> pieces;
                if (chat_template == ChatTemplate::Qwen4) pretokenize_qwen4(chunk, pieces);
                else pretokenize_o200k(chunk, pieces);
                for (const auto& pc : pieces) bpe_encode_piece(pc, ids);
            }
            if (next_pos == std::string::npos) break;
            ids.push_back(next_id);
            pos = next_pos + next_len;
        }
    }

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const {
        std::vector<int32_t> ids;
        encode_into(text, ids, allow_special);
        return ids;
    }

    std::string decode_token(int32_t id, bool skip_special = false) const {
        if (id < 0 || (size_t)id >= id_to_token_.size()) return "";
        auto sit = special_id_to_str_.find(id);
        if (sit != special_id_to_str_.end()) return skip_special ? "" : sit->second;
        return bpe_str_to_bytes(id_to_token_[id]);
    }

    size_t vocab_size() const { return id_to_token_.size(); }

    std::vector<uint8_t> build_dry_breaker_table() const {
        std::vector<uint8_t> table(id_to_token_.size(), 0);
        for (size_t id = 0; id < id_to_token_.size(); ++id) {
            std::string piece = decode_token(static_cast<int32_t>(id), false);
            for (char c : piece) {
                if (c == '\n' || c == ':' || c == '"' || c == '*' || c == '{' || c == '}' || c == ';') {
                    table[id] = 1;
                    break;
                }
            }
        }
        return table;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id, skip_special);
        return out;
    }

    struct ChatSegment {
        std::string text;
        bool allow_special;
    };

    static std::vector<ChatSegment> render_chat_segments(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) {
        std::vector<ChatSegment> segs;
        auto emit_special = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, true});
        };
        auto emit_literal = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, false});
        };

        if (req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty()) {
            json::Value specs;
            specs.type = json::Value::Array;
            for (const auto& t : req["tools"].arr) {
                const auto& fn = t.contains("function") ? t["function"] : t;
                json::Value spec;
                spec["description"] = fn.contains("description") && fn["description"].is_string()
                    ? fn["description"] : json::Value{json::Value::String, false, 0, ""};
                spec["name"] = fn["name"];
                spec["parameters"] = fn.contains("parameters") ? fn["parameters"] : json::Value{json::Value::Object};
                spec["type"] = t.contains("type") && t["type"].is_string()
                    ? t["type"] : json::Value{json::Value::String, false, 0, "function"};
                specs.arr.push_back(std::move(spec));
            }
            emit_special("<|message_system|>tool_declare<|content_xml|>");
            emit_literal(json::dump(specs));
            emit_special("<|end_message|>");
        }

        auto parse_reasoning_effort = [](const json::Value& re, std::string& out) -> bool {
            if (re.is_string()) {
                const std::string& k = re.as_str();
                if (k == "none") { out = "0"; return true; }
                if (k == "minimal") { out = "0.1"; return true; }
                if (k == "low") { out = "0.2"; return true; }
                if (k == "medium") { out = "0.7"; return true; }
                if (k == "high") { out = "0.9"; return true; }
                if (k == "xhigh" || k == "max") { out = "0.99"; return true; }
            } else if (re.is_number()) {
                double v = re.as_double(0.7);
                if (v == 0.0) {
                    out = "0";
                } else {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "%.2g", v);
                    out = buf;
                }
                return true;
            }
            return false;
        };

        std::string effort_str = "0.7";
        bool effort_set = false;
        if (req.contains("reasoning_effort")) {
            effort_set = parse_reasoning_effort(req["reasoning_effort"], effort_str);
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (!effort_set && ctk.contains("reasoning_effort")) {
                parse_reasoning_effort(ctk["reasoning_effort"], effort_str);
            }
            if (ctk.contains("enable_thinking") && !ctk["enable_thinking"].as_bool(true)) {
                effort_str = "0";
            }
        }

        auto emit_effort = [&]() {
            emit_special("<|message_system|><|content_text|>Thinking effort level: " + effort_str + "<|end_message|>");
        };

        bool effort_emitted = false;
        const auto& msgs = req["messages"];
        std::unordered_map<std::string, std::string> tc_id_to_name;
        size_t img_cursor = 0;
        for (const auto& m : msgs.arr) {
            std::string role = m["role"].as_str();
            if (!effort_emitted && role != "system") {
                emit_effort();
                effort_emitted = true;
            }
            std::string role_tok;
            std::string role_name;
            if (role == "user") role_tok = "<|message_user|>";
            else if (role == "assistant") role_tok = "<|message_model|>";
            else if (role == "system") role_tok = "<|message_system|>";
            else if (role == "tool") role_tok = "<|message_tool|>";
            if (role == "tool") {
                if (m.contains("name") && m["name"].is_string() && !m["name"].as_str().empty()) {
                    role_name = m["name"].as_str();
                } else if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    auto it = tc_id_to_name.find(m["tool_call_id"].as_str());
                    if (it != tc_id_to_name.end()) role_name = it->second;
                }
            } else if (role == "assistant" && m.contains("name") && m["name"].is_string() && !m["name"].as_str().empty()) {
                role_name = m["name"].as_str();
            }

            auto emit_role = [&]() {
                emit_special(role_tok);
                emit_literal(role_name);
            };
            auto emit_role_block = [&](const std::string& tag, const std::string& body) {
                emit_role();
                emit_special(tag);
                emit_literal(body);
                emit_special("<|end_message|>");
            };

            bool has_reasoning = (role == "assistant" && m.contains("reasoning_content") &&
                                  m["reasoning_content"].is_string() && !m["reasoning_content"].as_str().empty());
            bool has_tool_calls = (role == "assistant" && m.contains("tool_calls") &&
                                   m["tool_calls"].is_array() && !m["tool_calls"].arr.empty());

            if (has_reasoning) {
                emit_role_block("<|content_thinking|>", m["reasoning_content"].as_str());
            }
            if (m.contains("content") && m["content"].is_string()) {
                const std::string& cs = m["content"].as_str();
                if (!cs.empty() || !(role == "assistant" && (has_tool_calls || has_reasoning))) {
                    emit_role_block("<|content_text|>", cs);
                }
            } else if (m.contains("content") && m["content"].is_array()) {
                for (const auto& part : m["content"].arr) {
                    if (part.is_string()) {
                        emit_role_block("<|content_text|>", part.as_str());
                    } else if (part.is_object() && part.contains("type") && part["type"].is_string() &&
                               (part["type"].as_str() == "image_url" || part["type"].as_str() == "input_image" || part["type"].as_str() == "image")) {
                        int n_tok = 1;
                        if (image_token_counts && img_cursor < image_token_counts->size()) {
                            n_tok = std::max(1, (*image_token_counts)[img_cursor]);
                        }
                        img_cursor++;
                        emit_role();
                        std::string img_seg = "<|content_image|>";
                        for (int k = 0; k < n_tok; ++k) img_seg += "<|unused_200054|>";
                        img_seg += "<|end_message|>";
                        emit_special(img_seg);
                    } else if (part.contains("text") && part["text"].is_string()) {
                        emit_role_block("<|content_text|>", part["text"].as_str());
                    }
                }
            }
            if (has_tool_calls) {
                for (const auto& tc : m["tool_calls"].arr) {
                    const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                    if (!fn.contains("name") || !fn["name"].is_string()) continue;
                    const std::string& fname = fn["name"].as_str();
                    if (tc.contains("id") && tc["id"].is_string() && !tc["id"].as_str().empty()) {
                        tc_id_to_name[tc["id"].as_str()] = fname;
                    }
                    std::string args_json = "{}";
                    if (fn.contains("arguments")) {
                        const auto& a = fn["arguments"];
                        if (a.is_object()) {
                            args_json = json::dump(a);
                        } else if (a.is_string() && !a.as_str().empty()) {
                            try {
                                auto parsed = json::parse(a.as_str());
                                if (parsed.is_object()) args_json = json::dump(parsed);
                            } catch (...) {}
                        }
                    }
                    emit_special("<|message_model|>");
                    emit_literal(fname);
                    emit_special("<|content_invoke_tool_json|>");
                    emit_literal("{\"name\":" + json::escape_str(fname) + ",\"args\":" + args_json + "}");
                    emit_special("<|end_message|>");
                }
            }
            if (role == "assistant") emit_special("<|content_model_end_sampling|>");
        }
        if (!effort_emitted) emit_effort();
        bool has_tools = req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        if (effort_str == "0" && !has_tools) {
            emit_special("<|message_model|><|content_text|>");
        }
        return segs;
    }

    static std::string render_chat(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) {
        std::string out;
        for (const auto& seg : render_chat_segments(req, image_token_counts)) {
            out += seg.text;
        }
        return out;
    }

    static std::vector<ChatSegment> render_qwen4_chat_segments(const json::Value& req) {
        std::vector<ChatSegment> segs;
        auto emit_special = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, true});
        };
        auto emit_literal = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, false});
        };

        std::string effort = "high";
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            const std::string& re = req["reasoning_effort"].as_str();
            if (re == "none" || re == "off") effort = "off";
            else if (re == "minimal" || re == "low") effort = "low";
            else if (re == "xhigh" || re == "max") effort = "xhigh";
            else effort = "high";
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
                const std::string& re = ctk["reasoning_effort"].as_str();
                if (re == "none" || re == "off") effort = "off";
                else if (re == "minimal" || re == "low") effort = "low";
                else if (re == "xhigh" || re == "max") effort = "xhigh";
                else effort = "high";
            }
            if (ctk.contains("enable_thinking") && !ctk["enable_thinking"].as_bool(true)) {
                effort = "off";
            }
        }

        const auto& msgs = req["messages"];
        auto extract_text = [](const json::Value& v) -> std::string {
            if (v.is_string()) return v.as_str();
            if (v.is_array()) {
                std::string out;
                for (const auto& p : v.arr) {
                    if (p.is_string()) out += p.as_str();
                    else if (p.is_object() && p.contains("text") && p["text"].is_string()) out += p["text"].as_str();
                }
                return out;
            }
            return "";
        };

        // Place static system prompt + tool schemas BEFORE the per-turn reasoning_effort line
        // so RadixPrefixCache retains the entire static prefix even when reasoning_effort changes.
        size_t start_mi = 0;
        std::string lead_sys;
        if (msgs.is_array() && !msgs.arr.empty()) {
            std::string r0 = msgs.arr[0]["role"].as_str();
            if (r0 == "system" || r0 == "developer") {
                lead_sys = msgs.arr[0].contains("content") ? extract_text(msgs.arr[0]["content"]) : "";
                start_mi = 1;
            }
        }
        bool has_tools = req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();

        emit_special("<|im_start|>system\n");
        if (!lead_sys.empty()) {
            emit_literal(lead_sys);
        }
        if (has_tools) {
            if (!lead_sys.empty()) emit_literal("\n\n");
            emit_special("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (const auto& t : req["tools"].arr) {
                emit_literal(json::dump(t));
                emit_special("\n");
            }
            emit_special("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
            emit_literal("<function={function-name}>\n<parameter={parameter-name}>\n"
                         "{parameter-value}\n</parameter>\n</function>\n");
            emit_special("</tool_call>");
        }
        if (!lead_sys.empty() || has_tools) {
            emit_literal("\n\n");
        }
        emit_literal("Reasoning effort is set to " + effort + ".");
        emit_special("<|im_end|>\n");

        for (size_t mi = start_mi; mi < msgs.arr.size(); ++mi) {
            const auto& m = msgs.arr[mi];
            std::string role = m["role"].as_str();
            if (role == "developer") role = "system";
            std::string content = m.contains("content") ? extract_text(m["content"]) : "";
            if (role == "system" || role == "user") {
                emit_special("<|im_start|>" + role + "\n");
                emit_literal(content);
                emit_special("<|im_end|>\n");
            } else if (role == "assistant") {
                auto trim_outer = [](std::string s) -> std::string {
                    size_t a = 0;
                    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
                    size_t b = s.size();
                    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
                    return s.substr(a, b - a);
                };
                std::string reasoning;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    reasoning = trim_outer(m["reasoning_content"].as_str());
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    reasoning = trim_outer(m["reasoning"].as_str());
                }
                std::string trimmed_content = trim_outer(content);
                emit_special("<|im_start|>assistant\n<think>");
                if (!reasoning.empty()) emit_literal(reasoning);
                emit_special("</think>");
                if (!trimmed_content.empty()) emit_literal(trimmed_content);
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"].arr) {
                        std::string fname;
                        std::string fargs_str;
                        if (tc.contains("function") && tc["function"].is_object()) {
                            if (tc["function"].contains("name") && tc["function"]["name"].is_string())
                                fname = tc["function"]["name"].as_str();
                            if (tc["function"].contains("arguments")) {
                                fargs_str = tc["function"]["arguments"].is_string()
                                    ? tc["function"]["arguments"].as_str()
                                    : json::dump(tc["function"]["arguments"]);
                            }
                        }
                        if (fname.empty()) continue;
                        emit_special("<tool_call>\n");
                        std::string body = "<function=" + fname + ">\n";
                        try {
                            auto aobj = fargs_str.empty() ? json::Value{} : json::parse(fargs_str);
                            if (aobj.is_object()) {
                                for (const auto& kv : aobj.obj) {
                                    std::string vstr = kv.second.is_string() ? kv.second.as_str() : json::dump(kv.second);
                                    body += "<parameter=" + kv.first + ">\n" + vstr + "\n</parameter>\n";
                                }
                            }
                        } catch (...) {
                            if (!fargs_str.empty()) {
                                body += "<parameter=input>\n" + fargs_str + "\n</parameter>\n";
                            }
                        }
                        body += "</function>\n";
                        emit_literal(body);
                        emit_special("</tool_call>");
                    }
                }
                emit_special("<|im_end|>\n");
            } else if (role == "tool") {
                emit_special("<|im_start|>tool\n");
                emit_literal(content);
                emit_special("\n<|im_end|>\n");
            }
        }
        emit_special("<|im_start|>assistant\n<think>");
        if (effort == "off") {
            emit_special("</think>");
        }
        return segs;
    }

    std::vector<int32_t> encode_chat(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) const {
        std::vector<int32_t> ids;
        const auto segs = (chat_template == ChatTemplate::Qwen4)
            ? render_qwen4_chat_segments(req)
            : render_chat_segments(req, image_token_counts);
        for (const auto& seg : segs) {
            encode_into(seg.text, ids, seg.allow_special);
        }
        return ids;
    }
};

inline std::string extract_complete_utf8_prefix(std::string& pending) {
    if (pending.empty()) return "";
    size_t n = pending.size();
    size_t i = n - 1;
    size_t cont = 0;
    while (i > 0 && cont < 3 && (static_cast<unsigned char>(pending[i]) & 0xC0u) == 0x80u) {
        --i;
        ++cont;
    }
    unsigned char lead = static_cast<unsigned char>(pending[i]);
    size_t expected = 1;
    if ((lead & 0x80u) == 0x00u) expected = 1;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4;
    else expected = 1;

    size_t avail = n - i;
    if (avail < expected) {
        std::string out = pending.substr(0, i);
        pending.erase(0, i);
        return out;
    }
    std::string out = std::move(pending);
    pending.clear();
    return out;
}

inline bool parse_qwen4_xml_tool(const std::string& raw, std::string& fname, std::string& fargs,
                                 const json::Value* tools = nullptr) {
    auto trim_ws = [](std::string s) -> std::string {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return "";
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };
    size_t fpos = raw.find("<function=");
    if (fpos == std::string::npos) return false;
    size_t fend = raw.find('>', fpos + 10);
    if (fend == std::string::npos) return false;
    fname = trim_ws(raw.substr(fpos + 10, fend - (fpos + 10)));
    if (fname.empty()) return false;

    const json::Value* params_root = nullptr;
    const json::Value* props = nullptr;
    if (tools && tools->is_array()) {
        for (const auto& t : tools->arr) {
            if (!t.is_object()) continue;
            const json::Value* fn = t.contains("function") && t["function"].is_object() ? &t["function"] : &t;
            if (fn->contains("name") && (*fn)["name"].is_string() && (*fn)["name"].as_str() == fname) {
                if (fn->contains("parameters") && (*fn)["parameters"].is_object()) {
                    params_root = &(*fn)["parameters"];
                    if (params_root->contains("properties") && (*params_root)["properties"].is_object()) {
                        props = &(*params_root)["properties"];
                    }
                }
                break;
            }
        }
    }

    auto is_strict_json_number = [](const std::string& s) -> bool {
        if (s.empty()) return false;
        size_t i = 0, n = s.size();
        if (s[i] == '-') {
            ++i;
            if (i == n) return false;
        }
        if (s[i] == '0') {
            ++i;
            if (i < n && s[i] >= '0' && s[i] <= '9') return false;
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        } else {
            return false;
        }
        if (i < n && s[i] == '.') {
            ++i;
            if (i == n || s[i] < '0' || s[i] > '9') return false;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
            if (i == n || s[i] < '0' || s[i] > '9') return false;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        return i == n;
    };

    json::Value args_obj;
    args_obj.type = json::Value::Object;
    size_t cur = fend + 1;
    bool found_fn_close = false;
    while (cur < raw.size()) {
        while (cur < raw.size() && (raw[cur] == ' ' || raw[cur] == '\t' || raw[cur] == '\r' || raw[cur] == '\n')) {
            ++cur;
        }
        if (cur >= raw.size()) break;
        if (raw.compare(cur, 11, "</function>") == 0) {
            size_t tail = cur + 11;
            while (tail < raw.size() && (raw[tail] == ' ' || raw[tail] == '\t' || raw[tail] == '\r' || raw[tail] == '\n')) {
                ++tail;
            }
            if (tail != raw.size()) return false;
            found_fn_close = true;
            break;
        }
        if (raw.compare(cur, 11, "<parameter=") != 0) {
            return false;
        }
        size_t pend = raw.find('>', cur + 11);
        if (pend == std::string::npos) return false;
        std::string pkey = trim_ws(raw.substr(cur + 11, pend - (cur + 11)));
        size_t vstart = pend + 1;
        size_t pclose = std::string::npos;
        size_t search_pos = vstart;
        while (true) {
            size_t cand = raw.find("</parameter>", search_pos);
            if (cand == std::string::npos) break;
            size_t after = cand + 12;
            while (after < raw.size() && (raw[after] == ' ' || raw[after] == '\t' || raw[after] == '\r' || raw[after] == '\n')) {
                ++after;
            }
            if (after < raw.size()) {
                if (raw.compare(after, 11, "<parameter=") == 0) {
                    pclose = cand;
                    break;
                }
                if (raw.compare(after, 11, "</function>") == 0) {
                    size_t tail = after + 11;
                    while (tail < raw.size() && (raw[tail] == ' ' || raw[tail] == '\t' || raw[tail] == '\r' || raw[tail] == '\n')) {
                        ++tail;
                    }
                    if (tail == raw.size()) {
                        pclose = cand;
                        break;
                    }
                }
            }
            search_pos = cand + 12;
        }
        if (pclose == std::string::npos) return false;
        std::string pval = raw.substr(vstart, pclose - vstart);
        if (pval.size() >= 2 && pval[0] == '\r' && pval[1] == '\n') pval.erase(0, 2);
        else if (!pval.empty() && pval[0] == '\n') pval.erase(0, 1);
        if (pval.size() >= 2 && pval[pval.size() - 2] == '\r' && pval.back() == '\n') pval.erase(pval.size() - 2);
        else if (!pval.empty() && pval.back() == '\n') pval.pop_back();

        if (!pkey.empty()) {
            bool schema_string = false;
            bool schema_nullable = false;
            if (props && props->contains(pkey) && (*props)[pkey].is_object()) {
                auto resolve_ref = [&](const std::string& ref) -> const json::Value* {
                    if (!params_root || ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
                    const json::Value* cur_v = params_root;
                    size_t pos = 2;
                    while (pos < ref.size()) {
                        size_t slash = ref.find('/', pos);
                        std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
                        if (!cur_v->is_object() || !cur_v->contains(seg)) return nullptr;
                        cur_v = &(*cur_v)[seg];
                        if (slash == std::string::npos) break;
                        pos = slash + 1;
                    }
                    return cur_v;
                };
                auto inspect_schema = [&](auto& self, const json::Value& sch, bool& has_str, bool& has_null, int depth) -> bool {
                    if (!sch.is_object() || depth > 8) return false;
                    if (sch.contains("$ref") && sch["$ref"].is_string()) {
                        const json::Value* target = resolve_ref(sch["$ref"].as_str());
                        return target ? self(self, *target, has_str, has_null, depth + 1) : false;
                    }
                    if (sch.contains("type")) {
                        const auto& pt = sch["type"];
                        if (pt.is_string()) {
                            if (pt.as_str() == "string") { has_str = true; return true; }
                            if (pt.as_str() == "null") { has_null = true; return true; }
                            return false;
                        }
                        if (pt.is_array() && !pt.arr.empty()) {
                            for (const auto& item : pt.arr) {
                                if (!item.is_string()) return false;
                                if (item.as_str() == "string") has_str = true;
                                else if (item.as_str() == "null") has_null = true;
                                else return false;
                            }
                            return true;
                        }
                        return false;
                    }
                    const json::Value* branches = nullptr;
                    if (sch.contains("anyOf") && sch["anyOf"].is_array()) branches = &sch["anyOf"];
                    else if (sch.contains("oneOf") && sch["oneOf"].is_array()) branches = &sch["oneOf"];
                    if (branches && !branches->arr.empty()) {
                        for (const auto& br : branches->arr) {
                            if (!self(self, br, has_str, has_null, depth + 1)) return false;
                        }
                        return true;
                    }
                    return false;
                };
                bool has_str = false, has_null = false;
                if (inspect_schema(inspect_schema, (*props)[pkey], has_str, has_null, 0) && has_str) {
                    schema_string = true;
                    schema_nullable = has_null;
                }
            }
            json::Value jv;
            bool parsed_json = false;
            std::string trimmed = trim_ws(pval);
            if (schema_string) {
                if (schema_nullable && trimmed == "null") {
                    jv = json::Value{json::Value::Null, false, 0, ""};
                    parsed_json = true;
                }
            } else {
                if (trimmed == "true" || trimmed == "True" || trimmed == "TRUE") {
                    jv = json::Value{json::Value::Bool, true, 0, ""};
                    parsed_json = true;
                } else if (trimmed == "false" || trimmed == "False" || trimmed == "FALSE") {
                    jv = json::Value{json::Value::Bool, false, 0, ""};
                    parsed_json = true;
                } else if (trimmed == "null") {
                    jv = json::Value{json::Value::Null, false, 0, ""};
                    parsed_json = true;
                } else if (!trimmed.empty() && (trimmed[0] == '{' || trimmed[0] == '[')) {
                    try {
                        jv = json::parse(trimmed);
                        parsed_json = true;
                    } catch (...) {}
                } else if (is_strict_json_number(trimmed)) {
                    try {
                        jv = json::parse(trimmed);
                        if (jv.is_number()) parsed_json = true;
                    } catch (...) {}
                }
            }
            if (!parsed_json) {
                jv = json::Value{json::Value::String, false, 0, pval};
            }
            args_obj.obj[pkey] = std::move(jv);
        }
        cur = pclose + 12;
    }
    if (!found_fn_close) return false;
    fargs = json::dump(args_obj);
    return true;
}

} // namespace ink
