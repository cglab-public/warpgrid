#pragma once
#include "json.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink::jinja {

class JinjaError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct Limits {
    size_t max_recursion_depth = 64;
    size_t max_loop_steps = 100000;
    size_t max_output_bytes = 16u * 1024u * 1024u;
};

struct Value;

struct OrderedDict {
    std::vector<std::pair<std::string, Value>> entries;

    Value* find(const std::string& key);
    const Value* find(const std::string& key) const;
    void set(const std::string& key, Value val);
};

struct Value {
    enum class Kind {
        Undefined,
        None,
        Bool,
        Int,
        Float,
        String,
        List,
        Dict,
        Namespace
    };

    Kind kind = Kind::Undefined;
    bool b = false;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::shared_ptr<std::vector<Value>> list;
    std::shared_ptr<OrderedDict> dict;

    static Value make_undefined() { return Value{}; }
    static Value make_none() { Value v; v.kind = Kind::None; return v; }
    static Value make_bool(bool x) { Value v; v.kind = Kind::Bool; v.b = x; return v; }
    static Value make_int(int64_t x) { Value v; v.kind = Kind::Int; v.i = x; return v; }
    static Value make_float(double x) { Value v; v.kind = Kind::Float; v.f = x; return v; }
    static Value make_string(std::string x) { Value v; v.kind = Kind::String; v.s = std::move(x); return v; }
    static Value make_list(std::vector<Value> items = {}) {
        Value v;
        v.kind = Kind::List;
        v.list = std::make_shared<std::vector<Value>>(std::move(items));
        return v;
    }
    static Value make_dict() {
        Value v;
        v.kind = Kind::Dict;
        v.dict = std::make_shared<OrderedDict>();
        return v;
    }
    static Value make_namespace() {
        Value v;
        v.kind = Kind::Namespace;
        v.dict = std::make_shared<OrderedDict>();
        return v;
    }

    bool is_undefined() const { return kind == Kind::Undefined; }
    bool is_none() const { return kind == Kind::None; }
    bool is_bool() const { return kind == Kind::Bool; }
    bool is_int() const { return kind == Kind::Int; }
    bool is_float() const { return kind == Kind::Float; }
    bool is_number() const { return kind == Kind::Int || kind == Kind::Float; }
    bool is_string() const { return kind == Kind::String; }
    bool is_list() const { return kind == Kind::List; }
    bool is_dict() const { return kind == Kind::Dict; }
    bool is_namespace() const { return kind == Kind::Namespace; }
    bool is_mapping() const { return kind == Kind::Dict || kind == Kind::Namespace; }
    bool is_sequence() const { return kind == Kind::List || kind == Kind::String; }
    bool is_iterable() const { return kind == Kind::List || kind == Kind::Dict || kind == Kind::String; }

    void dict_set(const std::string& key, Value val) {
        if (!is_mapping()) {
            kind = Kind::Dict;
            dict = std::make_shared<OrderedDict>();
        }
        dict->set(key, std::move(val));
    }

    double as_double() const {
        if (kind == Kind::Int) return static_cast<double>(i);
        if (kind == Kind::Float) return f;
        if (kind == Kind::Bool) return b ? 1.0 : 0.0;
        return 0.0;
    }

    bool is_truthy() const {
        switch (kind) {
            case Kind::Undefined:
            case Kind::None: return false;
            case Kind::Bool: return b;
            case Kind::Int: return i != 0;
            case Kind::Float: return f != 0.0;
            case Kind::String: return !s.empty();
            case Kind::List: return list && !list->empty();
            case Kind::Dict:
            case Kind::Namespace: return dict && !dict->entries.empty();
        }
        return false;
    }

    static std::string format_float(double val) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.15g", val);
        std::string out(buf);
        if (std::isfinite(val) && out.find('.') == std::string::npos &&
            out.find('e') == std::string::npos && out.find('E') == std::string::npos) {
            out += ".0";
        }
        return out;
    }

    std::string to_repr(int depth = 0) const {
        if (depth > 64) throw JinjaError("repr recursion depth exceeded");
        switch (kind) {
            case Kind::Undefined: return "";
            case Kind::None: return "None";
            case Kind::Bool: return b ? "True" : "False";
            case Kind::Int: return std::to_string(i);
            case Kind::Float: return format_float(f);
            case Kind::String: {
                std::string out = "'";
                for (unsigned char c : s) {
                    if (c == '\\') out += "\\\\";
                    else if (c == '\'') out += "\\'";
                    else if (c == '\n') out += "\\n";
                    else if (c == '\r') out += "\\r";
                    else if (c == '\t') out += "\\t";
                    else out.push_back(static_cast<char>(c));
                }
                out.push_back('\'');
                return out;
            }
            case Kind::List: {
                if (!list || list->empty()) return "[]";
                std::string out = "[";
                for (size_t idx = 0; idx < list->size(); ++idx) {
                    if (idx > 0) out += ", ";
                    out += (*list)[idx].to_repr(depth + 1);
                }
                out += "]";
                return out;
            }
            case Kind::Dict:
            case Kind::Namespace: {
                if (!dict || dict->entries.empty()) return "{}";
                std::string out = "{";
                for (size_t idx = 0; idx < dict->entries.size(); ++idx) {
                    if (idx > 0) out += ", ";
                    out += Value::make_string(dict->entries[idx].first).to_repr(depth + 1);
                    out += ": ";
                    out += dict->entries[idx].second.to_repr(depth + 1);
                }
                out += "}";
                return out;
            }
        }
        return "";
    }

    std::string to_string() const {
        switch (kind) {
            case Kind::Undefined: return "";
            case Kind::None: return "None";
            case Kind::Bool: return b ? "True" : "False";
            case Kind::Int: return std::to_string(i);
            case Kind::Float: return format_float(f);
            case Kind::String: return s;
            case Kind::List: return to_repr(0);
            case Kind::Dict:
            case Kind::Namespace: return to_repr(0);
        }
        return "";
    }

    std::string to_json(int indent = -1, bool sort_keys = false, int depth = 0) const {
        if (depth > 64) throw JinjaError("tojson recursion depth exceeded");
        switch (kind) {
            case Kind::Undefined:
            case Kind::None: return "null";
            case Kind::Bool: return b ? "true" : "false";
            case Kind::Int: return std::to_string(i);
            case Kind::Float: {
                if (!std::isfinite(f)) return "null";
                return format_float(f);
            }
            case Kind::String: return json::escape_str(s);
            case Kind::List: {
                if (!list || list->empty()) return "[]";
                std::string out = "[";
                for (size_t idx = 0; idx < list->size(); ++idx) {
                    if (idx > 0) out += (indent >= 0) ? "," : ", ";
                    if (indent >= 0) {
                        out += "\n";
                        out.append(static_cast<size_t>((depth + 1) * indent), ' ');
                    }
                    out += (*list)[idx].to_json(indent, sort_keys, depth + 1);
                }
                if (indent >= 0) {
                    out += "\n";
                    out.append(static_cast<size_t>(depth * indent), ' ');
                }
                out += "]";
                return out;
            }
            case Kind::Dict:
            case Kind::Namespace: {
                if (!dict || dict->entries.empty()) return "{}";
                std::vector<const std::pair<std::string, Value>*> items;
                items.reserve(dict->entries.size());
                for (const auto& kv : dict->entries) items.push_back(&kv);
                if (sort_keys) {
                    std::sort(items.begin(), items.end(),
                              [](const auto* a, const auto* b) { return a->first < b->first; });
                }
                std::string out = "{";
                for (size_t idx = 0; idx < items.size(); ++idx) {
                    if (idx > 0) out += (indent >= 0) ? "," : ", ";
                    if (indent >= 0) {
                        out += "\n";
                        out.append(static_cast<size_t>((depth + 1) * indent), ' ');
                    }
                    out += json::escape_str(items[idx]->first);
                    out += ": ";
                    out += items[idx]->second.to_json(indent, sort_keys, depth + 1);
                }
                if (indent >= 0) {
                    out += "\n";
                    out.append(static_cast<size_t>(depth * indent), ' ');
                }
                out += "}";
                return out;
            }
        }
        return "null";
    }

    static Value from_json(const json::Value& j, int depth = 0) {
        if (depth > 64) throw JinjaError("JSON conversion depth exceeded");
        switch (j.type) {
            case json::Value::Null: return make_none();
            case json::Value::Bool: return make_bool(j.b);
            case json::Value::Number: {
                if (std::isfinite(j.num) && std::floor(j.num) == j.num &&
                    j.num >= -9007199254740992.0 && j.num <= 9007199254740992.0) {
                    return make_int(static_cast<int64_t>(j.num));
                }
                return make_float(j.num);
            }
            case json::Value::String: return make_string(j.str);
            case json::Value::Array: {
                std::vector<Value> items;
                items.reserve(j.arr.size());
                for (const auto& el : j.arr) items.push_back(from_json(el, depth + 1));
                return make_list(std::move(items));
            }
            case json::Value::Object: {
                Value d = make_dict();
                struct EntryRef {
                    uint32_t idx;
                    const std::string* key;
                    const json::Value* val;
                };
                std::vector<EntryRef> ordered;
                ordered.reserve(j.obj.size());
                for (const auto& [k, v] : j.obj) ordered.push_back({v.member_index, &k, &v});
                std::stable_sort(ordered.begin(), ordered.end(),
                                 [](const EntryRef& a, const EntryRef& b) { return a.idx < b.idx; });
                for (const auto& e : ordered) {
                    d.dict->entries.emplace_back(*e.key, from_json(*e.val, depth + 1));
                }
                return d;
            }
        }
        return make_none();
    }

    bool equals(const Value& o) const {
        if (kind == Kind::Undefined && o.kind == Kind::Undefined) return true;
        if (kind == Kind::None && o.kind == Kind::None) return true;
        if (kind == Kind::Bool && o.kind == Kind::Bool) return b == o.b;
        if ((is_number() || is_bool()) && (o.is_number() || o.is_bool())) {
            if (kind == Kind::Int && o.kind == Kind::Int) return i == o.i;
            return as_double() == o.as_double();
        }
        if (kind != o.kind) return false;
        if (kind == Kind::String) return s == o.s;
        if (kind == Kind::List) {
            if (list->size() != o.list->size()) return false;
            for (size_t idx = 0; idx < list->size(); ++idx) {
                if (!(*list)[idx].equals((*o.list)[idx])) return false;
            }
            return true;
        }
        if (is_mapping()) {
            if (dict->entries.size() != o.dict->entries.size()) return false;
            for (const auto& [k, v] : dict->entries) {
                const Value* ov = o.dict->find(k);
                if (!ov || !v.equals(*ov)) return false;
            }
            return true;
        }
        return false;
    }

    int compare(const Value& o) const {
        if ((is_number() || is_bool()) && (o.is_number() || o.is_bool())) {
            double a = as_double();
            double bv = o.as_double();
            if (a < bv) return -1;
            if (a > bv) return 1;
            return 0;
        }
        if (kind == Kind::String && o.kind == Kind::String) {
            if (s < o.s) return -1;
            if (s > o.s) return 1;
            return 0;
        }
        if (kind == Kind::None && o.kind == Kind::None) return 0;
        if (kind == Kind::None) return -1;
        if (o.kind == Kind::None) return 1;
        throw JinjaError("Cannot compare incompatible types");
    }
};

inline Value* OrderedDict::find(const std::string& key) {
    for (auto& kv : entries) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

inline const Value* OrderedDict::find(const std::string& key) const {
    for (const auto& kv : entries) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

inline void OrderedDict::set(const std::string& key, Value val) {
    for (auto& kv : entries) {
        if (kv.first == key) {
            kv.second = std::move(val);
            return;
        }
    }
    entries.emplace_back(key, std::move(val));
}

using Context = std::unordered_map<std::string, Value>;

namespace detail {

enum class TokKind {
    Eof,
    Ident,
    Int,
    Float,
    String,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Dot,
    Comma,
    Colon,
    Pipe,
    Tilde,
    Plus,
    Minus,
    Star,
    StarStar,
    Slash,
    SlashSlash,
    Percent,
    Assign,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string text;
    int64_t int_val = 0;
    double float_val = 0.0;
};

inline std::vector<Token> lex_expr(const std::string& src) {
    std::vector<Token> out;
    size_t i = 0;
    const size_t n = src.size();
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(src[i]);
        if (std::isspace(c)) {
            ++i;
            continue;
        }
        if (c == '\'' || c == '"') {
            char q = static_cast<char>(c);
            ++i;
            std::string val;
            bool closed = false;
            while (i < n) {
                char ch = src[i++];
                if (ch == q) {
                    closed = true;
                    break;
                }
                if (ch == '\\') {
                    if (i >= n) throw JinjaError("Unterminated escape in string literal");
                    char esc = src[i++];
                    switch (esc) {
                        case 'n': val.push_back('\n'); break;
                        case 'r': val.push_back('\r'); break;
                        case 't': val.push_back('\t'); break;
                        case 'b': val.push_back('\b'); break;
                        case 'f': val.push_back('\f'); break;
                        case '\\': val.push_back('\\'); break;
                        case '\'': val.push_back('\''); break;
                        case '"': val.push_back('"'); break;
                        case '0': val.push_back('\0'); break;
                        case 'x': {
                            if (i + 2 > n) throw JinjaError("Invalid \\x escape");
                            unsigned int hex = 0;
                            for (int k = 0; k < 2; ++k) {
                                char hc = src[i++];
                                hex <<= 4;
                                if (hc >= '0' && hc <= '9') hex |= static_cast<unsigned int>(hc - '0');
                                else if (hc >= 'a' && hc <= 'f') hex |= static_cast<unsigned int>(hc - 'a' + 10);
                                else if (hc >= 'A' && hc <= 'F') hex |= static_cast<unsigned int>(hc - 'A' + 10);
                                else throw JinjaError("Invalid hex digit in \\x escape");
                            }
                            val.push_back(static_cast<char>(hex));
                            break;
                        }
                        default: val.push_back(esc); break;
                    }
                } else {
                    val.push_back(ch);
                }
            }
            if (!closed) throw JinjaError("Unterminated string literal");
            Token t;
            t.kind = TokKind::String;
            t.text = std::move(val);
            out.push_back(std::move(t));
            continue;
        }
        if (std::isdigit(c)) {
            size_t start = i;
            bool is_float = false;
            while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
            if (i + 1 < n && src[i] == '.' && std::isdigit(static_cast<unsigned char>(src[i + 1]))) {
                is_float = true;
                ++i;
                while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
            }
            if (i < n && (src[i] == 'e' || src[i] == 'E')) {
                is_float = true;
                ++i;
                if (i < n && (src[i] == '+' || src[i] == '-')) ++i;
                if (i >= n || !std::isdigit(static_cast<unsigned char>(src[i]))) {
                    throw JinjaError("Malformed float exponent");
                }
                while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) ++i;
            }
            std::string num_str = src.substr(start, i - start);
            Token t;
            if (is_float) {
                t.kind = TokKind::Float;
                t.float_val = std::strtod(num_str.c_str(), nullptr);
            } else {
                t.kind = TokKind::Int;
                t.int_val = std::strtoll(num_str.c_str(), nullptr, 10);
            }
            t.text = std::move(num_str);
            out.push_back(std::move(t));
            continue;
        }
        if (std::isalpha(c) || c == '_') {
            size_t start = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) ++i;
            Token t;
            t.kind = TokKind::Ident;
            t.text = src.substr(start, i - start);
            out.push_back(std::move(t));
            continue;
        }
        auto push_op = [&](TokKind k, size_t len) {
            Token t;
            t.kind = k;
            t.text = src.substr(i, len);
            out.push_back(std::move(t));
            i += len;
        };
        if (i + 1 < n) {
            char c2 = src[i + 1];
            if (c == '=' && c2 == '=') { push_op(TokKind::Eq, 2); continue; }
            if (c == '!' && c2 == '=') { push_op(TokKind::Ne, 2); continue; }
            if (c == '<' && c2 == '=') { push_op(TokKind::Le, 2); continue; }
            if (c == '>' && c2 == '=') { push_op(TokKind::Ge, 2); continue; }
            if (c == '*' && c2 == '*') { push_op(TokKind::StarStar, 2); continue; }
            if (c == '/' && c2 == '/') { push_op(TokKind::SlashSlash, 2); continue; }
        }
        switch (c) {
            case '(': push_op(TokKind::LParen, 1); break;
            case ')': push_op(TokKind::RParen, 1); break;
            case '[': push_op(TokKind::LBracket, 1); break;
            case ']': push_op(TokKind::RBracket, 1); break;
            case '{': push_op(TokKind::LBrace, 1); break;
            case '}': push_op(TokKind::RBrace, 1); break;
            case '.': push_op(TokKind::Dot, 1); break;
            case ',': push_op(TokKind::Comma, 1); break;
            case ':': push_op(TokKind::Colon, 1); break;
            case '|': push_op(TokKind::Pipe, 1); break;
            case '~': push_op(TokKind::Tilde, 1); break;
            case '+': push_op(TokKind::Plus, 1); break;
            case '-': push_op(TokKind::Minus, 1); break;
            case '*': push_op(TokKind::Star, 1); break;
            case '/': push_op(TokKind::Slash, 1); break;
            case '%': push_op(TokKind::Percent, 1); break;
            case '=': push_op(TokKind::Assign, 1); break;
            case '<': push_op(TokKind::Lt, 1); break;
            case '>': push_op(TokKind::Gt, 1); break;
            default:
                throw JinjaError(std::string("Unexpected character in expression: '") + static_cast<char>(c) + "'");
        }
    }
    out.push_back(Token{TokKind::Eof, "", 0, 0.0});
    return out;
}

struct Expr {
    enum class Kind {
        Literal,
        Var,
        List,
        Dict,
        Unary,
        Binary,
        ChainedCompare,
        Ternary,
        GetAttr,
        GetItem,
        Slice,
        Call,
        MethodCall,
        Filter,
        Test
    };

    Kind kind = Kind::Literal;
    Value lit;
    std::string name;
    std::string op;
    std::vector<std::string> ops;
    bool negated = false;
    std::vector<std::shared_ptr<Expr>> children;
    std::vector<std::pair<std::shared_ptr<Expr>, std::shared_ptr<Expr>>> kv_pairs;
    std::vector<std::pair<std::string, std::shared_ptr<Expr>>> kwargs;
};

struct Stmt {
    enum class Kind {
        Text,
        Print,
        If,
        For,
        Set,
        SetAttr,
        BlockSet,
        Macro,
        Generation
    };

    Kind kind = Kind::Text;
    std::string text;
    std::shared_ptr<Expr> expr;
    std::vector<std::pair<std::shared_ptr<Expr>, std::vector<std::shared_ptr<Stmt>>>> branches;
    std::vector<std::shared_ptr<Stmt>> else_body;
    std::vector<std::string> loop_vars;
    std::shared_ptr<Expr> filter_expr;
    std::string target_var;
    std::string target_attr;
    std::vector<std::pair<std::string, std::shared_ptr<Expr>>> macro_params;
    std::vector<std::shared_ptr<Stmt>> body;
};

class ExprParser {
    const std::vector<Token>& toks_;
    size_t pos_ = 0;
    size_t depth_ = 0;
    size_t max_depth_ = 64;

    const Token& peek(size_t offset = 0) const {
        size_t idx = pos_ + offset;
        return idx < toks_.size() ? toks_[idx] : toks_.back();
    }
    const Token& advance() {
        const Token& t = peek();
        if (pos_ + 1 < toks_.size()) ++pos_;
        return t;
    }
    bool match(TokKind k) {
        if (peek().kind == k) {
            advance();
            return true;
        }
        return false;
    }
    bool match_kw(const char* kw) {
        if (peek().kind == TokKind::Ident && peek().text == kw) {
            advance();
            return true;
        }
        return false;
    }
    bool check_kw(const char* kw, size_t offset = 0) const {
        const Token& t = peek(offset);
        return t.kind == TokKind::Ident && t.text == kw;
    }
    void expect(TokKind k, const char* msg) {
        if (!match(k)) throw JinjaError(msg);
    }

    struct DepthGuard {
        size_t& d;
        DepthGuard(size_t& ref, size_t limit) : d(ref) {
            if (++d > limit) throw JinjaError("Maximum expression nesting depth exceeded");
        }
        ~DepthGuard() { --d; }
    };

    void parse_call_args(std::vector<std::shared_ptr<Expr>>& args,
                         std::vector<std::pair<std::string, std::shared_ptr<Expr>>>& kwargs) {
        if (peek().kind == TokKind::RParen) return;
        while (true) {
            if (peek().kind == TokKind::Ident && peek(1).kind == TokKind::Assign) {
                std::string k = advance().text;
                advance();
                kwargs.emplace_back(std::move(k), parse_expr());
            } else {
                args.push_back(parse_expr());
            }
            if (!match(TokKind::Comma)) break;
            if (peek().kind == TokKind::RParen) break;
        }
    }

public:
    ExprParser(const std::vector<Token>& toks, size_t max_depth = 64)
        : toks_(toks), max_depth_(max_depth) {}

    bool at_end() const { return peek().kind == TokKind::Eof; }
    size_t pos() const { return pos_; }
    void set_pos(size_t p) { pos_ = p; }

    std::shared_ptr<Expr> parse_expr() { return parse_ternary(); }

    std::shared_ptr<Expr> parse_ternary() {
        DepthGuard g(depth_, max_depth_);
        auto val = parse_or();
        if (match_kw("if")) {
            auto cond = parse_or();
            std::shared_ptr<Expr> else_val;
            if (match_kw("else")) {
                else_val = parse_ternary();
            } else {
                else_val = std::make_shared<Expr>();
                else_val->kind = Expr::Kind::Literal;
                else_val->lit = Value::make_string("");
            }
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Ternary;
            node->children = {std::move(cond), std::move(val), std::move(else_val)};
            return node;
        }
        return val;
    }

    std::shared_ptr<Expr> parse_or() {
        auto left = parse_and();
        while (match_kw("or")) {
            auto right = parse_and();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = "or";
            node->children = {std::move(left), std::move(right)};
            left = std::move(node);
        }
        return left;
    }

    std::shared_ptr<Expr> parse_and() {
        auto left = parse_not();
        while (match_kw("and")) {
            auto right = parse_not();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = "and";
            node->children = {std::move(left), std::move(right)};
            left = std::move(node);
        }
        return left;
    }

    std::shared_ptr<Expr> parse_not() {
        if (match_kw("not")) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Unary;
            node->op = "not";
            node->children.push_back(parse_not());
            return node;
        }
        return parse_compare();
    }

    std::shared_ptr<Expr> parse_compare() {
        auto left = parse_concat();
        while (match_kw("is")) {
            bool neg = match_kw("not");
            if (peek().kind != TokKind::Ident) throw JinjaError("Expected test name after 'is'");
            std::string tname = advance().text;
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Test;
            node->name = std::move(tname);
            node->negated = neg;
            node->children.push_back(std::move(left));
            if (match(TokKind::LParen)) {
                parse_call_args(node->children, node->kwargs);
                expect(TokKind::RParen, "Expected ')' after test arguments");
            }
            left = std::move(node);
        }
        auto next_cmp_op = [&]() -> std::string {
            if (match(TokKind::Eq)) return "==";
            if (match(TokKind::Ne)) return "!=";
            if (match(TokKind::Lt)) return "<";
            if (match(TokKind::Le)) return "<=";
            if (match(TokKind::Gt)) return ">";
            if (match(TokKind::Ge)) return ">=";
            if (match_kw("in")) return "in";
            if (check_kw("not") && check_kw("in", 1)) {
                advance();
                advance();
                return "not in";
            }
            return "";
        };
        std::string first_op = next_cmp_op();
        if (first_op.empty()) return left;
        auto second = parse_concat();
        std::string next_op = next_cmp_op();
        if (next_op.empty()) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = std::move(first_op);
            node->children = {std::move(left), std::move(second)};
            return node;
        }
        auto chain = std::make_shared<Expr>();
        chain->kind = Expr::Kind::ChainedCompare;
        chain->children.push_back(std::move(left));
        chain->ops.push_back(std::move(first_op));
        chain->children.push_back(std::move(second));
        while (!next_op.empty()) {
            chain->ops.push_back(std::move(next_op));
            chain->children.push_back(parse_concat());
            next_op = next_cmp_op();
        }
        return chain;
    }

    std::shared_ptr<Expr> parse_concat() {
        auto left = parse_add();
        while (match(TokKind::Tilde)) {
            auto right = parse_add();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = "~";
            node->children = {std::move(left), std::move(right)};
            left = std::move(node);
        }
        return left;
    }

    std::shared_ptr<Expr> parse_add() {
        auto left = parse_mul();
        while (peek().kind == TokKind::Plus || peek().kind == TokKind::Minus) {
            std::string op = advance().text;
            auto right = parse_mul();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = std::move(op);
            node->children = {std::move(left), std::move(right)};
            left = std::move(node);
        }
        return left;
    }

    std::shared_ptr<Expr> parse_mul() {
        auto left = parse_filter();
        while (peek().kind == TokKind::Star || peek().kind == TokKind::Slash ||
               peek().kind == TokKind::SlashSlash || peek().kind == TokKind::Percent) {
            std::string op = advance().text;
            auto right = parse_filter();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = std::move(op);
            node->children = {std::move(left), std::move(right)};
            left = std::move(node);
        }
        return left;
    }

    std::shared_ptr<Expr> parse_filter() {
        auto left = parse_unary();
        while (match(TokKind::Pipe)) {
            if (peek().kind != TokKind::Ident) throw JinjaError("Expected filter name after '|'");
            std::string fname = advance().text;
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Filter;
            node->name = std::move(fname);
            node->children.push_back(std::move(left));
            if (match(TokKind::LParen)) {
                parse_call_args(node->children, node->kwargs);
                expect(TokKind::RParen, "Expected ')' after filter arguments");
            }
            left = std::move(node);
        }
        return left;
    }

    std::shared_ptr<Expr> parse_unary() {
        if (match(TokKind::Minus)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Unary;
            node->op = "-";
            node->children.push_back(parse_unary());
            return node;
        }
        if (match(TokKind::Plus)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Unary;
            node->op = "+";
            node->children.push_back(parse_unary());
            return node;
        }
        return parse_power();
    }

    std::shared_ptr<Expr> parse_power() {
        auto left = parse_postfix();
        if (match(TokKind::StarStar)) {
            auto right = parse_unary();
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = "**";
            node->children = {std::move(left), std::move(right)};
            return node;
        }
        return left;
    }

    std::shared_ptr<Expr> parse_postfix() {
        auto node = parse_primary();
        while (true) {
            if (match(TokKind::Dot)) {
                if (peek().kind != TokKind::Ident) throw JinjaError("Expected attribute name after '.'");
                std::string attr = advance().text;
                if (match(TokKind::LParen)) {
                    auto call = std::make_shared<Expr>();
                    call->kind = Expr::Kind::MethodCall;
                    call->name = std::move(attr);
                    call->children.push_back(std::move(node));
                    parse_call_args(call->children, call->kwargs);
                    expect(TokKind::RParen, "Expected ')' after method arguments");
                    node = std::move(call);
                } else {
                    auto get = std::make_shared<Expr>();
                    get->kind = Expr::Kind::GetAttr;
                    get->name = std::move(attr);
                    get->children.push_back(std::move(node));
                    node = std::move(get);
                }
            } else if (match(TokKind::LBracket)) {
                std::shared_ptr<Expr> start_e, stop_e, step_e;
                bool is_slice = false;
                if (peek().kind != TokKind::Colon) {
                    start_e = parse_expr();
                }
                if (match(TokKind::Colon)) {
                    is_slice = true;
                    if (peek().kind != TokKind::Colon && peek().kind != TokKind::RBracket) {
                        stop_e = parse_expr();
                    }
                    if (match(TokKind::Colon)) {
                        if (peek().kind != TokKind::RBracket) {
                            step_e = parse_expr();
                        }
                    }
                }
                expect(TokKind::RBracket, "Expected ']'");
                if (is_slice) {
                    auto sl = std::make_shared<Expr>();
                    sl->kind = Expr::Kind::Slice;
                    sl->children = {std::move(node), std::move(start_e), std::move(stop_e), std::move(step_e)};
                    node = std::move(sl);
                } else {
                    if (!start_e) throw JinjaError("Empty subscript expression");
                    auto gi = std::make_shared<Expr>();
                    gi->kind = Expr::Kind::GetItem;
                    gi->children = {std::move(node), std::move(start_e)};
                    node = std::move(gi);
                }
            } else if (match(TokKind::LParen)) {
                auto call = std::make_shared<Expr>();
                call->kind = Expr::Kind::Call;
                call->children.push_back(std::move(node));
                parse_call_args(call->children, call->kwargs);
                expect(TokKind::RParen, "Expected ')' after call arguments");
                node = std::move(call);
            } else {
                break;
            }
        }
        return node;
    }

    std::shared_ptr<Expr> parse_primary() {
        DepthGuard g(depth_, max_depth_);
        const Token& t = peek();
        if (t.kind == TokKind::Int) {
            advance();
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Literal;
            e->lit = Value::make_int(t.int_val);
            return e;
        }
        if (t.kind == TokKind::Float) {
            advance();
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Literal;
            e->lit = Value::make_float(t.float_val);
            return e;
        }
        if (t.kind == TokKind::String) {
            advance();
            auto e = std::make_shared<Expr>();
            e->kind = Expr::Kind::Literal;
            e->lit = Value::make_string(t.text);
            return e;
        }
        if (t.kind == TokKind::Ident) {
            std::string name = advance().text;
            auto e = std::make_shared<Expr>();
            if (name == "true" || name == "True") {
                e->kind = Expr::Kind::Literal;
                e->lit = Value::make_bool(true);
            } else if (name == "false" || name == "False") {
                e->kind = Expr::Kind::Literal;
                e->lit = Value::make_bool(false);
            } else if (name == "none" || name == "None") {
                e->kind = Expr::Kind::Literal;
                e->lit = Value::make_none();
            } else {
                e->kind = Expr::Kind::Var;
                e->name = std::move(name);
            }
            return e;
        }
        if (match(TokKind::LParen)) {
            if (match(TokKind::RParen)) {
                auto e = std::make_shared<Expr>();
                e->kind = Expr::Kind::List;
                return e;
            }
            auto first = parse_expr();
            if (match(TokKind::Comma)) {
                auto tup = std::make_shared<Expr>();
                tup->kind = Expr::Kind::List;
                tup->children.push_back(std::move(first));
                if (peek().kind != TokKind::RParen) {
                    while (true) {
                        tup->children.push_back(parse_expr());
                        if (!match(TokKind::Comma)) break;
                        if (peek().kind == TokKind::RParen) break;
                    }
                }
                expect(TokKind::RParen, "Expected ')' after tuple");
                return tup;
            }
            expect(TokKind::RParen, "Expected ')'");
            return first;
        }
        if (match(TokKind::LBracket)) {
            auto list = std::make_shared<Expr>();
            list->kind = Expr::Kind::List;
            if (peek().kind != TokKind::RBracket) {
                while (true) {
                    list->children.push_back(parse_expr());
                    if (!match(TokKind::Comma)) break;
                    if (peek().kind == TokKind::RBracket) break;
                }
            }
            expect(TokKind::RBracket, "Expected ']'");
            return list;
        }
        if (match(TokKind::LBrace)) {
            auto dict = std::make_shared<Expr>();
            dict->kind = Expr::Kind::Dict;
            if (peek().kind != TokKind::RBrace) {
                while (true) {
                    auto k = parse_expr();
                    expect(TokKind::Colon, "Expected ':' in dict literal");
                    auto v = parse_expr();
                    dict->kv_pairs.emplace_back(std::move(k), std::move(v));
                    if (!match(TokKind::Comma)) break;
                    if (peek().kind == TokKind::RBrace) break;
                }
            }
            expect(TokKind::RBrace, "Expected '}'");
            return dict;
        }
        throw JinjaError("Unexpected token in expression: '" + t.text + "'");
    }
};

struct RawBlock {
    enum class Kind { Text, Expr, Stmt, Comment };
    Kind kind = Kind::Text;
    std::string content;
    bool trim_left = false;
    bool trim_right = false;
};

inline std::vector<RawBlock> tokenize_template(const std::string& src) {
    std::vector<RawBlock> raw;
    size_t i = 0;
    const size_t n = src.size();
    while (i < n) {
        size_t open = src.find('{', i);
        while (open != std::string::npos && open + 1 < n &&
               src[open + 1] != '{' && src[open + 1] != '%' && src[open + 1] != '#') {
            open = src.find('{', open + 1);
        }
        if (open == std::string::npos || open + 1 >= n) {
            if (i < n) raw.push_back({RawBlock::Kind::Text, src.substr(i), false, false});
            break;
        }
        if (open > i) {
            raw.push_back({RawBlock::Kind::Text, src.substr(i, open - i), false, false});
        }
        char tag = src[open + 1];
        std::string close_delim = (tag == '{') ? "}}" : ((tag == '%') ? "%}" : "#}");
        size_t body_start = open + 2;
        bool trim_l = false;
        if (body_start < n && src[body_start] == '-') {
            trim_l = true;
            ++body_start;
        }
        size_t close = std::string::npos;
        if (tag == '#') {
            close = src.find(close_delim, body_start);
        } else {
            bool in_str = false;
            char qch = 0;
            bool esc = false;
            int brace_depth = 0;
            for (size_t j = body_start; j + 1 < n; ++j) {
                char c = src[j];
                if (in_str) {
                    if (esc) esc = false;
                    else if (c == '\\') esc = true;
                    else if (c == qch) in_str = false;
                } else {
                    if (c == '\'' || c == '"') {
                        in_str = true;
                        qch = c;
                    } else if (tag == '{' && c == '{') {
                        ++brace_depth;
                    } else if (tag == '{' && c == '}' && brace_depth > 0) {
                        --brace_depth;
                    } else if (c == close_delim[0] && src[j + 1] == close_delim[1]) {
                        close = j;
                        break;
                    }
                }
            }
        }
        if (close == std::string::npos) {
            throw JinjaError("Unterminated template tag");
        }
        size_t body_end = close;
        bool trim_r = false;
        if (body_end > body_start && src[body_end - 1] == '-') {
            trim_r = true;
            --body_end;
        }
        RawBlock b;
        b.kind = (tag == '{') ? RawBlock::Kind::Expr
                              : ((tag == '%') ? RawBlock::Kind::Stmt : RawBlock::Kind::Comment);
        b.content = src.substr(body_start, body_end - body_start);
        b.trim_left = trim_l;
        b.trim_right = trim_r;
        raw.push_back(std::move(b));
        i = close + 2;
    }

    auto strip_trailing_ws = [](std::string& s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    };
    auto strip_leading_ws = [](std::string& s) {
        size_t k = 0;
        while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
        s.erase(0, k);
    };
    auto lstrip_block_indent = [](std::string& s, bool is_first_block) {
        size_t nl = s.rfind('\n');
        size_t start = (nl == std::string::npos) ? (is_first_block ? 0 : std::string::npos) : nl + 1;
        if (start == std::string::npos) return;
        for (size_t k = start; k < s.size(); ++k) {
            if (s[k] != ' ' && s[k] != '\t') return;
        }
        s.erase(start);
    };
    auto trim_single_newline = [](std::string& s) {
        if (!s.empty() && s[0] == '\r' && s.size() > 1 && s[1] == '\n') s.erase(0, 2);
        else if (!s.empty() && s[0] == '\n') s.erase(0, 1);
    };

    for (size_t idx = 0; idx < raw.size(); ++idx) {
        const auto& b = raw[idx];
        if (b.kind == RawBlock::Kind::Text) continue;
        if (idx > 0 && raw[idx - 1].kind == RawBlock::Kind::Text) {
            if (b.trim_left) {
                strip_trailing_ws(raw[idx - 1].content);
            } else if (b.kind == RawBlock::Kind::Stmt || b.kind == RawBlock::Kind::Comment) {
                lstrip_block_indent(raw[idx - 1].content, idx == 1);
            }
        }
    }
    for (size_t idx = 0; idx < raw.size(); ++idx) {
        const auto& b = raw[idx];
        if (b.kind == RawBlock::Kind::Text) continue;
        if (idx + 1 < raw.size() && raw[idx + 1].kind == RawBlock::Kind::Text) {
            if (b.trim_right) {
                strip_leading_ws(raw[idx + 1].content);
            } else if (b.kind == RawBlock::Kind::Stmt || b.kind == RawBlock::Kind::Comment) {
                trim_single_newline(raw[idx + 1].content);
            }
        }
    }

    std::vector<RawBlock> cleaned;
    cleaned.reserve(raw.size());
    for (auto& b : raw) {
        if (b.kind == RawBlock::Kind::Comment) continue;
        if (b.kind == RawBlock::Kind::Text && b.content.empty()) continue;
        cleaned.push_back(std::move(b));
    }
    return cleaned;
}

class TemplateParser {
    const std::vector<RawBlock>& blocks_;
    size_t pos_ = 0;
    size_t depth_ = 0;
    size_t max_depth_ = 64;

    struct DepthGuard {
        size_t& d;
        DepthGuard(size_t& ref, size_t limit) : d(ref) {
            if (++d > limit) throw JinjaError("Maximum block nesting depth exceeded");
        }
        ~DepthGuard() { --d; }
    };

    static std::string first_word(const std::string& s) {
        size_t i = 0;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        size_t start = i;
        while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_')) ++i;
        return s.substr(start, i - start);
    }

    static std::string after_first_word(const std::string& s) {
        size_t i = 0;
        while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
        while (i < s.size() && (std::isalnum(static_cast<unsigned char>(s[i])) || s[i] == '_')) ++i;
        return s.substr(i);
    }

    std::shared_ptr<Expr> parse_full_expr(const std::string& s) const {
        auto toks = lex_expr(s);
        ExprParser ep(toks, max_depth_);
        auto e = ep.parse_expr();
        if (!ep.at_end()) throw JinjaError("Unexpected trailing tokens in expression");
        return e;
    }

    std::vector<std::shared_ptr<Stmt>> parse_until(const std::vector<std::string>& stop_tags, std::string& hit_tag) {
        DepthGuard g(depth_, max_depth_);
        std::vector<std::shared_ptr<Stmt>> out;
        hit_tag.clear();
        while (pos_ < blocks_.size()) {
            const RawBlock& blk = blocks_[pos_];
            if (blk.kind == RawBlock::Kind::Text) {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::Kind::Text;
                st->text = blk.content;
                out.push_back(std::move(st));
                ++pos_;
                continue;
            }
            if (blk.kind == RawBlock::Kind::Expr) {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::Kind::Print;
                st->expr = parse_full_expr(blk.content);
                out.push_back(std::move(st));
                ++pos_;
                continue;
            }
            std::string kw = first_word(blk.content);
            for (const auto& stop : stop_tags) {
                if (kw == stop) {
                    hit_tag = kw;
                    return out;
                }
            }
            std::string rest = after_first_word(blk.content);
            ++pos_;
            if (kw == "if") {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::Kind::If;
                auto cond = parse_full_expr(rest);
                std::string tag;
                auto body = parse_until({"elif", "else", "endif"}, tag);
                st->branches.emplace_back(std::move(cond), std::move(body));
                while (tag == "elif") {
                    std::string elif_rest = after_first_word(blocks_[pos_].content);
                    ++pos_;
                    auto econd = parse_full_expr(elif_rest);
                    auto ebody = parse_until({"elif", "else", "endif"}, tag);
                    st->branches.emplace_back(std::move(econd), std::move(ebody));
                }
                if (tag == "else") {
                    ++pos_;
                    st->else_body = parse_until({"endif"}, tag);
                }
                if (tag != "endif") throw JinjaError("Unclosed {% if %} block");
                ++pos_;
                out.push_back(std::move(st));
            } else if (kw == "for") {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::Kind::For;
                auto toks = lex_expr(rest);
                size_t ti = 0;
                while (ti < toks.size() && toks[ti].kind == TokKind::Ident) {
                    st->loop_vars.push_back(toks[ti].text);
                    ++ti;
                    if (ti < toks.size() && toks[ti].kind == TokKind::Comma) {
                        ++ti;
                    } else {
                        break;
                    }
                }
                if (st->loop_vars.empty() || ti >= toks.size() ||
                    toks[ti].kind != TokKind::Ident || toks[ti].text != "in") {
                    throw JinjaError("Malformed {% for %} header");
                }
                ++ti;
                std::vector<Token> iter_toks(toks.begin() + static_cast<std::ptrdiff_t>(ti), toks.end());
                ExprParser ep(iter_toks, max_depth_);
                st->expr = ep.parse_or();
                if (!ep.at_end()) {
                    size_t rem_pos = ep.pos();
                    if (iter_toks[rem_pos].kind == TokKind::Ident && iter_toks[rem_pos].text == "if") {
                        std::vector<Token> cond_toks(iter_toks.begin() + static_cast<std::ptrdiff_t>(rem_pos + 1),
                                                     iter_toks.end());
                        ExprParser cep(cond_toks, max_depth_);
                        st->filter_expr = cep.parse_expr();
                        if (!cep.at_end()) throw JinjaError("Unexpected trailing tokens in {% for ... if ... %}");
                    } else {
                        throw JinjaError("Unexpected trailing tokens in {% for %} header");
                    }
                }
                std::string tag;
                st->body = parse_until({"else", "endfor"}, tag);
                if (tag == "else") {
                    ++pos_;
                    st->else_body = parse_until({"endfor"}, tag);
                }
                if (tag != "endfor") throw JinjaError("Unclosed {% for %} block");
                ++pos_;
                out.push_back(std::move(st));
            } else if (kw == "set") {
                auto toks = lex_expr(rest);
                if (toks.size() >= 3 && toks[0].kind == TokKind::Ident && toks[1].kind == TokKind::Assign) {
                    auto st = std::make_shared<Stmt>();
                    st->kind = Stmt::Kind::Set;
                    st->target_var = toks[0].text;
                    std::vector<Token> rhs(toks.begin() + 2, toks.end());
                    ExprParser ep(rhs, max_depth_);
                    st->expr = ep.parse_expr();
                    if (!ep.at_end()) throw JinjaError("Unexpected tokens in {% set %}");
                    out.push_back(std::move(st));
                } else if (toks.size() >= 5 && toks[0].kind == TokKind::Ident &&
                           toks[1].kind == TokKind::Dot && toks[2].kind == TokKind::Ident &&
                           toks[3].kind == TokKind::Assign) {
                    auto st = std::make_shared<Stmt>();
                    st->kind = Stmt::Kind::SetAttr;
                    st->target_var = toks[0].text;
                    st->target_attr = toks[2].text;
                    std::vector<Token> rhs(toks.begin() + 4, toks.end());
                    ExprParser ep(rhs, max_depth_);
                    st->expr = ep.parse_expr();
                    if (!ep.at_end()) throw JinjaError("Unexpected tokens in {% set ns.attr %}");
                    out.push_back(std::move(st));
                } else if (toks.size() == 2 && toks[0].kind == TokKind::Ident && toks[1].kind == TokKind::Eof) {
                    auto st = std::make_shared<Stmt>();
                    st->kind = Stmt::Kind::BlockSet;
                    st->target_var = toks[0].text;
                    std::string tag;
                    st->body = parse_until({"endset"}, tag);
                    if (tag != "endset") throw JinjaError("Unclosed {% set %} block");
                    ++pos_;
                    out.push_back(std::move(st));
                } else {
                    throw JinjaError("Malformed {% set %} statement");
                }
            } else if (kw == "macro") {
                auto toks = lex_expr(rest);
                if (toks.size() < 3 || toks[0].kind != TokKind::Ident || toks[1].kind != TokKind::LParen) {
                    throw JinjaError("Malformed {% macro %} header");
                }
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::Kind::Macro;
                st->target_var = toks[0].text;
                size_t ti = 2;
                while (ti < toks.size() && toks[ti].kind != TokKind::RParen) {
                    if (toks[ti].kind != TokKind::Ident) throw JinjaError("Expected parameter name in {% macro %}");
                    std::string pname = toks[ti++].text;
                    std::shared_ptr<Expr> def_val;
                    if (ti < toks.size() && toks[ti].kind == TokKind::Assign) {
                        ++ti;
                        size_t start_ti = ti;
                        int nest = 0;
                        while (ti < toks.size() && toks[ti].kind != TokKind::Eof) {
                            if (toks[ti].kind == TokKind::LParen || toks[ti].kind == TokKind::LBracket || toks[ti].kind == TokKind::LBrace) ++nest;
                            else if (toks[ti].kind == TokKind::RParen || toks[ti].kind == TokKind::RBracket || toks[ti].kind == TokKind::RBrace) {
                                if (nest == 0) break;
                                --nest;
                            } else if (toks[ti].kind == TokKind::Comma && nest == 0) {
                                break;
                            }
                            ++ti;
                        }
                        std::vector<Token> dtoks(toks.begin() + static_cast<std::ptrdiff_t>(start_ti),
                                                 toks.begin() + static_cast<std::ptrdiff_t>(ti));
                        dtoks.push_back(Token{TokKind::Eof, "", 0, 0.0});
                        ExprParser ep(dtoks, max_depth_);
                        def_val = ep.parse_expr();
                    }
                    st->macro_params.emplace_back(std::move(pname), std::move(def_val));
                    if (ti < toks.size() && toks[ti].kind == TokKind::Comma) ++ti;
                }
                if (ti >= toks.size() || toks[ti].kind != TokKind::RParen) {
                    throw JinjaError("Expected ')' in {% macro %} header");
                }
                std::string tag;
                st->body = parse_until({"endmacro"}, tag);
                if (tag != "endmacro") throw JinjaError("Unclosed {% macro %} block");
                ++pos_;
                out.push_back(std::move(st));
            } else if (kw == "generation") {
                auto st = std::make_shared<Stmt>();
                st->kind = Stmt::Kind::Generation;
                std::string tag;
                st->body = parse_until({"endgeneration"}, tag);
                if (tag != "endgeneration") throw JinjaError("Unclosed {% generation %} block");
                ++pos_;
                out.push_back(std::move(st));
            } else {
                throw JinjaError("Unexpected or unknown statement tag: '" + kw + "'");
            }
        }
        return out;
    }

public:
    TemplateParser(const std::vector<RawBlock>& blocks, size_t max_depth = 64)
        : blocks_(blocks), max_depth_(max_depth) {}

    std::vector<std::shared_ptr<Stmt>> parse() {
        std::string hit;
        auto stmts = parse_until({}, hit);
        return stmts;
    }
};

struct MacroDef {
    std::vector<std::pair<std::string, std::shared_ptr<Expr>>> params;
    std::vector<std::shared_ptr<Stmt>> body;
};

class Evaluator {
    std::vector<Context> scopes_;
    std::unordered_map<std::string, MacroDef> macros_;
    Limits limits_;
    size_t depth_ = 0;
    size_t loop_steps_ = 0;

    struct DepthGuard {
        size_t& d;
        DepthGuard(size_t& ref, size_t limit) : d(ref) {
            if (++d > limit) throw JinjaError("Maximum evaluation recursion depth exceeded");
        }
        ~DepthGuard() { --d; }
    };

    void append_out(std::string& out, const std::string& chunk) const {
        if (out.size() + chunk.size() > limits_.max_output_bytes) {
            throw JinjaError("Maximum template output size exceeded");
        }
        out += chunk;
    }

    Value lookup(const std::string& name) const {
        for (auto it = scopes_.rbegin(); it != scopes_.rend(); ++it) {
            auto f = it->find(name);
            if (f != it->end()) return f->second;
        }
        return Value::make_undefined();
    }

    void set_var(const std::string& name, Value val) {
        scopes_.back()[name] = std::move(val);
    }

    static std::string strip_str(const std::string& s, const std::string* chars, bool left, bool right) {
        auto is_match = [&](char c) {
            if (!chars) return std::isspace(static_cast<unsigned char>(c)) != 0;
            return chars->find(c) != std::string::npos;
        };
        size_t b = 0;
        size_t e = s.size();
        if (left) while (b < e && is_match(s[b])) ++b;
        if (right) while (e > b && is_match(s[e - 1])) --e;
        return s.substr(b, e - b);
    }

    static std::string replace_str(const std::string& s, const std::string& old_s, const std::string& new_s, int64_t count) {
        if (old_s.empty()) return s;
        std::string out;
        size_t pos = 0;
        int64_t replaced = 0;
        while (pos < s.size()) {
            if (count >= 0 && replaced >= count) {
                out.append(s, pos, std::string::npos);
                return out;
            }
            size_t hit = s.find(old_s, pos);
            if (hit == std::string::npos) {
                out.append(s, pos, std::string::npos);
                return out;
            }
            out.append(s, pos, hit - pos);
            out += new_s;
            pos = hit + old_s.size();
            ++replaced;
        }
        return out;
    }

    static std::vector<std::string> split_utf8_codepoints(const std::string& s) {
        std::vector<std::string> cps;
        size_t i = 0;
        const size_t n = s.size();
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            size_t len = 1;
            if ((c & 0xE0u) == 0xC0u) len = 2;
            else if ((c & 0xF0u) == 0xE0u) len = 3;
            else if ((c & 0xF8u) == 0xF0u) len = 4;
            if (i + len > n) len = 1;
            cps.push_back(s.substr(i, len));
            i += len;
        }
        return cps;
    }

    static Value apply_slice(const Value& obj, const Value& start_v, const Value& stop_v, const Value& step_v) {
        int64_t step = step_v.is_none() || step_v.is_undefined() ? 1 : step_v.i;
        if (step == 0) throw JinjaError("Slice step cannot be zero");
        std::vector<std::string> cps;
        int64_t len = 0;
        if (obj.is_list()) {
            len = static_cast<int64_t>(obj.list->size());
        } else if (obj.is_string()) {
            cps = split_utf8_codepoints(obj.s);
            len = static_cast<int64_t>(cps.size());
        } else {
            throw JinjaError("Object is not sliceable");
        }

        int64_t start = 0;
        int64_t stop = 0;
        if (step > 0) {
            start = (start_v.is_none() || start_v.is_undefined()) ? 0 : start_v.i;
            stop = (stop_v.is_none() || stop_v.is_undefined()) ? len : stop_v.i;
            if (start < 0) start += len;
            if (stop < 0) stop += len;
            start = std::clamp<int64_t>(start, 0, len);
            stop = std::clamp<int64_t>(stop, 0, len);
        } else {
            start = (start_v.is_none() || start_v.is_undefined()) ? (len - 1) : start_v.i;
            stop = (stop_v.is_none() || stop_v.is_undefined()) ? -1 : stop_v.i;
            if (start < 0) start += len;
            if (!stop_v.is_none() && !stop_v.is_undefined() && stop < 0) stop += len;
            start = std::clamp<int64_t>(start, -1, len - 1);
            stop = std::clamp<int64_t>(stop, -1, len - 1);
        }

        if (obj.is_string()) {
            std::string res;
            for (int64_t idx = start; (step > 0 ? idx < stop : idx > stop); idx += step) {
                res += cps[static_cast<size_t>(idx)];
            }
            return Value::make_string(std::move(res));
        }
        std::vector<Value> res;
        for (int64_t idx = start; (step > 0 ? idx < stop : idx > stop); idx += step) {
            res.push_back((*obj.list)[static_cast<size_t>(idx)]);
        }
        return Value::make_list(std::move(res));
    }

    static Value get_attr(const Value& obj, const std::string& attr) {
        if (obj.is_mapping()) {
            const Value* v = obj.dict->find(attr);
            return v ? *v : Value::make_undefined();
        }
        return Value::make_undefined();
    }

    Value eval_test(const std::string& name, const Value& val, const std::vector<Value>& args) {
        if (name == "defined") return Value::make_bool(!val.is_undefined());
        if (name == "undefined") return Value::make_bool(val.is_undefined());
        if (name == "none" || name == "null") return Value::make_bool(val.is_none());
        if (name == "true") return Value::make_bool(val.is_bool() && val.b);
        if (name == "false") return Value::make_bool(val.is_bool() && !val.b);
        if (name == "boolean") return Value::make_bool(val.is_bool());
        if (name == "string") return Value::make_bool(val.is_string());
        if (name == "integer") return Value::make_bool(val.is_int());
        if (name == "float") return Value::make_bool(val.is_float());
        if (name == "number") return Value::make_bool(val.is_number());
        if (name == "mapping") return Value::make_bool(val.is_mapping());
        if (name == "sequence") return Value::make_bool(val.is_sequence());
        if (name == "iterable") return Value::make_bool(val.is_iterable());
        if (name == "even") return Value::make_bool(val.is_int() && (val.i % 2 == 0));
        if (name == "odd") return Value::make_bool(val.is_int() && (val.i % 2 != 0));
        if (name == "divisibleby") {
            if (args.empty() || !args[0].is_int() || args[0].i == 0) return Value::make_bool(false);
            return Value::make_bool(val.is_int() && (val.i % args[0].i == 0));
        }
        if (name == "eq" || name == "equalto") return Value::make_bool(!args.empty() && val.equals(args[0]));
        if (name == "ne") return Value::make_bool(!args.empty() && !val.equals(args[0]));
        if (name == "lt") return Value::make_bool(!args.empty() && val.compare(args[0]) < 0);
        if (name == "le") return Value::make_bool(!args.empty() && val.compare(args[0]) <= 0);
        if (name == "gt") return Value::make_bool(!args.empty() && val.compare(args[0]) > 0);
        if (name == "ge") return Value::make_bool(!args.empty() && val.compare(args[0]) >= 0);
        if (name == "in") return Value::make_bool(!args.empty() && eval_in(val, args[0]));
        throw JinjaError("Unknown test: '" + name + "'");
    }

    static bool eval_in(const Value& lhs, const Value& rhs) {
        if (rhs.is_string() && lhs.is_string()) {
            return rhs.s.find(lhs.s) != std::string::npos;
        }
        if (rhs.is_list()) {
            for (const auto& item : *rhs.list) {
                if (lhs.equals(item)) return true;
            }
            return false;
        }
        if (rhs.is_mapping() && lhs.is_string()) {
            return rhs.dict->find(lhs.s) != nullptr;
        }
        return false;
    }

    Value eval_filter(const std::string& name, const Value& val,
                      const std::vector<Value>& args,
                      const std::unordered_map<std::string, Value>& kwargs) {
        if (name == "safe") return val;
        if (name == "tojson") {
            int indent = -1;
            bool sort_keys = false;
            auto it_i = kwargs.find("indent");
            if (it_i != kwargs.end() && it_i->second.is_int()) indent = static_cast<int>(it_i->second.i);
            else if (!args.empty() && args[0].is_int()) indent = static_cast<int>(args[0].i);
            auto it_s = kwargs.find("sort_keys");
            if (it_s != kwargs.end()) sort_keys = it_s->second.is_truthy();
            return Value::make_string(val.to_json(indent, sort_keys, 0));
        }
        if (name == "trim" || name == "strip") {
            std::string chars;
            const std::string* cp = nullptr;
            if (!args.empty() && args[0].is_string()) {
                chars = args[0].s;
                cp = &chars;
            }
            return Value::make_string(strip_str(val.to_string(), cp, true, true));
        }
        if (name == "lower") {
            std::string s = val.to_string();
            for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return Value::make_string(std::move(s));
        }
        if (name == "upper") {
            std::string s = val.to_string();
            for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            return Value::make_string(std::move(s));
        }
        if (name == "capitalize") {
            std::string s = val.to_string();
            for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (!s.empty()) s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
            return Value::make_string(std::move(s));
        }
        if (name == "title") {
            std::string s = val.to_string();
            bool cap = true;
            for (char& c : s) {
                unsigned char uc = static_cast<unsigned char>(c);
                if (std::isalpha(uc)) {
                    c = static_cast<char>(cap ? std::toupper(uc) : std::tolower(uc));
                    cap = false;
                } else {
                    cap = true;
                }
            }
            return Value::make_string(std::move(s));
        }
        if (name == "length" || name == "count") {
            if (val.is_string()) return Value::make_int(static_cast<int64_t>(split_utf8_codepoints(val.s).size()));
            if (val.is_list()) return Value::make_int(static_cast<int64_t>(val.list->size()));
            if (val.is_mapping()) return Value::make_int(static_cast<int64_t>(val.dict->entries.size()));
            return Value::make_int(0);
        }
        if (name == "first") {
            if (val.is_list() && !val.list->empty()) return val.list->front();
            if (val.is_string() && !val.s.empty()) return Value::make_string(split_utf8_codepoints(val.s).front());
            return Value::make_undefined();
        }
        if (name == "last") {
            if (val.is_list() && !val.list->empty()) return val.list->back();
            if (val.is_string() && !val.s.empty()) return Value::make_string(split_utf8_codepoints(val.s).back());
            return Value::make_undefined();
        }
        if (name == "join") {
            std::string sep = (!args.empty()) ? args[0].to_string() : "";
            auto it_d = kwargs.find("d");
            if (it_d != kwargs.end()) sep = it_d->second.to_string();
            std::string out;
            if (val.is_list()) {
                for (size_t idx = 0; idx < val.list->size(); ++idx) {
                    if (idx > 0) out += sep;
                    out += (*val.list)[idx].to_string();
                }
            } else if (val.is_mapping()) {
                for (size_t idx = 0; idx < val.dict->entries.size(); ++idx) {
                    if (idx > 0) out += sep;
                    out += val.dict->entries[idx].first;
                }
            }
            return Value::make_string(std::move(out));
        }
        if (name == "default" || name == "d") {
            Value def = !args.empty() ? args[0] : Value::make_string("");
            bool boolean_mode = false;
            if (args.size() >= 2) boolean_mode = args[1].is_truthy();
            auto it_b = kwargs.find("boolean");
            if (it_b != kwargs.end()) boolean_mode = it_b->second.is_truthy();
            if (boolean_mode) return val.is_truthy() ? val : def;
            return val.is_undefined() ? def : val;
        }
        if (name == "replace") {
            if (args.size() < 2) throw JinjaError("replace filter requires 2 arguments");
            int64_t cnt = (args.size() >= 3 && args[2].is_int()) ? args[2].i : -1;
            return Value::make_string(replace_str(val.to_string(), args[0].to_string(), args[1].to_string(), cnt));
        }
        if (name == "string") return Value::make_string(val.to_string());
        if (name == "int") {
            int64_t def = (!args.empty() && args[0].is_int()) ? args[0].i : 0;
            if (val.is_int()) return val;
            if (val.is_float()) return Value::make_int(static_cast<int64_t>(val.f));
            if (val.is_bool()) return Value::make_int(val.b ? 1 : 0);
            if (val.is_string()) {
                char* endp = nullptr;
                long long v = std::strtoll(val.s.c_str(), &endp, 10);
                if (endp && endp != val.s.c_str()) return Value::make_int(static_cast<int64_t>(v));
            }
            return Value::make_int(def);
        }
        if (name == "float") {
            double def = (!args.empty() && args[0].is_number()) ? args[0].as_double() : 0.0;
            if (val.is_number() || val.is_bool()) return Value::make_float(val.as_double());
            if (val.is_string()) {
                char* endp = nullptr;
                double v = std::strtod(val.s.c_str(), &endp);
                if (endp && endp != val.s.c_str()) return Value::make_float(v);
            }
            return Value::make_float(def);
        }
        if (name == "bool") return Value::make_bool(val.is_truthy());
        if (name == "list") {
            if (val.is_list()) return Value::make_list(*val.list);
            if (val.is_string()) {
                auto cps = split_utf8_codepoints(val.s);
                std::vector<Value> items;
                items.reserve(cps.size());
                for (auto& cp : cps) items.push_back(Value::make_string(std::move(cp)));
                return Value::make_list(std::move(items));
            }
            if (val.is_mapping()) {
                std::vector<Value> items;
                items.reserve(val.dict->entries.size());
                for (const auto& kv : val.dict->entries) items.push_back(Value::make_string(kv.first));
                return Value::make_list(std::move(items));
            }
            return Value::make_list();
        }
        if (name == "items") {
            std::vector<Value> items;
            if (val.is_mapping()) {
                items.reserve(val.dict->entries.size());
                for (const auto& kv : val.dict->entries) {
                    items.push_back(Value::make_list({Value::make_string(kv.first), kv.second}));
                }
            }
            return Value::make_list(std::move(items));
        }
        if (name == "keys") {
            std::vector<Value> items;
            if (val.is_mapping()) {
                items.reserve(val.dict->entries.size());
                for (const auto& kv : val.dict->entries) items.push_back(Value::make_string(kv.first));
            }
            return Value::make_list(std::move(items));
        }
        if (name == "values") {
            std::vector<Value> items;
            if (val.is_mapping()) {
                items.reserve(val.dict->entries.size());
                for (const auto& kv : val.dict->entries) items.push_back(kv.second);
            }
            return Value::make_list(std::move(items));
        }
        if (name == "reverse") {
            if (val.is_list()) {
                std::vector<Value> items = *val.list;
                std::reverse(items.begin(), items.end());
                return Value::make_list(std::move(items));
            }
            if (val.is_string()) {
                auto cps = split_utf8_codepoints(val.s);
                std::string s;
                s.reserve(val.s.size());
                for (auto it = cps.rbegin(); it != cps.rend(); ++it) s += *it;
                return Value::make_string(std::move(s));
            }
            return val;
        }
        if (name == "sort") {
            if (!val.is_list()) return val;
            std::vector<Value> items = *val.list;
            bool reverse = false;
            auto it_r = kwargs.find("reverse");
            if (it_r != kwargs.end()) reverse = it_r->second.is_truthy();
            std::string attr;
            auto it_a = kwargs.find("attribute");
            if (it_a != kwargs.end() && it_a->second.is_string()) attr = it_a->second.s;
            std::stable_sort(items.begin(), items.end(), [&](const Value& a, const Value& b) {
                Value ka = attr.empty() ? a : get_attr(a, attr);
                Value kb = attr.empty() ? b : get_attr(b, attr);
                int cmp = ka.compare(kb);
                return reverse ? (cmp > 0) : (cmp < 0);
            });
            return Value::make_list(std::move(items));
        }
        if (name == "map") {
            if (!val.is_list()) return Value::make_list();
            auto it_a = kwargs.find("attribute");
            if (it_a != kwargs.end() && it_a->second.is_string()) {
                std::vector<Value> items;
                items.reserve(val.list->size());
                for (const auto& el : *val.list) items.push_back(get_attr(el, it_a->second.s));
                return Value::make_list(std::move(items));
            }
            if (!args.empty() && args[0].is_string()) {
                std::vector<Value> items;
                items.reserve(val.list->size());
                for (const auto& el : *val.list) items.push_back(eval_filter(args[0].s, el, {}, {}));
                return Value::make_list(std::move(items));
            }
            return Value::make_list(*val.list);
        }
        if (name == "selectattr" || name == "rejectattr") {
            if (!val.is_list() || args.empty() || !args[0].is_string()) return Value::make_list();
            const std::string& attr = args[0].s;
            bool reject = (name == "rejectattr");
            std::vector<Value> items;
            for (const auto& el : *val.list) {
                Value av = get_attr(el, attr);
                bool ok = false;
                if (args.size() >= 2 && args[1].is_string()) {
                    std::vector<Value> targs(args.begin() + 2, args.end());
                    ok = eval_test(args[1].s, av, targs).is_truthy();
                } else {
                    ok = av.is_truthy();
                }
                if (reject ? !ok : ok) items.push_back(el);
            }
            return Value::make_list(std::move(items));
        }
        if (name == "abs") {
            if (val.is_int()) return Value::make_int(std::llabs(val.i));
            if (val.is_float()) return Value::make_float(std::fabs(val.f));
            return Value::make_int(0);
        }
        if (name == "round") {
            int prec = (!args.empty() && args[0].is_int()) ? static_cast<int>(args[0].i) : 0;
            double scale = std::pow(10.0, prec);
            return Value::make_float(std::round(val.as_double() * scale) / scale);
        }
        throw JinjaError("Unknown filter: '" + name + "'");
    }

    Value eval_method(const Value& obj, const std::string& name,
                      const std::vector<Value>& args) {
        if (obj.is_string()) {
            if (name == "strip" || name == "lstrip" || name == "rstrip") {
                std::string chars;
                const std::string* cp = nullptr;
                if (!args.empty() && args[0].is_string()) {
                    chars = args[0].s;
                    cp = &chars;
                }
                return Value::make_string(strip_str(obj.s, cp, name != "rstrip", name != "lstrip"));
            }
            if (name == "startswith" || name == "endswith") {
                if (args.empty()) return Value::make_bool(false);
                auto check_one = [&](const std::string& sub) {
                    if (sub.size() > obj.s.size()) return false;
                    if (name == "startswith") return obj.s.compare(0, sub.size(), sub) == 0;
                    return obj.s.compare(obj.s.size() - sub.size(), sub.size(), sub) == 0;
                };
                if (args[0].is_string()) return Value::make_bool(check_one(args[0].s));
                if (args[0].is_list()) {
                    for (const auto& el : *args[0].list) {
                        if (el.is_string() && check_one(el.s)) return Value::make_bool(true);
                    }
                    return Value::make_bool(false);
                }
                return Value::make_bool(false);
            }
            if (name == "split") {
                std::vector<Value> parts;
                int64_t maxsplit = (args.size() >= 2 && args[1].is_int()) ? args[1].i : -1;
                if (args.empty() || args[0].is_none()) {
                    size_t i = 0;
                    const size_t n = obj.s.size();
                    int64_t splits = 0;
                    while (i < n) {
                        while (i < n && std::isspace(static_cast<unsigned char>(obj.s[i]))) ++i;
                        if (i >= n) break;
                        if (maxsplit >= 0 && splits >= maxsplit) {
                            parts.push_back(Value::make_string(obj.s.substr(i)));
                            break;
                        }
                        size_t start = i;
                        while (i < n && !std::isspace(static_cast<unsigned char>(obj.s[i]))) ++i;
                        parts.push_back(Value::make_string(obj.s.substr(start, i - start)));
                        ++splits;
                    }
                } else {
                    const std::string& sep = args[0].s;
                    if (sep.empty()) throw JinjaError("Empty separator in split()");
                    size_t pos = 0;
                    int64_t splits = 0;
                    while (true) {
                        if (maxsplit >= 0 && splits >= maxsplit) {
                            parts.push_back(Value::make_string(obj.s.substr(pos)));
                            break;
                        }
                        size_t hit = obj.s.find(sep, pos);
                        if (hit == std::string::npos) {
                            parts.push_back(Value::make_string(obj.s.substr(pos)));
                            break;
                        }
                        parts.push_back(Value::make_string(obj.s.substr(pos, hit - pos)));
                        pos = hit + sep.size();
                        ++splits;
                    }
                }
                return Value::make_list(std::move(parts));
            }
            if (name == "rsplit") {
                if (args.empty() || !args[0].is_string() || args[0].s.empty()) {
                    throw JinjaError("rsplit requires a non-empty string separator");
                }
                const std::string& sep = args[0].s;
                int64_t maxsplit = (args.size() >= 2 && args[1].is_int()) ? args[1].i : -1;
                std::vector<Value> parts;
                size_t end = obj.s.size();
                int64_t splits = 0;
                while (true) {
                    if (maxsplit >= 0 && splits >= maxsplit) {
                        parts.push_back(Value::make_string(obj.s.substr(0, end)));
                        break;
                    }
                    size_t hit = (end >= sep.size()) ? obj.s.rfind(sep, end - sep.size()) : std::string::npos;
                    if (hit == std::string::npos) {
                        parts.push_back(Value::make_string(obj.s.substr(0, end)));
                        break;
                    }
                    parts.push_back(Value::make_string(obj.s.substr(hit + sep.size(), end - (hit + sep.size()))));
                    end = hit;
                    ++splits;
                }
                std::reverse(parts.begin(), parts.end());
                return Value::make_list(std::move(parts));
            }
            if (name == "replace") {
                if (args.size() < 2) throw JinjaError("str.replace requires 2 arguments");
                int64_t cnt = (args.size() >= 3 && args[2].is_int()) ? args[2].i : -1;
                return Value::make_string(replace_str(obj.s, args[0].to_string(), args[1].to_string(), cnt));
            }
            if (name == "lower") return eval_filter("lower", obj, {}, {});
            if (name == "upper") return eval_filter("upper", obj, {}, {});
            if (name == "title") return eval_filter("title", obj, {}, {});
            if (name == "find") {
                if (args.empty() || !args[0].is_string()) return Value::make_int(-1);
                size_t hit = obj.s.find(args[0].s);
                return Value::make_int(hit == std::string::npos ? -1 : static_cast<int64_t>(hit));
            }
            if (name == "join") {
                if (args.empty()) return Value::make_string("");
                return eval_filter("join", args[0], {obj}, {});
            }
        }
        if (obj.is_mapping()) {
            if (name == "get") {
                if (args.empty()) return Value::make_none();
                const Value* v = obj.dict->find(args[0].to_string());
                if (v) return *v;
                return args.size() >= 2 ? args[1] : Value::make_none();
            }
            if (name == "items") return eval_filter("items", obj, {}, {});
            if (name == "keys") return eval_filter("keys", obj, {}, {});
            if (name == "values") return eval_filter("values", obj, {}, {});
        }
        if (obj.is_list()) {
            if (name == "append" && !args.empty()) {
                obj.list->push_back(args[0]);
                return Value::make_none();
            }
        }
        throw JinjaError("Unknown method '" + name + "'");
    }

    Value eval_builtin_or_macro(const std::string& name,
                                const std::vector<Value>& args,
                                const std::unordered_map<std::string, Value>& kwargs) {
        if (name == "namespace") {
            Value ns = Value::make_namespace();
            for (const auto& [k, v] : kwargs) ns.dict->set(k, v);
            return ns;
        }
        if (name == "dict") {
            Value d = Value::make_dict();
            for (const auto& [k, v] : kwargs) d.dict->set(k, v);
            return d;
        }
        if (name == "len") {
            if (args.empty()) return Value::make_int(0);
            return eval_filter("length", args[0], {}, {});
        }
        if (name == "range") {
            int64_t start = 0, stop = 0, step = 1;
            if (args.size() == 1) {
                stop = args[0].i;
            } else if (args.size() == 2) {
                start = args[0].i;
                stop = args[1].i;
            } else if (args.size() >= 3) {
                start = args[0].i;
                stop = args[1].i;
                step = args[2].i;
            }
            if (step == 0) throw JinjaError("range() step cannot be zero");
            std::vector<Value> items;
            for (int64_t x = start; (step > 0 ? x < stop : x > stop); x += step) {
                if (items.size() >= limits_.max_loop_steps) {
                    throw JinjaError("range() exceeds maximum loop steps");
                }
                items.push_back(Value::make_int(x));
            }
            return Value::make_list(std::move(items));
        }
        if (name == "raise_exception") {
            std::string msg = args.empty() ? "Template exception" : args[0].to_string();
            throw JinjaError(msg);
        }
        auto mit = macros_.find(name);
        if (mit != macros_.end()) {
            DepthGuard g(depth_, limits_.max_recursion_depth);
            const MacroDef& md = mit->second;
            Context frame;
            for (size_t idx = 0; idx < md.params.size(); ++idx) {
                const std::string& pname = md.params[idx].first;
                auto kw_it = kwargs.find(pname);
                if (kw_it != kwargs.end()) {
                    frame[pname] = kw_it->second;
                } else if (idx < args.size()) {
                    frame[pname] = args[idx];
                } else if (md.params[idx].second) {
                    frame[pname] = eval_expr(*md.params[idx].second);
                } else {
                    frame[pname] = Value::make_undefined();
                }
            }
            scopes_.push_back(std::move(frame));
            std::string buf;
            try {
                exec_stmts(md.body, buf);
            } catch (...) {
                scopes_.pop_back();
                throw;
            }
            scopes_.pop_back();
            return Value::make_string(std::move(buf));
        }
        throw JinjaError("Unknown callable: '" + name + "'");
    }

    Value eval_expr(const Expr& e) {
        DepthGuard g(depth_, limits_.max_recursion_depth);
        switch (e.kind) {
            case Expr::Kind::Literal: return e.lit;
            case Expr::Kind::Var: return lookup(e.name);
            case Expr::Kind::List: {
                std::vector<Value> items;
                items.reserve(e.children.size());
                for (const auto& c : e.children) items.push_back(eval_expr(*c));
                return Value::make_list(std::move(items));
            }
            case Expr::Kind::Dict: {
                Value d = Value::make_dict();
                for (const auto& [ke, ve] : e.kv_pairs) {
                    d.dict->set(eval_expr(*ke).to_string(), eval_expr(*ve));
                }
                return d;
            }
            case Expr::Kind::Unary: {
                Value v = eval_expr(*e.children[0]);
                if (e.op == "not") return Value::make_bool(!v.is_truthy());
                if (e.op == "-") {
                    if (v.is_int()) return Value::make_int(-v.i);
                    return Value::make_float(-v.as_double());
                }
                if (e.op == "+") {
                    if (v.is_int()) return Value::make_int(v.i);
                    return Value::make_float(v.as_double());
                }
                throw JinjaError("Unknown unary op: " + e.op);
            }
            case Expr::Kind::Binary: {
                if (e.op == "and") {
                    Value l = eval_expr(*e.children[0]);
                    return l.is_truthy() ? eval_expr(*e.children[1]) : l;
                }
                if (e.op == "or") {
                    Value l = eval_expr(*e.children[0]);
                    return l.is_truthy() ? l : eval_expr(*e.children[1]);
                }
                Value l = eval_expr(*e.children[0]);
                Value r = eval_expr(*e.children[1]);
                if (e.op == "~") return Value::make_string(l.to_string() + r.to_string());
                if (e.op == "+") {
                    if (l.is_string() || r.is_string()) return Value::make_string(l.to_string() + r.to_string());
                    if (l.is_list() && r.is_list()) {
                        std::vector<Value> res = *l.list;
                        res.insert(res.end(), r.list->begin(), r.list->end());
                        return Value::make_list(std::move(res));
                    }
                    if (l.is_int() && r.is_int()) return Value::make_int(l.i + r.i);
                    return Value::make_float(l.as_double() + r.as_double());
                }
                if (e.op == "-") {
                    if (l.is_int() && r.is_int()) return Value::make_int(l.i - r.i);
                    return Value::make_float(l.as_double() - r.as_double());
                }
                if (e.op == "*") {
                    if (l.is_string() && r.is_int()) {
                        std::string out;
                        int64_t times = std::max<int64_t>(0, r.i);
                        if (static_cast<size_t>(times) * l.s.size() > limits_.max_output_bytes) {
                            throw JinjaError("String repetition exceeds output limit");
                        }
                        for (int64_t k = 0; k < times; ++k) out += l.s;
                        return Value::make_string(std::move(out));
                    }
                    if (l.is_int() && r.is_int()) return Value::make_int(l.i * r.i);
                    return Value::make_float(l.as_double() * r.as_double());
                }
                if (e.op == "/") {
                    double rv = r.as_double();
                    if (rv == 0.0) throw JinjaError("Division by zero");
                    return Value::make_float(l.as_double() / rv);
                }
                if (e.op == "//") {
                    if (l.is_int() && r.is_int()) {
                        if (r.i == 0) throw JinjaError("Floor division by zero");
                        int64_t q = l.i / r.i;
                        int64_t rem = l.i % r.i;
                        if (rem != 0 && ((rem < 0) != (r.i < 0))) --q;
                        return Value::make_int(q);
                    }
                    double rv = r.as_double();
                    if (rv == 0.0) throw JinjaError("Floor division by zero");
                    return Value::make_float(std::floor(l.as_double() / rv));
                }
                if (e.op == "%") {
                    if (l.is_int() && r.is_int()) {
                        if (r.i == 0) throw JinjaError("Modulo by zero");
                        int64_t rem = l.i % r.i;
                        if (rem != 0 && ((rem < 0) != (r.i < 0))) rem += r.i;
                        return Value::make_int(rem);
                    }
                    double rv = r.as_double();
                    if (rv == 0.0) throw JinjaError("Modulo by zero");
                    return Value::make_float(std::fmod(l.as_double(), rv));
                }
                if (e.op == "**") {
                    if (l.is_int() && r.is_int() && r.i >= 0 && r.i <= 62) {
                        return Value::make_int(static_cast<int64_t>(std::llround(std::pow(static_cast<double>(l.i), static_cast<double>(r.i)))));
                    }
                    return Value::make_float(std::pow(l.as_double(), r.as_double()));
                }
                if (e.op == "==") return Value::make_bool(l.equals(r));
                if (e.op == "!=") return Value::make_bool(!l.equals(r));
                if (e.op == "<") return Value::make_bool(l.compare(r) < 0);
                if (e.op == "<=") return Value::make_bool(l.compare(r) <= 0);
                if (e.op == ">") return Value::make_bool(l.compare(r) > 0);
                if (e.op == ">=") return Value::make_bool(l.compare(r) >= 0);
                if (e.op == "in") return Value::make_bool(eval_in(l, r));
                if (e.op == "not in") return Value::make_bool(!eval_in(l, r));
                throw JinjaError("Unknown binary operator: " + e.op);
            }
            case Expr::Kind::ChainedCompare: {
                Value lhs = eval_expr(*e.children[0]);
                for (size_t idx = 0; idx < e.ops.size(); ++idx) {
                    Value rhs = eval_expr(*e.children[idx + 1]);
                    const std::string& op = e.ops[idx];
                    bool ok = false;
                    if (op == "==") ok = lhs.equals(rhs);
                    else if (op == "!=") ok = !lhs.equals(rhs);
                    else if (op == "<") ok = lhs.compare(rhs) < 0;
                    else if (op == "<=") ok = lhs.compare(rhs) <= 0;
                    else if (op == ">") ok = lhs.compare(rhs) > 0;
                    else if (op == ">=") ok = lhs.compare(rhs) >= 0;
                    else if (op == "in") ok = eval_in(lhs, rhs);
                    else if (op == "not in") ok = !eval_in(lhs, rhs);
                    if (!ok) return Value::make_bool(false);
                    lhs = std::move(rhs);
                }
                return Value::make_bool(true);
            }
            case Expr::Kind::Ternary: {
                Value cond = eval_expr(*e.children[0]);
                return cond.is_truthy() ? eval_expr(*e.children[1]) : eval_expr(*e.children[2]);
            }
            case Expr::Kind::GetAttr: {
                Value obj = eval_expr(*e.children[0]);
                return get_attr(obj, e.name);
            }
            case Expr::Kind::GetItem: {
                Value obj = eval_expr(*e.children[0]);
                Value idx = eval_expr(*e.children[1]);
                if (obj.is_mapping()) {
                    const Value* v = obj.dict->find(idx.to_string());
                    return v ? *v : Value::make_undefined();
                }
                if (obj.is_list() && idx.is_int()) {
                    int64_t n = static_cast<int64_t>(obj.list->size());
                    int64_t k = idx.i < 0 ? (idx.i + n) : idx.i;
                    if (k < 0 || k >= n) return Value::make_undefined();
                    return (*obj.list)[static_cast<size_t>(k)];
                }
                if (obj.is_string() && idx.is_int()) {
                    auto cps = split_utf8_codepoints(obj.s);
                    int64_t n = static_cast<int64_t>(cps.size());
                    int64_t k = idx.i < 0 ? (idx.i + n) : idx.i;
                    if (k < 0 || k >= n) return Value::make_undefined();
                    return Value::make_string(std::move(cps[static_cast<size_t>(k)]));
                }
                return Value::make_undefined();
            }
            case Expr::Kind::Slice: {
                Value obj = eval_expr(*e.children[0]);
                Value start_v = e.children[1] ? eval_expr(*e.children[1]) : Value::make_none();
                Value stop_v = e.children[2] ? eval_expr(*e.children[2]) : Value::make_none();
                Value step_v = e.children[3] ? eval_expr(*e.children[3]) : Value::make_none();
                return apply_slice(obj, start_v, stop_v, step_v);
            }
            case Expr::Kind::Call: {
                if (e.children[0]->kind != Expr::Kind::Var) {
                    throw JinjaError("Only named callables and macros are supported");
                }
                std::vector<Value> args;
                for (size_t idx = 1; idx < e.children.size(); ++idx) args.push_back(eval_expr(*e.children[idx]));
                std::unordered_map<std::string, Value> kwargs;
                for (const auto& [k, ve] : e.kwargs) kwargs[k] = eval_expr(*ve);
                return eval_builtin_or_macro(e.children[0]->name, args, kwargs);
            }
            case Expr::Kind::MethodCall: {
                Value obj = eval_expr(*e.children[0]);
                std::vector<Value> args;
                for (size_t idx = 1; idx < e.children.size(); ++idx) args.push_back(eval_expr(*e.children[idx]));
                return eval_method(obj, e.name, args);
            }
            case Expr::Kind::Filter: {
                Value val = eval_expr(*e.children[0]);
                std::vector<Value> args;
                for (size_t idx = 1; idx < e.children.size(); ++idx) args.push_back(eval_expr(*e.children[idx]));
                std::unordered_map<std::string, Value> kwargs;
                for (const auto& [k, ve] : e.kwargs) kwargs[k] = eval_expr(*ve);
                return eval_filter(e.name, val, args, kwargs);
            }
            case Expr::Kind::Test: {
                Value val = eval_expr(*e.children[0]);
                std::vector<Value> args;
                for (size_t idx = 1; idx < e.children.size(); ++idx) args.push_back(eval_expr(*e.children[idx]));
                Value res = eval_test(e.name, val, args);
                return e.negated ? Value::make_bool(!res.is_truthy()) : res;
            }
        }
        return Value::make_undefined();
    }

    void bind_loop_vars(const std::vector<std::string>& vars, const Value& item, Context& frame) {
        if (vars.size() == 1) {
            frame[vars[0]] = item;
        } else if (item.is_list() && item.list->size() >= vars.size()) {
            for (size_t k = 0; k < vars.size(); ++k) frame[vars[k]] = (*item.list)[k];
        } else {
            throw JinjaError("Cannot unpack loop item into " + std::to_string(vars.size()) + " variables");
        }
    }

    void exec_stmts(const std::vector<std::shared_ptr<Stmt>>& stmts, std::string& out) {
        DepthGuard g(depth_, limits_.max_recursion_depth);
        for (const auto& st : stmts) {
            switch (st->kind) {
                case Stmt::Kind::Text:
                    append_out(out, st->text);
                    break;
                case Stmt::Kind::Print:
                    append_out(out, eval_expr(*st->expr).to_string());
                    break;
                case Stmt::Kind::If: {
                    bool matched = false;
                    for (const auto& [cond, body] : st->branches) {
                        if (eval_expr(*cond).is_truthy()) {
                            exec_stmts(body, out);
                            matched = true;
                            break;
                        }
                    }
                    if (!matched && !st->else_body.empty()) {
                        exec_stmts(st->else_body, out);
                    }
                    break;
                }
                case Stmt::Kind::For: {
                    Value iter_val = eval_expr(*st->expr);
                    std::vector<Value> raw_items;
                    if (iter_val.is_list()) {
                        raw_items = *iter_val.list;
                    } else if (iter_val.is_mapping()) {
                        raw_items.reserve(iter_val.dict->entries.size());
                        for (const auto& kv : iter_val.dict->entries) {
                            raw_items.push_back(Value::make_string(kv.first));
                        }
                    } else if (iter_val.is_string()) {
                        auto cps = split_utf8_codepoints(iter_val.s);
                        raw_items.reserve(cps.size());
                        for (auto& cp : cps) raw_items.push_back(Value::make_string(std::move(cp)));
                    }

                    std::vector<Value> items;
                    if (st->filter_expr) {
                        for (const auto& item : raw_items) {
                            if (++loop_steps_ > limits_.max_loop_steps) {
                                throw JinjaError("Maximum loop step limit exceeded");
                            }
                            Context frame;
                            bind_loop_vars(st->loop_vars, item, frame);
                            scopes_.push_back(std::move(frame));
                            bool keep = false;
                            try {
                                keep = eval_expr(*st->filter_expr).is_truthy();
                            } catch (...) {
                                scopes_.pop_back();
                                throw;
                            }
                            scopes_.pop_back();
                            if (keep) items.push_back(item);
                        }
                    } else {
                        items = std::move(raw_items);
                    }

                    if (items.empty()) {
                        if (!st->else_body.empty()) exec_stmts(st->else_body, out);
                        break;
                    }

                    const int64_t total = static_cast<int64_t>(items.size());
                    for (int64_t idx = 0; idx < total; ++idx) {
                        if (++loop_steps_ > limits_.max_loop_steps) {
                            throw JinjaError("Maximum loop step limit exceeded");
                        }
                        Context frame;
                        bind_loop_vars(st->loop_vars, items[static_cast<size_t>(idx)], frame);
                        Value loop_obj = Value::make_dict();
                        loop_obj.dict_set("index", Value::make_int(idx + 1));
                        loop_obj.dict_set("index0", Value::make_int(idx));
                        loop_obj.dict_set("revindex", Value::make_int(total - idx));
                        loop_obj.dict_set("revindex0", Value::make_int(total - idx - 1));
                        loop_obj.dict_set("first", Value::make_bool(idx == 0));
                        loop_obj.dict_set("last", Value::make_bool(idx == total - 1));
                        loop_obj.dict_set("length", Value::make_int(total));
                        if (idx > 0) loop_obj.dict_set("previtem", items[static_cast<size_t>(idx - 1)]);
                        if (idx + 1 < total) loop_obj.dict_set("nextitem", items[static_cast<size_t>(idx + 1)]);
                        frame["loop"] = std::move(loop_obj);
                        scopes_.push_back(std::move(frame));
                        try {
                            exec_stmts(st->body, out);
                        } catch (...) {
                            scopes_.pop_back();
                            throw;
                        }
                        scopes_.pop_back();
                    }
                    break;
                }
                case Stmt::Kind::Set:
                    set_var(st->target_var, eval_expr(*st->expr));
                    break;
                case Stmt::Kind::SetAttr: {
                    Value target = lookup(st->target_var);
                    if (!target.is_namespace()) {
                        throw JinjaError("Cannot assign attribute on non-namespace '" + st->target_var + "'");
                    }
                    target.dict->set(st->target_attr, eval_expr(*st->expr));
                    break;
                }
                case Stmt::Kind::BlockSet: {
                    std::string buf;
                    exec_stmts(st->body, buf);
                    set_var(st->target_var, Value::make_string(std::move(buf)));
                    break;
                }
                case Stmt::Kind::Macro: {
                    MacroDef md;
                    md.params = st->macro_params;
                    md.body = st->body;
                    macros_[st->target_var] = std::move(md);
                    break;
                }
                case Stmt::Kind::Generation:
                    exec_stmts(st->body, out);
                    break;
            }
        }
    }

public:
    Evaluator(const Context& ctx, Limits limits) : limits_(limits) {
        scopes_.push_back(ctx);
    }

    std::string run(const std::vector<std::shared_ptr<Stmt>>& stmts) {
        std::string out;
        exec_stmts(stmts, out);
        return out;
    }
};

}

class Template {
    std::vector<std::shared_ptr<detail::Stmt>> stmts_;

public:
    Template() = default;

    explicit Template(const std::string& source, Limits limits = {}) {
        auto blocks = detail::tokenize_template(source);
        detail::TemplateParser parser(blocks, limits.max_recursion_depth);
        stmts_ = parser.parse();
    }

    std::string render(const Context& ctx, Limits limits = {}) const {
        detail::Evaluator ev(ctx, limits);
        return ev.run(stmts_);
    }
};

}
