#pragma once
#include "win32_compat.hpp"
#include "anthropic_api.hpp"
#include "auth.hpp"
#include "dashboard_control.hpp"
#include "dashboard_html.hpp"
#include "expert_pool.hpp"
#include "json.hpp"
#include "sampling.hpp"
#include "pp_comm.hpp"
#include "pp_wan_scheduler.hpp"
#include "reap_profile.hpp"
#include "telemetry.hpp"
#include "tokenizer.hpp"
#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__has_include)
#if __has_include("version_stamp.hpp")
#include "version_stamp.hpp"
#endif
#endif

namespace ink {

inline const char* warpgrid_version() {
#ifdef WARPGRID_VERSION
    return WARPGRID_VERSION;
#else
    return "dev";
#endif
}

inline std::string format_health_json() {
    return std::string("{\"status\":\"ok\",\"version\":") + json::escape_str(warpgrid_version()) + "}";
}

inline std::string format_health_json(bool healthy, const std::string& error = "") {
    if (healthy) return format_health_json();
    std::string out = std::string("{\"status\":\"unhealthy\",\"version\":") + json::escape_str(warpgrid_version());
    if (!error.empty()) {
        out += ",\"error\":" + json::escape_str(error);
    }
    out += "}";
    return out;
}

inline constexpr int kMaxDraftTokens = 16;
inline constexpr int kClientDisconnectPollMs = 50;
inline constexpr int kDefaultDrainTimeoutMs = 30000;

struct RequestErrorInfo {
    std::string message;
    int status = 500;
    std::string type = "server_error";
    std::string code = "internal_error";
};

// Shared worker -> HTTP thread token/error/cancellation channel inherited by
// OpenAIServer::RequestState and DeepSeekOpenAIServer::RequestState.
struct RequestChannel {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> tokens;
    bool finished = false;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> client_disconnected{false};
    std::atomic<socket_t> client_fd{kInvalidSocket};
    std::string error;
    int error_status = 500;
    std::string error_type = "server_error";
    std::string error_code = "internal_error";

    bool check_cancelled() {
        if (cancelled.load(std::memory_order_relaxed)) return true;
        socket_t cfd = client_fd.load(std::memory_order_relaxed);
        if (cfd != kInvalidSocket && is_socket_write_broken(cfd)) {
            client_disconnected.store(true, std::memory_order_relaxed);
            cancelled.store(true, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    void push_token(int32_t tid) {
        std::lock_guard<std::mutex> lk(mu);
        tokens.push_back(tid);
        cv.notify_one();
    }

    void mark_done(const std::string& err = "",
                   int status = 500,
                   const std::string& type = "server_error",
                   const std::string& code = "internal_error") {
        std::lock_guard<std::mutex> lk(mu);
        if (!err.empty()) {
            error = err;
            error_status = status;
            error_type = type;
            error_code = code;
        }
        finished = true;
        cv.notify_one();
    }

    RequestErrorInfo read_error() {
        std::lock_guard<std::mutex> lk(mu);
        return RequestErrorInfo{error, error_status, error_type, error_code};
    }

    void wait_until_finished(const std::atomic<bool>& stop_worker) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&]() { return finished || stop_worker.load(std::memory_order_relaxed); });
    }
};

struct RequestTelemetryInput {
    uint64_t req_id = 0;
    std::string request_id;
    int slot_id = -1;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    double ttft_ms = 0.0;
    float temperature = 0.0f;
    std::chrono::steady_clock::time_point t_start{};
    uint64_t start_unix_ns = 0;
    int spec_steps = 0;
    int spec_drafted = 0;
    int spec_accepted = 0;
    bool used_dflash2 = false;
    bool cancelled = false;
    std::string finish_reason;
    std::string error;
};

// Shared HTTP/SSE transport, authentication, CORS, observability routes, and
// socket lifecycle base class for OpenAIServer<ModelT> and DeepSeekOpenAIServer.
inline bool validate_chat_request_params(const json::Value& req, std::string& out_err, std::string& out_param) {
    out_err.clear();
    out_param.clear();
    if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].arr.empty()) {
        out_err = "'messages' must be a non-empty array";
        out_param = "messages";
        return false;
    }
    for (const char* key : {"max_tokens", "max_completion_tokens"}) {
        if (req.contains(key) && req[key].type != json::Value::Null) {
            if (!req[key].is_number() || req[key].as_double(0.0) < 1.0) {
                out_err = std::string("'") + key + "' must be an integer >= 1";
                out_param = key;
                return false;
            }
        }
    }
    return true;
}

inline int resolve_requested_max_tokens(const json::Value& req, int max_seq_len) {
    const int fallback = std::max(1, max_seq_len);
    if (req.contains("max_tokens") && req["max_tokens"].is_number()) {
        return req["max_tokens"].as_int(fallback);
    }
    if (req.contains("max_completion_tokens") && req["max_completion_tokens"].is_number()) {
        return req["max_completion_tokens"].as_int(fallback);
    }
    return fallback;
}

inline bool parse_requested_num_loops(
    const json::Value& req, int default_loops, int max_loops,
    int& out_loops, std::string& out_err, std::string& out_param) {
    out_loops = default_loops;
    out_err.clear();
    out_param.clear();
    if (!req.is_object()) return true;

    const json::Value* val = nullptr;
    if (req.contains("num_loops") && req["num_loops"].type != json::Value::Null) {
        val = &req["num_loops"];
    } else if (req.contains("vllm_xargs") && req["vllm_xargs"].is_object() &&
               req["vllm_xargs"].contains("num_loops") &&
               req["vllm_xargs"]["num_loops"].type != json::Value::Null) {
        val = &req["vllm_xargs"]["num_loops"];
    } else if (req.contains("extra_body") && req["extra_body"].is_object()) {
        const auto& eb = req["extra_body"];
        if (eb.contains("num_loops") && eb["num_loops"].type != json::Value::Null) {
            val = &eb["num_loops"];
        } else if (eb.contains("vllm_xargs") && eb["vllm_xargs"].is_object() &&
                   eb["vllm_xargs"].contains("num_loops") &&
                   eb["vllm_xargs"]["num_loops"].type != json::Value::Null) {
            val = &eb["vllm_xargs"]["num_loops"];
        }
    }
    if (!val) return true;
    if (!val->is_number()) {
        out_err = "'num_loops' must be an integer";
        out_param = "num_loops";
        return false;
    }
    const double d = val->as_double(0.0);
    if (!std::isfinite(d) || std::floor(d) != d) {
        out_err = "'num_loops' must be an integer";
        out_param = "num_loops";
        return false;
    }
    const int k = static_cast<int>(d);
    if (max_loops <= 0) {
        out_err = "'num_loops' is not supported by the loaded model";
        out_param = "num_loops";
        return false;
    }
    if (k < 1 || k > max_loops) {
        out_err = "'num_loops' must be between 1 and " + std::to_string(max_loops);
        out_param = "num_loops";
        return false;
    }
    out_loops = k;
    return true;
}

inline bool parse_bind_ipv4_address(const std::string& host, uint32_t& out_addr, std::string& out_err) {
    out_err.clear();
    const char* candidate = host.empty() ? "0.0.0.0"
                          : (host == "localhost" ? "127.0.0.1" : host.c_str());
    in_addr parsed{};
    if (::inet_pton(AF_INET, candidate, &parsed) != 1) {
        out_err = "invalid IPv4 bind address for --host: '" + host + "'";
        return false;
    }
    out_addr = parsed.s_addr;
    return true;
}

class HttpServerBase {
public:
    static constexpr int kDefaultMaxConcurrentConnections = 256;
    static constexpr int kMaxConfigurableConnections = 4096;
    static constexpr size_t kMaxHttpHeaderBytes = 64 * 1024;
    static constexpr size_t kMaxHttpBodyBytes = 64 * 1024 * 1024;
    static constexpr int kDefaultSocketReadTimeoutMs = 30000;
    static constexpr int kDefaultSocketWriteTimeoutMs = 30000;

protected:
    struct ClientConnState {
        std::atomic<bool> done{false};
        socket_t fd = kInvalidSocket; // guarded by conn_mu_
    };

    struct ClientThreadEntry {
        std::thread thread;
        std::shared_ptr<ClientConnState> state;
    };

    std::string served_name_;
    int port_;
    std::string bind_host_ = "127.0.0.1";
    std::atomic<int> bound_port_{0};
    std::function<void(int)> on_listening_cb_;
    bool install_sigpipe_ignore_ = true;
    std::string api_key_;
    bool dashboard_enabled_ = false;
    std::string dashboard_cors_origin_;
    std::atomic<uint64_t> next_req_id_{1};
    ServerMetrics metrics_;
    OtlpExporter otlp_;

    // Fail-closed GPU/worker health state
    std::atomic<bool> healthy_{true};
    std::atomic<bool> draining_{false};
    std::atomic<int> drain_timeout_ms_{kDefaultDrainTimeoutMs};
    mutable std::mutex health_mu_;
    std::string unhealthy_reason_;

    // Bounded HTTP connection concurrency & clean shutdown ownership
    std::atomic<bool> stop_requested_{false};
    std::mutex listen_mu_;
    socket_t listen_fd_ = kInvalidSocket;
    std::mutex conn_mu_;
    int active_connections_ = 0;
    int max_connections_ = kDefaultMaxConcurrentConnections;
    std::vector<ClientThreadEntry> client_threads_;
    std::atomic<int> keepalive_interval_ms_{kSseKeepaliveIntervalMs};
    std::atomic<int> read_timeout_ms_{kDefaultSocketReadTimeoutMs};
    std::atomic<int> write_timeout_ms_{kDefaultSocketWriteTimeoutMs};

    // Dashboard Control Plane state (model selector, expert tuning & clean relaunch)
    mutable std::mutex control_mu_;
    ControlPlaneContext control_ctx_;
    bool relaunch_triggered_ = false;
    std::vector<std::string> pending_relaunch_argv_;

    void reap_finished_client_threads_locked() {
        for (auto it = client_threads_.begin(); it != client_threads_.end(); ) {
            if (it->state && it->state->done.load(std::memory_order_acquire)) {
                if (it->thread.joinable()) it->thread.join();
                it = client_threads_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void join_client_threads() {
        std::vector<ClientThreadEntry> to_join;
        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            to_join.swap(client_threads_);
        }
        for (auto& entry : to_join) {
            if (entry.thread.joinable()) entry.thread.join();
        }
    }

    void close_listen_socket() {
        socket_t fd = kInvalidSocket;
        {
            std::lock_guard<std::mutex> lk(listen_mu_);
            fd = listen_fd_;
            listen_fd_ = kInvalidSocket;
        }
        if (fd != kInvalidSocket) {
#ifdef _WIN32
            ::shutdown(fd, SD_BOTH);
#else
            ::shutdown(fd, SHUT_RDWR);
#endif
            close_fd(fd);
        }
    }

public:
    HttpServerBase(std::string served_name, int port,
                   std::string otlp_endpoint, std::string api_key,
                   bool dashboard_enabled, std::string dashboard_cors_origin,
                   std::string backend_name, int max_slots, int max_seq_len,
                   bool dflash2_enabled)
        : served_name_(std::move(served_name)),
          port_(port),
          api_key_(std::move(api_key)),
          dashboard_enabled_(dashboard_enabled),
          dashboard_cors_origin_(std::move(dashboard_cors_origin)),
          metrics_(served_name_, std::move(backend_name), max_slots, max_seq_len,
                   dflash2_enabled, parse_http_url(otlp_endpoint).valid, warpgrid_version()),
          otlp_(otlp_endpoint) {
        if (const char* env_max_conn = std::getenv("WARPGRID_MAX_CONNECTIONS")) {
            int v = std::atoi(env_max_conn);
            if (v > 0) {
                max_connections_ = std::clamp(v, 1, kMaxConfigurableConnections);
            }
        }
    }

    virtual ~HttpServerBase() {
        request_stop();
        join_client_threads();
    }

    void set_bind_host(std::string host) {
        bind_host_ = host.empty() ? std::string("127.0.0.1") : std::move(host);
    }

    void set_model_display_name(std::string display_name) {
        metrics_.set_model_display_name(std::move(display_name));
    }

    void set_expert_pool_client(const ExpertPoolClient* client);
    void set_pipeline_parallel_comm(const PpComm* comm, const PpWanTelemetry* wan_telem = nullptr);

    const std::string& bind_host() const {
        return bind_host_;
    }

    void set_max_connections(int max_conn) {
        std::lock_guard<std::mutex> lk(conn_mu_);
        max_connections_ = std::clamp(max_conn, 1, kMaxConfigurableConnections);
    }

    int max_connections() {
        std::lock_guard<std::mutex> lk(conn_mu_);
        return max_connections_;
    }

    int active_connections() {
        std::lock_guard<std::mutex> lk(conn_mu_);
        return active_connections_;
    }

    int bound_port() const {
        return bound_port_.load(std::memory_order_acquire);
    }

    void set_on_listening_callback(std::function<void(int)> cb) {
        on_listening_cb_ = std::move(cb);
    }

    void set_install_sigpipe_ignore(bool enable) {
        install_sigpipe_ignore_ = enable;
    }

    int64_t active_requests() const {
        return metrics_.active_requests();
    }

    uint64_t total_requests() const {
        return metrics_.total_requests();
    }

    void set_keepalive_interval_ms(int ms) {
        keepalive_interval_ms_.store(std::max(5, ms), std::memory_order_relaxed);
    }

    void set_read_timeout_ms(int ms) {
        read_timeout_ms_.store(std::max(0, ms), std::memory_order_relaxed);
    }

    int read_timeout_ms() const {
        return read_timeout_ms_.load(std::memory_order_relaxed);
    }

    void set_write_timeout_ms(int ms) {
        write_timeout_ms_.store(std::max(0, ms), std::memory_order_relaxed);
    }

    int write_timeout_ms() const {
        return write_timeout_ms_.load(std::memory_order_relaxed);
    }

    static bool set_socket_timeout_ms(socket_t fd, int optname, int timeout_ms) {
        if (fd == kInvalidSocket || timeout_ms < 0) return false;
#ifdef _WIN32
        DWORD tv_ms = static_cast<DWORD>(timeout_ms);
        return ::setsockopt(fd, SOL_SOCKET, optname,
                            reinterpret_cast<const char*>(&tv_ms), sizeof(tv_ms)) == 0;
#else
        struct timeval tv{};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
        return ::setsockopt(fd, SOL_SOCKET, optname, &tv, sizeof(tv)) == 0;
#endif
    }

    void mark_unhealthy(const std::string& reason) {
        {
            std::lock_guard<std::mutex> lk(health_mu_);
            if (unhealthy_reason_.empty()) {
                unhealthy_reason_ = reason.empty() ? "fatal worker error" : reason;
            }
        }
        healthy_.store(false, std::memory_order_release);
    }

    bool is_healthy() const {
        return healthy_.load(std::memory_order_acquire);
    }

    std::string unhealthy_reason() const {
        std::lock_guard<std::mutex> lk(health_mu_);
        return unhealthy_reason_;
    }

    bool is_draining() const {
        return draining_.load(std::memory_order_acquire);
    }

    int drain_timeout_ms() const {
        return drain_timeout_ms_.load(std::memory_order_acquire);
    }

    void set_drain_timeout_ms(int ms) {
        drain_timeout_ms_.store(std::clamp(ms, 0, 600000), std::memory_order_release);
    }

    void begin_drain(const std::string& reason = "server draining") {
        draining_.store(true, std::memory_order_release);
        mark_unhealthy(reason.empty() ? "server draining" : reason);
    }

    void request_graceful_shutdown(const std::string& reason = "server shutting down",
                                   int drain_grace_ms = -1) {
        begin_drain(reason);
        const int effective_ms = (drain_grace_ms < 0)
            ? drain_timeout_ms_.load(std::memory_order_acquire)
            : drain_grace_ms;
        if (effective_ms > 0) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(effective_ms);
            while (active_connections() > 0 && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
        request_stop();
    }

    void set_control_plane(ControlPlaneContext ctx) {
        std::lock_guard<std::mutex> lk(control_mu_);
        control_ctx_ = std::move(ctx);
        relaunch_triggered_ = false;
        pending_relaunch_argv_.clear();
    }

    std::vector<std::string> pending_relaunch_argv() const {
        std::lock_guard<std::mutex> lk(control_mu_);
        return pending_relaunch_argv_;
    }

    void request_stop() {
        {
            std::lock_guard<std::mutex> lk(conn_mu_);
            stop_requested_.store(true, std::memory_order_release);
            for (auto& entry : client_threads_) {
                if (entry.state && entry.state->fd != kInvalidSocket) {
#ifdef _WIN32
                    ::shutdown(entry.state->fd, SD_BOTH);
#else
                    ::shutdown(entry.state->fd, SHUT_RDWR);
#endif
                }
            }
        }
        close_listen_socket();
        on_request_stop();
    }

    static void send_client_error(socket_t fd, bool stream,
                                  const std::string& message,
                                  int status = 500,
                                  const std::string& type = "server_error",
                                  const std::string& code = "internal_error",
                                  ChatApiFormat api_fmt = ChatApiFormat::OpenAI) {
        if (api_fmt == ChatApiFormat::Anthropic) {
            const std::string atype = anthropic_error_type_for_status(status);
            if (stream) {
                send_all(fd, "event: error\ndata: " + format_anthropic_error_json(atype, message) + "\n\n");
            } else {
                send_json(fd, status, format_anthropic_error_json(atype, message));
            }
            return;
        }
        if (stream) {
            send_sse_error(fd, message, type, code);
        } else {
            send_json(fd, status, format_openai_error_json(message, type, code));
        }
    }

    static void send_client_error(socket_t fd, bool stream, const RequestErrorInfo& err,
                                  ChatApiFormat api_fmt = ChatApiFormat::OpenAI) {
        send_client_error(fd, stream, err.message, err.status, err.type, err.code, api_fmt);
    }

    static bool send_all(socket_t fd, const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
#ifdef MSG_NOSIGNAL
            int flags = MSG_NOSIGNAL;
#else
            int flags = 0;
#endif
            const size_t rem = data.size() - sent;
#ifdef _WIN32
            const int chunk = static_cast<int>(std::min<size_t>(rem, static_cast<size_t>(INT_MAX)));
            ssize_t n = ::send(fd, data.data() + sent, chunk, flags);
#else
            ssize_t n = ::send(fd, data.data() + sent, rem, flags);
#endif
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                return false;
            }
            if (n == 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    static const char* http_status_text(int status) {
        switch (status) {
            case 200: return "OK";
            case 202: return "Accepted";
            case 204: return "No Content";
            case 400: return "Bad Request";
            case 401: return "Unauthorized";
            case 403: return "Forbidden";
            case 404: return "Not Found";
            case 409: return "Conflict";
            case 413: return "Content Too Large";
            case 417: return "Expectation Failed";
            case 431: return "Request Header Fields Too Large";
            case 500: return "Internal Server Error";
            case 501: return "Not Implemented";
            case 503: return "Service Unavailable";
            default:  return "Error";
        }
    }

    static std::string sanitize_utf8_for_json(std::string_view s) {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            const uint8_t b0 = static_cast<uint8_t>(s[i]);
            if (b0 < 0x80u) {
                out.push_back(static_cast<char>(b0));
                ++i;
            } else if ((b0 & 0xE0u) == 0xC0u) {
                if (i + 1 < s.size()) {
                    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                    const uint32_t cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                    if ((b1 & 0xC0u) == 0x80u && cp >= 0x80u) {
                        out.append(s.data() + i, 2);
                        i += 2;
                        continue;
                    }
                }
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            } else if ((b0 & 0xF0u) == 0xE0u) {
                if (i + 2 < s.size()) {
                    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                    const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                    const uint32_t cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
                    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u &&
                        cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                        out.append(s.data() + i, 3);
                        i += 3;
                        continue;
                    }
                }
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            } else if ((b0 & 0xF8u) == 0xF0u) {
                if (i + 3 < s.size()) {
                    const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
                    const uint8_t b2 = static_cast<uint8_t>(s[i + 2]);
                    const uint8_t b3 = static_cast<uint8_t>(s[i + 3]);
                    const uint32_t cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                                        ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
                    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u &&
                        cp >= 0x10000u && cp <= 0x10FFFFu) {
                        out.append(s.data() + i, 4);
                        i += 4;
                        continue;
                    }
                }
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            } else {
                out.append("\xEF\xBF\xBD", 3);
                ++i;
            }
        }
        return out;
    }

    static std::string format_openai_error_json(const std::string& message,
                                                const std::string& type = "server_error",
                                                const std::string& code = "internal_error",
                                                const std::string& param = "") {
        return std::string("{\"error\":{\"message\":") + json::escape_str(message) +
               ",\"type\":" + json::escape_str(type) +
               ",\"param\":" + (param.empty() ? std::string("null") : json::escape_str(param)) +
               ",\"code\":" + json::escape_str(code) + "}}";
    }

    static bool send_sse_error(socket_t fd,
                               const std::string& message,
                               const std::string& type = "server_error",
                               const std::string& code = "internal_error") {
        return send_all(fd, "event: error\ndata: " + format_openai_error_json(message, type, code) + "\n\n");
    }

    static void send_text(socket_t fd, int status, const char* content_type, const std::string& body,
                          const std::string& extra_headers = "") {
        std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + http_status_text(status) +
                          "\r\nContent-Type: " + content_type + "\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n" + extra_headers +
                          "Connection: close\r\n\r\n";
        send_all(fd, hdr + body);
    }

    static void send_json(socket_t fd, int status, const std::string& body,
                          const std::string& extra_headers = "") {
        send_text(fd, status, "application/json", body, extra_headers);
    }

    static void send_unauthorized(socket_t fd, const std::string& extra_headers = "",
                                  bool anthropic = false) {
        const std::string body = anthropic
            ? format_anthropic_error_json("authentication_error", "Unauthorized: invalid or missing API key")
            : format_openai_error_json("Unauthorized: invalid or missing API key",
                                       "authentication_error", "invalid_api_key");
        send_text(fd, 401, "application/json", body,
                  "WWW-Authenticate: Bearer\r\n" + extra_headers);
    }

    static void close_fd(socket_t fd) {
        ink::win32::close_socket(fd);
    }

    static bool send_sse_headers(socket_t fd, const std::string& extra_headers = "") {
        std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          "Cache-Control: no-cache, no-transform\r\n"
                          "X-Accel-Buffering: no\r\n"
                          "Connection: close\r\n" + extra_headers + "\r\n";
        return send_all(fd, hdr);
    }

    static std::string format_sse_delta_frame(const std::string& served_name,
                                              const std::string& field,
                                              const std::string& text,
                                              const json::Value* logprobs = nullptr) {
        std::string chunk_json = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
            + json::escape_str(served_name) + ",\"choices\":[{\"index\":0,\"delta\":{"
            + json::escape_str(field) + ":" + json::escape_str(sanitize_utf8_for_json(text)) + "}";
        if (logprobs != nullptr) {
            chunk_json += ",\"logprobs\":" + json::dump(*logprobs);
        }
        chunk_json += ",\"finish_reason\":null}]}";
        return "data: " + chunk_json + "\n\n";
    }

    static bool send_sse_delta(socket_t fd, const std::string& served_name,
                               const std::string& field, const std::string& text,
                               const json::Value* logprobs = nullptr) {
        return send_all(fd, format_sse_delta_frame(served_name, field, text, logprobs));
    }

    // Tool arguments are already serialized JSON strings. Repair malformed bytes
    // without parsing or reformatting their contents.
    static void sanitize_chat_tool_call(json::Value& tc) {
        if (!tc.contains("function")) return;
        auto& fn = tc["function"];
        for (const char* key : {"name", "arguments"}) {
            if (fn.contains(key) && fn[key].is_string())
                fn[key].str = sanitize_utf8_for_json(fn[key].str);
        }
    }

    static bool send_sse_tool_call(socket_t fd, const std::string& served_name,
                                   const json::Value& tc, size_t index) {
        json::Value delta_tc = tc;
        sanitize_chat_tool_call(delta_tc);
        delta_tc["index"] = json::Value{json::Value::Number, false, static_cast<double>(index)};
        std::string chunk_json = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
            + json::escape_str(served_name) + ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":["
            + json::dump(delta_tc) + "]},\"finish_reason\":null}]}";
        return send_all(fd, "data: " + chunk_json + "\n\n");
    }

    static bool send_sse_tool_call_delta(socket_t fd, const std::string& served_name,
                                         size_t index, const std::string& id,
                                         const std::string& name,
                                         const std::string& args_delta) {
        std::string tc_json = "{\"index\":" + std::to_string(index);
        if (!id.empty()) {
            tc_json += ",\"id\":" + json::escape_str(id) + ",\"type\":\"function\"";
        }
        tc_json += ",\"function\":{";
        bool need_comma = false;
        if (!name.empty()) {
            tc_json += "\"name\":" + json::escape_str(name);
            need_comma = true;
        }
        if (need_comma) tc_json += ",";
        tc_json += "\"arguments\":" + json::escape_str(args_delta) + "}}";
        std::string chunk_json = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
            + json::escape_str(served_name) + ",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":["
            + sanitize_utf8_for_json(tc_json) + "]},\"finish_reason\":null}]}";
        return send_all(fd, "data: " + chunk_json + "\n\n");
    }

    static bool send_sse_done(socket_t fd, const std::string& served_name,
                              const std::string& finish_reason,
                              int prompt_len, int completion_tokens, int cached_tokens,
                              const std::string& extra_json_fields = "",
                              bool separate_usage_chunk = false) {
        const std::string usage_json =
            "{\"prompt_tokens\":" + std::to_string(prompt_len) +
            ",\"completion_tokens\":" + std::to_string(completion_tokens) +
            ",\"total_tokens\":" + std::to_string(prompt_len + completion_tokens) +
            ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(cached_tokens) + "}}";
        if (separate_usage_chunk) {
            std::string finish_chunk = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                + json::escape_str(served_name) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":"
                + json::escape_str(finish_reason) + "}],\"usage\":null" + extra_json_fields + "}";
            std::string usage_chunk = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
                + json::escape_str(served_name) + ",\"choices\":[],\"usage\":" + usage_json + "}";
            return send_all(fd, "data: " + finish_chunk + "\n\ndata: " + usage_chunk + "\n\ndata: [DONE]\n\n");
        }
        std::string end_chunk = "{\"id\":\"chatcmpl-warpgrid\",\"object\":\"chat.completion.chunk\",\"model\":"
            + json::escape_str(served_name) + ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":"
            + json::escape_str(finish_reason) + "}],\"usage\":" + usage_json
            + extra_json_fields + "}";
        return send_all(fd, "data: " + end_chunk + "\n\ndata: [DONE]\n\n");
    }

    static json::Value build_chat_completion_response(const std::string& served_name,
                                                      const std::string& full_content,
                                                      const std::string& full_reasoning,
                                                      std::vector<json::Value> tool_calls,
                                                      const std::string& finish_reason,
                                                      int prompt_len,
                                                      int completion_tokens,
                                                      int cached_tokens) {
        json::Value msg;
        msg["role"] = json::Value{json::Value::String, false, 0, "assistant"};
        msg["content"] = json::Value{json::Value::String, false, 0, sanitize_utf8_for_json(full_content)};
        if (!full_reasoning.empty()) {
            msg["reasoning"] = json::Value{json::Value::String, false, 0, sanitize_utf8_for_json(full_reasoning)};
            msg["reasoning_content"] = msg["reasoning"];
        }
        if (!tool_calls.empty()) {
            for (auto& tc : tool_calls) sanitize_chat_tool_call(tc);
            msg["tool_calls"].type = json::Value::Array;
            msg["tool_calls"].arr = std::move(tool_calls);
        }
        json::Value choice;
        choice["index"] = json::Value{json::Value::Number, false, 0};
        choice["message"] = std::move(msg);
        choice["finish_reason"] = json::Value{json::Value::String, false, 0, finish_reason};

        const auto created_sec = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        json::Value resp;
        resp["id"] = json::Value{json::Value::String, false, 0, "chatcmpl-warpgrid"};
        resp["object"] = json::Value{json::Value::String, false, 0, "chat.completion"};
        resp["created"] = json::Value{json::Value::Number, false, static_cast<double>(created_sec)};
        resp["model"] = json::Value{json::Value::String, false, 0, served_name};
        resp["choices"].type = json::Value::Array;
        resp["choices"].arr.push_back(std::move(choice));
        resp["usage"]["prompt_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(prompt_len)};
        resp["usage"]["completion_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(completion_tokens)};
        resp["usage"]["total_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(prompt_len + completion_tokens)};
        resp["usage"]["prompt_tokens_details"]["cached_tokens"] = json::Value{json::Value::Number, false, static_cast<double>(cached_tokens)};
        return resp;
    }

    void run() {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#else
        if (install_sigpipe_ignore_) {
            std::signal(SIGPIPE, SIG_IGN);
        }
#endif
        on_before_start();
        const std::string effective_host =
            (bind_host_.empty()) ? std::string("0.0.0.0")
                                 : (ascii_iequals(bind_host_, "localhost") ? std::string("127.0.0.1") : bind_host_);
        sockaddr_storage ss{};
        socklen_t ss_len = 0;
        int family = AF_INET;
        in_addr v4{};
        in6_addr v6{};
        if (::inet_pton(AF_INET, effective_host.c_str(), &v4) == 1) {
            auto* a4 = reinterpret_cast<sockaddr_in*>(&ss);
            a4->sin_family = AF_INET;
            a4->sin_addr = v4;
            a4->sin_port = htons(static_cast<uint16_t>(port_));
            ss_len = sizeof(sockaddr_in);
            family = AF_INET;
        } else if (::inet_pton(AF_INET6, effective_host.c_str(), &v6) == 1) {
            auto* a6 = reinterpret_cast<sockaddr_in6*>(&ss);
            a6->sin6_family = AF_INET6;
            a6->sin6_addr = v6;
            a6->sin6_port = htons(static_cast<uint16_t>(port_));
            ss_len = sizeof(sockaddr_in6);
            family = AF_INET6;
        } else {
            on_request_stop();
            on_after_stop();
            throw std::runtime_error("invalid bind_host: " + bind_host_);
        }

        socket_t sfd = ::socket(family, SOCK_STREAM, 0);
        if (sfd == kInvalidSocket) {
            on_request_stop();
            on_after_stop();
            throw std::runtime_error("socket creation failed on " + bind_host_ + ":" + std::to_string(port_));
        }
        int opt = 1;
#ifdef _WIN32
        ::setsockopt(sfd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
        ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#endif
        if (family == AF_INET6) {
            int v6only = (effective_host == "::") ? 0 : 1;
            ::setsockopt(sfd, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&v6only), sizeof(v6only));
        }
        if (::bind(sfd, reinterpret_cast<sockaddr*>(&ss), ss_len) < 0) {
            close_fd(sfd);
            on_request_stop();
            on_after_stop();
            throw std::runtime_error("bind failed on " + bind_host_ + ":" + std::to_string(port_));
        }
        if (::listen(sfd, 128) < 0) {
            close_fd(sfd);
            on_request_stop();
            on_after_stop();
            throw std::runtime_error("listen failed on " + bind_host_ + ":" + std::to_string(port_));
        }
        sockaddr_storage bound_ss{};
        socklen_t bound_len = sizeof(bound_ss);
        if (::getsockname(sfd, reinterpret_cast<sockaddr*>(&bound_ss), &bound_len) == 0) {
            if (bound_ss.ss_family == AF_INET) {
                port_ = ntohs(reinterpret_cast<const sockaddr_in*>(&bound_ss)->sin_port);
            } else if (bound_ss.ss_family == AF_INET6) {
                port_ = ntohs(reinterpret_cast<const sockaddr_in6*>(&bound_ss)->sin6_port);
            }
        } else if (port_ == 0) {
            close_fd(sfd);
            on_request_stop();
            on_after_stop();
            throw std::runtime_error("getsockname failed on " + bind_host_);
        }
        if (port_ <= 0) {
            close_fd(sfd);
            on_request_stop();
            on_after_stop();
            throw std::runtime_error("failed to resolve bound port on " + bind_host_);
        }
        bound_port_.store(port_, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(listen_mu_);
            listen_fd_ = sfd;
        }
        if (on_listening_cb_) {
            on_listening_cb_(port_);
        }
        log_listening();
        fflush(stderr);
        try {
        while (!stop_requested_.load(std::memory_order_acquire)) {
            socket_t cfd = ::accept(sfd, nullptr, nullptr);
            if (cfd == kInvalidSocket) {
                if (stop_requested_.load(std::memory_order_acquire)) break;
#ifdef _WIN32
                if (::WSAGetLastError() == WSAEMFILE) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
#else
                if (errno == EMFILE || errno == ENFILE) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
#endif
                continue;
            }
            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef SO_NOSIGPIPE
            int nosig = 1;
            ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
            bool rejected = false;
            bool stopping = false;
            {
                std::lock_guard<std::mutex> lk(conn_mu_);
                if (stop_requested_.load(std::memory_order_acquire)) {
                    stopping = true;
                } else {
                    reap_finished_client_threads_locked();
                    if (active_connections_ >= max_connections_) {
                        rejected = true;
                    } else {
                        ++active_connections_;
                        auto state = std::make_shared<ClientConnState>();
                        state->fd = cfd;
                        client_threads_.push_back(ClientThreadEntry{
                            std::thread([this, cfd, state]() {
                                struct ConnGuard {
                                    HttpServerBase* self;
                                    std::shared_ptr<ClientConnState> st;
                                    ~ConnGuard() {
                                        socket_t to_close = kInvalidSocket;
                                        {
                                            std::lock_guard<std::mutex> lk(self->conn_mu_);
                                            if (self->active_connections_ > 0) --self->active_connections_;
                                            to_close = st->fd;
                                            st->fd = kInvalidSocket;
                                            st->done.store(true, std::memory_order_release);
                                        }
                                        if (to_close != kInvalidSocket) {
                                            HttpServerBase::close_fd(to_close);
                                        }
                                    }
                                } guard{this, state};
                                this->handle_client(cfd);
                            }),
                            state
                        });
                    }
                }
            }
            if (stopping) {
                close_fd(cfd);
                break;
            }
            if (rejected) {
                metrics_.on_request_error();
                set_socket_timeout_ms(cfd, SO_SNDTIMEO, 100);
                send_json(cfd, 503,
                          format_openai_error_json("Too many concurrent connections",
                                                   "server_error", "server_overloaded"));
#ifdef _WIN32
                ::shutdown(cfd, SD_SEND);
                DWORD tv_ms = 20;
                ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv_ms), sizeof(tv_ms));
#else
                ::shutdown(cfd, SHUT_WR);
                timeval tv{0, 20000};
                ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
                static constexpr size_t kMaxOverloadDrainBytes = 4096;
                const auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
                size_t drained = 0;
                char drain[512];
                while (drained < kMaxOverloadDrainBytes &&
                       std::chrono::steady_clock::now() < drain_deadline) {
                    ssize_t nr = ::recv(cfd, drain, static_cast<int>(sizeof(drain)), 0);
                    if (nr <= 0) break;
                    drained += static_cast<size_t>(nr);
                }
                close_fd(cfd);
            }
        }
        } catch (...) {
            request_stop();
            join_client_threads();
            on_after_stop();
            throw;
        }
        close_listen_socket();
        on_request_stop();
        join_client_threads();
        on_after_stop();
    }

protected:
    template <typename ReqPtr>
    bool enqueue_request_or_reject(std::mutex& sched_mu,
                                   std::condition_variable& sched_cv,
                                   std::deque<ReqPtr>& pending,
                                   const std::atomic<bool>& stop_worker,
                                   socket_t fd,
                                   bool stream,
                                   const ReqPtr& st,
                                   ChatApiFormat api_fmt = ChatApiFormat::OpenAI) {
        {
            std::lock_guard<std::mutex> lk(sched_mu);
            if (!is_healthy() || stop_worker.load(std::memory_order_acquire)) {
                metrics_.on_request_error();
                std::string reason = !is_healthy() ? unhealthy_reason() : "server shutting down";
                const char* code = !is_healthy() ? "worker_unhealthy" : "service_unavailable";
                send_client_error(fd, stream, reason, 503, "server_error", code, api_fmt);
                return false;
            }
            metrics_.on_enqueue();
            pending.push_back(st);
        }
        sched_cv.notify_one();
        return true;
    }

    template <typename ReqPtr>
    void prune_cancelled_pending_locked(std::deque<ReqPtr>& pending) {
        for (auto it = pending.begin(); it != pending.end(); ) {
            if ((*it)->cancelled.load(std::memory_order_relaxed)) {
                metrics_.on_dequeue();
                (*it)->mark_done();
                it = pending.erase(it);
            } else {
                ++it;
            }
        }
    }

    template <typename ReqPtr>
    void drain_pending_requests(std::mutex& sched_mu,
                                std::deque<ReqPtr>& pending,
                                const std::string& reason,
                                int status,
                                const char* type,
                                const char* code) {
        std::lock_guard<std::mutex> lk(sched_mu);
        while (!pending.empty()) {
            auto req = pending.front();
            pending.pop_front();
            metrics_.on_dequeue();
            req->mark_done(reason, status, type, code);
        }
    }

    template <typename BodyFn, typename FatalFn>
    void run_worker_with_boundary(BodyFn&& body, FatalFn&& on_fatal) {
        try {
            body();
        } catch (const std::exception& e) {
            std::string reason = e.what();
            mark_unhealthy(reason);
            fprintf(stderr, "[warpgrid] FATAL worker exception: %s (marking /health unhealthy 503)\n",
                    reason.c_str());
            on_fatal(reason);
        } catch (...) {
            std::string reason = "unknown fatal worker exception";
            mark_unhealthy(reason);
            fprintf(stderr, "[warpgrid] FATAL worker exception: %s (marking /health unhealthy 503)\n",
                    reason.c_str());
            on_fatal(reason);
        }
    }

    void shutdown_worker_and_clients(std::atomic<bool>& stop_worker,
                                     std::condition_variable& sched_cv,
                                     std::thread& worker) {
        request_stop();
        stop_worker.store(true, std::memory_order_release);
        sched_cv.notify_all();
        if (worker.joinable()) worker.join();
        join_client_threads();
    }

    std::string dashboard_cors_headers() const {
        if (!dashboard_enabled_ || dashboard_cors_origin_.empty()) return "";
        if (dashboard_cors_origin_.find_first_of("\r\n") != std::string::npos) return "";
        return "Access-Control-Allow-Origin: " + dashboard_cors_origin_ + "\r\n"
               "Vary: Origin\r\n"
               "Access-Control-Allow-Headers: Authorization, Content-Type\r\n" +
               std::string(control_ctx_.enabled ? "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" : "Access-Control-Allow-Methods: GET, OPTIONS\r\n");
    }

    void record_request_telemetry(const RequestTelemetryInput& in) {
        double total_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - in.t_start).count();
        double gen_ms = std::max(0.0, total_ms - in.ttft_ms);
        double gen_tps = (in.completion_tokens > 1 && gen_ms > 0.0)
            ? ((in.completion_tokens - 1) * 1000.0 / gen_ms)
            : (total_ms > 0.0 ? (in.completion_tokens * 1000.0 / total_ms) : 0.0);
        double mean_a = in.spec_steps > 0
            ? static_cast<double>(in.spec_accepted + in.spec_steps) / static_cast<double>(in.spec_steps)
            : 0.0;

        RequestSpan sp;
        sp.req_id = in.req_id;
        sp.request_id = in.request_id.empty() && in.req_id > 0
            ? ("req-" + std::to_string(in.req_id))
            : in.request_id;
        sp.model = served_name_;
        sp.slot_id = in.slot_id;
        sp.prompt_tokens = in.prompt_tokens;
        sp.cached_tokens = in.cached_tokens;
        sp.completion_tokens = in.completion_tokens;
        sp.ttft_ms = in.ttft_ms;
        sp.total_ms = total_ms;
        sp.gen_tok_per_sec = gen_tps;
        sp.spec_mean_a = mean_a;
        sp.dflash2_active = in.used_dflash2;
        sp.finish_reason = in.cancelled ? "cancelled" : in.finish_reason;
        sp.cancelled = in.cancelled;
        sp.error = in.error;
        sp.start_unix_ns = in.start_unix_ns;
        sp.end_unix_ns = now_unix_ns();

        metrics_.on_request_complete(sp, in.spec_steps, in.spec_drafted, in.spec_accepted);
        otlp_.emit(sp);
        const char* spec_lbl = in.spec_steps > 0 ? (in.used_dflash2 ? "df2" : "dspark") : "off";
        fprintf(stderr,
                "[warpgrid] req slot=%d prompt=%d cached=%d gen=%d ttft=%.1fms tps=%.2f spec=%s(mean_a=%.2f) temp=%.2f finish=%s\n",
                in.slot_id, in.prompt_tokens, in.cached_tokens, in.completion_tokens,
                in.ttft_ms, gen_tps, spec_lbl, mean_a, in.temperature, sp.finish_reason.c_str());
    }

    void handle_client(socket_t fd) {
        const int rcv_timeout = read_timeout_ms_.load(std::memory_order_relaxed);
        const int snd_timeout = write_timeout_ms_.load(std::memory_order_relaxed);
        if (rcv_timeout > 0) {
            set_socket_timeout_ms(fd, SO_RCVTIMEO, rcv_timeout);
        }
        if (snd_timeout > 0) {
            set_socket_timeout_ms(fd, SO_SNDTIMEO, snd_timeout);
        }

        std::string buf;
        char tmp[4096];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        size_t expected_total = 0;
        std::string method, path, query;

        while (true) {
            size_t to_read = sizeof(tmp);
            if (header_end != std::string::npos) {
                if (buf.size() >= expected_total) break;
                to_read = std::min<size_t>(sizeof(tmp), expected_total - buf.size());
            }
            ssize_t n = ::recv(fd, tmp, static_cast<int>(to_read), 0);
            if (n < 0) {
#ifndef _WIN32
                if (errno == EINTR) {
                    if (stop_requested_.load(std::memory_order_acquire)) break;
                    continue;
                }
#endif
                break;
            }
            if (n == 0) break;
            const size_t prev_size = buf.size();
            buf.append(tmp, static_cast<size_t>(n));
            if (header_end == std::string::npos) {
                const size_t search_from = (prev_size >= 3) ? (prev_size - 3) : 0;
                header_end = buf.find("\r\n\r\n", search_from);
                if (header_end != std::string::npos) {
                    if (header_end > kMaxHttpHeaderBytes) {
                        metrics_.on_request_error();
                        send_json(fd, 431,
                                  format_openai_error_json("Request headers too large",
                                                           "invalid_request_error",
                                                           "request_header_fields_too_large"));
                        return;
                    }
                    std::string_view hdrs(buf.data(), header_end);
                    std::string_view req_line = hdrs.substr(0, hdrs.find("\r\n"));
                    bool valid_req_line = parse_request_line(req_line, method, path);
                    query = valid_req_line ? parse_request_query(req_line) : std::string();
                    if (!valid_req_line) {
                        metrics_.on_request_error();
                        send_json(fd, 400,
                                  format_openai_error_json("Malformed HTTP request line",
                                                           "invalid_request_error",
                                                           "bad_request"),
                                  dashboard_cors_headers());
                        return;
                    }
                    if (has_invalid_header_name_ows(hdrs)) {
                        metrics_.on_request_error();
                        send_json(fd, 400,
                                  format_openai_error_json("Invalid HTTP header name whitespace",
                                                           "invalid_request_error",
                                                           "invalid_header"),
                                  dashboard_cors_headers());
                        return;
                    }
                    if (!api_key_.empty()) {
                        bool is_pub =
                            is_public_endpoint(method, path) ||
                            is_dashboard_public_path(method, path, dashboard_enabled_);
                        if (!is_pub && !is_request_authorized(hdrs, api_key_)) {
                            const bool is_ant = (path == "/v1/messages" || path == "/v1/messages/count_tokens");
                            send_unauthorized(fd, dashboard_cors_headers(), is_ant);
                            return;
                        }
                    }
                    const auto cl_res = parse_content_length_strict(hdrs);
                    if (has_transfer_encoding(hdrs)) {
                        metrics_.on_request_error();
                        if (cl_res.status != ContentLengthStatus::Absent) {
                            send_json(fd, 400,
                                      format_openai_error_json("Conflicting Transfer-Encoding and Content-Length headers",
                                                               "invalid_request_error",
                                                               "invalid_framing"));
                        } else {
                            send_json(fd, 501,
                                      format_openai_error_json("Transfer-Encoding is not supported; use Content-Length",
                                                               "invalid_request_error",
                                                               "unsupported_transfer_encoding"));
                        }
                        return;
                    }
                    if (cl_res.status == ContentLengthStatus::Invalid ||
                        cl_res.status == ContentLengthStatus::Overflow) {
                        metrics_.on_request_error();
                        send_json(fd, 400,
                                  format_openai_error_json("Invalid Content-Length header",
                                                           "invalid_request_error",
                                                           "invalid_content_length"));
                        return;
                    }
                    content_len = (cl_res.status == ContentLengthStatus::Valid) ? cl_res.value : 0;
                    if (content_len > kMaxHttpBodyBytes) {
                        metrics_.on_request_error();
                        send_json(fd, 413,
                                  format_openai_error_json("Request body too large",
                                                           "invalid_request_error",
                                                           "content_too_large"));
                        return;
                    }
                    expected_total = header_end + 4 + content_len;
                    const ExpectStatus expect_st = parse_expect_header(hdrs);
                    if (expect_st == ExpectStatus::Unsupported) {
                        metrics_.on_request_error();
                        send_json(fd, 417,
                                  format_openai_error_json("Unsupported Expect header value",
                                                           "invalid_request_error",
                                                           "expectation_failed"),
                                  dashboard_cors_headers());
                        return;
                    }
                    if (expect_st == ExpectStatus::Continue100 &&
                        is_http_1_1_request_line(req_line) &&
                        buf.size() < expected_total) {
                        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n")) {
                            return;
                        }
                    }
                } else if (buf.size() >= kMaxHttpHeaderBytes + 4) {
                    metrics_.on_request_error();
                    send_json(fd, 431,
                              format_openai_error_json("Request headers too large",
                                                       "invalid_request_error",
                                                       "request_header_fields_too_large"));
                    return;
                }
            }
            if (header_end != std::string::npos && buf.size() >= expected_total) break;
        }
        if (header_end == std::string::npos || buf.size() < expected_total) return;

        std::string body = buf.substr(header_end + 4, content_len);

        const std::string cors = dashboard_cors_headers();
        const std::string_view hdrs_view(buf.data(), header_end);
        if (dashboard_enabled_ && !dashboard_cors_origin_.empty() && method == "OPTIONS" &&
            (path == "/status" || path == "/metrics" || path == "/health" || path == "/v1/models" ||
             path == "/api/models/local" || path == "/api/config" ||
             path == "/api/control/preview" || path == "/api/control/launch")) {
            send_text(fd, 204, "text/plain", "", cors);
        } else if (dashboard_enabled_ && method == "GET" && (path == "/dashboard" || path == "/")) {
            send_text(fd, 200, "text/html; charset=utf-8", kDashboardHtml);
        } else if (dashboard_enabled_ && method == "GET" && path == "/api/models/local") {
            {
                std::lock_guard<std::mutex> lk(control_mu_);
                if (!control_ctx_.enabled) {
                    send_json(fd, 403, format_openai_error_json("control plane is disabled", "permission_error", "control_disabled"), cors);
                    return;
                }
            }
            std::string sec_err;
            if (!is_control_request_safe(fd, hdrs_view, !api_key_.empty(), sec_err)) {
                send_json(fd, 403, format_openai_error_json(sec_err, "permission_error", "control_forbidden"), cors);
            } else {
                ControlPlaneContext ctx_copy;
                {
                    std::lock_guard<std::mutex> lk(control_mu_);
                    ctx_copy = control_ctx_;
                }
                auto models = scan_local_models(ctx_copy.models_dirs, ctx_copy.active_model_path);
                send_json(fd, 200, local_models_to_json(ctx_copy.models_dirs, models), cors);
            }
        } else if (dashboard_enabled_ && method == "GET" && path == "/api/config") {
            {
                std::lock_guard<std::mutex> lk(control_mu_);
                if (!control_ctx_.enabled) {
                    send_json(fd, 403, format_openai_error_json("control plane is disabled", "permission_error", "control_disabled"), cors);
                    return;
                }
            }
            std::string sec_err;
            if (!is_control_request_safe(fd, hdrs_view, !api_key_.empty(), sec_err)) {
                send_json(fd, 403, format_openai_error_json(sec_err, "permission_error", "control_forbidden"), cors);
            } else {
                ControlPlaneContext ctx_copy;
                {
                    std::lock_guard<std::mutex> lk(control_mu_);
                    ctx_copy = control_ctx_;
                }
                auto rec = compute_control_recommendation(ctx_copy.active_model_path, ctx_copy.current.ssd_cache_dir);
                auto argv = build_launch_argv(ctx_copy.exe_path, ctx_copy.active_model_path,
                                              ctx_copy.current, ctx_copy.port, ctx_copy.dashboard_enabled,
                                              ctx_copy.models_dirs, ctx_copy.preserve);
                send_json(fd, 200, control_recommendation_to_json(ctx_copy, rec, format_argv_preview(argv)), cors);
            }
        } else if (dashboard_enabled_ && method == "POST" && path == "/api/control/preview") {
            {
                std::lock_guard<std::mutex> lk(control_mu_);
                if (!control_ctx_.enabled) {
                    send_json(fd, 403, format_openai_error_json("control plane is disabled", "permission_error", "control_disabled"), cors);
                    return;
                }
            }
            std::string sec_err;
            if (!is_control_request_safe(fd, hdrs_view, !api_key_.empty(), sec_err)) {
                send_json(fd, 403, format_openai_error_json(sec_err, "permission_error", "control_forbidden"), cors);
            } else {
                ControlPlaneContext ctx_copy;
                {
                    std::lock_guard<std::mutex> lk(control_mu_);
                    ctx_copy = control_ctx_;
                }
                std::string raw_model;
                ControlConfig req_cfg = ctx_copy.current;
                std::string parse_err, canon_model, valid_ssd;
                if (!parse_control_request_json(body, raw_model, req_cfg, parse_err)) {
                    send_json(fd, 400, format_openai_error_json(parse_err, "invalid_request_error", "invalid_control_config"), cors);
                } else if (!validate_model_path_in_roots(raw_model, ctx_copy.models_dirs, ctx_copy.active_model_path, canon_model, parse_err)) {
                    send_json(fd, 400, format_openai_error_json(parse_err, "invalid_request_error", "invalid_model_path"), cors);
                } else if (!validate_ssd_cache_spec(req_cfg.ssd_cache_dir, ctx_copy.preserve.startup_ssd_cache_spec,
                                                    ctx_copy.models_dirs, valid_ssd, parse_err)) {
                    send_json(fd, 400, format_openai_error_json(parse_err, "invalid_request_error", "invalid_ssd_cache"), cors);
                } else {
                    req_cfg.ssd_cache_dir = valid_ssd;
                    auto rec = compute_control_recommendation(canon_model, valid_ssd);
                    ControlConfig effective = resolve_effective_launch_config(req_cfg, valid_ssd);
                    auto argv = build_launch_argv(ctx_copy.exe_path, canon_model, effective,
                                                  ctx_copy.port, ctx_copy.dashboard_enabled,
                                                  ctx_copy.models_dirs, ctx_copy.preserve);
                    ControlPlaneContext preview_ctx = ctx_copy;
                    preview_ctx.current = effective;
                    send_json(fd, 200, control_recommendation_to_json(preview_ctx, rec, format_argv_preview(argv)), cors);
                }
            }
        } else if (dashboard_enabled_ && method == "POST" && path == "/api/control/launch") {
            std::string sec_err;
            if (!is_control_request_safe(fd, hdrs_view, !api_key_.empty(), sec_err)) {
                send_json(fd, 403, format_openai_error_json(sec_err, "permission_error", "control_forbidden"), cors);
            } else {
                ControlPlaneContext ctx_copy;
                bool already_relaunching = false;
                {
                    std::lock_guard<std::mutex> lk(control_mu_);
                    ctx_copy = control_ctx_;
                    already_relaunching = relaunch_triggered_;
                }
                if (!ctx_copy.enabled) {
                    send_json(fd, 403, format_openai_error_json("control plane launch is disabled on this server", "permission_error", "control_disabled"), cors);
                } else if (already_relaunching) {
                    send_json(fd, 409, format_openai_error_json("relaunch already in progress", "conflict_error", "relaunch_in_progress"), cors);
                } else {
                    std::string raw_model;
                    ControlConfig req_cfg = ctx_copy.current;
                    std::string parse_err, canon_model, valid_ssd;
                    if (!parse_control_request_json(body, raw_model, req_cfg, parse_err)) {
                        send_json(fd, 400, format_openai_error_json(parse_err, "invalid_request_error", "invalid_control_config"), cors);
                    } else if (!validate_model_path_in_roots(raw_model, ctx_copy.models_dirs, ctx_copy.active_model_path, canon_model, parse_err)) {
                        send_json(fd, 400, format_openai_error_json(parse_err, "invalid_request_error", "invalid_model_path"), cors);
                    } else if (!validate_ssd_cache_spec(req_cfg.ssd_cache_dir, ctx_copy.preserve.startup_ssd_cache_spec,
                                                        ctx_copy.models_dirs, valid_ssd, parse_err)) {
                        send_json(fd, 400, format_openai_error_json(parse_err, "invalid_request_error", "invalid_ssd_cache"), cors);
#if !defined(WARPGRID_VULKAN)
                    } else if (req_cfg.use_vulkan) {
                        send_json(fd, 400, format_openai_error_json(
                            "Vulkan backend not available in this build (compiled without WARPGRID_VULKAN)",
                            "invalid_request_error", "backend_unavailable"), cors);
#endif
                    } else {
                        ControlConfig launch_cfg = resolve_effective_launch_config(req_cfg, valid_ssd);
                        auto argv = build_launch_argv(ctx_copy.exe_path, canon_model, launch_cfg,
                                                      ctx_copy.port, ctx_copy.dashboard_enabled,
                                                      ctx_copy.models_dirs, ctx_copy.preserve);
                        bool committed = false;
                        {
                            std::lock_guard<std::mutex> lk(control_mu_);
                            if (!relaunch_triggered_) {
                                relaunch_triggered_ = true;
                                pending_relaunch_argv_ = argv;
                                committed = true;
                            }
                        }
                        if (!committed) {
                            send_json(fd, 409, format_openai_error_json("relaunch already in progress", "conflict_error", "relaunch_in_progress"), cors);
                        } else {
                            std::string resp = "{\"status\":\"relaunching\",\"mode\":" + json::escape_str(launch_cfg.mode) +
                                               ",\"model\":" + json::escape_str(canon_model) +
                                               ",\"command_preview\":" + json::escape_str(format_argv_preview(argv)) + "}";
                            send_json(fd, 202, resp, cors);
#ifdef _WIN32
                            ::shutdown(fd, SD_SEND);
#else
                            ::shutdown(fd, SHUT_WR);
#endif
                            request_stop();
                        }
                    }
                }
            }
        } else if (method == "GET" && path == "/health") {
            if (is_healthy()) {
                send_json(fd, 200, format_health_json(), cors);
            } else {
                send_json(fd, 503, format_health_json(false, unhealthy_reason()), cors);
            }
        } else if (method == "GET" && path == "/status") {
            send_json(fd, 200, metrics_.format_status_json(), cors);
        } else if (method == "GET" && path == "/metrics") {
            send_text(fd, 200, "text/plain; version=0.0.4; charset=utf-8", metrics_.format_prometheus(), cors);
        } else if (method == "GET" && path == "/reap_profile") {
            handle_reap_profile(fd, parse_reap_reset_query(query), cors);
        } else if (method == "GET" && path == "/v1/models") {
            if (is_draining()) {
                metrics_.on_request_error();
                send_json(fd, 503,
                          format_openai_error_json(unhealthy_reason(), "server_error", "server_draining"),
                          cors);
            } else {
                send_json(fd, 200,
                          "{\"object\":\"list\",\"data\":[{\"id\":" + json::escape_str(served_name_) + ",\"object\":\"model\"}]}",
                          cors);
            }
        } else if (method == "POST" && (path == "/tokenize" || path == "/v1/tokenize")) {
            if (is_draining()) {
                metrics_.on_request_error();
                send_json(fd, 503,
                          format_openai_error_json(unhealthy_reason(), "server_error", "server_draining"),
                          cors);
            } else {
                try {
                    auto req = json::parse(body);
                    handle_tokenize(fd, req, cors);
                } catch (const std::exception& e) {
                    metrics_.on_request_error();
                    fprintf(stderr, "[warpgrid] req_error 400 %s\n", e.what());
                    send_json(fd, 400,
                              format_openai_error_json(e.what(), "invalid_request_error", "invalid_json"),
                              cors);
                }
            }
        } else if (method == "POST" && path == "/v1/chat/completions") {
            if (!is_healthy()) {
                metrics_.on_request_error();
                const char* code = is_draining() ? "server_draining" : "worker_unhealthy";
                send_json(fd, 503,
                          format_openai_error_json(unhealthy_reason(), "server_error", code),
                          cors);
            } else {
                try {
                    auto req = json::parse(body);
                    handle_chat(fd, req);
                } catch (const std::exception& e) {
                    metrics_.on_request_error();
                    fprintf(stderr, "[warpgrid] req_error 400 %s\n", e.what());
                    send_json(fd, 400,
                              format_openai_error_json(e.what(), "invalid_request_error", "invalid_json"),
                              cors);
                }
            }
        } else if (method == "POST" && path == "/v1/messages") {
            if (!is_healthy()) {
                metrics_.on_request_error();
                send_json(fd, 503,
                          format_anthropic_error_json("overloaded_error", unhealthy_reason()),
                          cors);
            } else {
                try {
                    auto req = json::parse(body);
                    handle_anthropic_messages(fd, req, cors);
                } catch (const std::exception& e) {
                    metrics_.on_request_error();
                    fprintf(stderr, "[warpgrid] req_error 400 %s\n", e.what());
                    send_json(fd, 400,
                              format_anthropic_error_json("invalid_request_error", e.what()),
                              cors);
                }
            }
        } else if (method == "POST" && path == "/v1/messages/count_tokens") {
            if (is_draining()) {
                metrics_.on_request_error();
                send_json(fd, 503,
                          format_anthropic_error_json("overloaded_error", unhealthy_reason()),
                          cors);
            } else {
                try {
                    auto req = json::parse(body);
                    handle_anthropic_count_tokens(fd, req, cors);
                } catch (const std::exception& e) {
                    metrics_.on_request_error();
                    fprintf(stderr, "[warpgrid] req_error 400 %s\n", e.what());
                    send_json(fd, 400,
                              format_anthropic_error_json("invalid_request_error", e.what()),
                              cors);
                }
            }
        } else if (method == "POST" && path == "/v1/completions") {
            if (!is_healthy()) {
                metrics_.on_request_error();
                const char* code = is_draining() ? "server_draining" : "worker_unhealthy";
                send_json(fd, 503,
                          format_openai_error_json(unhealthy_reason(), "server_error", code),
                          cors);
            } else {
                try {
                    auto req = json::parse(body);
                    handle_completion(fd, req);
                } catch (const std::exception& e) {
                    metrics_.on_request_error();
                    fprintf(stderr, "[warpgrid] req_error 400 %s\n", e.what());
                    send_json(fd, 400,
                              format_openai_error_json(e.what(), "invalid_request_error", "invalid_json"),
                              cors);
                }
            }
        } else {
            send_json(fd, 404,
                      format_openai_error_json("not found", "invalid_request_error", "not_found"),
                      cors);
        }
    }

    void handle_tokenize_with_tokenizer(
        socket_t fd,
        const Tokenizer& tok,
        int max_seq_len,
        const json::Value& req,
        const std::string& cors,
        const std::function<bool(const json::Value&, std::vector<int32_t>&, std::string&)>& encode_chat_fn) {
        if (!req.is_object()) {
            metrics_.on_request_error();
            send_json(fd, 400,
                      format_openai_error_json("Request body must be a JSON object",
                                               "invalid_request_error", "invalid_request"),
                      cors);
            return;
        }
        const bool has_prompt = req.contains("prompt") && req["prompt"].type != json::Value::Null;
        const bool has_text = req.contains("text") && req["text"].type != json::Value::Null;
        const bool has_messages = req.contains("messages") && req["messages"].type != json::Value::Null;
        const int mode_count = (has_prompt ? 1 : 0) + (has_text ? 1 : 0) + (has_messages ? 1 : 0);
        if (mode_count != 1) {
            metrics_.on_request_error();
            send_json(fd, 400,
                      format_openai_error_json("Provide exactly one of 'prompt', 'text', or 'messages'",
                                               "invalid_request_error", "invalid_request"),
                      cors);
            return;
        }
        bool add_special_tokens = true;
        if (req.contains("add_special_tokens") && req["add_special_tokens"].type != json::Value::Null) {
            if (!req["add_special_tokens"].is_bool()) {
                metrics_.on_request_error();
                send_json(fd, 400,
                          format_openai_error_json("'add_special_tokens' must be a boolean",
                                                   "invalid_request_error", "invalid_request"),
                          cors);
                return;
            }
            add_special_tokens = req["add_special_tokens"].as_bool(true);
        }
        bool return_token_strs = false;
        if (req.contains("return_token_strs") && req["return_token_strs"].type != json::Value::Null) {
            if (!req["return_token_strs"].is_bool()) {
                metrics_.on_request_error();
                send_json(fd, 400,
                          format_openai_error_json("'return_token_strs' must be a boolean",
                                                   "invalid_request_error", "invalid_request"),
                          cors);
                return;
            }
            return_token_strs = req["return_token_strs"].as_bool(false);
        }

        std::vector<int32_t> tokens;
        if (has_prompt || has_text) {
            const char* key = has_prompt ? "prompt" : "text";
            if (!req[key].is_string()) {
                metrics_.on_request_error();
                send_json(fd, 400,
                          format_openai_error_json(std::string("'") + key + "' must be a string",
                                                   "invalid_request_error", "invalid_request"),
                          cors);
                return;
            }
            tokens = tok.encode(req[key].as_str(), add_special_tokens);
        } else {
            if (!req["messages"].is_array() || req["messages"].arr.empty()) {
                metrics_.on_request_error();
                send_json(fd, 400,
                          format_openai_error_json("'messages' must be a non-empty array",
                                                   "invalid_request_error", "invalid_request"),
                          cors);
                return;
            }
            if (req.contains("enable_thinking") && req["enable_thinking"].type != json::Value::Null &&
                !req["enable_thinking"].is_bool()) {
                metrics_.on_request_error();
                send_json(fd, 400,
                          format_openai_error_json("'enable_thinking' must be a boolean",
                                                   "invalid_request_error", "invalid_request"),
                          cors);
                return;
            }
            if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].type != json::Value::Null &&
                !req["chat_template_kwargs"].is_object()) {
                metrics_.on_request_error();
                send_json(fd, 400,
                          format_openai_error_json("'chat_template_kwargs' must be an object",
                                                   "invalid_request_error", "invalid_request"),
                          cors);
                return;
            }
            std::string chat_err;
            bool ok = false;
            if (req.contains("enable_thinking") && req["enable_thinking"].is_bool() &&
                (!req.contains("chat_template_kwargs") || !req["chat_template_kwargs"].is_object() ||
                 !req["chat_template_kwargs"].contains("enable_thinking"))) {
                json::Value chat_req = req;
                if (!chat_req.contains("chat_template_kwargs") || !chat_req["chat_template_kwargs"].is_object()) {
                    chat_req["chat_template_kwargs"].type = json::Value::Object;
                    chat_req["chat_template_kwargs"].obj.clear();
                }
                chat_req["chat_template_kwargs"]["enable_thinking"] = req["enable_thinking"];
                ok = encode_chat_fn(chat_req, tokens, chat_err);
            } else {
                ok = encode_chat_fn(req, tokens, chat_err);
            }
            if (!ok) {
                metrics_.on_request_error();
                send_json(fd, 400,
                          format_openai_error_json(chat_err.empty() ? "invalid chat request" : chat_err,
                                                   "invalid_request_error", "invalid_request"),
                          cors);
                return;
            }
        }

        std::string out = "{\"count\":" + std::to_string(tokens.size()) +
                          ",\"max_model_len\":" + std::to_string(max_seq_len) +
                          ",\"tokens\":[";
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += std::to_string(tokens[i]);
        }
        out.push_back(']');
        if (return_token_strs) {
            out += ",\"token_strs\":[";
            for (size_t i = 0; i < tokens.size(); ++i) {
                if (i > 0) out.push_back(',');
                out += json::escape_str(sanitize_utf8_for_json(tok.decode_token(tokens[i], false)));
            }
            out.push_back(']');
        }
        out.push_back('}');
        send_json(fd, 200, out, cors);
    }

    void handle_anthropic_count_tokens_with_tokenizer(
        socket_t fd,
        const json::Value& req,
        const std::string& cors,
        const std::function<bool(const json::Value&, std::vector<int32_t>&, std::string&)>& encode_chat_fn) {
        json::Value openai_req;
        std::string err;
        if (!translate_anthropic_messages_request(req, openai_req, err, false)) {
            metrics_.on_request_error();
            send_json(fd, 400, format_anthropic_error_json("invalid_request_error", err), cors);
            return;
        }
        std::vector<int32_t> tokens;
        if (!encode_chat_fn(openai_req, tokens, err)) {
            metrics_.on_request_error();
            send_json(fd, 400,
                      format_anthropic_error_json("invalid_request_error", err.empty() ? "invalid chat request" : err),
                      cors);
            return;
        }
        send_json(fd, 200, "{\"input_tokens\":" + std::to_string(tokens.size()) + "}", cors);
    }

    virtual void handle_chat(socket_t fd, const json::Value& req) = 0;
    virtual void handle_anthropic_messages(socket_t fd, const json::Value& req, const std::string& cors) {
        (void)req;
        send_json(fd, 404, format_anthropic_error_json("not_found_error", "messages endpoint not supported"), cors);
    }
    virtual void handle_anthropic_count_tokens(socket_t fd, const json::Value& req, const std::string& cors) {
        (void)req;
        send_json(fd, 404, format_anthropic_error_json("not_found_error", "count_tokens endpoint not supported"), cors);
    }
    virtual void handle_completion(socket_t fd, const json::Value& req) {
        (void)req;
        send_json(fd, 404, "{\"error\":\"not found\"}");
    }
    virtual void handle_tokenize(socket_t fd, const json::Value& req, const std::string& cors) {
        (void)req;
        send_json(fd, 501,
                  format_openai_error_json("tokenize endpoint not supported",
                                           "server_error", "not_implemented"),
                  cors);
    }
    virtual void handle_reap_profile(socket_t fd, bool reset, const std::string& cors) {
        (void)reset;
        send_json(fd, 404, "{\"error\":\"reap profiling not enabled\"}", cors);
    }
    virtual void on_before_start() {}
    virtual void on_request_stop() {}
    virtual void on_after_stop() {}
    virtual void log_listening() const = 0;
};

inline std::function<bool(ExpertPoolStatusSnapshot&)> make_expert_pool_status_sampler(const ExpertPoolClient* client) {
    if (!client) return {};
    return [client](ExpertPoolStatusSnapshot& out) -> bool {
        const auto snap = client->snapshot_telemetry();
        out.online_peers = snap.totals.online_peers;
        out.degraded_peers = snap.totals.degraded_peers;
        out.offline_peers = snap.totals.offline_peers;
        out.total_peers = snap.totals.total_peers;
        out.peers_gpu_mem_used_bytes = snap.totals.cluster_gpu_mem_used_bytes;
        out.peers_gpu_mem_total_bytes = snap.totals.cluster_gpu_mem_total_bytes;
        out.cluster_bw_gbps = snap.totals.cluster_bw_gbps;
        out.remote_hits = snap.totals.remote_hits;
        out.local_fallbacks = snap.totals.local_fallbacks;
        out.timeouts = snap.totals.timeouts;
        out.reconnects = snap.totals.reconnects;
        out.late_replies_dropped = snap.totals.late_replies_dropped;
        out.exposed_wait_ms_ema = snap.totals.exposed_wait_ms_ema;
        out.wire_quant_mode = snap.totals.wire_quant_mode;
        out.wire_bytes_raw = snap.totals.wire_bytes_raw;
        out.wire_bytes_sent = snap.totals.wire_bytes_sent;
        out.udp_fec_frames_sent = snap.totals.udp_fec_frames_sent;
        out.udp_fec_frames_recv = snap.totals.udp_fec_frames_recv;
        out.udp_fec_recoveries = snap.totals.udp_fec_recoveries;
        out.udp_fec_tcp_fallbacks = snap.totals.udp_fec_tcp_fallbacks;
        out.hedge_sends = snap.totals.hedge_sends;
        out.hedge_wins = snap.totals.hedge_wins;
        out.hedge_dedup_drops = snap.totals.hedge_dedup_drops;
        out.primary_rtt_ema_ms = snap.totals.primary_rtt_ema_ms;
        out.hedge_rtt_ema_ms = snap.totals.hedge_rtt_ema_ms;
        out.peers.reserve(snap.peers.size());
        for (const auto& p : snap.peers) {
            ExpertPoolStatusNode n;
            n.address = p.address;
            n.role = p.role;
            n.backend = expert_pool_backend_name(p.backend_id);
            n.status = expert_pool_node_status_name(p.status);
            n.layer_start = p.layer_start;
            n.layer_end = p.layer_end;
            n.gpu_mem_used_bytes = p.gpu_mem_used_bytes;
            n.gpu_mem_total_bytes = p.gpu_mem_total_bytes;
            n.bw_gbps = p.bw_gbps;
            n.remote_hits = p.remote_hits;
            n.local_fallbacks = p.local_fallbacks;
            n.timeouts = p.timeouts;
            n.reconnects = p.reconnects;
            n.late_replies_dropped = p.late_replies_dropped;
            n.exposed_wait_ms_ema = p.exposed_wait_ms_ema;
            out.peers.push_back(std::move(n));
        }
        return out.total_peers > 0;
    };
}

inline void HttpServerBase::set_expert_pool_client(const ExpertPoolClient* client) {
    metrics_.set_expert_pool_sampler(make_expert_pool_status_sampler(client));
}

inline std::function<bool(PipelineParallelStatusSnapshot&)> make_pipeline_parallel_status_sampler(
    const PpComm* comm, const PpWanTelemetry* wan_telem = nullptr) {
    if (!comm) return {};
    return [comm, wan_telem](PipelineParallelStatusSnapshot& out) -> bool {
        if (!comm->config().enabled()) return false;
        const auto snap = comm->snapshot_telemetry();
        out.split_mode = snap.totals.split_mode;
        out.stage_count = snap.totals.stage_count;
        out.ready_stages = snap.totals.ready_stages;
        out.fallback_stages = snap.totals.fallback_stages;
        out.total_layers = snap.totals.total_layers;
        out.cluster_gpu_mem_used_bytes = snap.totals.cluster_gpu_mem_used_bytes;
        out.cluster_gpu_mem_total_bytes = snap.totals.cluster_gpu_mem_total_bytes;
        out.total_handoffs = snap.totals.total_handoffs;
        out.activations_sent = snap.totals.activations_sent;
        out.activations_recv = snap.totals.activations_recv;
        out.total_bytes_tx = snap.totals.total_bytes_tx;
        out.total_bytes_rx = snap.totals.total_bytes_rx;
        out.total_fallbacks = snap.totals.total_fallbacks;
        out.stage_rtt_ema_ms = snap.totals.stage_rtt_ema_ms;
        if (wan_telem) {
            const auto ws = wan_telem->snapshot();
            out.pp_spec_rounds = ws.pp_spec_rounds;
            out.pp_spec_drafted = ws.pp_spec_drafted;
            out.pp_spec_accepted = ws.pp_spec_accepted;
            out.pp_spec_rtt_amortization = ws.pp_spec_rtt_amortization;
            out.pp_microbatch_steps = ws.pp_microbatch_steps;
            out.pp_microbatch_overlap_ms = ws.pp_microbatch_overlap_ms;
        }
        out.wire_quant_mode = snap.totals.wire_quant_mode;
        out.wire_bytes_raw = snap.totals.wire_bytes_raw;
        out.wire_bytes_sent = snap.totals.wire_bytes_sent;
        out.hedge_sends = snap.totals.hedge_sends;
        out.hedge_wins = snap.totals.hedge_wins;
        out.hedge_dedup_drops = snap.totals.hedge_dedup_drops;
        out.primary_rtt_ema_ms = snap.totals.primary_rtt_ema_ms;
        out.hedge_rtt_ema_ms = snap.totals.hedge_rtt_ema_ms;
        out.udp_fec_frames_sent = snap.totals.udp_fec_frames_sent;
        out.udp_fec_frames_recv = snap.totals.udp_fec_frames_recv;
        out.udp_fec_recoveries = snap.totals.udp_fec_recoveries;
        out.udp_fec_tcp_fallbacks = snap.totals.udp_fec_tcp_fallbacks;
        out.nodes.reserve(snap.nodes.size());
        for (const auto& s : snap.nodes) {
            PipelineParallelStatusNode n;
            n.rank = s.rank;
            n.role = s.role;
            n.endpoint = s.endpoint;
            n.backend = s.backend;
            n.layer_start = s.layer_start;
            n.layer_end = s.layer_end;
            n.layer_count = s.layer_count;
            n.tp_size = s.tp_size;
            n.status = s.status;
            n.gpu_mem_used_bytes = s.gpu_mem_used_bytes;
            n.gpu_mem_total_bytes = s.gpu_mem_total_bytes;
            n.handoffs = s.handoffs;
            n.bytes_tx = s.bytes_tx;
            n.bytes_rx = s.bytes_rx;
            n.rtt_ema_ms = s.rtt_ema_ms;
            n.fallbacks = s.fallbacks;
            out.nodes.push_back(std::move(n));
        }
        return out.stage_count > 0;
    };
}

inline void HttpServerBase::set_pipeline_parallel_comm(const PpComm* comm, const PpWanTelemetry* wan_telem) {
    metrics_.set_pipeline_parallel_sampler(make_pipeline_parallel_status_sampler(comm, wan_telem));
}

namespace detail {
inline std::atomic<int>& shutdown_signal_slot() {
    static std::atomic<int> sig{0};
    return sig;
}
inline void shutdown_signal_handler(int signo) {
    shutdown_signal_slot().store(signo != 0 ? signo : SIGTERM, std::memory_order_relaxed);
}
}

inline int shutdown_signal_received() {
    return detail::shutdown_signal_slot().load(std::memory_order_acquire);
}

inline void reset_shutdown_signal() {
    detail::shutdown_signal_slot().store(0, std::memory_order_release);
}

inline void trigger_shutdown_signal_for_test(int signo) {
    detail::shutdown_signal_slot().store(signo, std::memory_order_release);
}

inline void install_shutdown_signal_handlers() {
    std::signal(SIGTERM, detail::shutdown_signal_handler);
    std::signal(SIGINT, detail::shutdown_signal_handler);
}

class SignalShutdownGuard {
    HttpServerBase& server_;
    std::atomic<bool> done_{false};
    std::thread watcher_;

public:
    explicit SignalShutdownGuard(HttpServerBase& server) : server_(server) {
        install_shutdown_signal_handlers();
        watcher_ = std::thread([this]() {
            while (!done_.load(std::memory_order_acquire)) {
                int sig = shutdown_signal_received();
                if (sig != 0) {
                    const char* name = (sig == SIGINT) ? "SIGINT" : "SIGTERM";
                    fprintf(stderr, "[warpgrid] Received %s — draining (/health -> 503) and shutting down...\n", name);
                    fflush(stderr);
                    server_.request_graceful_shutdown(std::string("server draining (") + name + ")");
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        });
    }

    ~SignalShutdownGuard() {
        done_.store(true, std::memory_order_release);
        if (watcher_.joinable()) watcher_.join();
    }
};

// Shared UTF-8-safe incremental SSE delta writer + keepalive tracker.
struct SseDeltaEmitter {
    socket_t fd;
    const std::string& served_name;
    bool stream;
    int keepalive_interval_ms = kSseKeepaliveIntervalMs;
    AnthropicSseEmitter* anthropic = nullptr;
    std::chrono::steady_clock::time_point last_write = std::chrono::steady_clock::now();

    bool send_delta(const std::string& field, const std::string& text,
                    const json::Value* logprobs = nullptr) {
        if (!stream || text.empty()) return true;
        last_write = std::chrono::steady_clock::now();
        if (anthropic != nullptr) {
            if (field == "reasoning") return anthropic->push_thinking(text);
            return anthropic->push_text(text);
        }
        return HttpServerBase::send_sse_delta(fd, served_name, field, text, logprobs);
    }

    bool push_utf8(const std::string& field, std::string& pending,
                   const std::string& piece, std::string& full_buf,
                   const json::Value* logprobs = nullptr) {
        if (piece.empty()) return true;
        pending += piece;
        std::string ready = extract_complete_utf8_prefix(pending);
        if (ready.empty()) return true;
        full_buf += ready;
        return send_delta(field, ready, logprobs);
    }

    bool flush_utf8(const std::string& field, std::string& pending, std::string& full_buf,
                    const json::Value* logprobs = nullptr) {
        if (pending.empty()) return true;
        // A field boundary ends the sequence even if this field resumes later.
        full_buf += HttpServerBase::sanitize_utf8_for_json(pending);
        bool ok = send_delta(field, pending, logprobs);
        pending.clear();
        return ok;
    }

    bool send_tool_call(const json::Value& tc, size_t index) {
        if (!stream) return true;
        last_write = std::chrono::steady_clock::now();
        if (anthropic != nullptr) {
            return anthropic->emit_tool_use(tc);
        }
        return HttpServerBase::send_sse_tool_call(fd, served_name, tc, index);
    }

    bool send_tool_call_delta(size_t index, const std::string& id,
                              const std::string& name, const std::string& args_delta) {
        if (!stream) return true;
        last_write = std::chrono::steady_clock::now();
        if (anthropic != nullptr) {
            if (!id.empty() && !anthropic->start_tool_use(id, name)) return false;
            if (!args_delta.empty() && !anthropic->push_tool_json_delta(args_delta)) return false;
            return true;
        }
        return HttpServerBase::send_sse_tool_call_delta(fd, served_name, index, id, name, args_delta);
    }

    bool maybe_keepalive() {
        auto now = std::chrono::steady_clock::now();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_write).count();
        if (elapsed_ms < keepalive_interval_ms) return true;
        if (is_socket_write_broken(fd)) return false;
        last_write = now;
        if (stream && !HttpServerBase::send_all(fd, kSseKeepaliveFrame)) return false;
        return true;
    }
};

static constexpr size_t kMaxStopSequences = 4;

// Parse OpenAI `stop` parameter: absent/null, a single string, or an array of up to 4 strings.
// Empty strings are ignored. Returns false with an error message on invalid type or >4 entries.
inline bool parse_stop_sequences(const json::Value& req,
                                 std::vector<std::string>& out,
                                 std::string& err_out,
                                 size_t max_stops = kMaxStopSequences) {
    out.clear();
    err_out.clear();
    if (!req.contains("stop")) return true;
    const json::Value& v = req["stop"];
    if (v.is_null()) return true;
    if (v.is_string()) {
        if (!v.as_str().empty()) out.push_back(v.as_str());
        return true;
    }
    if (v.is_array()) {
        if (v.arr.size() > max_stops) {
            err_out = "'stop' array must have at most " + std::to_string(max_stops) + " items";
            return false;
        }
        for (const auto& item : v.arr) {
            if (!item.is_string()) {
                err_out = "'stop' array elements must be strings";
                return false;
            }
            const std::string& s = item.as_str();
            if (!s.empty() && std::find(out.begin(), out.end(), s) == out.end()) {
                out.push_back(s);
            }
        }
        return true;
    }
    err_out = "'stop' must be a string, an array of up to " + std::to_string(max_stops) + " strings, or null";
    return false;
}

// Streaming & non-streaming OpenAI stop-sequence matcher.
// Holds back only the shortest suffix that could still complete a stop sequence,
// emits safe prefix bytes immediately for low-latency SSE, and strips the matched
// stop sequence (plus any trailing bytes in the triggering piece) on match.
class StopSequenceMatcher {
    std::vector<std::string> stops_;
    std::string pending_;
    std::string matched_stop_;
    bool matched_ = false;

public:
    StopSequenceMatcher() = default;
    explicit StopSequenceMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {
        stops_.erase(std::remove_if(stops_.begin(), stops_.end(),
                                    [](const std::string& s) { return s.empty(); }),
                     stops_.end());
    }

    bool active() const { return !stops_.empty(); }
    bool matched() const { return matched_; }
    const std::string& matched_stop() const { return matched_stop_; }

    struct StepResult {
        std::string emit;
        bool matched = false;
    };

    StepResult push(std::string_view piece) {
        if (matched_) return {{}, true};
        if (stops_.empty()) return {std::string(piece), false};
        if (piece.empty()) return {{}, false};

        pending_.append(piece.data(), piece.size());

        size_t best_pos = std::string::npos;
        size_t best_idx = 0;
        for (size_t idx = 0; idx < stops_.size(); ++idx) {
            size_t pos = pending_.find(stops_[idx]);
            if (pos != std::string::npos && pos < best_pos) {
                best_pos = pos;
                best_idx = idx;
            }
        }
        if (best_pos != std::string::npos) {
            std::string out = pending_.substr(0, best_pos);
            pending_.clear();
            matched_stop_ = stops_[best_idx];
            matched_ = true;
            return {std::move(out), true};
        }

        size_t hold = 0;
        for (const auto& s : stops_) {
            size_t max_len = std::min(pending_.size(), s.size() - 1);
            for (size_t len = max_len; len > hold; --len) {
                if (pending_.compare(pending_.size() - len, len, s, 0, len) == 0) {
                    hold = len;
                    break;
                }
            }
        }

        size_t safe_len = pending_.size() - hold;
        if (safe_len == 0) return {{}, false};
        std::string out = pending_.substr(0, safe_len);
        pending_.erase(0, safe_len);
        return {std::move(out), false};
    }

    std::string flush() {
        std::string out;
        out.swap(pending_);
        return out;
    }
};

inline json::Value string_to_utf8_bytes_json(const std::string& s) {
    json::Value arr;
    arr.type = json::Value::Array;
    arr.arr.reserve(s.size());
    for (unsigned char c : s) {
        arr.arr.push_back(json::Value{json::Value::Number, false, static_cast<double>(c), ""});
    }
    return arr;
}

template <typename DecodeFn>
inline json::Value build_openai_logprobs_json(const std::vector<TokenLogprobEntry>& entries,
                                              DecodeFn&& decode_token) {
    json::Value content;
    content.type = json::Value::Array;
    for (const auto& e : entries) {
        const std::string raw_tok = decode_token(e.token_id);
        json::Value item;
        item["token"] = json::Value{json::Value::String, false, 0, HttpServerBase::sanitize_utf8_for_json(raw_tok)};
        item["logprob"] = json::Value{json::Value::Number, false, static_cast<double>(e.logprob)};
        item["bytes"] = string_to_utf8_bytes_json(raw_tok);
        json::Value top;
        top.type = json::Value::Array;
        for (const auto& kv : e.top) {
            const std::string raw_alt = decode_token(kv.first);
            json::Value t;
            t["token"] = json::Value{json::Value::String, false, 0, HttpServerBase::sanitize_utf8_for_json(raw_alt)};
            t["logprob"] = json::Value{json::Value::Number, false, static_cast<double>(kv.second)};
            t["bytes"] = string_to_utf8_bytes_json(raw_alt);
            top.arr.push_back(std::move(t));
        }
        item["top_logprobs"] = std::move(top);
        content.arr.push_back(std::move(item));
    }
    json::Value out;
    out["content"] = std::move(content);
    return out;
}

} // namespace ink
