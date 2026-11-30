#pragma once
#include "config.hpp"
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef WARPGRID_METAL
#include <cuda_runtime.h>
#include <dlfcn.h>
#endif

namespace ink {

struct TpShardPlan {
    int tp_size = 1;
    int tp_rank = 0;
    int q_head_start = 0;
    int q_heads = 0;
    int kv_head_start = 0;
    int kv_heads = 0;
    int inter_start = 0;
    int inter_local = 0;

    static TpShardPlan make(const InklingConfig& cfg, int tp_size, int tp_rank) {
        if (tp_size < 1) throw std::runtime_error("tp_size must be >= 1");
        if (tp_rank < 0 || tp_rank >= tp_size) throw std::runtime_error("tp_rank out of range");
        if (cfg.num_attention_heads % tp_size != 0) {
            throw std::runtime_error("num_attention_heads not divisible by tp_size");
        }
        if (cfg.num_key_value_heads % tp_size != 0) {
            throw std::runtime_error("num_key_value_heads not divisible by tp_size");
        }
        if (cfg.intermediate_size % tp_size != 0) {
            throw std::runtime_error("intermediate_size not divisible by tp_size");
        }
        int inter_loc = cfg.intermediate_size / tp_size;
        if (tp_size > 1 && (inter_loc % 64 != 0)) {
            throw std::runtime_error("sharded intermediate_size must be divisible by 64 for NVFP4/MXFP8 alignment");
        }
        TpShardPlan p;
        p.tp_size = tp_size;
        p.tp_rank = tp_rank;
        p.q_heads = cfg.num_attention_heads / tp_size;
        p.q_head_start = tp_rank * p.q_heads;
        p.kv_heads = cfg.num_key_value_heads / tp_size;
        p.kv_head_start = tp_rank * p.kv_heads;
        p.inter_local = inter_loc;
        p.inter_start = tp_rank * p.inter_local;
        return p;
    }
};

enum class TpOp : int32_t {
    Shutdown = 0,
    ResetCache = 1,
    SetBlockTable = 2,
    SaveSnapshot = 3,
    RestoreSnapshot = 4,
    ForwardGreedy = 5,
    ForwardLogits = 6,
    ForwardVerifyGreedy = 7,
    ForwardBatchDecode = 8,
    ForwardBatchVerify = 9,
    RollbackConv = 10,
    CommitDspark = 11,
};

struct TpStepCmd {
    TpOp op = TpOp::Shutdown;
    int32_t T = 0;
    int32_t start_pos = 0;
    int32_t slot_id = 0;
    int32_t B = 0;
    int32_t L = 0;
    int32_t extra = 0;
    int32_t n_toks = 0;
    int32_t n_slots = 0;
    int32_t n_pos = 0;
};

class TpControlLink {
    int listen_fd_ = -1;
    std::vector<int> peer_fds_;
    int master_fd_ = -1;

    static void set_nodelay(int fd) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    }

    static void send_all(int fd, const void* buf, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t sent = 0;
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        while (sent < n) {
            ssize_t r = ::send(fd, p + sent, n - sent, flags);
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("TpControlLink send failed");
            }
            if (r == 0) throw std::runtime_error("TpControlLink peer closed during send");
            sent += static_cast<size_t>(r);
        }
    }

    static void recv_all(int fd, void* buf, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        while (got < n) {
            ssize_t r = ::recv(fd, p + got, n - got, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("TpControlLink recv failed");
            }
            if (r == 0) throw std::runtime_error("TpControlLink peer closed during recv");
            got += static_cast<size_t>(r);
        }
    }

public:
    ~TpControlLink() { close_all(); }

    void close_all() {
        for (int fd : peer_fds_) {
            if (fd >= 0) ::close(fd);
        }
        peer_fds_.clear();
        if (master_fd_ >= 0) { ::close(master_fd_); master_fd_ = -1; }
        if (listen_fd_ >= 0) { ::close(listen_fd_); listen_fd_ = -1; }
    }

    int listen_on(const std::string& host, int port) {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) throw std::runtime_error("TpControlLink socket failed");
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (host.empty() || host == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("TpControlLink invalid bind host: " + host);
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("TpControlLink bind failed on port " + std::to_string(port));
        }
        if (::listen(listen_fd_, 16) != 0) throw std::runtime_error("TpControlLink listen failed");
        socklen_t len = sizeof(addr);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            throw std::runtime_error("TpControlLink getsockname failed");
        }
        return ntohs(addr.sin_port);
    }

    int listen_ephemeral(const std::string& host = "127.0.0.1") {
        return listen_on(host, 0);
    }

    void accept_workers(int tp_size) {
        peer_fds_.assign(static_cast<size_t>(tp_size - 1), -1);
        for (int i = 0; i < tp_size - 1; ++i) {
            int fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd < 0) throw std::runtime_error("TpControlLink accept failed");
            set_nodelay(fd);
            int32_t rank = -1;
            recv_all(fd, &rank, sizeof(rank));
            if (rank < 1 || rank >= tp_size || peer_fds_[static_cast<size_t>(rank - 1)] >= 0) {
                ::close(fd);
                throw std::runtime_error("TpControlLink invalid worker rank");
            }
            peer_fds_[static_cast<size_t>(rank - 1)] = fd;
        }
    }

    void connect_to(const std::string& host, int port, int32_t rank, int max_retries = 300) {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("TpControlLink invalid master host: " + host);
        }
        for (int attempt = 0; attempt < max_retries; ++attempt) {
            int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd < 0) throw std::runtime_error("TpControlLink worker socket failed");
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                set_nodelay(fd);
                master_fd_ = fd;
                send_all(master_fd_, &rank, sizeof(rank));
                return;
            }
            ::close(fd);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        throw std::runtime_error("TpControlLink timed out connecting to " + host + ":" + std::to_string(port));
    }

    void broadcast_bytes(const void* buf, size_t n) {
        for (int fd : peer_fds_) send_all(fd, buf, n);
    }

    void recv_bytes(void* buf, size_t n) {
        recv_all(master_fd_, buf, n);
    }

    void broadcast_cmd(const TpStepCmd& cmd,
                       const std::vector<int32_t>& toks,
                       const std::vector<int32_t>& slots,
                       const std::vector<int32_t>& pos) {
        TpStepCmd wire = cmd;
        wire.n_toks = static_cast<int32_t>(toks.size());
        wire.n_slots = static_cast<int32_t>(slots.size());
        wire.n_pos = static_cast<int32_t>(pos.size());
        for (int fd : peer_fds_) {
            send_all(fd, &wire, sizeof(wire));
            if (!toks.empty()) send_all(fd, toks.data(), toks.size() * sizeof(int32_t));
            if (!slots.empty()) send_all(fd, slots.data(), slots.size() * sizeof(int32_t));
            if (!pos.empty()) send_all(fd, pos.data(), pos.size() * sizeof(int32_t));
        }
    }

    void recv_cmd(TpStepCmd& cmd,
                  std::vector<int32_t>& toks,
                  std::vector<int32_t>& slots,
                  std::vector<int32_t>& pos) {
        recv_all(master_fd_, &cmd, sizeof(cmd));
        toks.resize(static_cast<size_t>(std::max(0, cmd.n_toks)));
        slots.resize(static_cast<size_t>(std::max(0, cmd.n_slots)));
        pos.resize(static_cast<size_t>(std::max(0, cmd.n_pos)));
        if (!toks.empty()) recv_all(master_fd_, toks.data(), toks.size() * sizeof(int32_t));
        if (!slots.empty()) recv_all(master_fd_, slots.data(), slots.size() * sizeof(int32_t));
        if (!pos.empty()) recv_all(master_fd_, pos.data(), pos.size() * sizeof(int32_t));
    }
};

inline bool parse_host_port(const std::string& spec, std::string& host, int& port) {
    auto colon = spec.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) return false;
    host = spec.substr(0, colon);
    try {
        port = std::stoi(spec.substr(colon + 1));
    } catch (...) {
        return false;
    }
    return port > 0 && port <= 65535;
}

#ifndef WARPGRID_METAL
class TpNcclComm {
    struct UniqueId { char internal[128]; };
    using CommHandle = void*;
    using Result = int;
    static constexpr int kNcclBfloat16 = 9;
    static constexpr int kNcclSum = 0;

    using FnGetUniqueId = Result (*)(UniqueId*);
    using FnCommInitRank = Result (*)(CommHandle*, int, UniqueId, int);
    using FnCommDestroy = Result (*)(CommHandle);
    using FnAllReduce = Result (*)(const void*, void*, size_t, int, int, CommHandle, cudaStream_t);
    using FnGetErrorString = const char* (*)(Result);

    void* dl_ = nullptr;
    CommHandle comm_ = nullptr;
    FnGetUniqueId fn_get_uid_ = nullptr;
    FnCommInitRank fn_init_rank_ = nullptr;
    FnCommDestroy fn_destroy_ = nullptr;
    FnAllReduce fn_allreduce_ = nullptr;
    FnGetErrorString fn_err_str_ = nullptr;

    void check(Result r, const char* what) const {
        if (r != 0) {
            const char* msg = fn_err_str_ ? fn_err_str_(r) : "unknown NCCL error";
            throw std::runtime_error(std::string("NCCL ") + what + " failed: " + msg);
        }
    }

public:
    TpControlLink ctrl;
    int tp_size = 1;
    int tp_rank = 0;

    ~TpNcclComm() { shutdown(); }

    void shutdown() {
        if (comm_ && fn_destroy_) {
            fn_destroy_(comm_);
            comm_ = nullptr;
        }
        ctrl.close_all();
        if (dl_) {
            ::dlclose(dl_);
            dl_ = nullptr;
        }
    }

    void init(int size, int rank, const std::string& master_addr) {
        tp_size = size;
        tp_rank = rank;
        if (tp_size <= 1) return;

        std::string host;
        int port = 29500;
        if (!parse_host_port(master_addr, host, port)) {
            throw std::runtime_error("Invalid --tp-master (expected HOST:PORT): " + master_addr);
        }

        const char* env_lib = std::getenv("WARPGRID_NCCL_LIB");
        const char* candidates[] = {env_lib, "libnccl.so.2", "libnccl.so"};
        for (const char* path : candidates) {
            if (!path || !path[0]) continue;
            dl_ = ::dlopen(path, RTLD_NOW | RTLD_GLOBAL);
            if (dl_) break;
        }
        if (!dl_) {
            throw std::runtime_error("Failed to dlopen libnccl.so.2 (set LD_LIBRARY_PATH or WARPGRID_NCCL_LIB)");
        }

        fn_get_uid_ = reinterpret_cast<FnGetUniqueId>(::dlsym(dl_, "ncclGetUniqueId"));
        fn_init_rank_ = reinterpret_cast<FnCommInitRank>(::dlsym(dl_, "ncclCommInitRank"));
        fn_destroy_ = reinterpret_cast<FnCommDestroy>(::dlsym(dl_, "ncclCommDestroy"));
        fn_allreduce_ = reinterpret_cast<FnAllReduce>(::dlsym(dl_, "ncclAllReduce"));
        fn_err_str_ = reinterpret_cast<FnGetErrorString>(::dlsym(dl_, "ncclGetErrorString"));
        if (!fn_get_uid_ || !fn_init_rank_ || !fn_destroy_ || !fn_allreduce_) {
            throw std::runtime_error("Loaded libnccl is missing required NCCL symbols");
        }

        UniqueId uid{};
        if (tp_rank == 0) {
            check(fn_get_uid_(&uid), "ncclGetUniqueId");
            ctrl.listen_on(host, port);
            fprintf(stderr, "[warpgrid-tp] Rank 0 listening on %s:%d for %d worker(s)...\n", host.c_str(), port, tp_size - 1);
            ctrl.accept_workers(tp_size);
            ctrl.broadcast_bytes(uid.internal, sizeof(uid.internal));
        } else {
            fprintf(stderr, "[warpgrid-tp] Rank %d connecting to %s:%d...\n", tp_rank, host.c_str(), port);
            ctrl.connect_to(host, port, tp_rank);
            ctrl.recv_bytes(uid.internal, sizeof(uid.internal));
        }

        check(fn_init_rank_(&comm_, tp_size, uid, tp_rank), "ncclCommInitRank");
        fprintf(stderr, "[warpgrid-tp] NCCL communicator initialized (rank %d / %d)\n", tp_rank, tp_size);
    }

    void allreduce_bf16_sum(void* buf, size_t count, cudaStream_t stream) const {
        if (tp_size <= 1 || !comm_) return;
        check(fn_allreduce_(buf, buf, count, kNcclBfloat16, kNcclSum, comm_, stream), "ncclAllReduce");
    }
};
#endif

}
