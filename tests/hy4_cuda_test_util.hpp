#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace hy4_cuda_test {

inline int g_failed = 0;
inline std::mt19937 g_rng(41u);

inline void check(bool ok, const std::string& what) {
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

inline void cuda_ok(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e));
}

/** Returns whether two BF16 arrays are equal bit for bit. */
inline bool same_bits(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(__nv_bfloat16)) == 0;
}

/** Device buffer with host round-trip helpers. */
template <typename T>
struct Buf {
    T* d = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) {
        cuda_ok(cudaMalloc(&d, n * sizeof(T)));
        cuda_ok(cudaMemset(d, 0, n * sizeof(T)));
    }
    explicit Buf(const std::vector<T>& h) : Buf(h.size()) {
        cuda_ok(cudaMemcpy(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Buf() { cudaFree(d); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    std::vector<T> get() const {
        cuda_ok(cudaDeviceSynchronize());
        std::vector<T> h(n);
        cuda_ok(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

inline std::vector<__nv_bfloat16> rand_bf16(size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16(dist(g_rng));
    return v;
}

inline std::vector<float> to_f32(const std::vector<__nv_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

/** Returns `||a - b|| / ||b||`, or infinity when `a` holds a non-finite value or has the wrong size. */
inline double relative_error(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    double diff = 0.0;
    double norm = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) return INFINITY;
        diff += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
        norm += static_cast<double>(b[i]) * b[i];
    }
    return std::sqrt(diff / std::max(norm, 1e-30));
}

/** Runs one test and records an exception as a failure. */
inline void run(const char* name, const std::function<void()>& fn) {
    try {
        fn();
    } catch (const std::exception& e) {
        check(false, std::string(name) + " threw: " + e.what());
    }
}

}
