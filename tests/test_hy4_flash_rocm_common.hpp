#pragma once
#include "models/hy4_flash/rocm/kernels.hpp"
#include "models/hy4_flash/rocm/load_checks.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace hy4_rocm_test {

using Bf16 = __hip_bfloat16;

inline int g_pass = 0;
inline int g_fail = 0;
inline std::mt19937 g_rng(20261225u);

/** Records one named result. */
inline void check(const char* name, bool ok) {
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", name);
    ++(ok ? g_pass : g_fail);
}

/** Exits when a HIP call fails. */
inline void hip_ok(hipError_t err, const char* expr) {
    if (err == hipSuccess) return;
    fprintf(stderr, "HIP error %s at %s\n", hipGetErrorString(err), expr);
    std::exit(2);
}

#define HIP_OK(x) hy4_rocm_test::hip_ok((x), #x)

/** Zero-initialized device buffer with host round trips. */
template <typename T>
struct Buf {
    T* d = nullptr;
    size_t n = 0;
    explicit Buf(size_t count) : n(count) {
        HIP_OK(hipMalloc(&d, n * sizeof(T)));
        HIP_OK(hipMemset(d, 0, n * sizeof(T)));
    }
    explicit Buf(const std::vector<T>& h) : Buf(h.size()) {
        HIP_OK(hipMemcpy(d, h.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    ~Buf() { (void)hipFree(d); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    std::vector<T> get() const {
        HIP_OK(hipDeviceSynchronize());
        std::vector<T> h(n);
        HIP_OK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
        return h;
    }
};

/** Matching BF16 device input and FP32 host copy. */
struct In {
    std::vector<float> h;
    Buf<Bf16> d;
    static std::vector<Bf16> narrow(const std::vector<float>& v) {
        std::vector<Bf16> b(v.size());
        for (size_t i = 0; i < v.size(); ++i) b[i] = __float2bfloat16(v[i]);
        return b;
    }
    static std::vector<float> widen(const std::vector<Bf16>& b) {
        std::vector<float> v(b.size());
        for (size_t i = 0; i < b.size(); ++i) v[i] = __bfloat162float(b[i]);
        return v;
    }
    explicit In(const std::vector<float>& v) : h(widen(narrow(v))), d(narrow(v)) {}
};

inline std::vector<float> normal(size_t n, float scale, float mean = 0.0f) {
    std::normal_distribution<float> dist(mean, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(g_rng);
    return v;
}

/** Checks finite values within `rel` of the largest reference magnitude, and that the reference is not trivially zero. */
inline bool near_ref(const char* what, const std::vector<float>& got, const std::vector<float>& ref, float rel) {
    if (got.size() != ref.size() || ref.empty()) {
        printf("  %s: size %zu vs %zu\n", what, got.size(), ref.size());
        return false;
    }
    float peak = 0.0f;
    float err = 0.0f;
    size_t at = 0;
    bool finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        peak = std::max(peak, std::fabs(ref[i]));
        const float e = std::fabs(got[i] - ref[i]);
        finite = finite && std::isfinite(got[i]);
        if (e > err) {
            err = e;
            at = i;
        }
    }
    const bool ok = finite && peak > 0.0f && err <= rel * peak;
    if (!ok) printf("  %s: max_err=%g at %zu, max_ref=%g, rel=%g, finite=%d\n", what, err, at, peak, rel, finite);
    return ok;
}

inline bool near_ref(const char* what, const Buf<Bf16>& got, const std::vector<float>& ref, float rel) {
    return near_ref(what, In::widen(got.get()), ref, rel);
}

/** Applies RoPE to `x[64]` in interleaved pair layout, with `thw` axes interleaved over sections 12, 10, 10. */
inline void rope(const float* x, float* y, int dim, const int32_t* thw, float theta) {
    for (int i = 0; i < dim / 2; ++i) {
        const double ang = thw[i < 30 ? i % 3 : 0] * std::pow(static_cast<double>(theta), -2.0 * i / dim);
        const double c = std::cos(ang);
        const double s = std::sin(ang);
        y[2 * i] = static_cast<float>(x[2 * i] * c - x[2 * i + 1] * s);
        y[2 * i + 1] = static_cast<float>(x[2 * i + 1] * c + x[2 * i] * s);
    }
}

/** Applies RoPE at the text position `pos`, the same on every axis. */
inline void rope(const float* x, float* y, int dim, int pos, float theta) {
    const int32_t thw[3] = {pos, pos, pos};
    rope(x, y, dim, thw, theta);
}

/** Device copies of the packed row map. */
struct RowSet {
    std::vector<int32_t> pos;
    std::vector<int32_t> slot;
    Buf<int32_t> d_pos;
    Buf<int32_t> d_slot;
    RowSet(std::vector<int32_t> p, std::vector<int32_t> s) : pos(p), slot(s), d_pos(p), d_slot(s) {}
    ink::hy4_rocm::Hy4Rows view() const { return {d_pos.d, d_slot.d, static_cast<int>(pos.size()), nullptr}; }
};

/** Returns true and prints the reason when this GPU cannot run the Hy4.1-flash kernels. */
inline bool skip_device(const char* suite) {
    int device = 0;
    hipDeviceProp_t properties{};
    HIP_OK(hipGetDevice(&device));
    HIP_OK(hipGetDeviceProperties(&properties, device));
    try {
        ink::hy4_rocm::check_device(properties.gcnArchName, properties.warpSize);
    } catch (const std::exception& e) {
        printf("[SKIP] %s: %s\n", suite, e.what());
        return true;
    }
    return false;
}

/** Prints the totals and returns the process exit code. */
inline int summary(const char* suite) {
    printf("=== %s: %d PASS, %d FAIL ===\n", suite, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

}
