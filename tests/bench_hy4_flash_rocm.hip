#include "models/hy4_flash/rocm/fitq2.hip"
#include "fitq2_format.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

/** Measures the rates that bound a Hy4.1-flash prefill on this GPU: WMMA, FITQ2 tile decode and memory reads. */
namespace ink {
namespace hy4_rocm {
namespace {

void check(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}

/** Median seconds of five runs after one warm-up run. */
template <typename F>
double median_seconds(F&& f) {
    std::vector<double> t;
    for (int r = 0; r < 6; ++r) {
        check(hipDeviceSynchronize(), "wait");
        const auto t0 = std::chrono::steady_clock::now();
        f();
        check(hipGetLastError(), "launch");
        check(hipDeviceSynchronize(), "run");
        if (r > 0) t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

enum class Operands { registers, lds_weights, lds_both };

template <typename V>
__device__ __forceinline__ V operand(uint32_t bits) {
    struct Words {
        uint32_t v[8];
    } w;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) w.v[i] = bits;
    return __builtin_bit_cast(V, w);
}

/** Runs `steps` tile steps of a `kBlocks * 16` rows by `kColumns * 16` columns product in every wave. */
template <typename V, uint32_t kBlocks, uint32_t kColumns, Operands kFrom>
__global__ __launch_bounds__(32) void gemm_rate_kernel(uint32_t steps, uint32_t bits, float* out) {
    constexpr uint32_t kSlots = 4u;
    constexpr bool kLdsW = kFrom != Operands::registers;
    constexpr bool kLdsX = kFrom == Operands::lds_both;
    struct Row {
        uint4 v[2];
    };
    __shared__ Row s_w[kLdsW ? kSlots : 1u][kLdsW ? kColumns : 1u][16];
    __shared__ Row s_x[kLdsX ? kSlots : 1u][kLdsX ? kBlocks : 1u][16];
    const uint32_t row = threadIdx.x & 15u;
    V x[kBlocks], w[kColumns];
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) x[b] = operand<V>(bits + b);
#pragma unroll
    for (uint32_t j = 0u; j < kColumns; ++j) w[j] = operand<V>(bits + 8u + j);
    if (kLdsW && threadIdx.x < 16u) {
        for (uint32_t s = 0u; s < kSlots; ++s) {
            for (uint32_t j = 0u; j < kColumns; ++j) s_w[s][j][row] = __builtin_bit_cast(Row, w[j]);
        }
    }
    if (kLdsX && threadIdx.x < 16u) {
        for (uint32_t s = 0u; s < kSlots; ++s) {
            for (uint32_t b = 0u; b < kBlocks; ++b) s_x[s][b][row] = __builtin_bit_cast(Row, x[b]);
        }
    }
    __syncthreads();
    F32x8 acc[kBlocks][kColumns] = {};
    for (uint32_t t = 0u; t < steps; ++t) {
        const uint32_t s = t & (kSlots - 1u);
        if constexpr (kLdsW) {
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) w[j] = __builtin_bit_cast(V, s_w[s][j][row]);
        }
        if constexpr (kLdsX) {
#pragma unroll
            for (uint32_t b = 0u; b < kBlocks; ++b) x[b] = __builtin_bit_cast(V, s_x[s][b][row]);
        }
#pragma unroll
        for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
            for (uint32_t j = 0u; j < kColumns; ++j) acc[b][j] = wmma16(x[b], w[j], acc[b][j]);
        }
    }
    float sum = 0.0f;
#pragma unroll
    for (uint32_t b = 0u; b < kBlocks; ++b) {
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sum += acc[b][j][e];
        }
    }
    out[blockIdx.x * 32u + threadIdx.x] = sum;
}

/** Decodes `tiles` consecutive steps of `kColumns` tiles per wave. Wave `i` starts at tile `(i * tiles * kColumns) % window`. */
template <typename Decoder, uint32_t kColumns>
__global__ __launch_bounds__(32) void decode_rate_kernel(
    const uint32_t* streams, uint32_t window, uint32_t tiles, float centre, uint32_t* out) {
    const uint32_t first = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx.x) * tiles * kColumns % window);
    TileReader<Decoder, kColumns> reader(
        streams + static_cast<size_t>(first) * Decoder::kTileWords, static_cast<size_t>(kColumns) * Decoder::kTileWords, tiles, centre);
    struct Words {
        uint32_t v[8];
    };
    uint32_t mix = 0u;
    for (uint32_t t = 0u; t < tiles; ++t) {
        Fp16x16 w[kColumns];
        reader.next(w);
#pragma unroll
        for (uint32_t j = 0u; j < kColumns; ++j) {
            const Words r = __builtin_bit_cast(Words, w[j]);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) mix ^= r.v[i];
        }
    }
    out[blockIdx.x * 32u + threadIdx.x] = mix;
}

/** Reads `n` 16-byte values `passes` times. */
__global__ __launch_bounds__(256) void read_rate_kernel(const uint4* p, size_t n, uint32_t passes, uint32_t* out) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t mix = 0u;
    for (uint32_t r = 0u; r < passes; ++r) {
        for (size_t i = first; i < n; i += stride) {
            const uint4 v = p[i];
            mix += (v.x ^ v.y ^ v.z ^ v.w) * (r + 1u);
        }
        asm volatile("" ::: "memory");
    }
    out[first] = mix;
}

template <typename V, uint32_t kBlocks, uint32_t kColumns, Operands kFrom>
void gemm_rate(const char* type, const char* from, uint32_t bits, float* out) {
    constexpr uint32_t kWaves = 2560u;
    const uint32_t steps = 131072u / (kBlocks * kColumns);
    const double s = median_seconds([&] {
        hipLaunchKernelGGL((gemm_rate_kernel<V, kBlocks, kColumns, kFrom>), dim3(kWaves), 32, 0, nullptr, steps, bits, out);
    });
    const double flop = 8192.0 * kWaves * steps * kBlocks * kColumns;
    printf("gemm   %-4s %3u rows x %3u columns  %-12s %7.2f TFLOP/s\n", type, 16u * kBlocks, 16u * kColumns, from, flop / s / 1e12);
}

template <typename V>
void gemm_rates(const char* type, uint32_t bits, float* out) {
    gemm_rate<V, 1u, 1u, Operands::registers>(type, "registers", bits, out);
    gemm_rate<V, 2u, 4u, Operands::registers>(type, "registers", bits, out);
    gemm_rate<V, 2u, 8u, Operands::registers>(type, "registers", bits, out);
    gemm_rate<V, 4u, 4u, Operands::registers>(type, "registers", bits, out);
    gemm_rate<V, 8u, 2u, Operands::registers>(type, "registers", bits, out);
    gemm_rate<V, 2u, 8u, Operands::lds_weights>(type, "LDS weights", bits, out);
    gemm_rate<V, 4u, 4u, Operands::lds_weights>(type, "LDS weights", bits, out);
    gemm_rate<V, 4u, 4u, Operands::lds_both>(type, "LDS both", bits, out);
}

template <typename Decoder, uint32_t kColumns>
void decode_rate(const char* name, const uint32_t* streams, size_t bytes, float centre, uint32_t* out) {
    constexpr uint32_t kWaves = 16384u;
    constexpr uint32_t kTiles = 96u;
    const size_t tile_bytes = Decoder::kTileWords * 4u;
    const size_t per_wave = static_cast<size_t>(kTiles) * kColumns;
    const uint32_t window = static_cast<uint32_t>(std::max<size_t>(bytes / tile_bytes / per_wave, 1u) * per_wave);
    const double s = median_seconds([&] {
        hipLaunchKernelGGL(
            (decode_rate_kernel<Decoder, kColumns>), dim3(kWaves), 32, 0, nullptr, streams, window, kTiles, centre, out);
    });
    const double tiles = static_cast<double>(kWaves) * kTiles * kColumns;
    printf("decode %-7s %u columns  window %7.1f MB  %7.1f Gweights/s  %7.1f GB/s\n", name, kColumns, window * tile_bytes / 1e6,
           tiles * 256.0 / s / 1e9, tiles * tile_bytes / s / 1e9);
}

template <typename Decoder>
void decode_rates(const char* name, int code_id, const uint32_t* streams, size_t bytes, uint32_t* out) {
    const float centre = ink::fitq2::lookup(code_id).centre;
    for (size_t window : {size_t{1} << 20, size_t{16} << 20, bytes}) {
        decode_rate<Decoder, 4u>(name, streams, window, centre, out);
        decode_rate<Decoder, 8u>(name, streams, window, centre, out);
    }
}

void read_rates(const char* name, const void* p, size_t bytes, uint32_t* out) {
    for (size_t window = size_t{256} << 10; window <= bytes; window *= 4u) {
        const uint32_t passes = static_cast<uint32_t>(std::max<size_t>((size_t{2} << 30) / window, 1u));
        const uint32_t groups = static_cast<uint32_t>(std::min<size_t>(window / 16u / 256u, 4096u));
        const double s = median_seconds([&] {
            hipLaunchKernelGGL(
                read_rate_kernel, dim3(groups), 256, 0, nullptr, static_cast<const uint4*>(p), window / 16u, passes, out);
        });
        printf("read   %-4s %8.2f MB  %7.1f GB/s\n", name, window / 1e6, static_cast<double>(window) * passes / s / 1e9);
    }
}

void linear_rates(const uint32_t* streams, size_t bytes, float* x, float* y) {
    struct Shape {
        const char* name;
        uint32_t N, K;
        int code;
    };
    constexpr uint32_t kMaxN = 16384u;
    std::vector<uint16_t> h_srow(kMaxN, ink::fitq2::f32_to_f16(0.01f));
    uint16_t* srow = nullptr;
    check(hipMalloc(&srow, h_srow.size() * 2u), "row scales");
    check(hipMemcpy(srow, h_srow.data(), h_srow.size() * 2u, hipMemcpyHostToDevice), "row scales");
    for (const Shape& s : {Shape{"gate", 16384u, 3072u, 1035}, Shape{"o_proj", 3072u, 16384u, 1035}, Shape{"q_b", 16384u, 1024u, 1035},
                           Shape{"shared", 1536u, 3072u, 4}}) {
        const auto code = ink::fitq2::lookup(s.code);
        const size_t words = static_cast<size_t>(s.N / 16u) * (s.K / 16u) * code.words();
        const size_t copies = std::max<size_t>(bytes / 4u / words, 1u);
        for (uint32_t T : {32u, 128u, 1024u}) {
            size_t at = 0;
            constexpr int kReps = 4;
            const double t = median_seconds([&] {
                for (int r = 0; r < kReps; ++r, at = (at + 1u) % copies) {
                    launch_hy4_fitq2_linear(
                        nullptr, streams + words * at, srow, nullptr, x, nullptr, y, T, s.N, s.K, static_cast<uint32_t>(s.code),
                        code.unit_f32(), code.centre, 1u, true, nullptr);
                }
            }) / kReps;
            printf("linear %-7s %4u rows  %8.1f us  %6.2f TFLOP/s\n", s.name, T, t * 1e6, 2.0 * T * s.N * s.K / t / 1e12);
        }
    }
    check(hipFree(srow), "free");
}

/** Times one gate-sized FQ5 product per kernel shape and compares the results bit for bit. */
void shared_decode_rates(const uint32_t* streams, size_t bytes, float* x, float* y) {
    using Decoder = rocm_quant::Fitq2Fq5Decoder;
    constexpr uint32_t kN = 16384u, kK = 3072u, kT = 1024u;
    const auto code = ink::fitq2::lookup(1035);
    const std::vector<uint16_t> h_srow(kN, ink::fitq2::f32_to_f16(0.01f));
    uint16_t* srow = nullptr;
    check(hipMalloc(&srow, h_srow.size() * 2u), "row scales");
    check(hipMemcpy(srow, h_srow.data(), h_srow.size() * 2u, hipMemcpyHostToDevice), "row scales");
    std::mt19937 rng(2);
    std::normal_distribution<float> normal;
    auto* packed = reinterpret_cast<_Float16*>(x);
    float* scale = x + static_cast<size_t>(kT) * kK / 2u;
    for (size_t i = 0; i < static_cast<size_t>(kT) * kK; ++i) packed[i] = static_cast<_Float16>(1000.0f * normal(rng));
    std::fill_n(scale, kT, 0.001f);
    const size_t words = static_cast<size_t>(kN / 16u) * (kK / 16u) * code.words();
    const size_t copies = std::max<size_t>(bytes / 4u / words, 1u);
    std::vector<float> want, got(static_cast<size_t>(kT) * kN);
    const auto time = [&](const char* name, auto&& launch) {
        RowsArgs a;
        a.x = packed;
        a.x_scale = scale;
        a.srow = srow;
        a.y_f32 = y;
        a.M = kT;
        a.N = kN;
        a.K = kK;
        a.ldx = kK;
        a.ldy = kN;
        a.unit = code.unit_f32();
        a.centre = code.centre;
        const double t = median_seconds([&] {
            for (size_t c = 0; c < copies; ++c) {
                a.streams = streams + words * c;
                launch(a);
            }
        }) / static_cast<double>(copies);
        check(hipMemcpy(got.data(), y, got.size() * 4u, hipMemcpyDeviceToHost), "result");
        if (want.empty()) want = got;
        printf("rows   %-24s %8.1f us  %6.2f TFLOP/s  %s\n", name, t * 1e6, 2.0 * kT * kN * kK / t / 1e12,
               std::memcmp(want.data(), got.data(), got.size() * 4u) == 0 ? "same bits" : "DIFFERENT BITS");
    };
    time("decode per 32 rows", [](const RowsArgs& a) {
        hipLaunchKernelGGL((fitq2_rows_kernel<Decoder, 2u, 4u, 1u, false>), dim3(a.N >> 6u, a.M >> 5u), 32, 0, nullptr, a);
    });
    time("4 waves of 32 x 64", [](const RowsArgs& a) { launch_shared_rows<Decoder, 4u, 2u, 4u, 1u>(a, nullptr); });
    time("8 waves of 32 x 64", [](const RowsArgs& a) { launch_shared_rows<Decoder, 8u, 2u, 4u, 1u>(a, nullptr); });
    time("4 waves of 32 x 128", [](const RowsArgs& a) { launch_shared_rows<Decoder, 4u, 2u, 8u, 1u>(a, nullptr); });
    time("8 waves of 32 x 128", [](const RowsArgs& a) { launch_shared_rows<Decoder, 8u, 2u, 8u, 1u>(a, nullptr); });
    time("2 waves of 64 x 64", [](const RowsArgs& a) { launch_shared_rows<Decoder, 2u, 4u, 4u, 1u>(a, nullptr); });
    time("4 waves of 64 x 64", [](const RowsArgs& a) { launch_shared_rows<Decoder, 4u, 4u, 4u, 1u>(a, nullptr); });
    time("8 waves of 64 x 64", [](const RowsArgs& a) { launch_shared_rows<Decoder, 8u, 4u, 4u, 1u>(a, nullptr); });
    check(hipFree(srow), "free");
}

int run() {
    if (!rocm_quant::rocm_quant_is_gfx11_wmma()) {
        fprintf(stderr, "this probe needs a gfx11 GPU with WMMA\n");
        return 1;
    }
    constexpr size_t kStreamBytes = size_t{512} << 20;
    constexpr size_t kReadBytes = size_t{1} << 30;
    constexpr size_t kOutBytes = size_t{64} << 20;
    void *vram = nullptr, *gtt = nullptr, *out = nullptr;
    check(hipMalloc(&vram, kReadBytes), "VRAM");
    check(hipHostMalloc(&gtt, kReadBytes, hipHostMallocMapped | hipHostMallocNonCoherent), "GTT");
    check(hipMalloc(&out, kOutBytes), "output");
    std::mt19937_64 rng(1);
    auto* h = static_cast<uint64_t*>(gtt);
    for (size_t i = 0; i < kStreamBytes / 8u; ++i) h[i] = rng();
    std::memset(static_cast<char*>(gtt) + kStreamBytes, 0, kReadBytes - kStreamBytes);
    check(hipMemcpy(vram, gtt, kReadBytes, hipMemcpyHostToDevice), "copy");
    const auto* streams = static_cast<const uint32_t*>(vram);
    auto* words = static_cast<uint32_t*>(out);
    gemm_rates<Bf16x16>("BF16", 0x3C003C00u, static_cast<float*>(out));
    gemm_rates<Fp16x16>("FP16", 0x20002000u, static_cast<float*>(out));
    decode_rates<rocm_quant::Fitq2Fq2p5Decoder>("fq2.5", 10325, streams, kStreamBytes, words);
    decode_rates<rocm_quant::Fitq2Fq3Decoder>("fq3", 2030, streams, kStreamBytes, words);
    decode_rates<rocm_quant::Fitq2Fq3p5Decoder>("fq3.5", 10235, streams, kStreamBytes, words);
    decode_rates<rocm_quant::Fitq2Fq4Decoder>("fq4", 4, streams, kStreamBytes, words);
    decode_rates<rocm_quant::Fitq2Fq5Decoder>("fq5", 1035, streams, kStreamBytes, words);
    read_rates("VRAM", vram, kReadBytes, words);
    read_rates("GTT", gtt, kReadBytes, words);
    std::memset(gtt, 0, size_t{128} << 20);
    linear_rates(streams, kStreamBytes, static_cast<float*>(gtt), static_cast<float*>(out));
    shared_decode_rates(streams, kStreamBytes, static_cast<float*>(gtt), static_cast<float*>(out));
    check(hipHostFree(gtt), "free");
    check(hipFree(vram), "free");
    check(hipFree(out), "free");
    return 0;
}

}
}
}

int main() { return ink::hy4_rocm::run(); }
