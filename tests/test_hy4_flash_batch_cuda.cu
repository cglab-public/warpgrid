#include "models/hy4_flash/cuda/device_arena.hpp"
#include "models/hy4_flash/cuda/dfly_kernels.cuh"
#include "models/hy4_flash/cuda/kernels.cuh"
#include "models/hy4_flash/cuda/shared_attention.cuh"
#include "models/hy4_flash/reference.hpp"
#include "hy4_engram_golden.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace {

using namespace ink::hy4_cuda;

int g_failed = 0;

void check(bool ok, const char* what) {
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
    fflush(stdout);
    if (!ok) ++g_failed;
}

void cuda_ok(cudaError_t e) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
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
    explicit Buf(const std::vector<T>& h) : Buf(h.size()) { put(h); }
    ~Buf() { cudaFree(d); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    void put(const std::vector<T>& h) { cuda_ok(cudaMemcpy(d, h.data(), n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const {
        cuda_ok(cudaDeviceSynchronize());
        std::vector<T> h(n);
        cuda_ok(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};

template <typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

std::mt19937 g_rng(20261224u);

std::vector<__nv_bfloat16> rand_bf16(size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16(dist(g_rng));
    return v;
}

std::vector<float> rand_f32(size_t n, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = dist(g_rng);
    return v;
}

/** Checks FP8 rows on inputs whose halves cancel, so the output is only rounding residue and exposes summation order. */
template <int T>
void test_fp8_rows_keep_summation_order() {
    const int N = 259;
    const int K = 1536;
    std::uniform_int_distribution<int> exponent(-10, 10);
    std::vector<__nv_bfloat16> hx = rand_bf16(static_cast<size_t>(T) * K, 1.0f);
    std::vector<uint8_t> codes(static_cast<size_t>(N) * K);
    for (size_t i = 0; i < hx.size(); ++i) {
        const float wide = std::ldexp(__bfloat162float(hx[i]), exponent(g_rng));
        hx[i] = (i & 8u) ? __float2bfloat16(-__bfloat162float(hx[i - 8])) : __float2bfloat16(wide);
    }
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = (i & 8u) ? codes[i - 8] : static_cast<uint8_t>(g_rng() & 0xFFu);
        if ((codes[i] & 0x7Fu) == 0x7Fu) codes[i] = 0x30u;
    }
    Buf<__nv_bfloat16> x(hx);
    Buf<uint8_t> w(codes);
    Buf<__nv_bfloat16> sc(rand_bf16(static_cast<size_t>((N + 127) / 128) * (K / 128), 1.0f));
    Buf<__nv_bfloat16> one(static_cast<size_t>(T) * N), many(static_cast<size_t>(T) * N);
    for (int t = 0; t < T; ++t) {
        hy4_fp8_b128_linear_bf16_kernel<<<dim3((N + 7) / 8, 1), 256>>>(x.d + t * K, w.d, sc.d, one.d + t * N, 1, N, K, 128, 128);
    }
    hy4_fp8_b128_linear_bf16_batch_kernel<T><<<(N + 3) / 4, 128>>>(x.d, w.d, sc.d, many.d, N, K, 128, 128);
    const auto expected = one.get();
    const bool has_residue = std::any_of(expected.begin(), expected.end(), [](__nv_bfloat16 v) { return __bfloat162float(v) != 0.0f; });
    check(has_residue && same_bits(expected, many.get()), "fp8 rows keep the single-row summation order");
}

template <int T>
void test_linear_rows() {
    const int N = 259;
    const int K = 1536;
    Buf<__nv_bfloat16> x(rand_bf16(static_cast<size_t>(T) * K, 1.0f));
    Buf<__nv_bfloat16> w(rand_bf16(static_cast<size_t>(N) * K, 0.02f));
    Buf<__nv_bfloat16> one(static_cast<size_t>(T) * N), many(static_cast<size_t>(T) * N);
    Buf<float> one_f(static_cast<size_t>(T) * N), many_f(static_cast<size_t>(T) * N);
    for (int t = 0; t < T; ++t) {
        hy4_bf16_gemv_kernel<false><<<(N + 7) / 8, 256>>>(x.d + t * K, w.d, one.d + t * N, N, K);
        hy4_bf16_gemv_kernel<true><<<(N + 7) / 8, 256>>>(x.d + t * K, w.d, one_f.d + t * N, N, K);
    }
    hy4_bf16_linear_batch_kernel<T, false><<<(N + 3) / 4, 128>>>(x.d, w.d, many.d, N, K);
    hy4_bf16_linear_batch_kernel<T, true><<<(N + 3) / 4, 128>>>(x.d, w.d, many_f.d, N, K);
    check(same_bits(one.get(), many.get()) && same_bits(one_f.get(), many_f.get()), "bf16 linear rows match single-row kernel");

    std::vector<uint8_t> codes(static_cast<size_t>(N) * K);
    for (auto& c : codes) {
        c = static_cast<uint8_t>(g_rng() & 0xFFu);
        if ((c & 0x7Fu) == 0x7Fu) c = 0x30u;
    }
    Buf<uint8_t> w8(codes);
    Buf<__nv_bfloat16> sc(rand_bf16(static_cast<size_t>((N + 127) / 128) * (K / 128), 0.01f));
    for (int t = 0; t < T; ++t) {
        hy4_fp8_b128_linear_bf16_kernel<<<dim3((N + 7) / 8, 1), 256>>>(x.d + t * K, w8.d, sc.d, one.d + t * N, 1, N, K, 128, 128);
    }
    hy4_fp8_b128_linear_bf16_batch_kernel<T><<<(N + 3) / 4, 128>>>(x.d, w8.d, sc.d, many.d, N, K, 128, 128);
    check(same_bits(one.get(), many.get()), "fp8 linear rows match single-row kernel");

    for (int t = 0; t < T; ++t) {
        hy4_dfly_fp8_b128_linear_f32_batch_kernel<1><<<(N + 3) / 4, 128>>>(x.d + t * K, w8.d, sc.d, one_f.d + t * N, N, K, 128, 128);
    }
    hy4_dfly_fp8_b128_linear_f32_batch_kernel<T><<<(N + 3) / 4, 128>>>(x.d, w8.d, sc.d, many_f.d, N, K, 128, 128);
    check(same_bits(one_f.get(), many_f.get()), "fp8 logits rows match single-row kernel");

    for (int t = 0; t < T; ++t) {
        hy4_fp8_b128_gate_up_swiglu_t1_kernel<<<(N + 3) / 4, 128>>>(x.d + t * K, w8.d, sc.d, w8.d, sc.d, one.d + t * N, N, K, 128, 128);
    }
    hy4_fp8_b128_gate_up_swiglu_batch_kernel<T><<<(N + 3) / 4, 128>>>(x.d, w8.d, sc.d, w8.d, sc.d, many.d, N, K, 128, 128);
    check(same_bits(one.get(), many.get()), "fp8 swiglu rows match single-row kernel");
}

void test_moe_rows(int T) {
    const int K_top = 16;
    const int E = 24;
    const int D = 1536;
    const int gs = 128;
    std::vector<int32_t> ids;
    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> perm(2 * E);
        for (int e = 0; e < 2 * E; ++e) perm[static_cast<size_t>(e)] = e;
        std::shuffle(perm.begin(), perm.end(), g_rng);
        perm[0] = 3;
        for (int k = 1; k < K_top; ++k) {
            if (perm[static_cast<size_t>(k)] == 3) perm[static_cast<size_t>(k)] = 2 * E - 1;
        }
        ids.insert(ids.end(), perm.begin(), perm.begin() + K_top);
    }
    auto rand_words = [](size_t n) {
        std::vector<uint32_t> w(n);
        for (auto& v : w) v = g_rng();
        return w;
    };
    Buf<int32_t> d_ids(ids);
    Buf<float> wts(rand_f32(ids.size(), 0.1f));
    Buf<__nv_bfloat16> lat(rand_bf16(static_cast<size_t>(T) * D, 1.0f));
    Buf<uint32_t> gu(rand_words(static_cast<size_t>(E) * 2 * D * (D / 8))), dn(rand_words(static_cast<size_t>(E) * D * (D / 8)));
    Buf<__nv_bfloat16> gu_s(rand_bf16(static_cast<size_t>(E) * 2 * D * (D / gs), 0.005f)), dn_s(rand_bf16(static_cast<size_t>(E) * D * (D / gs), 0.005f));
    Buf<__nv_bfloat16> act(static_cast<size_t>(T) * K_top * D);
    Buf<Hy4LatFixed> one(static_cast<size_t>(T) * D), again(static_cast<size_t>(T) * D), many(static_cast<size_t>(T) * D);
    auto solo = [&](Buf<Hy4LatFixed>& out) {
        for (int t = 0; t < T; ++t) {
            const size_t smem = static_cast<size_t>(D) * sizeof(__nv_bfloat16);
            const dim3 grid((D + 7) / 8, K_top, 1);
            hy4_ct_int4_moe_gate_up_swiglu_kernel<<<grid, 256, smem>>>(
                lat.d + t * D, d_ids.d + t * K_top, gu.d, gu_s.d, act.d, 1, K_top, 0, E, D, D, gs, 0.0f);
            hy4_ct_int4_moe_down_accum_kernel<<<grid, 256, smem>>>(
                act.d, d_ids.d + t * K_top, wts.d + t * K_top, dn.d, dn_s.d, out.d + t * D, 1, K_top, 0, E, D, D, gs);
        }
    };
    solo(one);
    solo(again);
    check(same_bits(one.get(), again.get()), "moe accumulation repeats bit for bit");

    Buf<int32_t> n_u(1), u_e(256), u_c(256), u_tk(256 * kHy4MaxShareRows);
    hy4_moe_dedup_small_t_kernel<<<1, 256>>>(d_ids.d, T, K_top, 0, E, n_u.d, u_e.d, u_c.d, u_tk.d);
    const dim3 grid((D + 3) / 4, 4 * T);
    hy4_ct_int4_moe_gate_up_swiglu_dedup_kernel<<<grid, 128>>>(
        lat.d, n_u.d, u_e.d, u_c.d, u_tk.d, gu.d, gu_s.d, act.d, K_top, D, D, gs, 0.0f);
    hy4_ct_int4_moe_down_accum_dedup_kernel<<<grid, 128>>>(
        act.d, wts.d, n_u.d, u_e.d, u_c.d, u_tk.d, dn.d, dn_s.d, many.d, K_top, D, D, gs);
    check(u_c.get()[0] > 0 && n_u.get()[0] <= E, "moe dedup table is bounded by the expert count");
    check(same_bits(one.get(), many.get()), "deduplicated moe rows match single-row experts");
}

void test_slot_isolation() {
    const int kSlots = 6;
    const int kMaxPos = 2600;
    const int kHeads = 5;
    const int kRank = 512;
    const int kRope = 64;
    const int kStride = kRank + kRope;
    const int kSparse = 2048;
    const std::vector<int32_t> slot = {4, 0, 2, 5};
    const std::vector<int32_t> pos = {0, 700, 2047, 2500};
    const int T = 4;

    std::vector<__nv_bfloat16*> table;
    std::vector<std::unique_ptr<Buf<__nv_bfloat16>>> kv;
    const __nv_bfloat16 nan = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
    for (int s = 0; s < kSlots; ++s) {
        std::vector<__nv_bfloat16> h(static_cast<size_t>(kMaxPos) * kStride, nan);
        for (int t = 0; t < T; ++t) {
            if (slot[static_cast<size_t>(t)] != s) continue;
            const auto live = rand_bf16(static_cast<size_t>(pos[static_cast<size_t>(t)]) * kStride, 0.5f);
            std::copy(live.begin(), live.end(), h.begin());
        }
        kv.push_back(std::make_unique<Buf<__nv_bfloat16>>(h));
        table.push_back(kv.back()->d);
    }
    Buf<__nv_bfloat16*> d_table(table);
    Buf<int32_t> d_slot(slot), d_pos(pos);
    Hy4RowMap rows;
    rows.d_pos = d_pos.d;
    rows.d_row_slot = d_slot.d;

    Buf<__nv_bfloat16> kv_a(rand_bf16(static_cast<size_t>(T) * kStride, 1.0f)), norm(rand_bf16(kRank, 1.0f));
    std::vector<std::vector<__nv_bfloat16>> before;
    for (const auto& b : kv) before.push_back(b->get());
    hy4_mla_prep_kv_rope_kernel<<<T, 256>>>(
        kv_a.d, norm.d, nullptr, d_table.d, T, rows, kMaxPos, kRank, kRope, 10000.0f, 1e-6f, true);
    bool writes_ok = true;
    for (int s = 0; s < kSlots; ++s) {
        auto expect = before[static_cast<size_t>(s)];
        for (int t = 0; t < T; ++t) {
            if (slot[static_cast<size_t>(t)] != s) continue;
            Buf<__nv_bfloat16> solo(expect);
            Hy4RowMap one;
            one.start_pos = pos[static_cast<size_t>(t)];
            hy4_mla_prep_kv_rope_kernel<<<1, 256>>>(
                kv_a.d + t * kStride, norm.d, solo.d, nullptr, 1, one, kMaxPos, kRank, kRope, 10000.0f, 1e-6f, true);
            expect = solo.get();
        }
        writes_ok = writes_ok && same_bits(expect, kv[static_cast<size_t>(s)]->get());
    }
    check(writes_ok, "kv write touches only the row's own slot and position");

    std::vector<int32_t> topk(static_cast<size_t>(T) * kSparse);
    for (size_t i = 0; i < topk.size(); ++i) {
        const int p = pos[i / kSparse];
        topk[i] = std::max(0, p - static_cast<int>(i % kSparse));
    }
    Buf<int32_t> d_topk(topk);
    Buf<__nv_bfloat16> q(rand_bf16(static_cast<size_t>(T) * kHeads * kStride, 0.5f));
    Buf<float> sink(rand_f32(kHeads, 1.0f));
    const size_t lat_row = static_cast<size_t>(kHeads) * kRank;
    for (const int window : {0, 512}) {
        const int32_t* sparse = window == 0 ? d_topk.d : nullptr;
        const int sparse_k = window == 0 ? kSparse : 0;
        Buf<__nv_bfloat16> many(T * lat_row), one(T * lat_row);
        hy4_mla_attn_decode_t1_kernel<<<dim3(kHeads, T), 256>>>(
            q.d, nullptr, d_table.d, sink.d, sparse, many.d, kHeads, rows, kMaxPos, window, sparse_k, 0.06f);
        for (int t = 0; t < T; ++t) {
            Hy4RowMap solo;
            solo.start_pos = pos[static_cast<size_t>(t)];
            hy4_mla_attn_decode_t1_kernel<<<dim3(kHeads, 1), 256>>>(
                q.d + static_cast<size_t>(t) * kHeads * kStride, table[static_cast<size_t>(slot[static_cast<size_t>(t)])], nullptr,
                sink.d, sparse != nullptr ? sparse + static_cast<size_t>(t) * kSparse : nullptr,
                one.d + t * lat_row, kHeads, solo, kMaxPos, window, sparse_k, 0.06f);
        }
        const auto m = many.get();
        bool finite = true;
        for (const auto& v : m) finite = finite && std::isfinite(__bfloat162float(v));
        check(finite, "attention never reads another slot or an unwritten position");
        check(same_bits(one.get(), m), "attention rows match single-slot decode");
    }
}

void test_index_pool_rows() {
    const int D = 128;
    const int R = 4;
    const int kSlots = 4;
    const int kMaxPos = 64;
    const int T = 3;
    const std::vector<int32_t> slot = {3, 1, 0};
    const std::vector<int32_t> pos = {7, 8, 31};
    const size_t tok_n = static_cast<size_t>(kMaxPos) * D;
    std::vector<std::unique_ptr<Buf<__nv_bfloat16>>> tok, pool, ref;
    std::vector<__nv_bfloat16*> tok_t, pool_t;
    for (int s = 0; s < kSlots; ++s) {
        tok.push_back(std::make_unique<Buf<__nv_bfloat16>>(rand_bf16(tok_n, 1.0f)));
        pool.push_back(std::make_unique<Buf<__nv_bfloat16>>(tok_n / R));
        ref.push_back(std::make_unique<Buf<__nv_bfloat16>>(tok_n / R));
        tok_t.push_back(tok.back()->d);
        pool_t.push_back(pool.back()->d);
    }
    Buf<__nv_bfloat16*> d_tok(tok_t), d_pool(pool_t);
    Buf<int32_t> d_slot(slot), d_pos(pos);
    Buf<float> kvp(rand_f32(static_cast<size_t>(D) * D, 0.1f)), kgp(rand_f32(static_cast<size_t>(D) * D, 0.1f));
    Buf<float> ape(rand_f32(static_cast<size_t>(R) * D, 0.1f)), key_norm(rand_f32(D, 1.0f));
    Hy4RowMap rows;
    rows.d_pos = d_pos.d;
    rows.d_row_slot = d_slot.d;
    const Hy4IndexRope rope{64, 1e7f, true};
    hy4_indexpool_gated_pool_rows_kernel<<<T, D>>>(
        d_tok.d, kvp.d, kgp.d, ape.d, key_norm.d, d_pool.d, rows, T, kMaxPos, R, D, 1e-6f, rope);
    for (int t = 0; t < T; ++t) {
        const int p = pos[static_cast<size_t>(t)];
        const size_t s = static_cast<size_t>(slot[static_cast<size_t>(t)]);
        if ((p + 1) % R != 0) continue;
        hy4_indexpool_gated_pool_kernel<<<1, D>>>(
            tok[s]->d, kvp.d, kgp.d, ape.d, key_norm.d, ref[s]->d, p / R, 1, kMaxPos, R, D, 1e-6f, rope);
    }
    bool ok = true;
    for (size_t s = 0; s < kSlots; ++s) ok = ok && same_bits(ref[s]->get(), pool[s]->get());
    check(ok, "index pool updates only slots that complete a group");
}

/** Weights and rows read by the Engram gate kernels. */
struct EngramGateCase {
    int hc;
    int H;
    std::vector<__nv_bfloat16> proj, bias, key_norm, query_norm, pre_gamma, scales, res;
};

std::vector<__nv_bfloat16> to_bf16(const float* v, size_t n) {
    std::vector<__nv_bfloat16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __float2bfloat16(v[i]);
    return out;
}

std::vector<float> to_f32(const std::vector<__nv_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

/** Runs the vectorized (`fast`) or general Engram gate kernel over all rows of `c`. */
std::vector<float> run_engram_gate(const EngramGateCase& c, bool fast) {
    const int T = static_cast<int>(c.res.size() / (static_cast<size_t>(c.hc) * c.H));
    Buf<__nv_bfloat16> proj(c.proj), bias(c.bias), kn(c.key_norm), qn(c.query_norm), pg(c.pre_gamma), sc(c.scales), res(c.res);
    if (fast) {
        const int blk = (((c.H >> 3) + 31) / 32) * 32;
        hy4_engram_gate_add_t1_kernel<<<T, blk>>>(
            proj.d, bias.d, kn.d, qn.d, pg.d, sc.d, res.d, c.hc, c.H, ink::kHy4EngramNormEps);
    } else {
        hy4_engram_gate_add_kernel<<<T, 256>>>(
            proj.d, bias.d, kn.d, qn.d, pg.d, sc.d, res.d, T, c.hc, c.H, ink::kHy4EngramNormEps);
    }
    return to_f32(res.get());
}

/** Compares BF16 kernel rows with FP32 references within one BF16 rounding step. */
bool within_bf16(const std::vector<float>& got, const float* want) {
    for (size_t i = 0; i < got.size(); ++i) {
        if (!(std::fabs(got[i] - want[i]) <= 0.0045f * std::fabs(want[i]) + 2e-4f)) return false;
    }
    return true;
}

/** Checks both Engram gate kernels against upstream outputs. */
void test_engram_gate_golden() {
    namespace g = hy4_engram_golden;
    EngramGateCase c;
    c.hc = g::kHc;
    c.H = g::kH;
    c.proj = to_bf16(g::kProj, std::size(g::kProj));
    c.bias = to_bf16(g::kProjBias, std::size(g::kProjBias));
    c.key_norm = to_bf16(g::kKeyNorm, std::size(g::kKeyNorm));
    c.query_norm = to_bf16(g::kQueryNorm, std::size(g::kQueryNorm));
    c.pre_gamma = to_bf16(g::kPreGamma, std::size(g::kPreGamma));
    c.scales = to_bf16(g::kStreamScales, std::size(g::kStreamScales));
    c.res = to_bf16(g::kResidual, std::size(g::kResidual));
    check(within_bf16(run_engram_gate(c, true), g::kExpected), "engram gate (vectorized) matches upstream");
    check(within_bf16(run_engram_gate(c, false), g::kExpected), "engram gate (general) matches upstream");
}

/** Checks that rows with an RMS of 1e-4 keep the FP32 epsilon in the gate's value norm, and that a NaN key reaches the residual. */
void test_engram_gate_edge_values() {
    EngramGateCase c;
    c.hc = 1;
    c.H = 256;
    const size_t H = static_cast<size_t>(c.H);
    const __nv_bfloat16 one = __float2bfloat16(1.0f);
    const __nv_bfloat16 zero = __float2bfloat16(0.0f);
    c.proj.assign(2 * H, zero);
    std::fill(c.proj.begin() + static_cast<std::ptrdiff_t>(H), c.proj.end(), __float2bfloat16(1e-4f));
    c.bias.assign(2 * H, zero);
    c.key_norm.assign(H, one);
    c.query_norm.assign(H, one);
    c.pre_gamma.assign(H, one);
    c.scales.assign(H, zero);
    c.res.assign(H, zero);
    const std::vector<float> want(H, 0.5f * 0.278197f);
    EngramGateCase bad = c;
    bad.key_norm[0] = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
    for (const bool fast : {true, false}) {
        check(within_bf16(run_engram_gate(c, fast), want.data()), "engram gate keeps the FP32 epsilon on small rows");
        const std::vector<float> got = run_engram_gate(bad, fast);
        check(std::all_of(got.begin(), got.end(), [](float v) { return std::isnan(v); }), "engram gate propagates NaN");
    }
}

/** Checks the lookup RMSNorm on a small BF16 row, and that a missing row gives zeros. */
void test_engram_lookup_epsilon() {
    constexpr int D = 96;
    Buf<int32_t> hashes(std::vector<int32_t>{1, -1});
    std::vector<__nv_bfloat16> rows(2 * D, __float2bfloat16(1.0f));
    std::fill(rows.begin() + D, rows.end(), __float2bfloat16(1e-4f));
    Buf<__nv_bfloat16> table(rows), norms(std::vector<__nv_bfloat16>(D, __float2bfloat16(1.0f))), out(size_t{2} * D);
    const dim3 grid(1, 2);
    hy4_engram_lookup_norm_kernel<<<grid, D>>>(
        hashes.d, table.d, nullptr, norms.d, out.d, 2, 1, 0, 1, int64_t{0}, int64_t{2}, D, false, ink::kHy4EngramNormEps);
    std::vector<float> want(2 * D, 0.0f);
    std::fill(want.begin(), want.begin() + D, 0.278197f);
    check(within_bf16(to_f32(out.get()), want.data()), "engram lookup keeps the FP32 epsilon on small rows");
}

/** Checks both Engram gate kernels against the host reference at the model width, with checkpoint-like scales. */
void test_engram_gate_rows(int T) {
    EngramGateCase c;
    c.hc = 4;
    c.H = 3072;
    const size_t H = static_cast<size_t>(c.H);
    c.proj = rand_bf16(static_cast<size_t>(T) * 5 * H, 1.0f);
    c.bias = rand_bf16(5 * H, 0.1f);
    c.key_norm = rand_bf16(4 * H, 1.0f);
    c.query_norm = rand_bf16(4 * H, 1.0f);
    c.pre_gamma = rand_bf16(H, 0.5f);
    c.scales = rand_bf16(4 * H, 0.01f);
    c.res = rand_bf16(static_cast<size_t>(T) * 4 * H, 1.0f);
    const float mean[4] = {-0.007f, -1.1f, -0.18f, 0.005f};
    for (size_t s = 0; s < 4; ++s) {
        for (size_t d = 0; d < H; ++d) {
            auto& v = c.scales[s * H + d];
            v = __float2bfloat16(__bfloat162float(v) + mean[s]);
        }
    }
    const auto proj = to_f32(c.proj), bias = to_f32(c.bias), kn = to_f32(c.key_norm), qn = to_f32(c.query_norm);
    const auto pg = to_f32(c.pre_gamma), sc = to_f32(c.scales);
    std::vector<float> want = to_f32(c.res);
    ink::hy4_flash_ref::engram_gate_add_ref(
        proj.data(), bias.data(), kn.data(), qn.data(), pg.data(), sc.data(), T, c.hc, c.H, ink::kHy4EngramNormEps, want.data());
    char msg[96];
    if (T <= kHy4MaxShareRows) {
        snprintf(msg, sizeof(msg), "engram gate (vectorized) matches reference, T=%d", T);
        check(within_bf16(run_engram_gate(c, true), want.data()), msg);
    }
    snprintf(msg, sizeof(msg), "engram gate (general) matches reference, T=%d", T);
    check(within_bf16(run_engram_gate(c, false), want.data()), msg);
}

/** Repeats each rotary position for the time, height and width axes. */
std::vector<int32_t> same_on_all_axes(const std::vector<int32_t>& positions) {
    std::vector<int32_t> thw;
    for (const int32_t p : positions) thw.insert(thw.end(), 3u, p);
    return thw;
}

/** IndexPool weights and FP32 references, with BF16 rounding at the same places as the upstream BF16 chain. */
struct IndexPoolCase {
    static constexpr int kDim = 128;
    static constexpr int kRope = 64;
    static constexpr int kHeads = 16;
    static constexpr int kRatio = 4;
    static constexpr int kBudget = 2048;
    static constexpr float kTheta = 1e7f;
    static constexpr float kEps = 1e-5f;
    std::vector<float> value_w = rand_f32(kDim * kDim, 0.1f);
    std::vector<float> gate_w = rand_f32(kDim * kDim, 0.1f);
    std::vector<float> ape = rand_f32(kRatio * kDim, 0.3f);
    std::vector<float> key_norm = rand_f32(kDim, 1.0f);
    Buf<float> d_value{value_w}, d_gate{gate_w}, d_ape{ape}, d_key_norm{key_norm};

    static float round_bf16(float v) { return __bfloat162float(__float2bfloat16(v)); }

    /** Returns the rotated key of one group from its `[R, D]` token keys. */
    std::vector<float> key(const __nv_bfloat16* tokens, int rope_pos) const {
        std::vector<float> vg(kRatio * 2 * kDim);
        for (int r = 0; r < kRatio; ++r) {
            for (int d = 0; d < kDim; ++d) {
                double v = 0.0;
                double z = 0.0;
                for (int j = 0; j < kDim; ++j) {
                    const float x = __bfloat162float(tokens[r * kDim + j]);
                    v += static_cast<double>(x) * value_w[d * kDim + j];
                    z += static_cast<double>(x) * gate_w[d * kDim + j];
                }
                vg[r * 2 * kDim + d] = static_cast<float>(v);
                vg[r * 2 * kDim + kDim + d] = static_cast<float>(z);
            }
        }
        std::vector<float> out(kDim);
        ink::hy4_flash_ref::indexpool_gated_pool(vg.data(), ape.data(), key_norm.data(), out.data(), kRatio, kDim, kEps);
        for (auto& x : out) x = round_bf16(x);
        ink::hy4_flash_ref::indexpool_rope(out.data(), kDim, kRope, rope_pos, kTheta);
        for (auto& x : out) x = round_bf16(x);
        return out;
    }

    /** Returns the reference scores of the groups before the token at index `pos`. */
    static std::vector<float> scores(
        const __nv_bfloat16* query, const __nv_bfloat16* weight, const std::vector<__nv_bfloat16>& keys, int pos, int rope_pos) {
        std::vector<float> q(kHeads * kDim);
        for (size_t i = 0; i < q.size(); ++i) q[i] = __bfloat162float(query[i]);
        for (int h = 0; h < kHeads; ++h) ink::hy4_flash_ref::indexpool_rope(&q[h * kDim], kDim, kRope, rope_pos, kTheta);
        for (auto& x : q) x = round_bf16(x);
        std::vector<float> w(kHeads);
        for (int h = 0; h < kHeads; ++h) w[h] = __bfloat162float(weight[h]);
        std::vector<float> k(static_cast<size_t>(pos / kRatio) * kDim);
        for (size_t i = 0; i < k.size(); ++i) k[i] = __bfloat162float(keys[i]);
        return ink::hy4_flash_ref::indexpool_scores(q.data(), w.data(), k.data(), pos / kRatio, kHeads, kDim);
    }

    /** Checks one selected row: own causal tokens, whole earlier groups, full width, -1 only at the end, and best scores. */
    static bool selection_ok(const int32_t* row, const std::vector<float>& ref, int pos) {
        const int own = pos / kRatio;
        const int own_len = pos - own * kRatio + 1;
        const int prior = std::min(own, (kBudget - kRatio) / kRatio);
        std::vector<int32_t> got(row, row + kBudget);
        for (int i = own_len + prior * kRatio; i < kBudget; ++i) {
            if (got[static_cast<size_t>(i)] != -1) return false;
        }
        got.resize(static_cast<size_t>(own_len + prior * kRatio));
        std::sort(got.begin(), got.end());
        for (int r = 0; r < own_len; ++r) {
            if (got[got.size() - 1u - static_cast<size_t>(r)] != pos - r) return false;
        }
        std::vector<char> chosen(static_cast<size_t>(own), 0);
        for (int i = 0; i < prior; ++i) {
            const int g = got[static_cast<size_t>(i * kRatio)] / kRatio;
            if (g < 0 || g >= own || chosen[static_cast<size_t>(g)] != 0) return false;
            for (int r = 0; r < kRatio; ++r) {
                if (got[static_cast<size_t>(i * kRatio + r)] != g * kRatio + r) return false;
            }
            chosen[static_cast<size_t>(g)] = 1;
        }
        float low = std::numeric_limits<float>::infinity();
        float high = -low;
        float peak = 0.0f;
        for (int g = 0; g < own; ++g) {
            const float v = ref[static_cast<size_t>(g)];
            peak = std::max(peak, std::fabs(v));
            if (chosen[static_cast<size_t>(g)] != 0) low = std::min(low, v);
            else high = std::max(high, v);
        }
        return low >= high - 1e-4f * peak;
    }
};

/** Checks both pooling kernels against the reference, with a wrapped token-key ring and with separate rotary positions. */
void test_index_pool_keys_match_reference() {
    using C = IndexPoolCase;
    const C c;
    const int cap = 64;
    const int first = 510;
    const int groups = 12;
    const auto ring = rand_bf16(static_cast<size_t>(cap) * C::kDim, 1.0f);
    std::vector<int32_t> shifted(groups), row_pos(groups), row_slot(groups, 1);
    for (int i = 0; i < groups; ++i) {
        shifted[i] = 77 + 5 * i;
        row_pos[i] = (first + i) * C::kRatio + C::kRatio - 1;
    }
    Buf<__nv_bfloat16> tok(ring), unused(1);
    Buf<int32_t> d_shift(same_on_all_axes(shifted)), d_pos(row_pos), d_slot(row_slot);
    const size_t pool_n = static_cast<size_t>(first + groups) * C::kDim;
    for (const bool separate : {false, true}) {
        const Hy4IndexRope rope{C::kRope, C::kTheta, true, Hy4RopeRows{separate ? d_shift.d : nullptr}};
        Buf<__nv_bfloat16> range(pool_n), by_row(pool_n);
        hy4_indexpool_gated_pool_kernel<<<groups, C::kDim>>>(
            tok.d, c.d_value.d, c.d_gate.d, c.d_ape.d, c.d_key_norm.d, range.d, first, groups, cap, C::kRatio, C::kDim, C::kEps, rope);
        Buf<__nv_bfloat16*> tok_table(std::vector<__nv_bfloat16*>{unused.d, tok.d});
        Buf<__nv_bfloat16*> pool_table(std::vector<__nv_bfloat16*>{unused.d, by_row.d});
        Hy4RowMap rows;
        rows.d_pos = d_pos.d;
        rows.d_row_slot = d_slot.d;
        hy4_indexpool_gated_pool_rows_kernel<<<groups, C::kDim>>>(
            tok_table.d, c.d_value.d, c.d_gate.d, c.d_ape.d, c.d_key_norm.d, pool_table.d, rows, groups, cap, C::kRatio, C::kDim, C::kEps, rope);
        const auto got = range.get();
        double worst = 0.0;
        for (int i = 0; i < groups; ++i) {
            const int g = first + i;
            const auto want = c.key(&ring[static_cast<size_t>((g * C::kRatio) % cap) * C::kDim], separate ? shifted[i] : g * C::kRatio);
            double diff = 0.0;
            double norm = 0.0;
            for (int d = 0; d < C::kDim; ++d) {
                const double e = __bfloat162float(got[static_cast<size_t>(g) * C::kDim + d]) - want[d];
                diff += e * e;
                norm += static_cast<double>(want[d]) * want[d];
            }
            const double err = std::sqrt(diff / norm);
            worst = std::isfinite(err) ? std::max(worst, err) : std::numeric_limits<double>::infinity();
        }
        char what[128];
        snprintf(what, sizeof(what), "index pool keys match reference, %s positions, err=%.2e", separate ? "rotary" : "token", worst);
        check(worst < 1e-2, what);
        check(same_bits(got, by_row.get()), "row-wise index pool keys match the range kernel");
    }
}

/** Checks the selection for prefill chunks, single-token decode and packed rows of several slots. */
void test_index_pool_selection_matches_reference() {
    using C = IndexPoolCase;
    const int kGroups = 900;
    std::vector<std::vector<__nv_bfloat16>> keys;
    std::vector<std::unique_ptr<Buf<__nv_bfloat16>>> d_keys;
    std::vector<__nv_bfloat16*> table;
    for (int s = 0; s < 3; ++s) {
        keys.push_back(rand_bf16(static_cast<size_t>(kGroups) * C::kDim, 1.0f));
        for (size_t i = 100u * C::kDim; s == 2 && i < keys.back().size(); ++i) keys.back()[i] = keys.back()[i - 100u * C::kDim];
        d_keys.push_back(std::make_unique<Buf<__nv_bfloat16>>(keys.back()));
        table.push_back(d_keys.back()->d);
    }
    Buf<__nv_bfloat16*> d_table(table);
    const auto run = [&](const char* name, std::vector<int32_t> pos, std::vector<int32_t> slot, std::vector<int32_t> rope_pos) {
        const int T = static_cast<int>(pos.size());
        const auto q = rand_bf16(static_cast<size_t>(T) * C::kHeads * C::kDim, 1.0f);
        const auto w = rand_bf16(static_cast<size_t>(T) * C::kHeads, 1.0f);
        Buf<__nv_bfloat16> dq(q), dw(w);
        Buf<float> scores(static_cast<size_t>(T) * kGroups);
        Buf<int32_t> out(static_cast<size_t>(T) * C::kBudget), d_pos(pos), d_slot(slot.empty() ? std::vector<int32_t>(1) : slot);
        Buf<int32_t> d_rope(rope_pos.empty() ? std::vector<int32_t>(1) : same_on_all_axes(rope_pos));
        Hy4RowMap rows;
        rows.start_pos = pos[0];
        if (!slot.empty()) {
            rows.d_pos = d_pos.d;
            rows.d_row_slot = d_slot.d;
        }
        const Hy4IndexRope rope{C::kRope, C::kTheta, true, Hy4RopeRows{rope_pos.empty() ? nullptr : d_rope.d}};
        launch_hy4_indexpool_topk(
            dq.d, dw.d, d_keys[0]->d, d_table.d, scores.d, out.d, T, *std::max_element(pos.begin(), pos.end()) + 1, rows,
            C::kHeads, C::kDim, C::kRatio, C::kBudget, kGroups, rope, nullptr);
        const auto got = out.get();
        const auto device_scores = scores.get();
        const auto rotated = dq.get();
        bool same_scores = true;
        int bad = 0;
        bool ordered = true;
        for (int t = 0; t < T; ++t) {
            const size_t ti = static_cast<size_t>(t);
            const auto row = device_scores.begin() + static_cast<std::ptrdiff_t>(ti) * kGroups;
            const auto& slot_keys = keys[slot.empty() ? 0u : static_cast<size_t>(slot[ti])];
            for (int g = 0; g < pos[ti] / C::kRatio; ++g) {
                float total = 0.0f;
                for (int h = 0; h < C::kHeads; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < C::kDim; ++d) {
                        dot = std::fma(
                            __bfloat162float(rotated[(ti * C::kHeads + static_cast<size_t>(h)) * C::kDim + static_cast<size_t>(d)]),
                            __bfloat162float(slot_keys[static_cast<size_t>(g) * C::kDim + static_cast<size_t>(d)]), dot);
                    }
                    total = std::fma(__bfloat162float(w[ti * C::kHeads + static_cast<size_t>(h)]), std::fmax(dot, 0.0f), total);
                }
                same_scores = same_scores && std::memcmp(&total, &row[g], sizeof(float)) == 0;
            }
            const auto want = ink::hy4_flash_ref::indexpool_select(
                {row, row + pos[ti] / C::kRatio}, pos[ti], C::kRatio, C::kBudget);
            ordered = ordered && std::equal(want.begin(), want.end(), got.begin() + static_cast<std::ptrdiff_t>(ti) * C::kBudget);
            const auto ref = C::scores(
                &q[ti * C::kHeads * C::kDim], &w[ti * C::kHeads], keys[slot.empty() ? 0u : static_cast<size_t>(slot[ti])], pos[ti],
                rope_pos.empty() ? pos[ti] : rope_pos[ti]);
            if (!C::selection_ok(&got[ti * C::kBudget], ref, pos[ti])) ++bad;
        }
        char what[160];
        snprintf(what, sizeof(what), "index pool selection matches reference: %s (%d of %d rows wrong)", name, bad, T);
        check(bad == 0, what);
        check(same_scores, (std::string("index pool scores have the bits of one ordered sum per head: ") + name).c_str());
        check(ordered, (std::string("index pool selection is in score order, the lower group first among equals: ") + name).c_str());
    };
    const auto range = [](int start, int T) {
        std::vector<int32_t> v(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) v[static_cast<size_t>(t)] = start + t;
        return v;
    };
    run("prefill chunk across the budget", range(2030, 40), {}, {});
    run("prefill chunk", range(3000, 64), {}, {});
    for (int r = 0; r < C::kRatio; ++r) run("single-token decode", {3200 + r}, {}, {});
    run("packed rows of three slots", {3003, 2047, 2048, 2501, 3595, 3596}, {2, 0, 0, 1, 1, 1}, {});
    run("slot with equal groups", {3003, 3590, 410}, {2, 2, 2}, {});
    run("packed rows at the start of a slot", {0, 3, 5, 3003}, {0, 1, 2, 0}, {});
    run("rotary positions apart from token indices", range(3000, 8), {}, {90, 91, 92, 93, 400, 401, 402, 403});
    run("packed rows with rotary positions", {2999, 3000, 2600}, {1, 1, 2}, {12, 13, 5000});
}

/** Checks the selection on scores that a model should not produce: ties, signed zeros, infinities and NaN. */
void test_index_pool_selection_special_scores() {
    using C = IndexPoolCase;
    const int kGroups = 900;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 gen(5);
    const auto fill = [&](std::vector<float> values) {
        std::vector<float> row(static_cast<size_t>(kGroups));
        for (float& v : row) v = values[gen() % values.size()];
        return row;
    };
    std::vector<float> few = fill({-inf, nan});
    for (const size_t g : {3u, 77u, 255u, 256u, 640u, 899u}) few[g] = static_cast<float>(g % 5u) - 2.0f;
    for (const auto& [name, row] : {
             std::pair{"signed zeros and infinities", fill({0.0f, -0.0f, 1.0f, -1.0f, inf, -inf, nan})},
             std::pair{"one value", fill({2.5f})},
             std::pair{"no usable score", fill({-inf, nan})},
             std::pair{"fewer usable scores than wanted", few}}) {
        const int pos = kGroups * C::kRatio + 2;
        std::vector<int32_t> want;
        for (int p = kGroups * C::kRatio; p <= pos; ++p) want.push_back(p);
        std::vector<bool> used(row.size());
        for (int k = 0; k < (C::kBudget - C::kRatio) / C::kRatio; ++k) {
            int best = -1;
            float best_score = -inf;
            for (int g = 0; g < kGroups; ++g) {
                if (!used[static_cast<size_t>(g)] && row[static_cast<size_t>(g)] > best_score) {
                    best = g;
                    best_score = row[static_cast<size_t>(g)];
                }
            }
            if (best < 0) break;
            used[static_cast<size_t>(best)] = true;
            for (int r = 0; r < C::kRatio; ++r) want.push_back(best * C::kRatio + r);
        }
        want.resize(static_cast<size_t>(C::kBudget), -1);
        Buf<float> scores(row);
        Buf<int32_t> out(static_cast<size_t>(C::kBudget));
        Hy4RowMap rows;
        rows.start_pos = pos;
        hy4_indexpool_topk_kernel<<<1, 256>>>(scores.d, out.d, rows, C::kRatio, C::kBudget, kGroups);
        check(out.get() == want, (std::string("index pool selection: ") + name).c_str());
    }
}

/** Checks that chunked prefill, decode steps and packed rows build the same keys and selections across a wrapped ring. */
void test_index_pool_prefill_matches_decode() {
    using C = IndexPoolCase;
    const C c;
    const int cap = 256;
    const int kPrompt = 2300;
    const int kEnd = kPrompt + kIndexScoreRows + 8;
    const int kGroups = kEnd / C::kRatio;
    const Hy4IndexRope rope{C::kRope, C::kTheta, true};
    Buf<__nv_bfloat16> raw(rand_bf16(static_cast<size_t>(kEnd) * C::kDim, 1.0f)), norm(rand_bf16(C::kDim, 1.0f));
    const auto q = rand_bf16(static_cast<size_t>(kEnd - kPrompt) * C::kHeads * C::kDim, 1.0f);
    Buf<__nv_bfloat16> w(rand_bf16(static_cast<size_t>(kEnd - kPrompt) * C::kHeads, 1.0f));
    const size_t pool_n = static_cast<size_t>(kGroups) * C::kDim;
    struct Out {
        std::vector<__nv_bfloat16> keys;
        std::vector<int32_t> topk;
    };
    const auto run = [&](int step, bool packed, bool device_pos = false) {
        Buf<__nv_bfloat16> ring(static_cast<size_t>(cap) * C::kDim), pool(pool_n), dq(q);
        Buf<__nv_bfloat16*> ring_t(std::vector<__nv_bfloat16*>{ring.d}), pool_t(std::vector<__nv_bfloat16*>{pool.d});
        Buf<float> scores(static_cast<size_t>(kEnd - kPrompt) * kGroups);
        Buf<int32_t> topk(static_cast<size_t>(kEnd - kPrompt) * C::kBudget);
        for (int at = 0; at < kEnd;) {
            const bool prompt = at < kPrompt;
            const int T = prompt ? std::min(100, kPrompt - at) : std::min(step, kEnd - at);
            std::vector<int32_t> pos(static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) pos[static_cast<size_t>(t)] = at + t;
            Buf<int32_t> d_pos(pos), d_slot(static_cast<size_t>(T));
            Hy4RowMap rows;
            rows.start_pos = at;
            const bool by_row = packed && !prompt;
            if (by_row) {
                rows.d_pos = d_pos.d;
                rows.d_row_slot = d_slot.d;
            } else if (device_pos) {
                rows.start_pos = 0;
                rows.d_pos = d_pos.d;
            }
            hy4_indexpool_token_k_kernel<<<T, 128>>>(
                raw.d + static_cast<size_t>(at) * C::kDim, norm.d, ring.d, ring_t.d, T, rows, cap, C::kDim, C::kEps);
            const int g0 = at / C::kRatio;
            const int g1 = (at + T) / C::kRatio;
            if (by_row) {
                hy4_indexpool_gated_pool_rows_kernel<<<T, C::kDim>>>(
                    ring_t.d, c.d_value.d, c.d_gate.d, c.d_ape.d, c.d_key_norm.d, pool_t.d, rows, T, cap, C::kRatio, C::kDim, C::kEps, rope);
            } else if (g1 > g0) {
                hy4_indexpool_gated_pool_kernel<<<g1 - g0, C::kDim>>>(
                    ring.d, c.d_value.d, c.d_gate.d, c.d_ape.d, c.d_key_norm.d, pool.d, g0, g1 - g0, cap, C::kRatio, C::kDim, C::kEps, rope);
            }
            if (!prompt) {
                const size_t row = static_cast<size_t>(at - kPrompt);
                launch_hy4_indexpool_topk(
                    dq.d + row * C::kHeads * C::kDim, w.d + row * C::kHeads, pool.d, pool_t.d, scores.d, topk.d + row * C::kBudget, T,
                    at + T, rows, C::kHeads, C::kDim, C::kRatio, C::kBudget, kGroups, rope, nullptr);
            }
            cuda_ok(cudaDeviceSynchronize());
            at += T;
        }
        return Out{pool.get(), topk.get()};
    };
    const Out chunk = run(kEnd - kPrompt, false);
    const Out device = run(kEnd - kPrompt, false, true);
    check(same_bits(chunk.keys, device.keys) && same_bits(chunk.topk, device.topk), "a position on the GPU selects like one on the host");
    for (const auto& [step, packed, name] : {std::tuple{1, false, "single-token decode"}, std::tuple{5, true, "packed rows"}}) {
        const Out other = run(step, packed);
        check(same_bits(chunk.keys, other.keys), (std::string("index pool keys of a prefill chunk match ") + name).c_str());
        check(same_bits(chunk.topk, other.topk), (std::string("index pool selection of a prefill chunk matches ") + name).c_str());
    }
}

/** Checks that BF16 and FP8 attention and the drafter's reuse list read exactly the selected tokens. */
void test_index_pool_selection_consumers() {
    using C = IndexPoolCase;
    const int kRank = 512;
    const int kStride = 576;
    const int kHeads = 3;
    const int pos = 3003;
    const int kGroups = pos / C::kRatio + 1;
    Buf<__nv_bfloat16> dq(rand_bf16(C::kHeads * C::kDim, 1.0f)), dw(rand_bf16(C::kHeads, 1.0f));
    Buf<__nv_bfloat16> keys(rand_bf16(static_cast<size_t>(kGroups) * C::kDim, 1.0f));
    Buf<float> scores(kGroups);
    Buf<int32_t> topk(C::kBudget);
    Hy4RowMap rows;
    rows.start_pos = pos;
    launch_hy4_indexpool_topk(
        dq.d, dw.d, keys.d, nullptr, scores.d, topk.d, 1, pos + 1, rows, C::kHeads, C::kDim, C::kRatio, C::kBudget, kGroups,
        Hy4IndexRope{C::kRope, C::kTheta, true}, nullptr);
    const auto sel = topk.get();
    std::vector<char> live(static_cast<size_t>(pos) + 1u, 0);
    for (const int32_t p : sel) {
        if (p >= 0 && p <= pos) live[static_cast<size_t>(p)] = 1;
    }
    Buf<__nv_bfloat16> q(rand_bf16(static_cast<size_t>(kHeads) * kStride, 0.2f));
    Buf<float> sink(rand_f32(kHeads, 1.0f));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const auto finite = [&](int poisoned) {
        std::vector<__nv_bfloat16> kv = rand_bf16(static_cast<size_t>(pos + 1) * kStride, 0.2f);
        std::vector<uint8_t> kv8(static_cast<size_t>(pos + 1) * kStride, 0x38u);
        std::vector<float> scale(static_cast<size_t>(pos + 1) * 2u, 0.1f);
        for (int p = 0; p <= pos; ++p) {
            if (live[static_cast<size_t>(p)] != 0 && p != poisoned) continue;
            std::fill_n(kv.begin() + static_cast<std::ptrdiff_t>(p) * kStride, kStride, __float2bfloat16(nan));
            scale[static_cast<size_t>(p) * 2u] = scale[static_cast<size_t>(p) * 2u + 1u] = nan;
        }
        Buf<__nv_bfloat16> d_kv(kv);
        Buf<uint8_t> d_kv8(kv8);
        Buf<float> d_scale(scale);
        std::vector<bool> ok;
        for (int path = 0; path < 4; ++path) {
            Buf<__nv_bfloat16> lat(static_cast<size_t>(kHeads) * kRank);
            const dim3 grid(kHeads, 1);
            if (path == 0) {
                hy4_mla_attn_decode_t1_kernel<<<grid, 256>>>(
                    q.d, d_kv.d, nullptr, sink.d, topk.d, lat.d, kHeads, rows, pos + 1, 0, C::kBudget, 0.06f);
            } else if (path == 1) {
                hy4_mla_attn_decode_t1_fp8_kernel<<<grid, 256>>>(
                    q.d, d_kv8.d, nullptr, d_scale.d, nullptr, sink.d, topk.d, lat.d, kHeads, rows, pos + 1, 0, C::kBudget, 0.06f);
            } else if (path == 2) {
                hy4_mla_attn_kernel<<<grid, 256>>>(
                    q.d, d_kv.d, nullptr, sink.d, topk.d, lat.d, 1, kHeads, rows, pos + 1, kRank, 64, 0, C::kBudget, 0.06f);
            } else {
                hy4_mla_attn_fp8_kernel<<<grid, 256>>>(
                    q.d, d_kv8.d, nullptr, d_scale.d, nullptr, sink.d, topk.d, lat.d, 1, kHeads, rows, pos + 1, kRank, 64, 0, C::kBudget, 0.06f);
            }
            bool all = true;
            for (const auto& v : lat.get()) all = all && std::isfinite(__bfloat162float(v));
            ok.push_back(all);
        }
        return ok;
    };
    const auto clean = finite(-1);
    const auto poisoned = finite(pos - 3);
    const char* names[] = {"bf16 decode", "fp8 decode", "bf16 multi-token", "fp8 multi-token"};
    for (size_t i = 0; i < clean.size(); ++i) {
        check(clean[i], (std::string("attention reads only selected tokens: ") + names[i]).c_str());
        check(!poisoned[i], (std::string("attention reads the query's own group: ") + names[i]).c_str());
    }

    const int kLocal = 512;
    const int kQ = 4;
    const int anchor = pos + 1;
    const int width = C::kBudget + kLocal + kQ;
    Buf<int32_t> reuse(static_cast<size_t>(kQ) * width);
    hy4_dfly_build_reuse_indices_kernel<<<dim3((width + 255) / 256, kQ), 256>>>(topk.d, reuse.d, C::kBudget, kLocal, kQ, anchor);
    const auto got = reuse.get();
    bool ok = true;
    for (int t = 0; t < kQ; ++t) {
        std::vector<int32_t> row;
        for (int i = 0; i < width; ++i) {
            const int32_t p = got[static_cast<size_t>(t) * width + i];
            if (p >= 0) row.push_back(p);
        }
        std::sort(row.begin(), row.end());
        std::vector<int32_t> want;
        for (int p = 0; p < anchor - kLocal; ++p) {
            if (live[static_cast<size_t>(p)] != 0) want.push_back(p);
        }
        for (int p = anchor - kLocal; p <= anchor + t; ++p) want.push_back(p);
        ok = ok && row == want;
    }
    check(ok, "drafter reuse list holds each selected token once plus the local window");
}

}

/** Checks attention as matrix products over shared KV rows against the FP32 kernel that works per token and head. */
void test_shared_attention_matches_per_token() {
    const SharedAttentionShape shape{6, 512, 64};
    const int kTokens = 100;
    const int kSelected = 700;
    const int stride = shape.rank + shape.rope;
    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
        check(false, "cublas handle");
        return;
    }
    const size_t head_rows = static_cast<size_t>(kTokens) * shape.heads;
    Buf<__nv_bfloat16> q(rand_bf16(head_rows * stride, 1.0f));
    Buf<float> sink(rand_f32(static_cast<size_t>(shape.heads), 1.0f));
    struct Case {
        const char* name;
        int start;
        int window;
        int positions;
        bool fp8;
        int capacity;
    };
    for (const Case& c : {Case{"window across the end of the ring", 5000, 512, 0, true, 1536}, Case{"window at the start", 0, 512, 0, true, 1536},
                          Case{"all earlier tokens", 900, 0, 0, true, 2048}, Case{"1024 earlier tokens", 924, 0, 0, true, 2048},
                          Case{"BF16 window", 5000, 512, 0, false, 1536},
                          Case{"selected tokens", 4000, 0, 3000, true, 4200}, Case{"selected BF16 tokens", 4000, 0, 3000, false, 4200}}) {
        const size_t cells = static_cast<size_t>(c.capacity) * stride;
        std::vector<uint8_t> codes(cells);
        for (auto& v : codes) {
            v = static_cast<uint8_t>(g_rng() & 0xFFu);
            if ((v & 0x7Fu) == 0x7Fu) v = 0x30u;
        }
        std::vector<float> scales(static_cast<size_t>(c.capacity) * 2u);
        for (size_t i = 0; i < scales.size(); ++i) scales[i] = i % 40u == 0u ? 0.0f : 0.001f * static_cast<float>(1u + g_rng() % 1000u);
        Buf<uint8_t> kv8(codes);
        Buf<float> kv8_scale(scales);
        Buf<__nv_bfloat16> kv16(rand_bf16(cells, 1.0f));
        const bool sparse = c.positions > 0;
        std::vector<int32_t> topk(static_cast<size_t>(kTokens) * kSelected);
        std::vector<int32_t> all(static_cast<size_t>(std::max(1, c.positions)));
        for (size_t i = 0; i < all.size(); ++i) all[i] = static_cast<int32_t>(i);
        for (size_t t = 0; t < static_cast<size_t>(kTokens); ++t) {
            std::shuffle(all.begin(), all.end(), g_rng);
            for (size_t k = 0; k < static_cast<size_t>(kSelected); ++k) topk[t * kSelected + k] = sparse && k < 600u + t ? all[k] : -1;
        }
        Buf<int32_t> d_topk(topk);
        Buf<__nv_bfloat16> want(head_rows * shape.rank), got(head_rows * shape.rank);
        const float scale = 0.02f;
        const Hy4RowMap rows{c.start};
        const dim3 grid(shape.heads, kTokens);
        if (c.fp8) {
            hy4_mla_attn_decode_t1_fp8_kernel<<<grid, 256>>>(
                q.d, kv8.d, nullptr, kv8_scale.d, nullptr, sink.d, sparse ? d_topk.d : nullptr, want.d, shape.heads, rows, c.capacity,
                c.window, kSelected, scale);
        } else {
            hy4_mla_attn_decode_t1_kernel<<<grid, 256>>>(
                q.d, kv16.d, nullptr, sink.d, sparse ? d_topk.d : nullptr, want.d, shape.heads, rows, c.capacity, c.window, kSelected, scale);
        }
        const SharedKvSource source{c.fp8 ? kv8.d : nullptr, c.fp8 ? kv8_scale.d : nullptr, c.fp8 ? nullptr : kv16.d, c.capacity};
        const SharedRowTables tables{kTokens, (c.start + kTokens + 31) / 32, 3200};
        Buf<uint32_t> marks(static_cast<size_t>(tables.words)), mask(static_cast<size_t>(kTokens) * tables.mask_words());
        Buf<int32_t> before(static_cast<size_t>(tables.words)), list(static_cast<size_t>(tables.max_columns)), count(1);
        SharedColumns shared;
        shared.window = c.window;
        shared.first_position = c.start;
        shared.first_column = c.window > 0 ? std::max(0, c.start + 1 - c.window) : 0;
        int columns = c.start + kTokens - shared.first_column;
        if (sparse) {
            shared_mark_kernel<<<kTokens, 256>>>(d_topk.d, marks.d, kSelected, tables);
            shared_list_kernel<<<1, 256>>>(marks.d, before.d, list.d, count.d, tables);
            shared_mask_kernel<<<kTokens, 256>>>(d_topk.d, marks.d, before.d, mask.d, kSelected, tables);
            columns = count.get()[0];
            shared = SharedColumns{mask.d, tables.mask_words()};
        }
        const size_t kv_rows = static_cast<size_t>(padded_columns(columns));
        for (const int tokens_at_once : {7, kTokens}) {
            SharedAttentionBuffers b;
            b.rows = kTokens;
            b.cells = static_cast<size_t>(tokens_at_once) * shape.heads * kv_rows;
            b.kv_rows = static_cast<int>(kv_rows);
            Buf<__nv_bfloat16> queries(head_rows * shape.stride()), kv(kv_rows * shape.stride()), high(b.cells), low(b.cells);
            Buf<float> row_scale(kv_rows), scores(b.cells), result(head_rows * shape.rank);
            b.queries = queries.d;
            b.kv = kv.d;
            b.row_scale = row_scale.d;
            b.scores = scores.d;
            b.high = high.d;
            b.low = low.d;
            b.result = result.d;
            cuda_ok(cudaMemset(b.kv, 0xFF, kv_rows * shape.stride() * sizeof(__nv_bfloat16)));
            cuda_ok(cudaMemset(b.row_scale, 0xFF, kv_rows * sizeof(float)));
            launch_shared_kv_rows(source, sparse ? list.d : nullptr, shared.first_column, columns, b, shape, nullptr);
            shared_attention(blas, nullptr, q.d, got.d, sink.d, shape, shared, b, kTokens, columns, scale);
            const auto w = want.get();
            const auto g = got.get();
            double error = 0.0;
            double norm = 0.0;
            size_t same = 0;
            for (size_t i = 0; i < w.size(); ++i) {
                const double x = __bfloat162float(w[i]);
                const double d = __bfloat162float(g[i]) - x;
                error += d * d;
                norm += x * x;
                same += d == 0.0;
            }
            const double relative = std::sqrt(error / norm);
            const double equal = static_cast<double>(same) / static_cast<double>(w.size());
            char what[200];
            snprintf(what, sizeof(what), "shared attention matches the kernel per token: %s, %d tokens at once, error %.1e, %.2f%% same bits",
                     c.name, tokens_at_once, relative, 100.0 * equal);
            check(relative < 5e-4 && equal > 0.98, what);
        }
    }
    cublasDestroy(blas);
}

/** Checks the pieces of a reserved block, and the allocations of their own for requests that do not fit. */
void test_device_arena() {
    DeviceArena arena;
    void* own = nullptr;
    cuda_ok(arena.allocate(&own, 100));
    check(own != nullptr && !arena.owns(own), "an empty arena allocates on its own");
    arena.free(own);
    cuda_ok(arena.reserve(4096));
    check(arena.reserve(4096) != cudaSuccess, "an arena reserves one block only");
    void* a = nullptr;
    void* b = nullptr;
    void* large = nullptr;
    void* rest = nullptr;
    void* full = nullptr;
    cuda_ok(arena.allocate(&a, 1));
    cuda_ok(arena.allocate(&b, 257));
    cuda_ok(arena.allocate(&large, 4096));
    cuda_ok(arena.allocate(&rest, 4096 - 768));
    cuda_ok(arena.allocate(&full, 1));
    const auto at = [&](const void* p) { return static_cast<const char*>(p) - static_cast<const char*>(a); };
    check(arena.owns(a) && at(b) == 256 && at(rest) == 768 && arena.used() == arena.size(), "arena pieces follow each other at 256 bytes");
    check(!arena.owns(large) && !arena.owns(full), "requests beyond the block get their own allocation");
    cuda_ok(cudaMemset(rest, 7, 4096 - 768));
    for (void* p : {a, b, large, rest, full}) arena.free(p);
    arena.reset();
    check(!arena.owns(a) && arena.size() == 0u && cudaPeekAtLastError() == cudaSuccess, "a reset arena is empty");
}

/** Checks how many rows fit for a window, for a long context and for a buffer that is too small. */
void test_shared_attention_rows() {
    const SharedAttentionShape shape{64, 24, 8};
    SharedAttentionBuffers b;
    b.cells = size_t{8} << 20u;
    b.rows = 32;
    b.kv_rows = 262144;
    check(shared_attention_rows(b, shape, 512, 2048, 2560) == 32, "a window fits all rows at once");
    check(shared_attention_rows(b, shape, 0, 2048, 65536) == 2, "a long context fits two rows at once");
    check(shared_attention_rows(b, shape, 0, 2048, 131072) == 1, "the scores of one row fill the buffer");
    check(shared_attention_rows(b, shape, 0, 2048, 131073) == 0, "the scores of one row do not fit");
    b.kv_rows = 2559;
    check(shared_attention_rows(b, shape, 512, 2048, 2560) == 0, "the KV rows do not fit");
}

/** Checks that the rows after the last KV row are zero with a factor of 1, whatever an earlier call left there. */
void test_shared_kv_padding() {
    const SharedAttentionShape shape{4, 24, 8};
    const int kRows = 100;
    Buf<__nv_bfloat16> kv16(rand_bf16(static_cast<size_t>(kRows) * (shape.rank + shape.rope), 1.0f));
    const SharedKvSource source{nullptr, nullptr, kv16.d, kRows};
    for (const int columns : {1, 31, 32, 33, 64, 95, 96}) {
        const size_t rows = static_cast<size_t>(padded_columns(columns));
        Buf<__nv_bfloat16> kv(rows * shape.stride());
        Buf<float> row_scale(rows);
        SharedAttentionBuffers b;
        b.kv = kv.d;
        b.row_scale = row_scale.d;
        cuda_ok(cudaMemset(b.kv, 0xFF, rows * shape.stride() * sizeof(__nv_bfloat16)));
        cuda_ok(cudaMemset(b.row_scale, 0xFF, rows * sizeof(float)));
        launch_shared_kv_rows(source, nullptr, 0, columns, b, shape, nullptr);
        const auto got = kv.get();
        const auto scale = row_scale.get();
        bool ok = rows % 32u == 0u && rows >= static_cast<size_t>(columns) && rows < static_cast<size_t>(columns) + 32u;
        for (size_t i = 0; i < got.size(); ++i) {
            const float v = __bfloat162float(got[i]);
            ok = ok && (i / shape.stride() < static_cast<size_t>(columns) ? std::isfinite(v) : v == 0.0f);
        }
        for (const float v : scale) ok = ok && v == 1.0f;
        check(ok, ("padding after " + std::to_string(columns) + " KV rows is zero").c_str());
    }
}

/** Checks the lists of shared KV rows and the masks for two token blocks, also when one of them selects too many rows. */
void test_shared_row_tables() {
    const int kTokens = 5;
    const int kSelected = 300;
    const int kPositions = 1000;
    const SharedRowTables tables{3, (kPositions + 31) / 32, 320};
    std::vector<int32_t> topk(static_cast<size_t>(kTokens) * kSelected, -1);
    for (int t = 0; t < kTokens; ++t) {
        for (int k = 0; k < kSelected; ++k) {
            const int p = t < 3 ? (k * 7 + t * 131) % kPositions : (k * 3) % 97 + 900;
            if (k % 11 != 0) topk[static_cast<size_t>(t * kSelected + k)] = p;
        }
    }
    Buf<int32_t> d_topk(topk), before(static_cast<size_t>(2 * tables.words)), list(static_cast<size_t>(2 * tables.max_columns)), count(2);
    Buf<uint32_t> marks(static_cast<size_t>(2 * tables.words)), mask(static_cast<size_t>(kTokens * tables.mask_words()));
    shared_mark_kernel<<<kTokens, 256>>>(d_topk.d, marks.d, kSelected, tables);
    shared_list_kernel<<<2, 256>>>(marks.d, before.d, list.d, count.d, tables);
    shared_mask_kernel<<<kTokens, 256>>>(d_topk.d, marks.d, before.d, mask.d, kSelected, tables);
    const auto lists = list.get();
    const auto counts = count.get();
    const auto bits = mask.get();
    bool ok = true;
    for (int b = 0; b < 2; ++b) {
        const int first = b * tables.block_rows;
        const int last = std::min(first + tables.block_rows, kTokens);
        std::vector<int32_t> want;
        for (int i = first * kSelected; i < last * kSelected; ++i) {
            if (topk[static_cast<size_t>(i)] >= 0) want.push_back(topk[static_cast<size_t>(i)]);
        }
        std::sort(want.begin(), want.end());
        want.erase(std::unique(want.begin(), want.end()), want.end());
        ok = ok && counts[static_cast<size_t>(b)] == static_cast<int32_t>(want.size());
        const size_t listed = std::min(want.size(), static_cast<size_t>(tables.max_columns));
        ok = ok && std::equal(want.begin(), want.begin() + static_cast<std::ptrdiff_t>(listed), lists.begin() + b * tables.max_columns);
        for (int t = first; t < last; ++t) {
            const auto row = topk.begin() + t * kSelected;
            for (size_t c = 0; c < static_cast<size_t>(tables.max_columns); ++c) {
                const bool selected = c < listed && std::find(row, row + kSelected, want[c]) != row + kSelected;
                const uint32_t word = bits[static_cast<size_t>(t * tables.mask_words()) + c / 32u];
                ok = ok && selected == (((word >> (c % 32u)) & 1u) != 0u);
            }
        }
    }
    check(ok && counts[0] > tables.max_columns && counts[1] < tables.max_columns, "shared rows are listed in order, counted and masked");
}

int main() {
    test_engram_gate_golden();
    test_engram_gate_edge_values();
    test_engram_lookup_epsilon();
    for (const int T : {1, 4, 16, 65}) test_engram_gate_rows(T);
    test_linear_rows<2>();
    test_fp8_rows_keep_summation_order<2>();
    test_linear_rows<4>();
    test_fp8_rows_keep_summation_order<4>();
    test_linear_rows<8>();
    test_fp8_rows_keep_summation_order<8>();
    test_linear_rows<16>();
    test_fp8_rows_keep_summation_order<16>();
    for (const int T : {2, 4, 8, 16}) test_moe_rows(T);
    test_slot_isolation();
    test_index_pool_rows();
    test_index_pool_keys_match_reference();
    test_index_pool_selection_matches_reference();
    test_index_pool_selection_special_scores();
    test_index_pool_prefill_matches_decode();
    test_index_pool_selection_consumers();
    test_device_arena();
    test_shared_attention_rows();
    test_shared_kv_padding();
    test_shared_row_tables();
    test_shared_attention_matches_per_token();
    printf("Hy4.1-flash batch CUDA tests: %s (%d failed)\n", g_failed == 0 ? "OK" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
