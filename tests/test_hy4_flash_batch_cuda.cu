#include "models/hy4_flash/cuda/dfly_kernels.cuh"
#include "models/hy4_flash/cuda/kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {

using namespace ink::hy4_cuda;

int g_failed = 0;

void check(bool ok, const char* what) {
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", what);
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
    hy4_indexpool_gated_pool_rows_kernel<<<T, D>>>(
        d_tok.d, kvp.d, kgp.d, ape.d, key_norm.d, d_pool.d, rows, T, kMaxPos, R, D, 1e-6f);
    for (int t = 0; t < T; ++t) {
        const int p = pos[static_cast<size_t>(t)];
        const size_t s = static_cast<size_t>(slot[static_cast<size_t>(t)]);
        if ((p + 1) % R != 0) continue;
        hy4_indexpool_gated_pool_kernel<<<1, D>>>(
            tok[s]->d, kvp.d, kgp.d, ape.d, key_norm.d, ref[s]->d, p / R, 1, kMaxPos, R, D, 1e-6f);
    }
    bool ok = true;
    for (size_t s = 0; s < kSlots; ++s) ok = ok && same_bits(ref[s]->get(), pool[s]->get());
    check(ok, "index pool updates only slots that complete a group");
}

}

int main() {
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
    printf("Hy4.1-flash batch CUDA tests: %s (%d failed)\n", g_failed == 0 ? "OK" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
