#include "models/hy4_flash/cuda/fitq2_kernels.cuh"
#include "hy4_cuda_test_util.hpp"
#include "hy4_fitq2_fixture.hpp"
#include "models/hy4_flash/reference.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace ink::hy4_cuda;
using namespace hy4_cuda_test;

/** Multiplies a row-major `[rows, cols]` matrix by a vector. */
std::vector<float> mat_vec(const std::vector<float>& w, const float* x, size_t rows, size_t cols) {
    std::vector<float> y(rows);
    for (size_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) acc += static_cast<double>(w[r * cols + c]) * x[c];
        y[r] = static_cast<float>(acc);
    }
    return y;
}

/** Host reference of the routed latent MoE for rows of `x`. Pairs with an id outside the experts add nothing. */
std::vector<float> reference_moe(
    const std::vector<std::vector<float>>& gate_up, const std::vector<std::vector<float>>& down,
    const std::vector<float>& x, const std::vector<int32_t>& ids, const std::vector<float>& weights,
    size_t T, size_t K_top, size_t width, float limit) {
    std::vector<float> out(T * width, 0.0f);
    for (size_t t = 0; t < T; ++t) {
        for (size_t k = 0; k < K_top; ++k) {
            const size_t e = static_cast<size_t>(ids[t * K_top + k]);
            if (e >= gate_up.size()) continue;
            const auto gu = mat_vec(gate_up[e], &x[t * width], 2u * width, width);
            std::vector<float> act(width);
            for (size_t i = 0; i < width; ++i) act[i] = ink::hy4_flash_ref::clamped_swiglu(gu[i], gu[width + i], limit);
            const auto y = mat_vec(down[e], act.data(), width, width);
            for (size_t i = 0; i < width; ++i) out[t * width + i] += weights[t * K_top + k] * y[i];
        }
    }
    return out;
}

/** Loads a MoE layer with checkpoint-sized experts from disk and compares it with the dequantized reference. */
void test_moe_layer(const char* down_code) {
    constexpr size_t kWidth = 1536u;
    constexpr size_t kExperts = 3u;
    constexpr size_t kTop = 2u;
    constexpr size_t kMaxRows = 64u;
    hy4_fitq2_test::TinyArchive files(std::string("cuda_moe_") + down_code);
    hy4_fitq2_test::write_moe_layer(files, kExperts, kWidth, down_code, 0.02f, 0.05f);
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(files.path());
    std::vector<std::vector<float>> gate_up;
    std::vector<std::vector<float>> down;
    for (size_t e = 0; e < kExperts; ++e) {
        const std::string p = "model.layers.1.mlp.experts." + std::to_string(e) + ".";
        gate_up.push_back(hy4_fitq2_test::reference_weight(archive, p + "gate_up_proj.weight"));
        down.push_back(hy4_fitq2_test::reference_weight(archive, p + "down_proj.weight"));
    }
    const auto x = rand_bf16(kMaxRows * kWidth, 8.0f);
    const auto xf = to_f32(x);
    std::vector<int32_t> ids(kMaxRows * kTop);
    std::vector<float> weights(ids.size());
    for (size_t t = 0; t < kMaxRows; ++t) {
        for (size_t k = 0; k < kTop; ++k) {
            ids[t * kTop + k] = static_cast<int32_t>((t + k) % kExperts);
            weights[t * kTop + k] = 0.25f + 0.5f * static_cast<float>(k);
        }
    }
    ids[3u * kTop + 1u] = -1;
    ids[6u * kTop] = static_cast<int32_t>(kExperts);
    const auto clamped = reference_moe(gate_up, down, xf, ids, weights, kMaxRows, kTop, kWidth, 10.0f);
    const auto open = reference_moe(gate_up, down, xf, ids, weights, kMaxRows, kTop, kWidth, 0.0f);
    check(relative_error(open, clamped) > 0.1, std::string("moe inputs reach the swiglu limit, down ") + down_code);

    Fitq2MoeBanks banks;
    load_fitq2_moe_layer(archive, hy4_fitq2_test::tiny_moe_config(kExperts, kWidth), 1, banks);
    check(banks.experts == kExperts && banks.latent == kWidth && banks.inter == kWidth, "moe bank geometry");
    Buf<__nv_bfloat16> dx(x);
    Buf<int32_t> dids(ids);
    Buf<float> dweights(weights);
    Buf<float> x_rot(kMaxRows * kWidth);
    Buf<float> gu(kMaxRows * kTop * 2u * kWidth);
    Buf<float> act(kMaxRows * kTop * kWidth);
    Buf<float> dn(kMaxRows * kTop * kWidth);
    const Fitq2MoeScratch scratch{x_rot.d, gu.d, act.d, dn.d};
    for (const size_t T : {size_t{1}, size_t{2}, size_t{4}, size_t{5}, size_t{7}, size_t{11}, size_t{17}, size_t{20}, size_t{24}, kMaxRows}) {
        for (const float limit : {10.0f, 0.0f}) {
            Buf<__nv_bfloat16> out(T * kWidth);
            launch_fitq2_moe_bf16(
                dx.d, dids.d, dweights.d, banks, scratch, out.d, static_cast<uint32_t>(T), kTop, limit, nullptr);
            const auto& all = limit > 0.0f ? clamped : open;
            const std::vector<float> expected(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(T * kWidth));
            const double err = relative_error(to_f32(out.get()), expected);
            char what[128];
            snprintf(what, sizeof(what), "moe down %s T=%zu limit=%.0f rel_err=%.2e", down_code, T, limit, err);
            check(err < 4e-3, what);
        }
    }
    for (const uint32_t T : {4u, 11u, 1024u, 65536u / static_cast<uint32_t>(kTop) + 1u}) {
        std::vector<int32_t> many(T * kTop);
        for (auto& id : many) id = static_cast<int32_t>(g_rng() % kExperts);
        Buf<__nv_bfloat16> in(rand_bf16(T * kWidth, 8.0f)), out(T * kWidth);
        Buf<int32_t> d_many(many);
        Buf<float> w(std::vector<float>(many.size(), 0.5f)), rot(T * kWidth), a(many.size() * 2u * kWidth);
        Buf<float> b(many.size() * kWidth), c(many.size() * kWidth);
        const auto run_once = [&] {
            launch_fitq2_moe_bf16(in.d, d_many.d, w.d, banks, {rot.d, a.d, b.d, c.d}, out.d, T, kTop, 10.0f, nullptr);
            return out.get();
        };
        const auto first = run_once();
        bool repeats = true;
        for (int i = 0; i < 10; ++i) repeats = same_bits(run_once(), first) && repeats;
        check(repeats, "moe output repeats bit for bit, T=" + std::to_string(T));
    }
    free_fitq2_moe_layer(banks);
    check(banks.descs == nullptr && banks.device_bytes == 0u, "moe banks released");
}

/** Compares routed experts of one checkpoint layer with their dequantized matrices, and times the kernels. */
void test_checkpoint_moe_layer(const std::string& model_dir, int layer) {
    constexpr size_t kWidth = 1536u;
    constexpr size_t kTop = 16u;
    constexpr size_t kMaxRows = 2048u;
    const std::vector<int32_t> picked = {0, 1, 77, 255, 256, 300, 510, 511};
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(model_dir);
    const auto cfg = ink::Hy4FlashConfig::load(model_dir);
    Fitq2MoeBanks banks;
    const auto begin = std::chrono::steady_clock::now();
    load_fitq2_moe_layer(archive, cfg, layer, banks);
    const auto seconds = [](auto since) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count();
    };
    printf("layer %d: %zu bytes, codes %u/%u, loaded in %.2f s\n", layer, banks.device_bytes, banks.gu_code, banks.dn_code, seconds(begin));
    std::vector<std::vector<float>> gate_up;
    std::vector<std::vector<float>> down;
    for (const int32_t e : picked) {
        gate_up.push_back(hy4_fitq2_test::reference_weight(archive, ink::hy4_fitq2::expert_gate_up_name(layer, e)));
        down.push_back(hy4_fitq2_test::reference_weight(archive, ink::hy4_fitq2::expert_down_name(layer, e)));
    }
    constexpr size_t kChecked = 16u;
    const auto x = rand_bf16(kMaxRows * kWidth, 1.0f);
    std::vector<int32_t> ids(kMaxRows * kTop), local(kMaxRows * kTop);
    std::vector<float> weights(ids.size(), 0.25f);
    for (size_t i = 0; i < ids.size(); ++i) {
        const size_t t = i / kTop;
        local[i] = static_cast<int32_t>((i * 3u + t) % picked.size());
        ids[i] = t < kChecked ? picked[static_cast<size_t>(local[i])] : static_cast<int32_t>(g_rng() % banks.experts);
    }
    const auto expected = reference_moe(gate_up, down, to_f32(x), local, weights, kChecked, kTop, kWidth, 10.0f);
    Buf<__nv_bfloat16> dx(x), out(kMaxRows * kWidth);
    Buf<int32_t> dids(ids);
    Buf<float> dweights(weights), x_rot(kMaxRows * kWidth), gu(kMaxRows * kTop * 2u * kWidth);
    Buf<float> act(kMaxRows * kTop * kWidth), dn(kMaxRows * kTop * kWidth);
    const Fitq2MoeScratch scratch{x_rot.d, gu.d, act.d, dn.d};
    for (const size_t T : {size_t{1}, size_t{4}, kChecked, size_t{64}, size_t{128}, size_t{256}, size_t{512}, kMaxRows}) {
        const auto launch = [&] {
            launch_fitq2_moe_bf16(
                dx.d, dids.d, dweights.d, banks, scratch, out.d, static_cast<uint32_t>(T), kTop, 10.0f, nullptr);
        };
        launch();
        cuda_ok(cudaDeviceSynchronize());
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) launch();
        cuda_ok(cudaDeviceSynchronize());
        const double ms = seconds(start) * 100.0;
        const size_t n = std::min(T, kChecked) * kWidth;
        auto got = to_f32(out.get());
        got.resize(n);
        const double err = relative_error(got, std::vector<float>(expected.begin(), expected.begin() + static_cast<std::ptrdiff_t>(n)));
        char what[160];
        snprintf(what, sizeof(what), "checkpoint moe layer %d T=%zu rel_err=%.2e (%.3f ms)", layer, T, err, ms);
        check(err < 4e-3, what);
    }
    free_fitq2_moe_layer(banks);
}

/** Checks INT4 rows, per-head norms, invalid buckets and bucket offsets whose byte address needs 64 bits. */
void test_engram_int4_lookup() {
    constexpr int T = 5;
    constexpr int kHeads = 16;
    constexpr int kDim = 96;
    constexpr int kRowBytes = kDim / 2;
    constexpr int64_t kLocal = 512;
    constexpr int64_t kFirst = 164000000;
    constexpr float kEps = 1e-5f;
    std::vector<uint8_t> table(static_cast<size_t>(kLocal) * kRowBytes);
    for (auto& b : table) b = static_cast<uint8_t>(g_rng() & 0xFFu);
    std::uniform_real_distribution<float> scale_dist(0.05f, 0.9f);
    std::vector<uint16_t> scale(static_cast<size_t>(kLocal));
    for (auto& s : scale) s = ink::fitq2::f32_to_f16(scale_dist(g_rng));
    const auto norms = rand_bf16(static_cast<size_t>(kHeads) * kDim, 1.0f);
    std::vector<int32_t> hashes(static_cast<size_t>(T) * kHeads);
    for (auto& h : hashes) h = static_cast<int32_t>(kFirst + static_cast<int64_t>(g_rng() % kLocal));
    hashes[3] = -1;
    hashes[20] = static_cast<int32_t>(kFirst + kLocal);

    std::vector<float> expected(hashes.size() * kDim, 0.0f);
    for (size_t i = 0; i < hashes.size(); ++i) {
        const int64_t row = hashes[i] - kFirst;
        if (hashes[i] < 0 || row >= kLocal) continue;
        const float s = ink::fitq2::f16_to_f32(scale[static_cast<size_t>(row)]);
        float* dst = &expected[i * kDim];
        double sq = 0.0;
        for (int d = 0; d < kDim; ++d) {
            const uint8_t b = table[static_cast<size_t>(row) * kRowBytes + static_cast<size_t>(d / 2)];
            const int q = (d % 2 == 0) ? (b & 15) : (b >> 4);
            dst[d] = static_cast<float>(q - 8) * s;
            sq += static_cast<double>(dst[d]) * dst[d];
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(sq / kDim + kEps));
        const __nv_bfloat16* norm = &norms[(i % kHeads) * kDim];
        for (int d = 0; d < kDim; ++d) dst[d] *= inv * __bfloat162float(norm[d]);
    }

    Buf<int32_t> dh(hashes);
    Buf<uint8_t> dq(table);
    Buf<uint16_t> ds(scale);
    Buf<__nv_bfloat16> dn(norms);
    Buf<__nv_bfloat16> out(expected.size());
    const auto* q0 = reinterpret_cast<const uint8_t*>(
        reinterpret_cast<uintptr_t>(dq.d) - static_cast<uintptr_t>(kFirst) * kRowBytes);
    const auto* s0 = reinterpret_cast<const uint16_t*>(
        reinterpret_cast<uintptr_t>(ds.d) - static_cast<uintptr_t>(kFirst) * sizeof(uint16_t));
    launch_engram_lookup_norm_int4(dh.d, q0, s0, dn.d, out.d, T, kHeads, kFirst + kLocal, kDim, kEps, nullptr);
    const auto got = to_f32(out.get());
    check(relative_error(got, expected) < 4e-3, "engram int4 lookup and head norm");
    bool zero = true;
    for (const size_t i : {size_t{3}, size_t{20}}) {
        for (size_t d = 0; d < kDim; ++d) zero = zero && got[i * kDim + d] == 0.0f;
    }
    check(zero, "engram int4 invalid buckets give zeros");
}

/** Checks the BF16 logit-correction path at checkpoint width with a reduced vocabulary. */
void test_dfly_logit_correction_bf16() {
    constexpr size_t kCols = 6144u;
    constexpr size_t kInter = 3072u;
    constexpr size_t kRank = 128u;
    constexpr size_t kVocab = 4099u;
    const auto x = rand_bf16(kCols, 1.0f);
    const auto gate = rand_bf16(kInter * kCols, 0.02f);
    const auto up = rand_bf16(kInter * kCols, 0.02f);
    const auto down = rand_bf16(kRank * kInter, 0.02f);
    const auto out_w = rand_bf16(kVocab * kRank, 0.1f);
    std::vector<float> base(kVocab);
    for (size_t i = 0; i < kVocab; ++i) base[i] = static_cast<float>(i % 7u) - 3.0f;

    const auto xf = to_f32(x);
    const auto g = mat_vec(to_f32(gate), xf.data(), kInter, kCols);
    const auto u = mat_vec(to_f32(up), xf.data(), kInter, kCols);
    std::vector<float> act(kInter);
    for (size_t i = 0; i < kInter; ++i) act[i] = ink::hy4_flash_ref::clamped_swiglu(g[i], u[i], 0.0f);
    const auto low = mat_vec(to_f32(down), act.data(), kRank, kInter);
    const auto delta = mat_vec(to_f32(out_w), low.data(), kVocab, kRank);

    Buf<__nv_bfloat16> dx(x), dg(gate), du(up), dd(down), dout(out_w), dact(kInter), dlow(kRank);
    Buf<float> dlogits(base);
    launch_dfly_lc_low_bf16(dx.d, dg.d, du.d, dd.d, dact.d, dlow.d, kInter, kCols, kRank, nullptr);
    check(relative_error(to_f32(dlow.get()), low) < 1e-2, "dfly bf16 logit-correction bottleneck");
    launch_dfly_lc_out_add_bf16(dlow.d, dout.d, dlogits.d, kVocab, kRank, nullptr);
    auto got = dlogits.get();
    for (size_t i = 0; i < kVocab; ++i) got[i] -= base[i];
    check(relative_error(got, delta) < 1e-2, "dfly bf16 logit correction added to logits");
}

/** Checks that FITQ 2.0 packed linear for T in {17, 20, 24, 32} matches T=1 bit for bit. */
void test_fitq2_linear_packed_rows_bit_parity() {
    constexpr uint32_t kMaxT = 32u;
    constexpr uint32_t kN = 512u;
    constexpr uint32_t kK = 512u;
    hy4_fitq2_test::TinyArchive files("cuda_linear_parity");
    hy4_fitq2_test::write_moe_layer(files, 1u, kN, "fq3", 0.02f, 0.05f);
    ink::fitq2::Fitq2ModelArchive archive;
    archive.open(files.path());
    const std::string name = "model.layers.1.mlp.experts.0.down_proj.weight";
    const auto& r = archive.manifest().tensors.at(name);
    const uint32_t code_idx = ink::fitq2::code_idx_from_id(r.code_id);
    const auto& code = ink::fitq2::FITQ2_CODE_TABLE[code_idx];
    std::vector<uint32_t> h_streams(archive.part_bytes(name, "streams") / sizeof(uint32_t));
    archive.read_part(name, "streams", h_streams.data(), h_streams.size() * sizeof(uint32_t));
    std::vector<uint16_t> h_srow(kN);
    archive.read_srow_as_f16(name, h_srow.data(), kN);
    std::vector<uint32_t> h_signs(kK / 32u);
    archive.read_part(r.sign_in, "bits", h_signs.data(), h_signs.size() * sizeof(uint32_t));

    const auto x = rand_bf16(kMaxT * kK, 1.0f);
    Buf<__nv_bfloat16> dx(x);
    Buf<uint32_t> d_streams(h_streams), d_signs(h_signs);
    Buf<uint16_t> d_srow(h_srow);
    Buf<float> x_rot(kMaxT * kK), y_tilde(kMaxT * kN);
    Buf<__nv_bfloat16> ref_bf16(kMaxT * kN);
    Buf<float> ref_f32(kMaxT * kN);
    for (uint32_t t = 0u; t < kMaxT; ++t) {
        ink::cuda_fitq::launch_fitq2_packed_linear_bf16(
            dx.d + static_cast<size_t>(t) * kK, d_streams.d, d_srow.d, d_signs.d, nullptr,
            x_rot.d, y_tilde.d, ref_bf16.d + static_cast<size_t>(t) * kN, nullptr,
            1u, kN, kK, code_idx, code.unit_f32(), code.centre, 128u, 1u, nullptr);
        ink::cuda_fitq::launch_fitq2_packed_linear_bf16(
            dx.d + static_cast<size_t>(t) * kK, d_streams.d, d_srow.d, d_signs.d, nullptr,
            x_rot.d, y_tilde.d, nullptr, ref_f32.d + static_cast<size_t>(t) * kN,
            1u, kN, kK, code_idx, code.unit_f32(), code.centre, 128u, 1u, nullptr);
    }
    const auto h_ref_bf16 = ref_bf16.get();
    const auto h_ref_f32 = ref_f32.get();
    for (const uint32_t T : {17u, 20u, 24u, 32u}) {
        Buf<__nv_bfloat16> y_bf16(T * kN);
        Buf<float> y_f32(T * kN);
        ink::cuda_fitq::launch_fitq2_packed_linear_bf16(
            dx.d, d_streams.d, d_srow.d, d_signs.d, nullptr,
            x_rot.d, y_tilde.d, y_bf16.d, nullptr,
            T, kN, kK, code_idx, code.unit_f32(), code.centre, 128u, 1u, nullptr);
        ink::cuda_fitq::launch_fitq2_packed_linear_bf16(
            dx.d, d_streams.d, d_srow.d, d_signs.d, nullptr,
            x_rot.d, y_tilde.d, nullptr, y_f32.d,
            T, kN, kK, code_idx, code.unit_f32(), code.centre, 128u, 1u, nullptr);
        const auto got_bf16 = y_bf16.get();
        const auto got_f32 = y_f32.get();
        const std::vector<__nv_bfloat16> exp_bf16(h_ref_bf16.begin(), h_ref_bf16.begin() + static_cast<std::ptrdiff_t>(T * kN));
        const std::vector<float> exp_f32(h_ref_f32.begin(), h_ref_f32.begin() + static_cast<std::ptrdiff_t>(T * kN));
        check(same_bits(got_bf16, exp_bf16), "fitq2 packed linear bf16 bit parity T=" + std::to_string(T));
        check(std::memcmp(got_f32.data(), exp_f32.data(), got_f32.size() * sizeof(float)) == 0,
              "fitq2 packed linear f32 bit parity T=" + std::to_string(T));
    }
}

/** Checks precomputed hidden-half and batched G-slot BF16 logit correction against the host reference. */
void test_dfly_logit_correction_prep_step_bf16() {
    constexpr size_t kH = 512u;
    constexpr size_t kInter = 256u;
    constexpr size_t kRank = 256u;
    constexpr size_t kVocab = 1024u;
    constexpr size_t kG = 4u;
    constexpr size_t kSteps = 3u;
    constexpr size_t kN = kG * kSteps;
    const auto h_in = rand_bf16(kN * kH, 1.0f);
    const auto e_in = rand_bf16(kN * kH, 1.0f);
    const auto gate = rand_bf16(kInter * 2u * kH, 0.05f);
    const auto up = rand_bf16(kInter * 2u * kH, 0.05f);
    const auto down = rand_bf16(kRank * kInter, 0.05f);
    const auto out_w = rand_bf16(kVocab * kRank, 0.1f);
    const std::vector<float> scales = {0.75f, 1.25f, 0.5f};
    std::vector<float> base(kN * kVocab);
    for (size_t i = 0; i < base.size(); ++i) base[i] = static_cast<float>(i % 11u) - 5.0f;

    const auto hf = to_f32(h_in), ef = to_f32(e_in);
    const auto gf = to_f32(gate), uf = to_f32(up), df = to_f32(down), of = to_f32(out_w);
    std::vector<float> expected = base;
    for (size_t s = 0; s < kSteps; ++s) {
        for (size_t g = 0; g < kG; ++g) {
            const size_t row = s * kG + g;
            std::vector<float> comb(2u * kH);
            std::copy(hf.begin() + row * kH, hf.begin() + (row + 1u) * kH, comb.begin());
            std::copy(ef.begin() + row * kH, ef.begin() + (row + 1u) * kH, comb.begin() + kH);
            const auto gv = mat_vec(gf, comb.data(), kInter, 2u * kH);
            const auto uv = mat_vec(uf, comb.data(), kInter, 2u * kH);
            std::vector<float> act(kInter);
            for (size_t i = 0; i < kInter; ++i) act[i] = ink::hy4_flash_ref::clamped_swiglu(gv[i], uv[i], 0.0f);
            auto low = mat_vec(df, act.data(), kRank, kInter);
            for (float& v : low) v *= scales[s];
            const auto delta = mat_vec(of, low.data(), kVocab, kRank);
            for (size_t v = 0; v < kVocab; ++v) expected[row * kVocab + v] += delta[v];
        }
    }

    Buf<__nv_bfloat16> dh(h_in), de(e_in), dg(gate), du(up), dd(down), dout(out_w);
    Buf<__nv_bfloat16> d_gh(kN * kInter), d_uh(kN * kInter), d_act(kG * kInter), d_low(kG * kRank);
    Buf<float> d_scales(scales), d_logits(base);
    launch_dfly_lc_prep_hidden_bf16(dh.d, dg.d, du.d, d_gh.d, d_uh.d, kN, kH, kInter, nullptr);
    for (size_t s = 0; s < kSteps; ++s) {
        const size_t row0 = s * kG;
        launch_dfly_lc_step_bf16(
            de.d + row0 * kH, dg.d, du.d, dd.d, d_gh.d + row0 * kInter, d_uh.d + row0 * kInter,
            d_scales.d, static_cast<int>(s), d_act.d, d_low.d, kG, kH, kInter, kRank, nullptr);
        launch_dfly_lc_out_add_batch_bf16(
            d_low.d, dout.d, d_logits.d + row0 * kVocab, kG, kVocab, kRank, nullptr);
    }
    check(relative_error(d_logits.get(), expected) < 1e-2, "dfly bf16 precomputed hidden and batched step");
}

}

/** Checks that token and pair counts beyond the kernel grid and the scratch are refused before any launch. */
void test_moe_size_limits() {
    const auto refused = [](uint32_t rows, uint32_t top) {
        try {
            launch_fitq2_moe_bf16(nullptr, nullptr, nullptr, {}, {}, nullptr, rows, top, 0.0f, nullptr);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    check(refused(65536u, 1u), "a pass with more rows than one grid axis holds is refused");
    check(refused(65535u, 8192u), "a pass with too many token and expert pairs is refused");
}

int main() {
    run("moe_size_limits", test_moe_size_limits);
    run("moe_layer_fq3", [] { test_moe_layer("fq3"); });
    run("moe_layer_fq3p5", [] { test_moe_layer("fq3p5"); });
    run("engram_int4_lookup", test_engram_int4_lookup);
    run("dfly_logit_correction_bf16", test_dfly_logit_correction_bf16);
    run("fitq2_linear_packed_rows_bit_parity", test_fitq2_linear_packed_rows_bit_parity);
    run("dfly_logit_correction_prep_step_bf16", test_dfly_logit_correction_prep_step_bf16);
    if (const char* model_dir = std::getenv("HY4_TEST_MODEL_DIR")) {
        for (const int layer : {1, 2, 41}) {
            run("checkpoint_moe_layer", [=] { test_checkpoint_moe_layer(model_dir, layer); });
        }
    }
    printf("Hy4.1-flash FITQ 2.0 CUDA tests: %s (%d failed)\n", g_failed == 0 ? "OK" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
