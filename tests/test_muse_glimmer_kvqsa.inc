#include "models/muse_glimmer/kvqsa.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace muse_glimmer_kvqsa_tests {

static void write_f32_file(const std::filesystem::path& path, const std::vector<float>& data) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    EXPECT_TRUE(f.good());
    f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    EXPECT_TRUE(f.good());
}

static void test_config_thresholds_and_bounds() {
    ink::KvqsaConfig def{};
    EXPECT_TRUE(!def.enabled());
    EXPECT_TRUE(!def.should_use_sparse(100000));
    EXPECT_TRUE(def.n_sel_blocks() == 512);
    EXPECT_TRUE(def.n_pin_blocks() == 0);

    ink::KvqsaConfig qcfg{};
    qcfg.dir = "/tmp/fake_qsa";
    qcfg.top_k = 2048;
    qcfg.pin_recent = 0;
    qcfg.compress_ratio = 4;
    EXPECT_TRUE(qcfg.enabled());
    EXPECT_TRUE(qcfg.n_sel_blocks() == 512);
    EXPECT_TRUE(qcfg.n_pin_blocks() == 0);
    EXPECT_TRUE(!qcfg.should_use_sparse(0));
    EXPECT_TRUE(!qcfg.should_use_sparse(2047));
    EXPECT_TRUE(!qcfg.should_use_sparse(2048));
    EXPECT_TRUE(!qcfg.should_use_sparse(2051));
    EXPECT_TRUE(qcfg.should_use_sparse(2052));

    qcfg.pin_recent = 12288;
    EXPECT_TRUE(qcfg.n_pin_blocks() == 3072);
    const int boundary_own = qcfg.n_sel_blocks() + qcfg.n_pin_blocks();
    EXPECT_TRUE(!qcfg.should_use_sparse(boundary_own * 4 + 3));
    EXPECT_TRUE(qcfg.should_use_sparse((boundary_own + 1) * 4));
    EXPECT_TRUE(qcfg.pin0_for_pos((boundary_own + 1) * 4) == qcfg.n_sel_blocks() + 1);
    EXPECT_TRUE(qcfg.pin0_for_pos(100) == 0);
}

static void test_loader_roundtrip_and_validation() {
    ink::MuseGlimmerConfig cfg;
    cfg.num_hidden_layers = 8;
    cfg.hidden_size = 32;
    cfg.is_sliding_layer = {true, true, true, false, true, true, true, false};
    cfg.layer_rope_theta = {500000.0f, 500000.0f, 500000.0f, 0.0f, 500000.0f, 500000.0f, 500000.0f, 0.0f};

    ink::KvqsaConfig qcfg;
    qcfg.idx_heads = 4;
    qcfg.idx_dim = 16;
    qcfg.compress_ratio = 4;

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("wg_kvqsa_test_" + std::to_string(getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);
    qcfg.dir = tmp_dir.string();

    const int q_elems = qcfg.idx_heads * qcfg.idx_dim * cfg.hidden_size;
    const int k_elems = qcfg.idx_dim * cfg.hidden_size;
    std::vector<float> q_w(q_elems), k_w(k_elems), qn_w(qcfg.idx_dim), kn_w(qcfg.idx_dim);
    for (int i = 0; i < q_elems; ++i) q_w[i] = 0.01f * static_cast<float>((i % 37) - 18);
    for (int i = 0; i < k_elems; ++i) k_w[i] = -0.02f * static_cast<float>((i % 29) - 14);
    for (int i = 0; i < qcfg.idx_dim; ++i) {
        qn_w[i] = 0.2f + 0.01f * static_cast<float>(i);
        kn_w[i] = 0.3f + 0.005f * static_cast<float>(i);
    }

    for (int l : {3, 7}) {
        write_f32_file(tmp_dir / (std::to_string(l) + "-query.f32"), q_w);
        write_f32_file(tmp_dir / (std::to_string(l) + "-key.f32"), k_w);
        write_f32_file(tmp_dir / (std::to_string(l) + "-query_norm.f32"), qn_w);
        write_f32_file(tmp_dir / (std::to_string(l) + "-key_norm.f32"), kn_w);
    }

    auto loaded = ink::load_kvqsa_weights(tmp_dir.string(), cfg, qcfg);
    EXPECT_TRUE(loaded.size() == 2u);
    EXPECT_TRUE(loaded[0].layer_idx == 3);
    EXPECT_TRUE(loaded[1].layer_idx == 7);
    EXPECT_TRUE(static_cast<int>(loaded[0].q_proj_bf16.size()) == q_elems);
    EXPECT_TRUE(static_cast<int>(loaded[0].k_proj_bf16.size()) == k_elems);
    for (int i = 0; i < 16; ++i) {
        EXPECT_TRUE(std::fabs(ink::kvqsa_bf16_to_f32(loaded[0].q_proj_bf16[i]) - q_w[i]) < 5e-3f);
        EXPECT_TRUE(std::fabs(loaded[0].q_norm_f32[i] - qn_w[i]) < 1e-6f);
        EXPECT_TRUE(std::fabs(loaded[0].k_norm_f32[i] - kn_w[i]) < 1e-6f);
    }

    auto bad_qn = qn_w;
    bad_qn[3] = std::numeric_limits<float>::quiet_NaN();
    write_f32_file(tmp_dir / "7-query_norm.f32", bad_qn);
    bool threw_nan = false;
    try {
        (void)ink::load_kvqsa_weights(tmp_dir.string(), cfg, qcfg);
    } catch (const std::runtime_error&) {
        threw_nan = true;
    }
    EXPECT_TRUE(threw_nan);

    write_f32_file(tmp_dir / "7-query_norm.f32", std::vector<float>(4, 1.0f));
    bool threw_trunc = false;
    try {
        (void)ink::load_kvqsa_weights(tmp_dir.string(), cfg, qcfg);
    } catch (const std::runtime_error&) {
        threw_trunc = true;
    }
    EXPECT_TRUE(threw_trunc);

    std::filesystem::remove(tmp_dir / "7-key.f32");
    bool threw_missing = false;
    try {
        (void)ink::load_kvqsa_weights(tmp_dir.string(), cfg, qcfg);
    } catch (const std::runtime_error&) {
        threw_missing = true;
    }
    EXPECT_TRUE(threw_missing);

    std::filesystem::remove_all(tmp_dir);
}

static void test_compress_score_and_topk_cpu() {
    const int idx_heads = 4;
    const int idx_dim = 16;
    const int r = 4;
    const int n_blocks = 12;
    const int n_tokens = n_blocks * r;
    const float eps = 1e-5f;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> k_raw(n_tokens * idx_dim);
    std::vector<float> k_norm(idx_dim, 0.5f);
    std::vector<float> q_idx(idx_heads * idx_dim);
    for (auto& v : k_raw) v = dist(rng);
    for (auto& v : q_idx) v = dist(rng);

    for (int d = 0; d < idx_dim; ++d) {
        const float target = q_idx[d];
        for (int j = 0; j < r; ++j) {
            k_raw[(5 * r + j) * idx_dim + d] = target * 10.0f;
            k_raw[(9 * r + j) * idx_dim + d] = target * 6.0f;
        }
    }

    std::vector<float> blk_k(n_blocks * idx_dim, 0.0f);
    ink::kvqsa_compress_blocks_cpu(k_raw.data(), k_norm.data(), blk_k.data(), n_tokens, idx_dim, r, eps);

    std::vector<float> scores(n_blocks, 0.0f);
    ink::kvqsa_score_blocks_cpu(q_idx.data(), blk_k.data(), scores.data(), n_blocks, idx_heads, idx_dim);
    for (float s : scores) EXPECT_TRUE(s >= 0.0f);

    std::vector<int32_t> sel;
    ink::kvqsa_select_topk_blocks_cpu(scores.data(), n_blocks, 3, sel);
    EXPECT_TRUE(sel.size() == 3u);
    std::set<int32_t> uniq(sel.begin(), sel.end());
    EXPECT_TRUE(uniq.size() == 3u);
    EXPECT_TRUE(uniq.count(5) == 1u);
    for (int32_t b : sel) EXPECT_TRUE(b >= 0 && b < n_blocks);
}

static void test_sparse_exact_dense_equivalence_cpu() {
    const int HD = 16;
    const int r = 4;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    for (int pos : {16, 17, 18, 19, 31, 32, 35}) {
        for (int n_pin : {0, 1, 3}) {
            const int own = pos / r;
            const int pin0 = (own > n_pin) ? (own - n_pin) : 0;
            std::vector<float> q(HD), gate(HD), k_all((pos + 1) * HD), v_all((pos + 1) * HD);
            for (auto& x : q) x = dist(rng);
            for (auto& x : gate) x = dist(rng);
            for (auto& x : k_all) x = dist(rng);
            for (auto& x : v_all) x = dist(rng);

            std::vector<int32_t> all_older(pin0);
            for (int b = 0; b < pin0; ++b) all_older[b] = b;

            std::vector<float> out_sparse(HD, 0.0f), out_dense(HD, 0.0f);
            ink::kvqsa_sparse_attn_head_cpu(
                q.data(), gate.data(), k_all.data(), v_all.data(),
                all_older.data(), pin0, pin0, own, pos, r, HD, out_sparse.data());
            ink::kvqsa_dense_attn_head_cpu(
                q.data(), gate.data(), k_all.data(), v_all.data(),
                pos, HD, out_dense.data());

            float max_err = 0.0f;
            for (int d = 0; d < HD; ++d) {
                max_err = std::max(max_err, std::fabs(out_sparse[d] - out_dense[d]));
            }
            EXPECT_TRUE(max_err < 1e-5f);
        }
    }
}

static void test_sparse_needle_selection_cpu() {
    const int HD = 32;
    const int r = 4;
    const int n_blocks = 128;
    const int pos = n_blocks * r - 1;
    const int own = pos / r;
    const int needle_blk = 37;
    const int n_sel = 4;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<float> q(HD), gate(HD, 0.5f), k_all((pos + 1) * HD), v_all((pos + 1) * HD);
    for (auto& x : q) x = dist(rng);
    for (auto& x : k_all) x = dist(rng);
    for (auto& x : v_all) x = dist(rng);

    std::vector<float> needle_v(HD);
    for (int d = 0; d < HD; ++d) {
        q[d] = (d % 2 == 0) ? 2.5f : -2.5f;
        needle_v[d] = 0.5f + 0.1f * static_cast<float>(d);
        k_all[(needle_blk * r + 2) * HD + d] = q[d] * 3.0f;
        v_all[(needle_blk * r + 2) * HD + d] = needle_v[d];
    }

    std::vector<float> scores(own, 0.1f);
    scores[needle_blk] = 100.0f;
    std::vector<int32_t> sel;
    ink::kvqsa_select_topk_blocks_cpu(scores.data(), own, n_sel, sel);

    std::vector<float> out_sparse(HD, 0.0f), out_dense(HD, 0.0f);
    ink::kvqsa_sparse_attn_head_cpu(
        q.data(), gate.data(), k_all.data(), v_all.data(),
        sel.data(), n_sel, own, own, pos, r, HD, out_sparse.data());
    ink::kvqsa_dense_attn_head_cpu(
        q.data(), gate.data(), k_all.data(), v_all.data(),
        pos, HD, out_dense.data());

    float max_err = 0.0f;
    for (int d = 0; d < HD; ++d) {
        max_err = std::max(max_err, std::fabs(out_sparse[d] - out_dense[d]));
    }
    EXPECT_TRUE(max_err < 1e-3f);
}

}
