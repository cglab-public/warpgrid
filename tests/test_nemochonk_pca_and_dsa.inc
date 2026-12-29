#include "pca_lm_head.hpp"

static void write_test_safetensors_pca(
    const std::string& path,
    const std::string& dtype,
    int H,
    int V,
    int r,
    const std::vector<uint16_t>& u_data,
    const std::vector<uint16_t>& v_data,
    const std::string& u_key = "u_proj",
    const std::string& v_key = "v_proj") {
    const size_t u_bytes = u_data.size() * sizeof(uint16_t);
    const size_t v_bytes = v_data.size() * sizeof(uint16_t);
    std::string header = "{\"" + u_key + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" +
                         std::to_string(H) + "," + std::to_string(r) + "],\"data_offsets\":[0," +
                         std::to_string(u_bytes) + "]},\"" + v_key + "\":{\"dtype\":\"" + dtype +
                         "\",\"shape\":[" + std::to_string(V) + "," + std::to_string(r) +
                         "],\"data_offsets\":[" + std::to_string(u_bytes) + "," +
                         std::to_string(u_bytes + v_bytes) + "]}}";
    const uint64_t hlen = (uint64_t)header.size();
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
    ofs.write(header.data(), (std::streamsize)header.size());
    ofs.write(reinterpret_cast<const char*>(u_data.data()), (std::streamsize)u_bytes);
    ofs.write(reinterpret_cast<const char*>(v_data.data()), (std::streamsize)v_bytes);
}

static void write_test_binary_pca(
    const std::string& path,
    uint32_t version,
    uint32_t H,
    uint32_t V,
    uint32_t r,
    uint32_t dtype,
    const std::vector<uint16_t>& u_data,
    const std::vector<uint16_t>& v_data) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    const char magic[8] = {'W', 'G', 'P', 'C', 'A', '0', '0', '1'};
    ofs.write(magic, 8);
    uint32_t hdr[5] = {version, H, V, r, dtype};
    ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    if (!u_data.empty()) {
        ofs.write(reinterpret_cast<const char*>(u_data.data()), (std::streamsize)(u_data.size() * sizeof(uint16_t)));
    }
    if (!v_data.empty()) {
        ofs.write(reinterpret_cast<const char*>(v_data.data()), (std::streamsize)(v_data.size() * sizeof(uint16_t)));
    }
}

static void test_nemochonk_pca_lm_head_loader_and_config() {
    const std::string tmp_dir = "/tmp/wg_test_pca_head_" + std::to_string((long long)getpid());
    std::filesystem::create_directories(tmp_dir);
    struct Cleanup {
        std::string dir;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } cleanup{tmp_dir};

    const int H = 8;
    const int V = 16;
    const int r = 4;
    std::vector<uint16_t> u_bf16((size_t)H * r);
    std::vector<uint16_t> v_bf16((size_t)V * r);
    std::vector<uint16_t> u_f16((size_t)H * r);
    std::vector<uint16_t> v_f16((size_t)V * r);
    for (size_t i = 0; i < u_bf16.size(); ++i) {
        float val = 0.25f * (float)((int)(i % 7) - 3);
        u_bf16[i] = ink::pca_f32_to_bf16(val);
        u_f16[i] = ink::pca_f32_to_f16(val);
    }
    for (size_t i = 0; i < v_bf16.size(); ++i) {
        float val = 0.125f * (float)((int)(i % 9) - 4);
        v_bf16[i] = ink::pca_f32_to_bf16(val);
        v_f16[i] = ink::pca_f32_to_f16(val);
    }

    const std::string st_bf16_path = tmp_dir + "/pca_bf16.safetensors";
    write_test_safetensors_pca(st_bf16_path, "BF16", H, V, r, u_bf16, v_bf16);
    auto loaded_bf16 = ink::load_pca_lm_head(st_bf16_path, H, V);
    EXPECT_EQ(loaded_bf16.hidden_size, H);
    EXPECT_EQ(loaded_bf16.vocab_size, V);
    EXPECT_EQ(loaded_bf16.rank, r);
    EXPECT_EQ(loaded_bf16.u_bf16.size(), u_bf16.size());
    EXPECT_EQ(loaded_bf16.v_bf16.size(), v_bf16.size());
    for (size_t i = 0; i < u_bf16.size(); ++i) EXPECT_EQ(loaded_bf16.u_bf16[i], u_bf16[i]);
    for (size_t i = 0; i < v_bf16.size(); ++i) EXPECT_EQ(loaded_bf16.v_bf16[i], v_bf16[i]);

    const std::string st_f16_path = tmp_dir + "/pca_f16.safetensors";
    write_test_safetensors_pca(st_f16_path, "F16", H, V, r, u_f16, v_f16);
    auto loaded_f16 = ink::load_pca_lm_head(st_f16_path, H, V);
    EXPECT_EQ(loaded_f16.rank, r);
    for (size_t i = 0; i < u_bf16.size(); ++i) {
        EXPECT_TRUE(std::fabs(ink::pca_bf16_to_f32(loaded_f16.u_bf16[i]) - ink::pca_bf16_to_f32(u_bf16[i])) < 1e-2f);
    }
    for (size_t i = 0; i < v_bf16.size(); ++i) {
        EXPECT_TRUE(std::fabs(ink::pca_bf16_to_f32(loaded_f16.v_bf16[i]) - ink::pca_bf16_to_f32(v_bf16[i])) < 1e-2f);
    }

    const std::string bin_bf16_path = tmp_dir + "/pca_bf16.wgpca";
    write_test_binary_pca(bin_bf16_path, 1u, (uint32_t)H, (uint32_t)V, (uint32_t)r, 0u, u_bf16, v_bf16);
    auto loaded_bin_bf16 = ink::load_pca_lm_head(bin_bf16_path, H, V);
    EXPECT_EQ(loaded_bin_bf16.rank, r);
    EXPECT_EQ(loaded_bin_bf16.u_bf16, u_bf16);
    EXPECT_EQ(loaded_bin_bf16.v_bf16, v_bf16);

    const std::string bin_f16_path = tmp_dir + "/pca_f16.wgpca";
    write_test_binary_pca(bin_f16_path, 1u, (uint32_t)H, (uint32_t)V, (uint32_t)r, 1u, u_f16, v_f16);
    auto loaded_bin_f16 = ink::load_pca_lm_head(bin_f16_path, H, V);
    EXPECT_EQ(loaded_bin_f16.rank, r);
    EXPECT_EQ(loaded_bin_f16.u_bf16.size(), u_bf16.size());

    auto expect_throw = [](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        EXPECT_TRUE(threw);
    };

    expect_throw([&]() { (void)ink::load_pca_lm_head("", H, V); });
    expect_throw([&]() { (void)ink::load_pca_lm_head(tmp_dir + "/does_not_exist.safetensors", H, V); });
    expect_throw([&]() { (void)ink::load_pca_lm_head(st_bf16_path, H + 1, V); });
    expect_throw([&]() { (void)ink::load_pca_lm_head(st_bf16_path, H, V + 1); });

    const std::string bad_dtype_path = tmp_dir + "/pca_f32.safetensors";
    write_test_safetensors_pca(bad_dtype_path, "F32", H, V, r, u_bf16, v_bf16);
    expect_throw([&]() { (void)ink::load_pca_lm_head(bad_dtype_path, H, V); });

    const std::string bad_key_path = tmp_dir + "/pca_bad_key.safetensors";
    write_test_safetensors_pca(bad_key_path, "BF16", H, V, r, u_bf16, v_bf16, "u_wrong", "v_proj");
    expect_throw([&]() { (void)ink::load_pca_lm_head(bad_key_path, H, V); });

    const std::string bad_bin_ver = tmp_dir + "/pca_bad_ver.wgpca";
    write_test_binary_pca(bad_bin_ver, 99u, (uint32_t)H, (uint32_t)V, (uint32_t)r, 0u, u_bf16, v_bf16);
    expect_throw([&]() { (void)ink::load_pca_lm_head(bad_bin_ver, H, V); });

    const std::string bad_bin_dtype = tmp_dir + "/pca_bad_dtype.wgpca";
    write_test_binary_pca(bad_bin_dtype, 1u, (uint32_t)H, (uint32_t)V, (uint32_t)r, 7u, u_bf16, v_bf16);
    expect_throw([&]() { (void)ink::load_pca_lm_head(bad_bin_dtype, H, V); });

    const std::string bad_bin_shape = tmp_dir + "/pca_bad_shape.wgpca";
    write_test_binary_pca(bad_bin_shape, 1u, (uint32_t)(H + 1), (uint32_t)V, (uint32_t)r, 0u, u_bf16, v_bf16);
    expect_throw([&]() { (void)ink::load_pca_lm_head(bad_bin_shape, H, V); });

    const std::string bad_bin_rank = tmp_dir + "/pca_bad_rank.wgpca";
    write_test_binary_pca(bad_bin_rank, 1u, (uint32_t)H, (uint32_t)V, 0u, 0u, {}, {});
    expect_throw([&]() { (void)ink::load_pca_lm_head(bad_bin_rank, H, V); });

    const std::string trunc_hdr = tmp_dir + "/pca_trunc_hdr.wgpca";
    {
        std::ofstream ofs(trunc_hdr, std::ios::binary | std::ios::trunc);
        ofs.write("WGPCA001", 8);
    }
    expect_throw([&]() { (void)ink::load_pca_lm_head(trunc_hdr, H, V); });

    const std::string trunc_u = tmp_dir + "/pca_trunc_u.wgpca";
    write_test_binary_pca(trunc_u, 1u, (uint32_t)H, (uint32_t)V, (uint32_t)r, 0u, {}, {});
    expect_throw([&]() { (void)ink::load_pca_lm_head(trunc_u, H, V); });

    const std::string trunc_bin = tmp_dir + "/pca_trunc.wgpca";
    write_test_binary_pca(trunc_bin, 1u, (uint32_t)H, (uint32_t)V, (uint32_t)r, 0u, u_bf16, {});
    expect_throw([&]() { (void)ink::load_pca_lm_head(trunc_bin, H, V); });

    EXPECT_TRUE(std::isnan(ink::pca_bf16_to_f32(ink::pca_f32_to_bf16(std::numeric_limits<float>::quiet_NaN()))));
    EXPECT_TRUE(std::isinf(ink::pca_f16_to_f32(ink::pca_f32_to_f16(1e10f))));
    EXPECT_TRUE(std::isnan(ink::pca_f16_to_f32(ink::pca_f32_to_f16(std::numeric_limits<float>::quiet_NaN()))));
    EXPECT_EQ(ink::pca_f16_to_f32(ink::pca_f32_to_f16(0.0f)), 0.0f);
    EXPECT_TRUE(ink::pca_f16_to_f32(ink::pca_f32_to_f16(1e-5f)) > 0.0f);
    EXPECT_EQ(ink::pca_f16_to_f32(ink::pca_f32_to_f16(1e-9f)), 0.0f);

    EXPECT_TRUE(ink::nemochonk_dual_stream_enabled() || !ink::nemochonk_dual_stream_enabled());

    EXPECT_TRUE(ink::nemochonk_parse_dual_stream_env(nullptr));
    EXPECT_TRUE(ink::nemochonk_parse_dual_stream_env(""));
    EXPECT_TRUE(ink::nemochonk_parse_dual_stream_env("1"));
    EXPECT_TRUE(ink::nemochonk_parse_dual_stream_env("true"));
    EXPECT_TRUE(!ink::nemochonk_parse_dual_stream_env("0"));
    EXPECT_TRUE(!ink::nemochonk_parse_dual_stream_env("false"));
    EXPECT_TRUE(!ink::nemochonk_parse_dual_stream_env("FALSE"));
    EXPECT_TRUE(!ink::nemochonk_parse_dual_stream_env("off"));
    EXPECT_TRUE(!ink::nemochonk_parse_dual_stream_env("OFF"));
    EXPECT_TRUE(!ink::nemochonk_parse_dual_stream_env("no"));

    const std::string cfg_path = tmp_dir + "/cfg.json";
    {
        std::ofstream ofs(cfg_path);
        ofs << "{\"draft-pca-head\": \"" << st_bf16_path << "\"}";
    }
    ink::ParsedConfigFile parsed;
    std::string cfg_err;
    EXPECT_TRUE(ink::load_config_file(cfg_path, parsed, cfg_err));
    EXPECT_EQ(parsed.entries.size(), (size_t)1);
    EXPECT_EQ(parsed.entries[0].key, std::string("draft-pca-head"));
    EXPECT_EQ(parsed.entries[0].value, st_bf16_path);

    ink::PcaLmHeadPrepared prep;
    std::string prep_err;
    EXPECT_TRUE(ink::try_load_pca_lm_head_transposed(st_bf16_path, H, V, V / 2, prep, &prep_err));
    EXPECT_EQ(prep.hidden_size, H);
    EXPECT_EQ(prep.vocab_size, V / 2);
    EXPECT_EQ(prep.rank, r);
    EXPECT_EQ(prep.u_t_bf16.size(), (size_t)r * H);
    EXPECT_EQ(prep.v_bf16.size(), (size_t)(V / 2) * r);
    for (int d = 0; d < H; ++d) {
        for (int j = 0; j < r; ++j) {
            EXPECT_EQ(prep.u_t_bf16[(size_t)j * H + d], u_bf16[(size_t)d * r + j]);
        }
    }
    for (int row = 0; row < V / 2; ++row) {
        for (int j = 0; j < r; ++j) {
            EXPECT_EQ(prep.v_bf16[(size_t)row * r + j], v_bf16[(size_t)row * r + j]);
        }
    }

    EXPECT_TRUE(ink::try_load_pca_lm_head_transposed(bin_bf16_path, H, V, V, prep, &prep_err));
    EXPECT_EQ(prep.vocab_size, V);
    EXPECT_EQ(prep.rank, r);

    EXPECT_TRUE(!ink::try_load_pca_lm_head_transposed("", H, V, V, prep, &prep_err));
    EXPECT_EQ(prep.rank, 0);
    EXPECT_TRUE(!ink::try_load_pca_lm_head_transposed(tmp_dir + "/missing.wgpca", H, V, V, prep, &prep_err));
    EXPECT_EQ(prep.rank, 0);
    EXPECT_TRUE(!prep_err.empty());
    EXPECT_TRUE(!ink::try_load_pca_lm_head_transposed(st_bf16_path, H + 1, V, V, prep, &prep_err));
    EXPECT_EQ(prep.rank, 0);
    EXPECT_TRUE(!ink::try_load_pca_lm_head_transposed(st_bf16_path, H, V, V + 1, prep, &prep_err));
    EXPECT_EQ(prep.rank, 0);
    EXPECT_TRUE(!ink::try_load_pca_lm_head_transposed(st_bf16_path, H, V, 0, prep, &prep_err));
    EXPECT_EQ(prep.rank, 0);
    EXPECT_TRUE(!ink::try_load_pca_lm_head_transposed(trunc_bin, H, V, V, prep, &prep_err));
    EXPECT_EQ(prep.rank, 0);
}
