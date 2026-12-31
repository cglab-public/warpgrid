    run_test("muse_glimmer_slot_state_format_bf16_swa_pinforge_kvqsa_roundtrip_and_validation", []() {
        ink::MuseGlimmerSlotStateLayout lay{};
        lay.num_layers = 2;
        lay.kv_heads = 2;
        lay.head_dim = 128;
        lay.sliding_window = 6;
        lay.max_seq_len = 32;
        lay.kv_int2 = false;
        lay.kvqsa_enabled = true;
        lay.kvqsa_ratio = 4;
        lay.kvqsa_idx_dim = 8;
        lay.kvqsa_max_blocks = 8;
        lay.layer_is_sliding = {true, false};
        lay.layer_kv_cap = {8, 32};
        lay.layer_has_kvqsa = {false, true};
        lay.layer_uses_pinforge = {false, false};

        const int valid_len = 13;
        const size_t kv_dim = (size_t)lay.kv_heads * (size_t)lay.head_dim;
        std::vector<uint16_t> k0(8 * kv_dim), v0(8 * kv_dim);
        std::vector<uint16_t> k1(32 * kv_dim), v1(32 * kv_dim);
        std::vector<uint16_t> tail1((size_t)lay.kvqsa_ratio * (size_t)lay.kvqsa_idx_dim);
        std::vector<uint16_t> blk1((size_t)lay.kvqsa_max_blocks * (size_t)lay.kvqsa_idx_dim);
        for (size_t i = 0; i < k0.size(); ++i) { k0[i] = (uint16_t)(0x1000u + (i & 0xFFFu)); v0[i] = (uint16_t)(0x2000u + (i & 0xFFFu)); }
        for (size_t i = 0; i < k1.size(); ++i) { k1[i] = (uint16_t)(0x3000u + (i & 0xFFFu)); v1[i] = (uint16_t)(0x4000u + (i & 0xFFFu)); }
        for (size_t i = 0; i < tail1.size(); ++i) tail1[i] = (uint16_t)(0x5000u + i);
        for (size_t i = 0; i < blk1.size(); ++i) blk1[i] = (uint16_t)(0x6000u + i);

        std::vector<ink::MuseGlimmerSlotLayerHostView> src_views(2);
        src_views[0].k_bf16 = k0.data();
        src_views[0].v_bf16 = v0.data();
        src_views[1].k_bf16 = k1.data();
        src_views[1].v_bf16 = v1.data();
        src_views[1].kvqsa_k_tail = tail1.data();
        src_views[1].kvqsa_blk_cache = blk1.data();

        std::vector<uint8_t> blob;
        EXPECT_TRUE(ink::mg_export_slot_state_host(lay, src_views, valid_len, blob));
        EXPECT_EQ(blob.size(), ink::mg_slot_state_compute_bytes(lay, valid_len));
        EXPECT_TRUE(ink::mg_validate_slot_state(lay, valid_len, blob));

        std::vector<uint16_t> dk0(8 * kv_dim, 0xFFFFu), dv0(8 * kv_dim, 0xFFFFu);
        std::vector<uint16_t> dk1(32 * kv_dim, 0xFFFFu), dv1(32 * kv_dim, 0xFFFFu);
        std::vector<uint16_t> dtail1(tail1.size(), 0xFFFFu), dblk1(blk1.size(), 0xFFFFu);
        std::vector<ink::MuseGlimmerSlotLayerHostView> dst_views(2);
        dst_views[0].k_bf16 = dk0.data();
        dst_views[0].v_bf16 = dv0.data();
        dst_views[1].k_bf16 = dk1.data();
        dst_views[1].v_bf16 = dv1.data();
        dst_views[1].kvqsa_k_tail = dtail1.data();
        dst_views[1].kvqsa_blk_cache = dblk1.data();

        EXPECT_TRUE(ink::mg_import_slot_state_host(lay, dst_views, valid_len, blob));
        for (int p = valid_len - lay.sliding_window; p < valid_len; ++p) {
            const size_t ring = (size_t)(p % 8);
            for (size_t c = 0; c < kv_dim; ++c) {
                EXPECT_EQ(dk0[ring * kv_dim + c], k0[ring * kv_dim + c]);
                EXPECT_EQ(dv0[ring * kv_dim + c], v0[ring * kv_dim + c]);
            }
        }
        for (int p = 0; p < valid_len; ++p) {
            for (size_t c = 0; c < kv_dim; ++c) {
                EXPECT_EQ(dk1[(size_t)p * kv_dim + c], k1[(size_t)p * kv_dim + c]);
                EXPECT_EQ(dv1[(size_t)p * kv_dim + c], v1[(size_t)p * kv_dim + c]);
            }
        }
        for (size_t i = 0; i < tail1.size(); ++i) EXPECT_EQ(dtail1[i], tail1[i]);
        const size_t n_blks = (size_t)(valid_len / lay.kvqsa_ratio);
        for (size_t i = 0; i < n_blks * (size_t)lay.kvqsa_idx_dim; ++i) EXPECT_EQ(dblk1[i], blk1[i]);

        EXPECT_TRUE(!ink::mg_validate_slot_state(lay, valid_len - 1, blob));
        std::vector<uint8_t> bad_magic = blob;
        bad_magic[0] ^= 0xFFu;
        EXPECT_TRUE(!ink::mg_validate_slot_state(lay, valid_len, bad_magic));
        std::vector<uint8_t> trunc_blob(blob.begin(), blob.end() - 1);
        EXPECT_TRUE(!ink::mg_validate_slot_state(lay, valid_len, trunc_blob));

        ink::MuseGlimmerSlotStateLayout pf_lay = lay;
        pf_lay.kv_int2 = true;
        pf_lay.kvqsa_enabled = false;
        pf_lay.layer_has_kvqsa = {false, false};
        pf_lay.layer_uses_pinforge = {false, true};
        std::vector<uint8_t> ki2(32 * (size_t)lay.kv_heads * 32u), vi2(32 * (size_t)lay.kv_heads * 32u);
        std::vector<uint16_t> ksc(32 * (size_t)lay.kv_heads), vsc(32 * (size_t)lay.kv_heads);
        std::vector<uint16_t> muk((size_t)lay.kv_heads * (size_t)lay.head_dim);
        for (size_t i = 0; i < ki2.size(); ++i) { ki2[i] = (uint8_t)(i * 7u + 1u); vi2[i] = (uint8_t)(i * 11u + 3u); }
        for (size_t i = 0; i < ksc.size(); ++i) { ksc[i] = (uint16_t)(0x3C00u + (i & 0xFFu)); vsc[i] = (uint16_t)(0x3800u + (i & 0xFFu)); }
        for (size_t i = 0; i < muk.size(); ++i) muk[i] = (uint16_t)(0x2200u + i);
        std::vector<ink::MuseGlimmerSlotLayerHostView> pf_src(2), pf_dst(2);
        pf_src[0].k_bf16 = k0.data(); pf_src[0].v_bf16 = v0.data();
        pf_src[1].k_i2 = ki2.data(); pf_src[1].v_i2 = vi2.data();
        pf_src[1].k_sc = ksc.data(); pf_src[1].v_sc = vsc.data();
        pf_src[1].mu_k = muk.data();
        std::vector<uint8_t> dki2(ki2.size(), 0u), dvi2(vi2.size(), 0u);
        std::vector<uint16_t> dksc(ksc.size(), 0u), dvsc(vsc.size(), 0u), dmuk(muk.size(), 0u);
        pf_dst[0].k_bf16 = dk0.data(); pf_dst[0].v_bf16 = dv0.data();
        pf_dst[1].k_i2 = dki2.data(); pf_dst[1].v_i2 = dvi2.data();
        pf_dst[1].k_sc = dksc.data(); pf_dst[1].v_sc = dvsc.data();
        pf_dst[1].mu_k = dmuk.data();
        std::vector<uint8_t> pf_blob;
        EXPECT_TRUE(ink::mg_export_slot_state_host(pf_lay, pf_src, valid_len, pf_blob));
        EXPECT_TRUE(!ink::mg_validate_slot_state(lay, valid_len, pf_blob));
        EXPECT_TRUE(ink::mg_import_slot_state_host(pf_lay, pf_dst, valid_len, pf_blob));
        for (size_t i = 0; i < (size_t)valid_len * (size_t)lay.kv_heads * 32u; ++i) {
            EXPECT_EQ(dki2[i], ki2[i]);
            EXPECT_EQ(dvi2[i], vi2[i]);
        }
        for (size_t i = 0; i < (size_t)valid_len * (size_t)lay.kv_heads; ++i) {
            EXPECT_EQ(dksc[i], ksc[i]);
            EXPECT_EQ(dvsc[i], vsc[i]);
        }
        for (size_t i = 0; i < muk.size(); ++i) EXPECT_EQ(dmuk[i], muk[i]);
    });

    run_test("hy4_flash_slot_state_format_fp8_bf16_swa_indexpool_engram_roundtrip", []() {
        ink::Hy4SlotStateLayout lay{};
        lay.num_layers = 2;
        lay.kv_stride = 64;
        lay.sliding_window = 6;
        lay.max_seq_len = 32;
        lay.idx_dim = 16;
        lay.idx_compress_ratio = 4;
        lay.idx_token_cap = 8;
        lay.idx_pool_cap = 8;
        lay.layer_is_swa = {true, false};
        lay.layer_is_fp8 = {false, true};
        lay.layer_kv_cap = {8, 32};

        const int valid_len = 13;
        std::vector<uint16_t> kv0(8 * (size_t)lay.kv_stride);
        std::vector<uint8_t> kv1_fp8(32 * (size_t)lay.kv_stride);
        std::vector<float> kv1_sc(32 * 2u);
        std::vector<uint16_t> idx_tok1(8 * (size_t)lay.idx_dim);
        std::vector<uint16_t> idx_pool1(8 * (size_t)lay.idx_dim);
        std::vector<int32_t> hist(valid_len);
        for (size_t i = 0; i < kv0.size(); ++i) kv0[i] = (uint16_t)(0x1100u + (i & 0xFFFu));
        for (size_t i = 0; i < kv1_fp8.size(); ++i) kv1_fp8[i] = (uint8_t)((i * 13u + 5u) & 0xFFu);
        for (size_t i = 0; i < kv1_sc.size(); ++i) kv1_sc[i] = 0.25f + 0.01f * (float)i;
        for (size_t i = 0; i < idx_tok1.size(); ++i) idx_tok1[i] = (uint16_t)(0x4000u + i);
        for (size_t i = 0; i < idx_pool1.size(); ++i) idx_pool1[i] = (uint16_t)(0x5000u + i);
        for (int i = 0; i < valid_len; ++i) hist[i] = 100 + i * 3;

        std::vector<ink::Hy4SlotLayerHostView> src_views(2);
        src_views[0].kv_bf16 = kv0.data();
        src_views[1].kv_fp8 = kv1_fp8.data();
        src_views[1].kv_scale = kv1_sc.data();
        src_views[1].idx_token_k = idx_tok1.data();
        src_views[1].idx_pool_k = idx_pool1.data();

        std::vector<uint8_t> blob;
        EXPECT_TRUE(ink::hy4_export_slot_state_host(lay, src_views, hist, valid_len, blob));
        EXPECT_EQ(blob.size(), ink::hy4_slot_state_compute_bytes(lay, valid_len));
        EXPECT_TRUE(ink::hy4_validate_slot_state(lay, valid_len, blob));

        std::vector<uint16_t> dkv0(kv0.size(), 0u);
        std::vector<uint8_t> dkv1_fp8(kv1_fp8.size(), 0u);
        std::vector<float> dkv1_sc(kv1_sc.size(), 0.0f);
        std::vector<uint16_t> didx_tok1(idx_tok1.size(), 0u);
        std::vector<uint16_t> didx_pool1(idx_pool1.size(), 0u);
        std::vector<int32_t> dhist;
        std::vector<ink::Hy4SlotLayerHostView> dst_views(2);
        dst_views[0].kv_bf16 = dkv0.data();
        dst_views[1].kv_fp8 = dkv1_fp8.data();
        dst_views[1].kv_scale = dkv1_sc.data();
        dst_views[1].idx_token_k = didx_tok1.data();
        dst_views[1].idx_pool_k = didx_pool1.data();

        EXPECT_TRUE(ink::hy4_import_slot_state_host(lay, dst_views, dhist, valid_len, blob));
        EXPECT_EQ(dhist.size(), hist.size());
        for (size_t i = 0; i < hist.size(); ++i) EXPECT_EQ(dhist[i], hist[i]);
        for (int p = valid_len - lay.sliding_window; p < valid_len; ++p) {
            const size_t r = (size_t)(p % 8);
            for (int c = 0; c < lay.kv_stride; ++c) {
                EXPECT_EQ(dkv0[r * (size_t)lay.kv_stride + (size_t)c], kv0[r * (size_t)lay.kv_stride + (size_t)c]);
            }
        }
        for (int p = 0; p < valid_len; ++p) {
            for (int c = 0; c < lay.kv_stride; ++c) {
                EXPECT_EQ(dkv1_fp8[(size_t)p * (size_t)lay.kv_stride + (size_t)c],
                          kv1_fp8[(size_t)p * (size_t)lay.kv_stride + (size_t)c]);
            }
            EXPECT_EQ(dkv1_sc[(size_t)p * 2u], kv1_sc[(size_t)p * 2u]);
            EXPECT_EQ(dkv1_sc[(size_t)p * 2u + 1u], kv1_sc[(size_t)p * 2u + 1u]);
        }
        const int tok_start = valid_len - lay.idx_token_cap;
        for (int p = tok_start; p < valid_len; ++p) {
            const size_t r = (size_t)(p % lay.idx_token_cap);
            for (int c = 0; c < lay.idx_dim; ++c) {
                EXPECT_EQ(didx_tok1[r * (size_t)lay.idx_dim + (size_t)c],
                          idx_tok1[r * (size_t)lay.idx_dim + (size_t)c]);
            }
        }
        const int n_pools = valid_len / lay.idx_compress_ratio;
        for (int g = 0; g < n_pools; ++g) {
            for (int c = 0; c < lay.idx_dim; ++c) {
                EXPECT_EQ(didx_pool1[(size_t)g * (size_t)lay.idx_dim + (size_t)c],
                          idx_pool1[(size_t)g * (size_t)lay.idx_dim + (size_t)c]);
            }
        }

        ink::Hy4SlotStateLayout bad_lay = lay;
        bad_lay.layer_is_fp8[1] = false;
        EXPECT_TRUE(!ink::hy4_validate_slot_state(bad_lay, valid_len, blob));
        std::vector<uint8_t> bad_blob = blob;
        bad_blob[0] = 'X';
        EXPECT_TRUE(!ink::hy4_validate_slot_state(lay, valid_len, bad_blob));
    });

    run_test("nemochonk_ssd_prefix_cache_pack_unpack_restart_and_rejection", []() {
        ink::NemoChonkSsdLayout lay{};
        lay.num_dsa_indexers = 1;
        lay.num_dsa_blocks = 2;
        lay.num_gdp_blocks = 2;
        lay.has_mtp = true;
        lay.max_seq_len = 256;
        lay.dim = 16;
        lay.blk_idx_bytes = (size_t)ink::kKvBlockSize * 16u;
        lay.blk_kv_bytes = (size_t)ink::kKvBlockSize * 32u;
        lay.gdp_q_conv_bytes = 24u;
        lay.gdp_k_conv_bytes = 48u;
        lay.gdp_v_conv_bytes = 48u;
        lay.gdp_ssm_bytes = 64u;

        const int num_kv_blocks = 8;
        const int num_blocks = 2;
        std::vector<int32_t> phys_src = {3, 6};
        std::vector<int64_t> tokens((size_t)num_blocks * ink::kKvBlockSize + 5u);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = 500 + (int64_t)i;

        std::vector<uint8_t> p_idx(num_kv_blocks * lay.blk_idx_bytes, 0u);
        std::vector<uint8_t> p_kv0(num_kv_blocks * lay.blk_kv_bytes, 0u);
        std::vector<uint8_t> p_kv1(num_kv_blocks * lay.blk_kv_bytes, 0u);
        std::vector<uint8_t> p_mtp_idx(num_kv_blocks * lay.blk_idx_bytes, 0u);
        std::vector<uint8_t> p_mtp_kv(num_kv_blocks * lay.blk_kv_bytes, 0u);
        for (int b = 0; b < num_blocks; ++b) {
            size_t pb = (size_t)phys_src[b];
            for (size_t j = 0; j < lay.blk_idx_bytes; ++j) {
                p_idx[pb * lay.blk_idx_bytes + j] = (uint8_t)((b * 31 + j) & 0xFFu);
                p_mtp_idx[pb * lay.blk_idx_bytes + j] = (uint8_t)((b * 37 + j + 7) & 0xFFu);
            }
            for (size_t j = 0; j < lay.blk_kv_bytes; ++j) {
                p_kv0[pb * lay.blk_kv_bytes + j] = (uint8_t)((b * 41 + j + 1) & 0xFFu);
                p_kv1[pb * lay.blk_kv_bytes + j] = (uint8_t)((b * 43 + j + 2) & 0xFFu);
                p_mtp_kv[pb * lay.blk_kv_bytes + j] = (uint8_t)((b * 47 + j + 3) & 0xFFu);
            }
        }
        std::vector<std::vector<uint8_t>> sq(2, std::vector<uint8_t>(lay.gdp_q_conv_bytes));
        std::vector<std::vector<uint8_t>> sk(2, std::vector<uint8_t>(lay.gdp_k_conv_bytes));
        std::vector<std::vector<uint8_t>> sv(2, std::vector<uint8_t>(lay.gdp_v_conv_bytes));
        std::vector<std::vector<uint8_t>> ss(2, std::vector<uint8_t>(lay.gdp_ssm_bytes));
        for (int g = 0; g < 2; ++g) {
            for (size_t j = 0; j < sq[g].size(); ++j) sq[g][j] = (uint8_t)(g * 17 + j + 1);
            for (size_t j = 0; j < sk[g].size(); ++j) sk[g][j] = (uint8_t)(g * 19 + j + 2);
            for (size_t j = 0; j < sv[g].size(); ++j) sv[g][j] = (uint8_t)(g * 23 + j + 3);
            for (size_t j = 0; j < ss[g].size(); ++j) ss[g][j] = (uint8_t)(g * 29 + j + 4);
        }
        std::vector<uint8_t> smtp((size_t)lay.dim * 2u, 0xABu);

        ink::NemoChonkHostPoolView src{};
        src.kv_dsa_idx = {p_idx.data()};
        src.kv_dsa_kv = {p_kv0.data(), p_kv1.data()};
        src.kv_mtp_idx = p_mtp_idx.data();
        src.kv_mtp_kv = p_mtp_kv.data();
        src.snap_gdp_q_conv = {sq[0].data(), sq[1].data()};
        src.snap_gdp_k_conv = {sk[0].data(), sk[1].data()};
        src.snap_gdp_v_conv = {sv[0].data(), sv[1].data()};
        src.snap_gdp_ssm = {ss[0].data(), ss[1].data()};
        src.snap_mtp_last_hidden = smtp.data();
        src.snap_pos = num_blocks * ink::kKvBlockSize;
        src.snap_mtp_valid = true;

        const std::string dir = e7::tmp_path("nc_ssd_cache_dir");
        std::filesystem::remove_all(dir);
        struct DirGuard {
            std::string d;
            ~DirGuard() { std::error_code ec; std::filesystem::remove_all(d, ec); }
        } dir_guard{dir};

        const uint64_t fp = 0x1122334455667788ULL;
        ink::SsdKvPayload payload{};
        EXPECT_TRUE(ink::nemochonk_pack_ssd_payload_from_host(lay, src, tokens, num_blocks, num_kv_blocks, phys_src, payload));
        {
            ink::SsdPrefixCacheStore store1;
            store1.init(dir, fp, 1.0);
            EXPECT_TRUE(store1.save(std::move(payload)));
        }

        ink::SsdPrefixCacheStore store2;
        store2.init(dir, fp, 1.0);
        ink::SsdKvPayload loaded{};
        EXPECT_TRUE(store2.load_longest_match(tokens, loaded));
        int out_blocks = 0;
        EXPECT_TRUE(ink::nemochonk_validate_ssd_payload(lay, loaded, out_blocks));
        EXPECT_EQ(out_blocks, num_blocks);

        std::vector<int32_t> phys_dst = {1, 4};
        std::vector<uint8_t> d_idx(p_idx.size(), 0u), d_kv0(p_kv0.size(), 0u), d_kv1(p_kv1.size(), 0u);
        std::vector<uint8_t> d_mtp_idx(p_mtp_idx.size(), 0u), d_mtp_kv(p_mtp_kv.size(), 0u);
        std::vector<std::vector<uint8_t>> dq(2, std::vector<uint8_t>(lay.gdp_q_conv_bytes, 0u));
        std::vector<std::vector<uint8_t>> dk(2, std::vector<uint8_t>(lay.gdp_k_conv_bytes, 0u));
        std::vector<std::vector<uint8_t>> dv(2, std::vector<uint8_t>(lay.gdp_v_conv_bytes, 0u));
        std::vector<std::vector<uint8_t>> ds(2, std::vector<uint8_t>(lay.gdp_ssm_bytes, 0u));
        std::vector<uint8_t> dmtp(smtp.size(), 0u);

        ink::NemoChonkHostPoolView dst{};
        dst.kv_dsa_idx = {d_idx.data()};
        dst.kv_dsa_kv = {d_kv0.data(), d_kv1.data()};
        dst.kv_mtp_idx = d_mtp_idx.data();
        dst.kv_mtp_kv = d_mtp_kv.data();
        dst.snap_gdp_q_conv = {dq[0].data(), dq[1].data()};
        dst.snap_gdp_k_conv = {dk[0].data(), dk[1].data()};
        dst.snap_gdp_v_conv = {dv[0].data(), dv[1].data()};
        dst.snap_gdp_ssm = {ds[0].data(), ds[1].data()};
        dst.snap_mtp_last_hidden = dmtp.data();

        EXPECT_TRUE(ink::nemochonk_unpack_ssd_payload_to_host(lay, loaded, phys_dst, num_kv_blocks, dst));
        EXPECT_EQ(dst.snap_pos, num_blocks * ink::kKvBlockSize);
        EXPECT_TRUE(dst.snap_mtp_valid);
        for (int b = 0; b < num_blocks; ++b) {
            size_t ps = (size_t)phys_src[b];
            size_t pd = (size_t)phys_dst[b];
            EXPECT_EQ(std::memcmp(p_idx.data() + ps * lay.blk_idx_bytes, d_idx.data() + pd * lay.blk_idx_bytes, lay.blk_idx_bytes), 0);
            EXPECT_EQ(std::memcmp(p_kv0.data() + ps * lay.blk_kv_bytes, d_kv0.data() + pd * lay.blk_kv_bytes, lay.blk_kv_bytes), 0);
            EXPECT_EQ(std::memcmp(p_kv1.data() + ps * lay.blk_kv_bytes, d_kv1.data() + pd * lay.blk_kv_bytes, lay.blk_kv_bytes), 0);
            EXPECT_EQ(std::memcmp(p_mtp_idx.data() + ps * lay.blk_idx_bytes, d_mtp_idx.data() + pd * lay.blk_idx_bytes, lay.blk_idx_bytes), 0);
            EXPECT_EQ(std::memcmp(p_mtp_kv.data() + ps * lay.blk_kv_bytes, d_mtp_kv.data() + pd * lay.blk_kv_bytes, lay.blk_kv_bytes), 0);
        }
        for (int g = 0; g < 2; ++g) {
            EXPECT_EQ(dq[g], sq[g]);
            EXPECT_EQ(dk[g], sk[g]);
            EXPECT_EQ(dv[g], sv[g]);
            EXPECT_EQ(ds[g], ss[g]);
        }
        EXPECT_EQ(dmtp, smtp);

        ink::SsdPrefixCacheStore store_mismatch;
        store_mismatch.init(dir, fp ^ 1ULL, 1.0);
        ink::SsdKvPayload miss{};
        EXPECT_TRUE(!store_mismatch.load_longest_match(tokens, miss));

        ink::NemoChonkSsdLayout bad_lay = lay;
        bad_lay.has_mtp = false;
        int dummy_blocks = 0;
        EXPECT_TRUE(!ink::nemochonk_validate_ssd_payload(bad_lay, loaded, dummy_blocks));
    });

    run_test("openai_server_inplace_ssd_slot_spill_restart_reload_mismatch_and_corruption", []() {
        struct MockInplaceSsdModel : cov::ScriptedModel {
            uint64_t fp = 0xCAFEBABE12345678ULL;
            std::vector<std::vector<int32_t>> slot_toks;
            std::atomic<int> export_calls{0};
            std::atomic<int> import_calls{0};
            std::atomic<int> prefill_tokens_seen{0};

            void init_mock(const std::string& gguf_path) {
                quiet = true;
                n_threads = 1;
                load(gguf_path, 4096, 2048, 2);
                num_snapshots = 0;
                slot_toks.assign(2, {});
                set_script({2});
            }

            bool supports_slot_state_spill() const { return true; }
            uint64_t slot_state_fingerprint() const { return fp; }
            bool export_slot_state(int slot_id, int valid_len, std::vector<uint8_t>& out) {
                if (slot_id < 0 || slot_id >= (int)slot_toks.size()) return false;
                if (valid_len <= 0 || valid_len > (int)slot_toks[(size_t)slot_id].size()) return false;
                out.resize((size_t)valid_len * sizeof(int32_t));
                std::memcpy(out.data(), slot_toks[(size_t)slot_id].data(), out.size());
                export_calls.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            bool import_slot_state(int slot_id, int valid_len, const std::vector<uint8_t>& in) {
                if (slot_id < 0 || slot_id >= (int)slot_toks.size()) return false;
                if (valid_len <= 0 || in.size() != (size_t)valid_len * sizeof(int32_t)) return false;
                slot_toks[(size_t)slot_id].resize((size_t)valid_len);
                std::memcpy(slot_toks[(size_t)slot_id].data(), in.data(), in.size());
                import_calls.fetch_add(1, std::memory_order_relaxed);
                return true;
            }
            int32_t forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id = 0) {
                auto& st = slot_toks[(size_t)slot_id];
                if ((int)st.size() < start_pos + T) st.resize((size_t)(start_pos + T), 0);
                for (int i = 0; i < T; ++i) st[(size_t)(start_pos + i)] = h_tokens[i];
                prefill_tokens_seen.fetch_add(T, std::memory_order_relaxed);
                return cov::ScriptedModel::forward_and_greedy(h_tokens, T, start_pos, slot_id);
            }
            void forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) {
                auto& st = slot_toks[(size_t)slot_id];
                if ((int)st.size() < start_pos + T) st.resize((size_t)(start_pos + T), 0);
                for (int i = 0; i < T; ++i) st[(size_t)(start_pos + i)] = h_tokens[i];
                prefill_tokens_seen.fetch_add(T, std::memory_order_relaxed);
                cov::ScriptedModel::forward_logits(h_tokens, T, start_pos, h_logits, slot_id);
            }
        };

        const std::string gguf_path = e7::tmp_path("openai_inplace_ssd_mock.gguf");
        e7::TinySpec spec;
        e7::build_tiny_gguf(spec, gguf_path);
        struct GgufGuard {
            std::string p;
            ~GgufGuard() { std::remove(p.c_str()); }
        } gguf_guard{gguf_path};

        ink::Tokenizer tok;
        std::vector<std::string> vocab = {"<unk>", "<s>", "</s>"};
        std::vector<double> ttypes = {2.0, 3.0, 3.0};
        for (int b = 0; b < 256; ++b) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
            vocab.push_back(buf);
            ttypes.push_back(6.0);
        }
        static const std::vector<std::string> kNoMerges;
        tok.load_from_vocab(vocab, &ttypes, kNoMerges, true, nullptr, true);
        tok.eos_id = 2;

        const std::string dir = e7::tmp_path("openai_inplace_ssd_dir");
        std::filesystem::remove_all(dir);
        struct DirGuard {
            std::string d;
            ~DirGuard() { std::error_code ec; std::filesystem::remove_all(d, ec); }
        } dir_guard{dir};

        std::string shared_prefix(1200, 'A');
        for (size_t i = 0; i < shared_prefix.size(); ++i) shared_prefix[i] = (char)('A' + (i % 26));
        const std::string body1 = std::string(R"({"model":"m","temperature":0,"max_tokens":1,"messages":[{"role":"user","content":")") +
                                  shared_prefix + R"("}]})";
        const std::string body2 = std::string(R"({"model":"m","temperature":0,"max_tokens":1,"messages":[{"role":"user","content":")") +
                                  shared_prefix + R"("},{"role":"assistant","content":""},{"role":"user","content":"follow up"}]})";

        {
            MockInplaceSsdModel m1;
            m1.init_mock(gguf_path);
            ink::DeepSeekSsdSlotCache ssd1;
            ssd1.init(dir, m1.slot_state_fingerprint(), 1.0);
            const int port1 = e7::free_tcp_port();
            ink::OpenAIServer<MockInplaceSsdModel> srv1(m1, tok, "m", port1, "", "", 0.0f, 1.0f, false, false);
            srv1.set_ssd_slot_cache(&ssd1);
            std::thread t1([&] { srv1.run(); });
            auto r1 = cov::http_req(port1, "POST", "/v1/chat/completions", body1);
            EXPECT_EQ(r1.status, 200);
            srv1.request_stop();
            if (t1.joinable()) t1.join();
            ssd1.flush();
            EXPECT_TRUE(m1.export_calls.load() >= 1);
            EXPECT_TRUE(ssd1.entry_count() >= 1u);
        }

        {
            MockInplaceSsdModel m2;
            m2.init_mock(gguf_path);
            ink::DeepSeekSsdSlotCache ssd2;
            ssd2.init(dir, m2.slot_state_fingerprint(), 1.0);
            EXPECT_TRUE(ssd2.entry_count() >= 1u);
            const int port2 = e7::free_tcp_port();
            ink::OpenAIServer<MockInplaceSsdModel> srv2(m2, tok, "m", port2, "", "", 0.0f, 1.0f, false, false);
            srv2.set_ssd_slot_cache(&ssd2);
            std::thread t2([&] { srv2.run(); });
            auto r2 = cov::http_req(port2, "POST", "/v1/chat/completions", body2);
            EXPECT_EQ(r2.status, 200);
            srv2.request_stop();
            if (t2.joinable()) t2.join();
            EXPECT_TRUE(m2.import_calls.load() >= 1);
            EXPECT_TRUE(m2.prefill_tokens_seen.load() < 200);
        }

        {
            MockInplaceSsdModel m3;
            m3.init_mock(gguf_path);
            m3.fp ^= 0xFFULL;
            ink::DeepSeekSsdSlotCache ssd3;
            ssd3.init(dir, m3.slot_state_fingerprint(), 1.0);
            EXPECT_EQ(ssd3.entry_count(), (size_t)0);
            const int port3 = e7::free_tcp_port();
            ink::OpenAIServer<MockInplaceSsdModel> srv3(m3, tok, "m", port3, "", "", 0.0f, 1.0f, false, false);
            srv3.set_ssd_slot_cache(&ssd3);
            std::thread t3([&] { srv3.run(); });
            auto r3 = cov::http_req(port3, "POST", "/v1/chat/completions", body2);
            EXPECT_EQ(r3.status, 200);
            srv3.request_stop();
            if (t3.joinable()) t3.join();
            EXPECT_EQ(m3.import_calls.load(), 0);
            EXPECT_TRUE(m3.prefill_tokens_seen.load() > 1000);
        }

        for (const auto& de : std::filesystem::directory_iterator(dir)) {
            if (de.is_regular_file() && de.path().extension() == ".wgds") {
                std::fstream f(de.path(), std::ios::in | std::ios::out | std::ios::binary);
                f.seekp(-4, std::ios::end);
                char junk[4] = {'B', 'A', 'D', '!'};
                f.write(junk, 4);
            }
        }
        {
            MockInplaceSsdModel m4;
            m4.init_mock(gguf_path);
            ink::DeepSeekSsdSlotCache ssd4;
            ssd4.init(dir, m4.slot_state_fingerprint(), 1.0);
            const int port4 = e7::free_tcp_port();
            ink::OpenAIServer<MockInplaceSsdModel> srv4(m4, tok, "m", port4, "", "", 0.0f, 1.0f, false, false);
            srv4.set_ssd_slot_cache(&ssd4);
            std::thread t4([&] { srv4.run(); });
            auto r4 = cov::http_req(port4, "POST", "/v1/chat/completions", body2);
            EXPECT_EQ(r4.status, 200);
            srv4.request_stop();
            if (t4.joinable()) t4.join();
            EXPECT_EQ(m4.import_calls.load(), 0);
            EXPECT_TRUE(m4.prefill_tokens_seen.load() > 1000);
        }
    });
