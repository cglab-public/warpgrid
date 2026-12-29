// Host unit tests for src/fast_compress.hpp and compressed SSD prefix cache (SPEC-24)
#include "../src/fast_compress.hpp"
#include "../src/models/qwen4/hicache_policy.hpp"

namespace fast_compress_tests {
using namespace ink;
namespace fc = ink::fast_compress;

#define FC_CHECK(cond, msg) EXPECT_TRUE((cond))

static void set_env_var(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

static void test_fp16_codec() {
    // 1. Edge cases: +-0, +-Inf, NaN, clamping finite > 65504, subnormals, normal values
    std::vector<float> edge = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.25f, 15.73f, -15.73f,
        65504.0f, -65504.0f, 65520.0f, -65520.0f, 1.0e20f, -1.0e20f,
        1.0e-5f, -1.0e-5f, 6.0e-8f, -6.0e-8f, 3.5e-8f, -3.5e-8f, 2.9802322e-8f, 1.0e-30f, -1.0e-30f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };
    std::vector<uint16_t> h_vec(edge.size());
    std::vector<float> rt(edge.size());
    fc::fp32_to_fp16_buf(edge.data(), h_vec.data(), edge.size());
    fc::fp16_to_fp32_buf(h_vec.data(), rt.data(), edge.size());

    // Parity with scalar for every element (except NaN payload bits)
    for (size_t i = 0; i < edge.size(); ++i) {
        uint16_t hs = fc::float_to_fp16_scalar(edge[i]);
        if (std::isnan(edge[i])) {
            FC_CHECK(std::isnan(rt[i]), "FP16 NaN preserved");
        } else if (std::isinf(edge[i])) {
            FC_CHECK(std::isinf(rt[i]) && std::signbit(rt[i]) == std::signbit(edge[i]), "FP16 Inf preserved");
        } else {
            FC_CHECK(h_vec[i] == hs, "FP16 AVX2/scalar bit-exact match");
            FC_CHECK(std::isfinite(rt[i]), "FP16 finite never overflows to Inf");
            if (std::fabs(edge[i]) > 65504.0f) {
                FC_CHECK(rt[i] == (edge[i] > 0.0f ? 65504.0f : -65504.0f), "FP16 finite clamped to +-65504");
            }
        }
    }

    // 2. Various tail lengths & realistic DeltaNet SSM distribution
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    for (size_t n : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(9), size_t(15), size_t(16), size_t(17), size_t(65539)}) {
        std::vector<float> src(n);
        for (size_t i = 0; i < n; ++i) src[i] = nd(rng);
        std::vector<uint16_t> h(n);
        std::vector<float> dst(n);
        fc::fp32_to_fp16_buf(src.data(), h.data(), n);
        fc::fp16_to_fp32_buf(h.data(), dst.data(), n);
        double sq_err = 0.0, sq_ref = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double d = static_cast<double>(dst[i]) - static_cast<double>(src[i]);
            sq_err += d * d;
            sq_ref += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        }
        if (n >= 16) {
            double rel_l2 = std::sqrt(sq_err / (sq_ref + 1e-30));
            FC_CHECK(rel_l2 < 5e-4, "FP16 relative L2 error < 5e-4 on Gaussian SSM state");
        }
    }

    // 3. Throughput check on 1 full DeltaNet layer (524,288 floats = 2 MiB FP32 -> 1 MiB FP16)
    constexpr size_t kLayerElems = 32u * 128u * 128u;
    std::vector<float> layer_f32(kLayerElems);
    for (size_t i = 0; i < kLayerElems; ++i) layer_f32[i] = nd(rng);
    std::vector<uint16_t> layer_f16(kLayerElems);
    std::vector<float> layer_out(kLayerElems);
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 30; ++it) {
        fc::fp32_to_fp16_buf(layer_f32.data(), layer_f16.data(), kLayerElems);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 30; ++it) {
        fc::fp16_to_fp32_buf(layer_f16.data(), layer_out.data(), kLayerElems);
    }
    auto t2 = std::chrono::steady_clock::now();
    double ms_enc = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_dec = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("[bench] 30-layer SSM FP32->FP16: %.2f ms (%.1f GB/s) | FP16->FP32: %.2f ms (%.1f GB/s)\n",
                ms_enc, (60.0 / 1024.0) / (ms_enc / 1000.0),
                ms_dec, (60.0 / 1024.0) / (ms_dec / 1000.0));
}

static void test_byte_shuffle() {
    std::mt19937 rng(123);
    for (uint8_t stride : {uint8_t(1), uint8_t(2), uint8_t(4)}) {
        for (size_t n : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(4), size_t(31), size_t(32), size_t(33), size_t(65537)}) {
            std::vector<uint8_t> src(n), shuf(n), rt(n);
            for (size_t i = 0; i < n; ++i) src[i] = static_cast<uint8_t>(rng() & 0xFFu);
            fc::byte_shuffle(src.data(), shuf.data(), n, stride);
            fc::byte_unshuffle(shuf.data(), rt.data(), n, stride);
            FC_CHECK(rt == src, "byte_shuffle/unshuffle round-trip");
        }
    }
}

static void test_lz4_block_and_adversarial() {
    std::mt19937 rng(999);

    auto roundtrip = [](const std::vector<uint8_t>& in, const char* label) {
        std::vector<uint8_t> comp(fc::lz4_compress_bound(in.size()));
        size_t csz = fc::lz4_compress_block(in.data(), in.size(), comp.data(), comp.size());
        if (in.empty()) {
            FC_CHECK(csz == 0u, "lz4 empty returns 0");
            return;
        }
        FC_CHECK(csz > 0u && csz <= comp.size(), label);
        std::vector<uint8_t> dec(in.size());
        bool ok = fc::lz4_decompress_block(comp.data(), csz, dec.data(), dec.size());
        FC_CHECK(ok && dec == in, label);
    };

    // Tiny inputs 0..20
    for (size_t n = 0; n <= 20; ++n) {
        std::vector<uint8_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);
        roundtrip(v, "lz4 tiny");
    }

    // RLE / overlapping matches (offset 1, 2, 3, 5, 7, 8, 16)
    for (size_t period : {size_t(1), size_t(2), size_t(3), size_t(5), size_t(7), size_t(8), size_t(16)}) {
        std::vector<uint8_t> v(65536);
        for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>('A' + (i % period));
        std::vector<uint8_t> comp(fc::lz4_compress_bound(v.size()));
        size_t csz = fc::lz4_compress_block(v.data(), v.size(), comp.data(), comp.size());
        FC_CHECK(csz > 0u && csz < 1024u, "lz4 RLE compresses strongly");
        std::vector<uint8_t> dec(v.size());
        FC_CHECK(fc::lz4_decompress_block(comp.data(), csz, dec.data(), dec.size()) && dec == v,
              "lz4 RLE round-trip");
    }

    // Random incompressible
    {
        std::vector<uint8_t> v(131072);
        for (auto& b : v) b = static_cast<uint8_t>(rng() & 0xFFu);
        roundtrip(v, "lz4 random 128KiB");
    }

    // Adversarial / malformed LZ4 streams (must fail closed without UB/ASan)
    {
        std::vector<uint8_t> out(64);
        // Offset == 0
        uint8_t bad_zero_off[] = {0x10, 'X', 0x00, 0x00};
        FC_CHECK(!fc::lz4_decompress_block(bad_zero_off, sizeof(bad_zero_off), out.data(), 10), "reject offset=0");
        // Offset > written
        uint8_t bad_big_off[] = {0x10, 'X', 0x05, 0x00};
        FC_CHECK(!fc::lz4_decompress_block(bad_big_off, sizeof(bad_big_off), out.data(), 10), "reject offset>written");
        // Truncated literal length
        uint8_t bad_trunc_lit[] = {0xF0, 0xFF, 0xFF};
        FC_CHECK(!fc::lz4_decompress_block(bad_trunc_lit, sizeof(bad_trunc_lit), out.data(), 64), "reject truncated litlen");
        // Truncated offset
        uint8_t bad_trunc_off[] = {0x10, 'A', 0x01};
        FC_CHECK(!fc::lz4_decompress_block(bad_trunc_off, sizeof(bad_trunc_off), out.data(), 10), "reject truncated offset");
        // Exact size mismatch (output too short)
        uint8_t valid_4[] = {0x40, 'A', 'B', 'C', 'D'};
        FC_CHECK(fc::lz4_decompress_block(valid_4, sizeof(valid_4), out.data(), 4), "accept exact 4");
        FC_CHECK(!fc::lz4_decompress_block(valid_4, sizeof(valid_4), out.data(), 5), "reject underflow dst size");
        FC_CHECK(!fc::lz4_decompress_block(valid_4, sizeof(valid_4), out.data(), 3), "reject overflow dst size");
    }

    // Canonical Huffman block codec (constant, skewed, Fibonacci length-clamped >11 bits, adversarial)
    {
        // Constant single-symbol
        std::vector<uint8_t> cbuf(4096, 0x3Cu);
        std::vector<uint8_t> ccomp(cbuf.size() + 256u), cdec(cbuf.size());
        size_t csz = fc::huff_compress_block(cbuf.data(), cbuf.size(), ccomp.data(), ccomp.size());
        FC_CHECK(csz == 2u, "huff constant block is 2 bytes");
        FC_CHECK(fc::huff_decompress_block(ccomp.data(), csz, cdec.data(), cdec.size()) && cdec == cbuf,
              "huff constant round-trip");

        // Deep tree forcing >11-bit clamping (exponentially skewed frequencies across 20 symbols)
        std::vector<uint8_t> fib;
        uint32_t a = 1, b = 1;
        for (int sym = 0; sym < 22; ++sym) {
            for (uint32_t k = 0; k < a; ++k) fib.push_back(static_cast<uint8_t>(sym));
            uint32_t next = a + b;
            a = b; b = next;
        }
        std::vector<uint8_t> fcomp(fib.size() + 256u), fdec(fib.size());
        size_t fsz = fc::huff_compress_block(fib.data(), fib.size(), fcomp.data(), fcomp.size());
        FC_CHECK(fsz > 0u && fsz < fib.size(), "huff Fibonacci length-clamped compresses");
        FC_CHECK(fc::huff_decompress_block(fcomp.data(), fsz, fdec.data(), fdec.size()) && fdec == fib,
              "huff Fibonacci length-clamped round-trip");

        // Adversarial Huffman headers
        uint8_t bad_len[2] = {12u, 0u};
        std::vector<uint8_t> hout(16);
        FC_CHECK(!fc::huff_decompress_block(bad_len, sizeof(bad_len), hout.data(), 16), "huff reject max_len > 11");
        FC_CHECK(!fc::huff_decompress_block(fcomp.data(), fsz - 1u, fdec.data(), fdec.size()),
              "huff reject truncated bitstream");
        std::vector<uint8_t> extra = fcomp;
        extra.resize(fsz + 2u, 0u);
        FC_CHECK(!fc::huff_decompress_block(extra.data(), extra.size(), fdec.data(), fdec.size()),
              "huff reject trailing bytes");
    }
}

static void test_chunked_container_and_adversarial() {
    std::mt19937 rng(777);
    // Mixed payload: 1.5 MiB with alternating compressible FP16-like and random incompressible chunks
    constexpr size_t kN = 1536u * 1024u + 137u;
    std::vector<uint8_t> src(kN);
    for (size_t i = 0; i < kN; ++i) {
        size_t chunk = i / (256u * 1024u);
        if ((chunk % 2u) == 0u) {
            // FP16-like: low byte varies, high byte concentrated around 0x38..0x3C
            src[i] = ((i & 1u) == 0u) ? static_cast<uint8_t>(rng() & 0xFFu)
                                      : static_cast<uint8_t>(0x38u + (rng() % 5u));
        } else {
            src[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
    }

    for (uint8_t stride : {uint8_t(1), uint8_t(2), uint8_t(4)}) {
        std::vector<uint8_t> comp, dec;
        FC_CHECK(fc::chunked_lz4_compress(src.data(), src.size(), comp, stride, fc::kDefaultChunkBytes, 4),
              "chunked compress succeeds");
        FC_CHECK(fc::chunked_lz4_decompress(comp.data(), comp.size(), dec, kN, 4),
              "chunked decompress succeeds");
        FC_CHECK(dec == src, "chunked round-trip exact");

        // Anti-compression-bomb cap check
        std::vector<uint8_t> small_dec;
        FC_CHECK(!fc::chunked_lz4_decompress(comp.data(), comp.size(), small_dec, kN - 1u, 4),
              "reject orig_size > max_out_bytes");

        // Bad magic
        std::vector<uint8_t> bad = comp;
        bad[0] = 'X';
        FC_CHECK(!fc::chunked_lz4_decompress(bad.data(), bad.size(), small_dec, kN, 2), "reject bad magic");

        // Bad stride
        bad = comp;
        bad[5] = 3u;
        FC_CHECK(!fc::chunked_lz4_decompress(bad.data(), bad.size(), small_dec, kN, 2), "reject bad stride");

        // Truncated stream
        FC_CHECK(!fc::chunked_lz4_decompress(comp.data(), comp.size() - 1u, small_dec, kN, 2), "reject truncated");
    }

    // Empty container round-trip
    std::vector<uint8_t> empty_comp, empty_dec;
    FC_CHECK(fc::chunked_lz4_compress(nullptr, 0, empty_comp, 2), "empty container compress");
    FC_CHECK(fc::chunked_lz4_decompress(empty_comp.data(), empty_comp.size(), empty_dec, 1024), "empty container decompress");
    FC_CHECK(empty_dec.empty(), "empty container stays empty");
}

static void test_ssd_store_compressed_and_compat() {
    namespace fs = std::filesystem;
    const fs::path base = fs::temp_directory_path() / "wg_spec24_ssd_test";
    std::error_code ec;
    fs::remove_all(base, ec);

    // Build realistic compressible payload (FP8 KV + FP16 SSM snapshot)
    auto make_payload = [](int num_blocks, uint32_t flags) {
        SsdKvPayload p;
        p.hdr.num_blocks = static_cast<uint32_t>(num_blocks);
        p.hdr.num_global_visits = 10;
        p.hdr.num_local_visits = 30;
        p.hdr.kv_dim = 512;
        p.hdr.num_kv_heads = 2;
        p.hdr.hidden_size = 2048;
        p.hdr.local_cap = 4;
        p.hdr.flags = flags;
        p.tokens.resize(static_cast<size_t>(num_blocks) * kKvBlockSize);
        for (size_t i = 0; i < p.tokens.size(); ++i) p.tokens[i] = static_cast<int64_t>(1000 + i);

        // Structured compressible global KV (256 KiB) + local FP16 SSM (1 MiB)
        p.global_kv_raw.resize(256u * 1024u);
        for (size_t i = 0; i < p.global_kv_raw.size(); ++i) {
            p.global_kv_raw[i] = static_cast<uint8_t>((i / 16u) & 0x3Fu);
        }
        p.local_snap_raw.resize(1024u * 1024u);
        for (size_t i = 0; i < p.local_snap_raw.size(); i += 2u) {
            p.local_snap_raw[i] = static_cast<uint8_t>((i * 13u) & 0xFFu);
            p.local_snap_raw[i + 1u] = static_cast<uint8_t>(0x38u + ((i / 64u) % 4u));
        }
        return p;
    };

    // 1. Single-dir compressed save + load
    {
        fs::path d1 = base / "single";
        SsdPrefixCacheStore store;
        store.init(d1.string(), 0xCAFEBABE12345678ULL, 1.0);
        FC_CHECK(store.enabled(), "single store enabled");

        set_env_var("WARPGRID_SSD_COMPRESS", "1");
        SsdKvPayload orig = make_payload(2, kSsdKvFlagQwen4CudaFp8 | kSsdKvFlagSsmFp16);
        const size_t raw_sz = orig.global_kv_raw.size() + orig.local_snap_raw.size();
        FC_CHECK(store.save(orig), "compressed single save succeeds");

        // Verify on-disk file is strictly smaller than raw payload
        uint64_t disk_sz = 0;
        fs::path wgkv_file;
        for (const auto& entry : fs::directory_iterator(d1)) {
            if (entry.path().extension() == ".wgkv") {
                disk_sz = entry.file_size();
                wgkv_file = entry.path();
            }
        }
        FC_CHECK(disk_sz > 0 && disk_sz < raw_sz, "compressed .wgkv smaller than raw on disk");

        // Load back and verify bit-exact + kSsdKvFlagLz4Compressed stripped
        std::vector<int64_t> prompt = orig.tokens;
        prompt.push_back(999999);
        SsdKvPayload loaded;
        FC_CHECK(store.load_longest_match(prompt, loaded), "compressed single load succeeds");
        FC_CHECK((loaded.hdr.flags & kSsdKvFlagLz4Compressed) == 0u, "LZ4 flag stripped on load");
        FC_CHECK(loaded.hdr.flags == orig.hdr.flags, "original flags preserved");
        FC_CHECK(loaded.global_kv_raw == orig.global_kv_raw, "global_kv_raw bit-exact");
        FC_CHECK(loaded.local_snap_raw == orig.local_snap_raw, "local_snap_raw bit-exact");

        // Corrupt 1 byte on disk -> checksum rejects before decompressing
        {
            std::fstream f(wgkv_file, std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(static_cast<std::streamoff>(disk_sz - 16u));
            char ch = 0;
            f.read(&ch, 1);
            ch ^= 0x55;
            f.seekp(static_cast<std::streamoff>(disk_sz - 16u));
            f.write(&ch, 1);
        }
        SsdKvPayload corrupt_out;
        FC_CHECK(!store.load_longest_match(prompt, corrupt_out), "corrupted compressed .wgkv fails closed");
    }

    // 2. Backward compatibility: uncompressed save -> compressed-enabled load
    {
        fs::path d2 = base / "compat";
        SsdPrefixCacheStore store;
        store.init(d2.string(), 0x1122334455667788ULL, 1.0);

        set_env_var("WARPGRID_SSD_COMPRESS", "0");
        SsdKvPayload orig = make_payload(2, kSsdKvFlagQwen4CudaFp8);
        FC_CHECK(store.save(orig), "uncompressed save succeeds");

        set_env_var("WARPGRID_SSD_COMPRESS", "1");
        std::vector<int64_t> prompt = orig.tokens;
        prompt.push_back(424242);
        SsdKvPayload loaded;
        FC_CHECK(store.load_longest_match(prompt, loaded), "legacy uncompressed .wgkv loads with compress=1");
        FC_CHECK(loaded.global_kv_raw == orig.global_kv_raw && loaded.local_snap_raw == orig.local_snap_raw,
              "legacy uncompressed payload bit-exact");
    }

    // 3. Striped 4-dir compressed save + load
    {
        std::string spec = (base / "s0").string() + "," + (base / "s1").string() + "," +
                           (base / "s2").string() + "," + (base / "s3").string();
        SsdPrefixCacheStore store;
        store.init(spec, 0xDEADBEEF87654321ULL, 1.0);
        FC_CHECK(store.enabled() && store.num_stripes() == 4, "4-dir striped store enabled");

        set_env_var("WARPGRID_SSD_COMPRESS", "1");
        SsdKvPayload orig = make_payload(3, kSsdKvFlagQwen4CudaFp8 | kSsdKvFlagSsmFp16);
        FC_CHECK(store.save(orig), "striped compressed save succeeds");

        std::vector<int64_t> prompt = orig.tokens;
        prompt.push_back(777777);
        SsdKvPayload loaded;
        FC_CHECK(store.load_longest_match(prompt, loaded), "striped compressed load succeeds");
        FC_CHECK((loaded.hdr.flags & kSsdKvFlagLz4Compressed) == 0u, "striped LZ4 flag stripped");
        FC_CHECK(loaded.global_kv_raw == orig.global_kv_raw && loaded.local_snap_raw == orig.local_snap_raw,
              "striped compressed payload bit-exact");
    }

    // 4. Qwen4CudaSsdLayout FP16 SSM flag validation + HiCache 32-snapshot budget scaling
    {
        Qwen4CudaSsdLayout lay{};
        lay.fp8_kv = true;
        lay.ssm_fp16 = true;
        lay.n_full = 2;
        lay.n_lin = 2;
        lay.kv_heads_loc = 2;
        lay.head_dim = 16;
        lay.hidden_size = 64;
        lay.indexer_compress_ratio = 4;
        lay.indexer_head_dim = 16;
        lay.blk_kv_bytes = kKvBlockSize * 2 * 16;
        lay.blk_sc_bytes = kKvBlockSize * 2 * sizeof(float);
        lay.blk_idx_bytes = (kKvBlockSize / 4) * 16 * sizeof(uint16_t);
        lay.conv_bytes = 64;
        lay.ssm_bytes = 128; // FP16 size
        lay.tail_bytes = 32;
        lay.ple_tok_hist_bytes = 16;
        lay.ple_conv_bytes = 64;
        FC_CHECK(lay.expected_flags() == (kSsdKvFlagQwen4CudaFp8 | kSsdKvFlagSsmFp16),
              "Qwen4CudaSsdLayout expected_flags includes kSsdKvFlagSsmFp16");

        HiCacheBudgetRequest req{};
        req.low_mem = true;
        req.vram_total_gib = 6.0;
        req.host_mem_avail_gib = 18.0;
        req.host_mem_known = true;
        req.requested_ram_gb = -1.0;
        req.max_slots = 1;
        req.max_seq_len = 65536;
        req.bytes_per_block = 704u * 1024u;          // Qwen4 FP8 KV block (~688 KiB)
        req.bytes_per_snapshot = 31u * 1024u * 1024u; // Compact FP16 SSM snapshot (~31.5 MiB)
        req.max_host_snapshots = 32;
        HiCachePlan plan = compute_hicache_plan(req);
        FC_CHECK(plan.enabled && plan.host_backed, "HiCache Tier-2 enabled");
        FC_CHECK(plan.num_snapshots == 32, "Compact FP16 SSM scales Tier-2 snapshots to 32");
        std::printf("[plan] Tier-2 RAM: budget=%.2f GiB -> %d KV blocks (%.2f GiB) + %d FP16 snapshots (%.2f GiB)\n",
                    plan.budget_gib, plan.num_kv_blocks, plan.kv_pool_gib, plan.num_snapshots, plan.snap_pool_gib);
    }

    fs::remove_all(base, ec);
    set_env_var("WARPGRID_SSD_COMPRESS", nullptr);
}

static void test_ssd_compress_decompression_cap_bounds() {
    FC_CHECK(SsdPrefixCacheStore::max_decompressed_bytes(0u) == (512ULL << 20),
          "max_decompressed_bytes floor at 512 MiB");
    FC_CHECK(SsdPrefixCacheStore::max_decompressed_bytes(1ULL << 30) == (2ULL << 30),
          "max_decompressed_bytes scales 2x hard_cap");
    FC_CHECK(SsdPrefixCacheStore::max_decompressed_bytes(16ULL << 30) == (4ULL << 30),
          "max_decompressed_bytes caps at 4 GiB");
    FC_CHECK(SsdPrefixCacheStore::max_decompressed_bytes(std::numeric_limits<uint64_t>::max()) == (4ULL << 30),
          "max_decompressed_bytes avoids u64 overflow");
}


#undef FC_CHECK
} // namespace fast_compress_tests
