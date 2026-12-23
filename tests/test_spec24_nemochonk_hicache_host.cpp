// SPEC-24 Host/ASan/UBSan Unit Tests: NemoChonk Tier-3 NVMe SSD HiCache (policy, geometry,
// generic-pack pack/unpack roundtrip, validation, TP agreement, SSD dir namespacing).
#include "models/nemochonk/hicache.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int g_pass = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

namespace t {

// Test geometry: default rows (idx 132 / kv 528, block 64) + small fake GDP snapshot slices
// {16,20,24,28} per GDP block to keep roundtrip buffers fast under ASan.
static ink::NemoChonkSsdGeometry make_geom(int num_gdp = 40) {
    ink::NemoChonkSsdGeometry g;
    g.num_gdp_blocks = num_gdp;
    g.snap_slice_bytes.assign(static_cast<size_t>(num_gdp) * 4u, 0);
    for (int i = 0; i < num_gdp; ++i) {
        g.snap_slice_bytes[static_cast<size_t>(i) * 4u + 0] = 16;
        g.snap_slice_bytes[static_cast<size_t>(i) * 4u + 1] = 20;
        g.snap_slice_bytes[static_cast<size_t>(i) * 4u + 2] = 24;
        g.snap_slice_bytes[static_cast<size_t>(i) * 4u + 3] = 28;
    }
    return g;
}

static size_t snap_payload_expect(const ink::NemoChonkSsdGeometry& g) {
    size_t s = sizeof(int32_t);
    for (size_t b : g.snap_slice_bytes) s += b;
    return s;
}

struct PlaneSet {
    std::vector<std::vector<uint8_t>> idx;  // [layer][pool_blocks * 64 * idx_row_bytes]
    std::vector<std::vector<uint8_t>> kv;   // [layer][pool_blocks * 64 * kv_row_bytes]
    std::vector<const uint8_t*> idx_ptrs;
    std::vector<uint8_t*> idx_dst_ptrs;
    std::vector<const uint8_t*> kv_ptrs;
    std::vector<uint8_t*> kv_dst_ptrs;
};

static void fill_planes(PlaneSet& p, int pool_blocks, bool zero) {
    const size_t idx_blk = 64u * 132u;
    const size_t kv_blk = 64u * 528u;
    for (size_t l = 0; l < p.idx.size(); ++l) {
        for (int b = 0; b < pool_blocks; ++b) {
            for (size_t i = 0; i < idx_blk; ++i) {
                const size_t off = static_cast<size_t>(b) * idx_blk + i;
                p.idx[l][off] = zero ? 0
                    : static_cast<uint8_t>(((l + 1) * 131u + static_cast<unsigned>(b) * 97u +
                                            static_cast<unsigned>(i) * 31u + (i >> 8) * 7u) % 251u + 1u);
            }
            for (size_t i = 0; i < kv_blk; ++i) {
                const size_t off = static_cast<size_t>(b) * kv_blk + i;
                p.kv[l][off] = zero ? 0
                    : static_cast<uint8_t>(((l + 2) * 149u + static_cast<unsigned>(b) * 83u +
                                            static_cast<unsigned>(i) * 17u + (i >> 10) * 13u) % 253u + 2u);
            }
        }
    }
}

static PlaneSet make_src_planes(const ink::NemoChonkSsdGeometry& g, int pool_blocks) {
    PlaneSet p;
    for (int l = 0; l < g.num_dsa_indexers; ++l) {
        p.idx.emplace_back(static_cast<size_t>(pool_blocks) * g.kv_block_tokens * g.idx_row_bytes, 0);
        p.kv.emplace_back(static_cast<size_t>(pool_blocks) * g.kv_block_tokens * g.kv_row_bytes, 0);
    }
    fill_planes(p, pool_blocks, false);
    for (auto& v : p.idx) p.idx_ptrs.push_back(v.data());
    for (auto& v : p.kv) p.kv_ptrs.push_back(v.data());
    return p;
}

static PlaneSet make_dst_planes(const ink::NemoChonkSsdGeometry& g, int pool_blocks) {
    PlaneSet p;
    for (int l = 0; l < g.num_dsa_indexers; ++l) {
        p.idx.emplace_back(static_cast<size_t>(pool_blocks) * g.kv_block_tokens * g.idx_row_bytes, 0);
        p.kv.emplace_back(static_cast<size_t>(pool_blocks) * g.kv_block_tokens * g.kv_row_bytes, 0);
    }
    for (auto& v : p.idx) p.idx_dst_ptrs.push_back(v.data());
    for (auto& v : p.kv) p.kv_dst_ptrs.push_back(v.data());
    return p;
}

static std::vector<std::vector<ink::NcSnapSlice>> make_snap_src(const ink::NemoChonkSsdGeometry& g,
                                                                std::vector<std::vector<uint8_t>>& owner) {
    std::vector<std::vector<ink::NcSnapSlice>> out(g.num_gdp_blocks);
    owner.reserve(static_cast<size_t>(g.num_gdp_blocks) * 4u);
    for (int gp = 0; gp < g.num_gdp_blocks; ++gp) {
        for (int i = 0; i < 4; ++i) {
            const size_t bytes = g.snap_slice_bytes[static_cast<size_t>(gp) * 4u + i];
            std::vector<uint8_t> buf(bytes);
            for (size_t j = 0; j < bytes; ++j) {
                buf[j] = static_cast<uint8_t>((gp * 59u + i * 29u + j * 11u) % 247u + 3u);
            }
            owner.push_back(std::move(buf));
            out[gp].push_back({owner.back().data(), bytes});
        }
    }
    return out;
}

static std::vector<std::vector<ink::NcSnapDst>> make_snap_dst(const ink::NemoChonkSsdGeometry& g,
                                                              std::vector<std::vector<uint8_t>>& owner) {
    std::vector<std::vector<ink::NcSnapDst>> out(g.num_gdp_blocks);
    for (int gp = 0; gp < g.num_gdp_blocks; ++gp) {
        for (int i = 0; i < 4; ++i) {
            const size_t bytes = g.snap_slice_bytes[static_cast<size_t>(gp) * 4u + i];
            owner.emplace_back(bytes, 0);
            out[gp].push_back({owner.back().data(), bytes});
        }
    }
    return out;
}

}  // namespace t

// (a) Round-trip through the generic packers: 3 non-monotonic phys blocks, position-dependent
// patterns, byte-exact restore, untouched pool blocks stay zero, keys stay empty after pack.
static int test_nemochonk_roundtrip_nonmonotonic_blocks() {
    const auto geom = t::make_geom();
    const int pool = 64;
    const int nb = 3;
    const std::vector<int32_t> phys = {7, 2, 41};
    const int snap_pos = nb * 64;

    auto src = t::make_src_planes(geom, pool);
    std::vector<std::vector<uint8_t>> snap_owner;
    auto snap_src = t::make_snap_src(geom, snap_owner);

    ink::SsdKvPayload payload{};
    CHECK(ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_src, phys, nb,
                                             snap_pos, payload));
    CHECK(payload.global_kv_raw.size() == static_cast<size_t>(nb) * geom.block_bytes());
    CHECK(payload.global_kv_raw.size() == static_cast<size_t>(nb) * 506880u);
    CHECK(payload.local_snap_raw.size() == t::snap_payload_expect(geom));
    CHECK(payload.tokens.empty());  // keys column left to the caller/store
    CHECK(payload.hdr.num_global_visits == 12u);
    CHECK(payload.hdr.num_local_visits == 0u);
    CHECK(payload.hdr.flags == (ink::kSsdKvFlagNemoIdxRow132 | ink::kSsdKvFlagNemoKvRow528));

    // Simulate the store populating the cache-key column, then unpack at the SAME phys indices.
    payload.tokens.assign(static_cast<size_t>(snap_pos), 4242);

    auto dst = t::make_dst_planes(geom, pool);
    std::vector<std::vector<uint8_t>> dst_snap_owner;
    auto snap_dst = t::make_snap_dst(geom, dst_snap_owner);

    int out_snap_pos = -1;
    CHECK(ink::nemochonk_unpack_prefix_payload(geom, payload, dst.idx_dst_ptrs, dst.kv_dst_ptrs,
                                               snap_dst, phys, &out_snap_pos));
    CHECK(out_snap_pos == snap_pos);

    const size_t idx_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.idx_row_bytes;
    const size_t kv_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.kv_row_bytes;
    for (int l = 0; l < geom.num_dsa_indexers; ++l) {
        for (int b : phys) {
            CHECK(std::memcmp(dst.idx[l].data() + b * idx_blk, src.idx[l].data() + b * idx_blk, idx_blk) == 0);
            CHECK(std::memcmp(dst.kv[l].data() + b * kv_blk, src.kv[l].data() + b * kv_blk, kv_blk) == 0);
        }
        // Every untouched block of every plane must remain exactly zero.
        for (int b = 0; b < pool; ++b) {
            if (b == phys[0] || b == phys[1] || b == phys[2]) continue;
            for (size_t i = 0; i < idx_blk; ++i) CHECK(dst.idx[l][b * idx_blk + i] == 0);
            for (size_t i = 0; i < kv_blk; ++i) CHECK(dst.kv[l][b * kv_blk + i] == 0);
        }
    }
    for (size_t s = 0; s < snap_owner.size(); ++s) CHECK(dst_snap_owner[s] == snap_owner[s]);

    int nb_out = 0, sp_out = 0;
    CHECK(ink::validate_nemochonk_ssd_payload(payload, geom, /*max_seq_len=*/4096, &nb_out, &sp_out));
    CHECK(nb_out == nb && sp_out == snap_pos);

    ++g_pass;
    std::printf("[PASS] test_nemochonk_roundtrip_nonmonotonic_blocks (3 blocks @ {7,2,41}, %zu B global)\n",
                payload.global_kv_raw.size());
    return 0;
}

// (b) 40 GDP blocks x 4 slices of distinct sizes (17/19/23/29), int32 snap_pos prefix round-trip;
// a corrupted snap_pos prefix must fail both validate and unpack.
static int test_nemochonk_snapshot_slices_roundtrip() {
    ink::NemoChonkSsdGeometry geom;
    geom.num_gdp_blocks = 40;
    geom.snap_slice_bytes.resize(160);
    for (int i = 0; i < 40; ++i) {
        geom.snap_slice_bytes[i * 4 + 0] = 17;
        geom.snap_slice_bytes[i * 4 + 1] = 19;
        geom.snap_slice_bytes[i * 4 + 2] = 23;
        geom.snap_slice_bytes[i * 4 + 3] = 29;
    }
    const int pool = 4;
    const int nb = 1;
    const std::vector<int32_t> phys = {2};
    const int snap_pos = nb * 64;

    auto src = t::make_src_planes(geom, pool);
    std::vector<std::vector<uint8_t>> snap_owner;
    auto snap_src = t::make_snap_src(geom, snap_owner);

    ink::SsdKvPayload payload{};
    CHECK(ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_src, phys, nb,
                                             snap_pos, payload));
    CHECK(payload.local_snap_raw.size() == 4u + 40u * (17u + 19u + 23u + 29u));  // 3524
    int32_t packed_pos = 0;
    std::memcpy(&packed_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    CHECK(packed_pos == snap_pos);

    payload.tokens.assign(static_cast<size_t>(snap_pos), 7);

    auto dst = t::make_dst_planes(geom, pool);
    std::vector<std::vector<uint8_t>> dst_snap_owner;
    auto snap_dst = t::make_snap_dst(geom, dst_snap_owner);
    int out_snap_pos = -1;
    CHECK(ink::nemochonk_unpack_prefix_payload(geom, payload, dst.idx_dst_ptrs, dst.kv_dst_ptrs,
                                               snap_dst, phys, &out_snap_pos));
    CHECK(out_snap_pos == snap_pos);
    for (size_t s = 0; s < snap_owner.size(); ++s) CHECK(dst_snap_owner[s] == snap_owner[s]);

    // snap_pos prefix mismatch => validate false and unpack false.
    ink::SsdKvPayload bad = payload;
    const int32_t wrong = snap_pos + 1;
    std::memcpy(bad.local_snap_raw.data(), &wrong, sizeof(int32_t));
    int nb_out = 0, sp_out = 0;
    CHECK(!ink::validate_nemochonk_ssd_payload(bad, geom, 4096, &nb_out, &sp_out));
    CHECK(!ink::nemochonk_unpack_prefix_payload(geom, bad, dst.idx_dst_ptrs, dst.kv_dst_ptrs,
                                                snap_dst, phys, &out_snap_pos));

    ++g_pass;
    std::printf("[PASS] test_nemochonk_snapshot_slices_roundtrip (40 GDP x {17,19,23,29} = %zu B snap)\n",
                payload.local_snap_raw.size());
    return 0;
}

// V2 (MTP): global payload appends one MTP indexer + one MTP KV plane per
// block; local payload appends uint8 mtp_valid + mtp_hidden_bytes. The flag
// must match the geometry: V2 entries validate only against has_mtp geometry
// and V1 entries only against non-MTP geometry.
static int test_nemochonk_mtp_v2_validation() {
    ink::NemoChonkSsdGeometry geom;
    geom.num_gdp_blocks = 40;
    geom.snap_slice_bytes.resize(160);
    for (int i = 0; i < 40; ++i) {
        geom.snap_slice_bytes[i * 4 + 0] = 17;
        geom.snap_slice_bytes[i * 4 + 1] = 19;
        geom.snap_slice_bytes[i * 4 + 2] = 23;
        geom.snap_slice_bytes[i * 4 + 3] = 29;
    }
    const int pool = 4;
    const int nb = 2;
    const std::vector<int32_t> phys = {1, 3};
    const int snap_pos = nb * 64;

    auto src = t::make_src_planes(geom, pool);
    std::vector<std::vector<uint8_t>> snap_owner;
    auto snap_src = t::make_snap_src(geom, snap_owner);
    ink::SsdKvPayload v1{};
    CHECK(ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_src, phys, nb,
                                             snap_pos, v1));
    v1.tokens.assign(static_cast<size_t>(snap_pos), 7);
    int nb_out = 0, sp_out = 0;
    CHECK(ink::validate_nemochonk_ssd_payload(v1, geom, 4096, &nb_out, &sp_out));

    // Promote to V2: append MTP planes (idx then kv, per block) and hidden tail.
    ink::NemoChonkSsdGeometry geom_mtp = geom;
    geom_mtp.has_mtp = true;
    geom_mtp.mtp_hidden_bytes = 128;
    ink::SsdKvPayload v2 = v1;
    v2.hdr.flags |= ink::kSsdKvFlagNemoMtpV2;
    const size_t idx_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.idx_row_bytes;
    const size_t kv_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.kv_row_bytes;
    for (int b = 0; b < nb; ++b) {
        v2.global_kv_raw.insert(v2.global_kv_raw.end(), idx_blk, (uint8_t)(0xA0 + b));
        v2.global_kv_raw.insert(v2.global_kv_raw.end(), kv_blk, (uint8_t)(0xB0 + b));
    }
    v2.local_snap_raw.push_back((uint8_t)1);  // mtp_valid
    v2.local_snap_raw.insert(v2.local_snap_raw.end(), geom_mtp.mtp_hidden_bytes, (uint8_t)0x5A);
    CHECK(v2.global_kv_raw.size() == static_cast<size_t>(nb) * (geom.block_bytes() + geom_mtp.mtp_block_bytes()));
    CHECK(v2.local_snap_raw.size() == ink::nemochonk_local_snap_bytes(geom_mtp));
    CHECK(ink::validate_nemochonk_ssd_payload(v2, geom_mtp, 4096, &nb_out, &sp_out));
    CHECK(nb_out == nb);
    CHECK(sp_out == snap_pos);

    // Cross-geometry: V2 payload must fail against V1 geometry, V1 against MTP.
    CHECK(!ink::validate_nemochonk_ssd_payload(v2, geom, 4096, &nb_out, &sp_out));
    CHECK(!ink::validate_nemochonk_ssd_payload(v1, geom_mtp, 4096, &nb_out, &sp_out));

    // Wrong hidden-tail size must fail.
    ink::SsdKvPayload bad = v2;
    bad.local_snap_raw.pop_back();
    CHECK(!ink::validate_nemochonk_ssd_payload(bad, geom_mtp, 4096, &nb_out, &sp_out));

    ++g_pass;
    std::printf("[PASS] test_nemochonk_mtp_v2_validation (V2 flag/geometry matching, MTP planes + hidden tail)\n");
    return 0;
}

// (c) Rejections: negative phys block, layer-count mismatch, truncated global KV, num_blocks==0,
// snap_pos/max_seq_len overflow, flags/geometry-field mismatch, slice size mismatch.
static int test_nemochonk_rejections() {
    const auto geom = t::make_geom();
    const int pool = 8;
    const int nb = 3;
    const std::vector<int32_t> phys = {5, 1, 6};
    const int snap_pos = nb * 64;

    auto src = t::make_src_planes(geom, pool);
    std::vector<std::vector<uint8_t>> snap_owner;
    auto snap_src = t::make_snap_src(geom, snap_owner);
    auto dst = t::make_dst_planes(geom, pool);
    std::vector<std::vector<uint8_t>> dst_snap_owner;
    auto snap_dst = t::make_snap_dst(geom, dst_snap_owner);

    ink::SsdKvPayload payload{};
    CHECK(ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_src, phys, nb,
                                             snap_pos, payload));
    payload.tokens.assign(static_cast<size_t>(snap_pos), 1);

    // negative phys: pack and unpack must fail
    const std::vector<int32_t> phys_neg = {5, -1, 6};
    ink::SsdKvPayload tmp{};
    CHECK(!ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_src, phys_neg, nb,
                                              snap_pos, tmp));
    int sp = 0;
    CHECK(!ink::nemochonk_unpack_prefix_payload(geom, payload, dst.idx_dst_ptrs, dst.kv_dst_ptrs,
                                                snap_dst, phys_neg, &sp));

    // planes count mismatch: 11 idx planes instead of 12
    std::vector<const uint8_t*> idx11(src.idx_ptrs.begin(), src.idx_ptrs.begin() + 11);
    CHECK(!ink::nemochonk_pack_prefix_payload(geom, idx11, src.kv_ptrs, snap_src, phys, nb, snap_pos, tmp));
    std::vector<uint8_t*> dst11(dst.idx_dst_ptrs.begin(), dst.idx_dst_ptrs.begin() + 11);
    CHECK(!ink::nemochonk_unpack_prefix_payload(geom, payload, dst11, dst.kv_dst_ptrs, snap_dst, phys, &sp));

    // header layer-count mismatch (11 layers) => unpack and validate false; valid header still unpacks
    CHECK(ink::nemochonk_unpack_prefix_payload(geom, payload, dst.idx_dst_ptrs, dst.kv_dst_ptrs,
                                               snap_dst, phys, &sp));
    ink::SsdKvPayload bad2 = payload;
    bad2.hdr.num_global_visits = 11;
    int nb_out = 0, sp_out = 0;
    CHECK(!ink::nemochonk_unpack_prefix_payload(geom, bad2, dst.idx_dst_ptrs, dst.kv_dst_ptrs, snap_dst, phys, &sp));
    CHECK(!ink::validate_nemochonk_ssd_payload(bad2, geom, 4096, &nb_out, &sp_out));

    // truncated global_kv_raw
    ink::SsdKvPayload trunc = payload;
    trunc.global_kv_raw.resize(trunc.global_kv_raw.size() - 1);
    CHECK(!ink::validate_nemochonk_ssd_payload(trunc, geom, 4096, &nb_out, &sp_out));
    CHECK(!ink::nemochonk_unpack_prefix_payload(geom, trunc, dst.idx_dst_ptrs, dst.kv_dst_ptrs, snap_dst, phys, &sp));

    // num_blocks == 0
    CHECK(!ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_src, phys, 0, 0, tmp));
    ink::SsdKvPayload zero_nb = payload;
    zero_nb.hdr.num_blocks = 0;
    CHECK(!ink::validate_nemochonk_ssd_payload(zero_nb, geom, 4096, &nb_out, &sp_out));
    CHECK(!ink::nemochonk_unpack_prefix_payload(geom, zero_nb, dst.idx_dst_ptrs, dst.kv_dst_ptrs, snap_dst, phys, &sp));

    // max_seq_len overflow: snap_pos 192 > max_seq_len 128
    CHECK(!ink::validate_nemochonk_ssd_payload(payload, geom, 128, &nb_out, &sp_out));
    CHECK(ink::validate_nemochonk_ssd_payload(payload, geom, 192, &nb_out, &sp_out));  // boundary ok

    // snap_pos argument mismatch at pack time (must equal num_blocks * 64)
    CHECK(!ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_src, phys, nb, 128, tmp));

    // flags mismatch
    ink::SsdKvPayload bad_flags = payload;
    bad_flags.hdr.flags = ink::kSsdKvFlagErgoCudaFp8;
    CHECK(!ink::validate_nemochonk_ssd_payload(bad_flags, geom, 4096, &nb_out, &sp_out));

    // snapshot slice count/size mismatch vs geometry
    auto snap_bad3 = snap_src;
    snap_bad3[0].pop_back();  // 3 slices for GDP block 0 instead of 4
    CHECK(!ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_bad3, phys, nb, snap_pos, tmp));
    auto snap_badsize = snap_src;
    snap_badsize[3][2].bytes = 999;
    CHECK(!ink::nemochonk_pack_prefix_payload(geom, src.idx_ptrs, src.kv_ptrs, snap_badsize, phys, nb, snap_pos, tmp));

    ++g_pass;
    std::printf("[PASS] test_nemochonk_rejections\n");
    return 0;
}

// (d) Geometry identities: block_bytes() == 506880 with defaults;
// nemochonk_snapshot_payload_bytes == 4 + sum(slices); inconsistent geometry => 0.
static int test_nemochonk_geometry_identities() {
    ink::NemoChonkSsdGeometry g;  // defaults
    CHECK(g.block_bytes() == 506880u);
    CHECK(g.block_bytes() == static_cast<size_t>(64) *
          (static_cast<size_t>(12) * 132u + static_cast<size_t>(12) * 528u));
    CHECK(static_cast<size_t>(12) * (64u * 132u) + static_cast<size_t>(12) * (64u * 528u) == 506880u);

    ink::NemoChonkSsdGeometry g2 = g;
    g2.num_gdp_blocks = 40;
    size_t sum = 0;
    g2.snap_slice_bytes.resize(160);
    for (int i = 0; i < 40; ++i) {
        const size_t s[4] = {17, 19, 23, 29};
        for (int j = 0; j < 4; ++j) { g2.snap_slice_bytes[i * 4 + j] = s[j]; sum += s[j]; }
    }
    CHECK(ink::nemochonk_snapshot_payload_bytes(g2) == 4u + sum);
    CHECK(ink::nemochonk_snapshot_payload_bytes(g2) == 3524u);

    // inconsistent geometry => 0
    ink::NemoChonkSsdGeometry g3 = g2;
    g3.snap_slice_bytes.pop_back();
    CHECK(ink::nemochonk_snapshot_payload_bytes(g3) == 0u);
    ink::NemoChonkSsdGeometry g4 = g2;
    g4.snap_slice_bytes.clear();
    CHECK(ink::nemochonk_snapshot_payload_bytes(g4) == 0u);

    ++g_pass;
    std::printf("[PASS] test_nemochonk_geometry_identities (block=506880 B, snap=3524 B)\n");
    return 0;
}

// (e) Policy: Tier-3 auto-trigger, snapshot clamping + env override, zero-snapshot rejection,
// TP agreement (min across ranks, peer SSD-off disables).
static int test_nemochonk_policy() {
    ink::NemoChonkHiCacheRequest req{};
    req.ssd_dir = "/ssd/nc";
    req.requested_ram_gb = 0.0;
    req.planned_kv_blocks = 5000;
    req.planned_snapshots = 6;
    req.snapshots_env = -1;

    auto p = ink::resolve_nemochonk_hicache_plan(req);
    CHECK(p.mode == ink::NemoChonkHiCacheMode::Tier3SsdOnly);
    CHECK(p.ssd_enabled);
    CHECK(p.reason == "tier3_ssd_only_zero_vram");
    CHECK(p.num_snapshots == 6);
    CHECK(p.num_kv_blocks == 5000);      // Tier-3 keeps the VRAM pool (divergence from Ergo)
    CHECK(p.ssd_max_blocks == 5000);     // min(planned, 16384)
    CHECK(p.ssd_dir_ns == "/ssd/nc");    // tp_size == 1: no-op namespacing

    // auto snapshot clamp 4..16 + ssd_max_blocks clamp at 16384
    ink::NemoChonkHiCacheRequest req2 = req;
    req2.planned_snapshots = 0;
    req2.planned_kv_blocks = 40000;
    auto p2 = ink::resolve_nemochonk_hicache_plan(req2);
    CHECK(p2.mode == ink::NemoChonkHiCacheMode::Tier3SsdOnly && p2.ssd_enabled);
    CHECK(p2.num_snapshots == 4);
    CHECK(p2.ssd_max_blocks == 16384);
    req2.planned_snapshots = 100;
    CHECK(ink::resolve_nemochonk_hicache_plan(req2).num_snapshots == 16);

    // WARPGRID_NC_SNAPSHOTS override clamps to 1..64
    ink::NemoChonkHiCacheRequest req3 = req;
    req3.snapshots_env = 7;
    CHECK(ink::resolve_nemochonk_hicache_plan(req3).num_snapshots == 7);
    req3.snapshots_env = 200;
    CHECK(ink::resolve_nemochonk_hicache_plan(req3).num_snapshots == 64);
    req3.snapshots_env = 1;
    CHECK(ink::resolve_nemochonk_hicache_plan(req3).num_snapshots == 1);

    // ssd_dir set + planned_snapshots 0 + env 0 => Disabled with reason
    ink::NemoChonkHiCacheRequest req4 = req;
    req4.planned_snapshots = 0;
    req4.snapshots_env = 0;
    auto p4 = ink::resolve_nemochonk_hicache_plan(req4);
    CHECK(p4.mode == ink::NemoChonkHiCacheMode::Disabled);
    CHECK(!p4.ssd_enabled);
    CHECK(p4.num_snapshots == 0);
    CHECK(!p4.reason.empty());

    // no ssd dir => Disabled (Tier-3 needs a dir), but num_kv_blocks still passes through
    ink::NemoChonkHiCacheRequest req5 = req;
    req5.ssd_dir.clear();
    auto p5 = ink::resolve_nemochonk_hicache_plan(req5);
    CHECK(p5.mode == ink::NemoChonkHiCacheMode::Disabled && !p5.ssd_enabled);
    CHECK(p5.num_kv_blocks == 5000);

    // TP agreement: min blocks/snapshots across ranks
    auto plan = ink::resolve_nemochonk_hicache_plan(req);
    ink::nemochonk_apply_tp_hicache_agreement(plan, 600, 6, true);
    CHECK(plan.mode == ink::NemoChonkHiCacheMode::Tier3SsdOnly);
    CHECK(plan.ssd_enabled);
    CHECK(plan.num_kv_blocks == 600);
    CHECK(plan.num_snapshots == 6);

    // peer SSD disabled => whole plan disabled
    auto plan2 = ink::resolve_nemochonk_hicache_plan(req);
    ink::nemochonk_apply_tp_hicache_agreement(plan2, 5000, 6, false);
    CHECK(plan2.mode == ink::NemoChonkHiCacheMode::Disabled);
    CHECK(!plan2.ssd_enabled);
    CHECK(plan2.num_snapshots == 0);

    // peer snapshots 0 (or peer blocks 0) => disabled
    auto plan3 = ink::resolve_nemochonk_hicache_plan(req);
    ink::nemochonk_apply_tp_hicache_agreement(plan3, 5000, 0, true);
    CHECK(plan3.mode == ink::NemoChonkHiCacheMode::Disabled && !plan3.ssd_enabled);
    auto plan4 = ink::resolve_nemochonk_hicache_plan(req);
    ink::nemochonk_apply_tp_hicache_agreement(plan4, 0, 6, true);
    CHECK(plan4.mode == ink::NemoChonkHiCacheMode::Disabled && !plan4.ssd_enabled);

    // higher peer does not raise own values
    auto plan5 = ink::resolve_nemochonk_hicache_plan(req);
    ink::nemochonk_apply_tp_hicache_agreement(plan5, 9000, 16, true);
    CHECK(plan5.num_kv_blocks == 5000 && plan5.num_snapshots == 6);

    ++g_pass;
    std::printf("[PASS] test_nemochonk_policy\n");
    return 0;
}

// (f) Dir namespacing: single dir, CSV two stripes, trailing slash, tp_size==1 no-op — exact strings.
static int test_nemochonk_dir_namespacing() {
    auto v = ink::nemochonk_namespace_ssd_cache_dir("/mnt/nvme0", 0, 2);
    CHECK(v.size() == 1 && v[0] == "/mnt/nvme0/tp_r0_of_2");

    v = ink::nemochonk_namespace_ssd_cache_dir("/mnt/nvme0/,/mnt/nvme1/", 1, 2);
    CHECK(v.size() == 2 && v[0] == "/mnt/nvme0/tp_r1_of_2" && v[1] == "/mnt/nvme1/tp_r1_of_2");

    v = ink::nemochonk_namespace_ssd_cache_dir(" /a , /b ", 3, 4);
    CHECK(v.size() == 2 && v[0] == "/a/tp_r3_of_4" && v[1] == "/b/tp_r3_of_4");

    // trailing comma drops the empty stripe
    v = ink::nemochonk_namespace_ssd_cache_dir("/a,/b,", 0, 2);
    CHECK(v.size() == 2 && v[0] == "/a/tp_r0_of_2" && v[1] == "/b/tp_r0_of_2");

    // tp_size == 1: stripes returned unchanged (no suffix, no slash stripping)
    v = ink::nemochonk_namespace_ssd_cache_dir("/mnt/a/,/mnt/b", 0, 1);
    CHECK(v.size() == 2 && v[0] == "/mnt/a/" && v[1] == "/mnt/b");
    v = ink::nemochonk_namespace_ssd_cache_dir("/mnt/a", 0, 1);
    CHECK(v.size() == 1 && v[0] == "/mnt/a");

    // empty input => no stripes
    CHECK(ink::nemochonk_namespace_ssd_cache_dir("", 0, 2).empty());

    // plan ssd_dir_ns joins the namespaced stripes with commas
    ink::NemoChonkHiCacheRequest req{};
    req.ssd_dir = "/a,/b/";
    req.tp_size = 2;
    req.tp_rank = 1;
    req.requested_ram_gb = 0.0;
    req.planned_kv_blocks = 128;
    auto plan = ink::resolve_nemochonk_hicache_plan(req);
    CHECK(plan.ssd_dir_ns == "/a/tp_r1_of_2,/b/tp_r1_of_2");
    CHECK(plan.mode == ink::NemoChonkHiCacheMode::Tier3SsdOnly);

    ++g_pass;
    std::printf("[PASS] test_nemochonk_dir_namespacing\n");
    return 0;
}

// ---------------------------------------------------------------------------
// SPEC-24 delta (incremental) checkpoint tests: WGKV0002 chain entries over the real
// SsdPrefixCacheStore (single-dir), root+deltas assembly, per-hop scatter into different
// physical blocks, eviction/GC semantics, foreign-store rejection.
// ---------------------------------------------------------------------------

static std::vector<int64_t> make_tokens(int blocks, unsigned seed) {
    std::vector<int64_t> t((size_t)blocks * ink::kKvBlockSize);
    for (size_t i = 0; i < t.size(); ++i) {
        t[i] = (int64_t)((i + 1u) * 2654435761u + seed * 97u + (i >> 8) * 31u);
    }
    return t;
}

// Minimal payload for store-mechanics tests (no nemochonk geometry validation).
static ink::SsdKvPayload raw_payload(int blocks, size_t global_bytes, size_t snap_bytes, uint8_t fill) {
    ink::SsdKvPayload p;
    p.hdr.num_blocks = (uint32_t)blocks;
    p.hdr.num_global_visits = 1u;
    p.hdr.num_local_visits = 0u;
    p.hdr.flags = 1u;
    p.global_kv_raw.assign(global_bytes, fill);
    p.local_snap_raw.assign(snap_bytes, (uint8_t)(fill ^ 0x5A));
    return p;
}

static std::string tmp_dir(const char* name) {
    std::string p = std::string("/tmp/wgspec24_") + name + "_" + std::to_string((long)::getpid());
    std::filesystem::remove_all(p);
    std::filesystem::create_directories(p);
    return p;
}

// GDP snapshot slice buffers (one per entry, contents seeded by the entry's FULL length).
// Move-stable: the slice pointers reference heap buffers that survive std::move.
struct SnapSrc {
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<std::vector<ink::NcSnapSlice>> slices;
};
static SnapSrc make_snap_src(const ink::NemoChonkSsdGeometry& g, int seed) {
    SnapSrc s;
    s.bufs.resize(g.snap_slice_bytes.size());
    for (size_t i = 0; i < g.snap_slice_bytes.size(); ++i) {
        s.bufs[i].resize(g.snap_slice_bytes[i]);
        for (size_t b = 0; b < s.bufs[i].size(); ++b) {
            s.bufs[i][b] = (uint8_t)((b * 37u + i * 91u + (unsigned)seed * 7u + 11u) % 251u + 1u);
        }
    }
    s.slices.resize((size_t)g.num_gdp_blocks);
    for (int gdp = 0; gdp < g.num_gdp_blocks; ++gdp) {
        for (int i = 0; i < 4; ++i) {
            const size_t idx = (size_t)gdp * 4u + (size_t)i;
            s.slices[(size_t)gdp].push_back(ink::NcSnapSlice{s.bufs[idx].data(), s.bufs[idx].size()});
        }
    }
    return s;
}
struct SnapDstSet {
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<std::vector<ink::NcSnapDst>> slices;
};
static SnapDstSet make_snap_dsts(const ink::NemoChonkSsdGeometry& g) {
    SnapDstSet s;
    s.bufs.resize(g.snap_slice_bytes.size());
    for (size_t i = 0; i < g.snap_slice_bytes.size(); ++i) s.bufs[i].assign(g.snap_slice_bytes[i], 0);
    s.slices.resize((size_t)g.num_gdp_blocks);
    for (int gdp = 0; gdp < g.num_gdp_blocks; ++gdp) {
        for (int i = 0; i < 4; ++i) {
            const size_t idx = (size_t)gdp * 4u + (size_t)i;
            s.slices[(size_t)gdp].push_back(ink::NcSnapDst{s.bufs[idx].data(), s.bufs[idx].size()});
        }
    }
    return s;
}
static bool snap_dst_matches_seed(const ink::NemoChonkSsdGeometry& g, const SnapDstSet& d, int seed) {
    const SnapSrc ref = make_snap_src(g, seed);
    for (size_t i = 0; i < g.snap_slice_bytes.size(); ++i) {
        if (d.bufs[i].size() != ref.bufs[i].size()) return false;
        if (std::memcmp(d.bufs[i].data(), ref.bufs[i].data(), ref.bufs[i].size()) != 0) return false;
    }
    return true;
}

// Root + N deltas assembled in order == one full export, with the import scatter landing in
// DIFFERENT physical block ids than the export used, and chain depth bookkeeping correct.
static int test_delta_chain_assembly() {
    const ink::NemoChonkSsdGeometry g = t::make_geom(8);
    t::PlaneSet src = t::make_src_planes(g, 8);

    const std::vector<int64_t> toks8 = make_tokens(8, 7);
    const uint64_t h2 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks8, 2);
    const uint64_t h5 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks8, 5);
    const uint64_t h8 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks8, 8);

    const std::string dir = tmp_dir("chain");
    ink::SsdPrefixCacheStore st;
    st.init(dir, 0xC0FFEEu, 0.0);

    // Export phys ids for blocks [0,8) deliberately NOT identity.
    const std::vector<int32_t> X = {6, 4, 7, 1, 3, 0, 5, 2};

    // ROOT entry: full pack of blocks [0,2).
    {
        const SnapSrc ss = make_snap_src(g, 2);
        ink::SsdKvPayload p;
        CHECK(ink::nemochonk_pack_prefix_payload(g, src.idx_ptrs, src.kv_ptrs, ss.slices,
                                                 std::vector<int32_t>(X.begin(), X.begin() + 2),
                                                 2, 2 * ink::kKvBlockSize, p));
        p.tokens.assign(toks8.begin(), toks8.begin() + (size_t)2 * ink::kKvBlockSize);
        CHECK(st.save(std::move(p)));
    }
    // DELTA entry: blocks [2,5), base 2.
    {
        const SnapSrc ss = make_snap_src(g, 5);
        ink::SsdKvPayload p;
        CHECK(ink::nemochonk_pack_delta_payload(g, src.idx_ptrs, src.kv_ptrs, nullptr, nullptr, ss.slices,
                                                std::vector<int32_t>(X.begin() + 2, X.begin() + 5),
                                                5, 2, toks8, p));
        CHECK(st.save(std::move(p), h5, 2u, h2));
    }
    // DELTA entry: blocks [5,8), base 5.
    {
        const SnapSrc ss = make_snap_src(g, 8);
        ink::SsdKvPayload p;
        CHECK(ink::nemochonk_pack_delta_payload(g, src.idx_ptrs, src.kv_ptrs, nullptr, nullptr, ss.slices,
                                                std::vector<int32_t>(X.begin() + 5, X.begin() + 8),
                                                8, 5, toks8, p));
        CHECK(st.save(std::move(p), h8, 5u, h5));
    }

    // Chain registry + peeks.
    ink::SsdPrefixCacheStore::EntryPeek pk{};
    CHECK(st.peek_entry(h8, pk));
    CHECK(pk.delta && pk.base_blocks == 5u && pk.num_blocks == 8u && pk.depth == 3);
    CHECK(st.chain_depth(h5) == 2);
    CHECK(st.chain_depth(h2) == 1);
    CHECK(st.peek_entry(h8, pk, toks8));  // header + token-column peek

    // Import: fresh store instance (forces disk reads + init scan of the chain), scatter into the
    // IDENTITY physical ids D (different from X at every position).
    ink::SsdPrefixCacheStore st2;
    st2.init(dir, 0xC0FFEEu, 0.0);
    CHECK(st2.chain_entry_count() == 3);
    std::vector<int32_t> D(8);
    for (int b = 0; b < 8; ++b) { D[b] = b; CHECK(D[b] != X[b]); }
    t::PlaneSet dst = t::make_dst_planes(g, 8);
    SnapDstSet dst_snaps = make_snap_dsts(g);

    // Chain walk (mirrors import_prefix_chain_local): verify each hop before any body read.
    std::vector<std::pair<uint32_t, uint32_t>> hops;  // (blocks, base)
    uint64_t cur = h8;
    uint32_t cur_blocks = 8;
    for (int guard = 0; guard < 16; ++guard) {
        ink::SsdPrefixCacheStore::EntryPeek p2{};
        CHECK(st2.peek_entry(cur, p2, toks8));
        CHECK(p2.depth >= 1);
        hops.push_back({p2.num_blocks, p2.base_blocks});
        if (p2.base_blocks == 0) break;
        cur = p2.base_prefix_hash;
        cur_blocks = p2.base_blocks;
    }
    CHECK(hops.size() == 3);
    CHECK(cur_blocks == 2);  // walk terminated at the root

    // Per-hop body load + scatter (longest hop first; snapshot only from it).
    bool snap_seen = false;
    for (size_t i = 0; i < hops.size(); ++i) {
        ink::SsdKvPayload pl;
        CHECK(st2.load_exact_prefix(toks8, (int)hops[i].first, pl));
        const bool is_delta = hops[i].second != 0u;
        CHECK(pl.is_delta == is_delta);
        if (is_delta) {
            CHECK((int)pl.delta.delta_base_blocks == (int)hops[i].second);
            int32_t spos = 0;
            CHECK(ink::nemochonk_unpack_delta_payload(g, pl, dst.idx_dst_ptrs, dst.kv_dst_ptrs,
                                                      nullptr, nullptr, dst_snaps.slices,
                                                      std::vector<int32_t>(D.begin() + hops[i].second,
                                                                           D.begin() + hops[i].first),
                                                      !snap_seen, &spos));
            CHECK(spos == (int32_t)hops[i].first * ink::kKvBlockSize);
        } else {
            // Root hop's snapshot is redundant in a chain (the longest hop already carried it):
            // model.cu passes want_snapshot=false to import_ssd_payload_local; the host full
            // unpacker has no such flag, so unpack its snapshot column into a scratch set.
            SnapDstSet scratch = make_snap_dsts(g);
            CHECK(ink::nemochonk_unpack_prefix_payload(g, pl, dst.idx_dst_ptrs, dst.kv_dst_ptrs,
                                                       scratch.slices,
                                                       std::vector<int32_t>(D.begin(), D.begin() + hops[i].first),
                                                       nullptr));
        }
        snap_seen = true;
    }

    // Assembled planes == the single full export source (per plane, per logical block).
    const size_t idx_blk = 64u * 132u;
    const size_t kv_blk = 64u * 528u;
    for (size_t l = 0; l < src.idx.size(); ++l) {
        for (int b = 0; b < 8; ++b) {
            for (size_t i = 0; i < idx_blk; ++i) {
                CHECK(src.idx[l][X[b] * idx_blk + i] == dst.idx[l][D[b] * idx_blk + i]);
            }
            for (size_t i = 0; i < kv_blk; ++i) {
                CHECK(src.kv[l][X[b] * kv_blk + i] == dst.kv[l][D[b] * kv_blk + i]);
            }
        }
    }
    // Snapshot content matches the LONGEST hop (seed 8) — snapshot only from the last (longest) hop.
    CHECK(snap_dst_matches_seed(g, dst_snaps, 8));

    ++g_pass;
    std::printf("[PASS] test_delta_chain_assembly (root@2 + delta@5 + delta@8 -> planes in D ids)\n");
    return 0;
}

// Base evicted externally -> chain probe fails -> note_chain_broken unlinks the orphans and the
// next probe resumes at the previous intact boundary (the root).
static int test_delta_base_evicted_resume() {
    const std::vector<int64_t> toks = make_tokens(8, 11);
    const uint64_t h2 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 2);
    const uint64_t h4 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 4);
    const uint64_t h8 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 8);
    const std::string dir = tmp_dir("evict");
    ink::SsdPrefixCacheStore st;
    st.init(dir, 42u, 0.0);

    { auto p = raw_payload(2, 256, 64, 0xA1); p.tokens = std::vector<int64_t>(toks.begin(), toks.begin() + 2 * 64); CHECK(st.save(std::move(p))); }
    { auto p = raw_payload(4, 256, 64, 0xB2); p.tokens = std::vector<int64_t>(toks.begin() + 2 * 64, toks.begin() + 4 * 64); CHECK(st.save(std::move(p), h4, 2u, h2)); }
    { auto p = raw_payload(8, 256, 64, 0xC3); p.tokens = std::vector<int64_t>(toks.begin() + 4 * 64, toks.end()); CHECK(st.save(std::move(p), h8, 4u, h4)); }
    CHECK(st.chain_depth(h8) == 3);

    // Simulate an eviction (or crash) that removed the intermediate member hash(4) — the BASE of
    // delta@8. External delete: the model would first notice at the probe, then GC.
    std::filesystem::remove(std::filesystem::path(dir) /
                            ([=]{char b[32]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)h4); return std::string(b) + ".wgkv";})());
    CHECK(!st.has_prefix_entry(h4));

    // Probe walk from L=8: hop 8 peeks fine, hop 4 missing -> note_chain_broken(4) unlinks the
    // delta@8 (its only referrer chain is broken) and re-probing resumes at the root (2 blocks).
    ink::SsdPrefixCacheStore::EntryPeek pk{};
    CHECK(st.peek_entry(h8, pk, toks) && pk.base_blocks == 4u);
    CHECK(!st.has_prefix_entry(h4));
    st.note_chain_broken(h4);
    CHECK(!st.has_prefix_entry(h8));       // orphan unlinked
    CHECK(st.has_prefix_entry(h2));        // root below the hole survives
    CHECK(st.chain_entry_count() == 1);
    ink::SsdKvPayload out;
    CHECK(st.load_exact_prefix(toks, 2, out));  // resume at the previous boundary

    ++g_pass;
    std::printf("[PASS] test_delta_base_evicted_resume\n");
    return 0;
}

// Corrupt one delta body byte -> checksum/token verify fails cleanly (no partial payload, no crash).
static int test_delta_corrupt_clean_miss() {
    const std::vector<int64_t> toks = make_tokens(6, 13);
    const uint64_t h2 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 2);
    const uint64_t h6 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 6);
    const std::string dir = tmp_dir("corrupt");
    ink::SsdPrefixCacheStore st;
    st.init(dir, 7u, 0.0);
    { auto p = raw_payload(2, 256, 64, 0xA1); p.tokens = std::vector<int64_t>(toks.begin(), toks.begin() + 2 * 64); CHECK(st.save(std::move(p))); }
    { auto p = raw_payload(6, 512, 64, 0xB2); p.tokens = std::vector<int64_t>(toks.begin() + 2 * 64, toks.end()); CHECK(st.save(std::move(p), h6, 2u, h2)); }

    const std::filesystem::path pth = std::filesystem::path(dir) /
        ([=]{char b[32]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)h6); return std::string(b) + ".wgkv";})();
    FILE* f = std::fopen(pth.string().c_str(), "r+b");
    CHECK(f != nullptr);
    std::fseek(f, (long)(sizeof(ink::SsdKvEntryHeader) + sizeof(ink::SsdKvDeltaHeader) +
                         (size_t)4 * 64 * sizeof(int64_t) + 17), SEEK_SET);  // middle of global body
    const int c = std::fgetc(f);
    std::fputc(c ^ 0xFF, f);
    std::fclose(f);

    ink::SsdKvPayload out;
    CHECK(!st.load_exact_prefix(toks, 6, out));   // clean miss
    CHECK(out.is_delta == false);
    CHECK(st.load_exact_prefix(toks, 2, out));    // root still fine
    // A corrupt BODY entry fails the checksum but keeps its header valid; the model-side import
    // treats the failed body load as a chain failure and GCs the orphan (mirrors chain_local).
    st.note_chain_broken(h6);
    CHECK(!st.has_prefix_entry(h6));

    ++g_pass;
    std::printf("[PASS] test_delta_corrupt_clean_miss\n");
    return 0;
}

// Fingerprint change (model config change): the foreign store cannot use the delta (magic + fingerprint
// rejection), so the exporter's probe rejects the base and a fresh ROOT is written instead.
static int test_delta_fingerprint_change_root() {
    const std::vector<int64_t> toks = make_tokens(6, 17);
    const uint64_t h3 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 3);
    const uint64_t h6 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 6);
    const std::string dir = tmp_dir("fp");
    {
        ink::SsdPrefixCacheStore a;
        a.init(dir, 100u, 0.0);
        auto p = raw_payload(3, 256, 64, 0xA1); p.tokens = std::vector<int64_t>(toks.begin(), toks.begin() + 3 * 64); CHECK(a.save(std::move(p)));
        auto q = raw_payload(6, 256, 64, 0xB2); q.tokens = std::vector<int64_t>(toks.begin() + 3 * 64, toks.end()); CHECK(a.save(std::move(q), h6, 3u, h3));
    }
    ink::SsdPrefixCacheStore b;  // "non-nemochonk" store over the same dir: different fingerprint
    b.init(dir, 200u, 0.0);
    CHECK(b.has_prefix_entry(h6));   // stat level: the file exists
    ink::SsdKvPayload out;
    CHECK(!b.load_exact_prefix(toks, 6, out));       // WGKV0002 entry: fingerprint + magic refused
    ink::SsdPrefixCacheStore::EntryPeek pk{};
    CHECK(!b.peek_entry(h6, pk));                    // header peek refuses it too
    // Exporter decision: base unusable -> ROOT written fresh (overwrite of the stale delta file):
    auto r = raw_payload(6, 512, 64, 0xC3); r.tokens = toks;
    CHECK(b.save(std::move(r), h6, 0u, 0ull));
    CHECK(b.load_exact_prefix(toks, 6, out));
    CHECK(out.is_delta == false);

    ++g_pass;
    std::printf("[PASS] test_delta_fingerprint_change_root\n");
    return 0;
}

// Depth cap + payload-ratio policy: deep chains stop extending (exporter re-roots); tiny
// suffix-under-half rules enforced by nemochonk_delta_base_acceptable.
static int test_delta_depth_cap_policy() {
    const ink::NemoChonkSsdGeometry g = t::make_geom(40);  // realistic: block 506880 B >> snap 3524 B
    CHECK(ink::nemochonk_delta_base_acceptable(g, 64, 63, 1));   // shallow base: fine
    CHECK(!ink::nemochonk_delta_base_acceptable(g, 64, 63, 8));  // base already depth 8 -> re-root
    CHECK(!ink::nemochonk_delta_base_acceptable(g, 2, 1, 1));    // suffix not < half of full: re-root
    CHECK(!ink::nemochonk_delta_base_acceptable(g, 8, 4, 1));    // suffix == half: snapshot rides twice -> full wins
    CHECK(ink::nemochonk_delta_base_acceptable(g, 9, 5, 1));     // suffix < half: delta wins

    const std::vector<int64_t> toks = make_tokens(9, 23);
    const std::string dir = tmp_dir("depth");
    ink::SsdPrefixCacheStore st;
    st.init(dir, 5u, 0.0);
    // Build a chain of 8 members: root@1, deltas @2..@8 (store-level; policy applied by the exporter).
    for (int L = 1; L <= 8; ++L) {
        const uint64_t hL = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, L);
        if (L == 1) {
            auto p = raw_payload(1, 128, 32, (uint8_t)L);
            p.tokens = std::vector<int64_t>(toks.begin(), toks.begin() + 64);
            CHECK(st.save(std::move(p)));
        } else {
            const uint64_t hPrev = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, L - 1);
            auto p = raw_payload(L, 128, 32, (uint8_t)L);
            p.tokens = std::vector<int64_t>(toks.begin() + (L - 1) * 64, toks.begin() + L * 64);
            CHECK(st.save(std::move(p), hL, (uint32_t)(L - 1), hPrev));
        }
    }
    CHECK(st.chain_depth(ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 8)) == 8);
    // Export policy for L=9: the deepest candidate (8 blocks, depth 8) is rejected by the cap, so
    // the exporter writes a ROOT at 9 (depth cap re-roots instead of extending to 9 hops).
    ink::SsdPrefixCacheStore::EntryPeek pk{};
    const uint64_t h8 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 8);
    CHECK(st.peek_entry(h8, pk, toks));
    CHECK(pk.depth == 8);
    CHECK(!ink::nemochonk_delta_base_acceptable(g, 9, 8, pk.depth));
    auto root9 = raw_payload(9, 1152, 32, 0x91); root9.tokens = std::vector<int64_t>(toks.begin(), toks.begin() + 9 * 64);
    CHECK(st.save(std::move(root9), ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 9), 0u, 0ull));
    CHECK(st.chain_depth(ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 9)) == 1);

    ++g_pass;
    std::printf("[PASS] test_delta_depth_cap_policy\n");
    return 0;
}

// Quota eviction is chain-aware: a chain leaves the store whole (never delta-without-base), and the
// chain containing keep_hash is protected as a unit.
static int test_delta_quota_chain_wholeness() {
    const std::vector<int64_t> toks = make_tokens(9, 29);
    const std::string dir = tmp_dir("quota");
    ink::SsdPrefixCacheStore st;
    st.init(dir, 9u, 0.0002);  // ~209 KB quota

    // Chain A: root@3 + delta@6 (both ~80 KB payload).
    const uint64_t h3 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 3);
    const uint64_t h6 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 6);
    { auto p = raw_payload(3, 80u << 10, 64, 0xA1); p.tokens = std::vector<int64_t>(toks.begin(), toks.begin() + 3 * 64); CHECK(st.save(std::move(p))); }
    { auto p = raw_payload(6, 80u << 10, 64, 0xB2); p.tokens = std::vector<int64_t>(toks.begin() + 3 * 64, toks.begin() + 6 * 64); CHECK(st.save(std::move(p), h6, 3u, h3)); }
    // Independent singleton ~80 KB (saved later -> newer).
    const std::vector<int64_t> toks_other = make_tokens(4, 101);
    { auto p = raw_payload(4, 80u << 10, 64, 0xC3); p.tokens = toks_other; CHECK(st.save(std::move(p))); }
    // New chain B: root@5 + delta@9; its chain must survive (keep_hash protection), while the older
    // chain A is evicted ATOMICALLY (no delta-without-base state).
    const std::vector<int64_t> toks_c = make_tokens(9, 29);
    const uint64_t hc4 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks_c, 4);
    const uint64_t hc9 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks_c, 9);
    { auto p = raw_payload(4, 40u << 10, 64, 0xD4); p.tokens = std::vector<int64_t>(toks_c.begin(), toks_c.begin() + 4 * 64); CHECK(st.save(std::move(p))); }
    { auto p = raw_payload(9, 40u << 10, 64, 0xE5); p.tokens = std::vector<int64_t>(toks_c.begin() + 4 * 64, toks_c.end()); CHECK(st.save(std::move(p), hc9, 4u, hc4)); }

    // No remaining delta may reference a missing base (chain-hole check over the whole dir).
    ink::SsdPrefixCacheStore st2;
    st2.init(dir, 9u, 0.0002);
    std::error_code ec;
    int deltas = 0, roots = 0;
    for (const auto& de : std::filesystem::directory_iterator(dir, ec)) {
        if (de.path().extension() != ".wgkv") continue;
        const uint64_t h = std::strtoull(de.path().stem().string().c_str(), nullptr, 16);
        ink::SsdPrefixCacheStore::EntryPeek pk{};
        if (!st2.peek_entry(h, pk)) continue;
        if (pk.delta) { ++deltas; CHECK(st2.has_prefix_entry(pk.base_prefix_hash)); }
        else ++roots;
    }
    // Chain B (keep_hash chain of the newest save) must be fully present:
    CHECK(st2.has_prefix_entry(hc9));
    CHECK(st2.has_prefix_entry(hc4));
    CHECK(deltas >= 1);
    CHECK(roots >= 1);

    ++g_pass;
    std::printf("[PASS] test_delta_quota_chain_wholeness (%d deltas, %d roots after eviction)\n", deltas, roots);
    return 0;
}

static int test_nemochonk_delta_rejects() {
    // Store-level rejects: bad base parameters, suffix-token mismatch, suffix-only key derivation.
    const std::vector<int64_t> toks = make_tokens(4, 31);
    const std::string dir = tmp_dir("reject");
    ink::SsdPrefixCacheStore st;
    st.init(dir, 3u, 0.0);
    const uint64_t h4 = ink::SsdPrefixCacheStore::hash_prefix_tokens(toks, 4);
    {
        auto p = raw_payload(4, 128, 32, 0x11);
        p.tokens = std::vector<int64_t>(toks.begin() + 64, toks.end());
        CHECK(!st.save(std::move(p), h4, 0u, 0ull));     // base 0 requires FULL token column
    }
    {
        auto p = raw_payload(4, 128, 32, 0x11);
        p.tokens = std::vector<int64_t>(toks.begin() + 64, toks.end());
        CHECK(!st.save(std::move(p), h4, 4u, 1ull));     // base == num_blocks: empty suffix
    }
    {
        auto p = raw_payload(4, 128, 32, 0x11);
        p.tokens = std::vector<int64_t>(toks.begin() + 64, toks.end());
        CHECK(!st.save(std::move(p), h4, 1u, 0ull));     // missing base hash
    }
    // A full save() must never accept a pre-marked delta payload (key derivation guard).
    {
        auto p = raw_payload(4, 128, 32, 0x11);
        p.is_delta = true;
        p.tokens = toks;
        CHECK(!st.save(std::move(p)));
    }
    // has_prefix_entry reflects actual files (export dedup guard): false after external delete.
    CHECK(!st.has_prefix_entry(h4));
    {
        auto p = raw_payload(4, 128, 32, 0x11);
        p.tokens = toks;
        CHECK(st.save(std::move(p), h4, 0u, 0ull));
    }
    CHECK(st.has_prefix_entry(h4));
    {
        const std::filesystem::path pth = std::filesystem::path(dir) /
            ([=]{char b[32]; std::snprintf(b, sizeof b, "%016llx", (unsigned long long)h4); return std::string(b) + ".wgkv";})();
        std::filesystem::remove(pth);
    }
    CHECK(!st.has_prefix_entry(h4));

    ++g_pass;
    std::printf("[PASS] test_nemochonk_delta_rejects\n");
    return 0;
}

int main() {
    if (test_nemochonk_roundtrip_nonmonotonic_blocks() != 0) return 1;
    if (test_nemochonk_snapshot_slices_roundtrip() != 0) return 1;
    if (test_nemochonk_mtp_v2_validation() != 0) return 1;
    if (test_nemochonk_rejections() != 0) return 1;
    if (test_nemochonk_geometry_identities() != 0) return 1;
    if (test_nemochonk_policy() != 0) return 1;
    if (test_nemochonk_dir_namespacing() != 0) return 1;
    if (test_delta_chain_assembly() != 0) return 1;
    if (test_delta_base_evicted_resume() != 0) return 1;
    if (test_delta_corrupt_clean_miss() != 0) return 1;
    if (test_delta_fingerprint_change_root() != 0) return 1;
    if (test_delta_depth_cap_policy() != 0) return 1;
    if (test_delta_quota_chain_wholeness() != 0) return 1;
    if (test_nemochonk_delta_rejects() != 0) return 1;
    std::printf("SPEC-24 NemoChonk HiCache host tests: %d passed, 0 failed\n", g_pass);
    return 0;
}
