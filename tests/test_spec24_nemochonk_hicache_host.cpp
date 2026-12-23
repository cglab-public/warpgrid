// SPEC-24 Host/ASan/UBSan Unit Tests: NemoChonk Tier-3 NVMe SSD HiCache (policy, geometry,
// generic-pack pack/unpack roundtrip, validation, TP agreement, SSD dir namespacing).
#include "models/nemochonk/hicache.hpp"

#include <cstdio>
#include <cstring>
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

int main() {
    if (test_nemochonk_roundtrip_nonmonotonic_blocks() != 0) return 1;
    if (test_nemochonk_snapshot_slices_roundtrip() != 0) return 1;
    if (test_nemochonk_mtp_v2_validation() != 0) return 1;
    if (test_nemochonk_rejections() != 0) return 1;
    if (test_nemochonk_geometry_identities() != 0) return 1;
    if (test_nemochonk_policy() != 0) return 1;
    if (test_nemochonk_dir_namespacing() != 0) return 1;
    std::printf("SPEC-24 NemoChonk HiCache host tests: %d passed, 0 failed\n", g_pass);
    return 0;
}
