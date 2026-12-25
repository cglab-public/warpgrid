#pragma once
// NemoChonk CUDA model — Tier-3 NVMe SSD HiCache host-side glue (park/resume of RadixPrefixCache KV).
//
// Host-only header: no CUDA headers, compiles with `g++ -std=c++20` alone (pure <cstdint>/<vector> +
// the shared hicache_policy.hpp generic packers). Structure mirrors src/models/ergo/hicache.hpp
// (policy structs, TP agreement, SSD dir namespacing, payload pack/unpack), but the byte movers are
// the GENERIC hicache_pack_kv_blocks_and_snapshot / hicache_unpack_kv_blocks_and_snapshot from
// hicache_policy.hpp — NOT Ergo's bespoke ring-window packers.
//
// NemoChonk KV layout per 64-token radix block (defaults from NemoChonkSsdGeometry):
//   - 12 DSA indexer layers  -> one plane per layer, plane block_bytes = kv_block_tokens * idx_row_bytes
//   - 12 DSA KV layers       -> one plane per layer, plane block_bytes = kv_block_tokens * kv_row_bytes
//   => 24 planes grouped as 12 layers x 2 planes (idx, kv interleaved per layer), satisfying the
//      generic packer's `planes.size() % num_global_visits == 0` rule with num_global_visits = 12,
//      num_local_visits = 0. block_bytes() = 64 * (12*132 + 12*528) = 506,880 bytes per block.
//   - Snapshot: 4 slices per GDP block (q_conv, k_conv, v_conv, ssm), 4 * num_gdp_blocks slices total,
//     prefixed with the int32 snap_pos exactly as hicache_compute_snapshot_bytes expects.
//
// Divergence from Ergo (deliberate, documented per spec):
//   - Tier-3 keeps the VRAM KV pool: resolve_nemochonk_hicache_plan() reports num_kv_blocks ==
//     planned_kv_blocks unchanged (Ergo Tier-3 zeroes its pools). Only the snapshot count is clamped.
//   - pack/unpack leave SsdKvPayload::tokens (the cache-key column; the task brief calls it cache_keys,
//     the upstream struct field is `tokens`) EMPTY: the SsdPrefixCacheStore / caller owns keys.
//     Consequence: nemochonk_unpack_prefix_payload() accepts payloads whose keys are either empty or
//     exactly num_blocks*kv_block_tokens sized (a store round-trip always restores the sized keys,
//     because SsdPrefixCacheStore::save() enforces that size before writing).

#include "hicache_policy.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace ink {

enum class NemoChonkHiCacheMode {
    Disabled,
    Tier1Vram,
    Tier2Host,
    Tier3SsdOnly,
};

// Static byte geometry of the NemoChonk CUDA KV pool + GDP snapshot for Tier-3 payloads.
// snap_slice_bytes holds the per-GDP-block slice sizes {q_conv, k_conv, v_conv, ssm} flattened:
// total slice count must be 4 * num_gdp_blocks for any pack/unpack/validate to succeed.
struct NemoChonkSsdGeometry {
    int num_dsa_indexers = 12;
    int num_dsa_kv_layers = 12;
    uint32_t idx_row_bytes = 132;
    uint32_t kv_row_bytes = 528;
    uint32_t kv_block_tokens = 64;   // must equal kKvBlockSize (64); the generic packers hardcode it
    int num_gdp_blocks = 40;
    std::vector<size_t> snap_slice_bytes;
    // V2 (MTP): when true, global_kv_raw appends one MTP indexer + one MTP
    // KV plane per block, and local_snap_raw appends a uint8 mtp_valid flag
    // plus mtp_hidden_bytes of mtp_last_hidden. Both are 0 when false (V1).
    bool has_mtp = false;
    size_t mtp_hidden_bytes = 0;

    size_t block_bytes() const {
        return static_cast<size_t>(kv_block_tokens) *
               (static_cast<size_t>(num_dsa_indexers) * static_cast<size_t>(idx_row_bytes) +
                static_cast<size_t>(num_dsa_kv_layers) * static_cast<size_t>(kv_row_bytes));
    }
    // Per-block bytes of the appended MTP section (0 when !has_mtp).
    size_t mtp_block_bytes() const {
        return has_mtp ? static_cast<size_t>(kv_block_tokens) *
               (static_cast<size_t>(idx_row_bytes) + static_cast<size_t>(kv_row_bytes)) : 0;
    }
};

struct NemoChonkHiCacheRequest {
    std::string ssd_dir;            // one dir or "dir0,dir1,..." stripe CSV ("" disables Tier-3)
    double requested_ram_gb = 0.0;  // 0.0 + ssd_dir => Tier-3 auto-trigger (zero VRAM budget mode)
    int64_t max_seq_len = 0;
    int num_slots = 1;
    int tp_size = 1;
    int tp_rank = 0;
    int snapshots_env = -1;         // WARPGRID_NC_SNAPSHOTS, -1 unset (0 = explicit "no snapshots")
    int64_t planned_kv_blocks = 0;  // VRAM pool size from model config; Tier-3 keeps it
    int64_t planned_snapshots = 0;
    NemoChonkSsdGeometry geom;
};

struct NemoChonkHiCachePlan {
    NemoChonkHiCacheMode mode = NemoChonkHiCacheMode::Disabled;
    bool ssd_enabled = false;
    std::string ssd_dir_ns;          // rank-namespaced CSV of ssd_dir
    int64_t num_kv_blocks = 0;
    int num_snapshots = 0;
    int ssd_max_blocks = 0;          // per-entry cap for saved SSD prefixes
    std::string reason;
};

// Split a CSV SSD cache dir into per-rank namespaced stripes: "<stripe>/tp_r<rank>_of_<tp_size>".
// Stripes are whitespace-trimmed; empty pieces dropped; trailing '/' or '\' stripped before appending
// the suffix. tp_size <= 1 is a no-op: the stripes are returned verbatim (no suffix appended).
// (NB: argument order is (dir, rank, tp_size) — rank before tp_size, unlike
//  ergo_namespace_ssd_cache_dir(dir, tp_size, tp_rank); behavior mirrors ergo hicache.hpp:293-315.)
inline std::vector<std::string> nemochonk_namespace_ssd_cache_dir(const std::string& csv_dir, int rank, int tp_size) {
    std::vector<std::string> stripes;
    size_t pos = 0;
    while (pos <= csv_dir.size()) {
        size_t comma = csv_dir.find(',', pos);
        std::string part = (comma == std::string::npos)
            ? csv_dir.substr(pos)
            : csv_dir.substr(pos, comma - pos);
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.front()))) part.erase(part.begin());
        while (!part.empty() && std::isspace(static_cast<unsigned char>(part.back()))) part.pop_back();
        if (!part.empty()) stripes.push_back(part);
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    if (tp_size > 1) {
        const std::string suffix = "/tp_r" + std::to_string(std::max(0, rank)) +
                                   "_of_" + std::to_string(tp_size);
        for (auto& stripe : stripes) {
            while (stripe.size() > 1 && (stripe.back() == '/' || stripe.back() == '\\')) stripe.pop_back();
            stripe += suffix;
        }
    }
    return stripes;
}

// Snapshot payload size = int32 snap_pos prefix + sum of the 4*num_gdp_blocks slice bytes
// (via hicache_compute_snapshot_bytes). Returns 0 for an inconsistent geometry
// (snap_slice_bytes.size() != 4 * num_gdp_blocks, non-positive gdp count, or overflow).
inline size_t nemochonk_snapshot_payload_bytes(const NemoChonkSsdGeometry& geom) {
    if (geom.num_gdp_blocks <= 0) return 0;
    if (geom.snap_slice_bytes.size() != static_cast<size_t>(geom.num_gdp_blocks) * 4u) return 0;
    std::vector<HiCacheBlobSlice> slices;
    slices.reserve(geom.snap_slice_bytes.size());
    for (const size_t b : geom.snap_slice_bytes) {
        slices.push_back({nullptr, nullptr, b});
    }
    uint64_t bytes = 0;
    if (!hicache_compute_snapshot_bytes(slices, bytes)) return 0;
    if (bytes > std::numeric_limits<size_t>::max()) return 0;
    return static_cast<size_t>(bytes);
}

// Full local_snap_raw size: GDP slices + V2 MTP tail (uint8 mtp_valid flag +
// mtp_hidden_bytes) when geom.has_mtp. V1 geometries (has_mtp=false) are
// identical to nemochonk_snapshot_payload_bytes().
inline size_t nemochonk_local_snap_bytes(const NemoChonkSsdGeometry& geom) {
    const size_t base = nemochonk_snapshot_payload_bytes(geom);
    if (base == 0) return 0;
    if (!geom.has_mtp) return base;
    if (geom.mtp_hidden_bytes == 0) return 0;
    return base + sizeof(uint8_t) + geom.mtp_hidden_bytes;
}

// Tier-3 auto policy resolver. Only the Tier-3 SSD route is resolved here (Tier-1/2 sizing lives in
// the model layer); an ssd_dir with a non-zero requested_ram_gb fails closed to Disabled.
inline NemoChonkHiCachePlan resolve_nemochonk_hicache_plan(const NemoChonkHiCacheRequest& req) {
    NemoChonkHiCachePlan plan{};

    // Tier-3 DIVERGES FROM ERGO: the VRAM KV pool is kept — num_kv_blocks passes through unchanged.
    plan.num_kv_blocks = req.planned_kv_blocks;

    // Snapshot count: env override wins when set (>= 0); env == 0 is an explicit zero (see reject below),
    // positive values clamp to 1..64. Auto count clamps the planned count to 4..16.
    int snaps = 0;
    if (req.snapshots_env > 0) {
        snaps = std::clamp(req.snapshots_env, 1, 64);
    } else if (req.snapshots_env == 0) {
        snaps = 0;
    } else {
        snaps = static_cast<int>(std::clamp<int64_t>(req.planned_snapshots, 4, 16));
    }
    plan.num_snapshots = snaps;

    plan.ssd_max_blocks = (req.planned_kv_blocks > 0)
        ? static_cast<int>(std::min<int64_t>(req.planned_kv_blocks, 16384))
        : 0;

    const bool has_ssd = !req.ssd_dir.empty();
    if (!has_ssd) {
        plan.mode = NemoChonkHiCacheMode::Disabled;
        plan.ssd_enabled = false;
        plan.reason = "no_ssd_cache_dir";
        return plan;
    }

    std::vector<std::string> stripes = nemochonk_namespace_ssd_cache_dir(req.ssd_dir, req.tp_rank, req.tp_size);
    for (size_t i = 0; i < stripes.size(); ++i) {
        if (i) plan.ssd_dir_ns.push_back(',');
        plan.ssd_dir_ns += stripes[i];
    }

    // Reject: an SSD cache dir without any snapshots can never park a resumable prefix.
    if (snaps == 0) {
        plan.mode = NemoChonkHiCacheMode::Disabled;
        plan.ssd_enabled = false;
        plan.reason = "ssd_zero_snapshots_rejected";
        return plan;
    }

    if (req.requested_ram_gb == 0.0) {
        plan.mode = NemoChonkHiCacheMode::Tier3SsdOnly;
        plan.ssd_enabled = true;
        plan.reason = "tier3_ssd_only_zero_vram"; // mirrors ergo hicache.hpp:172-174
        return plan;
    }

    // Fail closed: this resolver never routes ssd_dir + explicit host-RAM budget (Tier-2) or Tier-1
    // sizing; the model layer must resolve those. (Flagged deviation — see spec notes.)
    plan.mode = NemoChonkHiCacheMode::Disabled;
    plan.ssd_enabled = false;
    plan.reason = "nemochonk_resolver_requires_zero_vram_for_ssd";
    return plan;
}

// Cross-rank agreement (mirror of ergo_apply_tp_hicache_agreement, ergo hicache.hpp:246-278):
// blocks/snapshots agree on the min across ranks; any peer disabling SSD forces Disabled, as does
// a non-positive agreed block/snapshot count.
inline void nemochonk_apply_tp_hicache_agreement(
    NemoChonkHiCachePlan& plan,
    int64_t peer_blocks,
    int peer_snapshots,
    bool peer_ssd) noexcept
{
    plan.ssd_enabled = plan.ssd_enabled && peer_ssd;
    const int64_t agreed_blocks = std::min(plan.num_kv_blocks, peer_blocks);
    const int agreed_snapshots = std::min(plan.num_snapshots, peer_snapshots);
    if (agreed_blocks <= 0 || agreed_snapshots <= 0 ||
        (plan.mode == NemoChonkHiCacheMode::Tier3SsdOnly && !plan.ssd_enabled)) {
        plan.mode = NemoChonkHiCacheMode::Disabled;
        plan.num_snapshots = 0;
        plan.ssd_enabled = false;
        plan.ssd_max_blocks = 0;
        plan.reason = "tp_hicache_agreement_disabled";
        return;
    }
    plan.num_kv_blocks = agreed_blocks;
    plan.num_snapshots = agreed_snapshots;
    if (plan.ssd_max_blocks > 0) {
        plan.ssd_max_blocks = static_cast<int>(std::min<int64_t>(plan.ssd_max_blocks, agreed_blocks));
    }
}

// One snapshot state slice source (a GDP block's q_conv/k_conv/v_conv/ssm buffer).
struct NcSnapSlice {
    const uint8_t* src = nullptr;
    size_t bytes = 0;
};

// Destination counterpart.
struct NcSnapDst {
    uint8_t* dst = nullptr;
    size_t bytes = 0;
};

namespace nc_hicache_detail {

inline bool geom_ok(const NemoChonkSsdGeometry& g) {
    return g.num_dsa_indexers > 0 && g.num_dsa_kv_layers > 0 &&
           g.num_dsa_indexers == g.num_dsa_kv_layers &&   // planes pair idx+kv per DSA layer
           g.idx_row_bytes > 0 && g.kv_row_bytes > 0 &&
           g.kv_block_tokens > 0 &&
           g.kv_block_tokens == static_cast<uint32_t>(kKvBlockSize) &&
           g.num_gdp_blocks > 0 &&
           g.snap_slice_bytes.size() == static_cast<size_t>(g.num_gdp_blocks) * 4u;
}

// Upper bound so `base + phys * plane_bytes` cannot overflow for every plane of the geometry.
inline int64_t max_safe_phys(const NemoChonkSsdGeometry& g) {
    const size_t max_plane = std::max(static_cast<size_t>(g.kv_block_tokens) * g.idx_row_bytes,
                                      static_cast<size_t>(g.kv_block_tokens) * g.kv_row_bytes);
    if (max_plane == 0) return -1;
    const uint64_t cap = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / 2u) / max_plane;
    return static_cast<int64_t>(cap);
}

inline bool phys_ok(const NemoChonkSsdGeometry& g, const std::vector<int32_t>& phys_blocks, int num_blocks) {
    if (static_cast<int>(phys_blocks.size()) < num_blocks) return false;
    const int64_t cap = max_safe_phys(g);
    int32_t max_phys = 0;
    for (int b = 0; b < num_blocks; ++b) {
        if (phys_blocks[b] < 0 || static_cast<int64_t>(phys_blocks[b]) > cap) return false;
        max_phys = std::max(max_phys, phys_blocks[b]);
    }
    return true;
}

}  // namespace nc_hicache_detail

// Pack num_blocks physical KV blocks (gathered through phys_blocks into pool planes) + one GDP
// snapshot into an SsdKvPayload using the GENERIC hicache_policy packer.
//   idx_plane_bases / kv_plane_bases: base pointers of the pool planes (12 each by default);
//     plane block bytes derive from geom (64*132 = 8448 idx, 64*528 = 33792 kv).
//   snap_slices_per_gdp: one entry per GDP block, each exactly 4 slices whose bytes match
//     geom.snap_slice_bytes[g*4 + i] in order {q_conv, k_conv, v_conv, ssm}.
//   snap_pos: snapshot position; must equal num_blocks * geom.kv_block_tokens (the generic packer
//     requires the int32 snap_pos prefix == the token count of the saved blocks).
// The keys column (SsdKvPayload::tokens) is intentionally left EMPTY: the SsdPrefixCacheStore /
// caller owns cache keys. Header geometry fields are set for nemochonk_validate_ssd_payload:
// num_global_visits = num_dsa_indexers (layer count), num_local_visits = 0, flags =
// kSsdKvFlagNemoIdxRow132 | kSsdKvFlagNemoKvRow528, kv_dim = kv_row_bytes,
// num_kv_heads = num_dsa_indexers.
inline bool nemochonk_pack_prefix_payload(
    const NemoChonkSsdGeometry& geom,
    const std::vector<const uint8_t*>& idx_plane_bases,
    const std::vector<const uint8_t*>& kv_plane_bases,
    const std::vector<std::vector<NcSnapSlice>>& snap_slices_per_gdp,
    const std::vector<int32_t>& phys_blocks,
    int num_blocks,
    int snap_pos,
    ink::SsdKvPayload& out)
{
    using namespace ink;
    if (!nc_hicache_detail::geom_ok(geom)) return false;
    if (num_blocks <= 0) return false;
    const int num_layers = geom.num_dsa_indexers;
    if (static_cast<int>(idx_plane_bases.size()) != num_layers) return false;
    if (static_cast<int>(kv_plane_bases.size()) != num_layers) return false;
    if (!nc_hicache_detail::phys_ok(geom, phys_blocks, num_blocks)) return false;

    const uint64_t expected_tokens = static_cast<uint64_t>(num_blocks) * geom.kv_block_tokens;
    if (expected_tokens > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    if (static_cast<int64_t>(snap_pos) != static_cast<int64_t>(expected_tokens)) return false;

    if (static_cast<int>(snap_slices_per_gdp.size()) != geom.num_gdp_blocks) return false;

    const size_t idx_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.idx_row_bytes;
    const size_t kv_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.kv_row_bytes;

    // 2 planes per DSA layer (idx, kv interleaved) -> planes.size() = 2 * num_global_visits,
    // satisfying the generic packer's planes.size() % num_layers == 0 grouping rule.
    std::vector<HiCacheKvBlockPlane> planes;
    planes.reserve(static_cast<size_t>(num_layers) * 2u);
    for (int l = 0; l < num_layers; ++l) {
        if (!idx_plane_bases[l] || idx_blk == 0) return false;
        if (!kv_plane_bases[l] || kv_blk == 0) return false;
        planes.push_back({idx_plane_bases[l], nullptr, idx_blk});
        planes.push_back({kv_plane_bases[l], nullptr, kv_blk});
    }

    std::vector<HiCacheBlobSlice> snap_slices;
    snap_slices.reserve(geom.snap_slice_bytes.size());
    for (int gdp = 0; gdp < geom.num_gdp_blocks; ++gdp) {
        if (static_cast<int>(snap_slices_per_gdp[gdp].size()) != 4) return false;
        for (int i = 0; i < 4; ++i) {
            const NcSnapSlice& s = snap_slices_per_gdp[gdp][i];
            const size_t want = geom.snap_slice_bytes[static_cast<size_t>(gdp) * 4u + i];
            if (s.bytes != want) return false;
            if (s.bytes > 0 && !s.src) return false;
            snap_slices.push_back({s.src, nullptr, s.bytes});
        }
    }

    SsdKvEntryHeader hdr{};
    hdr.num_global_visits = static_cast<uint32_t>(num_layers);
    hdr.num_local_visits = 0;
    hdr.kv_dim = geom.kv_row_bytes;
    hdr.num_kv_heads = static_cast<uint32_t>(num_layers);
    hdr.flags = kSsdKvFlagNemoIdxRow132 | kSsdKvFlagNemoKvRow528;

    // The generic packer requires a tokens vector sized num_blocks*kKvBlockSize (and stores its own
    // keys copy); we hand it a zero-filled stand-in and then clear the keys column so the caller /
    // SsdPrefixCacheStore owns the cache-key column.
    std::vector<int64_t> tokens(static_cast<size_t>(expected_tokens), 0);

    int32_t max_phys = 0;
    for (int b = 0; b < num_blocks; ++b) max_phys = std::max(max_phys, phys_blocks[b]);
    const int pool_blocks = static_cast<int>(max_phys) + 1;

    if (!hicache_pack_kv_blocks_and_snapshot(
            hdr, tokens, num_blocks, pool_blocks, phys_blocks,
            static_cast<int32_t>(snap_pos), planes, snap_slices, out)) {
        return false;
    }
    out.tokens.clear();
    return true;
}

// Reverse of nemochonk_pack_prefix_payload into pool planes (scatter through phys_blocks) + GDP
// snapshot buffers. Runs on the GENERIC hicache_policy unpacker; payload keys (tokens) must be
// either empty (freshly packed) or exactly num_blocks*kv_block_tokens long (a store round-trip
// always restores them); an empty column is normalized into a local sized copy before the call.
inline bool nemochonk_unpack_prefix_payload(
    const NemoChonkSsdGeometry& geom,
    const ink::SsdKvPayload& payload,
    const std::vector<uint8_t*>& idx_plane_dst,
    const std::vector<uint8_t*>& kv_plane_dst,
    const std::vector<std::vector<NcSnapDst>>& snap_dst_per_gdp,
    const std::vector<int32_t>& phys_blocks,
    int* out_snap_pos)
{
    using namespace ink;
    if (!nc_hicache_detail::geom_ok(geom)) return false;
    const int num_blocks = static_cast<int>(payload.hdr.num_blocks);
    if (num_blocks <= 0) return false;
    const int num_layers = geom.num_dsa_indexers;
    if (payload.hdr.num_global_visits != static_cast<uint32_t>(num_layers)) return false;
    if (payload.hdr.num_local_visits != 0u) return false;
    if (payload.hdr.flags != (kSsdKvFlagNemoIdxRow132 | kSsdKvFlagNemoKvRow528)) return false;
    if (static_cast<int>(idx_plane_dst.size()) != num_layers) return false;
    if (static_cast<int>(kv_plane_dst.size()) != num_layers) return false;
    if (!nc_hicache_detail::phys_ok(geom, phys_blocks, num_blocks)) return false;

    const size_t idx_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.idx_row_bytes;
    const size_t kv_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.kv_row_bytes;

    std::vector<HiCacheKvBlockPlane> planes;
    planes.reserve(static_cast<size_t>(num_layers) * 2u);
    for (int l = 0; l < num_layers; ++l) {
        if (!idx_plane_dst[l] || idx_blk == 0) return false;
        if (!kv_plane_dst[l] || kv_blk == 0) return false;
        planes.push_back({nullptr, idx_plane_dst[l], idx_blk});
        planes.push_back({nullptr, kv_plane_dst[l], kv_blk});
    }

    if (static_cast<int>(snap_dst_per_gdp.size()) != geom.num_gdp_blocks) return false;
    std::vector<HiCacheBlobSlice> snap_slices;
    snap_slices.reserve(geom.snap_slice_bytes.size());
    for (int gdp = 0; gdp < geom.num_gdp_blocks; ++gdp) {
        if (static_cast<int>(snap_dst_per_gdp[gdp].size()) != 4) return false;
        for (int i = 0; i < 4; ++i) {
            const NcSnapDst& d = snap_dst_per_gdp[gdp][i];
            const size_t want = geom.snap_slice_bytes[static_cast<size_t>(gdp) * 4u + i];
            if (d.bytes != want) return false;
            if (d.bytes > 0 && !d.dst) return false;
            snap_slices.push_back({nullptr, d.dst, d.bytes});
        }
    }

    // The generic unpacker requires the keys column sized to num_blocks*kKvBlockSize (size only, its
    // contents are never read). The packed form leaves keys empty; normalize locally in that case.
    SsdKvPayload tmp;
    const bool keys_absent = payload.tokens.empty();
    const uint64_t expected_tokens = static_cast<uint64_t>(num_blocks) * geom.kv_block_tokens;
    const bool keys_valid_sized =
        payload.tokens.size() == expected_tokens;  // empty or sized: the store enforces this on save()
    if (!keys_absent && !keys_valid_sized) return false;
    if (keys_absent) {
        tmp.hdr = payload.hdr;
        tmp.tokens.assign(static_cast<size_t>(expected_tokens), 0);
        tmp.global_kv_raw.assign(payload.global_kv_raw.begin(), payload.global_kv_raw.end());
        tmp.local_snap_raw.assign(payload.local_snap_raw.begin(), payload.local_snap_raw.end());
    }

    int32_t max_phys = 0;
    for (int b = 0; b < num_blocks; ++b) max_phys = std::max(max_phys, phys_blocks[b]);
    const int pool_blocks = static_cast<int>(max_phys) + 1;

    int32_t snap_pos = 0;
    const bool ok = hicache_unpack_kv_blocks_and_snapshot(
        keys_absent ? tmp : payload, pool_blocks, phys_blocks, planes, snap_slices, &snap_pos);
    if (!ok) return false;
    if (out_snap_pos) *out_snap_pos = static_cast<int>(snap_pos);
    return true;
}

// ---- SPEC-24 delta (incremental) checkpoints -------------------------------------------------
// Delta payloads carry ONLY the suffix blocks [base_blocks, total_blocks) of the global KV, but
// out.hdr.num_blocks stays the FULL prefix length L so SsdPrefixCacheStore's descending key walk
// (keyed by hash_prefix_tokens(full_tokens, L)) finds them with no search changes. They are stored
// via store.save(payload, hash_prefix_tokens(full, L), base_blocks, hash_prefix_tokens(full, base))
// — the store must NOT derive the key from the suffix-only token column. local_snap_raw always
// carries the FULL GDP snapshot (recurrent state is not delta-able) with its int32 pos prefix ==
// total_blocks * kv_block_tokens.
//
// global_kv_raw layout mirrors the full host pack (nemochonk_pack_prefix_payload / generic packer:
// per DSA layer, per block: idx plane then kv plane) restricted to the suffix, so a root payload
// plus delta payloads for consecutive block ranges concatenate layer-by-layer into exactly what a
// single full export of the same blocks would contain. With geom.has_mtp the V2 MTP section appends
// after the DSA planes as {all suffix mtp-idx blocks, all suffix mtp-kv blocks} (the on-disk V2
// order), which nemochonk_validate_ssd_payload accepts via the flag+byte-count geometry checks.

// Delta export policy: accept base B for prefix length L only when
//   - 0 < B < L;
//   - the chain stays within kNcSsdMaxDeltaHops members (root counts as 1);
//   - the delta payload (suffix KV + suffix tokens + the always-full snapshot) stays strictly
//     below half of a full payload, so deep tiny deltas never pile up import hops for no gain.
constexpr int kNcSsdMaxDeltaHops = 8;
inline bool nemochonk_delta_base_acceptable(const NemoChonkSsdGeometry& geom, int total_blocks,
                                            int base_blocks, int base_chain_depth) {
    if (total_blocks <= 0 || base_blocks <= 0 || base_blocks >= total_blocks) return false;
    if (base_chain_depth < 1) return false;  // unknown or broken base chain
    if (base_chain_depth + 1 > kNcSsdMaxDeltaHops) return false;
    const uint64_t blk = static_cast<uint64_t>(geom.block_bytes() + geom.mtp_block_bytes());
    const uint64_t tok = static_cast<uint64_t>(geom.kv_block_tokens) * sizeof(int64_t);
    const uint64_t snap = static_cast<uint64_t>(nemochonk_local_snap_bytes(geom));
    if (blk == 0 || snap == 0) return false;
    const uint64_t delta_bytes = static_cast<uint64_t>(total_blocks - base_blocks) * (blk + tok) + snap;
    const uint64_t full_bytes = static_cast<uint64_t>(total_blocks) * (blk + tok) + snap;
    return delta_bytes * 2 < full_bytes;
}

inline bool nemochonk_pack_delta_payload(
    const NemoChonkSsdGeometry& geom,
    const std::vector<const uint8_t*>& idx_plane_bases,
    const std::vector<const uint8_t*>& kv_plane_bases,
    const uint8_t* mtp_idx_base,
    const uint8_t* mtp_kv_base,
    const std::vector<std::vector<NcSnapSlice>>& snap_slices_per_gdp,
    const std::vector<int32_t>& phys_suffix_blocks,  // physical ids of blocks [base, total)
    int total_blocks,
    int base_blocks,
    const std::vector<int64_t>& full_tokens,          // full prefix vector (>= total_blocks*64)
    ink::SsdKvPayload& out)
{
    using namespace ink;
    out = SsdKvPayload{};
    if (!nc_hicache_detail::geom_ok(geom)) return false;
    if (total_blocks <= 0 || base_blocks <= 0 || base_blocks >= total_blocks) return false;
    const int suffix = total_blocks - base_blocks;
    if (static_cast<int>(phys_suffix_blocks.size()) < suffix) return false;
    if (full_tokens.size() < static_cast<size_t>(total_blocks) * geom.kv_block_tokens) return false;
    const int num_layers = geom.num_dsa_indexers;
    if (static_cast<int>(idx_plane_bases.size()) != num_layers) return false;
    if (static_cast<int>(kv_plane_bases.size()) != num_layers) return false;
    if (geom.has_mtp && (!mtp_idx_base || !mtp_kv_base)) return false;
    if (!nc_hicache_detail::phys_ok(geom, phys_suffix_blocks, suffix)) return false;
    if (static_cast<int>(snap_slices_per_gdp.size()) != geom.num_gdp_blocks) return false;

    const size_t idx_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.idx_row_bytes;
    const size_t kv_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.kv_row_bytes;
    const size_t blk_bytes = geom.block_bytes() + geom.mtp_block_bytes();
    const size_t snap_bytes = nemochonk_local_snap_bytes(geom);
    if (blk_bytes == 0 || snap_bytes == 0) return false;

    SsdKvEntryHeader hdr{};
    hdr.num_global_visits = static_cast<uint32_t>(num_layers);
    hdr.num_local_visits = 0;
    hdr.kv_dim = geom.kv_row_bytes;
    hdr.num_kv_heads = static_cast<uint32_t>(num_layers);
    hdr.flags = kSsdKvFlagNemoIdxRow132 | kSsdKvFlagNemoKvRow528 |
                (geom.has_mtp ? kSsdKvFlagNemoMtpV2 : 0u);
    hdr.num_blocks = static_cast<uint32_t>(total_blocks);  // FULL prefix length, not the suffix count
    out.hdr = hdr;
    out.is_delta = true;
    out.delta.delta_base_blocks = static_cast<uint32_t>(base_blocks);
    out.delta.reserved = 0;
    out.delta.base_prefix_hash = 0;  // filled by the caller / store.save overload

    // Suffix token column (store.save validates its size against (L - base) * 64).
    out.tokens.assign(full_tokens.begin() + static_cast<size_t>(base_blocks) * geom.kv_block_tokens,
                      full_tokens.begin() + static_cast<size_t>(total_blocks) * geom.kv_block_tokens);

    out.global_kv_raw.resize(static_cast<size_t>(suffix) * blk_bytes);
    size_t off = 0;
    for (int l = 0; l < num_layers; ++l) {
        if (!idx_plane_bases[l] || !kv_plane_bases[l] || idx_blk == 0 || kv_blk == 0) return false;
        for (int b = 0; b < suffix; ++b) {
            const size_t phys = static_cast<size_t>(phys_suffix_blocks[b]);
            std::memcpy(out.global_kv_raw.data() + off, idx_plane_bases[l] + phys * idx_blk, idx_blk);
            off += idx_blk;
            std::memcpy(out.global_kv_raw.data() + off, kv_plane_bases[l] + phys * kv_blk, kv_blk);
            off += kv_blk;
        }
    }
    if (geom.has_mtp) {
        for (int b = 0; b < suffix; ++b) {
            const size_t phys = static_cast<size_t>(phys_suffix_blocks[b]);
            std::memcpy(out.global_kv_raw.data() + off, mtp_idx_base + phys * idx_blk, idx_blk);
            off += idx_blk;
        }
        for (int b = 0; b < suffix; ++b) {
            const size_t phys = static_cast<size_t>(phys_suffix_blocks[b]);
            std::memcpy(out.global_kv_raw.data() + off, mtp_kv_base + phys * kv_blk, kv_blk);
            off += kv_blk;
        }
    }
    if (off != out.global_kv_raw.size()) return false;

    out.local_snap_raw.resize(snap_bytes);
    const int32_t snap_pos = static_cast<int32_t>(static_cast<uint64_t>(total_blocks) * geom.kv_block_tokens);
    std::memcpy(out.local_snap_raw.data(), &snap_pos, sizeof(int32_t));
    size_t l_off = sizeof(int32_t);
    for (int gdp = 0; gdp < geom.num_gdp_blocks; ++gdp) {
        if (static_cast<int>(snap_slices_per_gdp[gdp].size()) != 4) return false;
        for (int i = 0; i < 4; ++i) {
            const NcSnapSlice& s = snap_slices_per_gdp[gdp][i];
            const size_t want = geom.snap_slice_bytes[static_cast<size_t>(gdp) * 4u + i];
            if (s.bytes != want) return false;
            if (s.bytes > 0) {
                if (!s.src) return false;
                std::memcpy(out.local_snap_raw.data() + l_off, s.src, s.bytes);
            }
            l_off += s.bytes;
        }
    }
    return l_off == snap_bytes;
}

// Reverse of nemochonk_pack_delta_payload: scatter the suffix planes through phys_suffix_blocks
// (physical ids for blocks [base, L)) and load the FULL snapshot tail (same destination slices as
// nemochonk_unpack_prefix_payload). Snapshot only when want_snapshot (the import takes it from the
// longest/last hop exactly once).
inline bool nemochonk_unpack_delta_payload(
    const NemoChonkSsdGeometry& geom,
    const ink::SsdKvPayload& payload,
    const std::vector<uint8_t*>& idx_plane_dst,
    const std::vector<uint8_t*>& kv_plane_dst,
    uint8_t* mtp_idx_dst,
    uint8_t* mtp_kv_dst,
    const std::vector<std::vector<NcSnapDst>>& snap_dst_per_gdp,
    const std::vector<int32_t>& phys_suffix_blocks,
    bool want_snapshot,
    int32_t* out_snap_pos = nullptr)
{
    using namespace ink;
    if (!nc_hicache_detail::geom_ok(geom)) return false;
    if (!payload.is_delta) return false;
    const int total_blocks = static_cast<int>(payload.hdr.num_blocks);
    const int base_blocks = static_cast<int>(payload.delta.delta_base_blocks);
    const int suffix = total_blocks - base_blocks;
    if (total_blocks <= 0 || base_blocks <= 0 || suffix <= 0) return false;
    if (static_cast<int>(phys_suffix_blocks.size()) < suffix) return false;
    const int num_layers = geom.num_dsa_indexers;
    if (payload.hdr.num_global_visits != static_cast<uint32_t>(num_layers)) return false;
    if (payload.hdr.num_local_visits != 0u) return false;
    const uint32_t want_flags = (kSsdKvFlagNemoIdxRow132 | kSsdKvFlagNemoKvRow528) |
                                (geom.has_mtp ? kSsdKvFlagNemoMtpV2 : 0u);
    if (payload.hdr.flags != want_flags) return false;
    if (static_cast<int>(idx_plane_dst.size()) != num_layers) return false;
    if (static_cast<int>(kv_plane_dst.size()) != num_layers) return false;
    if (geom.has_mtp && (!mtp_idx_dst || !mtp_kv_dst)) return false;
    if (!nc_hicache_detail::phys_ok(geom, phys_suffix_blocks, suffix)) return false;

    const size_t idx_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.idx_row_bytes;
    const size_t kv_blk = static_cast<size_t>(geom.kv_block_tokens) * geom.kv_row_bytes;
    const size_t blk_bytes = geom.block_bytes() + geom.mtp_block_bytes();
    if (blk_bytes == 0) return false;
    if (payload.global_kv_raw.size() != static_cast<size_t>(suffix) * blk_bytes) return false;
    const size_t snap_bytes = nemochonk_local_snap_bytes(geom);
    if (payload.local_snap_raw.size() != snap_bytes) return false;

    int32_t snap_pos = 0;
    std::memcpy(&snap_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (snap_pos < 0 ||
        static_cast<uint64_t>(snap_pos) != static_cast<uint64_t>(total_blocks) * geom.kv_block_tokens) {
        return false;
    }

    size_t off = 0;
    for (int l = 0; l < num_layers; ++l) {
        if (!idx_plane_dst[l] || !kv_plane_dst[l] || idx_blk == 0 || kv_blk == 0) return false;
        for (int b = 0; b < suffix; ++b) {
            const size_t phys = static_cast<size_t>(phys_suffix_blocks[b]);
            std::memcpy(idx_plane_dst[l] + phys * idx_blk, payload.global_kv_raw.data() + off, idx_blk);
            off += idx_blk;
            std::memcpy(kv_plane_dst[l] + phys * kv_blk, payload.global_kv_raw.data() + off, kv_blk);
            off += kv_blk;
        }
    }
    if (geom.has_mtp) {
        for (int b = 0; b < suffix; ++b) {
            const size_t phys = static_cast<size_t>(phys_suffix_blocks[b]);
            std::memcpy(mtp_idx_dst + phys * idx_blk, payload.global_kv_raw.data() + off, idx_blk);
            off += idx_blk;
        }
        for (int b = 0; b < suffix; ++b) {
            const size_t phys = static_cast<size_t>(phys_suffix_blocks[b]);
            std::memcpy(mtp_kv_dst + phys * kv_blk, payload.global_kv_raw.data() + off, kv_blk);
            off += kv_blk;
        }
    }
    if (off != payload.global_kv_raw.size()) return false;

    if (want_snapshot) {
        if (static_cast<int>(snap_dst_per_gdp.size()) != geom.num_gdp_blocks) return false;
        size_t l_off = sizeof(int32_t);
        for (int gdp = 0; gdp < geom.num_gdp_blocks; ++gdp) {
            if (static_cast<int>(snap_dst_per_gdp[gdp].size()) != 4) return false;
            for (int i = 0; i < 4; ++i) {
                const NcSnapDst& d = snap_dst_per_gdp[gdp][i];
                const size_t want = geom.snap_slice_bytes[static_cast<size_t>(gdp) * 4u + i];
                if (d.bytes != want) return false;
                if (d.bytes > 0) {
                    if (!d.dst) return false;
                    std::memcpy(d.dst, payload.local_snap_raw.data() + l_off, d.bytes);
                }
                l_off += d.bytes;
            }
        }
    }
    if (out_snap_pos) *out_snap_pos = snap_pos;
    return true;
}

// Pure structural validation of a loaded payload against a geometry (no writes). Checks:
//   - hdr geometry fields match geom (num_global_visits = num_dsa_indexers, num_local_visits = 0,
//     flags == kSsdKvFlagNemoIdxRow132 | kSsdKvFlagNemoKvRow528 exactly)
//   - num_blocks > 0 and global_kv_raw.size() == num_blocks * geom.block_bytes()
//   - local_snap_raw.size() == 4 + nemochonk_snapshot_payload_bytes(geom)
//   - int32 snap_pos prefix of local_snap_raw == num_blocks * geom.kv_block_tokens
//   - snap_pos <= max_seq_len
// Delta payloads (payload.is_delta): global_kv_raw covers ONLY the suffix
// (num_blocks - delta.delta_base_blocks blocks); the snapshot and the int32 pos prefix stay full
// (== num_blocks * kv_block_tokens); 0 < delta_base_blocks < num_blocks is required.
inline bool validate_nemochonk_ssd_payload(
    const ink::SsdKvPayload& payload,
    const NemoChonkSsdGeometry& geom,
    int max_seq_len,
    int* out_num_blocks,
    int* out_snap_pos)
{
    using namespace ink;
    if (!nc_hicache_detail::geom_ok(geom)) return false;
    const uint32_t num_blocks = payload.hdr.num_blocks;
    if (num_blocks == 0) return false;
    if (payload.hdr.num_global_visits != static_cast<uint32_t>(geom.num_dsa_indexers)) return false;
    if (payload.hdr.num_local_visits != 0u) return false;
    // V1 (no MTP) or V2 (MTP planes + hidden tail); the flag must match geom.
    const uint32_t want_flags = (kSsdKvFlagNemoIdxRow132 | kSsdKvFlagNemoKvRow528) |
                                (geom.has_mtp ? kSsdKvFlagNemoMtpV2 : 0u);
    if (payload.hdr.flags != want_flags) return false;

    uint64_t covered_blocks = num_blocks;
    if (payload.is_delta) {
        if (payload.delta.delta_base_blocks == 0 ||
            payload.delta.delta_base_blocks >= num_blocks ||
            payload.delta.base_prefix_hash == 0) {
            return false;
        }
        covered_blocks = static_cast<uint64_t>(num_blocks) - payload.delta.delta_base_blocks;
    }
    const uint64_t tokens = static_cast<uint64_t>(num_blocks) * geom.kv_block_tokens;
    if (tokens > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) return false;
    const size_t blk_bytes = geom.block_bytes() + geom.mtp_block_bytes();
    if (blk_bytes == 0) return false;
    if (static_cast<uint64_t>(payload.global_kv_raw.size()) != covered_blocks * blk_bytes) return false;

    const size_t snap_bytes = nemochonk_local_snap_bytes(geom);
    if (snap_bytes == 0) return false;
    if (payload.local_snap_raw.size() != snap_bytes) return false;  // already includes the int32 prefix

    int32_t snap_pos = 0;
    std::memcpy(&snap_pos, payload.local_snap_raw.data(), sizeof(int32_t));
    if (snap_pos < 0 || static_cast<uint64_t>(snap_pos) != tokens) return false;
    if (static_cast<int64_t>(snap_pos) > static_cast<int64_t>(max_seq_len)) return false;

    if (out_num_blocks) *out_num_blocks = static_cast<int>(num_blocks);
    if (out_snap_pos) *out_snap_pos = static_cast<int>(snap_pos);
    return true;
}

}  // namespace ink
