#pragma once
#include "prefix_cache.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#ifdef _WIN32
#include "win32_compat.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#ifndef O_NOFOLLOW
#define O_NOFOLLOW 0x10000000 // handled by open_bin_fd_win32 via FILE_FLAG_OPEN_REPARSE_POINT
#endif
#ifndef O_CLOEXEC
#define O_CLOEXEC 0
#endif
#ifndef O_DIRECTORY
#define O_DIRECTORY 0
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace ink {

// Persistent NVMe SSD backing store for RadixPrefixCache KV blocks + local SWA/sconv boundary snapshots.
// Designed so long contexts (16K-132K+) survive process restarts or model swaps with <1-2s reload.
//
// Safety invariants:
// - Every entry carries a 64-bit model_fingerprint (config + quant layout + tokenizer + RoPE/loop params).
//   Entries with mismatched fingerprints are ignored cleanly (never misapplied).
// - Atomic write-to-tmp + fsync + rename guarantees crash safety.
// - 64-bit payload checksum detects truncated or corrupted cache files.
static constexpr uint32_t kSsdKvFlagLocalFp8 = 1u;
static constexpr uint32_t kSsdKvFlagGlobalInt4Bms = 2u;
static constexpr uint32_t kSsdKvFlagQwen4MetalBf16 = 4u;
static constexpr uint32_t kSsdKvFlagQwen4CudaBf16 = 8u;
static constexpr uint32_t kSsdKvFlagQwen4CudaFp8 = 16u;
static constexpr uint32_t kSsdKvFlagErgoCudaFp8 = 32u;
static constexpr uint32_t kSsdKvFlagErgoCudaBf16 = 64u;
// NemoChonk CUDA Tier-3 payload layout markers (first free bits: 1/2/4/8/16/32/64 are taken).
// idx_row_bytes = 132 / kv_row_bytes = 528 per-token row widths are part of the on-disk contract.
static constexpr uint32_t kSsdKvFlagNemoIdxRow132 = 128u;
static constexpr uint32_t kSsdKvFlagNemoKvRow528 = 256u;
// V2: NemoChonk MTP planes appended after the main DSA planes in
// global_kv_raw (one indexer + one KV plane per block), and
// mtp_last_hidden + validity appended to local_snap_raw.
static constexpr uint32_t kSsdKvFlagNemoMtpV2 = 512u;

struct SsdKvEntryHeader {
    char magic[8] = {'W', 'G', 'K', 'V', '0', '0', '0', '1'};
    uint32_t version = 1;
    uint32_t kv_block_size = kKvBlockSize;
    uint64_t model_fingerprint = 0;
    uint64_t prefix_hash = 0;
    uint32_t num_blocks = 0;
    uint32_t num_global_visits = 0;
    uint32_t num_local_visits = 0;
    uint32_t kv_dim = 0;
    uint32_t num_kv_heads = 0;
    uint32_t hidden_size = 0;
    uint32_t local_cap = 0;
    uint32_t flags = 0;
    uint64_t global_kv_bytes = 0;
    uint64_t local_snap_bytes = 0;
    uint64_t payload_checksum = 0;
};

// Delta entry marker + extension. Full prefix entries keep magic "WGKV0001" (any header version) and
// act as chain roots; delta entries use magic "WGKV0002" with this 16-byte extension written directly
// after SsdKvEntryHeader. Delta entries always carry header version 2 (CRC-32C payload checksum).
struct SsdKvDeltaHeader {
    uint32_t delta_base_blocks = 0; // B: payload covers blocks [B, num_blocks), 0 < B < num_blocks
    uint32_t reserved = 0;
    uint64_t base_prefix_hash = 0;  // hash_prefix_tokens(full_tokens, B) = the base entry's key
};

struct SsdKvPayload {
    SsdKvEntryHeader hdr;
    std::vector<int64_t> tokens;        // length = num_blocks * kKvBlockSize
    std::vector<uint8_t> global_kv_raw; // packed FP8 K/V + FP32 scales across all global visits & blocks
    std::vector<uint8_t> local_snap_raw; // packed local SWA BF16 K/V + sconv states across all visits
    // Delta entry extension (SPEC-24 delta checkpoints): a stream with magic "WGKV0002" carries this
    // 16-byte header between SsdKvEntryHeader and the token column. hdr.num_blocks stays the FULL
    // prefix length L (so the descending hash walk in load_longest_match finds delta entries with no
    // search changes); with delta_base_blocks = B the tokens and global_kv_raw columns cover ONLY
    // blocks [B, L), while local_snap_raw stays full (recurrent state is not delta-able).
    // base_prefix_hash = hash_prefix_tokens(full_tokens, B): the base entry's own key, stored as a
    // cross-check (and the hop link for chain imports). These fields are in-memory bookkeeping only;
    // the on-disk entry header struct layout is unchanged for full (root) entries.
    SsdKvDeltaHeader delta;
    bool is_delta = false;
};

inline uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// CRC-32C (Castagnoli, reflected poly 0x82F63B78), slicing-by-8. Used for
// entry payload checksums from header version 2 onward (version 1 files keep
// the FNV-1a checksum above; the load path dispatches on hdr.version).
// Slicing-by-8 processes 8 bytes per iteration with precomputed tables,
// ~10x faster than the byte-at-a-time FNV loop for multi-GiB payloads.
namespace crc32c_detail {
inline constexpr std::array<uint32_t, 256> make_table(uint32_t poly) {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
        uint32_t c = i;
        for (int k = 0; k < 8; ++k) c = (c & 1u) ? (poly ^ (c >> 1)) : (c >> 1);
        t[i] = c;
    }
    return t;
}
inline constexpr std::array<std::array<uint32_t, 256>, 8> make_tables() {
    std::array<std::array<uint32_t, 256>, 8> tabs{};
    tabs[0] = make_table(0x82F63B78u);
    for (int i = 1; i < 8; ++i)
        for (uint32_t j = 0; j < 256; ++j)
            tabs[i][j] = (tabs[i - 1][j] >> 8) ^ tabs[0][tabs[i - 1][j] & 0xFFu];
    return tabs;
}
inline constexpr auto kTables = make_tables();
}  // namespace crc32c_detail

// Internal-state form: pass 0xFFFFFFFFu for the first call, feed the
// return value into the next call, and XOR with 0xFFFFFFFFu once at the end.
inline uint32_t crc32c_update(uint32_t crc, const void* data, size_t nbytes) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint32_t c = crc;
    size_t i = 0;
    while (i + 8 <= nbytes) {
        c = crc32c_detail::kTables[7][c & 0xFFu] ^
            crc32c_detail::kTables[6][(c >> 8) & 0xFFu] ^
            crc32c_detail::kTables[5][(c >> 16) & 0xFFu] ^
            crc32c_detail::kTables[4][(c >> 24) & 0xFFu] ^
            crc32c_detail::kTables[7][p[i]] ^
            crc32c_detail::kTables[6][p[i + 1]] ^
            crc32c_detail::kTables[5][p[i + 2]] ^
            crc32c_detail::kTables[4][p[i + 3]] ^
            crc32c_detail::kTables[3][p[i + 4]] ^
            crc32c_detail::kTables[2][p[i + 5]] ^
            crc32c_detail::kTables[1][p[i + 6]] ^
            crc32c_detail::kTables[0][p[i + 7]];
        i += 8;
    }
    while (i < nbytes) {
        c = crc32c_detail::kTables[0][(c ^ p[i]) & 0xFFu] ^ (c >> 8);
        ++i;
    }
    return c;
}

// Compact stdlib-only SHA-256 for collision-resistant model fingerprinting.
struct Sha256Hasher {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void* data, size_t nbytes) {
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bits += static_cast<uint64_t>(nbytes) * 8ULL;
        size_t i = 0;
        if (buf_len > 0) {
            size_t take = std::min(64 - buf_len, nbytes);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            i += take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
        while (i + 64 <= nbytes) {
            compress(p + i);
            i += 64;
        }
        if (i < nbytes) {
            buf_len = nbytes - i;
            std::memcpy(buf, p + i, buf_len);
        }
    }

    std::array<uint8_t, 32> finalize() {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((state[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((state[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((state[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(state[i] & 0xFFu);
        }
        return out;
    }

    uint64_t finalize_u64() {
        auto d = finalize();
        uint64_t r = 0;
        for (int i = 0; i < 8; ++i) r = (r << 8) | static_cast<uint64_t>(d[i]);
        return r;
    }
};

inline uint64_t compute_ssd_payload_checksum(const SsdKvPayload& p) {
    uint64_t h = 14695981039346656037ULL;
    // Cover all header fields prior to payload_checksum so header tampering is caught.
    h = fnv1a_64_update(h, &p.hdr, offsetof(SsdKvEntryHeader, payload_checksum));
    if (p.is_delta) h = fnv1a_64_update(h, &p.delta, sizeof(p.delta));
    h = fnv1a_64_update(h, p.tokens.data(), p.tokens.size() * sizeof(int64_t));
    h = fnv1a_64_update(h, p.global_kv_raw.data(), p.global_kv_raw.size());
    h = fnv1a_64_update(h, p.local_snap_raw.data(), p.local_snap_raw.size());
    return h;
}

// Header version 2 checksum: CRC-32C over the same field sequence as the
// FNV-1a version above (header prefix, tokens, global KV, local snapshot),
// stored zero-extended in the uint64 payload_checksum field. ~10x faster
// than the byte-at-a-time FNV loop on multi-GiB payloads.
inline uint64_t compute_ssd_payload_checksum_crc32c(const SsdKvPayload& p) {
    uint32_t c = crc32c_update(0xFFFFFFFFu, &p.hdr, offsetof(SsdKvEntryHeader, payload_checksum));
    if (p.is_delta) c = crc32c_update(c, &p.delta, sizeof(p.delta));
    c = crc32c_update(c, p.tokens.data(), p.tokens.size() * sizeof(int64_t));
    c = crc32c_update(c, p.global_kv_raw.data(), p.global_kv_raw.size());
    c = crc32c_update(c, p.local_snap_raw.data(), p.local_snap_raw.size());
    return static_cast<uint64_t>(c ^ 0xFFFFFFFFu);
}

// Verify a loaded payload against its stored checksum, dispatching on the
// entry header version (1 = FNV-1a, 2 = CRC-32C). Other versions reject.
inline bool verify_ssd_payload_checksum(const SsdKvPayload& p, uint64_t stored) {
    if (p.hdr.version == 1) return compute_ssd_payload_checksum(p) == stored;
    if (p.hdr.version == 2) return compute_ssd_payload_checksum_crc32c(p) == stored;
    return false;
}

// Multi-NVMe striping (--ssd-cache dir0,dir1,...,dirN-1).
// An entry is serialized exactly as the single-dir .wgkv stream (entry header | tokens | global KV |
// local snapshots) and split into K <= N contiguous 4 KiB-aligned stripes. Stripe i of prefix hash H
// lives in dirs[(base(H) + i) % N] as "<H>.<i>.wgks"; small entries (< min stripe bytes) use K = 1, so
// they still spread across disks by hash. All K stripes are written/read concurrently (one thread per
// stripe, pread/pwrite straight from/into the payload vectors, no staging copy).
// Integrity: every stripe carries its own header (magic, fingerprint, prefix hash, per-save nonce,
// offset/length, header checksum) and a 64-bit FNV-1a checksum over that header and its data. Any missing,
// truncated, corrupted or mixed-save stripe makes the load a clean miss. Every stripe header and actual file
// size is checked before a single payload byte is allocated, so a forged header cannot size a buffer.
// Commits (stripe renames + stale-stripe cleanup + eviction) are serialized across threads and processes by
// flock() on "<dir0>/.wg-commit.lock"; the stripe data itself is still written in parallel, outside the lock.
static constexpr size_t kSsdMaxStripeDirs = 64;

struct SsdStripeHeader {
    char magic[8] = {'W', 'G', 'K', 'S', '0', '0', '0', '1'};
    uint32_t version = 2;
    uint32_t stripe_index = 0;
    uint32_t num_stripes = 0;
    uint32_t num_dirs = 0;
    uint64_t model_fingerprint = 0;
    uint64_t prefix_hash = 0;
    uint64_t write_nonce = 0;   // unique per save(): stripes from two different saves never mix
    uint64_t total_bytes = 0;   // serialized entry stream size (sum of all stripe_bytes)
    uint64_t stripe_offset = 0; // offset of this stripe inside the entry stream
    uint64_t stripe_bytes = 0;
    uint64_t header_checksum = 0; // FNV-1a over header bytes before this field (checked before allocating)
    uint64_t stripe_checksum = 0; // FNV-1a over header bytes before this field + stripe data
};

struct SsdCacheStats {
    int num_stripes = 0; // number of configured stripe directories
    uint64_t saves = 0;
    uint64_t loads = 0; // successful loads (cache hits served from SSD)
    uint64_t bytes_written = 0;
    uint64_t bytes_read = 0;
    uint64_t write_ns = 0; // wall time spent in successful saves (I/O + checksum + fsync)
    uint64_t read_ns = 0;  // wall time spent in successful loads
    std::vector<uint64_t> stripe_bytes_written; // per directory
    std::vector<uint64_t> stripe_bytes_read;    // per directory
    double write_gbps() const { return write_ns ? (double)bytes_written / (double)write_ns : 0.0; }
    double read_gbps() const { return read_ns ? (double)bytes_read / (double)read_ns : 0.0; }
};

// Split a --ssd-cache value into directories: comma-separated, whitespace-trimmed, empty entries
// dropped, duplicates (after lexical normalization, ignoring trailing '/') removed, order kept.
inline std::vector<std::string> parse_ssd_cache_dirs(const std::string& spec) {
    std::vector<std::string> out;
    std::vector<std::string> keys;
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        if (comma == std::string::npos) comma = spec.size();
        std::string item = spec.substr(pos, comma - pos);
        size_t b = item.find_first_not_of(" \t\r\n");
        size_t e = item.find_last_not_of(" \t\r\n");
        item = (b == std::string::npos) ? std::string() : item.substr(b, e - b + 1);
        if (!item.empty()) {
            std::string key = std::filesystem::path(item).lexically_normal().string();
#ifdef _WIN32
            while (key.size() > 1 && (key.back() == '/' || key.back() == '\\')) {
                if (key.size() == 3 && key[1] == ':') break; // preserve drive root (e.g. C:\)
                key.pop_back();
            }
#else
            while (key.size() > 1 && key.back() == '/') key.pop_back();
#endif
            if (std::find(keys.begin(), keys.end(), key) == keys.end()) {
                keys.push_back(key);
                out.push_back(item);
            }
        }
        pos = comma + 1;
    }
    return out;
}

class SsdPrefixCacheStore {
    std::string dir_;                // first usable directory (the only one in single-dir mode)
    std::vector<std::string> dirs_;  // all usable stripe directories (size 1 = legacy single-dir mode)
    uint64_t model_fingerprint_ = 0;
    size_t max_bytes_ = 0; // 0 = unlimited
    bool enabled_ = false;
    uint64_t min_stripe_bytes_ = 1ull << 20; // entries smaller than this are not split

    struct Telemetry {
        std::atomic<uint64_t> saves{0}, loads{0}, bytes_written{0}, bytes_read{0}, write_ns{0}, read_ns{0};
        std::atomic<uint64_t> dir_written[kSsdMaxStripeDirs] = {};
        std::atomic<uint64_t> dir_read[kSsdMaxStripeDirs] = {};
    };
    std::shared_ptr<Telemetry> tel_ = std::make_shared<Telemetry>();

    // ---- delta chain registry ------------------------------------------------------------
    // In-memory map prefix_hash -> chain membership, built by scanning the cache dirs at init()
    // (peeking entry headers) and kept current by save()/load()/note_chain_broken(). It powers
    // chain-aware quota eviction (a chain is evicted atomically, never leaving a delta whose base
    // is gone), chain-depth caps for delta export, mtime touches on every hop of a chained import,
    // and orphan GC when a chain probe fails mid-walk.
    struct ChainMember {
        uint32_t num_blocks = 0;  // FULL prefix length L (== hdr.num_blocks of the entry)
        uint32_t base_blocks = 0; // 0 = root (full entry); >0 = delta covering [base_blocks, L)
        uint64_t base_hash = 0;   // chain link: key of the base entry (delta_base_blocks > 0)
    };
    // shared_ptr so the store keeps its implicit copy/move operations (generic_model.hpp
    // reassigns SsdPrefixCacheStore{} to reset a store; a bare std::mutex member would delete them).
    mutable std::shared_ptr<std::mutex> chain_mu_{std::make_shared<std::mutex>()};
    mutable std::map<uint64_t, ChainMember> chain_;

    static uint64_t now_ns() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void count_io(bool write, size_t dir_idx, uint64_t nbytes) const {
        auto& agg = write ? tel_->bytes_written : tel_->bytes_read;
        auto& per = write ? tel_->dir_written[dir_idx] : tel_->dir_read[dir_idx];
        agg.fetch_add(nbytes, std::memory_order_relaxed);
        per.fetch_add(nbytes, std::memory_order_relaxed);
    }

    static std::string hash_hex(uint64_t h) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    }

    std::filesystem::path entry_path(uint64_t prefix_hash) const {
        return std::filesystem::path(dir_) / (hash_hex(prefix_hash) + ".wgkv");
    }

    // ---- multi-directory striping helpers ----
    struct IoSeg {
        uint8_t* p;
        uint64_t n;
    };

    static std::vector<IoSeg> payload_segments(SsdKvPayload& p) {
        std::vector<IoSeg> segs = {
            {reinterpret_cast<uint8_t*>(&p.hdr), (uint64_t)sizeof(SsdKvEntryHeader)},
        };
        if (p.is_delta) {
            segs.push_back({reinterpret_cast<uint8_t*>(&p.delta), (uint64_t)sizeof(SsdKvDeltaHeader)});
        }
        segs.push_back({reinterpret_cast<uint8_t*>(p.tokens.data()),
                        (uint64_t)p.tokens.size() * sizeof(int64_t)});
        segs.push_back({p.global_kv_raw.data(), (uint64_t)p.global_kv_raw.size()});
        segs.push_back({p.local_snap_raw.data(), (uint64_t)p.local_snap_raw.size()});
        return segs;
    }

    // Visit the pieces of entry-stream range [off, off+len) as (ptr, nbytes, offset-within-range).
    template <class Fn>
    static bool for_range(const std::vector<IoSeg>& segs, uint64_t off, uint64_t len, Fn&& fn) {
        uint64_t seg_start = 0, rel = 0;
        for (const auto& s : segs) {
            if (len == 0) break;
            const uint64_t seg_end = seg_start + s.n;
            if (s.n > 0 && off < seg_end) {
                const uint64_t in = off - seg_start;
                const uint64_t take = std::min(s.n - in, len);
                if (!fn(s.p + in, take, rel)) return false;
                off += take;
                len -= take;
                rel += take;
            }
            seg_start = seg_end;
        }
        return len == 0;
    }

    static bool pwrite_all(int fd, const uint8_t* p, uint64_t n, uint64_t off) {
#ifdef _WIN32
        HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (h == INVALID_HANDLE_VALUE) return false;
        while (n > 0) {
            DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(n, 1ull << 30));
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD w = 0;
            if (!WriteFile(h, p, chunk, &w, &ov) || w == 0) return false;
            p += w; n -= w; off += w;
        }
        return true;
#else
        while (n > 0) {
            const size_t chunk = (size_t)std::min<uint64_t>(n, 1ull << 30);
            ssize_t w = ::pwrite(fd, p, chunk, (off_t)off);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            p += w; n -= (uint64_t)w; off += (uint64_t)w;
        }
        return true;
#endif
    }

    static bool pread_all(int fd, uint8_t* p, uint64_t n, uint64_t off) {
#ifdef _WIN32
        HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (h == INVALID_HANDLE_VALUE) return false;
        while (n > 0) {
            DWORD chunk = static_cast<DWORD>(std::min<uint64_t>(n, 1ull << 30));
            OVERLAPPED ov{};
            ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
            ov.OffsetHigh = static_cast<DWORD>(off >> 32);
            DWORD r = 0;
            if (!ReadFile(h, p, chunk, &r, &ov) || r == 0) return false;
            p += r; n -= r; off += r;
        }
        return true;
#else
        while (n > 0) {
            const size_t chunk = (size_t)std::min<uint64_t>(n, 1ull << 30);
            ssize_t r = ::pread(fd, p, chunk, (off_t)off);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false; // error or truncated stripe
            p += r; n -= (uint64_t)r; off += (uint64_t)r;
        }
        return true;
#endif
    }

    static int fsync_fd(int fd) {
#ifdef _WIN32
        return _commit(fd);
#else
        return ::fsync(fd);
#endif
    }

    static int close_file_fd(int fd) {
#ifdef _WIN32
        return _close(fd);
#else
        return ::close(fd);
#endif
    }

    static void touch_fd(int fd) {
#ifdef _WIN32
        HANDLE h = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        if (h != INVALID_HANDLE_VALUE) {
            FILETIME ft{};
            GetSystemTimePreciseAsFileTime(&ft);
            SetFileTime(h, nullptr, &ft, &ft);
        }
#else
        ::futimens(fd, nullptr);
#endif
    }

    static void touch_path(const std::string& path_u8) {
#ifdef _WIN32
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path_u8.c_str(), -1, nullptr, 0);
        if (wlen > 0) {
            std::wstring wpath((size_t)wlen, L'\0');
            MultiByteToWideChar(CP_UTF8, 0, path_u8.c_str(), -1, wpath.data(), wlen);
            wpath.pop_back();
            HANDLE h = CreateFileW(wpath.c_str(), FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                   nullptr, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                BY_HANDLE_FILE_INFORMATION info{};
                if (GetFileInformationByHandle(h, &info) && !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
                    FILETIME ft{};
                    GetSystemTimePreciseAsFileTime(&ft);
                    SetFileTime(h, nullptr, &ft, &ft);
                }
                CloseHandle(h);
            }
        }
#else
        ::utimensat(AT_FDCWD, path_u8.c_str(), nullptr, 0);
#endif
    }

#ifdef _WIN32
    static int open_bin_fd_win32(const std::string& path_u8, int flags, int /*mode*/ = 0600) {
        int wlen = MultiByteToWideChar(CP_UTF8, 0, path_u8.c_str(), -1, nullptr, 0);
        if (wlen <= 0) return -1;
        std::wstring wpath((size_t)wlen, L'\0');
        MultiByteToWideChar(CP_UTF8, 0, path_u8.c_str(), -1, wpath.data(), wlen);
        wpath.pop_back();

        DWORD access = 0;
        if ((flags & O_ACCMODE) == O_RDONLY) {
            access = GENERIC_READ;
        } else if ((flags & O_ACCMODE) == O_WRONLY) {
            access = GENERIC_WRITE;
        } else if ((flags & O_ACCMODE) == O_RDWR) {
            access = GENERIC_READ | GENERIC_WRITE;
        }

        DWORD disposition = OPEN_EXISTING;
        if ((flags & (O_CREAT | O_EXCL)) == (O_CREAT | O_EXCL)) {
            disposition = CREATE_NEW;
        } else if (flags & O_CREAT) {
            disposition = (flags & O_TRUNC) ? CREATE_ALWAYS : OPEN_ALWAYS;
        } else if (flags & O_TRUNC) {
            disposition = TRUNCATE_EXISTING;
        }

        HANDLE h = CreateFileW(
            wpath.c_str(), access,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, disposition,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
            nullptr);
        if (h == INVALID_HANDLE_VALUE) return -1;

        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
            CloseHandle(h);
            return -1;
        }

        int osf_flags = _O_BINARY;
        if ((flags & O_ACCMODE) == O_RDONLY) osf_flags |= _O_RDONLY;
        else if ((flags & O_ACCMODE) == O_WRONLY) osf_flags |= _O_WRONLY;
        else osf_flags |= _O_RDWR;

        int fd = _open_osfhandle(reinterpret_cast<intptr_t>(h), osf_flags);
        if (fd < 0) {
            CloseHandle(h);
            return -1;
        }
        return fd;
    }
#endif

    static int open_bin_fd(const std::string& path, int flags, int mode = 0600) {
#ifdef _WIN32
        return open_bin_fd_win32(path, flags, mode);
#else
        return ::open(path.c_str(), flags, mode);
#endif
    }

    static int proc_pid() {
#ifdef _WIN32
        return _getpid();
#else
        return static_cast<int>(getpid());
#endif
    }

    static uint64_t stripe_header_checksum(const SsdStripeHeader& sh) {
        return fnv1a_64_update(14695981039346656037ULL, &sh, offsetof(SsdStripeHeader, stripe_checksum));
    }

    static uint64_t stripe_header_only_checksum(const SsdStripeHeader& sh) {
        return fnv1a_64_update(14695981039346656037ULL, &sh, offsetof(SsdStripeHeader, header_checksum));
    }

    // Exclusive flock() / LockFileEx() on "<dir>/.wg-commit.lock".
    class CommitLock {
#ifdef _WIN32
        HANDLE h_ = INVALID_HANDLE_VALUE;
    public:
        explicit CommitLock(const std::string& dir) {
            std::wstring wpath = ink::win32::utf8_to_wide(dir + "/.wg-commit.lock");
            if (wpath.empty()) return;
            h_ = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
            if (h_ == INVALID_HANDLE_VALUE) return;
            BY_HANDLE_FILE_INFORMATION info{};
            if (!GetFileInformationByHandle(h_, &info) || (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT)) {
                CloseHandle(h_);
                h_ = INVALID_HANDLE_VALUE;
                return;
            }
            OVERLAPPED ov{};
            if (!LockFileEx(h_, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov)) {
                CloseHandle(h_);
                h_ = INVALID_HANDLE_VALUE;
            }
        }
        ~CommitLock() {
            if (h_ != INVALID_HANDLE_VALUE) {
                OVERLAPPED ov{};
                UnlockFileEx(h_, 0, 1, 0, &ov);
                CloseHandle(h_);
            }
        }
        bool held() const { return h_ != INVALID_HANDLE_VALUE; }
#else
        int fd_ = -1;
    public:
        explicit CommitLock(const std::string& dir) {
            fd_ = ::open((dir + "/.wg-commit.lock").c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
            if (fd_ < 0) return;
            int r;
            do { r = ::flock(fd_, LOCK_EX); } while (r != 0 && errno == EINTR);
            if (r != 0) { ::close(fd_); fd_ = -1; }
        }
        ~CommitLock() { if (fd_ >= 0) ::close(fd_); } // close() releases the lock
        bool held() const { return fd_ >= 0; }
#endif
        CommitLock(const CommitLock&) = delete;
        CommitLock& operator=(const CommitLock&) = delete;
    };

    static uint64_t make_write_nonce() {
        static std::atomic<uint64_t> seq{0};
        uint64_t x = now_ns() ^ ((uint64_t)proc_pid() << 32) ^
                     ((seq.fetch_add(1, std::memory_order_relaxed) + 1) * 0x9E3779B97F4A7C15ULL);
        x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
        return x | 1ull;
    }

    size_t stripe_dir_index(uint64_t prefix_hash, uint64_t stripe) const {
        uint64_t h = prefix_hash;
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        return (size_t)((h % dirs_.size() + stripe) % dirs_.size());
    }

    std::filesystem::path stripe_path(uint64_t prefix_hash, uint64_t stripe) const {
        return std::filesystem::path(dirs_[stripe_dir_index(prefix_hash, stripe)]) /
               (hash_hex(prefix_hash) + "." + std::to_string(stripe) + ".wgks");
    }

    // K stripes of `unit` bytes (4 KiB aligned; last one may be shorter, never empty).
    void stripe_layout(uint64_t total, uint64_t& k, uint64_t& unit) const {
        const uint64_t n = dirs_.size();
        k = std::max<uint64_t>(1, std::min<uint64_t>(n, (total + min_stripe_bytes_ - 1) / min_stripe_bytes_));
        unit = (total + k - 1) / k;
        unit = std::max<uint64_t>(4096, (unit + 4095) & ~4095ull);
        k = std::max<uint64_t>(1, (total + unit - 1) / unit);
    }

    // High-resolution mtime key for LRU eviction. On MinGW/Windows, libstdc++
    // std::filesystem::last_write_time() truncates to 1s via _wstat64, so read
    // NTFS 100ns FILETIME directly via GetFileAttributesExW.
    static int64_t file_mtime_key(const std::filesystem::path& p, bool& ok) {
#ifdef _WIN32
        WIN32_FILE_ATTRIBUTE_DATA fad{};
        if (!GetFileAttributesExW(p.c_str(), GetFileExInfoStandard, &fad)) {
            ok = false;
            return 0;
        }
        ULARGE_INTEGER ui{};
        ui.LowPart = fad.ftLastWriteTime.dwLowDateTime;
        ui.HighPart = fad.ftLastWriteTime.dwHighDateTime;
        ok = true;
        return static_cast<int64_t>(ui.QuadPart);
#else
        std::error_code ec;
        auto mt = std::filesystem::last_write_time(p, ec);
        if (ec) {
            ok = false;
            return 0;
        }
        ok = true;
        return static_cast<int64_t>(mt.time_since_epoch().count());
#endif
    }

    // ---- delta chain registry helpers (all *_locked functions require chain_mu_ held) ----

    // Files that account for / remove member h. Striped entries may occupy stripe indices 0..N-1;
    // higher indices of a smaller save were already unlinked at save time, so removing a missing
    // stripe path is a no-op.
    void member_remove_paths_locked(uint64_t h, std::vector<std::filesystem::path>& out) const {
        if (dirs_.size() > 1) {
            for (size_t j = 0; j < dirs_.size(); ++j) out.push_back(stripe_path(h, j));
        } else {
            out.push_back(entry_path(h));
        }
    }

    void upsert_member_locked(uint64_t h, uint32_t num_blocks, uint32_t base_blocks, uint64_t base_hash) const {
        if (h == 0 || num_blocks == 0) return;
        ChainMember m;
        m.num_blocks = num_blocks;
        m.base_blocks = base_blocks;
        m.base_hash = (base_blocks > 0) ? base_hash : 0;
        chain_[h] = m;
    }

    // Walk the chain up to its root. Depth = number of members (1 = root). -1 = unknown member or
    // a chain whose base link is not registered (broken chain).
    int chain_depth_locked(uint64_t h) const {
        uint64_t cur = h;
        int depth = 0;
        for (int steps = 0; steps <= 64; ++steps) {
            auto it = chain_.find(cur);
            if (it == chain_.end()) return -1;
            ++depth;
            if (it->second.base_blocks == 0) return depth;
            cur = it->second.base_hash;
        }
        return -1; // cycle guard
    }

    // Chain root key for eviction grouping. Unregistered entries are singletons; if the walk stops
    // at a missing member, that missing key becomes the group key, which keeps every broken-upward
    // member grouped (and evicted) together.
    uint64_t chain_root_locked(uint64_t h) const {
        if (h == 0) return 0;
        uint64_t cur = h;
        for (int steps = 0; steps <= 64; ++steps) {
            auto it = chain_.find(cur);
            if (it == chain_.end()) return cur;
            if (it->second.base_blocks == 0) return cur;
            cur = it->second.base_hash;
        }
        return cur;
    }

    // Orphan GC of a broken chain: unlink the entry at `hole` (the missing or corrupt hop) plus
    // every registered member whose chain references a removed member (all transitive referrers).
    // Members BELOW the hole are untouched: their chains never pass through it.
    void gc_chain_broken_locked(uint64_t hole, std::vector<std::filesystem::path>& to_remove) const {
        std::vector<uint64_t> stack{hole};
        std::vector<uint64_t> removed;
        while (!stack.empty()) {
            const uint64_t h = stack.back();
            stack.pop_back();
            if (std::find(removed.begin(), removed.end(), h) != removed.end()) continue;
            removed.push_back(h);
            member_remove_paths_locked(h, to_remove);
            chain_.erase(h);
            for (const auto& kv : chain_) {
                if (kv.second.base_blocks > 0 &&
                    std::find(removed.begin(), removed.end(), kv.second.base_hash) != removed.end()) {
                    stack.push_back(kv.first);
                }
            }
        }
    }

    // Files to mtime-touch for every hop of the chain containing h (stops at the root or at the
    // first unregistered hop). Striped entries: stripe 0 carries the group mtime used by eviction.
    void collect_chain_touch_locked(uint64_t h, std::vector<std::filesystem::path>& out) const {
        uint64_t cur = h;
        for (int steps = 0; steps <= 64; ++steps) {
            out.push_back(dirs_.size() > 1 ? stripe_path(cur, 0) : entry_path(cur));
            auto it = chain_.find(cur);
            if (it == chain_.end() || it->second.base_blocks == 0) break;
            cur = it->second.base_hash;
        }
    }

    // Read entry header (+ delta extension when magic == "WGKV0002") from a single-dir .wgkv.
    bool read_head_single(const std::filesystem::path& path, SsdKvEntryHeader& eh,
                          SsdKvDeltaHeader& dh, bool& is_delta) const {
        is_delta = false;
        dh = SsdKvDeltaHeader{};
        const int fd = open_bin_fd(path.string(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0);
        if (fd < 0) return false;
        bool ok = pread_all(fd, reinterpret_cast<uint8_t*>(&eh), sizeof(eh), 0);
        if (ok) {
            if (std::memcmp(eh.magic, "WGKV0002", 8) == 0) {
                is_delta = true;
                ok = (eh.version == 2) &&
                     pread_all(fd, reinterpret_cast<uint8_t*>(&dh), sizeof(dh), sizeof(eh));
            } else {
                ok = std::memcmp(eh.magic, "WGKV0001", 8) == 0 && (eh.version == 1 || eh.version == 2);
            }
        }
        close_file_fd(fd);
        if (!ok || eh.num_blocks == 0 || eh.model_fingerprint != model_fingerprint_) return false;
        if (is_delta && (dh.delta_base_blocks == 0 || dh.delta_base_blocks >= eh.num_blocks ||
                         dh.base_prefix_hash == 0)) {
            return false;
        }
        return true;
    }

    // Same for a striped entry: stripe 0 carries the entry header right after the stripe header.
    bool read_head_striped(uint64_t h, SsdKvEntryHeader& eh, SsdKvDeltaHeader& dh, bool& is_delta) const {
        is_delta = false;
        dh = SsdKvDeltaHeader{};
        const int fd = open_bin_fd(stripe_path(h, 0).string(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0);
        if (fd < 0) return false;
        SsdStripeHeader sh{};
        bool ok = pread_all(fd, reinterpret_cast<uint8_t*>(&sh), sizeof(sh), 0) &&
                  std::memcmp(sh.magic, "WGKS0001", 8) == 0 && sh.version == 2 &&
                  sh.stripe_index == 0 && sh.prefix_hash == h &&
                  sh.model_fingerprint == model_fingerprint_ &&
                  sh.header_checksum == stripe_header_only_checksum(sh) &&
                  sh.stripe_bytes >= sizeof(SsdKvEntryHeader);
        if (ok) {
            ok = pread_all(fd, reinterpret_cast<uint8_t*>(&eh), sizeof(eh), sizeof(SsdStripeHeader));
        }
        if (ok && std::memcmp(eh.magic, "WGKV0002", 8) == 0) {
            is_delta = true;
            ok = (eh.version == 2) &&
                 (sh.stripe_bytes >= sizeof(SsdKvEntryHeader) + sizeof(SsdKvDeltaHeader)) &&
                 pread_all(fd, reinterpret_cast<uint8_t*>(&dh), sizeof(dh),
                           sizeof(SsdStripeHeader) + sizeof(SsdKvEntryHeader));
        } else if (ok) {
            ok = std::memcmp(eh.magic, "WGKV0001", 8) == 0 && (eh.version == 1 || eh.version == 2);
        }
        close_file_fd(fd);
        if (!ok || eh.num_blocks == 0 || eh.model_fingerprint != model_fingerprint_) return false;
        if (is_delta && (dh.delta_base_blocks == 0 || dh.delta_base_blocks >= eh.num_blocks ||
                         dh.base_prefix_hash == 0)) {
            return false;
        }
        return true;
    }

    // (Re)build the chain registry by scanning the cache dirs and peeking entry headers; then GC
    // any delta member whose base entry is not present on disk (chain with a hole: never loadable).
    void register_chain_from_payload_(const SsdKvPayload& p, uint64_t h) const {
        const uint32_t base = p.is_delta ? p.delta.delta_base_blocks : 0u;
        const uint64_t bhash = p.is_delta ? p.delta.base_prefix_hash : 0ull;
        {
            std::lock_guard<std::mutex> lk(*chain_mu_);
            upsert_member_locked(h, p.hdr.num_blocks, base, bhash);
        }
        if (base > 0) touch_chain(bhash);  // a delta save refreshes every base hop's LRU mtime
    }

    void scan_chain_registry() const {
        namespace fs = std::filesystem;
        std::lock_guard<std::mutex> lk(*chain_mu_);
        chain_.clear();
        std::error_code ec;
        if (dirs_.size() == 1) {
            for (const auto& de : fs::directory_iterator(dir_, ec)) {
                if (ec) { ec.clear(); continue; }
                if (!de.is_regular_file(ec) || de.path().extension() != ".wgkv") continue;
                const uint64_t h = std::strtoull(de.path().stem().string().c_str(), nullptr, 16);
                if (h == 0) continue;
                SsdKvEntryHeader eh{};
                SsdKvDeltaHeader dh{};
                bool is_delta = false;
                if (!read_head_single(de.path(), eh, dh, is_delta)) continue;
                upsert_member_locked(h, eh.num_blocks, is_delta ? dh.delta_base_blocks : 0u,
                                     is_delta ? dh.base_prefix_hash : 0u);
            }
        } else {
            for (const auto& d : dirs_) {
                for (const auto& de : fs::directory_iterator(d, ec)) {
                    if (ec) { ec.clear(); continue; }
                    if (!de.is_regular_file(ec) || de.path().extension() != ".wgks") continue;
                    const std::string stem = de.path().stem().string(); // "<hash>.<i>"
                    const size_t dot = stem.find('.');
                    if (dot == std::string::npos) continue;
                    if (std::strtoul(stem.c_str() + dot + 1, nullptr, 10) != 0u) continue; // stripe 0 only
                    const uint64_t h = std::strtoull(stem.substr(0, dot).c_str(), nullptr, 16);
                    if (h == 0) continue;
                    SsdKvEntryHeader eh{};
                    SsdKvDeltaHeader dh{};
                    bool is_delta = false;
                    if (!read_head_striped(h, eh, dh, is_delta)) continue;
                    upsert_member_locked(h, eh.num_blocks, is_delta ? dh.delta_base_blocks : 0u,
                                         is_delta ? dh.base_prefix_hash : 0u);
                }
            }
        }
        std::vector<uint64_t> holes;
        for (const auto& kv : chain_) {
            if (kv.second.base_blocks > 0 && chain_.find(kv.second.base_hash) == chain_.end()) {
                holes.push_back(kv.second.base_hash);
            }
        }
        if (!holes.empty()) {
            std::vector<fs::path> to_remove;
            for (const uint64_t hole : holes) gc_chain_broken_locked(hole, to_remove);
            for (const auto& p : to_remove) {
                std::error_code ec2;
                fs::remove(p, ec2);
            }
        }
    }

    void enforce_quota_striped(uint64_t keep_hash = 0) const {
        namespace fs = std::filesystem;
        struct Group {
            uint64_t size = 0;
            int64_t mtime = 0;
            std::vector<fs::path> files;
        };
        // All stripes of one prefix hash are accounted and evicted together (never a half entry).
        std::map<std::string, Group> groups;
        uint64_t total = 0;
        for (const auto& d : dirs_) {
            std::error_code ec;
            for (const auto& de : fs::directory_iterator(d, ec)) {
                if (!de.is_regular_file(ec)) continue;
                if (de.path().extension() != ".wgks") continue;
                const std::string stem = de.path().stem().string(); // "<hash>.<i>"
                const uint64_t sz = (uint64_t)de.file_size(ec);
                if (ec) continue;
                bool mt_ok = false;
                const int64_t mt = file_mtime_key(de.path(), mt_ok);
                if (!mt_ok) continue;
                Group& g = groups[stem.substr(0, stem.find('.'))];
                if (g.files.empty() || mt > g.mtime) g.mtime = mt;
                g.size += sz;
                g.files.push_back(de.path());
                total += sz;
            }
        }
        if (total <= max_bytes_) return;
        // Chain-aware eviction: whole root+delta chains go together, so quota eviction never leaves
        // a delta whose base entry was evicted (which would turn a resume into a chain-probe miss).
        // Unregistered entries (foreign/legacy files) form singleton chains. Chains sort by their
        // newest member mtime; the chain containing keep_hash is protected as a unit.
        struct ChainGroup {
            std::vector<const Group*> members;
            uint64_t size = 0;
            int64_t mtime = 0;
        };
        std::map<uint64_t, ChainGroup> chains;
        uint64_t keep_root = 0;
        {
            std::lock_guard<std::mutex> lk(*chain_mu_);
            for (const auto& kv : groups) {
                const uint64_t stem_hash = std::strtoull(kv.first.c_str(), nullptr, 16);
                const uint64_t root = chain_root_locked(stem_hash);
                ChainGroup& c = chains[root];
                c.members.push_back(&kv.second);
                c.size += kv.second.size;
                if (c.members.size() == 1 || kv.second.mtime > c.mtime) c.mtime = kv.second.mtime;
            }
            if (keep_hash) keep_root = chain_root_locked(keep_hash);
        }
        std::vector<std::pair<uint64_t, const ChainGroup*>> order;
        order.reserve(chains.size());
        for (const auto& kv : chains) order.push_back({kv.first, &kv.second});
        std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
            const bool a_keep = (keep_root != 0 && a.first == keep_root);
            const bool b_keep = (keep_root != 0 && b.first == keep_root);
            if (a_keep != b_keep) return !a_keep;
            return a.second->mtime < b.second->mtime;
        });
        for (const auto& item : order) {
            const ChainGroup* c = item.second;
            if (total <= max_bytes_) break;
            for (const Group* g : c->members) {
                for (const auto& f : g->files) {
                    std::error_code ec;
                    fs::remove(f, ec);
                }
            }
            total = (total > c->size) ? (total - c->size) : 0;
        }
    }

    void enforce_quota(uint64_t keep_hash = 0) const {
        if (!enabled_ || max_bytes_ == 0) return;
        if (dirs_.size() > 1) {
            enforce_quota_striped(keep_hash);
            return;
        }
        namespace fs = std::filesystem;
        std::error_code ec;
        struct FileItem {
            fs::path path;
            size_t size;
            int64_t mtime;
            uint64_t hash;
        };
        std::vector<FileItem> files;
        size_t total = 0;
        for (const auto& de : fs::directory_iterator(dir_, ec)) {
            if (!de.is_regular_file(ec)) continue;
            if (de.path().extension() != ".wgkv") continue;
            size_t sz = (size_t)de.file_size(ec);
            if (ec) continue;
            bool mt_ok = false;
            int64_t mt = file_mtime_key(de.path(), mt_ok);
            if (mt_ok) {
                const std::string stem = de.path().stem().string(); // 16-hex-char entry key
                files.push_back({de.path(), sz, mt, std::strtoull(stem.c_str(), nullptr, 16)});
                total += sz;
            }
        }
        if (total <= max_bytes_) return;
        // Chain-aware eviction (mirrors enforce_quota_striped): a root+delta chain evicts as a unit;
        // chains sort by their newest member's mtime; the chain containing keep_hash is protected.
        struct ChainGroup {
            std::vector<size_t> idx;
            size_t size = 0;
            int64_t mtime = 0;
        };
        std::map<uint64_t, ChainGroup> chains;
        uint64_t keep_root = 0;
        {
            std::lock_guard<std::mutex> lk(*chain_mu_);
            for (size_t i = 0; i < files.size(); ++i) {
                const uint64_t root = chain_root_locked(files[i].hash);
                ChainGroup& c = chains[root];
                c.idx.push_back(i);
                c.size += files[i].size;
                if (c.idx.size() == 1 || files[i].mtime > c.mtime) c.mtime = files[i].mtime;
            }
            if (keep_hash) keep_root = chain_root_locked(keep_hash);
        }
        std::vector<std::pair<uint64_t, const ChainGroup*>> order;
        order.reserve(chains.size());
        for (const auto& kv : chains) order.push_back({kv.first, &kv.second});
        std::sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
            const bool a_keep = (keep_root != 0 && a.first == keep_root);
            const bool b_keep = (keep_root != 0 && b.first == keep_root);
            if (a_keep != b_keep) return !a_keep;
            return a.second->mtime < b.second->mtime;
        });
        for (const auto& item : order) {
            const ChainGroup* c = item.second;
            if (total <= max_bytes_) break;
            bool removed_any = false;
            for (size_t i : c->idx) {
                fs::remove(files[i].path, ec);
                if (!ec) {
                    total = (total > files[i].size) ? (total - files[i].size) : 0;
                    removed_any = true;
                }
            }
            if (!removed_any) total = (total > c->size) ? (total - c->size) : 0;
        }
    }

public:
    SsdPrefixCacheStore() = default;

    // cache_dir: one directory (legacy) or "dir0,dir1,..." to stripe entries across several NVMe mounts.
    // Total quota (max_gb) covers all stripe directories combined.
    void init(const std::string& cache_dir, uint64_t model_fingerprint, double max_gb = 8.0) {
        model_fingerprint_ = model_fingerprint;
        max_bytes_ = (max_gb > 0.0) ? static_cast<size_t>(max_gb * 1024.0 * 1024.0 * 1024.0) : 0;
        tel_ = std::make_shared<Telemetry>();
        dir_.clear();
        dirs_.clear();
        enabled_ = false;
        if (cache_dir.empty()) return;

        namespace fs = std::filesystem;
        std::error_code ec;
        std::vector<std::string> cand;
        // No comma, or an existing directory whose name contains commas: exact legacy single-dir path.
        if (cache_dir.find(',') == std::string::npos || fs::is_directory(cache_dir, ec)) {
            cand.push_back(cache_dir);
        } else {
            cand = parse_ssd_cache_dirs(cache_dir);
        }
        if (cand.size() > kSsdMaxStripeDirs) {
            fprintf(stderr, "[warpgrid-ssd] %zu cache dirs given; using the first %zu\n",
                    cand.size(), kSsdMaxStripeDirs);
            cand.resize(kSsdMaxStripeDirs);
        }
        std::vector<std::string> canon;
        for (const auto& d : cand) {
            ec.clear();
            fs::create_directories(d, ec);
            if (ec) {
                fprintf(stderr, "[warpgrid-ssd] Failed to create cache dir %s: %s\n", d.c_str(), ec.message().c_str());
                continue;
            }
            fs::path c = fs::weakly_canonical(d, ec);
            const std::string key = ec ? d : c.string();
            if (std::find(canon.begin(), canon.end(), key) != canon.end()) {
                fprintf(stderr, "[warpgrid-ssd] Ignoring duplicate cache dir %s\n", d.c_str());
                continue;
            }
            canon.push_back(key);
            // Restrict cache directory permissions to owner-only (protects cached prompt tokens).
#ifndef _WIN32
            ::chmod(d.c_str(), 0700);
#endif
            dirs_.push_back(d);
        }
        if (dirs_.empty()) return;
        if (cand.size() > 1 && dirs_.size() < cand.size()) {
            fprintf(stderr, "[warpgrid-ssd] Using %zu of %zu stripe dirs\n", dirs_.size(), cand.size());
        }
        dir_ = dirs_[0];
        enabled_ = true;
        scan_chain_registry();
    }

    bool enabled() const { return enabled_; }
    uint64_t model_fingerprint() const { return model_fingerprint_; }
    const std::string& dir() const { return dir_; }
    const std::vector<std::string>& dirs() const { return dirs_; }
    int num_stripes() const { return (int)dirs_.size(); }
    // Entries smaller than this stay in one stripe (placed by hash); larger ones split across up to N dirs.
    void set_min_stripe_bytes(uint64_t b) { min_stripe_bytes_ = std::max<uint64_t>(4096, b); }

    SsdCacheStats stats() const {
        SsdCacheStats s;
        s.num_stripes = num_stripes();
        s.saves = tel_->saves.load(std::memory_order_relaxed);
        s.loads = tel_->loads.load(std::memory_order_relaxed);
        s.bytes_written = tel_->bytes_written.load(std::memory_order_relaxed);
        s.bytes_read = tel_->bytes_read.load(std::memory_order_relaxed);
        s.write_ns = tel_->write_ns.load(std::memory_order_relaxed);
        s.read_ns = tel_->read_ns.load(std::memory_order_relaxed);
        for (size_t i = 0; i < dirs_.size(); ++i) {
            s.stripe_bytes_written.push_back(tel_->dir_written[i].load(std::memory_order_relaxed));
            s.stripe_bytes_read.push_back(tel_->dir_read[i].load(std::memory_order_relaxed));
        }
        return s;
    }

    static uint64_t hash_prefix_tokens(const std::vector<int64_t>& tokens, int num_blocks) {
        uint64_t h = 0;
        for (int b = 0; b < num_blocks; ++b) {
            h = hash_kv_block(h, tokens.data() + (size_t)b * kKvBlockSize, kKvBlockSize);
        }
        return h;
    }

    // Atomic save to NVMe SSD (write tmp -> flush/fsync -> rename).
    bool save(SsdKvPayload payload) const {
        if (!enabled_ || payload.hdr.num_blocks == 0) return false;
        if (payload.is_delta) return false;  // delta payloads must use the explicit-key overload
        if (payload.tokens.size() != (size_t)payload.hdr.num_blocks * kKvBlockSize) return false;
        return save_impl(std::move(payload), 0, false);
    }

    // Delta save with an explicit key. A delta payload's token column covers only suffix blocks,
    // so the store MUST NOT derive the key from it: the caller passes prefix_hash = the full-prefix
    // key, base_blocks = B and base_hash = hash_prefix_tokens(full_tokens, B).
    //   base_blocks == 0: full entry (root) written under the given key; tokens column must be the
    //                     complete L*64 prefix (same as save()).
    //   base_blocks >  0: WGKV0002 delta entry covering blocks [B, num_blocks): suffix-only tokens
    //                     and global KV columns, full local snapshot; chained under base_hash.
    bool save(SsdKvPayload payload, uint64_t prefix_hash, uint32_t base_blocks, uint64_t base_hash) const {
        if (!enabled_ || payload.hdr.num_blocks == 0 || prefix_hash == 0) return false;
        const uint32_t nb = payload.hdr.num_blocks;
        if (base_blocks == 0) {
            if (payload.is_delta || payload.tokens.size() != (size_t)nb * kKvBlockSize) return false;
        } else {
            if (base_blocks >= nb || base_hash == 0) return false;
            if (payload.tokens.size() != (size_t)(nb - base_blocks) * kKvBlockSize) return false;
            payload.is_delta = true;
            payload.delta.delta_base_blocks = base_blocks;
            payload.delta.reserved = 0;
            payload.delta.base_prefix_hash = base_hash;
            std::memcpy(payload.hdr.magic, "WGKV0002", sizeof(payload.hdr.magic));
            payload.hdr.version = 2;  // delta format implies the CRC-32C checksum
        }
        return save_impl(std::move(payload), prefix_hash, true);
    }

    // Shared write path (see the two save() entry points).
    bool save_impl(SsdKvPayload payload, uint64_t explicit_hash, bool explicit_key) const {
        const uint64_t t0 = now_ns();

        payload.hdr.version = 2;  // CRC-32C payload checksum (v1 files keep FNV-1a)
        payload.hdr.kv_block_size = kKvBlockSize;
        payload.hdr.model_fingerprint = model_fingerprint_;
        payload.hdr.prefix_hash = explicit_key
            ? explicit_hash
            : hash_prefix_tokens(payload.tokens, (int)payload.hdr.num_blocks);
        payload.hdr.global_kv_bytes = payload.global_kv_raw.size();
        payload.hdr.local_snap_bytes = payload.local_snap_raw.size();
        if (dirs_.size() > 1) {
            // Register before the save: enforce_quota() inside save_striped() must see this entry's
            // chain so a quota pass never evicts the base of the delta being written. Roll the
            // registration back if the write fails.
            register_chain_from_payload_(payload, payload.hdr.prefix_hash);
            if (!save_striped(payload, t0)) {
                std::lock_guard<std::mutex> lk(*chain_mu_);
                chain_.erase(payload.hdr.prefix_hash);
                return false;
            }
            return true;
        }
        payload.hdr.payload_checksum = compute_ssd_payload_checksum_crc32c(payload);

        namespace fs = std::filesystem;
        fs::path final_path = entry_path(payload.hdr.prefix_hash);
        static std::atomic<uint64_t> tmp_seq{0};
        uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
        uint64_t ns = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
        fs::path tmp_path = final_path;
        tmp_path += ".tmp." + std::to_string(proc_pid()) + "." + std::to_string(seq) + "." + std::to_string(ns);

        // O_CREAT | O_EXCL | O_NOFOLLOW + mode 0600: prevents symlink clobber and restricts prompt data to owner.
        int fd = open_bin_fd(tmp_path.string(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd < 0) return false;
#ifdef _WIN32
        FILE* fp = _fdopen(fd, "wb");
#else
        FILE* fp = ::fdopen(fd, "wb");
#endif
        if (!fp) {
            close_file_fd(fd);
            std::error_code ec;
            fs::remove(tmp_path, ec);
            return false;
        }
        bool ok = true;
        ok = ok && (std::fwrite(&payload.hdr, sizeof(payload.hdr), 1, fp) == 1);
        if (ok && payload.is_delta) {
            ok = (std::fwrite(&payload.delta, sizeof(payload.delta), 1, fp) == 1);
        }
        if (ok && !payload.tokens.empty()) {
            ok = (std::fwrite(payload.tokens.data(), sizeof(int64_t), payload.tokens.size(), fp) == payload.tokens.size());
        }
        if (ok && !payload.global_kv_raw.empty()) {
            ok = (std::fwrite(payload.global_kv_raw.data(), 1, payload.global_kv_raw.size(), fp) == payload.global_kv_raw.size());
        }
        if (ok && !payload.local_snap_raw.empty()) {
            ok = (std::fwrite(payload.local_snap_raw.data(), 1, payload.local_snap_raw.size(), fp) == payload.local_snap_raw.size());
        }
        if (ok) {
#ifdef _WIN32
            ok = (std::fflush(fp) == 0) && (fsync_fd(_fileno(fp)) == 0);
#else
            ok = (std::fflush(fp) == 0) && (fsync_fd(fileno(fp)) == 0);
#endif
        }
        if (std::fclose(fp) != 0) ok = false;
        if (!ok) {
            std::error_code ec;
            fs::remove(tmp_path, ec);
            return false;
        }
        std::error_code ec;
        fs::rename(tmp_path, final_path, ec);
        if (ec) {
            fs::remove(tmp_path, ec);
            return false;
        }
#ifndef _WIN32
        // Fsync parent directory so the renamed entry is durable across power loss.
        int dfd = ::open(dir_.c_str(), O_RDONLY | O_DIRECTORY);
        if (dfd >= 0) {
            int r = ::fsync(dfd);
            ::close(dfd);
            if (r != 0) return false;
        }
#endif
        register_chain_from_payload_(payload, payload.hdr.prefix_hash);
        enforce_quota(payload.hdr.prefix_hash);
        count_io(true, 0, sizeof(payload.hdr) + (payload.is_delta ? sizeof(payload.delta) : 0) +
                              payload.tokens.size() * sizeof(int64_t) +
                              payload.global_kv_raw.size() + payload.local_snap_raw.size());
        tel_->saves.fetch_add(1, std::memory_order_relaxed);
        tel_->write_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        return true;
    }

    // Find and load the longest matching prefix block-chain on SSD strictly < tokens.size().
    bool load_longest_match(const std::vector<int64_t>& prompt_tokens, SsdKvPayload& out) const {
        if (!enabled_ || prompt_tokens.size() <= (size_t)kKvBlockSize) return false;
        int max_blocks = (int)((prompt_tokens.size() - 1) / kKvBlockSize);
        if (max_blocks <= 0) return false;

        std::vector<uint64_t> block_hashes((size_t)max_blocks);
        uint64_t h = 0;
        for (int b = 0; b < max_blocks; ++b) {
            h = hash_kv_block(h, prompt_tokens.data() + (size_t)b * kKvBlockSize, kKvBlockSize);
            block_hashes[(size_t)b] = h;
        }

        // Search from longest matching block prefix down to 1 block.
        const bool striped = dirs_.size() > 1;
        for (int b = max_blocks; b >= 1; --b) {
            const uint64_t bh = block_hashes[(size_t)(b - 1)];
            auto path = striped ? stripe_path(bh, 0) : entry_path(bh);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec)) continue;
            const uint64_t t0 = now_ns();
            if (striped ? load_striped(bh, prompt_tokens, b, out) : load_exact_file(path, prompt_tokens, b, out)) {
                tel_->loads.fetch_add(1, std::memory_order_relaxed);
                tel_->read_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    bool load_exact_prefix(const std::vector<int64_t>& exact_tokens, int num_blocks, SsdKvPayload& out) const {
        if (!enabled_ || num_blocks <= 0) return false;
        const size_t need = static_cast<size_t>(num_blocks) * static_cast<size_t>(kKvBlockSize);
        if (exact_tokens.size() < need) return false;
        const uint64_t bh = hash_prefix_tokens(exact_tokens, num_blocks);
        const bool striped = dirs_.size() > 1;
        auto path = striped ? stripe_path(bh, 0) : entry_path(bh);
        std::error_code ec;
        if (!std::filesystem::is_regular_file(path, ec)) return false;
        const uint64_t t0 = now_ns();
        if (striped ? load_striped(bh, exact_tokens, num_blocks, out) : load_exact_file(path, exact_tokens, num_blocks, out)) {
            tel_->loads.fetch_add(1, std::memory_order_relaxed);
            tel_->read_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
            return true;
        }
        return false;
    }

    // ---- delta chain public API (NemoChonk Tier-3 incremental checkpoints) --------------

    // True when a cache entry (full root OR delta) for this exact prefix hash exists on disk.
    // Cheap stat only: callers (e.g. export dedup) must not assume loadability.
    bool has_prefix_entry(uint64_t prefix_hash) const {
        if (!enabled_ || prefix_hash == 0) return false;
        std::error_code ec;
        const auto path = (dirs_.size() > 1) ? stripe_path(prefix_hash, 0) : entry_path(prefix_hash);
        return std::filesystem::is_regular_file(path, ec);
    }

    // Header-only probe result for a chain member.
    struct EntryPeek {
        bool delta = false;
        uint32_t num_blocks = 0;       // FULL prefix length L (key length, both kinds)
        uint32_t base_blocks = 0;      // delta payload covers blocks [base_blocks, L); 0 = root
        uint64_t base_prefix_hash = 0; // chain link (delta only)
        uint32_t flags = 0;            // entry header flags (V1/V2/MTP dispatch without body read)
        int depth = -1;                // members up to the root (1 = root); -1 = unknown/broken
    };

    // Peek a chain member's header (entry header + delta extension): one small pread pair, no body
    // I/O. Registers/refreshes the chain member and reports the chain depth up to the root.
    bool peek_entry(uint64_t prefix_hash, EntryPeek& out) const {
        if (!enabled_ || prefix_hash == 0) return false;
        std::lock_guard<std::mutex> lk(*chain_mu_);
        return peek_entry_locked(prefix_hash, out);
    }

    // Header + TOKEN-column peek (still no KV body read): additionally preads the entry's token
    // column and compares it against the caller's full token vector at [base_blocks*L, L). Chain
    // importers run this per hop to validate every hop cheaply BEFORE committing to any body load.
    // Single-dir mode: full column compare. Striped mode: compare while the column stays inside
    // stripe 0, defer the rest to the checksum-verified body load.
    bool peek_entry(uint64_t prefix_hash, EntryPeek& out,
                    const std::vector<int64_t>& full_tokens) const {
        if (!enabled_ || prefix_hash == 0) return false;
        std::lock_guard<std::mutex> lk(*chain_mu_);
        if (!peek_entry_locked(prefix_hash, out)) return false;
        return verify_tokens_locked(prefix_hash, out, full_tokens);
    }

    // Chain depth of a registered member (1 = root, N = N-member chain). -1 = unknown or broken.
    int chain_depth(uint64_t prefix_hash) const {
        std::lock_guard<std::mutex> lk(*chain_mu_);
        return chain_depth_locked(prefix_hash);
    }

    // Refresh mtime for every hop of the chain containing prefix_hash, so quota eviction is LRU
    // across the whole chain, not FIFO per file.
    void touch_chain(uint64_t prefix_hash) const {
        if (!enabled_ || prefix_hash == 0) return;
        std::vector<std::filesystem::path> paths;
        {
            std::lock_guard<std::mutex> lk(*chain_mu_);
            collect_chain_touch_locked(prefix_hash, paths);
        }
        for (const auto& p : paths) touch_path(p.string());
    }

    // Orphan GC: a chain probe failed at `hash` (missing or corrupt hop). Unlink that entry and
    // every member whose chain references it (they can never import); members BELOW the hole and
    // unrelated chains are untouched. Called by importers on hop-load failure.
    void note_chain_broken(uint64_t hash) const {
        if (!enabled_ || hash == 0) return;
        std::vector<std::filesystem::path> to_remove;
        {
            std::lock_guard<std::mutex> lk(*chain_mu_);
            gc_chain_broken_locked(hash, to_remove);
        }
        std::error_code ec;
        for (const auto& p : to_remove) {
            ec.clear();
            std::filesystem::remove(p, ec);
        }
    }

    // Chain members currently registered in memory (tests / telemetry).
    size_t chain_entry_count() const {
        std::lock_guard<std::mutex> lk(*chain_mu_);
        return chain_.size();
    }

private:
    // Parallel striped save: K stripe tmp files written concurrently (pwrite + fsync), then renamed.
    // Any stripe failure (e.g. ENOSPC on one NVMe) removes every tmp/renamed stripe of this save.
    bool save_striped(SsdKvPayload& payload, uint64_t t0) const {
        namespace fs = std::filesystem;
        const uint64_t h = payload.hdr.prefix_hash;
        payload.hdr.payload_checksum = 0; // striped entries are covered by per-stripe checksums
        const std::vector<IoSeg> segs = payload_segments(payload);
        uint64_t total = 0;
        for (const auto& s : segs) total += s.n;
        uint64_t k = 1, unit = total;
        stripe_layout(total, k, unit);
        const uint64_t nonce = make_write_nonce();

        static std::atomic<uint64_t> tmp_seq{0};
        const std::string tmp_suffix = ".tmp." + std::to_string(proc_pid()) + "." +
                                       std::to_string(tmp_seq.fetch_add(1, std::memory_order_relaxed)) + "." +
                                       std::to_string(t0);
        std::vector<fs::path> finals(k), tmps(k);
        std::vector<char> ok(k, 0);
        for (uint64_t i = 0; i < k; ++i) {
            finals[i] = stripe_path(h, i);
            tmps[i] = finals[i];
            tmps[i] += tmp_suffix;
        }

        auto write_one = [&](uint64_t i) {
            SsdStripeHeader sh;
            sh.stripe_index = (uint32_t)i;
            sh.num_stripes = (uint32_t)k;
            sh.num_dirs = (uint32_t)dirs_.size();
            sh.model_fingerprint = model_fingerprint_;
            sh.prefix_hash = h;
            sh.write_nonce = nonce;
            sh.total_bytes = total;
            sh.stripe_offset = i * unit;
            sh.stripe_bytes = std::min(unit, total - sh.stripe_offset);
            sh.header_checksum = stripe_header_only_checksum(sh);
            uint64_t csum = stripe_header_checksum(sh);
            int fd = open_bin_fd(tmps[i].string(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
            if (fd < 0) return;
            bool good = for_range(segs, sh.stripe_offset, sh.stripe_bytes,
                                  [&](const uint8_t* p, uint64_t n, uint64_t rel) {
                                      csum = fnv1a_64_update(csum, p, (size_t)n);
                                      return pwrite_all(fd, p, n, sizeof(SsdStripeHeader) + rel);
                                  });
            sh.stripe_checksum = csum;
            good = good && pwrite_all(fd, reinterpret_cast<const uint8_t*>(&sh), sizeof(sh), 0);
            good = good && (fsync_fd(fd) == 0);
            if (close_file_fd(fd) != 0) good = false;
            ok[i] = good ? 1 : 0;
        };

        std::vector<std::thread> workers;
        workers.reserve((size_t)k);
        for (uint64_t i = 1; i < k; ++i) {
            try {
                workers.emplace_back(write_one, i);
            } catch (...) {
                write_one(i); // thread creation failed: degrade to inline I/O
            }
        }
        write_one(0);
        for (auto& t : workers) t.join();

        auto remove_tmps = [&] {
            for (const auto& t : tmps) {
                std::error_code ec;
                fs::remove(t, ec);
            }
        };
        for (uint64_t i = 0; i < k; ++i) {
            if (!ok[i]) {
                remove_tmps(); // nothing renamed yet: an older entry of this prefix stays intact
                return false;
            }
        }
        // Commit under the store-wide lock so two saves of the same prefix (any thread or process) never
        // interleave their renames into a mixed-nonce, permanently unloadable entry.
        const CommitLock lock(dirs_[0]);
        if (!lock.held()) {
            remove_tmps();
            return false;
        }
        auto unlink_file_only = [](const fs::path& p) {
#ifdef _WIN32
            ::DeleteFileW(p.c_str());
#else
            ::unlink(p.c_str());
#endif
        };
        for (uint64_t i = 0; i < k; ++i) {
            std::error_code ec;
            fs::rename(tmps[i], finals[i], ec);
            if (ec) {
                // Partial commit: drop every stripe index of this prefix (just renamed, older or stale) and
                // the remaining temps, so no half entry, orphan stripe or quota drift is left behind.
                // unlink_file_only() never removes a directory squatting on a stripe path.
                for (uint64_t j = 0; j < dirs_.size(); ++j) unlink_file_only(stripe_path(h, j));
                remove_tmps();
                return false;
            }
        }
        // Drop higher-index stripes left by an older, larger save of the same prefix (keeps quota exact).
        for (uint64_t i = k; i < dirs_.size(); ++i) unlink_file_only(stripe_path(h, i));
        // Fsync each stripe's parent directory so the renamed entries are durable across power loss.
        std::vector<char> synced(dirs_.size(), 0);
        bool durable = true;
        for (uint64_t i = 0; i < k; ++i) {
            const size_t di = stripe_dir_index(h, i);
            count_io(true, di, sizeof(SsdStripeHeader) + std::min(unit, total - i * unit));
            if (synced[di]) continue;
            synced[di] = 1;
#ifndef _WIN32
            int dfd = ::open(dirs_[di].c_str(), O_RDONLY | O_DIRECTORY);
            if (dfd >= 0) {
                if (::fsync(dfd) != 0) durable = false;
                ::close(dfd);
            }
#endif
        }
        if (!durable) return false;
        enforce_quota(h);
        tel_->saves.fetch_add(1, std::memory_order_relaxed);
        tel_->write_ns.fetch_add(now_ns() - t0, std::memory_order_relaxed);
        return true;
    }

    // Parallel striped load. Returns true only if every stripe is present, belongs to the same save,
    // and passes its checksum; otherwise a clean miss (out untouched). A hit refreshes the entry's mtime
    // so quota eviction is LRU, not FIFO.
    bool load_striped(uint64_t h, const std::vector<int64_t>& prompt_tokens, int expected_blocks,
                      SsdKvPayload& out) const {
        const uint64_t n_dirs = dirs_.size();
        std::vector<int> fds; // fds[i] = stripe i, kept open from validation through reading
        struct FdGuard {
            std::vector<int>& v;
            ~FdGuard() { for (int fd : v) close_file_fd(fd); }
        } fd_guard{fds};
        std::vector<SsdStripeHeader> hdrs;
        // Opens stripe i (must be the next one) and validates its header and actual on-disk size.
        auto open_stripe = [&](uint64_t i) {
            const int fd = open_bin_fd(stripe_path(h, i).string(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0);
            if (fd < 0) return false;
            fds.push_back(fd);
            hdrs.emplace_back();
            SsdStripeHeader& sh = hdrs.back();
#ifdef _WIN32
            struct _stat64 st{};
            const bool stat_ok = (_fstat64(fd, &st) == 0);
#else
            struct stat st{};
            const bool stat_ok = (::fstat(fd, &st) == 0);
#endif
            return stat_ok && S_ISREG(st.st_mode) && (uint64_t)st.st_size >= sizeof(sh) &&
                   pread_all(fd, reinterpret_cast<uint8_t*>(&sh), sizeof(sh), 0) &&
                   std::memcmp(sh.magic, "WGKS0001", 8) == 0 && sh.version == 2 &&
                   sh.header_checksum == stripe_header_only_checksum(sh) && sh.stripe_index == i &&
                   sh.num_dirs == n_dirs && sh.num_stripes >= 1 && sh.num_stripes <= n_dirs &&
                   sh.model_fingerprint == model_fingerprint_ && sh.prefix_hash == h &&
                   (uint64_t)st.st_size - sizeof(sh) == sh.stripe_bytes;
        };

        // Phase 1: every stripe header + real file size, then the entry header. Nothing is allocated from a
        // declared size until the stripes on disk add up to exactly that size.
        if (!open_stripe(0)) return false;
        const SsdStripeHeader sh0 = hdrs[0];
        const uint64_t k = sh0.num_stripes;
        const uint64_t unit = sh0.stripe_bytes;
        const uint64_t total = sh0.total_bytes;
        if (sh0.stripe_offset != 0 || unit < sizeof(SsdKvEntryHeader) || unit > total) return false;
        if (k == 1 ? unit != total : ((k - 1) * unit >= total || k * unit < total)) return false;
        uint64_t on_disk = unit;
        for (uint64_t i = 1; i < k; ++i) {
            const uint64_t off = i * unit;
            const uint64_t len = std::min(unit, total - off);
            if (!open_stripe(i)) return false;
            const SsdStripeHeader& sh = hdrs.back();
            if (sh.num_stripes != k || sh.write_nonce != sh0.write_nonce || sh.total_bytes != total ||
                sh.stripe_offset != off || sh.stripe_bytes != len) {
                return false;
            }
            on_disk += len;
        }
        if (on_disk != total) return false;

        SsdKvEntryHeader eh{};
        if (!pread_all(fds[0], reinterpret_cast<uint8_t*>(&eh), sizeof(eh), sizeof(SsdStripeHeader))) return false;
        const bool is_delta = std::memcmp(eh.magic, "WGKV0002", 8) == 0;
        if ((!is_delta && std::memcmp(eh.magic, "WGKV0001", 8) != 0) ||
            (eh.version != 1 && eh.version != 2) || (is_delta && eh.version != 2) ||
            eh.kv_block_size != (uint32_t)kKvBlockSize || eh.model_fingerprint != model_fingerprint_ ||
            eh.prefix_hash != h || (int)eh.num_blocks != expected_blocks) {
            return false;
        }
        // Delta extension: 16 B after the entry header (always inside stripe 0: stripe unit >= 4 KiB).
        SsdKvDeltaHeader dh{};
        uint32_t tok_base_blocks = 0;
        if (is_delta) {
            if (unit < sizeof(SsdKvEntryHeader) + sizeof(SsdKvDeltaHeader) ||
                !pread_all(fds[0], reinterpret_cast<uint8_t*>(&dh), sizeof(dh),
                           sizeof(SsdStripeHeader) + sizeof(SsdKvEntryHeader)) ||
                dh.delta_base_blocks == 0 || dh.delta_base_blocks >= eh.num_blocks ||
                dh.base_prefix_hash == 0) {
                return false;
            }
            tok_base_blocks = dh.delta_base_blocks;
            // Chain-link cross-check against the caller's full token vector (no base entry read).
            if (prompt_tokens.size() < (size_t)eh.num_blocks * (size_t)kKvBlockSize ||
                hash_prefix_tokens(prompt_tokens, (int)tok_base_blocks) != dh.base_prefix_hash) {
                return false;
            }
        }
        // Bound entry size against configured quota (or 16 GiB safety cap if unlimited) BEFORE allocating.
        const uint64_t hard_cap = (max_bytes_ > 0) ? (uint64_t)max_bytes_ : (16ULL << 30);
        const uint64_t ntok = (uint64_t)(eh.num_blocks - tok_base_blocks) * (uint64_t)kKvBlockSize;
        const uint64_t tok_bytes = ntok * sizeof(int64_t);
        if (tok_bytes > total || eh.global_kv_bytes > total || eh.local_snap_bytes > total) return false;
        if (total > hard_cap ||
            total != sizeof(SsdKvEntryHeader) + (is_delta ? sizeof(SsdKvDeltaHeader) : 0) +
                     tok_bytes + eh.global_kv_bytes + eh.local_snap_bytes) {
            return false;
        }

        SsdKvPayload tmp;
        tmp.hdr = eh;
        tmp.delta = dh;
        tmp.is_delta = is_delta;
        tmp.tokens.resize((size_t)ntok);
        tmp.global_kv_raw.resize((size_t)eh.global_kv_bytes);
        tmp.local_snap_raw.resize((size_t)eh.local_snap_bytes);
        const std::vector<IoSeg> segs = payload_segments(tmp);

        // Phase 2: read all K stripes concurrently straight into the payload vectors.
        std::vector<char> ok((size_t)k, 0);
        auto read_one = [&](uint64_t i) {
            const SsdStripeHeader& sh = hdrs[i];
            uint64_t csum = stripe_header_checksum(sh);
            const bool good = for_range(segs, sh.stripe_offset, sh.stripe_bytes,
                                        [&](uint8_t* p, uint64_t n, uint64_t rel) {
                if (!pread_all(fds[i], p, n, sizeof(SsdStripeHeader) + rel)) return false;
                csum = fnv1a_64_update(csum, p, (size_t)n);
                return true;
            });
            ok[i] = (good && csum == sh.stripe_checksum) ? 1 : 0;
        };
        std::vector<std::thread> workers;
        workers.reserve((size_t)k);
        for (uint64_t i = 1; i < k; ++i) {
            try {
                workers.emplace_back(read_one, i);
            } catch (...) {
                read_one(i);
            }
        }
        read_one(0);
        for (auto& t : workers) t.join();
        for (uint64_t i = 0; i < k; ++i) {
            if (!ok[i]) return false;
        }
        // Stripe 0 re-read the entry header; it must match what phase 1 validated.
        if (std::memcmp(&tmp.hdr, &eh, sizeof(eh)) != 0) return false;
        if (is_delta && std::memcmp(&tmp.delta, &dh, sizeof(dh)) != 0) return false;
        // Verify exact token identity (guards against any 64-bit hash collision).
        if (std::memcmp(tmp.tokens.data(),
                        prompt_tokens.data() + (size_t)tok_base_blocks * (size_t)kKvBlockSize,
                        (size_t)tok_bytes) != 0) {
            return false;
        }
        for (uint64_t i = 0; i < k; ++i) {
            count_io(false, stripe_dir_index(h, i), sizeof(SsdStripeHeader) + hdrs[i].stripe_bytes);
        }
#ifdef _WIN32
        touch_path(stripe_path(h, 0).string()); // LRU touch (best effort): SetFileTime needs FILE_WRITE_ATTRIBUTES
#else
        touch_fd(fds[0]); // LRU touch (best effort): eviction ranks a group by its newest mtime
#endif
        register_chain_from_payload_(tmp, h);  // keeps the registry warm for foreign/older files
        out = std::move(tmp);
        return true;
    }

    bool load_exact_file(const std::filesystem::path& path,
                         const std::vector<int64_t>& prompt_tokens,
                         int expected_blocks,
                         SsdKvPayload& out) const {
        int fd = open_bin_fd(path.string(), O_RDONLY | O_NOFOLLOW, 0);
        if (fd < 0) return false;
#ifdef _WIN32
        struct _stat64 st_buf{};
        const bool stat_ok = (_fstat64(fd, &st_buf) == 0);
#else
        struct stat st_buf{};
        const bool stat_ok = (::fstat(fd, &st_buf) == 0);
#endif
        if (!stat_ok || !S_ISREG(st_buf.st_mode) || st_buf.st_size < (int64_t)sizeof(SsdKvEntryHeader)) {
            close_file_fd(fd);
            return false;
        }
        const uint64_t file_size = static_cast<uint64_t>(st_buf.st_size);
        // Bound single entry size against configured quota (or 16 GiB safety cap if unlimited)
        const uint64_t hard_cap = (max_bytes_ > 0) ? (uint64_t)max_bytes_ : (16ULL << 30);
        if (file_size > hard_cap) {
            close_file_fd(fd);
            return false;
        }
#ifdef _WIN32
        FILE* fp = _fdopen(fd, "rb");
#else
        FILE* fp = ::fdopen(fd, "rb");
#endif
        if (!fp) { close_file_fd(fd); return false; }

        SsdKvEntryHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) { std::fclose(fp); return false; }
        const bool is_delta = std::memcmp(hdr.magic, "WGKV0002", 8) == 0;
        if ((!is_delta && std::memcmp(hdr.magic, "WGKV0001", 8) != 0) ||
            (hdr.version != 1 && hdr.version != 2) || (is_delta && hdr.version != 2) ||
            hdr.kv_block_size != (uint32_t)kKvBlockSize ||
            hdr.model_fingerprint != model_fingerprint_ ||
            (int)hdr.num_blocks != expected_blocks) {
            std::fclose(fp);
            return false;
        }
        // Delta extension (between entry header and token column), validated BEFORE any body read.
        SsdKvDeltaHeader dh{};
        uint32_t tok_base_blocks = 0;
        if (is_delta) {
            if (std::fread(&dh, sizeof(dh), 1, fp) != 1 ||
                dh.delta_base_blocks == 0 || dh.delta_base_blocks >= hdr.num_blocks ||
                dh.base_prefix_hash == 0) {
                std::fclose(fp);
                return false;
            }
            tok_base_blocks = dh.delta_base_blocks;
            // Chain-link cross-check against the caller's full token vector (hashing the base
            // prefix only; no base entry I/O happens here).
            if (prompt_tokens.size() < (size_t)hdr.num_blocks * (size_t)kKvBlockSize ||
                hash_prefix_tokens(prompt_tokens, (int)tok_base_blocks) != dh.base_prefix_hash) {
                std::fclose(fp);
                return false;
            }
        }

        // Validate exact file size BEFORE allocating vectors (prevents OOM from untrusted/corrupted headers).
        const uint64_t ntok_u64 = (uint64_t)(hdr.num_blocks - tok_base_blocks) * (uint64_t)kKvBlockSize;
        const uint64_t tok_bytes = ntok_u64 * sizeof(int64_t);
        if (hdr.global_kv_bytes > file_size || hdr.local_snap_bytes > file_size ||
            tok_bytes > file_size ||
            sizeof(SsdKvEntryHeader) + (is_delta ? sizeof(SsdKvDeltaHeader) : 0) + tok_bytes > file_size ||
            file_size - (sizeof(SsdKvEntryHeader) + (is_delta ? sizeof(SsdKvDeltaHeader) : 0) + tok_bytes) !=
                hdr.global_kv_bytes + hdr.local_snap_bytes) {
            std::fclose(fp);
            return false;
        }

        const size_t ntok = static_cast<size_t>(ntok_u64);
        SsdKvPayload tmp;
        tmp.hdr = hdr;
        tmp.delta = dh;
        tmp.is_delta = is_delta;
        tmp.tokens.resize(ntok);
        if (std::fread(tmp.tokens.data(), sizeof(int64_t), ntok, fp) != ntok) {
            std::fclose(fp);
            return false;
        }
        // Verify exact token identity (guards against any 64-bit hash collision).
        if (std::memcmp(tmp.tokens.data(),
                        prompt_tokens.data() + (size_t)tok_base_blocks * (size_t)kKvBlockSize,
                        ntok * sizeof(int64_t)) != 0) {
            std::fclose(fp);
            return false;
        }
        tmp.global_kv_raw.resize((size_t)hdr.global_kv_bytes);
        if (hdr.global_kv_bytes > 0 &&
            std::fread(tmp.global_kv_raw.data(), 1, (size_t)hdr.global_kv_bytes, fp) != (size_t)hdr.global_kv_bytes) {
            std::fclose(fp);
            return false;
        }
        tmp.local_snap_raw.resize((size_t)hdr.local_snap_bytes);
        if (hdr.local_snap_bytes > 0 &&
            std::fread(tmp.local_snap_raw.data(), 1, (size_t)hdr.local_snap_bytes, fp) != (size_t)hdr.local_snap_bytes) {
            std::fclose(fp);
            return false;
        }
        std::fclose(fp);

        if (!verify_ssd_payload_checksum(tmp, hdr.payload_checksum)) {
            return false;
        }
        count_io(false, 0, file_size);
        touch_path(path.string()); // LRU touch (best effort) so eviction is not FIFO
        register_chain_from_payload_(tmp, hdr.prefix_hash);  // warm registry + touch every hop's mtime
        out = std::move(tmp);
        return true;
    }

    // Implementation behind peek_entry(); chain_mu_ held. Header-only probe + registry upsert.
    bool peek_entry_locked(uint64_t h, EntryPeek& out) const {
        SsdKvEntryHeader eh{};
        SsdKvDeltaHeader dh{};
        bool is_delta = false;
        const bool ok = (dirs_.size() > 1) ? read_head_striped(h, eh, dh, is_delta)
                                           : read_head_single(entry_path(h), eh, dh, is_delta);
        if (!ok || eh.prefix_hash != h) return false;
        upsert_member_locked(h, eh.num_blocks, is_delta ? dh.delta_base_blocks : 0u,
                             is_delta ? dh.base_prefix_hash : 0u);
        out.delta = is_delta;
        out.num_blocks = eh.num_blocks;
        out.base_blocks = is_delta ? dh.delta_base_blocks : 0u;
        out.base_prefix_hash = is_delta ? dh.base_prefix_hash : 0u;
        out.flags = eh.flags;
        out.depth = chain_depth_locked(h);
        return true;
    }

    // Token-column peek behind peek_entry(h, out, full_tokens); chain_mu_ held. Cheap header+token
    // pread used by delta chain imports to verify every hop before any KV body is read.
    bool verify_tokens_locked(uint64_t h, const EntryPeek& pk,
                              const std::vector<int64_t>& full_tokens) const {
        const uint64_t tok_count = (uint64_t)(pk.num_blocks - pk.base_blocks) * (uint64_t)kKvBlockSize;
        const uint64_t tok_bytes = tok_count * sizeof(int64_t);
        if (tok_bytes == 0) return false;
        if (full_tokens.size() < (uint64_t)pk.num_blocks * (uint64_t)kKvBlockSize) return false;
        const int64_t* expect = full_tokens.data() + (size_t)pk.base_blocks * (size_t)kKvBlockSize;
        std::vector<int64_t> col((size_t)tok_count);
        if (dirs_.size() == 1) {
            const int fd = open_bin_fd(entry_path(h).string(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0);
            if (fd < 0) return false;
            const uint64_t off = (uint64_t)sizeof(SsdKvEntryHeader) +
                                 (pk.delta ? (uint64_t)sizeof(SsdKvDeltaHeader) : 0);
            const bool ok = pread_all(fd, reinterpret_cast<uint8_t*>(col.data()), tok_bytes, off);
            close_file_fd(fd);
            if (!ok) return false;
        } else {
            // Striped: the entry header + delta extension sit at the front of stripe 0; compare the
            // token column while it stays inside that stripe, otherwise defer to the body load.
            const int fd = open_bin_fd(stripe_path(h, 0).string(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC, 0);
            if (fd < 0) return false;
            SsdStripeHeader sh{};
            bool ok = pread_all(fd, reinterpret_cast<uint8_t*>(&sh), sizeof(sh), 0) &&
                      sh.prefix_hash == h && sh.stripe_index == 0;
            const uint64_t off = (uint64_t)sizeof(SsdStripeHeader) + (uint64_t)sizeof(SsdKvEntryHeader) +
                                 (pk.delta ? (uint64_t)sizeof(SsdKvDeltaHeader) : 0);
            if (ok && sh.stripe_bytes >= off + tok_bytes) {
                ok = pread_all(fd, reinterpret_cast<uint8_t*>(col.data()), tok_bytes, off);
            }
            close_file_fd(fd);
            if (!ok) return false;
        }
        return std::memcmp(col.data(), expect, (size_t)tok_bytes) == 0;
    }
};

// Persistent NVMe SSD slot-state spill cache for ring-buffered models (e.g. DeepSeek-V4.1 CUDA).
// Stores exact per-slot serialized KV/CSA2 snapshots keyed by their exact token sequence.
// Because SWA ring buffers cannot be truncated to an earlier position without losing overwritten
// history, restore ONLY matches snapshots with snap.tokens.size() < prompt.size() and exact
// token prefix equality (always leaving >= 1 token to prefill).
struct DeepSeekSsdSlotHeader {
    char magic[8] = {'W', 'G', 'D', 'S', '0', '0', '0', '1'};
    uint32_t version = 1;
    uint32_t num_tokens = 0;
    uint64_t model_fingerprint = 0;
    uint64_t token_hash = 0;
    uint64_t payload_bytes = 0;
    uint64_t payload_checksum = 0;
};

inline uint64_t compute_ds_ssd_token_hash(const int32_t* tokens, size_t count) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_64_update(h, &count, sizeof(count));
    if (tokens && count > 0) {
        h = fnv1a_64_update(h, tokens, count * sizeof(int32_t));
    }
    return h;
}

inline uint64_t compute_ds_ssd_checksum(const DeepSeekSsdSlotHeader& hdr,
                                        const int32_t* tokens, size_t num_tokens,
                                        const uint8_t* payload, size_t payload_bytes) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_64_update(h, &hdr, offsetof(DeepSeekSsdSlotHeader, payload_checksum));
    if (tokens && num_tokens > 0) {
        h = fnv1a_64_update(h, tokens, num_tokens * sizeof(int32_t));
    }
    if (payload && payload_bytes > 0) {
        h = fnv1a_64_update(h, payload, payload_bytes);
    }
    return h;
}

class DeepSeekSsdSlotCache {
    struct Entry {
        std::vector<int32_t> tokens;
        uint64_t token_hash = 0;
        std::filesystem::path path;
        uint64_t file_bytes = 0;
        uint64_t last_used_ts = 0;
    };

    struct PendingWrite {
        std::vector<int32_t> tokens;
        std::vector<uint8_t> payload;
        uint64_t token_hash = 0;
        uint64_t file_bytes = 0;
        uint64_t mem_bytes = 0;
        std::filesystem::path dst;
        std::function<void(bool, double)> on_done;
    };

    struct DiskWriteResult {
        bool ok = false;
        std::filesystem::path dst;
        uint64_t file_bytes = 0;
        uint64_t elapsed_ns = 0;
    };

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable flush_cv_;
    std::vector<std::string> dirs_;
    uint64_t model_fingerprint_ = 0;
    uint64_t max_bytes_ = 0; // 0 = unlimited
    uint64_t total_bytes_ = 0;
    uint64_t clock_ = 0;
    uint64_t generation_ = 0;
    bool enabled_ = false;
    std::vector<Entry> entries_;

    // Bounded async writer state (all guarded by mu_).
    // 1 GiB default byte cap accommodates full 300K-context snapshots (~760 MiB) while preventing
    // multiple concurrent large snapshots from exhausting host RAM on memory-constrained systems.
    size_t max_pending_entries_ = 2;
    uint64_t max_pending_bytes_ = 1024ULL * 1024ULL * 1024ULL;
    uint64_t pending_bytes_ = 0;
    std::deque<std::shared_ptr<PendingWrite>> pending_;
    std::shared_ptr<const PendingWrite> in_flight_;
    std::vector<std::filesystem::path> sync_in_flight_paths_;
    std::vector<std::filesystem::path> pending_removals_;
    size_t active_sync_writes_ = 0;
    bool reinit_in_progress_ = false;
    bool worker_busy_ = false;
    bool stop_ = false;
    bool pause_writer_ = false;
    std::thread writer_thread_;

    std::atomic<uint64_t> saves_{0};
    std::atomic<uint64_t> loads_{0};
    std::atomic<uint64_t> bytes_written_{0};
    std::atomic<uint64_t> bytes_read_{0};
    std::atomic<uint64_t> write_ns_{0};
    std::atomic<uint64_t> read_ns_{0};
    std::atomic<uint64_t> tmp_seq_{0};
    std::atomic<uint64_t> async_drops_{0};
    std::atomic<size_t> entry_count_{0};

    static uint64_t now_ns() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static std::string hash_hex(uint64_t h) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
        return std::string(buf);
    }

    std::filesystem::path entry_path_for(uint64_t token_hash, size_t num_tokens) const {
        size_t dir_idx = dirs_.empty() ? 0 : (size_t)(token_hash % dirs_.size());
        return std::filesystem::path(dirs_[dir_idx]) / (hash_hex(token_hash) + "_" + std::to_string(num_tokens) + ".wgds");
    }

    static bool write_all_fd(int fd, const void* buf, size_t nbytes) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t done = 0;
        while (done < nbytes) {
#ifdef _WIN32
            int chunk = (int)std::min<size_t>(nbytes - done, 1u << 30);
            int w = ::_write(fd, p + done, chunk);
#else
            ssize_t w = ::write(fd, p + done, nbytes - done);
#endif
            if (w < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (w == 0) return false;
            done += (size_t)w;
        }
        return true;
    }

    static bool read_all_fd(int fd, void* buf, size_t nbytes) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t done = 0;
        while (done < nbytes) {
#ifdef _WIN32
            int chunk = (int)std::min<size_t>(nbytes - done, 1u << 30);
            int r = ::_read(fd, p + done, chunk);
#else
            ssize_t r = ::read(fd, p + done, nbytes - done);
#endif
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += (size_t)r;
        }
        return true;
    }

    static int open_read_regular(const std::filesystem::path& path, uint64_t& out_size) {
        out_size = 0;
#ifdef _WIN32
        int fd = ::_open(path.string().c_str(), _O_RDONLY | _O_BINARY);
#else
        int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
#endif
        if (fd < 0) return -1;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            ::close(fd);
            return -1;
        }
        out_size = (uint64_t)st.st_size;
        return fd;
    }

    static void touch_file(const std::filesystem::path& p) {
        std::error_code ec;
        std::filesystem::last_write_time(p, std::filesystem::file_time_type::clock::now(), ec);
    }

    static void remove_paths(const std::vector<std::filesystem::path>& paths) {
        std::error_code ec;
        for (const auto& p : paths) {
            std::filesystem::remove(p, ec);
            ec.clear();
        }
    }

    void queue_removal_locked(std::vector<std::filesystem::path>& to_remove,
                              std::filesystem::path path) {
        pending_removals_.push_back(path);
        to_remove.push_back(std::move(path));
    }

    void erase_pending_removals_locked(const std::vector<std::filesystem::path>& paths) {
        for (const auto& p : paths) {
            for (size_t i = 0; i < pending_removals_.size(); ++i) {
                if (pending_removals_[i] == p) {
                    pending_removals_.erase(pending_removals_.begin() + (ptrdiff_t)i);
                    break;
                }
            }
        }
    }

    void finish_removals(const std::vector<std::filesystem::path>& paths) {
        if (paths.empty()) return;
        remove_paths(paths);
        {
            std::lock_guard<std::mutex> lk(mu_);
            erase_pending_removals_locked(paths);
        }
        flush_cv_.notify_all();
    }

    bool has_pending_removal_path_locked(const std::filesystem::path& dst) const {
        for (const auto& p : pending_removals_) {
            if (p == dst) return true;
        }
        return false;
    }

    void evict_locked(std::vector<std::filesystem::path>& to_remove,
                      const std::filesystem::path* keep_path = nullptr) {
        if (max_bytes_ == 0 || total_bytes_ <= max_bytes_) return;
        while (total_bytes_ > max_bytes_ && !entries_.empty()) {
            size_t victim = entries_.size();
            uint64_t oldest_ts = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (keep_path && entries_[i].path == *keep_path) continue;
                if (entries_[i].last_used_ts < oldest_ts) {
                    oldest_ts = entries_[i].last_used_ts;
                    victim = i;
                }
            }
            if (victim >= entries_.size()) break;
            queue_removal_locked(to_remove, std::move(entries_[victim].path));
            total_bytes_ = (total_bytes_ > entries_[victim].file_bytes)
                ? (total_bytes_ - entries_[victim].file_bytes) : 0;
            entries_.erase(entries_.begin() + (ptrdiff_t)victim);
        }
        entry_count_.store(entries_.size(), std::memory_order_relaxed);
    }

    void scan_existing_locked(std::vector<std::filesystem::path>& to_remove) {
        namespace fs = std::filesystem;
        entries_.clear();
        entry_count_.store(0, std::memory_order_relaxed);
        total_bytes_ = 0;
        struct Discovered {
            Entry e;
            fs::file_time_type mtime;
        };
        std::vector<Discovered> found;
        std::error_code ec;
        for (const auto& d : dirs_) {
            fs::directory_iterator it(d, ec), end;
            if (ec) { ec.clear(); continue; }
            for (; it != end; it.increment(ec)) {
                if (ec) { ec.clear(); continue; }
                const auto& p = it->path();
                if (p.extension() != ".wgds") continue;
                uint64_t fsz = 0;
                int fd = open_read_regular(p, fsz);
                if (fd < 0) continue;
                if (fsz < sizeof(DeepSeekSsdSlotHeader)) { ::close(fd); continue; }
                DeepSeekSsdSlotHeader hdr{};
                if (!read_all_fd(fd, &hdr, sizeof(hdr))) { ::close(fd); continue; }
                if (std::memcmp(hdr.magic, "WGDS0001", 8) != 0 ||
                    hdr.version != 1u ||
                    hdr.model_fingerprint != model_fingerprint_ ||
                    hdr.num_tokens == 0u ||
                    hdr.payload_bytes == 0u) {
                    ::close(fd);
                    continue;
                }
                uint64_t tok_bytes = (uint64_t)hdr.num_tokens * sizeof(int32_t);
                if (tok_bytes > fsz || hdr.payload_bytes > fsz ||
                    sizeof(DeepSeekSsdSlotHeader) + tok_bytes > fsz ||
                    fsz - (sizeof(DeepSeekSsdSlotHeader) + tok_bytes) != hdr.payload_bytes) {
                    ::close(fd);
                    continue;
                }
                std::vector<int32_t> toks((size_t)hdr.num_tokens);
                if (!read_all_fd(fd, toks.data(), (size_t)tok_bytes)) { ::close(fd); continue; }
                ::close(fd);
                if (compute_ds_ssd_token_hash(toks.data(), toks.size()) != hdr.token_hash) {
                    continue;
                }
                Discovered disc{};
                disc.e.tokens = std::move(toks);
                disc.e.token_hash = hdr.token_hash;
                disc.e.path = p;
                disc.e.file_bytes = fsz;
                disc.mtime = fs::last_write_time(p, ec);
                if (ec) { ec.clear(); disc.mtime = fs::file_time_type{}; }
                found.push_back(std::move(disc));
            }
        }
        std::sort(found.begin(), found.end(), [](const Discovered& a, const Discovered& b) {
            return a.mtime < b.mtime;
        });
        for (auto& disc : found) {
            disc.e.last_used_ts = ++clock_;
            total_bytes_ += disc.e.file_bytes;
            entries_.push_back(std::move(disc.e));
        }
        entry_count_.store(entries_.size(), std::memory_order_relaxed);
        evict_locked(to_remove);
    }

    int find_exact_locked(uint64_t token_hash, const std::vector<int32_t>& tokens) const {
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].token_hash == token_hash &&
                entries_[i].tokens.size() == tokens.size() &&
                std::memcmp(entries_[i].tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0) {
                return (int)i;
            }
        }
        return -1;
    }

    bool find_pending_or_inflight_exact_locked(uint64_t token_hash,
                                               const std::vector<int32_t>& tokens) const {
        auto matches = [&](const std::shared_ptr<const PendingWrite>& w) {
            return w && w->token_hash == token_hash &&
                   w->tokens.size() == tokens.size() &&
                   std::memcmp(w->tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0;
        };
        if (matches(in_flight_)) return true;
        for (const auto& p : pending_) {
            if (matches(p)) return true;
        }
        return false;
    }

    bool has_pending_or_inflight_path_locked(const std::filesystem::path& dst) const {
        if (in_flight_ && in_flight_->dst == dst) return true;
        for (const auto& p : pending_) {
            if (p && p->dst == dst) return true;
        }
        return false;
    }

    bool has_sync_inflight_path_locked(const std::filesystem::path& dst) const {
        for (const auto& p : sync_in_flight_paths_) {
            if (p == dst) return true;
        }
        return false;
    }

    void remove_sync_inflight_path_locked(const std::filesystem::path& dst) {
        for (size_t i = 0; i < sync_in_flight_paths_.size(); ++i) {
            if (sync_in_flight_paths_[i] == dst) {
                sync_in_flight_paths_.erase(sync_in_flight_paths_.begin() + (ptrdiff_t)i);
                return;
            }
        }
    }

    DiskWriteResult write_snapshot_file(const std::filesystem::path& dst,
                                        uint64_t model_fingerprint,
                                        uint64_t token_hash,
                                        const std::vector<int32_t>& tokens,
                                        const std::vector<uint8_t>& payload) {
        DiskWriteResult res{};
        res.dst = dst;
        res.file_bytes = (uint64_t)sizeof(DeepSeekSsdSlotHeader) +
                         (uint64_t)tokens.size() * sizeof(int32_t) +
                         (uint64_t)payload.size();

        DeepSeekSsdSlotHeader hdr{};
        hdr.num_tokens = (uint32_t)tokens.size();
        hdr.model_fingerprint = model_fingerprint;
        hdr.token_hash = token_hash;
        hdr.payload_bytes = (uint64_t)payload.size();
        hdr.payload_checksum = compute_ds_ssd_checksum(hdr, tokens.data(), tokens.size(),
                                                       payload.data(), payload.size());

        uint64_t seq = tmp_seq_.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
        unsigned long pid = (unsigned long)::_getpid();
#else
        unsigned long pid = (unsigned long)::getpid();
#endif
        std::filesystem::path tmp = dst;
        tmp += ".tmp." + std::to_string(pid) + "." + std::to_string(seq);

        const uint64_t t0 = now_ns();
#ifdef _WIN32
        int fd = ::_open(tmp.string().c_str(), _O_CREAT | _O_EXCL | _O_WRONLY | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        int fd = ::open(tmp.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
#endif
        if (fd < 0) return res;

        bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
                  write_all_fd(fd, tokens.data(), tokens.size() * sizeof(int32_t)) &&
                  write_all_fd(fd, payload.data(), payload.size());
#ifndef _WIN32
        if (ok && ::fsync(fd) != 0) ok = false;
#if defined(POSIX_FADV_DONTNEED)
        if (ok) (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
#endif
#ifdef _WIN32
        if (::_close(fd) != 0) ok = false;
#else
        if (::close(fd) != 0) ok = false;
#endif
        if (!ok) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            return res;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, dst, ec);
        if (ec) {
            std::filesystem::remove(tmp, ec);
            return res;
        }
        res.ok = true;
        res.elapsed_ns = now_ns() - t0;
        return res;
    }

    bool commit_entry_locked(const std::vector<int32_t>& tokens,
                             uint64_t token_hash,
                             const std::filesystem::path& dst,
                             uint64_t fsz,
                             uint64_t elapsed_ns,
                             std::vector<std::filesystem::path>& to_remove) {
        if (max_bytes_ > 0 && fsz > max_bytes_) {
            queue_removal_locked(to_remove, dst);
            return false;
        }
        int existing = find_exact_locked(token_hash, tokens);
        if (existing >= 0) {
            Entry& e = entries_[(size_t)existing];
            if (e.file_bytes != fsz) {
                total_bytes_ = (total_bytes_ > e.file_bytes)
                    ? (total_bytes_ - e.file_bytes) : 0;
                e.file_bytes = fsz;
                total_bytes_ += fsz;
            }
            e.path = dst;
            e.last_used_ts = ++clock_;
            evict_locked(to_remove, &dst);
            entry_count_.store(entries_.size(), std::memory_order_relaxed);
            return true;
        }
        // Remove any prior entry at the same path (hash collision with same length)
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].path == dst) {
                total_bytes_ = (total_bytes_ > entries_[i].file_bytes)
                    ? (total_bytes_ - entries_[i].file_bytes) : 0;
                entries_.erase(entries_.begin() + (ptrdiff_t)i);
                break;
            }
        }
        Entry e{};
        e.tokens = tokens;
        e.token_hash = token_hash;
        e.path = dst;
        e.file_bytes = fsz;
        e.last_used_ts = ++clock_;
        total_bytes_ += fsz;
        entries_.push_back(std::move(e));
        entry_count_.store(entries_.size(), std::memory_order_relaxed);
        evict_locked(to_remove, &dst);

        saves_.fetch_add(1, std::memory_order_relaxed);
        bytes_written_.fetch_add(fsz, std::memory_order_relaxed);
        write_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
        return true;
    }

    bool ensure_writer_started_locked() {
        if (writer_thread_.joinable()) return true;
        stop_ = false;
        try {
            writer_thread_ = std::thread(&DeepSeekSsdSlotCache::writer_loop, this);
            return true;
        } catch (...) {
            return false;
        }
    }

    void writer_loop() {
        for (;;) {
            std::shared_ptr<PendingWrite> job;
            std::filesystem::path dst;
            uint64_t fp = 0;
            uint64_t gen = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || (!pause_writer_ && !pending_.empty()); });
                if (stop_) break;
                job = std::move(pending_.front());
                pending_.pop_front();
                in_flight_ = job;
                worker_busy_ = true;

                // Wait if a synchronous save is currently writing to the exact same destination path.
                flush_cv_.wait(lk, [&]() {
                    return stop_ || (!has_sync_inflight_path_locked(job->dst) && !has_pending_removal_path_locked(job->dst));
                });
                if (stop_) {
                    pending_bytes_ = (pending_bytes_ > job->mem_bytes) ? (pending_bytes_ - job->mem_bytes) : 0;
                    in_flight_.reset();
                    worker_busy_ = false;
                    flush_cv_.notify_all();
                    break;
                }

                // Re-check if disabled or already committed while queued.
                if (!enabled_ || find_exact_locked(job->token_hash, job->tokens) >= 0) {
                    const bool already = enabled_;
                    pending_bytes_ = (pending_bytes_ > job->mem_bytes) ? (pending_bytes_ - job->mem_bytes) : 0;
                    in_flight_.reset();
                    std::function<void(bool, double)> cb;
                    if (!stop_ && job->on_done) cb = std::move(job->on_done);
                    job.reset();
                    if (!cb) {
                        worker_busy_ = false;
                        flush_cv_.notify_all();
                        continue;
                    }
                    flush_cv_.notify_all();
                    lk.unlock();
                    cb(already, 0.0);
                    lk.lock();
                    worker_busy_ = false;
                    if (pending_.empty() || stop_) flush_cv_.notify_all();
                    continue;
                }
                dst = job->dst;
                fp = model_fingerprint_;
                gen = generation_;
            }

            // Perform checksum + tmp write + fsync + atomic rename completely outside mu_.
            DiskWriteResult res = write_snapshot_file(dst, fp, job->token_hash, job->tokens, job->payload);

            std::function<void(bool, double)> cb;
            bool final_ok = false;
            const double elapsed_ms = (double)res.elapsed_ns / 1e6;
            std::vector<std::filesystem::path> to_remove;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (res.ok && enabled_ && gen == generation_) {
                    final_ok = commit_entry_locked(job->tokens, job->token_hash, res.dst, res.file_bytes, res.elapsed_ns, to_remove);
                } else if (res.ok) {
                    queue_removal_locked(to_remove, res.dst);
                    final_ok = false;
                }
                pending_bytes_ = (pending_bytes_ > job->mem_bytes) ? (pending_bytes_ - job->mem_bytes) : 0;
                in_flight_.reset();
                if (!stop_ && job->on_done) {
                    cb = std::move(job->on_done);
                }
                if (!cb && to_remove.empty()) {
                    worker_busy_ = false;
                }
                flush_cv_.notify_all();
            }
            job.reset();
            if (!to_remove.empty()) {
                finish_removals(to_remove);
            }
            if (cb) {
                cb(final_ok, elapsed_ms);
            }
            if (!to_remove.empty() || cb) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    worker_busy_ = false;
                }
                flush_cv_.notify_all();
            }
        }
    }

    void stop_writer() {
        std::thread to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            pause_writer_ = false;
            while (!pending_.empty()) {
                auto& j = pending_.front();
                if (j) {
                    pending_bytes_ = (pending_bytes_ > j->mem_bytes) ? (pending_bytes_ - j->mem_bytes) : 0;
                }
                pending_.pop_front();
            }
            to_join = std::move(writer_thread_);
        }
        cv_.notify_all();
        flush_cv_.notify_all();
        if (to_join.joinable()) {
            to_join.join();
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = false;
            worker_busy_ = false;
            in_flight_.reset();
            pending_bytes_ = 0;
        }
        flush_cv_.notify_all();
    }

public:
    DeepSeekSsdSlotCache() = default;
    DeepSeekSsdSlotCache(const DeepSeekSsdSlotCache&) = delete;
    DeepSeekSsdSlotCache& operator=(const DeepSeekSsdSlotCache&) = delete;
    DeepSeekSsdSlotCache(DeepSeekSsdSlotCache&&) = delete;
    DeepSeekSsdSlotCache& operator=(DeepSeekSsdSlotCache&&) = delete;

    ~DeepSeekSsdSlotCache() {
        stop_writer();
    }

    void shutdown() {
        stop_writer();
    }

    // Waits until all currently queued and in-flight async writes (and their callbacks) complete.
    void flush() {
        std::unique_lock<std::mutex> lk(mu_);
        flush_cv_.wait(lk, [&]() {
            if (stop_) return !in_flight_ && !worker_busy_;
            return pending_.empty() && !in_flight_ && !worker_busy_;
        });
    }

    void set_async_limits(size_t max_pending_entries, uint64_t max_pending_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        max_pending_entries_ = max_pending_entries;
        max_pending_bytes_ = max_pending_bytes;
    }

    void pause_writer_for_test(bool paused) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            pause_writer_ = paused;
        }
        if (!paused) cv_.notify_all();
    }

    bool commit_entry_for_test(const std::vector<int32_t>& tokens, uint64_t fsz) {
        if (tokens.empty()) return false;
        const uint64_t th = compute_ds_ssd_token_hash(tokens.data(), tokens.size());
        std::vector<std::filesystem::path> to_remove;
        bool ok = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_) return false;
            ok = commit_entry_locked(tokens, th, entry_path_for(th, tokens.size()), fsz, 0, to_remove);
        }
        finish_removals(to_remove);
        return ok;
    }

    void init(const std::string& cache_dir, uint64_t model_fingerprint, double max_gb = 8.0) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            reinit_in_progress_ = true;
        }
        flush_cv_.notify_all();
        stop_writer();
        std::unique_lock<std::mutex> lk(mu_);
        // Wait for any in-flight synchronous save() calls to finish before mutating state or bumping generation_.
        flush_cv_.wait(lk, [&]() { return active_sync_writes_ == 0 && pending_removals_.empty(); });
        ++generation_;
        model_fingerprint_ = model_fingerprint;
        max_bytes_ = (max_gb > 0.0) ? static_cast<uint64_t>(max_gb * 1024.0 * 1024.0 * 1024.0) : 0ULL;
        dirs_.clear();
        entries_.clear();
        entry_count_.store(0, std::memory_order_relaxed);
        total_bytes_ = 0;
        clock_ = 0;
        enabled_ = false;
        if (cache_dir.empty()) {
            reinit_in_progress_ = false;
            lk.unlock();
            flush_cv_.notify_all();
            return;
        }

        namespace fs = std::filesystem;
        std::error_code ec;
        std::vector<std::string> cand;
        if (cache_dir.find(',') == std::string::npos || fs::is_directory(cache_dir, ec)) {
            cand.push_back(cache_dir);
        } else {
            cand = parse_ssd_cache_dirs(cache_dir);
        }
        if (cand.size() > kSsdMaxStripeDirs) cand.resize(kSsdMaxStripeDirs);

        std::vector<std::string> canon;
        for (const auto& d : cand) {
            ec.clear();
            fs::create_directories(d, ec);
            if (ec) {
                fprintf(stderr, "[warpgrid-ssd] Failed to create DeepSeek spill dir %s: %s\n",
                        d.c_str(), ec.message().c_str());
                continue;
            }
            fs::path c = fs::weakly_canonical(d, ec);
            const std::string key = ec ? d : c.string();
            if (std::find(canon.begin(), canon.end(), key) != canon.end()) continue;
            canon.push_back(key);
#ifndef _WIN32
            ::chmod(d.c_str(), 0700);
#endif
            dirs_.push_back(d);
        }
        std::vector<std::filesystem::path> to_remove;
        if (!dirs_.empty()) {
            enabled_ = true;
            scan_existing_locked(to_remove);
        }
        reinit_in_progress_ = false;
        lk.unlock();
        finish_removals(to_remove);
        flush_cv_.notify_all();
    }

    void set_max_bytes(uint64_t max_bytes) {
        std::vector<std::filesystem::path> to_remove;
        {
            std::lock_guard<std::mutex> lk(mu_);
            max_bytes_ = max_bytes;
            evict_locked(to_remove);
        }
        finish_removals(to_remove);
    }

    bool enabled() const {
        std::lock_guard<std::mutex> lk(mu_);
        return enabled_;
    }

    uint64_t model_fingerprint() const {
        std::lock_guard<std::mutex> lk(mu_);
        return model_fingerprint_;
    }

    size_t entry_count() const {
        return entry_count_.load(std::memory_order_relaxed);
    }

    size_t pending_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_.size() + (in_flight_ ? 1u : 0u);
    }

    uint64_t pending_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_bytes_;
    }

    uint64_t async_drops() const {
        return async_drops_.load(std::memory_order_relaxed);
    }

    int num_dirs() const {
        std::lock_guard<std::mutex> lk(mu_);
        return (int)dirs_.size();
    }

    uint64_t total_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return total_bytes_;
    }

    SsdCacheStats stats() const {
        SsdCacheStats s;
        {
            std::lock_guard<std::mutex> lk(mu_);
            s.num_stripes = (int)dirs_.size();
        }
        s.saves = saves_.load(std::memory_order_relaxed);
        s.loads = loads_.load(std::memory_order_relaxed);
        s.bytes_written = bytes_written_.load(std::memory_order_relaxed);
        s.bytes_read = bytes_read_.load(std::memory_order_relaxed);
        s.write_ns = write_ns_.load(std::memory_order_relaxed);
        s.read_ns = read_ns_.load(std::memory_order_relaxed);
        return s;
    }

    bool has_exact_snapshot(const std::vector<int32_t>& tokens) const {
        if (tokens.empty()) return false;
        uint64_t th = compute_ds_ssd_token_hash(tokens.data(), tokens.size());
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return false;
        if (find_exact_locked(th, tokens) >= 0) return true;
        return find_pending_or_inflight_exact_locked(th, tokens);
    }

    // Returns the longest exact snapshot length strictly less than prompt.size() (>= min_match_len), or 0.
    int peek_best_match(const std::vector<int32_t>& prompt, int min_match_len = 1024) const {
        if (prompt.size() <= (size_t)std::max(1, min_match_len)) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_) return 0;
        size_t best_len = 0;
        auto consider = [&](const std::vector<int32_t>& toks) {
            size_t elen = toks.size();
            if (elen < (size_t)min_match_len || elen >= prompt.size() || elen <= best_len) return;
            if (std::memcmp(toks.data(), prompt.data(), elen * sizeof(int32_t)) == 0) {
                best_len = elen;
            }
        };
        for (const auto& e : entries_) consider(e.tokens);
        if (in_flight_) consider(in_flight_->tokens);
        for (const auto& p : pending_) {
            if (p) consider(p->tokens);
        }
        return (int)best_len;
    }

    // Non-blocking bounded async save. Returns true if enqueued for background disk persistence,
    // or false if disabled, duplicate (already on disk/queued/in-flight), oversized, or queue full.
    bool save_async(std::vector<int32_t> tokens,
                    std::vector<uint8_t> payload,
                    std::function<void(bool, double)> on_done = nullptr) {
        if (tokens.empty() || payload.empty()) return false;
        const uint64_t th = compute_ds_ssd_token_hash(tokens.data(), tokens.size());
        const uint64_t fsz = (uint64_t)sizeof(DeepSeekSsdSlotHeader) +
                             (uint64_t)tokens.size() * sizeof(int32_t) +
                             (uint64_t)payload.size();
        const uint64_t mem_bytes = (uint64_t)tokens.size() * sizeof(int32_t) +
                                   (uint64_t)payload.size();

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!enabled_ || stop_ || reinit_in_progress_) return false;
            if (max_bytes_ > 0 && fsz > max_bytes_) return false;

            int existing = find_exact_locked(th, tokens);
            if (existing >= 0) {
                entries_[(size_t)existing].last_used_ts = ++clock_;
                return false;
            }
            if (find_pending_or_inflight_exact_locked(th, tokens)) {
                return false;
            }

            const size_t queued_total = pending_.size() + (in_flight_ ? 1u : 0u);
            if ((max_pending_entries_ > 0 && queued_total >= max_pending_entries_) ||
                (max_pending_bytes_ > 0 && pending_bytes_ + mem_bytes > max_pending_bytes_)) {
                async_drops_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }

            if (!ensure_writer_started_locked()) {
                async_drops_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }

            auto job = std::make_shared<PendingWrite>();
            job->dst = entry_path_for(th, tokens.size());
            job->tokens = std::move(tokens);
            job->payload = std::move(payload);
            job->token_hash = th;
            job->file_bytes = fsz;
            job->mem_bytes = mem_bytes;
            job->on_done = std::move(on_done);
            pending_bytes_ += mem_bytes;
            pending_.push_back(std::move(job));
        }
        cv_.notify_one();
        return true;
    }

    bool save(const std::vector<int32_t>& tokens, const std::vector<uint8_t>& payload) {
        if (tokens.empty() || payload.empty()) return false;
        const uint64_t th = compute_ds_ssd_token_hash(tokens.data(), tokens.size());
        const uint64_t fsz = (uint64_t)sizeof(DeepSeekSsdSlotHeader) +
                             (uint64_t)tokens.size() * sizeof(int32_t) +
                             (uint64_t)payload.size();

        std::filesystem::path dst;
        uint64_t fp = 0;
        uint64_t gen = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (!enabled_ || reinit_in_progress_) return false;
            if (max_bytes_ > 0 && fsz > max_bytes_) return false;
            dst = entry_path_for(th, tokens.size());

            // Wait if an async or sync write for the same path is queued or in-flight to avoid concurrent renames.
            flush_cv_.wait(lk, [&]() {
                return stop_ || reinit_in_progress_ || !enabled_ ||
                       (!has_pending_or_inflight_path_locked(dst) && !has_sync_inflight_path_locked(dst) &&
                        !has_pending_removal_path_locked(dst));
            });
            if (!enabled_ || reinit_in_progress_) return false;
            if (max_bytes_ > 0 && fsz > max_bytes_) return false;

            int existing = find_exact_locked(th, tokens);
            if (existing >= 0) {
                entries_[(size_t)existing].last_used_ts = ++clock_;
                touch_file(entries_[(size_t)existing].path);
                return true;
            }
            dst = entry_path_for(th, tokens.size());
            fp = model_fingerprint_;
            gen = generation_;
            ++active_sync_writes_;
            sync_in_flight_paths_.push_back(dst);
        }

        struct SyncWriteGuard {
            DeepSeekSsdSlotCache* self;
            const std::filesystem::path& dst;
            bool active = true;
            ~SyncWriteGuard() {
                if (!active) return;
                {
                    std::lock_guard<std::mutex> lk(self->mu_);
                    self->remove_sync_inflight_path_locked(dst);
                    if (self->active_sync_writes_ > 0) --self->active_sync_writes_;
                }
                self->flush_cv_.notify_all();
            }
        } sync_guard{this, dst, true};

        DiskWriteResult res = write_snapshot_file(dst, fp, th, tokens, payload);

        bool committed = false;
        std::vector<std::filesystem::path> to_remove;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (res.ok && enabled_ && gen == generation_) {
                committed = commit_entry_locked(tokens, th, res.dst, res.file_bytes, res.elapsed_ns, to_remove);
            } else if (res.ok) {
                queue_removal_locked(to_remove, res.dst);
            }
            remove_sync_inflight_path_locked(dst);
            if (active_sync_writes_ > 0) --active_sync_writes_;
            sync_guard.active = false;
        }
        finish_removals(to_remove);
        flush_cv_.notify_all();
        return committed;
    }

    bool load_best_match(const std::vector<int32_t>& prompt,
                         std::vector<int32_t>& out_tokens,
                         std::vector<uint8_t>& out_payload,
                         int min_match_len = 1024) {
        if (prompt.size() <= (size_t)std::max(1, min_match_len)) return false;
        std::unique_lock<std::mutex> lk(mu_);
        if (!enabled_) return false;

        // Check in-memory queued/in-flight snapshots first (read-your-writes without waiting for fsync).
        std::shared_ptr<const PendingWrite> best_mem;
        size_t best_mem_len = 0;
        auto consider_mem = [&](const std::shared_ptr<const PendingWrite>& w) {
            if (!w) return;
            size_t elen = w->tokens.size();
            if (elen < (size_t)min_match_len || elen >= prompt.size() || elen <= best_mem_len) return;
            if (std::memcmp(w->tokens.data(), prompt.data(), elen * sizeof(int32_t)) == 0) {
                best_mem = w;
                best_mem_len = elen;
            }
        };
        consider_mem(in_flight_);
        for (const auto& p : pending_) consider_mem(p);

        std::vector<size_t> cands;
        for (size_t i = 0; i < entries_.size(); ++i) {
            size_t elen = entries_[i].tokens.size();
            if (elen < (size_t)min_match_len || elen >= prompt.size()) continue;
            if (std::memcmp(entries_[i].tokens.data(), prompt.data(), elen * sizeof(int32_t)) == 0) {
                cands.push_back(i);
            }
        }
        std::sort(cands.begin(), cands.end(), [&](size_t a, size_t b) {
            if (entries_[a].tokens.size() != entries_[b].tokens.size()) {
                return entries_[a].tokens.size() > entries_[b].tokens.size();
            }
            return entries_[a].last_used_ts > entries_[b].last_used_ts;
        });

        // If an in-memory pending/in-flight snapshot is at least as long as the best on-disk match, serve it directly.
        if (best_mem && (cands.empty() || best_mem_len >= entries_[cands[0]].tokens.size())) {
            lk.unlock();
            out_tokens = best_mem->tokens;
            out_payload = best_mem->payload;
            loads_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        if (cands.empty()) return false;

        std::vector<size_t> bad_indices;
        bool loaded = false;
        for (size_t idx : cands) {
            if (best_mem && entries_[idx].tokens.size() <= best_mem_len) {
                // Remaining disk candidates are no longer than our verified in-memory match.
                break;
            }
            const uint64_t t0 = now_ns();
            const auto& e = entries_[idx];
            uint64_t fsz = 0;
            int fd = open_read_regular(e.path, fsz);
            if (fd < 0) { bad_indices.push_back(idx); continue; }

            DeepSeekSsdSlotHeader hdr{};
            if (fsz < sizeof(hdr) || !read_all_fd(fd, &hdr, sizeof(hdr))) {
                ::close(fd);
                bad_indices.push_back(idx);
                continue;
            }
            uint64_t tok_bytes = (uint64_t)hdr.num_tokens * sizeof(int32_t);
            if (std::memcmp(hdr.magic, "WGDS0001", 8) != 0 ||
                hdr.version != 1u ||
                hdr.model_fingerprint != model_fingerprint_ ||
                hdr.num_tokens != (uint32_t)e.tokens.size() ||
                hdr.token_hash != e.token_hash ||
                hdr.payload_bytes == 0u ||
                tok_bytes > fsz || hdr.payload_bytes > fsz ||
                sizeof(hdr) + tok_bytes > fsz ||
                fsz - (sizeof(hdr) + tok_bytes) != hdr.payload_bytes) {
                ::close(fd);
                bad_indices.push_back(idx);
                continue;
            }
            std::vector<int32_t> toks((size_t)hdr.num_tokens);
            std::vector<uint8_t> payload((size_t)hdr.payload_bytes);
            bool rd_ok = read_all_fd(fd, toks.data(), (size_t)tok_bytes) &&
                         read_all_fd(fd, payload.data(), (size_t)hdr.payload_bytes);
#if defined(POSIX_FADV_DONTNEED)
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            ::close(fd);
            if (!rd_ok ||
                std::memcmp(toks.data(), prompt.data(), (size_t)tok_bytes) != 0 ||
                compute_ds_ssd_checksum(hdr, toks.data(), toks.size(), payload.data(), payload.size()) != hdr.payload_checksum) {
                bad_indices.push_back(idx);
                continue;
            }

            entries_[idx].last_used_ts = ++clock_;
            touch_file(entries_[idx].path);
            loads_.fetch_add(1, std::memory_order_relaxed);
            bytes_read_.fetch_add(fsz, std::memory_order_relaxed);
            read_ns_.fetch_add(now_ns() - t0, std::memory_order_relaxed);
            out_tokens = std::move(toks);
            out_payload = std::move(payload);
            loaded = true;
            break;
        }

        std::vector<std::filesystem::path> to_remove;
        if (!bad_indices.empty()) {
            std::sort(bad_indices.rbegin(), bad_indices.rend());
            for (size_t bi : bad_indices) {
                queue_removal_locked(to_remove, std::move(entries_[bi].path));
                total_bytes_ = (total_bytes_ > entries_[bi].file_bytes)
                    ? (total_bytes_ - entries_[bi].file_bytes) : 0;
                entries_.erase(entries_.begin() + (ptrdiff_t)bi);
            }
            entry_count_.store(entries_.size(), std::memory_order_relaxed);
        }
        lk.unlock();
        finish_removals(to_remove);
        if (!loaded && best_mem) {
            out_tokens = best_mem->tokens;
            out_payload = best_mem->payload;
            loads_.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
        return loaded;
    }
};

} // namespace ink
