#pragma once
#include "models/hy4_flash/reference.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ink {
namespace hy4_flash_batch {

/** Largest number of packed token rows the weight-sharing CUDA kernels accept in one forward pass. */
inline constexpr int kMaxRows = 16;

/** Packed multi-slot forward plan: `n_seqs` slots contributing consecutive token rows. */
struct RowPlan {
    int n_seqs = 0;
    int n_rows = 0;
    std::vector<int32_t> tokens;
    std::vector<int32_t> row_pos;
    std::vector<int32_t> row_slot;
    std::vector<int32_t> seq_slot;
    std::vector<int32_t> seq_pos;
    std::vector<int32_t> seq_len;
    std::vector<int32_t> seq_off;

    /** Returns one past the highest position written by any row. */
    int max_end() const noexcept {
        int m = 0;
        for (int s = 0; s < n_seqs; ++s) m = std::max(m, seq_pos[static_cast<size_t>(s)] + seq_len[static_cast<size_t>(s)]);
        return m;
    }
};

/** Builds a validated plan; `lens == nullptr` means one token per slot. Throws on aliased slots or out-of-range rows. */
inline RowPlan make_row_plan(
    const int32_t* tokens, const int32_t* slots, const int32_t* positions, const int32_t* lens,
    int n_seqs, int max_slots, int max_seq_len) {
    RowPlan p;
    p.n_seqs = n_seqs;
    std::vector<bool> used(static_cast<size_t>(std::max(0, max_slots)), false);
    for (int s = 0; s < n_seqs; ++s) {
        const int slot = slots[s];
        const int pos = positions[s];
        const int len = lens != nullptr ? lens[s] : 1;
        if (slot < 0 || slot >= max_slots) throw std::runtime_error("Hy4Flash batch: slot out of range");
        if (used[static_cast<size_t>(slot)]) throw std::runtime_error("Hy4Flash batch: slot appears twice");
        if (len <= 0 || pos < 0 || pos > max_seq_len - len) {
            throw std::runtime_error("Hy4Flash batch: rows exceed max_seq_len");
        }
        used[static_cast<size_t>(slot)] = true;
        p.seq_slot.push_back(slot);
        p.seq_pos.push_back(pos);
        p.seq_len.push_back(len);
        p.seq_off.push_back(p.n_rows);
        for (int t = 0; t < len; ++t) {
            p.tokens.push_back(tokens[p.n_rows + t]);
            p.row_pos.push_back(pos + t);
            p.row_slot.push_back(slot);
        }
        p.n_rows += len;
    }
    return p;
}

/** Splits `n_seqs` slots into consecutive `[first, last)` groups of at most `max_rows` rows each. */
inline std::vector<std::pair<int, int>> partition_rows(const int32_t* lens, int n_seqs, int max_rows) {
    std::vector<std::pair<int, int>> groups;
    int first = 0;
    int rows = 0;
    for (int s = 0; s < n_seqs; ++s) {
        const int len = lens != nullptr ? lens[s] : 1;
        if (s > first && rows + len > max_rows) {
            groups.emplace_back(first, s);
            first = s;
            rows = 0;
        }
        rows += len;
    }
    if (n_seqs > first) groups.emplace_back(first, n_seqs);
    return groups;
}

/** Caps draft width `k` so that `B` slots of `k + 1` rows verify in a single packed forward pass; 0 disables drafting. */
inline int packed_draft_k(int B, int k) noexcept {
    if (B <= 0 || k <= 0) return 0;
    return std::max(0, std::min(k, kMaxRows / B - 1));
}

/** Serializes `[slots | positions | lens | tokens]` for the TP control link. */
inline std::vector<int32_t> pack_wire(
    const int32_t* tokens, const int32_t* slots, const int32_t* positions, const int32_t* lens, int n_seqs) {
    std::vector<int32_t> w(slots, slots + n_seqs);
    w.insert(w.end(), positions, positions + n_seqs);
    int rows = 0;
    for (int s = 0; s < n_seqs; ++s) {
        const int len = lens != nullptr ? lens[s] : 1;
        w.push_back(len);
        rows += len;
    }
    w.insert(w.end(), tokens, tokens + rows);
    return w;
}

/** Borrowed view over a `pack_wire` payload. */
struct WireView {
    const int32_t* slots = nullptr;
    const int32_t* positions = nullptr;
    const int32_t* lens = nullptr;
    const int32_t* tokens = nullptr;
};

/** Parses a `pack_wire` payload, throwing when its size does not match its declared row lengths. */
inline WireView unpack_wire(const std::vector<int32_t>& wire, int n_seqs) {
    if (n_seqs <= 0 || wire.size() < static_cast<size_t>(n_seqs) * 3u) {
        throw std::runtime_error("Hy4Flash batch: truncated TP payload");
    }
    WireView v;
    v.slots = wire.data();
    v.positions = v.slots + n_seqs;
    v.lens = v.positions + n_seqs;
    v.tokens = v.lens + n_seqs;
    size_t rows = 0;
    for (int s = 0; s < n_seqs; ++s) {
        if (v.lens[s] <= 0) throw std::runtime_error("Hy4Flash batch: invalid TP row length");
        rows += static_cast<size_t>(v.lens[s]);
    }
    if (wire.size() != static_cast<size_t>(n_seqs) * 3u + rows) {
        throw std::runtime_error("Hy4Flash batch: TP payload size mismatch");
    }
    return v;
}

/** Writes `tokens[0..len)` at `pos` in one slot's token history, padding any gap with `pad_id`. */
inline void record_tokens(std::vector<int32_t>& history, const int32_t* tokens, int len, int pos, int32_t pad_id) {
    const size_t end = static_cast<size_t>(pos) + static_cast<size_t>(len);
    if (history.size() < end) history.resize(end, pad_id);
    std::copy(tokens, tokens + len, history.begin() + pos);
}

/** Hash parameters of one Engram layer. */
struct EngramHashSpec {
    const int32_t* token_map = nullptr;
    int vocab_size = 0;
    int32_t pad_mapped_id = 0;
    int32_t pad_id = 0;
    const int64_t* multipliers = nullptr;
    const int64_t* primes = nullptr;
    const int64_t* offsets = nullptr;
    int max_ngram = 0;
    int heads_per_ngram = 0;

    int heads() const noexcept { return (max_ngram - 1) * heads_per_ngram; }
};

/** Computes Engram buckets `[len, heads]` for `history[pos .. pos+len)` using only that slot's n-gram context. */
inline void engram_row_hashes(
    const std::vector<int32_t>& history, int pos, int len, const EngramHashSpec& spec,
    std::vector<int32_t>& scratch, int32_t* out) {
    const int start = std::max(0, pos - (spec.max_ngram - 1));
    const int win = pos + len - start;
    const size_t heads = static_cast<size_t>(spec.heads());
    scratch.resize(static_cast<size_t>(win) * heads);
    hy4_flash_ref::compute_engram_hashes_seq(
        history.data() + start, win, spec.token_map, spec.vocab_size, spec.pad_mapped_id, spec.pad_id,
        spec.multipliers, spec.primes, spec.offsets, spec.max_ngram, spec.heads_per_ngram, scratch.data());
    std::memcpy(
        out, scratch.data() + static_cast<size_t>(pos - start) * heads,
        static_cast<size_t>(len) * heads * sizeof(int32_t));
}

/** Returns how many drafted tokens `tokens[1..len)` match the greedy targets `out[0..len-1)`. */
inline int accepted_prefix(const int32_t* tokens, const int32_t* out, int len) {
    int a = 0;
    while (a + 1 < len && out[a] == tokens[a + 1]) ++a;
    return a;
}

}
}
