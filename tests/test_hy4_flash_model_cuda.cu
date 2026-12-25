#include "hy4_cuda_test_util.hpp"
#include "models/hy4_flash/cuda/model.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

using namespace hy4_cuda_test;

namespace {

/** Token ids and upstream last-position logits for several prompt lengths. */
struct TextGolden {
    std::vector<int32_t> tokens;
    std::vector<int32_t> lengths;
    std::vector<float> logits;
    std::vector<ink::PreprocessedImage> images;
    size_t vocab = 0u;

    explicit TextGolden(const std::string& path) {
        SafetensorsFile f;
        f.open(path);
        const auto read = [&f](const char* name, auto& out) {
            out.resize(f.info(name).nbytes / sizeof(out[0]));
            f.read_into(name, out.data(), out.size() * sizeof(out[0]));
        };
        read("tokens", tokens);
        read("lengths", lengths);
        read("logits", logits);
        vocab = logits.size() / lengths.size();
        if (!f.has("image_grids")) return;
        std::vector<int32_t> grids;
        std::vector<float> pixels;
        read("image_grids", grids);
        read("image_pixels", pixels);
        auto next = pixels.begin();
        for (size_t i = 0u; i + 1u < grids.size(); i += 2u) {
            ink::PreprocessedImage image;
            image.vit_grid_h = grids[i];
            image.vit_grid_w = grids[i + 1u];
            image.grid_h = image.vit_grid_h / 2;
            image.grid_w = image.vit_grid_w / 2;
            image.total_tokens = image.grid_h * (image.grid_w + 1);
            const auto end = next + static_cast<std::ptrdiff_t>(image.vit_grid_h) * image.vit_grid_w * 768;
            image.patches_f32.assign(next, end);
            next = end;
            images.push_back(std::move(image));
        }
    }

    /** Returns a prompt length near 512 whose next token is not part of an image. */
    int text_length(int32_t image_token) const {
        size_t n = std::min<size_t>(512u, tokens.size());
        while (n < tokens.size() && tokens[n] == image_token) ++n;
        return static_cast<int>(n);
    }

    std::vector<float> row(size_t i) const {
        return {logits.begin() + static_cast<std::ptrdiff_t>(i * vocab), logits.begin() + static_cast<std::ptrdiff_t>((i + 1u) * vocab)};
    }
};

/** Clears a slot and gives it the images of the golden prompt. */
void start_slot(ink::Hy4FlashModel& m, const TextGolden& g, int slot) {
    m.reset_cache(slot);
    if (!g.images.empty()) m.prepare_slot_vision(slot, g.images, g.tokens, m.vision_cfg.image_token_id);
}

int32_t best(const std::vector<float>& v) {
    return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

void compare(const std::vector<float>& got, const std::vector<float>& want, double limit, const std::string& what) {
    const double err = relative_error(got, want);
    char text[160];
    std::snprintf(text, sizeof(text), " rel_err=%.2e top=%d/%d", err, best(got), best(want));
    check(err < limit, what + text);
}

void test_text_logits(ink::Hy4FlashModel& m, const TextGolden& g, double limit) {
    std::vector<float> got;
    for (size_t i = 0u; i < g.lengths.size(); ++i) {
        start_slot(m, g, 0);
        const auto t0 = std::chrono::steady_clock::now();
        m.forward_logits(g.tokens.data(), g.lengths[i], 0, got, 0);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        compare(got, g.row(i), limit, "prompt of " + std::to_string(g.lengths[i]) + " tokens, " + std::to_string(ms) + " ms,");
    }
}

void test_token_by_token(ink::Hy4FlashModel& m, const TextGolden& g, int tokens, double limit) {
    std::vector<float> got;
    start_slot(m, g, 1);
    size_t next = 0u;
    for (int t = 0; t < tokens; ++t) {
        m.forward_logits(g.tokens.data() + t, 1, t, got, 1);
        if (next < g.lengths.size() && g.lengths[next] == t + 1) {
            compare(got, g.row(next++), limit, "one token at a time up to " + std::to_string(t + 1));
        }
    }
}

/** Checks that a prompt gives the same bits in the first and last slot, alone and after other prompts were prefilled. */
void test_prefill_repeats(ink::Hy4FlashModel& m, const TextGolden& g) {
    const int length = *std::max_element(g.lengths.begin(), g.lengths.end());
    std::vector<int32_t> other(g.tokens.rbegin(), g.tokens.rend());
    std::replace(other.begin(), other.end(), m.vision_cfg.image_token_id, other.front());
    std::vector<float> first, again, ignored;
    const auto prefill = [&](int slot, std::vector<float>& out) {
        start_slot(m, g, slot);
        m.forward_logits(g.tokens.data(), length, 0, out, slot);
        const int32_t next = best(out);
        m.forward_logits(&next, 1, length, out, slot);
    };
    prefill(0, first);
    for (const int slot : {0, m.max_slots - 1}) {
        for (int round = 0; round < 3; ++round) {
            for (int s = 0; round > 0 && s < m.max_slots; ++s) {
                m.reset_cache(s);
                m.forward_logits(other.data(), length - 7 * s, 0, ignored, s);
            }
            prefill(slot, again);
            check(again == first, "prefill repeats bit for bit in slot " + std::to_string(slot) + ", round " + std::to_string(round));
        }
    }
}

/** Decodes a batch in which the first and last slot have the same prompt and the slots between have others. */
void test_mixed_batch_slots(ink::Hy4FlashModel& m, const TextGolden& g) {
    const int L = g.text_length(m.vision_cfg.image_token_id), n = m.max_slots;
    std::vector<int32_t> slots(static_cast<size_t>(n)), tok(slots.size()), pos(slots.size());
    std::vector<float> out;
    for (int s = 0; s < n; ++s) {
        const bool same = s == 0 || s == n - 1;
        const int length = same ? L : 40 + 100 * s;
        std::vector<int32_t> prompt(g.tokens.begin(), g.tokens.begin() + length);
        if (!same) std::reverse(prompt.begin(), prompt.end());
        std::replace(prompt.begin(), prompt.end(), same ? -1 : m.vision_cfg.image_token_id, prompt.front());
        if (same) start_slot(m, g, s);
        else m.reset_cache(s);
        m.forward_logits(prompt.data(), length, 0, out, s);
        const auto at = static_cast<size_t>(s);
        slots[at] = s, tok[at] = best(out), pos[at] = length;
    }
    bool equal = true;
    for (int step = 0; step < 8; ++step) {
        m.forward_batch_decode_logits(tok.data(), slots.data(), pos.data(), n, out);
        const auto row = [&](int s) { return out.begin() + static_cast<std::ptrdiff_t>(s) * static_cast<std::ptrdiff_t>(g.vocab); };
        equal = equal && std::equal(row(0), row(1), row(n - 1));
        for (int s = 0; s < n; ++s) {
            tok[static_cast<size_t>(s)] = static_cast<int32_t>(std::max_element(row(s), row(s + 1)) - row(s));
            ++pos[static_cast<size_t>(s)];
        }
    }
    check(equal, "first and last slot are equal bit for bit in a mixed batch");
}

/** Prefills most of each long prompt, then decodes its last tokens alone and in a batch of two slots. */
void test_decode_after_prefill(ink::Hy4FlashModel& m, const TextGolden& g, double limit) {
    for (size_t i = 0u; i < g.lengths.size(); ++i) {
        const int end = g.lengths[i];
        const int start = end - 5;
        if (start < 1) continue;
        std::vector<float> alone, both;
        for (int slot = 0; slot < 2; ++slot) {
            start_slot(m, g, slot);
            m.forward_logits(g.tokens.data(), start, 0, alone, slot);
        }
        for (int t = start; t < end; ++t) m.forward_logits(g.tokens.data() + t, 1, t, alone, 0);
        const std::string at = " at " + std::to_string(end) + " tokens,";
        compare(alone, g.row(i), limit, "single-slot decode" + at);
        if (std::any_of(g.tokens.begin() + start, g.tokens.begin() + end, [&](int32_t id) { return id == m.vision_cfg.image_token_id; })) continue;
        start_slot(m, g, 0);
        m.forward_logits(g.tokens.data(), start, 0, alone, 0);
        const std::vector<int32_t> slots = {0, 1};
        for (int t = start; t < end; ++t) {
            const std::vector<int32_t> tok(2u, g.tokens[static_cast<size_t>(t)]), pos(2u, t);
            m.forward_batch_decode_logits(tok.data(), slots.data(), pos.data(), 2, both);
        }
        const auto middle = both.begin() + static_cast<std::ptrdiff_t>(g.vocab);
        compare({both.begin(), middle}, g.row(i), limit, "batched decode, slot 0" + at);
        compare({middle, both.end()}, g.row(i), limit, "batched decode, slot 1" + at);
    }
}

/**
 * Feeds the single-slot greedy tokens to two batched slots and compares the logits of every step. The best token must be
 * the same too, unless the two best logits are closer than the error limit.
 */
void test_batch_matches_single(ink::Hy4FlashModel& m, const TextGolden& g) {
    const int L = g.text_length(m.vision_cfg.image_token_id), steps = 12;
    const double limit = 0.011;
    std::vector<int32_t> tokens;
    std::vector<std::vector<float>> want(1u);
    start_slot(m, g, 0);
    start_slot(m, g, 1);
    m.forward_logits(g.tokens.data(), L, 0, want[0], 0);
    m.forward_logits(g.tokens.data(), L, 0, want[0], 1);
    for (int i = 0; i < steps; ++i) {
        tokens.push_back(best(want.back()));
        want.emplace_back();
        m.forward_logits(&tokens.back(), 1, L + i, want.back(), 0);
    }
    start_slot(m, g, 0);
    std::vector<float> both;
    m.forward_logits(g.tokens.data(), L, 0, both, 0);
    const std::vector<int32_t> slots = {0, 1};
    for (int i = 0; i < steps; ++i) {
        const std::vector<int32_t> tok(2u, tokens[static_cast<size_t>(i)]), pos(2u, L + i);
        m.forward_batch_decode_logits(tok.data(), slots.data(), pos.data(), 2, both);
        const auto middle = both.begin() + static_cast<std::ptrdiff_t>(g.vocab);
        const std::vector<float> a(both.begin(), middle), b(middle, both.end());
        check(a == b, "equal slots of a batch give equal logits");
        const auto& alone = want[static_cast<size_t>(i) + 1u];
        compare(a, alone, limit, "batched step " + std::to_string(i) + " against single-slot decode,");
        double square = 0.0;
        for (const float v : alone) square += static_cast<double>(v) * v;
        auto top = alone;
        std::partial_sort(top.begin(), top.begin() + 2, top.end(), std::greater<float>());
        const bool near_tie = top[0] - top[1] < limit * std::sqrt(square / static_cast<double>(alone.size()));
        check(near_tie || best(a) == best(alone), "batched step " + std::to_string(i) + " picks the single-slot token");
    }
}

void test_draft_and_verify(ink::Hy4FlashModel& m, const TextGolden& g) {
    check(m.dfly_active(), "DFly2.1 drafter loaded");
    const int L = g.text_length(m.vision_cfg.image_token_id), k = 7;
    start_slot(m, g, 0);
    const int32_t anchor = m.forward_and_greedy(g.tokens.data(), L, 0, 0);
    std::vector<int32_t> drafts(static_cast<size_t>(k), -1);
    m.draft_tokens(anchor, L, k, drafts.data(), 0);
    bool in_range = true;
    for (int32_t d : drafts) in_range = in_range && d >= 0 && d < m.cfg.vocab_size;
    check(in_range, "drafted tokens are in the vocabulary");
    std::vector<int32_t> block = {anchor};
    block.insert(block.end(), drafts.begin(), drafts.end());
    std::vector<int32_t> verified(block.size());
    m.forward_verify_greedy(block.data(), static_cast<int>(block.size()), L, verified.data(), 0);
    start_slot(m, g, 0);
    m.forward_and_greedy(g.tokens.data(), L, 0, 0);
    std::vector<int32_t> serial;
    for (size_t i = 0u; i < block.size(); ++i) {
        serial.push_back(m.forward_and_greedy(&block[i], 1, L + static_cast<int>(i), 0));
    }
    check(verified == serial, "speculative verification equals serial decoding");
}

/** Compares the logits of an INT4 checkpoint with its Engram table converted to FP8, kept in BF16, and left out. */
void test_engram_table_types(const std::string& dir, const TextGolden& g) {
    const auto logits = [&](const char* variable) {
        if (variable != nullptr) setenv(variable, "1", 1);
        ink::Hy4FlashModel m;
        m.load(dir, 4096, 512, 1);
        if (variable != nullptr) unsetenv(variable);
        std::vector<float> out;
        m.forward_logits(g.tokens.data(), g.text_length(-1), 0, out, 0);
        return out;
    };
    const auto bf16 = logits("WARPGRID_HY4_ENGRAM_BF16");
    compare(logits(nullptr), bf16, 0.02, "INT4 checkpoint, FP8 Engram table against BF16,");
    const double without = relative_error(logits("WARPGRID_HY4_ENGRAM_OFF"), bf16);
    check(without > 0.05, "INT4 checkpoint, the Engram layer changes the logits, rel_err=" + std::to_string(without));
}

}

int main() {
    const char* dir = std::getenv("HY4_TEST_TRUNCATED_DIR");
    const char* golden = std::getenv("HY4_TEST_TEXT_GOLDEN");
    if (dir == nullptr || golden == nullptr) {
        std::printf("Hy4.1-flash model CUDA tests: skipped, set HY4_TEST_TRUNCATED_DIR and HY4_TEST_TEXT_GOLDEN\n");
        return 0;
    }
    const TextGolden g(golden);
    const auto load = [&](ink::Hy4FlashModel& m, bool kv_fp8) {
        const auto t0 = std::chrono::steady_clock::now();
        m.kv_fp8 = kv_fp8;
        m.load(dir, 4096, 512, 4);
        std::printf("loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    };
    run("BF16 KV", [&] {
        ink::Hy4FlashModel m;
        load(m, false);
        test_text_logits(m, g, 0.03);
        test_token_by_token(m, g, 110, 0.03);
        test_decode_after_prefill(m, g, 0.03);
    });
    run("FP8 KV", [&] {
        ink::Hy4FlashModel m;
        m.draft_k = std::getenv("HY4_TEST_DRAFT") != nullptr ? 7 : 0;
        load(m, true);
        test_text_logits(m, g, 0.08);
        test_token_by_token(m, g, 110, 0.05);
        test_decode_after_prefill(m, g, 0.08);
        test_prefill_repeats(m, g);
        test_mixed_batch_slots(m, g);
        test_batch_matches_single(m, g);
        if (m.draft_k > 0) test_draft_and_verify(m, g);
    });
    if (const char* int4 = std::getenv("HY4_TEST_INT4_DIR"); int4 != nullptr) {
        run("INT4 Engram table", [&] { test_engram_table_types(int4, g); });
    }
    std::printf("Hy4.1-flash model CUDA tests: %s (%d failed)\n", g_failed == 0 ? "ok" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
