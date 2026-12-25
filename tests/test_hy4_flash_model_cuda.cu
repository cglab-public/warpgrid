#include "hy4_cuda_test_util.hpp"
#include "models/hy4_flash/cuda/model.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace hy4_cuda_test;

namespace {

/** Token ids and upstream last-position logits for several prompt lengths. */
struct TextGolden {
    std::vector<int32_t> tokens;
    std::vector<int32_t> lengths;
    std::vector<float> logits;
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
    }

    std::vector<float> row(size_t i) const {
        return {logits.begin() + static_cast<std::ptrdiff_t>(i * vocab), logits.begin() + static_cast<std::ptrdiff_t>((i + 1u) * vocab)};
    }
};

int32_t best(const std::vector<float>& v) {
    return static_cast<int32_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

void compare(const std::vector<float>& got, const std::vector<float>& want, double limit, const std::string& what) {
    const double err = relative_error(got, want);
    char text[160];
    std::snprintf(text, sizeof(text), " rel_err=%.2e top=%d/%d", err, best(got), best(want));
    check(err < limit, what + text);
}

void test_text_logits(ink::Hy4FlashModel& m, const TextGolden& g) {
    std::vector<float> got;
    for (size_t i = 0u; i < g.lengths.size(); ++i) {
        m.reset_cache(0);
        const auto t0 = std::chrono::steady_clock::now();
        m.forward_logits(g.tokens.data(), g.lengths[i], 0, got, 0);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        compare(got, g.row(i), 0.05, "prompt of " + std::to_string(g.lengths[i]) + " tokens, " + std::to_string(ms) + " ms,");
    }
}

void test_token_by_token(ink::Hy4FlashModel& m, const TextGolden& g, int limit) {
    std::vector<float> got;
    m.reset_cache(1);
    size_t next = 0u;
    for (int t = 0; t < limit; ++t) {
        m.forward_logits(g.tokens.data() + t, 1, t, got, 1);
        if (next < g.lengths.size() && g.lengths[next] == t + 1) {
            compare(got, g.row(next++), 0.05, "one token at a time up to " + std::to_string(t + 1));
        }
    }
}

void test_greedy_and_batch(ink::Hy4FlashModel& m, const TextGolden& g) {
    const int L = 64;
    std::vector<int32_t> alone;
    m.reset_cache(0);
    int32_t tok = m.forward_and_greedy(g.tokens.data(), L, 0, 0);
    for (int i = 0; i < 12; ++i) {
        alone.push_back(tok);
        tok = m.forward_and_greedy(&tok, 1, L + i, 0);
    }
    m.reset_cache(0);
    m.reset_cache(1);
    std::vector<int32_t> last = {m.forward_and_greedy(g.tokens.data(), L, 0, 0), m.forward_and_greedy(g.tokens.data(), L, 0, 1)};
    const std::vector<int32_t> slots = {0, 1};
    std::vector<int32_t> a, b;
    for (int i = 0; i < 12; ++i) {
        a.push_back(last[0]);
        b.push_back(last[1]);
        const std::vector<int32_t> pos = {L + i, L + i};
        std::vector<int32_t> out(2u);
        m.forward_batch_decode_greedy(last.data(), slots.data(), pos.data(), 2, out.data());
        last = out;
    }
    check(a == b, "equal slots of a batch give equal tokens");
    check(a == alone, "batched greedy tokens equal single-slot tokens");
}

void test_draft_and_verify(ink::Hy4FlashModel& m, const TextGolden& g) {
    check(m.dfly_active(), "DFly2.1 drafter loaded");
    const int L = 64, k = 7;
    m.reset_cache(0);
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
    m.reset_cache(0);
    m.forward_and_greedy(g.tokens.data(), L, 0, 0);
    std::vector<int32_t> serial;
    for (size_t i = 0u; i < block.size(); ++i) {
        serial.push_back(m.forward_and_greedy(&block[i], 1, L + static_cast<int>(i), 0));
    }
    check(verified == serial, "speculative verification equals serial decoding");
}

}

int main() {
    const char* dir = std::getenv("HY4_TEST_TRUNCATED_DIR");
    const char* golden = std::getenv("HY4_TEST_TEXT_GOLDEN");
    if (dir == nullptr || golden == nullptr) {
        std::printf("Hy4.1-flash model CUDA tests: skipped, set HY4_TEST_TRUNCATED_DIR and HY4_TEST_TEXT_GOLDEN\n");
        return 0;
    }
    run("model", [&] {
        const TextGolden g(golden);
        ink::Hy4FlashModel m;
        m.draft_k = std::getenv("HY4_TEST_DRAFT") != nullptr ? 7 : 0;
        const auto t0 = std::chrono::steady_clock::now();
        m.load(dir, 4096, 512, 2);
        std::printf("loaded in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        run("text logits", [&] { test_text_logits(m, g); });
        run("token by token", [&] { test_token_by_token(m, g, 65); });
        run("greedy and batch", [&] { test_greedy_and_batch(m, g); });
        if (m.draft_k > 0) run("draft and verify", [&] { test_draft_and_verify(m, g); });
    });
    std::printf("Hy4.1-flash model CUDA tests: %s (%d failed)\n", g_failed == 0 ? "ok" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
