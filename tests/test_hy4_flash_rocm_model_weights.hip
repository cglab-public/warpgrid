#include "models/hy4_flash/rocm/model.hpp"
#include "models/hy4_flash/vision.hpp"
#include "test_hy4_flash_rocm_common.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace {

using hy4_rocm_test::check;
using Ids = std::vector<int32_t>;
using Logits = std::vector<float>;

ink::Hy4FlashModel g_model;
ink::Tokenizer g_tok;

/** Returns `n` tokens of varied text; different seeds give different texts. */
Ids text_ids(int seed, size_t n) {
    std::string text;
    for (int i = 0; i < static_cast<int>(n) / 8; ++i) {
        text += "[" + std::to_string(i) + "] node " + std::to_string((i * 37 + seed) % 101) + " reported level " +
                std::to_string((i * i * 13 + seed) % 997) + "\n";
    }
    Ids ids = g_tok.encode(text, false);
    ids.resize(std::min(n, ids.size()));
    return ids;
}

bool same(const Logits& a, const Logits& b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int32_t argmax(const Logits& l) { return static_cast<int32_t>(std::max_element(l.begin(), l.end()) - l.begin()); }

Logits prefill(const Ids& ids, int slot) {
    Logits l;
    g_model.reset_cache(slot);
    g_model.forward_logits(ids.data(), static_cast<int>(ids.size()), 0, l, slot);
    return l;
}

Logits step(int32_t token, int pos, int slot) {
    Logits l;
    g_model.forward_logits(&token, 1, pos, l, slot);
    return l;
}

/** Prefill in pieces of 16 rows, which take the same attention path as single steps. */
Logits prefill_by_rows(const Ids& ids, int slot) {
    Logits l;
    const int n = static_cast<int>(ids.size());
    g_model.reset_cache(slot);
    for (int p = 0; p < n; p += 16) g_model.forward_logits(ids.data() + p, std::min(16, n - p), p, l, slot);
    return l;
}

/** Length of `a - b` relative to the length of `b`; infinite when the sizes differ or a value is not finite. */
double relative_difference(const Logits& a, const Logits& b) {
    if (a.size() != b.size()) return HUGE_VAL;
    double difference = 0.0, whole = 0.0;
    for (size_t i = 0; i < b.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        difference += d * d;
        whole += static_cast<double>(b[i]) * b[i];
    }
    const double r = std::sqrt(difference / whole);
    return std::isfinite(r) ? r : HUGE_VAL;
}

/** Greedy continuation of `n` tokens after a prefill that ended with `logits`; `each` receives the logits of every step. */
Ids decode(Logits logits, int pos, int n, int slot, std::vector<Logits>* each = nullptr) {
    Ids out;
    for (int i = 0; i < n; ++i) {
        out.push_back(argmax(logits));
        logits = step(out.back(), pos + i, slot);
        if (each != nullptr) each->push_back(logits);
    }
    return out;
}

void test_rows_match_single_steps() {
    const Ids ids = text_ids(1, 2300);
    for (const size_t n : {size_t{40}, size_t{530}, size_t{2060}, ids.size()}) {
        const Ids head(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(n));
        const Logits want = prefill_by_rows(head, 0);
        prefill_by_rows(Ids(head.begin(), head.end() - 20), 0);
        Logits got;
        for (size_t i = n - 20u; i < n; ++i) got = step(head[i], static_cast<int>(i), 0);
        check(("pieces of 16 rows equal single steps at " + std::to_string(n) + " tokens").c_str(), same(want, got));
    }
}

/**
 * Compares a prefill in chunks with the same tokens in pieces of 16 rows, on both sides of the sparse limit. The chunks start after
 * 100 tokens, so one of them crosses the limit. The two attention paths round some products differently, so the logits agree only on
 * average: the mean difference is 0.171 for a correct build and 0.464 when the rows after the limit get the wrong rotary positions. A
 * fault as small as a window that lacks one key stays below the limit; the test of the attention kernel finds it.
 */
void test_chunks_agree_with_rows() {
    constexpr double kLimit = 0.25;
    const Ids ids = text_ids(8, 2432);
    std::vector<Logits> rows;
    g_model.reset_cache(0);
    for (size_t p = 0; p < ids.size(); p += 16) {
        rows.emplace_back();
        g_model.forward_logits(ids.data() + p, 16, static_cast<int>(p), rows.back(), 0);
    }
    const auto agree = [&](const char* name, size_t first, size_t apart) {
        double sum = 0.0, largest = 0.0;
        for (size_t i = 0; i < 12; ++i) {
            const size_t n = first + i * apart;
            Logits chunks;
            g_model.reset_cache(0);
            g_model.forward_logits(ids.data(), 100, 0, chunks, 0);
            g_model.forward_logits(ids.data() + 100, static_cast<int>(n) - 100, 100, chunks, 0);
            const double r = relative_difference(chunks, rows[n / 16u - 1u]);
            sum += r;
            largest = std::max(largest, r);
        }
        printf("%s: mean difference %.4f, largest %.4f\n", name, sum / 12.0, largest);
        check(name, sum / 12.0 <= kLimit);
    };
    agree("chunks agree with pieces of 16 rows below the sparse limit", 160, 160);
    agree("chunks agree with pieces of 16 rows across the sparse limit", 2080, 32);
}

void test_rollback(size_t length) {
    const Ids ids = text_ids(2, length);
    const int P = static_cast<int>(ids.size());
    const std::string at = " at " + std::to_string(P) + " tokens";
    std::vector<Logits> want;
    const Ids gen = decode(prefill(ids, 0), P, 12, 0, &want);
    Ids want_drafts(5);
    Ids kept(ids);
    kept.insert(kept.end(), gen.begin(), gen.begin() + 3);
    prefill(kept, 0);
    g_model.draft_tokens(gen[3], P + 3, 5, want_drafts.data(), 0);
    prefill(ids, 0);
    Ids block(8);
    for (int i = 0; i < 8; ++i) block[static_cast<size_t>(i)] = i < 3 ? gen[static_cast<size_t>(i)] : (gen[static_cast<size_t>(i)] + 1000) % 100000;
    Ids out(8);
    g_model.forward_verify_greedy(block.data(), 8, P, out.data(), 0);
    check(("verify accepts the true prefix" + at).c_str(), out[0] == gen[1] && out[1] == gen[2] && out[2] == gen[3]);
    Ids drafts(5);
    g_model.draft_tokens(gen[3], P + 3, 5, drafts.data(), 0);
    check(("drafts after a rollback equal drafts after a prefill" + at).c_str(), drafts == want_drafts);
    bool equal = true;
    for (int i = 3; i < 12; ++i) equal = same(step(gen[static_cast<size_t>(i)], P + i, 0), want[static_cast<size_t>(i)]) && equal;
    check(("decode after a rollback equals plain decode" + at).c_str(), equal);
}

/** Checks over 24 positions that the target accepts a third of the first drafts, and more than repeating the anchor gives. */
void test_drafts_are_accepted(size_t length) {
    constexpr int kSteps = 24;
    const Ids ids = text_ids(7, length);
    Logits logits = prefill(ids, 0);
    int accepted = 0, repeated = 0;
    for (int i = 0; i < kSteps; ++i) {
        const int pos = static_cast<int>(ids.size()) + i;
        const int32_t anchor = argmax(logits);
        int32_t draft = -1;
        g_model.draft_tokens(anchor, pos, 1, &draft, 0);
        logits = step(anchor, pos, 0);
        accepted += draft == argmax(logits);
        repeated += anchor == argmax(logits);
    }
    printf("first drafts at %zu tokens: %d of %d accepted, repeating the anchor gives %d\n", ids.size(), accepted, kSteps, repeated);
    check(("the target accepts drafts at " + std::to_string(ids.size()) + " tokens").c_str(), 3 * accepted >= kSteps && accepted > repeated);
}

void test_slot_reuse_and_batches() {
    const Ids a = text_ids(3, 700), b = text_ids(4, 900);
    const Logits want = prefill(a, 0);
    prefill(b, 0);
    check("a reused slot equals a fresh slot", same(prefill(a, 0), want));
    Logits part;
    g_model.reset_cache(3);
    g_model.forward_logits(b.data(), 300, 0, part, 3);
    check("a slot reused after a stopped prefill equals a fresh slot", same(prefill(a, 3), want));

    const Logits other = prefill(b, 1);
    const Ids tokens = {argmax(want), argmax(other), argmax(want)}, slots = {0, 1, 3};
    const Ids positions = {static_cast<int32_t>(a.size()), static_cast<int32_t>(b.size()), static_cast<int32_t>(a.size())};
    Logits batch;
    g_model.forward_batch_decode_logits(tokens.data(), slots.data(), positions.data(), 3, batch);
    const auto V = static_cast<std::ptrdiff_t>(g_model.cfg.vocab_size);
    prefill(a, 0);
    prefill(b, 1);
    const Logits s0 = step(tokens[0], positions[0], 0), s1 = step(tokens[1], positions[1], 1);
    check("slot 0 of a batch equals a single step", same(Logits(batch.begin(), batch.begin() + V), s0));
    check("slot 1 of a batch equals a single step", same(Logits(batch.begin() + V, batch.begin() + 2 * V), s1));
    check("slot 3 of a batch equals slot 0", same(Logits(batch.begin() + 2 * V, batch.end()), s0));
}

void test_images() {
    const auto solid = [](uint8_t r, uint8_t g, uint8_t b) {
        std::vector<uint8_t> rgb;
        for (int i = 0; i < 224 * 224; ++i) rgb.insert(rgb.end(), {r, g, b});
        ink::PreprocessedImage image = ink::hy4_vision::preprocess_rgb(rgb.data(), 224, 224, g_model.vision.cfg);
        image.content_hash = 1u + r + 256u * g + 65536u * b;
        return image;
    };
    const ink::PreprocessedImage red = solid(255, 0, 0), blue = solid(0, 0, 255);
    Ids ids = text_ids(5, 30);
    ids.insert(ids.end(), static_cast<size_t>(red.num_tokens()), g_tok.image_token_id);
    const Ids tail = text_ids(6, 20);
    ids.insert(ids.end(), tail.begin(), tail.end());
    const auto with_image = [&](const ink::PreprocessedImage& image, int slot) {
        g_model.reset_cache(slot);
        g_model.prepare_slot_vision(slot, {image}, ids, g_tok.image_token_id);
        Logits l;
        g_model.forward_logits(ids.data(), static_cast<int>(ids.size()), 0, l, slot);
        return l;
    };
    const Logits plain = prefill(ids, 0);
    const Logits red_alone = with_image(red, 0), blue_alone = with_image(blue, 0);
    check("an image changes the logits", !same(plain, red_alone) && !same(red_alone, blue_alone));
    check("a reset slot forgets its image", same(prefill(ids, 0), plain));
    const Logits red_slot = with_image(red, 0), blue_slot = with_image(blue, 1);
    check("slots keep their own image", same(red_slot, red_alone) && same(blue_slot, blue_alone));
    const int32_t token = argmax(red_slot);
    const Logits red_next = step(token, static_cast<int>(ids.size()), 0);
    with_image(red, 2);
    check("decode after an image does not depend on the slot", same(step(token, static_cast<int>(ids.size()), 2), red_next));
}

}

/** Usage: `test_hy4_flash_rocm_model_weights <FITQ2 checkpoint>`. */
int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s <checkpoint>\n", argv[0]);
        return 2;
    }
    g_tok.load(std::string(argv[1]) + "/tokenizer.json");
    g_tok.set_chat_template(ink::Tokenizer::ChatTemplate::Hy4Flash);
    g_model.draft_k = 7;
    g_model.load(argv[1], 8192, 1024, 4);
    check("drafter and vision tower are loaded", g_model.dfly_active() && g_model.has_vision());
    if (hy4_rocm_test::g_fail > 0) return hy4_rocm_test::summary("Hy4Flash ROCm model with real weights");
    test_rows_match_single_steps();
    test_chunks_agree_with_rows();
    test_rollback(600);
    test_rollback(3000);
    test_drafts_are_accepted(600);
    test_drafts_are_accepted(3000);
    test_slot_reuse_and_batches();
    test_images();
    return hy4_rocm_test::summary("Hy4Flash ROCm model with real weights");
}
