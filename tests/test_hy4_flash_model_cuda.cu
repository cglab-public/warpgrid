#include "hy4_cuda_test_util.hpp"
#include "models/hy4_flash/cuda/model.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <unistd.h>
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

/** Checks that a slot gives the same bits as a fresh one after a longer prompt, a stopped prefill, and images. */
void test_slot_reuse(ink::Hy4FlashModel& m, const TextGolden& g) {
    const int L = g.text_length(m.vision_cfg.image_token_id);
    std::vector<int32_t> text(g.tokens.rbegin(), g.tokens.rbegin() + L);
    std::replace(text.begin(), text.end(), m.vision_cfg.image_token_id, text.front());
    std::vector<float> fresh, got, ignored;
    const auto answer = [&](int slot, std::vector<float>& out) {
        m.forward_logits(text.data(), 200, 0, out, slot);
        for (int i = 0; i < 3; ++i) {
            const int32_t next = best(out);
            m.forward_logits(&next, 1, 200 + i, out, slot);
        }
    };
    m.reset_cache(3);
    answer(3, fresh);
    const auto reuse = [&](const char* what, int used) {
        start_slot(m, g, 2);
        m.forward_logits(g.tokens.data(), used, 0, ignored, 2);
        m.reset_cache(2);
        answer(2, got);
        check(got == fresh, std::string("a reused slot equals a fresh slot after ") + what);
    };
    reuse("a longer prompt", L);
    reuse("a prefill that stopped after 65 tokens", 65);
}

/** Rejects wrong drafts, rolls back, and compares the next steps with decoding that never drafted. */
void test_rollback(ink::Hy4FlashModel& m, const TextGolden& g) {
    const int L = g.text_length(m.vision_cfg.image_token_id), k = 7;
    std::vector<std::vector<float>> want(1u);
    std::vector<int32_t> tokens;
    start_slot(m, g, 1);
    m.forward_logits(g.tokens.data(), L, 0, want[0], 1);
    for (int i = 0; i < 10; ++i) {
        tokens.push_back(best(want.back()));
        want.emplace_back();
        m.forward_logits(&tokens.back(), 1, L + i, want.back(), 1);
    }
    for (const int accepted : {0, 2}) {
        std::vector<float> got;
        start_slot(m, g, 0);
        m.forward_logits(g.tokens.data(), L, 0, got, 0);
        std::vector<int32_t> block(tokens.begin(), tokens.begin() + accepted + 1);
        while (static_cast<int>(block.size()) <= k) {
            block.push_back((tokens[block.size()] + 1000 + static_cast<int32_t>(block.size())) % 100000);
        }
        std::vector<int32_t> verified(block.size());
        m.forward_verify_greedy(block.data(), k + 1, L, verified.data(), 0);
        m.rollback_kv_cache(L + accepted + 1, accepted, 0);
        double worst = 0.0;
        for (int i = accepted + 1; i < 10; ++i) {
            m.forward_logits(&tokens[static_cast<size_t>(i)], 1, L + i, got, 0);
            worst = std::max(worst, relative_error(got, want[static_cast<size_t>(i) + 1u]));
        }
        check(worst < 0.02, "decoding after a rollback to " + std::to_string(accepted) + " accepted drafts, rel_err=" + std::to_string(worst));
    }
}

/** Checks that batched decoding refuses a position inside an image instead of using the placeholder embedding. */
void test_batch_refuses_image_rows(ink::Hy4FlashModel& m, const TextGolden& g) {
    const auto at = std::find(g.tokens.begin(), g.tokens.end(), m.vision_cfg.image_token_id);
    if (g.images.empty() || at == g.tokens.end()) return;
    const int32_t pos = static_cast<int32_t>(at - g.tokens.begin());
    const std::vector<int32_t> tok = {*at, g.tokens[0]}, slots = {0, 1}, positions = {pos, 0};
    std::vector<float> out;
    start_slot(m, g, 0);
    m.reset_cache(1);
    m.forward_logits(g.tokens.data(), pos, 0, out, 0);
    std::string error;
    try {
        m.forward_batch_decode_logits(tok.data(), slots.data(), positions.data(), 2, out);
    } catch (const std::exception& e) {
        error = e.what();
    }
    check(error.find("image tokens") != std::string::npos, "batched decoding refuses an image position");
}

/** Makes a copy of a checkpoint directory in which the shard entry of `tensor` has another dtype. */
class WrongShard {
public:
    WrongShard(const std::string& dir, const std::string& tensor)
        : dir_(std::filesystem::temp_directory_path() / ("hy4_wrong_shard_" + std::to_string(getpid()))) {
        std::filesystem::create_directory(dir_);
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const auto target = dir_ / entry.path().filename();
            uint64_t size = 0u;
            std::string header;
            if (entry.path().extension() == ".safetensors") {
                std::ifstream in(entry.path(), std::ios::binary);
                in.read(reinterpret_cast<char*>(&size), sizeof(size));
                header.resize(size);
                in.read(header.data(), static_cast<std::streamsize>(size));
            }
            const size_t name = header.find("\"" + tensor + ".data\"");
            if (name == std::string::npos) {
                std::filesystem::create_symlink(std::filesystem::canonical(entry.path()), target);
                continue;
            }
            std::filesystem::copy_file(std::filesystem::canonical(entry.path()), target);
            std::fstream out(target, std::ios::binary | std::ios::in | std::ios::out);
            out.seekp(static_cast<std::streamoff>(sizeof(size) + header.find("\"BF16\"", name)));
            out << "\"F16\" ";
            changed = true;
        }
    }
    ~WrongShard() {
        std::error_code ec;
        std::filesystem::remove_all(dir_, ec);
    }
    WrongShard(const WrongShard&) = delete;
    WrongShard& operator=(const WrongShard&) = delete;

    std::string path() const { return dir_.string(); }
    bool changed = false;

private:
    std::filesystem::path dir_;
};

/**
 * Returns the GPU memory of this process in MiB, as nvidia-smi reports it, or -1 without a value. The free memory of
 * the device is no substitute: on unified memory it also changes with the file cache and with other processes.
 */
long process_gpu_mib() {
    std::FILE* p = popen("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits", "r");
    if (p == nullptr) return -1;
    long pid = 0, mib = 0, sum = -1;
    char line[128];
    while (std::fgets(line, sizeof(line), p) != nullptr) {
        if (std::sscanf(line, "%ld, %ld", &pid, &mib) == 2 && pid == static_cast<long>(getpid())) sum = std::max(sum, 0L) + mib;
    }
    pclose(p);
    return sum;
}

/**
 * Checks that loads which cannot work name the reason and free their memory, so that another model can load.
 *
 * After a first failed load the same load fails eight more times, and the GPU memory of the process must not grow by
 * 64 MiB in total. This finds a leak of 8 MiB or more per load. The failed objects stay alive until then. The loads fail
 * after the runtime buffers are allocated and before the weights are uploaded.
 */
void test_failed_loads(const std::string& dir, const TextGolden& g) {
    constexpr int kLoads = 8;
    constexpr long kMaxGrowthMib = 64;
    const auto error = [](ink::Hy4FlashModel& m, const std::string& path, int max_seq) -> std::string {
        try {
            m.load(path, max_seq, 512, 4);
        } catch (const std::exception& e) {
            return e.what();
        }
        return {};
    };
    ink::Hy4FlashModel large;
    check(error(large, dir, 1 << 26).find("does not fit in memory") != std::string::npos, "a KV cache that does not fit is refused");
    for (const std::string tensor : {"model.layers.1.input_layernorm.weight", "vit.perceive.norm.weight"}) {
        const WrongShard wrong(dir, tensor);
        check(wrong.changed, "the copied shard has a wrong dtype for " + tensor);
        std::vector<std::unique_ptr<ink::Hy4FlashModel>> objects;
        const auto fail_once = [&] {
            ink::Hy4FlashModel& failed = *objects.emplace_back(std::make_unique<ink::Hy4FlashModel>());
            const std::string text = error(failed, wrong.path(), 131072);
            const bool named = text.find("does not match the manifest") != std::string::npos && text.find(tensor) != std::string::npos;
            return named && failed.gpu_allocs.empty() && error(failed, dir, 4096).find("once") != std::string::npos;
        };
        check(fail_once(), "a shard that differs from the manifest is refused, and the object does not load twice: " + tensor);
        const long before = process_gpu_mib();
        bool refused = true;
        for (int i = 0; i < kLoads; ++i) refused = fail_once() && refused;
        const long after = process_gpu_mib();
        check(before >= 0 && after >= 0, "nvidia-smi reports the GPU memory of this process");
        check(refused && after - before < kMaxGrowthMib,
              std::to_string(kLoads) + " more failed loads free their GPU memory, MiB before " + std::to_string(before) +
                  ", after " + std::to_string(after));
    }
    ink::Hy4FlashModel m;
    m.load(dir, 4096, 512, 4);
    std::vector<float> got;
    start_slot(m, g, 0);
    m.forward_logits(g.tokens.data(), g.lengths[0], 0, got, 0);
    compare(got, g.row(0u), 0.08, "load after failed loads,");
}

/**
 * Feeds the single-slot greedy tokens to two batched slots and compares the logits of every step. The best token must be
 * the same too, unless the two best logits are closer than 0.011. At most one of the 12 steps after the first 512 tokens
 * may differ by more than 0.011, none by 0.03, and the median must be at most 0.005. Measured over 1968 steps of four
 * texts: median 0.0018, 99% below 0.0096, largest 0.020. In the steps above 0.011 that were looked at layer by layer, the
 * two paths had picked another expert in one of the layers.
 */
void test_batch_matches_single(ink::Hy4FlashModel& m, const TextGolden& g) {
    const int L = g.text_length(m.vision_cfg.image_token_id), steps = 12;
    const double limit = 0.011;
    std::vector<double> errors;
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
        errors.push_back(relative_error(a, alone));
        std::printf("batched step %d against single-slot decode, rel_err=%.2e top=%d/%d\n", i, errors.back(), best(a), best(alone));
        double square = 0.0;
        for (const float v : alone) square += static_cast<double>(v) * v;
        auto top = alone;
        std::partial_sort(top.begin(), top.begin() + 2, top.end(), std::greater<float>());
        const bool near_tie = top[0] - top[1] < limit * std::sqrt(square / static_cast<double>(alone.size()));
        check(near_tie || best(a) == best(alone), "batched step " + std::to_string(i) + " picks the single-slot token");
    }
    std::sort(errors.begin(), errors.end());
    const auto over = std::count_if(errors.begin(), errors.end(), [limit](double e) { return e > limit; });
    check(over <= 1, "at most one batched step is further from single-slot decode than the limit, steps=" + std::to_string(over));
    check(errors.back() < 0.03, "no batched step is far from single-slot decode, rel_err=" + std::to_string(errors.back()));
    const double median = 0.5 * (errors[steps / 2 - 1] + errors[steps / 2]);
    check(median <= 0.005, "the median batched step is close to single-slot decode, rel_err=" + std::to_string(median));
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

/**
 * After every batched step, the drafter state of a slot must be what that step computed for the slot. Drafts from it must
 * equal the drafts of a slot that never decoded and got a copy of the state and of the KV cache. The text is repeated up to
 * `length`; above the candidate count of the sparse layers the state has selected rows too.
 */
void test_drafts_after_batched_steps(ink::Hy4FlashModel& m, const TextGolden& g, int length) {
    const int L = length, steps = 6, k = 3, copy = 2;
    const int text = static_cast<int>(std::find(g.tokens.begin(), g.tokens.end(), m.vision_cfg.image_token_id) - g.tokens.begin());
    std::vector<int32_t> prompt(static_cast<size_t>(L));
    for (int i = 0; i < L; ++i) prompt[static_cast<size_t>(i)] = g.tokens[static_cast<size_t>(i % text)];
    const size_t H = static_cast<size_t>(m.cfg.hidden_size), stride = static_cast<size_t>(m.cfg.kv_lora_rank + m.cfg.qk_rope_head_dim);
    const auto bytes = [](const void* device, size_t n) {
        std::vector<char> out(n);
        cudaMemcpy(out.data(), device, n, cudaMemcpyDeviceToHost);
        return out;
    };
    const auto draft = [&](int32_t anchor, int pos, int slot) {
        std::vector<int32_t> out(static_cast<size_t>(k), -1);
        m.draft_tokens(anchor, pos, k, out.data(), slot);
        return out;
    };
    std::vector<int32_t> next(2u);
    for (int slot = 0; slot < 2; ++slot) {
        m.reset_cache(slot);
        for (int at = 0; at < L; at += 512) {
            next[static_cast<size_t>(slot)] = m.forward_and_greedy(prompt.data() + at, std::min(512, L - at), at, slot);
        }
    }
    m.reset_cache(copy);
    const std::vector<int32_t> slots = {0, 1};
    for (int i = 0; i < steps; ++i) {
        const std::vector<int32_t> tok = next, pos(2u, L + i);
        m.forward_batch_decode_greedy(tok.data(), slots.data(), pos.data(), 2, next.data());
        cudaDeviceSynchronize();
        const std::string at = " after batched step " + std::to_string(i);
        auto& from = m.slots[0];
        auto& to = m.slots[static_cast<size_t>(copy)];
        check(bytes(from.last_target_hidden, 2u * H) == bytes(m.d_norm, 2u * H), "the drafter has the hidden state of its slot" + at);
        cudaMemcpy(to.last_target_hidden, m.d_norm, 2u * H, cudaMemcpyDeviceToDevice);
        bool same_rows = true;
        size_t selected = 0u;
        for (size_t d = 0u; d < from.dfly_target_topk.size(); ++d) {
            const size_t n = static_cast<size_t>(from.dfly_target_topk_len[d]) * sizeof(int32_t);
            selected += n;
            same_rows = same_rows && bytes(from.dfly_target_topk[d], n) == bytes(from.dfly_verify_topk_scratch[d], n);
            cudaMemcpy(to.dfly_target_topk[d], from.dfly_verify_topk_scratch[d], n, cudaMemcpyDeviceToDevice);
            to.dfly_target_topk_len[d] = from.dfly_target_topk_len[d];
            const size_t layer = static_cast<size_t>(m.dfly.layers[d].target_kv_layer), rows = static_cast<size_t>(m.layer_kv_cap[layer]);
            if (from.kv_cache[layer] != nullptr) {
                cudaMemcpy(to.kv_cache[layer], from.kv_cache[layer], 2u * rows * stride, cudaMemcpyDeviceToDevice);
            }
            if (from.kv_cache_fp8[layer] != nullptr) {
                cudaMemcpy(to.kv_cache_fp8[layer], from.kv_cache_fp8[layer], rows * stride, cudaMemcpyDeviceToDevice);
                cudaMemcpy(to.kv_scale[layer], from.kv_scale[layer], 2u * rows * sizeof(float), cudaMemcpyDeviceToDevice);
            }
        }
        check(same_rows, "the drafter has the selected rows of its slot" + at);
        check((selected > 0u) == (L + i + 1 > m.cfg.compressed_indexer_candidate_topk), "only a long text selects rows" + at);
        check(draft(next[0], L + i + 1, 0) == draft(next[0], L + i + 1, copy), "a copy of the state gives the same drafts" + at);
    }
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

/** Checks the request hook and the prompt hooks of the server on a checkpoint that is loaded without a vision tower. */
void test_requests_without_tower(const std::string& dir) {
    ink::Hy4FlashModel m;
    m.load(dir, 4096, 512, 1);
    check(!m.has_vision(), "INT4 checkpoint, no vision tower is loaded");
    std::vector<ink::PreprocessedImage> images;
    const auto accepts = [&](const std::string& content) {
        return m.preprocess_images(json::parse(R"({"messages":[{"role":"user","content":)" + content + "}]}"), images);
    };
    check(accepts(R"("Hello")") && images.empty(), "INT4 checkpoint, a text request is accepted");
    check(accepts(R"([{"type":"text","text":"Hello"}])") && images.empty(), "INT4 checkpoint, a text part is accepted");
    m.prepare_slot_vision(0, images, {1, 2, 3}, m.vision_cfg.image_token_id);
    const bool readable = accepts(
        R"([{"type":"image_url","image_url":{"url":"data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAAJ0lEQVR42u3BAQ0AAADCoPdPbQ43oAAAAAAAAAAAAAAAAAAAAIB3A0BAAAGveg7oAAAAAElFTkSuQmCC"}}])");
    check(readable && images.size() == 1u, "INT4 checkpoint, an image request reports its image to the server");
    std::string error;
    try {
        m.prepare_slot_vision(0, images, {1, m.vision_cfg.image_token_id, 3}, m.vision_cfg.image_token_id);
    } catch (const std::exception& e) {
        error = e.what();
    }
    check(error.find("no vision tower") != std::string::npos, "INT4 checkpoint, an image prompt is refused");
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
    run("failed loads", [&] { test_failed_loads(dir, g); });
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
        test_slot_reuse(m, g);
        test_rollback(m, g);
        test_batch_refuses_image_rows(m, g);
        test_batch_matches_single(m, g);
        if (m.draft_k > 0) test_draft_and_verify(m, g);
        for (const int length : {300, m.cfg.compressed_indexer_candidate_topk + 40}) {
            if (m.draft_k > 0) test_drafts_after_batched_steps(m, g, length);
        }
    });
    if (const char* int4 = std::getenv("HY4_TEST_INT4_DIR"); int4 != nullptr) {
        run("INT4 Engram table", [&] { test_engram_table_types(int4, g); });
        run("INT4 requests", [&] { test_requests_without_tower(int4); });
    }
    std::printf("Hy4.1-flash model CUDA tests: %s (%d failed)\n", g_failed == 0 ? "ok" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
