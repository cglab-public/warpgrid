#import <Foundation/Foundation.h>
#include "fitq2_loader.hpp"
#include "models/hy4_flash/metal/model.hpp"
#include "models/hy4_flash/vision.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    fflush(stdout);
    g_failed += ok ? 0 : 1;
}

std::string env(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr ? v : "";
}

std::string read_file(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    std::ostringstream s;
    s << f.rdbuf();
    return s.str();
}

std::vector<fs::path> files(const std::string& dir, const char* extension) {
    std::vector<fs::path> out;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() == extension) out.push_back(entry.path());
    }
    std::sort(out.begin(), out.end());
    return out;
}

template <typename T>
void write_file(const fs::path& path, const T* data, size_t count) {
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * sizeof(T)));
}

/** Probability and rank (0 is the best) of one token. */
struct TokenScore {
    double probability = 0.0;
    int rank = 0;
};

TokenScore score(const std::vector<float>& logits, int32_t token) {
    const double top = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    TokenScore s;
    for (const float l : logits) {
        sum += std::exp(l - top);
        s.rank += l > logits[static_cast<size_t>(token)] ? 1 : 0;
    }
    s.probability = std::exp(logits[static_cast<size_t>(token)] - top) / sum;
    return s;
}

double relative_error(const std::vector<float>& got, const std::vector<float>& want) {
    if (got.size() != want.size()) return 1.0;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < want.size(); ++i) {
        const double d = static_cast<double>(got[i]) - want[i];
        num += d * d;
        den += static_cast<double>(want[i]) * want[i];
    }
    const double err = std::sqrt(num / std::max(den, 1e-30));
    return std::isfinite(err) ? err : std::numeric_limits<double>::infinity();
}

/** Compares the vision tower with features that the reference code computed from the same weights. */
void check_vision(ink::Hy4FlashModel& model, const std::string& dir) {
    for (const auto& path : files(dir, ".safetensors")) {
        SafetensorsFile f;
        f.open(path.string());
        const auto& shape = f.info("rgb").shape;
        std::vector<uint8_t> rgb(static_cast<size_t>(shape[0] * shape[1] * shape[2]));
        f.read_into("rgb", rgb.data(), rgb.size());
        const auto& out = f.info("features").shape;
        std::vector<float> want(static_cast<size_t>(out[0] * out[1]));
        f.read_into("features", want.data(), want.size() * sizeof(float));
        const auto image = ink::hy4_vision::preprocess_rgb(rgb.data(), static_cast<int>(shape[1]), static_cast<int>(shape[0]), {});
        const auto t0 = std::chrono::steady_clock::now();
        const auto rows = model.encode_image(image);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> got(rows.size());
        std::transform(rows.begin(), rows.end(), got.begin(), [](uint16_t v) { return ink::fitq2::bf16_to_f32(v); });
        const double err = relative_error(got, want);
        char line[256];
        snprintf(line, sizeof(line), "vision %s: %d tokens, relative error %.5f, %.0f ms", path.stem().c_str(), image.num_tokens(), err, ms);
        check(err < 0.02, line);
    }
}

/** Decodes `ids` token by token from `first`, then checks that prefill in several step sizes gives last logits within 12%. */
void check_prefill(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids, int first) {
    const int n = static_cast<int>(ids.size());
    std::vector<float> logits, other;
    model.reset_cache(0);
    model.forward_logits(ids.data(), first, 0, logits, 0);
    double nll = 0.0;
    int top1 = 0;
    for (int i = first; i < n; ++i) {
        const TokenScore s = score(logits, ids[static_cast<size_t>(i)]);
        nll -= std::log(std::max(s.probability, 1e-30));
        top1 += s.rank == 0 ? 1 : 0;
        const int32_t slot = 0, pos = i;
        model.forward_batch_decode_logits(&ids[static_cast<size_t>(i)], &slot, &pos, 1, logits);
    }
    printf("scored %d of %d tokens: mean NLL %.4f, top-1 %.1f%%\n", n - first, n, nll / (n - first), 100.0 * top1 / (n - first));
    for (const int step : {n, 700, 20}) {
        if (step != n && step >= n) continue;
        model.reset_cache(1);
        for (int at = 0; at < n; at += step) model.forward_logits(ids.data() + at, std::min(step, n - at), at, other, 1);
        const double err = relative_error(other, logits);
        char line[160];
        snprintf(line, sizeof(line), "prefill of %d tokens in steps of %d against decode: relative error %.2e", n, step, err);
        check(err < 0.12 && ink::argmax_token(other.data(), static_cast<int>(other.size())) == ink::argmax_token(logits.data(), static_cast<int>(logits.size())), line);
    }
}

/**
 * Prefills every fourth prefix of a chat in one pass and in steps of 64 and 20, and compares the last logits of each with
 * single row decoding. One row can differ by 30% through rounding alone, so the check limits the median and the 95th
 * percentile over all prefixes to 10% above the values of the engine with per-row attention in prefill, 3.69% and 12.56%
 * on the first test chat. No prefix may differ by 50%, and the best token must be the same for 90% of them.
 */
void check_spread(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids) {
    const int n = static_cast<int>(ids.size());
    std::vector<std::vector<float>> want(ids.size());
    std::vector<float> got;
    std::vector<double> errors;
    int same = 0;
    model.reset_cache(0);
    for (int at = 0; at < n; ++at) model.forward_logits(ids.data() + at, 1, at, want[static_cast<size_t>(at)], 0);
    for (int m = 41; m <= n; m += 4) {
        const auto& row = want[static_cast<size_t>(m) - 1u];
        for (const int step : {m, 64, 20}) {
            model.reset_cache(1);
            for (int at = 0; at < m; at += step) model.forward_logits(ids.data() + at, std::min(step, m - at), at, got, 1);
            errors.push_back(relative_error(got, row));
            same += ink::argmax_token(got.data(), static_cast<int>(got.size())) == ink::argmax_token(row.data(), static_cast<int>(row.size())) ? 1 : 0;
        }
    }
    if (errors.empty()) return;
    std::sort(errors.begin(), errors.end());
    const auto quantile = [&](double q) { return errors[static_cast<size_t>(q * static_cast<double>(errors.size() - 1u))]; };
    char line[200];
    snprintf(line, sizeof(line), "prefill against decode over %zu prefixes and step sizes: median %.4f, 95%% %.4f, largest %.4f, same best token in %d",
             errors.size(), quantile(0.5), quantile(0.95), errors.back(), same);
    check(quantile(0.5) < 0.0406 && quantile(0.95) < 0.1382 && errors.back() < 0.5 && same >= 0.9 * static_cast<double>(errors.size()), line);
}

/** Checks that a row gets the same logits, bit for bit, whether it runs alone or in a pass of up to 16 rows. */
void check_row_counts(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids) {
    const int n = static_cast<int>(ids.size());
    std::vector<float> want, got;
    model.reset_cache(0);
    for (int at = 0; at < n; ++at) model.forward_logits(ids.data() + at, 1, at, want, 0);
    for (const int step : {2, 5, 8, 9, 16}) {
        model.reset_cache(1);
        for (int at = 0; at < n; at += step) model.forward_logits(ids.data() + at, std::min(step, n - at), at, got, 1);
        char line[160];
        snprintf(line, sizeof(line), "%d tokens in passes of %d rows against single rows: relative error %.2e", n, step, relative_error(got, want));
        check(got == want, line);
    }
}

/**
 * Prefills a prompt in slot 0 and in the last slot: alone, between the passes of other prompts, over the rows of a longer
 * prompt, and once more. All must give the same logits, bit for bit, after the prefill and in decode steps that read the caches.
 */
void check_slots(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids) {
    const int n = static_cast<int>(ids.size()) / 2, step = 700, steps = 4, last = model.max_slots - 1;
    const std::vector<int32_t> other(ids.rbegin(), ids.rend());
    const auto run = [&](int slot, bool company, bool over) {
        std::vector<float> all, one;
        if (over) {
            model.forward_logits(other.data(), static_cast<int>(other.size()), 0, one, slot);
            model.reset_cache(slot);
        } else {
            for (int s = 0; s <= last; ++s) model.reset_cache(s);
        }
        for (int at = 0; at < n; at += step) {
            model.forward_logits(ids.data() + at, std::min(step, n - at), at, one, slot);
            for (int s = 0; company && s <= last; ++s) {
                if (s != slot) model.forward_logits(other.data() + at + s, std::min(step, n - at), at, all, s);
            }
        }
        all = one;
        for (int i = 0; i < steps; ++i) {
            std::vector<int32_t> tokens, slots, positions;
            for (int s = 0; s <= last; ++s) {
                if (s != slot && !company) continue;
                tokens.push_back(s == slot ? ids[static_cast<size_t>(n + i)] : other[static_cast<size_t>(n + i + s)]);
                slots.push_back(s);
                positions.push_back(n + i);
            }
            model.forward_batch_decode_logits(tokens.data(), slots.data(), positions.data(), static_cast<int>(tokens.size()), one);
            const size_t vocab = static_cast<size_t>(model.cfg.vocab_size), row = company ? static_cast<size_t>(slot) : 0u;
            all.insert(all.end(), one.begin() + static_cast<ptrdiff_t>(row * vocab), one.begin() + static_cast<ptrdiff_t>((row + 1u) * vocab));
        }
        return all;
    };
    const std::vector<float> want = run(0, false, false);
    struct Case { int slot; bool company, over; const char* what; };
    for (const Case& c : {Case{0, false, false, "again"}, Case{last, false, false, "alone"}, Case{0, true, false, "between other prompts"},
                          Case{last, true, false, "between other prompts"}, Case{0, false, true, "after another prompt"},
                          Case{last, false, true, "after another prompt"}}) {
        const std::vector<float> got = run(c.slot, c.company, c.over);
        char line[160];
        snprintf(line, sizeof(line), "%d tokens in slot %d %s against slot 0: relative error %.2e", n, c.slot, c.what, relative_error(got, want));
        check(got == want, line);
    }
}

/** Writes the ids, the streams after every layer and the last logits of passes of `step` tokens for the reference script. */
void trace(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids, const fs::path& dir, int step) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    write_file(dir / "ids.i32", ids.data(), ids.size());
    model.set_layer_sink([&](int layer, int rows, const uint16_t* streams) {
        const size_t count = static_cast<size_t>(rows) * static_cast<size_t>(model.cfg.hc_mult * model.cfg.hidden_size);
        std::ofstream(dir / ("layer" + std::to_string(layer) + ".bf16"), std::ios::binary | std::ios::app)
            .write(reinterpret_cast<const char*>(streams), static_cast<std::streamsize>(count * sizeof(uint16_t)));
    });
    std::vector<float> logits;
    model.reset_cache(0);
    const int n = static_cast<int>(ids.size());
    for (int at = 0; at < n; at += step) model.forward_logits(ids.data() + at, std::min(step, n - at), at, logits, 0);
    model.set_layer_sink({});
    write_file(dir / "logits.f32", logits.data(), logits.size());
}

/** Returns the ten best tokens of a step as a JSON list of `[id, logit]`. */
std::string top_ten(const std::vector<float>& logits) {
    std::vector<int32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + 10, ids.end(), [&](int32_t a, int32_t b) {
        return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)];
    });
    std::string out;
    for (int i = 0; i < 10; ++i) {
        const int32_t id = ids[static_cast<size_t>(i)];
        out += (i == 0 ? "[" : ", ") + ("[" + std::to_string(id) + ", " + std::to_string(logits[static_cast<size_t>(id)]) + "]");
    }
    return out + "]";
}

std::string id_list(const std::vector<int32_t>& ids, size_t first, size_t last) {
    std::string out = "[";
    for (size_t i = first; i < last; ++i) out += (i == first ? "" : ", ") + std::to_string(ids[i]);
    return out + "]";
}

/** Answers one chat request greedily and logs how close the stop token was at every line end and at the last token. */
std::vector<int32_t> answer(ink::Hy4FlashModel& model, const ink::Tokenizer& tok, const fs::path& path, int max_tokens, const std::string& save_dir) {
    std::vector<int32_t> ids = tok.encode_chat(json::parse(read_file(path)));
    const size_t prompt = ids.size();
    const int32_t eos = model.cfg.eos_token_id;
    std::vector<float> logits;
    std::vector<int32_t> out;
    std::string notes, steps;
    model.reset_cache(0);
    model.forward_logits(ids.data(), static_cast<int>(ids.size()), 0, logits, 0);
    while (static_cast<int>(out.size()) < max_tokens) {
        const int32_t next = ink::argmax_token(logits.data(), static_cast<int>(logits.size()));
        const TokenScore stop = score(logits, eos), best = score(logits, next);
        if (stop.rank < 5 && stop.probability > 0.01) {
            char note[160];
            snprintf(note, sizeof(note), "  at %zu: stop rank %d p=%.3f, chosen %d p=%.3f\n", out.size(), stop.rank, stop.probability, next, best.probability);
            notes += note;
        }
        steps += (steps.empty() ? "" : ",\n") + top_ten(logits);
        ids.push_back(next);
        out.push_back(next);
        if (next == eos) break;
        const int32_t slot = 0, pos = static_cast<int32_t>(ids.size()) - 1;
        model.forward_batch_decode_logits(&next, &slot, &pos, 1, logits);
    }
    printf("=== %s: prompt %zu, answer %zu, %s\n%s\n%s\n", path.stem().c_str(), prompt, out.size(),
           out.back() == eos ? "stopped" : "NOT STOPPED", tok.decode(out).c_str(), notes.c_str());
    fflush(stdout);
    if (!save_dir.empty()) {
        fs::create_directories(save_dir);
        std::ofstream(fs::path(save_dir) / path.filename())
            << "{\"prompt_ids\": " << id_list(ids, 0, prompt) << ",\n\"generated_ids\": " << id_list(ids, prompt, ids.size())
            << ",\n\"top10_logits\": [\n" << steps << "\n]}\n";
    }
    return ids;
}

/**
 * Logs the two candidate logits at token `at` after decoding one by one and after a prefill of `split` tokens plus one
 * block. Returns true for a near tie: logits within 12% and both gaps below the largest logit difference and 0.5.
 */
bool near_tie(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids, int prompt, int split, int at, int32_t other) {
    std::vector<float> one, block;
    model.reset_cache(1);
    model.forward_logits(ids.data(), prompt, 0, one, 1);
    for (int32_t pos = prompt; pos < at; ++pos) {
        const int32_t slot = 1;
        model.forward_batch_decode_logits(&ids[static_cast<size_t>(pos)], &slot, &pos, 1, one);
    }
    model.reset_cache(1);
    model.forward_logits(ids.data(), split, 0, block, 1);
    if (at > split) model.forward_logits(ids.data() + split, at - split, split, block, 1);
    double worst = 0.0;
    for (size_t i = 0; i < one.size(); ++i) worst = std::max(worst, std::fabs(static_cast<double>(one[i]) - block[i]));
    const size_t a = static_cast<size_t>(ids[static_cast<size_t>(at)]), b = static_cast<size_t>(other);
    printf("  token %d: %zu or %zu; decode %.4f / %.4f (gap %.4f), prefill %.4f / %.4f (gap %.4f); logits differ by %.4f relative, %.4f at most\n",
           at, a, b, one[a], one[b], one[a] - one[b], block[a], block[b], block[a] - block[b], relative_error(block, one), worst);
    const double limit = std::min(worst, 0.5);
    return relative_error(block, one) < 0.12 && std::fabs(one[a] - one[b]) < limit && std::fabs(block[a] - block[b]) < limit;
}

/**
 * Repeats a greedy answer with drafting, checks that the tokens are the same and returns the mean accepted drafts per
 * step. With `fresh`, every step drafts from a new prefill of the committed tokens instead of the running state, and a
 * near tie between prefill and decode may change a token; the step then ends before it.
 */
double check_drafting(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids, int prompt, bool fresh) {
    const int n = static_cast<int>(ids.size()), k = model.draft_k;
    std::string counts;
    int accepted = 0, steps = 0;
    bool same = true;
    model.reset_cache(0);
    int32_t next = model.forward_and_greedy(ids.data(), prompt, 0, 0);
    for (int pos = prompt; pos + 1 < n && same; ++steps) {
        same = next == ids[static_cast<size_t>(pos)];
        if (fresh) {
            model.reset_cache(0);
            model.forward_and_greedy(ids.data(), pos, 0, 0);
        }
        std::vector<int32_t> block(static_cast<size_t>(k) + 1u, next), out(static_cast<size_t>(k) + 1u);
        model.draft_tokens(next, pos, k, block.data() + 1, 0);
        model.forward_verify_greedy(block.data(), k + 1, pos, out.data(), 0);
        int a = 0;
        while (a < k && out[static_cast<size_t>(a)] == block[static_cast<size_t>(a) + 1u]) ++a;
        for (int i = 1; i <= a + 1 && pos + i < n && same; ++i) {
            const int32_t token = out[static_cast<size_t>(i) - 1u];
            if (token == ids[static_cast<size_t>(pos + i)]) continue;
            same = near_tie(model, ids, prompt, pos, pos + i, token) && fresh;
            out[static_cast<size_t>(i) - 1u] = ids[static_cast<size_t>(pos + i)];
            a = i - 1;
        }
        next = out[static_cast<size_t>(a)];
        pos += a + 1;
        accepted += a;
        counts += std::to_string(a);
    }
    const double mean = static_cast<double>(accepted) / std::max(steps, 1);
    char line[160];
    snprintf(line, sizeof(line), "drafting (%s state) repeats the answer: %.2f of %d accepted in %d steps: ", fresh ? "fresh" : "running", mean, k, steps);
    check(same, line + counts);
    return mean;
}

/** Prints how many distinct experts eight consecutive tokens use per MoE layer, and the wall time of draft and verify steps. */
void measure_steps(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids, int prompt) {
    const int n = static_cast<int>(ids.size()), T = 8;
    if (n < prompt + 3 * T) return;
    std::vector<double> distinct(static_cast<size_t>(model.cfg.num_hidden_layers), 0.0);
    std::vector<int32_t> out(static_cast<size_t>(T));
    int passes = 0;
    model.reset_cache(0);
    model.forward_and_greedy(ids.data(), prompt, 0, 0);
    model.set_layer_sink([&](int layer, int rows, const uint16_t*) {
        if (model.cfg.is_dense_layer(layer)) return;
        std::vector<int32_t> used = model.routed_experts(rows);
        std::sort(used.begin(), used.end());
        distinct[static_cast<size_t>(layer)] += static_cast<double>(std::unique(used.begin(), used.end()) - used.begin());
    });
    for (int at = prompt; at + T <= n; at += T, ++passes) model.forward_verify_greedy(ids.data() + at, T, at, out.data(), 0);
    model.set_layer_sink({});
    std::string line;
    double sum = 0.0;
    int layers = 0;
    for (size_t l = 0; l < distinct.size(); ++l) {
        if (model.cfg.is_dense_layer(static_cast<int>(l))) continue;
        char item[32];
        snprintf(item, sizeof(item), " %.0f", distinct[l] / passes);
        line += item;
        sum += distinct[l] / passes;
        ++layers;
    }
    printf("distinct experts of %d in %d passes of %d tokens: mean %.1f; by layer:%s\n", T * model.cfg.num_experts_per_tok, passes, T, sum / layers, line.c_str());
    const auto median_ms = [&](const auto& step) {
        std::vector<double> ms;
        for (int i = 0; i < 15; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            step(prompt + i);
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        return ms[ms.size() / 2];
    };
    for (int t = 1; t <= T; ++t) {
        const double verify = median_ms([&](int at) { model.forward_verify_greedy(ids.data() + at, t, at, out.data(), 0); });
        const double draft = t == 1 ? 0.0 : median_ms([&](int at) { model.draft_tokens(ids[static_cast<size_t>(at)], at, t - 1, out.data(), 0); });
        printf("step time: verify of %d tokens %.1f ms, draft of %d tokens %.1f ms\n", t, verify, t - 1, draft);
    }
}

/** Prints the GPU time per stage of passes over one and over eight tokens. */
void profile_steps(ink::Hy4FlashModel& model, const std::vector<int32_t>& ids) {
    const int first = static_cast<int>(ids.size()) / 2;
    for (const int T : {1, 8}) {
        for (int run = 0; run < 3; ++run) {
            std::vector<int32_t> out(static_cast<size_t>(T));
            model.reset_cache(0);
            model.forward_and_greedy(ids.data(), first, 0, 0);
            model.profile_stages = true;
            model.reset_profile();
            for (int i = 0; i < 8; ++i) model.forward_verify_greedy(ids.data() + first + i, T, first + i, out.data(), 0);
            fprintf(stderr, "stage times of 8 passes over %d tokens, run %d\n", T, run);
            model.print_profile();
            model.profile_stages = false;
            model.reset_profile();
        }
    }
}

}

/**
 * Opt-in checks with the real checkpoint. `WARPGRID_HY4_MODEL` names the model directory, `WARPGRID_HY4_VIT_REF` a
 * directory of vision reference files, `WARPGRID_HY4_CHATS` a directory of chat requests, `WARPGRID_HY4_TEXT` a text
 * file to score, `WARPGRID_HY4_ANSWERS` an output directory for token ids and top-10 logits of each answer, and
 * `WARPGRID_HY4_TRACE` an output directory for layer traces of the first chat, in one pass and in passes of 8 tokens, and of 3000 tokens of the text.
 * `WARPGRID_HY4_KV=bf16` stores the KV cache in BF16 and `WARPGRID_HY4_DRAFT` repeats each answer with drafting
 * (`fresh`: also from a new prefill at every step).
 * `WARPGRID_HY4_STAGES` prints GPU stage times, step times and expert counts. Unset paths skip their checks.
 */
int main() {
    const std::string dir = env("WARPGRID_HY4_MODEL"), refs = env("WARPGRID_HY4_VIT_REF"), chats = env("WARPGRID_HY4_CHATS");
    const std::string text = env("WARPGRID_HY4_TEXT"), trace_dir = env("WARPGRID_HY4_TRACE");
    if (dir.empty()) {
        printf("WARPGRID_HY4_MODEL is not set; nothing to check\n");
        return 0;
    }
    try {
        ink::Tokenizer tok;
        tok.load(dir + "/tokenizer.json");
        tok.set_chat_template(ink::Tokenizer::ChatTemplate::Hy4Flash);
        ink::Hy4FlashModel model;
        model.kv_fp8 = env("WARPGRID_HY4_KV") != "bf16";
        const bool drafting = !env("WARPGRID_HY4_DRAFT").empty();
        model.draft_k = drafting ? 7 : 0;
        model.load(dir, 16384, 1024, 4);
        if (!refs.empty()) check_vision(model, refs);
        if (!chats.empty()) {
            bool first = true;
            for (const auto& path : files(chats, ".json")) {
                const auto ids = answer(model, tok, path, 400, env("WARPGRID_HY4_ANSWERS"));
                if (drafting) {
                    const int prompt = static_cast<int>(tok.encode_chat(json::parse(read_file(path))).size());
                    check_drafting(model, ids, prompt, false);
                    if (env("WARPGRID_HY4_DRAFT") == "fresh") check_drafting(model, ids, prompt, true);
                    if (!env("WARPGRID_HY4_STAGES").empty()) measure_steps(model, ids, prompt);
                }
                if (first && !env("WARPGRID_HY4_STAGES").empty()) profile_steps(model, ids);
                if (first) check_row_counts(model, ids);
                if (first) check_spread(model, ids);
                if (first && !trace_dir.empty()) {
                    trace(model, ids, fs::path(trace_dir) / "chat", model.max_chunk);
                    trace(model, ids, fs::path(trace_dir) / "chat_small", 8);
                }
                first = false;
            }
        }
        if (!text.empty()) {
            const auto ids = tok.encode(read_file(text), false);
            if (ids.size() >= 1000u) check_slots(model, std::vector<int32_t>(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(std::min<size_t>(ids.size(), 7000u))));
            if (!trace_dir.empty() && ids.size() >= 3000u) {
                trace(model, std::vector<int32_t>(ids.begin(), ids.begin() + 3000), fs::path(trace_dir) / "text", 3000);
            }
            for (const size_t n : {600u, 3000u, 9000u}) {
                if (ids.size() >= n) check_prefill(model, std::vector<int32_t>(ids.begin(), ids.begin() + static_cast<ptrdiff_t>(n)), static_cast<int>(n) - 300);
            }
        }
    } catch (const std::exception& e) {
        check(false, e.what());
    }
    return g_failed == 0 ? 0 : 1;
}
