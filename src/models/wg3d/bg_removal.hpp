#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <queue>
#include <string>
#include <vector>

namespace wg3d {

struct BgMaskResult {
    std::vector<float> alpha;
    bool used_border_flood = false;
    int bg_r = 255;
    int bg_g = 255;
    int bg_b = 255;
    float fg_fraction = 1.0f;
};

inline int rgb_linf(const unsigned char* rgba, size_t idx, int r, int g, int b) {
    int dr = std::abs(static_cast<int>(rgba[4 * idx + 0]) - r);
    int dg = std::abs(static_cast<int>(rgba[4 * idx + 1]) - g);
    int db = std::abs(static_cast<int>(rgba[4 * idx + 2]) - b);
    return std::max({dr, dg, db});
}

inline int rgb_linf_px(const unsigned char* rgba, size_t a, size_t b) {
    int dr = std::abs(static_cast<int>(rgba[4 * a + 0]) - static_cast<int>(rgba[4 * b + 0]));
    int dg = std::abs(static_cast<int>(rgba[4 * a + 1]) - static_cast<int>(rgba[4 * b + 1]));
    int db = std::abs(static_cast<int>(rgba[4 * a + 2]) - static_cast<int>(rgba[4 * b + 2]));
    return std::max({dr, dg, db});
}

// Compute foreground alpha mask [0, 1] for an RGBA image.
// - Preserves explicit alpha if present (e.g. BiRefNet --cutout PNGs).
// - In "auto" mode on opaque RGB/JPG/PNG studio images (white, gray 149/149/149,
//   colored or soft-gradient backdrops), performs border-seeded adaptive BFS flood-fill
//   so studio backgrounds are removed cleanly without punching holes inside the subject.
// - In "threshold" mode, keeps legacy white-background threshold (min(R,G,B) < 232).
inline BgMaskResult compute_auto_alpha_mask(const unsigned char* rgba, int W, int H,
                                            const std::string& bg_removal = "auto") {
    BgMaskResult out;
    const size_t N = static_cast<size_t>(W) * static_cast<size_t>(H);
    out.alpha.assign(N, 1.0f);
    if (W <= 0 || H <= 0 || !rgba) return out;

    bool has_alpha = false;
    for (size_t i = 0; i < N; ++i) {
        if (rgba[4 * i + 3] < 250) {
            has_alpha = true;
            break;
        }
    }
    if (has_alpha) {
        size_t fg = 0;
        for (size_t i = 0; i < N; ++i) {
            out.alpha[i] = rgba[4 * i + 3] / 255.0f;
            if (out.alpha[i] > 0.5f) ++fg;
        }
        out.fg_fraction = static_cast<float>(fg) / static_cast<float>(N);
        return out;
    }

    auto legacy_white = [&]() {
        size_t fg = 0;
        for (size_t i = 0; i < N; ++i) {
            int mn = std::min({static_cast<int>(rgba[4 * i + 0]),
                               static_cast<int>(rgba[4 * i + 1]),
                               static_cast<int>(rgba[4 * i + 2])});
            out.alpha[i] = (mn < 232) ? 1.0f : 0.0f;
            if (out.alpha[i] > 0.5f) ++fg;
        }
        out.fg_fraction = static_cast<float>(fg) / static_cast<float>(N);
        if (out.fg_fraction < 0.02f) {
            std::fill(out.alpha.begin(), out.alpha.end(), 1.0f);
            out.fg_fraction = 1.0f;
        }
    };

    if (bg_removal == "threshold" || W < 8 || H < 8) {
        legacy_white();
        return out;
    }

    // 1. Sample 1px perimeter border and compute median RGB + per-channel MAD.
    std::vector<int> br, bg, bb;
    std::vector<size_t> border_idx;
    border_idx.reserve(static_cast<size_t>(2 * (W + H)));
    auto add_border = [&](int x, int y) {
        size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
        border_idx.push_back(idx);
        br.push_back(rgba[4 * idx + 0]);
        bg.push_back(rgba[4 * idx + 1]);
        bb.push_back(rgba[4 * idx + 2]);
    };
    for (int x = 0; x < W; ++x) {
        add_border(x, 0);
        add_border(x, H - 1);
    }
    for (int y = 1; y < H - 1; ++y) {
        add_border(0, y);
        add_border(W - 1, y);
    }

    auto median_of = [](std::vector<int> v) -> int {
        size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return v[mid];
    };
    const int med_r = median_of(br);
    const int med_g = median_of(bg);
    const int med_b = median_of(bb);
    out.bg_r = med_r;
    out.bg_g = med_g;
    out.bg_b = med_b;

    auto mad_of = [&](const std::vector<int>& v, int med) -> int {
        std::vector<int> d(v.size());
        for (size_t i = 0; i < v.size(); ++i) d[i] = std::abs(v[i] - med);
        return median_of(std::move(d));
    };
    const int mad_max = std::max({mad_of(br, med_r), mad_of(bg, med_g), mad_of(bb, med_b)});
    const float global_tol = std::clamp(std::max(26.0f, 3.5f * static_cast<float>(mad_max) + 12.0f), 26.0f, 56.0f);
    const float ext_tol    = global_tol * 1.45f;
    const float step_tol   = std::clamp(std::max(12.0f, 2.0f * static_cast<float>(mad_max) + 6.0f), 12.0f, 24.0f);

    size_t border_matches = 0;
    for (size_t idx : border_idx) {
        if (rgb_linf(rgba, idx, med_r, med_g, med_b) <= global_tol) {
            ++border_matches;
        }
    }
    const float border_ratio = static_cast<float>(border_matches) / static_cast<float>(border_idx.size());

    if (border_ratio < 0.55f) {
        legacy_white();
        return out;
    }

    // 2. Border-seeded 4-connected BFS flood-fill (never punches holes inside subject).
    std::vector<uint8_t> is_bg(N, 0);
    std::queue<size_t> q;
    for (size_t idx : border_idx) {
        if (!is_bg[idx] && rgb_linf(rgba, idx, med_r, med_g, med_b) <= global_tol) {
            is_bg[idx] = 1;
            q.push(idx);
        }
    }

    size_t bg_count = 0;
    while (!q.empty()) {
        size_t cur = q.front();
        q.pop();
        ++bg_count;
        int cx = static_cast<int>(cur % static_cast<size_t>(W));
        int cy = static_cast<int>(cur / static_cast<size_t>(W));
        const int dx[4] = {-1, 1, 0, 0};
        const int dy[4] = {0, 0, -1, 1};
        for (int k = 0; k < 4; ++k) {
            int nx = cx + dx[k];
            int ny = cy + dy[k];
            if (nx < 0 || ny < 0 || nx >= W || ny >= H) continue;
            size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(W) + static_cast<size_t>(nx);
            if (is_bg[nidx]) continue;
            int d_bg = rgb_linf(rgba, nidx, med_r, med_g, med_b);
            if (d_bg <= global_tol || (d_bg <= ext_tol && rgb_linf_px(rgba, cur, nidx) <= step_tol)) {
                is_bg[nidx] = 1;
                q.push(nidx);
            }
        }
    }

    const float fg_frac = 1.0f - static_cast<float>(bg_count) / static_cast<float>(N);
    if (fg_frac < 0.02f || fg_frac > 0.96f) {
        legacy_white();
        return out;
    }

    // 3. Convert mask to alpha with 1px soft anti-alias transition on foreground boundary.
    out.used_border_flood = true;
    out.fg_fraction = fg_frac;
    const float feather_hi = global_tol * 1.55f;
    for (size_t i = 0; i < N; ++i) {
        if (is_bg[i]) {
            out.alpha[i] = 0.0f;
            continue;
        }
        int x = static_cast<int>(i % static_cast<size_t>(W));
        int y = static_cast<int>(i / static_cast<size_t>(W));
        bool touches_bg =
            (x > 0 && is_bg[i - 1]) || (x + 1 < W && is_bg[i + 1]) ||
            (y > 0 && is_bg[i - static_cast<size_t>(W)]) || (y + 1 < H && is_bg[i + static_cast<size_t>(W)]);
        if (touches_bg) {
            int d_bg = rgb_linf(rgba, i, med_r, med_g, med_b);
            if (d_bg < feather_hi && feather_hi > global_tol) {
                float t = (static_cast<float>(d_bg) - global_tol) / (feather_hi - global_tol);
                out.alpha[i] = std::clamp(t, 0.15f, 1.0f);
            } else {
                out.alpha[i] = 1.0f;
            }
        } else {
            out.alpha[i] = 1.0f;
        }
    }
    return out;
}

}  // namespace wg3d
