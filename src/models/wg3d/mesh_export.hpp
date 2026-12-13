#pragma once

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace wg3d {

// TRELLIS.2 / Pixal3D latent normalization statistics (matches trellis.cpp exactly).
inline constexpr float kShapeMean[32] = {
    0.781296f,  0.018091f, -0.495192f, -0.558457f,  1.060530f,  0.093252f,  1.518149f, -0.933218f,
   -0.732996f,  2.604095f, -0.118341f, -2.143904f,  0.495076f, -2.179512f, -2.130751f, -0.996944f,
    0.261421f, -2.217463f,  1.260067f, -0.150213f,  3.790713f,  1.481266f, -1.046058f, -1.523667f,
   -0.059621f,  2.220780f,  1.621212f,  0.877230f,  0.567247f, -3.175944f, -3.186688f,  1.578665f
};
inline constexpr float kShapeStd[32] = {
    5.972266f, 4.706852f, 5.445010f, 5.209927f, 5.320220f, 4.547237f, 5.020802f, 5.444004f,
    5.226681f, 5.683095f, 4.831436f, 5.286469f, 5.652043f, 5.367606f, 5.525084f, 4.730578f,
    4.805265f, 5.124013f, 5.530808f, 5.619001f, 5.103930f, 5.417670f, 5.269677f, 5.547194f,
    5.634698f, 5.235274f, 6.110351f, 5.511298f, 6.237273f, 4.879207f, 5.347008f, 5.405691f
};
inline constexpr float kTexMean[32] = {
    3.501659f,  2.212398f,  2.226094f,  0.251093f, -0.026248f, -0.687364f,  0.439898f, -0.928075f,
    0.029398f, -0.339596f, -0.869527f,  1.038479f, -0.972385f,  0.126042f, -1.129303f,  0.455149f,
   -1.209521f,  2.069067f,  0.544735f,  2.569128f, -0.323407f,  2.293000f, -1.925608f, -1.217717f,
    1.213905f,  0.971588f, -0.023631f,  0.106750f,  2.021786f,  0.250524f, -0.662387f, -0.768862f
};
inline constexpr float kTexStd[32] = {
    2.665652f, 2.743913f, 2.765121f, 2.595319f, 3.037293f, 2.291316f, 2.144656f, 2.911822f,
    2.969419f, 2.501689f, 2.154811f, 3.163343f, 2.621215f, 2.381943f, 3.186697f, 3.021588f,
    2.295916f, 3.234985f, 3.233086f, 2.260140f, 2.874801f, 2.810596f, 3.292720f, 2.674999f,
    2.680878f, 2.372054f, 2.451546f, 2.353556f, 2.995195f, 2.379849f, 2.786195f, 2.775190f
};

struct MeshData {
    std::vector<float> verts;    // [V * 3] Z-up world coordinates in [-0.5, 0.5]
    std::vector<int32_t> faces;  // [F * 3] triangle vertex indices

    int64_t num_verts() const { return (int64_t)(verts.size() / 3); }
    int64_t num_faces() const { return (int64_t)(faces.size() / 3); }
};

inline float dg_sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float dg_softplusf(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

// Extract triangle mesh from FlexiDualGrid 7-channel voxel output (exact match to o_voxel / trellis.cpp).
// coords: [N] voxel coordinates @res
// feats7: [N * 7] token-major (F7[ch + 7 * i]):
//   ch 0..2: dual vertex offset logits -> (2*sigmoid - 0.5)
//   ch 3..5: x/y/z edge intersection signs (> 0 emits quad)
//   ch 6:    quad split weight logit (softplus)
inline MeshData dual_grid_to_mesh(const std::vector<std::array<int, 3>>& coords,
                                  const std::vector<float>& feats7,
                                  int res) {
    static constexpr int kOff[3][4][3] = {
        { {0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0} },  // x-axis
        { {0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1} },  // y-axis
        { {0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0} },  // z-axis
    };

    const int64_t N = (int64_t)coords.size();
    MeshData mesh;
    if (N == 0 || (int64_t)feats7.size() < N * 7 || res <= 0) return mesh;

    const float* F7 = feats7.data();
    const float vs = 1.0f / (float)res;
    const float org = -0.5f;

    mesh.verts.resize((size_t)N * 3u);
    for (int64_t i = 0; i < N; ++i) {
        const float* fi = F7 + (size_t)i * 7u;
        for (int a = 0; a < 3; ++a) {
            float dv = 2.0f * dg_sigmoidf(fi[a]) - 0.5f;
            mesh.verts[(size_t)i * 3u + (size_t)a] = ((float)coords[(size_t)i][a] + dv) * vs + org;
        }
    }

    auto key = [](int x, int y, int z) -> uint64_t {
        return ((uint64_t)(uint32_t)x << 40) | ((uint64_t)(uint32_t)y << 20) | (uint64_t)(uint32_t)z;
    };

    std::unordered_map<uint64_t, int32_t> cmap;
    cmap.reserve((size_t)N * 2u);
    for (int64_t i = 0; i < N; ++i) {
        cmap.emplace(key(coords[(size_t)i][0], coords[(size_t)i][1], coords[(size_t)i][2]), (int32_t)i);
    }

    mesh.faces.reserve((size_t)N * 7u);
    for (int64_t i = 0; i < N; ++i) {
        const int x = coords[(size_t)i][0];
        const int y = coords[(size_t)i][1];
        const int z = coords[(size_t)i][2];
        const float* fi = F7 + (size_t)i * 7u;
        for (int a = 0; a < 3; ++a) {
            if (fi[3 + a] <= 0.0f) continue;
            int32_t q[4];
            bool ok = true;
            for (int k = 0; k < 4; ++k) {
                auto it = cmap.find(key(x + kOff[a][k][0], y + kOff[a][k][1], z + kOff[a][k][2]));
                if (it == cmap.end()) {
                    ok = false;
                    break;
                }
                q[k] = it->second;
            }
            if (!ok) continue;
            float w02 = dg_softplusf(F7[6 + (size_t)q[0] * 7u]) * dg_softplusf(F7[6 + (size_t)q[2] * 7u]);
            float w13 = dg_softplusf(F7[6 + (size_t)q[1] * 7u]) * dg_softplusf(F7[6 + (size_t)q[3] * 7u]);
            if (w02 > w13) {
                mesh.faces.push_back(q[0]); mesh.faces.push_back(q[1]); mesh.faces.push_back(q[2]);
                mesh.faces.push_back(q[0]); mesh.faces.push_back(q[2]); mesh.faces.push_back(q[3]);
            } else {
                mesh.faces.push_back(q[0]); mesh.faces.push_back(q[1]); mesh.faces.push_back(q[3]);
                mesh.faces.push_back(q[3]); mesh.faces.push_back(q[1]); mesh.faces.push_back(q[2]);
            }
        }
    }
    return mesh;
}

// Quantize fine coords @src_res to the HR token grid (hr_res/16) with adaptive token-budget backoff.
// TRELLIS.2 uses floor(u * grid); Pixal3D uses round(u * (grid - 1)) to keep pixel-aligned projection registered.
inline std::vector<std::array<int, 3>> quantize_with_backoff(const std::vector<std::array<int, 3>>& fine,
                                                             int src_res, int hr_target, int max_tok,
                                                             bool is_pixal3d, int& hr_res_out) {
    const int floor_res = hr_target >= 1024 ? 1024 : 512;
    int hr_res = hr_target;
    for (;;) {
        const int gi = hr_res / 16;
        const float g = is_pixal3d ? (float)(gi - 1) : (float)gi;
        const float sr = (float)src_res;
        auto qz = [&](float c) -> int {
            int v = is_pixal3d ? (int)std::lrintf((c + 0.5f) / sr * g)
                               : (int)((c + 0.5f) / sr * g);
            return std::clamp(v, 0, gi - 1);
        };
        std::set<std::array<int, 3>> q;
        for (const auto& c : fine) {
            q.insert({qz((float)c[0]), qz((float)c[1]), qz((float)c[2])});
        }
        if ((int)q.size() < max_tok || hr_res <= floor_res) {
            hr_res_out = hr_res;
            return std::vector<std::array<int, 3>>(q.begin(), q.end());
        }
        hr_res = std::max(floor_res, hr_res - 128);
    }
}

namespace detail {
inline void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back((uint8_t)(v & 0xFFu));
    buf.push_back((uint8_t)((v >> 8) & 0xFFu));
    buf.push_back((uint8_t)((v >> 16) & 0xFFu));
    buf.push_back((uint8_t)((v >> 24) & 0xFFu));
}

inline std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char ch : s) {
        if (ch == '"') out += "\\\"";
        else if (ch == '\\') out += "\\\\";
        else if (ch == '\n') out += "\\n";
        else if (ch == '\r') out += "\\r";
        else if (ch == '\t') out += "\\t";
        else if (ch >= 0x20) out.push_back((char)ch);
    }
    return out;
}
}  // namespace detail

// Write glTF 2.0 binary (.glb) with Z-up -> glTF Y-up rotation (x,y,z) -> (x,z,-y),
// optional per-vertex RGB COLOR_0 [V * 3], and seed metadata. Matches trellis.cpp write_glb.
inline bool write_glb(const std::string& path,
                      const MeshData& mesh,
                      const std::vector<float>* vertex_colors = nullptr,
                      int64_t seed = 42,
                      const char* generator = "warpgrid-3d (wg3d sm_89)") {
    const int64_t V = mesh.num_verts();
    const int64_t F = mesh.num_faces();
    const bool has_colors = vertex_colors && (int64_t)vertex_colors->size() == V * 3;

    // 1. Rotate (ox, oy, oz) -> (ox, oz, -oy) and compute AABB min/max
    std::vector<float> pos((size_t)V * 3u);
    float mn[3] = {FLT_MAX, FLT_MAX, FLT_MAX};
    float mx[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    for (int64_t i = 0; i < V; ++i) {
        float ox = mesh.verts[(size_t)i * 3u + 0];
        float oy = mesh.verts[(size_t)i * 3u + 1];
        float oz = mesh.verts[(size_t)i * 3u + 2];
        float p[3] = {ox, oz, -oy};
        for (int c = 0; c < 3; ++c) {
            pos[(size_t)i * 3u + (size_t)c] = p[c];
            if (p[c] < mn[c]) mn[c] = p[c];
            if (p[c] > mx[c]) mx[c] = p[c];
        }
    }
    if (V == 0) {
        mn[0] = mn[1] = mn[2] = 0.0f;
        mx[0] = mx[1] = mx[2] = 0.0f;
    }

    // 2. BIN chunk payload: positions (V*12) + indices (F*12 uint32) + optional colors (V*12)
    const uint64_t pos_bytes = (uint64_t)V * 12u;
    const uint64_t idx_bytes = (uint64_t)F * 12u;
    const uint64_t col_bytes = has_colors ? (uint64_t)V * 12u : 0u;
    const uint64_t raw_bin_bytes = pos_bytes + idx_bytes + col_bytes;
    if (raw_bin_bytes > 0xFFFF0000ull) {
        std::fprintf(stderr, "wg3d write_glb: mesh exceeds 4 GiB glTF BIN limit\n");
        return false;
    }

    const uint64_t padded_bin_bytes = (raw_bin_bytes + 3u) & ~3ull;

    // 3. JSON chunk
    char attr[64], acc2[192], bv2[192];
    if (has_colors) {
        std::snprintf(attr, sizeof(attr), "\"POSITION\":0,\"COLOR_0\":2");
        std::snprintf(acc2, sizeof(acc2),
                      ",{\"bufferView\":2,\"componentType\":5126,\"count\":%lld,\"type\":\"VEC3\"}",
                      (long long)V);
        std::snprintf(bv2, sizeof(bv2),
                      ",{\"buffer\":0,\"byteOffset\":%llu,\"byteLength\":%llu,\"target\":34962}",
                      (unsigned long long)(pos_bytes + idx_bytes), (unsigned long long)col_bytes);
    } else {
        std::snprintf(attr, sizeof(attr), "\"POSITION\":0");
        acc2[0] = '\0';
        bv2[0] = '\0';
    }

    char buf[4096];
    std::snprintf(
        buf, sizeof(buf),
        "{\"asset\":{\"version\":\"2.0\",\"minVersion\":\"2.0\",\"generator\":\"%s\","
        "\"extras\":{\"seed\":%lld}},"
        "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],\"nodes\":[{\"mesh\":0}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{%s},\"indices\":1,\"mode\":4}]}],"
        "\"accessors\":["
        "{\"bufferView\":0,\"componentType\":5126,\"count\":%lld,\"type\":\"VEC3\","
        "\"min\":[%.9g,%.9g,%.9g],\"max\":[%.9g,%.9g,%.9g]},"
        "{\"bufferView\":1,\"componentType\":5125,\"count\":%lld,\"type\":\"SCALAR\"}%s],"
        "\"bufferViews\":["
        "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%llu,\"target\":34962},"
        "{\"buffer\":0,\"byteOffset\":%llu,\"byteLength\":%llu,\"target\":34963}%s],"
        "\"buffers\":[{\"byteLength\":%llu}]}",
        generator ? generator : "warpgrid-3d", (long long)seed, attr, (long long)V,
        mn[0], mn[1], mn[2], mx[0], mx[1], mx[2], (long long)(F * 3), acc2,
        (unsigned long long)pos_bytes, (unsigned long long)pos_bytes,
        (unsigned long long)idx_bytes, bv2, (unsigned long long)raw_bin_bytes);

    std::string json(buf);
    while (json.size() % 4 != 0) json.push_back(' ');

    const uint32_t json_len = (uint32_t)json.size();
    const uint32_t bin_len = (uint32_t)padded_bin_bytes;
    const uint32_t total_len = 12u + 8u + json_len + 8u + bin_len;

    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;

    // Stream chunks directly to disk to avoid doubling peak host RAM on 3.5M+ vert meshes.
    std::vector<uint8_t> hdr;
    hdr.reserve(20);
    detail::append_u32_le(hdr, 0x46546C67u);  // "glTF"
    detail::append_u32_le(hdr, 2u);           // version 2
    detail::append_u32_le(hdr, total_len);
    detail::append_u32_le(hdr, json_len);
    detail::append_u32_le(hdr, 0x4E4F534Au);  // "JSON"

    bool ok = std::fwrite(hdr.data(), 1, hdr.size(), f) == hdr.size();
    if (ok) ok = std::fwrite(json.data(), 1, json.size(), f) == json.size();

    std::vector<uint8_t> bin_hdr;
    bin_hdr.reserve(8);
    detail::append_u32_le(bin_hdr, bin_len);
    detail::append_u32_le(bin_hdr, 0x004E4942u);  // "BIN\0"
    if (ok) ok = std::fwrite(bin_hdr.data(), 1, bin_hdr.size(), f) == bin_hdr.size();

    if (ok && pos_bytes > 0) ok = std::fwrite(pos.data(), 1, pos_bytes, f) == pos_bytes;
    if (ok && idx_bytes > 0) {
        // int32 non-negative vertex indices have identical little-endian bits to uint32
        ok = std::fwrite(mesh.faces.data(), 1, idx_bytes, f) == idx_bytes;
    }
    if (ok && has_colors && col_bytes > 0) {
        ok = std::fwrite(vertex_colors->data(), 1, col_bytes, f) == col_bytes;
    }
    if (ok && padded_bin_bytes > raw_bin_bytes) {
        uint8_t zeros[4] = {0, 0, 0, 0};
        size_t pad = (size_t)(padded_bin_bytes - raw_bin_bytes);
        ok = std::fwrite(zeros, 1, pad, f) == pad;
    }

    std::fclose(f);
    return ok;
}

struct RunMetrics {
    std::string model = "trellis";
    std::string precision = "bf16";
    std::string input_path;
    std::string output_path;
    int target_res = 1024;
    int final_res = 1024;
    int steps = 12;
    uint32_t seed = 42;
    bool textured = false;
    int n_lr_tokens = 0;
    int n_hr_tokens = 0;
    int64_t decoded_voxels = 0;
    int64_t mesh_verts = 0;
    int64_t mesh_faces = 0;
    double dinov3_ms = 0.0;
    double ss_flow_ms = 0.0;
    double ss_dec_ms = 0.0;
    double shape_lr_ms = 0.0;
    double shape_upsample_ms = 0.0;
    double shape_hr_ms = 0.0;
    double shape_dec_ms = 0.0;
    double tex_flow_ms = 0.0;
    double tex_dec_ms = 0.0;
    double mesh_export_ms = 0.0;
    double total_ms = 0.0;
    double peak_vram_mib = 0.0;
    double vram_budget_mib = 5200.0;
    int oom_events = 0;
};

inline bool write_json_metrics(const std::string& path, const RunMetrics& m) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    std::fprintf(
        f,
        "{\n"
        "  \"runtime\": \"warpgrid-3d\",\n"
        "  \"model\": \"%s\",\n"
        "  \"precision\": \"%s\",\n"
        "  \"input\": \"%s\",\n"
        "  \"output\": \"%s\",\n"
        "  \"target_res\": %d,\n"
        "  \"final_res\": %d,\n"
        "  \"steps\": %d,\n"
        "  \"seed\": %u,\n"
        "  \"textured\": %s,\n"
        "  \"counts\": {\n"
        "    \"n_lr_tokens\": %d,\n"
        "    \"n_hr_tokens\": %d,\n"
        "    \"decoded_voxels\": %lld,\n"
        "    \"mesh_verts\": %lld,\n"
        "    \"mesh_faces\": %lld\n"
        "  },\n"
        "  \"timings_ms\": {\n"
        "    \"dinov3\": %.2f,\n"
        "    \"ss_flow\": %.2f,\n"
        "    \"ss_dec\": %.2f,\n"
        "    \"shape_lr\": %.2f,\n"
        "    \"shape_upsample\": %.2f,\n"
        "    \"shape_hr\": %.2f,\n"
        "    \"shape_dec\": %.2f,\n"
        "    \"tex_flow\": %.2f,\n"
        "    \"tex_dec\": %.2f,\n"
        "    \"mesh_export\": %.2f,\n"
        "    \"total\": %.2f\n"
        "  },\n"
        "  \"memory\": {\n"
        "    \"peak_vram_mib\": %.1f,\n"
        "    \"vram_budget_mib\": %.1f,\n"
        "    \"oom_events\": %d\n"
        "  }\n"
        "}\n",
        detail::json_escape_str(m.model).c_str(),
        detail::json_escape_str(m.precision).c_str(),
        detail::json_escape_str(m.input_path).c_str(),
        detail::json_escape_str(m.output_path).c_str(),
        m.target_res, m.final_res, m.steps, m.seed,
        m.textured ? "true" : "false",
        m.n_lr_tokens, m.n_hr_tokens,
        (long long)m.decoded_voxels, (long long)m.mesh_verts, (long long)m.mesh_faces,
        m.dinov3_ms, m.ss_flow_ms, m.ss_dec_ms, m.shape_lr_ms, m.shape_upsample_ms,
        m.shape_hr_ms, m.shape_dec_ms, m.tex_flow_ms, m.tex_dec_ms, m.mesh_export_ms,
        m.total_ms, m.peak_vram_mib, m.vram_budget_mib, m.oom_events);
    std::fclose(f);
    return true;
}

}  // namespace wg3d
