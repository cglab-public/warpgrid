#pragma once
#include "safetensors.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

inline float pca_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t pca_f32_to_bf16(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((x >> 16) | 0x40u);
    }
    return static_cast<uint16_t>((x + 0x7FFFu + ((x >> 16) & 1u)) >> 16);
}

inline float pca_f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 113u;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t pca_f32_to_f16(float f) {
    uint32_t x = 0u;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x7FFFFFu;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 112;
    if (((x >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0u));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t sh = static_cast<uint32_t>(14 - exp);
        uint32_t half = mant >> sh;
        uint32_t rem = mant & ((1u << sh) - 1u);
        uint32_t mid = 1u << (sh - 1u);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(half);
}

inline bool nemochonk_parse_dual_stream_env(const char* val) {
    if (!val || val[0] == '\0') return true;
    std::string s(val);
    if (s == "0" || s == "false" || s == "FALSE" || s == "off" || s == "OFF" || s == "no" || s == "NO") {
        return false;
    }
    return true;
}

inline bool nemochonk_dual_stream_enabled() {
    return nemochonk_parse_dual_stream_env(std::getenv("WARPGRID_NC_DUAL_STREAM"));
}

struct PcaLmHeadHost {
    int hidden_size = 0;
    int vocab_size = 0;
    int rank = 0;
    std::vector<uint16_t> u_bf16;
    std::vector<uint16_t> v_bf16;
};

inline void pca_convert_f16_to_bf16_inplace(std::vector<uint16_t>& buf) {
    for (uint16_t& w : buf) {
        w = pca_f32_to_bf16(pca_f16_to_f32(w));
    }
}

inline PcaLmHeadHost load_pca_lm_head(const std::string& path, int expected_hidden, int expected_vocab) {
    if (path.empty()) {
        throw std::runtime_error("PCA draft lm_head: empty path");
    }
    std::ifstream probe(path, std::ios::binary);
    if (!probe.is_open()) {
        throw std::runtime_error("PCA draft lm_head: failed to open " + path);
    }
    char magic[8] = {};
    probe.read(magic, 8);
    if (probe.gcount() == 8 && std::memcmp(magic, "WGPCA001", 8) == 0) {
        uint32_t hdr[5] = {};
        probe.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (probe.gcount() != static_cast<std::streamsize>(sizeof(hdr))) {
            throw std::runtime_error("PCA draft lm_head: truncated binary header in " + path);
        }
        const uint32_t version = hdr[0];
        const uint32_t h = hdr[1];
        const uint32_t v = hdr[2];
        const uint32_t r = hdr[3];
        const uint32_t dtype = hdr[4];
        if (version != 1u) {
            throw std::runtime_error("PCA draft lm_head: unsupported binary version " + std::to_string(version));
        }
        if (dtype != 0u && dtype != 1u) {
            throw std::runtime_error("PCA draft lm_head: unsupported binary dtype " + std::to_string(dtype));
        }
        if (static_cast<int>(h) != expected_hidden || static_cast<int>(v) != expected_vocab) {
            throw std::runtime_error("PCA draft lm_head: shape mismatch in " + path);
        }
        if (r == 0u || r > h) {
            throw std::runtime_error("PCA draft lm_head: invalid rank " + std::to_string(r));
        }
        PcaLmHeadHost out;
        out.hidden_size = static_cast<int>(h);
        out.vocab_size = static_cast<int>(v);
        out.rank = static_cast<int>(r);
        out.u_bf16.resize(static_cast<size_t>(h) * static_cast<size_t>(r));
        out.v_bf16.resize(static_cast<size_t>(v) * static_cast<size_t>(r));
        const size_t u_bytes = out.u_bf16.size() * sizeof(uint16_t);
        const size_t v_bytes = out.v_bf16.size() * sizeof(uint16_t);
        probe.read(reinterpret_cast<char*>(out.u_bf16.data()), static_cast<std::streamsize>(u_bytes));
        if (probe.gcount() != static_cast<std::streamsize>(u_bytes)) {
            throw std::runtime_error("PCA draft lm_head: truncated u_proj in " + path);
        }
        probe.read(reinterpret_cast<char*>(out.v_bf16.data()), static_cast<std::streamsize>(v_bytes));
        if (probe.gcount() != static_cast<std::streamsize>(v_bytes)) {
            throw std::runtime_error("PCA draft lm_head: truncated v_proj in " + path);
        }
        if (dtype == 1u) {
            pca_convert_f16_to_bf16_inplace(out.u_bf16);
            pca_convert_f16_to_bf16_inplace(out.v_bf16);
        }
        return out;
    }
    probe.close();

    SafetensorsFile st;
    st.open(path);
    if (!st.has("u_proj") || !st.has("v_proj")) {
        throw std::runtime_error("PCA draft lm_head: safetensors must contain u_proj and v_proj");
    }
    const auto& u_info = st.info("u_proj");
    const auto& v_info = st.info("v_proj");
    if ((u_info.dtype != "BF16" && u_info.dtype != "F16") ||
        (v_info.dtype != "BF16" && v_info.dtype != "F16")) {
        throw std::runtime_error("PCA draft lm_head: expected BF16 or F16 tensors");
    }
    if (u_info.shape.size() != 2 || v_info.shape.size() != 2) {
        throw std::runtime_error("PCA draft lm_head: u_proj and v_proj must be 2D tensors");
    }
    const int64_t h = u_info.shape[0];
    const int64_t r = u_info.shape[1];
    const int64_t v = v_info.shape[0];
    const int64_t rv = v_info.shape[1];
    if (h != expected_hidden || v != expected_vocab || r != rv || r <= 0 || r > h) {
        throw std::runtime_error("PCA draft lm_head: tensor shape mismatch in " + path);
    }

    PcaLmHeadHost out;
    out.hidden_size = static_cast<int>(h);
    out.vocab_size = static_cast<int>(v);
    out.rank = static_cast<int>(r);
    out.u_bf16.resize(static_cast<size_t>(h) * static_cast<size_t>(r));
    out.v_bf16.resize(static_cast<size_t>(v) * static_cast<size_t>(r));
    st.read_into("u_proj", out.u_bf16.data(), out.u_bf16.size() * sizeof(uint16_t));
    st.read_into("v_proj", out.v_bf16.data(), out.v_bf16.size() * sizeof(uint16_t));
    if (u_info.dtype == "F16") pca_convert_f16_to_bf16_inplace(out.u_bf16);
    if (v_info.dtype == "F16") pca_convert_f16_to_bf16_inplace(out.v_bf16);
    return out;
}

}
