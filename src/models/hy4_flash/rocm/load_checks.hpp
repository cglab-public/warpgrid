#pragma once
#include "models/hy4_flash/fitq2_layout.hpp"
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {
namespace hy4_rocm {

/** Throws unless `arch` with this wave size is a gfx11 GPU, whose matrix instructions every kernel of the engine needs. */
inline void check_device(const std::string& arch, int wave_size) {
    if (arch.rfind("gfx11", 0) == 0 && wave_size == 32) return;
    throw std::runtime_error(
        "Hy4Flash ROCm: found GPU " + arch + " with wave size " + std::to_string(wave_size) +
        "; a gfx11 GPU with wave size 32 is needed");
}

/** Throws unless every tensor in the shards has the byte count that its manifest shape and code need. */
inline void check_payloads(const fitq2::Fitq2ModelArchive& archive) {
    const auto expect = [&](const std::string& name, const char* part, size_t bytes) {
        const size_t found = archive.part_bytes(name, part);
        if (found != bytes) {
            throw std::runtime_error(
                "Hy4Flash ROCm: " + name + "." + part + " has " + std::to_string(found) + " bytes instead of " +
                std::to_string(bytes));
        }
    };
    for (const auto& [name, r] : archive.manifest().tensors) {
        if (r.kind == fitq2::Fitq2Kind::Packed) {
            const auto rows = static_cast<size_t>(r.shape.at(0));
            const auto cols = static_cast<size_t>(r.shape.at(1));
            expect(name, "streams", fitq2::packed_stream_bytes(fitq2::lookup(r.code_id), rows, cols));
        } else {
            expect(name, r.kind == fitq2::Fitq2Kind::Signs ? "bits" : "data", hy4_fitq2::record_payload_bytes(r));
        }
    }
}

/**
 * Returns the bytes of `tables` that go to system memory when they are placed in order. A table is never split: it goes
 * to VRAM only when more than `reserve` bytes of `vram` stay free after it.
 */
inline size_t host_table_bytes(const std::vector<size_t>& tables, size_t vram, size_t reserve) {
    size_t host = 0u;
    for (const size_t bytes : tables) {
        if (vram > reserve && vram - reserve > bytes) {
            vram -= bytes;
        } else {
            host += bytes;
        }
    }
    return host;
}

/** Throws when `needed` bytes of system memory exceed `available`. An `available` of 0 means unknown. */
inline void check_host_memory(size_t needed, size_t available) {
    if (available == 0u || needed <= available) return;
    throw std::runtime_error(
        "Hy4Flash ROCm: loading needs " + std::to_string(needed >> 20) + " MiB of system memory for scratch, buffers and Engram tables, and " +
        std::to_string(available >> 20) + " MiB are available; lower --max-seq-len or --max-slots");
}

}
}
