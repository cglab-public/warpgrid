#pragma once
#include <cstddef>
#include <cuda_runtime.h>

namespace ink::hy4_cuda {

/**
 * One GPU block that is reserved before a checkpoint is read, and pieces of it for the weights. A model then needs no
 * more large blocks while the page cache fills the memory. Requests that do not fit get an allocation of their own.
 */
class DeviceArena {
public:
    static constexpr size_t kAlignment = 256u;

    DeviceArena() = default;
    ~DeviceArena() { reset(); }
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;

    /** Returns the size of the piece for a request of `bytes`. */
    static constexpr size_t piece_bytes(size_t bytes) { return (bytes + kAlignment - 1u) / kAlignment * kAlignment; }

    /** Reserves a block of `bytes`. The arena must be empty. */
    cudaError_t reserve(size_t bytes) {
        if (block_ != nullptr) return cudaErrorInvalidValue;
        void* p = nullptr;
        const cudaError_t result = cudaMalloc(&p, bytes);
        if (result != cudaSuccess) return result;
        block_ = static_cast<char*>(p);
        size_ = bytes;
        return cudaSuccess;
    }

    /** Gives `bytes` of GPU memory to `out`. `free` takes them back. */
    cudaError_t allocate(void** out, size_t bytes) {
        const size_t piece = piece_bytes(bytes);
        if (piece < bytes || piece > size_ - used_) return cudaMalloc(out, bytes);
        *out = block_ + used_;
        used_ += piece;
        return cudaSuccess;
    }

    /** Frees `p` unless it is a piece of the block, which stays until `reset`. */
    void free(void* p) noexcept {
        if (!owns(p)) cudaFree(p);
    }

    /** Returns whether `p` is a piece of the block. */
    bool owns(const void* p) const noexcept {
        const char* c = static_cast<const char*>(p);
        return block_ != nullptr && c >= block_ && c < block_ + size_;
    }

    /** Frees the block with all its pieces. */
    void reset() noexcept {
        if (block_ != nullptr) cudaFree(block_);
        block_ = nullptr;
        size_ = 0u;
        used_ = 0u;
    }

    size_t size() const noexcept { return size_; }
    size_t used() const noexcept { return used_; }

private:
    char* block_ = nullptr;
    size_t size_ = 0u;
    size_t used_ = 0u;
};

}
