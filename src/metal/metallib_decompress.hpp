#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__APPLE__) || defined(WARPGRID_HAS_ZLIB)
#ifndef WARPGRID_HAS_ZLIB
#define WARPGRID_HAS_ZLIB 1
#endif
#include <zlib.h>
#endif

#if defined(__OBJC__) && defined(__APPLE__)
#import <dispatch/dispatch.h>
#endif

namespace ink::metal {

inline bool decompress_metallib(const unsigned char* compressed,
                                size_t compressed_len,
                                size_t expected_raw_len,
                                std::vector<uint8_t>& out,
                                std::string& out_err) {
    out.clear();
    out_err.clear();
    if (!compressed || compressed_len == 0 || expected_raw_len == 0) {
        out_err = "invalid compressed metallib input";
        return false;
    }
#if defined(WARPGRID_HAS_ZLIB)
    out.resize(expected_raw_len);
    uLongf dest_len = static_cast<uLongf>(expected_raw_len);
    int rc = ::uncompress(out.data(), &dest_len, compressed, static_cast<uLong>(compressed_len));
    if (rc != Z_OK) {
        out.clear();
        out_err = "zlib uncompress failed with code " + std::to_string(rc);
        return false;
    }
    if (static_cast<size_t>(dest_len) != expected_raw_len) {
        out.clear();
        out_err = "metallib decompressed size mismatch";
        return false;
    }
    return true;
#else
    out_err = "zlib support not enabled";
    return false;
#endif
}

#if defined(__OBJC__) && defined(__APPLE__) && defined(WARPGRID_HAS_ZLIB)
inline dispatch_data_t create_metallib_dispatch_data(const unsigned char* compressed,
                                                     size_t compressed_len,
                                                     size_t expected_raw_len) {
    if (!compressed || compressed_len == 0 || expected_raw_len == 0) {
        return dispatch_data_empty;
    }
    void* buf = std::malloc(expected_raw_len);
    if (!buf) return dispatch_data_empty;
    uLongf dest_len = static_cast<uLongf>(expected_raw_len);
    int rc = ::uncompress(static_cast<Bytef*>(buf), &dest_len,
                          compressed, static_cast<uLong>(compressed_len));
    if (rc != Z_OK || static_cast<size_t>(dest_len) != expected_raw_len) {
        std::free(buf);
        return dispatch_data_empty;
    }
    return dispatch_data_create(buf, expected_raw_len,
                                dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0),
                                DISPATCH_DATA_DESTRUCTOR_FREE);
}
#endif

}
