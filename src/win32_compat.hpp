#pragma once
// WarpGrid Windows (Win64 / MinGW / Clang / MSVC) compatibility shim.
// Completely inactive on Linux/macOS (#ifdef _WIN32). Zero external dependencies beyond Win32 + ws2_32.
#ifdef _WIN32

#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER)
#include <BaseTsd.h>
using ssize_t = SSIZE_T;
#ifndef strcasecmp
#define strcasecmp _stricmp
#endif
#ifndef strncasecmp
#define strncasecmp _strnicmp
#endif
#endif

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

namespace ink::win32 {

// One-time Winsock2 initializer for HTTP server & OTLP telemetry on Windows.
inline bool ensure_winsock() {
    static const bool ok = []() {
        WSADATA wsa{};
        return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    return ok;
}

inline int close_socket(int fd) {
    return ::closesocket(static_cast<SOCKET>(fd));
}

inline uint64_t available_ram_bytes() {
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return static_cast<uint64_t>(st.ullAvailPhys);
    return 0;
}

inline uint64_t total_ram_bytes() {
    MEMORYSTATUSEX st{};
    st.dwLength = sizeof(st);
    if (GlobalMemoryStatusEx(&st)) return static_cast<uint64_t>(st.ullTotalPhys);
    return 0;
}

// Prefetch memory-mapped GGUF pages into RAM (Windows equivalent of madvise(MADV_WILLNEED)).
inline void prefetch_memory(const void* addr, size_t bytes) {
    if (!addr || bytes == 0) return;
    struct Range {
        void* VirtualAddress;
        SIZE_T NumberOfBytes;
    };
    using Fn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, Range*, ULONG);
    HMODULE k32 = GetModuleHandleA("kernel32.dll");
    if (!k32) return;
    auto fn = reinterpret_cast<Fn>(GetProcAddress(k32, "PrefetchVirtualMemory"));
    if (!fn) return;
    Range r{const_cast<void*>(addr), static_cast<SIZE_T>(bytes)};
    (void)fn(GetCurrentProcess(), 1, &r, 0);
}

}  // namespace ink::win32

#endif  // _WIN32
