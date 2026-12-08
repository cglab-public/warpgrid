// WarpGrid Android JNI Bridge for com.warpgrid.android.WarpGridNative.
//
// Compiled ONLY when building libwarpgrid_android.so (ANDROID=1 ANDROID_JNI=1).
// Zero bytes added to desktop or standalone CLI binaries.
//
// Kotlin/Java declaration:
//   package com.warpgrid.android
//   object WarpGridNative {
//       init { System.loadLibrary("warpgrid_android") }
//       interface TokenCallback { fun onToken(piece: String): Boolean }
//       external fun nativeInit(): Int
//       external fun nativeLoadModel(modelPath: String, maxSeq: Int, threads: Int, useVulkan: Boolean, kvQ8: Int): Int
//       external fun nativeGenerate(prompt: String, maxTokens: Int, temp: Float, callback: TokenCallback?): Int
//       external fun nativeCancel()
//       external fun nativeUnload()
//       external fun nativeIsLoaded(): Boolean
//       external fun nativeHwInfoJson(): String
//       external fun nativeMetricsJson(): String
//       external fun nativeLastError(): String
//   }

#define WARPGRID_MOBILE_API_IMPLEMENTATION
#include "warpgrid_mobile_api.h"

#include <jni.h>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// Convert arbitrary UTF-8 (including 4-byte emoji and PT-BR accents) to UTF-16 jchar array.
// Avoids JNI NewStringUTF crashes on supplementary Unicode planes (Modified UTF-8 limitation).
static jstring utf8_to_jstring(JNIEnv* env, const char* utf8) {
    if (!utf8) return env->NewStringUTF("");
    std::vector<jchar> out;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(utf8);
    while (*p) {
        uint32_t cp = 0;
        if ((*p & 0x80u) == 0) {
            cp = *p++;
        } else if ((*p & 0xE0u) == 0xC0u && p[1]) {
            cp = ((uint32_t)(p[0] & 0x1Fu) << 6) | (uint32_t)(p[1] & 0x3Fu);
            p += 2;
        } else if ((*p & 0xF0u) == 0xE0u && p[1] && p[2]) {
            cp = ((uint32_t)(p[0] & 0x0Fu) << 12) | ((uint32_t)(p[1] & 0x3Fu) << 6) | (uint32_t)(p[2] & 0x3Fu);
            p += 3;
        } else if ((*p & 0xF8u) == 0xF0u && p[1] && p[2] && p[3]) {
            cp = ((uint32_t)(p[0] & 0x07u) << 18) | ((uint32_t)(p[1] & 0x3Fu) << 12) |
                 ((uint32_t)(p[2] & 0x3Fu) << 6) | (uint32_t)(p[3] & 0x3Fu);
            p += 4;
        } else {
            cp = 0xFFFDu;
            ++p;
        }
        if (cp <= 0xFFFFu) {
            out.push_back(static_cast<jchar>(cp));
        } else if (cp <= 0x10FFFFu) {
            cp -= 0x10000u;
            out.push_back(static_cast<jchar>(0xD800u | (cp >> 10)));
            out.push_back(static_cast<jchar>(0xDC00u | (cp & 0x3FFu)));
        } else {
            out.push_back(static_cast<jchar>(0xFFFDu));
        }
    }
    return env->NewString(out.data(), static_cast<jsize>(out.size()));
}

static std::string jstring_to_utf8(JNIEnv* env, jstring jstr) {
    if (!jstr) return {};
    const jsize len = env->GetStringLength(jstr);
    if (len <= 0) return {};
    const jchar* chars = env->GetStringChars(jstr, nullptr);
    if (!chars) return {};
    std::string out;
    out.reserve(static_cast<size_t>(len) * 2);
    for (jsize i = 0; i < len; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800u && cp <= 0xDBFFu && i + 1 < len) {
            uint32_t lo = chars[i + 1];
            if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                ++i;
            }
        }
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    env->ReleaseStringChars(jstr, chars);
    return out;
}

struct JniCallbackCtx {
    JNIEnv* env = nullptr;
    jobject callback_obj = nullptr;
    jmethodID on_token_bool = nullptr;
    jmethodID on_token_void = nullptr;
};

static int jni_token_trampoline(const char* utf8_piece, void* user_data) {
    auto* ctx = static_cast<JniCallbackCtx*>(user_data);
    if (!ctx || !ctx->env || !ctx->callback_obj) return 0;
    jstring jpiece = utf8_to_jstring(ctx->env, utf8_piece);
    if (!jpiece) return 1;
    int stop = 0;
    if (ctx->on_token_bool) {
        jboolean keep_going = ctx->env->CallBooleanMethod(ctx->callback_obj, ctx->on_token_bool, jpiece);
        if (ctx->env->ExceptionCheck() || keep_going == JNI_FALSE) stop = 1;
    } else if (ctx->on_token_void) {
        ctx->env->CallVoidMethod(ctx->callback_obj, ctx->on_token_void, jpiece);
        if (ctx->env->ExceptionCheck()) stop = 1;
    }
    ctx->env->DeleteLocalRef(jpiece);
    return stop;
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeInit(JNIEnv* /*env*/, jobject /*thiz*/) {
    return static_cast<jint>(wg_mobile_init());
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeLoadModel(JNIEnv* env,
                                                         jobject /*thiz*/,
                                                         jstring model_path,
                                                         jint max_seq,
                                                         jint threads,
                                                         jboolean use_vulkan,
                                                         jint kv_q8) {
    const std::string path = jstring_to_utf8(env, model_path);
    return static_cast<jint>(wg_mobile_load_model(
        path.c_str(), static_cast<int>(max_seq), static_cast<int>(threads),
        use_vulkan == JNI_TRUE ? 1 : 0, static_cast<int>(kv_q8)));
}

JNIEXPORT jint JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeGenerate(JNIEnv* env,
                                                        jobject /*thiz*/,
                                                        jstring prompt,
                                                        jint max_tokens,
                                                        jfloat temp,
                                                        jobject callback) {
    const std::string prompt_utf8 = jstring_to_utf8(env, prompt);
    JniCallbackCtx ctx;
    wg_mobile_token_cb cb = nullptr;
    if (callback != nullptr) {
        jclass cls = env->GetObjectClass(callback);
        if (cls != nullptr) {
            ctx.env = env;
            ctx.callback_obj = callback;
            ctx.on_token_bool = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)Z");
            if (!ctx.on_token_bool) {
                env->ExceptionClear();
                ctx.on_token_void = env->GetMethodID(cls, "onToken", "(Ljava/lang/String;)V");
                if (!ctx.on_token_void) env->ExceptionClear();
            }
            env->DeleteLocalRef(cls);
            if (ctx.on_token_bool || ctx.on_token_void) {
                cb = &jni_token_trampoline;
            }
        }
    }
    return static_cast<jint>(wg_mobile_generate(
        prompt_utf8.c_str(), static_cast<int>(max_tokens), static_cast<float>(temp), cb, &ctx));
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeCancel(JNIEnv* /*env*/, jobject /*thiz*/) {
    wg_mobile_cancel();
}

JNIEXPORT void JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeUnload(JNIEnv* /*env*/, jobject /*thiz*/) {
    wg_mobile_unload();
}

JNIEXPORT jboolean JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeIsLoaded(JNIEnv* /*env*/, jobject /*thiz*/) {
    return wg_mobile_is_loaded() != 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeHwInfoJson(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_hw_info_json());
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeMetricsJson(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_metrics_json());
}

JNIEXPORT jstring JNICALL
Java_com_warpgrid_android_WarpGridNative_nativeLastError(JNIEnv* env, jobject /*thiz*/) {
    return utf8_to_jstring(env, wg_mobile_last_error());
}

}  // extern "C"
