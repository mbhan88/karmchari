#include <jni.h>
#include <android/log.h>
#include <string>
#include <vector>

#define LOG_TAG "karmchari_llama"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#ifdef KARMCHARI_USE_LLAMA
#include "llama.h"

namespace {
llama_model* g_model = nullptr;
llama_context* g_ctx = nullptr;
} // namespace
#else
namespace {
bool g_dummy_loaded = false;
} // namespace
#endif

extern "C"
JNIEXPORT jboolean JNICALL
Java_com_karmchari_llm_LocalLlama_nativeLoadModel(
        JNIEnv* env,
        jobject /* thiz */,
        jstring model_path,
        jint n_ctx,
        jint n_threads) {
    const char* path_chars = env->GetStringUTFChars(model_path, nullptr);
    std::string path(path_chars ? path_chars : "");
    if (path_chars) {
        env->ReleaseStringUTFChars(model_path, path_chars);
    }

#ifdef KARMCHARI_USE_LLAMA
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }

    llama_model_params model_params = llama_model_default_params();
    g_model = llama_model_load_from_file(path.c_str(), model_params);
    if (!g_model) {
        LOGE("Failed to load model from %s", path.c_str());
        return JNI_FALSE;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_ctx > 0 ? static_cast<uint32_t>(n_ctx) : 512;
    ctx_params.n_threads = n_threads > 0 ? n_threads : 4;
    ctx_params.n_threads_batch = ctx_params.n_threads;

    g_ctx = llama_init_from_model(g_model, ctx_params);
    if (!g_ctx) {
        LOGE("Failed to init llama context");
        llama_model_free(g_model);
        g_model = nullptr;
        return JNI_FALSE;
    }

    LOGI("Loaded llama model: %s", path.c_str());
    return JNI_TRUE;
#else
    LOGI("Dummy nativeLoadModel called with path=%s, n_ctx=%d, n_threads=%d", path.c_str(), n_ctx, n_threads);
    g_dummy_loaded = !path.empty();
    return g_dummy_loaded ? JNI_TRUE : JNI_FALSE;
#endif
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_karmchari_llm_LocalLlama_nativeGenerate(
        JNIEnv* env,
        jobject /* thiz */,
        jstring prompt,
        jint max_tokens) {
    (void)prompt;
    (void)max_tokens;
#ifdef KARMCHARI_USE_LLAMA
    const char* out = "{\"intent\":\"unknown\",\"data\":{},\"reply\":\"Llama generation wiring pending.\"}";
    return env->NewStringUTF(out);
#else
    const char* out = "{\"intent\":\"unknown\",\"data\":{},\"reply\":\"Bridge loaded (dummy mode).\"}";
    return env->NewStringUTF(out);
#endif
}

extern "C"
JNIEXPORT void JNICALL
Java_com_karmchari_llm_LocalLlama_nativeFree(
        JNIEnv* env,
        jobject /* thiz */) {
    (void)env;
#ifdef KARMCHARI_USE_LLAMA
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
#else
    g_dummy_loaded = false;
#endif
}
