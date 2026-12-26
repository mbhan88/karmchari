#include <jni.h>
#include <android/log.h>
#include <string>
#include <vector>

#define LOG_TAG "karmchari_llama"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

#ifdef USE_LLAMA_CPP
#include "llama.h"
#endif

namespace {
#ifdef USE_LLAMA_CPP
    llama_model* g_model = nullptr;
    llama_context* g_ctx = nullptr;
    bool g_backend_inited = false;
#endif

    void release_llama_locked() {
#ifdef USE_LLAMA_CPP
        if (g_ctx) {
            llama_free(g_ctx);
            g_ctx = nullptr;
        }
        if (g_model) {
            llama_model_free(g_model);
            g_model = nullptr;
        }
#endif
    }

    jboolean local_load_model(JNIEnv* env, jobject /* thiz */, jstring modelPath, jint nCtx, jint nThreads) {
        if (!modelPath) {
            return JNI_FALSE;
        }
        const char* path = env->GetStringUTFChars(modelPath, nullptr);
        if (!path) {
            return JNI_FALSE;
        }

        LOGI("Loading model from: %s (ctx=%d, threads=%d)", path, nCtx, nThreads);

#ifdef USE_LLAMA_CPP
        if (!g_backend_inited) {
            llama_backend_init();
            g_backend_inited = true;
        }

        release_llama_locked();

        llama_model_params model_params = llama_model_default_params();
        g_model = llama_model_load_from_file(path, model_params);
        if (!g_model) {
            LOGE("Failed to load llama model: %s", path);
            env->ReleaseStringUTFChars(modelPath, path);
            return JNI_FALSE;
        }

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx = nCtx > 0 ? static_cast<uint32_t>(nCtx) : 2048;
        ctx_params.n_threads = nThreads > 0 ? nThreads : 4;
        ctx_params.n_threads_batch = ctx_params.n_threads;

        g_ctx = llama_init_from_model(g_model, ctx_params);
        if (!g_ctx) {
            LOGE("Failed to create llama_context");
            llama_model_free(g_model);
            g_model = nullptr;
            env->ReleaseStringUTFChars(modelPath, path);
            return JNI_FALSE;
        }
#endif

        env->ReleaseStringUTFChars(modelPath, path);
        return JNI_TRUE;
    }

    jstring local_generate(JNIEnv* env, jobject /* thiz */, jstring prompt, jint maxTokens) {
        const char* prompt_c = prompt ? env->GetStringUTFChars(prompt, nullptr) : nullptr;
        std::string prompt_str = prompt_c ? prompt_c : "";
        if (prompt_c) {
            env->ReleaseStringUTFChars(prompt, prompt_c);
        }

#ifdef USE_LLAMA_CPP
        if (!g_model || !g_ctx) {
            return env->NewStringUTF("ERROR: Model not initialized");
        }

        const llama_vocab* vocab = llama_model_get_vocab(g_model);
        const int n_prompt_tokens = -llama_tokenize(
            vocab, prompt_str.c_str(), static_cast<int32_t>(prompt_str.size()),
            nullptr, 0, true, true
        );
        if (n_prompt_tokens <= 0) {
            return env->NewStringUTF("ERROR: Tokenization failed");
        }

        std::vector<llama_token> tokens(n_prompt_tokens);
        if (llama_tokenize(
            vocab, prompt_str.c_str(), static_cast<int32_t>(prompt_str.size()),
            tokens.data(), static_cast<int32_t>(tokens.size()), true, true
        ) < 0) {
            return env->NewStringUTF("ERROR: Token copy failed");
        }

        llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
        if (llama_decode(g_ctx, batch) != 0) {
            return env->NewStringUTF("ERROR: Prompt decode failed");
        }

        std::string output;
        int limit = maxTokens > 0 ? maxTokens : 128;

        for (int i = 0; i < limit; ++i) {
            const float* logits = llama_get_logits_ith(g_ctx, -1);
            const int n_vocab = llama_vocab_n_tokens(vocab);
            if (!logits || n_vocab <= 0) break;

            int best_id = 0;
            float best_val = logits[0];
            for (int t = 1; t < n_vocab; ++t) {
                if (logits[t] > best_val) {
                    best_val = logits[t];
                    best_id = t;
                }
            }

            if (llama_vocab_is_eog(vocab, best_id)) {
                break;
            }

            char buf[256];
            int n = llama_token_to_piece(vocab, best_id, buf, sizeof(buf), 0, true);
            if (n > 0) {
                output.append(buf, n);
            }

            llama_token next_tok = best_id;
            llama_batch next_batch = llama_batch_get_one(&next_tok, 1);
            if (llama_decode(g_ctx, next_batch) != 0) {
                break;
            }
        }

        return env->NewStringUTF(output.c_str());
#else
        std::string stub = "Karmchari stub response for: " + prompt_str +
                           " (maxTokens=" + std::to_string(maxTokens) + ")";
        return env->NewStringUTF(stub.c_str());
#endif
    }

    void local_release(JNIEnv* /* env */, jobject /* thiz */) {
        release_llama_locked();
#ifdef USE_LLAMA_CPP
        if (g_backend_inited) {
            llama_backend_free();
            g_backend_inited = false;
        }
#endif
    }

    jboolean local_is_loaded(JNIEnv* /* env */, jobject /* thiz */) {
#ifdef USE_LLAMA_CPP
        return (g_model != nullptr && g_ctx != nullptr) ? JNI_TRUE : JNI_FALSE;
#else
        return JNI_FALSE;
#endif
    }

    const JNINativeMethod kLocalLlamaMethods[] = {
        {"nativeLoadModel", "(Ljava/lang/String;II)Z", reinterpret_cast<void*>(&local_load_model)},
        {"nativeGenerate",  "(Ljava/lang/String;I)Ljava/lang/String;", reinterpret_cast<void*>(&local_generate)},
        {"nativeRelease",   "()V", reinterpret_cast<void*>(&local_release)},
        {"nativeIsLoaded",  "()Z", reinterpret_cast<void*>(&local_is_loaded)},
    };
} // namespace

extern "C" JNIEXPORT jint JNICALL
JNI_OnLoad(JavaVM* vm, void* /* reserved */) {
    JNIEnv* env = nullptr;
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK || !env) {
        LOGE("JNI_OnLoad: GetEnv failed");
        return JNI_ERR;
    }

    constexpr const char* kClassName = "com/karmchari/llm/LocalLlama";
    jclass clazz = env->FindClass(kClassName);
    if (!clazz) {
        LOGE("JNI_OnLoad: FindClass failed for %s", kClassName);
        return JNI_ERR;
    }

    jint rc = env->RegisterNatives(
        clazz,
        kLocalLlamaMethods,
        static_cast<jint>(sizeof(kLocalLlamaMethods) / sizeof(kLocalLlamaMethods[0]))
    );
    env->DeleteLocalRef(clazz);

    if (rc != JNI_OK) {
        LOGE("JNI_OnLoad: RegisterNatives failed (rc=%d)", rc);
        return JNI_ERR;
    }

    LOGI("JNI_OnLoad: registered %s natives", kClassName);
    return JNI_VERSION_1_6;
}
