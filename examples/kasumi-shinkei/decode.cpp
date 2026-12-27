// One-sequence SpikingBrain 2.0 Think decoder. POSIX mmap, no Python runtime.
#include "hybrid.h"
#ifdef SHINKEI_VULKAN
#include "vk-head.h"
#endif
#include <sys/resource.h>
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#ifdef SHINKEI_JNI
#include <jni.h>
#endif
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
using namespace shinkei;
using arena = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
constexpr int vocab = 151936;
constexpr int layers = 36;
constexpr int dense[] = {0, 1, 2, 3, 6, 12, 17, 21, 24, 35};

struct mapping {
    void * ptr;
    size_t size;
    explicit mapping(int input) {
        const int fd = dup(input);
        if (fd < 0) { throw std::runtime_error("Cannot open weights"); }
        struct stat st{};
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 131072) {
            close(fd);
            throw std::runtime_error("Missing or short GGUF");
        }
        size = size_t(st.st_size);
        ptr = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (ptr == MAP_FAILED) { throw std::runtime_error("mmap failed"); }
    }
    ~mapping() { munmap(ptr, size); }
    mapping(const mapping &) = delete;
    mapping & operator=(const mapping &) = delete;
};

struct weights {
    mapping file;
    arena tensors{nullptr, ggml_free};
    std::string prefix;
    int matched = 0;

    explicit weights(int fd) : file(fd) {
        ggml_context * raw = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
            gguf_init_from_buffer(file.ptr, file.size, {true, &raw}), gguf_free);
        tensors.reset(raw);
        if (!meta || !raw || gguf_get_n_tensors(meta.get()) != 815) {
            throw std::runtime_error("Expected a complete 815-tensor Think GGUF");
        }
        auto check = [&](const char * name, const char * expected) {
            auto id = gguf_find_key(meta.get(), name);
            if (id < 0 || gguf_get_kv_type(meta.get(), id) != GGUF_TYPE_STRING ||
                std::strcmp(gguf_get_val_str(meta.get(), id), expected)) {
                throw std::runtime_error("Unexpected GGUF profile");
            }
        };
        check("general.architecture", "shinkei");
        check("shinkei.profile", "rsft-36-v1");
        const size_t base = gguf_get_data_offset(meta.get());
        for (int i = 0; i < gguf_get_n_tensors(meta.get()); ++i) {
            auto * t = ggml_get_tensor(raw, gguf_get_tensor_name(meta.get(), i));
            const size_t off = gguf_get_tensor_offset(meta.get(), i);
            if (!t || base > file.size || off > file.size - base || ggml_nbytes(t) > file.size - base - off) {
                throw std::runtime_error("Truncated tensor data");
            }
            t->data = static_cast<char *>(file.ptr) + base + off;
        }
    }

    ggml_tensor * get(const std::string & name, int n, int m = 1) {
        auto * t = ggml_get_tensor(tensors.get(), name.c_str());
        if (!t || t->ne[0] != n || t->ne[1] != m || t->ne[2] != 1 || t->ne[3] != 1 ||
            !(t->type == GGML_TYPE_F32 || (m > 1 && (t->type == GGML_TYPE_Q4_K ||
              t->type == GGML_TYPE_Q6_K || t->type == GGML_TYPE_Q8_0)))) {
            throw std::runtime_error("Missing or incompatible tensor " + name);
        }
        ++matched;
        return t;
    }

    static ggml_tensor * lookup(void * arg, const char * key, int n, int m) {
        auto & w = *static_cast<weights *>(arg);
        return w.get(w.prefix + key, n, m);
    }
};

// Single owner, serialized by the Java worker. Mapping, graph, thread pool
// and recurrent storage survive turns. No pointers into Java memory are kept.
struct engine {
    int capacity;
    weights model;
    arena persistent{ggml_init({2u<<20, nullptr, true}), ggml_free};
    arena scratch{ggml_init({24u<<20, nullptr, true}), ggml_free};
    ggml_cgraph * graph;
    ggml_tensor * id;
    ggml_tensor * logits;
    std::vector<window_cache> caches;
    std::vector<ggml_tensor *> states;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc{nullptr, ggml_gallocr_free};
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool{nullptr, ggml_threadpool_free};
    ggml_cplan plan{}, head_plan{};
    ggml_cgraph * head;
    ggml_tensor * features;
    int maximum, requested, active=0;
    int projections=0, gpu_steps=0;
    std::string backend="CPU";
#ifdef SHINKEI_VULKAN
    std::unique_ptr<shinkei::vk_head> gpu;
#endif
    std::vector<uint8_t> work;
    std::vector<int> processed;

    engine(int fd, int threads, int context, bool vulkan=false) : capacity(context), model(fd), maximum(threads), requested(threads) {
        if (context < 1 || context > 4096 || threads < 1 || threads > 32) {
            throw std::runtime_error("Invalid context or thread count");
        }
        ggml_cpu_init();
        auto * p = persistent.get();
        auto * ctx = scratch.get();
        if (!ctx || !p) { throw std::runtime_error("Context allocation failed"); }
        graph = ggml_new_graph_custom(ctx, 16384, false);
        id = ggml_new_tensor_1d(p, GGML_TYPE_I32, 1);
        auto * x = ggml_get_rows(ctx, model.get("model.embeddings.weight", width, vocab), id);
        for (int i = 0; i < layers; ++i) {
            model.prefix = "model.layers." + std::to_string(i) + ".";
            const bool full = std::binary_search(std::begin(dense), std::end(dense), i);
            caches.push_back(new_cache(p, full ? capacity : window));
            if (full) {
                x = build_dense(ctx, x, caches.back(), weights::lookup, &model);
            } else {
                auto * state = ggml_new_tensor_4d(p, GGML_TYPE_F32, dim, dim, heads, 5);
                states.push_back(state);
                auto block = build_hybrid(ctx, x, state, caches.back(), weights::lookup, &model);
                // Place writeback next to the layer so the allocator can reuse
                // packed recurrent results instead of holding 26 of them live.
                ggml_build_forward_expand(graph, block.updated);
                x = block.output;
            }
            ggml_build_forward_expand(graph, x);
        }
        auto * final = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), model.get("model.norm.weight", width));
        logits = ggml_mul_mat(ctx, model.get("lm_head.weight", width, vocab), final);
        ggml_set_output(logits);
        ggml_build_forward_expand(graph, logits);
        if (model.matched != 815) { throw std::runtime_error("Unexpected weight count"); }

        auto * buft = ggml_backend_cpu_buffer_type();
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(p, buft));
        alloc.reset(ggml_gallocr_new(buft));
        if (!buffer || !alloc || !ggml_gallocr_alloc_graph(alloc.get(), graph)) {
            throw std::runtime_error("CPU buffer allocation failed");
        }
        // Preserve the original allocation and all dependencies. The very
        // last op projects 2560 hidden values onto the vocabulary. Nothing
        // consumes that projection while reading intermediate input tokens.
        const int n=ggml_graph_n_nodes(graph);
        if (n<2 || ggml_graph_node(graph,-1)!=logits || logits->op!=GGML_OP_MUL_MAT) {
            throw std::runtime_error("Invalid output projection");
        }
        features=final;
        head=ggml_new_graph_custom(ctx,8,false);
        ggml_graph_add_node(head,logits);
        auto * body=ggml_new_graph_custom(ctx,n,false);
        for (int i=0;i<n-1;i++) { ggml_graph_add_node(body,ggml_graph_node(graph,i)); }
        graph=body;
        auto params = ggml_threadpool_params_default(threads);
        pool.reset(ggml_threadpool_new(&params));
        if (!pool) { throw std::runtime_error("Thread pool allocation failed"); }
        prepare();
        if (vulkan) {
            backend="CPU · Vulkan non disponibile";
#ifdef SHINKEI_VULKAN
            try {
                auto * weights=logits->src[0];
                if (weights->type==GGML_TYPE_Q6_K) {
                    gpu=std::make_unique<shinkei::vk_head>(weights->data,ggml_nbytes(weights));
                    backend="Vulkan · verifica";
                }
            } catch (const std::exception & e) {
                backend=std::string("CPU · ")+e.what();
            }
#endif
        }
        processed.reserve(capacity);
        std::fprintf(stderr, "layers=36 tensors=%d weights=%zu cache=%zu graph=%zu bytes\n",
                     model.matched, model.file.size, ggml_backend_buffer_get_size(buffer.get()),
                     ggml_gallocr_get_buffer_size(alloc.get(), 0));
    }

    void prepare() {
        if (requested==active) { return; }
        if (requested<1 || requested>maximum) { throw std::runtime_error("Invalid CPU thread count"); }
        plan=ggml_graph_plan(graph,requested,pool.get());
        head_plan=ggml_graph_plan(head,requested,pool.get());
        work.resize(std::max(plan.work_size,head_plan.work_size));
        plan.work_data=head_plan.work_data=work.data();
        active=requested;
    }

    void project_cpu() {
        if (ggml_graph_compute(head,&head_plan)!=GGML_STATUS_SUCCESS) {
            throw std::runtime_error("CPU projection failed");
        }
    }

    const float * project() {
        ++projections;
        auto * cpu=static_cast<float *>(logits->data);
#ifdef SHINKEI_VULKAN
        if (gpu) {
            // Validate every logit and the greedy token once per request.
            // A failed GPU operation never repeats a recurrent state update.
            bool validate=gpu_steps==0;
            if (validate) { project_cpu(); }
            try {
                auto * result=gpu->compute(static_cast<const float *>(features->data));
                bool valid=true;
                for (int j=0;j<vocab;j++) {
                    if (!std::isfinite(result[j]) || (validate && std::abs(cpu[j]-result[j])>0.002f)) {
                        valid=false;
                        break;
                    }
                }
                if (!valid || (validate && std::max_element(cpu,cpu+vocab)-cpu!=
                                           std::max_element(result,result+vocab)-result)) {
                    throw std::runtime_error("Vulkan esclusa dopo verifica numerica");
                }
                ++gpu_steps;
                backend="Vulkan · uscita";
                return result;
            } catch (const std::exception & e) {
                gpu.reset();
                backend=std::string("CPU · ")+e.what();
                if (validate) { return cpu; }
            }
        }
#endif
        project_cpu();
        return cpu;
    }

    int run(const std::vector<int> & prompt, int limit, bool reuse,
            const std::function<bool(int,int)> & progress) {
        if (prompt.empty() || limit < 1 || limit > capacity ||
            prompt.size() + limit - 1 > size_t(capacity)) {
            throw std::runtime_error("Invalid prompt or generation limit");
        }
        for (int token : prompt) {
            if (token < 0 || token >= vocab) { throw std::runtime_error("Invalid token ID"); }
        }
        // Recurrent state cannot be rewound to a shorter prefix. Reset every
        // bank and KV slot if even one previously processed token differs.
        if (!reuse || processed.empty() || processed.size() >= prompt.size() ||
            !std::equal(processed.begin(), processed.end(), prompt.begin())) {
            processed.clear();
            for (const auto & c : caches) { reset_cache(c); }
            for (auto * state : states) { ggml_set_zero(state); }
        }
        projections=gpu_steps=0;
        const int skip = int(processed.size());
        const auto start = std::chrono::steady_clock::now();
        int next = prompt[skip], steps = 0, emitted = 0;
        for (int pos = skip; pos < capacity && emitted < limit; ++pos) {
            prepare();
            ggml_set_i32_1d(id, 0, next);
            for (const auto & c : caches) { prepare_token(c, pos); }
            if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("GGML graph failed");
            }
            ++steps;
            processed.push_back(next);
            if (pos+1 < int(prompt.size())) {
                if (!progress(-1, pos+1)) { break; }
                next = prompt[pos+1];
                continue;
            }
            const float * scores = project();
            next = 0;
            for (int j = 0; j < vocab; ++j) {
                if (!std::isfinite(scores[j])) { throw std::runtime_error("Non-finite logit"); }
                if (scores[j] > scores[next]) { next = j; }
            }
            if (next == 151645 || next == 151643) { break; }
            ++emitted;
            if (!progress(next, pos+1)) { break; }
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::fprintf(stderr, "steps=%d emitted=%d seconds=%.3f steps/s=%.2f\n", steps, emitted, seconds, steps/seconds);
        return skip;
    }
};
} // namespace

#ifndef SHINKEI_JNI
int bounded(const char * str, int low, int high) {
    size_t used = 0;
    int n = std::stoi(str, &used);
    if (str[used] || n < low || n > high) { throw std::runtime_error("Argument out of range"); }
    return n;
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "Usage: shinkei-decode MODEL.gguf NEW_TOKENS THREADS CONTEXT < ids.txt\n");
        return 2;
    }
    try {
        std::vector<int> prompt;
        std::string token;
        while (std::cin >> token) {
            if (prompt.size() >= 4096) { throw std::runtime_error("Prompt too long"); }
            prompt.push_back(bounded(token.c_str(), 0, vocab-1));
        }
        auto close_file = [](FILE * handle) { std::fclose(handle); };
        std::unique_ptr<FILE, decltype(close_file)> f(std::fopen(argv[1], "rb"), close_file);
        if (!f) { throw std::runtime_error("Cannot open model"); }
        engine decoder(fileno(f.get()), bounded(argv[3], 1, 32), bounded(argv[4], 1, 4096));
        decoder.run(prompt, bounded(argv[2], 1, 4096), false, [](int id, int) {
                if (id >= 0) { std::cout << id << std::endl; }
                return true;
            });
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Shinkei: %s\n", e.what());
        return 1;
    }
}

#else
static void fail(JNIEnv * env, const char * message) {
    if (!env->ExceptionCheck()) { env->ThrowNew(env->FindClass("java/lang/IllegalStateException"), message); }
}

extern "C" JNIEXPORT jlong JNICALL Java_it_kasumi_shinkei_Engine_create(
        JNIEnv * env, jclass, jint fd, jint threads, jboolean vulkan) {
    try {
        return reinterpret_cast<jlong>(new engine(fd, threads, 1536, vulkan));
    } catch (const std::exception & e) {
        fail(env, e.what());
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_destroy(JNIEnv *, jclass, jlong ptr) {
    delete reinterpret_cast<engine *>(ptr);
}

// Only request a plan change. Apply it at the next token boundary, on
// the worker that owns the graph, without dropping the prefix or mmap.
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_tune(
        JNIEnv * env, jclass, jlong ptr, jint threads) {
    auto * decoder=reinterpret_cast<engine *>(ptr);
    if (!decoder || threads<1 || threads>decoder->maximum) {
        fail(env,"Invalid thread limit");
        return;
    }
    decoder->requested=threads;
}

extern "C" JNIEXPORT jstring JNICALL Java_it_kasumi_shinkei_Engine_backend(
        JNIEnv * env, jclass, jlong ptr) {
    auto * d=reinterpret_cast<engine *>(ptr);
    return env->NewStringUTF(d ? d->backend.c_str() : "CPU");
}

extern "C" JNIEXPORT jlongArray JNICALL Java_it_kasumi_shinkei_Engine_counters(
        JNIEnv * env, jclass, jlong ptr) {
    auto * d=reinterpret_cast<engine *>(ptr);
    struct rusage usage{};
    jlong values[6]={-1,-1,-1,d ? d->projections : 0,d ? d->gpu_steps : 0,-1};
    // RSS for the model mapping only, in KiB. No access to other processes.
    // Avoid interpreting mincore residency on files owned by a document provider.
    if (d) {
        if (FILE * f=std::fopen("/proc/self/smaps","r")) {
            char line[512];
            const auto address=reinterpret_cast<uintptr_t>(d->model.file.ptr);
            bool inside=false;
            while (std::fgets(line,sizeof(line),f)) {
                unsigned long long begin,end,kb;
                if (std::sscanf(line,"%llx-%llx",&begin,&end)==2) {
                    inside=begin==address && end-begin>=d->model.file.size;
                } else if (inside && std::sscanf(line,"Rss: %llu",&kb)==1) {
                    values[5]=static_cast<jlong>(kb);
                    break;
                }
            }
            std::fclose(f);
        }
    }
    if (getrusage(RUSAGE_SELF,&usage)==0) {
        values[0]=usage.ru_majflt;
        values[1]=usage.ru_minflt;
    }
    // Process-wide. This counter may be restricted or unavailable on Android.
    if (FILE * f=std::fopen("/proc/self/io","r")) {
        char line[128];
        long long amount;
        while (std::fgets(line,sizeof(line),f)) {
            if (std::sscanf(line,"read_bytes: %lld",&amount)==1) { values[2]=amount; break; }
        }
        std::fclose(f);
    }
    jlongArray result=env->NewLongArray(6);
    if (result) { env->SetLongArrayRegion(result,0,6,values); }
    return result;
}

extern "C" JNIEXPORT jint JNICALL Java_it_kasumi_shinkei_Engine_decode(
        JNIEnv * env, jclass, jlong ptr, jintArray ids, jint limit, jboolean reuse, jobject listener) {
    auto * decoder = reinterpret_cast<engine *>(ptr);
    try {
        if (!decoder || !ids || !listener) { throw std::runtime_error("Missing engine or data"); }
        const auto count = env->GetArrayLength(ids);
        std::vector<jint> tokens(count);
        env->GetIntArrayRegion(ids, 0, count, tokens.data());
        if (env->ExceptionCheck()) { return 0; }
        jmethodID callback = env->GetMethodID(env->GetObjectClass(listener), "onStep", "(II)Z");
        if (env->ExceptionCheck()) { return 0; }
        bool aborted = false;
        int skip = decoder->run(tokens, limit, reuse, [&](int id, int step) {
            const auto more = env->CallBooleanMethod(listener, callback, id, step);
            aborted = env->ExceptionCheck() || more != JNI_TRUE;
            return !aborted;
        });
        if (aborted) { decoder->processed.clear(); }
        return skip;
    } catch (const std::exception & e) {
        if (decoder) { decoder->processed.clear(); }
        fail(env, e.what());
        return 0;
    }
}
#endif
