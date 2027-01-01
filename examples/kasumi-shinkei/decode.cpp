// One-sequence SpikingBrain 2.0 Think decoder. POSIX mmap, no Python runtime.
#include "hybrid.h"
#include "placement.h"
#include <atomic>
#ifdef SHINKEI_VULKAN
#include "vk-head.h"
#endif
#include <sys/resource.h>
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <functional>
#ifdef SHINKEI_JNI
#include <jni.h>
#include "window-probe.h"
#include "mixed-lab.h"
#include "output-lora.h"
#include "stripe-decode.h"
#include "paired-ffn.h"
#include "pulse-decode.h"
#include "q4-cache.h"
#include "gate-events.h"
#include "gate-sample.h"
#include "enn-lab.h"
#ifdef __ANDROID__
#include <dlfcn.h>
struct ANeuralNetworksDevice;
#endif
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
constexpr int batch = 4, wide_batch = 8;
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
#if defined(MADV_WILLNEED)
            // Bound read-ahead to the first Q projection. No pinning or full scan.
            if (std::strcmp(gguf_get_tensor_name(meta.get(),i),"model.layers.0.attn.q_proj.weight")==0) {
                long page=sysconf(_SC_PAGESIZE);
                if (page>0) {
                    const size_t start=(base+off)/page*page;
                    madvise(static_cast<char *>(file.ptr)+start,
                            std::min<size_t>(base+off+ggml_nbytes(t)-start,16u<<20),MADV_WILLNEED);
                }
            }
#endif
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

#ifdef SHINKEI_JNI
// Sample at the boundaries of each native decode phase. Process counters
// include the GGML pool. Keep only the most recent token, without text.
struct phase_sample {
    std::chrono::steady_clock::time_point at;
    int64_t faults=-1,cpu=-1;
    phase_sample() : at(std::chrono::steady_clock::now()) {
        struct rusage u{};
        if (!getrusage(RUSAGE_SELF,&u)) {
            faults=u.ru_majflt;
            cpu=1000000LL*(u.ru_utime.tv_sec+u.ru_stime.tv_sec)+
                u.ru_utime.tv_usec+u.ru_stime.tv_usec;
        }
    }
    static int64_t delta(int64_t a,int64_t b) { return a<0 || b<a ? -1 : b-a; }
};
#endif

// Single owner, serialized by the Java worker. Mapping, graph, thread pool
// and recurrent storage survive turns. No pointers into Java memory are kept.
struct engine {
    int capacity;
    // Independent of processed, which is invalidated on cancellation or rebind.
    // Mark writes before executing the graph to cover a partially failed batch.
    int dirty_rows=-1;
    weights model;
    arena persistent{ggml_init({2u<<20, nullptr, true}), ggml_free};
    arena scratch{ggml_init({24u<<20, nullptr, true}), ggml_free};
    ggml_cgraph * graph;
    ggml_cgraph * prefill;
    ggml_tensor * ids;
    // Positions are identical across layers of a given attention type.
    std::array<window_cache,wide_batch> global{}, ring{};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> multi{nullptr, ggml_gallocr_free};
    ggml_cplan pre_plan{};
    struct prompt_block {
        ggml_cgraph * graph=nullptr;
        ggml_tensor * ids=nullptr;
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc{nullptr, ggml_gallocr_free};
        ggml_cplan plan{};
    } wide, tail;
    int batched=0, wide_blocks=0, tail_blocks=0;
    bool prefer_fast=false;
    std::string group;
    std::atomic<bool> interrupted{false};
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
    int64_t projected_ns=0;
#ifdef SHINKEI_JNI
    static_assert(width==lab::cols);
    static_assert(width==output_lora::inputs && vocab==output_lora::outputs);
    std::unique_ptr<output_lora> adapter;
    std::unique_ptr<lab::layer_probe> probe;
    std::unique_ptr<lab::stripe_decode> stripes;
    std::unique_ptr<lab::paired_inputs> pairs;
    std::unique_ptr<lab::pulse_decode> pulses;
    std::unique_ptr<lab::q4_cache> q4;
    std::unique_ptr<lab::gate_events> events;
    void check_q4() const {
        if (pulses || mixed || stripes || probe || adapter || q4 || events || backend!="CPU" ||
            !processed.empty() || !wide.graph || !tail.graph || interrupted.load())
            throw std::runtime_error("Q4 richiede un motore CPU nuovo");
    }
    void attach_q4(const char * path,bool sparse) {
        check_q4();
        // Allocate the optional schedule before rebinding shared matrix nodes.
        std::unique_ptr<lab::gate_events> candidate;
        if (sparse) candidate=std::make_unique<lab::gate_events>(scratch.get(),graph,model.tensors.get());
        q4=std::make_unique<lab::q4_cache>(path,scratch.get(),model.tensors.get(),head,
            std::array<ggml_cgraph *,4>{graph,prefill,tail.graph,wide.graph});
        events=std::move(candidate);
        backend=sparse ? "CPU · Q4 a soglia" : "CPU · Q4 denso";
        active=0;
    }
    // The sample touches only one 8-column prompt block. It never generates
    // a token, scores the output head, or leaves a reusable prefix.
    lab::gate_sample::report sample_gates(const std::array<int,wide_batch> & tokens,
                                         const std::function<bool(int)> & next) {
        static_assert(wide_batch==lab::gate_sample::batch_size);
        if (!events || !q4 || !wide.graph || maximum!=5 || requested!=5 || capacity!=128 ||
            !processed.empty() || interrupted.load() || dirty_rows!=-1)
            throw std::runtime_error("Campione F/G non disponibile");
        for (int id:tokens) if (id<0 || id>=vocab) throw std::runtime_error("Token del campione non valido");
        placement eligible(prefer_fast ? maximum : 0);
        configure_pool(eligible.group);
        prepare();
        lab::gate_sample sample(wide.graph,*events);
        for (const auto & c:caches) reset_cache(c,-1);
        for (auto * state:states) ggml_set_zero(state);
        for (int i=0;i<wide_batch;i++) {
            ggml_set_i32_1d(wide.ids,i,tokens[i]);
            prepare_token(global[i],i);
            prepare_token(ring[i],i);
        }
        auto p=ggml_graph_plan(sample.capture,requested,pool.get());
        std::vector<uint8_t> temp(p.work_size);
        p.work_data=temp.data();
        p.use_ref=wide.plan.use_ref;
        p.abort_callback=plan.abort_callback;
        p.abort_callback_data=plan.abort_callback_data;
        dirty_rows=wide_batch;
        if (ggml_graph_compute(sample.capture,&p)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("Lettura del campione interrotta");
        return sample.run(pool.get(),plan,next);
    }
    void enable_pulses(bool sparse) {
        if (pulses || mixed || stripes || probe || adapter || backend!="CPU" ||
            !processed.empty() || !wide.graph)
            throw std::runtime_error("Impulsi disponibili solo su CPU con stato FP32");
        pulses=std::make_unique<lab::pulse_decode>(scratch.get(),graph,model.tensors.get(),interrupted,sparse);
        active=0;
    }
    bool collect=false;
    int captured=0;
    lab::samples_t snapshots{};
    std::array<int64_t,5> phases{};
    std::unique_ptr<lab::mixed_weights> mixed;
    bool cached() const { return mixed && mixed->cache; }
    void select_mixed(bool use) {
        if (use && !mixed) throw std::runtime_error("INT8 non preparato");
        if (mixed && mixed->enabled!=use) {
            mixed->select(use);
            processed.clear();
            active=0; // Recompute work sizes after changing weight types.
        }
    }
#endif
    std::string backend="CPU";
#ifdef SHINKEI_VULKAN
    std::unique_ptr<shinkei::vk_head> gpu;
#endif
    std::vector<uint8_t> work;
    std::vector<int> processed;

    engine(int fd, int threads, int context, bool vulkan=false, bool inspect=false, bool compact=false,
           window_path attention=window_path::original, bool wide_prompt=false)
           : capacity(context), model(fd), maximum(threads), requested(threads) {
        if (wide_prompt && (compact || inspect || vulkan || attention!=window_path::adaptive))
            throw std::runtime_error("Wide prefill requires adaptive CPU chat");
        if (context < 1 || context > 4096 || threads < 1 || threads > 32) {
            throw std::runtime_error("Invalid context or thread count");
        }
#ifdef SHINKEI_JNI
        if (inspect && vulkan) throw std::runtime_error("La misura FFN richiede la CPU");
        if (inspect) probe=std::make_unique<lab::layer_probe>(layers);
#else
        (void)inspect;
#endif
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
            caches.push_back(new_cache(p, full ? capacity : window, attention));
            // Each layer has its own KV storage but uses the same position.
            auto & shared=full ? global[0] : ring[0];
            if (!shared.mask) shared=caches.back();
            caches.back().pos=shared.pos;
            caches.back().slot=shared.slot;
            caches.back().mask=shared.mask;
            caches.back().dispatch=shared.dispatch;
            if (full) {
                x = build_dense(ctx, x, caches.back(), weights::lookup, &model);
            } else {
                auto * state = ggml_new_tensor_4d(p, compact ? GGML_TYPE_F16 : GGML_TYPE_F32, dim, dim, heads, 5);
                states.push_back(state);
                auto block = build_hybrid(ctx, x, state, caches.back(), weights::lookup, &model);
                // Place writeback next to the layer so the allocator can reuse
                // packed recurrent results instead of holding 26 of them live.
                ggml_build_forward_expand(graph, block.updated);
                x = block.output;
            }
#ifdef SHINKEI_JNI
            if (probe) probe->attach(i,x);
#endif
            ggml_build_forward_expand(graph, x);
        }
        auto * final = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), model.get("model.norm.weight", width));
        logits = ggml_mul_mat(ctx, model.get("lm_head.weight", width, vocab), final);
        ggml_set_output(logits);
        ggml_build_forward_expand(graph, logits);
        if (model.matched != 815) { throw std::runtime_error("Unexpected weight count"); }

        // Each prompt graph shares the weights, state and KV storage. Only
        // projections and pointwise ops are batched. The final prompt token
        // still uses the normal decode graph and produces the first logits.
        auto inputs=[&](int size) -> window_cache {
            return {nullptr,nullptr,ggml_new_tensor_1d(p,GGML_TYPE_I32,1),
                    ggml_new_tensor_1d(p,GGML_TYPE_I32,1),ggml_new_tensor_1d(p,GGML_TYPE_F32,size),
                    attention,new_dispatch(attention)};
        };
        for (int j=1;j<(wide_prompt ? wide_batch : batch);j++) {
            global[j]=inputs(capacity);
            ring[j]=inputs(window);
        }
        auto prompt_graph=[&](int size,ggml_tensor * & tokens) {
            auto * target=ggml_new_graph_custom(ctx,size==2 ? 8192 : 32768,false);
            tokens=ggml_new_tensor_1d(p,GGML_TYPE_I32,size);
            model.matched=0;
            auto * block=ggml_get_rows(ctx,model.get("model.embeddings.weight",width,vocab),tokens);
            size_t bank=0;
            for (int i=0;i<layers;i++) {
                model.prefix="model.layers."+std::to_string(i)+".";
                bool full=std::binary_search(std::begin(dense),std::end(dense),i);
                auto view=full ? global : ring;
                for (auto & slot:view) {
                    slot.keys=caches[i].keys;
                    slot.values=caches[i].values;
                    slot.path=caches[i].path;
                }
                if (full) {
                    block=dense_batch(ctx,target,block,view.data(),weights::lookup,&model);
                } else {
                    block=hybrid_batch(ctx,target,block,states.at(bank++),view.data(),weights::lookup,&model).output;
                }
                ggml_build_forward_expand(target,block);
            }
            if (model.matched!=813 || bank!=states.size()) throw std::runtime_error("Invalid prefill graph");
            model.matched+=2; // The norm and head belong to the single-token path.
            return target;
        };
        prefill=prompt_graph(batch,ids);
        if (wide_prompt) {
            wide.graph=prompt_graph(wide_batch,wide.ids);
            tail.graph=prompt_graph(2,tail.ids);
        }
        auto * buft = ggml_backend_cpu_buffer_type();
        multi.reset(ggml_gallocr_new(buft));
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(p, buft));
        alloc.reset(ggml_gallocr_new(buft));
        if (!buffer || !alloc || !multi || !ggml_gallocr_alloc_graph(alloc.get(), graph) ||
            !ggml_gallocr_alloc_graph(multi.get(),prefill)) {
            throw std::runtime_error("CPU buffer allocation failed");
        }
        size_t extra_bytes=0;
        for (auto * extra:{&wide,&tail}) if (extra->graph) {
            extra->alloc.reset(ggml_gallocr_new(buft));
            if (!extra->alloc || !ggml_gallocr_alloc_graph(extra->alloc.get(),extra->graph))
                throw std::runtime_error("Prompt block allocation failed");
            extra_bytes+=ggml_gallocr_get_buffer_size(extra->alloc.get(),0);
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
                     ggml_gallocr_get_buffer_size(alloc.get(), 0)+ggml_gallocr_get_buffer_size(multi.get(),0)+extra_bytes);
    }

    void configure_pool(const std::string & selected) {
        if (pool && group==selected) return;
        // New workers inherit the calling worker's eligible set. A changed
        // mask recreates just the pool, leaving both graphs and caches intact.
        pool.reset();
        auto params=ggml_threadpool_params_default(maximum);
        params.poll=1; // Reduce busy waiting between requests and during GPU work.
        pool.reset(ggml_threadpool_new(&params));
        if (!pool) throw std::runtime_error("Thread pool allocation failed");
        group=selected;
        active=0;
    }

    void prepare() {
        if (requested==active) { return; }
        if (requested<1 || requested>maximum) { throw std::runtime_error("Invalid CPU thread count"); }
        plan=ggml_graph_plan(graph,requested,pool.get());
        head_plan=ggml_graph_plan(head,requested,pool.get());
        pre_plan=ggml_graph_plan(prefill,requested,pool.get());
        for (auto * extra:{&wide,&tail}) if (extra->graph)
            extra->plan=ggml_graph_plan(extra->graph,requested,pool.get());
        // The x86 tiled kernel starts at eight columns and changes rounding.
        // Match the vec_dot path used for four columns and on arm64.
#if defined(__x86_64__) || defined(__i386__)
        wide.plan.use_ref=true;
#endif
        work.resize(std::max({plan.work_size,head_plan.work_size,pre_plan.work_size,
                             wide.plan.work_size,tail.plan.work_size}));
        for (auto * job:{&plan,&pre_plan,&head_plan,&wide.plan,&tail.plan}) {
            job->work_data=work.data();
            job->abort_callback=[](void * ptr) {
                return static_cast<engine *>(ptr)->interrupted.load(std::memory_order_relaxed);
            };
            job->abort_callback_data=this;
        }
#ifdef SHINKEI_JNI
        if (pulses) pulses->replan(requested,pool.get(),plan);
        if (events) events->replan(requested,pool.get(),plan);
        if (mixed && mixed->enabled) mixed->prepare(requested,pool.get());
#endif
        active=requested;
    }

    void project_cpu() {
        if (ggml_graph_compute(head,&head_plan)!=GGML_STATUS_SUCCESS) {
            throw std::runtime_error("CPU projection failed");
        }
    }

    static int greedy(const float * scores) {
        int next=0;
        for (int j=0;j<vocab;j++) {
            if (!std::isfinite(scores[j])) throw std::runtime_error("Non-finite logit");
            if (scores[j]>scores[next]) next=j;
        }
        return next;
    }

    int project(float strength) {
        ++projections;
#ifdef SHINKEI_JNI
        if (mixed && mixed->enabled)
            return greedy(mixed->project(static_cast<const float *>(features->data)));
        // Explicit benchmark only. Never sample ordinary chat.
        if (collect && pairs) pairs->append(*probe,projections);
        if (collect && projections%8==0 && captured<lab::samples) {
            if (probe) probe->capture(captured);
            std::memcpy(snapshots[captured++].data(),features->data,width*sizeof(float));
        }
#endif
        auto * cpu=static_cast<float *>(logits->data);
#ifdef SHINKEI_VULKAN
        if (gpu) {
            const bool validate=gpu_steps==0;
            if (validate) project_cpu();
            try {
                int token=-1;
                auto * result=gpu->compute(static_cast<const float *>(features->data),token);
                if (validate) {
                    for (int j=0;j<vocab;j++) {
                        if (!std::isfinite(result[j]) || std::abs(cpu[j]-result[j])>0.002f)
                            throw std::runtime_error("Vulkan esclusa dopo verifica numerica");
                    }
                    if (greedy(cpu)!=token || greedy(result)!=token)
                        throw std::runtime_error("Selezione Vulkan diversa dalla CPU");
                }
                ++gpu_steps;
                backend="Vulkan · uscita + selezione";
                return token;
            } catch (const std::exception & e) {
                gpu.reset();
                backend=std::string("CPU · ")+e.what();
                if (validate) return greedy(cpu);
            }
        }
#endif
        project_cpu();
#ifdef SHINKEI_JNI
        if (strength>0) adapter->add(static_cast<const float *>(features->data),cpu,strength);
#else
        (void) strength;
#endif
        return greedy(cpu);
    }

    int run(const std::vector<int> & prompt, int limit, bool reuse,
            const std::function<bool(int,int)> & progress, const int * replay=nullptr, float strength=0, int striped=0,
            bool force_dense=false) {
        if (prompt.empty() || limit < 1 || limit > capacity ||
            prompt.size() + limit - 1 > size_t(capacity)) {
            throw std::runtime_error("Invalid prompt or generation limit");
        }
        for (int token : prompt) {
            if (token < 0 || token >= vocab) { throw std::runtime_error("Invalid token ID"); }
        }
        placement eligible(prefer_fast ? maximum : 0);
        configure_pool(eligible.group);
#ifdef SHINKEI_JNI
        if (striped) {
            prepare();
            stripes->start(striped,active,pool.get(),plan);
        }
#else
        (void)striped;
        (void)force_dense;
#endif
        // Recurrent state cannot be rewound to a shorter prefix. Reset every
        // bank and KV slot if even one previously processed token differs.
        if (!reuse || processed.empty() || processed.size() >= prompt.size() ||
            !std::equal(processed.begin(), processed.end(), prompt.begin())) {
            processed.clear();
            for (const auto & c : caches) { reset_cache(c,dirty_rows); }
            dirty_rows=0;
            for (auto * state : states) { ggml_set_zero(state); }
        }
        projections=gpu_steps=batched=wide_blocks=tail_blocks=0;
        bool allow_wide=wide.graph!=nullptr;
#ifdef SHINKEI_JNI
        // The mixed projection binder only knows the four-column graph.
        if (mixed || stripes || probe) allow_wide=false;
        if (q4 && (pulses || mixed || stripes || probe || adapter || striped || strength!=0))
            throw std::runtime_error("Profili Q4 incompatibili");
        if (events) events->reset();
        if (pulses) {
            if (mixed || stripes || probe || adapter || striped) throw std::runtime_error("Profili incompatibili");
            pulses->reset();
        }
#endif
        projected_ns=0;
        const int skip = int(processed.size());
        const auto start = std::chrono::steady_clock::now();
        int next = prompt[skip], steps = 0, emitted = 0;
        for (int pos = skip; pos < capacity && emitted < limit; ++pos) {
            prepare();
            // Reserve the final prompt token for the single-step logits.
            const int remaining=int(prompt.size())-pos-1;
            if (remaining>=batch || (allow_wide && remaining>=2)) {
                const int count=allow_wide && remaining>=wide_batch ? wide_batch :
                                remaining>=batch ? batch : 2;
                auto * extra=count==wide_batch ? &wide : count==2 ? &tail : nullptr;
                auto * tokens=extra ? extra->ids : ids;
                for (int j=0;j<count;j++) {
                    ggml_set_i32_1d(tokens,j,prompt[pos+j]);
                    prepare_token(global[j],pos+j);
                    prepare_token(ring[j],pos+j);
                }
                dirty_rows=pos+count;
                if (ggml_graph_compute(extra ? extra->graph : prefill,extra ? &extra->plan : &pre_plan)!=GGML_STATUS_SUCCESS) {
                    throw std::runtime_error("GGML prefill failed");
                }
                processed.insert(processed.end(),prompt.begin()+pos,prompt.begin()+pos+count);
                steps+=count;
                batched+=count;
                if (count==wide_batch) ++wide_blocks;
                if (count==2) ++tail_blocks;
                pos+=count-1;
                if (!progress(-1,pos+1)) break;
                next=prompt[pos+1];
                continue;
            }
#ifdef SHINKEI_JNI
            const phase_sample begin_body;
#endif
            ggml_set_i32_1d(id, 0, next);
            prepare_token(global[0],pos);
            prepare_token(ring[0],pos);
            dirty_rows=pos+1;
#ifdef SHINKEI_JNI
            // The sparse schedules start after T1. F and G both use
            // Q4_K weights throughout, including all prompt blocks.
            if (events && !force_dense && emitted>0) events->compute(emitted);
            else if (pulses && emitted>0) pulses->compute(emitted);
            else if (striped && emitted>0) stripes->compute(emitted);
            else
#endif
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
#ifdef SHINKEI_JNI
            const phase_sample begin_head;
#endif
            const auto before=std::chrono::steady_clock::now();
            next=project(strength);
            projected_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now()-before).count();
#ifdef SHINKEI_JNI
            const phase_sample finish;
            phases={std::chrono::duration_cast<std::chrono::nanoseconds>(begin_head.at-begin_body.at).count(),
                    std::chrono::duration_cast<std::chrono::nanoseconds>(finish.at-begin_head.at).count(),
                    phase_sample::delta(begin_body.faults,begin_head.faults),
                    phase_sample::delta(begin_head.faults,finish.faults),
                    phase_sample::delta(begin_body.cpu,finish.cpu)};
#endif
            if (!replay && (next == 151645 || next == 151643)) { break; }
            ++emitted;
            if (!progress(next, pos+1)) { break; }
            // In a paired test score the actual choice, then feed the baseline
            // ID even if the candidate diverged. Normal chat never replays.
            if (replay) next=replay[emitted-1];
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

extern "C" JNIEXPORT jlongArray JNICALL Java_it_kasumi_shinkei_Engine_sampleAdaptive(
        JNIEnv * env, jclass, jint capacity, jint start, jint order) {
    try {
        auto values=shinkei::window_probe::sample(capacity,start,order);
        jlong data[8];
        std::copy(values.begin(),values.end(),data);
        auto result=env->NewLongArray(8);
        if (result) env->SetLongArrayRegion(result,0,8,data);
        return result;
    } catch (const std::exception & e) {
        fail(env,e.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT jlong JNICALL Java_it_kasumi_shinkei_Engine_create(
        JNIEnv * env, jclass, jint fd, jint threads, jboolean vulkan, jint capacity, jboolean inspect) {
    try {
        return reinterpret_cast<jlong>(new engine(fd, threads, capacity, vulkan, inspect, false, window_path::adaptive));
    } catch (const std::exception & e) {
        fail(env, e.what());
        return 0;
    }
}

// Standard FP32 chat only. Lab comparisons keep their original four-token inputs.
extern "C" JNIEXPORT jlong JNICALL Java_it_kasumi_shinkei_Engine_createWide(
        JNIEnv * env, jclass, jint fd, jint threads, jint capacity) {
    try {
        return reinterpret_cast<jlong>(new engine(fd,threads,capacity,false,false,false,window_path::adaptive,true));
    } catch (const std::exception & e) {
        fail(env,e.what());
        return 0;
    }
}

// Called on a fresh CPU engine. No persistent conversion or file writes.
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_enablePulses(
        JNIEnv * env,jclass,jlong ptr,jboolean sparse) {
    auto * d=reinterpret_cast<engine *>(ptr);
    try {
        if (!d) throw std::runtime_error("Motore non disponibile");
        d->enable_pulses(sparse);
    } catch (const std::exception & e) {
        fail(env,e.what());
    }
}

extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_q4File(
        JNIEnv * env,jclass,jlong ptr,jstring path,jboolean sparse,jobject progress) {
    auto * d=reinterpret_cast<engine *>(ptr);
    if (!d || !path) { fail(env,"Motore Q4 non disponibile"); return; }
    const char * file=env->GetStringUTFChars(path,nullptr);
    if (!file) return;
    try {
        d->check_q4();
        if (progress) {
            jmethodID callback=env->GetMethodID(env->GetObjectClass(progress),"onStep","(II)Z");
            if (callback) lab::q4_cache::build(file,d->model.tensors.get(),d->interrupted,[&](int done) {
                auto more=env->CallBooleanMethod(progress,callback,done,100);
                return !env->ExceptionCheck() && more==JNI_TRUE;
            });
        } else d->attach_q4(file,sparse);
    } catch (const std::exception & x) {
        if (!env->ExceptionCheck()) fail(env,x.what());
    }
    env->ReleaseStringUTFChars(path,file);
}

extern "C" JNIEXPORT jlongArray JNICALL Java_it_kasumi_shinkei_Engine_sampleGates(
        JNIEnv * env,jclass,jlong ptr,jintArray ids,jobject progress) {
    auto * d=reinterpret_cast<engine *>(ptr);
    try {
        if (!d || !ids || env->GetArrayLength(ids)!=wide_batch || !progress)
            throw std::runtime_error("Campione non valido");
        std::array<jint,wide_batch> tokens;
        env->GetIntArrayRegion(ids,0,wide_batch,tokens.data());
        if (env->ExceptionCheck()) return nullptr;
        jmethodID callback=env->GetMethodID(env->GetObjectClass(progress),"onStep","(II)Z");
        if (!callback) return nullptr;
        auto raw=d->sample_gates(tokens,[&](int pos) {
            auto ok=env->CallBooleanMethod(progress,callback,pos,lab::gate_sample::positions);
            return !env->ExceptionCheck() && ok==JNI_TRUE && !d->interrupted.load();
        });
        std::array<jlong,lab::gate_sample::positions*lab::gate_sample::fields> values;
        std::copy(raw.begin(),raw.end(),values.begin());
        auto result=env->NewLongArray(values.size());
        if (result) env->SetLongArrayRegion(result,0,values.size(),values.data());
        return result;
    } catch (const std::exception & x) {
        if (!env->ExceptionCheck()) fail(env,x.what());
        return nullptr;
    }
}

// Only used by the paired CPU cache test. No second decoder stays resident.
extern "C" JNIEXPORT jlong JNICALL Java_it_kasumi_shinkei_Engine_createReference(
        JNIEnv * env, jclass, jint fd, jint threads, jint capacity) {
    try {
        return reinterpret_cast<jlong>(new engine(fd,threads,capacity,false,false,false,window_path::original));
    } catch (const std::exception & e) {
        fail(env, e.what());
        return 0;
    }
}

// A separate entry keeps older builds from silently ignoring the storage mode.
extern "C" JNIEXPORT jlong JNICALL Java_it_kasumi_shinkei_Engine_createCompact(
        JNIEnv * env, jclass, jint fd, jint threads, jint capacity) {
    try {
        return reinterpret_cast<jlong>(new engine(fd,threads,capacity,false,false,true,window_path::adaptive));
    } catch (const std::exception & e) {
        fail(env,e.what());
        return 0;
    }
}

extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_destroy(JNIEnv *, jclass, jlong ptr) {
    delete reinterpret_cast<engine *>(ptr);
}

// Only request a plan change. Apply it at the next token boundary, on
// the worker that owns the graph, without dropping the prefix or mmap.
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_tune(
        JNIEnv * env, jclass, jlong ptr, jint threads, jboolean fast) {
    auto * decoder=reinterpret_cast<engine *>(ptr);
    if (!decoder || threads<1 || threads>decoder->maximum) {
        fail(env,"Invalid thread limit");
        return;
    }
    decoder->requested=threads;
    decoder->prefer_fast=fast;
}

extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_interrupt(
        JNIEnv *, jclass, jlong ptr) {
    auto * d=reinterpret_cast<engine *>(ptr);
    if (d) d->interrupted.store(true,std::memory_order_relaxed);
}

extern "C" JNIEXPORT jstring JNICALL Java_it_kasumi_shinkei_Engine_placement(
        JNIEnv * env,jclass,jlong ptr) {
    auto * d=reinterpret_cast<engine *>(ptr);
    if (!d || !d->prefer_fast) return env->NewStringUTF("Core di sistema");
    return env->NewStringUTF(d->group.empty() ? "Core di sistema (selezione non disponibile)" :
                             ("Core preferiti "+d->group).c_str());
}

extern "C" JNIEXPORT jstring JNICALL Java_it_kasumi_shinkei_Engine_backend(
        JNIEnv * env, jclass, jlong ptr) {
    auto * d=reinterpret_cast<engine *>(ptr);
    return env->NewStringUTF(d ? d->backend.c_str() : "CPU");
}

// Four early FFN matrices, bounded to 16 MiB each. Advisory only. Never
// lock memory, perform a synchronous full-file scan or touch document bytes.
extern "C" JNIEXPORT jint JNICALL Java_it_kasumi_shinkei_Engine_readAhead(
        JNIEnv *,jclass,jlong ptr) {
    auto * d=reinterpret_cast<engine *>(ptr);
    int accepted=0;
#if defined(MADV_WILLNEED)
    long page=sysconf(_SC_PAGESIZE);
    if (!d || page<=0) return 0;
    auto & model=d->model;
    for (int i=0;i<4 && !d->interrupted.load();i++) {
        char name[96];
        std::snprintf(name,sizeof(name),"model.layers.%d.mlp.up_proj.weight",i);
        auto * w=ggml_get_tensor(model.tensors.get(),name);
        if (!w) continue;
        size_t off=static_cast<char *>(w->data)-static_cast<char *>(model.file.ptr);
        size_t start=off/page*page;
        size_t bytes=std::min<size_t>(off-start+ggml_nbytes(w),16u<<20);
        if (start<model.file.size && bytes<=model.file.size-start &&
            madvise(static_cast<char *>(model.file.ptr)+start,bytes,MADV_WILLNEED)==0)
            accepted+=int(bytes/1024);
    }
#endif
    return accepted;
}

extern "C" JNIEXPORT jdoubleArray JNICALL Java_it_kasumi_shinkei_Engine_layerProbe(
        JNIEnv * env,jclass,jlong ptr,jint index) {
    auto * d=reinterpret_cast<engine *>(ptr);
    if (!d || !d->probe || d->captured!=lab::samples || d->backend!="CPU" ||
        d->mixed || d->adapter || index<0 || index>=layers) {
        fail(env,"Campioni FFN non disponibili");
        return nullptr;
    }
    try {
        const auto v=d->probe->measure(index,d->interrupted);
        auto result=env->NewDoubleArray(v.size());
        if (result) env->SetDoubleArrayRegion(result,0,v.size(),v.data());
        return result;
    } catch (const std::exception & e) {
        fail(env,e.what());
        return nullptr;
    }
}

// A detached replay owns all of its buffers. No pointers into the GGUF,
// graph arena, activation scratch or inference pool outlive the engine.
struct replay_data {
    struct saved {
        std::vector<uint8_t> bytes;
        lab::layer_probe::record sample;
    };
    arena meta{ggml_init({1u<<20,nullptr,true}),ggml_free};
    std::array<saved,3> data;
    std::atomic<bool> interrupted{false};
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool{nullptr,ggml_threadpool_free};
    static constexpr int matrix_layers[]={2,17,35};
    const int * selected=matrix_layers;
    std::unique_ptr<lab::paired_inputs> pairs;
    explicit replay_data(engine & e) {
        if (e.pairs) selected=lab::paired_inputs::selected;
        if (!meta) throw std::runtime_error("Memoria insufficiente");
        for (size_t i=0;i<data.size();i++) {
            if (e.interrupted.load()) throw std::runtime_error("Interrotto");
            auto & src=e.probe->records.at(selected[i]);
            auto & dst=data[i];
            auto * w=ggml_new_tensor_2d(meta.get(),GGML_TYPE_Q6_K,intermediate,width);
            if (!src.weight || !src.weight->data || !ggml_is_contiguous(src.weight) ||
                src.weight->type!=w->type || ggml_nbytes(src.weight)!=ggml_nbytes(w))
                throw std::runtime_error("Matrice FFN non valida");
            dst.bytes.resize(ggml_nbytes(w));
            std::memcpy(dst.bytes.data(),src.weight->data,dst.bytes.size());
            w->data=dst.bytes.data();
            dst.sample.weight=w;
            dst.sample.xs=src.xs;
        }
        pairs=std::move(e.pairs);
    }
    void ensure_pool() {
        if (pool) return;
        auto params=ggml_threadpool_params_default(5);
        params.poll=0;
        pool.reset(ggml_threadpool_new(&params));
        if (!pool) throw std::runtime_error("Thread CPU non disponibili");
    }
    const lab::layer_probe::record & get(int index) const {
        if (interrupted.load()) throw std::runtime_error("Interrotto");
        for (size_t i=0;i<data.size();i++) if (selected[i]==index) return data[i].sample;
        throw std::runtime_error("Livello non raccolto");
    }
};

extern "C" JNIEXPORT jlong JNICALL Java_it_kasumi_shinkei_Engine_saveReplay(
        JNIEnv * env,jclass,jlong ptr) {
    try {
        auto * d=reinterpret_cast<engine *>(ptr);
        if (!d || !d->probe || d->captured!=lab::samples || d->backend!="CPU" ||
            d->mixed || d->adapter || d->active!=5 || !d->pool)
            throw std::runtime_error("Servono quattro campioni CPU a cinque thread");
        return reinterpret_cast<jlong>(new replay_data(*d));
    } catch (const std::exception & e) {
        fail(env,e.what());
        return 0;
    }
}
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_closeReplay(JNIEnv *,jclass,jlong ptr) {
    delete reinterpret_cast<replay_data *>(ptr);
}
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_stopReplay(JNIEnv *,jclass,jlong ptr) {
    if (ptr) reinterpret_cast<replay_data *>(ptr)->interrupted.store(true);
}

extern "C" JNIEXPORT jdoubleArray JNICALL Java_it_kasumi_shinkei_Engine_stripedFFN(
        JNIEnv * env,jclass,jlong ptr,jint index) {
    try {
        if (!ptr) throw std::runtime_error("Campioni non disponibili");
        auto & d=*reinterpret_cast<replay_data *>(ptr);
        const auto & record=d.get(index);
        d.ensure_pool();
        const auto v=lab::ffn_lab::measure(record,d.interrupted,d.pool.get());
        auto result=env->NewDoubleArray(v.size());
        if (result) env->SetDoubleArrayRegion(result,0,v.size(),v.data());
        return result;
    } catch (const std::exception & e) {
        fail(env,e.what());
        return nullptr;
    }
}
extern "C" JNIEXPORT jlongArray JNICALL Java_it_kasumi_shinkei_Engine_pairedFFN(
        JNIEnv * env,jclass,jlong ptr,jint index) {
    try {
        auto * d=reinterpret_cast<replay_data *>(ptr);
        if (!d || !d->pairs) throw std::runtime_error("Servono 16 ingressi B/C");
        const auto & record=d->get(index);
        const auto & inputs=d->pairs->get(index);
        d->ensure_pool();
        auto orders=d->pairs->orders(index);
        auto values=lab::paired_ffn(record,inputs,d->interrupted,d->pool.get(),orders.data());
        std::vector<jlong> copy(values.begin(),values.end());
        auto result=env->NewLongArray(copy.size());
        if (result) env->SetLongArrayRegion(result,0,copy.size(),copy.data());
        return result;
    } catch (const std::exception & e) {
        fail(env,e.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT jstring JNICALL Java_it_kasumi_shinkei_Engine_ennBounded(
        JNIEnv * env,jclass,jlong ptr,jint variant,jint rows,jint cols,jint batch) {
    try {
        if (!ptr) throw std::runtime_error("Campioni non disponibili");
        auto & d=*reinterpret_cast<replay_data *>(ptr);
        d.pool.reset();
        auto text=lab::driver_trial(d.get(17),variant,rows,cols,batch,d.interrupted);
        return env->NewStringUTF(text.c_str());
    } catch (const std::exception & e) {
        fail(env,e.what());
        return nullptr;
    }
}

// Optional public NNAPI inventory only. The driver category "accelerator"
// does not certify that a given neural operation is supported on an NPU.
extern "C" JNIEXPORT jstring JNICALL Java_it_kasumi_shinkei_Engine_devices(JNIEnv * env,jclass) {
    std::string text;
#ifdef __ANDROID__
    using device=ANeuralNetworksDevice;
    void * lib=lab::nn_library();
    if (lib) {
        auto count=reinterpret_cast<int(*)(uint32_t *)>(dlsym(lib,"ANeuralNetworks_getDeviceCount"));
        auto get=reinterpret_cast<int(*)(uint32_t,device **)>(dlsym(lib,"ANeuralNetworks_getDevice"));
        auto name=reinterpret_cast<int(*)(const device *,const char **)>(dlsym(lib,"ANeuralNetworksDevice_getName"));
        auto type=reinterpret_cast<int(*)(const device *,int32_t *)>(dlsym(lib,"ANeuralNetworksDevice_getType"));
        uint32_t n=0;
        if (count && get && name && type && count(&n)==0) {
            for (uint32_t i=0;i<n && i<32;i++) {
                device * dev=nullptr;
                const char * label=nullptr;
                int32_t k=0;
                if (get(i,&dev) || !dev || name(dev,&label) || !label || type(dev,&k)) continue;
                if (!text.empty()) text+=", ";
                text+=k==4 ? "acceleratore " : k==3 ? "GPU " : k==2 ? "CPU " : k==1 ? "altro " : "? ";
                for (int j=0;j<96 && label[j];j++)
                    text+=label[j]>=32 && label[j]<=126 ? label[j] : '?';
            }
        }
    }
#endif
    return env->NewStringUTF(text.empty() ? "n.d." : text.c_str());
}

// Return aggregate timings and error only. No chat, feature vectors or raw
// model outputs cross the JNI boundary for the experiment.
extern "C" JNIEXPORT jdoubleArray JNICALL Java_it_kasumi_shinkei_Engine_experiment(
        JNIEnv * env,jclass,jlong ptr,jboolean full) {
    auto * d=reinterpret_cast<engine *>(ptr);
    if (!d || d->captured!=lab::samples) return nullptr;
    d->captured=0;
    try {
        placement eligible(d->prefer_fast ? d->maximum : 0);
        auto r=lab::measure(d->logits->src[0],d->snapshots,d->interrupted);
        jdouble values[17]={r.q6_us,r.int8_us,r.spike_us,r.inactive,r.relative_error,r.setup_ms,
                            r.latency_us,r.fewer,r.compressed_us};
        if (full) {
            auto f=lab::measure_full(d->logits->src[0],d->snapshots,d->interrupted,d->active,d->pool.get());
            values[9]=f.q6_ms;
            values[10]=f.int8_ms;
            values[11]=f.setup_ms;
            values[12]=f.relative_error;
            values[13]=f.matches;
            values[14]=f.mib;
            values[15]=f.threads;
        }
        d->snapshots={};
        const int length=full ? 17 : 10;
        values[length-1]=r.integrated_us;
        auto result=env->NewDoubleArray(length);
        if (result) env->SetDoubleArrayRegion(result,0,length,values);
        return result;
    } catch (const std::exception & e) {
        d->snapshots={};
        fail(env,e.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT jlongArray JNICALL Java_it_kasumi_shinkei_Engine_metrics(
        JNIEnv * env, jclass, jlong ptr, jboolean detailed) {
    auto * d=reinterpret_cast<engine *>(ptr);
    struct rusage usage{};
    jlong values[22]={-1,-1,-1,d ? d->projections : 0,d ? d->gpu_steps : 0,-1,
                     d ? d->batched : 0,-1,d ? d->projected_ns : 0};
    values[14]=values[15]=-1;
    // [5] covers both weight mappings in KiB. [14] and [15] split GGUF and the local cache. No access to other processes.
    // Avoid interpreting mincore residency on files owned by a document provider.
    if (d && detailed) {
        if (FILE * f=std::fopen("/proc/self/smaps","r")) {
            char line[512];
            const auto address=reinterpret_cast<uintptr_t>(d->model.file.ptr);
            const auto cache_address=d->q4 ? reinterpret_cast<uintptr_t>(d->q4->ptr) :
                d->cached() ? reinterpret_cast<uintptr_t>(d->mixed->cache->ptr) : 0;
            const size_t cache_bytes=d->q4 ? lab::q4_cache::length :
                d->cached() ? d->mixed->cache->length : 0;
            int slot=0;
            while (std::fgets(line,sizeof(line),f)) {
                unsigned long long begin,end,kb;
                if (std::sscanf(line,"%llx-%llx",&begin,&end)==2) {
                    slot=0;
                    if (begin==address && end-begin>=d->model.file.size) slot=14;
                    if (cache_address && begin==cache_address && end-begin>=cache_bytes) slot=15;
                } else if (slot && std::sscanf(line,"Rss: %llu",&kb)==1) {
                    values[slot]=static_cast<jlong>(kb);
                    if (values[14]>=0 && (!cache_address || values[15]>=0)) {
                        values[5]=values[14]+(cache_address ? values[15] : 0);
                        break;
                    }
                    slot=0;
                }
            }
            std::fclose(f);
        }
    }
    if (getrusage(RUSAGE_SELF,&usage)==0) {
        values[0]=usage.ru_majflt;
        values[1]=usage.ru_minflt;
        values[7]=1000000LL*(usage.ru_utime.tv_sec+usage.ru_stime.tv_sec)+
                  usage.ru_utime.tv_usec+usage.ru_stime.tv_usec;
    }
    // Process-wide. This counter may be restricted or unavailable on Android.
    if (FILE * f=detailed ? std::fopen("/proc/self/io","r") : nullptr) {
        char line[128];
        long long amount;
        while (std::fgets(line,sizeof(line),f)) {
            if (std::sscanf(line,"read_bytes: %lld",&amount)==1) { values[2]=amount; break; }
        }
        std::fclose(f);
    }
    if (d) std::copy(d->phases.begin(),d->phases.end(),values+9);
    values[16]=d ? d->wide_blocks : 0;
    values[17]=d ? d->tail_blocks : 0;
    if (d && d->pulses) {
        const auto & s=d->pulses->stages;
        values[18]=s[0].calls;
        values[19]=s[0].skipped;
        values[20]=s[1].skipped;
        values[21]=int64_t(s[0].calls)*lab::pulse_decode::groups;
    }
    if (d && d->events) {
        values[18]=d->events->steps;
        values[19]=d->events->omitted;
        values[21]=values[18]*lab::gate_events::count*intermediate;
    }
    jlongArray result=env->NewLongArray(22);
    if (result) { env->SetLongArrayRegion(result,0,22,values); }
    return result;
}

// Called only on a fresh CPU engine. Once attached, its profile cannot
// change until close(), including across calls with a reusable chat prefix.
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_cacheFile(
        JNIEnv * env,jclass,jlong ptr,jstring path,jboolean create,jboolean head_only) {
    auto * d=reinterpret_cast<engine *>(ptr);
    if (!d || d->pulses || d->stripes || d->mixed || d->backend!="CPU" || !path || !d->processed.empty()) {
        fail(env,"Richiesto un nuovo motore CPU");
        return;
    }
    const char * file=env->GetStringUTFChars(path,nullptr);
    if (!file) return;
    try {
        if (d->interrupted.load()) throw std::runtime_error("Interrotto");
        if (create) {
            lab::build_cache(file,d->model.tensors.get(),d->logits->src[0],d->interrupted);
        } else {
            placement eligible(d->prefer_fast ? d->maximum : 0);
            d->configure_pool(eligible.group);
            d->mixed=std::make_unique<lab::mixed_weights>(d->model.tensors.get(),d->graph,
                d->logits->src[0],d->interrupted,d->requested,d->pool.get(),d->prefill,file,head_only);
            d->select_mixed(true);
            d->backend=head_only ? "CPU · INT8 solo uscita" : "CPU · INT8 locale";
        }
    } catch (const std::exception & e) {
        fail(env,e.what());
    }
    env->ReleaseStringUTFChars(path,file);
}

extern "C" JNIEXPORT jlong JNICALL Java_it_kasumi_shinkei_Engine_mixedWeights(
        JNIEnv * env,jclass,jlong ptr,jboolean prepare) {
    auto * d=reinterpret_cast<engine *>(ptr);
    try {
        if (!d || d->stripes || d->cached() || d->q4) throw std::runtime_error("Motore non disponibile per il test temporaneo");
        d->select_mixed(false);
        d->mixed.reset();
        d->processed.clear();
        if (!prepare) return 0;
        if (d->backend!="CPU" || !d->pool || d->active<=0 || d->interrupted.load())
            throw std::runtime_error("Richiesta CPU pronta");
        placement eligible(d->prefer_fast ? d->maximum : 0);
        d->mixed=std::make_unique<lab::mixed_weights>(d->model.tensors.get(),d->graph,
            d->logits->src[0],d->interrupted,d->active,d->pool.get());
        return d->mixed->bytes;
    } catch (const std::exception & e) {
        fail(env,e.what());
        return 0;
    }
}

// Only Engine.installLora supplies a non-null array, after Java has verified
// its exact digest. Never retain a pointer into Java memory.
extern "C" JNIEXPORT void JNICALL Java_it_kasumi_shinkei_Engine_setAdapter(
        JNIEnv * env,jclass,jlong ptr,jbyteArray verified) {
    auto * d=reinterpret_cast<engine *>(ptr);
    if (!d) { fail(env,"Motore non disponibile"); return; }
    d->adapter.reset();
    if (!verified) return;
    if (d->backend!="CPU" || d->pulses || d->stripes || d->mixed || env->GetArrayLength(verified)!=jsize(output_lora::bytes)) {
        fail(env,"LoRA IT richiede CPU, pesi originali e adattatore verificato");
        return;
    }
    auto * raw=env->GetByteArrayElements(verified,nullptr);
    if (!raw) return;
    try {
        d->adapter=std::make_unique<output_lora>(
            reinterpret_cast<const unsigned char *>(raw),output_lora::bytes);
    } catch (const std::exception & e) {
        env->ReleaseByteArrayElements(verified,raw,JNI_ABORT);
        fail(env,e.what());
        return;
    }
    env->ReleaseByteArrayElements(verified,raw,JNI_ABORT);
}

extern "C" JNIEXPORT jlongArray JNICALL Java_it_kasumi_shinkei_Engine_stripeInfo(
        JNIEnv * env,jclass,jlong ptr,jboolean pack) {
    auto * d=reinterpret_cast<engine *>(ptr);
    try {
        if (!d || !d->probe || d->adapter || d->mixed || d->backend!="CPU" || d->interrupted.load() ||
            d->active!=5 || d->maximum!=5 || d->capacity!=512 || (pack && (d->stripes || d->processed.empty() || d->projections!=1 || d->pairs)))
            throw std::runtime_error("Riscaldamento Q6_K non valido");
        if (pack) {
            auto schedule=std::make_unique<lab::stripe_decode>(d->graph,*d->probe,d->interrupted);
            // Never enable the graph on a CPU with a different reduction order.
            schedule->verify_warmup(*d->probe);
            d->stripes=std::move(schedule);
            d->processed.clear();
            d->captured=0;
        }
        if (!d->stripes) throw std::runtime_error("Grafo Q6_K non pronto");
        jlong v[6]={static_cast<jlong>(d->stripes->bytes)};
        v[5]=d->stripes->verified;
        for (int i=0;i<2;i++) {
            const auto & stage=d->stripes->stages[i];
            v[1+i]=stage.calls;
            v[3+i]=stage.silent;
        }
        auto out=env->NewLongArray(6);
        if (out) env->SetLongArrayRegion(out,0,6,v);
        return out;
    } catch (const std::exception & e) {
        fail(env,e.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT jint JNICALL Java_it_kasumi_shinkei_Engine_decode(
        JNIEnv * env, jclass, jlong ptr, jintArray ids, jint limit, jboolean reuse, jboolean collect, jint profile, jintArray baseline, jobject listener, jfloat strength) {
    auto * decoder = reinterpret_cast<engine *>(ptr);
    try {
        if (!decoder || !ids || !listener) { throw std::runtime_error("Missing engine or data"); }
        std::array<jint,32> replay{};
        const bool hybrid=profile==1;
        const int striped=(profile==2 || profile==3) ? profile-1 : 0;
        const bool pair_capture=profile==4;
        const bool gate_test=profile==5 || profile==6;
        if (gate_test) {
            if (limit!=16 || !baseline || env->GetArrayLength(baseline)!=limit || collect || reuse ||
                strength!=0 || !decoder->wide.graph || decoder->mixed || decoder->pulses || decoder->stripes ||
                decoder->adapter || decoder->probe || decoder->capacity!=128 || decoder->maximum!=5 ||
                !decoder->events || !decoder->q4 ||
                decoder->requested!=5 || !decoder->processed.empty())
                throw std::runtime_error("Confronto F/G non valido");
            env->GetIntArrayRegion(baseline,0,limit,replay.data());
            if (env->ExceptionCheck()) return 0;
            for (int id:replay) if (id<0 || id>=vocab) throw std::runtime_error("Token del test non valido");
        }
        if (pair_capture && (limit!=32 || !collect || baseline || reuse || strength!=0 ||
            !decoder->probe || decoder->mixed || decoder->stripes || decoder->adapter ||
            decoder->maximum!=5 || decoder->requested!=5 || decoder->capacity!=512 || decoder->backend!="CPU"))
            throw std::runtime_error("Raccolta B/C non valida");
        if (profile<0 || profile>6 || (striped && (!baseline || !decoder->stripes || strength!=0)) ||
            (decoder->stripes && (collect || hybrid || reuse || decoder->mixed || decoder->adapter)))
            throw std::runtime_error("Sessione FFN isolata");
        if (decoder->q4 && !gate_test && (profile || baseline || collect || strength!=0))
            throw std::runtime_error("Sessione Q4 isolata");
        if (decoder->cached() && (hybrid || baseline || collect))
            throw std::runtime_error("Sessione INT8 isolata");
        if (!gate_test && (hybrid || baseline)) {
            if (limit!=32 || collect || reuse || !baseline || env->GetArrayLength(baseline)!=32 ||
                (!decoder->mixed && !decoder->stripes))
                throw std::runtime_error("Confronto non valido");
            env->GetIntArrayRegion(baseline,0,32,replay.data());
            if (env->ExceptionCheck()) return 0;
            for (int id:replay) if (id<0 || id>=vocab) throw std::runtime_error("Riferimento non valido");
        }
        decoder->interrupted.store(false,std::memory_order_relaxed);
        decoder->collect=collect && !reuse && (limit==32 || limit==128);
        decoder->captured=0;
        decoder->pairs.reset();
        if (pair_capture) decoder->pairs=std::make_unique<lab::paired_inputs>();
        const auto count = env->GetArrayLength(ids);
        std::vector<jint> tokens(count);
        env->GetIntArrayRegion(ids, 0, count, tokens.data());
        if (env->ExceptionCheck()) { return 0; }
        // The scalar belongs to this decode only. No state can leak from a
        // Fast chat turn into a later Think turn or benchmark on the same engine.
        if (!(strength>=0 && strength<=1)) throw std::runtime_error("Intensità LoRA non valida");
        if (strength>0) {
            static constexpr jint fast_end[]={151644,77091,198,151667,271,151668,271};
            if (!decoder->adapter || decoder->backend!="CPU" || decoder->mixed ||
                    hybrid || baseline || collect || tokens.size()<std::size(fast_end) ||
                    !std::equal(std::begin(fast_end),std::end(fast_end),tokens.end()-std::size(fast_end)))
                throw std::runtime_error("LoRA IT disponibile solo con Fast e CPU originale");
        }
        jmethodID callback = env->GetMethodID(env->GetObjectClass(listener), "onStep", "(II)Z");
        if (env->ExceptionCheck()) { return 0; }
        if (!decoder->cached()) decoder->select_mixed(hybrid);
        bool aborted = false;
        int skip = decoder->run(tokens, limit, reuse, [&](int id, int step) {
            const auto more = env->CallBooleanMethod(listener, callback, id, step);
            aborted = env->ExceptionCheck() || more != JNI_TRUE;
            return !aborted;
        }, baseline ? replay.data() : nullptr,strength,striped,profile==5);
        if (!decoder->cached()) decoder->select_mixed(false);
        if (baseline) decoder->processed.clear();
        decoder->collect=false;
        if (aborted) { decoder->processed.clear(); decoder->captured=0; }
        return skip;
    } catch (const std::exception & e) {
        if (decoder) {
            if (!decoder->cached()) decoder->select_mixed(false);
            decoder->processed.clear();
            decoder->captured=0;
            decoder->collect=false;
            if (decoder->interrupted.load(std::memory_order_relaxed)) return 0;
        }
        fail(env, e.what());
        return 0;
    }
}
#endif
