#pragma once
#include "int8-cache.h"
#include <string>

namespace shinkei::lab {

// An isolated profile replaces the same projections in both CPU graphs.
struct mixed_weights {
    struct binding {
        ggml_tensor * op=nullptr;
        ggml_tensor * prompt_op=nullptr;
        ggml_tensor * original=nullptr;
        ggml_tensor * alternate=nullptr;
        std::unique_ptr<uint8_t[]> storage;
    };
    using context=std::unique_ptr<ggml_context,decltype(&ggml_free)>;
    context metadata{ggml_init({1u<<20,nullptr,true}),ggml_free};
    context scratch{ggml_init({2u<<20,nullptr,false}),ggml_free};
    std::unique_ptr<packed_mapping> cache;
    std::array<binding,4> down;
    std::unique_ptr<projection_job> job;
    ggml_tensor * scores=nullptr;
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    size_t bytes=0;
    bool enabled=false;

    mixed_weights(ggml_context * weights,ggml_cgraph * body,ggml_tensor * head,
                  const std::atomic<bool> & stop,int threads,ggml_threadpool_t pool,
                  ggml_cgraph * prefill=nullptr,const char * path=nullptr,bool head_only=false) {
        if (path) cache=std::make_unique<packed_mapping>(path,head_only);
        if (!metadata || !scratch || !pool || threads<1 || threads>8 ||
            head->type!=GGML_TYPE_Q6_K || head->ne[0]!=cols || head->ne[1]!=151936 ||
            !ggml_is_contiguous(head)) throw std::runtime_error("Uscita non compatibile");
        const auto dequant=ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
        const auto convert=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float;
        if (!dequant || !convert) throw std::runtime_error("Conversione Q8 non disponibile");
        for (int i=0;!head_only && i<4;i++) {
            auto & b=down[i];
            auto * src=b.original=down_source(weights,i);
            auto find_op=[&](ggml_cgraph * g) {
                ggml_tensor * match=nullptr;
                for (int n=0;n<ggml_graph_n_nodes(g);n++) {
                    auto * op=ggml_graph_node(g,n);
                    if (op->op==GGML_OP_MUL_MAT && op->src[0]==src) {
                        if (match) throw std::runtime_error("Proiezione duplicata");
                        match=op;
                    }
                }
                if (!match) throw std::runtime_error("Proiezione assente");
                return match;
            };
            b.op=find_op(body);
            if (prefill) b.prompt_op=find_op(prefill);
            auto * dst=b.alternate=ggml_new_tensor_2d(metadata.get(),GGML_TYPE_Q8_0,src->ne[0],src->ne[1]);
            bytes+=ggml_nbytes(dst);
            if (cache) {
                if (ggml_nbytes(dst)!=down_bytes) throw std::runtime_error("Cache incompatibile");
                dst->data=static_cast<uint8_t *>(cache->ptr)+i*down_bytes;
                discard_original(src);
                continue;
            }
            b.storage.reset(new uint8_t[ggml_nbytes(dst)]);
            dst->data=b.storage.get();
            std::vector<float> row(src->ne[0]);
            for (int j=0;j<src->ne[1];j++) {
                if (stop.load()) throw std::runtime_error("Interrotto");
                dequant(static_cast<const uint8_t *>(src->data)+j*src->nb[1],row.data(),src->ne[0]);
                convert(row.data(),b.storage.get()+j*dst->nb[1],src->ne[0]);
            }
        }
        // The output kernel is the same 128x128 INT8 path as the full probe.
        if (cache) {
            auto * address=static_cast<const uint8_t *>(cache->ptr)+(4*down_bytes-cache->skip);
            job=std::make_unique<projection_job>(head,stop,reinterpret_cast<const packed_tile *>(address));
            discard_original(head);
        } else job=std::make_unique<projection_job>(head,stop,threads);
        bytes+=sizeof(packed_tile)*(head->ne[1]/tile)*blocks;
        auto * shape=ggml_new_tensor_1d(scratch.get(),GGML_TYPE_F32,head->ne[1]);
        scores=ggml_map_custom1(scratch.get(),shape,projection_job::worker,GGML_N_TASKS_MAX,job.get());
        graph=ggml_new_graph_custom(scratch.get(),8,false);
        ggml_build_forward_expand(graph,scores);
        prepare(threads,pool);
        if (cache) return;
        compute();
        job->packing=false;
        std::vector<float>().swap(job->scratch);
    }

    void prepare(int threads,ggml_threadpool_t pool) {
        plan=ggml_graph_plan(graph,threads,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }

    void compute() {
        job->next.store(0);
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS ||
            job->stop.load() || job->failed.load() || job->next.load()<job->head->ne[1])
            throw std::runtime_error(job->stop.load() ? "Interrotto" : "Errore uscita INT8");
    }

    const float * project(const float * x) {
        for (int b=0;b<blocks;b++) job->factors[b]=encode(x+b*tile,job->a[b]);
        compute();
        return static_cast<const float *>(scores->data);
    }

    void select(bool use) noexcept {
        if (enabled==use) return;
        for (auto & b:down) {
            if (!b.op) continue;
            b.op->src[0]=use ? b.alternate : b.original;
            if (b.prompt_op) b.prompt_op->src[0]=b.op->src[0];
        }
        enabled=use;
    }
    ~mixed_weights() { select(false); }
};

} // namespace shinkei::lab
