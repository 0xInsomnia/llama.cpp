#pragma once
#include "layer-probe.h"
#include "q6-events.h"

namespace shinkei::lab {

// A private schedule for the already allocated single-token CPU graph.
// The two replacement nodes write into the original destinations at the
// same point in the schedule. No graph tensor, weight or plan is patched.
// Never pass this schedule to a graph allocator, optimizer or other backend.
struct stripe_decode {
    static constexpr int selected[]={2,3};
    struct stage {
        q6_events job;
        const uint8_t * weights=nullptr;
        size_t stride=0;
        const std::atomic<bool> * stop=nullptr;
        int path=1, calls=0, silent=0;
        float marker=0;

        static void prepare(ggml_tensor * dst,int ith,int,void * user) noexcept {
            if (ith!=0) return;
            auto & s=*static_cast<stage *>(user);
            s.silent+=s.job.prepare(static_cast<const float *>(dst->src[0]->data),s.path==2);
            ++s.calls;
        }
        static void apply(ggml_tensor * dst,int ith,int nth,void * user) noexcept {
            // The GGML node boundary publishes one plan for all output rows.
            const auto & s=*static_cast<const stage *>(user);
            auto * out=static_cast<float *>(dst->data);
            for (int i=width*ith/nth;i<width*(ith+1)/nth;i++) {
                if (s.stop->load(std::memory_order_relaxed)) return;
                out[i]=s.job.project(s.weights+i*s.stride);
            }
        }
    };
    std::array<stage,2> stages;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{ggml_init({2u<<20,nullptr,true}),ggml_free};
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    size_t bytes=0;
    int verified=0;

    stripe_decode(ggml_cgraph * body,layer_probe & probe,const std::atomic<bool> & stop) {
        const int n=ggml_graph_n_nodes(body);
        if (!ctx || n<3 || n>16384) throw std::runtime_error("Grafo CPU non disponibile");
        graph=ggml_new_graph_custom(ctx.get(),n+3,false);
        size_t found=0;
        for (int i=0;i<n;++i) {
            auto * op=ggml_graph_node(body,i);
            if (found==stages.size() || op->op!=GGML_OP_MUL_MAT ||
                op->src[0]!=probe.records.at(selected[found]).weight) {
                ggml_graph_add_node(graph,op);
                continue;
            }
            auto & record=probe.records.at(selected[found]);
            if (op->src[1]!=record.input || !record.input->data || !op->data ||
                op->type!=GGML_TYPE_F32 || ggml_nelements(op)!=width || !ggml_is_contiguous(op) ||
                !(op->flags&GGML_TENSOR_FLAG_COMPUTE))
                throw std::runtime_error("Destinazione FFN incompatibile");
            static_assert(intermediate==q6_events::columns);
            auto & s=stages[found++];
            auto * w=record.weight;
            if (!w->data || w->type!=GGML_TYPE_Q6_K || !ggml_is_contiguous(w) ||
                w->ne[0]!=intermediate || w->ne[1]!=width ||
                w->nb[1]!=ggml_row_size(GGML_TYPE_Q6_K,intermediate) ||
                ggml_get_type_traits_cpu(w->type)->vec_dot_type!=GGML_TYPE_Q8_K)
                throw std::runtime_error("Matrice Q6_K incompatibile");
            s.weights=static_cast<const uint8_t *>(w->data);
            s.stride=w->nb[1];
            s.stop=&stop;
            bytes+=s.job.bytes();
            auto add=[&](ggml_custom_op_t fn,ggml_tensor * src,int count,void * data) {
                auto * node=ggml_custom_4d(ctx.get(),GGML_TYPE_F32,count,1,1,1,&src,1,
                                         fn,GGML_N_TASKS_MAX,&s);
                node->data=data;
                node->flags|=GGML_TENSOR_FLAG_COMPUTE;
                ggml_graph_add_node(graph,node);
                return node;
            };
            auto * ready=add(stage::prepare,record.input,1,&s.marker);
            add(stage::apply,ready,width,op->data);
        }
        if (found!=stages.size()) throw std::runtime_error("Proiezioni FFN mancanti");
    }
    void verify_warmup(const layer_probe & probe) {
        verified=0;
        for (size_t j=0;j<stages.size();j++) {
            auto & s=stages[j];
            const auto * a=static_cast<const float *>(probe.records.at(selected[j]).input->data);
            s.job.prepare(a,true);
            for (int i=0;i<width;i++) {
                if (s.stop->load(std::memory_order_relaxed)) throw std::runtime_error("Interrotto");
                const auto * w=s.weights+i*s.stride;
                const float ref=s.job.reference(w), value=s.job.project(w);
                if (!std::isfinite(ref) || std::memcmp(&ref,&value,sizeof(float)))
                    throw std::runtime_error("Q6_K diverso da GGML sul dispositivo. Prova interrotta");
                ++verified;
            }
        }
    }
    void start(int mode,int threads,ggml_threadpool_t pool,const ggml_cplan & base) {
        if (verified!=2*width || (mode!=1 && mode!=2) || threads!=5 || !pool)
            throw std::runtime_error("Profilo FFN non valido");
        for (auto & s:stages) {
            s.path=mode;
            s.calls=s.silent=0;
        }
        plan=ggml_graph_plan(graph,threads,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
        plan.abort_callback=base.abort_callback;
        plan.abort_callback_data=base.abort_callback_data;
    }
    void compute(int step) {
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("Calcolo FFN interrotto");
        for (const auto & s:stages)
            if (s.calls!=step || s.stop->load(std::memory_order_relaxed))
                throw std::runtime_error("Passaggio FFN incompleto");
    }
};
} // namespace shinkei::lab
