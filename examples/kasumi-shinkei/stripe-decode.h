#pragma once
#include "paired-ffn.h"

namespace shinkei::lab {

// A private schedule for the already allocated single-token CPU graph.
// The two replacement nodes write into the original destinations at the
// same point in the schedule. No graph tensor, weight or plan is patched.
// Never pass this schedule to a graph allocator, optimizer or other backend.
struct stripe_decode {
    static constexpr int selected[]={2,3};
    struct stage {
        std::unique_ptr<ffn_lab> job;
        int path=2, calls=0, silent=0;
        bool failed=false;
        float marker=0;

        static void prepare(ggml_tensor * dst,int ith,int,void * user) noexcept {
            if (ith!=0) return;
            auto & s=*static_cast<stage *>(user);
            try {
                auto & job=*s.job;
                job.prepare_input(static_cast<const float *>(dst->src[0]->data),s.path);
                ++s.calls;
                for (const auto & list:job.lists) s.silent+=tile/4-list.count;
            } catch (...) {
                // A worker must never unwind through ggml's C thread pool.
                s.failed=true;
            }
        }
        static void apply(ggml_tensor * dst,int ith,int nth,void * user) noexcept {
            auto & s=*static_cast<stage *>(user);
            // The CPU executor has a barrier between prepare and apply.
            if (s.failed) {
                if (!ith) std::fill_n(static_cast<float *>(dst->data),width,0.f);
                return;
            }
            ffn_lab::worker(dst,nullptr,ith,nth,s.job.get());
        }
    };
    std::array<stage,2> stages;
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{ggml_init({2u<<20,nullptr,true}),ggml_free};
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    size_t bytes=0;

    stripe_decode(ggml_cgraph * body,layer_probe & probe,const paired_inputs & calibration,const std::atomic<bool> & stop) {
        const int n=ggml_graph_n_nodes(body);
        if (calibration.calibrated!=16 || calibration.filled!=0 || !ctx || n<3 || n>16384) throw std::runtime_error("Grafo CPU non disponibile");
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
            auto order=calibration.orders(selected[found]);
            auto & s=stages[found++];
            s.job=std::make_unique<ffn_lab>(record,stop,order.data(),false);
            bytes+=s.job->stripes.size()*sizeof(event_stripes)+s.job->weight_scale.size()*sizeof(float);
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
    void start(int mode,int threads,ggml_threadpool_t pool,const ggml_cplan & base) {
        if ((mode!=1 && mode!=2) || threads!=5 || !pool)
            throw std::runtime_error("Profilo FFN non valido");
        for (auto & s:stages) {
            s.path=mode+1;
            s.calls=s.silent=0;
            s.failed=false;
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
            if (s.failed || s.calls!=step || s.job->next.load()<ffn_lab::rows)
                throw std::runtime_error("Passaggio FFN incompleto");
    }
};
} // namespace shinkei::lab
