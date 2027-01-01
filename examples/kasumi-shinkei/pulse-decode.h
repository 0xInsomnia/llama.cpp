#pragma once
#include "ffn-lab.h"

namespace shinkei::lab {

// Single token after T1. Signed INT8 durations are the exact integrated
// form of the linear onset code. The comparison path uses the same pack,
// scales and dot products but visits every group, including silent ones.
struct pulse_decode {
    static constexpr int groups=intermediate/4;
    static constexpr int first_layer=2; // zero based
    static constexpr uint8_t order_data[]={
#include "pulse-order.inc"
    };
    static_assert(sizeof(order_data)==2*intermediate);

    struct stage {
        layer_probe::record record{};
        std::unique_ptr<ffn_lab> job;
        int calls=0,skipped=0;
        bool sparse=false,failed=false;
        float marker=0;

        void bind(ggml_tensor * op,int index,const std::atomic<bool> & stop) {
            record.weight=op->src[0];
            record.input=op->src[1];
            auto * w=record.weight;
            auto * x=record.input;
            if (!x || !x->data || !w || !w->data || !op->data ||
                w->type!=GGML_TYPE_Q6_K || w->ne[0]!=intermediate || w->ne[1]!=width ||
                ggml_nelements(w)!=int64_t(width)*intermediate || !ggml_is_contiguous(w) ||
                x->op!=GGML_OP_MUL || x->type!=GGML_TYPE_F32 || ggml_nelements(x)!=intermediate ||
                !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || ggml_nelements(op)!=width ||
                op->type!=GGML_TYPE_F32 || !(op->flags&GGML_TENSOR_FLAG_COMPUTE))
                throw std::runtime_error("Formato FFN a impulsi inatteso");
            std::array<ffn_lab::order,ffn_lab::parts> permutation;
            for (int b=0;b<ffn_lab::parts;b++) {
                bool used[tile]={};
                for (int i=0;i<tile;i++) {
                    int k=order_data[index*intermediate+b*tile+i];
                    if (k>=tile || used[k]) throw std::runtime_error("Ordine impulsi non valido");
                    used[k]=true;
                    permutation[b][i]=uint8_t(k);
                }
            }
            job=std::make_unique<ffn_lab>(record,stop,permutation.data(),false);
            job->suffix=false; // use indexed groups only with at least four silent quartets
        }
        static void prepare(ggml_tensor * dst,int ith,int,void * user) noexcept {
            if (ith) return;
            auto & s=*static_cast<stage *>(user);
            try {
                s.job->prepare_input(static_cast<const float *>(dst->src[0]->data),s.sparse ? 3 : 2);
                for (const auto & l:s.job->lists) s.skipped+=event_list::groups-l.count;
                ++s.calls;
            } catch (...) { s.failed=true; }
        }
        static void apply(ggml_tensor * dst,int ith,int nth,void * user) noexcept {
            auto & s=*static_cast<stage *>(user);
            if (!s.failed) ffn_lab::worker(dst,nullptr,ith,nth,s.job.get());
            else std::fill_n(static_cast<float *>(dst->data)+width*ith/nth,
                             width*(ith+1)/nth-width*ith/nth,0.f);
        }
    };
    std::array<stage,2> stages{};
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    const bool sparse;
    pulse_decode(const pulse_decode &)=delete;
    // Keep all original destinations and lifetimes. No allocator is run
    // on this schedule. Every op except the two FFN projections is shared.
    pulse_decode(ggml_context * ctx,ggml_cgraph * body,ggml_context * tensors,
                 const std::atomic<bool> & stop,bool skip):sparse(skip) {
        const int n=ggml_graph_n_nodes(body);
        graph=ggml_new_graph_custom(ctx,n+3,false);
        ggml_tensor * targets[2]{};
        for (int j=0;j<2;j++) {
            auto name="model.layers."+std::to_string(j+first_layer)+".mlp.down_proj.weight";
            targets[j]=ggml_get_tensor(tensors,name.c_str());
            if (!targets[j]) throw std::runtime_error("Pesi impulsi mancanti");
        }
        int found=0;
        for (int i=0;i<n;i++) {
            auto * op=ggml_graph_node(body,i);
            if (found==2 || op->op!=GGML_OP_MUL_MAT || op->src[0]!=targets[found]) {
                ggml_graph_add_node(graph,op);
                continue;
            }
            auto & s=stages[found];
            s.sparse=skip;
            s.bind(op,found,stop);
            ++found;
            auto add=[&](ggml_custom_op_t fn,ggml_tensor * src,int count,void * out) {
                auto * node=ggml_custom_4d(ctx,GGML_TYPE_F32,count,1,1,1,&src,1,
                                         fn,GGML_N_TASKS_MAX,&s);
                node->data=out;
                node->flags|=GGML_TENSOR_FLAG_COMPUTE;
                ggml_graph_add_node(graph,node);
                return node;
            };
            auto * ready=add(stage::prepare,s.record.input,1,&s.marker);
            add(stage::apply,ready,width,op->data);
        }
        if (found!=2) throw std::runtime_error("Grafo impulsi incompatibile");
    }
    void reset() {
        for (auto & s:stages) {
            s.calls=s.skipped=0;
            s.failed=false;
        }
    }
    void replan(int threads,ggml_threadpool_t pool,const ggml_cplan & base) {
        plan=ggml_graph_plan(graph,threads,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
        plan.abort_callback=base.abort_callback;
        plan.abort_callback_data=base.abort_callback_data;
    }
    void compute(int step) {
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("Calcolo impulsi interrotto");
        for (const auto & s:stages)
            if (s.failed || s.calls!=step || s.job->stop.load(std::memory_order_relaxed))
                throw std::runtime_error("Calcolo impulsi incompleto");
    }
};
} // namespace shinkei::lab
