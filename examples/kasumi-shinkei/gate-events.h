#pragma once
#include "hybrid.h"
#include "ggml-cpu.h"
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace shinkei::lab {

// A gate pulse authorizes one complete Q4_K up row. A subthreshold
// channel becomes zero before the SwiGLU product. No state persists
// between tokens. The FFN down projection remains dense.
struct gate_events {
    static constexpr int count=36;
    static constexpr float cutoff[]={
#include "gate-cutoffs.inc"
    };
    static_assert(std::size(cutoff)==count);
    struct alignas(64) stage {
        ggml_tensor * weights=nullptr;
        float threshold=0;
        std::atomic<int> next{0}, skipped{0};
        int calls=0;
        static void fire(ggml_tensor * dst,int ith,int,void * user) noexcept {
            auto & s=*static_cast<stage *>(user);
            if (!ith) ++s.calls;
            const auto * a=static_cast<const float *>(dst->src[0]->data);
            const auto * gate=static_cast<const float *>(dst->src[1]->data);
            const auto * w=static_cast<const uint8_t *>(s.weights->data);
            const auto stride=s.weights->nb[1];
            auto * out=static_cast<float *>(dst->data);
            auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot;
            alignas(64) uint8_t q[2*width]{};
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(a,q,width);
            // Share the remaining work across heterogeneous cores. A
            // worker owns an entire tile, including stores of silent rows.
            constexpr int tile=64;
            static_assert(intermediate%tile==0);
            int silent=0;
            for (;;) {
                int row=s.next.fetch_add(tile,std::memory_order_relaxed);
                if (row>=intermediate) break;
                for (int j=row;j<row+tile;j++) {
                    if (std::abs(gate[j])<s.threshold) {
                        out[j]=0.f;
                        ++silent;
                    } else dot(width,out+j,0,w+j*stride,0,q,0,1);
                }
            }
            s.skipped.fetch_add(silent,std::memory_order_relaxed);
        }
    };
    std::array<stage,count> stages{};
    ggml_cgraph * graph;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    int steps=0;
    int64_t omitted=0;
    gate_events(ggml_context * ctx,ggml_cgraph * body,ggml_context * weights) {
        const int n=ggml_graph_n_nodes(body);
        graph=ggml_new_graph_custom(ctx,n+1,false);
        const auto * traits=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
        if (!traits->vec_dot || traits->vec_dot_type!=GGML_TYPE_Q8_K ||
            !ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float ||
            ggml_row_size(GGML_TYPE_Q8_K,width)>2*width)
            throw std::runtime_error("Prodotto Q4_K non disponibile");
        auto vector=[](ggml_tensor * t,int size) {
            return t && t->data && t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
                t->ne[0]==size && ggml_nelements(t)==size;
        };
        int found=0;
        for (int i=0;i<n;i++) {
            auto * up=ggml_graph_node(body,i);
            if (up->op!=GGML_OP_MUL_MAT || !std::strstr(up->src[0]->name,".mlp.up_proj.weight")) {
                ggml_graph_add_node(graph,up);
                continue;
            }
            auto * w=up->src[0];
            auto * product=i+1<n ? ggml_graph_node(body,i+1) : nullptr;
            auto * gate=product ? product->src[0] : nullptr;
            auto name="model.layers."+std::to_string(found)+".mlp.up_proj.weight";
            if (found>=count || w!=ggml_get_tensor(weights,name.c_str()) || !w->data ||
                w->type!=GGML_TYPE_Q4_K || w->ne[0]!=width || w->ne[1]!=intermediate ||
                !ggml_is_contiguous(w) || !vector(up->src[1],width) || !vector(up,intermediate) ||
                !vector(product,intermediate) || product->op!=GGML_OP_MUL || product->src[1]!=up ||
                !vector(gate,intermediate) || gate->op!=GGML_OP_UNARY ||
                ggml_get_unary_op(gate)!=GGML_UNARY_OP_SILU || up->data==gate->data ||
                up->data==up->src[1]->data)
                throw std::runtime_error("Formato del livello FFN inatteso");
            int j=i-1;
            while (j>=0 && ggml_graph_node(body,j)!=gate) --j;
            if (j<0) throw std::runtime_error("Ordine della soglia FFN inatteso");
            auto & s=stages[found];
            s.threshold=cutoff[found++];
            s.weights=w;
            ggml_tensor * args[]={up->src[1],gate};
            auto * node=ggml_custom_4d(ctx,GGML_TYPE_F32,intermediate,1,1,1,args,2,
                                      stage::fire,GGML_N_TASKS_MAX,&s);
            node->data=up->data;
            node->flags|=GGML_TENSOR_FLAG_COMPUTE;
            ggml_graph_add_node(graph,node);
        }
        if (found!=count) throw std::runtime_error("Livelli FFN mancanti");
    }
    void reset() {
        steps=0;
        omitted=0;
        for (auto & s:stages) {
            s.calls=0;
            s.skipped.store(0,std::memory_order_relaxed);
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
        for (auto & s:stages) s.next.store(0,std::memory_order_relaxed);
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("Calcolo a soglia interrotto");
        steps=step;
        omitted=0;
        for (const auto & s:stages) {
            if (s.calls!=step || s.next.load(std::memory_order_relaxed)<intermediate)
                throw std::runtime_error("Calcolo a soglia incompleto");
            omitted+=s.skipped.load(std::memory_order_relaxed);
        }
    }
};
} // namespace shinkei::lab
