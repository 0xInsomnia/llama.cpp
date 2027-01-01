#pragma once
#include "gate-events.h"
#include <sys/resource.h>
#include <chrono>
#include <functional>
#include <memory>

namespace shinkei::lab {

// Take four columns of a real Q4 prompt block. Replay only the up
// projection, with exactly the same activation and SiLU gate in F and G.
// No GGUF pointers or text survive the isolated CPU benchmark.
struct gate_sample {
    static constexpr int positions=4, batch_size=8, depth=gate_events::count;
    static constexpr int fields=5;
    using report=std::array<int64_t,positions*fields>;
    using clock=std::chrono::steady_clock;
    struct inputs {
        std::array<float,width*positions> x;
        std::array<float,intermediate*positions> gate;
        float marker=0;
        int captured=0;
        static void copy(ggml_tensor * dst,int ith,int,void * user) noexcept {
            if (ith) return;
            auto & a=*static_cast<inputs *>(user);
            constexpr int first=batch_size-positions;
            std::memcpy(a.x.data(),static_cast<const float *>(dst->src[0]->data)+first*width,sizeof(a.x));
            std::memcpy(a.gate.data(),static_cast<const float *>(dst->src[1]->data)+first*intermediate,sizeof(a.gate));
            ++a.captured;
        }
    };
    struct pair {
        ggml_tensor * x=nullptr,*gate=nullptr;
        gate_events::stage event;
        std::array<float,intermediate> dense,conditional;
    };
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{ggml_init({4u<<20,nullptr,true}),ggml_free};
    std::unique_ptr<inputs[]> columns=std::make_unique<inputs[]>(depth);
    std::unique_ptr<pair[]> test=std::make_unique<pair[]>(depth);
    ggml_cgraph * capture=nullptr;
    ggml_cgraph * graphs[2]{};
    explicit gate_sample(ggml_cgraph * wide,const gate_events & live) {
        if (!ctx || !wide) throw std::runtime_error("Memoria per il campione FFN insufficiente");
        auto * c=ctx.get();
        int n=ggml_graph_n_nodes(wide),l=0;
        capture=ggml_new_graph_custom(c,n+depth+1,false);
        for (auto & g:graphs) g=ggml_new_graph_custom(c,depth+1,false);
        auto block=[](ggml_tensor * t,int rows) {
            return t && t->data && t->type==GGML_TYPE_F32 && t->ne[0]==rows &&
                t->ne[1]==batch_size && ggml_nelements(t)==rows*batch_size && ggml_is_contiguous(t);
        };
        for (int i=0;i<n;++i) {
            auto * op=ggml_graph_node(wide,i);
            if (op->op==GGML_OP_MUL_MAT && std::strstr(op->src[0]->name,".mlp.up_proj.weight")) {
                auto * mul=i+1<n ? ggml_graph_node(wide,i+1) : nullptr;
                auto * act=mul ? mul->src[0] : nullptr;
                if (l>=depth || op->src[0]!=live.stages[l].weights || !block(op->src[1],width) ||
                    !block(mul,intermediate) || mul->op!=GGML_OP_MUL || mul->src[1]!=op ||
                    !block(act,intermediate) || act->op!=GGML_OP_UNARY ||
                    ggml_get_unary_op(act)!=GGML_UNARY_OP_SILU)
                    throw std::runtime_error("Formato del campione FFN inatteso");
                int prev=i-1;
                while (prev>=0 && ggml_graph_node(wide,prev)!=act) --prev;
                if (prev<0) throw std::runtime_error("Ordine dei dati FFN inatteso");
                ggml_tensor * args[]={op->src[1],act};
                auto * tap=ggml_custom_4d(c,GGML_TYPE_F32,1,1,1,1,args,2,inputs::copy,1,&columns[l]);
                tap->data=&columns[l].marker;
                tap->flags|=GGML_TENSOR_FLAG_COMPUTE;
                ggml_graph_add_node(capture,tap);
                auto & p=test[l];
                p.x=ggml_new_tensor_1d(c,GGML_TYPE_F32,width);
                p.gate=ggml_new_tensor_1d(c,GGML_TYPE_F32,intermediate);
                p.event.weights=live.stages[l].weights;
                p.event.threshold=live.stages[l].threshold;
                auto * a=ggml_mul_mat(c,p.event.weights,p.x);
                ggml_tensor * operands[]={p.x,p.gate};
                auto * b=ggml_custom_4d(c,GGML_TYPE_F32,intermediate,1,1,1,operands,2,
                                         gate_events::stage::fire,GGML_N_TASKS_MAX,&p.event);
                a->data=p.dense.data();
                b->data=p.conditional.data();
                a->flags|=GGML_TENSOR_FLAG_COMPUTE;
                b->flags|=GGML_TENSOR_FLAG_COMPUTE;
                ggml_graph_add_node(graphs[0],a);
                ggml_graph_add_node(graphs[1],b);
                ++l;
            }
            ggml_graph_add_node(capture,op);
        }
        if (l!=depth) throw std::runtime_error("Campione FFN incompleto");
    }
    static int64_t faults() {
        struct rusage u{};
        return getrusage(RUSAGE_SELF,&u)==0 ? u.ru_majflt : -1;
    }
    report run(ggml_threadpool_t pool,const ggml_cplan & base,const std::function<bool(int)> & next) {
        report data{};
        ggml_cplan plans[2];
        std::vector<uint8_t> work[2];
        for (int m=0;m<2;++m) {
            auto & plan=plans[m];
            plan=ggml_graph_plan(graphs[m],5,pool);
            work[m].resize(plan.work_size);
            plan.work_data=work[m].data();
            plan.abort_callback=base.abort_callback;
            plan.abort_callback_data=base.abort_callback_data;
        }
        // One untimed warm-up in each mode. The same 36 matrices are
        // traversed in layer order on every pass, including the warm-up.
        for (int i=-1;i<positions;++i) {
            if (!next(i+1)) throw std::runtime_error("Misura FFN interrotta");
            int col=i<0 ? 0 : i;
            for (int l=0;l<depth;l++) {
                auto & p=test[l];
                if (columns[l].captured!=1) throw std::runtime_error("Ingresso FFN mancante");
                p.x->data=columns[l].x.data()+col*width;
                p.gate->data=columns[l].gate.data()+col*intermediate;
                p.event.next=0;
                p.event.skipped=0;
                p.event.calls=0;
            }
            auto * values=data.data()+col*fields;
            auto before=faults();
            for (int j=0;j<2;++j) {
                int m=(i==1 || i==2) ? 1-j : j;
                auto start=clock::now();
                if (ggml_graph_compute(graphs[m],&plans[m])!=GGML_STATUS_SUCCESS)
                    throw std::runtime_error("Misura FFN interrotta");
                values[m]=std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now()-start).count();
            }
            auto after=faults();
            values[2]=before<0 || after<before ? -1 : after-before;
            double dropped=0,energy=0;
            int omitted=0;
            for (int l=0;l<depth;l++) {
                auto & p=test[l];
                auto * g=static_cast<const float *>(p.gate->data);
                int silent=0;
                for (int k=0;k<intermediate;++k) {
                    bool skip=std::abs(g[k])<p.event.threshold;
                    float target=skip ? 0.f : p.dense[k];
                    if (!std::isfinite(g[k]) || !std::isfinite(p.dense[k]) || p.conditional[k]!=target)
                        throw std::runtime_error("Riga FFN incoerente con la soglia");
                    double v=double(g[k])*p.dense[k];
                    energy+=v*v;
                    if (skip) { dropped+=v*v; ++silent; }
                }
                if (p.event.calls!=1 || p.event.skipped!=silent)
                    throw std::runtime_error("Conteggio degli impulsi incoerente");
                omitted+=silent;
            }
            if (!(energy>0)) throw std::runtime_error("Campione nullo");
            values[3]=omitted;
            values[4]=std::llround(1000000.0*std::sqrt(dropped/energy));
        }
        return data;
    }
};
} // namespace shinkei::lab
