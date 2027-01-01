#pragma once
#include "hybrid.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <sys/resource.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

// One short, cancellable-between-calls triplet. No weights, file or decoder.
namespace shinkei::window_probe {
constexpr int workers=5, steps=12, channels=dim*kv_heads, outputs=dim*heads;
constexpr int orders[][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};

inline int64_t faults() {
    rusage r{};
    return getrusage(RUSAGE_SELF,&r)==0 ? r.ru_majflt : -1;
}

struct graph {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{ggml_init({512u<<10,nullptr,true}),ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> buffer{nullptr,ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> scratch{nullptr,ggml_gallocr_free};
    window_cache cache{};
    ggml_tensor * q,* k,* v,* qn,* kn,* result;
    ggml_cgraph * g;
    ggml_cplan plan;
    std::vector<uint8_t> work;
    // Keep a copy of each result for checks outside the timed interval.
    std::vector<float> rows=std::vector<float>((steps+1)*outputs);

    graph(int capacity,window_path path,ggml_threadpool_t pool) {
        auto * c=ctx.get();
        if (!c) throw std::runtime_error("Contesto attenzione");
        cache=new_cache(c,capacity,path);
        auto input=[&](int heads0) { return ggml_new_tensor_2d(c,GGML_TYPE_F32,dim,heads0); };
        q=input(heads);
        k=input(kv_heads);
        v=input(kv_heads);
        qn=input(1);
        kn=input(1);
        auto type=ggml_backend_cpu_buffer_type();
        buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(c,type));
        if (!buffer) throw std::runtime_error("Memoria cache");
        g=ggml_new_graph_custom(c,128,false);
        result=build_window(c,cache,q,k,v,qn,kn);
        ggml_build_forward_expand(g,result);
        scratch.reset(ggml_gallocr_new(type));
        if (!scratch || !ggml_gallocr_alloc_graph(scratch.get(),g)) throw std::runtime_error("Memoria grafo");
        plan=ggml_graph_plan(g,workers,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
        reset_cache(cache);
        ggml_set_f32(qn,1.f);
        ggml_set_f32(kn,1.f);
    }
    int64_t bytes() const {
        return ggml_backend_buffer_get_size(buffer.get())+ggml_gallocr_get_buffer_size(scratch.get(),0)
                +work.size()+rows.size()*sizeof(float)+(512u<<10);
    }
    void compute(int pos,int i) {
        prepare_token(cache,pos);
        if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("Calcolo attenzione");
        std::memcpy(rows.data()+i*outputs,result->data,outputs*sizeof(float));
    }
};

inline std::array<int64_t,8> sample(int capacity,int start,int order) {
    if ((capacity!=128 && capacity!=512) || start<1 || start>512-steps || order<0 || order>=6)
        throw std::runtime_error("Dimensioni del test non valide");
    auto params=ggml_threadpool_params_default(workers);
    params.poll=1;
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&params),ggml_threadpool_free);
    if (!pool) throw std::runtime_error("Gruppo CPU");
    std::array<std::unique_ptr<graph>,3> m;
    std::array<int64_t,8> out{};
    // Rotate allocation independently of the timed order. Across six
    // permutations each method occupies each allocation position twice.
    for (int slot=0;slot<3;slot++) {
        const int j=(slot+2*(order/2))%3;
        m[j]=std::make_unique<graph>(capacity,window_path(j+1),pool.get());
        out[6]+=m[j]->bytes();
    }
    uint32_t seed=0x9fe5a12du+start;
    auto random=[&]() {
        seed=1664525u*seed+1013904223u;
        return float(int(seed>>21)-1024)/512.f;
    };
    // A logical history shared by all layouts. Unused rows stay at zero.
    for (int t=std::max(0,start-1-capacity);t<start-1;t++) {
        int slot=t%capacity;
        for (int ch=0;ch<channels;ch++) {
            float key=random(),value=random();
            for (int j=0;j<3;j++) {
                auto & c=m[j]->cache;
                static_cast<float *>(c.keys->data)[slot*channels+ch]=key;
                static_cast<float *>(c.values->data)[ch*capacity+slot]=value;
            }
        }
    }
    constexpr int stride=outputs+2*channels;
    std::vector<float> inputs(stride*(steps+1));
    std::generate(inputs.begin(),inputs.end(),random);
    for (int j:orders[order]) {
        auto & a=*m[j];
        auto step=[&](int i) {
            const float * data=inputs.data()+stride*i;
            std::memcpy(a.q->data,data,outputs*sizeof(float));
            std::memcpy(a.k->data,data+outputs,channels*sizeof(float));
            std::memcpy(a.v->data,data+outputs+channels,channels*sizeof(float));
            a.compute(start-1+i,i);
        };
        step(0);
        const auto before=faults();
        const auto begin=std::chrono::steady_clock::now();
        for (int i=1;i<=steps;i++) step(i);
        out[j]=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
        const auto after=faults();
        out[3+j]=before<0 || after<before ? -1 : after-before;
    }
    for (float v:m[0]->rows) if (!std::isfinite(v)) throw std::runtime_error("Valore attenzione non finito");
    for (int j=1;j<=2;j++) {
        if (std::memcmp(m[0]->rows.data(),m[j]->rows.data(),m[0]->rows.size()*sizeof(float)))
            throw std::runtime_error("Uscite attenzione diverse. Confronto scartato");
    }
    out[6]+=inputs.size()*sizeof(float);
    for (int i=0;i<steps;i++) if (use_direct(capacity,start+i)) ++out[7];
    return out;
}
} // namespace shinkei::window_probe
