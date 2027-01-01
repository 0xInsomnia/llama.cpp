// Verify CPU attention independently of the checkpoint, including on ARM64.
#include "hybrid.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace shinkei;
constexpr int channels=dim*kv_heads;
struct fixture {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx{ggml_init({2u<<20,nullptr,true}),ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> persistent{nullptr,ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> scratch{nullptr,ggml_gallocr_free};
    window_cache cache{};
    ggml_tensor * q,* k,* v,* qn,* kn,* result;
    ggml_cgraph * graph;
    ggml_cplan plan;
    std::vector<uint8_t> work;
    fixture(int capacity,window_path path,ggml_threadpool_t pool,int threads) {
        auto * c=ctx.get();
        if (!c) throw std::runtime_error("context");
        cache=new_cache(c,capacity,path);
        auto input=[&](int h) {return ggml_new_tensor_2d(c,GGML_TYPE_F32,dim,h);};
        q=input(heads);
        k=input(kv_heads);
        v=input(kv_heads);
        qn=input(1);
        kn=input(1);
        auto backend=ggml_backend_cpu_buffer_type();
        persistent.reset(ggml_backend_alloc_ctx_tensors_from_buft(c,backend));
        if (!persistent) throw std::runtime_error("persistent");
        graph=ggml_new_graph_custom(c,128,false);
        result=build_window(c,cache,q,k,v,qn,kn);
        ggml_build_forward_expand(graph,result);
        scratch.reset(ggml_gallocr_new(backend));
        if (!scratch || !ggml_gallocr_alloc_graph(scratch.get(),graph)) throw std::runtime_error("alloc");
        plan=ggml_graph_plan(graph,threads,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
        // A partial reset must not clear adjacent positions.
        for (auto * t:{cache.keys,cache.values}) ggml_set_f32(t,1.f);
        reset_cache(cache,5);
        for (int c0=0;c0<channels;c0++) for (int t:{0,4,5,capacity-1})
            if (value(t,c0)!=(t<5?0.f:1.f)) throw std::runtime_error("reset boundary");
        reset_cache(cache);
    }
    float value(int pos,int ch) const {
        const auto * a=static_cast<const float *>(cache.values->data);
        return cache.path==window_path::original ? a[pos*channels+ch] : a[ch*cache.values->ne[0]+pos];
    }
    void step(int pos) {
        std::mt19937 rng(317+pos);
        for (auto * x:{q,k,v,qn,kn}) {
            float * a=static_cast<float *>(x->data);
            for (int j=0;j<ggml_nelements(x);j++)
                a[j]=float(int(rng()%2049)-1024)/512.f;
        }
        if (pos%17==0) ggml_set_zero(q);
        if (pos%37==0) ggml_set_zero(v);
        prepare_token(cache,pos);
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("graph");
    }
    void compare(const fixture & ref,int pos) const {
        int n=int(cache.keys->ne[1]),s=pos%n;
        if (std::memcmp(result->data,ref.result->data,ggml_nbytes(result)))
            throw std::runtime_error("attention mismatch at "+std::to_string(pos));
        if (std::memcmp(static_cast<float *>(cache.keys->data)+s*channels,
                        static_cast<float *>(ref.cache.keys->data)+s*channels,channels*sizeof(float)))
            throw std::runtime_error("key mismatch");
        for (int i=0;i<channels;i++) if (value(s,i)!=ref.value(s,i)) throw std::runtime_error("value mismatch");
    }
};
void test(int capacity,int threads) {
    auto params=ggml_threadpool_params_default(threads);
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&params),ggml_threadpool_free);
    if (!pool) throw std::runtime_error("pool");
    fixture a(capacity,window_path::original,pool.get(),threads);
    fixture b(capacity,window_path::direct,pool.get(),threads);
    fixture c(capacity,window_path::prefix,pool.get(),threads);
    fixture d(capacity,window_path::adaptive,pool.get(),threads);
    std::vector<int> cases;
    // The local ring runs consecutively for two wraps. For the larger
    // windows deterministic zero history fills the gaps between edge cases.
    if (capacity==window) for (int i=0;i<260;i++) cases.push_back(i);
    else {
        cases={0,1,7,31,32,63,64,126,127,128};
        for (int i=256;i<capacity;i+=128) {
            cases.push_back(i-1);
            cases.push_back(i);
        }
        cases.push_back(capacity-1);
        for (int delta:{-1,0,1}) cases.push_back(3*capacity/4+delta);
        std::sort(cases.begin(),cases.end());
        cases.erase(std::unique(cases.begin(),cases.end()),cases.end());
    }
    for (int pos:cases) {
        for (auto * f:{&a,&b,&c,&d}) f->step(pos);
        b.compare(a,pos);
        c.compare(a,pos);
        d.compare(a,pos);
        const auto expected=pos>=3*capacity/4 ? GGML_OP_MUL_MAT : GGML_OP_CUSTOM;
        auto * output=d.result->src[0];
        if (output->op!=expected || output->src[1]->src[0]->op!=expected)
            throw std::runtime_error("variant routing");
    }
    for (auto * f:{&a,&b,&c,&d}) {
        reset_cache(f->cache,cases.back()+1);
        for (int i=0;i<channels;i++) for (int t=0;t<capacity;t++)
            if (f->value(t,i)!=0.f) throw std::runtime_error("stale value");
        f->step(0);
    }
    b.compare(a,0);
    c.compare(a,0);
    d.compare(a,0);
    if (d.result->src[0]->op!=GGML_OP_CUSTOM) throw std::runtime_error("reset routing");
    std::printf("PASS capacity=%d threads=%d positions=%zu\n",capacity,threads,cases.size()+1);
}
}
int main() try {
    for (int threads:{1,5}) for (int cap:{128,137,512,1024,1536}) test(cap,threads);
    return 0;
} catch (const std::exception & x) {
    std::fprintf(stderr,"%s\n",x.what());
    return 1;
}
