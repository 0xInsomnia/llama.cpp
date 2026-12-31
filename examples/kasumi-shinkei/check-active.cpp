#include "sse-ggml.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

// Compare the actual GGML graph against the old gather/GDN/scatter graph.
// No input preparation, checks or pool creation in timed sections.
namespace {
struct fixture {
    using ctx_ptr=std::unique_ptr<ggml_context,decltype(&ggml_free)>;
    ctx_ptr ctx{ggml_init({1u<<20,nullptr,true}),ggml_free};
    std::unique_ptr<ggml_backend_buffer,decltype(&ggml_backend_buffer_free)> persistent{nullptr,ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> scratch{nullptr,ggml_gallocr_free};
    ggml_cgraph * graph;
    ggml_cplan plan;
    std::vector<uint8_t> work;
    shinkei::inputs inputs;
    shinkei::result result;
    fixture(bool direct,int threads,ggml_threadpool_t pool) {
        auto tensor=[&](int a,int b=1,int c=1,int d=1) {
            return ggml_new_tensor_4d(ctx.get(),GGML_TYPE_F32,a,b,c,d);
        };
        inputs={tensor(128,32,2),tensor(128,32,2),tensor(128,32),tensor(32,2),
                tensor(32,2),tensor(4),tensor(128,128,32,5)};
        auto type=ggml_backend_cpu_buffer_type();
        persistent.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(),type));
        if (!persistent) throw std::runtime_error("persistent allocation failed");
        ggml_set_zero(inputs.state);
        result=shinkei::build_step(ctx.get(),inputs,direct);
        ggml_set_output(result.output);
        ggml_set_output(result.banks);
        graph=ggml_new_graph_custom(ctx.get(),256,false);
        ggml_build_forward_expand(graph,result.updated);
        ggml_build_forward_expand(graph,result.output);
        scratch.reset(ggml_gallocr_new(type));
        if (!scratch || !ggml_gallocr_alloc_graph(scratch.get(),graph)) throw std::runtime_error("graph allocation failed");
        plan=ggml_graph_plan(graph,threads,pool);
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
    void fill(int t) {
        std::mt19937 rng(12345+t);
        std::uniform_real_distribution<float> d(-1,1);
        for (auto * x:{inputs.q,inputs.k,inputs.v,inputs.g,inputs.beta,inputs.logits}) {
            float * a=static_cast<float *>(x->data);
            for (int j=0;j<ggml_nelements(x);j++) {
                float v=d(rng);
                a[j]=x==inputs.g ? -std::abs(v) : x==inputs.beta ? std::abs(v) : v;
            }
        }
        if (t%13==0) ggml_set_zero(inputs.logits);
        if (t%19==0) ggml_set_zero(inputs.q);
        if (t%29==0) ggml_set_zero(inputs.k);
    }
    double run() {
        auto start=std::chrono::steady_clock::now();
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("graph failed");
        return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    }
};
void same(ggml_tensor * a,ggml_tensor * b) {
    if (ggml_nbytes(a)!=ggml_nbytes(b) || std::memcmp(a->data,b->data,ggml_nbytes(a)))
        throw std::runtime_error("active bank mismatch");
}
double median(std::vector<double> x) {
    std::sort(x.begin(),x.end());
    return (x[(x.size()-1)/2]+x[x.size()/2])*.5;
}
void check(int n) {
    auto params=ggml_threadpool_params_default(n);
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&params),ggml_threadpool_free);
    if (!pool) throw std::runtime_error("missing thread pool");
    fixture a(false,n,pool.get()), b(true,n,pool.get());
    std::vector<double> old,now,ratios;
    for (int i=0;i<68;i++) {
        a.fill(i); b.fill(i);
        double x,y;
        if (i%4==0 || i%4==3) { x=a.run(); y=b.run(); }
        else { y=b.run(); x=a.run(); }
        same(a.result.banks,b.result.banks);
        same(a.result.output,b.result.output);
        same(a.inputs.state,b.inputs.state);
        if (i>=4) { old.push_back(x); now.push_back(y); ratios.push_back(y/x); }
    }
    std::printf("PASS threads=%d steps=68 packed=%.1f us direct=%.1f us median paired delta=%+.2f%%\n",
            n,median(old),median(now),100*(median(ratios)-1));
}
}
int main() {
    ggml_cpu_init();
    for (int n:{1,4,5,6}) check(n);
}
