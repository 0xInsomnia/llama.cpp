// Use the APK's GGML CPU objects. Compare real weight rows with deterministic
// inputs in different column groupings. This is a parity test, not a timer.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <map>

int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-prompt-matrices think.gguf");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    weights w(fd);
    close(fd);
    ggml_cpu_init();
    auto params=ggml_threadpool_params_default(1);
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&params),ggml_threadpool_free);
    if (!pool) throw std::runtime_error("pool");
    std::map<ggml_type,int> counts;
    int matrices=0,values=0;
    uint32_t seed=53;
    for (auto * t=ggml_get_first_tensor(w.tensors.get());t;t=ggml_get_next_tensor(w.tensors.get(),t)) {
        if (t->ne[1]<2 || std::strncmp(t->name,"model.layers.",13)) continue;
        const int n=int(t->ne[0]), rows=std::min(4,int(t->ne[1]));
        arena ctx{ggml_init({2u<<20,nullptr,false}),ggml_free};
        if (!ctx) throw std::runtime_error("context");
        auto * a=ggml_view_2d(ctx.get(),t,n,rows,t->nb[1],0);
        std::vector<float> inputs(n*8),reference(rows*8);
        for (auto & x:inputs) {
            seed=1664525u*seed+1013904223u;
            x=float(int(seed>>16)-32768)/8192.f;
        }
        for (int cols:{1,2,4,8}) {
            auto * x=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_F32,n,cols);
            auto * y=ggml_mul_mat(ctx.get(),a,x);
            auto * g=ggml_new_graph_custom(ctx.get(),16,false);
            ggml_build_forward_expand(g,y);
            auto plan=ggml_graph_plan(g,1,pool.get());
#if defined(__x86_64__) || defined(__i386__)
            if (cols==8) plan.use_ref=true;
#endif
            std::vector<uint8_t> work(plan.work_size);
            plan.work_data=work.data();
            for (int start=0;start<8;start+=cols) {
                std::memcpy(x->data,inputs.data()+start*n,ggml_nbytes(x));
                if (ggml_graph_compute(g,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("mul_mat");
                auto * expected=reference.data()+start*rows;
                if (cols==1) std::memcpy(expected,y->data,ggml_nbytes(y));
                else if (std::memcmp(expected,y->data,ggml_nbytes(y))) throw std::runtime_error(t->name);
                else values+=cols*rows;
            }
        }
        for (float x:reference) if (!std::isfinite(x)) throw std::runtime_error(t->name);
        ++counts[t->type];
        ++matrices;
    }
    if (!matrices) throw std::runtime_error("no weights checked");
    for (auto & kv:counts) std::printf("%s %d\n",ggml_type_name(kv.first),kv.second);
    std::printf("PASS matrices=%d compared_values=%d\n",matrices,values);
} catch (const std::exception & x) {
    std::fprintf(stderr,"%s\n",x.what());
    return 1;
}
