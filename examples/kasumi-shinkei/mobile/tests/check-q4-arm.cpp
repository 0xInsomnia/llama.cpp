// Link with --wrap=ggml_vec_dot_q4_K_q8_K and the exact Android GGML libraries.
#define SHINKEI_JNI
#include "../../decode.cpp"

extern "C" {
typedef void dot_fn(int,float *,size_t,const void *,size_t,const void *,size_t,int);
dot_fn __real_ggml_vec_dot_q4_K_q8_K;
dot_fn __wrap_ggml_vec_dot_q4_K_q8_K;
}
int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-q4-arm think.gguf");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    weights w(fd);
    close(fd);
    ggml_cpu_init();
    const auto type=GGML_TYPE_Q4_K;
    const auto dot=ggml_get_type_traits_cpu(type)->vec_dot;
    if (dot!=__wrap_ggml_vec_dot_q4_K_q8_K) throw std::runtime_error("wrapper not active");
    auto quant=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    auto unpack=ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
    ggml_quantize_init(type);
    uint32_t seed=51;
    auto sample=[&]() {
        seed=1664525u*seed+1013904223u;
        return float(int(seed>>16)-32768)/8192.f;
    };
    int original=0,converted=0,compared=0,masked=0,omitted=0;
    for (auto * t=ggml_get_first_tensor(w.tensors.get());t;t=ggml_get_next_tensor(w.tensors.get(),t)) {
        if (!std::strcmp(t->name,"model.embeddings.weight")) continue;
        if (t->type!=type && t->type!=GGML_TYPE_Q6_K) continue;
        const int n=int(t->ne[0]), rows=16;
        const size_t stride=ggml_row_size(type,n);
        std::vector<float> x(n),floats(rows*n);
        std::vector<uint8_t> codes(rows*stride),a(ggml_row_size(GGML_TYPE_Q8_K,n));
        if (t->type==type) {
            std::memcpy(codes.data(),t->data,codes.size());
            original++;
        } else {
            unpack(t->data,floats.data(),rows*n);
            if (ggml_quantize_chunk(type,floats.data(),codes.data(),0,rows,n,nullptr)!=codes.size())
                throw std::runtime_error("size");
            converted++;
        }
        for (int k=0;k<8;k++) {
            for (int j=0;j<n;j++)
                x[j]=k==0 ? 0.f : k==1 ? (j%2 ? 1.f : -1.f) :
                    k==2 ? (j%128 ? 0.f : sample()) : sample()*float(1<<k);
            quant(x.data(),a.data(),n);
            for (int j=0;j<rows;j++) {
                auto * row=codes.data()+j*stride;
                float ref,got;
                __real_ggml_vec_dot_q4_K_q8_K(n,&ref,0,row,0,a.data(),0,1);
                dot(n,&got,0,row,0,a.data(),0,1);
                if (!std::isfinite(got) || std::memcmp(&got,&ref,sizeof(ref))) {
                    std::fprintf(stderr,"%s %d %d %a %a\n",t->name,k,j,double(got),double(ref));
                    throw std::runtime_error("reference mismatch");
                }
                compared++;
            }
        }
        if (!std::strstr(t->name,".mlp.up_proj.weight")) continue;
        lab::gate_events::stage s;
        s.weights=t;
        s.threshold=lab::gate_events::cutoff[masked/intermediate];
        std::vector<float> g(intermediate),out(intermediate,NAN);
        for (int j=0;j<intermediate;j++) g[j]=(j%5-2)*s.threshold;
        ggml_tensor input{},gate{},dst{};
        input.data=x.data();gate.data=g.data();dst.data=out.data();
        dst.src[0]=&input;dst.src[1]=&gate;
        lab::gate_events::stage::fire(&dst,0,1,&s);
        int silent=0;
        for (int j=0;j<intermediate;j++) {
            float ref=0.f;
            if (std::abs(g[j])<s.threshold) ++silent;
            else __real_ggml_vec_dot_q4_K_q8_K(n,&ref,0,static_cast<uint8_t *>(t->data)+j*stride,0,a.data(),0,1);
            if (std::memcmp(&ref,&out[j],sizeof(ref))) throw std::runtime_error("gate output");
            masked++;
        }
        if (s.skipped.load()!=silent) throw std::runtime_error("gate counts");
        omitted+=silent;
    }
    if (original!=258 || converted!=99 || masked!=36*intermediate) throw std::runtime_error("inventory");
    std::printf("PASS Q4_K=%d converted=%d dots=%d gate rows=%d omitted=%d\n",
                original,converted,compared,masked,omitted);
} catch (const std::exception & x) {
    std::fprintf(stderr,"%s\n",x.what());
    return 1;
}
