// Host-only replay. A cached sum is an integer dot product, never a
// previously scaled float. Every step applies the current activation scale.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <fstream>
#include "host-int8.h"
namespace {
void replay(engine & e,int layer,const std::vector<input_row> & data,int threads) {
    std::array<event_history,parts> history{};
    orders perm;
    for (int b=0;b<parts;b++) {
        for (int i=0;i<16;i++) {
            vector128 v;
            encode(data[i].data()+b*tile,v);
            history[b].add(v);
        }
        perm[b]=history[b].order();
    }
    ffn_lab w(e.probe->records.at(layer-1),e.interrupted,perm.data());
    job j(w);
    auto params=ggml_threadpool_params_default(threads);
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool(ggml_threadpool_new(&params),ggml_threadpool_free);
    arena ctx(ggml_init({2u<<20,nullptr,false}),ggml_free);
    if (!ctx || !pool) throw std::runtime_error("resources");
    auto * shape=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,width);
    auto * dst=ggml_map_custom1(ctx.get(),shape,job::run,GGML_N_TASKS_MAX,&j);
    auto * graph=ggml_new_graph_custom(ctx.get(),8,false);
    ggml_build_forward_expand(graph,dst);
    auto plan=ggml_graph_plan(graph,threads,pool.get());
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data=work.data();
    for (int round=0;round<2*count;round++) for (size_t s=16;s<data.size();s+=32) {
        for (auto & st:j.states) st.valid=false;
        for (int t=0;t<32;t++) {
            std::array<output_row,count> answers;
            std::array<long long,count> ns{};
            std::array<int,count> omit{},updates{};
            // Warm the same grouped matrix before each sequence of five.
            // A balanced Latin square and its reverse distribute each
            // within-sequence ordered pair equally across ten rounds.
            j.prepare(all,data[s+t]);
            if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("prime");
            constexpr int sequence[count]={0,1,4,2,3};
            for (int i=0;i<count;i++) {
                int m=(sequence[round<count ? i : count-1-i]+t+round)%count;
                auto start=timer::now();
                j.prepare(m,data[s+t]);
                if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("compute");
                ns[m]=std::chrono::duration_cast<std::chrono::nanoseconds>(timer::now()-start).count();
                omit[m]=j.omitted;
                updates[m]=j.updates;
                std::memcpy(answers[m].data(),dst->data,sizeof(output_row));
            }
            for (float v:answers[row_major]) if (!std::isfinite(v)) throw std::runtime_error("nonfinite");
            for (int m=1;m<count;m++) if (std::memcmp(answers[m].data(),answers[row_major].data(),sizeof(output_row)))
                throw std::runtime_error("INT8 mismatch, mode "+std::to_string(m));
            if (!t) continue;
            std::cout<<layer<<','<<round<<','<<1+(s-16)/32<<','<<t+1;
            for (auto v:ns) std::cout<<','<<v;
            for (int m=zeros;m<count;m++) std::cout<<','<<omit[m];
            std::cout<<','<<updates[delta]<<','<<updates[hybrid]<<'\n';
        }
        std::cout.flush();
    }
}
}
int main(int argc,char ** argv) try {
    if (argc!=4) throw std::runtime_error("usage: check-temporal MODEL.gguf capture.bin THREADS");
    int n=std::stoi(argv[3]);
    if (n<1 || n>20) throw std::runtime_error("threads");
    std::ifstream in(argv[2],std::ios::binary|std::ios::ate);
    auto bytes=std::streamoff(in.tellg());
    constexpr int stride=sizeof(input_row)*4;
    if (bytes<48*stride || bytes%stride || (bytes/stride-16)%32 || bytes>512*1024*1024) throw std::runtime_error("capture length");
    in.seekg(0);
    std::array<std::vector<input_row>,4> rows_by_layer;
    for (int i=0;i<bytes/stride;i++) for (auto & d:rows_by_layer) {
        d.emplace_back();
        if (!in.read(reinterpret_cast<char *>(d.back().data()),sizeof(input_row))) throw std::runtime_error("capture");
    }
    auto close=[](FILE * f){ std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    engine e(fileno(f.get()),n,512,false,true);
    std::cout<<"layer,round,sample,token,dense,all,zeros,delta,hybrid,skip_z,skip_d,skip_h,delta_blocks,hybrid_blocks\n";
    for (int i=0;i<4;i++) replay(e,depths[i],rows_by_layer[i],n);
    std::cerr<<"PASS: every projection bit-identical to row-major INT8\n";
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
