// Host-only replay. A cached sum is an integer dot product, never a
// previously scaled float. Every step applies the current activation scale.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <fstream>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif
namespace {
using namespace shinkei::lab;
constexpr int parts=ffn_lab::parts, rows=ffn_lab::rows;
constexpr int depths[]={3,4,18,36};
enum method { row_major, all, zeros, delta, hybrid, count };
using input_row=std::array<float,intermediate>;
using output_row=std::array<float,width>;
using orders=std::array<ffn_lab::order,parts>;
struct state {
    std::array<vector128,parts> previous{};
    std::vector<integers> cache;
    bool valid=false;
};
struct job {
    ffn_lab & weights;
    std::array<state,count> states;
    std::array<event_list,parts> lists{};
    std::array<vector128,parts> raw;
    std::array<float,parts> scale;
    std::array<bool,parts> add;
    int mode=0,omitted=0,updates=0;
    explicit job(ffn_lab & w):weights(w) {
        for (int i:{delta,hybrid}) states[i].cache.resize(parts*rows);
    }
    void prepare(int m,const input_row & x) {
        mode=m;
        omitted=updates=0;
        auto & s=states[m];
        for (int b=0;b<parts;b++) {
            scale[b]=encode(x.data()+b*tile,raw[b]);
            if (m==row_major) continue;
            vector128 cur,diff;
            for (int k=0;k<tile;k++) cur[k]=raw[b][weights.perm[b][k]];
            add[b]=false;
            auto & selected=lists[b];
            selected.prepare(cur,m==zeros || m==hybrid);
            if (m>=delta) {
                if (s.valid) {
                    bool fits=true;
                    for (int k=0;k<tile;k++) {
                        int d=int(cur[k])-int(s.previous[b][k]);
                        if (d < -127 || d>127) { fits=false; break; }
                        diff[k]=int8_t(d);
                    }
                    if (fits) {
                        event_list change{};
                        change.prepare(diff,true);
                        if (m==delta || change.count<selected.count) {
                            selected=change;
                            add[b]=true;
                            ++updates;
                        }
                    }
                }
                s.previous[b]=cur;
            }
            omitted+=32-selected.count;
        }
        s.valid=true;
    }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    // Magnitude times sign-adjusted weights. Both are in [-127,127].
    // The sign change cannot overflow. The lab never produces a -128 weight.
    static inline __m512i dot(__m512i acc,__m512i x,__m512i w) {
        auto neg=_mm512_movepi8_mask(x);
        auto signed_w=_mm512_mask_sub_epi8(w,neg,_mm512_setzero_si512(),w);
        return _mm512_dpbusd_epi32(acc,_mm512_abs_epi8(x),signed_w);
    }
    static void direct(const tile_data & w,const vector128 & x,integers & y) {
        auto a=_mm512_loadu_si512(x.data()),b=_mm512_loadu_si512(x.data()+64);
        for (int r=0;r<128;r++) {
            auto v=dot(_mm512_setzero_si512(),a,_mm512_loadu_si512(w[r].data()));
            v=dot(v,b,_mm512_loadu_si512(w[r].data()+64));
            y[r]=_mm512_reduce_add_epi32(v);
        }
    }
    template<bool sparse>
    static void grouped(const event_stripes & w,const event_list & l,integers & y) {
        for (int k=0;k<2;k++) {
            __m512i acc[4]={};
            for (int j=0;j<(sparse ? l.count : 32);j++) {
                const auto lane=sparse ? l.items[j].lane : l.lanes[j];
                const auto group=sparse ? l.items[j].group : unsigned(j);
                const auto * a=w.weights[k*32+group].data();
                const auto x=_mm512_set1_epi32(int(lane));
                for (int i=0;i<4;i++) acc[i]=dot(acc[i],x,_mm512_loadu_si512(a+64*i));
            }
            for (int i=0;i<4;i++) _mm512_storeu_si512(y.data()+64*k+16*i,acc[i]);
        }
    }
#endif
    static void run(ggml_tensor * dst,const ggml_tensor *,int ith,int nth,void * ptr) {
        auto & j=*static_cast<job *>(ptr);
        for (int t=ith*rows/nth;t<(ith+1)*rows/nth;t++) {
            auto * out=static_cast<float *>(dst->data)+t*tile;
            std::fill_n(out,tile,0.f);
            for (int b=0;b<parts;b++) {
                int k=t*parts+b;
                integers v;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (j.mode==row_major) direct(j.weights.plain[k],j.raw[b],v);
                else if (j.lists[b].count==32) grouped<false>(j.weights.stripes[k],j.lists[b],v);
                else grouped<true>(j.weights.stripes[k],j.lists[b],v);
#else
                if (j.mode==row_major) dot_rows(j.weights.plain[k],j.raw[b],v);
                else j.weights.stripes[k].project(j.lists[b],v);
#endif
                if (j.mode>=delta) {
                    auto & saved=j.states[j.mode].cache[k];
                    if (j.add[b]) for (int i=0;i<tile;i++) v[i]+=saved[i];
                    saved=v;
                }
                float f=j.scale[b]*j.weights.weight_scale[k];
                for (int i=0;i<tile;i++) out[i]+=v[i]*f;
            }
        }
    }
};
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
