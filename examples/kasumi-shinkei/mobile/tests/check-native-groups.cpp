// Host-only audit. Use the Q8_K input quantizer required by the original
// Q6_K CPU dot product. Never change model memory or sample probe outputs.
#define SHINKEI_JNI
#include "../../decode.cpp"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <sstream>
#include <numeric>

namespace {
constexpr int N=shinkei::intermediate;
static_assert(QK_K==256 && N%QK_K==0);
struct history {
    std::array<uint16_t,16> seen{};
    std::array<int,16> order{};
    void learn(const int8_t * x,int t) {
        for (int j=0;j<16;j++) seen[j]=uint16_t((seen[j]<<1)|(x[j]!=0));
        if (t!=16) return;
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](int i,int j) {
            int a=__builtin_popcount(seen[i]),b=__builtin_popcount(seen[j]);
            return a!=b ? a<b : seen[i]<seen[j];
        });
    }
};
struct stats {
    long n=0,zeros=0,raw=0,prefix=0,best=0,whole=0,checks=0;
};
int weight(const block_q6_K & w,int j) {
    int part=j/128, lane=j%32, sub=j/32%4;
    int lo=(w.ql[64*part+32*(sub%2)+lane]>>(4*(sub/2)))&15;
    int hi=(w.qh[32*part+lane]>>(2*sub))&3;
    return lo+16*hi-32;
}
void audit(const shinkei::lab::layer_probe::record & rec,history * hist,stats & s,int t,bool learn) {
    const auto * type=ggml_get_type_traits_cpu(rec.weight->type);
    if (rec.weight->type!=GGML_TYPE_Q6_K || type->vec_dot_type!=GGML_TYPE_Q8_K)
        throw std::runtime_error("unexpected quantizer");
    alignas(64) std::array<block_q8_K,N/QK_K> q{};
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(static_cast<const float *>(rec.input->data),q.data(),N);
    const auto * data=static_cast<const unsigned char *>(rec.weight->data);
    for (int b=0;b<N/QK_K;b++) {
        // Check a rotating output row, never a float reduction across blocks.
        block_q6_K w;
        if (!learn) std::memcpy(&w,data+((t*97+b)%shinkei::width)*rec.weight->nb[1]+b*sizeof(w),sizeof(w));
        for (int g=0;g<16;g++) {
            const auto * x=q[b].qs+16*g;
            auto & h=hist[b*16+g];
            if (learn) { h.learn(x,t); continue; }
            int z=std::count(x,x+16,0), first=0;
            while (first<16 && x[h.order[first]]==0) ++first;
            ++s.n;
            s.zeros+=z;
            s.whole+=z==16;
            s.best+=z/4;
            s.prefix+=first/4;
            int dense=0,active=0;
            for (int j=0;j<16;j+=4) s.raw+=!(x[j]||x[j+1]||x[j+2]||x[j+3]);
            for (int j=0;j<16;j++) dense+=weight(w,g*16+j)*x[j];
            for (int j=first/4*4;j<16;j++) {
                int k=h.order[j];
                active+=weight(w,g*16+k)*x[k];
            }
            if (dense!=active) throw std::runtime_error("subgroup mismatch");
            ++s.checks;
        }
    }
}
}
int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-native-groups MODEL.gguf < prompts.ids");
    auto close=[](FILE * f){ std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    engine e(fileno(f.get()),5,512,false,true);
    int sample=0;
    std::vector<history> data(layers*N/16);
    std::string line;
    std::cout<<"prompt,layer,groups16,zeros,raw4,prefix4,max4,empty16,checks\n";
    while (std::getline(std::cin,line)) {
        std::istringstream input(line);
        std::vector<int> prompt;
        int id;
        while (input>>id) prompt.push_back(id);
        if (!input.eof() || prompt.empty()) throw std::runtime_error("invalid prompt");
        std::array<stats,layers> tally{};
        int t=0,limit=sample ? 32 : 16;
        e.run(prompt,limit,false,[&](int token,int) {
            if (token<0) return true;
            ++t;
            if (sample && t==1) return true;
            for (int i=0;i<layers;i++)
                audit(e.probe->records.at(i),data.data()+i*(N/16),tally[i],t,sample==0);
            return true;
        });
        if (t!=limit) throw std::runtime_error("short sample");
        if (sample) for (int i=0;i<layers;i++) {
            auto & s=tally[i];
            std::cout<<sample<<','<<i+1<<','<<s.n<<','<<s.zeros<<','<<s.raw<<','<<s.prefix<<','
                     <<s.best<<','<<s.whole<<','<<s.checks<<'\n';
        }
        ++sample;
    }
    return sample>=2 ? 0 : 1;
} catch (const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
