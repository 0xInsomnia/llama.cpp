// Greedy CPU decoder including four-token prefill and the recurrent banks.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <sstream>
#include <iomanip>
#include <sys/resource.h>
namespace {
using clock_type=std::chrono::steady_clock;
struct trace {
    std::vector<int> ids;
    std::vector<float> logits;
    double initial=0,decode=0,total=0;
    long faults=0;
    int prefill=0;
};
long faults() {
    rusage r{};
    if (getrusage(RUSAGE_SELF,&r)) throw std::runtime_error("getrusage");
    return r.ru_majflt;
}
trace generate(engine & e,const std::vector<int> & prompt,int limit,bool reuse) {
    trace r;
    r.ids.reserve(limit);
    r.logits.resize(size_t(vocab)*limit);
    const auto before=faults();
    auto begin=clock_type::now(),first=begin,last=begin;
    int expected=reuse ? int(e.processed.size()) : 0;
    int reused=e.run(prompt,limit,reuse,[&](int id,int) {
        if (id<0) return true;
        last=clock_type::now();
        if (r.ids.empty()) first=last;
        std::memcpy(&r.logits[r.ids.size()*vocab],e.logits->data,vocab*sizeof(float));
        r.ids.push_back(id);
        return true;
    });
    r.faults=faults()-before;
    if (reused!=expected) throw std::runtime_error("prefix reuse");
    if (int(r.ids.size())!=limit) throw std::runtime_error("unexpected EOS");
    r.prefill=e.batched;
    r.initial=std::chrono::duration<double>(first-begin).count();
    r.decode=std::chrono::duration<double>(last-first).count();
    r.total=r.initial+r.decode;
    return r;
}
void verify(const engine & a,const engine & b,const trace & x,const trace & y,bool same_blocks=true) {
    if (x.ids!=y.ids || (same_blocks && x.prefill!=y.prefill) || a.processed!=b.processed) throw std::runtime_error("sequence");
    if (std::memcmp(x.logits.data(),y.logits.data(),x.logits.size()*sizeof(float))) throw std::runtime_error("logits");
    for (size_t j=0;j<a.states.size();j++)
        if (std::memcmp(a.states[j]->data,b.states[j]->data,ggml_nbytes(a.states[j]))) throw std::runtime_error("state");
    for (int l=0;l<layers;l++) {
        const auto & u=a.caches[l],& v=b.caches[l];
        if (std::memcmp(u.keys->data,v.keys->data,ggml_nbytes(u.keys))) throw std::runtime_error("keys");
        int n=int(u.keys->ne[1]),d=int(u.keys->ne[0]);
        if (u.path!=window_path::original) {
            if (v.path==window_path::original ||
                std::memcmp(u.values->data,v.values->data,ggml_nbytes(u.values))) throw std::runtime_error("values");
            continue;
        }
        const float * src=static_cast<float *>(u.values->data),*dst=static_cast<float *>(v.values->data);
        for (int j=0;j<d;j++) for (int i=0;i<n;i++)
            if (std::memcmp(src+i*d+j,dst+j*n+i,sizeof(float))) throw std::runtime_error("values");
    }
}
std::vector<int> parse(std::string line) {
    std::istringstream s(line);
    std::vector<int> v;
    int id;
    while (s>>id) {
        if (id<0 || id>=vocab) throw std::runtime_error("range");
        v.push_back(id);
    }
    if (!s.eof() || v.empty()) throw std::runtime_error("prompt");
    return v;
}
}
#ifndef SHINKEI_WINDOW_HELPERS_ONLY
int main(int argc,char ** argv) try {
    bool reverse=argc==3 && !std::strcmp(argv[2],"--reverse");
    if (argc!=2 && !reverse) throw std::runtime_error("usage: check-window-live think.gguf [--reverse] < window.ids");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    std::unique_ptr<engine> models[3];
    for (int m=0;m<3;m++) models[m]=std::make_unique<engine>(fd,5,512,false,false,false,window_path(m));
    close(fd);
    std::string line;
    std::cout<<std::setprecision(12)<<"sample,pass,mode,prompt,prefill,generated,initial,decode,total,faults,ids"<<std::endl;
    int sample=0;
    while (std::getline(std::cin,line)) {
        auto prompt=parse(line);
        int limit=sample==0?4:sample==7?80:24;
        std::array<int,3> order={0,1,2};
        for (int p=1;p<sample;p++) std::next_permutation(order.begin(),order.end());
        if (reverse) std::reverse(order.begin(),order.end());
        auto sweep=[&](int n,bool reuse) {
            trace rows[3];
            for (int m:order) rows[m]=generate(*models[m],prompt,n,reuse);
            for (int m:{1,2}) verify(*models[0],*models[m],rows[0],rows[m]);
            if (sample) for (int pass=0;pass<3;pass++) {
                int m=order[pass];
                const auto & r=rows[m];
                std::cout<<sample<<','<<pass+1<<','<<char('A'+m)<<','<<prompt.size()<<','<<r.prefill<<','
                         <<n<<','<<r.initial<<','<<r.decode<<','<<r.total<<','<<r.faults<<',';
                for (int j=0;j<n;j++) std::cout<<(j?" ":"")<<r.ids[j];
                std::cout<<std::endl;
            }
        };
        sweep(limit,false);
        if (sample==7) {
            prompt=models[0]->processed;
            prompt.push_back(220);
            prompt.push_back(19);
            ++sample;
            sweep(8,true);
        }
        ++sample;
    }
    if (sample!=9) throw std::runtime_error("expected warmup plus seven inputs");
    std::cerr<<"PASS logits, token IDs, recurrent banks and full KV contents"<<std::endl;
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
#endif
