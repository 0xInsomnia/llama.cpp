// Compare an instrumented, reused 128-position probe to fresh 1024-position
// chat engines under the same externally supplied sequence of input IDs.
#define SHINKEI_WINDOW_HELPERS_ONLY
#include "check-window-live.cpp"

namespace {
trace replay(engine & e,const std::vector<int> & prompt,const std::vector<int> & target,bool dense) {
    trace r;
    r.logits.resize(target.size()*vocab);
    e.run(prompt,int(target.size()),false,[&](int id,int) {
        if (id<0) return true;
        std::memcpy(&r.logits[r.ids.size()*vocab],e.logits->data,vocab*sizeof(float));
        r.ids.push_back(id);
        return true;
    },target.data(),0,0,dense);
    if (r.ids.size()!=target.size()) throw std::runtime_error("short replay");
    return r;
}
void compare(engine & small, engine & large, const trace & x, const trace & y) {
    auto exact=[](const void * a,const void * b,size_t bytes,const char * s) {
        if (std::memcmp(a,b,bytes)) throw std::runtime_error(s);
    };
    if (x.ids!=y.ids || small.processed!=large.processed) throw std::runtime_error("sequence");
    exact(x.logits.data(),y.logits.data(),x.logits.size()*sizeof(float),"logits");
    for (size_t j=0;j<small.states.size();++j)
        exact(small.states[j]->data,large.states[j]->data,ggml_nbytes(small.states[j]),"state");
    for (int i=0;i<layers;i++) {
        const auto & a=small.caches[i], & b=large.caches[i];
        exact(a.keys->data,b.keys->data,ggml_nbytes(a.keys),"keys");
        for (int j=0;j<a.values->ne[1];j++)
            exact((const char *)a.values->data+j*a.values->nb[1],
                  (const char *)b.values->data+j*b.values->nb[1],a.values->nb[1],"values");
    }
}
}
int main(int argc,char ** argv) try {
    if (argc!=3) throw std::runtime_error("usage: check-gate-replay model.gguf verified-cache < pulse.ids");
    std::string line;
    std::getline(std::cin,line);
    auto sep=line.find('|');
    auto prompt=parse(line.substr(0,sep)),target=parse(line.substr(sep+1));
    if (prompt.size()<8 || prompt.size()>100 || target.size()<16) throw std::runtime_error("fixture");
    target.resize(16);
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    engine compact(fd,5,128,false,false,false,window_path::adaptive,true);
    compact.attach_q4(argv[2],true);
    std::array<int,8> block;
    std::copy_n(prompt.begin(),8,block.begin());
    int samples=0;
    auto metrics=compact.sample_gates(block,[&](int i){return i==samples++;});
    if (samples!=5 || !compact.processed.empty() || compact.projections) throw std::runtime_error("sample state");
    for (int i=0;i<4;i++) if (metrics[5*i]<=0 || metrics[5*i+1]<=0 || metrics[5*i+3]<=0)
        throw std::runtime_error("sample missing");
    for (bool sparse:{false,true,true,false}) {
        engine control(fd,5,1024,false,false,false,window_path::adaptive,true);
        control.attach_q4(argv[2],sparse);
        auto x=replay(compact,prompt,target,!sparse),y=replay(control,prompt,target,false);
        compare(compact,control,x,y);
        int64_t expected=sparse ? control.events->omitted : 0;
        if (compact.events->omitted!=expected || compact.events->steps!=(sparse ? 15 : 0))
            throw std::runtime_error("counts");
        std::cerr<<(sparse?'G':'F')<<" PASS logits, state, KV, IDs and counts. Omitted "<<expected<<"\n";
        // Model the isolation boundary enforced by Engine.decode with baseline IDs.
        compact.processed.clear();
    }
    close(fd);
} catch (const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
