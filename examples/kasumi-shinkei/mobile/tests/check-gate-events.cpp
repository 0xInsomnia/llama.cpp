// Fixed-prefix A / F / G and a separate dense-then-mask oracle.
#define SHINKEI_WINDOW_HELPERS_ONLY
#include "check-window-live.cpp"

namespace {
using stage=lab::gate_events::stage;
void mask(ggml_tensor * dst,int ith,int,void * user) {
    if (ith) return;
    auto & s=*static_cast<stage *>(user);
    auto * up=static_cast<float *>(dst->data);
    auto * gates=static_cast<const float *>(dst->src[1]->data);
    int zero=0;
    for (int j=0;j<intermediate;j++) {
        if (std::abs(gates[j])<s.threshold) {
            up[j]=0.f;
            ++zero;
        }
    }
    s.skipped+=zero;
    s.next=intermediate;
    ++s.calls;
}
void oracle(engine & e) {
    int n=ggml_graph_n_nodes(e.graph),layer=0;
    auto * g=ggml_new_graph_custom(e.scratch.get(),n+layers+1,false);
    for (int i=0;i<n;i++) {
        auto * op=ggml_graph_node(e.graph,i);
        ggml_graph_add_node(g,op);
        if (op->op!=GGML_OP_MUL_MAT || !std::strstr(op->src[0]->name,".mlp.up_proj.weight")) continue;
        auto * gate=ggml_graph_node(e.graph,i+1)->src[0];
        ggml_tensor * args[]={op,gate};
        auto * node=ggml_custom_4d(e.scratch.get(),GGML_TYPE_F32,intermediate,1,1,1,
                                  args,2,mask,1,&e.events->stages.at(layer++));
        node->data=op->data;
        node->flags|=GGML_TENSOR_FLAG_COMPUTE;
        ggml_graph_add_node(g,node);
    }
    if (layer!=layers) throw std::runtime_error("oracle");
    e.events->graph=g;
}
double normalizer(const float * v) {
    double max=*std::max_element(v,v+vocab),sum=0;
    for (int j=0;j<vocab;j++) sum+=std::exp(v[j]-max);
    return max+std::log(sum);
}
}

int main(int argc,char ** argv) try {
    if (argc!=3) throw std::runtime_error("usage: check-gate-events think.gguf verified-cache < pulses.ids");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    std::unique_ptr<engine> models[4];
    for (int m=0;m<4;m++) {
        models[m]=std::make_unique<engine>(fd,5,1024,false,false,false,window_path::adaptive,true);
        if (m) models[m]->attach_q4(argv[2],m>=2);
    }
    close(fd);
    oracle(*models[3]);
    std::string line;
    std::vector<std::pair<std::vector<int>,std::vector<int>>> cases;
    while (std::getline(std::cin,line)) {
        auto sep=line.find('|');
        if (sep==std::string::npos) throw std::runtime_error("bad fixture");
        cases.push_back({parse(line.substr(0,sep)),parse(line.substr(sep+1))});
        if (cases.back().second.size()!=32) throw std::runtime_error("length");
    }
    if (cases.size()!=6) throw std::runtime_error("missing cases");
    auto run=[&](int k,int mode,int count,trace & r) {
        engine & e=*models[mode];
        r.logits.resize(count*vocab);
        r.ids.reserve(count);
        auto start=clock_type::now(),first=start,last=start;
        long before=0;
        e.run(cases[k].first,count,false,[&](int id,int) {
            if (id<0) return true;
            last=clock_type::now();
            if (r.ids.empty()) { first=last;before=faults(); }
            std::memcpy(&r.logits[r.ids.size()*vocab],e.logits->data,vocab*sizeof(float));
            r.ids.push_back(id);
            return true;
        },cases[k].second.data());
        r.initial=std::chrono::duration<double>(first-start).count();
        r.decode=std::chrono::duration<double>(last-first).count();
        r.faults=faults()-before;
        r.prefill=e.batched;
        if (int(r.ids.size())!=count) throw std::runtime_error("missing output");
        if (mode>=2 && (e.events->steps!=count-1 || !e.events->omitted)) throw std::runtime_error("counts");
    };
    {
        trace r[4];
        for (int i=0;i<4;i++) run(0,i,6,r[i]);
        verify(*models[2],*models[3],r[2],r[3]);
        if (models[2]->events->omitted!=models[3]->events->omitted) throw std::runtime_error("mask");
        std::cerr<<"PASS dense-then-mask logits, IDs, state, KV, counts\n";
        models[3].reset();
    }
    std::cout<<std::setprecision(12)
             <<"pass,sample,mode,initial_s,decode_s,faults,omitted,total_rows,match_a,match_f,nll,kl_a"<<std::endl;
    for (int pass=0;pass<2;pass++) {
        for (int i=0;i<6;i++) {
            int k=pass?5-i:i;
            trace r[3];
            for (int j=0;j<3;j++) {
                int m=shinkei::window_probe::orders[k][pass ? 2-j : j];
                run(k,m,32,r[m]);
            }
            if (std::memcmp(r[1].logits.data(),r[2].logits.data(),vocab*sizeof(float))) throw std::runtime_error("T1");
            for (int j=0;j<3;j++) {
                int m=shinkei::window_probe::orders[k][pass ? 2-j : j];
                int ma=0,mf=0;
                double nll=0,kl=0;
                for (int t=0;t<32;t++) {
                    ma+=r[m].ids[t]==r[0].ids[t];
                    mf+=r[m].ids[t]==r[1].ids[t];
                    auto * a=r[0].logits.data()+t*vocab;
                    auto * b=r[m].logits.data()+t*vocab;
                    double x=normalizer(a),y=normalizer(b);
                    nll+=y-b[cases[k].second[t]];
                    for (int h=0;h<vocab;h++) kl+=std::exp(a[h]-x)*((a[h]-x)-(b[h]-y));
                }
                std::cout<<pass<<','<<k<<','<<"AFG"[m]<<','<<r[m].initial<<','<<r[m].decode<<','
                         <<r[m].faults<<','<<(m==2?models[m]->events->omitted:0)<<','
                         <<31*layers*intermediate<<','<<ma<<','<<mf<<','<<nll<<','<<kl<<std::endl;
            }
        }
    }
} catch (const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
