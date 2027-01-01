// Host-only. One engine, unchanged Q4 weights. F and G are the mobile schedules.
#define SHINKEI_WINDOW_HELPERS_ONLY
#include "check-window-live.cpp"
#include <fstream>
namespace {
// T1 is always dense. Cache only the completed prompt prefix before its
// last token. The live decoder rebuilds the masks and positions on entry.
struct prefix {
    std::vector<std::pair<ggml_tensor *,std::vector<uint8_t>>> saved;
    std::vector<int> ids;
    void copy(ggml_tensor * v) {
        const auto * a=static_cast<uint8_t *>(v->data);
        saved.emplace_back(v,std::vector<uint8_t>(a,a+ggml_nbytes(v)));
    }
    prefix(engine & e,const std::vector<int> & p) {
        if (p.size()<2) throw std::runtime_error("short prompt");
        e.run(p,1,false,[&](int id,int pos){
            if (id>=0) throw std::runtime_error("prefill ran too far");
            return pos<int(p.size())-1;
        },nullptr,0,0,true);
        ids.assign(p.begin(),p.end()-1);
        if (e.processed!=ids || e.dirty_rows!=int(ids.size())) throw std::runtime_error("prefix");
        for (auto * s:e.states) copy(s);
        for (auto & c:e.caches) {copy(c.keys);copy(c.values);}
    }
    void restore(engine & e) {
        for (auto & kv:saved) std::memcpy(kv.first->data,kv.second.data(),kv.second.size());
        e.processed=ids;
        e.dirty_rows=int(ids.size());
    }
};
struct channel {
    lab::gate_events::stage * s;
    float threshold[intermediate], mean[intermediate];

    static void fire(ggml_tensor * dst,int ith,int,void * user) {
        auto & c=*static_cast<channel *>(user);
        auto & s=*c.s;
        if (!ith) ++s.calls;
        auto * gate=static_cast<const float *>(dst->src[1]->data);
        auto * a=static_cast<const float *>(dst->src[0]->data);
        auto * w=static_cast<const uint8_t *>(s.weights->data);
        auto * out=static_cast<float *>(dst->data);
        auto dot=ggml_get_type_traits_cpu(GGML_TYPE_Q4_K)->vec_dot;
        alignas(64) uint8_t q[2*width]{};
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(a,q,width);
        int omitted=0;
        constexpr int tile=64;
        static_assert(intermediate%tile==0);
        for (;;) {
            int row=s.next.fetch_add(tile,std::memory_order_relaxed);
            if (row>=intermediate) break;
            for (int j=row;j<row+tile;j++) {
                if (std::abs(gate[j])<c.threshold[j]) {
                    out[j]=c.mean[j];
                    ++omitted;
                } else dot(width,out+j,0,w+j*s.weights->nb[1],0,q,0,1);
            }
        }
        s.skipped.fetch_add(omitted,std::memory_order_relaxed);
    }
    static void reference(ggml_tensor * dst,int ith,int,void * user) {
        if (ith) return;
        auto & c=*static_cast<channel *>(user);
        auto * gate=static_cast<const float *>(dst->src[1]->data);
        auto * out=static_cast<float *>(dst->data);
        int omitted=0;
        for (int j=0;j<intermediate;j++) if (std::abs(gate[j])<c.threshold[j]) {
            out[j]=c.mean[j];
            ++omitted;
        }
        ++c.s->calls;
        c.s->skipped+=omitted;
        c.s->next=intermediate;
    }
};
struct trial {
    engine & e;
    ggml_cgraph * original,*conditional,*oracle;
    std::unique_ptr<channel[]> data{new channel[layers]};
    std::string dir;
    trial(engine & e,std::string dir):e(e),original(e.events->graph),dir(dir) {
        conditional=graph(false);
        oracle=graph(true);
    }
    ggml_cgraph * graph(bool full) {
        int n=ggml_graph_n_nodes(e.graph),layer=0;
        auto * g=ggml_new_graph_custom(e.scratch.get(),n+layers+1,false);
        for (int i=0;i<n;i++) {
            auto * op=ggml_graph_node(e.graph,i);
            if (op->op!=GGML_OP_MUL_MAT || !std::strstr(op->src[0]->name,".mlp.up_proj.weight")) {
                ggml_graph_add_node(g,op);
                continue;
            }
            if (full) ggml_graph_add_node(g,op);
            auto & c=data[layer];
            c.s=&e.events->stages.at(layer++);
            auto * gate=ggml_graph_node(e.graph,i+1)->src[0];
            ggml_tensor * args[]={full?op:op->src[1],gate};
            auto * node=ggml_custom_4d(e.scratch.get(),GGML_TYPE_F32,intermediate,1,1,1,args,2,
                                      full?channel::reference:channel::fire,full?1:GGML_N_TASKS_MAX,&c);
            node->data=op->data;
            node->flags|=GGML_TENSOR_FLAG_COMPUTE;
            ggml_graph_add_node(g,node);
        }
        if (layer!=layers) throw std::runtime_error("graph");
        return g;
    }
    void select(std::string mode,bool full) {
        e.active=0;
        e.events->graph=original;
        if (mode=="F") return;
        if (mode=="G" && !full) {
            for (int l=0;l<layers;l++) e.events->stages[l].threshold=lab::gate_events::cutoff[l];
            return;
        }
        std::ifstream in(dir+"/"+mode+".bin",std::ios::binary);
        for (int l=0;l<layers;l++) {
            auto & c=data[l];
            if (!in.read((char *)c.threshold,sizeof(c.threshold)) || !in.read((char *)c.mean,sizeof(c.mean)))
                throw std::runtime_error("missing profile "+mode);
            for (int j=0;j<intermediate;j++)
                if (!(c.threshold[j]>=0) || !std::isfinite(c.threshold[j]) || !std::isfinite(c.mean[j]))
                    throw std::runtime_error("bad coefficients");
        }
        if (in.peek()!=EOF) throw std::runtime_error("long profile");
        e.events->graph=full?oracle:conditional;
    }
};
double log_z(const float * v) {
    double max=*std::max_element(v,v+vocab),sum=0;
    for (int j=0;j<vocab;j++) sum+=std::exp(v[j]-max);
    return max+std::log(sum);
}
}
int main(int argc,char ** argv) try {
    if (argc<6) throw std::runtime_error("usage: check-impulses model cache profiles fixed|free|tone|verify modes... < inputs");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    engine e(fd,1,128,false,false,false,window_path::adaptive,true);
    close(fd);
    e.attach_q4(argv[2],true);
    trial t(e,argv[3]);
    std::string kind=argv[4],line;
    bool free_text=kind=="free" || kind=="tone",check=kind=="verify";
    if (!free_text && !check && kind!="fixed") throw std::runtime_error("mode");
    if (!check && std::string(argv[5])!="F") throw std::runtime_error("F first");
    if (!free_text && !check)
        std::cout<<"case,mode,steps,omitted,total_rows,match_f,nll_per_token,kl_f_per_token,decode_s,faults\n";
    int k=0;
    while (std::getline(std::cin,line)) {
        auto sep=line.find('|');
        if ((sep==std::string::npos)!=free_text) throw std::runtime_error("input type");
        auto prompt=parse(line.substr(0,sep)),target=free_text?std::vector<int>{}:parse(line.substr(sep+1));
        if (!free_text && target.size()!=32) throw std::runtime_error("target");
        int count=free_text?48:check?6:17;
        prefix snapshot(e,prompt);
        auto run=[&](std::string mode,bool ref) {
            t.select(mode,ref);
            trace r;
            r.logits.resize(size_t(vocab)*count);
            auto first=clock_type::now(),last=first;
            long before=0;
            snapshot.restore(e);
            int skip=e.run(prompt,count,true,[&](int id,int) {
                if (id<0) return true;
                last=clock_type::now();
                if (r.ids.empty()) {first=last;before=faults();}
                std::memcpy(&r.logits[r.ids.size()*vocab],e.logits->data,vocab*sizeof(float));
                r.ids.push_back(id);
                return true;
            },free_text?nullptr:target.data(),0,0,mode=="F");
            if (skip!=int(prompt.size())-1) throw std::runtime_error("reuse");
            if (!free_text && (int(r.ids.size())!=count || e.events->steps!=(mode=="F"?0:count-1)))
                throw std::runtime_error("step count");
            r.decode=std::chrono::duration<double>(last-first).count();
            r.faults=faults()-before;
            return r;
        };
        trace base;
        for (int m=5;m<argc;m++) {
            std::string mode=argv[m];
            auto r=run(mode,false);
            auto omitted=e.events->omitted;
            if (check) {
                auto ref=run(mode,true);
                if (r.ids!=ref.ids || std::memcmp(r.logits.data(),ref.logits.data(),r.logits.size()*sizeof(float))
                    || omitted!=e.events->omitted || omitted<=0) throw std::runtime_error("oracle "+mode);
                std::cout<<"PASS "<<mode<<" "<<omitted<<std::endl;
            } else if (free_text) {
                std::cout<<k<<"-"<<mode<<(r.ids.size()==size_t(count)?"-cap":"-end");
                for (int id:r.ids) std::cout<<" "<<id;
                std::cout<<std::endl;
            } else {
                if (m==5) base=r;
                if (std::memcmp(base.logits.data(),r.logits.data(),vocab*sizeof(float))) throw std::runtime_error("T1");
                int match=0;
                double nll=0,kl=0;
                for (int i=1;i<count;i++) {
                    match+=r.ids[i]==base.ids[i];
                    auto * a=base.logits.data()+i*vocab;
                    auto * b=r.logits.data()+i*vocab;
                    double x=log_z(a),y=log_z(b);
                    nll+=y-b[target[i]];
                    for (int h=0;h<vocab;h++) kl+=std::exp(a[h]-x)*((a[h]-x)-(b[h]-y));
                }
                if (!std::isfinite(nll+kl)) throw std::runtime_error("scores");
                std::cout<<std::setprecision(10)<<k<<','<<mode<<','<<count-1<<','<<omitted<<','
                         <<(count-1)*layers*intermediate<<','<<match<<','<<nll/(count-1)<<','<<kl/(count-1)
                         <<','<<r.decode<<','<<r.faults<<std::endl;
            }
        }
        ++k;
    }
    if (k!=(check?1:kind=="tone"?2:free_text?8:6)) throw std::runtime_error("case count");
} catch (const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
