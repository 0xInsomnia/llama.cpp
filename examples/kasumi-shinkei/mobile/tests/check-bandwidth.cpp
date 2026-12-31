// CPU-only experiment on a read-only GGUF. No persistent conversion.
// Measure logical matrix payload and the effect of replacing Q6_K with Q4_K.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <sstream>
#include <map>
#include <thread>
#include <iomanip>
#include <set>
namespace {
using clock_t_ = std::chrono::steady_clock;
struct profile {
    engine & e;
    arena ctx{ggml_init({2u<<20,nullptr,true}),ggml_free};
    struct tensor {
        ggml_tensor * src=nullptr,* dst=nullptr;
        std::vector<uint8_t> data;
        int bit=0;
        std::vector<ggml_tensor *> consumers;
    };
    std::map<std::string,tensor> pack;
    explicit profile(engine & decoder):e(decoder) {
        if (!ctx) throw std::runtime_error("context");
        std::map<std::string,size_t> bytes;
        std::set<ggml_tensor *> matrices;
        auto * model=e.model.tensors.get();
        for (auto * t=ggml_get_first_tensor(model);t;t=ggml_get_next_tensor(model,t)) {
            if (t->ne[1]>1 && std::strcmp(t->name,"model.embeddings.weight")) matrices.insert(t);
        }
        const int outputs=1,down=2;
        for (auto * g:{e.graph,e.head,e.prefill}) {
            for (int i=0;i<ggml_graph_n_nodes(g);i++) {
                auto * op=ggml_graph_node(g,i);
                if (op->op!=GGML_OP_MUL_MAT) continue;
                auto * w=op->src[0];
                std::string name=w->name;
                if (ggml_get_tensor(model,name.c_str())!=w) continue;
                bool head=name=="lm_head.weight",ffn=name.find(".mlp.down_proj.weight")!=std::string::npos;
                if (g!=e.prefill) {
                    if (!matrices.erase(w)) throw std::runtime_error("repeated matrix");
                    std::string group=head?"head":ffn?"down":name.find(".mlp.")!=std::string::npos?"gate_up":
                        name.find(".sse_")!=std::string::npos?"sse":name.find(".lora_")!=std::string::npos?"routing":"attention";
                    bytes[group]+=ggml_nbytes(w);
                }
                if (!head && !ffn) continue;
                auto & p=pack[name];
                p.src=w;
                p.bit=head?outputs:down;
                p.consumers.push_back(op);
            }
        }
        if (!matrices.empty() || pack.size()!=37) throw std::runtime_error("matrix inventory");
        size_t total=0;
        for (const auto & a:bytes) {std::cerr<<a.first<<" bytes="<<a.second<<'\n';total+=a.second;}
        std::cerr<<"total="<<total<<std::endl;
        std::vector<tensor *> tasks;
        size_t saved[3]={};
        for (auto & pair:pack) {
            auto & p=pair.second;
            auto * w=p.src;
            if (w->type!=GGML_TYPE_Q6_K || !ggml_is_contiguous(w) ||
                p.consumers.size()!=size_t(p.bit) || w->ne[0]%256 || w->ne[1]%16)
                throw std::runtime_error("projection geometry");
            p.dst=ggml_new_tensor_2d(ctx.get(),GGML_TYPE_Q4_K,w->ne[0],w->ne[1]);
            p.data.resize(ggml_nbytes(p.dst));
            p.dst->data=p.data.data();
            saved[p.bit]+=ggml_nbytes(w)-p.data.size();
            for (int64_t j=0;j<w->ne[1];j+=16) tasks.push_back(&p);
        }
        std::cerr<<"head_saved="<<saved[1]<<" down_saved="<<saved[2]<<std::endl;
        // Chunks are whole rows. Only the derived Q4_K bytes are written.
        std::vector<int> offsets(tasks.size());
        for (size_t j=1;j<tasks.size();j++) if (tasks[j]==tasks[j-1]) offsets[j]=offsets[j-1]+16;
        ggml_quantize_init(GGML_TYPE_Q4_K);
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        auto unpack=ggml_get_type_traits(GGML_TYPE_Q6_K)->to_float;
        if (!unpack) throw std::runtime_error("unpack");
        auto convert=[&]() {
            std::vector<float> x(16*intermediate);
            for (;;) {
                size_t j=next.fetch_add(1);
                if (j>=tasks.size()) break;
                auto & p=*tasks[j];
                int n=int(p.src->ne[0]),row=offsets[j];
                auto * src=static_cast<const uint8_t *>(p.src->data)+row*p.src->nb[1];
                unpack(src,x.data(),16*n);
                auto * dst=p.data.data()+row*p.dst->nb[1];
                if (ggml_quantize_chunk(GGML_TYPE_Q4_K,x.data(),dst,0,16,n,nullptr)!=16*p.dst->nb[1])
                    failed=true;
            }
        };
        std::vector<std::thread> threads;
        for (int i=0;i<4;i++) threads.emplace_back(convert);
        convert();
        for (auto & t:threads) t.join();
        if (failed) throw std::runtime_error("pack");
    }
    void select(int mode) {
        for (auto & pair:pack) {
            auto & p=pair.second;
            for (auto * node:p.consumers) node->src[0]=(mode&p.bit)?p.dst:p.src;
        }
        e.active=0; // Replan before running the new weight types.
    }
    ~profile() { select(0); }
};
std::vector<int> parse(std::string text) {
    std::istringstream input(text);
    std::vector<int> ids;
    int id;
    while (input>>id) {
        if (id<0 || id>=vocab) throw std::runtime_error("token range");
        ids.push_back(id);
    }
    if (!input.eof() || ids.empty()) throw std::runtime_error("input");
    return ids;
}
double logsum(const std::vector<float> & s) {
    double peak=*std::max_element(s.begin(),s.end()),sum=0;
    for (double x:s) sum+=std::exp(x-peak);
    return peak+std::log(sum);
}
double kl(const std::vector<float> & a,const std::vector<float> & b) {
    double x=logsum(a),y=logsum(b),v=0;
    for (int i=0;i<vocab;i++) v+=std::exp(a[i]-x)*((a[i]-x)-(b[i]-y));
    return v;
}
}
int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-bandwidth MODEL.gguf < prompts.ids");
    auto close=[](FILE * f){std::fclose(f);};
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    engine e(fileno(f.get()),5,512,false,false);
    auto start=clock_t_::now();
    profile p(e);
    std::cerr<<"prepare_s="<<std::chrono::duration<double>(clock_t_::now()-start).count()<<std::endl;
    std::string line;
    std::getline(std::cin,line);
    auto warm=parse(line);
    std::vector<std::vector<float>> check;
    for (int m:{0,3,0}) {
        p.select(m);
        int k=0;
        e.run(warm,3,false,[&](int id,int) {
            if (id<0) return true;
            auto * v=static_cast<float *>(e.logits->data);
            if (!m) {
                if (int(check.size())==k) check.emplace_back(v,v+vocab);
                else if (std::memcmp(check.at(k).data(),v,vocab*sizeof(float))) throw std::runtime_error("restore");
            }
            k++;
            return true;
        });
        if (k!=3) throw std::runtime_error("warmup");
    }
    int free_id=0,score_id=0;
    std::cout<<std::setprecision(12)<<"type,sample,pass,mode,n,total,decode,head,faults,nll,klA,rankA,ids"<<std::endl;
    while (std::getline(std::cin,line)) {
        auto at=line.find('|');
        auto prompt=parse(line.substr(0,at));
        bool score=at!=std::string::npos;
        auto target=score?parse(line.substr(at+1)):std::vector<int>{};
        int s=score?score_id++:free_id++;
        std::vector<std::vector<float>> baseline;
        constexpr int sequence[]={0,1,3,2};
        for (int pass=0;pass<4;pass++) {
            int m=score?pass:(sequence[pass]+s)%4;
            int limit=score?int(target.size()):24;
            p.select(m);
            e.prepare();
            double loss=0,ka=0;
            int64_t head=0,faults=0;
            int rank=1;
            std::vector<int> ids;
            ids.reserve(limit);
            auto begin=clock_t_::now(),first=begin,last=begin;
            e.run(prompt,limit,false,[&](int id,int) {
                if (id<0) return true;
                last=clock_t_::now();
                if (ids.empty()) first=last;
                else {
                    head+=e.phases[1];
                    faults+=e.phases[2]+e.phases[3];
                }
                if (score) {
                    int t=int(ids.size());
                    auto * v=static_cast<float *>(e.logits->data);
                    std::vector<float> logits(v,v+vocab);
                    loss+=logsum(logits)-logits[target[t]];
                    if (!m) baseline.push_back(std::move(logits));
                    else {
                        const auto & ref=baseline.at(t);
                        ka+=kl(ref,logits);
                        int best=engine::greedy(ref.data()),r=1;
                        for (int j=0;j<vocab;j++)
                            r+=v[j]>v[best] || (v[j]==v[best] && j<best);
                        rank=std::max(rank,r);
                    }
                }
                ids.push_back(id);
                return true;
            },score?target.data():nullptr);
            if (int(ids.size())!=limit) throw std::runtime_error("short run");
            double total=std::chrono::duration<double>(last-begin).count();
            double decode=std::chrono::duration<double>(last-first).count();
            std::cout<<(score?"score":"free")<<','<<s+1<<','<<pass+1<<','<<char('A'+m)<<','
                     <<limit<<','<<(score?0:total)<<','<<(score?0:decode)<<','<<(score?0:head*1e-9)
                     <<','<<faults<<','<<loss<<','<<ka<<','<<rank<<',';
            for (size_t j=0;j<ids.size();j++) std::cout<<(j?" ":"")<<ids[j];
            std::cout<<std::endl;
        }
    }
    std::cerr<<"PASS free="<<free_id<<" scored="<<score_id<<std::endl;
    return free_id && score_id ? 0 : 1;
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
