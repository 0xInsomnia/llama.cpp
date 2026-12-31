// Host only. Replace two down projections after the first token.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include "host-int8.h"
#include <sstream>
#include <iomanip>

namespace {
struct projection {
    std::array<event_history,parts> history{};
    std::unique_ptr<ffn_lab> w;
    std::unique_ptr<job> op;
    int mode=0, calls=0, skipped=0;
    float marker=0;
    bool failed=false;
    static void prepare(ggml_tensor * dst,int ith,int,void * ptr) noexcept {
        if (ith) return;
        auto & p=*static_cast<projection *>(ptr);
        try {
            input_row x;
            std::memcpy(x.data(),dst->src[0]->data,sizeof(x));
            p.op->prepare(p.mode==1 ? all : zeros,x,p.mode==3);
            p.skipped+=p.op->omitted;
            ++p.calls;
        } catch (...) { p.failed=true; }
    }
    static void compute(ggml_tensor * dst,int ith,int nth,void * ptr) {
        auto & p=*static_cast<projection *>(ptr);
        if (!p.failed) job::run(dst,nullptr,ith,nth,p.op.get());
    }
};

struct trial {
    engine & e;
    arena ctx{ggml_init({2u<<20,nullptr,true}),ggml_free};
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    std::array<projection,2> stages;
    explicit trial(engine & decoder,const std::vector<int> & warm):e(decoder) {
        e.run(warm,16,false,[&](int id,int) {
            if (id<0) return true;
            for (int j=0;j<2;j++) {
                auto * x=static_cast<const float *>(e.probe->records.at(j+2).input->data);
                for (int k=0;k<parts;k++) {
                    vector128 q;
                    encode(x+k*tile,q);
                    stages[j].history[k].add(q);
                }
            }
            return true;
        });
        if (e.projections!=16 || !ctx) throw std::runtime_error("calibration");
        int n=ggml_graph_n_nodes(e.graph),found=0;
        graph=ggml_new_graph_custom(ctx.get(),n+3,false);
        for (int i=0;i<n;i++) {
            auto * node=ggml_graph_node(e.graph,i);
            if (found>=2 || node->op!=GGML_OP_MUL_MAT ||
                node->src[0]!=e.probe->records.at(2+found).weight) {
                ggml_graph_add_node(graph,node);
                continue;
            }
            auto & r=e.probe->records.at(2+found);
            if (node->src[1]!=r.input || !r.input->data || !node->data ||
                node->type!=GGML_TYPE_F32 || ggml_nelements(node)!=width ||
                !ggml_is_contiguous(node) || r.weight->type!=GGML_TYPE_Q6_K)
                throw std::runtime_error("projection geometry");
            auto & p=stages[found++];
            orders perm;
            for (int b=0;b<parts;b++) perm[b]=p.history[b].order();
            p.w=std::make_unique<ffn_lab>(r,e.interrupted,perm.data(),false);
            p.op=std::make_unique<job>(*p.w,false);
            auto add=[&](ggml_custom_op_t fn,ggml_tensor * src,int size,void * dest) {
                auto * op=ggml_custom_4d(ctx.get(),GGML_TYPE_F32,size,1,1,1,&src,1,fn,GGML_N_TASKS_MAX,&p);
                op->data=dest;
                op->flags|=GGML_TENSOR_FLAG_COMPUTE;
                ggml_graph_add_node(graph,op);
                return op;
            };
            auto * ready=add(projection::prepare,r.input,1,&p.marker);
            add(projection::compute,ready,width,node->data);
        }
        if (found!=2) throw std::runtime_error("missing FFN");
        plan=ggml_graph_plan(graph,e.active,e.pool.get());
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
    using logits=std::vector<std::vector<float>>;
    struct result {
        std::vector<int> ids;
        logits scores;
        double total=0,decode=0;
        int skip[2]={};
    };
    result run(int mode,const std::vector<int> & prompt,const std::vector<int> & target) {
        int limit=target.empty()?24:int(target.size());
        for (auto & p:stages) {
            p.mode=mode;
            p.failed=false;
            p.skipped=p.calls=0;
        }
        result out;
        out.ids.reserve(limit);
        auto * normal=e.graph;
        auto base=e.plan;
        auto begin=timer::now(),first=begin,last=begin;
        e.run(prompt,limit,false,[&](int id,int) {
            if (id<0) return true;
            last=timer::now();
            if (out.ids.empty()) {
                first=last;
                if (mode) { e.graph=graph; e.plan=plan; }
            }
            out.ids.push_back(id);
            if (!target.empty()) {
                auto * v=static_cast<const float *>(e.logits->data);
                out.scores.emplace_back(v,v+vocab);
            }
            return true;
        },target.empty()?nullptr:target.data());
        e.graph=normal;
        e.plan=base;
        out.total=std::chrono::duration<double>(last-begin).count();
        out.decode=std::chrono::duration<double>(last-first).count();
        if (int(out.ids.size())!=limit) throw std::runtime_error("short run");
        for (int j=0;j<2;j++) {
            const auto & p=stages[j];
            if (p.failed || p.calls!=(mode ? limit-1 : 0) || (mode<2 && p.skipped))
                throw std::runtime_error("incomplete projection");
            out.skip[j]=p.skipped;
        }
        return out;
    }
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
    if (argc!=2) throw std::runtime_error("usage: check-pruning MODEL.gguf < prompts.ids");
    std::unique_ptr<FILE,decltype(&std::fclose)> f(std::fopen(argv[1],"rb"),std::fclose);
    if (!f) throw std::runtime_error("model");
    engine e(fileno(f.get()),5,512,false,true);
    e.prefer_fast=false;
    std::string line;
    std::getline(std::cin,line);
    trial test(e,parse(line));
    int free_id=0,score_id=0;
    std::cout<<std::setprecision(12)<<"type,sample,pass,mode,n,total,decode,skip3,skip4,nll,klA,klB,ids"<<std::endl;
    while (std::getline(std::cin,line)) {
        auto at=line.find('|');
        auto prompt=parse(line.substr(0,at));
        bool score=at!=std::string::npos;
        auto target=score ? parse(line.substr(at+1)) : std::vector<int>{};
        int s=score ? score_id++ : free_id++;
        std::array<trial::result,4> res;
        constexpr int sequence[]={0,1,3,2};
        for (int pass=0;pass<4;pass++) {
            int m=score ? pass : (sequence[pass]+s)%4;
            auto & r=res[m];
            r=test.run(m,prompt,target);
            double loss=0,ka=0,kb=0;
            if (score) for (size_t t=1;t<target.size();t++) {
                const auto & v=r.scores[t];
                loss+=logsum(v)-v[target[t]];
                if (m) ka+=kl(res[0].scores[t],v);
                if (m>=2) kb+=kl(res[1].scores[t],v);
            }
            std::cout<<(score?"score":"free")<<','<<s+1<<','<<pass+1<<','<<char('A'+m)<<','
                     <<r.ids.size()-1<<','<<(score?0:r.total)<<','<<(score?0:r.decode)
                     <<','<<r.skip[0]<<','<<r.skip[1]<<','<<loss<<','<<ka<<','<<kb<<',';
            for (int id:r.ids) std::cout<<id<<' ';
            std::cout<<std::endl;
        }
        if (res[1].ids!=res[2].ids || res[1].scores!=res[2].scores)
            throw std::runtime_error("zero skip mismatch");
        for (auto & r:res) if (r.ids.front()!=res[0].ids.front())
            throw std::runtime_error("first token mismatch");
    }
    std::cerr<<"PASS free="<<free_id<<" scored="<<score_id<<std::endl;
    return free_id && score_id ? 0 : 1;
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
