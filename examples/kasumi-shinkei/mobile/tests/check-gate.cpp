// CPU diagnostics only. Replace FFN rows after T1 in a private GGML schedule.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <fstream>
#include <sstream>
#include <iomanip>
namespace {
using clock_type=std::chrono::steady_clock;
using thresholds=std::array<float,intermediate>;
struct stage {
    ggml_tensor * gate=nullptr,* up=nullptr,* down=nullptr;
    thresholds cutoff{};
    std::array<int,5> skipped{};
    int calls=0,trim=0;
    bool oracle=false;
    static void fire(ggml_tensor * dst,int ith,int nth,void * user) {
        auto & s=*static_cast<stage *>(user);
        if (!ith) ++s.calls;
        const auto * a=static_cast<const float *>(s.gate->data);
        auto * out=static_cast<float *>(dst->data);
        auto * w=s.up->src[0];
        auto dot=ggml_get_type_traits_cpu(w->type)->vec_dot;
        alignas(64) std::array<uint8_t,2*width> q{};
        if (!s.oracle) ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(
            static_cast<const float *>(s.up->src[1]->data),q.data(),width);
        int omitted=0;
        for (int i=intermediate*ith/nth;i<intermediate*(ith+1)/nth;i++) {
            if (std::abs(a[i])<s.cutoff[i]) {out[i]=0; ++omitted; continue;}
            if (!s.oracle) dot(width,out+i,0,static_cast<const uint8_t *>(w->data)+w->nb[1]*i,0,q.data(),0,1);
        }
        s.skipped[ith]+=omitted;
    }
    static void project(ggml_tensor * dst,int ith,int nth,void * user) {
        auto & s=*static_cast<stage *>(user);
        auto * w=s.down->src[0];
        const auto * x=static_cast<const float *>(s.down->src[1]->data);
        // Keep all nonzero inputs. Trim only complete trailing Q6_K blocks.
        int last=intermediate;
        while (last && x[last-1]==0.f) --last;
        int n=(last+255)/256*256;
        if (!ith) s.trim+=(intermediate-n)/256;
        alignas(64) std::array<uint8_t,2*intermediate> q{};
        if (n) ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x,q.data(),n);
        auto dot=ggml_get_type_traits_cpu(w->type)->vec_dot;
        auto * out=static_cast<float *>(dst->data);
        for (int i=width*ith/nth;i<width*(ith+1)/nth;i++) {
            if (!n) out[i]=0;
            else dot(n,out+i,0,static_cast<const uint8_t *>(w->data)+w->nb[1]*i,0,q.data(),0,1);
        }
    }
};
struct result {
    std::vector<int> ids;
    std::vector<std::vector<float>> logits;
    double total=0,decode=0;
    int64_t faults=0,skip=0,trim=0;
};
struct schedule {
    arena ctx{ggml_init({3u<<20,nullptr,true}),ggml_free};
    std::unique_ptr<stage[]> stages{new stage[layers]};
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    int replaced=0;
    schedule(engine & e,const thresholds * profile,bool oracle=false) {
        if (!ctx || e.active!=5 || ggml_row_size(GGML_TYPE_Q8_K,intermediate)>2*intermediate)
            throw std::runtime_error("configuration");
        auto * body=e.graph;
        int n=ggml_graph_n_nodes(body),index=0;
        graph=ggml_new_graph_custom(ctx.get(),n+layers+1,false);
        for (int i=0;i<n;i++) {
            auto * node=ggml_graph_node(body,i);
            if (index==layers || node!=e.probe->records.at(index).input->src[1]) {
                ggml_graph_add_node(graph,node);
                continue;
            }
            int l=index++;
            auto & s=stages[l];
            s.gate=e.probe->records.at(l).input->src[0];
            s.up=node;
            s.oracle=oracle;
            if (profile) {
                s.cutoff=profile[l];
                if (*std::max_element(s.cutoff.begin(),s.cutoff.end())==0) {
                    ggml_graph_add_node(graph,node);
                    continue;
                }
            }
            ++replaced;
            if (node->op!=GGML_OP_MUL_MAT || node->src[0]->type!=GGML_TYPE_Q4_K ||
                !ggml_is_contiguous(node->src[0]) || !ggml_is_contiguous(node->src[1]) ||
                node->src[1]->type!=GGML_TYPE_F32 || ggml_nelements(node->src[1])!=width ||
                node->type!=GGML_TYPE_F32 || ggml_nelements(node)!=intermediate ||
                s.gate->type!=GGML_TYPE_F32 || ggml_nelements(s.gate)!=intermediate ||
                !ggml_is_contiguous(s.gate) || !ggml_is_contiguous(node) ||
                s.gate->op!=GGML_OP_UNARY || ggml_get_unary_op(s.gate)!=GGML_UNARY_OP_SILU)
                throw std::runtime_error("unexpected FFN");
            bool ready=false;
            for (int j=0;j<i;j++) if (ggml_graph_node(body,j)==s.gate) ready=true;
            if (!ready) throw std::runtime_error("gate scheduled too late");
            auto replace=[&](ggml_custom_op_t fn,ggml_tensor * op) {
                ggml_tensor * args[]={op->src[1],s.gate};
                auto * exec=ggml_custom_4d(ctx.get(),GGML_TYPE_F32,ggml_nelements(op),1,1,1,
                                         args,fn==stage::project?1:2,fn,GGML_N_TASKS_MAX,&s);
                exec->data=op->data;
                exec->flags|=GGML_TENSOR_FLAG_COMPUTE;
                ggml_graph_add_node(graph,exec);
            };
            // Oracle evaluates all rows with stock GGML, then zeros the mask.
            if (oracle) ggml_graph_add_node(graph,node);
            replace(stage::fire,node);
            if (l==1 && !oracle) {
                if (i+2>=n) throw std::runtime_error("down graph");
                auto * product=ggml_graph_node(body,++i);
                auto * down=ggml_graph_node(body,++i);
                if (product!=e.probe->records.at(l).input || down->op!=GGML_OP_MUL_MAT ||
                    down->src[1]!=product || down->src[0]!=e.probe->records.at(l).weight ||
                    ggml_nelements(down)!=width || down->type!=GGML_TYPE_F32 || !ggml_is_contiguous(down))
                    throw std::runtime_error("down layout");
                s.down=down;
                ggml_graph_add_node(graph,product);
                replace(stage::project,down);
            }
        }
        if (index!=layers) throw std::runtime_error("missing FFN");
        plan=ggml_graph_plan(graph,e.active,e.pool.get());
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
};
result run(engine & e,schedule * path,const std::vector<int> & prompt,const std::vector<int> & target,int limit,bool check) {
    auto * normal=e.graph;
    auto base=e.plan;
    if (path) for (int i=0;i<layers;i++) {
        auto & s=path->stages[i];
        s.calls=s.trim=0;
        s.skipped.fill(0);
    }
    result r;
    r.ids.reserve(limit);
    auto begin=clock_type::now(),first=begin,last=begin;
    e.run(prompt,limit,false,[&](int id,int) {
        if (id<0) return true;
        last=clock_type::now();
        if (r.ids.empty()) {
            first=last;
            if (path) {e.graph=path->graph;e.plan=path->plan;}
        } else r.faults+=e.phases[2]+e.phases[3];
        r.ids.push_back(id);
        if (check || !target.empty()) {
            auto * logits=static_cast<float *>(e.logits->data);
            r.logits.emplace_back(logits,logits+vocab);
        }
        return true;
    },target.empty()?nullptr:target.data());
    e.graph=normal;
    if (path) e.plan=base;
    if (int(r.ids.size())!=limit) throw std::runtime_error("short run");
    r.total=std::chrono::duration<double>(last-begin).count();
    r.decode=std::chrono::duration<double>(last-first).count();
    int calls=0;
    if (path) for (int i=0;i<layers;i++) {
        auto & s=path->stages[i];
        calls+=s.calls;
        for (int v:s.skipped) r.skip+=v;
        r.trim+=s.trim;
    }
    if (path && calls!=path->replaced*(limit-1)) throw std::runtime_error("missing calls");
    return r;
}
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
    if (argc!=3) throw std::runtime_error("usage: check-gate model.gguf thresholds.bin < prompts.ids");
    auto close=[](FILE * f){std::fclose(f);};
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    std::vector<thresholds> profiles(2*layers);
    std::ifstream in(argv[2],std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(profiles.data()),profiles.size()*sizeof(thresholds)) || in.peek()!=EOF)
        throw std::runtime_error("profiles");
    for (auto & a:profiles) for (float v:a) if (!std::isfinite(v) || v<0) throw std::runtime_error("threshold");
    engine e(fileno(f.get()),5,512,false,true);
    std::string line;
    std::getline(std::cin,line);
    auto warm=parse(line);
    auto original=run(e,nullptr,warm,{},6,true);
    schedule dense_path(e,nullptr),few(e,profiles.data()),many(e,profiles.data()+layers);
    schedule * paths[]={nullptr,&dense_path,&few,&many};
    auto verify=[](const result & a,const result & b) {
        if (a.ids!=b.ids || a.logits.size()!=b.logits.size()) throw std::runtime_error("verification IDs");
        for (size_t t=0;t<a.logits.size();t++) if (std::memcmp(a.logits[t].data(),b.logits[t].data(),vocab*sizeof(float)))
            throw std::runtime_error("verification logits");
    };
    verify(original,run(e,&dense_path,warm,{},6,true));
    for (int m=2;m<=3;m++) {
        schedule oracle(e,profiles.data()+(m-2)*layers,true);
        auto test=run(e,paths[m],warm,{},6,true);
        verify(run(e,&oracle,warm,{},6,true),test);
        std::cerr<<"verified layers="<<paths[m]->replaced<<" rows="<<test.skip<<" tail="<<test.trim<<std::endl;
    }
    int free_id=0,score_id=0;
    std::cout<<std::setprecision(12)<<"type,sample,pass,mode,n,total,decode,faults,skip,trim,nll,klA,ids"<<std::endl;
    while (std::getline(std::cin,line)) {
        auto at=line.find('|');
        auto prompt=parse(line.substr(0,at));
        bool score=at!=std::string::npos;
        auto target=score?parse(line.substr(at+1)):std::vector<int>{};
        int s=score?score_id++:free_id++;
        bool extended=!score && s==4;
        std::array<result,4> res;
        constexpr int sequence[]={0,1,3,2};
        for (int pass=0;pass<4;pass++) {
            int m=(score||extended)?pass:(sequence[pass]+s)%4;
            if (extended && m==1) continue;
            auto & r=res[m];
            r=run(e,paths[m],prompt,target,score?int(target.size()):(extended?128:24),false);
            double loss=0,ka=0;
            if (score) for (size_t t=1;t<target.size();t++) {
                const auto & v=r.logits[t];
                loss+=logsum(v)-v[target[t]];
                if (m) ka+=kl(res[0].logits[t],v);
            }
            std::cout<<(score?"score":extended?"long":"free")<<','<<s+1<<','<<pass+1<<','<<char('A'+m)<<','
                     <<r.ids.size()-1<<','<<(score?0:r.total)<<','<<(score?0:r.decode)
                     <<','<<r.faults<<','<<r.skip<<','<<r.trim<<','<<loss<<','<<ka<<',';
            for (size_t j=0;j<r.ids.size();j++) std::cout<<(j?" ":"")<<r.ids[j];
            std::cout<<std::endl;
        }
        if (!extended) verify(res[0],res[1]);
        for (auto & r:res) if (!r.ids.empty() && r.ids.front()!=res[0].ids.front()) throw std::runtime_error("T1");
    }
    std::cerr<<"PASS free="<<free_id<<" scored="<<score_id<<std::endl;
    return free_id==5 && score_id==6 ? 0 : 1;
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
