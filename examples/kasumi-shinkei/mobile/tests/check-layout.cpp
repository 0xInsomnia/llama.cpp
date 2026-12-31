// Host only. Keep the prompt graph and the GGUF unchanged.
#include "layout-stage.h"

namespace {
struct schedule {
    arena ctx{ggml_init({3u<<20,nullptr,true}),ggml_free};
    std::unique_ptr<stage[]> stages{new stage[layers]};
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    int replaced=0;
    schedule(engine & e,const layout & pack,const thresholds * profile,bool ordered,bool dense,bool oracle=false) {
        if (!ctx || e.active!=5) throw std::runtime_error("configuration");
        auto * body=e.graph;
        int n=ggml_graph_n_nodes(body),index=0;
        graph=ggml_new_graph_custom(ctx.get(),n+layers+1,false);
        // All replacement operations alias only their original result slots.
        auto add=[&](ggml_tensor * op, ggml_tensor * original) {
            op->data=original->data;
            op->flags|=GGML_TENSOR_FLAG_COMPUTE;
            ggml_graph_add_node(graph,op);
        };
        auto linear=[&](ggml_tensor * op,ggml_tensor * w) {
            add(ggml_mul_mat(ctx.get(),w,op->src[1]),op);
        };
        auto node_at=[&](int i) {
            if (i>=n) throw std::runtime_error("short graph");
            return ggml_graph_node(body,i);
        };
        for (int i=0;i<n;i++) {
            auto * node=node_at(i);
            if (index==layers || node!=e.probe->records.at(index).input->src[0]->src[0]) {
                ggml_graph_add_node(graph,node);
                continue;
            }
            int l=index++;
            auto & p=pack.data[l];
            if (!p.gate) {ggml_graph_add_node(graph,node);continue;}
            auto & s=stages[l];
            auto & rec=e.probe->records.at(l);
            s.product=rec.input;
            s.gate=node_at(++i);
            auto * up=node_at(++i);
            auto * product=node_at(++i);
            auto * down=node_at(++i);
            if (product!=rec.input || product->op!=GGML_OP_MUL || s.gate!=product->src[0] ||
                s.gate->op!=GGML_OP_UNARY || ggml_get_unary_op(s.gate)!=GGML_UNARY_OP_SILU ||
                up!=product->src[1] || down->op!=GGML_OP_MUL_MAT || down->src[1]!=product ||
                down->src[0]!=rec.weight || up->src[1]!=node->src[1] || ggml_nelements(product)!=intermediate ||
                ggml_nelements(down)!=width || ggml_nelements(up->src[1])!=width)
                throw std::runtime_error("unexpected FFN order");
            for (auto * op:{node,s.gate,up,product,down,up->src[1]})
                if (op->type!=GGML_TYPE_F32 || !ggml_is_contiguous(op)) throw std::runtime_error("shape");
            s.input=up->src[1];
            s.up=ordered?p.up:up->src[0];
            s.down=ordered?p.down:down->src[0];
            s.cutoff=ordered?p.cutoff:profile[l];
            s.oracle=oracle;
            s.dense=dense;
            ++replaced;
            auto custom=[&](ggml_custom_op_t fn,ggml_tensor * op) {
                ggml_tensor * args[]={op->src[1],s.gate};
                add(ggml_custom_4d(ctx.get(),GGML_TYPE_F32,ggml_nelements(op),1,1,1,
                                     args,fn==stage::project?1:2,fn,GGML_N_TASKS_MAX,&s),op);
            };
            linear(node,ordered?p.gate:node->src[0]);
            ggml_graph_add_node(graph,s.gate);
            if (oracle) linear(up,s.up);
            custom(stage::fire,up);
            ggml_graph_add_node(graph,product);
            if (oracle) linear(down,s.down);
            else custom(stage::project,down);
        }
        if (index!=layers || !replaced) throw std::runtime_error("missing FFN");
        plan=ggml_graph_plan(graph,e.active,e.pool.get());
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
};
int answers(engine & e,const thresholds * profile,const char * file) {
    e.configure_pool("");
    e.prepare();
    layout q6(e,profile,file,GGML_TYPE_Q6_K),q8(e,profile,file,GGML_TYPE_Q8_0);
    schedule six(e,q6,profile,true,false),eight(e,q8,profile,true,false);
    schedule * paths[]={nullptr,&six,&eight};
    auto * base=e.graph;
    auto plan=e.plan;
    int sample=0;
    std::string line;
    std::cout<<"task,mode,ids"<<std::endl;
    while (std::getline(std::cin,line)) {
        auto prompt=parse(line);
        ++sample;
        int first=-1;
        for (auto * path:paths) {
            std::vector<int> ids;
            if (path) for (int i=0;i<layers;i++) path->stages[i].calls=0;
            e.run(prompt,24,false,[&](int id,int) {
                if (id<0) return true;
                if (ids.empty() && path) {e.graph=path->graph;e.plan=path->plan;}
                ids.push_back(id);
                return true;
            });
            e.graph=base;
            e.plan=plan;
            if (ids.empty() || (path && ids[0]!=first)) throw std::runtime_error("answer start");
            first=ids[0];
            // EOS is evaluated but is not emitted by engine::run.
            int calls=0;
            if (path) for (int i=0;i<layers;i++) calls+=path->stages[i].calls;
            if (path && calls!=path->replaced*std::min(23,int(ids.size())))
                throw std::runtime_error("missing answer steps");
            std::cout<<sample<<','<<(path==&six?"D6":path==&eight?"D8":"A")<<',';
            for (size_t j=0;j<ids.size();j++) std::cout<<(j?" ":"")<<ids[j];
            std::cout<<std::endl;
        }
    }
    return sample==6 ? 0 : 1;
}
}
int main(int argc,char ** argv) try {
    if (argc!=5) throw std::runtime_error("usage: check-layout model.gguf thresholds.bin layout.bin q6|q8|answers < prompts.ids");
    auto close=[](FILE * f){std::fclose(f);};
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    std::vector<thresholds> profiles(2*layers);
    std::ifstream in(argv[2],std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(profiles.data()),profiles.size()*sizeof(thresholds)) || in.peek()!=EOF)
        throw std::runtime_error("profiles");
    for (auto & a:profiles) for (float v:a) if (!std::isfinite(v) || v<0) throw std::runtime_error("threshold");
    engine e(fileno(f.get()),5,512,false,true);
    if (std::string(argv[4])=="answers") return answers(e,profiles.data(),argv[3]);
    std::string line;
    std::getline(std::cin,line);
    auto warm=parse(line);
    std::string format=argv[4];
    if (format!="q8" && format!="q6") throw std::runtime_error("format");
    auto original=run<schedule>(e,nullptr,warm,{},6,true);
    layout pack(e,profiles.data(),argv[3],format=="q8"?GGML_TYPE_Q8_0:GGML_TYPE_Q6_K);
    schedule native(e,pack,profiles.data(),false,false);
    schedule full(e,pack,profiles.data(),true,true);
    schedule sparse(e,pack,profiles.data(),true,false);
    schedule * paths[]={nullptr,&native,&full,&sparse};
    auto verify=[](const result & a,const result & b) {
        if (a.ids!=b.ids || a.logits.size()!=b.logits.size()) throw std::runtime_error("verification IDs");
        for (size_t t=0;t<a.logits.size();t++) if (std::memcmp(a.logits[t].data(),b.logits[t].data(),vocab*sizeof(float)))
            throw std::runtime_error("verification logits");
    };
    schedule baseline(e,pack,profiles.data(),false,true);
    verify(original,run(e,&baseline,warm,{},6,true));
    for (int m=1;m<=3;m++) {
        schedule oracle(e,pack,profiles.data(),m!=1,m==2,true);
        auto test=run(e,paths[m],warm,{},6,true);
        verify(run(e,&oracle,warm,{},6,true),test);
        std::cerr<<"verified mode="<<char('A'+m)<<" layers="<<paths[m]->replaced
                 <<" rows="<<test.skip<<" tail="<<test.trim<<std::endl;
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
        for (auto & r:res) if (!r.ids.empty() && r.ids.front()!=res[0].ids.front()) throw std::runtime_error("T1");
    }
    std::cerr<<"PASS free="<<free_id<<" scored="<<score_id<<std::endl;
    return free_id==5 && score_id==6 ? 0 : 1;
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
