// Replay complete feed-forward blocks on the same captured residual inputs.
#include "layout-stage.h"
namespace {
using vector_t=std::array<float,width>;
using captures=std::array<std::vector<vector_t>,layers>;
captures collect(engine & e,const layout & pack) {
    auto * base=e.graph;
    int n=ggml_graph_n_nodes(base);
    arena ctx{ggml_init({3u<<20,nullptr,true}),ggml_free};
    if (!ctx) throw std::runtime_error("capture");
    auto * g=ggml_new_graph_custom(ctx.get(),n+layers+1,false);
    std::array<vector_t,layers> last{};
    int index=0;
    for (int i=0;i<n;i++) {
        auto * op=ggml_graph_node(base,i);
        if (index<layers && op==e.probe->records.at(index).input->src[0]->src[0]) {
            int l=index++;
            if (pack.data[l].gate) {
                auto * y=op->src[1];
                if (y->type!=GGML_TYPE_F32 || ggml_nelements(y)!=width || !ggml_is_contiguous(y))
                    throw std::runtime_error("input size");
                auto * copy=ggml_dup(ctx.get(),y);
                copy->data=last[l].data();
                copy->flags|=GGML_TENSOR_FLAG_COMPUTE;
                ggml_graph_add_node(g,copy);
            }
        }
        ggml_graph_add_node(g,op);
    }
    if (index!=layers) throw std::runtime_error("missing layers");
    e.graph=g;
    captures data;
    std::string line;
    if (!std::getline(std::cin,line)) throw std::runtime_error("missing calibration");
    for (int i=0;i<4;i++) {
        if (!std::getline(std::cin,line)) throw std::runtime_error("missing prompt");
        int t=0;
        e.run(parse(line),24,false,[&](int id,int) {
            if (id>=0 && ++t>1)
                for (int l=0;l<layers;l++) if (pack.data[l].gate) data[l].push_back(last[l]);
            return true;
        });
        if (t!=24) throw std::runtime_error("short run");
    }
    e.graph=base;
    e.active=0;
    e.prepare();
    return data;
}

struct block {
    arena ctx{ggml_init({2u<<20,nullptr,false}),ggml_free};
    stage first,last;
    ggml_tensor * dst=nullptr;
    ggml_cgraph * graph=nullptr;
    ggml_cplan plan{};
    std::vector<uint8_t> work;
    block(engine & e,const layout & pack,const thresholds & profile,int l,int mode) {
        const auto & rec=e.probe->records.at(l);
        const auto & p=pack.data[l];
        bool ordered=mode>=2,stock=mode==0 || mode==5;
        auto * c=ctx.get();
        if (!c) throw std::runtime_error("block");
        first.input=ggml_new_tensor_1d(c,GGML_TYPE_F32,width);
        auto * gate=ordered?p.gate:rec.input->src[0]->src[0]->src[0];
        first.gate=ggml_silu(c,ggml_mul_mat(c,gate,first.input));
        first.up=ordered?p.up:rec.input->src[1]->src[0];
        first.cutoff=ordered?p.cutoff:profile;
        first.dense=mode==2;
        ggml_tensor * args[]={first.input,first.gate};
        auto * up=stock?ggml_mul_mat(c,first.up,first.input):
            ggml_custom_4d(c,GGML_TYPE_F32,intermediate,1,1,1,args,2,stage::fire,GGML_N_TASKS_MAX,&first);
        last.product=ggml_mul(c,first.gate,up);
        last.down=ordered?p.down:rec.weight;
        last.dense=mode==2 || mode==4; // E uses the D mask but reads every down column.
        ggml_tensor * src[]={last.product};
        dst=stock?ggml_mul_mat(c,last.down,last.product):
            ggml_custom_4d(c,GGML_TYPE_F32,width,1,1,1,src,1,stage::project,GGML_N_TASKS_MAX,&last);
        graph=ggml_new_graph_custom(c,32,false);
        ggml_build_forward_expand(graph,dst);
        plan=ggml_graph_plan(graph,e.active,e.pool.get());
        work.resize(plan.work_size);
        plan.work_data=work.data();
    }
    long long apply(const vector_t & x) {
        std::memcpy(first.input->data,x.data(),sizeof(x));
        auto start=clock_type::now();
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("compute");
        return std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now()-start).count();
    }
    void check(const block & other) const {
        if (std::memcmp(dst->data,other.dst->data,sizeof(vector_t))) throw std::runtime_error("block parity");
    }
};
double difference(const block & ref,const block & test) {
    auto * a=static_cast<const float *>(ref.dst->data);
    auto * b=static_cast<const float *>(test.dst->data);
    double p=0,se=0;
    for (int i=0;i<width;i++) {
        double x=a[i],d=x-b[i];
        p+=x*x;
        se+=d*d;
    }
    if (!(p>0) || !std::isfinite(se)) throw std::runtime_error("invalid result");
    return std::sqrt(se/p);
}
void benchmark(engine & e,const layout & pack,const thresholds & profile,int l,const std::vector<vector_t> & rows,
               const permutation & mapping) {
    std::array<std::unique_ptr<block>,6> ops;
    for (int m=0;m<6;m++) ops[m]=std::make_unique<block>(e,pack,profile,l,m);
    if (rows.size()!=92) throw std::runtime_error("size");
    for (auto & op:ops) op->apply(rows.front());
    constexpr int order[]={0,1,5,2,4,3};
    int t=0;
    for (auto & x:rows) {
        std::array<std::array<long long,6>,6> timing;
        for (int round=0;round<6;round++) {
            for (int pos:order) {
                int m=(pos+round+t)%6;
                timing[m][round]=ops[m]->apply(x);
            }
            ops[2]->check(*ops[5]);
            ops[3]->check(*ops[4]);
        }
        // A/C and B/D must agree before the down projection, once the row
        // permutation is undone. This also checks the moved gate thresholds.
        for (int m:{0,1}) {
            auto * original=static_cast<const float *>(ops[m]->last.product->data);
            auto * moved=static_cast<const float *>(ops[m+2]->last.product->data);
            for (int j=0;j<intermediate;j++) {
                if (mapping[j]<0 || mapping[j]>=intermediate || moved[j]!=original[mapping[j]])
                    throw std::runtime_error("product permutation");
            }
        }
        std::cout<<l+1<<','<<t/23+1<<','<<t%23+2;
        for (auto & times:timing) {
            std::sort(times.begin(),times.end());
            std::cout<<','<<(times[2]+times[3])*0.5;
        }
        for (int m:{1,2,3}) std::cout<<','<<difference(*ops[0],*ops[m]);
        std::cout<<','<<difference(*ops[2],*ops[3])<<'\n';
        ++t;
    }
    std::cerr<<"checked layer="<<l+1<<" inputs="<<t<<std::endl;
}
}
int main(int argc,char ** argv) try {
    if (argc!=5) throw std::runtime_error("usage: check-layout-block model.gguf thresholds.bin layout.bin q6|q8 < gate.ids");
    auto close=[](FILE * f){std::fclose(f);};
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    std::vector<thresholds> profiles(2*layers);
    std::ifstream in(argv[2],std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(profiles.data()),profiles.size()*sizeof(thresholds)) || in.peek()!=EOF)
        throw std::runtime_error("profiles");
    for (auto & a:profiles) for (float v:a) if (!std::isfinite(v) || v<0) throw std::runtime_error("threshold");
    engine e(fileno(f.get()),5,512,false,true);
    std::string format=argv[4];
    if (format!="q8" && format!="q6") throw std::runtime_error("format");
    layout pack(e,profiles.data(),argv[3],format=="q8"?GGML_TYPE_Q8_0:GGML_TYPE_Q6_K);
    auto rows=collect(e,pack);
    std::cout<<std::setprecision(10)<<"layer,prompt,token,A_ns,B_ns,C_ns,D_ns,E_ns,F_ns,B_A,C_A,D_A,D_C\n";
    std::ifstream orders(argv[3],std::ios::binary);
    for (int l=0;l<layers;l++) {
        permutation mapping;
        if (!orders.read(reinterpret_cast<char *>(mapping.data()),sizeof(mapping)))
            throw std::runtime_error("layout readback");
        if (pack.data[l].gate) benchmark(e,pack,profiles[l],l,rows[l],mapping);
    }
    std::cerr<<"PASS isolated FFN"<<std::endl;
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
