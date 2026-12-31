// Isolated paired timings on held-out activations, with a dense integer oracle.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include "host-int8.h"
#include <sstream>
namespace {
std::vector<int> read_ids() {
    std::string line;
    std::getline(std::cin,line);
    std::istringstream input(line);
    std::vector<int> ids;
    int id;
    while (input>>id) ids.push_back(id);
    if (!input.eof() || ids.empty()) throw std::runtime_error("input");
    return ids;
}
output_row reference(const ffn_lab & w,const input_row & x,bool prune) {
    output_row out{};
    for (int b=0;b<parts;b++) {
        vector128 v;
        float scale=encode(x.data()+b*tile,v);
        if (prune) for (int k=0;k<tile;k+=4) {
            auto * idx=w.perm[b].data()+k;
            bool small=true;
            for (int j=0;j<4;j++) if (v[idx[j]] < -1 || v[idx[j]] > 1) small=false;
            if (small) for (int j=0;j<4;j++) v[idx[j]]=0;
        }
        for (int row=0;row<width;row++) {
            int k=(row/tile)*parts+b;
            const auto & weights=w.plain[k][row%tile];
            int sum=0;
            for (int i=0;i<tile;i++) sum+=int(weights[i])*int(v[i]);
            out[row]+=sum*(scale*w.weight_scale[k]);
        }
    }
    return out;
}
void measure(engine & e,int layer,const std::vector<input_row> & data) {
    orders perm;
    for (int b=0;b<parts;b++) {
        event_history h;
        for (int i=0;i<16;i++) {
            vector128 v;
            encode(data[i].data()+b*tile,v);
            h.add(v);
        }
        perm[b]=h.order();
    }
    ffn_lab w(e.probe->records.at(layer-1),e.interrupted,perm.data());
    job j(w,false);
    arena ctx(ggml_init({2u<<20,nullptr,false}),ggml_free);
    if (!ctx) throw std::runtime_error("arena");
    auto * shape=ggml_new_tensor_1d(ctx.get(),GGML_TYPE_F32,width);
    auto * dst=ggml_map_custom1(ctx.get(),shape,job::run,GGML_N_TASKS_MAX,&j);
    auto * graph=ggml_new_graph_custom(ctx.get(),8,false);
    ggml_build_forward_expand(graph,dst);
    auto plan=ggml_graph_plan(graph,e.active,e.pool.get());
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data=work.data();
    auto apply=[&](int m,const input_row & x) {
        j.prepare(m==0 ? all : zeros,x,m==2);
        if (ggml_graph_compute(graph,&plan)!=GGML_STATUS_SUCCESS) throw std::runtime_error("compute");
    };
    for (int t=2;t<=24;t++) {
        const auto & x=data.at(15+t);
        auto exact=reference(w,x,false),approx=reference(w,x,true);
        for (int r=0;r<12;r++) {
            int order[]={0,1,2};
            for (int i=0;i<(r+t)%6;i++) std::next_permutation(order,order+3);
            apply(0,x);
            long long times[3];
            for (int m:order) {
                auto begin=timer::now();
                apply(m,x);
                times[m]=std::chrono::duration_cast<std::chrono::nanoseconds>(timer::now()-begin).count();
                const auto & expected=m==2 ? approx : exact;
                if (std::memcmp(expected.data(),dst->data,sizeof(output_row)))
                    throw std::runtime_error("scalar mismatch");
            }
            std::cout<<layer<<','<<t<<','<<r<<','<<times[0]<<','<<times[1]<<','<<times[2]<<'\n';
        }
    }
}
}
int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-pruning-kernel MODEL.gguf < prompts.ids");
    auto close=[](FILE * f){ std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    engine e(fileno(f.get()),5,512,false,true);
    std::array<std::vector<input_row>,2> data;
    for (int n:{16,24}) {
        auto prompt=read_ids();
        e.run(prompt,n,false,[&](int token,int) {
            if (token>=0) for (int i=0;i<2;i++) {
                data[i].emplace_back();
                std::memcpy(data[i].back().data(),e.probe->records.at(i+2).input->data,sizeof(input_row));
            }
            return true;
        });
        if (e.projections!=n) throw std::runtime_error("short run");
    }
    std::cout<<"layer,token,round,B,C,D\n";
    for (int i=0;i<2;i++) measure(e,i+3,data[i]);
    std::cerr<<"PASS: all rows match independent scalar sums\n";
} catch(const std::exception & x) {
    std::cerr<<x.what()<<'\n';
    return 1;
}
