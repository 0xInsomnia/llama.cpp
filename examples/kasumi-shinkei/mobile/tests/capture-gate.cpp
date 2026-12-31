// Host only. Read both operands immediately before each SwiGLU product.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <sstream>
namespace {
struct tap {
    float marker=0;
    std::array<float,intermediate> a{},b{};
    int calls=0;
    static void copy(ggml_tensor * dst,int ith,int,void * user) {
        if (ith) return;
        auto & t=*static_cast<tap *>(user);
        std::memcpy(t.a.data(),dst->src[0]->data,sizeof(t.a));
        std::memcpy(t.b.data(),dst->src[1]->data,sizeof(t.b));
        t.calls++;
    }
};
}
int main(int argc,char ** argv) try {
    if (argc!=3) throw std::runtime_error("usage: capture-gate model.gguf temporary.bin < prompts.ids");
    auto close=[](FILE * f){std::fclose(f);};
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close),out(std::fopen(argv[2],"wb"),close);
    if (!f || !out) throw std::runtime_error("file");
    engine e(fileno(f.get()),5,512,false,true);
    auto taps=std::make_unique<tap[]>(layers);
    arena ctx(ggml_init({2u<<20,nullptr,true}),ggml_free);
    if (!ctx) throw std::runtime_error("arena");
    auto * base=e.graph;
    int n=ggml_graph_n_nodes(base),layer=0;
    auto * g=ggml_new_graph_custom(ctx.get(),n+layers+1,false);
    for (int i=0;i<n;i++) {
        auto * op=ggml_graph_node(base,i);
        if (layer<layers && op==e.probe->records.at(layer).input) {
            auto & t=taps[layer++];
            ggml_tensor * args[]={op->src[0],op->src[1]};
            if (args[0]->op!=GGML_OP_UNARY || ggml_get_unary_op(args[0])!=GGML_UNARY_OP_SILU ||
                args[1]->op!=GGML_OP_MUL_MAT) throw std::runtime_error("input");
            for (auto * a:args) if (!ggml_is_contiguous(a) || ggml_nelements(a)!=intermediate ||
                a->type!=GGML_TYPE_F32) throw std::runtime_error("shape");
            auto * node=ggml_custom_4d(ctx.get(),GGML_TYPE_F32,1,1,1,1,args,2,tap::copy,GGML_N_TASKS_MAX,&t);
            node->data=&t.marker;
            node->flags|=GGML_TENSOR_FLAG_COMPUTE;
            ggml_graph_add_node(g,node);
        }
        ggml_graph_add_node(g,op);
    }
    if (layer!=layers) throw std::runtime_error("layers");
    e.graph=g;
    int s=0;
    std::string line;
    while (std::getline(std::cin,line) && line.find('|')==std::string::npos) {
        std::istringstream input(line);
        std::vector<int> prompt; int id;
        while(input>>id) prompt.push_back(id);
        if (!input.eof() || prompt.empty()) throw std::runtime_error("prompt");
        int limit=s?24:16,t=0;
        e.run(prompt,limit,false,[&](int token,int) {
            if (token<0) return true;
            for (int i=0;i<layers;i++) {
                auto & p=taps[i];
                auto * v=static_cast<const float *>(e.probe->records.at(i).input->data);
                if (!p.calls) throw std::runtime_error("missing capture");
                p.calls=0;
                for (int j=0;j<intermediate;j++) if (p.a[j]*p.b[j]!=v[j] || !std::isfinite(v[j]))
                    throw std::runtime_error("product mismatch");
                for (const auto * a:{&p.a,&p.b}) if (std::fwrite(a->data(),sizeof(float),intermediate,out.get())!=intermediate)
                    throw std::runtime_error("write");
            }
            ++t;
            return true;
        });
        if (t!=limit) throw std::runtime_error("short run");
        ++s;
    }
    e.graph=base;
    if (s!=5 || std::fflush(out.get())) throw std::runtime_error("incomplete");
    std::cerr<<"PASS: all 36 captured products match the graph\n";
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
