// Q4 dense reference. Copy the operands immediately before each SwiGLU product.
#define SHINKEI_WINDOW_HELPERS_ONLY
#include "check-window-live.cpp"

namespace {
struct capture {
    std::array<float,intermediate> gate,up;
    float marker=0;
    int calls=0;
    static void copy(ggml_tensor * dst,int ith,int,void * user) {
        if (ith) return;
        auto & s=*static_cast<capture *>(user);
        std::memcpy(s.gate.data(),dst->src[0]->data,sizeof(s.gate));
        std::memcpy(s.up.data(),dst->src[1]->data,sizeof(s.up));
        ++s.calls;
    }
};
}

int main(int argc,char ** argv) try {
    if (argc!=4) throw std::runtime_error("usage: capture-impulses model cache trace.bin < combined.ids");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    engine e(fd,1,128,false,false,false,window_path::adaptive,true);
    close(fd);
    e.attach_q4(argv[2],true); // also validates shapes, ordering and gate operations
    auto close_file=[](FILE * f){ std::fclose(f); };
    std::unique_ptr<FILE,decltype(close_file)> out(std::fopen(argv[3],"wb"),close_file);
    if (!out) throw std::runtime_error("file");
    auto taps=std::make_unique<capture[]>(layers);
    auto * base=e.graph;
    int n=ggml_graph_n_nodes(base),layer=0;
    auto * g=ggml_new_graph_custom(e.scratch.get(),n+layers+1,false);
    for (int i=0;i<n;i++) {
        auto * op=ggml_graph_node(base,i);
        ggml_graph_add_node(g,op);
        if (op->op!=GGML_OP_MUL_MAT || !std::strstr(op->src[0]->name,".mlp.up_proj.weight")) continue;
        auto & t=taps[layer++];
        ggml_tensor * args[]={ggml_graph_node(base,i+1)->src[0],op};
        auto * node=ggml_custom_4d(e.scratch.get(),GGML_TYPE_F32,1,1,1,1,args,2,capture::copy,1,&t);
        node->data=&t.marker;
        node->flags|=GGML_TENSOR_FLAG_COMPUTE;
        ggml_graph_add_node(g,node);
    }
    if (layer!=layers) throw std::runtime_error("layers");
    e.graph=g;
    int count=0;
    std::string line;
    while (std::getline(std::cin,line)) {
        auto sep=line.find('|');
        bool fixed=sep!=std::string::npos;
        if (fixed!=(count>=4)) throw std::runtime_error("expected four calibration then six fixed cases");
        auto prompt=parse(line.substr(0,sep));
        auto target=fixed ? parse(line.substr(sep+1)) : std::vector<int>{};
        if (fixed && target.size()!=32) throw std::runtime_error("target");
        int step=0;
        e.run(prompt,17,false,[&](int id,int) {
            if (id<0) return true;
            for (int i=0;i<layers;i++) {
                auto & p=taps[i];
                if (step) {
                    if (p.calls!=1) throw std::runtime_error("capture count");
                    for (auto * a:{&p.gate,&p.up})
                        if (std::fwrite(a->data(),sizeof(float),intermediate,out.get())!=intermediate)
                            throw std::runtime_error("write");
                }
                p.calls=0;
            }
            ++step;
            return true;
        },fixed ? target.data() : nullptr,0,0,true);
        if (step!=17 || e.events->steps) throw std::runtime_error("incomplete dense run");
        ++count;
    }
    if (count!=10 || std::fflush(out.get())) throw std::runtime_error("incomplete file");
} catch (const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
