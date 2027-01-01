// Fixed multi-turn workloads cross both adaptive thresholds and reset the caches.
#define SHINKEI_WINDOW_HELPERS_ONLY
#include "check-window-live.cpp"

int main(int argc,char ** argv) try {
    bool reverse=argc==3 && !std::strcmp(argv[2],"--reverse");
    if (argc!=2 && !reverse) throw std::runtime_error("usage: check-wide think.gguf [--reverse] < window.ids");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    engine c(fd,5,512,false,false,false,window_path::adaptive);
    engine d(fd,5,512,false,false,false,window_path::adaptive,true);
    close(fd);
    std::cerr<<"metadata "<<ggml_used_mem(c.scratch.get())<<" / "<<ggml_used_mem(d.scratch.get())
             <<" bytes, wide nodes "<<ggml_graph_n_nodes(d.wide.graph)<<" tail nodes "<<ggml_graph_n_nodes(d.tail.graph)<<std::endl;
    std::string line;
    std::vector<std::vector<int>> inputs;
    while (std::getline(std::cin,line)) inputs.push_back(parse(line));
    if (inputs.size()!=8) throw std::runtime_error("expected warmup plus seven inputs");
    std::cout<<std::setprecision(12)<<"turn,first,reused,prompt,prefill,generated,mode,initial,decode,total,faults,ids"<<std::endl;
    int turn=0;
    auto run=[&](const std::vector<int> & prompt,int n,bool reuse) {
        const int skip=reuse ? int(c.processed.size()) : 0;
        bool first_wide=reverse!=(turn%2!=0);
        trace a,b;
        if (first_wide) { b=generate(d,prompt,n,reuse); a=generate(c,prompt,n,reuse); }
        else { a=generate(c,prompt,n,reuse); b=generate(d,prompt,n,reuse); }
        const int remaining=int(prompt.size())-skip-1;
        if (c.wide_blocks || c.tail_blocks || d.wide_blocks!=remaining/8 || d.tail_blocks!=(remaining%4)/2 ||
                a.prefill!=4*(remaining/4) || b.prefill!=2*(remaining/2))
            throw std::runtime_error("prompt block count");
        verify(c,d,a,b,false);
        if (turn) for (auto * r:{&a,&b}) {
            std::cout<<turn<<','<<(first_wide?'8':'4')<<','<<skip<<','<<prompt.size()<<','<<r->prefill
                     <<','<<n<<','<<(r==&a?'4':'8')<<','<<r->initial<<','<<r->decode<<','<<r->total<<','<<r->faults<<',';
            for (int j=0;j<n;++j) std::cout<<(j?" ":"")<<r->ids[j];
            std::cout<<std::endl;
        }
        ++turn;
    };
    run(inputs[0],4,false);
    // Each turn retains every prior processed token and appends the next
    // fixed tokenized prompt. These are replay inputs, not a chat template.
    for (int i:{1,2,3,4,5,6,7,1,2}) {
        auto prompt=turn==1 ? std::vector<int>{} : c.processed;
        prompt.insert(prompt.end(),inputs[i].begin(),inputs[i].end());
        run(prompt,16,turn!=1);
    }
    run(inputs[3],16,false);
    std::cerr<<"PASS all logits, IDs, state, KV, reuse and reset"<<std::endl;
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
