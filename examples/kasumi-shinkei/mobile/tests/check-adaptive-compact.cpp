// FP16 recurrent storage, 512 slots. Compare C and D across thread changes.
#define SHINKEI_WINDOW_HELPERS_ONLY
#include "check-window-live.cpp"

int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-adaptive-compact think.gguf < window.ids");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    engine c(fd,5,512,false,false,true,window_path::prefix);
    engine d(fd,5,512,false,false,true,window_path::adaptive);
    close(fd);
    std::string line;
    std::vector<std::vector<int>> inputs;
    while (std::getline(std::cin,line)) inputs.push_back(parse(line));
    if (inputs.size()!=8) throw std::runtime_error("expected warmup plus seven inputs");
    auto run=[&](std::vector<int> prompt,int n,bool reuse,int threads) {
        c.requested=d.requested=threads;
        auto a=generate(c,prompt,n,reuse);
        auto b=generate(d,prompt,n,reuse);
        verify(c,d,a,b);
    };
    run(inputs[7],14,false,5); // stop just below the local threshold
    auto prompt=c.processed;
    prompt.insert(prompt.end(),inputs[1].begin(),inputs[1].end());
    run(prompt,8,true,4); // 4-column block straddles the local threshold
    prompt=c.processed;
    prompt.insert(prompt.end(),inputs[2].begin(),inputs[2].end());
    run(prompt,8,true,5);
    run(inputs[3],8,false,2); // reset to C after using B
    std::cerr<<"PASS compact state and thread changes"<<std::endl;
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
