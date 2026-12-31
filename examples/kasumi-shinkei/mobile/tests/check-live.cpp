// Host-only free generation. No replay. All three methods use the same
// inspection graph, one thread pool and one model instance.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <sstream>

namespace {
using clock_type=std::chrono::steady_clock;
double elapsed(clock_type::time_point t) {
    return std::chrono::duration<double>(clock_type::now()-t).count();
}
std::vector<int> read_prompt(const std::string & line) {
    std::istringstream input(line);
    std::vector<int> ids;
    int id;
    while (input>>id) ids.push_back(id);
    if (!input.eof() || ids.empty()) throw std::runtime_error("invalid prompt");
    return ids;
}
}
int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-live MODEL.gguf < prompts.ids");
    auto close=[](FILE * f){ std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    engine e(fileno(f.get()),5,512,false,true);
    e.prefer_fast=false;
    std::string line;
    if (!std::getline(std::cin,line)) throw std::runtime_error("missing calibration");
    auto calibration=read_prompt(line);
    auto keep=[](int,int){ return true; };
    e.run(calibration,1,false,keep);
    auto start=clock_type::now();
    e.collect=true;
    e.pairs=std::make_unique<shinkei::lab::paired_inputs>();
    e.run(calibration,16,false,keep);
    double learn=elapsed(start);
    start=clock_type::now();
    e.collect=false;
    e.stripes=std::make_unique<shinkei::lab::stripe_decode>(e.graph,*e.probe,*e.pairs,e.interrupted);
    e.pairs.reset();
    double pack=elapsed(start);
    std::cerr<<"calibration="<<learn<<" pack="<<pack<<" bytes="<<e.stripes->bytes<<std::endl;
    int sample=0;
    std::cout<<"prompt,pass,method,tokens,total_s,decode_s,skip3,skip4,first_change_vs_A\n";
    while (std::getline(std::cin,line)) {
        auto prompt=read_prompt(line);
        if (prompt==calibration) throw std::runtime_error("calibration reused");
        std::array<std::vector<int>,3> ref;
        int offset=sample++%3;
        for (int pass=0;pass<6;pass++) {
            int m=(offset+(pass<3 ? pass : 5-pass))%3;
            std::vector<int> ids;
            auto begin=clock_type::now(),first=begin,last=begin;
            e.run(prompt,32,false,[&](int id,int) {
                if (id>=0) {
                    last=clock_type::now();
                    if (ids.empty()) first=last;
                    ids.push_back(id);
                }
                return true;
            },nullptr,0,m);
            double total=elapsed(begin);
            if (ids.size()!=32) throw std::runtime_error("short sample");
            if (pass<3) ref[m]=ids;
            else if (ids!=ref[m]) throw std::runtime_error("non-repeatable choices");
            if (!ref[1].empty() && !ref[2].empty() && ref[1]!=ref[2])
                throw std::runtime_error("B/C mismatch");
            if (m) for (auto & stage:e.stripes->stages) {
                if (stage.calls!=31 || stage.silent<0 || stage.silent>31*2432 || (m==1 && stage.silent))
                    throw std::runtime_error("projection counters");
            }
            int change=-1;
            if (!ref[0].empty()) {
                change=0;
                for (int i=0;i<32;i++) if (ids[i]!=ref[0][i]) {change=i+1; break;}
            }
            std::cout<<sample<<','<<pass+1<<','<<char('A'+m)<<','<<ids.size()<<','<<total<<','
                     <<std::chrono::duration<double>(last-first).count()<<','
                     <<(m==2 ? e.stripes->stages[0].silent : 0)<<','
                     <<(m==2 ? e.stripes->stages[1].silent : 0)<<','<<change<<std::endl;
        }
    }
    return sample ? 0 : 1;
} catch (const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
