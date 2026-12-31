// Host-only diagnostic. Reuse the JNI engine and the Lab quantizer without
// changing the Android build. Stdin contains one tokenized prompt per line.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <sstream>

namespace {
using namespace shinkei::lab;
struct stats {
    long blocks=0, zero=0, plain=0, pair=0, history=0, best=0, prefix=0;
};
struct block {
    std::array<unsigned,tile> seen{};
    ffn_lab::order pair{}, history{};
    void visit(const float * x,int t,stats & s) {
        vector128 a;
        encode(x,a);
        if (t<=16) {
            for (int j=0;j<tile;j++) seen[j]=(seen[j]<<1)|(a[j]!=0);
            if (t!=16) return;
            for (int j=0;j<tile;j++) pair[j]=history[j]=uint8_t(j);
            std::stable_sort(pair.begin(),pair.end(),[&](int i,int j) {
                return (seen[i]&257)<(seen[j]&257); // T8, T16
            });
            std::stable_sort(history.begin(),history.end(),[&](int i,int j) {
                int n=__builtin_popcount(seen[i]),m=__builtin_popcount(seen[j]);
                return n!=m ? n<m : seen[i]<seen[j];
            });
            return;
        }
        auto skipped=[&](const auto & perm) {
            vector128 ordered;
            for (int j=0;j<tile;j++) ordered[j]=a[perm[j]];
            event_list plan;
            plan.prepare(ordered,true);
            return event_list::groups-plan.count;
        };
        const int z=std::count(a.begin(),a.end(),0);
        const int p=skipped(pair), h=skipped(history);
        if (std::max(p,h)>z/4) throw std::runtime_error("impossible skip");
        ++s.blocks;
        s.zero+=z;
        s.plain+=ffn_lab::silent(a);
        s.pair+=p;
        s.history+=h;
        s.best+=z/4;
        int prefix=0;
        while (prefix<tile && a[history[prefix]]==0) ++prefix;
        s.prefix+=prefix/4;
    }
};
}
int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("Usage: check-events MODEL.gguf < prompts.ids");
    auto close=[](FILE * f){ std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close);
    if (!f) throw std::runtime_error("model");
    engine e(fileno(f.get()),5,512,false,true);
    std::cout<<"prompt,layer,blocks,zeros,raw_quartets,skip_two,skip_history,upper_bound,prefix\n";
    std::string line;
    int sample=0;
    while (std::getline(std::cin,line)) {
        std::istringstream input(line);
        std::vector<int> prompt;
        int id;
        while (input>>id) prompt.push_back(id);
        if (!input.eof() || prompt.empty()) throw std::runtime_error("invalid prompt");
        std::array<stats,layers> tally{};
        auto held=std::make_unique<paired_inputs>();
        std::vector<block> data(layers*ffn_lab::parts);
        int t=0;
        e.run(prompt,32,false,[&](int token,int) {
            if (token<0) return true;
            ++t;
            if (t==8 || t==16) e.probe->capture(t/8-1);
            held->append(*e.probe,t);
            for (int i=0;i<layers;i++) {
                auto * x=static_cast<const float *>(e.probe->records.at(i).input->data);
                for (int b=0;b<ffn_lab::parts;b++)
                    data[i*ffn_lab::parts+b].visit(x+b*tile,t,tally[i]);
            }
            return true;
        });
        if (t!=32) throw std::runtime_error("choose a longer generation");
        ++sample;
        // Benchmark just layers 3 and 4 on the same held-out activations.
        // Cross-check the Android history and skip counts independently.
        for (int j=0;j<2;j++) {
            auto orders=held->orders(j+2);
            for (int b=0;b<ffn_lab::parts;b++)
                if (orders[b]!=data[(j+2)*ffn_lab::parts+b].history) throw std::runtime_error("history");
            auto rows=paired_ffn(e.probe->records.at(j+2),held->get(j+2),e.interrupted,e.pool.get(),orders.data());
            long skipped=0;
            for (size_t r=0;r<rows.size();r+=7) {
                skipped+=rows[r+5];
                std::cerr<<"PAIR "<<sample<<" "<<j+3<<" "<<r/28;
                for (int k=0;k<7;k++) std::cerr<<" "<<rows[r+k];
                std::cerr<<'\n';
            }
            if (skipped!=tally[j+2].prefix*4) throw std::runtime_error("skip count");
        }
        for (int i=0;i<layers;i++) {
            const auto & s=tally[i];
            std::cout<<sample<<','<<i+1<<','<<s.blocks<<','<<s.zero<<','<<s.plain<<','
                     <<s.pair<<','<<s.history<<','<<s.best<<','<<s.prefix<<'\n';
        }
    }
    return sample ? 0 : 1;
} catch (const std::exception & e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
