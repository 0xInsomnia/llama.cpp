// Host-only. Read the Lab's fixed research prompts, not chat history.
// Write inputs to a temporary binary stream used only by the replay.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <sstream>
namespace {
using namespace shinkei::lab;
struct stats {
    long long n=0, equal=0, zero=0, active=0, intersect=0, either=0;
    long long qzero=0, qsame=0, bothzero=0, best=0, same16=0, same128=0, newscale=0;
    long long skip1=0, skip2=0, skip4=0, overflow=0, plan_delta=0, plan_zero=0;
};
struct history {
    event_history seen;
    ffn_lab::order order;
    vector128 prev{};
    float last=0;
    void visit(const float * x,int t,bool train,stats & s) {
        vector128 a;
        const float scale=encode(x,a);
        if (train) {
            seen.add(a);
            if (t==16) order=seen.order();
            return;
        }
        vector128 v;
        for (int j=0;j<tile;j++) v[j]=a[order[j]];
        if (t>1) {
            ++s.n;
            s.newscale+=scale!=last;
            int z=0,d=0,wide=0;
            for (int j=0;j<tile;j+=4) {
                int peak=0,nz=0;
                for (int k=j;k<j+4;k++) {
                    int value=v[k],old=prev[k];
                    s.equal+=value==old;
                    s.zero+=!value;
                    s.active+=value!=0;
                    s.intersect+=value && old;
                    s.either+=value || old;
                    peak=std::max(peak,std::abs(value-old));
                    nz+=value!=0;
                }
                z+=!nz;
                d+=!peak;
                s.bothzero+=!peak && !nz;
                s.skip1+=peak<=1;
                s.skip2+=peak<=2;
                s.skip4+=peak<=4;
                wide+=peak>127;
                if (j%16==0) s.same16+=!std::memcmp(&v[j],&prev[j],16);
            }
            s.same128+=v==prev;
            s.qzero+=z;
            s.qsame+=d;
            s.best+=std::max(z,d);
            s.overflow+=wide>0;
            s.plan_zero+=z>=4 ? z : 0;
            s.plan_delta+=(!wide && d>=4) ? d : 0;
        }
        prev=v;
        last=scale;
    }
};
}
int main(int argc,char ** argv) try {
    if (argc!=3) throw std::runtime_error("usage: capture-temporal model.gguf temporary.bin < prompts.ids");
    auto close=[](FILE * f){ std::fclose(f); };
    std::unique_ptr<FILE,decltype(close)> f(std::fopen(argv[1],"rb"),close),out(std::fopen(argv[2],"wb"),close);
    if (!f || !out) throw std::runtime_error("file");
    engine e(fileno(f.get()),5,512,false,true);
    int sample=0;
    std::vector<history> h(layers*ffn_lab::parts);
    std::cout<<"sample,layer,n,equal,zero,active,intersection,union,qzero,qsame,bothzero,best,same16,same128,newscale,skip1,skip2,skip4,overflow,plan_delta,plan_zero\n";
    std::string line;
    while (std::getline(std::cin,line)) {
        std::istringstream input(line);
        std::vector<int> prompt; int id;
        while(input>>id) prompt.push_back(id);
        if (!input.eof() || prompt.empty()) throw std::runtime_error("invalid prompt");
        std::array<stats,layers> tally{};
        int t=0,limit=sample ? 32 : 16;
        e.run(prompt,limit,false,[&](int token,int) {
            if (token<0) return true;
            ++t;
            for (int i=0;i<layers;i++) {
                const auto * a=static_cast<const float *>(e.probe->records.at(i).input->data);
                for (int b=0;b<ffn_lab::parts;b++)
                    h[i*ffn_lab::parts+b].visit(a+b*tile,t,!sample,tally[i]);
                if ((i==2 || i==3 || i==17 || i==35) &&
                    std::fwrite(a,sizeof(float),intermediate,out.get())!=intermediate)
                    throw std::runtime_error("write");
            }
            return true;
        });
        if (t!=limit) throw std::runtime_error("short sample");
        if (sample) for (int i=0;i<layers;i++) {
            const auto & s=tally[i];
            std::cout<<sample<<','<<i+1<<','<<s.n<<','<<s.equal<<','<<s.zero<<','<<s.active<<','
                <<s.intersect<<','<<s.either<<','<<s.qzero<<','<<s.qsame<<','<<s.bothzero<<','
                <<s.best<<','<<s.same16<<','<<s.same128<<','<<s.newscale<<','<<s.skip1<<','
                <<s.skip2<<','<<s.skip4<<','<<s.overflow<<','<<s.plan_delta<<','<<s.plan_zero<<'\n';
        }
        std::cout.flush();
        ++sample;
    }
    return sample>1 && std::fflush(out.get())==0 ? 0 : 1;
} catch(const std::exception & e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
