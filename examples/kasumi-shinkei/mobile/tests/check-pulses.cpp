// Interleaved Fast teacher-forced runs with the production CPU schedules.
#define SHINKEI_WINDOW_HELPERS_ONLY
#include "check-window-live.cpp"
int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: check-pulses think.gguf < pulses.ids");
    int fd=open(argv[1],O_RDONLY);
    if (fd<0) throw std::runtime_error("model");
    std::unique_ptr<engine> models[3];
    for (int j=0;j<3;j++) {
        models[j]=std::make_unique<engine>(fd,5,1024,false,false,false,window_path::adaptive,true);
        auto start=clock_type::now();
        if (j) models[j]->enable_pulses(j==2);
        std::cerr<<"pack "<<j<<" "<<std::chrono::duration<double>(clock_type::now()-start).count()<<" s\n";
    }
    close(fd);
    std::string line;
    std::vector<std::pair<std::vector<int>,std::vector<int>>> cases;
    while (std::getline(std::cin,line)) {
        auto sep=line.find('|');
        if (sep==std::string::npos) throw std::runtime_error("bad fixture");
        cases.push_back({parse(line.substr(0,sep)),parse(line.substr(sep+1))});
        if (cases.back().second.size()!=32) throw std::runtime_error("length");
    }
    if (cases.size()!=6) throw std::runtime_error("missing cases");
    auto run=[&](int k,int trial,int mode,int count,trace & r) {
        engine & e=*models[mode];
        r.logits.resize(count*vocab);
        r.ids.reserve(count);
        auto first=clock_type::now(),last=first;
        long before=0;
        e.run(cases[k].first,count,false,[&](int id,int) {
            if (id<0) return true;
            last=clock_type::now();
            if (r.ids.empty()) { first=last;before=faults(); }
            std::memcpy(&r.logits[r.ids.size()*vocab],e.logits->data,vocab*sizeof(float));
            r.ids.push_back(id);
            return true;
        },cases[k].second.data());
        r.decode=std::chrono::duration<double>(last-first).count();
        r.faults=faults()-before;
        r.prefill=e.batched;
        if (int(r.ids.size())!=count) throw std::runtime_error("missing output");
        int a=0,b=0;
        if (mode) {
            auto & s=e.pulses->stages;
            if (s[0].calls!=count-1 || s[1].calls!=count-1) throw std::runtime_error("step");
            a=s[0].skipped;b=s[1].skipped;
            if (mode==1 ? (a||b) : (a==0||b==0)) throw std::runtime_error("counts");
        }
        if (trial>=0) std::cout<<trial<<','<<k<<','<<"ADE"[mode]<<','<<r.decode<<','<<r.faults<<','
                               <<a<<','<<b<<','<<(count-1)*lab::pulse_decode::groups<<std::endl;
    };
    for (int m=0;m<3;m++) { trace r; run(0,-1,m,4,r); }
    std::cout<<std::setprecision(12)<<"pass,sample,mode,decode_s,faults,skip3,skip4,groups_per_layer"<<std::endl;
    for (int pass=0;pass<2;pass++) {
        int same=0;
        for (int i=0;i<6;i++) {
            int k=pass?5-i:i;
            trace r[3];
            for (int j=0;j<3;j++) {
                int mode=shinkei::window_probe::orders[k][pass ? 2-j : j];
                run(k,pass,mode,32,r[mode]);
            }
            verify(*models[1],*models[2],r[1],r[2]);
            if (std::memcmp(r[0].logits.data(),r[1].logits.data(),vocab*sizeof(float))) throw std::runtime_error("T1");
            for (int j=1;j<32;j++) same+=r[0].ids[j]==r[2].ids[j];
        }
        std::cerr<<"PASS D/E exact logits, IDs, state, KV. A/E top choices "<<same<<"/186\n";
    }
} catch (const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
