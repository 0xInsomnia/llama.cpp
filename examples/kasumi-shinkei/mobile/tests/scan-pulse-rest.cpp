// Can INT8 durations be coded relative to a learned resting value?
// Probe the actual event lists, with a deterministic integer identity check.
#include "../../event-stripes.h"
#include <fstream>
#include <iostream>
#include <numeric>
using namespace shinkei::lab;
namespace {
constexpr int L=36,D=9728,N=D/tile,train=64,test=96;
struct counter {
    long silent=0,groups=0,overflow=0;
};
struct block {
    vector128 rest{};
    std::array<int,tile> perm{};
    std::array<int, tile> weight{};
    counter stats{};
    int reference=0;
    void fit(const std::array<vector128,train> & a,bool learned) {
        std::array<int,tile> hits{};
        for (int i=0;i<tile;i++) {
            int freq[255]={};
            for (auto & x:a) ++freq[x[i]+127];
            int mode=0;
            if (learned) for (int j=-127;j<=127;j++)
                if (freq[j+127]>freq[mode+127]) mode=j;
            hits[i]=freq[mode+127];
            rest[i]=int8_t(mode);
            weight[i]=(i*73+11)%255-127;
            reference+=weight[i]*mode;
        }
        std::iota(perm.begin(),perm.end(),0);
        std::stable_sort(perm.begin(),perm.end(),[&](int i,int j){return hits[i]>hits[j];});
    }
    void apply(const vector128 & x) {
        bool overflow=false;
        int expected=0;
        for (int i=0;i<tile;i++) {
            expected+=weight[i]*x[i];
            overflow|=std::abs(int(x[i])-rest[i])>127;
        }
        stats.overflow+=overflow;
        vector128 delta;
        for (int i=0;i<tile;i++) {
            int j=perm[i];
            delta[i]=int8_t(x[j]-(overflow?0:rest[j]));
            stats.silent+=delta[i]==0;
        }
        event_list list;
        list.prepare(delta,true);
        stats.groups+=event_list::groups-list.count;
        int got=overflow?0:reference;
        for (int i=0;i<list.count;i++) {
            int k=list.count==event_list::groups?i:int(list.items[i].group);
            for (int j=4*k;j<4*k+4;j++) got+=weight[perm[j]]*delta[j];
        }
        if (got!=expected) throw std::runtime_error("integer mismatch");
    }
};
}
int main(int argc,char ** argv) try {
    if (argc!=2) throw std::runtime_error("usage: scan-pulse-rest trace.bin");
    std::ifstream in(argv[1],std::ios::binary);
    std::vector<std::array<vector128,train>> calibration(L*N);
    std::vector<std::array<block,2>> rules(L*N);
    std::array<float,D> gate,up;
    for (int t=0;t<train+test;t++) for (int l=0;l<L;l++) {
        if (!in.read((char *)gate.data(),sizeof(gate)) || !in.read((char *)up.data(),sizeof(up)))
            throw std::runtime_error("incomplete trace");
        for (int j=0;j<D;j++) gate[j]*=up[j];
        for (int b=0;b<N;b++) {
            int k=l*N+b;
            vector128 x;
            encode(gate.data()+b*tile,x);
            if (t<train) calibration[k][t]=x;
            else for (int m=0;m<2;m++) {
                if (t==train) rules[k][m].fit(calibration[k],m==1);
                rules[k][m].apply(x);
            }
        }
    }
    if (in.peek()!=EOF) throw std::runtime_error("long trace");
    std::cout<<"layer,rest,blocks,overflow_blocks,silent_lanes,skipped_groups,total_groups\n";
    for (int l=0;l<L;l++) for (int m=0;m<2;m++) {
        counter total;
        for (int b=0;b<N;b++) {
            auto & c=rules[l*N+b][m].stats;
            total.silent+=c.silent;
            total.groups+=c.groups;
            total.overflow+=c.overflow;
        }
        std::cout<<l+1<<','<<m<<','<<N*test<<','<<total.overflow<<','<<total.silent<<','
                 <<total.groups<<','<<N*test*event_list::groups<<'\n';
    }
} catch (const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
