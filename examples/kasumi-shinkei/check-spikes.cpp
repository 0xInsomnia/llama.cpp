#include "layer-probe.h"
#include "event-stripes.h"
#include <random>
#include <cstdio>

int main() {
    using namespace shinkei::lab;
    std::mt19937 rng(31);
    std::uniform_int_distribution<int> rnd(-127,127);
    matrix w{};
    vector128 a{};
    integers d{},e{},l{},c{};
    for (int test=0;test<300;test++) {
        for (auto & row:w.row)
            for (auto & x:row) x=test<4 ? 127 : rnd(rng);
        w.transpose();
        for (auto & x:a) x=test<3 ? (test-1)*127 : rnd(rng);
        if (test==3) { a.fill(0); a[95]=-65; }
        if (test>3 && test<128) for (auto & x:a) x=x/7;
        dense(w,a,d);
        int groups=0;
        for (int j=0;j<tile;j+=4) if (a[j] || a[j+1] || a[j+2] || a[j+3]) ++groups;
        if (active_groups(w,a,c)!=groups || c!=d) return 16;
        for (int threshold:{4,8,16}) {
            auto masked=a;
            int active=0;
            for (int j=0;j<tile;j+=4) {
                bool keep=false;
                for (int k=0;k<4;k++) keep|=std::abs(int(a[j+k]))>threshold;
                if (keep) ++active;
                else std::fill_n(masked.begin()+j,4,0);
            }
            dense(w,masked,l);
            if (active_groups(w,a,c,threshold)!=active || c!=l) return 18;
        }
        int count=spiking(w,a,e);
        int onsets=latency(w,a,l);
        if (integrated(w,a,c)!=onsets || c!=d) return 12;
        if (latency<true>(w,a,c)!=onsets || c!=d) return 7;
        if (onsets!=std::count_if(a.begin(),a.end(),[](int v){return v!=0;}) ||
            onsets>count || l!=d) return 5;
        if (e!=d || (test==1 && count!=0) || (test==3 && count!=2)) return 1;
        if (test==0 && (e[0]!=-127*127*tile || count!=tile*bits)) return 2;
    }
    for (int i=0;i<tile;i++) {
        a.fill(0); a[i]=int8_t(i%2 ? -127 : 127);
        dense(w,a,d);
        if (active_groups(w,a,c)!=1 || c!=d) return 17;
        if (integrated(w,a,c)!=1 || c!=d) return 15;
    }
    float x[tile]={};
    if (encode(x,a)!=1 || spiking(w,a,d)!=0) return 3;
    a[0]=-128;
    try { spiking(w,a,d); return 4; } catch (const std::runtime_error &) {}
    try { latency(w,a,d); return 6; } catch (const std::runtime_error &) {}
    try { latency<true>(w,a,d); return 8; } catch (const std::runtime_error &) {}
    try { integrated(w,a,d); return 13; } catch (const std::runtime_error &) {}
    for (int k=-127;k<=127;k++) {
        a.fill(0); a[0]=int8_t(k); a[7]=int8_t(-k); a[95]=1;
        dense(w,a,d);
        latency<true>(w,a,c);
        if (c!=d) return 9;
        integrated(w,a,c);
        if (c!=d) return 14;
    }
    std::uniform_real_distribution<float> f(-50.f,50.f);
    for (int k=0;k<256;k++) {
        const float scale=(k+1)/128.f;
        for (int i=0;i<tile;i++) x[i]=k%2 ? f(rng) : (i-64.5f)*scale;
        pack_row(x,scale,a);
        for (int i=0;i<tile;i++) if (a[i]!=quant(x[i],scale)) return 10;
    }
    x[37]=NAN;
    try { pack_row(x,1,a); return 11; } catch (const std::runtime_error &) {}
    // Visit every active-quartet count, including empty and full,
    // with permuted columns and independently randomized weights.
    event_stripes packed;
    std::array<uint8_t,tile> perm{};
    for (int j=0;j<tile;j++) perm[j]=uint8_t(j);
    for (int k=0;k<330;k++) {
        std::shuffle(perm.begin(),perm.end(),rng);
        for (auto & row:w.row) for (auto & x:row) x=rnd(rng);
        packed.pack(w.row,perm);
        vector128 reordered{};
        for (int j=0;j<tile;j++) {
            int v=j/4<k%33 ? (j%4 ? rnd(rng) : (j%8 ? -127 : 127)) : 0;
            a[perm[j]]=reordered[j]=int8_t(v);
        }
        if (k>=33 && k<66) {
            std::reverse(reordered.begin(),reordered.end());
            for (int j=0;j<tile;j++) a[perm[j]]=reordered[j];
        }
        if (k>=165) {
            std::shuffle(reordered.begin(),reordered.end(),rng);
            for (int j=0;j<tile;j++) a[perm[j]]=reordered[j];
        }
        int live=0;
        for (int j=0;j<tile;j+=4)
            live+=bool(reordered[j]||reordered[j+1]||reordered[j+2]||reordered[j+3]);
        dense(w,a,d);
        for (bool sparse:{false,true}) {
            event_list plan;
            plan.prepare(reordered,sparse);
            if (plan.count!=(sparse && live<=28 ? live : 32)) return 19;
            packed.project(plan,c);
            if (c!=d) return 20;
            plan.prepare_suffix(reordered,sparse);
            int prefix=0;
            while (prefix<tile && !reordered[prefix]) ++prefix;
            if (plan.count!=32-(sparse ? prefix/4 : 0)) return 21;
            packed.project(plan,c);
            if (c!=d) return 22;
            plan.prepare(reordered,sparse);
            packed.project(plan,c);
            if (c!=d) return 23;
        }
    }
    std::puts("PASS: 330 reordered blocks with suffix and adaptive traversal, packing, active groups, integrated events, compressed latency, latency and signed spike accumulation, extrema, zeros, random tiles");
}
