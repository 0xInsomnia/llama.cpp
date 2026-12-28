#include "spike-lab.h"
#include <random>
#include <cstdio>

int main() {
    using namespace shinkei::lab;
    std::mt19937 rng(31);
    std::uniform_int_distribution<int> rnd(-127,127);
    matrix w{};
    vector128 a{};
    integers d{},e{};
    for (int test=0;test<300;test++) {
        for (auto & row:w.row)
            for (auto & x:row) x=test<4 ? 127 : rnd(rng);
        w.transpose();
        for (auto & x:a) x=test<3 ? (test-1)*127 : rnd(rng);
        if (test==3) { a.fill(0); a[95]=-65; }
        dense(w,a,d);
        int count=spiking(w,a,e);
        if (e!=d || (test==1 && count!=0) || (test==3 && count!=2)) return 1;
        if (test==0 && (e[0]!=-127*127*tile || count!=tile*bits)) return 2;
    }
    float x[tile]={};
    if (encode(x,a)!=1 || spiking(w,a,d)!=0) return 3;
    a[0]=-128;
    try { spiking(w,a,d); return 4; } catch (const std::runtime_error &) {}
    std::puts("PASS: signed spike accumulation, extrema, zeros, random tiles");
}
