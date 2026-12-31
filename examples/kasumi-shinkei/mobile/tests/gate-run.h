#pragma once
// Host-only common harness for FFN schedules.
#define SHINKEI_JNI
#include "../../decode.cpp"
#include <fstream>
#include <sstream>
#include <iomanip>
namespace {
using clock_type=std::chrono::steady_clock;
using thresholds=std::array<float,intermediate>;
struct result {
    std::vector<int> ids;
    std::vector<std::vector<float>> logits;
    double total=0,decode=0;
    int64_t faults=0,skip=0,trim=0;
};
template<class Schedule>
result run(engine & e,Schedule * path,const std::vector<int> & prompt,const std::vector<int> & target,int limit,bool check) {
    auto * normal=e.graph;
    auto base=e.plan;
    if (path) for (int i=0;i<layers;i++) {
        auto & s=path->stages[i];
        s.calls=s.trim=0;
        s.skipped.fill(0);
    }
    result r;
    r.ids.reserve(limit);
    auto begin=clock_type::now(),first=begin,last=begin;
    e.run(prompt,limit,false,[&](int id,int) {
        if (id<0) return true;
        last=clock_type::now();
        if (r.ids.empty()) {
            first=last;
            if (path) {e.graph=path->graph;e.plan=path->plan;}
        } else r.faults+=e.phases[2]+e.phases[3];
        r.ids.push_back(id);
        if (check || !target.empty()) {
            auto * logits=static_cast<float *>(e.logits->data);
            r.logits.emplace_back(logits,logits+vocab);
        }
        return true;
    },target.empty()?nullptr:target.data());
    e.graph=normal;
    if (path) e.plan=base;
    if (int(r.ids.size())!=limit) throw std::runtime_error("short run");
    r.total=std::chrono::duration<double>(last-begin).count();
    r.decode=std::chrono::duration<double>(last-first).count();
    int calls=0;
    if (path) for (int i=0;i<layers;i++) {
        auto & s=path->stages[i];
        calls+=s.calls;
        for (int v:s.skipped) r.skip+=v;
        r.trim+=s.trim;
    }
    if (path && calls!=path->replaced*(limit-1)) throw std::runtime_error("missing calls");
    return r;
}
std::vector<int> parse(std::string text) {
    std::istringstream input(text);
    std::vector<int> ids;
    int id;
    while (input>>id) {
        if (id<0 || id>=vocab) throw std::runtime_error("token range");
        ids.push_back(id);
    }
    if (!input.eof() || ids.empty()) throw std::runtime_error("input");
    return ids;
}
double logsum(const std::vector<float> & s) {
    double peak=*std::max_element(s.begin(),s.end()),sum=0;
    for (double x:s) sum+=std::exp(x-peak);
    return peak+std::log(sum);
}
double kl(const std::vector<float> & a,const std::vector<float> & b) {
    double x=logsum(a),y=logsum(b),v=0;
    for (int i=0;i<vocab;i++) v+=std::exp(a[i]-x)*((a[i]-x)-(b[i]-y));
    return v;
}
}
