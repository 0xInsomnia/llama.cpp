#pragma once
#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace shinkei {
// Only narrow the calling worker's eligible set. Keep ties in the same tier,
// without assuming a particular SoC, online CPU numbering or clock ordering.
inline std::vector<int> fastest(const std::vector<std::pair<int,int>> & cores, int count) {
    std::vector<int> ranks, ids;
    if (count<1 || int(cores.size())<=count) return {};
    for (auto core:cores) {
        if (core.second<=0) return {};
        ranks.push_back(core.second);
    }
    std::sort(ranks.rbegin(),ranks.rend());
    for (auto core:cores) if (core.second>=ranks[count-1]) ids.push_back(core.first);
    return ids.size()==cores.size() ? std::vector<int>{} : ids;
}

struct placement {
    std::string group;
#if defined(__linux__)
    cpu_set_t original{};
    static int read(int id,const char * suffix) {
        char path[128];
        std::snprintf(path,sizeof(path),"/sys/devices/system/cpu/cpu%d/%s",id,suffix);
        int score=0;
        if (FILE * f=std::fopen(path,"r")) {
            if (std::fscanf(f,"%d",&score)!=1) score=0;
            std::fclose(f);
        }
        return score;
    }
    explicit placement(int count) {
        if (!count || sched_getaffinity(0,sizeof(original),&original)!=0) return;
        for (auto path:{"cpu_capacity","cpufreq/cpuinfo_max_freq"}) {
            std::vector<std::pair<int,int>> cores;
            for (int i=0;i<CPU_SETSIZE;i++) {
                if (CPU_ISSET(i,&original)) cores.emplace_back(i,read(i,path));
            }
            auto chosen=fastest(cores,count);
            if (chosen.empty()) continue;
            cpu_set_t target,actual;
            CPU_ZERO(&target);
            std::string label;
            for (int cpu:chosen) {
                CPU_SET(cpu,&target);
                if (!label.empty()) label+=",";
                label+=std::to_string(cpu);
            }
            if (sched_setaffinity(0,sizeof(target),&target)!=0) return;
            if (sched_getaffinity(0,sizeof(actual),&actual)==0 && CPU_EQUAL(&actual,&target)) {
                group.swap(label);
            } else {
                sched_setaffinity(0,sizeof(original),&original);
            }
            return;
        }
    }
    ~placement() {
        if (!group.empty()) sched_setaffinity(0,sizeof(original),&original);
    }
#else
    explicit placement(int) {}
#endif
    placement(const placement &)=delete;
    placement & operator=(const placement &)=delete;
};
}
