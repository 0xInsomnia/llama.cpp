#include "q6-events.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <random>
#include <vector>
int main() {
    using kernel=shinkei::q6_events;
    ggml_cpu_init();
    kernel job;
    std::mt19937 rng(56232);
    std::array<float,kernel::columns> input;
    std::vector<uint16_t> row(ggml_row_size(GGML_TYPE_Q6_K,kernel::columns)/2);
    int mismatch=0;
    for (int t=0;t<512;t++) {
        for (auto & v:row) v=uint16_t(rng());
        for (size_t j=104;j<row.size();j+=105) row[j]=uint16_t(0x1400+rng()%0x1400);
        int expected=0;
        for (int g=0;g<kernel::groups;g++) {
            bool silent=(t==0 || (t>1 && int(rng()%100)<t%101));
            expected+=silent;
            for (int k=0;k<16;k++)
                input[g*16+k]=silent ? 0.f : k==0 ? 1.f : (int(rng()%2001)-1000)/512.f;
        }
        if (job.prepare(input.data(),false)!=0) return 1;
        float ref=job.reference(row.data()), all=job.project(row.data());
        if (job.prepare(input.data(),true)!=expected) return 2;
        float skip=job.project(row.data());
        if (all!=skip || !std::isfinite(ref)) return 3;
        if (std::memcmp(&ref,&skip,sizeof(float))) {
            if (++mismatch<4) std::printf("mismatch t=%d ref=%.9g out=%.9g\n",t,ref,skip);
        }
    }
    std::printf("Q6_K 512 rows, GGML bit mismatches=%d, scratch=%zu\n",mismatch,job.bytes());
    return mismatch!=0;
}
