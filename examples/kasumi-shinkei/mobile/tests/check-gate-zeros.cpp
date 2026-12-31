// Offline diagnostic. Count changes to Q8_K inputs including scales and sums.
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
namespace {
constexpr int N=9728,L=36,steps=112;
using row=std::array<float,N>;
using group=std::array<float,QK_K>;
struct stats {
    long long omitted=0,changed=0,blocks=0,changed_blocks=0,changed_rows=0;
};
template<class T> void read(std::ifstream & file,T & a) {
    if (!file.read(reinterpret_cast<char *>(&a),sizeof(a))) throw std::runtime_error("short file");
}
block_q8_K encode(const group & v) {
    block_q8_K q{};
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(v.data(),&q,QK_K);
    return q;
}
}
int main(int argc,char ** argv) try {
    if (argc!=3) throw std::runtime_error("usage: check-gate-zeros capture.bin thresholds.bin");
    ggml_cpu_init();
    std::ifstream input(argv[1],std::ios::binary),profiles(argv[2],std::ios::binary);
    auto thresholds=std::make_unique<std::array<std::array<row,L>,2>>();
    read(profiles,*thresholds);
    std::array<std::array<stats,L>,4> totals{};
    for (int t=0;t<steps;t++) for (int l=0;l<L;l++) {
        row gate,up;
        read(input,gate);
        read(input,up);
        if (t<16) continue;
        bool any[4]={};
        for (int b=0;b<N;b+=QK_K) {
            group x;
            float peak=0,max_up=0;
            for (int j=0;j<QK_K;j++) {
                x[j]=gate[b+j]*up[b+j];
                if (!std::isfinite(x[j])) throw std::runtime_error("nonfinite");
                peak=std::max(peak,std::abs(x[j]));
                max_up=std::max(max_up,std::abs(up[b+j]));
            }
            const auto original=encode(x);
            for (int m=0;m<4;m++) {
                auto & a=totals[m][l];
                group masked=x;
                for (int j=0;j<QK_K;j++) {
                    // Modes M and Z require knowing all up results in advance.
                    bool skip=m<2 ? std::abs(gate[b+j])<(*thresholds)[m][l][b+j] :
                              m==2 ? std::abs(gate[b+j])*max_up*254.f<peak : original.qs[j]==0;
                    if (skip) {masked[j]=0; ++a.omitted;}
                }
                auto q=encode(masked);
                ++a.blocks;
                if (std::memcmp(&q,&original,sizeof(q))) {
                    ++a.changed_blocks;
                    any[m]=true;
                }
                for (int j=0;j<QK_K;j++) a.changed+=q.qs[j]!=original.qs[j];
            }
        }
        for (int m=0;m<4;m++) totals[m][l].changed_rows+=any[m];
    }
    if (input.peek()!=EOF || profiles.peek()!=EOF) throw std::runtime_error("trailing data");
    std::cout<<"mode,layer,blocks,omitted,changed_codes,changed_blocks,changed_vectors\n";
    for (int m=0;m<4;m++) for (int l=0;l<L;l++) {
        auto a=totals[m][l];
        if (m>=2 && a.changed_blocks) throw std::runtime_error("offline zero mismatch");
        std::cout<<"CDMZ"[m]<<','<<l+1<<','<<a.blocks<<','<<a.omitted<<','<<a.changed<<','
                 <<a.changed_blocks<<','<<a.changed_rows<<'\n';
    }
} catch(const std::exception & x) {
    std::cerr<<x.what()<<std::endl;
    return 1;
}
