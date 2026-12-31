#pragma once
// Host-only INT8 controls, included after the inspection decoder.
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif
namespace {
using namespace shinkei::lab;
constexpr int parts=ffn_lab::parts, rows=ffn_lab::rows;
constexpr int depths[]={3,4,18,36};
enum method { row_major, all, zeros, delta, hybrid, count };
using input_row=std::array<float,intermediate>;
using output_row=std::array<float,width>;
using orders=std::array<ffn_lab::order,parts>;
struct state {
    std::array<vector128,parts> previous{};
    std::vector<integers> cache;
    bool valid=false;
};
struct job {
    ffn_lab & weights;
    std::array<state,count> states;
    std::array<event_list,parts> lists{};
    std::array<vector128,parts> raw;
    std::array<float,parts> scale;
    std::array<bool,parts> add;
    int mode=0,omitted=0,updates=0;
    explicit job(ffn_lab & w,bool temporal=true):weights(w) {
        if (!temporal) return;
        for (int i:{delta,hybrid}) states[i].cache.resize(parts*rows);
    }
    void prepare(int m,const input_row & x,bool prune=false) {
        mode=m;
        omitted=updates=0;
        auto & s=states[m];
        for (int b=0;b<parts;b++) {
            scale[b]=encode(x.data()+b*tile,raw[b]);
            if (m==row_major) continue;
            vector128 cur,diff;
            for (int k=0;k<tile;k++) cur[k]=raw[b][weights.perm[b][k]];
            if (prune) {
                for (int k=0;k<tile;k+=4) {
                    int peak=0;
                    for (int i=0;i<4;i++) peak=std::max(peak,std::abs(int(cur[k+i])));
                    if (peak<=1) std::fill_n(cur.data()+k,4,int8_t(0));
                }
            }
            add[b]=false;
            auto & selected=lists[b];
            selected.prepare(cur,m==zeros || m==hybrid);
            if (m>=delta) {
                if (s.valid) {
                    bool fits=true;
                    for (int k=0;k<tile;k++) {
                        int d=int(cur[k])-int(s.previous[b][k]);
                        if (d < -127 || d>127) { fits=false; break; }
                        diff[k]=int8_t(d);
                    }
                    if (fits) {
                        event_list change{};
                        change.prepare(diff,true);
                        if (m==delta || change.count<selected.count) {
                            selected=change;
                            add[b]=true;
                            ++updates;
                        }
                    }
                }
                s.previous[b]=cur;
            }
            omitted+=32-selected.count;
        }
        s.valid=true;
    }
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
    // Magnitude times sign-adjusted weights. Both are in [-127,127].
    // The sign change cannot overflow. The lab never produces a -128 weight.
    static inline __m512i dot(__m512i acc,__m512i x,__m512i w) {
        auto neg=_mm512_movepi8_mask(x);
        auto signed_w=_mm512_mask_sub_epi8(w,neg,_mm512_setzero_si512(),w);
        return _mm512_dpbusd_epi32(acc,_mm512_abs_epi8(x),signed_w);
    }
    static void direct(const tile_data & w,const vector128 & x,integers & y) {
        auto a=_mm512_loadu_si512(x.data()),b=_mm512_loadu_si512(x.data()+64);
        for (int r=0;r<128;r++) {
            auto v=dot(_mm512_setzero_si512(),a,_mm512_loadu_si512(w[r].data()));
            v=dot(v,b,_mm512_loadu_si512(w[r].data()+64));
            y[r]=_mm512_reduce_add_epi32(v);
        }
    }
    template<bool sparse>
    static void grouped(const event_stripes & w,const event_list & l,integers & y) {
        for (int k=0;k<2;k++) {
            __m512i acc[4]={};
            for (int j=0;j<(sparse ? l.count : 32);j++) {
                const auto lane=sparse ? l.items[j].lane : l.lanes[j];
                const auto group=sparse ? l.items[j].group : unsigned(j);
                const auto * a=w.weights[k*32+group].data();
                const auto x=_mm512_set1_epi32(int(lane));
                for (int i=0;i<4;i++) acc[i]=dot(acc[i],x,_mm512_loadu_si512(a+64*i));
            }
            for (int i=0;i<4;i++) _mm512_storeu_si512(y.data()+64*k+16*i,acc[i]);
        }
    }
#endif
    static void run(ggml_tensor * dst,const ggml_tensor *,int ith,int nth,void * ptr) {
        auto & j=*static_cast<job *>(ptr);
        for (int t=ith*rows/nth;t<(ith+1)*rows/nth;t++) {
            auto * out=static_cast<float *>(dst->data)+t*tile;
            std::fill_n(out,tile,0.f);
            for (int b=0;b<parts;b++) {
                int k=t*parts+b;
                integers v;
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
                if (j.mode==row_major) direct(j.weights.plain[k],j.raw[b],v);
                else if (j.lists[b].count==32) grouped<false>(j.weights.stripes[k],j.lists[b],v);
                else grouped<true>(j.weights.stripes[k],j.lists[b],v);
#else
                if (j.mode==row_major) dot_rows(j.weights.plain[k],j.raw[b],v);
                else j.weights.stripes[k].project(j.lists[b],v);
#endif
                if (j.mode>=delta) {
                    auto & saved=j.states[j.mode].cache[k];
                    if (j.add[b]) for (int i=0;i<tile;i++) v[i]+=saved[i];
                    saved=v;
                }
                float f=j.scale[b]*j.weights.weight_scale[k];
                for (int i=0;i<tile;i++) out[i]+=v[i]*f;
            }
        }
    }
};
}
