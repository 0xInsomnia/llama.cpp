#pragma once
#include "spike-lab.h"
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace shinkei::lab {

// One decision per 128 quantized values, shared across 20 output tiles.
// Require at least four silent quartets to pay for indirect addressing.
// The dense stream never loads indices. No nonzero lane can be omitted.
struct event_list {
    static constexpr int groups=tile/4, minimum=4;
    struct entry { uint32_t group,lane; };
    std::array<entry,groups> items;
    std::array<uint32_t,groups> lanes;
    int count=groups,first=0;
    // A dense suffix needs neither an index list nor a per-group branch.
    void prepare_suffix(const vector128 & x,bool skip) {
        std::memcpy(lanes.data(),x.data(),tile);
        first=0;
        if (skip) while (first<groups && !lanes[first]) ++first;
        count=groups-first;
    }
    void prepare(const vector128 & x,bool skip) {
        std::memcpy(lanes.data(),x.data(),tile);
        first=0;
        count=groups;
        if (!skip) return;
        uint32_t mask=0;
        for (int j=0;j<groups;j++) mask|=uint32_t(lanes[j]!=0)<<j;
        if (__builtin_popcount(mask)>groups-minimum) return;
        count=0;
        while (mask) {
            uint32_t j=uint32_t(__builtin_ctz(mask));
            items[count++]={j,lanes[j]};
            mask&=mask-1;
        }
    }
};

// A selected event feeds 64 outputs at once. Two aligned 128-byte
// chunks per group, no extra weight storage. Never index past a row.
struct alignas(64) event_stripes {
    static_assert(tile==128);
    std::array<std::array<int8_t,256>,64> weights;
    void pack(const tile_data & original,const std::array<uint8_t,tile> & perm) {
        for (int r=0;r<tile;r++) for (int j=0;j<tile;j++)
            weights[(r/64)*32+j/4][4*(r%64)+j%4]=original[r][perm[j]];
    }
    template<bool sparse>
    void compute(const event_list & events,integers & out) const {
        const int count=sparse ? events.count : event_list::groups;
        for (int i=0;i<tile;i+=64) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            int32x4_t acc[16]={};
#elif defined(__AVX512VNNI__) && defined(__AVX512BW__)
            __m512i acc[4]={};
#else
            std::fill_n(out.data()+i,64,0);
#endif
            for (int j=sparse ? 0 : events.first;j<count;j++) {
                const auto group=sparse ? events.items[j].group : uint32_t(j);
                const auto lane=sparse ? events.items[j].lane : events.lanes[j];
                const auto * w=weights[i/2+group].data();
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
                const auto x=vreinterpretq_s8_u32(vdupq_n_u32(lane));
#pragma clang loop unroll(full)
                for (int r=0;r<16;r++) acc[r]=vdotq_s32(acc[r],vld1q_s8(w+16*r),x);
#elif defined(__AVX512VNNI__) && defined(__AVX512BW__)
                // Signed durations and weights are in [-127,127]. Fold the
                // input sign into the weights for the unsigned VNNI operand.
                const auto x=_mm512_set1_epi32(int(lane));
                const auto neg=_mm512_movepi8_mask(x);
                for (int r=0;r<4;r++) {
                    const auto a=_mm512_loadu_si512(w+64*r);
                    const auto v=_mm512_mask_sub_epi8(a,neg,_mm512_setzero_si512(),a);
                    acc[r]=_mm512_dpbusd_epi32(acc[r],_mm512_abs_epi8(x),v);
                }
#else
                int8_t x[4];
                std::memcpy(x,&lane,4);
                for (int r=0;r<64;r++) for (int k=0;k<4;k++)
                    out[i+r]+=int(x[k])*w[4*r+k];
#endif
            }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            for (int r=0;r<16;r++) vst1q_s32(out.data()+i+4*r,acc[r]);
#elif defined(__AVX512VNNI__) && defined(__AVX512BW__)
            for (int r=0;r<4;r++) _mm512_storeu_si512(out.data()+i+16*r,acc[r]);
#endif
        }
    }
    void project(const event_list & events,integers & out) const {
        if (events.first || events.count==event_list::groups) compute<false>(events,out);
        else compute<true>(events,out);
    }
};
static_assert(sizeof(event_stripes)==sizeof(tile_data));
} // namespace shinkei::lab
