#pragma once
#include "spike-lab.h"

namespace shinkei::lab {

// One entry selects four signed, quantized inputs. Build once per input
// block and reuse it across all 20 output tiles. The control keeps every
// quartet, including zeros, and calls the very same projection kernel.
struct event_list {
    struct entry { uint32_t group,lane; };
    std::array<entry,tile/4> items;
    int count=0;
    void prepare(const vector128 & x,bool skip) {
        count=0;
        for (int j=0;j<tile;j+=4) {
            uint32_t lane;
            std::memcpy(&lane,x.data()+j,4);
            if (!skip || lane) items[count++]={uint32_t(j/4),lane};
        }
    }
};

// Each group is contiguous for 32 output rows (128 bytes). Each of the
// four stripes consumes the list in ascending order, with no weight
// loads for omitted entries. All accumulators are signed 32-bit.
struct alignas(64) event_stripes {
    static_assert(tile==128);
    tile_data weights;
    void pack(const tile_data & original,const std::array<uint8_t,tile> & perm) {
        for (int r=0;r<tile;r++) for (int j=0;j<tile;j++)
            weights[(r/32)*32+j/4][4*(r%32)+j%4]=original[r][perm[j]];
    }
    void project(const event_list & events,integers & out) const {
        for (int i=0;i<tile;i+=32) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            int32x4_t a=vdupq_n_s32(0),b=a,c=a,d=a,e=a,f=a,g=a,h=a;
            for (int j=0;j<events.count;j++) {
                const auto item=events.items[j];
                auto x=vreinterpretq_s8_u32(vdupq_n_u32(item.lane));
                const auto * w=weights[i+item.group].data();
                a=vdotq_s32(a,vld1q_s8(w),x);
                b=vdotq_s32(b,vld1q_s8(w+16),x);
                c=vdotq_s32(c,vld1q_s8(w+32),x);
                d=vdotq_s32(d,vld1q_s8(w+48),x);
                e=vdotq_s32(e,vld1q_s8(w+64),x);
                f=vdotq_s32(f,vld1q_s8(w+80),x);
                g=vdotq_s32(g,vld1q_s8(w+96),x);
                h=vdotq_s32(h,vld1q_s8(w+112),x);
            }
            auto * y=out.data()+i;
            vst1q_s32(y,a);     vst1q_s32(y+4,b);
            vst1q_s32(y+8,c);   vst1q_s32(y+12,d);
            vst1q_s32(y+16,e);  vst1q_s32(y+20,f);
            vst1q_s32(y+24,g);  vst1q_s32(y+28,h);
#else
            std::fill_n(out.data()+i,32,0);
            for (int j=0;j<events.count;j++) {
                const auto item=events.items[j];
                int8_t x[4];
                std::memcpy(x,&item.lane,4);
                const auto & w=weights[i+item.group];
                for (int r=0;r<32;r++) for (int k=0;k<4;k++)
                    out[i+r]+=int(x[k])*w[4*r+k];
            }
#endif
        }
    }
};
static_assert(sizeof(event_stripes)==sizeof(tile_data));
} // namespace shinkei::lab
