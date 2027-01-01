// One output row on the armv8.2-a+dotprod Lab build. Keep the integer
// dot products in NEON until the eight group scales have been applied.
// Only the local Android library links this wrapper.
#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "simd-mappings.h"
#include <string.h>

typedef void dot_fn(int,float *,size_t,const void *,size_t,const void *,size_t,int);
dot_fn __real_ggml_vec_dot_q4_K_q8_K;
dot_fn __wrap_ggml_vec_dot_q4_K_q8_K;

void __wrap_ggml_vec_dot_q4_K_q8_K(int n,float * dst,size_t bs,const void * vx,size_t bx,
                                    const void * vy,size_t by,int nrc) {
    if (nrc!=1 || n%256!=0 || n<256) {
        __real_ggml_vec_dot_q4_K_q8_K(n,dst,bs,vx,bx,vy,by,nrc);
        return;
    }
    const block_q4_K * x=vx;
    const block_q8_K * y=vy;
    const uint8x16_t mask=vdupq_n_u8(15);
    float sum=0;
    for (int i=0;i<n/256;i++) {
        const float d=y[i].d*GGML_CPU_FP16_TO_FP32(x[i].d);
        const float dm=y[i].d*GGML_CPU_FP16_TO_FP32(x[i].dmin);
        // Low four scales and minima use six bits each. Their two
        // spare bits extend the upper four scales and minima.
        uint64_t h;
        uint32_t tail;
        memcpy(&h,x[i].scales,8);
        memcpy(&tail,x[i].scales+8,4);
        uint64_t upper=((h>>2)&UINT64_C(0x3030303030303030)) |
            ((tail | ((uint64_t)tail<<28))&UINT64_C(0x0f0f0f0f0f0f0f0f));
        uint32x2x2_t fields=vzip_u32(vreinterpret_u32_u64(vcreate_u64(h&UINT64_C(0x3f3f3f3f3f3f3f3f))),
                                    vreinterpret_u32_u64(vcreate_u64(upper)));
        int16x8_t mins=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(fields.val[1])));
        int16x8_t sums=vpaddq_s16(vld1q_s16(y[i].bsums),vld1q_s16(y[i].bsums+8));
        int32x4_t bias=vmull_s16(vget_low_s16(mins),vget_low_s16(sums));
        bias=vmlal_high_s16(bias,mins,sums);
        sum-=dm*vaddvq_s32(bias);

        int16x8_t sc=vreinterpretq_s16_u16(vmovl_u8(vreinterpret_u8_u32(fields.val[0])));
        int32x4_t scales[2]={vmovl_s16(vget_low_s16(sc)),vmovl_high_s16(sc)};
        int32x4_t lo=vdupq_n_s32(0),hi=vdupq_n_s32(0);
        // The entire scaled sum is bounded by 256 * 15 * 128 * 63.
#define GROUP(j) do { \
            const uint8_t * w=x[i].qs+32*(j); \
            const int8_t * a=y[i].qs+64*(j); \
            uint8x16_t u=vld1q_u8(w),v=vld1q_u8(w+16); \
            int32x4_t p=vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(vandq_u8(u,mask)),vld1q_s8(a)); \
            int32x4_t q=vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(vshrq_n_u8(u,4)),vld1q_s8(a+32)); \
            p=vdotq_s32(p,vreinterpretq_s8_u8(vandq_u8(v,mask)),vld1q_s8(a+16)); \
            q=vdotq_s32(q,vreinterpretq_s8_u8(vshrq_n_u8(v,4)),vld1q_s8(a+48)); \
            lo=vmlaq_laneq_s32(lo,p,scales[(j)/2],2*((j)%2)); \
            hi=vmlaq_laneq_s32(hi,q,scales[(j)/2],2*((j)%2)+1); \
        } while (0)
        GROUP(0); GROUP(1); GROUP(2); GROUP(3);
#undef GROUP
        sum+=d*vaddvq_s32(vaddq_s32(lo,hi));
    }
    *dst=sum;
}
