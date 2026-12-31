#include "q6-events.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

namespace shinkei {
static_assert(QK_K==256 && sizeof(block_q6_K)==210 && q6_events::columns%QK_K==0,"Q6_K layout");
struct q6_events::storage {
    struct item { uint8_t g,lo,hi,shift; };
    struct list { item entries[16]; int count; };
    alignas(64) block_q8_K q[columns/QK_K]{};
    list plans[columns/QK_K]{};
};
q6_events::q6_events():p(new storage) {}
q6_events::~q6_events()=default;
size_t q6_events::bytes() const { return sizeof(storage); }
int q6_events::prepare(const float * input,bool skip) {
    // Zero blocks in some GGML versions do not write bsums.
    std::memset(p->q,0,sizeof(p->q));
    ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(input,p->q,columns);
    int silent=0;
    for (int b=0;b<columns/QK_K;b++) {
        auto & l=p->plans[b];
        l.count=0;
        for (int g=0;g<16;g++) {
            const auto * a=p->q[b].qs+16*g;
            uint64_t u,v;
            std::memcpy(&u,a,8);
            std::memcpy(&v,a+8,8);
            if (skip && !(u|v)) { ++silent; continue; }
            l.entries[l.count++]={uint8_t(g),uint8_t(64*(g/8)+16*(g%4)),
                uint8_t(32*(g/8)+16*(g%2)),uint8_t(g&6)};
        }
    }
    return silent;
}
float q6_events::reference(const void * row) const {
    float out=0;
    ggml_get_type_traits_cpu(GGML_TYPE_Q6_K)->vec_dot(columns,&out,0,row,0,p->q,0,1);
    return out;
}

float q6_events::project(const void * row) const {
    const auto * w=static_cast<const block_q6_K *>(row);
#if defined(__AVX2__) && defined(__FMA__)
    // Preserve GGML's eight independent sums and its offset correction
    // BEFORE conversion to float. A scalar reduction can change token IDs.
    __m256 total=_mm256_setzero_ps();
#else
    float total=0;
#endif
    for (int b=0;b<columns/QK_K;b++) {
        const auto & x=w[b];
        const auto & y=p->q[b];
        const auto & l=p->plans[b];
        const float d=ggml_fp16_to_fp32(x.d)*y.d;
#if defined(__AVX2__) && defined(__FMA__)
        __m128i sum[2]={_mm_setzero_si128(),_mm_setzero_si128()};
        for (int j=0;j<l.count;j++) {
            const auto e=l.entries[j];
            const auto lo=_mm_loadu_si128(reinterpret_cast<const __m128i *>(x.ql+e.lo));
            const auto hi=_mm_loadu_si128(reinterpret_cast<const __m128i *>(x.qh+e.hi));
            const auto a=_mm_loadu_si128(reinterpret_cast<const __m128i *>(y.qs+16*e.g));
            const auto q4=_mm_and_si128(_mm_srl_epi16(lo,_mm_cvtsi32_si128(e.shift&4)),_mm_set1_epi8(15));
            const auto q2=_mm_and_si128(_mm_srl_epi16(hi,_mm_cvtsi32_si128(e.shift)),_mm_set1_epi8(3));
            const auto codes=_mm_or_si128(q4,_mm_slli_epi16(q2,4));
            const auto dots=_mm_maddubs_epi16(codes,a);
            auto & acc=sum[e.g&1];
            acc=_mm_add_epi32(acc,_mm_madd_epi16(dots,_mm_set1_epi16(x.scales[e.g])));
        }
        auto partial=_mm256_set_m128i(sum[1],sum[0]);
        const auto scales=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(x.scales)));
        const auto sums=_mm256_loadu_si256(reinterpret_cast<const __m256i *>(y.bsums));
        partial=_mm256_sub_epi32(partial,_mm256_slli_epi32(_mm256_madd_epi16(scales,sums),5));
        total=_mm256_fmadd_ps(_mm256_set1_ps(d),_mm256_cvtepi32_ps(partial),total);
#else
        int32_t sum=0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        int32x4_t acc=vdupq_n_s32(0);
#endif
        for (int j=0;j<l.count;j++) {
            const auto e=l.entries[j];
            const auto * a=y.qs+16*e.g;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
            const auto l4=vshlq_u8(vld1q_u8(x.ql+e.lo),vdupq_n_s8(-int(e.shift&4)));
            const auto h2=vshlq_u8(vld1q_u8(x.qh+e.hi),vdupq_n_s8(4-int(e.shift)));
            const auto q=vorrq_u8(vandq_u8(l4,vdupq_n_u8(15)),vandq_u8(h2,vdupq_n_u8(48)));
            const auto codes=vreinterpretq_s8_u8(vsubq_u8(q,vdupq_n_u8(32)));
            const auto dots=vdotq_s32(vdupq_n_s32(0),codes,vld1q_s8(a));
            acc=vmlaq_n_s32(acc,dots,x.scales[e.g]);
#else
            int v=0;
            for (int k=0;k<16;k++) {
                int lo=(x.ql[e.lo+k]>>(e.shift&4))&15;
                int hi=(x.qh[e.hi+k]>>e.shift)&3;
                v+=(lo+16*hi-32)*a[k];
            }
            sum+=x.scales[e.g]*v;
#endif
        }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        sum=vaddvq_s32(acc);
#endif
        total+=d*sum;
#endif
    }
#if defined(__AVX2__) && defined(__FMA__)
    auto v=_mm_add_ps(_mm256_extractf128_ps(total,1),_mm256_castps256_ps128(total));
    v=_mm_add_ps(v,_mm_movehl_ps(v,v));
    return _mm_cvtss_f32(_mm_add_ss(v,_mm_movehdup_ps(v)));
#else
    return total;
#endif
}
}
