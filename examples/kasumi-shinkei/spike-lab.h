#pragma once
// Isolated single-thread CPU experiment. Never supplies logits to the sampler.
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <vector>
#if defined(__ARM_FEATURE_DOTPROD) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace shinkei::lab {
constexpr int tile=128, bits=7, cols=2560, blocks=cols/tile, samples=4;
using vector128=std::array<int8_t,tile>;
using integers=std::array<int32_t,tile>;
using tile_data=std::array<vector128,tile>;
using input=std::array<float,cols>;
using output=std::array<float,tile>;
using samples_t=std::array<input,samples>;
using timer=std::chrono::steady_clock;

struct matrix {
    tile_data row, column;
    alignas(16) std::array<std::array<int8_t,4*tile>,tile/4> groups;
    float scale;
    void transpose() {
        for (int i=0;i<tile;i++)
            for (int j=0;j<tile;j++) {
                column[j][i]=row[i][j];
                groups[j/4][4*i+j%4]=row[i][j];
            }
    }
};

inline float scale_for(float peak) {
    if (!std::isfinite(peak)) throw std::runtime_error("Scala non valida");
    return peak==0 ? 1.f : peak/127.f;
}
inline int8_t quant(float f,float scale) {
    if (!std::isfinite(f) || !(scale>0)) throw std::runtime_error("Attivazione non valida");
    return int8_t(std::clamp(std::round(f/scale),-127.f,127.f));
}
// FCVTAS rounds halves away from zero like std::round. Keep division
// (instead of a reciprocal approximation) for the scalar quantizer's ties.
inline void pack_row(const float * x,float scale,vector128 & a) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (!(scale>0) || !std::isfinite(scale)) throw std::runtime_error("Scala non valida");
    const auto divisor=vdupq_n_f32(scale);
    uint32x4_t valid=vdupq_n_u32(~0u);
    for (int j=0;j<tile;j+=8) {
        auto group=[&](int pos) {
            const auto v=vld1q_f32(x+pos);
            valid=vandq_u32(valid,vcleq_f32(vabsq_f32(v),vdupq_n_f32(3.402823466e38f)));
            const auto i=vcvtaq_s32_f32(vdivq_f32(v,divisor));
            return vqmovn_s32(vmaxq_s32(i,vdupq_n_s32(-127)));
        };
        const auto lo=group(j);
        const auto hi=group(j+4);
        vst1_s8(a.data()+j,vqmovn_s16(vcombine_s16(lo,hi)));
    }
    if (!vminvq_u32(valid)) throw std::runtime_error("Attivazione non valida");
#else
    for (int j=0;j<tile;j++) a[j]=quant(x[j],scale);
#endif
}

inline float encode(const float * x,vector128 & a) {
    float peak=0;
    for (int j=0;j<tile;j++) peak=std::max(peak,std::abs(x[j]));
    const float s=scale_for(peak);
    pack_row(x,s,a);
    return s;
}

// Keep four independent dot products in flight. One activation load
// serves four adjacent output rows on ARM64. Scalar fallback for hosts.
inline void dot_rows(const tile_data & w,const vector128 & a,integers & out) {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__aarch64__)
    for (int i=0;i<tile;i+=4) {
        int32x4_t s0=vdupq_n_s32(0),s1=s0,s2=s0,s3=s0;
        for (int j=0;j<tile;j+=16) {
            const int8x16_t x=vld1q_s8(a.data()+j);
            s0=vdotq_s32(s0,vld1q_s8(w[i].data()+j),x);
            s1=vdotq_s32(s1,vld1q_s8(w[i+1].data()+j),x);
            s2=vdotq_s32(s2,vld1q_s8(w[i+2].data()+j),x);
            s3=vdotq_s32(s3,vld1q_s8(w[i+3].data()+j),x);
        }
        vst1q_s32(out.data()+i,vpaddq_s32(vpaddq_s32(s0,s1),vpaddq_s32(s2,s3)));
    }
#else
    for (int i=0;i<tile;i++) {
        int32_t sum=0;
        for (int j=0;j<tile;j++) sum+=int(w[i][j])*int(a[j]);
        out[i]=sum;
    }
#endif
}

inline void dense(const matrix & w,const vector128 & a,integers & out) {
    dot_rows(w.row,a,out);
}

// One signed onset per nonzero input. A value of magnitude k injects
// current at tick 127-k. It persists for the last k integration ticks.
// Each column is read once at most. A current fits in 16 bits (128*127).
// This is an integer time code with no learned dynamics.
template<bool compressed=false> inline int latency(const matrix & w,const vector128 & a,integers & out) {
    std::array<int,128> first;
    std::array<int,tile> next;
    first.fill(-1);
    int events=0,peak=0;
    for (int j=0;j<tile;j++) {
        const int k=std::abs(int(a[j]));
        if (k>127) throw std::runtime_error("INT8 fuori intervallo");
        if (!k) continue;
        next[j]=first[k];
        first[k]=j;
        ++events;
        peak=std::max(peak,k);
    }
    alignas(32) int16_t current[tile]={};
    out.fill(0);
    for (int k=peak;k>0;) {
        for (int j=first[k];j>=0;j=next[j]) {
            const auto & col=w.column[j];
            if (a[j]<0) {
                for (int i=0;i<tile;i++) current[i]-=col[i];
            } else {
                for (int i=0;i<tile;i++) current[i]+=col[i];
            }
        }
        // The current is constant until the next onset. Integrate the
        // whole empty interval in one step. Widen before multiplying.
        int lower=k-1;
        if constexpr (compressed) {
            while (lower && first[lower]<0) --lower;
        }
        const int span=k-lower;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        for (int i=0;i<tile;i+=8) {
            auto c=vld1q_s16(current+i);
            auto lo=vmlal_n_s16(vld1q_s32(out.data()+i),vget_low_s16(c),int16_t(span));
            auto hi=vmlal_high_n_s16(vld1q_s32(out.data()+i+4),c,int16_t(span));
            vst1q_s32(out.data()+i,lo);
            vst1q_s32(out.data()+i+4,hi);
        }
#else
        for (int i=0;i<tile;i++) out[i]+=int32_t(current[i])*span;
#endif
        k=lower;
    }
    return events;
}

// Linear integration permits summing each event's total contribution
// directly. One onset at tick t contributes sign * (127 - t) * column.
// This is a sparse integer multiply-add, not a hardware spike simulation.
inline int integrated(const matrix & w,const vector128 & a,integers & out) {
    out.fill(0);
    int events=0;
    // Fuse four signed durations into a dot product, skipping silent groups.
    for (int j=0;j<tile;j+=4) {
        uint32_t lane;
        std::memcpy(&lane,a.data()+j,4);
        if (!lane) continue;
        for (int k=0;k<4;k++) {
            if (a[j+k]==-128) throw std::runtime_error("INT8 fuori intervallo");
            events+=a[j+k]!=0;
        }
        const auto & group=w.groups[j/4];
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        const auto v=vreinterpretq_s8_u32(vdupq_n_u32(lane));
        for (int i=0;i<tile;i+=4) {
            auto * p=out.data()+i;
            vst1q_s32(p,vdotq_s32(vld1q_s32(p),vld1q_s8(group.data()+4*i),v));
        }
#else
        for (int i=0;i<tile;i++)
            for (int k=0;k<4;k++) out[i]+=int(a[j+k])*group[4*i+k];
#endif
    }
    return events;
}

// Seven signed magnitude planes. Each event adds or subtracts one weight
// column. Missing events do no weight reads. Double by addition so we never
// shift negative signed integers. Worst case |sum| <= 128*127*127.
inline int spiking(const matrix & w,const vector128 & a,integers & out) {
    out.fill(0);
    int events=0;
    for (unsigned mask=1u<<(bits-1);mask;mask>>=1) {
        // A single plane contributes at most 128*127 per row.
        alignas(32) int16_t sums[tile]={};
        for (int j=0;j<tile;j++) {
            int value=a[j];
            if (value==-128) throw std::runtime_error("INT8 fuori intervallo");
            if (!(unsigned(std::abs(value))&mask)) continue;
            ++events;
            const auto & col=w.column[j];
            if (value<0) {
                for (int i=0;i<tile;i++) sums[i]-=col[i];
            } else {
                for (int i=0;i<tile;i++) sums[i]+=col[i];
            }
        }
        for (int i=0;i<tile;i++) out[i]=out[i]+out[i]+sums[i];
    }
    return events;
}

struct result {
    double q6_us, int8_us, spike_us, inactive, relative_error, setup_ms, latency_us, fewer, compressed_us, integrated_us;
};

inline result measure(const ggml_tensor * head,const samples_t & xs,const std::atomic<bool> & stop) {
    if (!head || head->type!=GGML_TYPE_Q6_K || head->ne[0]!=cols || head->ne[1]<tile ||
        !ggml_is_contiguous(head)) throw std::runtime_error("Proiezione Q6_K non disponibile");
    const auto * type=ggml_get_type_traits_cpu(head->type);
    const auto to_float=ggml_get_type_traits(head->type)->to_float;
    const auto q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
    if (!type->vec_dot || !q8 || !to_float || type->vec_dot_type!=GGML_TYPE_Q8_K)
        throw std::runtime_error("Prodotto Q6_K non disponibile");
    auto check=[&](){ if (stop.load(std::memory_order_relaxed)) throw std::runtime_error("Interrotto"); };
    auto start=timer::now();
    std::vector<matrix> weights(blocks);
    std::vector<float> fp(size_t(tile)*cols);
    // One contiguous 128-row tile from the middle of the real output head.
    const auto * base=static_cast<const uint8_t *>(head->data)+(head->ne[1]/(2*tile))*tile*head->nb[1];
    for (int i=0;i<tile;i++) to_float(base+i*head->nb[1],fp.data()+i*cols,cols);
    for (int b=0;b<blocks;b++) {
        check();
        auto & w=weights[b];
        float peak=0;
        for (int i=0;i<tile;i++)
            for (int j=0;j<tile;j++) peak=std::max(peak,std::abs(fp[i*cols+b*tile+j]));
        w.scale=scale_for(peak);
        for (int i=0;i<tile;i++)
            for (int j=0;j<tile;j++) w.row[i][j]=quant(fp[i*cols+b*tile+j],w.scale);
        w.transpose();
    }
    const double setup=std::chrono::duration<double,std::milli>(timer::now()-start).count();
    std::vector<uint64_t> tmp((ggml_row_size(GGML_TYPE_Q8_K,cols)+7)/8);
    auto project=[&](int path,const input & x,output & y) {
        if (path==0) {
            q8(x.data(),tmp.data(),cols);
            for (int i=0;i<tile;i++)
                type->vec_dot(cols,&y[i],0,base+i*head->nb[1],0,tmp.data(),0,1);
            return;
        }
        y.fill(0.f);
        for (int b=0;b<blocks;b++) {
            vector128 a;
            integers sums;
            const auto & w=weights[b];
            const float s=encode(x.data()+b*tile,a)*w.scale;
            if (path==1) dense(w,a,sums);
            else if (path==2) spiking(w,a,sums);
            else if (path==3) latency(w,a,sums);
            else if (path==4) latency<true>(w,a,sums);
            else integrated(w,a,sums);
            for (int i=0;i<tile;i++) y[i]+=s*float(sums[i]);
        }
    };
    double error=0,norm=0;
    int fired=0,onsets=0;
    for (const auto & x:xs) {
        check();
        for (int b=0;b<blocks;b++) {
            vector128 a;
            integers d,e,l,c,integral;
            encode(x.data()+b*tile,a);
            dense(weights[b],a,d);
            fired+=spiking(weights[b],a,e);
            int count=latency(weights[b],a,l);
            onsets+=count;
            if (integrated(weights[b],a,integral)!=count || d!=integral)
                throw std::runtime_error("Errore di integrazione INT8");
            latency<true>(weights[b],a,c);
            if (d!=e || d!=l || d!=c) throw std::runtime_error("Errore di parita INT8");
        }
        output ref,actual;
        project(0,x,ref);
        project(2,x,actual);
        for (int i=0;i<tile;i++) {
            double diff=double(actual[i])-ref[i];
            error+=diff*diff;
            norm+=double(ref[i])*ref[i];
        }
    }
    if (!std::isfinite(error) || !std::isfinite(norm) || norm==0)
        throw std::runtime_error("Proiezione non valida");
    // All paths include activation packing. Rotate the first path and keep
    // output observable outside the timed interval, including on LTO builds.
    constexpr int repeats=9;
    std::array<double,repeats> times[6];
    std::array<output,samples> ys;
    volatile float sink=0;
    for (int pass=-1;pass<repeats;pass++) {
        for (int k=0;k<6;k++) {
            check();
            const int path=(pass+6+k)%6;
            auto begin=timer::now();
            for (int n=0;n<samples;n++) project(path,xs[n],ys[n]);
            double us=std::chrono::duration<double,std::micro>(timer::now()-begin).count()/samples;
            for (const auto & y:ys) for (float v:y) sink+=v;
            if (pass>=0) times[path][pass]=us;
        }
    }
    for (auto & t:times) std::sort(t.begin(),t.end());
    return {times[0][repeats/2],times[1][repeats/2],times[2][repeats/2],
            100.*(1.-double(fired)/(samples*cols*bits)),100.*std::sqrt(error/norm),setup,times[3][repeats/2],
            fired ? 100.*(1.-double(onsets)/fired) : 0.,times[4][repeats/2],times[5][repeats/2]};
}
} // namespace shinkei::lab
