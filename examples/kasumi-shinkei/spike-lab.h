#pragma once
// Isolated single-thread CPU experiment. Never supplies logits to the sampler.
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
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
    float scale;
    void transpose() {
        for (int i=0;i<tile;i++)
            for (int j=0;j<tile;j++) column[j][i]=row[i][j];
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
inline float encode(const float * x,vector128 & a) {
    float peak=0;
    for (int j=0;j<tile;j++) peak=std::max(peak,std::abs(x[j]));
    const float s=scale_for(peak);
    for (int j=0;j<tile;j++) a[j]=quant(x[j],s);
    return s;
}

inline void dense(const matrix & w,const vector128 & a,integers & out) {
    for (int i=0;i<tile;i++) {
#if defined(__ARM_FEATURE_DOTPROD) && defined(__aarch64__)
        int32x4_t sum=vdupq_n_s32(0);
        for (int j=0;j<tile;j+=16)
            sum=vdotq_s32(sum,vld1q_s8(w.row[i].data()+j),vld1q_s8(a.data()+j));
        out[i]=vaddvq_s32(sum);
#else
        int32_t sum=0;
        for (int j=0;j<tile;j++) sum+=int(w.row[i][j])*int(a[j]);
        out[i]=sum;
#endif
    }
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
    double q6_us, int8_us, spike_us, inactive, relative_error, setup_ms;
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
            else spiking(w,a,sums);
            for (int i=0;i<tile;i++) y[i]+=s*float(sums[i]);
        }
    };
    double error=0,norm=0;
    int fired=0;
    for (const auto & x:xs) {
        check();
        for (int b=0;b<blocks;b++) {
            vector128 a;
            integers d,e;
            encode(x.data()+b*tile,a);
            dense(weights[b],a,d);
            fired+=spiking(weights[b],a,e);
            if (d!=e) throw std::runtime_error("Errore di parita INT8");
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
    std::array<double,repeats> times[3];
    std::array<output,samples> ys;
    volatile float sink=0;
    for (int pass=-1;pass<repeats;pass++) {
        for (int k=0;k<3;k++) {
            check();
            const int path=(pass+3+k)%3;
            auto begin=timer::now();
            for (int n=0;n<samples;n++) project(path,xs[n],ys[n]);
            double us=std::chrono::duration<double,std::micro>(timer::now()-begin).count()/samples;
            for (const auto & y:ys) for (float v:y) sink+=v;
            if (pass>=0) times[path][pass]=us;
        }
    }
    for (auto & t:times) std::sort(t.begin(),t.end());
    return {times[0][repeats/2],times[1][repeats/2],times[2][repeats/2],
            100.*(1.-double(fired)/(samples*cols*bits)),100.*std::sqrt(error/norm),setup};
}
} // namespace shinkei::lab
