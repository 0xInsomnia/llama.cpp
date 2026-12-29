#pragma once
#include "hybrid.h"
#include "spike-lab.h"

// A CPU replay of real down-projection inputs. No approximate result can
// enter either the recurrent state or the sampler.
namespace shinkei::lab {

// Fold the signed onsets into durations, compacting only active quartets.
// No threshold beyond the quantizer. Keep sixteen outputs in registers
// across active inputs, instead of visiting the output buffer per event.
inline int active_groups(const matrix & w,const vector128 & a,integers & out,int cutoff=0) {
    struct entry { int group; uint32_t lane; };
    entry list[tile/4];
    int count=0;
    for (int j=0;j<tile;j+=4) {
        uint32_t lane;
        std::memcpy(&lane,a.data()+j,4);
        if (!lane) continue;
        // The three lossy trials suppress a whole quartet only when every
        // magnitude is small. A surviving group retains its original bytes.
        if (cutoff && std::abs(int(a[j]))<=cutoff && std::abs(int(a[j+1]))<=cutoff &&
            std::abs(int(a[j+2]))<=cutoff && std::abs(int(a[j+3]))<=cutoff) continue;
        list[count++]={j/4,lane};
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    for (int i=0;i<tile;i+=16) {
        int32x4_t s0=vdupq_n_s32(0),s1=s0,s2=s0,s3=s0;
        for (int j=0;j<count;j++) {
            const auto v=vreinterpretq_s8_u32(vdupq_n_u32(list[j].lane));
            const int8_t * p=w.groups[list[j].group].data()+4*i;
            s0=vdotq_s32(s0,vld1q_s8(p),v);
            s1=vdotq_s32(s1,vld1q_s8(p+16),v);
            s2=vdotq_s32(s2,vld1q_s8(p+32),v);
            s3=vdotq_s32(s3,vld1q_s8(p+48),v);
        }
        vst1q_s32(out.data()+i,s0);
        vst1q_s32(out.data()+i+4,s1);
        vst1q_s32(out.data()+i+8,s2);
        vst1q_s32(out.data()+i+12,s3);
    }
#else
    out.fill(0);
    for (int j=0;j<count;j++) {
        const int group=list[j].group;
        for (int i=0;i<tile;i++)
            for (int k=0;k<4;k++) out[i]+=int(a[group*4+k])*w.groups[group][4*i+k];
    }
#endif
    return count;
}

struct layer_probe {
    static constexpr int n=intermediate, parts=n/tile, rounds=5, methods=7;
    static constexpr int cutoffs[3]={4,8,16};
    static_assert(n%tile==0 && width>=tile);
    struct record {
        ggml_tensor * weight=nullptr;
        ggml_tensor * input=nullptr;
        std::array<std::array<float,n>,samples> xs;
    };
    std::vector<record> records;
    explicit layer_probe(int size):records(size) {}

    void attach(int index,ggml_tensor * residual) {
        auto * down=residual->op==GGML_OP_ADD ? residual->src[1] : nullptr;
        if (!down || down->op!=GGML_OP_MUL_MAT) throw std::runtime_error("Grafo FFN inatteso");
        auto & r=records.at(index);
        r.weight=down->src[0];
        r.input=down->src[1];
        if (!r.weight || r.weight->type!=GGML_TYPE_Q6_K || r.weight->ne[0]!=n ||
            r.weight->ne[1]!=width || !ggml_is_contiguous(r.weight) || !r.input ||
            r.input->op!=GGML_OP_MUL || r.input->type!=GGML_TYPE_F32 ||
            ggml_nelements(r.input)!=n || !ggml_is_contiguous(r.input))
            throw std::runtime_error("Formato FFN inatteso");
        // Preserve the activation until the end of this token's graph.
        ggml_set_output(r.input);
    }
    void capture(int slot) {
        for (auto & r:records) std::memcpy(r.xs.at(slot).data(),r.input->data,n*sizeof(float));
    }

    std::array<double,21> measure(int index,const std::atomic<bool> & stop) const {
        const record & r=records.at(index);
        const auto * w=r.weight;
        const auto * type=ggml_get_type_traits_cpu(w->type);
        const auto unpack=ggml_get_type_traits(w->type)->to_float;
        const auto q8=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float;
        if (!type->vec_dot || !q8 || !unpack || type->vec_dot_type!=GGML_TYPE_Q8_K)
            throw std::runtime_error("Prodotto Q6_K non disponibile");
        auto check=[&](){ if (stop.load(std::memory_order_relaxed)) throw std::runtime_error("Interrotto"); };
        check();
        auto start=timer::now();
        std::vector<matrix> packed(parts);
        std::vector<float> fp(size_t(tile)*n);
        const auto * base=static_cast<const uint8_t *>(w->data)+(width/2)*w->nb[1];
        for (int i=0;i<tile;i++) unpack(base+i*w->nb[1],fp.data()+i*n,n);
        for (int b=0;b<parts;b++) {
            check();
            auto & block=packed[b];
            float peak=0;
            for (int i=0;i<tile;i++)
                for (int j=0;j<tile;j++) peak=std::max(peak,std::abs(fp[i*n+b*tile+j]));
            block.scale=scale_for(peak);
            for (int i=0;i<tile;i++) pack_row(fp.data()+i*n+b*tile,block.scale,block.row[i]);
            block.transpose();
        }
        const double setup=std::chrono::duration<double,std::milli>(timer::now()-start).count();
        std::vector<uint64_t> tmp((ggml_row_size(GGML_TYPE_Q8_K,n)+7)/8);
        auto run=[&](int path,const float * x,output & y,int * skipped=nullptr) {
            if (path==0) {
                q8(x,tmp.data(),n);
                for (int i=0;i<tile;i++)
                    type->vec_dot(n,&y[i],0,base+i*w->nb[1],0,tmp.data(),0,1);
                return;
            }
            y.fill(0);
            for (int b=0;b<parts;b++) {
                vector128 a;
                integers sums;
                const auto & block=packed[b];
                const float scale=encode(x+b*tile,a)*block.scale;
                if (path==1) dense(block,a,sums);
                else if (path==2) spiking(block,a,sums);
                else if (path==3) active_groups(block,a,sums);
                else {
                    int kept=active_groups(block,a,sums,cutoffs[path-4]);
                    if (skipped) *skipped+=tile/4-kept;
                }
                for (int i=0;i<tile;i++) y[i]+=scale*sums[i];
            }
        };
        double error=0,norm=0,loss[3]={};
        int skipped[3]={};
        int fired=0,zeros=0,silent=0,exact=0,checked=0;
        for (const auto & x:r.xs) {
            check();
            exact+=std::count(x.begin(),x.end(),0.f);
            for (int b=0;b<parts;b++) {
                vector128 a;
                integers d,e,g;
                encode(x.data()+b*tile,a);
                zeros+=std::count(a.begin(),a.end(),0);
                dense(packed[b],a,d);
                fired+=spiking(packed[b],a,e);
                silent+=tile/4-active_groups(packed[b],a,g);
                if (d!=e || d!=g) throw std::runtime_error("Somme INT8 diverse");
                checked+=tile;
            }
            output ref,y;
            run(0,x.data(),ref);
            run(1,x.data(),y);
            for (int i=0;i<tile;i++) {
                double diff=double(y[i])-ref[i];
                error+=diff*diff;
                norm+=double(ref[i])*ref[i];
            }
            for (int k=0;k<3;k++) {
                run(4+k,x.data(),y,&skipped[k]);
                for (int i=0;i<tile;i++) {
                    double diff=double(y[i])-ref[i];
                    loss[k]+=diff*diff;
                }
            }
        }
        if (!(norm>0) || !std::isfinite(norm+error)) throw std::runtime_error("Campioni FFN non validi");

        // Warm each path before taking five rotated whole-sample-set timings.
        // Consume every row outside the timed interval, before buffer reuse.
        std::array<std::array<double,rounds>,methods> times;
        std::array<output,samples> ys;
        volatile double sink=0;
        for (int turn=0;turn<=rounds;turn++) {
            for (int j=0;j<methods;j++) {
                check();
                const int path=(turn+j+index)%methods;
                start=timer::now();
                for (int s=0;s<samples;s++) run(path,r.xs[s].data(),ys[s]);
                double us=std::chrono::duration<double,std::micro>(timer::now()-start).count()/samples;
                if (turn) times[path][turn-1]=us;
                double sum=0;
                for (const auto & y:ys) for (float v:y) sum+=v;
                sink=sum;
            }
        }
        if (!std::isfinite(sink)) throw std::runtime_error("Misura FFN non valida");
        for (auto & t:times) std::sort(t.begin(),t.end());
        constexpr double total=n*samples;
        std::array<double,21> result={100*(1-fired/(total*bits)),100*zeros/total,400*silent/total,
                times[0][rounds/2],times[1][rounds/2],times[2][rounds/2],times[3][rounds/2],
                error,norm,setup,double(checked),100*exact/total};
        for (int k=0;k<3;k++) {
            result[12+3*k]=400*skipped[k]/total;
            result[13+3*k]=times[4+k][rounds/2];
            result[14+3*k]=loss[k];
        }
        return result;
    }
};
} // namespace shinkei::lab
