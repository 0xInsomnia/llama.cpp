#pragma once
#include <atomic>
#include <cstdio>

// Static CPU linker hook. One decoder, one independent prompt at a time.
// The final layer sees only the selected final prompt row, so leave it dense.
#ifdef SHINKEI_FUSED
// Pinned static CPU library. The split SwiGLU uses this same vector SiLU.
extern "C" void ggml_vec_silu_f32(int, float *, const float *);
#endif
namespace pulse {
enum policy { dense, skip, oracle, all };
static policy mode=dense;
#ifdef SHINKEI_QWEN35
constexpr int width=2560, rows=9216, count=31;
constexpr const char * arch="qwen35";
#else
constexpr int width=2560, rows=9728, count=35;
constexpr const char * arch="qwen3";
#endif
#ifdef SHINKEI_SWEEP
static float risk=.035f;
#else
constexpr float risk=.035f;
#endif
static_assert(sizeof(float)==sizeof(uint32_t));
struct stage {
    float mean[rows], threshold[rows];
    int calls=0, fitted=0;
    std::atomic<int> omitted{0};
#ifdef SHINKEI_SELECTIVE
    alignas(64) std::atomic<int> tile{0};
#endif
    size_t stride=0;
};
static stage stages[count];
#ifdef SHINKEI_SELECTIVE
// Only calibrate on the final text block. An image or a prompt split
// into chunks must never be treated as a generated token.
static bool generating=false, fitting=false;
static float min_fraction=.12f;
// A worker finishing early can take another tile, including on mixed CPU cores.
// This is reset by the single caller before a synchronous decode.
static bool balance=true;
static void prepare_step() {
    if(mode==skip && balance) for(auto & s:stages)
        if(s.fitted) s.tile.store(0,std::memory_order_relaxed);
}
#endif
static void reset() {
    for (auto & s:stages) {
        s.calls=s.fitted=0;
        s.omitted=0;
        s.stride=0;
    }
}
static void validate() {
    for (auto & s:stages)
        check(s.fitted==1 && s.stride && s.calls==stages[0].calls,"incomplete prompt calibration or decode");
}
static int64_t avoided(bool bytes=false) {
    int64_t sum=0;
    for (auto & s:stages) sum+=s.omitted.load()*(bytes?int64_t(s.stride):1);
    return sum;
}
// A monotone positive-float histogram with 16 buckets per octave.
// Returning the lower edge conservatively excludes the crossing bucket.
static unsigned bucket(float v) {
    uint32_t bits;
    std::memcpy(&bits,&v,4);
    return bits>>19;
}
static float edge(unsigned b) {
    uint32_t bits=b<<19;
    float v;
    std::memcpy(&v,&bits,4);
    return v;
}
#if defined(SHINKEI_SELECTIVE) && defined(SHINKEI_FUSED)
#ifdef SHINKEI_STARTUP
static bool fast_fit=true;
#else
constexpr bool fast_fit=true;
#endif
// Single CPU decoder. Keep one block of SiLU output in L1 during fitting.
// Use the same vector SiLU as fire(), including the pinned ARM NEON path.
alignas(64) static float fit_gate[512];
static_assert(rows%512==0);
#endif
static void calibrate(ggml_tensor * dst,int ith,int,void * user) {
    if (ith) return;
    auto & s=*static_cast<stage *>(user);
    auto * up=static_cast<const float *>(dst->src[0]->data);
    auto * raw=static_cast<const float *>(dst->src[1]->data);
    // Keep the entire prompt unchanged, including positions outside the fit.
    if(dst->data!=up) std::memcpy(dst->data,up,ggml_nbytes(dst));
    int n=int(dst->ne[1]), take=std::min(n,24);
    if (take<8) return;
    up+=size_t(n-take)*rows;
    raw+=size_t(n-take)*rows;
    std::array<float,rows> sq{};
    std::fill_n(s.mean,rows,0.f);
    for (int k=0;k<take;k++) for (int j=0;j<rows;j++) {
        float y=up[k*rows+j];
        s.mean[j]+=y;
        sq[j]+=y*y;
    }
    double v=0;
    for (int j=0;j<rows;j++) {
        float mu=s.mean[j]/take;
        s.mean[j]=mu*.75f;
        sq[j]=std::max(0.f,sq[j]/take-1.5f*mu*mu+s.mean[j]*s.mean[j]);
        v+=sq[j];
    }
    float floor=float(v/rows)*.0625f+1e-20f;
    for (int j=0;j<rows;j++) sq[j]=std::sqrt(sq[j]+floor);
    std::array<double,4096> loss{};
#ifdef SHINKEI_SELECTIVE
    std::array<unsigned,4096> population{};
#endif
    double energy=0;
    for (int k=0;k<take;k++) for (int j=0;j<rows;j++) {
        float x=raw[k*rows+j],y=up[k*rows+j];
        float g;
#if defined(SHINKEI_SELECTIVE) && defined(SHINKEI_FUSED)
        if(fast_fit){
            if(j%512==0)ggml_vec_silu_f32(512,fit_gate,raw+k*rows+j);
            g=std::abs(fit_gate[j%512]);
        } else
#endif
        g=std::abs(x/(1.f+std::exp(-x)));
        double total=double(g)*y,delta=double(g)*(y-s.mean[j]);
        auto bin=bucket(g*sq[j]);
        if (bin>=loss.size()) return;
        loss[bin]+=delta*delta;
#ifdef SHINKEI_SELECTIVE
        ++population[bin];
#endif
        energy+=total*total;
    }
    if (!std::isfinite(energy) || energy<=0) return;
    double left=energy*risk*risk;
    unsigned b=0;
    while (b<loss.size() && left>=loss[b]) left-=loss[b++];
    if (b>=loss.size()) return;
    for (int j=0;j<rows;j++) s.threshold[j]=edge(b)/sq[j];
#ifdef SHINKEI_SELECTIVE
    // Predict whether the cost of checks can be amortized on this layer.
    // Use the same positions and the same threshold as the error budget.
    unsigned quiet=0;
    for (unsigned i=0;i<b;i++) quiet+=population[i];
    s.fitted=quiet>=min_fraction*rows*take;
#else
    ++s.fitted;
#endif
}
// In oracle mode the stock dense output is already available in src[1].
// The skip path has no graph dependency on that matrix product.
static void fire(ggml_tensor * dst,int ith,int nth,void * user) {
    auto & s=*static_cast<stage *>(user);
    if (!ith) ++s.calls;
    auto * gate=static_cast<const float *>(dst->src[0]->data);
    auto * input=static_cast<const float *>(dst->src[1]->data);
    auto * w=dst->src[2];
    auto * out=static_cast<float *>(dst->data);
    auto * weights=static_cast<const uint8_t *>(w->data);
    auto * traits=ggml_get_type_traits_cpu(w->type);
    alignas(64) uint8_t q[2*width];
    if (mode!=oracle) ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float(input,q,width);
    int silent=0;
    // Whole 64-row tiles keep vector arithmetic and output lines aligned.
    const float * base_gate=gate;
    auto run=[&](int first,int end){
        const float * active_gate=base_gate;
#ifdef SHINKEI_FUSED
        if (mode!=oracle) {
            ggml_vec_silu_f32(end-first,out+first,base_gate+first);
            active_gate=out;
        }
#endif
        for (int j=first;j<end;j++) {
            const float activation=active_gate[j];
            if (s.fitted==1 && mode!=all && std::abs(activation)<s.threshold[j]) {
                out[j]=s.mean[j];
                ++silent;
            } else if (mode==oracle) out[j]=input[j];
            else traits->vec_dot(width,out+j,0,weights+j*w->nb[1],0,q,0,1);
#ifdef SHINKEI_FUSED
            if (mode!=oracle) out[j]*=activation;
#endif
        }
    };
    static_assert(rows%128==0);
#ifdef SHINKEI_SELECTIVE
    if(balance && mode==skip) {
        constexpr int tile=128;
        for(int start;(start=s.tile.fetch_add(tile,std::memory_order_relaxed))<rows;)
            run(start,start+tile);
    } else
#endif
    run(64*((rows/64)*ith/nth),64*((rows/64)*(ith+1)/nth));
    s.omitted.fetch_add(silent,std::memory_order_relaxed);
}
} // namespace pulse

extern "C" ggml_tensor * __real_ggml_swiglu_split(ggml_context *,ggml_tensor *,ggml_tensor *);
extern "C" ggml_tensor * __wrap_ggml_swiglu_split(ggml_context * ctx,ggml_tensor * gate,ggml_tensor * up) {
    using namespace pulse;
    auto stock=[&](){return __real_ggml_swiglu_split(ctx,gate,up);};
    if (mode==dense || !up || up->op!=GGML_OP_MUL_MAT || !gate || !up->src[0]) return stock();
    auto * w=up->src[0];
    int i=-1,end=0;
    if (std::sscanf(w->name,"blk.%d.ffn_up.weight%n",&i,&end)!=1 || !end || w->name[end] ||
        i<0 || i>=count) return stock();
    auto * x=up->src[1];
    if (!x || x->type!=GGML_TYPE_F32 || gate->type!=GGML_TYPE_F32 || up->type!=GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) ||
        !ggml_is_contiguous(x) || !ggml_are_same_shape(gate,up) || up->src[2] || up->src[3] ||
        w->ne[0]!=width || w->ne[1]!=rows || ggml_nelements(w)!=width*rows ||
        (w->type!=GGML_TYPE_Q4_K && w->type!=GGML_TYPE_Q6_K) || up->ne[0]!=rows ||
        ggml_nrows(up)!=up->ne[1] || x->ne[0]!=width || ggml_nrows(x)!=up->ne[1]) return stock();
    auto * tr=ggml_get_type_traits_cpu(w->type);
    if (!tr->vec_dot || tr->vec_dot_type!=GGML_TYPE_Q8_K ||
        !ggml_get_type_traits_cpu(tr->vec_dot_type)->from_float ||
        ggml_row_size(tr->vec_dot_type,width)>2*width) return stock();
    auto & s=stages[i];
#ifdef SHINKEI_SELECTIVE
    if (generating ? (up->ne[1]!=1 || !s.fitted) : (!fitting || up->ne[1]<8)) return stock();
#endif
    s.stride=w->nb[1];
    ggml_tensor * corrected;
    if (up->ne[1]>1) {
#ifdef SHINKEI_SELECTIVE
        ggml_tensor * args[]={gate};
        corrected=ggml_custom_inplace(ctx,up,args,1,calibrate,1,&s);
#else
        ggml_tensor * args[]={up,gate};
        corrected=ggml_custom_4d(ctx,GGML_TYPE_F32,rows,up->ne[1],1,1,args,2,calibrate,1,&s);
#endif
    } else {
#ifdef SHINKEI_FUSED
        if (mode!=oracle) {
            ggml_tensor * args[]={gate,x,w};
            return ggml_custom_4d(ctx,GGML_TYPE_F32,rows,1,1,1,args,3,fire,GGML_N_TASKS_MAX,&s);
        }
#endif
        ggml_tensor * args[]={ggml_silu(ctx,gate),mode==oracle?up:x,w};
        corrected=ggml_custom_4d(ctx,GGML_TYPE_F32,rows,1,1,1,args,3,fire,GGML_N_TASKS_MAX,&s);
    }
    return __real_ggml_swiglu_split(ctx,gate,corrected);
}
