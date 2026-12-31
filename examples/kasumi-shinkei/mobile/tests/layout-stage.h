#pragma once
#include "layout-pack.h"

namespace {
struct stage {
    ggml_tensor * gate=nullptr,* up=nullptr,* input=nullptr,* product=nullptr,* down=nullptr;
    thresholds cutoff{};
    std::array<int,5> skipped{};
    int calls=0,trim=0;
    bool oracle=false,dense=false;
    static void fire(ggml_tensor * dst,int ith,int nth,void * user) {
        auto & s=*static_cast<stage *>(user);
        if (!ith) ++s.calls;
        const auto * a=static_cast<const float *>(s.gate->data);
        auto * out=static_cast<float *>(dst->data);
        auto * w=s.up;
        auto dot=ggml_get_type_traits_cpu(w->type)->vec_dot;
        alignas(64) std::array<uint8_t,2*width> q{};
        if (!s.oracle) ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(
            static_cast<const float *>(s.input->data),q.data(),width);
        int omitted=0;
        // Interleave chunks so the silent tail is shared across workers.
        for (int j=64*ith;j<intermediate;j+=64*nth) {
            for (int i=j;i<j+64;i++) {
                if (!s.dense && std::abs(a[i])<s.cutoff[i]) {out[i]=0; ++omitted; continue;}
                if (!s.oracle) dot(width,out+i,0,static_cast<const uint8_t *>(w->data)+w->nb[1]*i,0,q.data(),0,1);
            }
        }
        s.skipped[ith]+=omitted;
    }
    static void project(ggml_tensor * dst,int ith,int nth,void * user) {
        auto & s=*static_cast<stage *>(user);
        auto * w=s.down;
        const auto * x=static_cast<const float *>(s.product->data);
        int last=intermediate;
        if (!s.dense) while (last && x[last-1]==0.f) --last;
        int n=(last+255)/256*256;
        if (!ith) s.trim+=(intermediate-n)/256;
        alignas(64) std::array<uint8_t,2*intermediate> q{};
        auto * impl=ggml_get_type_traits_cpu(w->type);
        if (n) ggml_get_type_traits_cpu(impl->vec_dot_type)->from_float(x,q.data(),n);
        auto * out=static_cast<float *>(dst->data);
        for (int i=width*ith/nth;i<width*(ith+1)/nth;i++) {
            if (!n) out[i]=0;
            else impl->vec_dot(n,out+i,0,static_cast<const uint8_t *>(w->data)+w->nb[1]*i,0,q.data(),0,1);
        }
    }
};
static_assert(intermediate%256==0);

}
