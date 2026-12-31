// Built as part of this example's local ggml-cpu target to match GDN's
// arithmetic and CPU feature flags. This kernel only handles one token,
// 32 heads, three distinct active banks and scalar log decay per head.
#include "vec.h"
#include <cmath>

namespace shinkei {
void update_active(ggml_tensor *, int, int, void *);

void update_active(ggml_tensor * dst, int ith, int nth, void *) {
    constexpr int D=128, H=32, M=D*D;
    const auto * q=static_cast<const float *>(dst->src[0]->data);
    const auto * k=static_cast<const float *>(dst->src[1]->data);
    const auto * v=static_cast<const float *>(dst->src[2]->data);
    const auto * g=static_cast<const float *>(dst->src[3]->data);
    const auto * beta=static_cast<const float *>(dst->src[4]->data);
    const auto * route=static_cast<const int32_t *>(dst->src[5]->data);
    auto * state=static_cast<float *>(dst->src[6]->data);
    auto * out=static_cast<float *>(dst->data);
    GGML_ASSERT(route[0]==0 && route[1]>0 && route[1]<5 &&
                route[2]>0 && route[2]<5 && route[1]!=route[2]);
    // Each worker owns disjoint (bank, head) pairs. No reduction races.
    const float scale=1.f/std::sqrt(float(D));
    for (int i=3*H*ith/nth; i<3*H*(ith+1)/nth; ++i) {
        const int h=i%H, path=(i<H ? 0 : H)+h;
        float * s=state+(route[i/H]*H+h)*M;
        const float decay=std::exp(g[path]);
        const float * key=k+i*D, * query=q+i*D;
        // A row of the transposed state is independent of every other row.
        // Consume its updated values before leaving the cache line.
        for (int j=0;j<D;j++) {
            float * row=s+j*D;
            float pred=0, sum=0;
            ggml_vec_scale_f32(D,row,decay);
            ggml_vec_dot_f32(D,&pred,0,row,0,key,0,1);
            const float delta=(v[h*D+j]-pred)*beta[path];
            ggml_vec_mad_f32(D,row,key,delta);
            ggml_vec_dot_f32(D,&sum,0,row,0,query,0,1);
            out[i*D+j]=sum*scale;
        }
    }
}
} // namespace shinkei
