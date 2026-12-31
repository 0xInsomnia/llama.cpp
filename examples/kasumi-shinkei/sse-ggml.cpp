#include "sse-ggml.h"

#include <cmath>

namespace shinkei {
namespace {
constexpr int D = 128, H = 32, N = D * H, B = D * N;
constexpr int active = 3;

void require_shape(ggml_tensor * x, int d0, int d1 = 1, int d2 = 1, int d3 = 1) {
    GGML_ASSERT(x && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(x->ne[0] == d0 && x->ne[1] == d1 && x->ne[2] == d2 && x->ne[3] == d3);
}
} // namespace

void update_active(ggml_tensor *, int, int, void *);

result build_step(ggml_context * ctx, const inputs & in, bool direct) {
    require_shape(in.q, D, H, 2);
    require_shape(in.k, D, H, 2);
    require_shape(in.v, D, H);
    require_shape(in.g, H, 2);
    require_shape(in.beta, H, 2);
    require_shape(in.logits, 4);
    // A compact persistent bank is promoted by get_rows before the GDN.
    // set_rows rounds only the three banks actually updated by this token.
    GGML_ASSERT(in.state && ggml_is_contiguous(in.state));
    GGML_ASSERT(in.state->type == GGML_TYPE_F32 || in.state->type == GGML_TYPE_F16);
    GGML_ASSERT(in.state->ne[0] == D && in.state->ne[1] == D &&
                in.state->ne[2] == H && in.state->ne[3] == 5);

    // The router is shared by all heads. Keep the original four-way softmax
    // probabilities: there is no second softmax after selecting two banks.
    auto * prob = ggml_soft_max(ctx, in.logits);
    auto * top = ggml_argsort_top_k(ctx, prob, 2);
    // Build constants as graph ops so the caller may defer allocation.
    auto * numbers = ggml_arange(ctx, 0.0f, 5.0f, 1.0f);
    auto * indices = ggml_cast(ctx, numbers, GGML_TYPE_I32);
    auto * zero = ggml_view_1d(ctx, indices, 1, 0);
    auto * ids = ggml_view_2d(ctx, indices, 1, 4, sizeof(int32_t), sizeof(int32_t));
    auto * routed = ggml_get_rows(ctx, ids, top);
    auto * banks = ggml_concat(ctx, zero, ggml_reshape_1d(ctx, routed, 2), 0);
    auto * one = ggml_view_1d(ctx, numbers, 1, sizeof(float));
    auto * weights = ggml_get_rows(ctx, ggml_reshape_2d(ctx, prob, 1, 4), top);
    weights = ggml_concat(ctx, one, weights, 1);
    weights = ggml_reshape_4d(ctx, weights, 1, 1, 1, active);

    // Pack the active banks as three independent one-token sequences.
    // Projection indices [0,1,1] select the shared path once and routed path twice.
    auto * paths = ggml_concat(ctx, ggml_view_1d(ctx, indices, 2, 0),
                             ggml_view_1d(ctx, indices, 1, sizeof(int32_t)), 0);
    auto pack = [&](ggml_tensor * x, int width) {
        auto * rows = ggml_get_rows(ctx, ggml_reshape_2d(ctx, x, width * H, 2), paths);
        return ggml_reshape_4d(ctx, rows, width, H, 1, active);
    };
    auto normalized = [&](ggml_tensor * x) {
        auto * weighted = ggml_mul(ctx, pack(x, D), weights);
        // x / sqrt(sum(x^2) + eps). GGML l2_norm clamps the denominator
        // instead, which changes weakly routed heads.
        auto * rms = ggml_rms_norm(ctx, weighted, 1e-6f / D);
        return ggml_scale(ctx, rms, 1.0f / std::sqrt(float(D)));
    };
    auto * q=normalized(in.q);
    auto * k=normalized(in.k);
    auto * all=ggml_reshape_2d(ctx,in.state,B,5);
    ggml_tensor * packed;
    const bool inplace=direct && in.state->type==GGML_TYPE_F32;
    if (inplace) {
        ggml_tensor * args[]={q,k,in.v,in.g,in.beta,banks,in.state};
        packed=ggml_custom_4d(ctx,GGML_TYPE_F32,D,H,active,1,args,7,
                              update_active,GGML_N_TASKS_MAX,nullptr);
    } else {
        auto * selected=ggml_reshape_4d(ctx,ggml_get_rows(ctx,all,banks),D,D,H,active);
        auto * v=ggml_repeat_4d(ctx,in.v,D,H,1,active);
        packed=ggml_gated_delta_net_ext(ctx,q,k,v,pack(in.g,1),pack(in.beta,1),
                selected,nullptr,nullptr,nullptr,nullptr,false);
    }
    auto * out=ggml_view_2d(ctx,packed,D,H,D*sizeof(float),0);
    for (int i=1;i<active;++i) {
        auto * part=ggml_view_2d(ctx,packed,D,H,D*sizeof(float),i*N*sizeof(float));
        out=ggml_add(ctx,out,part);
    }
    if (inplace) {
        // Link the updated view to the writer even when the caller expands
        // state first. This also serializes successive prefill tokens.
        auto * updated=ggml_map_custom2_inplace(ctx,in.state,packed,
            [](ggml_tensor *,const ggml_tensor *,const ggml_tensor *,int,int,void *){},1,nullptr);
        return {out,updated,banks};
    }
    auto * next = ggml_view_2d(ctx, packed, B, active, B * sizeof(float), active * N * sizeof(float));
    auto * updated = ggml_set_rows(ctx, all, next, banks);
    return {out, ggml_reshape_4d(ctx, updated, D, D, H, 5), banks};
}
} // namespace shinkei
