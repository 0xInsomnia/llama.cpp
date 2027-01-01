#include "hybrid.h"
#include "sse-ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cstring>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

namespace shinkei {

// CPU only. The graph is idle during prepare_token(). Both kernels have
// identical FP32 shapes, input edges, task counts and zero conversion work.
// The extra GGML descriptors never enter the graph or allocate data.
// Keep the original result buffer and downstream references when switching.
struct window_dispatch {
    struct pair { ggml_tensor * node; ggml_tensor * other; };
    std::vector<pair> pairs;
    bool direct=true;
    void bind(ggml_tensor * node,ggml_tensor * other) {
        GGML_ASSERT(direct && node->op==GGML_OP_MUL_MAT && other->op==GGML_OP_CUSTOM);
        GGML_ASSERT(node->type==GGML_TYPE_F32 && other->type==GGML_TYPE_F32);
        GGML_ASSERT(ggml_are_same_shape(node,other) && ggml_are_same_stride(node,other));
        for (int i=0;i<GGML_MAX_SRC;++i) GGML_ASSERT(node->src[i]==other->src[i]);
        for (int i=0;i<2;++i) GGML_ASSERT(node->src[i]->type==GGML_TYPE_F32);
        pairs.push_back({node,other});
    }
    void select(bool full) {
        if (direct==full) return;
        for (auto p:pairs) {
            std::swap(p.node->op,p.other->op);
            std::swap(p.node->op_params,p.other->op_params);
        }
        direct=full;
    }
};
std::shared_ptr<window_dispatch> new_dispatch(window_path path) {
    return path==window_path::adaptive ? std::make_shared<window_dispatch>() : nullptr;
}

namespace {
constexpr int N = dim * heads, KV = dim * kv_heads, group = heads / kv_heads;
constexpr float eps = 1e-6f;

void require(ggml_tensor * x, int n, int m = 1) {
    GGML_ASSERT(x && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x));
    GGML_ASSERT(x->ne[0] == n && x->ne[1] == m && x->ne[2] == 1 && x->ne[3] == 1);
}

ggml_tensor * rms(ggml_context * ctx, ggml_tensor * x, ggml_tensor * weight) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), weight);
}
struct projections {
    ggml_context * ctx;
    resolve_weight resolve;
    void * user;

    ggml_tensor * weight(const char * name, int n, int m = 1) {
        auto * w = resolve(user, name, n, m);
        GGML_ASSERT(w && ggml_is_contiguous(w) && w->ne[0] == n && w->ne[1] == m &&
                    w->ne[2] == 1 && w->ne[3] == 1);
        GGML_ASSERT(w->type == GGML_TYPE_F32 || (m > 1 && (w->type == GGML_TYPE_Q4_K ||
                    w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q8_0)));
        return w;
    }
    ggml_tensor * linear(const char * name, ggml_tensor * x, int out) {
        return ggml_mul_mat(ctx, weight(name, int(x->ne[0]), out), x);
    }
    ggml_tensor * finish(ggml_tensor * hidden, ggml_tensor * attention) {
        auto * residual = ggml_add(ctx, hidden, attention);
        auto * y = rms(ctx, residual, weight("mlp_norm.weight", width));
        auto * gate = ggml_silu(ctx, linear("mlp.gate_proj.weight", y, intermediate));
        auto * up = linear("mlp.up_proj.weight", y, intermediate);
        auto * ff = linear("mlp.down_proj.weight", ggml_mul(ctx, gate, up), width);
        return ggml_add(ctx, residual, ff);
    }
};
// Slice a single contiguous column without copying it. GGML stores each
// column in consecutive memory, including the two packed SSE paths.
ggml_tensor * column(ggml_context * ctx, ggml_tensor * x, int i, int d, int h=1, int z=1) {
    GGML_ASSERT(x->ne[0]==d*h*z && ggml_is_contiguous(x) && i<x->ne[1]);
    return ggml_view_3d(ctx, x, d, h, z, d*sizeof(float), d*h*sizeof(float), i*x->nb[1]);
}

ggml_tensor * append(ggml_context * ctx, ggml_tensor * prev, ggml_tensor * y) {
    auto * row=ggml_reshape_2d(ctx, y, N, 1);
    return prev ? ggml_concat(ctx, prev, row, 1) : row;
}

// Time is the innermost dimension of V. Only write the new slot. The next
// operation sees the full update via the GGML node boundary.
void write_slot(ggml_tensor * dst, const ggml_tensor *, const ggml_tensor * row,
                const ggml_tensor * slot, int ith, int nth, void *) {
    const int stride = int(dst->ne[0]);
    const int index = *static_cast<const int32_t *>(slot->data);
    GGML_ASSERT(index >= 0 && index < stride);
    const auto * src = static_cast<const float *>(row->data);
    auto * values = static_cast<float *>(dst->data);
    for (int i = KV*ith/nth; i < KV*(ith+1)/nth; ++i) values[i*stride + index] = src[i];
}

// Keys retain [token][kv head][channel] storage. Masked scores are never
// needed, but the stock softmax still receives the full mask and row length.
void score_prefix(ggml_tensor * dst, int ith, int nth, void * position) {
    const auto * keys = static_cast<const float *>(dst->src[0]->data);
    const auto * queries = static_cast<const float *>(dst->src[1]->data);
    const int pos = *static_cast<const int32_t *>(static_cast<const ggml_tensor *>(position)->data);
    const int capacity = int(dst->ne[0]);
    const int end = std::min(capacity, pos+1);
    auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    for (int h = heads*ith/nth; h < heads*(ith+1)/nth; ++h) {
        float * out = static_cast<float *>(dst->data) + capacity*h;
        const float * key = keys + (h/group)*dim;
        for (int t = 0; t < end; ++t) dot(dim, out+t, 0, key+t*KV, 0, queries+h*dim, 0, 1);
        std::fill(out+end, out+capacity, 0.f);
    }
}

// Use whole SIMD chunks, including zero padding in the final chunk. For
// odd capacities retain the full dot to keep the original scalar tail.
void read_prefix(ggml_tensor * dst, int ith, int nth, void * position) {
    const auto * values = static_cast<const float *>(dst->src[0]->data);
    const auto * prob = static_cast<const float *>(dst->src[1]->data);
    const int pos = *static_cast<const int32_t *>(static_cast<const ggml_tensor *>(position)->data);
    const int capacity = int(dst->src[0]->ne[0]);
    const int end = capacity%128 ? capacity : std::min(capacity, (pos/128+1)*128);
    auto dot = ggml_get_type_traits_cpu(GGML_TYPE_F32)->vec_dot;
    auto * out = static_cast<float *>(dst->data);
    for (int i = KV*ith/nth; i < KV*(ith+1)/nth; ++i) {
        const int base = (i/dim)*group;
        for (int h = base; h < base+group; ++h)
            dot(end, out+h*dim+i%dim, 0, values+i*capacity, 0, prob+h*capacity, 0, 1);
    }
}

ggml_tensor * windows(ggml_context * ctx, ggml_cgraph * graph, const window_cache * caches,
                      ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                      ggml_tensor * q_norm, ggml_tensor * k_norm) {
    ggml_tensor * result=nullptr;
    for (int i=0;i<q->ne[1];i++) {
        auto * y=build_window(ctx, caches[i], column(ctx,q,i,dim,heads),
                             column(ctx,k,i,dim,kv_heads), column(ctx,v,i,dim,kv_heads), q_norm, k_norm);
        // Consume this window before the next token can overwrite a ring slot.
        if (graph) ggml_build_forward_expand(graph,y);
        result=append(ctx,result,y);
    }
    return result;
}
} // namespace

window_cache new_cache(ggml_context * ctx, int capacity, window_path path) {
    GGML_ASSERT(capacity > 0 && capacity <= 4096);
    return {ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, capacity),
            path == window_path::original ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, KV, capacity) :
                                            ggml_new_tensor_2d(ctx, GGML_TYPE_F32, capacity, KV),
            ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1),
            ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1),
            ggml_new_tensor_1d(ctx, GGML_TYPE_F32, capacity), path, new_dispatch(path)};
}

void reset_cache(const window_cache & c, int written) {
    // Invalid V slots must be finite even when their probability is zero.
    // After the first reset, rows beyond the write frontier are still zero.
    const int capacity=int(c.keys->ne[1]);
    const int rows=written<0 ? capacity : std::min(capacity,written);
    if (!rows) return;
    ggml_backend_tensor_memset(c.keys, 0, 0, rows*c.keys->nb[1]);
    if (c.path == window_path::original || rows == capacity) {
        ggml_backend_tensor_memset(c.values, 0, 0, size_t(rows)*KV*sizeof(float));
    } else {
        auto * values = static_cast<float *>(c.values->data);
        for (int i = 0; i < KV; ++i) std::memset(values+i*capacity, 0, rows*sizeof(float));
    }
}

void prepare_token(const window_cache & c, int32_t position) {
    GGML_ASSERT(position >= 0);
    const int32_t capacity = int32_t(c.mask->ne[0]);
    GGML_ASSERT(capacity>0 && capacity<=4096);
    if (c.dispatch) c.dispatch->select(use_direct(capacity,position));
    const int32_t slot = position % capacity;
    // A sliding slice of zeros followed by negative infinities covers
    // every valid mask, including a full ring. No per-token allocation.
    static const auto mask=[] {
        std::array<float,8192> table{};
        std::fill(table.begin()+4096,table.end(),-std::numeric_limits<float>::infinity());
        return table;
    }();
    const int valid=position>=capacity ? capacity : position+1;
    ggml_backend_tensor_set(c.pos, &position, 0, sizeof(position));
    ggml_backend_tensor_set(c.slot, &slot, 0, sizeof(slot));
    ggml_backend_tensor_set(c.mask, mask.data()+(4096-valid), 0, capacity * sizeof(float));
}

ggml_tensor * build_window(ggml_context * ctx, const window_cache & c,
                           ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                           ggml_tensor * q_norm, ggml_tensor * k_norm) {
    const int capacity = int(c.mask->ne[0]);
    require(q, dim, heads);
    require(k, dim, kv_heads);
    require(v, dim, kv_heads);
    require(q_norm, dim);
    require(k_norm, dim);
    require(c.keys, KV, capacity);
    if (c.path == window_path::original) require(c.values, KV, capacity);
    else require(c.values, capacity, KV);
    require(c.mask, capacity);
    auto rotate = [&](ggml_tensor * x, ggml_tensor * norm) {
        return ggml_rope_ext(ctx, rms(ctx, x, norm), c.pos, nullptr, dim,
                             GGML_ROPE_TYPE_NEOX, 524288, 5000000.0f, 1.0f,
                             0.0f, 1.0f, 32.0f, 1.0f);
    };
    q = rotate(q, q_norm);
    k = rotate(k, k_norm);
    auto push = [&](ggml_tensor * bank, ggml_tensor * row) {
        auto * written = ggml_set_rows(ctx, bank, ggml_reshape_2d(ctx, row, KV, 1), c.slot);
        return ggml_reshape_3d(ctx, written, dim, kv_heads, capacity);
    };
    // K and V are permuted identically in time. Slot order is irrelevant
    // because the absolute rotary phases are already encoded in Q/K.
    auto * keys = ggml_permute(ctx, push(c.keys, k), 0, 2, 1, 3);
    ggml_tensor * values;
    if (c.path == window_path::original) {
        values = ggml_cont(ctx, ggml_permute(ctx, push(c.values, v), 1, 2, 0, 3));
    } else {
        auto * updated = ggml_map_custom3_inplace(ctx, c.values, v, c.slot, write_slot, GGML_N_TASKS_MAX, nullptr);
        values = ggml_reshape_3d(ctx, updated, capacity, dim, kv_heads);
    }
    auto * grouped = ggml_reshape_3d(ctx, q, dim, group, kv_heads);
    // pos is persistent, already an input of both rotary projections.
    // Keep it in custom userdata so the two variants use exactly the same
    // input edges. MUL_MAT would interpret a third source as a scale.
    auto product = [&](ggml_tensor * a,ggml_tensor * b,ggml_custom_op_t fn) {
        if (c.path==window_path::original || c.path==window_path::direct)
            return ggml_mul_mat(ctx,a,b);
        ggml_tensor * args[]={a,b};
        auto * partial=ggml_custom_4d(ctx,GGML_TYPE_F32,a->ne[1],b->ne[1],b->ne[2],1,
                                      args,2,fn,GGML_N_TASKS_MAX,c.pos);
        if (c.path==window_path::prefix) return partial;
        GGML_ASSERT(c.path==window_path::adaptive && c.dispatch);
        auto * full=ggml_mul_mat(ctx,a,b);
        c.dispatch->bind(full,partial);
        return full;
    };
    auto * scores = product(keys,grouped,score_prefix);
    auto * mask = ggml_repeat_4d(ctx, c.mask, capacity, group, 1, 1);
    auto * prob = ggml_soft_max_ext(ctx, scores, mask, 1.0f / std::sqrt(float(dim)), 0.0f);
    auto * output = product(values,prob,read_prefix);
    return ggml_reshape_2d(ctx, output, dim, heads);
}

block_result hybrid_batch(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * hidden,
                          ggml_tensor * recurrent, const window_cache * caches,
                          resolve_weight resolve, void * user) {
    const int count=int(hidden->ne[1]);
    require(hidden, width, count);
    GGML_ASSERT(count==1 || graph);
    GGML_ASSERT(resolve);
    GGML_ASSERT(caches[0].mask->ne[0] == window);
    projections proj{ctx, resolve, user};
    auto weight = [&](const char * name, int n) { return proj.weight(name, n); };
    auto linear = [&](const char * name, ggml_tensor * x, int out) { return proj.linear(name, x, out); };
    auto * x = rms(ctx, hidden, weight("attn_norm.weight", width));
    auto pair = [&](const char * base, const char * down, const char * up) {
        auto * shared = linear(base, x, N);
        auto * routed = ggml_add(ctx, shared, linear(up, linear(down, x, dim), N));
        return ggml_silu(ctx, ggml_concat(ctx, shared, routed, 0));
    };
    auto * q = pair("attn.sse_q_proj.weight", "attn.lora_q_proj.0.weight", "attn.lora_q_proj.1.weight");
    auto * k = pair("attn.sse_k_proj.weight", "attn.lora_k_proj.0.weight", "attn.lora_k_proj.1.weight");
    auto * v = ggml_silu(ctx, linear("attn.sse_v_proj.weight", x, N));
    auto * dt = ggml_add(ctx, linear("attn.sse_a_proj.weight", x, 2*heads), weight("attn.dt_bias", 2*heads));
    auto * decay = ggml_neg(ctx, ggml_exp(ctx, weight("attn.A_log", 2*heads)));
    auto * g = ggml_mul(ctx, ggml_softplus(ctx, dt), decay);
    auto * beta = ggml_sigmoid(ctx, linear("attn.sse_b_proj.weight", x, 2*heads));
    auto * logits = linear("attn.sse_e_proj.weight", x, 4);
    ggml_tensor * sequence=nullptr;
    for (int i=0;i<count;i++) {
        auto sse=build_step(ctx, {column(ctx,q,i,dim,heads,2), column(ctx,k,i,dim,heads,2),
            column(ctx,v,i,dim,heads), column(ctx,g,i,heads,2), column(ctx,beta,i,heads,2),
            column(ctx,logits,i,4), recurrent});
        recurrent=sse.updated;
        if (graph) {
            ggml_build_forward_expand(graph,recurrent);
            ggml_build_forward_expand(graph,sse.output);
        }
        sequence=append(ctx,sequence,sse.output);
    }
    auto * memory = rms(ctx, ggml_reshape_2d(ctx,sequence,dim,heads*count),
                        weight("attn.sse_o_norm.weight", dim));
    auto * local = windows(ctx, graph, caches, linear("attn.swa_q_proj.weight", x, N),
        linear("attn.swa_k_proj.weight", x, KV), linear("attn.swa_v_proj.weight", x, KV),
        weight("attn.swa_q_norm.weight", dim), weight("attn.swa_k_norm.weight", dim));
    local=ggml_reshape_2d(ctx,local,dim,heads*count);
    auto merge = [&](ggml_tensor * y, const char * proj, const char * norm) {
        return rms(ctx, linear(proj, ggml_reshape_2d(ctx, y, N, count), width), weight(norm, width));
    };
    auto * a = merge(memory, "attn.sse_o_proj.weight", "attn.sse_merge_norm.weight");
    auto * b = merge(local, "attn.swa_o_proj.weight", "attn.swa_merge_norm.weight");
    auto * attention = ggml_scale(ctx, ggml_add(ctx, a, b), 0.5f);
    return {proj.finish(hidden, attention), recurrent, attention, local};
}

ggml_tensor * dense_batch(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * hidden, const window_cache * caches,
                           resolve_weight resolve, void * user) {
    const int count=int(hidden->ne[1]);
    require(hidden, width, count);
    GGML_ASSERT(count==1 || graph);
    projections proj{ctx, resolve, user};
    auto * x = rms(ctx, hidden, proj.weight("attn_norm.weight", width));
    auto * local = windows(ctx, graph, caches, proj.linear("attn.q_proj.weight", x, N),
        proj.linear("attn.k_proj.weight", x, KV), proj.linear("attn.v_proj.weight", x, KV),
        proj.weight("attn.q_norm.weight", dim), proj.weight("attn.k_norm.weight", dim));
    auto * attention = proj.linear("attn.o_proj.weight", local, width);
    return proj.finish(hidden, attention);
}

block_result build_hybrid(ggml_context * ctx, ggml_tensor * hidden,
                          ggml_tensor * recurrent, const window_cache & cache,
                          resolve_weight resolve, void * user) {
    return hybrid_batch(ctx,nullptr,hidden,recurrent,&cache,resolve,user);
}

ggml_tensor * build_dense(ggml_context * ctx, ggml_tensor * hidden, const window_cache & cache,
                           resolve_weight resolve, void * user) {
    return dense_batch(ctx,nullptr,hidden,&cache,resolve,user);
}
} // namespace shinkei
