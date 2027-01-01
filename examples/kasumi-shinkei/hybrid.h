#pragma once

#include "ggml.h"
#include <cstdint>
#include <memory>

namespace shinkei {

// SpikingBrain 2.0 rsft_config, one sequence, one output token or a causal prompt block.
constexpr int dim = 128, heads = 32, kv_heads = 8, window = 128;
constexpr int width = 2560, intermediate = 9728;

enum class window_path { original, direct, prefix, adaptive };

// One dispatcher per independent position input. Layers with the same
// position share it. Each prompt column needs its own dispatcher.
struct window_dispatch;
std::shared_ptr<window_dispatch> new_dispatch(window_path path);
inline bool use_direct(int capacity,int position) {
    return position >= (3*capacity)/4;
}

struct window_cache {
    ggml_tensor * keys;    // [dim*kv_heads, capacity], RoPE already applied
    ggml_tensor * values;  // [dim*kv_heads, capacity] for original, transposed otherwise
    ggml_tensor * pos;     // I32 absolute position
    ggml_tensor * slot;    // I32 circular write index
    ggml_tensor * mask;    // [capacity] additive padding mask
    window_path path = window_path::original;
    std::shared_ptr<window_dispatch> dispatch{};
};

// Allocate in persistent storage. Reset before use, then call prepare_token
// with consecutive zero-based positions before each graph execution.
window_cache new_cache(ggml_context * ctx, int capacity = window,
                       window_path path = window_path::original);
// Pass a prefix length only after a full reset and consecutive writes from slot zero.
void reset_cache(const window_cache & cache, int written = -1);
void prepare_token(const window_cache & cache, int32_t position);

// Input projections before Q/K normalization. Returns [dim,heads].
// Both cache writes are dependencies of the returned tensor.
ggml_tensor * build_window(ggml_context * ctx, const window_cache & cache,
                           ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
                           ggml_tensor * q_norm, ggml_tensor * k_norm);

// Checkpoint names relative to one hybrid layer. Matrix shapes use GGML
// order [input,output]. The resolver must return contiguous tensors. Vectors are FP32.
using resolve_weight = ggml_tensor * (*)(void *, const char *, int, int);
struct block_result {
    ggml_tensor * output;           // [width] after second residual
    ggml_tensor * updated;          // persistent recurrent write, also expand this
    ggml_tensor * attention;        // merged attention before the first residual
    ggml_tensor * local;            // local attention before output projection
};

block_result build_hybrid(ggml_context * ctx, ggml_tensor * hidden,
                          ggml_tensor * recurrent, const window_cache & cache,
                          resolve_weight resolve, void * user);
// Single-token causal attention used by the global layer and by MoBA
// when the entire sequence fits inside one 4096-token chunk.
ggml_tensor * build_dense(ggml_context * ctx, ggml_tensor * hidden,
                           const window_cache & cache, resolve_weight resolve, void * user);
// One cache view per column, with distinct positions/masks but shared K/V.
// Expand the writes in causal order. Independent projections use all columns.
block_result hybrid_batch(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * hidden,
                          ggml_tensor * recurrent, const window_cache * caches,
                          resolve_weight resolve, void * user);
ggml_tensor * dense_batch(ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * hidden,
                          const window_cache * caches, resolve_weight resolve, void * user);
} // namespace shinkei
