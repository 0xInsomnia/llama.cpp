#pragma once

#include "ggml.h"

namespace shinkei {

// One FP32 decode token, one sequence. Dimensions below use GGML order
// (first axis contiguous). Inputs are post-activation, as in sse.h.
struct inputs {
    ggml_tensor * q;       // [128,32,2], shared then routed
    ggml_tensor * k;       // [128,32,2]
    ggml_tensor * v;       // [128,32]
    ggml_tensor * g;       // [32,2], log decay
    ggml_tensor * beta;    // [32,2], already sigmoid
    ggml_tensor * logits;  // [4]
    ggml_tensor * state;   // [128,128,32,5], FP32 or compact FP16, shared bank first
};

struct result {
    ggml_tensor * output;  // [128,32], before normalization/window merge
    ggml_tensor * updated; // in-place view of state, same dimensions
    ggml_tensor * banks;   // [3] I32, shared + two selected banks
};

// Keep state in persistent storage. Expand both output and updated in the
// graph. Clear state before the first token of each unrelated sequence.
result build_step(ggml_context * ctx, const inputs & in, bool direct=true);

} // namespace shinkei
