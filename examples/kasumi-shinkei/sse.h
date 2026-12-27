#pragma once

// CPU reference for one SpikingBrain 2.0 SSEGDNH varlen decode step.
// Flat, contiguous float32 arrays. H=32, D=128. Inputs must be finite.
// state [5,H,D,D] (shared then 4 partitions, K-major, V contiguous)
// q,k [2,H,D] (shared then routed, after activation), v [H,D]
// g,beta [2,H] (log decay and post-sigmoid update), logits [4]
// out [H,D] before normalization and window merge. No buffers may overlap.
extern "C" void shinkei_step(float * state, const float * q, const float * k,
                             const float * v, const float * g, const float * beta,
                             const float * logits, float * out);
