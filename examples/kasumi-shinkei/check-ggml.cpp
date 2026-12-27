#include "sse-ggml.h"
#include "sse.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

namespace {
constexpr int H = 32, D = 128, N = H * D, B = D * N;
float * data(ggml_tensor * t) { return static_cast<float *>(t->data); }

bool close(float actual, float expected, float & peak) {
    const float error = std::abs(actual - expected);
    peak = std::max(peak, error);
    return std::isfinite(error) && error <= 2e-6f + 2e-5f * std::abs(expected);
}

bool check(int threads) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> arena(
        ggml_init({1u << 20, nullptr, true}), ggml_free);
    auto * ctx = arena.get();
    if (!ctx) {
        return false;
    }
    auto tensor = [ctx](int a, int b = 1, int c = 1, int d = 1) {
        return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, a, b, c, d);
    };
    shinkei::inputs in = {tensor(D, H, 2), tensor(D, H, 2), tensor(D, H), tensor(H, 2),
                          tensor(H, 2), tensor(4), tensor(D, D, H, 5)};
    auto * buft = ggml_backend_cpu_buffer_type();
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> persistent(
        ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft), ggml_backend_buffer_free);
    if (!persistent) {
        return false;
    }
    auto result = shinkei::build_step(ctx, in);
    ggml_set_output(result.output);
    ggml_set_output(result.banks);
    auto * graph = ggml_new_graph_custom(ctx, 256, false);
    ggml_build_forward_expand(graph, result.output);
    ggml_build_forward_expand(graph, result.updated);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> scratch(
        ggml_gallocr_new(buft), ggml_gallocr_free);
    if (!scratch || !ggml_gallocr_alloc_graph(scratch.get(), graph)) {
        return false;
    }
    if (result.updated->data != in.state->data) {
        std::fprintf(stderr, "Expected persistent state to be updated in place\n");
        return false;
    }
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1, 1);
    std::vector<float> state(5 * B), before(5 * B), out(N);
    ggml_set_zero(in.state);
    float peak_out = 0, peak_state = 0;
    constexpr float routes[][4] = {
        {4,3,0,1}, {1,0,3,4}, {4,1,3,0}, {1,4,0,3},
        {1000,-900,-800,999}, {0,-7,-9,-10}, {3,4,2,1}, {1,2,4,3},
    };
    constexpr int steps = 32;
    for (int t = 0; t < steps; ++t) {
        if (t == 16) { // Reuse the same graph for a fresh sequence.
            ggml_set_zero(in.state);
            std::fill(state.begin(), state.end(), 0.0f);
        }
        for (auto * x : {in.q, in.k, in.v, in.logits}) {
            for (int i = 0; i < ggml_nelements(x); ++i) {
                data(x)[i] = dist(rng);
            }
        }
        if (t < 8) {
            std::memcpy(data(in.logits), routes[t], sizeof(routes[t]));
        }
        for (int i = 0; i < 2 * H; ++i) {
            data(in.g)[i] = t == 6 ? 0.0f : -std::abs(dist(rng));
            data(in.beta)[i] = t == 6 ? 0.0f : std::abs(dist(rng));
        }
        if (t == 2 || t == 5) {
            for (int i = 0; i < 2 * N; ++i) {
                data(in.q)[i] *= t == 2 ? 0.0f : 0.002f;
                data(in.k)[i] *= t == 2 ? 0.0f : 0.002f;
            }
        }
        std::memcpy(before.data(), in.state->data, ggml_nbytes(in.state));
        shinkei_step(state.data(), data(in.q), data(in.k), data(in.v),
                     data(in.g), data(in.beta), data(in.logits), out.data());
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "Graph failed at step %d\n", t);
            return false;
        }
        int expected[] = {1, 2, 3, 4};
        std::sort(expected, expected + 4, [&](int a, int b) {
            return data(in.logits)[a-1] > data(in.logits)[b-1];
        });
        auto * ids = static_cast<const int32_t *>(result.banks->data);
        if (ids[0] != 0 || ids[1] != expected[0] || ids[2] != expected[1]) {
            std::fprintf(stderr, "Wrong route at step %d: %d %d %d\n", t, ids[0], ids[1], ids[2]);
            return false;
        }
        for (int i = 2; i < 4; ++i) {
            const int off = expected[i] * B;
            if (std::memcmp(data(in.state) + off, before.data() + off, B * sizeof(float))) {
                std::fprintf(stderr, "Inactive bank changed at step %d\n", t);
                return false;
            }
        }
        for (int i = 0; i < N; ++i) {
            if (!close(data(result.output)[i], out[i], peak_out)) {
                std::fprintf(stderr, "Output mismatch step=%d index=%d got=%g expected=%g\n",
                             t, i, data(result.output)[i], out[i]);
                return false;
            }
        }
        // GGML keeps K contiguous. The reference keeps V contiguous.
        for (int off = 0; off < 5 * B; off += D * D) {
            for (int j = 0; j < D; ++j) {
                for (int i = 0; i < D; ++i) {
                    const float got = data(in.state)[off + j * D + i];
                    const float want = state[off + i * D + j];
                    if (!close(got, want, peak_state)) {
                        std::fprintf(stderr, "State mismatch step=%d bank=%d got=%g expected=%g\n",
                                     t, off / B, got, want);
                        return false;
                    }
                }
            }
        }
    }
    std::printf("GGML scratch=%zu bytes, compute workspace=%zu bytes\n",
                ggml_gallocr_get_buffer_size(scratch.get(), 0), plan.work_size);
    std::printf("PASS threads=%d steps=%d max_abs_output=%.3g max_abs_state=%.3g\n",
                threads, steps, peak_out, peak_state);
    return true;
}
} // namespace

int main() {
    ggml_cpu_init();
    return check(1) && check(4) ? 0 : 1;
}
