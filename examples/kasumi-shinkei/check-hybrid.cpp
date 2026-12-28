// CPU fixture runner for check-hybrid.py. stdin/stdout are native FP32 streams.
#include "hybrid.h"
#include "ggml-cpu.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace shinkei;
using tensor = ggml_tensor;

struct fixture {
    ggml_context * ctx;
    std::vector<tensor *> weights;
};

tensor * resolve(void * user, const char * name, int n, int m) {
    auto & f = *static_cast<fixture *>(user);
    auto * t = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, n, m);
    ggml_set_name(t, name);
    f.weights.push_back(t);
    return t;
}

// Reproducible, nonuniform vectors and three nonzero coefficients per row.
// Materialize full-sized matrices so GGML executes its normal dense path.
void init_weight(tensor * t) {
    const std::string name = ggml_get_name(t);
    int seed = 0;
    for (size_t i = 0; i < name.size(); ++i) {
        seed += int(i + 1) * name[i];
    }
    const int n = int(t->ne[0]), m = int(t->ne[1]);
    auto * w = static_cast<float *>(t->data);
    ggml_set_zero(t);
    if (m == 1) {
        const float base = name == "attn.A_log" ? -1.0f : name == "attn.dt_bias" ? -2.0f : 1.0f;
        for (int i = 0; i < n; ++i) {
            w[i] = base + float((seed + 17*i) % 31 - 15) / 64;
        }
    } else {
        for (int j = 0; j < m; ++j) {
            for (int a = 0; a < 3; ++a) {
                const int col = (seed + j * (13 + 2*a) + 77*a) % n;
                w[j*n + col] += float((seed + 7*j + 19*a) % 41 - 20) / 32;
            }
        }
    }
}

void read_input(tensor * t) {
    if (std::fread(t->data, 1, ggml_nbytes(t), stdin) != ggml_nbytes(t)) {
        std::fprintf(stderr, "Incomplete fixture input\n");
        std::exit(2);
    }
}

void write_output(tensor * t) {
    if (std::fwrite(t->data, 1, ggml_nbytes(t), stdout) != ggml_nbytes(t)) {
        std::exit(3);
    }
}

int run(bool full, int threads, bool extended, bool real) {
    using arena = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
    arena persist(ggml_init({1u << 20, nullptr, true}), ggml_free);
    arena graph_ctx(ggml_init({2u << 20, nullptr, true}), ggml_free);
    if (!persist || !graph_ctx) {
        return 1;
    }
    auto * p = persist.get();
    auto * ctx = graph_ctx.get();
    fixture f{p, {}};
    auto cache = new_cache(p);
    auto * graph = ggml_new_graph_custom(ctx, 512, false);
    std::vector<tensor *> inputs, outputs;
    tensor * state = nullptr;
    if (full) {
        auto * hidden = ggml_new_tensor_1d(p, GGML_TYPE_F32, width);
        state = ggml_new_tensor_4d(p, GGML_TYPE_F32, dim, dim, heads, 5);
        auto r = build_hybrid(ctx, hidden, state, cache, resolve, &f);
        inputs = {hidden};
        outputs = {r.local, r.attention, r.output};
        ggml_build_forward_expand(graph, r.output);
        ggml_build_forward_expand(graph, r.updated);
    } else {
        auto * q = ggml_new_tensor_2d(p, GGML_TYPE_F32, dim, heads);
        auto * k = ggml_new_tensor_2d(p, GGML_TYPE_F32, dim, kv_heads);
        auto * v = ggml_new_tensor_2d(p, GGML_TYPE_F32, dim, kv_heads);
        auto * qn = ggml_new_tensor_1d(p, GGML_TYPE_F32, dim);
        auto * kn = ggml_new_tensor_1d(p, GGML_TYPE_F32, dim);
        inputs = {q, k, v, qn, kn};
        outputs = {build_window(ctx, cache, q, k, v, qn, kn)};
        ggml_build_forward_expand(graph, outputs.front());
    }
    for (auto * t : outputs) {
        ggml_set_output(t);
    }
    auto * buft = ggml_backend_cpu_buffer_type();
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors_from_buft(p, buft), ggml_backend_buffer_free);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> scratch(
        ggml_gallocr_new(buft), ggml_gallocr_free);
    if (!buffer || !scratch || !ggml_gallocr_alloc_graph(scratch.get(), graph)) {
        return 1;
    }
    // Check both the partial reset boundary and the saturated ring.
    for (auto * t : {cache.keys, cache.values}) ggml_set_f32(t,1.0f);
    reset_cache(cache,5);
    for (auto * t : {cache.keys, cache.values}) {
        const auto * a=static_cast<const float *>(t->data);
        for (int i=0;i<ggml_nelements(t);i++)
            if (a[i]!=(i<5*t->ne[0] ? 0.0f : 1.0f)) return 4;
    }
    reset_cache(cache,window+3);
    for (auto * t : {cache.keys, cache.values})
        for (int i=0;i<ggml_nelements(t);i++)
            if (static_cast<const float *>(t->data)[i]!=0.f) return 5;
    std::sort(f.weights.begin(), f.weights.end(), [](const tensor * a, const tensor * b) {
        return std::strcmp(ggml_get_name(a), ggml_get_name(b)) < 0;
    });
    for (auto * w : f.weights) {
        if (real) { read_input(w); } else { init_weight(w); }
    }
    auto plan = ggml_graph_plan(graph, threads, nullptr);
    std::vector<uint8_t> work(plan.work_size);
    plan.work_data = work.data();
    const int count = full ? (extended ? 131 : 6) : 260;
    for (int t = 0; t < count; ++t) {
        const int pos = t == count - 1 ? 0 : t;
        if (pos == 0) {
            reset_cache(cache,t ? t : -1);
            if (state) {
                ggml_set_zero(state);
            }
        }
        prepare_token(cache, pos);
        for (auto * input : inputs) {
            read_input(input);
        }
        if (ggml_graph_compute(graph, &plan) != GGML_STATUS_SUCCESS) {
            return 1;
        }
        for (auto * out : outputs) {
            write_output(out);
        }
    }
    return 0;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 3 || (std::strcmp(argv[1], "window") && std::strcmp(argv[1], "block") &&
                      std::strcmp(argv[1], "extended") && std::strcmp(argv[1], "real")) ||
        (std::strcmp(argv[2], "1") && std::strcmp(argv[2], "4"))) {
        std::fprintf(stderr, "Usage: shinkei-fixture window|block|extended|real 1|4 < inputs > outputs\n");
        return 1;
    }
    ggml_cpu_init();
    return run(std::strcmp(argv[1], "window") != 0, std::atoi(argv[2]),
               std::strcmp(argv[1], "extended") == 0, std::strcmp(argv[1], "real") == 0);
}
