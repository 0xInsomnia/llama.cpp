#include "sse.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// Single-threaded streaming test. Rotate across all hybrid layers so the
// benchmark does not repeatedly read one layer from a warm CPU cache.
int main() {
    constexpr int H = 32, D = 128, layers = 26, steps = 20;
    constexpr int stride = 5 * H * D * D;
    std::vector<float> state(layers * stride);
    float q[2 * H * D], k[2 * H * D], v[H * D], g[2 * H], beta[2 * H], out[H * D];
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1, 1);
    for (auto & x : q) { x = dist(rng); }
    for (auto & x : k) { x = dist(rng); }
    for (auto & x : v) { x = dist(rng); }
    for (auto & x : g) { x = -std::abs(dist(rng)); }
    for (auto & x : beta) { x = std::abs(dist(rng)); }
    double check = 0;
    std::vector<double> times;
    for (int step = -2; step < steps; ++step) {
        float logits[4];
        for (auto & x : logits) { x = dist(rng); }
        const auto start = std::chrono::steady_clock::now();
        for (int layer = 0; layer < layers; ++layer) {
            shinkei_step(state.data() + layer * stride, q, k, v, g, beta, logits, out);
            check += out[layer];
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        if (step >= 0) {
            times.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
        }
    }
    std::sort(times.begin(), times.end());
    std::printf("SSE recurrence only, 26 layers, %.1f MiB state, median %.3f ms, check %.8f\n",
                state.size() * sizeof(float) / 1048576.0,
                (times[steps/2 - 1] + times[steps/2]) * 0.5, check);
    return std::isfinite(check) && check != 0 ? 0 : 1;
}
