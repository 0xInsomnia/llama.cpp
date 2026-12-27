#include "sse.h"
#include <algorithm>
#include <cmath>

namespace {
constexpr int H = 32, D = 128, P = 4;
constexpr int bank_size = H * D * D;

// Apply the router weight before L2 normalization, including the epsilon.
void normalize(const float * src, float weight, float * dst) {
    float sum = 0;
    for (int i = 0; i < D; ++i) {
        dst[i] = src[i] * weight;
        sum += dst[i] * dst[i];
    }
    const float inv = 1.0f / std::sqrt(sum + 1e-6f);
    for (int i = 0; i < D; ++i) {
        dst[i] *= inv;
    }
}

void update(float * s, const float * query, const float * key, const float * value,
            float log_decay, float beta, float weight, float * out) {
    float q[D], k[D], prediction[D] = {};
    normalize(query, weight, q);
    normalize(key, weight, k);
    const float decay = std::exp(log_decay);
    const float scale = 1.0f / std::sqrt(float(D));
    for (int i = 0; i < D; ++i) {
        float * row = s + i * D;
        for (int j = 0; j < D; ++j) {
            row[j] *= decay;
            prediction[j] += k[i] * row[j];
        }
    }
    float delta[D];
    for (int j = 0; j < D; ++j) {
        delta[j] = beta * (value[j] - prediction[j]);
    }
    for (int i = 0; i < D; ++i) {
        float * row = s + i * D;
        const float qi = q[i] * scale;
        for (int j = 0; j < D; ++j) {
            row[j] += k[i] * delta[j];
            out[j] += qi * row[j];
        }
    }
}
} // namespace

extern "C" void shinkei_step(float * state, const float * q, const float * k,
                             const float * v, const float * g, const float * beta,
                             const float * logits, float * out) {
    float prob[P], sum = 0;
    const float peak = *std::max_element(logits, logits + P);
    for (int i = 0; i < P; ++i) {
        prob[i] = std::exp(logits[i] - peak);
        sum += prob[i];
    }
    int order[P] = {0, 1, 2, 3};
    std::sort(order, order + P, [&](int a, int b) {
        return prob[a] == prob[b] ? a < b : prob[a] > prob[b];
    });
    std::fill(out, out + H * D, 0.0f);
    // Inactive banks neither decay nor receive writes. All heads share the route.
    for (int slot = 0; slot < 3; ++slot) {
        const int bank = slot == 0 ? 0 : order[slot - 1] + 1;
        const float weight = slot == 0 ? 1.0f : prob[bank - 1] / sum;
        for (int h = 0; h < H; ++h) {
            const int src = (slot == 0 ? 0 : H) + h;
            update(state + bank * bank_size + h * D * D, q + src * D, k + src * D,
                   v + h * D, g[src], beta[src], weight, out + h * D);
        }
    }
}
