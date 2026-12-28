#pragma once
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace shinkei {
// Kasumi LoRA IT 0.1. Only for the exact artifact verified by OutputLora.java.
// Both FP32 matrices are row-major. The safetensors header occupies 344 bytes.
struct output_lora {
    static constexpr int inputs=2560, outputs=151936, rank=8;
    static constexpr size_t header=344;
    static constexpr size_t bytes=header+size_t(rank)*(inputs+outputs)*sizeof(float);
    static_assert(sizeof(float)==4 && bytes==4944216);
    std::vector<float> a,b;
    explicit output_lora(const unsigned char * verified, size_t n) {
        const int little=1;
        if (!verified || n!=bytes || *reinterpret_cast<const unsigned char *>(&little)!=1)
            throw std::invalid_argument("Formato LoRA non valido");
        a.resize(inputs*rank);
        b.resize(outputs*rank);
        std::memcpy(a.data(),verified+header,a.size()*sizeof(float));
        std::memcpy(b.data(),verified+header+a.size()*sizeof(float),b.size()*sizeof(float));
        for (const auto * values:{&a,&b}) for (float v:*values)
            if (!std::isfinite(v)) throw std::invalid_argument("Pesi LoRA non validi");
    }

    // alpha / rank = 8 / 8. Only the ephemeral vocabulary scores are writable.
    void add(const float * x, float * scores, float strength) const {
        if (strength==0) return;
        if (!x || !scores || !(strength>0 && strength<=1))
            throw std::invalid_argument("Intensità LoRA non valida");
        std::array<float,rank> h{};
        for (int r=0;r<rank;r++)
            for (int j=0;j<inputs;j++) h[r]+=x[j]*a[r*inputs+j];
        for (int k=0;k<outputs;k++) {
            float sum=0;
            for (int i=0;i<rank;i++) sum+=b[k*rank+i]*h[i];
            scores[k]+=strength*sum;
        }
    }
};
} // namespace shinkei
