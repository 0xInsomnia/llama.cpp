#pragma once
#include "ggml-cpu.h"
#include <cstddef>
#include <memory>

namespace shinkei {
// Only the input is quantized by GGML. All output rows read the mapped
// Q6_K codes, signed subscales and FP16 scales in their original layout.
class q6_events {
    struct storage;
    std::unique_ptr<storage> p;
public:
    static constexpr int columns=9728, group=16, groups=columns/group;
    q6_events();
    ~q6_events();
    size_t bytes() const;
    int prepare(const float * input,bool skip);
    float project(const void * row) const;
    float reference(const void * row) const;
};
}
