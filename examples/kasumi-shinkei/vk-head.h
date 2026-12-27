#pragma once
#include <memory>
#include <cstddef>

namespace shinkei {
class vk_head {
    struct data;
    std::unique_ptr<data> state;
public:
    vk_head(const void * q6, size_t bytes);
    ~vk_head();
    const float * compute(const float * hidden,int & token);
};
}
