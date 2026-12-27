#include "placement.h"
int main() {
    using shinkei::fastest;
    using ids=std::vector<int>;
    std::vector<std::pair<int,int>> groups={{0,300},{3,300},{4,800},{5,800},{7,990},{8,800}};
    if (fastest(groups,1)!=ids{7} || fastest(groups,3)!=ids{4,5,7,8}) return 1;
    if (!fastest(groups,5).empty() || !fastest(groups,7).empty()) return 2;
    if (!fastest({{1,100},{2,100}},1).empty()) return 3;
    if (!fastest({{1,0},{2,100}},1).empty()) return 4;
    return 0;
}
