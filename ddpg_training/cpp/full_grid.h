#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

namespace ddpg {
// Preserve the complete resolution grid. Probe its coarse-to-fine midpoints
// first so blocked motions can fail early; every remaining point is checked
// before a motion is accepted. Old sparse-grid prefixes are never reused.
template<class Check>
bool fullGridValid(std::size_t segments, Check &&check) {
    if (segments <= 1u) return true;
    std::array<std::pair<std::size_t,std::size_t>,127> queue;
    std::array<std::size_t,63> checked;
    std::size_t head=0u,tail=1u,count=0u;
    queue[0]={1u,segments-1u};
    while (head<tail && count<checked.size()) {
        const auto interval=queue[head++];
        const auto mid=interval.first+(interval.second-interval.first)/2u;
        if (!check(mid)) return false;
        checked[count++]=mid;
        if (interval.first<mid) queue[tail++]={interval.first,mid-1u};
        if (mid<interval.second) queue[tail++]={mid+1u,interval.second};
    }
    if (head==tail) return true;
    std::sort(checked.begin(),checked.begin()+count);
    std::size_t visited=0u;
    for (std::size_t i=1u;i<segments;++i) {
        if (visited<count && checked[visited]==i) {++visited;continue;}
        if (!check(i)) return false;
    }
    return true;
}
}
