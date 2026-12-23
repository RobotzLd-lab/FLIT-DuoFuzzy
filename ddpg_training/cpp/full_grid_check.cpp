#include "full_grid.h"
#include <cassert>
#include <iostream>
#include <vector>

int main() {
    std::size_t cases=0;
    for (std::size_t n=0;n<=300;++n) {
        std::vector<std::size_t> counts(n+1,0);
        assert(ddpg::fullGridValid(n,[&](std::size_t i){assert(i>0 && i<n);++counts[i];return true;}));
        for (std::size_t i=1;i<n;++i) assert(counts[i]==1u);
        ++cases;
        for (std::size_t bad=1;bad<n;++bad) {
            assert(!ddpg::fullGridValid(n,[&](std::size_t i){return i!=bad;}));++cases;
        }
    }
    for (std::size_t n: {1024u,65535u,65536u,131073u}) {
        std::size_t calls=0;
        assert(ddpg::fullGridValid(n,[&](std::size_t){++calls;return true;}));
        assert(calls==n-1);
        std::size_t blockedCalls=0;
        assert(!ddpg::fullGridValid(n,[&](std::size_t i){++blockedCalls;return !(i>=n*4/10 && i<=n*6/10);}));
        assert(blockedCalls==1);
        cases+=2;
    }
    std::cout<<"full-grid cases="<<cases<<"; exact valid-grid coverage and early blocked-edge rejection verified\n";
}
