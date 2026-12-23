#pragma once
#include <chrono>
namespace ddpg {
template <class Rep, class Period>
double seconds(std::chrono::duration<Rep,Period> value) {
    return std::chrono::duration<double>(value).count();
}
}
