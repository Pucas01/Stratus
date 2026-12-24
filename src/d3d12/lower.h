#pragma once

#include <cstdint>
#include <vector>

namespace stratus::d3d12 {

void lowerDynamicVectorStores(std::vector<uint32_t>& words);

} // namespace stratus::d3d12
