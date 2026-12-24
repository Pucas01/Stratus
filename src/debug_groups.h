#pragma once

#include "stratus/log.h"

#include <cstdint>

namespace stratus {

struct DebugGroups {
    uint32_t outside = 0;
    uint32_t inPass = 0;

    void open(bool pass) { ++(pass ? inPass : outside); }

    bool close(bool pass, const char* tag) {
        uint32_t& depth = pass ? inPass : outside;
        if (depth == 0) {
            logging::error(tag, "there is no group to close here");
            return false;
        }
        --depth;
        return true;
    }
};

} // namespace stratus
