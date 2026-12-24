#pragma once

#include "stratus/stratus.h"

namespace stratus {

inline int componentCount(VertexFormat format) {
    switch (format) {
        case VertexFormat::Float: return 1;
        case VertexFormat::Float2: return 2;
        case VertexFormat::Float3: return 3;
        case VertexFormat::Float4: return 4;
        case VertexFormat::UByte4Norm: return 4;
        case VertexFormat::UInt: return 1;
        case VertexFormat::Byte4Norm: return 4;
    }
    return 0;
}

inline bool validVertexLayout(const PipelineDesc& desc) {
    if (desc.vertexBuffers.size() > kMaxVertexBuffers) return false;
    for (const VertexBufferLayout& layout : desc.vertexBuffers)
        if (layout.stride == 0) return false;
    for (const VertexAttribute& attribute : desc.attributes)
        if (attribute.location >= kMaxVertexAttributes ||
            attribute.buffer >= desc.vertexBuffers.size())
            return false;
    return true;
}

inline uint32_t vertexSlots(const PipelineDesc& desc) {
    uint32_t slots = 0;
    for (const VertexAttribute& attribute : desc.attributes)
        slots |= 1u << attribute.buffer;
    return slots;
}

} // namespace stratus
