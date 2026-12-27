#pragma once

#include "stratus/stratus.h"

#include <algorithm>
#include <array>
#include <bit>
#include <vector>

namespace stratus {

inline constexpr size_t kTransientChunkBytes = 4 * 1024 * 1024;
inline constexpr size_t kTransientAlignment = 16;
inline constexpr size_t kBufferUsageCount = 4;

class TransientPool {
public:
    void reset() {
        for (std::vector<Chunk>& chunks : m_chunks)
            for (Chunk& chunk : chunks)
                chunk.used = 0;
    }

    template <typename CreateChunk>
    BufferSlice reserve(BufferUsage usage, size_t size, CreateChunk&& createChunk) {
        const size_t alignment = usage == BufferUsage::Storage   ? kStorageOffsetAlignment
                                 : usage == BufferUsage::Uniform ? kUniformOffsetAlignment
                                                                 : kTransientAlignment;
        static_assert(std::has_single_bit(kStorageOffsetAlignment) &&
                      std::has_single_bit(kUniformOffsetAlignment) &&
                      std::has_single_bit(kTransientAlignment));
        std::vector<Chunk>& chunks = m_chunks[static_cast<size_t>(usage)];
        for (Chunk& chunk : chunks) {
            const size_t offset = (chunk.used + alignment - 1) & ~(alignment - 1);
            if (offset + size > chunk.capacity) continue;
            chunk.used = offset + size;
            return {chunk.buffer, static_cast<uint32_t>(offset)};
        }

        const size_t capacity = std::max(size, kTransientChunkBytes);
        const BufferHandle buffer = createChunk(capacity);
        if (!buffer) return {};
        chunks.push_back({buffer, capacity, size});
        return {buffer, 0};
    }

private:
    struct Chunk {
        BufferHandle buffer;
        size_t capacity = 0;
        size_t used = 0;
    };

    std::array<std::vector<Chunk>, kBufferUsageCount> m_chunks;
};

} // namespace stratus
