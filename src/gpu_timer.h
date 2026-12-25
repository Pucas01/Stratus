#pragma once

#include "stratus/stratus.h"

#include <optional>
#include <span>
#include <string>
#include <vector>

namespace stratus {

inline constexpr uint32_t kMaxTimedSpans = 128;
inline constexpr uint32_t kTimerQueries = kMaxTimedSpans * 2;

class TimerSpans {
public:
    void reset() {
        m_spans.clear();
        m_open.clear();
    }

    std::optional<uint32_t> open(const char* name) {
        if (m_spans.size() == kMaxTimedSpans) {
            m_open.push_back(kMaxTimedSpans);
            return std::nullopt;
        }
        const auto index = static_cast<uint32_t>(m_spans.size());
        m_spans.push_back({name, static_cast<uint32_t>(m_open.size())});
        m_open.push_back(index);
        return index * 2;
    }

    void skip() { m_open.push_back(kMaxTimedSpans); }

    std::optional<uint32_t> close() {
        if (m_open.empty()) return std::nullopt;
        const uint32_t index = m_open.back();
        m_open.pop_back();
        if (index == kMaxTimedSpans) return std::nullopt;
        return index * 2 + 1;
    }

    uint32_t queries() const { return static_cast<uint32_t>(m_spans.size()) * 2; }

    std::vector<GpuTiming> read(std::span<const uint64_t> ticks, double millisecondsPerTick) const {
        std::vector<GpuTiming> result;
        for (size_t i = 0; i < m_spans.size() && i * 2 + 1 < ticks.size(); ++i) {
            const uint64_t start = ticks[i * 2];
            const uint64_t end = ticks[i * 2 + 1];
            const double time =
                end > start ? static_cast<double>(end - start) * millisecondsPerTick : 0.0;
            result.push_back({m_spans[i].name, m_spans[i].depth, time});
        }
        return result;
    }

private:
    struct Span {
        std::string name;
        uint32_t depth = 0;
    };

    std::vector<Span> m_spans;
    std::vector<uint32_t> m_open;
};

} // namespace stratus
