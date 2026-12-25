#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <new>
#include <utility>

namespace stratus {

template <typename T> class HandleTable {
public:
    HandleTable() = default;
    HandleTable(const HandleTable&) = delete;
    HandleTable& operator=(const HandleTable&) = delete;
    ~HandleTable() {
        for (uint32_t i = 0; i < m_pageCount; ++i)
            delete m_pages[i].load(std::memory_order_relaxed);
    }

    uint32_t insert(T value) {
        uint32_t index = 0;
        if (!m_free.empty()) {
            index = m_free.front();
            m_free.pop_front();
        } else {
            if (m_allocated >= kIndexMask) return 0;
            index = m_allocated++;
            if ((index >> kPageShift) >= m_pageCount)
                m_pages[m_pageCount++].store(new Page, std::memory_order_release);
        }
        Page& page = *m_pages[index >> kPageShift].load(std::memory_order_relaxed);
        const uint32_t bit = index & kPageMask;
        std::construct_at(page.ptr(bit), std::move(value));
        page.live.fetch_or(uint64_t{1} << bit, std::memory_order_release);
        return (static_cast<uint32_t>(page.generations[bit]) << kIndexBits) | index;
    }

    T* find(uint32_t id) { return const_cast<T*>(std::as_const(*this).find(id)); }

    const T* find(uint32_t id) const {
        const Page* page = pageFor(id);
        return page ? page->ptr(id & kPageMask) : nullptr;
    }

    bool erase(uint32_t id) {
        Page* page = const_cast<Page*>(pageFor(id));
        if (!page) return false;
        const uint32_t index = id & kIndexMask;
        const uint32_t bit = index & kPageMask;
        std::destroy_at(page->ptr(bit));
        page->live.fetch_and(~(uint64_t{1} << bit), std::memory_order_release);
        uint16_t next = static_cast<uint16_t>((page->generations[bit] + 1) & kGenerationMask);
        if (next == 0) next = 1;
        page->generations[bit] = next;
        m_free.push_back(index);
        return true;
    }

    template <typename Fn> void forEach(Fn&& fn) { walk(*this, std::forward<Fn>(fn)); }
    template <typename Fn> void forEach(Fn&& fn) const { walk(*this, std::forward<Fn>(fn)); }

private:
    static constexpr uint32_t kPageShift = 6;
    static constexpr uint32_t kPageSize = 1u << kPageShift;
    static constexpr uint32_t kPageMask = kPageSize - 1;
    static constexpr uint32_t kIndexBits = 20;
    static constexpr uint32_t kIndexMask = (1u << kIndexBits) - 1;
    static constexpr uint32_t kGenerationMask = (1u << (32 - kIndexBits)) - 1;
    static constexpr uint32_t kPageCount = 1u << (kIndexBits - kPageShift);

    struct Page {
        std::atomic<uint64_t> live = 0;
        std::array<uint16_t, kPageSize> generations{};
        alignas(T) std::byte storage[kPageSize * sizeof(T)];

        Page() { generations.fill(1); }
        ~Page() {
            for (uint64_t mask = live.load(std::memory_order_relaxed); mask; mask &= mask - 1) {
                std::destroy_at(ptr(static_cast<uint32_t>(std::countr_zero(mask))));
            }
        }

        T* ptr(uint32_t bit) { return std::launder(reinterpret_cast<T*>(storage) + bit); }
        const T* ptr(uint32_t bit) const {
            return std::launder(reinterpret_cast<const T*>(storage) + bit);
        }
    };

    template <typename Self, typename Fn> static void walk(Self& self, Fn&& fn) {
        for (uint32_t i = 0; i < self.m_pageCount; ++i) {
            Page* page = self.m_pages[i].load(std::memory_order_relaxed);
            for (uint64_t mask = page->live.load(std::memory_order_relaxed); mask;
                 mask &= mask - 1) {
                fn(*page->ptr(static_cast<uint32_t>(std::countr_zero(mask))));
            }
        }
    }

    const Page* pageFor(uint32_t id) const {
        if (id == 0) return nullptr;
        const uint32_t index = id & kIndexMask;
        const uint32_t pageIndex = index >> kPageShift;
        const Page* page = m_pages[pageIndex].load(std::memory_order_acquire);
        if (!page) return nullptr;
        const uint32_t bit = index & kPageMask;
        const uint64_t live = page->live.load(std::memory_order_acquire);
        return (((live >> bit) & 1u) != 0 && page->generations[bit] == (id >> kIndexBits))
                   ? page
                   : nullptr;
    }

    std::unique_ptr<std::atomic<Page*>[]> m_pages =
        std::make_unique<std::atomic<Page*>[]>(kPageCount);
    std::deque<uint32_t> m_free;
    uint32_t m_allocated = 0;
    uint32_t m_pageCount = 0;
};

} // namespace stratus
