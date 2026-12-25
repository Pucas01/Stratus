#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace stratus {

template <typename T> class HandleTable {
public:
    HandleTable() = default;
    HandleTable(const HandleTable&) = delete;
    HandleTable& operator=(const HandleTable&) = delete;
    HandleTable(HandleTable&&) noexcept = default;
    HandleTable& operator=(HandleTable&&) noexcept = default;

    uint32_t insert(T value) {
        uint32_t index = 0;
        if (!m_free.empty()) {
            index = m_free.front();
            m_free.pop_front();
        } else {
            if (m_allocated >= kIndexMask) return 0;
            index = m_allocated++;
            if ((index >> kPageShift) >= m_pages.size()) m_pages.push_back(std::make_unique<Page>());
        }
        Page& page = *m_pages[index >> kPageShift];
        const uint32_t bit = index & kPageMask;
        std::construct_at(page.ptr(bit), std::move(value));
        page.live |= uint64_t{1} << bit;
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
        page->live &= ~(uint64_t{1} << bit);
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

    struct Page {
        uint64_t live = 0;
        std::array<uint16_t, kPageSize> generations{};
        alignas(T) std::byte storage[kPageSize * sizeof(T)];

        Page() { generations.fill(1); }
        ~Page() {
            for (uint64_t mask = live; mask; mask &= mask - 1) {
                std::destroy_at(ptr(static_cast<uint32_t>(std::countr_zero(mask))));
            }
        }

        T* ptr(uint32_t bit) { return std::launder(reinterpret_cast<T*>(storage) + bit); }
        const T* ptr(uint32_t bit) const {
            return std::launder(reinterpret_cast<const T*>(storage) + bit);
        }
    };

    template <typename Self, typename Fn> static void walk(Self& self, Fn&& fn) {
        for (const std::unique_ptr<Page>& page : self.m_pages) {
            for (uint64_t mask = page->live; mask; mask &= mask - 1) {
                fn(*page->ptr(static_cast<uint32_t>(std::countr_zero(mask))));
            }
        }
    }

    const Page* pageFor(uint32_t id) const {
        if (id == 0) return nullptr;
        const uint32_t index = id & kIndexMask;
        const uint32_t pageIndex = index >> kPageShift;
        if (pageIndex >= m_pages.size()) return nullptr;
        const Page& page = *m_pages[pageIndex];
        const uint32_t bit = index & kPageMask;
        return (((page.live >> bit) & 1u) != 0 && page.generations[bit] == (id >> kIndexBits))
                   ? &page
                   : nullptr;
    }

    std::vector<std::unique_ptr<Page>> m_pages;
    std::deque<uint32_t> m_free;
    uint32_t m_allocated = 0;
};

} // namespace stratus
