#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace stratus {

class WorkerPool {
public:
    WorkerPool() = default;
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;
    ~WorkerPool();

    void run(uint32_t jobs, const std::function<void(uint32_t)>& job);

private:
    void start(uint32_t jobs);
    void work(uint64_t seen);
    void take();

    std::vector<std::thread> m_threads;
    std::mutex m_mutex;
    std::condition_variable m_wake;
    std::condition_variable m_done;
    const std::function<void(uint32_t)>* m_job = nullptr;
    std::atomic<uint32_t> m_next = 0;
    uint32_t m_jobs = 0;
    uint32_t m_busy = 0;
    uint64_t m_generation = 0;
    bool m_stop = false;
};

} // namespace stratus
