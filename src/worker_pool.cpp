#include "worker_pool.h"

#include <algorithm>

namespace stratus {
namespace {

constexpr uint32_t kMaxThreads = 8;

} // namespace

WorkerPool::~WorkerPool() {
    {
        const std::lock_guard lock(m_mutex);
        m_stop = true;
    }
    m_wake.notify_all();
    for (std::thread& thread : m_threads)
        thread.join();
}

void WorkerPool::start(uint32_t jobs) {
    const uint32_t cores = std::max(std::thread::hardware_concurrency(), 1u);
    const uint32_t wanted = std::min({jobs, cores, kMaxThreads}) - 1;
    while (m_threads.size() < wanted)
        m_threads.emplace_back(&WorkerPool::work, this, m_generation);
}

void WorkerPool::take() {
    for (uint32_t job = m_next++; job < m_jobs; job = m_next++)
        (*m_job)(job);
}

void WorkerPool::work(uint64_t seen) {
    std::unique_lock lock(m_mutex);
    while (true) {
        m_wake.wait(lock, [&] { return m_stop || m_generation != seen; });
        if (m_stop) return;
        seen = m_generation;
        lock.unlock();
        take();
        lock.lock();
        if (--m_busy == 0) m_done.notify_one();
    }
}

void WorkerPool::run(uint32_t jobs, const std::function<void(uint32_t)>& job) {
    if (jobs == 0) return;
    start(jobs);
    {
        const std::lock_guard lock(m_mutex);
        m_job = &job;
        m_jobs = jobs;
        m_next = 0;
        m_busy = static_cast<uint32_t>(m_threads.size());
        ++m_generation;
    }
    m_wake.notify_all();
    take();
    std::unique_lock lock(m_mutex);
    m_done.wait(lock, [&] { return m_busy == 0; });
}

} // namespace stratus
