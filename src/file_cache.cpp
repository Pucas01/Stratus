#include "file_cache.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <thread>

namespace stratus {
namespace {

constexpr uint64_t kHashPrime = 0x100000001B3;
constexpr uint64_t kFirstSeed = 0xCBF29CE484222325;
constexpr uint64_t kSecondSeed = 0x84222325CBF29CE4;

uint64_t hashBytes(uint64_t hash, std::string_view bytes) {
    for (const char byte : bytes)
        hash = (hash ^ static_cast<uint8_t>(byte)) * kHashPrime;
    return hash * kHashPrime;
}

} // namespace

std::string cacheFileName(std::initializer_list<std::string_view> parts, const char* extension) {
    uint64_t hashes[2] = {kFirstSeed, kSecondSeed};
    for (uint64_t& hash : hashes)
        for (const std::string_view part : parts)
            hash = hashBytes(hash, part);
    char name[48] = {};
    std::snprintf(name, sizeof(name), "%016llx%016llx.%s",
                  static_cast<unsigned long long>(hashes[0]),
                  static_cast<unsigned long long>(hashes[1]), extension);
    return name;
}

bool writeCacheFile(const std::filesystem::path& path, std::span<const std::byte> data) {
    static std::atomic<uint32_t> s_counter{0};
    std::filesystem::path partial = path;
    partial += "." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) +
               "." + std::to_string(s_counter++) + ".partial";
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream file(partial, std::ios::binary);
    file.write(reinterpret_cast<const char*>(data.data()),
               static_cast<std::streamsize>(data.size()));
    file.close();
    if (file) std::filesystem::rename(partial, path, error);
    if (file && !error) return true;
    std::filesystem::remove(partial, error);
    return false;
}

} // namespace stratus
