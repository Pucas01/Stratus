#include "file_cache.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <unordered_map>

namespace stratus {
namespace {

constexpr uint64_t kHashPrime = 0x100000001B3;
constexpr uint64_t kFirstSeed = 0xCBF29CE484222325;
constexpr uint64_t kSecondSeed = 0x84222325CBF29CE4;
constexpr const char* kPackName = "stratus_cache.bin";
constexpr uint32_t kRecordMagic = 0x31435453;
constexpr uint32_t kMaxNameLength = 128;

struct RecordHeader {
    uint32_t magic = 0;
    uint32_t nameLength = 0;
    uint32_t size = 0;
    uint32_t checksum = 0;
};

struct Entry {
    uint64_t offset = 0;
    uint32_t size = 0;
    uint32_t checksum = 0;
};

struct Pack {
    std::unordered_map<std::string, Entry> entries;
    uint64_t end = 0;
    bool loaded = false;
    bool writable = false;
};

std::mutex s_mutex;
std::map<std::filesystem::path, Pack> s_packs;

uint32_t checksum(std::span<const std::byte> data) {
    uint32_t hash = 0x811C9DC5;
    for (const std::byte byte : data)
        hash = (hash ^ static_cast<uint8_t>(byte)) * 0x01000193;
    return hash;
}

uint64_t hashBytes(uint64_t hash, std::string_view bytes) {
    for (const char byte : bytes)
        hash = (hash ^ static_cast<uint8_t>(byte)) * kHashPrime;
    return hash * kHashPrime;
}

void scan(const std::filesystem::path& path, Pack& pack) {
    pack.entries.clear();
    pack.end = 0;
    pack.loaded = true;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return;
    const auto length = static_cast<uint64_t>(file.tellg());
    RecordHeader header;
    while (pack.end + sizeof(header) <= length) {
        file.seekg(static_cast<std::streamoff>(pack.end));
        file.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!file || header.magic != kRecordMagic || header.nameLength == 0 ||
            header.nameLength > kMaxNameLength)
            return;
        const uint64_t offset = pack.end + sizeof(header) + header.nameLength;
        if (offset + header.size > length) return;
        std::string name(header.nameLength, '\0');
        file.read(name.data(), header.nameLength);
        if (!file) return;
        pack.entries[std::move(name)] = {offset, header.size, header.checksum};
        pack.end = offset + header.size;
    }
}

Pack& packFor(const std::filesystem::path& path) {
    Pack& pack = s_packs[path];
    if (!pack.loaded) scan(path, pack);
    return pack;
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

std::vector<std::byte> readCache(const std::filesystem::path& directory, std::string_view name) {
    const std::filesystem::path path = directory / kPackName;
    const std::lock_guard lock(s_mutex);
    const Pack& pack = packFor(path);
    const auto found = pack.entries.find(std::string(name));
    if (found == pack.entries.end()) return {};
    const Entry& entry = found->second;
    std::ifstream file(path, std::ios::binary);
    std::vector<std::byte> data(entry.size);
    file.seekg(static_cast<std::streamoff>(entry.offset));
    file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!file || checksum(data) != entry.checksum) return {};
    return data;
}

bool writeCache(const std::filesystem::path& directory, std::string_view name,
                std::span<const std::byte> data) {
    if (name.empty() || name.size() > kMaxNameLength || data.size() > UINT32_MAX) return false;
    const std::filesystem::path path = directory / kPackName;
    const RecordHeader header{kRecordMagic, static_cast<uint32_t>(name.size()),
                              static_cast<uint32_t>(data.size()), checksum(data)};
    std::vector<char> record(sizeof(header) + name.size() + data.size());
    std::memcpy(record.data(), &header, sizeof(header));
    std::memcpy(record.data() + sizeof(header), name.data(), name.size());
    if (!data.empty())
        std::memcpy(record.data() + sizeof(header) + name.size(), data.data(), data.size());

    const std::lock_guard lock(s_mutex);
    Pack& pack = packFor(path);
    std::error_code error;
    std::filesystem::create_directories(directory, error);
    if (!pack.writable) {
        scan(path, pack);
        const auto length = std::filesystem::file_size(path, error);
        if (!error && length > pack.end) {
            std::filesystem::resize_file(path, pack.end, error);
            if (error) return false;
        }
        pack.writable = true;
    }
    std::ofstream file(path, std::ios::binary | std::ios::app);
    file.write(record.data(), static_cast<std::streamsize>(record.size()));
    file.flush();
    const std::streamoff end = file.tellp();
    if (!file || end < static_cast<std::streamoff>(record.size())) {
        pack.writable = false;
        return false;
    }
    pack.end = static_cast<uint64_t>(end);
    pack.entries[std::string(name)] = {pack.end - data.size(), header.size, header.checksum};
    return true;
}

} // namespace stratus
