#include "d3d12/cache.h"
#include "stratus/log.h"

#include <d3dcompiler.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>

using Microsoft::WRL::ComPtr;

namespace stratus::d3d12 {
namespace {

constexpr uint32_t kCacheFormat = 1;
constexpr UINT kCompileFlags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
constexpr uint32_t kDxbcMagic = 0x43425844;
constexpr size_t kDxbcSizeOffset = 24;
constexpr size_t kDxbcHeaderBytes = 32;
constexpr uint64_t kHashPrime = 0x100000001B3;
constexpr uint64_t kFirstSeed = 0xCBF29CE484222325;
constexpr uint64_t kSecondSeed = 0x84222325CBF29CE4;

uint64_t hashBytes(uint64_t hash, std::string_view bytes) {
    for (const char byte : bytes)
        hash = (hash ^ static_cast<uint8_t>(byte)) * kHashPrime;
    return hash * kHashPrime;
}

std::string cacheName(const std::string& source, const char* profile) {
    const std::string settings = std::to_string(kCacheFormat) + " " +
                                 std::to_string(D3D_COMPILER_VERSION) + " " +
                                 std::to_string(kCompileFlags) + " " + profile;
    uint64_t hashes[2] = {kFirstSeed, kSecondSeed};
    for (uint64_t& hash : hashes)
        hash = hashBytes(hashBytes(hash, settings), source);
    char name[40] = {};
    std::snprintf(name, sizeof(name), "%016llx%016llx.dxbc",
                  static_cast<unsigned long long>(hashes[0]),
                  static_cast<unsigned long long>(hashes[1]));
    return name;
}

ComPtr<ID3DBlob> read(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return nullptr;
    const std::streamoff size = file.tellg();
    if (size < static_cast<std::streamoff>(kDxbcHeaderBytes)) return nullptr;
    ComPtr<ID3DBlob> code;
    if (FAILED(D3DCreateBlob(static_cast<SIZE_T>(size), &code))) return nullptr;
    file.seekg(0);
    file.read(static_cast<char*>(code->GetBufferPointer()), size);
    const auto* bytes = static_cast<const std::byte*>(code->GetBufferPointer());
    uint32_t magic = 0;
    uint32_t length = 0;
    std::memcpy(&magic, bytes, sizeof(magic));
    std::memcpy(&length, bytes + kDxbcSizeOffset, sizeof(length));
    if (!file || magic != kDxbcMagic || length != static_cast<uint64_t>(size)) return nullptr;
    return code;
}

void write(const std::filesystem::path& path, ID3DBlob* code) {
    static std::atomic<uint32_t> s_counter{0};
    std::filesystem::path partial = path;
    partial += "." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) +
               "." + std::to_string(s_counter++) + ".partial";
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream file(partial, std::ios::binary);
    file.write(static_cast<const char*>(code->GetBufferPointer()),
               static_cast<std::streamsize>(code->GetBufferSize()));
    file.close();
    if (file) std::filesystem::rename(partial, path, error);
    if (!file || error) {
        logging::warn("d3d12", "could not write the shader cache");
        std::filesystem::remove(partial, error);
    }
}

} // namespace

ComPtr<ID3DBlob> compile(const std::string& source, ShaderStage stage,
                         const std::filesystem::path& cacheDirectory) {
    const char* profile = stage == ShaderStage::Vertex    ? "vs_5_1"
                          : stage == ShaderStage::Compute ? "cs_5_1"
                                                          : "ps_5_1";
    std::filesystem::path path;
    if (!cacheDirectory.empty()) {
        path = cacheDirectory / cacheName(source, profile);
        if (ComPtr<ID3DBlob> cached = read(path)) return cached;
    }
    ComPtr<ID3DBlob> code;
    ComPtr<ID3DBlob> errors;
    if (FAILED(D3DCompile(source.data(), source.size(), nullptr, nullptr, nullptr, "main", profile,
                          kCompileFlags, 0, &code, &errors))) {
        logging::error("d3d12", "shader compile: %s",
                       errors ? static_cast<const char*>(errors->GetBufferPointer()) : "failed");
        return nullptr;
    }
    if (!path.empty()) write(path, code.Get());
    return code;
}

} // namespace stratus::d3d12
