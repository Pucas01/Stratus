#include "d3d12/cache.h"
#include "file_cache.h"
#include "stratus/log.h"

#include <d3dcompiler.h>

#include <cstring>
#include <fstream>

using Microsoft::WRL::ComPtr;

namespace stratus::d3d12 {
namespace {

constexpr uint32_t kCacheFormat = 1;
constexpr UINT kCompileFlags = D3DCOMPILE_OPTIMIZATION_LEVEL3;
constexpr uint32_t kDxbcMagic = 0x43425844;
constexpr size_t kDxbcSizeOffset = 24;
constexpr size_t kDxbcHeaderBytes = 32;

std::string cacheName(const std::string& source, const char* profile) {
    const std::string settings = std::to_string(kCacheFormat) + " " +
                                 std::to_string(D3D_COMPILER_VERSION) + " " +
                                 std::to_string(kCompileFlags) + " " + profile;
    return cacheFileName({settings, source}, "dxbc");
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
    if (!writeCacheFile(path, {static_cast<const std::byte*>(code->GetBufferPointer()),
                               code->GetBufferSize()}))
        logging::warn("d3d12", "could not write the shader cache");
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
