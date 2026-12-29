#include "stratus/log.h"
#include "stratus/shader_compiler.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>

#if defined(STRATUS_HAS_SLANG)
#include <slang-com-ptr.h>
#include <slang.h>
#endif

namespace stratus {
namespace {

constexpr uint32_t kCacheFormat = 2;
constexpr uint32_t kSpirvMagic = 0x07230203;
constexpr uint64_t kHashPrime = 0x100000001B3;
constexpr uint64_t kFirstSeed = 0xCBF29CE484222325;
constexpr uint64_t kSecondSeed = 0x84222325CBF29CE4;

uint64_t hashBytes(uint64_t hash, std::string_view bytes) {
    for (const char byte : bytes)
        hash = (hash ^ static_cast<uint8_t>(byte)) * kHashPrime;
    return hash * kHashPrime;
}

CustomShaders s_custom;

std::string cacheName(const ShaderSource& source, const CustomShaders& custom) {
    std::string settings = std::to_string(kCacheFormat) + " " STRATUS_SLANG_VERSION " " +
                           std::to_string(static_cast<int>(source.stage));
    if (custom.build)
        settings += " " + std::to_string(static_cast<int>(custom.input)) + " " +
                    std::to_string(custom.version);
    uint64_t hashes[2] = {kFirstSeed, kSecondSeed};
    for (uint64_t& hash : hashes) {
        hash = hashBytes(hash, settings);
        hash = hashBytes(hash, source.entryPoint);
        hash = hashBytes(hash, source.code);
    }
    char name[40] = {};
    std::snprintf(name, sizeof(name), "%016llx%016llx.",
                  static_cast<unsigned long long>(hashes[0]),
                  static_cast<unsigned long long>(hashes[1]));
    return name + std::string(custom.build ? custom.extension : "spv");
}

std::filesystem::path utf8Path(const char* text) {
    return std::filesystem::path(reinterpret_cast<const char8_t*>(text));
}

std::vector<std::byte> readCached(const std::filesystem::path& path, bool spirv) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return {};
    const std::streamoff size = file.tellg();
    if (size < static_cast<std::streamoff>(sizeof(kSpirvMagic))) return {};
    std::vector<std::byte> code(static_cast<size_t>(size));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(code.data()), size);
    if (!file) return {};
    uint32_t magic = 0;
    std::memcpy(&magic, code.data(), sizeof(magic));
    if (spirv && (size % sizeof(uint32_t) != 0 || magic != kSpirvMagic)) return {};
    return code;
}

#if defined(STRATUS_HAS_SLANG)
void writeSpirv(const std::filesystem::path& path, const std::vector<std::byte>& code) {
    static std::atomic<uint32_t> s_counter{0};
    std::filesystem::path partial = path;
    partial += "." + std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) +
               "." + std::to_string(s_counter++) + ".partial";
    std::error_code error;
    std::filesystem::create_directories(path.parent_path(), error);
    std::ofstream file(partial, std::ios::binary);
    file.write(reinterpret_cast<const char*>(code.data()),
               static_cast<std::streamsize>(code.size()));
    file.close();
    if (file) std::filesystem::rename(partial, path, error);
    if (!file || error) {
        logging::warn("shader", "could not write the shader cache");
        std::filesystem::remove(partial, error);
    }
}
#endif

class CachingCompiler final : public ShaderCompiler {
public:
    explicit CachingCompiler(const ShaderCompilerDesc& desc) {
        if (desc.cacheDirectory) m_cache = utf8Path(desc.cacheDirectory);
        if (desc.shippedDirectory) m_shipped = utf8Path(desc.shippedDirectory);
    }

    std::vector<std::byte> compile(const ShaderSource& source) override;

    bool canCompile() const override {
#if defined(STRATUS_HAS_SLANG)
        return true;
#else
        return false;
#endif
    }

private:
    const CustomShaders m_custom = s_custom;
    std::filesystem::path m_cache;
    std::filesystem::path m_shipped;

#if defined(STRATUS_HAS_SLANG)
    std::vector<std::byte> build(const ShaderSource& source);
    Slang::ComPtr<slang::IGlobalSession> acquire();
    void release(Slang::ComPtr<slang::IGlobalSession> session);

    std::mutex m_mutex;
    std::vector<Slang::ComPtr<slang::IGlobalSession>> m_idle;
#endif
};

std::vector<std::byte> CachingCompiler::compile(const ShaderSource& source) {
    if (source.code.empty() || !source.entryPoint) {
        logging::error("shader", "there is no source to compile");
        return {};
    }
    const std::string name = cacheName(source, m_custom);
    for (const std::filesystem::path* directory : {&m_shipped, &m_cache}) {
        if (directory->empty()) continue;
        std::vector<std::byte> cached = readCached(*directory / name, !m_custom.build);
        if (!cached.empty()) return cached;
    }

#if defined(STRATUS_HAS_SLANG)
    std::vector<std::byte> code = build(source);
    if (!code.empty() && m_custom.build) code = m_custom.build(code, source.stage);
    if (!code.empty() && !m_cache.empty()) writeSpirv(m_cache / name, code);
    return code;
#else
    logging::error("shader", "shader is not cached and Stratus was built without Slang");
    return {};
#endif
}

#if defined(STRATUS_HAS_SLANG)

Slang::ComPtr<slang::IGlobalSession> CachingCompiler::acquire() {
    const std::lock_guard lock(m_mutex);
    Slang::ComPtr<slang::IGlobalSession> session;
    if (!m_idle.empty()) {
        session = std::move(m_idle.back());
        m_idle.pop_back();
        return session;
    }
    SlangGlobalSessionDesc desc{};
    if (SLANG_FAILED(slang::createGlobalSession(&desc, session.writeRef())))
        logging::error("shader", "Slang did not start");
    return session;
}

void CachingCompiler::release(Slang::ComPtr<slang::IGlobalSession> session) {
    const std::lock_guard lock(m_mutex);
    m_idle.push_back(std::move(session));
}

std::vector<std::byte> CachingCompiler::build(const ShaderSource& source) {
    const Slang::ComPtr<slang::IGlobalSession> global = acquire();
    if (!global) return {};

    std::vector<std::byte> result;
    Slang::ComPtr<slang::IBlob> log;
    {
        slang::TargetDesc target{};
        const bool glsl = m_custom.build && m_custom.input == ShaderFormat::Glsl;
        target.format = glsl ? SLANG_GLSL : SLANG_SPIRV;
        target.profile = global->findProfile(glsl ? "glsl_460" : "spirv_1_5");

        const slang::PreprocessorMacroDesc macros[] = {
            {"SV_VertexID", "SV_VulkanVertexID"},
            {"SV_InstanceID", "SV_VulkanInstanceID"},
            {"PSIZE", "SV_PointSize"},
        };
        slang::SessionDesc desc{};
        desc.targets = &target;
        desc.targetCount = 1;
        desc.preprocessorMacros = macros;
        desc.preprocessorMacroCount = std::size(macros);
        desc.defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_COLUMN_MAJOR;

        Slang::ComPtr<slang::ISession> session;
        slang::IModule* module = nullptr;
        const std::string text(source.code);
        if (SLANG_SUCCEEDED(global->createSession(desc, session.writeRef())))
            module = session->loadModuleFromSourceString("shader", "shader.slang", text.c_str(),
                                                         log.writeRef());

        Slang::ComPtr<slang::IEntryPoint> entry;
        if (module)
            module->findAndCheckEntryPoint(source.entryPoint,
                                           source.stage == ShaderStage::Vertex ? SLANG_STAGE_VERTEX
                                           : source.stage == ShaderStage::Compute
                                               ? SLANG_STAGE_COMPUTE
                                               : SLANG_STAGE_FRAGMENT,
                                           entry.writeRef(), log.writeRef());

        Slang::ComPtr<slang::IComponentType> composed;
        Slang::ComPtr<slang::IComponentType> linked;
        if (entry) {
            slang::IComponentType* parts[] = {module, entry.get()};
            session->createCompositeComponentType(parts, std::size(parts), composed.writeRef(),
                                                  log.writeRef());
        }
        if (composed) composed->link(linked.writeRef(), log.writeRef());

        Slang::ComPtr<slang::IBlob> code;
        if (linked) linked->getEntryPointCode(0, 0, code.writeRef(), log.writeRef());
        if (code) {
            const auto* bytes = static_cast<const std::byte*>(code->getBufferPointer());
            result.assign(bytes, bytes + code->getBufferSize());
        }
    }
    release(global);

    if (result.empty())
        logging::error("shader", "%s",
                       log ? static_cast<const char*>(log->getBufferPointer())
                           : "Slang could not compile the shader");
    return result;
}

#endif

} // namespace

void setCustomShaders(const CustomShaders& shaders) {
    s_custom = shaders;
}

std::unique_ptr<ShaderCompiler> createShaderCompiler(const ShaderCompilerDesc& desc) {
    return std::make_unique<CachingCompiler>(desc);
}

} // namespace stratus
