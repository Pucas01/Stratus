#include <stratus/log.h>
#include <stratus/shader_compiler.h>

#include <atomic>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kThreads = 4;
constexpr int kShadersPerThread = 4;

std::string shaderReturning(int value) {
    return "float4 main() : SV_Target0 { return float4(" + std::to_string(value) +
           ".0, 0.0, 0.0, 1.0); }";
}

size_t filesIn(const std::filesystem::path& directory) {
    std::error_code error;
    size_t count = 0;
    for (auto it = std::filesystem::directory_iterator(directory, error);
         !error && it != std::filesystem::directory_iterator(); it.increment(error))
        ++count;
    return count;
}

uintmax_t packSize(const std::filesystem::path& directory) {
    std::error_code error;
    const uintmax_t size = std::filesystem::file_size(directory / "stratus_cache.bin", error);
    return error ? 0 : size;
}

bool expect(bool condition, const char* what) {
    if (!condition) stratus::logging::error("test", "compiler: %s", what);
    return condition;
}

} // namespace

int main() {
    const std::filesystem::path root = std::filesystem::current_path() / "compiler_test_cache";
    std::filesystem::remove_all(root);
    const std::string cache = (root / "cache").string();
    const std::string other = (root / "other").string();

    const auto compiler = stratus::createShaderCompiler({.cacheDirectory = cache.c_str()});
    const std::string source = shaderReturning(1);
    const stratus::ShaderSource fragment{stratus::ShaderStage::Fragment, source};

    const auto first = compiler->compile(fragment);
    bool passed = expect(!first.empty() && filesIn(cache) == 1 && packSize(cache) > first.size(), "compiled shader was not cached");
    const uintmax_t single = packSize(cache);
    passed &= expect(compiler->compile(fragment) == first && packSize(cache) == single,
                     "cached shader differs");

    const auto shipped = stratus::createShaderCompiler(
        {.cacheDirectory = other.c_str(), .shippedDirectory = cache.c_str()});
    passed &= expect(shipped->compile(fragment) == first && filesIn(other) == 0,
                     "shipped cache was not used");

    stratus::logging::setMinLevel(stratus::LogLevel::Off);
    const bool broken =
        !compiler->compile({stratus::ShaderStage::Fragment, "float4 main() {"}).empty();
    stratus::logging::setMinLevel(stratus::LogLevel::Info);
    passed &= expect(!broken && packSize(cache) == single, "broken source produced a shader");

    std::atomic<int> failures{0};
    std::vector<std::thread> workers;
    for (int thread = 0; thread < kThreads; ++thread)
        workers.emplace_back([&] {
            for (int i = 0; i < kShadersPerThread; ++i) {
                const std::string code = shaderReturning(i + 2);
                if (compiler->compile({stratus::ShaderStage::Fragment, code}).empty()) ++failures;
            }
        });
    for (std::thread& worker : workers)
        worker.join();
    const auto reader = stratus::createShaderCompiler(
        {.cacheDirectory = other.c_str(), .shippedDirectory = cache.c_str()});
    for (int i = 0; i < kShadersPerThread; ++i) {
        const std::string code = shaderReturning(i + 2);
        if (reader->compile({stratus::ShaderStage::Fragment, code}).empty()) ++failures;
    }
    passed &= expect(failures == 0 && filesIn(cache) == 1 && packSize(other) == 0,
                     "compiling on several threads failed");

    std::filesystem::remove_all(root);
    stratus::logging::info("test", "compiler: %s", passed ? "passed" : "failed");
    return passed ? 0 : 1;
}
