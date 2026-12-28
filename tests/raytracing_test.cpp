#include "example.h"

#include <stratus/log.h>
#include <stratus/stratus.h>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kSize = 64;
constexpr int kSkipped = 77;

constexpr std::array<float, 36> kTriangles{
    -1.0f, -1.0f, -1.0f, -0.5f, -1.0f, -1.0f, -0.5f, 1.0f,  -1.0f, -1.0f, -1.0f, -1.0f,
    -0.5f, 1.0f,  -1.0f, -1.0f, 1.0f,  -1.0f, 0.5f,  -1.0f, -1.0f, 1.0f,  -1.0f, -1.0f,
    1.0f,  1.0f,  -1.0f, 0.5f,  -1.0f, -1.0f, 1.0f,  1.0f,  -1.0f, 0.5f,  1.0f,  -1.0f,
};
constexpr uint32_t kOpaqueTriangles = 2;

bool expect(bool passed, const char* what) {
    if (!passed) stratus::logging::error("test", "failed: %s", what);
    return passed;
}

bool isColor(const std::vector<std::byte>& pixels, uint32_t x, int red, int green) {
    const size_t at = (size_t{kSize} * (kSize / 2) + x) * 4;
    return std::to_integer<int>(pixels[at]) == red && std::to_integer<int>(pixels[at + 1]) == green;
}

} // namespace

int main(int argc, char** argv) {
    const bool validation = argc > 1 && std::string(argv[1]) == "--validation";
#if defined(__APPLE__)
    const stratus::Backend backend = stratus::Backend::Metal;
#else
    const stratus::Backend backend = stratus::Backend::Vulkan;
#endif
    auto device = stratus::createDevice({.backend = backend, .validation = validation});
    if (!device) return 1;
    if (!device->limits().rayQuery) {
        stratus::logging::info("test", "skipped, the adapter has no ray query");
        return kSkipped;
    }

    const stratus::ShaderHandle shader =
        example::loadShader(*device, stratus::ShaderStage::Compute, "test_rays.comp.spv", "csMain");
    const stratus::PipelineHandle pipeline = device->createComputePipeline({.shader = shader});
    const stratus::AccelerationStructureHandle scene = device->createAccelerationStructure(
        kOpaqueTriangles, kTriangles.size() / 9 - kOpaqueTriangles);
    const stratus::TextureHandle output = device->createTexture(
        {.width = kSize, .height = kSize, .renderTarget = true, .storage = true});
    if (!pipeline || !scene || !output) return 1;

    std::vector<std::byte> pixels(size_t{kSize} * kSize * 4);
    const auto frame = [&](auto record) {
        stratus::CommandList* commands = device->beginFrame();
        if (!commands) return false;
        commands->clearTexture(output, {0.0f, 0.0f, 1.0f, 1.0f});
        record(*commands);
        return device->endFrame() && device->readTexture(output, pixels);
    };
    const auto trace = [&](stratus::CommandList& commands) {
        commands.setPipeline(pipeline);
        commands.setStorageTexture(0, output);
        commands.setAccelerationStructure(scene);
        commands.dispatch(kSize / 8, kSize / 8);
    };

    bool passed = frame(trace);
    passed &= expect(isColor(pixels, 8, 0, 0), "a structure that was never built is not traced");

    bool built = false;
    bool rebuilt = true;
    for (int i = 0; i < 3; ++i) {
        passed &= frame([&](stratus::CommandList& commands) {
            built = commands.buildAccelerationStructure(scene, kTriangles, kOpaqueTriangles);
            rebuilt = commands.buildAccelerationStructure(scene, kTriangles, kOpaqueTriangles);
            trace(commands);
        });
        passed &= expect(built && !rebuilt, "one build per frame");
        passed &= expect(isColor(pixels, 8, 255, 0), "an opaque triangle is hit");
        passed &= expect(isColor(pixels, 32, 0, 0), "a ray between the triangles misses");
        passed &= expect(isColor(pixels, 56, 0, 255), "a non-opaque triangle is a candidate");
    }

    passed &= frame(trace);
    passed &= expect(isColor(pixels, 8, 0, 0), "last frame's structure is not traced");

    device->destroy(scene);
    stratus::logging::info("test", "%s", passed ? "passed" : "failed");
    return passed ? 0 : 1;
}
