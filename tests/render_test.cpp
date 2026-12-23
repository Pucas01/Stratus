#include "example.h"

#include <stratus/log.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kSize = 256;
constexpr uint32_t kBytesPerPixel = 4;
constexpr int kTolerance = 2;
constexpr size_t kAllowedMismatches = kSize * kSize / 1000;

using Image = std::vector<std::byte>;
using Pixel = std::array<int, 4>;

constexpr Pixel kRed{255, 0, 0, 255};
constexpr Pixel kGreen{0, 255, 0, 255};
constexpr Pixel kBlue{0, 0, 255, 255};
constexpr Pixel kWhite{255, 255, 255, 255};

struct Vertex {
    std::array<float, 4> position;
    std::array<float, 4> color;
};

constexpr std::array<Vertex, 3> kVertices{{
    {{0.0f, 0.6f, 0.0f, 1.0f}, {1.0f, 0.2f, 0.2f, 1.0f}},
    {{-0.6f, -0.5f, 0.0f, 1.0f}, {0.2f, 1.0f, 0.2f, 1.0f}},
    {{0.6f, -0.5f, 0.0f, 1.0f}, {0.2f, 0.4f, 1.0f, 1.0f}},
}};

constexpr std::array<uint32_t, 8> kLayers{0xFF000000, 0xFF000000, 0xFF000000, 0xFF000000,
                                          0xFF0000FF, 0xFF00FF00, 0xFFFF0000, 0xFFFFFFFF};

struct LayerConstants {
    std::array<float, 2> window;
    std::array<float, 2> image;
    float layer;
};

struct MeshVertex {
    std::array<float, 2> position;
    uint32_t color;
};

constexpr uint32_t kPackedRed = 0xFF0000FF;
constexpr uint32_t kPackedGreen = 0xFF00FF00;

constexpr std::array<MeshVertex, 5> kMeshVertices{{
    {{0.0f, 0.0f}, 0},
    {{-0.25f, 0.25f}, kPackedGreen},
    {{0.25f, 0.25f}, kPackedGreen},
    {{0.25f, -0.25f}, kPackedRed},
    {{-0.25f, -0.25f}, kPackedRed},
}};

constexpr std::array<uint16_t, 9> kMeshIndices{0, 0, 0, 0, 1, 2, 0, 2, 3};

constexpr std::array<std::array<float, 2>, 3> kMeshOffsets{{
    {0.0f, 0.0f},
    {-0.5f, 0.5f},
    {0.5f, -0.5f},
}};

constexpr uint32_t kFirstIndex = 3;
constexpr int32_t kVertexOffset = 1;
constexpr int kStreamFrames = 5;
constexpr size_t kLargeIndexCount = 3 * 1024 * 1024;

struct Scene {
    stratus::PipelineHandle triangle;
    stratus::PipelineHandle layers;
    stratus::PipelineHandle blit;
    stratus::PipelineHandle mesh;
    stratus::BufferHandle meshVertices;
    stratus::BufferHandle meshOffsets;
    stratus::BufferHandle meshIndices;
    stratus::BufferHandle vertices;
    stratus::TextureHandle layerTexture;
    stratus::SamplerHandle nearest;
    stratus::TextureHandle first;
    stratus::TextureHandle second;
};

stratus::PipelineHandle loadPipeline(stratus::Device& device, const std::string& name) {
    const auto vertex = example::loadShader(device, stratus::ShaderStage::Vertex,
                                            "test_" + name + ".vert.spv", "vsMain");
    const auto fragment = example::loadShader(device, stratus::ShaderStage::Fragment,
                                              "test_" + name + ".frag.spv", "psMain");
    return device.createPipeline({vertex, fragment, stratus::TextureFormat::RGBA8});
}

stratus::PipelineHandle loadMeshPipeline(stratus::Device& device) {
    const auto vertex =
        example::loadShader(device, stratus::ShaderStage::Vertex, "test_mesh.vert.spv", "vsMain");
    const auto fragment =
        example::loadShader(device, stratus::ShaderStage::Fragment, "test_mesh.frag.spv", "psMain");
    const std::array<stratus::VertexBufferLayout, 2> buffers{
        {{sizeof(MeshVertex)}, {sizeof(kMeshOffsets[0]), true}}};
    const std::array<stratus::VertexAttribute, 3> attributes{
        {{0, 0, stratus::VertexFormat::Float2, offsetof(MeshVertex, position)},
         {1, 0, stratus::VertexFormat::UByte4Norm, offsetof(MeshVertex, color)},
         {2, 1, stratus::VertexFormat::Float2, 0}}};
    return device.createPipeline(
        {vertex, fragment, stratus::TextureFormat::RGBA8, buffers, attributes});
}

bool createScene(stratus::Device& device, Scene& scene) {
    scene.triangle = loadPipeline(device, "triangle");
    scene.layers = loadPipeline(device, "miku");
    scene.blit = loadPipeline(device, "blit");
    scene.mesh = loadMeshPipeline(device);
    scene.meshVertices = device.createBuffer(
        {std::as_bytes(std::span(kMeshVertices)), stratus::BufferUsage::Vertex});
    scene.meshOffsets =
        device.createBuffer({std::as_bytes(std::span(kMeshOffsets)), stratus::BufferUsage::Vertex});
    scene.meshIndices =
        device.createBuffer({std::as_bytes(std::span(kMeshIndices)), stratus::BufferUsage::Index});
    scene.vertices = device.createBuffer({std::as_bytes(std::span(kVertices))});
    scene.layerTexture = device.createTexture({.type = stratus::TextureType::Texture2DArray,
                                               .width = 2,
                                               .height = 2,
                                               .layers = 2,
                                               .data = std::as_bytes(std::span(kLayers))});
    scene.nearest = device.createSampler({.filter = stratus::Filter::Nearest});
    scene.first = device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
    scene.second = device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
    return scene.triangle && scene.layers && scene.blit && scene.vertices && scene.layerTexture &&
           scene.nearest && scene.first && scene.second && scene.mesh && scene.meshVertices &&
           scene.meshOffsets && scene.meshIndices;
}

void drawTriangle(stratus::CommandList& commands, const Scene& scene) {
    commands.setPipeline(scene.triangle);
    commands.setBuffer(0, scene.vertices);
    commands.draw(3);
}

bool render(stratus::Device& device, stratus::TextureHandle result,
            const std::function<void(stratus::CommandList&)>& record, Image& image) {
    stratus::CommandList* commands = device.beginFrame();
    if (!commands) return false;
    record(*commands);
    device.endFrame();
    image.assign(static_cast<size_t>(kSize) * kSize * kBytesPerPixel, std::byte{0});
    return device.readTexture(result, image);
}

Pixel pixelAt(const Image& image, uint32_t x, uint32_t y) {
    Pixel pixel{};
    const size_t offset = (static_cast<size_t>(y) * kSize + x) * kBytesPerPixel;
    for (size_t channel = 0; channel < pixel.size(); ++channel)
        pixel[channel] = std::to_integer<int>(image[offset + channel]);
    return pixel;
}

size_t mismatches(const Image& left, const Image& right) {
    size_t count = 0;
    for (size_t i = 0; i < left.size(); i += kBytesPerPixel) {
        for (size_t channel = 0; channel < kBytesPerPixel; ++channel) {
            const int difference =
                std::to_integer<int>(left[i + channel]) - std::to_integer<int>(right[i + channel]);
            if (std::abs(difference) > kTolerance) {
                ++count;
                break;
            }
        }
    }
    return count;
}

bool expect(bool condition, const char* backend, const char* what) {
    if (!condition) stratus::logging::error("test", "%s: %s", backend, what);
    return condition;
}

void drawStreamed(stratus::CommandList& commands, const Scene& scene) {
    const std::vector<uint16_t> largeIndices(kLargeIndexCount, 0);
    commands.writeTransient(std::as_bytes(std::span(largeIndices)), stratus::BufferUsage::Index);

    commands.setPipeline(scene.mesh);
    const auto indices = commands.writeTransient(std::as_bytes(std::span(kMeshIndices)),
                                                 stratus::BufferUsage::Index);
    commands.setIndexBuffer(indices.buffer, stratus::IndexType::Uint16, indices.offset);
    for (size_t instance = 1; instance < kMeshOffsets.size(); ++instance) {
        const auto vertices = commands.writeTransient(std::as_bytes(std::span(kMeshVertices)),
                                                      stratus::BufferUsage::Vertex);
        const auto offset = commands.writeTransient(
            std::as_bytes(std::span(&kMeshOffsets[instance], 1)), stratus::BufferUsage::Vertex);
        commands.setVertexBuffer(0, vertices.buffer, vertices.offset);
        commands.setVertexBuffer(1, offset.buffer, offset.offset);
        commands.drawIndexed(6, 1, kFirstIndex, kVertexOffset);
    }

    std::array<Vertex, 3> small = kVertices;
    for (Vertex& vertex : small) {
        vertex.position[0] *= 0.5f;
        vertex.position[1] *= 0.5f;
    }
    commands.writeTransient(std::as_bytes(std::span(kVertices)), stratus::BufferUsage::Storage);
    const auto storage =
        commands.writeTransient(std::as_bytes(std::span(small)), stratus::BufferUsage::Storage);
    commands.setPipeline(scene.triangle);
    commands.setBuffer(0, storage.buffer, storage.offset);
    commands.draw(3);
}

bool runScenes(stratus::Device& device, const char* backend, std::vector<Image>& images) {
    Scene scene;
    if (!expect(createScene(device, scene), backend, "could not create the scene")) return false;
    bool passed = true;
    images.clear();
    Image image;

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass(
                                 {.target = scene.first, .clearColor = {0, 0, 1, 1}});
                             drawTriangle(commands, scene);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "triangle did not render");
    const Pixel top = pixelAt(image, kSize / 2, kSize / 4);
    const Pixel left = pixelAt(image, kSize / 4, kSize * 7 / 10);
    passed &= expect(pixelAt(image, 0, 0) == kBlue, backend, "triangle clear color is wrong");
    passed &= expect(top[0] > top[1] && top[0] > top[2], backend, "triangle top is not red");
    passed &= expect(left[1] > left[0] && left[1] > left[2], backend,
                     "triangle left corner is not green");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.second,
                         [&](stratus::CommandList& commands) {
                             const LayerConstants constants{{kSize, kSize}, {2.0f, 2.0f}, 1.0f};
                             commands.beginRenderPass({.target = scene.second});
                             commands.setPipeline(scene.layers);
                             commands.setTexture(0, scene.layerTexture);
                             commands.setSampler(0, scene.nearest);
                             commands.setConstants(std::as_bytes(std::span(&constants, 1)));
                             commands.draw(3);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "texture array did not render");
    constexpr uint32_t kNear = kSize / 4;
    constexpr uint32_t kFar = kSize * 3 / 4;
    passed &=
        expect(pixelAt(image, kNear, kNear) == kRed && pixelAt(image, kFar, kNear) == kGreen &&
                   pixelAt(image, kNear, kFar) == kBlue && pixelAt(image, kFar, kFar) == kWhite,
               backend, "texture array quadrants are wrong");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.second,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass({.target = scene.first});
                             drawTriangle(commands, scene);
                             commands.endRenderPass();
                             commands.beginRenderPass({.target = scene.second});
                             commands.setPipeline(scene.blit);
                             commands.setTexture(0, scene.first);
                             commands.setSampler(0, scene.nearest);
                             commands.draw(3);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "render target sampling did not render");
    Image source(image.size());
    passed &= expect(device.readTexture(scene.first, source) && mismatches(source, image) == 0,
                     backend, "sampled render target differs from its source");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass(
                                 {.target = scene.first, .clearColor = {1, 0, 0, 1}});
                             commands.endRenderPass();
                             commands.beginRenderPass({.target = scene.first, .clear = false});
                             drawTriangle(commands, scene);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "load pass did not render");
    passed &= expect(pixelAt(image, 0, 0) == kRed, backend, "load pass lost the earlier contents");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass({.target = scene.first});
                             commands.setPipeline(scene.mesh);
                             commands.setVertexBuffer(0, scene.meshVertices);
                             commands.setVertexBuffer(1, scene.meshOffsets);
                             commands.setIndexBuffer(scene.meshIndices, stratus::IndexType::Uint16);
                             commands.drawIndexed(6, 2, kFirstIndex, kVertexOffset, 1);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "indexed mesh did not render");
    const Pixel upperTop = pixelAt(image, kNear, kSize * 3 / 16);
    const Pixel upperBottom = pixelAt(image, kNear, kSize * 5 / 16);
    passed &= expect(upperTop[1] > upperTop[0] && upperBottom[0] > upperBottom[1], backend,
                     "indexed quad colors are wrong");
    passed &= expect(pixelAt(image, kFar, kFar) != pixelAt(image, 0, 0), backend,
                     "second instance is missing");
    passed &= expect(pixelAt(image, kSize / 2, kSize / 2) == pixelAt(image, 0, 0), backend,
                     "first instance was not skipped");
    images.push_back(image);

    for (int frame = 0; frame < kStreamFrames; ++frame) {
        passed &= expect(render(
                             device, scene.first,
                             [&](stratus::CommandList& commands) {
                                 commands.beginRenderPass({.target = scene.first});
                                 drawStreamed(commands, scene);
                                 commands.endRenderPass();
                             },
                             image),
                         backend, "streamed geometry did not render");
        passed &= expect(pixelAt(image, kNear, kNear)[1] > 0 && pixelAt(image, kFar, kFar)[1] > 0,
                         backend, "streamed quads overwrote each other");
        passed &= expect(pixelAt(image, kSize / 2, kSize * 9 / 20) != pixelAt(image, 0, 0), backend,
                         "streamed storage buffer offset is wrong");
        passed &= expect(pixelAt(image, kSize / 2, kSize / 4) == pixelAt(image, 0, 0), backend,
                         "streamed storage buffer offset was ignored");
    }
    images.push_back(image);

    device.waitIdle();
    return passed;
}

bool runBackend(stratus::Backend backend, const char* name, bool validation,
                std::vector<Image>& images) {
    const auto device = stratus::createDevice({.backend = backend, .validation = validation});
    return expect(device != nullptr, name, "could not create a device") &&
           runScenes(*device, name, images);
}

struct Case {
    stratus::Backend backend;
    const char* name;
};

const std::vector<Case> kCases{
    {stratus::Backend::Vulkan, "vulkan"},
#if defined(STRATUS_HAS_OPENGL)
    {stratus::Backend::OpenGL, "opengl"},
#if !defined(_WIN32)
    {stratus::Backend::OpenGLES, "opengles"},
#endif
#endif
};

} // namespace

int main(int argc, char** argv) {
    bool validation = false;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--validation")
            validation = true;
        else
            only = argument;
    }

    bool passed = true;
    bool matched = only.empty();
    std::vector<Image> reference;
    for (const Case& test : kCases) {
        const bool isReference = reference.empty();
        const bool selected = only.empty() || only == test.name;
        if (!selected && !isReference) continue;
        matched |= selected;

        std::vector<Image> images;
        bool ok = runBackend(test.backend, test.name, validation, images);
        if (isReference) {
            reference = images;
        } else {
            for (size_t i = 0; i < std::min(images.size(), reference.size()); ++i) {
                const size_t count = mismatches(reference[i], images[i]);
                if (count <= kAllowedMismatches) continue;
                stratus::logging::error("test", "%s: scene %zu differs in %zu pixels", test.name, i,
                                        count);
                ok = false;
            }
        }
        stratus::logging::info("test", "%s: %s", test.name, ok ? "passed" : "failed");
        passed &= ok;
    }

    if (!matched) stratus::logging::error("test", "no backend called %s", only.c_str());
    return passed && matched ? 0 : 1;
}
