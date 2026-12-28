#include "test_shader.h"

#include <cstring>
#include <stratus/log.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <span>
#include <string>
#include <vector>

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#endif

namespace {

constexpr uint32_t kSize = 256;
constexpr uint32_t kBytesPerPixel = 4;
constexpr int kTolerance = 2;
constexpr float kDepthTolerance = 0.001f;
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

struct StateVertex {
    std::array<float, 3> position;
    std::array<float, 4> color;
};

constexpr std::array<float, 4> kRedHalf{1.0f, 0.0f, 0.0f, 0.5f};
constexpr std::array<float, 4> kSolidRed{1.0f, 0.0f, 0.0f, 1.0f};
constexpr std::array<float, 4> kSolidGreen{0.0f, 1.0f, 0.0f, 1.0f};

struct Scene {
    stratus::PipelineHandle triangle;
    stratus::PipelineHandle layers;
    stratus::PipelineHandle blit;
    stratus::PipelineHandle mesh;
    stratus::PipelineHandle blend;
    stratus::PipelineHandle depth;
    stratus::PipelineHandle stencilWrite;
    stratus::PipelineHandle stencilTest;
    stratus::PipelineHandle cull;
    stratus::PipelineHandle flat;
    stratus::PipelineHandle clamped;
    stratus::PipelineHandle strip;
    stratus::PipelineHandle lines;
    stratus::PipelineHandle lineStrip;
    stratus::PipelineHandle points;
    stratus::TextureHandle depthBuffer;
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
    const auto vertex = testing::loadShader(device, stratus::ShaderStage::Vertex,
                                            "test_" + name + ".vert.spv", "vsMain");
    const auto fragment = testing::loadShader(device, stratus::ShaderStage::Fragment,
                                              "test_" + name + ".frag.spv", "psMain");
    return device.createPipeline({vertex, fragment, stratus::TextureFormat::RGBA8});
}

stratus::PipelineHandle loadMeshPipeline(stratus::Device& device) {
    const auto vertex =
        testing::loadShader(device, stratus::ShaderStage::Vertex, "test_mesh.vert.spv", "vsMain");
    const auto fragment =
        testing::loadShader(device, stratus::ShaderStage::Fragment, "test_mesh.frag.spv", "psMain");
    const std::array<stratus::VertexBufferLayout, 2> buffers{
        {{sizeof(MeshVertex)}, {sizeof(kMeshOffsets[0]), true}}};
    const std::array<stratus::VertexAttribute, 3> attributes{
        {{0, 0, stratus::VertexFormat::Float2, offsetof(MeshVertex, position)},
         {1, 0, stratus::VertexFormat::UByte4Norm, offsetof(MeshVertex, color)},
         {2, 1, stratus::VertexFormat::Float2, 0}}};
    return device.createPipeline(
        {vertex, fragment, stratus::TextureFormat::RGBA8, buffers, attributes});
}

stratus::PipelineHandle loadStatePipeline(stratus::Device& device, stratus::PipelineDesc desc) {
    desc.vertex =
        testing::loadShader(device, stratus::ShaderStage::Vertex, "test_state.vert.spv", "vsMain");
    desc.fragment = testing::loadShader(device, stratus::ShaderStage::Fragment,
                                        "test_state.frag.spv", "psMain");
    const std::array<stratus::VertexBufferLayout, 1> buffers{{{sizeof(StateVertex)}}};
    const std::array<stratus::VertexAttribute, 2> attributes{
        {{0, 0, stratus::VertexFormat::Float3, offsetof(StateVertex, position)},
         {1, 0, stratus::VertexFormat::Float4, offsetof(StateVertex, color)}}};
    desc.colorFormat = stratus::TextureFormat::RGBA8;
    desc.vertexBuffers = buffers;
    desc.attributes = attributes;
    return device.createPipeline(desc);
}

stratus::PipelineHandle loadPointPipeline(stratus::Device& device) {
    const auto vertex =
        testing::loadShader(device, stratus::ShaderStage::Vertex, "test_point.vert.spv", "vsMain");
    const auto fragment = testing::loadShader(device, stratus::ShaderStage::Fragment,
                                              "test_point.frag.spv", "psMain");
    return device.createPipeline({.vertex = vertex,
                                  .fragment = fragment,
                                  .colorFormat = stratus::TextureFormat::RGBA8,
                                  .topology = stratus::PrimitiveTopology::Points});
}

void createStatePipelines(stratus::Device& device, Scene& scene) {
    scene.flat = loadStatePipeline(device, {});
    scene.clamped = loadStatePipeline(device, {.depthClip = false});
    scene.strip =
        loadStatePipeline(device, {.topology = stratus::PrimitiveTopology::TriangleStrip});
    scene.lines = loadStatePipeline(device, {.topology = stratus::PrimitiveTopology::Lines});
    scene.lineStrip =
        loadStatePipeline(device, {.topology = stratus::PrimitiveTopology::LineStrip});
    scene.points = loadPointPipeline(device);
    scene.blend = loadStatePipeline(device, {.blend = {.enabled = true}});
    scene.depth = loadStatePipeline(
        device, {.depthStencil = true,
                 .depth = {.test = true, .write = true, .compare = stratus::CompareOp::Less}});
    scene.stencilWrite = loadStatePipeline(
        device, {.depthStencil = true,
                 .stencil = {.enabled = true, .pass = stratus::StencilOp::Replace},
                 .colorWriteMask = 0});
    scene.stencilTest = loadStatePipeline(
        device,
        {.depthStencil = true, .stencil = {.enabled = true, .compare = stratus::CompareOp::Equal}});
    scene.cull = loadStatePipeline(device, {.cull = stratus::CullMode::Back});
    scene.depthBuffer = device.createTexture({.format = stratus::TextureFormat::DepthStencil,
                                              .width = kSize,
                                              .height = kSize,
                                              .renderTarget = true});
}

bool createScene(stratus::Device& device, Scene& scene) {
    scene.triangle = loadPipeline(device, "triangle");
    scene.layers = loadPipeline(device, "miku");
    scene.blit = loadPipeline(device, "blit");
    scene.mesh = loadMeshPipeline(device);
    createStatePipelines(device, scene);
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
    scene.nearest = device.createSampler(
        {.minFilter = stratus::Filter::Nearest, .magFilter = stratus::Filter::Nearest});
    scene.first = device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
    scene.second = device.createTexture({.width = kSize, .height = kSize, .renderTarget = true});
    return scene.triangle && scene.layers && scene.blit && scene.vertices && scene.layerTexture &&
           scene.nearest && scene.first && scene.second && scene.mesh && scene.meshVertices &&
           scene.meshOffsets && scene.meshIndices && scene.blend && scene.depth &&
           scene.stencilWrite && scene.stencilTest && scene.cull && scene.depthBuffer &&
           scene.clamped && scene.flat && scene.strip && scene.lines && scene.lineStrip &&
           scene.points;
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

void drawRect(stratus::CommandList& commands, float left, float bottom, float right, float top,
              float depth, const std::array<float, 4>& color) {
    const std::array<StateVertex, 6> vertices{{{{left, bottom, depth}, color},
                                               {{right, bottom, depth}, color},
                                               {{right, top, depth}, color},
                                               {{left, bottom, depth}, color},
                                               {{right, top, depth}, color},
                                               {{left, top, depth}, color}}};
    const auto slice =
        commands.writeTransient(std::as_bytes(std::span(vertices)), stratus::BufferUsage::Vertex);
    commands.setVertexBuffer(0, slice.buffer, slice.offset);
    commands.draw(vertices.size());
}

void drawWindings(stratus::CommandList& commands) {
    const std::array<StateVertex, 6> vertices{{{{-0.9f, -0.5f, 0.0f}, kSolidGreen},
                                               {{-0.1f, -0.5f, 0.0f}, kSolidGreen},
                                               {{-0.5f, 0.5f, 0.0f}, kSolidGreen},
                                               {{0.1f, -0.5f, 0.0f}, kSolidRed},
                                               {{0.5f, 0.5f, 0.0f}, kSolidRed},
                                               {{0.9f, -0.5f, 0.0f}, kSolidRed}}};
    const auto slice =
        commands.writeTransient(std::as_bytes(std::span(vertices)), stratus::BufferUsage::Vertex);
    commands.setVertexBuffer(0, slice.buffer, slice.offset);
    commands.draw(vertices.size());
}

template <size_t Count>
void drawVertices(stratus::CommandList& commands, const std::array<StateVertex, Count>& vertices) {
    const auto slice =
        commands.writeTransient(std::as_bytes(std::span(vertices)), stratus::BufferUsage::Vertex);
    commands.setVertexBuffer(0, slice.buffer, slice.offset);
    commands.draw(Count);
}

float rowCenter(uint32_t row) {
    return 1.0f - (static_cast<float>(row) + 0.5f) * 2.0f / static_cast<float>(kSize);
}

bool runRasterScenes(stratus::Device& device, const char* backend, const Scene& scene,
                     std::vector<Image>& images) {
    bool passed = true;
    Image image;
    const stratus::RenderPassDesc cleared{.target = scene.first, .clearColor = {0, 0, 1, 1}};
    constexpr uint32_t kQuarter = kSize / 4;
    constexpr uint32_t kHalf = kSize / 2;
    constexpr uint32_t kThreeQuarters = kSize * 3 / 4;

    passed &=
        expect(render(
                   device, scene.first,
                   [&](stratus::CommandList& commands) {
                       commands.beginRenderPass(cleared);
                       commands.setPipeline(scene.flat);
                       commands.setViewport({.width = kHalf, .height = kHalf});
                       drawRect(commands, -1.0f, -1.0f, 1.0f, 1.0f, 0.0f, kSolidRed);
                       commands.setViewport({.width = kSize, .height = kSize});
                       commands.setScissor({0, static_cast<int32_t>(kThreeQuarters), kSize, kSize});
                       drawRect(commands, -1.0f, -1.0f, 1.0f, 1.0f, 0.0f, kSolidGreen);
                       commands.endRenderPass();
                   },
                   image),
               backend, "viewport scene did not render");
    passed &= expect(pixelAt(image, kQuarter, kQuarter) == kRed &&
                         pixelAt(image, kThreeQuarters, kQuarter) == kBlue &&
                         pixelAt(image, kQuarter, kHalf + 8) == kBlue,
                     backend, "viewport is wrong");
    passed &= expect(pixelAt(image, kHalf, kThreeQuarters + 8) == kGreen &&
                         pixelAt(image, kHalf, kThreeQuarters - 8) == kBlue,
                     backend, "scissor is wrong");
    images.push_back(image);

    passed &= expect(
        render(
            device, scene.first,
            [&](stratus::CommandList& commands) {
                commands.beginRenderPass(cleared);
                commands.setPipeline(scene.strip);
                drawVertices(commands,
                             std::array<StateVertex, 4>{{{{-0.8f, 0.2f, 0.0f}, kSolidRed},
                                                         {{-0.8f, 0.8f, 0.0f}, kSolidRed},
                                                         {{-0.2f, 0.2f, 0.0f}, kSolidRed},
                                                         {{-0.2f, 0.8f, 0.0f}, kSolidRed}}});
                commands.setPipeline(scene.lines);
                const float upper = rowCenter(kQuarter);
                const float lower = rowCenter(kHalf);
                drawVertices(commands,
                             std::array<StateVertex, 4>{{{{0.0f, upper, 0.0f}, kSolidGreen},
                                                         {{0.8f, upper, 0.0f}, kSolidGreen},
                                                         {{0.0f, lower, 0.0f}, kSolidGreen},
                                                         {{0.8f, lower, 0.0f}, kSolidGreen}}});
                commands.setPipeline(scene.lineStrip);
                const float bottom = rowCenter(kThreeQuarters);
                drawVertices(commands,
                             std::array<StateVertex, 3>{{{{-0.8f, bottom, 0.0f}, kSolidRed},
                                                         {{0.0f, bottom, 0.0f}, kSolidRed},
                                                         {{0.8f, bottom, 0.0f}, kSolidRed}}});
                commands.setPipeline(scene.points);
                commands.draw(1);
                commands.endRenderPass();
            },
            image),
        backend, "topology scene did not render");
    passed &= expect(pixelAt(image, kQuarter, kQuarter) == kRed &&
                         pixelAt(image, kQuarter + 20, kQuarter - 20) == kRed,
                     backend, "triangle strip is wrong");
    passed &= expect(pixelAt(image, kThreeQuarters, kQuarter) == kGreen &&
                         pixelAt(image, kThreeQuarters, kQuarter + 2) == kBlue &&
                         pixelAt(image, kThreeQuarters, kHalf) == kGreen,
                     backend, "lines are wrong");
    passed &= expect(pixelAt(image, kQuarter, kThreeQuarters) == kRed &&
                         pixelAt(image, kThreeQuarters, kThreeQuarters) == kRed,
                     backend, "line strip is wrong");
    const bool sizedPoints =
        std::strcmp(backend, "d3d12") != 0 && std::strcmp(backend, "webgpu") != 0;
    passed &= expect((!sizedPoints || (pixelAt(image, kHalf - 3, kHalf + 40) == kWhite &&
                                       pixelAt(image, kHalf + 3, kHalf + 40) == kWhite)) &&
                         pixelAt(image, kHalf + 6, kHalf + 40) == kBlue,
                     backend, "point size is wrong");
    images.push_back(image);
    return passed;
}

bool runStateScenes(stratus::Device& device, const char* backend, const Scene& scene,
                    std::vector<Image>& images) {
    bool passed = true;
    Image image;
    const stratus::RenderPassDesc withDepth{
        .target = scene.first, .clearColor = {0, 0, 1, 1}, .depthStencil = scene.depthBuffer};

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass(
                                 {.target = scene.first, .clearColor = {0, 0, 1, 1}});
                             commands.setPipeline(scene.blend);
                             drawRect(commands, -0.5f, -0.5f, 0.5f, 0.5f, 0.0f, kRedHalf);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "blend scene did not render");
    const Pixel mixed = pixelAt(image, kSize / 2, kSize / 2);
    passed &= expect(std::abs(mixed[0] - 128) <= kTolerance && mixed[1] == 0 &&
                         std::abs(mixed[2] - 127) <= kTolerance,
                     backend, "blending is wrong");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass(withDepth);
                             commands.setPipeline(scene.depth);
                             drawRect(commands, -0.8f, -0.8f, 0.2f, 0.2f, 0.2f, kSolidGreen);
                             commands.endRenderPass();
                             commands.beginRenderPass({.target = scene.first,
                                                       .clear = false,
                                                       .depthStencil = scene.depthBuffer,
                                                       .clearDepthStencil = false});
                             commands.setPipeline(scene.depth);
                             drawRect(commands, -0.2f, -0.2f, 0.8f, 0.8f, 0.8f, kSolidRed);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "depth scene did not render");
    passed &=
        expect(pixelAt(image, kSize / 2, kSize / 2) == kGreen, backend, "depth test is wrong");
    passed &= expect(pixelAt(image, kSize * 3 / 4, kSize / 4) == kRed, backend,
                     "depth test rejected too much");
    images.push_back(image);

    std::vector<float> depths(static_cast<size_t>(kSize) * kSize);
    passed &=
        expect(device.readTexture(scene.depthBuffer, std::as_writable_bytes(std::span(depths))),
               backend, "depth could not be read");
    const auto depthIs = [&depths](uint32_t x, uint32_t y, float wanted) {
        return std::abs(depths[static_cast<size_t>(y) * kSize + x] - wanted) < kDepthTolerance;
    };
    passed &= expect(depthIs(kSize / 4, kSize * 3 / 4, 0.2f) &&
                         depthIs(kSize * 3 / 4, kSize / 4, 0.8f) && depthIs(0, 0, 1.0f),
                     backend, "depth values are wrong");

    passed &= expect(render(
                         device, scene.second,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass({.target = scene.second});
                             commands.setPipeline(scene.blit);
                             commands.setTexture(0, scene.depthBuffer);
                             commands.setSampler(0, scene.nearest);
                             commands.draw(3);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "depth sampling did not render");
    passed &=
        expect(std::abs(pixelAt(image, kSize / 4, kSize * 3 / 4)[0] - 51) <= kTolerance &&
                   std::abs(pixelAt(image, kSize * 3 / 4, kSize / 4)[0] - 204) <= kTolerance &&
                   pixelAt(image, 0, 0)[0] == 255,
               backend, "sampled depth is wrong");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass(
                                 {.target = scene.first, .clearColor = {0, 0, 1, 1}});
                             commands.setPipeline(scene.flat);
                             drawRect(commands, -0.8f, -0.5f, -0.2f, 0.5f, 1.5f, kSolidRed);
                             commands.setPipeline(scene.clamped);
                             drawRect(commands, 0.2f, -0.5f, 0.8f, 0.5f, 1.5f, kSolidRed);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "depth clip scene did not render");
    passed &= expect(pixelAt(image, kSize / 4, kSize / 2) == kBlue, backend, "depth clip is wrong");
    passed &= expect(pixelAt(image, kSize * 3 / 4, kSize / 2) ==
                         (device.supportsDepthClamp() ? kRed : kBlue),
                     backend, "depth clamp is wrong");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass(withDepth);
                             commands.setPipeline(scene.stencilWrite);
                             commands.setStencilReference(1);
                             drawRect(commands, -0.5f, -0.5f, 0.5f, 0.5f, 0.0f, kSolidRed);
                             commands.setPipeline(scene.stencilTest);
                             drawRect(commands, -1.0f, -1.0f, 1.0f, 1.0f, 0.0f, kSolidGreen);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "stencil scene did not render");
    passed &= expect(pixelAt(image, kSize / 2, kSize / 2) == kGreen &&
                         pixelAt(image, kSize / 8, kSize / 8) == kBlue,
                     backend, "stencil test or color mask is wrong");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             commands.beginRenderPass(
                                 {.target = scene.first, .clearColor = {0, 0, 1, 1}});
                             commands.setPipeline(scene.cull);
                             drawWindings(commands);
                             commands.endRenderPass();
                         },
                         image),
                     backend, "cull scene did not render");
    passed &= expect(pixelAt(image, kSize / 4, kSize / 2) == kGreen &&
                         pixelAt(image, kSize * 3 / 4, kSize / 2) == kBlue,
                     backend, "back face culling is wrong");
    images.push_back(image);
    return passed;
}

struct Placement {
    std::array<float, 16> transform;
};

struct Palette {
    std::array<std::array<float, 4>, 1024> colors;
};

bool runUniformScenes(stratus::Device& device, const char* backend, const Scene& scene,
                      std::vector<Image>& images) {
    const auto pipeline = loadPipeline(device, "uniform");
    Palette palette{};
    palette.colors.back() = {1.0f, 0.0f, 0.0f, 1.0f};
    const auto stored =
        device.createBuffer({std::as_bytes(std::span(&palette, 1)), stratus::BufferUsage::Uniform});
    palette.colors.back() = {0.0f, 1.0f, 0.0f, 1.0f};
    const auto translated = [](float x) {
        return Placement{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1}};
    };
    const Placement left = translated(-0.5f);
    const Placement right = translated(0.5f);

    Image image;
    bool passed = expect(
        render(
            device, scene.first,
            [&](stratus::CommandList& commands) {
                const auto uniform = [&](const auto& value) {
                    return commands.writeTransient(std::as_bytes(std::span(&value, 1)),
                                                   stratus::BufferUsage::Uniform);
                };
                commands.beginRenderPass({.target = scene.first, .clearColor = {0, 0, 1, 1}});
                commands.setPipeline(pipeline);
                const auto first = uniform(left);
                commands.setUniformBuffer(0, first.buffer, first.offset);
                commands.setUniformBuffer(5, stored);
                commands.draw(6);
                const auto second = uniform(right);
                const auto colors = uniform(palette);
                commands.setUniformBuffer(0, second.buffer, second.offset);
                commands.setUniformBuffer(5, colors.buffer, colors.offset);
                commands.draw(6);
                commands.endRenderPass();
            },
            image),
        backend, "uniform buffer scene did not render");
    passed &= expect(pixelAt(image, kSize / 4, kSize / 2) == kRed &&
                         pixelAt(image, kSize * 3 / 4, kSize / 2) == kGreen &&
                         pixelAt(image, kSize / 2, kSize / 8) == kBlue,
                     backend, "uniform buffers are wrong");
    images.push_back(image);
    return pipeline && stored && passed;
}

std::array<StateVertex, 6> rectVertices(float left, float right,
                                        const std::array<float, 4>& color) {
    return {{{{left, -0.5f, 0.0f}, color},
             {{right, -0.5f, 0.0f}, color},
             {{right, 0.5f, 0.0f}, color},
             {{left, -0.5f, 0.0f}, color},
             {{right, 0.5f, 0.0f}, color},
             {{left, 0.5f, 0.0f}, color}}};
}

bool runUpdateScene(stratus::Device& device, const char* backend, const Scene& scene,
                    std::vector<Image>& images) {
    const std::array<StateVertex, 12> empty{};
    const auto buffer =
        device.createBuffer({std::as_bytes(std::span(empty)), stratus::BufferUsage::Vertex});
    constexpr uint32_t kSecondRect = 6 * sizeof(StateVertex);
    const auto update = [&](uint32_t offset, const std::array<StateVertex, 6>& vertices) {
        return device.updateBuffer(buffer, offset, std::as_bytes(std::span(vertices)));
    };
    const auto draw = [&](stratus::CommandList& commands) {
        commands.beginRenderPass({.target = scene.first, .clearColor = {0, 0, 1, 1}});
        commands.setPipeline(scene.flat);
        commands.setVertexBuffer(0, buffer);
        commands.draw(12);
        commands.endRenderPass();
    };

    Image image;
    bool passed = expect(update(0, rectVertices(-0.8f, -0.2f, kSolidRed)) &&
                             update(kSecondRect, rectVertices(0.2f, 0.8f, kSolidGreen)),
                         backend, "buffer could not be updated");
    passed &=
        expect(render(device, scene.first, draw, image), backend, "updated buffer did not render");
    passed &= expect(pixelAt(image, kSize / 4, kSize / 2) == kRed &&
                         pixelAt(image, kSize * 3 / 4, kSize / 2) == kGreen &&
                         pixelAt(image, kSize / 2, kSize / 2) == kBlue,
                     backend, "updated buffer is wrong");
    images.push_back(image);

    passed &= expect(render(
                         device, scene.first,
                         [&](stratus::CommandList& commands) {
                             passed &=
                                 expect(update(kSecondRect, rectVertices(0.2f, 0.8f, kSolidRed)),
                                        backend, "buffer could not be updated during a frame");
                             draw(commands);
                         },
                         image),
                     backend, "buffer updated during a frame did not render");
    passed &= expect(pixelAt(image, kSize / 4, kSize / 2) == kRed &&
                         pixelAt(image, kSize * 3 / 4, kSize / 2) == kRed,
                     backend, "second buffer update is wrong");
    images.push_back(image);

    passed &= expect(
        render(
            device, scene.first,
            [&](stratus::CommandList& commands) {
                bool updated = update(kSecondRect, rectVertices(0.2f, 0.8f, kSolidRed));
                commands.beginRenderPass({.target = scene.first, .clearColor = {0, 0, 1, 1}});
                updated &= update(kSecondRect, rectVertices(0.2f, 0.8f, kSolidGreen));
                passed &= expect(updated, backend, "buffer could not be updated in a render pass");
                commands.setPipeline(scene.flat);
                commands.setVertexBuffer(0, buffer);
                commands.draw(12);
                commands.endRenderPass();
            },
            image),
        backend, "buffer updated twice during a frame did not render");
    passed &= expect(pixelAt(image, kSize * 3 / 4, kSize / 2) == kGreen, backend,
                     "an earlier buffer update replaced a later one");
    images.push_back(image);

    const std::array<std::byte, 4> bytes{};
    passed &= expect(!device.updateBuffer(buffer, sizeof(empty), bytes) &&
                         !device.updateBuffer(buffer, 0, {}) && !device.updateBuffer({}, 0, bytes),
                     backend, "bad buffer update was accepted");
    stratus::CommandList* commands = device.beginFrame();
    if (!expect(commands, backend, "frame did not begin")) return false;
    const auto slice = commands->writeTransient(bytes, stratus::BufferUsage::Vertex);
    passed &= expect(!device.updateBuffer(slice.buffer, 0, bytes), backend,
                     "transient buffer update was accepted");
    device.endFrame();

    device.destroy(buffer);
    return passed;
}

constexpr int kParts = 8;
constexpr int kPartFrames = 4;

void drawStripe(stratus::CommandList& commands, const Scene& scene, int index) {
    const float left = -0.9f + 0.2f * static_cast<float>(index);
    const std::array<float, 4> color = index % 2 == 0 ? kSolidRed : kSolidGreen;
    commands.beginRenderPass({.target = scene.first, .clear = false});
    commands.pushGroup("stripe");
    commands.setPipeline(scene.flat);
    drawRect(commands, left, -0.8f, left + 0.35f, -0.4f, 0.0f, color);
    commands.popGroup();
    commands.endRenderPass();
}

void drawLayered(stratus::CommandList& commands, const Scene& scene) {
    const LayerConstants constants{{kSize, kSize}, {2.0f, 2.0f}, 1.0f};
    commands.beginRenderPass({.target = scene.second});
    commands.setPipeline(scene.layers);
    commands.setTexture(0, scene.layerTexture);
    commands.setSampler(0, scene.nearest);
    commands.setConstants(std::as_bytes(std::span(&constants, 1)));
    commands.draw(3);
    commands.endRenderPass();
}

void recordParts(stratus::Device& device, stratus::CommandList& commands, const Scene& scene,
                 bool split) {
    commands.beginRenderPass({.target = scene.first, .clearColor = {0, 0, 1, 1}});
    drawTriangle(commands, scene);
    commands.endRenderPass();

    const auto draw = [&](stratus::CommandList& list, uint32_t part) {
        if (part == kParts)
            drawLayered(list, scene);
        else
            drawStripe(list, scene, static_cast<int>(part));
    };
    if (split) {
        device.record(kParts + 1, draw);
    } else {
        for (uint32_t part = 0; part <= kParts; ++part)
            draw(commands, part);
    }

    commands.beginRenderPass({.target = scene.first, .clear = false});
    commands.setPipeline(scene.blit);
    commands.setTexture(0, scene.second);
    commands.setSampler(0, scene.nearest);
    commands.setViewport({.width = kSize / 4, .height = kSize / 4});
    commands.draw(3);
    commands.endRenderPass();
}

bool runPartScene(stratus::Device& device, const char* backend, const Scene& scene,
                  std::vector<Image>& images) {
    Image single;
    Image image;
    bool passed = expect(render(
                             device, scene.first,
                             [&](stratus::CommandList& commands) {
                                 recordParts(device, commands, scene, false);
                             },
                             single),
                         backend, "single list did not render");
    for (int frame = 0; frame < kPartFrames; ++frame) {
        passed &= expect(render(
                             device, scene.first,
                             [&](stratus::CommandList& commands) {
                                 recordParts(device, commands, scene, true);
                             },
                             image),
                         backend, "recorded parts did not render");
        passed &= expect(mismatches(single, image) == 0, backend,
                         "recorded parts differ from the single list");
    }
    passed &= expect(!device.record(1, [](stratus::CommandList&, uint32_t) {}), backend,
                     "recorded parts outside a frame");
    images.push_back(image);
    return passed;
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

    passed &= runStateScenes(device, backend, scene, images);
    passed &= runRasterScenes(device, backend, scene, images);
    passed &= runUniformScenes(device, backend, scene, images);
    passed &= runUpdateScene(device, backend, scene, images);
    passed &= runPartScene(device, backend, scene, images);

    device.waitIdle();
    return passed;
}

bool runBackend(stratus::Backend backend, const char* name, bool validation,
                std::vector<Image>& images) {
    const auto device = stratus::createDevice({.backend = backend, .validation = validation});
    return expect(device != nullptr, name, "could not create a device") &&
           runScenes(*device, name, images);
}

bool runProgramCache(stratus::Backend backend, const char* name, const std::vector<Image>& expected) {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() / (std::string("stratus_test_cache_") + name);
    std::filesystem::remove_all(directory);
    const std::string path = directory.string();
    bool passed = true;
    for (const char* pass : {"cold", "warm", "damaged"}) {
        if (std::string(pass) == "damaged" && std::filesystem::exists(directory)) {
            for (const auto& entry : std::filesystem::directory_iterator(directory)) {
                std::ofstream file(entry.path(), std::ios::binary | std::ios::in);
                file.seekp(-1, std::ios::end);
                file.put('!');
            }
        }
        const auto device =
            stratus::createDevice({.backend = backend, .cacheDirectory = path.c_str()});
        std::vector<Image> images;
        passed &= expect(device && runScenes(*device, name, images) &&
                             images.size() == expected.size(),
                         name, pass);
        for (size_t i = 0; passed && i < images.size(); ++i)
            passed &= expect(mismatches(expected[i], images[i]) <= kAllowedMismatches, name, pass);
    }
    std::filesystem::remove_all(directory);
    return passed;
}

struct Case {
    stratus::Backend backend;
    const char* name;
};

const std::vector<Case> kCases{
#if defined(__EMSCRIPTEN__)
    {stratus::Backend::WebGPU, "webgpu"},
#elif defined(__APPLE__)
    {stratus::Backend::Metal, "metal"},
#else
    {stratus::Backend::Vulkan, "vulkan"},
#endif
#if defined(STRATUS_HAS_OPENGL)
    {stratus::Backend::OpenGL, "opengl"},
#if !defined(_WIN32)
    {stratus::Backend::OpenGLES, "opengles"},
#endif
#endif
#if defined(STRATUS_HAS_D3D12)
    {stratus::Backend::D3D12, "d3d12"},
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
        else if (argument == "--slang")
            testing::g_useSlang = true;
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
        if (selected && (test.backend == stratus::Backend::OpenGL ||
                         test.backend == stratus::Backend::OpenGLES) &&
            !images.empty())
            ok &= runProgramCache(test.backend, test.name, images);
        stratus::logging::info("test", "%s: %s", test.name, ok ? "passed" : "failed");
        passed &= ok;
    }

    if (!matched) stratus::logging::error("test", "no backend called %s", only.c_str());
    const int result = passed && matched ? 0 : 1;
#if defined(__EMSCRIPTEN__)
    emscripten_force_exit(result);
#endif
    return result;
}
