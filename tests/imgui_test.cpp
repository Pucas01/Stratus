#include <stratus/imgui.h>
#include <stratus/log.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kSize = 256;
constexpr int kTolerance = 2;
constexpr int kFrames = 4;

using Pixel = std::array<int, 3>;

struct Scene {
    stratus::Device& device;
    stratus::imgui::Renderer& renderer;
    stratus::TextureHandle target;
    std::vector<std::byte> image = std::vector<std::byte>(size_t{kSize} * kSize * 4);

    template <typename Build> bool render(Build&& build) {
        ImGui::NewFrame();
        build();
        ImGui::Render();
        const ImDrawData& data = *ImGui::GetDrawData();
        stratus::CommandList* commands = device.beginFrame();
        if (!commands) return false;
        renderer.updateTextures(*commands, data);
        commands->beginRenderPass({.target = target, .clearColor = {0, 0, 0, 1}});
        renderer.draw(*commands, data);
        commands->endRenderPass();
        device.endFrame();
        return device.readTexture(target, image);
    }

    Pixel at(uint32_t x, uint32_t y) const {
        const size_t offset = (size_t{y} * kSize + x) * 4;
        return {std::to_integer<int>(image[offset]), std::to_integer<int>(image[offset + 1]),
                std::to_integer<int>(image[offset + 2])};
    }

    bool isColor(uint32_t x, uint32_t y, const Pixel& wanted) const {
        const Pixel pixel = at(x, y);
        for (size_t i = 0; i < pixel.size(); ++i)
            if (std::abs(pixel[i] - wanted[i]) > kTolerance) return false;
        return true;
    }

    int litPixels(uint32_t top, uint32_t bottom) const {
        int count = 0;
        for (uint32_t y = top; y < bottom; ++y)
            for (uint32_t x = 0; x < kSize; ++x)
                count += at(x, y)[0] > 128;
        return count;
    }
};

bool check(const char* backend, bool condition, const char* what) {
    if (!condition) stratus::logging::error("test", "%s: %s", backend, what);
    return condition;
}

bool runBackend(stratus::Backend backend, const char* name, bool validation) {
    const auto device = stratus::createDevice({.backend = backend, .validation = validation});
    if (!device) return check(name, false, "could not create a device");

    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = {kSize, kSize};
    io.DeltaTime = 1.0f / 60.0f;
    io.IniFilename = nullptr;

    bool passed = true;
    {
        const auto renderer = stratus::imgui::Renderer::create(
            *device, {.targetFormat = stratus::TextureFormat::RGBA8});
        if (!renderer) return check(name, false, "could not create the renderer");
        Scene scene{*device, *renderer,
                    device->createTexture({.width = kSize, .height = kSize, .renderTarget = true})};

        constexpr uint32_t kGreen = 0xFF00FF00;
        const auto user = device->createTexture(
            {.width = 1, .height = 1, .data = std::as_bytes(std::span(&kGreen, 1))});

        const auto shapes = [&] {
            ImDrawList* list = ImGui::GetForegroundDrawList();
            list->AddRectFilled({10, 10}, {60, 40}, IM_COL32(255, 0, 0, 255));
            list->AddImage(stratus::imgui::textureId(user), {100, 10}, {140, 40});
            list->PushClipRect({160, 10}, {180, 30});
            list->AddRectFilled({150, 0}, {250, 60}, IM_COL32(0, 0, 255, 255));
            list->PopClipRect();
            list->AddText({10, 100}, IM_COL32_WHITE, "Stratus");
        };
        for (int frame = 0; frame < kFrames; ++frame)
            passed &= check(name, scene.render(shapes), "could not render");

        passed &= check(name, scene.isColor(30, 25, {255, 0, 0}), "the rectangle is wrong");
        passed &= check(name, scene.isColor(30, 60, {0, 0, 0}), "the picture is flipped");
        passed &= check(name, scene.isColor(120, 25, {0, 255, 0}), "a user texture is wrong");
        passed &= check(name,
                        scene.isColor(170, 20, {0, 0, 255}) && scene.isColor(155, 20, {0, 0, 0}) &&
                            scene.isColor(170, 45, {0, 0, 0}),
                        "clipping is wrong");
        const int text = scene.litPixels(100, 120);
        passed &= check(name, text > 40, "text did not render");

        const auto more = [&] {
            ImGui::PushFont(nullptr, 40.0f);
            ImGui::GetForegroundDrawList()->AddText(ImGui::GetFont(), 40.0f, {10, 160},
                                                    IM_COL32_WHITE, "WQ@&%");
            ImGui::PopFont();
        };
        for (int frame = 0; frame < kFrames; ++frame)
            passed &= check(name, scene.render(more), "could not render");
        passed &= check(name, scene.litPixels(160, 205) > 300,
                        "glyphs added after the first frame are wrong");

        const auto window = [] {
            ImGui::SetNextWindowPos({0, 0});
            ImGui::SetNextWindowSize({kSize, kSize});
            ImGui::Begin("window");
            ImGui::Text("hello");
            ImGui::Button("button");
            ImGui::End();
        };
        for (int frame = 0; frame < kFrames; ++frame)
            passed &= check(name, scene.render(window), "could not render");
        passed &= check(name, !scene.isColor(128, 200, {0, 0, 0}), "a window did not render");

        device->destroy(user);
        device->destroy(scene.target);
    }
    ImGui::DestroyContext();
    device->waitIdle();
    return passed;
}

struct Case {
    stratus::Backend backend;
    const char* name;
};

const std::vector<Case> kCases{
#if defined(__APPLE__)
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
        else
            only = argument;
    }

    bool passed = true;
    bool matched = only.empty();
    for (const Case& test : kCases) {
        if (!only.empty() && only != test.name) continue;
        matched = true;
        const bool ok = runBackend(test.backend, test.name, validation);
        stratus::logging::info("test", "%s: %s", test.name, ok ? "passed" : "failed");
        passed &= ok;
    }

    if (!matched) stratus::logging::error("test", "no backend called %s", only.c_str());
    return passed && matched ? 0 : 1;
}
