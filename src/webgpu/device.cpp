#include "webgpu/device.h"
#include "stratus/log.h"

#include <emscripten/html5.h>

#include <algorithm>
#include <cstring>

namespace stratus::webgpu {
namespace {

constexpr uint32_t kRowAlignment = 256;

std::string text(WGPUStringView value) {
    if (!value.data) return {};
    return value.length == WGPU_STRLEN ? std::string(value.data)
                                       : std::string(value.data, value.length);
}

uint32_t alignUp(uint32_t value, uint32_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

} // namespace

std::unique_ptr<Device> WebGPUDevice::create(const DeviceDesc& desc) {
    std::unique_ptr<WebGPUDevice> device(new WebGPUDevice());
    if (!device->init(desc)) return nullptr;
    return device;
}

bool WebGPUDevice::wait(WGPUFuture future, uint64_t timeoutNanoseconds) {
    WGPUFutureWaitInfo info{future, false};
    return wgpuInstanceWaitAny(m_instance, 1, &info, timeoutNanoseconds) ==
               WGPUWaitStatus_Success &&
           info.completed;
}

bool WebGPUDevice::init(const DeviceDesc& desc) {
    const WGPUInstanceFeatureName timedWait = WGPUInstanceFeatureName_TimedWaitAny;
    WGPUInstanceDescriptor instance = WGPU_INSTANCE_DESCRIPTOR_INIT;
    instance.requiredFeatureCount = 1;
    instance.requiredFeatures = &timedWait;
    m_instance = wgpuCreateInstance(&instance);
    if (!m_instance) {
        logging::error("webgpu", "this browser has no WebGPU");
        return false;
    }

    WGPURequestAdapterOptions options = WGPU_REQUEST_ADAPTER_OPTIONS_INIT;
    options.powerPreference = WGPUPowerPreference_HighPerformance;
    WGPURequestAdapterCallbackInfo adapterInfo = WGPU_REQUEST_ADAPTER_CALLBACK_INFO_INIT;
    adapterInfo.mode = WGPUCallbackMode_WaitAnyOnly;
    adapterInfo.callback = [](WGPURequestAdapterStatus status, WGPUAdapter adapter, WGPUStringView,
                              void* out, void*) {
        if (status == WGPURequestAdapterStatus_Success) *static_cast<WGPUAdapter*>(out) = adapter;
    };
    adapterInfo.userdata1 = &m_adapter;
    if (!wait(wgpuInstanceRequestAdapter(m_instance, &options, adapterInfo)) || !m_adapter) {
        logging::error("webgpu", "no adapter");
        return false;
    }

    std::vector<WGPUFeatureName> features;
    const auto request = [&](WGPUFeatureName name) {
        if (!wgpuAdapterHasFeature(m_adapter, name)) return false;
        features.push_back(name);
        return true;
    };
    m_hasDepthClamp = request(WGPUFeatureName_DepthClipControl);
    m_hasDepth32Stencil = request(WGPUFeatureName_Depth32FloatStencil8);
    m_hasBc = request(WGPUFeatureName_TextureCompressionBC);
    m_hasAstc = request(WGPUFeatureName_TextureCompressionASTC);
    m_hasFloatFilter = request(WGPUFeatureName_Float32Filterable);

    WGPUDeviceDescriptor descriptor = WGPU_DEVICE_DESCRIPTOR_INIT;
    descriptor.requiredFeatureCount = features.size();
    descriptor.requiredFeatures = features.data();
    descriptor.uncapturedErrorCallbackInfo.callback = [](const WGPUDevice*, WGPUErrorType,
                                                         WGPUStringView message, void*, void*) {
        logging::error("webgpu", "%s", text(message).c_str());
    };
    descriptor.deviceLostCallbackInfo.mode = WGPUCallbackMode_AllowSpontaneous;
    descriptor.deviceLostCallbackInfo.callback = [](const WGPUDevice*, WGPUDeviceLostReason reason,
                                                    WGPUStringView, void* self, void*) {
        if (reason == WGPUDeviceLostReason_Unknown) static_cast<WebGPUDevice*>(self)->m_lost = true;
    };
    descriptor.deviceLostCallbackInfo.userdata1 = this;
    WGPURequestDeviceCallbackInfo deviceInfo = WGPU_REQUEST_DEVICE_CALLBACK_INFO_INIT;
    deviceInfo.mode = WGPUCallbackMode_WaitAnyOnly;
    deviceInfo.callback = [](WGPURequestDeviceStatus status, WGPUDevice device, WGPUStringView,
                             void* out, void*) {
        if (status == WGPURequestDeviceStatus_Success) *static_cast<WGPUDevice*>(out) = device;
    };
    deviceInfo.userdata1 = &m_device;
    if (!wait(wgpuAdapterRequestDevice(m_adapter, &descriptor, deviceInfo)) || !m_device) {
        logging::error("webgpu", "could not create a device");
        return false;
    }
    m_queue = wgpuDeviceGetQueue(m_device);

    WGPUAdapterInfo info = WGPU_ADAPTER_INFO_INIT;
    if (wgpuAdapterGetInfo(m_adapter, &info) == WGPUStatus_Success) {
        m_adapterName = text(info.vendor) + " " + text(info.architecture) + ", WebGPU";
        wgpuAdapterInfoFreeMembers(info);
    }

    WGPULimits limits = WGPU_LIMITS_INIT;
    wgpuDeviceGetLimits(m_device, &limits);
    m_limits.maxTextureSize = limits.maxTextureDimension2D;
    m_limits.maxCubeSize = limits.maxTextureDimension2D;
    m_limits.maxTextureLayers = limits.maxTextureArrayLayers;
    m_limits.maxUniformBytes = static_cast<uint32_t>(
        std::min<uint64_t>(limits.maxUniformBufferBindingSize, kMaxUniformBytes));
    m_limits.maxAnisotropy = 16.0f;
    m_limits.textureSlots =
        resolveSlots(desc.textureSlots, kMaxTextureSlots, limits.maxSampledTexturesPerShaderStage,
                     "texture", "webgpu");
    m_limits.storageTextureSlots = 0;

    if (desc.window.system != WindowSystem::None) {
        if (desc.window.system != WindowSystem::HtmlCanvas || !desc.window.window) {
            logging::error("webgpu", "the window has to be an HTML canvas selector");
            return false;
        }
        m_canvas = static_cast<const char*>(desc.window.window);
        WGPUEmscriptenSurfaceSourceCanvasHTMLSelector canvas =
            WGPU_EMSCRIPTEN_SURFACE_SOURCE_CANVAS_HTML_SELECTOR_INIT;
        canvas.selector = view(m_canvas.c_str());
        WGPUSurfaceDescriptor surface = WGPU_SURFACE_DESCRIPTOR_INIT;
        surface.nextInChain = &canvas.chain;
        m_surface = wgpuInstanceCreateSurface(m_instance, &surface);
        if (m_surface) {
            WGPUSurfaceCapabilities capabilities = WGPU_SURFACE_CAPABILITIES_INIT;
            wgpuSurfaceGetCapabilities(m_surface, m_adapter, &capabilities);
            if (capabilities.formatCount > 0) m_surfaceFormat = capabilities.formats[0];
            wgpuSurfaceCapabilitiesFreeMembers(capabilities);
        }
        if (!m_surface) {
            logging::error("webgpu", "could not use the canvas");
            return false;
        }
        m_headless = false;
        m_transparent = desc.transparent;
        m_nextWidth = desc.width;
        m_nextHeight = desc.height;
    }
    return createDefaultResources();
}

void WebGPUDevice::pushErrors() {
    wgpuDevicePushErrorScope(m_device, WGPUErrorFilter_Validation);
}

bool WebGPUDevice::popErrors(const char* what) {
    struct Result {
        const char* what;
        bool ok = true;
    } result{what};
    WGPUPopErrorScopeCallbackInfo info = WGPU_POP_ERROR_SCOPE_CALLBACK_INFO_INIT;
    info.mode = WGPUCallbackMode_WaitAnyOnly;
    info.callback = [](WGPUPopErrorScopeStatus, WGPUErrorType type, WGPUStringView message,
                       void* out, void*) {
        Result& result = *static_cast<Result*>(out);
        if (type == WGPUErrorType_NoError) return;
        result.ok = false;
        logging::error("webgpu", "%s: %s", result.what, text(message).c_str());
    };
    info.userdata1 = &result;
    return wait(wgpuDevicePopErrorScope(m_device, info)) && result.ok;
}

void WebGPUDevice::resize(uint32_t width, uint32_t height) {
    if (m_headless) return;
    m_nextWidth = width;
    m_nextHeight = height;
}

void WebGPUDevice::configureSurface() {
    emscripten_set_canvas_element_size(m_canvas.c_str(), static_cast<int>(m_width),
                                       static_cast<int>(m_height));
    WGPUSurfaceConfiguration config = WGPU_SURFACE_CONFIGURATION_INIT;
    config.device = m_device;
    config.format = m_surfaceFormat;
    config.usage = WGPUTextureUsage_RenderAttachment;
    config.width = m_width;
    config.height = m_height;
    config.alphaMode =
        m_transparent ? WGPUCompositeAlphaMode_Premultiplied : WGPUCompositeAlphaMode_Opaque;
    config.presentMode = WGPUPresentMode_Fifo;
    wgpuSurfaceConfigure(m_surface, &config);
    m_surfaceDirty = false;
}

WGPUTextureView WebGPUDevice::surfaceView() {
    if (m_surfaceView || m_headless) return m_surfaceView;
    WGPUSurfaceTexture current = WGPU_SURFACE_TEXTURE_INIT;
    wgpuSurfaceGetCurrentTexture(m_surface, &current);
    if (!current.texture) return nullptr;
    m_surfaceTexture = current.texture;
    m_surfaceView = wgpuTextureCreateView(m_surfaceTexture, nullptr);
    return m_surfaceView;
}

bool WebGPUDevice::record(uint32_t parts,
    const std::function<void(CommandList&, uint32_t)>& draw) {
    if (!m_encoder || m_pass) {
        logging::error("webgpu", "parts are recorded during a frame, outside a render pass");
        return false;
    }
    for (uint32_t part = 0; part < parts; ++part)
        draw(*this, part);
    return true;
}

CommandList* WebGPUDevice::beginFrame() {
    if (m_encoder) {
        logging::error("webgpu", "a frame is already being recorded");
        return nullptr;
    }
    if (m_lost) return nullptr;
    if (!m_headless) {
        if (m_width != m_nextWidth || m_height != m_nextHeight) {
            m_width = m_nextWidth;
            m_height = m_nextHeight;
            m_surfaceDirty = true;
        }
        if (m_width == 0 || m_height == 0) return nullptr;
        if (m_surfaceDirty) configureSurface();
    }
    m_encoder = wgpuDeviceCreateCommandEncoder(m_device, nullptr);
    ++m_frameSerial;
    m_transient.reset();
    m_pipeline = 0;
    m_boundTextures.fill(0);
    m_boundSamplers.fill(0);
    m_boundBuffers.fill({});
    m_boundUniforms.fill({});
    m_vertexBindings.fill({});
    m_indexBinding = {};
    m_constants.fill({});
    m_constantsDirty = true;
    return this;
}

bool WebGPUDevice::endFrame() {
    if (!m_encoder) return false;
    if (m_pass) endRenderPass();
    for (; m_groupsOutside > 0; --m_groupsOutside)
        wgpuCommandEncoderPopDebugGroup(m_encoder);
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(m_encoder, nullptr);
    wgpuQueueSubmit(m_queue, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(m_encoder);
    m_encoder = nullptr;
    if (m_surfaceView) {
        wgpuTextureViewRelease(m_surfaceView);
        wgpuTextureRelease(m_surfaceTexture);
        m_surfaceView = nullptr;
        m_surfaceTexture = nullptr;
    }
    for (auto& [id, pending] : m_readbacks)
        if (!pending.requested) requestMap(pending);
    return true;
}

void WebGPUDevice::waitIdle() {
    WGPUQueueWorkDoneCallbackInfo info = WGPU_QUEUE_WORK_DONE_CALLBACK_INFO_INIT;
    info.mode = WGPUCallbackMode_WaitAnyOnly;
    info.callback = [](WGPUQueueWorkDoneStatus, WGPUStringView, void*, void*) {};
    wait(wgpuQueueOnSubmittedWorkDone(m_queue, info));
}

bool WebGPUDevice::startReadback(WGPUCommandEncoder encoder, const Texture& texture,
                                 std::span<const Rect> areas, Readback& readback) {
    if (!resolveReadback(texture.shape, areas, "webgpu", readback.areas, readback.size))
        return false;
    const bool depth = isDepth(texture.shape.format);
    if (depth && texture.shape.format == TextureFormat::DepthStencil && !m_hasDepth32Stencil) {
        logging::error("webgpu", "this adapter cannot read a depth and stencil texture");
        return false;
    }
    readback.texelBytes = formatBlock(texture.shape.format).bytes;
    for (const Rect& area : readback.areas)
        readback.staged +=
            size_t{alignUp(area.width * readback.texelBytes, kRowAlignment)} * area.height;

    WGPUBufferDescriptor descriptor = WGPU_BUFFER_DESCRIPTOR_INIT;
    descriptor.size = readback.staged;
    descriptor.usage = WGPUBufferUsage_MapRead | WGPUBufferUsage_CopyDst;
    readback.buffer = wgpuDeviceCreateBuffer(m_device, &descriptor);

    uint64_t offset = 0;
    for (const Rect& area : readback.areas) {
        const uint32_t row = alignUp(area.width * readback.texelBytes, kRowAlignment);
        WGPUTexelCopyTextureInfo source = WGPU_TEXEL_COPY_TEXTURE_INFO_INIT;
        source.texture = texture.handle;
        source.aspect = depth ? WGPUTextureAspect_DepthOnly : WGPUTextureAspect_All;
        if (!depth)
            source.origin = {static_cast<uint32_t>(area.x), static_cast<uint32_t>(area.y), 0};
        WGPUTexelCopyBufferInfo target = WGPU_TEXEL_COPY_BUFFER_INFO_INIT;
        target.buffer = readback.buffer;
        target.layout = {offset, row, area.height};
        const WGPUExtent3D extent = depth
                                        ? WGPUExtent3D{texture.shape.width, texture.shape.height, 1}
                                        : WGPUExtent3D{area.width, area.height, 1};
        wgpuCommandEncoderCopyTextureToBuffer(encoder, &source, &target, &extent);
        offset += uint64_t{row} * area.height;
    }
    return true;
}

void WebGPUDevice::requestMap(Readback& readback) {
    readback.requested = true;
    readback.state = std::make_shared<int>(0);
    WGPUBufferMapCallbackInfo info = WGPU_BUFFER_MAP_CALLBACK_INFO_INIT;
    info.mode = WGPUCallbackMode_AllowSpontaneous;
    info.callback = [](WGPUMapAsyncStatus status, WGPUStringView, void* state, void*) {
        const std::unique_ptr<std::shared_ptr<int>> owner(
            static_cast<std::shared_ptr<int>*>(state));
        **owner = status == WGPUMapAsyncStatus_Success ? 1 : -1;
    };
    info.userdata1 = new std::shared_ptr<int>(readback.state);
    readback.future =
        wgpuBufferMapAsync(readback.buffer, WGPUMapMode_Read, 0, readback.staged, info);
}

bool WebGPUDevice::finishReadback(Readback& readback, std::span<std::byte> pixels) {
    const auto* staged = static_cast<const std::byte*>(
        wgpuBufferGetConstMappedRange(readback.buffer, 0, readback.staged));
    if (!staged) return false;
    size_t written = 0;
    size_t offset = 0;
    for (const Rect& area : readback.areas) {
        const size_t bytes = size_t{area.width} * readback.texelBytes;
        const size_t row = alignUp(static_cast<uint32_t>(bytes), kRowAlignment);
        for (uint32_t y = 0; y < area.height; ++y) {
            std::memcpy(pixels.data() + written, staged + offset, bytes);
            written += bytes;
            offset += row;
        }
    }
    return true;
}

bool WebGPUDevice::readTexture(TextureHandle texture, std::span<std::byte> pixels) {
    const auto found = m_textures.find(texture.id);
    if (m_encoder || found == m_textures.end() || !found->second.renderTarget) {
        logging::error("webgpu", "only render targets can be read, outside a frame");
        return false;
    }
    if (pixels.size() != levelBytes(found->second.shape, 0)) {
        logging::error("webgpu", "readback buffer size does not match the texture");
        return false;
    }
    Readback readback;
    WGPUCommandEncoder encoder = wgpuDeviceCreateCommandEncoder(m_device, nullptr);
    const bool started = startReadback(encoder, found->second, {}, readback);
    WGPUCommandBuffer commands = wgpuCommandEncoderFinish(encoder, nullptr);
    if (started) wgpuQueueSubmit(m_queue, 1, &commands);
    wgpuCommandBufferRelease(commands);
    wgpuCommandEncoderRelease(encoder);
    if (!started) return false;
    requestMap(readback);
    const bool ok =
        wait(readback.future) && *readback.state == 1 && finishReadback(readback, pixels);
    wgpuBufferDestroy(readback.buffer);
    wgpuBufferRelease(readback.buffer);
    return ok;
}

ReadbackHandle WebGPUDevice::readback(TextureHandle texture, std::span<const Rect> areas) {
    const auto found = m_textures.find(texture.id);
    if (!m_encoder || m_pass || found == m_textures.end() || !found->second.renderTarget) {
        logging::error("webgpu",
                       "a readback takes a render target, inside a frame and outside a pass");
        return {};
    }
    Readback pending;
    pending.serial = m_frameSerial;
    if (!startReadback(m_encoder, found->second, areas, pending)) return {};
    const uint32_t id = m_nextId++;
    m_readbacks.emplace(id, std::move(pending));
    return {id};
}

ReadbackStatus WebGPUDevice::collectReadback(ReadbackHandle readback, std::span<std::byte> pixels) {
    const auto found = m_readbacks.find(readback.id);
    if (found == m_readbacks.end() || pixels.size() != found->second.size) {
        logging::error("webgpu", "unknown readback, or its buffer has the wrong size");
        return ReadbackStatus::Failed;
    }
    Readback& pending = found->second;
    if (!pending.requested) return ReadbackStatus::Pending;
    if (*pending.state == 0) wait(pending.future, 0);
    if (*pending.state == 0) return ReadbackStatus::Pending;
    const bool ok = *pending.state == 1 && finishReadback(pending, pixels);
    destroy(readback);
    return ok ? ReadbackStatus::Ready : ReadbackStatus::Failed;
}

void WebGPUDevice::destroy(ReadbackHandle readback) {
    const auto found = m_readbacks.find(readback.id);
    if (found == m_readbacks.end()) return;
    wgpuBufferDestroy(found->second.buffer);
    wgpuBufferRelease(found->second.buffer);
    m_readbacks.erase(found);
}

MemoryStats WebGPUDevice::memoryStats() {
    MemoryStats stats;
    for (const auto& [id, buffer] : m_buffers)
        stats.bufferBytes += buffer.size;
    for (const auto& [id, texture] : m_textures)
        stats.textureBytes +=
            textureDataBytes(texture.shape, texture.shape.levels) * texture.shape.samples;
    return stats;
}

WebGPUDevice::~WebGPUDevice() {
    forgetBindGroups();
    for (auto& [id, pipeline] : m_pipelines)
        for (auto& [mask, variant] : pipeline.variants)
            releaseVariant(variant);
    for (auto& [id, texture] : m_textures)
        wgpuTextureDestroy(texture.handle);
    for (auto& [id, buffer] : m_buffers)
        wgpuBufferDestroy(buffer.handle);
    if (m_surface) wgpuSurfaceRelease(m_surface);
    if (m_queue) wgpuQueueRelease(m_queue);
    if (m_device) wgpuDeviceRelease(m_device);
    if (m_adapter) wgpuAdapterRelease(m_adapter);
    if (m_instance) wgpuInstanceRelease(m_instance);
}

} // namespace stratus::webgpu
