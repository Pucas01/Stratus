#include "metal/device.h"
#include "stratus/log.h"

#include <CoreGraphics/CoreGraphics.h>

namespace stratus::metal {
namespace {

constexpr std::array<std::byte, 16> kDefaultBytes{};
constexpr uint32_t kOpaqueWhite = 0xFFFFFFFF;

void setDefaultColorspace(CA::MetalLayer* layer) {
    if (layer->colorspace()) return;
    CGColorSpaceRef colorspace = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    layer->setColorspace(colorspace);
    CGColorSpaceRelease(colorspace);
}

} // namespace

bool check(const void* object, NS::Error* error, const char* what) {
    if (object) return true;
    logging::error("metal", "%s: %s", what,
                   error ? error->localizedDescription()->utf8String() : "failed");
    return false;
}

std::unique_ptr<Device> MetalDevice::create(const DeviceDesc& desc) {
    const AutoreleasePool pool;
    std::unique_ptr<MetalDevice> device(new MetalDevice());
    if (!device->init(desc)) return nullptr;
    return device;
}

bool MetalDevice::init(const DeviceDesc& desc) {
    m_headless = desc.window.system == WindowSystem::None;
    if (!m_headless &&
        (desc.window.system != WindowSystem::MetalLayer || desc.window.window == nullptr)) {
        logging::error("metal", "the window has to be a CAMetalLayer");
        return false;
    }

    m_device = own(MTL::CreateSystemDefaultDevice());
    if (!check(m_device.get(), nullptr, "there is no Metal device")) return false;
    m_adapterName = m_device->name()->utf8String();
    m_gpuTimings = desc.gpuTimings;
    const uint32_t side = m_device->supportsFamily(MTL::GPUFamilyApple3) ||
                                  m_device->supportsFamily(MTL::GPUFamilyMac2)
                              ? 16384
                              : 8192;
    m_limits = {side, side, 2048, kMaxUniformBytes, 16.0f};
    m_limits.textureSlots =
        resolveSlots(desc.textureSlots, kMaxTextureSlots, kMaxTextureSlots, "texture", "metal");
    m_queue = own(m_device->newCommandQueue());
    if (!check(m_queue.get(), nullptr, "newCommandQueue")) return false;

    if (!m_headless) {
        m_layer = keep(static_cast<CA::MetalLayer*>(desc.window.window));
        m_layer->setDevice(m_device.get());
        m_layer->setPixelFormat(kWindowFormat);
        m_layer->setFramebufferOnly(true);
        setDefaultColorspace(m_layer.get());
        m_width = desc.width;
        m_height = desc.height;
        setVsync(desc.vsync);
    }
    if (desc.validation)
        logging::info("metal", "set MTL_DEBUG_LAYER=1 to turn on Metal validation");

    return createBlitLibrary() && createDefaultResources();
}

bool MetalDevice::createDefaultResources() {
    m_defaultTexture = createTexture(
        {.width = 1, .height = 1, .data = std::as_bytes(std::span(&kOpaqueWhite, 1))});
    m_defaultSampler = createSampler({});
    m_defaultBuffer = createBuffer({kDefaultBytes});
    const std::vector<std::byte> zeros(kMaxUniformBytes);
    m_defaultUniform = createBuffer({zeros, BufferUsage::Uniform});
    return m_defaultTexture && m_defaultSampler && m_defaultBuffer && m_defaultUniform;
}

MetalDevice::~MetalDevice() {
    const AutoreleasePool pool;
    if (m_encoder) {
        m_encoder->endEncoding();
        m_encoder.reset();
    }
    if (m_queue) waitIdle();
}

void MetalDevice::waitIdle() {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    MTL::CommandBuffer* commands = m_queue->commandBuffer();
    commands->commit();
    commands->waitUntilCompleted();
}

void MetalDevice::resize(uint32_t width, uint32_t height) {
    const std::lock_guard lock(m_mutex);
    m_width = width;
    m_height = height;
}

void MetalDevice::setVsync([[maybe_unused]] bool vsync) {
#if TARGET_OS_OSX
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    if (m_layer) m_layer->setDisplaySyncEnabled(vsync);
#endif
}

} // namespace stratus::metal
