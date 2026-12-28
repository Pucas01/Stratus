#include "metal/device.h"
#include "stratus/log.h"

#include <CoreGraphics/CoreGraphics.h>

#include <atomic>
#include <thread>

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
    for (const uint32_t samples : {1u, 2u, 4u, 8u})
        if (m_device->supportsTextureSampleCount(samples)) m_sampleCounts |= samples;
    const uint32_t side = m_device->supportsFamily(MTL::GPUFamilyApple3) ||
                                  m_device->supportsFamily(MTL::GPUFamilyMac2)
                              ? 16384
                              : 8192;
    m_limits = {side, side, 2048, kMaxUniformBytes, 16.0f};
    m_limits.textureSlots =
        resolveSlots(desc.textureSlots, kMaxTextureSlots, kMaxTextureSlots, "texture", "metal");
    m_limits.storageTextureSlots =
        resolveSlots(desc.storageTextureSlots, kMaxStorageTextureSlots, kMaxStorageTextureSlots,
                     "storage texture", "metal");
    if (__builtin_available(macOS 11.0, iOS 14.0, *))
        m_limits.rayQuery = m_device->supportsRaytracing();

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
        m_layerDirty = true;
        setVsync(desc.vsync);
    }
    if (desc.validation)
        logging::info("metal", "set MTL_DEBUG_LAYER=1 to turn on Metal validation");

    initBinaryArchive(desc.cacheDirectory);
    if (m_gpuTimings) initTimers();

    if (!createBlitLibrary() || !createDefaultResources()) return false;
    if (m_limits.rayQuery && !createEmptyScene()) {
        logging::warn("metal", "ray query is unavailable on this device");
        m_limits.rayQuery = false;
    }
    return true;
}

void MetalDevice::initBinaryArchive(const char* cacheDirectory) {
    if (!cacheDirectory || !*cacheDirectory) return;
    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        std::error_code errorCode;
        m_archivePath = std::filesystem::absolute(
            std::filesystem::path(reinterpret_cast<const char8_t*>(cacheDirectory)) /
                "metal_pipelines.metallib",
            errorCode);
        if (errorCode) return;
        const auto desc = own(MTL::BinaryArchiveDescriptor::alloc()->init());
        const bool exists = std::filesystem::exists(m_archivePath, errorCode);
        if (exists) {
            const std::string utf8 = m_archivePath.string();
            desc->setUrl(NS::URL::fileURLWithPath(metalString(utf8.c_str())));
        }
        NS::Error* error = nullptr;
        m_binaryArchive = own(m_device->newBinaryArchive(desc.get(), &error));
        if (!m_binaryArchive && exists) {
            logging::warn("metal", "could not load the pipeline cache, starting a new one");
            desc->setUrl(nullptr);
            error = nullptr;
            m_binaryArchive = own(m_device->newBinaryArchive(desc.get(), &error));
        }
    }
}

void MetalDevice::saveBinaryArchive() {
    if (!m_binaryArchive || !m_archiveDirty || m_archivePath.empty()) return;
    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        static std::atomic<uint32_t> s_counter{0};
        std::error_code errorCode;
        std::filesystem::create_directories(m_archivePath.parent_path(), errorCode);
        std::filesystem::path partial = m_archivePath.parent_path() /
                                        (m_archivePath.stem().string() + "." +
                                         std::to_string(std::hash<std::thread::id>{}(
                                             std::this_thread::get_id())) +
                                         "." + std::to_string(s_counter++) + ".metallib");
        const std::string utf8 = partial.string();
        NS::Error* error = nullptr;
        if (m_binaryArchive->serializeToURL(NS::URL::fileURLWithPath(metalString(utf8.c_str())),
                                            &error)) {
            std::filesystem::rename(partial, m_archivePath, errorCode);
            if (!errorCode) {
                m_archiveDirty = false;
                return;
            }
        }
        logging::warn("metal", "could not write the pipeline cache: %s",
                      error ? error->localizedDescription()->utf8String()
                            : errorCode.message().c_str());
        std::filesystem::remove(partial, errorCode);
    }
}

void MetalDevice::initTimers() {
    if (__builtin_available(macOS 11.0, iOS 14.0, *)) {
        m_supportsStageTimers =
            m_device->supportsCounterSampling(MTL::CounterSamplingPointAtStageBoundary);
        m_supportsDrawTimers =
            m_device->supportsCounterSampling(MTL::CounterSamplingPointAtDrawBoundary);
        if (!m_supportsStageTimers) return;

        NS::Array* sets = m_device->counterSets();
        if (!sets) return;
        MTL::CounterSet* timestampSet = nullptr;
        for (NS::UInteger i = 0; i < sets->count(); ++i) {
            auto* set = static_cast<MTL::CounterSet*>(sets->object(i));
            if (set->name()->isEqualToString(MTL::CommonCounterSetTimestamp)) {
                timestampSet = set;
                break;
            }
        }
        if (!timestampSet) return;

        const auto desc = own(MTL::CounterSampleBufferDescriptor::alloc()->init());
        desc->setCounterSet(timestampSet);
        desc->setStorageMode(MTL::StorageModeShared);
        desc->setSampleCount(kTimerQueries);
        desc->setLabel(metalString("stratus.timers"));

        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            NS::Error* error = nullptr;
            m_counterBuffers[i] = own(m_device->newCounterSampleBuffer(desc.get(), &error));
            if (!m_counterBuffers[i]) {
                for (auto& buffer : m_counterBuffers) buffer.reset();
                return;
            }
        }
    }
}

bool MetalDevice::createDefaultResources() {
    m_defaultTexture = createTexture(
        {.width = 1, .height = 1, .data = std::as_bytes(std::span(&kOpaqueWhite, 1))});
    m_defaultStorageTexture = createTexture({.width = 1, .height = 1, .storage = true});
    m_defaultSampler = createSampler({});
    m_defaultBuffer = createBuffer({kDefaultBytes});
    const std::vector<std::byte> zeros(kMaxUniformBytes);
    m_defaultUniform = createBuffer({zeros, BufferUsage::Uniform});

    const auto makeBlitSampler = [&](MTL::SamplerMinMagFilter mode) {
        const auto info = own(MTL::SamplerDescriptor::alloc()->init());
        info->setMinFilter(mode);
        info->setMagFilter(mode);
        info->setSAddressMode(MTL::SamplerAddressModeClampToEdge);
        info->setTAddressMode(MTL::SamplerAddressModeClampToEdge);
        return own(m_device->newSamplerState(info.get()));
    };
    m_blitSamplerNearest = makeBlitSampler(MTL::SamplerMinMagFilterNearest);
    m_blitSamplerLinear = makeBlitSampler(MTL::SamplerMinMagFilterLinear);

    if (!m_defaultTexture || !m_defaultStorageTexture || !m_defaultSampler || !m_defaultBuffer ||
        !m_defaultUniform || !m_blitSamplerNearest || !m_blitSamplerLinear)
        return false;

    m_defaultTextureHandle = m_textures.find(m_defaultTexture.id)->handle.get();
    m_defaultStorageTextureHandle = m_textures.find(m_defaultStorageTexture.id)->handle.get();
    m_defaultSamplerHandle = m_samplers.find(m_defaultSampler.id)->get();
    m_defaultBufferHandle = m_buffers.find(m_defaultBuffer.id)->handle.get();
    m_defaultUniformHandle = m_buffers.find(m_defaultUniform.id)->handle.get();
    return true;
}

MetalDevice::~MetalDevice() {
    const AutoreleasePool pool;
    endActiveEncoders();
    if (m_encoder) {
        m_encoder->endEncoding();
        m_encoder.reset();
    }
    flushUploads(false);
    if (m_queue) waitIdle();
    saveBinaryArchive();
}

void MetalDevice::waitIdle() {
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    flushUploads(false);
    MTL::CommandBuffer* commands = m_queue->commandBuffer();
    commands->commit();
    commands->waitUntilCompleted();
    if (m_gpuTimings && !m_recording) {
        const uint32_t last = (m_frameIndex + kFramesInFlight - 1) % kFramesInFlight;
        m_timings.clear();
        resolveFrameTimers(last, m_submitted[last].get());
    }
}

void MetalDevice::resize(uint32_t width, uint32_t height) {
    const std::lock_guard lock(m_mutex);
    if (m_width == width && m_height == height) return;
    m_width = width;
    m_height = height;
    m_layerDirty = true;
}

void MetalDevice::setVsync([[maybe_unused]] bool vsync) {
#if TARGET_OS_OSX
    const std::lock_guard lock(m_mutex);
    const AutoreleasePool pool;
    if (m_layer) m_layer->setDisplaySyncEnabled(vsync);
#endif
}

} // namespace stratus::metal
