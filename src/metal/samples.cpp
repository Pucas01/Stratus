#include "metal/device.h"

#include <bit>

namespace stratus::metal {

uint32_t MetalDevice::sampleCounts() const {
    const AutoreleasePool pool;
    uint32_t supported = 0;
    for (const uint32_t samples : {1u, 2u, 4u, 8u})
        if (m_device->supportsTextureSampleCount(samples)) supported |= samples;
    return supported;
}

uint32_t MetalDevice::maxSamples() const {
    return std::bit_floor(sampleCounts());
}

bool MetalDevice::clearSamples(MTL::Texture* texture) {
    MTL::RenderPassDescriptor* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    MTL::RenderPassColorAttachmentDescriptor* color = pass->colorAttachments()->object(0);
    color->setTexture(texture);
    color->setLoadAction(MTL::LoadActionClear);
    color->setStoreAction(MTL::StoreActionStore);
    color->setClearColor(MTL::ClearColor::Make(0.0, 0.0, 0.0, 0.0));

    MTL::CommandBuffer* commands = m_queue->commandBuffer();
    MTL::RenderCommandEncoder* encoder = commands->renderCommandEncoder(pass);
    if (!check(encoder, nullptr, "renderCommandEncoder")) return false;
    encoder->endEncoding();
    commands->commit();
    return true;
}

MTL::Texture* MetalDevice::resolveSamples(Texture& texture) {
    if (texture.shape.samples == 1) return texture.handle.get();
    if (!texture.resolved) {
        const auto info = own(MTL::TextureDescriptor::alloc()->init());
        info->setPixelFormat(texture.handle->pixelFormat());
        info->setWidth(texture.shape.width);
        info->setHeight(texture.shape.height);
        info->setStorageMode(MTL::StorageModePrivate);
        info->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget);
        texture.resolved = own(m_device->newTexture(info.get()));
        if (!check(texture.resolved.get(), nullptr, "newTexture")) return nullptr;
    }

    MTL::RenderPassDescriptor* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    MTL::RenderPassColorAttachmentDescriptor* color = pass->colorAttachments()->object(0);
    color->setTexture(texture.handle.get());
    color->setResolveTexture(texture.resolved.get());
    color->setLoadAction(MTL::LoadActionLoad);
    color->setStoreAction(MTL::StoreActionStoreAndMultisampleResolve);
    MTL::RenderCommandEncoder* encoder = m_commands->renderCommandEncoder(pass);
    if (!check(encoder, nullptr, "renderCommandEncoder")) return nullptr;
    encoder->endEncoding();
    return texture.resolved.get();
}

} // namespace stratus::metal
