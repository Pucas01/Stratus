#include "d3d12/device.h"
#include "stratus/log.h"

#include <d3d12sdklayers.h>
#include <d3dcompiler.h>

#include <algorithm>

namespace stratus::d3d12 {
namespace {

constexpr std::array<std::byte, 16> kDefaultBytes{};
constexpr uint32_t kOpaqueWhite = 0xFFFFFFFF;
constexpr size_t kStagingChunkBytes = 4 * 1024 * 1024;
constexpr size_t kMaxFreeChunks = 8;
constexpr size_t kMaxPendingBytes = 64 * 1024 * 1024;
constexpr uint32_t kMaxPendingUploads = 512;

size_t alignUp(size_t value, size_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

constexpr const char* kBlitSource = R"(
cbuffer Area : register(b0) {
    float4 area;
    uint linearFilter;
};
Texture2DArray source : register(t0);
SamplerState linearClamp : register(s0);
SamplerState nearestClamp : register(s1);

struct Varyings {
    float2 uv : TEXCOORD0;
    float4 position : SV_Position;
};

Varyings blitVertex(uint index : SV_VertexID) {
    float2 corner = float2((index << 1) & 2, index & 2);
    Varyings output;
    output.position = float4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0);
    output.uv = area.xy + corner * area.zw;
    return output;
}

float4 blitFragment(Varyings input) : SV_Target0 {
    float3 uv = float3(input.uv, 0.0);
    if (linearFilter != 0) return source.SampleLevel(linearClamp, uv, 0.0);
    return source.SampleLevel(nearestClamp, uv, 0.0);
}
)";

ComPtr<ID3DBlob> compileBlit(const char* entry, const char* profile) {
    ComPtr<ID3DBlob> code;
    ComPtr<ID3DBlob> errors;
    const std::string_view source(kBlitSource);
    if (FAILED(D3DCompile(source.data(), source.size(), "blit", nullptr, nullptr, entry, profile,
                          D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors))) {
        logging::error("d3d12", "blit shader: %s",
                       errors ? static_cast<const char*>(errors->GetBufferPointer()) : "failed");
        return nullptr;
    }
    return code;
}

ComPtr<ID3D12RootSignature> createRootSignature(ID3D12Device* device,
                                                const D3D12_ROOT_SIGNATURE_DESC& desc) {
    ComPtr<ID3DBlob> blob;
    ComPtr<ID3DBlob> errors;
    if (FAILED(
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &errors))) {
        logging::error("d3d12", "root signature: %s",
                       errors ? static_cast<const char*>(errors->GetBufferPointer()) : "failed");
        return nullptr;
    }
    ComPtr<ID3D12RootSignature> signature;
    if (!check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                           IID_PPV_ARGS(&signature)),
               "CreateRootSignature"))
        return nullptr;
    return signature;
}

std::string narrow(const wchar_t* text) {
    const int length = WideCharToMultiByte(CP_UTF8, 0, text, -1, nullptr, 0, nullptr, nullptr);
    if (length <= 1) return {};
    std::string result(static_cast<size_t>(length), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, -1, result.data(), length, nullptr, nullptr);
    result.pop_back();
    return result;
}

} // namespace

bool check(HRESULT result, const char* what) {
    if (SUCCEEDED(result)) return true;
    logging::error("d3d12", "%s failed: 0x%08lx", what, static_cast<unsigned long>(result));
    return false;
}

void transition(ID3D12GraphicsCommandList* list, ID3D12Resource* resource,
                D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after, UINT subresource) {
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {resource, subresource, before, after};
    list->ResourceBarrier(1, &barrier);
}

std::unique_ptr<Device> D3D12Device::create(const DeviceDesc& desc) {
    std::unique_ptr<D3D12Device> device(new D3D12Device());
    if (!device->init(desc)) return nullptr;
    return device;
}

bool D3D12Device::init(const DeviceDesc& desc) {
    m_headless = desc.window.system == WindowSystem::None;
    if (!m_headless &&
        (desc.window.system != WindowSystem::Win32 || desc.window.window == nullptr)) {
        logging::error("d3d12", "the window has to be a Win32 HWND");
        return false;
    }
    m_validation = desc.validation;
    m_gpuTimings = desc.gpuTimings;
    if (desc.cacheDirectory)
        m_cacheDirectory =
            std::filesystem::path(reinterpret_cast<const char8_t*>(desc.cacheDirectory));

    UINT factoryFlags = 0;
    if (m_validation) {
        ComPtr<ID3D12Debug> debug;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
            debug->EnableDebugLayer();
            factoryFlags = DXGI_CREATE_FACTORY_DEBUG;
        } else {
            logging::info("d3d12", "the debug layer is not installed");
        }
    }
    if (!check(CreateDXGIFactory2(factoryFlags, IID_PPV_ARGS(&m_factory)), "CreateDXGIFactory2"))
        return false;

    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<IDXGIFactory6> preference;
    if (SUCCEEDED(m_factory.As(&preference)))
        preference->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                               IID_PPV_ARGS(&adapter));
    if (!adapter && !check(m_factory->EnumAdapters1(0, &adapter), "EnumAdapters1")) return false;
    DXGI_ADAPTER_DESC1 info{};
    if (SUCCEEDED(adapter->GetDesc1(&info))) m_adapterName = narrow(info.Description);
    adapter.As(&m_adapter);
    m_limits = {D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION, D3D12_REQ_TEXTURECUBE_DIMENSION,
                D3D12_REQ_TEXTURE2D_ARRAY_AXIS_DIMENSION, kMaxUniformBytes, 16.0f};

    if (!check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&m_device)),
               "D3D12CreateDevice"))
        return false;
    if (m_validation) m_device.As(&m_infoQueue);

    constexpr std::array<D3D_FEATURE_LEVEL, 3> kLevels{
        D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_12_0};
    D3D12_FEATURE_DATA_FEATURE_LEVELS levels{static_cast<UINT>(kLevels.size()), kLevels.data(),
                                             D3D_FEATURE_LEVEL_11_0};
    m_device->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &levels, sizeof(levels));
    const uint32_t views = levels.MaxSupportedFeatureLevel >= D3D_FEATURE_LEVEL_11_1
                               ? D3D12_UAV_SLOT_COUNT
                               : D3D12_PS_CS_UAV_REGISTER_COUNT;
    m_limits.textureSlots =
        resolveSlots(desc.textureSlots, kMaxTextureSlots,
                     D3D12_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT, "texture", "d3d12");
    m_limits.storageTextureSlots =
        resolveSlots(desc.storageTextureSlots, kMaxStorageTextureSlots, views - kMaxBufferSlots,
                     "storage texture", "d3d12");

    const D3D12_COMMAND_QUEUE_DESC queue{D3D12_COMMAND_LIST_TYPE_DIRECT, 0,
                                         D3D12_COMMAND_QUEUE_FLAG_NONE, 0};
    if (!check(m_device->CreateCommandQueue(&queue, IID_PPV_ARGS(&m_queue)),
               "CreateCommandQueue") ||
        !check(m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_frameFence)),
               "CreateFence") ||
        !check(m_device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m_uploadFence)),
               "CreateFence"))
        return false;
    m_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!m_event) return false;

    m_viewDescriptors.init(m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    m_samplerDescriptors.init(m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    m_rtvDescriptors.init(m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    m_dsvDescriptors.init(m_device.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    m_scratchRtv = m_rtvDescriptors.allocate();
    m_nullStorage = m_viewDescriptors.allocate();
    D3D12_UNORDERED_ACCESS_VIEW_DESC nothing{};
    nothing.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    nothing.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    m_device->CreateUnorderedAccessView(nullptr, nullptr, &nothing, m_nullStorage);

    for (Frame& frame : m_frames) {
        if (!check(m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                    IID_PPV_ARGS(&frame.allocator)),
                   "CreateCommandAllocator"))
            return false;
    }
    if (!check(m_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                           m_frames[0].allocator.Get(), nullptr,
                                           IID_PPV_ARGS(&m_list)),
               "CreateCommandList") ||
        !check(m_list->Close(), "Close"))
        return false;

    initMemory(16384, 2048);

    if (!createRootSignatures()) return false;
    if (!m_headless) {
        m_width = desc.width;
        m_height = desc.height;
        m_vsync = desc.vsync;
        if (!createSwapchain(desc.window.window)) return false;
    }
    return createTimers() && createDefaultResources();
}

bool D3D12Device::createRootSignatures() {
    D3D12_DESCRIPTOR_RANGE textures{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, m_limits.textureSlots, 0, 0,
                                    0};
    D3D12_DESCRIPTOR_RANGE samplers{D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER, kMaxSamplerSlots, 0, 1, 0};
    std::array<D3D12_ROOT_PARAMETER, kRootCount> parameters{};
    parameters[kTextureTableRoot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[kTextureTableRoot].DescriptorTable = {1, &textures};
    parameters[kSamplerTableRoot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    parameters[kSamplerTableRoot].DescriptorTable = {1, &samplers};
    for (uint32_t slot = 0; slot < kMaxUniformSlots; ++slot) {
        parameters[kUniformRoot + slot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
        parameters[kUniformRoot + slot].Descriptor = {slot, 3};
    }
    for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot) {
        parameters[kStorageRoot + slot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
        parameters[kStorageRoot + slot].Descriptor = {slot, 2};
    }
    parameters[kConstantRoot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    parameters[kConstantRoot].Constants = {0, 4, kMaxConstantBytes / sizeof(uint32_t)};
    parameters[kVertexInfoRoot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    parameters[kVertexInfoRoot].Constants = {0, 5, 2};
    m_rootSignature = createRootSignature(
        m_device.Get(), {kRootCount, parameters.data(), 0, nullptr,
                         D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT});

    D3D12_DESCRIPTOR_RANGE images{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, m_limits.storageTextureSlots,
                                  kMaxBufferSlots, 2, 0};
    std::array<D3D12_ROOT_PARAMETER, kComputeRootCount> compute{};
    std::copy_n(parameters.begin(), kConstantRoot + 1, compute.begin());
    for (uint32_t slot = 0; slot < kMaxBufferSlots; ++slot)
        compute[kStorageRoot + slot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    compute[kImageRoot].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    compute[kImageRoot].DescriptorTable = {1, &images};
    m_computeSignature =
        createRootSignature(m_device.Get(), {kComputeRootCount, compute.data(), 0, nullptr,
                                             D3D12_ROOT_SIGNATURE_FLAG_NONE});

    D3D12_DESCRIPTOR_RANGE source{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
    std::array<D3D12_ROOT_PARAMETER, 2> blit{};
    blit[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    blit[0].Constants = {0, 0, 5};
    blit[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    blit[1].DescriptorTable = {1, &source};
    std::array<D3D12_STATIC_SAMPLER_DESC, 2> filters{};
    for (UINT i = 0; i < filters.size(); ++i) {
        filters[i].Filter =
            i == 0 ? D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT : D3D12_FILTER_MIN_MAG_MIP_POINT;
        filters[i].AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        filters[i].AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        filters[i].AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        filters[i].ComparisonFunc = D3D12_COMPARISON_FUNC_ALWAYS;
        filters[i].MaxLOD = D3D12_FLOAT32_MAX;
        filters[i].ShaderRegister = i;
    }
    m_blitSignature =
        createRootSignature(m_device.Get(), {static_cast<UINT>(blit.size()), blit.data(),
                                             static_cast<UINT>(filters.size()), filters.data(),
                                             D3D12_ROOT_SIGNATURE_FLAG_NONE});

    m_blitVertex = compileBlit("blitVertex", "vs_5_1");
    m_blitFragment = compileBlit("blitFragment", "ps_5_1");
    return m_rootSignature && m_computeSignature && m_blitSignature && m_blitVertex &&
           m_blitFragment;
}

bool D3D12Device::createSwapchain(void* window) {
    ComPtr<IDXGIFactory5> factory;
    BOOL tearing = FALSE;
    if (SUCCEEDED(m_factory.As(&factory)) &&
        SUCCEEDED(factory->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tearing,
                                               sizeof(tearing))) &&
        tearing)
        m_swapFlags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;

    DXGI_SWAP_CHAIN_DESC1 desc{};
    desc.Width = std::max(m_width, 1u);
    desc.Height = std::max(m_height, 1u);
    desc.Format = kWindowFormat;
    desc.SampleDesc.Count = 1;
    desc.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    desc.BufferCount = kSwapBuffers;
    desc.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    desc.Flags = m_swapFlags;

    ComPtr<IDXGISwapChain1> swapchain;
    if (!check(m_factory->CreateSwapChainForHwnd(m_queue.Get(), static_cast<HWND>(window), &desc,
                                                 nullptr, nullptr, &swapchain),
               "CreateSwapChainForHwnd") ||
        !check(swapchain.As(&m_swapchain), "IDXGISwapChain3"))
        return false;
    m_swapWidth = desc.Width;
    m_swapHeight = desc.Height;
    for (D3D12_CPU_DESCRIPTOR_HANDLE& view : m_backViews)
        view = m_rtvDescriptors.allocate();
    return acquireBackBuffers();
}

bool D3D12Device::acquireBackBuffers() {
    for (UINT i = 0; i < kSwapBuffers; ++i) {
        if (!check(m_swapchain->GetBuffer(i, IID_PPV_ARGS(&m_backBuffers[i])), "GetBuffer"))
            return false;
        m_device->CreateRenderTargetView(m_backBuffers[i].Get(), nullptr, m_backViews[i]);
    }
    return true;
}

bool D3D12Device::createDefaultResources() {
    m_defaultTexture = createTexture(
        {.width = 1, .height = 1, .data = std::as_bytes(std::span(&kOpaqueWhite, 1))});
    m_defaultSampler = createSampler({});
    m_defaultBuffer = createBuffer({kDefaultBytes});
    const std::vector<std::byte> zeros(kMaxUniformBytes);
    m_defaultUniform = createBuffer({zeros, BufferUsage::Uniform});
    return m_defaultTexture && m_defaultSampler && m_defaultBuffer && m_defaultUniform;
}

D3D12Device::~D3D12Device() {
    if (m_recording) {
        m_list->Close();
        m_recording = false;
    }
    if (m_uploadFence && m_event) waitIdle();
    reportMessages();
    if (m_event) CloseHandle(m_event);
}

void D3D12Device::reportMessages() const {
    if (!m_infoQueue) return;
    const UINT64 count = m_infoQueue->GetNumStoredMessages();
    for (UINT64 i = 0; i < count; ++i) {
        SIZE_T size = 0;
        if (FAILED(m_infoQueue->GetMessage(i, nullptr, &size))) continue;
        std::vector<std::byte> storage(size);
        auto* message = reinterpret_cast<D3D12_MESSAGE*>(storage.data());
        if (FAILED(m_infoQueue->GetMessage(i, message, &size))) continue;
        if (message->Severity <= D3D12_MESSAGE_SEVERITY_ERROR)
            logging::error("d3d12", "%s", message->pDescription);
        else if (message->Severity == D3D12_MESSAGE_SEVERITY_WARNING)
            logging::warn("d3d12", "%s", message->pDescription);
    }
    m_infoQueue->ClearStoredMessages();
}

void D3D12Device::waitFor(ID3D12Fence* fence, uint64_t value) const {
    if (fence->GetCompletedValue() >= value) return;
    if (check(fence->SetEventOnCompletion(value, m_event), "SetEventOnCompletion"))
        WaitForSingleObject(m_event, INFINITE);
}

void D3D12Device::retire(IUnknown* object) {
    if (object) m_garbage.emplace_back(m_frameValue + 1, object);
}

void D3D12Device::collectGarbage() {
    const uint64_t frame = m_frameFence->GetCompletedValue();
    std::erase_if(m_garbage, [frame](const auto& entry) { return entry.first <= frame; });
    const uint64_t upload = m_uploadFence->GetCompletedValue();
    std::erase_if(m_submissions, [this, upload](Submission& entry) {
        if (entry.value > upload) return false;
        recycle(entry);
        return true;
    });
}

void D3D12Device::recycle(Submission& submission) {
    for (StagingChunk& chunk : submission.chunks) {
        if (m_freeChunks.size() >= kMaxFreeChunks) break;
        chunk.used = 0;
        m_freeChunks.push_back(std::move(chunk));
    }
    submission.chunks.clear();
}

bool D3D12Device::stage(Submission& submission, size_t size, StagingSlice& slice) {
    const bool shared = size <= kStagingChunkBytes;
    if (shared && !submission.chunks.empty()) {
        StagingChunk& chunk = submission.chunks.back();
        const size_t offset = alignUp(chunk.used, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        if (offset + size <= kStagingChunkBytes) {
            chunk.used = offset + size;
            submission.stagedBytes += size;
            slice = {chunk.buffer.Get(), chunk.mapped + offset, offset};
            return true;
        }
    }

    StagingChunk chunk;
    if (shared && !m_freeChunks.empty()) {
        chunk = std::move(m_freeChunks.back());
        m_freeChunks.pop_back();
    } else {
        chunk.buffer = allocate(D3D12_HEAP_TYPE_UPLOAD, shared ? kStagingChunkBytes : size,
                                D3D12_RESOURCE_STATE_GENERIC_READ);
        void* mapped = nullptr;
        if (!chunk.buffer || !check(chunk.buffer->Map(0, nullptr, &mapped), "Map")) return false;
        chunk.mapped = static_cast<std::byte*>(mapped);
    }
    chunk.used = size;
    submission.stagedBytes += size;
    slice = {chunk.buffer.Get(), chunk.mapped, 0};
    if (shared)
        submission.chunks.push_back(std::move(chunk));
    else
        submission.keep.emplace_back(chunk.buffer);
    return true;
}

bool D3D12Device::submitOnce(const std::function<bool(Submission&)>& record, bool wait) {
    const std::lock_guard lock(m_mutex);
    if (!m_pending) {
        collectGarbage();
        Submission submission;
        if (!check(m_device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                                    IID_PPV_ARGS(&submission.allocator)),
                   "CreateCommandAllocator") ||
            !check(m_device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                               submission.allocator.Get(), nullptr,
                                               IID_PPV_ARGS(&submission.list)),
                   "CreateCommandList"))
            return false;
        m_pending = std::move(submission);
    }
    if (!record(*m_pending)) {
        flushUploads(true);
        return false;
    }
    if (!wait && ++m_pending->count < kMaxPendingUploads &&
        m_pending->stagedBytes < kMaxPendingBytes)
        return true;
    return flushUploads(wait);
}

bool D3D12Device::flushUploads(bool wait) {
    const std::lock_guard lock(m_mutex);
    if (!m_pending) return true;
    Submission submission = std::move(*m_pending);
    m_pending.reset();
    if (!check(submission.list->Close(), "Close")) return false;
    ID3D12CommandList* lists[] = {submission.list.Get()};
    m_queue->ExecuteCommandLists(1, lists);
    submission.value = ++m_uploadValue;
    if (!check(m_queue->Signal(m_uploadFence.Get(), submission.value), "Signal")) return false;
    if (wait) waitFor(m_uploadFence.Get(), submission.value);
    m_submissions.push_back(std::move(submission));
    reportMessages();
    return true;
}

bool D3D12Device::isLost() const {
    return FAILED(m_device->GetDeviceRemovedReason());
}

void D3D12Device::waitIdle() {
    const std::lock_guard lock(m_mutex);
    flushUploads(false);
    if (!check(m_queue->Signal(m_uploadFence.Get(), ++m_uploadValue), "Signal")) return;
    waitFor(m_uploadFence.Get(), m_uploadValue);
    for (Submission& submission : m_submissions)
        recycle(submission);
    m_submissions.clear();
    if (!m_recording) m_garbage.clear();
}

void D3D12Device::resize(uint32_t width, uint32_t height) {
    const std::lock_guard lock(m_mutex);
    m_width = width;
    m_height = height;
}

void D3D12Device::setVsync(bool vsync) {
    const std::lock_guard lock(m_mutex);
    m_vsync = vsync;
}

} // namespace stratus::d3d12
