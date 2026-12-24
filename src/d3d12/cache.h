#pragma once

#include "stratus/stratus.h"

#include <d3dcommon.h>
#include <wrl/client.h>

#include <filesystem>
#include <string>

namespace stratus::d3d12 {

Microsoft::WRL::ComPtr<ID3DBlob> compile(const std::string& source, ShaderStage stage,
                                         const std::filesystem::path& cacheDirectory);

} // namespace stratus::d3d12
