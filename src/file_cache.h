#pragma once

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>

namespace stratus {

std::string cacheFileName(std::initializer_list<std::string_view> parts, const char* extension);
bool writeCacheFile(const std::filesystem::path& path, std::span<const std::byte> data);

} // namespace stratus
