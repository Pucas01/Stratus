#pragma once

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace stratus {

std::string cacheFileName(std::initializer_list<std::string_view> parts, const char* extension);
std::vector<std::byte> readCache(const std::filesystem::path& directory, std::string_view name);
bool writeCache(const std::filesystem::path& directory, std::string_view name,
                std::span<const std::byte> data);

} // namespace stratus
