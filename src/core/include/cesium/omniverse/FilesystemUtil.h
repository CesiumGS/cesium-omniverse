#pragma once

#include <filesystem>

namespace cesium::omniverse::FilesystemUtil {
std::filesystem::path getUserHomeDirectory();
std::filesystem::path getExecutableDirectory();
} // namespace cesium::omniverse::FilesystemUtil
