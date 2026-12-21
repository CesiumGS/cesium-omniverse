#include "cesium/omniverse/FilesystemUtil.h"

#include <cstdlib>
#include <filesystem>

#if defined(__linux__)
#include <pwd.h>
#include <sys/types.h>
#include <unistd.h>

#include <cerrno>
#endif

namespace cesium::omniverse::FilesystemUtil {

std::filesystem::path getUserHomeDirectory() {
    std::string homeDir;
#if defined(__linux__)
    if (char* cString = std::getenv("HOME")) {
        homeDir = cString;
    } else {
        passwd pwd;
        long bufsize = sysconf(_SC_GETPW_R_SIZE_MAX);
        if (bufsize == -1) {
            bufsize = 16384;
        }
        char* buf = new char[static_cast<size_t>(bufsize)];
        passwd* result = nullptr;
        int getResult = getpwuid_r(getuid(), &pwd, buf, static_cast<size_t>(bufsize), &result);
        if (getResult == 0) {
            homeDir = pwd.pw_dir;
        }
        delete[] buf;
    }
#elif defined(_WIN32)
    if (char* cString = std::getenv("USERPROFILE")) {
        homeDir = cString;
    }
#endif
    return homeDir;
}

std::filesystem::path getExecutableDirectory() {
#ifdef _WIN32
    uint32_t size = 1024;
    std::wstring buffer;
    buffer.resize(size);

    do {
        size = GetModuleFileNameW(nullptr, buffer.data(), size);
        uint32_t lastErrorCode = GetLastError();
        bool insufficientBuffer = lastErrorCode == ERROR_INSUFFICIENT_BUFFER;
        bool hasError = size == 0 || (lastErrorCode != 0 && !insufficientBuffer);

        if (hasError) {
            return Error::filesystem(ErrorReason::GET_EXECUTABLE_DIRECTORY_FAILURE).toUnexpected();
        } else if (insufficientBuffer) {
            size *= 2;
            buffer.resize(size);
        } else {
            buffer.resize(size - 1); // Removes null terminator
            std::filesystem::path path = buffer;
            std::filesystem::path directory = path.parent_path();
            return directory;
        }
    } while (true);
#elif defined(__linux__)
    size_t size = 1024;
    std::string buffer;
    buffer.resize(size);
    ssize_t sizeResult = readlink("/proc/self/exe", buffer.data(), size);
    if (sizeResult == -1) {
        return "";
    }
    size = static_cast<size_t>(sizeResult);
    buffer.resize(size);
    sizeResult = readlink("/proc/self/exe", buffer.data(), size);
    if (sizeResult == -1) {
        return "";
    }
    std::filesystem::path path = buffer;
    std::filesystem::path directory = path.parent_path();
    return directory;
#endif
}

} // namespace cesium::omniverse::FilesystemUtil
