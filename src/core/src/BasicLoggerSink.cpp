#include "cesium/omniverse/BasicLoggerSink.h"

#include <iostream>

namespace cesium::omniverse {

BasicLoggerSink::BasicLoggerSink(BasicLogLevel logLevel)
    : _logLevel(logLevel) {
    switch (logLevel) {
        case BasicLogLevel::VERBOSE:
            set_level(spdlog::level::trace);
            break;
        case BasicLogLevel::INFO:
            set_level(spdlog::level::info);
            break;
        case BasicLogLevel::WARN:
            set_level(spdlog::level::warn);
            break;
        case BasicLogLevel::ERROR:
            set_level(spdlog::level::err);
            break;
        case BasicLogLevel::FATAL:
            set_level(spdlog::level::critical);
            break;
        default:
            break;
    }
}

void BasicLoggerSink::sink_it_(const spdlog::details::log_msg& msg) {
    switch (_logLevel) {
        case BasicLogLevel::VERBOSE:
        case BasicLogLevel::INFO:
        case BasicLogLevel::WARN:
            std::cout << formatMessage(msg) << std::flush;
            break;
        case BasicLogLevel::ERROR:
        case BasicLogLevel::FATAL:
            std::cerr << formatMessage(msg) << std::flush;
            break;
        default:
            break;
    }

    std::cout << formatMessage(msg) << std::flush;
}

void BasicLoggerSink::flush_() {}

std::string BasicLoggerSink::formatMessage(const spdlog::details::log_msg& msg) {
    // Frustratingly, spdlog::formatter isn't thread safe. So even though our sink
    // itself doesn't need to be protected by a mutex, the formatter does.
    // See https://github.com/gabime/spdlog/issues/897
    std::scoped_lock<std::mutex> lock(_formatMutex);

    spdlog::memory_buf_t formatted;
    formatter_->format(msg, formatted);
    return fmt::to_string(formatted);
}
} // namespace cesium::omniverse
