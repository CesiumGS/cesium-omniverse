#include "cesium/omniverse/BasicLogger.h"

#include "cesium/omniverse/BasicLoggerSink.h"

namespace cesium::omniverse {

BasicLogger::BasicLogger()
    : ILogger(
          std::string("cesium-omniverse"),
          spdlog::sinks_init_list{
              std::make_shared<BasicLoggerSink>(BasicLogLevel::VERBOSE),
              std::make_shared<BasicLoggerSink>(BasicLogLevel::INFO),
              std::make_shared<BasicLoggerSink>(BasicLogLevel::WARN),
              std::make_shared<BasicLoggerSink>(BasicLogLevel::ERROR),
              std::make_shared<BasicLoggerSink>(BasicLogLevel::FATAL),
          }) {}

} // namespace cesium::omniverse
