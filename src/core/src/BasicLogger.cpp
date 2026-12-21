#include "cesium/omniverse/BasicLogger.h"

#include "cesium/omniverse/BasicLoggerSink.h"

namespace cesium::omniverse {

BasicLogger::BasicLogger()
    : ILogger(
          std::string("cesium-omniverse"),
          spdlog::sinks_init_list{
              std::make_shared<BasicLoggerSink>(BasicLogLevel::VERBOSE),
          }) {}

} // namespace cesium::omniverse
