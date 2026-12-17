#pragma once

#include "cesium/omniverse/ILogger.h"

namespace cesium::omniverse {

enum class BasicLogLevel {
    VERBOSE,
    INFO,
    WARN,
    ERROR,
    FATAL,
};

class BasicLogger : public ILogger {
  public:
    BasicLogger();
};

} // namespace cesium::omniverse
