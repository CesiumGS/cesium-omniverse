#pragma once

#include "cesium/omniverse/BasicLogger.h"

#include <spdlog/details/null_mutex.h>
#include <spdlog/sinks/base_sink.h>

#include <mutex>
#include <string>

namespace cesium::omniverse {

class BasicLoggerSink final : public spdlog::sinks::base_sink<spdlog::details::null_mutex> {
  public:
    BasicLoggerSink(BasicLogLevel logLevel);

  protected:
    void sink_it_(const spdlog::details::log_msg& msg) override;

    void flush_() override;

  private:
    std::string formatMessage(const spdlog::details::log_msg& msg);

    std::mutex _formatMutex;
    BasicLogLevel _logLevel;
};

} // namespace cesium::omniverse
