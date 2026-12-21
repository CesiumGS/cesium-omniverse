#pragma once

#include <CesiumAsync/ITaskProcessor.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/base/work/dispatcher.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

class UsdTaskProcessor final : public CesiumAsync::ITaskProcessor {
  public:
    UsdTaskProcessor() = default;
    ~UsdTaskProcessor() override = default;
    UsdTaskProcessor(const UsdTaskProcessor&) = delete;
    UsdTaskProcessor& operator=(const UsdTaskProcessor&) = delete;
    UsdTaskProcessor(UsdTaskProcessor&&) noexcept = delete;
    UsdTaskProcessor& operator=(UsdTaskProcessor&&) noexcept = delete;

    void startTask(std::function<void()> f) override;

  private:
    // TODO: should we being using something in Carbonite instead?
    pxr::WorkDispatcher _dispatcher;
};

} // namespace cesium::omniverse
