#pragma once

#include "cesium/omniverse/UsdRasterOverlay.h"

#include <CesiumRasterOverlays/WebMapServiceRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

#include <string>

namespace cesium::omniverse {

class UsdWebMapServiceRasterOverlay final : public UsdRasterOverlay {
  public:
    UsdWebMapServiceRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdWebMapServiceRasterOverlay() override = default;
    UsdWebMapServiceRasterOverlay(const UsdWebMapServiceRasterOverlay&) = delete;
    UsdWebMapServiceRasterOverlay& operator=(const UsdWebMapServiceRasterOverlay&) = delete;
    UsdWebMapServiceRasterOverlay(UsdWebMapServiceRasterOverlay&&) noexcept = default;
    UsdWebMapServiceRasterOverlay& operator=(UsdWebMapServiceRasterOverlay&&) noexcept = default;

    [[nodiscard]] std::string getBaseUrl() const;
    [[nodiscard]] int getMinimumLevel() const;
    [[nodiscard]] int getMaximumLevel() const;
    [[nodiscard]] int getTileWidth() const;
    [[nodiscard]] int getTileHeight() const;
    [[nodiscard]] std::string getLayers() const;
};
} // namespace cesium::omniverse
