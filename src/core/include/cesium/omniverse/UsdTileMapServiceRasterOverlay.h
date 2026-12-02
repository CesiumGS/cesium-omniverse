#pragma once

#include "cesium/omniverse/UsdRasterOverlay.h"

#include <CesiumRasterOverlays/TileMapServiceRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

#include <string>

namespace cesium::omniverse {

class UsdTileMapServiceRasterOverlay final : public UsdRasterOverlay {
  public:
    UsdTileMapServiceRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdTileMapServiceRasterOverlay() override = default;
    UsdTileMapServiceRasterOverlay(const UsdTileMapServiceRasterOverlay&) = delete;
    UsdTileMapServiceRasterOverlay& operator=(const UsdTileMapServiceRasterOverlay&) = delete;
    UsdTileMapServiceRasterOverlay(UsdTileMapServiceRasterOverlay&&) noexcept = default;
    UsdTileMapServiceRasterOverlay& operator=(UsdTileMapServiceRasterOverlay&&) noexcept = default;

    [[nodiscard]] std::string getUrl() const;
    [[nodiscard]] int getMinimumZoomLevel() const;
    [[nodiscard]] int getMaximumZoomLevel() const;
    [[nodiscard]] bool getSpecifyZoomLevels() const;
};
} // namespace cesium::omniverse
