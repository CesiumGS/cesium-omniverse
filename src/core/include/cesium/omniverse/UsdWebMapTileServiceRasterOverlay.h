#pragma once

#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdRasterOverlay.h"

#include <CesiumRasterOverlays/WebMapTileServiceRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

#include <string>

namespace cesium::omniverse {

class UsdWebMapTileServiceRasterOverlay final : public UsdRasterOverlay {
  public:
    UsdWebMapTileServiceRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdWebMapTileServiceRasterOverlay() override = default;
    UsdWebMapTileServiceRasterOverlay(const UsdWebMapTileServiceRasterOverlay&) = delete;
    UsdWebMapTileServiceRasterOverlay& operator=(const UsdWebMapTileServiceRasterOverlay&) = delete;
    UsdWebMapTileServiceRasterOverlay(UsdWebMapTileServiceRasterOverlay&&) noexcept = default;
    UsdWebMapTileServiceRasterOverlay& operator=(UsdWebMapTileServiceRasterOverlay&&) noexcept = default;

    [[nodiscard]] std::string getUrl() const;
    [[nodiscard]] std::string getLayer() const;
    [[nodiscard]] std::string getTileMatrixSetId() const;
    [[nodiscard]] std::string getStyle() const;
    [[nodiscard]] std::string getFormat() const;
    [[nodiscard]] int getMinimumZoomLevel() const;
    [[nodiscard]] int getMaximumZoomLevel() const;
    [[nodiscard]] bool getSpecifyZoomLevels() const;
    [[nodiscard]] bool getUseWebMercatorProjection() const;
    [[nodiscard]] bool getSpecifyTilingScheme() const;
    [[nodiscard]] double getNorth() const;
    [[nodiscard]] double getSouth() const;
    [[nodiscard]] double getEast() const;
    [[nodiscard]] double getWest() const;
    [[nodiscard]] bool getSpecifyTileMatrixSetLabels() const;
    [[nodiscard]] std::string getTileMatrixSetLabelPrefix() const;
    [[nodiscard]] std::vector<std::string> getTileMatrixSetLabels() const;
    [[nodiscard]] int getRootTilesX() const;
    [[nodiscard]] int getRootTilesY() const;
};
} // namespace cesium::omniverse
