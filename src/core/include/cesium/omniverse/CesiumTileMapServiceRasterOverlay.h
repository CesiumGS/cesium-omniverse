#pragma once

#include "cesium/omniverse/CesiumRasterOverlay.h"

#include <CesiumRasterOverlays/TileMapServiceRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

#include <string>

namespace cesium::omniverse {

class CesiumTileMapServiceRasterOverlay final : public CesiumRasterOverlay {
  public:
    CesiumTileMapServiceRasterOverlay(
        Context* pContext,
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& url,
        const CesiumRasterOverlays::TileMapServiceRasterOverlayOptions& tmsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);
    ~CesiumTileMapServiceRasterOverlay() override = default;
    CesiumTileMapServiceRasterOverlay(const CesiumTileMapServiceRasterOverlay&) = delete;
    CesiumTileMapServiceRasterOverlay& operator=(const CesiumTileMapServiceRasterOverlay&) = delete;
    CesiumTileMapServiceRasterOverlay(CesiumTileMapServiceRasterOverlay&&) noexcept = default;
    CesiumTileMapServiceRasterOverlay& operator=(CesiumTileMapServiceRasterOverlay&&) noexcept = default;

    [[nodiscard]] const CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() const override;
    [[nodiscard]] CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() override;

    void reset(
        const std::string& url,
        const CesiumRasterOverlays::TileMapServiceRasterOverlayOptions& tmsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void reload() override;

  private:
    std::string _url;
    CesiumRasterOverlays::TileMapServiceRasterOverlayOptions _tmsOptions;
    CesiumGeospatial::Ellipsoid _ellipsoid;

    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::TileMapServiceRasterOverlay> _pTileMapServiceRasterOverlay;
};
} // namespace cesium::omniverse
