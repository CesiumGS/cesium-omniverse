#pragma once

#include "cesium/omniverse/CesiumRasterOverlay.h"

#include <CesiumRasterOverlays/WebMapTileServiceRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

#include <string>

namespace cesium::omniverse {

class CesiumWebMapTileServiceRasterOverlay final : public CesiumRasterOverlay {
  public:
    CesiumWebMapTileServiceRasterOverlay(
        Context* pContext,
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& url,
        const CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions& wmtsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);
    ~CesiumWebMapTileServiceRasterOverlay() override = default;
    CesiumWebMapTileServiceRasterOverlay(const CesiumWebMapTileServiceRasterOverlay&) = delete;
    CesiumWebMapTileServiceRasterOverlay& operator=(const CesiumWebMapTileServiceRasterOverlay&) = delete;
    CesiumWebMapTileServiceRasterOverlay(CesiumWebMapTileServiceRasterOverlay&&) noexcept = default;
    CesiumWebMapTileServiceRasterOverlay& operator=(CesiumWebMapTileServiceRasterOverlay&&) noexcept = default;

    [[nodiscard]] const CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() const override;
    [[nodiscard]] CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() override;

    void reset(
        const std::string& url,
        const CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions& wmtsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void reload() override;

  private:
    std::string _url;
    CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions _wmtsOptions;
    CesiumGeospatial::Ellipsoid _ellipsoid;

    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::WebMapTileServiceRasterOverlay>
        _pWebMapTileServiceRasterOverlay;
};
} // namespace cesium::omniverse
