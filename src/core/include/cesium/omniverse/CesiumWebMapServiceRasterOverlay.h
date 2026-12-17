#pragma once

#include "cesium/omniverse/CesiumRasterOverlay.h"

#include <CesiumIonClient/Token.h>
#include <CesiumRasterOverlays/IonRasterOverlay.h>
#include <CesiumRasterOverlays/WebMapServiceRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

namespace cesium::omniverse {

class CesiumWebMapServiceRasterOverlay final : public CesiumRasterOverlay {
  public:
    CesiumWebMapServiceRasterOverlay(
        Context* pContext,
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& baseUrl,
        const CesiumRasterOverlays::WebMapServiceRasterOverlayOptions& wmsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);
    ~CesiumWebMapServiceRasterOverlay() override = default;
    CesiumWebMapServiceRasterOverlay(const CesiumWebMapServiceRasterOverlay&) = delete;
    CesiumWebMapServiceRasterOverlay& operator=(const CesiumWebMapServiceRasterOverlay&) = delete;
    CesiumWebMapServiceRasterOverlay(CesiumWebMapServiceRasterOverlay&&) noexcept = default;
    CesiumWebMapServiceRasterOverlay& operator=(CesiumWebMapServiceRasterOverlay&&) noexcept = default;

    [[nodiscard]] const CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() const override;
    [[nodiscard]] CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() override;

    void reset(
        const std::string& baseUrl,
        const CesiumRasterOverlays::WebMapServiceRasterOverlayOptions& wmsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void reload() override;

  private:
    std::string _baseUrl;
    CesiumRasterOverlays::WebMapServiceRasterOverlayOptions _wmsOptions;
    CesiumGeospatial::Ellipsoid _ellipsoid;

    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::WebMapServiceRasterOverlay> _pWebMapServiceRasterOverlay;
};
} // namespace cesium::omniverse
