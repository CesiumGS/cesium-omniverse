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
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& baseUrl,
        int minimumLevel,
        int maximumLevel,
        int tileWidth,
        int tileHeight,
        const std::string& layers,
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
        int minimumLevel,
        int maximumLevel,
        int tileWidth,
        int tileHeight,
        const std::string& layers,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void reload() override;

  private:
    std::string _baseUrl;
    int _minimumLevel;
    int _maximumLevel;
    int _tileWidth;
    int _tileHeight;
    std::string _layers;

    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::WebMapServiceRasterOverlay> _pWebMapServiceRasterOverlay;
};
} // namespace cesium::omniverse
