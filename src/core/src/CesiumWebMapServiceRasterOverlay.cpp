#include "cesium/omniverse/CesiumWebMapServiceRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/ILogger.h"

#include <CesiumRasterOverlays/WebMapServiceRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/webMapServiceRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

CesiumWebMapServiceRasterOverlay::CesiumWebMapServiceRasterOverlay(
    const pxr::SdfPath& path,
    const std::string& name,
    const std::string& baseUrl,
    int minimumLevel,
    int maximumLevel,
    int tileWidth,
    int tileHeight,
    const std::string& layers,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(path, name) {
    reset(baseUrl, minimumLevel, maximumLevel, tileWidth, tileHeight, layers, rasterOverlayOptions);
}

const CesiumRasterOverlays::RasterOverlay& CesiumWebMapServiceRasterOverlay::getNativeRasterOverlay() const {
    return *_pWebMapServiceRasterOverlay;
}

CesiumRasterOverlays::RasterOverlay& CesiumWebMapServiceRasterOverlay::getNativeRasterOverlay() {
    return *_pWebMapServiceRasterOverlay;
}

void CesiumWebMapServiceRasterOverlay::reset(
    const std::string& baseUrl,
    int minimumLevel,
    int maximumLevel,
    int tileWidth,
    int tileHeight,
    const std::string& layers,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    _baseUrl = baseUrl;
    _minimumLevel = minimumLevel;
    _maximumLevel = maximumLevel;
    _tileWidth = tileWidth;
    _tileHeight = tileHeight;
    _layers = layers;

    auto options = rasterOverlayOptions;

    options.loadErrorCallback = [this](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        _pContext->getLogger()->error(error.message);
    };

    CesiumRasterOverlays::WebMapServiceRasterOverlayOptions wmsOptions;
    wmsOptions.minimumLevel = minimumLevel;
    wmsOptions.maximumLevel = maximumLevel;
    wmsOptions.tileWidth = tileWidth;
    wmsOptions.tileHeight = tileHeight;
    wmsOptions.layers = layers;

    _pWebMapServiceRasterOverlay = new CesiumRasterOverlays::WebMapServiceRasterOverlay(
        _name, baseUrl, std::vector<CesiumAsync::IAssetAccessor::THeader>(), wmsOptions, options);
}

void CesiumWebMapServiceRasterOverlay::reload() {
    reset(
        _baseUrl,
        _minimumLevel,
        _maximumLevel,
        _tileWidth,
        _tileHeight,
        _layers,
        _pWebMapServiceRasterOverlay->getOptions());
}

} // namespace cesium::omniverse
