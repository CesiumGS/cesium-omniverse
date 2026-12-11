#include "cesium/omniverse/CesiumTileMapServiceRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/ILogger.h"

#include <CesiumRasterOverlays/TileMapServiceRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/tileMapServiceRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

CesiumTileMapServiceRasterOverlay::CesiumTileMapServiceRasterOverlay(
    const pxr::SdfPath& path,
    const std::string& name,
    const std::string& url,
    int minimumZoomLevel,
    int maximumZoomLevel,
    bool specifyZoomLevels,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name) {
    reset(url, minimumZoomLevel, maximumZoomLevel, specifyZoomLevels, rasterOverlayOptions);
}

const CesiumRasterOverlays::RasterOverlay& CesiumTileMapServiceRasterOverlay::getNativeRasterOverlay() const {
    return *_pTileMapServiceRasterOverlay;
}

CesiumRasterOverlays::RasterOverlay& CesiumTileMapServiceRasterOverlay::getNativeRasterOverlay() {
    return *_pTileMapServiceRasterOverlay;
}

void CesiumTileMapServiceRasterOverlay::reset(
    const std::string& url,
    int minimumZoomLevel,
    int maximumZoomLevel,
    bool specifyZoomLevels,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    _url = url;
    _minimumZoomLevel = minimumZoomLevel;
    _maximumZoomLevel = maximumZoomLevel;
    _specifyZoomLevels = specifyZoomLevels;

    auto options = rasterOverlayOptions;

    options.loadErrorCallback = [this](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        _pContext->getLogger()->error(error.message);
    };

    CesiumRasterOverlays::TileMapServiceRasterOverlayOptions tmsOptions;

    if (specifyZoomLevels) {
        tmsOptions.minimumLevel = minimumZoomLevel;
        tmsOptions.maximumLevel = maximumZoomLevel;
    }

    _pTileMapServiceRasterOverlay = new CesiumRasterOverlays::TileMapServiceRasterOverlay(
        _name, getUrl(), std::vector<CesiumAsync::IAssetAccessor::THeader>(), tmsOptions, options);
}

} // namespace cesium::omniverse
