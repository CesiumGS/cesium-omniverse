#include "cesium/omniverse/CesiumTileMapServiceRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"

#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumRasterOverlays/TileMapServiceRasterOverlay.h>

namespace cesium::omniverse {

CesiumTileMapServiceRasterOverlay::CesiumTileMapServiceRasterOverlay(
    Context* pContext,
    const std::string& path,
    const std::string& name,
    const std::string& url,
    const CesiumRasterOverlays::TileMapServiceRasterOverlayOptions& tmsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name)
    , _url(url)
    , _tmsOptions(tmsOptions)
    , _ellipsoid(ellipsoid) {
    reset(url, tmsOptions, ellipsoid, rasterOverlayOptions);
}

const CesiumRasterOverlays::RasterOverlay& CesiumTileMapServiceRasterOverlay::getNativeRasterOverlay() const {
    return *_pTileMapServiceRasterOverlay;
}

CesiumRasterOverlays::RasterOverlay& CesiumTileMapServiceRasterOverlay::getNativeRasterOverlay() {
    return *_pTileMapServiceRasterOverlay;
}

void CesiumTileMapServiceRasterOverlay::reset(
    const std::string& url,
    const CesiumRasterOverlays::TileMapServiceRasterOverlayOptions& tmsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    _url = url;
    _tmsOptions = tmsOptions;
    _ellipsoid = ellipsoid;

    auto options = rasterOverlayOptions;
    options.ktx2TranscodeTargets = GltfUtil::getKtx2TranscodeTargets(*_pContext);
    options.ellipsoid = ellipsoid;
    options.loadErrorCallback = [pContext =
                                     _pContext](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        pContext->getLogger()->error(error.message);
    };

    _pTileMapServiceRasterOverlay = new CesiumRasterOverlays::TileMapServiceRasterOverlay(
        _name, _url, std::vector<CesiumAsync::IAssetAccessor::THeader>(), tmsOptions, options);

    registerAsyncDestruction();
}

void CesiumTileMapServiceRasterOverlay::reload() {
    reset(_url, _tmsOptions, _ellipsoid, _pTileMapServiceRasterOverlay->getOptions());
}

} // namespace cesium::omniverse
