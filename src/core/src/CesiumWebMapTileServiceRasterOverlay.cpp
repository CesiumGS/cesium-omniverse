#include "cesium/omniverse/CesiumWebMapTileServiceRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"

#include <CesiumRasterOverlays/WebMapTileServiceRasterOverlay.h>

#include <string>

namespace cesium::omniverse {

CesiumWebMapTileServiceRasterOverlay::CesiumWebMapTileServiceRasterOverlay(
    Context* pContext,
    const std::string& path,
    const std::string& name,
    const std::string& url,
    const CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions& wmtsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name)
    , _url(url)
    , _wmtsOptions(wmtsOptions)
    , _ellipsoid(ellipsoid) {
    reset(url, wmtsOptions, ellipsoid, rasterOverlayOptions);
}

const CesiumRasterOverlays::RasterOverlay& CesiumWebMapTileServiceRasterOverlay::getNativeRasterOverlay() const {
    return *_pWebMapTileServiceRasterOverlay;
}

CesiumRasterOverlays::RasterOverlay& CesiumWebMapTileServiceRasterOverlay::getNativeRasterOverlay() {
    return *_pWebMapTileServiceRasterOverlay;
}

void CesiumWebMapTileServiceRasterOverlay::reset(
    const std::string& url,
    const CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions& wmtsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    _url = url;
    _wmtsOptions = wmtsOptions;
    _ellipsoid = ellipsoid;

    auto options = rasterOverlayOptions;
    options.ktx2TranscodeTargets = GltfUtil::getKtx2TranscodeTargets(*_pContext);
    options.ellipsoid = ellipsoid;
    options.loadErrorCallback = [pContext =
                                     _pContext](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        pContext->getLogger()->error(error.message);
    };

    _pWebMapTileServiceRasterOverlay = new CesiumRasterOverlays::WebMapTileServiceRasterOverlay(
        _name, url, std::vector<CesiumAsync::IAssetAccessor::THeader>(), wmtsOptions, options);

    registerAsyncDestruction();
}

void CesiumWebMapTileServiceRasterOverlay::reload() {
    reset(_url, _wmtsOptions, _ellipsoid, _pWebMapTileServiceRasterOverlay->getOptions());
}

} // namespace cesium::omniverse
