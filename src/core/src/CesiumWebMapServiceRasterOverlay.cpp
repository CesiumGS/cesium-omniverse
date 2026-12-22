#include "cesium/omniverse/CesiumWebMapServiceRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"

#include <CesiumRasterOverlays/WebMapServiceRasterOverlay.h>

namespace cesium::omniverse {

CesiumWebMapServiceRasterOverlay::CesiumWebMapServiceRasterOverlay(
    Context* pContext,
    const std::string& path,
    const std::string& name,
    const std::string& baseUrl,
    const CesiumRasterOverlays::WebMapServiceRasterOverlayOptions& wmsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name)
    , _baseUrl(baseUrl)
    , _wmsOptions(wmsOptions)
    , _ellipsoid(ellipsoid) {
    reset(baseUrl, wmsOptions, ellipsoid, rasterOverlayOptions);
}

const CesiumRasterOverlays::RasterOverlay& CesiumWebMapServiceRasterOverlay::getNativeRasterOverlay() const {
    return *_pWebMapServiceRasterOverlay;
}

CesiumRasterOverlays::RasterOverlay& CesiumWebMapServiceRasterOverlay::getNativeRasterOverlay() {
    return *_pWebMapServiceRasterOverlay;
}

void CesiumWebMapServiceRasterOverlay::reset(
    const std::string& baseUrl,
    const CesiumRasterOverlays::WebMapServiceRasterOverlayOptions& wmsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    _baseUrl = baseUrl;
    _wmsOptions = wmsOptions;
    _ellipsoid = ellipsoid;

    auto options = rasterOverlayOptions;
    options.ktx2TranscodeTargets = GltfUtil::getKtx2TranscodeTargets(*_pContext);
    options.ellipsoid = ellipsoid;
    options.loadErrorCallback = [pContext =
                                     _pContext](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        pContext->getLogger()->error(error.message);
    };

    _pWebMapServiceRasterOverlay = new CesiumRasterOverlays::WebMapServiceRasterOverlay(
        _name, baseUrl, std::vector<CesiumAsync::IAssetAccessor::THeader>(), wmsOptions, options);

    registerAsyncDestruction();
}

void CesiumWebMapServiceRasterOverlay::reload() {
    reset(_baseUrl, _wmsOptions, _ellipsoid, _pWebMapServiceRasterOverlay->getOptions());
}

} // namespace cesium::omniverse
