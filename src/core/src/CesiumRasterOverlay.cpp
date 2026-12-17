#include "cesium/omniverse/CesiumRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/UsdAssetRegistry.h"

#include <CesiumRasterOverlays/RasterOverlay.h>
#include <CesiumUsdSchemas/rasterOverlay.h>

namespace cesium::omniverse {

CesiumRasterOverlay::CesiumRasterOverlay(Context* pContext, const pxr::SdfPath& path, const std::string& name)
    : _pContext(pContext)
    , _path(path)
    , _name(name) {}

const pxr::SdfPath& CesiumRasterOverlay::getPath() const {
    return _path;
}

const std::string& CesiumRasterOverlay::getName() const {
    return _name;
}

OverlayRenderMethod CesiumRasterOverlay::getOverlayRenderMethod() const {
    return _overlayRenderMethod;
}

double CesiumRasterOverlay::getAlpha() const {
    return _alpha;
}

void CesiumRasterOverlay::setOverlayRenderMethod(OverlayRenderMethod overlayRenderMethod) {
    _overlayRenderMethod = overlayRenderMethod;
}

void CesiumRasterOverlay::setAlpha(double alpha) {
    _alpha = alpha;
}

void CesiumRasterOverlay::setShowCreditsOnScreen(bool showCreditsOnScreen, bool deferReload) {
    getNativeRasterOverlay().getOptions().showCreditsOnScreen = showCreditsOnScreen;

    if (!deferReload) {
        reload();
    }
}

} // namespace cesium::omniverse
