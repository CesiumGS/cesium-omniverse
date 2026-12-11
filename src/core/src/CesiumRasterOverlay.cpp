#include "cesium/omniverse/CesiumRasterOverlay.h"

#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/Context.h"

#include <CesiumRasterOverlays/RasterOverlay.h>
#include <CesiumUsdSchemas/rasterOverlay.h>

namespace cesium::omniverse {

CesiumRasterOverlay::CesiumRasterOverlay(const pxr::SdfPath& path, const std::string& name)
    : _path(path)
    , _name(name) {}

const pxr::SdfPath& CesiumRasterOverlay::getPath() const {
    return _path;
}

const std::string& CesiumRasterOverlay::getName() const {
    return _name;
}

void CesiumRasterOverlay::setShowCreditsOnScreen(bool showCreditsOnScreen, bool deferReload) {
    getNativeRasterOverlay().getOptions().showCreditsOnScreen = showCreditsOnScreen;

    if (!deferReload) {
        reload();
    }
}

} // namespace cesium::omniverse
