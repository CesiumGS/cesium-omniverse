#include "cesium/omniverse/CesiumRasterOverlay.h"

#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/FabricRasterOverlaysInfo.h"
#include "cesium/omniverse/GltfUtil.h"

#include <CesiumRasterOverlays/RasterOverlay.h>
#include <CesiumUsdSchemas/rasterOverlay.h>

namespace cesium::omniverse {

CesiumRasterOverlay::CesiumRasterOverlay(Context* pContext, const pxr::SdfPath& path)
    : _pContext(pContext)
    , _path(path) {}

const pxr::SdfPath& CesiumRasterOverlay::getPath() const {
    return _path;
}

void CesiumRasterOverlay::updateRasterOverlayOptionsFromUsd(
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) const {
    auto& options = getRasterOverlay()->getOptions();

    options.showCreditsOnScreen = rasterOverlayOptions.showCreditsOnScreen;
    options.maximumScreenSpaceError = rasterOverlayOptions.maximumScreenSpaceError;
    options.maximumTextureSize = rasterOverlayOptions.maximumTextureSize;
    options.maximumSimultaneousTileLoads = rasterOverlayOptions.maximumSimultaneousTileLoads;
    options.subTileCacheBytes = rasterOverlayOptions.subTileCacheBytes;
}

} // namespace cesium::omniverse
