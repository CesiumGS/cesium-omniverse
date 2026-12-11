#include "cesium/omniverse/OmniTileMapServiceRasterOverlay.h"

#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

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

OmniTileMapServiceRasterOverlay::OmniTileMapServiceRasterOverlay(
    UsdManager* pUsdManager,
    const pxr::SdfPath& path)
    : OmniRasterOverlay(pContext, pUsdManager, path) {}

std::string OmniTileMapServiceRasterOverlay::getUrl() const {
    const auto cesiumTileMapServiceRasterOverlay =
        UsdUtil::getCesiumTileMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileMapServiceRasterOverlay)) {
        return "";
    }

    std::string url;
    cesiumTileMapServiceRasterOverlay.GetUrlAttr().Get(&url);
    return url;
}

int OmniTileMapServiceRasterOverlay::getMinimumZoomLevel() const {
    const auto cesiumTileMapServiceRasterOverlay =
        UsdUtil::getCesiumTileMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileMapServiceRasterOverlay)) {
        return 0;
    }

    int minimumZoomLevel;
    cesiumTileMapServiceRasterOverlay.GetMinimumZoomLevelAttr().Get(&minimumZoomLevel);
    return minimumZoomLevel;
}

int OmniTileMapServiceRasterOverlay::getMaximumZoomLevel() const {
    const auto cesiumTileMapServiceRasterOverlay =
        UsdUtil::getCesiumTileMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileMapServiceRasterOverlay)) {
        return 10;
    }

    int maximumZoomLevel;
    cesiumTileMapServiceRasterOverlay.GetMaximumZoomLevelAttr().Get(&maximumZoomLevel);
    return maximumZoomLevel;
}

bool OmniTileMapServiceRasterOverlay::getSpecifyZoomLevels() const {
    const auto cesiumTileMapServiceRasterOverlay =
        UsdUtil::getCesiumTileMapServiceRasterOverlay(_pContext->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileMapServiceRasterOverlay)) {
        return false;
    }

    bool specifyZoomLevels;
    cesiumTileMapServiceRasterOverlay.GetSpecifyZoomLevelsAttr().Get(&specifyZoomLevels);
    return specifyZoomLevels;
}

} // namespace cesium::omniverse
