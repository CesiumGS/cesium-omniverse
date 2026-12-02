#include "cesium/omniverse/UsdWebMapServiceRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdGeoreference.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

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

UsdWebMapServiceRasterOverlay::UsdWebMapServiceRasterOverlay(
    Context* pContext,
    UsdManager* pUsdManager,
    const pxr::SdfPath& path)
    : UsdRasterOverlay(pContext, pUsdManager, path) {}

std::string UsdWebMapServiceRasterOverlay::getBaseUrl() const {
    const auto cesiumWebMapServiceRasterOverlay =
        UsdUtil::getCesiumWebMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapServiceRasterOverlay)) {
        return "";
    }

    std::string baseUrl;
    cesiumWebMapServiceRasterOverlay.GetBaseUrlAttr().Get(&baseUrl);
    return baseUrl;
}

int UsdWebMapServiceRasterOverlay::getMinimumLevel() const {
    const auto cesiumWebMapServiceRasterOverlay =
        UsdUtil::getCesiumWebMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapServiceRasterOverlay)) {
        return 0;
    }

    int minimumLevel;
    cesiumWebMapServiceRasterOverlay.GetMinimumLevelAttr().Get(&minimumLevel);
    return minimumLevel;
}

int UsdWebMapServiceRasterOverlay::getMaximumLevel() const {
    const auto cesiumWebMapServiceRasterOverlay =
        UsdUtil::getCesiumWebMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapServiceRasterOverlay)) {
        return 14;
    }

    int maximumLevel;
    cesiumWebMapServiceRasterOverlay.GetMaximumLevelAttr().Get(&maximumLevel);
    return maximumLevel;
}

int UsdWebMapServiceRasterOverlay::getTileWidth() const {
    const auto cesiumWebMapServiceRasterOverlay =
        UsdUtil::getCesiumWebMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapServiceRasterOverlay)) {
        return 256;
    }

    int tileWidth;
    cesiumWebMapServiceRasterOverlay.GetTileWidthAttr().Get(&tileWidth);
    return tileWidth;
}

int UsdWebMapServiceRasterOverlay::getTileHeight() const {
    const auto cesiumWebMapServiceRasterOverlay =
        UsdUtil::getCesiumWebMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapServiceRasterOverlay)) {
        return 256;
    }

    int tileHeight;
    cesiumWebMapServiceRasterOverlay.GetTileHeightAttr().Get(&tileHeight);
    return tileHeight;
}

std::string UsdWebMapServiceRasterOverlay::getLayers() const {
    const auto cesiumWebMapServiceRasterOverlay =
        UsdUtil::getCesiumWebMapServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapServiceRasterOverlay)) {
        return "1";
    }

    std::string layers;
    cesiumWebMapServiceRasterOverlay.GetLayersAttr().Get(&layers);
    return layers;
}

} // namespace cesium::omniverse
