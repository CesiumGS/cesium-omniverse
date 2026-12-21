#include "cesium/omniverse/UsdWebMapTileServiceRasterOverlay.h"

#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/webMapTileServiceRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <string>

namespace cesium::omniverse {

UsdWebMapTileServiceRasterOverlay::UsdWebMapTileServiceRasterOverlay(
    Context* pContext,
    UsdManager* pUsdManager,
    const pxr::SdfPath& path)
    : UsdRasterOverlay(pContext, pUsdManager, path) {}

std::string UsdWebMapTileServiceRasterOverlay::getUrl() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string url;
    cesiumWebMapTileServiceRasterOverlay.GetUrlAttr().Get(&url);
    return url;
}

std::string UsdWebMapTileServiceRasterOverlay::getLayer() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string layer;
    cesiumWebMapTileServiceRasterOverlay.GetLayerAttr().Get(&layer);
    return layer;
}

std::string UsdWebMapTileServiceRasterOverlay::getTileMatrixSetId() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string tileMatrixSetId;
    cesiumWebMapTileServiceRasterOverlay.GetTileMatrixSetIdAttr().Get(&tileMatrixSetId);
    return tileMatrixSetId;
}

std::string UsdWebMapTileServiceRasterOverlay::getStyle() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string style;
    cesiumWebMapTileServiceRasterOverlay.GetStyleAttr().Get(&style);
    return style;
}

std::string UsdWebMapTileServiceRasterOverlay::getFormat() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string format;
    cesiumWebMapTileServiceRasterOverlay.GetFormatAttr().Get(&format);
    return format;
}

int UsdWebMapTileServiceRasterOverlay::getMinimumZoomLevel() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 0;
    }

    int minimumZoomLevel;
    cesiumWebMapTileServiceRasterOverlay.GetMinimumZoomLevelAttr().Get(&minimumZoomLevel);
    return minimumZoomLevel;
}

int UsdWebMapTileServiceRasterOverlay::getMaximumZoomLevel() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 0;
    }

    int maximumZoomLevel;
    cesiumWebMapTileServiceRasterOverlay.GetMaximumZoomLevelAttr().Get(&maximumZoomLevel);
    return maximumZoomLevel;
}

bool UsdWebMapTileServiceRasterOverlay::getSpecifyZoomLevels() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool specifyZoomLevels;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyZoomLevelsAttr().Get(&specifyZoomLevels);
    return specifyZoomLevels;
}

bool UsdWebMapTileServiceRasterOverlay::getUseWebMercatorProjection() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool useWebMercatorProjection;
    cesiumWebMapTileServiceRasterOverlay.GetUseWebMercatorProjectionAttr().Get(&useWebMercatorProjection);
    return useWebMercatorProjection;
}

bool UsdWebMapTileServiceRasterOverlay::getSpecifyTilingScheme() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool specifyTilingScheme;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyTilingSchemeAttr().Get(&specifyTilingScheme);
    return specifyTilingScheme;
}

double UsdWebMapTileServiceRasterOverlay::getNorth() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 90;
    }

    double north;
    cesiumWebMapTileServiceRasterOverlay.GetNorthAttr().Get(&north);
    return north;
}

double UsdWebMapTileServiceRasterOverlay::getSouth() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return -90;
    }

    double south;
    cesiumWebMapTileServiceRasterOverlay.GetSouthAttr().Get(&south);
    return south;
}

double UsdWebMapTileServiceRasterOverlay::getEast() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 180;
    }

    double east;
    cesiumWebMapTileServiceRasterOverlay.GetEastAttr().Get(&east);
    return east;
}

double UsdWebMapTileServiceRasterOverlay::getWest() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return -180;
    }

    double west;
    cesiumWebMapTileServiceRasterOverlay.GetWestAttr().Get(&west);
    return west;
}

bool UsdWebMapTileServiceRasterOverlay::getSpecifyTileMatrixSetLabels() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool specifyTileMatrixSetLabels;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyTileMatrixSetLabelsAttr().Get(&specifyTileMatrixSetLabels);
    return specifyTileMatrixSetLabels;
}

std::vector<std::string> UsdWebMapTileServiceRasterOverlay::getTileMatrixSetLabels() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return {};
    }

    std::string tileMatrixSetLabelsStr;
    cesiumWebMapTileServiceRasterOverlay.GetTileMatrixSetLabelsAttr().Get(&tileMatrixSetLabelsStr);
    std::vector<std::string> tileMatrixSetLabels;

    size_t pos = 0;
    while ((pos = tileMatrixSetLabelsStr.find(',')) != std::string::npos) {
        tileMatrixSetLabels.push_back(tileMatrixSetLabelsStr.substr(0, pos));
        tileMatrixSetLabelsStr.erase(0, pos + 1);
    }
    tileMatrixSetLabels.push_back(tileMatrixSetLabelsStr);
    return tileMatrixSetLabels;
}

std::string UsdWebMapTileServiceRasterOverlay::getTileMatrixSetLabelPrefix() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string tileMatrixSetLabelPrefix;
    cesiumWebMapTileServiceRasterOverlay.GetTileMatrixSetLabelPrefixAttr().Get(&tileMatrixSetLabelPrefix);
    return tileMatrixSetLabelPrefix;
}

int UsdWebMapTileServiceRasterOverlay::getRootTilesX() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 1;
    }

    int rootTilesX;
    cesiumWebMapTileServiceRasterOverlay.GetRootTilesXAttr().Get(&rootTilesX);
    return rootTilesX;
}

int UsdWebMapTileServiceRasterOverlay::getRootTilesY() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 1;
    }

    int rootTilesY;
    cesiumWebMapTileServiceRasterOverlay.GetRootTilesYAttr().Get(&rootTilesY);
    return rootTilesY;
}

} // namespace cesium::omniverse
