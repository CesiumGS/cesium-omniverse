#include "cesium/omniverse/OmniWebMapTileServiceRasterOverlay.h"

#include "cesium/omniverse/AssetRegistry.h"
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

OmniWebMapTileServiceRasterOverlay::OmniWebMapTileServiceRasterOverlay(
    UsdManager* pUsdManager,
    const pxr::SdfPath& path)
    : OmniRasterOverlay(pContext, pUsdManager, path) {}

std::string OmniWebMapTileServiceRasterOverlay::getUrl() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string url;
    cesiumWebMapTileServiceRasterOverlay.GetUrlAttr().Get(&url);
    return url;
}

std::string OmniWebMapTileServiceRasterOverlay::getLayer() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string layer;
    cesiumWebMapTileServiceRasterOverlay.GetLayerAttr().Get(&layer);
    return layer;
}

std::string OmniWebMapTileServiceRasterOverlay::getTileMatrixSetId() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string tileMatrixSetId;
    cesiumWebMapTileServiceRasterOverlay.GetTileMatrixSetIdAttr().Get(&tileMatrixSetId);
    return tileMatrixSetId;
}

std::string OmniWebMapTileServiceRasterOverlay::getStyle() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string style;
    cesiumWebMapTileServiceRasterOverlay.GetStyleAttr().Get(&style);
    return style;
}

std::string OmniWebMapTileServiceRasterOverlay::getFormat() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string format;
    cesiumWebMapTileServiceRasterOverlay.GetFormatAttr().Get(&format);
    return format;
}

int OmniWebMapTileServiceRasterOverlay::getMinimumZoomLevel() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 0;
    }

    int minimumZoomLevel;
    cesiumWebMapTileServiceRasterOverlay.GetMinimumZoomLevelAttr().Get(&minimumZoomLevel);
    return minimumZoomLevel;
}

int OmniWebMapTileServiceRasterOverlay::getMaximumZoomLevel() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 0;
    }

    int maximumZoomLevel;
    cesiumWebMapTileServiceRasterOverlay.GetMaximumZoomLevelAttr().Get(&maximumZoomLevel);
    return maximumZoomLevel;
}

bool OmniWebMapTileServiceRasterOverlay::getSpecifyZoomLevels() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool specifyZoomLevels;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyZoomLevelsAttr().Get(&specifyZoomLevels);
    return specifyZoomLevels;
}

bool OmniWebMapTileServiceRasterOverlay::getUseWebMercatorProjection() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool useWebMercatorProjection;
    cesiumWebMapTileServiceRasterOverlay.GetUseWebMercatorProjectionAttr().Get(&useWebMercatorProjection);
    return useWebMercatorProjection;
}

bool OmniWebMapTileServiceRasterOverlay::getSpecifyTilingScheme() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool specifyTilingScheme;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyTilingSchemeAttr().Get(&specifyTilingScheme);
    return specifyTilingScheme;
}

double OmniWebMapTileServiceRasterOverlay::getNorth() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 90;
    }

    double north;
    cesiumWebMapTileServiceRasterOverlay.GetNorthAttr().Get(&north);
    return north;
}

double OmniWebMapTileServiceRasterOverlay::getSouth() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return -90;
    }

    double south;
    cesiumWebMapTileServiceRasterOverlay.GetSouthAttr().Get(&south);
    return south;
}

double OmniWebMapTileServiceRasterOverlay::getEast() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 180;
    }

    double east;
    cesiumWebMapTileServiceRasterOverlay.GetEastAttr().Get(&east);
    return east;
}

double OmniWebMapTileServiceRasterOverlay::getWest() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return -180;
    }

    double west;
    cesiumWebMapTileServiceRasterOverlay.GetWestAttr().Get(&west);
    return west;
}

bool OmniWebMapTileServiceRasterOverlay::getSpecifyTileMatrixSetLabels() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool specifyTileMatrixSetLabels;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyTileMatrixSetLabelsAttr().Get(&specifyTileMatrixSetLabels);
    return specifyTileMatrixSetLabels;
}

std::vector<std::string> OmniWebMapTileServiceRasterOverlay::getTileMatrixSetLabels() const {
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

std::string OmniWebMapTileServiceRasterOverlay::getTileMatrixSetLabelPrefix() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string tileMatrixSetLabelPrefix;
    cesiumWebMapTileServiceRasterOverlay.GetTileMatrixSetLabelPrefixAttr().Get(&tileMatrixSetLabelPrefix);
    return tileMatrixSetLabelPrefix;
}

int OmniWebMapTileServiceRasterOverlay::getRootTilesX() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 1;
    }

    int rootTilesX;
    cesiumWebMapTileServiceRasterOverlay.GetRootTilesXAttr().Get(&rootTilesX);
    return rootTilesX;
}

int OmniWebMapTileServiceRasterOverlay::getRootTilesY() const {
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
