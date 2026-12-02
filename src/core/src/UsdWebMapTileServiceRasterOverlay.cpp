#include "cesium/omniverse/UsdWebMapTileServiceRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdGeoreference.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumRasterOverlays/WebMapTileServiceRasterOverlay.h>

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

    std::string val;
    cesiumWebMapTileServiceRasterOverlay.GetTileMatrixSetIdAttr().Get(&val);
    return val;
}

std::string UsdWebMapTileServiceRasterOverlay::getStyle() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string val;
    cesiumWebMapTileServiceRasterOverlay.GetStyleAttr().Get(&val);
    return val;
}

std::string UsdWebMapTileServiceRasterOverlay::getFormat() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string val;
    cesiumWebMapTileServiceRasterOverlay.GetFormatAttr().Get(&val);
    return val;
}

int UsdWebMapTileServiceRasterOverlay::getMinimumZoomLevel() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 0;
    }

    int val;
    cesiumWebMapTileServiceRasterOverlay.GetMinimumZoomLevelAttr().Get(&val);
    return val;
}

int UsdWebMapTileServiceRasterOverlay::getMaximumZoomLevel() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 0;
    }

    int val;
    cesiumWebMapTileServiceRasterOverlay.GetMaximumZoomLevelAttr().Get(&val);
    return val;
}

bool UsdWebMapTileServiceRasterOverlay::getSpecifyZoomLevels() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool val;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyZoomLevelsAttr().Get(&val);
    return val;
}

bool UsdWebMapTileServiceRasterOverlay::getUseWebMercatorProjection() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool val;
    cesiumWebMapTileServiceRasterOverlay.GetUseWebMercatorProjectionAttr().Get(&val);
    return val;
}

bool UsdWebMapTileServiceRasterOverlay::getSpecifyTilingScheme() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool val;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyTilingSchemeAttr().Get(&val);
    return val;
}

double UsdWebMapTileServiceRasterOverlay::getNorth() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 90;
    }

    double val;
    cesiumWebMapTileServiceRasterOverlay.GetNorthAttr().Get(&val);
    return val;
}

double UsdWebMapTileServiceRasterOverlay::getSouth() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return -90;
    }

    double val;
    cesiumWebMapTileServiceRasterOverlay.GetSouthAttr().Get(&val);
    return val;
}

double UsdWebMapTileServiceRasterOverlay::getEast() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 180;
    }

    double val;
    cesiumWebMapTileServiceRasterOverlay.GetEastAttr().Get(&val);
    return val;
}

double UsdWebMapTileServiceRasterOverlay::getWest() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return -180;
    }

    double val;
    cesiumWebMapTileServiceRasterOverlay.GetWestAttr().Get(&val);
    return val;
}

bool UsdWebMapTileServiceRasterOverlay::getSpecifyTileMatrixSetLabels() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return false;
    }

    bool val;
    cesiumWebMapTileServiceRasterOverlay.GetSpecifyTileMatrixSetLabelsAttr().Get(&val);
    return val;
}

std::vector<std::string> UsdWebMapTileServiceRasterOverlay::getTileMatrixSetLabels() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return {};
    }

    std::string val;
    cesiumWebMapTileServiceRasterOverlay.GetTileMatrixSetLabelsAttr().Get(&val);
    std::vector<std::string> matrixSetLabels;

    size_t pos = 0;
    while ((pos = val.find(',')) != std::string::npos) {
        matrixSetLabels.push_back(val.substr(0, pos));
        val.erase(0, pos + 1);
    }
    matrixSetLabels.push_back(val);
    return matrixSetLabels;
}

std::string UsdWebMapTileServiceRasterOverlay::getTileMatrixSetLabelPrefix() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return "";
    }

    std::string val;
    cesiumWebMapTileServiceRasterOverlay.GetTileMatrixSetLabelPrefixAttr().Get(&val);
    return val;
}

int UsdWebMapTileServiceRasterOverlay::getRootTilesX() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 1;
    }

    int val;
    cesiumWebMapTileServiceRasterOverlay.GetRootTilesXAttr().Get(&val);
    return val;
}

int UsdWebMapTileServiceRasterOverlay::getRootTilesY() const {
    const auto cesiumWebMapTileServiceRasterOverlay =
        UsdUtil::getCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumWebMapTileServiceRasterOverlay)) {
        return 1;
    }

    int val;
    cesiumWebMapTileServiceRasterOverlay.GetRootTilesYAttr().Get(&val);
    return val;
}

} // namespace cesium::omniverse
