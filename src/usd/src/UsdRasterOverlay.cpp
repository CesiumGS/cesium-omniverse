#include "cesium/omniverse/UsdRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/RasterOverlaysInfo.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdTileset.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumIonClient/Token.h>
#include <CesiumRasterOverlays/RasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/rasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

UsdRasterOverlay::UsdRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path)
    : _pContext(pContext)
    , _pUsdManager(pUsdManager)
    , _path(path) {}

const pxr::SdfPath& UsdRasterOverlay::getPath() const {
    return _path;
}

bool UsdRasterOverlay::getShowCreditsOnScreen() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return false;
    }

    bool showCreditsOnScreen;
    cesiumRasterOverlay.GetShowCreditsOnScreenAttr().Get(&showCreditsOnScreen);

    return showCreditsOnScreen;
}

double UsdRasterOverlay::getAlpha() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 1.0;
    }

    float alpha;
    cesiumRasterOverlay.GetAlphaAttr().Get(&alpha);

    return static_cast<double>(alpha);
}

float UsdRasterOverlay::getMaximumScreenSpaceError() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 2.0f;
    }

    float value;
    cesiumRasterOverlay.GetMaximumScreenSpaceErrorAttr().Get(&value);

    return static_cast<float>(value);
}

int UsdRasterOverlay::getMaximumTextureSize() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 2048;
    }

    int value;
    cesiumRasterOverlay.GetMaximumTextureSizeAttr().Get(&value);

    return static_cast<int>(value);
}

int UsdRasterOverlay::getMaximumSimultaneousTileLoads() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 20;
    }

    int value;
    cesiumRasterOverlay.GetMaximumSimultaneousTileLoadsAttr().Get(&value);

    return static_cast<int>(value);
}

int UsdRasterOverlay::getSubTileCacheBytes() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 16777216;
    }

    int value;
    cesiumRasterOverlay.GetSubTileCacheBytesAttr().Get(&value);

    return static_cast<int>(value);
}

OverlayRenderMethod UsdRasterOverlay::getOverlayRenderMethod() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return OverlayRenderMethod::OVERLAY;
    }

    pxr::TfToken overlayRenderMethod;
    cesiumRasterOverlay.GetOverlayRenderMethodAttr().Get(&overlayRenderMethod);

    if (overlayRenderMethod == pxr::CesiumTokens->overlay) {
        return OverlayRenderMethod::OVERLAY;
    } else if (overlayRenderMethod == pxr::CesiumTokens->clip) {
        return OverlayRenderMethod::CLIPPING;
    }

    _pContext->getLogger()->warn("Invalid overlay render method encountered {}.", overlayRenderMethod.GetText());
    return OverlayRenderMethod::OVERLAY;
}

const CesiumGeospatial::Ellipsoid& UsdRasterOverlay::getEllipsoid() const {
    const auto& tilesets = _pUsdManager->getAssetRegistry().getTilesets();
    for (const auto& pTileset : tilesets) {
        if (CppUtil::contains(pTileset->getRasterOverlayPaths(), _path)) {
            // Just use the first tileset's ellipsoid
            return pTileset->getEllipsoid();
        }
    }

    return CesiumGeospatial::Ellipsoid::WGS84;
}

} // namespace cesium::omniverse
