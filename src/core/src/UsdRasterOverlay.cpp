#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/OmniIonServer.h"
#include "cesium/omniverse/OmniRasterOverlay.h"
#include "cesium/omniverse/RasterOverlaysInfo.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumIonClient/Token.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/rasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

OmniRasterOverlay::OmniRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path)
    : _pContext(pContext)
    , _pUsdManager(pUsdManager)
    , _path(path) {}

const pxr::SdfPath& OmniRasterOverlay::getPath() const {
    return _path;
}

bool OmniRasterOverlay::getShowCreditsOnScreen() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return false;
    }

    bool showCreditsOnScreen;
    cesiumRasterOverlay.GetShowCreditsOnScreenAttr().Get(&showCreditsOnScreen);

    return showCreditsOnScreen;
}

double OmniRasterOverlay::getAlpha() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 1.0;
    }

    float alpha;
    cesiumRasterOverlay.GetAlphaAttr().Get(&alpha);

    return static_cast<double>(alpha);
}

float OmniRasterOverlay::getMaximumScreenSpaceError() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 2.0f;
    }

    float value;
    cesiumRasterOverlay.GetMaximumScreenSpaceErrorAttr().Get(&value);

    return static_cast<float>(value);
}

int OmniRasterOverlay::getMaximumTextureSize() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 2048;
    }

    int value;
    cesiumRasterOverlay.GetMaximumTextureSizeAttr().Get(&value);

    return static_cast<int>(value);
}

int OmniRasterOverlay::getMaximumSimultaneousTileLoads() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 20;
    }

    int value;
    cesiumRasterOverlay.GetMaximumSimultaneousTileLoadsAttr().Get(&value);

    return static_cast<int>(value);
}

int OmniRasterOverlay::getSubTileCacheBytes() const {
    const auto cesiumRasterOverlay = UsdUtil::getCesiumRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumRasterOverlay)) {
        return 16777216;
    }

    int value;
    cesiumRasterOverlay.GetSubTileCacheBytesAttr().Get(&value);

    return static_cast<int>(value);
}

OverlayRenderMethod OmniRasterOverlay::getOverlayRenderMethod() const {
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

} // namespace cesium::omniverse
