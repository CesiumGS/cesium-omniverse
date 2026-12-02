#include "cesium/omniverse/UsdIonRasterOverlay.h"

#include "cesium/omniverse/IBroadcast.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdIonServer.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumAsync/IAssetResponse.h>
#include <CesiumIonClient/Token.h>
#include <CesiumRasterOverlays/IonRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/ionRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

UsdIonRasterOverlay::UsdIonRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path)
    : UsdRasterOverlay(pContext, pUsdManager, path) {}

int64_t UsdIonRasterOverlay::getIonAssetId() const {
    const auto cesiumIonRasterOverlay = UsdUtil::getCesiumIonRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumIonRasterOverlay)) {
        return 0;
    }

    int64_t ionAssetId;
    cesiumIonRasterOverlay.GetIonAssetIdAttr().Get(&ionAssetId);

    return ionAssetId;
}

CesiumIonClient::Token UsdIonRasterOverlay::getIonAccessToken() const {
    const auto cesiumIonRasterOverlay = UsdUtil::getCesiumIonRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumIonRasterOverlay)) {
        return {};
    }

    std::string ionAccessToken;
    cesiumIonRasterOverlay.GetIonAccessTokenAttr().Get(&ionAccessToken);

    if (!ionAccessToken.empty()) {
        CesiumIonClient::Token t;
        t.token = ionAccessToken;
        return t;
    }

    const auto ionServerPath = getResolvedIonServerPath();

    if (ionServerPath.IsEmpty()) {
        return {};
    }

    const auto pIonServer = _pUsdManager->getAssetRegistry().getIonServer(ionServerPath);

    if (!pIonServer) {
        return {};
    }

    return pIonServer->getToken();
}

std::string UsdIonRasterOverlay::getIonApiUrl() const {
    const auto ionServerPath = getResolvedIonServerPath();

    if (ionServerPath.IsEmpty()) {
        return {};
    }

    const auto pIonServer = _pUsdManager->getAssetRegistry().getIonServer(ionServerPath);

    if (!pIonServer) {
        return {};
    }

    return pIonServer->getIonServerApiUrl();
}

pxr::SdfPath UsdIonRasterOverlay::getResolvedIonServerPath() const {
    const auto cesiumIonRasterOverlay = UsdUtil::getCesiumIonRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumIonRasterOverlay)) {
        return {};
    }

    pxr::SdfPathVector targets;
    cesiumIonRasterOverlay.GetIonServerBindingRel().GetForwardedTargets(&targets);

    if (!targets.empty()) {
        return targets.front();
    }

    // Fall back to using the first ion server if there's no explicit binding
    const auto pIonServer = _pUsdManager->getAssetRegistry().getFirstIonServer();
    if (pIonServer) {
        return pIonServer->getPath();
    }

    return {};
}

} // namespace cesium::omniverse
