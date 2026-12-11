#include "cesium/omniverse/OmniIonServer.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumIonClient/Token.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/ionServer.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

OmniIonServer::OmniIonServer(UsdManager* pUsdManager, const pxr::SdfPath& path)
    : _pUsdManager(pUsdManager)
    , _path(path) {}

const pxr::SdfPath& OmniIonServer::getPath() const {
    return _path;
}

std::string OmniIonServer::getIonServerUrl() const {
    const auto cesiumIonServer = UsdUtil::getCesiumIonServer(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumIonServer)) {
        return "";
    }

    std::string ionServerUrl;
    cesiumIonServer.GetIonServerUrlAttr().Get(&ionServerUrl);

    return ionServerUrl;
}

std::string OmniIonServer::getIonServerApiUrl() const {
    const auto cesiumIonServer = UsdUtil::getCesiumIonServer(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumIonServer)) {
        return "";
    }

    std::string ionServerApiUrl;
    cesiumIonServer.GetIonServerApiUrlAttr().Get(&ionServerApiUrl);

    return ionServerApiUrl;
}

int64_t OmniIonServer::getIonServerApplicationId() const {
    const auto cesiumIonServer = UsdUtil::getCesiumIonServer(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumIonServer)) {
        return 0;
    }

    int64_t ionServerApplicationId;
    cesiumIonServer.GetIonServerApplicationIdAttr().Get(&ionServerApplicationId);

    return ionServerApplicationId;
}

CesiumIonClient::Token OmniIonServer::getToken() const {
    const auto cesiumIonServer = UsdUtil::getCesiumIonServer(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumIonServer)) {
        return {};
    }

    std::string projectDefaultIonAccessToken;
    std::string projectDefaultIonAccessTokenId;

    cesiumIonServer.GetProjectDefaultIonAccessTokenAttr().Get(&projectDefaultIonAccessToken);
    cesiumIonServer.GetProjectDefaultIonAccessTokenIdAttr().Get(&projectDefaultIonAccessTokenId);

    CesiumIonClient::Token t;
    t.id = projectDefaultIonAccessTokenId;
    t.token = projectDefaultIonAccessToken;

    return t;
}

void OmniIonServer::setToken(const CesiumIonClient::Token& token) {
    const auto cesiumIonServer = UsdUtil::getCesiumIonServer(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumIonServer)) {
        return;
    }

    cesiumIonServer.GetProjectDefaultIonAccessTokenAttr().Set(token.token);
    cesiumIonServer.GetProjectDefaultIonAccessTokenIdAttr().Set(token.id);
}

} // namespace cesium::omniverse
