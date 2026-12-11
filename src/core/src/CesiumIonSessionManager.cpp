#include "cesium/omniverse/CesiumIonSessionManager.h"

#include "cesium/omniverse/CesiumIonSession.h"
#include "cesium/omniverse/Context.h"

namespace cesium::omniverse {

CesiumIonSessionManager::CesiumIonSessionManager(
    const Context* pContext,
    std::function<std::vector<AccessToken>()>&& getAccessTokensCallback,
    std::function<void(const AccessToken&)>&& setAccessTokenCallback,
    std::function<void(const std::string&)>&& removeAccessTokenCallback,
    std::function<void(void)>&& connectionUpdatedCallback,
    std::function<void(void)>&& profileUpdatedCallback,
    std::function<void(void)>&& assetsUpdatedCallback,
    std::function<void(void)>&& tokensUpdatedCallback)
    : _pContext(pContext)
    , _getAccessTokensCallback(std::move(getAccessTokensCallback))
    , _setAccessTokenCallback(std::move(setAccessTokenCallback))
    , _removeAccessTokenCallback(std::move(removeAccessTokenCallback))
    , _connectionUpdatedCallback(std::move(connectionUpdatedCallback))
    , _profileUpdatedCallback(std::move(profileUpdatedCallback))
    , _assetsUpdatedCallback(std::move(assetsUpdatedCallback))
    , _tokensUpdatedCallback(std::move(tokensUpdatedCallback)) {}

std::shared_ptr<CesiumIonSession> CesiumIonSessionManager::getOrCreateSession(
    const std::string& ionServerUrl,
    const std::string& ionServerApiUrl,
    int64_t applicationId) {
    const auto key = ionServerUrl + ionServerApiUrl + std::to_string(applicationId);
    const auto foundIter = _sessions.find(key);
    if (foundIter != _sessions.end()) {
        return foundIter->second;
    }

    auto pSession = std::make_shared<CesiumIonSession>(
        _pContext->getAsyncSystem(),
        _pContext->getAssetAccessor(),
        ionServerUrl,
        ionServerApiUrl,
        applicationId,
        _getAccessTokensCallback,
        _setAccessTokenCallback,
        _removeAccessTokenCallback,
        _connectionUpdatedCallback,
        _profileUpdatedCallback,
        _assetsUpdatedCallback,
        _tokensUpdatedCallback);

    _sessions.emplace(key, pSession);

    return pSession;
}

} // namespace cesium::omniverse
