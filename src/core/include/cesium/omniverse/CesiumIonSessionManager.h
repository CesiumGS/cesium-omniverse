#pragma once

#include "cesium/omniverse/ISettings.h"

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>

namespace cesium::omniverse {

class CesiumIonSession;
class Context;

class CesiumIonSessionManager {
  public:
    CesiumIonSessionManager(
        const Context* pContext,
        std::function<std::vector<AccessToken>()>&& getAccessTokensCallback,
        std::function<void(const AccessToken&)>&& setAccessTokenCallback,
        std::function<void(const std::string&)>&& removeAccessTokenCallback,
        std::function<void(void)>&& connectionUpdatedCallback,
        std::function<void(void)>&& profileUpdatedCallback,
        std::function<void(void)>&& assetsUpdatedCallback,
        std::function<void(void)>&& tokensUpdatedCallback);
    ~CesiumIonSessionManager() = default;
    CesiumIonSessionManager(const CesiumIonSessionManager&) = delete;
    CesiumIonSessionManager& operator=(const CesiumIonSessionManager&) = delete;
    CesiumIonSessionManager(CesiumIonSessionManager&&) noexcept = delete;
    CesiumIonSessionManager& operator=(CesiumIonSessionManager&&) noexcept = delete;

    std::shared_ptr<CesiumIonSession>
    getOrCreateSession(const std::string& ionServerUrl, const std::string& ionServerApiUrl, int64_t applicationId);

  private:
    const Context* _pContext;
    std::function<std::vector<AccessToken>()> _getAccessTokensCallback;
    std::function<void(const AccessToken& accessToken)> _setAccessTokenCallback;
    std::function<void(const std::string&)> _removeAccessTokenCallback;
    std::function<void(void)> _connectionUpdatedCallback;
    std::function<void(void)> _profileUpdatedCallback;
    std::function<void(void)> _assetsUpdatedCallback;
    std::function<void(void)> _tokensUpdatedCallback;

    std::unordered_map<std::string, std::shared_ptr<CesiumIonSession>> _sessions;
};

} // namespace cesium::omniverse
