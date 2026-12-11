#pragma once

#include "cesium/omniverse/ISettings.h"

#include <CesiumAsync/AsyncSystem.h>
#include <CesiumAsync/SharedFuture.h>
#include <CesiumIonClient/ApplicationData.h>
#include <CesiumIonClient/Connection.h>

#include <memory>
#include <optional>
#include <vector>

namespace CesiumAsync {
class IAssetAccessor;
}

namespace cesium::omniverse {

class CesiumIonSession {
  public:
    CesiumIonSession(
        const CesiumAsync::AsyncSystem& asyncSystem,
        const std::shared_ptr<CesiumAsync::IAssetAccessor>& pAssetAccessor,
        const std::string& ionServerUrl,
        const std::string& ionApiUrl,
        int64_t ionApplicationId,
        const std::function<std::vector<AccessToken>()>& getAccessTokensCallback,
        const std::function<void(const AccessToken&)>& setAccessTokenCallback,
        const std::function<void(const std::string&)>& removeAccessTokenCallback,
        const std::function<void(void)>& connectionUpdatedCallback,
        const std::function<void(void)>& profileUpdatedCallback,
        const std::function<void(void)>& assetsUpdatedCallback,
        const std::function<void(void)>& tokensUpdatedCallback);
    ~CesiumIonSession() = default;
    CesiumIonSession(const CesiumIonSession&) = delete;
    CesiumIonSession& operator=(const CesiumIonSession&) = delete;
    CesiumIonSession(CesiumIonSession&&) noexcept = default;
    CesiumIonSession& operator=(CesiumIonSession&&) noexcept = default;

    [[nodiscard]] std::shared_ptr<CesiumAsync::IAssetAccessor> getAssetAccessor() const {
        return this->_pAssetAccessor;
    }
    [[nodiscard]] const CesiumAsync::AsyncSystem& getAsyncSystem() const {
        return this->_asyncSystem;
    }
    CesiumAsync::AsyncSystem& getAsyncSystem() {
        return this->_asyncSystem;
    }
    [[nodiscard]] const std::optional<CesiumIonClient::ApplicationData>& getApplicationData() const {
        return this->_appData;
    }

    [[nodiscard]] bool isConnected() const {
        return this->_connection.has_value();
    }
    [[nodiscard]] bool isConnecting() const {
        return this->_isConnecting;
    }
    [[nodiscard]] bool isResuming() const {
        return this->_isResuming;
    }

    [[nodiscard]] bool isProfileLoaded() const {
        return this->_profile.has_value();
    }
    [[nodiscard]] bool isLoadingProfile() const {
        return this->_isLoadingProfile;
    }

    [[nodiscard]] bool isAssetListLoaded() const {
        return this->_assets.has_value();
    }
    [[nodiscard]] bool isLoadingAssetList() const {
        return this->_isLoadingAssets;
    }

    [[nodiscard]] bool isTokenListLoaded() const {
        return this->_tokens.has_value();
    }
    [[nodiscard]] bool isLoadingTokenList() const {
        return this->_isLoadingTokens;
    }

    void connect();
    void resume();
    void disconnect();

    void tick();

    void refreshProfile();
    void refreshAssets();
    void refreshTokens();

    [[nodiscard]] const std::optional<CesiumIonClient::Connection>& getConnection() const;
    const CesiumIonClient::Profile& getProfile();
    const CesiumIonClient::Assets& getAssets();
    const std::vector<CesiumIonClient::Token>& getTokens();

    [[nodiscard]] const std::string& getAuthorizeUrl() const {
        return this->_authorizeUrl;
    }

    bool refreshProfileIfNeeded();
    bool refreshAssetsIfNeeded();
    bool refreshTokensIfNeeded();

    /**
     * Finds the details of the specified token in the user's account.
     *
     * If this session is not connected, returns std::nullopt.
     *
     * Even if the list of tokens is already loaded, this method does a new query
     * in order get the most up-to-date information about the token.
     *
     * @param token The token.
     * @return The details of the token, or an error response if the token does
     * not exist in the signed-in user account.
     */
    [[nodiscard]] CesiumAsync::Future<CesiumIonClient::Response<CesiumIonClient::Token>>
    findToken(const std::string& token) const;

    /**
    * If the {@link _appData} field has no value, this method will request the
    * ion server's /appData endpoint to obtain its data.
    * @returns A future that resolves to true if _appData is present or false if
    * it couldn't be fetched.
    */
    CesiumAsync::Future<bool> ensureAppDataLoaded();

  private:
    CesiumAsync::AsyncSystem _asyncSystem;
    std::shared_ptr<CesiumAsync::IAssetAccessor> _pAssetAccessor;

    std::optional<CesiumIonClient::ApplicationData> _appData;
    std::optional<CesiumIonClient::Connection> _connection;
    std::optional<CesiumIonClient::Profile> _profile;
    std::optional<CesiumIonClient::Assets> _assets;
    std::optional<std::vector<CesiumIonClient::Token>> _tokens;

    std::optional<CesiumAsync::SharedFuture<CesiumIonClient::Token>> _projectDefaultTokenDetailsFuture;

    bool _isConnecting;
    bool _isResuming;
    bool _isLoadingProfile;
    bool _isLoadingAssets;
    bool _isLoadingTokens;

    bool _loadProfileQueued;
    bool _loadAssetsQueued;
    bool _loadTokensQueued;

    std::string _authorizeUrl;
    std::string _ionServerUrl;
    std::string _ionApiUrl;
    int64_t _ionApplicationId;

    std::function<std::vector<AccessToken>()> _getAccessTokensCallback;
    std::function<void(const AccessToken& accessToken)> _setAccessTokenCallback;
    std::function<void(const std::string&)> _removeAccessTokenCallback;
    std::function<void(void)> _connectionUpdatedCallback;
    std::function<void(void)> _profileUpdatedCallback;
    std::function<void(void)> _assetsUpdatedCallback;
    std::function<void(void)> _tokensUpdatedCallback;
};

} // namespace cesium::omniverse
