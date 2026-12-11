#include "cesium/omniverse/KitIonServerManager.h"

#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/CesiumIonSession.h"
#include "cesium/omniverse/CesiumIonSessionManager.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/CppUtil.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/KitBroadcast.h"
#include "cesium/omniverse/KitSettings.h"
#include "cesium/omniverse/KitSubsystem.h"
#include "cesium/omniverse/OmniData.h"
#include "cesium/omniverse/OmniIonRasterOverlay.h"
#include "cesium/omniverse/OmniIonServer.h"
#include "cesium/omniverse/OmniTileset.h"
#include "cesium/omniverse/TokenTroubleshootingDetails.h"
#include "cesium/omniverse/UsdManager.h"

#include <CesiumIonClient/Connection.h>

namespace cesium::omniverse {

namespace {

std::unique_ptr<CesiumIonSessionManager>
createSessionManager(const Context& context, const KitSettings& settings, const KitBroadcast& broadcast) {
    auto getAccessTokensCallback = [&settings]() { return settings.getAccessTokens(); };
    auto setAccessTokensCallback = [&settings](const AccessToken& accessToken) {
        return settings.setAccessToken(accessToken);
    };
    auto removeAccessTokenCallback = [&settings](const std::string& ionApiUrl) {
        settings.removeAccessToken(ionApiUrl);
    };
    auto connectionUpdatedCallback = [&broadcast]() { broadcast.connectionUpdated(); };
    auto profileUpdatedCallback = [&broadcast]() { broadcast.profileUpdated(); };
    auto assetsUpdatedCallback = [&broadcast]() { broadcast.assetsUpdated(); };
    auto tokensUpdatedCallback = [&broadcast]() { broadcast.tokensUpdated(); };

    return std::make_unique<CesiumIonSessionManager>(
        &context,
        std::move(getAccessTokensCallback),
        std::move(setAccessTokensCallback),
        std::move(removeAccessTokenCallback),
        std::move(connectionUpdatedCallback),
        std::move(profileUpdatedCallback),
        std::move(assetsUpdatedCallback),
        std::move(tokensUpdatedCallback));
}

} // namespace

KitIonServerManager::KitIonServerManager(
    const Context* pContext,
    UsdManager* pUsdManager,
    const KitSettings* pKitSettings,
    const KitBroadcast* pKitBroadcast)
    : _pUsdManager(pUsdManager)
    , _pKitSettings(pKitSettings)
    , _pKitBroadcast(pKitBroadcast)
    , _pSessionManager(createSessionManager(*pContext, *pKitSettings, *pKitBroadcast)) {}

void KitIonServerManager::updateTokenTroubleshootingDetails(
    int64_t ionAssetId,
    const std::string& token,
    uint64_t eventId,
    TokenTroubleshootingDetails& details) {
    const auto pIonSession = getCurrentIonSession();
    if (!pIonSession) {
        return;
    }

    details.showDetails = true;

    const auto pConnection = std::make_shared<CesiumIonClient::Connection>(
        pIonSession->getAsyncSystem(),
        pIonSession->getAssetAccessor(),
        token,
        pIonSession->getApplicationData().value());

    pConnection->me()
        .thenInMainThread(
            [ionAssetId, pConnection, &details](CesiumIonClient::Response<CesiumIonClient::Profile>&& profile) {
                details.isValid = profile.value.has_value();
                return pConnection->asset(ionAssetId);
            })
        .thenInMainThread(
            [pIonSession, pConnection, &details](CesiumIonClient::Response<CesiumIonClient::Asset>&& asset) {
                details.allowsAccessToAsset = asset.value.has_value();

                pIonSession->resume();

                const std::optional<CesiumIonClient::Connection>& userConnection = pIonSession->getConnection();

                if (!userConnection) {
                    CesiumIonClient::Response<CesiumIonClient::TokenList> result{};
                    return pIonSession->getAsyncSystem().createResolvedFuture(std::move(result));
                }

                return userConnection.value().tokens();
            })
        .thenInMainThread(
            [this, pConnection, &details, eventId](CesiumIonClient::Response<CesiumIonClient::TokenList>&& tokens) {
                if (tokens.value.has_value()) {
                    details.associatedWithUserAccount = CppUtil::containsByMember(
                        tokens.value.value().items, &CesiumIonClient::Token::token, pConnection->getAccessToken());
                }

                _pKitBroadcast->sendMessageToBus(eventId);
            });
}

void KitIonServerManager::updateAssetTroubleshootingDetails(
    int64_t ionAssetId,
    uint64_t eventId,
    AssetTroubleshootingDetails& details) {
    const auto pSession = getCurrentIonSession();
    if (!pSession) {
        return;
    }

    pSession->getConnection()
        ->asset(ionAssetId)
        .thenInMainThread([this, eventId, &details](CesiumIonClient::Response<CesiumIonClient::Asset>&& asset) {
            details.assetExistsInUserAccount = asset.value.has_value();
            _pKitBroadcast->sendMessageToBus(eventId);
        });
}

CesiumIonSessionManager& KitIonServerManager::getSessionManager() {
    return *_pSessionManager;
}

void KitIonServerManager::connectToIon() {
    const auto pCurrentIonSession = getCurrentIonSession();

    if (!pCurrentIonSession) {
        return;
    }

    pCurrentIonSession->connect();
}

std::shared_ptr<CesiumIonSession> KitIonServerManager::getCurrentIonSession() const {
    const auto pCurrentIonServer = _pUsdManager->getAssetRegistry().getCurrentIonServer();

    if (!pCurrentIonServer) {
        return nullptr;
    }

    return _pSessionManager->getOrCreateSession(
        pCurrentIonServer->getIonServerUrl(),
        pCurrentIonServer->getIonServerApiUrl(),
        pCurrentIonServer->getIonServerApplicationId());
}

SetDefaultTokenResult KitIonServerManager::getSetDefaultTokenResult() const {
    return _lastSetTokenResult;
}

void KitIonServerManager::createToken(const std::string& name) {
    const auto pCurrentIonSession = getCurrentIonSession();

    if (!pCurrentIonSession) {
        return;
    }

    const auto pConnection = pCurrentIonSession->getConnection();

    if (!pConnection.has_value()) {
        _lastSetTokenResult = SetDefaultTokenResult{
            SetDefaultTokenResultCode::NOT_CONNECTED_TO_ION,
            std::string(SetDefaultTokenResultMessages::NOT_CONNECTED_TO_ION_MESSAGE),
        };
        return;
    }

    pConnection->createToken(name, {"assets:read"}, std::vector<int64_t>{1}, std::nullopt)
        .thenInMainThread([this](CesiumIonClient::Response<CesiumIonClient::Token>&& response) {
            if (response.value) {
                _pUsdManager->getAssetRegistry().setDefaultToken(response.value.value());

                _lastSetTokenResult = SetDefaultTokenResult{
                    SetDefaultTokenResultCode::OK,
                    std::string(SetDefaultTokenResultMessages::OK_MESSAGE),
                };
            } else {
                _lastSetTokenResult = SetDefaultTokenResult{
                    SetDefaultTokenResultCode::CREATE_FAILED,
                    fmt::format(
                        SetDefaultTokenResultMessages::CREATE_FAILED_MESSAGE_BASE,
                        response.errorMessage,
                        response.errorCode),
                };
            }

            _pKitBroadcast->setDefaultTokenComplete();
        });
}
void KitIonServerManager::selectToken(const CesiumIonClient::Token& token) {
    const auto pCurrentIonSession = getCurrentIonSession();

    if (!pCurrentIonSession) {
        return;
    }

    const auto& connection = pCurrentIonSession->getConnection();

    if (!connection.has_value()) {
        _lastSetTokenResult = SetDefaultTokenResult{
            SetDefaultTokenResultCode::NOT_CONNECTED_TO_ION,
            std::string(SetDefaultTokenResultMessages::NOT_CONNECTED_TO_ION_MESSAGE),
        };
    } else {
        _pUsdManager->getAssetRegistry().setDefaultToken(token);

        _lastSetTokenResult = SetDefaultTokenResult{
            SetDefaultTokenResultCode::OK,
            std::string(SetDefaultTokenResultMessages::OK_MESSAGE),
        };
    }

    _pKitBroadcast->setDefaultTokenComplete();
}
void KitIonServerManager::specifyToken(const std::string& token) {
    const auto pCurrentIonSession = getCurrentIonSession();

    if (!pCurrentIonSession) {
        return;
    }

    pCurrentIonSession->findToken(token).thenInMainThread(
        [this, token](CesiumIonClient::Response<CesiumIonClient::Token>&& response) {
            if (response.value) {
                _pUsdManager->getAssetRegistry().setDefaultToken(response.value.value());
            } else {
                CesiumIonClient::Token t;
                t.token = token;
                _pUsdManager->getAssetRegistry().setDefaultToken(t);
            }
            // We assume the user knows what they're doing if they specify a token not on their account.
            _lastSetTokenResult = SetDefaultTokenResult{
                SetDefaultTokenResultCode::OK,
                std::string(SetDefaultTokenResultMessages::OK_MESSAGE),
            };

            _pKitBroadcast->setDefaultTokenComplete();
        });
}

std::optional<AssetTroubleshootingDetails> KitIonServerManager::getAssetTroubleshootingDetails() const {
    return _assetTroubleshootingDetails;
}
std::optional<TokenTroubleshootingDetails> KitIonServerManager::getAssetTokenTroubleshootingDetails() const {
    return _assetTokenTroubleshootingDetails;
}
std::optional<TokenTroubleshootingDetails> KitIonServerManager::getDefaultTokenTroubleshootingDetails() const {
    return _defaultTokenTroubleshootingDetails;
}
void KitIonServerManager::updateTroubleshootingDetails(
    const pxr::SdfPath& tilesetPath,
    int64_t tilesetIonAssetId,
    uint64_t tokenEventId,
    uint64_t assetEventId) {
    const auto pTileset = _pUsdManager->getAssetRegistry().getTileset(tilesetPath);

    if (!pTileset) {
        return;
    }

    _assetTroubleshootingDetails = AssetTroubleshootingDetails();
    updateAssetTroubleshootingDetails(tilesetIonAssetId, assetEventId, _assetTroubleshootingDetails.value());

    _defaultTokenTroubleshootingDetails = TokenTroubleshootingDetails();

    const auto& defaultToken = getDefaultToken();
    if (defaultToken.has_value()) {
        const auto& token = defaultToken.value().token;
        updateTokenTroubleshootingDetails(
            tilesetIonAssetId, token, tokenEventId, _defaultTokenTroubleshootingDetails.value());
    }

    _assetTokenTroubleshootingDetails = TokenTroubleshootingDetails();

    auto tilesetIonAccessToken = pTileset->getIonAccessToken();
    if (!tilesetIonAccessToken.token.empty()) {
        updateTokenTroubleshootingDetails(
            tilesetIonAssetId, tilesetIonAccessToken.token, tokenEventId, _assetTokenTroubleshootingDetails.value());
    }
}
void KitIonServerManager::updateTroubleshootingDetails(
    const pxr::SdfPath& tilesetPath,
    [[maybe_unused]] int64_t tilesetIonAssetId,
    int64_t rasterOverlayIonAssetId,
    uint64_t tokenEventId,
    uint64_t assetEventId) {
    const auto pTileset = _pUsdManager->getAssetRegistry().getTileset(tilesetPath);
    if (!pTileset) {
        return;
    }

    const auto pIonRasterOverlay =
        _pUsdManager->getAssetRegistry().getIonRasterOverlayByIonAssetId(rasterOverlayIonAssetId);
    if (!pIonRasterOverlay) {
        return;
    }

    _assetTroubleshootingDetails = AssetTroubleshootingDetails();
    updateAssetTroubleshootingDetails(rasterOverlayIonAssetId, assetEventId, _assetTroubleshootingDetails.value());

    _defaultTokenTroubleshootingDetails = TokenTroubleshootingDetails();

    const auto& defaultToken = getDefaultToken();
    if (defaultToken.has_value()) {
        const auto& token = defaultToken.value().token;
        updateTokenTroubleshootingDetails(
            rasterOverlayIonAssetId, token, tokenEventId, _defaultTokenTroubleshootingDetails.value());
    }

    _assetTokenTroubleshootingDetails = TokenTroubleshootingDetails();

    auto rasterOverlayIonAccessToken = pIonRasterOverlay->getIonAccessToken();
    if (!rasterOverlayIonAccessToken.token.empty()) {
        updateTokenTroubleshootingDetails(
            rasterOverlayIonAssetId,
            rasterOverlayIonAccessToken.token,
            tokenEventId,
            _assetTokenTroubleshootingDetails.value());
    }
}

} // namespace cesium::omniverse
