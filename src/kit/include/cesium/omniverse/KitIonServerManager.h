#pragma once

#include "cesium/omniverse/AssetTroubleshootingDetails.h"
#include "cesium/omniverse/CesiumIonSessionManager.h"
#include "cesium/omniverse/SetDefaultTokenResult.h"
#include "cesium/omniverse/TokenTroubleshootingDetails.h"

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <memory>

namespace CesiumIonClient {
struct Token;
}

namespace cesium::omniverse {

class CesiumIonSession;
class Context;
class KitSettings;
class KitBroadcast;
class OmniIonServer;
class UsdManager;

class KitIonServerManager {
  public:
    KitIonServerManager(
        const Context* pContext,
        UsdManager* pUsdManager,
        const KitSettings* pKitSettings,
        const KitBroadcast* pKitBroadcast);
    ~KitIonServerManager() = default;
    KitIonServerManager(const KitIonServerManager&) = delete;
    KitIonServerManager& operator=(const KitIonServerManager&) = delete;
    KitIonServerManager(KitIonServerManager&&) noexcept = delete;
    KitIonServerManager& operator=(KitIonServerManager&&) noexcept = delete;

    void connectToIon();
    [[nodiscard]] std::shared_ptr<CesiumIonSession> getCurrentIonSession() const;
    [[nodiscard]] std::shared_ptr<CesiumIonSession> getIonSession(const pxr::SdfPath& ionServerPath) const;
    [[nodiscard]] std::optional<CesiumIonClient::Token> getDefaultToken() const;
    [[nodiscard]] SetDefaultTokenResult getSetDefaultTokenResult() const;
    void createToken(const std::string& name);
    void selectToken(const CesiumIonClient::Token& token);
    void specifyToken(const std::string& token);

    [[nodiscard]] std::optional<AssetTroubleshootingDetails> getAssetTroubleshootingDetails() const;
    [[nodiscard]] std::optional<TokenTroubleshootingDetails> getAssetTokenTroubleshootingDetails() const;
    [[nodiscard]] std::optional<TokenTroubleshootingDetails> getDefaultTokenTroubleshootingDetails() const;
    void updateTroubleshootingDetails(
        const pxr::SdfPath& tilesetPath,
        int64_t tilesetIonAssetId,
        uint64_t tokenEventId,
        uint64_t assetEventId);
    void updateTroubleshootingDetails(
        const pxr::SdfPath& tilesetPath,
        [[maybe_unused]] int64_t tilesetIonAssetId,
        int64_t rasterOverlayIonAssetId,
        uint64_t tokenEventId,
        uint64_t assetEventId);
    void updateTokenTroubleshootingDetails(
        int64_t assetId,
        const std::string& token,
        uint64_t eventId,
        TokenTroubleshootingDetails& details);
    void updateAssetTroubleshootingDetails(int64_t assetId, uint64_t eventId, AssetTroubleshootingDetails& details);

    CesiumIonSessionManager& getSessionManager();

  private:
    UsdManager* _pUsdManager;
    const KitSettings* _pKitSettings;
    const KitBroadcast* _pKitBroadcast;

    SetDefaultTokenResult _lastSetTokenResult;

    std::optional<AssetTroubleshootingDetails> _assetTroubleshootingDetails;
    std::optional<TokenTroubleshootingDetails> _assetTokenTroubleshootingDetails;
    std::optional<TokenTroubleshootingDetails> _defaultTokenTroubleshootingDetails;

    std::unique_ptr<CesiumIonSessionManager> _pSessionManager;
};

} // namespace cesium::omniverse
