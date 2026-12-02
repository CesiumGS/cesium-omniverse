#define CARB_EXPORTS

#include "cesium/omniverse/CesiumOmniverseKit.h"

#include "cesium/omniverse/CesiumIonServerManager.h"
#include "cesium/omniverse/CesiumIonSession.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/FabricResourceManager.h"
#include "cesium/omniverse/FabricUtil.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/KitSubsystem.h"
#include "cesium/omniverse/KitUtil.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdData.h"
#include "cesium/omniverse/UsdIonServer.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdTileset.h"
#include "cesium/omniverse/UsdUtil.h"
#include "cesium/omniverse/Viewport.h"

#include <CesiumGeospatial/Cartographic.h>
#include <CesiumUtility/CreditSystem.h>
#include <carb/Framework.h>
#include <carb/PluginUtils.h>
#include <carb/tokens/ITokens.h>
#include <carb/tokens/TokensUtils.h>
#include <omni/fabric/IFabric.h>
#include <omni/fabric/stage/StageReaderWriter.h>
#include <omni/kit/IApp.h>

#include <span>

namespace cesium::omniverse {

class CesiumOmniversePlugin final : public ICesiumOmniverseInterface {
  protected:
    void onStartup(const char* cesiumExtensionLocation) noexcept override {
        std::filesystem::path cesiumMdlPath = std::filesystem::path(cesiumExtensionLocation) / "mdl" / "cesium.mdl";
        std::filesystem::path cesiumCacheDirectory = KitUtil::getCesiumCacheDirectory();

        // Use placement new so that a KitSubsystem can be created with a
        // Context before being passed to the Context constructor
        void* contextMemory = operator new(sizeof(Context));

        std::unique_ptr<KitSubsystem> pSubsystem =
            std::make_unique<KitSubsystem>(static_cast<Context*>(contextMemory), cesiumMdlPath);

        auto* pContext = new (contextMemory) Context(std::move(pSubsystem), cesiumCacheDirectory);

        _pContext = std::unique_ptr<Context>(pContext);
    }

    void onShutdown() noexcept override {
        _pContext = nullptr;
    }

    void reloadTileset(const char* tilesetPath) noexcept override {
        const auto pTileset = _pContext->getUsdManager().getAssetRegistry().getTileset(pxr::SdfPath(tilesetPath));

        if (pTileset) {
            pTileset->reload();
        }
    }

    void onUpdateFrame(const ViewportApi* viewports, uint64_t count, bool waitForLoadingTiles) noexcept override {
        const auto span = std::span<const Viewport>(reinterpret_cast<const Viewport*>(viewports), count);
        _pContext->onUpdateFrame(span, waitForLoadingTiles);
    }

    void onUsdStageChanged(long stageId) noexcept override {
        _pContext->onUsdStageChanged(stageId);
    }

    void connectToIon() noexcept override {
        _pContext->getCesiumIonServerManager().connectToIon();
    }

    std::optional<std::shared_ptr<CesiumIonSession>> getSession() noexcept override {
        return _pContext->getCesiumIonServerManager().getCurrentIonSession();
    }

    std::string getServerPath() noexcept override {
        const auto pIonServer = _pContext->getCesiumIonServerManager().getCurrentIonServer();

        if (!pIonServer) {
            return "";
        }

        return pIonServer->getPath().GetString();
    }

    std::vector<std::shared_ptr<CesiumIonSession>> getSessions() noexcept override {
        const auto& ionServers = _pContext->getUsdManager().getAssetRegistry().getIonServers();

        std::vector<std::shared_ptr<CesiumIonSession>> result;
        result.reserve(ionServers.size());

        for (const auto& pIonServer : ionServers) {
            result.push_back(pIonServer->getSession());
        }

        return result;
    }

    std::vector<std::string> getServerPaths() noexcept override {
        const auto& ionServers = _pContext->getUsdManager().getAssetRegistry().getIonServers();

        std::vector<std::string> result;
        result.reserve(ionServers.size());

        for (const auto& pIonServer : ionServers) {
            result.push_back(pIonServer->getPath().GetString());
        }

        return result;
    }

    SetDefaultTokenResult getSetDefaultTokenResult() noexcept override {
        return _pContext->getCesiumIonServerManager().getSetDefaultTokenResult();
    }

    bool isDefaultTokenSet() noexcept override {
        return _pContext->getCesiumIonServerManager().isDefaultTokenSet();
    }

    void createToken(const char* name) noexcept override {
        _pContext->getCesiumIonServerManager().createToken(name);
    }

    void selectToken(const char* id, const char* token) noexcept override {
        CesiumIonClient::Token t{id, "", token};
        _pContext->getCesiumIonServerManager().selectToken(t);
    }

    void specifyToken(const char* token) noexcept override {
        _pContext->getCesiumIonServerManager().specifyToken(token);
    }

    std::optional<AssetTroubleshootingDetails> getAssetTroubleshootingDetails() noexcept override {
        return _pContext->getCesiumIonServerManager().getAssetTroubleshootingDetails();
    }

    std::optional<TokenTroubleshootingDetails> getAssetTokenTroubleshootingDetails() noexcept override {
        return _pContext->getCesiumIonServerManager().getAssetTokenTroubleshootingDetails();
    }

    std::optional<TokenTroubleshootingDetails> getDefaultTokenTroubleshootingDetails() noexcept override {
        return _pContext->getCesiumIonServerManager().getDefaultTokenTroubleshootingDetails();
    }

    void updateTroubleshootingDetails(
        const char* tilesetPath,
        int64_t tilesetIonAssetId,
        uint64_t tokenEventId,
        uint64_t assetEventId) noexcept override {
        return _pContext->getCesiumIonServerManager().updateTroubleshootingDetails(
            pxr::SdfPath(tilesetPath), tilesetIonAssetId, tokenEventId, assetEventId);
    }

    void updateTroubleshootingDetails(
        const char* tilesetPath,
        int64_t tilesetIonAssetId,
        int64_t rasterOverlayIonAssetId,
        uint64_t tokenEventId,
        uint64_t assetEventId) noexcept override {
        return _pContext->getCesiumIonServerManager().updateTroubleshootingDetails(
            pxr::SdfPath(tilesetPath), tilesetIonAssetId, rasterOverlayIonAssetId, tokenEventId, assetEventId);
    }

    std::string printFabricStage() noexcept override {
        return _pContext->getSubsystem().printStage();
    }

    RenderStatistics getRenderStatistics() noexcept override {
        return _pContext->getRenderStatistics();
    }

    bool creditsAvailable() noexcept override {
        return _pContext->getCreditSystem()->getSnapshot().currentCredits.size() > 0;
    }

    std::vector<std::pair<std::string, bool>> getCredits() noexcept override {
        const auto& pCreditSystem = _pContext->getCreditSystem();
        const auto& credits = pCreditSystem->getSnapshot().currentCredits;

        std::vector<std::pair<std::string, bool>> result;
        result.reserve(credits.size());

        for (const auto& item : credits) {
            const auto showOnScreen = pCreditSystem->shouldBeShownOnScreen(item);
            result.emplace_back(pCreditSystem->getHtml(item), showOnScreen);
        }

        return result;
    }

    bool isTracingEnabled() noexcept override {
#if CESIUM_TRACING_ENABLED
        return true;
#else
        return false;
#endif
    }

    void clearAccessorCache() override {
        _pContext->clearAccessorCache();
    }

  private:
    std::unique_ptr<Context> _pContext;
};
} // namespace cesium::omniverse

const struct carb::PluginImplDesc pluginImplDesc = {
    "cesium.omniverse.plugin",
    "Cesium Omniverse Carbonite Plugin.",
    "Cesium",
    carb::PluginHotReload::eDisabled,
    "dev"};

#ifdef CESIUM_OMNI_CLANG
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#endif

CARB_PLUGIN_IMPL(pluginImplDesc, cesium::omniverse::CesiumOmniversePlugin)
CARB_PLUGIN_IMPL_DEPS(omni::fabric::IFabric, omni::kit::IApp, carb::settings::ISettings)

#ifdef CESIUM_OMNI_CLANG
#pragma clang diagnostic pop
#endif

void fillInterface([[maybe_unused]] cesium::omniverse::CesiumOmniversePlugin& iface) {}
