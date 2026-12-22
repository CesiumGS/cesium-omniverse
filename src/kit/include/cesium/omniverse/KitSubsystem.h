#pragma once

#include "cesium/omniverse/ISubsystem.h"

#include <omni/fabric/IToken.h>

#include <filesystem>
#include <memory>

namespace omni::fabric {
class StageReaderWriter;
}

namespace cesium::omniverse {

class Context;
class FabricResourceManager;
class ILogger;
class KitBroadcast;
class KitIonServerManager;
class KitLogger;
class KitSettings;
class SubsystemPrepareRendererResources;
class UsdManager;

class KitSubsystem final : public ISubsystem {
  public:
    KitSubsystem(Context* pContext, UsdManager* pUsdManager, const std::filesystem::path& cesiumMdlPath);

    void clear() override;
    void applyDebugSettings(const DebugSettings& debugSettings) override;
    void releaseStage() override;
    void acquireStage(int64_t usdStageId) override;
    [[nodiscard]] SubsystemStatistics getStatistics() const override;
    void setTilesetTransform(int64_t tilesetId, const glm::dmat4& ecefToPrimWorldTransform) override;
    [[nodiscard]] std::string printStage() const override;
    [[nodiscard]] std::shared_ptr<SubsystemPrepareRendererResources>
    createPrepareRendererResources(CesiumTileset* pTileset) override;
    [[nodiscard]] bool materialHasCesiumNodes(const std::string& materialPath) const override;
    [[nodiscard]] bool
    isShaderConnectedToMaterial(const std::string& materialPath, const std::string& shaderPath) const override;
    void updateShaderInput(const std::string& materialPath, const std::string& shaderPath, const std::string& property)
        const override;
    void updateRasterOverlayAlpha(
        const Cesium3DTilesSelection::Tileset& tileset,
        uint64_t rasterOverlayIndex,
        double alpha) const override;
    void updateDisplayColorAndOpacity(
        const Cesium3DTilesSelection::Tileset& tileset,
        const glm::dvec3& displayColor,
        double displayOpacity) const override;
    void updateShaderInput(
        const Cesium3DTilesSelection::Tileset& tileset,
        const std::string& shaderPath,
        const std::string& attributeName) const override;
    void setContentVisiblity(void* pRenderResources, bool visible) const override;
    [[nodiscard]] uint64_t getMaxCacheItems() const override;
    [[nodiscard]] bool supportsBlockCompressedTextures() const override;

    // Cesium ion related notifications
    void tilesetInvalidToken(
        const std::string& path,
        int64_t ionAssetId,
        const std::string& name,
        const std::string& errorMessage) const override;
    void rasterOverlayInvalidToken(int64_t ionAssetId, const std::string& name, const std::string& errorMessage)
        const override;
    void tilesetLoaded(const std::string& path) const override;
    [[nodiscard]] std::vector<AccessToken> getAccessTokens() const override;
    void setAccessToken(const AccessToken& accessToken) const override;
    void removeAccessToken(const std::string& ionApiUrl) const override;
    void connectionUpdated() const override;
    void profileUpdated() const override;
    void assetsUpdated() const override;
    void tokensUpdated() const override;

    [[nodiscard]] const omni::fabric::Token& getCesiumMdlPathToken() const;
    [[nodiscard]] const FabricResourceManager& getFabricResourceManager() const;
    [[nodiscard]] FabricResourceManager& getFabricResourceManager();
    [[nodiscard]] omni::fabric::StageReaderWriter& getFabricStage() const;
    [[nodiscard]] uint64_t getFabricStageId() const;
    [[nodiscard]] const KitIonServerManager& getKitIonServerManager() const;
    [[nodiscard]] KitIonServerManager& getKitIonServerManager();

  private:
    Context* _pContext;
    UsdManager* _pUsdManager;
    omni::fabric::Token _cesiumMdlPathToken;
    std::unique_ptr<FabricResourceManager> _pFabricResourceManager;
    std::unique_ptr<KitSettings> _pKitSettings;
    std::unique_ptr<KitBroadcast> _pKitBroadcast;
    std::unique_ptr<KitIonServerManager> _pKitIonServerManager;
    std::unique_ptr<omni::fabric::StageReaderWriter> _pFabricStage;
    uint64_t _fabricStageId{0};
};

} // namespace cesium::omniverse
