#pragma once

#include "cesium/omniverse/ISubsystem.h"

#include <filesystem>
#include <memory>

namespace cesium::omniverse {

class Context;
class ILogger;
class BasicLogger;
class OvstageBroadcast;
class OvstageSettings;
class SubsystemPrepareRendererResources;

class OvstageSubsystem final : public ISubsystem {
  public:
    OvstageSubsystem(Context* pContext, const std::filesystem::path& cesiumMdlPath);

    void clear() override;
    void applyDebugSettings(const DebugSettings& debugSettings) override;
    void releaseStage() override;
    void acquireStage(int64_t usdStageId) override;
    [[nodiscard]] SubsystemStatistics getStatistics() const override;
    void setTilesetTransform(int64_t tilesetId, const glm::dmat4& ecefToPrimWorldTransform) override;
    [[nodiscard]] std::string printStage() const override;
    [[nodiscard]] std::shared_ptr<SubsystemPrepareRendererResources>
    createPrepareRendererResources(CesiumTileset* pTileset) override;
    [[nodiscard]] bool materialHasCesiumNodes(const pxr::SdfPath& materialPath) const override;
    [[nodiscard]] bool
    isShaderConnectedToMaterial(const pxr::SdfPath& materialPath, const pxr::SdfPath& shaderPath) const override;
    void updateShaderInput(
        const pxr::SdfPath& materialPath,
        const pxr::SdfPath& shaderPath,
        const pxr::TfToken& property) const override;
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
        const pxr::SdfPath& shaderPath,
        const pxr::TfToken& attributeName) const override;
    void setContentVisiblity(void* pRenderResources, bool visible) const override;
    [[nodiscard]] std::shared_ptr<ILogger> getLogger() const override;
    [[nodiscard]] uint64_t getMaxCacheItems() const override;

    // Cesium ion related notifications
    void tilesetInvalidToken(
        const pxr::SdfPath& path,
        int64_t ionAssetId,
        const std::string& name,
        const std::string& errorMessage) const override;
    void rasterOverlayInvalidToken(int64_t ionAssetId, const std::string& name, const std::string& errorMessage)
        const override;
    void tilesetLoaded(const pxr::SdfPath& path) const override;
    [[nodiscard]] std::vector<AccessToken> getAccessTokens() const override;
    void setAccessToken(const AccessToken& accessToken) const override;
    void removeAccessToken(const std::string& ionApiUrl) const override;
    void connectionUpdated() const override;
    void profileUpdated() const override;
    void assetsUpdated() const override;
    void tokensUpdated() const override;

  private:
    Context* _pContext;
    std::shared_ptr<BasicLogger> _pLogger;
};

} // namespace cesium::omniverse
