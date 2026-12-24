#pragma once

#include "cesium/omniverse/DebugSettings.h"
#include "cesium/omniverse/ISubsystem.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

struct ovstage_instance_t;

namespace cesium::omniverse {

class Context;
class ILogger;
class BasicLogger;
class OvstageBroadcast;
class OvstageSettings;
struct OvstagePools;
struct OvstageTile;
struct OvstageRaster;
class SubsystemPrepareRendererResources;

class OvstageSubsystem final : public ISubsystem {
  public:
    OvstageSubsystem(Context* pContext, const std::filesystem::path& cesiumMdlPath);
    ~OvstageSubsystem() override;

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

    void registerTile(const std::shared_ptr<OvstageTile>& tile);
    void registerRaster(const std::shared_ptr<OvstageRaster>& raster);
    void flush(ovstage_instance_t* stage, int64_t ordinal);

  private:
    Context* _pContext;
    std::shared_ptr<BasicLogger> _pLogger;
    std::string _cesiumMdlPath;
    std::vector<std::shared_ptr<OvstageTile>> _tiles;
    std::vector<std::shared_ptr<OvstageRaster>> _rasters;
    DebugSettings _settings{};
    std::unique_ptr<OvstagePools> _pools;
    bool _clearPools = false;
};

} // namespace cesium::omniverse
