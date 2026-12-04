#pragma once

#include <Cesium3DTilesSelection/ITileExcluder.h>
#include <Cesium3DTilesSelection/TilesetOptions.h>
#include <Cesium3DTilesSelection/TilesetViewGroup.h>
#include <CesiumIonClient/Token.h>
#include <CesiumRasterOverlays/RasterOverlay.h>
#include <glm/glm.hpp>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <optional>
#include <span>

namespace Cesium3DTilesSelection {
class RasterizedPolygonsTileExcluder;
class Tileset;
class ViewState;
class ViewUpdateResult;
} // namespace Cesium3DTilesSelection

namespace CesiumGltf {
struct Model;
}

namespace CesiumIonClient {
struct Token;
}

namespace cesium::omniverse {

class CesiumGeoreference;
class CesiumRasterOverlay;
class Context;
class SubsystemPrepareRendererResources;
struct TilesetStatistics;
struct Viewport;

enum TilesetSourceType {
    ION,
    URL,
};

class CesiumTileset {
  public:
    CesiumTileset(
        Context* pContext,
        const pxr::SdfPath& path,
        const pxr::TfToken& name,
        int64_t tilesetId,
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<const CesiumRasterOverlays::RasterOverlay*>& rasterOverlays,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);
    ~CesiumTileset();
    CesiumTileset(const CesiumTileset&) = delete;
    CesiumTileset& operator=(const CesiumTileset&) = delete;
    CesiumTileset(CesiumTileset&&) noexcept = default;
    CesiumTileset& operator=(CesiumTileset&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] const pxr::TfToken& getName() const;
    [[nodiscard]] int64_t getTilesetId() const;
    [[nodiscard]] TilesetStatistics getStatistics() const;

    TilesetSourceType getSourceType() const;
    const std::string& getUrl() const;
    int64_t getIonAssetId() const;
    const CesiumIonClient::Token& getIonAccessToken() const;
    const std::string& getIonApiUrl() const;

    void reset(
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<const CesiumRasterOverlays::RasterOverlay*>& rasterOverlays,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);

    void reload();

    std::vector<const CesiumRasterOverlays::RasterOverlay*> getRasterOverlays() const;
    const Cesium3DTilesSelection::Tileset& getNativeTileset() const;

    void setVisible(bool visible);
    void setSuspendUpdate(bool suspendUpdate);
    void setSmoothNormals(bool smoothNormals, bool deferReload);
    void setShowCreditsOnScreen(bool showCreditsOnScreen, bool deferReload);
    void setRasterOverlays(const std::vector<const CesiumRasterOverlay*>& rasterOverlays, bool deferReload);
    void setPointSize(double pointSize, bool deferReload);
    void setGeoreference(const CesiumGeoreference* pGeoreference, bool deferReload);
    void setMaximumScreenSpaceError(double maximumScreenSpaceError);
    void setPreloadAncestors(bool preloadAncestors);
    void setPreloadSiblings(bool preloadSiblings);
    void setForbidHoles(bool forbidHoles);
    void setMaximumSimultaneousTileLoads(uint32_t maximumSimultaneousTileLoads);
    void setMaximumCachedBytes(uint64_t maximumCachedBytes);
    void setLoadingDescendantLimit(uint32_t loadingDescendentLimit);
    void setEnableFrustumCulling(bool enableFrustumCulling);
    void setEnableFogCulling(bool enableFogCulling);
    void setEnforceCulledScreenSpaceError(bool enforceCulledScreenSpaceError);
    void setCulledScreenSpaceError(double culledScreenSpaceError);
    void setMainThreadLoadingTimeLimit(double mainThreadLoadingTimeLimit);

    void updateRasterOverlayAlpha(uint64_t rasterOverlayIndex, double alpha);
    void updateShaderInput(const pxr::SdfPath& shaderPath, const pxr::TfToken& attributeName);
    void updateDisplayColorAndOpacity(const glm::dvec3& displayColor, double displayOpacity);

    void onUpdateFrame(
        const std::vector<Cesium3DTilesSelection::ViewState>& viewStates,
        const glm::dmat4& ecefToPrimWorldTransform,
        bool waitForLoadingTiles);

  private:
    void updateTransform(const glm::dmat4& ecefToPrimWorldTransform);
    void updateView(const std::vector<Cesium3DTilesSelection::ViewState>& viewStates, bool waitForLoadingTiles);
    void updateLoadStatus();

    void destroyNativeTileset();

    std::unique_ptr<Cesium3DTilesSelection::Tileset> _pTileset;
    std::shared_ptr<SubsystemPrepareRendererResources> _pPrepareRendererResources;
    const Cesium3DTilesSelection::ViewUpdateResult* _pViewUpdateResult;

    Context* _pContext;
    pxr::SdfPath _path;
    pxr::TfToken _name;
    int64_t _tilesetId;

    TilesetSourceType _sourceType;
    std::string _url;
    int64_t _ionAssetId;
    CesiumIonClient::Token _ionAccessToken;
    std::string _ionApiUrl;

    bool _visible = false;
    bool _suspendUpdate = false;
    bool _smoothNormals = false;
    double _pointSize = 1.0;

    glm::dmat4 _ecefToPrimWorldTransform{};
    std::vector<Cesium3DTilesSelection::ViewState> _viewStates;
    Cesium3DTilesSelection::TilesetViewGroup _viewGroup;
    bool _extentSet{false};
    bool _activeLoading{false};
};

} // namespace cesium::omniverse
