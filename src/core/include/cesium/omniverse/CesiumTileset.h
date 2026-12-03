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
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);
    ~CesiumTileset();
    CesiumTileset(const CesiumTileset&) = delete;
    CesiumTileset& operator=(const CesiumTileset&) = delete;
    CesiumTileset(CesiumTileset&&) noexcept = default;
    CesiumTileset& operator=(CesiumTileset&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] int64_t getTilesetId() const;
    [[nodiscard]] TilesetStatistics getStatistics() const;

    void updateTilesetOptionsFromUsd(const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);

    void reload(
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<CesiumRasterOverlays::RasterOverlay*>& rasterOverlays,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);
    [[nodiscard]] pxr::SdfPath getRasterOverlayPathIfExists(const CesiumRasterOverlays::RasterOverlay& rasterOverlay);
    void updateRasterOverlayAlpha(uint64_t rasterOverlayIndex, double alpha);
    void updateShaderInput(const pxr::SdfPath& shaderPath, const pxr::TfToken& attributeName);
    void updateDisplayColorAndOpacity(const glm::dvec3& displayColor, double displayOpacity);
    void addRasterOverlayIfExists(const CesiumRasterOverlay* pRasterOverlay);

    void onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles);

  private:
    void updateTransform();
    void updateView(const std::span<const Viewport>& viewports, bool waitForLoadingTiles);
    [[nodiscard]] bool updateExtent();
    void updateLoadStatus();

    void destroyNativeTileset();

    std::unique_ptr<Cesium3DTilesSelection::Tileset> _pTileset;
    std::shared_ptr<SubsystemPrepareRendererResources> _pPrepareRendererResources;
    const Cesium3DTilesSelection::ViewUpdateResult* _pViewUpdateResult;

    Context* _pContext;
    pxr::SdfPath _path;
    pxr::TfToken _name;
    int64_t _tilesetId;

    glm::dmat4 _ecefToPrimWorldTransform{};
    std::vector<Cesium3DTilesSelection::ViewState> _viewStates;
    Cesium3DTilesSelection::TilesetViewGroup _viewGroup;
    bool _extentSet{false};
    bool _activeLoading{false};
};

} // namespace cesium::omniverse
