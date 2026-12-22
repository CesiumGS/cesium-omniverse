#pragma once

#include "cesium/omniverse/TilesetSourceType.h"

#include <Cesium3DTilesSelection/ITileExcluder.h>
#include <Cesium3DTilesSelection/TilesetOptions.h>
#include <Cesium3DTilesSelection/TilesetViewGroup.h>
#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumIonClient/Token.h>
#include <CesiumRasterOverlays/RasterOverlay.h>
#include <glm/glm.hpp>

namespace Cesium3DTilesSelection {
class RasterizedPolygonsTileExcluder;
class Tile;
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
class Context;
class SubsystemPrepareRendererResources;
struct TilesetStatistics;
struct Viewport;

class CesiumTileset {
  public:
    CesiumTileset(
        Context* pContext,
        const std::string& path,
        const std::string& name,
        int64_t tilesetId,
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<std::string>& rasterOverlayPaths,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);
    ~CesiumTileset();
    CesiumTileset(const CesiumTileset&) = delete;
    CesiumTileset& operator=(const CesiumTileset&) = delete;
    CesiumTileset(CesiumTileset&&) noexcept = default;
    CesiumTileset& operator=(CesiumTileset&&) noexcept = default;

    [[nodiscard]] const std::string& getPath() const;
    [[nodiscard]] const std::string& getName() const;
    [[nodiscard]] int64_t getTilesetId() const;
    [[nodiscard]] TilesetStatistics getStatistics() const;

    void reset(
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<std::string>& rasterOverlayPaths,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);

    void reload();

    const Cesium3DTilesSelection::Tileset& getNativeTileset() const;
    Cesium3DTilesSelection::Tileset& getNativeTileset();
    [[nodiscard]] const Cesium3DTilesSelection::Tile* getRootTile(bool waitForLoadingTiles);

    std::vector<std::string> getRasterOverlayPaths() const;
    std::string getRasterOverlayPathIfExists(const CesiumRasterOverlays::RasterOverlay& rasterOverlay);

    bool getSmoothNormals() const;
    double getPointSize() const;
    const std::string& getMaterialPath() const;
    const glm::dvec3& getDisplayColor() const;
    double getDisplayOpacity() const;
    const glm::dmat4& getEcefToPrimWorldTransform() const;

    void setVisible(bool visible);
    void setSuspendUpdate(bool suspendUpdate);
    void setSmoothNormals(bool smoothNormals, bool deferReload);
    void setShowCreditsOnScreen(bool showCreditsOnScreen, bool deferReload);
    void setPointSize(double pointSize, bool deferReload);
    void setMaterialPath(const std::string& materialPath, bool deferReload);
    void setDisplayColorAndOpacity(const glm::dvec3& displayColor, double displayOpacity);

    void updateRasterOverlayAlpha(uint64_t rasterOverlayIndex, double alpha);
    void updateShaderInput(const std::string& shaderPath, const std::string& attributeName);
    void updateTransform(const glm::dmat4& ecefToPrimWorldTransform);

    void onUpdateFrame(const std::vector<Cesium3DTilesSelection::ViewState>& viewStates, bool waitForLoadingTiles);

  private:
    void updateView(const std::vector<Cesium3DTilesSelection::ViewState>& viewStates, bool waitForLoadingTiles);
    void updateLoadStatus();

    void destroyNativeTileset();

    std::unique_ptr<Cesium3DTilesSelection::Tileset> _pTileset;
    std::shared_ptr<SubsystemPrepareRendererResources> _pPrepareRendererResources;
    const Cesium3DTilesSelection::ViewUpdateResult* _pViewUpdateResult;

    Context* _pContext;
    std::string _path;
    std::string _name;
    int64_t _tilesetId;

    TilesetSourceType _sourceType;
    std::string _url;
    int64_t _ionAssetId;
    CesiumIonClient::Token _ionAccessToken;
    std::string _ionApiUrl;
    std::vector<std::string> _rasterOverlayPaths;
    CesiumGeospatial::Ellipsoid _ellipsoid;

    bool _visible{true};
    bool _suspendUpdate{false};
    bool _smoothNormals{false};
    double _pointSize{1.0};
    std::string _materialPath;
    glm::dvec3 _displayColor{1.0};
    double _displayOpacity{1.0};

    glm::dmat4 _ecefToPrimWorldTransform{};
    Cesium3DTilesSelection::TilesetViewGroup _viewGroup;
    bool _activeLoading{false};
};

} // namespace cesium::omniverse
