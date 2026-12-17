#pragma once

#include "cesium/omniverse/TilesetSourceType.h"

#include <Cesium3DTilesSelection/ITileExcluder.h>
#include <Cesium3DTilesSelection/TilesetOptions.h>
#include <Cesium3DTilesSelection/TilesetViewGroup.h>
#include <CesiumGeospatial/Ellipsoid.h>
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
class Context;
class SubsystemPrepareRendererResources;
struct TilesetStatistics;
struct Viewport;

class CesiumTileset {
  public:
    CesiumTileset(
        Context* pContext,
        const pxr::SdfPath& path,
        const std::string& name,
        int64_t tilesetId,
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<pxr::SdfPath>& rasterOverlayPaths,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);
    ~CesiumTileset();
    CesiumTileset(const CesiumTileset&) = delete;
    CesiumTileset& operator=(const CesiumTileset&) = delete;
    CesiumTileset(CesiumTileset&&) noexcept = default;
    CesiumTileset& operator=(CesiumTileset&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] const std::string& getName() const;
    [[nodiscard]] int64_t getTilesetId() const;
    [[nodiscard]] TilesetStatistics getStatistics() const;

    void reset(
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<pxr::SdfPath>& rasterOverlayPaths,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);

    void reload();

    const Cesium3DTilesSelection::Tileset& getNativeTileset() const;
    Cesium3DTilesSelection::Tileset& getNativeTileset();

    std::vector<pxr::SdfPath> getRasterOverlayPaths() const;
    pxr::SdfPath getRasterOverlayPathIfExists(const CesiumRasterOverlays::RasterOverlay& rasterOverlay);

    bool getSmoothNormals() const;
    double getPointSize() const;
    const pxr::SdfPath& getMaterialPath() const;
    const glm::dvec3& getDisplayColor() const;
    double getDisplayOpacity() const;
    const glm::dmat4& getEcefToPrimWorldTransform() const;

    void setVisible(bool visible);
    void setSuspendUpdate(bool suspendUpdate);
    void setSmoothNormals(bool smoothNormals, bool deferReload);
    void setShowCreditsOnScreen(bool showCreditsOnScreen, bool deferReload);
    void setPointSize(double pointSize, bool deferReload);
    void setMaterialPath(const pxr::SdfPath& materialPath, bool deferReload);
    void setDisplayColorAndOpacity(const glm::dvec3& displayColor, double displayOpacity);

    void updateRasterOverlayAlpha(uint64_t rasterOverlayIndex, double alpha);
    void updateShaderInput(const pxr::SdfPath& shaderPath, const pxr::TfToken& attributeName);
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
    pxr::SdfPath _path;
    std::string _name;
    int64_t _tilesetId;

    TilesetSourceType _sourceType;
    std::string _url;
    int64_t _ionAssetId;
    CesiumIonClient::Token _ionAccessToken;
    std::string _ionApiUrl;
    std::vector<pxr::SdfPath> _rasterOverlayPaths;
    CesiumGeospatial::Ellipsoid _ellipsoid;

    bool _visible{true};
    bool _suspendUpdate{false};
    bool _smoothNormals{false};
    double _pointSize{1.0};
    pxr::SdfPath _materialPath;
    glm::dvec3 _displayColor{1.0};
    double _displayOpacity{1.0};

    glm::dmat4 _ecefToPrimWorldTransform{};
    Cesium3DTilesSelection::TilesetViewGroup _viewGroup;
    bool _activeLoading{false};
};

} // namespace cesium::omniverse
