#pragma once

#include <Cesium3DTilesSelection/TilesetViewGroup.h>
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
class Tileset;
class ViewState;
class ViewUpdateResult;
} // namespace Cesium3DTilesSelection

namespace CesiumRasterOverlays {
class RasterOverlay;
}

namespace CesiumGeospatial {
class Ellipsoid;
}

namespace CesiumGltf {
struct Model;
}

namespace CesiumIonClient {
struct Token;
}

namespace cesium::omniverse {

class Context;
class OmniRasterOverlay;
class SubsystemPrepareRendererResources;
struct TilesetStatistics;
struct Viewport;

enum TilesetSourceType {
    ION,
    URL,
};

class CesiumTileset {
  public:
    CesiumTileset(Context* pContext, const pxr::SdfPath& path, int64_t tilesetId);
    ~CesiumTileset();
    CesiumTileset(const CesiumTileset&) = delete;
    CesiumTileset& operator=(const CesiumTileset&) = delete;
    CesiumTileset(CesiumTileset&&) noexcept = default;
    CesiumTileset& operator=(CesiumTileset&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] int64_t getTilesetId() const;
    [[nodiscard]] TilesetStatistics getStatistics() const;

    void updateTilesetOptions();

    void reload();
    [[nodiscard]] pxr::SdfPath getRasterOverlayPathIfExists(const CesiumRasterOverlays::RasterOverlay& rasterOverlay);
    void updateRasterOverlayAlpha(const pxr::SdfPath& rasterOverlayPath);
    void updateShaderInput(const pxr::SdfPath& shaderPath, const pxr::TfToken& attributeName);
    void updateDisplayColorAndOpacity();
    void addRasterOverlayIfExists(const OmniRasterOverlay* overlay);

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
    int64_t _tilesetId;
    glm::dmat4 _ecefToPrimWorldTransform{};
    std::vector<Cesium3DTilesSelection::ViewState> _viewStates;
    Cesium3DTilesSelection::TilesetViewGroup _viewGroup;
    bool _extentSet{false};
    bool _activeLoading{false};
};

} // namespace cesium::omniverse
