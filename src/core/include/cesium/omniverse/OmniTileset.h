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

class UsdManager;
class OmniRasterOverlay;
class SubsystemPrepareRendererResources;
struct TilesetStatistics;
struct Viewport;

enum TilesetSourceType {
    ION,
    URL,
};

class OmniTileset {
  public:
    OmniTileset(UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~OmniTileset() = default;
    OmniTileset(const OmniTileset&) = delete;
    OmniTileset& operator=(const OmniTileset&) = delete;
    OmniTileset(OmniTileset&&) noexcept = default;
    OmniTileset& operator=(OmniTileset&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] const CesiumGeospatial::Ellipsoid& getEllipsoid() const;
    [[nodiscard]] TilesetSourceType getSourceType() const;
    [[nodiscard]] std::string getUrl() const;
    [[nodiscard]] int64_t getIonAssetId() const;
    [[nodiscard]] CesiumIonClient::Token getIonAccessToken() const;
    [[nodiscard]] std::string getIonApiUrl() const;
    [[nodiscard]] pxr::SdfPath getResolvedIonServerPath() const;
    [[nodiscard]] double getMaximumScreenSpaceError() const;
    [[nodiscard]] bool getPreloadAncestors() const;
    [[nodiscard]] bool getPreloadSiblings() const;
    [[nodiscard]] bool getForbidHoles() const;
    [[nodiscard]] uint32_t getMaximumSimultaneousTileLoads() const;
    [[nodiscard]] uint64_t getMaximumCachedBytes() const;
    [[nodiscard]] uint32_t getLoadingDescendantLimit() const;
    [[nodiscard]] bool getEnableFrustumCulling() const;
    [[nodiscard]] bool getEnableFogCulling() const;
    [[nodiscard]] bool getEnforceCulledScreenSpaceError() const;
    [[nodiscard]] double getMainThreadLoadingTimeLimit() const;
    [[nodiscard]] double getCulledScreenSpaceError() const;
    [[nodiscard]] bool getSuspendUpdate() const;
    [[nodiscard]] bool getSmoothNormals() const;
    [[nodiscard]] bool getShowCreditsOnScreen() const;
    [[nodiscard]] pxr::SdfPath getResolvedGeoreferencePath() const;
    [[nodiscard]] pxr::SdfPath getMaterialPath() const;
    [[nodiscard]] glm::dvec3 getDisplayColor() const;
    [[nodiscard]] double getDisplayOpacity() const;
    [[nodiscard]] std::vector<pxr::SdfPath> getRasterOverlayPaths() const;
    [[nodiscard]] double getPointSize() const;

  private:
    UsdManager* _pUsdManager;
    pxr::SdfPath _path;
};

} // namespace cesium::omniverse
