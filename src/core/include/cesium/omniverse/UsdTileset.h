#pragma once

#include "cesium/omniverse/TilesetSourceType.h"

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
struct TilesetOptions;
struct ViewState;
} // namespace Cesium3DTilesSelection

namespace CesiumGeometry {
class OrientedBoundingBox;
}

namespace CesiumGeospatial {
class Ellipsoid;
}

namespace CesiumIonClient {
struct Token;
}

namespace cesium::omniverse {

class CesiumTileset;
class UsdManager;
struct Viewport;

class UsdTileset {
  public:
    UsdTileset(UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdTileset() = default;
    UsdTileset(const UsdTileset&) = delete;
    UsdTileset& operator=(const UsdTileset&) = delete;
    UsdTileset(UsdTileset&&) noexcept = default;
    UsdTileset& operator=(UsdTileset&&) noexcept = default;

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

    struct OnUpdateFrameResult {
        bool visible;
        const glm::dmat4& ecefToPrimWorldTransform;
        const std::vector<Cesium3DTilesSelection::ViewState>& viewStates;
    };

    std::optional<UsdTileset::OnUpdateFrameResult>
    onUpdateFrame(const std::span<const Viewport>& viewports, const CesiumGeometry::OrientedBoundingBox& ecefObb);

  private:
    bool getVisibility();
    const glm::dmat4& updateTransform(const CesiumGeometry::OrientedBoundingBox& ecefObb);
    [[nodiscard]] const std::vector<Cesium3DTilesSelection::ViewState>&
    updateViewStates(const std::span<const Viewport>& viewports);
    [[nodiscard]] bool updateExtent(const CesiumGeometry::OrientedBoundingBox& ecefObb) const;

    UsdManager* _pUsdManager;
    pxr::SdfPath _path;

    std::vector<Cesium3DTilesSelection::ViewState> _viewStates;
    bool _extentSet{false};

    glm::dmat4 _ecefToPrimWorldTransform{};
};

} // namespace cesium::omniverse
