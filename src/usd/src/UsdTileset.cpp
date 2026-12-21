#include "cesium/omniverse/UsdTileset.h"

#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdGeoreference.h"
#include "cesium/omniverse/UsdIonServer.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"
#include "cesium/omniverse/Viewport.h"

#include <Cesium3DTiles/BoundingVolume.h>
#include <Cesium3DTilesSelection/Tileset.h>
#include <Cesium3DTilesSelection/TilesetOptions.h>
#include <Cesium3DTilesSelection/ViewState.h>
#include <CesiumGeometry/OrientedBoundingBox.h>
#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumIonClient/Token.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/rasterOverlay.h>
#include <CesiumUsdSchemas/tileset.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

UsdTileset::UsdTileset(UsdManager* pUsdManager, const pxr::SdfPath& path)
    : _pUsdManager(pUsdManager)
    , _path(path) {}

const pxr::SdfPath& UsdTileset::getPath() const {
    return _path;
}

const CesiumGeospatial::Ellipsoid& UsdTileset::getEllipsoid() const {
    const auto georeferencePath = getResolvedGeoreferencePath();
    if (georeferencePath.IsEmpty()) {
        return CesiumGeospatial::Ellipsoid::WGS84;
    }

    const auto pGeoreference = _pUsdManager->getAssetRegistry().getGeoreference(georeferencePath);
    if (!pGeoreference) {
        return CesiumGeospatial::Ellipsoid::WGS84;
    }

    return pGeoreference->getEllipsoid();
}

TilesetSourceType UsdTileset::getSourceType() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return TilesetSourceType::ION;
    }

    pxr::TfToken sourceType;
    cesiumTileset.GetSourceTypeAttr().Get(&sourceType);

    if (sourceType == pxr::CesiumTokens->url) {
        return TilesetSourceType::URL;
    }

    return TilesetSourceType::ION;
}

std::string UsdTileset::getUrl() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return "";
    }

    std::string url;
    cesiumTileset.GetUrlAttr().Get(&url);

    return url;
}

int64_t UsdTileset::getIonAssetId() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 0;
    }

    int64_t ionAssetId;
    cesiumTileset.GetIonAssetIdAttr().Get(&ionAssetId);

    return ionAssetId;
}

CesiumIonClient::Token UsdTileset::getIonAccessToken() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return {};
    }

    std::string ionAccessToken;
    cesiumTileset.GetIonAccessTokenAttr().Get(&ionAccessToken);

    if (!ionAccessToken.empty()) {
        CesiumIonClient::Token t;
        t.token = ionAccessToken;
        return t;
    }

    const auto ionServerPath = getResolvedIonServerPath();

    if (ionServerPath.IsEmpty()) {
        return {};
    }

    const auto pIonServer = _pUsdManager->getAssetRegistry().getIonServer(ionServerPath);

    if (!pIonServer) {
        return {};
    }

    return pIonServer->getToken();
}

std::string UsdTileset::getIonApiUrl() const {
    const auto ionServerPath = getResolvedIonServerPath();

    if (ionServerPath.IsEmpty()) {
        return {};
    }

    const auto pIonServer = _pUsdManager->getAssetRegistry().getIonServer(ionServerPath);

    if (!pIonServer) {
        return {};
    }

    return pIonServer->getIonServerApiUrl();
}

pxr::SdfPath UsdTileset::getResolvedIonServerPath() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return {};
    }

    pxr::SdfPathVector targets;
    cesiumTileset.GetIonServerBindingRel().GetForwardedTargets(&targets);

    if (!targets.empty()) {
        return targets.front();
    }

    // Fall back to using the first ion server if there's no explicit binding
    const auto pIonServer = _pUsdManager->getAssetRegistry().getFirstIonServer();
    if (pIonServer) {
        return pIonServer->getPath();
    }

    return {};
}

double UsdTileset::getMaximumScreenSpaceError() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 16.0;
    }

    float maximumScreenSpaceError;
    cesiumTileset.GetMaximumScreenSpaceErrorAttr().Get(&maximumScreenSpaceError);

    return static_cast<double>(maximumScreenSpaceError);
}

bool UsdTileset::getPreloadAncestors() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return true;
    }

    bool preloadAncestors;
    cesiumTileset.GetPreloadAncestorsAttr().Get(&preloadAncestors);

    return preloadAncestors;
}

bool UsdTileset::getPreloadSiblings() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return true;
    }

    bool preloadSiblings;
    cesiumTileset.GetPreloadSiblingsAttr().Get(&preloadSiblings);

    return preloadSiblings;
}

bool UsdTileset::getForbidHoles() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return false;
    }

    bool forbidHoles;
    cesiumTileset.GetForbidHolesAttr().Get(&forbidHoles);

    return forbidHoles;
}

uint32_t UsdTileset::getMaximumSimultaneousTileLoads() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 20;
    }

    uint32_t maximumSimultaneousTileLoads;
    cesiumTileset.GetMaximumSimultaneousTileLoadsAttr().Get(&maximumSimultaneousTileLoads);

    return maximumSimultaneousTileLoads;
}

uint64_t UsdTileset::getMaximumCachedBytes() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 536870912;
    }

    uint64_t maximumCachedBytes;
    cesiumTileset.GetMaximumCachedBytesAttr().Get(&maximumCachedBytes);

    return maximumCachedBytes;
}

uint32_t UsdTileset::getLoadingDescendantLimit() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 20;
    }

    uint32_t loadingDescendantLimit;
    cesiumTileset.GetLoadingDescendantLimitAttr().Get(&loadingDescendantLimit);

    return loadingDescendantLimit;
}

bool UsdTileset::getEnableFrustumCulling() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return true;
    }

    bool enableFrustumCulling;
    cesiumTileset.GetEnableFrustumCullingAttr().Get(&enableFrustumCulling);

    return enableFrustumCulling;
}

bool UsdTileset::getEnableFogCulling() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return true;
    }

    bool enableFogCulling;
    cesiumTileset.GetEnableFogCullingAttr().Get(&enableFogCulling);

    return enableFogCulling;
}

bool UsdTileset::getEnforceCulledScreenSpaceError() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return true;
    }

    bool enforceCulledScreenSpaceError;
    cesiumTileset.GetEnforceCulledScreenSpaceErrorAttr().Get(&enforceCulledScreenSpaceError);

    return enforceCulledScreenSpaceError;
}

double UsdTileset::getMainThreadLoadingTimeLimit() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 0.0;
    }

    float mainThreadLoadingTimeLimit;
    cesiumTileset.GetMainThreadLoadingTimeLimitAttr().Get(&mainThreadLoadingTimeLimit);

    return static_cast<double>(mainThreadLoadingTimeLimit);
}

double UsdTileset::getCulledScreenSpaceError() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 64.0;
    }

    float culledScreenSpaceError;
    cesiumTileset.GetCulledScreenSpaceErrorAttr().Get(&culledScreenSpaceError);

    return static_cast<double>(culledScreenSpaceError);
}

bool UsdTileset::getSuspendUpdate() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return false;
    }

    bool suspendUpdate;
    cesiumTileset.GetSuspendUpdateAttr().Get(&suspendUpdate);

    return suspendUpdate;
}

bool UsdTileset::getSmoothNormals() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return false;
    }

    bool smoothNormals;
    cesiumTileset.GetSmoothNormalsAttr().Get(&smoothNormals);

    return smoothNormals;
}

bool UsdTileset::getShowCreditsOnScreen() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return false;
    }

    bool showCreditsOnScreen;
    cesiumTileset.GetShowCreditsOnScreenAttr().Get(&showCreditsOnScreen);

    return showCreditsOnScreen;
}

pxr::SdfPath UsdTileset::getResolvedGeoreferencePath() const {
    const auto pGlobeAnchor = _pUsdManager->getAssetRegistry().getGlobeAnchor(_path);
    if (pGlobeAnchor) {
        // The georeference math has already happened in UsdGlobeAnchor, so this prevents it from happening again.
        // By returning an empty path any ecefTo or toEcef conversions are really conversions to and from tile world
        // space, which for non-georeferenced tilesets is some local coordinate system.
        return {};
    }

    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return {};
    }

    pxr::SdfPathVector targets;
    cesiumTileset.GetGeoreferenceBindingRel().GetForwardedTargets(&targets);

    if (!targets.empty()) {
        return targets.front();
    }

    // Fall back to using the first georeference if there's no explicit binding
    const auto pGeoreference = _pUsdManager->getAssetRegistry().getFirstGeoreference();
    if (pGeoreference) {
        return pGeoreference->getPath();
    }

    return {};
}

pxr::SdfPath UsdTileset::getMaterialPath() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    const auto materialBindingApi = pxr::UsdShadeMaterialBindingAPI(cesiumTileset);
    if (!UsdUtil::isSchemaValid(materialBindingApi)) {
        return {};
    }

    const auto materialBinding = materialBindingApi.GetDirectBinding();
    const auto& materialPath = materialBinding.GetMaterialPath();

    return materialPath;
}

glm::dvec3 UsdTileset::getDisplayColor() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return {1.0, 1.0, 1.0};
    }

    pxr::VtVec3fArray displayColorArray;
    cesiumTileset.GetDisplayColorAttr().Get(&displayColorArray);

    if (displayColorArray.size() == 0) {
        return {1.0, 1.0, 1.0};
    }

    const auto& displayColor = displayColorArray[0];
    return {
        static_cast<double>(displayColor[0]),
        static_cast<double>(displayColor[1]),
        static_cast<double>(displayColor[2]),
    };
}

double UsdTileset::getDisplayOpacity() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 1.0;
    }

    pxr::VtFloatArray displayOpacityArray;
    cesiumTileset.GetDisplayOpacityAttr().Get(&displayOpacityArray);

    if (displayOpacityArray.size() == 0) {
        return 1.0;
    }

    return static_cast<double>(displayOpacityArray[0]);
}

std::vector<pxr::SdfPath> UsdTileset::getRasterOverlayPaths() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return {};
    }

    pxr::SdfPathVector targets;
    cesiumTileset.GetRasterOverlayBindingRel().GetForwardedTargets(&targets);

    return targets;
}

double UsdTileset::getPointSize() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return 1.0;
    }

    float pointSize;
    cesiumTileset.GetPointSizeAttr().Get(&pointSize);

    return static_cast<double>(pointSize);
}

std::optional<UsdTileset::OnUpdateFrameResult> UsdTileset::onUpdateFrame(
    const std::span<const Viewport>& viewports,
    const CesiumGeometry::OrientedBoundingBox& ecefObb) {
    if (!UsdUtil::primExists(_pUsdManager->getUsdStage(), _path)) {
        // TfNotice can be slow, and sometimes we get a frame or two before we actually get a chance to react on it.
        // This guard prevents us from crashing if the prim no longer exists.
        return std::nullopt;
    }

    auto visible = getVisibility();
    const auto& ecefToPrimWorldTransform = updateTransform(ecefObb);
    const auto& viewStates = updateViewStates(viewports);

    if (!_extentSet) {
        _extentSet = updateExtent(ecefObb);
    }

    return std::make_optional(UsdTileset::OnUpdateFrameResult{
        .visible = visible,
        .ecefToPrimWorldTransform = ecefToPrimWorldTransform,
        .viewStates = viewStates,
    });
}

bool UsdTileset::getVisibility() {
    return UsdUtil::isPrimVisible(_pUsdManager->getUsdStage(), _path);
}

const glm::dmat4& UsdTileset::updateTransform(const CesiumGeometry::OrientedBoundingBox& ecefObb) {
    // computeEcefToPrimWorldTransform is a slightly expensive operation to do every frame but it is simple
    // and exhaustive; it reacts to USD scene graph changes, up-axis changes, meters-per-unit changes, and georeference
    // origin changes without us needing to subscribe to any events.
    //
    // The faster approach would be to subscribe to change events for _worldPosition, _worldOrientation, _worldScale.
    // Alternatively, we could register a listener with Tf::Notice but this has the downside of only notifying us
    // about changes to the current prim and not its ancestor prims. Also Tf::Notice may notify us in a thread other
    // than the main thread and we would have to be careful to synchronize updates to Fabric in the main thread.
    const auto georeferencePath = getResolvedGeoreferencePath();
    const auto ecefToPrimWorldTransform =
        UsdUtil::computeEcefToPrimWorldTransform(*_pUsdManager, georeferencePath, _path);

    if (ecefToPrimWorldTransform != _ecefToPrimWorldTransform) {
        _ecefToPrimWorldTransform = ecefToPrimWorldTransform;
        _extentSet = updateExtent(ecefObb);
    }

    return _ecefToPrimWorldTransform;
}

const std::vector<Cesium3DTilesSelection::ViewState>&
UsdTileset::updateViewStates(const std::span<const Viewport>& viewports) {
    const auto georeferencePath = getResolvedGeoreferencePath();

    _viewStates.clear();

    for (const auto& viewport : viewports) {
        _viewStates.push_back(
            UsdUtil::computeViewState(*_pUsdManager, georeferencePath, _path, viewport, getEllipsoid()));
    }

    return _viewStates;
}

bool UsdTileset::updateExtent(const CesiumGeometry::OrientedBoundingBox& ecefObb) const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pUsdManager->getUsdStage(), _path);
    const auto boundable = pxr::UsdGeomBoundable(cesiumTileset);
    if (!UsdUtil::isSchemaValid(boundable)) {
        return false;
    }

    const auto georeferencePath = getResolvedGeoreferencePath();
    const auto ecefToStageTransform = UsdUtil::computeEcefToStageTransform(*_pUsdManager, georeferencePath);
    const auto primObb = ecefObb.transform(ecefToStageTransform);
    const auto primAabb = primObb.toAxisAligned();

    const auto bottomLeft = glm::dvec3(primAabb.minimumX, primAabb.minimumY, primAabb.minimumZ);
    const auto topRight = glm::dvec3(primAabb.maximumX, primAabb.maximumY, primAabb.maximumZ);

    pxr::VtArray<pxr::GfVec3f> extent = {
        UsdUtil::glmToUsdVector(glm::fvec3(bottomLeft)),
        UsdUtil::glmToUsdVector(glm::fvec3(topRight)),
    };

    boundable.GetExtentAttr().Set(extent);
    return true;
}

} // namespace cesium::omniverse
