#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/IBroadcast.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/SubsystemPrepareRendererResources.h"
#include "cesium/omniverse/TilesetStatistics.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdCartographicPolygon.h"
#include "cesium/omniverse/UsdGeoreference.h"
#include "cesium/omniverse/UsdGlobeAnchor.h"
#include "cesium/omniverse/UsdIonServer.h"
#include "cesium/omniverse/UsdPolygonRasterOverlay.h"
#include "cesium/omniverse/UsdRasterOverlay.h"
#include "cesium/omniverse/UsdTileset.h"
#include "cesium/omniverse/UsdUtil.h"
#include "cesium/omniverse/Viewport.h"

#ifdef CESIUM_OMNI_MSVC
#pragma push_macro("OPAQUE")
#undef OPAQUE
#endif

#include <Cesium3DTilesSelection/Tileset.h>
#include <Cesium3DTilesSelection/ViewState.h>
#include <Cesium3DTilesSelection/ViewUpdateResult.h>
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
#include <pxr/usd/usdGeom/boundable.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

UsdTileset::UsdTileset(UsdManager* pUsdManager, const pxr::SdfPath& path, int64_t tilesetId)
    : _pUsdManager(pUsdManager)
    , _path(path)
    , _tilesetId(tilesetId) {
    reload();
}

UsdTileset::~UsdTileset() {
    destroyNativeTileset();
}

const pxr::SdfPath& UsdTileset::getPath() const {
    return _path;
}

int64_t UsdTileset::getTilesetId() const {
    return _tilesetId;
}

TilesetStatistics UsdTileset::getStatistics() const {
    TilesetStatistics statistics;

    statistics.tilesetCachedBytes = static_cast<uint64_t>(_pTileset->getTotalDataBytes());
    statistics.tilesLoaded = static_cast<uint64_t>(_pTileset->getNumberOfTilesLoaded());

    if (_pViewUpdateResult) {
        statistics.tilesVisited = static_cast<uint64_t>(_pViewUpdateResult->tilesVisited);
        statistics.culledTilesVisited = static_cast<uint64_t>(_pViewUpdateResult->culledTilesVisited);
        statistics.tilesRendered = static_cast<uint64_t>(_pViewUpdateResult->tilesToRenderThisFrame.size());
        statistics.tilesCulled = static_cast<uint64_t>(_pViewUpdateResult->tilesCulled);
        statistics.maxDepthVisited = static_cast<uint64_t>(_pViewUpdateResult->maxDepthVisited);
        statistics.tilesLoadingWorker = static_cast<uint64_t>(_pViewUpdateResult->workerThreadTileLoadQueueLength);
        statistics.tilesLoadingMain = static_cast<uint64_t>(_pViewUpdateResult->mainThreadTileLoadQueueLength);
    }

    return statistics;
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
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pContext->getUsdStage(), _path);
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
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pContext->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumTileset)) {
        return "";
    }

    std::string url;
    cesiumTileset.GetUrlAttr().Get(&url);

    return url;
}

int64_t UsdTileset::getIonAssetId() const {
    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pContext->getUsdStage(), _path);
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

void UsdTileset::updateRasterOverlayAlpha(const pxr::SdfPath& rasterOverlayPath) {
    const auto rasterOverlayPaths = getRasterOverlayPaths();
    const auto rasterOverlayIndex = CppUtil::indexOf(rasterOverlayPaths, rasterOverlayPath);

    if (rasterOverlayIndex == rasterOverlayPaths.size()) {
        return;
    }

    const auto pRasterOverlay = _pContext->getAssetRegistry().getRasterOverlay(rasterOverlayPath);

    if (!pRasterOverlay) {
        return;
    }

    const auto alpha = glm::clamp(pRasterOverlay->getAlpha(), 0.0, 1.0);

    _pContext->getSubsystem().updateRasterOverlayAlpha(*_pTileset.get(), rasterOverlayIndex, alpha);
}

void UsdTileset::updateDisplayColorAndOpacity() {
    const auto displayColor = getDisplayColor();
    const auto displayOpacity = getDisplayOpacity();

    _pContext->getSubsystem().updateDisplayColorAndOpacity(*_pTileset.get(), displayColor, displayOpacity);
}

void UsdTileset::updateShaderInput(const pxr::SdfPath& shaderPath, const pxr::TfToken& attributeName) {
    _pContext->getSubsystem().updateShaderInput(*_pTileset.get(), shaderPath, attributeName);
}

void UsdTileset::onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles) {
    if (!UsdUtil::primExists(_pContext->getUsdStage(), _path)) {
        // TfNotice can be slow, and sometimes we get a frame or two before we actually get a chance to react on it.
        // This guard prevents us from crashing if the prim no longer exists.
        return;
    }

    updateTransform();
    updateView(viewports, waitForLoadingTiles);

    if (!_extentSet) {
        _extentSet = updateExtent();
    }

    updateLoadStatus();
}

void UsdTileset::updateTransform() {
    // computeEcefToPrimWorldTransform is a slightly expensive operation to do every frame but it is simple
    // and exhaustive; it reacts to USD scene graph changes, up-axis changes, meters-per-unit changes, and georeference
    // origin changes without us needing to subscribe to any events.
    //
    // The faster approach would be to subscribe to change events for _worldPosition, _worldOrientation, _worldScale.
    // Alternatively, we could register a listener with Tf::Notice but this has the downside of only notifying us
    // about changes to the current prim and not its ancestor prims. Also Tf::Notice may notify us in a thread other
    // than the main thread and we would have to be careful to synchronize updates to Fabric in the main thread.
    const auto georeferencePath = getResolvedGeoreferencePath();
    const auto ecefToPrimWorldTransform = UsdUtil::computeEcefToPrimWorldTransform(*_pContext, georeferencePath, _path);

    // Check for transform changes and update prims accordingly
    if (ecefToPrimWorldTransform != _ecefToPrimWorldTransform) {
        _ecefToPrimWorldTransform = ecefToPrimWorldTransform;
        _pContext->getSubsystem().setTilesetTransform(_tilesetId, ecefToPrimWorldTransform);
        _extentSet = updateExtent();
    }
}

void UsdTileset::updateView(const std::span<const Viewport>& viewports, bool waitForLoadingTiles) {
    const auto visible = UsdUtil::isPrimVisible(_pContext->getUsdStage(), _path);

    if (visible && !getSuspendUpdate()) {
        // Go ahead and select some tiles
        const auto georeferencePath = getResolvedGeoreferencePath();

        _viewStates.clear();
        for (const auto& viewport : viewports) {
            _viewStates.push_back(
                UsdUtil::computeViewState(*_pContext, georeferencePath, _path, viewport, getEllipsoid()));
        }

        if (waitForLoadingTiles) {
            _pViewUpdateResult = &_pTileset->updateViewGroupOffline(_viewGroup, _viewStates);
        } else {
            _pViewUpdateResult = &_pTileset->updateViewGroup(_viewGroup, _viewStates);
        }

        _pTileset->loadTiles();
    }

    if (!_pViewUpdateResult) {
        // No tiles have ever been selected. Return early.
        return;
    }

    // Hide tiles that we no longer need
    for (const auto& pTile : _pViewUpdateResult->tilesFadingOut) {
        if (pTile->getState() == Cesium3DTilesSelection::TileLoadState::Done) {
            const auto pRenderContent = pTile->getContent().getRenderContent();
            if (pRenderContent) {
                const auto pRenderResources = pRenderContent->getRenderResources();
                if (pRenderResources) {
                    _pContext->getSubsystem().setContentVisiblity(pRenderResources, false);
                }
            }
        }
    }

    // Update visibility for selected tiles
    for (const auto& pTile : _pViewUpdateResult->tilesToRenderThisFrame) {
        if (pTile->getState() == Cesium3DTilesSelection::TileLoadState::Done) {
            const auto pRenderContent = pTile->getContent().getRenderContent();
            if (pRenderContent) {
                const auto pRenderResources = pRenderContent->getRenderResources();
                if (pRenderResources) {
                    _pContext->getSubsystem().setContentVisiblity(pRenderResources, visible);
                }
            }
        }
    }
}

bool UsdTileset::updateExtent() {
    const auto pRootTile = _pTileset->getRootTile();
    if (!pRootTile) {
        return false;
    }

    const auto cesiumTileset = UsdUtil::getCesiumTileset(_pContext->getUsdStage(), _path);
    const auto boundable = pxr::UsdGeomBoundable(cesiumTileset);
    if (!UsdUtil::isSchemaValid(boundable)) {
        return false;
    }

    const auto& boundingVolume = pRootTile->getBoundingVolume();
    const auto ecefObb = Cesium3DTiles::getOrientedBoundingBoxFromBoundingVolume(boundingVolume, getEllipsoid());
    const auto georeferencePath = getResolvedGeoreferencePath();
    const auto ecefToStageTransform = UsdUtil::computeEcefToStageTransform(*_pContext, georeferencePath);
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

void UsdTileset::updateLoadStatus() {
    const auto loadProgress = _pTileset->computeLoadProgress();

    if (loadProgress < 100.0f) {
        _activeLoading = true;
    } else if (_activeLoading) {
        _pContext->getSubsystem().getBroadcast().tilesetLoaded(_path);
        _activeLoading = false;
    }
}

void UsdTileset::destroyNativeTileset() {
    if (_pTileset) {
        // Remove raster overlays before the native tileset is destroyed
        // See comment above _pLoadedTiles in RasterOverlayCollection.h
        while (_pTileset->getOverlays().size() > 0) {
            _pTileset->getOverlays().remove(*_pTileset->getOverlays().begin());
        }
    }

    if (_pPrepareRendererResources) {
        _pPrepareRendererResources->detachTileset();
    }

    _pTileset = nullptr;
    _pPrepareRendererResources = nullptr;
}

void UsdTileset::addRasterOverlayIfExists(const UsdRasterOverlay* pUsdRasterOverlay) {
    const auto pNativeRasterOverlay = pUsdRasterOverlay->getRasterOverlay();
    if (pNativeRasterOverlay) {
        _pTileset->getOverlays().add(pNativeRasterOverlay);
    }
}

} // namespace cesium::omniverse
