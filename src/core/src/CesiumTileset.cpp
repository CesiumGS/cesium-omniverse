#include "cesium/omniverse/CesiumTileset.h"

#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/CesiumAssetRegistry.h"
#include "cesium/omniverse/CesiumPolygonRasterOverlay.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/IBroadcast.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/OmniCartographicPolygon.h"
#include "cesium/omniverse/OmniGeoreference.h"
#include "cesium/omniverse/OmniGlobeAnchor.h"
#include "cesium/omniverse/OmniIonServer.h"
#include "cesium/omniverse/OmniPolygonRasterOverlay.h"
#include "cesium/omniverse/OmniRasterOverlay.h"
#include "cesium/omniverse/SubsystemPrepareRendererResources.h"
#include "cesium/omniverse/TilesetStatistics.h"
#include "cesium/omniverse/UsdUtil.h"
#include "cesium/omniverse/Viewport.h"

#include <Cesium3DTilesSelection/ITileExcluder.h>
#include <CesiumRasterOverlays/RasterOverlay.h>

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

CesiumTileset::CesiumTileset(
    Context* pContext,
    const pxr::SdfPath& path,
    const pxr::TfToken& name,
    int64_t tilesetId,
    TilesetSourceType sourceType,
    const std::string& url,
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const std::vector<pxr::SdfPath>& rasterOverlayPaths,
    const Cesium3DTilesSelection::TilesetOptions& tilesetOptions)
    : _pContext(pContext)
    , _path(path)
    , _name(name)
    , _tilesetId(tilesetId) {
    reload(sourceType, url, ionAssetId, ionAccessToken, ionApiUrl, rasterOverlayPaths, tilesetOptions);
}

CesiumTileset::~CesiumTileset() {
    destroyNativeTileset();
}

const pxr::SdfPath& CesiumTileset::getPath() const {
    return _path;
}

int64_t CesiumTileset::getTilesetId() const {
    return _tilesetId;
}

TilesetStatistics CesiumTileset::getStatistics() const {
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

void CesiumTileset::reload(
    TilesetSourceType sourceType,
    const std::string& url,
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const std::vector<CesiumRasterOverlays::RasterOverlay*>& rasterOverlays,
    const Cesium3DTilesSelection::TilesetOptions& tilesetOptions) {
    destroyNativeTileset();

    _pPrepareRendererResources = _pContext->getSubsystem().createPrepareRendererResources(_pContext, this);
    const auto externals = Cesium3DTilesSelection::TilesetExternals{
        _pContext->getAssetAccessor(),
        _pPrepareRendererResources,
        _pContext->getAsyncSystem(),
        _pContext->getCreditSystem(),
        _pContext->getLogger()};

    Cesium3DTilesSelection::TilesetOptions options = tilesetOptions;

    options.loadErrorCallback = [this, path = _path, ionAssetId, name = _name](
                                    const Cesium3DTilesSelection::TilesetLoadFailureDetails& error) {
        // Check for a 401 connecting to Cesium ion, which means the token is invalid
        // (or perhaps the asset ID is). Also check for a 404, because ion returns 404
        // when the token is valid but not authorized for the asset.
        if (error.type == Cesium3DTilesSelection::TilesetLoadType::CesiumIon &&
            (error.statusCode == 401 || error.statusCode == 404)) {
            _pContext->getSubsystem().getBroadcast().showTroubleshooter(path, ionAssetId, name, 0, "", error.message);
        }

        _pContext->getLogger()->error(error.message);
    };

    _pViewUpdateResult = nullptr;
    _extentSet = false;
    _activeLoading = false;

    switch (sourceType) {
        case TilesetSourceType::ION:
            if (ionAssetId <= 0 || ionApiUrl.empty()) {
                _pTileset = std::make_unique<Cesium3DTilesSelection::Tileset>(externals, 0, "", options);
            } else {
                _pTileset = std::make_unique<Cesium3DTilesSelection::Tileset>(
                    externals, ionAssetId, ionAccessToken.token, options, ionApiUrl);
            }
            break;
        case TilesetSourceType::URL:
            _pTileset = std::make_unique<Cesium3DTilesSelection::Tileset>(externals, url, options);
            break;
    }

    for (auto pRasterOverlay : rasterOverlays) {
        _pTileset->getOverlays().add(pRasterOverlay);
    }
}

void CesiumTileset::updateRasterOverlayAlpha(uint64_t rasterOverlayIndex, double alpha) {
    _pContext->getSubsystem().updateRasterOverlayAlpha(*_pTileset.get(), rasterOverlayIndex, alpha);
}

void CesiumTileset::updateDisplayColorAndOpacity(const glm::dvec3& displayColor, double displayOpacity) {
    _pContext->getSubsystem().updateDisplayColorAndOpacity(*_pTileset.get(), displayColor, displayOpacity);
}

void CesiumTileset::updateShaderInput(const pxr::SdfPath& shaderPath, const pxr::TfToken& attributeName) {
    _pContext->getSubsystem().updateShaderInput(*_pTileset.get(), shaderPath, attributeName);
}

void CesiumTileset::onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles) {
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

void CesiumTileset::updateTransform() {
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

void CesiumTileset::updateView(const std::span<const Viewport>& viewports, bool waitForLoadingTiles) {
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

bool CesiumTileset::updateExtent() {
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

void CesiumTileset::updateLoadStatus() {
    const auto loadProgress = _pTileset->computeLoadProgress();

    if (loadProgress < 100.0f) {
        _activeLoading = true;
    } else if (_activeLoading) {
        _pContext->getSubsystem().getBroadcast().tilesetLoaded(_path);
        _activeLoading = false;
    }
}

void CesiumTileset::destroyNativeTileset() {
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

} // namespace cesium::omniverse
