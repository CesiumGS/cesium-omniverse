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
    const std::vector<const CesiumRasterOverlays::RasterOverlay*>& rasterOverlays,
    const Cesium3DTilesSelection::TilesetOptions& tilesetOptions)
    : _pContext(pContext)
    , _path(path)
    , _name(name)
    , _tilesetId(tilesetId) {
    reset(sourceType, url, ionAssetId, ionAccessToken, ionApiUrl, rasterOverlays, tilesetOptions);
}

CesiumTileset::~CesiumTileset() {
    destroyNativeTileset();
}

const pxr::SdfPath& CesiumTileset::getPath() const {
    return _path;
}

const pxr::TfToken& CesiumTileset::getName() const {
    return _name;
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

void CesiumTileset::reset(
    TilesetSourceType sourceType,
    const std::string& url,
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const std::vector<const CesiumRasterOverlays::RasterOverlay*>& rasterOverlays,
    const Cesium3DTilesSelection::TilesetOptions& tilesetOptions) {
    _sourceType = sourceType;
    _url = url;
    _ionAssetId = ionAssetId;
    _ionAccessToken = ionAccessToken;
    _ionApiUrl = ionApiUrl;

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

void CesiumTileset::reload() {
    reset(_sourceType, _url, _ionAssetId, _ionAccessToken, _ionApiUrl, getRasterOverlays(), _pTileset->getOptions());
}

std::vector<const CesiumRasterOverlays::RasterOverlay*> CesiumTileset::getRasterOverlays() const {
    std::vector<const CesiumRasterOverlays::RasterOverlay*> rasterOverlays;
    rasterOverlays.reserve(_pTileset->getOverlays().size());

    for (const auto& activatedOverlay : _pTileset->getOverlays().getActivatedOverlays()) {
        rasterOverlays.push_back(&activatedOverlay->getOverlay());
    }

    return rasterOverlays;
}

void CesiumTileset::setVisible(bool visible) {
    _visible = visible;
}

void CesiumTileset::setSuspendUpdate(bool suspendUpdate) {
    _suspendUpdate = suspendUpdate;
}

void CesiumTileset::setSmoothNormals(bool smoothNormals, bool deferReload) {
    _smoothNormals = smoothNormals;

    if (!deferReload) {
        reload();
    }
}

void CesiumTileset::setShowCreditsOnScreen(bool showCreditsOnScreen, bool deferReload) {
    _pTileset->getOptions().showCreditsOnScreen = showCreditsOnScreen;

    if (!deferReload) {
        reload();
    }
}

void CesiumTileset::setPointSize(double pointSize, bool deferReload) {
    _pointSize = pointSize;

    if (!deferReload) {
        reload();
    }
}

void CesiumTileset::setMaximumScreenSpaceError(double maximumScreenSpaceError) {
    _pTileset->getOptions().maximumScreenSpaceError = maximumScreenSpaceError;
}

void CesiumTileset::setPreloadAncestors(bool preloadAncestors) {
    _pTileset->getOptions().preloadAncestors = preloadAncestors;
}

void CesiumTileset::setPreloadSiblings(bool preloadSiblings) {
    _pTileset->getOptions().preloadSiblings = preloadSiblings;
}

void CesiumTileset::setForbidHoles(bool forbidHoles) {
    _pTileset->getOptions().forbidHoles = forbidHoles;
}

void CesiumTileset::setMaximumSimultaneousTileLoads(uint32_t maximumSimultaneousTileLoads) {
    _pTileset->getOptions().maximumSimultaneousTileLoads = maximumSimultaneousTileLoads;
}

void CesiumTileset::setMaximumCachedBytes(uint64_t maximumCachedBytes) {
    _pTileset->getOptions().maximumCachedBytes = static_cast<int64_t>(maximumCachedBytes);
}

void CesiumTileset::setLoadingDescendantLimit(uint32_t loadingDescendentLimit) {
    _pTileset->getOptions().loadingDescendantLimit = loadingDescendentLimit;
}

void CesiumTileset::setEnableFrustumCulling(bool enableFrustumCulling) {
    _pTileset->getOptions().enableFrustumCulling = enableFrustumCulling;
}

void CesiumTileset::setEnableFogCulling(bool enableFogCulling) {
    _pTileset->getOptions().enableFogCulling = enableFogCulling;
}

void CesiumTileset::setEnforceCulledScreenSpaceError(bool enforceCulledScreenSpaceError) {
    _pTileset->getOptions().enforceCulledScreenSpaceError = enforceCulledScreenSpaceError;
}

void CesiumTileset::setCulledScreenSpaceError(double culledScreenSpaceError) {
    _pTileset->getOptions().culledScreenSpaceError = culledScreenSpaceError;
}

void CesiumTileset::setMainThreadLoadingTimeLimit(double mainThreadLoadingTimeLimit) {
    _pTileset->getOptions().mainThreadLoadingTimeLimit = mainThreadLoadingTimeLimit;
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

void CesiumTileset::onUpdateFrame(
    const std::vector<Cesium3DTilesSelection::ViewState>& viewStates,
    const glm::dmat4& ecefToPrimWorldTransform,
    bool waitForLoadingTiles) {
    updateTransform(ecefToPrimWorldTransform);
    updateView(viewStates, waitForLoadingTiles);
    updateLoadStatus();
}

void CesiumTileset::updateTransform(const glm::dmat4& ecefToPrimWorldTransform) {
    // Check for transform changes and update prims accordingly
    if (ecefToPrimWorldTransform != _ecefToPrimWorldTransform) {
        _ecefToPrimWorldTransform = ecefToPrimWorldTransform;
        _pContext->getSubsystem().setTilesetTransform(_tilesetId, ecefToPrimWorldTransform);
    }
}

void CesiumTileset::updateView(
    const std::vector<Cesium3DTilesSelection::ViewState>& viewStates,
    bool waitForLoadingTiles) {
    if (_visible && !_suspendUpdate) {
        if (waitForLoadingTiles) {
            _pViewUpdateResult = &_pTileset->updateViewGroupOffline(_viewGroup, viewStates);
        } else {
            _pViewUpdateResult = &_pTileset->updateViewGroup(_viewGroup, viewStates);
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
