#include "cesium/omniverse/CesiumTileset.h"

#include "cesium/omniverse/CesiumAssetRegistry.h"
#include "cesium/omniverse/CesiumPolygonRasterOverlay.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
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
    const std::string& name,
    int64_t tilesetId,
    TilesetSourceType sourceType,
    const std::string& url,
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const std::vector<pxr::SdfPath>& rasterOverlayPaths,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const Cesium3DTilesSelection::TilesetOptions& tilesetOptions)
    : _pContext(pContext)
    , _path(path)
    , _name(name)
    , _tilesetId(tilesetId)
    , _sourceType(sourceType)
    , _url(url)
    , _ionAssetId(ionAssetId)
    , _ionAccessToken(ionAccessToken)
    , _ionApiUrl(ionApiUrl)
    , _rasterOverlayPaths(rasterOverlayPaths)
    , _ellipsoid(ellipsoid) {
    reset(sourceType, url, ionAssetId, ionAccessToken, ionApiUrl, rasterOverlayPaths, ellipsoid, tilesetOptions);
}

CesiumTileset::~CesiumTileset() {
    destroyNativeTileset();
}

const pxr::SdfPath& CesiumTileset::getPath() const {
    return _path;
}

const std::string& CesiumTileset::getName() const {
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
    const std::vector<pxr::SdfPath>& rasterOverlayPaths,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const Cesium3DTilesSelection::TilesetOptions& tilesetOptions) {
    _sourceType = sourceType;
    _url = url;
    _ionAssetId = ionAssetId;
    _ionAccessToken = ionAccessToken;
    _ionApiUrl = ionApiUrl;
    _rasterOverlayPaths = rasterOverlayPaths;
    _ellipsoid = ellipsoid;

    std::vector<std::shared_ptr<Cesium3DTilesSelection::ITileExcluder>> excluders;
    for (const auto& rasterOverlayPath : rasterOverlayPaths) {
        const auto pPolygonRasterOverlay = _pContext->getAssetRegistry().getPolygonRasterOverlay(rasterOverlayPath);
        if (pPolygonRasterOverlay) {
            const auto pExcluder = pPolygonRasterOverlay->getExcluder();
            if (pExcluder) {
                excluders.push_back(pExcluder);
            }
        }
    }

    auto options = tilesetOptions;
    options.ellipsoid = ellipsoid;
    options.excluders = excluders;
    options.contentOptions.ktx2TranscodeTargets = GltfUtil::getKtx2TranscodeTargets();
    options.loadErrorCallback = [pContext = _pContext, path = _path, ionAssetId, name = _name](
                                    const Cesium3DTilesSelection::TilesetLoadFailureDetails& error) {
        // Check for a 401 connecting to Cesium ion, which means the token is invalid
        // (or perhaps the asset ID is). Also check for a 404, because ion returns 404
        // when the token is valid but not authorized for the asset.
        if (error.type == Cesium3DTilesSelection::TilesetLoadType::CesiumIon &&
            (error.statusCode == 401 || error.statusCode == 404)) {
            pContext->getSubsystem().tilesetInvalidToken(path, ionAssetId, name, error.message);
        }

        pContext->getLogger()->error(error.message);
    };

    destroyNativeTileset();

    _pPrepareRendererResources = _pContext->getSubsystem().createPrepareRendererResources(this);
    const auto externals = Cesium3DTilesSelection::TilesetExternals{
        _pContext->getAssetAccessor(),
        _pPrepareRendererResources,
        _pContext->getAsyncSystem(),
        _pContext->getCreditSystem(),
        _pContext->getLogger()};

    _pViewUpdateResult = nullptr;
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

    for (const auto& rasterOverlayPath : rasterOverlayPaths) {
        const auto pRasterOverlay = _pContext->getAssetRegistry().getRasterOverlay(rasterOverlayPath);
        if (pRasterOverlay) {
            _pTileset->getOverlays().add(&pRasterOverlay->getNativeRasterOverlay());
        }
    }
}

void CesiumTileset::reload() {
    reset(
        _sourceType,
        _url,
        _ionAssetId,
        _ionAccessToken,
        _ionApiUrl,
        _rasterOverlayPaths,
        _ellipsoid,
        _pTileset->getOptions());
}

const Cesium3DTilesSelection::Tileset& CesiumTileset::getNativeTileset() const {
    return *_pTileset;
}

Cesium3DTilesSelection::Tileset& CesiumTileset::getNativeTileset() {
    return *_pTileset;
}

std::vector<pxr::SdfPath> CesiumTileset::getRasterOverlayPaths() const {
    return _rasterOverlayPaths;
}

pxr::SdfPath CesiumTileset::getRasterOverlayPathIfExists(const CesiumRasterOverlays::RasterOverlay& rasterOverlay) {
    const auto rasterOverlayPaths = getRasterOverlayPaths();

    for (const auto& rasterOverlayPath : rasterOverlayPaths) {
        const auto pRasterOverlay = _pContext->getAssetRegistry().getRasterOverlay(rasterOverlayPath);
        if (pRasterOverlay && &pRasterOverlay->getNativeRasterOverlay() == &rasterOverlay) {
            return rasterOverlayPath;
        }
    }

    return {};
}

bool CesiumTileset::getSmoothNormals() const {
    return _smoothNormals;
}

double CesiumTileset::getPointSize() const {
    return _pointSize;
}

const pxr::SdfPath& CesiumTileset::getMaterialPath() const {
    return _materialPath;
}

const glm::dvec3& CesiumTileset::getDisplayColor() const {
    return _displayColor;
}

double CesiumTileset::getDisplayOpacity() const {
    return _displayOpacity;
}

const glm::dmat4& CesiumTileset::getEcefToPrimWorldTransform() const {
    return _ecefToPrimWorldTransform;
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

void CesiumTileset::setMaterialPath(const pxr::SdfPath& materialPath, bool deferReload) {
    _materialPath = materialPath;

    if (!deferReload) {
        reload();
    }
}

void CesiumTileset::setDisplayColorAndOpacity(const glm::dvec3& displayColor, double displayOpacity) {
    _displayColor = displayColor;
    _displayOpacity = displayOpacity;
    _pContext->getSubsystem().updateDisplayColorAndOpacity(*_pTileset, displayColor, displayOpacity);
}

void CesiumTileset::updateRasterOverlayAlpha(uint64_t rasterOverlayIndex, double alpha) {
    _pContext->getSubsystem().updateRasterOverlayAlpha(*_pTileset, rasterOverlayIndex, alpha);
}

void CesiumTileset::updateShaderInput(const pxr::SdfPath& shaderPath, const pxr::TfToken& attributeName) {
    _pContext->getSubsystem().updateShaderInput(*_pTileset, shaderPath, attributeName);
}

void CesiumTileset::updateTransform(const glm::dmat4& ecefToPrimWorldTransform) {
    // Check for transform changes and update prims accordingly
    if (ecefToPrimWorldTransform != _ecefToPrimWorldTransform) {
        _ecefToPrimWorldTransform = ecefToPrimWorldTransform;
        _pContext->getSubsystem().setTilesetTransform(_tilesetId, ecefToPrimWorldTransform);
    }
}

void CesiumTileset::onUpdateFrame(
    const std::vector<Cesium3DTilesSelection::ViewState>& viewStates,
    bool waitForLoadingTiles) {
    updateView(viewStates, waitForLoadingTiles);
    updateLoadStatus();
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
                    _pContext->getSubsystem().setContentVisiblity(pRenderResources, _visible);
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
        _pContext->getSubsystem().tilesetLoaded(_path);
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
