#include "cesium/omniverse/UsdNotificationHandler.h"

#include "cesium/omniverse/CesiumAssetRegistry.h"
#include "cesium/omniverse/CesiumIonRasterOverlay.h"
#include "cesium/omniverse/CesiumIonSession.h"
#include "cesium/omniverse/CesiumIonSessionManager.h"
#include "cesium/omniverse/CesiumPolygonRasterOverlay.h"
#include "cesium/omniverse/CesiumRasterOverlay.h"
#include "cesium/omniverse/CesiumTileMapServiceRasterOverlay.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/CesiumWebMapServiceRasterOverlay.h"
#include "cesium/omniverse/CesiumWebMapTileServiceRasterOverlay.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/CppUtil.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdCartographicPolygon.h"
#include "cesium/omniverse/UsdEllipsoid.h"
#include "cesium/omniverse/UsdGeoreference.h"
#include "cesium/omniverse/UsdGlobeAnchor.h"
#include "cesium/omniverse/UsdIonRasterOverlay.h"
#include "cesium/omniverse/UsdIonServer.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdPolygonRasterOverlay.h"
#include "cesium/omniverse/UsdRasterOverlay.h"
#include "cesium/omniverse/UsdTileMapServiceRasterOverlay.h"
#include "cesium/omniverse/UsdTileset.h"
#include "cesium/omniverse/UsdTokens.h"
#include "cesium/omniverse/UsdUtil.h"
#include "cesium/omniverse/UsdWebMapServiceRasterOverlay.h"
#include "cesium/omniverse/UsdWebMapTileServiceRasterOverlay.h"

#ifdef CESIUM_OMNI_MSVC
#pragma push_macro("OPAQUE")
#undef OPAQUE
#endif

#include <Cesium3DTilesSelection/Tileset.h>
#include <Cesium3DTilesSelection/TilesetOptions.h>
#include <CesiumGeospatial/CartographicPolygon.h>
#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumRasterOverlays/RasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/tokens.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usdShade/shader.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

namespace {

bool isPrimOrDescendant(const pxr::SdfPath& descendantPath, const pxr::SdfPath& path) {
    if (descendantPath == path) {
        return true;
    }

    for (const auto& ancestorPath : descendantPath.GetAncestorsRange()) {
        if (ancestorPath == path) {
            return true;
        }
    }

    return false;
}

void resetCesiumTileset(const UsdTileset& usdTileset, CesiumTileset& cesiumTileset) {
    cesiumTileset.reset(
        usdTileset.getSourceType(),
        usdTileset.getUrl(),
        usdTileset.getIonAssetId(),
        usdTileset.getIonAccessToken(),
        usdTileset.getIonApiUrl(),
        UsdUtil::convertPathsToStrings(usdTileset.getRasterOverlayPaths()),
        usdTileset.getEllipsoid(),
        cesiumTileset.getNativeTileset().getOptions());
}

void resetCesiumIonRasterOverlay(
    const UsdIonRasterOverlay& usdIonRasterOverlay,
    CesiumIonRasterOverlay& cesiumIonRasterOverlay) {
    cesiumIonRasterOverlay.reset(
        usdIonRasterOverlay.getIonAssetId(),
        usdIonRasterOverlay.getIonAccessToken(),
        usdIonRasterOverlay.getIonApiUrl(),
        usdIonRasterOverlay.getEllipsoid(),
        cesiumIonRasterOverlay.getNativeRasterOverlay().getOptions());
}

void resetCesiumPolygonRasterOverlay(
    const UsdPolygonRasterOverlay& usdPolygonRasterOverlay,
    CesiumPolygonRasterOverlay& cesiumPolygonRasterOverlay) {
    auto cartographicPolygons = usdPolygonRasterOverlay.getCartographicPolygons();

    cesiumPolygonRasterOverlay.reset(
        cartographicPolygons.first /* cartographicPolygons */,
        usdPolygonRasterOverlay.getInvertSelection(),
        usdPolygonRasterOverlay.getExcludeSelectedTiles(),
        cartographicPolygons.second /* ellipsoid */,
        cesiumPolygonRasterOverlay.getNativeRasterOverlay().getOptions());
}

CesiumRasterOverlays::WebMapServiceRasterOverlayOptions
getWebMapServiceRasterOverlayOptions(const UsdWebMapServiceRasterOverlay& usdWebMapServiceRasterOverlay) {
    CesiumRasterOverlays::WebMapServiceRasterOverlayOptions wmsOptions;
    wmsOptions.minimumLevel = usdWebMapServiceRasterOverlay.getMinimumLevel();
    wmsOptions.maximumLevel = usdWebMapServiceRasterOverlay.getMaximumLevel();
    wmsOptions.tileWidth = usdWebMapServiceRasterOverlay.getTileWidth();
    wmsOptions.tileHeight = usdWebMapServiceRasterOverlay.getTileHeight();
    wmsOptions.layers = usdWebMapServiceRasterOverlay.getLayers();
    return wmsOptions;
}

void resetWebMapServiceRasterOverlay(
    const UsdWebMapServiceRasterOverlay& usdWebMapServiceRasterOverlay,
    CesiumWebMapServiceRasterOverlay& cesiumWebMapServiceRasterOverlay) {
    cesiumWebMapServiceRasterOverlay.reset(
        usdWebMapServiceRasterOverlay.getBaseUrl(),
        getWebMapServiceRasterOverlayOptions(usdWebMapServiceRasterOverlay),
        usdWebMapServiceRasterOverlay.getEllipsoid(),
        cesiumWebMapServiceRasterOverlay.getNativeRasterOverlay().getOptions());
}

CesiumRasterOverlays::TileMapServiceRasterOverlayOptions
getTileMapServiceRasterOverlayOptions(const UsdTileMapServiceRasterOverlay& tileMapServiceRasterOverlay) {
    auto specifyZoomLevels = tileMapServiceRasterOverlay.getSpecifyZoomLevels();
    auto minimumZoomLevel = tileMapServiceRasterOverlay.getMinimumZoomLevel();
    auto maximumZoomLevel = tileMapServiceRasterOverlay.getMaximumZoomLevel();

    CesiumRasterOverlays::TileMapServiceRasterOverlayOptions options;

    if (specifyZoomLevels) {
        options.minimumLevel = minimumZoomLevel;
        options.maximumLevel = maximumZoomLevel;
    }

    return options;
}

void resetTileMapServiceRasterOverlay(
    const UsdTileMapServiceRasterOverlay& usdTileMapServiceRasterOverlay,
    CesiumTileMapServiceRasterOverlay& cesiumTileMapServiceRasterOverlay) {
    cesiumTileMapServiceRasterOverlay.reset(
        usdTileMapServiceRasterOverlay.getUrl(),
        getTileMapServiceRasterOverlayOptions(usdTileMapServiceRasterOverlay),
        usdTileMapServiceRasterOverlay.getEllipsoid(),
        cesiumTileMapServiceRasterOverlay.getNativeRasterOverlay().getOptions());
}

CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions
getWebMapTileServiceRasterOverlayOptions(const UsdWebMapTileServiceRasterOverlay& webMapTileServiceRasterOverlay) {
    auto layer = webMapTileServiceRasterOverlay.getLayer();
    auto tileMatrixSetId = webMapTileServiceRasterOverlay.getTileMatrixSetId();
    auto style = webMapTileServiceRasterOverlay.getStyle();
    auto format = webMapTileServiceRasterOverlay.getFormat();
    auto minimumZoomLevel = webMapTileServiceRasterOverlay.getMinimumZoomLevel();
    auto maximumZoomLevel = webMapTileServiceRasterOverlay.getMaximumZoomLevel();
    auto specifyZoomLevels = webMapTileServiceRasterOverlay.getSpecifyZoomLevels();
    auto useWebMercatorProjection = webMapTileServiceRasterOverlay.getUseWebMercatorProjection();
    auto specifyTilingScheme = webMapTileServiceRasterOverlay.getSpecifyTilingScheme();
    auto north = webMapTileServiceRasterOverlay.getNorth();
    auto south = webMapTileServiceRasterOverlay.getSouth();
    auto east = webMapTileServiceRasterOverlay.getEast();
    auto west = webMapTileServiceRasterOverlay.getWest();
    auto specifyTileMatrixSetLabels = webMapTileServiceRasterOverlay.getSpecifyTileMatrixSetLabels();
    auto tileMatrixSetLabelPrefix = webMapTileServiceRasterOverlay.getTileMatrixSetLabelPrefix();
    auto tileMatrixSetLabels = webMapTileServiceRasterOverlay.getTileMatrixSetLabels();
    auto rootTilesX = webMapTileServiceRasterOverlay.getRootTilesX();
    auto rootTilesY = webMapTileServiceRasterOverlay.getRootTilesY();

    CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions options;

    if (!tileMatrixSetId.empty()) {
        options.tileMatrixSetID = tileMatrixSetId;
    }

    if (!style.empty()) {
        options.style = style;
    }

    if (!layer.empty()) {
        options.layer = layer;
    }

    if (!format.empty()) {
        options.format = format;
    }

    if (specifyZoomLevels) {
        options.minimumLevel = minimumZoomLevel;
        options.maximumLevel = maximumZoomLevel;
    }

    const CesiumGeospatial::Ellipsoid& ellipsoid = webMapTileServiceRasterOverlay.getEllipsoid();

    if (useWebMercatorProjection) {
        options.projection = CesiumGeospatial::WebMercatorProjection(ellipsoid);
    } else {
        options.projection = CesiumGeospatial::GeographicProjection(ellipsoid);
    }

    if (specifyTilingScheme) {
        auto globeRectangle = CesiumGeospatial::GlobeRectangle::fromDegrees(west, south, east, north);
        auto coverageRectangle = CesiumGeospatial::projectRectangleSimple(options.projection.value(), globeRectangle);
        options.coverageRectangle = coverageRectangle;
        options.tilingScheme =
            CesiumGeometry::QuadtreeTilingScheme(coverageRectangle, uint32_t(rootTilesX), uint32_t(rootTilesY));
    }

    if (specifyTileMatrixSetLabels) {
        if (!tileMatrixSetLabels.empty()) {
            options.tileMatrixLabels = tileMatrixSetLabels;
        }
    } else {
        if (!tileMatrixSetLabelPrefix.empty()) {
            std::vector<std::string> labels;
            for (size_t level = 0; level <= 25; ++level) {
                std::string label{tileMatrixSetLabelPrefix};
                label.append(std::to_string(level));
                labels.emplace_back(label);
            }
            options.tileMatrixLabels = labels;
        }
    }

    return options;
}

void resetWebMapTileServiceRasterOverlay(
    const UsdWebMapTileServiceRasterOverlay& usdWebMapTileServiceRasterOverlay,
    CesiumWebMapTileServiceRasterOverlay& cesiumWebMapTileServiceRasterOverlay) {
    cesiumWebMapTileServiceRasterOverlay.reset(
        usdWebMapTileServiceRasterOverlay.getUrl(),
        getWebMapTileServiceRasterOverlayOptions(usdWebMapTileServiceRasterOverlay),
        usdWebMapTileServiceRasterOverlay.getEllipsoid(),
        cesiumWebMapTileServiceRasterOverlay.getNativeRasterOverlay().getOptions());
}

void updateRasterOverlayBindings(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& rasterOverlayPath) {
    const auto& tilesets = usdManager.getAssetRegistry().getTilesets();

    // Update tilesets that reference this raster overlay
    for (const auto& pTileset : tilesets) {
        if (CppUtil::contains(pTileset->getRasterOverlayPaths(), rasterOverlayPath)) {
            auto pCesiumTileset = context.getAssetRegistry().getTileset(pTileset->getPath().GetString());
            if (pCesiumTileset) {
                resetCesiumTileset(*pTileset, *pCesiumTileset);
            }
        }
    }
}

void updateRasterOverlayBindingsAlpha(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& rasterOverlayPath) {
    const auto& tilesets = usdManager.getAssetRegistry().getTilesets();

    const auto pRasterOverlay = usdManager.getAssetRegistry().getRasterOverlay(rasterOverlayPath);

    if (!pRasterOverlay) {
        return;
    }

    const auto alpha = glm::clamp(pRasterOverlay->getAlpha(), 0.0, 1.0);

    // Update tilesets that reference this raster overlay
    for (const auto& pTileset : tilesets) {
        std::vector<pxr::SdfPath> rasterOverlayPaths = pTileset->getRasterOverlayPaths();

        const auto rasterOverlayIndex = CppUtil::indexOf(rasterOverlayPaths, rasterOverlayPath);

        if (rasterOverlayIndex == rasterOverlayPaths.size()) {
            continue;
        }

        auto pCesiumTileset = context.getAssetRegistry().getTileset(pTileset->getPath().GetString());
        if (pCesiumTileset) {
            pCesiumTileset->updateRasterOverlayAlpha(rasterOverlayIndex, alpha);
        }
    }
}

void updateIonServerBindings(const Context& context, const UsdManager& usdManager) {
    // Update all tilesets. Some tilesets may have referenced this ion server implicitly.
    const auto& tilesets = usdManager.getAssetRegistry().getTilesets();
    for (const auto& pTileset : tilesets) {
        auto pCesiumTileset = context.getAssetRegistry().getTileset(pTileset->getPath().GetString());
        if (pCesiumTileset) {
            resetCesiumTileset(*pTileset, *pCesiumTileset);
        }
    }

    // Update all ion raster overlays. Some raster overlays may have referenced this ion server implicitly.
    const auto& ionRasterOverlays = usdManager.getAssetRegistry().getIonRasterOverlays();
    for (const auto& pIonRasterOverlay : ionRasterOverlays) {
        auto pCesiumIonRasterOverlay =
            context.getAssetRegistry().getIonRasterOverlay(pIonRasterOverlay->getPath().GetString());
        if (pCesiumIonRasterOverlay) {
            resetCesiumIonRasterOverlay(*pIonRasterOverlay, *pCesiumIonRasterOverlay);
        }

        updateRasterOverlayBindings(context, usdManager, pIonRasterOverlay->getPath());
    }
}

void updateCartographicPolygonBindings(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& cartographicPolygonPath) {
    // Update polygon raster overlays that reference this cartographic polygon
    const auto& polygonRasterOverlays = usdManager.getAssetRegistry().getPolygonRasterOverlays();
    for (const auto& pPolygonRasterOverlay : polygonRasterOverlays) {
        const auto paths = pPolygonRasterOverlay->getCartographicPolygonPaths();
        if (CppUtil::contains(paths, cartographicPolygonPath)) {
            auto pCesiumPolygonRasterOverlay =
                context.getAssetRegistry().getPolygonRasterOverlay(pPolygonRasterOverlay->getPath().GetString());
            if (pCesiumPolygonRasterOverlay) {
                resetCesiumPolygonRasterOverlay(*pPolygonRasterOverlay, *pCesiumPolygonRasterOverlay);
            }

            updateRasterOverlayBindings(context, usdManager, pPolygonRasterOverlay->getPath());
        }
    }
}

void updateGlobeAnchorBindings(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& globeAnchorPath) {
    // Don't need to update tilesets. Globe anchor changes are handled automatically in the update loop.

    if (usdManager.getAssetRegistry().getCartographicPolygon(globeAnchorPath)) {
        // Update cartographic polygon that this globe anchor is attached to
        updateCartographicPolygonBindings(context, usdManager, globeAnchorPath);
    }
}

void updateGeoreferenceBindings(const Context& context, const UsdManager& usdManager, bool reloadTilesets) {
    // reloadTilesets is only true if the ellipsoid changed (or may have changed).
    // Other georeference changes are handled automatically in the update loop.
    if (reloadTilesets) {
        // Update all tilesets. Some tilesets may have referenced this georeference implicitly.
        const auto& tilesets = usdManager.getAssetRegistry().getTilesets();
        for (const auto& pTileset : tilesets) {
            auto pCesiumTileset = context.getAssetRegistry().getTileset(pTileset->getPath().GetString());
            if (pCesiumTileset) {
                pCesiumTileset->reload();
            }
        }
    }

    // Update all globe anchors. Some globe anchors may have referenced this georeference implicitly.
    const auto& globeAnchors = usdManager.getAssetRegistry().getGlobeAnchors();
    for (const auto& pGlobeAnchor : globeAnchors) {
        pGlobeAnchor->updateByGeoreference();
        updateGlobeAnchorBindings(context, usdManager, pGlobeAnchor->getPath());
    }
}

void updateEllipsoidBindings(const Context& context, const UsdManager& usdManager, const pxr::SdfPath& ellipsoidPath) {
    const auto& georeferences = usdManager.getAssetRegistry().getGeoreferences();

    // Update georeferences that reference this ellipsoid
    for (const auto& pGeoreference : georeferences) {
        if (pGeoreference->getEllipsoidPath() == ellipsoidPath) {
            pGeoreference->update();
            updateGeoreferenceBindings(context, usdManager, true);
        }
    }
}

bool isFirstData(const UsdManager& usdManager, const pxr::SdfPath& dataPath) {
    const auto pData = usdManager.getAssetRegistry().getData(dataPath);
    const auto pFirstData = usdManager.getAssetRegistry().getFirstData();

    return pData && pData == pFirstData;
}

[[nodiscard]] bool processCesiumDataChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& dataPath,
    const std::vector<pxr::TfToken>& properties) {

    if (!isFirstData(usdManager, dataPath)) {
        return false;
    }

    auto reloadStage = false;
    auto updateGeoreference = false;

    // No change tracking needed for
    // * selectedIonServer
    // * projectDefaultIonAccessToken (deprecated)
    // * projectDefaultIonAccessTokenId (deprecated)

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumDebugDisableMaterials ||
            property == pxr::CesiumTokens->cesiumDebugDisableTextures ||
            property == pxr::CesiumTokens->cesiumDebugDisableGeometryPool ||
            property == pxr::CesiumTokens->cesiumDebugDisableMaterialPool ||
            property == pxr::CesiumTokens->cesiumDebugDisableTexturePool ||
            property == pxr::CesiumTokens->cesiumDebugGeometryPoolInitialCapacity ||
            property == pxr::CesiumTokens->cesiumDebugMaterialPoolInitialCapacity ||
            property == pxr::CesiumTokens->cesiumDebugTexturePoolInitialCapacity ||
            property == pxr::CesiumTokens->cesiumDebugRandomColors) {
            reloadStage = true;
        } else if (property == pxr::CesiumTokens->cesiumDebugDisableGeoreferencing) {
            updateGeoreference = true;
        }
    }

    if (updateGeoreference) {
        updateGeoreferenceBindings(context, usdManager, true);
    }

    return reloadStage;
}

void processCesiumEllipsoidChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& ellipsoidPath,
    const std::vector<pxr::TfToken>& properties) {
    const auto pEllipsoid = usdManager.getAssetRegistry().getEllipsoid(ellipsoidPath);
    if (!pEllipsoid) {
        return;
    }

    auto updateBindings = false;

    // clang-format off
    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumRadii) {
            updateBindings = true;
        }
    }
    // clang-format on

    if (updateBindings) {
        updateEllipsoidBindings(context, usdManager, ellipsoidPath);
    }
}

void processCesiumGlobeAnchorChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& globeAnchorPath,
    const std::vector<pxr::TfToken>& properties) {
    const auto pGlobeAnchor = usdManager.getAssetRegistry().getGlobeAnchor(globeAnchorPath);
    if (!pGlobeAnchor) {
        return;
    }

    // No change tracking needed for
    // * adjustOrientation

    auto updateByGeoreference = false;
    auto updateByPrimLocalTransform = false;
    auto updateByGeographicCoordinates = false;
    auto updateByEcefPosition = false;
    auto updateBindings = false;
    auto resetOrientation = false;

    const auto detectTransformChanges = pGlobeAnchor->getDetectTransformChanges();

    // clang-format off
    for (const auto& property : properties) {
        if (detectTransformChanges &&
            (property == pxr::UsdTokens3->xformOp_translate ||
             property == pxr::UsdTokens3->xformOp_rotateXYZ ||
             property == pxr::UsdTokens3->xformOp_rotateXZY ||
             property == pxr::UsdTokens3->xformOp_rotateYXZ ||
             property == pxr::UsdTokens3->xformOp_rotateYZX ||
             property == pxr::UsdTokens3->xformOp_rotateZXY ||
             property == pxr::UsdTokens3->xformOp_rotateZYX ||
             property == pxr::UsdTokens3->xformOp_orient ||
             property == pxr::UsdTokens3->xformOp_scale)) {
            updateByPrimLocalTransform = true;
            updateBindings = true;
        } else if (property == pxr::CesiumTokens->cesiumAnchorLongitude ||
            property == pxr::CesiumTokens->cesiumAnchorLatitude ||
            property == pxr::CesiumTokens->cesiumAnchorHeight) {
            updateByGeographicCoordinates = true;
            updateBindings = true;
        } else if (property == pxr::CesiumTokens->cesiumAnchorPosition) {
            updateByEcefPosition = true;
            updateBindings = true;
        } else if (property == pxr::CesiumTokens->cesiumAnchorGeoreferenceBinding) {
            updateByGeoreference = true;
            updateBindings = true;
        } else if (detectTransformChanges && property == pxr::CesiumTokens->cesiumAnchorDetectTransformChanges) {
            updateByPrimLocalTransform = true;
            updateBindings = true;
            resetOrientation = true;
        }
    }
    // clang-format on

    if (updateByGeoreference) {
        pGlobeAnchor->updateByGeoreference();
    }

    if (updateByEcefPosition) {
        pGlobeAnchor->updateByEcefPosition();
    }

    if (updateByGeographicCoordinates) {
        pGlobeAnchor->updateByGeographicCoordinates();
    }

    if (updateByPrimLocalTransform) {
        pGlobeAnchor->updateByPrimLocalTransform(resetOrientation);
    }

    if (updateBindings) {
        updateGlobeAnchorBindings(context, usdManager, globeAnchorPath);
    }
}

void processCesiumTilesetChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& tilesetPath,
    const std::vector<pxr::TfToken>& properties) {
    auto pTileset = usdManager.getAssetRegistry().getTileset(tilesetPath);
    if (!pTileset) {
        return;
    }

    auto pCesiumTileset = context.getAssetRegistry().getTileset(tilesetPath.GetString());
    if (!pCesiumTileset) {
        return;
    }

    // Process globe anchor API schema first
    processCesiumGlobeAnchorChanged(context, usdManager, tilesetPath, properties);

    auto& options = pCesiumTileset->getNativeTileset().getOptions();

    auto reset = false;
    auto reload = false;

    // Transform changes are handled automatically in the update loop.

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumSourceType || property == pxr::CesiumTokens->cesiumUrl ||
            property == pxr::CesiumTokens->cesiumIonAssetId || property == pxr::CesiumTokens->cesiumIonAccessToken ||
            property == pxr::CesiumTokens->cesiumIonServerBinding ||
            property == pxr::CesiumTokens->cesiumRasterOverlayBinding) {
            reset = true;
        } else if (property == pxr::CesiumTokens->cesiumSuspendUpdate) {
            pCesiumTileset->setSuspendUpdate(pTileset->getSuspendUpdate());
        } else if (property == pxr::CesiumTokens->cesiumSmoothNormals) {
            pCesiumTileset->setSmoothNormals(pTileset->getSmoothNormals(), true /* deferReload */);
            reload = true;
        } else if (property == pxr::CesiumTokens->cesiumShowCreditsOnScreen) {
            pCesiumTileset->setShowCreditsOnScreen(pTileset->getShowCreditsOnScreen(), true /* deferReload */);
            reload = true;
        } else if (property == pxr::CesiumTokens->cesiumPointSize) {
            pCesiumTileset->setPointSize(pTileset->getPointSize(), true /* deferReload */);
            reload = true;
        } else if (property == pxr::UsdTokens3->material_binding) {
            pCesiumTileset->setMaterialPath(pTileset->getMaterialPath().GetString(), true /* deferReload*/);
            reload = true;
        } else if (property == pxr::CesiumTokens->cesiumGeoreferenceBinding) {
            reload = true;
        } else if (property == pxr::CesiumTokens->cesiumMaximumScreenSpaceError) {
            options.maximumScreenSpaceError = pTileset->getMaximumScreenSpaceError();
        } else if (property == pxr::CesiumTokens->cesiumPreloadAncestors) {
            options.preloadAncestors = pTileset->getPreloadAncestors();
        } else if (property == pxr::CesiumTokens->cesiumPreloadSiblings) {
            options.preloadSiblings = pTileset->getPreloadSiblings();
        } else if (property == pxr::CesiumTokens->cesiumForbidHoles) {
            options.forbidHoles = pTileset->getForbidHoles();
        } else if (property == pxr::CesiumTokens->cesiumMaximumSimultaneousTileLoads) {
            options.maximumSimultaneousTileLoads = pTileset->getMaximumSimultaneousTileLoads();
        } else if (property == pxr::CesiumTokens->cesiumMaximumCachedBytes) {
            options.maximumCachedBytes = static_cast<int64_t>(pTileset->getMaximumCachedBytes());
        } else if (property == pxr::CesiumTokens->cesiumLoadingDescendantLimit) {
            options.loadingDescendantLimit = pTileset->getLoadingDescendantLimit();
        } else if (property == pxr::CesiumTokens->cesiumEnableFrustumCulling) {
            options.enableFrustumCulling = pTileset->getEnableFrustumCulling();
        } else if (property == pxr::CesiumTokens->cesiumEnableFogCulling) {
            options.enableFogCulling = pTileset->getEnableFogCulling();
        } else if (property == pxr::CesiumTokens->cesiumEnforceCulledScreenSpaceError) {
            options.enforceCulledScreenSpaceError = pTileset->getEnforceCulledScreenSpaceError();
        } else if (property == pxr::CesiumTokens->cesiumCulledScreenSpaceError) {
            options.culledScreenSpaceError = pTileset->getCulledScreenSpaceError();
        } else if (property == pxr::CesiumTokens->cesiumMainThreadLoadingTimeLimit) {
            options.mainThreadLoadingTimeLimit = pTileset->getMainThreadLoadingTimeLimit();
        } else if (
            property == pxr::UsdTokens3->primvars_displayColor ||
            property == pxr::UsdTokens3->primvars_displayOpacity) {
            pCesiumTileset->setDisplayColorAndOpacity(pTileset->getDisplayColor(), pTileset->getDisplayOpacity());
        }
    }

    if (reset) {
        resetCesiumTileset(*pTileset, *pCesiumTileset);
    } else if (reload) {
        pCesiumTileset->reload();
    }
}

void processCesiumRasterOverlayChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& rasterOverlayPath,
    const std::vector<pxr::TfToken>& properties) {
    auto pRasterOverlay = usdManager.getAssetRegistry().getRasterOverlay(rasterOverlayPath);
    if (!pRasterOverlay) {
        return;
    }

    auto pCesiumRasterOverlay = context.getAssetRegistry().getRasterOverlay(rasterOverlayPath.GetString());
    if (!pCesiumRasterOverlay) {
        return;
    }

    auto& options = pCesiumRasterOverlay->getNativeRasterOverlay().getOptions();

    auto reload = false;
    auto updateBindings = false;
    auto updateRasterOverlayAlpha = false;

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumShowCreditsOnScreen) {
            pCesiumRasterOverlay->setShowCreditsOnScreen(
                pRasterOverlay->getShowCreditsOnScreen(), true /* deferReload */);
            reload = true;
            updateBindings = true;
        } else if (property == pxr::CesiumTokens->cesiumOverlayRenderMethod) {
            pCesiumRasterOverlay->setOverlayRenderMethod(pRasterOverlay->getOverlayRenderMethod());
            updateBindings = true;
        } else if (property == pxr::CesiumTokens->cesiumAlpha) {
            pCesiumRasterOverlay->setAlpha(pRasterOverlay->getAlpha());
            updateRasterOverlayAlpha = true;
        } else if (property == pxr::CesiumTokens->cesiumMaximumScreenSpaceError) {
            options.maximumScreenSpaceError = pRasterOverlay->getMaximumScreenSpaceError();
        } else if (property == pxr::CesiumTokens->cesiumMaximumTextureSize) {
            options.maximumTextureSize = pRasterOverlay->getMaximumTextureSize();
        } else if (property == pxr::CesiumTokens->cesiumMaximumSimultaneousTileLoads) {
            options.maximumSimultaneousTileLoads = pRasterOverlay->getMaximumSimultaneousTileLoads();
        } else if (property == pxr::CesiumTokens->cesiumSubTileCacheBytes) {
            options.subTileCacheBytes = pRasterOverlay->getSubTileCacheBytes();
        }
    }

    if (reload) {
        pCesiumRasterOverlay->reload();
    }

    if (updateBindings) {
        updateRasterOverlayBindings(context, usdManager, rasterOverlayPath);
    }

    if (updateRasterOverlayAlpha) {
        updateRasterOverlayBindingsAlpha(context, usdManager, rasterOverlayPath);
    }
}

void processCesiumIonRasterOverlayChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& ionRasterOverlayPath,
    const std::vector<pxr::TfToken>& properties) {
    const auto pIonRasterOverlay = usdManager.getAssetRegistry().getIonRasterOverlay(ionRasterOverlayPath);
    if (!pIonRasterOverlay) {
        return;
    }

    auto pCesiumIonRasterOverlay = context.getAssetRegistry().getIonRasterOverlay(ionRasterOverlayPath.GetString());
    if (!pCesiumIonRasterOverlay) {
        return;
    }

    // Process base class first
    processCesiumRasterOverlayChanged(context, usdManager, ionRasterOverlayPath, properties);

    auto reset = false;
    auto updateBindings = false;

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumIonAssetId || property == pxr::CesiumTokens->cesiumIonAccessToken ||
            property == pxr::CesiumTokens->cesiumIonServerBinding) {
            reset = true;
            updateBindings = true;
        }
    }

    if (reset) {
        resetCesiumIonRasterOverlay(*pIonRasterOverlay, *pCesiumIonRasterOverlay);
    }

    if (updateBindings) {
        updateRasterOverlayBindings(context, usdManager, ionRasterOverlayPath);
    }
}

void processCesiumPolygonRasterOverlayChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& polygonRasterOverlayPath,
    const std::vector<pxr::TfToken>& properties) {
    const auto pPolygonRasterOverlay = usdManager.getAssetRegistry().getPolygonRasterOverlay(polygonRasterOverlayPath);
    if (!pPolygonRasterOverlay) {
        return;
    }

    auto pCesiumPolygonRasterOverlay =
        context.getAssetRegistry().getPolygonRasterOverlay(polygonRasterOverlayPath.GetString());
    if (!pCesiumPolygonRasterOverlay) {
        return;
    }

    // Process base class first
    processCesiumRasterOverlayChanged(context, usdManager, polygonRasterOverlayPath, properties);

    auto reset = false;
    auto updateBindings = false;

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumCartographicPolygonBinding ||
            property == pxr::CesiumTokens->cesiumInvertSelection ||
            property == pxr::CesiumTokens->cesiumExcludeSelectedTiles) {
            reset = true;
            updateBindings = true;
        }
    }

    if (reset) {
        resetCesiumPolygonRasterOverlay(*pPolygonRasterOverlay, *pCesiumPolygonRasterOverlay);
    }

    if (updateBindings) {
        updateRasterOverlayBindings(context, usdManager, polygonRasterOverlayPath);
    }
}

void processCesiumWebMapServiceRasterOverlayChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& webMapServiceRasterOverlayPath,
    const std::vector<pxr::TfToken>& properties) {
    auto pWebMapServiceRasterOverlay =
        usdManager.getAssetRegistry().getWebMapServiceRasterOverlay(webMapServiceRasterOverlayPath);
    if (!pWebMapServiceRasterOverlay) {
        return;
    }

    auto pCesiumWebMapServiceRasterOverlay =
        context.getAssetRegistry().getWebMapServiceRasterOverlay(webMapServiceRasterOverlayPath.GetString());
    if (!pCesiumWebMapServiceRasterOverlay) {
        return;
    }

    // Process base class first
    processCesiumRasterOverlayChanged(context, usdManager, webMapServiceRasterOverlayPath, properties);

    auto reset = false;
    auto updateBindings = false;

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumBaseUrl || property == pxr::CesiumTokens->cesiumMinimumLevel ||
            property == pxr::CesiumTokens->cesiumMaximumLevel || property == pxr::CesiumTokens->cesiumTileWidth ||
            property == pxr::CesiumTokens->cesiumTileHeight || property == pxr::CesiumTokens->cesiumLayers) {
            reset = true;
            updateBindings = true;
        }
    }

    if (reset) {
        resetWebMapServiceRasterOverlay(*pWebMapServiceRasterOverlay, *pCesiumWebMapServiceRasterOverlay);
    }

    if (updateBindings) {
        updateRasterOverlayBindings(context, usdManager, webMapServiceRasterOverlayPath);
    }
}

void processCesiumTileMapServiceRasterOverlayChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& tileMapServiceRasterOverlayPath,
    const std::vector<pxr::TfToken>& properties) {
    auto pTileMapServiceRasterOverlay =
        usdManager.getAssetRegistry().getTileMapServiceRasterOverlay(tileMapServiceRasterOverlayPath);
    if (!pTileMapServiceRasterOverlay) {
        return;
    }

    auto pCesiumTileMapServiceRasterOverlay =
        context.getAssetRegistry().getTileMapServiceRasterOverlay(tileMapServiceRasterOverlayPath.GetString());
    if (!pCesiumTileMapServiceRasterOverlay) {
        return;
    }

    // Process base class first
    processCesiumRasterOverlayChanged(context, usdManager, tileMapServiceRasterOverlayPath, properties);

    auto reset = false;
    auto updateBindings = false;

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumUrl || property == pxr::CesiumTokens->cesiumMinimumZoomLevel ||
            property == pxr::CesiumTokens->cesiumMaximumZoomLevel) {
            reset = true;
            updateBindings = true;
        }
    }

    if (reset) {
        resetTileMapServiceRasterOverlay(*pTileMapServiceRasterOverlay, *pCesiumTileMapServiceRasterOverlay);
    }

    if (updateBindings) {
        updateRasterOverlayBindings(context, usdManager, tileMapServiceRasterOverlayPath);
    }
}

void processCesiumWebMapTileServiceRasterOverlayChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& webMapTileServiceRasterOverlayPath,
    const std::vector<pxr::TfToken>& properties) {
    auto pWebMapTileServiceRasterOverlay =
        usdManager.getAssetRegistry().getWebMapTileServiceRasterOverlay(webMapTileServiceRasterOverlayPath);
    if (!pWebMapTileServiceRasterOverlay) {
        return;
    }

    auto pCesiumWebMapTileServiceRasterOverlay =
        context.getAssetRegistry().getWebMapTileServiceRasterOverlay(webMapTileServiceRasterOverlayPath.GetString());
    if (!pWebMapTileServiceRasterOverlay) {
        return;
    }

    // Process base class first
    processCesiumRasterOverlayChanged(context, usdManager, webMapTileServiceRasterOverlayPath, properties);

    auto reset = false;
    auto updateBindings = false;

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumUrl || property == pxr::CesiumTokens->cesiumLayer ||
            property == pxr::CesiumTokens->cesiumStyle || property == pxr::CesiumTokens->cesiumFormat ||
            property == pxr::CesiumTokens->cesiumTileMatrixSetId ||
            property == pxr::CesiumTokens->cesiumSpecifyTileMatrixSetLabels ||
            property == pxr::CesiumTokens->cesiumTileMatrixSetLabelPrefix ||
            property == pxr::CesiumTokens->cesiumTileMatrixSetLabels ||
            property == pxr::CesiumTokens->cesiumUseWebMercatorProjection ||
            property == pxr::CesiumTokens->cesiumSpecifyTilingScheme ||
            property == pxr::CesiumTokens->cesiumRootTilesX || property == pxr::CesiumTokens->cesiumRootTilesY ||
            property == pxr::CesiumTokens->cesiumWest || property == pxr::CesiumTokens->cesiumEast ||
            property == pxr::CesiumTokens->cesiumSouth || property == pxr::CesiumTokens->cesiumNorth ||
            property == pxr::CesiumTokens->cesiumSpecifyZoomLevels ||
            property == pxr::CesiumTokens->cesiumMinimumZoomLevel ||
            property == pxr::CesiumTokens->cesiumMaximumZoomLevel) {
            reset = true;
            updateBindings = true;
        }
    }

    if (reset) {
        resetWebMapTileServiceRasterOverlay(*pWebMapTileServiceRasterOverlay, *pCesiumWebMapTileServiceRasterOverlay);
    }

    if (updateBindings) {
        updateRasterOverlayBindings(context, usdManager, webMapTileServiceRasterOverlayPath);
    }
}

void processCesiumGeoreferenceChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& georeferencePath,
    const std::vector<pxr::TfToken>& properties) {
    const auto pGeoreference = usdManager.getAssetRegistry().getGeoreference(georeferencePath);
    if (!pGeoreference) {
        return;
    }

    auto updateGeoreference = false;
    auto updateBindings = false;
    auto reloadTilesets = false;

    // clang-format off
    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumGeoreferenceOriginLongitude ||
            property == pxr::CesiumTokens->cesiumGeoreferenceOriginLatitude ||
            property == pxr::CesiumTokens->cesiumGeoreferenceOriginHeight) {
            updateGeoreference = true;
            updateBindings = true;
        } else if (property == pxr::CesiumTokens->cesiumEllipsoidBinding) {
            updateGeoreference = true;
            updateBindings = true;
            reloadTilesets = true;
        }
    }
    // clang-format on

    if (updateGeoreference) {
        pGeoreference->update();
    }

    if (updateBindings) {
        updateGeoreferenceBindings(context, usdManager, reloadTilesets);
    }
}

void processCesiumIonServerChanged(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& ionServerPath,
    const std::vector<pxr::TfToken>& properties) {
    auto pIonServer = usdManager.getAssetRegistry().getIonServer(ionServerPath);
    if (!pIonServer) {
        return;
    }

    auto reloadSession = false;
    auto updateBindings = false;

    // No change tracking needed for
    // * displayName

    for (const auto& property : properties) {
        if (property == pxr::CesiumTokens->cesiumIonServerUrl || property == pxr::CesiumTokens->cesiumIonServerApiUrl ||
            property == pxr::CesiumTokens->cesiumIonServerApplicationId) {
            reloadSession = true;
            updateBindings = true;
        } else if (
            property == pxr::CesiumTokens->cesiumProjectDefaultIonAccessToken ||
            property == pxr::CesiumTokens->cesiumProjectDefaultIonAccessTokenId) {
            updateBindings = true;
        }
    }

    if (reloadSession) {
        context.getCesiumIonSessionManager()
            .getOrCreateSession(
                pIonServer->getIonServerUrl(),
                pIonServer->getIonServerApiUrl(),
                pIonServer->getIonServerApplicationId())
            ->resume();
    }

    if (updateBindings) {
        updateIonServerBindings(context, usdManager);
    }
}

void processCesiumCartographicPolygonChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& cartographicPolygonPath,
    const std::vector<pxr::TfToken>& properties) {

    // Process globe anchor API schema first
    processCesiumGlobeAnchorChanged(context, usdManager, cartographicPolygonPath, properties);

    auto updateBindings = false;

    for (const auto& property : properties) {
        if (property == pxr::UsdTokens2->points) {
            updateBindings = true;
        }
    }

    if (updateBindings) {
        updateCartographicPolygonBindings(context, usdManager, cartographicPolygonPath);
    }
}

void processUsdShaderChanged(
    const Context& context,
    const UsdManager& usdManager,
    const pxr::SdfPath& shaderPath,
    const std::vector<pxr::TfToken>& properties) {
    const auto usdShader = UsdUtil::getUsdShader(usdManager.getUsdStage(), shaderPath);
    const auto materialPath = shaderPath.GetParentPath();

    if (!UsdUtil::isUsdMaterial(usdManager.getUsdStage(), materialPath)) {
        // Skip if parent path is not a material
        return;
    }

    for (const auto& property : properties) {
        const auto inputNamespace = std::string_view("inputs:");

        const auto& attributeName = property.GetString();

        if (attributeName.rfind(inputNamespace) != 0) {
            // Skip if changed attribute is not a shader input
            return;
        }

        const auto inputName = pxr::TfToken(attributeName.substr(inputNamespace.size()));

        const auto shaderInput = usdShader.GetInput(inputName);
        if (!shaderInput.IsDefined()) {
            // Skip if changed attribute is not a shader input
            return;
        }

        if (shaderInput.HasConnectedSource()) {
            // Skip if shader input is connected to something else
            return;
        }

        if (!context.getSubsystem().materialHasCesiumNodes(materialPath.GetString())) {
            // Simple materials can be skipped. We only need to handle materials that have been copied to each tile.
            return;
        }

        if (!context.getSubsystem().isShaderConnectedToMaterial(materialPath.GetString(), shaderPath.GetString())) {
            // Skip if shader is not connected to the material
            return;
        }

        const auto& tilesets = usdManager.getAssetRegistry().getTilesets();
        for (const auto& pTileset : tilesets) {
            if (pTileset->getMaterialPath() == materialPath) {
                auto pCesiumTileset = context.getAssetRegistry().getTileset(pTileset->getPath().GetString());
                if (pCesiumTileset) {
                    pCesiumTileset->updateShaderInput(shaderPath.GetString(), property);
                }
            }
        }

        context.getSubsystem().updateShaderInput(materialPath.GetString(), shaderPath.GetString(), property);
    }
}

[[nodiscard]] bool processCesiumDataRemoved(UsdManager& usdManager, const pxr::SdfPath& dataPath) {
    const auto reloadStage = isFirstData(usdManager, dataPath);
    usdManager.getAssetRegistry().removeData(dataPath);
    return reloadStage;
}

void processCesiumEllipsoidRemoved(const Context& context, UsdManager& usdManager, const pxr::SdfPath& ellipsoidPath) {
    usdManager.getAssetRegistry().removeEllipsoid(ellipsoidPath);
    updateEllipsoidBindings(context, usdManager, ellipsoidPath);
}

void processCesiumTilesetRemoved(Context& context, UsdManager& usdManager, const pxr::SdfPath& tilesetPath) {
    usdManager.getAssetRegistry().removeTileset(tilesetPath);
    context.getAssetRegistry().removeTileset(tilesetPath.GetString());
}

void processCesiumIonRasterOverlayRemoved(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& ionRasterOverlayPath) {
    usdManager.getAssetRegistry().removeIonRasterOverlay(ionRasterOverlayPath);
    context.getAssetRegistry().removeIonRasterOverlay(ionRasterOverlayPath.GetString());
    updateRasterOverlayBindings(context, usdManager, ionRasterOverlayPath);
}

void processCesiumPolygonRasterOverlayRemoved(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& polygonRasterOverlayPath) {
    usdManager.getAssetRegistry().removePolygonRasterOverlay(polygonRasterOverlayPath);
    context.getAssetRegistry().removePolygonRasterOverlay(polygonRasterOverlayPath.GetString());
    updateRasterOverlayBindings(context, usdManager, polygonRasterOverlayPath);
}

void processCesiumWebMapServiceRasterOverlayRemoved(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& webMapServiceRasterOverlayPath) {
    usdManager.getAssetRegistry().removeWebMapServiceRasterOverlay(webMapServiceRasterOverlayPath);
    context.getAssetRegistry().removeWebMapServiceRasterOverlay(webMapServiceRasterOverlayPath.GetString());
    updateRasterOverlayBindings(context, usdManager, webMapServiceRasterOverlayPath);
}

void processCesiumTileMapServiceRasterOverlayRemoved(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& tileMapServiceRasterOverlayPath) {
    usdManager.getAssetRegistry().removeTileMapServiceRasterOverlay(tileMapServiceRasterOverlayPath);
    context.getAssetRegistry().removeTileMapServiceRasterOverlay(tileMapServiceRasterOverlayPath.GetString());
    updateRasterOverlayBindings(context, usdManager, tileMapServiceRasterOverlayPath);
}

void processCesiumWebMapTileServiceRasterOverlayRemoved(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& webMapTileServiceRasterOverlayPath) {
    usdManager.getAssetRegistry().removeWebMapTileServiceRasterOverlay(webMapTileServiceRasterOverlayPath);
    context.getAssetRegistry().removeWebMapTileServiceRasterOverlay(webMapTileServiceRasterOverlayPath.GetString());
    updateRasterOverlayBindings(context, usdManager, webMapTileServiceRasterOverlayPath);
}

void processCesiumGeoreferenceRemoved(
    const Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& georeferencePath) {
    usdManager.getAssetRegistry().removeGeoreference(georeferencePath);
    updateGeoreferenceBindings(context, usdManager, true);
}

void processCesiumGlobeAnchorRemoved(
    const Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& globeAnchorPath) {
    usdManager.getAssetRegistry().removeGlobeAnchor(globeAnchorPath);
    updateGlobeAnchorBindings(context, usdManager, globeAnchorPath);
}

void processCesiumIonServerRemoved(const Context& context, UsdManager& usdManager, const pxr::SdfPath& ionServerPath) {
    usdManager.getAssetRegistry().removeIonServer(ionServerPath);
    updateIonServerBindings(context, usdManager);
}

void processCesiumCartographicPolygonRemoved(
    const Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& cartographicPolygonPath) {
    usdManager.getAssetRegistry().removeCartographicPolygon(cartographicPolygonPath);
    processCesiumGlobeAnchorRemoved(context, usdManager, cartographicPolygonPath);
    updateCartographicPolygonBindings(context, usdManager, cartographicPolygonPath);
}

[[nodiscard]] bool processCesiumDataAdded(UsdManager& usdManager, const pxr::SdfPath& dataPath) {
    if (usdManager.getAssetRegistry().getData(dataPath)) {
        return false;
    }

    usdManager.getAssetRegistry().addData(dataPath);
    return isFirstData(usdManager, dataPath);
}

void processCesiumEllipsoidAdded(const Context& context, UsdManager& usdManager, const pxr::SdfPath& ellipsoidPath) {
    if (usdManager.getAssetRegistry().getEllipsoid(ellipsoidPath)) {
        return;
    }

    usdManager.getAssetRegistry().addEllipsoid(ellipsoidPath);
    updateEllipsoidBindings(context, usdManager, ellipsoidPath);
}

void processCesiumGlobeAnchorAdded(
    const Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& globeAnchorPath) {
    if (usdManager.getAssetRegistry().getGlobeAnchor(globeAnchorPath)) {
        return;
    }

    usdManager.getAssetRegistry().addGlobeAnchor(globeAnchorPath);
    updateGlobeAnchorBindings(context, usdManager, globeAnchorPath);
}

Cesium3DTilesSelection::TilesetOptions getTilesetOptions(const UsdTileset& tileset) {
    Cesium3DTilesSelection::TilesetOptions options;
    options.showCreditsOnScreen = tileset.getShowCreditsOnScreen();
    options.maximumScreenSpaceError = tileset.getMaximumScreenSpaceError();
    options.preloadAncestors = tileset.getPreloadAncestors();
    options.preloadSiblings = tileset.getPreloadSiblings();
    options.forbidHoles = tileset.getForbidHoles();
    options.maximumSimultaneousTileLoads = tileset.getMaximumSimultaneousTileLoads();
    options.maximumCachedBytes = static_cast<int64_t>(tileset.getMaximumCachedBytes());
    options.loadingDescendantLimit = tileset.getLoadingDescendantLimit();
    options.enableFrustumCulling = tileset.getEnableFrustumCulling();
    options.enableFogCulling = tileset.getEnableFogCulling();
    options.enforceCulledScreenSpaceError = tileset.getEnforceCulledScreenSpaceError();
    options.culledScreenSpaceError = tileset.getCulledScreenSpaceError();
    options.mainThreadLoadingTimeLimit = tileset.getMainThreadLoadingTimeLimit();
    return options;
}

void processCesiumTilesetAdded(Context& context, UsdManager& usdManager, const pxr::SdfPath& tilesetPath) {
    if (UsdUtil::hasCesiumGlobeAnchor(usdManager.getUsdStage(), tilesetPath)) {
        processCesiumGlobeAnchorAdded(context, usdManager, tilesetPath);
    }

    if (usdManager.getAssetRegistry().getTileset(tilesetPath)) {
        return;
    }

    const auto& tileset = usdManager.getAssetRegistry().addTileset(tilesetPath);

    std::string name = UsdUtil::getName(usdManager.getUsdStage(), tilesetPath);

    auto& cesiumTileset = context.getAssetRegistry().addTileset(
        tilesetPath.GetString(),
        name,
        tileset.getSourceType(),
        tileset.getUrl(),
        tileset.getIonAssetId(),
        tileset.getIonAccessToken(),
        tileset.getIonApiUrl(),
        UsdUtil::convertPathsToStrings(tileset.getRasterOverlayPaths()),
        tileset.getEllipsoid(),
        getTilesetOptions(tileset));

    cesiumTileset.setSuspendUpdate(tileset.getSuspendUpdate());
    cesiumTileset.setSmoothNormals(tileset.getSmoothNormals(), true /* deferReload*/);
    cesiumTileset.setShowCreditsOnScreen(tileset.getShowCreditsOnScreen(), true /* deferReload  */);
    cesiumTileset.setPointSize(tileset.getPointSize(), true /* deferReload  */);
    cesiumTileset.setMaterialPath(tileset.getMaterialPath().GetString(), true /* deferReload  */);
    cesiumTileset.setDisplayColorAndOpacity(tileset.getDisplayColor(), tileset.getDisplayOpacity());
}

CesiumRasterOverlays::RasterOverlayOptions getRasterOverlayOptions(const UsdRasterOverlay& rasterOverlay) {
    CesiumRasterOverlays::RasterOverlayOptions options;
    options.showCreditsOnScreen = rasterOverlay.getShowCreditsOnScreen();
    options.maximumScreenSpaceError = rasterOverlay.getMaximumScreenSpaceError();
    options.maximumTextureSize = rasterOverlay.getMaximumTextureSize();
    options.maximumSimultaneousTileLoads = rasterOverlay.getMaximumSimultaneousTileLoads();
    options.subTileCacheBytes = rasterOverlay.getSubTileCacheBytes();
    return options;
}

void setRasterOverlayInitialSettings(
    const UsdRasterOverlay& usdRasterOverlay,
    CesiumRasterOverlay& cesiumRasterOverlay) {
    cesiumRasterOverlay.setOverlayRenderMethod(usdRasterOverlay.getOverlayRenderMethod());
    cesiumRasterOverlay.setAlpha(usdRasterOverlay.getAlpha());
    cesiumRasterOverlay.setShowCreditsOnScreen(usdRasterOverlay.getShowCreditsOnScreen(), true /* referReload */);
}

void processCesiumIonRasterOverlayAdded(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& ionRasterOverlayPath) {
    if (usdManager.getAssetRegistry().getIonRasterOverlay(ionRasterOverlayPath)) {
        return;
    }

    const auto& ionRasterOverlay = usdManager.getAssetRegistry().addIonRasterOverlay(ionRasterOverlayPath);

    std::string name = UsdUtil::getName(usdManager.getUsdStage(), ionRasterOverlayPath);

    auto& cesiumRasterOverlay = context.getAssetRegistry().addIonRasterOverlay(
        ionRasterOverlayPath.GetString(),
        name,
        ionRasterOverlay.getIonAssetId(),
        ionRasterOverlay.getIonAccessToken(),
        ionRasterOverlay.getIonApiUrl(),
        ionRasterOverlay.getEllipsoid(),
        getRasterOverlayOptions(ionRasterOverlay));

    setRasterOverlayInitialSettings(ionRasterOverlay, cesiumRasterOverlay);
    updateRasterOverlayBindings(context, usdManager, ionRasterOverlayPath);
}

void processCesiumPolygonRasterOverlayAdded(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& polygonRasterOverlayPath) {
    if (usdManager.getAssetRegistry().getPolygonRasterOverlay(polygonRasterOverlayPath)) {
        return;
    }

    const auto& polygonRasterOverlay = usdManager.getAssetRegistry().addPolygonRasterOverlay(polygonRasterOverlayPath);

    std::string name = UsdUtil::getName(usdManager.getUsdStage(), polygonRasterOverlayPath);

    auto cartographicPolygons = polygonRasterOverlay.getCartographicPolygons();

    auto& cesiumRasterOverlay = context.getAssetRegistry().addPolygonRasterOverlay(
        polygonRasterOverlayPath.GetString(),
        name,
        cartographicPolygons.first /* cartographicPolygons */,
        polygonRasterOverlay.getInvertSelection(),
        polygonRasterOverlay.getExcludeSelectedTiles(),
        cartographicPolygons.second /* ellipsoid */,
        getRasterOverlayOptions(polygonRasterOverlay));

    setRasterOverlayInitialSettings(polygonRasterOverlay, cesiumRasterOverlay);
    updateRasterOverlayBindings(context, usdManager, polygonRasterOverlayPath);
}

void processCesiumWebMapServiceRasterOverlayAdded(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& webMapServiceRasterOverlayPath) {
    if (usdManager.getAssetRegistry().getWebMapServiceRasterOverlay(webMapServiceRasterOverlayPath)) {
        return;
    }

    const auto& webMapServiceRasterOverlay =
        usdManager.getAssetRegistry().addWebMapServiceRasterOverlay(webMapServiceRasterOverlayPath);

    std::string name = UsdUtil::getName(usdManager.getUsdStage(), webMapServiceRasterOverlayPath);

    auto& cesiumRasterOverlay = context.getAssetRegistry().addWebMapServiceRasterOverlay(
        webMapServiceRasterOverlayPath.GetString(),
        name,
        webMapServiceRasterOverlay.getBaseUrl(),
        getWebMapServiceRasterOverlayOptions(webMapServiceRasterOverlay),
        webMapServiceRasterOverlay.getEllipsoid(),
        getRasterOverlayOptions(webMapServiceRasterOverlay));

    setRasterOverlayInitialSettings(webMapServiceRasterOverlay, cesiumRasterOverlay);
    updateRasterOverlayBindings(context, usdManager, webMapServiceRasterOverlayPath);
}

void processCesiumTileMapServiceRasterOverlayAdded(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& tileMapServiceRasterOverlayPath) {
    if (usdManager.getAssetRegistry().getTileMapServiceRasterOverlay(tileMapServiceRasterOverlayPath)) {
        return;
    }

    const auto& tileMapServiceRasterOverlay =
        usdManager.getAssetRegistry().addTileMapServiceRasterOverlay(tileMapServiceRasterOverlayPath);

    std::string name = UsdUtil::getName(usdManager.getUsdStage(), tileMapServiceRasterOverlayPath);

    auto& cesiumRasterOverlay = context.getAssetRegistry().addTileMapServiceRasterOverlay(
        tileMapServiceRasterOverlayPath.GetString(),
        name,
        tileMapServiceRasterOverlay.getUrl(),
        getTileMapServiceRasterOverlayOptions(tileMapServiceRasterOverlay),
        tileMapServiceRasterOverlay.getEllipsoid(),
        getRasterOverlayOptions(tileMapServiceRasterOverlay));

    setRasterOverlayInitialSettings(tileMapServiceRasterOverlay, cesiumRasterOverlay);
    updateRasterOverlayBindings(context, usdManager, tileMapServiceRasterOverlayPath);
}

void processCesiumWebMapTileServiceRasterOverlayAdded(
    Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& webMapTileServiceRasterOverlayPath) {
    if (usdManager.getAssetRegistry().getWebMapTileServiceRasterOverlay(webMapTileServiceRasterOverlayPath)) {
        return;
    }

    const auto& webMapTileServiceRasterOverlay =
        usdManager.getAssetRegistry().addWebMapTileServiceRasterOverlay(webMapTileServiceRasterOverlayPath);

    std::string name = UsdUtil::getName(usdManager.getUsdStage(), webMapTileServiceRasterOverlayPath);

    auto& cesiumRasterOverlay = context.getAssetRegistry().addWebMapTileServiceRasterOverlay(
        webMapTileServiceRasterOverlayPath.GetString(),
        name,
        webMapTileServiceRasterOverlay.getUrl(),
        getWebMapTileServiceRasterOverlayOptions(webMapTileServiceRasterOverlay),
        webMapTileServiceRasterOverlay.getEllipsoid(),
        getRasterOverlayOptions(webMapTileServiceRasterOverlay));

    setRasterOverlayInitialSettings(webMapTileServiceRasterOverlay, cesiumRasterOverlay);
    updateRasterOverlayBindings(context, usdManager, webMapTileServiceRasterOverlayPath);
}

void processCesiumGeoreferenceAdded(
    const Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& georeferencePath) {
    if (usdManager.getAssetRegistry().getGeoreference(georeferencePath)) {
        return;
    }

    usdManager.getAssetRegistry().addGeoreference(georeferencePath);
    updateGeoreferenceBindings(context, usdManager, true);
}

void processCesiumIonServerAdded(Context& context, UsdManager& usdManager, const pxr::SdfPath& ionServerPath) {
    if (usdManager.getAssetRegistry().getIonServer(ionServerPath)) {
        return;
    }

    auto& ionServer = usdManager.getAssetRegistry().addIonServer(ionServerPath);

    context.getCesiumIonSessionManager()
        .getOrCreateSession(
            ionServer.getIonServerUrl(), ionServer.getIonServerApiUrl(), ionServer.getIonServerApplicationId())
        ->resume();

    updateIonServerBindings(context, usdManager);
}

void processCesiumCartographicPolygonAdded(
    const Context& context,
    UsdManager& usdManager,
    const pxr::SdfPath& cartographicPolygonPath) {
    if (UsdUtil::hasCesiumGlobeAnchor(usdManager.getUsdStage(), cartographicPolygonPath)) {
        processCesiumGlobeAnchorAdded(context, usdManager, cartographicPolygonPath);
    }

    if (usdManager.getAssetRegistry().getCartographicPolygon(cartographicPolygonPath)) {
        return;
    }

    usdManager.getAssetRegistry().addCartographicPolygon(cartographicPolygonPath);
    updateCartographicPolygonBindings(context, usdManager, cartographicPolygonPath);
}

} // namespace

UsdNotificationHandler::UsdNotificationHandler(Context* pContext, UsdManager* pUsdManager)
    : _pContext(pContext)
    , _pUsdManager(pUsdManager)
    , _noticeListenerKey(
          pxr::TfNotice::Register(pxr::TfCreateWeakPtr(this), &UsdNotificationHandler::onObjectsChanged)) {}

UsdNotificationHandler::~UsdNotificationHandler() {
    pxr::TfNotice::Revoke(_noticeListenerKey);
}

void UsdNotificationHandler::onStageLoaded() {
    // Insert prims manually since USD doesn't notify us about changes when the stage is first loaded
    for (const auto& prim : _pUsdManager->getUsdStage()->Traverse()) {
        const auto type = getTypeFromStage(prim.GetPath());
        if (type != ChangedPrimType::OTHER) {
            insertAddedPrim(prim.GetPath(), type);
        }
    }

    // Process changes immediately
    processChangedPrims();
}

void UsdNotificationHandler::onUpdateFrame() {
    const auto reloadStage = processChangedPrims();

    if (reloadStage) {
        _pUsdManager->reloadStage();
    }
}

void UsdNotificationHandler::clear() {
    _changedPrims.clear();
}

bool UsdNotificationHandler::processChangedPrims() {
    std::vector<ChangedPrim> consolidatedChangedPrims;

    ChangedPrim* pPrevious = nullptr;

    for (const auto& changedPrim : _changedPrims) {
        if (pPrevious && changedPrim.primPath == pPrevious->primPath) {
            if (pPrevious->changedType == ChangedType::PRIM_ADDED &&
                changedPrim.changedType == ChangedType::PROPERTY_CHANGED) {
                // Ignore property changes that occur immediately after the prim is added. This avoids unecessary churn.
                continue;
            }

            if (pPrevious->changedType == ChangedType::PROPERTY_CHANGED &&
                changedPrim.changedType == ChangedType::PROPERTY_CHANGED) {
                // Consolidate property changes so that they can be processed together
                CppUtil::append(pPrevious->properties, changedPrim.properties);
                continue;
            }
        }

        consolidatedChangedPrims.push_back(changedPrim);

        pPrevious = &consolidatedChangedPrims.back();
    }

    _changedPrims.clear();

    auto reloadStage = false;

    for (const auto& changedPrim : consolidatedChangedPrims) {
        reloadStage = processChangedPrim(changedPrim) || reloadStage;
    }

    // Process newly added changes
    if (!_changedPrims.empty()) {
        reloadStage = processChangedPrims() || reloadStage;
    }

    return reloadStage;
}

bool UsdNotificationHandler::processChangedPrim(const ChangedPrim& changedPrim) const {
    auto reloadStage = false;

    switch (changedPrim.changedType) {
        case ChangedType::PROPERTY_CHANGED:
            switch (changedPrim.primType) {
                case ChangedPrimType::CESIUM_DATA:
                    reloadStage = processCesiumDataChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_ELLIPSOID:
                    processCesiumEllipsoidChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_TILESET:
                    processCesiumTilesetChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_ION_RASTER_OVERLAY:
                    processCesiumIonRasterOverlayChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_POLYGON_RASTER_OVERLAY:
                    processCesiumPolygonRasterOverlayChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_WEB_MAP_SERVICE_RASTER_OVERLAY:
                    processCesiumWebMapServiceRasterOverlayChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_TILE_MAP_SERVICE_RASTER_OVERLAY:
                    processCesiumTileMapServiceRasterOverlayChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_WEB_MAP_TILE_SERVICE_RASTER_OVERLAY:
                    processCesiumWebMapTileServiceRasterOverlayChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_GEOREFERENCE:
                    processCesiumGeoreferenceChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_GLOBE_ANCHOR:
                    processCesiumGlobeAnchorChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_ION_SERVER:
                    processCesiumIonServerChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::CESIUM_CARTOGRAPHIC_POLYGON:
                    processCesiumCartographicPolygonChanged(
                        *_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::USD_SHADER:
                    processUsdShaderChanged(*_pContext, *_pUsdManager, changedPrim.primPath, changedPrim.properties);
                    break;
                case ChangedPrimType::OTHER:
                    break;
            }
            break;
        case ChangedType::PRIM_ADDED:
            switch (changedPrim.primType) {
                case ChangedPrimType::CESIUM_DATA:
                    reloadStage = processCesiumDataAdded(*_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_ELLIPSOID:
                    processCesiumEllipsoidAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_TILESET:
                    processCesiumTilesetAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_ION_RASTER_OVERLAY:
                    processCesiumIonRasterOverlayAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_POLYGON_RASTER_OVERLAY:
                    processCesiumPolygonRasterOverlayAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_WEB_MAP_SERVICE_RASTER_OVERLAY:
                    processCesiumWebMapServiceRasterOverlayAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_TILE_MAP_SERVICE_RASTER_OVERLAY:
                    processCesiumTileMapServiceRasterOverlayAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_WEB_MAP_TILE_SERVICE_RASTER_OVERLAY:
                    processCesiumWebMapTileServiceRasterOverlayAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_GEOREFERENCE:
                    processCesiumGeoreferenceAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_GLOBE_ANCHOR:
                    processCesiumGlobeAnchorAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_ION_SERVER:
                    processCesiumIonServerAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_CARTOGRAPHIC_POLYGON:
                    processCesiumCartographicPolygonAdded(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::USD_SHADER:
                case ChangedPrimType::OTHER:
                    break;
            }
            break;
        case ChangedType::PRIM_REMOVED:
            switch (changedPrim.primType) {
                case ChangedPrimType::CESIUM_DATA:
                    reloadStage = processCesiumDataRemoved(*_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_ELLIPSOID:
                    processCesiumEllipsoidRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_TILESET:
                    processCesiumTilesetRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_ION_RASTER_OVERLAY:
                    processCesiumIonRasterOverlayRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_POLYGON_RASTER_OVERLAY:
                    processCesiumPolygonRasterOverlayRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_WEB_MAP_SERVICE_RASTER_OVERLAY:
                    processCesiumWebMapServiceRasterOverlayRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_TILE_MAP_SERVICE_RASTER_OVERLAY:
                    processCesiumTileMapServiceRasterOverlayRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_WEB_MAP_TILE_SERVICE_RASTER_OVERLAY:
                    processCesiumWebMapTileServiceRasterOverlayRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_GEOREFERENCE:
                    processCesiumGeoreferenceRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_GLOBE_ANCHOR:
                    processCesiumGlobeAnchorRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_ION_SERVER:
                    processCesiumIonServerRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::CESIUM_CARTOGRAPHIC_POLYGON:
                    processCesiumCartographicPolygonRemoved(*_pContext, *_pUsdManager, changedPrim.primPath);
                    break;
                case ChangedPrimType::USD_SHADER:
                case ChangedPrimType::OTHER:
                    break;
            }
            break;
    }

    return reloadStage;
}

void UsdNotificationHandler::onObjectsChanged(const pxr::UsdNotice::ObjectsChanged& objectsChanged) {
    if (!_pUsdManager->hasUsdStage()) {
        return;
    }

    const auto resyncedPaths = objectsChanged.GetResyncedPaths();
    for (const auto& path : resyncedPaths) {
        if (path.IsPrimPath()) {
            if (UsdUtil::primExists(_pUsdManager->getUsdStage(), path)) {
                // A prim is resynced when it is added to the stage or when an API schema is applied to it, e.g. when
                // a material or globe anchor is assigned to a tileset for the first time. We let onPrimAdded get
                // called potentially multiple times so that API schemas can be registered. There are checks later
                // that prevent the prim from being added to the asset registry twice.
                onPrimAdded(path);
            } else {
                onPrimRemoved(path);
            }
        } else if (path.IsPropertyPath()) {
            onPropertyChanged(path);
        }
    }

    const auto changedPaths = objectsChanged.GetChangedInfoOnlyPaths();
    for (const auto& path : changedPaths) {
        if (path.IsPropertyPath()) {
            onPropertyChanged(path);
        }
    }
}

void UsdNotificationHandler::onPrimAdded(const pxr::SdfPath& primPath) {
    const auto type = getTypeFromStage(primPath);
    if (type != ChangedPrimType::OTHER) {
        insertAddedPrim(primPath, type);
    }

    // USD only notifies us about the top-most prim being added. Find all descendant prims
    // and add those as well (recursively)
    const auto prim = _pUsdManager->getUsdStage()->GetPrimAtPath(primPath);
    for (const auto& child : prim.GetAllChildren()) {
        onPrimAdded(child.GetPath());
    }
}

void UsdNotificationHandler::onPrimRemoved(const pxr::SdfPath& primPath) {
    // USD only notifies us about the top-most prim being removed. Find all descendant prims
    // and remove those as well. Since the prims no longer exist on the stage we need
    // to look the paths in _changedPrims and the asset registry.

    // Remove prims that haven't been added to asset registry yet
    // This needs to be an index-based for loop since _changedPrims can grow in size
    const auto changedPrimsCount = _changedPrims.size();
    for (uint64_t i = 0; i < changedPrimsCount; ++i) {
        if (_changedPrims[i].changedType == ChangedType::PRIM_ADDED) {
            if (isPrimOrDescendant(_changedPrims[i].primPath, primPath)) {
                insertRemovedPrim(_changedPrims[i].primPath, _changedPrims[i].primType);
            }
        }
    }

    // Remove prims in the asset registry
    const auto& ellipsoids = _pUsdManager->getAssetRegistry().getEllipsoids();
    for (const auto& pEllipsoid : ellipsoids) {
        const auto ellipsoidPath = pEllipsoid->getPath();
        if (isPrimOrDescendant(ellipsoidPath, primPath)) {
            insertRemovedPrim(ellipsoidPath, ChangedPrimType::CESIUM_ELLIPSOID);
        }
    }

    const auto& tilesets = _pUsdManager->getAssetRegistry().getTilesets();
    for (const auto& pTileset : tilesets) {
        const auto tilesetPath = pTileset->getPath();
        if (isPrimOrDescendant(tilesetPath, primPath)) {
            insertRemovedPrim(tilesetPath, ChangedPrimType::CESIUM_TILESET);
        }
    }

    const auto& ionRasterOverlays = _pUsdManager->getAssetRegistry().getIonRasterOverlays();
    for (const auto& pIonRasterOverlay : ionRasterOverlays) {
        const auto ionRasterOverlayPath = pIonRasterOverlay->getPath();
        if (isPrimOrDescendant(ionRasterOverlayPath, primPath)) {
            insertRemovedPrim(ionRasterOverlayPath, ChangedPrimType::CESIUM_ION_RASTER_OVERLAY);
        }
    }

    const auto& polygonRasterOverlays = _pUsdManager->getAssetRegistry().getPolygonRasterOverlays();
    for (const auto& pPolygonRasterOverlay : polygonRasterOverlays) {
        const auto polygonRasterOverlayPath = pPolygonRasterOverlay->getPath();
        if (isPrimOrDescendant(polygonRasterOverlayPath, primPath)) {
            insertRemovedPrim(polygonRasterOverlayPath, ChangedPrimType::CESIUM_POLYGON_RASTER_OVERLAY);
        }
    }

    const auto& webMapServiceRasterOverlays = _pUsdManager->getAssetRegistry().getWebMapServiceRasterOverlays();
    for (const auto& pWebMapServiceRasterOverlay : webMapServiceRasterOverlays) {
        const auto webMapServiceRasterOverlayPath = pWebMapServiceRasterOverlay->getPath();
        if (isPrimOrDescendant(webMapServiceRasterOverlayPath, primPath)) {
            insertRemovedPrim(webMapServiceRasterOverlayPath, ChangedPrimType::CESIUM_WEB_MAP_SERVICE_RASTER_OVERLAY);
        }
    }

    const auto& tileMapServiceRasterOverlays = _pUsdManager->getAssetRegistry().getTileMapServiceRasterOverlays();
    for (const auto& pTileMapServiceRasterOverlay : tileMapServiceRasterOverlays) {
        const auto tileMapServiceRasterOverlayPath = pTileMapServiceRasterOverlay->getPath();
        if (isPrimOrDescendant(tileMapServiceRasterOverlayPath, primPath)) {
            insertRemovedPrim(tileMapServiceRasterOverlayPath, ChangedPrimType::CESIUM_TILE_MAP_SERVICE_RASTER_OVERLAY);
        }
    }

    const auto& webMapTileServiceRasterOverlays = _pUsdManager->getAssetRegistry().getWebMapTileServiceRasterOverlays();
    for (const auto& pWebMapTileServiceRasterOverlay : webMapTileServiceRasterOverlays) {
        const auto webMapTileServiceRasterOverlayPath = pWebMapTileServiceRasterOverlay->getPath();
        if (isPrimOrDescendant(webMapTileServiceRasterOverlayPath, primPath)) {
            insertRemovedPrim(
                webMapTileServiceRasterOverlayPath, ChangedPrimType::CESIUM_WEB_MAP_TILE_SERVICE_RASTER_OVERLAY);
        }
    }

    const auto& georeferences = _pUsdManager->getAssetRegistry().getGeoreferences();
    for (const auto& pGeoreference : georeferences) {
        const auto georeferencePath = pGeoreference->getPath();
        if (isPrimOrDescendant(georeferencePath, primPath)) {
            insertRemovedPrim(georeferencePath, ChangedPrimType::CESIUM_GEOREFERENCE);
        }
    }

    const auto& ionServers = _pUsdManager->getAssetRegistry().getIonServers();
    for (const auto& pIonServer : ionServers) {
        const auto ionServerPath = pIonServer->getPath();
        if (isPrimOrDescendant(ionServerPath, primPath)) {
            insertRemovedPrim(ionServerPath, ChangedPrimType::CESIUM_ION_SERVER);
        }
    }

    const auto& cartographicPolygons = _pUsdManager->getAssetRegistry().getCartographicPolygons();
    for (const auto& pCartographicPolygon : cartographicPolygons) {
        const auto cartographicPolygonPath = pCartographicPolygon->getPath();
        if (isPrimOrDescendant(cartographicPolygonPath, primPath)) {
            insertRemovedPrim(cartographicPolygonPath, ChangedPrimType::CESIUM_CARTOGRAPHIC_POLYGON);
        }
    }

    const auto& globeAnchors = _pUsdManager->getAssetRegistry().getGlobeAnchors();
    for (const auto& pGlobeAnchor : globeAnchors) {
        const auto globeAnchorPath = pGlobeAnchor->getPath();
        const auto type = getTypeFromAssetRegistry(globeAnchorPath);
        if (type == ChangedPrimType::CESIUM_GLOBE_ANCHOR) {
            // Make sure it's not one of the types previously handled (e.g. cartographic polygon or tileset)
            if (isPrimOrDescendant(globeAnchorPath, primPath)) {
                insertRemovedPrim(globeAnchorPath, ChangedPrimType::CESIUM_GLOBE_ANCHOR);
            }
        }
    }
}

void UsdNotificationHandler::onPropertyChanged(const pxr::SdfPath& propertyPath) {
    const auto& propertyName = propertyPath.GetNameToken();
    const auto primPath = propertyPath.GetPrimPath();
    const auto type = getTypeFromStage(primPath);
    if (type != ChangedPrimType::OTHER) {
        insertPropertyChanged(primPath, type, propertyName);
    }
}

void UsdNotificationHandler::insertAddedPrim(const pxr::SdfPath& primPath, ChangedPrimType primType) {
    _changedPrims.emplace_back(primPath, std::vector<pxr::TfToken>{}, primType, ChangedType::PRIM_ADDED);
}

void UsdNotificationHandler::insertRemovedPrim(const pxr::SdfPath& primPath, ChangedPrimType primType) {
    _changedPrims.emplace_back(primPath, std::vector<pxr::TfToken>{}, primType, ChangedType::PRIM_REMOVED);
}

void UsdNotificationHandler::insertPropertyChanged(
    const pxr::SdfPath& primPath,
    ChangedPrimType primType,
    const pxr::TfToken& propertyName) {
    _changedPrims.emplace_back(
        primPath, std::vector<pxr::TfToken>{propertyName}, primType, ChangedType::PROPERTY_CHANGED);
}

UsdNotificationHandler::ChangedPrimType UsdNotificationHandler::getTypeFromStage(const pxr::SdfPath& path) const {
    if (UsdUtil::isCesiumData(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_DATA;
    } else if (UsdUtil::isCesiumEllipsoid(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_ELLIPSOID;
    } else if (UsdUtil::isCesiumTileset(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_TILESET;
    } else if (UsdUtil::isCesiumIonRasterOverlay(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_ION_RASTER_OVERLAY;
    } else if (UsdUtil::isCesiumPolygonRasterOverlay(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_POLYGON_RASTER_OVERLAY;
    } else if (UsdUtil::isCesiumWebMapServiceRasterOverlay(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_WEB_MAP_SERVICE_RASTER_OVERLAY;
    } else if (UsdUtil::isCesiumTileMapServiceRasterOverlay(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_TILE_MAP_SERVICE_RASTER_OVERLAY;
    } else if (UsdUtil::isCesiumWebMapTileServiceRasterOverlay(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_WEB_MAP_TILE_SERVICE_RASTER_OVERLAY;
    } else if (UsdUtil::isCesiumGeoreference(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_GEOREFERENCE;
    } else if (UsdUtil::isCesiumIonServer(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_ION_SERVER;
    } else if (UsdUtil::isCesiumCartographicPolygon(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::CESIUM_CARTOGRAPHIC_POLYGON;
    } else if (UsdUtil::isUsdShader(_pUsdManager->getUsdStage(), path)) {
        return ChangedPrimType::USD_SHADER;
    } else if (UsdUtil::hasCesiumGlobeAnchor(_pUsdManager->getUsdStage(), path)) {
        // Globe anchor needs to be checked last since prim types take precedence over API schemas
        return ChangedPrimType::CESIUM_GLOBE_ANCHOR;
    }

    return ChangedPrimType::OTHER;
}

UsdNotificationHandler::ChangedPrimType
UsdNotificationHandler::getTypeFromAssetRegistry(const pxr::SdfPath& path) const {
    const auto assetType = _pUsdManager->getAssetRegistry().getAssetType(path);

    switch (assetType) {
        case AssetType::DATA:
            return ChangedPrimType::CESIUM_DATA;
        case AssetType::ELLIPSOID:
            return ChangedPrimType::CESIUM_ELLIPSOID;
        case AssetType::TILESET:
            return ChangedPrimType::CESIUM_TILESET;
        case AssetType::ION_RASTER_OVERLAY:
            return ChangedPrimType::CESIUM_ION_RASTER_OVERLAY;
        case AssetType::POLYGON_RASTER_OVERLAY:
            return ChangedPrimType::CESIUM_POLYGON_RASTER_OVERLAY;
        case AssetType::WEB_MAP_SERVICE_RASTER_OVERLAY:
            return ChangedPrimType::CESIUM_WEB_MAP_SERVICE_RASTER_OVERLAY;
        case AssetType::TILE_MAP_SERVICE_RASTER_OVERLAY:
            return ChangedPrimType::CESIUM_TILE_MAP_SERVICE_RASTER_OVERLAY;
        case AssetType::WEB_MAP_TILE_SERVICE_RASTER_OVERLAY:
            return ChangedPrimType::CESIUM_WEB_MAP_TILE_SERVICE_RASTER_OVERLAY;
        case AssetType::GEOREFERENCE:
            return ChangedPrimType::CESIUM_GEOREFERENCE;
        case AssetType::GLOBE_ANCHOR:
            return ChangedPrimType::CESIUM_GLOBE_ANCHOR;
        case AssetType::ION_SERVER:
            return ChangedPrimType::CESIUM_ION_SERVER;
        case AssetType::CARTOGRAPHIC_POLYGON:
            return ChangedPrimType::CESIUM_CARTOGRAPHIC_POLYGON;
        case AssetType::OTHER:
            return ChangedPrimType::OTHER;
    }

    return ChangedPrimType::OTHER;
}

} // namespace cesium::omniverse
