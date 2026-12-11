#include "cesium/omniverse/CesiumAssetRegistry.h"

#include "cesium/omniverse/CesiumIonRasterOverlay.h"
#include "cesium/omniverse/CesiumPolygonRasterOverlay.h"
#include "cesium/omniverse/CesiumTileMapServiceRasterOverlay.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/CesiumWebMapServiceRasterOverlay.h"
#include "cesium/omniverse/CesiumWebMapTileServiceRasterOverlay.h"
#include "cesium/omniverse/CppUtil.h"

namespace cesium::omniverse {

CesiumAssetRegistry::CesiumAssetRegistry(Context* pContext)
    : _pContext(pContext) {}

CesiumAssetRegistry::~CesiumAssetRegistry() = default;

CesiumTileset& CesiumAssetRegistry::addTileset(
    Context* pContext,
    const pxr::SdfPath& path,
    const std::string& name,
    TilesetSourceType sourceType,
    const std::string& url,
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const std::vector<const CesiumRasterOverlays::RasterOverlay*>& rasterOverlays,
    const Cesium3DTilesSelection::TilesetOptions& tilesetOptions) {
    return *_tilesets.emplace_back(std::make_unique<CesiumTileset>(
        pContext,
        path,
        name,
        _tilesetId++,
        sourceType,
        url,
        ionAssetId,
        ionAccessToken,
        ionApiUrl,
        rasterOverlays,
        tilesetOptions));
}

void CesiumAssetRegistry::removeTileset(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_tilesets, [&path](const auto& pTileset) { return pTileset->getPath() == path; });
}

CesiumTileset* CesiumAssetRegistry::getTileset(const pxr::SdfPath& path) const {
    for (const auto& pTileset : _tilesets) {
        if (pTileset->getPath() == path) {
            return pTileset.get();
        }
    }

    return nullptr;
}

CesiumRasterOverlay* CesiumAssetRegistry::getRasterOverlay(const pxr::SdfPath& path) const {
    const auto pIonRasterOverlay = getIonRasterOverlay(path);
    if (pIonRasterOverlay) {
        return pIonRasterOverlay;
    }

    const auto pPolygonRasterOverlay = getPolygonRasterOverlay(path);
    if (pPolygonRasterOverlay) {
        return pPolygonRasterOverlay;
    }

    const auto pWebMapServiceRasterOverlay = getWebMapServiceRasterOverlay(path);
    if (pWebMapServiceRasterOverlay) {
        return pWebMapServiceRasterOverlay;
    }

    const auto pTileMapServiceRasterOverlay = getTileMapServiceRasterOverlay(path);
    if (pTileMapServiceRasterOverlay) {
        return pTileMapServiceRasterOverlay;
    }

    const auto pWebMapTileServiceRasterOverlay = getWebMapTileServiceRasterOverlay(path);
    if (pWebMapTileServiceRasterOverlay) {
        return pWebMapTileServiceRasterOverlay;
    }

    return nullptr;
}

CesiumIonRasterOverlay& CesiumAssetRegistry::addIonRasterOverlay(
    const pxr::SdfPath& path,
    const std::string& name,
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_ionRasterOverlays.emplace_back(std::make_unique<CesiumIonRasterOverlay>(
        path, name, ionAssetId, ionAccessToken, ionApiUrl, rasterOverlayOptions));
}

void CesiumAssetRegistry::removeIonRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(
        _ionRasterOverlays, [&path](const auto& pIonRasterOverlay) { return pIonRasterOverlay->getPath() == path; });
}

CesiumIonRasterOverlay* CesiumAssetRegistry::getIonRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pIonRasterOverlay : _ionRasterOverlays) {
        if (pIonRasterOverlay->getPath() == path) {
            return pIonRasterOverlay.get();
        }
    }

    return nullptr;
}

CesiumPolygonRasterOverlay& CesiumAssetRegistry::addPolygonRasterOverlay(
    const pxr::SdfPath& path,
    const std::string& name,
    const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    bool invertSelection,
    bool excludeSelectedTiles,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_polygonRasterOverlays.emplace_back(std::make_unique<CesiumPolygonRasterOverlay>(
        path, name, polygons, ellipsoid, invertSelection, excludeSelectedTiles, rasterOverlayOptions));
}

void CesiumAssetRegistry::removePolygonRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_polygonRasterOverlays, [&path](const auto& pPolygonRasterOverlay) {
        return pPolygonRasterOverlay->getPath() == path;
    });
}

CesiumPolygonRasterOverlay* CesiumAssetRegistry::getPolygonRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pPolygonRasterOverlay : _polygonRasterOverlays) {
        if (pPolygonRasterOverlay->getPath() == path) {
            return pPolygonRasterOverlay.get();
        }
    }

    return nullptr;
}

CesiumWebMapServiceRasterOverlay& CesiumAssetRegistry::addWebMapServiceRasterOverlay(
    const pxr::SdfPath& path,
    const std::string& name,
    const std::string& baseUrl,
    int minimumLevel,
    int maximumLevel,
    int tileWidth,
    int tileHeight,
    const std::string& layers,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_webMapServiceRasterOverlays.emplace_back(std::make_unique<CesiumWebMapServiceRasterOverlay>(
        path, name, baseUrl, minimumLevel, maximumLevel, tileWidth, tileHeight, layers, rasterOverlayOptions));
}

void CesiumAssetRegistry::removeWebMapServiceRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_webMapServiceRasterOverlays, [&path](const auto& pWebMapServiceRasterOverlay) {
        return pWebMapServiceRasterOverlay->getPath() == path;
    });
}

CesiumWebMapServiceRasterOverlay* CesiumAssetRegistry::getWebMapServiceRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pWebMapServiceOverlay : _webMapServiceRasterOverlays) {
        if (pWebMapServiceOverlay->getPath() == path) {
            return pWebMapServiceOverlay.get();
        }
    }

    return nullptr;
}

CesiumTileMapServiceRasterOverlay& CesiumAssetRegistry::addTileMapServiceRasterOverlay(
    const pxr::SdfPath& path,
    const std::string& name,
    const std::string& url,
    int minimumZoomLevel,
    int maximumZoomLevel,
    bool specifyZoomLevels,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_tileMapServiceRasterOverlays.emplace_back(std::make_unique<CesiumTileMapServiceRasterOverlay>(
        path, name, url, minimumZoomLevel, maximumZoomLevel, specifyZoomLevels, rasterOverlayOptions));
}

void CesiumAssetRegistry::removeTileMapServiceRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_tileMapServiceRasterOverlays, [&path](const auto& pTileMapServiceRasterOverlay) {
        return pTileMapServiceRasterOverlay->getPath() == path;
    });
}

CesiumTileMapServiceRasterOverlay* CesiumAssetRegistry::getTileMapServiceRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pTileMapServiceOverlay : _tileMapServiceRasterOverlays) {
        if (pTileMapServiceOverlay->getPath() == path) {
            return pTileMapServiceOverlay.get();
        }
    }

    return nullptr;
}

CesiumWebMapTileServiceRasterOverlay& CesiumAssetRegistry::addWebMapTileServiceRasterOverlay(
    const pxr::SdfPath& path,
    const std::string& name,
    const std::string& url,
    const std::string& layer,
    const std::string& tileMatrixSetId,
    const std::string& style,
    const std::string& format,
    int minimumZoomLevel,
    int maximumZoomLevel,
    bool specifyZoomLevels,
    bool useWebMercatorProjection,
    bool specifyTilingScheme,
    double north,
    double south,
    double east,
    double west,
    bool specifyTileMatrixSetLabels,
    const std::string& tileMatrixSetLabelPrefix,
    const std::vector<std::string>& tileMatrixSetLabels,
    int rootTilesX,
    int rootTilesY,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_webMapTileServiceRasterOverlays.emplace_back(std::make_unique<CesiumWebMapTileServiceRasterOverlay>(
        path,
        name,
        url,
        layer,
        tileMatrixSetId,
        style,
        format,
        minimumZoomLevel,
        maximumZoomLevel,
        specifyZoomLevels,
        useWebMercatorProjection,
        specifyTilingScheme,
        north,
        south,
        east,
        west,
        specifyTileMatrixSetLabels,
        tileMatrixSetLabelPrefix,
        tileMatrixSetLabels,
        rootTilesX,
        rootTilesY,
        rasterOverlayOptions));
}

void CesiumAssetRegistry::removeWebMapTileServiceRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_webMapTileServiceRasterOverlays, [&path](const auto& pWebMapTileServiceRasterOverlay) {
        return pWebMapTileServiceRasterOverlay->getPath() == path;
    });
}

CesiumWebMapTileServiceRasterOverlay*
CesiumAssetRegistry::getWebMapTileServiceRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pWebMapTileServiceRasterOverlay : _webMapTileServiceRasterOverlays) {
        if (pWebMapTileServiceRasterOverlay->getPath() == path) {
            return pWebMapTileServiceRasterOverlay.get();
        }
    }

    return nullptr;
}

void CesiumAssetRegistry::clear() {
    // TODO: add more
    _tilesets.clear();
}

} // namespace cesium::omniverse
