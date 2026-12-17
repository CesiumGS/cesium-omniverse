#include "cesium/omniverse/CesiumAssetRegistry.h"

#include "cesium/omniverse/CesiumIonRasterOverlay.h"
#include "cesium/omniverse/CesiumPolygonRasterOverlay.h"
#include "cesium/omniverse/CesiumTileMapServiceRasterOverlay.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/CesiumWebMapServiceRasterOverlay.h"
#include "cesium/omniverse/CesiumWebMapTileServiceRasterOverlay.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/CppUtil.h"
#include "cesium/omniverse/ISubsystem.h"

namespace cesium::omniverse {

CesiumAssetRegistry::CesiumAssetRegistry(Context* pContext)
    : _pContext(pContext) {}

CesiumAssetRegistry::~CesiumAssetRegistry() = default;

CesiumTileset& CesiumAssetRegistry::addTileset(
    const pxr::SdfPath& path,
    const std::string& name,
    TilesetSourceType sourceType,
    const std::string& url,
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const std::vector<pxr::SdfPath>& rasterOverlayPaths,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const Cesium3DTilesSelection::TilesetOptions& tilesetOptions) {
    return *_tilesets.emplace_back(std::make_unique<CesiumTileset>(
        _pContext,
        path,
        name,
        _tilesetId++,
        sourceType,
        url,
        ionAssetId,
        ionAccessToken,
        ionApiUrl,
        rasterOverlayPaths,
        ellipsoid,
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

const std::vector<std::unique_ptr<CesiumTileset>>& CesiumAssetRegistry::getTilesets() const {
    return _tilesets;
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
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_ionRasterOverlays.emplace_back(std::make_unique<CesiumIonRasterOverlay>(
        _pContext, path, name, ionAssetId, ionAccessToken, ionApiUrl, ellipsoid, rasterOverlayOptions));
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
    bool invertSelection,
    bool excludeSelectedTiles,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_polygonRasterOverlays.emplace_back(std::make_unique<CesiumPolygonRasterOverlay>(
        _pContext, path, name, polygons, invertSelection, excludeSelectedTiles, ellipsoid, rasterOverlayOptions));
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
    const CesiumRasterOverlays::WebMapServiceRasterOverlayOptions& wmsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_webMapServiceRasterOverlays.emplace_back(std::make_unique<CesiumWebMapServiceRasterOverlay>(
        _pContext, path, name, baseUrl, wmsOptions, ellipsoid, rasterOverlayOptions));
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
    const CesiumRasterOverlays::TileMapServiceRasterOverlayOptions& tmsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_tileMapServiceRasterOverlays.emplace_back(std::make_unique<CesiumTileMapServiceRasterOverlay>(
        _pContext, path, name, url, tmsOptions, ellipsoid, rasterOverlayOptions));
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
    const CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions& wmtsOptions,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    return *_webMapTileServiceRasterOverlays.emplace_back(std::make_unique<CesiumWebMapTileServiceRasterOverlay>(
        _pContext, path, name, url, wmtsOptions, ellipsoid, rasterOverlayOptions));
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
    _tilesets.clear();
    _ionRasterOverlays.clear();
    _polygonRasterOverlays.clear();
    _webMapServiceRasterOverlays.clear();
    _tileMapServiceRasterOverlays.clear();
    _webMapTileServiceRasterOverlays.clear();
}

} // namespace cesium::omniverse
