#include "cesium/omniverse/UsdAssetRegistry.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/CppUtil.h"
#include "cesium/omniverse/UsdCartographicPolygon.h"
#include "cesium/omniverse/UsdData.h"
#include "cesium/omniverse/UsdEllipsoid.h"
#include "cesium/omniverse/UsdGeoreference.h"
#include "cesium/omniverse/UsdGlobeAnchor.h"
#include "cesium/omniverse/UsdIonRasterOverlay.h"
#include "cesium/omniverse/UsdIonServer.h"
#include "cesium/omniverse/UsdPolygonRasterOverlay.h"
#include "cesium/omniverse/UsdTileMapServiceRasterOverlay.h"
#include "cesium/omniverse/UsdTileset.h"
#include "cesium/omniverse/UsdUtil.h"
#include "cesium/omniverse/UsdWebMapServiceRasterOverlay.h"
#include "cesium/omniverse/UsdWebMapTileServiceRasterOverlay.h"
#include "cesium/omniverse/Viewport.h"

namespace cesium::omniverse {

UsdAssetRegistry::UsdAssetRegistry(Context* pContext, UsdManager* pUsdManager)
    : _pContext(pContext)
    , _pUsdManager(pUsdManager) {}

UsdAssetRegistry::~UsdAssetRegistry() = default;

UsdData& UsdAssetRegistry::addData(const pxr::SdfPath& path) {
    return *_datas.insert(_datas.end(), std::make_unique<UsdData>(_pUsdManager, path))->get();
}

void UsdAssetRegistry::removeData(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_datas, [&path](const auto& pData) { return pData->getPath() == path; });
}

UsdData* UsdAssetRegistry::getData(const pxr::SdfPath& path) const {
    for (const auto& pData : _datas) {
        if (pData->getPath() == path) {
            return pData.get();
        }
    }

    return nullptr;
}

UsdData* UsdAssetRegistry::getFirstData() const {
    if (_datas.empty()) {
        return nullptr;
    }

    return _datas.front().get();
}

UsdEllipsoid& UsdAssetRegistry::addEllipsoid(const pxr::SdfPath& path) {
    return *_ellipsoids.insert(_ellipsoids.end(), std::make_unique<UsdEllipsoid>(_pUsdManager, path))->get();
}

void UsdAssetRegistry::removeEllipsoid(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_ellipsoids, [&path](const auto& pEllipsoid) { return pEllipsoid->getPath() == path; });
}

UsdEllipsoid* UsdAssetRegistry::getEllipsoid(const pxr::SdfPath& path) const {
    for (const auto& pEllipsoid : _ellipsoids) {
        if (pEllipsoid->getPath() == path) {
            return pEllipsoid.get();
        }
    }

    return nullptr;
}

const std::vector<std::unique_ptr<UsdEllipsoid>>& UsdAssetRegistry::getEllipsoids() const {
    return _ellipsoids;
}

UsdTileset& UsdAssetRegistry::addTileset(const pxr::SdfPath& path) {
    return *_tilesets.insert(_tilesets.end(), std::make_unique<UsdTileset>(_pUsdManager, path))->get();
}

void UsdAssetRegistry::removeTileset(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_tilesets, [&path](const auto& pTileset) { return pTileset->getPath() == path; });
}

UsdTileset* UsdAssetRegistry::getTileset(const pxr::SdfPath& path) const {
    for (const auto& pTileset : _tilesets) {
        if (pTileset->getPath() == path) {
            return pTileset.get();
        }
    }

    return nullptr;
}

const std::vector<std::unique_ptr<UsdTileset>>& UsdAssetRegistry::getTilesets() const {
    return _tilesets;
}

UsdIonRasterOverlay& UsdAssetRegistry::addIonRasterOverlay(const pxr::SdfPath& path) {
    return *_ionRasterOverlays
                .insert(_ionRasterOverlays.end(), std::make_unique<UsdIonRasterOverlay>(_pContext, _pUsdManager, path))
                ->get();
}

void UsdAssetRegistry::removeIonRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(
        _ionRasterOverlays, [&path](const auto& pIonRasterOverlay) { return pIonRasterOverlay->getPath() == path; });
}

UsdIonRasterOverlay* UsdAssetRegistry::getIonRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pIonRasterOverlay : _ionRasterOverlays) {
        if (pIonRasterOverlay->getPath() == path) {
            return pIonRasterOverlay.get();
        }
    }

    return nullptr;
}

UsdIonRasterOverlay* UsdAssetRegistry::getIonRasterOverlayByIonAssetId(int64_t ionAssetId) const {
    for (const auto& pIonRasterOverlay : _ionRasterOverlays) {
        if (pIonRasterOverlay->getIonAssetId() == ionAssetId) {
            return pIonRasterOverlay.get();
        }
    }

    return nullptr;
}

const std::vector<std::unique_ptr<UsdIonRasterOverlay>>& UsdAssetRegistry::getIonRasterOverlays() const {
    return _ionRasterOverlays;
}

UsdPolygonRasterOverlay& UsdAssetRegistry::addPolygonRasterOverlay(const pxr::SdfPath& path) {
    return *_polygonRasterOverlays
                .insert(
                    _polygonRasterOverlays.end(),
                    std::make_unique<UsdPolygonRasterOverlay>(_pContext, _pUsdManager, path))
                ->get();
}

void UsdAssetRegistry::removePolygonRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_polygonRasterOverlays, [&path](const auto& pPolygonRasterOverlay) {
        return pPolygonRasterOverlay->getPath() == path;
    });
}

UsdPolygonRasterOverlay* UsdAssetRegistry::getPolygonRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pPolygonRasterOverlay : _polygonRasterOverlays) {
        if (pPolygonRasterOverlay->getPath() == path) {
            return pPolygonRasterOverlay.get();
        }
    }

    return nullptr;
}

UsdWebMapServiceRasterOverlay& UsdAssetRegistry::addWebMapServiceRasterOverlay(const pxr::SdfPath& path) {
    return *_webMapServiceRasterOverlays
                .insert(
                    _webMapServiceRasterOverlays.end(),
                    std::make_unique<UsdWebMapServiceRasterOverlay>(_pContext, _pUsdManager, path))
                ->get();
}

void UsdAssetRegistry::removeWebMapServiceRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_webMapServiceRasterOverlays, [&path](const auto& pWebMapServiceRasterOverlay) {
        return pWebMapServiceRasterOverlay->getPath() == path;
    });
}

UsdWebMapServiceRasterOverlay* UsdAssetRegistry::getWebMapServiceRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pWebMapServiceRasterOverlay : _webMapServiceRasterOverlays) {
        if (pWebMapServiceRasterOverlay->getPath() == path) {
            return pWebMapServiceRasterOverlay.get();
        }
    }

    return nullptr;
}

UsdTileMapServiceRasterOverlay& UsdAssetRegistry::addTileMapServiceRasterOverlay(const pxr::SdfPath& path) {
    return *_tileMapServiceRasterOverlays
                .insert(
                    _tileMapServiceRasterOverlays.end(),
                    std::make_unique<UsdTileMapServiceRasterOverlay>(_pContext, _pUsdManager, path))
                ->get();
}

void UsdAssetRegistry::removeTileMapServiceRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_tileMapServiceRasterOverlays, [&path](const auto& pTileMapServiceRasterOverlay) {
        return pTileMapServiceRasterOverlay->getPath() == path;
    });
}

UsdTileMapServiceRasterOverlay* UsdAssetRegistry::getTileMapServiceRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pTileMapServiceRasterOverlay : _tileMapServiceRasterOverlays) {
        if (pTileMapServiceRasterOverlay->getPath() == path) {
            return pTileMapServiceRasterOverlay.get();
        }
    }

    return nullptr;
}

UsdWebMapTileServiceRasterOverlay& UsdAssetRegistry::addWebMapTileServiceRasterOverlay(const pxr::SdfPath& path) {
    return *_webMapTileServiceRasterOverlays
                .insert(
                    _webMapTileServiceRasterOverlays.end(),
                    std::make_unique<UsdWebMapTileServiceRasterOverlay>(_pContext, _pUsdManager, path))
                ->get();
}

void UsdAssetRegistry::removeWebMapTileServiceRasterOverlay(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_webMapTileServiceRasterOverlays, [&path](const auto& pWebMapTileServiceRasterOverlay) {
        return pWebMapTileServiceRasterOverlay->getPath() == path;
    });
}

UsdWebMapTileServiceRasterOverlay* UsdAssetRegistry::getWebMapTileServiceRasterOverlay(const pxr::SdfPath& path) const {
    for (const auto& pWebMapTileServiceRasterOverlay : _webMapTileServiceRasterOverlays) {
        if (pWebMapTileServiceRasterOverlay->getPath() == path) {
            return pWebMapTileServiceRasterOverlay.get();
        }
    }

    return nullptr;
}

const std::vector<std::unique_ptr<UsdPolygonRasterOverlay>>& UsdAssetRegistry::getPolygonRasterOverlays() const {
    return _polygonRasterOverlays;
}

UsdRasterOverlay* UsdAssetRegistry::getRasterOverlay(const pxr::SdfPath& path) const {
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

UsdGeoreference& UsdAssetRegistry::addGeoreference(const pxr::SdfPath& path) {
    return *_georeferences.insert(_georeferences.end(), std::make_unique<UsdGeoreference>(_pUsdManager, path))->get();
}

void UsdAssetRegistry::removeGeoreference(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_georeferences, [&path](const auto& pGeoreference) { return pGeoreference->getPath() == path; });
}

UsdGeoreference* UsdAssetRegistry::getGeoreference(const pxr::SdfPath& path) const {
    for (const auto& pGeoreference : _georeferences) {
        if (pGeoreference->getPath() == path) {
            return pGeoreference.get();
        }
    }

    return nullptr;
}

const std::vector<std::unique_ptr<UsdGeoreference>>& UsdAssetRegistry::getGeoreferences() const {
    return _georeferences;
}

UsdGeoreference* UsdAssetRegistry::getFirstGeoreference() const {
    if (_georeferences.empty()) {
        return nullptr;
    }

    return _georeferences.front().get();
}

UsdGlobeAnchor& UsdAssetRegistry::addGlobeAnchor(const pxr::SdfPath& path) {
    return *_globeAnchors.insert(_globeAnchors.end(), std::make_unique<UsdGlobeAnchor>(_pContext, _pUsdManager, path))
                ->get();
}

void UsdAssetRegistry::removeGlobeAnchor(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_globeAnchors, [&path](const auto& pGlobeAnchor) { return pGlobeAnchor->getPath() == path; });
}

UsdGlobeAnchor* UsdAssetRegistry::getGlobeAnchor(const pxr::SdfPath& path) const {
    for (const auto& pGlobeAnchor : _globeAnchors) {
        if (pGlobeAnchor->getPath() == path) {
            return pGlobeAnchor.get();
        }
    }

    return nullptr;
}
const std::vector<std::unique_ptr<UsdGlobeAnchor>>& UsdAssetRegistry::getGlobeAnchors() const {
    return _globeAnchors;
}

UsdIonServer& UsdAssetRegistry::addIonServer(const pxr::SdfPath& path) {
    return *_ionServers.insert(_ionServers.end(), std::make_unique<UsdIonServer>(_pUsdManager, path))->get();
}

void UsdAssetRegistry::removeIonServer(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_ionServers, [&path](const auto& pIonServer) { return pIonServer->getPath() == path; });
}

UsdIonServer* UsdAssetRegistry::getIonServer(const pxr::SdfPath& path) const {
    for (const auto& pIonServer : _ionServers) {
        if (pIonServer->getPath() == path) {
            return pIonServer.get();
        }
    }

    return nullptr;
}

const std::vector<std::unique_ptr<UsdIonServer>>& UsdAssetRegistry::getIonServers() const {
    return _ionServers;
}

UsdIonServer* UsdAssetRegistry::getFirstIonServer() const {
    if (_ionServers.empty()) {
        return nullptr;
    }

    return _ionServers.front().get();
}

UsdCartographicPolygon& UsdAssetRegistry::addCartographicPolygon(const pxr::SdfPath& path) {
    return *_cartographicPolygons
                .insert(_cartographicPolygons.end(), std::make_unique<UsdCartographicPolygon>(_pUsdManager, path))
                ->get();
}

void UsdAssetRegistry::removeCartographicPolygon(const pxr::SdfPath& path) {
    CppUtil::eraseIf(_cartographicPolygons, [&path](const auto& pCartographicPolygon) {
        return pCartographicPolygon->getPath() == path;
    });
}

UsdCartographicPolygon* UsdAssetRegistry::getCartographicPolygon(const pxr::SdfPath& path) const {
    for (const auto& pCartographicPolygon : _cartographicPolygons) {
        if (pCartographicPolygon->getPath() == path) {
            return pCartographicPolygon.get();
        }
    }

    return nullptr;
}

const std::vector<std::unique_ptr<UsdCartographicPolygon>>& UsdAssetRegistry::getCartographicPolygons() const {
    return _cartographicPolygons;
}

UsdAssetType UsdAssetRegistry::getAssetType(const pxr::SdfPath& path) const {
    if (getData(path)) {
        return UsdAssetType::DATA;
    } else if (getEllipsoid(path)) {
        return UsdAssetType::ELLIPSOID;
    } else if (getTileset(path)) {
        return UsdAssetType::TILESET;
    } else if (getIonRasterOverlay(path)) {
        return UsdAssetType::ION_RASTER_OVERLAY;
    } else if (getPolygonRasterOverlay(path)) {
        return UsdAssetType::POLYGON_RASTER_OVERLAY;
    } else if (getGeoreference(path)) {
        return UsdAssetType::GEOREFERENCE;
    } else if (getIonServer(path)) {
        return UsdAssetType::ION_SERVER;
    } else if (getCartographicPolygon(path)) {
        return UsdAssetType::CARTOGRAPHIC_POLYGON;
    } else if (getGlobeAnchor(path)) {
        // Globe anchor needs to be checked last since prim types take precedence over API schemas
        return UsdAssetType::GLOBE_ANCHOR;
    } else {
        return UsdAssetType::OTHER;
    }
}

bool UsdAssetRegistry::hasAsset(const pxr::SdfPath& path) const {
    return getAssetType(path) != UsdAssetType::OTHER;
}

void UsdAssetRegistry::clear() {
    _datas.clear();
    _ellipsoids.clear();
    _tilesets.clear();
    _ionRasterOverlays.clear();
    _polygonRasterOverlays.clear();
    _georeferences.clear();
    _globeAnchors.clear();
    _ionServers.clear();
    _cartographicPolygons.clear();
}

} // namespace cesium::omniverse
