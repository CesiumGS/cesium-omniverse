#pragma once

#include "cesium/omniverse/TilesetSourceType.h"

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/usd/common.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <vector>

namespace Cesium3DTilesSelection {
struct TilesetOptions;
}

namespace CesiumGeospatial {
class CartographicPolygon;
class Ellipsoid;
} // namespace CesiumGeospatial

namespace CesiumIonClient {
struct Token;
} // namespace CesiumIonClient

namespace CesiumRasterOverlays {
class RasterOverlay;
struct RasterOverlayOptions;
struct WebMapServiceRasterOverlayOptions;
struct TileMapServiceRasterOverlayOptions;
struct WebMapTileServiceRasterOverlayOptions;
} // namespace CesiumRasterOverlays

namespace cesium::omniverse {

class CesiumIonRasterOverlay;
class CesiumPolygonRasterOverlay;
class CesiumRasterOverlay;
class CesiumTileset;
class CesiumTileMapServiceRasterOverlay;
class CesiumWebMapServiceRasterOverlay;
class CesiumWebMapTileServiceRasterOverlay;
class Context;
struct Viewport;

class CesiumAssetRegistry {
  public:
    CesiumAssetRegistry(Context* pContext);
    ~CesiumAssetRegistry();
    CesiumAssetRegistry(const CesiumAssetRegistry&) = delete;
    CesiumAssetRegistry& operator=(const CesiumAssetRegistry&) = delete;
    CesiumAssetRegistry(CesiumAssetRegistry&&) noexcept = delete;
    CesiumAssetRegistry& operator=(CesiumAssetRegistry&&) noexcept = delete;

    CesiumTileset& addTileset(
        const pxr::SdfPath& path,
        const std::string& name,
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<pxr::SdfPath>& rasterOverlayPaths,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);

    void removeTileset(const pxr::SdfPath& path);

    [[nodiscard]] CesiumTileset* getTileset(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<CesiumTileset>>& getTilesets() const;

    [[nodiscard]] CesiumRasterOverlay* getRasterOverlay(const pxr::SdfPath& path) const;

    CesiumIonRasterOverlay& addIonRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeIonRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumIonRasterOverlay* getIonRasterOverlay(const pxr::SdfPath& path) const;

    CesiumPolygonRasterOverlay& addPolygonRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
        bool invertSelection,
        bool excludeSelectedTiles,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removePolygonRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumPolygonRasterOverlay* getPolygonRasterOverlay(const pxr::SdfPath& path) const;

    CesiumWebMapServiceRasterOverlay& addWebMapServiceRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& baseUrl,
        const CesiumRasterOverlays::WebMapServiceRasterOverlayOptions& wmsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeWebMapServiceRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumWebMapServiceRasterOverlay* getWebMapServiceRasterOverlay(const pxr::SdfPath& path) const;

    CesiumTileMapServiceRasterOverlay& addTileMapServiceRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& url,
        const CesiumRasterOverlays::TileMapServiceRasterOverlayOptions& tmsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeTileMapServiceRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumTileMapServiceRasterOverlay* getTileMapServiceRasterOverlay(const pxr::SdfPath& path) const;

    CesiumWebMapTileServiceRasterOverlay& addWebMapTileServiceRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& url,
        const CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions& wmtsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeWebMapTileServiceRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumWebMapTileServiceRasterOverlay*
    getWebMapTileServiceRasterOverlay(const pxr::SdfPath& path) const;

    void clear();

  private:
    Context* _pContext;

    std::vector<std::unique_ptr<CesiumTileset>> _tilesets;
    std::vector<std::unique_ptr<CesiumIonRasterOverlay>> _ionRasterOverlays;
    std::vector<std::unique_ptr<CesiumPolygonRasterOverlay>> _polygonRasterOverlays;
    std::vector<std::unique_ptr<CesiumWebMapServiceRasterOverlay>> _webMapServiceRasterOverlays;
    std::vector<std::unique_ptr<CesiumTileMapServiceRasterOverlay>> _tileMapServiceRasterOverlays;
    std::vector<std::unique_ptr<CesiumWebMapTileServiceRasterOverlay>> _webMapTileServiceRasterOverlays;

    int64_t _tilesetId{0};
};

} // namespace cesium::omniverse
