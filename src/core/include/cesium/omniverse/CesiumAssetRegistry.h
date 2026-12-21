#pragma once

#include "cesium/omniverse/TilesetSourceType.h"

#include <memory>
#include <string>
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
        const std::string& path,
        const std::string& name,
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<std::string>& rasterOverlayPaths,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);

    void removeTileset(const std::string& path);

    [[nodiscard]] CesiumTileset* getTileset(const std::string& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<CesiumTileset>>& getTilesets() const;

    [[nodiscard]] CesiumRasterOverlay* getRasterOverlay(const std::string& path) const;

    CesiumIonRasterOverlay& addIonRasterOverlay(
        const std::string& path,
        const std::string& name,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeIonRasterOverlay(const std::string& path);

    [[nodiscard]] CesiumIonRasterOverlay* getIonRasterOverlay(const std::string& path) const;

    CesiumPolygonRasterOverlay& addPolygonRasterOverlay(
        const std::string& path,
        const std::string& name,
        const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
        bool invertSelection,
        bool excludeSelectedTiles,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removePolygonRasterOverlay(const std::string& path);

    [[nodiscard]] CesiumPolygonRasterOverlay* getPolygonRasterOverlay(const std::string& path) const;

    CesiumWebMapServiceRasterOverlay& addWebMapServiceRasterOverlay(
        const std::string& path,
        const std::string& name,
        const std::string& baseUrl,
        const CesiumRasterOverlays::WebMapServiceRasterOverlayOptions& wmsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeWebMapServiceRasterOverlay(const std::string& path);

    [[nodiscard]] CesiumWebMapServiceRasterOverlay* getWebMapServiceRasterOverlay(const std::string& path) const;

    CesiumTileMapServiceRasterOverlay& addTileMapServiceRasterOverlay(
        const std::string& path,
        const std::string& name,
        const std::string& url,
        const CesiumRasterOverlays::TileMapServiceRasterOverlayOptions& tmsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeTileMapServiceRasterOverlay(const std::string& path);

    [[nodiscard]] CesiumTileMapServiceRasterOverlay* getTileMapServiceRasterOverlay(const std::string& path) const;

    CesiumWebMapTileServiceRasterOverlay& addWebMapTileServiceRasterOverlay(
        const std::string& path,
        const std::string& name,
        const std::string& url,
        const CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions& wmtsOptions,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeWebMapTileServiceRasterOverlay(const std::string& path);

    [[nodiscard]] CesiumWebMapTileServiceRasterOverlay*
    getWebMapTileServiceRasterOverlay(const std::string& path) const;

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
