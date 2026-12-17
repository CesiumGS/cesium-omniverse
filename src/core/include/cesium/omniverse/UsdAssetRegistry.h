#pragma once

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/usd/common.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <optional>
#include <span>
#include <vector>

namespace CesiumIonClient {
struct Token;
}

namespace cesium::omniverse {

class Context;
class UsdCartographicPolygon;
class UsdData;
class UsdEllipsoid;
class UsdGeoreference;
class UsdGlobeAnchor;
class UsdRasterOverlay;
class UsdIonRasterOverlay;
class UsdIonServer;
class UsdPolygonRasterOverlay;
class UsdTileset;
class UsdWebMapServiceRasterOverlay;
class UsdTileMapServiceRasterOverlay;
class UsdWebMapTileServiceRasterOverlay;
class UsdManager;
struct Viewport;

enum AssetType {
    DATA,
    ELLIPSOID,
    TILESET,
    ION_RASTER_OVERLAY,
    POLYGON_RASTER_OVERLAY,
    WEB_MAP_SERVICE_RASTER_OVERLAY,
    TILE_MAP_SERVICE_RASTER_OVERLAY,
    WEB_MAP_TILE_SERVICE_RASTER_OVERLAY,
    GEOREFERENCE,
    GLOBE_ANCHOR,
    ION_SERVER,
    CARTOGRAPHIC_POLYGON,
    OTHER,
};

class UsdAssetRegistry {
  public:
    UsdAssetRegistry(Context* pContext, UsdManager* pUsdManager);
    ~UsdAssetRegistry();
    UsdAssetRegistry(const UsdAssetRegistry&) = delete;
    UsdAssetRegistry& operator=(const UsdAssetRegistry&) = delete;
    UsdAssetRegistry(UsdAssetRegistry&&) noexcept = delete;
    UsdAssetRegistry& operator=(UsdAssetRegistry&&) noexcept = delete;

    void onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles);

    UsdData& addData(const pxr::SdfPath& path);
    void removeData(const pxr::SdfPath& path);
    [[nodiscard]] UsdData* getData(const pxr::SdfPath& path) const;
    [[nodiscard]] UsdData* getFirstData() const;

    UsdEllipsoid& addEllipsoid(const pxr::SdfPath& path);
    void removeEllipsoid(const pxr::SdfPath& path);
    [[nodiscard]] UsdEllipsoid* getEllipsoid(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdEllipsoid>>& getEllipsoids() const;

    UsdTileset& addTileset(const pxr::SdfPath& path);
    void removeTileset(const pxr::SdfPath& path);
    [[nodiscard]] UsdTileset* getTileset(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdTileset>>& getTilesets() const;

    UsdIonRasterOverlay& addIonRasterOverlay(const pxr::SdfPath& path);
    void removeIonRasterOverlay(const pxr::SdfPath& path);
    [[nodiscard]] UsdIonRasterOverlay* getIonRasterOverlay(const pxr::SdfPath& path) const;
    [[nodiscard]] UsdIonRasterOverlay* getIonRasterOverlayByIonAssetId(int64_t ionAssetId) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdIonRasterOverlay>>& getIonRasterOverlays() const;

    UsdPolygonRasterOverlay& addPolygonRasterOverlay(const pxr::SdfPath& path);
    void removePolygonRasterOverlay(const pxr::SdfPath& path);
    [[nodiscard]] UsdPolygonRasterOverlay* getPolygonRasterOverlay(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdPolygonRasterOverlay>>& getPolygonRasterOverlays() const;

    UsdWebMapServiceRasterOverlay& addWebMapServiceRasterOverlay(const pxr::SdfPath& path);
    void removeWebMapServiceRasterOverlay(const pxr::SdfPath& path);
    [[nodiscard]] UsdWebMapServiceRasterOverlay* getWebMapServiceRasterOverlay(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdWebMapServiceRasterOverlay>>&
    getWebMapServiceRasterOverlays() const;

    UsdTileMapServiceRasterOverlay& addTileMapServiceRasterOverlay(const pxr::SdfPath& path);
    void removeTileMapServiceRasterOverlay(const pxr::SdfPath& path);
    [[nodiscard]] UsdTileMapServiceRasterOverlay* getTileMapServiceRasterOverlay(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdTileMapServiceRasterOverlay>>&
    getTileMapServiceRasterOverlays() const;

    UsdWebMapTileServiceRasterOverlay& addWebMapTileServiceRasterOverlay(const pxr::SdfPath& path);
    void removeWebMapTileServiceRasterOverlay(const pxr::SdfPath& path);
    [[nodiscard]] UsdWebMapTileServiceRasterOverlay* getWebMapTileServiceRasterOverlay(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdWebMapTileServiceRasterOverlay>>&
    getWebMapTileServiceRasterOverlays() const;

    [[nodiscard]] UsdRasterOverlay* getRasterOverlay(const pxr::SdfPath& path) const;

    UsdGeoreference& addGeoreference(const pxr::SdfPath& path);
    void removeGeoreference(const pxr::SdfPath& path);
    [[nodiscard]] UsdGeoreference* getGeoreference(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdGeoreference>>& getGeoreferences() const;
    [[nodiscard]] UsdGeoreference* getFirstGeoreference() const;

    UsdGlobeAnchor& addGlobeAnchor(const pxr::SdfPath& path);
    void removeGlobeAnchor(const pxr::SdfPath& path);
    [[nodiscard]] UsdGlobeAnchor* getGlobeAnchor(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdGlobeAnchor>>& getGlobeAnchors() const;

    UsdIonServer& addIonServer(const pxr::SdfPath& path);
    void removeIonServer(const pxr::SdfPath& path);
    [[nodiscard]] UsdIonServer* getIonServer(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdIonServer>>& getIonServers() const;
    [[nodiscard]] UsdIonServer* getFirstIonServer() const;
    [[nodiscard]] UsdIonServer* getCurrentIonServer() const;
    [[nodiscard]] std::optional<CesiumIonClient::Token> getDefaultToken() const;
    void setDefaultToken(const CesiumIonClient::Token& token);
    [[nodiscard]] bool isDefaultTokenSet() const;

    UsdCartographicPolygon& addCartographicPolygon(const pxr::SdfPath& path);
    void removeCartographicPolygon(const pxr::SdfPath& path);
    [[nodiscard]] UsdCartographicPolygon* getCartographicPolygon(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<UsdCartographicPolygon>>& getCartographicPolygons() const;

    [[nodiscard]] AssetType getAssetType(const pxr::SdfPath& path) const;
    [[nodiscard]] bool hasAsset(const pxr::SdfPath& path) const;

    void clear();

  private:
    Context* _pContext;
    UsdManager* _pUsdManager;

    std::vector<std::unique_ptr<UsdData>> _datas;
    std::vector<std::unique_ptr<UsdEllipsoid>> _ellipsoids;
    std::vector<std::unique_ptr<UsdTileset>> _tilesets;
    std::vector<std::unique_ptr<UsdIonRasterOverlay>> _ionRasterOverlays;
    std::vector<std::unique_ptr<UsdPolygonRasterOverlay>> _polygonRasterOverlays;
    std::vector<std::unique_ptr<UsdWebMapServiceRasterOverlay>> _webMapServiceRasterOverlays;
    std::vector<std::unique_ptr<UsdTileMapServiceRasterOverlay>> _tileMapServiceRasterOverlays;
    std::vector<std::unique_ptr<UsdWebMapTileServiceRasterOverlay>> _webMapTileServiceRasterOverlays;
    std::vector<std::unique_ptr<UsdGeoreference>> _georeferences;
    std::vector<std::unique_ptr<UsdGlobeAnchor>> _globeAnchors;
    std::vector<std::unique_ptr<UsdIonServer>> _ionServers;
    std::vector<std::unique_ptr<UsdCartographicPolygon>> _cartographicPolygons;
};

} // namespace cesium::omniverse
