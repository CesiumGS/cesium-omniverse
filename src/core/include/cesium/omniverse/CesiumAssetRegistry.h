#pragma once

#include "cesium/omniverse/CesiumTileMapServiceRasterOverlay.h"
#include "cesium/omniverse/CesiumWebMapServiceRasterOverlay.h"
#include "cesium/omniverse/CesiumWebMapTileServiceRasterOverlay.h"

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/usd/common.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <span>
#include <vector>

namespace CesiumGeospatial {
class CartographicPolygon;
}

namespace cesium::omniverse {

class CesiumIonRasterOverlay;
class CesiumPolygonRasterOverlay;
class CesiumRasterOverlay;
class CesiumTileset;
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
        Context* pContext,
        const pxr::SdfPath& path,
        const std::string& name,
        TilesetSourceType sourceType,
        const std::string& url,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const std::vector<const CesiumRasterOverlays::RasterOverlay*>& rasterOverlays,
        const Cesium3DTilesSelection::TilesetOptions& tilesetOptions);

    void removeTileset(const pxr::SdfPath& path);

    [[nodiscard]] CesiumTileset* getTileset(const pxr::SdfPath& path) const;

    [[nodiscard]] CesiumRasterOverlay* getRasterOverlay(const pxr::SdfPath& path) const;

    CesiumIonRasterOverlay& addIonRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeIonRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumIonRasterOverlay* getIonRasterOverlay(const pxr::SdfPath& path) const;

    CesiumPolygonRasterOverlay& addPolygonRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        bool invertSelection,
        bool excludeSelectedTiles,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removePolygonRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumPolygonRasterOverlay* getPolygonRasterOverlay(const pxr::SdfPath& path) const;

    CesiumWebMapServiceRasterOverlay& addWebMapServiceRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& baseUrl,
        int minimumLevel,
        int maximumLevel,
        int tileWidth,
        int tileHeight,
        const std::string& layers,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeWebMapServiceRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumWebMapServiceRasterOverlay* getWebMapServiceRasterOverlay(const pxr::SdfPath& path) const;

    CesiumTileMapServiceRasterOverlay& addTileMapServiceRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const std::string& url,
        int minimumZoomLevel,
        int maximumZoomLevel,
        bool specifyZoomLevels,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeTileMapServiceRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumTileMapServiceRasterOverlay* getTileMapServiceRasterOverlay(const pxr::SdfPath& path) const;

    CesiumWebMapTileServiceRasterOverlay& addWebMapTileServiceRasterOverlay(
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
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void removeWebMapTileServiceRasterOverlay(const pxr::SdfPath& path);

    [[nodiscard]] CesiumWebMapTileServiceRasterOverlay*
    getWebMapTileServiceRasterOverlay(const pxr::SdfPath& path) const;

    // TODO: not sure if these are actually need
    void removeIonServer(const pxr::SdfPath& path) const;
    void addIonServer(const pxr::SdfPath& path) const;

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
