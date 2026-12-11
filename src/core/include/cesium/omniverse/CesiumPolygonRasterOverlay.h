#pragma once

#include "cesium/omniverse/CesiumRasterOverlay.h"

#include <Cesium3DTilesSelection/RasterizedPolygonsTileExcluder.h>
#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumRasterOverlays/RasterizedPolygonsOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

namespace cesium::omniverse {

class CesiumPolygonRasterOverlay final : public CesiumRasterOverlay {
  public:
    CesiumPolygonRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        bool invertSelection,
        bool excludeSelectedTiles,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);
    ~CesiumPolygonRasterOverlay() override = default;
    CesiumPolygonRasterOverlay(const CesiumPolygonRasterOverlay&) = delete;
    CesiumPolygonRasterOverlay& operator=(const CesiumPolygonRasterOverlay&) = delete;
    CesiumPolygonRasterOverlay(CesiumPolygonRasterOverlay&&) noexcept = default;
    CesiumPolygonRasterOverlay& operator=(CesiumPolygonRasterOverlay&&) noexcept = default;

    [[nodiscard]] const CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() const override;
    [[nodiscard]] CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() override;
    [[nodiscard]] std::shared_ptr<Cesium3DTilesSelection::RasterizedPolygonsTileExcluder> getExcluder();

    void reset(
        const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        bool invertSelection,
        bool excludeSelectedTiles,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void reload() override;

  private:
    std::vector<CesiumGeospatial::CartographicPolygon> _polygons;
    CesiumGeospatial::Ellipsoid _ellipsoid = CesiumGeospatial::Ellipsoid::WGS84;
    bool _invertSelection;
    bool _excludeSelectedTiles;

    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::RasterizedPolygonsOverlay> _pPolygonRasterOverlay;
    std::shared_ptr<Cesium3DTilesSelection::RasterizedPolygonsTileExcluder> _pExcluder;
};
} // namespace cesium::omniverse
