#pragma once

#include "cesium/omniverse/CesiumRasterOverlay.h"

#include <Cesium3DTilesSelection/RasterizedPolygonsTileExcluder.h>
#include <CesiumRasterOverlays/RasterizedPolygonsOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

namespace cesium::omniverse {

class CesiumPolygonRasterOverlay final : public CesiumRasterOverlay {
  public:
    CesiumPolygonRasterOverlay(
        Context* pContext,
        const pxr::SdfPath& path,
        const pxr::TfToken& name,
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

    [[nodiscard]] CesiumRasterOverlays::RasterOverlay* getRasterOverlay() const override;
    [[nodiscard]] std::shared_ptr<Cesium3DTilesSelection::RasterizedPolygonsTileExcluder> getExcluder();
    void reload(
        const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
        const CesiumGeospatial::Ellipsoid& ellipsoid,
        bool invertSelection,
        bool excludeSelectedTiles,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

  private:
    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::RasterizedPolygonsOverlay> _pPolygonRasterOverlay;
    std::shared_ptr<Cesium3DTilesSelection::RasterizedPolygonsTileExcluder> _pExcluder;
};
} // namespace cesium::omniverse
