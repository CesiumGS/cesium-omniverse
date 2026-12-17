#pragma once

#include "cesium/omniverse/UsdRasterOverlay.h"

#include <CesiumGeospatial/CartographicPolygon.h>

namespace cesium::omniverse {

class UsdPolygonRasterOverlay final : public UsdRasterOverlay {
  public:
    UsdPolygonRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdPolygonRasterOverlay() override = default;
    UsdPolygonRasterOverlay(const UsdPolygonRasterOverlay&) = delete;
    UsdPolygonRasterOverlay& operator=(const UsdPolygonRasterOverlay&) = delete;
    UsdPolygonRasterOverlay(UsdPolygonRasterOverlay&&) noexcept = default;
    UsdPolygonRasterOverlay& operator=(UsdPolygonRasterOverlay&&) noexcept = default;

    [[nodiscard]] std::vector<pxr::SdfPath> getCartographicPolygonPaths() const;
    [[nodiscard]] std::pair<std::vector<CesiumGeospatial::CartographicPolygon>, CesiumGeospatial::Ellipsoid>
    getCartographicPolygons() const;
    [[nodiscard]] bool getInvertSelection() const;
    [[nodiscard]] bool getExcludeSelectedTiles() const;
};
} // namespace cesium::omniverse
