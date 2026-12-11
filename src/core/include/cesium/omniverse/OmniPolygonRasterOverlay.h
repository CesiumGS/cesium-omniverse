#pragma once

#include "cesium/omniverse/OmniRasterOverlay.h"

#include <CesiumGeospatial/CartographicPolygon.h>

namespace cesium::omniverse {

class OmniPolygonRasterOverlay final : public OmniRasterOverlay {
  public:
    OmniPolygonRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~OmniPolygonRasterOverlay() override = default;
    OmniPolygonRasterOverlay(const OmniPolygonRasterOverlay&) = delete;
    OmniPolygonRasterOverlay& operator=(const OmniPolygonRasterOverlay&) = delete;
    OmniPolygonRasterOverlay(OmniPolygonRasterOverlay&&) noexcept = default;
    OmniPolygonRasterOverlay& operator=(OmniPolygonRasterOverlay&&) noexcept = default;

    [[nodiscard]] std::vector<pxr::SdfPath> getCartographicPolygonPaths() const;
    [[nodiscard]] std::pair<std::vector<CesiumGeospatial::CartographicPolygon>, CesiumGeospatial::Ellipsoid>
    getCartographicPolygons() const;
    [[nodiscard]] bool getInvertSelection() const;
    [[nodiscard]] bool getExcludeSelectedTiles() const;
};
} // namespace cesium::omniverse
