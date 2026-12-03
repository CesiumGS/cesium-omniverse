#include "cesium/omniverse/CesiumPolygonRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/OmniCartographicPolygon.h"
#include "cesium/omniverse/OmniGeoreference.h"
#include "cesium/omniverse/OmniGlobeAnchor.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumGeospatial/CartographicPolygon.h>
#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumGeospatial/GlobeAnchor.h>
#include <CesiumRasterOverlays/RasterOverlay.h>
#include <CesiumRasterOverlays/RasterizedPolygonsOverlay.h>
#include <CesiumUsdSchemas/polygonRasterOverlay.h>

namespace cesium::omniverse {

CesiumPolygonRasterOverlay::CesiumPolygonRasterOverlay(
    Context* pContext,
    const pxr::SdfPath& path,
    const pxr::TfToken& name,
    const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    bool invertSelection,
    bool excludeSelectedTiles,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name) {
    reload(polygons, ellipsoid, invertSelection, excludeSelectedTiles, rasterOverlayOptions);
}

CesiumRasterOverlays::RasterOverlay* CesiumPolygonRasterOverlay::getRasterOverlay() const {
    return _pPolygonRasterOverlay.get();
}

std::shared_ptr<Cesium3DTilesSelection::RasterizedPolygonsTileExcluder> CesiumPolygonRasterOverlay::getExcluder() {
    return _pExcluder;
}

void CesiumPolygonRasterOverlay::reload(
    const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    bool invertSelection,
    bool excludeSelectedTiles,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    std::vector<CesiumGeospatial::CartographicPolygon> validPolygons;
    validPolygons.reserve(polygons.size());

    for (const auto& polygon : polygons) {
        if (polygon.getBoundingRectangle().has_value()) {
            validPolygons.push_back(polygon);
        }
    }

    if (validPolygons.empty()) {
        return;
    }

    const auto projection = CesiumGeospatial::GeographicProjection(ellipsoid);

    auto options = rasterOverlayOptions;

    options.loadErrorCallback = [this](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        _pContext->getLogger()->error(error.message);
    };

    _pPolygonRasterOverlay = new CesiumRasterOverlays::RasterizedPolygonsOverlay(
        _name, validPolygons, invertSelection, ellipsoid, projection, options);

    if (excludeSelectedTiles) {
        auto pPolygons = _pPolygonRasterOverlay.get();
        _pExcluder = std::make_shared<Cesium3DTilesSelection::RasterizedPolygonsTileExcluder>(pPolygons);
    }
}

} // namespace cesium::omniverse
