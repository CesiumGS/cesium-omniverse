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
    const pxr::SdfPath& path,
    const std::string& name,
    const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    bool invertSelection,
    bool excludeSelectedTiles,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name) {
    reset(polygons, ellipsoid, invertSelection, excludeSelectedTiles, rasterOverlayOptions);
}

const CesiumRasterOverlays::RasterOverlay& CesiumPolygonRasterOverlay::getNativeRasterOverlay() const {
    return *_pPolygonRasterOverlay;
}

CesiumRasterOverlays::RasterOverlay& CesiumPolygonRasterOverlay::getNativeRasterOverlay() {
    return *_pPolygonRasterOverlay;
}

std::shared_ptr<Cesium3DTilesSelection::RasterizedPolygonsTileExcluder> CesiumPolygonRasterOverlay::getExcluder() {
    return _pExcluder;
}

void CesiumPolygonRasterOverlay::reset(
    const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    bool invertSelection,
    bool excludeSelectedTiles,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    _polygons = polygons;
    _ellipsoid = ellipsoid;
    _invertSelection = invertSelection;
    _excludeSelectedTiles = excludeSelectedTiles;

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

void CesiumPolygonRasterOverlay::reload() {
    reset(_polygons, _ellipsoid, _invertSelection, _excludeSelectedTiles);
}

} // namespace cesium::omniverse
