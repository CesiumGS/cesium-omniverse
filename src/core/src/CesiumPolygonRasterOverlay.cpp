#include "cesium/omniverse/CesiumPolygonRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/UsdCartographicPolygon.h"
#include "cesium/omniverse/UsdGeoreference.h"
#include "cesium/omniverse/UsdGlobeAnchor.h"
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
    const std::string& name,
    const std::vector<CesiumGeospatial::CartographicPolygon>& polygons,
    bool invertSelection,
    bool excludeSelectedTiles,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name)
    , _polygons(polygons)
    , _invertSelection(invertSelection)
    , _excludeSelectedTiles(excludeSelectedTiles)
    , _ellipsoid(ellipsoid) {
    reset(polygons, invertSelection, excludeSelectedTiles, ellipsoid, rasterOverlayOptions);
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
    bool invertSelection,
    bool excludeSelectedTiles,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    _polygons = polygons;
    _invertSelection = invertSelection;
    _excludeSelectedTiles = excludeSelectedTiles;
    _ellipsoid = ellipsoid;

    std::vector<CesiumGeospatial::CartographicPolygon> validPolygons;
    validPolygons.reserve(polygons.size());

    for (const auto& polygon : polygons) {
        if (polygon.getBoundingRectangle().has_value()) {
            validPolygons.push_back(polygon);
        }
    }

    const auto projection = CesiumGeospatial::GeographicProjection(ellipsoid);

    auto options = rasterOverlayOptions;
    options.ktx2TranscodeTargets = GltfUtil::getKtx2TranscodeTargets();
    options.ellipsoid = ellipsoid;
    options.loadErrorCallback = [pContext =
                                     _pContext](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        pContext->getLogger()->error(error.message);
    };

    _pPolygonRasterOverlay = new CesiumRasterOverlays::RasterizedPolygonsOverlay(
        _name, validPolygons, invertSelection, ellipsoid, projection, options);

    if (excludeSelectedTiles && !validPolygons.empty()) {
        auto pPolygons = _pPolygonRasterOverlay.get();
        _pExcluder = std::make_shared<Cesium3DTilesSelection::RasterizedPolygonsTileExcluder>(pPolygons);
    } else {
        _pExcluder.reset();
    }
}

void CesiumPolygonRasterOverlay::reload() {
    reset(_polygons, _invertSelection, _excludeSelectedTiles, _ellipsoid, _pPolygonRasterOverlay->getOptions());
}

} // namespace cesium::omniverse
