#include "cesium/omniverse/OmniPolygonRasterOverlay.h"

#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/OmniCartographicPolygon.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumGeospatial/CartographicPolygon.h>
#include <CesiumGeospatial/Ellipsoid.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/polygonRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

OmniPolygonRasterOverlay::OmniPolygonRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path)
    : OmniRasterOverlay(pContext, pUsdManager, path) {}

std::vector<pxr::SdfPath> OmniPolygonRasterOverlay::getCartographicPolygonPaths() const {
    const auto cesiumPolygonRasterOverlay = UsdUtil::getCesiumPolygonRasterOverlay(_pContext->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumPolygonRasterOverlay)) {
        return {};
    }

    pxr::SdfPathVector targets;
    cesiumPolygonRasterOverlay.GetCartographicPolygonBindingRel().GetForwardedTargets(&targets);

    return targets;
}

std::pair<std::vector<CesiumGeospatial::CartographicPolygon>, CesiumGeospatial::Ellipsoid>
OmniPolygonRasterOverlay::getCartographicPolygons() const {
    const auto cesiumPolygonRasterOverlay = UsdUtil::getCesiumPolygonRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumPolygonRasterOverlay)) {
        return {{}, CesiumGeospatial::Ellipsoid::WGS84};
    }

    pxr::SdfPathVector cartographicPolygonPaths = getCartographicPolygonPaths();

    std::vector<CesiumGeospatial::CartographicPolygon> cartographicPolygons;

    const CesiumGeospatial::Ellipsoid* pEllipsoid = nullptr;

    for (const auto& cartographicPolygonPath : cartographicPolygonPaths) {
        auto pCartographicPolygon = _pUsdManager->getAssetRegistry().getCartographicPolygon(cartographicPolygonPath);
        if (!pCartographicPolygon) {
            continue;
        }

        const auto& ellipsoid = pCartographicPolygon->getEllipsoid();

        if (!pEllipsoid) {
            pEllipsoid = &ellipsoid;
        } else if (*pEllipsoid != ellipsoid) {
            // All cartographic polygons must use the same ellipsoid
            // If they don't, return an empty vector
            return {{}, CesiumGeospatial::Ellipsoid::WGS84};
        }

        cartographicPolygons.push_back(pCartographicPolygon->getCartographicPolygon());
    }

    return std::make_pair(std::move(cartographicPolygons), *pEllipsoid);
}

bool OmniPolygonRasterOverlay::getInvertSelection() const {
    const auto cesiumPolygonRasterOverlay = UsdUtil::getCesiumPolygonRasterOverlay(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumPolygonRasterOverlay)) {
        return false;
    }

    bool invertSelection;
    cesiumPolygonRasterOverlay.GetInvertSelectionAttr().Get(&invertSelection);

    return invertSelection;
}

bool OmniPolygonRasterOverlay::getExcludeSelectedTiles() const {
    auto cesiumPolygonRasterOverlay = UsdUtil::getCesiumPolygonRasterOverlay(_pUsdManager->getUsdStage(), _path);
    bool excludeSelectedTiles;
    cesiumPolygonRasterOverlay.GetExcludeSelectedTilesAttr().Get(&excludeSelectedTiles);

    return excludeSelectedTiles;
}

} // namespace cesium::omniverse
