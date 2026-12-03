#include "cesium/omniverse/OmniCartographicPolygon.h"

#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/OmniGeoreference.h"
#include "cesium/omniverse/OmniGlobeAnchor.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumGeospatial/Cartographic.h>
#include <CesiumGeospatial/Ellipsoid.h>
#include <glm/glm.hpp>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/globeAnchorAPI.h>
#include <pxr/usd/usdGeom/basisCurves.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

OmniCartographicPolygon::OmniCartographicPolygon(Context* pContext, const pxr::SdfPath& path)
    : _pContext(pContext)
    , _path(path) {}

const pxr::SdfPath& OmniCartographicPolygon::getPath() const {
    return _path;
}

CesiumGeospatial::CartographicPolygon OmniCartographicPolygon::getCartographicPolygon() const {
    const auto pGlobeAnchor = _pUsdManager->getAssetRegistry().getGlobeAnchor(_path);
    if (!pGlobeAnchor) {
        return {{}};
    }

    const auto georeferencePath = pGlobeAnchor->getResolvedGeoreferencePath();
    if (georeferencePath.IsEmpty()) {
        return {{}};
    }

    const auto pGeoreference = _pUsdManager->getAssetRegistry().getGeoreference(georeferencePath);
    if (!pGeoreference) {
        return {{}};
    }

    const auto cesiumCartographicPolygon = UsdUtil::getCesiumCartographicPolygon(_pContext->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumCartographicPolygon)) {
        return {{}};
    }

    pxr::VtArray<pxr::GfVec3f> points;
    cesiumCartographicPolygon.GetPointsAttr().Get(&points);

    std::vector<glm::dvec3> positionsLocal;
    positionsLocal.reserve(points.size());
    for (const auto& point : points) {
        positionsLocal.push_back(glm::dvec3(UsdUtil::usdToGlmVector(point)));
    }

    const auto primLocalToEcefTransform = UsdUtil::computePrimLocalToEcefTransform(*_pContext, georeferencePath, _path);

    std::vector<glm::dvec2> polygon;
    polygon.reserve(positionsLocal.size());

    for (const auto& positionLocal : positionsLocal) {
        const auto positionEcef = glm::dvec3(primLocalToEcefTransform * glm::dvec4(positionLocal, 1.0));
        const auto positionCartographic = pGeoreference->getEllipsoid().cartesianToCartographic(positionEcef);

        if (!positionCartographic.has_value()) {
            return {{}};
        }

        polygon.push_back(positionCartographic.value().longitude, positionCartographic.value().latitude);
    }

    return polygon;
}

const CesiumGeospatial::Ellipsoid& OmniCartographicPolygon::getEllipsoid() const {
    const auto pGlobeAnchor = _pUsdManager->getAssetRegistry().getGlobeAnchor(_path);
    if (!pGlobeAnchor) {
        return CesiumGeospatial::Ellipsoid::WGS84;
    }

    const auto georeferencePath = pGlobeAnchor->getResolvedGeoreferencePath();
    if (georeferencePath.IsEmpty()) {
        return CesiumGeospatial::Ellipsoid::WGS84;
    }

    const auto pGeoreference = _pUsdManager->getAssetRegistry().getGeoreference(georeferencePath);
    if (!pGeoreference) {
        return CesiumGeospatial::Ellipsoid::WGS84;
    }

    return pGeoreference->getEllipsoid();
}

} // namespace cesium::omniverse
