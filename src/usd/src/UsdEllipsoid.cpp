#include "cesium/omniverse/UsdEllipsoid.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumGeospatial/Ellipsoid.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/ellipsoid.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

UsdEllipsoid::UsdEllipsoid(UsdManager* pUsdManager, const pxr::SdfPath& path)
    : _pUsdManager(pUsdManager)
    , _path(path) {}

const pxr::SdfPath& UsdEllipsoid::getPath() const {
    return _path;
}

CesiumGeospatial::Ellipsoid UsdEllipsoid::getEllipsoid() const {
    const auto cesiumEllipsoid = UsdUtil::getCesiumEllipsoid(_pUsdManager->getUsdStage(), _path);

    glm::dvec3 radii(0.0);

    if (UsdUtil::isSchemaValid(cesiumEllipsoid)) {
        pxr::GfVec3d radiiUsd;
        cesiumEllipsoid.GetRadiiAttr().Get(&radiiUsd);
        radii = UsdUtil::usdToGlmVector(radiiUsd);
    }

    return {radii};
}

} // namespace cesium::omniverse
