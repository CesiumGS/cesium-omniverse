#include "cesium/omniverse/UsdGeoreference.h"

#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdEllipsoid.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumGeospatial/LocalHorizontalCoordinateSystem.h>
#include <glm/glm.hpp>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/georeference.h>
#include <pxr/usd/usdGeom/tokens.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

UsdGeoreference::UsdGeoreference(UsdManager* pUsdManager, const pxr::SdfPath& path)
    : _pUsdManager(pUsdManager)
    , _path(path)
    , _ellipsoid(CesiumGeospatial::Ellipsoid::WGS84) {
    update();
}

const pxr::SdfPath& UsdGeoreference::getPath() const {
    return _path;
}

CesiumGeospatial::Cartographic UsdGeoreference::getOrigin() const {
    const auto cesiumGeoreference = UsdUtil::getCesiumGeoreference(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumGeoreference)) {
        return {0.0, 0.0, 0.0};
    }

    double longitude;
    double latitude;
    double height;

    cesiumGeoreference.GetGeoreferenceOriginLongitudeAttr().Get(&longitude);
    cesiumGeoreference.GetGeoreferenceOriginLatitudeAttr().Get(&latitude);
    cesiumGeoreference.GetGeoreferenceOriginHeightAttr().Get(&height);

    return {glm::radians(longitude), glm::radians(latitude), height};
}

pxr::SdfPath UsdGeoreference::getEllipsoidPath() const {
    const auto cesiumGeoreference = UsdUtil::getCesiumGeoreference(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumGeoreference)) {
        return {};
    }

    pxr::SdfPathVector targets;
    cesiumGeoreference.GetEllipsoidBindingRel().GetForwardedTargets(&targets);

    if (!targets.empty()) {
        return targets.front();
    }

    return {};
}

const CesiumGeospatial::Ellipsoid& UsdGeoreference::getEllipsoid() const {
    return _ellipsoid;
}

CesiumGeospatial::LocalHorizontalCoordinateSystem UsdGeoreference::getLocalCoordinateSystem() const {
    const auto origin = getOrigin();

    const auto upAxis = UsdUtil::getUsdUpAxis(_pUsdManager->getUsdStage());
    const auto scaleInMeters = UsdUtil::getUsdMetersPerUnit(_pUsdManager->getUsdStage());

    if (upAxis == pxr::UsdGeomTokens->z) {
        return {
            origin,
            CesiumGeospatial::LocalDirection::East,
            CesiumGeospatial::LocalDirection::North,
            CesiumGeospatial::LocalDirection::Up,
            scaleInMeters,
            _ellipsoid,
        };
    }

    return {
        origin,
        CesiumGeospatial::LocalDirection::East,
        CesiumGeospatial::LocalDirection::Up,
        CesiumGeospatial::LocalDirection::South,
        scaleInMeters,
        _ellipsoid,
    };
}

void UsdGeoreference::update() {
    const auto cesiumGeoreference = UsdUtil::getCesiumGeoreference(_pUsdManager->getUsdStage(), _path);
    if (!UsdUtil::isSchemaValid(cesiumGeoreference)) {
        return;
    }

    const auto pEllipsoid = _pUsdManager->getAssetRegistry().getEllipsoid(getEllipsoidPath());
    _ellipsoid = pEllipsoid ? pEllipsoid->getEllipsoid() : CesiumGeospatial::Ellipsoid::WGS84;

    const auto ecefToUsdTransform = getLocalCoordinateSystem().getEcefToLocalTransformation();

    cesiumGeoreference.GetEcefToUsdTransformAttr().Set(UsdUtil::glmToUsdMatrix(ecefToUsdTransform));
}

} // namespace cesium::omniverse
