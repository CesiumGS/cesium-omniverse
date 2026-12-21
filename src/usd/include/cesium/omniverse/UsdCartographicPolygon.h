#pragma once

#include <CesiumGeospatial/CartographicPolygon.h>
#include <glm/fwd.hpp>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace CesiumGeospatial {
class Cartographic;
class Ellipsoid;
} // namespace CesiumGeospatial

namespace cesium::omniverse {

class UsdManager;

class UsdCartographicPolygon {
  public:
    UsdCartographicPolygon(UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdCartographicPolygon() = default;
    UsdCartographicPolygon(const UsdCartographicPolygon&) = delete;
    UsdCartographicPolygon& operator=(const UsdCartographicPolygon&) = delete;
    UsdCartographicPolygon(UsdCartographicPolygon&&) noexcept = default;
    UsdCartographicPolygon& operator=(UsdCartographicPolygon&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] CesiumGeospatial::CartographicPolygon getCartographicPolygon() const;
    [[nodiscard]] const CesiumGeospatial::Ellipsoid& getEllipsoid() const;

  private:
    UsdManager* _pUsdManager;
    pxr::SdfPath _path;
};
} // namespace cesium::omniverse
