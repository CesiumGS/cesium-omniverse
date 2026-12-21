#pragma once

#include <glm/glm.hpp>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace CesiumGeospatial {
class Ellipsoid;
}

namespace cesium::omniverse {

class UsdManager;

class UsdEllipsoid {
  public:
    UsdEllipsoid(UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdEllipsoid() = default;
    UsdEllipsoid(const UsdEllipsoid&) = delete;
    UsdEllipsoid& operator=(const UsdEllipsoid&) = delete;
    UsdEllipsoid(UsdEllipsoid&&) noexcept = default;
    UsdEllipsoid& operator=(UsdEllipsoid&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] CesiumGeospatial::Ellipsoid getEllipsoid() const;

  private:
    UsdManager* _pUsdManager;
    pxr::SdfPath _path;
};
} // namespace cesium::omniverse
