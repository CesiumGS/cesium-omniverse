#pragma once

#include <CesiumGeospatial/Ellipsoid.h>
#include <CesiumGeospatial/LocalHorizontalCoordinateSystem.h>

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
class LocalHorizontalCoordinateSystem;
} // namespace CesiumGeospatial

namespace cesium::omniverse {

class UsdManager;

class UsdGeoreference {
  public:
    UsdGeoreference(UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdGeoreference() = default;
    UsdGeoreference(const UsdGeoreference&) = delete;
    UsdGeoreference& operator=(const UsdGeoreference&) = delete;
    UsdGeoreference(UsdGeoreference&&) noexcept = default;
    UsdGeoreference& operator=(UsdGeoreference&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] CesiumGeospatial::Cartographic getOrigin() const;
    [[nodiscard]] pxr::SdfPath getEllipsoidPath() const;
    [[nodiscard]] const CesiumGeospatial::Ellipsoid& getEllipsoid() const;
    [[nodiscard]] CesiumGeospatial::LocalHorizontalCoordinateSystem getLocalCoordinateSystem() const;
    void update();

  private:
    UsdManager* _pUsdManager;
    pxr::SdfPath _path;
    CesiumGeospatial::Ellipsoid _ellipsoid;
};
} // namespace cesium::omniverse
