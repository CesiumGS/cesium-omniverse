#pragma once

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

namespace CesiumRasterOverlays {
struct RasterOverlayOptions;
}

namespace cesium::omniverse {

class Context;
class UsdManager;
enum class OverlayRenderMethod;

class OmniRasterOverlay {
  public:
    OmniRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path);
    virtual ~OmniRasterOverlay() = default;
    OmniRasterOverlay(const OmniRasterOverlay&) = delete;
    OmniRasterOverlay& operator=(const OmniRasterOverlay&) = delete;
    OmniRasterOverlay(OmniRasterOverlay&&) noexcept = default;
    OmniRasterOverlay& operator=(OmniRasterOverlay&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] bool getShowCreditsOnScreen() const;
    [[nodiscard]] double getAlpha() const;
    [[nodiscard]] OverlayRenderMethod getOverlayRenderMethod() const;
    [[nodiscard]] float getMaximumScreenSpaceError() const;
    [[nodiscard]] int getMaximumTextureSize() const;
    [[nodiscard]] int getMaximumSimultaneousTileLoads() const;
    [[nodiscard]] int getSubTileCacheBytes() const;
    [[nodiscard]] const CesiumGeospatial::Ellipsoid& getEllipsoid() const;

  protected:
    Context* _pContext;
    UsdManager* _pUsdManager;
    pxr::SdfPath _path;
};
} // namespace cesium::omniverse
