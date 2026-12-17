#pragma once

#include "cesium/omniverse/RasterOverlaysInfo.h"

#include <CesiumRasterOverlays/RasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace CesiumRasterOverlays {
class RasterOverlay;
struct RasterOverlayOptions;
} // namespace CesiumRasterOverlays

namespace cesium::omniverse {

class Context;
enum class OverlayRenderMethod;

class CesiumRasterOverlay {
  public:
    CesiumRasterOverlay(Context* pContext, const pxr::SdfPath& path, const std::string& name);
    virtual ~CesiumRasterOverlay() = default;
    CesiumRasterOverlay(const CesiumRasterOverlay&) = delete;
    CesiumRasterOverlay& operator=(const CesiumRasterOverlay&) = delete;
    CesiumRasterOverlay(CesiumRasterOverlay&&) noexcept = default;
    CesiumRasterOverlay& operator=(CesiumRasterOverlay&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;
    [[nodiscard]] const std::string& getName() const;

    virtual void reload() = 0;

    [[nodiscard]] virtual const CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() const = 0;
    [[nodiscard]] virtual CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() = 0;

    [[nodiscard]] OverlayRenderMethod getOverlayRenderMethod() const;
    [[nodiscard]] double getAlpha() const;

    void setOverlayRenderMethod(OverlayRenderMethod overlayRenderMethod);
    void setAlpha(double alpha);
    void setShowCreditsOnScreen(bool showCreditsOnScreen, bool deferReload);

  protected:
    Context* _pContext;
    pxr::SdfPath _path;
    std::string _name;
    OverlayRenderMethod _overlayRenderMethod{OverlayRenderMethod::OVERLAY};
    double _alpha{1.0};
};
} // namespace cesium::omniverse
