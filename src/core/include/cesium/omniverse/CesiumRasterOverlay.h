#pragma once

#include "cesium/omniverse/OmniTileset.h"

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
class OmniTileset;
enum class OverlayRenderMethod;

class CesiumRasterOverlay {
  public:
    CesiumRasterOverlay(Context* pContext, const pxr::SdfPath& path, const pxr::TfToken& name);
    virtual ~CesiumRasterOverlay() = default;
    CesiumRasterOverlay(const CesiumRasterOverlay&) = delete;
    CesiumRasterOverlay& operator=(const CesiumRasterOverlay&) = delete;
    CesiumRasterOverlay(CesiumRasterOverlay&&) noexcept = default;
    CesiumRasterOverlay& operator=(CesiumRasterOverlay&&) noexcept = default;

    [[nodiscard]] const pxr::SdfPath& getPath() const;

    void
    updateRasterOverlayOptionsFromUsd(const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) const;

    [[nodiscard]] virtual CesiumRasterOverlays::RasterOverlay* getNativeRasterOverlay() const = 0;

  protected:
    Context* _pContext;
    pxr::SdfPath _path;
    pxr::TfToken _name;
};
} // namespace cesium::omniverse
