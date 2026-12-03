#pragma once

#include "cesium/omniverse/CesiumTileset.h"

#include <CesiumRasterOverlays/RasterOverlay.h>
#include <pxr/usd/sdf/path.h>

namespace CesiumRasterOverlays {
class RasterOverlay;
}

namespace cesium::omniverse {

class Context;
enum class FabricOverlayRenderMethod;

class CesiumRasterOverlay {
    friend void CesiumTileset::addRasterOverlayIfExists(const OmniRasterOverlay* pOverlay);
    friend pxr::SdfPath
    CesiumTileset::getRasterOverlayPathIfExists(const CesiumRasterOverlays::RasterOverlay& rasterOverlay);

  public:
    CesiumRasterOverlay(Context* pContext, const pxr::SdfPath& path);
    virtual ~CesiumRasterOverlay() = default;
    CesiumRasterOverlay(const CesiumRasterOverlay&) = delete;
    CesiumRasterOverlay& operator=(const CesiumRasterOverlay&) = delete;
    CesiumRasterOverlay(CesiumRasterOverlay&&) noexcept = default;
    CesiumRasterOverlay& operator=(CesiumRasterOverlay&&) noexcept = default;

    [[nodiscard]] CesiumRasterOverlays::RasterOverlayOptions createRasterOverlayOptions() const;

    void updateRasterOverlayOptions() const;
    virtual void reload() = 0;

  protected:
    [[nodiscard]] virtual CesiumRasterOverlays::RasterOverlay* getRasterOverlay() const = 0;
    [[nodiscard]] const CesiumGeospatial::Ellipsoid& getEllipsoid() const;

    Context* _pContext;
    pxr::SdfPath _path;

  private:
    void setRasterOverlayOptionsFromUsd(CesiumRasterOverlays::RasterOverlayOptions& options) const;
};
} // namespace cesium::omniverse
