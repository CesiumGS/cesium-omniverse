#pragma once

#include "cesium/omniverse/OmniRasterOverlay.h"

#include <cstdint>
#include <memory>
#include <span>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

class Context;
class CesiumIonRasterOverlay;
class CesiumTileset;
struct Viewport;

class CesiumAssetRegistry {
  public:
    CesiumAssetRegistry();
    ~CesiumAssetRegistry();
    CesiumAssetRegistry(const CesiumAssetRegistry&) = delete;
    CesiumAssetRegistry& operator=(const CesiumAssetRegistry&) = delete;
    CesiumAssetRegistry(CesiumAssetRegistry&&) noexcept = delete;
    CesiumAssetRegistry& operator=(CesiumAssetRegistry&&) noexcept = delete;

    void onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles);

    [[nodiscard]] CesiumTileset* getTileset(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<CesiumIonRasterOverlay>>& getIonRasterOverlays() const;
    [[nodiscard]] OmniRasterOverlay* getRasterOverlay(const pxr::SdfPath& path) const;

  private:
    std::vector<std::unique_ptr<CesiumTileset>> _tilesets;

    int64_t _tilesetId{0};
};

} // namespace cesium::omniverse
