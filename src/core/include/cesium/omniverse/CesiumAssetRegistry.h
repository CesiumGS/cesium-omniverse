#pragma once

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/usd/common.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <span>
#include <vector>

namespace cesium::omniverse {

class CesiumIonRasterOverlay;
class CesiumPolygonRasterOverlay;
class CesiumRasterOverlay;
class CesiumTileset;
class Context;
struct Viewport;

class CesiumAssetRegistry {
  public:
    CesiumAssetRegistry(Context* pContext);
    ~CesiumAssetRegistry();
    CesiumAssetRegistry(const CesiumAssetRegistry&) = delete;
    CesiumAssetRegistry& operator=(const CesiumAssetRegistry&) = delete;
    CesiumAssetRegistry(CesiumAssetRegistry&&) noexcept = delete;
    CesiumAssetRegistry& operator=(CesiumAssetRegistry&&) noexcept = delete;

    void onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles);

    [[nodiscard]] CesiumTileset* getTileset(const pxr::SdfPath& path) const;
    [[nodiscard]] const std::vector<std::unique_ptr<CesiumTileset>>& getTilesets() const;
    [[nodiscard]] CesiumRasterOverlay* getRasterOverlay(const pxr::SdfPath& path) const;

    // TODO: implement these
    [[nodiscard]] CesiumIonRasterOverlay* getIonRasterOverlay(const pxr::SdfPath& path) const;
    [[nodiscard]] CesiumPolygonRasterOverlay* getPolygonRasterOverlay(const pxr::SdfPath& path) const;

    void clear();

  private:
    Context* _pContext;
    std::vector<std::unique_ptr<CesiumTileset>> _tilesets;

    int64_t _tilesetId{0};
};

} // namespace cesium::omniverse
