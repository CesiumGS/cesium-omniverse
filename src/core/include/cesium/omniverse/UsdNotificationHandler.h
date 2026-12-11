#pragma once

#include "cesium/omniverse/CesiumTileset.h"
#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/usd/notice.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

class Context;
class UsdManager;

class UsdNotificationHandler final : public pxr::TfWeakBase {
  public:
    UsdNotificationHandler(Context* pContext);
    ~UsdNotificationHandler();
    UsdNotificationHandler(const UsdNotificationHandler&) = delete;
    UsdNotificationHandler& operator=(const UsdNotificationHandler&) = delete;
    UsdNotificationHandler(UsdNotificationHandler&&) noexcept = delete;
    UsdNotificationHandler& operator=(UsdNotificationHandler&&) noexcept = delete;

    void onStageLoaded();
    void onUpdateFrame();
    void clear();

  private:
    enum class ChangedPrimType {
        CESIUM_DATA,
        CESIUM_ELLIPSOID,
        CESIUM_TILESET,
        CESIUM_ION_RASTER_OVERLAY,
        CESIUM_POLYGON_RASTER_OVERLAY,
        CESIUM_WEB_MAP_SERVICE_RASTER_OVERLAY,
        CESIUM_TILE_MAP_SERVICE_RASTER_OVERLAY,
        CESIUM_WEB_MAP_TILE_SERVICE_RASTER_OVERLAY,
        CESIUM_GEOREFERENCE,
        CESIUM_GLOBE_ANCHOR,
        CESIUM_ION_SERVER,
        CESIUM_CARTOGRAPHIC_POLYGON,
        USD_SHADER,
        OTHER,
    };

    enum class ChangedType {
        PROPERTY_CHANGED,
        PRIM_ADDED,
        PRIM_REMOVED,
    };

    struct ChangedPrim {
        pxr::SdfPath primPath;
        std::vector<pxr::TfToken> properties;
        ChangedPrimType primType;
        ChangedType changedType;
    };

    bool processChangedPrims();
    [[nodiscard]] bool processChangedPrim(const ChangedPrim& changedPrim) const;

    bool alreadyRegistered(const pxr::SdfPath& path);

    void onObjectsChanged(const pxr::UsdNotice::ObjectsChanged& objectsChanged);
    void onPrimAdded(const pxr::SdfPath& path);
    void onPrimRemoved(const pxr::SdfPath& path);
    void onPropertyChanged(const pxr::SdfPath& path);

    void insertAddedPrim(const pxr::SdfPath& primPath, ChangedPrimType primType);
    void insertRemovedPrim(const pxr::SdfPath& primPath, ChangedPrimType primType);
    void
    insertPropertyChanged(const pxr::SdfPath& primPath, ChangedPrimType primType, const pxr::TfToken& propertyName);

    ChangedPrimType getTypeFromStage(const pxr::SdfPath& path) const;
    ChangedPrimType getTypeFromAssetRegistry(const pxr::SdfPath& path) const;

    Context* _pContext;
    UsdManager* _pUsdManager;
    TilesetInvalidTokenCallback _tilesetInvalidTokenCallback;
    RasterOverlayInvalidTokenCallback _rasterOverlayInvalidTokenCallback;

    pxr::TfNotice::Key _noticeListenerKey;
    std::vector<ChangedPrim> _changedPrims;
};

} // namespace cesium::omniverse
