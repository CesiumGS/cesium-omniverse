#pragma once

#include <cstdint>
#include <string>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/usd/common.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {

class KitBroadcast {
  public:
    void assetsUpdated() const;
    void connectionUpdated() const;
    void profileUpdated() const;
    void tokensUpdated() const;
    void showTroubleshooter(
        const pxr::SdfPath& tilesetPath,
        int64_t tilesetIonAssetId,
        const std::string& tilesetName,
        int64_t rasterOverlayIonAssetId,
        const std::string& rasterOverlayName,
        const std::string& message) const;
    void setDefaultTokenComplete() const;
    void tilesetLoaded(const pxr::SdfPath& tilesetPath) const;
    void sendMessageToBus(uint64_t eventType) const;
    void sendMessageToBus(const std::string_view& eventKey) const;
};

} // namespace cesium::omniverse
