#include "cesium/omniverse/OvstageBroadcast.h"

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>

namespace cesium::omniverse {

void OvstageBroadcast::assetsUpdated() const {
    // TODO
}

void OvstageBroadcast::connectionUpdated() const {
    // TODO
}

void OvstageBroadcast::profileUpdated() const {
    // TODO
}

void OvstageBroadcast::tokensUpdated() const {
    // TODO
}

void OvstageBroadcast::showTroubleshooter(
    const pxr::SdfPath& tilesetPath,
    int64_t tilesetIonAssetId,
    const std::string& tilesetName,
    int64_t rasterOverlayIonAssetId,
    const std::string& rasterOverlayName,
    const std::string& message) const {
    // TODO
    (void)tilesetPath;
    (void)tilesetIonAssetId;
    (void)tilesetName;
    (void)rasterOverlayIonAssetId;
    (void)rasterOverlayName;
    (void)message;
}

void OvstageBroadcast::setDefaultTokenComplete() const {
    // TODO
}

void OvstageBroadcast::tilesetLoaded(const pxr::SdfPath& tilesetPath) const {
    // TODO
    (void)tilesetPath;
}

void OvstageBroadcast::sendMessageToBus(uint64_t eventType) const {
    // TODO
    (void)eventType;
}

void OvstageBroadcast::sendMessageToBus(const std::string_view& eventKey) const {
    // TODO
    (void)eventKey;
}

} // namespace cesium::omniverse

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif
