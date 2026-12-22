#pragma once

#include <vector>

namespace cesium::omniverse {

// Matches the input count of each raster overlay resolver in cesium.mdl.
inline constexpr int MAX_RASTER_OVERLAY_COUNT = 16;

enum class OverlayRenderMethod {
    OVERLAY = 0,
    CLIPPING = 1,
};

struct RasterOverlaysInfo {
    std::vector<OverlayRenderMethod> overlayRenderMethods;
};

} // namespace cesium::omniverse
