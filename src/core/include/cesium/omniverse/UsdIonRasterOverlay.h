#pragma once

#include "cesium/omniverse/UsdRasterOverlay.h"

namespace CesiumIonClient {
struct Token;
}

namespace cesium::omniverse {

class UsdIonRasterOverlay final : public UsdRasterOverlay {
  public:
    UsdIonRasterOverlay(Context* pContext, UsdManager* pUsdManager, const pxr::SdfPath& path);
    ~UsdIonRasterOverlay() override = default;
    UsdIonRasterOverlay(const UsdIonRasterOverlay&) = delete;
    UsdIonRasterOverlay& operator=(const UsdIonRasterOverlay&) = delete;
    UsdIonRasterOverlay(UsdIonRasterOverlay&&) noexcept = default;
    UsdIonRasterOverlay& operator=(UsdIonRasterOverlay&&) noexcept = default;

    [[nodiscard]] int64_t getIonAssetId() const;
    [[nodiscard]] CesiumIonClient::Token getIonAccessToken() const;
    [[nodiscard]] std::string getIonApiUrl() const;
    [[nodiscard]] pxr::SdfPath getResolvedIonServerPath() const;
};
} // namespace cesium::omniverse
