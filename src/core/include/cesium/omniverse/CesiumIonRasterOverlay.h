#pragma once

#include "cesium/omniverse/CesiumRasterOverlay.h"

#include <CesiumIonClient/Token.h>
#include <CesiumRasterOverlays/IonRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

namespace cesium::omniverse {

using RasterOverlayInvalidTokenCallback =
    std::function<void(int64_t ionAssetId, const std::string& name, const std::string& errorMessage)>;

class CesiumIonRasterOverlay final : public CesiumRasterOverlay {
  public:
    CesiumIonRasterOverlay(
        const pxr::SdfPath& path,
        const std::string& name,
        const RasterOverlayInvalidTokenCallback& invalidTokenCallback,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);
    ~CesiumIonRasterOverlay() override = default;
    CesiumIonRasterOverlay(const CesiumIonRasterOverlay&) = delete;
    CesiumIonRasterOverlay& operator=(const CesiumIonRasterOverlay&) = delete;
    CesiumIonRasterOverlay(CesiumIonRasterOverlay&&) noexcept = default;
    CesiumIonRasterOverlay& operator=(CesiumIonRasterOverlay&&) noexcept = default;

    [[nodiscard]] const CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() const override;
    [[nodiscard]] CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() override;

    void reset(
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void reload() override;

  private:
    int64_t _ionAssetId;
    CesiumIonClient::Token _ionAccessToken;
    std::string _ionApiUrl;

    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::IonRasterOverlay> _pIonRasterOverlay;
};
} // namespace cesium::omniverse
