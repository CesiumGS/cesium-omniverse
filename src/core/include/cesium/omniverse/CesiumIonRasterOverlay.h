#pragma once

#include "cesium/omniverse/CesiumRasterOverlay.h"

#include <CesiumRasterOverlays/IonRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

namespace CesiumIonClient {
struct Token;
}

namespace cesium::omniverse {

class CesiumIonRasterOverlay final : public CesiumRasterOverlay {
  public:
    CesiumIonRasterOverlay(
        Context* pContext,
        const pxr::SdfPath& path,
        const pxr::TfToken& name,
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);
    ~CesiumIonRasterOverlay() override = default;
    CesiumIonRasterOverlay(const CesiumIonRasterOverlay&) = delete;
    CesiumIonRasterOverlay& operator=(const CesiumIonRasterOverlay&) = delete;
    CesiumIonRasterOverlay(CesiumIonRasterOverlay&&) noexcept = default;
    CesiumIonRasterOverlay& operator=(CesiumIonRasterOverlay&&) noexcept = default;

    [[nodiscard]] CesiumRasterOverlays::RasterOverlay* getRasterOverlay() const override;
    void reload(
        int64_t ionAssetId,
        const CesiumIonClient::Token& ionAccessToken,
        const std::string& ionApiUrl,
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

  private:
    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::IonRasterOverlay> _pIonRasterOverlay;
};
} // namespace cesium::omniverse
