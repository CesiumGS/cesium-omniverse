#include "cesium/omniverse/CesiumIonRasterOverlay.h"

#include "cesium/omniverse/CesiumRasterOverlay.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdIonServer.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumAsync/IAssetResponse.h>
#include <CesiumIonClient/Token.h>
#include <CesiumRasterOverlays/IonRasterOverlay.h>
#include <CesiumRasterOverlays/RasterOverlay.h>
#include <CesiumUsdSchemas/ionRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

namespace cesium::omniverse {

CesiumIonRasterOverlay::CesiumIonRasterOverlay(
    Context* pContext,
    const pxr::SdfPath& path,
    const std::string& name,
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name)
    , _ionAssetId(ionAssetId)
    , _ionAccessToken(ionAccessToken)
    , _ionApiUrl(ionApiUrl)
    , _ellipsoid(ellipsoid) {
    reset(ionAssetId, ionAccessToken, ionApiUrl, ellipsoid, rasterOverlayOptions);
}

const CesiumRasterOverlays::RasterOverlay& CesiumIonRasterOverlay::getNativeRasterOverlay() const {
    return *_pIonRasterOverlay;
}

CesiumRasterOverlays::RasterOverlay& CesiumIonRasterOverlay::getNativeRasterOverlay() {
    return *_pIonRasterOverlay;
}

void CesiumIonRasterOverlay::reset(
    int64_t ionAssetId,
    const CesiumIonClient::Token& ionAccessToken,
    const std::string& ionApiUrl,
    const CesiumGeospatial::Ellipsoid& ellipsoid,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    _ionAssetId = ionAssetId;
    _ionAccessToken = ionAccessToken;
    _ionApiUrl = ionApiUrl;
    _ellipsoid = ellipsoid;

    auto options = rasterOverlayOptions;
    options.ktx2TranscodeTargets = GltfUtil::getKtx2TranscodeTargets();
    options.ellipsoid = ellipsoid;
    options.loadErrorCallback = [pContext = _pContext, ionAssetId, name = _name](
                                    const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        // Check for a 401 connecting to Cesium ion, which means the token is invalid
        // (or perhaps the asset ID is). Also check for a 404, because ion returns 404
        // when the token is valid but not authorized for the asset.
        const auto statusCode =
            error.pRequest && error.pRequest->response() ? error.pRequest->response()->statusCode() : 0;

        if (error.type == CesiumRasterOverlays::RasterOverlayLoadType::CesiumIon &&
            (statusCode == 401 || statusCode == 404)) {
            pContext->getSubsystem().rasterOverlayInvalidToken(ionAssetId, name, error.message);
        }

        pContext->getLogger()->error(error.message);
    };

    _pIonRasterOverlay =
        new CesiumRasterOverlays::IonRasterOverlay(_name, ionAssetId, ionAccessToken.token, options, ionApiUrl);
}

void CesiumIonRasterOverlay::reload() {
    reset(_ionAssetId, _ionAccessToken, _ionApiUrl, _ellipsoid, _pIonRasterOverlay->getOptions());
}

} // namespace cesium::omniverse
