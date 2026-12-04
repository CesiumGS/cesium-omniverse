#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/OmniGeoreference.h"
#include "cesium/omniverse/OmniWebMapTileServiceRasterOverlay.h"
#include "cesium/omniverse/UsdUtil.h"

#include <CesiumRasterOverlays/RasterOverlay.h>
#include <CesiumRasterOverlays/WebMapTileServiceRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <CesiumUsdSchemas/webMapTileServiceRasterOverlay.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <string>

namespace cesium::omniverse {

CesiumWebMapTileServiceRasterOverlay::CesiumWebMapTileServiceRasterOverlay(Context* pContext, const pxr::SdfPath& path)
    : CesiumWebMapTileServiceRasterOverlay(pContext, path) {}

CesiumRasterOverlays::RasterOverlay* OmniWebMapTileServiceRasterOverlay::getRasterOverlay() const {
    return _pWebMapTileServiceRasterOverlay.get();
}

void OmniWebMapTileServiceRasterOverlay::reload(
    const std::string& tileMatrixSetId,
    const std::string& style,
    const std::string& layer,
    const std::string& format,
    bool specifyZoomLevels,
    int minimumZoomLevel,
    int maximumZoomLevel,
    bool useWebMercatorProjection,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    CesiumRasterOverlays::RasterOverlayOptions options = rasterOverlayOptions;
    options.loadErrorCallback = [this](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        _pContext->getLogger()->error(error.message);
    };

    CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions wmtsOptions;

    if (!tileMatrixSetId.empty()) {
        wmtsOptions.tileMatrixSetID = tileMatrixSetId;
    }

    if (!style.empty()) {
        wmtsOptions.style = style;
    }

    if (!layer.empty()) {
        wmtsOptions.layer = layer;
    }

    if (!format.empty()) {
        wmtsOptions.format = format;
    }

    if (specifyZoomLevels) {
        wmtsOptions.minimumLevel = getMinimumZoomLevel();
        wmtsOptions.maximumLevel = getMaximumZoomLevel();
    }

    if (useWebMercatorProjection) {
        wmtsOptions.projection = CesiumGeospatial::WebMercatorProjection(options.ellipsoid);
    } else {
        wmtsOptions.projection = CesiumGeospatial::GeographicProjection(options.ellipsoid);
    }

    if (getSpecifyTilingScheme()) {
        CesiumGeospatial::GlobeRectangle globeRectangle =
            CesiumGeospatial::GlobeRectangle::fromDegrees(getWest(), getSouth(), getEast(), getNorth());
        CesiumGeometry::Rectangle coverageRectangle =
            CesiumGeospatial::projectRectangleSimple(wmtsOptions.projection.value(), globeRectangle);
        wmtsOptions.coverageRectangle = coverageRectangle;
        const auto rootTilesX = getRootTilesX();
        const auto rootTilesY = getRootTilesY();
        wmtsOptions.tilingScheme = CesiumGeometry::QuadtreeTilingScheme(coverageRectangle, rootTilesX, rootTilesY);
    }

    if (getSpecifyTileMatrixSetLabels()) {
        const auto tileMatrixSetLabels = getTileMatrixSetLabels();
        if (!tileMatrixSetLabels.empty()) {
            wmtsOptions.tileMatrixLabels = getTileMatrixSetLabels();
        }
    } else {
        const auto tileMatrixSetLabelPrefix = getTileMatrixSetLabelPrefix();
        if (!tileMatrixSetLabelPrefix.empty()) {
            std::vector<std::string> labels;
            for (size_t level = 0; level <= 25; ++level) {
                std::string label{tileMatrixSetLabelPrefix};
                label.append(std::to_string(level));
                labels.emplace_back(label);
            }
            wmtsOptions.tileMatrixLabels = labels;
        }
    }

    _pWebMapTileServiceRasterOverlay = new CesiumRasterOverlays::WebMapTileServiceRasterOverlay(
        rasterOverlayName, getUrl(), std::vector<CesiumAsync::IAssetAccessor::THeader>(), wmtsOptions, options);
}

} // namespace cesium::omniverse
