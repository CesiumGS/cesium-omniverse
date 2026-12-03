#include "cesium/omniverse/OmniWebMapTileServiceRasterOverlay.h"

#include "cesium/omniverse/AssetRegistry.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/OmniGeoreference.h"
#include "cesium/omniverse/UsdUtil.h"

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
    : CesiumWebMapTileServiceRasterOverlay(pContext, path) {
}

CesiumRasterOverlays::RasterOverlay* OmniWebMapTileServiceRasterOverlay::getRasterOverlay() const {
    return _pWebMapTileServiceRasterOverlay.get();
}


void OmniWebMapTileServiceRasterOverlay::reload() {
    const auto rasterOverlayName = UsdUtil::getName(_pContext->getUsdStage(), _path);

    auto options = createRasterOverlayOptions();

    options.loadErrorCallback = [this](const CesiumRasterOverlays::RasterOverlayLoadFailureDetails& error) {
        _pContext->getLogger()->error(error.message);
    };

    CesiumRasterOverlays::WebMapTileServiceRasterOverlayOptions wmtsOptions;

    const auto tileMatrixSetId = getTileMatrixSetId();
    if (!tileMatrixSetId.empty()) {
        wmtsOptions.tileMatrixSetID = tileMatrixSetId;
    }

    const auto style = getStyle();
    if (!style.empty()) {
        wmtsOptions.style = style;
    }

    const auto layer = getLayer();
    if (!layer.empty()) {
        wmtsOptions.layer = layer;
    }

    const auto format = getFormat();
    if (!format.empty()) {
        wmtsOptions.format = format;
    }

    if (getSpecifyZoomLevels()) {
        wmtsOptions.minimumLevel = getMinimumZoomLevel();
        wmtsOptions.maximumLevel = getMaximumZoomLevel();
    }

    const auto& ellipsoid = getEllipsoid();

    const auto useWebMercatorProjection = getUseWebMercatorProjection();
    if (useWebMercatorProjection) {
        wmtsOptions.projection = CesiumGeospatial::WebMercatorProjection(ellipsoid);
    } else {
        wmtsOptions.projection = CesiumGeospatial::GeographicProjection(ellipsoid);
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
