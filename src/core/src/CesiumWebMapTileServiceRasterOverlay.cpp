#include "cesium/omniverse/CesiumWebMapTileServiceRasterOverlay.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/ILogger.h"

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

CesiumWebMapTileServiceRasterOverlay::CesiumWebMapTileServiceRasterOverlay(
    const pxr::SdfPath& path,
    const std::string& name,
    const std::string& url,
    const std::string& layer,
    const std::string& tileMatrixSetId,
    const std::string& style,
    const std::string& format,
    int minimumZoomLevel,
    int maximumZoomLevel,
    bool specifyZoomLevels,
    bool useWebMercatorProjection,
    bool specifyTilingScheme,
    double north,
    double south,
    double east,
    double west,
    bool specifyTileMatrixSetLabels,
    const std::string& tileMatrixSetLabelPrefix,
    const std::vector<std::string>& tileMatrixSetLabels,
    int rootTilesX,
    int rootTilesY,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions)
    : CesiumRasterOverlay(pContext, path, name) {
    reset(
        url,
        layer,
        tileMatrixSetId,
        style,
        format,
        minimumZoomLevel,
        maximumZoomLevel,
        specifyZoomLevels,
        useWebMercatorProjection,
        specifyTilingScheme,
        north,
        south,
        east,
        west,
        specifyTileMatrixSetLabels,
        tileMatrixSetLabelPrefix,
        tileMatrixSetLabels,
        rootTilesX,
        rootTilesY,
        rasterOverlayOptions);
}

const CesiumRasterOverlays::RasterOverlay& CesiumWebMapTileServiceRasterOverlay::getNativeRasterOverlay() const {
    return *_pWebMapTileServiceRasterOverlay;
}

CesiumRasterOverlays::RasterOverlay& CesiumWebMapTileServiceRasterOverlay::getNativeRasterOverlay() {
    return *_pWebMapTileServiceRasterOverlay;
}

void CesiumWebMapTileServiceRasterOverlay::reset(
    const std::string& url,
    const std::string& layer,
    const std::string& tileMatrixSetId,
    const std::string& style,
    const std::string& format,
    int minimumZoomLevel,
    int maximumZoomLevel,
    bool specifyZoomLevels,
    bool useWebMercatorProjection,
    bool specifyTilingScheme,
    double north,
    double south,
    double east,
    double west,
    bool specifyTileMatrixSetLabels,
    const std::string& tileMatrixSetLabelPrefix,
    const std::vector<std::string>& tileMatrixSetLabels,
    int rootTilesX,
    int rootTilesY,
    const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions) {
    auto options = rasterOverlayOptions;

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
        wmtsOptions.minimumLevel = minimumZoomLevel;
        wmtsOptions.maximumLevel = maximumZoomLevel;
    }

    if (useWebMercatorProjection) {
        wmtsOptions.projection = CesiumGeospatial::WebMercatorProjection(options.ellipsoid);
    } else {
        wmtsOptions.projection = CesiumGeospatial::GeographicProjection(options.ellipsoid);
    }

    if (specifyTilingScheme) {
        auto globeRectangle = CesiumGeospatial::GlobeRectangle::fromDegrees(west, south, east, north);
        auto coverageRectangle =
            CesiumGeospatial::projectRectangleSimple(wmtsOptions.projection.value(), globeRectangle);
        wmtsOptions.coverageRectangle = coverageRectangle;
        wmtsOptions.tilingScheme =
            CesiumGeometry::QuadtreeTilingScheme(coverageRectangle, uint32_t(rootTilesX), uint32_t(rootTilesY));
    }

    if (specifyTileMatrixSetLabels) {
        if (!tileMatrixSetLabels.empty()) {
            wmtsOptions.tileMatrixLabels = tileMatrixSetLabels;
        }
    } else {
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
        _name, url, std::vector<CesiumAsync::IAssetAccessor::THeader>(), wmtsOptions, options);
}

void CesiumWebMapTileServiceRasterOverlay::reload() {
    reset(
        _url,
        _layer,
        _tileMatrixSetId,
        _style,
        _format,
        _minimumZoomLevel,
        _maximumZoomLevel,
        _specifyZoomLevels,
        _useWebMercatorProjection,
        _specifyTilingScheme,
        _north,
        _south,
        _east,
        _west,
        _specifyTileMatrixSetLabels,
        _tileMatrixSetLabelPrefix,
        _tileMatrixSetLabels,
        _rootTilesX,
        _rootTilesY,
        _pWebMapTileServiceRasterOverlay->getOptions());
}

} // namespace cesium::omniverse
