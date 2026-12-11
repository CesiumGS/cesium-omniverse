#pragma once

#include "cesium/omniverse/CesiumRasterOverlay.h"

#include <CesiumRasterOverlays/WebMapTileServiceRasterOverlay.h>
#include <CesiumUtility/IntrusivePointer.h>

#include <string>

namespace cesium::omniverse {

class CesiumWebMapTileServiceRasterOverlay final : public CesiumRasterOverlay {
  public:
    CesiumWebMapTileServiceRasterOverlay(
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
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);
    ~CesiumWebMapTileServiceRasterOverlay() override = default;
    CesiumWebMapTileServiceRasterOverlay(const CesiumWebMapTileServiceRasterOverlay&) = delete;
    CesiumWebMapTileServiceRasterOverlay& operator=(const CesiumWebMapTileServiceRasterOverlay&) = delete;
    CesiumWebMapTileServiceRasterOverlay(CesiumWebMapTileServiceRasterOverlay&&) noexcept = default;
    CesiumWebMapTileServiceRasterOverlay& operator=(CesiumWebMapTileServiceRasterOverlay&&) noexcept = default;

    [[nodiscard]] const CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() const override;
    [[nodiscard]] CesiumRasterOverlays::RasterOverlay& getNativeRasterOverlay() override;

    void reset(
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
        const CesiumRasterOverlays::RasterOverlayOptions& rasterOverlayOptions);

    void reload() override;

  private:
    std::string _url;
    std::string _layer;
    std::string _tileMatrixSetId;
    std::string _style;
    std::string _format;
    int _minimumZoomLevel;
    int _maximumZoomLevel;
    bool _specifyZoomLevels;
    bool _useWebMercatorProjection;
    bool _specifyTilingScheme;
    double _north;
    double _south;
    double _east;
    double _west;
    bool _specifyTileMatrixSetLabels;
    std::string _tileMatrixSetLabelPrefix;
    std::vector<std::string> _tileMatrixSetLabels;
    int _rootTilesX;
    int _rootTilesY;

    CesiumUtility::IntrusivePointer<CesiumRasterOverlays::WebMapTileServiceRasterOverlay>
        _pWebMapTileServiceRasterOverlay;
};
} // namespace cesium::omniverse
