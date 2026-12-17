#include "cesium/omniverse/OvstagePrepareRenderResources.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/OvstageSubsystem.h"
#include "cesium/omniverse/SubsystemPrepareRendererResources.h"

#ifdef CESIUM_OMNI_MSVC
#pragma push_macro("OPAQUE")
#undef OPAQUE
#endif

#include <Cesium3DTilesSelection/Tile.h>
#include <Cesium3DTilesSelection/Tileset.h>
#include <CesiumAsync/AsyncSystem.h>
#include <CesiumGltfContent/GltfUtilities.h>

namespace cesium::omniverse {

OvstagePrepareRenderResources::OvstagePrepareRenderResources(
    Context* pContext,
    OvstageSubsystem* pSubsystem,
    CesiumTileset* pTileset)
    : SubsystemPrepareRendererResources(pContext, pTileset)
    , _pSubsystem(pSubsystem) {}

CesiumAsync::Future<Cesium3DTilesSelection::TileLoadResultAndRenderResources>
OvstagePrepareRenderResources::prepareInLoadThread(
    const CesiumAsync::AsyncSystem& asyncSystem,
    Cesium3DTilesSelection::TileLoadResult&& tileLoadResult,
    const glm::dmat4& tileToEcefTransform,
    [[maybe_unused]] const std::any& rendererOptions) {
    // TODO
    (void)tileToEcefTransform;
    return asyncSystem.createResolvedFuture(
        Cesium3DTilesSelection::TileLoadResultAndRenderResources{std::move(tileLoadResult), nullptr});
}

void* OvstagePrepareRenderResources::prepareInMainThread(Cesium3DTilesSelection::Tile& tile, void* pLoadThreadResult) {
    // TODO
    (void)tile;
    (void)pLoadThreadResult;
    return nullptr;
}

void OvstagePrepareRenderResources::free(
    [[maybe_unused]] Cesium3DTilesSelection::Tile& tile,
    void* pLoadThreadResult,
    void* pMainThreadResult) noexcept {
    // TODO
    (void)pLoadThreadResult;
    (void)pMainThreadResult;
}

void* OvstagePrepareRenderResources::prepareRasterInLoadThread(
    [[maybe_unused]] CesiumImage::ImageAsset& image,
    [[maybe_unused]] const std::any& rendererOptions) {
    // TODO
    return nullptr;
}

void* OvstagePrepareRenderResources::prepareRasterInMainThread(
    [[maybe_unused]] CesiumRasterOverlays::RasterOverlayTile& rasterTile,
    [[maybe_unused]] void* pLoadThreadResult) {
    // TODO
    return nullptr;
}

void OvstagePrepareRenderResources::freeRaster(
    [[maybe_unused]] const CesiumRasterOverlays::RasterOverlayTile& rasterTile,
    void* pLoadThreadResult,
    void* pMainThreadResult) noexcept {
    // TODO
    (void)pLoadThreadResult;
    (void)pMainThreadResult;
}

void OvstagePrepareRenderResources::attachRasterInMainThread(
    const Cesium3DTilesSelection::Tile& tile,
    int32_t overlayTextureCoordinateID,
    [[maybe_unused]] const CesiumRasterOverlays::RasterOverlayTile& rasterTile,
    void* pMainThreadRendererResources,
    const glm::dvec2& translation,
    const glm::dvec2& scale) {
    // TODO
    (void)tile;
    (void)overlayTextureCoordinateID;
    (void)pMainThreadRendererResources;
    (void)translation;
    (void)scale;
}

void OvstagePrepareRenderResources::detachRasterInMainThread(
    const Cesium3DTilesSelection::Tile& tile,
    [[maybe_unused]] int32_t overlayTextureCoordinateID,
    const CesiumRasterOverlays::RasterOverlayTile& rasterTile,
    [[maybe_unused]] void* pMainThreadRendererResources) noexcept {
    // TODO
    (void)tile;
    (void)overlayTextureCoordinateID;
    (void)rasterTile;
}

} // namespace cesium::omniverse
