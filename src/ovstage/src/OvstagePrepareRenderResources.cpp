#include "cesium/omniverse/OvstagePrepareRenderResources.h"

#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/OvstageSubsystem.h"
#include "cesium/omniverse/OvstageTile.h"
#include "cesium/omniverse/SubsystemPrepareRendererResources.h"

#ifdef CESIUM_OMNI_MSVC
#pragma push_macro("OPAQUE")
#undef OPAQUE
#endif

#include <Cesium3DTilesSelection/Tile.h>
#include <Cesium3DTilesSelection/Tileset.h>
#include <CesiumAsync/AsyncSystem.h>
#include <CesiumGltf/Model.h>

#include <memory>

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
    std::unique_ptr<OvstageTile> tile;
    if (const auto* model = std::get_if<CesiumGltf::Model>(&tileLoadResult.contentKind)) {
        tile = std::make_unique<OvstageTile>();
        for (const auto& loading : GltfUtil::getLoadingMeshes(tileToEcefTransform, *model)) {
            const auto& primitive = model->meshes[loading.gltfMeshIndex].primitives[loading.gltfPrimitiveIndex];
            const auto positions = GltfUtil::getPositions(*model, primitive);
            const auto indices = GltfUtil::getIndices(*model, primitive, positions);
            if (!positions.size() || !indices.size()) {
                _pContext->getLogger()->warn("Skipping invalid or unsupported tile geometry (mode {})", primitive.mode);
                continue;
            }

            auto data = std::make_unique<OvstageMeshData>();
            data->indices.resize(indices.size());
            indices.fill(data->indices);
            data->counts.assign(indices.size() / 3, 3);
            data->points.resize(positions.size());
            positions.fill(data->points);
            data->extent.fill(glm::dvec3(data->points.front()));
            for (const auto& point : data->points) {
                data->extent[0] = glm::min(data->extent[0], glm::dvec3(point));
                data->extent[1] = glm::max(data->extent[1], glm::dvec3(point));
            }
            const auto normals = GltfUtil::getNormals(*model, primitive, positions, indices, false);
            if (normals.size() == positions.size()) {
                data->normals.resize(normals.size());
                normals.fill(data->normals);
            }
            tile->meshes.emplace_back(loading.gltfLocalToEcefTransform, std::move(data));
        }
    }
    return asyncSystem.createResolvedFuture(
        Cesium3DTilesSelection::TileLoadResultAndRenderResources{std::move(tileLoadResult), tile.release()});
}

void* OvstagePrepareRenderResources::prepareInMainThread(Cesium3DTilesSelection::Tile& tile, void* pLoadThreadResult) {
    std::unique_ptr<OvstageTile> loaded(static_cast<OvstageTile*>(pLoadThreadResult));
    if (!loaded || loaded->meshes.empty() || !tilesetExists() || !tile.getContent().getRenderContent()) {
        return nullptr;
    }
    loaded->tilesetId = _pTileset->getTilesetId();
    loaded->ecefToWorld = _pTileset->getEcefToPrimWorldTransform();
    auto handle = std::make_unique<OvstageTileHandle>(std::move(loaded));
    _pSubsystem->registerTile(*handle);
    return handle.release();
}

void OvstagePrepareRenderResources::free(
    [[maybe_unused]] Cesium3DTilesSelection::Tile& tile,
    void* pLoadThreadResult,
    void* pMainThreadResult) noexcept {
    delete static_cast<OvstageTile*>(pLoadThreadResult);

    auto* pHandle = static_cast<OvstageTileHandle*>(pMainThreadResult);
    if (pHandle) {
        (*pHandle)->removed = true;
        delete pHandle;
    }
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
