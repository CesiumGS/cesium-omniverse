#include "cesium/omniverse/OvstagePrepareRenderResources.h"

#include "cesium/omniverse/CesiumAssetRegistry.h"
#include "cesium/omniverse/CesiumRasterOverlay.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/GltfUtil.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/OvstageSubsystem.h"
#include "cesium/omniverse/OvstageTile.h"
#include "cesium/omniverse/RasterOverlaysInfo.h"
#include "cesium/omniverse/SubsystemPrepareRendererResources.h"

#ifdef CESIUM_OMNI_MSVC
#pragma push_macro("OPAQUE")
#undef OPAQUE
#endif

#include <Cesium3DTilesSelection/Tile.h>
#include <Cesium3DTilesSelection/Tileset.h>
#include <CesiumAsync/AsyncSystem.h>
#include <CesiumGltf/Model.h>
#include <CesiumImage/ImageAsset.h>
#include <CesiumRasterOverlays/RasterOverlayTile.h>

#include <algorithm>
#include <memory>

namespace cesium::omniverse {
namespace {

OvstageTextureData prepareTexture(const CesiumImage::ImageAsset& image, ILogger& logger) {
    if (image.width <= 0 || image.height <= 0 || image.channels < 1 || image.channels > 4 ||
        image.bytesPerChannel != 1 || image.compressedPixelFormat != CesiumImage::GpuCompressedPixelFormat::NONE) {
        logger.warn("Skipping unsupported Ovstage texture format");
        return {};
    }

    const auto count = static_cast<size_t>(image.width) * static_cast<size_t>(image.height);
    if (image.pixelData.size() < count * static_cast<size_t>(image.channels)) {
        logger.warn("Skipping incomplete Ovstage texture");
        return {};
    }

    OvstageTextureData data;
    data.dimensions = {image.width, image.height, 1};
    data.pixels.resize(count * 4);
    if (image.channels == 4) {
        std::copy_n(image.pixelData.begin(), data.pixels.size(), data.pixels.begin());
    } else {
        for (size_t i = 0; i < count; ++i) {
            const auto* pixel = image.pixelData.data() + i * static_cast<size_t>(image.channels);
            // This handles grayscale, grayscale + alpha, and RGB
            data.pixels[i * 4] = pixel[0];
            data.pixels[i * 4 + 1] = image.channels == 3 ? pixel[1] : pixel[0];
            data.pixels[i * 4 + 2] = image.channels == 3 ? pixel[2] : pixel[0];
            data.pixels[i * 4 + 3] = image.channels == 2 ? pixel[1] : std::byte{255};
        }
    }
    return data;
}

} // namespace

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
            data->material = GltfUtil::getMaterialInfo(*model, primitive);
            if (const auto& texture = data->material.baseColorTexture) {
                const auto uv = GltfUtil::getTexcoords(*model, primitive, texture->setIndex);
                const auto* image = GltfUtil::getBaseColorTextureImage(*model, primitive);
                if (image && uv.size() == positions.size()) {
                    data->baseColor = prepareTexture(*image, *_pContext->getLogger());
                    if (!data->baseColor.pixels.empty()) {
                        data->texcoords.resize(uv.size());
                        uv.fill(data->texcoords);
                    }
                } else {
                    _pContext->getLogger()->warn("Skipping base color texture with missing image or UVs");
                }
            }
            const auto colors = GltfUtil::getVertexColors(*model, primitive, 0);
            if (colors.size() == positions.size()) {
                data->colors.resize(colors.size());
                colors.fill(data->colors, 1);
            }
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
            auto& mesh = tile->meshes.emplace_back(loading.gltfLocalToEcefTransform, std::move(data));
            for (auto set : GltfUtil::getRasterOverlayTexcoordSetIndexes(*model, primitive)) {
                const auto uv = GltfUtil::getRasterOverlayTexcoords(*model, primitive, set);
                if (uv.size() != positions.size()) {
                    _pContext->getLogger()->warn("Skipping raster UV set {} with mismatched vertex count", set);
                    continue;
                }
                mesh.rasterOverlayTexcoordSetIndices.push_back(set);
                uv.fill(mesh.pending->rasterTexcoords.emplace_back(uv.size()));
            }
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

    int imageryCount = 0;
    int clippingCount = 0;

    for (const auto& path : _pTileset->getRasterOverlayPaths()) {
        const auto* overlay = _pContext->getAssetRegistry().getRasterOverlay(path);
        auto& attachment = loaded->overlays.emplace_back();
        attachment.info = GltfUtil::getDefaultTextureInfo();
        attachment.clipping = overlay && overlay->getOverlayRenderMethod() == OverlayRenderMethod::CLIPPING;
        auto& count = attachment.clipping ? clippingCount : imageryCount;
        if (++count == MAX_RASTER_OVERLAY_COUNT + 1) {
            _pContext->getLogger()->warn(
                "Ignoring {} overlays beyond the MDL limit of {}",
                attachment.clipping ? "clipping" : "imagery",
                MAX_RASTER_OVERLAY_COUNT);
        }
    }

    loaded->displayColor = glm::fvec4(_pTileset->getDisplayColor(), _pTileset->getDisplayOpacity());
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
    CesiumImage::ImageAsset& image,
    [[maybe_unused]] const std::any& rendererOptions) {
    auto data = prepareTexture(image, *_pContext->getLogger());
    return data.pixels.empty() ? nullptr : new OvstageRaster{std::move(data)};
}

void* OvstagePrepareRenderResources::prepareRasterInMainThread(
    [[maybe_unused]] CesiumRasterOverlays::RasterOverlayTile& rasterTile,
    void* pLoadThreadResult) {
    std::unique_ptr<OvstageRaster> loaded(static_cast<OvstageRaster*>(pLoadThreadResult));
    if (!loaded || !tilesetExists()) {
        return nullptr;
    }
    auto handle = std::make_unique<OvstageRasterHandle>(std::move(loaded));
    _pSubsystem->registerRaster(*handle);
    return handle.release();
}

void OvstagePrepareRenderResources::freeRaster(
    [[maybe_unused]] const CesiumRasterOverlays::RasterOverlayTile& rasterTile,
    void* pLoadThreadResult,
    void* pMainThreadResult) noexcept {
    delete static_cast<OvstageRaster*>(pLoadThreadResult);
    auto* handle = static_cast<OvstageRasterHandle*>(pMainThreadResult);
    if (handle) {
        (*handle)->removed = true;
        delete handle;
    }
}

void OvstagePrepareRenderResources::attachRasterInMainThread(
    const Cesium3DTilesSelection::Tile& tile,
    int32_t overlayTextureCoordinateID,
    const CesiumRasterOverlays::RasterOverlayTile& rasterTile,
    void* pMainThreadRendererResources,
    const glm::dvec2& translation,
    const glm::dvec2& scale) {
    const auto* content = tile.getContent().getRenderContent();
    auto* handle = content ? static_cast<OvstageTileHandle*>(content->getRenderResources()) : nullptr;
    if (!handle || !pMainThreadRendererResources || !tilesetExists() || overlayTextureCoordinateID < 0) {
        return;
    }
    const auto path = _pTileset->getRasterOverlayPathIfExists(rasterTile.getOverlay());
    const auto& paths = _pTileset->getRasterOverlayPaths();
    const auto it = std::find(paths.begin(), paths.end(), path);
    const auto* overlay = _pContext->getAssetRegistry().getRasterOverlay(path);
    if (!overlay || it == paths.end()) {
        return;
    }
    const auto index = static_cast<size_t>(it - paths.begin());
    if (index >= (*handle)->overlays.size()) {
        _pContext->getLogger()->warn("Skipping raster attachment for an obsolete tileset overlay index {}", index);
        return;
    }
    auto& attachment = (*handle)->overlays[index];
    attachment.raster = *static_cast<OvstageRasterHandle*>(pMainThreadRendererResources);
    attachment.alpha = static_cast<float>(glm::clamp(overlay->getAlpha(), 0.0, 1.0));
    attachment.info = {
        translation,
        0.0,
        scale,
        static_cast<uint64_t>(overlayTextureCoordinateID),
        CesiumGltf::Sampler::WrapS::CLAMP_TO_EDGE,
        CesiumGltf::Sampler::WrapT::CLAMP_TO_EDGE,
        false,
        {}};
    (*handle)->materialDirty = true;
}

void OvstagePrepareRenderResources::detachRasterInMainThread(
    const Cesium3DTilesSelection::Tile& tile,
    [[maybe_unused]] int32_t overlayTextureCoordinateID,
    [[maybe_unused]] const CesiumRasterOverlays::RasterOverlayTile& rasterTile,
    void* pMainThreadRendererResources) noexcept {
    const auto* content = tile.getContent().getRenderContent();
    auto* handle = content ? static_cast<OvstageTileHandle*>(content->getRenderResources()) : nullptr;
    if (!handle || !pMainThreadRendererResources) {
        return;
    }
    for (auto& attachment : (*handle)->overlays) {
        if (attachment.raster == *static_cast<OvstageRasterHandle*>(pMainThreadRendererResources)) {
            attachment.raster.reset();
            (*handle)->materialDirty = true;
        }
    }
}

} // namespace cesium::omniverse
