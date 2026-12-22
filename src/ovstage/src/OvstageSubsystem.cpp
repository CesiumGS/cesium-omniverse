#include "cesium/omniverse/OvstageSubsystem.h"

#include "cesium/omniverse/BasicLogger.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/DebugSettings.h"
#include "cesium/omniverse/OvstagePrepareRenderResources.h"
#include "cesium/omniverse/OvstageTile.h"
#include "cesium/omniverse/OvstageUtil.h"
#include "cesium/omniverse/RasterOverlaysInfo.h"
#include "cesium/omniverse/SubsystemStatistics.h"

#include <Cesium3DTilesSelection/Tile.h>
#include <Cesium3DTilesSelection/Tileset.h>
#include <ovx/path_dictionary/path_dictionary.h>
#include <ovx/path_dictionary/path_dictionary_utils.h>

#include <algorithm>
#include <array>
#include <vector>

namespace cesium::omniverse {
namespace {

// Keep tensor descriptors and their shape pointers stable until the batch completes.
struct AttributeWrites {
    static constexpr size_t capacity = std::max<size_t>(22, 7 + MAX_RASTER_OVERLAY_COUNT);
    std::array<ovstage_attribute_write_t, capacity> writes{};
    std::array<DLTensor, capacity> tensors{};
    std::array<int64_t, capacity> sizes{};
    int64_t stride = 1;
    size_t count = 0;

    void submit(ovstage_instance_t* stage, const OvstagePrim& prim, int64_t ordinal, bool create) {
        const auto mode = create ? OVSTAGE_PRIM_MODE_INSERT : OVSTAGE_PRIM_MODE_UPSERT;
        OvstageUtil::wait(
            stage, ovstage_write_attributes(stage, prim.query, writes.data(), count, ordinal, mode), "write prim");
    }

    void
    add(std::string_view name,
        void* data,
        DLDataType type,
        ovstage_attribute_semantic_t semantic,
        size_t arraySize = 0) {
        auto& tensor = tensors.at(count);
        sizes[count] = arraySize ? static_cast<int64_t>(arraySize) : 1;
        tensor.data = data;
        tensor.device = {kDLCPU, 0};
        tensor.ndim = 1;
        tensor.dtype = type;
        tensor.shape = &sizes[count];
        tensor.strides = &stride;
        auto& write = writes[count++];
        write.attribute.string = OvstageUtil::view(name);
        write.data.tensors = &tensor;
        write.data.tensor_count = 1;
        write.data.semantic = semantic;
        write.data.is_array = arraySize != 0;
    }
};

struct MeshTokens {
    enum Value : uint8_t {
        Mesh,
        None,
        Inherited,
        Invisible,
        Vertex,
        Material,
        Shader,
        NodeDef,
        SourceAsset,
        Mdl,
        Identifier,
        Out,
        Texture,
        Dim2d,
        Rgba,
        Srgb,
        Lookup,
        RasterLookup,
        Imagery,
        Clipping,
        Count
    };
    ovx_token_t values[Count]{};
    ovx_token_t ancestors[8]{};
    ovx_token_t schemas[3]{};

    ovx_token_t materialAncestors[4]{};
    ovx_token_t mdlAsset[2]{};

    MeshTokens(path_dictionary_instance_t* dict, std::string_view mdlPath) {
        const ovx_string_t names[] = {
            OvstageUtil::view("Mesh"),
            OvstageUtil::view("none"),
            OvstageUtil::view("inherited"),
            OvstageUtil::view("invisible"),
            OvstageUtil::view("vertex"),
            OvstageUtil::view("Material"),
            OvstageUtil::view("Shader"),
            OvstageUtil::view("NodeDefAPI"),
            OvstageUtil::view("sourceAsset"),
            OvstageUtil::view(mdlPath),
            OvstageUtil::view("cesium_internal_material"),
            OvstageUtil::view("outputs:out"),
            OvstageUtil::view("OmniRuntimeTexture"),
            OvstageUtil::view("2d"),
            OvstageUtil::view("rgba8unorm"),
            OvstageUtil::view("sRGB"),
            OvstageUtil::view("cesium_internal_texture_lookup"),
            OvstageUtil::view("cesium_internal_raster_overlay_lookup"),
            OvstageUtil::view("cesium_internal_raster_overlay_resolver"),
            OvstageUtil::view("cesium_internal_clipping_raster_overlay_resolver")};
        static_assert(std::size(names) == Count);
        const ovx_string_t materialTypes[] = {
            OvstageUtil::view("NodeGraph"),
            OvstageUtil::view("SchemaBase"),
            OvstageUtil::view("TfType::_Root"),
            OvstageUtil::view("Typed")};
        OvstageUtil::check(
            dict,
            path_dictionary_create_tokens_from_strings(
                dict, materialTypes, std::size(materialTypes), materialAncestors));
        const ovx_string_t types[] = {
            OvstageUtil::view("Boundable"),
            OvstageUtil::view("Gprim"),
            OvstageUtil::view("Imageable"),
            OvstageUtil::view("PointBased"),
            OvstageUtil::view("SchemaBase"),
            OvstageUtil::view("TfType::_Root"),
            OvstageUtil::view("Typed"),
            OvstageUtil::view("Xformable")};
        const ovx_string_t apis[] = {
            OvstageUtil::view("MaterialBindingAPI"),
            OvstageUtil::view("MeshSubdivision"),
            OvstageUtil::view("PrimvarsAPI")};
        OvstageUtil::check(dict, path_dictionary_create_tokens_from_strings(dict, names, std::size(names), values));
        mdlAsset[0] = mdlAsset[1] = values[Mdl];
        OvstageUtil::check(dict, path_dictionary_create_tokens_from_strings(dict, types, std::size(types), ancestors));
        OvstageUtil::check(dict, path_dictionary_create_tokens_from_strings(dict, apis, std::size(apis), schemas));
    }
};

void registerPrim(ovstage_instance_t* stage, OvstagePrim& prim, std::string_view path) {
    auto* dict = ovstage_get_path_dictionary(stage);
    const auto name = OvstageUtil::view(path);
    OvstageUtil::check(dict, path_dictionary_create_paths_from_strings(dict, &name, 1, &prim.path));
    OvstageUtil::check(dict, path_dictionary_create_path_list_from_paths(dict, &prim.path, 1, &prim.paths));
    OvstageUtil::check(ovstage_query_from_path_list(stage, prim.paths, &prim.query), "create prim query");
}

void deletePrim(ovstage_instance_t* stage, const OvstagePrim& prim, int64_t ordinal) {
    OvstageUtil::wait(stage, ovstage_delete_attributes(stage, prim.query, nullptr, 0, ordinal), "delete prim");
    OvstageUtil::wait(stage, ovstage_release_query(stage, prim.query), "release prim query");
    auto* dict = ovstage_get_path_dictionary(stage);
    OvstageUtil::check(dict, path_dictionary_release_path_list_reference(dict, prim.paths));
}

void addShader(AttributeWrites& shader, MeshTokens& tokens, MeshTokens::Value identifier) {
    auto* values = tokens.values;
    shader.add("usd-prim-type", &values[MeshTokens::Shader], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE);
    // Shader shares Material's ancestry except for NodeGraph.
    shader.add("usd-ancestor-types", tokens.materialAncestors + 1, {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE, 3);
    shader.add("usd-schemas", &values[MeshTokens::NodeDef], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE, 1);
    shader.add(
        "info:implementationSource", &values[MeshTokens::SourceAsset], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
    shader.add("info:mdl:sourceAsset", tokens.mdlAsset, {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_ASSET_PATH_ID);
    shader.add("info:mdl:sourceAsset:subIdentifier", &values[identifier], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
}

ovx_token_t writeTexture(
    ovstage_instance_t* stage,
    const OvstagePrim& prim,
    OvstageTextureData& data,
    int64_t ordinal,
    MeshTokens& tokens) {
    auto uri = fmt::format("dynamic://cesium_{}", prim.path.raw_id);
    const auto uriView = OvstageUtil::view(uri);
    auto* dict = ovstage_get_path_dictionary(stage);
    ovx_token_t token{};
    OvstageUtil::check(dict, path_dictionary_create_tokens_from_strings(dict, &uriView, 1, &token));
    AttributeWrites texture;
    texture.add("usd-prim-type", &tokens.values[MeshTokens::Texture], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE);
    texture.add("texture:uri", uri.data(), {kDLUInt, 8, 1}, OVSTAGE_SEMANTIC_STRING, uri.size());
    texture.add("texture:dimension", &tokens.values[MeshTokens::Dim2d], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
    texture.add("texture:extent", &data.dimensions, {kDLInt, 32, 3}, OVSTAGE_SEMANTIC_NONE);
    texture.add("texture:format", &tokens.values[MeshTokens::Rgba], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
    texture.add("texture:colorSpace", &tokens.values[MeshTokens::Srgb], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
    texture.add("texture:data", data.pixels.data(), {kDLUInt, 8, 1}, OVSTAGE_SEMANTIC_NONE, data.pixels.size());
    texture.submit(stage, prim, ordinal, true);
    return token;
}

void writeLookup(
    ovstage_instance_t* stage,
    const OvstagePrim& prim,
    ovx_token_t uri,
    const TextureInfo& info,
    int32_t index,
    int64_t ordinal,
    MeshTokens& tokens,
    bool create,
    std::optional<float> alpha = {}) {
    AttributeWrites shader;
    if (create) {
        addShader(shader, tokens, alpha ? MeshTokens::RasterLookup : MeshTokens::Lookup);
    }
    if (alpha) {
        shader.add("inputs:alpha", &*alpha, {kDLFloat, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    }
    ovx_token_t asset[] = {uri, {}};
    auto offset = glm::fvec2(info.offset);
    auto scale = glm::fvec2(info.scale);
    if (!info.flipVertical) {
        offset.y = 1.0f - offset.y - scale.y;
    }
    auto rotation = static_cast<float>(info.rotation);
    auto wrapS = info.wrapS;
    auto wrapT = info.wrapT;
    shader.add("inputs:texture", asset, {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_ASSET_PATH_ID);
    shader.add("inputs:tex_coord_index", &index, {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:tex_coord_offset", &offset, {kDLFloat, 32, 2}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:tex_coord_rotation", &rotation, {kDLFloat, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:tex_coord_scale", &scale, {kDLFloat, 32, 2}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:wrap_s", &wrapS, {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:wrap_t", &wrapT, {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.submit(stage, prim, ordinal, create);
}

void writeResolver(
    ovstage_instance_t* stage,
    OvstageMesh& mesh,
    const OvstageTile& tile,
    bool clipping,
    int64_t ordinal,
    MeshTokens& tokens) {
    auto& resolver = clipping ? mesh.clipping : mesh.imagery;
    const bool create = resolver.path == OVX_INVALID_PRIMPATH;
    int32_t count = 0;
    std::array<std::string, MAX_RASTER_OVERLAY_COUNT> names;
    std::array<std::array<uint64_t, 2>, MAX_RASTER_OVERLAY_COUNT> connections{};
    AttributeWrites writes;
    for (size_t i = 0; i < tile.overlays.size(); ++i) {
        const auto& overlay = tile.overlays[i];
        if (overlay.clipping != clipping) {
            continue;
        }
        if (count == MAX_RASTER_OVERLAY_COUNT) {
            break;
        }
        const auto slot = count++;
        auto& lookup = mesh.rasterLookups[i];
        auto& name = names[size_t(slot)];
        name = fmt::format("inputs:raster_overlay_{}", slot);
        const auto& setIndices = mesh.rasterOverlayTexcoordSetIndices;
        const auto set = std::find(setIndices.begin(), setIndices.end(), overlay.info.setIndex);
        if (create) {
            registerPrim(stage, lookup, fmt::format("/CesiumRuntimeOverlay_{}_{}", mesh.material.path.raw_id, i));
            connections[size_t(slot)] = {{lookup.path.raw_id, tokens.values[MeshTokens::Out].raw_id}};
            writes.add(name, connections[size_t(slot)].data(), {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_CONNECTION_PATH_ID);
        }
        if (overlay.raster && set != setIndices.end()) {
            const auto uvIndex = mesh.rasterOverlayTexcoordOffset + static_cast<int32_t>(set - setIndices.begin());
            writeLookup(
                stage, lookup, overlay.raster->uri, overlay.info, uvIndex, ordinal, tokens, create, overlay.alpha);
        } else {
            // RTX retains disconnected inputs. Keep the graph stable and clear the asset on detach.
            writeLookup(stage, lookup, ovx_token_t{}, overlay.info, 0, ordinal, tokens, create, 0.0f);
        }
    }
    if (!create || !count) {
        return;
    }
    registerPrim(
        stage,
        resolver,
        fmt::format("/CesiumRuntime{}_{}", clipping ? "Clipping" : "Imagery", mesh.material.path.raw_id));
    addShader(writes, tokens, clipping ? MeshTokens::Clipping : MeshTokens::Imagery);
    writes.add("inputs:raster_overlay_count", &count, {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    writes.submit(stage, resolver, ordinal, true);
}

void writeOverlays(
    ovstage_instance_t* stage,
    OvstageMesh& mesh,
    const OvstageTile& tile,
    int64_t ordinal,
    MeshTokens& tokens) {
    if (mesh.rasterOverlayTexcoordSetIndices.empty() || tile.overlays.empty()) {
        return;
    }
    mesh.rasterLookups.resize(tile.overlays.size());
    writeResolver(stage, mesh, tile, false, ordinal, tokens);
    writeResolver(stage, mesh, tile, true, ordinal, tokens);
}

void writeMaterial(
    ovstage_instance_t* stage,
    OvstageMesh& mesh,
    glm::fvec4 tileColor,
    int64_t ordinal,
    MeshTokens& tokens) {
    const auto& info = mesh.pending->material;
    auto baseColor = glm::fvec3(info.baseColorFactor);
    auto emissive = glm::fvec3(info.emissiveFactor);
    auto metallic = static_cast<float>(info.metallicFactor);
    auto roughness = static_cast<float>(info.roughnessFactor);
    auto alpha = static_cast<float>(info.baseAlpha);
    auto cutoff = static_cast<float>(info.alphaCutoff);
    mesh.alphaMode = mesh.clipping.path != OVX_INVALID_PRIMPATH && info.alphaMode != AlphaMode::BLEND ? AlphaMode::MASK
                                                                                                      : info.alphaMode;
    auto mode = static_cast<int32_t>(tileColor.w < 1.0f ? AlphaMode::BLEND : mesh.alphaMode);
    auto* values = tokens.values;

    AttributeWrites shader;
    addShader(shader, tokens, MeshTokens::Identifier);
    uint64_t imagery[] = {mesh.imagery.path.raw_id, values[MeshTokens::Out].raw_id};
    uint64_t clipping[] = {mesh.clipping.path.raw_id, values[MeshTokens::Out].raw_id};
    if (mesh.imagery.path != OVX_INVALID_PRIMPATH) {
        shader.add("inputs:raster_overlay", imagery, {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_CONNECTION_PATH_ID);
    }
    if (mesh.clipping.path != OVX_INVALID_PRIMPATH) {
        shader.add("inputs:alpha_clip", clipping, {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_CONNECTION_PATH_ID);
    }
    uint64_t lookup[] = {mesh.baseColorLookup.path.raw_id, values[MeshTokens::Out].raw_id};
    if (mesh.baseColorLookup.path != OVX_INVALID_PRIMPATH) {
        shader.add("inputs:base_color_texture", lookup, {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_CONNECTION_PATH_ID);
    }
    shader.add("inputs:base_color_factor", &baseColor, {kDLFloat, 32, 3}, OVSTAGE_SEMANTIC_COLOR);
    shader.add("inputs:emissive_factor", &emissive, {kDLFloat, 32, 3}, OVSTAGE_SEMANTIC_COLOR);
    shader.add("inputs:metallic_factor", &metallic, {kDLFloat, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:roughness_factor", &roughness, {kDLFloat, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:base_alpha", &alpha, {kDLFloat, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:alpha_cutoff", &cutoff, {kDLFloat, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:alpha_mode", &mode, {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    shader.add("inputs:tile_color", &tileColor, {kDLFloat, 32, 4}, OVSTAGE_SEMANTIC_NONE);
    shader.submit(stage, mesh.shader, ordinal, true);

    AttributeWrites material;
    uint64_t surface[] = {mesh.shader.path.raw_id, values[MeshTokens::Out].raw_id};
    material.add("usd-prim-type", &values[MeshTokens::Material], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE);
    material.add("usd-ancestor-types", tokens.materialAncestors, {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE, 4);
    material.add("outputs:mdl:surface", surface, {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_CONNECTION_PATH_ID);
    material.submit(stage, mesh.material, ordinal, true);
}

void writeMesh(
    ovstage_instance_t* stage,
    OvstageMesh& mesh,
    const OvstageTile& tile,
    int64_t ordinal,
    uint64_t& nextId,
    MeshTokens& tokens) {
    static_assert(sizeof(glm::fvec3) == 3 * sizeof(float));
    static_assert(sizeof(glm::dvec3) == 3 * sizeof(double));
    static_assert(sizeof(glm::dmat4) == 16 * sizeof(double));
    // Collect attributes to write
    AttributeWrites batch;
    auto transform = tile.ecefToWorld * mesh.localToEcef;
    bool reset = true;
    bool visible = tile.visible;

    //----------------------------------------------------------------------
    // Set attributes that change at runtime
    //----------------------------------------------------------------------
    batch.add("omni:xform", &transform, {kDLFloat, 64, 16}, OVSTAGE_SEMANTIC_MATRIX);
    auto& visibility = tokens.values[tile.visible ? MeshTokens::Inherited : MeshTokens::Invisible];
    batch.add("visibility", &visibility, {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
    // Ovstage does not automatically update _worldVisibility, so set it manually here
    batch.add("_worldVisibility", &visible, {kDLBool, 8, 1}, OVSTAGE_SEMANTIC_NONE);

    if (mesh.pending) {
        //----------------------------------------------------------------------
        // Set attributes on initial load
        //----------------------------------------------------------------------
        auto& data = *mesh.pending;
        mesh.rasterOverlayTexcoordOffset = data.texcoords.empty() ? 0 : 1;
        const auto id = nextId++;
        registerPrim(stage, mesh.geometry, fmt::format("/CesiumRuntimeMesh_{}", id));
        registerPrim(stage, mesh.material, fmt::format("/CesiumRuntimeMaterial_{}", id));
        registerPrim(stage, mesh.shader, fmt::format("/CesiumRuntimeMaterial_{}/Shader", id));
        if (!data.baseColor.pixels.empty()) {
            registerPrim(stage, mesh.baseColorTexture, fmt::format("/CesiumRuntimeTexture_{}", id));
            registerPrim(stage, mesh.baseColorLookup, fmt::format("/CesiumRuntimeMaterial_{}/BaseColor", id));
            const auto uri = writeTexture(stage, mesh.baseColorTexture, data.baseColor, ordinal, tokens);
            writeLookup(stage, mesh.baseColorLookup, uri, *data.material.baseColorTexture, 0, ordinal, tokens, true);
        }
        writeOverlays(stage, mesh, tile, ordinal, tokens);
        writeMaterial(stage, mesh, tile.displayColor, ordinal, tokens);
        batch.add("material:binding", &mesh.material.path, {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_RELATIONSHIP_PATH_ID, 1);
        batch.add("doubleSided", &data.material.doubleSided, {kDLBool, 8, 1}, OVSTAGE_SEMANTIC_NONE);

        // Add prim and schema related attributes
        batch.add("usd-prim-type", &tokens.values[MeshTokens::Mesh], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE);
        batch.add(
            "usd-ancestor-types",
            tokens.ancestors,
            {kDLUInt, 64, 1},
            OVSTAGE_SEMANTIC_NONE,
            std::size(tokens.ancestors));
        const bool primvars = !data.normals.empty() || !data.texcoords.empty() || !data.colors.empty() ||
                              !mesh.rasterOverlayTexcoordSetIndices.empty();
        batch.add("usd-schemas", tokens.schemas, {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE, primvars ? 3 : 2);

        // Ovstage updates these automatically as long as they exist
        batch.add("omni:fabric:worldMatrix", &transform, {kDLFloat, 64, 16}, OVSTAGE_SEMANTIC_MATRIX);
        batch.add("_worldExtent", data.extent.data(), {kDLFloat, 64, 6}, OVSTAGE_SEMANTIC_NONE);

        // Add more omni attributes
        batch.add("omni:resetXformStack", &reset, {kDLBool, 8, 1}, OVSTAGE_SEMANTIC_NONE);

        // Add mesh attributes
        batch.add("subdivisionScheme", &tokens.values[MeshTokens::None], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
        batch.add("points", data.points.data(), {kDLFloat, 32, 3}, OVSTAGE_SEMANTIC_POINT, data.points.size());
        batch.add("faceVertexCounts", data.counts.data(), {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE, data.counts.size());
        batch.add(
            "faceVertexIndices", data.indices.data(), {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE, data.indices.size());
        batch.add("extent", data.extent.data(), {kDLFloat, 64, 6}, OVSTAGE_SEMANTIC_NONE);

        if (!data.texcoords.empty()) {
            batch.add(
                "primvars:st",
                data.texcoords.data(),
                {kDLFloat, 32, 2},
                OVSTAGE_SEMANTIC_TEXTURE_COORDINATE,
                data.texcoords.size());
            batch.add(
                "primvars:st:interpolation",
                &tokens.values[MeshTokens::Vertex],
                {kDLUInt, 64, 1},
                OVSTAGE_SEMANTIC_TOKEN_ID);
        }
        if (!data.colors.empty()) {
            batch.add(
                "primvars:COLOR_0", data.colors.data(), {kDLFloat, 32, 4}, OVSTAGE_SEMANTIC_COLOR, data.colors.size());
            batch.add(
                "primvars:COLOR_0:interpolation",
                &tokens.values[MeshTokens::Vertex],
                {kDLUInt, 64, 1},
                OVSTAGE_SEMANTIC_TOKEN_ID);
        }
        if (!data.normals.empty()) {
            batch.add(
                "normals:interpolation",
                &tokens.values[MeshTokens::Vertex],
                {kDLUInt, 64, 1},
                OVSTAGE_SEMANTIC_TOKEN_ID);
            batch.add("normals", data.normals.data(), {kDLFloat, 32, 3}, OVSTAGE_SEMANTIC_NORMAL, data.normals.size());
        }
    }

    batch.submit(stage, mesh.geometry, ordinal, mesh.pending != nullptr);

    if (mesh.pending) {
        auto index = mesh.rasterOverlayTexcoordOffset;
        for (auto& coords : mesh.pending->rasterTexcoords) {
            const auto name = index == 0 ? "primvars:st" : fmt::format("primvars:st_{}", index);
            const auto interpolation = name + ":interpolation";
            AttributeWrites uv;
            uv.add(name, coords.data(), {kDLFloat, 32, 2}, OVSTAGE_SEMANTIC_TEXTURE_COORDINATE, coords.size());
            uv.add(interpolation, &tokens.values[MeshTokens::Vertex], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
            uv.submit(stage, mesh.geometry, ordinal, false);
            ++index;
        }
    }

    // Clear CPU mesh data
    mesh.pending.reset();
}

template <typename Callback> void forEachTile(const Cesium3DTilesSelection::Tileset& tileset, Callback callback) {
    tileset.forEachLoadedTile([&](const Cesium3DTilesSelection::Tile& tile) {
        const auto* content = tile.getContent().getRenderContent();
        if (content && tile.getState() == Cesium3DTilesSelection::TileLoadState::Done) {
            if (auto* handle = static_cast<OvstageTileHandle*>(content->getRenderResources())) {
                callback(**handle);
            }
        }
    });
}

} // namespace

OvstageSubsystem::OvstageSubsystem(Context* pContext, const std::filesystem::path& cesiumMdlPath)
    : _pContext(pContext)
    , _pLogger(std::make_shared<BasicLogger>())
    , _cesiumMdlPath(cesiumMdlPath.generic_string()) {}

void OvstageSubsystem::clear() {
    for (auto& raster : _rasters) {
        raster->removed = true;
    }
    for (auto& tile : _tiles) {
        tile->removed = true;
    }
}

void OvstageSubsystem::registerTile(const OvstageTileHandle& tile) {
    _tiles.push_back(tile);
}

void OvstageSubsystem::registerRaster(const OvstageRasterHandle& raster) {
    _rasters.push_back(raster);
}

void OvstageSubsystem::flush(ovstage_instance_t* stage, int64_t ordinal) {
    MeshTokens tokens(ovstage_get_path_dictionary(stage), _cesiumMdlPath);
    for (auto& raster : _rasters) {
        if (!raster->removed && !raster->pending.pixels.empty()) {
            registerPrim(stage, raster->texture, fmt::format("/CesiumRuntimeRaster_{}", _nextRasterId++));
            raster->uri = writeTexture(stage, raster->texture, raster->pending, ordinal, tokens);
            raster->pending = {};
        }
    }
    std::erase_if(_tiles, [&](const OvstageTileHandle& tile) {
        if (tile->removed) {
            for (auto& mesh : tile->meshes) {
                if (!mesh.pending) {
                    deletePrim(stage, mesh.geometry, ordinal);
                    deletePrim(stage, mesh.shader, ordinal);
                    for (auto* resolver : {&mesh.imagery, &mesh.clipping}) {
                        if (resolver->path != OVX_INVALID_PRIMPATH) {
                            deletePrim(stage, *resolver, ordinal);
                        }
                    }
                    for (auto& lookup : mesh.rasterLookups) {
                        if (lookup.path != OVX_INVALID_PRIMPATH) {
                            deletePrim(stage, lookup, ordinal);
                        }
                    }
                    if (mesh.baseColorLookup.path != OVX_INVALID_PRIMPATH) {
                        deletePrim(stage, mesh.baseColorLookup, ordinal);
                        deletePrim(stage, mesh.baseColorTexture, ordinal);
                    }
                    deletePrim(stage, mesh.material, ordinal);
                }
            }
            return true;
        }
        if (tile->dirty || tile->materialDirty) {
            for (auto& mesh : tile->meshes) {
                if (tile->materialDirty && !mesh.pending) {
                    writeOverlays(stage, mesh, *tile, ordinal, tokens);
                    AttributeWrites shader;
                    auto mode = static_cast<int32_t>(tile->displayColor.w < 1.0f ? AlphaMode::BLEND : mesh.alphaMode);
                    shader.add("inputs:alpha_mode", &mode, {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE);
                    shader.add("inputs:tile_color", &tile->displayColor, {kDLFloat, 32, 4}, OVSTAGE_SEMANTIC_NONE);
                    shader.submit(stage, mesh.shader, ordinal, false);
                }
                if (tile->dirty) {
                    writeMesh(stage, mesh, *tile, ordinal, _nextMeshId, tokens);
                }
            }
            tile->dirty = false;
            tile->materialDirty = false;
        }
        return false;
    });
    std::erase_if(_rasters, [&](const OvstageRasterHandle& raster) {
        if (!raster->removed) {
            return false;
        }
        if (raster->texture.path != OVX_INVALID_PRIMPATH) {
            deletePrim(stage, raster->texture, ordinal);
        }
        return true;
    });
}

void OvstageSubsystem::applyDebugSettings(const DebugSettings& debugSettings) {
    // TODO
    (void)debugSettings;
}

void OvstageSubsystem::releaseStage() {
    // TODO
}

void OvstageSubsystem::acquireStage(int64_t usdStageId) {
    // TODO
    (void)usdStageId;
}

SubsystemStatistics OvstageSubsystem::getStatistics() const {
    // TODO
    return {};
}

void OvstageSubsystem::setTilesetTransform(int64_t tilesetId, const glm::dmat4& ecefToPrimWorldTransform) {
    for (auto& tile : _tiles) {
        if (tile->tilesetId == tilesetId) {
            tile->ecefToWorld = ecefToPrimWorldTransform;
            tile->dirty = true;
        }
    }
}

std::string OvstageSubsystem::printStage() const {
    // TODO
    return "";
}

std::shared_ptr<SubsystemPrepareRendererResources>
OvstageSubsystem::createPrepareRendererResources(CesiumTileset* pTileset) {
    return std::make_shared<OvstagePrepareRenderResources>(_pContext, this, pTileset);
}

bool OvstageSubsystem::materialHasCesiumNodes(const std::string& materialPath) const {
    // TODO
    (void)materialPath;
    return false;
}

bool OvstageSubsystem::isShaderConnectedToMaterial(const std::string& materialPath, const std::string& shaderPath)
    const {
    // TODO
    (void)materialPath;
    (void)shaderPath;
    return false;
}

void OvstageSubsystem::updateShaderInput(
    const std::string& materialPath,
    const std::string& shaderPath,
    const std::string& property) const {
    // TODO
    (void)materialPath;
    (void)shaderPath;
    (void)property;
}

void OvstageSubsystem::updateRasterOverlayAlpha(
    const Cesium3DTilesSelection::Tileset& tileset,
    uint64_t rasterOverlayIndex,
    double alpha) const {
    forEachTile(tileset, [&](OvstageTile& tile) {
        if (rasterOverlayIndex < tile.overlays.size()) {
            tile.overlays[rasterOverlayIndex].alpha = static_cast<float>(glm::clamp(alpha, 0.0, 1.0));
            tile.materialDirty = true;
        }
    });
}

void OvstageSubsystem::updateDisplayColorAndOpacity(
    const Cesium3DTilesSelection::Tileset& tileset,
    const glm::dvec3& displayColor,
    double displayOpacity) const {
    forEachTile(tileset, [&](OvstageTile& tile) {
        tile.displayColor = glm::fvec4(displayColor, displayOpacity);
        tile.materialDirty = true;
    });
}

void OvstageSubsystem::updateShaderInput(
    const Cesium3DTilesSelection::Tileset& tileset,
    const std::string& shaderPath,
    const std::string& attributeName) const {
    // TODO
    (void)tileset;
    (void)shaderPath;
    (void)attributeName;
}

void OvstageSubsystem::setContentVisiblity(void* pRenderResources, bool visible) const {
    auto& tile = **static_cast<OvstageTileHandle*>(pRenderResources);
    if (tile.visible != visible) {
        tile.visible = visible;
        tile.dirty = true;
    }
}

uint64_t OvstageSubsystem::getMaxCacheItems() const {
    // TODO: eventually may want to store this value in a settings file, see KitSettings::getMaxCacheItems
    return 4096;
}

bool OvstageSubsystem::supportsBlockCompressedTextures() const {
    return false;
}

void OvstageSubsystem::tilesetInvalidToken(
    const std::string& path,
    int64_t ionAssetId,
    const std::string& name,
    const std::string& errorMessage) const {
    // TODO
    (void)path;
    (void)ionAssetId;
    (void)name;
    (void)errorMessage;
}

void OvstageSubsystem::rasterOverlayInvalidToken(
    int64_t ionAssetId,
    const std::string& name,
    const std::string& errorMessage) const {
    // TODO
    (void)ionAssetId;
    (void)name;
    (void)errorMessage;
}

void OvstageSubsystem::tilesetLoaded(const std::string& path) const {
    // TODO
    (void)path;
}

std::vector<AccessToken> OvstageSubsystem::getAccessTokens() const {
    // TODO
    return {};
}

void OvstageSubsystem::setAccessToken(const AccessToken& accessToken) const {
    // TODO
    (void)accessToken;
}

void OvstageSubsystem::removeAccessToken(const std::string& ionApiUrl) const {
    // TODO
    (void)ionApiUrl;
}

void OvstageSubsystem::connectionUpdated() const {
    // TODO
}

void OvstageSubsystem::profileUpdated() const {
    // TODO
}

void OvstageSubsystem::assetsUpdated() const {
    // TODO
}

void OvstageSubsystem::tokensUpdated() const {
    // TODO
}

} // namespace cesium::omniverse
