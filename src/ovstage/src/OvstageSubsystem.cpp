#include "cesium/omniverse/OvstageSubsystem.h"

#include "cesium/omniverse/BasicLogger.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/DebugSettings.h"
#include "cesium/omniverse/OvstagePrepareRenderResources.h"
#include "cesium/omniverse/OvstageTile.h"
#include "cesium/omniverse/OvstageUtil.h"
#include "cesium/omniverse/SubsystemStatistics.h"

#include <Cesium3DTilesSelection/Tileset.h>
#include <ovx/path_dictionary/path_dictionary.h>
#include <ovx/path_dictionary/path_dictionary_utils.h>

#include <algorithm>
#include <array>

namespace cesium::omniverse {
namespace {

// Keep tensor descriptors and their shape pointers stable until the batch completes.
struct MeshWrites {
    static constexpr size_t capacity = 16;
    std::array<ovstage_attribute_write_t, capacity> writes{};
    std::array<DLTensor, capacity> tensors{};
    std::array<int64_t, capacity> sizes{};
    int64_t stride = 1;
    size_t count = 0;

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
    enum Value : uint8_t { Mesh, None, Inherited, Invisible, Vertex, Count };
    ovx_token_t values[Count]{};
    ovx_token_t ancestors[8]{};
    ovx_token_t schemas[3]{};

    explicit MeshTokens(path_dictionary_instance_t* dict) {
        const ovx_string_t names[] = {
            OvstageUtil::view("Mesh"),
            OvstageUtil::view("none"),
            OvstageUtil::view("inherited"),
            OvstageUtil::view("invisible"),
            OvstageUtil::view("vertex")};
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
        OvstageUtil::check(dict, path_dictionary_create_tokens_from_strings(dict, types, std::size(types), ancestors));
        OvstageUtil::check(dict, path_dictionary_create_tokens_from_strings(dict, apis, std::size(apis), schemas));
    }
};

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
    auto* dict = ovstage_get_path_dictionary(stage);

    // Collect attributes to write
    MeshWrites batch;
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
        const auto path = fmt::format("/CesiumRuntimeMesh_{}", nextId++);

        // Register path
        const auto pathView = OvstageUtil::view(path);
        OvstageUtil::check(dict, path_dictionary_create_path_list_from_strings(dict, &pathView, 1, &mesh.paths));
        OvstageUtil::check(ovstage_query_from_path_list(stage, mesh.paths, &mesh.query), "create mesh query");

        // Add prim and schema related attributes
        batch.add("usd-prim-type", &tokens.values[MeshTokens::Mesh], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE);
        batch.add(
            "usd-ancestor-types",
            tokens.ancestors,
            {kDLUInt, 64, 1},
            OVSTAGE_SEMANTIC_NONE,
            std::size(tokens.ancestors));
        batch.add("usd-schemas", tokens.schemas, {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE, data.normals.empty() ? 2 : 3);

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

        if (!data.normals.empty()) {
            batch.add(
                "normals:interpolation",
                &tokens.values[MeshTokens::Vertex],
                {kDLUInt, 64, 1},
                OVSTAGE_SEMANTIC_TOKEN_ID);
            batch.add("normals", data.normals.data(), {kDLFloat, 32, 3}, OVSTAGE_SEMANTIC_NORMAL, data.normals.size());
        }
    }

    const auto mode = mesh.pending ? OVSTAGE_PRIM_MODE_INSERT : OVSTAGE_PRIM_MODE_UPSERT;

    // Write attributes
    OvstageUtil::wait(
        stage,
        ovstage_write_attributes(stage, mesh.query, batch.writes.data(), batch.count, ordinal, mode),
        "write mesh");

    // Clear CPU mesh data
    mesh.pending.reset();
}

} // namespace

OvstageSubsystem::OvstageSubsystem(Context* pContext, const std::filesystem::path& cesiumMdlPath)
    : _pContext(pContext)
    , _pLogger(std::make_shared<BasicLogger>()) {
    // TODO
    (void)cesiumMdlPath;
}

void OvstageSubsystem::clear() {
    for (auto& tile : _tiles) {
        tile->removed = true;
    }
}

void OvstageSubsystem::registerTile(const OvstageTileHandle& tile) {
    _tiles.push_back(tile);
}

void OvstageSubsystem::flush(ovstage_instance_t* stage, int64_t ordinal) {
    MeshTokens tokens(ovstage_get_path_dictionary(stage));
    std::erase_if(_tiles, [&](const OvstageTileHandle& tile) {
        if (tile->removed) {
            auto* dict = ovstage_get_path_dictionary(stage);
            for (auto& mesh : tile->meshes) {
                if (!mesh.pending) {
                    OvstageUtil::wait(
                        stage, ovstage_delete_attributes(stage, mesh.query, nullptr, 0, ordinal), "delete mesh");
                    OvstageUtil::wait(stage, ovstage_release_query(stage, mesh.query), "release mesh query");
                    OvstageUtil::check(dict, path_dictionary_release_path_list_reference(dict, mesh.paths));
                }
            }
            return true;
        }
        if (tile->dirty) {
            for (auto& mesh : tile->meshes) {
                writeMesh(stage, mesh, *tile, ordinal, _nextMeshId, tokens);
            }
            tile->dirty = false;
        }
        return false;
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
    // TODO
    (void)tileset;
    (void)rasterOverlayIndex;
    (void)alpha;
}

void OvstageSubsystem::updateDisplayColorAndOpacity(
    const Cesium3DTilesSelection::Tileset& tileset,
    const glm::dvec3& displayColor,
    double displayOpacity) const {
    // TODO
    (void)tileset;
    (void)displayColor;
    (void)displayOpacity;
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
