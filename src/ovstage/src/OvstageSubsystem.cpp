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
#include <CesiumUtility/ScopeGuard.h>
#include <ovx/path_dictionary/path_dictionary.h>
#include <ovx/path_dictionary/path_dictionary_utils.h>

#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace cesium::omniverse {
namespace {

void createQuery(ovstage_instance_t* stage, OvstagePrim& prim, std::span<const ovx_primpath_t> paths) {
    auto* dict = ovstage_get_path_dictionary(stage);
    OvstageUtil::check(
        dict, path_dictionary_create_path_list_from_paths(dict, paths.data(), paths.size(), &prim.paths));
    const auto status = ovstage_query_from_path_list(stage, prim.paths, &prim.query);
    if (status != OVSTAGE_OK) {
        OvstageUtil::check(dict, path_dictionary_release_path_list_reference(dict, prim.paths));
        OvstageUtil::check(status, "create prim query");
    }
}

void releaseQuery(ovstage_instance_t* stage, const OvstagePrim& prim) {
    OvstageUtil::wait(stage, ovstage_release_query(stage, prim.query), "release prim query");
    auto* dict = ovstage_get_path_dictionary(stage);
    OvstageUtil::check(dict, path_dictionary_release_path_list_reference(dict, prim.paths));
}

void deletePrim(ovstage_instance_t* stage, const OvstagePrim& prim, int64_t ordinal) {
    OvstageUtil::wait(stage, ovstage_delete_attributes(stage, prim.query, nullptr, 0, ordinal), "delete prim");
    releaseQuery(stage, prim);
}

} // namespace

class OvstagePrimPool {
  public:
    OvstagePrimPool(std::string_view prefix, uint64_t initialCapacity, bool disabled)
        : _prefix(prefix)
        , _initialCapacity(std::max<uint64_t>(1, initialCapacity))
        , _disabled(disabled) {}

    void acquire(ovstage_instance_t* stage, OvstagePrim& prim, size_t layout = 0) {
        if (_disabled) {
            const auto name = fmt::format("/CesiumRuntime{}_{}", _prefix, _capacity++);
            auto* dict = ovstage_get_path_dictionary(stage);
            const auto path = OvstageUtil::view(name);
            OvstageUtil::check(dict, path_dictionary_create_paths_from_strings(dict, &path, 1, &prim.path));
            createQuery(stage, prim, {&prim.path, 1});
        } else {
            auto& slots = _layouts[layout];
            if (slots.free.empty()) {
                grow(stage, slots);
            }
            prim.path = slots.free.back();
            slots.free.pop_back();
            prim.pool = this;
            prim.layout = layout;
        }
    }

    void initialize(ovstage_instance_t* stage, int64_t ordinal, std::span<const ovstage_attribute_write_t> attributes);

    // A reused material graph often keeps the same connections and parameters.
    // Reauthoring even identical inputs makes RTX reprocess the material.
    bool inputsChanged(const OvstagePrim& prim, std::span<const ovstage_attribute_write_t> inputs) {
        std::vector<std::byte> values;
        for (const auto& input : inputs) {
            // Graph layouts have fixed-width inputs. Only immutable schema metadata is ragged.
            if (input.data.is_array) {
                continue;
            }
            const auto& tensor = *input.data.tensors;
            const auto* bytes = static_cast<const std::byte*>(tensor.data);
            values.insert(values.end(), bytes, bytes + size_t(tensor.dtype.lanes) * tensor.dtype.bits / 8);
        }
        auto& previous = _inputs[prim.path.raw_id];
        if (previous == values) {
            return false;
        }
        previous = std::move(values);
        return true;
    }

    void invalidateInputs(const OvstagePrim& prim) {
        _inputs.erase(prim.path.raw_id);
    }

    void release(const OvstagePrim& prim) {
        _layouts.at(prim.layout).free.push_back(prim.path);
    }

    void clear(ovstage_instance_t* stage, int64_t ordinal) {
        for (const auto& block : _blocks) {
            deletePrim(stage, block, ordinal);
        }
    }

  private:
    std::unordered_map<uint64_t, std::vector<std::byte>> _inputs;
    struct Layout {
        std::vector<ovx_primpath_t> free;
        size_t capacity = 0;
    };

    void grow(ovstage_instance_t* stage, Layout& slots) {
        const auto count = slots.capacity ? slots.capacity : _initialCapacity;
        if (count > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Ovstage pool block exceeds the maximum write count");
        }
        std::vector<std::string> names;
        std::vector<ovx_string_t> paths;
        names.reserve(count);
        paths.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            paths.push_back(
                OvstageUtil::view(names.emplace_back(fmt::format("/CesiumRuntime{}_{}", _prefix, _capacity + i))));
        }
        auto* dict = ovstage_get_path_dictionary(stage);
        slots.free.resize(count);
        OvstageUtil::check(
            dict, path_dictionary_create_paths_from_strings(dict, paths.data(), count, slots.free.data()));
        auto& block = _blocks.emplace_back();
        createQuery(stage, block, slots.free);
        _pending = slots.free;
        slots.capacity += count;
        _capacity += count;
    }

    std::string_view _prefix;
    uint64_t _initialCapacity;
    bool _disabled;
    uint64_t _capacity = 0;
    std::vector<OvstagePrim> _blocks;
    std::vector<ovx_primpath_t> _pending;
    std::map<size_t, Layout> _layouts;
};

static std::string textureUri(ovx_primpath_t path) {
    return fmt::format("dynamic://cesium_{}", path.raw_id);
}

void OvstagePrimPool::initialize(
    ovstage_instance_t* stage,
    int64_t ordinal,
    std::span<const ovstage_attribute_write_t> attributes) {
    if (_pending.empty()) {
        return;
    }
    // Initialize a new block from its first slot's schema. RTX needs valid, typed
    // prims at creation, but must not cache connections to another slot's graph.
    const auto count = _pending.size();
    std::vector<uint32_t> broadcast(count, 0);
    std::vector<ovstage_attribute_write_t> writes(attributes.begin(), attributes.end());
    std::erase_if(writes, [](const auto& write) {
        return write.data.semantic == OVSTAGE_SEMANTIC_CONNECTION_PATH_ID ||
               write.data.semantic == OVSTAGE_SEMANTIC_RELATIONSHIP_PATH_ID;
    });
    std::vector<DLTensor> tensors(writes.size());
    std::vector<std::string> uris;
    std::vector<DLTensor> uriTensors;
    std::vector<int64_t> sizes;
    bool hidden = false;
    ovx_token_t invisible{};
    int64_t one = 1;
    int64_t three = 3;
    int64_t four = 4;
    glm::ivec3 dimensions(1);
    uint32_t pixel = 0xffffffff;
    int32_t face = 3;
    std::array<int32_t, 3> indices{{0, 1, 2}};
    std::array<float, 12> zeros{};
    for (size_t i = 0; i < writes.size(); ++i) {
        auto& write = writes[i];
        const auto attr = std::string_view(write.attribute.string.ptr, write.attribute.string.length);
        auto& data = write.data;
        auto& tensor = tensors[i];
        tensor = *data.tensors;
        data.tensors = &tensor;
        data.count = static_cast<uint32_t>(count);
        data.index_map = broadcast.data();
        if (attr == "visibility") {
            const auto name = OvstageUtil::view("invisible");
            auto* dict = ovstage_get_path_dictionary(stage);
            OvstageUtil::check(dict, path_dictionary_create_tokens_from_strings(dict, &name, 1, &invisible));
            tensor.data = &invisible;
        } else if (attr == "_worldVisibility") {
            tensor.data = &hidden;
        } else if (attr == "points" || attr == "normals" || attr == "primvars:st" || attr == "primvars:COLOR_0") {
            tensor.data = zeros.data();
            tensor.shape = &three;
        } else if (attr == "faceVertexIndices") {
            tensor.data = indices.data();
            tensor.shape = &three;
        } else if (attr == "faceVertexCounts") {
            tensor.data = &face;
            tensor.shape = &one;
        } else if (attr == "texture:extent") {
            tensor.data = &dimensions;
        } else if (attr == "texture:data") {
            tensor.data = &pixel;
            tensor.shape = &four;
        } else if (attr == "texture:uri") {
            uris.resize(count);
            uriTensors.resize(count);
            sizes.resize(count);
            for (size_t j = 0; j < count; ++j) {
                uris[j] = textureUri(_pending[j]);
                sizes[j] = static_cast<int64_t>(uris[j].size());
                uriTensors[j] = tensor;
                uriTensors[j].data = uris[j].data();
                uriTensors[j].shape = &sizes[j];
            }
            data.tensors = uriTensors.data();
            data.tensor_count = static_cast<uint32_t>(count);
            data.index_map = nullptr;
        }
    }
    OvstageUtil::wait(
        stage,
        ovstage_write_attributes(
            stage, _blocks.back().query, writes.data(), writes.size(), ordinal, OVSTAGE_PRIM_MODE_INSERT),
        "initialize prim pool");
    _pending.clear();
}

struct OvstagePools {
    explicit OvstagePools(const DebugSettings& settings)
        : geometry("Mesh", settings.geometryPoolInitialCapacity, settings.disableGeometryPool)
        , material("Material", settings.materialPoolInitialCapacity, settings.disableMaterialPool)
        , shader("Shader", settings.materialPoolInitialCapacity, settings.disableMaterialPool)
        , lookup("Lookup", settings.materialPoolInitialCapacity, settings.disableMaterialPool)
        , overlay("Overlay", settings.materialPoolInitialCapacity, settings.disableMaterialPool)
        , resolver("Resolver", settings.materialPoolInitialCapacity, settings.disableMaterialPool)
        , texture("Texture", settings.texturePoolInitialCapacity, settings.disableTexturePool) {}

    void clear(ovstage_instance_t* stage, int64_t ordinal) {
        for (auto* pool : {&geometry, &material, &shader, &lookup, &overlay, &resolver, &texture}) {
            pool->clear(stage, ordinal);
        }
    }

    OvstagePrimPool geometry;
    OvstagePrimPool material;
    OvstagePrimPool shader;
    OvstagePrimPool lookup;
    OvstagePrimPool overlay;
    OvstagePrimPool resolver;
    OvstagePrimPool texture;
};

namespace {

struct WriteColumn {
    std::string name;
    DLDataType type;
    ovstage_attribute_semantic_t semantic;
    bool isArray;
    std::vector<std::byte> values;
    std::vector<DLTensor> tensors;
    std::vector<int64_t> sizes;

    explicit WriteColumn(const ovstage_attribute_write_t& write)
        : name(write.attribute.string.ptr, write.attribute.string.length)
        , type(write.data.tensors->dtype)
        , semantic(write.data.semantic)
        , isArray(write.data.is_array) {}

    bool matches(const ovstage_attribute_write_t& write) const {
        const auto& other = write.data.tensors->dtype;
        const auto& attr = write.attribute.string;
        return name == std::string_view(attr.ptr, attr.length) && semantic == write.data.semantic &&
               isArray == write.data.is_array && type.code == other.code && type.bits == other.bits &&
               type.lanes == other.lanes;
    }

    void append(const DLTensor& tensor) {
        // Fixed rows may point to stack locals. Ragged rows borrow mesh and texture
        // buffers, which stay alive through the final wait in flush().
        if (isArray) {
            tensors.emplace_back().data = tensor.data;
            sizes.push_back(tensor.shape[0]);
        } else {
            const auto* bytes = static_cast<const std::byte*>(tensor.data);
            values.insert(values.end(), bytes, bytes + size_t(type.lanes) * type.bits / 8);
        }
    }

    ovstage_attribute_write_t prepare(size_t rows) {
        // Ovstage takes one stacked tensor for fixed data and one tensor per ragged row.
        if (!isArray) {
            tensors.emplace_back().data = values.data();
            sizes.push_back(static_cast<int64_t>(rows));
        }
        for (size_t i = 0; i < tensors.size(); ++i) {
            auto& tensor = tensors[i];
            tensor.device = {kDLCPU, 0};
            tensor.ndim = 1;
            tensor.dtype = type;
            tensor.shape = &sizes[i];
        }
        ovstage_attribute_write_t write{};
        write.attribute.string = OvstageUtil::view(name);
        write.data.tensors = tensors.data();
        write.data.tensor_count = static_cast<uint32_t>(tensors.size());
        write.data.semantic = semantic;
        write.data.is_array = isArray;
        return write;
    }
};

struct WriteBatch {
    std::vector<ovx_primpath_t> paths;
    std::vector<WriteColumn> columns;

    void submit(ovstage_instance_t* stage, int64_t ordinal, ILogger& logger) {
        if (paths.size() > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Ovstage batch exceeds the maximum write count");
        }
        std::vector<ovstage_attribute_write_t> writes;
        writes.reserve(columns.size());
        for (auto& column : columns) {
            writes.push_back(column.prepare(paths.size()));
        }
        OvstagePrim batch;
        createQuery(stage, batch, paths);
        CesiumUtility::ScopeGuard cleanup([&] {
            try {
                releaseQuery(stage, batch);
            } catch (const std::runtime_error& e) {
                logger.error("{}", e.what());
            }
        });
        OvstageUtil::wait(
            stage,
            ovstage_write_attributes(
                stage, batch.query, writes.data(), writes.size(), ordinal, OVSTAGE_PRIM_MODE_UPSERT),
            "write pooled prims");
        cleanup.release();
        releaseQuery(stage, batch);
    }
};

struct StageWrites {
    int64_t ordinal;
    std::vector<WriteBatch> batches;

    void append(ovx_primpath_t path, std::span<const ovstage_attribute_write_t> writes) {
        // Keep optional primvars, shader inputs and individual raster UV sets separate.
        auto it = std::find_if(batches.begin(), batches.end(), [&](const WriteBatch& batch) {
            return std::ranges::equal(batch.columns, writes, &WriteColumn::matches);
        });
        if (it == batches.end()) {
            auto& batch = batches.emplace_back();
            batch.columns.reserve(writes.size());
            for (const auto& write : writes) {
                batch.columns.emplace_back(write);
            }
            it = std::prev(batches.end());
        }
        it->paths.push_back(path);
        for (size_t i = 0; i < writes.size(); ++i) {
            it->columns[i].append(*writes[i].data.tensors);
        }
    }

    void submit(ovstage_instance_t* stage, ILogger& logger) {
        for (auto& batch : batches) {
            batch.submit(stage, ordinal, logger);
        }
        batches.clear();
    }
};

// Keep tensor descriptors and their shape pointers stable until the batch completes.
struct AttributeWrites {
    static constexpr size_t capacity = std::max<size_t>(22, 7 + MAX_RASTER_OVERLAY_COUNT);
    std::array<ovstage_attribute_write_t, capacity> writes{};
    std::array<DLTensor, capacity> tensors{};
    std::array<int64_t, capacity> sizes{};
    int64_t stride = 1;
    size_t count = 0;

    void submitGraph(ovstage_instance_t* stage, const OvstagePrim& prim, StageWrites& updates, bool create) {
        if (prim.pool) {
            if (!create) {
                // Partial edits invalidate the snapshot of the complete graph node.
                prim.pool->invalidateInputs(prim);
            } else if (!prim.pool->inputsChanged(prim, {writes.data(), count})) {
                return;
            }
        }
        submit(stage, prim, updates, create);
    }

    void submit(ovstage_instance_t* stage, const OvstagePrim& prim, StageWrites& updates, bool create) {
        if (create && prim.pool) {
            prim.pool->initialize(stage, updates.ordinal, {writes.data(), count});
            // Schema metadata and texture identifiers stay fixed for the lifetime of a slot.
            const auto end =
                std::remove_if(writes.begin(), writes.begin() + static_cast<ptrdiff_t>(count), [](const auto& write) {
                    const auto name = std::string_view(write.attribute.string.ptr, write.attribute.string.length);
                    return name.starts_with("usd-") || name.starts_with("info:") || name == "texture:uri" ||
                           name == "texture:dimension" || name == "texture:format" || name == "texture:colorSpace";
                });
            count = static_cast<size_t>(end - writes.begin());
        }
        if (prim.pool) {
            updates.append(prim.path, {writes.data(), count});
            return;
        }
        const auto mode = create ? OVSTAGE_PRIM_MODE_INSERT : OVSTAGE_PRIM_MODE_UPSERT;
        OvstageUtil::wait(
            stage,
            ovstage_write_attributes(stage, prim.query, writes.data(), count, updates.ordinal, mode),
            "write prim");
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

void releasePrim(ovstage_instance_t* stage, const OvstagePrim& prim, int64_t ordinal) {
    if (prim.pool) {
        prim.pool->release(prim);
    } else {
        deletePrim(stage, prim, ordinal);
    }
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
    StageWrites& updates,
    MeshTokens& tokens) {
    auto uri = textureUri(prim.path);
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
    texture.submit(stage, prim, updates, true);
    return token;
}

void writeLookup(
    ovstage_instance_t* stage,
    const OvstagePrim& prim,
    ovx_token_t uri,
    const TextureInfo& info,
    int32_t index,
    StageWrites& updates,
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
    shader.submitGraph(stage, prim, updates, create);
}

void writeResolver(
    ovstage_instance_t* stage,
    OvstagePools& pools,
    OvstageMesh& mesh,
    const OvstageTile& tile,
    bool clipping,
    StageWrites& updates,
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
            pools.overlay.acquire(stage, lookup);
            connections[size_t(slot)] = {{lookup.path.raw_id, tokens.values[MeshTokens::Out].raw_id}};
            writes.add(name, connections[size_t(slot)].data(), {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_CONNECTION_PATH_ID);
        }
        if (overlay.raster && set != setIndices.end()) {
            const auto uvIndex = mesh.rasterOverlayTexcoordOffset + static_cast<int32_t>(set - setIndices.begin());
            writeLookup(
                stage, lookup, overlay.raster->uri, overlay.info, uvIndex, updates, tokens, create, overlay.alpha);
        } else {
            // RTX retains disconnected inputs. Keep the graph stable and clear the asset on detach.
            writeLookup(stage, lookup, ovx_token_t{}, overlay.info, 0, updates, tokens, create, 0.0f);
        }
    }
    if (!create || !count) {
        return;
    }
    pools.resolver.acquire(stage, resolver, size_t(count) * 2 + size_t(clipping));
    addShader(writes, tokens, clipping ? MeshTokens::Clipping : MeshTokens::Imagery);
    writes.add("inputs:raster_overlay_count", &count, {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE);
    writes.submitGraph(stage, resolver, updates, true);
}

void writeOverlays(
    ovstage_instance_t* stage,
    OvstagePools& pools,
    OvstageMesh& mesh,
    const OvstageTile& tile,
    StageWrites& updates,
    MeshTokens& tokens) {
    if (mesh.rasterOverlayTexcoordSetIndices.empty() || tile.overlays.empty()) {
        return;
    }
    mesh.rasterLookups.resize(tile.overlays.size());
    writeResolver(stage, pools, mesh, tile, false, updates, tokens);
    writeResolver(stage, pools, mesh, tile, true, updates, tokens);
}

void writeMaterial(
    ovstage_instance_t* stage,
    OvstageMesh& mesh,
    glm::fvec4 tileColor,
    StageWrites& updates,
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
    shader.submitGraph(stage, mesh.shader, updates, true);

    AttributeWrites material;
    uint64_t surface[] = {mesh.shader.path.raw_id, values[MeshTokens::Out].raw_id};
    material.add("usd-prim-type", &values[MeshTokens::Material], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE);
    material.add("usd-ancestor-types", tokens.materialAncestors, {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_NONE, 4);
    material.add("outputs:mdl:surface", surface, {kDLUInt, 64, 2}, OVSTAGE_SEMANTIC_CONNECTION_PATH_ID);
    material.submitGraph(stage, mesh.material, updates, true);
}

void writeMesh(
    ovstage_instance_t* stage,
    OvstageMesh& mesh,
    const OvstageTile& tile,
    StageWrites& updates,
    OvstagePools& pools,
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
    if (mesh.pending || tile.transformDirty) {
        batch.add("omni:xform", &transform, {kDLFloat, 64, 16}, OVSTAGE_SEMANTIC_MATRIX);
    }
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
        // Reuse only slots with the same optional attributes. UPSERT leaves omitted columns intact.
        const size_t geometryLayout = (data.normals.empty() ? 0u : 1u) | (data.colors.empty() ? 0u : 2u) |
                                      (data.texcoords.empty() ? 0u : 4u) | (data.rasterTexcoords.size() << 3);
        pools.geometry.acquire(stage, mesh.geometry, geometryLayout);
        pools.material.acquire(stage, mesh.material);
        if (!data.baseColor.pixels.empty()) {
            pools.texture.acquire(stage, mesh.baseColorTexture);
            pools.lookup.acquire(stage, mesh.baseColorLookup);
            const auto uri = writeTexture(stage, mesh.baseColorTexture, data.baseColor, updates, tokens);
            writeLookup(stage, mesh.baseColorLookup, uri, *data.material.baseColorTexture, 0, updates, tokens, true);
        }
        writeOverlays(stage, pools, mesh, tile, updates, tokens);
        const size_t shaderLayout = (mesh.baseColorLookup.path != OVX_INVALID_PRIMPATH ? 1u : 0u) |
                                    (mesh.imagery.path != OVX_INVALID_PRIMPATH ? 2u : 0u) |
                                    (mesh.clipping.path != OVX_INVALID_PRIMPATH ? 4u : 0u);
        pools.shader.acquire(stage, mesh.shader, shaderLayout);
        writeMaterial(stage, mesh, tile.displayColor, updates, tokens);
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

    batch.submit(stage, mesh.geometry, updates, mesh.pending != nullptr);

    if (mesh.pending) {
        auto index = mesh.rasterOverlayTexcoordOffset;
        for (auto& coords : mesh.pending->rasterTexcoords) {
            const auto name = index == 0 ? "primvars:st" : fmt::format("primvars:st_{}", index);
            const auto interpolation = name + ":interpolation";
            AttributeWrites uv;
            uv.add(name, coords.data(), {kDLFloat, 32, 2}, OVSTAGE_SEMANTIC_TEXTURE_COORDINATE, coords.size());
            uv.add(interpolation, &tokens.values[MeshTokens::Vertex], {kDLUInt, 64, 1}, OVSTAGE_SEMANTIC_TOKEN_ID);
            uv.submit(stage, mesh.geometry, updates, false);
            ++index;
        }
    }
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
    , _cesiumMdlPath(cesiumMdlPath.generic_string()) {
    _settings.geometryPoolInitialCapacity = 2048;
    _settings.materialPoolInitialCapacity = 2048;
    _settings.texturePoolInitialCapacity = 2048;
}

OvstageSubsystem::~OvstageSubsystem() = default;

void OvstageSubsystem::clear() {
    _clearPools = true;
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
    StageWrites updates{ordinal, {}};
    MeshTokens tokens(ovstage_get_path_dictionary(stage), _cesiumMdlPath);
    std::erase_if(_tiles, [&](const OvstageTileHandle& tile) {
        if (tile->removed) {
            for (auto& mesh : tile->meshes) {
                if (!mesh.pending) {
                    if (!_clearPools && mesh.geometry.pool && (tile->visible || tile->dirty)) {
                        bool visible = false;
                        AttributeWrites hide;
                        hide.add(
                            "visibility",
                            &tokens.values[MeshTokens::Invisible],
                            {kDLUInt, 64, 1},
                            OVSTAGE_SEMANTIC_TOKEN_ID);
                        hide.add("_worldVisibility", &visible, {kDLBool, 8, 1}, OVSTAGE_SEMANTIC_NONE);
                        hide.submit(stage, mesh.geometry, updates, false);
                    }
                    releasePrim(stage, mesh.geometry, ordinal);
                    releasePrim(stage, mesh.shader, ordinal);
                    for (auto* resolver : {&mesh.imagery, &mesh.clipping}) {
                        if (resolver->path != OVX_INVALID_PRIMPATH) {
                            releasePrim(stage, *resolver, ordinal);
                        }
                    }
                    for (auto& lookup : mesh.rasterLookups) {
                        if (lookup.path != OVX_INVALID_PRIMPATH) {
                            releasePrim(stage, lookup, ordinal);
                        }
                    }
                    if (mesh.baseColorLookup.path != OVX_INVALID_PRIMPATH) {
                        releasePrim(stage, mesh.baseColorLookup, ordinal);
                        releasePrim(stage, mesh.baseColorTexture, ordinal);
                    }
                    releasePrim(stage, mesh.material, ordinal);
                }
            }
            return true;
        }
        return false;
    });
    // A released geometry slot may be reassigned in this same ordinal.
    updates.submit(stage, *_pLogger);
    std::erase_if(_rasters, [&](const OvstageRasterHandle& raster) {
        if (!raster->removed) {
            return false;
        }
        if (raster->texture.path != OVX_INVALID_PRIMPATH) {
            releasePrim(stage, raster->texture, ordinal);
        }
        return true;
    });
    if (_clearPools && _pools) {
        _pools->clear(stage, ordinal);
        _pools.reset();
    }
    _clearPools = false;
    if (_tiles.empty() && _rasters.empty()) {
        return;
    }
    if (!_pools) {
        _pools = std::make_unique<OvstagePools>(_settings);
    }
    std::vector<OvstageRaster*> uploadedRasters;
    std::vector<OvstageTile*> updatedTiles;
    for (auto& raster : _rasters) {
        if (!raster->pending.pixels.empty()) {
            _pools->texture.acquire(stage, raster->texture);
            raster->uri = writeTexture(stage, raster->texture, raster->pending, updates, tokens);
            uploadedRasters.push_back(raster.get());
        }
    }
    for (auto& tile : _tiles) {
        // Prefetched tiles may be evicted without ever being selected for display.
        if (!tile->visible && !tile->meshes.empty() && tile->meshes.front().pending) {
            continue;
        }
        if (tile->dirty || tile->materialDirty) {
            for (auto& mesh : tile->meshes) {
                if (tile->materialDirty && !mesh.pending) {
                    writeOverlays(stage, *_pools, mesh, *tile, updates, tokens);
                    AttributeWrites shader;
                    auto mode = static_cast<int32_t>(tile->displayColor.w < 1.0f ? AlphaMode::BLEND : mesh.alphaMode);
                    shader.add("inputs:alpha_mode", &mode, {kDLInt, 32, 1}, OVSTAGE_SEMANTIC_NONE);
                    shader.add("inputs:tile_color", &tile->displayColor, {kDLFloat, 32, 4}, OVSTAGE_SEMANTIC_NONE);
                    shader.submitGraph(stage, mesh.shader, updates, false);
                }
                if (tile->dirty) {
                    writeMesh(stage, mesh, *tile, updates, *_pools, tokens);
                }
            }
            updatedTiles.push_back(tile.get());
        }
    }
    updates.submit(stage, *_pLogger);
    for (auto* raster : uploadedRasters) {
        raster->pending = {};
    }
    for (auto* tile : updatedTiles) {
        if (tile->dirty) {
            for (auto& mesh : tile->meshes) {
                mesh.pending.reset();
            }
        }
        tile->dirty = false;
        tile->transformDirty = false;
        tile->materialDirty = false;
    }
}

void OvstageSubsystem::applyDebugSettings(const DebugSettings& debugSettings) {
    _settings = debugSettings;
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
            tile->transformDirty = true;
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
