#pragma once

#include "cesium/omniverse/MaterialInfo.h"

#include <glm/glm.hpp>
#include <ovstage/ovstage.h>

#include <array>
#include <memory>
#include <vector>

namespace cesium::omniverse {

struct OvstageTextureData {
    glm::ivec3 dimensions{};
    std::vector<std::byte> pixels;
};

struct OvstageMeshData {
    MaterialInfo material;
    OvstageTextureData baseColor;
    std::vector<glm::fvec2> texcoords;
    std::vector<std::vector<glm::fvec2>> rasterTexcoords;
    std::vector<glm::fvec4> colors;
    std::vector<glm::fvec3> points;
    std::vector<int> indices;
    std::vector<int> counts;
    std::vector<glm::fvec3> normals;
    std::array<glm::dvec3, 2> extent;
};

class OvstagePrimPool;

struct OvstagePrim {
    ovx_primpath_t path = OVX_INVALID_PRIMPATH;
    ovx_primpath_list_t paths = OVX_INVALID_PRIMPATH_LIST;
    ovstage_query_handle_t query = OVSTAGE_INVALID_QUERY_HANDLE;
    OvstagePrimPool* pool = nullptr;
    size_t layout = 0;
};

struct OvstageRaster {
    OvstageTextureData pending;
    OvstagePrim texture;
    ovx_token_t uri{};
    bool removed = false;
};

using OvstageRasterHandle = std::shared_ptr<OvstageRaster>;

struct OvstageOverlay {
    OvstageRasterHandle raster;
    TextureInfo info{};
    float alpha = 1.0f;
    bool clipping = false;
};

struct OvstageMesh {
    glm::dmat4 localToEcef;
    std::unique_ptr<OvstageMeshData> pending;
    OvstagePrim geometry;
    OvstagePrim material;
    OvstagePrim shader;
    OvstagePrim baseColorTexture;
    OvstagePrim baseColorLookup;
    AlphaMode alphaMode{};
    int32_t rasterOverlayTexcoordOffset = 0;
    std::vector<uint64_t> rasterOverlayTexcoordSetIndices;
    std::vector<OvstagePrim> rasterLookups;
    OvstagePrim imagery;
    OvstagePrim clipping;
};

struct OvstageTile {
    std::vector<OvstageMesh> meshes;
    int64_t tilesetId = 0;
    glm::dmat4 ecefToWorld{1.0};
    glm::fvec4 displayColor{1.0f};
    std::vector<OvstageOverlay> overlays;
    bool materialDirty = false;
    bool transformDirty = false;
    bool visible = false;
    bool dirty = true;
    bool removed = false;
};

using OvstageTileHandle = std::shared_ptr<OvstageTile>;

} // namespace cesium::omniverse
