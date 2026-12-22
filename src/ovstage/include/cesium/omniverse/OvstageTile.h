#pragma once

#include <glm/glm.hpp>
#include <ovstage/ovstage.h>

#include <array>
#include <memory>
#include <vector>

namespace cesium::omniverse {

struct OvstageMeshData {
    std::vector<glm::fvec3> points;
    std::vector<int> indices;
    std::vector<int> counts;
    std::vector<glm::fvec3> normals;
    std::array<glm::dvec3, 2> extent;
};

struct OvstageMesh {
    glm::dmat4 localToEcef;
    std::unique_ptr<OvstageMeshData> pending;
    ovx_primpath_list_t paths = OVX_INVALID_PRIMPATH_LIST;
    ovstage_query_handle_t query = OVSTAGE_INVALID_QUERY_HANDLE;
};

struct OvstageTile {
    std::vector<OvstageMesh> meshes;
    int64_t tilesetId = 0;
    glm::dmat4 ecefToWorld{1.0};
    bool visible = false;
    bool dirty = true;
    bool removed = false;
};

using OvstageTileHandle = std::shared_ptr<OvstageTile>;

} // namespace cesium::omniverse
