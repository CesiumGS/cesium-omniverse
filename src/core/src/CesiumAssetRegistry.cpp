#include "cesium/omniverse/CesiumAssetRegistry.h"

#include "cesium/omniverse/CesiumTileset.h"

namespace cesium::omniverse {

CesiumAssetRegistry::CesiumAssetRegistry(Context* pContext)
    : _pContext(pContext) {}

CesiumAssetRegistry::~CesiumAssetRegistry() = default;

void CesiumAssetRegistry::onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles) {
    for (const auto& pTileset : _tilesets) {
        pTileset->onUpdateFrame(viewports, waitForLoadingTiles);
    }
}

CesiumTileset* CesiumAssetRegistry::getTileset(const pxr::SdfPath& path) const {
    for (const auto& pTileset : _tilesets) {
        if (pTileset->getPath() == path) {
            return pTileset.get();
        }
    }

    return nullptr;
}

const std::vector<std::unique_ptr<CesiumTileset>>& CesiumAssetRegistry::getTilesets() const {
    return _tilesets;
}

void CesiumAssetRegistry::clear() {
    // TODO: add more
    _tilesets.clear();
}

} // namespace cesium::omniverse
