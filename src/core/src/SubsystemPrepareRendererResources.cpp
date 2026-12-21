#include "cesium/omniverse/SubsystemPrepareRendererResources.h"

#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/Context.h"

namespace cesium::omniverse {

SubsystemPrepareRendererResources::SubsystemPrepareRendererResources(Context* pContext, CesiumTileset* pTileset)
    : _pContext(pContext)
    , _pTileset(pTileset) {}

bool SubsystemPrepareRendererResources::tilesetExists() const {
    return _pTileset;
}

void SubsystemPrepareRendererResources::detachTileset() {
    _pTileset = nullptr;
}

} // namespace cesium::omniverse
