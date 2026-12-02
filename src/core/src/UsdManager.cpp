#include "cesium/omniverse/UsdManager.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/UsdNotificationHandler.h"

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usdUtils/stageCache.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

namespace cesium::omniverse {
UsdManager::UsdManager(Context* pContext)
    : _pContext(pContext)
    , _pUsdNotificationHandler(std::make_unique<UsdNotificationHandler>(pContext, this)) {}

void UsdManager::clear() {
    _pUsdNotificationHandler->clear();
}
void UsdManager::reload() {
    // Populate the asset registry from prims already on the stage
    _pUsdNotificationHandler->onStageLoaded();
}

void UsdManager::onUpdateFrame() {
    _pUsdNotificationHandler->onUpdateFrame();
}

void UsdManager::onUsdStageChanged(int64_t usdStageId) {
    if (_usdStageId == usdStageId) {
        return;
    }

    // Remove references to the old stage
    _pUsdStage = nullptr;
    _pContext->getSubsystem().releaseStage();
    _usdStageId = 0;

    // Now it's safe to clear anything else that references the old stage
    _pContext->clearStage();

    if (usdStageId > 0) {
        _pUsdStage =
            pxr::UsdUtilsStageCache::Get().Find(pxr::UsdStageCache::Id::FromLongInt(static_cast<long>(usdStageId)));

        _pContext->getSubsystem().acquireStage(usdStageId);

        _usdStageId = usdStageId;

        _pContext->reloadStage();
    }
}

const pxr::UsdStageWeakPtr& UsdManager::getUsdStage() const {
    return _pUsdStage;
}

pxr::UsdStageWeakPtr& UsdManager::getUsdStage() {
    return _pUsdStage;
}

int64_t UsdManager::getUsdStageId() const {
    return _usdStageId;
}

bool UsdManager::hasUsdStage() const {
    return getUsdStageId() != 0;
}

} // namespace cesium::omniverse
