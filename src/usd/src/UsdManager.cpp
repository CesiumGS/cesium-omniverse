#include "cesium/omniverse/UsdManager.h"

#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/DebugSettings.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdData.h"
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
    , _pAssetRegistry(std::make_unique<UsdAssetRegistry>(pContext, this))
    , _pUsdNotificationHandler(std::make_unique<UsdNotificationHandler>(pContext, this)) {}

UsdManager::~UsdManager() {
    clearStage();
}

void UsdManager::clearStage() {
    _pContext->clear();
    _pUsdNotificationHandler->clear();
    _pAssetRegistry->clear();
}

void UsdManager::reloadStage() {
    // Clear the stage
    clearStage();

    // Populate the asset registry from prims already on the stage
    _pUsdNotificationHandler->onStageLoaded();

    // Apply debug settings
    auto pData = _pAssetRegistry->getFirstData();
    if (pData) {
        _pContext->getSubsystem().applyDebugSettings(DebugSettings{
            .disableMaterials = pData->getDebugDisableMaterials(),
            .disableTextures = pData->getDebugDisableTextures(),
            .disableGeometryPool = pData->getDebugDisableGeometryPool(),
            .disableMaterialPool = pData->getDebugDisableMaterialPool(),
            .disableTexturePool = pData->getDebugDisableTexturePool(),
            .geometryPoolInitialCapacity = pData->getDebugGeometryPoolInitialCapacity(),
            .materialPoolInitialCapacity = pData->getDebugMaterialPoolInitialCapacity(),
            .texturePoolInitialCapacity = pData->getDebugTexturePoolInitialCapacity(),
            .randomColors = pData->getDebugRandomColors(),
        });
    }
}

void UsdManager::detachStage() {
    // Remove references to the old stage
    _pUsdStage = nullptr;
    _pContext->getSubsystem().releaseStage();
    _usdStageId = 0;

    // Now it's safe to clear anything else that references the old stage
    clearStage();
}

void UsdManager::onUsdStageChanged(int64_t usdStageId) {
    if (_usdStageId == usdStageId) {
        return;
    }

    detachStage();

    if (usdStageId > 0) {
        _pUsdStage =
            pxr::UsdUtilsStageCache::Get().Find(pxr::UsdStageCache::Id::FromLongInt(static_cast<long>(usdStageId)));

        _pContext->getSubsystem().acquireStage(usdStageId);

        _usdStageId = usdStageId;

        reloadStage();
    }
}

void UsdManager::onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles) {
    _pContext->onUpdateFrame();
    _pUsdNotificationHandler->onUpdateFrame();
    _pAssetRegistry->onUpdateFrame(viewports, waitForLoadingTiles);
}

const UsdAssetRegistry& UsdManager::getAssetRegistry() const {
    return *_pAssetRegistry;
}

UsdAssetRegistry& UsdManager::getAssetRegistry() {
    return *_pAssetRegistry;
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
