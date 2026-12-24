#include "cesium/omniverse/CesiumContext.h"

#include "cesium/omniverse/BasicLogger.h"
#include "cesium/omniverse/BasicTaskProcessor.h"
#include "cesium/omniverse/Context.h"
#include "cesium/omniverse/OvstageSubsystem.h"
#include "cesium/omniverse/UsdManager.h"

#include <glm/gtc/type_ptr.hpp>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif
#include <pxr/usd/usd/schemaRegistry.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdUtils/stageCache.h>
#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <thread>

using namespace cesium::omniverse;

cesium_context_t::cesium_context_t(const cesium_config_t& config) {
    const std::filesystem::path mdl(config.mdl_path);
    const std::filesystem::path cache(config.cache_directory);
    if (!std::filesystem::is_regular_file(mdl)) {
        throw std::invalid_argument("Missing Cesium MDL module: " + mdl.string());
    }
    _pContext = std::make_unique<Context>(
        [&mdl](Context* context) {
            return std::make_unique<OvstageSubsystem>(context, std::filesystem::absolute(mdl));
        },
        std::make_shared<BasicLogger>(),
        std::make_shared<BasicTaskProcessor>(std::max(1u, std::thread::hardware_concurrency())),
        cache);
    _pUsdManager = std::make_unique<UsdManager>(_pContext.get());
}

cesium_context_t::~cesium_context_t() = default;

void cesium_context_t::attach(int64_t usdStageId, ovstage_instance_t* pOvstageInstance) {
    const auto usdStage =
        pxr::UsdUtilsStageCache::Get().Find(pxr::UsdStageCache::Id::FromLongInt(static_cast<long>(usdStageId)));
    if (!usdStage) {
        throw std::runtime_error("Stage not found in the shared UsdUtilsStageCache");
    }
    if (!pxr::UsdSchemaRegistry::GetInstance().FindConcretePrimDefinition(pxr::TfToken("CesiumTilesetPrim"))) {
        throw std::runtime_error("CesiumTilesetPrim is unavailable. Register CesiumUsdSchemas before opening USD.");
    }
    try {
        _pUsdManager->onUsdStageChanged(usdStageId);
    } catch (...) {
        _pUsdManager->detachStage();
        _pContext->waitForAsyncDestruction();
        throw;
    }
    _pOvstageInstance = pOvstageInstance;
}

void cesium_context_t::update(std::span<const cesium_viewport_t> views, bool waitForLoadingTiles) {
    _viewports.clear();
    _viewports.reserve(views.size());
    for (const auto& viewport : views) {
        if (!viewport.width || !viewport.height) {
            throw std::invalid_argument("Viewport dimensions must be positive");
        }
        _viewports.push_back(
            {glm::make_mat4(viewport.view),
             glm::make_mat4(viewport.projection),
             static_cast<double>(viewport.width),
             static_cast<double>(viewport.height)});
    }
    _pUsdManager->onUpdateFrame(_viewports, waitForLoadingTiles);
}

void cesium_context_t::flush(ovstage_ordinal_t ordinal) {
    static_cast<OvstageSubsystem&>(_pContext->getSubsystem()).flush(_pOvstageInstance, ordinal);
}

void cesium_context_t::detach(ovstage_ordinal_t ordinal) {
    _pUsdManager->detachStage();
    _pContext->waitForAsyncDestruction();
    flush(ordinal);
    _pOvstageInstance = nullptr;
}
