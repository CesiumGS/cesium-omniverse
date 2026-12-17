#include "cesium/omniverse/Context.h"

#include "cesium/omniverse/CertificateAuthorityPaths.h"
#include "cesium/omniverse/CesiumAssetRegistry.h"
#include "cesium/omniverse/CesiumIonSessionManager.h"
#include "cesium/omniverse/CesiumTileset.h"
#include "cesium/omniverse/ILogger.h"
#include "cesium/omniverse/ISubsystem.h"
#include "cesium/omniverse/RenderStatistics.h"
#include "cesium/omniverse/SubsystemStatistics.h"
#include "cesium/omniverse/TaskProcessor.h"
#include "cesium/omniverse/TilesetStatistics.h"
#include "cesium/omniverse/UsdAssetRegistry.h"
#include "cesium/omniverse/UsdData.h"
#include "cesium/omniverse/UsdManager.h"
#include "cesium/omniverse/UsdNotificationHandler.h"
#include "cesium/omniverse/UsdUtil.h"

#ifdef CESIUM_OMNI_MSVC
#pragma push_macro("OPAQUE")
#undef OPAQUE
#endif

#include <CesiumAsync/AsyncSystem.h>
#include <CesiumAsync/CachingAssetAccessor.h>
#include <CesiumAsync/SqliteCache.h>
#include <CesiumCurl/CurlAssetAccessor.h>
#include <CesiumGltfConverters/registerAllConverterTypes.h>
#include <CesiumUtility/CreditSystem.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usdUtils/stageCache.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <chrono>

namespace cesium::omniverse {

namespace {

std::string getCacheDatabaseName(const std::filesystem::path& cesiumCacheDirectory) {
    if (!cesiumCacheDirectory.empty()) {
        auto cacheFilePath = cesiumCacheDirectory / "cesium-request-cache.sqlite";
        return cacheFilePath.generic_string();
    }
    return {};
}

std::shared_ptr<CesiumAsync::ICacheDatabase> createCacheDatabase(
    const std::filesystem::path& cesiumCacheDirectory,
    uint64_t maxCacheItems,
    const std::shared_ptr<ILogger>& pLogger) {
    if (maxCacheItems == 0) {
        pLogger->oneTimeWarning("maxCacheItems set to 0, so disabling accessor cache");
        return {};
    } else if (auto dbName = getCacheDatabaseName(cesiumCacheDirectory); !dbName.empty()) {
        pLogger->oneTimeWarning("Cesium cache file: {}", dbName);
        return std::make_shared<CesiumAsync::SqliteCache>(pLogger, dbName, maxCacheItems);
    }
    pLogger->oneTimeWarning("could not get name for cache database");
    return {};
}

CesiumCurl::CurlAssetAccessorOptions createCurlAssetAccessorOptions() {
    CesiumCurl::CurlAssetAccessorOptions options;

    options.certificateFile = getCAFile();
    options.certificatePath = getCAPath();
    options.requestHeaders.emplace_back("X-Cesium-Client", "Cesium for Omniverse");
    options.requestHeaders.emplace_back(
        "X-Cesium-Client-Version", fmt::format("v{} {}", CESIUM_OMNI_VERSION, CESIUM_OMNI_GIT_HASH_ABBREVIATED));

#ifdef OMNI_OMNI_MSVC
    std::string_view platformName = "windows";
#else
    std::string_view platformName = "linux";
#endif

    options.requestHeaders.emplace_back("X-Cesium-Client-OS", platformName);

    return options;
}

std::shared_ptr<CesiumAsync::IAssetAccessor> createAssetAccessor(
    const std::shared_ptr<CesiumAsync::ICacheDatabase>& pCacheDatabase,
    const std::shared_ptr<ILogger>& pLogger) {
    if (pCacheDatabase) {
        return std::make_shared<CesiumAsync::CachingAssetAccessor>(
            pLogger, std::make_shared<CesiumCurl::CurlAssetAccessor>(createCurlAssetAccessorOptions()), pCacheDatabase);
    }

    return std::make_shared<CesiumCurl::CurlAssetAccessor>(createCurlAssetAccessorOptions());
}

uint64_t getSecondsSinceEpoch() {
    const auto timePoint = std::chrono::system_clock::now();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(timePoint.time_since_epoch()).count());
}

} // namespace

Context::Context(
    const std::function<std::unique_ptr<UsdManager>(Context*)>& makeUsdManager,
    const std::function<std::unique_ptr<ISubsystem>(Context*)>& makeSubsystem,
    const std::filesystem::path& cesiumCacheDirectory)
    : _pUsdManager(makeUsdManager(this))
    , _pSubsystem(makeSubsystem(this))
    , _pTaskProcessor(std::make_shared<TaskProcessor>())
    , _pAsyncSystem(std::make_unique<CesiumAsync::AsyncSystem>(_pTaskProcessor))
    , _pCacheDatabase(createCacheDatabase(
          cesiumCacheDirectory.lexically_normal(),
          _pSubsystem->getMaxCacheItems(),
          _pSubsystem->getLogger()))
    , _pCreditSystem(std::make_shared<CesiumUtility::CreditSystem>())
    , _pAssetRegistry(std::make_unique<CesiumAssetRegistry>(this))
    , _pCesiumIonSessionManager(std::make_unique<CesiumIonSessionManager>(this))
    , _pAssetAccessor(createAssetAccessor(_pCacheDatabase, _pSubsystem->getLogger()))
    , _contextId(static_cast<int64_t>(getSecondsSinceEpoch())) {
    CesiumGltfConverters::registerAllConverterTypes();
}

Context::~Context() {
    clearStage();

    CESIUM_TRACE_SHUTDOWN();
}

const ISubsystem& Context::getSubsystem() const {
    return *_pSubsystem;
}

ISubsystem& Context::getSubsystem() {
    return *_pSubsystem;
}

std::shared_ptr<TaskProcessor> Context::getTaskProcessor() const {
    return _pTaskProcessor;
}

const CesiumAsync::AsyncSystem& Context::getAsyncSystem() const {
    return *_pAsyncSystem;
}

CesiumAsync::AsyncSystem& Context::getAsyncSystem() {
    return *_pAsyncSystem;
}

std::shared_ptr<CesiumAsync::IAssetAccessor> Context::getAssetAccessor() const {
    return _pAssetAccessor;
}

std::shared_ptr<CesiumUtility::CreditSystem> Context::getCreditSystem() const {
    return _pCreditSystem;
}

std::shared_ptr<ILogger> Context::getLogger() const {
    return _pSubsystem->getLogger();
}

const CesiumAssetRegistry& Context::getAssetRegistry() const {
    return *_pAssetRegistry;
}

CesiumAssetRegistry& Context::getAssetRegistry() {
    return *_pAssetRegistry;
}

const CesiumIonSessionManager& Context::getCesiumIonSessionManager() const {
    return *_pCesiumIonSessionManager;
}

CesiumIonSessionManager& Context::getCesiumIonSessionManager() {
    return *_pCesiumIonSessionManager;
}

const UsdManager* Context::getUsdManager() const {
    return _pUsdManager ? _pUsdManager.get() : nullptr;
}

UsdManager* Context::getUsdManager() {
    return _pUsdManager ? _pUsdManager.get() : nullptr;
}

void Context::clearStage() {
    // The order is important. Clear the asset registry first so that subsystem
    // resources are released back into the pool. Then clear the pools.
    _pAssetRegistry->clear();
    _pSubsystem->clear();

    if (_pUsdManager) {
        _pUsdManager->clear();
    }
}

void Context::reloadStage() {
    clearStage();

    if (_pUsdManager) {
        _pUsdManager->reload();
    }
}

void Context::clearAccessorCache() {
    if (_pCacheDatabase) {
        _pCacheDatabase->clearAll();
    }
}

void Context::onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles) {
    _pAsyncSystem->dispatchMainThreadTasks();

    if (_pUsdManager) {
        _pUsdManager->onUpdateFrame(viewports, waitForLoadingTiles);
    }
}

void Context::onUsdStageChanged(int64_t usdStageId) {
    if (_pUsdManager) {
        _pUsdManager->onUsdStageChanged(usdStageId);
    }
}

RenderStatistics Context::getRenderStatistics() const {
    RenderStatistics renderStatistics;

    SubsystemStatistics subsystemStatistics = _pSubsystem->getStatistics();

    renderStatistics.materialsCapacity = subsystemStatistics.materialsCapacity;
    renderStatistics.materialsLoaded = subsystemStatistics.materialsLoaded;
    renderStatistics.geometriesCapacity = subsystemStatistics.geometriesCapacity;
    renderStatistics.geometriesLoaded = subsystemStatistics.geometriesLoaded;
    renderStatistics.geometriesRendered = subsystemStatistics.geometriesRendered;
    renderStatistics.trianglesLoaded = subsystemStatistics.trianglesLoaded;
    renderStatistics.trianglesRendered = subsystemStatistics.trianglesRendered;

    const auto& tilesets = _pAssetRegistry->getTilesets();
    for (const auto& pTileset : tilesets) {
        const auto tilesetStatistics = pTileset->getStatistics();
        renderStatistics.tilesetCachedBytes += tilesetStatistics.tilesetCachedBytes;
        renderStatistics.tilesVisited += tilesetStatistics.tilesVisited;
        renderStatistics.culledTilesVisited += tilesetStatistics.culledTilesVisited;
        renderStatistics.tilesRendered += tilesetStatistics.tilesRendered;
        renderStatistics.tilesCulled += tilesetStatistics.tilesCulled;
        renderStatistics.maxDepthVisited += tilesetStatistics.maxDepthVisited;
        renderStatistics.tilesLoadingWorker += tilesetStatistics.tilesLoadingWorker;
        renderStatistics.tilesLoadingMain += tilesetStatistics.tilesLoadingMain;
        renderStatistics.tilesLoaded += tilesetStatistics.tilesLoaded;
    }

    return renderStatistics;
}

int64_t Context::getContextId() const {
    return _contextId;
}

} // namespace cesium::omniverse
