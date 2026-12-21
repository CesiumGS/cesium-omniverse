#pragma once

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/usd/common.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <filesystem>
#include <memory>
#include <span>

namespace CesiumUtility {
class CreditSystem;
}

namespace CesiumAsync {
class AsyncSystem;
class IAssetAccessor;
class ICacheDatabase;
class ITaskProcessor;
} // namespace CesiumAsync

namespace cesium::omniverse {

class CesiumAssetRegistry;
class CesiumIonSessionManager;
class ISubsystem;
class ILogger;
class UsdManager;
struct RenderStatistics;
struct Viewport;

class Context {
  public:
    Context(
        const std::function<std::unique_ptr<UsdManager>(Context*)>& makeUsdManager,
        const std::function<std::unique_ptr<ISubsystem>(Context*)>& makeSubsystem,
        const std::shared_ptr<ILogger>& pLogger,
        const std::shared_ptr<CesiumAsync::ITaskProcessor>& pTaskProcessor,
        const std::filesystem::path& cesiumCacheDirectory);
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&&) noexcept = delete;
    Context& operator=(Context&&) noexcept = delete;

    [[nodiscard]] const ISubsystem& getSubsystem() const;
    [[nodiscard]] ISubsystem& getSubsystem();
    [[nodiscard]] std::shared_ptr<CesiumAsync::ITaskProcessor> getTaskProcessor() const;
    [[nodiscard]] const CesiumAsync::AsyncSystem& getAsyncSystem() const;
    [[nodiscard]] CesiumAsync::AsyncSystem& getAsyncSystem();
    [[nodiscard]] std::shared_ptr<CesiumAsync::IAssetAccessor> getAssetAccessor() const;
    [[nodiscard]] std::shared_ptr<CesiumUtility::CreditSystem> getCreditSystem() const;
    [[nodiscard]] std::shared_ptr<ILogger> getLogger() const;
    [[nodiscard]] const CesiumAssetRegistry& getAssetRegistry() const;
    [[nodiscard]] CesiumAssetRegistry& getAssetRegistry();
    [[nodiscard]] const CesiumIonSessionManager& getCesiumIonSessionManager() const;
    [[nodiscard]] CesiumIonSessionManager& getCesiumIonSessionManager();
    [[nodiscard]] const UsdManager* getUsdManager() const;
    [[nodiscard]] UsdManager* getUsdManager();

    void clearStage();
    void reloadStage();
    void clearAccessorCache();

    void onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles);

    [[nodiscard]] RenderStatistics getRenderStatistics() const;

    [[nodiscard]] int64_t getContextId() const;

  private:
    std::unique_ptr<UsdManager> _pUsdManager;
    std::shared_ptr<ISubsystem> _pSubsystem;
    std::shared_ptr<ILogger> _pLogger;
    std::shared_ptr<CesiumAsync::ITaskProcessor> _pTaskProcessor;
    std::unique_ptr<CesiumAsync::AsyncSystem> _pAsyncSystem;
    std::shared_ptr<CesiumAsync::ICacheDatabase> _pCacheDatabase;
    std::shared_ptr<CesiumUtility::CreditSystem> _pCreditSystem;
    std::unique_ptr<CesiumAssetRegistry> _pAssetRegistry;
    std::unique_ptr<CesiumIonSessionManager> _pCesiumIonSessionManager;
    std::shared_ptr<CesiumAsync::IAssetAccessor> _pAssetAccessor;

    int64_t _contextId;
};

} // namespace cesium::omniverse
