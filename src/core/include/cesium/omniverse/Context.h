#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace CesiumUtility {
class CreditSystem;
}

namespace CesiumAsync {
class AsyncSystem;
class IAssetAccessor;
class ICacheDatabase;
class ITaskProcessor;
template <typename T> class SharedFuture;
} // namespace CesiumAsync

namespace cesium::omniverse {

class CesiumAssetRegistry;
class CesiumIonSessionManager;
class ISubsystem;
class ILogger;
struct RenderStatistics;
struct Viewport;

class Context {
  public:
    Context(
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

    void clear();
    void clearAccessorCache();

    void registerAsyncDestruction(const CesiumAsync::SharedFuture<void>& future);
    void waitForAsyncDestruction();

    void onUpdateFrame();

    [[nodiscard]] RenderStatistics getRenderStatistics() const;

    [[nodiscard]] int64_t getContextId() const;

  private:
    std::shared_ptr<ISubsystem> _pSubsystem;
    std::shared_ptr<ILogger> _pLogger;
    std::shared_ptr<CesiumAsync::ITaskProcessor> _pTaskProcessor;
    std::unique_ptr<CesiumAsync::AsyncSystem> _pAsyncSystem;
    std::shared_ptr<CesiumAsync::ICacheDatabase> _pCacheDatabase;
    std::shared_ptr<CesiumUtility::CreditSystem> _pCreditSystem;
    std::unique_ptr<CesiumAssetRegistry> _pAssetRegistry;
    std::unique_ptr<CesiumIonSessionManager> _pCesiumIonSessionManager;
    std::shared_ptr<CesiumAsync::IAssetAccessor> _pAssetAccessor;
    std::vector<CesiumAsync::SharedFuture<void>> _asyncDestructionFutures;

    int64_t _contextId;
};

} // namespace cesium::omniverse
