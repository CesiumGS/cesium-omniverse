#pragma once

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/usd/usd/common.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <memory>
#include <span>

namespace cesium::omniverse {

class Context;
class UsdAssetRegistry;
class UsdNotificationHandler;
struct Viewport;

class UsdManager {
  public:
    UsdManager(Context* pContext);
    ~UsdManager();
    UsdManager(const UsdManager&) = delete;
    UsdManager& operator=(const UsdManager&) = delete;
    UsdManager(UsdManager&&) noexcept = delete;
    UsdManager& operator=(UsdManager&&) noexcept = delete;

    void clearStage();
    void reloadStage();
    void detachStage();

    void clear();
    void reload();
    void onUsdStageChanged(int64_t usdStageId);
    void onUpdateFrame(const std::span<const Viewport>& viewports, bool waitForLoadingTiles);

    [[nodiscard]] const UsdAssetRegistry& getAssetRegistry() const;
    [[nodiscard]] UsdAssetRegistry& getAssetRegistry();

    [[nodiscard]] const pxr::UsdStageWeakPtr& getUsdStage() const;
    [[nodiscard]] pxr::UsdStageWeakPtr& getUsdStage();
    [[nodiscard]] int64_t getUsdStageId() const;
    [[nodiscard]] bool hasUsdStage() const;

  private:
    Context* _pContext;

    std::unique_ptr<UsdAssetRegistry> _pAssetRegistry;
    std::unique_ptr<UsdNotificationHandler> _pUsdNotificationHandler;

    pxr::UsdStageWeakPtr _pUsdStage;
    int64_t _usdStageId{0};
};

} // namespace cesium::omniverse
