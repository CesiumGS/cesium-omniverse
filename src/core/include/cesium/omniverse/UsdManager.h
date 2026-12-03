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

namespace cesium::omniverse {

class Context;
class AssetRegistry;
class UsdNotificationHandler;

class UsdManager {
  public:
    UsdManager(Context* pContext);
    ~UsdManager();
    UsdManager(const UsdManager&) = delete;
    UsdManager& operator=(const UsdManager&) = delete;
    UsdManager(UsdManager&&) noexcept = delete;
    UsdManager& operator=(UsdManager&&) noexcept = delete;

    void clear();
    void reload();
    void onUsdStageChanged(int64_t usdStageId);
    void onUpdateFrame();

    [[nodiscard]] const AssetRegistry& getAssetRegistry() const;
    [[nodiscard]] AssetRegistry& getAssetRegistry();

    [[nodiscard]] const pxr::UsdStageWeakPtr& getUsdStage() const;
    [[nodiscard]] pxr::UsdStageWeakPtr& getUsdStage();
    [[nodiscard]] int64_t getUsdStageId() const;
    [[nodiscard]] bool hasUsdStage() const;

  private:
    Context* _pContext;

    std::unique_ptr<UsdNotificationHandler> _pUsdNotificationHandler;
    std::unique_ptr<AssetRegistry> _pAssetRegistry;

    pxr::UsdStageWeakPtr _pUsdStage;
    int64_t _usdStageId{0};
};

} // namespace cesium::omniverse
