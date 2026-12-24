#pragma once

#include "cesium/omniverse/CesiumOmniverseOvstage.h"
#include "cesium/omniverse/Viewport.h"

#include <memory>
#include <span>
#include <vector>

namespace cesium::omniverse {
class Context;
class UsdManager;
} // namespace cesium::omniverse

struct cesium_context_t {
    explicit cesium_context_t(const cesium_config_t& config);
    ~cesium_context_t();
    void attach(int64_t usdStageId, ovstage_instance_t* pOvstageInstance);
    void update(std::span<const cesium_viewport_t> views, bool waitForLoadingTiles);
    void flush(ovstage_ordinal_t ordinal);
    void detach(ovstage_ordinal_t ordinal);
    bool attached() const {
        return _pOvstageInstance != nullptr;
    }

  private:
    std::unique_ptr<cesium::omniverse::Context> _pContext;
    std::unique_ptr<cesium::omniverse::UsdManager> _pUsdManager;
    std::vector<cesium::omniverse::Viewport> _viewports;
    ovstage_instance_t* _pOvstageInstance = nullptr;
};
