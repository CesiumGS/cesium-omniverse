#pragma once

#include <cesium/omniverse/Viewport.h>
#include <ovrtx/ovrtx.h>
#include <ovstage/ovstage.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace cesium::omniverse {
class Context;
class ILogger;
class UsdManager;
} // namespace cesium::omniverse

namespace cesium::omniverse::demo {

class Frame {
  public:
    ~Frame();
    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;

    [[nodiscard]] ovrtx_render_var_output_handle_t getColorOutput() const;
    void savePng(const std::filesystem::path& path) const;

  private:
    friend class Application;
    Frame(ovrtx_renderer_t* renderer, ovrtx_step_result_handle_t result, ILogger& logger);

    ovrtx_renderer_t* _renderer;
    ovrtx_step_result_handle_t _result;
    ILogger& _logger;
};

class Application {
  public:
    Application(const std::string& usdPath, const std::shared_ptr<ILogger>& pLogger);
    ~Application();
    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    [[nodiscard]] size_t getRenderProductCount() const {
        return _renderProducts.size();
    }
    // Release the frame before rendering the next one or destroying the application.
    [[nodiscard]] Frame renderFrame(double deltaSeconds, bool waitForLoadingTiles);

  private:
    Application() = default;
    void flushTiles();

    std::shared_ptr<ILogger> _pLogger;
    std::unique_ptr<Context> _pContext;
    std::unique_ptr<UsdManager> _pUsdManager;
    ovrtx_renderer_t* _renderer = nullptr;
    ovstage_instance_t* _stage = nullptr;
    bool _initialized = false;
    bool _attached = false;
    ovstage_ordinal_t _ordinal = 1;
    std::vector<Viewport> _viewports;
    std::vector<std::string> _renderProductPaths;
    std::vector<ovx_string_t> _renderProducts;
};

} // namespace cesium::omniverse::demo
