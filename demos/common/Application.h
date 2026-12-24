#pragma once

#include <cesium/omniverse/Viewport.h>
#include <ovrtx/ovrtx.h>
#include <ovstage/ovstage.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cesium::omniverse {
class Context;
class ILogger;
class UsdManager;
} // namespace cesium::omniverse

namespace cesium::omniverse::demo {

struct Camera {
    glm::dmat4 cameraToWorld;
    glm::dvec3 upAxis;
    double metersPerUnit;
};

struct ColorOutput {
    ovrtx_render_var_output_handle_t handle;
    std::string_view productPath;
};

class Frame {
  public:
    ~Frame();
    Frame(const Frame&) = delete;
    Frame(Frame&& other) noexcept;
    Frame& operator=(const Frame&) = delete;

    [[nodiscard]] ColorOutput getColorOutput() const;
    // The callback must finish reading the output before it returns.
    void withColorOutput(
        ovrtx_map_device_type_t device,
        const std::function<void(const ovrtx_render_var_output_t&)>& read) const;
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
    [[nodiscard]] Camera enableCameraControl(std::string_view productPath);
    void setCameraTransform(const glm::dmat4& cameraToWorld);
    void resizeRenderProduct(int width, int height);

    // The previous frame can be consumed while the next step runs. Release all frames before shutdown.
    [[nodiscard]] Frame
    renderFrame(double deltaSeconds, bool waitForLoadingTiles, const std::function<void()>& whileRendering = {});

  private:
    Application() = default;
    void flushStage();

    std::shared_ptr<ILogger> _pLogger;
    std::unique_ptr<Context> _pContext;
    std::unique_ptr<UsdManager> _pUsdManager;
    ovrtx_renderer_t* _renderer = nullptr;
    ovstage_instance_t* _stage = nullptr;
    bool _initialized = false;
    bool _attached = false;
    ovstage_ordinal_t _ordinal = 1;
    std::vector<Viewport> _viewports;
    struct RenderProduct {
        std::string path;
        std::string cameraPath;
        size_t viewportIndex = 0;
    };
    std::vector<RenderProduct> _products;
    std::vector<ovx_string_t> _renderProducts;
    const RenderProduct* _activeProduct = nullptr;
    ovstage_query_handle_t _productQuery = OVSTAGE_INVALID_QUERY_HANDLE;
    std::optional<glm::ivec2> _pendingResolution;
    ovstage_query_handle_t _cameraQuery = OVSTAGE_INVALID_QUERY_HANDLE;
    std::vector<size_t> _controlledViewports;
    glm::dmat4 _worldToParent{1.0};
    std::optional<glm::dmat4> _pendingCameraTransform;
};

} // namespace cesium::omniverse::demo
