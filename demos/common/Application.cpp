#include "Application.h"

#include <CesiumImage/ImageAsset.h>
#include <CesiumImage/ImageManipulation.h>
#include <CesiumUtility/ScopeGuard.h>
#include <cesium/omniverse/BasicTaskProcessor.h>
#include <cesium/omniverse/Context.h>
#include <cesium/omniverse/FilesystemUtil.h>
#include <cesium/omniverse/ILogger.h>
#include <cesium/omniverse/OvstageSubsystem.h>
#include <cesium/omniverse/OvstageUtil.h>
#include <cesium/omniverse/UsdManager.h>
#include <cesium/omniverse/UsdUtil.h>
#include <ovrtx/ovrtx_config.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/base/gf/camera.h>
#include <pxr/base/gf/frustum.h>
#include <pxr/base/gf/vec2i.h>
#include <pxr/base/plug/registry.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdUtils/stageCache.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace cesium::omniverse::demo {
namespace {
const pxr::GfVec2i defaultResolution(1920, 1080);

using OvstageUtil::check;
using OvstageUtil::view;
using OvstageUtil::wait;

[[noreturn]] void fail(std::string_view what, ovx_string_t detail) {
    const auto message = detail.ptr ? std::string_view(detail.ptr, detail.length) : std::string_view{};
    throw std::runtime_error(fmt::format("{}: {}", what, message));
}

template <typename Result> void rtx(Result result, std::string_view what) {
    if (result.status != OVRTX_API_SUCCESS) {
        fail(what, ovrtx_get_last_error());
    }
}

void wait(ovrtx_renderer_t* renderer, ovrtx_enqueue_result_t op, const char* what) {
    rtx(op, what);
    ovrtx_op_wait_result_t result{};
    rtx(ovrtx_wait_op(renderer, op.op_index, ovrtx_timeout_infinite, &result), what);
    if (result.num_error_ops) {
        fail(what, ovrtx_get_last_op_error(result.error_op_ids[0]));
    }
}

template <typename Action> void cleanup(ILogger& logger, Action action) {
    try {
        action();
    } catch (const std::runtime_error& e) {
        logger.error("{}", e.what());
    }
}

void addRenderProduct(
    ovstage_instance_t* stage,
    const pxr::SdfPath& product,
    const pxr::SdfPath& camera,
    ovstage_ordinal_t ordinal) {
    const auto layer = fmt::format(
        R"(#usda 1.0
def RenderProduct "{}"
{{
    uniform int2 resolution = ({}, {})
    rel camera = <{}>
    rel orderedVars = <LdrColor>

    def RenderVar "LdrColor"
    {{
        uniform string sourceName = "LdrColor"
    }}
}}
)",
        product.GetName(),
        defaultResolution[0],
        defaultResolution[1],
        camera.GetString());
    wait(
        stage,
        ovstage_population_add_usd_reference_from_string(stage, view(layer), view("/"), nullptr),
        "add render product");
    wait(stage, ovstage_population_apply_usd_changes(stage, ordinal), "populate render product");
}

void addViewport(
    std::vector<Viewport>& viewports,
    const pxr::UsdPrim& cameraPrim,
    const pxr::GfVec2i& resolution,
    ILogger& logger) {
    const pxr::UsdGeomCamera camera(cameraPrim);
    if (!camera || resolution[0] <= 0 || resolution[1] <= 0) {
        logger.warn("Skipping Cesium viewport with invalid camera or resolution.");
        return;
    }

    auto lens = camera.GetCamera(pxr::UsdTimeCode(0.0));
    if (lens.GetProjection() != pxr::GfCamera::Perspective) {
        logger.warn(fmt::format("Skipping non-perspective Cesium camera {}", cameraPrim.GetPath().GetString()));
        return;
    }

    // Match USD's default expandAperture policy for square pixels.
    const float aspect = static_cast<float>(resolution[0]) / static_cast<float>(resolution[1]);
    if (aspect > lens.GetAspectRatio()) {
        lens.SetHorizontalAperture(lens.GetVerticalAperture() * aspect);
    } else {
        lens.SetVerticalAperture(lens.GetHorizontalAperture() / aspect);
    }
    const auto frustum = lens.GetFrustum();
    viewports.push_back(Viewport{
        UsdUtil::usdToGlmMatrix(frustum.ComputeViewMatrix()),
        UsdUtil::usdToGlmMatrix(frustum.ComputeProjectionMatrix()),
        static_cast<double>(resolution[0]),
        static_cast<double>(resolution[1]),
    });
}

void commit(ovstage_instance_t* stage, ovstage_ordinal_t ordinal) {
    const ovstage_write_floor_desc_t seal{ordinal, OVSTAGE_SCOPE_ALL, nullptr, 0};
    wait(stage, ovstage_advance_write_floor(stage, &seal), "seal");
}

} // namespace

Frame::Frame(ovrtx_renderer_t* renderer, ovrtx_step_result_handle_t result, ILogger& logger)
    : _renderer(renderer)
    , _result(result)
    , _logger(logger) {}

Frame::~Frame() {
    cleanup(_logger, [&] { rtx(ovrtx_destroy_results(_renderer, _result), "release frame"); });
}

ovrtx_render_var_output_handle_t Frame::getColorOutput() const {
    ovrtx_render_product_set_outputs_t outputs{};
    rtx(ovrtx_fetch_results(_renderer, _result, ovrtx_timeout_infinite, &outputs), "fetch frame");
    for (size_t i = 0; i < outputs.output_count; ++i) {
        const auto& product = outputs.outputs[i];
        if (!product.output_frame_count) {
            continue;
        }
        const auto& frame = product.output_frames[product.output_frame_count - 1];
        for (size_t j = 0; j < frame.render_var_count; ++j) {
            const auto& var = frame.output_render_vars[j];
            if (var.source_name.ptr && std::string_view(var.source_name.ptr, var.source_name.length) == "LdrColor") {
                if (var.status != OVRTX_EVENT_COMPLETED) {
                    fail("render LdrColor", var.error_message);
                }
                if (var.output_handle != OVRTX_INVALID_RENDER_VAR_OUTPUT_HANDLE) {
                    return var.output_handle;
                }
            }
        }
    }
    throw std::runtime_error("No LdrColor output");
}

void Frame::savePng(const std::filesystem::path& path) const {
    //--------------------------------------------------------------------------
    // Map the LdrColor output into memory
    //--------------------------------------------------------------------------
    ovrtx_map_output_description_t desc{};
    desc.device_type = OVRTX_MAP_DEVICE_TYPE_CPU;
    ovrtx_render_var_output_t mapped{};
    rtx(ovrtx_map_render_var_output(_renderer, getColorOutput(), &desc, ovrtx_timeout_infinite, &mapped), "map frame");
    auto unmap = [&] { rtx(ovrtx_unmap_render_var_output(_renderer, mapped.map_handle, {}), "unmap frame"); };
    CesiumUtility::ScopeGuard guard([&] { cleanup(_logger, unmap); });
    const auto* tensor = mapped.num_tensors == 1 ? mapped.tensors[0].dl : nullptr;
    if (!tensor || !tensor->data || tensor->ndim != 3 || !tensor->shape || tensor->shape[2] != 4 ||
        tensor->dtype.bits != 8 || tensor->dtype.lanes != 1 || tensor->dtype.code != kDLUInt ||
        (tensor->strides && (tensor->strides[1] != 4 || tensor->strides[2] != 1))) {
        throw std::runtime_error("save frame: Expected RGBA8 output");
    }

    //--------------------------------------------------------------------------
    // Copy the pixel data into a CesiumImage
    //--------------------------------------------------------------------------
    CesiumImage::ImageAsset image;
    image.width = static_cast<int32_t>(tensor->shape[1]);
    image.height = static_cast<int32_t>(tensor->shape[0]);
    const size_t rowBytes = static_cast<size_t>(image.width) * 4;
    image.pixelData.resize(rowBytes * static_cast<size_t>(image.height));
    const auto* pixels = static_cast<const std::byte*>(tensor->data) + tensor->byte_offset;
    const auto stride = tensor->strides ? tensor->strides[0] : static_cast<int64_t>(rowBytes);
    for (int32_t y = 0; y < image.height; ++y) {
        std::memcpy(image.pixelData.data() + static_cast<size_t>(y) * rowBytes, pixels + y * stride, rowBytes);
    }

    //--------------------------------------------------------------------------
    // Unmap the LdrColor output
    //--------------------------------------------------------------------------
    guard.release();
    unmap();

    //--------------------------------------------------------------------------
    // Encode the PNG
    //--------------------------------------------------------------------------
    const auto png = CesiumImage::ImageManipulation::savePng(image);
    if (png.empty()) {
        fail("encode PNG", view(path.string()));
    }

    //--------------------------------------------------------------------------
    // Save the file to disk
    //--------------------------------------------------------------------------
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    file.close();
    if (!file) {
        fail("write PNG", view(path.string()));
    }
}

Application::Application(const std::string& usdPath, const std::shared_ptr<ILogger>& pLogger)
    : Application() {
    _pLogger = pLogger;
    auto pTaskProcessor = std::make_shared<BasicTaskProcessor>(std::thread::hardware_concurrency());

    //--------------------------------------------------------------------------
    // Create cesium context
    //--------------------------------------------------------------------------
    auto executableDirectory = FilesystemUtil::getExecutableDirectory();

    if (executableDirectory.empty()) {
        throw std::runtime_error("Could not get executable directory");
    }

    auto cesiumMdlPath = executableDirectory / "cesium" / "cesium.mdl";
    if (!std::filesystem::is_regular_file(cesiumMdlPath)) {
        throw std::runtime_error(fmt::format("Missing Cesium MDL module: {}", cesiumMdlPath.string()));
    }
    auto& cesiumCacheDirectory = executableDirectory;

    auto makeSubsystem = [&cesiumMdlPath](Context* context) {
        return std::make_unique<OvstageSubsystem>(context, cesiumMdlPath);
    };

    _pContext = std::make_unique<Context>(makeSubsystem, pLogger, pTaskProcessor, cesiumCacheDirectory);

    //--------------------------------------------------------------------------
    // Register cesium schemas
    //--------------------------------------------------------------------------
    const auto schemaPath = executableDirectory.parent_path() / "plugins/CesiumUsdSchemas/resources/plugInfo.json";
    auto& registry = pxr::PlugRegistry::GetInstance();
    registry.RegisterPlugins(schemaPath.string());
    if (!registry.GetPluginWithName("CesiumUsdSchemas")) {
        throw std::runtime_error(fmt::format("Could not register Cesium USD schemas from {}", schemaPath.string()));
    }

    //--------------------------------------------------------------------------
    // Create USD stage
    //--------------------------------------------------------------------------
    _pUsdManager = std::make_unique<UsdManager>(_pContext.get());

    auto usdStage = pxr::UsdStage::Open(usdPath);
    if (!usdStage) {
        throw std::runtime_error(fmt::format("Could not open USD file: {}", usdPath));
    }

    const auto stageId = pxr::UsdUtilsStageCache::Get().Insert(usdStage);
    _pUsdManager->onUsdStageChanged(stageId.ToLongInt());

    //--------------------------------------------------------------------------
    // Create renderer
    //--------------------------------------------------------------------------
    auto rtxRoot = ovrtx_config_entry_binary_package_root_path(view(OVX_CONFIG_EXECUTABLE_DIR_TOKEN "/ovrtx"));
    auto rtxConfig = ovrtx_config_t{&rtxRoot, 1};
    rtx(ovrtx_register_schema_paths(&rtxConfig), "register schemas");

    pLogger->info("Creating the renderer and compiling shaders.");

    rtx(ovrtx_create_renderer(&rtxConfig, &_renderer), "create renderer");

    //--------------------------------------------------------------------------
    // Create stage
    //--------------------------------------------------------------------------
    auto stageRoot = ovstage_config_entry_binary_package_root_path(view(OVX_CONFIG_EXECUTABLE_DIR_TOKEN "/ovstage"));
    auto stageConfig = ovstage_config_t{&stageRoot, 1};

    check(ovstage_initialize(&stageConfig), "initialize ovstage");
    _initialized = true;
    ovstage_instance_desc_t description{};
    description.name = "cesium";
    check(ovstage_create_instance(&description, &_stage), "create stage");

    //--------------------------------------------------------------------------
    // Populate stage
    //--------------------------------------------------------------------------
    wait(
        _stage,
        ovstage_population_open_usd_from_file(
            _stage, view(usdPath), _ordinal, 0.0, OVSTAGE_POPULATION_DOMAIN_RENDERING),
        "open scene");

    // Find cameras and render products in USD stage
    pxr::SdfPath cameraPath;
    for (const auto& prim : usdStage->Traverse()) {
        if (prim.GetTypeName() == "RenderProduct") {
            _renderProductPaths.push_back(prim.GetPath().GetString());
            pxr::SdfPathVector cameras;
            pxr::GfVec2i resolution;
            if (!prim.GetRelationship(pxr::TfToken("camera")).GetForwardedTargets(&cameras) || cameras.size() != 1 ||
                !prim.GetAttribute(pxr::TfToken("resolution")).Get(&resolution)) {
                pLogger->warn(fmt::format("Cannot resolve camera or resolution for {}", prim.GetPath().GetString()));
                continue;
            }
            addViewport(_viewports, usdStage->GetPrimAtPath(cameras.front()), resolution, *pLogger);
        } else if (prim.GetTypeName() == "Camera" && cameraPath.IsEmpty()) {
            cameraPath = prim.GetPath();
        }
    }

    // Add default render product if none exist
    if (_renderProductPaths.empty() && !cameraPath.IsEmpty()) {
        pxr::SdfPath renderProductPath("/CesiumRenderProduct");
        for (int i = 1; usdStage->GetPrimAtPath(renderProductPath); ++i) {
            renderProductPath = pxr::SdfPath(fmt::format("/CesiumRenderProduct{}", i));
        }
        addRenderProduct(_stage, renderProductPath, cameraPath, _ordinal);
        _renderProductPaths.push_back(renderProductPath.GetString());
        addViewport(_viewports, usdStage->GetPrimAtPath(cameraPath), defaultResolution, *pLogger);
    }

    // Commit the stage prior to render loop
    commit(_stage, _ordinal);

    //--------------------------------------------------------------------------
    // Initialize renderer
    //--------------------------------------------------------------------------
    _renderProducts.reserve(_renderProductPaths.size());
    for (const auto& path : _renderProductPaths) {
        _renderProducts.push_back(view(path));
    }
    rtx(ovrtx_attach_ovstage(_renderer, _stage), "attach stage");
    _attached = true;
}

void Application::flushTiles() {
    auto& subsystem = static_cast<OvstageSubsystem&>(_pContext->getSubsystem());
    subsystem.flush(_stage, ++_ordinal);
    commit(_stage, _ordinal);
}

Frame Application::renderFrame(double deltaSeconds, bool waitForLoadingTiles) {
    _pUsdManager->onUpdateFrame(_viewports, waitForLoadingTiles);
    flushTiles();
    rtx(ovrtx_update_from_stage(_renderer, _ordinal), "update renderer from stage");

    const ovrtx_render_product_set_t products{_renderProducts.data(), _renderProducts.size()};
    ovrtx_step_result_handle_t result{};
    const auto step = ovrtx_step_with_stage(_renderer, products, deltaSeconds, _ordinal, &result);
    CesiumUtility::ScopeGuard releaseOnFailure([&] {
        if (result != OVRTX_INVALID_STEP_RESULT_HANDLE) {
            cleanup(*_pLogger, [&] { rtx(ovrtx_destroy_results(_renderer, result), "release frame"); });
        }
    });
    wait(_renderer, step, "render frame");
    releaseOnFailure.release();
    return Frame(_renderer, result, *_pLogger);
}

Application::~Application() {
    const auto stageId = _pUsdManager ? _pUsdManager->getUsdStageId() : 0;
    _pUsdManager.reset();
    if (_pContext) {
        cleanup(*_pLogger, [&] { _pContext->waitForAsyncDestruction(); });
        if (_attached) {
            cleanup(*_pLogger, [&] { flushTiles(); });
        }
        _pContext.reset();
    }
    if (stageId) {
        pxr::UsdUtilsStageCache::Get().Erase(pxr::UsdStageCache::Id::FromLongInt(static_cast<long>(stageId)));
    }
    if (_attached) {
        cleanup(*_pLogger, [&] { rtx(ovrtx_detach_ovstage(_renderer), "detach stage"); });
    }
    if (_renderer) {
        cleanup(*_pLogger, [&] { rtx(ovrtx_destroy_renderer(_renderer), "destroy renderer"); });
    }
    if (_stage) {
        cleanup(*_pLogger, [&] { check(ovstage_destroy_instance(_stage), "destroy stage"); });
    }
    if (_initialized) {
        cleanup(*_pLogger, [&] { check(ovstage_shutdown(), "shut down ovstage"); });
    }
}

} // namespace cesium::omniverse::demo
