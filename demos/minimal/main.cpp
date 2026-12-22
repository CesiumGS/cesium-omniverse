#include <CesiumImage/ImageAsset.h>
#include <CesiumImage/ImageManipulation.h>
#include <cesium/omniverse/BasicLogger.h>
#include <cesium/omniverse/BasicTaskProcessor.h>
#include <cesium/omniverse/Context.h>
#include <cesium/omniverse/FilesystemUtil.h>
#include <cesium/omniverse/ILogger.h>
#include <cesium/omniverse/OvstageSubsystem.h>
#include <cesium/omniverse/OvstageUtil.h>
#include <cesium/omniverse/UsdManager.h>
#include <cesium/omniverse/UsdUtil.h>
#include <cesium/omniverse/Viewport.h>
#include <ovrtx/ovrtx.h>
#include <ovrtx/ovrtx_config.h>
#include <ovstage/ovstage.h>
#include <ovstage/ovstage_population.h>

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

#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

using namespace cesium::omniverse;

namespace {
const pxr::GfVec2i defaultResolution(1920, 1080);

using OvstageUtil::check;
using OvstageUtil::view;
using OvstageUtil::wait;

[[noreturn]] void fail(std::string_view what, ovx_string_t detail, ILogger& logger) {
    logger.error(fmt::format("{}: {}", what, std::string_view(detail.ptr ? detail.ptr : "", detail.length)));
    std::exit(1);
}

template <typename Result> void rtx(Result result, std::string_view what, ILogger& logger) {
    if (result.status != OVRTX_API_SUCCESS) {
        fail(what, ovrtx_get_last_error(), logger);
    }
}

void wait(ovrtx_renderer_t* renderer, ovrtx_enqueue_result_t op, const char* what, ILogger& logger) {
    rtx(op, what, logger);
    ovrtx_op_wait_result_t result{};
    rtx(ovrtx_wait_op(renderer, op.op_index, ovrtx_timeout_infinite, &result), what, logger);
    if (result.num_error_ops) {
        fail(what, ovrtx_get_last_op_error(result.error_op_ids[0]), logger);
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

void saveFrame(
    ovrtx_renderer_t* renderer,
    ovrtx_step_result_handle_t result,
    const std::filesystem::path& path,
    ILogger& logger) {
    //--------------------------------------------------------------------------
    // Get the LdrColor handle
    //--------------------------------------------------------------------------
    ovrtx_render_product_set_outputs_t outputs{};
    rtx(ovrtx_fetch_results(renderer, result, ovrtx_timeout_infinite, &outputs), "fetch frame", logger);
    auto colorOutputHandle = OVRTX_INVALID_RENDER_VAR_OUTPUT_HANDLE;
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
                    fail("render LdrColor", var.error_message, logger);
                }
                colorOutputHandle = var.output_handle;
                break;
            }
        }
        if (colorOutputHandle != OVRTX_INVALID_RENDER_VAR_OUTPUT_HANDLE) {
            break;
        }
    }

    if (colorOutputHandle == OVRTX_INVALID_RENDER_VAR_OUTPUT_HANDLE) {
        fail("save frame", view("No LdrColor output"), logger);
    }

    //--------------------------------------------------------------------------
    // Map the LdrColor output into memory
    //--------------------------------------------------------------------------
    ovrtx_map_output_description_t desc{};
    desc.device_type = OVRTX_MAP_DEVICE_TYPE_CPU;
    ovrtx_render_var_output_t mapped{};
    rtx(ovrtx_map_render_var_output(renderer, colorOutputHandle, &desc, ovrtx_timeout_infinite, &mapped),
        "map frame",
        logger);
    const auto* tensor = mapped.num_tensors == 1 ? mapped.tensors[0].dl : nullptr;
    if (!tensor || !tensor->data || tensor->ndim != 3 || !tensor->shape || tensor->shape[2] != 4 ||
        tensor->dtype.bits != 8 || tensor->dtype.lanes != 1 || tensor->dtype.code != kDLUInt ||
        (tensor->strides && (tensor->strides[1] != 4 || tensor->strides[2] != 1))) {
        fail("save frame", view("Expected RGBA8 output"), logger);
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
    rtx(ovrtx_unmap_render_var_output(renderer, mapped.map_handle, {}), "unmap frame", logger);

    //--------------------------------------------------------------------------
    // Encode the PNG
    //--------------------------------------------------------------------------
    const auto png = CesiumImage::ImageManipulation::savePng(image);
    if (png.empty()) {
        fail("encode PNG", view(path.string()), logger);
    }

    //--------------------------------------------------------------------------
    // Save the file to disk
    //--------------------------------------------------------------------------
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    file.close();
    if (!file) {
        fail("write PNG", view(path.string()), logger);
    }
}

void commit(ovstage_instance_t* stage, ovstage_ordinal_t ordinal) {
    const ovstage_write_floor_desc_t seal{ordinal, OVSTAGE_SCOPE_ALL, nullptr, 0};
    wait(stage, ovstage_advance_write_floor(stage, &seal), "seal");
}

void flushTiles(ovstage_instance_t* stage, OvstageSubsystem& subsystem, ovstage_ordinal_t& ordinal) {
    subsystem.flush(stage, ++ordinal);
    commit(stage, ordinal);
}

int run(int argc, char* argv[], const std::shared_ptr<ILogger>& pLogger) {
    auto pTaskProcessor = std::make_shared<BasicTaskProcessor>(std::thread::hardware_concurrency());

    //--------------------------------------------------------------------------
    // Parse input
    //--------------------------------------------------------------------------
    bool waitForLoadingTiles = false;
    const char* outputPath = nullptr;
    const char* usdPath = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--wait-for-loading-tiles") {
            waitForLoadingTiles = true;
        } else if (arg == "--output" && i + 1 < argc) {
            outputPath = argv[++i];
        } else if (!arg.starts_with("-") && !usdPath) {
            usdPath = argv[i];
        } else {
            pLogger->error("Unexpected argument: {}", arg);
            return 1;
        }
    }
    if (!usdPath || (outputPath && !std::string_view(outputPath).ends_with(".png"))) {
        pLogger->error("Usage: cesium-ovstage-minimal <usd-file> [--wait-for-loading-tiles] [--output frame.png]");
        return 1;
    }

    //--------------------------------------------------------------------------
    // Create cesium context
    //--------------------------------------------------------------------------
    auto executableDirectory = FilesystemUtil::getExecutableDirectory();

    if (executableDirectory.empty()) {
        pLogger->error("Could not get executable directory");
        return 1;
    }

    auto cesiumMdlPath = executableDirectory / "cesium" / "cesium.mdl";
    if (!std::filesystem::is_regular_file(cesiumMdlPath)) {
        pLogger->error("Missing Cesium MDL module: {}", cesiumMdlPath.string());
        return 1;
    }
    auto& cesiumCacheDirectory = executableDirectory;

    auto makeSubsystem = [&cesiumMdlPath](Context* context) {
        return std::make_unique<OvstageSubsystem>(context, cesiumMdlPath);
    };

    auto pContext = std::make_unique<Context>(makeSubsystem, pLogger, pTaskProcessor, cesiumCacheDirectory);
    auto& subsystem = static_cast<OvstageSubsystem&>(pContext->getSubsystem());

    //--------------------------------------------------------------------------
    // Register cesium schemas
    //--------------------------------------------------------------------------
    const auto schemaPath = executableDirectory.parent_path() / "plugins/CesiumUsdSchemas/resources/plugInfo.json";
    auto& registry = pxr::PlugRegistry::GetInstance();
    registry.RegisterPlugins(schemaPath.string());
    if (!registry.GetPluginWithName("CesiumUsdSchemas")) {
        pLogger->error(fmt::format("Could not register Cesium USD schemas from {}", schemaPath.string()));
        return 1;
    }

    //--------------------------------------------------------------------------
    // Create USD stage
    //--------------------------------------------------------------------------
    auto pUsdManager = std::make_unique<UsdManager>(pContext.get());

    auto usdStage = pxr::UsdStage::Open(usdPath);
    if (!usdStage) {
        pLogger->error(fmt::format("Could not open USD file: {}", usdPath));
        return 1;
    }

    auto stageId = pxr::UsdUtilsStageCache::Get().Insert(usdStage).ToLongInt();
    pUsdManager->onUsdStageChanged(stageId);

    //--------------------------------------------------------------------------
    // Create renderer
    //--------------------------------------------------------------------------
    auto rtxRoot = ovrtx_config_entry_binary_package_root_path(view(OVX_CONFIG_EXECUTABLE_DIR_TOKEN "/ovrtx"));
    auto rtxConfig = ovrtx_config_t{&rtxRoot, 1};
    rtx(ovrtx_register_schema_paths(&rtxConfig), "register schemas", *pLogger);

    pLogger->info("Creating the renderer and compiling shaders.");

    ovrtx_renderer_t* renderer = nullptr;
    rtx(ovrtx_create_renderer(&rtxConfig, &renderer), "create renderer", *pLogger);

    //--------------------------------------------------------------------------
    // Create stage
    //--------------------------------------------------------------------------
    auto stageRoot = ovstage_config_entry_binary_package_root_path(view(OVX_CONFIG_EXECUTABLE_DIR_TOKEN "/ovstage"));
    auto stageConfig = ovstage_config_t{&stageRoot, 1};

    check(ovstage_initialize(&stageConfig), "initialize ovstage");
    ovstage_instance_desc_t description{};
    description.name = "minimal";
    ovstage_instance_t* stage = nullptr;
    check(ovstage_create_instance(&description, &stage), "create stage");

    //--------------------------------------------------------------------------
    // Populate stage
    //--------------------------------------------------------------------------
    ovstage_ordinal_t ordinal = 1;

    wait(
        stage,
        ovstage_population_open_usd_from_file(stage, view(usdPath), ordinal, 0.0, OVSTAGE_POPULATION_DOMAIN_RENDERING),
        "open scene");

    // Find cameras and render products in USD stage
    pxr::SdfPath cameraPath;
    std::vector<pxr::SdfPath> renderProductPaths;
    std::vector<Viewport> viewports;
    for (const auto& prim : usdStage->Traverse()) {
        if (prim.GetTypeName() == "RenderProduct") {
            renderProductPaths.push_back(prim.GetPath());
            pxr::SdfPathVector cameras;
            pxr::GfVec2i resolution;
            if (!prim.GetRelationship(pxr::TfToken("camera")).GetForwardedTargets(&cameras) || cameras.size() != 1 ||
                !prim.GetAttribute(pxr::TfToken("resolution")).Get(&resolution)) {
                pLogger->warn(fmt::format("Cannot resolve camera or resolution for {}", prim.GetPath().GetString()));
                continue;
            }
            addViewport(viewports, usdStage->GetPrimAtPath(cameras.front()), resolution, *pLogger);
        } else if (prim.GetTypeName() == "Camera" && cameraPath.IsEmpty()) {
            cameraPath = prim.GetPath();
        }
    }

    // Add default render product if none exist
    if (renderProductPaths.empty() && !cameraPath.IsEmpty()) {
        pxr::SdfPath renderProductPath("/CesiumRenderProduct");
        for (int i = 1; usdStage->GetPrimAtPath(renderProductPath); ++i) {
            renderProductPath = pxr::SdfPath(fmt::format("/CesiumRenderProduct{}", i));
        }
        addRenderProduct(stage, renderProductPath, cameraPath, ordinal);
        renderProductPaths.push_back(renderProductPath);
        addViewport(viewports, usdStage->GetPrimAtPath(cameraPath), defaultResolution, *pLogger);
    }

    // Commit the stage prior to render loop
    commit(stage, ordinal);

    //--------------------------------------------------------------------------
    // Initialize renderer
    //--------------------------------------------------------------------------
    std::vector<ovx_string_t> renderProducts;
    renderProducts.reserve(renderProductPaths.size());
    for (const auto& path : renderProductPaths) {
        renderProducts.push_back(view(path.GetString()));
    }
    const ovrtx_render_product_set_t renderProductSet{renderProducts.data(), renderProducts.size()};

    // Attach stage to renderer
    rtx(ovrtx_attach_ovstage(renderer, stage), "attach stage", *pLogger);

    //--------------------------------------------------------------------------
    // Render loop
    //--------------------------------------------------------------------------
    constexpr int frameCount = 120;
    constexpr auto frameDuration = std::chrono::seconds(1) / 60.0;
    pLogger->info(fmt::format("Running {} frames with {} render products.", frameCount, renderProducts.size()));
    for (int frame = 0; frame < frameCount; ++frame) {
        const auto frameStart = std::chrono::steady_clock::now();
        pUsdManager->onUpdateFrame(viewports, waitForLoadingTiles);
        flushTiles(stage, subsystem, ordinal);
        rtx(ovrtx_update_from_stage(renderer, ordinal), "update renderer from stage", *pLogger);

        ovrtx_step_result_handle_t result{};
        const auto step = ovrtx_step_with_stage(renderer, renderProductSet, frameDuration.count(), ordinal, &result);
        wait(renderer, step, "render frame", *pLogger);
        if (outputPath && frame == frameCount - 1) {
            // Save the last frame
            saveFrame(renderer, result, outputPath, *pLogger);
        }
        rtx(ovrtx_destroy_results(renderer, result), "release frame", *pLogger);
        std::this_thread::sleep_until(frameStart + frameDuration);
    }

    //--------------------------------------------------------------------------
    // Destroy
    //--------------------------------------------------------------------------
    pUsdManager.reset();
    pContext->waitForAsyncDestruction();
    flushTiles(stage, subsystem, ordinal);
    pContext.reset();

    rtx(ovrtx_detach_ovstage(renderer), "detach stage", *pLogger);
    rtx(ovrtx_destroy_renderer(renderer), "destroy renderer", *pLogger);
    check(ovstage_destroy_instance(stage), "destroy stage");
    check(ovstage_shutdown(), "shut down ovstage");

    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    auto pLogger = std::make_shared<BasicLogger>();
    try {
        return run(argc, argv, pLogger);
    } catch (const std::runtime_error& e) {
        pLogger->error("{}", e.what());
        return 1;
    }
}
