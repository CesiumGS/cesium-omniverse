#include "Application.h"

#include <CesiumImage/ImageAsset.h>
#include <CesiumImage/ImageManipulation.h>
#include <CesiumUtility/ScopeGuard.h>
#include <fmt/format.h>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <ovrtx/ovrtx_config.h>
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
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdUtils/stageCache.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace cesium::omniverse::demo {
namespace {
const pxr::GfVec2i defaultResolution(1920, 1080);

ovx_string_t view(std::string_view s) {
    return {s.data(), s.size()};
}

void check(cesium_result_t result) {
    if (result != CESIUM_SUCCESS) {
        throw std::runtime_error(cesium_get_last_error());
    }
}

pxr::UsdStageRefPtr findStage(long id) {
    auto stage = pxr::UsdUtilsStageCache::Get().Find(pxr::UsdStageCache::Id::FromLongInt(id));
    if (!stage) {
        throw std::runtime_error("USD stage is no longer cached");
    }
    return stage;
}

[[noreturn]] void fail(std::string_view what, ovx_string_t detail) {
    const auto message = detail.ptr ? std::string_view(detail.ptr, detail.length) : std::string_view{};
    throw std::runtime_error(fmt::format("{}: {}", what, message));
}

void check(ovstage_api_status_t status, std::string_view what) {
    if (status != OVSTAGE_OK) {
        fail(what, ovstage_get_last_error());
    }
}

void wait(ovstage_instance_t* stage, ovstage_enqueue_result_t op, std::string_view what) {
    check(op.status, what);
    ovstage_op_wait_result_t result{};
    CesiumUtility::ScopeGuard release([&] {
        if (ovstage_release_op(stage, op.op_index) != OVSTAGE_OK) {
            fmt::print(stderr, "Failed to release Ovstage operation\n");
        }
    });
    check(ovstage_wait_op(stage, op.op_index, OVSTAGE_TIMEOUT_INFINITE, &result), what);
    if (result.error_op_id_count) {
        fail(what, ovstage_get_last_op_error(stage, result.error_op_ids[0]));
    }
}

void wait(ovstage_instance_t* stage, ovstage_population_enqueue_result_t op, std::string_view what) {
    ovstage_population_op_wait_result_t result{};
    if (op.status != OVSTAGE_OK ||
        ovstage_population_wait_op(stage, op.op_index, OVSTAGE_TIMEOUT_INFINITE, &result) != OVSTAGE_OK) {
        fail(what, ovstage_population_get_last_error());
    }
    if (result.error_op_id_count) {
        fail(what, ovstage_population_get_last_op_error(result.error_op_ids[0]));
    }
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

template <typename Action> void cleanup(Action action) {
    try {
        action();
    } catch (const std::runtime_error& e) {
        fmt::print(stderr, "{}\n", e.what());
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

void updateViewerProjection(cesium_viewport_t& viewport, pxr::GfCamera lens) {
    // OVRTX keeps horizontal FOV fixed as the framebuffer aspect ratio changes.
    const auto aspect = static_cast<float>(viewport.width) / static_cast<float>(viewport.height);
    lens.SetVerticalAperture(lens.GetHorizontalAperture() / aspect);
    std::copy_n(lens.GetFrustum().ComputeProjectionMatrix().GetArray(), 16, viewport.projection);
}

void addViewport(
    std::vector<cesium_viewport_t>& viewports,
    const pxr::UsdPrim& cameraPrim,
    const pxr::GfVec2i& resolution) {
    const pxr::UsdGeomCamera camera(cameraPrim);
    if (!camera || resolution[0] <= 0 || resolution[1] <= 0) {
        fmt::print(stderr, "Skipping Cesium viewport with invalid camera or resolution.\n");
        return;
    }

    auto lens = camera.GetCamera(pxr::UsdTimeCode(0.0));
    if (lens.GetProjection() != pxr::GfCamera::Perspective) {
        fmt::print(stderr, "Skipping non-perspective Cesium camera {}\n", cameraPrim.GetPath().GetString());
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
    auto& viewport = viewports.emplace_back();
    // USD's row-vector matrices have the same storage order as column-vector GLM matrices.
    std::copy_n(frustum.ComputeViewMatrix().GetArray(), 16, viewport.view);
    std::copy_n(frustum.ComputeProjectionMatrix().GetArray(), 16, viewport.projection);
    viewport.width = static_cast<uint32_t>(resolution[0]);
    viewport.height = static_cast<uint32_t>(resolution[1]);
}

void commit(ovstage_instance_t* stage, ovstage_ordinal_t ordinal) {
    const ovstage_write_floor_desc_t seal{ordinal, OVSTAGE_SCOPE_ALL, nullptr, 0};
    wait(stage, ovstage_advance_write_floor(stage, &seal), "seal");
}

void queryPrim(ovstage_instance_t* stage, std::string_view primPath, ovstage_query_handle_t& query) {
    auto path = view(primPath);
    ovstage_predicate_t predicate{};
    predicate.attribute.string = view("usd-path");
    predicate.op = OVSTAGE_FILTER_OP_IN;
    predicate.values = &path;
    predicate.value_count = 1;
    ovstage_filter_t filter{};
    filter.predicates = &predicate;
    filter.count = 1;
    wait(stage, ovstage_query(stage, &filter, nullptr, 0, &query), "query prim");
    ovstage_query_result_t result{};
    check(ovstage_fetch_query_result(stage, query, OVSTAGE_TIMEOUT_INFINITE, &result), "find prim");
    const auto count = result.total_prim_count;
    check(ovstage_release_query_result(stage, &result), "release query result");
    if (count != 1) {
        throw std::runtime_error(fmt::format("Expected one Ovstage prim at {}", primPath));
    }
}

void writeAttribute(
    ovstage_instance_t* stage,
    ovstage_query_handle_t query,
    ovstage_ordinal_t ordinal,
    std::string_view name,
    void* value,
    DLDataType type,
    ovstage_attribute_semantic_t semantic) {
    int64_t shape = 1;
    DLTensor tensor{};
    tensor.data = value;
    tensor.device = {kDLCPU, 0};
    tensor.ndim = 1;
    tensor.shape = &shape;
    tensor.dtype = type;
    ovstage_write_data_t data{};
    data.tensors = &tensor;
    data.tensor_count = 1;
    data.semantic = semantic;
    ovx_token_or_string_t attribute{};
    attribute.string = view(name);
    wait(stage, ovstage_write_attribute(stage, query, attribute, ordinal, data, OVSTAGE_PRIM_MODE_UPSERT), name);
}

} // namespace

Frame::Frame(ovrtx_renderer_t* renderer, ovrtx_step_result_handle_t result)
    : _renderer(renderer)
    , _result(result) {}

Frame::Frame(Frame&& other) noexcept
    : _renderer(other._renderer)
    , _result(std::exchange(other._result, OVRTX_INVALID_STEP_RESULT_HANDLE)) {}

Frame::~Frame() {
    if (_result != OVRTX_INVALID_STEP_RESULT_HANDLE) {
        cleanup([&] { rtx(ovrtx_destroy_results(_renderer, _result), "release frame"); });
    }
}

ColorOutput Frame::getColorOutput() const {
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
                    return {var.output_handle, {product.render_product_path.ptr, product.render_product_path.length}};
                }
            }
        }
    }
    throw std::runtime_error("No LdrColor output");
}

void Frame::withColorOutput(
    ovrtx_map_device_type_t device,
    const std::function<void(const ovrtx_render_var_output_t&)>& read) const {
    ovrtx_map_output_description_t desc{};
    desc.device_type = device;
    ovrtx_render_var_output_t mapped{};
    rtx(ovrtx_map_render_var_output(_renderer, getColorOutput().handle, &desc, ovrtx_timeout_infinite, &mapped),
        "map frame");
    auto unmap = [&] { rtx(ovrtx_unmap_render_var_output(_renderer, mapped.map_handle, {}), "unmap frame"); };
    CesiumUtility::ScopeGuard guard([&] { cleanup(unmap); });
    read(mapped);
    guard.release();
    unmap();
}

void Frame::savePng(const std::filesystem::path& path) const {
    CesiumImage::ImageAsset image;
    withColorOutput(OVRTX_MAP_DEVICE_TYPE_CPU, [&](const ovrtx_render_var_output_t& mapped) {
        const auto* tensor = mapped.num_tensors == 1 ? mapped.tensors[0].dl : nullptr;
        if (!tensor || !tensor->data || tensor->ndim != 3 || !tensor->shape || tensor->shape[2] != 4 ||
            tensor->dtype.bits != 8 || tensor->dtype.lanes != 1 || tensor->dtype.code != kDLUInt ||
            (tensor->strides && (tensor->strides[1] != 4 || tensor->strides[2] != 1))) {
            throw std::runtime_error("save frame: Expected RGBA8 output");
        }

        image.width = static_cast<int32_t>(tensor->shape[1]);
        image.height = static_cast<int32_t>(tensor->shape[0]);
        const size_t rowBytes = static_cast<size_t>(image.width) * 4;
        image.pixelData.resize(rowBytes * static_cast<size_t>(image.height));
        const auto* pixels = static_cast<const std::byte*>(tensor->data) + tensor->byte_offset;
        const auto stride = tensor->strides ? tensor->strides[0] : static_cast<int64_t>(rowBytes);
        for (int32_t y = 0; y < image.height; ++y) {
            std::memcpy(image.pixelData.data() + static_cast<size_t>(y) * rowBytes, pixels + y * stride, rowBytes);
        }
    });

    const auto png = CesiumImage::ImageManipulation::savePng(image);
    if (png.empty()) {
        fail("encode PNG", view(path.string()));
    }

    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    file.close();
    if (!file) {
        fail("write PNG", view(path.string()));
    }
}

Application::Application(const std::string& usdPath)
    : Application() {
    const auto bin = ovstage_executable_dir();
    if (!bin.ptr) {
        throw std::runtime_error("Could not get executable directory");
    }
    const std::filesystem::path directory(std::string_view(bin.ptr, bin.length));

    //--------------------------------------------------------------------------
    // Register the Cesium schemas before opening USD.
    //--------------------------------------------------------------------------
    auto& registry = pxr::PlugRegistry::GetInstance();
    if (!registry.GetPluginWithName("CesiumUsdSchemas")) {
        const auto schema = directory.parent_path() / "plugins/CesiumUsdSchemas/resources/plugInfo.json";
        registry.RegisterPlugins(schema.string());
        if (!registry.GetPluginWithName("CesiumUsdSchemas")) {
            throw std::runtime_error("Could not register Cesium USD schemas from " + schema.string());
        }
    }

    //--------------------------------------------------------------------------
    // Create USD stage
    //--------------------------------------------------------------------------
    auto usdStage = pxr::UsdStage::Open(usdPath);
    if (!usdStage) {
        throw std::runtime_error(fmt::format("Could not open USD file: {}", usdPath));
    }

    _usdStageId = pxr::UsdUtilsStageCache::Get().Insert(usdStage).ToLongInt();
    const auto mdlPath = (directory / "cesium/cesium.mdl").string();
    const auto cacheDirectory = directory.string();
    const cesium_config_t config{mdlPath.c_str(), cacheDirectory.c_str()};
    check(cesium_context_create_instance(&config, &_cesium));

    //--------------------------------------------------------------------------
    // Create renderer
    //--------------------------------------------------------------------------
    auto rtxRoot = ovrtx_config_entry_binary_package_root_path(view(OVX_CONFIG_EXECUTABLE_DIR_TOKEN "/ovrtx"));
    auto rtxConfig = ovrtx_config_t{&rtxRoot, 1};
    rtx(ovrtx_register_schema_paths(&rtxConfig), "register schemas");

    fmt::print(stderr, "Creating the renderer and compiling shaders.\n");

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
    check(cesium_context_attach_stage(_cesium, _usdStageId, _stage));
    _cesiumAttached = true;

    // Find cameras and render products in USD stage
    pxr::SdfPath cameraPath;
    for (const auto& prim : usdStage->Traverse()) {
        if (prim.GetTypeName() == "RenderProduct") {
            auto& product = _products.emplace_back(prim.GetPath().GetString());
            pxr::SdfPathVector cameras;
            pxr::GfVec2i resolution;
            if (!prim.GetRelationship(pxr::TfToken("camera")).GetForwardedTargets(&cameras) || cameras.size() != 1 ||
                !prim.GetAttribute(pxr::TfToken("resolution")).Get(&resolution)) {
                fmt::print(stderr, "Cannot resolve camera or resolution for {}\n", prim.GetPath().GetString());
                continue;
            }
            product.viewportIndex = _viewports.size();
            addViewport(_viewports, usdStage->GetPrimAtPath(cameras.front()), resolution);
            if (_viewports.size() > product.viewportIndex) {
                product.cameraPath = cameras.front().GetString();
            }
        } else if (prim.GetTypeName() == "Camera" && cameraPath.IsEmpty()) {
            cameraPath = prim.GetPath();
        }
    }

    // Add default render product if none exist
    if (_products.empty() && !cameraPath.IsEmpty()) {
        pxr::SdfPath renderProductPath("/CesiumRenderProduct");
        for (int i = 1; usdStage->GetPrimAtPath(renderProductPath); ++i) {
            renderProductPath = pxr::SdfPath(fmt::format("/CesiumRenderProduct{}", i));
        }
        addRenderProduct(_stage, renderProductPath, cameraPath, _ordinal);
        addViewport(_viewports, usdStage->GetPrimAtPath(cameraPath), defaultResolution);
        _products.emplace_back(renderProductPath.GetString(), _viewports.empty() ? "" : cameraPath.GetString());
    }

    // Commit the stage prior to render loop
    commit(_stage, _ordinal);

    //--------------------------------------------------------------------------
    // Initialize renderer
    //--------------------------------------------------------------------------
    _renderProducts.reserve(_products.size());
    for (const auto& product : _products) {
        _renderProducts.push_back(view(product.path));
    }
    rtx(ovrtx_attach_ovstage(_renderer, _stage), "attach stage");
    _attached = true;
}

Camera Application::enableCameraControl(std::string_view productPath) {
    if (_cameraQuery != OVSTAGE_INVALID_QUERY_HANDLE) {
        throw std::runtime_error("Camera control is already enabled");
    }
    const auto selected = std::find_if(
        _products.begin(), _products.end(), [&](const RenderProduct& product) { return product.path == productPath; });
    if (selected == _products.end() || selected->cameraPath.empty()) {
        throw std::runtime_error(fmt::format("No perspective camera for render product {}", productPath));
    }
    const auto stage = findStage(_usdStageId);
    const pxr::UsdGeomCamera camera(stage->GetPrimAtPath(pxr::SdfPath(selected->cameraPath)));
    const auto time = pxr::UsdTimeCode(0.0);
    const auto metersPerUnit = pxr::UsdGeomGetStageMetersPerUnit(stage);
    if (!std::isfinite(metersPerUnit) || metersPerUnit <= 0.0) {
        throw std::runtime_error("Invalid stage metersPerUnit");
    }
    const bool zUp = pxr::UsdGeomGetStageUpAxis(stage) == pxr::UsdGeomTokens->z;
    if (!camera.GetResetXformStack()) {
        const auto parent = glm::make_mat4(camera.ComputeParentToWorldTransform(time).GetArray());
        if (glm::determinant(parent) == 0.0) {
            throw std::runtime_error("Camera parent transform is not invertible");
        }
        _worldToParent = glm::affineInverse(parent);
    }

    queryPrim(_stage, selected->cameraPath, _cameraQuery);
    queryPrim(_stage, selected->path, _productQuery);
    _activeProduct = &*selected;
    updateViewerProjection(_viewports[selected->viewportIndex], camera.GetCamera(time));
    for (const auto& product : _products) {
        if (product.cameraPath == selected->cameraPath) {
            _controlledViewports.push_back(product.viewportIndex);
        }
    }
    return {
        glm::affineInverse(glm::make_mat4(_viewports[selected->viewportIndex].view)),
        zUp ? glm::dvec3(0, 0, 1) : glm::dvec3(0, 1, 0),
        metersPerUnit};
}

void Application::setCameraTransform(const glm::dmat4& cameraToWorld) {
    if (_cameraQuery == OVSTAGE_INVALID_QUERY_HANDLE) {
        throw std::runtime_error("Camera control is not enabled");
    }
    const auto viewMatrix = glm::affineInverse(cameraToWorld);
    for (const auto index : _controlledViewports) {
        std::copy_n(glm::value_ptr(viewMatrix), 16, _viewports[index].view);
    }
    // Cesium uses a world-space view, but Ovstage composes omni:xform with the parent.
    _pendingCameraTransform = _worldToParent * cameraToWorld;
}

void Application::resizeRenderProduct(int width, int height) {
    if (!_activeProduct || width <= 0 || height <= 0) {
        throw std::runtime_error("Resizing requires an active render product and positive dimensions");
    }
    auto& viewport = _viewports[_activeProduct->viewportIndex];
    if (viewport.width == static_cast<uint32_t>(width) && viewport.height == static_cast<uint32_t>(height)) {
        return;
    }
    const auto stage = findStage(_usdStageId);
    const pxr::UsdGeomCamera camera(stage->GetPrimAtPath(pxr::SdfPath(_activeProduct->cameraPath)));
    viewport.width = static_cast<uint32_t>(width);
    viewport.height = static_cast<uint32_t>(height);
    updateViewerProjection(viewport, camera.GetCamera(pxr::UsdTimeCode(0.0)));
    _pendingResolution = glm::ivec2(width, height);
}

void Application::flushStage() {
    ++_ordinal;
    if (_pendingCameraTransform) {
        static_assert(sizeof(glm::dmat4) == 16 * sizeof(double));
        writeAttribute(
            _stage,
            _cameraQuery,
            _ordinal,
            "omni:xform",
            &*_pendingCameraTransform,
            {kDLFloat, 64, 16},
            OVSTAGE_SEMANTIC_MATRIX);
        _pendingCameraTransform.reset();
    }
    if (_pendingResolution) {
        static_assert(sizeof(glm::ivec2) == 2 * sizeof(int32_t));
        writeAttribute(
            _stage,
            _productQuery,
            _ordinal,
            "resolution",
            &*_pendingResolution,
            {kDLInt, 32, 2},
            OVSTAGE_SEMANTIC_NONE);
        _pendingResolution.reset();
    }
    check(cesium_context_flush(_cesium, _ordinal));
    commit(_stage, _ordinal);
}

Frame Application::renderFrame(
    double deltaSeconds,
    bool waitForLoadingTiles,
    const std::function<void()>& whileRendering) {
    check(cesium_context_update(_cesium, _viewports.data(), _viewports.size(), waitForLoadingTiles));
    flushStage();
    rtx(ovrtx_update_from_stage(_renderer, _ordinal), "update renderer from stage");

    const ovrtx_render_product_set_t products{_renderProducts.data(), _renderProducts.size()};
    ovrtx_step_result_handle_t result{};
    const auto step = ovrtx_step_with_stage(_renderer, products, deltaSeconds, _ordinal, &result);
    CesiumUtility::ScopeGuard releaseOnFailure([&] {
        if (result != OVRTX_INVALID_STEP_RESULT_HANDLE) {
            cleanup([&] { rtx(ovrtx_destroy_results(_renderer, result), "release frame"); });
        }
    });
    if (whileRendering && step.status == OVRTX_API_SUCCESS) {
        CesiumUtility::ScopeGuard drain([&] { cleanup([&] { wait(_renderer, step, "render frame"); }); });
        whileRendering();
        drain.release();
    }
    wait(_renderer, step, "render frame");
    releaseOnFailure.release();
    return Frame(_renderer, result);
}

Application::~Application() {
    if (_cesiumAttached) {
        cleanup([&] {
            check(cesium_context_detach_stage(_cesium, ++_ordinal));
            commit(_stage, _ordinal);
        });
    }
    if (_cesium) {
        cleanup([&] { check(cesium_context_destroy_instance(_cesium)); });
    }
    if (_usdStageId) {
        pxr::UsdUtilsStageCache::Get().Erase(pxr::UsdStageCache::Id::FromLongInt(_usdStageId));
    }
    if (_attached) {
        cleanup([&] { rtx(ovrtx_detach_ovstage(_renderer), "detach stage"); });
    }
    if (_renderer) {
        cleanup([&] { rtx(ovrtx_destroy_renderer(_renderer), "destroy renderer"); });
    }
    if (_stage) {
        for (auto query : {_cameraQuery, _productQuery}) {
            if (query != OVSTAGE_INVALID_QUERY_HANDLE) {
                cleanup([&] { wait(_stage, ovstage_release_query(_stage, query), "release prim query"); });
            }
        }
        cleanup([&] { check(ovstage_destroy_instance(_stage), "destroy stage"); });
    }
    if (_initialized) {
        cleanup([&] { check(ovstage_shutdown(), "shut down ovstage"); });
    }
}

} // namespace cesium::omniverse::demo
