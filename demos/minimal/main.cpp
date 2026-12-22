#include <cesium/omniverse/BasicLogger.h>
#include <cesium/omniverse/BasicTaskProcessor.h>
#include <cesium/omniverse/Context.h>
#include <cesium/omniverse/FilesystemUtil.h>
#include <cesium/omniverse/ILogger.h>
#include <cesium/omniverse/OvstageSubsystem.h>
#include <cesium/omniverse/UsdManager.h>
#include <ovrtx/ovrtx.h>
#include <ovrtx/ovrtx_config.h>
#include <ovstage/ovstage.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(push)
#pragma warning(disable : 4244 4305 4100 4201 4127 4251)
#endif

#include <pxr/base/plug/registry.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdUtils/stageCache.h>

#ifdef CESIUM_OMNI_MSVC
#pragma warning(pop)
#endif

#include <string_view>
#include <thread>

using namespace cesium::omniverse;

namespace {
ovx_string_t view(std::string_view s) {
    return {s.data(), s.size()};
}

[[noreturn]] void fail(std::string_view what, ILogger& logger, ovx_string_t detail = {}) {
    logger.error(fmt::format("{}: {}", what, std::string_view(detail.ptr ? detail.ptr : "", detail.length)));
    std::exit(1);
}

template <typename Result> void rtx(Result result, std::string_view what, ILogger& logger) {
    if (result.status != OVRTX_API_SUCCESS) {
        fail(what, logger, ovrtx_get_last_error());
    }
}

void check(ovstage_api_status_t status, std::string_view what, ILogger& logger) {
    if (status != OVSTAGE_OK) {
        fail(what, logger, ovstage_get_last_error());
    }
}

} // namespace

int main(int argc, char* argv[]) {
    // Create cesium context
    auto pLogger = std::make_shared<BasicLogger>();
    if (argc != 2) {
        pLogger->error("Usage: cesium-ovstage-minimal <usd-file>");
        return 1;
    }

    auto pTaskProcessor = std::make_shared<BasicTaskProcessor>(std::thread::hardware_concurrency());

    auto executableDirectory = FilesystemUtil::getExecutableDirectory();

    if (executableDirectory.empty()) {
        pLogger->error("Could not get executable directory");
        return 1;
    }

    auto cesiumMdlPath = executableDirectory / "cesium" / "cesium.mdl";
    auto& cesiumCacheDirectory = executableDirectory;

    auto makeSubsystem = [&cesiumMdlPath](Context* context) {
        return std::make_unique<OvstageSubsystem>(context, cesiumMdlPath);
    };

    auto pContext = std::make_unique<Context>(makeSubsystem, pLogger, pTaskProcessor, cesiumCacheDirectory);

    // Register cesium schemas and create USD stage
    const auto schemaPath = executableDirectory.parent_path() / "plugins/CesiumUsdSchemas/resources/plugInfo.json";
    auto& registry = pxr::PlugRegistry::GetInstance();
    registry.RegisterPlugins(schemaPath.string());
    if (!registry.GetPluginWithName("CesiumUsdSchemas")) {
        pLogger->error(fmt::format("Could not register Cesium USD schemas from {}", schemaPath.string()));
        return 1;
    }

    auto pUsdManager = std::make_unique<UsdManager>(pContext.get());

    auto usdStage = pxr::UsdStage::Open(argv[1]);
    if (!usdStage) {
        pLogger->error(fmt::format("Could not open USD file: {}", argv[1]));
        return 1;
    }

    auto stageId = pxr::UsdUtilsStageCache::Get().Insert(usdStage).ToLongInt();
    pUsdManager->onUsdStageChanged(stageId);

    // Create renderer
    auto rtxRoot = ovrtx_config_entry_binary_package_root_path(view(OVX_CONFIG_EXECUTABLE_DIR_TOKEN "/ovrtx"));
    auto rtxConfig = ovrtx_config_t{&rtxRoot, 1};
    rtx(ovrtx_register_schema_paths(&rtxConfig), "register schemas", *pLogger);

    pLogger->info("Creating the renderer and compiling shaders.");

    ovrtx_renderer_t* renderer = nullptr;
    rtx(ovrtx_create_renderer(&rtxConfig, &renderer), "create renderer", *pLogger);

    // Create stage
    auto stageRoot = ovstage_config_entry_binary_package_root_path(view(OVX_CONFIG_EXECUTABLE_DIR_TOKEN "/ovstage"));
    auto stageConfig = ovstage_config_t{&stageRoot, 1};

    check(ovstage_initialize(&stageConfig), "initialize ovstage", *pLogger);
    ovstage_instance_desc_t description{};
    description.name = "minimal";
    ovstage_instance_t* stage = nullptr;
    check(ovstage_create_instance(&description, &stage), "create stage", *pLogger);

    // Attach stage to renderer
    rtx(ovrtx_attach_ovstage(renderer, stage), "attach stage", *pLogger);

    return 0;
}
