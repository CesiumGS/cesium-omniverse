#include "cesium/omniverse/BasicLogger.h"
#include "cesium/omniverse/BasicTaskProcessor.h"
#include "cesium/omniverse/FilesystemUtil.h"

#include <cesium/omniverse/Context.h>
#include <cesium/omniverse/ILogger.h>
#include <cesium/omniverse/OvstageSubsystem.h>
#include <cesium/omniverse/UsdManager.h>
#include <ovrtx/ovrtx.h>
#include <ovrtx/ovrtx_config.h>
#include <ovstage/ovstage.h>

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

int main() {
    // Create context (Cesium)
    auto pLogger = std::make_shared<BasicLogger>();
    auto pTaskProcessor = std::make_shared<BasicTaskProcessor>(std::thread::hardware_concurrency());

    auto executableDirectory = FilesystemUtil::getExecutableDirectory();

    if (executableDirectory.empty()) {
        pLogger->error("Could not get executable directory");
        return 1;
    }

    auto cesiumMdlPath = executableDirectory / "cesium" / "cesium.mdl";
    auto& cesiumCacheDirectory = executableDirectory;

    auto makeUsdManager = [](Context* /* context */) { return nullptr; };
    auto makeSubsystem = [&cesiumMdlPath](Context* context) {
        return std::make_unique<OvstageSubsystem>(context, cesiumMdlPath);
    };

    auto pContext =
        std::make_unique<Context>(makeUsdManager, makeSubsystem, pLogger, pTaskProcessor, cesiumCacheDirectory);

    // Create RTX renderer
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
