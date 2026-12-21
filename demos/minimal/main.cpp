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

[[noreturn]] void fail(std::string_view what, const Context& context, ovx_string_t detail = {}) {
    context.getLogger()->error(
        fmt::format("{}: {}", what, std::string_view(detail.ptr ? detail.ptr : "", detail.length)));
    std::exit(1);
}

template <typename Result> void rtx(Result result, std::string_view what, const Context& context) {
    if (result.status != OVRTX_API_SUCCESS) {
        fail(what, context, ovrtx_get_last_error());
    }
}

// void check(ovstage_api_status_t status, std::string_view what, const Context& context) {
//     if (status != OVSTAGE_OK) {
//         fail(what, context, ovstage_get_last_error());
//     }
// }

// void check(ovx_api_result_t result, std::string_view what, const Context& context) {
//     if (result.status != OVX_API_SUCCESS)
//         fail(what, context, result.error);
// }

} // namespace

int main() {
    const auto pLogger = std::make_shared<BasicLogger>();
    const auto pTaskProcessor = std::make_shared<BasicTaskProcessor>(std::thread::hardware_concurrency());

    const auto executableDirectory = FilesystemUtil::getExecutableDirectory();

    if (executableDirectory.empty()) {
        pLogger->error("Could not get executable directory");
        return 1;
    }

    const auto cesiumMdlPath = executableDirectory / "cesium" / "cesium.mdl";
    const auto& cesiumCacheDirectory = executableDirectory;

    const auto makeUsdManager = [](Context* /* context */) { return nullptr; };
    const auto makeSubsystem = [&cesiumMdlPath](Context* context) {
        return std::make_unique<OvstageSubsystem>(context, cesiumMdlPath);
    };

    auto pContext =
        std::make_unique<Context>(makeUsdManager, makeSubsystem, pLogger, pTaskProcessor, cesiumCacheDirectory);

    const ovrtx_config_entry_t rtxRoot =
        ovrtx_config_entry_binary_package_root_path(view(OVX_CONFIG_EXECUTABLE_DIR_TOKEN "/ovrtx"));
    const ovrtx_config_t rtxConfig{&rtxRoot, 1};
    rtx(ovrtx_register_schema_paths(&rtxConfig), "register schemas", *pContext);

    pContext->getLogger()->info("Creating the renderer and compiling shaders.");

    return 0;
}
