#include "Application.h"

#include <fmt/format.h>

#include <chrono>
#include <stdexcept>
#include <string_view>
#include <thread>

using namespace cesium::omniverse;

int main(int argc, char* argv[]) {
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
            fmt::print(stderr, "Unexpected argument: {}\n", arg);
            return 1;
        }
    }
    if (!usdPath || (outputPath && !std::string_view(outputPath).ends_with(".png"))) {
        fmt::print(
            stderr, "Usage: cesium-ovstage-minimal <usd-file> [--wait-for-loading-tiles] [--output frame.png]\n");
        return 1;
    }

    try {
        demo::Application app(usdPath);
        constexpr int frameCount = 120;
        constexpr auto frameDuration = std::chrono::seconds(1) / 60.0;
        fmt::print(stderr, "Running {} frames with {} render products.\n", frameCount, app.getRenderProductCount());
        for (int i = 0; i < frameCount; ++i) {
            const auto frameStart = std::chrono::steady_clock::now();
            {
                const auto frame = app.renderFrame(frameDuration.count(), waitForLoadingTiles);
                if (outputPath && i == frameCount - 1) {
                    frame.savePng(outputPath);
                }
            }
            std::this_thread::sleep_until(frameStart + frameDuration);
        }
    } catch (const std::runtime_error& e) {
        fmt::print(stderr, "{}\n", e.what());
        return 1;
    }
    return 0;
}
