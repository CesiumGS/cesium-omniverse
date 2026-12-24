#include "Application.h"
#include "CameraController.h"
#include "Presenter.h"

#include <CesiumUtility/ScopeGuard.h>
#include <GLFW/glfw3.h>
#include <cesium/omniverse/BasicLogger.h>
#include <cuda_kernel.hpp>

#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>

using namespace cesium::omniverse;

int main(int argc, char* argv[]) {
    auto pLogger = std::make_shared<BasicLogger>();
    if (argc != 2 || argv[1][0] == '-') {
        pLogger->error("Usage: cesium-ovstage-viewer <usd-file>");
        return 1;
    }

    try {
        cuda_apply_scheduling_workaround();
        demo::Application app(argv[1], pLogger);
        glfwSetErrorCallback([](int code, const char* message) { fmt::print(stderr, "GLFW {}: {}\n", code, message); });
        if (!glfwInit()) {
            throw std::runtime_error("Could not initialize GLFW");
        }
        CesiumUtility::ScopeGuard terminate([] { glfwTerminate(); });
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        constexpr auto title = "Cesium for Omniverse";
        auto* window = glfwCreateWindow(1280, 720, title, nullptr, nullptr);
        if (!window) {
            throw std::runtime_error("Could not create viewer window");
        }
        CesiumUtility::ScopeGuard destroyWindow([&] { glfwDestroyWindow(window); });
        demo::Presenter presenter(window);
        const auto camera = [&] {
            const auto frame = app.renderFrame(0.0, false);
            return app.enableCameraControl(frame.getColorOutput().productPath);
        }();
        demo::CameraController controller(window, camera);
        pLogger->info("Viewer ready. Press Escape to close.");
        using Clock = std::chrono::steady_clock;
        auto previous = Clock::now();
        auto sampleStart = previous;
        int framesPresented = 0;
        std::optional<demo::Frame> previousFrame;
        while (true) {
            glfwPollEvents();
            if (glfwWindowShouldClose(window)) {
                break;
            }
            int width, height;
            glfwGetFramebufferSize(window, &width, &height);
            if (width == 0 || height == 0 || glfwGetWindowAttrib(window, GLFW_ICONIFIED)) {
                previousFrame.reset();
                glfwWaitEvents();
                previous = Clock::now();
                sampleStart = previous;
                framesPresented = 0;
                continue;
            }
            const auto now = Clock::now();
            const auto delta = std::chrono::duration<double>(now - previous);
            previous = now;
            app.resizeRenderProduct(width, height);
            controller.update(app, delta.count());
            previousFrame.emplace(app.renderFrame(delta.count(), false, [&] {
                if (previousFrame && presenter.present(*previousFrame)) {
                    ++framesPresented;
                }
            }));
            const auto end = Clock::now();
            const auto elapsed = std::chrono::duration<double>(end - sampleStart).count();
            if (elapsed >= 0.5) {
                const auto caption = fmt::format(
                    "{} | {:.1f} FPS | {:.2f} m/s",
                    title,
                    framesPresented / elapsed,
                    controller.getSpeedMetersPerSecond());
                glfwSetWindowTitle(window, caption.c_str());
                sampleStart = end;
                framesPresented = 0;
            }
        }
    } catch (const std::runtime_error& e) {
        pLogger->error("{}", e.what());
        return 1;
    }
    return 0;
}
