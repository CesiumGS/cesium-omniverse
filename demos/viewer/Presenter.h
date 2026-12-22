#pragma once

#ifdef _WIN32
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <cuda.h>
#include <vulkan/vulkan_raii.hpp>

#include <vector>

struct GLFWwindow;

namespace cesium::omniverse::demo {

class Frame;

class Presenter {
  public:
    explicit Presenter(GLFWwindow* window);
    ~Presenter();
    Presenter(const Presenter&) = delete;
    Presenter& operator=(const Presenter&) = delete;

    [[nodiscard]] bool present(const Frame& frame);

  private:
    void createSwapchain();
    void createSharedImage(int width, int height);
    void recordBlit(uint32_t index);

    GLFWwindow* _window;
    vk::raii::Context _context;
    vk::raii::Instance _instance{nullptr};
    vk::raii::SurfaceKHR _surface{nullptr};
    vk::raii::PhysicalDevice _gpu{nullptr};
    uint32_t _family = 0;
    vk::raii::Device _device{nullptr};
    vk::raii::Queue _queue{nullptr};
    vk::raii::CommandPool _pool{nullptr};
    vk::raii::CommandBuffer _commands{nullptr};
    vk::raii::SwapchainKHR _swapchain{nullptr};
    vk::Extent2D _extent;
    std::vector<vk::Image> _images;
    std::vector<vk::raii::Semaphore> _presentReady;
    vk::raii::Semaphore _acquired{nullptr};
    vk::raii::Fence _blitDone{nullptr};
    vk::raii::DeviceMemory _memory{nullptr};
    vk::raii::Image _image{nullptr};
    vk::Offset3D _sourceSize;
    vk::raii::Semaphore _copyDone{nullptr};
    uint64_t _timeline = 0;
    CUdevice _cudaDevice = 0;
    CUstream _stream = nullptr;
};

} // namespace cesium::omniverse::demo
