#include "Presenter.h"

#include "Application.h"

#include <CesiumUtility/ScopeGuard.h>
#include <GLFW/glfw3.h>
#include <cuda_kernel.hpp>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace cesium::omniverse::demo {
namespace {

void checkCuda(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* reason = nullptr;
        cuGetErrorString(result, &reason);
        throw std::runtime_error(fmt::format("CUDA: {}", reason ? reason : "Unknown error"));
    }
}

#ifdef _WIN32
constexpr auto memoryType = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueWin32;
constexpr auto semaphoreType = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueWin32;
constexpr auto memoryExtension = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
constexpr auto semaphoreExtension = VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
#else
constexpr auto memoryType = vk::ExternalMemoryHandleTypeFlagBits::eOpaqueFd;
constexpr auto semaphoreType = vk::ExternalSemaphoreHandleTypeFlagBits::eOpaqueFd;
constexpr auto memoryExtension = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
constexpr auto semaphoreExtension = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
#endif

constexpr auto color = vk::ImageAspectFlagBits::eColor;
constexpr vk::ImageSubresourceRange colorRange(color, 0, 1, 0, 1);
constexpr auto transfer = vk::PipelineStageFlagBits::eTransfer;
constexpr auto general = vk::ImageLayout::eGeneral;
constexpr auto source = vk::ImageLayout::eTransferSrcOptimal;
constexpr auto destination = vk::ImageLayout::eTransferDstOptimal;

} // namespace

Presenter::Presenter(GLFWwindow* window)
    : _window(window) {
    checkCuda(cuCtxGetDevice(&_cudaDevice));
    CUuuid uuid{};
    if (!cuda_init(_cudaDevice, &uuid)) {
        throw std::runtime_error("Failed to use the renderer's CUDA context");
    }

    uint32_t extensionCount = 0;
    const auto extensions = glfwGetRequiredInstanceExtensions(&extensionCount);
    if (!extensions) {
        throw std::runtime_error("GLFW could not find Vulkan surface extensions");
    }
    vk::ApplicationInfo appInfo;
    appInfo.apiVersion = VK_API_VERSION_1_2;
    _instance =
        vk::raii::Instance(_context, vk::InstanceCreateInfo({}, &appInfo, 0, nullptr, extensionCount, extensions));
    VkSurfaceKHR surface{};
    if (glfwCreateWindowSurface(*_instance, _window, nullptr, &surface) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create Vulkan surface");
    }
    _surface = vk::raii::SurfaceKHR(_instance, surface);

    for (auto& gpu : _instance.enumeratePhysicalDevices()) {
        const auto properties = gpu.getProperties2<vk::PhysicalDeviceProperties2, vk::PhysicalDeviceIDProperties>();
        const auto& id = properties.get<vk::PhysicalDeviceIDProperties>();
        if (std::memcmp(id.deviceUUID.data(), uuid.bytes, VK_UUID_SIZE) == 0) {
            _gpu = std::move(gpu);
            break;
        }
    }
    if (!*_gpu) {
        throw std::runtime_error("No Vulkan GPU matches the renderer's CUDA device");
    }
    const auto families = _gpu.getQueueFamilyProperties();
    for (; _family < families.size(); ++_family) {
        if ((families[_family].queueFlags & vk::QueueFlagBits::eGraphics) &&
            _gpu.getSurfaceSupportKHR(_family, *_surface)) {
            break;
        }
    }
    if (_family == families.size()) {
        throw std::runtime_error("The renderer's GPU cannot present to this window");
    }

    const float priority = 1.0f;
    const vk::DeviceQueueCreateInfo queueInfo({}, _family, 1, &priority);
    const std::array<const char*, 3> deviceExtensions{
        {VK_KHR_SWAPCHAIN_EXTENSION_NAME, memoryExtension, semaphoreExtension}};
    const vk::PhysicalDeviceTimelineSemaphoreFeatures timeline(true);
    vk::DeviceCreateInfo deviceInfo;
    deviceInfo.setQueueCreateInfos(queueInfo).setPEnabledExtensionNames(deviceExtensions).setPNext(&timeline);
    _device = vk::raii::Device(_gpu, deviceInfo);
    _queue = _device.getQueue(_family, 0);
    _pool = _device.createCommandPool({vk::CommandPoolCreateFlagBits::eResetCommandBuffer, _family});
    _commands = std::move(_device.allocateCommandBuffers({*_pool, vk::CommandBufferLevel::ePrimary, 1}).front());
    _blitDone = _device.createFence({vk::FenceCreateFlagBits::eSignaled});
    _acquired = _device.createSemaphore({});
    createSwapchain();
    checkCuda(cuStreamCreate(&_stream, CU_STREAM_NON_BLOCKING));
}

Presenter::~Presenter() {
    if (vkDeviceWaitIdle(*_device) != VK_SUCCESS) {
        fmt::print(stderr, "Failed to wait for Vulkan presentation at shutdown\n");
    }
    if (cuStreamDestroy(_stream) != CUDA_SUCCESS) {
        fmt::print(stderr, "Failed to destroy CUDA stream\n");
    }
    cuda_cleanup();
}

void Presenter::createSwapchain() {
    _device.waitIdle();
    int width, height;
    glfwGetFramebufferSize(_window, &width, &height);
    if (width == 0 || height == 0) {
        _swapchain = nullptr;
        return;
    }
    const auto caps = _gpu.getSurfaceCapabilitiesKHR(*_surface);
    if (!(caps.supportedUsageFlags & vk::ImageUsageFlagBits::eTransferDst)) {
        throw std::runtime_error("Window surface does not support Vulkan transfers");
    }
    const auto formats = _gpu.getSurfaceFormatsKHR(*_surface);
    const auto format = std::find_if(formats.begin(), formats.end(), [](const auto& entry) {
        return entry.colorSpace == vk::ColorSpaceKHR::eSrgbNonlinear &&
               (entry.format == vk::Format::eB8G8R8A8Unorm || entry.format == vk::Format::eR8G8B8A8Unorm);
    });
    if (format == formats.end()) {
        throw std::runtime_error("No compatible 8-bit Vulkan surface format");
    }
    _extent = caps.currentExtent;
    if (_extent.width == UINT32_MAX) {
        _extent.width = std::clamp(static_cast<uint32_t>(width), caps.minImageExtent.width, caps.maxImageExtent.width);
        _extent.height =
            std::clamp(static_cast<uint32_t>(height), caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (!_extent.width || !_extent.height) {
        _swapchain = nullptr;
        return;
    }
    vk::SwapchainCreateInfoKHR info(
        {},
        *_surface,
        caps.minImageCount,
        format->format,
        format->colorSpace,
        _extent,
        1,
        vk::ImageUsageFlagBits::eTransferDst);
    info.preTransform = caps.currentTransform;
    info.oldSwapchain = *_swapchain;
    _swapchain = _device.createSwapchainKHR(info);
    _images = _swapchain.getImages();
    _presentReady.clear();
    for (size_t i = 0; i < _images.size(); ++i) {
        _presentReady.push_back(_device.createSemaphore({}));
    }
}

void Presenter::createSharedImage(int width, int height) {
    _sourceSize = vk::Offset3D(width, height, 1);
    const vk::ExternalMemoryImageCreateInfo external(memoryType);
    vk::ImageCreateInfo info(
        {},
        vk::ImageType::e2D,
        vk::Format::eR8G8B8A8Unorm,
        {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1},
        1,
        1,
        vk::SampleCountFlagBits::e1,
        vk::ImageTiling::eOptimal,
        vk::ImageUsageFlagBits::eTransferSrc);
    info.pNext = &external;
    _image = _device.createImage(info);
    const auto requirements = _image.getMemoryRequirements();
    const auto properties = _gpu.getMemoryProperties();
    uint32_t index = 0;
    for (; index < properties.memoryTypeCount; ++index) {
        if ((requirements.memoryTypeBits & (1u << index)) &&
            (properties.memoryTypes[index].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)) {
            break;
        }
    }
    if (index == properties.memoryTypeCount) {
        throw std::runtime_error("No GPU-local memory available for the viewer image");
    }
    const vk::ExportMemoryAllocateInfo exportInfo(memoryType);
    _memory = _device.allocateMemory({requirements.size, index, &exportInfo});
    _image.bindMemory(*_memory, 0);

    const vk::ExportSemaphoreCreateInfo exportSemaphore(semaphoreType);
    const vk::SemaphoreTypeCreateInfo timeline(vk::SemaphoreType::eTimeline, 0, &exportSemaphore);
    _copyDone = _device.createSemaphore({{}, &timeline});

    // Release the shared image to CUDA before its first write.
    _commands.begin({});
    const vk::ImageMemoryBarrier release(
        {}, {}, vk::ImageLayout::eUndefined, general, _family, VK_QUEUE_FAMILY_EXTERNAL, *_image, colorRange);
    _commands.pipelineBarrier(
        vk::PipelineStageFlagBits::eTopOfPipe, vk::PipelineStageFlagBits::eBottomOfPipe, {}, {}, {}, release);
    _commands.end();
    _queue.submit(vk::SubmitInfo().setCommandBuffers(*_commands), nullptr);
    _queue.waitIdle();

#ifdef _WIN32
    auto memory = _device.getMemoryWin32HandleKHR({*_memory, memoryType});
    CesiumUtility::ScopeGuard closeMemory([&] { CloseHandle(memory); });
    auto semaphore = _device.getSemaphoreWin32HandleKHR({*_copyDone, semaphoreType});
    CesiumUtility::ScopeGuard closeSemaphore([&] { CloseHandle(semaphore); });
#else
    auto memory = _device.getMemoryFdKHR({*_memory, memoryType});
    auto semaphore = _device.getSemaphoreFdKHR({*_copyDone, semaphoreType});
#endif
    if (!cuda_import_vulkan_image(0, memory, requirements.size, width, height, CudaImageFormat::UInt8_4) ||
        !cuda_import_timeline_semaphore(semaphore)) {
        throw std::runtime_error("Failed to import Vulkan image or semaphore into CUDA");
    }
}

void Presenter::recordBlit(uint32_t index) {
    _commands.begin({});
    const std::array<vk::ImageMemoryBarrier, 2> acquire{
        {vk::ImageMemoryBarrier(
             {},
             vk::AccessFlagBits::eTransferRead,
             general,
             source,
             VK_QUEUE_FAMILY_EXTERNAL,
             _family,
             *_image,
             colorRange),
         vk::ImageMemoryBarrier(
             {},
             vk::AccessFlagBits::eTransferWrite,
             vk::ImageLayout::eUndefined,
             destination,
             VK_QUEUE_FAMILY_IGNORED,
             VK_QUEUE_FAMILY_IGNORED,
             _images[index],
             colorRange)}};
    _commands.pipelineBarrier(transfer, transfer, {}, {}, {}, acquire);

    // The swapchain can temporarily differ from the rendered size during a resize.
    const auto scale = std::min(double(_extent.width) / _sourceSize.x, double(_extent.height) / _sourceSize.y);
    const auto width = static_cast<int32_t>(std::round(scale * _sourceSize.x));
    const auto height = static_cast<int32_t>(std::round(scale * _sourceSize.y));
    const auto x = (static_cast<int32_t>(_extent.width) - width) / 2;
    const auto y = (static_cast<int32_t>(_extent.height) - height) / 2;
    if (width != static_cast<int32_t>(_extent.width) || height != static_cast<int32_t>(_extent.height)) {
        _commands.clearColorImage(_images[index], destination, vk::ClearColorValue(0.0f, 0.0f, 0.0f, 1.0f), colorRange);
        const vk::MemoryBarrier cleared(vk::AccessFlagBits::eTransferWrite, vk::AccessFlagBits::eTransferWrite);
        _commands.pipelineBarrier(transfer, transfer, {}, cleared, {}, {});
    }
    vk::ImageBlit blit;
    blit.srcSubresource = blit.dstSubresource = vk::ImageSubresourceLayers(color, 0, 0, 1);
    blit.srcOffsets[1] = _sourceSize;
    blit.dstOffsets[0] = vk::Offset3D(x, y, 0);
    blit.dstOffsets[1] = vk::Offset3D(x + width, y + height, 1);
    _commands.blitImage(*_image, source, _images[index], destination, blit, vk::Filter::eLinear);
    const std::array<vk::ImageMemoryBarrier, 2> release{
        {vk::ImageMemoryBarrier(
             vk::AccessFlagBits::eTransferRead,
             {},
             source,
             general,
             _family,
             VK_QUEUE_FAMILY_EXTERNAL,
             *_image,
             colorRange),
         vk::ImageMemoryBarrier(
             vk::AccessFlagBits::eTransferWrite,
             {},
             destination,
             vk::ImageLayout::ePresentSrcKHR,
             VK_QUEUE_FAMILY_IGNORED,
             VK_QUEUE_FAMILY_IGNORED,
             _images[index],
             colorRange)}};
    _commands.pipelineBarrier(transfer, vk::PipelineStageFlagBits::eBottomOfPipe, {}, {}, {}, release);
    _commands.end();
}

bool Presenter::present(const Frame& frame) {
    if (!*_swapchain) {
        createSwapchain();
        if (!*_swapchain) {
            glfwWaitEventsTimeout(0.1);
            return false;
        }
    }
    // One shared image: finish the previous Vulkan read before CUDA overwrites it.
    if (_device.waitForFences(*_blitDone, true, UINT64_MAX) != vk::Result::eSuccess) {
        throw std::runtime_error("Failed to wait for the previous frame");
    }
    frame.withColorOutput(OVRTX_MAP_DEVICE_TYPE_CUDA_ARRAY, [&](const ovrtx_render_var_output_t& output) {
        const auto* tensor = output.num_tensors == 1 ? output.tensors[0].dl : nullptr;
        if (!tensor || !tensor->data || !tensor->shape || tensor->ndim < 2 || tensor->device.device_type != kDLCUDA ||
            tensor->device.device_id != _cudaDevice) {
            throw std::runtime_error("Expected a CUDA LdrColor image on the presentation GPU");
        }
        auto array = static_cast<CUarray>(tensor->data);
        CUDA_ARRAY3D_DESCRIPTOR desc{};
        checkCuda(cuArray3DGetDescriptor(&desc, array));
        if (desc.Format != CU_AD_FORMAT_UNSIGNED_INT8 || desc.NumChannels != 4 || !desc.Width || !desc.Height) {
            throw std::runtime_error("Expected an RGBA8 LdrColor image");
        }
        const auto width = static_cast<int>(desc.Width);
        const auto height = static_cast<int>(desc.Height);
        if (!*_image || _sourceSize.x != width || _sourceSize.y != height) {
            if (*_image) {
                // The blit fence and synchronous CUDA copy have retired both users of the old image.
                cuda_cleanup();
                _timeline = 0;
            }
            createSharedImage(width, height);
        }
        if (output.cuda_sync.wait_event) {
            checkCuda(cuStreamWaitEvent(_stream, reinterpret_cast<CUevent>(output.cuda_sync.wait_event), 0));
        }
        if (!cuda_copy_array_to_surface(0, array, width, height, CudaImageFormat::UInt8_4, _stream)) {
            throw std::runtime_error("Failed to copy LdrColor to the shared image");
        }
        const bool signaled = cuda_signal_timeline(++_timeline, _stream);
        checkCuda(cuStreamSynchronize(_stream));
        if (!signaled) {
            throw std::runtime_error("Failed to signal the Vulkan presentation semaphore");
        }
    });

    try {
        const auto [status, index] = _swapchain.acquireNextImage(UINT64_MAX, *_acquired, nullptr);
        recordBlit(index);
        const std::array<vk::Semaphore, 2> waits{{*_acquired, *_copyDone}};
        const std::array<vk::PipelineStageFlags, 2> stages{{transfer, transfer}};
        const std::array<uint64_t, 2> values{{0, _timeline}};
        const uint64_t binary = 0;
        vk::TimelineSemaphoreSubmitInfo timeline;
        timeline.setWaitSemaphoreValues(values).setSignalSemaphoreValues(binary);
        vk::SubmitInfo submit;
        submit.setPNext(&timeline)
            .setWaitSemaphores(waits)
            .setWaitDstStageMask(stages)
            .setCommandBuffers(*_commands)
            .setSignalSemaphores(*_presentReady[index]);
        _device.resetFences(*_blitDone);
        _queue.submit(submit, *_blitDone);
        const auto presented = _queue.presentKHR(vk::PresentInfoKHR(*_presentReady[index], *_swapchain, index));
        if (status == vk::Result::eSuboptimalKHR || presented == vk::Result::eSuboptimalKHR) {
            createSwapchain();
        }
    } catch (const vk::OutOfDateKHRError&) {
        createSwapchain();
        return false;
    }
    return true;
}

} // namespace cesium::omniverse::demo
