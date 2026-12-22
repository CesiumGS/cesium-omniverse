find_package(Vulkan REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(glfw3 3.3 QUIET)
if(NOT TARGET glfw)
    include(FetchContent)
    if(POLICY CMP0135)
        cmake_policy(SET CMP0135 NEW)
    endif()
    set(GLFW_BUILD_DOCS OFF)
    set(GLFW_BUILD_EXAMPLES OFF)
    set(GLFW_BUILD_TESTS OFF)
    set(GLFW_INSTALL OFF)
    FetchContent_Declare(
        glfw
        URL https://codeload.github.com/glfw/glfw/tar.gz/refs/tags/3.4
        URL_HASH SHA256=c038d34200234d071fae9345bc455e4a8f2f544ab60150765d7704e08f3dac01)
    FetchContent_MakeAvailable(glfw)
endif()

set(INTEROP_DIR "${PROJECT_SOURCE_DIR}/extern/ovrtx/examples/c/vulkan-interop/src/cuda")
add_library(CesiumViewerInterop STATIC "${INTEROP_DIR}/cuda_kernel.cpp")
target_include_directories(CesiumViewerInterop PUBLIC "${INTEROP_DIR}")
target_link_libraries(
    CesiumViewerInterop
    PUBLIC CUDA::cuda_driver
    PRIVATE CUDA::nvrtc)

setup_demo(
    cesium-ovstage-viewer
    CesiumViewerInterop
    glfw
    Vulkan::Vulkan)
target_compile_definitions(cesium-ovstage-viewer PRIVATE GLFW_INCLUDE_NONE)
