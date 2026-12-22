# Ovstage viewer

Enable the optional viewer in an existing build directory:

```sh
cmake -S . -B build-debug -DCESIUM_OMNI_ENABLE_VIEWER=ON
cmake --build build-debug --target cesium-ovstage-viewer
build-debug/bin/cesium-ovstage-viewer scene.usda
```

The viewer requires the CUDA Toolkit (driver API and NVRTC), Vulkan headers including Vulkan-Hpp, and an NVIDIA GPU that can present to the display. CMake uses installed GLFW 3.3 or newer, or downloads GLFW 3.4. For an X11-only build of GLFW, add `-DGLFW_BUILD_WAYLAND=OFF`.

The first launch can take several minutes to compile RTX shaders before the window opens. The viewer streams tiles progressively and displays the first `LdrColor` output in a resizable window that starts at 1280x720. It uses the scene's camera at time zero. If the scene has no render product, it uses the first camera, as in the [minimal demo](../minimal/README.md).

The displayed render product follows the framebuffer size in pixels, overriding its authored resolution at runtime. Resizing preserves the horizontal field of view and adjusts the vertical field of view. Rendering pauses while the window is minimized.

The viewer controls the perspective camera that produced the first displayed frame. Navigation changes only the runtime scene, not the USD file.

The window title shows the average presentation rate in FPS and the current fly speed in meters per second, including the Shift boost. The speed setting is visible even when the camera is stationary.

| Input | Action |
| --- | --- |
| Right mouse drag | Look around |
| W / S | Fly forward / backward |
| A / D | Strafe left / right |
| Q / E | Move down / up along the stage's up axis |
| Shift | Hold for 10x speed |
| Scroll up / down | Increase / decrease speed (starts at 50 m/s) |
| Home | Restore the initial camera pose |
| Escape | Close the viewer |
