# Cesium Ovstage

Cesium Ovstage provides a [C API](../../include/cesium/omniverse/CesiumOmniverseOvstage.h) for streaming 3D Tiles into an ovstage instance. The application owns the ovstage instance, commits stage changes, and renders the result.

There are two ways to populate a scene:

1. The application passes a USD stage containing `Cesium*` prim types to Cesium. Cesium converts these into an internal representation and manages tile streaming with [Cesium Native](https://github.com/CesiumGs/cesium-native). Streamed geometry and materials are then populated into ovstage. This approach is essentially the same as the Kit extension. See [Cesium Omniverse Samples](https://github.com/CesiumGs/cesium-omniverse-samples) for example USD files and [cesium_schemas.usda](../../exts/cesium.usd.plugins/schemas/cesium_schemas.usda) for the full USD schema.
2. The application manages Cesium resources programmatically. **This is not yet implemented.**

The setup instructions below cover how to build Cesium Ovstage and use it in your application.


## Setup (Linux)

The host supplies both the OpenUSD and Ovstage SDKs to Cesium Ovstage. These must be compatible with the versions that Cesium Ovstage was built against:

* **OpenUSD 25.11**
* **Ovstage 0.4.0**


Follow [Developer Setup](../developer-setup/README.md) for prerequisites, then run these commands from the repository root:

```sh
export CESIUM_ROOT="$PWD/build/cesium-ovstage"
cmake -B build --preset Linux-Release
cmake --build build --target CesiumOmniverseOvstage
cmake --install build --component ovstage --prefix "$CESIUM_ROOT"

export OVSTAGE_SDK="$PWD/extern/ovstage/examples/c/_deps/ovstage-src"
export USD_ROOT="$PWD/extern/nvidia/_build/target-deps/usd/release"
export PYTHON_ROOT="$PWD/extern/nvidia/_build/target-deps/python"
export LD_LIBRARY_PATH="$CESIUM_ROOT/lib:$OVSTAGE_SDK/bin:$USD_ROOT/lib:$PYTHON_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The paths above can be replaced with those on the host system.

### Install directory

The `ovstage` component installs the following files under `$CESIUM_ROOT` on Linux:

```text
$CESIUM_ROOT/
|-- include/cesium/omniverse/
|   `-- CesiumOmniverseOvstage.h        # Public C API
|-- lib/
|   |-- libCesiumOmniverseOvstage.so    # Streaming library, including Cesium Native
|   |-- libCesiumUsdSchemas.so          # OpenUSD plugin for Cesium schema types
|   `-- cmake/CesiumOmniverseOvstage/   # CMake package for CesiumOmniverse::Ovstage
|-- plugins/CesiumUsdSchemas/resources/
|   |-- plugInfo.json                   # Register with OpenUSD before opening a scene
|   `-- generatedSchema.usda            # Cesium prim, attribute, and relationship definitions
`-- share/
    `-- cesium.mdl                      # Material for streamed tiles
```

Keep the directory layout intact when moving the installation. `plugInfo.json` locates the schema library by relative path. The host supplies OpenUSD and Ovstage separately.

### Configure your application

In an empty directory outside the repository, create `CMakeLists.txt`. The Cesium target finds Ovstage; the application links OpenUSD separately. NVIDIA's OpenUSD headers reference Python 3.12 symbols, so this example links `python3.12` even though it doesn't run Python code.

```cmake
cmake_minimum_required(VERSION 3.22)
project(CesiumExample LANGUAGES CXX)
find_package(CesiumOmniverseOvstage CONFIG REQUIRED)

add_executable(my_app main.cpp)
target_compile_features(my_app PRIVATE cxx_std_20)
target_include_directories(my_app SYSTEM PRIVATE "$ENV{USD_ROOT}/include" "$ENV{PYTHON_ROOT}/include/python3.12")
target_link_directories(my_app PRIVATE "$ENV{USD_ROOT}/lib" "$ENV{PYTHON_ROOT}/lib")
target_link_libraries(my_app PRIVATE CesiumOmniverse::Ovstage
    usd_usd usd_usdUtils usd_plug usd_tf usd_arch usd_sdf python3.12 tbb)
```

## C++ example

This example attaches an empty USD stage, runs one update without a camera, and detaches. It exercises the integration without downloading tiles or starting a renderer.

Save the following code as `main.cpp` in the same directory as `CMakeLists.txt`:

```cpp
#include <cesium/omniverse/CesiumOmniverseOvstage.h>
#include <pxr/base/plug/registry.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usdUtils/stageCache.h>
#include <iostream>
#include <stdexcept>
#include <string>

void check(cesium_result_t result) {
    if (result != CESIUM_SUCCESS) throw std::runtime_error(cesium_get_last_error());
}

void check(ovstage_api_status_t status) {
    if (status != OVSTAGE_OK) throw std::runtime_error("Ovstage operation failed");
}

void commit(ovstage_instance_t* stage, ovstage_ordinal_t ordinal) {
    ovstage_write_floor_desc_t floor{ordinal, OVSTAGE_SCOPE_ALL, nullptr, 0};
    auto op = ovstage_advance_write_floor(stage, &floor);
    check(op.status);
    ovstage_op_wait_result_t result{};
    check(ovstage_wait_op(stage, op.op_index, OVSTAGE_TIMEOUT_INFINITE, &result));
    check(ovstage_release_op(stage, op.op_index));
    if (result.error_op_id_count) throw std::runtime_error("Stage commit failed");
}

int main(int argc, char** argv) try {
    if (argc != 3) throw std::runtime_error("Usage: my_app <cesium-prefix> <ovstage-bin>");
    const std::string prefix = argv[1], bin = argv[2];
    const auto mdl = prefix + "/share/cesium.mdl";
    auto& registry = pxr::PlugRegistry::GetInstance();
    registry.RegisterPlugins(prefix + "/plugins/CesiumUsdSchemas/resources/plugInfo.json");
    auto usd = pxr::UsdStage::CreateInMemory();
    if (!usd) throw std::runtime_error("Could not create USD stage");
    auto& cache = pxr::UsdUtilsStageCache::Get();
    auto id = cache.Insert(usd);

    auto root = ovstage_config_entry_binary_package_root_path({bin.data(), bin.size()});
    ovstage_config_t settings{&root, 1};
    check(ovstage_initialize(&settings));
    ovstage_instance_desc_t desc{};
    desc.name = "example";
    ovstage_instance_t* stage = nullptr;
    check(ovstage_create_instance(&desc, &stage));

    cesium_config_t config{mdl.c_str(), "./cache"};
    cesium_context_t* context = nullptr;
    check(cesium_context_create_instance(&config, &context));
    check(cesium_context_attach_stage(context, id.ToLongInt(), stage));

    ovstage_ordinal_t ordinal = 1;
    check(cesium_context_update(context, nullptr, 0, false));
    check(cesium_context_flush(context, ordinal));
    commit(stage, ordinal);

    check(cesium_context_detach_stage(context, ++ordinal));
    commit(stage, ordinal);
    check(cesium_context_destroy_instance(context));
    cache.Erase(id);
    check(ovstage_destroy_instance(stage));
    check(ovstage_shutdown());
    std::cout << "Stage updated and detached\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
```

Build and run from the example directory in the same shell:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH="$CESIUM_ROOT;$OVSTAGE_SDK"
cmake --build build
mkdir -p cache
./build/my_app "$CESIUM_ROOT" "$OVSTAGE_SDK/bin"
```

## Demo applications

- [Minimal](../../demos/minimal/README.md) renders a USD scene headlessly for 120 frames and can save the final frame as a PNG.
- [Viewer](../../demos/viewer/README.md) opens an interactive window and streams tiles as you fly around the scene.

Both demos use the same [stage and rendering code](../../demos/common/Application.cpp). When integrating a real scene:

- Register the schemas **before** calling `pxr::UsdStage::Open`. Populate Ovstage from the same file and wait for completion before attaching.
- Each frame, pass `views.data()` and `views.size()` instead of `nullptr, 0`. Each `cesium_viewport_t` needs positive pixel dimensions and column-major view and projection matrices.
- Use a fresh writable ordinal each frame. Flush Cesium and write camera changes at that ordinal, then commit once and render. Detach and commit removals before releasing either stage, including during error cleanup.
