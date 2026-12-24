# Minimal Ovstage demo

Run the `cesium-ovstage-minimal` target with a USD scene containing a perspective camera and a Cesium tileset:

```sh
build-debug/bin/cesium-ovstage-minimal scene.usda --output frame.png
```

The demo renders 120 frames. Tiles stream progressively by default. Pass `--wait-for-loading-tiles` to wait for the current view's tiles before rendering. The optional `--output` saves the first available `LdrColor` output from the last frame.

The [shared demo application](../common/Application.cpp) owns OpenUSD, Ovstage and OVRTX. Both demos use only [CesiumOmniverseOvstage.h](../../include/cesium/omniverse/CesiumOmniverseOvstage.h) for Cesium streaming. The minimal demo controls frame timing and output. Each frame owns its RTX results and must be released before application shutdown.

The application registers `CesiumUsdSchemas` before opening USD. If the plugin is not already registered, the demos load `../plugins/CesiumUsdSchemas/resources/plugInfo.json` relative to the executable. Context creation does not register schemas. Attachment returns `CESIUM_ERROR_USD` if the tileset schema is unavailable.

Insert the application-owned USD stage into the shared `UsdUtilsStageCache` and attach its ID and the populated Ovstage instance. Both must remain live until detach. Each frame, update Cesium with the camera views, flush at the same writable ordinal as the camera changes, then commit and render. On shutdown, detach at a fresh ordinal and commit the removals before erasing the cache entry. A detached context can be reused.

Both `mdl_path` and `cache_directory` are required. The demos pass `cesium/cesium.mdl` and the cache directory `.` relative to the executable. For the `ovstage` install component, set `mdl_path` to the installed `share/cesium.mdl` and choose a writable `cache_directory`.

The demo uses authored render products or creates a 1920x1080 product for the first camera. Cameras are sampled at time zero. The scene needs lighting.

The build copies `cesium/cesium.mdl` beside the executable. Streamed triangle meshes use glTF base color textures and factors, vertex colors, metallic, roughness and emissive factors, alpha modes, and tileset display color and opacity. The demo writes the glTF `doubleSided` flag, but the current RTX renderer also draws back faces when it is false.

Raster overlays support up to 16 imagery layers and 16 clipping layers per material. Runtime textures use uncompressed 8-bit image data without mipmaps. Point clouds and custom USD material graphs for streamed meshes are not supported.

## Using the installed SDK

See [Using the Ovstage SDK in your application](../../docs/ovstage/README.md) for installation instructions, a standalone CMake example, and the stage lifecycle.
