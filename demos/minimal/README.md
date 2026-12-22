# Minimal Ovstage demo

Run the `cesium-ovstage-minimal` target with a USD scene containing a perspective camera and a Cesium tileset:

```sh
build-debug/bin/cesium-ovstage-minimal scene.usda --output frame.png
```

The demo renders 120 frames. Tiles stream progressively by default. Pass `--wait-for-loading-tiles` to wait for the current view's tiles before rendering. The optional `--output` saves the first available `LdrColor` output from the last frame.

The [shared demo application](../common/Application.h) manages scene loading, streaming, rendering and shutdown. The minimal demo controls frame timing and output. Each returned frame owns its RTX results and must be released before the next frame or application shutdown.

The demo uses authored render products or creates a 1920x1080 product for the first camera. Cameras are sampled at time zero. The scene needs lighting.

The build copies `cesium/cesium.mdl` beside the executable. Streamed triangle meshes use glTF base color textures and factors, vertex colors, metallic, roughness and emissive factors, alpha modes, and tileset display color and opacity. The demo writes the glTF `doubleSided` flag, but the current RTX renderer also draws back faces when it is false.

Raster overlays support up to 16 imagery layers and 16 clipping layers per material. Runtime textures use uncompressed 8-bit image data without mipmaps. Point clouds and custom USD material graphs for streamed meshes are not supported.
