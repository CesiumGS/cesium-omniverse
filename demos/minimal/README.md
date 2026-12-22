# Minimal Ovstage demo

Run the `cesium-ovstage-minimal` target with a USD scene containing a perspective camera and a Cesium tileset:

```sh
build-debug/bin/cesium-ovstage-minimal scene.usda --output frame.png
```

The demo renders 120 frames. Tiles stream progressively by default. Pass `--wait-for-loading-tiles` to wait for the current view's tiles before rendering. The optional `--output` saves the first available `LdrColor` output from the last frame.

The demo uses authored render products or creates a 1920x1080 product for the first camera. Cameras are sampled at time zero. The scene needs lighting for the untextured triangle meshes. Textures, raster overlays and point clouds are not rendered.
