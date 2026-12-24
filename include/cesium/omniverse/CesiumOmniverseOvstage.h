#ifndef CESIUM_OMNIVERSE_STAGE_H
#define CESIUM_OMNIVERSE_STAGE_H

#include <ovstage/ovstage.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(CesiumOmniverseOvstage_EXPORTS)
#define CESIUM_OVSTAGE_API __declspec(dllexport)
#else
#define CESIUM_OVSTAGE_API __declspec(dllimport)
#endif
#else
#define CESIUM_OVSTAGE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cesium_context_t cesium_context_t;

typedef enum cesium_result_t {
    CESIUM_SUCCESS = 0,
    CESIUM_ERROR_INVALID_ARGUMENT,
    CESIUM_ERROR_INVALID_STATE,
    CESIUM_ERROR_USD,
    CESIUM_ERROR_OVSTAGE,
    CESIUM_ERROR_INTERNAL
} cesium_result_t;

/** Both paths must be non-NULL, non-empty strings valid for the duration of context creation. */
typedef struct cesium_config_t {
    const char* mdl_path;        /**< Path to the Cesium MDL module. */
    const char* cache_directory; /**< Writable directory for the request cache. */
} cesium_config_t;

typedef struct cesium_viewport_t {
    double view[16];       /**< Column-major world-to-camera matrix in stage units. */
    double projection[16]; /**< Column-major camera-to-clip matrix (OpenGL convention). */
    uint32_t width;        /**< Framebuffer width in pixels. */
    uint32_t height;       /**< Framebuffer height in pixels. */
} cesium_viewport_t;

/** config and out_context must be non-NULL. Use one thread per context. */
CESIUM_OVSTAGE_API cesium_result_t
cesium_context_create_instance(const cesium_config_t* config, cesium_context_t** out_context);

/** The application must register CesiumUsdSchemas before opening USD.
 * Returns CESIUM_ERROR_USD if the schemas or stage cache entry are unavailable.
 * Borrow both stages until detach. Keep the entry in the shared UsdUtilsStageCache alive. */
CESIUM_OVSTAGE_API cesium_result_t cesium_context_attach_stage(
    cesium_context_t* context,
    int64_t usd_stage_cache_id,
    ovstage_instance_t* ovstage_instance);

/** Select tiles and process loading. views is borrowed for this call only; NULL is valid for zero views. */
CESIUM_OVSTAGE_API cesium_result_t cesium_context_update(
    cesium_context_t* context,
    const cesium_viewport_t* views,
    size_t view_count,
    bool wait_for_loading_tiles);

/** Write pending changes at a writable ordinal. The caller advances the write floor. */
CESIUM_OVSTAGE_API cesium_result_t cesium_context_flush(cesium_context_t* context, ovstage_ordinal_t ordinal);

/** Drain loading and remove Cesium prims at a writable ordinal. The caller commits before closing the stages. */
CESIUM_OVSTAGE_API cesium_result_t cesium_context_detach_stage(cesium_context_t* context, ovstage_ordinal_t ordinal);

/** The context must be detached first. */
CESIUM_OVSTAGE_API cesium_result_t cesium_context_destroy_instance(cesium_context_t* context);

/** Borrowed message for the last failed call on this thread, valid until the next failure. */
CESIUM_OVSTAGE_API const char* cesium_get_last_error(void);

#ifdef __cplusplus
}
#endif

#endif // CESIUM_OMNIVERSE_STAGE_H
