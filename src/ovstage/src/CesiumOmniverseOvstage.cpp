#include "cesium/omniverse/CesiumOmniverseOvstage.h"

#include "cesium/omniverse/CesiumContext.h"

#include <cstdio>
#include <stdexcept>
#include <utility>

namespace {
thread_local char lastError[2048] = {};

cesium_result_t error(cesium_result_t code, const char* message) noexcept {
    std::snprintf(lastError, sizeof(lastError), "%s", message);
    return code;
}

template <typename Action> cesium_result_t invoke(cesium_result_t failure, Action action) noexcept {
    try {
        action();
        return CESIUM_SUCCESS;
    } catch (const std::invalid_argument& e) {
        return error(CESIUM_ERROR_INVALID_ARGUMENT, e.what());
    } catch (const std::runtime_error& e) {
        return error(failure, e.what());
    } catch (const std::exception& e) {
        return error(CESIUM_ERROR_INTERNAL, e.what());
    } catch (...) {
        return error(CESIUM_ERROR_INTERNAL, "Unknown Cesium exception");
    }
}
} // namespace

extern "C" {

const char* cesium_get_last_error(void) {
    return lastError;
}

cesium_result_t cesium_context_create_instance(const cesium_config_t* config, cesium_context_t** out) {
    if (!out) {
        return error(CESIUM_ERROR_INVALID_ARGUMENT, "Missing context output");
    }
    *out = nullptr;
    if (!config || !config->mdl_path || !*config->mdl_path || !config->cache_directory || !*config->cache_directory) {
        return error(CESIUM_ERROR_INVALID_ARGUMENT, "Context creation requires mdl_path and cache_directory");
    }
    return invoke(CESIUM_ERROR_INTERNAL, [&] { *out = new cesium_context_t(*config); });
}

cesium_result_t
cesium_context_attach_stage(cesium_context_t* context, int64_t usdStageId, ovstage_instance_t* pOvstageInstance) {
    if (!context || !pOvstageInstance || usdStageId <= 0 || !std::in_range<long>(usdStageId)) {
        return error(CESIUM_ERROR_INVALID_ARGUMENT, "Expected context, stage and positive USD stage cache ID");
    }
    if (context->attached()) {
        return error(CESIUM_ERROR_INVALID_STATE, "Detach the current stage before attaching another");
    }
    return invoke(CESIUM_ERROR_USD, [&] { context->attach(usdStageId, pOvstageInstance); });
}

cesium_result_t cesium_context_update(
    cesium_context_t* context,
    const cesium_viewport_t* views,
    size_t count,
    bool waitForLoadingTiles) {
    if (!context || (!views && count)) {
        return error(CESIUM_ERROR_INVALID_ARGUMENT, "Missing context or viewports");
    }
    if (!context->attached()) {
        return error(CESIUM_ERROR_INVALID_STATE, "No attached stage");
    }
    return invoke(CESIUM_ERROR_USD, [&] { context->update({views, count}, waitForLoadingTiles); });
}

cesium_result_t cesium_context_flush(cesium_context_t* context, ovstage_ordinal_t ordinal) {
    if (!context || ordinal == OVSTAGE_ORDINAL_MIN) {
        return error(CESIUM_ERROR_INVALID_ARGUMENT, "Expected context and writable ordinal");
    }
    if (!context->attached()) {
        return error(CESIUM_ERROR_INVALID_STATE, "No attached stage");
    }
    return invoke(CESIUM_ERROR_OVSTAGE, [&] { context->flush(ordinal); });
}

cesium_result_t cesium_context_detach_stage(cesium_context_t* context, ovstage_ordinal_t ordinal) {
    if (!context || ordinal == OVSTAGE_ORDINAL_MIN) {
        return error(CESIUM_ERROR_INVALID_ARGUMENT, "Expected context and writable ordinal");
    }
    if (!context->attached()) {
        return error(CESIUM_ERROR_INVALID_STATE, "No attached stage");
    }
    return invoke(CESIUM_ERROR_OVSTAGE, [&] { context->detach(ordinal); });
}

cesium_result_t cesium_context_destroy_instance(cesium_context_t* context) {
    if (!context) {
        return error(CESIUM_ERROR_INVALID_ARGUMENT, "Missing context");
    }
    if (context->attached()) {
        return error(CESIUM_ERROR_INVALID_STATE, "Detach the stage before destroying the context");
    }
    delete context;
    return CESIUM_SUCCESS;
}

} // extern "C"
