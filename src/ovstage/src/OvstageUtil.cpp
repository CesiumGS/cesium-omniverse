#include "cesium/omniverse/OvstageUtil.h"

#include <fmt/format.h>
#include <ovx/path_dictionary/path_dictionary_utils.h>

#include <stdexcept>
#include <string>

namespace cesium::omniverse::OvstageUtil {

void check(ovstage_api_status_t status, std::string_view what) {
    if (status != OVSTAGE_OK) {
        const auto error = ovstage_get_last_error();
        const auto detail = error.ptr ? std::string_view(error.ptr, error.length) : std::string_view{};
        throw std::runtime_error(fmt::format("{}: Ovstage error {}: {}", what, static_cast<int>(status), detail));
    }
}

void check(path_dictionary_instance_t* dict, ovx_api_result_t result) {
    if (result.status != OVX_API_SUCCESS) {
        std::string error = "Ovstage path dictionary failure";
        if (result.error.ptr) {
            error.assign(result.error.ptr, result.error.length);
            path_dictionary_release_error(dict, result.error);
        }
        throw std::runtime_error(error);
    }
}

void wait(ovstage_instance_t* stage, ovstage_enqueue_result_t op, std::string_view what) {
    check(op.status, what);
    ovstage_op_wait_result_t result{};
    const auto status = ovstage_wait_op(stage, op.op_index, OVSTAGE_TIMEOUT_INFINITE, &result);
    if (status != OVSTAGE_OK || result.error_op_id_count) {
        const auto error = result.error_op_id_count ? ovstage_get_last_op_error(stage, result.error_op_ids[0])
                                                    : ovstage_get_last_error();
        const auto message = fmt::format(
            "{}: {}",
            what,
            error.ptr ? std::string_view(error.ptr, error.length) : std::string_view("Ovstage operation failed"));
        ovstage_release_op(stage, op.op_index);
        throw std::runtime_error(message);
    }
    check(ovstage_release_op(stage, op.op_index), "release stage operation");
}

void wait(ovstage_instance_t* stage, ovstage_population_enqueue_result_t op, std::string_view what) {
    ovstage_population_op_wait_result_t result{};
    if (op.status != OVSTAGE_OK ||
        ovstage_population_wait_op(stage, op.op_index, OVSTAGE_TIMEOUT_INFINITE, &result) != OVSTAGE_OK ||
        result.error_op_id_count) {
        const auto error = result.error_op_id_count ? ovstage_population_get_last_op_error(result.error_op_ids[0])
                                                    : ovstage_population_get_last_error();
        const auto detail =
            error.ptr ? std::string_view(error.ptr, error.length) : std::string_view("Population failed");
        throw std::runtime_error(fmt::format("{}: {}", what, detail));
    }
}

} // namespace cesium::omniverse::OvstageUtil
