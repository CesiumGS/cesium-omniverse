#pragma once

#include <ovstage/ovstage.h>
#include <ovstage/ovstage_population.h>
#include <ovx/path_dictionary/path_dictionary.h>

#include <string_view>

namespace cesium::omniverse::OvstageUtil {

inline ovx_string_t view(std::string_view s) {
    return {s.data(), s.size()};
}

void check(ovstage_api_status_t status, std::string_view what);
void check(path_dictionary_instance_t* dict, ovx_api_result_t result);
void wait(ovstage_instance_t* stage, ovstage_enqueue_result_t op, std::string_view what);
void wait(ovstage_instance_t* stage, ovstage_population_enqueue_result_t op, std::string_view what);

} // namespace cesium::omniverse::OvstageUtil
