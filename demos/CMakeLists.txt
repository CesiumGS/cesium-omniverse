include(Macros)

find_package(ovrtx)
find_package(ovstage)

function(setup_demo target)
    glob_files(SOURCES "${CMAKE_CURRENT_LIST_DIR}/*.cpp")
    # The SDK runtime helpers detect static loaders only on direct dependencies.
    setup_app(
        TARGET_NAME
        ${target}
        SOURCES
        ${SOURCES}
        LIBRARIES
        CesiumOmniverseDemoCommon
        ovrtx::ovrtx_static
        ovstage::ovstage_static
        ${ARGN}
        CXX_FLAGS
        ${CESIUM_OMNI_CXX_FLAGS}
        CXX_FLAGS_DEBUG
        ${CESIUM_OMNI_CXX_FLAGS_DEBUG}
        CXX_DEFINES
        ${CESIUM_OMNI_CXX_DEFINES}
        CXX_DEFINES_DEBUG
        ${CESIUM_OMNI_CXX_DEFINES_DEBUG}
        LINKER_FLAGS
        ${CESIUM_OMNI_LINKER_FLAGS}
        LINKER_FLAGS_DEBUG
        ${CESIUM_OMNI_LINKER_FLAGS_DEBUG})
    ovrtx_setup_runtime(${target})
    ovstage_setup_runtime(${target})
endfunction()

add_subdirectory(common)
add_subdirectory(minimal)

option(CESIUM_OMNI_ENABLE_VIEWER "Build the interactive Ovstage viewer" OFF)
if(CESIUM_OMNI_ENABLE_VIEWER)
    add_subdirectory(viewer)
endif()
