include(Macros)

find_package(ovstage CONFIG REQUIRED)

glob_files(SOURCES "${CMAKE_CURRENT_LIST_DIR}/src/*.cpp")

# cmake-format: off
setup_lib(
    TARGET_NAME
        CesiumOmniverseOvstage
    TYPE
        SHARED
    SOURCES
        ${SOURCES}
    INCLUDE_DIRS
        "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>"
        "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE_INCLUDE_DIRS
        "${CMAKE_CURRENT_LIST_DIR}/include"
    LIBRARIES
        ovstage::ovstage
    PRIVATE_LIBRARIES
        CesiumOmniverseUsd
    CXX_FLAGS
        ${CESIUM_OMNI_CXX_FLAGS}
    CXX_FLAGS_DEBUG
        ${CESIUM_OMNI_CXX_FLAGS_DEBUG}
    CXX_DEFINES
        ${CESIUM_OMNI_CXX_DEFINES}
    CXX_DEFINES_DEBUG
        ${CESIUM_OMNI_CXX_DEFINES_DEBUG}
)
# cmake-format: on

add_library(CesiumOmniverse::Ovstage ALIAS CesiumOmniverseOvstage)
set_target_properties(CesiumOmniverseOvstage PROPERTIES EXPORT_NAME Ovstage)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Static dependencies can otherwise expose their C++ symbols through the SDK.
    set(exports "${CMAKE_CURRENT_LIST_DIR}/exports.map")
    target_link_options(CesiumOmniverseOvstage PRIVATE "LINKER:--version-script=${exports}")
    set_property(
        TARGET CesiumOmniverseOvstage
        APPEND
        PROPERTY LINK_DEPENDS "${exports}")
endif()
