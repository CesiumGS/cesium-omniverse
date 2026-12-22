include(Macros)

# cmake-format: off
setup_lib(
    TARGET_NAME
        CesiumOmniverseDemoCommon
    TYPE
        STATIC
    SOURCES
        Application.cpp
    INCLUDE_DIRS
        "${CMAKE_CURRENT_LIST_DIR}"
    LIBRARIES
        CesiumOmniverseOvstage
        ovrtx::ovrtx_static
        ovstage::ovstage_static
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
