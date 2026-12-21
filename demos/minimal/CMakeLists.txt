include(Macros)

find_package(ovrtx)

glob_files(SOURCES "${CMAKE_CURRENT_LIST_DIR}/*.cpp")

# cmake-format: off
setup_app(
    TARGET_NAME
        cesium-ovstage-minimal
    SOURCES
        ${SOURCES}
    LIBRARIES
        CesiumOmniverseOvstage
        ovrtx::ovrtx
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
        ${CESIUM_OMNI_LINKER_FLAGS_DEBUG}
)
# cmake-format: on
