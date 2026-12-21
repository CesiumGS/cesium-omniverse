include(Macros)

find_package(ovrtx)
find_package(ovstage)

glob_files(SOURCES "${CMAKE_CURRENT_LIST_DIR}/*.cpp")

# cmake-format: off
setup_app(
    TARGET_NAME
        cesium-ovstage-minimal
    SOURCES
        ${SOURCES}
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
        OVRTX_ROOT="${OVRTX_INSTALL_PREFIX}"
        OVSTAGE_ROOT="${OVSTAGE_INSTALL_PREFIX}"
        CESIUM_CACHE_DIRECTORY="${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}"
    CXX_DEFINES_DEBUG
        ${CESIUM_OMNI_CXX_DEFINES_DEBUG}
    LINKER_FLAGS
        ${CESIUM_OMNI_LINKER_FLAGS}
    LINKER_FLAGS_DEBUG
        ${CESIUM_OMNI_LINKER_FLAGS_DEBUG}
)
# cmake-format: on

ovrtx_setup_runtime(cesium-ovstage-minimal)
ovstage_setup_runtime(cesium-ovstage-minimal)
