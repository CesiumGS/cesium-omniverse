cmake_minimum_required(VERSION 3.22)

project(
    CesiumOmniverse
    VERSION 0.31.0
    DESCRIPTION "Cesium for Omniverse"
    LANGUAGES CXX C)

# cxx version
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT Python3_EXECUTABLE)
    # Find Python for scripts
    find_package(
        Python3
        COMPONENTS Interpreter
        REQUIRED)
endif()

# Options:
option(CESIUM_OMNI_ENABLE_TESTS "Unit tests" ON)
option(CESIUM_OMNI_ENABLE_DOCUMENTATION "Generate HTML documentation with Doxygen" ON)
option(CESIUM_OMNI_ENABLE_SANITIZERS "Check for undefined behavior at runtime" OFF)
option(CESIUM_OMNI_ENABLE_LINTERS "Enable clang-format for code formatting and clang-tidy for static code analysis" ON)
option(CESIUM_OMNI_ENABLE_TRACING "Whether to enable the Cesium performance tracing framework" OFF)
option(CESIUM_OMNI_USE_NVIDIA_DEBUG_LIBRARIES "Whether to build using NVIDIA debug libraries" OFF)

if(CESIUM_OMNI_USE_NVIDIA_DEBUG_LIBRARIES)
    set(USE_NVIDIA_RELEASE_LIBRARIES FALSE)
else()
    set(USE_NVIDIA_RELEASE_LIBRARIES TRUE)
endif()

if(MSVC)
    if(${USE_NVIDIA_RELEASE_LIBRARIES})
        # Kit SDK links against the release MSVC Runtime Library so we
        # need to do the same, even for debug builds
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
        set(MSVC_RUNTIME_FLAG_DEBUG "/MD")
        set(MSVC_RUNTIME_FLAG_RELEASE "/MD")
    else()
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
        set(MSVC_RUNTIME_FLAG_DEBUG "/MDd")
        set(MSVC_RUNTIME_FLAG_RELEASE "/MD")
    endif()
endif()

# Tell CMake where to look for our CMake helper files when calling `include`
set(CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# Built-in CMake include for using `cmake_dependent_option`
include(CMakeDependentOption)

# Coverage can only be enabled if tests are also enabled
cmake_dependent_option(
    CESIUM_OMNI_ENABLE_COVERAGE
    "Code coverage for checking the thoroughness of unit tests - only available if CESIUM_OMNI_ENABLE_TESTS is ON"
    OFF
    CESIUM_OMNI_ENABLE_TESTS
    OFF)
cmake_dependent_option(
    CESIUM_OMNI_ENABLE_LINTERS_ON_BUILD
    "Check linting during the build - only available if CESIUM_OMNI_ENABLE_LINTERS is ON"
    OFF
    CESIUM_OMNI_ENABLE_LINTERS
    OFF)
cmake_dependent_option(
    CESIUM_OMNI_ENABLE_LINTERS_ON_COMMIT
    "Check formatting and linting before committing code - only available if CESIUM_OMNI_ENABLE_LINTERS is ON"
    OFF
    CESIUM_OMNI_ENABLE_LINTERS
    OFF)

# Generate compile_commands.json file for use by language servers such as clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Source directories for formatting and linting
set(LINT_SOURCE_DIRECTORIES
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src/bindings"
    "${PROJECT_SOURCE_DIR}/src/core"
    "${PROJECT_SOURCE_DIR}/src/kit"
    "${PROJECT_SOURCE_DIR}/src/carbonite"
    "${PROJECT_SOURCE_DIR}/src/ovstage"
    "${PROJECT_SOURCE_DIR}/tests")

# Source directories for coverage
set(COVERAGE_SOURCE_DIRECTORIES "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src")

# Source directories for documentation
set(DOC_SOURCE_DIRECTORIES "${PROJECT_SOURCE_DIR}/include")

if(CESIUM_OMNI_ENABLE_DOCUMENTATION)
    include(Documentation)
    setup_doxygen_if_available(
        PROJECT_ROOT_DIRECTORY
        "${PROJECT_SOURCE_DIR}"
        PROJECT_INCLUDE_DIRECTORIES
        ${DOC_SOURCE_DIRECTORIES}
        OUTPUT_DIRECTORY
        "${PROJECT_BINARY_DIR}/docs")
endif()

set(SCRIPTS_DIRECTORY "${PROJECT_SOURCE_DIR}/scripts")

if(CESIUM_OMNI_ENABLE_LINTERS)
    include(Linters)
    setup_linters(
        PROJECT_SCRIPTS_DIRECTORY
        "${SCRIPTS_DIRECTORY}"
        PROJECT_BUILD_DIRECTORY
        "${PROJECT_BINARY_DIR}"
        PROJECT_SOURCE_DIRECTORIES
        ${LINT_SOURCE_DIRECTORIES}
        ENABLE_LINTERS_ON_BUILD
        ${CESIUM_OMNI_ENABLE_LINTERS_ON_BUILD})
endif()

include(InstallHooks)
if(CESIUM_OMNI_ENABLE_LINTERS_ON_COMMIT)
    install_git_hooks(
        PROJECT_ROOT_DIRECTORY
        "${PROJECT_SOURCE_DIR}"
        GIT_HOOKS_SOURCE_DIRECTORY
        "${SCRIPTS_DIRECTORY}")
else()
    uninstall_git_hooks(PROJECT_ROOT_DIRECTORY "${PROJECT_SOURCE_DIR}")
endif()

set(CMAKE_LINK_WHAT_YOU_USE ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

# defines CMAKE_INSTALL_LIBDIR, CMAKE_INSTALL_BINDIR, and CMAKE_INSTALL_INCLUDEDIR for OS-dependent build locations.
# See https://cmake.org/cmake/help/latest/module/GNUInstallDirs.html
include(GNUInstallDirs)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}")

# compiler / preprocessor / linker options passed later to targets in cmake/Macros.cmake
# Debug options are only applied if using the Debug configuration
set(CESIUM_OMNI_CXX_FLAGS "")
set(CESIUM_OMNI_CXX_FLAGS_DEBUG "")
set(CESIUM_OMNI_CXX_DEFINES "")
set(CESIUM_OMNI_CXX_DEFINES_DEBUG "")
set(CESIUM_OMNI_LINKER_FLAGS "")
set(CESIUM_OMNI_LINKER_FLAGS_DEBUG "")

if(CESIUM_OMNI_ENABLE_TRACING)
    set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} "CESIUM_TRACING_ENABLED")
endif()

set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_OMNI_VERSION="${PROJECT_VERSION}")
set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_DISABLE_DEFAULT_ELLIPSOID)

# Add a define CESIUM_OMNI_GIT_HASH_ABBREVIATED
execute_process(
    COMMAND git describe --match=NeVeRmAtCh --always --abbrev=7
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE CESIUM_OMNI_GIT_HASH_ABBREVIATED
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)

set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES}
                            CESIUM_OMNI_GIT_HASH_ABBREVIATED="${CESIUM_OMNI_GIT_HASH_ABBREVIATED}")

# Get the git tag
execute_process(
    COMMAND git describe --tags --exact-match --abbrev=0
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    OUTPUT_VARIABLE CESIUM_OMNI_GIT_TAG
    ERROR_QUIET OUTPUT_STRIP_TRAILING_WHITESPACE)

# Add DEBUG definition to be able to #ifdef
set(CESIUM_OMNI_CXX_DEFINES_DEBUG ${CESIUM_OMNI_CXX_DEFINES_DEBUG} CESIUM_OMNI_DEBUG)

if(MSVC)
    set(CESIUM_OMNI_CXX_FLAGS
        ${CESIUM_OMNI_CXX_FLAGS}
        /W4 # enable all warnings
        /WX # error on warnings
        /Zc:__cplusplus # make __cplusplus defined correctly
        /bigobj
        /utf-8)
    set(CESIUM_OMNI_CXX_DEFINES
        ${CESIUM_OMNI_CXX_DEFINES}
        _CRT_SECURE_NO_WARNINGS # Avoid erroring on strcpy
        UNICODE # tell Windows to use the unicode version of string functions, as opposed to ASCII (https://docs.microsoft.com/en-us/windows/win32/learnwin32/working-with-strings)
        _UNICODE # tell Windows to use the unicode version of string functions, as opposed to ASCII (https://docs.microsoft.com/en-us/windows/win32/learnwin32/working-with-strings)
        WIN32_LEAN_AND_MEAN # ignore some unnecessary Windows APIs
        NOMINMAX # don't let Windows create macros for MIN and MAX
        _SILENCE_CXX17_RESULT_OF_DEPRECATION_WARNING)
endif()

if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU" OR "${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang")
    set(CESIUM_OMNI_CXX_FLAGS
        ${CESIUM_OMNI_CXX_FLAGS}
        -Werror
        -Wall
        -Wextra
        -Wpedantic
        -Wparentheses
        -Wreturn-type
        -Wmissing-braces
        -Wunknown-pragmas
        -Wshadow
        -Wunused
        -Wuninitialized
        -Wconversion
        -Wno-missing-field-initializers
        -Wno-return-local-addr
        -Wno-array-bounds # Ignore false positives in libstdc++ in GCC 13.1.1
        -Wno-maybe-uninitialized # Ignore false positives in GCC 13.4.0
        -fstrict-aliasing
        -fstrict-enums)

    if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
        # Ignore false positives in libstdc++ in GCC 13.1.1
        set(CESIUM_OMNI_CXX_FLAGS ${CESIUM_OMNI_CXX_FLAGS} -Wno-stringop-overflow)
    endif()

    if("${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang")
        set(CESIUM_OMNI_CXX_FLAGS ${CESIUM_OMNI_CXX_FLAGS} -Wno-gnu-anonymous-struct)
    endif()
endif()

if(CESIUM_OMNI_ENABLE_SANITIZERS)
    if(MSVC)
        set(SANITIZER_FLAGS /fsanitize=address /fno-sanitize-address-vcasan-lib)
        set(CESIUM_OMNI_CXX_FLAGS ${CESIUM_OMNI_CXX_FLAGS} ${SANITIZER_FLAGS})
    else()
        set(SANITIZER_FLAGS
            -fsanitize=address
            -fsanitize=undefined
            -fsanitize=float-divide-by-zero
            -fsanitize=bounds
            -fno-omit-frame-pointer)

        if("${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang")
            # These flags are only supported in clang
            # Can't use -fsanitize=unsigned-integer-overflow since it triggers UB in libstdc++ std::map: https://github.com/google/sanitizers/issues/1346
            set(SANITIZER_FLAGS
                ${SANITIZER_FLAGS}
                -fsanitize=implicit-conversion
                -fsanitize=local-bounds
                -fsanitize=nullability)
        endif()

        set(CESIUM_OMNI_CXX_FLAGS ${CESIUM_OMNI_CXX_FLAGS} ${SANITIZER_FLAGS})
        set(CESIUM_OMNI_LINKER_FLAGS ${CESIUM_OMNI_LINKER_FLAGS} ${SANITIZER_FLAGS})
    endif()
endif()

# Enable code coverage if supported on this platform.
if(CESIUM_OMNI_ENABLE_COVERAGE)
    # At reconfigure time: Delete any lingering GCDA files in the build folder.
    # GCDA files track profiling information and are generated everytime a binary with
    # coverage support is executed. If we don't do this we can encounter a
    # `cannot merge previous GCDA file: corrupt arc tag` error message (when switching
    # compilers).
    file(GLOB_RECURSE GCDA_FILES "${PROJECT_BINARY_DIR}/*.gcda")
    foreach(GCDA IN LISTS GCDA_FILES)
        file(REMOVE "${GCDA}")
    endforeach()

    if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU" OR "${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang")
        set(CESIUM_OMNI_CXX_FLAGS_DEBUG ${CESIUM_OMNI_CXX_FLAGS_DEBUG} -fprofile-arcs -ftest-coverage)
        set(CESIUM_OMNI_LINKER_FLAGS_DEBUG ${CESIUM_OMNI_LINKER_FLAGS_DEBUG} --coverage)
    endif()

    # COVERAGE_SOURCE_DIRECTORIES must be passed exactly like this
    # If you:
    # - Don't escape the semicolon list delimiters
    # - Don't use the VERBATIM option with add_custom_target
    # Then CMake will swap your semicolons with whitespaces, ruining
    # the list when it's forwarded to the generate-coverage script and
    # causing only the first directory in your list to actually be used
    # for filters.

    # cmake-format: off
    list(JOIN COVERAGE_SOURCE_DIRECTORIES "\;" COVERAGE_SOURCE_DIRECTORIES_FORMATTED)
    # cmake-format: on

    # We always define the `generate-coverage` target, even if it would fail at runtime
    # due to missing tools / incompatible compilers.
    add_custom_target(
        generate-coverage
        COMMAND
            ${CMAKE_COMMAND} -DCMAKE_CXX_COMPILER_ID=${CMAKE_CXX_COMPILER_ID}
            -DCMAKE_CXX_COMPILER_VERSION=${CMAKE_CXX_COMPILER_VERSION} -DPROJECT_ROOT_DIRECTORY=${PROJECT_SOURCE_DIR}
            -DPROJECT_BUILD_DIRECTORY=${PROJECT_BINARY_DIR}
            -DPROJECT_SOURCE_DIRECTORIES=${COVERAGE_SOURCE_DIRECTORIES_FORMATTED}
            -DOUTPUT_DIRECTORY=${PROJECT_BINARY_DIR}/coverage -P ${PROJECT_SOURCE_DIR}/cmake/GenerateCoverage.cmake
        DEPENDS $<TARGET_FILE:cesium.omniverse.cpp.tests.plugin>
        VERBATIM)
endif()

# System preprocessor definitions
# CESIUM_OMNI_WINDOWS = The program is being compiled for Windows
# CESIUM_OMNI_MSVC = The program is being compiled for Windows using the Microsoft C++ compiler
if(WIN32)
    set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_OMNI_WINDOWS)
    if(MSVC)
        set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_OMNI_MSVC)
    endif()
elseif(APPLE)
    set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_OMNI_MACOS)
elseif(UNIX)
    set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_OMNI_UNIX)
endif()

if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
    set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_OMNI_GCC)
endif()

if("${CMAKE_CXX_COMPILER_ID}" MATCHES "Clang")
    set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_OMNI_CLANG)
endif()

# Enable/Disable sanitizers
if(CESIUM_OMNI_ENABLE_SANITIZERS)
    set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} CESIUM_OMNI_ENABLE_SANITIZERS)
endif()

set(CESIUM_OMNI_CXX_DEFINES
    ${CESIUM_OMNI_CXX_DEFINES}
    GLM_FORCE_XYZW_ONLY # Disable .rgba and .stpq to make it easier to view values from debugger
    GLM_FORCE_EXPLICIT_CTOR # Disallow implicit conversions between dvec3 <-> dvec4, dvec3 <-> fvec3, etc
    GLM_ENABLE_EXPERIMENTAL)

# TBB is a dependency of USD
if(NOT ${USE_NVIDIA_RELEASE_LIBRARIES})
    set(CESIUM_OMNI_CXX_DEFINES_DEBUG ${CESIUM_OMNI_CXX_DEFINES_DEBUG} TBB_USE_DEBUG)
endif()

# Needed to include USD headers without errors
if("${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU")
    set(CESIUM_OMNI_CXX_DEFINES ${CESIUM_OMNI_CXX_DEFINES} _GLIBCXX_PERMIT_BACKWARD_HASH)
endif()

set(CESIUM_OMNI_CXX_FLAGS
    ${CESIUM_OMNI_CXX_FLAGS}
    CACHE STRING "Compiler flags to use." FORCE)
set(CESIUM_OMNI_CXX_FLAGS_DEBUG
    ${CESIUM_OMNI_CXX_FLAGS_DEBUG}
    CACHE STRING "Compiler flags to use in debug mode." FORCE)
set(CESIUM_OMNI_CXX_DEFINES
    ${CESIUM_OMNI_CXX_DEFINES}
    CACHE STRING "Preprocessor definitions to use." FORCE)
set(CESIUM_OMNI_CXX_DEFINES_DEBUG
    ${CESIUM_OMNI_CXX_DEFINES_DEBUG}
    CACHE STRING "Preprocessor definitions to use in debug mode." FORCE)
set(CESIUM_OMNI_LINKER_FLAGS
    ${CESIUM_OMNI_LINKER_FLAGS}
    CACHE STRING "Linker flags to use." FORCE)
set(CESIUM_OMNI_LINKER_FLAGS_DEBUG
    ${CESIUM_OMNI_LINKER_FLAGS_DEBUG}
    CACHE STRING "Linker flags to use in debug mode." FORCE)

# Third party dependencies not handled by vcpkg
add_subdirectory(extern)

find_package(Threads) # System threading library

# vcpkg libraries
find_package(doctest CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)

# So that the installed libraries can find shared libraries in the same directory
set(CMAKE_INSTALL_RPATH $ORIGIN)

# Cesium Omniverse library
add_subdirectory(src)

# Demos
add_subdirectory(demos)

# unit tests
if(CESIUM_OMNI_ENABLE_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# Ninja and various Makefiles generators support generating compile_commands.json
# https://cmake.org/cmake/help/latest/variable/CMAKE_EXPORT_COMPILE_COMMANDS.html
# https://cmake.org/cmake/help/latest/manual/cmake-generators.7.html#makefile-generators
if("${CMAKE_GENERATOR}" MATCHES "Ninja"
   OR "${CMAKE_GENERATOR}" MATCHES "Makefiles"
   OR "${CMAKE_GENERATOR}" MATCHES "WMake")
    # Copy compile_commands.json to the root directory after configuration so that
    # extensions like clangd or intellisense use the correct compile flags
    add_custom_target(
        copy-compile-commands ALL
        ${CMAKE_COMMAND}
        -E
        copy_if_different
        "${PROJECT_BINARY_DIR}/compile_commands.json"
        "${PROJECT_SOURCE_DIR}")
endif()

# Generate ThirdParty.json
execute_process(
    COMMAND "${Python3_EXECUTABLE}" "${SCRIPTS_DIRECTORY}/generate_third_party_license_json.py" --build-dir
            "${PROJECT_BINARY_DIR}" --skip "doctest" --triplet "${VCPKG_TARGET_TRIPLET}"
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")

# Copy docs and related resources to exts folder.
execute_process(COMMAND "${Python3_EXECUTABLE}" "${SCRIPTS_DIRECTORY}/copy_to_exts.py")

# Configure plugInfo.json for CesiumUsdSchemas
set(PLUG_INFO_RESOURCE_PATH "resources")
set(PLUG_INFO_ROOT "..")

set(PLUG_INFO_LIBRARY_FILE_NAME "${CMAKE_SHARED_LIBRARY_PREFIX}CesiumUsdSchemas${CMAKE_SHARED_LIBRARY_SUFFIX}")

set(PLUG_INFO_LIBRARY_PATH_BUILD "../../lib/${PLUG_INFO_LIBRARY_FILE_NAME}")
set(PLUG_INFO_LIBRARY_PATH_INSTALL "../../${CMAKE_INSTALL_LIBDIR}/${PLUG_INFO_LIBRARY_FILE_NAME}")
set(PLUG_INFO_LIBRARY_PATH_KIT "../../bin/${PLUG_INFO_LIBRARY_FILE_NAME}")

set(PLUG_INFO_LIBRARY_PATH ${PLUG_INFO_LIBRARY_PATH_BUILD})
configure_file("${PROJECT_SOURCE_DIR}/src/plugins/CesiumUsdSchemas/plugInfo.json.in"
               "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.plugInfo.json.build")
set(PLUG_INFO_LIBRARY_PATH ${PLUG_INFO_LIBRARY_PATH_INSTALL})
configure_file("${PROJECT_SOURCE_DIR}/src/plugins/CesiumUsdSchemas/plugInfo.json.in"
               "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.plugInfo.json.install")
set(PLUG_INFO_LIBRARY_PATH ${PLUG_INFO_LIBRARY_PATH_KIT})
configure_file("${PROJECT_SOURCE_DIR}/src/plugins/CesiumUsdSchemas/plugInfo.json.in"
               "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.plugInfo.json.kit")

# Configure generatedSchema.usda for CesiumUsdSchemas
configure_file("${PROJECT_SOURCE_DIR}/src/plugins/CesiumUsdSchemas/generatedSchema.usda.in"
               "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.generatedSchema.usda.build")
configure_file("${PROJECT_SOURCE_DIR}/src/plugins/CesiumUsdSchemas/generatedSchema.usda.in"
               "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.generatedSchema.usda.install")
configure_file("${PROJECT_SOURCE_DIR}/src/plugins/CesiumUsdSchemas/generatedSchema.usda.in"
               "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.generatedSchema.usda.kit")

configure_file("${PROJECT_SOURCE_DIR}/exts/cesium.omniverse/mdl/cesium.mdl"
               "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/cesium/cesium.mdl" COPYONLY)

set(KIT_EXTENSION_BIN_PATH "${PROJECT_SOURCE_DIR}/exts/cesium.omniverse/bin")
set(KIT_EXTENSION_CERTS_PATH "${PROJECT_SOURCE_DIR}/exts/cesium.omniverse/certs/cacert.pem")
set(KIT_PLUGIN_EXTENSION_BIN_PATH "${PROJECT_SOURCE_DIR}/exts/cesium.usd.plugins/bin")
set(KIT_EXTENSION_BINDINGS_PATH "${PROJECT_SOURCE_DIR}/exts/cesium.omniverse/cesium/omniverse/bindings")
set(KIT_PLUGIN_EXTENSION_BINDINGS_PATH "${PROJECT_SOURCE_DIR}/exts/cesium.usd.plugins/cesium/usd/plugins")
set(KIT_EXTENSION_PLUGINS_PATH "${PROJECT_SOURCE_DIR}/exts/cesium.usd.plugins/plugins")

set(KIT_EXTENSION_TESTS_BIN_PATH "${PROJECT_SOURCE_DIR}/exts/cesium.omniverse.cpp.tests/bin")
set(KIT_EXTENSION_TESTS_BINDINGS_PATH
    "${PROJECT_SOURCE_DIR}/exts/cesium.omniverse.cpp.tests/cesium/omniverse/cpp/tests/bindings")

# You may see warnings like:
#
# CMake Warning at build/src/cmake_install.cmake:115 (file):
#   Dependency libpython3.10.so.1.0 found in search directory:
#     cesium-omniverse/extern/nvidia/_build/target-deps/python/lib
#
#   See file(GET_RUNTIME_DEPENDENCIES) documentation for more information.
# Call Stack (most recent call first):
#   build/cmake_install.cmake:52 (include)
#
# This is because the USD libraries .so rpath points to a non-existent python path
# E.g. `readelf -d libusd.so` will show `$ORIGIN/../../../_dependencies/python3/lib`
# This path doesn't exist, so in order to find python we need to explicitly add it
# to the search path. Unfortunately CMake will print a warning when python .so is
# found this way.

get_property(INSTALL_SEARCH_PATHS GLOBAL PROPERTY NVIDIA_ADDITIONAL_SEARCH_PATHS_PROPERTY)

# Skip system libraries when running install
set(INSTALL_PRE_EXCLUDE_REGEXES "api-ms-*" "ext-ms-*")
set(INSTALL_POST_EXCLUDE_REGEXES "system32" "^\/lib")

install(
    TARGETS CesiumUsdSchemas
    ARCHIVE DESTINATION ${KIT_PLUGIN_EXTENSION_BIN_PATH} COMPONENT kit-ext
    LIBRARY DESTINATION ${KIT_PLUGIN_EXTENSION_BIN_PATH} COMPONENT kit-ext
    RUNTIME DESTINATION ${KIT_PLUGIN_EXTENSION_BIN_PATH} COMPONENT kit-ext)

install(
    TARGETS CesiumUsdSchemas
            RUNTIME_DEPENDENCIES
            DIRECTORIES
            ${INSTALL_SEARCH_PATHS}
            PRE_EXCLUDE_REGEXES
            ${INSTALL_PRE_EXCLUDE_REGEXES}
            POST_EXCLUDE_REGEXES
            ${INSTALL_POST_EXCLUDE_REGEXES}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL)

install(
    TARGETS CesiumUsdSchemas
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ovstage
            EXCLUDE_FROM_ALL
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ovstage
            EXCLUDE_FROM_ALL)

install(
    TARGETS cesium.omniverse.plugin
            RUNTIME_DEPENDENCIES
            PRE_INCLUDE_REGEXES
            ${INSTALL_PRE_INCLUDE_REGEXES}
            PRE_EXCLUDE_REGEXES
            ".*"
            POST_EXCLUDE_REGEXES
            ${INSTALL_POST_EXCLUDE_REGEXES}
    ARCHIVE DESTINATION ${KIT_EXTENSION_BIN_PATH} COMPONENT kit-ext
    LIBRARY DESTINATION ${KIT_EXTENSION_BIN_PATH} COMPONENT kit-ext
    RUNTIME DESTINATION ${KIT_EXTENSION_BIN_PATH} COMPONENT kit-ext)

# TODO: this is also installing the .lib. How to avoid that?
install(
    TARGETS cesium.omniverse.plugin
            RUNTIME_DEPENDENCIES
            DIRECTORIES
            ${INSTALL_SEARCH_PATHS}
            PRE_EXCLUDE_REGEXES
            ${INSTALL_PRE_EXCLUDE_REGEXES}
            POST_EXCLUDE_REGEXES
            ${INSTALL_POST_EXCLUDE_REGEXES}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL)

install(
    TARGETS CesiumOmniverseOvstage
    EXPORT CesiumOmniverseOvstageTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ovstage
            EXCLUDE_FROM_ALL
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ovstage
            EXCLUDE_FROM_ALL
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ovstage
            EXCLUDE_FROM_ALL)

include(CMakePackageConfigHelpers)
set(CESIUM_OMNI_OVSTAGE_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/CesiumOmniverseOvstage")
write_basic_package_version_file(
    "${PROJECT_BINARY_DIR}/CesiumOmniverseOvstageConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion)
install(
    EXPORT CesiumOmniverseOvstageTargets
    NAMESPACE CesiumOmniverse::
    DESTINATION "${CESIUM_OMNI_OVSTAGE_CMAKE_INSTALL_DIR}"
    COMPONENT ovstage
    EXCLUDE_FROM_ALL)
install(
    FILES "${PROJECT_SOURCE_DIR}/cmake/CesiumOmniverseOvstageConfig.cmake"
          "${PROJECT_BINARY_DIR}/CesiumOmniverseOvstageConfigVersion.cmake"
    DESTINATION "${CESIUM_OMNI_OVSTAGE_CMAKE_INSTALL_DIR}"
    COMPONENT ovstage
    EXCLUDE_FROM_ALL)

install(
    TARGETS CesiumOmniversePythonBindings
    ARCHIVE DESTINATION ${KIT_EXTENSION_BINDINGS_PATH} COMPONENT kit-ext
    LIBRARY DESTINATION ${KIT_EXTENSION_BINDINGS_PATH} COMPONENT kit-ext
    RUNTIME DESTINATION ${KIT_EXTENSION_BINDINGS_PATH} COMPONENT kit-ext)

install(
    TARGETS CesiumOmniversePythonBindings
            RUNTIME_DEPENDENCIES
            DIRECTORIES
            ${INSTALL_SEARCH_PATHS}
            PRE_EXCLUDE_REGEXES
            ${INSTALL_PRE_EXCLUDE_REGEXES}
            POST_EXCLUDE_REGEXES
            ${INSTALL_POST_EXCLUDE_REGEXES}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL)

install(
    TARGETS _CesiumUsdSchemas
    ARCHIVE DESTINATION "${KIT_PLUGIN_EXTENSION_BINDINGS_PATH}/CesiumUsdSchemas" COMPONENT kit-ext
    LIBRARY DESTINATION "${KIT_PLUGIN_EXTENSION_BINDINGS_PATH}/CesiumUsdSchemas" COMPONENT kit-ext
    RUNTIME DESTINATION "${KIT_PLUGIN_EXTENSION_BINDINGS_PATH}/CesiumUsdSchemas" COMPONENT kit-ext)

install(
    TARGETS _CesiumUsdSchemas
            RUNTIME_DEPENDENCIES
            DIRECTORIES
            ${INSTALL_SEARCH_PATHS}
            PRE_EXCLUDE_REGEXES
            ${INSTALL_PRE_EXCLUDE_REGEXES}
            POST_EXCLUDE_REGEXES
            ${INSTALL_POST_EXCLUDE_REGEXES}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL
    RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT kit-lib
            EXCLUDE_FROM_ALL)

if(CESIUM_OMNI_ENABLE_TESTS)
    install(
        TARGETS cesium.omniverse.cpp.tests.plugin
        ARCHIVE DESTINATION ${KIT_EXTENSION_TESTS_BIN_PATH} COMPONENT kit-ext
        LIBRARY DESTINATION ${KIT_EXTENSION_TESTS_BIN_PATH} COMPONENT kit-ext
        RUNTIME DESTINATION ${KIT_EXTENSION_TESTS_BIN_PATH} COMPONENT kit-ext)
    install(
        TARGETS cesium.omniverse.cpp.tests.plugin
                RUNTIME_DEPENDENCIES
                DIRECTORIES
                ${INSTALL_SEARCH_PATHS}
                PRE_EXCLUDE_REGEXES
                ${INSTALL_PRE_EXCLUDE_REGEXES}
                POST_EXCLUDE_REGEXES
                ${INSTALL_POST_EXCLUDE_REGEXES}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
                COMPONENT kit-lib
                EXCLUDE_FROM_ALL
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                COMPONENT kit-lib
                EXCLUDE_FROM_ALL
        RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
                COMPONENT kit-lib
                EXCLUDE_FROM_ALL)

    install(
        TARGETS CesiumOmniverseCppTestsPythonBindings
        ARCHIVE DESTINATION ${KIT_EXTENSION_TESTS_BINDINGS_PATH} COMPONENT kit-ext
        LIBRARY DESTINATION ${KIT_EXTENSION_TESTS_BINDINGS_PATH} COMPONENT kit-ext
        RUNTIME DESTINATION ${KIT_EXTENSION_TESTS_BINDINGS_PATH} COMPONENT kit-ext)

    install(
        TARGETS CesiumOmniverseCppTestsPythonBindings
                RUNTIME_DEPENDENCIES
                DIRECTORIES
                ${INSTALL_SEARCH_PATHS}
                PRE_EXCLUDE_REGEXES
                ${INSTALL_PRE_EXCLUDE_REGEXES}
                POST_EXCLUDE_REGEXES
                ${INSTALL_POST_EXCLUDE_REGEXES}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
                COMPONENT kit-lib
                EXCLUDE_FROM_ALL
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
                COMPONENT kit-lib
                EXCLUDE_FROM_ALL
        RUNTIME DESTINATION ${CMAKE_INSTALL_LIBDIR}
                COMPONENT kit-lib
                EXCLUDE_FROM_ALL)
endif()

install(
    FILES "${PROJECT_SOURCE_DIR}/include/cesium/omniverse/CesiumOmniverseKit.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cesium/omniverse"
    COMPONENT kit-lib
    EXCLUDE_FROM_ALL)

install(
    FILES "${PROJECT_SOURCE_DIR}/include/cesium/omniverse/CesiumOmniverseOvstage.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cesium/omniverse"
    COMPONENT ovstage
    EXCLUDE_FROM_ALL)

install(
    FILES "${PROJECT_SOURCE_DIR}/exts/cesium.omniverse/mdl/cesium.mdl"
    DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}"
    COMPONENT ovstage
    EXCLUDE_FROM_ALL)

install(
    FILES "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.plugInfo.json.kit"
    DESTINATION "${KIT_EXTENSION_PLUGINS_PATH}/CesiumUsdSchemas/resources/"
    RENAME "plugInfo.json"
    COMPONENT kit-ext)

install(
    FILES "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.plugInfo.json.install"
    DESTINATION "plugins/CesiumUsdSchemas/resources/"
    RENAME "plugInfo.json"
    COMPONENT kit-lib
    EXCLUDE_FROM_ALL)

install(
    FILES "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.plugInfo.json.install"
    DESTINATION "plugins/CesiumUsdSchemas/resources/"
    RENAME "plugInfo.json"
    COMPONENT ovstage
    EXCLUDE_FROM_ALL)

install(
    FILES "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.generatedSchema.usda.kit"
    DESTINATION "${KIT_EXTENSION_PLUGINS_PATH}/CesiumUsdSchemas/resources/"
    RENAME "generatedSchema.usda"
    COMPONENT kit-ext)

install(
    FILES "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.generatedSchema.usda.install"
    DESTINATION "plugins/CesiumUsdSchemas/resources/"
    RENAME "generatedSchema.usda"
    COMPONENT kit-lib
    EXCLUDE_FROM_ALL)

install(
    FILES "${PROJECT_BINARY_DIR}/CesiumUsdSchemas.generatedSchema.usda.install"
    DESTINATION "plugins/CesiumUsdSchemas/resources/"
    RENAME "generatedSchema.usda"
    COMPONENT ovstage
    EXCLUDE_FROM_ALL)

install(
    DIRECTORY "${PROJECT_SOURCE_DIR}/exts/cesium.omniverse"
    DESTINATION .
    COMPONENT package
    EXCLUDE_FROM_ALL
    PATTERN "__pycache__" EXCLUDE)

install(
    DIRECTORY "${PROJECT_SOURCE_DIR}/exts/cesium.usd.plugins"
    DESTINATION .
    COMPONENT package
    EXCLUDE_FROM_ALL
    PATTERN "__pycache__" EXCLUDE)

set(CPACK_GENERATOR "ZIP")
set(CPACK_ARCHIVE_COMPONENT_INSTALL ON)
set(CPACK_COMPONENTS_ALL package)
set(CPACK_COMPONENTS_ALL_IN_ONE_PACKAGE ON)
set(CPACK_PACKAGE_NAME CesiumGS-cesium-omniverse)

string(TOLOWER ${CMAKE_SYSTEM_NAME} SYSTEM_NAME_LOWERCASE)
set(SYSTEM_PROCESSOR "x86_64")

if(CESIUM_OMNI_GIT_TAG)
    set(CPACK_PACKAGE_FILE_NAME
        ${CPACK_PACKAGE_NAME}-${SYSTEM_NAME_LOWERCASE}-${SYSTEM_PROCESSOR}-${CESIUM_OMNI_GIT_TAG})
else()
    set(CPACK_PACKAGE_FILE_NAME
        ${CPACK_PACKAGE_NAME}-${SYSTEM_NAME_LOWERCASE}-${SYSTEM_PROCESSOR}-${CESIUM_OMNI_GIT_HASH_ABBREVIATED})
endif()

include(CPack)
