cmake_minimum_required(VERSION 3.21)

project(
    Waltz
    VERSION 0.1.0
    DESCRIPTION "GPU lossy compression for 2D and 3D scientific floating-point fields"
    LANGUAGES CXX CUDA)

include(GNUInstallDirs)
get_filename_component(WALTZ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include(CMakePackageConfigHelpers)

option(BUILD_SHARED_LIBS "Build Waltz as a shared library" ON)
option(WALTZ_BUILD_EXAMPLES "Build the command-line driver" ON)
option(WALTZ_BUILD_TOOLS "Build optional research/diagnostic tools" OFF)
option(WALTZ_BUILD_TESTS "Build CUDA regression tests (requires a GPU to run)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(waltz_shared src/waltz.cu src/lossless/wzp.cu)
add_library(Waltz::waltz ALIAS waltz_shared)

set_target_properties(waltz_shared PROPERTIES OUTPUT_NAME waltz EXPORT_NAME waltz
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_features(waltz_shared PUBLIC cxx_std_17 PRIVATE cuda_std_17)
target_compile_definitions(
    waltz_shared
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:__STRICT_ANSI__>)
target_compile_options(
    waltz_shared
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda;--expt-relaxed-constexpr;--fmad=false>
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CXX>:-O3>)
target_include_directories(
    waltz_shared
    PRIVATE include "${WALTZ_ROOT}/common/gpu"
    PUBLIC $<BUILD_INTERFACE:${WALTZ_ROOT}/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(
    waltz_shared
    PUBLIC CUDA::cudart
    PRIVATE CUDA::cuda_driver)

if(WALTZ_BUILD_EXAMPLES)
    set_source_files_properties("${WALTZ_ROOT}/examples/waltz.cpp" PROPERTIES LANGUAGE CUDA)
    add_executable(waltz "${WALTZ_ROOT}/examples/waltz.cpp")
    target_include_directories(waltz PRIVATE "${WALTZ_ROOT}/common/gpu")
    target_link_libraries(waltz PRIVATE Waltz::waltz)
    set_target_properties(waltz PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
                          INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
    install(TARGETS waltz RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(WALTZ_BUILD_TOOLS)
    add_executable(wzp_gpu_bench tools/wzp_gpu_bench.cu)
    target_include_directories(wzp_gpu_bench PRIVATE "${WALTZ_ROOT}/common/gpu" "${WALTZ_ROOT}/common/tests")
    target_link_libraries(wzp_gpu_bench PRIVATE Waltz::waltz)
endif()

if(WALTZ_BUILD_TESTS)
    enable_testing()
    function(waltz_cuda_regression name target source)
        set_source_files_properties("${source}" PROPERTIES LANGUAGE CUDA)
        add_executable(${target} "${source}")
        target_include_directories(${target} PRIVATE include "${WALTZ_ROOT}/common/gpu"
            "${WALTZ_ROOT}/common/tests" "${WALTZ_ROOT}/platform/cpu/src")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda;--expt-relaxed-constexpr;--fmad=false>)
        target_link_libraries(${target} PRIVATE Waltz::waltz)
        add_test(NAME ${name} COMMAND ${target})
        set_tests_properties(${name} PROPERTIES LABELS GPU RUN_SERIAL TRUE)
    endfunction()
    waltz_cuda_regression(wzp_roundtrip wzp_single_kernel_test tests/wzp_single_kernel_test.cu)
    waltz_cuda_regression(wzp_fused_decode wzp_fused_decode_test tests/wzp_fused_decode_test.cu)
    set_tests_properties(wzp_roundtrip wzp_fused_decode PROPERTIES TIMEOUT 180)
    waltz_cuda_regression(small_pwe_unit small_pwe_unit_test "${WALTZ_ROOT}/common/tests/small_pwe.cpp")
    waltz_cuda_regression(pwe_roundtrip pwe_roundtrip_test "${WALTZ_ROOT}/common/tests/pwe_roundtrip.cpp")
    foreach(test halo3d_roundtrip halo3d_address all_halo_transform)
        waltz_cuda_regression(${test} ${test}_test tests/${test}.cu)
    endforeach()
endif()

install(
    TARGETS waltz_shared
    EXPORT WaltzTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY "${WALTZ_ROOT}/include/" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h")

configure_package_config_file(
    "${WALTZ_ROOT}/cmake/WaltzConfig.cmake.in"
    ${CMAKE_CURRENT_BINARY_DIR}/WaltzConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Waltz)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/WaltzConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion)

install(
    EXPORT WaltzTargets
    FILE WaltzTargets.cmake
    NAMESPACE Waltz::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Waltz)
install(
    FILES ${CMAKE_CURRENT_BINARY_DIR}/WaltzConfig.cmake
          ${CMAKE_CURRENT_BINARY_DIR}/WaltzConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/Waltz)
