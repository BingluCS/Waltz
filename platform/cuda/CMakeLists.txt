cmake_minimum_required(VERSION 3.21)

project(
    Waltz
    VERSION 0.1.0
    DESCRIPTION "GPU lossy compression for 2D and 3D scientific floating-point fields"
    LANGUAGES CXX CUDA)

include(GNUInstallDirs)
get_filename_component(WALTZ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
include("${WALTZ_ROOT}/cmake/WaltzHeaders.cmake")
include("${WALTZ_ROOT}/cmake/WaltzCLI.cmake")
include(CMakePackageConfigHelpers)

option(BUILD_SHARED_LIBS "Build Waltz as a shared library" ON)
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

add_library(waltz_shared src/codec.cu src/transform.cu src/lossless.cu)
waltz_public_api(waltz_shared)
add_library(Waltz::cuda ALIAS waltz_shared)

set_target_properties(waltz_shared PROPERTIES OUTPUT_NAME waltz EXPORT_NAME cuda
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_features(waltz_shared PRIVATE cuda_std_17)
target_compile_definitions(
    waltz_shared
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:__STRICT_ANSI__>)
target_compile_options(
    waltz_shared
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda;--expt-relaxed-constexpr;--fmad=false>
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CXX>:-O3>)
target_include_directories(waltz_shared PRIVATE include "${WALTZ_ROOT}/common/gpu")
target_link_libraries(
    waltz_shared
    PUBLIC CUDA::cudart
    PRIVATE CUDA::cuda_driver)

waltz_add_cli(cuda "${WALTZ_BUILD_TESTS}")

if(WALTZ_BUILD_TOOLS)
    add_executable(wzp_gpu_bench tools/wzp_gpu_bench.cu)
    target_include_directories(wzp_gpu_bench PRIVATE "${WALTZ_ROOT}/common"
        "${WALTZ_ROOT}/common/gpu" "${WALTZ_ROOT}/common/tests")
    target_link_libraries(wzp_gpu_bench PRIVATE Waltz::cuda)
endif()

if(WALTZ_BUILD_TESTS)
    target_compile_definitions(waltz_shared PRIVATE WALTZ_BUILD_TESTS=1)
    enable_testing()
    function(waltz_cuda_regression name target source)
        set_source_files_properties("${source}" PROPERTIES LANGUAGE CUDA)
        add_executable(${target} "${source}")
        target_include_directories(${target} PRIVATE include "${WALTZ_ROOT}/common" "${WALTZ_ROOT}/common/gpu"
            "${WALTZ_ROOT}/common/tests" "${WALTZ_ROOT}/platform/cpu/include")
        target_compile_options(${target} PRIVATE
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda;--expt-relaxed-constexpr;--fmad=false>)
        target_link_libraries(${target} PRIVATE Waltz::cuda)
        add_test(NAME ${name} COMMAND ${target})
        set_tests_properties(${name} PROPERTIES LABELS GPU RUN_SERIAL TRUE)
    endfunction()
    set(tests "${WALTZ_ROOT}/common/tests")
    waltz_cuda_regression(cuda_public_api cuda_public_device "${tests}/public_device.cpp")
    waltz_cuda_regression(wzp_roundtrip wzp_single_kernel_test "${tests}/wzp_roundtrip.cpp")
    waltz_cuda_regression(wzp_fused_decode wzp_fused_decode_test "${tests}/wzp_fused_decode.cpp")
    set_tests_properties(wzp_roundtrip wzp_fused_decode PROPERTIES TIMEOUT 180)
    if(WALTZ_BUILD_CPU AND NOT PROJECT_IS_TOP_LEVEL)
        waltz_cuda_regression(cuda_wzp_interop cuda_wzp_interop "${tests}/wzp_interop.cpp")
        target_link_libraries(cuda_wzp_interop PRIVATE waltz_cpu)
    endif()
    waltz_cuda_regression(small_pwe_unit small_pwe_unit_test "${tests}/small_pwe.cpp")
    waltz_cuda_regression(pwe_roundtrip pwe_roundtrip_test "${tests}/pwe_roundtrip.cpp")
    add_test(NAME halo3d_roundtrip COMMAND pwe_roundtrip_test --halo)
    set_tests_properties(halo3d_roundtrip PROPERTIES LABELS GPU RUN_SERIAL TRUE)
    waltz_cuda_regression(halo3d_address halo3d_address_test "${tests}/halo3d_address.cpp")
    waltz_cuda_regression(all_halo_transform all_halo_transform_test tests/all_halo_transform.cu)
endif()

install(
    TARGETS waltz_shared
    EXPORT WaltzTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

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
