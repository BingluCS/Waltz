cmake_minimum_required(VERSION 3.21)

project(
    Waltz
    VERSION 0.1.0
    DESCRIPTION "GPU lossy compression for 2D and 3D scientific floating-point fields"
    LANGUAGES CXX CUDA)

include(GNUInstallDirs)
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

set_target_properties(waltz_shared PROPERTIES OUTPUT_NAME waltz EXPORT_NAME waltz)
target_compile_features(waltz_shared PUBLIC cxx_std_17 PRIVATE cuda_std_17)
target_compile_definitions(
    waltz_shared
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,Clang>:__STRICT_ANSI__>)
target_compile_options(
    waltz_shared
    PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda;--expt-relaxed-constexpr;-Wno-deprecated-declarations>
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CXX>:-O3>)
target_include_directories(
    waltz_shared
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/lossless/lc
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(
    waltz_shared
    PUBLIC CUDA::cudart
    PRIVATE CUDA::cuda_driver)

if(WALTZ_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

if(WALTZ_BUILD_TOOLS)
    add_executable(wzp_gpu_bench tools/wzp_gpu_bench.cu)
    target_link_libraries(wzp_gpu_bench PRIVATE Waltz::waltz CUDA::cudart)
endif()

if(WALTZ_BUILD_TESTS)
    enable_testing()
    add_executable(wzp_single_kernel_test tools/wzp_single_kernel_test.cu)
    target_link_libraries(wzp_single_kernel_test PRIVATE Waltz::waltz CUDA::cudart)
    add_test(NAME wzp_roundtrip COMMAND wzp_single_kernel_test)
    set_tests_properties(wzp_roundtrip PROPERTIES TIMEOUT 180)
    add_executable(wzp_fused_decode_test tools/wzp_fused_decode_test.cu)
    target_link_libraries(wzp_fused_decode_test PRIVATE Waltz::waltz CUDA::cudart)
    add_test(NAME wzp_fused_decode COMMAND wzp_fused_decode_test)
    set_tests_properties(wzp_fused_decode PROPERTIES TIMEOUT 180)

    function(waltz_cuda_regression name source)
        add_executable(${name}_test ${source})
        target_include_directories(${name}_test PRIVATE src)
        target_compile_options(${name}_test PRIVATE
            $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda;--expt-relaxed-constexpr>)
        target_link_libraries(${name}_test PRIVATE Waltz::waltz)
        add_test(NAME ${name} COMMAND ${name}_test)
    endfunction()
    waltz_cuda_regression(small_pwe_unit tests/small_pwe.cu)
    waltz_cuda_regression(pwe_roundtrip tests/pwe_roundtrip.cu)
    waltz_cuda_regression(halo3d_roundtrip tests/halo3d_roundtrip.cu)
    waltz_cuda_regression(halo3d_address tests/halo3d_address.cu)
    waltz_cuda_regression(all_halo_transform tests/all_halo_transform.cu)
    set_tests_properties(
        wzp_roundtrip wzp_fused_decode small_pwe_unit pwe_roundtrip
        halo3d_roundtrip halo3d_address all_halo_transform
        PROPERTIES LABELS GPU RUN_SERIAL TRUE)
endif()

install(
    TARGETS waltz_shared
    EXPORT WaltzTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

configure_package_config_file(
    cmake/WaltzConfig.cmake.in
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
