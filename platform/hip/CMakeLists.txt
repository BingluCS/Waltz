cmake_minimum_required(VERSION 3.21)
project(WaltzDCU LANGUAGES CXX HIP)
include(GNUInstallDirs)
include(CTest)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
option(WALTZ_DCU_TUNED "Use measured native wave64 schedules" ON)
option(WALTZ_CPU_BUILD_TESTS "Build CPU tests" ${BUILD_TESTING})

get_filename_component(WALTZ_CPU_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../cpu" ABSOLUTE)
add_subdirectory("${WALTZ_CPU_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/cpu")

# Some DTK Clang builds diagnose ordinary fallthrough in *void* functions.
# Probe the compiler itself so upstream Clang keeps its return diagnostics.
if(CMAKE_HIP_COMPILER_ID STREQUAL "Clang")
  set(probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/void_return.hip")
  file(WRITE "${probe}" "void store(int* p) { *p = 0; }\nint main() { return 0; }\n")
  try_compile(hip_void_ok "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/void_return"
              "${probe}" OUTPUT_VARIABLE hip_void_log)
  if(hip_void_log MATCHES "(warning|error): void function is missing a return statement")
    message(STATUS "DTK void-return diagnostic detected, disabling -Wreturn-type for HIP targets")
    add_compile_options($<$<COMPILE_LANGUAGE:HIP>:-Wno-return-type>)
  endif()
endif()

add_library(waltz_hip SHARED src/waltz.hip src/lossless/wzp.hip)
target_include_directories(waltz_hip
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:include>
  PRIVATE src)
target_compile_definitions(waltz_hip PUBLIC WALTZ_DCU_TUNED=$<BOOL:${WALTZ_DCU_TUNED}>)
target_compile_options(waltz_hip PRIVATE -O3 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee)

add_executable(waltz examples/waltz.hip)
target_link_libraries(waltz PRIVATE waltz_hip)
set_target_properties(waltz PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")

if(BUILD_TESTING)
  foreach(t small_pwe pwe_roundtrip interop workspace)
    add_executable(${t} tests/${t}.hip)
    target_include_directories(${t} PRIVATE src "${WALTZ_CPU_DIR}/include" "${WALTZ_CPU_DIR}/src")
    target_compile_options(${t} PRIVATE -O2 -ffp-contract=off -fno-fast-math -fdenormal-fp-math=ieee)
    target_link_libraries(${t} PRIVATE waltz_hip)
  endforeach()
  target_link_libraries(interop PRIVATE waltz_cpu ${CMAKE_DL_LIBS})
  target_compile_definitions(interop PRIVATE
    WALTZ_PRODUCTION_LIBRARY="$<TARGET_FILE:waltz_hip>")
  add_executable(fusion_wzp tests/fusion_wzp.hip)
  target_include_directories(fusion_wzp PRIVATE "${WALTZ_CPU_DIR}/src")
  target_link_libraries(fusion_wzp PRIVATE waltz_hip waltz_cpu)
  add_test(NAME hip_fusion_wzp COMMAND fusion_wzp)
  add_test(NAME hip_fusion_odd_xy COMMAND interop --2d --case f32 241 129 1 0.001 2)
  add_test(NAME hip_fusion_brick3d COMMAND interop --case f32 256 128 128 0.0001 3)
  add_test(NAME hip_fusion_ragged3d COMMAND interop --offset-io --case f32 132 129 131 0.001 2)
  add_test(NAME hip_workspace COMMAND workspace)
  add_test(NAME hip_small_pwe COMMAND small_pwe)
  add_test(NAME hip_roundtrip COMMAND pwe_roundtrip)
  add_test(NAME hip_3d_interop COMMAND interop --full)
  add_test(NAME hip_2d_interop COMMAND interop --2d --full)
endif()

install(TARGETS waltz_hip waltz waltz_cpu waltz_cpu_cli
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include PATTERN "Blob.hpp" EXCLUDE PATTERN "PackedPwe.hpp" EXCLUDE PATTERN "Archive.hpp" EXCLUDE)
foreach(header Blob PackedPwe Archive Constant Bitplanes)
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../../include/utils/${header}.hpp" DESTINATION include/utils)
endforeach()
install(FILES "${WALTZ_CPU_DIR}/include/waltz_cpu.h" DESTINATION include)
