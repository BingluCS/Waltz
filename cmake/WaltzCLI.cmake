include_guard(GLOBAL)
option(WALTZ_BUILD_EXAMPLES "Build one command-line program per enabled backend" ON)

function(waltz_install_cli target)
  if(APPLE)
    set_target_properties(${target} PROPERTIES INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
  elseif(UNIX)
    set_target_properties(${target} PROPERTIES INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
  endif()
  install(TARGETS ${target} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endfunction()

# Call from the backend's subdirectory. CMake scopes the source LANGUAGE
# property to that directory, so CUDA and HIP can compile the same file.
function(waltz_add_cli backend tests)
  if(NOT WALTZ_BUILD_EXAMPLES)
    return()
  endif()
  string(TOUPPER "${backend}" language)
  set(source "${WALTZ_ROOT}/examples/waltz.cpp")
  set(target waltz_${backend}_driver)
  add_executable(${target} "${source}")
  target_compile_definitions(${target} PRIVATE WALTZ_CLI_${language}=1)
  target_link_libraries(${target} PRIVATE Waltz::${backend})
  if(NOT backend STREQUAL "cpu")
    set_source_files_properties("${source}" PROPERTIES LANGUAGE ${language})
    target_include_directories(${target} PRIVATE "${WALTZ_ROOT}/common/gpu")
  endif()
  set_target_properties(${target} PROPERTIES OUTPUT_NAME "waltz_${backend}"
                        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  waltz_install_cli(${target})

  if(tests)
    add_test(NAME ${backend}_cli COMMAND "${CMAKE_COMMAND}"
      "-DCLI=$<TARGET_FILE:${target}>" "-DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli-${backend}"
      -P "${WALTZ_ROOT}/common/tests/cli.cmake")
    if(NOT backend STREQUAL "cpu")
      set_tests_properties(${backend}_cli PROPERTIES LABELS GPU RUN_SERIAL TRUE)
    endif()
  endif()
endfunction()
