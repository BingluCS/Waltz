include_guard(GLOBAL)

# All backends install the same public surface. The codec implementation
# and its tests get access to common/ only in the build tree.
install(DIRECTORY "${WALTZ_ROOT}/include/" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.hpp" PATTERN "*.h")

function(waltz_public_api target)
  target_sources(${target} PRIVATE "${WALTZ_ROOT}/common/format/Archive.cpp")
  target_compile_features(${target} PUBLIC cxx_std_17)
  target_include_directories(${target}
    PUBLIC $<BUILD_INTERFACE:${WALTZ_ROOT}/include>
           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE "${WALTZ_ROOT}/common")
endfunction()
