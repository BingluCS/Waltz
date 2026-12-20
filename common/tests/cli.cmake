cmake_minimum_required(VERSION 3.21)
if(NOT CLI OR NOT WORK)
  message(FATAL_ERROR "Pass -DCLI=<executable> and -DWORK=<scratch directory>")
endif()

string(RANDOM LENGTH 12 id)
set(dir "${WORK}/waltz-cli-${id}")
file(MAKE_DIRECTORY "${dir}")
function(run)
  execute_process(COMMAND "${CLI}" ${ARGN} WORKING_DIRECTORY "${dir}"
                  COMMAND_ERROR_IS_FATAL ANY)
endfunction()

# Help must work even when no accelerator is visible.
execute_process(COMMAND "${CMAKE_COMMAND}" -E env CUDA_VISIBLE_DEVICES=-1
                HIP_VISIBLE_DEVICES=-1 "${CLI}" -h COMMAND_ERROR_IS_FATAL ANY)

# Printable byte patterns encode finite little-endian IEEE-754 samples.
string(REPEAT "aaa?" 35 plane)
file(WRITE "${dir}/plane.f32" "${plane}")
execute_process(COMMAND "${CLI}" -f -2 7 5 -i plane.f32 -z missing-bound.wz
                WORKING_DIRECTORY "${dir}" RESULT_VARIABLE status)
if(NOT status MATCHES "^[1-9][0-9]*$" OR EXISTS "${dir}/missing-bound.wz")
  message(FATAL_ERROR "Expected a clean rejection of compression without -M")
endif()

run(-f -2 7 5 -i plane.f32 -z plane.wz -M REL 1e-3)
file(SIZE "${dir}/plane.wz" bytes)
if(NOT bytes EQUAL 32)
  message(FATAL_ERROR "Expected a 32-byte constant record, got ${bytes} bytes")
endif()
run(-f -2 7 5 -z plane.wz -o restored.f32)
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files plane.f32 restored.f32
                WORKING_DIRECTORY "${dir}" COMMAND_ERROR_IS_FATAL ANY)

string(REPEAT "aaaaaa@?aaaaaaP?" 540 volume)
file(WRITE "${dir}/volume.f64" "${volume}")
run(-d -3 12 10 9 -i volume.f64 -z volume.wz -M ABS 1e-6 -o combined.f64)
run(-d -3 12 10 9 -z volume.wz -o separate.f64)
file(SIZE "${dir}/combined.f64" bytes)
if(NOT bytes EQUAL 8640)
  message(FATAL_ERROR "Unexpected FP64 reconstruction size of ${bytes} bytes")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" -E compare_files combined.f64 separate.f64
                WORKING_DIRECTORY "${dir}" COMMAND_ERROR_IS_FATAL ANY)
file(REMOVE_RECURSE "${dir}")
