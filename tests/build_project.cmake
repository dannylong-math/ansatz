# Configures and builds a project from scratch, so that no cached setting survives.
#   cmake -D SOURCE_DIR=<dir> -D BUILD_DIR=<dir> -D GENERATOR=<name> -D OPTIONS=<list>
#     [-D EXPECTED=<regex>] -P build_project.cmake
# With EXPECTED, one of the two steps has to fail with this error, see expect_error.cmake.
set(configure "${CMAKE_COMMAND}" --fresh -G "${GENERATOR}" -S "${SOURCE_DIR}" -B "${BUILD_DIR}" ${OPTIONS})
set(build "${CMAKE_COMMAND}" --build "${BUILD_DIR}")

if(NOT EXPECTED)
  execute_process(COMMAND ${configure} COMMAND_ERROR_IS_FATAL ANY)
  execute_process(COMMAND ${build} COMMAND_ERROR_IS_FATAL ANY)
  return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/expect_error.cmake")
execute_process(COMMAND ${configure} RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
if(result EQUAL 0)
  execute_process(COMMAND ${build} RESULT_VARIABLE result OUTPUT_VARIABLE build_output ERROR_VARIABLE build_output)
  string(APPEND output "${build_output}")
endif()
expect_error("${EXPECTED}" "${result}" "${output}")
