# For tests in which something has to fail, such as code that must not compile. CTest could look for
# the error itself with PASS_REGULAR_EXPRESSION, but then prints everything of a test that passed, with
# -V, and it does not notice if the command succeeds.
#
#   cmake -D COMMAND=<list> -D EXPECTED=<regex> -P expect_error.cmake
#
# Other scripts include this file for the function.

# expect_error(<regex> <result> <output>) prints one line if the command failed with a line that
# matches, and otherwise stops with the whole output.
function(expect_error expected result output)
  if(result EQUAL 0)
    message(FATAL_ERROR "${output}\nThis succeeded, but should have failed with: ${expected}")
  endif()
  if(NOT output MATCHES "[^\n]*(${expected})[^\n]*")
    message(FATAL_ERROR "${output}\nThis failed with ${result}, but not with: ${expected}")
  endif()
  message(STATUS "Failed as expected: ${CMAKE_MATCH_0}")
endfunction()

if(CMAKE_SCRIPT_MODE_FILE STREQUAL CMAKE_CURRENT_LIST_FILE)
  execute_process(COMMAND ${COMMAND} RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
  expect_error("${EXPECTED}" "${result}" "${output}")
endif()
