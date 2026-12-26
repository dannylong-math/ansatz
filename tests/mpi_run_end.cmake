# Runs COMMAND, a list, and expects that it fails and that its output matches EXPECTED.
execute_process(COMMAND ${COMMAND} RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
if(result EQUAL 0)
  message(FATAL_ERROR "The run ended as a success:\n${output}")
endif()
# Open MPI writes messages of its own, between two lines of dashes, to the same stream. They can end up
# in the middle of ours, so look also at the output without them.
string(REGEX REPLACE "-----+\n([^-]|-[^-])*-----+\n" "" ours "${output}")
if(NOT output MATCHES "${EXPECTED}" AND NOT ours MATCHES "${EXPECTED}")
  message(FATAL_ERROR "The output does not match '${EXPECTED}':\n${output}")
endif()
