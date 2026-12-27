# Writes commit.hpp with the commit that is built, at each build. The file only changes if the commit does.
execute_process(COMMAND git describe --always --dirty --exclude=* WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  set(commit unknown)
endif()
file(CONFIGURE OUTPUT "${OUTPUT}" CONTENT "inline constexpr char benchmark_commit[] = \"@commit@\";\n" @ONLY)
