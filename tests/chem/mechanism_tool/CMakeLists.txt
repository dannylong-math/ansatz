# Tests of tools/mechanism/, which needs Python 3.9 or newer and PyYAML. ansatz itself needs neither,
# so without them the tests are left out.
find_package(Python3 3.9 COMPONENTS Interpreter QUIET)
set(yaml_missing 1)
if(Python3_Interpreter_FOUND)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import yaml"
                  RESULT_VARIABLE yaml_missing OUTPUT_QUIET ERROR_QUIET)
endif()
if(yaml_missing)
  set(message "Leaving out the tests of tools/mechanism, as there is no Python 3.9 with PyYAML")
  message(STATUS "${message}")
  if(DEFINED ENV{GITHUB_ACTIONS})
    message(NOTICE "::warning::${message}") # GitHub shows it on the page of the run
  endif()
  return()
endif()

add_test(NAME chem_mechanism_tool
  COMMAND "${Python3_EXECUTABLE}" -B -m unittest discover -s "${CMAKE_CURRENT_SOURCE_DIR}")
