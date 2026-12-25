# Unit tests with boost-ext/ut (https://github.com/boost-ext/ut).
#
# Each test file is declared at the end of this file, and becomes one test executable and
# one CTest test: io/parse_tests.cpp -> io_parse_tests. State which targets it needs:
#
#   ansatz_test(io/parse_tests.cpp LIBRARIES ansatz::io)
#
# A file with a test that differentiates with Enzyme is declared with DERIVATIVES:
#
#   ansatz_test(solve_tests.cpp DERIVATIVES LIBRARIES ansatz::solve)
#
# Enzyme relies on the optimizer and can crash the compiler without it, so such a file is
# only built if ANSATZ_DERIVATIVE_TESTS is on, as in the presets release and checked. It
# also gets the CTest label "derivatives". Tests of the same code that need no derivatives
# go in a file of their own, so that they run in every preset.
#
# Code shared by tests goes in headers.
#
#   ctest --test-dir build                            run everything
#   ctest --test-dir build -L derivatives             only the derivative tests
#   UT_TAGS='fn:a::*;!slow' ctest --test-dir build    select by tag, see runner.hpp

option(ANSATZ_DERIVATIVE_TESTS "Build the tests that use Enzyme; needs an optimized build" OFF)

# Tests use #include, not import. Scanning them for modules makes CMake 4.5 build
# the std module with the options below, which fails.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

include(FetchContent)
FetchContent_Declare(
  ut
  GIT_REPOSITORY https://github.com/boost-ext/ut.git
  GIT_TAG master # the branch ut develops on; releases are rare
  GIT_SHALLOW ON
  SYSTEM
  EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(ut)

# Not an OBJECT library: that is linked before the test file, and with GCC on
# macOS a failing assert then crashes.
add_library(test_main STATIC main.cpp)
target_link_libraries(test_main PUBLIC Boost::ut)
# Every test file must see the same runner, so include it from here.
if(MSVC)
  target_compile_options(test_main PUBLIC "/FI${CMAKE_CURRENT_SOURCE_DIR}/runner.hpp")
  target_compile_definitions(test_main PUBLIC _CRT_SECURE_NO_WARNINGS) # for std::getenv
else()
  target_compile_options(test_main PUBLIC "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/runner.hpp\"")
endif()

# ansatz_test(<file> [DERIVATIVES] LIBRARIES <target>...), see the top of this file
function(ansatz_test source)
  cmake_parse_arguments(PARSE_ARGV 1 arg "DERIVATIVES" "" "LIBRARIES")
  if(arg_UNPARSED_ARGUMENTS OR NOT arg_LIBRARIES)
    message(FATAL_ERROR "Use ansatz_test(<file> [DERIVATIVES] LIBRARIES <target>...)")
  endif()
  set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests "${source}")
  if(arg_DERIVATIVES AND NOT ANSATZ_DERIVATIVE_TESTS)
    message(STATUS "Leaving out ${source}, as ANSATZ_DERIVATIVE_TESTS is off")
    return()
  endif()

  cmake_path(REMOVE_EXTENSION source LAST_ONLY OUTPUT_VARIABLE name)
  string(MAKE_C_IDENTIFIER "${name}" name)
  add_executable(${name} "${source}")
  target_link_libraries(${name} PRIVATE test_main ${arg_LIBRARIES})
  add_test(NAME ${name} COMMAND ${name})

  # The exit code of runner.hpp when UT_TAGS leaves no test in the file.
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
  if(arg_DERIVATIVES)
    set_tests_properties(${name} PROPERTIES LABELS derivatives)
  endif()
endfunction()

# The code examples of the guides on the website.
ansatz_test(guides/core_tests.cpp LIBRARIES ansatz::core)
ansatz_test(guides/linalg_tests.cpp LIBRARIES ansatz::linalg)

if(ANSATZ_ALPAKA)
  ansatz_test(alpaka_tests.cpp LIBRARIES ansatz::core_alpaka)
else()
  message(STATUS "Leaving out alpaka_tests.cpp, as ANSATZ_ALPAKA is off")
  set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests alpaka_tests.cpp)
endif()
ansatz_test(backend_tests.cpp LIBRARIES ansatz::core)
ansatz_test(communication_tests.cpp LIBRARIES ansatz::core)
ansatz_test(context_tests.cpp LIBRARIES ansatz::core)
ansatz_test(derivative_tests.cpp DERIVATIVES LIBRARIES ansatz::ansatz)
ansatz_test(error_tests.cpp LIBRARIES ansatz::core)
ansatz_test(for_each_tests.cpp LIBRARIES ansatz::core)
ansatz_test(if_any_tests.cpp LIBRARIES ansatz::core)
ansatz_test(index_tests.cpp LIBRARIES ansatz::core)
ansatz_test(linalg/vector_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(math_tests.cpp LIBRARIES ansatz::core)
ansatz_test(memory_tests.cpp LIBRARIES ansatz::core)
ansatz_test(nonlin/kinsol_problems_tests.cpp LIBRARIES ansatz::core)
ansatz_test(nonlin/kinsol_reference_tests.cpp LIBRARIES ansatz::core)
ansatz_test(result_elision_tests.cpp LIBRARIES ansatz::core)
set_source_files_properties(result_elision_tests.cpp PROPERTIES COMPILE_OPTIONS -felide-constructors)
ansatz_test(result_tests.cpp LIBRARIES ansatz::core)
ansatz_test(simd_tests.cpp LIBRARIES ansatz::core)

# result_compile_test(<name> [<macro> <regex>]) compiles compile_failures/result.cpp as a
# test. With a macro defined, the compiler has to stop with an error that matches the regex.
#
# The options are read here, because cmake/cpp-checks.cmake later turns errors into warnings
# in the builds for the checks. The tests are about what every other build uses.
get_target_property(core_includes ansatz::core INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(core_definitions ansatz::core INTERFACE_COMPILE_DEFINITIONS)
get_target_property(core_options ansatz::core INTERFACE_COMPILE_OPTIONS)
list(TRANSFORM core_includes PREPEND "-I")
list(TRANSFORM core_definitions PREPEND "-D")
separate_arguments(cxx_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS}")
set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests compile_failures/result.cpp)

function(result_compile_test name)
  set(command "${CMAKE_CXX_COMPILER}" ${cxx_flags} -std=c++23 -fsyntax-only
      ${core_includes} ${core_definitions} ${core_options})
  if(ARGC GREATER 1)
    list(APPEND command "-D${ARGV1}")
  endif()
  add_test(NAME result_${name}
    COMMAND ${command} "${CMAKE_CURRENT_SOURCE_DIR}/compile_failures/result.cpp"
    COMMAND_EXPAND_LISTS)
  if(ARGC GREATER 1)
    set_tests_properties(result_${name} PROPERTIES PASS_REGULAR_EXPRESSION "error: ${ARGV2}")
  endif()
endfunction()

result_compile_test(compiles)
result_compile_test(drop_value DROP_VALUE "ignoring return value")
result_compile_test(drop_status DROP_STATUS "ignoring return value")
result_compile_test(drop_chained DROP_CHAINED "ignoring return value")
result_compile_test(drop_failure DROP_FAILURE "ignoring return value")
result_compile_test(drop_code DROP_CODE "ignoring return value")
result_compile_test(value_without_result VALUE_WITHOUT_RESULT "no viable conversion")
result_compile_test(result_in_result RESULT_IN_RESULT "static assertion failed[^\n]*a Result cannot be a Result")
result_compile_test(plain_enum PLAIN_ENUM "no matching function")
set(use_and_then "static assertion failed[^\n]*use and_then")
result_compile_test(transform_to_result TRANSFORM_TO_RESULT "${use_and_then}")
result_compile_test(transform_to_failure TRANSFORM_TO_FAILURE "${use_and_then}")
result_compile_test(transform_to_ok TRANSFORM_TO_OK "${use_and_then}")
result_compile_test(transform_to_code TRANSFORM_TO_CODE "${use_and_then}")
result_compile_test(recover_with_value RECOVER_WITH_VALUE
                    "static assertion failed[^\n]*given to or_else")

# A test file that is not declared would never run, and nobody would notice.
file(GLOB_RECURSE undeclared CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
     *.cpp *.cc *.cxx *.c++)
get_property(declared DIRECTORY PROPERTY ansatz_declared_tests)
list(REMOVE_ITEM undeclared main.cpp ${declared})
if(undeclared)
  message(FATAL_ERROR "Declare these with ansatz_test in tests/CMakeLists.txt: ${undeclared}")
endif()

# add_project_test(<name> <directory> [<option>...]) builds the project in a directory, which uses
# ansatz as another project would, as a test.
function(add_project_test name directory)
  add_test(NAME ${name}
    COMMAND "${CMAKE_COMMAND}"
      -D "SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/${directory}"
      -D "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}/${name}"
      -D "GENERATOR=${CMAKE_GENERATOR}"
      -D "OPTIONS=-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM};-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER};-DEnzyme_DIR=${Enzyme_DIR};${ARGN}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/build_project.cmake")
endfunction()

if(ANSATZ_ALPAKA)
  FetchContent_GetProperties(alpaka SOURCE_DIR alpaka_source)
  add_project_test(alpaka_consumer alpaka_consumer
                   -DANSATZ_ALPAKA=ON "-DFETCHCONTENT_SOURCE_DIR_ALPAKA=${alpaka_source}")
endif()

# The settings for the index sizes, each checked in a fresh build of index_sizes/.
function(add_index_sizes_test name)
  add_project_test(index_sizes_${name} index_sizes ${ARGN})
endfunction()

add_index_sizes_test(default -DEXPECTED_GLOBAL_BITS=64 -DEXPECTED_LOCAL_BITS=32)
add_index_sizes_test(both_32 -DANSATZ_GLOBAL_INDEX_BITS=32
                     -DEXPECTED_GLOBAL_BITS=32 -DEXPECTED_LOCAL_BITS=32)
add_index_sizes_test(both_64 -DANSATZ_LOCAL_INDEX_BITS=64
                     -DEXPECTED_GLOBAL_BITS=64 -DEXPECTED_LOCAL_BITS=64)
add_index_sizes_test(global_smaller -DANSATZ_GLOBAL_INDEX_BITS=32 -DANSATZ_LOCAL_INDEX_BITS=64)
set_tests_properties(index_sizes_global_smaller PROPERTIES
  PASS_REGULAR_EXPRESSION "ANSATZ_GLOBAL_INDEX_BITS \\(32\\) is smaller")
add_index_sizes_test(unsupported -DANSATZ_LOCAL_INDEX_BITS=16)
set_tests_properties(index_sizes_unsupported PROPERTIES
  PASS_REGULAR_EXPRESSION "ANSATZ_LOCAL_INDEX_BITS is '16'")
