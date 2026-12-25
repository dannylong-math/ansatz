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

ansatz_test(derivative_tests.cpp DERIVATIVES LIBRARIES ansatz::ansatz)
ansatz_test(error_tests.cpp LIBRARIES ansatz::core)
ansatz_test(index_tests.cpp LIBRARIES ansatz::core)
ansatz_test(nonlin/kinsol_problems_tests.cpp LIBRARIES ansatz::core)
ansatz_test(nonlin/kinsol_reference_tests.cpp LIBRARIES ansatz::core)

# A test file that is not declared would never run, and nobody would notice.
file(GLOB_RECURSE undeclared CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
     *.cpp *.cc *.cxx *.c++)
get_property(declared DIRECTORY PROPERTY ansatz_declared_tests)
list(REMOVE_ITEM undeclared main.cpp ${declared})
if(undeclared)
  message(FATAL_ERROR "Declare these with ansatz_test in tests/CMakeLists.txt: ${undeclared}")
endif()

# The settings for the index sizes, each checked in a fresh build of index_sizes/.
function(add_index_sizes_test name)
  add_test(NAME index_sizes_${name}
    COMMAND "${CMAKE_COMMAND}"
      -D "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}/index_sizes_${name}"
      -D "GENERATOR=${CMAKE_GENERATOR}"
      -D "OPTIONS=-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM};-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER};-DEnzyme_DIR=${Enzyme_DIR};${ARGN}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/index_sizes/build.cmake")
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
