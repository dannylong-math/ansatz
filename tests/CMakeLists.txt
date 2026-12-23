# Unit tests with boost-ext/ut (https://github.com/boost-ext/ut).
#
# Every C++ source file below this directory, except main.cpp, becomes one test
# executable and one CTest test: io/parse_tests.cpp -> io_parse_tests. New files
# are picked up by the next build. Code shared by tests goes in headers.
#
#   ctest --test-dir build                            run everything
#   UT_TAGS='fn:a::*;!slow' ctest --test-dir build    select by tag, see runner.hpp

# The targets under test, linked into every test executable.
set(TEST_LIBRARIES ansatz::ansatz)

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

file(GLOB_RECURSE test_sources CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
     *.cpp *.cc *.cxx *.c++)
list(REMOVE_ITEM test_sources main.cpp)

foreach(source IN LISTS test_sources)
  cmake_path(REMOVE_EXTENSION source LAST_ONLY OUTPUT_VARIABLE name)
  string(MAKE_C_IDENTIFIER "${name}" name)

  add_executable(${name} "${source}")
  target_link_libraries(${name} PRIVATE test_main ${TEST_LIBRARIES})
  add_test(NAME ${name} COMMAND ${name})

  # The exit code of runner.hpp when UT_TAGS leaves no test in the file.
  set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()
