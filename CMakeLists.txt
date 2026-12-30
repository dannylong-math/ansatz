cmake_minimum_required(VERSION 3.28)

# Enzyme is a Clang plugin, so prefer Clang over the system's default compiler.
# An explicit CMAKE_CXX_COMPILER or CXX still wins, and is checked below.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR
   AND NOT DEFINED CMAKE_CXX_COMPILER AND NOT DEFINED ENV{CXX})
  find_program(ANSATZ_CLANGXX NAMES clang++ clang++-23 clang++-22)
  if(ANSATZ_CLANGXX)
    set(CMAKE_CXX_COMPILER "${ANSATZ_CLANGXX}")
  endif()
endif()

project(ansatz VERSION 0.1.0 LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL)
  include(cmake/cpp-checks.cmake) # sanitizers, coverage and static analysis, see CMakePresets.json
endif()

# With ccache, files that did not change are not compiled again, also in a new build directory. It
# notices another compiler or Enzyme plugin. -DCMAKE_CXX_COMPILER_LAUNCHER= turns it off.
if(PROJECT_IS_TOP_LEVEL AND NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER
   AND NOT DEFINED ENV{CMAKE_CXX_COMPILER_LAUNCHER})
  find_program(ANSATZ_CCACHE ccache)
  if(ANSATZ_CCACHE)
    # What ccache asks for with precompiled headers, which the tests use.
    set(CMAKE_CXX_COMPILER_LAUNCHER "${ANSATZ_CCACHE}" sloppiness=pch_defines,time_macros)
  endif()
endif()

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  message(FATAL_ERROR
    "ansatz needs Clang, because Enzyme is a Clang plugin. "
    "Found ${CMAKE_CXX_COMPILER_ID} (${CMAKE_CXX_COMPILER}). "
    "Configure a new build directory with -DCMAKE_CXX_COMPILER=clang++.")
endif()

# GLOBAL, so that projects which add ansatz as a subdirectory see its targets too.
find_package(Enzyme CONFIG REQUIRED GLOBAL)

string(REGEX MATCH "^[0-9]+" ansatz_clang_major "${CMAKE_CXX_COMPILER_VERSION}")
if(NOT Enzyme_LLVM_VERSION_MAJOR EQUAL ansatz_clang_major)
  message(FATAL_ERROR
    "Enzyme in ${Enzyme_DIR} was built for LLVM ${Enzyme_LLVM_VERSION_MAJOR}, "
    "but the compiler is Clang ${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER}). "
    "Set Enzyme_DIR or CMAKE_CXX_COMPILER so that they match.")
endif()

# With older versions, such as 0.0.263, derivatives can be wrong without any error. All versions
# call themselves 0.0.79, so this looks for the newest option of the plugin, which came with
# 0.0.313. It cannot tell 0.0.313 to 0.0.319 from 0.0.320.
# NO_CACHE, as Enzyme_DIR can change in the same build directory.
try_compile(ansatz_enzyme_is_new
  SOURCE_FROM_CONTENT enzyme_version.cpp "int main() {}\n"
  COMPILE_DEFINITIONS -mllvm -enzyme-max-tape-fields=-1
  LINK_LIBRARIES ClangEnzymeFlags
  OUTPUT_VARIABLE ansatz_enzyme_output
  NO_CACHE)
if(NOT ansatz_enzyme_is_new)
  if(ansatz_enzyme_output MATCHES "Unknown command line argument")
    message(FATAL_ERROR
      "Enzyme in ${Enzyme_DIR} is too old: ansatz needs Enzyme 0.0.320 or newer, as derivatives "
      "can be wrong with older versions. Set Enzyme_DIR to a newer one.")
  endif()
  message(FATAL_ERROR
    "The compiler does not work with the Enzyme plugin in ${Enzyme_DIR}:\n${ansatz_enzyme_output}")
endif()

# One directory and target per namespace, see core/CMakeLists.txt.
add_subdirectory(core)
add_subdirectory(linalg)
add_subdirectory(mesh)
add_subdirectory(nonlin)
add_subdirectory(eos)
add_subdirectory(chem) # uses eos
add_subdirectory(ode)
add_subdirectory(phys)
add_subdirectory(sbp)
add_subdirectory(tensor) # uses sbp

# Everything together, with derivatives.
add_library(ansatz INTERFACE)
add_library(ansatz::ansatz ALIAS ansatz)
target_link_libraries(ansatz INTERFACE
  ansatz::chem ansatz::core ansatz::derivatives ansatz::eos ansatz::linalg ansatz::mesh
  ansatz::nonlin ansatz::ode ansatz::phys ansatz::sbp ansatz::tensor)

if(PROJECT_IS_TOP_LEVEL)
  option(ANSATZ_BENCHMARKS "Build benchmarks, which downloads the libraries they compare with" OFF)
  option(ANSATZ_DERIVATIVE_TESTS
    "Build the examples and the tests that use Enzyme; needs an optimized build" OFF)
  enable_testing()
  if(ANSATZ_DERIVATIVE_TESTS)
    add_subdirectory(examples)
  endif()
  add_subdirectory(tests)
  if(ANSATZ_BENCHMARKS)
    add_subdirectory(benchmarks)
  endif()
endif()
