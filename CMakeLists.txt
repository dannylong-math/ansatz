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

# One directory and target per namespace, see core/CMakeLists.txt.
add_subdirectory(core)

# Everything together, and the Enzyme plugin.
add_library(ansatz INTERFACE)
add_library(ansatz::ansatz ALIAS ansatz)
target_include_directories(ansatz INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(ansatz INTERFACE cxx_std_23)
target_link_libraries(ansatz INTERFACE ansatz::core ClangEnzymeFlags) # loads the plugin in every consumer

# What the checks need to work with Enzyme. The presets asan, coverage and analyze set
# CPP_CHECKS; it is empty in a normal build.
if(CPP_CHECKS STREQUAL "asan")
  # Enzyme cannot differentiate calls to UBSan's error handlers, so trap instead. Undefined
  # behaviour then ends the test without a message; a debugger shows the line.
  target_compile_options(ansatz INTERFACE -fsanitize-trap=undefined)
elseif(CPP_CHECKS STREQUAL "coverage")
  # Coverage counters are globals without a derivative. Without this, Enzyme rejects them.
  target_compile_options(ansatz INTERFACE "SHELL:-mllvm -enzyme-globals-default-inactive=1")
elseif(CPP_CHECKS STREQUAL "analyze")
  # clang-tidy takes Enzyme for a plugin of its static analyzer, and warns that it is not.
  target_compile_options(ansatz INTERFACE -Wno-analyzer-incompatible-plugin)
endif()

if(PROJECT_IS_TOP_LEVEL)
  enable_testing()
  add_subdirectory(tests)
endif()
