# A project that uses ansatz and only compiles if the index types have the expected sizes.
# ../CMakeLists.txt configures and builds it as a test, once for each choice of settings.
cmake_minimum_required(VERSION 3.28)
project(index_sizes LANGUAGES CXX)

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." ansatz)

file(CONFIGURE OUTPUT sizes.cpp @ONLY CONTENT [[
#include <ansatz/core/index.hpp>

static_assert(sizeof(ansatz::core::GlobalIndex) * 8 == @EXPECTED_GLOBAL_BITS@);
static_assert(sizeof(ansatz::core::LocalIndex) * 8 == @EXPECTED_LOCAL_BITS@);
]])
add_library(sizes OBJECT "${CMAKE_CURRENT_BINARY_DIR}/sizes.cpp")
target_link_libraries(sizes PRIVATE ansatz::core)
