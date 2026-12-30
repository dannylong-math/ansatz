# A project that uses the alpaka backend as the README says. ../CMakeLists.txt configures and
# builds it as a test, with the alpaka that is already there.
cmake_minimum_required(VERSION 3.28)
project(alpaka_consumer LANGUAGES CXX)

add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." ansatz)

file(CONFIGURE OUTPUT main.cpp @ONLY CONTENT [[
#include <ansatz/core/alpaka.hpp>
#include <ansatz/core/context.hpp>

int main() { const ansatz::core::Context context{ansatz::core::backend::Alpaka()}; }
]])
add_executable(consumer "${CMAKE_CURRENT_BINARY_DIR}/main.cpp")
target_link_libraries(consumer PRIVATE ansatz::core_alpaka)
set_target_properties(consumer PROPERTIES CXX_SCAN_FOR_MODULES OFF)
