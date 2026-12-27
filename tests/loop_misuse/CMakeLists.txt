# Takes the derivative of a whole loop, which must not compile. ../CMakeLists.txt configures and
# builds this project as a test for each MISTAKE, and once without any, which has to succeed.
cmake_minimum_required(VERSION 3.28)
project(loop_misuse LANGUAGES CXX)

set(MISTAKE "" CACHE STRING "Mistake in main.cpp to compile")
add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../.." ansatz)

add_executable(loop_misuse main.cpp)
target_link_libraries(loop_misuse PRIVATE ansatz::derivatives)
# Enzyme's error stops the compiler, which would write files to report a bug.
target_compile_options(loop_misuse PRIVATE -O2 -fno-crash-diagnostics)
target_compile_definitions(loop_misuse PRIVATE ${MISTAKE})
set_target_properties(loop_misuse PROPERTIES CXX_SCAN_FOR_MODULES OFF)
if(ANSATZ_ALPAKA)
  target_link_libraries(loop_misuse PRIVATE ansatz::core_alpaka)
endif()
