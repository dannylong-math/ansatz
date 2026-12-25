# Builds the generator of the KINSOL reference data. A project of its own, which the build of
# ansatz never enters. Use generate.cmake, which configures, builds and runs it.
cmake_minimum_required(VERSION 3.28)
project(kinsol_reference LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(SUNDIALS_ENABLE_C_EXAMPLES OFF CACHE BOOL "")
set(SUNDIALS_ENABLE_EXAMPLES_INSTALL OFF CACHE BOOL "")
# Fused operations would make the last digits depend on the processor.
add_compile_options(-ffp-contract=off)

include(FetchContent)
FetchContent_Declare(
  sundials
  URL https://github.com/LLNL/sundials/releases/download/v7.9.0/kinsol-7.9.0.tar.gz
  URL_HASH SHA256=cf9edf90d30a1151dc5443466480ba6dfc65d521a50274912ce3f3c006282cbc)
FetchContent_MakeAvailable(sundials)

add_executable(generate generate.cpp)
target_compile_features(generate PRIVATE cxx_std_23)
target_compile_options(generate PRIVATE -Wall -Wextra)
target_include_directories(generate PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../tests/nonlin")
target_link_libraries(generate PRIVATE
  SUNDIALS::kinsol_static SUNDIALS::nvecserial_static SUNDIALS::sunlinsolspgmr_static)
