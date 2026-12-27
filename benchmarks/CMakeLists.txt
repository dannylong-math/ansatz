# Benchmarks, which only this folder's comparison libraries are downloaded for.
#
#   cmake --preset benchmarks && cmake --build --preset benchmarks
#   ctest --preset benchmarks                  checks that all variants give equal results
#   taskset -c 2 build/benchmarks/benchmarks/simd_O3_native
#
# taskset keeps a program on one core. Take the best of several runs, at different moments.

if(NOT ANSATZ_ALPAKA)
  message(FATAL_ERROR "ANSATZ_BENCHMARKS compares with alpaka, so it needs ANSATZ_ALPAKA too")
endif()
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  message(WARNING "Benchmarks need CMAKE_BUILD_TYPE=Release, as assertions take time")
endif()

set(CMAKE_CXX_SCAN_FOR_MODULES OFF) # see ANSATZ_ALPAKA in core/CMakeLists.txt

include(FetchContent)
# Only the headers of each library, without its own CMake code.
FetchContent_Declare(
  xsimd # BSD-3-Clause
  URL https://github.com/xtensor-stack/xsimd/archive/e88a72831858123924f7118f345dfe5d70d95991.tar.gz # 14.3.0
  URL_HASH SHA256=9b9f6d92f4502d7d60861282deee7b5d3e2ea84ed29aceaa02d7e25f1c01de89
  SOURCE_SUBDIR include)
FetchContent_Declare(
  highway # Apache-2.0 or BSD-3-Clause
  URL https://github.com/google/highway/archive/2607d3b5b0113992fe84d3848859eae13b3b52c1.tar.gz # 1.4.0
  URL_HASH SHA256=741d705781e0b3e406beda8f1f994fbae01321237ce8023a1ad90fbaf7940c25
  SOURCE_SUBDIR hwy)
FetchContent_Declare(
  eigen # MPL-2.0
  URL https://gitlab.com/libeigen/eigen/-/archive/bc3b39870ecb690a623a3f49149a358b95c5781d/eigen-bc3b39870ecb690a623a3f49149a358b95c5781d.tar.gz # 5.0.1
  URL_HASH SHA256=5f6557d1aca6e959a4b955c55f2935261fd30de59c0c79e35bc6d5cbe1de22d1
  SOURCE_SUBDIR Eigen)
FetchContent_MakeAvailable(xsimd highway eigen)
FetchContent_GetProperties(alpaka) # sets alpaka_SOURCE_DIR here

add_library(comparison_libraries INTERFACE)
target_include_directories(comparison_libraries SYSTEM INTERFACE
  "${xsimd_SOURCE_DIR}/include" "${highway_SOURCE_DIR}" "${eigen_SOURCE_DIR}" "${alpaka_SOURCE_DIR}/include")
target_compile_definitions(comparison_libraries INTERFACE
  HWY_HEADER_ONLY EIGEN_MPL2_ONLY
  # Not ALPAKA_DISABLE_STD_SIMD, unlike ansatz::core_alpaka: alpaka's SIMD is faster with it.
  ALPAKA_DISABLE_HWLOC ALPAKA_DISABLE_TBB)

add_custom_target(benchmarks) # all programs

# One program for each set of options, as a program must not mix code for different processors.
function(ansatz_benchmark name source)
  cmake_parse_arguments(PARSE_ARGV 2 arg "" "" "LIBRARIES")
  foreach(options IN ITEMS "-O2" "-O3" "-O2 -march=native" "-O3 -march=native")
    string(REPLACE " -march=" "_" program "${name}${options}")
    string(REPLACE "-" "_" program "${program}")
    add_executable(${program} ${source})
    target_link_libraries(${program} PRIVATE ${arg_LIBRARIES})
    # After those of the build type, so they win.
    separate_arguments(list UNIX_COMMAND "${options}")
    target_compile_options(${program} PRIVATE ${list})
    target_compile_definitions(${program} PRIVATE "BENCHMARK_OPTIONS=\"${options}\"")
    add_dependencies(benchmarks ${program})
    add_test(NAME benchmark_${program} COMMAND ${program} --check)
    set_tests_properties(benchmark_${program} PROPERTIES LABELS benchmark)
  endforeach()
endfunction()

ansatz_benchmark(simd simd.cpp LIBRARIES ansatz::core ansatz::linalg comparison_libraries)
ansatz_benchmark(reaction reaction.cpp LIBRARIES ansatz::derivatives ansatz::linalg comparison_libraries)
ansatz_benchmark(temperature temperature.cpp LIBRARIES ansatz::eos)
# With the vector functions of glibc for the exp and log of core::Simd. In the other programs, Clang
# calls the usual functions for each lane.
find_library(ANSATZ_LIBMVEC mvec)
if(ANSATZ_LIBMVEC AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
  ansatz_benchmark(reaction_libmvec reaction.cpp
                   LIBRARIES ansatz::derivatives ansatz::linalg comparison_libraries "${ANSATZ_LIBMVEC}")
  foreach(options IN ITEMS O2 O3 O2_native O3_native)
    target_compile_options(reaction_libmvec_${options} PRIVATE -fveclib=libmvec)
  endforeach()
endif()
