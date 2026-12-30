# ansatz::core, the foundation below every other namespace.
#
# Each namespace has a directory like this one, with its own target and include directory:
#
#   <name>/CMakeLists.txt             defines ansatz::<name>
#   <name>/include/ansatz/<name>/     its headers
#
# It links to the namespaces it uses, and to no others. Including a header of any other
# namespace then fails to compile, which keeps the dependencies going one way. Add the
# directory to the top-level CMakeLists.txt, after those it uses, and link the ansatz
# target to it.

set(ANSATZ_GLOBAL_INDEX_BITS 64 CACHE STRING "Size of an index across all ranks: 32 or 64")
set(ANSATZ_LOCAL_INDEX_BITS 32 CACHE STRING "Size of an index within a rank or node: 32 or 64")
foreach(setting IN ITEMS ANSATZ_GLOBAL_INDEX_BITS ANSATZ_LOCAL_INDEX_BITS)
  set_property(CACHE ${setting} PROPERTY STRINGS 32 64)
  if(NOT "${${setting}}" MATCHES "^(32|64)$")
    message(FATAL_ERROR "${setting} is '${${setting}}'; use 32 or 64")
  endif()
endforeach()
if(ANSATZ_GLOBAL_INDEX_BITS LESS ANSATZ_LOCAL_INDEX_BITS)
  message(FATAL_ERROR
    "ANSATZ_GLOBAL_INDEX_BITS (${ANSATZ_GLOBAL_INDEX_BITS}) is smaller than "
    "ANSATZ_LOCAL_INDEX_BITS (${ANSATZ_LOCAL_INDEX_BITS}), "
    "but every local index must fit into a global one.")
endif()

add_library(ansatz_core INTERFACE)
add_library(ansatz::core ALIAS ansatz_core)
target_include_directories(ansatz_core INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(ansatz_core INTERFACE cxx_std_23)
# Dropping a returned Result must not compile, also in the projects that use ansatz.
# Clang reports it as unused-value when the class is [[nodiscard]], and as unused-result, which
# is part of unused-value, when the function is.
target_compile_options(ansatz_core INTERFACE -Werror=unused-value)
# In builds with assertions, Result notices a missing check only if the compiler moves a
# returned result instead of building it in the caller, see result.hpp. This changes the code
# of whoever uses it, so other projects decide for themselves.
if(PROJECT_IS_TOP_LEVEL)
  target_compile_options(ansatz_core INTERFACE $<$<NOT:$<CONFIG:Release>>:-fno-elide-constructors>)
endif()
target_compile_definitions(ansatz_core INTERFACE
  ANSATZ_GLOBAL_INDEX_BITS=${ANSATZ_GLOBAL_INDEX_BITS}
  ANSATZ_LOCAL_INDEX_BITS=${ANSATZ_LOCAL_INDEX_BITS})

# ansatz::derivatives, which code that calls ansatz/core/derivatives.hpp links to as well.
#
# It is separate because it loads the Enzyme plugin, which only works reliably with
# optimization. Whatever links to ansatz::core alone can be built in any way.
add_library(ansatz_derivatives INTERFACE)
add_library(ansatz::derivatives ALIAS ansatz_derivatives)
target_link_libraries(ansatz_derivatives INTERFACE ansatz::core ClangEnzymeFlags)
# Reverse mode keeps values on the heap, aligned to 16 bytes only, and in two cases Enzyme
# still expects the alignment of a wide Simd there, so that the program crashes with AVX:
# - Local arrays of a function that is not inlined. Inlining all calls keeps them on the stack.
#   It also avoids the error "Cannot deduce type of copy".
# - Copies of an array that a loop reads, up to at least Enzyme 0.0.263 and no longer in
#   0.0.320. Without this cache, each value is stored by itself.
#
# Enzyme follows the types of numbers only in the first bytes of an array: 500 by default, and 100
# where a loop counts through it. Copying longer arrays, such as 9 Simd<double, 8>, can then give
# "Cannot deduce type of copy".
target_compile_options(ansatz_derivatives INTERFACE
  "SHELL:-mllvm -enzyme-inline=1"
  "SHELL:-mllvm -enzyme-loop-invariant-cache=0"
  "SHELL:-mllvm -enzyme-max-type-offset=8000"
  "SHELL:-mllvm -enzyme-max-int-offset=8000")
# Clang notes on calls of log and the like that they may set errno. Enzyme does not know what to do with
# the note on some of them, and prints "unknown tbaa call instruction" for each, hundreds of times in a
# file. Nothing in ansatz reads errno after a mathematical function.
target_compile_options(ansatz_derivatives INTERFACE -fno-math-errno)
if(CPP_CHECKS STREQUAL "analyze")
  # clang-tidy takes Enzyme for a plugin of its static analyzer, and warns that it is not.
  target_compile_options(ansatz_derivatives INTERFACE -Wno-analyzer-incompatible-plugin)
elseif(CPP_CHECKS STREQUAL "coverage")
  # Enzyme needs the optimizer, and with counters in the code -O1 is not always enough. The counts
  # stay right, as Clang places the counters before it optimizes.
  target_compile_options(ansatz_derivatives INTERFACE -O2)
endif()

# Communication between processes, for <ansatz/core/mpi.hpp>. Nothing else needs MPI.
option(ANSATZ_MPI "Provide ansatz::core_mpi, which needs MPI 3.0 or newer" OFF)
if(ANSATZ_MPI)
  set(MPI_CXX_SKIP_MPICXX ON) # the C++ interface, which MPI 3.0 removed
  # GLOBAL, for projects that add ansatz as a subdirectory.
  find_package(MPI 3.0 REQUIRED COMPONENTS CXX GLOBAL)
  add_library(ansatz_core_mpi INTERFACE)
  add_library(ansatz::core_mpi ALIAS ansatz_core_mpi)
  target_link_libraries(ansatz_core_mpi INTERFACE ansatz::core MPI::MPI_CXX)
endif()

# Loops that run through alpaka, for <ansatz/core/alpaka.hpp>. Nothing else needs alpaka.
#
# Targets that link to it need the property CXX_SCAN_FOR_MODULES OFF. CMake otherwise scans C++20
# code for modules, and clang-scan-deps 22 fails on the digit separators in alpaka's macros. The
# property cannot be set from here.
option(ANSATZ_ALPAKA "Provide ansatz::core_alpaka, which downloads alpaka" OFF)
if(ANSATZ_ALPAKA)
  include(FetchContent)
  FetchContent_Declare(
    alpaka
    URL https://github.com/alpaka-group/alpaka/archive/eb677e8d7f70d79b35df25d9002f94ba669b6f44.tar.gz # 3.0.0
    URL_HASH SHA256=acb5004f0bdd2568e11bdb5b618ac054980b0261d8c0cd6e8d1d74bcc9057614
    # Only the headers. alpaka's own CMake code looks for OpenMP and hwloc, and wants
    # alpaka_finalize to be called for each target that uses it.
    SOURCE_SUBDIR include)
  FetchContent_MakeAvailable(alpaka)
  if(NOT EXISTS "${alpaka_SOURCE_DIR}/include/alpaka/onHost")
    message(FATAL_ERROR
      "There is no alpaka 3 in '${alpaka_SOURCE_DIR}'. Set FETCHCONTENT_SOURCE_DIR_ALPAKA to the "
      "source code of alpaka or to the folder where it is installed, or leave it out to download "
      "alpaka.")
  endif()
  find_package(Threads REQUIRED GLOBAL)

  add_library(ansatz_core_alpaka INTERFACE)
  add_library(ansatz::core_alpaka ALIAS ansatz_core_alpaka)
  target_include_directories(ansatz_core_alpaka SYSTEM INTERFACE "${alpaka_SOURCE_DIR}/include")
  target_link_libraries(ansatz_core_alpaka INTERFACE ansatz::core Threads::Threads)
  # What alpaka would otherwise use whenever it finds the headers.
  target_compile_definitions(ansatz_core_alpaka INTERFACE
    ALPAKA_DISABLE_HWLOC     # lets a rank run on all cores again, see alpaka.hpp
    ALPAKA_DISABLE_TBB       # would have to be linked
    ALPAKA_DISABLE_STD_SIMD) # does not compile with libc++
endif()
