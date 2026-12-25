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
