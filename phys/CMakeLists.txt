# ansatz::phys, governing equations as kernels on cells. See core/CMakeLists.txt for the pattern.
# It does not link to ansatz::mesh, as it only states what it needs from a mesh.
# Users of phys/pure_fluid.hpp link to ansatz::eos themselves, which loads the Enzyme plugin.
add_library(ansatz_phys INTERFACE)
add_library(ansatz::phys ALIAS ansatz_phys)
target_include_directories(ansatz_phys INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_phys INTERFACE ansatz::linalg ansatz::tensor)
