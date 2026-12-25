# ansatz::mesh, meshes and how they are split between ranks. See core/CMakeLists.txt for the pattern.
add_library(ansatz_mesh INTERFACE)
add_library(ansatz::mesh ALIAS ansatz_mesh)
target_include_directories(ansatz_mesh INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_mesh INTERFACE ansatz::core)
