# ansatz::sbp, nodes, weights and derivative matrices on a line, and time slabs made from them. See
# core/CMakeLists.txt for the pattern.
add_library(ansatz_sbp INTERFACE)
add_library(ansatz::sbp ALIAS ansatz_sbp)
target_include_directories(ansatz_sbp INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_sbp INTERFACE ansatz::linalg)
