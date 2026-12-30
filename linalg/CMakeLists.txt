# ansatz::linalg, vectors and the algebra on them. See core/CMakeLists.txt for the pattern.
add_library(ansatz_linalg INTERFACE)
add_library(ansatz::linalg ALIAS ansatz_linalg)
target_include_directories(ansatz_linalg INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_linalg INTERFACE ansatz::core)
