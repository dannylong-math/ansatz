# ansatz::tensor, fields in cells that are products of lines. See core/CMakeLists.txt for the
# pattern.
add_library(ansatz_tensor INTERFACE)
add_library(ansatz::tensor ALIAS ansatz_tensor)
target_include_directories(ansatz_tensor INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_tensor INTERFACE ansatz::linalg ansatz::sbp)
