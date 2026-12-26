# ansatz::eos, equations of state. See core/CMakeLists.txt for the pattern.
# It takes derivatives, so whatever links to it loads the Enzyme plugin.
add_library(ansatz_eos INTERFACE)
add_library(ansatz::eos ALIAS ansatz_eos)
target_include_directories(ansatz_eos INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_eos INTERFACE ansatz::derivatives ansatz::linalg ansatz::nonlin)
