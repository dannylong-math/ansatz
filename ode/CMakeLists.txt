# ansatz::ode, time integration. See core/CMakeLists.txt for the pattern.
# It does not link to ansatz::linalg, as it only states what it needs from a vector.
add_library(ansatz_ode INTERFACE)
add_library(ansatz::ode ALIAS ansatz_ode)
target_include_directories(ansatz_ode INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_ode INTERFACE ansatz::core)
