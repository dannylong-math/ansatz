# ansatz::nonlin, solvers for nonlinear equations. See core/CMakeLists.txt for the pattern.
#
# Code that lets a solver take derivatives with Enzyme links to ansatz::derivatives as well.
add_library(ansatz_nonlin INTERFACE)
add_library(ansatz::nonlin ALIAS ansatz_nonlin)
target_include_directories(ansatz_nonlin INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_nonlin INTERFACE ansatz::core ansatz::linalg)
