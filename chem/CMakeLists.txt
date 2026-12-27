# ansatz::chem, rates of chemical reactions. See core/CMakeLists.txt for the pattern.
# It takes chemical potentials from an equation of state, and so loads the Enzyme plugin.
add_library(ansatz_chem INTERFACE)
add_library(ansatz::chem ALIAS ansatz_chem)
target_include_directories(ansatz_chem INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(ansatz_chem INTERFACE ansatz::eos ansatz::linalg)
