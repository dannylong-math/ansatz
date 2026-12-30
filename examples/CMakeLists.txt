# Programs to start from. A project of your own needs these lines for the same program:
#
#   add_subdirectory(ansatz)
#   add_executable(flow flow.cpp)
#   target_link_libraries(flow PRIVATE ansatz::ansatz)
#
# and for many processes also ANSATZ_MPI, ansatz::core_mpi and FLOW_WITH_MPI, as below.

set(CMAKE_CXX_SCAN_FOR_MODULES OFF) # they use #include, not import

add_executable(flow flow.cpp)
target_link_libraries(flow PRIVATE ansatz::ansatz)
if(ANSATZ_MPI)
  target_link_libraries(flow PRIVATE ansatz::core_mpi)
  target_compile_definitions(flow PRIVATE FLOW_WITH_MPI)
endif()
if(CPP_CHECKS STREQUAL "coverage") # see FAST_COVERAGE in tests/CMakeLists.txt
  target_compile_options(flow PRIVATE -fprofile-update=single)
endif()
