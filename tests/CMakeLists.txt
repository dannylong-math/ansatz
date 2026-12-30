# Unit tests with boost-ext/ut (https://github.com/boost-ext/ut).
#
# Each test file is declared at the end of this file, and becomes one test executable and
# one CTest test: io/parse_tests.cpp -> io_parse_tests. State which targets it needs:
#
#   ansatz_test(io/parse_tests.cpp LIBRARIES ansatz::io)
#
# A file with a test that differentiates with Enzyme is declared with DERIVATIVES:
#
#   ansatz_test(solve_tests.cpp DERIVATIVES LIBRARIES ansatz::solve)
#
# Enzyme relies on the optimizer and can crash the compiler without it, so such a file is
# only built if ANSATZ_DERIVATIVE_TESTS is on, as in the presets release, checked and coverage.
# The preset tsan builds one of them, which uses threads. It also gets the CTest label
# "derivatives" and links to ansatz::derivatives. Tests of the same code that need no derivatives go in a file of their own, so that they run in every
# preset.
#
# The counters of the preset coverage are atomic, for tests with threads. They make derivatives 20 to
# 30 times slower. For whole simulations, FAST_COVERAGE turns that off. Never use it with threads or
# ALPAKA, and not by default: Enzyme 0.0.320 then gets some derivatives wrong, for example in
# linalg/small_derivatives_tests.cpp.
#
#   ansatz_test(run_tests.cpp DERIVATIVES FAST_COVERAGE LIBRARIES ansatz::phys)
#
# LONG is for tests that take minutes. They are only built if ANSATZ_LONG_TESTS is on, which no preset
# sets, and get the label "long". Run them before a release and after changes to what they test:
#
#   cmake --preset release -DANSATZ_LONG_TESTS=ON && cmake --build --preset release
#   ctest --preset release -L long -V
#
# FLAGS builds a file once more with other options of the compiler, under a name that ends with them,
# as mistakes of Enzyme can depend on them. Not in the preset coverage, whose counters need its own.
#
#   ansatz_test(solve_tests.cpp DERIVATIVES FLAGS -O1 LIBRARIES ansatz::solve)
#
# A file whose tests run on several MPI ranks lists how many:
#
#   ansatz_test(ghost_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
#
# It becomes one executable, and a CTest test for each number of ranks: ghost_tests_1_ranks,
# ghost_tests_2_ranks and ghost_tests_4_ranks, with the label "mpi". It is only built if
# ANSATZ_MPI is on, as in the presets checked, asan, coverage and analyze. Not in tsan: ranks
# have one thread each, and it does not see races between processes.
#
# With NDEBUG, the file is built without assertions, under a name that ends with _ndebug. Do so in
# addition for code that lets ranks wait for each other: the check in builds with assertions that
# all ranks do the same makes them wait, and so hides mistakes.
#
#   ansatz_test(ghost_tests.cpp NDEBUG RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
#
# With ALPAKA, the file is built for loops that alpaka runs on a second thread, and starts only when
# somebody waits for them (held_alpaka.hpp), under a name that ends with _alpaka. The file takes
# its backend from tested_backend.hpp. Do so in addition for code that starts loops, or that the host
# runs after a loop. A missing wait() then fails every time, but only if a test gets there with a loop
# that was started and not waited for. The expected results are the same. It is only built if
# ANSATZ_ALPAKA is on.
#
#   ansatz_test(vector_tests.cpp ALPAKA LIBRARIES ansatz::linalg)
#
# MPI runs during all of main, so tests create an ansatz::core::comm::Mpi whenever they need one.
# An expectation that fails on any rank fails the test. After one with "<< fatal", mpirun stops
# the other ranks. If ranks wait for each other forever, the test fails after TIMEOUT seconds.
#
# Code shared by tests goes in headers.
#
#   ctest --test-dir build                            run everything
#   ctest --test-dir build -L derivatives             only the derivative tests
#   ctest --test-dir build -L mpi                     only the tests on several ranks
#   UT_TAGS='fn:a::*;!slow' ctest --test-dir build    select by tag, see runner.hpp

option(ANSATZ_LONG_TESTS "Build the tests that take minutes" OFF)

# Tests use #include, not import. Scanning them for modules makes CMake 4.5 build
# the std module with the options below, which fails.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

include(FetchContent)
FetchContent_Declare(
  ut
  GIT_REPOSITORY https://github.com/boost-ext/ut.git
  GIT_TAG master # the branch ut develops on; releases are rare
  GIT_SHALLOW ON
  SYSTEM
  EXCLUDE_FROM_ALL)
FetchContent_MakeAvailable(ut)

# Not an OBJECT library: that is linked before the test file, and with GCC on
# macOS a failing assert then crashes.
add_library(test_main STATIC main.cpp)
target_link_libraries(test_main PUBLIC Boost::ut)
# Every test file must see the same runner, so include it from here.
if(MSVC)
  target_compile_options(test_main PUBLIC "/FI${CMAKE_CURRENT_SOURCE_DIR}/runner.hpp")
  target_compile_definitions(test_main PUBLIC _CRT_SECURE_NO_WARNINGS) # for std::getenv
else()
  target_compile_options(test_main PUBLIC "SHELL:-include \"${CMAKE_CURRENT_SOURCE_DIR}/runner.hpp\"")
endif()

if(ANSATZ_MPI)
  add_library(test_main_mpi STATIC mpi_main.cpp)
  target_link_libraries(test_main_mpi PUBLIC test_main ansatz::core_mpi)

  # Settings of Open MPI 4 and 5, which other MPI libraries ignore.
  set(mpi_environment
    # Allow more ranks than cores, as on small CI machines, and let waiting ranks give way.
    OMPI_MCA_rmaps_base_oversubscribe=1
    PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe
    OMPI_MCA_mpi_yield_when_idle=1
    # Tests that run at the same time would otherwise all be bound to the same first cores.
    OMPI_MCA_hwloc_base_binding_policy=none
    PRTE_MCA_hwloc_default_binding_policy=none
    # With shared memory, some builds of UCX otherwise print an error that means nothing.
    OMPI_MCA_osc=^ucx)
  if(CPP_CHECKS STREQUAL "asan")
    list(APPEND mpi_environment
      # Open MPI replaces the first instructions of munmap and the like, as does
      # AddressSanitizer. With both, MPI_Init crashes.
      "OMPI_MCA_memory=^patcher"
      # MPI libraries never free some of what they allocate when they start.
      "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/mpi_leaks.supp")
  endif()
endif()

# For a CTest test that runs mpirun.
function(set_mpi_properties name ranks)
  set_tests_properties(${name} PROPERTIES
    LABELS mpi
    PROCESSORS ${ranks}
    TIMEOUT 60 # a rank may wait forever for another one
    # Lets mpirun stop the ranks. If it was killed at once, they would go on, and the MPI library
    # would leave its files in shared memory.
    TIMEOUT_SIGNAL_NAME SIGTERM
    TIMEOUT_SIGNAL_GRACE_PERIOD 10
    ENVIRONMENT "${mpi_environment}")
endfunction()

# ansatz_test(<file> [DERIVATIVES] [LONG] [FAST_COVERAGE] [NDEBUG] [ALPAKA] [FLAGS <option>...] [RANKS <number>...] LIBRARIES <target>...), see the top of this file
function(ansatz_test source)
  cmake_parse_arguments(PARSE_ARGV 1 arg "DERIVATIVES;LONG;FAST_COVERAGE;NDEBUG;ALPAKA" "" "FLAGS;RANKS;LIBRARIES")
  if(arg_UNPARSED_ARGUMENTS OR NOT arg_LIBRARIES)
    message(FATAL_ERROR "Use ansatz_test(<file> [DERIVATIVES] [LONG] [FAST_COVERAGE] [NDEBUG] [ALPAKA] [FLAGS <option>...] [RANKS <number>...] LIBRARIES <target>...)")
  endif()
  set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests "${source}")
  if(arg_DERIVATIVES AND NOT ANSATZ_DERIVATIVE_TESTS)
    message(STATUS "Leaving out ${source}, as ANSATZ_DERIVATIVE_TESTS is off")
    return()
  endif()
  if(arg_LONG AND NOT ANSATZ_LONG_TESTS)
    message(STATUS "Leaving out ${source}, as ANSATZ_LONG_TESTS is off")
    return()
  endif()
  if(arg_RANKS AND NOT ANSATZ_MPI)
    message(STATUS "Leaving out ${source}, as ANSATZ_MPI is off")
    return()
  endif()
  if(arg_FLAGS AND CPP_CHECKS STREQUAL "coverage")
    message(STATUS "Leaving out ${source} with ${arg_FLAGS}, as coverage needs its own options")
    return()
  endif()
  if(arg_ALPAKA AND NOT ANSATZ_ALPAKA)
    message(STATUS "Leaving out ${source} on alpaka, as ANSATZ_ALPAKA is off")
    return()
  endif()

  cmake_path(REMOVE_EXTENSION source LAST_ONLY OUTPUT_VARIABLE name)
  string(MAKE_C_IDENTIFIER "${name}" name)
  if(arg_NDEBUG)
    string(APPEND name _ndebug)
  endif()
  if(arg_ALPAKA)
    string(APPEND name _alpaka)
  endif()
  if(arg_FLAGS)
    string(MAKE_C_IDENTIFIER "${name}${arg_FLAGS}" name)
  endif()
  add_executable(${name} "${source}")
  set_property(DIRECTORY APPEND PROPERTY ansatz_test_targets ${name})
  target_compile_options(${name} PRIVATE ${arg_FLAGS})
  if(arg_NDEBUG)
    target_compile_definitions(${name} PRIVATE NDEBUG)
  endif()
  if(arg_ALPAKA)
    target_compile_definitions(${name} PRIVATE ON_ALPAKA)
    target_link_libraries(${name} PRIVATE ansatz::core_alpaka)
  endif()
  if(arg_RANKS)
    if(arg_NDEBUG) # not with a main that has assertions, as both hold the same inline functions
      target_sources(${name} PRIVATE mpi_main.cpp)
      # Not test_main itself: for an inline function in its file, the linker may take its main too.
      target_link_libraries(${name} PRIVATE
        $<COMPILE_ONLY:test_main> Boost::ut ansatz::core_mpi ${arg_LIBRARIES})
    else()
      target_link_libraries(${name} PRIVATE test_main_mpi ${arg_LIBRARIES})
    endif()
    set(tests "")
    foreach(ranks IN LISTS arg_RANKS)
      add_test(NAME ${name}_${ranks}_ranks
        COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
          $<TARGET_FILE:${name}> ${MPIEXEC_POSTFLAGS})
      set_mpi_properties(${name}_${ranks}_ranks ${ranks})
      list(APPEND tests ${name}_${ranks}_ranks)
    endforeach()
  else()
    target_link_libraries(${name} PRIVATE test_main ${arg_LIBRARIES})
    add_test(NAME ${name} COMMAND ${name})
    set(tests ${name})
  endif()

  # The exit code of runner.hpp when UT_TAGS leaves no test in the file.
  set_tests_properties(${tests} PROPERTIES SKIP_RETURN_CODE 77)
  if(arg_DERIVATIVES)
    target_link_libraries(${name} PRIVATE ansatz::derivatives)
    set_property(TEST ${tests} APPEND PROPERTY LABELS derivatives)
  endif()
  if(arg_LONG)
    set_property(TEST ${tests} APPEND PROPERTY LABELS long)
  endif()
  if(arg_FAST_COVERAGE AND CPP_CHECKS STREQUAL "coverage")
    target_compile_options(${name} PRIVATE -fprofile-update=single)
  endif()
endfunction()

# The code examples of the guides on the website.
ansatz_test(guides/core_tests.cpp LIBRARIES ansatz::core ansatz::linalg)
ansatz_test(guides/core_mpi_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
ansatz_test(guides/linalg_tests.cpp LIBRARIES ansatz::linalg ansatz::sbp)
ansatz_test(guides/linalg_mpi_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(guides/chem_files_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
ansatz_test(guides/chem_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
ansatz_test(guides/core_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
ansatz_test(guides/eos_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
ansatz_test(guides/linalg_small_tests.cpp DERIVATIVES LIBRARIES ansatz::linalg)
ansatz_test(guides/mesh_tests.cpp LIBRARIES ansatz::linalg ansatz::mesh)
ansatz_test(guides/mesh_mpi_tests.cpp RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh)
ansatz_test(guides/nonlin_tests.cpp LIBRARIES ansatz::nonlin)
ansatz_test(guides/ode_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(guides/phys_tests.cpp LIBRARIES ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(guides/sbp_tests.cpp LIBRARIES ansatz::sbp)
ansatz_test(guides/tensor_tests.cpp LIBRARIES ansatz::linalg ansatz::mesh ansatz::tensor)
ansatz_test(guides/tensor_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::tensor)

if(ANSATZ_ALPAKA)
  ansatz_test(alpaka_tests.cpp LIBRARIES ansatz::core_alpaka)
  ansatz_test(derivatives_in_loops_alpaka_tests.cpp DERIVATIVES LIBRARIES ansatz::core_alpaka)
  ansatz_test(guides/core_alpaka_tests.cpp LIBRARIES ansatz::core_alpaka)
  ansatz_test(linalg/alpaka_algebra_tests.cpp LIBRARIES ansatz::core_alpaka ansatz::linalg)
  ansatz_test(linalg/alpaka_ghosts_tests.cpp LIBRARIES ansatz::core_alpaka ansatz::linalg)
  ansatz_test(phys/pending_loops_tests.cpp
              LIBRARIES ansatz::core_alpaka ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode
                        ansatz::phys)
else()
  message(STATUS "Leaving out the tests of alpaka, as ANSATZ_ALPAKA is off")
  set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests
               alpaka_tests.cpp derivatives_in_loops_alpaka_tests.cpp
               guides/core_alpaka_tests.cpp
               linalg/alpaka_algebra_tests.cpp linalg/alpaka_ghosts_tests.cpp
               phys/pending_loops_tests.cpp)
endif()
ansatz_test(agree_on_failure_tests.cpp RANKS 1 2 3 4 LIBRARIES ansatz::core_mpi)
ansatz_test(available_memory_tests.cpp LIBRARIES ansatz::core)
ansatz_test(backend_tests.cpp LIBRARIES ansatz::core)
ansatz_test(benchmark_ranks_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
ansatz_test(benchmark_results_tests.cpp LIBRARIES ansatz::core)
ansatz_test(benchmark_timing_tests.cpp LIBRARIES ansatz::core)
ansatz_test(chem/arrhenius_tests.cpp LIBRARIES ansatz::chem)
ansatz_test(chem/check_masses_tests.cpp LIBRARIES ansatz::chem)
ansatz_test(chem/equation_tests.cpp LIBRARIES ansatz::chem)
ansatz_test(chem/equilibrium_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
ansatz_test(chem/falloff_tests.cpp LIBRARIES ansatz::chem)
ansatz_test(chem/implicit_step_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
ansatz_test(chem/kinetics_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
ansatz_test(chem/mechanism_tests.cpp LIBRARIES ansatz::chem)
ansatz_test(chem/one_way_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
ansatz_test(chem/plog_tests.cpp LIBRARIES ansatz::chem)
ansatz_test(chem/pressure_dependent_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
ansatz_test(chem/rate_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::chem misaligned_malloc)
set_source_files_properties(chem/rate_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
# With the least optimization that is supported, see linalg/small_derivatives_tests.cpp.
ansatz_test(chem/rate_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
set_source_files_properties(chem/rate_derivatives_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(chem/rate_jacobian_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
ansatz_test(chem/rate_jacobian_tests.cpp DERIVATIVES FLAGS -O1 LIBRARIES ansatz::chem)
ansatz_test(chem/mechanism_files_tests.cpp DERIVATIVES LIBRARIES ansatz::chem)
add_subdirectory(chem/mechanism_tool)
ansatz_test(communication_tests.cpp LIBRARIES ansatz::core)
ansatz_test(conformance_tests.cpp
            LIBRARIES ansatz::chem ansatz::eos ansatz::linalg ansatz::mesh ansatz::phys)
ansatz_test(cell_batches_tests.cpp LIBRARIES ansatz::core)
ansatz_test(context_tests.cpp LIBRARIES ansatz::core)
ansatz_test(derivatives_in_loops_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
ansatz_test(derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
# With the widest registers of this machine, where wrong alignment crashes. The malloc is not in
# the test file, as Enzyme would then try to differentiate it.
set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests misaligned_malloc.cpp)
if(ANSATZ_DERIVATIVE_TESTS)
  add_library(misaligned_malloc OBJECT misaligned_malloc.cpp)
  target_compile_features(misaligned_malloc PRIVATE cxx_std_23)
endif()
ansatz_test(derivatives_in_loops_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::core misaligned_malloc)
block()
  if(CPP_CHECKS STREQUAL "tsan") # the only derivatives there, with the optimizer that they need
    set(ANSATZ_DERIVATIVE_TESTS ON)
    set_source_files_properties(derivatives_in_threads_tests.cpp PROPERTIES COMPILE_OPTIONS -O2)
  endif()
  ansatz_test(derivatives_in_threads_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
endblock()
ansatz_test(derivatives_native_tests.cpp DERIVATIVES LIBRARIES ansatz::core misaligned_malloc)
ansatz_test(ideal_gas_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::core misaligned_malloc)
ansatz_test(stated_derivatives_enzyme_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::core misaligned_malloc)
set_source_files_properties(derivatives_in_loops_native_tests.cpp
                            derivatives_native_tests.cpp ideal_gas_derivatives_native_tests.cpp
                            stated_derivatives_enzyme_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
ansatz_test(eos/consistency_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
ansatz_test(eos/constant_heat_capacity_tests.cpp LIBRARIES ansatz::eos)
ansatz_test(eos/cubic_properties_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::eos misaligned_malloc)
set_source_files_properties(eos/cubic_properties_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
ansatz_test(eos/cubic_properties_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
set_source_files_properties(eos/cubic_properties_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(eos/ideal_gas_properties_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::eos misaligned_malloc)
set_source_files_properties(eos/ideal_gas_properties_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
# With the least optimization that is supported, see linalg/small_derivatives_tests.cpp.
ansatz_test(eos/ideal_gas_properties_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
set_source_files_properties(eos/ideal_gas_properties_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(eos/ideal_gas_tests.cpp LIBRARIES ansatz::eos)
ansatz_test(eos/nasa_7_tests.cpp LIBRARIES ansatz::eos)
ansatz_test(eos/nasa_9_tests.cpp LIBRARIES ansatz::eos)
ansatz_test(eos/nasa_properties_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::eos misaligned_malloc)
set_source_files_properties(eos/nasa_properties_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
ansatz_test(eos/nasa_properties_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
set_source_files_properties(eos/nasa_properties_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(eos/nasa_temperature_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
ansatz_test(eos/needed_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
ansatz_test(eos/peng_robinson_tests.cpp LIBRARIES ansatz::eos)
ansatz_test(eos/potentials_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
ansatz_test(eos/properties_tests.cpp LIBRARIES ansatz::eos)
# With counters for coverage, Enzyme fails on this file. The next one runs the same code.
if(NOT CPP_CHECKS STREQUAL "coverage")
  ansatz_test(eos/real_gas_properties_native_tests.cpp DERIVATIVES
              LIBRARIES ansatz::eos misaligned_malloc)
  set_source_files_properties(eos/real_gas_properties_native_tests.cpp
                              PROPERTIES COMPILE_OPTIONS -march=native)
else()
  set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests eos/real_gas_properties_native_tests.cpp)
endif()
ansatz_test(eos/real_gas_properties_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
set_source_files_properties(eos/real_gas_properties_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(eos/temperature_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::eos misaligned_malloc)
set_source_files_properties(eos/temperature_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
ansatz_test(eos/temperature_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
set_source_files_properties(eos/temperature_derivatives_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(eos/temperature_from_energy_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::eos misaligned_malloc)
set_source_files_properties(eos/temperature_from_energy_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
ansatz_test(eos/temperature_from_energy_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
set_source_files_properties(eos/temperature_from_energy_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(eos/valid_states_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::eos misaligned_malloc)
set_source_files_properties(eos/valid_states_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
ansatz_test(eos/valid_states_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::eos)
set_source_files_properties(eos/valid_states_derivatives_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(eos/valid_states_tests.cpp LIBRARIES ansatz::eos)
ansatz_test(eos/van_der_waals_tests.cpp LIBRARIES ansatz::eos)
ansatz_test(error_tests.cpp LIBRARIES ansatz::core)
ansatz_test(exchange_counters_tests.cpp LIBRARIES ansatz::core)
ansatz_test(examples/settings_tests.cpp LIBRARIES ansatz::ode)
# Starts the program in examples/, which is only built with derivatives. With MPI, on 4 ranks.
if(TARGET flow)
  ansatz_test(examples/flow_tests.cpp LIBRARIES ansatz::core)
  set(flow_command $<TARGET_FILE:flow>)
  if(ANSATZ_MPI)
    set_mpi_properties(examples_flow_tests 4)
    list(JOIN MPIEXEC_PREFLAGS " " flags)
    string(PREPEND flow_command "${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 ${flags} ")
  endif()
  set_property(TEST examples_flow_tests APPEND PROPERTY ENVIRONMENT "FLOW_COMMAND=${flow_command}")
else()
  set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests examples/flow_tests.cpp)
endif()
ansatz_test(for_each_tests.cpp LIBRARIES ansatz::core)
ansatz_test(ideal_gas_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
ansatz_test(if_any_tests.cpp LIBRARIES ansatz::core)
ansatz_test(index_tests.cpp LIBRARIES ansatz::core)
ansatz_test(linalg/basis_ranks_tests.cpp RANKS 1 2 3 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/basis_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/block_basis_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/block_operator_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/block_ranks_tests.cpp RANKS 1 2 3 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::nonlin)
ansatz_test(linalg/block_ranks_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::nonlin)
ansatz_test(linalg/block_solvers_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin)
ansatz_test(linalg/block_vector_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/captured_vectors_tests.cpp DERIVATIVES LIBRARIES ansatz::linalg)
ansatz_test(linalg/captured_vectors_tests.cpp DERIVATIVES FLAGS -O1 LIBRARIES ansatz::linalg)
ansatz_test(linalg/composed_operators_ranks_tests.cpp RANKS 1 2 3 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/composed_operators_ranks_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/composed_operators_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/conjugate_gradient_ranks_tests.cpp RANKS 1 2 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/conjugate_gradient_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/ghost_neighbors_tests.cpp RANKS 1 2 3 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/ghost_exchange_tests.cpp RANKS 1 2 3 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/ghost_exchange_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/ghosts_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/gmres_ranks_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/gmres_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/small_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::linalg misaligned_malloc)
set_source_files_properties(linalg/small_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
# With the least optimization that is supported. More of it hides mistakes of Enzyme in loops,
# because the compiler unrolls them first.
ansatz_test(linalg/small_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::linalg)
if(NOT CPP_CHECKS STREQUAL "coverage") # its counters need more, see core/CMakeLists.txt
  set_source_files_properties(linalg/small_derivatives_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
endif()
ansatz_test(linalg/small_lu_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/small_matrix_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/small_vector_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/hessenberg_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/idr_ranks_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/idr_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/inner_solve_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/in_place_tests.cpp RANKS 1 2 3 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/in_place_tests.cpp NDEBUG RANKS 2 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/in_place_tests.cpp ALPAKA RANKS 1 2 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/kronecker_operator_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::sbp)
ansatz_test(linalg/linear_solver_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/neumann_series_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/precision_cast_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/late_ranks_tests.cpp NDEBUG RANKS 1 2 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/pass_ranks_tests.cpp RANKS 1 2 3 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh)
ansatz_test(linalg/pass_ranks_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh)
ansatz_test(linalg/pass_ranks_tests.cpp ALPAKA RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh)
ansatz_test(linalg/random_programs_tests.cpp RANKS 1 2 3 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/random_programs_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/random_programs_tests.cpp ALPAKA NDEBUG RANKS 2 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/random_resizes_tests.cpp RANKS 1 2 3 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/random_resizes_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/ranks_in_step_tests.cpp RANKS 2 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/solve_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::linalg)
ansatz_test(linalg/solve_derivatives_tests.cpp DERIVATIVES FLAGS -O1 LIBRARIES ansatz::linalg)
ansatz_test(linalg/vector_algebra_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(linalg/vector_algebra_tests.cpp ALPAKA LIBRARIES ansatz::linalg)
ansatz_test(linalg/vector_ranks_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::linalg ansatz::core_mpi)
ansatz_test(linalg/vector_tests.cpp LIBRARIES ansatz::linalg)
ansatz_test(math_derivatives_native_tests.cpp DERIVATIVES LIBRARIES ansatz::core misaligned_malloc)
set_source_files_properties(math_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
ansatz_test(math_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
ansatz_test(math_tests.cpp LIBRARIES ansatz::core)
ansatz_test(checked_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::core misaligned_malloc)
set_source_files_properties(checked_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
# With the least optimization that is supported, as each level removes other checks.
ansatz_test(checked_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
set_source_files_properties(checked_derivatives_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(max_over_ranks_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
ansatz_test(memory_ranks_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
ansatz_test(memory_tests.cpp LIBRARIES ansatz::core)
ansatz_test(mesh/cartesian_mpi_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi ansatz::mesh)
ansatz_test(mesh/cartesian_tests.cpp LIBRARIES ansatz::mesh)
ansatz_test(mesh/function_space_mpi_tests.cpp RANKS 1 2 3 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh)
ansatz_test(mesh/function_space_mpi_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh)
ansatz_test(mesh/function_space_ranks_tests.cpp LIBRARIES ansatz::mesh)
ansatz_test(mesh/function_space_tests.cpp LIBRARIES ansatz::mesh)
ansatz_test(mesh/node_coordinates_tests.cpp LIBRARIES ansatz::mesh)
ansatz_test(mesh/topology_tests.cpp LIBRARIES ansatz::mesh ansatz::phys)
ansatz_test(monitors_tests.cpp LIBRARIES ansatz::core)
ansatz_test(mpi_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
# As for linalg/small_derivatives.
ansatz_test(nonlin/bracketed_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::nonlin misaligned_malloc)
ansatz_test(nonlin/bracketed_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::nonlin)
set_source_files_properties(nonlin/bracketed_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
set_source_files_properties(nonlin/bracketed_derivatives_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(nonlin/bracketed_tests.cpp LIBRARIES ansatz::nonlin)
ansatz_test(node_ranks_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
ansatz_test(node_ranks_tests.cpp NDEBUG RANKS 2 4 LIBRARIES ansatz::core_mpi)
ansatz_test(nonlin/kinsol_problems_tests.cpp LIBRARIES ansatz::core)
ansatz_test(nonlin/kinsol_reference_tests.cpp LIBRARIES ansatz::core)
ansatz_test(nonlin/newton_solver_kinsol_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin)
ansatz_test(nonlin/newton_solver_ranks_tests.cpp RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::nonlin)
ansatz_test(nonlin/newton_solver_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin)
ansatz_test(nonlin/nonlinear_solver_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin)
ansatz_test(ode/backward_euler_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/callbacks_tests.cpp LIBRARIES ansatz::ode)
ansatz_test(ode/failed_steps_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/implicit_steps_enzyme_tests.cpp DERIVATIVES
            LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/implicit_steps_mpi_tests.cpp RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/implicit_steps_mpi_tests.cpp NDEBUG RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/implicit_steps_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/nonlinear_solver_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/postprocessors_tests.cpp LIBRARIES ansatz::linalg ansatz::ode)
ansatz_test(ode/preconditioner_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/radau_slab_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/requested_times_tests.cpp LIBRARIES ansatz::linalg ansatz::ode)
ansatz_test(ode/resize_events_implicit_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/resize_events_mpi_tests.cpp RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/resize_events_tests.cpp LIBRARIES ansatz::linalg ansatz::ode)
ansatz_test(ode/slab_callbacks_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/slab_orders_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/slab_steps_tests.cpp LIBRARIES ansatz::linalg ansatz::nonlin ansatz::ode)
ansatz_test(ode/time_step_limit_mpi_tests.cpp RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::ode)
ansatz_test(ode/time_step_limit_tests.cpp LIBRARIES ansatz::linalg ansatz::ode)
ansatz_test(ode/time_stepper_mpi_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::ode)
ansatz_test(ode/time_stepper_tests.cpp LIBRARIES ansatz::linalg ansatz::ode)
ansatz_test(phys/advection_diffusion_runs_tests.cpp LIBRARIES ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/advection_diffusion_tests.cpp LIBRARIES ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/auxiliary_fields_tests.cpp LIBRARIES ansatz::mesh ansatz::phys ansatz::tensor)
ansatz_test(phys/cell_residual_mpi_tests.cpp RANKS 1 2 3 4
            LIBRARIES ansatz::core_mpi ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/cell_residual_mpi_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::core_mpi ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/cell_residual_mpi_tests.cpp ALPAKA RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/cell_residual_tests.cpp LIBRARIES ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/compressible_flow_runs_tests.cpp LIBRARIES ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/compressible_flow_tests.cpp LIBRARIES ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/compressible_flux_tests.cpp LIBRARIES ansatz::phys)
ansatz_test(phys/conjugate_gradient_preconditioner_tests.cpp DERIVATIVES
            LIBRARIES ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode ansatz::phys)
ansatz_test(phys/failures_mpi_tests.cpp RANKS 1 2 3 4
            LIBRARIES ansatz::core_mpi ansatz::mesh ansatz::phys)
ansatz_test(phys/field_operations_tests.cpp LIBRARIES ansatz::mesh ansatz::phys)
ansatz_test(phys/flow_3d_mpi_tests.cpp DERIVATIVES RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode
                      ansatz::phys ansatz::tensor)
ansatz_test(phys/flow_3d_mpi_tests.cpp DERIVATIVES NDEBUG RANKS 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode
                      ansatz::phys ansatz::tensor)
ansatz_test(phys/flow_error_weights_tests.cpp LIBRARIES ansatz::linalg ansatz::ode ansatz::phys)
ansatz_test(phys/flow_jacobian_tests.cpp DERIVATIVES
            LIBRARIES ansatz::eos ansatz::linalg ansatz::mesh ansatz::phys ansatz::tensor)
ansatz_test(phys/flow_orders_3d_tests.cpp DERIVATIVES LONG
            LIBRARIES ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode ansatz::phys
                      ansatz::tensor)
ansatz_test(phys/flux_jacobian_mpi_tests.cpp DERIVATIVES RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh ansatz::phys ansatz::tensor)
ansatz_test(phys/flux_jacobian_tests.cpp DERIVATIVES
            LIBRARIES ansatz::mesh ansatz::phys ansatz::tensor)
ansatz_test(phys/implicit_advection_diffusion_runs_tests.cpp DERIVATIVES FAST_COVERAGE
            LIBRARIES ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode ansatz::phys
                      ansatz::tensor)
ansatz_test(phys/implicit_flow_mpi_tests.cpp DERIVATIVES RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode
                      ansatz::phys ansatz::tensor)
ansatz_test(phys/implicit_flow_runs_tests.cpp DERIVATIVES FAST_COVERAGE
            LIBRARIES ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode ansatz::phys
                      ansatz::tensor)
ansatz_test(phys/implicit_real_gas_runs_tests.cpp DERIVATIVES FAST_COVERAGE
            LIBRARIES ansatz::eos ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode
                      ansatz::phys ansatz::tensor)
ansatz_test(phys/implicit_steps_mpi_tests.cpp DERIVATIVES RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode
                      ansatz::phys)
ansatz_test(phys/implicit_steps_mpi_tests.cpp DERIVATIVES NDEBUG RANKS 2 4
            LIBRARIES ansatz::core_mpi ansatz::linalg ansatz::mesh ansatz::nonlin ansatz::ode
                      ansatz::phys)
ansatz_test(phys/implicit_residual_tests.cpp LIBRARIES ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/jacobian_products_tests.cpp LIBRARIES ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/lumped_mass_tests.cpp LIBRARIES ansatz::mesh ansatz::phys)
ansatz_test(phys/pure_fluid_tests.cpp DERIVATIVES LIBRARIES ansatz::eos ansatz::phys)
ansatz_test(phys/real_gas_flux_tests.cpp DERIVATIVES LIBRARIES ansatz::eos ansatz::phys)
ansatz_test(phys/real_gas_runs_tests.cpp DERIVATIVES
            LIBRARIES ansatz::eos ansatz::mesh ansatz::ode ansatz::phys)
ansatz_test(phys/resize_mpi_tests.cpp RANKS 1 2 4
            LIBRARIES ansatz::core_mpi ansatz::mesh ansatz::phys ansatz::tensor)
ansatz_test(phys/resize_mpi_tests.cpp NDEBUG RANKS 2 4
            LIBRARIES ansatz::core_mpi ansatz::mesh ansatz::phys ansatz::tensor)
ansatz_test(phys/resize_tests.cpp LIBRARIES ansatz::mesh ansatz::phys)
ansatz_test(phys/valid_states_tests.cpp LIBRARIES ansatz::linalg ansatz::ode ansatz::phys)
ansatz_test(nonlin/point_newton_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::nonlin misaligned_malloc)
ansatz_test(nonlin/point_newton_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::nonlin)
set_source_files_properties(nonlin/point_newton_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
set_source_files_properties(nonlin/point_newton_derivatives_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(nonlin/point_newton_tests.cpp LIBRARIES ansatz::nonlin)
ansatz_test(resize_ranks_tests.cpp RANKS 1 2 3 4 LIBRARIES ansatz::core_mpi)
ansatz_test(resize_ranks_tests.cpp NDEBUG RANKS 2 4 LIBRARIES ansatz::core_mpi)
ansatz_test(resize_tests.cpp LIBRARIES ansatz::core)
ansatz_test(result_elision_tests.cpp LIBRARIES ansatz::core)
set_source_files_properties(result_elision_tests.cpp PROPERTIES COMPILE_OPTIONS -felide-constructors)
ansatz_test(result_tests.cpp LIBRARIES ansatz::core)
ansatz_test(schedule_tests.cpp LIBRARIES ansatz::core)
ansatz_test(run_pass_tests.cpp LIBRARIES ansatz::core)
ansatz_test(sbp/lagrange_tests.cpp LIBRARIES ansatz::sbp)
ansatz_test(sbp/line_operator_tests.cpp LIBRARIES ansatz::sbp)
ansatz_test(sbp/polynomial_operator_tests.cpp LIBRARIES ansatz::sbp)
ansatz_test(sbp/quadrature_tests.cpp LIBRARIES ansatz::sbp)
ansatz_test(sbp/time_slab_tests.cpp LIBRARIES ansatz::sbp)
ansatz_test(simd_tests.cpp LIBRARIES ansatz::core)
ansatz_test(static_size_tests.cpp LIBRARIES ansatz::core)
ansatz_test(sum_over_ranks_tests.cpp RANKS 1 2 4 LIBRARIES ansatz::core_mpi)
ansatz_test(tensor/apply_along_tests.cpp LIBRARIES ansatz::tensor)
ansatz_test(tensor/basis_tests.cpp LIBRARIES ansatz::tensor)
ansatz_test(tensor/cell_derivatives_native_tests.cpp DERIVATIVES
            LIBRARIES ansatz::tensor misaligned_malloc)
set_source_files_properties(tensor/cell_derivatives_native_tests.cpp
                            PROPERTIES COMPILE_OPTIONS -march=native)
# With the least optimization that is supported, see linalg/small_derivatives_tests.cpp.
ansatz_test(tensor/cell_derivatives_tests.cpp DERIVATIVES LIBRARIES ansatz::tensor)
set_source_files_properties(tensor/cell_derivatives_tests.cpp PROPERTIES COMPILE_OPTIONS -O1)
ansatz_test(tensor/cell_passes_tests.cpp LIBRARIES ansatz::mesh ansatz::tensor)
ansatz_test(tensor/evaluate_tests.cpp LIBRARIES ansatz::tensor)
ansatz_test(tensor/integrate_tests.cpp LIBRARIES ansatz::tensor)
ansatz_test(tensor/jacobian_action_tests.cpp DERIVATIVES LIBRARIES ansatz::mesh ansatz::tensor)
ansatz_test(tensor/point_evaluator_tests.cpp LIBRARIES ansatz::tensor)
ansatz_test(tensor/point_fields_tests.cpp LIBRARIES ansatz::tensor)
ansatz_test(tensor/point_functions_tests.cpp LIBRARIES ansatz::tensor)
ansatz_test(tensor/sum_tests.cpp LIBRARIES ansatz::tensor)
ansatz_test(vector_operators_tests.cpp LIBRARIES ansatz::core)
ansatz_test(vector_tests.cpp LIBRARIES ansatz::core)
ansatz_test(stated_derivatives_enzyme_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
ansatz_test(stated_derivatives_tests.cpp LIBRARIES ansatz::core)
ansatz_test(with_derivative_edge_tests.cpp DERIVATIVES LIBRARIES ansatz::core)
ansatz_test(with_derivative_tests.cpp DERIVATIVES LIBRARIES ansatz::core)

# Reading runner.hpp, with the test library, takes about half the time of compiling a small test, so it
# is precompiled. Clang accepts the result only in files with the same optimization and processor, and with
# Enzyme only if the plugin was there too, so each such group of tests has its own. No other header
# is in it: a test could then lack an #include, and nobody would notice.
function(links_to_derivatives result) # directly or through another library
  foreach(library IN LISTS ARGN)
    if(library STREQUAL "ansatz::derivatives")
      set(${result} TRUE PARENT_SCOPE)
      return()
    elseif(TARGET "${library}")
      get_target_property(next "${library}" INTERFACE_LINK_LIBRARIES)
      links_to_derivatives(found ${next})
      if(found)
        set(${result} TRUE PARENT_SCOPE)
        return()
      endif()
    endif()
  endforeach()
  set(${result} FALSE PARENT_SCOPE)
endfunction()

file(CONFIGURE OUTPUT precompiled.cpp CONTENT "// CMake only precompiles headers for a target with a source file.\n")
get_property(test_targets DIRECTORY PROPERTY ansatz_test_targets)
if(CPP_CHECKS STREQUAL "analyze") # clang-tidy reads every file by itself, without the plugin
  set(test_targets "")
endif()
foreach(target IN LISTS test_targets)
  get_target_property(definitions ${target} COMPILE_DEFINITIONS)
  if("NDEBUG" IN_LIST definitions) # few files, and other macros
    continue()
  endif()
  get_target_property(libraries ${target} LINK_LIBRARIES)
  links_to_derivatives(with_enzyme ${libraries})
  get_target_property(options ${target} COMPILE_OPTIONS)
  get_target_property(source ${target} SOURCES)
  get_source_file_property(source_options "${source}" COMPILE_OPTIONS)
  set(options ${options} ${source_options})
  list(FILTER options INCLUDE REGEX "^-(O|march=)")
  set(group ${options})
  if(with_enzyme)
    list(PREPEND group derivatives)
  endif()
  string(MAKE_C_IDENTIFIER "precompiled_runner_${group}" group)
  if(NOT TARGET ${group})
    # The options in a target of their own, as they have to come after those of ansatz::derivatives.
    add_library(${group}_options INTERFACE)
    target_compile_options(${group}_options INTERFACE ${options})
    add_library(${group} OBJECT "${CMAKE_CURRENT_BINARY_DIR}/precompiled.cpp")
    target_link_libraries(${group} PRIVATE test_main ansatz::core)
    if(with_enzyme)
      target_link_libraries(${group} PRIVATE ansatz::derivatives)
    endif()
    target_link_libraries(${group} PRIVATE ${group}_options)
    target_precompile_headers(${group} PRIVATE runner.hpp)
    target_compile_options(${group} PRIVATE "SHELL:-Xclang -fno-pch-timestamp") # for ccache
  endif()
  target_precompile_headers(${target} REUSE_FROM ${group})
endforeach()

# result_compile_test(<name> [<macro> <regex>]) compiles compile_failures/result.cpp as a
# test. With a macro defined, the compiler has to stop with an error that matches the regex.
#
# The options are read here, because cmake/cpp-checks.cmake later turns errors into warnings
# in the builds for the checks. The tests are about what every other build uses.
get_target_property(core_includes ansatz::core INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(core_definitions ansatz::core INTERFACE_COMPILE_DEFINITIONS)
get_target_property(core_options ansatz::core INTERFACE_COMPILE_OPTIONS)
list(TRANSFORM core_includes PREPEND "-I")
list(TRANSFORM core_definitions PREPEND "-D")
separate_arguments(cxx_flags NATIVE_COMMAND "${CMAKE_CXX_FLAGS}")
set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests compile_failures/result.cpp)

function(result_compile_test name)
  set(command "${CMAKE_CXX_COMPILER}" ${cxx_flags} -std=c++23 -fsyntax-only
      ${core_includes} ${core_definitions} ${core_options})
  list(APPEND command "${CMAKE_CURRENT_SOURCE_DIR}/compile_failures/result.cpp")
  if(ARGC EQUAL 1)
    add_test(NAME result_${name} COMMAND ${command} COMMAND_EXPAND_LISTS)
  else()
    add_test(NAME result_${name}
      COMMAND "${CMAKE_COMMAND}" -D "COMMAND=${command};-D${ARGV1}" -D "EXPECTED=error: ${ARGV2}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/expect_error.cmake")
  endif()
endfunction()

result_compile_test(compiles)
result_compile_test(drop_value DROP_VALUE "ignoring return value")
result_compile_test(drop_status DROP_STATUS "ignoring return value")
result_compile_test(drop_chained DROP_CHAINED "ignoring return value")
result_compile_test(drop_failure DROP_FAILURE "ignoring return value")
result_compile_test(drop_code DROP_CODE "ignoring return value")
result_compile_test(value_without_result VALUE_WITHOUT_RESULT "no viable conversion")
result_compile_test(result_in_result RESULT_IN_RESULT "static assertion failed[^\n]*a Result cannot be a Result")
result_compile_test(plain_enum PLAIN_ENUM "no matching function")
set(use_and_then "static assertion failed[^\n]*use and_then")
result_compile_test(transform_to_result TRANSFORM_TO_RESULT "${use_and_then}")
result_compile_test(transform_to_failure TRANSFORM_TO_FAILURE "${use_and_then}")
result_compile_test(transform_to_ok TRANSFORM_TO_OK "${use_and_then}")
result_compile_test(transform_to_code TRANSFORM_TO_CODE "${use_and_then}")
result_compile_test(recover_with_value RECOVER_WITH_VALUE
                    "static assertion failed[^\n]*given to or_else")

# How a run ends if one rank has a problem while the others wait for it. A rank that is still
# waiting runs into the timeout.
set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests mpi_run_end.cpp)
if(ANSATZ_MPI)
  add_executable(mpi_run_end mpi_run_end.cpp)
  target_link_libraries(mpi_run_end PRIVATE ansatz::core_mpi)

  function(add_run_end_test problem expected)
    set(command "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 4 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:mpi_run_end> ${MPIEXEC_POSTFLAGS} ${problem})
    add_test(NAME mpi_run_end_${problem}
      COMMAND "${CMAKE_COMMAND}" -D "COMMAND=${command}" -D "EXPECTED=${expected}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/mpi_run_end.cmake")
    set_mpi_properties(mpi_run_end_${problem} 4)
  endfunction()

  set(out_of_memory "fatal error on rank 1: [^\n]*mpi_run_end.cpp:[0-9]+: out of memory\n")
  add_run_end_test(fatal "${out_of_memory}")
  add_run_end_test(single_first "${out_of_memory}") # a context of one process beside that of the run
  add_run_end_test(single_last "${out_of_memory}")
  add_run_end_test(caught "caught: [^\n]*out of memory\n") # by main, which then returns 1
  add_run_end_test(caught_in_context "caught: [^\n]*out of memory\n") # by main, which then calls end_run
  add_run_end_test(caught_during_a_copy "caught: [^\n]*out of memory\n") # between start and wait
  add_run_end_test(caught_during_a_read "caught: [^\n]*out of memory\n") # between the starts of two reads
  add_run_end_test(caught_in_a_copy "caught: [^\n]*out of memory\n") # that a sum makes
  foreach(problem IN ITEMS caught_during_a_copy caught_during_a_read caught_in_a_copy)
    add_run_end_test(${problem}_with_counters "caught: [^\n]*out of memory\n")
  endforeach()
  set(separate_ways "fatal error on rank [0-3]: [^\n]*the ranks went separate ways")
  add_run_end_test(arrays_end_in_another_order "${separate_ways}")
  add_run_end_test(array_ends_alone "${separate_ways}")
  add_run_end_test(shorter_message "fatal error on rank 0: [^\n]*rank 1 sent 8 bytes instead of 16\n")
  add_run_end_test(longer_message "[Tt]runcate") # a message of the MPI library
  add_run_end_test(errors_return "[Tt]runcate") # also if the application handles its own errors
  add_run_end_test(after_the_end "fatal error on rank [0-3]: [^\n]*disk full\n")
  add_run_end_test(second_start "MPI has ended and cannot start again")
endif()

# The warning about ranks that are not bound to cores, which appears once.
set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests mpi_placement.cpp)
if(ANSATZ_MPI AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(mpi_placement mpi_placement.cpp)
  target_link_libraries(mpi_placement PRIVATE ansatz::core_mpi)
  foreach(cores IN ITEMS all each)
    add_test(NAME mpi_placement_${cores}
      COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
        $<TARGET_FILE:mpi_placement> ${MPIEXEC_POSTFLAGS} ${cores})
    set_mpi_properties(mpi_placement_${cores} 2)
  endforeach()
  set(warning "warning: the ranks are not bound to cores")
  set_tests_properties(mpi_placement_all PROPERTIES
    PASS_REGULAR_EXPRESSION "${warning}" FAIL_REGULAR_EXPRESSION "${warning}.*${warning}")
  set_tests_properties(mpi_placement_each PROPERTIES
    FAIL_REGULAR_EXPRESSION "${warning}" SKIP_RETURN_CODE 77)
endif()

# A project of its own, see add_loop_misuse_test.
set_property(DIRECTORY APPEND PROPERTY ansatz_declared_tests loop_misuse/main.cpp)

# A test file that is not declared would never run, and nobody would notice.
file(GLOB_RECURSE undeclared CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}"
     *.cpp *.cc *.cxx *.c++)
get_property(declared DIRECTORY PROPERTY ansatz_declared_tests)
list(REMOVE_ITEM undeclared main.cpp mpi_main.cpp ${declared})
if(undeclared)
  message(FATAL_ERROR "Declare these with ansatz_test in tests/CMakeLists.txt: ${undeclared}")
endif()

# add_project_test(<name> <directory> [EXPECTED <regex>] [<option>...]) builds the project in a
# directory, which uses ansatz as another project would, as a test. With EXPECTED, it has to fail
# with this error.
function(add_project_test name directory)
  cmake_parse_arguments(PARSE_ARGV 2 arg "" "EXPECTED" "")
  add_test(NAME ${name}
    COMMAND "${CMAKE_COMMAND}"
      -D "SOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/${directory}"
      -D "BUILD_DIR=${CMAKE_CURRENT_BINARY_DIR}/${name}"
      -D "GENERATOR=${CMAKE_GENERATOR}"
      -D "OPTIONS=-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM};-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER};-DEnzyme_DIR=${Enzyme_DIR};${arg_UNPARSED_ARGUMENTS}"
      -D "EXPECTED=${arg_EXPECTED}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/build_project.cmake")
endfunction()

if(ANSATZ_ALPAKA)
  FetchContent_GetProperties(alpaka SOURCE_DIR alpaka_source)
  add_project_test(alpaka_consumer alpaka_consumer
                   -DANSATZ_ALPAKA=ON "-DFETCHCONTENT_SOURCE_DIR_ALPAKA=${alpaka_source}")
endif()

# The derivative of a whole loop, instead of derivatives inside it, must not compile. See
# loop_misuse/.
if(ANSATZ_DERIVATIVE_TESTS)
  function(add_loop_misuse_test name mistake)
    add_project_test(${name} loop_misuse "-DMISTAKE=${mistake}" ${ARGN}
      EXPECTED "error: Enzyme: [^\n]*take derivatives inside a loop, not of a loop")
    # Enzyme may not finish if it follows the code of alpaka.
    set_tests_properties(${name} PROPERTIES TIMEOUT 300)
  endfunction()

  add_project_test(loop_misuse_none loop_misuse)
  add_loop_misuse_test(loop_misuse_jvp JVP_OF_LOOP)
  add_loop_misuse_test(loop_misuse_gradient GRADIENT_OF_LOOP)
  add_loop_misuse_test(loop_misuse_primitive JVP_OF_PRIMITIVE)
  add_loop_misuse_test(loop_misuse_body JVP_OF_BODY_FROM_OUTSIDE)
  add_loop_misuse_test(loop_misuse_copy GRADIENT_OF_COPY)
  add_loop_misuse_test(loop_misuse_pass GRADIENT_OF_PASS)
  if(ANSATZ_ALPAKA)
    set(on_alpaka -DCMAKE_CXX_FLAGS=-DON_ALPAKA -DANSATZ_ALPAKA=ON
        "-DFETCHCONTENT_SOURCE_DIR_ALPAKA=${alpaka_source}")
    add_loop_misuse_test(loop_misuse_alpaka_gradient GRADIENT_OF_LOOP ${on_alpaka})
    add_loop_misuse_test(loop_misuse_alpaka_primitive JVP_OF_PRIMITIVE ${on_alpaka})
    add_loop_misuse_test(loop_misuse_alpaka_copy GRADIENT_OF_COPY ${on_alpaka})
  endif()
endif()

# The settings for the index sizes, each checked in a fresh build of index_sizes/.
function(add_index_sizes_test name)
  add_project_test(index_sizes_${name} index_sizes ${ARGN})
endfunction()

add_index_sizes_test(default -DEXPECTED_GLOBAL_BITS=64 -DEXPECTED_LOCAL_BITS=32)
add_index_sizes_test(both_32 -DANSATZ_GLOBAL_INDEX_BITS=32
                     -DEXPECTED_GLOBAL_BITS=32 -DEXPECTED_LOCAL_BITS=32)
add_index_sizes_test(both_64 -DANSATZ_LOCAL_INDEX_BITS=64
                     -DEXPECTED_GLOBAL_BITS=64 -DEXPECTED_LOCAL_BITS=64)
add_index_sizes_test(global_smaller -DANSATZ_GLOBAL_INDEX_BITS=32 -DANSATZ_LOCAL_INDEX_BITS=64
                     EXPECTED "ANSATZ_GLOBAL_INDEX_BITS [(]32[)] is smaller")
add_index_sizes_test(unsupported -DANSATZ_LOCAL_INDEX_BITS=16
                     EXPECTED "ANSATZ_LOCAL_INDEX_BITS is '16'")
