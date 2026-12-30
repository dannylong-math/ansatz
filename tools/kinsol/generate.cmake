# Runs KINSOL on the problems in tests/nonlin/kinsol/problems.hpp, and stores the results:
#
#   cmake -P tools/kinsol/generate.cmake
#
# This downloads a fixed release of KINSOL and builds it in build/kinsol. It installs nothing.
# Neither ansatz nor its tests need this; they only read the stored results. Set the
# environment variables CC and CXX to choose the compilers.
cmake_path(GET CMAKE_CURRENT_LIST_DIR PARENT_PATH root)
cmake_path(GET root PARENT_PATH root)
set(build "${root}/build/kinsol")
set(data "${root}/tests/nonlin/kinsol/reference_data.hpp")

execute_process(COMMAND "${CMAKE_COMMAND}" -S "${CMAKE_CURRENT_LIST_DIR}" -B "${build}" -G Ninja
                COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${build}" --target generate
                COMMAND_ERROR_IS_FATAL ANY)
# First to a file elsewhere, so that a failed run leaves the stored results as they are.
execute_process(COMMAND "${build}/generate" OUTPUT_FILE "${build}/reference_data.hpp"
                COMMAND_ERROR_IS_FATAL ANY)
file(COPY_FILE "${build}/reference_data.hpp" "${data}")
message(STATUS "Wrote ${data}")
